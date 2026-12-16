#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <cstdint>
#include <cstdlib>
#include <cmath>
#include <unordered_map>

static __device__ __host__ __forceinline__ size_t nv_soa_row_bytes(int k) {
    return (size_t)(k >> 1) + (((size_t)(k >> 4) + 15u) & ~15u);
}

static __device__ __host__ __forceinline__ size_t nv3_soa_row_bytes(int k) {
    return (((size_t)k * 3u) >> 3) + (((size_t)(k >> 4) + 15u) & ~15u);
}

static __device__ __forceinline__ float nv_e4m3_to_f32(uint8_t b) {
    float sign = (b & 0x80u) ? -1.0f : 1.0f;
    int exp = (b >> 3) & 0x0f;
    int mant = b & 0x07;
    if (exp == 15 && mant == 7) return 0.0f;
    if (exp == 0) return sign * ((float)mant * (1.0f / 512.0f));
    return sign * (1.0f + (float)mant * 0.125f) * ldexpf(1.0f, exp - 7);
}

static __device__ __forceinline__ float nv_e2m1_reg(uint32_t idx) {
    uint32_t m = idx & 7u;
    float v = (m < 4u) ? ((float)m * 0.5f) : ((m == 4u) ? 2.0f : ((m == 5u) ? 3.0f : ((m == 6u) ? 4.0f : 6.0f)));
    return (idx & 8u) ? -v : v;
}

static __device__ __forceinline__ float nv_warp_sum32(float v) {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) v += __shfl_xor_sync(0xffffffffu, v, off);
    return v;
}

static __device__ __forceinline__ float nv_warp_sum16(float v) {
#pragma unroll
    for (int off = 8; off > 0; off >>= 1) v += __shfl_xor_sync(0xffffffffu, v, off);
    return v;
}

static __device__ __forceinline__ float nv_act(float g, int act_kind) {
    return (act_kind == 1)
        ? (0.5f * g * (1.0f + tanhf(0.7978845608f * (g + 0.044715f * g * g * g))))
        : (g / (1.0f + __expf(-g)));
}

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200 && defined(__CUDA_ARCH_SPECIFIC__)
static __device__ __forceinline__ uint32_t nv_cvt_e2m1x2(float a, float b) {
    uint32_t r;
    asm volatile("{\n.reg .b8 t;\ncvt.rn.satfinite.e2m1x2.f32 t, %2, %1;\ncvt.u32.u8 %0, t;\n}" : "=r"(r) : "f"(a), "f"(b));
    return r;
}

static __device__ __forceinline__ uint16_t nv_cvt_e5m2x2(float a, float b) {
    uint16_t r;
    asm volatile("cvt.rn.satfinite.e5m2x2.f32 %0, %2, %1;" : "=h"(r) : "f"(a), "f"(b));
    return r;
}

static __device__ __forceinline__ uint8_t nv_cvt_ue4m3(float v) {
    uint32_t r;
    asm volatile("{\n.reg .b16 t;\ncvt.rn.satfinite.e4m3x2.f32 t, %1, %1;\ncvt.u32.u16 %0, t;\n}" : "=r"(r) : "f"(v));
    return (uint8_t)(r & 0x7fu);
}
static __device__ __forceinline__ void nv_cp_async8(void* smem, const void* gmem) {
    uint32_t d = static_cast<uint32_t>(__cvta_generic_to_shared(smem));
    asm volatile("cp.async.ca.shared.global [%0], [%1], 8;\n" :: "r"(d), "l"(gmem));
}
static __device__ __forceinline__ float2 nv_e2m1x2_f2(uint32_t b) {
    uint32_t h;
    asm volatile("{\n.reg .b8 t;\ncvt.u8.u32 t, %1;\ncvt.rn.f16x2.e2m1x2 %0, t;\n}" : "=r"(h) : "r"(b));
    return __half22float2(*reinterpret_cast<const __half2*>(&h));
}
static __device__ __forceinline__ float2 nv_e4m3x2_f2(uint16_t u) {
    uint32_t h;
    asm volatile("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(h) : "h"(u));
    return __half22float2(*reinterpret_cast<const __half2*>(&h));
}

static __device__ __forceinline__ void nv_quant16_f32_to_fp4(
    float4 v0, float4 v1, float4 v2, float4 v3, const float* sm_e4m3,
    uint32_t& q0, uint32_t& q1, uint8_t& sb)
{
    float am = fmaxf(fmaxf(fmaxf(fabsf(v0.x), fabsf(v0.y)), fmaxf(fabsf(v0.z), fabsf(v0.w))),
                     fmaxf(fmaxf(fabsf(v1.x), fabsf(v1.y)), fmaxf(fabsf(v1.z), fabsf(v1.w))));
    float am2 = fmaxf(fmaxf(fmaxf(fabsf(v2.x), fabsf(v2.y)), fmaxf(fabsf(v2.z), fabsf(v2.w))),
                      fmaxf(fmaxf(fabsf(v3.x), fabsf(v3.y)), fmaxf(fabsf(v3.z), fabsf(v3.w))));
    am = fmaxf(am, am2);
    uint8_t s = nv_cvt_ue4m3(fminf(am * (1.0f / 6.0f), 448.0f));
    float sq = sm_e4m3[s];
    float inv = (sq > 0.0f) ? (1.0f / sq) : 0.0f;
    q0 = nv_cvt_e2m1x2(v0.x * inv, v0.y * inv)
       | (nv_cvt_e2m1x2(v0.z * inv, v0.w * inv) << 8)
       | (nv_cvt_e2m1x2(v1.x * inv, v1.y * inv) << 16)
       | (nv_cvt_e2m1x2(v1.z * inv, v1.w * inv) << 24);
    q1 = nv_cvt_e2m1x2(v2.x * inv, v2.y * inv)
       | (nv_cvt_e2m1x2(v2.z * inv, v2.w * inv) << 8)
       | (nv_cvt_e2m1x2(v3.x * inv, v3.y * inv) << 16)
       | (nv_cvt_e2m1x2(v3.z * inv, v3.w * inv) << 24);
    sb = s;
}
#endif

__global__ void cu_quant_x_to_nvfp4_k(
    const float* __restrict__ x_f32, uint8_t* __restrict__ x_q, uint8_t* __restrict__ x_s,
    int k_dim, int b_tok)
{
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200 && defined(__CUDA_ARCH_SPECIFIC__)
    int tok = blockIdx.x;
    if (tok >= b_tok) return;
    int tid = threadIdx.x, hw = tid >> 4, sub = tid & 15;
    int nblk16 = k_dim >> 4;
    const float* xrow = x_f32 + (size_t)tok * (size_t)k_dim;
    uint2* q2 = reinterpret_cast<uint2*>(x_q + (size_t)tok * (size_t)(k_dim >> 1));
    uint8_t* sb = x_s + (size_t)tok * (size_t)nblk16;
    for (int bi = hw; bi < nblk16; bi += 16) {
        float v = xrow[bi * 16 + sub];
        float am = fabsf(v);
        am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, 8));
        am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, 4));
        am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, 2));
        am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, 1));
        uint8_t s = nv_cvt_ue4m3(fminf(am * (1.0f / 6.0f), 448.0f));
        float sq = nv_e4m3x2_f2((uint16_t)s).x;
        float inv = (sq > 0.0f) ? (1.0f / sq) : 0.0f;
        float vs = v * inv;
        float vs_hi = __shfl_down_sync(0xffffffffu, vs, 1);
        uint32_t b2 = nv_cvt_e2m1x2(vs, vs_hi) & 0xffu;
        uint32_t b2_2 = __shfl_down_sync(0xffffffffu, b2, 2);
        uint32_t b2_4 = __shfl_down_sync(0xffffffffu, b2, 4);
        uint32_t b2_6 = __shfl_down_sync(0xffffffffu, b2, 6);
        uint32_t w32 = b2 | (b2_2 << 8) | (b2_4 << 16) | (b2_6 << 24);
        uint32_t w32_hi = __shfl_down_sync(0xffffffffu, w32, 8);
        if (sub == 0) {
            q2[bi] = make_uint2(w32, w32_hi);
            sb[bi] = s;
        }
    }
#endif
}

__global__ void cu_quant_mxfp8_to_nvfp4_moe_k(
    const uint8_t* __restrict__ x8, const uint8_t* __restrict__ sx8,
    uint8_t* __restrict__ x_q, uint8_t* __restrict__ x_s,
    int k_dim, int b_tok, int k_sf8_pad)
{
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200 && defined(__CUDA_ARCH_SPECIFIC__)
    int tok = blockIdx.x;
    if (tok >= b_tok) return;
    int tid = threadIdx.x, hw = tid >> 4, sub = tid & 15;
    int nblk16 = k_dim >> 4;
    const uint8_t* xrow = x8 + (size_t)tok * (size_t)k_dim;
    uint2* q2 = reinterpret_cast<uint2*>(x_q + (size_t)tok * (size_t)(k_dim >> 1));
    uint8_t* sb = x_s + (size_t)tok * (size_t)nblk16;
    int rt = tok >> 7, rb = (tok & 127) >> 5, r0 = tok & 31;
    for (int bi = hw; bi < nblk16; bi += 16) {
        int kb8 = bi >> 1;
        size_t sf_idx = (((size_t)rt * (size_t)(k_sf8_pad >> 2) + (size_t)(kb8 >> 2)) * 512u)
                      + (size_t)r0 * 16u + (size_t)rb * 4u + (size_t)(kb8 & 3);
        float sc8 = __uint_as_float((uint32_t)sx8[sf_idx] << 23);
        float v = nv_e4m3x2_f2((uint16_t)xrow[bi * 16 + sub]).x * sc8;
        float am = fabsf(v);
        am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, 8));
        am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, 4));
        am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, 2));
        am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, 1));
        uint8_t s = nv_cvt_ue4m3(fminf(am * (1.0f / 6.0f), 448.0f));
        float sq = nv_e4m3x2_f2((uint16_t)s).x;
        float inv = (sq > 0.0f) ? (1.0f / sq) : 0.0f;
        float vs = v * inv;
        float vs_hi = __shfl_down_sync(0xffffffffu, vs, 1);
        uint32_t b2 = nv_cvt_e2m1x2(vs, vs_hi) & 0xffu;
        uint32_t b2_2 = __shfl_down_sync(0xffffffffu, b2, 2);
        uint32_t b2_4 = __shfl_down_sync(0xffffffffu, b2, 4);
        uint32_t b2_6 = __shfl_down_sync(0xffffffffu, b2, 6);
        uint32_t w32 = b2 | (b2_2 << 8) | (b2_4 << 16) | (b2_6 << 24);
        uint32_t w32_hi = __shfl_down_sync(0xffffffffu, w32, 8);
        if (sub == 0) {
            q2[bi] = make_uint2(w32, w32_hi);
            sb[bi] = s;
        }
    }
#endif
}

static __device__ __forceinline__ float nv_dot_u4_f4(uint4 q4, float sc0, float sc1, const float4* xp, const float* sm_e2m1) {
    float s0 = 0.0f, s1 = 0.0f;
    uint32_t w[4] = {q4.x, q4.y, q4.z, q4.w};
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        uint32_t u = w[i];
        float4 a = xp[i * 2], b = xp[i * 2 + 1];
        float acc = 0.0f;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200 && defined(__CUDA_ARCH_SPECIFIC__)
        float2 w0 = nv_e2m1x2_f2(u), w1 = nv_e2m1x2_f2(u >> 8), w2 = nv_e2m1x2_f2(u >> 16), w3 = nv_e2m1x2_f2(u >> 24);
        acc = fmaf(w0.x, a.x, fmaf(w0.y, a.y, fmaf(w1.x, a.z, fmaf(w1.y, a.w, fmaf(w2.x, b.x, fmaf(w2.y, b.y, fmaf(w3.x, b.z, w3.y * b.w)))))));
#else
        acc = fmaf(sm_e2m1[u & 15u], a.x, fmaf(sm_e2m1[(u >> 4) & 15u], a.y, fmaf(sm_e2m1[(u >> 8) & 15u], a.z, fmaf(sm_e2m1[(u >> 12) & 15u], a.w,
              fmaf(sm_e2m1[(u >> 16) & 15u], b.x, fmaf(sm_e2m1[(u >> 20) & 15u], b.y, fmaf(sm_e2m1[(u >> 24) & 15u], b.z, sm_e2m1[(u >> 28) & 15u] * b.w)))))));
#endif
        if (i < 2) s0 += acc; else s1 += acc;
    }
    return fmaf(s0, sc0, s1 * sc1);
}

static __device__ __forceinline__ float nv_dot_u4_h2(uint4 q4, float sc0, float sc1, const __half2* hp, const float* sm_e2m1) {
    float s0 = 0.0f, s1 = 0.0f;
    uint32_t w[4] = {q4.x, q4.y, q4.z, q4.w};
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        uint32_t u = w[i];
        float2 a = __half22float2(hp[i * 4]), b = __half22float2(hp[i * 4 + 1]), c = __half22float2(hp[i * 4 + 2]), d = __half22float2(hp[i * 4 + 3]);
        float acc = 0.0f;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200 && defined(__CUDA_ARCH_SPECIFIC__)
        float2 w0 = nv_e2m1x2_f2(u), w1 = nv_e2m1x2_f2(u >> 8), w2 = nv_e2m1x2_f2(u >> 16), w3 = nv_e2m1x2_f2(u >> 24);
        acc = fmaf(w0.x, a.x, fmaf(w0.y, a.y, fmaf(w1.x, b.x, fmaf(w1.y, b.y, fmaf(w2.x, c.x, fmaf(w2.y, c.y, fmaf(w3.x, d.x, w3.y * d.y)))))));
#else
        acc = fmaf(sm_e2m1[u & 15u], a.x, fmaf(sm_e2m1[(u >> 4) & 15u], a.y, fmaf(sm_e2m1[(u >> 8) & 15u], b.x, fmaf(sm_e2m1[(u >> 12) & 15u], b.y,
              fmaf(sm_e2m1[(u >> 16) & 15u], c.x, fmaf(sm_e2m1[(u >> 20) & 15u], c.y, fmaf(sm_e2m1[(u >> 24) & 15u], d.x, sm_e2m1[(u >> 28) & 15u] * d.y)))))));
#endif
        if (i < 2) s0 += acc; else s1 += acc;
    }
    return fmaf(s0, sc0, s1 * sc1);
}

__global__ void cu_moe_gu_act_nvfp4_b1_k(
    const uint8_t* __restrict__ w_gate_exps,
    const uint8_t* __restrict__ w_up_exps,
    const float* __restrict__ s2_gate,
    const float* __restrict__ s2_up,
    const float* __restrict__ x_f32,
    const int* __restrict__ d_itop,
    __half* __restrict__ act_f16,
    int n_ff, int k_dim, int topk, int b_cnt, int act_kind)
{
    int pair = blockIdx.y;
    int tid = threadIdx.x;
    int wid = tid >> 5;
    int lane = tid & 31;
    int row = blockIdx.x * 8 + wid;
    if (pair >= b_cnt * topk) return;
    int tok = pair / topk;
    int eid = d_itop[pair];
    if (eid < 0) return;

    __shared__ float sm_e4m3[256];
    __shared__ float sm_e2m1[16];
    __shared__ float sm_x[4096];
    sm_e4m3[tid] = nv_e4m3_to_f32((uint8_t)tid);
    if (tid < 16) sm_e2m1[tid] = nv_e2m1_reg((uint32_t)tid);
    bool use_smx = (k_dim <= 4096);
    if (use_smx) {
        int k4 = k_dim >> 2;
        const float4* xs = reinterpret_cast<const float4*>(x_f32 + (size_t)tok * k_dim);
        float4* xd = reinterpret_cast<float4*>(sm_x);
        for (int i = tid; i < k4; i += 256) xd[i] = xs[i];
    }
    __syncthreads();
    if (row >= n_ff) return;

    size_t rbytes = nv_soa_row_bytes(k_dim);
    size_t ebytes = (size_t)n_ff * rbytes;
    const uint8_t* wg_r = w_gate_exps + (size_t)eid * ebytes + (size_t)row * rbytes;
    const uint8_t* wu_r = w_up_exps + (size_t)eid * ebytes + (size_t)row * rbytes;
    const uint8_t* sg_r = wg_r + (size_t)(k_dim >> 1);
    const uint8_t* su_r = wu_r + (size_t)(k_dim >> 1);
    const float4* x_base = reinterpret_cast<const float4*>(use_smx ? sm_x : (x_f32 + (size_t)tok * k_dim));
    const uint4* wg4 = reinterpret_cast<const uint4*>(wg_r);
    const uint4* wu4 = reinterpret_cast<const uint4*>(wu_r);
    int nblk32 = k_dim >> 5;
    float acc_g = 0.0f, acc_u = 0.0f;
    for (int bi = lane; bi < nblk32; bi += 32) {
        uint4 qg = wg4[bi];
        uint4 qu = wu4[bi];
        float sg0 = sm_e4m3[sg_r[bi * 2]];
        float sg1 = sm_e4m3[sg_r[bi * 2 + 1]];
        float su0 = sm_e4m3[su_r[bi * 2]];
        float su1 = sm_e4m3[su_r[bi * 2 + 1]];
        const float4* xp = x_base + (size_t)bi * 8u;
        acc_g += nv_dot_u4_f4(qg, sg0, sg1, xp, sm_e2m1);
        acc_u += nv_dot_u4_f4(qu, su0, su1, xp, sm_e2m1);
    }
    acc_g = nv_warp_sum32(acc_g) * s2_gate[eid];
    acc_u = nv_warp_sum32(acc_u) * s2_up[eid];
    if (lane == 0) {
        act_f16[(size_t)pair * n_ff + row] = __float2half(nv_act(acc_g, act_kind) * acc_u);
    }
}

__global__ void cu_moe_dn_nvfp4_b1_k(
    const uint8_t* __restrict__ w_down_exps,
    const float* __restrict__ s2_down,
    const __half* __restrict__ act_f16,
    const int* __restrict__ d_itop,
    const float* __restrict__ d_wtop,
    float* __restrict__ out_f32,
    int n_embd, int n_ff, int topk, int b_cnt)
{
    int tok = blockIdx.y;
    int tid = threadIdx.x;
    int hw = tid >> 4;
    int sub = tid & 15;
    int row = blockIdx.x * 16 + hw;
    if (tok >= b_cnt) return;

    __shared__ float sm_e4m3[256];
    __shared__ float sm_e2m1[16];
    __shared__ float sm_act[4096];
    sm_e4m3[tid] = nv_e4m3_to_f32((uint8_t)tid);
    if (tid < 16) sm_e2m1[tid] = nv_e2m1_reg((uint32_t)tid);
    int tot_act = topk * n_ff;
    bool use_sma = (tot_act <= 4096);
    if (use_sma) {
        const __half* asrc = act_f16 + (size_t)tok * topk * n_ff;
        for (int i = tid; i < tot_act; i += 256) sm_act[i] = __half2float(asrc[i]);
    }
    __syncthreads();
    if (row >= n_embd) return;

    size_t rbytes = nv_soa_row_bytes(n_ff);
    size_t ebytes = (size_t)n_embd * rbytes;
    int nblk32 = n_ff >> 5;
    float sum = 0.0f;
    for (int k = 0; k < topk; ++k) {
        int pair = tok * topk + k;
        int eid = d_itop[pair];
        if (eid < 0) continue;
        float wt = d_wtop[pair] * s2_down[eid];
        const uint8_t* wd_r = w_down_exps + (size_t)eid * ebytes + (size_t)row * rbytes;
        const uint8_t* sd_r = wd_r + (size_t)(n_ff >> 1);
        const uint4* wd4 = reinterpret_cast<const uint4*>(wd_r);
        float acc = 0.0f;
        if (use_sma) {
            const float4* xp_base = reinterpret_cast<const float4*>(sm_act + (size_t)k * n_ff);
            for (int bi = sub; bi < nblk32; bi += 16) {
                uint4 qw = wd4[bi];
                float sc0 = sm_e4m3[sd_r[bi * 2]];
                float sc1 = sm_e4m3[sd_r[bi * 2 + 1]];
                acc += nv_dot_u4_f4(qw, sc0, sc1, xp_base + (size_t)bi * 8u, sm_e2m1);
            }
        } else {
            const __half2* hp_base = reinterpret_cast<const __half2*>(act_f16 + (size_t)pair * n_ff);
            for (int bi = sub; bi < nblk32; bi += 16) {
                uint4 qw = wd4[bi];
                float sc0 = sm_e4m3[sd_r[bi * 2]];
                float sc1 = sm_e4m3[sd_r[bi * 2 + 1]];
                acc += nv_dot_u4_h2(qw, sc0, sc1, hp_base + (size_t)bi * 16u, sm_e2m1);
            }
        }
        sum = fmaf(wt, nv_warp_sum16(acc), sum);
    }
    if (sub == 0) out_f32[(size_t)tok * n_embd + row] = sum;
}

__global__ void __launch_bounds__(256, 2) cu_moe_gu_act_nvfp4_grouped_k(
    const uint8_t* __restrict__ w_gate_exps,
    const uint8_t* __restrict__ w_up_exps,
    const float* __restrict__ s2_gate,
    const float* __restrict__ s2_up,
    const float* __restrict__ x_f32,
    const int* __restrict__ d_act_exps,
    const int* __restrict__ d_exp_offsets,
    const int* __restrict__ d_exp_pairs,
    const int* __restrict__ d_n_act,
    __half* __restrict__ act_f16,
    int n_ff, int k_dim, int topk, int act_kind)
{
    int ai = blockIdx.y;
    if (ai >= d_n_act[0]) return;
    int eid = d_act_exps[ai];
    int p0 = d_exp_offsets[ai];
    int p1 = d_exp_offsets[ai + 1];
    if (p0 >= p1) return;
    int tid = threadIdx.x;
    int wid = tid >> 5;
    int lane = tid & 31;
    int row = blockIdx.x * 8 + wid;

    __shared__ int sm_pairs[4];
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200 && defined(__CUDA_ARCH_SPECIFIC__)
    __shared__ __half sm_x[4][2048];
    const float* sm_e2m1 = nullptr;
    constexpr int KSTEP = 2048;
#else
    __shared__ float sm_e4m3[256];
    __shared__ float sm_e2m1[16];
    __shared__ __half sm_x[4][1024];
    sm_e4m3[tid] = nv_e4m3_to_f32((uint8_t)tid);
    if (tid < 16) sm_e2m1[tid] = nv_e2m1_reg((uint32_t)tid);
    __syncthreads();
    constexpr int KSTEP = 1024;
#endif

    size_t rbytes = nv_soa_row_bytes(k_dim);
    size_t ebytes = (size_t)n_ff * rbytes;
    bool r_ok = (row < n_ff);
    const uint8_t* wg_r = r_ok ? (w_gate_exps + (size_t)eid * ebytes + (size_t)row * rbytes) : nullptr;
    const uint8_t* wu_r = r_ok ? (w_up_exps + (size_t)eid * ebytes + (size_t)row * rbytes) : nullptr;
    const uint8_t* sg_r = r_ok ? (wg_r + (size_t)(k_dim >> 1)) : nullptr;
    const uint8_t* su_r = r_ok ? (wu_r + (size_t)(k_dim >> 1)) : nullptr;
    const uint4* wg4 = reinterpret_cast<const uint4*>(wg_r);
    const uint4* wu4 = reinterpret_cast<const uint4*>(wu_r);
    float g2 = s2_gate[eid], u2 = s2_up[eid];

    for (int cur = p0; cur < p1; cur += 4) {
        int cnt = min(4, p1 - cur);
        if (tid < 4) sm_pairs[tid] = (tid < cnt) ? d_exp_pairs[cur + tid] : 0;
        __syncthreads();
        float ag[4] = {0.0f, 0.0f, 0.0f, 0.0f}, au[4] = {0.0f, 0.0f, 0.0f, 0.0f};

        for (int k0 = 0; k0 < k_dim; k0 += KSTEP) {
            int kc = min(KSTEP, k_dim - k0);
            int kc4 = kc >> 2;
            for (int idx = tid; idx < cnt * kc4; idx += 256) {
                int m = idx / kc4;
                int c4 = idx % kc4;
                int tok = sm_pairs[m] / topk;
                float4 fv = *reinterpret_cast<const float4*>(x_f32 + (size_t)tok * k_dim + k0 + c4 * 4);
                __half2* dp = reinterpret_cast<__half2*>(&sm_x[m][c4 * 4]);
                dp[0] = __float22half2_rn(make_float2(fv.x, fv.y));
                dp[1] = __float22half2_rn(make_float2(fv.z, fv.w));
            }
            __syncthreads();
            if (r_ok) {
                int nb32 = kc >> 5;
                int bbase = k0 >> 5;
                for (int lb = lane; lb < nb32; lb += 32) {
                    int bi = bbase + lb;
                    uint4 qg = wg4[bi];
                    uint4 qu = wu4[bi];
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200 && defined(__CUDA_ARCH_SPECIFIC__)
                    float2 sgf = nv_e4m3x2_f2(reinterpret_cast<const uint16_t*>(sg_r)[bi]);
                    float2 suf = nv_e4m3x2_f2(reinterpret_cast<const uint16_t*>(su_r)[bi]);
                    float sg0 = sgf.x, sg1 = sgf.y, su0 = suf.x, su1 = suf.y;
#else
                    float sg0 = sm_e4m3[sg_r[bi * 2]], sg1 = sm_e4m3[sg_r[bi * 2 + 1]];
                    float su0 = sm_e4m3[su_r[bi * 2]], su1 = sm_e4m3[su_r[bi * 2 + 1]];
#endif
                    for (int m = 0; m < cnt; ++m) {
                        const __half2* hp = reinterpret_cast<const __half2*>(sm_x[m]) + (size_t)lb * 16u;
                        ag[m] += nv_dot_u4_h2(qg, sg0, sg1, hp, sm_e2m1);
                        au[m] += nv_dot_u4_h2(qu, su0, su1, hp, sm_e2m1);
                    }
                }
            }
            if (k0 + KSTEP < k_dim) __syncthreads();
        }
        if (r_ok) {
            for (int m = 0; m < cnt; ++m) {
                float gv = nv_warp_sum32(ag[m]) * g2, uv = nv_warp_sum32(au[m]) * u2;
                if (lane == 0) act_f16[(size_t)sm_pairs[m] * n_ff + row] = __float2half(nv_act(gv, act_kind) * uv);
            }
        }
        if (cur + 4 < p1) __syncthreads();
    }
}

__global__ void __launch_bounds__(256, 3) cu_moe_dn_nvfp4_grouped_k(
    const uint8_t* __restrict__ w_down_exps, const float* __restrict__ s2_down,
    const __half* __restrict__ act_f16, const float* __restrict__ d_wtop,
    const int* __restrict__ d_act_exps, const int* __restrict__ d_exp_offsets,
    const int* __restrict__ d_exp_pairs, const int* __restrict__ d_n_act,
    __half* __restrict__ slots_f16, float* __restrict__ out_f32, int n_embd, int n_ff, int topk)
{
    int ai = blockIdx.y;
    if (ai >= d_n_act[0]) return;
    int eid = d_act_exps[ai];
    int p0 = d_exp_offsets[ai];
    int p1 = d_exp_offsets[ai + 1];
    if (p0 >= p1) return;
    int tid = threadIdx.x;
    int hw = tid >> 4;
    int sub = tid & 15;
    int row = blockIdx.x * 16 + hw;

    __shared__ int sm_pairs[4];
    __shared__ __half sm_x[4][512];
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200 && defined(__CUDA_ARCH_SPECIFIC__)
    const float* sm_e2m1 = nullptr;
#else
    __shared__ float sm_e4m3[256];
    __shared__ float sm_e2m1[16];
    sm_e4m3[tid] = nv_e4m3_to_f32((uint8_t)tid);
    if (tid < 16) sm_e2m1[tid] = nv_e2m1_reg((uint32_t)tid);
    __syncthreads();
#endif

    size_t rbytes = nv_soa_row_bytes(n_ff);
    size_t ebytes = (size_t)n_embd * rbytes;
    bool r_ok = (row < n_embd);
    const uint8_t* wd_r = r_ok ? (w_down_exps + (size_t)eid * ebytes + (size_t)row * rbytes) : nullptr;
    const uint8_t* sd_r = r_ok ? (wd_r + (size_t)(n_ff >> 1)) : nullptr;
    const uint4* wd4 = reinterpret_cast<const uint4*>(wd_r);
    float d2 = s2_down[eid];

    for (int cur = p0; cur < p1; cur += 4) {
        int cnt = min(4, p1 - cur);
        if (tid < 4) sm_pairs[tid] = (tid < cnt) ? d_exp_pairs[cur + tid] : 0;
        __syncthreads();
        float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};

        for (int k0 = 0; k0 < n_ff; k0 += 512) {
            int kc = min(512, n_ff - k0);
            int kc8 = kc >> 3;
            for (int idx = tid; idx < cnt * kc8; idx += 256) {
                int m = idx / kc8;
                int c8 = idx % kc8;
                reinterpret_cast<uint4*>(sm_x[m])[c8] =
                    *reinterpret_cast<const uint4*>(act_f16 + (size_t)sm_pairs[m] * n_ff + k0 + c8 * 8);
            }
            __syncthreads();
            if (r_ok) {
                int nb32 = kc >> 5;
                int bbase = k0 >> 5;
                if (sub < nb32) {
                    int bi = bbase + sub;
                    uint4 qw = wd4[bi];
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200 && defined(__CUDA_ARCH_SPECIFIC__)
                    float2 scf = nv_e4m3x2_f2(reinterpret_cast<const uint16_t*>(sd_r)[bi]);
                    float sc0 = scf.x, sc1 = scf.y;
#else
                    float sc0 = sm_e4m3[sd_r[bi * 2]];
                    float sc1 = sm_e4m3[sd_r[bi * 2 + 1]];
#endif
                    for (int m = 0; m < cnt; ++m) {
                        const __half2* hp = reinterpret_cast<const __half2*>(sm_x[m]) + (size_t)sub * 16u;
                        acc[m] += nv_dot_u4_h2(qw, sc0, sc1, hp, sm_e2m1);
                    }
                }
            }
            if (k0 + 512 < n_ff) __syncthreads();
        }
        if (r_ok) {
            for (int m = 0; m < cnt; ++m) {
                float v = nv_warp_sum16(acc[m]) * d2;
                if (sub == 0) {
                    int pr = sm_pairs[m];
                    float sv = d_wtop[pr] * v;
                    if (slots_f16 != nullptr) slots_f16[(size_t)pr * n_embd + row] = __float2half(sv);
                    else atomicAdd(&out_f32[(size_t)(pr / topk) * n_embd + row], sv);
                }
            }
        }
        if (cur + 4 < p1) __syncthreads();
    }
}

template <int BN_T>
__global__ __launch_bounds__(256, 2) void cu_moe_gu_act_wmma_nvfp4_k(
    const uint8_t* __restrict__ w_gate_exps,
    const uint8_t* __restrict__ w_up_exps,
    const float* __restrict__ s2_gate,
    const float* __restrict__ s2_up,
    const float* __restrict__ x_f32,
    const uint8_t* __restrict__ x_q,
    const uint8_t* __restrict__ x_s,
    const int* __restrict__ d_act_exps,
    const int* __restrict__ d_exp_offsets,
    const int* __restrict__ d_exp_pairs,
    const int* __restrict__ d_n_act,
    __half* __restrict__ act_f16,
    uint8_t* __restrict__ act_q,
    uint8_t* __restrict__ act_s,
    const int* __restrict__ d_tile_ai,
    const int* __restrict__ d_tile_cur,
    const int* __restrict__ d_tot_tiles,
    int n_ff, int k_dim, int topk, int act_kind)
{
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200 && defined(__CUDA_ARCH_SPECIFIC__)
    constexpr int BN = BN_T * 16;
    constexpr int HBN = BN / 2;
    int n_tile, ai, p0, p1;
    if (d_tile_ai != nullptr) {
        n_tile = blockIdx.x;
        int tile_idx = blockIdx.y;
        if (tile_idx >= d_tot_tiles[0]) return;
        ai = d_tile_ai[tile_idx];
        p0 = d_tile_cur[tile_idx];
        p1 = min(p0 + BN, d_exp_offsets[ai + 1]);
    } else {
        n_tile = blockIdx.x;
        ai = blockIdx.y;
        if (ai >= d_n_act[0]) return;
        p0 = d_exp_offsets[ai];
        p1 = d_exp_offsets[ai + 1];
    }
    int row_base = n_tile * 64;
    if (row_base >= n_ff || p0 >= p1) return;
    int eid = d_act_exps[ai];
    int tid = threadIdx.x;
    int wid = tid >> 5;
    int lane = tid & 31;
    int wm = wid & 3;
    int wn = wid >> 2;
    int gid = lane >> 2;
    int tid4 = lane & 3;
    int r_l = tid >> 2;
    int c_l = tid & 3;
    int wr0 = wm * 16 + gid;
    int wr1 = wr0 + 8;

    size_t rbytes = nv_soa_row_bytes(k_dim);
    size_t ebytes = (size_t)n_ff * rbytes;
    const uint8_t* wg_r = w_gate_exps + (size_t)eid * ebytes + (size_t)(row_base + r_l) * rbytes;
    const uint8_t* wu_r = w_up_exps + (size_t)eid * ebytes + (size_t)(row_base + r_l) * rbytes;
    const uint8_t* sg_r = wg_r + (size_t)(k_dim >> 1);
    const uint8_t* su_r = wu_r + (size_t)(k_dim >> 1);
    float g2 = s2_gate[eid], u2 = s2_up[eid];

    __shared__ float sm_e4m3[256];
    __shared__ int sm_pairs[BN];
    __shared__ union {
        struct {
            uint32_t wg[2][64][16];
            uint32_t wu[2][64][16];
            uint32_t x[2][BN][16];
            uint8_t sg[2][64][8];
            uint8_t su[2][64][8];
            uint8_t sx[2][BN][8];
        } inp;
        float act[BN][65];
    } sm;

    if (x_q == nullptr) {
        sm_e4m3[tid] = nv_e4m3_to_f32((uint8_t)tid);
        __syncthreads();
    }

    size_t xq_stride = (size_t)(k_dim >> 1);
    size_t xs_stride = (size_t)(k_dim >> 4);
    int n_steps = k_dim >> 7;
    int swz_c = c_l ^ (r_l & 3);
    for (int cur = p0; cur < p1; cur += BN) {
        int cnt = min(BN, p1 - cur);
        if (tid < BN) sm_pairs[tid] = (tid < cnt) ? d_exp_pairs[cur + tid] : 0;
        __syncthreads();
        float ag0[BN_T], ag1[BN_T], ag2[BN_T], ag3[BN_T], au0[BN_T], au1[BN_T], au2[BN_T], au3[BN_T];
#pragma unroll
        for (int ti = 0; ti < BN_T; ++ti) {
            ag0[ti] = 0.0f; ag1[ti] = 0.0f; ag2[ti] = 0.0f; ag3[ti] = 0.0f;
            au0[ti] = 0.0f; au1[ti] = 0.0f; au2[ti] = 0.0f; au3[ti] = 0.0f;
        }
        int tok_l = (r_l < cnt) ? (sm_pairs[r_l] / topk) : 0;
        int tok_l1 = (BN == 128 && r_l + 64 < cnt) ? (sm_pairs[r_l + 64] / topk) : 0;
        bool active_w = (wn == 0 || cnt > HBN);

        auto load_x_row = [&](int st, int step, int row_idx, int tok_idx, bool valid) {
            int k0 = step << 7;
            size_t qoff = (size_t)(k0 >> 1) + (size_t)c_l * 16u;
            if (valid) {
                if (x_q != nullptr) {
                    uint32_t dx = static_cast<uint32_t>(__cvta_generic_to_shared(&sm.inp.x[st][row_idx][swz_c * 4]));
                    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" :: "r"(dx), "l"(x_q + (size_t)tok_idx * xq_stride + qoff));
                    if (c_l == 0) nv_cp_async8(&sm.inp.sx[st][row_idx][0], x_s + (size_t)tok_idx * xs_stride + (k0 >> 4));
                } else {
                    const float4* xp = reinterpret_cast<const float4*>(x_f32 + (size_t)tok_idx * k_dim + k0 + c_l * 32);
                    uint32_t xq0, xq1, xq2, xq3; uint8_t xs0, xs1;
                    nv_quant16_f32_to_fp4(xp[0], xp[1], xp[2], xp[3], sm_e4m3, xq0, xq1, xs0);
                    nv_quant16_f32_to_fp4(xp[4], xp[5], xp[6], xp[7], sm_e4m3, xq2, xq3, xs1);
                    uint32_t* dx = &sm.inp.x[st][row_idx][swz_c * 4];
                    dx[0] = xq0; dx[1] = xq1; dx[2] = xq2; dx[3] = xq3;
                    sm.inp.sx[st][row_idx][c_l * 2] = xs0; sm.inp.sx[st][row_idx][c_l * 2 + 1] = xs1;
                }
            } else {
                *reinterpret_cast<uint4*>(&sm.inp.x[st][row_idx][swz_c * 4]) = make_uint4(0u, 0u, 0u, 0u);
                *reinterpret_cast<uint16_t*>(&sm.inp.sx[st][row_idx][c_l * 2]) = 0u;
            }
        };

        auto load_stage = [&](int st, int step) {
            int k0 = step << 7;
            size_t qoff = (size_t)(k0 >> 1) + (size_t)c_l * 16u;
            uint32_t dwg = static_cast<uint32_t>(__cvta_generic_to_shared(&sm.inp.wg[st][r_l][swz_c * 4]));
            uint32_t dwu = static_cast<uint32_t>(__cvta_generic_to_shared(&sm.inp.wu[st][r_l][swz_c * 4]));
            asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" :: "r"(dwg), "l"(wg_r + qoff));
            asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" :: "r"(dwu), "l"(wu_r + qoff));
            if (c_l == 0) nv_cp_async8(&sm.inp.sg[st][r_l][0], sg_r + (k0 >> 4));
            else if (c_l == 1) nv_cp_async8(&sm.inp.su[st][r_l][0], su_r + (k0 >> 4));
            load_x_row(st, step, r_l, tok_l, r_l < cnt);
            if constexpr (BN == 128) {
                load_x_row(st, step, r_l + 64, tok_l1, r_l + 64 < cnt);
            }
            asm volatile("cp.async.commit_group;\n" ::);
        };

        if (n_steps > 0) load_stage(0, 0);
        for (int step = 0; step < n_steps; ++step) {
            int st = step & 1;
            if (step + 1 < n_steps) {
                load_stage(st ^ 1, step + 1);
                asm volatile("cp.async.wait_group 1;\n" ::);
            } else {
                asm volatile("cp.async.wait_group 0;\n" ::);
            }
            __syncthreads();
            if (active_w) {
#pragma unroll
                for (int ks = 0; ks < 2; ++ks) {
                    int so = ks * 4;
                    int ar = wm * 16 + (lane & 15);
                    int ac = ks * 2 + (lane >> 4);
                    uint32_t g_addr = static_cast<uint32_t>(__cvta_generic_to_shared(&sm.inp.wg[st][ar][(ac ^ (ar & 3)) * 4]));
                    uint32_t u_addr = static_cast<uint32_t>(__cvta_generic_to_shared(&sm.inp.wu[st][ar][(ac ^ (ar & 3)) * 4]));
                    uint32_t ga0, ga1, ga2, ga3, ua0, ua1, ua2, ua3;
                    asm volatile("ldmatrix.sync.aligned.x4.m8n8.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                        : "=r"(ga0), "=r"(ga1), "=r"(ga2), "=r"(ga3) : "r"(g_addr));
                    asm volatile("ldmatrix.sync.aligned.x4.m8n8.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                        : "=r"(ua0), "=r"(ua1), "=r"(ua2), "=r"(ua3) : "r"(u_addr));
                    uint32_t sga = (tid4 == 0) ? *reinterpret_cast<const uint32_t*>(&sm.inp.sg[st][wr0][so])
                                 : ((tid4 == 1) ? *reinterpret_cast<const uint32_t*>(&sm.inp.sg[st][wr1][so]) : 0u);
                    uint32_t sua = (tid4 == 0) ? *reinterpret_cast<const uint32_t*>(&sm.inp.su[st][wr0][so])
                                 : ((tid4 == 1) ? *reinterpret_cast<const uint32_t*>(&sm.inp.su[st][wr1][so]) : 0u);
#pragma unroll
                    for (int ti = 0; ti < BN_T; ti += 2) {
                        if (wn * HBN + ti * 8 >= cnt) break;
                        int br = wn * HBN + (ti + (lane >> 4)) * 8 + (lane & 7);
                        int bc = ks * 2 + ((lane >> 3) & 1);
                        uint32_t ba = static_cast<uint32_t>(__cvta_generic_to_shared(&sm.inp.x[st][br][(bc ^ (br & 3)) * 4]));
                        uint32_t b00, b10, b01, b11;
                        asm volatile("ldmatrix.sync.aligned.x4.m8n8.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                            : "=r"(b00), "=r"(b10), "=r"(b01), "=r"(b11) : "r"(ba));
                        int tb0 = wn * HBN + ti * 8 + gid;
                        uint32_t sxb0 = (tid4 == 0) ? *reinterpret_cast<const uint32_t*>(&sm.inp.sx[st][tb0][so]) : 0u;
                        asm volatile(
                            "mma.sync.aligned.m16n8k64.row.col.kind::mxf4nvf4.block_scale.scale_vec::4X.f32.e2m1.e2m1.f32.ue4m3 "
                            "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13}, %14, {0, 0}, %15, {0, 0};\n"
                            : "=f"(ag0[ti]), "=f"(ag1[ti]), "=f"(ag2[ti]), "=f"(ag3[ti])
                            : "r"(ga0), "r"(ga1), "r"(ga2), "r"(ga3), "r"(b00), "r"(b10),
                              "f"(ag0[ti]), "f"(ag1[ti]), "f"(ag2[ti]), "f"(ag3[ti]), "r"(sga), "r"(sxb0));
                        asm volatile(
                            "mma.sync.aligned.m16n8k64.row.col.kind::mxf4nvf4.block_scale.scale_vec::4X.f32.e2m1.e2m1.f32.ue4m3 "
                            "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13}, %14, {0, 0}, %15, {0, 0};\n"
                            : "=f"(au0[ti]), "=f"(au1[ti]), "=f"(au2[ti]), "=f"(au3[ti])
                            : "r"(ua0), "r"(ua1), "r"(ua2), "r"(ua3), "r"(b00), "r"(b10),
                              "f"(au0[ti]), "f"(au1[ti]), "f"(au2[ti]), "f"(au3[ti]), "r"(sua), "r"(sxb0));
                        if (wn * HBN + (ti + 1) * 8 < cnt) {
                            int tb1 = tb0 + 8;
                            uint32_t sxb1 = (tid4 == 0) ? *reinterpret_cast<const uint32_t*>(&sm.inp.sx[st][tb1][so]) : 0u;
                            asm volatile(
                                "mma.sync.aligned.m16n8k64.row.col.kind::mxf4nvf4.block_scale.scale_vec::4X.f32.e2m1.e2m1.f32.ue4m3 "
                                "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13}, %14, {0, 0}, %15, {0, 0};\n"
                                : "=f"(ag0[ti + 1]), "=f"(ag1[ti + 1]), "=f"(ag2[ti + 1]), "=f"(ag3[ti + 1])
                                : "r"(ga0), "r"(ga1), "r"(ga2), "r"(ga3), "r"(b01), "r"(b11),
                                  "f"(ag0[ti + 1]), "f"(ag1[ti + 1]), "f"(ag2[ti + 1]), "f"(ag3[ti + 1]), "r"(sga), "r"(sxb1));
                            asm volatile(
                                "mma.sync.aligned.m16n8k64.row.col.kind::mxf4nvf4.block_scale.scale_vec::4X.f32.e2m1.e2m1.f32.ue4m3 "
                                "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13}, %14, {0, 0}, %15, {0, 0};\n"
                                : "=f"(au0[ti + 1]), "=f"(au1[ti + 1]), "=f"(au2[ti + 1]), "=f"(au3[ti + 1])
                                : "r"(ua0), "r"(ua1), "r"(ua2), "r"(ua3), "r"(b01), "r"(b11),
                                  "f"(au0[ti + 1]), "f"(au1[ti + 1]), "f"(au2[ti + 1]), "f"(au3[ti + 1]), "r"(sua), "r"(sxb1));
                        }
                    }
                }
            }
            __syncthreads();
        }
        if (active_w) {
#pragma unroll
            for (int ti = 0; ti < BN_T; ++ti) {
                int t0 = wn * HBN + ti * 8 + tid4 * 2;
                int t1 = t0 + 1;
                if (t0 < cnt) {
                    sm.act[t0][wr0] = nv_act(ag0[ti] * g2, act_kind) * (au0[ti] * u2);
                    sm.act[t0][wr1] = nv_act(ag2[ti] * g2, act_kind) * (au2[ti] * u2);
                }
                if (t1 < cnt) {
                    sm.act[t1][wr0] = nv_act(ag1[ti] * g2, act_kind) * (au1[ti] * u2);
                    sm.act[t1][wr1] = nv_act(ag3[ti] * g2, act_kind) * (au3[ti] * u2);
                }
            }
        }
        __syncthreads();
        if (act_q != nullptr) {
            int half_id = lane >> 4;
            int sub16 = lane & 15;
            size_t aq_stride = (size_t)(n_ff >> 1);
            size_t as_stride = (size_t)(n_ff >> 4);
            for (int m = wid; m < cnt; m += 8) {
                int pr = sm_pairs[m];
                uint8_t* dq = act_q + (size_t)pr * aq_stride + (size_t)(row_base >> 1);
                uint8_t* ds = act_s + (size_t)pr * as_stride + (size_t)(row_base >> 4);
#pragma unroll
                for (int pass = 0; pass < 2; ++pass) {
                    int b_idx = pass * 2 + half_id;
                    float v = sm.act[m][b_idx * 16 + sub16];
                    float am = fabsf(v);
                    am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, 8));
                    am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, 4));
                    am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, 2));
                    am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, 1));
                    uint8_t sb = nv_cvt_ue4m3(fminf(am * (1.0f / 6.0f), 448.0f));
                    float sq = nv_e4m3x2_f2(sb).x;
                    float inv = (sq > 0.0f) ? (1.0f / sq) : 0.0f;
                    float vs = v * inv;
                    float vs_hi = __shfl_down_sync(0xffffffffu, vs, 1);
                    uint32_t b2 = nv_cvt_e2m1x2(vs, vs_hi) & 0xffu;
                    uint32_t b2_2 = __shfl_down_sync(0xffffffffu, b2, 2);
                    uint32_t b2_4 = __shfl_down_sync(0xffffffffu, b2, 4);
                    uint32_t b2_6 = __shfl_down_sync(0xffffffffu, b2, 6);
                    uint32_t w32 = b2 | (b2_2 << 8) | (b2_4 << 16) | (b2_6 << 24);
                    uint32_t w32_hi = __shfl_down_sync(0xffffffffu, w32, 8);
                    if (sub16 == 0) {
                        *reinterpret_cast<uint2*>(dq + b_idx * 8) = make_uint2(w32, w32_hi);
                        ds[b_idx] = sb;
                    }
                }
            }
        } else {
            for (int m = wid; m < cnt; m += 8) {
                __half* dst = act_f16 + (size_t)sm_pairs[m] * n_ff + row_base;
                dst[lane] = __float2half(sm.act[m][lane]);
                dst[lane + 32] = __float2half(sm.act[m][lane + 32]);
            }
        }
        __syncthreads();
    }
#elif defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    int n_tile = blockIdx.x;
    int ai = blockIdx.y;
    int row_base = n_tile * 64;
    if (row_base >= n_ff || ai >= d_n_act[0]) return;
    int eid = d_act_exps[ai];
    int p0 = d_exp_offsets[ai];
    int p1 = d_exp_offsets[ai + 1];
    if (p0 >= p1) return;
    int tid = threadIdx.x;
    int wid = tid >> 5;
    int lane = tid & 31;
    int wm = wid & 3;
    int wn = wid >> 2;
    int gid = lane >> 2;
    int tid4 = lane & 3;
    int r_l = tid >> 2;
    int c_l = tid & 3;
    int wr0 = wm * 16 + gid;
    int wr1 = wr0 + 8;

    size_t rbytes = nv_soa_row_bytes(k_dim);
    size_t ebytes = (size_t)n_ff * rbytes;
    const uint8_t* wg_r = w_gate_exps + (size_t)eid * ebytes + (size_t)(row_base + r_l) * rbytes;
    const uint8_t* wu_r = w_up_exps + (size_t)eid * ebytes + (size_t)(row_base + r_l) * rbytes;
    const uint8_t* sg_r = wg_r + (size_t)(k_dim >> 1);
    const uint8_t* su_r = wu_r + (size_t)(k_dim >> 1);
    float g2 = s2_gate[eid], u2 = s2_up[eid];

    __shared__ __half sm_e4m3_h[256];
    __shared__ __half2 sm_e2m1_p[256];
    __shared__ int sm_pairs[64];
    __shared__ union {
        struct {
            __half wg[64][72];
            __half wu[64][72];
            __half x[64][72];
        } inp;
        float act[64][65];
    } sm;

    sm_e4m3_h[tid] = __float2half(nv_e4m3_to_f32((uint8_t)tid));
    sm_e2m1_p[tid] = __float22half2_rn(make_float2(nv_e2m1_reg((uint32_t)(tid & 15)), nv_e2m1_reg((uint32_t)(tid >> 4))));
    __syncthreads();

    for (int cur = p0; cur < p1; cur += 64) {
        int cnt = min(64, p1 - cur);
        if (tid < 64) sm_pairs[tid] = (tid < cnt) ? d_exp_pairs[cur + tid] : 0;
        __syncthreads();
        float ag0[4], ag1[4], ag2[4], ag3[4], au0[4], au1[4], au2[4], au3[4];
#pragma unroll
        for (int ti = 0; ti < 4; ++ti) {
            ag0[ti] = 0.0f; ag1[ti] = 0.0f; ag2[ti] = 0.0f; ag3[ti] = 0.0f;
            au0[ti] = 0.0f; au1[ti] = 0.0f; au2[ti] = 0.0f; au3[ti] = 0.0f;
        }
        int tok_l = (r_l < cnt) ? (sm_pairs[r_l] / topk) : 0;
        bool active_w = (wn == 0 || cnt > 32);

        for (int k0 = 0; k0 < k_dim; k0 += 64) {
            int bi16 = (k0 >> 4) + c_l;
            uint2 qg = reinterpret_cast<const uint2*>(wg_r)[bi16];
            uint2 qu = reinterpret_cast<const uint2*>(wu_r)[bi16];
            __half2 scg2 = __half2half2(sm_e4m3_h[sg_r[bi16]]);
            __half2 scu2 = __half2half2(sm_e4m3_h[su_r[bi16]]);
            __half2* dg2 = reinterpret_cast<__half2*>(&sm.inp.wg[r_l][c_l * 16]);
            __half2* du2 = reinterpret_cast<__half2*>(&sm.inp.wu[r_l][c_l * 16]);
            uint32_t gw[2] = {qg.x, qg.y}, uw[2] = {qu.x, qu.y};
#pragma unroll
            for (int w = 0; w < 2; ++w) {
                uint32_t gv = gw[w], uv = uw[w];
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    int s = j * 8;
                    dg2[w * 4 + j] = __hmul2(sm_e2m1_p[(gv >> s) & 255u], scg2);
                    du2[w * 4 + j] = __hmul2(sm_e2m1_p[(uv >> s) & 255u], scu2);
                }
            }
            __half2* dx = reinterpret_cast<__half2*>(&sm.inp.x[r_l][c_l * 16]);
            if (r_l < cnt) {
                const float4* xp = reinterpret_cast<const float4*>(x_f32 + (size_t)tok_l * k_dim + k0 + c_l * 16);
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    float4 fv = xp[j];
                    dx[j * 2] = __float22half2_rn(make_float2(fv.x, fv.y));
                    dx[j * 2 + 1] = __float22half2_rn(make_float2(fv.z, fv.w));
                }
            } else {
                __half2 z = __float2half2_rn(0.0f);
#pragma unroll
                for (int j = 0; j < 8; ++j) dx[j] = z;
            }
            __syncthreads();
            if (active_w) {
#pragma unroll
                for (int ks = 0; ks < 64; ks += 16) {
                    uint32_t ga0 = *reinterpret_cast<const uint32_t*>(&sm.inp.wg[wr0][ks + tid4 * 2]);
                    uint32_t ga1 = *reinterpret_cast<const uint32_t*>(&sm.inp.wg[wr1][ks + tid4 * 2]);
                    uint32_t ga2 = *reinterpret_cast<const uint32_t*>(&sm.inp.wg[wr0][ks + 8 + tid4 * 2]);
                    uint32_t ga3 = *reinterpret_cast<const uint32_t*>(&sm.inp.wg[wr1][ks + 8 + tid4 * 2]);
                    uint32_t ua0 = *reinterpret_cast<const uint32_t*>(&sm.inp.wu[wr0][ks + tid4 * 2]);
                    uint32_t ua1 = *reinterpret_cast<const uint32_t*>(&sm.inp.wu[wr1][ks + tid4 * 2]);
                    uint32_t ua2 = *reinterpret_cast<const uint32_t*>(&sm.inp.wu[wr0][ks + 8 + tid4 * 2]);
                    uint32_t ua3 = *reinterpret_cast<const uint32_t*>(&sm.inp.wu[wr1][ks + 8 + tid4 * 2]);
#pragma unroll
                    for (int ti = 0; ti < 4; ++ti) {
                        int tb = wn * 32 + ti * 8;
                        uint32_t b0 = *reinterpret_cast<const uint32_t*>(&sm.inp.x[tb + gid][ks + tid4 * 2]);
                        uint32_t b1 = *reinterpret_cast<const uint32_t*>(&sm.inp.x[tb + gid][ks + 8 + tid4 * 2]);
                        asm volatile(
                            "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
                            "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13};\n"
                            : "=f"(ag0[ti]), "=f"(ag1[ti]), "=f"(ag2[ti]), "=f"(ag3[ti])
                            : "r"(ga0), "r"(ga1), "r"(ga2), "r"(ga3), "r"(b0), "r"(b1),
                              "f"(ag0[ti]), "f"(ag1[ti]), "f"(ag2[ti]), "f"(ag3[ti]));
                        asm volatile(
                            "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
                            "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13};\n"
                            : "=f"(au0[ti]), "=f"(au1[ti]), "=f"(au2[ti]), "=f"(au3[ti])
                            : "r"(ua0), "r"(ua1), "r"(ua2), "r"(ua3), "r"(b0), "r"(b1),
                              "f"(au0[ti]), "f"(au1[ti]), "f"(au2[ti]), "f"(au3[ti]));
                    }
                }
            }
            __syncthreads();
        }
        if (active_w) {
#pragma unroll
            for (int ti = 0; ti < 4; ++ti) {
                int t0 = wn * 32 + ti * 8 + tid4 * 2;
                int t1 = t0 + 1;
                if (t0 < cnt) {
                    sm.act[t0][wr0] = nv_act(ag0[ti] * g2, act_kind) * (au0[ti] * u2);
                    sm.act[t0][wr1] = nv_act(ag2[ti] * g2, act_kind) * (au2[ti] * u2);
                }
                if (t1 < cnt) {
                    sm.act[t1][wr0] = nv_act(ag1[ti] * g2, act_kind) * (au1[ti] * u2);
                    sm.act[t1][wr1] = nv_act(ag3[ti] * g2, act_kind) * (au3[ti] * u2);
                }
            }
        }
        __syncthreads();
        for (int m = wid; m < cnt; m += 8) {
            __half* dst = act_f16 + (size_t)sm_pairs[m] * n_ff + row_base;
            dst[lane] = __float2half(sm.act[m][lane]);
            dst[lane + 32] = __float2half(sm.act[m][lane + 32]);
        }
        __syncthreads();
    }
#endif
}

template <int BN_T>
__global__ void cu_moe_dn_wmma_nvfp4_k(
    const uint8_t* __restrict__ w_down_exps, const float* __restrict__ s2_down,
    const __half* __restrict__ act_f16, const uint8_t* __restrict__ act_q, const uint8_t* __restrict__ act_s,
    const float* __restrict__ d_wtop, const int* __restrict__ d_act_exps, const int* __restrict__ d_exp_offsets,
    const int* __restrict__ d_exp_pairs, const int* __restrict__ d_n_act,
    __half* __restrict__ slots_f16, float* __restrict__ out_f32, int n_embd, int n_ff, int topk)
{
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200 && defined(__CUDA_ARCH_SPECIFIC__)
    constexpr int BN = BN_T * 16;
    constexpr int HBN = BN / 2;
    int n_tile = blockIdx.x;
    int ai = blockIdx.y;
    int row_base = n_tile * 64;
    if (row_base >= n_embd || ai >= d_n_act[0]) return;
    int eid = d_act_exps[ai];
    int p0 = d_exp_offsets[ai];
    int p1 = d_exp_offsets[ai + 1];
    if (p0 >= p1) return;
    int tid = threadIdx.x;
    int wid = tid >> 5;
    int lane = tid & 31;
    int wm = wid & 3;
    int wn = wid >> 2;
    int gid = lane >> 2;
    int tid4 = lane & 3;
    int r_l = tid >> 2;
    int c_l = tid & 3;
    int wr0 = wm * 16 + gid;
    int wr1 = wr0 + 8;

    size_t rbytes = nv_soa_row_bytes(n_ff);
    size_t ebytes = (size_t)n_embd * rbytes;
    const uint8_t* wd_r = w_down_exps + (size_t)eid * ebytes + (size_t)(row_base + r_l) * rbytes;
    const uint8_t* sd_r = wd_r + (size_t)(n_ff >> 1);
    float d2 = s2_down[eid];

    __shared__ float sm_e4m3[256];
    __shared__ int sm_pairs[BN];
    __shared__ union {
        struct {
            uint32_t w[2][64][16];
            uint32_t x[2][BN][16];
            uint8_t sw[2][64][8];
            uint8_t sx[2][BN][8];
        } inp;
        float out[BN][65];
    } sm;

    if (act_q == nullptr) sm_e4m3[tid] = nv_e4m3_to_f32((uint8_t)tid);
    __syncthreads();

    size_t aq_stride = (size_t)(n_ff >> 1);
    size_t as_stride = (size_t)(n_ff >> 4);
    int n_steps = n_ff >> 7;
    int swz_c = c_l ^ (r_l & 3);
    for (int cur = p0; cur < p1; cur += BN) {
        int cnt = min(BN, p1 - cur);
        if (tid < BN) sm_pairs[tid] = (tid < cnt) ? d_exp_pairs[cur + tid] : 0;
        __syncthreads();
        float acc0[BN_T], acc1[BN_T], acc2[BN_T], acc3[BN_T];
#pragma unroll
        for (int ti = 0; ti < BN_T; ++ti) { acc0[ti] = 0.0f; acc1[ti] = 0.0f; acc2[ti] = 0.0f; acc3[ti] = 0.0f; }
        int pr_l = (r_l < cnt) ? sm_pairs[r_l] : 0;
        int pr_l1 = (BN == 128 && r_l + 64 < cnt) ? sm_pairs[r_l + 64] : 0;
        bool active_w = (wn == 0 || cnt > HBN);

        auto load_x_row = [&](int st, int step, int row_idx, int pr_idx, bool valid) {
            int k0 = step << 7;
            size_t qoff = (size_t)(k0 >> 1) + (size_t)c_l * 16u;
            if (valid) {
                if (act_q != nullptr) {
                    uint32_t dx = static_cast<uint32_t>(__cvta_generic_to_shared(&sm.inp.x[st][row_idx][swz_c * 4]));
                    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" :: "r"(dx), "l"(act_q + (size_t)pr_idx * aq_stride + qoff));
                    *reinterpret_cast<uint16_t*>(&sm.inp.sx[st][row_idx][c_l * 2]) = reinterpret_cast<const uint16_t*>(act_s + (size_t)pr_idx * as_stride + (k0 >> 4))[c_l];
                } else {
                    const __half2* hp = reinterpret_cast<const __half2*>(act_f16 + (size_t)pr_idx * n_ff + k0 + c_l * 32);
                    uint32_t xq0, xq1, xq2, xq3; uint8_t xs0, xs1;
                    float2 a0 = __half22float2(hp[0]), a1 = __half22float2(hp[1]), a2 = __half22float2(hp[2]), a3 = __half22float2(hp[3]);
                    float2 a4 = __half22float2(hp[4]), a5 = __half22float2(hp[5]), a6 = __half22float2(hp[6]), a7 = __half22float2(hp[7]);
                    nv_quant16_f32_to_fp4(make_float4(a0.x, a0.y, a1.x, a1.y), make_float4(a2.x, a2.y, a3.x, a3.y), make_float4(a4.x, a4.y, a5.x, a5.y), make_float4(a6.x, a6.y, a7.x, a7.y), sm_e4m3, xq0, xq1, xs0);
                    float2 b0 = __half22float2(hp[8]), b1 = __half22float2(hp[9]), b2 = __half22float2(hp[10]), b3 = __half22float2(hp[11]);
                    float2 b4 = __half22float2(hp[12]), b5 = __half22float2(hp[13]), b6 = __half22float2(hp[14]), b7 = __half22float2(hp[15]);
                    nv_quant16_f32_to_fp4(make_float4(b0.x, b0.y, b1.x, b1.y), make_float4(b2.x, b2.y, b3.x, b3.y), make_float4(b4.x, b4.y, b5.x, b5.y), make_float4(b6.x, b6.y, b7.x, b7.y), sm_e4m3, xq2, xq3, xs1);
                    uint32_t* dx = &sm.inp.x[st][row_idx][swz_c * 4];
                    dx[0] = xq0; dx[1] = xq1; dx[2] = xq2; dx[3] = xq3;
                    sm.inp.sx[st][row_idx][c_l * 2] = xs0; sm.inp.sx[st][row_idx][c_l * 2 + 1] = xs1;
                }
            } else {
                *reinterpret_cast<uint4*>(&sm.inp.x[st][row_idx][swz_c * 4]) = make_uint4(0u, 0u, 0u, 0u);
                *reinterpret_cast<uint16_t*>(&sm.inp.sx[st][row_idx][c_l * 2]) = 0u;
            }
        };

        auto load_stage = [&](int st, int step) {
            int k0 = step << 7;
            size_t qoff = (size_t)(k0 >> 1) + (size_t)c_l * 16u;
            uint32_t dw = static_cast<uint32_t>(__cvta_generic_to_shared(&sm.inp.w[st][r_l][swz_c * 4]));
            asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" :: "r"(dw), "l"(wd_r + qoff));
            *reinterpret_cast<uint16_t*>(&sm.inp.sw[st][r_l][c_l * 2]) = reinterpret_cast<const uint16_t*>(sd_r + (k0 >> 4))[c_l];
            load_x_row(st, step, r_l, pr_l, r_l < cnt);
            if constexpr (BN == 128) {
                load_x_row(st, step, r_l + 64, pr_l1, r_l + 64 < cnt);
            }
            asm volatile("cp.async.commit_group;\n" ::);
        };

        if (n_steps > 0) load_stage(0, 0);
        for (int step = 0; step < n_steps; ++step) {
            int st = step & 1;
            if (step + 1 < n_steps) {
                load_stage(st ^ 1, step + 1);
                asm volatile("cp.async.wait_group 1;\n" ::);
            } else {
                asm volatile("cp.async.wait_group 0;\n" ::);
            }
            __syncthreads();
            if (active_w) {
#pragma unroll
                for (int ks = 0; ks < 2; ++ks) {
                    int so = ks * 4;
                    int ar = wm * 16 + (lane & 15);
                    int ac = ks * 2 + (lane >> 4);
                    uint32_t w_addr = static_cast<uint32_t>(__cvta_generic_to_shared(&sm.inp.w[st][ar][(ac ^ (ar & 3)) * 4]));
                    uint32_t a0, a1, a2, a3;
                    asm volatile("ldmatrix.sync.aligned.x4.m8n8.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                        : "=r"(a0), "=r"(a1), "=r"(a2), "=r"(a3) : "r"(w_addr));
                    uint32_t swa = (tid4 == 0) ? *reinterpret_cast<const uint32_t*>(&sm.inp.sw[st][wr0][so])
                                 : ((tid4 == 1) ? *reinterpret_cast<const uint32_t*>(&sm.inp.sw[st][wr1][so]) : 0u);
#pragma unroll
                    for (int ti = 0; ti < BN_T; ti += 2) {
                        if (wn * HBN + ti * 8 >= cnt) break;
                        int br = wn * HBN + (ti + (lane >> 4)) * 8 + (lane & 7);
                        int bc = ks * 2 + ((lane >> 3) & 1);
                        uint32_t ba = static_cast<uint32_t>(__cvta_generic_to_shared(&sm.inp.x[st][br][(bc ^ (br & 3)) * 4]));
                        uint32_t b00, b10, b01, b11;
                        asm volatile("ldmatrix.sync.aligned.x4.m8n8.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                            : "=r"(b00), "=r"(b10), "=r"(b01), "=r"(b11) : "r"(ba));
                        int tb0 = wn * HBN + ti * 8 + gid;
                        uint32_t sxb0 = (tid4 == 0) ? *reinterpret_cast<const uint32_t*>(&sm.inp.sx[st][tb0][so]) : 0u;
                        asm volatile(
                            "mma.sync.aligned.m16n8k64.row.col.kind::mxf4nvf4.block_scale.scale_vec::4X.f32.e2m1.e2m1.f32.ue4m3 "
                            "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13}, %14, {0, 0}, %15, {0, 0};\n"
                            : "=f"(acc0[ti]), "=f"(acc1[ti]), "=f"(acc2[ti]), "=f"(acc3[ti])
                            : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b00), "r"(b10),
                              "f"(acc0[ti]), "f"(acc1[ti]), "f"(acc2[ti]), "f"(acc3[ti]), "r"(swa), "r"(sxb0));
                        if (wn * HBN + (ti + 1) * 8 < cnt) {
                            int tb1 = tb0 + 8;
                            uint32_t sxb1 = (tid4 == 0) ? *reinterpret_cast<const uint32_t*>(&sm.inp.sx[st][tb1][so]) : 0u;
                            asm volatile(
                                "mma.sync.aligned.m16n8k64.row.col.kind::mxf4nvf4.block_scale.scale_vec::4X.f32.e2m1.e2m1.f32.ue4m3 "
                                "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13}, %14, {0, 0}, %15, {0, 0};\n"
                                : "=f"(acc0[ti + 1]), "=f"(acc1[ti + 1]), "=f"(acc2[ti + 1]), "=f"(acc3[ti + 1])
                                : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b01), "r"(b11),
                                  "f"(acc0[ti + 1]), "f"(acc1[ti + 1]), "f"(acc2[ti + 1]), "f"(acc3[ti + 1]), "r"(swa), "r"(sxb1));
                        }
                    }
                }
            }
            __syncthreads();
        }
        if (active_w) {
#pragma unroll
            for (int ti = 0; ti < BN_T; ++ti) {
                int t0 = wn * HBN + ti * 8 + tid4 * 2;
                int t1 = t0 + 1;
                if (t0 < cnt) { sm.out[t0][wr0] = acc0[ti] * d2; sm.out[t0][wr1] = acc2[ti] * d2; }
                if (t1 < cnt) { sm.out[t1][wr0] = acc1[ti] * d2; sm.out[t1][wr1] = acc3[ti] * d2; }
            }
        }
        __syncthreads();
        for (int m0 = wid * 4; m0 < cnt; m0 += 32) {
            int m = m0 + (lane >> 3);
            if (m < cnt) {
                int pr = sm_pairs[m];
                float wt = d_wtop[pr];
                int c = (lane & 7) * 8;
                if (slots_f16 != nullptr) {
                    __half h8[8];
#pragma unroll
                    for (int j = 0; j < 8; ++j) h8[j] = __float2half(wt * sm.out[m][c + j]);
                    *reinterpret_cast<uint4*>(slots_f16 + (size_t)pr * n_embd + row_base + c) = *reinterpret_cast<const uint4*>(h8);
                } else {
                    float* dst = out_f32 + (size_t)(pr / topk) * n_embd + row_base + c;
#pragma unroll
                    for (int j = 0; j < 8; ++j) atomicAdd(&dst[j], wt * sm.out[m][c + j]);
                }
            }
        }
        __syncthreads();
    }
#elif defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    int n_tile = blockIdx.x;
    int ai = blockIdx.y;
    int row_base = n_tile * 64;
    if (row_base >= n_embd || ai >= d_n_act[0]) return;
    int eid = d_act_exps[ai];
    int p0 = d_exp_offsets[ai];
    int p1 = d_exp_offsets[ai + 1];
    if (p0 >= p1) return;
    int tid = threadIdx.x;
    int wid = tid >> 5;
    int lane = tid & 31;
    int wm = wid & 3;
    int wn = wid >> 2;
    int gid = lane >> 2;
    int tid4 = lane & 3;
    int r_l = tid >> 2;
    int c_l = tid & 3;
    int wr0 = wm * 16 + gid;
    int wr1 = wr0 + 8;

    size_t rbytes = nv_soa_row_bytes(n_ff);
    size_t ebytes = (size_t)n_embd * rbytes;
    const uint8_t* wd_r = w_down_exps + (size_t)eid * ebytes + (size_t)(row_base + r_l) * rbytes;
    const uint8_t* sd_r = wd_r + (size_t)(n_ff >> 1);
    float d2 = s2_down[eid];

    __shared__ __half sm_e4m3_h[256];
    __shared__ __half2 sm_e2m1_p[256];
    __shared__ int sm_pairs[64];
    __shared__ union {
        struct {
            __half w[64][72];
            __half x[64][72];
        } inp;
        float out[64][65];
    } sm;

    sm_e4m3_h[tid] = __float2half(nv_e4m3_to_f32((uint8_t)tid));
    sm_e2m1_p[tid] = __float22half2_rn(make_float2(nv_e2m1_reg((uint32_t)(tid & 15)), nv_e2m1_reg((uint32_t)(tid >> 4))));
    __syncthreads();

    for (int cur = p0; cur < p1; cur += 64) {
        int cnt = min(64, p1 - cur);
        if (tid < 64) sm_pairs[tid] = (tid < cnt) ? d_exp_pairs[cur + tid] : 0;
        __syncthreads();
        float acc0[4], acc1[4], acc2[4], acc3[4];
#pragma unroll
        for (int ti = 0; ti < 4; ++ti) { acc0[ti] = 0.0f; acc1[ti] = 0.0f; acc2[ti] = 0.0f; acc3[ti] = 0.0f; }
        int pr_l = (r_l < cnt) ? sm_pairs[r_l] : 0;
        bool active_w = (wn == 0 || cnt > 32);

        for (int k0 = 0; k0 < n_ff; k0 += 64) {
            int bi16 = (k0 >> 4) + c_l;
            uint2 qw = reinterpret_cast<const uint2*>(wd_r)[bi16];
            __half2 scw2 = __half2half2(sm_e4m3_h[sd_r[bi16]]);
            __half2* dw2 = reinterpret_cast<__half2*>(&sm.inp.w[r_l][c_l * 16]);
            uint32_t ww[2] = {qw.x, qw.y};
#pragma unroll
            for (int w = 0; w < 2; ++w) {
                uint32_t wv = ww[w];
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    int s = j * 8;
                    dw2[w * 4 + j] = __hmul2(sm_e2m1_p[(wv >> s) & 255u], scw2);
                }
            }
            uint4* dx4 = reinterpret_cast<uint4*>(&sm.inp.x[r_l][c_l * 16]);
            if (r_l < cnt) {
                const uint4* xs4 = reinterpret_cast<const uint4*>(act_f16 + (size_t)pr_l * n_ff + k0 + c_l * 16);
                dx4[0] = xs4[0];
                dx4[1] = xs4[1];
            } else {
                dx4[0] = make_uint4(0u, 0u, 0u, 0u);
                dx4[1] = make_uint4(0u, 0u, 0u, 0u);
            }
            __syncthreads();
            if (active_w) {
#pragma unroll
                for (int ks = 0; ks < 64; ks += 16) {
                    uint32_t a0 = *reinterpret_cast<const uint32_t*>(&sm.inp.w[wr0][ks + tid4 * 2]);
                    uint32_t a1 = *reinterpret_cast<const uint32_t*>(&sm.inp.w[wr1][ks + tid4 * 2]);
                    uint32_t a2 = *reinterpret_cast<const uint32_t*>(&sm.inp.w[wr0][ks + 8 + tid4 * 2]);
                    uint32_t a3 = *reinterpret_cast<const uint32_t*>(&sm.inp.w[wr1][ks + 8 + tid4 * 2]);
#pragma unroll
                    for (int ti = 0; ti < 4; ++ti) {
                        int tb = wn * 32 + ti * 8;
                        uint32_t b0 = *reinterpret_cast<const uint32_t*>(&sm.inp.x[tb + gid][ks + tid4 * 2]);
                        uint32_t b1 = *reinterpret_cast<const uint32_t*>(&sm.inp.x[tb + gid][ks + 8 + tid4 * 2]);
                        asm volatile(
                            "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
                            "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13};\n"
                            : "=f"(acc0[ti]), "=f"(acc1[ti]), "=f"(acc2[ti]), "=f"(acc3[ti])
                            : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1),
                              "f"(acc0[ti]), "f"(acc1[ti]), "f"(acc2[ti]), "f"(acc3[ti]));
                    }
                }
            }
            __syncthreads();
        }
        if (active_w) {
#pragma unroll
            for (int ti = 0; ti < 4; ++ti) {
                int t0 = wn * 32 + ti * 8 + tid4 * 2;
                int t1 = t0 + 1;
                if (t0 < cnt) { sm.out[t0][wr0] = acc0[ti] * d2; sm.out[t0][wr1] = acc2[ti] * d2; }
                if (t1 < cnt) { sm.out[t1][wr0] = acc1[ti] * d2; sm.out[t1][wr1] = acc3[ti] * d2; }
            }
        }
        __syncthreads();
        for (int m0 = wid * 4; m0 < cnt; m0 += 32) {
            int m = m0 + (lane >> 3);
            if (m < cnt) {
                int pr = sm_pairs[m];
                float wt = d_wtop[pr];
                int c = (lane & 7) * 8;
                if (slots_f16 != nullptr) {
                    __half h8[8];
#pragma unroll
                    for (int j = 0; j < 8; ++j) h8[j] = __float2half(wt * sm.out[m][c + j]);
                    *reinterpret_cast<uint4*>(slots_f16 + (size_t)pr * n_embd + row_base + c) = *reinterpret_cast<const uint4*>(h8);
                } else {
                    float* dst = out_f32 + (size_t)(pr / topk) * n_embd + row_base + c;
#pragma unroll
                    for (int j = 0; j < 8; ++j) atomicAdd(&dst[j], wt * sm.out[m][c + j]);
                }
            }
        }
        __syncthreads();
    }
#endif
}

__global__ __launch_bounds__(256, 2) void cu_moe_dn_wmma_nvfp4_n128_k(
    const uint8_t* __restrict__ w_down_exps,
    const float* __restrict__ s2_down,
    const uint8_t* __restrict__ act_q,
    const uint8_t* __restrict__ act_s,
    const float* __restrict__ d_wtop,
    const int* __restrict__ d_act_exps,
    const int* __restrict__ d_exp_offsets,
    const int* __restrict__ d_exp_pairs,
    const int* __restrict__ d_n_act,
    __half* __restrict__ slots_f16,
    float* __restrict__ out_f32,
    const int* __restrict__ d_tile_ai,
    const int* __restrict__ d_tile_cur,
    const int* __restrict__ d_tot_tiles,
    int n_embd, int n_ff, int topk, int fp8_slots)
{
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200 && defined(__CUDA_ARCH_SPECIFIC__)
    constexpr int BN = 128;
    constexpr int HBN = 64;
    constexpr int BN_T = 8;
    int n_tile, ai, p0, p1;
    if (d_tile_ai != nullptr) {
        n_tile = blockIdx.x;
        int tile_idx = blockIdx.y;
        if (tile_idx >= d_tot_tiles[0]) return;
        ai = d_tile_ai[tile_idx];
        p0 = d_tile_cur[tile_idx];
        p1 = min(p0 + BN, d_exp_offsets[ai + 1]);
    } else {
        n_tile = blockIdx.x;
        ai = blockIdx.y;
        if (ai >= d_n_act[0]) return;
        p0 = d_exp_offsets[ai];
        p1 = d_exp_offsets[ai + 1];
    }
    int row_base = n_tile * 128;
    if (row_base >= n_embd || p0 >= p1) return;
    int eid = d_act_exps[ai];
    int tid = threadIdx.x;
    int wid = tid >> 5;
    int lane = tid & 31;
    int wm = wid & 3;
    int wn = wid >> 2;
    int gid = lane >> 2;
    int tid4 = lane & 3;
    int r_l = tid >> 2;
    int c_l = tid & 3;
    int wr0 = wm * 16 + gid;
    int wr1 = wr0 + 8;

    size_t rbytes = nv_soa_row_bytes(n_ff);
    size_t ebytes = (size_t)n_embd * rbytes;
    const uint8_t* wd_r0 = w_down_exps + (size_t)eid * ebytes + (size_t)(row_base + r_l) * rbytes;
    const uint8_t* wd_r1 = wd_r0 + (size_t)64 * rbytes;
    const uint8_t* sd_r0 = wd_r0 + (size_t)(n_ff >> 1);
    const uint8_t* sd_r1 = wd_r1 + (size_t)(n_ff >> 1);
    float d2 = s2_down[eid];

    __shared__ int sm_pairs[BN];
    __shared__ union {
        struct {
            uint32_t w[2][128][16];
            uint32_t x[2][BN][16];
            uint8_t sw[2][128][8];
            uint8_t sx[2][BN][8];
        } inp;
        float out[BN][65];
    } sm;

    size_t aq_stride = (size_t)(n_ff >> 1);
    size_t as_stride = (size_t)(n_ff >> 4);
    int n_steps = n_ff >> 7;
    int swz_c = c_l ^ (r_l & 3);
    for (int cur = p0; cur < p1; cur += BN) {
        int cnt = min(BN, p1 - cur);
        if (tid < BN) sm_pairs[tid] = (tid < cnt) ? d_exp_pairs[cur + tid] : 0;
        __syncthreads();
        float acc0[2][BN_T], acc1[2][BN_T], acc2[2][BN_T], acc3[2][BN_T];
#pragma unroll
        for (int mi = 0; mi < 2; ++mi) {
#pragma unroll
            for (int ti = 0; ti < BN_T; ++ti) { acc0[mi][ti] = 0.0f; acc1[mi][ti] = 0.0f; acc2[mi][ti] = 0.0f; acc3[mi][ti] = 0.0f; }
        }
        int pr_l0 = (r_l < cnt) ? sm_pairs[r_l] : 0;
        int pr_l1 = (r_l + 64 < cnt) ? sm_pairs[r_l + 64] : 0;
        bool active_w = (wn == 0 || cnt > HBN);

        auto load_stage = [&](int st, int step) {
            int k0 = step << 7;
            size_t qoff = (size_t)(k0 >> 1) + (size_t)c_l * 16u;
            uint32_t dw0 = static_cast<uint32_t>(__cvta_generic_to_shared(&sm.inp.w[st][r_l][swz_c * 4]));
            uint32_t dw1 = static_cast<uint32_t>(__cvta_generic_to_shared(&sm.inp.w[st][r_l + 64][swz_c * 4]));
            asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" :: "r"(dw0), "l"(wd_r0 + qoff));
            asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" :: "r"(dw1), "l"(wd_r1 + qoff));
            if (c_l == 0) nv_cp_async8(&sm.inp.sw[st][r_l][0], sd_r0 + (k0 >> 4));
            else if (c_l == 1) nv_cp_async8(&sm.inp.sw[st][r_l + 64][0], sd_r1 + (k0 >> 4));
            if (r_l < cnt) {
                uint32_t dx = static_cast<uint32_t>(__cvta_generic_to_shared(&sm.inp.x[st][r_l][swz_c * 4]));
                asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" :: "r"(dx), "l"(act_q + (size_t)pr_l0 * aq_stride + qoff));
                if (c_l == 2) nv_cp_async8(&sm.inp.sx[st][r_l][0], act_s + (size_t)pr_l0 * as_stride + (k0 >> 4));
            } else {
                *reinterpret_cast<uint4*>(&sm.inp.x[st][r_l][swz_c * 4]) = make_uint4(0u, 0u, 0u, 0u);
                *reinterpret_cast<uint16_t*>(&sm.inp.sx[st][r_l][c_l * 2]) = 0u;
            }
            if (r_l + 64 < cnt) {
                uint32_t dx = static_cast<uint32_t>(__cvta_generic_to_shared(&sm.inp.x[st][r_l + 64][swz_c * 4]));
                asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" :: "r"(dx), "l"(act_q + (size_t)pr_l1 * aq_stride + qoff));
                if (c_l == 3) nv_cp_async8(&sm.inp.sx[st][r_l + 64][0], act_s + (size_t)pr_l1 * as_stride + (k0 >> 4));
            } else {
                *reinterpret_cast<uint4*>(&sm.inp.x[st][r_l + 64][swz_c * 4]) = make_uint4(0u, 0u, 0u, 0u);
                *reinterpret_cast<uint16_t*>(&sm.inp.sx[st][r_l + 64][c_l * 2]) = 0u;
            }
            asm volatile("cp.async.commit_group;\n" ::);
        };

        if (n_steps > 0) load_stage(0, 0);
        for (int step = 0; step < n_steps; ++step) {
            int st = step & 1;
            if (step + 1 < n_steps) {
                load_stage(st ^ 1, step + 1);
                asm volatile("cp.async.wait_group 1;\n" ::);
            } else {
                asm volatile("cp.async.wait_group 0;\n" ::);
            }
            __syncthreads();
            if (active_w) {
#pragma unroll
                for (int ks = 0; ks < 2; ++ks) {
                    int so = ks * 4;
                    int ar0 = wm * 16 + (lane & 15);
                    int ar1 = 64 + ar0;
                    int ac = ks * 2 + (lane >> 4);
                    uint32_t w_addr0 = static_cast<uint32_t>(__cvta_generic_to_shared(&sm.inp.w[st][ar0][(ac ^ (ar0 & 3)) * 4]));
                    uint32_t w_addr1 = static_cast<uint32_t>(__cvta_generic_to_shared(&sm.inp.w[st][ar1][(ac ^ (ar1 & 3)) * 4]));
                    uint32_t a00, a01, a02, a03, a10, a11, a12, a13;
                    asm volatile("ldmatrix.sync.aligned.x4.m8n8.shared.b16 {%0, %1, %2, %3}, [%4];\n" : "=r"(a00), "=r"(a01), "=r"(a02), "=r"(a03) : "r"(w_addr0));
                    asm volatile("ldmatrix.sync.aligned.x4.m8n8.shared.b16 {%0, %1, %2, %3}, [%4];\n" : "=r"(a10), "=r"(a11), "=r"(a12), "=r"(a13) : "r"(w_addr1));
                    uint32_t swa0 = (tid4 == 0) ? *reinterpret_cast<const uint32_t*>(&sm.inp.sw[st][wr0][so]) : ((tid4 == 1) ? *reinterpret_cast<const uint32_t*>(&sm.inp.sw[st][wr1][so]) : 0u);
                    uint32_t swa1 = (tid4 == 0) ? *reinterpret_cast<const uint32_t*>(&sm.inp.sw[st][64 + wr0][so]) : ((tid4 == 1) ? *reinterpret_cast<const uint32_t*>(&sm.inp.sw[st][64 + wr1][so]) : 0u);
#pragma unroll
                    for (int ti = 0; ti < BN_T; ti += 2) {
                        if (wn * HBN + ti * 8 >= cnt) break;
                        int br = wn * HBN + (ti + (lane >> 4)) * 8 + (lane & 7);
                        int bc = ks * 2 + ((lane >> 3) & 1);
                        uint32_t ba = static_cast<uint32_t>(__cvta_generic_to_shared(&sm.inp.x[st][br][(bc ^ (br & 3)) * 4]));
                        uint32_t b00, b10, b01, b11;
                        asm volatile("ldmatrix.sync.aligned.x4.m8n8.shared.b16 {%0, %1, %2, %3}, [%4];\n" : "=r"(b00), "=r"(b10), "=r"(b01), "=r"(b11) : "r"(ba));
                        int tb0 = wn * HBN + ti * 8 + gid;
                        uint32_t sxb0 = (tid4 == 0) ? *reinterpret_cast<const uint32_t*>(&sm.inp.sx[st][tb0][so]) : 0u;
                        asm volatile("mma.sync.aligned.m16n8k64.row.col.kind::mxf4nvf4.block_scale.scale_vec::4X.f32.e2m1.e2m1.f32.ue4m3 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13}, %14, {0, 0}, %15, {0, 0};\n"
                            : "=f"(acc0[0][ti]), "=f"(acc1[0][ti]), "=f"(acc2[0][ti]), "=f"(acc3[0][ti])
                            : "r"(a00), "r"(a01), "r"(a02), "r"(a03), "r"(b00), "r"(b10), "f"(acc0[0][ti]), "f"(acc1[0][ti]), "f"(acc2[0][ti]), "f"(acc3[0][ti]), "r"(swa0), "r"(sxb0));
                        asm volatile("mma.sync.aligned.m16n8k64.row.col.kind::mxf4nvf4.block_scale.scale_vec::4X.f32.e2m1.e2m1.f32.ue4m3 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13}, %14, {0, 0}, %15, {0, 0};\n"
                            : "=f"(acc0[1][ti]), "=f"(acc1[1][ti]), "=f"(acc2[1][ti]), "=f"(acc3[1][ti])
                            : "r"(a10), "r"(a11), "r"(a12), "r"(a13), "r"(b00), "r"(b10), "f"(acc0[1][ti]), "f"(acc1[1][ti]), "f"(acc2[1][ti]), "f"(acc3[1][ti]), "r"(swa1), "r"(sxb0));
                        if (wn * HBN + (ti + 1) * 8 < cnt) {
                            int tb1 = tb0 + 8;
                            uint32_t sxb1 = (tid4 == 0) ? *reinterpret_cast<const uint32_t*>(&sm.inp.sx[st][tb1][so]) : 0u;
                            asm volatile("mma.sync.aligned.m16n8k64.row.col.kind::mxf4nvf4.block_scale.scale_vec::4X.f32.e2m1.e2m1.f32.ue4m3 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13}, %14, {0, 0}, %15, {0, 0};\n"
                                : "=f"(acc0[0][ti + 1]), "=f"(acc1[0][ti + 1]), "=f"(acc2[0][ti + 1]), "=f"(acc3[0][ti + 1])
                                : "r"(a00), "r"(a01), "r"(a02), "r"(a03), "r"(b01), "r"(b11), "f"(acc0[0][ti + 1]), "f"(acc1[0][ti + 1]), "f"(acc2[0][ti + 1]), "f"(acc3[0][ti + 1]), "r"(swa0), "r"(sxb1));
                            asm volatile("mma.sync.aligned.m16n8k64.row.col.kind::mxf4nvf4.block_scale.scale_vec::4X.f32.e2m1.e2m1.f32.ue4m3 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13}, %14, {0, 0}, %15, {0, 0};\n"
                                : "=f"(acc0[1][ti + 1]), "=f"(acc1[1][ti + 1]), "=f"(acc2[1][ti + 1]), "=f"(acc3[1][ti + 1])
                                : "r"(a10), "r"(a11), "r"(a12), "r"(a13), "r"(b01), "r"(b11), "f"(acc0[1][ti + 1]), "f"(acc1[1][ti + 1]), "f"(acc2[1][ti + 1]), "f"(acc3[1][ti + 1]), "r"(swa1), "r"(sxb1));
                        }
                    }
                }
            }
            __syncthreads();
        }
#pragma unroll
        for (int mi = 0; mi < 2; ++mi) {
            if (active_w) {
#pragma unroll
                for (int ti = 0; ti < BN_T; ++ti) {
                    int t0 = wn * HBN + ti * 8 + tid4 * 2;
                    int t1 = t0 + 1;
                    if (t0 < cnt) { sm.out[t0][wr0] = acc0[mi][ti] * d2; sm.out[t0][wr1] = acc2[mi][ti] * d2; }
                    if (t1 < cnt) { sm.out[t1][wr0] = acc1[mi][ti] * d2; sm.out[t1][wr1] = acc3[mi][ti] * d2; }
                }
            }
            __syncthreads();
            for (int m0 = wid * 4; m0 < cnt; m0 += 32) {
                int m = m0 + (lane >> 3);
                if (m < cnt) {
                    int pr = sm_pairs[m];
                    float wt = d_wtop[pr];
                    int c = (lane & 7) * 8;
                    if (slots_f16 != nullptr) {
                        if (fp8_slots) {
                            uint16_t e4[4] = {
                                nv_cvt_e5m2x2(wt * sm.out[m][c], wt * sm.out[m][c + 1]),
                                nv_cvt_e5m2x2(wt * sm.out[m][c + 2], wt * sm.out[m][c + 3]),
                                nv_cvt_e5m2x2(wt * sm.out[m][c + 4], wt * sm.out[m][c + 5]),
                                nv_cvt_e5m2x2(wt * sm.out[m][c + 6], wt * sm.out[m][c + 7])
                            };
                            *reinterpret_cast<uint2*>(reinterpret_cast<uint8_t*>(slots_f16) + (size_t)pr * n_embd + row_base + mi * 64 + c) = *reinterpret_cast<const uint2*>(e4);
                        } else {
                            __half h8[8];
#pragma unroll
                            for (int j = 0; j < 8; ++j) h8[j] = __float2half(wt * sm.out[m][c + j]);
                            *reinterpret_cast<uint4*>(slots_f16 + (size_t)pr * n_embd + row_base + mi * 64 + c) = *reinterpret_cast<const uint4*>(h8);
                        }
                    } else {
                        float* dst = out_f32 + (size_t)(pr / topk) * n_embd + row_base + mi * 64 + c;
#pragma unroll
                        for (int j = 0; j < 8; ++j) atomicAdd(&dst[j], wt * sm.out[m][c + j]);
                    }
                }
            }
            __syncthreads();
        }
    }
#endif
}

__global__ void cu_moe_gu_act_wmma_nvfp4_b16_k(
    const uint8_t* __restrict__ w_gate_exps,
    const uint8_t* __restrict__ w_up_exps,
    const float* __restrict__ s2_gate,
    const float* __restrict__ s2_up,
    const float* __restrict__ x_f32,
    const uint8_t* __restrict__ x_q,
    const uint8_t* __restrict__ x_s,
    const int* __restrict__ d_act_exps,
    const int* __restrict__ d_exp_offsets,
    const int* __restrict__ d_exp_pairs,
    const int* __restrict__ d_n_act,
    __half* __restrict__ act_f16,
    uint8_t* __restrict__ act_q,
    uint8_t* __restrict__ act_s,
    int n_ff, int k_dim, int topk, int act_kind)
{
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200 && defined(__CUDA_ARCH_SPECIFIC__)
    int n_tile = blockIdx.x;
    int ai = blockIdx.y;
    int row_base = n_tile * 64;
    if (row_base >= n_ff || ai >= d_n_act[0]) return;
    int eid = d_act_exps[ai];
    int p0 = d_exp_offsets[ai];
    int p1 = d_exp_offsets[ai + 1];
    if (p0 >= p1) return;
    int tid = threadIdx.x, wid = tid >> 5, lane = tid & 31, gid = lane >> 2, tid4 = lane & 3;
    int r_l = tid >> 2, c_l = tid & 3, wr0 = wid * 16 + gid, wr1 = wr0 + 8;
    size_t rbytes = nv_soa_row_bytes(k_dim), ebytes = (size_t)n_ff * rbytes;
    const uint8_t* wg_r0 = w_gate_exps + (size_t)eid * ebytes + (size_t)(row_base + r_l) * rbytes;
    const uint8_t* wg_r1 = wg_r0 + (size_t)32 * rbytes;
    const uint8_t* wu_r0 = w_up_exps + (size_t)eid * ebytes + (size_t)(row_base + r_l) * rbytes;
    const uint8_t* wu_r1 = wu_r0 + (size_t)32 * rbytes;
    const uint8_t* sg_r0 = wg_r0 + (size_t)(k_dim >> 1), *sg_r1 = wg_r1 + (size_t)(k_dim >> 1);
    const uint8_t* su_r0 = wu_r0 + (size_t)(k_dim >> 1), *su_r1 = wu_r1 + (size_t)(k_dim >> 1);
    float g2 = s2_gate[eid], u2 = s2_up[eid];

    __shared__ float sm_e4m3[256];
    __shared__ int sm_pairs[16];
    __shared__ union {
        struct {
            uint32_t wg[2][64][16];
            uint32_t wu[2][64][16];
            uint32_t x[2][16][16];
            uint8_t sg[2][64][8];
            uint8_t su[2][64][8];
            uint8_t sx[2][16][8];
        } inp;
        float act[16][65];
    } sm;

    if (x_q == nullptr) {
        sm_e4m3[tid] = nv_e4m3_to_f32((uint8_t)tid);
        sm_e4m3[tid + 128] = nv_e4m3_to_f32((uint8_t)(tid + 128));
        __syncthreads();
    }

    size_t xq_stride = (size_t)(k_dim >> 1);
    size_t xs_stride = (size_t)(k_dim >> 4);
    int n_steps = k_dim >> 7;
    int swz_c = c_l ^ (r_l & 3);
    for (int cur = p0; cur < p1; cur += 16) {
        int cnt = min(16, p1 - cur);
        if (tid < 16) sm_pairs[tid] = (tid < cnt) ? d_exp_pairs[cur + tid] : 0;
        __syncthreads();
        float ag0[2] = {0.0f, 0.0f}, ag1[2] = {0.0f, 0.0f}, ag2[2] = {0.0f, 0.0f}, ag3[2] = {0.0f, 0.0f};
        float au0[2] = {0.0f, 0.0f}, au1[2] = {0.0f, 0.0f}, au2[2] = {0.0f, 0.0f}, au3[2] = {0.0f, 0.0f};
        int tok_l = (r_l < cnt) ? (sm_pairs[r_l] / topk) : 0;

        auto load_stage = [&](int st, int step) {
            int k0 = step << 7;
            size_t qoff = (size_t)(k0 >> 1) + (size_t)c_l * 16u;
            uint32_t dwg0 = static_cast<uint32_t>(__cvta_generic_to_shared(&sm.inp.wg[st][r_l][swz_c * 4]));
            uint32_t dwg1 = static_cast<uint32_t>(__cvta_generic_to_shared(&sm.inp.wg[st][r_l + 32][swz_c * 4]));
            uint32_t dwu0 = static_cast<uint32_t>(__cvta_generic_to_shared(&sm.inp.wu[st][r_l][swz_c * 4]));
            uint32_t dwu1 = static_cast<uint32_t>(__cvta_generic_to_shared(&sm.inp.wu[st][r_l + 32][swz_c * 4]));
            asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" :: "r"(dwg0), "l"(wg_r0 + qoff));
            asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" :: "r"(dwg1), "l"(wg_r1 + qoff));
            asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" :: "r"(dwu0), "l"(wu_r0 + qoff));
            asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" :: "r"(dwu1), "l"(wu_r1 + qoff));
            if (c_l == 0) nv_cp_async8(&sm.inp.sg[st][r_l][0], sg_r0 + (k0 >> 4));
            else if (c_l == 1) nv_cp_async8(&sm.inp.sg[st][r_l + 32][0], sg_r1 + (k0 >> 4));
            else if (c_l == 2) nv_cp_async8(&sm.inp.su[st][r_l][0], su_r0 + (k0 >> 4));
            else nv_cp_async8(&sm.inp.su[st][r_l + 32][0], su_r1 + (k0 >> 4));
            if (r_l < 16) {
                if (r_l < cnt) {
                    if (x_q != nullptr) {
                        uint32_t dx = static_cast<uint32_t>(__cvta_generic_to_shared(&sm.inp.x[st][r_l][swz_c * 4]));
                        asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" :: "r"(dx), "l"(x_q + (size_t)tok_l * xq_stride + qoff));
                        if (c_l == 0) nv_cp_async8(&sm.inp.sx[st][r_l][0], x_s + (size_t)tok_l * xs_stride + (k0 >> 4));
                    } else {
                        const float4* xp = reinterpret_cast<const float4*>(x_f32 + (size_t)tok_l * k_dim + k0 + c_l * 32);
                        uint32_t xq0, xq1, xq2, xq3; uint8_t xs0, xs1;
                        nv_quant16_f32_to_fp4(xp[0], xp[1], xp[2], xp[3], sm_e4m3, xq0, xq1, xs0);
                        nv_quant16_f32_to_fp4(xp[4], xp[5], xp[6], xp[7], sm_e4m3, xq2, xq3, xs1);
                        uint32_t* dx = &sm.inp.x[st][r_l][swz_c * 4];
                        dx[0] = xq0; dx[1] = xq1; dx[2] = xq2; dx[3] = xq3;
                        sm.inp.sx[st][r_l][c_l * 2] = xs0; sm.inp.sx[st][r_l][c_l * 2 + 1] = xs1;
                    }
                } else {
                    *reinterpret_cast<uint4*>(&sm.inp.x[st][r_l][swz_c * 4]) = make_uint4(0u, 0u, 0u, 0u);
                    *reinterpret_cast<uint16_t*>(&sm.inp.sx[st][r_l][c_l * 2]) = 0u;
                }
            }
            asm volatile("cp.async.commit_group;\n" ::);
        };

        if (n_steps > 0) load_stage(0, 0);
        for (int step = 0; step < n_steps; ++step) {
            int st = step & 1;
            if (step + 1 < n_steps) {
                load_stage(st ^ 1, step + 1);
                asm volatile("cp.async.wait_group 1;\n" ::);
            } else {
                asm volatile("cp.async.wait_group 0;\n" ::);
            }
            __syncthreads();
#pragma unroll
            for (int ks = 0; ks < 2; ++ks) {
                int so = ks * 4;
                int ar = wid * 16 + (lane & 15);
                int ac = ks * 2 + (lane >> 4);
                uint32_t g_addr = static_cast<uint32_t>(__cvta_generic_to_shared(&sm.inp.wg[st][ar][(ac ^ (ar & 3)) * 4]));
                uint32_t u_addr = static_cast<uint32_t>(__cvta_generic_to_shared(&sm.inp.wu[st][ar][(ac ^ (ar & 3)) * 4]));
                uint32_t ga0, ga1, ga2, ga3, ua0, ua1, ua2, ua3;
                asm volatile("ldmatrix.sync.aligned.x4.m8n8.shared.b16 {%0, %1, %2, %3}, [%4];\n" : "=r"(ga0), "=r"(ga1), "=r"(ga2), "=r"(ga3) : "r"(g_addr));
                asm volatile("ldmatrix.sync.aligned.x4.m8n8.shared.b16 {%0, %1, %2, %3}, [%4];\n" : "=r"(ua0), "=r"(ua1), "=r"(ua2), "=r"(ua3) : "r"(u_addr));
                uint32_t sga = (tid4 == 0) ? *reinterpret_cast<const uint32_t*>(&sm.inp.sg[st][wr0][so]) : ((tid4 == 1) ? *reinterpret_cast<const uint32_t*>(&sm.inp.sg[st][wr1][so]) : 0u);
                uint32_t sua = (tid4 == 0) ? *reinterpret_cast<const uint32_t*>(&sm.inp.su[st][wr0][so]) : ((tid4 == 1) ? *reinterpret_cast<const uint32_t*>(&sm.inp.su[st][wr1][so]) : 0u);
                int br = (lane >> 4) * 8 + (lane & 7);
                int bc = ks * 2 + ((lane >> 3) & 1);
                uint32_t ba = static_cast<uint32_t>(__cvta_generic_to_shared(&sm.inp.x[st][br][(bc ^ (br & 3)) * 4]));
                uint32_t b00, b10, b01, b11;
                asm volatile("ldmatrix.sync.aligned.x4.m8n8.shared.b16 {%0, %1, %2, %3}, [%4];\n" : "=r"(b00), "=r"(b10), "=r"(b01), "=r"(b11) : "r"(ba));
                uint32_t sxb0 = (tid4 == 0) ? *reinterpret_cast<const uint32_t*>(&sm.inp.sx[st][gid][so]) : 0u;
                asm volatile("mma.sync.aligned.m16n8k64.row.col.kind::mxf4nvf4.block_scale.scale_vec::4X.f32.e2m1.e2m1.f32.ue4m3 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13}, %14, {0, 0}, %15, {0, 0};\n"
                    : "=f"(ag0[0]), "=f"(ag1[0]), "=f"(ag2[0]), "=f"(ag3[0]) : "r"(ga0), "r"(ga1), "r"(ga2), "r"(ga3), "r"(b00), "r"(b10), "f"(ag0[0]), "f"(ag1[0]), "f"(ag2[0]), "f"(ag3[0]), "r"(sga), "r"(sxb0));
                asm volatile("mma.sync.aligned.m16n8k64.row.col.kind::mxf4nvf4.block_scale.scale_vec::4X.f32.e2m1.e2m1.f32.ue4m3 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13}, %14, {0, 0}, %15, {0, 0};\n"
                    : "=f"(au0[0]), "=f"(au1[0]), "=f"(au2[0]), "=f"(au3[0]) : "r"(ua0), "r"(ua1), "r"(ua2), "r"(ua3), "r"(b00), "r"(b10), "f"(au0[0]), "f"(au1[0]), "f"(au2[0]), "f"(au3[0]), "r"(sua), "r"(sxb0));
                if (cnt > 8) {
                    uint32_t sxb1 = (tid4 == 0) ? *reinterpret_cast<const uint32_t*>(&sm.inp.sx[st][gid + 8][so]) : 0u;
                    asm volatile("mma.sync.aligned.m16n8k64.row.col.kind::mxf4nvf4.block_scale.scale_vec::4X.f32.e2m1.e2m1.f32.ue4m3 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13}, %14, {0, 0}, %15, {0, 0};\n"
                        : "=f"(ag0[1]), "=f"(ag1[1]), "=f"(ag2[1]), "=f"(ag3[1]) : "r"(ga0), "r"(ga1), "r"(ga2), "r"(ga3), "r"(b01), "r"(b11), "f"(ag0[1]), "f"(ag1[1]), "f"(ag2[1]), "f"(ag3[1]), "r"(sga), "r"(sxb1));
                    asm volatile("mma.sync.aligned.m16n8k64.row.col.kind::mxf4nvf4.block_scale.scale_vec::4X.f32.e2m1.e2m1.f32.ue4m3 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13}, %14, {0, 0}, %15, {0, 0};\n"
                        : "=f"(au0[1]), "=f"(au1[1]), "=f"(au2[1]), "=f"(au3[1]) : "r"(ua0), "r"(ua1), "r"(ua2), "r"(ua3), "r"(b01), "r"(b11), "f"(au0[1]), "f"(au1[1]), "f"(au2[1]), "f"(au3[1]), "r"(sua), "r"(sxb1));
                }
            }
            __syncthreads();
        }
#pragma unroll
        for (int ti = 0; ti < 2; ++ti) {
            int t0 = ti * 8 + tid4 * 2;
            int t1 = t0 + 1;
            if (t0 < cnt) {
                sm.act[t0][wr0] = nv_act(ag0[ti] * g2, act_kind) * (au0[ti] * u2);
                sm.act[t0][wr1] = nv_act(ag2[ti] * g2, act_kind) * (au2[ti] * u2);
            }
            if (t1 < cnt) {
                sm.act[t1][wr0] = nv_act(ag1[ti] * g2, act_kind) * (au1[ti] * u2);
                sm.act[t1][wr1] = nv_act(ag3[ti] * g2, act_kind) * (au3[ti] * u2);
            }
        }
        __syncthreads();
        if (act_q != nullptr) {
            int half_id = lane >> 4;
            int sub16 = lane & 15;
            size_t aq_stride = (size_t)(n_ff >> 1);
            size_t as_stride = (size_t)(n_ff >> 4);
            for (int m = wid; m < cnt; m += 4) {
                int pr = sm_pairs[m];
                uint8_t* dq = act_q + (size_t)pr * aq_stride + (size_t)(row_base >> 1);
                uint8_t* ds = act_s + (size_t)pr * as_stride + (size_t)(row_base >> 4);
#pragma unroll
                for (int pass = 0; pass < 2; ++pass) {
                    int b_idx = pass * 2 + half_id;
                    float v = sm.act[m][b_idx * 16 + sub16];
                    float am = fabsf(v);
                    am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, 8));
                    am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, 4));
                    am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, 2));
                    am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, 1));
                    uint8_t sb = nv_cvt_ue4m3(fminf(am * (1.0f / 6.0f), 448.0f));
                    float sq = nv_e4m3x2_f2(sb).x;
                    float inv = (sq > 0.0f) ? (1.0f / sq) : 0.0f;
                    float vs = v * inv;
                    float vs_hi = __shfl_down_sync(0xffffffffu, vs, 1);
                    uint32_t b2 = nv_cvt_e2m1x2(vs, vs_hi) & 0xffu;
                    uint32_t b2_2 = __shfl_down_sync(0xffffffffu, b2, 2);
                    uint32_t b2_4 = __shfl_down_sync(0xffffffffu, b2, 4);
                    uint32_t b2_6 = __shfl_down_sync(0xffffffffu, b2, 6);
                    uint32_t w32 = b2 | (b2_2 << 8) | (b2_4 << 16) | (b2_6 << 24);
                    uint32_t w32_hi = __shfl_down_sync(0xffffffffu, w32, 8);
                    if (sub16 == 0) { *reinterpret_cast<uint2*>(dq + b_idx * 8) = make_uint2(w32, w32_hi); ds[b_idx] = sb; }
                }
            }
        } else {
            for (int m = wid; m < cnt; m += 4) {
                __half* dst = act_f16 + (size_t)sm_pairs[m] * n_ff + row_base;
                dst[lane] = __float2half(sm.act[m][lane]);
                dst[lane + 32] = __float2half(sm.act[m][lane + 32]);
            }
        }
        __syncthreads();
    }
#endif
}

__global__ void cu_moe_dn_wmma_nvfp4_b16_k(
    const uint8_t* __restrict__ w_down_exps, const float* __restrict__ s2_down,
    const uint8_t* __restrict__ act_q, const uint8_t* __restrict__ act_s,
    const float* __restrict__ d_wtop, const int* __restrict__ d_act_exps, const int* __restrict__ d_exp_offsets,
    const int* __restrict__ d_exp_pairs, const int* __restrict__ d_n_act,
    __half* __restrict__ slots_f16, float* __restrict__ out_f32, int n_embd, int n_ff, int topk)
{
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200 && defined(__CUDA_ARCH_SPECIFIC__)
    int n_tile = blockIdx.x;
    int ai = blockIdx.y;
    int row_base = n_tile * 128;
    if (row_base >= n_embd || ai >= d_n_act[0]) return;
    int eid = d_act_exps[ai];
    int p0 = d_exp_offsets[ai];
    int p1 = d_exp_offsets[ai + 1];
    if (p0 >= p1) return;
    int tid = threadIdx.x, wid = tid >> 5, lane = tid & 31, gid = lane >> 2, tid4 = lane & 3;
    int r_l = tid >> 2, c_l = tid & 3, wr0 = wid * 16 + gid, wr1 = wr0 + 8;
    size_t rbytes = nv_soa_row_bytes(n_ff), ebytes = (size_t)n_embd * rbytes;
    const uint8_t* wd_r0 = w_down_exps + (size_t)eid * ebytes + (size_t)(row_base + r_l) * rbytes;
    const uint8_t* wd_r1 = wd_r0 + (size_t)64 * rbytes;
    const uint8_t* sd_r0 = wd_r0 + (size_t)(n_ff >> 1), *sd_r1 = wd_r1 + (size_t)(n_ff >> 1);
    float d2 = s2_down[eid];

    __shared__ int sm_pairs[16];
    __shared__ union {
        struct {
            uint32_t w[2][128][16];
            uint32_t x[2][16][16];
            uint8_t sw[2][128][8];
            uint8_t sx[2][16][8];
        } inp;
        float out[16][129];
    } sm;

    size_t aq_stride = (size_t)(n_ff >> 1);
    size_t as_stride = (size_t)(n_ff >> 4);
    int n_steps = n_ff >> 7;
    int swz_c = c_l ^ (r_l & 3);
    for (int cur = p0; cur < p1; cur += 16) {
        int cnt = min(16, p1 - cur);
        if (tid < 16) sm_pairs[tid] = (tid < cnt) ? d_exp_pairs[cur + tid] : 0;
        __syncthreads();
        float acc0[2] = {0.0f, 0.0f}, acc1[2] = {0.0f, 0.0f}, acc2[2] = {0.0f, 0.0f}, acc3[2] = {0.0f, 0.0f};
        int pr_l = (r_l < cnt) ? sm_pairs[r_l] : 0;

        auto load_stage = [&](int st, int step) {
            int k0 = step << 7;
            size_t qoff = (size_t)(k0 >> 1) + (size_t)c_l * 16u;
            uint32_t dw0 = static_cast<uint32_t>(__cvta_generic_to_shared(&sm.inp.w[st][r_l][swz_c * 4]));
            uint32_t dw1 = static_cast<uint32_t>(__cvta_generic_to_shared(&sm.inp.w[st][r_l + 64][swz_c * 4]));
            asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" :: "r"(dw0), "l"(wd_r0 + qoff));
            asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" :: "r"(dw1), "l"(wd_r1 + qoff));
            if (c_l == 0) nv_cp_async8(&sm.inp.sw[st][r_l][0], sd_r0 + (k0 >> 4));
            else if (c_l == 1) nv_cp_async8(&sm.inp.sw[st][r_l + 64][0], sd_r1 + (k0 >> 4));
            if (r_l < 16) {
                if (r_l < cnt) {
                    uint32_t dx = static_cast<uint32_t>(__cvta_generic_to_shared(&sm.inp.x[st][r_l][swz_c * 4]));
                    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" :: "r"(dx), "l"(act_q + (size_t)pr_l * aq_stride + qoff));
                    if (c_l == 2) nv_cp_async8(&sm.inp.sx[st][r_l][0], act_s + (size_t)pr_l * as_stride + (k0 >> 4));
                } else {
                    *reinterpret_cast<uint4*>(&sm.inp.x[st][r_l][swz_c * 4]) = make_uint4(0u, 0u, 0u, 0u);
                    *reinterpret_cast<uint16_t*>(&sm.inp.sx[st][r_l][c_l * 2]) = 0u;
                }
            }
            asm volatile("cp.async.commit_group;\n" ::);
        };

        if (n_steps > 0) load_stage(0, 0);
        for (int step = 0; step < n_steps; ++step) {
            int st = step & 1;
            if (step + 1 < n_steps) {
                load_stage(st ^ 1, step + 1);
                asm volatile("cp.async.wait_group 1;\n" ::);
            } else {
                asm volatile("cp.async.wait_group 0;\n" ::);
            }
            __syncthreads();
#pragma unroll
            for (int ks = 0; ks < 2; ++ks) {
                int so = ks * 4;
                int ar = wid * 16 + (lane & 15);
                int ac = ks * 2 + (lane >> 4);
                uint32_t w_addr = static_cast<uint32_t>(__cvta_generic_to_shared(&sm.inp.w[st][ar][(ac ^ (ar & 3)) * 4]));
                uint32_t a0, a1, a2, a3;
                asm volatile("ldmatrix.sync.aligned.x4.m8n8.shared.b16 {%0, %1, %2, %3}, [%4];\n" : "=r"(a0), "=r"(a1), "=r"(a2), "=r"(a3) : "r"(w_addr));
                uint32_t swa = (tid4 == 0) ? *reinterpret_cast<const uint32_t*>(&sm.inp.sw[st][wr0][so]) : ((tid4 == 1) ? *reinterpret_cast<const uint32_t*>(&sm.inp.sw[st][wr1][so]) : 0u);
                int br = (lane >> 4) * 8 + (lane & 7);
                int bc = ks * 2 + ((lane >> 3) & 1);
                uint32_t ba = static_cast<uint32_t>(__cvta_generic_to_shared(&sm.inp.x[st][br][(bc ^ (br & 3)) * 4]));
                uint32_t b00, b10, b01, b11;
                asm volatile("ldmatrix.sync.aligned.x4.m8n8.shared.b16 {%0, %1, %2, %3}, [%4];\n" : "=r"(b00), "=r"(b10), "=r"(b01), "=r"(b11) : "r"(ba));
                uint32_t sxb0 = (tid4 == 0) ? *reinterpret_cast<const uint32_t*>(&sm.inp.sx[st][gid][so]) : 0u;
                asm volatile("mma.sync.aligned.m16n8k64.row.col.kind::mxf4nvf4.block_scale.scale_vec::4X.f32.e2m1.e2m1.f32.ue4m3 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13}, %14, {0, 0}, %15, {0, 0};\n"
                    : "=f"(acc0[0]), "=f"(acc1[0]), "=f"(acc2[0]), "=f"(acc3[0]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b00), "r"(b10), "f"(acc0[0]), "f"(acc1[0]), "f"(acc2[0]), "f"(acc3[0]), "r"(swa), "r"(sxb0));
                if (cnt > 8) {
                    uint32_t sxb1 = (tid4 == 0) ? *reinterpret_cast<const uint32_t*>(&sm.inp.sx[st][gid + 8][so]) : 0u;
                    asm volatile("mma.sync.aligned.m16n8k64.row.col.kind::mxf4nvf4.block_scale.scale_vec::4X.f32.e2m1.e2m1.f32.ue4m3 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13}, %14, {0, 0}, %15, {0, 0};\n"
                        : "=f"(acc0[1]), "=f"(acc1[1]), "=f"(acc2[1]), "=f"(acc3[1]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b01), "r"(b11), "f"(acc0[1]), "f"(acc1[1]), "f"(acc2[1]), "f"(acc3[1]), "r"(swa), "r"(sxb1));
                }
            }
            __syncthreads();
        }
#pragma unroll
        for (int ti = 0; ti < 2; ++ti) {
            int t0 = ti * 8 + tid4 * 2;
            int t1 = t0 + 1;
            if (t0 < cnt) { sm.out[t0][wr0] = acc0[ti] * d2; sm.out[t0][wr1] = acc2[ti] * d2; }
            if (t1 < cnt) { sm.out[t1][wr0] = acc1[ti] * d2; sm.out[t1][wr1] = acc3[ti] * d2; }
        }
        __syncthreads();
        for (int m0 = wid * 2; m0 < cnt; m0 += 16) {
            int m = m0 + (lane >> 4);
            if (m < cnt) {
                int pr = sm_pairs[m];
                float wt = d_wtop[pr];
                int c = (lane & 15) * 8;
                if (slots_f16 != nullptr) {
                    __half h8[8];
#pragma unroll
                    for (int j = 0; j < 8; ++j) h8[j] = __float2half(wt * sm.out[m][c + j]);
                    *reinterpret_cast<uint4*>(slots_f16 + (size_t)pr * n_embd + row_base + c) = *reinterpret_cast<const uint4*>(h8);
                } else {
                    float* dst = out_f32 + (size_t)(pr / topk) * n_embd + row_base + c;
#pragma unroll
                    for (int j = 0; j < 8; ++j) atomicAdd(&dst[j], wt * sm.out[m][c + j]);
                }
            }
        }
        __syncthreads();
    }
#endif
}

__global__ __launch_bounds__(256, 4) void cu_moe_gu_act_wmma_nvfp4_b16_k256_k(
    const uint8_t* __restrict__ w_gate_exps,
    const uint8_t* __restrict__ w_up_exps,
    const float* __restrict__ s2_gate,
    const float* __restrict__ s2_up,
    const uint8_t* __restrict__ x_q,
    const uint8_t* __restrict__ x_s,
    const int* __restrict__ d_act_exps,
    const int* __restrict__ d_exp_offsets,
    const int* __restrict__ d_exp_pairs,
    const int* __restrict__ d_n_act,
    __half* __restrict__ act_f16,
    uint8_t* __restrict__ act_q,
    uint8_t* __restrict__ act_s,
    int n_ff, int k_dim, int topk, int act_kind)
{
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200 && defined(__CUDA_ARCH_SPECIFIC__)
    int n_tile = blockIdx.x;
    int ai = blockIdx.y;
    int row_base = n_tile * 32;
    if (row_base >= n_ff || ai >= d_n_act[0]) return;
    int eid = d_act_exps[ai];
    int p0 = d_exp_offsets[ai];
    int p1 = d_exp_offsets[ai + 1];
    if (p0 >= p1) return;
    int tid = threadIdx.x, wid = tid >> 5, lane = tid & 31, gid = lane >> 2, tid4 = lane & 3;
    int r_l = tid >> 3, c_l = tid & 7;
    int wm = wid & 1, wk = wid >> 1;
    int wr0 = wm * 16 + gid, wr1 = wr0 + 8;
    size_t rbytes = nv_soa_row_bytes(k_dim), ebytes = (size_t)n_ff * rbytes;
    const uint8_t* wg_r = w_gate_exps + (size_t)eid * ebytes + (size_t)(row_base + r_l) * rbytes;
    const uint8_t* wu_r = w_up_exps + (size_t)eid * ebytes + (size_t)(row_base + r_l) * rbytes;
    const uint8_t* sg_r = wg_r + (size_t)(k_dim >> 1);
    const uint8_t* su_r = wu_r + (size_t)(k_dim >> 1);
    float g2 = s2_gate[eid], u2 = s2_up[eid];

    __shared__ int sm_pairs[16];
    __shared__ __align__(16) union {
        struct {
            uint32_t wg[2][32][32];
            uint32_t wu[2][32][32];
            uint32_t x[2][16][32];
            uint8_t sg[2][32][16];
            uint8_t su[2][32][16];
            uint8_t sx[2][16][16];
        } inp;
        float red[4][2][16][32];
    } sm;

    size_t xq_stride = (size_t)(k_dim >> 1);
    size_t xs_stride = (size_t)(k_dim >> 4);
    int n_steps = k_dim >> 8;
    int swz_c = c_l ^ (r_l & 7);
    for (int cur = p0; cur < p1; cur += 16) {
        int cnt = min(16, p1 - cur);
        if (tid < 16) sm_pairs[tid] = (tid < cnt) ? d_exp_pairs[cur + tid] : 0;
        __syncthreads();
        float ag0[2] = {0.0f, 0.0f}, ag1[2] = {0.0f, 0.0f}, ag2[2] = {0.0f, 0.0f}, ag3[2] = {0.0f, 0.0f};
        float au0[2] = {0.0f, 0.0f}, au1[2] = {0.0f, 0.0f}, au2[2] = {0.0f, 0.0f}, au3[2] = {0.0f, 0.0f};
        int tok_l = (r_l < cnt) ? (sm_pairs[r_l] / topk) : 0;

        auto load_stage = [&](int st, int step) {
            int k0 = step << 8;
            size_t qoff = (size_t)(k0 >> 1) + (size_t)c_l * 16u;
            size_t soff = (size_t)(k0 >> 4);
            uint32_t dwg = static_cast<uint32_t>(__cvta_generic_to_shared(&sm.inp.wg[st][r_l][swz_c * 4]));
            uint32_t dwu = static_cast<uint32_t>(__cvta_generic_to_shared(&sm.inp.wu[st][r_l][swz_c * 4]));
            asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" :: "r"(dwg), "l"(wg_r + qoff));
            asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" :: "r"(dwu), "l"(wu_r + qoff));
            if (c_l == 0) {
                uint32_t dsg = static_cast<uint32_t>(__cvta_generic_to_shared(&sm.inp.sg[st][r_l][0]));
                asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" :: "r"(dsg), "l"(sg_r + soff));
            } else if (c_l == 1) {
                uint32_t dsu = static_cast<uint32_t>(__cvta_generic_to_shared(&sm.inp.su[st][r_l][0]));
                asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" :: "r"(dsu), "l"(su_r + soff));
            }
            if (r_l < 16) {
                if (r_l < cnt) {
                    uint32_t dx = static_cast<uint32_t>(__cvta_generic_to_shared(&sm.inp.x[st][r_l][swz_c * 4]));
                    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" :: "r"(dx), "l"(x_q + (size_t)tok_l * xq_stride + qoff));
                    if (c_l == 2) {
                        uint32_t dsx = static_cast<uint32_t>(__cvta_generic_to_shared(&sm.inp.sx[st][r_l][0]));
                        asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" :: "r"(dsx), "l"(x_s + (size_t)tok_l * xs_stride + soff));
                    }
                } else {
                    *reinterpret_cast<uint4*>(&sm.inp.x[st][r_l][swz_c * 4]) = make_uint4(0u, 0u, 0u, 0u);
                    *reinterpret_cast<uint16_t*>(&sm.inp.sx[st][r_l][c_l * 2]) = 0u;
                }
            }
            asm volatile("cp.async.commit_group;\n" ::);
        };

        if (n_steps > 0) load_stage(0, 0);
        int so = wk * 4;
        int ar = wm * 16 + (lane & 15);
        int ac = wk * 2 + (lane >> 4);
        int swz_a = (ac ^ (ar & 7)) * 4;
        int br = (lane >> 4) * 8 + (lane & 7);
        int bc = wk * 2 + ((lane >> 3) & 1);
        int swz_b = (bc ^ (br & 7)) * 4;
        for (int step = 0; step < n_steps; ++step) {
            int st = step & 1;
            if (step + 1 < n_steps) {
                load_stage(st ^ 1, step + 1);
                asm volatile("cp.async.wait_group 1;\n" ::);
            } else {
                asm volatile("cp.async.wait_group 0;\n" ::);
            }
            __syncthreads();
            uint32_t g_addr = static_cast<uint32_t>(__cvta_generic_to_shared(&sm.inp.wg[st][ar][swz_a]));
            uint32_t u_addr = static_cast<uint32_t>(__cvta_generic_to_shared(&sm.inp.wu[st][ar][swz_a]));
            uint32_t ga0, ga1, ga2, ga3, ua0, ua1, ua2, ua3;
            asm volatile("ldmatrix.sync.aligned.x4.m8n8.shared.b16 {%0, %1, %2, %3}, [%4];\n" : "=r"(ga0), "=r"(ga1), "=r"(ga2), "=r"(ga3) : "r"(g_addr));
            asm volatile("ldmatrix.sync.aligned.x4.m8n8.shared.b16 {%0, %1, %2, %3}, [%4];\n" : "=r"(ua0), "=r"(ua1), "=r"(ua2), "=r"(ua3) : "r"(u_addr));
            uint32_t sga = (tid4 == 0) ? *reinterpret_cast<const uint32_t*>(&sm.inp.sg[st][wr0][so]) : ((tid4 == 1) ? *reinterpret_cast<const uint32_t*>(&sm.inp.sg[st][wr1][so]) : 0u);
            uint32_t sua = (tid4 == 0) ? *reinterpret_cast<const uint32_t*>(&sm.inp.su[st][wr0][so]) : ((tid4 == 1) ? *reinterpret_cast<const uint32_t*>(&sm.inp.su[st][wr1][so]) : 0u);
            uint32_t ba = static_cast<uint32_t>(__cvta_generic_to_shared(&sm.inp.x[st][br][swz_b]));
            uint32_t b00, b10, b01, b11;
            asm volatile("ldmatrix.sync.aligned.x4.m8n8.shared.b16 {%0, %1, %2, %3}, [%4];\n" : "=r"(b00), "=r"(b10), "=r"(b01), "=r"(b11) : "r"(ba));
            uint32_t sxb0 = (tid4 == 0) ? *reinterpret_cast<const uint32_t*>(&sm.inp.sx[st][gid][so]) : 0u;
            asm volatile("mma.sync.aligned.m16n8k64.row.col.kind::mxf4nvf4.block_scale.scale_vec::4X.f32.e2m1.e2m1.f32.ue4m3 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13}, %14, {0, 0}, %15, {0, 0};\n"
                : "=f"(ag0[0]), "=f"(ag1[0]), "=f"(ag2[0]), "=f"(ag3[0]) : "r"(ga0), "r"(ga1), "r"(ga2), "r"(ga3), "r"(b00), "r"(b10), "f"(ag0[0]), "f"(ag1[0]), "f"(ag2[0]), "f"(ag3[0]), "r"(sga), "r"(sxb0));
            asm volatile("mma.sync.aligned.m16n8k64.row.col.kind::mxf4nvf4.block_scale.scale_vec::4X.f32.e2m1.e2m1.f32.ue4m3 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13}, %14, {0, 0}, %15, {0, 0};\n"
                : "=f"(au0[0]), "=f"(au1[0]), "=f"(au2[0]), "=f"(au3[0]) : "r"(ua0), "r"(ua1), "r"(ua2), "r"(ua3), "r"(b00), "r"(b10), "f"(au0[0]), "f"(au1[0]), "f"(au2[0]), "f"(au3[0]), "r"(sua), "r"(sxb0));
            if (cnt > 8) {
                uint32_t sxb1 = (tid4 == 0) ? *reinterpret_cast<const uint32_t*>(&sm.inp.sx[st][gid + 8][so]) : 0u;
                asm volatile("mma.sync.aligned.m16n8k64.row.col.kind::mxf4nvf4.block_scale.scale_vec::4X.f32.e2m1.e2m1.f32.ue4m3 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13}, %14, {0, 0}, %15, {0, 0};\n"
                    : "=f"(ag0[1]), "=f"(ag1[1]), "=f"(ag2[1]), "=f"(ag3[1]) : "r"(ga0), "r"(ga1), "r"(ga2), "r"(ga3), "r"(b01), "r"(b11), "f"(ag0[1]), "f"(ag1[1]), "f"(ag2[1]), "f"(ag3[1]), "r"(sga), "r"(sxb1));
                asm volatile("mma.sync.aligned.m16n8k64.row.col.kind::mxf4nvf4.block_scale.scale_vec::4X.f32.e2m1.e2m1.f32.ue4m3 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13}, %14, {0, 0}, %15, {0, 0};\n"
                    : "=f"(au0[1]), "=f"(au1[1]), "=f"(au2[1]), "=f"(au3[1]) : "r"(ua0), "r"(ua1), "r"(ua2), "r"(ua3), "r"(b01), "r"(b11), "f"(au0[1]), "f"(au1[1]), "f"(au2[1]), "f"(au3[1]), "r"(sua), "r"(sxb1));
            }
            __syncthreads();
        }
#pragma unroll
        for (int ti = 0; ti < 2; ++ti) {
            int t0 = ti * 8 + tid4 * 2;
            int t1 = t0 + 1;
            if (t0 < cnt) {
                sm.red[wk][0][t0][wr0] = ag0[ti];
                sm.red[wk][0][t0][wr1] = ag2[ti];
                sm.red[wk][1][t0][wr0] = au0[ti];
                sm.red[wk][1][t0][wr1] = au2[ti];
            }
            if (t1 < cnt) {
                sm.red[wk][0][t1][wr0] = ag1[ti];
                sm.red[wk][0][t1][wr1] = ag3[ti];
                sm.red[wk][1][t1][wr0] = au1[ti];
                sm.red[wk][1][t1][wr1] = au3[ti];
            }
        }
        __syncthreads();
        if (act_q != nullptr) {
            int half_id = lane >> 4;
            int sub16 = lane & 15;
            size_t aq_stride = (size_t)(n_ff >> 1);
            size_t as_stride = (size_t)(n_ff >> 4);
            for (int m = wid; m < cnt; m += 8) {
                int pr = sm_pairs[m];
                float ag = sm.red[0][0][m][lane] + sm.red[1][0][m][lane] + sm.red[2][0][m][lane] + sm.red[3][0][m][lane];
                float au = sm.red[0][1][m][lane] + sm.red[1][1][m][lane] + sm.red[2][1][m][lane] + sm.red[3][1][m][lane];
                float v = nv_act(ag * g2, act_kind) * (au * u2);
                float am = fabsf(v);
                am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, 8));
                am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, 4));
                am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, 2));
                am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, 1));
                uint8_t sb = nv_cvt_ue4m3(fminf(am * (1.0f / 6.0f), 448.0f));
                float sq = nv_e4m3x2_f2(sb).x;
                float inv = (sq > 0.0f) ? (1.0f / sq) : 0.0f;
                float vs = v * inv;
                float vs_hi = __shfl_down_sync(0xffffffffu, vs, 1);
                uint32_t b2 = nv_cvt_e2m1x2(vs, vs_hi) & 0xffu;
                uint32_t b2_2 = __shfl_down_sync(0xffffffffu, b2, 2);
                uint32_t b2_4 = __shfl_down_sync(0xffffffffu, b2, 4);
                uint32_t b2_6 = __shfl_down_sync(0xffffffffu, b2, 6);
                uint32_t w32 = b2 | (b2_2 << 8) | (b2_4 << 16) | (b2_6 << 24);
                uint32_t w32_hi = __shfl_down_sync(0xffffffffu, w32, 8);
                if (sub16 == 0) {
                    uint8_t* dq = act_q + (size_t)pr * aq_stride + (size_t)(row_base >> 1);
                    uint8_t* ds = act_s + (size_t)pr * as_stride + (size_t)(row_base >> 4);
                    *reinterpret_cast<uint2*>(dq + half_id * 8) = make_uint2(w32, w32_hi);
                    ds[half_id] = sb;
                }
            }
        } else {
            for (int m = wid; m < cnt; m += 8) {
                float ag = sm.red[0][0][m][lane] + sm.red[1][0][m][lane] + sm.red[2][0][m][lane] + sm.red[3][0][m][lane];
                float au = sm.red[0][1][m][lane] + sm.red[1][1][m][lane] + sm.red[2][1][m][lane] + sm.red[3][1][m][lane];
                act_f16[(size_t)sm_pairs[m] * n_ff + row_base + lane] = __float2half(nv_act(ag * g2, act_kind) * (au * u2));
            }
        }
        if (cur + 16 < p1) __syncthreads();
    }
#endif
}

__global__ __launch_bounds__(256, 4) void cu_moe_dn_wmma_nvfp4_b16_k256_k(
    const uint8_t* __restrict__ w_down_exps, const float* __restrict__ s2_down,
    const uint8_t* __restrict__ act_q, const uint8_t* __restrict__ act_s,
    const float* __restrict__ d_wtop, const int* __restrict__ d_act_exps, const int* __restrict__ d_exp_offsets,
    const int* __restrict__ d_exp_pairs, const int* __restrict__ d_n_act,
    __half* __restrict__ slots_f16, float* __restrict__ out_f32, int n_embd, int n_ff, int topk)
{
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200 && defined(__CUDA_ARCH_SPECIFIC__)
    int n_tile = blockIdx.x;
    int ai = blockIdx.y;
    int row_base = n_tile * 64;
    if (row_base >= n_embd || ai >= d_n_act[0]) return;
    int eid = d_act_exps[ai];
    int p0 = d_exp_offsets[ai];
    int p1 = d_exp_offsets[ai + 1];
    if (p0 >= p1) return;
    int tid = threadIdx.x, wid = tid >> 5, lane = tid & 31, gid = lane >> 2, tid4 = lane & 3;
    int r_l = tid >> 3, c_l = tid & 7;
    int wm = wid & 3, wk = wid >> 2;
    int wr0 = wm * 16 + gid, wr1 = wr0 + 8;
    size_t rbytes = nv_soa_row_bytes(n_ff), ebytes = (size_t)n_embd * rbytes;
    const uint8_t* wd_r0 = w_down_exps + (size_t)eid * ebytes + (size_t)(row_base + r_l) * rbytes;
    const uint8_t* wd_r1 = wd_r0 + (size_t)32 * rbytes;
    const uint8_t* sd_r0 = wd_r0 + (size_t)(n_ff >> 1), *sd_r1 = wd_r1 + (size_t)(n_ff >> 1);
    float d2 = s2_down[eid];

    __shared__ int sm_pairs[16];
    __shared__ __align__(16) union {
        struct {
            uint32_t w[2][64][32];
            uint32_t x[2][16][32];
            uint8_t sw[2][64][16];
            uint8_t sx[2][16][16];
        } inp;
        float red[2][16][65];
    } sm;

    size_t aq_stride = (size_t)(n_ff >> 1);
    size_t as_stride = (size_t)(n_ff >> 4);
    int n_steps = n_ff >> 8;
    int swz_c = c_l ^ (r_l & 7);
    for (int cur = p0; cur < p1; cur += 16) {
        int cnt = min(16, p1 - cur);
        if (tid < 16) sm_pairs[tid] = (tid < cnt) ? d_exp_pairs[cur + tid] : 0;
        __syncthreads();
        float acc0[2] = {0.0f, 0.0f}, acc1[2] = {0.0f, 0.0f}, acc2[2] = {0.0f, 0.0f}, acc3[2] = {0.0f, 0.0f};
        int pr_l = (r_l < cnt) ? sm_pairs[r_l] : 0;

        auto load_stage = [&](int st, int step) {
            int k0 = step << 8;
            size_t qoff = (size_t)(k0 >> 1) + (size_t)c_l * 16u;
            size_t soff = (size_t)(k0 >> 4);
            uint32_t dw0 = static_cast<uint32_t>(__cvta_generic_to_shared(&sm.inp.w[st][r_l][swz_c * 4]));
            uint32_t dw1 = static_cast<uint32_t>(__cvta_generic_to_shared(&sm.inp.w[st][r_l + 32][swz_c * 4]));
            asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" :: "r"(dw0), "l"(wd_r0 + qoff));
            asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" :: "r"(dw1), "l"(wd_r1 + qoff));
            if (c_l == 0) {
                uint32_t ds0 = static_cast<uint32_t>(__cvta_generic_to_shared(&sm.inp.sw[st][r_l][0]));
                asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" :: "r"(ds0), "l"(sd_r0 + soff));
            } else if (c_l == 1) {
                uint32_t ds1 = static_cast<uint32_t>(__cvta_generic_to_shared(&sm.inp.sw[st][r_l + 32][0]));
                asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" :: "r"(ds1), "l"(sd_r1 + soff));
            }
            if (r_l < 16) {
                if (r_l < cnt) {
                    uint32_t dx = static_cast<uint32_t>(__cvta_generic_to_shared(&sm.inp.x[st][r_l][swz_c * 4]));
                    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" :: "r"(dx), "l"(act_q + (size_t)pr_l * aq_stride + qoff));
                    if (c_l == 2) {
                        uint32_t dsx = static_cast<uint32_t>(__cvta_generic_to_shared(&sm.inp.sx[st][r_l][0]));
                        asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" :: "r"(dsx), "l"(act_s + (size_t)pr_l * as_stride + soff));
                    }
                } else {
                    *reinterpret_cast<uint4*>(&sm.inp.x[st][r_l][swz_c * 4]) = make_uint4(0u, 0u, 0u, 0u);
                    *reinterpret_cast<uint16_t*>(&sm.inp.sx[st][r_l][c_l * 2]) = 0u;
                }
            }
            asm volatile("cp.async.commit_group;\n" ::);
        };

        if (n_steps > 0) load_stage(0, 0);
        int ar = wm * 16 + (lane & 15);
        int br = (lane >> 4) * 8 + (lane & 7);
        for (int step = 0; step < n_steps; ++step) {
            int st = step & 1;
            if (step + 1 < n_steps) {
                load_stage(st ^ 1, step + 1);
                asm volatile("cp.async.wait_group 1;\n" ::);
            } else {
                asm volatile("cp.async.wait_group 0;\n" ::);
            }
            __syncthreads();
#pragma unroll
            for (int kh = 0; kh < 2; ++kh) {
                int ks = wk * 2 + kh;
                int so = ks * 4;
                int ac = ks * 2 + (lane >> 4);
                uint32_t w_addr = static_cast<uint32_t>(__cvta_generic_to_shared(&sm.inp.w[st][ar][(ac ^ (ar & 7)) * 4]));
                uint32_t a0, a1, a2, a3;
                asm volatile("ldmatrix.sync.aligned.x4.m8n8.shared.b16 {%0, %1, %2, %3}, [%4];\n" : "=r"(a0), "=r"(a1), "=r"(a2), "=r"(a3) : "r"(w_addr));
                uint32_t swa = (tid4 == 0) ? *reinterpret_cast<const uint32_t*>(&sm.inp.sw[st][wr0][so]) : ((tid4 == 1) ? *reinterpret_cast<const uint32_t*>(&sm.inp.sw[st][wr1][so]) : 0u);
                int bc = ks * 2 + ((lane >> 3) & 1);
                uint32_t ba = static_cast<uint32_t>(__cvta_generic_to_shared(&sm.inp.x[st][br][(bc ^ (br & 7)) * 4]));
                uint32_t b00, b10, b01, b11;
                asm volatile("ldmatrix.sync.aligned.x4.m8n8.shared.b16 {%0, %1, %2, %3}, [%4];\n" : "=r"(b00), "=r"(b10), "=r"(b01), "=r"(b11) : "r"(ba));
                uint32_t sxb0 = (tid4 == 0) ? *reinterpret_cast<const uint32_t*>(&sm.inp.sx[st][gid][so]) : 0u;
                asm volatile("mma.sync.aligned.m16n8k64.row.col.kind::mxf4nvf4.block_scale.scale_vec::4X.f32.e2m1.e2m1.f32.ue4m3 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13}, %14, {0, 0}, %15, {0, 0};\n"
                    : "=f"(acc0[0]), "=f"(acc1[0]), "=f"(acc2[0]), "=f"(acc3[0]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b00), "r"(b10), "f"(acc0[0]), "f"(acc1[0]), "f"(acc2[0]), "f"(acc3[0]), "r"(swa), "r"(sxb0));
                if (cnt > 8) {
                    uint32_t sxb1 = (tid4 == 0) ? *reinterpret_cast<const uint32_t*>(&sm.inp.sx[st][gid + 8][so]) : 0u;
                    asm volatile("mma.sync.aligned.m16n8k64.row.col.kind::mxf4nvf4.block_scale.scale_vec::4X.f32.e2m1.e2m1.f32.ue4m3 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13}, %14, {0, 0}, %15, {0, 0};\n"
                        : "=f"(acc0[1]), "=f"(acc1[1]), "=f"(acc2[1]), "=f"(acc3[1]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b01), "r"(b11), "f"(acc0[1]), "f"(acc1[1]), "f"(acc2[1]), "f"(acc3[1]), "r"(swa), "r"(sxb1));
                }
            }
            __syncthreads();
        }
#pragma unroll
        for (int ti = 0; ti < 2; ++ti) {
            int t0 = ti * 8 + tid4 * 2;
            int t1 = t0 + 1;
            if (t0 < cnt) { sm.red[wk][t0][wr0] = acc0[ti] * d2; sm.red[wk][t0][wr1] = acc2[ti] * d2; }
            if (t1 < cnt) { sm.red[wk][t1][wr0] = acc1[ti] * d2; sm.red[wk][t1][wr1] = acc3[ti] * d2; }
        }
        __syncthreads();
        for (int m = wid; m < cnt; m += 8) {
            int pr = sm_pairs[m];
            float wt = d_wtop[pr];
            int c = lane * 2;
            float v0 = wt * (sm.red[0][m][c] + sm.red[1][m][c]);
            float v1 = wt * (sm.red[0][m][c + 1] + sm.red[1][m][c + 1]);
            if (slots_f16 != nullptr) {
                *reinterpret_cast<__half2*>(slots_f16 + (size_t)pr * n_embd + row_base + c) = __float22half2_rn(make_float2(v0, v1));
            } else {
                float* dst = out_f32 + (size_t)(pr / topk) * n_embd + row_base + c;
                atomicAdd(&dst[0], v0);
                atomicAdd(&dst[1], v1);
            }
        }
        if (cur + 16 < p1) __syncthreads();
    }
#endif
}

static __device__ __forceinline__ uint32_t nv3_load_reg_even(const uint32_t* base3, int tid4) {
    if (tid4 < 3) return base3[tid4] | 0x11111111u;
    uint32_t b0 = base3[0], b1 = base3[1], b2 = base3[2];
    return (((b0 & 0x11111111u) << 1) | ((b1 & 0x11111111u) << 2) | ((b2 & 0x11111111u) << 3)) | 0x11111111u;
}

__global__ void cu_nvfp4_to_nvfp3_k(
    const uint8_t* __restrict__ src,
    uint8_t* __restrict__ dst,
    int n_rows_tot, int k_dim)
{
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200 && defined(__CUDA_ARCH_SPECIFIC__)
    int row = blockIdx.x;
    if (row >= n_rows_tot) return;
    int nblk32 = k_dim >> 5;
    size_t rb4 = nv_soa_row_bytes(k_dim);
    size_t rb3 = nv3_soa_row_bytes(k_dim);
    const uint8_t* sr = src + (size_t)row * rb4;
    const uint8_t* ss = sr + (size_t)(k_dim >> 1);
    uint8_t* dr = dst + (size_t)row * rb3;
    uint32_t* dq = reinterpret_cast<uint32_t*>(dr);
    uint8_t* ds = dr + (((size_t)k_dim * 3u) >> 3);
    const float mults[8] = {0.42f, 0.54f, 0.66f, 0.78f, 0.90f, 1.00f, 1.12f, 1.25f};
    for (int bi = threadIdx.x; bi < nblk32; bi += blockDim.x) {
        uint4 q4 = reinterpret_cast<const uint4*>(sr)[bi];
        float s0 = nv_e4m3x2_f2((uint16_t)ss[bi * 2]).x;
        float s1 = nv_e4m3x2_f2((uint16_t)ss[bi * 2 + 1]).x;
        uint32_t ww[4] = {q4.x, q4.y, q4.z, q4.w};
        float wf[32];
        float am[2] = {0.0f, 0.0f};
#pragma unroll
        for (int g = 0; g < 4; ++g) {
            int h = g >> 1;
            float sc = (h == 0) ? s0 : s1;
            uint32_t u = ww[g];
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                float2 f2 = nv_e2m1x2_f2(u >> (j * 8));
                float a = f2.x * sc, b = f2.y * sc;
                wf[g * 8 + j * 2] = a;
                wf[g * 8 + j * 2 + 1] = b;
                am[h] = fmaxf(am[h], fmaxf(fabsf(a), fabsf(b)));
            }
        }
        uint8_t best_sb[2] = {0u, 0u};
        float best_inv[2] = {0.0f, 0.0f};
#pragma unroll
        for (int h = 0; h < 2; ++h) {
            if (am[h] > 1e-30f) {
                float best_err = 1e30f;
#pragma unroll
                for (int t = 0; t < 8; ++t) {
                    uint8_t sb = nv_cvt_ue4m3(fminf((am[h] * (1.0f / 6.0f)) * mults[t], 448.0f));
                    float sq = nv_e4m3x2_f2((uint16_t)sb).x;
                    if (sq <= 0.0f) continue;
                    float inv = 1.0f / sq;
                    float err = 0.0f;
#pragma unroll
                    for (int i = 0; i < 16; ++i) {
                        float v = wf[h * 16 + i];
                        float ax = fabsf(v) * inv;
                        float qv = (ax < 1.0f) ? 0.5f : ((ax < 2.25f) ? 1.5f : ((ax < 4.5f) ? 3.0f : 6.0f));
                        if (v < 0.0f) qv = -qv;
                        float r = qv * sq - v;
                        err = fmaf(r, r, err);
                    }
                    if (err < best_err) {
                        best_err = err;
                        best_sb[h] = sb;
                        best_inv[h] = inv;
                    }
                }
            }
        }
        uint32_t q[4] = {0u, 0u, 0u, 0u};
#pragma unroll
        for (int g = 0; g < 4; ++g) {
            float inv = best_inv[g >> 1];
            uint32_t w32 = 0u;
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                float v = wf[g * 8 + j];
                float ax = fabsf(v) * inv;
                uint32_t c = (ax < 1.0f) ? 0u : ((ax < 2.25f) ? 2u : ((ax < 4.5f) ? 4u : 6u));
                if (v < 0.0f) c |= 8u;
                w32 |= (c << (j * 4));
            }
            q[g] = w32;
        }
        dq[bi * 3 + 0] = (q[0] & 0xEEEEEEEEu) | ((q[3] >> 1) & 0x11111111u);
        dq[bi * 3 + 1] = (q[1] & 0xEEEEEEEEu) | ((q[3] >> 2) & 0x11111111u);
        dq[bi * 3 + 2] = (q[2] & 0xEEEEEEEEu) | ((q[3] >> 3) & 0x11111111u);
        ds[bi * 2 + 0] = best_sb[0];
        ds[bi * 2 + 1] = best_sb[1];
    }
#endif
}

__global__ __launch_bounds__(256, 4) void cu_moe_gu_act_wmma_nvfp3_b16_k256_k(
    const uint8_t* __restrict__ w_gate_exps,
    const uint8_t* __restrict__ w_up_exps,
    const float* __restrict__ s2_gate,
    const float* __restrict__ s2_up,
    const uint8_t* __restrict__ x_q,
    const uint8_t* __restrict__ x_s,
    const int* __restrict__ d_act_exps,
    const int* __restrict__ d_exp_offsets,
    const int* __restrict__ d_exp_pairs,
    const int* __restrict__ d_n_act,
    __half* __restrict__ act_f16,
    uint8_t* __restrict__ act_q,
    uint8_t* __restrict__ act_s,
    int n_ff, int k_dim, int topk, int act_kind)
{
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200 && defined(__CUDA_ARCH_SPECIFIC__)
    int n_tile = blockIdx.x;
    int ai = blockIdx.y;
    int row_base = n_tile * 32;
    if (row_base >= n_ff || ai >= d_n_act[0]) return;
    int eid = d_act_exps[ai];
    int p0 = d_exp_offsets[ai];
    int p1 = d_exp_offsets[ai + 1];
    if (p0 >= p1) return;
    int tid = threadIdx.x, wid = tid >> 5, lane = tid & 31, gid = lane >> 2, tid4 = lane & 3;
    int r_l = tid >> 3, c_l = tid & 7;
    int wm = wid & 1, wk = wid >> 1;
    int wr0 = wm * 16 + gid, wr1 = wr0 + 8;
    size_t rbytes = nv3_soa_row_bytes(k_dim), ebytes = (size_t)n_ff * rbytes;
    size_t q_bytes = ((size_t)k_dim * 3u) >> 3;
    const uint8_t* wg_r = w_gate_exps + (size_t)eid * ebytes + (size_t)(row_base + r_l) * rbytes;
    const uint8_t* wu_r = w_up_exps + (size_t)eid * ebytes + (size_t)(row_base + r_l) * rbytes;
    const uint8_t* sg_r = wg_r + q_bytes;
    const uint8_t* su_r = wu_r + q_bytes;
    float g2 = s2_gate[eid], u2 = s2_up[eid];

    __shared__ int sm_pairs[16];
    __shared__ __align__(16) union {
        struct {
            uint32_t wg[2][32][28];
            uint32_t wu[2][32][28];
            uint32_t x[2][16][32];
            uint8_t sg[2][32][16];
            uint8_t su[2][32][16];
            uint8_t sx[2][16][16];
        } inp;
        float red[4][2][16][32];
    } sm;

    size_t xq_stride = (size_t)(k_dim >> 1);
    size_t xs_stride = (size_t)(k_dim >> 4);
    int n_steps = k_dim >> 8;
    int swz_c = c_l ^ (r_l & 7);
    for (int cur = p0; cur < p1; cur += 16) {
        int cnt = min(16, p1 - cur);
        if (tid < 16) sm_pairs[tid] = (tid < cnt) ? d_exp_pairs[cur + tid] : 0;
        __syncthreads();
        float ag0[2] = {0.0f, 0.0f}, ag1[2] = {0.0f, 0.0f}, ag2[2] = {0.0f, 0.0f}, ag3[2] = {0.0f, 0.0f};
        float au0[2] = {0.0f, 0.0f}, au1[2] = {0.0f, 0.0f}, au2[2] = {0.0f, 0.0f}, au3[2] = {0.0f, 0.0f};
        int tok_l = (r_l < cnt) ? (sm_pairs[r_l] / topk) : 0;

        auto load_stage = [&](int st, int step) {
            int k0 = step << 8;
            if (c_l < 6) {
                size_t woff = (size_t)step * 96u + (size_t)c_l * 16u;
                uint32_t dwg = static_cast<uint32_t>(__cvta_generic_to_shared(&sm.inp.wg[st][r_l][c_l * 4]));
                uint32_t dwu = static_cast<uint32_t>(__cvta_generic_to_shared(&sm.inp.wu[st][r_l][c_l * 4]));
                asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" :: "r"(dwg), "l"(wg_r + woff));
                asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" :: "r"(dwu), "l"(wu_r + woff));
            } else if (c_l == 6) {
                uint32_t dsg = static_cast<uint32_t>(__cvta_generic_to_shared(&sm.inp.sg[st][r_l][0]));
                asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" :: "r"(dsg), "l"(sg_r + (size_t)(k0 >> 4)));
            } else {
                uint32_t dsu = static_cast<uint32_t>(__cvta_generic_to_shared(&sm.inp.su[st][r_l][0]));
                asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" :: "r"(dsu), "l"(su_r + (size_t)(k0 >> 4)));
            }
            if (r_l < 16) {
                size_t qoff = (size_t)(k0 >> 1) + (size_t)c_l * 16u;
                size_t soff = (size_t)(k0 >> 4);
                if (r_l < cnt) {
                    uint32_t dx = static_cast<uint32_t>(__cvta_generic_to_shared(&sm.inp.x[st][r_l][swz_c * 4]));
                    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" :: "r"(dx), "l"(x_q + (size_t)tok_l * xq_stride + qoff));
                    if (c_l == 2) {
                        uint32_t dsx = static_cast<uint32_t>(__cvta_generic_to_shared(&sm.inp.sx[st][r_l][0]));
                        asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" :: "r"(dsx), "l"(x_s + (size_t)tok_l * xs_stride + soff));
                    }
                } else {
                    *reinterpret_cast<uint4*>(&sm.inp.x[st][r_l][swz_c * 4]) = make_uint4(0u, 0u, 0u, 0u);
                    *reinterpret_cast<uint16_t*>(&sm.inp.sx[st][r_l][c_l * 2]) = 0u;
                }
            }
            asm volatile("cp.async.commit_group;\n" ::);
        };

        if (n_steps > 0) load_stage(0, 0);
        int so = wk * 4;
        int br = (lane >> 4) * 8 + (lane & 7);
        int bc = wk * 2 + ((lane >> 3) & 1);
        int swz_b = (bc ^ (br & 7)) * 4;
        for (int step = 0; step < n_steps; ++step) {
            int st = step & 1;
            if (step + 1 < n_steps) {
                load_stage(st ^ 1, step + 1);
                asm volatile("cp.async.wait_group 1;\n" ::);
            } else {
                asm volatile("cp.async.wait_group 0;\n" ::);
            }
            __syncthreads();
            uint32_t ga0 = nv3_load_reg_even(&sm.inp.wg[st][wr0][wk * 6 + 0], tid4);
            uint32_t ga1 = nv3_load_reg_even(&sm.inp.wg[st][wr1][wk * 6 + 0], tid4);
            uint32_t ga2 = nv3_load_reg_even(&sm.inp.wg[st][wr0][wk * 6 + 3], tid4);
            uint32_t ga3 = nv3_load_reg_even(&sm.inp.wg[st][wr1][wk * 6 + 3], tid4);
            uint32_t ua0 = nv3_load_reg_even(&sm.inp.wu[st][wr0][wk * 6 + 0], tid4);
            uint32_t ua1 = nv3_load_reg_even(&sm.inp.wu[st][wr1][wk * 6 + 0], tid4);
            uint32_t ua2 = nv3_load_reg_even(&sm.inp.wu[st][wr0][wk * 6 + 3], tid4);
            uint32_t ua3 = nv3_load_reg_even(&sm.inp.wu[st][wr1][wk * 6 + 3], tid4);
            uint32_t sga = (tid4 == 0) ? *reinterpret_cast<const uint32_t*>(&sm.inp.sg[st][wr0][so])
                         : ((tid4 == 1) ? *reinterpret_cast<const uint32_t*>(&sm.inp.sg[st][wr1][so]) : 0u);
            uint32_t sua = (tid4 == 0) ? *reinterpret_cast<const uint32_t*>(&sm.inp.su[st][wr0][so])
                         : ((tid4 == 1) ? *reinterpret_cast<const uint32_t*>(&sm.inp.su[st][wr1][so]) : 0u);
            uint32_t ba = static_cast<uint32_t>(__cvta_generic_to_shared(&sm.inp.x[st][br][swz_b]));
            uint32_t b00, b10, b01, b11;
            asm volatile("ldmatrix.sync.aligned.x4.m8n8.shared.b16 {%0, %1, %2, %3}, [%4];\n" : "=r"(b00), "=r"(b10), "=r"(b01), "=r"(b11) : "r"(ba));
            uint32_t sxb0 = (tid4 == 0) ? *reinterpret_cast<const uint32_t*>(&sm.inp.sx[st][gid][so]) : 0u;
            asm volatile("mma.sync.aligned.m16n8k64.row.col.kind::mxf4nvf4.block_scale.scale_vec::4X.f32.e2m1.e2m1.f32.ue4m3 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13}, %14, {0, 0}, %15, {0, 0};\n"
                : "=f"(ag0[0]), "=f"(ag1[0]), "=f"(ag2[0]), "=f"(ag3[0]) : "r"(ga0), "r"(ga1), "r"(ga2), "r"(ga3), "r"(b00), "r"(b10), "f"(ag0[0]), "f"(ag1[0]), "f"(ag2[0]), "f"(ag3[0]), "r"(sga), "r"(sxb0));
            asm volatile("mma.sync.aligned.m16n8k64.row.col.kind::mxf4nvf4.block_scale.scale_vec::4X.f32.e2m1.e2m1.f32.ue4m3 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13}, %14, {0, 0}, %15, {0, 0};\n"
                : "=f"(au0[0]), "=f"(au1[0]), "=f"(au2[0]), "=f"(au3[0]) : "r"(ua0), "r"(ua1), "r"(ua2), "r"(ua3), "r"(b00), "r"(b10), "f"(au0[0]), "f"(au1[0]), "f"(au2[0]), "f"(au3[0]), "r"(sua), "r"(sxb0));
            if (cnt > 8) {
                uint32_t sxb1 = (tid4 == 0) ? *reinterpret_cast<const uint32_t*>(&sm.inp.sx[st][gid + 8][so]) : 0u;
                asm volatile("mma.sync.aligned.m16n8k64.row.col.kind::mxf4nvf4.block_scale.scale_vec::4X.f32.e2m1.e2m1.f32.ue4m3 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13}, %14, {0, 0}, %15, {0, 0};\n"
                    : "=f"(ag0[1]), "=f"(ag1[1]), "=f"(ag2[1]), "=f"(ag3[1]) : "r"(ga0), "r"(ga1), "r"(ga2), "r"(ga3), "r"(b01), "r"(b11), "f"(ag0[1]), "f"(ag1[1]), "f"(ag2[1]), "f"(ag3[1]), "r"(sga), "r"(sxb1));
                asm volatile("mma.sync.aligned.m16n8k64.row.col.kind::mxf4nvf4.block_scale.scale_vec::4X.f32.e2m1.e2m1.f32.ue4m3 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13}, %14, {0, 0}, %15, {0, 0};\n"
                    : "=f"(au0[1]), "=f"(au1[1]), "=f"(au2[1]), "=f"(au3[1]) : "r"(ua0), "r"(ua1), "r"(ua2), "r"(ua3), "r"(b01), "r"(b11), "f"(au0[1]), "f"(au1[1]), "f"(au2[1]), "f"(au3[1]), "r"(sua), "r"(sxb1));
            }
            __syncthreads();
        }
#pragma unroll
        for (int ti = 0; ti < 2; ++ti) {
            int t0 = ti * 8 + tid4 * 2;
            int t1 = t0 + 1;
            if (t0 < cnt) {
                sm.red[wk][0][t0][wr0] = ag0[ti];
                sm.red[wk][0][t0][wr1] = ag2[ti];
                sm.red[wk][1][t0][wr0] = au0[ti];
                sm.red[wk][1][t0][wr1] = au2[ti];
            }
            if (t1 < cnt) {
                sm.red[wk][0][t1][wr0] = ag1[ti];
                sm.red[wk][0][t1][wr1] = ag3[ti];
                sm.red[wk][1][t1][wr0] = au1[ti];
                sm.red[wk][1][t1][wr1] = au3[ti];
            }
        }
        __syncthreads();
        if (act_q != nullptr) {
            int half_id = lane >> 4;
            int sub16 = lane & 15;
            size_t aq_stride = (size_t)(n_ff >> 1);
            size_t as_stride = (size_t)(n_ff >> 4);
            for (int m = wid; m < cnt; m += 8) {
                int pr = sm_pairs[m];
                float ag = sm.red[0][0][m][lane] + sm.red[1][0][m][lane] + sm.red[2][0][m][lane] + sm.red[3][0][m][lane];
                float au = sm.red[0][1][m][lane] + sm.red[1][1][m][lane] + sm.red[2][1][m][lane] + sm.red[3][1][m][lane];
                float v = nv_act(ag * g2, act_kind) * (au * u2);
                float am = fabsf(v);
                am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, 8));
                am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, 4));
                am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, 2));
                am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, 1));
                uint8_t sb = nv_cvt_ue4m3(fminf(am * (1.0f / 6.0f), 448.0f));
                float sq = nv_e4m3x2_f2(sb).x;
                float inv = (sq > 0.0f) ? (1.0f / sq) : 0.0f;
                float vs = v * inv;
                float vs_hi = __shfl_down_sync(0xffffffffu, vs, 1);
                uint32_t b2 = nv_cvt_e2m1x2(vs, vs_hi) & 0xffu;
                uint32_t b2_2 = __shfl_down_sync(0xffffffffu, b2, 2);
                uint32_t b2_4 = __shfl_down_sync(0xffffffffu, b2, 4);
                uint32_t b2_6 = __shfl_down_sync(0xffffffffu, b2, 6);
                uint32_t w32 = b2 | (b2_2 << 8) | (b2_4 << 16) | (b2_6 << 24);
                uint32_t w32_hi = __shfl_down_sync(0xffffffffu, w32, 8);
                if (sub16 == 0) {
                    uint8_t* dq = act_q + (size_t)pr * aq_stride + (size_t)(row_base >> 1);
                    uint8_t* ds = act_s + (size_t)pr * as_stride + (size_t)(row_base >> 4);
                    *reinterpret_cast<uint2*>(dq + half_id * 8) = make_uint2(w32, w32_hi);
                    ds[half_id] = sb;
                }
            }
        } else {
            for (int m = wid; m < cnt; m += 8) {
                float ag = sm.red[0][0][m][lane] + sm.red[1][0][m][lane] + sm.red[2][0][m][lane] + sm.red[3][0][m][lane];
                float au = sm.red[0][1][m][lane] + sm.red[1][1][m][lane] + sm.red[2][1][m][lane] + sm.red[3][1][m][lane];
                act_f16[(size_t)sm_pairs[m] * n_ff + row_base + lane] = __float2half(nv_act(ag * g2, act_kind) * (au * u2));
            }
        }
        if (cur + 16 < p1) __syncthreads();
    }
#endif
}

__global__ __launch_bounds__(256, 4) void cu_moe_dn_wmma_nvfp3_b16_k256_k(
    const uint8_t* __restrict__ w_down_exps, const float* __restrict__ s2_down,
    const uint8_t* __restrict__ act_q, const uint8_t* __restrict__ act_s,
    const float* __restrict__ d_wtop, const int* __restrict__ d_act_exps, const int* __restrict__ d_exp_offsets,
    const int* __restrict__ d_exp_pairs, const int* __restrict__ d_n_act,
    __half* __restrict__ slots_f16, float* __restrict__ out_f32, int n_embd, int n_ff, int topk)
{
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200 && defined(__CUDA_ARCH_SPECIFIC__)
    int n_tile = blockIdx.x;
    int ai = blockIdx.y;
    int row_base = n_tile * 64;
    if (row_base >= n_embd || ai >= d_n_act[0]) return;
    int eid = d_act_exps[ai];
    int p0 = d_exp_offsets[ai];
    int p1 = d_exp_offsets[ai + 1];
    if (p0 >= p1) return;
    int tid = threadIdx.x, wid = tid >> 5, lane = tid & 31, gid = lane >> 2, tid4 = lane & 3;
    int r_l = tid >> 3, c_l = tid & 7;
    int wm = wid & 3, wk = wid >> 2;
    int wr0 = wm * 16 + gid, wr1 = wr0 + 8;
    size_t rbytes = nv3_soa_row_bytes(n_ff), ebytes = (size_t)n_embd * rbytes;
    size_t q_bytes = ((size_t)n_ff * 3u) >> 3;
    const uint8_t* wd_r0 = w_down_exps + (size_t)eid * ebytes + (size_t)(row_base + r_l) * rbytes;
    const uint8_t* wd_r1 = wd_r0 + (size_t)32 * rbytes;
    const uint8_t* sd_r0 = wd_r0 + q_bytes, *sd_r1 = wd_r1 + q_bytes;
    float d2 = s2_down[eid];

    __shared__ int sm_pairs[16];
    __shared__ __align__(16) union {
        struct {
            uint32_t w[2][64][28];
            uint32_t x[2][16][32];
            uint8_t sw[2][64][16];
            uint8_t sx[2][16][16];
        } inp;
        float red[2][16][65];
    } sm;

    size_t aq_stride = (size_t)(n_ff >> 1);
    size_t as_stride = (size_t)(n_ff >> 4);
    int n_steps = n_ff >> 8;
    int swz_c = c_l ^ (r_l & 7);
    for (int cur = p0; cur < p1; cur += 16) {
        int cnt = min(16, p1 - cur);
        if (tid < 16) sm_pairs[tid] = (tid < cnt) ? d_exp_pairs[cur + tid] : 0;
        __syncthreads();
        float acc0[2] = {0.0f, 0.0f}, acc1[2] = {0.0f, 0.0f}, acc2[2] = {0.0f, 0.0f}, acc3[2] = {0.0f, 0.0f};
        int pr_l = (r_l < cnt) ? sm_pairs[r_l] : 0;

        auto load_stage = [&](int st, int step) {
            int k0 = step << 8;
            if (c_l < 6) {
                size_t woff = (size_t)step * 96u + (size_t)c_l * 16u;
                uint32_t dw0 = static_cast<uint32_t>(__cvta_generic_to_shared(&sm.inp.w[st][r_l][c_l * 4]));
                uint32_t dw1 = static_cast<uint32_t>(__cvta_generic_to_shared(&sm.inp.w[st][r_l + 32][c_l * 4]));
                asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" :: "r"(dw0), "l"(wd_r0 + woff));
                asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" :: "r"(dw1), "l"(wd_r1 + woff));
            } else if (c_l == 6) {
                uint32_t dsw0 = static_cast<uint32_t>(__cvta_generic_to_shared(&sm.inp.sw[st][r_l][0]));
                asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" :: "r"(dsw0), "l"(sd_r0 + (size_t)(k0 >> 4)));
            } else {
                uint32_t dsw1 = static_cast<uint32_t>(__cvta_generic_to_shared(&sm.inp.sw[st][r_l + 32][0]));
                asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" :: "r"(dsw1), "l"(sd_r1 + (size_t)(k0 >> 4)));
            }
            if (r_l < 16) {
                size_t qoff = (size_t)(k0 >> 1) + (size_t)c_l * 16u;
                size_t soff = (size_t)(k0 >> 4);
                if (r_l < cnt) {
                    uint32_t dx = static_cast<uint32_t>(__cvta_generic_to_shared(&sm.inp.x[st][r_l][swz_c * 4]));
                    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" :: "r"(dx), "l"(act_q + (size_t)pr_l * aq_stride + qoff));
                    if (c_l == 2) {
                        uint32_t dsx = static_cast<uint32_t>(__cvta_generic_to_shared(&sm.inp.sx[st][r_l][0]));
                        asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" :: "r"(dsx), "l"(act_s + (size_t)pr_l * as_stride + soff));
                    }
                } else {
                    *reinterpret_cast<uint4*>(&sm.inp.x[st][r_l][swz_c * 4]) = make_uint4(0u, 0u, 0u, 0u);
                    *reinterpret_cast<uint16_t*>(&sm.inp.sx[st][r_l][c_l * 2]) = 0u;
                }
            }
            asm volatile("cp.async.commit_group;\n" ::);
        };

        if (n_steps > 0) load_stage(0, 0);
        int br = (lane >> 4) * 8 + (lane & 7);
        for (int step = 0; step < n_steps; ++step) {
            int st = step & 1;
            if (step + 1 < n_steps) {
                load_stage(st ^ 1, step + 1);
                asm volatile("cp.async.wait_group 1;\n" ::);
            } else {
                asm volatile("cp.async.wait_group 0;\n" ::);
            }
            __syncthreads();
#pragma unroll
            for (int kh = 0; kh < 2; ++kh) {
                int ks = wk * 2 + kh;
                int so = ks * 4;
                uint32_t a0 = nv3_load_reg_even(&sm.inp.w[st][wr0][ks * 6 + 0], tid4);
                uint32_t a1 = nv3_load_reg_even(&sm.inp.w[st][wr1][ks * 6 + 0], tid4);
                uint32_t a2 = nv3_load_reg_even(&sm.inp.w[st][wr0][ks * 6 + 3], tid4);
                uint32_t a3 = nv3_load_reg_even(&sm.inp.w[st][wr1][ks * 6 + 3], tid4);
                uint32_t swa = (tid4 == 0) ? *reinterpret_cast<const uint32_t*>(&sm.inp.sw[st][wr0][so])
                             : ((tid4 == 1) ? *reinterpret_cast<const uint32_t*>(&sm.inp.sw[st][wr1][so]) : 0u);
                int bc = ks * 2 + ((lane >> 3) & 1);
                uint32_t ba = static_cast<uint32_t>(__cvta_generic_to_shared(&sm.inp.x[st][br][(bc ^ (br & 7)) * 4]));
                uint32_t b00, b10, b01, b11;
                asm volatile("ldmatrix.sync.aligned.x4.m8n8.shared.b16 {%0, %1, %2, %3}, [%4];\n" : "=r"(b00), "=r"(b10), "=r"(b01), "=r"(b11) : "r"(ba));
                uint32_t sxb0 = (tid4 == 0) ? *reinterpret_cast<const uint32_t*>(&sm.inp.sx[st][gid][so]) : 0u;
                asm volatile("mma.sync.aligned.m16n8k64.row.col.kind::mxf4nvf4.block_scale.scale_vec::4X.f32.e2m1.e2m1.f32.ue4m3 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13}, %14, {0, 0}, %15, {0, 0};\n"
                    : "=f"(acc0[0]), "=f"(acc1[0]), "=f"(acc2[0]), "=f"(acc3[0]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b00), "r"(b10), "f"(acc0[0]), "f"(acc1[0]), "f"(acc2[0]), "f"(acc3[0]), "r"(swa), "r"(sxb0));
                if (cnt > 8) {
                    uint32_t sxb1 = (tid4 == 0) ? *reinterpret_cast<const uint32_t*>(&sm.inp.sx[st][gid + 8][so]) : 0u;
                    asm volatile("mma.sync.aligned.m16n8k64.row.col.kind::mxf4nvf4.block_scale.scale_vec::4X.f32.e2m1.e2m1.f32.ue4m3 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13}, %14, {0, 0}, %15, {0, 0};\n"
                        : "=f"(acc0[1]), "=f"(acc1[1]), "=f"(acc2[1]), "=f"(acc3[1]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b01), "r"(b11), "f"(acc0[1]), "f"(acc1[1]), "f"(acc2[1]), "f"(acc3[1]), "r"(swa), "r"(sxb1));
                }
            }
            __syncthreads();
        }
#pragma unroll
        for (int ti = 0; ti < 2; ++ti) {
            int t0 = ti * 8 + tid4 * 2;
            int t1 = t0 + 1;
            if (t0 < cnt) { sm.red[wk][t0][wr0] = acc0[ti] * d2; sm.red[wk][t0][wr1] = acc2[ti] * d2; }
            if (t1 < cnt) { sm.red[wk][t1][wr0] = acc1[ti] * d2; sm.red[wk][t1][wr1] = acc3[ti] * d2; }
        }
        __syncthreads();
        for (int m = wid; m < cnt; m += 8) {
            int pr = sm_pairs[m];
            float wt = d_wtop[pr];
            int c = lane * 2;
            float v0 = wt * (sm.red[0][m][c] + sm.red[1][m][c]);
            float v1 = wt * (sm.red[0][m][c + 1] + sm.red[1][m][c + 1]);
            if (slots_f16 != nullptr) {
                *reinterpret_cast<__half2*>(slots_f16 + (size_t)pr * n_embd + row_base + c) = __float22half2_rn(make_float2(v0, v1));
            } else {
                float* dst = out_f32 + (size_t)(pr / topk) * n_embd + row_base + c;
                atomicAdd(&dst[0], v0);
                atomicAdd(&dst[1], v1);
            }
        }
        if (cur + 16 < p1) __syncthreads();
    }
#endif
}

static int nv_sm_major() {
    static int c = -1;
    if (c < 0) { int d = 0, m = 0; c = (cudaGetDevice(&d) == cudaSuccess && cudaDeviceGetAttribute(&m, cudaDevAttrComputeCapabilityMajor, d) == cudaSuccess) ? m : 0; }
    return c;
}
static bool nv_has_sm80() { return nv_sm_major() >= 8; }
static bool nv_has_sm120() { return nv_sm_major() >= 12; }
static int nv_wmma_thr() { static int c = -1; if (c < 0) { const char* e = getenv("RAD_NVFP4_WMMA_THR"); int v = (e && e[0]) ? atoi(e) : (nv_has_sm120() ? 16 : 512); c = (v > 0) ? v : 16; } return c; }
static bool nv_use_atomic_prefill() { static int c = -1; if (c < 0) { const char* e = getenv("RAD_NVFP4_ATOMIC"); c = (e && e[0] == '1') ? 1 : 0; } return c != 0; }
static bool nv_use_bn128() { static int c = -1; if (c < 0) { const char* e = getenv("RAD_NVFP4_BN128"); c = (e && e[0] == '0') ? 0 : 1; } return c != 0; }
static bool nv_use_b16() { static int c = -1; if (c < 0) { const char* e = getenv("RAD_NVFP4_B16"); c = (e && e[0] == '0') ? 0 : 1; } return c != 0; }
static bool nv_use_b16_k256() { static int c = -1; if (c < 0) { const char* e = getenv("RAD_NVFP4_B16_K256"); c = (e && e[0] == '0') ? 0 : 1; } return c != 0; }
static bool nv_is_integrated() {
    static int c = -1;
    if (c < 0) { int d = 0, v = 0; c = (cudaGetDevice(&d) == cudaSuccess && cudaDeviceGetAttribute(&v, cudaDevAttrIntegrated, d) == cudaSuccess) ? v : 0; }
    return c != 0;
}
static int nv_use_nvfp3_moe() {
    static int c = -1;
    if (c < 0) {
        const char* e = getenv("RAD_NVFP3_MOE");
        if (e && e[0]) {
            if (e[0] == '0') c = 0;
            else if (e[0] == 'a' || e[0] == 'A' || e[0] == '2') c = 2;
            else c = 1;
        } else {
            c = 0;
        }
    }
    return c;
}
struct Nv3Entry { uint8_t* ptr; int n_exp; int n_rows; int k_dim; };
static std::unordered_map<const uint8_t*, Nv3Entry> g_nvf3_cache;
static const void* g_nvf3_allow[512] = {};
static int g_nvf3_allow_n = 0;
static bool g_nvf3_oom = false;
static bool nv3_ptr_has(const void* p) {
    if (!p) return false;
    for (int i = 0; i < g_nvf3_allow_n; ++i) if (g_nvf3_allow[i] == p) return true;
    return false;
}
static const uint8_t* nv3_get_shadow(cudaStream_t s, const uint8_t* w, int n_exp, int n_rows, int k_dim, bool capturing) {
    int mode = nv_use_nvfp3_moe();
    if (mode == 0 || !w || n_exp <= 0 || n_rows <= 0 || (k_dim & 255) != 0) return nullptr;
    if (mode == 1 && g_nvf3_allow_n > 0 && !nv3_ptr_has(w)) return nullptr;
    auto it = g_nvf3_cache.find(w);
    if (it != g_nvf3_cache.end() && it->second.n_exp == n_exp && it->second.n_rows == n_rows && it->second.k_dim == k_dim) {
        return it->second.ptr;
    }
    if (capturing || g_nvf3_oom) return nullptr;
    size_t n_rows_tot = (size_t)n_exp * (size_t)n_rows;
    size_t bytes = n_rows_tot * nv3_soa_row_bytes(k_dim);
    size_t fb = 0, tb = 0;
    if (!nv_is_integrated() && cudaMemGetInfo(&fb, &tb) == cudaSuccess && fb < bytes + (8ULL << 30)) {
        g_nvf3_oom = true;
        return nullptr;
    }
    uint8_t* dst = nullptr;
    if (cudaMalloc(&dst, bytes) != cudaSuccess || !dst) {
        g_nvf3_oom = true;
        return nullptr;
    }
    int nblk32 = k_dim >> 5;
    int tpb = (nblk32 < 256) ? ((nblk32 + 31) & ~31) : 256;
    if (tpb < 32) tpb = 32;
    cu_nvfp4_to_nvfp3_k<<<dim3((unsigned)n_rows_tot), dim3(tpb), 0, s>>>(w, dst, (int)n_rows_tot, k_dim);
    if (it != g_nvf3_cache.end() && it->second.ptr) cudaFree(it->second.ptr);
    g_nvf3_cache[w] = Nv3Entry{dst, n_exp, n_rows, k_dim};
    return dst;
}
static bool nv_use_flat_tiles() { static int c = -1; if (c < 0) { const char* e = getenv("RAD_NVFP4_FLAT_TILES"); c = (e && e[0] == '0') ? 0 : 1; } return c != 0; }
static uint8_t* g_nvf4_xq = nullptr; static size_t g_nvf4_xq_cap = 0;
static uint8_t* g_nvf4_xs = nullptr; static size_t g_nvf4_xs_cap = 0;
static uint8_t* g_nvf4_aq = nullptr; static size_t g_nvf4_aq_cap = 0;
static uint8_t* g_nvf4_as = nullptr; static size_t g_nvf4_as_cap = 0;
static int* g_nvf4_tile_ai = nullptr; static int* g_nvf4_tile_cur = nullptr; static int* g_nvf4_tot_tiles = nullptr;
static size_t g_nvf4_tile_cap = 0;
static bool g_nvf4_tiles_ready = false;
static int g_nvf4_tiles_max = 0;
static bool g_nvf4_act_ready = false;

__global__ void cu_moe_build_bn128_tiles_k(
    const int* __restrict__ d_exp_offsets, const int* __restrict__ d_n_act,
    int* __restrict__ d_tile_ai, int* __restrict__ d_tile_cur, int* __restrict__ d_tot_tiles, int max_tiles)
{
    int n_act = d_n_act[0];
    int tot = 0;
    for (int ai = 0; ai < n_act; ++ai) {
        int p0 = d_exp_offsets[ai];
        int p1 = d_exp_offsets[ai + 1];
        for (int cur = p0; cur < p1; cur += 128) {
            if (tot < max_tiles) {
                d_tile_ai[tot] = ai;
                d_tile_cur[tot] = cur;
            }
            ++tot;
        }
    }
    d_tot_tiles[0] = (tot < max_tiles) ? tot : max_tiles;
}

static bool nv_ensure_tiles(size_t need_tiles) {
    if (need_tiles <= g_nvf4_tile_cap && g_nvf4_tile_ai && g_nvf4_tile_cur && g_nvf4_tot_tiles) return true;
    size_t cap = (need_tiles > 2048u) ? need_tiles : 2048u;
    if (g_nvf4_tile_ai) cudaFree(g_nvf4_tile_ai);
    if (g_nvf4_tile_cur) cudaFree(g_nvf4_tile_cur);
    if (!g_nvf4_tot_tiles) (void)cudaMalloc(&g_nvf4_tot_tiles, sizeof(int));
    g_nvf4_tile_ai = nullptr; g_nvf4_tile_cur = nullptr; g_nvf4_tile_cap = 0;
    if (!g_nvf4_tot_tiles || cudaMalloc(&g_nvf4_tile_ai, cap * sizeof(int)) != cudaSuccess || cudaMalloc(&g_nvf4_tile_cur, cap * sizeof(int)) != cudaSuccess) {
        if (g_nvf4_tile_ai) cudaFree(g_nvf4_tile_ai);
        if (g_nvf4_tile_cur) cudaFree(g_nvf4_tile_cur);
        g_nvf4_tile_ai = nullptr; g_nvf4_tile_cur = nullptr;
        return false;
    }
    g_nvf4_tile_cap = cap;
    return true;
}

static uint8_t* nv_grow_u8(uint8_t*& ptr, size_t& cap, size_t need) {
    if (need <= cap) return ptr;
    if (ptr) (void)cudaFree(ptr);
    if (cudaMalloc(&ptr, need) == cudaSuccess) { cap = need; return ptr; }
    ptr = nullptr; cap = 0; return nullptr;
}

__global__ void cu_moe_ep_mask_k(int* __restrict__ d_itop, float* __restrict__ d_wtop, int total_pairs, int exp_start, int exp_count) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= total_pairs) return;
    int e = d_itop[i];
    if (e >= exp_start && e < exp_start + exp_count) {
        d_itop[i] = e - exp_start;
    } else {
        d_itop[i] = -1;
        d_wtop[i] = 0.0f;
    }
}

extern "C" {

__half* rad_cuda_moe_get_slots_f16(void* s_v, int total_pairs, int n_embd, int topk);
void rad_cuda_moe_slot_reduce_f16(void* s_v, const __half* slots_f16, float* out_f32, int n_embd, int topk, int b_cnt);
int rad_cu_get_mx_x8_for_f32(const float* x_f32, int k, int b, const uint8_t** out_x8, const uint8_t** out_sx8, int* out_k_sf_pad);

int rad_llm_moe_ep_mask(void* s_v, int* d_itop, float* d_wtop, int total_pairs, int exp_start, int exp_count) {
    cu_moe_ep_mask_k<<<dim3((total_pairs + 255) / 256), dim3(256), 0, (cudaStream_t)s_v>>>(d_itop, d_wtop, total_pairs, exp_start, exp_count);
    return 0;
}

int rad_llm_moe_nvfp4_supported() {
    return 1;
}

void rad_llm_nvfp3_allow_w(const void* w) {
    if (w && g_nvf3_allow_n < 512 && !nv3_ptr_has(w)) {
        g_nvf3_allow[g_nvf3_allow_n++] = w;
    }
}

int rad_llm_moe_gu_act_nvfp4(
    void* s_v, const uint8_t* w_gate_exps, const uint8_t* w_up_exps,
    const float* s2_gate, const float* s2_up, const float* x_f32,
    const int* d_itop, void* act_f16, int n_ff, int k_dim, int topk, int b, int act_kind)
{
    g_nvf4_act_ready = false;
    cu_moe_gu_act_nvfp4_b1_k<<<dim3((n_ff + 7) / 8, b * topk), dim3(256), 0, (cudaStream_t)s_v>>>(
        w_gate_exps, w_up_exps, s2_gate, s2_up, x_f32, d_itop,
        reinterpret_cast<__half*>(act_f16), n_ff, k_dim, topk, b, act_kind);
    return 0;
}

int rad_llm_moe_dn_nvfp4(
    void* s_v, const uint8_t* w_down_exps, const float* s2_down,
    const void* act_f16, const int* d_itop, const float* d_wtop,
    float* out_f32, int n_embd, int n_ff, int topk, int b)
{
    g_nvf4_act_ready = false;
    cu_moe_dn_nvfp4_b1_k<<<dim3((n_embd + 15) / 16, b), dim3(256), 0, (cudaStream_t)s_v>>>(
        w_down_exps, s2_down, reinterpret_cast<const __half*>(act_f16), d_itop, d_wtop,
        out_f32, n_embd, n_ff, topk, b);
    return 0;
}

int rad_llm_moe_gu_act_grouped_nvfp4(
    void* s_v, const uint8_t* w_gate_exps, const uint8_t* w_up_exps,
    const float* s2_gate, const float* s2_up, const float* x_f32,
    const int* d_act_exps, const int* d_exp_offsets, const int* d_exp_pairs, const int* d_n_act,
    void* act_f16, int n_ff, int k_dim, int topk, int n_exp, int total_pairs, int act_kind)
{
    cudaStream_t s = (cudaStream_t)s_v;
    g_nvf4_act_ready = false;
    g_nvf4_tiles_ready = false;
    int gy = (n_exp < total_pairs) ? n_exp : total_pairs;
    int wmma_thr = nv_wmma_thr();
    if (nv_has_sm80() && total_pairs >= wmma_thr && (n_ff & 63) == 0 && (k_dim & 127) == 0) {
        const uint8_t* xq = nullptr;
        const uint8_t* xs = nullptr;
        uint8_t* aq = nullptr;
        uint8_t* as = nullptr;
        cudaStreamCaptureStatus cstat = cudaStreamCaptureStatusNone;
        bool capturing = (cudaStreamIsCapturing(s, &cstat) == cudaSuccess && cstat != cudaStreamCaptureStatusNone);
        if (nv_has_sm120() && topk > 0) {
            int b_tok = total_pairs / topk;
            size_t need_xq = (size_t)b_tok * (size_t)(k_dim >> 1);
            size_t need_xs = (size_t)b_tok * (size_t)(k_dim >> 4);
            size_t need_aq = (size_t)total_pairs * (size_t)(n_ff >> 1);
            size_t need_as = (size_t)total_pairs * (size_t)(n_ff >> 4);
            if (!capturing) {
                size_t min_xq = (size_t)4096 * (size_t)(k_dim >> 1);
                size_t min_xs = (size_t)4096 * (size_t)(k_dim >> 4);
                size_t min_aq = (size_t)32768 * (size_t)(n_ff >> 1);
                size_t min_as = (size_t)32768 * (size_t)(n_ff >> 4);
                (void)nv_grow_u8(g_nvf4_xq, g_nvf4_xq_cap, need_xq > min_xq ? need_xq : min_xq);
                (void)nv_grow_u8(g_nvf4_xs, g_nvf4_xs_cap, need_xs > min_xs ? need_xs : min_xs);
                (void)nv_grow_u8(g_nvf4_aq, g_nvf4_aq_cap, need_aq > min_aq ? need_aq : min_aq);
                (void)nv_grow_u8(g_nvf4_as, g_nvf4_as_cap, need_as > min_as ? need_as : min_as);
            }
            if (g_nvf4_xq && g_nvf4_xs && g_nvf4_aq && g_nvf4_as &&
                need_xq <= g_nvf4_xq_cap && need_xs <= g_nvf4_xs_cap &&
                need_aq <= g_nvf4_aq_cap && need_as <= g_nvf4_as_cap) {
                const uint8_t* mx_x8 = nullptr;
                const uint8_t* mx_sx8 = nullptr;
                int mx_ksf_pad = 0;
                if (b_tok >= 128 && rad_cu_get_mx_x8_for_f32(x_f32, k_dim, b_tok, &mx_x8, &mx_sx8, &mx_ksf_pad) != 0) {
                    cu_quant_mxfp8_to_nvfp4_moe_k<<<dim3(b_tok), dim3(256), 0, s>>>(mx_x8, mx_sx8, g_nvf4_xq, g_nvf4_xs, k_dim, b_tok, mx_ksf_pad);
                } else {
                    cu_quant_x_to_nvfp4_k<<<dim3(b_tok), dim3(256), 0, s>>>(x_f32, g_nvf4_xq, g_nvf4_xs, k_dim, b_tok);
                }
                xq = g_nvf4_xq; xs = g_nvf4_xs; aq = g_nvf4_aq; as = g_nvf4_as;
                g_nvf4_act_ready = true;
            }
        }
        int b16_lim = (n_exp * 4 > 128) ? (n_exp * 4) : 128;
        if (nv_use_bn128() && total_pairs >= 4096 && nv_has_sm120()) {
            int max_t = (total_pairs + 127) / 128 + gy;
            if (nv_use_flat_tiles() && !capturing && nv_ensure_tiles((size_t)max_t)) {
                cu_moe_build_bn128_tiles_k<<<1, 1, 0, s>>>(d_exp_offsets, d_n_act, g_nvf4_tile_ai, g_nvf4_tile_cur, g_nvf4_tot_tiles, max_t);
                g_nvf4_tiles_ready = true;
                g_nvf4_tiles_max = max_t;
                cu_moe_gu_act_wmma_nvfp4_k<8><<<dim3((n_ff + 63) / 64, max_t), dim3(256), 0, s>>>(
                    w_gate_exps, w_up_exps, s2_gate, s2_up, x_f32, xq, xs,
                    d_act_exps, d_exp_offsets, d_exp_pairs, d_n_act,
                    reinterpret_cast<__half*>(act_f16), aq, as,
                    g_nvf4_tile_ai, g_nvf4_tile_cur, g_nvf4_tot_tiles, n_ff, k_dim, topk, act_kind);
            } else {
                cu_moe_gu_act_wmma_nvfp4_k<8><<<dim3((n_ff + 63) / 64, gy), dim3(256), 0, s>>>(
                    w_gate_exps, w_up_exps, s2_gate, s2_up, x_f32, xq, xs,
                    d_act_exps, d_exp_offsets, d_exp_pairs, d_n_act,
                    reinterpret_cast<__half*>(act_f16), aq, as,
                    nullptr, nullptr, nullptr, n_ff, k_dim, topk, act_kind);
            }
        } else if (nv_use_b16() && nv_has_sm120() && total_pairs <= b16_lim) {
            if (nv_use_b16_k256() && xq != nullptr && (n_ff & 31) == 0 && (k_dim & 255) == 0) {
                int b_tok_cur = (topk > 0) ? (total_pairs / topk) : total_pairs;
                const uint8_t* wg3 = (b_tok_cur < 128) ? nv3_get_shadow(s, w_gate_exps, n_exp, n_ff, k_dim, capturing) : nullptr;
                const uint8_t* wu3 = (wg3 != nullptr) ? nv3_get_shadow(s, w_up_exps, n_exp, n_ff, k_dim, capturing) : nullptr;
                if (wg3 != nullptr && wu3 != nullptr) {
                    cu_moe_gu_act_wmma_nvfp3_b16_k256_k<<<dim3((n_ff + 31) / 32, gy), dim3(256), 0, s>>>(
                        wg3, wu3, s2_gate, s2_up, xq, xs,
                        d_act_exps, d_exp_offsets, d_exp_pairs, d_n_act,
                        reinterpret_cast<__half*>(act_f16), aq, as, n_ff, k_dim, topk, act_kind);
                } else {
                    cu_moe_gu_act_wmma_nvfp4_b16_k256_k<<<dim3((n_ff + 31) / 32, gy), dim3(256), 0, s>>>(
                        w_gate_exps, w_up_exps, s2_gate, s2_up, xq, xs,
                        d_act_exps, d_exp_offsets, d_exp_pairs, d_n_act,
                        reinterpret_cast<__half*>(act_f16), aq, as, n_ff, k_dim, topk, act_kind);
                }
            } else {
                cu_moe_gu_act_wmma_nvfp4_b16_k<<<dim3((n_ff + 63) / 64, gy), dim3(128), 0, s>>>(
                    w_gate_exps, w_up_exps, s2_gate, s2_up, x_f32, xq, xs,
                    d_act_exps, d_exp_offsets, d_exp_pairs, d_n_act,
                    reinterpret_cast<__half*>(act_f16), aq, as, n_ff, k_dim, topk, act_kind);
            }
        } else {
            cu_moe_gu_act_wmma_nvfp4_k<4><<<dim3((n_ff + 63) / 64, gy), dim3(256), 0, s>>>(
                w_gate_exps, w_up_exps, s2_gate, s2_up, x_f32, xq, xs,
                d_act_exps, d_exp_offsets, d_exp_pairs, d_n_act,
                reinterpret_cast<__half*>(act_f16), aq, as,
                nullptr, nullptr, nullptr, n_ff, k_dim, topk, act_kind);
        }
        return 0;
    }
    cu_moe_gu_act_nvfp4_grouped_k<<<dim3((n_ff + 7) / 8, gy), dim3(256), 0, s>>>(
        w_gate_exps, w_up_exps, s2_gate, s2_up, x_f32,
        d_act_exps, d_exp_offsets, d_exp_pairs, d_n_act,
        reinterpret_cast<__half*>(act_f16), n_ff, k_dim, topk, act_kind);
    return 0;
}

extern "C" void rad_cu_moe_slots_clear(); extern "C" int rad_cu_moe_slots_can_defer(const void* dst); extern "C" int rad_cu_moe_slots_defer(const void* dst, const void* slots_f16, int topk);
static bool nv_use_slots_fp8() { static int c = -1; if (c < 0) { const char* e = getenv("RAD_MOE_SLOTS_FP8"); c = (e && e[0] == '0') ? 0 : 1; } return c != 0; }

int rad_llm_moe_dn_grouped_nvfp4(
    void* s_v, const uint8_t* w_down_exps, const float* s2_down,
    const void* act_f16, const float* d_wtop,
    const int* d_act_exps, const int* d_exp_offsets, const int* d_exp_pairs, const int* d_n_act,
    float* out_f32, int n_embd, int n_ff, int topk, int n_exp, int total_pairs)
{
    rad_cu_moe_slots_clear();
    cudaStream_t s = (cudaStream_t)s_v;
    bool is_ep = (n_exp < 0);
    if (is_ep) n_exp = -n_exp;
    int gy = (n_exp < total_pairs) ? n_exp : total_pairs;
    bool use_atomic = (is_ep && total_pairs < 1024) || (!is_ep && nv_use_atomic_prefill() && total_pairs >= 1024);
    __half* slots_ptr = use_atomic ? nullptr : rad_cuda_moe_get_slots_f16(s_v, total_pairs, n_embd, topk);
    if (slots_ptr == nullptr) {
        int b_tok = (topk > 0) ? (total_pairs / topk) : total_pairs;
        cudaMemsetAsync(out_f32, 0, (size_t)b_tok * (size_t)n_embd * sizeof(float), s);
    } else if (is_ep) {
        cudaMemsetAsync(slots_ptr, 0, (size_t)total_pairs * (size_t)n_embd * sizeof(__half), s);
    }
    bool use_aq = g_nvf4_act_ready;
    bool use_flat = g_nvf4_tiles_ready;
    g_nvf4_act_ready = false;
    g_nvf4_tiles_ready = false;
    int wmma_thr = nv_wmma_thr();
    bool use_fp8_slots = false;
    if (nv_has_sm80() && total_pairs >= wmma_thr && (n_embd & 63) == 0 && (n_ff & 127) == 0) {
        int b16_lim = (n_exp * 4 > 128) ? (n_exp * 4) : 128;
        if (nv_use_bn128() && total_pairs >= 4096 && nv_has_sm120()) {
            if (use_aq && (n_embd & 127) == 0) {
                use_fp8_slots = (!is_ep && slots_ptr != nullptr && n_embd == 2048 && topk == 8 && rad_cu_moe_slots_can_defer(out_f32) != 0 && nv_use_slots_fp8());
                if (use_flat && g_nvf4_tile_ai && g_nvf4_tile_cur && g_nvf4_tot_tiles && g_nvf4_tiles_max > 0) {
                    cu_moe_dn_wmma_nvfp4_n128_k<<<dim3((n_embd + 127) / 128, g_nvf4_tiles_max), dim3(256), 0, s>>>(
                        w_down_exps, s2_down, g_nvf4_aq, g_nvf4_as, d_wtop,
                        d_act_exps, d_exp_offsets, d_exp_pairs, d_n_act,
                        slots_ptr, out_f32, g_nvf4_tile_ai, g_nvf4_tile_cur, g_nvf4_tot_tiles,
                        n_embd, n_ff, topk, use_fp8_slots ? 1 : 0);
                } else {
                    cu_moe_dn_wmma_nvfp4_n128_k<<<dim3((n_embd + 127) / 128, gy), dim3(256), 0, s>>>(
                        w_down_exps, s2_down, g_nvf4_aq, g_nvf4_as, d_wtop,
                        d_act_exps, d_exp_offsets, d_exp_pairs, d_n_act,
                        slots_ptr, out_f32, nullptr, nullptr, nullptr,
                        n_embd, n_ff, topk, use_fp8_slots ? 1 : 0);
                }
            } else {
                cu_moe_dn_wmma_nvfp4_k<8><<<dim3((n_embd + 63) / 64, gy), dim3(256), 0, s>>>(
                    w_down_exps, s2_down, reinterpret_cast<const __half*>(act_f16),
                    use_aq ? g_nvf4_aq : nullptr, use_aq ? g_nvf4_as : nullptr, d_wtop,
                    d_act_exps, d_exp_offsets, d_exp_pairs, d_n_act,
                    slots_ptr, out_f32, n_embd, n_ff, topk);
            }
        } else if (nv_use_b16() && nv_has_sm120() && use_aq && total_pairs <= b16_lim && (n_embd & 127) == 0) {
            if (nv_use_b16_k256() && (n_embd & 63) == 0 && (n_ff & 255) == 0) {
                cudaStreamCaptureStatus cstat_d = cudaStreamCaptureStatusNone;
                bool cap_d = (cudaStreamIsCapturing(s, &cstat_d) == cudaSuccess && cstat_d != cudaStreamCaptureStatusNone);
                int b_tok_d = (topk > 0) ? (total_pairs / topk) : total_pairs;
                const uint8_t* wd3 = (b_tok_d < 128) ? nv3_get_shadow(s, w_down_exps, n_exp, n_embd, n_ff, cap_d) : nullptr;
                if (wd3 != nullptr) {
                    cu_moe_dn_wmma_nvfp3_b16_k256_k<<<dim3((n_embd + 63) / 64, gy), dim3(256), 0, s>>>(
                        wd3, s2_down, g_nvf4_aq, g_nvf4_as, d_wtop,
                        d_act_exps, d_exp_offsets, d_exp_pairs, d_n_act,
                        slots_ptr, out_f32, n_embd, n_ff, topk);
                } else {
                    cu_moe_dn_wmma_nvfp4_b16_k256_k<<<dim3((n_embd + 63) / 64, gy), dim3(256), 0, s>>>(
                        w_down_exps, s2_down, g_nvf4_aq, g_nvf4_as, d_wtop,
                        d_act_exps, d_exp_offsets, d_exp_pairs, d_n_act,
                        slots_ptr, out_f32, n_embd, n_ff, topk);
                }
            } else {
                cu_moe_dn_wmma_nvfp4_b16_k<<<dim3((n_embd + 127) / 128, gy), dim3(256), 0, s>>>(
                    w_down_exps, s2_down, g_nvf4_aq, g_nvf4_as, d_wtop,
                    d_act_exps, d_exp_offsets, d_exp_pairs, d_n_act,
                    slots_ptr, out_f32, n_embd, n_ff, topk);
            }
        } else {
            cu_moe_dn_wmma_nvfp4_k<4><<<dim3((n_embd + 63) / 64, gy), dim3(256), 0, s>>>(
                w_down_exps, s2_down, reinterpret_cast<const __half*>(act_f16),
                use_aq ? g_nvf4_aq : nullptr, use_aq ? g_nvf4_as : nullptr, d_wtop,
                d_act_exps, d_exp_offsets, d_exp_pairs, d_n_act,
                slots_ptr, out_f32, n_embd, n_ff, topk);
        }
    } else {
        cu_moe_dn_nvfp4_grouped_k<<<dim3((n_embd + 15) / 16, gy), dim3(256), 0, s>>>(
            w_down_exps, s2_down, reinterpret_cast<const __half*>(act_f16), d_wtop,
            d_act_exps, d_exp_offsets, d_exp_pairs, d_n_act,
            slots_ptr, out_f32, n_embd, n_ff, topk);
    }
    if (slots_ptr != nullptr) {
        int b_tok = total_pairs / topk;
        if (!is_ep && b_tok >= 128 && n_embd == 2048 && topk == 8 && rad_cu_moe_slots_defer(out_f32, slots_ptr, use_fp8_slots ? -topk : topk) == 0) {
            return 0;
        }
        rad_cuda_moe_slot_reduce_f16(s_v, slots_ptr, out_f32, n_embd, topk, b_tok);
    }
    return 0;
}

}

struct __align__(8) q8_1_blk_dn {
    float d;
    float s;
    int8_t q[32];
};

struct DenseNv4Entry {
    uint8_t* w;
    float* s2;
    int n;
    int k;
};

static std::unordered_map<const uint8_t*, DenseNv4Entry> g_dn_nv4_cache;
static bool g_dn_nv4_oom = false;
static uint8_t* g_dn_xq = nullptr; static size_t g_dn_xq_cap = 0;
static uint8_t* g_dn_xs = nullptr; static size_t g_dn_xs_cap = 0;
static float* g_dn_xs2 = nullptr; static size_t g_dn_xs2_cap = 0;

static bool nv_use_dense_nvfp4() {
    static int c = -1;
    if (c < 0) {
        const char* e = getenv("RAD_DENSE_NVFP4_DECODE");
        if (e && e[0]) c = (e[0] == '0') ? 0 : 1;
        else c = nv_has_sm120() ? 1 : 0;
    }
    return c != 0;
}

__global__ void cu_q8_0_to_dense_nvfp4_k(
    const uint8_t* __restrict__ src, uint8_t* __restrict__ dst, float* __restrict__ s2_out, int n, int k)
{
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200 && defined(__CUDA_ARCH_SPECIFIC__)
    int row = blockIdx.x;
    if (row >= n) return;
    int tid = threadIdx.x, lane = tid & 31, wid = tid >> 5;
    int nblk32 = k >> 5;
    size_t srb = (size_t)nblk32 * 34u;
    const uint8_t* sr = src + (size_t)row * srb;
    float am = 0.0f;
    for (int bi = tid; bi < nblk32; bi += 128) {
        const uint8_t* bp = sr + (size_t)bi * 34u;
        uint16_t dh = (uint16_t)bp[0] | ((uint16_t)bp[1] << 8);
        float ad = fabsf(__half2float(*reinterpret_cast<const __half*>(&dh)));
        const int8_t* qs = reinterpret_cast<const int8_t*>(bp + 2);
        int im = 0;
#pragma unroll
        for (int j = 0; j < 32; ++j) { int a = (int)qs[j]; if (a < 0) a = -a; if (a > im) im = a; }
        am = fmaxf(am, ad * (float)im);
    }
    for (int o = 16; o > 0; o >>= 1) am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, o));
    __shared__ float sm[4];
    if (lane == 0) sm[wid] = am;
    __syncthreads();
    if (wid == 0) {
        float m = (lane < 4) ? sm[lane] : 0.0f;
        m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, 2));
        m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, 1));
        if (lane == 0) sm[0] = m;
    }
    __syncthreads();
    float row_am = sm[0];
    float s2v = (row_am > 1e-30f) ? (row_am / (6.0f * 256.0f)) : 1.0f;
    float inv_s2 = 1.0f / s2v;
    if (tid == 0) s2_out[row] = s2v;
    size_t drb = nv_soa_row_bytes(k);
    uint8_t* dr = dst + (size_t)row * drb;
    uint8_t* ds = dr + (size_t)(k >> 1);
    for (int bi = tid; bi < nblk32; bi += 128) {
        const uint8_t* bp = sr + (size_t)bi * 34u;
        uint16_t dh = (uint16_t)bp[0] | ((uint16_t)bp[1] << 8);
        float d = __half2float(*reinterpret_cast<const __half*>(&dh));
        float ad = fabsf(d);
        const int8_t* qs = reinterpret_cast<const int8_t*>(bp + 2);
#pragma unroll
        for (int h = 0; h < 2; ++h) {
            int im = 0;
#pragma unroll
            for (int j = 0; j < 16; ++j) { int a = (int)qs[h * 16 + j]; if (a < 0) a = -a; if (a > im) im = a; }
            uint8_t sb = nv_cvt_ue4m3(fminf((ad * (float)im * inv_s2) * (1.0f / 6.0f), 448.0f));
            float sf = nv_e4m3x2_f2((uint16_t)sb).x;
            float sc = (sf > 0.0f) ? (d * inv_s2 / sf) : 0.0f;
            uint8_t* o = dr + (size_t)bi * 16u + (size_t)h * 8u;
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                o[j] = (uint8_t)(nv_cvt_e2m1x2((float)qs[h * 16 + j * 2] * sc, (float)qs[h * 16 + j * 2 + 1] * sc) & 0xffu);
            }
            ds[bi * 2 + h] = sb;
        }
    }
#endif
}

__global__ void cu_quant_q8_1_to_nvfp4_dn_k(
    const q8_1_blk_dn* __restrict__ xq, uint8_t* __restrict__ x_q, uint8_t* __restrict__ x_s,
    float* __restrict__ x_s2, int k, int b)
{
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200 && defined(__CUDA_ARCH_SPECIFIC__)
    int tok = blockIdx.x;
    if (tok >= b) return;
    int tid = threadIdx.x, lane = tid & 31, wid = tid >> 5;
    int nblk32 = k >> 5;
    const q8_1_blk_dn* xr = xq + (size_t)tok * (size_t)nblk32;
    float am = 0.0f;
    for (int bi = tid; bi < nblk32; bi += 128) {
        const q8_1_blk_dn& blk = xr[bi];
        float ad = fabsf(blk.d);
        int im = 0;
#pragma unroll
        for (int j = 0; j < 32; ++j) { int a = (int)blk.q[j]; if (a < 0) a = -a; if (a > im) im = a; }
        am = fmaxf(am, ad * (float)im);
    }
    for (int o = 16; o > 0; o >>= 1) am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, o));
    __shared__ float sm[4];
    if (lane == 0) sm[wid] = am;
    __syncthreads();
    if (wid == 0) {
        float m = (lane < 4) ? sm[lane] : 0.0f;
        m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, 2));
        m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, 1));
        if (lane == 0) sm[0] = m;
    }
    __syncthreads();
    float tok_am = sm[0];
    float s2v = (tok_am > 1e-30f) ? (tok_am / (6.0f * 256.0f)) : 1.0f;
    float inv_s2 = 1.0f / s2v;
    if (tid == 0) x_s2[tok] = s2v;
    uint8_t* dr = x_q + (size_t)tok * (size_t)(k >> 1);
    uint8_t* ds = x_s + (size_t)tok * (size_t)(k >> 4);
    for (int bi = tid; bi < nblk32; bi += 128) {
        const q8_1_blk_dn& blk = xr[bi];
        float d = blk.d, ad = fabsf(d);
#pragma unroll
        for (int h = 0; h < 2; ++h) {
            int im = 0;
#pragma unroll
            for (int j = 0; j < 16; ++j) { int a = (int)blk.q[h * 16 + j]; if (a < 0) a = -a; if (a > im) im = a; }
            uint8_t sb = nv_cvt_ue4m3(fminf((ad * (float)im * inv_s2) * (1.0f / 6.0f), 448.0f));
            float sf = nv_e4m3x2_f2((uint16_t)sb).x;
            float sc = (sf > 0.0f) ? (d * inv_s2 / sf) : 0.0f;
            uint8_t* o = dr + (size_t)bi * 16u + (size_t)h * 8u;
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                o[j] = (uint8_t)(nv_cvt_e2m1x2((float)blk.q[h * 16 + j * 2] * sc, (float)blk.q[h * 16 + j * 2 + 1] * sc) & 0xffu);
            }
            ds[bi * 2 + h] = sb;
        }
    }
#endif
}

__global__ void cu_gemm_dense_nvfp4_b1_multi_k(
    const uint8_t* __restrict__ w0, const float* __restrict__ s2_0, float* __restrict__ y0, int n0,
    const uint8_t* __restrict__ w1, const float* __restrict__ s2_1, float* __restrict__ y1, int n1,
    const uint8_t* __restrict__ w2, const float* __restrict__ s2_2, float* __restrict__ y2, int n2,
    const q8_1_blk_dn* __restrict__ xq, int k)
{
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200 && defined(__CUDA_ARCH_SPECIFIC__)
    __shared__ float sm_x[4096];
    int tid = threadIdx.x, wid = tid >> 5, lane = tid & 31;
    for (int idx = tid; idx < k; idx += 256) {
        int bi = idx >> 5;
        sm_x[idx] = xq[bi].d * (float)xq[bi].q[idx & 31];
    }
    __syncthreads();
    int gr = blockIdx.x * 8 + wid;
    const uint8_t* wm; const float* s2m; float* ym; int r;
    if (gr < n0) { wm = w0; s2m = s2_0; ym = y0; r = gr; }
    else if (gr < n0 + n1) { wm = w1; s2m = s2_1; ym = y1; r = gr - n0; }
    else if (gr < n0 + n1 + n2) { wm = w2; s2m = s2_2; ym = y2; r = gr - n0 - n1; }
    else return;
    size_t rbytes = nv_soa_row_bytes(k);
    const uint8_t* wr = wm + (size_t)r * rbytes;
    const uint8_t* sr = wr + (size_t)(k >> 1);
    const uint4* w4 = reinterpret_cast<const uint4*>(wr);
    const uint16_t* s16 = reinterpret_cast<const uint16_t*>(sr);
    int nblk32 = k >> 5;
    float acc = 0.0f;
    for (int bi = lane; bi < nblk32; bi += 32) {
        uint4 qv = w4[bi];
        float2 sf2 = nv_e4m3x2_f2(s16[bi]);
        const float* xp = sm_x + (bi << 5);
        uint32_t ww[4] = {qv.x, qv.y, qv.z, qv.w};
        float p0 = 0.0f, p1 = 0.0f;
#pragma unroll
        for (int g = 0; g < 2; ++g) {
            uint32_t u = ww[g];
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                float2 f2 = nv_e2m1x2_f2(u >> (j * 8));
                p0 = fmaf(f2.x, xp[g * 8 + j * 2], fmaf(f2.y, xp[g * 8 + j * 2 + 1], p0));
            }
        }
#pragma unroll
        for (int g = 2; g < 4; ++g) {
            uint32_t u = ww[g];
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                float2 f2 = nv_e2m1x2_f2(u >> (j * 8));
                p1 = fmaf(f2.x, xp[g * 8 + j * 2], fmaf(f2.y, xp[g * 8 + j * 2 + 1], p1));
            }
        }
        acc = fmaf(p0, sf2.x, fmaf(p1, sf2.y, acc));
    }
    for (int o = 16; o > 0; o >>= 1) acc += __shfl_xor_sync(0xffffffffu, acc, o);
    if (lane == 0) ym[r] = acc * s2m[r];
#endif
}

template <int NT>
__global__ __launch_bounds__(256, 2) void cu_gemm_dense_nvfp4_wmma_multi_k(
    const uint8_t* __restrict__ w0, const float* __restrict__ s2_0, float* __restrict__ y0, int n0, int g0,
    const uint8_t* __restrict__ w1, const float* __restrict__ s2_1, float* __restrict__ y1, int n1, int g1,
    const uint8_t* __restrict__ w2, const float* __restrict__ s2_2, float* __restrict__ y2, int n2,
    const uint8_t* __restrict__ x_q, const uint8_t* __restrict__ x_s, const float* __restrict__ x_s2,
    int k, int b)
{
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200 && defined(__CUDA_ARCH_SPECIFIC__)
    constexpr int BN = NT * 8;
    int bx = blockIdx.x;
    const uint8_t* wm; const float* s2m; float* ym; int n_mat; int row_base;
    if (bx < g0) { wm = w0; s2m = s2_0; ym = y0; n_mat = n0; row_base = bx * 64; }
    else if (bx < g0 + g1) { wm = w1; s2m = s2_1; ym = y1; n_mat = n1; row_base = (bx - g0) * 64; }
    else { wm = w2; s2m = s2_2; ym = y2; n_mat = n2; row_base = (bx - g0 - g1) * 64; }
    if (row_base >= n_mat) return;
    int tid = threadIdx.x, wid = tid >> 5, lane = tid & 31, gid = lane >> 2, tid4 = lane & 3;
    int r_l = tid >> 3, c_l = tid & 7;
    int wm_id = wid & 3, wk = wid >> 2;
    int wr0 = wm_id * 16 + gid, wr1 = wr0 + 8;
    size_t rbytes = nv_soa_row_bytes(k);
    const uint8_t* wd_r0 = wm + (size_t)(row_base + r_l) * rbytes;
    const uint8_t* wd_r1 = wd_r0 + (size_t)32 * rbytes;
    const uint8_t* sd_r0 = wd_r0 + (size_t)(k >> 1);
    const uint8_t* sd_r1 = wd_r1 + (size_t)(k >> 1);

    __shared__ __align__(16) union {
        struct {
            uint32_t w[2][64][32];
            uint32_t x[2][BN][32];
            uint32_t sw[2][64][4];
            uint32_t sx[2][BN][4];
        } inp;
        float red[2][BN][65];
    } sm;

    size_t xq_stride = (size_t)(k >> 1);
    size_t xs_stride = (size_t)(k >> 4);
    int n_steps = k >> 8;
    int swz_c = c_l ^ (r_l & 7);
    float acc0[NT], acc1[NT], acc2[NT], acc3[NT];
#pragma unroll
    for (int ti = 0; ti < NT; ++ti) { acc0[ti] = 0.0f; acc1[ti] = 0.0f; acc2[ti] = 0.0f; acc3[ti] = 0.0f; }

    auto load_stage = [&](int st, int step) {
        int k0 = step << 8;
        size_t qoff = (size_t)(k0 >> 1) + (size_t)c_l * 16u;
        size_t soff = (size_t)(k0 >> 4);
        uint32_t dw0 = static_cast<uint32_t>(__cvta_generic_to_shared(&sm.inp.w[st][r_l][swz_c * 4]));
        uint32_t dw1 = static_cast<uint32_t>(__cvta_generic_to_shared(&sm.inp.w[st][r_l + 32][swz_c * 4]));
        asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" :: "r"(dw0), "l"(wd_r0 + qoff));
        asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" :: "r"(dw1), "l"(wd_r1 + qoff));
        if (c_l == 0) {
            uint32_t dsw0 = static_cast<uint32_t>(__cvta_generic_to_shared(&sm.inp.sw[st][r_l][0]));
            asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" :: "r"(dsw0), "l"(sd_r0 + soff));
        } else if (c_l == 1) {
            uint32_t dsw1 = static_cast<uint32_t>(__cvta_generic_to_shared(&sm.inp.sw[st][r_l + 32][0]));
            asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" :: "r"(dsw1), "l"(sd_r1 + soff));
        }
#pragma unroll
        for (int rb = r_l; rb < BN; rb += 32) {
            int swz_x = c_l ^ (rb & 7);
            int rb_s = (rb < b) ? rb : 0;
            int sz = (rb < b) ? 16 : 0;
            uint32_t dx = static_cast<uint32_t>(__cvta_generic_to_shared(&sm.inp.x[st][rb][swz_x * 4]));
            asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" :: "r"(dx), "l"(x_q + (size_t)rb_s * xq_stride + qoff), "r"(sz));
            if (c_l == 2) {
                uint32_t dsx = static_cast<uint32_t>(__cvta_generic_to_shared(&sm.inp.sx[st][rb][0]));
                asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" :: "r"(dsx), "l"(x_s + (size_t)rb_s * xs_stride + soff), "r"(sz));
            }
        }
        asm volatile("cp.async.commit_group;\n" ::);
    };

    if (n_steps > 0) load_stage(0, 0);
    int ar = wm_id * 16 + (lane & 15);
    for (int step = 0; step < n_steps; ++step) {
        int st = step & 1;
        if (step + 1 < n_steps) {
            load_stage(st ^ 1, step + 1);
            asm volatile("cp.async.wait_group 1;\n" ::);
        } else {
            asm volatile("cp.async.wait_group 0;\n" ::);
        }
        __syncthreads();
#pragma unroll
        for (int kh = 0; kh < 2; ++kh) {
            int ks = wk * 2 + kh;
            int ac = ks * 2 + (lane >> 4);
            uint32_t wa = static_cast<uint32_t>(__cvta_generic_to_shared(&sm.inp.w[st][ar][(ac ^ (ar & 7)) * 4]));
            uint32_t a0, a1, a2, a3;
            asm volatile("ldmatrix.sync.aligned.x4.m8n8.shared.b16 {%0, %1, %2, %3}, [%4];\n" : "=r"(a0), "=r"(a1), "=r"(a2), "=r"(a3) : "r"(wa));
            uint32_t swa = (tid4 == 0) ? sm.inp.sw[st][wr0][ks]
                         : ((tid4 == 1) ? sm.inp.sw[st][wr1][ks] : 0u);
            if constexpr (NT == 1) {
                int br = lane & 7;
                int bc = ks * 2 + ((lane >> 3) & 1);
                uint32_t ba = static_cast<uint32_t>(__cvta_generic_to_shared(&sm.inp.x[st][br][(bc ^ (br & 7)) * 4]));
                uint32_t b0, b1;
                asm volatile("ldmatrix.sync.aligned.x2.m8n8.shared.b16 {%0, %1}, [%2];\n" : "=r"(b0), "=r"(b1) : "r"(ba));
                uint32_t sxb = (tid4 == 0) ? sm.inp.sx[st][gid][ks] : 0u;
                asm volatile("mma.sync.aligned.m16n8k64.row.col.kind::mxf4nvf4.block_scale.scale_vec::4X.f32.e2m1.e2m1.f32.ue4m3 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13}, %14, {0, 0}, %15, {0, 0};\n"
                    : "=f"(acc0[0]), "=f"(acc1[0]), "=f"(acc2[0]), "=f"(acc3[0]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1), "f"(acc0[0]), "f"(acc1[0]), "f"(acc2[0]), "f"(acc3[0]), "r"(swa), "r"(sxb));
            } else {
#pragma unroll
                for (int ti = 0; ti < NT; ti += 2) {
                    if (ti * 8 >= b) break;
                    int br = (ti + (lane >> 4)) * 8 + (lane & 7);
                    int bc = ks * 2 + ((lane >> 3) & 1);
                    uint32_t ba = static_cast<uint32_t>(__cvta_generic_to_shared(&sm.inp.x[st][br][(bc ^ (br & 7)) * 4]));
                    uint32_t b00, b10, b01, b11;
                    asm volatile("ldmatrix.sync.aligned.x4.m8n8.shared.b16 {%0, %1, %2, %3}, [%4];\n" : "=r"(b00), "=r"(b10), "=r"(b01), "=r"(b11) : "r"(ba));
                    uint32_t sxb0 = (tid4 == 0) ? sm.inp.sx[st][ti * 8 + gid][ks] : 0u;
                    asm volatile("mma.sync.aligned.m16n8k64.row.col.kind::mxf4nvf4.block_scale.scale_vec::4X.f32.e2m1.e2m1.f32.ue4m3 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13}, %14, {0, 0}, %15, {0, 0};\n"
                        : "=f"(acc0[ti]), "=f"(acc1[ti]), "=f"(acc2[ti]), "=f"(acc3[ti]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b00), "r"(b10), "f"(acc0[ti]), "f"(acc1[ti]), "f"(acc2[ti]), "f"(acc3[ti]), "r"(swa), "r"(sxb0));
                    if ((ti + 1) * 8 < b) {
                        uint32_t sxb1 = (tid4 == 0) ? sm.inp.sx[st][(ti + 1) * 8 + gid][ks] : 0u;
                        asm volatile("mma.sync.aligned.m16n8k64.row.col.kind::mxf4nvf4.block_scale.scale_vec::4X.f32.e2m1.e2m1.f32.ue4m3 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13}, %14, {0, 0}, %15, {0, 0};\n"
                            : "=f"(acc0[ti + 1]), "=f"(acc1[ti + 1]), "=f"(acc2[ti + 1]), "=f"(acc3[ti + 1]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b01), "r"(b11), "f"(acc0[ti + 1]), "f"(acc1[ti + 1]), "f"(acc2[ti + 1]), "f"(acc3[ti + 1]), "r"(swa), "r"(sxb1));
                    }
                }
            }
        }
        __syncthreads();
    }
    float sw0 = s2m[row_base + wr0], sw1 = s2m[row_base + wr1];
#pragma unroll
    for (int ti = 0; ti < NT; ++ti) {
        int t0 = ti * 8 + tid4 * 2;
        int t1 = t0 + 1;
        if (t0 < b) {
            float sx0 = x_s2[t0];
            sm.red[wk][t0][wr0] = acc0[ti] * sw0 * sx0;
            sm.red[wk][t0][wr1] = acc2[ti] * sw1 * sx0;
        }
        if (t1 < b) {
            float sx1 = x_s2[t1];
            sm.red[wk][t1][wr0] = acc1[ti] * sw0 * sx1;
            sm.red[wk][t1][wr1] = acc3[ti] * sw1 * sx1;
        }
    }
    __syncthreads();
    for (int t = wid; t < b; t += 8) {
        int c = lane * 2;
        float* yp = ym + (size_t)t * (size_t)n_mat + (size_t)row_base + (size_t)c;
        yp[0] = sm.red[0][t][c] + sm.red[1][t][c];
        yp[1] = sm.red[0][t][c + 1] + sm.red[1][t][c + 1];
    }
#endif
}

static bool dn_get_nv4(cudaStream_t s, const uint8_t* w, int n, int k, bool capturing, DenseNv4Entry& out) {
    if (!nv_use_dense_nvfp4() || !w || n < 256 || n > 16384 || (n & 63) != 0 || k < 256 || (k & 255) != 0) return false;
    auto it = g_dn_nv4_cache.find(w);
    if (it != g_dn_nv4_cache.end() && it->second.n == n && it->second.k == k) {
        out = it->second;
        return true;
    }
    if (capturing || g_dn_nv4_oom) return false;
    size_t wb = (size_t)n * nv_soa_row_bytes(k);
    size_t sb = (size_t)n * sizeof(float);
    uint8_t* dw = nullptr; float* ds2 = nullptr;
    if (cudaMalloc(&dw, wb) != cudaSuccess) { g_dn_nv4_oom = true; return false; }
    if (cudaMalloc(&ds2, sb) != cudaSuccess) { cudaFree(dw); g_dn_nv4_oom = true; return false; }
    cu_q8_0_to_dense_nvfp4_k<<<n, 128, 0, s>>>(w, dw, ds2, n, k);
    if (it != g_dn_nv4_cache.end()) { if (it->second.w) cudaFree(it->second.w); if (it->second.s2) cudaFree(it->second.s2); }
    out = DenseNv4Entry{dw, ds2, n, k};
    g_dn_nv4_cache[w] = out;
    return true;
}

static bool dn_ensure_xbuf(bool capturing, int k, int b) {
    size_t nxq = (size_t)b * (size_t)(k >> 1);
    size_t nxs = (size_t)b * (size_t)(k >> 4);
    size_t nxs2 = (size_t)b * sizeof(float);
    if (g_dn_xq && g_dn_xs && g_dn_xs2 && g_dn_xq_cap >= nxq && g_dn_xs_cap >= nxs && g_dn_xs2_cap >= nxs2) return true;
    if (capturing) return false;
    if (!nv_grow_u8(g_dn_xq, g_dn_xq_cap, nxq > (64u * 4096u) ? nxq : (64u * 4096u))) return false;
    if (!nv_grow_u8(g_dn_xs, g_dn_xs_cap, nxs > (64u * 512u) ? nxs : (64u * 512u))) return false;
    if (g_dn_xs2_cap < nxs2 || !g_dn_xs2) {
        if (g_dn_xs2) cudaFree(g_dn_xs2);
        size_t alloc = nxs2 > (256u * sizeof(float)) ? nxs2 : (256u * sizeof(float));
        if (cudaMalloc(&g_dn_xs2, alloc) != cudaSuccess) { g_dn_xs2 = nullptr; g_dn_xs2_cap = 0; return false; }
        g_dn_xs2_cap = alloc;
    }
    return true;
}

static int dn_launch_multi(
    cudaStream_t s,
    const DenseNv4Entry& e0, float* y0,
    const DenseNv4Entry* e1, float* y1,
    const DenseNv4Entry* e2, float* y2,
    const void* xq, int k, int b, bool capturing)
{
    int n0 = e0.n, n1 = e1 ? e1->n : 0, n2 = e2 ? e2->n : 0;
    const uint8_t* w1 = e1 ? e1->w : nullptr; const float* s1 = e1 ? e1->s2 : nullptr;
    const uint8_t* w2 = e2 ? e2->w : nullptr; const float* s2 = e2 ? e2->s2 : nullptr;
    if (b == 1 && k <= 4096) {
        cu_gemm_dense_nvfp4_b1_multi_k<<<dim3((n0 + n1 + n2 + 7) / 8), dim3(256), 0, s>>>(
            e0.w, e0.s2, y0, n0, w1, s1, y1, n1, w2, s2, y2, n2, reinterpret_cast<const q8_1_blk_dn*>(xq), k);
        return 0;
    }
    if (b < 2 || b > 64 || !dn_ensure_xbuf(capturing, k, b)) return 1;
    cu_quant_q8_1_to_nvfp4_dn_k<<<b, 128, 0, s>>>(reinterpret_cast<const q8_1_blk_dn*>(xq), g_dn_xq, g_dn_xs, g_dn_xs2, k, b);
    int g0 = n0 / 64, g1 = n1 / 64, g2 = n2 / 64;
    dim3 gr(g0 + g1 + g2), th(256);
    if (b <= 8) {
        cu_gemm_dense_nvfp4_wmma_multi_k<1><<<gr, th, 0, s>>>(e0.w, e0.s2, y0, n0, g0, w1, s1, y1, n1, g1, w2, s2, y2, n2, g_dn_xq, g_dn_xs, g_dn_xs2, k, b);
    } else if (b <= 16) {
        cu_gemm_dense_nvfp4_wmma_multi_k<2><<<gr, th, 0, s>>>(e0.w, e0.s2, y0, n0, g0, w1, s1, y1, n1, g1, w2, s2, y2, n2, g_dn_xq, g_dn_xs, g_dn_xs2, k, b);
    } else if (b <= 32) {
        cu_gemm_dense_nvfp4_wmma_multi_k<4><<<gr, th, 0, s>>>(e0.w, e0.s2, y0, n0, g0, w1, s1, y1, n1, g1, w2, s2, y2, n2, g_dn_xq, g_dn_xs, g_dn_xs2, k, b);
    } else {
        cu_gemm_dense_nvfp4_wmma_multi_k<8><<<gr, th, 0, s>>>(e0.w, e0.s2, y0, n0, g0, w1, s1, y1, n1, g1, w2, s2, y2, n2, g_dn_xq, g_dn_xs, g_dn_xs2, k, b);
    }
    return 0;
}

static __device__ __forceinline__ void nv_store_q8_1_warp(q8_1_blk_dn* dst, float v, int lane) {
    float am = fabsf(v);
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, o));
    float d = am * (1.0f / 127.0f);
    float inv_q = (am > 0.0f) ? (127.0f / am) : 0.0f;
    int qi = __float2int_rn(v * inv_q);
    if (qi > 127) qi = 127;
    if (qi < -127) qi = -127;
    int qsum = qi;
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) qsum += __shfl_xor_sync(0xffffffffu, qsum, o);
    dst->q[lane] = (int8_t)qi;
    if (lane == 0) {
        dst->d = d;
        *reinterpret_cast<int32_t*>(&dst->s) = qsum;
    }
}

template <int NT>
__global__ __launch_bounds__(256, 2) void cu_gu_act_nvfp4_wmma_k(
    const uint8_t* __restrict__ wg, const float* __restrict__ sg2,
    const uint8_t* __restrict__ wu, const float* __restrict__ su2,
    const uint8_t* __restrict__ x_q, const uint8_t* __restrict__ x_s, const float* __restrict__ x_s2,
    q8_1_blk_dn* __restrict__ act_q8, int n_ff, int k, int b, int act_kind)
{
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200 && defined(__CUDA_ARCH_SPECIFIC__)
    constexpr int BN = NT * 8;
    int tile = blockIdx.x;
    int row_base = tile * 32;
    if (row_base >= n_ff) return;
    int tid = threadIdx.x, wid = tid >> 5, lane = tid & 31, gid = lane >> 2, tid4 = lane & 3;
    int r_l = tid >> 3, c_l = tid & 7;
    int wm_id = wid & 1, wk = wid >> 2, is_u = (wid >> 1) & 1;
    int wr0 = wm_id * 16 + gid, wr1 = wr0 + 8;
    size_t rbytes = nv_soa_row_bytes(k);
    const uint8_t* wg_r = wg + (size_t)(row_base + r_l) * rbytes;
    const uint8_t* wu_r = wu + (size_t)(row_base + r_l) * rbytes;
    const uint8_t* sg_r = wg_r + (size_t)(k >> 1);
    const uint8_t* su_r = wu_r + (size_t)(k >> 1);

    __shared__ __align__(16) union {
        struct {
            uint32_t wg[2][32][32];
            uint32_t wu[2][32][32];
            uint32_t x[2][BN][32];
            uint32_t swg[2][32][4];
            uint32_t swu[2][32][4];
            uint32_t sx[2][BN][4];
        } inp;
        float red[2][2][BN][33];
    } sm;

    size_t xq_stride = (size_t)(k >> 1);
    size_t xs_stride = (size_t)(k >> 4);
    int n_steps = k >> 8;
    int swz_c = c_l ^ (r_l & 7);
    float acc0[NT], acc1[NT], acc2[NT], acc3[NT];
#pragma unroll
    for (int ti = 0; ti < NT; ++ti) { acc0[ti] = 0.0f; acc1[ti] = 0.0f; acc2[ti] = 0.0f; acc3[ti] = 0.0f; }

    auto load_stage = [&](int st, int step) {
        int k0 = step << 8;
        size_t qoff = (size_t)(k0 >> 1) + (size_t)c_l * 16u;
        size_t soff = (size_t)(k0 >> 4);
        uint32_t dwg = static_cast<uint32_t>(__cvta_generic_to_shared(&sm.inp.wg[st][r_l][swz_c * 4]));
        uint32_t dwu = static_cast<uint32_t>(__cvta_generic_to_shared(&sm.inp.wu[st][r_l][swz_c * 4]));
        asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" :: "r"(dwg), "l"(wg_r + qoff));
        asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" :: "r"(dwu), "l"(wu_r + qoff));
        if (c_l == 0) {
            uint32_t dsg = static_cast<uint32_t>(__cvta_generic_to_shared(&sm.inp.swg[st][r_l][0]));
            asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" :: "r"(dsg), "l"(sg_r + soff));
        } else if (c_l == 1) {
            uint32_t dsu = static_cast<uint32_t>(__cvta_generic_to_shared(&sm.inp.swu[st][r_l][0]));
            asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" :: "r"(dsu), "l"(su_r + soff));
        }
#pragma unroll
        for (int rb = r_l; rb < BN; rb += 32) {
            int swz_x = c_l ^ (rb & 7);
            int rb_s = (rb < b) ? rb : 0;
            int sz = (rb < b) ? 16 : 0;
            uint32_t dx = static_cast<uint32_t>(__cvta_generic_to_shared(&sm.inp.x[st][rb][swz_x * 4]));
            asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" :: "r"(dx), "l"(x_q + (size_t)rb_s * xq_stride + qoff), "r"(sz));
            if (c_l == 2) {
                uint32_t dsx = static_cast<uint32_t>(__cvta_generic_to_shared(&sm.inp.sx[st][rb][0]));
                asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" :: "r"(dsx), "l"(x_s + (size_t)rb_s * xs_stride + soff), "r"(sz));
            }
        }
        asm volatile("cp.async.commit_group;\n" ::);
    };

    if (n_steps > 0) load_stage(0, 0);
    int ar = wm_id * 16 + (lane & 15);
    for (int step = 0; step < n_steps; ++step) {
        int st = step & 1;
        if (step + 1 < n_steps) {
            load_stage(st ^ 1, step + 1);
            asm volatile("cp.async.wait_group 1;\n" ::);
        } else {
            asm volatile("cp.async.wait_group 0;\n" ::);
        }
        __syncthreads();
#pragma unroll
        for (int kh = 0; kh < 2; ++kh) {
            int ks = wk * 2 + kh;
            int ac = ks * 2 + (lane >> 4);
            uint32_t wa = static_cast<uint32_t>(__cvta_generic_to_shared(
                is_u ? &sm.inp.wu[st][ar][(ac ^ (ar & 7)) * 4] : &sm.inp.wg[st][ar][(ac ^ (ar & 7)) * 4]));
            uint32_t a0, a1, a2, a3;
            asm volatile("ldmatrix.sync.aligned.x4.m8n8.shared.b16 {%0, %1, %2, %3}, [%4];\n" : "=r"(a0), "=r"(a1), "=r"(a2), "=r"(a3) : "r"(wa));
            uint32_t swa = (tid4 == 0) ? (is_u ? sm.inp.swu[st][wr0][ks] : sm.inp.swg[st][wr0][ks])
                         : ((tid4 == 1) ? (is_u ? sm.inp.swu[st][wr1][ks] : sm.inp.swg[st][wr1][ks]) : 0u);
            if constexpr (NT == 1) {
                int br = lane & 7;
                int bc = ks * 2 + ((lane >> 3) & 1);
                uint32_t ba = static_cast<uint32_t>(__cvta_generic_to_shared(&sm.inp.x[st][br][(bc ^ (br & 7)) * 4]));
                uint32_t b0, b1;
                asm volatile("ldmatrix.sync.aligned.x2.m8n8.shared.b16 {%0, %1}, [%2];\n" : "=r"(b0), "=r"(b1) : "r"(ba));
                uint32_t sxb = (tid4 == 0) ? sm.inp.sx[st][gid][ks] : 0u;
                asm volatile("mma.sync.aligned.m16n8k64.row.col.kind::mxf4nvf4.block_scale.scale_vec::4X.f32.e2m1.e2m1.f32.ue4m3 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13}, %14, {0, 0}, %15, {0, 0};\n"
                    : "=f"(acc0[0]), "=f"(acc1[0]), "=f"(acc2[0]), "=f"(acc3[0]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1), "f"(acc0[0]), "f"(acc1[0]), "f"(acc2[0]), "f"(acc3[0]), "r"(swa), "r"(sxb));
            } else {
#pragma unroll
                for (int ti = 0; ti < NT; ti += 2) {
                    if (ti * 8 >= b) break;
                    int br = (ti + (lane >> 4)) * 8 + (lane & 7);
                    int bc = ks * 2 + ((lane >> 3) & 1);
                    uint32_t ba = static_cast<uint32_t>(__cvta_generic_to_shared(&sm.inp.x[st][br][(bc ^ (br & 7)) * 4]));
                    uint32_t b00, b10, b01, b11;
                    asm volatile("ldmatrix.sync.aligned.x4.m8n8.shared.b16 {%0, %1, %2, %3}, [%4];\n" : "=r"(b00), "=r"(b10), "=r"(b01), "=r"(b11) : "r"(ba));
                    uint32_t sxb0 = (tid4 == 0) ? sm.inp.sx[st][ti * 8 + gid][ks] : 0u;
                    asm volatile("mma.sync.aligned.m16n8k64.row.col.kind::mxf4nvf4.block_scale.scale_vec::4X.f32.e2m1.e2m1.f32.ue4m3 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13}, %14, {0, 0}, %15, {0, 0};\n"
                        : "=f"(acc0[ti]), "=f"(acc1[ti]), "=f"(acc2[ti]), "=f"(acc3[ti]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b00), "r"(b10), "f"(acc0[ti]), "f"(acc1[ti]), "f"(acc2[ti]), "f"(acc3[ti]), "r"(swa), "r"(sxb0));
                    if ((ti + 1) * 8 < b) {
                        uint32_t sxb1 = (tid4 == 0) ? sm.inp.sx[st][(ti + 1) * 8 + gid][ks] : 0u;
                        asm volatile("mma.sync.aligned.m16n8k64.row.col.kind::mxf4nvf4.block_scale.scale_vec::4X.f32.e2m1.e2m1.f32.ue4m3 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13}, %14, {0, 0}, %15, {0, 0};\n"
                            : "=f"(acc0[ti + 1]), "=f"(acc1[ti + 1]), "=f"(acc2[ti + 1]), "=f"(acc3[ti + 1]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b01), "r"(b11), "f"(acc0[ti + 1]), "f"(acc1[ti + 1]), "f"(acc2[ti + 1]), "f"(acc3[ti + 1]), "r"(swa), "r"(sxb1));
                    }
                }
            }
        }
        __syncthreads();
    }
    const float* s2m = is_u ? su2 : sg2;
    float sw0 = s2m[row_base + wr0], sw1 = s2m[row_base + wr1];
#pragma unroll
    for (int ti = 0; ti < NT; ++ti) {
        int t0 = ti * 8 + tid4 * 2;
        int t1 = t0 + 1;
        if (t0 < b) {
            float sx0 = x_s2[t0];
            sm.red[is_u][wk][t0][wr0] = acc0[ti] * sw0 * sx0;
            sm.red[is_u][wk][t0][wr1] = acc2[ti] * sw1 * sx0;
        }
        if (t1 < b) {
            float sx1 = x_s2[t1];
            sm.red[is_u][wk][t1][wr0] = acc1[ti] * sw0 * sx1;
            sm.red[is_u][wk][t1][wr1] = acc3[ti] * sw1 * sx1;
        }
    }
    __syncthreads();
    for (int t = wid; t < b; t += 8) {
        float g = sm.red[0][0][t][lane] + sm.red[0][1][t][lane];
        float u = sm.red[1][0][t][lane] + sm.red[1][1][t][lane];
        float v = nv_act(g, act_kind) * u;
        nv_store_q8_1_warp(act_q8 + (size_t)t * (size_t)(n_ff >> 5) + tile, v, lane);
    }
#endif
}

template <int NT>
__global__ __launch_bounds__(256, 2) void cu_hc_down_silu_inject_nvfp4_wmma_k(
    const uint8_t* __restrict__ w0, const float* __restrict__ s2_0,
    const uint8_t* __restrict__ x_q, const uint8_t* __restrict__ x_s, const float* __restrict__ x_s2,
    q8_1_blk_dn* __restrict__ q8_out, float* __restrict__ inject_g,
    int n_out, int low_rank, int k, int hc_mult, int b, int fused_inject)
{
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200 && defined(__CUDA_ARCH_SPECIFIC__)
    constexpr int BN = NT * 8;
    int tile = blockIdx.x;
    int row_base = tile * 64;
    if (row_base >= n_out) return;
    int tid = threadIdx.x, wid = tid >> 5, lane = tid & 31, gid = lane >> 2, tid4 = lane & 3;
    int r_l = tid >> 3, c_l = tid & 7;
    int wm_id = wid & 3, wk = wid >> 2;
    int wr0 = wm_id * 16 + gid, wr1 = wr0 + 8;
    size_t rbytes = nv_soa_row_bytes(k);
    const uint8_t* wd_r0 = w0 + (size_t)(row_base + r_l) * rbytes;
    const uint8_t* wd_r1 = wd_r0 + (size_t)32 * rbytes;
    const uint8_t* sd_r0 = wd_r0 + (size_t)(k >> 1), *sd_r1 = wd_r1 + (size_t)(k >> 1);

    __shared__ __align__(16) union {
        struct {
            uint32_t w[2][64][32];
            uint32_t x[2][BN][32];
            uint32_t sw[2][64][4];
            uint32_t sx[2][BN][4];
        } inp;
        float red[2][BN][65];
    } sm;

    size_t xq_stride = (size_t)(k >> 1);
    size_t xs_stride = (size_t)(k >> 4);
    int n_steps = k >> 8;
    int swz_c = c_l ^ (r_l & 7);
    float acc0[NT], acc1[NT], acc2[NT], acc3[NT];
#pragma unroll
    for (int ti = 0; ti < NT; ++ti) { acc0[ti] = 0.0f; acc1[ti] = 0.0f; acc2[ti] = 0.0f; acc3[ti] = 0.0f; }

    auto load_stage = [&](int st, int step) {
        int k0 = step << 8;
        size_t qoff = (size_t)(k0 >> 1) + (size_t)c_l * 16u;
        size_t soff = (size_t)(k0 >> 4);
        uint32_t dw0 = static_cast<uint32_t>(__cvta_generic_to_shared(&sm.inp.w[st][r_l][swz_c * 4]));
        uint32_t dw1 = static_cast<uint32_t>(__cvta_generic_to_shared(&sm.inp.w[st][r_l + 32][swz_c * 4]));
        asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" :: "r"(dw0), "l"(wd_r0 + qoff));
        asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" :: "r"(dw1), "l"(wd_r1 + qoff));
        if (c_l == 0) {
            uint32_t dsw0 = static_cast<uint32_t>(__cvta_generic_to_shared(&sm.inp.sw[st][r_l][0]));
            asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" :: "r"(dsw0), "l"(sd_r0 + soff));
        } else if (c_l == 1) {
            uint32_t dsw1 = static_cast<uint32_t>(__cvta_generic_to_shared(&sm.inp.sw[st][r_l + 32][0]));
            asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" :: "r"(dsw1), "l"(sd_r1 + soff));
        }
#pragma unroll
        for (int rb = r_l; rb < BN; rb += 32) {
            int swz_x = c_l ^ (rb & 7);
            int rb_s = (rb < b) ? rb : 0;
            int sz = (rb < b) ? 16 : 0;
            uint32_t dx = static_cast<uint32_t>(__cvta_generic_to_shared(&sm.inp.x[st][rb][swz_x * 4]));
            asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" :: "r"(dx), "l"(x_q + (size_t)rb_s * xq_stride + qoff), "r"(sz));
            if (c_l == 2) {
                uint32_t dsx = static_cast<uint32_t>(__cvta_generic_to_shared(&sm.inp.sx[st][rb][0]));
                asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" :: "r"(dsx), "l"(x_s + (size_t)rb_s * xs_stride + soff), "r"(sz));
            }
        }
        asm volatile("cp.async.commit_group;\n" ::);
    };

    if (n_steps > 0) load_stage(0, 0);
    int ar = wm_id * 16 + (lane & 15);
    for (int step = 0; step < n_steps; ++step) {
        int st = step & 1;
        if (step + 1 < n_steps) {
            load_stage(st ^ 1, step + 1);
            asm volatile("cp.async.wait_group 1;\n" ::);
        } else {
            asm volatile("cp.async.wait_group 0;\n" ::);
        }
        __syncthreads();
#pragma unroll
        for (int kh = 0; kh < 2; ++kh) {
            int ks = wk * 2 + kh;
            int ac = ks * 2 + (lane >> 4);
            uint32_t wa = static_cast<uint32_t>(__cvta_generic_to_shared(&sm.inp.w[st][ar][(ac ^ (ar & 7)) * 4]));
            uint32_t a0, a1, a2, a3;
            asm volatile("ldmatrix.sync.aligned.x4.m8n8.shared.b16 {%0, %1, %2, %3}, [%4];\n" : "=r"(a0), "=r"(a1), "=r"(a2), "=r"(a3) : "r"(wa));
            uint32_t swa = (tid4 == 0) ? sm.inp.sw[st][wr0][ks] : ((tid4 == 1) ? sm.inp.sw[st][wr1][ks] : 0u);
            if constexpr (NT == 1) {
                int br = lane & 7;
                int bc = ks * 2 + ((lane >> 3) & 1);
                uint32_t ba = static_cast<uint32_t>(__cvta_generic_to_shared(&sm.inp.x[st][br][(bc ^ (br & 7)) * 4]));
                uint32_t b0, b1;
                asm volatile("ldmatrix.sync.aligned.x2.m8n8.shared.b16 {%0, %1}, [%2];\n" : "=r"(b0), "=r"(b1) : "r"(ba));
                uint32_t sxb = (tid4 == 0) ? sm.inp.sx[st][gid][ks] : 0u;
                asm volatile("mma.sync.aligned.m16n8k64.row.col.kind::mxf4nvf4.block_scale.scale_vec::4X.f32.e2m1.e2m1.f32.ue4m3 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13}, %14, {0, 0}, %15, {0, 0};\n"
                    : "=f"(acc0[0]), "=f"(acc1[0]), "=f"(acc2[0]), "=f"(acc3[0]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1), "f"(acc0[0]), "f"(acc1[0]), "f"(acc2[0]), "f"(acc3[0]), "r"(swa), "r"(sxb));
            } else {
#pragma unroll
                for (int ti = 0; ti < NT; ti += 2) {
                    if (ti * 8 >= b) break;
                    int br = (ti + (lane >> 4)) * 8 + (lane & 7);
                    int bc = ks * 2 + ((lane >> 3) & 1);
                    uint32_t ba = static_cast<uint32_t>(__cvta_generic_to_shared(&sm.inp.x[st][br][(bc ^ (br & 7)) * 4]));
                    uint32_t b00, b10, b01, b11;
                    asm volatile("ldmatrix.sync.aligned.x4.m8n8.shared.b16 {%0, %1, %2, %3}, [%4];\n" : "=r"(b00), "=r"(b10), "=r"(b01), "=r"(b11) : "r"(ba));
                    uint32_t sxb0 = (tid4 == 0) ? sm.inp.sx[st][ti * 8 + gid][ks] : 0u;
                    asm volatile("mma.sync.aligned.m16n8k64.row.col.kind::mxf4nvf4.block_scale.scale_vec::4X.f32.e2m1.e2m1.f32.ue4m3 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13}, %14, {0, 0}, %15, {0, 0};\n"
                        : "=f"(acc0[ti]), "=f"(acc1[ti]), "=f"(acc2[ti]), "=f"(acc3[ti]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b00), "r"(b10), "f"(acc0[ti]), "f"(acc1[ti]), "f"(acc2[ti]), "f"(acc3[ti]), "r"(swa), "r"(sxb0));
                    if ((ti + 1) * 8 < b) {
                        uint32_t sxb1 = (tid4 == 0) ? sm.inp.sx[st][(ti + 1) * 8 + gid][ks] : 0u;
                        asm volatile("mma.sync.aligned.m16n8k64.row.col.kind::mxf4nvf4.block_scale.scale_vec::4X.f32.e2m1.e2m1.f32.ue4m3 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13}, %14, {0, 0}, %15, {0, 0};\n"
                            : "=f"(acc0[ti + 1]), "=f"(acc1[ti + 1]), "=f"(acc2[ti + 1]), "=f"(acc3[ti + 1]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b01), "r"(b11), "f"(acc0[ti + 1]), "f"(acc1[ti + 1]), "f"(acc2[ti + 1]), "f"(acc3[ti + 1]), "r"(swa), "r"(sxb1));
                    }
                }
            }
        }
        __syncthreads();
    }
    float inv_hm = 1.0f / (float)hc_mult;
    float sw0 = s2_0[row_base + wr0] * inv_hm, sw1 = s2_0[row_base + wr1] * inv_hm;
#pragma unroll
    for (int ti = 0; ti < NT; ++ti) {
        int t0 = ti * 8 + tid4 * 2;
        int t1 = t0 + 1;
        if (t0 < b) {
            float sx0 = x_s2[t0];
            sm.red[wk][t0][wr0] = acc0[ti] * sw0 * sx0;
            sm.red[wk][t0][wr1] = acc2[ti] * sw1 * sx0;
        }
        if (t1 < b) {
            float sx1 = x_s2[t1];
            sm.red[wk][t1][wr0] = acc1[ti] * sw0 * sx1;
            sm.red[wk][t1][wr1] = acc3[ti] * sw1 * sx1;
        }
    }
    __syncthreads();
    for (int t = wid; t < b; t += 8) {
#pragma unroll
        for (int half = 0; half < 2; ++half) {
            int c = half * 32 + lane;
            int row = row_base + c;
            float val = sm.red[0][t][c] + sm.red[1][t][c];
            if (row_base + half * 32 < low_rank) {
                float v = (row < low_rank) ? (val / (1.0f + __expf(-val))) : 0.0f;
                nv_store_q8_1_warp(q8_out + (size_t)t * (size_t)(low_rank >> 5) + (tile * 2 + half), v, lane);
            }
            if (fused_inject && inject_g && row >= low_rank && row < low_rank + hc_mult) {
                inject_g[(size_t)t * hc_mult + (row - low_rank)] = 2.0f / (1.0f + __expf(-val));
            }
        }
    }
#endif
}

template <int NT>
__global__ __launch_bounds__(256, 2) void cu_hc_up_collapse_nvfp4_wmma_k(
    const uint8_t* __restrict__ w_up, const float* __restrict__ s2_up,
    const uint8_t* __restrict__ x_q, const uint8_t* __restrict__ x_s, const float* __restrict__ x_s2,
    const float* __restrict__ norm_buf, float* __restrict__ dst, q8_1_blk_dn* __restrict__ q8_out,
    int n_embd, int b, int write_q8)
{
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200 && defined(__CUDA_ARCH_SPECIFIC__)
    constexpr int BN = NT * 8;
    int tile = blockIdx.x;
    int row_base = tile * 32;
    if (row_base >= n_embd) return;
    int tid = threadIdx.x, wid = tid >> 5, lane = tid & 31, gid = lane >> 2, tid4 = lane & 3;
    int r_l = tid >> 3, c_l = tid & 7;
    int swz_c = c_l ^ (r_l & 7);
    size_t rbytes = nv_soa_row_bytes(256);

    __shared__ __align__(16) union {
        struct {
            uint32_t w[128][32];
            uint32_t x[BN][32];
            uint32_t sw[128][4];
            uint32_t sx[BN][4];
        } inp;
        float out[4][BN][33];
    } sm;

#pragma unroll
    for (int m = 0; m < 4; ++m) {
        const uint8_t* wr = w_up + ((size_t)m * (size_t)n_embd + (size_t)(row_base + r_l)) * rbytes;
        uint32_t dw = static_cast<uint32_t>(__cvta_generic_to_shared(&sm.inp.w[m * 32 + r_l][swz_c * 4]));
        asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" :: "r"(dw), "l"(wr + (size_t)c_l * 16u));
        if (c_l == 0) {
            uint32_t dsw = static_cast<uint32_t>(__cvta_generic_to_shared(&sm.inp.sw[m * 32 + r_l][0]));
            asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" :: "r"(dsw), "l"(wr + 128u));
        }
    }
#pragma unroll
    for (int rb = r_l; rb < BN; rb += 32) {
        int swz_x = c_l ^ (rb & 7);
        int rb_s = (rb < b) ? rb : 0;
        int sz = (rb < b) ? 16 : 0;
        uint32_t dx = static_cast<uint32_t>(__cvta_generic_to_shared(&sm.inp.x[rb][swz_x * 4]));
        asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" :: "r"(dx), "l"(x_q + (size_t)rb_s * 128u + (size_t)c_l * 16u), "r"(sz));
        if (c_l == 2) {
            uint32_t dsx = static_cast<uint32_t>(__cvta_generic_to_shared(&sm.inp.sx[rb][0]));
            asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" :: "r"(dsx), "l"(x_s + (size_t)rb_s * 16u), "r"(sz));
        }
    }
    asm volatile("cp.async.commit_group;\n" ::);
    asm volatile("cp.async.wait_group 0;\n" ::);
    __syncthreads();

    int m_w = wid >> 1;
    int h_w = wid & 1;
    int ar = m_w * 32 + h_w * 16 + (lane & 15);
    int wr0 = h_w * 16 + gid, wr1 = wr0 + 8;
    float acc0[NT], acc1[NT], acc2[NT], acc3[NT];
#pragma unroll
    for (int ti = 0; ti < NT; ++ti) { acc0[ti] = 0.0f; acc1[ti] = 0.0f; acc2[ti] = 0.0f; acc3[ti] = 0.0f; }

#pragma unroll
    for (int ks = 0; ks < 4; ++ks) {
        int ac = ks * 2 + (lane >> 4);
        uint32_t wa = static_cast<uint32_t>(__cvta_generic_to_shared(&sm.inp.w[ar][(ac ^ (ar & 7)) * 4]));
        uint32_t a0, a1, a2, a3;
        asm volatile("ldmatrix.sync.aligned.x4.m8n8.shared.b16 {%0, %1, %2, %3}, [%4];\n" : "=r"(a0), "=r"(a1), "=r"(a2), "=r"(a3) : "r"(wa));
        uint32_t swa = (tid4 == 0) ? sm.inp.sw[m_w * 32 + wr0][ks] : ((tid4 == 1) ? sm.inp.sw[m_w * 32 + wr1][ks] : 0u);
        if constexpr (NT == 1) {
            int br = lane & 7;
            int bc = ks * 2 + ((lane >> 3) & 1);
            uint32_t ba = static_cast<uint32_t>(__cvta_generic_to_shared(&sm.inp.x[br][(bc ^ (br & 7)) * 4]));
            uint32_t b0, b1;
            asm volatile("ldmatrix.sync.aligned.x2.m8n8.shared.b16 {%0, %1}, [%2];\n" : "=r"(b0), "=r"(b1) : "r"(ba));
            uint32_t sxb = (tid4 == 0) ? sm.inp.sx[gid][ks] : 0u;
            asm volatile("mma.sync.aligned.m16n8k64.row.col.kind::mxf4nvf4.block_scale.scale_vec::4X.f32.e2m1.e2m1.f32.ue4m3 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13}, %14, {0, 0}, %15, {0, 0};\n"
                : "=f"(acc0[0]), "=f"(acc1[0]), "=f"(acc2[0]), "=f"(acc3[0]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1), "f"(acc0[0]), "f"(acc1[0]), "f"(acc2[0]), "f"(acc3[0]), "r"(swa), "r"(sxb));
        } else {
#pragma unroll
            for (int ti = 0; ti < NT; ti += 2) {
                if (ti * 8 >= b) break;
                int br = (ti + (lane >> 4)) * 8 + (lane & 7);
                int bc = ks * 2 + ((lane >> 3) & 1);
                uint32_t ba = static_cast<uint32_t>(__cvta_generic_to_shared(&sm.inp.x[br][(bc ^ (br & 7)) * 4]));
                uint32_t b00, b10, b01, b11;
                asm volatile("ldmatrix.sync.aligned.x4.m8n8.shared.b16 {%0, %1, %2, %3}, [%4];\n" : "=r"(b00), "=r"(b10), "=r"(b01), "=r"(b11) : "r"(ba));
                uint32_t sxb0 = (tid4 == 0) ? sm.inp.sx[ti * 8 + gid][ks] : 0u;
                asm volatile("mma.sync.aligned.m16n8k64.row.col.kind::mxf4nvf4.block_scale.scale_vec::4X.f32.e2m1.e2m1.f32.ue4m3 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13}, %14, {0, 0}, %15, {0, 0};\n"
                    : "=f"(acc0[ti]), "=f"(acc1[ti]), "=f"(acc2[ti]), "=f"(acc3[ti]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b00), "r"(b10), "f"(acc0[ti]), "f"(acc1[ti]), "f"(acc2[ti]), "f"(acc3[ti]), "r"(swa), "r"(sxb0));
                if ((ti + 1) * 8 < b) {
                    uint32_t sxb1 = (tid4 == 0) ? sm.inp.sx[(ti + 1) * 8 + gid][ks] : 0u;
                    asm volatile("mma.sync.aligned.m16n8k64.row.col.kind::mxf4nvf4.block_scale.scale_vec::4X.f32.e2m1.e2m1.f32.ue4m3 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13}, %14, {0, 0}, %15, {0, 0};\n"
                        : "=f"(acc0[ti + 1]), "=f"(acc1[ti + 1]), "=f"(acc2[ti + 1]), "=f"(acc3[ti + 1]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b01), "r"(b11), "f"(acc0[ti + 1]), "f"(acc1[ti + 1]), "f"(acc2[ti + 1]), "f"(acc3[ti + 1]), "r"(swa), "r"(sxb1));
                }
            }
        }
    }
    __syncthreads();
    float sw0 = s2_up[(size_t)m_w * (size_t)n_embd + (size_t)(row_base + wr0)];
    float sw1 = s2_up[(size_t)m_w * (size_t)n_embd + (size_t)(row_base + wr1)];
#pragma unroll
    for (int ti = 0; ti < NT; ++ti) {
        int t0 = ti * 8 + tid4 * 2;
        int t1 = t0 + 1;
        if (t0 < b) {
            float sx0 = x_s2[t0];
            sm.out[m_w][t0][wr0] = acc0[ti] * sw0 * sx0;
            sm.out[m_w][t0][wr1] = acc2[ti] * sw1 * sx0;
        }
        if (t1 < b) {
            float sx1 = x_s2[t1];
            sm.out[m_w][t1][wr0] = acc1[ti] * sw0 * sx1;
            sm.out[m_w][t1][wr1] = acc3[ti] * sw1 * sx1;
        }
    }
    __syncthreads();
    int row = row_base + lane;
    for (int t = wid; t < b; t += 8) {
        float sum = 0.0f;
#pragma unroll
        for (int m = 0; m < 4; ++m) {
            float g = 1.0f / (1.0f + __expf(-sm.out[m][t][lane]));
            sum = fmaf(norm_buf[((size_t)t * 4u + (size_t)m) * (size_t)n_embd + (size_t)row], g, sum);
        }
        float v = sum * 0.25f;
        if (dst && write_q8 != 2) dst[(size_t)t * (size_t)n_embd + (size_t)row] = v;
        if (write_q8 && q8_out) nv_store_q8_1_warp(q8_out + (size_t)t * (size_t)(n_embd >> 5) + tile, v, lane);
    }
#endif
}

static float* g_dn_hc_part = nullptr;
static size_t g_dn_hc_part_cap = 0;

static bool dn_ensure_hc_part(bool capturing, size_t need) {
    if (g_dn_hc_part && g_dn_hc_part_cap >= need) return true;
    if (capturing) return false;
    if (g_dn_hc_part) cudaFree(g_dn_hc_part);
    size_t alloc = (need > 131072u) ? need : 131072u;
    if (cudaMalloc(&g_dn_hc_part, alloc * sizeof(float)) != cudaSuccess) { g_dn_hc_part = nullptr; g_dn_hc_part_cap = 0; return false; }
    g_dn_hc_part_cap = alloc;
    return true;
}

template <int NT>
__global__ __launch_bounds__(128, 4) void cu_hc_down_nvfp4_splitk_k(
    const uint8_t* __restrict__ w0, const float* __restrict__ s2_0,
    const uint8_t* __restrict__ x_q, const uint8_t* __restrict__ x_s, const float* __restrict__ x_s2,
    float* __restrict__ part_out, int n_pad, int k, int b, int n_splits)
{
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200 && defined(__CUDA_ARCH_SPECIFIC__)
    constexpr int BN = NT * 8;
    int tile = blockIdx.x;
    int sp = blockIdx.y;
    int row_base = tile * 32;
    if (row_base >= n_pad) return;
    int tid = threadIdx.x, wid = tid >> 5, lane = tid & 31, gid = lane >> 2, tid4 = lane & 3;
    int r_l = tid >> 3, c_l = tid & 7;
    int wm_id = wid & 1, wk = wid >> 1;
    int wr0 = wm_id * 16 + gid, wr1 = wr0 + 8;
    size_t rbytes = nv_soa_row_bytes(k);
    const uint8_t* wd_r0 = w0 + (size_t)(row_base + r_l) * rbytes;
    const uint8_t* wd_r1 = wd_r0 + (size_t)16 * rbytes;
    const uint8_t* sd_r0 = wd_r0 + (size_t)(k >> 1), *sd_r1 = wd_r1 + (size_t)(k >> 1);

    __shared__ __align__(16) union {
        struct {
            uint32_t w[2][32][32];
            uint32_t x[2][BN][32];
            uint32_t sw[2][32][4];
            uint32_t sx[2][BN][4];
        } inp;
        float red[2][BN][33];
    } sm;

    size_t xq_stride = (size_t)(k >> 1);
    size_t xs_stride = (size_t)(k >> 4);
    int total_steps = k >> 8;
    int step_chunk = (total_steps + n_splits - 1) / n_splits;
    int s_beg = sp * step_chunk;
    int s_end = min(total_steps, s_beg + step_chunk);
    int n_steps = max(0, s_end - s_beg);
    int swz_c = c_l ^ (r_l & 7);
    float acc0[NT], acc1[NT], acc2[NT], acc3[NT];
#pragma unroll
    for (int ti = 0; ti < NT; ++ti) { acc0[ti] = 0.0f; acc1[ti] = 0.0f; acc2[ti] = 0.0f; acc3[ti] = 0.0f; }

    auto load_stage = [&](int st, int step) {
        int k0 = step << 8;
        size_t qoff = (size_t)(k0 >> 1) + (size_t)c_l * 16u;
        size_t soff = (size_t)(k0 >> 4);
        uint32_t dw0 = static_cast<uint32_t>(__cvta_generic_to_shared(&sm.inp.w[st][r_l][swz_c * 4]));
        uint32_t dw1 = static_cast<uint32_t>(__cvta_generic_to_shared(&sm.inp.w[st][r_l + 16][swz_c * 4]));
        asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" :: "r"(dw0), "l"(wd_r0 + qoff));
        asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" :: "r"(dw1), "l"(wd_r1 + qoff));
        if (c_l == 0) {
            uint32_t dsw0 = static_cast<uint32_t>(__cvta_generic_to_shared(&sm.inp.sw[st][r_l][0]));
            asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" :: "r"(dsw0), "l"(sd_r0 + soff));
        } else if (c_l == 1) {
            uint32_t dsw1 = static_cast<uint32_t>(__cvta_generic_to_shared(&sm.inp.sw[st][r_l + 16][0]));
            asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" :: "r"(dsw1), "l"(sd_r1 + soff));
        }
#pragma unroll
        for (int rb = r_l; rb < BN; rb += 16) {
            int swz_x = c_l ^ (rb & 7);
            int rb_s = (rb < b) ? rb : 0;
            int sz = (rb < b) ? 16 : 0;
            uint32_t dx = static_cast<uint32_t>(__cvta_generic_to_shared(&sm.inp.x[st][rb][swz_x * 4]));
            asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" :: "r"(dx), "l"(x_q + (size_t)rb_s * xq_stride + qoff), "r"(sz));
            if (c_l == 2) {
                uint32_t dsx = static_cast<uint32_t>(__cvta_generic_to_shared(&sm.inp.sx[st][rb][0]));
                asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" :: "r"(dsx), "l"(x_s + (size_t)rb_s * xs_stride + soff), "r"(sz));
            }
        }
        asm volatile("cp.async.commit_group;\n" ::);
    };

    if (n_steps > 0) load_stage(0, s_beg);
    int ar = wm_id * 16 + (lane & 15);
    for (int it = 0; it < n_steps; ++it) {
        int st = it & 1;
        if (it + 1 < n_steps) {
            load_stage(st ^ 1, s_beg + it + 1);
            asm volatile("cp.async.wait_group 1;\n" ::);
        } else {
            asm volatile("cp.async.wait_group 0;\n" ::);
        }
        __syncthreads();
#pragma unroll
        for (int kh = 0; kh < 2; ++kh) {
            int ks = wk * 2 + kh;
            int ac = ks * 2 + (lane >> 4);
            uint32_t wa = static_cast<uint32_t>(__cvta_generic_to_shared(&sm.inp.w[st][ar][(ac ^ (ar & 7)) * 4]));
            uint32_t a0, a1, a2, a3;
            asm volatile("ldmatrix.sync.aligned.x4.m8n8.shared.b16 {%0, %1, %2, %3}, [%4];\n" : "=r"(a0), "=r"(a1), "=r"(a2), "=r"(a3) : "r"(wa));
            uint32_t swa = (tid4 == 0) ? sm.inp.sw[st][wr0][ks] : ((tid4 == 1) ? sm.inp.sw[st][wr1][ks] : 0u);
            if constexpr (NT == 1) {
                int br = lane & 7;
                int bc = ks * 2 + ((lane >> 3) & 1);
                uint32_t ba = static_cast<uint32_t>(__cvta_generic_to_shared(&sm.inp.x[st][br][(bc ^ (br & 7)) * 4]));
                uint32_t b0, b1;
                asm volatile("ldmatrix.sync.aligned.x2.m8n8.shared.b16 {%0, %1}, [%2];\n" : "=r"(b0), "=r"(b1) : "r"(ba));
                uint32_t sxb = (tid4 == 0) ? sm.inp.sx[st][gid][ks] : 0u;
                asm volatile("mma.sync.aligned.m16n8k64.row.col.kind::mxf4nvf4.block_scale.scale_vec::4X.f32.e2m1.e2m1.f32.ue4m3 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13}, %14, {0, 0}, %15, {0, 0};\n"
                    : "=f"(acc0[0]), "=f"(acc1[0]), "=f"(acc2[0]), "=f"(acc3[0]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1), "f"(acc0[0]), "f"(acc1[0]), "f"(acc2[0]), "f"(acc3[0]), "r"(swa), "r"(sxb));
            } else {
#pragma unroll
                for (int ti = 0; ti < NT; ti += 2) {
                    if (ti * 8 >= b) break;
                    int br = (ti + (lane >> 4)) * 8 + (lane & 7);
                    int bc = ks * 2 + ((lane >> 3) & 1);
                    uint32_t ba = static_cast<uint32_t>(__cvta_generic_to_shared(&sm.inp.x[st][br][(bc ^ (br & 7)) * 4]));
                    uint32_t b00, b10, b01, b11;
                    asm volatile("ldmatrix.sync.aligned.x4.m8n8.shared.b16 {%0, %1, %2, %3}, [%4];\n" : "=r"(b00), "=r"(b10), "=r"(b01), "=r"(b11) : "r"(ba));
                    uint32_t sxb0 = (tid4 == 0) ? sm.inp.sx[st][ti * 8 + gid][ks] : 0u;
                    asm volatile("mma.sync.aligned.m16n8k64.row.col.kind::mxf4nvf4.block_scale.scale_vec::4X.f32.e2m1.e2m1.f32.ue4m3 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13}, %14, {0, 0}, %15, {0, 0};\n"
                        : "=f"(acc0[ti]), "=f"(acc1[ti]), "=f"(acc2[ti]), "=f"(acc3[ti]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b00), "r"(b10), "f"(acc0[ti]), "f"(acc1[ti]), "f"(acc2[ti]), "f"(acc3[ti]), "r"(swa), "r"(sxb0));
                    if ((ti + 1) * 8 < b) {
                        uint32_t sxb1 = (tid4 == 0) ? sm.inp.sx[st][(ti + 1) * 8 + gid][ks] : 0u;
                        asm volatile("mma.sync.aligned.m16n8k64.row.col.kind::mxf4nvf4.block_scale.scale_vec::4X.f32.e2m1.e2m1.f32.ue4m3 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13}, %14, {0, 0}, %15, {0, 0};\n"
                            : "=f"(acc0[ti + 1]), "=f"(acc1[ti + 1]), "=f"(acc2[ti + 1]), "=f"(acc3[ti + 1]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b01), "r"(b11), "f"(acc0[ti + 1]), "f"(acc1[ti + 1]), "f"(acc2[ti + 1]), "f"(acc3[ti + 1]), "r"(swa), "r"(sxb1));
                    }
                }
            }
        }
        __syncthreads();
    }
    float sw0 = s2_0[row_base + wr0], sw1 = s2_0[row_base + wr1];
#pragma unroll
    for (int ti = 0; ti < NT; ++ti) {
        int t0 = ti * 8 + tid4 * 2;
        int t1 = t0 + 1;
        if (t0 < b) {
            float sx0 = x_s2[t0];
            sm.red[wk][t0][wr0] = acc0[ti] * sw0 * sx0;
            sm.red[wk][t0][wr1] = acc2[ti] * sw1 * sx0;
        }
        if (t1 < b) {
            float sx1 = x_s2[t1];
            sm.red[wk][t1][wr0] = acc1[ti] * sw0 * sx1;
            sm.red[wk][t1][wr1] = acc3[ti] * sw1 * sx1;
        }
    }
    __syncthreads();
    for (int t = wid; t < b; t += 4) {
        part_out[((size_t)sp * (size_t)b + (size_t)t) * (size_t)n_pad + (size_t)(row_base + lane)] =
            sm.red[0][t][lane] + sm.red[1][t][lane];
    }
#endif
}

__global__ void cu_hc_down_reduce_silu_k(
    const float* __restrict__ part_in, q8_1_blk_dn* __restrict__ q8_out, float* __restrict__ inject_g,
    int n_out, int n_pad, int low_rank, int hc_mult, int b, int n_splits, int fused_inject)
{
    int tile = blockIdx.x;
    int t = blockIdx.y;
    int lane = threadIdx.x & 31;
    int row_base = tile * 32;
    int row = row_base + lane;
    if (row_base >= n_out || t >= b) return;
    float sum = 0.0f;
    for (int sp = 0; sp < n_splits; ++sp) {
        sum += part_in[((size_t)sp * (size_t)b + (size_t)t) * (size_t)n_pad + (size_t)row];
    }
    float val = sum / (float)hc_mult;
    if (row_base < low_rank) {
        float v = (row < low_rank) ? (val / (1.0f + __expf(-val))) : 0.0f;
        nv_store_q8_1_warp(q8_out + (size_t)t * (size_t)(low_rank >> 5) + tile, v, lane);
    }
    if (fused_inject && inject_g && row >= low_rank && row < low_rank + hc_mult) {
        inject_g[(size_t)t * hc_mult + (row - low_rank)] = 2.0f / (1.0f + __expf(-val));
    }
}

static bool nv_use_hc_fp8() {
    static int c = -1;
    if (c < 0) {
        const char* e = getenv("RAD_HC_FP8_DECODE");
        c = (e && e[0] == '1') ? 1 : 0;
    }
    return c != 0;
}

struct DenseFp8Entry {
    uint8_t* w;
    float* s;
    int n_pad;
    int k;
};

static std::unordered_map<const uint8_t*, DenseFp8Entry> g_dn_fp8_cache;
static uint8_t* g_dn_xf8 = nullptr;
static float* g_dn_xfs = nullptr;
static size_t g_dn_xf8_cap = 0;

static __device__ __forceinline__ uint8_t nv_f32_to_e4m3(float v) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
    return static_cast<uint8_t>(__nv_cvt_float_to_fp8(v, __NV_SATFINITE, __NV_E4M3));
#else
    return 0u;
#endif
}

__global__ void cu_q8_0_to_dense_fp8_k(
    const uint8_t* __restrict__ w_q8, uint8_t* __restrict__ w_fp8, float* __restrict__ s_out,
    int n_real, int n_pad, int k)
{
    int row = blockIdx.x;
    if (row >= n_pad) return;
    int tid = threadIdx.x;
    int nblk = k >> 5;
    uint8_t* wp = w_fp8 + (size_t)row * (size_t)k;
    if (row >= n_real) {
        for (int i = tid; i < k; i += blockDim.x) wp[i] = 0u;
        if (tid == 0) s_out[row] = 0.0f;
        return;
    }
    const uint8_t* rp = w_q8 + (size_t)row * (size_t)nblk * 34u;
    float amax = 0.0f;
    for (int bi = tid; bi < nblk; bi += blockDim.x) {
        const uint8_t* bp = rp + (size_t)bi * 34u;
        uint16_t dh = (uint16_t)bp[0] | ((uint16_t)bp[1] << 8);
        float d = __half2float(__ushort_as_half(dh));
        const int8_t* qs = reinterpret_cast<const int8_t*>(bp + 2);
        int bm = 0;
#pragma unroll
        for (int i = 0; i < 32; ++i) {
            int a = qs[i] < 0 ? -(int)qs[i] : (int)qs[i];
            if (a > bm) bm = a;
        }
        amax = fmaxf(amax, fabsf(d) * (float)bm);
    }
    __shared__ float sm_m[8];
    int wid = tid >> 5, lane = tid & 31;
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o));
    if (lane == 0) sm_m[wid] = amax;
    __syncthreads();
    if (wid == 0) {
        float v = (lane < (blockDim.x >> 5)) ? sm_m[lane] : 0.0f;
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, o));
        if (lane == 0) sm_m[0] = v;
    }
    __syncthreads();
    float rm = sm_m[0];
    float sc = rm * (1.0f / 448.0f);
    float inv = (rm > 1e-12f) ? (448.0f / rm) : 0.0f;
    if (tid == 0) s_out[row] = sc;
    for (int bi = tid; bi < nblk; bi += blockDim.x) {
        const uint8_t* bp = rp + (size_t)bi * 34u;
        uint16_t dh = (uint16_t)bp[0] | ((uint16_t)bp[1] << 8);
        float di = __half2float(__ushort_as_half(dh)) * inv;
        const int8_t* qs = reinterpret_cast<const int8_t*>(bp + 2);
        uint8_t* dp = wp + (size_t)bi * 32u;
#pragma unroll
        for (int i = 0; i < 32; ++i) dp[i] = nv_f32_to_e4m3((float)qs[i] * di);
    }
}

__global__ void cu_quant_q8_1_to_fp8_dn_k(
    const q8_1_blk_dn* __restrict__ xq, uint8_t* __restrict__ xf8, float* __restrict__ xfs,
    int k, int b)
{
    int tok = blockIdx.x;
    if (tok >= b) return;
    int tid = threadIdx.x;
    int nblk = k >> 5;
    const q8_1_blk_dn* xr = xq + (size_t)tok * (size_t)nblk;
    float amax = 0.0f;
    for (int bi = tid; bi < nblk; bi += blockDim.x) {
        const q8_1_blk_dn& blk = xr[bi];
        int bm = 0;
#pragma unroll
        for (int i = 0; i < 32; ++i) {
            int a = blk.q[i] < 0 ? -(int)blk.q[i] : (int)blk.q[i];
            if (a > bm) bm = a;
        }
        amax = fmaxf(amax, fabsf(blk.d) * (float)bm);
    }
    __shared__ float sm_m[4];
    int wid = tid >> 5, lane = tid & 31;
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o));
    if (lane == 0) sm_m[wid] = amax;
    __syncthreads();
    if (wid == 0) {
        float v = (lane < 4) ? sm_m[lane] : 0.0f;
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, o));
        if (lane == 0) sm_m[0] = v;
    }
    __syncthreads();
    float rm = sm_m[0];
    float sc = rm * (1.0f / 448.0f);
    float inv = (rm > 1e-12f) ? (448.0f / rm) : 0.0f;
    if (tid == 0) xfs[tok] = sc;
    uint8_t* dp = xf8 + (size_t)tok * (size_t)k;
    for (int bi = tid; bi < nblk; bi += blockDim.x) {
        const q8_1_blk_dn& blk = xr[bi];
        float di = blk.d * inv;
        uint8_t* out = dp + (size_t)bi * 32u;
#pragma unroll
        for (int i = 0; i < 32; ++i) out[i] = nv_f32_to_e4m3((float)blk.q[i] * di);
    }
}

static bool dn_ensure_xf8(bool capturing, int k, int b) {
    size_t need = (size_t)b * (size_t)k;
    if (g_dn_xf8 && g_dn_xfs && g_dn_xf8_cap >= need) return true;
    if (capturing) return false;
    if (g_dn_xf8) cudaFree(g_dn_xf8);
    if (g_dn_xfs) cudaFree(g_dn_xfs);
    size_t alloc = (need > 524288u) ? need : 524288u;
    if (cudaMalloc(&g_dn_xf8, alloc) != cudaSuccess || cudaMalloc(&g_dn_xfs, 256u * sizeof(float)) != cudaSuccess) {
        if (g_dn_xf8) cudaFree(g_dn_xf8);
        if (g_dn_xfs) cudaFree(g_dn_xfs);
        g_dn_xf8 = nullptr; g_dn_xfs = nullptr; g_dn_xf8_cap = 0;
        return false;
    }
    g_dn_xf8_cap = alloc;
    return true;
}

static bool dn_get_fp8_pad(cudaStream_t s, const uint8_t* w_q8, int n_real, int n_pad, int k, bool capturing, DenseFp8Entry& out) {
    auto it = g_dn_fp8_cache.find(w_q8);
    if (it != g_dn_fp8_cache.end() && it->second.n_pad == n_pad && it->second.k == k) {
        out = it->second;
        return true;
    }
    if (capturing) return false;
    uint8_t* wf = nullptr;
    float* sf = nullptr;
    if (cudaMalloc(&wf, (size_t)n_pad * (size_t)k) != cudaSuccess ||
        cudaMalloc(&sf, (size_t)n_pad * sizeof(float)) != cudaSuccess) {
        if (wf) cudaFree(wf);
        if (sf) cudaFree(sf);
        return false;
    }
    cu_q8_0_to_dense_fp8_k<<<n_pad, 128, 0, s>>>(w_q8, wf, sf, n_real, n_pad, k);
    out = {wf, sf, n_pad, k};
    g_dn_fp8_cache[w_q8] = out;
    return true;
}

template <int NT>
__global__ __launch_bounds__(128, 4) void cu_hc_down_fp8_splitk_k(
    const uint8_t* __restrict__ w0, const float* __restrict__ sw0_p,
    const uint8_t* __restrict__ x_f8, const float* __restrict__ x_s,
    float* __restrict__ part_out, int n_pad, int k, int b, int n_splits)
{
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
    constexpr int BN = NT * 8;
    int tile = blockIdx.x;
    int sp = blockIdx.y;
    int row_base = tile * 32;
    if (row_base >= n_pad) return;
    int tid = threadIdx.x, wid = tid >> 5, lane = tid & 31, gid = lane >> 2, tid4 = lane & 3;
    int r_l = tid >> 3, c_l = tid & 7;
    int wm_id = wid & 1, wk = wid >> 1;
    int wr0 = wm_id * 16 + gid, wr1 = wr0 + 8;
    const uint8_t* wd_r0 = w0 + (size_t)(row_base + r_l) * (size_t)k;
    const uint8_t* wd_r1 = wd_r0 + (size_t)16 * (size_t)k;

    __shared__ __align__(16) union {
        struct {
            uint32_t w[2][32][32];
            uint32_t x[2][BN][32];
        } inp;
        float red[2][BN][33];
    } sm;

    int total_steps = k >> 7;
    int step_chunk = (total_steps + n_splits - 1) / n_splits;
    int s_beg = sp * step_chunk;
    int s_end = min(total_steps, s_beg + step_chunk);
    int n_steps = max(0, s_end - s_beg);
    int swz_c = c_l ^ (r_l & 7);
    float acc0[NT], acc1[NT], acc2[NT], acc3[NT];
#pragma unroll
    for (int ti = 0; ti < NT; ++ti) { acc0[ti] = 0.0f; acc1[ti] = 0.0f; acc2[ti] = 0.0f; acc3[ti] = 0.0f; }

    auto load_stage = [&](int st, int step) {
        size_t koff = ((size_t)step << 7) + (size_t)c_l * 16u;
        uint32_t dw0 = static_cast<uint32_t>(__cvta_generic_to_shared(&sm.inp.w[st][r_l][swz_c * 4]));
        uint32_t dw1 = static_cast<uint32_t>(__cvta_generic_to_shared(&sm.inp.w[st][r_l + 16][swz_c * 4]));
        asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" :: "r"(dw0), "l"(wd_r0 + koff));
        asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" :: "r"(dw1), "l"(wd_r1 + koff));
#pragma unroll
        for (int rb = r_l; rb < BN; rb += 16) {
            int swz_x = c_l ^ (rb & 7);
            int rb_s = (rb < b) ? rb : 0;
            int sz = (rb < b) ? 16 : 0;
            uint32_t dx = static_cast<uint32_t>(__cvta_generic_to_shared(&sm.inp.x[st][rb][swz_x * 4]));
            asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" :: "r"(dx), "l"(x_f8 + (size_t)rb_s * (size_t)k + koff), "r"(sz));
        }
        asm volatile("cp.async.commit_group;\n" ::);
    };

    if (n_steps > 0) load_stage(0, s_beg);
    int ar = wm_id * 16 + (lane & 15);
    for (int it = 0; it < n_steps; ++it) {
        int st = it & 1;
        if (it + 1 < n_steps) {
            load_stage(st ^ 1, s_beg + it + 1);
            asm volatile("cp.async.wait_group 1;\n" ::);
        } else {
            asm volatile("cp.async.wait_group 0;\n" ::);
        }
        __syncthreads();
#pragma unroll
        for (int kh = 0; kh < 2; ++kh) {
            int ks = wk * 2 + kh;
            int ac = ks * 2 + (lane >> 4);
            uint32_t wa = static_cast<uint32_t>(__cvta_generic_to_shared(&sm.inp.w[st][ar][(ac ^ (ar & 7)) * 4]));
            uint32_t a0, a1, a2, a3;
            asm volatile("ldmatrix.sync.aligned.x4.m8n8.shared.b16 {%0, %1, %2, %3}, [%4];\n" : "=r"(a0), "=r"(a1), "=r"(a2), "=r"(a3) : "r"(wa));
            if constexpr (NT == 1) {
                int br = lane & 7;
                int bc = ks * 2 + ((lane >> 3) & 1);
                uint32_t ba = static_cast<uint32_t>(__cvta_generic_to_shared(&sm.inp.x[st][br][(bc ^ (br & 7)) * 4]));
                uint32_t b0, b1;
                asm volatile("ldmatrix.sync.aligned.x2.m8n8.shared.b16 {%0, %1}, [%2];\n" : "=r"(b0), "=r"(b1) : "r"(ba));
                asm volatile("mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                    : "+f"(acc0[0]), "+f"(acc1[0]), "+f"(acc2[0]), "+f"(acc3[0]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
            } else {
#pragma unroll
                for (int ti = 0; ti < NT; ti += 2) {
                    if (ti * 8 >= b) break;
                    int br = (ti + (lane >> 4)) * 8 + (lane & 7);
                    int bc = ks * 2 + ((lane >> 3) & 1);
                    uint32_t ba = static_cast<uint32_t>(__cvta_generic_to_shared(&sm.inp.x[st][br][(bc ^ (br & 7)) * 4]));
                    uint32_t b00, b10, b01, b11;
                    asm volatile("ldmatrix.sync.aligned.x4.m8n8.shared.b16 {%0, %1, %2, %3}, [%4];\n" : "=r"(b00), "=r"(b10), "=r"(b01), "=r"(b11) : "r"(ba));
                    asm volatile("mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                        : "+f"(acc0[ti]), "+f"(acc1[ti]), "+f"(acc2[ti]), "+f"(acc3[ti]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b00), "r"(b10));
                    if ((ti + 1) * 8 < b) {
                        asm volatile("mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                            : "+f"(acc0[ti + 1]), "+f"(acc1[ti + 1]), "+f"(acc2[ti + 1]), "+f"(acc3[ti + 1]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b01), "r"(b11));
                    }
                }
            }
        }
        __syncthreads();
    }
    float sw0 = sw0_p[row_base + wr0], sw1 = sw0_p[row_base + wr1];
#pragma unroll
    for (int ti = 0; ti < NT; ++ti) {
        int t0 = ti * 8 + tid4 * 2;
        int t1 = t0 + 1;
        if (t0 < b) {
            float sx0 = x_s[t0];
            sm.red[wk][t0][wr0] = acc0[ti] * sw0 * sx0;
            sm.red[wk][t0][wr1] = acc2[ti] * sw1 * sx0;
        }
        if (t1 < b) {
            float sx1 = x_s[t1];
            sm.red[wk][t1][wr0] = acc1[ti] * sw0 * sx1;
            sm.red[wk][t1][wr1] = acc3[ti] * sw1 * sx1;
        }
    }
    __syncthreads();
    for (int t = wid; t < b; t += 4) {
        part_out[((size_t)sp * (size_t)b + (size_t)t) * (size_t)n_pad + (size_t)(row_base + lane)] =
            sm.red[0][t][lane] + sm.red[1][t][lane];
    }
#endif
}

template <int NT>
__global__ __launch_bounds__(256, 2) void cu_hc_up_collapse_fp8_wmma_k(
    const uint8_t* __restrict__ w_up, const float* __restrict__ s_up,
    const uint8_t* __restrict__ x_f8, const float* __restrict__ x_s,
    const float* __restrict__ norm_buf, float* __restrict__ dst, q8_1_blk_dn* __restrict__ q8_out,
    int n_embd, int b, int write_q8)
{
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
    constexpr int BN = NT * 8;
    int tile = blockIdx.x;
    int row_base = tile * 32;
    if (row_base >= n_embd) return;
    int tid = threadIdx.x, wid = tid >> 5, lane = tid & 31, gid = lane >> 2, tid4 = lane & 3;
    int r_l = tid >> 3, c_l = tid & 7;
    int swz_c = c_l ^ (r_l & 7);

    __shared__ __align__(16) union {
        struct {
            uint32_t w[128][32];
            uint32_t x[BN][32];
        } inp;
        float out[4][BN][33];
    } sm;

    int m_w = wid >> 1;
    int h_w = wid & 1;
    int ar = m_w * 32 + h_w * 16 + (lane & 15);
    int wr0 = h_w * 16 + gid, wr1 = wr0 + 8;
    float acc0[NT], acc1[NT], acc2[NT], acc3[NT];
#pragma unroll
    for (int ti = 0; ti < NT; ++ti) { acc0[ti] = 0.0f; acc1[ti] = 0.0f; acc2[ti] = 0.0f; acc3[ti] = 0.0f; }

#pragma unroll
    for (int kstep = 0; kstep < 2; ++kstep) {
        size_t koff = (size_t)kstep * 128u + (size_t)c_l * 16u;
#pragma unroll
        for (int m = 0; m < 4; ++m) {
            const uint8_t* wr = w_up + ((size_t)m * (size_t)n_embd + (size_t)(row_base + r_l)) * 256u;
            uint32_t dw = static_cast<uint32_t>(__cvta_generic_to_shared(&sm.inp.w[m * 32 + r_l][swz_c * 4]));
            asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" :: "r"(dw), "l"(wr + koff));
        }
#pragma unroll
        for (int rb = r_l; rb < BN; rb += 32) {
            int swz_x = c_l ^ (rb & 7);
            int rb_s = (rb < b) ? rb : 0;
            int sz = (rb < b) ? 16 : 0;
            uint32_t dx = static_cast<uint32_t>(__cvta_generic_to_shared(&sm.inp.x[rb][swz_x * 4]));
            asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" :: "r"(dx), "l"(x_f8 + (size_t)rb_s * 256u + koff), "r"(sz));
        }
        asm volatile("cp.async.commit_group;\n" ::);
        asm volatile("cp.async.wait_group 0;\n" ::);
        __syncthreads();
#pragma unroll
        for (int ks = 0; ks < 4; ++ks) {
            int ac = ks * 2 + (lane >> 4);
            uint32_t wa = static_cast<uint32_t>(__cvta_generic_to_shared(&sm.inp.w[ar][(ac ^ (ar & 7)) * 4]));
            uint32_t a0, a1, a2, a3;
            asm volatile("ldmatrix.sync.aligned.x4.m8n8.shared.b16 {%0, %1, %2, %3}, [%4];\n" : "=r"(a0), "=r"(a1), "=r"(a2), "=r"(a3) : "r"(wa));
            if constexpr (NT == 1) {
                int br = lane & 7;
                int bc = ks * 2 + ((lane >> 3) & 1);
                uint32_t ba = static_cast<uint32_t>(__cvta_generic_to_shared(&sm.inp.x[br][(bc ^ (br & 7)) * 4]));
                uint32_t b0, b1;
                asm volatile("ldmatrix.sync.aligned.x2.m8n8.shared.b16 {%0, %1}, [%2];\n" : "=r"(b0), "=r"(b1) : "r"(ba));
                asm volatile("mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                    : "+f"(acc0[0]), "+f"(acc1[0]), "+f"(acc2[0]), "+f"(acc3[0]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
            } else {
#pragma unroll
                for (int ti = 0; ti < NT; ti += 2) {
                    if (ti * 8 >= b) break;
                    int br = (ti + (lane >> 4)) * 8 + (lane & 7);
                    int bc = ks * 2 + ((lane >> 3) & 1);
                    uint32_t ba = static_cast<uint32_t>(__cvta_generic_to_shared(&sm.inp.x[br][(bc ^ (br & 7)) * 4]));
                    uint32_t b00, b10, b01, b11;
                    asm volatile("ldmatrix.sync.aligned.x4.m8n8.shared.b16 {%0, %1, %2, %3}, [%4];\n" : "=r"(b00), "=r"(b10), "=r"(b01), "=r"(b11) : "r"(ba));
                    asm volatile("mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                        : "+f"(acc0[ti]), "+f"(acc1[ti]), "+f"(acc2[ti]), "+f"(acc3[ti]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b00), "r"(b10));
                    if ((ti + 1) * 8 < b) {
                        asm volatile("mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                            : "+f"(acc0[ti + 1]), "+f"(acc1[ti + 1]), "+f"(acc2[ti + 1]), "+f"(acc3[ti + 1]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b01), "r"(b11));
                    }
                }
            }
        }
        __syncthreads();
    }
    float sw0 = s_up[(size_t)m_w * (size_t)n_embd + (size_t)(row_base + wr0)];
    float sw1 = s_up[(size_t)m_w * (size_t)n_embd + (size_t)(row_base + wr1)];
#pragma unroll
    for (int ti = 0; ti < NT; ++ti) {
        int t0 = ti * 8 + tid4 * 2;
        int t1 = t0 + 1;
        if (t0 < b) {
            float sx0 = x_s[t0];
            sm.out[m_w][t0][wr0] = acc0[ti] * sw0 * sx0;
            sm.out[m_w][t0][wr1] = acc2[ti] * sw1 * sx0;
        }
        if (t1 < b) {
            float sx1 = x_s[t1];
            sm.out[m_w][t1][wr0] = acc1[ti] * sw0 * sx1;
            sm.out[m_w][t1][wr1] = acc3[ti] * sw1 * sx1;
        }
    }
    __syncthreads();
    int row = row_base + lane;
    for (int t = wid; t < b; t += 8) {
        float sum = 0.0f;
#pragma unroll
        for (int m = 0; m < 4; ++m) {
            float g = 1.0f / (1.0f + __expf(-sm.out[m][t][lane]));
            sum = fmaf(norm_buf[((size_t)t * 4u + (size_t)m) * (size_t)n_embd + (size_t)row], g, sum);
        }
        float v = sum * 0.25f;
        if (dst && write_q8 != 2) dst[(size_t)t * (size_t)n_embd + (size_t)row] = v;
        if (write_q8 && q8_out) nv_store_q8_1_warp(q8_out + (size_t)t * (size_t)(n_embd >> 5) + tile, v, lane);
    }
#endif
}

template <int NT>
__global__ __launch_bounds__(256, 2) void cu_gu_act_fp8_wmma_k(
    const uint8_t* __restrict__ wg, const float* __restrict__ sg,
    const uint8_t* __restrict__ wu, const float* __restrict__ su,
    const uint8_t* __restrict__ x_f8, const float* __restrict__ x_s,
    q8_1_blk_dn* __restrict__ act_q8, int n_ff, int k, int b, int act_kind)
{
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
    constexpr int BN = NT * 8;
    int tile = blockIdx.x;
    int row_base = tile * 32;
    if (row_base >= n_ff) return;
    int tid = threadIdx.x, wid = tid >> 5, lane = tid & 31, gid = lane >> 2, tid4 = lane & 3;
    int r_l = tid >> 3, c_l = tid & 7;
    int is_u = wid >> 2;
    int wm_id = wid & 1;
    int wk = (wid >> 1) & 1;
    int wr0 = wm_id * 16 + gid, wr1 = wr0 + 8;
    const uint8_t* wg_r = wg + (size_t)(row_base + r_l) * (size_t)k;
    const uint8_t* wu_r = wu + (size_t)(row_base + r_l) * (size_t)k;

    __shared__ __align__(16) union {
        struct {
            uint32_t wg[2][32][32];
            uint32_t wu[2][32][32];
            uint32_t x[2][BN][32];
        } inp;
        float red[2][2][BN][33];
    } sm;

    int n_steps = k >> 7;
    int swz_c = c_l ^ (r_l & 7);
    float acc0[NT], acc1[NT], acc2[NT], acc3[NT];
#pragma unroll
    for (int ti = 0; ti < NT; ++ti) { acc0[ti] = 0.0f; acc1[ti] = 0.0f; acc2[ti] = 0.0f; acc3[ti] = 0.0f; }

    auto load_stage = [&](int st, int step) {
        size_t koff = ((size_t)step << 7) + (size_t)c_l * 16u;
        uint32_t dwg = static_cast<uint32_t>(__cvta_generic_to_shared(&sm.inp.wg[st][r_l][swz_c * 4]));
        uint32_t dwu = static_cast<uint32_t>(__cvta_generic_to_shared(&sm.inp.wu[st][r_l][swz_c * 4]));
        asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" :: "r"(dwg), "l"(wg_r + koff));
        asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" :: "r"(dwu), "l"(wu_r + koff));
#pragma unroll
        for (int rb = r_l; rb < BN; rb += 32) {
            int swz_x = c_l ^ (rb & 7);
            int rb_s = (rb < b) ? rb : 0;
            int sz = (rb < b) ? 16 : 0;
            uint32_t dx = static_cast<uint32_t>(__cvta_generic_to_shared(&sm.inp.x[st][rb][swz_x * 4]));
            asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" :: "r"(dx), "l"(x_f8 + (size_t)rb_s * (size_t)k + koff), "r"(sz));
        }
        asm volatile("cp.async.commit_group;\n" ::);
    };

    if (n_steps > 0) load_stage(0, 0);
    int ar = wm_id * 16 + (lane & 15);
    for (int step = 0; step < n_steps; ++step) {
        int st = step & 1;
        if (step + 1 < n_steps) {
            load_stage(st ^ 1, step + 1);
            asm volatile("cp.async.wait_group 1;\n" ::);
        } else {
            asm volatile("cp.async.wait_group 0;\n" ::);
        }
        __syncthreads();
#pragma unroll
        for (int kh = 0; kh < 2; ++kh) {
            int ks = wk * 2 + kh;
            int ac = ks * 2 + (lane >> 4);
            uint32_t wa = static_cast<uint32_t>(__cvta_generic_to_shared(
                is_u ? &sm.inp.wu[st][ar][(ac ^ (ar & 7)) * 4] : &sm.inp.wg[st][ar][(ac ^ (ar & 7)) * 4]));
            uint32_t a0, a1, a2, a3;
            asm volatile("ldmatrix.sync.aligned.x4.m8n8.shared.b16 {%0, %1, %2, %3}, [%4];\n" : "=r"(a0), "=r"(a1), "=r"(a2), "=r"(a3) : "r"(wa));
            if constexpr (NT == 1) {
                int br = lane & 7;
                int bc = ks * 2 + ((lane >> 3) & 1);
                uint32_t ba = static_cast<uint32_t>(__cvta_generic_to_shared(&sm.inp.x[st][br][(bc ^ (br & 7)) * 4]));
                uint32_t b0, b1;
                asm volatile("ldmatrix.sync.aligned.x2.m8n8.shared.b16 {%0, %1}, [%2];\n" : "=r"(b0), "=r"(b1) : "r"(ba));
                asm volatile("mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                    : "+f"(acc0[0]), "+f"(acc1[0]), "+f"(acc2[0]), "+f"(acc3[0]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
            } else {
#pragma unroll
                for (int ti = 0; ti < NT; ti += 2) {
                    if (ti * 8 >= b) break;
                    int br = (ti + (lane >> 4)) * 8 + (lane & 7);
                    int bc = ks * 2 + ((lane >> 3) & 1);
                    uint32_t ba = static_cast<uint32_t>(__cvta_generic_to_shared(&sm.inp.x[st][br][(bc ^ (br & 7)) * 4]));
                    uint32_t b00, b10, b01, b11;
                    asm volatile("ldmatrix.sync.aligned.x4.m8n8.shared.b16 {%0, %1, %2, %3}, [%4];\n" : "=r"(b00), "=r"(b10), "=r"(b01), "=r"(b11) : "r"(ba));
                    asm volatile("mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                        : "+f"(acc0[ti]), "+f"(acc1[ti]), "+f"(acc2[ti]), "+f"(acc3[ti]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b00), "r"(b10));
                    if ((ti + 1) * 8 < b) {
                        asm volatile("mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                            : "+f"(acc0[ti + 1]), "+f"(acc1[ti + 1]), "+f"(acc2[ti + 1]), "+f"(acc3[ti + 1]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b01), "r"(b11));
                    }
                }
            }
        }
        __syncthreads();
    }
    const float* sm_p = is_u ? su : sg;
    float sw0 = sm_p[row_base + wr0], sw1 = sm_p[row_base + wr1];
#pragma unroll
    for (int ti = 0; ti < NT; ++ti) {
        int t0 = ti * 8 + tid4 * 2;
        int t1 = t0 + 1;
        if (t0 < b) {
            float sx0 = x_s[t0];
            sm.red[is_u][wk][t0][wr0] = acc0[ti] * sw0 * sx0;
            sm.red[is_u][wk][t0][wr1] = acc2[ti] * sw1 * sx0;
        }
        if (t1 < b) {
            float sx1 = x_s[t1];
            sm.red[is_u][wk][t1][wr0] = acc1[ti] * sw0 * sx1;
            sm.red[is_u][wk][t1][wr1] = acc3[ti] * sw1 * sx1;
        }
    }
    __syncthreads();
    for (int t = wid; t < b; t += 8) {
        float g = sm.red[0][0][t][lane] + sm.red[0][1][t][lane];
        float u = sm.red[1][0][t][lane] + sm.red[1][1][t][lane];
        float v = nv_act(g, act_kind) * u;
        nv_store_q8_1_warp(act_q8 + (size_t)t * (size_t)(n_ff >> 5) + tile, v, lane);
    }
#endif
}

extern "C" {

int rad_cuda_dense_q8_nvfp4_gu_act(void* s_v, const uint8_t* wg, const uint8_t* wu, const void* xq, void* act_q8, int n_ff, int k_dim, int b, int act_kind) {
    if (!nv_use_hc_fp8() || b < 2 || b > 32 || (n_ff & 31) != 0 || (k_dim & 127) != 0) return 1;
    cudaStream_t s = (cudaStream_t)s_v;
    cudaStreamCaptureStatus cstat = cudaStreamCaptureStatusNone;
    bool cap = (cudaStreamIsCapturing(s, &cstat) == cudaSuccess && cstat != cudaStreamCaptureStatusNone);
    DenseFp8Entry eg, eu;
    if (!dn_get_fp8_pad(s, wg, n_ff, (n_ff + 31) & ~31, k_dim, cap, eg) ||
        !dn_get_fp8_pad(s, wu, n_ff, (n_ff + 31) & ~31, k_dim, cap, eu) ||
        !dn_ensure_xf8(cap, k_dim, b)) return 1;
    cu_quant_q8_1_to_fp8_dn_k<<<b, 128, 0, s>>>(reinterpret_cast<const q8_1_blk_dn*>(xq), g_dn_xf8, g_dn_xfs, k_dim, b);
    dim3 gr(n_ff / 32), th(256);
    auto* oq = reinterpret_cast<q8_1_blk_dn*>(act_q8);
    if (b <= 8) cu_gu_act_fp8_wmma_k<1><<<gr, th, 0, s>>>(eg.w, eg.s, eu.w, eu.s, g_dn_xf8, g_dn_xfs, oq, n_ff, k_dim, b, act_kind);
    else if (b <= 16) cu_gu_act_fp8_wmma_k<2><<<gr, th, 0, s>>>(eg.w, eg.s, eu.w, eu.s, g_dn_xf8, g_dn_xfs, oq, n_ff, k_dim, b, act_kind);
    else cu_gu_act_fp8_wmma_k<4><<<gr, th, 0, s>>>(eg.w, eg.s, eu.w, eu.s, g_dn_xf8, g_dn_xfs, oq, n_ff, k_dim, b, act_kind);
    return 0;
}

int rad_cuda_hc_down_silu_inject_nvfp4(void* s_v, const uint8_t* w_down, const void* xq, void* q8_out, float* inject_g, int n_out, int low_rank, int k_dim, int hc_mult, int b, int fused_inject) {
    if (!nv_use_hc_fp8() || b < 2 || b > 32 || hc_mult < 1 || hc_mult > 4 || (low_rank & 31) != 0 || (k_dim & 127) != 0) return 1;
    cudaStream_t s = (cudaStream_t)s_v;
    cudaStreamCaptureStatus cstat = cudaStreamCaptureStatusNone;
    bool cap = (cudaStreamIsCapturing(s, &cstat) == cudaSuccess && cstat != cudaStreamCaptureStatusNone);
    int n_pad = (n_out + 31) & ~31;
    DenseFp8Entry ed;
    if (!dn_get_fp8_pad(s, w_down, n_out, n_pad, k_dim, cap, ed) || !dn_ensure_xf8(cap, k_dim, b)) return 1;
    cu_quant_q8_1_to_fp8_dn_k<<<b, 128, 0, s>>>(reinterpret_cast<const q8_1_blk_dn*>(xq), g_dn_xf8, g_dn_xfs, k_dim, b);
    auto* oq = reinterpret_cast<q8_1_blk_dn*>(q8_out);
    int n_splits = (k_dim >= 2048) ? 8 : 1;
    if (!dn_ensure_hc_part(cap, (size_t)n_splits * (size_t)b * (size_t)n_pad)) return 1;
    dim3 gr(n_pad / 32, n_splits), th(128);
    if (b <= 8) cu_hc_down_fp8_splitk_k<1><<<gr, th, 0, s>>>(ed.w, ed.s, g_dn_xf8, g_dn_xfs, g_dn_hc_part, n_pad, k_dim, b, n_splits);
    else if (b <= 16) cu_hc_down_fp8_splitk_k<2><<<gr, th, 0, s>>>(ed.w, ed.s, g_dn_xf8, g_dn_xfs, g_dn_hc_part, n_pad, k_dim, b, n_splits);
    else cu_hc_down_fp8_splitk_k<4><<<gr, th, 0, s>>>(ed.w, ed.s, g_dn_xf8, g_dn_xfs, g_dn_hc_part, n_pad, k_dim, b, n_splits);
    cu_hc_down_reduce_silu_k<<<dim3((n_out + 31) / 32, b), dim3(32), 0, s>>>(g_dn_hc_part, oq, inject_g, n_out, n_pad, low_rank, hc_mult, b, n_splits, fused_inject);
    return 0;
}

int rad_cuda_hc_up_collapse_nvfp4(void* s_v, const uint8_t* w_up, const void* xq, const float* norm_buf, float* dst, void* q8_out, int n_embd, int low_rank, int hc_mult, int b, int write_q8) {
    if (!nv_use_hc_fp8() || b < 2 || b > 32 || hc_mult != 4 || low_rank != 256 || (n_embd & 31) != 0) return 1;
    cudaStream_t s = (cudaStream_t)s_v;
    cudaStreamCaptureStatus cstat = cudaStreamCaptureStatusNone;
    bool cap = (cudaStreamIsCapturing(s, &cstat) == cudaSuccess && cstat != cudaStreamCaptureStatusNone);
    DenseFp8Entry eu;
    if (!dn_get_fp8_pad(s, w_up, n_embd * 4, n_embd * 4, 256, cap, eu) || !dn_ensure_xf8(cap, 256, b)) return 1;
    cu_quant_q8_1_to_fp8_dn_k<<<b, 128, 0, s>>>(reinterpret_cast<const q8_1_blk_dn*>(xq), g_dn_xf8, g_dn_xfs, 256, b);
    dim3 gr(n_embd / 32), th(256);
    auto* oq = reinterpret_cast<q8_1_blk_dn*>(q8_out);
    if (b <= 8) cu_hc_up_collapse_fp8_wmma_k<1><<<gr, th, 0, s>>>(eu.w, eu.s, g_dn_xf8, g_dn_xfs, norm_buf, dst, oq, n_embd, b, write_q8);
    else if (b <= 16) cu_hc_up_collapse_fp8_wmma_k<2><<<gr, th, 0, s>>>(eu.w, eu.s, g_dn_xf8, g_dn_xfs, norm_buf, dst, oq, n_embd, b, write_q8);
    else cu_hc_up_collapse_fp8_wmma_k<4><<<gr, th, 0, s>>>(eu.w, eu.s, g_dn_xf8, g_dn_xfs, norm_buf, dst, oq, n_embd, b, write_q8);
    return 0;
}

int rad_cuda_dense_q8_nvfp4_gemm(void* s_v, const uint8_t* w, const void* xq, float* y, int n, int k, int b) {
    if (b < 1 || b > 64) return 1;
    cudaStream_t s = (cudaStream_t)s_v;
    cudaStreamCaptureStatus cstat = cudaStreamCaptureStatusNone;
    bool cap = (cudaStreamIsCapturing(s, &cstat) == cudaSuccess && cstat != cudaStreamCaptureStatusNone);
    DenseNv4Entry e0;
    if (!dn_get_nv4(s, w, n, k, cap, e0)) return 1;
    return dn_launch_multi(s, e0, y, nullptr, nullptr, nullptr, nullptr, xq, k, b, cap);
}

int rad_cuda_dense_q8_nvfp4_pair(void* s_v, const uint8_t* wa, const uint8_t* wb, const void* xq, float* ya, float* yb, int n_a, int n_b, int k, int b) {
    if (b < 1 || b > 64) return 1;
    cudaStream_t s = (cudaStream_t)s_v;
    cudaStreamCaptureStatus cstat = cudaStreamCaptureStatusNone;
    bool cap = (cudaStreamIsCapturing(s, &cstat) == cudaSuccess && cstat != cudaStreamCaptureStatusNone);
    DenseNv4Entry ea, eb;
    if (!dn_get_nv4(s, wa, n_a, k, cap, ea) || !dn_get_nv4(s, wb, n_b, k, cap, eb)) return 1;
    return dn_launch_multi(s, ea, ya, &eb, yb, nullptr, nullptr, xq, k, b, cap);
}

int rad_cuda_dense_q8_nvfp4_qkv(void* s_v, const uint8_t* wq, const uint8_t* wk, const uint8_t* wv, const void* xq, float* q, float* k, float* v, int n_q, int n_kv, int k_dim, int b) {
    if (b < 1 || b > 64) return 1;
    cudaStream_t s = (cudaStream_t)s_v;
    cudaStreamCaptureStatus cstat = cudaStreamCaptureStatusNone;
    bool cap = (cudaStreamIsCapturing(s, &cstat) == cudaSuccess && cstat != cudaStreamCaptureStatusNone);
    DenseNv4Entry eq, ek, ev;
    if (!dn_get_nv4(s, wq, n_q, k_dim, cap, eq) || !dn_get_nv4(s, wk, n_kv, k_dim, cap, ek) || !dn_get_nv4(s, wv, n_kv, k_dim, cap, ev)) return 1;
    return dn_launch_multi(s, eq, q, &ek, k, &ev, v, xq, k_dim, b, cap);
}

int rad_llm_exl3_i8_supported() { return 0; }
int rad_llm_gemm_exl3_i8(void*, const uint8_t*, const float*, float*, int, int, int, int) { return 1; }
int rad_llm_moe_exl3_i8_gu_act_grouped(void*, const uint8_t*, const uint8_t*, const float*, const int*, const int*, const int*, const int*, void*, int, int, int, int, int, int, int, int) { return 1; }
int rad_llm_moe_exl3_i8_dn_grouped(void*, const uint8_t*, const void*, const float*, const int*, const int*, const int*, const int*, float*, int, int, int, int, int, int) { return 1; }
int rad_llm_moe_exl3_i8_fused_grouped(void*, const uint8_t*, const uint8_t*, const uint8_t*, const float*, const float*, const int*, const int*, const int*, const int*, float*, int, int, int, int, int, int, int, int, int) { return 1; }
int rad_llm_shexp_exl3_i8(void*, const uint8_t*, const uint8_t*, const uint8_t*, const float*, float*, int, int, int, int, int, int, int) { return 1; }

}
