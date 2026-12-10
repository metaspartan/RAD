#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cstdint>
#include <cmath>

static __device__ __forceinline__ size_t nv_soa_row_bytes(int k) {
    return (size_t)(k >> 1) + (((size_t)(k >> 4) + 15u) & ~15u);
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
__global__ void cu_moe_gu_act_wmma_nvfp4_k(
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
    constexpr int BN = BN_T * 16;
    constexpr int HBN = BN / 2;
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
    int n_embd, int n_ff, int topk, int fp8_slots)
{
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200 && defined(__CUDA_ARCH_SPECIFIC__)
    constexpr int BN = 128;
    constexpr int HBN = 64;
    constexpr int BN_T = 8;
    int n_tile = blockIdx.x;
    int ai = blockIdx.y;
    int row_base = n_tile * 128;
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

static int nv_sm_major() {
    static int c = -1;
    if (c < 0) { int d = 0, m = 0; c = (cudaGetDevice(&d) == cudaSuccess && cudaDeviceGetAttribute(&m, cudaDevAttrComputeCapabilityMajor, d) == cudaSuccess) ? m : 0; }
    return c;
}
static bool nv_has_sm80() { return nv_sm_major() >= 8; }
static bool nv_has_sm120() { return nv_sm_major() >= 12; }
static int nv_wmma_thr() { static int c = -1; if (c < 0) { const char* e = getenv("RAD_NVFP4_WMMA_THR"); int v = (e && e[0]) ? atoi(e) : (nv_has_sm120() ? 80 : 512); c = (v > 0) ? v : 80; } return c; }
static bool nv_use_atomic_prefill() { static int c = -1; if (c < 0) { const char* e = getenv("RAD_NVFP4_ATOMIC"); c = (e && e[0] == '1') ? 1 : 0; } return c != 0; }
static bool nv_use_bn128() { static int c = -1; if (c < 0) { const char* e = getenv("RAD_NVFP4_BN128"); c = (e && e[0] == '0') ? 0 : 1; } return c != 0; }
static bool nv_use_b16() { static int c = -1; if (c < 0) { const char* e = getenv("RAD_NVFP4_B16"); c = (e && e[0] == '0') ? 0 : 1; } return c != 0; }
static uint8_t* g_nvf4_xq = nullptr; static size_t g_nvf4_xq_cap = 0;
static uint8_t* g_nvf4_xs = nullptr; static size_t g_nvf4_xs_cap = 0;
static uint8_t* g_nvf4_aq = nullptr; static size_t g_nvf4_aq_cap = 0;
static uint8_t* g_nvf4_as = nullptr; static size_t g_nvf4_as_cap = 0;
static bool g_nvf4_act_ready = false;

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

int rad_llm_moe_ep_mask(void* s_v, int* d_itop, float* d_wtop, int total_pairs, int exp_start, int exp_count) {
    cu_moe_ep_mask_k<<<dim3((total_pairs + 255) / 256), dim3(256), 0, (cudaStream_t)s_v>>>(d_itop, d_wtop, total_pairs, exp_start, exp_count);
    return 0;
}

int rad_llm_moe_nvfp4_supported() {
    return 1;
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
                cu_quant_x_to_nvfp4_k<<<dim3(b_tok), dim3(256), 0, s>>>(x_f32, g_nvf4_xq, g_nvf4_xs, k_dim, b_tok);
                xq = g_nvf4_xq; xs = g_nvf4_xs; aq = g_nvf4_aq; as = g_nvf4_as;
                g_nvf4_act_ready = true;
            }
        }
        int b16_lim = (n_exp * 4 > 128) ? (n_exp * 4) : 128;
        if (nv_use_bn128() && total_pairs >= 4096 && nv_has_sm120()) {
            cu_moe_gu_act_wmma_nvfp4_k<8><<<dim3((n_ff + 63) / 64, gy), dim3(256), 0, s>>>(
                w_gate_exps, w_up_exps, s2_gate, s2_up, x_f32, xq, xs,
                d_act_exps, d_exp_offsets, d_exp_pairs, d_n_act,
                reinterpret_cast<__half*>(act_f16), aq, as, n_ff, k_dim, topk, act_kind);
        } else if (nv_use_b16() && nv_has_sm120() && total_pairs <= b16_lim) {
            cu_moe_gu_act_wmma_nvfp4_b16_k<<<dim3((n_ff + 63) / 64, gy), dim3(128), 0, s>>>(
                w_gate_exps, w_up_exps, s2_gate, s2_up, x_f32, xq, xs,
                d_act_exps, d_exp_offsets, d_exp_pairs, d_n_act,
                reinterpret_cast<__half*>(act_f16), aq, as, n_ff, k_dim, topk, act_kind);
        } else {
            cu_moe_gu_act_wmma_nvfp4_k<4><<<dim3((n_ff + 63) / 64, gy), dim3(256), 0, s>>>(
                w_gate_exps, w_up_exps, s2_gate, s2_up, x_f32, xq, xs,
                d_act_exps, d_exp_offsets, d_exp_pairs, d_n_act,
                reinterpret_cast<__half*>(act_f16), aq, as, n_ff, k_dim, topk, act_kind);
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
    g_nvf4_act_ready = false;
    int wmma_thr = nv_wmma_thr();
    bool use_fp8_slots = false;
    if (nv_has_sm80() && total_pairs >= wmma_thr && (n_embd & 63) == 0 && (n_ff & 127) == 0) {
        int b16_lim = (n_exp * 4 > 128) ? (n_exp * 4) : 128;
        if (nv_use_bn128() && total_pairs >= 4096 && nv_has_sm120()) {
            if (use_aq && (n_embd & 127) == 0) {
                use_fp8_slots = (!is_ep && slots_ptr != nullptr && n_embd == 2048 && topk == 8 && rad_cu_moe_slots_can_defer(out_f32) != 0 && nv_use_slots_fp8());
                cu_moe_dn_wmma_nvfp4_n128_k<<<dim3((n_embd + 127) / 128, gy), dim3(256), 0, s>>>(
                    w_down_exps, s2_down, g_nvf4_aq, g_nvf4_as, d_wtop,
                    d_act_exps, d_exp_offsets, d_exp_pairs, d_n_act,
                    slots_ptr, out_f32, n_embd, n_ff, topk, use_fp8_slots ? 1 : 0);
            } else {
                cu_moe_dn_wmma_nvfp4_k<8><<<dim3((n_embd + 63) / 64, gy), dim3(256), 0, s>>>(
                    w_down_exps, s2_down, reinterpret_cast<const __half*>(act_f16),
                    use_aq ? g_nvf4_aq : nullptr, use_aq ? g_nvf4_as : nullptr, d_wtop,
                    d_act_exps, d_exp_offsets, d_exp_pairs, d_n_act,
                    slots_ptr, out_f32, n_embd, n_ff, topk);
            }
        } else if (nv_use_b16() && nv_has_sm120() && use_aq && total_pairs <= b16_lim && (n_embd & 127) == 0) {
            cu_moe_dn_wmma_nvfp4_b16_k<<<dim3((n_embd + 127) / 128, gy), dim3(256), 0, s>>>(
                w_down_exps, s2_down, g_nvf4_aq, g_nvf4_as, d_wtop,
                d_act_exps, d_exp_offsets, d_exp_pairs, d_n_act,
                slots_ptr, out_f32, n_embd, n_ff, topk);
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

int rad_llm_exl3_i8_supported() { return 0; }
int rad_llm_gemm_exl3_i8(void*, const uint8_t*, const float*, float*, int, int, int, int) { return 1; }
int rad_llm_moe_exl3_i8_gu_act_grouped(void*, const uint8_t*, const uint8_t*, const float*, const int*, const int*, const int*, const int*, void*, int, int, int, int, int, int, int, int) { return 1; }
int rad_llm_moe_exl3_i8_dn_grouped(void*, const uint8_t*, const void*, const float*, const int*, const int*, const int*, const int*, float*, int, int, int, int, int, int) { return 1; }
int rad_llm_moe_exl3_i8_fused_grouped(void*, const uint8_t*, const uint8_t*, const uint8_t*, const float*, const float*, const int*, const int*, const int*, const int*, float*, int, int, int, int, int, int, int, int, int) { return 1; }
int rad_llm_shexp_exl3_i8(void*, const uint8_t*, const uint8_t*, const uint8_t*, const float*, float*, int, int, int, int, int, int, int) { return 1; }

}
