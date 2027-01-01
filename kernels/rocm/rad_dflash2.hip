#include "rad_rocm_arch.cuh"
#include <math.h>

__device__ __forceinline__ float df2_bf16_f32(uint16_t b) {
    uint32_t u = ((uint32_t)b) << 16;
    return __uint_as_float(u);
}

__device__ __forceinline__ size_t df2_q4_soa_row_bytes(int nblk) {
    return (size_t)nblk * 16 + (((size_t)nblk * 2 + 15) & ~(size_t)15);
}

__device__ __forceinline__ float df2_warp_sum32(float v) {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v += __shfl_down(v, off, 32);
    }
    return v;
}

extern "C" __global__ void bf16_to_q4_0_k(const uint16_t* __restrict__ src,
                                          uint8_t* __restrict__ dst,
                                          size_t n_rows, int nblk) {
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    size_t total = n_rows * (size_t)nblk;
    if (idx >= total) return;
    size_t row = idx / (size_t)nblk;
    int b = (int)(idx % (size_t)nblk);
    const uint16_t* sp = src + idx * 32;
    size_t rbytes = df2_q4_soa_row_bytes(nblk);
    uint8_t* drow = dst + row * rbytes;
    float vals[32];
    float amax = 0.0f;
#pragma unroll
    for (int j = 0; j < 32; ++j) {
        float v = df2_bf16_f32(sp[j]);
        vals[j] = v;
        amax = fmaxf(amax, fabsf(v));
    }
    float d_out = amax / 7.5f;
    float inv = (d_out > 0.0f) ? (1.0f / d_out) : 0.0f;
    reinterpret_cast<__half*>(drow + (size_t)nblk * 16)[b] = __float2half(d_out);
    uint8_t* qo = drow + (size_t)b * 16;
#pragma unroll
    for (int j = 0; j < 16; ++j) {
        int q0 = max(0, min(15, (int)floorf(vals[j] * inv + 8.5f)));
        int q1 = max(0, min(15, (int)floorf(vals[j + 16] * inv + 8.5f)));
        qo[j] = (uint8_t)(q0 | (q1 << 4));
    }
}

extern "C" __global__ void bf16_to_f32_k(const uint16_t* __restrict__ src,
                                         float* __restrict__ dst,
                                         size_t n) {
    size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) dst[i] = df2_bf16_f32(src[i]);
}

extern "C" __global__ void dflash2_conv_k(const float* __restrict__ hidden,
                                          const float* __restrict__ dynamic,
                                          const float* __restrict__ base_kernel,
                                          float* __restrict__ out,
                                          int n_embd, int block_size,
                                          int group_size, int side) {
    int c = blockIdx.x * blockDim.x + threadIdx.x;
    int bt = blockIdx.y;
    if (c >= n_embd) return;
    int pos_in_blk = bt % block_size;
    int n_groups = n_embd / group_size;
    int g = c / group_size;
    const float* dyn_t = dynamic + (size_t)bt * (size_t)(4 * n_groups) + (size_t)(side * 2 * n_groups);
    const float* base_s = base_kernel + (size_t)(side * 2 * n_embd);
    float w0 = base_s[c] + dyn_t[g];
    float w1 = base_s[n_embd + c] + dyn_t[n_groups + g];
    float v0 = hidden[(size_t)bt * n_embd + c];
    float v1 = (pos_in_blk > 0) ? hidden[(size_t)(bt - 1) * n_embd + c] : 0.0f;
    out[(size_t)bt * n_embd + c] = w0 * v0 + w1 * v1;
}

extern "C" __global__ void dflash2_conv_add_k(const float* __restrict__ hidden,
                                              const float* __restrict__ dynamic,
                                              const float* __restrict__ base_kernel,
                                              float* __restrict__ x_inout,
                                              int n_embd, int block_size,
                                              int group_size, int side) {
    int c = blockIdx.x * blockDim.x + threadIdx.x;
    int bt = blockIdx.y;
    if (c >= n_embd) return;
    int pos_in_blk = bt % block_size;
    int n_groups = n_embd / group_size;
    int g = c / group_size;
    const float* dyn_t = dynamic + (size_t)bt * (size_t)(4 * n_groups) + (size_t)(side * 2 * n_groups);
    const float* base_s = base_kernel + (size_t)(side * 2 * n_embd);
    float w0 = base_s[c] + dyn_t[g];
    float w1 = base_s[n_embd + c] + dyn_t[n_groups + g];
    float v0 = hidden[(size_t)bt * n_embd + c];
    float v1 = (pos_in_blk > 0) ? hidden[(size_t)(bt - 1) * n_embd + c] : 0.0f;
    x_inout[(size_t)bt * n_embd + c] += w0 * v0 + w1 * v1;
}

struct df2_q8_1_blk {
    float d;
    int32_t s;
    int32_t q[8];
};

__device__ __forceinline__ float df2_warp_max32(float v) {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) v = fmaxf(v, __shfl_down(v, off, 32));
    return v;
}

__device__ __forceinline__ int32_t df2_warp_sum32_i(int32_t v) {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) v += __shfl_down(v, off, 32);
    return v;
}

__device__ __forceinline__ int32_t df2_pack4_i8(int8_t a, int8_t b, int8_t c, int8_t d) {
    return ((int32_t)(uint8_t)a) | (((int32_t)(uint8_t)b) << 8) | (((int32_t)(uint8_t)c) << 16) | (((int32_t)(uint8_t)d) << 24);
}

extern "C" __global__ void dspark_swiglu_q8_k(const float* __restrict__ gate,
                                              const float* __restrict__ up,
                                              df2_q8_1_blk* __restrict__ out_q8,
                                              int k) {
    int wid = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int nblk = k >> 5;
    int b = blockIdx.x * 4 + wid;
    if (b >= nblk) return;
    int t = blockIdx.y;
    size_t idx = (size_t)t * k + (b << 5) + lane;
    float g = gate[idx];
    float v = (g / (1.0f + exp2f(-g * 1.4426950408889634f))) * up[idx];
    float amax = __shfl(df2_warp_max32(fabsf(v)), 0, 32);
    float d = amax / 127.0f;
    float inv = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
    int qi = __float2int_rn(v * inv);
    if (qi > 127) qi = 127;
    if (qi < -127) qi = -127;
    int32_t qsum = df2_warp_sum32_i(qi);
    int q1 = __shfl_down(qi, 1, 32);
    int q2 = __shfl_down(qi, 2, 32);
    int q3 = __shfl_down(qi, 3, 32);
    df2_q8_1_blk* dst = out_q8 + (size_t)t * nblk + b;
    if (lane == 0) {
        dst->d = d;
        dst->s = qsum;
    }
    if ((lane & 3) == 0) {
        dst->q[lane >> 2] = df2_pack4_i8((int8_t)qi, (int8_t)q1, (int8_t)q2, (int8_t)q3);
    }
}

extern "C" __global__ void dflash2_topk16_k(const float* __restrict__ logits,
                                            int* __restrict__ cand_ids,
                                            float* __restrict__ cand_vals,
                                            int vocab_padded, int vocab_unpadded) {
    int row = blockIdx.x;
    int tid = threadIdx.x;
    const float* row_p = logits + (size_t)row * vocab_padded;

    float best_v[16];
    int best_i[16];
#pragma unroll
    for (int k = 0; k < 16; ++k) {
        best_v[k] = -1e30f;
        best_i[k] = 0;
    }
    for (int i = tid; i < vocab_unpadded; i += 256) {
        float v = row_p[i];
        if (v > best_v[15]) {
            int pos = 15;
            while (pos > 0 && v > best_v[pos - 1]) {
                best_v[pos] = best_v[pos - 1];
                best_i[pos] = best_i[pos - 1];
                --pos;
            }
            best_v[pos] = v;
            best_i[pos] = i;
        }
    }

    __shared__ float sm_v[256 * 16];
    __shared__ int sm_i[256 * 16];
#pragma unroll
    for (int k = 0; k < 16; ++k) {
        sm_v[tid * 16 + k] = best_v[k];
        sm_i[tid * 16 + k] = best_i[k];
    }
    __syncthreads();

    for (int stride = 128; stride > 0; stride >>= 1) {
        if (tid < stride) {
            float mv[16];
            int mi[16];
            int a = tid * 16;
            int b = (tid + stride) * 16;
            int pa = 0, pb = 0;
#pragma unroll
            for (int k = 0; k < 16; ++k) {
                if (sm_v[a + pa] >= sm_v[b + pb]) {
                    mv[k] = sm_v[a + pa];
                    mi[k] = sm_i[a + pa];
                    ++pa;
                } else {
                    mv[k] = sm_v[b + pb];
                    mi[k] = sm_i[b + pb];
                    ++pb;
                }
            }
#pragma unroll
            for (int k = 0; k < 16; ++k) {
                sm_v[a + k] = mv[k];
                sm_i[a + k] = mi[k];
            }
        }
        __syncthreads();
    }

    if (tid < 16) {
        cand_ids[row * 16 + tid] = sm_i[tid];
        cand_vals[row * 16 + tid] = sm_v[tid];
    }
}

extern "C" __global__ void dflash2_select_path_k(const int* __restrict__ cand_ids,
                                                 const float* __restrict__ cand_vals,
                                                 const float* __restrict__ h_proj,
                                                 const uint16_t* __restrict__ pred_cb,
                                                 const uint16_t* __restrict__ succ_cb,
                                                 int* __restrict__ d_draft_toks,
                                                 int* __restrict__ d_best_b,
                                                 int K_len, int rank, float softcap, float evict_alpha) {
    int tid = threadIdx.x;
    int u = blockIdx.x;
    int* out_toks = d_draft_toks + u * K_len;
    const int* cids = cand_ids + u * (K_len - 1) * 16;
    const float* cvals = cand_vals + u * (K_len - 1) * 16;
    const float* hp_base = h_proj + (size_t)u * (K_len - 1) * rank;

    __shared__ float cond_s[256];
    __shared__ float scores_s[16];
    __shared__ int prev_tok;
    __shared__ float p_cum;
    __shared__ float e_emit;
    __shared__ float e2;
    __shared__ float e3;
    __shared__ float e4;
    __shared__ float e6;
    __shared__ float e8;
    __shared__ float e12;

    if (tid == 0) {
        prev_tok = out_toks[0];
        p_cum = 1.0f;
        e_emit = 1.0f;
        e2 = 1.0f;
        e3 = 1.0f;
        e4 = 1.0f;
        e6 = 1.0f;
        e8 = 1.0f;
        e12 = 1.0f;
    }
    __syncthreads();

    for (int slot = 1; slot < K_len; ++slot) {
        int pt = prev_tok;
        const float* hp = hp_base + (size_t)(slot - 1) * rank;
        const uint16_t* pb = pred_cb + (size_t)pt * rank;
        if (tid < rank) {
            cond_s[tid] = df2_bf16_f32(pb[tid]) * hp[tid];
        }
        __syncthreads();

        int cand_idx = tid >> 4;
        int lane16 = tid & 15;
        int cid = cids[(slot - 1) * 16 + cand_idx];
        const uint16_t* sb = succ_cb + (size_t)cid * rank;
        float dot = 0.0f;
        if ((rank & 3) == 0) {
            const uint2* sb2 = reinterpret_cast<const uint2*>(sb);
            const float4* cs4 = reinterpret_cast<const float4*>(cond_s);
            int rank4 = rank >> 2;
            for (int r4 = lane16; r4 < rank4; r4 += 16) {
                uint2 w = sb2[r4];
                float4 c = cs4[r4];
                dot = fmaf(df2_bf16_f32((uint16_t)(w.x & 0xFFFFu)), c.x, dot);
                dot = fmaf(df2_bf16_f32((uint16_t)(w.x >> 16)), c.y, dot);
                dot = fmaf(df2_bf16_f32((uint16_t)(w.y & 0xFFFFu)), c.z, dot);
                dot = fmaf(df2_bf16_f32((uint16_t)(w.y >> 16)), c.w, dot);
            }
        } else {
            for (int r = lane16; r < rank; r += 16) {
                dot = fmaf(df2_bf16_f32(sb[r]), cond_s[r], dot);
            }
        }
#pragma unroll
        for (int off = 8; off > 0; off >>= 1) {
            dot += __shfl_down(dot, off, 16);
        }
        if (lane16 == 0) {
            float sc = cvals[(slot - 1) * 16 + cand_idx] + dot;
            if (softcap > 0.0f) sc = softcap * tanhf(sc / softcap);
            scores_s[cand_idx] = sc;
        }
        __syncthreads();

        if (tid < 16) {
            float my_s = scores_s[tid];
            float bv = my_s;
            int bi = tid;
#pragma unroll
            for (int off = 8; off > 0; off >>= 1) {
                float ov = __shfl_down(bv, off, 16);
                int oi = __shfl_down(bi, off, 16);
                if (ov > bv || (ov == bv && oi < bi)) {
                    bv = ov;
                    bi = oi;
                }
            }
            float max_s = __shfl(bv, 0, 16);
            float se = exp2f((my_s - max_s) * 1.4426950408889634f);
#pragma unroll
            for (int off = 8; off > 0; off >>= 1) {
                se += __shfl_down(se, off, 16);
            }
            if (tid == 0) {
                int chosen = cids[(slot - 1) * 16 + bi];
                out_toks[slot] = chosen;
                prev_tok = chosen;
                if (d_best_b && evict_alpha > 0.0f) {
                    float eff_a = (evict_alpha > 1.0f) ? (evict_alpha - 1.0f) : evict_alpha;
                    float p_slot = fminf(1.0f, (1.0f / fmaxf(se, 1.0f)) * eff_a);
                    p_cum *= p_slot;
                    e_emit += p_cum;
                    if (slot == 1) e2 = e_emit;
                    if (slot == 2) e3 = e_emit;
                    if (slot == 3) e4 = e_emit;
                    if (slot == 5) e6 = e_emit;
                    if (slot == 7) e8 = e_emit;
                    if (slot == 11) e12 = e_emit;
                }
            }
        }
        __syncthreads();
    }

    if (tid == 0 && d_best_b) {
        int best_b = K_len;
        if (evict_alpha > 0.0f && K_len == 8) {
            bool moe_c = (evict_alpha > 1.0f);
            float r2 = e2 / (moe_c ? 11.2f : 12.6f);
            float r3 = e3 / (moe_c ? 11.5f : 14.0f);
            float r4 = e4 / (moe_c ? 11.8f : 15.2f);
            float r6 = e6 / (moe_c ? 12.2f : 18.0f);
            float r8 = e_emit / (moe_c ? 12.5f : 20.4f);
            float br = r2;
            best_b = 2;
            if (r3 > br) { br = r3; best_b = 3; }
            if (r4 > br) { br = r4; best_b = 4; }
            if (r6 > br) { br = r6; best_b = 6; }
            if (r8 > br) { best_b = 8; }
        } else if (evict_alpha > 0.0f && K_len == 16) {
            float r2 = e2 / 33.5f;
            float r3 = e3 / 35.6f;
            float r4 = e4 / 38.0f;
            float r6 = e6 / 41.5f;
            float r8 = e8 / 46.0f;
            float r12 = e12 / 56.5f;
            float r16 = e_emit / 62.5f;
            float br = r2;
            best_b = 2;
            if (r3 > br) { br = r3; best_b = 3; }
            if (r4 > br) { br = r4; best_b = 4; }
            if (r6 > br) { br = r6; best_b = 6; }
            if (r8 > br) { br = r8; best_b = 8; }
            if (r12 > br) { br = r12; best_b = 12; }
            if (r16 > br) { best_b = 16; }
        }
        d_best_b[u] = best_b;
    }
}

extern "C" __global__ void bf16_to_q8_0_k(const uint16_t* __restrict__ src,
                                          uint8_t* __restrict__ dst,
                                          size_t n_rows, int nblk) {
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    size_t total = n_rows * (size_t)nblk;
    if (idx >= total) return;
    const uint16_t* sp = src + idx * 32;
    uint8_t* dp = dst + idx * 34;
    float vals[32];
    float amax = 0.0f;
#pragma unroll
    for (int j = 0; j < 32; ++j) {
        float v = df2_bf16_f32(sp[j]);
        vals[j] = v;
        amax = fmaxf(amax, fabsf(v));
    }
    float d = amax / 127.0f;
    float inv = (d > 0.0f) ? (1.0f / d) : 0.0f;
    __half dh = __float2half(d);
    memcpy(dp, &dh, 2);
#pragma unroll
    for (int j = 0; j < 32; ++j) {
        int q = max(-127, min(127, __float2int_rn(vals[j] * inv)));
        dp[2 + j] = (uint8_t)(int8_t)q;
    }
}

extern "C" __global__ void bf16_to_q8_soa_k(const uint16_t* __restrict__ src,
                                            uint8_t* __restrict__ dst,
                                            size_t n_rows, int nblk) {
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    size_t total = n_rows * (size_t)nblk;
    if (idx >= total) return;
    size_t row = idx / (size_t)nblk;
    int b = (int)(idx % (size_t)nblk);
    const uint16_t* sp = src + idx * 32;
    size_t rbytes = (size_t)nblk * 32 + (((size_t)nblk * 2 + 15) & ~(size_t)15);
    uint8_t* drow = dst + row * rbytes;
    float vals[32];
    float amax = 0.0f;
#pragma unroll
    for (int j = 0; j < 32; ++j) {
        float v = df2_bf16_f32(sp[j]);
        vals[j] = v;
        amax = fmaxf(amax, fabsf(v));
    }
    float d = amax / 127.0f;
    float inv = (d > 0.0f) ? (1.0f / d) : 0.0f;
    reinterpret_cast<__half*>(drow + (size_t)nblk * 32)[b] = __float2half(d);
    uint8_t* qo = drow + (size_t)b * 32;
#pragma unroll
    for (int j = 0; j < 32; ++j) {
        int q = max(-127, min(127, __float2int_rn(vals[j] * inv)));
        qo[j] = (uint8_t)(int8_t)q;
    }
}

extern "C" int rad_bf16_to_q8_soa(hipStream_t s, const uint16_t* src, uint8_t* dst, size_t n_rows, int nblk) {
    size_t total = n_rows * (size_t)nblk;
    bf16_to_q8_soa_k<<<dim3((unsigned int)((total + 255) / 256)), dim3(256), 0, s>>>(src, dst, n_rows, nblk);
    return 0;
}

extern "C" int rad_bf16_to_q8_0(hipStream_t s, const uint16_t* src, uint8_t* dst, size_t n_rows, int nblk) {
    size_t total = n_rows * (size_t)nblk;
    bf16_to_q8_0_k<<<dim3((unsigned int)((total + 255) / 256)), dim3(256), 0, s>>>(src, dst, n_rows, nblk);
    return 0;
}

extern "C" int rad_bf16_to_q4_0(hipStream_t s, const uint16_t* src, uint8_t* dst, size_t n_rows, int nblk) {
    size_t total = n_rows * (size_t)nblk;
    bf16_to_q4_0_k<<<dim3((unsigned int)((total + 255) / 256)), dim3(256), 0, s>>>(src, dst, n_rows, nblk);
    return 0;
}

extern "C" int rad_bf16_to_f32(hipStream_t s, const uint16_t* src, float* dst, size_t n) {
    bf16_to_f32_k<<<dim3((unsigned int)((n + 255) / 256)), dim3(256), 0, s>>>(src, dst, n);
    return 0;
}

extern "C" int rad_dflash2_conv(hipStream_t s, const float* hidden, const float* dynamic, const float* base_kernel, float* out, int n_embd, int block_size, int group_size, int side, int n_tokens) {
    dflash2_conv_k<<<dim3((n_embd + 255) / 256, n_tokens), dim3(256), 0, s>>>(hidden, dynamic, base_kernel, out, n_embd, block_size, group_size, side);
    return 0;
}

__device__ float g_df2_topk_v[256 * 16 * 16];
__device__ int g_df2_topk_i[256 * 16 * 16];

extern "C" __global__ void dflash2_topk16_part_k(const float* __restrict__ logits,
                                                 int* __restrict__ part_ids,
                                                 float* __restrict__ part_vals,
                                                 int vocab_padded, int vocab_unpadded, int n_chunks) {
    int row = blockIdx.x;
    int ch = blockIdx.y;
    int tid = threadIdx.x;
    int chunk_sz = (((vocab_unpadded + n_chunks - 1) / n_chunks) + 3) & ~3;
    int i_beg = ch * chunk_sz;
    int i_end = min(vocab_unpadded, i_beg + chunk_sz);
    const float* row_p = logits + (size_t)row * vocab_padded;

    float best_v[16];
    int best_i[16];
#pragma unroll
    for (int k = 0; k < 16; ++k) {
        best_v[k] = -1e30f;
        best_i[k] = 0;
    }
    float thresh = -1e30f;
    auto insert_cand = [&](float v, int idx) {
        float cv = v;
        int ci = idx;
#pragma unroll
        for (int k = 0; k < 16; ++k) {
            if (cv > best_v[k]) {
                float tv = best_v[k];
                int ti = best_i[k];
                best_v[k] = cv;
                best_i[k] = ci;
                cv = tv;
                ci = ti;
            }
        }
        thresh = best_v[15];
    };
    int i_end4 = i_end & ~3;
    const float4* row_p4 = reinterpret_cast<const float4*>(row_p);
    for (int i = i_beg + tid * 4; i < i_end4; i += 512) {
        float4 v4 = row_p4[i >> 2];
        if (v4.x > thresh) insert_cand(v4.x, i);
        if (v4.y > thresh) insert_cand(v4.y, i + 1);
        if (v4.z > thresh) insert_cand(v4.z, i + 2);
        if (v4.w > thresh) insert_cand(v4.w, i + 3);
    }
    for (int i = i_end4 + tid; i < i_end; i += 128) {
        float v = row_p[i];
        if (v > thresh) insert_cand(v, i);
    }

    __shared__ float sm_v[128 * 16];
    __shared__ int sm_i[128 * 16];
#pragma unroll
    for (int k = 0; k < 16; ++k) {
        sm_v[tid * 16 + k] = best_v[k];
        sm_i[tid * 16 + k] = best_i[k];
    }
    __syncthreads();

    for (int stride = 64; stride > 0; stride >>= 1) {
        if (tid < stride) {
            float mv[16];
            int mi[16];
            int a = tid * 16;
            int b = (tid + stride) * 16;
            int pa = 0, pb = 0;
#pragma unroll
            for (int k = 0; k < 16; ++k) {
                if (sm_v[a + pa] >= sm_v[b + pb]) {
                    mv[k] = sm_v[a + pa];
                    mi[k] = sm_i[a + pa];
                    ++pa;
                } else {
                    mv[k] = sm_v[b + pb];
                    mi[k] = sm_i[b + pb];
                    ++pb;
                }
            }
#pragma unroll
            for (int k = 0; k < 16; ++k) {
                sm_v[a + k] = mv[k];
                sm_i[a + k] = mi[k];
            }
        }
        __syncthreads();
    }

    if (tid < 16) {
        int out_off = (row * n_chunks + ch) * 16 + tid;
        part_ids[out_off] = sm_i[tid];
        part_vals[out_off] = sm_v[tid];
    }
}

extern "C" __global__ void dflash2_topk16_merge_k(const int* __restrict__ part_ids,
                                                  const float* __restrict__ part_vals,
                                                  int* __restrict__ cand_ids,
                                                  float* __restrict__ cand_vals,
                                                  int n_chunks) {
    int row = blockIdx.x;
    int tid = threadIdx.x;
    __shared__ float sm_v[16 * 16];
    __shared__ int sm_i[16 * 16];
    if (tid < n_chunks * 16) {
        int src_off = row * n_chunks * 16 + tid;
        sm_v[tid] = part_vals[src_off];
        sm_i[tid] = part_ids[src_off];
    }
    __syncthreads();
    for (int stride = n_chunks >> 1; stride > 0; stride >>= 1) {
        if (tid < stride) {
            float mv[16];
            int mi[16];
            int a = tid * 16;
            int b = (tid + stride) * 16;
            int pa = 0, pb = 0;
#pragma unroll
            for (int k = 0; k < 16; ++k) {
                if (sm_v[a + pa] >= sm_v[b + pb]) {
                    mv[k] = sm_v[a + pa];
                    mi[k] = sm_i[a + pa];
                    ++pa;
                } else {
                    mv[k] = sm_v[b + pb];
                    mi[k] = sm_i[b + pb];
                    ++pb;
                }
            }
#pragma unroll
            for (int k = 0; k < 16; ++k) {
                sm_v[a + k] = mv[k];
                sm_i[a + k] = mi[k];
            }
        }
        __syncthreads();
    }
    if (tid < 16) {
        cand_ids[row * 16 + tid] = sm_i[tid];
        cand_vals[row * 16 + tid] = sm_v[tid];
    }
}

extern "C" __global__ void dflash2_conv_q8_k(const float* __restrict__ hidden,
                                             const float* __restrict__ dynamic,
                                             const float* __restrict__ base_kernel,
                                             df2_q8_1_blk* __restrict__ out_q8,
                                             int n_embd, int block_size,
                                             int group_size, int side) {
    int wid = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int nblk = n_embd >> 5;
    int b = blockIdx.x * 4 + wid;
    if (b >= nblk) return;
    int bt = blockIdx.y;
    int c = (b << 5) + lane;
    int pos_in_blk = bt % block_size;
    int n_groups = n_embd / group_size;
    int g = c / group_size;
    const float* dyn_t = dynamic + (size_t)bt * (size_t)(4 * n_groups) + (size_t)(side * 2 * n_groups);
    const float* base_s = base_kernel + (size_t)(side * 2 * n_embd);
    float w0 = base_s[c] + dyn_t[g];
    float w1 = base_s[n_embd + c] + dyn_t[n_groups + g];
    float v0 = hidden[(size_t)bt * n_embd + c];
    float v1 = (pos_in_blk > 0) ? hidden[(size_t)(bt - 1) * n_embd + c] : 0.0f;
    float v = w0 * v0 + w1 * v1;
    float amax = __shfl(df2_warp_max32(fabsf(v)), 0, 32);
    float d = amax / 127.0f;
    float inv = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
    int qi = __float2int_rn(v * inv);
    if (qi > 127) qi = 127;
    if (qi < -127) qi = -127;
    int32_t qsum = df2_warp_sum32_i(qi);
    int q1 = __shfl_down(qi, 1, 32);
    int q2 = __shfl_down(qi, 2, 32);
    int q3 = __shfl_down(qi, 3, 32);
    df2_q8_1_blk* dst = out_q8 + (size_t)bt * nblk + b;
    if (lane == 0) {
        dst->d = d;
        dst->s = qsum;
    }
    if ((lane & 3) == 0) {
        dst->q[lane >> 2] = df2_pack4_i8((int8_t)qi, (int8_t)q1, (int8_t)q2, (int8_t)q3);
    }
}

extern "C" __global__ void dflash2_rmsnorm_q8_k(const float* __restrict__ x,
                                                const float* __restrict__ w,
                                                float* __restrict__ y_f32,
                                                df2_q8_1_blk* __restrict__ y_q8,
                                                int n_embd, float eps) {
    int bt = blockIdx.x;
    int tid = threadIdx.x;
    int wid = tid >> 5;
    int lane = tid & 31;
    const float* xr = x + (size_t)bt * n_embd;
    float ss = 0.0f;
    const float4* xr4 = reinterpret_cast<const float4*>(xr);
    int n4 = n_embd >> 2;
    for (int i = tid; i < n4; i += 256) {
        float4 v = xr4[i];
        ss = fmaf(v.x, v.x, fmaf(v.y, v.y, fmaf(v.z, v.z, fmaf(v.w, v.w, ss))));
    }
    ss = df2_warp_sum32(ss);
    __shared__ float sm_ss[8];
    if (lane == 0) sm_ss[wid] = ss;
    __syncthreads();
    if (tid == 0) {
        float tot = 0.0f;
        for (int i = 0; i < 8; ++i) tot += sm_ss[i];
        sm_ss[0] = rsqrtf(tot / (float)n_embd + eps);
    }
    __syncthreads();
    float inv_rms = sm_ss[0];
    int nblk = n_embd >> 5;
    float* yr = y_f32 ? (y_f32 + (size_t)bt * n_embd) : nullptr;
    for (int b = wid; b < nblk; b += 8) {
        int c = (b << 5) + lane;
        float v = xr[c] * inv_rms * w[c];
        if (yr) yr[c] = v;
        float amax = __shfl(df2_warp_max32(fabsf(v)), 0, 32);
        float d = amax / 127.0f;
        float inv = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
        int qi = __float2int_rn(v * inv);
        if (qi > 127) qi = 127;
        if (qi < -127) qi = -127;
        int32_t qsum = df2_warp_sum32_i(qi);
        int q1 = __shfl_down(qi, 1, 32);
        int q2 = __shfl_down(qi, 2, 32);
        int q3 = __shfl_down(qi, 3, 32);
        df2_q8_1_blk* dst = y_q8 + (size_t)bt * nblk + b;
        if (lane == 0) {
            dst->d = d;
            dst->s = qsum;
        }
        if ((lane & 3) == 0) {
            dst->q[lane >> 2] = df2_pack4_i8((int8_t)qi, (int8_t)q1, (int8_t)q2, (int8_t)q3);
        }
    }
}

extern "C" int rad_dflash2_topk16(hipStream_t s, const float* logits, int* cand_ids, float* cand_vals, int vocab_padded, int vocab_unpadded, int n_rows) {
    if (n_rows <= 256) {
        int n_chunks = 16;
        int* pids = nullptr;
        float* pvals = nullptr;
        (void)hipGetSymbolAddress((void**)&pids, HIP_SYMBOL(g_df2_topk_i));
        (void)hipGetSymbolAddress((void**)&pvals, HIP_SYMBOL(g_df2_topk_v));
        dflash2_topk16_part_k<<<dim3(n_rows, n_chunks), dim3(128), 0, s>>>(logits, pids, pvals, vocab_padded, vocab_unpadded, n_chunks);
        dflash2_topk16_merge_k<<<dim3(n_rows), dim3(256), 0, s>>>(pids, pvals, cand_ids, cand_vals, n_chunks);
        return 0;
    }
    dflash2_topk16_k<<<dim3(n_rows), dim3(256), 0, s>>>(logits, cand_ids, cand_vals, vocab_padded, vocab_unpadded);
    return 0;
}

extern "C" int rad_dflash2_conv_q8(hipStream_t s, const float* hidden, const float* dynamic, const float* base_kernel, void* out_q8, int n_embd, int block_size, int group_size, int side, int n_tokens) {
    int nblk = n_embd >> 5;
    dflash2_conv_q8_k<<<dim3((nblk + 3) / 4, n_tokens), dim3(128), 0, s>>>(hidden, dynamic, base_kernel, (df2_q8_1_blk*)out_q8, n_embd, block_size, group_size, side);
    return 0;
}

extern "C" int rad_dflash2_rmsnorm_q8(hipStream_t s, const float* x, const float* w, float* y_f32, void* y_q8, int n_embd, int n_tokens, float eps) {
    dflash2_rmsnorm_q8_k<<<dim3(n_tokens), dim3(256), 0, s>>>(x, w, y_f32, (df2_q8_1_blk*)y_q8, n_embd, eps);
    return 0;
}

extern "C" __global__ void dflash2_rmsnorm_q8_pred_multi_k(const float* __restrict__ x,
                                                           const float* __restrict__ w,
                                                           float* __restrict__ y_f32,
                                                           df2_q8_1_blk* __restrict__ y_q8,
                                                           int n_embd, int k_len, float eps) {
    int bt = blockIdx.x;
    int pred_per_u = k_len - 1;
    int u = bt / pred_per_u;
    int j = bt - u * pred_per_u;
    int src_row = u * k_len + 1 + j;
    int tid = threadIdx.x;
    int wid = tid >> 5;
    int lane = tid & 31;
    const float* xr = x + (size_t)src_row * n_embd;
    const float4* xr4 = reinterpret_cast<const float4*>(xr);
    int n4 = n_embd >> 2;
    float ss = 0.0f;
    for (int i = tid; i < n4; i += 256) {
        float4 v = xr4[i];
        ss = fmaf(v.x, v.x, fmaf(v.y, v.y, fmaf(v.z, v.z, fmaf(v.w, v.w, ss))));
    }
    ss = df2_warp_sum32(ss);
    __shared__ float sm_ss[8];
    if (lane == 0) sm_ss[wid] = ss;
    __syncthreads();
    if (tid == 0) {
        float tot = 0.0f;
        for (int i = 0; i < 8; ++i) tot += sm_ss[i];
        sm_ss[0] = rsqrtf(tot / (float)n_embd + eps);
    }
    __syncthreads();
    float inv_rms = sm_ss[0];
    int nblk = n_embd >> 5;
    float* yr = y_f32 + (size_t)bt * n_embd;
    for (int b = wid; b < nblk; b += 8) {
        int c = (b << 5) + lane;
        float v = xr[c] * inv_rms * w[c];
        yr[c] = v;
        float amax = __shfl(df2_warp_max32(fabsf(v)), 0, 32);
        float d = amax / 127.0f;
        float inv = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
        int qi = __float2int_rn(v * inv);
        if (qi > 127) qi = 127;
        if (qi < -127) qi = -127;
        int32_t qsum = df2_warp_sum32_i(qi);
        int q1 = __shfl_down(qi, 1, 32);
        int q2 = __shfl_down(qi, 2, 32);
        int q3 = __shfl_down(qi, 3, 32);
        df2_q8_1_blk* dst = y_q8 + (size_t)bt * nblk + b;
        if (lane == 0) {
            dst->d = d;
            dst->s = qsum;
        }
        if ((lane & 3) == 0) {
            dst->q[lane >> 2] = df2_pack4_i8((int8_t)qi, (int8_t)q1, (int8_t)q2, (int8_t)q3);
        }
    }
}

extern "C" int rad_dflash2_rmsnorm_q8_pred_multi(hipStream_t s, const float* x, const float* w, float* y_f32, void* y_q8, int n_embd, int n_users, int k_len, float eps) {
    int n_pred = n_users * (k_len - 1);
    dflash2_rmsnorm_q8_pred_multi_k<<<dim3(n_pred), dim3(256), 0, s>>>(x, w, y_f32, (df2_q8_1_blk*)y_q8, n_embd, k_len, eps);
    return 0;
}

extern "C" __global__ void gather_dspark_feats_batch_k(const float* __restrict__ bsc_feats,
                                                       float* __restrict__ dst,
                                                       int start_tok, int max_batch,
                                                       int n_embd, int n_tok) {
    int c = blockIdx.x * blockDim.x + threadIdx.x;
    int t = blockIdx.y;
    if (c >= n_embd || t >= n_tok) return;
    int src_tok = start_tok + t;
    float* dp = dst + (size_t)t * (4 * n_embd);
#pragma unroll
    for (int f = 0; f < 4; ++f) {
        dp[(size_t)f * n_embd + c] = bsc_feats[((size_t)f * max_batch + src_tok) * n_embd + c];
    }
}

extern "C" __global__ void dflash2_rope_norm_ctx_batch_k(const float* __restrict__ K_in,
                                                         const float* __restrict__ V_in,
                                                         const float* __restrict__ k_norm_w,
                                                         __half* __restrict__ kc,
                                                         __half* __restrict__ vc,
                                                         int pos0, int max_ctx,
                                                         int n_head_kv, int dh,
                                                         float freq_base, int is_swa) {
    int h = blockIdx.x;
    int t = blockIdx.y;
    int lane = threadIdx.x;
    int pos = pos0 + t;
    int slot = is_swa ? (pos % max_ctx) : pos;
    int kv_dim = n_head_kv * dh;
    const float* kh = K_in + (size_t)t * kv_dim + h * dh;
    const float* vh = V_in + (size_t)t * kv_dim + h * dh;
    __half* kd = kc + ((size_t)h * max_ctx + slot) * dh;
    __half* vd = vc + ((size_t)h * max_ctx + slot) * dh;
    float kv[4];
    float ss = 0.0f;
#pragma unroll
    for (int p = 0; p < 4; ++p) {
        int d = lane + p * 32;
        kv[p] = kh[d];
        ss += kv[p] * kv[p];
        vd[d] = __float2half(vh[d]);
    }
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        ss += __shfl_xor(ss, off, 32);
    }
    float inv = rsqrtf(ss / (float)dh + 1e-6f);
#pragma unroll
    for (int p = 0; p < 4; ++p) {
        int d = lane + p * 32;
        kv[p] = kv[p] * inv * k_norm_w[d];
    }
    int half_dh = dh >> 1;
    float log2_fb = log2f(freq_base);
#pragma unroll
    for (int p = 0; p < 2; ++p) {
        int d = lane + p * 32;
        float freq = exp2f((-2.0f * (float)d / (float)dh) * log2_fb);
        float ang = (float)pos * freq;
        float sa, ca;
        sincosf(ang, &sa, &ca);
        float x0 = kv[p];
        float x1 = kv[p + 2];
        kd[d] = __float2half(x0 * ca - x1 * sa);
        kd[d + half_dh] = __float2half(x0 * sa + x1 * ca);
    }
}

extern "C" int rad_gather_dspark_feats_batch(hipStream_t s, const float* bsc_feats, float* dst, int start_tok, int max_batch, int n_embd, int n_tok) {
    gather_dspark_feats_batch_k<<<dim3((n_embd + 255) / 256, n_tok), dim3(256), 0, s>>>(bsc_feats, dst, start_tok, max_batch, n_embd, n_tok);
    return 0;
}

extern "C" int rad_dflash2_rope_norm_ctx_batch(hipStream_t s, const float* k_in, const float* v_in, const float* k_norm_w, __half* kc, __half* vc, int pos0, int max_ctx, int n_head_kv, int dh, float freq_base, int is_swa, int n_tok) {
    dflash2_rope_norm_ctx_batch_k<<<dim3(n_head_kv, n_tok), dim3(32), 0, s>>>(k_in, v_in, k_norm_w, kc, vc, pos0, max_ctx, n_head_kv, dh, freq_base, is_swa);
    return 0;
}

extern "C" __global__ void dflash2_rope_norm_ctx_batch_dpos_k(const float* __restrict__ K_in,
                                                              const float* __restrict__ V_in,
                                                              const float* __restrict__ k_norm_w,
                                                              __half* __restrict__ kc,
                                                              __half* __restrict__ vc,
                                                              const int* __restrict__ d_pos0, int max_ctx,
                                                              int n_head_kv, int dh,
                                                              float freq_base, int is_swa) {
    int h = blockIdx.x;
    int t = blockIdx.y;
    int lane = threadIdx.x;
    int pos = d_pos0[0] + t;
    int slot = is_swa ? (pos % max_ctx) : pos;
    int kv_dim = n_head_kv * dh;
    const float* kh = K_in + (size_t)t * kv_dim + h * dh;
    const float* vh = V_in + (size_t)t * kv_dim + h * dh;
    __half* kd = kc + ((size_t)h * max_ctx + slot) * dh;
    __half* vd = vc + ((size_t)h * max_ctx + slot) * dh;
    float kv[4];
    float ss = 0.0f;
#pragma unroll
    for (int p = 0; p < 4; ++p) {
        int d = lane + p * 32;
        kv[p] = kh[d];
        ss += kv[p] * kv[p];
        vd[d] = __float2half(vh[d]);
    }
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        ss += __shfl_xor(ss, off, 32);
    }
    float inv = rsqrtf(ss / (float)dh + 1e-6f);
#pragma unroll
    for (int p = 0; p < 4; ++p) {
        int d = lane + p * 32;
        kv[p] = kv[p] * inv * k_norm_w[d];
    }
    int half_dh = dh >> 1;
    float log2_fb = log2f(freq_base);
#pragma unroll
    for (int p = 0; p < 2; ++p) {
        int d = lane + p * 32;
        float freq = exp2f((-2.0f * (float)d / (float)dh) * log2_fb);
        float ang = (float)pos * freq;
        float sa, ca;
        sincosf(ang, &sa, &ca);
        float x0 = kv[p];
        float x1 = kv[p + 2];
        kd[d] = __float2half(x0 * ca - x1 * sa);
        kd[d + half_dh] = __float2half(x0 * sa + x1 * ca);
    }
}

extern "C" int rad_dflash2_rope_norm_ctx_batch_dpos(hipStream_t s, const float* k_in, const float* v_in, const float* k_norm_w, __half* kc, __half* vc, const int* d_pos0, int max_ctx, int n_head_kv, int dh, float freq_base, int is_swa, int n_tok) {
    dflash2_rope_norm_ctx_batch_dpos_k<<<dim3(n_head_kv, n_tok), dim3(32), 0, s>>>(k_in, v_in, k_norm_w, kc, vc, d_pos0, max_ctx, n_head_kv, dh, freq_base, is_swa);
    return 0;
}

extern "C" __global__ void gather_dspark_feats_tree_k(const float* __restrict__ bsc_feats, float* __restrict__ dst, const int* __restrict__ d_path, int max_batch, int n_embd) {
    int j = blockIdx.x * blockDim.x + threadIdx.x;
    int t = blockIdx.y;
    if (j >= n_embd) return;
    int tok_idx = d_path[t];
    for (int f = 0; f < 4; ++f) {
        dst[((size_t)t * 4 + f) * n_embd + j] = bsc_feats[((size_t)f * max_batch + tok_idx) * n_embd + j];
    }
}

extern "C" int rad_gather_dspark_feats_tree(hipStream_t s, const float* bsc_feats, float* dst, const int* d_path, int max_batch, int n_embd, int n_tok) {
    gather_dspark_feats_tree_k<<<dim3((n_embd + 255) / 256, n_tok), dim3(256), 0, s>>>(bsc_feats, dst, d_path, max_batch, n_embd);
    return 0;
}

extern "C" __global__ void dflash2_rope_norm_ctx_multi_k(const float* __restrict__ K_in,
                                                         const float* __restrict__ V_in,
                                                         const float* __restrict__ k_norm_w,
                                                         __half* __restrict__ kc_pool,
                                                         __half* __restrict__ vc_pool,
                                                         const int* __restrict__ d_seq,
                                                         const int* __restrict__ d_pos, int max_ctx,
                                                         int n_head_kv, int dh,
                                                         float freq_base, int is_swa) {
    int h = blockIdx.x;
    int t = blockIdx.y;
    int lane = threadIdx.x;
    int seq = d_seq[t];
    int pos = d_pos[t];
    int slot = is_swa ? (pos % max_ctx) : pos;
    int kv_dim = n_head_kv * dh;
    const float* kh = K_in + (size_t)t * kv_dim + h * dh;
    const float* vh = V_in + (size_t)t * kv_dim + h * dh;
    size_t seq_off = (size_t)seq * n_head_kv * max_ctx;
    __half* kd = kc_pool + (seq_off + (size_t)h * max_ctx + slot) * dh;
    __half* vd = vc_pool + (seq_off + (size_t)h * max_ctx + slot) * dh;
    float kv[4];
    float ss = 0.0f;
#pragma unroll
    for (int p = 0; p < 4; ++p) {
        int d = lane + p * 32;
        kv[p] = kh[d];
        ss += kv[p] * kv[p];
        vd[d] = __float2half(vh[d]);
    }
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        ss += __shfl_xor(ss, off, 32);
    }
    float inv = rsqrtf(ss / (float)dh + 1e-6f);
#pragma unroll
    for (int p = 0; p < 4; ++p) {
        int d = lane + p * 32;
        kv[p] = kv[p] * inv * k_norm_w[d];
    }
    int half_dh = dh >> 1;
    float log2_fb = log2f(freq_base);
#pragma unroll
    for (int p = 0; p < 2; ++p) {
        int d = lane + p * 32;
        float freq = exp2f((-2.0f * (float)d / (float)dh) * log2_fb);
        float ang = (float)pos * freq;
        float sa, ca;
        sincosf(ang, &sa, &ca);
        float x0 = kv[p];
        float x1 = kv[p + 2];
        kd[d] = __float2half(x0 * ca - x1 * sa);
        kd[d + half_dh] = __float2half(x0 * sa + x1 * ca);
    }
}

extern "C" int rad_dflash2_rope_norm_ctx_multi(hipStream_t s, const float* k_in, const float* v_in, const float* k_norm_w, __half* kc_pool, __half* vc_pool, const int* d_seq, const int* d_pos, int max_ctx, int n_head_kv, int dh, float freq_base, int is_swa, int n_tok) {
    dflash2_rope_norm_ctx_multi_k<<<dim3(n_head_kv, n_tok), dim3(32), 0, s>>>(k_in, v_in, k_norm_w, kc_pool, vc_pool, d_seq, d_pos, max_ctx, n_head_kv, dh, freq_base, is_swa);
    return 0;
}

extern "C" int rad_dflash2_select_path(hipStream_t s, const int* cand_ids, const float* cand_vals, const float* h_proj, const uint16_t* pred_cb, const uint16_t* succ_cb, int* d_draft_toks, int* d_best_b, int n_users, int K_len, int rank, float softcap, float evict_alpha) {
    dflash2_select_path_k<<<dim3(n_users), dim3(256), 0, s>>>(cand_ids, cand_vals, h_proj, pred_cb, succ_cb, d_draft_toks, d_best_b, K_len, rank, softcap, evict_alpha);
    return 0;
}

extern "C" int rad_dflash2_conv_add(hipStream_t s, const float* hidden, const float* dynamic, const float* base_kernel, float* x_inout, int n_embd, int block_size, int group_size, int side, int B) {
    dflash2_conv_add_k<<<dim3((n_embd + 255) / 256, B), dim3(256), 0, s>>>(hidden, dynamic, base_kernel, x_inout, n_embd, block_size, group_size, side);
    return 0;
}

extern "C" __global__ void dflash2_conv_packed_k(const float* __restrict__ hidden,
                                                 const float* __restrict__ dynamic,
                                                 const float* __restrict__ base_kernel,
                                                 const int* __restrict__ d_is_anchor,
                                                 float* __restrict__ out,
                                                 int n_embd, int group_size, int side) {
    int c = blockIdx.x * blockDim.x + threadIdx.x;
    int bt = blockIdx.y;
    if (c >= n_embd) return;
    int not_anchor = (d_is_anchor[bt] == 0);
    int n_groups = n_embd / group_size;
    int g = c / group_size;
    const float* dyn_t = dynamic + (size_t)bt * (size_t)(4 * n_groups) + (size_t)(side * 2 * n_groups);
    const float* base_s = base_kernel + (size_t)(side * 2 * n_embd);
    float w0 = base_s[c] + dyn_t[g];
    float w1 = base_s[n_embd + c] + dyn_t[n_groups + g];
    float v0 = hidden[(size_t)bt * n_embd + c];
    float v1 = not_anchor ? hidden[(size_t)(bt - 1) * n_embd + c] : 0.0f;
    out[(size_t)bt * n_embd + c] = w0 * v0 + w1 * v1;
}

extern "C" __global__ void dflash2_conv_packed_q8_k(const float* __restrict__ hidden,
                                                    const float* __restrict__ dynamic,
                                                    const float* __restrict__ base_kernel,
                                                    const int* __restrict__ d_is_anchor,
                                                    df2_q8_1_blk* __restrict__ out_q8,
                                                    int n_embd, int group_size, int side) {
    int wid = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int nblk = n_embd >> 5;
    int b = blockIdx.x * 4 + wid;
    if (b >= nblk) return;
    int bt = blockIdx.y;
    int c = (b << 5) + lane;
    int not_anchor = (d_is_anchor[bt] == 0);
    int n_groups = n_embd / group_size;
    int g = c / group_size;
    const float* dyn_t = dynamic + (size_t)bt * (size_t)(4 * n_groups) + (size_t)(side * 2 * n_groups);
    const float* base_s = base_kernel + (size_t)(side * 2 * n_embd);
    float w0 = base_s[c] + dyn_t[g];
    float w1 = base_s[n_embd + c] + dyn_t[n_groups + g];
    float v0 = hidden[(size_t)bt * n_embd + c];
    float v1 = not_anchor ? hidden[(size_t)(bt - 1) * n_embd + c] : 0.0f;
    float v = w0 * v0 + w1 * v1;
    float amax = __shfl(df2_warp_max32(fabsf(v)), 0, 32);
    float d = amax / 127.0f;
    float inv = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
    int qi = __float2int_rn(v * inv);
    if (qi > 127) qi = 127;
    if (qi < -127) qi = -127;
    int32_t qsum = df2_warp_sum32_i(qi);
    int q1 = __shfl_down(qi, 1, 32);
    int q2 = __shfl_down(qi, 2, 32);
    int q3 = __shfl_down(qi, 3, 32);
    df2_q8_1_blk* dst = out_q8 + (size_t)bt * nblk + b;
    if (lane == 0) {
        dst->d = d;
        dst->s = qsum;
    }
    if ((lane & 3) == 0) {
        dst->q[lane >> 2] = df2_pack4_i8((int8_t)qi, (int8_t)q1, (int8_t)q2, (int8_t)q3);
    }
}

extern "C" __global__ void dflash2_conv_add_packed_v4_k(const float* __restrict__ hidden,
                                                        const float* __restrict__ dynamic,
                                                        const float* __restrict__ base_kernel,
                                                        const int* __restrict__ d_is_anchor,
                                                        float* __restrict__ x_inout,
                                                        int n_embd, int group_size, int side) {
    int c4 = blockIdx.x * blockDim.x + threadIdx.x;
    int bt = blockIdx.y;
    int n4 = n_embd >> 2;
    if (c4 >= n4) return;
    int c = c4 << 2;
    int not_anchor = (d_is_anchor[bt] == 0);
    int n_groups = n_embd / group_size;
    int g = c / group_size;
    const float* dyn_t = dynamic + (size_t)bt * (size_t)(4 * n_groups) + (size_t)(side * 2 * n_groups);
    const float* base_s = base_kernel + (size_t)(side * 2 * n_embd);
    float dg0 = dyn_t[g], dg1 = dyn_t[n_groups + g];
    float4 b0 = reinterpret_cast<const float4*>(base_s)[c4];
    float4 b1 = reinterpret_cast<const float4*>(base_s + n_embd)[c4];
    float4 v0 = reinterpret_cast<const float4*>(hidden + (size_t)bt * n_embd)[c4];
    float4 v1 = not_anchor ? reinterpret_cast<const float4*>(hidden + (size_t)(bt - 1) * n_embd)[c4] : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    float4 cur = reinterpret_cast<const float4*>(x_inout + (size_t)bt * n_embd)[c4];
    cur.x += (b0.x + dg0) * v0.x + (b1.x + dg1) * v1.x;
    cur.y += (b0.y + dg0) * v0.y + (b1.y + dg1) * v1.y;
    cur.z += (b0.z + dg0) * v0.z + (b1.z + dg1) * v1.z;
    cur.w += (b0.w + dg0) * v0.w + (b1.w + dg1) * v1.w;
    reinterpret_cast<float4*>(x_inout + (size_t)bt * n_embd)[c4] = cur;
}

extern "C" __global__ void dflash2_conv_add_packed_k(const float* __restrict__ hidden,
                                                     const float* __restrict__ dynamic,
                                                     const float* __restrict__ base_kernel,
                                                     const int* __restrict__ d_is_anchor,
                                                     float* __restrict__ x_inout,
                                                     int n_embd, int group_size, int side) {
    int c = blockIdx.x * blockDim.x + threadIdx.x;
    int bt = blockIdx.y;
    if (c >= n_embd) return;
    int not_anchor = (d_is_anchor[bt] == 0);
    int n_groups = n_embd / group_size;
    int g = c / group_size;
    const float* dyn_t = dynamic + (size_t)bt * (size_t)(4 * n_groups) + (size_t)(side * 2 * n_groups);
    const float* base_s = base_kernel + (size_t)(side * 2 * n_embd);
    float w0 = base_s[c] + dyn_t[g];
    float w1 = base_s[n_embd + c] + dyn_t[n_groups + g];
    float v0 = hidden[(size_t)bt * n_embd + c];
    float v1 = not_anchor ? hidden[(size_t)(bt - 1) * n_embd + c] : 0.0f;
    x_inout[(size_t)bt * n_embd + c] += w0 * v0 + w1 * v1;
}

extern "C" __global__ void dflash2_gather_pred_f32_k(const float* __restrict__ src,
                                                     float* __restrict__ dst,
                                                     const int* __restrict__ d_idx,
                                                     int n_embd) {
    int j4 = blockIdx.x * blockDim.x + threadIdx.x;
    int row = blockIdx.y;
    int n4 = n_embd >> 2;
    if (j4 >= n4) return;
    int srow = d_idx[row];
    reinterpret_cast<float4*>(dst + (size_t)row * n_embd)[j4] =
        reinterpret_cast<const float4*>(src + (size_t)srow * n_embd)[j4];
}

extern "C" __global__ void dflash2_select_path_packed_k(const int* __restrict__ cand_ids,
                                                        const float* __restrict__ cand_vals,
                                                        const float* __restrict__ h_proj,
                                                        const uint16_t* __restrict__ pred_cb,
                                                        const uint16_t* __restrict__ succ_cb,
                                                        const int* __restrict__ d_u_off,
                                                        const int* __restrict__ d_u_len,
                                                        const int* __restrict__ d_p_off,
                                                        int* __restrict__ d_draft_toks,
                                                        int rank, float softcap) {
    int tid = threadIdx.x;
    int u = blockIdx.x;
    int uoff = d_u_off[u];
    int K_len = d_u_len[u];
    int poff = d_p_off[u];
    if (K_len <= 1) return;
    int* out_toks = d_draft_toks + uoff;
    const int* cids = cand_ids + poff * 16;
    const float* cvals = cand_vals + poff * 16;
    const float* hp_base = h_proj + (size_t)poff * rank;

    __shared__ float cond_s[256];
    __shared__ float scores_s[16];
    __shared__ int prev_tok;

    if (tid == 0) prev_tok = out_toks[0];
    __syncthreads();

    for (int slot = 1; slot < K_len; ++slot) {
        int pt = prev_tok;
        const float* hp = hp_base + (size_t)(slot - 1) * rank;
        const uint16_t* pb = pred_cb + (size_t)pt * rank;
        if (tid < rank) {
            cond_s[tid] = df2_bf16_f32(pb[tid]) * hp[tid];
        }
        __syncthreads();

        int cand_idx = tid >> 4;
        int lane16 = tid & 15;
        int cid = cids[(slot - 1) * 16 + cand_idx];
        const uint16_t* sb = succ_cb + (size_t)cid * rank;
        float dot = 0.0f;
        if ((rank & 3) == 0) {
            const uint2* sb2 = reinterpret_cast<const uint2*>(sb);
            const float4* cs4 = reinterpret_cast<const float4*>(cond_s);
            int rank4 = rank >> 2;
            for (int r4 = lane16; r4 < rank4; r4 += 16) {
                uint2 w = sb2[r4];
                float4 c = cs4[r4];
                dot = fmaf(df2_bf16_f32((uint16_t)(w.x & 0xFFFFu)), c.x, dot);
                dot = fmaf(df2_bf16_f32((uint16_t)(w.x >> 16)), c.y, dot);
                dot = fmaf(df2_bf16_f32((uint16_t)(w.y & 0xFFFFu)), c.z, dot);
                dot = fmaf(df2_bf16_f32((uint16_t)(w.y >> 16)), c.w, dot);
            }
        } else {
            for (int r = lane16; r < rank; r += 16) {
                dot = fmaf(df2_bf16_f32(sb[r]), cond_s[r], dot);
            }
        }
#pragma unroll
        for (int off = 8; off > 0; off >>= 1) {
            dot += __shfl_down(dot, off, 16);
        }
        if (lane16 == 0) {
            float sc = cvals[(slot - 1) * 16 + cand_idx] + dot;
            if (softcap > 0.0f) sc = softcap * tanhf(sc / softcap);
            scores_s[cand_idx] = sc;
        }
        __syncthreads();

        if (tid < 16) {
            float my_s = scores_s[tid];
            float bv = my_s;
            int bi = tid;
#pragma unroll
            for (int off = 8; off > 0; off >>= 1) {
                float ov = __shfl_down(bv, off, 16);
                int oi = __shfl_down(bi, off, 16);
                if (ov > bv || (ov == bv && oi < bi)) {
                    bv = ov;
                    bi = oi;
                }
            }
            if (tid == 0) {
                int chosen = cids[(slot - 1) * 16 + bi];
                out_toks[slot] = chosen;
                prev_tok = chosen;
            }
        }
        __syncthreads();
    }
}

extern "C" int rad_dflash2_conv_packed(hipStream_t s, const float* hidden, const float* dynamic, const float* base_kernel, const int* d_is_anchor, float* out, int n_embd, int group_size, int side, int B) {
    dflash2_conv_packed_k<<<dim3((n_embd + 255) / 256, B), dim3(256), 0, s>>>(hidden, dynamic, base_kernel, d_is_anchor, out, n_embd, group_size, side);
    return 0;
}

extern "C" int rad_dflash2_conv_packed_q8(hipStream_t s, const float* hidden, const float* dynamic, const float* base_kernel, const int* d_is_anchor, void* out_q8, int n_embd, int group_size, int side, int B) {
    if ((n_embd & 31) != 0 || B <= 0) return 1;
    int nblk = n_embd >> 5;
    dflash2_conv_packed_q8_k<<<dim3((nblk + 3) / 4, B), dim3(128), 0, s>>>(hidden, dynamic, base_kernel, d_is_anchor, reinterpret_cast<df2_q8_1_blk*>(out_q8), n_embd, group_size, side);
    return 0;
}

extern "C" int rad_dflash2_conv_add_packed(hipStream_t s, const float* hidden, const float* dynamic, const float* base_kernel, const int* d_is_anchor, float* x_inout, int n_embd, int group_size, int side, int B) {
    if ((n_embd & 3) == 0 && (group_size & 3) == 0) {
        int n4 = n_embd >> 2;
        dflash2_conv_add_packed_v4_k<<<dim3((n4 + 255) / 256, B), dim3(256), 0, s>>>(hidden, dynamic, base_kernel, d_is_anchor, x_inout, n_embd, group_size, side);
    } else {
        dflash2_conv_add_packed_k<<<dim3((n_embd + 255) / 256, B), dim3(256), 0, s>>>(hidden, dynamic, base_kernel, d_is_anchor, x_inout, n_embd, group_size, side);
    }
    return 0;
}

extern "C" int rad_dflash2_gather_pred_f32(hipStream_t s, const float* src, float* dst, const int* d_idx, int n_embd, int n_pred) {
    if ((n_embd & 3) != 0 || n_pred <= 0) return 1;
    int n4 = n_embd >> 2;
    dflash2_gather_pred_f32_k<<<dim3((n4 + 255) / 256, n_pred), dim3(256), 0, s>>>(src, dst, d_idx, n_embd);
    return 0;
}

extern "C" int rad_dflash2_select_path_packed(hipStream_t s, const int* cand_ids, const float* cand_vals, const float* h_proj, const uint16_t* pred_cb, const uint16_t* succ_cb, const int* d_u_off, const int* d_u_len, const int* d_p_off, int* d_draft_toks, int n_users, int rank, float softcap) {
    dflash2_select_path_packed_k<<<dim3(n_users), dim3(256), 0, s>>>(cand_ids, cand_vals, h_proj, pred_cb, succ_cb, d_u_off, d_u_len, d_p_off, d_draft_toks, rank, softcap);
    return 0;
}

extern "C" int rad_dspark_swiglu_q8(hipStream_t s, const float* gate, const float* up, void* out_q8, int k, int B) {
    int nblk = k >> 5;
    dspark_swiglu_q8_k<<<dim3((nblk + 3) / 4, B), dim3(128), 0, s>>>(gate, up, (df2_q8_1_blk*)out_q8, k);
    return 0;
}

static __device__ __forceinline__ void df2_load_q8_0(const uint8_t* bp, float& dw, int32_t wq[8]) {
    uint16_t dh_bits;
    if (((uintptr_t)bp & 2u) == 0u) {
        const uint32_t* p = reinterpret_cast<const uint32_t*>(bp);
        uint32_t u0 = p[0], u1 = p[1], u2 = p[2], u3 = p[3];
        uint32_t u4 = p[4], u5 = p[5], u6 = p[6], u7 = p[7];
        uint32_t u8 = (uint32_t)*reinterpret_cast<const uint16_t*>(bp + 32);
        dh_bits = (uint16_t)(u0 & 0xFFFFu);
        wq[0] = (int32_t)((u0 >> 16) | (u1 << 16));
        wq[1] = (int32_t)((u1 >> 16) | (u2 << 16));
        wq[2] = (int32_t)((u2 >> 16) | (u3 << 16));
        wq[3] = (int32_t)((u3 >> 16) | (u4 << 16));
        wq[4] = (int32_t)((u4 >> 16) | (u5 << 16));
        wq[5] = (int32_t)((u5 >> 16) | (u6 << 16));
        wq[6] = (int32_t)((u6 >> 16) | (u7 << 16));
        wq[7] = (int32_t)((u7 >> 16) | (u8 << 16));
    } else {
        dh_bits = *reinterpret_cast<const uint16_t*>(bp);
        const int32_t* p = reinterpret_cast<const int32_t*>(bp + 2);
        wq[0] = p[0]; wq[1] = p[1]; wq[2] = p[2]; wq[3] = p[3];
        wq[4] = p[4]; wq[5] = p[5]; wq[6] = p[6]; wq[7] = p[7];
    }
    dw = __half2float(*reinterpret_cast<const __half*>(&dh_bits));
}

static __device__ __forceinline__ float df2_dot_q8_0_blk(const int32_t wq[8], float dw, const df2_q8_1_blk& xb) {
    int32_t s0 = 0, s1 = 0;
    s0 = rad_sudot4(true, wq[0], true, xb.q[0], s0, false);
    s1 = rad_sudot4(true, wq[1], true, xb.q[1], s1, false);
    s0 = rad_sudot4(true, wq[2], true, xb.q[2], s0, false);
    s1 = rad_sudot4(true, wq[3], true, xb.q[3], s1, false);
    s0 = rad_sudot4(true, wq[4], true, xb.q[4], s0, false);
    s1 = rad_sudot4(true, wq[5], true, xb.q[5], s1, false);
    s0 = rad_sudot4(true, wq[6], true, xb.q[6], s0, false);
    s1 = rad_sudot4(true, wq[7], true, xb.q[7], s1, false);
    return dw * xb.d * (float)(s0 + s1);
}

template <int NT>
__global__ void df2_qkv_q8_nt_k(
    const uint8_t* __restrict__ wq, const uint8_t* __restrict__ wk, const uint8_t* __restrict__ wv,
    const df2_q8_1_blk* __restrict__ Xq, float* __restrict__ q, float* __restrict__ k, float* __restrict__ v,
    int n_q, int n_kv, int k_dim)
{
    int bid = blockIdx.x;
    int q_ctas = (n_q + 15) >> 4;
    int kv_ctas = (n_kv + 15) >> 4;
    const uint8_t* W;
    float* Y;
    int n_out;
    int row_base;
    if (bid < q_ctas) {
        W = wq; Y = q; n_out = n_q; row_base = bid * 16;
    } else if (bid < q_ctas + kv_ctas) {
        W = wk; Y = k; n_out = n_kv; row_base = (bid - q_ctas) * 16;
    } else {
        W = wv; Y = v; n_out = n_kv; row_base = (bid - q_ctas - kv_ctas) * 16;
    }
    int tid = threadIdx.x, wid = tid >> 5, lane = tid & 31;
    int nblk = k_dim >> 5;
    size_t rbytes = (size_t)nblk * 34u;
    int r0 = row_base + wid * 2;
    int r1 = r0 + 1;
    const uint8_t* wp0 = W + (size_t)min(r0, n_out - 1) * rbytes;
    const uint8_t* wp1 = W + (size_t)min(r1, n_out - 1) * rbytes;
    float a0[NT], a1[NT];
#pragma unroll
    for (int m = 0; m < NT; ++m) { a0[m] = 0.0f; a1[m] = 0.0f; }
    __shared__ df2_q8_1_blk smx[NT][32];
    for (int b0 = 0; b0 < nblk; b0 += 32) {
        int bi = b0 + lane;
        for (int m = wid; m < NT; m += 8) {
            if (bi < nblk) smx[m][lane] = Xq[(size_t)m * nblk + bi];
        }
        __syncthreads();
        if (bi < nblk) {
            float dw0, dw1;
            int32_t q0[8], q1[8];
            df2_load_q8_0(wp0 + (size_t)bi * 34u, dw0, q0);
            df2_load_q8_0(wp1 + (size_t)bi * 34u, dw1, q1);
#pragma unroll
            for (int m = 0; m < NT; ++m) {
                df2_q8_1_blk xb = smx[m][lane];
                a0[m] += df2_dot_q8_0_blk(q0, dw0, xb);
                a1[m] += df2_dot_q8_0_blk(q1, dw1, xb);
            }
        }
        __syncthreads();
    }
#pragma unroll
    for (int m = 0; m < NT; ++m) {
        float v0 = df2_warp_sum32(a0[m]);
        float v1 = df2_warp_sum32(a1[m]);
        if (lane == 0) {
            size_t yb = (size_t)m * n_out;
            if (r0 < n_out) Y[yb + r0] = v0;
            if (r1 < n_out) Y[yb + r1] = v1;
        }
    }
}

template <int NT>
__global__ void df2_pair_q8_nt_k(
    const uint8_t* __restrict__ wa, const uint8_t* __restrict__ wb,
    const df2_q8_1_blk* __restrict__ Xq, float* __restrict__ ya, float* __restrict__ yb,
    int n_a, int n_b, int k_dim)
{
    int bid = blockIdx.x;
    int a_ctas = (n_a + 15) >> 4;
    const uint8_t* W = (bid < a_ctas) ? wa : wb;
    float* Y = (bid < a_ctas) ? ya : yb;
    int n_out = (bid < a_ctas) ? n_a : n_b;
    int row_base = ((bid < a_ctas) ? bid : (bid - a_ctas)) * 16;
    int tid = threadIdx.x, wid = tid >> 5, lane = tid & 31;
    int nblk = k_dim >> 5;
    size_t rbytes = (size_t)nblk * 34u;
    int r0 = row_base + wid * 2;
    int r1 = r0 + 1;
    const uint8_t* wp0 = W + (size_t)min(r0, n_out - 1) * rbytes;
    const uint8_t* wp1 = W + (size_t)min(r1, n_out - 1) * rbytes;
    float a0[NT], a1[NT];
#pragma unroll
    for (int m = 0; m < NT; ++m) { a0[m] = 0.0f; a1[m] = 0.0f; }
    __shared__ df2_q8_1_blk smx[NT][32];
    for (int b0 = 0; b0 < nblk; b0 += 32) {
        int bi = b0 + lane;
        for (int m = wid; m < NT; m += 8) {
            if (bi < nblk) smx[m][lane] = Xq[(size_t)m * nblk + bi];
        }
        __syncthreads();
        if (bi < nblk) {
            float dw0, dw1;
            int32_t q0[8], q1[8];
            df2_load_q8_0(wp0 + (size_t)bi * 34u, dw0, q0);
            df2_load_q8_0(wp1 + (size_t)bi * 34u, dw1, q1);
#pragma unroll
            for (int m = 0; m < NT; ++m) {
                df2_q8_1_blk xb = smx[m][lane];
                a0[m] += df2_dot_q8_0_blk(q0, dw0, xb);
                a1[m] += df2_dot_q8_0_blk(q1, dw1, xb);
            }
        }
        __syncthreads();
    }
#pragma unroll
    for (int m = 0; m < NT; ++m) {
        float v0 = df2_warp_sum32(a0[m]);
        float v1 = df2_warp_sum32(a1[m]);
        if (lane == 0) {
            size_t yo = (size_t)m * n_out;
            if (r0 < n_out) Y[yo + r0] = v0;
            if (r1 < n_out) Y[yo + r1] = v1;
        }
    }
}

template <int NT>
__global__ void df2_gu_act_q8_nt_k(
    const uint8_t* __restrict__ w_gate, const uint8_t* __restrict__ w_up,
    const df2_q8_1_blk* __restrict__ Xq, df2_q8_1_blk* __restrict__ act_q8,
    int n_ff, int k_dim, int act_kind)
{
    int n_tile = blockIdx.x;
    int row_base = n_tile * 32;
    if (row_base >= n_ff) return;
    int tid = threadIdx.x, wid = tid >> 5, lane = tid & 31;
    int nblk = k_dim >> 5;
    int ff_nblk = n_ff >> 5;
    size_t rbytes = (size_t)nblk * 34u;
    int r0 = min(row_base + wid * 2, n_ff - 1);
    int r1 = min(row_base + wid * 2 + 1, n_ff - 1);
    const uint8_t* wg0 = w_gate + (size_t)r0 * rbytes;
    const uint8_t* wg1 = w_gate + (size_t)r1 * rbytes;
    const uint8_t* wu0 = w_up + (size_t)r0 * rbytes;
    const uint8_t* wu1 = w_up + (size_t)r1 * rbytes;
    float ag0[NT], ag1[NT], au0[NT], au1[NT];
#pragma unroll
    for (int m = 0; m < NT; ++m) { ag0[m] = 0.0f; ag1[m] = 0.0f; au0[m] = 0.0f; au1[m] = 0.0f; }
    __shared__ df2_q8_1_blk smx[NT][32];
    for (int b0 = 0; b0 < nblk; b0 += 32) {
        int bi = b0 + lane;
        for (int m = wid; m < NT; m += 16) {
            if (bi < nblk) smx[m][lane] = Xq[(size_t)m * nblk + bi];
        }
        __syncthreads();
        if (bi < nblk) {
            float dw;
            int32_t q[8];
            df2_load_q8_0(wg0 + (size_t)bi * 34u, dw, q);
#pragma unroll
            for (int m = 0; m < NT; ++m) ag0[m] += df2_dot_q8_0_blk(q, dw, smx[m][lane]);
            df2_load_q8_0(wg1 + (size_t)bi * 34u, dw, q);
#pragma unroll
            for (int m = 0; m < NT; ++m) ag1[m] += df2_dot_q8_0_blk(q, dw, smx[m][lane]);
            df2_load_q8_0(wu0 + (size_t)bi * 34u, dw, q);
#pragma unroll
            for (int m = 0; m < NT; ++m) au0[m] += df2_dot_q8_0_blk(q, dw, smx[m][lane]);
            df2_load_q8_0(wu1 + (size_t)bi * 34u, dw, q);
#pragma unroll
            for (int m = 0; m < NT; ++m) au1[m] += df2_dot_q8_0_blk(q, dw, smx[m][lane]);
        }
        __syncthreads();
    }
    __shared__ float sm_g[NT][32];
    __shared__ float sm_u[NT][32];
#pragma unroll
    for (int m = 0; m < NT; ++m) {
        float vg0 = df2_warp_sum32(ag0[m]);
        float vg1 = df2_warp_sum32(ag1[m]);
        float vu0 = df2_warp_sum32(au0[m]);
        float vu1 = df2_warp_sum32(au1[m]);
        if (lane == 0) {
            sm_g[m][wid * 2 + 0] = vg0;
            sm_g[m][wid * 2 + 1] = vg1;
            sm_u[m][wid * 2 + 0] = vu0;
            sm_u[m][wid * 2 + 1] = vu1;
        }
    }
    __syncthreads();
    if (wid < NT) {
        float g = sm_g[wid][lane];
        float u = sm_u[wid][lane];
        float act = (act_kind == 1)
            ? (0.5f * g * (1.0f + tanhf(0.7978845608f * (g + 0.044715f * g * g * g))))
            : (g / (1.0f + __expf(-g)));
        float v = (row_base + lane < n_ff) ? (act * u) : 0.0f;
        float amax = __shfl(df2_warp_max32(fabsf(v)), 0, 32);
        float d = amax / 127.0f;
        float inv = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
        int qi = __float2int_rn(v * inv);
        if (qi > 127) qi = 127;
        if (qi < -127) qi = -127;
        int32_t qsum = df2_warp_sum32_i(qi);
        int q1 = __shfl_down(qi, 1, 32);
        int q2 = __shfl_down(qi, 2, 32);
        int q3 = __shfl_down(qi, 3, 32);
        df2_q8_1_blk* dst = act_q8 + (size_t)wid * ff_nblk + n_tile;
        if (lane == 0) { dst->d = d; dst->s = qsum; }
        if ((lane & 3) == 0) dst->q[lane >> 2] = df2_pack4_i8((int8_t)qi, (int8_t)q1, (int8_t)q2, (int8_t)q3);
    }
}

template <int NT>
__launch_bounds__(1024, 1)
__global__ void df2_gu_act_q8_nt_r1_k(
    const uint8_t* __restrict__ w_gate, const uint8_t* __restrict__ w_up,
    const df2_q8_1_blk* __restrict__ Xq, df2_q8_1_blk* __restrict__ act_q8,
    int n_ff, int k_dim, int act_kind)
{
    int n_tile = blockIdx.x;
    int row_base = n_tile * 32;
    if (row_base >= n_ff) return;
    int tid = threadIdx.x, wid = tid >> 5, lane = tid & 31;
    int nblk = k_dim >> 5;
    int ff_nblk = n_ff >> 5;
    size_t rbytes = (size_t)nblk * 34u;
    int r0 = min(row_base + wid, n_ff - 1);
    const uint8_t* wg0 = w_gate + (size_t)r0 * rbytes;
    const uint8_t* wu0 = w_up + (size_t)r0 * rbytes;
    float ag[NT], au[NT];
#pragma unroll
    for (int m = 0; m < NT; ++m) { ag[m] = 0.0f; au[m] = 0.0f; }
    __shared__ union {
        df2_q8_1_blk x[NT][32];
        struct {
            float g[NT][32];
            float u[NT][32];
        } gu;
    } sm;
    for (int b0 = 0; b0 < nblk; b0 += 32) {
        int bi = b0 + lane;
        if (wid < NT && bi < nblk) {
            sm.x[wid][lane] = Xq[(size_t)wid * nblk + bi];
        }
        __syncthreads();
        if (bi < nblk) {
            float dwg, dwu;
            int32_t qg[8], qu[8];
            df2_load_q8_0(wg0 + (size_t)bi * 34u, dwg, qg);
            df2_load_q8_0(wu0 + (size_t)bi * 34u, dwu, qu);
#pragma unroll
            for (int m = 0; m < NT; ++m) {
                df2_q8_1_blk xb = sm.x[m][lane];
                ag[m] += df2_dot_q8_0_blk(qg, dwg, xb);
                au[m] += df2_dot_q8_0_blk(qu, dwu, xb);
            }
        }
        __syncthreads();
    }
#pragma unroll
    for (int m = 0; m < NT; ++m) {
        float vg = df2_warp_sum32(ag[m]);
        float vu = df2_warp_sum32(au[m]);
        if (lane == 0) {
            sm.gu.g[m][wid] = vg;
            sm.gu.u[m][wid] = vu;
        }
    }
    __syncthreads();
    if (wid < NT) {
        float g = sm.gu.g[wid][lane];
        float u = sm.gu.u[wid][lane];
        float act = (act_kind == 1)
            ? (0.5f * g * (1.0f + tanhf(0.7978845608f * (g + 0.044715f * g * g * g))))
            : (g / (1.0f + __expf(-g)));
        float v = (row_base + lane < n_ff) ? (act * u) : 0.0f;
        float amax = __shfl(df2_warp_max32(fabsf(v)), 0, 32);
        float d = amax / 127.0f;
        float inv = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
        int qi = __float2int_rn(v * inv);
        if (qi > 127) qi = 127;
        if (qi < -127) qi = -127;
        int32_t qsum = df2_warp_sum32_i(qi);
        int q1 = __shfl_down(qi, 1, 32);
        int q2 = __shfl_down(qi, 2, 32);
        int q3 = __shfl_down(qi, 3, 32);
        df2_q8_1_blk* dst = act_q8 + (size_t)wid * ff_nblk + n_tile;
        if (lane == 0) { dst->d = d; dst->s = qsum; }
        if ((lane & 3) == 0) dst->q[lane >> 2] = df2_pack4_i8((int8_t)qi, (int8_t)q1, (int8_t)q2, (int8_t)q3);
    }
}

extern "C" int rad_rocm_qkv_q8_wmma_b16_32(hipStream_t s, const uint8_t* wq, const uint8_t* wk, const uint8_t* wv, const void* Xq, float* yq, float* yk, float* yv, int n_q, int n_kv, int k, int B);
extern "C" int rad_rocm_pair_q8_wmma_b16_32(hipStream_t s, const uint8_t* wa, const uint8_t* wb, const void* Xq, float* ya, float* yb, int n_a, int n_b, int k, int B);
extern "C" int rad_rocm_gu_act_q8_wmma_b16_32(hipStream_t s, const uint8_t* wg, const uint8_t* wu, const void* Xq, void* act_q8, int n_ff, int k, int B, int act_kind);

static inline int df2_q8_wmma_min_b() {
    static int v = -1;
    if (v < 0) {
        const char* ev = getenv("RAD_Q8_WMMA_MIN_B");
        v = (ev && ev[0]) ? atoi(ev) : 9;
    }
    return v;
}

extern "C" int rad_dflash2_qkv_q8_rocm(hipStream_t s, const uint8_t* wq, const uint8_t* wk, const uint8_t* wv, const void* xq, float* q, float* k, float* v, int n_q, int n_kv, int k_dim, int b) {
    if (k_dim <= 0 || (k_dim & 31) != 0 || b < 1) return 1;
    if (b >= df2_q8_wmma_min_b() && b <= 128 && rad_rocm_qkv_q8_wmma_b16_32(s, wq, wk, wv, xq, q, k, v, n_q, n_kv, k_dim, b) == 0) return 0;
    if (b > 16) return 1;
    dim3 g((n_q + 15) / 16 + 2 * ((n_kv + 15) / 16), 1), th(256);
    const df2_q8_1_blk* xqb = reinterpret_cast<const df2_q8_1_blk*>(xq);
    switch (b) {
        case 1: df2_qkv_q8_nt_k<1><<<g, th, 0, s>>>(wq, wk, wv, xqb, q, k, v, n_q, n_kv, k_dim); return 0;
        case 2: df2_qkv_q8_nt_k<2><<<g, th, 0, s>>>(wq, wk, wv, xqb, q, k, v, n_q, n_kv, k_dim); return 0;
        case 3: df2_qkv_q8_nt_k<3><<<g, th, 0, s>>>(wq, wk, wv, xqb, q, k, v, n_q, n_kv, k_dim); return 0;
        case 4: df2_qkv_q8_nt_k<4><<<g, th, 0, s>>>(wq, wk, wv, xqb, q, k, v, n_q, n_kv, k_dim); return 0;
        case 5: df2_qkv_q8_nt_k<5><<<g, th, 0, s>>>(wq, wk, wv, xqb, q, k, v, n_q, n_kv, k_dim); return 0;
        case 6: df2_qkv_q8_nt_k<6><<<g, th, 0, s>>>(wq, wk, wv, xqb, q, k, v, n_q, n_kv, k_dim); return 0;
        case 7: df2_qkv_q8_nt_k<7><<<g, th, 0, s>>>(wq, wk, wv, xqb, q, k, v, n_q, n_kv, k_dim); return 0;
        case 8: df2_qkv_q8_nt_k<8><<<g, th, 0, s>>>(wq, wk, wv, xqb, q, k, v, n_q, n_kv, k_dim); return 0;
        case 9: df2_qkv_q8_nt_k<9><<<g, th, 0, s>>>(wq, wk, wv, xqb, q, k, v, n_q, n_kv, k_dim); return 0;
        case 10: df2_qkv_q8_nt_k<10><<<g, th, 0, s>>>(wq, wk, wv, xqb, q, k, v, n_q, n_kv, k_dim); return 0;
        case 11: df2_qkv_q8_nt_k<11><<<g, th, 0, s>>>(wq, wk, wv, xqb, q, k, v, n_q, n_kv, k_dim); return 0;
        case 12: df2_qkv_q8_nt_k<12><<<g, th, 0, s>>>(wq, wk, wv, xqb, q, k, v, n_q, n_kv, k_dim); return 0;
        case 13: df2_qkv_q8_nt_k<13><<<g, th, 0, s>>>(wq, wk, wv, xqb, q, k, v, n_q, n_kv, k_dim); return 0;
        case 14: df2_qkv_q8_nt_k<14><<<g, th, 0, s>>>(wq, wk, wv, xqb, q, k, v, n_q, n_kv, k_dim); return 0;
        case 15: df2_qkv_q8_nt_k<15><<<g, th, 0, s>>>(wq, wk, wv, xqb, q, k, v, n_q, n_kv, k_dim); return 0;
        case 16: df2_qkv_q8_nt_k<16><<<g, th, 0, s>>>(wq, wk, wv, xqb, q, k, v, n_q, n_kv, k_dim); return 0;
        default: return 1;
    }
}

extern "C" int rad_dflash2_pair_q8_rocm(hipStream_t s, const uint8_t* wa, const uint8_t* wb, const void* xq, float* ya, float* yb, int n_a, int n_b, int k_dim, int b) {
    if (k_dim <= 0 || (k_dim & 31) != 0 || b < 1) return 1;
    if (b >= df2_q8_wmma_min_b() && b <= 128 && rad_rocm_pair_q8_wmma_b16_32(s, wa, wb, xq, ya, yb, n_a, n_b, k_dim, b) == 0) return 0;
    if (b > 16) return 1;
    dim3 g((n_a + 15) / 16 + (n_b + 15) / 16, 1), th(256);
    const df2_q8_1_blk* xqb = reinterpret_cast<const df2_q8_1_blk*>(xq);
    switch (b) {
        case 1: df2_pair_q8_nt_k<1><<<g, th, 0, s>>>(wa, wb, xqb, ya, yb, n_a, n_b, k_dim); return 0;
        case 2: df2_pair_q8_nt_k<2><<<g, th, 0, s>>>(wa, wb, xqb, ya, yb, n_a, n_b, k_dim); return 0;
        case 3: df2_pair_q8_nt_k<3><<<g, th, 0, s>>>(wa, wb, xqb, ya, yb, n_a, n_b, k_dim); return 0;
        case 4: df2_pair_q8_nt_k<4><<<g, th, 0, s>>>(wa, wb, xqb, ya, yb, n_a, n_b, k_dim); return 0;
        case 5: df2_pair_q8_nt_k<5><<<g, th, 0, s>>>(wa, wb, xqb, ya, yb, n_a, n_b, k_dim); return 0;
        case 6: df2_pair_q8_nt_k<6><<<g, th, 0, s>>>(wa, wb, xqb, ya, yb, n_a, n_b, k_dim); return 0;
        case 7: df2_pair_q8_nt_k<7><<<g, th, 0, s>>>(wa, wb, xqb, ya, yb, n_a, n_b, k_dim); return 0;
        case 8: df2_pair_q8_nt_k<8><<<g, th, 0, s>>>(wa, wb, xqb, ya, yb, n_a, n_b, k_dim); return 0;
        case 9: df2_pair_q8_nt_k<9><<<g, th, 0, s>>>(wa, wb, xqb, ya, yb, n_a, n_b, k_dim); return 0;
        case 10: df2_pair_q8_nt_k<10><<<g, th, 0, s>>>(wa, wb, xqb, ya, yb, n_a, n_b, k_dim); return 0;
        case 11: df2_pair_q8_nt_k<11><<<g, th, 0, s>>>(wa, wb, xqb, ya, yb, n_a, n_b, k_dim); return 0;
        case 12: df2_pair_q8_nt_k<12><<<g, th, 0, s>>>(wa, wb, xqb, ya, yb, n_a, n_b, k_dim); return 0;
        case 13: df2_pair_q8_nt_k<13><<<g, th, 0, s>>>(wa, wb, xqb, ya, yb, n_a, n_b, k_dim); return 0;
        case 14: df2_pair_q8_nt_k<14><<<g, th, 0, s>>>(wa, wb, xqb, ya, yb, n_a, n_b, k_dim); return 0;
        case 15: df2_pair_q8_nt_k<15><<<g, th, 0, s>>>(wa, wb, xqb, ya, yb, n_a, n_b, k_dim); return 0;
        case 16: df2_pair_q8_nt_k<16><<<g, th, 0, s>>>(wa, wb, xqb, ya, yb, n_a, n_b, k_dim); return 0;
        default: return 1;
    }
}

extern "C" int rad_dflash2_gu_act_q8_rocm(hipStream_t s, const uint8_t* w_gate, const uint8_t* w_up, const void* xq, void* act_q8, int n_ff, int k_dim, int b, int act_kind) {
    if (k_dim <= 0 || (n_ff & 31) != 0 || (k_dim & 31) != 0 || b < 1) return 1;
    if (b >= df2_q8_wmma_min_b() && b <= 128 && rad_rocm_gu_act_q8_wmma_b16_32(s, w_gate, w_up, xq, act_q8, n_ff, k_dim, b, act_kind) == 0) return 0;
    if (b > 16) return 1;
    dim3 g((n_ff + 31) / 32, 1), th(512), th1024(1024);
    const df2_q8_1_blk* xqb = reinterpret_cast<const df2_q8_1_blk*>(xq);
    df2_q8_1_blk* oqb = reinterpret_cast<df2_q8_1_blk*>(act_q8);
    switch (b) {
        case 1: df2_gu_act_q8_nt_k<1><<<g, th, 0, s>>>(w_gate, w_up, xqb, oqb, n_ff, k_dim, act_kind); return 0;
        case 2: df2_gu_act_q8_nt_k<2><<<g, th, 0, s>>>(w_gate, w_up, xqb, oqb, n_ff, k_dim, act_kind); return 0;
        case 3: df2_gu_act_q8_nt_k<3><<<g, th, 0, s>>>(w_gate, w_up, xqb, oqb, n_ff, k_dim, act_kind); return 0;
        case 4: df2_gu_act_q8_nt_k<4><<<g, th, 0, s>>>(w_gate, w_up, xqb, oqb, n_ff, k_dim, act_kind); return 0;
        case 5: df2_gu_act_q8_nt_k<5><<<g, th, 0, s>>>(w_gate, w_up, xqb, oqb, n_ff, k_dim, act_kind); return 0;
        case 6: df2_gu_act_q8_nt_r1_k<6><<<g, th1024, 0, s>>>(w_gate, w_up, xqb, oqb, n_ff, k_dim, act_kind); return 0;
        case 7: df2_gu_act_q8_nt_r1_k<7><<<g, th1024, 0, s>>>(w_gate, w_up, xqb, oqb, n_ff, k_dim, act_kind); return 0;
        case 8: df2_gu_act_q8_nt_r1_k<8><<<g, th1024, 0, s>>>(w_gate, w_up, xqb, oqb, n_ff, k_dim, act_kind); return 0;
        case 9: df2_gu_act_q8_nt_r1_k<9><<<g, th1024, 0, s>>>(w_gate, w_up, xqb, oqb, n_ff, k_dim, act_kind); return 0;
        case 10: df2_gu_act_q8_nt_r1_k<10><<<g, th1024, 0, s>>>(w_gate, w_up, xqb, oqb, n_ff, k_dim, act_kind); return 0;
        case 11: df2_gu_act_q8_nt_r1_k<11><<<g, th1024, 0, s>>>(w_gate, w_up, xqb, oqb, n_ff, k_dim, act_kind); return 0;
        case 12: df2_gu_act_q8_nt_r1_k<12><<<g, th1024, 0, s>>>(w_gate, w_up, xqb, oqb, n_ff, k_dim, act_kind); return 0;
        case 13: df2_gu_act_q8_nt_r1_k<13><<<g, th1024, 0, s>>>(w_gate, w_up, xqb, oqb, n_ff, k_dim, act_kind); return 0;
        case 14: df2_gu_act_q8_nt_r1_k<14><<<g, th1024, 0, s>>>(w_gate, w_up, xqb, oqb, n_ff, k_dim, act_kind); return 0;
        case 15: df2_gu_act_q8_nt_r1_k<15><<<g, th1024, 0, s>>>(w_gate, w_up, xqb, oqb, n_ff, k_dim, act_kind); return 0;
        case 16: df2_gu_act_q8_nt_r1_k<16><<<g, th1024, 0, s>>>(w_gate, w_up, xqb, oqb, n_ff, k_dim, act_kind); return 0;
        default: return 1;
    }
}
