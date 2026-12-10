#include "rad_wmma_common.cuh"
#include <stdlib.h>

static constexpr float EXL3_I8_GRID_STEP_DIV128 = (4.0f * 887.0f / 131072.0f) * (1.0f / 128.0f);

static __device__ __forceinline__ int32_t exl3_i8_decode_quad(uint32_t s0, uint32_t s1, uint32_t s2, uint32_t s3) {
    uint32_t b0 = (__builtin_amdgcn_sad_u8(__umul24(s0, 0x00DCD12Du), 0u, 515u) >> 2) & 0xFFu;
    uint32_t b1 = (__builtin_amdgcn_sad_u8(__umul24(s1, 0x00DCD12Du), 0u, 515u) >> 2) & 0xFFu;
    uint32_t b2 = (__builtin_amdgcn_sad_u8(__umul24(s2, 0x00DCD12Du), 0u, 515u) >> 2) & 0xFFu;
    uint32_t b3 = (__builtin_amdgcn_sad_u8(__umul24(s3, 0x00DCD12Du), 0u, 515u) >> 2) & 0xFFu;
    return (int32_t)(b0 | (b1 << 8) | (b2 << 16) | (b3 << 24));
}

static __device__ __forceinline__ wmma_i2_v exl3_i8_decode_b4_word(uint32_t w1, int lane) {
    uint32_t w0 = (uint32_t)__shfl((int)w1, (lane - 1) & 31, 32);
    uint32_t s0 = __builtin_amdgcn_alignbit(w0, w1, 28) & 0xFFFFu;
    uint32_t s1 = __builtin_amdgcn_alignbit(w0, w1, 24) & 0xFFFFu;
    uint32_t s2 = __builtin_amdgcn_alignbit(w0, w1, 20) & 0xFFFFu;
    uint32_t s3 = w1 >> 16;
    uint32_t s4 = (w1 >> 12) & 0xFFFFu;
    uint32_t s5 = (w1 >> 8) & 0xFFFFu;
    uint32_t s6 = (w1 >> 4) & 0xFFFFu;
    uint32_t s7 = w1 & 0xFFFFu;
    return {exl3_i8_decode_quad(s0, s1, s2, s3), exl3_i8_decode_quad(s4, s5, s6, s7)};
}

template<int BITS>
static __device__ __forceinline__ wmma_i2_v exl3_i8_decode_tile(const uint32_t* __restrict__ tw, int lane) {
    if constexpr (BITS == 4) {
        return exl3_i8_decode_b4_word(tw[lane], lane);
    } else if constexpr (BITS == 6) {
        uint32_t wi0 = (lane == 0) ? 47u : (((uint32_t)lane * 3u - 1u) >> 1);
        uint32_t wi1 = (wi0 == 47u) ? 0u : (wi0 + 1u);
        uint32_t w0 = tw[wi0];
        uint32_t w1 = tw[wi1];
        if (lane & 1) {
            uint32_t s0 = (w0 >> 10) & 0xFFFFu;
            uint32_t s1 = (w0 >> 4) & 0xFFFFu;
            uint32_t s2 = __builtin_amdgcn_alignbit(w0, w1, 30) & 0xFFFFu;
            uint32_t s3 = __builtin_amdgcn_alignbit(w0, w1, 24) & 0xFFFFu;
            uint32_t s4 = __builtin_amdgcn_alignbit(w0, w1, 18) & 0xFFFFu;
            uint32_t s5 = (w1 >> 12) & 0xFFFFu;
            uint32_t s6 = (w1 >> 6) & 0xFFFFu;
            uint32_t s7 = w1 & 0xFFFFu;
            return {exl3_i8_decode_quad(s0, s1, s2, s3), exl3_i8_decode_quad(s4, s5, s6, s7)};
        } else {
            uint32_t wi2 = (wi1 == 47u) ? 0u : (wi1 + 1u);
            uint32_t w2 = tw[wi2];
            uint32_t s0 = __builtin_amdgcn_alignbit(w0, w1, 26) & 0xFFFFu;
            uint32_t s1 = __builtin_amdgcn_alignbit(w0, w1, 20) & 0xFFFFu;
            uint32_t s2 = (w1 >> 14) & 0xFFFFu;
            uint32_t s3 = (w1 >> 8) & 0xFFFFu;
            uint32_t s4 = (w1 >> 2) & 0xFFFFu;
            uint32_t s5 = __builtin_amdgcn_alignbit(w1, w2, 28) & 0xFFFFu;
            uint32_t s6 = __builtin_amdgcn_alignbit(w1, w2, 22) & 0xFFFFu;
            uint32_t s7 = w2 >> 16;
            return {exl3_i8_decode_quad(s0, s1, s2, s3), exl3_i8_decode_quad(s4, s5, s6, s7)};
        }
    } else {
        constexpr uint32_t NBITS = 256u * (uint32_t)BITS;
        constexpr uint32_t NWORDS = 8u * (uint32_t)BITS;
        uint32_t st[8];
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            uint32_t t = (uint32_t)(lane * 8 + j);
            uint32_t p0 = ((t + 1u) * (uint32_t)BITS + NBITS - 16u) % NBITS;
            uint32_t wi = p0 >> 5;
            uint32_t wi1 = (wi + 1u >= NWORDS) ? 0u : (wi + 1u);
            uint32_t bit = p0 & 31u;
            uint32_t hi = tw[wi];
            uint32_t lo = tw[wi1];
            st[j] = (bit <= 16u) ? ((hi >> (16u - bit)) & 0xFFFFu) : (__builtin_amdgcn_alignbit(hi, lo, 48u - bit) & 0xFFFFu);
        }
        return {exl3_i8_decode_quad(st[0], st[1], st[2], st[3]), exl3_i8_decode_quad(st[4], st[5], st[6], st[7])};
    }
}

static __device__ __forceinline__ wmma_i2_v exl3_i8_decode_tile_rt(const uint32_t* __restrict__ tw, int lane, int bits) {
    if (bits == 4) return exl3_i8_decode_tile<4>(tw, lane);
    if (bits == 6) return exl3_i8_decode_tile<6>(tw, lane);
    uint32_t nbits = 256u * (uint32_t)bits;
    uint32_t nwords = 8u * (uint32_t)bits;
    uint32_t st[8];
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        uint32_t t = (uint32_t)(lane * 8 + j);
        uint32_t p0 = ((t + 1u) * (uint32_t)bits + nbits - 16u) % nbits;
        uint32_t wi = p0 >> 5;
        uint32_t wi1 = (wi + 1u >= nwords) ? 0u : (wi + 1u);
        uint32_t bit = p0 & 31u;
        uint32_t hi = tw[wi];
        uint32_t lo = tw[wi1];
        st[j] = (bit <= 16u) ? ((hi >> (16u - bit)) & 0xFFFFu) : (__builtin_amdgcn_alignbit(hi, lo, 48u - bit) & 0xFFFFu);
    }
    return {exl3_i8_decode_quad(st[0], st[1], st[2], st[3]), exl3_i8_decode_quad(st[4], st[5], st[6], st[7])};
}

static __device__ __forceinline__ void exl3_load_half4(const __half* __restrict__ p, float out[4]) {
    const __half2* p2 = reinterpret_cast<const __half2*>(p);
    float2 a = __half22float2(p2[0]);
    float2 b = __half22float2(p2[1]);
    out[0] = a.x; out[1] = a.y; out[2] = b.x; out[3] = b.y;
}

static __device__ __forceinline__ void exl3_fwht128_wave_unnorm(float v[4], int lane) {
    float a0 = v[0] + v[1];
    float b0 = v[0] - v[1];
    float a1 = v[2] + v[3];
    float b1 = v[2] - v[3];
    v[0] = a0 + a1;
    v[1] = b0 + b1;
    v[2] = a0 - a1;
    v[3] = b0 - b1;
#pragma unroll
    for (int mask = 1; mask <= 16; mask <<= 1) {
        bool neg = (lane & mask) != 0;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            float p = __shfl_xor(v[i], mask, 32);
            v[i] = neg ? (p - v[i]) : (v[i] + p);
        }
    }
}

static __device__ __forceinline__ void exl3_quant_chunk128_wave(
    float v[4], int lane, int32_t* __restrict__ dst_q32, float* __restrict__ dst_scale
) {
    exl3_fwht128_wave_unnorm(v, lane);
    float amax = fmaxf(fmaxf(fabsf(v[0]), fabsf(v[1])), fmaxf(fabsf(v[2]), fabsf(v[3])));
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) amax = fmaxf(amax, __shfl_xor(amax, off, 32));
    float inv = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
    int8_t q0 = (int8_t)max(-127, min(127, __float2int_rn(v[0] * inv)));
    int8_t q1 = (int8_t)max(-127, min(127, __float2int_rn(v[1] * inv)));
    int8_t q2 = (int8_t)max(-127, min(127, __float2int_rn(v[2] * inv)));
    int8_t q3 = (int8_t)max(-127, min(127, __float2int_rn(v[3] * inv)));
    dst_q32[lane] = w_p4i8_top(q0, q1, q2, q3);
    if (lane == 0) *dst_scale = (amax * (1.0f / 127.0f)) * EXL3_I8_GRID_STEP_DIV128;
}

__global__ void rad_rocm_exl3_prep_x_k(
    const float* __restrict__ x_f32,
    const __half* __restrict__ suh,
    int32_t* __restrict__ xq_out,
    float* __restrict__ xs_out,
    int k_dim, int b_cnt
) {
    int kb = blockIdx.x;
    int t = blockIdx.y;
    int lane = threadIdx.x;
    int k_chunks = k_dim >> 7;
    if (kb >= k_chunks || t >= b_cnt) return;
    int k_off = kb * 128 + lane * 4;
    float s[4];
    exl3_load_half4(suh + k_off, s);
    float4 xv = *reinterpret_cast<const float4*>(x_f32 + (size_t)t * k_dim + k_off);
    float v[4] = {xv.x * s[0], xv.y * s[1], xv.z * s[2], xv.w * s[3]};
    size_t chunk_id = (size_t)t * (size_t)k_chunks + (size_t)kb;
    exl3_quant_chunk128_wave(v, lane, xq_out + chunk_id * 32u, xs_out + chunk_id);
}

template<int BITS>
__global__ __launch_bounds__(256, 3) void rad_rocm_gemm_exl3_i8_pq_b8_k(
    const uint8_t* __restrict__ w_packed,
    const int32_t* __restrict__ xq_in,
    const float* __restrict__ xs_in,
    float* __restrict__ y_f32,
    int n_out, int k_dim, int b_cnt
) {
    int nb = blockIdx.x;
    if (nb * 128 >= n_out) return;
    int tid = threadIdx.x;
    int wid = tid >> 5;
    int lane = tid & 31;
    int col = lane & 15;
    int half = lane >> 4;

    int k_tiles = k_dim >> 4;
    int n_tiles = n_out >> 4;
    int k_chunks = k_dim >> 7;
    constexpr size_t tile_bytes = (size_t)BITS * 32u;
    constexpr size_t k_row_stride = 8u * tile_bytes;

    float acc[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    const uint8_t* tr_col = w_packed + (size_t)nb * (size_t)k_tiles * k_row_stride + (size_t)wid * tile_bytes;
    int t_load = (col < b_cnt) ? col : 0;
    const int32_t* xq_row = xq_in + (size_t)t_load * (size_t)k_chunks * 32u;

    for (int kb = 0; kb < k_chunks; ++kb) {
        wmma_i8_v ci = {0, 0, 0, 0, 0, 0, 0, 0};
        const int32_t* xq_kb = xq_row + (size_t)kb * 32u + half * 2;
        const uint8_t* tr_kb = tr_col + (size_t)(kb * 8) * k_row_stride;
        if constexpr (BITS == 4) {
            uint32_t w_cur = reinterpret_cast<const uint32_t*>(tr_kb)[lane];
#pragma unroll
            for (int kt_sub = 0; kt_sub < 8; ++kt_sub) {
                uint32_t w_next = (kt_sub < 7) ? reinterpret_cast<const uint32_t*>(tr_kb + (size_t)(kt_sub + 1) * k_row_stride)[lane] : 0u;
                wmma_i2_v b_frag = exl3_i8_decode_b4_word(w_cur, lane);
                int qidx = kt_sub * 4;
                wmma_i2_v a_frag = {xq_kb[qidx], xq_kb[qidx + 1]};
                ci = rad_wmma_i32_16x16x16_iu8(true, a_frag, true, b_frag, ci, false);
                w_cur = w_next;
            }
        } else {
#pragma unroll
            for (int kt_sub = 0; kt_sub < 8; ++kt_sub) {
                const uint32_t* tw = reinterpret_cast<const uint32_t*>(tr_kb + (size_t)kt_sub * k_row_stride);
                wmma_i2_v b_frag = exl3_i8_decode_tile<BITS>(tw, lane);
                int qidx = kt_sub * 4;
                wmma_i2_v a_frag = {xq_kb[qidx], xq_kb[qidx + 1]};
                ci = rad_wmma_i32_16x16x16_iu8(true, a_frag, true, b_frag, ci, false);
            }
        }
        if (half == 0) {
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                if (i < b_cnt) {
                    float sc = xs_in[(size_t)i * (size_t)k_chunks + (size_t)kb];
                    acc[i] = fmaf((float)ci[i], sc, acc[i]);
                }
            }
        }
    }

    __shared__ float sm_y[8][129];
    if (half == 0) {
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            if (i < b_cnt) sm_y[i][wid * 16 + col] = acc[i];
        }
    }
    __syncthreads();

    if (wid < b_cnt) {
        size_t tr_bytes = (size_t)k_tiles * (size_t)n_tiles * tile_bytes;
        const __half* svh = reinterpret_cast<const __half*>(w_packed + tr_bytes) + k_dim + nb * 128;
        float sv[4];
        exl3_load_half4(svh + lane * 4, sv);
        float v[4] = {
            sm_y[wid][lane * 4 + 0],
            sm_y[wid][lane * 4 + 1],
            sm_y[wid][lane * 4 + 2],
            sm_y[wid][lane * 4 + 3]
        };
        exl3_fwht128_wave_unnorm(v, lane);
        float4 out4 = make_float4(v[0] * sv[0], v[1] * sv[1], v[2] * sv[2], v[3] * sv[3]);
        *reinterpret_cast<float4*>(y_f32 + (size_t)wid * n_out + nb * 128 + lane * 4) = out4;
    }
}

template<int BITS>
__global__ __launch_bounds__(256, 3) void rad_rocm_gemm_exl3_i8_splitk_fused_b8_k(
    const uint8_t* __restrict__ w_packed,
    const float* __restrict__ x_f32,
    float* __restrict__ part,
    int n_out, int k_dim, int b_cnt, int n_splits
) {
    int nb = blockIdx.x;
    int sp = blockIdx.y;
    if (nb * 128 >= n_out || sp >= n_splits) return;
    int tid = threadIdx.x;
    int wid = tid >> 5;
    int lane = tid & 31;
    int col = lane & 15;
    int half = lane >> 4;

    int k_tiles = k_dim >> 4;
    int n_tiles = n_out >> 4;
    int k_chunks = k_dim >> 7;
    int per_sp = (k_chunks + n_splits - 1) / n_splits;
    int kb0 = sp * per_sp;
    int kb1 = min(k_chunks, kb0 + per_sp);
    int n_kb = kb1 - kb0;
    if (n_kb <= 0) return;

    constexpr size_t tile_bytes = (size_t)BITS * 32u;
    constexpr size_t k_row_stride = 8u * tile_bytes;
    size_t tr_bytes = (size_t)k_tiles * (size_t)n_tiles * tile_bytes;
    const __half* suh = reinterpret_cast<const __half*>(w_packed + tr_bytes);

    __shared__ int32_t sm_xq[4][8][32];
    __shared__ float sm_xs[4][8];

    int total_work = n_kb * b_cnt;
    for (int idx = wid; idx < total_work; idx += 8) {
        int lk = idx / b_cnt;
        int lt = idx - lk * b_cnt;
        int k_off = (kb0 + lk) * 128 + lane * 4;
        float s[4];
        exl3_load_half4(suh + k_off, s);
        float4 xv = *reinterpret_cast<const float4*>(x_f32 + (size_t)lt * k_dim + k_off);
        float v[4] = {xv.x * s[0], xv.y * s[1], xv.z * s[2], xv.w * s[3]};
        exl3_quant_chunk128_wave(v, lane, sm_xq[lk][lt], &sm_xs[lk][lt]);
    }
    __syncthreads();

    const uint8_t* tr_col = w_packed + (size_t)nb * (size_t)k_tiles * k_row_stride + (size_t)wid * tile_bytes;
    int t_load = (col < b_cnt) ? col : 0;
    float acc[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};

    for (int lk = 0; lk < n_kb; ++lk) {
        wmma_i8_v ci = {0, 0, 0, 0, 0, 0, 0, 0};
        const uint8_t* tr_kb = tr_col + (size_t)((kb0 + lk) * 8) * k_row_stride;
        if constexpr (BITS == 4) {
            uint32_t w_cur = reinterpret_cast<const uint32_t*>(tr_kb)[lane];
#pragma unroll
            for (int kt_sub = 0; kt_sub < 8; ++kt_sub) {
                uint32_t w_nxt = (kt_sub < 7) ? reinterpret_cast<const uint32_t*>(tr_kb + (size_t)(kt_sub + 1) * k_row_stride)[lane] : 0u;
                wmma_i2_v b_frag = exl3_i8_decode_b4_word(w_cur, lane);
                int qidx = kt_sub * 4 + half * 2;
                wmma_i2_v a_frag = {sm_xq[lk][t_load][qidx], sm_xq[lk][t_load][qidx + 1]};
                ci = rad_wmma_i32_16x16x16_iu8(true, a_frag, true, b_frag, ci, false);
                w_cur = w_nxt;
            }
        } else {
#pragma unroll
            for (int kt_sub = 0; kt_sub < 8; ++kt_sub) {
                const uint32_t* tw = reinterpret_cast<const uint32_t*>(tr_kb + (size_t)kt_sub * k_row_stride);
                wmma_i2_v b_frag = exl3_i8_decode_tile<BITS>(tw, lane);
                int qidx = kt_sub * 4 + half * 2;
                wmma_i2_v a_frag = {sm_xq[lk][t_load][qidx], sm_xq[lk][t_load][qidx + 1]};
                ci = rad_wmma_i32_16x16x16_iu8(true, a_frag, true, b_frag, ci, false);
            }
        }
        if (half == 0) {
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                if (i < b_cnt) acc[i] = fmaf((float)ci[i], sm_xs[lk][i], acc[i]);
            }
        }
    }

    if (half == 0) {
        int out_col = nb * 128 + wid * 16 + col;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            if (i < b_cnt) {
                part[((size_t)i * n_splits + (size_t)sp) * n_out + out_col] = acc[i];
            }
        }
    }
}

__global__ void rad_rocm_gemm_exl3_i8_splitk_reduce_b8_k(
    const float* __restrict__ part,
    const __half* __restrict__ svh,
    float* __restrict__ y_f32,
    int n_out, int b_cnt, int n_splits
) {
    int nb = blockIdx.x;
    int wid = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    if (nb * 128 >= n_out || wid >= b_cnt) return;
    int c0 = nb * 128 + lane * 4;
    float v[4] = {0.f, 0.f, 0.f, 0.f};
    size_t base = (size_t)wid * n_splits * n_out + c0;
    for (int sp = 0; sp < n_splits; ++sp) {
        float4 p = *reinterpret_cast<const float4*>(part + base + (size_t)sp * n_out);
        v[0] += p.x; v[1] += p.y; v[2] += p.z; v[3] += p.w;
    }
    exl3_fwht128_wave_unnorm(v, lane);
    float sv[4];
    exl3_load_half4(svh + c0, sv);
    float4 out4 = make_float4(v[0] * sv[0], v[1] * sv[1], v[2] * sv[2], v[3] * sv[3]);
    *reinterpret_cast<float4*>(y_f32 + (size_t)wid * n_out + c0) = out4;
}

template<int BITS>
__global__ void rad_rocm_gemm_exl3_i8_fused_k(
    const uint8_t* __restrict__ w_packed,
    const float* __restrict__ x_f32,
    float* __restrict__ y_f32,
    int n_out, int k_dim, int b_cnt
) {
    int nb = blockIdx.x;
    if (nb * 128 >= n_out) return;
    int tid = threadIdx.x;
    int wid = tid >> 5;
    int lane = tid & 31;
    int col = lane & 15;
    int half = lane >> 4;

    int k_tiles = k_dim >> 4;
    int n_tiles = n_out >> 4;
    int k_chunks = k_dim >> 7;
    constexpr size_t tile_bytes = (size_t)BITS * 32u;
    constexpr size_t k_row_stride = 8u * tile_bytes;
    size_t tr_bytes = (size_t)k_tiles * (size_t)n_tiles * tile_bytes;
    const __half* suh = reinterpret_cast<const __half*>(w_packed + tr_bytes);
    const __half* svh = suh + k_dim + nb * 128;

    __shared__ union {
        struct {
            int32_t xq[4][16][32];
            float xs[4][16];
        } q;
        float y[16][129];
    } sm;

    int total_work = k_chunks * b_cnt;
    for (int idx = wid; idx < total_work; idx += 8) {
        int kb = idx / b_cnt;
        int lt = idx - kb * b_cnt;
        int k_off = kb * 128 + lane * 4;
        float s[4];
        exl3_load_half4(suh + k_off, s);
        float4 xv = *reinterpret_cast<const float4*>(x_f32 + (size_t)lt * k_dim + k_off);
        float v[4] = {xv.x * s[0], xv.y * s[1], xv.z * s[2], xv.w * s[3]};
        exl3_quant_chunk128_wave(v, lane, sm.q.xq[kb][lt], &sm.q.xs[kb][lt]);
    }
    __syncthreads();

    float acc[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    const uint8_t* tr_col = w_packed + (size_t)nb * (size_t)k_tiles * k_row_stride + (size_t)wid * tile_bytes;
    int t_load = (col < b_cnt) ? col : 0;

    for (int kb = 0; kb < k_chunks; ++kb) {
        wmma_i8_v ci = {0, 0, 0, 0, 0, 0, 0, 0};
        const uint8_t* tr_kb = tr_col + (size_t)(kb * 8) * k_row_stride;
        if constexpr (BITS == 4) {
            uint32_t w_cur = reinterpret_cast<const uint32_t*>(tr_kb)[lane];
#pragma unroll
            for (int kt_sub = 0; kt_sub < 8; ++kt_sub) {
                uint32_t w_nxt = (kt_sub < 7) ? reinterpret_cast<const uint32_t*>(tr_kb + (size_t)(kt_sub + 1) * k_row_stride)[lane] : 0u;
                wmma_i2_v b_frag = exl3_i8_decode_b4_word(w_cur, lane);
                int qidx = kt_sub * 4 + half * 2;
                wmma_i2_v a_frag = {sm.q.xq[kb][t_load][qidx], sm.q.xq[kb][t_load][qidx + 1]};
                ci = rad_wmma_i32_16x16x16_iu8(true, a_frag, true, b_frag, ci, false);
                w_cur = w_nxt;
            }
        } else {
#pragma unroll
            for (int kt_sub = 0; kt_sub < 8; ++kt_sub) {
                const uint32_t* tw = reinterpret_cast<const uint32_t*>(tr_kb + (size_t)kt_sub * k_row_stride);
                wmma_i2_v b_frag = exl3_i8_decode_tile<BITS>(tw, lane);
                int qidx = kt_sub * 4 + half * 2;
                wmma_i2_v a_frag = {sm.q.xq[kb][t_load][qidx], sm.q.xq[kb][t_load][qidx + 1]};
                ci = rad_wmma_i32_16x16x16_iu8(true, a_frag, true, b_frag, ci, false);
            }
        }
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            int lt = half * 8 + i;
            if (lt < b_cnt) acc[i] = fmaf((float)ci[i], sm.q.xs[kb][lt], acc[i]);
        }
    }
    __syncthreads();

#pragma unroll
    for (int i = 0; i < 8; ++i) {
        int lt = half * 8 + i;
        if (lt < b_cnt) sm.y[lt][wid * 16 + col] = acc[i];
    }
    __syncthreads();

    float sv[4];
    exl3_load_half4(svh + lane * 4, sv);
    for (int lt = wid; lt < b_cnt; lt += 8) {
        float v[4] = {
            sm.y[lt][lane * 4 + 0],
            sm.y[lt][lane * 4 + 1],
            sm.y[lt][lane * 4 + 2],
            sm.y[lt][lane * 4 + 3]
        };
        exl3_fwht128_wave_unnorm(v, lane);
        float4 out4 = make_float4(v[0] * sv[0], v[1] * sv[1], v[2] * sv[2], v[3] * sv[3]);
        *reinterpret_cast<float4*>(y_f32 + (size_t)lt * n_out + nb * 128 + lane * 4) = out4;
    }
}

template<int BITS>
__global__ void rad_rocm_gemm_exl3_i8_splitk_fused_k(
    const uint8_t* __restrict__ w_packed,
    const float* __restrict__ x_f32,
    float* __restrict__ part,
    int n_out, int k_dim, int b_cnt, int n_splits
) {
    int nb = blockIdx.x;
    int sp = blockIdx.y;
    if (nb * 128 >= n_out || sp >= n_splits) return;
    int tid = threadIdx.x;
    int wid = tid >> 5;
    int lane = tid & 31;
    int col = lane & 15;
    int half = lane >> 4;

    int k_tiles = k_dim >> 4;
    int n_tiles = n_out >> 4;
    int k_chunks = k_dim >> 7;
    int per_sp = (k_chunks + n_splits - 1) / n_splits;
    int kb0 = sp * per_sp;
    int kb1 = min(k_chunks, kb0 + per_sp);
    int n_kb = kb1 - kb0;
    if (n_kb <= 0) return;

    constexpr size_t tile_bytes = (size_t)BITS * 32u;
    constexpr size_t k_row_stride = 8u * tile_bytes;
    size_t tr_bytes = (size_t)k_tiles * (size_t)n_tiles * tile_bytes;
    const __half* suh = reinterpret_cast<const __half*>(w_packed + tr_bytes);

    __shared__ int32_t sm_xq[4][16][32];
    __shared__ float sm_xs[4][16];

    int total_work = n_kb * b_cnt;
    for (int idx = wid; idx < total_work; idx += 8) {
        int lk = idx / b_cnt;
        int lt = idx - lk * b_cnt;
        int k_off = (kb0 + lk) * 128 + lane * 4;
        float s[4];
        exl3_load_half4(suh + k_off, s);
        float4 xv = *reinterpret_cast<const float4*>(x_f32 + (size_t)lt * k_dim + k_off);
        float v[4] = {xv.x * s[0], xv.y * s[1], xv.z * s[2], xv.w * s[3]};
        exl3_quant_chunk128_wave(v, lane, sm_xq[lk][lt], &sm_xs[lk][lt]);
    }
    __syncthreads();

    const uint8_t* tr_col = w_packed + (size_t)nb * (size_t)k_tiles * k_row_stride + (size_t)wid * tile_bytes;
    int t_load = (col < b_cnt) ? col : 0;
    float acc[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};

    for (int lk = 0; lk < n_kb; ++lk) {
        wmma_i8_v ci = {0, 0, 0, 0, 0, 0, 0, 0};
        const uint8_t* tr_kb = tr_col + (size_t)((kb0 + lk) * 8) * k_row_stride;
        if constexpr (BITS == 4) {
            uint32_t w_cur = reinterpret_cast<const uint32_t*>(tr_kb)[lane];
#pragma unroll
            for (int kt_sub = 0; kt_sub < 8; ++kt_sub) {
                uint32_t w_nxt = (kt_sub < 7) ? reinterpret_cast<const uint32_t*>(tr_kb + (size_t)(kt_sub + 1) * k_row_stride)[lane] : 0u;
                wmma_i2_v b_frag = exl3_i8_decode_b4_word(w_cur, lane);
                int qidx = kt_sub * 4 + half * 2;
                wmma_i2_v a_frag = {sm_xq[lk][t_load][qidx], sm_xq[lk][t_load][qidx + 1]};
                ci = rad_wmma_i32_16x16x16_iu8(true, a_frag, true, b_frag, ci, false);
                w_cur = w_nxt;
            }
        } else {
#pragma unroll
            for (int kt_sub = 0; kt_sub < 8; ++kt_sub) {
                const uint32_t* tw = reinterpret_cast<const uint32_t*>(tr_kb + (size_t)kt_sub * k_row_stride);
                wmma_i2_v b_frag = exl3_i8_decode_tile<BITS>(tw, lane);
                int qidx = kt_sub * 4 + half * 2;
                wmma_i2_v a_frag = {sm_xq[lk][t_load][qidx], sm_xq[lk][t_load][qidx + 1]};
                ci = rad_wmma_i32_16x16x16_iu8(true, a_frag, true, b_frag, ci, false);
            }
        }
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            int lt = half * 8 + i;
            if (lt < b_cnt) acc[i] = fmaf((float)ci[i], sm_xs[lk][lt], acc[i]);
        }
    }

    int out_col = nb * 128 + wid * 16 + col;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        int lt = half * 8 + i;
        if (lt < b_cnt) {
            part[((size_t)lt * n_splits + (size_t)sp) * n_out + out_col] = acc[i];
        }
    }
}

template<int BITS>
__global__ void rad_rocm_gemm_exl3_i8_pq_k(
    const uint8_t* __restrict__ w_packed,
    const int32_t* __restrict__ xq_in,
    const float* __restrict__ xs_in,
    float* __restrict__ y_f32,
    int n_out, int k_dim, int b_cnt
) {
    int nb = blockIdx.x;
    int t0 = blockIdx.y * 16;
    if (nb * 128 >= n_out || t0 >= b_cnt) return;
    int cnt = min(16, b_cnt - t0);
    int tid = threadIdx.x;
    int wid = tid >> 5;
    int lane = tid & 31;
    int col = lane & 15;
    int half = lane >> 4;

    int k_tiles = k_dim >> 4;
    int n_tiles = n_out >> 4;
    int k_chunks = k_dim >> 7;
    constexpr size_t tile_bytes = (size_t)BITS * 32u;
    constexpr size_t k_row_stride = 8u * tile_bytes;
    size_t tr_bytes = (size_t)k_tiles * (size_t)n_tiles * tile_bytes;
    const __half* svh = reinterpret_cast<const __half*>(w_packed + tr_bytes) + k_dim + nb * 128;

    float acc[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    const uint8_t* tr_col = w_packed + (size_t)nb * (size_t)k_tiles * k_row_stride + (size_t)wid * tile_bytes;
    int t_load = t0 + ((col < cnt) ? col : 0);
    const int32_t* xq_row = xq_in + (size_t)t_load * (size_t)k_chunks * 32u;

    for (int kb = 0; kb < k_chunks; ++kb) {
        wmma_i8_v ci = {0, 0, 0, 0, 0, 0, 0, 0};
        const int32_t* xq_kb = xq_row + (size_t)kb * 32u + half * 2;
        const uint8_t* tr_kb = tr_col + (size_t)(kb * 8) * k_row_stride;
        if constexpr (BITS == 4) {
            uint32_t w_cur = reinterpret_cast<const uint32_t*>(tr_kb)[lane];
#pragma unroll
            for (int kt_sub = 0; kt_sub < 8; ++kt_sub) {
                uint32_t w_next = (kt_sub < 7) ? reinterpret_cast<const uint32_t*>(tr_kb + (size_t)(kt_sub + 1) * k_row_stride)[lane] : 0u;
                wmma_i2_v b_frag = exl3_i8_decode_b4_word(w_cur, lane);
                int qidx = kt_sub * 4;
                wmma_i2_v a_frag = {xq_kb[qidx], xq_kb[qidx + 1]};
                ci = rad_wmma_i32_16x16x16_iu8(true, a_frag, true, b_frag, ci, false);
                w_cur = w_next;
            }
        } else {
#pragma unroll
            for (int kt_sub = 0; kt_sub < 8; ++kt_sub) {
                const uint32_t* tw = reinterpret_cast<const uint32_t*>(tr_kb + (size_t)kt_sub * k_row_stride);
                wmma_i2_v b_frag = exl3_i8_decode_tile<BITS>(tw, lane);
                int qidx = kt_sub * 4;
                wmma_i2_v a_frag = {xq_kb[qidx], xq_kb[qidx + 1]};
                ci = rad_wmma_i32_16x16x16_iu8(true, a_frag, true, b_frag, ci, false);
            }
        }
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            int lt = half * 8 + i;
            if (lt < cnt) {
                float sc = xs_in[(size_t)(t0 + lt) * (size_t)k_chunks + (size_t)kb];
                acc[i] = fmaf((float)ci[i], sc, acc[i]);
            }
        }
    }

    __shared__ float sm_y[16][129];
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        int lt = half * 8 + i;
        if (lt < cnt) sm_y[lt][wid * 16 + col] = acc[i];
    }
    __syncthreads();

    float sv[4];
    exl3_load_half4(svh + lane * 4, sv);
    for (int lt = wid; lt < cnt; lt += 8) {
        float v[4] = {
            sm_y[lt][lane * 4 + 0],
            sm_y[lt][lane * 4 + 1],
            sm_y[lt][lane * 4 + 2],
            sm_y[lt][lane * 4 + 3]
        };
        exl3_fwht128_wave_unnorm(v, lane);
        float4 out4 = make_float4(v[0] * sv[0], v[1] * sv[1], v[2] * sv[2], v[3] * sv[3]);
        *reinterpret_cast<float4*>(y_f32 + (size_t)(t0 + lt) * n_out + nb * 128 + lane * 4) = out4;
    }
}

template<int BITS>
__global__ void rad_rocm_gemm_exl3_i8_m64_k(
    const uint8_t* __restrict__ w_packed,
    const int32_t* __restrict__ xq_in,
    const float* __restrict__ xs_in,
    float* __restrict__ y_f32,
    int n_out, int k_dim, int b_cnt
) {
    int nb = blockIdx.x;
    int t0 = blockIdx.y * 64;
    if (nb * 128 >= n_out || t0 >= b_cnt) return;
    int cnt = min(64, b_cnt - t0);
    int c0 = min(16, cnt);
    int c1 = max(0, min(16, cnt - 16));
    int c2 = max(0, min(16, cnt - 32));
    int c3 = max(0, min(16, cnt - 48));
    int tid = threadIdx.x;
    int wid = tid >> 5;
    int lane = tid & 31;
    int col = lane & 15;
    int half = lane >> 4;

    int k_tiles = k_dim >> 4;
    int n_tiles = n_out >> 4;
    int k_chunks = k_dim >> 7;
    constexpr size_t tile_bytes = (size_t)BITS * 32u;
    constexpr size_t k_row_stride = 8u * tile_bytes;
    size_t tr_bytes = (size_t)k_tiles * (size_t)n_tiles * tile_bytes;
    const __half* svh = reinterpret_cast<const __half*>(w_packed + tr_bytes) + k_dim + nb * 128;

    float acc0[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    float acc1[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    float acc2[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    float acc3[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    const uint8_t* tr_col = w_packed + (size_t)nb * (size_t)k_tiles * k_row_stride + (size_t)wid * tile_bytes;
    const int32_t* xq_r0 = xq_in + (size_t)(t0 + ((col < c0) ? col : 0)) * (size_t)k_chunks * 32u;
    const int32_t* xq_r1 = (c1 > 0) ? (xq_in + (size_t)(t0 + 16 + ((col < c1) ? col : 0)) * (size_t)k_chunks * 32u) : xq_r0;
    const int32_t* xq_r2 = (c2 > 0) ? (xq_in + (size_t)(t0 + 32 + ((col < c2) ? col : 0)) * (size_t)k_chunks * 32u) : xq_r0;
    const int32_t* xq_r3 = (c3 > 0) ? (xq_in + (size_t)(t0 + 48 + ((col < c3) ? col : 0)) * (size_t)k_chunks * 32u) : xq_r0;

    for (int kb = 0; kb < k_chunks; ++kb) {
        wmma_i8_v ci0 = {0, 0, 0, 0, 0, 0, 0, 0};
        wmma_i8_v ci1 = {0, 0, 0, 0, 0, 0, 0, 0};
        wmma_i8_v ci2 = {0, 0, 0, 0, 0, 0, 0, 0};
        wmma_i8_v ci3 = {0, 0, 0, 0, 0, 0, 0, 0};
        size_t q_kb = (size_t)kb * 32u + half * 2;
        const int32_t* xq0 = xq_r0 + q_kb;
        const int32_t* xq1 = xq_r1 + q_kb;
        const int32_t* xq2 = xq_r2 + q_kb;
        const int32_t* xq3 = xq_r3 + q_kb;
        const uint8_t* tr_kb = tr_col + (size_t)(kb * 8) * k_row_stride;
        if constexpr (BITS == 4) {
            uint32_t w_cur = reinterpret_cast<const uint32_t*>(tr_kb)[lane];
#pragma unroll
            for (int kt_sub = 0; kt_sub < 8; ++kt_sub) {
                uint32_t w_nxt = (kt_sub < 7) ? reinterpret_cast<const uint32_t*>(tr_kb + (size_t)(kt_sub + 1) * k_row_stride)[lane] : 0u;
                wmma_i2_v b_frag = exl3_i8_decode_b4_word(w_cur, lane);
                int qidx = kt_sub * 4;
                wmma_i2_v a0 = {xq0[qidx], xq0[qidx + 1]};
                ci0 = rad_wmma_i32_16x16x16_iu8(true, a0, true, b_frag, ci0, false);
                if (c1 > 0) {
                    wmma_i2_v a1 = {xq1[qidx], xq1[qidx + 1]};
                    ci1 = rad_wmma_i32_16x16x16_iu8(true, a1, true, b_frag, ci1, false);
                }
                if (c2 > 0) {
                    wmma_i2_v a2 = {xq2[qidx], xq2[qidx + 1]};
                    ci2 = rad_wmma_i32_16x16x16_iu8(true, a2, true, b_frag, ci2, false);
                }
                if (c3 > 0) {
                    wmma_i2_v a3 = {xq3[qidx], xq3[qidx + 1]};
                    ci3 = rad_wmma_i32_16x16x16_iu8(true, a3, true, b_frag, ci3, false);
                }
                w_cur = w_nxt;
            }
        } else {
#pragma unroll
            for (int kt_sub = 0; kt_sub < 8; ++kt_sub) {
                const uint32_t* tw = reinterpret_cast<const uint32_t*>(tr_kb + (size_t)kt_sub * k_row_stride);
                wmma_i2_v b_frag = exl3_i8_decode_tile<BITS>(tw, lane);
                int qidx = kt_sub * 4;
                wmma_i2_v a0 = {xq0[qidx], xq0[qidx + 1]};
                ci0 = rad_wmma_i32_16x16x16_iu8(true, a0, true, b_frag, ci0, false);
                if (c1 > 0) {
                    wmma_i2_v a1 = {xq1[qidx], xq1[qidx + 1]};
                    ci1 = rad_wmma_i32_16x16x16_iu8(true, a1, true, b_frag, ci1, false);
                }
                if (c2 > 0) {
                    wmma_i2_v a2 = {xq2[qidx], xq2[qidx + 1]};
                    ci2 = rad_wmma_i32_16x16x16_iu8(true, a2, true, b_frag, ci2, false);
                }
                if (c3 > 0) {
                    wmma_i2_v a3 = {xq3[qidx], xq3[qidx + 1]};
                    ci3 = rad_wmma_i32_16x16x16_iu8(true, a3, true, b_frag, ci3, false);
                }
            }
        }
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            int lt = half * 8 + i;
            if (lt < c0) acc0[i] = fmaf((float)ci0[i], xs_in[(size_t)(t0 + lt) * (size_t)k_chunks + (size_t)kb], acc0[i]);
            if (lt < c1) acc1[i] = fmaf((float)ci1[i], xs_in[(size_t)(t0 + 16 + lt) * (size_t)k_chunks + (size_t)kb], acc1[i]);
            if (lt < c2) acc2[i] = fmaf((float)ci2[i], xs_in[(size_t)(t0 + 32 + lt) * (size_t)k_chunks + (size_t)kb], acc2[i]);
            if (lt < c3) acc3[i] = fmaf((float)ci3[i], xs_in[(size_t)(t0 + 48 + lt) * (size_t)k_chunks + (size_t)kb], acc3[i]);
        }
    }

    __shared__ float sm_y[16][129];
    float sv[4];
    exl3_load_half4(svh + lane * 4, sv);

    auto flush_slice = [&](const float a[8], int base_t, int c_n) {
        if (c_n <= 0) return;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            int lt = half * 8 + i;
            if (lt < c_n) sm_y[lt][wid * 16 + col] = a[i];
        }
        __syncthreads();
        for (int lt = wid; lt < c_n; lt += 8) {
            float v[4] = {
                sm_y[lt][lane * 4 + 0],
                sm_y[lt][lane * 4 + 1],
                sm_y[lt][lane * 4 + 2],
                sm_y[lt][lane * 4 + 3]
            };
            exl3_fwht128_wave_unnorm(v, lane);
            float4 out4 = make_float4(v[0] * sv[0], v[1] * sv[1], v[2] * sv[2], v[3] * sv[3]);
            *reinterpret_cast<float4*>(y_f32 + (size_t)(base_t + lt) * n_out + nb * 128 + lane * 4) = out4;
        }
        __syncthreads();
    };
    flush_slice(acc0, t0, c0);
    flush_slice(acc1, t0 + 16, c1);
    flush_slice(acc2, t0 + 32, c2);
    flush_slice(acc3, t0 + 48, c3);
}

template<int BITS>
__global__ void rad_rocm_gemm_exl3_i8_splitk_pq_k(
    const uint8_t* __restrict__ w_packed,
    const int32_t* __restrict__ xq_in,
    const float* __restrict__ xs_in,
    float* __restrict__ part,
    int n_out, int k_dim, int b_cnt, int n_splits
) {
    int nb = blockIdx.x;
    int sp = blockIdx.y;
    if (nb * 128 >= n_out || sp >= n_splits) return;
    int tid = threadIdx.x;
    int wid = tid >> 5;
    int lane = tid & 31;
    int col = lane & 15;
    int half = lane >> 4;

    int k_tiles = k_dim >> 4;
    int k_chunks = k_dim >> 7;
    int per_sp = (k_chunks + n_splits - 1) / n_splits;
    int kb0 = sp * per_sp;
    int kb1 = min(k_chunks, kb0 + per_sp);

    constexpr size_t tile_bytes = (size_t)BITS * 32u;
    constexpr size_t k_row_stride = 8u * tile_bytes;
    const uint8_t* tr_col = w_packed + (size_t)nb * (size_t)k_tiles * k_row_stride + (size_t)wid * tile_bytes;
    int t_load = (col < b_cnt) ? col : 0;
    const int32_t* xq_row = xq_in + (size_t)t_load * (size_t)k_chunks * 32u;

    float acc[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};

    for (int kb = kb0; kb < kb1; ++kb) {
        wmma_i8_v ci = {0, 0, 0, 0, 0, 0, 0, 0};
        const int32_t* xq_kb = xq_row + (size_t)kb * 32u + half * 2;
        const uint8_t* tr_kb = tr_col + (size_t)(kb * 8) * k_row_stride;
        if constexpr (BITS == 4) {
            uint32_t w_cur = reinterpret_cast<const uint32_t*>(tr_kb)[lane];
#pragma unroll
            for (int kt_sub = 0; kt_sub < 8; ++kt_sub) {
                uint32_t w_next = (kt_sub < 7) ? reinterpret_cast<const uint32_t*>(tr_kb + (size_t)(kt_sub + 1) * k_row_stride)[lane] : 0u;
                wmma_i2_v b_frag = exl3_i8_decode_b4_word(w_cur, lane);
                int qidx = kt_sub * 4;
                wmma_i2_v a_frag = {xq_kb[qidx], xq_kb[qidx + 1]};
                ci = rad_wmma_i32_16x16x16_iu8(true, a_frag, true, b_frag, ci, false);
                w_cur = w_next;
            }
        } else {
#pragma unroll
            for (int kt_sub = 0; kt_sub < 8; ++kt_sub) {
                const uint32_t* tw = reinterpret_cast<const uint32_t*>(tr_kb + (size_t)kt_sub * k_row_stride);
                wmma_i2_v b_frag = exl3_i8_decode_tile<BITS>(tw, lane);
                int qidx = kt_sub * 4;
                wmma_i2_v a_frag = {xq_kb[qidx], xq_kb[qidx + 1]};
                ci = rad_wmma_i32_16x16x16_iu8(true, a_frag, true, b_frag, ci, false);
            }
        }
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            int lt = half * 8 + i;
            if (lt < b_cnt) {
                float sc = xs_in[(size_t)lt * (size_t)k_chunks + (size_t)kb];
                acc[i] = fmaf((float)ci[i], sc, acc[i]);
            }
        }
    }

    int out_col = nb * 128 + wid * 16 + col;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        int lt = half * 8 + i;
        if (lt < b_cnt) {
            part[((size_t)lt * n_splits + (size_t)sp) * n_out + out_col] = acc[i];
        }
    }
}

__global__ void rad_rocm_gemm_exl3_i8_splitk_reduce_k(
    const float* __restrict__ part,
    const __half* __restrict__ svh,
    float* __restrict__ y_f32,
    int n_out, int b_cnt, int n_splits
) {
    int nb = blockIdx.x;
    int lt = blockIdx.y;
    int lane = threadIdx.x;
    if (nb * 128 >= n_out || lt >= b_cnt) return;
    int c0 = nb * 128 + lane * 4;
    float v[4] = {0.f, 0.f, 0.f, 0.f};
    size_t base = (size_t)lt * n_splits * n_out + c0;
    for (int sp = 0; sp < n_splits; ++sp) {
        float4 p = *reinterpret_cast<const float4*>(part + base + (size_t)sp * n_out);
        v[0] += p.x; v[1] += p.y; v[2] += p.z; v[3] += p.w;
    }
    exl3_fwht128_wave_unnorm(v, lane);
    float sv[4];
    exl3_load_half4(svh + c0, sv);
    float4 out4 = make_float4(v[0] * sv[0], v[1] * sv[1], v[2] * sv[2], v[3] * sv[3]);
    *reinterpret_cast<float4*>(y_f32 + (size_t)lt * n_out + c0) = out4;
}

__global__ void rad_rocm_gemm_exl3_i8_gen_pq_k(
    const uint8_t* __restrict__ w_packed,
    const int32_t* __restrict__ xq_in,
    const float* __restrict__ xs_in,
    float* __restrict__ y_f32,
    int n_out, int k_dim, int b_cnt, int bits
) {
    int nb = blockIdx.x;
    int t0 = blockIdx.y * 16;
    if (nb * 128 >= n_out || t0 >= b_cnt) return;
    int cnt = min(16, b_cnt - t0);
    int tid = threadIdx.x;
    int wid = tid >> 5;
    int lane = tid & 31;
    int col = lane & 15;
    int half = lane >> 4;

    int k_tiles = k_dim >> 4;
    int n_tiles = n_out >> 4;
    int k_chunks = k_dim >> 7;
    size_t tile_bytes = (size_t)bits * 32u;
    size_t k_row_stride = 8u * tile_bytes;
    size_t tr_bytes = (size_t)k_tiles * (size_t)n_tiles * tile_bytes;
    const __half* svh = reinterpret_cast<const __half*>(w_packed + tr_bytes) + k_dim + nb * 128;

    float acc[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    const uint8_t* tr_col = w_packed + (size_t)nb * (size_t)k_tiles * k_row_stride + (size_t)wid * tile_bytes;
    int t_load = t0 + ((col < cnt) ? col : 0);
    const int32_t* xq_row = xq_in + (size_t)t_load * (size_t)k_chunks * 32u;

    for (int kb = 0; kb < k_chunks; ++kb) {
        wmma_i8_v ci = {0, 0, 0, 0, 0, 0, 0, 0};
        const int32_t* xq_kb = xq_row + (size_t)kb * 32u + half * 2;
        const uint8_t* tr_kb = tr_col + (size_t)(kb * 8) * k_row_stride;
        for (int kt_sub = 0; kt_sub < 8; ++kt_sub) {
            const uint32_t* tw = reinterpret_cast<const uint32_t*>(tr_kb + (size_t)kt_sub * k_row_stride);
            wmma_i2_v b_frag = exl3_i8_decode_tile_rt(tw, lane, bits);
            int qidx = kt_sub * 4;
            wmma_i2_v a_frag = {xq_kb[qidx], xq_kb[qidx + 1]};
            ci = rad_wmma_i32_16x16x16_iu8(true, a_frag, true, b_frag, ci, false);
        }
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            int lt = half * 8 + i;
            if (lt < cnt) {
                float sc = xs_in[(size_t)(t0 + lt) * (size_t)k_chunks + (size_t)kb];
                acc[i] = fmaf((float)ci[i], sc, acc[i]);
            }
        }
    }

    __shared__ float sm_y[16][129];
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        int lt = half * 8 + i;
        if (lt < cnt) sm_y[lt][wid * 16 + col] = acc[i];
    }
    __syncthreads();

    float sv[4];
    exl3_load_half4(svh + lane * 4, sv);
    for (int lt = wid; lt < cnt; lt += 8) {
        float v[4] = {
            sm_y[lt][lane * 4 + 0],
            sm_y[lt][lane * 4 + 1],
            sm_y[lt][lane * 4 + 2],
            sm_y[lt][lane * 4 + 3]
        };
        exl3_fwht128_wave_unnorm(v, lane);
        float4 out4 = make_float4(v[0] * sv[0], v[1] * sv[1], v[2] * sv[2], v[3] * sv[3]);
        *reinterpret_cast<float4*>(y_f32 + (size_t)(t0 + lt) * n_out + nb * 128 + lane * 4) = out4;
    }
}

__global__ void rad_rocm_moe_exl3_prep_gu_k(
    const uint8_t* __restrict__ w_gate_exps,
    const uint8_t* __restrict__ w_up_exps,
    const float* __restrict__ x_f32,
    const int* __restrict__ d_act_exps,
    const int* __restrict__ d_exp_offsets,
    const int* __restrict__ d_exp_pairs,
    const int* __restrict__ d_n_act,
    int32_t* __restrict__ xq_g_out,
    float* __restrict__ xs_g_out,
    int32_t* __restrict__ xq_u_out,
    float* __restrict__ xs_u_out,
    int n_ff, int k_dim, int topk, int n_exp, int total_pairs, int bits_g, int bits_u
) {
    int kb = blockIdx.x;
    int ai = blockIdx.y;
    int lane = threadIdx.x;
    int k_chunks = k_dim >> 7;
    if (kb >= k_chunks || ai >= d_n_act[0]) return;
    int eid = d_act_exps[ai];
    if (eid < 0 || eid >= n_exp) return;
    int p0 = d_exp_offsets[ai];
    int p1 = d_exp_offsets[ai + 1];
    if (p0 < 0 || p1 > total_pairs || p0 >= p1) return;

    int k_tiles = k_dim >> 4;
    int n_tiles = n_ff >> 4;
    size_t su_g_base = (size_t)n_exp * (size_t)k_tiles * (size_t)n_tiles * (size_t)bits_g * 32u;
    size_t su_u_base = (size_t)n_exp * (size_t)k_tiles * (size_t)n_tiles * (size_t)bits_u * 32u;
    const __half* su_g = reinterpret_cast<const __half*>(w_gate_exps + su_g_base) + (size_t)eid * k_dim;
    const __half* su_u = reinterpret_cast<const __half*>(w_up_exps + su_u_base) + (size_t)eid * k_dim;

    int k_off = kb * 128 + lane * 4;
    float sg[4], su[4];
    exl3_load_half4(su_g + k_off, sg);
    exl3_load_half4(su_u + k_off, su);

    for (int p = p0; p < p1; ++p) {
        int pr = d_exp_pairs[p];
        if (pr < 0 || pr >= total_pairs) continue;
        int tok = pr / topk;
        float4 xv = *reinterpret_cast<const float4*>(x_f32 + (size_t)tok * k_dim + k_off);
        float vg[4] = {xv.x * sg[0], xv.y * sg[1], xv.z * sg[2], xv.w * sg[3]};
        float vu[4] = {xv.x * su[0], xv.y * su[1], xv.z * su[2], xv.w * su[3]};
        size_t cid = (size_t)p * (size_t)k_chunks + (size_t)kb;
        exl3_quant_chunk128_wave(vg, lane, xq_g_out + cid * 32u, xs_g_out + cid);
        exl3_quant_chunk128_wave(vu, lane, xq_u_out + cid * 32u, xs_u_out + cid);
    }
}

template<int BITS_G, int BITS_U>
__global__ void rad_rocm_moe_exl3_i8_gu_act_pq_k(
    const uint8_t* __restrict__ w_gate_exps,
    const uint8_t* __restrict__ w_up_exps,
    const int32_t* __restrict__ xq_g_in,
    const float* __restrict__ xs_g_in,
    const int32_t* __restrict__ xq_u_in,
    const float* __restrict__ xs_u_in,
    const int* __restrict__ d_act_exps,
    const int* __restrict__ d_exp_offsets,
    const int* __restrict__ d_exp_pairs,
    const int* __restrict__ d_n_act,
    __half* __restrict__ act_f16,
    int n_ff, int k_dim, int n_exp, int total_pairs, int bits_g_rt, int bits_u_rt, int act_kind
) {
    int nb = blockIdx.x;
    int ai = blockIdx.y;
    if (nb * 128 >= n_ff || ai >= d_n_act[0]) return;
    int eid = d_act_exps[ai];
    if (eid < 0 || eid >= n_exp) return;
    int p0 = d_exp_offsets[ai];
    int p1 = d_exp_offsets[ai + 1];
    if (p0 < 0 || p1 > total_pairs || p0 >= p1) return;

    int tid = threadIdx.x;
    int wid = tid >> 5;
    int lane = tid & 31;
    int col = lane & 15;
    int half = lane >> 4;

    int k_tiles = k_dim >> 4;
    int n_tiles = n_ff >> 4;
    int k_chunks = k_dim >> 7;

    int bg = (BITS_G > 0) ? BITS_G : bits_g_rt;
    int bu = (BITS_U > 0) ? BITS_U : bits_u_rt;
    size_t tb_g = (size_t)bg * 32u;
    size_t stride_g = 8u * tb_g;
    size_t tr_g_exp = (size_t)k_tiles * (size_t)n_tiles * tb_g;
    size_t sv_g_base = (size_t)n_exp * tr_g_exp + (size_t)n_exp * (size_t)k_dim * 2u;
    const uint8_t* tr_g = w_gate_exps + (size_t)eid * tr_g_exp + (size_t)nb * (size_t)k_tiles * stride_g + (size_t)wid * tb_g;
    const __half* sv_g = reinterpret_cast<const __half*>(w_gate_exps + sv_g_base) + (size_t)eid * n_ff + nb * 128;

    size_t tb_u = (size_t)bu * 32u;
    size_t stride_u = 8u * tb_u;
    size_t tr_u_exp = (size_t)k_tiles * (size_t)n_tiles * tb_u;
    size_t sv_u_base = (size_t)n_exp * tr_u_exp + (size_t)n_exp * (size_t)k_dim * 2u;
    const uint8_t* tr_u = w_up_exps + (size_t)eid * tr_u_exp + (size_t)nb * (size_t)k_tiles * stride_u + (size_t)wid * tb_u;
    const __half* sv_u = reinterpret_cast<const __half*>(w_up_exps + sv_u_base) + (size_t)eid * n_ff + nb * 128;

    __shared__ float sm_g[16][129];
    __shared__ float sm_u[16][129];
    __shared__ int sm_pair[16];

    float svg[4], svu[4];
    exl3_load_half4(sv_g + lane * 4, svg);
    exl3_load_half4(sv_u + lane * 4, svu);

    for (int cur = p0; cur < p1; cur += 16) {
        int cnt = min(16, p1 - cur);
        if (tid < cnt) {
            sm_pair[tid] = d_exp_pairs[cur + tid];
        }
        int p_load = cur + ((col < cnt) ? col : 0);
        const int32_t* xqg_row = xq_g_in + (size_t)p_load * (size_t)k_chunks * 32u;
        const int32_t* xqu_row = xq_u_in + (size_t)p_load * (size_t)k_chunks * 32u;

        float acc_g[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
        float acc_u[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};

        for (int kb = 0; kb < k_chunks; ++kb) {
            wmma_i8_v cg = {0, 0, 0, 0, 0, 0, 0, 0};
            wmma_i8_v cu = {0, 0, 0, 0, 0, 0, 0, 0};
            size_t q_off = (size_t)kb * 32u + half * 2;
            const int32_t* xqg_kb = xqg_row + q_off;
            const int32_t* xqu_kb = xqu_row + q_off;
            const uint8_t* trg_kb = tr_g + (size_t)(kb * 8) * stride_g;
            const uint8_t* tru_kb = tr_u + (size_t)(kb * 8) * stride_u;
            if constexpr (BITS_G == 4 && BITS_U == 4) {
                uint32_t wg_cur = reinterpret_cast<const uint32_t*>(trg_kb)[lane];
                uint32_t wu_cur = reinterpret_cast<const uint32_t*>(tru_kb)[lane];
#pragma unroll
                for (int kt_sub = 0; kt_sub < 8; ++kt_sub) {
                    uint32_t wg_nxt = (kt_sub < 7) ? reinterpret_cast<const uint32_t*>(trg_kb + (size_t)(kt_sub + 1) * stride_g)[lane] : 0u;
                    uint32_t wu_nxt = (kt_sub < 7) ? reinterpret_cast<const uint32_t*>(tru_kb + (size_t)(kt_sub + 1) * stride_u)[lane] : 0u;
                    int qidx = kt_sub * 4;
                    wmma_i2_v bg_f = exl3_i8_decode_b4_word(wg_cur, lane);
                    wmma_i2_v ag_f = {xqg_kb[qidx], xqg_kb[qidx + 1]};
                    cg = rad_wmma_i32_16x16x16_iu8(true, ag_f, true, bg_f, cg, false);
                    wmma_i2_v bu_f = exl3_i8_decode_b4_word(wu_cur, lane);
                    wmma_i2_v au_f = {xqu_kb[qidx], xqu_kb[qidx + 1]};
                    cu = rad_wmma_i32_16x16x16_iu8(true, au_f, true, bu_f, cu, false);
                    wg_cur = wg_nxt;
                    wu_cur = wu_nxt;
                }
            } else {
#pragma unroll
                for (int kt_sub = 0; kt_sub < 8; ++kt_sub) {
                    int qidx = kt_sub * 4;
                    const uint32_t* twg = reinterpret_cast<const uint32_t*>(trg_kb + (size_t)kt_sub * stride_g);
                    wmma_i2_v bg_f;
                    if constexpr (BITS_G > 0) bg_f = exl3_i8_decode_tile<BITS_G>(twg, lane);
                    else bg_f = exl3_i8_decode_tile_rt(twg, lane, bg);
                    wmma_i2_v ag_f = {xqg_kb[qidx], xqg_kb[qidx + 1]};
                    cg = rad_wmma_i32_16x16x16_iu8(true, ag_f, true, bg_f, cg, false);

                    const uint32_t* twu = reinterpret_cast<const uint32_t*>(tru_kb + (size_t)kt_sub * stride_u);
                    wmma_i2_v bu_f;
                    if constexpr (BITS_U > 0) bu_f = exl3_i8_decode_tile<BITS_U>(twu, lane);
                    else bu_f = exl3_i8_decode_tile_rt(twu, lane, bu);
                    wmma_i2_v au_f = {xqu_kb[qidx], xqu_kb[qidx + 1]};
                    cu = rad_wmma_i32_16x16x16_iu8(true, au_f, true, bu_f, cu, false);
                }
            }
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                int lt = half * 8 + i;
                if (lt < cnt) {
                    size_t sid = (size_t)(cur + lt) * (size_t)k_chunks + (size_t)kb;
                    acc_g[i] = fmaf((float)cg[i], xs_g_in[sid], acc_g[i]);
                    acc_u[i] = fmaf((float)cu[i], xs_u_in[sid], acc_u[i]);
                }
            }
        }

#pragma unroll
        for (int i = 0; i < 8; ++i) {
            int lt = half * 8 + i;
            if (lt < cnt) {
                sm_g[lt][wid * 16 + col] = acc_g[i];
                sm_u[lt][wid * 16 + col] = acc_u[i];
            }
        }
        __syncthreads();

        for (int lt = wid; lt < cnt; lt += 8) {
            float vg[4] = {
                sm_g[lt][lane * 4 + 0],
                sm_g[lt][lane * 4 + 1],
                sm_g[lt][lane * 4 + 2],
                sm_g[lt][lane * 4 + 3]
            };
            float vu[4] = {
                sm_u[lt][lane * 4 + 0],
                sm_u[lt][lane * 4 + 1],
                sm_u[lt][lane * 4 + 2],
                sm_u[lt][lane * 4 + 3]
            };
            exl3_fwht128_wave_unnorm(vg, lane);
            exl3_fwht128_wave_unnorm(vu, lane);
            float out[4];
#pragma unroll
            for (int k = 0; k < 4; ++k) {
                float g = vg[k] * svg[k];
                float u = vu[k] * svu[k];
                float act = (act_kind == 1)
                    ? (0.5f * g * (1.0f + tanhf(0.7978845608f * (g + 0.044715f * g * g * g))))
                    : (g / (1.0f + __expf(-g)));
                out[k] = act * u;
            }
            int pr = sm_pair[lt];
            if (pr >= 0 && pr < total_pairs) {
                __half2* dst2 = reinterpret_cast<__half2*>(act_f16 + (size_t)pr * n_ff + nb * 128 + lane * 4);
                dst2[0] = __float22half2_rn(make_float2(out[0], out[1]));
                dst2[1] = __float22half2_rn(make_float2(out[2], out[3]));
            }
        }
        if (cur + 16 < p1) __syncthreads();
    }
}

__global__ void rad_rocm_moe_exl3_prep_dn_k(
    const uint8_t* __restrict__ w_down_exps,
    const __half* __restrict__ act_f16,
    const int* __restrict__ d_act_exps,
    const int* __restrict__ d_exp_offsets,
    const int* __restrict__ d_exp_pairs,
    const int* __restrict__ d_n_act,
    int32_t* __restrict__ xq_d_out,
    float* __restrict__ xs_d_out,
    int n_embd, int n_ff, int n_exp, int total_pairs, int bits_d
) {
    int kb = blockIdx.x;
    int ai = blockIdx.y;
    int lane = threadIdx.x;
    int k_chunks = n_ff >> 7;
    if (kb >= k_chunks || ai >= d_n_act[0]) return;
    int eid = d_act_exps[ai];
    if (eid < 0 || eid >= n_exp) return;
    int p0 = d_exp_offsets[ai];
    int p1 = d_exp_offsets[ai + 1];
    if (p0 < 0 || p1 > total_pairs || p0 >= p1) return;

    int k_tiles = n_ff >> 4;
    int n_tiles = n_embd >> 4;
    size_t su_d_base = (size_t)n_exp * (size_t)k_tiles * (size_t)n_tiles * (size_t)bits_d * 32u;
    const __half* su_d = reinterpret_cast<const __half*>(w_down_exps + su_d_base) + (size_t)eid * n_ff;

    int k_off = kb * 128 + lane * 4;
    float s[4];
    exl3_load_half4(su_d + k_off, s);

    for (int p = p0; p < p1; ++p) {
        int pr = d_exp_pairs[p];
        if (pr < 0 || pr >= total_pairs) continue;
        float av[4];
        exl3_load_half4(act_f16 + (size_t)pr * n_ff + k_off, av);
        float v[4] = {av[0] * s[0], av[1] * s[1], av[2] * s[2], av[3] * s[3]};
        size_t cid = (size_t)p * (size_t)k_chunks + (size_t)kb;
        exl3_quant_chunk128_wave(v, lane, xq_d_out + cid * 32u, xs_d_out + cid);
    }
}

template<int BITS_D>
__global__ void rad_rocm_moe_exl3_i8_dn_slots_pq_k(
    const uint8_t* __restrict__ w_down_exps,
    const int32_t* __restrict__ xq_d_in,
    const float* __restrict__ xs_d_in,
    const float* __restrict__ d_wtop,
    const int* __restrict__ d_act_exps,
    const int* __restrict__ d_exp_offsets,
    const int* __restrict__ d_exp_pairs,
    const int* __restrict__ d_n_act,
    __half* __restrict__ slots_f16,
    int n_embd, int n_ff, int n_exp, int total_pairs, int bits_d_rt
) {
    int nb = blockIdx.x;
    int ai = blockIdx.y;
    if (nb * 128 >= n_embd || ai >= d_n_act[0]) return;
    int eid = d_act_exps[ai];
    if (eid < 0 || eid >= n_exp) return;
    int p0 = d_exp_offsets[ai];
    int p1 = d_exp_offsets[ai + 1];
    if (p0 < 0 || p1 > total_pairs || p0 >= p1) return;

    int tid = threadIdx.x;
    int wid = tid >> 5;
    int lane = tid & 31;
    int col = lane & 15;
    int half = lane >> 4;

    int k_tiles = n_ff >> 4;
    int n_tiles = n_embd >> 4;
    int k_chunks = n_ff >> 7;

    int bd = (BITS_D > 0) ? BITS_D : bits_d_rt;
    size_t tb_d = (size_t)bd * 32u;
    size_t stride_d = 8u * tb_d;
    size_t tr_d_exp = (size_t)k_tiles * (size_t)n_tiles * tb_d;
    size_t sv_d_base = (size_t)n_exp * tr_d_exp + (size_t)n_exp * (size_t)n_ff * 2u;
    const uint8_t* tr_d = w_down_exps + (size_t)eid * tr_d_exp + (size_t)nb * (size_t)k_tiles * stride_d + (size_t)wid * tb_d;
    const __half* sv_d = reinterpret_cast<const __half*>(w_down_exps + sv_d_base) + (size_t)eid * n_embd + nb * 128;

    __shared__ float sm_y[16][129];
    __shared__ int sm_pair[16];
    __shared__ float sm_wt[16];

    float sv[4];
    exl3_load_half4(sv_d + lane * 4, sv);

    for (int cur = p0; cur < p1; cur += 16) {
        int cnt = min(16, p1 - cur);
        if (tid < cnt) {
            int pr = d_exp_pairs[cur + tid];
            sm_pair[tid] = pr;
            sm_wt[tid] = (pr >= 0 && pr < total_pairs) ? d_wtop[pr] : 0.0f;
        }
        int p_load = cur + ((col < cnt) ? col : 0);
        const int32_t* xqd_row = xq_d_in + (size_t)p_load * (size_t)k_chunks * 32u;

        float acc[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};

        for (int kb = 0; kb < k_chunks; ++kb) {
            wmma_i8_v ci = {0, 0, 0, 0, 0, 0, 0, 0};
            const int32_t* xqd_kb = xqd_row + (size_t)kb * 32u + half * 2;
            const uint8_t* trd_kb = tr_d + (size_t)(kb * 8) * stride_d;
            if constexpr (BITS_D == 4) {
                uint32_t w_cur = reinterpret_cast<const uint32_t*>(trd_kb)[lane];
#pragma unroll
                for (int kt_sub = 0; kt_sub < 8; ++kt_sub) {
                    uint32_t w_nxt = (kt_sub < 7) ? reinterpret_cast<const uint32_t*>(trd_kb + (size_t)(kt_sub + 1) * stride_d)[lane] : 0u;
                    wmma_i2_v b_frag = exl3_i8_decode_b4_word(w_cur, lane);
                    int qidx = kt_sub * 4;
                    wmma_i2_v a_frag = {xqd_kb[qidx], xqd_kb[qidx + 1]};
                    ci = rad_wmma_i32_16x16x16_iu8(true, a_frag, true, b_frag, ci, false);
                    w_cur = w_nxt;
                }
            } else {
#pragma unroll
                for (int kt_sub = 0; kt_sub < 8; ++kt_sub) {
                    const uint32_t* tw = reinterpret_cast<const uint32_t*>(trd_kb + (size_t)kt_sub * stride_d);
                    wmma_i2_v b_frag;
                    if constexpr (BITS_D > 0) b_frag = exl3_i8_decode_tile<BITS_D>(tw, lane);
                    else b_frag = exl3_i8_decode_tile_rt(tw, lane, bd);
                    int qidx = kt_sub * 4;
                    wmma_i2_v a_frag = {xqd_kb[qidx], xqd_kb[qidx + 1]};
                    ci = rad_wmma_i32_16x16x16_iu8(true, a_frag, true, b_frag, ci, false);
                }
            }
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                int lt = half * 8 + i;
                if (lt < cnt) {
                    float sc = xs_d_in[(size_t)(cur + lt) * (size_t)k_chunks + (size_t)kb];
                    acc[i] = fmaf((float)ci[i], sc, acc[i]);
                }
            }
        }

#pragma unroll
        for (int i = 0; i < 8; ++i) {
            int lt = half * 8 + i;
            if (lt < cnt) sm_y[lt][wid * 16 + col] = acc[i];
        }
        __syncthreads();

        for (int lt = wid; lt < cnt; lt += 8) {
            float v[4] = {
                sm_y[lt][lane * 4 + 0],
                sm_y[lt][lane * 4 + 1],
                sm_y[lt][lane * 4 + 2],
                sm_y[lt][lane * 4 + 3]
            };
            exl3_fwht128_wave_unnorm(v, lane);
            float w = sm_wt[lt];
            int pr = sm_pair[lt];
            if (pr >= 0 && pr < total_pairs) {
                __half2* dst2 = reinterpret_cast<__half2*>(slots_f16 + (size_t)pr * n_embd + nb * 128 + lane * 4);
                dst2[0] = __float22half2_rn(make_float2(v[0] * sv[0] * w, v[1] * sv[1] * w));
                dst2[1] = __float22half2_rn(make_float2(v[2] * sv[2] * w, v[3] * sv[3] * w));
            }
        }
        if (cur + 16 < p1) __syncthreads();
    }
}

__global__ void rad_rocm_moe_exl3_reduce_slots_v4_k(
    const __half* __restrict__ slots_f16,
    float* __restrict__ out_f32,
    int n_embd, int topk, int b_cnt
) {
    int c4 = (blockIdx.x * blockDim.x + threadIdx.x) * 4;
    int t = blockIdx.y;
    if (c4 >= n_embd || t >= b_cnt) return;
    float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
    size_t base = (size_t)t * (size_t)topk * (size_t)n_embd + c4;
    for (int k = 0; k < topk; ++k) {
        const __half2* p2 = reinterpret_cast<const __half2*>(slots_f16 + base + (size_t)k * n_embd);
        float2 a = __half22float2(p2[0]);
        float2 b = __half22float2(p2[1]);
        s0 += a.x; s1 += a.y; s2 += b.x; s3 += b.y;
    }
    *reinterpret_cast<float4*>(out_f32 + (size_t)t * n_embd + c4) = make_float4(s0, s1, s2, s3);
}

__global__ void rad_rocm_moe_exl3_prep_gu_v2_k(
    const uint8_t* __restrict__ w_gate_exps,
    const uint8_t* __restrict__ w_up_exps,
    const float* __restrict__ x_f32,
    const int* __restrict__ d_act_exps,
    const int* __restrict__ d_exp_offsets,
    const int* __restrict__ d_exp_pairs,
    const int* __restrict__ d_n_act,
    int32_t* __restrict__ xq_g_out,
    float* __restrict__ xs_g_out,
    int32_t* __restrict__ xq_u_out,
    float* __restrict__ xs_u_out,
    int n_ff, int k_dim, int topk, int n_exp, int total_pairs, int bits_g, int bits_u
) {
    int wid = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int kb = blockIdx.x * 4 + wid;
    int ai = blockIdx.y;
    int k_chunks = k_dim >> 7;
    if (kb >= k_chunks || ai >= d_n_act[0]) return;
    int eid = d_act_exps[ai];
    if (eid < 0 || eid >= n_exp) return;
    int p0 = d_exp_offsets[ai];
    int p1 = d_exp_offsets[ai + 1];
    if (p0 < 0 || p1 > total_pairs || p0 >= p1) return;

    int k_tiles = k_dim >> 4;
    int n_tiles = n_ff >> 4;
    size_t su_g_base = (size_t)n_exp * (size_t)k_tiles * (size_t)n_tiles * (size_t)bits_g * 32u;
    size_t su_u_base = (size_t)n_exp * (size_t)k_tiles * (size_t)n_tiles * (size_t)bits_u * 32u;
    const __half* su_g = reinterpret_cast<const __half*>(w_gate_exps + su_g_base) + (size_t)eid * k_dim;
    const __half* su_u = reinterpret_cast<const __half*>(w_up_exps + su_u_base) + (size_t)eid * k_dim;

    int k_off = kb * 128 + lane * 4;
    float sg[4], su[4];
    exl3_load_half4(su_g + k_off, sg);
    exl3_load_half4(su_u + k_off, su);

    for (int p = p0; p < p1; ++p) {
        int pr = d_exp_pairs[p];
        if (pr < 0 || pr >= total_pairs) continue;
        int tok = pr / topk;
        float4 xv = *reinterpret_cast<const float4*>(x_f32 + (size_t)tok * k_dim + k_off);
        float vg[4] = {xv.x * sg[0], xv.y * sg[1], xv.z * sg[2], xv.w * sg[3]};
        float vu[4] = {xv.x * su[0], xv.y * su[1], xv.z * su[2], xv.w * su[3]};
        size_t cid = (size_t)p * (size_t)k_chunks + (size_t)kb;
        exl3_quant_chunk128_wave(vg, lane, xq_g_out + cid * 32u, xs_g_out + cid);
        exl3_quant_chunk128_wave(vu, lane, xq_u_out + cid * 32u, xs_u_out + cid);
    }
}

template<int BITS_G, int BITS_U, int BITS_D>
__global__ __launch_bounds__(256, 2) void rad_rocm_moe_exl3_i8_gu_act_prep_dn_b8_k(
    const uint8_t* __restrict__ w_gate_exps,
    const uint8_t* __restrict__ w_up_exps,
    const uint8_t* __restrict__ w_down_exps,
    const int32_t* __restrict__ xq_g_in,
    const float* __restrict__ xs_g_in,
    const int32_t* __restrict__ xq_u_in,
    const float* __restrict__ xs_u_in,
    const int* __restrict__ d_act_exps,
    const int* __restrict__ d_exp_offsets,
    const int* __restrict__ d_n_act,
    int32_t* __restrict__ xq_d_out,
    float* __restrict__ xs_d_out,
    int n_embd, int n_ff, int k_dim, int n_exp, int total_pairs, int act_kind
) {
    int nb = blockIdx.x;
    int ai = blockIdx.y;
    if (nb * 128 >= n_ff || ai >= d_n_act[0]) return;
    int eid = d_act_exps[ai];
    if (eid < 0 || eid >= n_exp) return;
    int p0 = d_exp_offsets[ai];
    int p1 = d_exp_offsets[ai + 1];
    if (p0 < 0 || p1 > total_pairs || p0 >= p1) return;

    int tid = threadIdx.x;
    int wid = tid >> 5;
    int lane = tid & 31;
    int col = lane & 15;
    int half = lane >> 4;

    int k_tiles = k_dim >> 4;
    int n_tiles = n_ff >> 4;
    int k_chunks = k_dim >> 7;
    int dn_k_chunks = n_ff >> 7;

    constexpr size_t tb_g = (size_t)BITS_G * 32u;
    constexpr size_t stride_g = 8u * tb_g;
    size_t tr_g_exp = (size_t)k_tiles * (size_t)n_tiles * tb_g;
    const uint8_t* tr_g = w_gate_exps + (size_t)eid * tr_g_exp + (size_t)nb * (size_t)k_tiles * stride_g + (size_t)wid * tb_g;

    constexpr size_t tb_u = (size_t)BITS_U * 32u;
    constexpr size_t stride_u = 8u * tb_u;
    size_t tr_u_exp = (size_t)k_tiles * (size_t)n_tiles * tb_u;
    const uint8_t* tr_u = w_up_exps + (size_t)eid * tr_u_exp + (size_t)nb * (size_t)k_tiles * stride_u + (size_t)wid * tb_u;

    __shared__ float sm_g[8][129];
    __shared__ float sm_u[8][129];

    for (int cur = p0; cur < p1; cur += 8) {
        int cnt = min(8, p1 - cur);
        int p_load = cur + ((col < cnt) ? col : 0);

        {
            const int32_t* xqg_row = xq_g_in + (size_t)p_load * (size_t)k_chunks * 32u;
            float acc[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
            for (int kb = 0; kb < k_chunks; ++kb) {
                wmma_i8_v cg = {0, 0, 0, 0, 0, 0, 0, 0};
                const int32_t* xqg_kb = xqg_row + (size_t)kb * 32u + half * 2;
                const uint8_t* trg_kb = tr_g + (size_t)(kb * 8) * stride_g;
                uint32_t w_cur = reinterpret_cast<const uint32_t*>(trg_kb)[lane];
#pragma unroll
                for (int kt_sub = 0; kt_sub < 8; ++kt_sub) {
                    uint32_t w_nxt = (kt_sub < 7) ? reinterpret_cast<const uint32_t*>(trg_kb + (size_t)(kt_sub + 1) * stride_g)[lane] : 0u;
                    wmma_i2_v bf = exl3_i8_decode_b4_word(w_cur, lane);
                    wmma_i2_v af = {xqg_kb[kt_sub * 4], xqg_kb[kt_sub * 4 + 1]};
                    cg = rad_wmma_i32_16x16x16_iu8(true, af, true, bf, cg, false);
                    w_cur = w_nxt;
                }
                if (half == 0) {
#pragma unroll
                    for (int i = 0; i < 8; ++i) {
                        if (i < cnt) {
                            acc[i] = fmaf((float)cg[i], xs_g_in[(size_t)(cur + i) * (size_t)k_chunks + (size_t)kb], acc[i]);
                        }
                    }
                }
            }
            if (half == 0) {
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    if (i < cnt) sm_g[i][wid * 16 + col] = acc[i];
                }
            }
        }

        {
            const int32_t* xqu_row = xq_u_in + (size_t)p_load * (size_t)k_chunks * 32u;
            float acc[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
            for (int kb = 0; kb < k_chunks; ++kb) {
                wmma_i8_v cu = {0, 0, 0, 0, 0, 0, 0, 0};
                const int32_t* xqu_kb = xqu_row + (size_t)kb * 32u + half * 2;
                const uint8_t* tru_kb = tr_u + (size_t)(kb * 8) * stride_u;
                uint32_t w_cur = reinterpret_cast<const uint32_t*>(tru_kb)[lane];
#pragma unroll
                for (int kt_sub = 0; kt_sub < 8; ++kt_sub) {
                    uint32_t w_nxt = (kt_sub < 7) ? reinterpret_cast<const uint32_t*>(tru_kb + (size_t)(kt_sub + 1) * stride_u)[lane] : 0u;
                    wmma_i2_v bf = exl3_i8_decode_b4_word(w_cur, lane);
                    wmma_i2_v af = {xqu_kb[kt_sub * 4], xqu_kb[kt_sub * 4 + 1]};
                    cu = rad_wmma_i32_16x16x16_iu8(true, af, true, bf, cu, false);
                    w_cur = w_nxt;
                }
                if (half == 0) {
#pragma unroll
                    for (int i = 0; i < 8; ++i) {
                        if (i < cnt) {
                            acc[i] = fmaf((float)cu[i], xs_u_in[(size_t)(cur + i) * (size_t)k_chunks + (size_t)kb], acc[i]);
                        }
                    }
                }
            }
            if (half == 0) {
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    if (i < cnt) sm_u[i][wid * 16 + col] = acc[i];
                }
            }
        }
        __syncthreads();

        if (wid < cnt) {
            size_t sv_g_base = (size_t)n_exp * tr_g_exp + (size_t)n_exp * (size_t)k_dim * 2u;
            size_t sv_u_base = (size_t)n_exp * tr_u_exp + (size_t)n_exp * (size_t)k_dim * 2u;
            const __half* sv_g = reinterpret_cast<const __half*>(w_gate_exps + sv_g_base) + (size_t)eid * n_ff + nb * 128;
            const __half* sv_u = reinterpret_cast<const __half*>(w_up_exps + sv_u_base) + (size_t)eid * n_ff + nb * 128;
            size_t su_d_base = (size_t)n_exp * (size_t)(n_ff >> 4) * (size_t)(n_embd >> 4) * (size_t)BITS_D * 32u;
            const __half* su_d = reinterpret_cast<const __half*>(w_down_exps + su_d_base) + (size_t)eid * n_ff + nb * 128;
            float svg[4], svu[4], sud[4];
            exl3_load_half4(sv_g + lane * 4, svg);
            exl3_load_half4(sv_u + lane * 4, svu);
            exl3_load_half4(su_d + lane * 4, sud);
            float vg[4] = {sm_g[wid][lane * 4 + 0], sm_g[wid][lane * 4 + 1], sm_g[wid][lane * 4 + 2], sm_g[wid][lane * 4 + 3]};
            float vu[4] = {sm_u[wid][lane * 4 + 0], sm_u[wid][lane * 4 + 1], sm_u[wid][lane * 4 + 2], sm_u[wid][lane * 4 + 3]};
            exl3_fwht128_wave_unnorm(vg, lane);
            exl3_fwht128_wave_unnorm(vu, lane);
            float out[4];
#pragma unroll
            for (int k = 0; k < 4; ++k) {
                float g = vg[k] * svg[k];
                float u = vu[k] * svu[k];
                float act = (act_kind == 1)
                    ? (0.5f * g * (1.0f + tanhf(0.7978845608f * (g + 0.044715f * g * g * g))))
                    : (g / (1.0f + __expf(-g)));
                out[k] = (act * u) * sud[k];
            }
            size_t cid = (size_t)(cur + wid) * (size_t)dn_k_chunks + (size_t)nb;
            exl3_quant_chunk128_wave(out, lane, xq_d_out + cid * 32u, xs_d_out + cid);
        }
        if (cur + 8 < p1) __syncthreads();
    }
}

template<int BITS_D>
__global__ __launch_bounds__(256, 3) void rad_rocm_moe_exl3_i8_dn_slots_b8_k(
    const uint8_t* __restrict__ w_down_exps,
    const int32_t* __restrict__ xq_d_in,
    const float* __restrict__ xs_d_in,
    const float* __restrict__ d_wtop,
    const int* __restrict__ d_act_exps,
    const int* __restrict__ d_exp_offsets,
    const int* __restrict__ d_exp_pairs,
    const int* __restrict__ d_n_act,
    __half* __restrict__ slots_f16,
    int n_embd, int n_ff, int n_exp, int total_pairs
) {
    int nb = blockIdx.x;
    int ai = blockIdx.y;
    if (nb * 128 >= n_embd || ai >= d_n_act[0]) return;
    int eid = d_act_exps[ai];
    if (eid < 0 || eid >= n_exp) return;
    int p0 = d_exp_offsets[ai];
    int p1 = d_exp_offsets[ai + 1];
    if (p0 < 0 || p1 > total_pairs || p0 >= p1) return;

    int tid = threadIdx.x;
    int wid = tid >> 5;
    int lane = tid & 31;
    int col = lane & 15;
    int half = lane >> 4;

    int k_tiles = n_ff >> 4;
    int n_tiles = n_embd >> 4;
    int k_chunks = n_ff >> 7;
    constexpr size_t tb_d = (size_t)BITS_D * 32u;
    constexpr size_t stride_d = 8u * tb_d;
    size_t tr_d_exp = (size_t)k_tiles * (size_t)n_tiles * tb_d;
    const uint8_t* tr_d = w_down_exps + (size_t)eid * tr_d_exp + (size_t)nb * (size_t)k_tiles * stride_d + (size_t)wid * tb_d;

    __shared__ float sm_y[8][129];
    __shared__ int sm_pair[8];
    __shared__ float sm_wt[8];

    for (int cur = p0; cur < p1; cur += 8) {
        int cnt = min(8, p1 - cur);
        if (tid < cnt) {
            int pr = d_exp_pairs[cur + tid];
            sm_pair[tid] = pr;
            sm_wt[tid] = (pr >= 0 && pr < total_pairs) ? d_wtop[pr] : 0.0f;
        }
        int p_load = cur + ((col < cnt) ? col : 0);
        const int32_t* xqd_row = xq_d_in + (size_t)p_load * (size_t)k_chunks * 32u;

        float acc[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
        for (int kb = 0; kb < k_chunks; ++kb) {
            wmma_i8_v ci = {0, 0, 0, 0, 0, 0, 0, 0};
            const int32_t* xqd_kb = xqd_row + (size_t)kb * 32u + half * 2;
            const uint8_t* trd_kb = tr_d + (size_t)(kb * 8) * stride_d;
            uint32_t w_cur = reinterpret_cast<const uint32_t*>(trd_kb)[lane];
#pragma unroll
            for (int kt_sub = 0; kt_sub < 8; ++kt_sub) {
                uint32_t w_nxt = (kt_sub < 7) ? reinterpret_cast<const uint32_t*>(trd_kb + (size_t)(kt_sub + 1) * stride_d)[lane] : 0u;
                wmma_i2_v bf = exl3_i8_decode_b4_word(w_cur, lane);
                wmma_i2_v af = {xqd_kb[kt_sub * 4], xqd_kb[kt_sub * 4 + 1]};
                ci = rad_wmma_i32_16x16x16_iu8(true, af, true, bf, ci, false);
                w_cur = w_nxt;
            }
            if (half == 0) {
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    if (i < cnt) {
                        acc[i] = fmaf((float)ci[i], xs_d_in[(size_t)(cur + i) * (size_t)k_chunks + (size_t)kb], acc[i]);
                    }
                }
            }
        }
        if (half == 0) {
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                if (i < cnt) sm_y[i][wid * 16 + col] = acc[i];
            }
        }
        __syncthreads();

        if (wid < cnt) {
            int pr = sm_pair[wid];
            if (pr >= 0 && pr < total_pairs) {
                size_t sv_d_base = (size_t)n_exp * tr_d_exp + (size_t)n_exp * (size_t)n_ff * 2u;
                const __half* sv_d = reinterpret_cast<const __half*>(w_down_exps + sv_d_base) + (size_t)eid * n_embd + nb * 128;
                float sv[4];
                exl3_load_half4(sv_d + lane * 4, sv);
                float v[4] = {sm_y[wid][lane * 4 + 0], sm_y[wid][lane * 4 + 1], sm_y[wid][lane * 4 + 2], sm_y[wid][lane * 4 + 3]};
                exl3_fwht128_wave_unnorm(v, lane);
                float w = sm_wt[wid];
                __half2* dst2 = reinterpret_cast<__half2*>(slots_f16 + (size_t)pr * n_embd + nb * 128 + lane * 4);
                dst2[0] = __float22half2_rn(make_float2(v[0] * sv[0] * w, v[1] * sv[1] * w));
                dst2[1] = __float22half2_rn(make_float2(v[2] * sv[2] * w, v[3] * sv[3] * w));
            }
        }
        if (cur + 8 < p1) __syncthreads();
    }
}

template<int BITS_G, int BITS_U>
__global__ __launch_bounds__(256, 3) void rad_rocm_shexp_exl3_gu_splitk_b8_k(
    const uint8_t* __restrict__ w_gate,
    const uint8_t* __restrict__ w_up,
    const float* __restrict__ x_f32,
    float* __restrict__ part_g,
    float* __restrict__ part_u,
    int n_ff, int k_dim, int b_cnt, int n_splits
) {
    int n_nb = n_ff >> 7;
    int bx = blockIdx.x;
    bool is_up = (bx >= n_nb);
    int nb = is_up ? (bx - n_nb) : bx;
    int sp = blockIdx.y;
    if (nb >= n_nb || sp >= n_splits) return;
    int tid = threadIdx.x;
    int wid = tid >> 5;
    int lane = tid & 31;
    int col = lane & 15;
    int half = lane >> 4;

    int k_tiles = k_dim >> 4;
    int n_tiles = n_ff >> 4;
    int k_chunks = k_dim >> 7;
    int per_sp = (k_chunks + n_splits - 1) / n_splits;
    int kb0 = sp * per_sp;
    int kb1 = min(k_chunks, kb0 + per_sp);
    int n_kb = kb1 - kb0;
    if (n_kb <= 0) return;

    const uint8_t* w_packed = is_up ? w_up : w_gate;
    float* part = is_up ? part_u : part_g;
    constexpr size_t tile_bytes = (size_t)BITS_G * 32u;
    constexpr size_t k_row_stride = 8u * tile_bytes;
    size_t tr_bytes = (size_t)k_tiles * (size_t)n_tiles * tile_bytes;
    const __half* suh = reinterpret_cast<const __half*>(w_packed + tr_bytes);

    __shared__ int32_t sm_xq[4][8][32];
    __shared__ float sm_xs[4][8];

    int total_work = n_kb * b_cnt;
    for (int idx = wid; idx < total_work; idx += 8) {
        int lk = idx / b_cnt;
        int lt = idx - lk * b_cnt;
        int k_off = (kb0 + lk) * 128 + lane * 4;
        float s[4];
        exl3_load_half4(suh + k_off, s);
        float4 xv = *reinterpret_cast<const float4*>(x_f32 + (size_t)lt * k_dim + k_off);
        float v[4] = {xv.x * s[0], xv.y * s[1], xv.z * s[2], xv.w * s[3]};
        exl3_quant_chunk128_wave(v, lane, sm_xq[lk][lt], &sm_xs[lk][lt]);
    }
    __syncthreads();

    const uint8_t* tr_col = w_packed + (size_t)nb * (size_t)k_tiles * k_row_stride + (size_t)wid * tile_bytes;
    int t_load = (col < b_cnt) ? col : 0;
    float acc[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};

    for (int lk = 0; lk < n_kb; ++lk) {
        wmma_i8_v ci = {0, 0, 0, 0, 0, 0, 0, 0};
        const uint8_t* tr_kb = tr_col + (size_t)((kb0 + lk) * 8) * k_row_stride;
        uint32_t w_cur = reinterpret_cast<const uint32_t*>(tr_kb)[lane];
#pragma unroll
        for (int kt_sub = 0; kt_sub < 8; ++kt_sub) {
            uint32_t w_nxt = (kt_sub < 7) ? reinterpret_cast<const uint32_t*>(tr_kb + (size_t)(kt_sub + 1) * k_row_stride)[lane] : 0u;
            wmma_i2_v b_frag = exl3_i8_decode_b4_word(w_cur, lane);
            int qidx = kt_sub * 4 + half * 2;
            wmma_i2_v a_frag = {sm_xq[lk][t_load][qidx], sm_xq[lk][t_load][qidx + 1]};
            ci = rad_wmma_i32_16x16x16_iu8(true, a_frag, true, b_frag, ci, false);
            w_cur = w_nxt;
        }
        if (half == 0) {
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                if (i < b_cnt) acc[i] = fmaf((float)ci[i], sm_xs[lk][i], acc[i]);
            }
        }
    }

    if (half == 0) {
        int out_col = nb * 128 + wid * 16 + col;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            if (i < b_cnt) {
                part[((size_t)i * n_splits + (size_t)sp) * n_ff + out_col] = acc[i];
            }
        }
    }
}

__global__ void rad_rocm_shexp_exl3_reduce_act_prep_dn_b8_k(
    const float* __restrict__ part_g,
    const float* __restrict__ part_u,
    const __half* __restrict__ sv_g,
    const __half* __restrict__ sv_u,
    const __half* __restrict__ su_d,
    int32_t* __restrict__ xq_d_out,
    float* __restrict__ xs_d_out,
    int n_ff, int b_cnt, int n_splits, int act_kind
) {
    int nb = blockIdx.x;
    int lt = blockIdx.y;
    int lane = threadIdx.x;
    if (nb * 128 >= n_ff || lt >= b_cnt) return;
    int c0 = nb * 128 + lane * 4;
    float vg[4] = {0.f, 0.f, 0.f, 0.f};
    float vu[4] = {0.f, 0.f, 0.f, 0.f};
    size_t base = (size_t)lt * n_splits * n_ff + c0;
    for (int sp = 0; sp < n_splits; ++sp) {
        float4 pg = *reinterpret_cast<const float4*>(part_g + base + (size_t)sp * n_ff);
        float4 pu = *reinterpret_cast<const float4*>(part_u + base + (size_t)sp * n_ff);
        vg[0] += pg.x; vg[1] += pg.y; vg[2] += pg.z; vg[3] += pg.w;
        vu[0] += pu.x; vu[1] += pu.y; vu[2] += pu.z; vu[3] += pu.w;
    }
    exl3_fwht128_wave_unnorm(vg, lane);
    exl3_fwht128_wave_unnorm(vu, lane);
    float sg[4], su[4], sd[4];
    exl3_load_half4(sv_g + c0, sg);
    exl3_load_half4(sv_u + c0, su);
    exl3_load_half4(su_d + c0, sd);
    float out[4];
#pragma unroll
    for (int k = 0; k < 4; ++k) {
        float g = vg[k] * sg[k];
        float u = vu[k] * su[k];
        float act = (act_kind == 1)
            ? (0.5f * g * (1.0f + tanhf(0.7978845608f * (g + 0.044715f * g * g * g))))
            : (g / (1.0f + __expf(-g)));
        out[k] = (act * u) * sd[k];
    }
    int dn_chunks = n_ff >> 7;
    size_t cid = (size_t)lt * (size_t)dn_chunks + (size_t)nb;
    exl3_quant_chunk128_wave(out, lane, xq_d_out + cid * 32u, xs_d_out + cid);
}

struct Exl3Scratch {
    int32_t* xq = nullptr; size_t xq_cap = 0;
    float* xs = nullptr; size_t xs_cap = 0;
    float* splitk = nullptr; size_t splitk_cap = 0;
    int32_t* moe_xq_g = nullptr; size_t moe_xq_g_cap = 0;
    float* moe_xs_g = nullptr; size_t moe_xs_g_cap = 0;
    int32_t* moe_xq_u = nullptr; size_t moe_xq_u_cap = 0;
    float* moe_xs_u = nullptr; size_t moe_xs_u_cap = 0;
    int32_t* moe_xq_d = nullptr; size_t moe_xq_d_cap = 0;
    float* moe_xs_d = nullptr; size_t moe_xs_d_cap = 0;
    __half* moe_slots = nullptr; size_t moe_slots_cap = 0;
};

static Exl3Scratch g_sm;
static Exl3Scratch g_lg;

static bool exl3_ensure_buf(hipStream_t s, void** ptr, size_t* cap, size_t need, size_t min_alloc, bool allow_grow) {
    if (*ptr && need <= *cap) return true;
    if (*ptr && !allow_grow) return false;
    hipStreamCaptureStatus cst = hipStreamCaptureStatusNone;
    if (hipStreamIsCapturing(s, &cst) == hipSuccess && cst != hipStreamCaptureStatusNone) return false;
    size_t alloc = need > min_alloc ? need : min_alloc;
    if (*ptr) {
        (void)hipStreamSynchronize(s);
        (void)hipFree(*ptr);
    }
    if (hipMalloc(ptr, alloc) == hipSuccess) {
        *cap = alloc;
        return true;
    }
    *ptr = nullptr;
    *cap = 0;
    return false;
}

static void exl3_init_small(hipStream_t s) {
    if (g_sm.xq && g_sm.moe_slots && g_sm.moe_xq_g && g_sm.moe_xq_d) return;
    hipStreamCaptureStatus cst = hipStreamCaptureStatusNone;
    if (hipStreamIsCapturing(s, &cst) == hipSuccess && cst != hipStreamCaptureStatusNone) return;
    (void)exl3_ensure_buf(s, reinterpret_cast<void**>(&g_sm.xq), &g_sm.xq_cap, 2u << 20, 2u << 20, false);
    (void)exl3_ensure_buf(s, reinterpret_cast<void**>(&g_sm.xs), &g_sm.xs_cap, 64u << 10, 64u << 10, false);
    (void)exl3_ensure_buf(s, reinterpret_cast<void**>(&g_sm.splitk), &g_sm.splitk_cap, 16u << 20, 16u << 20, false);
    (void)exl3_ensure_buf(s, reinterpret_cast<void**>(&g_sm.moe_xq_g), &g_sm.moe_xq_g_cap, 4u << 20, 4u << 20, false);
    (void)exl3_ensure_buf(s, reinterpret_cast<void**>(&g_sm.moe_xs_g), &g_sm.moe_xs_g_cap, 128u << 10, 128u << 10, false);
    (void)exl3_ensure_buf(s, reinterpret_cast<void**>(&g_sm.moe_xq_u), &g_sm.moe_xq_u_cap, 4u << 20, 4u << 20, false);
    (void)exl3_ensure_buf(s, reinterpret_cast<void**>(&g_sm.moe_xs_u), &g_sm.moe_xs_u_cap, 128u << 10, 128u << 10, false);
    (void)exl3_ensure_buf(s, reinterpret_cast<void**>(&g_sm.moe_xq_d), &g_sm.moe_xq_d_cap, 2u << 20, 2u << 20, false);
    (void)exl3_ensure_buf(s, reinterpret_cast<void**>(&g_sm.moe_xs_d), &g_sm.moe_xs_d_cap, 64u << 10, 64u << 10, false);
    (void)exl3_ensure_buf(s, reinterpret_cast<void**>(&g_sm.moe_slots), &g_sm.moe_slots_cap, 8u << 20, 8u << 20, false);
}

extern "C" int rad_llm_exl3_i8_supported() {
    const char* ev = getenv("RAD_EXL3_NO_NATIVE");
    if (ev && ev[0] == '1') return 0;
    return 1;
}

extern "C" int rad_llm_gemm_exl3_i8(
    hipStream_t s, const uint8_t* w_packed, const float* x_f32, float* y_f32,
    int n_out, int k_dim, int b_cnt, int bits
) {
    if (b_cnt <= 0 || n_out <= 0 || k_dim <= 0 || (n_out & 127) != 0 || (k_dim & 127) != 0 || bits < 2 || bits > 8) {
        return 1;
    }
    exl3_init_small(s);
    int n_nb = n_out >> 7;
    int k_chunks = k_dim >> 7;
    size_t tr_bytes = (size_t)(k_dim >> 4) * (size_t)(n_out >> 4) * (size_t)bits * 32u;
    const __half* suh = reinterpret_cast<const __half*>(w_packed + tr_bytes);
    const __half* svh = suh + k_dim;

    if (b_cnt <= 16 && k_chunks <= 4 && (bits == 4 || bits == 6)) {
        if (bits == 4) {
            rad_rocm_gemm_exl3_i8_fused_k<4><<<dim3(n_nb), dim3(256), 0, s>>>(
                w_packed, x_f32, y_f32, n_out, k_dim, b_cnt
            );
        } else {
            rad_rocm_gemm_exl3_i8_fused_k<6><<<dim3(n_nb), dim3(256), 0, s>>>(
                w_packed, x_f32, y_f32, n_out, k_dim, b_cnt
            );
        }
        return 0;
    }

    if (b_cnt <= 8 && n_nb <= 16 && k_chunks >= 8 && (bits == 4 || bits == 6)) {
        int n_splits = 8;
        if (n_splits > k_chunks) n_splits = k_chunks;
        int per_sp = (k_chunks + n_splits - 1) / n_splits;
        if (n_splits >= 2 && per_sp <= 4) {
            size_t sk_need = (size_t)b_cnt * (size_t)n_splits * (size_t)n_out * sizeof(float);
            float* sk_ptr = nullptr;
            if (g_sm.splitk && sk_need <= g_sm.splitk_cap) {
                sk_ptr = g_sm.splitk;
            } else if (exl3_ensure_buf(s, reinterpret_cast<void**>(&g_lg.splitk), &g_lg.splitk_cap, sk_need, 16u << 20, true)) {
                sk_ptr = g_lg.splitk;
            }
            if (sk_ptr) {
                if (bits == 4) {
                    rad_rocm_gemm_exl3_i8_splitk_fused_b8_k<4><<<dim3(n_nb, n_splits), dim3(256), 0, s>>>(
                        w_packed, x_f32, sk_ptr, n_out, k_dim, b_cnt, n_splits
                    );
                } else {
                    rad_rocm_gemm_exl3_i8_splitk_fused_b8_k<6><<<dim3(n_nb, n_splits), dim3(256), 0, s>>>(
                        w_packed, x_f32, sk_ptr, n_out, k_dim, b_cnt, n_splits
                    );
                }
                rad_rocm_gemm_exl3_i8_splitk_reduce_k<<<dim3(n_nb, b_cnt), dim3(32), 0, s>>>(
                    sk_ptr, svh, y_f32, n_out, b_cnt, n_splits
                );
                return 0;
            }
        }
    }

    if (b_cnt <= 16 && n_nb <= 16 && k_chunks >= 8 && (bits == 4 || bits == 6)) {
        int n_splits = 8;
        if (n_splits > k_chunks) n_splits = k_chunks;
        int per_sp = (k_chunks + n_splits - 1) / n_splits;
        if (n_splits >= 2 && per_sp <= 4) {
            size_t sk_need = (size_t)b_cnt * (size_t)n_splits * (size_t)n_out * sizeof(float);
            float* sk_ptr = nullptr;
            if (g_sm.splitk && sk_need <= g_sm.splitk_cap) {
                sk_ptr = g_sm.splitk;
            } else if (exl3_ensure_buf(s, reinterpret_cast<void**>(&g_lg.splitk), &g_lg.splitk_cap, sk_need, 16u << 20, true)) {
                sk_ptr = g_lg.splitk;
            }
            if (sk_ptr) {
                if (bits == 4) {
                    rad_rocm_gemm_exl3_i8_splitk_fused_k<4><<<dim3(n_nb, n_splits), dim3(256), 0, s>>>(
                        w_packed, x_f32, sk_ptr, n_out, k_dim, b_cnt, n_splits
                    );
                } else {
                    rad_rocm_gemm_exl3_i8_splitk_fused_k<6><<<dim3(n_nb, n_splits), dim3(256), 0, s>>>(
                        w_packed, x_f32, sk_ptr, n_out, k_dim, b_cnt, n_splits
                    );
                }
                rad_rocm_gemm_exl3_i8_splitk_reduce_k<<<dim3(n_nb, b_cnt), dim3(32), 0, s>>>(
                    sk_ptr, svh, y_f32, n_out, b_cnt, n_splits
                );
                return 0;
            }
        }
    }

    size_t xq_need = (size_t)b_cnt * (size_t)k_chunks * 32u * sizeof(int32_t);
    size_t xs_need = (size_t)b_cnt * (size_t)k_chunks * sizeof(float);
    int32_t* xq_ptr = nullptr;
    float* xs_ptr = nullptr;
    if (b_cnt <= 32 && g_sm.xq && xq_need <= g_sm.xq_cap && g_sm.xs && xs_need <= g_sm.xs_cap) {
        xq_ptr = g_sm.xq;
        xs_ptr = g_sm.xs;
    } else {
        if (!exl3_ensure_buf(s, reinterpret_cast<void**>(&g_lg.xq), &g_lg.xq_cap, xq_need, 16u << 20, true)) return 1;
        if (!exl3_ensure_buf(s, reinterpret_cast<void**>(&g_lg.xs), &g_lg.xs_cap, xs_need, 512u << 10, true)) return 1;
        xq_ptr = g_lg.xq;
        xs_ptr = g_lg.xs;
    }

    rad_rocm_exl3_prep_x_k<<<dim3(k_chunks, b_cnt), dim3(32), 0, s>>>(
        x_f32, suh, xq_ptr, xs_ptr, k_dim, b_cnt
    );

    if (b_cnt <= 16 && n_nb <= 16 && k_chunks >= 8 && (bits == 4 || bits == 6)) {
        int n_splits = 4;
        if (n_splits > k_chunks) n_splits = k_chunks;
        size_t sk_need = (size_t)b_cnt * (size_t)n_splits * (size_t)n_out * sizeof(float);
        float* sk_ptr = nullptr;
        if (g_sm.splitk && sk_need <= g_sm.splitk_cap) {
            sk_ptr = g_sm.splitk;
        } else if (exl3_ensure_buf(s, reinterpret_cast<void**>(&g_lg.splitk), &g_lg.splitk_cap, sk_need, 16u << 20, true)) {
            sk_ptr = g_lg.splitk;
        }
        if (sk_ptr) {
            if (bits == 4) {
                rad_rocm_gemm_exl3_i8_splitk_pq_k<4><<<dim3(n_nb, n_splits), dim3(256), 0, s>>>(
                    w_packed, xq_ptr, xs_ptr, sk_ptr, n_out, k_dim, b_cnt, n_splits
                );
            } else {
                rad_rocm_gemm_exl3_i8_splitk_pq_k<6><<<dim3(n_nb, n_splits), dim3(256), 0, s>>>(
                    w_packed, xq_ptr, xs_ptr, sk_ptr, n_out, k_dim, b_cnt, n_splits
                );
            }
            rad_rocm_gemm_exl3_i8_splitk_reduce_k<<<dim3(n_nb, b_cnt), dim3(32), 0, s>>>(
                sk_ptr, svh, y_f32, n_out, b_cnt, n_splits
            );
            return 0;
        }
    }

    if (b_cnt > 16 && (bits == 4 || bits == 6)) {
        dim3 gs(n_nb, (b_cnt + 63) / 64);
        if (bits == 4) {
            rad_rocm_gemm_exl3_i8_m64_k<4><<<gs, dim3(256), 0, s>>>(
                w_packed, xq_ptr, xs_ptr, y_f32, n_out, k_dim, b_cnt
            );
        } else {
            rad_rocm_gemm_exl3_i8_m64_k<6><<<gs, dim3(256), 0, s>>>(
                w_packed, xq_ptr, xs_ptr, y_f32, n_out, k_dim, b_cnt
            );
        }
        return 0;
    }

    if (b_cnt <= 8 && (bits == 4 || bits == 6)) {
        if (bits == 4) {
            rad_rocm_gemm_exl3_i8_pq_b8_k<4><<<dim3(n_nb), dim3(256), 0, s>>>(
                w_packed, xq_ptr, xs_ptr, y_f32, n_out, k_dim, b_cnt
            );
        } else {
            rad_rocm_gemm_exl3_i8_pq_b8_k<6><<<dim3(n_nb), dim3(256), 0, s>>>(
                w_packed, xq_ptr, xs_ptr, y_f32, n_out, k_dim, b_cnt
            );
        }
        return 0;
    }

    dim3 gs(n_nb, (b_cnt + 15) / 16);
    if (bits == 4) {
        rad_rocm_gemm_exl3_i8_pq_k<4><<<gs, dim3(256), 0, s>>>(
            w_packed, xq_ptr, xs_ptr, y_f32, n_out, k_dim, b_cnt
        );
    } else if (bits == 6) {
        rad_rocm_gemm_exl3_i8_pq_k<6><<<gs, dim3(256), 0, s>>>(
            w_packed, xq_ptr, xs_ptr, y_f32, n_out, k_dim, b_cnt
        );
    } else {
        rad_rocm_gemm_exl3_i8_gen_pq_k<<<gs, dim3(256), 0, s>>>(
            w_packed, xq_ptr, xs_ptr, y_f32, n_out, k_dim, b_cnt, bits
        );
    }
    return 0;
}

extern "C" int rad_llm_shexp_exl3_i8(
    hipStream_t s, const uint8_t* w_gate, const uint8_t* w_up, const uint8_t* w_down,
    const float* x_f32, float* y_f32,
    int n_embd, int n_ff, int b_cnt, int bits_g, int bits_u, int bits_d, int act_kind
) {
    if (b_cnt <= 0 || b_cnt > 8 || bits_g != 4 || bits_u != 4 || bits_d != 4) return 1;
    if ((n_embd & 127) != 0 || (n_ff & 127) != 0 || n_ff > 1024) return 1;
    int k_chunks = n_embd >> 7;
    if (k_chunks < 8 || k_chunks > 32) return 1;
    exl3_init_small(s);
    int n_splits = 8;
    int per_sp = (k_chunks + n_splits - 1) / n_splits;
    if (per_sp > 4) return 1;
    size_t half_sk = (size_t)b_cnt * (size_t)n_splits * (size_t)n_ff;
    size_t sk_need = 2u * half_sk * sizeof(float);
    int dn_chunks = n_ff >> 7;
    size_t xq_need = (size_t)b_cnt * (size_t)dn_chunks * 32u * sizeof(int32_t);
    size_t xs_need = (size_t)b_cnt * (size_t)dn_chunks * sizeof(float);
    if (!g_sm.splitk || sk_need > g_sm.splitk_cap || !g_sm.xq || xq_need > g_sm.xq_cap || !g_sm.xs || xs_need > g_sm.xs_cap) {
        return 1;
    }
    float* part_g = g_sm.splitk;
    float* part_u = g_sm.splitk + half_sk;
    int n_ff_nb = n_ff >> 7;
    rad_rocm_shexp_exl3_gu_splitk_b8_k<4, 4><<<dim3(2 * n_ff_nb, n_splits), dim3(256), 0, s>>>(
        w_gate, w_up, x_f32, part_g, part_u, n_ff, n_embd, b_cnt, n_splits
    );
    size_t tr_gu = (size_t)(n_embd >> 4) * (size_t)(n_ff >> 4) * 4u * 32u;
    const __half* sv_g = reinterpret_cast<const __half*>(w_gate + tr_gu) + n_embd;
    const __half* sv_u = reinterpret_cast<const __half*>(w_up + tr_gu) + n_embd;
    size_t tr_dn = (size_t)(n_ff >> 4) * (size_t)(n_embd >> 4) * 4u * 32u;
    const __half* su_d = reinterpret_cast<const __half*>(w_down + tr_dn);
    rad_rocm_shexp_exl3_reduce_act_prep_dn_b8_k<<<dim3(n_ff_nb, b_cnt), dim3(32), 0, s>>>(
        part_g, part_u, sv_g, sv_u, su_d, g_sm.xq, g_sm.xs, n_ff, b_cnt, n_splits, act_kind
    );
    rad_rocm_gemm_exl3_i8_pq_b8_k<4><<<dim3(n_embd >> 7), dim3(256), 0, s>>>(
        w_down, g_sm.xq, g_sm.xs, y_f32, n_embd, n_ff, b_cnt
    );
    return 0;
}

extern "C" int rad_llm_moe_exl3_i8_fused_grouped(
    hipStream_t s, const uint8_t* w_gate_exps, const uint8_t* w_up_exps, const uint8_t* w_down_exps,
    const float* x_f32, const float* d_wtop, const int* d_act_exps, const int* d_exp_offsets,
    const int* d_exp_pairs, const int* d_n_act, float* out_f32,
    int n_embd, int n_ff, int topk, int n_exp, int total_pairs,
    int bits_g, int bits_u, int bits_d, int act_kind
) {
    if (total_pairs <= 0 || total_pairs > 64 || topk <= 0) return 1;
    if (bits_g != 4 || bits_u != 4 || bits_d != 4) return 1;
    if ((n_embd & 127) != 0 || (n_ff & 127) != 0) return 1;
    int b_cnt = total_pairs / topk;
    if (b_cnt <= 0 || b_cnt > 8) return 1;
    exl3_init_small(s);
    int k_chunks = n_embd >> 7;
    int dn_chunks = n_ff >> 7;
    int max_act = (total_pairs < n_exp) ? total_pairs : n_exp;
    size_t xq_gu = (size_t)total_pairs * (size_t)k_chunks * 32u * sizeof(int32_t);
    size_t xs_gu = (size_t)total_pairs * (size_t)k_chunks * sizeof(float);
    size_t xq_dn = (size_t)total_pairs * (size_t)dn_chunks * 32u * sizeof(int32_t);
    size_t xs_dn = (size_t)total_pairs * (size_t)dn_chunks * sizeof(float);
    size_t slots_need = (size_t)total_pairs * (size_t)n_embd * sizeof(__half);
    if (!g_sm.moe_xq_g || xq_gu > g_sm.moe_xq_g_cap || !g_sm.moe_xs_g || xs_gu > g_sm.moe_xs_g_cap ||
        !g_sm.moe_xq_d || xq_dn > g_sm.moe_xq_d_cap || !g_sm.moe_xs_d || xs_dn > g_sm.moe_xs_d_cap ||
        !g_sm.moe_slots || slots_need > g_sm.moe_slots_cap) {
        return 1;
    }
    rad_rocm_moe_exl3_prep_gu_v2_k<<<dim3((k_chunks + 3) / 4, max_act), dim3(128), 0, s>>>(
        w_gate_exps, w_up_exps, x_f32, d_act_exps, d_exp_offsets, d_exp_pairs, d_n_act,
        g_sm.moe_xq_g, g_sm.moe_xs_g, g_sm.moe_xq_u, g_sm.moe_xs_u,
        n_ff, n_embd, topk, n_exp, total_pairs, 4, 4
    );
    rad_rocm_moe_exl3_i8_gu_act_prep_dn_b8_k<4, 4, 4><<<dim3(dn_chunks, max_act), dim3(256), 0, s>>>(
        w_gate_exps, w_up_exps, w_down_exps,
        g_sm.moe_xq_g, g_sm.moe_xs_g, g_sm.moe_xq_u, g_sm.moe_xs_u,
        d_act_exps, d_exp_offsets, d_n_act,
        g_sm.moe_xq_d, g_sm.moe_xs_d,
        n_embd, n_ff, n_embd, n_exp, total_pairs, act_kind
    );
    rad_rocm_moe_exl3_i8_dn_slots_b8_k<4><<<dim3(n_embd >> 7, max_act), dim3(256), 0, s>>>(
        w_down_exps, g_sm.moe_xq_d, g_sm.moe_xs_d, d_wtop,
        d_act_exps, d_exp_offsets, d_exp_pairs, d_n_act,
        g_sm.moe_slots, n_embd, n_ff, n_exp, total_pairs
    );
    int n_v4 = n_embd >> 2;
    rad_rocm_moe_exl3_reduce_slots_v4_k<<<dim3((n_v4 + 255) / 256, b_cnt), dim3(256), 0, s>>>(
        g_sm.moe_slots, out_f32, n_embd, topk, b_cnt
    );
    return 0;
}

extern "C" int rad_llm_moe_exl3_i8_gu_act_grouped(
    hipStream_t s, const uint8_t* w_gate_exps, const uint8_t* w_up_exps,
    const float* x_f32, const int* d_act_exps, const int* d_exp_offsets,
    const int* d_exp_pairs, const int* d_n_act, void* act_f16,
    int n_ff, int k_dim, int topk, int n_exp, int total_pairs,
    int bits_g, int bits_u, int act_kind
) {
    if (total_pairs <= 0 || (n_ff & 127) != 0 || (k_dim & 127) != 0) return 1;
    exl3_init_small(s);
    int k_chunks = k_dim >> 7;
    int max_act = (total_pairs < n_exp) ? total_pairs : n_exp;
    size_t xq_need = (size_t)total_pairs * (size_t)k_chunks * 32u * sizeof(int32_t);
    size_t xs_need = (size_t)total_pairs * (size_t)k_chunks * sizeof(float);

    int32_t* xqg_ptr = nullptr;
    float* xsg_ptr = nullptr;
    int32_t* xqu_ptr = nullptr;
    float* xsu_ptr = nullptr;
    if (total_pairs <= 256 && g_sm.moe_xq_g && xq_need <= g_sm.moe_xq_g_cap && g_sm.moe_xs_g && xs_need <= g_sm.moe_xs_g_cap) {
        xqg_ptr = g_sm.moe_xq_g; xsg_ptr = g_sm.moe_xs_g;
        xqu_ptr = g_sm.moe_xq_u; xsu_ptr = g_sm.moe_xs_u;
    } else {
        if (!exl3_ensure_buf(s, reinterpret_cast<void**>(&g_lg.moe_xq_g), &g_lg.moe_xq_g_cap, xq_need, 32u << 20, true)) return 1;
        if (!exl3_ensure_buf(s, reinterpret_cast<void**>(&g_lg.moe_xs_g), &g_lg.moe_xs_g_cap, xs_need, 1u << 20, true)) return 1;
        if (!exl3_ensure_buf(s, reinterpret_cast<void**>(&g_lg.moe_xq_u), &g_lg.moe_xq_u_cap, xq_need, 32u << 20, true)) return 1;
        if (!exl3_ensure_buf(s, reinterpret_cast<void**>(&g_lg.moe_xs_u), &g_lg.moe_xs_u_cap, xs_need, 1u << 20, true)) return 1;
        xqg_ptr = g_lg.moe_xq_g; xsg_ptr = g_lg.moe_xs_g;
        xqu_ptr = g_lg.moe_xq_u; xsu_ptr = g_lg.moe_xs_u;
    }

    rad_rocm_moe_exl3_prep_gu_k<<<dim3(k_chunks, max_act), dim3(32), 0, s>>>(
        w_gate_exps, w_up_exps, x_f32, d_act_exps, d_exp_offsets, d_exp_pairs, d_n_act,
        xqg_ptr, xsg_ptr, xqu_ptr, xsu_ptr,
        n_ff, k_dim, topk, n_exp, total_pairs, bits_g, bits_u
    );

    dim3 gs(n_ff >> 7, max_act);
    if (bits_g == 4 && bits_u == 4) {
        rad_rocm_moe_exl3_i8_gu_act_pq_k<4, 4><<<gs, dim3(256), 0, s>>>(
            w_gate_exps, w_up_exps, xqg_ptr, xsg_ptr, xqu_ptr, xsu_ptr,
            d_act_exps, d_exp_offsets, d_exp_pairs, d_n_act,
            reinterpret_cast<__half*>(act_f16), n_ff, k_dim, n_exp, total_pairs, 4, 4, act_kind
        );
    } else if (bits_g == 6 && bits_u == 6) {
        rad_rocm_moe_exl3_i8_gu_act_pq_k<6, 6><<<gs, dim3(256), 0, s>>>(
            w_gate_exps, w_up_exps, xqg_ptr, xsg_ptr, xqu_ptr, xsu_ptr,
            d_act_exps, d_exp_offsets, d_exp_pairs, d_n_act,
            reinterpret_cast<__half*>(act_f16), n_ff, k_dim, n_exp, total_pairs, 6, 6, act_kind
        );
    } else {
        rad_rocm_moe_exl3_i8_gu_act_pq_k<0, 0><<<gs, dim3(256), 0, s>>>(
            w_gate_exps, w_up_exps, xqg_ptr, xsg_ptr, xqu_ptr, xsu_ptr,
            d_act_exps, d_exp_offsets, d_exp_pairs, d_n_act,
            reinterpret_cast<__half*>(act_f16), n_ff, k_dim, n_exp, total_pairs, bits_g, bits_u, act_kind
        );
    }
    return 0;
}

extern "C" int rad_llm_moe_exl3_i8_dn_grouped(
    hipStream_t s, const uint8_t* w_down_exps, const void* act_f16,
    const float* d_wtop, const int* d_act_exps, const int* d_exp_offsets,
    const int* d_exp_pairs, const int* d_n_act, float* out_f32,
    int n_embd, int n_ff, int topk, int n_exp, int total_pairs, int bits_d
) {
    if (total_pairs <= 0 || (n_embd & 127) != 0 || (n_ff & 127) != 0 || topk <= 0) return 1;
    exl3_init_small(s);
    int k_chunks = n_ff >> 7;
    int max_act = (total_pairs < n_exp) ? total_pairs : n_exp;
    size_t xq_need = (size_t)total_pairs * (size_t)k_chunks * 32u * sizeof(int32_t);
    size_t xs_need = (size_t)total_pairs * (size_t)k_chunks * sizeof(float);
    size_t slots_need = (size_t)total_pairs * (size_t)n_embd * sizeof(__half);

    int32_t* xqd_ptr = nullptr;
    float* xsd_ptr = nullptr;
    __half* slots_ptr = nullptr;
    if (total_pairs <= 256 && g_sm.moe_xq_d && xq_need <= g_sm.moe_xq_d_cap && g_sm.moe_xs_d && xs_need <= g_sm.moe_xs_d_cap && g_sm.moe_slots && slots_need <= g_sm.moe_slots_cap) {
        xqd_ptr = g_sm.moe_xq_d;
        xsd_ptr = g_sm.moe_xs_d;
        slots_ptr = g_sm.moe_slots;
    } else {
        if (!exl3_ensure_buf(s, reinterpret_cast<void**>(&g_lg.moe_xq_d), &g_lg.moe_xq_d_cap, xq_need, 16u << 20, true)) return 1;
        if (!exl3_ensure_buf(s, reinterpret_cast<void**>(&g_lg.moe_xs_d), &g_lg.moe_xs_d_cap, xs_need, 512u << 10, true)) return 1;
        if (!exl3_ensure_buf(s, reinterpret_cast<void**>(&g_lg.moe_slots), &g_lg.moe_slots_cap, slots_need, 64u << 20, true)) return 1;
        xqd_ptr = g_lg.moe_xq_d;
        xsd_ptr = g_lg.moe_xs_d;
        slots_ptr = g_lg.moe_slots;
    }

    rad_rocm_moe_exl3_prep_dn_k<<<dim3(k_chunks, max_act), dim3(32), 0, s>>>(
        w_down_exps, reinterpret_cast<const __half*>(act_f16),
        d_act_exps, d_exp_offsets, d_exp_pairs, d_n_act,
        xqd_ptr, xsd_ptr, n_embd, n_ff, n_exp, total_pairs, bits_d
    );

    dim3 gs(n_embd >> 7, max_act);
    if (bits_d == 4) {
        rad_rocm_moe_exl3_i8_dn_slots_pq_k<4><<<gs, dim3(256), 0, s>>>(
            w_down_exps, xqd_ptr, xsd_ptr, d_wtop,
            d_act_exps, d_exp_offsets, d_exp_pairs, d_n_act,
            slots_ptr, n_embd, n_ff, n_exp, total_pairs, 4
        );
    } else if (bits_d == 6) {
        rad_rocm_moe_exl3_i8_dn_slots_pq_k<6><<<gs, dim3(256), 0, s>>>(
            w_down_exps, xqd_ptr, xsd_ptr, d_wtop,
            d_act_exps, d_exp_offsets, d_exp_pairs, d_n_act,
            slots_ptr, n_embd, n_ff, n_exp, total_pairs, 6
        );
    } else {
        rad_rocm_moe_exl3_i8_dn_slots_pq_k<0><<<gs, dim3(256), 0, s>>>(
            w_down_exps, xqd_ptr, xsd_ptr, d_wtop,
            d_act_exps, d_exp_offsets, d_exp_pairs, d_n_act,
            slots_ptr, n_embd, n_ff, n_exp, total_pairs, bits_d
        );
    }
    int b_cnt = total_pairs / topk;
    int n_v4 = n_embd >> 2;
    rad_rocm_moe_exl3_reduce_slots_v4_k<<<dim3((n_v4 + 255) / 256, b_cnt), dim3(256), 0, s>>>(
        slots_ptr, out_f32, n_embd, topk, b_cnt
    );
    return 0;
}
