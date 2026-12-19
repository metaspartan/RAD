#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <stdint.h>
#include <math.h>

__device__ __forceinline__ void mm_mma_m16n8k16_f32(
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

__device__ __forceinline__ float mm_yarn_angle(int pos, int ri, int rope_dim, float theta, int orig_len) {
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

template <int NH_BLK>
__global__ __launch_bounds__(256)
void mqa_flash_mma_causal_multi_f16_k(
    const half* __restrict__ q,
    const half* __restrict__ k_cache,
    const half* __restrict__ comp_kv,
    const float* __restrict__ attn_sink,
    half* __restrict__ out,
    int n_heads,
    const int* __restrict__ d_slot_base,
    const int* __restrict__ d_pos,
    int slot_ctx,
    int raw_ring,
    int sliding_window,
    int comp_ratio,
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

    int base = d_slot_base[mr];
    int pos = d_pos[mr];
    int seq_len = pos + 1;
    if (seq_len > slot_ctx) seq_len = slot_ctx;
    int p_start = (sliding_window > 0 && seq_len > sliding_window) ? (seq_len - sliding_window) : 0;
    int raw_base = (raw_ring == slot_ctx) ? base : ((base / slot_ctx) * raw_ring);
    const half* kc = k_cache + (size_t)raw_base * 512;
    const half* ck = (comp_kv && comp_ratio > 0) ? (comp_kv + (size_t)(base / comp_ratio) * 512) : nullptr;

    __shared__ half s_kv[16][520];
    __shared__ float s_sp[8][16][16];
    __shared__ half s_p[NH_BLK][16][16];
    __shared__ float s_m[NH_BLK][16];
    __shared__ float s_l[NH_BLK][16];
    __shared__ float s_alpha[NH_BLK][16];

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

    auto process_tile = [&](int tile_len) {
        int r = t >> 4;
        int c = t & 15;
        bool ok = (c < tile_len);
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
                mm_mma_m16n8k16_f32(s00, s01, s02, s03, qa0[hg][ks], qa1[hg][ks], qa2[hg][ks], qa3[hg][ks], b00, b01);
                mm_mma_m16n8k16_f32(s10, s11, s12, s13, qa0[hg][ks], qa1[hg][ks], qa2[hg][ks], qa3[hg][ks], b10, b11);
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
                mm_mma_m16n8k16_f32(o0[hg][nb], o1[hg][nb], o2[hg][nb], o3[hg][nb], pa0[hg], pa1[hg], pa2[hg], pa3[hg], b0, b1);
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
                int slot = pow2 ? ((p_start + r) & rmask) : ((p_start + r) % raw_ring);
                reinterpret_cast<uint4*>(s_kv[r])[c8] = __ldg(reinterpret_cast<const uint4*>(kc + (size_t)slot * 512) + c8);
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
                        int slot = pow2 ? ((p0 + 16 + r) & rmask) : ((p0 + 16 + r) % raw_ring);
                        nxt[k] = __ldg(reinterpret_cast<const uint4*>(kc + (size_t)slot * 512) + c8);
                    } else {
                        nxt[k] = make_uint4(0u, 0u, 0u, 0u);
                    }
                }
            }
            process_tile(tile_len);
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

    if (ck) {
        int c_end = seq_len / comp_ratio;
        if (c_end > 0) {
            int tile_len0 = (c_end > 16) ? 16 : c_end;
            int nu4_0 = tile_len0 * 64;
            const uint4* src0 = reinterpret_cast<const uint4*>(ck);
            #pragma unroll
            for (int k = 0; k < 4; ++k) {
                int i = t + k * 256;
                reinterpret_cast<uint4*>(s_kv[i >> 6])[i & 63] = (i < nu4_0) ? __ldg(src0 + i) : make_uint4(0u, 0u, 0u, 0u);
            }
            __syncthreads();
            for (int c0 = 0; c0 < c_end; c0 += 16) {
                int tile_len = c_end - c0;
                if (tile_len > 16) tile_len = 16;
                uint4 nxt[4];
                bool has_next = (c0 + 16 < c_end);
                if (has_next) {
                    int nlen = c_end - (c0 + 16);
                    if (nlen > 16) nlen = 16;
                    int nu4 = nlen * 64;
                    const uint4* nsrc = reinterpret_cast<const uint4*>(ck + (size_t)(c0 + 16) * 512);
                    #pragma unroll
                    for (int k = 0; k < 4; ++k) {
                        int i = t + k * 256;
                        nxt[k] = (i < nu4) ? __ldg(nsrc + i) : make_uint4(0u, 0u, 0u, 0u);
                    }
                }
                process_tile(tile_len);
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
    float r_cs[8], r_sn[8];
    bool in_rope = (rope_dim > 0 && col_w + 64 > rope_off);
    if (in_rope) {
        #pragma unroll
        for (int nb = 0; nb < 8; ++nb) {
            int col_abs = col_w + nb * 8 + tid * 2;
            if (col_abs >= rope_off) {
                int ri = (col_abs - rope_off) >> 1;
                float ang = mm_yarn_angle(pos, ri, rope_dim, rope_theta, rope_orig);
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

template <int NH_BLK>
__global__ __launch_bounds__(256)
void mqa_flash_mma_dspark_multi_f16_k(
    const half* __restrict__ q,
    const half* __restrict__ k_cache,
    const half* __restrict__ kv_blk,
    const float* __restrict__ attn_sink,
    half* __restrict__ out,
    int n_heads,
    int blk,
    const int* __restrict__ d_slot_base,
    const int* __restrict__ d_pos0,
    int slot_ctx,
    int raw_ring,
    int sliding_window,
    float scale,
    int rope_dim,
    float rope_theta,
    int rope_shift
) {
    int h0 = blockIdx.x * (16 * NH_BLK);
    int mr = blockIdx.y;
    int u = mr / blk;
    int t = threadIdx.x;
    int warp = t >> 5;
    int lane = t & 31;
    int group_id = lane >> 2;
    int tid = lane & 3;

    int base = d_slot_base[u];
    int q0 = d_pos0[u];
    int p_start = (sliding_window > 0 && q0 > sliding_window) ? (q0 - sliding_window) : 0;
    int raw_base = (raw_ring == slot_ctx) ? base : ((base / slot_ctx) * raw_ring);
    const half* kc = k_cache + (size_t)raw_base * 512;
    const half* kb = kv_blk + (size_t)(u * blk) * 512;

    __shared__ half s_kv[16][520];
    __shared__ float s_sp[8][16][16];
    __shared__ half s_p[NH_BLK][16][16];
    __shared__ float s_m[NH_BLK][16];
    __shared__ float s_l[NH_BLK][16];
    __shared__ float s_alpha[NH_BLK][16];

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

    auto process_tile = [&](int tile_len) {
        int r = t >> 4;
        int c = t & 15;
        bool ok = (c < tile_len);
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
                mm_mma_m16n8k16_f32(s00, s01, s02, s03, qa0[hg][ks], qa1[hg][ks], qa2[hg][ks], qa3[hg][ks], b00, b01);
                mm_mma_m16n8k16_f32(s10, s11, s12, s13, qa0[hg][ks], qa1[hg][ks], qa2[hg][ks], qa3[hg][ks], b10, b11);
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
                mm_mma_m16n8k16_f32(o0[hg][nb], o1[hg][nb], o2[hg][nb], o3[hg][nb], pa0[hg], pa1[hg], pa2[hg], pa3[hg], b0, b1);
            }
        }
        __syncthreads();
    };

    if (p_start < q0) {
        int rmask = raw_ring - 1;
        bool pow2 = (raw_ring & rmask) == 0;
        int tile_len0 = q0 - p_start;
        if (tile_len0 > 16) tile_len0 = 16;
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            int i = t + k * 256;
            int r = i >> 6;
            int c8 = i & 63;
            if (r < tile_len0) {
                int slot = pow2 ? ((p_start + r) & rmask) : ((p_start + r) % raw_ring);
                reinterpret_cast<uint4*>(s_kv[r])[c8] = __ldg(reinterpret_cast<const uint4*>(kc + (size_t)slot * 512) + c8);
            } else {
                reinterpret_cast<uint4*>(s_kv[r])[c8] = make_uint4(0u, 0u, 0u, 0u);
            }
        }
        __syncthreads();
        for (int p0 = p_start; p0 < q0; p0 += 16) {
            int tile_len = q0 - p0;
            if (tile_len > 16) tile_len = 16;
            uint4 nxt[4];
            bool has_next = (p0 + 16 < q0);
            if (has_next) {
                int nlen = q0 - (p0 + 16);
                if (nlen > 16) nlen = 16;
                #pragma unroll
                for (int k = 0; k < 4; ++k) {
                    int i = t + k * 256;
                    int r = i >> 6;
                    int c8 = i & 63;
                    if (r < nlen) {
                        int slot = pow2 ? ((p0 + 16 + r) & rmask) : ((p0 + 16 + r) % raw_ring);
                        nxt[k] = __ldg(reinterpret_cast<const uint4*>(kc + (size_t)slot * 512) + c8);
                    } else {
                        nxt[k] = make_uint4(0u, 0u, 0u, 0u);
                    }
                }
            }
            process_tile(tile_len);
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

    if (blk > 0) {
        int nu4 = blk * 64;
        const uint4* src = reinterpret_cast<const uint4*>(kb);
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            int i = t + k * 256;
            reinterpret_cast<uint4*>(s_kv[i >> 6])[i & 63] = (i < nu4) ? __ldg(src + i) : make_uint4(0u, 0u, 0u, 0u);
        }
        __syncthreads();
        process_tile(blk);
    }

    int col_w = warp * 64;
    int rope_off = 512 - rope_dim;
    int rp = q0 + rope_shift;
    if (rp < 0) rp = 0;
    int pos = rp + (mr - u * blk);
    float r_cs[8], r_sn[8];
    bool in_rope = (rope_dim > 0 && col_w + 64 > rope_off);
    if (in_rope) {
        #pragma unroll
        for (int nb = 0; nb < 8; ++nb) {
            int col_abs = col_w + nb * 8 + tid * 2;
            if (col_abs >= rope_off) {
                int ri = (col_abs - rope_off) >> 1;
                float ang = mm_yarn_angle(pos, ri, rope_dim, rope_theta, 0);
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

template <int HB>
__global__ void mqa_attn_sink_causal_multi_f16_k(
    const half* __restrict__ q, const half* __restrict__ k_cache, const half* __restrict__ comp_kv,
    const float* __restrict__ attn_sink, half* __restrict__ out, int n_heads,
    const int* __restrict__ d_slot_base, const int* __restrict__ d_pos,
    int slot_ctx, int raw_ring, int sliding_window, int comp_ratio, float scale,
    int rope_dim, float rope_theta, int rope_orig
) {
    int h0 = blockIdx.x * HB;
    int mr = blockIdx.y;
    int t = threadIdx.x;
    int warp = t >> 5;
    int lane = t & 31;
    int base = d_slot_base[mr];
    int pos = d_pos[mr];
    int seq_len = pos + 1;
    if (seq_len > slot_ctx) seq_len = slot_ctx;
    int p_start = (sliding_window > 0 && seq_len > sliding_window) ? (seq_len - sliding_window) : 0;
    int raw_base = (raw_ring == slot_ctx) ? base : ((base / slot_ctx) * raw_ring);
    const half* kc = k_cache + (size_t)raw_base * 512;
    const half* ck = (comp_kv && comp_ratio > 0) ? (comp_kv + (size_t)(base / comp_ratio) * 512) : nullptr;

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

    __shared__ float wsum[4][HB][8];
    __shared__ float s_score[4][HB];

    int p = p_start;
    for (; p + 3 < seq_len; p += 4) {
        float2 kv0 = __half22float2(__ldg(reinterpret_cast<const half2*>(kc + (size_t)((p + 0) % raw_ring) * 512) + t));
        float2 kv1 = __half22float2(__ldg(reinterpret_cast<const half2*>(kc + (size_t)((p + 1) % raw_ring) * 512) + t));
        float2 kv2 = __half22float2(__ldg(reinterpret_cast<const half2*>(kc + (size_t)((p + 2) % raw_ring) * 512) + t));
        float2 kv3 = __half22float2(__ldg(reinterpret_cast<const half2*>(kc + (size_t)((p + 3) % raw_ring) * 512) + t));
        #pragma unroll
        for (int j = 0; j < HB; ++j) {
            float d0 = fmaf(qx[j], kv0.x, qy[j] * kv0.y);
            float d1 = fmaf(qx[j], kv1.x, qy[j] * kv1.y);
            float d2 = fmaf(qx[j], kv2.x, qy[j] * kv2.y);
            float d3 = fmaf(qx[j], kv3.x, qy[j] * kv3.y);
            for (int m = 16; m > 0; m >>= 1) {
                d0 += __shfl_xor_sync(0xFFFFFFFFu, d0, m);
                d1 += __shfl_xor_sync(0xFFFFFFFFu, d1, m);
                d2 += __shfl_xor_sync(0xFFFFFFFFu, d2, m);
                d3 += __shfl_xor_sync(0xFFFFFFFFu, d3, m);
            }
            if (lane == 0) {
                wsum[0][j][warp] = d0;
                wsum[1][j][warp] = d1;
                wsum[2][j][warp] = d2;
                wsum[3][j][warp] = d3;
            }
        }
        __syncthreads();
        for (int s = warp; s < 4 * HB; s += 8) {
            int ti = s / HB;
            int hj = s % HB;
            float v = (lane < 8) ? wsum[ti][hj][lane] : 0.0f;
            for (int m = 4; m > 0; m >>= 1) v += __shfl_xor_sync(0xFFFFFFFFu, v, m);
            if (lane == 0) s_score[ti][hj] = v * scale;
        }
        __syncthreads();
        #pragma unroll
        for (int j = 0; j < HB; ++j) {
            float sc0 = s_score[0][j], sc1 = s_score[1][j], sc2 = s_score[2][j], sc3 = s_score[3][j];
            float nm = fmaxf(m_max[j], fmaxf(fmaxf(sc0, sc1), fmaxf(sc2, sc3)));
            float alpha = exp2f((m_max[j] - nm) * 1.44269504f);
            float b0 = exp2f((sc0 - nm) * 1.44269504f);
            float b1 = exp2f((sc1 - nm) * 1.44269504f);
            float b2 = exp2f((sc2 - nm) * 1.44269504f);
            float b3 = exp2f((sc3 - nm) * 1.44269504f);
            l_sum[j] = l_sum[j] * alpha + (b0 + b1 + b2 + b3);
            m_max[j] = nm;
            ax[j] = fmaf(ax[j], alpha, fmaf(b0, kv0.x, fmaf(b1, kv1.x, fmaf(b2, kv2.x, b3 * kv3.x))));
            ay[j] = fmaf(ay[j], alpha, fmaf(b0, kv0.y, fmaf(b1, kv1.y, fmaf(b2, kv2.y, b3 * kv3.y))));
        }
    }
    for (; p < seq_len; ++p) {
        float2 kv = __half22float2(__ldg(reinterpret_cast<const half2*>(kc + (size_t)(p % raw_ring) * 512) + t));
        #pragma unroll
        for (int j = 0; j < HB; ++j) {
            float d = fmaf(qx[j], kv.x, qy[j] * kv.y);
            for (int m = 16; m > 0; m >>= 1) d += __shfl_xor_sync(0xFFFFFFFFu, d, m);
            if (lane == 0) wsum[0][j][warp] = d;
        }
        __syncthreads();
        if (warp < HB) {
            float v = (lane < 8) ? wsum[0][warp][lane] : 0.0f;
            for (int m = 4; m > 0; m >>= 1) v += __shfl_xor_sync(0xFFFFFFFFu, v, m);
            if (lane == 0) s_score[0][warp] = v * scale;
        }
        __syncthreads();
        #pragma unroll
        for (int j = 0; j < HB; ++j) {
            float score = s_score[0][j];
            float nm = fmaxf(m_max[j], score);
            float alpha = exp2f((m_max[j] - nm) * 1.44269504f);
            float beta = exp2f((score - nm) * 1.44269504f);
            l_sum[j] = l_sum[j] * alpha + beta;
            m_max[j] = nm;
            ax[j] = fmaf(ax[j], alpha, beta * kv.x);
            ay[j] = fmaf(ay[j], alpha, beta * kv.y);
        }
    }

    if (ck) {
        int n_comp = seq_len / comp_ratio;
        for (int c = 0; c < n_comp; ++c) {
            float2 kv = __half22float2(__ldg(reinterpret_cast<const half2*>(ck + (size_t)c * 512) + t));
            #pragma unroll
            for (int j = 0; j < HB; ++j) {
                float d = fmaf(qx[j], kv.x, qy[j] * kv.y);
                for (int m = 16; m > 0; m >>= 1) d += __shfl_xor_sync(0xFFFFFFFFu, d, m);
                if (lane == 0) wsum[0][j][warp] = d;
            }
            __syncthreads();
            if (warp < HB) {
                float v = (lane < 8) ? wsum[0][warp][lane] : 0.0f;
                for (int m = 4; m > 0; m >>= 1) v += __shfl_xor_sync(0xFFFFFFFFu, v, m);
                if (lane == 0) s_score[0][warp] = v * scale;
            }
            __syncthreads();
            #pragma unroll
            for (int j = 0; j < HB; ++j) {
                float score = s_score[0][j];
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
        float ang = mm_yarn_angle(pos, t - rope_off2, rope_dim, rope_theta, rope_orig);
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

template <int HB>
__global__ void mqa_attn_sink_dspark_multi_f16_k(
    const half* __restrict__ q, const half* __restrict__ k_cache, const half* __restrict__ kv_blk,
    const float* __restrict__ attn_sink, half* __restrict__ out, int n_heads, int blk,
    const int* __restrict__ d_slot_base, const int* __restrict__ d_pos0,
    int slot_ctx, int raw_ring, int sliding_window, float scale, int rope_dim, float rope_theta, int rope_shift
) {
    int h0 = blockIdx.x * HB;
    int mr = blockIdx.y;
    int u = mr / blk;
    int t = threadIdx.x;
    int warp = t >> 5;
    int lane = t & 31;
    int base = d_slot_base[u];
    int q0 = d_pos0[u];
    int p_start = (sliding_window > 0 && q0 > sliding_window) ? (q0 - sliding_window) : 0;
    int raw_base = (raw_ring == slot_ctx) ? base : ((base / slot_ctx) * raw_ring);
    const half* kc = k_cache + (size_t)raw_base * 512;
    const half* kb = kv_blk + (size_t)(u * blk) * 512;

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

    __shared__ float wsum[4][HB][8];
    __shared__ float s_score[4][HB];

    int p = p_start;
    for (; p + 3 < q0; p += 4) {
        float2 kv0 = __half22float2(__ldg(reinterpret_cast<const half2*>(kc + (size_t)((p + 0) % raw_ring) * 512) + t));
        float2 kv1 = __half22float2(__ldg(reinterpret_cast<const half2*>(kc + (size_t)((p + 1) % raw_ring) * 512) + t));
        float2 kv2 = __half22float2(__ldg(reinterpret_cast<const half2*>(kc + (size_t)((p + 2) % raw_ring) * 512) + t));
        float2 kv3 = __half22float2(__ldg(reinterpret_cast<const half2*>(kc + (size_t)((p + 3) % raw_ring) * 512) + t));
        #pragma unroll
        for (int j = 0; j < HB; ++j) {
            float d0 = fmaf(qx[j], kv0.x, qy[j] * kv0.y);
            float d1 = fmaf(qx[j], kv1.x, qy[j] * kv1.y);
            float d2 = fmaf(qx[j], kv2.x, qy[j] * kv2.y);
            float d3 = fmaf(qx[j], kv3.x, qy[j] * kv3.y);
            for (int m = 16; m > 0; m >>= 1) {
                d0 += __shfl_xor_sync(0xFFFFFFFFu, d0, m);
                d1 += __shfl_xor_sync(0xFFFFFFFFu, d1, m);
                d2 += __shfl_xor_sync(0xFFFFFFFFu, d2, m);
                d3 += __shfl_xor_sync(0xFFFFFFFFu, d3, m);
            }
            if (lane == 0) {
                wsum[0][j][warp] = d0;
                wsum[1][j][warp] = d1;
                wsum[2][j][warp] = d2;
                wsum[3][j][warp] = d3;
            }
        }
        __syncthreads();
        for (int s = warp; s < 4 * HB; s += 8) {
            int ti = s / HB;
            int hj = s % HB;
            float v = (lane < 8) ? wsum[ti][hj][lane] : 0.0f;
            for (int m = 4; m > 0; m >>= 1) v += __shfl_xor_sync(0xFFFFFFFFu, v, m);
            if (lane == 0) s_score[ti][hj] = v * scale;
        }
        __syncthreads();
        #pragma unroll
        for (int j = 0; j < HB; ++j) {
            float sc0 = s_score[0][j], sc1 = s_score[1][j], sc2 = s_score[2][j], sc3 = s_score[3][j];
            float nm = fmaxf(m_max[j], fmaxf(fmaxf(sc0, sc1), fmaxf(sc2, sc3)));
            float alpha = exp2f((m_max[j] - nm) * 1.44269504f);
            float b0 = exp2f((sc0 - nm) * 1.44269504f);
            float b1 = exp2f((sc1 - nm) * 1.44269504f);
            float b2 = exp2f((sc2 - nm) * 1.44269504f);
            float b3 = exp2f((sc3 - nm) * 1.44269504f);
            l_sum[j] = l_sum[j] * alpha + (b0 + b1 + b2 + b3);
            m_max[j] = nm;
            ax[j] = fmaf(ax[j], alpha, fmaf(b0, kv0.x, fmaf(b1, kv1.x, fmaf(b2, kv2.x, b3 * kv3.x))));
            ay[j] = fmaf(ay[j], alpha, fmaf(b0, kv0.y, fmaf(b1, kv1.y, fmaf(b2, kv2.y, b3 * kv3.y))));
        }
    }
    for (; p < q0; ++p) {
        float2 kv = __half22float2(__ldg(reinterpret_cast<const half2*>(kc + (size_t)(p % raw_ring) * 512) + t));
        #pragma unroll
        for (int j = 0; j < HB; ++j) {
            float d = fmaf(qx[j], kv.x, qy[j] * kv.y);
            for (int m = 16; m > 0; m >>= 1) d += __shfl_xor_sync(0xFFFFFFFFu, d, m);
            if (lane == 0) wsum[0][j][warp] = d;
        }
        __syncthreads();
        if (warp < HB) {
            float v = (lane < 8) ? wsum[0][warp][lane] : 0.0f;
            for (int m = 4; m > 0; m >>= 1) v += __shfl_xor_sync(0xFFFFFFFFu, v, m);
            if (lane == 0) s_score[0][warp] = v * scale;
        }
        __syncthreads();
        #pragma unroll
        for (int j = 0; j < HB; ++j) {
            float score = s_score[0][j];
            float nm = fmaxf(m_max[j], score);
            float alpha = exp2f((m_max[j] - nm) * 1.44269504f);
            float beta = exp2f((score - nm) * 1.44269504f);
            l_sum[j] = l_sum[j] * alpha + beta;
            m_max[j] = nm;
            ax[j] = fmaf(ax[j], alpha, beta * kv.x);
            ay[j] = fmaf(ay[j], alpha, beta * kv.y);
        }
    }

    for (int b = 0; b < blk; ++b) {
        float2 kv = __half22float2(__ldg(reinterpret_cast<const half2*>(kb + (size_t)b * 512) + t));
        #pragma unroll
        for (int j = 0; j < HB; ++j) {
            float d = fmaf(qx[j], kv.x, qy[j] * kv.y);
            for (int m = 16; m > 0; m >>= 1) d += __shfl_xor_sync(0xFFFFFFFFu, d, m);
            if (lane == 0) wsum[0][j][warp] = d;
        }
        __syncthreads();
        if (warp < HB) {
            float v = (lane < 8) ? wsum[0][warp][lane] : 0.0f;
            for (int m = 4; m > 0; m >>= 1) v += __shfl_xor_sync(0xFFFFFFFFu, v, m);
            if (lane == 0) s_score[0][warp] = v * scale;
        }
        __syncthreads();
        #pragma unroll
        for (int j = 0; j < HB; ++j) {
            float score = s_score[0][j];
            float nm = fmaxf(m_max[j], score);
            float alpha = exp2f((m_max[j] - nm) * 1.44269504f);
            float beta = exp2f((score - nm) * 1.44269504f);
            l_sum[j] = l_sum[j] * alpha + beta;
            m_max[j] = nm;
            ax[j] = fmaf(ax[j], alpha, beta * kv.x);
            ay[j] = fmaf(ay[j], alpha, beta * kv.y);
        }
    }

    int rope_off2 = (512 - rope_dim) >> 1;
    bool do_inv_rope = (rope_dim > 0 && t >= rope_off2);
    float r_cs = 1.0f, r_sn = 0.0f;
    if (do_inv_rope) {
        int rp = q0 + rope_shift;
        if (rp < 0) rp = 0;
        int pos = rp + (mr - u * blk);
        float ang = mm_yarn_angle(pos, t - rope_off2, rope_dim, rope_theta, 0);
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

extern "C" {

void rad_cuda_mqa_attn_sink_causal_multi_f16(
    const half* q, const half* k_cache, const half* comp_kv, const float* attn_sink,
    half* out, int M, int n_heads, const int* d_slot_base, const int* d_pos,
    int slot_ctx, int raw_ring, int sliding_window, int comp_ratio, float scale,
    int rope_dim, float rope_theta, int rope_orig, cudaStream_t stream
) {
    if ((n_heads % 32) == 0 && M >= 48) {
        mqa_flash_mma_causal_multi_f16_k<2><<<dim3(n_heads / 32, M), 256, 0, stream>>>(
            q, k_cache, comp_kv, attn_sink, out, n_heads, d_slot_base, d_pos,
            slot_ctx, raw_ring, sliding_window, comp_ratio, scale, rope_dim, rope_theta, rope_orig
        );
        return;
    }
    if ((n_heads % 16) == 0 && M >= 1) {
        mqa_flash_mma_causal_multi_f16_k<1><<<dim3(n_heads / 16, M), 256, 0, stream>>>(
            q, k_cache, comp_kv, attn_sink, out, n_heads, d_slot_base, d_pos,
            slot_ctx, raw_ring, sliding_window, comp_ratio, scale, rope_dim, rope_theta, rope_orig
        );
        return;
    }
    if ((n_heads % 4) == 0 && (n_heads / 8) * M < 48) {
        mqa_attn_sink_causal_multi_f16_k<4><<<dim3(n_heads / 4, M), 256, 0, stream>>>(
            q, k_cache, comp_kv, attn_sink, out, n_heads, d_slot_base, d_pos,
            slot_ctx, raw_ring, sliding_window, comp_ratio, scale, rope_dim, rope_theta, rope_orig
        );
        return;
    }
    if ((n_heads % 8) == 0) {
        mqa_attn_sink_causal_multi_f16_k<8><<<dim3(n_heads / 8, M), 256, 0, stream>>>(
            q, k_cache, comp_kv, attn_sink, out, n_heads, d_slot_base, d_pos,
            slot_ctx, raw_ring, sliding_window, comp_ratio, scale, rope_dim, rope_theta, rope_orig
        );
    } else {
        mqa_attn_sink_causal_multi_f16_k<4><<<dim3(n_heads / 4, M), 256, 0, stream>>>(
            q, k_cache, comp_kv, attn_sink, out, n_heads, d_slot_base, d_pos,
            slot_ctx, raw_ring, sliding_window, comp_ratio, scale, rope_dim, rope_theta, rope_orig
        );
    }
}

void rad_cuda_mqa_attn_sink_dspark_multi_f16(
    const half* q, const half* k_cache, const half* kv_blk, const float* attn_sink,
    half* out, int n_users, int blk, int n_heads, const int* d_slot_base, const int* d_pos0,
    int slot_ctx, int raw_ring, int sliding_window, float scale, int rope_dim, float rope_theta, int rope_shift, cudaStream_t stream
) {
    int total_m = n_users * blk;
    if ((n_heads % 32) == 0 && total_m >= 48) {
        mqa_flash_mma_dspark_multi_f16_k<2><<<dim3(n_heads / 32, total_m), 256, 0, stream>>>(
            q, k_cache, kv_blk, attn_sink, out, n_heads, blk, d_slot_base, d_pos0,
            slot_ctx, raw_ring, sliding_window, scale, rope_dim, rope_theta, rope_shift
        );
        return;
    }
    if ((n_heads % 16) == 0 && total_m >= 4) {
        mqa_flash_mma_dspark_multi_f16_k<1><<<dim3(n_heads / 16, total_m), 256, 0, stream>>>(
            q, k_cache, kv_blk, attn_sink, out, n_heads, blk, d_slot_base, d_pos0,
            slot_ctx, raw_ring, sliding_window, scale, rope_dim, rope_theta, rope_shift
        );
        return;
    }
    if ((n_heads % 4) == 0 && (n_heads / 8) * total_m < 48) {
        mqa_attn_sink_dspark_multi_f16_k<4><<<dim3(n_heads / 4, total_m), 256, 0, stream>>>(
            q, k_cache, kv_blk, attn_sink, out, n_heads, blk, d_slot_base, d_pos0,
            slot_ctx, raw_ring, sliding_window, scale, rope_dim, rope_theta, rope_shift
        );
        return;
    }
    if ((n_heads % 8) == 0) {
        mqa_attn_sink_dspark_multi_f16_k<8><<<dim3(n_heads / 8, total_m), 256, 0, stream>>>(
            q, k_cache, kv_blk, attn_sink, out, n_heads, blk, d_slot_base, d_pos0,
            slot_ctx, raw_ring, sliding_window, scale, rope_dim, rope_theta, rope_shift
        );
    } else {
        mqa_attn_sink_dspark_multi_f16_k<4><<<dim3(n_heads / 4, total_m), 256, 0, stream>>>(
            q, k_cache, kv_blk, attn_sink, out, n_heads, blk, d_slot_base, d_pos0,
            slot_ctx, raw_ring, sliding_window, scale, rope_dim, rope_theta, rope_shift
        );
    }
}

}
