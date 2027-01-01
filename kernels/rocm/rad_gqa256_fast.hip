#include "rad_wmma_common.cuh"
#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>
#include <stdint.h>
#include <stdlib.h>
#include <math.h>

static constexpr float GQA256_LOG2E = 1.4426950408889634f;

extern "C" void rad_rocm_invalidate_xi8(const void* xq);
extern "C" int rad_rocm_kv_ring_mask(const void* ptr);

static __device__ __forceinline__ void gqa_store_q8_1_warp32(void* out_q8, size_t blk_idx, float val, int lane) {
    float amax = fabsf(val);
    amax = fmaxf(amax, __shfl_xor(amax, 16, 32));
    amax = fmaxf(amax, __shfl_xor(amax, 8, 32));
    amax = fmaxf(amax, __shfl_xor(amax, 4, 32));
    amax = fmaxf(amax, __shfl_xor(amax, 2, 32));
    amax = fmaxf(amax, __shfl_xor(amax, 1, 32));
    float d = amax * (1.0f / 127.0f);
    float inv = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
    int qv = max(-127, min(127, __float2int_rn(val * inv)));
    int qsum = qv;
    qsum += __shfl_xor(qsum, 16, 32);
    qsum += __shfl_xor(qsum, 8, 32);
    qsum += __shfl_xor(qsum, 4, 32);
    qsum += __shfl_xor(qsum, 2, 32);
    qsum += __shfl_xor(qsum, 1, 32);
    int32_t* dst = reinterpret_cast<int32_t*>(out_q8) + blk_idx * 10u;
    if (lane == 0) {
        dst[0] = __float_as_int(d);
        dst[1] = qsum;
    }
    reinterpret_cast<int8_t*>(dst + 2)[lane] = (int8_t)qv;
}

static __device__ __forceinline__ int gqa256_eff_splits(int span, int n_splits) {
    int es = (span >= 32768) ? n_splits
        : (span >= 8192 ? 128 : (span >= 2048 ? 64 : (span >= 512 ? 16 : 8)));
    return es < n_splits ? es : n_splits;
}

__launch_bounds__(256, 2)
__global__ void rad_rocm_gqa_prefill_dh256_gqa_wmma_k(
    const float* __restrict__ q,
    const __half* __restrict__ kc,
    const __half* __restrict__ vc,
    const int* __restrict__ d_mask,
    float* __restrict__ out,
    int pos0, int b_cnt, int n_head, int n_head_kv, int swa_window, float softcap, int use_mask, int ring_mask
) {
    int gqa = n_head / n_head_kv;
    int qtok_per_blk = 64 / gqa;
    int kh = blockIdx.x;
    int t_blk = blockIdx.y * qtok_per_blk;
    if (kh >= n_head_kv || t_blk >= b_cnt) return;

    int tid = threadIdx.x;
    int wid = tid >> 5;
    int qw = wid & 3;
    int dw = wid >> 2;
    int d_off = dw * 128;
    int lane = tid & 31;
    int col = lane & 15;
    int half = lane >> 4;

    int qi_local = qw * 16 + col;
    int t_local = qi_local / gqa;
    int h_local = qi_local % gqa;
    int q_idx = t_blk + t_local;
    int h = kh * gqa + h_local;
    bool vq = (t_local < qtok_per_blk) && (q_idx < b_cnt);
    bool warp_active = ((qw * 16) < qtok_per_blk * gqa) && ((t_blk + (qw * 16) / gqa) < b_cnt);
    int q_pos = pos0 + q_idx;
    int win_lo_q = (swa_window > 0 && q_pos + 1 > swa_window) ? (q_pos + 1 - swa_window) : 0;

    int min_q_pos = pos0 + t_blk;
    int max_q_pos = pos0 + min(t_blk + qtok_per_blk - 1, b_cnt - 1);
    int k_start = (swa_window > 0 && min_q_pos + 1 > swa_window)
        ? (ring_mask ? (min_q_pos + 1 - swa_window) : ((min_q_pos + 1 - swa_window) & ~15))
        : 0;
    int k_end = max_q_pos + 1;

    int stride_q = n_head * 256;
    int stride_kv = n_head_kv * 256;
    float q_scale = 0.0625f * (softcap > 0.0f ? 1.0f : GQA256_LOG2E);

    wmma_h8_v q_reg[8];
    if (vq) {
        const float4* qh4 = reinterpret_cast<const float4*>(q + (size_t)q_idx * stride_q + (size_t)h * 256u);
#pragma unroll
        for (int db = 0; db < 8; ++db) {
            int d4 = (d_off + db * 16 + half * 8) >> 2;
            float4 qv0 = qh4[d4];
            float4 qv1 = qh4[d4 + 1];
            q_reg[db][0] = (_Float16)(qv0.x * q_scale);
            q_reg[db][1] = (_Float16)(qv0.y * q_scale);
            q_reg[db][2] = (_Float16)(qv0.z * q_scale);
            q_reg[db][3] = (_Float16)(qv0.w * q_scale);
            q_reg[db][4] = (_Float16)(qv1.x * q_scale);
            q_reg[db][5] = (_Float16)(qv1.y * q_scale);
            q_reg[db][6] = (_Float16)(qv1.z * q_scale);
            q_reg[db][7] = (_Float16)(qv1.w * q_scale);
        }
    } else {
#pragma unroll
        for (int db = 0; db < 8; ++db) {
#pragma unroll
            for (int j = 0; j < 8; ++j) q_reg[db][j] = (_Float16)0.0f;
        }
    }

    float m_q = -1e30f;
    float l_q = 0.0f;
    wmma_f8_v o_acc[8];
#pragma unroll
    for (int db = 0; db < 8; ++db) o_acc[db] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};

    __shared__ __align__(16) _Float16 sm_k[16][264];
    __shared__ __align__(16) _Float16 sm_vt[256][24];
    __shared__ float sm_s[4][2][16][18];
    const _Float16* kc_f = reinterpret_cast<const _Float16*>(kc);
    const _Float16* vc_f = reinterpret_cast<const _Float16*>(vc);

    int load_tk0 = tid >> 5;
    int load_d8 = (tid & 31) * 8;
    int load_tk1 = load_tk0 + 8;

    uint4 pk0 = make_uint4(0u, 0u, 0u, 0u);
    uint4 pk1 = make_uint4(0u, 0u, 0u, 0u);
    if (k_start < k_end) {
        int n0 = min(16, k_end - k_start);
        int s0 = ring_mask ? ((k_start + load_tk0) & ring_mask) : (k_start + load_tk0);
        int s1 = ring_mask ? ((k_start + load_tk1) & ring_mask) : (k_start + load_tk1);
        if (load_tk0 < n0) pk0 = *reinterpret_cast<const uint4*>(kc_f + (size_t)s0 * stride_kv + (size_t)kh * 256u + load_d8);
        if (load_tk1 < n0) pk1 = *reinterpret_cast<const uint4*>(kc_f + (size_t)s1 * stride_kv + (size_t)kh * 256u + load_d8);
    }

    for (int k_base = k_start; k_base < k_end; k_base += 16) {
        int n_kv = min(16, k_end - k_base);
        *reinterpret_cast<uint4*>(&sm_k[load_tk0][load_d8]) = pk0;
        *reinterpret_cast<uint4*>(&sm_k[load_tk1][load_d8]) = pk1;
        __syncthreads();

        int nxt_base = k_base + 16;
        if (nxt_base < k_end) {
            int n_nxt = min(16, k_end - nxt_base);
            int s0 = ring_mask ? ((nxt_base + load_tk0) & ring_mask) : (nxt_base + load_tk0);
            int s1 = ring_mask ? ((nxt_base + load_tk1) & ring_mask) : (nxt_base + load_tk1);
            pk0 = (load_tk0 < n_nxt) ? *reinterpret_cast<const uint4*>(kc_f + (size_t)s0 * stride_kv + (size_t)kh * 256u + load_d8) : make_uint4(0u, 0u, 0u, 0u);
            pk1 = (load_tk1 < n_nxt) ? *reinterpret_cast<const uint4*>(kc_f + (size_t)s1 * stride_kv + (size_t)kh * 256u + load_d8) : make_uint4(0u, 0u, 0u, 0u);
        }

        wmma_f8_v s_v = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
        if (warp_active) {
#pragma unroll
            for (int db = 0; db < 8; ++db) {
                int dbase = d_off + db * 16 + half * 8;
                uint4 kv4 = *reinterpret_cast<const uint4*>(&sm_k[col][dbase]);
                s_v = rad_wmma_f32_16x16x16_f16(*reinterpret_cast<const wmma_h8_v*>(&kv4), q_reg[db], s_v);
            }
#pragma unroll
            for (int i = 0; i < 8; ++i) sm_s[qw][dw][col][half * 8 + i] = s_v[i];
        }
        __syncthreads();

        float local_max = -1e30f;
        float sc_arr[8];
        if (warp_active) {
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                int tk = half * 8 + i;
                int ks = k_base + tk;
                bool ok = vq && (tk < n_kv) && (ks <= q_pos) && (ks >= win_lo_q);
                if (ok && use_mask && ks >= pos0 && ks < pos0 + b_cnt && d_mask[ks - pos0] == 0) ok = false;
                if (ok) {
                    float sc = s_v[i] + sm_s[qw][dw ^ 1][col][tk];
                    if (softcap > 0.0f) sc = softcap * tanhf(sc / softcap) * GQA256_LOG2E;
                    sc_arr[i] = sc;
                    local_max = fmaxf(local_max, sc);
                } else {
                    sc_arr[i] = -1e30f;
                }
            }
        } else {
#pragma unroll
            for (int i = 0; i < 8; ++i) sc_arr[i] = -1e30f;
        }
        float tile_max = fmaxf(local_max, __shfl_xor(local_max, 16, 32));
        bool lane_need = (vq && tile_max > -1e20f && (m_q < -1e29f || tile_max >= m_q - 24.0f));
        if (!__syncthreads_or(lane_need)) continue;

        if (load_tk0 < n_kv) {
            int s0 = ring_mask ? ((k_base + load_tk0) & ring_mask) : (k_base + load_tk0);
            uint4 vv0 = *reinterpret_cast<const uint4*>(vc_f + (size_t)s0 * stride_kv + (size_t)kh * 256u + load_d8);
            const _Float16* vp0 = reinterpret_cast<const _Float16*>(&vv0);
#pragma unroll
            for (int j = 0; j < 8; ++j) sm_vt[load_d8 + j][load_tk0] = vp0[j];
        } else {
#pragma unroll
            for (int j = 0; j < 8; ++j) sm_vt[load_d8 + j][load_tk0] = (_Float16)0.0f;
        }
        if (load_tk1 < n_kv) {
            int s1 = ring_mask ? ((k_base + load_tk1) & ring_mask) : (k_base + load_tk1);
            uint4 vv1 = *reinterpret_cast<const uint4*>(vc_f + (size_t)s1 * stride_kv + (size_t)kh * 256u + load_d8);
            const _Float16* vp1 = reinterpret_cast<const _Float16*>(&vv1);
#pragma unroll
            for (int j = 0; j < 8; ++j) sm_vt[load_d8 + j][load_tk1] = vp1[j];
        } else {
#pragma unroll
            for (int j = 0; j < 8; ++j) sm_vt[load_d8 + j][load_tk1] = (_Float16)0.0f;
        }
        __syncthreads();

        if (__any(lane_need)) {
            float m_new = lane_need ? fmaxf(m_q, tile_max) : m_q;
            bool need_rescale = (lane_need && m_q > -1e29f && m_new > m_q);
            float alpha = (!lane_need) ? 1.0f : ((m_q > -1e29f) ? (need_rescale ? exp2f(m_q - m_new) : 1.0f) : 0.0f);
            wmma_h8_v p_reg;
            float local_sum = 0.0f;
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                float p = (lane_need && sc_arr[i] > -1e20f) ? exp2f(sc_arr[i] - m_new) : 0.0f;
                p_reg[i] = (_Float16)p;
                local_sum += p;
            }
            if (lane_need) {
                l_q = l_q * alpha + local_sum + __shfl_xor(local_sum, 16, 32);
                m_q = m_new;
                if (alpha != 1.0f) {
#pragma unroll
                    for (int db = 0; db < 8; ++db) o_acc[db] *= alpha;
                }
            }
#if RAD_ROCM_IS_GFX11
            wmma_h16_v p16 = rad_gfx11_pack_h16_from_half8(p_reg, half);
#pragma unroll
            for (int db = 0; db < 8; ++db) {
                int d_row = d_off + db * 16 + rad_gfx11_src_a(col);
                wmma_h16_v vt16 = rad_gfx11_load_h16(&sm_vt[d_row][0]);
                o_acc[db] = rad_wmma_f32_16x16x16_f16_gfx11(vt16, p16, o_acc[db]);
            }
#else
#pragma unroll
            for (int db = 0; db < 8; ++db) {
                int d_row = d_off + db * 16 + col;
                uint4 vt4 = *reinterpret_cast<const uint4*>(&sm_vt[d_row][half * 8]);
                o_acc[db] = rad_wmma_f32_16x16x16_f16(*reinterpret_cast<const wmma_h8_v*>(&vt4), p_reg, o_acc[db]);
            }
#endif
        }
        __syncthreads();
    }

    if (vq) {
        float inv_l = l_q > 0.0f ? (1.0f / l_q) : 0.0f;
        float* oh = out + (size_t)q_idx * stride_q + (size_t)h * 256u;
#pragma unroll
        for (int db = 0; db < 8; ++db) {
#pragma unroll
            for (int i = 0; i < 8; ++i) oh[d_off + db * 16 + half * 8 + i] = o_acc[db][i] * inv_l;
        }
    }
}

#if defined(RAD_GFX12)
__launch_bounds__(512, 2)
__global__ void rad_rocm_gqa_prefill_dh256_gqa_fp8_wmma_k(
    const float* __restrict__ q,
    const __half* __restrict__ kc,
    const __half* __restrict__ vc,
    const int* __restrict__ d_mask,
    float* __restrict__ out,
    int pos0, int b_cnt, int n_head, int n_head_kv, int swa_window, float softcap, int use_mask, int ring_mask
) {
#if RAD_ROCM_IS_GFX12
    int gqa = n_head / n_head_kv;
    int qtok_per_blk = 128 / gqa;
    int kh = blockIdx.x;
    int t_blk = blockIdx.y * qtok_per_blk;
    if (kh >= n_head_kv || t_blk >= b_cnt) return;

    int tid = threadIdx.x;
    int wid = tid >> 5;
    int qw = wid & 7;
    int dw = wid >> 3;
    int d_off = dw * 128;
    int lane = tid & 31;
    int col = lane & 15;
    int half = lane >> 4;

    int qi_local = qw * 16 + col;
    int t_local = qi_local / gqa;
    int h_local = qi_local % gqa;
    int q_idx = t_blk + t_local;
    int h = kh * gqa + h_local;
    bool vq = (t_local < qtok_per_blk) && (q_idx < b_cnt);
    bool warp_active = ((qw * 16) < qtok_per_blk * gqa) && ((t_blk + (qw * 16) / gqa) < b_cnt);
    int q_pos = pos0 + q_idx;
    int win_lo_q = (swa_window > 0 && q_pos + 1 > swa_window) ? (q_pos + 1 - swa_window) : 0;

    int min_q_pos = pos0 + t_blk;
    int max_q_pos = pos0 + min(t_blk + qtok_per_blk - 1, b_cnt - 1);
    int k_start = (swa_window > 0 && min_q_pos + 1 > swa_window)
        ? (ring_mask ? (min_q_pos + 1 - swa_window) : ((min_q_pos + 1 - swa_window) & ~15))
        : 0;
    int k_end = max_q_pos + 1;

    int stride_q = n_head * 256;
    int stride_kv = n_head_kv * 256;
    float q_scale = 0.0625f * (softcap > 0.0f ? 1.0f : GQA256_LOG2E);

    wmma_i2_v q_reg[8];
    if (vq) {
        const float4* qh4 = reinterpret_cast<const float4*>(q + (size_t)q_idx * stride_q + (size_t)h * 256u);
#pragma unroll
        for (int db = 0; db < 8; ++db) {
            int d4 = (d_off + db * 16 + half * 8) >> 2;
            float4 qv0 = qh4[d4];
            float4 qv1 = qh4[d4 + 1];
            q_reg[db][0] = rad_pack4_fp8(qv0.x * q_scale, qv0.y * q_scale, qv0.z * q_scale, qv0.w * q_scale);
            q_reg[db][1] = rad_pack4_fp8(qv1.x * q_scale, qv1.y * q_scale, qv1.z * q_scale, qv1.w * q_scale);
        }
    } else {
#pragma unroll
        for (int db = 0; db < 8; ++db) {
            q_reg[db][0] = 0;
            q_reg[db][1] = 0;
        }
    }

    float m_q = -1e30f;
    float l_q = 0.0f;
    wmma_f8_v o_acc[8];
#pragma unroll
    for (int db = 0; db < 8; ++db) o_acc[db] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};

    __shared__ __align__(16) uint8_t sm_k[16][264];
    __shared__ __align__(16) uint8_t sm_vt[256][24];
    __shared__ float sm_s[8][2][16][18];
    const _Float16* kc_f = reinterpret_cast<const _Float16*>(kc);
    const _Float16* vc_f = reinterpret_cast<const _Float16*>(vc);

    int load_tk = tid >> 5;
    int load_d8 = (tid & 31) * 8;

    uint4 pk = make_uint4(0u, 0u, 0u, 0u);
    if (k_start < k_end) {
        int n0 = min(16, k_end - k_start);
        int s0 = ring_mask ? ((k_start + load_tk) & ring_mask) : (k_start + load_tk);
        if (load_tk < n0) pk = *reinterpret_cast<const uint4*>(kc_f + (size_t)s0 * stride_kv + (size_t)kh * 256u + load_d8);
    }

    for (int k_base = k_start; k_base < k_end; k_base += 16) {
        int n_kv = min(16, k_end - k_base);
        const _Float16* kp = reinterpret_cast<const _Float16*>(&pk);
        wmma_i2_v kfp8;
        kfp8[0] = rad_pack4_fp8((float)kp[0], (float)kp[1], (float)kp[2], (float)kp[3]);
        kfp8[1] = rad_pack4_fp8((float)kp[4], (float)kp[5], (float)kp[6], (float)kp[7]);
        *reinterpret_cast<wmma_i2_v*>(&sm_k[load_tk][load_d8]) = kfp8;
        __syncthreads();

        int nxt_base = k_base + 16;
        if (nxt_base < k_end) {
            int n_nxt = min(16, k_end - nxt_base);
            int sn = ring_mask ? ((nxt_base + load_tk) & ring_mask) : (nxt_base + load_tk);
            pk = (load_tk < n_nxt) ? *reinterpret_cast<const uint4*>(kc_f + (size_t)sn * stride_kv + (size_t)kh * 256u + load_d8) : make_uint4(0u, 0u, 0u, 0u);
        }

        wmma_f8_v s_v = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
        if (warp_active) {
#pragma unroll
            for (int db = 0; db < 8; ++db) {
                int dbase = d_off + db * 16 + half * 8;
                wmma_i2_v kv2 = *reinterpret_cast<const wmma_i2_v*>(&sm_k[col][dbase]);
                s_v = rad_wmma_f32_16x16x16_fp8(kv2, q_reg[db], s_v);
            }
#pragma unroll
            for (int i = 0; i < 8; ++i) sm_s[qw][dw][col][half * 8 + i] = s_v[i];
        }
        __syncthreads();

        float local_max = -1e30f;
        float sc_arr[8];
        if (warp_active) {
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                int tk = half * 8 + i;
                int ks = k_base + tk;
                bool ok = vq && (tk < n_kv) && (ks <= q_pos) && (ks >= win_lo_q);
                if (ok && use_mask && ks >= pos0 && ks < pos0 + b_cnt && d_mask[ks - pos0] == 0) ok = false;
                if (ok) {
                    float sc = s_v[i] + sm_s[qw][dw ^ 1][col][tk];
                    if (softcap > 0.0f) sc = softcap * tanhf(sc / softcap) * GQA256_LOG2E;
                    sc_arr[i] = sc;
                    local_max = fmaxf(local_max, sc);
                } else {
                    sc_arr[i] = -1e30f;
                }
            }
        } else {
#pragma unroll
            for (int i = 0; i < 8; ++i) sc_arr[i] = -1e30f;
        }
        float tile_max = fmaxf(local_max, __shfl_xor(local_max, 16, 32));
        bool lane_need = (vq && tile_max > -1e20f && (m_q < -1e29f || tile_max >= m_q - 24.0f));
        if (!__syncthreads_or(lane_need)) continue;

        if (load_tk < n_kv) {
            int sv = ring_mask ? ((k_base + load_tk) & ring_mask) : (k_base + load_tk);
            uint4 vv = *reinterpret_cast<const uint4*>(vc_f + (size_t)sv * stride_kv + (size_t)kh * 256u + load_d8);
            const _Float16* vp = reinterpret_cast<const _Float16*>(&vv);
            uint32_t p0 = (uint32_t)rad_pack4_fp8((float)vp[0], (float)vp[1], (float)vp[2], (float)vp[3]);
            uint32_t p1 = (uint32_t)rad_pack4_fp8((float)vp[4], (float)vp[5], (float)vp[6], (float)vp[7]);
            sm_vt[load_d8 + 0][load_tk] = (uint8_t)(p0 & 0xFFu);
            sm_vt[load_d8 + 1][load_tk] = (uint8_t)((p0 >> 8) & 0xFFu);
            sm_vt[load_d8 + 2][load_tk] = (uint8_t)((p0 >> 16) & 0xFFu);
            sm_vt[load_d8 + 3][load_tk] = (uint8_t)((p0 >> 24) & 0xFFu);
            sm_vt[load_d8 + 4][load_tk] = (uint8_t)(p1 & 0xFFu);
            sm_vt[load_d8 + 5][load_tk] = (uint8_t)((p1 >> 8) & 0xFFu);
            sm_vt[load_d8 + 6][load_tk] = (uint8_t)((p1 >> 16) & 0xFFu);
            sm_vt[load_d8 + 7][load_tk] = (uint8_t)((p1 >> 24) & 0xFFu);
        } else {
#pragma unroll
            for (int j = 0; j < 8; ++j) sm_vt[load_d8 + j][load_tk] = 0u;
        }
        __syncthreads();

        if (__any(lane_need)) {
            float m_new = lane_need ? fmaxf(m_q, tile_max) : m_q;
            bool need_rescale = (lane_need && m_q > -1e29f && m_new > m_q);
            float alpha = (!lane_need) ? 1.0f : ((m_q > -1e29f) ? (need_rescale ? exp2f(m_q - m_new) : 1.0f) : 0.0f);
            float p_arr[8];
            float local_sum = 0.0f;
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                float p = (lane_need && sc_arr[i] > -1e20f) ? exp2f(sc_arr[i] - m_new) : 0.0f;
                p_arr[i] = p;
                local_sum += p;
            }
            wmma_i2_v p_reg;
            p_reg[0] = rad_pack4_fp8(p_arr[0], p_arr[1], p_arr[2], p_arr[3]);
            p_reg[1] = rad_pack4_fp8(p_arr[4], p_arr[5], p_arr[6], p_arr[7]);
            if (lane_need) {
                l_q = l_q * alpha + local_sum + __shfl_xor(local_sum, 16, 32);
                m_q = m_new;
                if (alpha != 1.0f) {
#pragma unroll
                    for (int db = 0; db < 8; ++db) o_acc[db] *= alpha;
                }
            }
#pragma unroll
            for (int db = 0; db < 8; ++db) {
                int d_row = d_off + db * 16 + col;
                wmma_i2_v vt2 = *reinterpret_cast<const wmma_i2_v*>(&sm_vt[d_row][half * 8]);
                o_acc[db] = rad_wmma_f32_16x16x16_fp8(vt2, p_reg, o_acc[db]);
            }
        }
        __syncthreads();
    }

    if (vq) {
        float inv_l = l_q > 0.0f ? (1.0f / l_q) : 0.0f;
        float* oh = out + (size_t)q_idx * stride_q + (size_t)h * 256u;
#pragma unroll
        for (int db = 0; db < 8; ++db) {
#pragma unroll
            for (int i = 0; i < 8; ++i) oh[d_off + db * 16 + half * 8 + i] = o_acc[db][i] * inv_l;
        }
    }
#endif
}
#endif

__launch_bounds__(128, 4)
__global__ void rad_rocm_gqa_decode_fp16_wmma128_dh256_k(
    const float* __restrict__ Q,
    const __half* __restrict__ K_cache,
    const __half* __restrict__ V_cache,
    const int* __restrict__ d_pos,
    int seq_len_arg,
    float* __restrict__ sk_m,
    float* __restrict__ sk_l,
    float* __restrict__ sk_o,
    int n_head, int n_head_kv, int max_ctx, int swa_window, float softcap, int n_splits, int ring_mask
) {
    int kh = blockIdx.x;
    int sp = blockIdx.y;
    int gqa = n_head / n_head_kv;
    int tid = threadIdx.x;
    int wid = tid >> 5;
    int lane = tid & 31;
    int col = lane & 15;
    int half = lane >> 4;
    bool vq = (kh < n_head_kv && col < gqa);
    int h = vq ? (kh * gqa + col) : 0;

    int seq_len = d_pos ? (d_pos[0] + 1) : seq_len_arg;
    if (seq_len < 1) seq_len = 1;
    if (ring_mask == 0 && seq_len > max_ctx) seq_len = max_ctx;
    int k_start = (swa_window > 0 && seq_len > swa_window) ? (seq_len - swa_window) : 0;
    int span = seq_len - k_start;
    int eff_splits = gqa256_eff_splits(span, n_splits);
    if (sp >= eff_splits) return;
    int chunk = (span + eff_splits - 1) / eff_splits;
    int s_beg = k_start + sp * chunk;
    int s_end = min(seq_len, s_beg + chunk);
    if (s_beg >= s_end) {
        if (vq && wid == 0 && half == 0) {
            size_t sidx = (size_t)h * (size_t)n_splits + (size_t)sp;
            sk_m[sidx] = -1e30f;
            sk_l[sidx] = 0.0f;
        }
        return;
    }

    int d_off = wid * 64;
    int stride_kv = n_head_kv * 256;
    float q_scale = 0.0625f * (softcap > 0.0f ? 1.0f : GQA256_LOG2E);
#if RAD_ROCM_IS_GFX11
    wmma_h16_v q_reg[4];
    if (vq) {
        const float4* qh4 = reinterpret_cast<const float4*>(Q + (size_t)h * 256u);
#pragma unroll
        for (int db = 0; db < 4; ++db) {
            int d4 = (d_off + db * 16) >> 2;
            float4 qv0 = qh4[d4], qv1 = qh4[d4 + 1], qv2 = qh4[d4 + 2], qv3 = qh4[d4 + 3];
            q_reg[db][0] = (_Float16)(qv0.x * q_scale); q_reg[db][1] = (_Float16)(qv0.y * q_scale);
            q_reg[db][2] = (_Float16)(qv0.z * q_scale); q_reg[db][3] = (_Float16)(qv0.w * q_scale);
            q_reg[db][4] = (_Float16)(qv1.x * q_scale); q_reg[db][5] = (_Float16)(qv1.y * q_scale);
            q_reg[db][6] = (_Float16)(qv1.z * q_scale); q_reg[db][7] = (_Float16)(qv1.w * q_scale);
            q_reg[db][8] = (_Float16)(qv2.x * q_scale); q_reg[db][9] = (_Float16)(qv2.y * q_scale);
            q_reg[db][10] = (_Float16)(qv2.z * q_scale); q_reg[db][11] = (_Float16)(qv2.w * q_scale);
            q_reg[db][12] = (_Float16)(qv3.x * q_scale); q_reg[db][13] = (_Float16)(qv3.y * q_scale);
            q_reg[db][14] = (_Float16)(qv3.z * q_scale); q_reg[db][15] = (_Float16)(qv3.w * q_scale);
        }
    } else {
#pragma unroll
        for (int db = 0; db < 4; ++db) {
#pragma unroll
            for (int j = 0; j < 16; ++j) q_reg[db][j] = (_Float16)0.0f;
        }
    }
#else
    wmma_h8_v q_reg[4];
    if (vq) {
        const float4* qh4 = reinterpret_cast<const float4*>(Q + (size_t)h * 256u);
#pragma unroll
        for (int db = 0; db < 4; ++db) {
            int d4 = (d_off + db * 16 + half * 8) >> 2;
            float4 qv0 = qh4[d4], qv1 = qh4[d4 + 1];
            q_reg[db][0] = (_Float16)(qv0.x * q_scale); q_reg[db][1] = (_Float16)(qv0.y * q_scale);
            q_reg[db][2] = (_Float16)(qv0.z * q_scale); q_reg[db][3] = (_Float16)(qv0.w * q_scale);
            q_reg[db][4] = (_Float16)(qv1.x * q_scale); q_reg[db][5] = (_Float16)(qv1.y * q_scale);
            q_reg[db][6] = (_Float16)(qv1.z * q_scale); q_reg[db][7] = (_Float16)(qv1.w * q_scale);
        }
    } else {
#pragma unroll
        for (int db = 0; db < 4; ++db) {
#pragma unroll
            for (int j = 0; j < 8; ++j) q_reg[db][j] = (_Float16)0.0f;
        }
    }
#endif

    float m_q = -1e30f;
    float l_q = 0.0f;
    wmma_f8_v o_acc[4];
#pragma unroll
    for (int db = 0; db < 4; ++db) o_acc[db] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};

    __shared__ __align__(16) union {
        _Float16 km[16][264];
        _Float16 vt[256][24];
    } sm_kv;
    __shared__ float sm_s[4][16][18];
    __shared__ uint32_t sm_vneed;

    const _Float16* kc_f = reinterpret_cast<const _Float16*>(K_cache);
    const _Float16* vc_f = reinterpret_cast<const _Float16*>(V_cache);
    int d8 = lane * 8;

    uint4 pk0 = make_uint4(0u, 0u, 0u, 0u);
    uint4 pk1 = make_uint4(0u, 0u, 0u, 0u);
    uint4 pk2 = make_uint4(0u, 0u, 0u, 0u);
    uint4 pk3 = make_uint4(0u, 0u, 0u, 0u);
    {
        int n0 = min(16, s_end - s_beg);
        int t0 = wid, t1 = wid + 4, t2 = wid + 8, t3 = wid + 12;
        if (t0 < n0) { int s0 = ring_mask ? ((s_beg + t0) & ring_mask) : (s_beg + t0); pk0 = *reinterpret_cast<const uint4*>(kc_f + (size_t)s0 * stride_kv + (size_t)kh * 256u + d8); }
        if (t1 < n0) { int s1 = ring_mask ? ((s_beg + t1) & ring_mask) : (s_beg + t1); pk1 = *reinterpret_cast<const uint4*>(kc_f + (size_t)s1 * stride_kv + (size_t)kh * 256u + d8); }
        if (t2 < n0) { int s2 = ring_mask ? ((s_beg + t2) & ring_mask) : (s_beg + t2); pk2 = *reinterpret_cast<const uint4*>(kc_f + (size_t)s2 * stride_kv + (size_t)kh * 256u + d8); }
        if (t3 < n0) { int s3 = ring_mask ? ((s_beg + t3) & ring_mask) : (s_beg + t3); pk3 = *reinterpret_cast<const uint4*>(kc_f + (size_t)s3 * stride_kv + (size_t)kh * 256u + d8); }
    }

    for (int k_base = s_beg; k_base < s_end; k_base += 16) {
        int n_kv = min(16, s_end - k_base);
        *reinterpret_cast<uint4*>(&sm_kv.km[wid][d8]) = pk0;
        *reinterpret_cast<uint4*>(&sm_kv.km[wid + 4][d8]) = pk1;
        *reinterpret_cast<uint4*>(&sm_kv.km[wid + 8][d8]) = pk2;
        *reinterpret_cast<uint4*>(&sm_kv.km[wid + 12][d8]) = pk3;
        __syncthreads();

        int nxt_base = k_base + 16;
        if (nxt_base < s_end) {
            int n_nxt = min(16, s_end - nxt_base);
            int t0 = wid, t1 = wid + 4, t2 = wid + 8, t3 = wid + 12;
            pk0 = (t0 < n_nxt) ? *reinterpret_cast<const uint4*>(kc_f + (size_t)(ring_mask ? ((nxt_base + t0) & ring_mask) : (nxt_base + t0)) * stride_kv + (size_t)kh * 256u + d8) : make_uint4(0u, 0u, 0u, 0u);
            pk1 = (t1 < n_nxt) ? *reinterpret_cast<const uint4*>(kc_f + (size_t)(ring_mask ? ((nxt_base + t1) & ring_mask) : (nxt_base + t1)) * stride_kv + (size_t)kh * 256u + d8) : make_uint4(0u, 0u, 0u, 0u);
            pk2 = (t2 < n_nxt) ? *reinterpret_cast<const uint4*>(kc_f + (size_t)(ring_mask ? ((nxt_base + t2) & ring_mask) : (nxt_base + t2)) * stride_kv + (size_t)kh * 256u + d8) : make_uint4(0u, 0u, 0u, 0u);
            pk3 = (t3 < n_nxt) ? *reinterpret_cast<const uint4*>(kc_f + (size_t)(ring_mask ? ((nxt_base + t3) & ring_mask) : (nxt_base + t3)) * stride_kv + (size_t)kh * 256u + d8) : make_uint4(0u, 0u, 0u, 0u);
        }

        wmma_f8_v s_v = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
#pragma unroll
        for (int db = 0; db < 4; ++db) {
#if RAD_ROCM_IS_GFX11
            wmma_h16_v k16 = rad_gfx11_load_h16(&sm_kv.km[rad_gfx11_src_a(col)][d_off + db * 16]);
            s_v = rad_wmma_f32_16x16x16_f16_gfx11(k16, q_reg[db], s_v);
#else
            int dbase = d_off + db * 16 + half * 8;
            uint4 kv4 = *reinterpret_cast<const uint4*>(&sm_kv.km[col][dbase]);
            s_v = rad_wmma_f32_16x16x16_f16(*reinterpret_cast<const wmma_h8_v*>(&kv4), q_reg[db], s_v);
#endif
        }
#pragma unroll
        for (int i = 0; i < 8; ++i) sm_s[wid][col][half * 8 + i] = s_v[i];
        __syncthreads();

        float sc_arr[8];
        float local_max = -1e30f;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            int tk = half * 8 + i;
            bool ok = vq && (tk < n_kv);
            float sc = ok ? ((sm_s[0][col][tk] + sm_s[1][col][tk]) + (sm_s[2][col][tk] + sm_s[3][col][tk])) : -1e30f;
            if (ok && softcap > 0.0f) sc = softcap * tanhf(sc / softcap) * GQA256_LOG2E;
            sc_arr[i] = sc;
            local_max = fmaxf(local_max, sc);
        }
        float tile_max = fmaxf(local_max, __shfl_xor(local_max, 16, 32));
        float m_new = fmaxf(m_q, tile_max);
        uint32_t tmask = 0u;
        if (vq && tile_max > -1e29f && tile_max >= m_new - 20.0f) {
            float thr = m_new - 20.0f;
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                if (sc_arr[i] >= thr) tmask |= (1u << (half * 8 + i));
            }
        }
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) tmask |= __shfl_xor(tmask, off, 32);
        if (wid == 0 && lane == 0) sm_vneed = tmask;
        __syncthreads();

        uint32_t vneed = sm_vneed;
        if (vneed != 0u) {
#pragma unroll
            for (int sub = 0; sub < 4; ++sub) {
                int tk = wid + sub * 4;
                if (tk < n_kv && ((vneed >> tk) & 1u)) {
                    int sv = ring_mask ? ((k_base + tk) & ring_mask) : (k_base + tk);
                    uint4 vv = *reinterpret_cast<const uint4*>(vc_f + (size_t)sv * stride_kv + (size_t)kh * 256u + d8);
                    const _Float16* vp = reinterpret_cast<const _Float16*>(&vv);
#pragma unroll
                    for (int j = 0; j < 8; ++j) sm_kv.vt[d8 + j][tk] = vp[j];
                } else {
#pragma unroll
                    for (int j = 0; j < 8; ++j) sm_kv.vt[d8 + j][tk] = (_Float16)0.0f;
                }
            }
            __syncthreads();

            bool need_rescale = (m_q > -1e29f && m_new > m_q);
            float alpha = (m_q > -1e29f) ? (need_rescale ? exp2f(m_q - m_new) : 1.0f) : 0.0f;
            wmma_h8_v p_reg;
            float local_sum = 0.0f;
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                int tk = half * 8 + i;
                float p = (((vneed >> tk) & 1u) && sc_arr[i] > -1e20f) ? exp2f(sc_arr[i] - m_new) : 0.0f;
                p_reg[i] = (_Float16)p;
                local_sum += p;
            }
            l_q = l_q * alpha + local_sum + __shfl_xor(local_sum, 16, 32);
            m_q = m_new;
            if (alpha != 1.0f) {
#pragma unroll
                for (int db = 0; db < 4; ++db) o_acc[db] *= alpha;
            }
#if RAD_ROCM_IS_GFX11
            wmma_h16_v p16 = rad_gfx11_pack_h16_from_half8(p_reg, half);
#pragma unroll
            for (int db = 0; db < 4; ++db) {
                int d_row = d_off + db * 16 + rad_gfx11_src_a(col);
                wmma_h16_v vt16 = rad_gfx11_load_h16(&sm_kv.vt[d_row][0]);
                o_acc[db] = rad_wmma_f32_16x16x16_f16_gfx11(vt16, p16, o_acc[db]);
            }
#else
#pragma unroll
            for (int db = 0; db < 4; ++db) {
                int d_row = d_off + db * 16 + col;
                uint4 vt4 = *reinterpret_cast<const uint4*>(&sm_kv.vt[d_row][half * 8]);
                o_acc[db] = rad_wmma_f32_16x16x16_f16(*reinterpret_cast<const wmma_h8_v*>(&vt4), p_reg, o_acc[db]);
            }
#endif
            __syncthreads();
        }
    }

    if (vq) {
        size_t sidx = (size_t)h * (size_t)n_splits + (size_t)sp;
        if (wid == 0 && half == 0) {
            sk_m[sidx] = m_q;
            sk_l[sidx] = l_q;
        }
        if (l_q > 0.0f) {
            float* op = sk_o + sidx * 256u + (size_t)d_off;
#pragma unroll
            for (int db = 0; db < 4; ++db) {
#pragma unroll
                for (int i = 0; i < 8; ++i) op[db * 16 + half * 8 + i] = o_acc[db][i];
            }
        }
    }
}

__global__ void rad_rocm_gqa_decode_fp16_reduce_dh256_k(
    const float* __restrict__ sk_m,
    const float* __restrict__ sk_l,
    const float* __restrict__ sk_o,
    float* __restrict__ O,
    const int* __restrict__ d_pos,
    int seq_len_arg, int max_ctx, int swa_window, int n_head, int n_splits, int ring_mask
) {
    int h = blockIdx.x;
    int tid = threadIdx.x;
    if (h >= n_head || tid >= 256) return;
    int seq_len = d_pos ? (d_pos[0] + 1) : seq_len_arg;
    if (seq_len < 1) seq_len = 1;
    if (ring_mask == 0 && seq_len > max_ctx) seq_len = max_ctx;
    int k_start = (swa_window > 0 && seq_len > swa_window) ? (seq_len - swa_window) : 0;
    int eff_splits = gqa256_eff_splits(seq_len - k_start, n_splits);

    __shared__ float sm_m[256];
    __shared__ float sm_w[256];
    __shared__ float sm_inv;
    size_t base = (size_t)h * (size_t)n_splits;
    float mv = (tid < eff_splits) ? sk_m[base + tid] : -1e30f;
    sm_m[tid] = mv;
    __syncthreads();
    for (int st = 128; st > 0; st >>= 1) {
        if (tid < st) sm_m[tid] = fmaxf(sm_m[tid], sm_m[tid + st]);
        __syncthreads();
    }
    float mg = sm_m[0];
    float ls = (tid < eff_splits) ? sk_l[base + tid] : 0.0f;
    float w = (ls > 0.0f) ? exp2f(mv - mg) : 0.0f;
    sm_w[tid] = w;
    sm_m[tid] = ls * w;
    __syncthreads();
    for (int st = 128; st > 0; st >>= 1) {
        if (tid < st) sm_m[tid] += sm_m[tid + st];
        __syncthreads();
    }
    if (tid == 0) sm_inv = (sm_m[0] > 0.0f) ? (1.0f / sm_m[0]) : 0.0f;
    __syncthreads();
    float acc = 0.0f;
    for (int sp = 0; sp < eff_splits; ++sp) {
        float ws = sm_w[sp];
        if (ws > 0.0f) acc = fmaf(ws, sk_o[(base + sp) * 256u + tid], acc);
    }
    O[(size_t)h * 256u + tid] = acc * sm_inv;
}

__launch_bounds__(256, 2)
__global__ void rad_rocm_gqa_tree_splitk_dh256_fast_k(
    const float* __restrict__ q,
    const __half* __restrict__ kc,
    const __half* __restrict__ vc,
    const uint64_t* __restrict__ d_tree_anc,
    float* __restrict__ sk_m,
    float* __restrict__ sk_l,
    float* __restrict__ sk_o,
    const int* __restrict__ d_pos0,
    int pos0_imm, int b_cnt, int n_head, int n_head_kv,
    int swa_window, float softcap, int n_splits, int ring_mask
) {
    int kh = blockIdx.x;
    int qblk = blockIdx.y * 64;
    int sp = blockIdx.z;
    int tid = threadIdx.x;
    int wid = tid >> 5;
    int qw = wid & 3;
    int dw = wid >> 2;
    int d_off = dw * 128;
    int lane = tid & 31;
    int col = lane & 15;
    int half = lane >> 4;
    int gqa = n_head / n_head_kv;
    int total_q = gqa * b_cnt;
    int qi = qblk + qw * 16 + col;
    bool vq = (kh < n_head_kv && qi < total_q);
    bool warp_active = (kh < n_head_kv && (qblk + qw * 16) < total_q);
    int t = vq ? (qi / gqa) : 0;
    int h = vq ? (kh * gqa + (qi % gqa)) : 0;
    int pos0 = (d_pos0 != nullptr) ? d_pos0[0] : pos0_imm;
    int end_all = pos0 + b_cnt;
    int start_all = (swa_window > 0 && end_all > swa_window) ? (end_all - swa_window) : 0;
    int span = end_all - start_all;
    int eff_splits = gqa256_eff_splits(span, n_splits);
    if (sp >= eff_splits) return;
    int chunk = (span + eff_splits - 1) / eff_splits;
    int s_beg = start_all + sp * chunk;
    int s_end = min(end_all, s_beg + chunk);
    if (s_beg >= s_end) {
        if (vq && dw == 0 && half == 0) {
            size_t sidx = ((size_t)t * n_head + h) * (size_t)n_splits + (size_t)sp;
            sk_m[sidx] = -1e30f;
            sk_l[sidx] = 0.0f;
        }
        return;
    }

    int stride_kv = n_head_kv * 256;
    float q_scale = 0.0625f * (softcap > 0.0f ? 1.0f : GQA256_LOG2E);
    uint64_t anc = (vq && d_tree_anc != nullptr) ? d_tree_anc[t] : ~0ULL;

#if RAD_ROCM_IS_GFX11
    wmma_h16_v q_reg[8];
    if (vq) {
        const float4* qh4 = reinterpret_cast<const float4*>(q + ((size_t)t * n_head + h) * 256u);
#pragma unroll
        for (int db = 0; db < 8; ++db) {
            int d4 = (d_off + db * 16) >> 2;
            float4 qv0 = qh4[d4], qv1 = qh4[d4 + 1], qv2 = qh4[d4 + 2], qv3 = qh4[d4 + 3];
            q_reg[db][0] = (_Float16)(qv0.x * q_scale); q_reg[db][1] = (_Float16)(qv0.y * q_scale);
            q_reg[db][2] = (_Float16)(qv0.z * q_scale); q_reg[db][3] = (_Float16)(qv0.w * q_scale);
            q_reg[db][4] = (_Float16)(qv1.x * q_scale); q_reg[db][5] = (_Float16)(qv1.y * q_scale);
            q_reg[db][6] = (_Float16)(qv1.z * q_scale); q_reg[db][7] = (_Float16)(qv1.w * q_scale);
            q_reg[db][8] = (_Float16)(qv2.x * q_scale); q_reg[db][9] = (_Float16)(qv2.y * q_scale);
            q_reg[db][10] = (_Float16)(qv2.z * q_scale); q_reg[db][11] = (_Float16)(qv2.w * q_scale);
            q_reg[db][12] = (_Float16)(qv3.x * q_scale); q_reg[db][13] = (_Float16)(qv3.y * q_scale);
            q_reg[db][14] = (_Float16)(qv3.z * q_scale); q_reg[db][15] = (_Float16)(qv3.w * q_scale);
        }
    } else {
#pragma unroll
        for (int db = 0; db < 8; ++db) {
#pragma unroll
            for (int j = 0; j < 16; ++j) q_reg[db][j] = (_Float16)0.0f;
        }
    }
#else
    wmma_h8_v q_reg[8];
    if (vq) {
        const float4* qh4 = reinterpret_cast<const float4*>(q + ((size_t)t * n_head + h) * 256u);
#pragma unroll
        for (int db = 0; db < 8; ++db) {
            int d4 = (d_off + db * 16 + half * 8) >> 2;
            float4 qv0 = qh4[d4], qv1 = qh4[d4 + 1];
            q_reg[db][0] = (_Float16)(qv0.x * q_scale); q_reg[db][1] = (_Float16)(qv0.y * q_scale);
            q_reg[db][2] = (_Float16)(qv0.z * q_scale); q_reg[db][3] = (_Float16)(qv0.w * q_scale);
            q_reg[db][4] = (_Float16)(qv1.x * q_scale); q_reg[db][5] = (_Float16)(qv1.y * q_scale);
            q_reg[db][6] = (_Float16)(qv1.z * q_scale); q_reg[db][7] = (_Float16)(qv1.w * q_scale);
        }
    } else {
#pragma unroll
        for (int db = 0; db < 8; ++db) {
#pragma unroll
            for (int j = 0; j < 8; ++j) q_reg[db][j] = (_Float16)0.0f;
        }
    }
#endif

    float m_q = -1e30f;
    float l_q = 0.0f;
    wmma_f8_v o_acc[8];
#pragma unroll
    for (int db = 0; db < 8; ++db) o_acc[db] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};

    __shared__ __align__(16) _Float16 sm_k[16][264];
    __shared__ __align__(16) _Float16 sm_vt[256][24];
    __shared__ float sm_s[4][2][16][18];
    __shared__ uint32_t sm_vneed;
    const _Float16* kc_f = reinterpret_cast<const _Float16*>(kc);
    const _Float16* vc_f = reinterpret_cast<const _Float16*>(vc);

    int load_tk0 = tid >> 5;
    int load_d8 = (tid & 31) * 8;
    int load_tk1 = load_tk0 + 8;

    uint4 pk0 = make_uint4(0u, 0u, 0u, 0u);
    uint4 pk1 = make_uint4(0u, 0u, 0u, 0u);
    {
        int n0 = min(16, s_end - s_beg);
        if (load_tk0 < n0) pk0 = *reinterpret_cast<const uint4*>(kc_f + (size_t)(ring_mask ? ((s_beg + load_tk0) & ring_mask) : (s_beg + load_tk0)) * stride_kv + (size_t)kh * 256u + load_d8);
        if (load_tk1 < n0) pk1 = *reinterpret_cast<const uint4*>(kc_f + (size_t)(ring_mask ? ((s_beg + load_tk1) & ring_mask) : (s_beg + load_tk1)) * stride_kv + (size_t)kh * 256u + load_d8);
    }

    for (int k_base = s_beg; k_base < s_end; k_base += 16) {
        int n_kv = min(16, s_end - k_base);
        *reinterpret_cast<uint4*>(&sm_k[load_tk0][load_d8]) = pk0;
        *reinterpret_cast<uint4*>(&sm_k[load_tk1][load_d8]) = pk1;
        __syncthreads();

        int nxt_base = k_base + 16;
        if (nxt_base < s_end) {
            int n_nxt = min(16, s_end - nxt_base);
            pk0 = (load_tk0 < n_nxt) ? *reinterpret_cast<const uint4*>(kc_f + (size_t)(ring_mask ? ((nxt_base + load_tk0) & ring_mask) : (nxt_base + load_tk0)) * stride_kv + (size_t)kh * 256u + load_d8) : make_uint4(0u, 0u, 0u, 0u);
            pk1 = (load_tk1 < n_nxt) ? *reinterpret_cast<const uint4*>(kc_f + (size_t)(ring_mask ? ((nxt_base + load_tk1) & ring_mask) : (nxt_base + load_tk1)) * stride_kv + (size_t)kh * 256u + load_d8) : make_uint4(0u, 0u, 0u, 0u);
        }

        wmma_f8_v s_v = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
        if (warp_active) {
#pragma unroll
            for (int db = 0; db < 8; ++db) {
#if RAD_ROCM_IS_GFX11
                wmma_h16_v k16 = rad_gfx11_load_h16(&sm_k[rad_gfx11_src_a(col)][d_off + db * 16]);
                s_v = rad_wmma_f32_16x16x16_f16_gfx11(k16, q_reg[db], s_v);
#else
                int dbase = d_off + db * 16 + half * 8;
                uint4 kv4 = *reinterpret_cast<const uint4*>(&sm_k[col][dbase]);
                s_v = rad_wmma_f32_16x16x16_f16(*reinterpret_cast<const wmma_h8_v*>(&kv4), q_reg[db], s_v);
#endif
            }
#pragma unroll
            for (int i = 0; i < 8; ++i) sm_s[qw][dw][col][half * 8 + i] = s_v[i];
        }
        if (tid == 0) sm_vneed = 0u;
        __syncthreads();

        float local_max = -1e30f;
        float sc_arr[8];
        if (warp_active) {
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                int tk = half * 8 + i;
                int ks = k_base + tk;
                bool ok = vq && (tk < n_kv);
                if (ok && ks >= pos0) {
                    int j = ks - pos0;
                    if (((anc >> (uint32_t)j) & 1ULL) == 0ULL) ok = false;
                }
                if (ok) {
                    float sc = s_v[i] + sm_s[qw][dw ^ 1][col][tk];
                    if (softcap > 0.0f) sc = softcap * tanhf(sc / softcap) * GQA256_LOG2E;
                    sc_arr[i] = sc;
                    local_max = fmaxf(local_max, sc);
                } else {
                    sc_arr[i] = -1e30f;
                }
            }
        } else {
#pragma unroll
            for (int i = 0; i < 8; ++i) sc_arr[i] = -1e30f;
        }
        float tile_max = fmaxf(local_max, __shfl_xor(local_max, 16, 32));
        float m_new = fmaxf(m_q, tile_max);
        uint32_t tmask = 0u;
        bool lane_need = (vq && tile_max > -1e20f && (m_q < -1e29f || tile_max >= m_new - 20.0f));
        if (lane_need) {
            float thr = m_new - 20.0f;
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                if (sc_arr[i] >= thr) tmask |= (1u << (half * 8 + i));
            }
        }
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) tmask |= __shfl_xor(tmask, off, 32);
        if (dw == 0 && lane == 0 && tmask) atomicOr(&sm_vneed, tmask);
        __syncthreads();

        uint32_t vneed = sm_vneed;
        if (vneed == 0u) continue;

        if (load_tk0 < n_kv && ((vneed >> load_tk0) & 1u)) {
            uint4 vv0 = *reinterpret_cast<const uint4*>(vc_f + (size_t)(ring_mask ? ((k_base + load_tk0) & ring_mask) : (k_base + load_tk0)) * stride_kv + (size_t)kh * 256u + load_d8);
            const _Float16* vp0 = reinterpret_cast<const _Float16*>(&vv0);
#pragma unroll
            for (int j = 0; j < 8; ++j) sm_vt[load_d8 + j][load_tk0] = vp0[j];
        } else {
#pragma unroll
            for (int j = 0; j < 8; ++j) sm_vt[load_d8 + j][load_tk0] = (_Float16)0.0f;
        }
        if (load_tk1 < n_kv && ((vneed >> load_tk1) & 1u)) {
            uint4 vv1 = *reinterpret_cast<const uint4*>(vc_f + (size_t)(ring_mask ? ((k_base + load_tk1) & ring_mask) : (k_base + load_tk1)) * stride_kv + (size_t)kh * 256u + load_d8);
            const _Float16* vp1 = reinterpret_cast<const _Float16*>(&vv1);
#pragma unroll
            for (int j = 0; j < 8; ++j) sm_vt[load_d8 + j][load_tk1] = vp1[j];
        } else {
#pragma unroll
            for (int j = 0; j < 8; ++j) sm_vt[load_d8 + j][load_tk1] = (_Float16)0.0f;
        }
        __syncthreads();

        if (tmask != 0u) {
            bool need_rescale = (lane_need && m_q > -1e29f && m_new > m_q);
            float alpha = (!lane_need) ? 1.0f : ((m_q > -1e29f) ? (need_rescale ? exp2f(m_q - m_new) : 1.0f) : 0.0f);
            wmma_h8_v p_reg;
            float local_sum = 0.0f;
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                int tk = half * 8 + i;
                float p = (lane_need && ((vneed >> tk) & 1u) && sc_arr[i] > -1e20f) ? exp2f(sc_arr[i] - m_new) : 0.0f;
                p_reg[i] = (_Float16)p;
                local_sum += p;
            }
            if (lane_need) {
                l_q = l_q * alpha + local_sum + __shfl_xor(local_sum, 16, 32);
                m_q = m_new;
                if (alpha != 1.0f) {
#pragma unroll
                    for (int db = 0; db < 8; ++db) o_acc[db] *= alpha;
                }
            }
#if RAD_ROCM_IS_GFX11
            wmma_h16_v p16 = rad_gfx11_pack_h16_from_half8(p_reg, half);
#pragma unroll
            for (int db = 0; db < 8; ++db) {
                int d_row = d_off + db * 16 + rad_gfx11_src_a(col);
                wmma_h16_v vt16 = rad_gfx11_load_h16(&sm_vt[d_row][0]);
                o_acc[db] = rad_wmma_f32_16x16x16_f16_gfx11(vt16, p16, o_acc[db]);
            }
#else
#pragma unroll
            for (int db = 0; db < 8; ++db) {
                int d_row = d_off + db * 16 + col;
                uint4 vt4 = *reinterpret_cast<const uint4*>(&sm_vt[d_row][half * 8]);
                o_acc[db] = rad_wmma_f32_16x16x16_f16(*reinterpret_cast<const wmma_h8_v*>(&vt4), p_reg, o_acc[db]);
            }
#endif
        }
        __syncthreads();
    }

    if (vq) {
        size_t sidx = ((size_t)t * n_head + h) * (size_t)n_splits + (size_t)sp;
        if (dw == 0 && half == 0) {
            sk_m[sidx] = m_q;
            sk_l[sidx] = l_q;
        }
        if (l_q > 0.0f) {
            float* op = sk_o + sidx * 256u + (size_t)d_off;
#pragma unroll
            for (int db = 0; db < 8; ++db) {
#pragma unroll
                for (int i = 0; i < 8; ++i) op[db * 16 + half * 8 + i] = o_acc[db][i];
            }
        }
    }
}

__global__ void rad_rocm_gqa_tree_splitk_reduce_dh256_k(
    const float* __restrict__ sk_m,
    const float* __restrict__ sk_l,
    const float* __restrict__ sk_o,
    float* __restrict__ out,
    const int* __restrict__ d_pos0,
    int pos0_imm, int b_cnt, int swa_window, int n_head, int n_splits
) {
    int h = blockIdx.x;
    int t = blockIdx.y;
    int tid = threadIdx.x;
    if (h >= n_head || tid >= 256) return;
    int pos0 = (d_pos0 != nullptr) ? d_pos0[0] : pos0_imm;
    int end_all = pos0 + b_cnt;
    int start_all = (swa_window > 0 && end_all > swa_window) ? (end_all - swa_window) : 0;
    int ns = (n_splits < 0) ? -n_splits : n_splits;
    int eff_splits = gqa256_eff_splits(end_all - start_all, ns);

    __shared__ float sm_m[256];
    __shared__ float sm_w[256];
    __shared__ float sm_inv;
    size_t base = ((size_t)t * n_head + h) * (size_t)ns;
    float mv = (tid < eff_splits) ? sk_m[base + tid] : -1e30f;
    sm_m[tid] = mv;
    __syncthreads();
    for (int st = 128; st > 0; st >>= 1) {
        if (tid < st) sm_m[tid] = fmaxf(sm_m[tid], sm_m[tid + st]);
        __syncthreads();
    }
    float mg = sm_m[0];
    float ls = (tid < eff_splits) ? sk_l[base + tid] : 0.0f;
    float w = (ls > 0.0f) ? exp2f(mv - mg) : 0.0f;
    sm_w[tid] = w;
    sm_m[tid] = ls * w;
    __syncthreads();
    for (int st = 128; st > 0; st >>= 1) {
        if (tid < st) sm_m[tid] += sm_m[tid + st];
        __syncthreads();
    }
    if (tid == 0) sm_inv = (sm_m[0] > 0.0f) ? (1.0f / sm_m[0]) : 0.0f;
    __syncthreads();
    float acc = 0.0f;
    for (int sp = 0; sp < eff_splits; ++sp) {
        float ws = sm_w[sp];
        if (ws > 0.0f) acc = fmaf(ws, sk_o[(base + sp) * 256u + tid], acc);
    }
    float res = acc * sm_inv;
    if (n_splits < 0) {
        size_t blk_idx = ((size_t)t * (size_t)n_head + (size_t)h) * 8u + (size_t)(tid >> 5);
        gqa_store_q8_1_warp32(reinterpret_cast<void*>(out), blk_idx, res, tid & 31);
    } else {
        out[((size_t)t * n_head + h) * 256u + tid] = res;
    }
}

extern "C" int rad_rocm_gqa_prefill_dh256_fast_ring(
    hipStream_t s, const float* q, const __half* kc, const __half* vc,
    const int* d_mask, float* out, int pos0, int b_cnt, int n_head, int n_head_kv,
    int swa_window, float softcap, int use_mask, int ring_mask
) {
    if (n_head_kv <= 0 || (n_head % n_head_kv) != 0) return 1;
    int gqa = n_head / n_head_kv;
    if (gqa < 1 || gqa > 32) return 1;
    rad_rocm_invalidate_xi8(out);
#if defined(RAD_GFX12)
    if (b_cnt >= 16) {
        int qtok_fp8 = 128 / gqa;
        dim3 gr_fp8(n_head_kv, (b_cnt + qtok_fp8 - 1) / qtok_fp8);
        rad_rocm_gqa_prefill_dh256_gqa_fp8_wmma_k<<<gr_fp8, dim3(512), 0, s>>>(
            q, kc, vc, d_mask, out, pos0, b_cnt, n_head, n_head_kv, swa_window, softcap, use_mask, ring_mask);
        return 0;
    }
#endif
    int qtok_per_blk = 64 / gqa;
    dim3 gr(n_head_kv, (b_cnt + qtok_per_blk - 1) / qtok_per_blk);
    rad_rocm_gqa_prefill_dh256_gqa_wmma_k<<<gr, dim3(256), 0, s>>>(
        q, kc, vc, d_mask, out, pos0, b_cnt, n_head, n_head_kv, swa_window, softcap, use_mask, ring_mask);
    return 0;
}

extern "C" int rad_rocm_gqa_prefill_dh256_fast(
    hipStream_t s, const float* q, const __half* kc, const __half* vc,
    const int* d_mask, float* out, int pos0, int b_cnt, int n_head, int n_head_kv,
    int swa_window, float softcap, int use_mask
) {
    return rad_rocm_gqa_prefill_dh256_fast_ring(
        s, q, kc, vc, d_mask, out, pos0, b_cnt, n_head, n_head_kv,
        swa_window, softcap, use_mask, rad_rocm_kv_ring_mask(kc));
}

extern "C" int rad_rocm_gqa_decode_fp16_fast_dh256(
    hipStream_t s, const float* q, const __half* kc, const __half* vc,
    const int* d_pos, int seq_len_arg,
    float* sk_m, float* sk_l, float* sk_o, float* out,
    int n_head, int n_head_kv, int max_ctx, int swa_window, float softcap, int n_splits
) {
    int gqa = (n_head_kv > 0) ? (n_head / n_head_kv) : 99;
    if (gqa < 1 || gqa > 16 || n_splits < 1 || n_splits > 256) return 1;
    rad_rocm_invalidate_xi8(out);
    int ring_mask = rad_rocm_kv_ring_mask(kc);
    rad_rocm_gqa_decode_fp16_wmma128_dh256_k<<<dim3(n_head_kv, n_splits), dim3(128), 0, s>>>(
        q, kc, vc, d_pos, seq_len_arg, sk_m, sk_l, sk_o,
        n_head, n_head_kv, max_ctx, swa_window, softcap, n_splits, ring_mask);
    rad_rocm_gqa_decode_fp16_reduce_dh256_k<<<dim3(n_head), dim3(256), 0, s>>>(
        sk_m, sk_l, sk_o, out, d_pos, seq_len_arg, max_ctx, swa_window, n_head, n_splits, ring_mask);
    return 0;
}

extern "C" int rad_rocm_gqa_tree_splitk_dh256_fast(
    hipStream_t s, const float* q, const __half* kc, const __half* vc,
    const uint64_t* d_tree_anc, float* sk_m, float* sk_l, float* sk_o, float* out,
    const int* d_pos0, int pos0_imm, int b_cnt, int n_head, int n_head_kv,
    int swa_window, float softcap, int n_splits
) {
    bool want_q8 = (n_splits < 0);
    int ns = want_q8 ? -n_splits : n_splits;
    int gqa = n_head / n_head_kv;
    if (gqa < 1 || ns < 1 || ns > 256) return 1;
    rad_rocm_invalidate_xi8(out);
    int ring_mask = rad_rocm_kv_ring_mask(kc);
    int n_qblk = (gqa * b_cnt + 63) / 64;
    rad_rocm_gqa_tree_splitk_dh256_fast_k<<<dim3(n_head_kv, n_qblk, ns), dim3(256), 0, s>>>(
        q, kc, vc, d_tree_anc, sk_m, sk_l, sk_o,
        d_pos0, pos0_imm, b_cnt, n_head, n_head_kv, swa_window, softcap, ns, ring_mask);
    rad_rocm_gqa_tree_splitk_reduce_dh256_k<<<dim3(n_head, b_cnt), dim3(256), 0, s>>>(
        sk_m, sk_l, sk_o, out, d_pos0, pos0_imm, b_cnt, swa_window, n_head, n_splits);
    return 0;
}

__launch_bounds__(128, 4)
__global__ void rad_rocm_gqa_tree_splitk_dh128_fast_k(
    const float* __restrict__ q,
    const __half* __restrict__ kc,
    const __half* __restrict__ vc,
    const uint64_t* __restrict__ d_tree_anc,
    float* __restrict__ sk_m,
    float* __restrict__ sk_l,
    float* __restrict__ sk_o,
    const int* __restrict__ d_pos0,
    int pos0_imm, int b_cnt, int n_head, int n_head_kv,
    int swa_window, float softcap, int n_splits, int ring_mask
) {
    int kh = blockIdx.x;
    int qblk = blockIdx.y * 64;
    int sp = blockIdx.z;
    int tid = threadIdx.x;
    int qw = tid >> 5;
    int lane = tid & 31;
    int col = lane & 15;
    int half = lane >> 4;
    int gqa = n_head / n_head_kv;
    int total_q = gqa * b_cnt;
    int qi = qblk + qw * 16 + col;
    bool vq = (kh < n_head_kv && qi < total_q);
    bool warp_active = (kh < n_head_kv && (qblk + qw * 16) < total_q);
    int t = vq ? (qi / gqa) : 0;
    int h = vq ? (kh * gqa + (qi % gqa)) : 0;
    int pos0 = (d_pos0 != nullptr) ? d_pos0[0] : pos0_imm;
    int end_all = pos0 + b_cnt;
    int start_all = (swa_window > 0 && end_all > swa_window) ? (end_all - swa_window) : 0;
    int span = end_all - start_all;
    int eff_splits = gqa256_eff_splits(span, n_splits);
    if (sp >= eff_splits) return;
    int chunk = (span + eff_splits - 1) / eff_splits;
    int s_beg = start_all + sp * chunk;
    int s_end = min(end_all, s_beg + chunk);
    if (s_beg >= s_end) {
        if (vq && half == 0) {
            size_t sidx = ((size_t)t * n_head + h) * (size_t)n_splits + (size_t)sp;
            sk_m[sidx] = -1e30f;
            sk_l[sidx] = 0.0f;
        }
        return;
    }

    int stride_kv = n_head_kv * 128;
    float q_scale = 0.08838834764831845f * (softcap > 0.0f ? 1.0f : GQA256_LOG2E);
    uint64_t anc = (vq && d_tree_anc != nullptr) ? d_tree_anc[t] : ~0ULL;

#if RAD_ROCM_IS_GFX11
    wmma_h16_v q_reg[8];
    if (vq) {
        const float4* qh4 = reinterpret_cast<const float4*>(q + ((size_t)t * n_head + h) * 128u);
#pragma unroll
        for (int db = 0; db < 8; ++db) {
            int d4 = (db * 16) >> 2;
            float4 qv0 = qh4[d4], qv1 = qh4[d4 + 1], qv2 = qh4[d4 + 2], qv3 = qh4[d4 + 3];
            q_reg[db][0] = (_Float16)(qv0.x * q_scale); q_reg[db][1] = (_Float16)(qv0.y * q_scale);
            q_reg[db][2] = (_Float16)(qv0.z * q_scale); q_reg[db][3] = (_Float16)(qv0.w * q_scale);
            q_reg[db][4] = (_Float16)(qv1.x * q_scale); q_reg[db][5] = (_Float16)(qv1.y * q_scale);
            q_reg[db][6] = (_Float16)(qv1.z * q_scale); q_reg[db][7] = (_Float16)(qv1.w * q_scale);
            q_reg[db][8] = (_Float16)(qv2.x * q_scale); q_reg[db][9] = (_Float16)(qv2.y * q_scale);
            q_reg[db][10] = (_Float16)(qv2.z * q_scale); q_reg[db][11] = (_Float16)(qv2.w * q_scale);
            q_reg[db][12] = (_Float16)(qv3.x * q_scale); q_reg[db][13] = (_Float16)(qv3.y * q_scale);
            q_reg[db][14] = (_Float16)(qv3.z * q_scale); q_reg[db][15] = (_Float16)(qv3.w * q_scale);
        }
    } else {
#pragma unroll
        for (int db = 0; db < 8; ++db) {
#pragma unroll
            for (int j = 0; j < 16; ++j) q_reg[db][j] = (_Float16)0.0f;
        }
    }
#else
    wmma_h8_v q_reg[8];
    if (vq) {
        const float4* qh4 = reinterpret_cast<const float4*>(q + ((size_t)t * n_head + h) * 128u);
#pragma unroll
        for (int db = 0; db < 8; ++db) {
            int d4 = (db * 16 + half * 8) >> 2;
            float4 qv0 = qh4[d4], qv1 = qh4[d4 + 1];
            q_reg[db][0] = (_Float16)(qv0.x * q_scale); q_reg[db][1] = (_Float16)(qv0.y * q_scale);
            q_reg[db][2] = (_Float16)(qv0.z * q_scale); q_reg[db][3] = (_Float16)(qv0.w * q_scale);
            q_reg[db][4] = (_Float16)(qv1.x * q_scale); q_reg[db][5] = (_Float16)(qv1.y * q_scale);
            q_reg[db][6] = (_Float16)(qv1.z * q_scale); q_reg[db][7] = (_Float16)(qv1.w * q_scale);
        }
    } else {
#pragma unroll
        for (int db = 0; db < 8; ++db) {
#pragma unroll
            for (int j = 0; j < 8; ++j) q_reg[db][j] = (_Float16)0.0f;
        }
    }
#endif

    float m_q = -1e30f;
    float l_q = 0.0f;
    wmma_f8_v o_acc[8];
#pragma unroll
    for (int db = 0; db < 8; ++db) o_acc[db] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};

    __shared__ __align__(16) _Float16 sm_k[16][136];
    __shared__ __align__(16) _Float16 sm_vt[128][24];
    __shared__ uint32_t sm_vneed;
    const _Float16* kc_f = reinterpret_cast<const _Float16*>(kc);
    const _Float16* vc_f = reinterpret_cast<const _Float16*>(vc);

    int load_tk0 = tid >> 4;
    int load_d8 = (tid & 15) * 8;
    int load_tk1 = load_tk0 + 8;

    uint4 pk0 = make_uint4(0u, 0u, 0u, 0u);
    uint4 pk1 = make_uint4(0u, 0u, 0u, 0u);
    {
        int n0 = min(16, s_end - s_beg);
        if (load_tk0 < n0) pk0 = *reinterpret_cast<const uint4*>(kc_f + (size_t)(ring_mask ? ((s_beg + load_tk0) & ring_mask) : (s_beg + load_tk0)) * stride_kv + (size_t)kh * 128u + load_d8);
        if (load_tk1 < n0) pk1 = *reinterpret_cast<const uint4*>(kc_f + (size_t)(ring_mask ? ((s_beg + load_tk1) & ring_mask) : (s_beg + load_tk1)) * stride_kv + (size_t)kh * 128u + load_d8);
    }

    for (int k_base = s_beg; k_base < s_end; k_base += 16) {
        int n_kv = min(16, s_end - k_base);
        *reinterpret_cast<uint4*>(&sm_k[load_tk0][load_d8]) = pk0;
        *reinterpret_cast<uint4*>(&sm_k[load_tk1][load_d8]) = pk1;
        if (tid == 0) sm_vneed = 0u;
        __syncthreads();

        int nxt_base = k_base + 16;
        if (nxt_base < s_end) {
            int n_nxt = min(16, s_end - nxt_base);
            pk0 = (load_tk0 < n_nxt) ? *reinterpret_cast<const uint4*>(kc_f + (size_t)(ring_mask ? ((nxt_base + load_tk0) & ring_mask) : (nxt_base + load_tk0)) * stride_kv + (size_t)kh * 128u + load_d8) : make_uint4(0u, 0u, 0u, 0u);
            pk1 = (load_tk1 < n_nxt) ? *reinterpret_cast<const uint4*>(kc_f + (size_t)(ring_mask ? ((nxt_base + load_tk1) & ring_mask) : (nxt_base + load_tk1)) * stride_kv + (size_t)kh * 128u + load_d8) : make_uint4(0u, 0u, 0u, 0u);
        }

        wmma_f8_v s_v = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
        if (warp_active) {
#pragma unroll
            for (int db = 0; db < 8; ++db) {
#if RAD_ROCM_IS_GFX11
                wmma_h16_v k16 = rad_gfx11_load_h16(&sm_k[rad_gfx11_src_a(col)][db * 16]);
                s_v = rad_wmma_f32_16x16x16_f16_gfx11(k16, q_reg[db], s_v);
#else
                int dbase = db * 16 + half * 8;
                uint4 kv4 = *reinterpret_cast<const uint4*>(&sm_k[col][dbase]);
                s_v = rad_wmma_f32_16x16x16_f16(*reinterpret_cast<const wmma_h8_v*>(&kv4), q_reg[db], s_v);
#endif
            }
        }

        float local_max = -1e30f;
        float sc_arr[8];
        if (warp_active) {
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                int tk = half * 8 + i;
                int ks = k_base + tk;
                bool ok = vq && (tk < n_kv);
                if (ok && ks >= pos0) {
                    int j = ks - pos0;
                    if (((anc >> (uint32_t)j) & 1ULL) == 0ULL) ok = false;
                }
                if (ok) {
                    float sc = s_v[i];
                    if (softcap > 0.0f) sc = softcap * tanhf(sc / softcap) * GQA256_LOG2E;
                    sc_arr[i] = sc;
                    local_max = fmaxf(local_max, sc);
                } else {
                    sc_arr[i] = -1e30f;
                }
            }
        } else {
#pragma unroll
            for (int i = 0; i < 8; ++i) sc_arr[i] = -1e30f;
        }
        float tile_max = fmaxf(local_max, __shfl_xor(local_max, 16, 32));
        float m_new = fmaxf(m_q, tile_max);
        uint32_t tmask = 0u;
        bool lane_need = (vq && tile_max > -1e20f && (m_q < -1e29f || tile_max >= m_new - 20.0f));
        if (lane_need) {
            float thr = m_new - 20.0f;
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                if (sc_arr[i] >= thr) tmask |= (1u << (half * 8 + i));
            }
        }
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) tmask |= __shfl_xor(tmask, off, 32);
        if (lane == 0 && tmask) atomicOr(&sm_vneed, tmask);
        __syncthreads();

        uint32_t vneed = sm_vneed;
        if (vneed == 0u) continue;

        if (load_tk0 < n_kv && ((vneed >> load_tk0) & 1u)) {
            uint4 vv0 = *reinterpret_cast<const uint4*>(vc_f + (size_t)(ring_mask ? ((k_base + load_tk0) & ring_mask) : (k_base + load_tk0)) * stride_kv + (size_t)kh * 128u + load_d8);
            const _Float16* vp0 = reinterpret_cast<const _Float16*>(&vv0);
#pragma unroll
            for (int j = 0; j < 8; ++j) sm_vt[load_d8 + j][load_tk0] = vp0[j];
        } else {
#pragma unroll
            for (int j = 0; j < 8; ++j) sm_vt[load_d8 + j][load_tk0] = (_Float16)0.0f;
        }
        if (load_tk1 < n_kv && ((vneed >> load_tk1) & 1u)) {
            uint4 vv1 = *reinterpret_cast<const uint4*>(vc_f + (size_t)(ring_mask ? ((k_base + load_tk1) & ring_mask) : (k_base + load_tk1)) * stride_kv + (size_t)kh * 128u + load_d8);
            const _Float16* vp1 = reinterpret_cast<const _Float16*>(&vv1);
#pragma unroll
            for (int j = 0; j < 8; ++j) sm_vt[load_d8 + j][load_tk1] = vp1[j];
        } else {
#pragma unroll
            for (int j = 0; j < 8; ++j) sm_vt[load_d8 + j][load_tk1] = (_Float16)0.0f;
        }
        __syncthreads();

        if (tmask != 0u) {
            bool need_rescale = (lane_need && m_q > -1e29f && m_new > m_q);
            float alpha = (!lane_need) ? 1.0f : ((m_q > -1e29f) ? (need_rescale ? exp2f(m_q - m_new) : 1.0f) : 0.0f);
            wmma_h8_v p_reg;
            float local_sum = 0.0f;
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                int tk = half * 8 + i;
                float p = (lane_need && ((vneed >> tk) & 1u) && sc_arr[i] > -1e20f) ? exp2f(sc_arr[i] - m_new) : 0.0f;
                p_reg[i] = (_Float16)p;
                local_sum += p;
            }
            if (lane_need) {
                l_q = l_q * alpha + local_sum + __shfl_xor(local_sum, 16, 32);
                m_q = m_new;
                if (alpha != 1.0f) {
#pragma unroll
                    for (int db = 0; db < 8; ++db) o_acc[db] *= alpha;
                }
            }
#if RAD_ROCM_IS_GFX11
            wmma_h16_v p16 = rad_gfx11_pack_h16_from_half8(p_reg, half);
#pragma unroll
            for (int db = 0; db < 8; ++db) {
                int d_row = db * 16 + rad_gfx11_src_a(col);
                wmma_h16_v vt16 = rad_gfx11_load_h16(&sm_vt[d_row][0]);
                o_acc[db] = rad_wmma_f32_16x16x16_f16_gfx11(vt16, p16, o_acc[db]);
            }
#else
#pragma unroll
            for (int db = 0; db < 8; ++db) {
                int d_row = db * 16 + col;
                uint4 vt4 = *reinterpret_cast<const uint4*>(&sm_vt[d_row][half * 8]);
                o_acc[db] = rad_wmma_f32_16x16x16_f16(*reinterpret_cast<const wmma_h8_v*>(&vt4), p_reg, o_acc[db]);
            }
#endif
        }
        __syncthreads();
    }

    if (vq) {
        size_t sidx = ((size_t)t * n_head + h) * (size_t)n_splits + (size_t)sp;
        if (half == 0) {
            sk_m[sidx] = m_q;
            sk_l[sidx] = l_q;
        }
        if (l_q > 0.0f) {
            float* op = sk_o + sidx * 128u;
#pragma unroll
            for (int db = 0; db < 8; ++db) {
#pragma unroll
                for (int i = 0; i < 8; ++i) op[db * 16 + half * 8 + i] = o_acc[db][i];
            }
        }
    }
}

__global__ void rad_rocm_gqa_tree_splitk_reduce_dh128_k(
    const float* __restrict__ sk_m,
    const float* __restrict__ sk_l,
    const float* __restrict__ sk_o,
    float* __restrict__ out,
    const int* __restrict__ d_pos0,
    int pos0_imm, int b_cnt, int swa_window, int n_head, int n_splits
) {
    int h = blockIdx.x;
    int t = blockIdx.y;
    int tid = threadIdx.x;
    if (h >= n_head || tid >= 128) return;
    int pos0 = (d_pos0 != nullptr) ? d_pos0[0] : pos0_imm;
    int end_all = pos0 + b_cnt;
    int start_all = (swa_window > 0 && end_all > swa_window) ? (end_all - swa_window) : 0;
    int ns = (n_splits < 0) ? -n_splits : n_splits;
    int eff_splits = gqa256_eff_splits(end_all - start_all, ns);

    __shared__ float sm_m[128];
    __shared__ float sm_w[128];
    __shared__ float sm_inv;
    size_t base = ((size_t)t * n_head + h) * (size_t)ns;
    float mv = (tid < eff_splits) ? sk_m[base + tid] : -1e30f;
    sm_m[tid] = mv;
    __syncthreads();
    for (int st = 64; st > 0; st >>= 1) {
        if (tid < st) sm_m[tid] = fmaxf(sm_m[tid], sm_m[tid + st]);
        __syncthreads();
    }
    float mg = sm_m[0];
    float ls = (tid < eff_splits) ? sk_l[base + tid] : 0.0f;
    float w = (ls > 0.0f) ? exp2f(mv - mg) : 0.0f;
    sm_w[tid] = w;
    sm_m[tid] = ls * w;
    __syncthreads();
    for (int st = 64; st > 0; st >>= 1) {
        if (tid < st) sm_m[tid] += sm_m[tid + st];
        __syncthreads();
    }
    if (tid == 0) sm_inv = (sm_m[0] > 0.0f) ? (1.0f / sm_m[0]) : 0.0f;
    __syncthreads();
    float acc = 0.0f;
    for (int sp = 0; sp < eff_splits; ++sp) {
        float ws = sm_w[sp];
        if (ws > 0.0f) acc = fmaf(ws, sk_o[(base + sp) * 128u + tid], acc);
    }
    float res = acc * sm_inv;
    if (n_splits < 0) {
        size_t blk_idx = ((size_t)t * (size_t)n_head + (size_t)h) * 4u + (size_t)(tid >> 5);
        gqa_store_q8_1_warp32(reinterpret_cast<void*>(out), blk_idx, res, tid & 31);
    } else {
        out[((size_t)t * n_head + h) * 128u + tid] = res;
    }
}

extern "C" int rad_rocm_gqa_tree_splitk_dh128_fast(
    hipStream_t s, const float* q, const __half* kc, const __half* vc,
    const uint64_t* d_tree_anc, float* sk_m, float* sk_l, float* sk_o, float* out,
    const int* d_pos0, int pos0_imm, int b_cnt, int n_head, int n_head_kv,
    int swa_window, float softcap, int n_splits
) {
    bool want_q8 = (n_splits < 0);
    int ns = want_q8 ? -n_splits : n_splits;
    int gqa = n_head / n_head_kv;
    if (gqa < 1 || ns < 1 || ns > 128) return 1;
    rad_rocm_invalidate_xi8(out);
    int ring_mask = rad_rocm_kv_ring_mask(kc);
    int n_qblk = (gqa * b_cnt + 63) / 64;
    rad_rocm_gqa_tree_splitk_dh128_fast_k<<<dim3(n_head_kv, n_qblk, ns), dim3(128), 0, s>>>(
        q, kc, vc, d_tree_anc, sk_m, sk_l, sk_o,
        d_pos0, pos0_imm, b_cnt, n_head, n_head_kv, swa_window, softcap, ns, ring_mask);
    rad_rocm_gqa_tree_splitk_reduce_dh128_k<<<dim3(n_head, b_cnt), dim3(128), 0, s>>>(
        sk_m, sk_l, sk_o, out, d_pos0, pos0_imm, b_cnt, swa_window, n_head, n_splits);
    return 0;
}

__launch_bounds__(256, 2)
__global__ void rad_rocm_gqa_prefill_dh128_gqa_wmma_k(
    const float* __restrict__ q,
    const __half* __restrict__ kc,
    const __half* __restrict__ vc,
    const int* __restrict__ d_mask,
    float* __restrict__ out,
    int pos0, int b_cnt, int n_head, int n_head_kv, int swa_window, float softcap, int use_mask, int ring_mask
) {
    int gqa = n_head / n_head_kv;
    int qtok_per_blk = 128 / gqa;
    int kh = blockIdx.x;
    int t_blk = blockIdx.y * qtok_per_blk;
    if (kh >= n_head_kv || t_blk >= b_cnt) return;

    int tid = threadIdx.x;
    int qw = tid >> 5;
    int lane = tid & 31;
    int col = lane & 15;
    int half = lane >> 4;

    int qi_local = qw * 16 + col;
    int t_local = qi_local / gqa;
    int h_local = qi_local % gqa;
    int q_idx = t_blk + t_local;
    int h = kh * gqa + h_local;
    bool vq = (t_local < qtok_per_blk) && (q_idx < b_cnt);
    bool warp_active = ((qw * 16) < qtok_per_blk * gqa) && ((t_blk + (qw * 16) / gqa) < b_cnt);
    int q_pos = pos0 + q_idx;
    int win_lo_q = (swa_window > 0 && q_pos + 1 > swa_window) ? (q_pos + 1 - swa_window) : 0;

    int min_q_pos = pos0 + t_blk;
    int max_q_pos = pos0 + min(t_blk + qtok_per_blk - 1, b_cnt - 1);
    int k_start = (swa_window > 0 && min_q_pos + 1 > swa_window)
        ? (ring_mask ? (min_q_pos + 1 - swa_window) : ((min_q_pos + 1 - swa_window) & ~15))
        : 0;
    int k_end = max_q_pos + 1;

    int stride_q = n_head * 128;
    int stride_kv = n_head_kv * 128;
    float q_scale = 0.08838834764831845f * (softcap > 0.0f ? 1.0f : GQA256_LOG2E);

#if RAD_ROCM_IS_GFX11
    wmma_h16_v q_reg[8];
    if (vq) {
        const float4* qh4 = reinterpret_cast<const float4*>(q + (size_t)q_idx * stride_q + (size_t)h * 128u);
#pragma unroll
        for (int db = 0; db < 8; ++db) {
            int d4 = (db * 16) >> 2;
            float4 qv0 = qh4[d4], qv1 = qh4[d4 + 1], qv2 = qh4[d4 + 2], qv3 = qh4[d4 + 3];
            q_reg[db][0] = (_Float16)(qv0.x * q_scale); q_reg[db][1] = (_Float16)(qv0.y * q_scale);
            q_reg[db][2] = (_Float16)(qv0.z * q_scale); q_reg[db][3] = (_Float16)(qv0.w * q_scale);
            q_reg[db][4] = (_Float16)(qv1.x * q_scale); q_reg[db][5] = (_Float16)(qv1.y * q_scale);
            q_reg[db][6] = (_Float16)(qv1.z * q_scale); q_reg[db][7] = (_Float16)(qv1.w * q_scale);
            q_reg[db][8] = (_Float16)(qv2.x * q_scale); q_reg[db][9] = (_Float16)(qv2.y * q_scale);
            q_reg[db][10] = (_Float16)(qv2.z * q_scale); q_reg[db][11] = (_Float16)(qv2.w * q_scale);
            q_reg[db][12] = (_Float16)(qv3.x * q_scale); q_reg[db][13] = (_Float16)(qv3.y * q_scale);
            q_reg[db][14] = (_Float16)(qv3.z * q_scale); q_reg[db][15] = (_Float16)(qv3.w * q_scale);
        }
    } else {
#pragma unroll
        for (int db = 0; db < 8; ++db) {
#pragma unroll
            for (int j = 0; j < 16; ++j) q_reg[db][j] = (_Float16)0.0f;
        }
    }
#else
    wmma_h8_v q_reg[8];
    if (vq) {
        const float4* qh4 = reinterpret_cast<const float4*>(q + (size_t)q_idx * stride_q + (size_t)h * 128u);
#pragma unroll
        for (int db = 0; db < 8; ++db) {
            int d4 = (db * 16 + half * 8) >> 2;
            float4 qv0 = qh4[d4], qv1 = qh4[d4 + 1];
            q_reg[db][0] = (_Float16)(qv0.x * q_scale); q_reg[db][1] = (_Float16)(qv0.y * q_scale);
            q_reg[db][2] = (_Float16)(qv0.z * q_scale); q_reg[db][3] = (_Float16)(qv0.w * q_scale);
            q_reg[db][4] = (_Float16)(qv1.x * q_scale); q_reg[db][5] = (_Float16)(qv1.y * q_scale);
            q_reg[db][6] = (_Float16)(qv1.z * q_scale); q_reg[db][7] = (_Float16)(qv1.w * q_scale);
        }
    } else {
#pragma unroll
        for (int db = 0; db < 8; ++db) {
#pragma unroll
            for (int j = 0; j < 8; ++j) q_reg[db][j] = (_Float16)0.0f;
        }
    }
#endif

    float m_q = -1e30f;
    float l_q = 0.0f;
    wmma_f8_v o_acc[8];
#pragma unroll
    for (int db = 0; db < 8; ++db) o_acc[db] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};

    __shared__ __align__(16) _Float16 sm_k[16][136];
    __shared__ __align__(16) _Float16 sm_vt[128][24];
    const _Float16* kc_f = reinterpret_cast<const _Float16*>(kc);
    const _Float16* vc_f = reinterpret_cast<const _Float16*>(vc);

    int load_tk = tid >> 4;
    int load_d8 = (tid & 15) * 8;

    uint4 pk = make_uint4(0u, 0u, 0u, 0u);
    if (k_start < k_end) {
        int n0 = min(16, k_end - k_start);
        if (load_tk < n0) pk = *reinterpret_cast<const uint4*>(kc_f + (size_t)(ring_mask ? ((k_start + load_tk) & ring_mask) : (k_start + load_tk)) * stride_kv + (size_t)kh * 128u + load_d8);
    }

    for (int k_base = k_start; k_base < k_end; k_base += 16) {
        int n_kv = min(16, k_end - k_base);
        *reinterpret_cast<uint4*>(&sm_k[load_tk][load_d8]) = pk;
        __syncthreads();

        int nxt_base = k_base + 16;
        if (nxt_base < k_end) {
            int n_nxt = min(16, k_end - nxt_base);
            pk = (load_tk < n_nxt) ? *reinterpret_cast<const uint4*>(kc_f + (size_t)(ring_mask ? ((nxt_base + load_tk) & ring_mask) : (nxt_base + load_tk)) * stride_kv + (size_t)kh * 128u + load_d8) : make_uint4(0u, 0u, 0u, 0u);
        }

        wmma_f8_v s_v = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
        if (warp_active) {
#pragma unroll
            for (int db = 0; db < 8; ++db) {
#if RAD_ROCM_IS_GFX11
                wmma_h16_v k16 = rad_gfx11_load_h16(&sm_k[rad_gfx11_src_a(col)][db * 16]);
                s_v = rad_wmma_f32_16x16x16_f16_gfx11(k16, q_reg[db], s_v);
#else
                int dbase = db * 16 + half * 8;
                uint4 kv4 = *reinterpret_cast<const uint4*>(&sm_k[col][dbase]);
                s_v = rad_wmma_f32_16x16x16_f16(*reinterpret_cast<const wmma_h8_v*>(&kv4), q_reg[db], s_v);
#endif
            }
        }

        float local_max = -1e30f;
        float sc_arr[8];
        if (warp_active) {
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                int tk = half * 8 + i;
                int ks = k_base + tk;
                bool ok = vq && (tk < n_kv) && (ks <= q_pos) && (ks >= win_lo_q);
                if (ok && use_mask && ks >= pos0 && ks < pos0 + b_cnt && d_mask[ks - pos0] == 0) ok = false;
                if (ok) {
                    float sc = s_v[i];
                    if (softcap > 0.0f) sc = softcap * tanhf(sc / softcap) * GQA256_LOG2E;
                    sc_arr[i] = sc;
                    local_max = fmaxf(local_max, sc);
                } else {
                    sc_arr[i] = -1e30f;
                }
            }
        } else {
#pragma unroll
            for (int i = 0; i < 8; ++i) sc_arr[i] = -1e30f;
        }
        float tile_max = fmaxf(local_max, __shfl_xor(local_max, 16, 32));
        bool lane_need = (vq && tile_max > -1e20f && (m_q < -1e29f || tile_max >= m_q - 24.0f));
        if (!__syncthreads_or(lane_need)) continue;

        if (load_tk < n_kv) {
            uint4 vv = *reinterpret_cast<const uint4*>(vc_f + (size_t)(ring_mask ? ((k_base + load_tk) & ring_mask) : (k_base + load_tk)) * stride_kv + (size_t)kh * 128u + load_d8);
            const _Float16* vp = reinterpret_cast<const _Float16*>(&vv);
#pragma unroll
            for (int j = 0; j < 8; ++j) sm_vt[load_d8 + j][load_tk] = vp[j];
        } else {
#pragma unroll
            for (int j = 0; j < 8; ++j) sm_vt[load_d8 + j][load_tk] = (_Float16)0.0f;
        }
        __syncthreads();

        if (__any(lane_need)) {
            float m_new = lane_need ? fmaxf(m_q, tile_max) : m_q;
            bool need_rescale = (lane_need && m_q > -1e29f && m_new > m_q);
            float alpha = (!lane_need) ? 1.0f : ((m_q > -1e29f) ? (need_rescale ? exp2f(m_q - m_new) : 1.0f) : 0.0f);
            wmma_h8_v p_reg;
            float local_sum = 0.0f;
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                float p = (lane_need && sc_arr[i] > -1e20f) ? exp2f(sc_arr[i] - m_new) : 0.0f;
                p_reg[i] = (_Float16)p;
                local_sum += p;
            }
            if (lane_need) {
                l_q = l_q * alpha + local_sum + __shfl_xor(local_sum, 16, 32);
                m_q = m_new;
                if (alpha != 1.0f) {
#pragma unroll
                    for (int db = 0; db < 8; ++db) o_acc[db] *= alpha;
                }
            }
#if RAD_ROCM_IS_GFX11
            wmma_h16_v p16 = rad_gfx11_pack_h16_from_half8(p_reg, half);
#pragma unroll
            for (int db = 0; db < 8; ++db) {
                int d_row = db * 16 + rad_gfx11_src_a(col);
                wmma_h16_v vt16 = rad_gfx11_load_h16(&sm_vt[d_row][0]);
                o_acc[db] = rad_wmma_f32_16x16x16_f16_gfx11(vt16, p16, o_acc[db]);
            }
#else
#pragma unroll
            for (int db = 0; db < 8; ++db) {
                int d_row = db * 16 + col;
                uint4 vt4 = *reinterpret_cast<const uint4*>(&sm_vt[d_row][half * 8]);
                o_acc[db] = rad_wmma_f32_16x16x16_f16(*reinterpret_cast<const wmma_h8_v*>(&vt4), p_reg, o_acc[db]);
            }
#endif
        }
        __syncthreads();
    }

    if (vq) {
        float inv_l = l_q > 0.0f ? (1.0f / l_q) : 0.0f;
        float* oh = out + (size_t)q_idx * stride_q + (size_t)h * 128u;
#pragma unroll
        for (int db = 0; db < 8; ++db) {
#pragma unroll
            for (int i = 0; i < 8; ++i) oh[db * 16 + half * 8 + i] = o_acc[db][i] * inv_l;
        }
    }
}

#if defined(RAD_GFX12)
__launch_bounds__(256, 4)
__global__ void rad_rocm_gqa_prefill_dh128_gqa_fp8_wmma_k(
    const float* __restrict__ q,
    const __half* __restrict__ kc,
    const __half* __restrict__ vc,
    const int* __restrict__ d_mask,
    float* __restrict__ out,
    int pos0, int b_cnt, int n_head, int n_head_kv, int swa_window, float softcap, int use_mask, int ring_mask
) {
#if RAD_ROCM_IS_GFX12
    int gqa = n_head / n_head_kv;
    int qtok_per_blk = 128 / gqa;
    int kh = blockIdx.x;
    int t_blk = blockIdx.y * qtok_per_blk;
    if (kh >= n_head_kv || t_blk >= b_cnt) return;

    int tid = threadIdx.x;
    int qw = tid >> 5;
    int lane = tid & 31;
    int col = lane & 15;
    int half = lane >> 4;

    int qi_local = qw * 16 + col;
    int t_local = qi_local / gqa;
    int h_local = qi_local % gqa;
    int q_idx = t_blk + t_local;
    int h = kh * gqa + h_local;
    bool vq = (t_local < qtok_per_blk) && (q_idx < b_cnt);
    bool warp_active = ((qw * 16) < qtok_per_blk * gqa) && ((t_blk + (qw * 16) / gqa) < b_cnt);
    int q_pos = pos0 + q_idx;
    int win_lo_q = (swa_window > 0 && q_pos + 1 > swa_window) ? (q_pos + 1 - swa_window) : 0;

    int min_q_pos = pos0 + t_blk;
    int max_q_pos = pos0 + min(t_blk + qtok_per_blk - 1, b_cnt - 1);
    int k_start = (swa_window > 0 && min_q_pos + 1 > swa_window)
        ? (ring_mask ? (min_q_pos + 1 - swa_window) : ((min_q_pos + 1 - swa_window) & ~15))
        : 0;
    int k_end = max_q_pos + 1;

    int stride_q = n_head * 128;
    int stride_kv = n_head_kv * 128;
    float q_post = 0.08838834764831845f * (softcap > 0.0f ? 1.0f : GQA256_LOG2E);

    wmma_i2_v q_reg[8];
    if (vq) {
        const float4* qh4 = reinterpret_cast<const float4*>(q + (size_t)q_idx * stride_q + (size_t)h * 128u);
#pragma unroll
        for (int db = 0; db < 8; ++db) {
            int d4 = (db * 16 + half * 8) >> 2;
            float4 qv0 = qh4[d4], qv1 = qh4[d4 + 1];
            q_reg[db][0] = rad_pack4_fp8(qv0.x, qv0.y, qv0.z, qv0.w);
            q_reg[db][1] = rad_pack4_fp8(qv1.x, qv1.y, qv1.z, qv1.w);
        }
    } else {
#pragma unroll
        for (int db = 0; db < 8; ++db) {
            q_reg[db][0] = 0;
            q_reg[db][1] = 0;
        }
    }

    float m_q = -1e30f;
    float l_q = 0.0f;
    wmma_f8_v o_acc[8];
#pragma unroll
    for (int db = 0; db < 8; ++db) o_acc[db] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};

    __shared__ __align__(16) uint8_t sm_k[2][16][136];
    __shared__ __align__(16) uint8_t sm_vt[2][128][24];
    const _Float16* kc_f = reinterpret_cast<const _Float16*>(kc);
    const _Float16* vc_f = reinterpret_cast<const _Float16*>(vc);

    int load_tk = tid >> 4;
    int load_d8 = (tid & 15) * 8;

    uint4 pk = make_uint4(0u, 0u, 0u, 0u);
    uint4 pv = make_uint4(0u, 0u, 0u, 0u);
    if (k_start < k_end) {
        int n0 = min(16, k_end - k_start);
        if (load_tk < n0) {
            size_t kv_off = (size_t)(ring_mask ? ((k_start + load_tk) & ring_mask) : (k_start + load_tk)) * stride_kv + (size_t)kh * 128u + load_d8;
            pk = *reinterpret_cast<const uint4*>(kc_f + kv_off);
            pv = *reinterpret_cast<const uint4*>(vc_f + kv_off);
        }
    }

    int step = 0;
    for (int k_base = k_start; k_base < k_end; k_base += 16, ++step) {
        int cur = step & 1;
        int n_kv = min(16, k_end - k_base);
        const _Float16* kp = reinterpret_cast<const _Float16*>(&pk);
        wmma_i2_v kfp8;
        kfp8[0] = rad_pack4_fp8((float)kp[0], (float)kp[1], (float)kp[2], (float)kp[3]);
        kfp8[1] = rad_pack4_fp8((float)kp[4], (float)kp[5], (float)kp[6], (float)kp[7]);
        *reinterpret_cast<wmma_i2_v*>(&sm_k[cur][load_tk][load_d8]) = kfp8;

        const _Float16* vp = reinterpret_cast<const _Float16*>(&pv);
        uint32_t vp0 = (load_tk < n_kv) ? (uint32_t)rad_pack4_fp8((float)vp[0], (float)vp[1], (float)vp[2], (float)vp[3]) : 0u;
        uint32_t vp1 = (load_tk < n_kv) ? (uint32_t)rad_pack4_fp8((float)vp[4], (float)vp[5], (float)vp[6], (float)vp[7]) : 0u;
        sm_vt[cur][load_d8 + 0][load_tk] = (uint8_t)(vp0 & 0xFFu);
        sm_vt[cur][load_d8 + 1][load_tk] = (uint8_t)((vp0 >> 8) & 0xFFu);
        sm_vt[cur][load_d8 + 2][load_tk] = (uint8_t)((vp0 >> 16) & 0xFFu);
        sm_vt[cur][load_d8 + 3][load_tk] = (uint8_t)((vp0 >> 24) & 0xFFu);
        sm_vt[cur][load_d8 + 4][load_tk] = (uint8_t)(vp1 & 0xFFu);
        sm_vt[cur][load_d8 + 5][load_tk] = (uint8_t)((vp1 >> 8) & 0xFFu);
        sm_vt[cur][load_d8 + 6][load_tk] = (uint8_t)((vp1 >> 16) & 0xFFu);
        sm_vt[cur][load_d8 + 7][load_tk] = (uint8_t)((vp1 >> 24) & 0xFFu);
        __syncthreads();

        int nxt_base = k_base + 16;
        if (nxt_base < k_end) {
            int n_nxt = min(16, k_end - nxt_base);
            if (load_tk < n_nxt) {
                size_t kv_off = (size_t)(ring_mask ? ((nxt_base + load_tk) & ring_mask) : (nxt_base + load_tk)) * stride_kv + (size_t)kh * 128u + load_d8;
                pk = *reinterpret_cast<const uint4*>(kc_f + kv_off);
                pv = *reinterpret_cast<const uint4*>(vc_f + kv_off);
            } else {
                pk = make_uint4(0u, 0u, 0u, 0u);
                pv = make_uint4(0u, 0u, 0u, 0u);
            }
        }

        wmma_f8_v s_v = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
        if (warp_active) {
#pragma unroll
            for (int db = 0; db < 8; ++db) {
                int dbase = db * 16 + half * 8;
                wmma_i2_v kv2 = *reinterpret_cast<const wmma_i2_v*>(&sm_k[cur][col][dbase]);
                s_v = rad_wmma_f32_16x16x16_fp8(kv2, q_reg[db], s_v);
            }
        }

        float local_max = -1e30f;
        float sc_arr[8];
        if (warp_active) {
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                int tk = half * 8 + i;
                int ks = k_base + tk;
                bool ok = vq && (tk < n_kv) && (ks <= q_pos) && (ks >= win_lo_q);
                if (ok && use_mask && ks >= pos0 && ks < pos0 + b_cnt && d_mask[ks - pos0] == 0) ok = false;
                if (ok) {
                    float sc = s_v[i] * q_post;
                    if (softcap > 0.0f) sc = softcap * tanhf(sc / softcap) * GQA256_LOG2E;
                    sc_arr[i] = sc;
                    local_max = fmaxf(local_max, sc);
                } else {
                    sc_arr[i] = -1e30f;
                }
            }
        } else {
#pragma unroll
            for (int i = 0; i < 8; ++i) sc_arr[i] = -1e30f;
        }
        float tile_max = fmaxf(local_max, __shfl_xor(local_max, 16, 32));
        bool lane_need = (vq && tile_max > -1e20f && (m_q < -1e29f || tile_max >= m_q - 24.0f));

        if (__any(lane_need)) {
            float m_new = lane_need ? fmaxf(m_q, tile_max) : m_q;
            bool need_rescale = (lane_need && m_q > -1e29f && m_new > m_q);
            float alpha = (!lane_need) ? 1.0f : ((m_q > -1e29f) ? (need_rescale ? exp2f(m_q - m_new) : 1.0f) : 0.0f);
            float p_arr[8];
            float local_sum = 0.0f;
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                float p = (lane_need && sc_arr[i] > -1e20f) ? exp2f(sc_arr[i] - m_new) : 0.0f;
                p_arr[i] = p;
                local_sum += p;
            }
            wmma_i2_v p_reg;
            p_reg[0] = rad_pack4_fp8(p_arr[0], p_arr[1], p_arr[2], p_arr[3]);
            p_reg[1] = rad_pack4_fp8(p_arr[4], p_arr[5], p_arr[6], p_arr[7]);
            if (lane_need) {
                l_q = l_q * alpha + local_sum + __shfl_xor(local_sum, 16, 32);
                m_q = m_new;
                if (alpha != 1.0f) {
#pragma unroll
                    for (int db = 0; db < 8; ++db) o_acc[db] *= alpha;
                }
            }
#pragma unroll
            for (int db = 0; db < 8; ++db) {
                int d_row = db * 16 + col;
                wmma_i2_v vt2 = *reinterpret_cast<const wmma_i2_v*>(&sm_vt[cur][d_row][half * 8]);
                o_acc[db] = rad_wmma_f32_16x16x16_fp8(vt2, p_reg, o_acc[db]);
            }
        }
    }

    if (vq) {
        float inv_l = l_q > 0.0f ? (1.0f / l_q) : 0.0f;
        float* oh = out + (size_t)q_idx * stride_q + (size_t)h * 128u;
#pragma unroll
        for (int db = 0; db < 8; ++db) {
#pragma unroll
            for (int i = 0; i < 8; ++i) oh[db * 16 + half * 8 + i] = o_acc[db][i] * inv_l;
        }
    }
#endif
}
#endif

extern "C" int rad_rocm_gqa_prefill_dh128_fast_ring(
    hipStream_t s, const float* q, const __half* kc, const __half* vc,
    const int* d_mask, float* out, int pos0, int b_cnt, int n_head, int n_head_kv,
    int swa_window, float softcap, int use_mask, int ring_mask
) {
    if (n_head_kv <= 0 || (n_head % n_head_kv) != 0) return 1;
    int gqa = n_head / n_head_kv;
    if (gqa < 1 || gqa > 64) return 1;
    rad_rocm_invalidate_xi8(out);
    int qtok_per_blk = 128 / gqa;
    dim3 gr(n_head_kv, (b_cnt + qtok_per_blk - 1) / qtok_per_blk);
#if defined(RAD_GFX12)
    static int use_fp8 = -1;
    if (use_fp8 < 0) {
        const char* ev = getenv("RAD_PREFILL_DH128_FP8");
        use_fp8 = (ev && ev[0] == '0') ? 0 : 1;
    }
    if (use_fp8 && b_cnt >= 16) {
        rad_rocm_gqa_prefill_dh128_gqa_fp8_wmma_k<<<gr, dim3(256), 0, s>>>(
            q, kc, vc, d_mask, out, pos0, b_cnt, n_head, n_head_kv, swa_window, softcap, use_mask, ring_mask);
        return 0;
    }
#endif
    rad_rocm_gqa_prefill_dh128_gqa_wmma_k<<<gr, dim3(256), 0, s>>>(
        q, kc, vc, d_mask, out, pos0, b_cnt, n_head, n_head_kv, swa_window, softcap, use_mask, ring_mask);
    return 0;
}

extern "C" int rad_rocm_gqa_prefill_dh128_fast(
    hipStream_t s, const float* q, const __half* kc, const __half* vc,
    const int* d_mask, float* out, int pos0, int b_cnt, int n_head, int n_head_kv,
    int swa_window, float softcap, int use_mask
) {
    return rad_rocm_gqa_prefill_dh128_fast_ring(
        s, q, kc, vc, d_mask, out, pos0, b_cnt, n_head, n_head_kv,
        swa_window, softcap, use_mask, rad_rocm_kv_ring_mask(kc));
}
