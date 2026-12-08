#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <stdint.h>
#include <stdlib.h>
#include <math.h>

namespace {

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200 && defined(__CUDA_ARCH_SPECIFIC__)
static __device__ __forceinline__ float qfp8_warp_max(float v) {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, off));
    return v;
}

static __device__ __forceinline__ float qfp8_warp_sum(float v) {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) v += __shfl_xor_sync(0xffffffffu, v, off);
    return v;
}

static __device__ __forceinline__ uint16_t qfp8_cvt_e4m3x2(float a, float b) {
    uint16_t r;
    asm volatile("cvt.rn.satfinite.e4m3x2.f32 %0, %2, %1;" : "=h"(r) : "f"(a), "f"(b));
    return r;
}

static __device__ __forceinline__ void qfp8_ue8m0_from_amax(float amax, uint8_t& sf, float& inv_sf) {
    float e_raw = amax * (1.0f / 448.0f);
    if (e_raw <= 1e-30f) {
        sf = 127u;
        inv_sf = 0.0f;
        return;
    }
    uint32_t bits = __float_as_uint(e_raw);
    int exp_u = (int)((bits >> 23) & 0xffu) - 127;
    if ((bits & 0x7fffffu) != 0u) exp_u += 1;
    int ue8 = exp_u + 127;
    if (ue8 < 1) ue8 = 1;
    if (ue8 > 254) ue8 = 254;
    sf = (uint8_t)ue8;
    inv_sf = __uint_as_float((uint32_t)(254 - ue8) << 23);
}

static __device__ __forceinline__ void qfp8_mma_m16n8k32(
    float (&d)[4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1, uint32_t sfa, uint32_t sfb)
{
    asm volatile(
        "mma.sync.aligned.m16n8k32.row.col.kind::mxf8f6f4.block_scale.scale_vec::1X.f32.e4m3.e4m3.f32.ue8m0 "
        "{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3},%10,{0,0},%11,{0,0};\n"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1), "r"(sfa), "r"(sfb));
}
#endif

__global__ void cu_qsa_group_union8_sorted_k(
    const int* __restrict__ top_blocks,
    const int* __restrict__ n_sel,
    uint32_t* __restrict__ grp_union,
    int* __restrict__ grp_union_cnt,
    int b_cnt, int top_k_blocks)
{
    int grp = blockIdx.x;
    int t0 = grp * 8;
    if (t0 >= b_cnt) return;
    int ng = min(8, b_cnt - t0);
    int tid = threadIdx.x;
    __shared__ int sm_dense;
    if (tid == 0) {
        int d = 0;
        for (int g = 0; g < ng; ++g) if (n_sel[t0 + g] <= 0) { d = 1; break; }
        sm_dense = d;
    }
    __syncthreads();
    if (sm_dense) {
        if (tid == 0) grp_union_cnt[grp] = -1;
        return;
    }
    __shared__ uint32_t sm_ht[8192];
    __shared__ uint32_t sm_bkt[16];
    __shared__ uint32_t sm_off[16];
    __shared__ uint32_t sm_tot;
    __shared__ int sm_ovf;
    for (int i = tid; i < 8192; i += 256) sm_ht[i] = 0xFFFFFFFFu;
    if (tid < 16) sm_bkt[tid] = 0u;
    if (tid == 0) sm_ovf = 0;
    __syncthreads();
    for (int g = 0; g < ng; ++g) {
        int ns = n_sel[t0 + g];
        const int* src = top_blocks + (size_t)(t0 + g) * (size_t)top_k_blocks;
        uint32_t bit = 1u << (uint32_t)g;
        for (int i = tid; i < ns; i += 256) {
            uint32_t blk = (uint32_t)src[i];
            uint32_t key = blk << 8;
            uint32_t h = (blk * 2654435761u) & 8191u;
            bool ok = false;
            for (int step = 0; step < 8192; ++step) {
                uint32_t slot = (h + (uint32_t)step) & 8191u;
                uint32_t cur = sm_ht[slot];
                if ((cur & 0xFFFFFF00u) == key) { atomicOr(&sm_ht[slot], bit); ok = true; break; }
                if (cur == 0xFFFFFFFFu) {
                    uint32_t old = atomicCAS(&sm_ht[slot], 0xFFFFFFFFu, key | bit);
                    if (old == 0xFFFFFFFFu) { ok = true; break; }
                    if ((old & 0xFFFFFF00u) == key) { atomicOr(&sm_ht[slot], bit); ok = true; break; }
                }
            }
            if (!ok) atomicExch(&sm_ovf, 1);
        }
    }
    __syncthreads();
    if (sm_ovf) {
        if (tid == 0) grp_union_cnt[grp] = -1;
        return;
    }
    for (int i = tid; i < 8192; i += 256) {
        uint32_t v = sm_ht[i];
        if (v != 0xFFFFFFFFu) {
            uint32_t m = v & 0xFFu;
            uint32_t b = ((m & 0x03u) ? 1u : 0u) | ((m & 0x0Cu) ? 2u : 0u) | ((m & 0x30u) ? 4u : 0u) | ((m & 0xC0u) ? 8u : 0u);
            atomicAdd(&sm_bkt[b], 1u);
        }
    }
    __syncthreads();
    if (tid == 0) {
        uint32_t acc = 0u;
        for (int b = 15; b >= 0; --b) {
            sm_off[b] = acc;
            acc += sm_bkt[b];
        }
        sm_tot = acc;
    }
    __syncthreads();
    if (sm_tot > 4096u) {
        if (tid == 0) grp_union_cnt[grp] = -1;
        return;
    }
    uint32_t* out_u = grp_union + (size_t)grp * 4096u;
    for (int i = tid; i < 8192; i += 256) {
        uint32_t v = sm_ht[i];
        if (v != 0xFFFFFFFFu) {
            uint32_t m = v & 0xFFu;
            uint32_t b = ((m & 0x03u) ? 1u : 0u) | ((m & 0x0Cu) ? 2u : 0u) | ((m & 0x30u) ? 4u : 0u) | ((m & 0xC0u) ? 8u : 0u);
            uint32_t idx = atomicAdd(&sm_off[b], 1u);
            if (idx < 4096u) out_u[idx] = v;
        }
    }
    __syncthreads();
    if (tid == 0) grp_union_cnt[grp] = (int)sm_tot;
}

__global__ void cu_qsa_gqa8_fp8_dh256_k(
    const float* __restrict__ Q,
    const __half* __restrict__ K_cache,
    const __half* __restrict__ V_cache,
    const uint64_t* __restrict__ d_tree_anc,
    const uint32_t* __restrict__ grp_union,
    const int* __restrict__ grp_union_cnt,
    float* __restrict__ out,
    const int* __restrict__ d_pos0,
    int pos0_imm, int b_cnt, int n_head, int n_head_kv, int max_ctx,
    int kpool, float softcap, int is_tree)
{
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200 && defined(__CUDA_ARCH_SPECIFIC__)
    constexpr int QG = 8;
    constexpr int QR = 64;
    constexpr int NTH = 256;
    int kh = blockIdx.x;
    int grp = (!is_tree && grp_union == nullptr) ? ((gridDim.y - 1) - blockIdx.y) : blockIdx.y;
    int t_blk = grp * QG;
    if (kh >= n_head_kv || t_blk >= b_cnt) return;

    int tid = threadIdx.x;
    int wid = tid >> 5;
    int lane = tid & 31;
    int wm = wid & 3;
    int wd = wid >> 2;
    int gid = lane >> 2;
    int tid4 = lane & 3;
    int ng = min(QG, b_cnt - t_blk);
    int pos0 = (d_pos0 != nullptr) ? d_pos0[0] : pos0_imm;
    int max_end_tok = is_tree ? (pos0 + b_cnt) : (pos0 + t_blk + ng);
    if (max_end_tok > max_ctx) max_end_tok = max_ctx;
    const float scale = 0.0625f;
    const float log2e = 1.4426950408889634f;
    size_t stride_q = (size_t)n_head * 256u;
    size_t stride_kv = (size_t)n_head_kv * 256u;

    __shared__ __align__(16) uint8_t smQ[QR][256];
    __shared__ uint8_t smQ_sf[QR][8];
    __shared__ __align__(16) union {
        struct {
            uint8_t k[32][256];
            uint8_t k_sf[32][8];
        } kf;
        __half v[64][128];
        float s0[QR][32];
    } sm_u;
    __shared__ __align__(16) __half smP[QR][32];
    __shared__ float smM[QR];
    __shared__ float smL[QR];
    __shared__ float smAlpha[QR];
    __shared__ int sm_tpos[32];
    __shared__ uint16_t sm_tmask[32];
    __shared__ uint32_t sm_vneed;
    __shared__ uint32_t sm_tile_mask;

    int bk = lane >> 2;
    int ch_l = lane >> 1;
    int sub8 = lane & 1;
    for (int r = wid; r < QR; r += 8) {
        int m = r >> 3;
        int hl = r & 7;
        uint2* dq = reinterpret_cast<uint2*>(&smQ[r][((ch_l ^ (r & 7)) << 4) + (sub8 << 3)]);
        if (m < ng) {
            const float4* qp = reinterpret_cast<const float4*>(
                Q + (size_t)(t_blk + m) * stride_q + (size_t)(kh * 8 + hl) * 256u + lane * 8);
            float4 q0 = qp[0], q1 = qp[1];
            float am = fmaxf(fmaxf(fmaxf(fabsf(q0.x), fabsf(q0.y)), fmaxf(fabsf(q0.z), fabsf(q0.w))),
                             fmaxf(fmaxf(fabsf(q1.x), fabsf(q1.y)), fmaxf(fabsf(q1.z), fabsf(q1.w))));
            am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, 2));
            am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, 1));
            uint8_t sf;
            float inv_sf;
            qfp8_ue8m0_from_amax(am, sf, inv_sf);
            uint32_t p0 = (uint32_t)qfp8_cvt_e4m3x2(q0.x * inv_sf, q0.y * inv_sf)
                        | ((uint32_t)qfp8_cvt_e4m3x2(q0.z * inv_sf, q0.w * inv_sf) << 16);
            uint32_t p1 = (uint32_t)qfp8_cvt_e4m3x2(q1.x * inv_sf, q1.y * inv_sf)
                        | ((uint32_t)qfp8_cvt_e4m3x2(q1.z * inv_sf, q1.w * inv_sf) << 16);
            *dq = make_uint2(p0, p1);
            if ((lane & 3) == 0) smQ_sf[r][bk] = sf;
        } else {
            *dq = make_uint2(0u, 0u);
            if ((lane & 3) == 0) smQ_sf[r][bk] = 127u;
        }
    }
    if (tid < QR) {
        smM[tid] = -1e30f;
        smL[tid] = 0.0f;
        smAlpha[tid] = 1.0f;
    }
    __syncthreads();

    float o[16][4];
#pragma unroll
    for (int j = 0; j < 16; ++j) {
        o[j][0] = 0.0f; o[j][1] = 0.0f; o[j][2] = 0.0f; o[j][3] = 0.0f;
    }

    int ucnt = (grp_union_cnt != nullptr) ? grp_union_cnt[grp] : -1;
    bool use_sparse = (ucnt >= 0);
    int n_iter_end = use_sparse ? ucnt : max_end_tok;
    int step = use_sparse ? (32 / kpool) : 32;
    int tail_beg = is_tree ? ((pos0 / kpool) * kpool) : (((pos0 + t_blk + 1) / kpool) * kpool);
    bool has_tail = (use_sparse && tail_beg < max_end_tok);
    const uint32_t* usrc = (grp_union != nullptr) ? (grp_union + (size_t)grp * 4096u) : nullptr;
    int r0 = wm * 16 + gid;
    int r1 = r0 + 8;
    uint32_t warp_q_mask = 0x3u << (wm * 2);

    for (int pi = 0; pi < (has_tail ? 2 : 1); ++pi) {
        int phase = has_tail ? (1 - pi) : 0;
        int l_beg = (phase == 0) ? 0 : tail_beg;
        int l_end = (phase == 0) ? n_iter_end : max_end_tok;
        int l_step = (phase == 0) ? step : 32;
        bool check_mask = use_sparse;
        for (int idx = l_beg; idx < l_end; idx += l_step) {
            int n_kv;
            if (phase == 0 && use_sparse) {
                int nb = min(l_step, l_end - idx);
                n_kv = nb * kpool;
                if (tid < 32) {
                    int bl = tid / kpool, sb = tid % kpool;
                    uint16_t tm = 0u;
                    if (bl < nb) {
                        uint32_t e = usrc[idx + bl];
                        sm_tpos[tid] = (int)((e >> 8) * (uint32_t)kpool + (uint32_t)sb);
                        tm = (uint16_t)(e & 0xFFu);
                    } else {
                        sm_tpos[tid] = -1;
                    }
                    sm_tmask[tid] = tm;
                    uint32_t or_m = tm;
#pragma unroll
                    for (int off = 16; off > 0; off >>= 1) or_m |= __shfl_xor_sync(0xffffffffu, or_m, off);
                    if (tid == 0) sm_tile_mask = or_m;
                }
            } else if (phase == 1) {
                n_kv = min(32, l_end - idx);
                if (tid < 32) {
                    int ks = (tid < n_kv) ? (idx + tid) : -1;
                    sm_tpos[tid] = ks;
                    uint16_t m = 0u;
                    if (is_tree) m = 0xFFu;
                    else if (ks >= 0) {
                        for (int g = 0; g < ng; ++g) {
                            int nv_g = (pos0 + t_blk + g + 1) / kpool;
                            if (ks >= nv_g * kpool && ks <= pos0 + t_blk + g) m |= (uint16_t)(1u << g);
                        }
                    }
                    sm_tmask[tid] = m;
                    uint32_t or_m = m;
#pragma unroll
                    for (int off = 16; off > 0; off >>= 1) or_m |= __shfl_xor_sync(0xffffffffu, or_m, off);
                    if (tid == 0) sm_tile_mask = or_m;
                }
            } else {
                n_kv = min(32, l_end - idx);
                if (tid < 32) {
                    sm_tpos[tid] = (tid < n_kv) ? (idx + tid) : -1;
                    if (tid == 0) sm_tile_mask = 0xFFu;
                }
            }
            if (tid == 0) sm_vneed = 0u;
            __syncthreads();

            uint32_t tile_mask = sm_tile_mask;
            if (check_mask && tile_mask == 0u) continue;
            bool warp_need = (!check_mask) || ((tile_mask & warp_q_mask) != 0u);

#pragma unroll
            for (int j = wid; j < 32; j += 8) {
                int ks = (j < n_kv) ? sm_tpos[j] : -1;
                uint2* dk = reinterpret_cast<uint2*>(&sm_u.kf.k[j][((ch_l ^ (j & 7)) << 4) + (sub8 << 3)]);
                if (ks >= 0) {
                    uint4 kv = *reinterpret_cast<const uint4*>(K_cache + (size_t)ks * stride_kv + (size_t)kh * 256u + lane * 8);
                    const __half2* kh2 = reinterpret_cast<const __half2*>(&kv);
                    float2 f0 = __half22float2(kh2[0]);
                    float2 f1 = __half22float2(kh2[1]);
                    float2 f2 = __half22float2(kh2[2]);
                    float2 f3 = __half22float2(kh2[3]);
                    float am = fmaxf(fmaxf(fmaxf(fabsf(f0.x), fabsf(f0.y)), fmaxf(fabsf(f1.x), fabsf(f1.y))),
                                     fmaxf(fmaxf(fabsf(f2.x), fabsf(f2.y)), fmaxf(fabsf(f3.x), fabsf(f3.y))));
                    am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, 2));
                    am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, 1));
                    uint8_t sf;
                    float inv_sf;
                    qfp8_ue8m0_from_amax(am, sf, inv_sf);
                    uint32_t p0 = (uint32_t)qfp8_cvt_e4m3x2(f0.x * inv_sf, f0.y * inv_sf)
                                | ((uint32_t)qfp8_cvt_e4m3x2(f1.x * inv_sf, f1.y * inv_sf) << 16);
                    uint32_t p1 = (uint32_t)qfp8_cvt_e4m3x2(f2.x * inv_sf, f2.y * inv_sf)
                                | ((uint32_t)qfp8_cvt_e4m3x2(f3.x * inv_sf, f3.y * inv_sf) << 16);
                    *dk = make_uint2(p0, p1);
                    if ((lane & 3) == 0) sm_u.kf.k_sf[j][bk] = sf;
                } else {
                    *dk = make_uint2(0u, 0u);
                    if ((lane & 3) == 0) sm_u.kf.k_sf[j][bk] = 127u;
                }
            }
            __syncthreads();

            float s0[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            float s1[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            if (warp_need) {
                int qr = wm * 16 + (lane & 15);
                int kr = wd * 16 + ((lane >> 4) * 8) + (lane & 7);
                int k0_sf = wd * 16 + gid;
                int k1_sf = k0_sf + 8;
#pragma unroll
                for (int kk = 0; kk < 8; ++kk) {
                    int qch = kk * 2 + (lane >> 4);
                    uint32_t qa_addr = static_cast<uint32_t>(__cvta_generic_to_shared(&smQ[qr][(qch ^ (qr & 7)) << 4]));
                    uint32_t a0, a1, a2, a3;
                    asm volatile("ldmatrix.sync.aligned.x4.m8n8.shared.b16 {%0, %1, %2, %3}, [%4];\n" : "=r"(a0), "=r"(a1), "=r"(a2), "=r"(a3) : "r"(qa_addr));
                    int kch = kk * 2 + ((lane >> 3) & 1);
                    uint32_t kb_addr = static_cast<uint32_t>(__cvta_generic_to_shared(&sm_u.kf.k[kr][(kch ^ (kr & 7)) << 4]));
                    uint32_t b0_0, b1_0, b0_1, b1_1;
                    asm volatile("ldmatrix.sync.aligned.x4.m8n8.shared.b16 {%0, %1, %2, %3}, [%4];\n" : "=r"(b0_0), "=r"(b1_0), "=r"(b0_1), "=r"(b1_1) : "r"(kb_addr));
                    uint32_t sfa = (tid4 == 0) ? (uint32_t)smQ_sf[r0][kk] : ((tid4 == 1) ? (uint32_t)smQ_sf[r1][kk] : 0u);
                    uint32_t sfb0 = (tid4 == 0) ? (uint32_t)sm_u.kf.k_sf[k0_sf][kk] : 0u;
                    uint32_t sfb1 = (tid4 == 0) ? (uint32_t)sm_u.kf.k_sf[k1_sf][kk] : 0u;
                    qfp8_mma_m16n8k32(s0, a0, a1, a2, a3, b0_0, b1_0, sfa, sfb0);
                    qfp8_mma_m16n8k32(s1, a0, a1, a2, a3, b0_1, b1_1, sfa, sfb1);
                }
            }
            __syncthreads();

            if (warp_need) {
                sm_u.s0[r0][wd * 16 + tid4 * 2] = s0[0];
                sm_u.s0[r0][wd * 16 + tid4 * 2 + 1] = s0[1];
                sm_u.s0[r1][wd * 16 + tid4 * 2] = s0[2];
                sm_u.s0[r1][wd * 16 + tid4 * 2 + 1] = s0[3];
                sm_u.s0[r0][wd * 16 + 8 + tid4 * 2] = s1[0];
                sm_u.s0[r0][wd * 16 + 8 + tid4 * 2 + 1] = s1[1];
                sm_u.s0[r1][wd * 16 + 8 + tid4 * 2] = s1[2];
                sm_u.s0[r1][wd * 16 + 8 + tid4 * 2 + 1] = s1[3];
            }
            __syncthreads();

            int ks = (lane < n_kv) ? sm_tpos[lane] : -1;
            uint16_t tmsk = (lane < n_kv) ? sm_tmask[lane] : 0u;
            int m_soft = wm * 2 + wd;
            bool m_active = (m_soft < ng) && (!check_mask || ((tile_mask & (1u << m_soft)) != 0u));
            int r_base = m_soft * 8;
            if (m_active) {
                int q_idx = t_blk + m_soft;
                int q_pos = pos0 + q_idx;
                bool ok = (ks >= 0);
                if (ok && check_mask && ((tmsk & (uint16_t)(1u << m_soft)) == 0u)) ok = false;
                if (ok) {
                    if (is_tree) {
                        uint64_t anc = (d_tree_anc != nullptr) ? d_tree_anc[q_idx] : ~0ULL;
                        if (ks >= pos0 && (((anc >> (ks - pos0)) & 1ULL) == 0ULL)) ok = false;
                    } else {
                        if (ks > q_pos) ok = false;
                    }
                }
#pragma unroll
                for (int hl = 0; hl < 8; ++hl) {
                    int r = r_base + hl;
                    float sc = ok ? (sm_u.s0[r][lane] * scale) : -1e30f;
                    if (ok && softcap > 0.0f) sc = softcap * tanhf(sc / softcap);
                    float sc_l2 = ok ? (sc * log2e) : -1e30f;
                    float row_m = qfp8_warp_max(sc_l2);
                    float old_m = smM[r];
                    float new_m = fmaxf(old_m, row_m);
                    bool need = (row_m > -1e29f) && (row_m >= new_m - 24.0f);
                    if (need) {
                        float alpha = (old_m > -1e29f) ? ((new_m > old_m) ? exp2f(old_m - new_m) : 1.0f) : 0.0f;
                        bool keep_k = (ok && sc_l2 >= new_m - 24.0f);
                        uint32_t kmask = __ballot_sync(0xffffffffu, keep_k);
                        if (lane == 0 && kmask) atomicOr(&sm_vneed, kmask);
                        float pv = keep_k ? exp2f(sc_l2 - new_m) : 0.0f;
                        float row_l = qfp8_warp_sum(pv);
                        smP[r][lane] = __float2half(pv);
                        if (lane == 0) {
                            smM[r] = new_m;
                            smL[r] = smL[r] * alpha + row_l;
                            smAlpha[r] = alpha;
                        }
                    } else {
                        smP[r][lane] = __float2half(0.0f);
                        if (lane == 0) smAlpha[r] = 1.0f;
                    }
                }
            } else if (warp_need) {
#pragma unroll
                for (int hl = 0; hl < 8; ++hl) {
                    int r = r_base + hl;
                    smP[r][lane] = __float2half(0.0f);
                    if (lane == 0) smAlpha[r] = 1.0f;
                }
            }
            __syncthreads();

            uint32_t vneed = sm_vneed;
            if (vneed == 0u) continue;

            uint32_t pa0_0 = 0u, pa1_0 = 0u, pa2_0 = 0u, pa3_0 = 0u;
            uint32_t pa0_1 = 0u, pa1_1 = 0u, pa2_1 = 0u, pa3_1 = 0u;
            if (warp_need) {
                float al0 = smAlpha[r0];
                float al1 = smAlpha[r1];
                if (al0 != 1.0f) {
#pragma unroll
                    for (int j = 0; j < 16; ++j) { o[j][0] *= al0; o[j][1] *= al0; }
                }
                if (al1 != 1.0f) {
#pragma unroll
                    for (int j = 0; j < 16; ++j) { o[j][2] *= al1; o[j][3] *= al1; }
                }
                pa0_0 = *reinterpret_cast<const uint32_t*>(&smP[r0][tid4 * 2]);
                pa1_0 = *reinterpret_cast<const uint32_t*>(&smP[r1][tid4 * 2]);
                pa2_0 = *reinterpret_cast<const uint32_t*>(&smP[r0][8 + tid4 * 2]);
                pa3_0 = *reinterpret_cast<const uint32_t*>(&smP[r1][8 + tid4 * 2]);
                pa0_1 = *reinterpret_cast<const uint32_t*>(&smP[r0][16 + tid4 * 2]);
                pa1_1 = *reinterpret_cast<const uint32_t*>(&smP[r1][16 + tid4 * 2]);
                pa2_1 = *reinterpret_cast<const uint32_t*>(&smP[r0][24 + tid4 * 2]);
                pa3_1 = *reinterpret_cast<const uint32_t*>(&smP[r1][24 + tid4 * 2]);
            }
            __syncthreads();
#pragma unroll
            for (int hd = 0; hd < 2; ++hd) {
                int d_off = hd * 128;
                __half (*sm_v)[128] = sm_u.v + hd * 32;
#pragma unroll
                for (int li = tid; li < 32 * 16; li += NTH) {
                    int j = li >> 4, c8 = li & 15, ks_v = (j < n_kv && ((vneed >> j) & 1u)) ? sm_tpos[j] : -1;
                    uint32_t da = static_cast<uint32_t>(__cvta_generic_to_shared(&sm_v[j][(c8 ^ (j & 7)) * 8]));
                    if (ks_v >= 0) {
                        const void* sp = V_cache + (size_t)ks_v * stride_kv + (size_t)kh * 256u + d_off + c8 * 8;
                        asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" :: "r"(da), "l"(sp));
                    } else {
                        *reinterpret_cast<uint4*>(&sm_v[j][(c8 ^ (j & 7)) * 8]) = make_uint4(0u, 0u, 0u, 0u);
                    }
                }
                asm volatile("cp.async.commit_group;\n");
            }
#pragma unroll
            for (int hd = 0; hd < 2; ++hd) {
                __half (*sm_v)[128] = sm_u.v + hd * 32;
                if (hd == 0) asm volatile("cp.async.wait_group 1;\n"); else asm volatile("cp.async.wait_group 0;\n");
                __syncthreads();
                if (warp_need) {
                    int vr0 = lane & 15;
                    int vr1 = 16 + (lane & 15);
#pragma unroll
                    for (int j = 0; j < 8; ++j) {
                        int vc8 = wd * 8 + j;
                        uint32_t sm_a0 = static_cast<uint32_t>(__cvta_generic_to_shared(&sm_v[vr0][(vc8 ^ (vr0 & 7)) * 8])), vb0, vb1;
                        asm volatile("ldmatrix.sync.aligned.x2.trans.m8n8.shared.b16 {%0, %1}, [%2];\n" : "=r"(vb0), "=r"(vb1) : "r"(sm_a0));
                        int oi = hd * 8 + j;
                        asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13};\n"
                            : "=f"(o[oi][0]), "=f"(o[oi][1]), "=f"(o[oi][2]), "=f"(o[oi][3])
                            : "r"(pa0_0), "r"(pa1_0), "r"(pa2_0), "r"(pa3_0), "r"(vb0), "r"(vb1), "f"(o[oi][0]), "f"(o[oi][1]), "f"(o[oi][2]), "f"(o[oi][3]));
                        uint32_t sm_a1 = static_cast<uint32_t>(__cvta_generic_to_shared(&sm_v[vr1][(vc8 ^ (vr1 & 7)) * 8])), vb2, vb3;
                        asm volatile("ldmatrix.sync.aligned.x2.trans.m8n8.shared.b16 {%0, %1}, [%2];\n" : "=r"(vb2), "=r"(vb3) : "r"(sm_a1));
                        asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13};\n"
                            : "=f"(o[oi][0]), "=f"(o[oi][1]), "=f"(o[oi][2]), "=f"(o[oi][3])
                            : "r"(pa0_1), "r"(pa1_1), "r"(pa2_1), "r"(pa3_1), "r"(vb2), "r"(vb3), "f"(o[oi][0]), "f"(o[oi][1]), "f"(o[oi][2]), "f"(o[oi][3]));
                    }
                }
            }
            __syncthreads();
        }
    }

    int m0 = r0 >> 3, hl0 = r0 & 7;
    if (m0 < ng) {
        float inv0 = (smL[r0] > 0.0f) ? (1.0f / smL[r0]) : 0.0f;
        float* dst0 = out + (size_t)(t_blk + m0) * stride_q + (size_t)(kh * 8 + hl0) * 256u;
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            int d0 = wd * 64 + j * 8 + tid4 * 2;
            dst0[d0] = o[j][0] * inv0;
            dst0[d0 + 1] = o[j][1] * inv0;
            dst0[128 + d0] = o[8 + j][0] * inv0;
            dst0[128 + d0 + 1] = o[8 + j][1] * inv0;
        }
    }
    int m1 = r1 >> 3, hl1 = r1 & 7;
    if (m1 < ng) {
        float inv1 = (smL[r1] > 0.0f) ? (1.0f / smL[r1]) : 0.0f;
        float* dst1 = out + (size_t)(t_blk + m1) * stride_q + (size_t)(kh * 8 + hl1) * 256u;
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            int d0 = wd * 64 + j * 8 + tid4 * 2;
            dst1[d0] = o[j][2] * inv1;
            dst1[d0 + 1] = o[j][3] * inv1;
            dst1[128 + d0] = o[8 + j][2] * inv1;
            dst1[128 + d0 + 1] = o[8 + j][3] * inv1;
        }
    }
#endif
}

__global__ void cu_qsa_gqa8_fp8_qg2_dh256_k(
    const float* __restrict__ Q,
    const __half* __restrict__ K_cache,
    const __half* __restrict__ V_cache,
    const uint64_t* __restrict__ d_tree_anc,
    const uint32_t* __restrict__ grp_union,
    const int* __restrict__ grp_union_cnt,
    float* __restrict__ out,
    const int* __restrict__ d_pos0,
    int pos0_imm, int b_cnt, int n_head, int n_head_kv, int max_ctx,
    int kpool, float softcap, int is_tree)
{
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200 && defined(__CUDA_ARCH_SPECIFIC__)
    constexpr int QG = 2;
    constexpr int QR = 16;
    constexpr int NTH = 128;
    int kh = blockIdx.x;
    int grp = (!is_tree && grp_union == nullptr) ? ((gridDim.y - 1) - blockIdx.y) : blockIdx.y;
    int t_blk = grp * QG;
    if (kh >= n_head_kv || t_blk >= b_cnt) return;

    int tid = threadIdx.x;
    int wid = tid >> 5;
    int lane = tid & 31;
    int gid = lane >> 2;
    int tid4 = lane & 3;
    int ng = min(QG, b_cnt - t_blk);
    int pos0 = (d_pos0 != nullptr) ? d_pos0[0] : pos0_imm;
    int max_end_tok = is_tree ? (pos0 + b_cnt) : (pos0 + t_blk + ng);
    if (max_end_tok > max_ctx) max_end_tok = max_ctx;
    const float scale = 0.0625f;
    const float log2e = 1.4426950408889634f;
    size_t stride_q = (size_t)n_head * 256u;
    size_t stride_kv = (size_t)n_head_kv * 256u;

    __shared__ __align__(16) uint8_t smQ[QR][256];
    __shared__ uint8_t smQ_sf[QR][8];
    __shared__ __align__(16) union {
        struct {
            uint8_t k[32][256];
            uint8_t k_sf[32][8];
        } kf;
        __half v[64][128];
        float s0[QR][32];
    } sm_u;
    __shared__ __align__(16) __half smP[QR][32];
    __shared__ float smM[QR];
    __shared__ float smL[QR];
    __shared__ float smAlpha[QR];
    __shared__ int sm_tpos[32];
    __shared__ uint16_t sm_tmask[32];
    __shared__ uint32_t sm_vneed;
    __shared__ uint32_t sm_tile_mask;

    int bk = lane >> 2;
    int ch_l = lane >> 1;
    int sub8 = lane & 1;
    for (int r = wid; r < QR; r += 4) {
        int m = r >> 3;
        int hl = r & 7;
        uint2* dq = reinterpret_cast<uint2*>(&smQ[r][((ch_l ^ (r & 7)) << 4) + (sub8 << 3)]);
        if (m < ng) {
            const float4* qp = reinterpret_cast<const float4*>(
                Q + (size_t)(t_blk + m) * stride_q + (size_t)(kh * 8 + hl) * 256u + lane * 8);
            float4 q0 = qp[0], q1 = qp[1];
            float am = fmaxf(fmaxf(fmaxf(fabsf(q0.x), fabsf(q0.y)), fmaxf(fabsf(q0.z), fabsf(q0.w))),
                             fmaxf(fmaxf(fabsf(q1.x), fabsf(q1.y)), fmaxf(fabsf(q1.z), fabsf(q1.w))));
            am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, 2));
            am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, 1));
            uint8_t sf;
            float inv_sf;
            qfp8_ue8m0_from_amax(am, sf, inv_sf);
            uint32_t p0 = (uint32_t)qfp8_cvt_e4m3x2(q0.x * inv_sf, q0.y * inv_sf)
                        | ((uint32_t)qfp8_cvt_e4m3x2(q0.z * inv_sf, q0.w * inv_sf) << 16);
            uint32_t p1 = (uint32_t)qfp8_cvt_e4m3x2(q1.x * inv_sf, q1.y * inv_sf)
                        | ((uint32_t)qfp8_cvt_e4m3x2(q1.z * inv_sf, q1.w * inv_sf) << 16);
            *dq = make_uint2(p0, p1);
            if ((lane & 3) == 0) smQ_sf[r][bk] = sf;
        } else {
            *dq = make_uint2(0u, 0u);
            if ((lane & 3) == 0) smQ_sf[r][bk] = 127u;
        }
    }
    if (tid < QR) {
        smM[tid] = -1e30f;
        smL[tid] = 0.0f;
        smAlpha[tid] = 1.0f;
    }
    __syncthreads();

    float o[8][4];
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        o[j][0] = 0.0f; o[j][1] = 0.0f; o[j][2] = 0.0f; o[j][3] = 0.0f;
    }

    int ucnt = (grp_union_cnt != nullptr) ? grp_union_cnt[grp] : -1;
    bool use_sparse = (ucnt >= 0);
    int n_iter_end = use_sparse ? ucnt : max_end_tok;
    int step = use_sparse ? (32 / kpool) : 32;
    int tail_beg = is_tree ? ((pos0 / kpool) * kpool) : (((pos0 + t_blk + 1) / kpool) * kpool);
    bool has_tail = (use_sparse && tail_beg < max_end_tok);
    const uint32_t* usrc = (grp_union != nullptr) ? (grp_union + (size_t)grp * 1024u) : nullptr;
    int r0 = gid;
    int r1 = gid + 8;

    for (int pi = 0; pi < (has_tail ? 2 : 1); ++pi) {
        int phase = has_tail ? (1 - pi) : 0;
        int l_beg = (phase == 0) ? 0 : tail_beg;
        int l_end = (phase == 0) ? n_iter_end : max_end_tok;
        int l_step = (phase == 0) ? step : 32;
        bool check_mask = use_sparse;
        for (int idx = l_beg; idx < l_end; idx += l_step) {
            int n_kv;
            if (phase == 0 && use_sparse) {
                int nb = min(l_step, l_end - idx);
                n_kv = nb * kpool;
                if (tid < 32) {
                    int bl = tid / kpool, sb = tid % kpool;
                    uint16_t tm = 0u;
                    if (bl < nb) {
                        uint32_t e = usrc[idx + bl];
                        sm_tpos[tid] = (int)((e >> 8) * (uint32_t)kpool + (uint32_t)sb);
                        tm = (uint16_t)(e & 0x3u);
                    } else {
                        sm_tpos[tid] = -1;
                    }
                    sm_tmask[tid] = tm;
                    uint32_t or_m = tm;
#pragma unroll
                    for (int off = 16; off > 0; off >>= 1) or_m |= __shfl_xor_sync(0xffffffffu, or_m, off);
                    if (tid == 0) sm_tile_mask = or_m;
                }
            } else if (phase == 1) {
                n_kv = min(32, l_end - idx);
                if (tid < 32) {
                    int ks = (tid < n_kv) ? (idx + tid) : -1;
                    sm_tpos[tid] = ks;
                    uint16_t m = 0u;
                    if (is_tree) m = 0x3u;
                    else if (ks >= 0) {
                        for (int g = 0; g < ng; ++g) {
                            int nv_g = (pos0 + t_blk + g + 1) / kpool;
                            if (ks >= nv_g * kpool && ks <= pos0 + t_blk + g) m |= (uint16_t)(1u << g);
                        }
                    }
                    sm_tmask[tid] = m;
                    uint32_t or_m = m;
#pragma unroll
                    for (int off = 16; off > 0; off >>= 1) or_m |= __shfl_xor_sync(0xffffffffu, or_m, off);
                    if (tid == 0) sm_tile_mask = or_m;
                }
            } else {
                n_kv = min(32, l_end - idx);
                if (tid < 32) {
                    sm_tpos[tid] = (tid < n_kv) ? (idx + tid) : -1;
                    if (tid == 0) sm_tile_mask = 0x3u;
                }
            }
            if (tid == 0) sm_vneed = 0u;
            __syncthreads();

            uint32_t tile_mask = sm_tile_mask;
            if (check_mask && tile_mask == 0u) continue;

#pragma unroll
            for (int j = wid; j < 32; j += 4) {
                int ks = (j < n_kv) ? sm_tpos[j] : -1;
                uint2* dk = reinterpret_cast<uint2*>(&sm_u.kf.k[j][((ch_l ^ (j & 7)) << 4) + (sub8 << 3)]);
                if (ks >= 0) {
                    uint4 kv = *reinterpret_cast<const uint4*>(K_cache + (size_t)ks * stride_kv + (size_t)kh * 256u + lane * 8);
                    const __half2* kh2 = reinterpret_cast<const __half2*>(&kv);
                    float2 f0 = __half22float2(kh2[0]);
                    float2 f1 = __half22float2(kh2[1]);
                    float2 f2 = __half22float2(kh2[2]);
                    float2 f3 = __half22float2(kh2[3]);
                    float am = fmaxf(fmaxf(fmaxf(fabsf(f0.x), fabsf(f0.y)), fmaxf(fabsf(f1.x), fabsf(f1.y))),
                                     fmaxf(fmaxf(fabsf(f2.x), fabsf(f2.y)), fmaxf(fabsf(f3.x), fabsf(f3.y))));
                    am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, 2));
                    am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, 1));
                    uint8_t sf;
                    float inv_sf;
                    qfp8_ue8m0_from_amax(am, sf, inv_sf);
                    uint32_t p0 = (uint32_t)qfp8_cvt_e4m3x2(f0.x * inv_sf, f0.y * inv_sf)
                                | ((uint32_t)qfp8_cvt_e4m3x2(f1.x * inv_sf, f1.y * inv_sf) << 16);
                    uint32_t p1 = (uint32_t)qfp8_cvt_e4m3x2(f2.x * inv_sf, f2.y * inv_sf)
                                | ((uint32_t)qfp8_cvt_e4m3x2(f3.x * inv_sf, f3.y * inv_sf) << 16);
                    *dk = make_uint2(p0, p1);
                    if ((lane & 3) == 0) sm_u.kf.k_sf[j][bk] = sf;
                } else {
                    *dk = make_uint2(0u, 0u);
                    if ((lane & 3) == 0) sm_u.kf.k_sf[j][bk] = 127u;
                }
            }
            __syncthreads();

            float s0[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            int qr = lane & 15;
            int kr = wid * 8 + (lane & 7);
            int k_sf_idx = wid * 8 + gid;
#pragma unroll
            for (int kk = 0; kk < 8; ++kk) {
                int qch = kk * 2 + (lane >> 4);
                uint32_t qa_addr = static_cast<uint32_t>(__cvta_generic_to_shared(&smQ[qr][(qch ^ (qr & 7)) << 4]));
                uint32_t a0, a1, a2, a3;
                asm volatile("ldmatrix.sync.aligned.x4.m8n8.shared.b16 {%0, %1, %2, %3}, [%4];\n" : "=r"(a0), "=r"(a1), "=r"(a2), "=r"(a3) : "r"(qa_addr));
                int kch = kk * 2 + ((lane >> 3) & 1);
                uint32_t kb_addr = static_cast<uint32_t>(__cvta_generic_to_shared(&sm_u.kf.k[kr][(kch ^ (kr & 7)) << 4]));
                uint32_t b0, b1;
                asm volatile("ldmatrix.sync.aligned.x2.m8n8.shared.b16 {%0, %1}, [%2];\n" : "=r"(b0), "=r"(b1) : "r"(kb_addr));
                uint32_t sfa = (tid4 == 0) ? (uint32_t)smQ_sf[r0][kk] : ((tid4 == 1) ? (uint32_t)smQ_sf[r1][kk] : 0u);
                uint32_t sfb = (tid4 == 0) ? (uint32_t)sm_u.kf.k_sf[k_sf_idx][kk] : 0u;
                qfp8_mma_m16n8k32(s0, a0, a1, a2, a3, b0, b1, sfa, sfb);
            }
            __syncthreads();

            sm_u.s0[r0][wid * 8 + tid4 * 2] = s0[0];
            sm_u.s0[r0][wid * 8 + tid4 * 2 + 1] = s0[1];
            sm_u.s0[r1][wid * 8 + tid4 * 2] = s0[2];
            sm_u.s0[r1][wid * 8 + tid4 * 2 + 1] = s0[3];
            __syncthreads();

            int ks = (lane < n_kv) ? sm_tpos[lane] : -1;
            uint16_t tmsk = (lane < n_kv) ? sm_tmask[lane] : 0u;
            int m_soft = wid >> 1;
            int hl_base = (wid & 1) * 4;
            bool m_active = (m_soft < ng) && (!check_mask || ((tile_mask & (1u << m_soft)) != 0u));
            int r_base = m_soft * 8 + hl_base;
            if (m_active) {
                int q_idx = t_blk + m_soft;
                int q_pos = pos0 + q_idx;
                bool ok = (ks >= 0);
                if (ok && check_mask && ((tmsk & (uint16_t)(1u << m_soft)) == 0u)) ok = false;
                if (ok) {
                    if (is_tree) {
                        uint64_t anc = (d_tree_anc != nullptr) ? d_tree_anc[q_idx] : ~0ULL;
                        if (ks >= pos0 && (((anc >> (ks - pos0)) & 1ULL) == 0ULL)) ok = false;
                    } else {
                        if (ks > q_pos) ok = false;
                    }
                }
#pragma unroll
                for (int hi = 0; hi < 4; ++hi) {
                    int r = r_base + hi;
                    float sc = ok ? (sm_u.s0[r][lane] * scale) : -1e30f;
                    if (ok && softcap > 0.0f) sc = softcap * tanhf(sc / softcap);
                    float sc_l2 = ok ? (sc * log2e) : -1e30f;
                    float row_m = qfp8_warp_max(sc_l2);
                    float old_m = smM[r];
                    float new_m = fmaxf(old_m, row_m);
                    bool need = (row_m > -1e29f) && (row_m >= new_m - 24.0f);
                    if (need) {
                        float alpha = (old_m > -1e29f) ? ((new_m > old_m) ? exp2f(old_m - new_m) : 1.0f) : 0.0f;
                        bool keep_k = (ok && sc_l2 >= new_m - 24.0f);
                        uint32_t kmask = __ballot_sync(0xffffffffu, keep_k);
                        if (lane == 0 && kmask) atomicOr(&sm_vneed, kmask);
                        float pv = keep_k ? exp2f(sc_l2 - new_m) : 0.0f;
                        float row_l = qfp8_warp_sum(pv);
                        smP[r][lane] = __float2half(pv);
                        if (lane == 0) {
                            smM[r] = new_m;
                            smL[r] = smL[r] * alpha + row_l;
                            smAlpha[r] = alpha;
                        }
                    } else {
                        smP[r][lane] = __float2half(0.0f);
                        if (lane == 0) smAlpha[r] = 1.0f;
                    }
                }
            } else {
#pragma unroll
                for (int hi = 0; hi < 4; ++hi) {
                    int r = r_base + hi;
                    smP[r][lane] = __float2half(0.0f);
                    if (lane == 0) smAlpha[r] = 1.0f;
                }
            }
            __syncthreads();

            uint32_t vneed = sm_vneed;
            if (vneed == 0u) continue;

            float al0 = smAlpha[r0];
            float al1 = smAlpha[r1];
            if (al0 != 1.0f) {
#pragma unroll
                for (int j = 0; j < 8; ++j) { o[j][0] *= al0; o[j][1] *= al0; }
            }
            if (al1 != 1.0f) {
#pragma unroll
                for (int j = 0; j < 8; ++j) { o[j][2] *= al1; o[j][3] *= al1; }
            }
            uint32_t pa0_0 = *reinterpret_cast<const uint32_t*>(&smP[r0][tid4 * 2]);
            uint32_t pa1_0 = *reinterpret_cast<const uint32_t*>(&smP[r1][tid4 * 2]);
            uint32_t pa2_0 = *reinterpret_cast<const uint32_t*>(&smP[r0][8 + tid4 * 2]);
            uint32_t pa3_0 = *reinterpret_cast<const uint32_t*>(&smP[r1][8 + tid4 * 2]);
            uint32_t pa0_1 = *reinterpret_cast<const uint32_t*>(&smP[r0][16 + tid4 * 2]);
            uint32_t pa1_1 = *reinterpret_cast<const uint32_t*>(&smP[r1][16 + tid4 * 2]);
            uint32_t pa2_1 = *reinterpret_cast<const uint32_t*>(&smP[r0][24 + tid4 * 2]);
            uint32_t pa3_1 = *reinterpret_cast<const uint32_t*>(&smP[r1][24 + tid4 * 2]);
            __syncthreads();

#pragma unroll
            for (int hd = 0; hd < 2; ++hd) {
                int d_off = hd * 128;
                __half (*sm_v)[128] = sm_u.v + hd * 32;
#pragma unroll
                for (int li = tid; li < 32 * 16; li += NTH) {
                    int j = li >> 4, c8 = li & 15, ks_v = (j < n_kv && ((vneed >> j) & 1u)) ? sm_tpos[j] : -1;
                    uint32_t da = static_cast<uint32_t>(__cvta_generic_to_shared(&sm_v[j][(c8 ^ (j & 7)) * 8]));
                    if (ks_v >= 0) {
                        const void* sp = V_cache + (size_t)ks_v * stride_kv + (size_t)kh * 256u + d_off + c8 * 8;
                        asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" :: "r"(da), "l"(sp));
                    } else {
                        *reinterpret_cast<uint4*>(&sm_v[j][(c8 ^ (j & 7)) * 8]) = make_uint4(0u, 0u, 0u, 0u);
                    }
                }
            }
            asm volatile("cp.async.commit_group;\n");
            asm volatile("cp.async.wait_group 0;\n");
            __syncthreads();

            __half (*sm_v)[128] = sm_u.v + (wid >> 1) * 32;
            int vr0 = lane & 15;
            int vr1 = 16 + (lane & 15);
            int wd_sub = wid & 1;
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                int vc8 = wd_sub * 8 + j;
                uint32_t sm_a0 = static_cast<uint32_t>(__cvta_generic_to_shared(&sm_v[vr0][(vc8 ^ (vr0 & 7)) * 8])), vb0, vb1;
                asm volatile("ldmatrix.sync.aligned.x2.trans.m8n8.shared.b16 {%0, %1}, [%2];\n" : "=r"(vb0), "=r"(vb1) : "r"(sm_a0));
                asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13};\n"
                    : "=f"(o[j][0]), "=f"(o[j][1]), "=f"(o[j][2]), "=f"(o[j][3])
                    : "r"(pa0_0), "r"(pa1_0), "r"(pa2_0), "r"(pa3_0), "r"(vb0), "r"(vb1), "f"(o[j][0]), "f"(o[j][1]), "f"(o[j][2]), "f"(o[j][3]));
                uint32_t sm_a1 = static_cast<uint32_t>(__cvta_generic_to_shared(&sm_v[vr1][(vc8 ^ (vr1 & 7)) * 8])), vb2, vb3;
                asm volatile("ldmatrix.sync.aligned.x2.trans.m8n8.shared.b16 {%0, %1}, [%2];\n" : "=r"(vb2), "=r"(vb3) : "r"(sm_a1));
                asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13};\n"
                    : "=f"(o[j][0]), "=f"(o[j][1]), "=f"(o[j][2]), "=f"(o[j][3])
                    : "r"(pa0_1), "r"(pa1_1), "r"(pa2_1), "r"(pa3_1), "r"(vb2), "r"(vb3), "f"(o[j][0]), "f"(o[j][1]), "f"(o[j][2]), "f"(o[j][3]));
            }
            __syncthreads();
        }
    }

    int d_base = wid * 64;
    if (0 < ng) {
        float inv0 = (smL[r0] > 0.0f) ? (1.0f / smL[r0]) : 0.0f;
        float* dst0 = out + (size_t)t_blk * stride_q + (size_t)(kh * 8 + gid) * 256u;
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            int d0 = d_base + j * 8 + tid4 * 2;
            dst0[d0] = o[j][0] * inv0;
            dst0[d0 + 1] = o[j][1] * inv0;
        }
    }
    if (1 < ng) {
        float inv1 = (smL[r1] > 0.0f) ? (1.0f / smL[r1]) : 0.0f;
        float* dst1 = out + (size_t)(t_blk + 1) * stride_q + (size_t)(kh * 8 + gid) * 256u;
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            int d0 = d_base + j * 8 + tid4 * 2;
            dst1[d0] = o[j][2] * inv1;
            dst1[d0 + 1] = o[j][3] * inv1;
        }
    }
#endif
}

static bool qfp8_enabled() {
    static int cached = -1;
    if (cached < 0) {
        const char* ev = getenv("RAD_CUDA_QSA_FP8");
        if (ev && ev[0]) {
            cached = (ev[0] == '0') ? 0 : 1;
        } else {
            int dev = 0, maj = 0;
            if (cudaGetDevice(&dev) == cudaSuccess &&
                cudaDeviceGetAttribute(&maj, cudaDevAttrComputeCapabilityMajor, dev) == cudaSuccess &&
                maj >= 12) {
                cached = 1;
            } else {
                cached = 0;
            }
        }
    }
    return cached != 0;
}

}

extern "C" {

int rad_cuda_qsa_gqa8_fp8_dh256(
    void* s_v, const float* q, const __half* kc, const __half* vc,
    const uint64_t* d_tree_anc, const int* top_blocks, const int* n_sel,
    uint32_t* grp_union, int* grp_union_cnt,
    float* out, const int* d_pos0, int pos0_imm, int b, int n_head, int n_head_kv,
    int max_ctx, int kpool, int top_k_blocks, float softcap, int is_tree)
{
    if (!qfp8_enabled() || n_head_kv <= 0 || n_head != n_head_kv * 8 || b < 32 || (32 % kpool) != 0) return 1;
    cudaStream_t s = (cudaStream_t)s_v;
    int n_grps = (b + 7) / 8;
    const uint32_t* u_ptr = nullptr;
    const int* ucnt_ptr = nullptr;
    if (top_blocks != nullptr && n_sel != nullptr && grp_union != nullptr && grp_union_cnt != nullptr && top_k_blocks <= 512) {
        cu_qsa_group_union8_sorted_k<<<dim3(n_grps), dim3(256), 0, s>>>(
            top_blocks, n_sel, grp_union, grp_union_cnt, b, top_k_blocks);
        u_ptr = grp_union;
        ucnt_ptr = grp_union_cnt;
    }
    cu_qsa_gqa8_fp8_dh256_k<<<dim3(n_head_kv, n_grps), dim3(256), 0, s>>>(
        q, kc, vc, d_tree_anc, u_ptr, ucnt_ptr, out,
        d_pos0, pos0_imm, b, n_head, n_head_kv, max_ctx, kpool, softcap, is_tree);
    return 0;
}

int rad_cuda_qsa_gqa8_fp8_qg2_dh256(
    void* s_v, const float* q, const __half* kc, const __half* vc,
    const uint64_t* d_tree_anc, const uint32_t* grp_union, const int* grp_union_cnt,
    float* out, const int* d_pos0, int pos0_imm, int b, int n_head, int n_head_kv,
    int max_ctx, int kpool, float softcap, int is_tree)
{
    if (!qfp8_enabled() || n_head_kv <= 0 || n_head != n_head_kv * 8 || b < 32 || (32 % kpool) != 0) return 1;
    cudaStream_t s = (cudaStream_t)s_v;
    int n_grps = (b + 1) / 2;
    cu_qsa_gqa8_fp8_qg2_dh256_k<<<dim3(n_head_kv, n_grps), dim3(128), 0, s>>>(
        q, kc, vc, d_tree_anc, grp_union, grp_union_cnt, out,
        d_pos0, pos0_imm, b, n_head, n_head_kv, max_ctx, kpool, softcap, is_tree);
    return 0;
}

}
