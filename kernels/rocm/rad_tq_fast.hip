#include "rad_wmma_common.cuh"
#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>
#include <stdint.h>
#include <math.h>

static constexpr float TQF_LOG2E = 1.4426950408889634f;

static __device__ __forceinline__ float tqf_sign(int d, uint32_t seed) {
    uint32_t h = (uint32_t)d * 0x9e3779b1u ^ seed;
    h ^= h >> 16;
    h *= 0x85ebca6bu;
    h ^= h >> 13;
    return (h & 1u) ? 1.0f : -1.0f;
}

static __device__ __forceinline__ void tqf_fwht_warp8(float v[8], int lane, float inv_sqrt_d) {
#pragma unroll
    for (int i = 0; i < 8; i += 2) {
        float a = v[i], b = v[i + 1];
        v[i] = a + b;
        v[i + 1] = a - b;
    }
#pragma unroll
    for (int i = 0; i < 8; i += 4) {
        float a0 = v[i], b0 = v[i + 2];
        float a1 = v[i + 1], b1 = v[i + 3];
        v[i] = a0 + b0; v[i + 2] = a0 - b0;
        v[i + 1] = a1 + b1; v[i + 3] = a1 - b1;
    }
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        float a = v[i], b = v[i + 4];
        v[i] = a + b; v[i + 4] = a - b;
    }
#pragma unroll
    for (int off = 1; off <= 16; off <<= 1) {
        int hi = lane & off;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            float o = __shfl_xor(v[i], off, 32);
            v[i] = hi ? (o - v[i]) : (v[i] + o);
        }
    }
#pragma unroll
    for (int i = 0; i < 8; ++i) v[i] *= inv_sqrt_d;
}

static __device__ __forceinline__ float tqf3_decode(uint32_t w0, uint32_t w1, uint32_t w2, uint32_t lmask) {
    bool s = (w2 & lmask) != 0u;
    bool b0 = ((w0 & lmask) != 0u) ^ (!s);
    bool b1 = ((w1 & lmask) != 0u) ^ (!s);
    float mag = b1 ? (b0 ? 2.15194f : 1.34391f) : (b0 ? 0.75601f : 0.24509f);
    return s ? mag : -mag;
}

static __device__ __constant__ float TQF4_C[16] = {
    -2.73259f, -2.06902f, -1.61805f, -1.25615f,
    -0.94234f, -0.65676f, -0.38805f, -0.12840f,
     0.12840f,  0.38805f,  0.65676f,  0.94234f,
     1.25615f,  1.61805f,  2.06902f,  2.73259f
};

static __device__ __forceinline__ float tqf4_decode(uint32_t w0, uint32_t w1, uint32_t w2, uint32_t w3, uint32_t lmask) {
    int idx = ((w0 & lmask) ? 1 : 0) | ((w1 & lmask) ? 2 : 0) | ((w2 & lmask) ? 4 : 0) | ((w3 & lmask) ? 8 : 0);
    return TQF4_C[idx];
}

static __device__ __forceinline__ void tqf_split_params(
    int start_all, int end_all, int n_splits, int& s_base, int& chunk, int& eff_splits
) {
    int span = end_all - start_all;
    if (span <= 0) {
        s_base = start_all;
        chunk = 64;
        eff_splits = 1;
        return;
    }
    int b64 = start_all & ~63;
    if (n_splits >= 16 && end_all - b64 <= 1024) {
        s_base = b64;
        chunk = 64;
        int es = (end_all - b64 + 63) >> 6;
        eff_splits = (es > n_splits) ? n_splits : ((es < 1) ? 1 : es);
        return;
    }
    int b128 = start_all & ~127;
    if (n_splits >= 16 && end_all - b128 <= 2048) {
        s_base = b128;
        chunk = 128;
        int es = (end_all - b128 + 127) >> 7;
        eff_splits = (es > n_splits) ? n_splits : ((es < 1) ? 1 : es);
        return;
    }
    int b256 = start_all & ~255;
    if (n_splits >= 16 && end_all - b256 <= 4096) {
        s_base = b256;
        chunk = 256;
        int es = (end_all - b256 + 255) >> 8;
        eff_splits = (es > n_splits) ? n_splits : ((es < 1) ? 1 : es);
        return;
    }
    int es = (span >= 8192) ? n_splits
        : (span >= 2048 ? 32 : (span >= 512 ? 16 : (span >= 128 ? 8 : 4)));
    if (es > n_splits) es = n_splits;
    if (es < 1) es = 1;
    s_base = start_all;
    eff_splits = es;
    chunk = (span + es - 1) / es;
}

template <int BITS>
__launch_bounds__(128, 3)
__global__ void rad_rocm_gqa_decode_tq_wmma128_dh256_k(
    const float* __restrict__ q,
    const uint32_t* __restrict__ k_tq,
    const uint32_t* __restrict__ v_tq,
    float* __restrict__ sk_m,
    float* __restrict__ sk_l,
    float* __restrict__ sk_o,
    int pos0, const int* __restrict__ d_pos0, int b_cnt, int n_head, int n_head_kv,
    int swa_window, float softcap, int n_splits
) {
    if (d_pos0 != nullptr) pos0 = d_pos0[0];
    int kh = blockIdx.x;
    int sp = blockIdx.z;
    int gqa = n_head / n_head_kv;
    int total_q = gqa * b_cnt;
    int tid = threadIdx.x;
    int wid = tid >> 5;
    int lane = tid & 31;
    int col = lane & 15;
    int half = lane >> 4;
    int qi = blockIdx.y * 16 + col;
    bool vq = (kh < n_head_kv && qi < total_q);
    int t_q = vq ? (qi / gqa) : 0;
    int h_q = vq ? (kh * gqa + (qi % gqa)) : 0;

    int end_all = pos0 + b_cnt;
    int start_all = (swa_window > 0 && end_all > swa_window) ? (end_all - swa_window) : 0;
    int s_base, chunk, eff_splits;
    tqf_split_params(start_all, end_all, n_splits, s_base, chunk, eff_splits);
    if (sp >= eff_splits) return;
    int s_beg = s_base + sp * chunk;
    int s_end = min(end_all, s_beg + chunk);

    if (s_beg >= s_end) {
        if (vq && wid == 0 && half == 0) {
            size_t sidx = ((size_t)t_q * n_head + h_q) * (size_t)n_splits + (size_t)sp;
            sk_m[sidx] = -1e30f;
            sk_l[sidx] = 0.0f;
        }
        return;
    }

    int q_end = pos0 + t_q + 1;
    int q_start = (swa_window > 0 && q_end > swa_window) ? (q_end - swa_window) : 0;
    const float inv_sqrt_d = 0.0625f;
    float q_scale = inv_sqrt_d * (softcap > 0.0f ? 1.0f : TQF_LOG2E);
    uint32_t lmask = 1u << lane;

    __shared__ union {
        struct {
            _Float16 km[16][264];
            _Float16 kr[16][264];
        } k2;
        _Float16 vt[256][24];
    } sm_kv;
    __shared__ float sm_s[4][16][18];
    __shared__ uint32_t sm_vneed;

    int q_p0 = blockIdx.y * 16;
    for (int sub = 0; sub < 4; ++sub) {
        int u = wid + sub * 4;
        int qiu = q_p0 + u;
        if (qiu < total_q) {
            int tu = qiu / gqa;
            int hu = kh * gqa + (qiu % gqa);
            const float4* q4 = reinterpret_cast<const float4*>(q + ((size_t)tu * n_head + hu) * 256u + lane * 8);
            float4 qa = q4[0], qb = q4[1];
            float qin[8] = {qa.x, qa.y, qa.z, qa.w, qb.x, qb.y, qb.z, qb.w};
            float q1[8];
#pragma unroll
            for (int i = 0; i < 8; ++i) q1[i] = qin[i] * q_scale * tqf_sign(lane * 8 + i, 0x51a7c3d9u);
            tqf_fwht_warp8(q1, lane, inv_sqrt_d);
            wmma_h8_v h1;
#pragma unroll
            for (int i = 0; i < 8; ++i) h1[i] = (_Float16)q1[i];
            *reinterpret_cast<uint4*>(&sm_kv.k2.km[u][lane * 8]) = *reinterpret_cast<const uint4*>(&h1);
            float q2[8];
#pragma unroll
            for (int i = 0; i < 8; ++i) q2[i] = (float)h1[i] * tqf_sign(lane * 8 + i, 0xa3f19b27u);
            tqf_fwht_warp8(q2, lane, inv_sqrt_d);
            wmma_h8_v h2;
#pragma unroll
            for (int i = 0; i < 8; ++i) h2[i] = (_Float16)q2[i];
            *reinterpret_cast<uint4*>(&sm_kv.k2.kr[u][lane * 8]) = *reinterpret_cast<const uint4*>(&h2);
        } else {
            *reinterpret_cast<uint4*>(&sm_kv.k2.km[u][lane * 8]) = make_uint4(0u, 0u, 0u, 0u);
            *reinterpret_cast<uint4*>(&sm_kv.k2.kr[u][lane * 8]) = make_uint4(0u, 0u, 0u, 0u);
        }
    }
    __syncthreads();

    wmma_h8_v q1_reg[4], q2_reg[4];
    int d_off = wid * 64;
#pragma unroll
    for (int db = 0; db < 4; ++db) {
        int dbase = d_off + db * 16 + half * 8;
        uint4 v1 = *reinterpret_cast<const uint4*>(&sm_kv.k2.km[col][dbase]);
        uint4 v2 = *reinterpret_cast<const uint4*>(&sm_kv.k2.kr[col][dbase]);
        q1_reg[db] = *reinterpret_cast<const wmma_h8_v*>(&v1);
        q2_reg[db] = *reinterpret_cast<const wmma_h8_v*>(&v2);
    }
    __syncthreads();

    constexpr int KW = 1 + 8 * (BITS + 1);
    constexpr int VW = 1 + 8 * BITS;
    float m_q = -1e30f, l_q = 0.0f;
    wmma_f8_v o_acc[4];
#pragma unroll
    for (int db = 0; db < 4; ++db) o_acc[db] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};

    for (int k_base = s_beg; k_base < s_end; k_base += 16) {
        int n_kv = min(16, s_end - k_base);
#pragma unroll
        for (int sub = 0; sub < 4; ++sub) {
            int tk = wid + sub * 4;
            if (tk < n_kv) {
                int ks = k_base + tk;
                const uint32_t* kp = k_tq + ((size_t)ks * n_head_kv + kh) * (size_t)KW;
                uint32_t raw0 = (lane < KW) ? kp[lane] : 0u;
                uint32_t raw1 = (lane + 32 < KW) ? kp[lane + 32] : 0u;
                uint32_t kh_u = __shfl(raw0, 0, 32);
                __half2 kh2 = *reinterpret_cast<const __half2*>(&kh_u);
                float sk = __half2float(__low2half(kh2));
                float sr = __half2float(__high2half(kh2));
                _Float16 sr_p = (_Float16)sr;
                _Float16 sr_n = (_Float16)(-sr);
                wmma_h8_v hm, hr;
                if constexpr (BITS == 3) {
#pragma unroll
                    for (int i = 0; i < 8; ++i) {
                        int b0 = 1 + i * 3;
                        uint32_t w0 = __shfl(raw0, b0, 32);
                        uint32_t w1 = __shfl(raw0, b0 + 1, 32);
                        uint32_t w2 = __shfl(raw0, b0 + 2, 32);
                        hm[i] = (_Float16)(sk * tqf3_decode(w0, w1, w2, lmask));
                        int ridx = 25 + i;
                        uint32_t rw = (ridx < 32) ? __shfl(raw0, ridx, 32) : __shfl(raw1, ridx - 32, 32);
                        hr[i] = (rw & lmask) ? sr_p : sr_n;
                    }
                } else {
#pragma unroll
                    for (int i = 0; i < 8; ++i) {
                        int b0 = 1 + i * 4;
                        uint32_t w0 = (b0 < 32) ? __shfl(raw0, b0, 32) : __shfl(raw1, b0 - 32, 32);
                        uint32_t w1 = (b0 + 1 < 32) ? __shfl(raw0, b0 + 1, 32) : __shfl(raw1, b0 - 31, 32);
                        uint32_t w2 = (b0 + 2 < 32) ? __shfl(raw0, b0 + 2, 32) : __shfl(raw1, b0 - 30, 32);
                        uint32_t w3 = (b0 + 3 < 32) ? __shfl(raw0, b0 + 3, 32) : __shfl(raw1, b0 - 29, 32);
                        hm[i] = (_Float16)(sk * tqf4_decode(w0, w1, w2, w3, lmask));
                        uint32_t rw = __shfl(raw1, 1 + i, 32);
                        hr[i] = (rw & lmask) ? sr_p : sr_n;
                    }
                }
                *reinterpret_cast<uint4*>(&sm_kv.k2.km[tk][lane * 8]) = *reinterpret_cast<const uint4*>(&hm);
                *reinterpret_cast<uint4*>(&sm_kv.k2.kr[tk][lane * 8]) = *reinterpret_cast<const uint4*>(&hr);
            } else {
                *reinterpret_cast<uint4*>(&sm_kv.k2.km[tk][lane * 8]) = make_uint4(0u, 0u, 0u, 0u);
                *reinterpret_cast<uint4*>(&sm_kv.k2.kr[tk][lane * 8]) = make_uint4(0u, 0u, 0u, 0u);
            }
        }
        __syncthreads();

        wmma_f8_v s_v = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
#pragma unroll
        for (int db = 0; db < 4; ++db) {
            int dbase = d_off + db * 16 + half * 8;
            uint4 vm = *reinterpret_cast<const uint4*>(&sm_kv.k2.km[col][dbase]);
            uint4 vr = *reinterpret_cast<const uint4*>(&sm_kv.k2.kr[col][dbase]);
            s_v = rad_wmma_f32_16x16x16_f16(*reinterpret_cast<const wmma_h8_v*>(&vm), q1_reg[db], s_v);
            s_v = rad_wmma_f32_16x16x16_f16(*reinterpret_cast<const wmma_h8_v*>(&vr), q2_reg[db], s_v);
        }
#pragma unroll
        for (int i = 0; i < 8; ++i) sm_s[wid][col][half * 8 + i] = s_v[i];
        __syncthreads();

        float sc_arr[8];
        float local_max = -1e30f;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            int tk = half * 8 + i;
            int ks = k_base + tk;
            bool ok = vq && (tk < n_kv) && (ks >= q_start) && (ks < q_end);
            float sc = ok ? ((sm_s[0][col][tk] + sm_s[1][col][tk]) + (sm_s[2][col][tk] + sm_s[3][col][tk])) : -1e30f;
            if (ok && softcap > 0.0f) sc = softcap * tanhf(sc / softcap) * TQF_LOG2E;
            sc_arr[i] = sc;
            local_max = fmaxf(local_max, sc);
        }
        float tile_max = fmaxf(local_max, __shfl_xor(local_max, 16, 32));
        float m_new = fmaxf(m_q, tile_max);
        uint32_t tmask = 0u;
        if (vq && tile_max > -1e29f && tile_max >= m_new - 18.0f) {
            float thr = m_new - 18.0f;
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
                    int ks = k_base + tk;
                    const uint32_t* vp = v_tq + ((size_t)ks * n_head_kv + kh) * (size_t)VW;
                    uint32_t vr0 = (lane < VW) ? vp[lane] : 0u;
                    uint32_t vr1 = (lane + 32 < VW) ? vp[lane + 32] : 0u;
                    uint32_t vh_u = __shfl(vr0, 0, 32);
                    float sv = __half2float(__low2half(*reinterpret_cast<const __half2*>(&vh_u)));
                    if constexpr (BITS == 3) {
#pragma unroll
                        for (int i = 0; i < 8; ++i) {
                            int b0 = 1 + i * 3;
                            uint32_t w0 = __shfl(vr0, b0, 32);
                            uint32_t w1 = __shfl(vr0, b0 + 1, 32);
                            uint32_t w2 = __shfl(vr0, b0 + 2, 32);
                            sm_kv.vt[lane * 8 + i][tk] = (_Float16)(sv * tqf3_decode(w0, w1, w2, lmask));
                        }
                    } else {
#pragma unroll
                        for (int i = 0; i < 8; ++i) {
                            int b0 = 1 + i * 4;
                            uint32_t w0 = (b0 < 32) ? __shfl(vr0, b0, 32) : __shfl(vr1, b0 - 32, 32);
                            uint32_t w1 = (b0 + 1 < 32) ? __shfl(vr0, b0 + 1, 32) : __shfl(vr1, b0 - 31, 32);
                            uint32_t w2 = (b0 + 2 < 32) ? __shfl(vr0, b0 + 2, 32) : __shfl(vr1, b0 - 30, 32);
                            uint32_t w3 = (b0 + 3 < 32) ? __shfl(vr0, b0 + 3, 32) : __shfl(vr1, b0 - 29, 32);
                            sm_kv.vt[lane * 8 + i][tk] = (_Float16)(sv * tqf4_decode(w0, w1, w2, w3, lmask));
                        }
                    }
                } else {
#pragma unroll
                    for (int i = 0; i < 8; ++i) sm_kv.vt[lane * 8 + i][tk] = (_Float16)0.0f;
                }
            }
            __syncthreads();

            bool need_rescale = (m_q > -1e29f && m_new > m_q);
            float alpha = (m_q > -1e29f) ? (need_rescale ? exp2f(m_q - m_new) : 1.0f) : 0.0f;
            wmma_h8_v p_reg;
            float local_sum = 0.0f;
            float p_thr = m_new - 18.0f;
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                int tk = half * 8 + i;
                float p = (((vneed >> tk) & 1u) && sc_arr[i] >= p_thr && sc_arr[i] > -1e20f) ? exp2f(sc_arr[i] - m_new) : 0.0f;
                p_reg[i] = (_Float16)p;
                local_sum += p;
            }
            l_q = l_q * alpha + local_sum + __shfl_xor(local_sum, 16, 32);
            m_q = m_new;
            if (alpha != 1.0f) {
#pragma unroll
                for (int db = 0; db < 4; ++db) o_acc[db] *= alpha;
            }
#pragma unroll
            for (int db = 0; db < 4; ++db) {
                int d_row = d_off + db * 16 + col;
                uint4 vv = *reinterpret_cast<const uint4*>(&sm_kv.vt[d_row][half * 8]);
                o_acc[db] = rad_wmma_f32_16x16x16_f16(*reinterpret_cast<const wmma_h8_v*>(&vv), p_reg, o_acc[db]);
            }
            __syncthreads();
        } else {
            __syncthreads();
        }
    }

    if (vq) {
        size_t sidx = ((size_t)t_q * n_head + h_q) * (size_t)n_splits + (size_t)sp;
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

struct TqfMultiPtrs16 {
    const uint32_t* p[16];
};

template <int BITS>
__launch_bounds__(128, 3)
__global__ void rad_rocm_gqa_decode_tq_multi_wmma128_dh256_k(
    const float* __restrict__ q,
    TqfMultiPtrs16 k_ptrs,
    TqfMultiPtrs16 v_ptrs,
    const int* __restrict__ d_kv_pos,
    float* __restrict__ sk_m,
    float* __restrict__ sk_l,
    float* __restrict__ sk_o,
    int b_cnt, int n_head, int n_head_kv,
    int swa_window, float softcap, int n_splits
) {
    int kh = blockIdx.x;
    int u = blockIdx.y;
    int sp = blockIdx.z;
    int gqa = n_head / n_head_kv;
    int tid = threadIdx.x;
    int wid = tid >> 5;
    int lane = tid & 31;
    int col = lane & 15;
    int half = lane >> 4;
    bool vq = (kh < n_head_kv && u < b_cnt && col < gqa);
    int h_q = vq ? (kh * gqa + col) : 0;

    int end_all = d_kv_pos[u] + 1;
    int start_all = (swa_window > 0 && end_all > swa_window) ? (end_all - swa_window) : 0;
    int s_base, chunk, eff_splits;
    tqf_split_params(start_all, end_all, n_splits, s_base, chunk, eff_splits);
    if (sp >= eff_splits) {
        if (vq && wid == 0 && half == 0) {
            size_t sidx = ((size_t)u * n_head + h_q) * (size_t)n_splits + (size_t)sp;
            sk_m[sidx] = -1e30f;
            sk_l[sidx] = 0.0f;
        }
        return;
    }
    int s_beg = s_base + sp * chunk;
    int s_end = min(end_all, s_beg + chunk);
    if (s_beg >= s_end) {
        if (vq && wid == 0 && half == 0) {
            size_t sidx = ((size_t)u * n_head + h_q) * (size_t)n_splits + (size_t)sp;
            sk_m[sidx] = -1e30f;
            sk_l[sidx] = 0.0f;
        }
        return;
    }

    const float inv_sqrt_d = 0.0625f;
    float q_scale = inv_sqrt_d * (softcap > 0.0f ? 1.0f : TQF_LOG2E);
    uint32_t lmask = 1u << lane;

    __shared__ union {
        struct {
            _Float16 km[16][264];
            _Float16 kr[16][264];
        } k2;
        _Float16 vt[256][24];
    } sm_kv;
    __shared__ float sm_s[4][16][18];
    __shared__ uint32_t sm_vneed;

    for (int sub = 0; sub < 4; ++sub) {
        int qi = wid + sub * 4;
        if (qi < gqa) {
            int hu = kh * gqa + qi;
            const float4* q4 = reinterpret_cast<const float4*>(q + ((size_t)u * n_head + hu) * 256u + lane * 8);
            float4 qa = q4[0], qb = q4[1];
            float qin[8] = {qa.x, qa.y, qa.z, qa.w, qb.x, qb.y, qb.z, qb.w};
            float q1[8];
#pragma unroll
            for (int i = 0; i < 8; ++i) q1[i] = qin[i] * q_scale * tqf_sign(lane * 8 + i, 0x51a7c3d9u);
            tqf_fwht_warp8(q1, lane, inv_sqrt_d);
            wmma_h8_v h1;
#pragma unroll
            for (int i = 0; i < 8; ++i) h1[i] = (_Float16)q1[i];
            *reinterpret_cast<uint4*>(&sm_kv.k2.km[qi][lane * 8]) = *reinterpret_cast<const uint4*>(&h1);
            float q2[8];
#pragma unroll
            for (int i = 0; i < 8; ++i) q2[i] = (float)h1[i] * tqf_sign(lane * 8 + i, 0xa3f19b27u);
            tqf_fwht_warp8(q2, lane, inv_sqrt_d);
            wmma_h8_v h2;
#pragma unroll
            for (int i = 0; i < 8; ++i) h2[i] = (_Float16)q2[i];
            *reinterpret_cast<uint4*>(&sm_kv.k2.kr[qi][lane * 8]) = *reinterpret_cast<const uint4*>(&h2);
        } else {
            *reinterpret_cast<uint4*>(&sm_kv.k2.km[qi][lane * 8]) = make_uint4(0u, 0u, 0u, 0u);
            *reinterpret_cast<uint4*>(&sm_kv.k2.kr[qi][lane * 8]) = make_uint4(0u, 0u, 0u, 0u);
        }
    }
    __syncthreads();

    wmma_h8_v q1_reg[4], q2_reg[4];
    int d_off = wid * 64;
#pragma unroll
    for (int db = 0; db < 4; ++db) {
        int dbase = d_off + db * 16 + half * 8;
        uint4 v1 = *reinterpret_cast<const uint4*>(&sm_kv.k2.km[col][dbase]);
        uint4 v2 = *reinterpret_cast<const uint4*>(&sm_kv.k2.kr[col][dbase]);
        q1_reg[db] = *reinterpret_cast<const wmma_h8_v*>(&v1);
        q2_reg[db] = *reinterpret_cast<const wmma_h8_v*>(&v2);
    }
    __syncthreads();

    constexpr int KW = 1 + 8 * (BITS + 1);
    constexpr int VW = 1 + 8 * BITS;
    const uint32_t* k_tq = k_ptrs.p[u];
    const uint32_t* v_tq = v_ptrs.p[u];
    float m_q = -1e30f, l_q = 0.0f;
    wmma_f8_v o_acc[4];
#pragma unroll
    for (int db = 0; db < 4; ++db) o_acc[db] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};

    for (int k_base = s_beg; k_base < s_end; k_base += 16) {
        int n_kv = min(16, s_end - k_base);
#pragma unroll
        for (int sub = 0; sub < 4; ++sub) {
            int tk = wid + sub * 4;
            if (tk < n_kv) {
                int ks = k_base + tk;
                const uint32_t* kp = k_tq + ((size_t)ks * n_head_kv + kh) * (size_t)KW;
                uint32_t raw0 = (lane < KW) ? kp[lane] : 0u;
                uint32_t raw1 = (lane + 32 < KW) ? kp[lane + 32] : 0u;
                uint32_t kh_u = __shfl(raw0, 0, 32);
                __half2 kh2 = *reinterpret_cast<const __half2*>(&kh_u);
                float sk = __half2float(__low2half(kh2));
                float sr = __half2float(__high2half(kh2));
                _Float16 sr_p = (_Float16)sr;
                _Float16 sr_n = (_Float16)(-sr);
                wmma_h8_v hm, hr;
                if constexpr (BITS == 3) {
#pragma unroll
                    for (int i = 0; i < 8; ++i) {
                        int b0 = 1 + i * 3;
                        uint32_t w0 = __shfl(raw0, b0, 32);
                        uint32_t w1 = __shfl(raw0, b0 + 1, 32);
                        uint32_t w2 = __shfl(raw0, b0 + 2, 32);
                        hm[i] = (_Float16)(sk * tqf3_decode(w0, w1, w2, lmask));
                        int ridx = 25 + i;
                        uint32_t rw = (ridx < 32) ? __shfl(raw0, ridx, 32) : __shfl(raw1, ridx - 32, 32);
                        hr[i] = (rw & lmask) ? sr_p : sr_n;
                    }
                } else {
#pragma unroll
                    for (int i = 0; i < 8; ++i) {
                        int b0 = 1 + i * 4;
                        uint32_t w0 = (b0 < 32) ? __shfl(raw0, b0, 32) : __shfl(raw1, b0 - 32, 32);
                        uint32_t w1 = (b0 + 1 < 32) ? __shfl(raw0, b0 + 1, 32) : __shfl(raw1, b0 - 31, 32);
                        uint32_t w2 = (b0 + 2 < 32) ? __shfl(raw0, b0 + 2, 32) : __shfl(raw1, b0 - 30, 32);
                        uint32_t w3 = (b0 + 3 < 32) ? __shfl(raw0, b0 + 3, 32) : __shfl(raw1, b0 - 29, 32);
                        hm[i] = (_Float16)(sk * tqf4_decode(w0, w1, w2, w3, lmask));
                        uint32_t rw = __shfl(raw1, 1 + i, 32);
                        hr[i] = (rw & lmask) ? sr_p : sr_n;
                    }
                }
                *reinterpret_cast<uint4*>(&sm_kv.k2.km[tk][lane * 8]) = *reinterpret_cast<const uint4*>(&hm);
                *reinterpret_cast<uint4*>(&sm_kv.k2.kr[tk][lane * 8]) = *reinterpret_cast<const uint4*>(&hr);
            } else {
                *reinterpret_cast<uint4*>(&sm_kv.k2.km[tk][lane * 8]) = make_uint4(0u, 0u, 0u, 0u);
                *reinterpret_cast<uint4*>(&sm_kv.k2.kr[tk][lane * 8]) = make_uint4(0u, 0u, 0u, 0u);
            }
        }
        __syncthreads();

        wmma_f8_v s_v = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
#pragma unroll
        for (int db = 0; db < 4; ++db) {
            int dbase = d_off + db * 16 + half * 8;
            uint4 vm = *reinterpret_cast<const uint4*>(&sm_kv.k2.km[col][dbase]);
            uint4 vr = *reinterpret_cast<const uint4*>(&sm_kv.k2.kr[col][dbase]);
            s_v = rad_wmma_f32_16x16x16_f16(*reinterpret_cast<const wmma_h8_v*>(&vm), q1_reg[db], s_v);
            s_v = rad_wmma_f32_16x16x16_f16(*reinterpret_cast<const wmma_h8_v*>(&vr), q2_reg[db], s_v);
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
            if (ok && softcap > 0.0f) sc = softcap * tanhf(sc / softcap) * TQF_LOG2E;
            sc_arr[i] = sc;
            local_max = fmaxf(local_max, sc);
        }
        float tile_max = fmaxf(local_max, __shfl_xor(local_max, 16, 32));
        float m_new = fmaxf(m_q, tile_max);
        uint32_t tmask = 0u;
        if (vq && tile_max > -1e29f && tile_max >= m_new - 18.0f) {
            float thr = m_new - 18.0f;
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
                    int ks = k_base + tk;
                    const uint32_t* vp = v_tq + ((size_t)ks * n_head_kv + kh) * (size_t)VW;
                    uint32_t vr0 = (lane < VW) ? vp[lane] : 0u;
                    uint32_t vr1 = (lane + 32 < VW) ? vp[lane + 32] : 0u;
                    uint32_t vh_u = __shfl(vr0, 0, 32);
                    float sv = __half2float(__low2half(*reinterpret_cast<const __half2*>(&vh_u)));
                    if constexpr (BITS == 3) {
#pragma unroll
                        for (int i = 0; i < 8; ++i) {
                            int b0 = 1 + i * 3;
                            uint32_t w0 = __shfl(vr0, b0, 32);
                            uint32_t w1 = __shfl(vr0, b0 + 1, 32);
                            uint32_t w2 = __shfl(vr0, b0 + 2, 32);
                            sm_kv.vt[lane * 8 + i][tk] = (_Float16)(sv * tqf3_decode(w0, w1, w2, lmask));
                        }
                    } else {
#pragma unroll
                        for (int i = 0; i < 8; ++i) {
                            int b0 = 1 + i * 4;
                            uint32_t w0 = (b0 < 32) ? __shfl(vr0, b0, 32) : __shfl(vr1, b0 - 32, 32);
                            uint32_t w1 = (b0 + 1 < 32) ? __shfl(vr0, b0 + 1, 32) : __shfl(vr1, b0 - 31, 32);
                            uint32_t w2 = (b0 + 2 < 32) ? __shfl(vr0, b0 + 2, 32) : __shfl(vr1, b0 - 30, 32);
                            uint32_t w3 = (b0 + 3 < 32) ? __shfl(vr0, b0 + 3, 32) : __shfl(vr1, b0 - 29, 32);
                            sm_kv.vt[lane * 8 + i][tk] = (_Float16)(sv * tqf4_decode(w0, w1, w2, w3, lmask));
                        }
                    }
                } else {
#pragma unroll
                    for (int i = 0; i < 8; ++i) sm_kv.vt[lane * 8 + i][tk] = (_Float16)0.0f;
                }
            }
            __syncthreads();

            bool need_rescale = (m_q > -1e29f && m_new > m_q);
            float alpha = (m_q > -1e29f) ? (need_rescale ? exp2f(m_q - m_new) : 1.0f) : 0.0f;
            wmma_h8_v p_reg;
            float local_sum = 0.0f;
            float p_thr = m_new - 18.0f;
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                int tk = half * 8 + i;
                float p = (((vneed >> tk) & 1u) && sc_arr[i] >= p_thr && sc_arr[i] > -1e20f) ? exp2f(sc_arr[i] - m_new) : 0.0f;
                p_reg[i] = (_Float16)p;
                local_sum += p;
            }
            l_q = l_q * alpha + local_sum + __shfl_xor(local_sum, 16, 32);
            m_q = m_new;
            if (alpha != 1.0f) {
#pragma unroll
                for (int db = 0; db < 4; ++db) o_acc[db] *= alpha;
            }
#pragma unroll
            for (int db = 0; db < 4; ++db) {
                int d_row = d_off + db * 16 + col;
                uint4 vv = *reinterpret_cast<const uint4*>(&sm_kv.vt[d_row][half * 8]);
                o_acc[db] = rad_wmma_f32_16x16x16_f16(*reinterpret_cast<const wmma_h8_v*>(&vv), p_reg, o_acc[db]);
            }
            __syncthreads();
        } else {
            __syncthreads();
        }
    }

    if (vq) {
        size_t sidx = ((size_t)u * n_head + h_q) * (size_t)n_splits + (size_t)sp;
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

__global__ void rad_rocm_gqa_tq_multi_splitk_reduce_dh256_k(
    const float* __restrict__ sk_m,
    const float* __restrict__ sk_l,
    const float* __restrict__ sk_o,
    float* __restrict__ out,
    const int* __restrict__ d_kv_pos,
    int swa_window, int n_head, int n_splits
) {
    int h = blockIdx.x;
    int u = blockIdx.y;
    int tid = threadIdx.x;
    int wid = tid >> 5;
    int lane = tid & 31;
    int end_all = d_kv_pos[u] + 1;
    int start_all = (swa_window > 0 && end_all > swa_window) ? (end_all - swa_window) : 0;
    int s_base, chunk, eff_splits;
    tqf_split_params(start_all, end_all, n_splits, s_base, chunk, eff_splits);
    (void)s_base;
    (void)chunk;
    size_t base = ((size_t)u * n_head + h) * (size_t)n_splits;
    __shared__ float sm_m[4];
    __shared__ float sm_l[4];
    __shared__ float sm_o[4][256];
    float m_w = -1e30f;
    for (int sp = wid; sp < eff_splits; sp += 4) {
        float ms = sk_m[base + sp];
        if (ms > m_w) m_w = ms;
    }
    if (lane == 0) sm_m[wid] = m_w;
    __syncthreads();
    float m_max = fmaxf(fmaxf(sm_m[0], sm_m[1]), fmaxf(sm_m[2], sm_m[3]));
    float l_w = 0.0f;
    float fin[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    for (int sp = wid; sp < eff_splits; sp += 4) {
        float ls = sk_l[base + sp];
        if (ls > 0.0f) {
            float w = exp2f(sk_m[base + sp] - m_max);
            l_w += ls * w;
            const float* op = sk_o + (base + sp) * 256u;
#pragma unroll
            for (int i = 0; i < 8; ++i) fin[i] = fmaf(w, op[lane * 8 + i], fin[i]);
        }
    }
    if (lane == 0) sm_l[wid] = l_w;
#pragma unroll
    for (int i = 0; i < 8; ++i) sm_o[wid][lane * 8 + i] = fin[i];
    __syncthreads();
    if (wid == 0) {
        float l_sum = sm_l[0] + sm_l[1] + sm_l[2] + sm_l[3];
        float inv = (l_sum > 0.0f) ? (1.0f / l_sum) : 0.0f;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            int d = lane * 8 + i;
            fin[i] = (sm_o[0][d] + sm_o[1][d] + sm_o[2][d] + sm_o[3][d]) * inv;
        }
        tqf_fwht_warp8(fin, lane, 0.0625f);
        float* oh = out + ((size_t)u * n_head + h) * 256u;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            int d = lane * 8 + i;
            oh[d] = fin[i] * tqf_sign(d, 0x51a7c3d9u);
        }
    }
}

extern "C" int rad_rocm_gqa_decode_tq_splitk_dh256(
    hipStream_t s, const float* q, const uint32_t* k_tq, const uint32_t* v_tq,
    float* sk_m, float* sk_l, float* sk_o,
    int pos0, const int* d_pos0, int b, int n_head, int n_head_kv,
    int swa_window, float softcap, int bits, int n_splits
) {
    int gqa = n_head / n_head_kv;
    if (gqa < 1 || b < 1 || b > 16) return 1;
    int ny = (gqa * b + 15) / 16;
    dim3 gs(n_head_kv, ny, n_splits);
    if (bits == 3) {
        rad_rocm_gqa_decode_tq_wmma128_dh256_k<3><<<gs, 128, 0, s>>>(
            q, k_tq, v_tq, sk_m, sk_l, sk_o, pos0, d_pos0, b, n_head, n_head_kv, swa_window, softcap, n_splits);
    } else {
        rad_rocm_gqa_decode_tq_wmma128_dh256_k<4><<<gs, 128, 0, s>>>(
            q, k_tq, v_tq, sk_m, sk_l, sk_o, pos0, d_pos0, b, n_head, n_head_kv, swa_window, softcap, n_splits);
    }
    return 0;
}

extern "C" int rad_rocm_gqa_decode_tq_multi_splitk_dh256(
    hipStream_t s, const float* q,
    const uint32_t* const* k_ptrs, const uint32_t* const* v_ptrs,
    float* sk_m, float* sk_l, float* sk_o, float* out,
    const int* d_kv_pos, int b, int n_head, int n_head_kv,
    int swa_window, float softcap, int bits, int n_splits
) {
    int gqa = n_head / n_head_kv;
    if (gqa < 1 || gqa > 16 || b < 1 || b > 16) return 1;
    TqfMultiPtrs16 kp{}, vp{};
    for (int i = 0; i < b; ++i) { kp.p[i] = k_ptrs[i]; vp.p[i] = v_ptrs[i]; }
    dim3 gs(n_head_kv, b, n_splits);
    if (bits == 3) {
        rad_rocm_gqa_decode_tq_multi_wmma128_dh256_k<3><<<gs, 128, 0, s>>>(
            q, kp, vp, d_kv_pos, sk_m, sk_l, sk_o, b, n_head, n_head_kv, swa_window, softcap, n_splits);
    } else {
        rad_rocm_gqa_decode_tq_multi_wmma128_dh256_k<4><<<gs, 128, 0, s>>>(
            q, kp, vp, d_kv_pos, sk_m, sk_l, sk_o, b, n_head, n_head_kv, swa_window, softcap, n_splits);
    }
    rad_rocm_gqa_tq_multi_splitk_reduce_dh256_k<<<dim3(n_head, b), 128, 0, s>>>(
        sk_m, sk_l, sk_o, out, d_kv_pos, swa_window, n_head, n_splits);
    return 0;
}
