#include <metal_stdlib>
using namespace metal;

constant float MQSA_LOG2E = 1.4426950408889634f;
constant int MQSA_RAW_RING_MASK = 16383;

struct MqsaPrepParams {
    int b_cnt;
    int n_idx_h;
    int idx_dim;
    int kpool;
    int rope_dim;
    int max_ctx;
    int pool_cap;
    float rope_theta;
    float eps;
    int neox;
    float norm_offset;
    int inline_pool;
    int has_q_norm;
    int has_k_norm;
};

struct MqsaScoreParams {
    int pos0_imm;
    int has_dpos;
    int b_total;
    int t_off;
    int sb_cur;
    int kpool;
    int top_k_blocks;
    int is_tree;
    int score_stride;
    int n_splits;
    int pool_cap;
    int fuse_hist;
};

struct MqsaTopParams {
    int pos0_imm;
    int has_dpos;
    int b_cnt;
    int t_off;
    int kpool;
    int top_k_blocks;
    int is_tree;
    int score_stride;
    int n_splits;
};

struct MqsaAttnParams {
    int pos0_imm;
    int has_dpos;
    int b_cnt;
    int n_head;
    int n_head_kv;
    int max_ctx;
    int kpool;
    int top_k_blocks;
    float softcap;
    int is_tree;
    int has_anc;
    int n_splits;
    int bits;
};

static inline uint16_t mqsa_f32_to_u16_nonneg(float v) {
    if (v <= 0.0f) return 0u;
    half h = half(v);
    uint16_t u = as_type<uint16_t>(h);
    return u & 0x7FFFu;
}

static inline char mqsa_f32_to_i8(float v) {
    int q = int(rint(v));
    q = clamp(q, -127, 127);
    return char(q);
}

static inline float mqsa_sign(int d, uint seed) {
    uint h = uint(d) * 0x9e3779b1u ^ seed;
    h ^= h >> 16;
    h *= 0x85ebca6bu;
    h ^= h >> 13;
    return (h & 1u) ? 1.0f : -1.0f;
}

static inline void mqsa_fwht_sg8(thread float v[8], uint lane, float inv_sqrt_d) {
    for (int i = 0; i < 8; i += 2) { float a = v[i], b = v[i + 1]; v[i] = a + b; v[i + 1] = a - b; }
    for (int i = 0; i < 8; i += 4) {
        float a0 = v[i], b0 = v[i + 2], a1 = v[i + 1], b1 = v[i + 3];
        v[i] = a0 + b0; v[i + 2] = a0 - b0; v[i + 1] = a1 + b1; v[i + 3] = a1 - b1;
    }
    for (int i = 0; i < 4; ++i) { float a = v[i], b = v[i + 4]; v[i] = a + b; v[i + 4] = a - b; }
    for (uint off = 1; off <= 16; off <<= 1) {
        uint hi = lane & off;
        for (int i = 0; i < 8; ++i) {
            float o = simd_shuffle_xor(v[i], ushort(off));
            v[i] = hi ? (o - v[i]) : (v[i] + o);
        }
    }
    for (int i = 0; i < 8; ++i) v[i] *= inv_sqrt_d;
}

static inline float mqsatq3_dec(uint w0, uint w1, uint w2, uint lmask) {
    bool s = (w2 & lmask) != 0u;
    bool b0 = ((w0 & lmask) != 0u) ^ (!s);
    bool b1 = ((w1 & lmask) != 0u) ^ (!s);
    float mag = b1 ? (b0 ? 2.15194f : 1.34391f) : (b0 ? 0.75601f : 0.24509f);
    return s ? mag : -mag;
}

constant float MQSATQ4_C[16] = {
    -2.73259f, -2.06902f, -1.61805f, -1.25615f,
    -0.94234f, -0.65676f, -0.38805f, -0.12840f,
     0.12840f,  0.38805f,  0.65676f,  0.94234f,
     1.25615f,  1.61805f,  2.06902f,  2.73259f
};

static inline int mqsa_dot4(char4 a, char4 b) {
    return int(a.x) * int(b.x) + int(a.y) * int(b.y) + int(a.z) * int(b.z) + int(a.w) * int(b.w);
}

static inline void mqsa_rope_store_i8(
    threadgroup float* sm_v, device char* dst_q, device float* dst_s,
    int idx_dim, int rope_dim, int pos, float rope_theta, int neox, float scale, uint lane
) {
    int half_r = rope_dim >> 1;
    if (neox == 2) {
        int half_dh = idx_dim >> 1;
        for (int d = int(lane); d < idx_dim; d += 32) sm_v[d] *= scale;
        simdgroup_barrier(mem_flags::mem_threadgroup);
        for (int i = int(lane); i < half_r; i += 32) {
            float ang = float(pos) * pow(rope_theta, -2.0f * float(i) / float(idx_dim));
            float c = cos(ang), s = sin(ang);
            int i0 = i, i1 = i + half_dh;
            float x0 = sm_v[i0], x1 = sm_v[i1];
            sm_v[i0] = x0 * c - x1 * s;
            sm_v[i1] = x0 * s + x1 * c;
        }
    } else {
        for (int i = int(lane); i < half_r; i += 32) {
            float ang = float(pos) * pow(rope_theta, -2.0f * float(i) / float(rope_dim));
            float c = cos(ang), s = sin(ang);
            int i0 = neox ? i : (2 * i);
            int i1 = neox ? (i + half_r) : (2 * i + 1);
            float x0 = sm_v[i0], x1 = sm_v[i1];
            sm_v[i0] = (x0 * c - x1 * s) * scale;
            sm_v[i1] = (x0 * s + x1 * c) * scale;
        }
        for (int d = rope_dim + int(lane); d < idx_dim; d += 32) sm_v[d] *= scale;
    }
    simdgroup_barrier(mem_flags::mem_threadgroup);
    float amax = 0.0f;
    for (int d = int(lane); d < idx_dim; d += 32) amax = max(amax, fabs(sm_v[d]));
    amax = simd_max(amax);
    float s_out = (amax > 1e-12f) ? (amax / 127.0f) : 0.0f;
    float inv_s = (amax > 1e-12f) ? (127.0f / amax) : 0.0f;
    for (int d = int(lane); d < idx_dim; d += 32) dst_q[d] = mqsa_f32_to_i8(sm_v[d] * inv_s);
    if (lane == 0) *dst_s = s_out;
}

kernel void mtl_qsa_store_and_q(
    device const float* q_idx [[buffer(0)]],
    device const float* k_raw_in [[buffer(1)]],
    device const float* q_norm_w [[buffer(2)]],
    device const float* k_norm_w [[buffer(3)]],
    device half* k_raw_cache [[buffer(4)]],
    device char* k_pool_buf [[buffer(5)]],
    device char* q_idx_buf [[buffer(6)]],
    device const int* d_pos [[buffer(7)]],
    device const int* d_kv_pos [[buffer(8)]],
    constant MqsaPrepParams& p [[buffer(9)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_threadgroup]]
) {
    int h = int(tgid.x);
    int t = int(tgid.y);
    if (t >= p.b_cnt) return;
    int pos = d_pos[t];
    int kv_pos = d_kv_pos[t];
    threadgroup float sm_v[256];
    device float* kp_s = reinterpret_cast<device float*>(k_pool_buf + size_t(p.pool_cap) * 128ul);
    device float* q_s = reinterpret_cast<device float*>(q_idx_buf + size_t(p.b_cnt) * 512ul);

    if (h < p.n_idx_h) {
        device const float* qh = q_idx + (size_t(t) * p.n_idx_h + h) * p.idx_dim;
        float sq = 0.0f;
        for (int d = int(lane); d < p.idx_dim; d += 32) {
            float v = qh[d];
            sm_v[d] = v;
            sq = fma(v, v, sq);
        }
        sq = simd_sum(sq);
        if (p.has_q_norm) {
            float inv = rsqrt(sq / float(p.idx_dim) + p.eps);
            for (int d = int(lane); d < p.idx_dim; d += 32) sm_v[d] = sm_v[d] * inv * (q_norm_w[d] + p.norm_offset);
            simdgroup_barrier(mem_flags::mem_threadgroup);
        }
        float q_sc = rsqrt(float(p.idx_dim));
        size_t qhi = size_t(t) * size_t(p.n_idx_h) + size_t(h);
        mqsa_rope_store_i8(sm_v, q_idx_buf + qhi * size_t(p.idx_dim), &q_s[qhi], p.idx_dim, p.rope_dim, pos, p.rope_theta, p.neox, q_sc, lane);
    } else if (h == p.n_idx_h) {
        if (kv_pos >= 0 && kv_pos < p.max_ctx) {
            device const float* kin = k_raw_in + size_t(t) * p.idx_dim;
            device half* kdst = k_raw_cache + size_t(kv_pos & MQSA_RAW_RING_MASK) * p.idx_dim;
            for (int d = int(lane); d < p.idx_dim; d += 32) kdst[d] = half(kin[d]);
            if (p.inline_pool && ((kv_pos + 1) % p.kpool) == 0) {
                simdgroup_barrier(mem_flags::mem_device);
                int blk = kv_pos / p.kpool;
                int base_kv = blk * p.kpool;
                int p0 = max(0, pos - (p.kpool - 1));
                float inv_kp = 1.0f / float(p.kpool);
                float sq = 0.0f;
                for (int d = int(lane); d < p.idx_dim; d += 32) {
                    float acc = kin[d];
                    for (int m = 0; m < p.kpool - 1; ++m) {
                        acc += float(k_raw_cache[size_t((base_kv + m) & MQSA_RAW_RING_MASK) * p.idx_dim + d]);
                    }
                    float v = acc * inv_kp;
                    sm_v[d] = v;
                    sq = fma(v, v, sq);
                }
                sq = simd_sum(sq);
                if (p.has_k_norm) {
                    float inv = rsqrt(sq / float(p.idx_dim) + p.eps);
                    for (int d = int(lane); d < p.idx_dim; d += 32) sm_v[d] = sm_v[d] * inv * (k_norm_w[d] + p.norm_offset);
                    simdgroup_barrier(mem_flags::mem_threadgroup);
                }
                mqsa_rope_store_i8(sm_v, k_pool_buf + size_t(blk) * size_t(p.idx_dim), &kp_s[blk], p.idx_dim, p.rope_dim, p0, p.rope_theta, p.neox, 1.0f, lane);
            }
        }
    }
}

kernel void mtl_qsa_pool_blocks(
    device const half* k_raw_cache [[buffer(0)]],
    device const float* k_norm_w [[buffer(1)]],
    device char* k_pool_buf [[buffer(2)]],
    device const int* d_pos [[buffer(3)]],
    device const int* d_kv_pos [[buffer(4)]],
    constant MqsaPrepParams& p [[buffer(5)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_threadgroup]]
) {
    int t = int(tgid);
    if (t >= p.b_cnt) return;
    int kv_pos = d_kv_pos[t];
    if (kv_pos < 0 || kv_pos >= p.max_ctx || ((kv_pos + 1) % p.kpool) != 0) return;
    int blk = kv_pos / p.kpool;
    int base_kv = blk * p.kpool;
    int p0 = max(0, d_pos[t] - (p.kpool - 1));
    device float* kp_s = reinterpret_cast<device float*>(k_pool_buf + size_t(p.pool_cap) * 128ul);

    threadgroup float sm_v[256];
    float inv_kp = 1.0f / float(p.kpool);
    float sq = 0.0f;
    for (int d = int(lane); d < p.idx_dim; d += 32) {
        float acc = 0.0f;
        for (int m = 0; m < p.kpool; ++m) {
            acc += float(k_raw_cache[size_t((base_kv + m) & MQSA_RAW_RING_MASK) * p.idx_dim + d]);
        }
        float v = acc * inv_kp;
        sm_v[d] = v;
        sq = fma(v, v, sq);
    }
    sq = simd_sum(sq);
    if (p.has_k_norm) {
        float inv = rsqrt(sq / float(p.idx_dim) + p.eps);
        for (int d = int(lane); d < p.idx_dim; d += 32) sm_v[d] = sm_v[d] * inv * (k_norm_w[d] + p.norm_offset);
        simdgroup_barrier(mem_flags::mem_threadgroup);
    }
    mqsa_rope_store_i8(sm_v, k_pool_buf + size_t(blk) * size_t(p.idx_dim), &kp_s[blk], p.idx_dim, p.rope_dim, p0, p.rope_theta, p.neox, 1.0f, lane);
}

kernel void mtl_qsa_score_b1_hist(
    device const char* q_idx_buf [[buffer(0)]],
    device const char* k_pool_buf [[buffer(1)]],
    device uint16_t* scores [[buffer(2)]],
    device atomic_uint* g_hist [[buffer(3)]],
    device int* out_n_sel [[buffer(4)]],
    device const int* d_pos0 [[buffer(5)]],
    constant MqsaScoreParams& p [[buffer(6)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    int pos0 = p.has_dpos ? d_pos0[0] : p.pos0_imm;
    int nv = (p.is_tree ? pos0 : (pos0 + 1)) / p.kpool;
    if (nv <= p.top_k_blocks) {
        if (tgid == 0 && tid == 0) out_n_sel[0] = -1;
        return;
    }
    int sp = int(tgid);
    uint wid = tid >> 5;
    uint lane = tid & 31;
    uint grp4 = lane >> 3;
    uint sub = lane & 7;
    uint d16 = sub * 16;

    threadgroup atomic_uint sm_h[256];
    atomic_store_explicit(&sm_h[tid], 0u, memory_order_relaxed);
    atomic_store_explicit(&sm_h[tid + 128], 0u, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    int chunk = (nv + p.n_splits - 1) / p.n_splits;
    int s_beg = sp * chunk;
    int s_end = min(nv, s_beg + chunk);

    device const float* q_s = reinterpret_cast<device const float*>(q_idx_buf + 512ul);
    device const float* kp_s = reinterpret_cast<device const float*>(k_pool_buf + size_t(p.pool_cap) * 128ul);

    if (s_beg < s_end) {
        device const char4* q0p = reinterpret_cast<device const char4*>(q_idx_buf + 0 * 128 + d16);
        device const char4* q1p = reinterpret_cast<device const char4*>(q_idx_buf + 1 * 128 + d16);
        device const char4* q2p = reinterpret_cast<device const char4*>(q_idx_buf + 2 * 128 + d16);
        device const char4* q3p = reinterpret_cast<device const char4*>(q_idx_buf + 3 * 128 + d16);
        char4 q0a = q0p[0], q0b = q0p[1], q0c = q0p[2], q0d = q0p[3];
        char4 q1a = q1p[0], q1b = q1p[1], q1c = q1p[2], q1d = q1p[3];
        char4 q2a = q2p[0], q2b = q2p[1], q2c = q2p[2], q2d = q2p[3];
        char4 q3a = q3p[0], q3b = q3p[1], q3c = q3p[2], q3d = q3p[3];
        float qs0 = q_s[0], qs1 = q_s[1], qs2 = q_s[2], qs3 = q_s[3];

        for (int blk = s_beg + int(wid) * 4 + int(grp4); blk < s_end; blk += 16) {
            device const char4* kp = reinterpret_cast<device const char4*>(k_pool_buf + size_t(blk) * 128ul + d16);
            char4 ka = kp[0], kb = kp[1], kc = kp[2], kd = kp[3];
            int a0 = mqsa_dot4(q0a, ka) + mqsa_dot4(q0b, kb) + mqsa_dot4(q0c, kc) + mqsa_dot4(q0d, kd);
            int a1 = mqsa_dot4(q1a, ka) + mqsa_dot4(q1b, kb) + mqsa_dot4(q1c, kc) + mqsa_dot4(q1d, kd);
            int a2 = mqsa_dot4(q2a, ka) + mqsa_dot4(q2b, kb) + mqsa_dot4(q2c, kc) + mqsa_dot4(q2d, kd);
            int a3 = mqsa_dot4(q3a, ka) + mqsa_dot4(q3b, kb) + mqsa_dot4(q3c, kc) + mqsa_dot4(q3d, kd);
            for (ushort off = 4; off > 0; off >>= 1) {
                a0 += simd_shuffle_xor(a0, off);
                a1 += simd_shuffle_xor(a1, off);
                a2 += simd_shuffle_xor(a2, off);
                a3 += simd_shuffle_xor(a3, off);
            }
            if (sub == 0) {
                float sc = kp_s[blk] * (max(0.0f, float(a0) * qs0) + max(0.0f, float(a1) * qs1)
                                      + max(0.0f, float(a2) * qs2) + max(0.0f, float(a3) * qs3));
                uint16_t u16 = mqsa_f32_to_u16_nonneg(sc);
                scores[blk] = u16;
                atomic_fetch_add_explicit(&sm_h[u16 >> 7], 1u, memory_order_relaxed);
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint c0 = atomic_load_explicit(&sm_h[tid], memory_order_relaxed);
    uint c1 = atomic_load_explicit(&sm_h[tid + 128], memory_order_relaxed);
    if (c0) atomic_fetch_add_explicit(&g_hist[tid], c0, memory_order_relaxed);
    if (c1) atomic_fetch_add_explicit(&g_hist[tid + 128], c1, memory_order_relaxed);
}

kernel void mtl_qsa_score_i8_mma_hist(
    device const char* q_idx_buf [[buffer(0)]],
    device const char* k_pool_buf [[buffer(1)]],
    device uint16_t* scores [[buffer(2)]],
    device atomic_uint* g_hist [[buffer(3)]],
    device const int* d_pos0 [[buffer(4)]],
    constant MqsaScoreParams& p [[buffer(5)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]]
) {
    int pos0 = p.has_dpos ? d_pos0[0] : p.pos0_imm;
    int nv_max = (p.is_tree ? pos0 : (pos0 + p.b_total)) / p.kpool;
    if (nv_max <= p.top_k_blocks) return;

    int sp = int(tgid.y);
    int chunk = (nv_max + p.n_splits - 1) / p.n_splits;
    int s_beg = sp * chunk;
    int s_end = min(nv_max, s_beg + chunk);
    if (s_beg >= s_end) return;

    device const float* q_s = reinterpret_cast<device const float*>(q_idx_buf + size_t(p.b_total) * 512ul);
    device const float* kp_s = reinterpret_cast<device const float*>(k_pool_buf + size_t(p.pool_cap) * 128ul);

    threadgroup char sm_qi[4][16][128];
    threadgroup half sm_qt[4][16][16];
    threadgroup half sm_kt[16][16];
    threadgroup float sm_sc[4][16][16];
    threadgroup float sm_qs[4][16];
    threadgroup float sm_ks[16];
    threadgroup atomic_uint sm_h[16 * 256];

    for (int idx = int(tid); idx < 16 * 256; idx += 128) {
        atomic_store_explicit(&sm_h[idx], 0u, memory_order_relaxed);
    }
    int qblk = int(tgid.x) * 16;
    uint lane = tid & 31u;
    for (int idx = int(tid); idx < 4 * 16 * 32; idx += 128) {
        int hq = idx >> 9;
        int mq = (idx >> 5) & 15;
        int c4 = idx & 31;
        int t_sub = qblk + mq;
        int t_glob = p.t_off + t_sub;
        *reinterpret_cast<threadgroup char4*>(&sm_qi[hq][mq][c4 * 4]) = (t_sub < p.sb_cur && t_glob < p.b_total)
            ? reinterpret_cast<device const char4*>(q_idx_buf + (size_t(t_glob) * 4ul + size_t(hq)) * 128ul)[c4]
            : char4(0);
    }
    if (tid < 64u) {
        int hq = int(tid) >> 4;
        int mq = int(tid) & 15;
        int t_sub = qblk + mq;
        int t_glob = p.t_off + t_sub;
        sm_qs[hq][mq] = (t_sub < p.sb_cur && t_glob < p.b_total) ? q_s[size_t(t_glob) * 4ul + size_t(hq)] : 0.0f;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (int k_base = s_beg; k_base < s_end; k_base += 16) {
        int n_kv = min(16, s_end - k_base);
        if (tid < 16u) sm_ks[tid] = (int(tid) < n_kv) ? kp_s[k_base + int(tid)] : 0.0f;
        simdgroup_float8x8 c00(0.0f), c01(0.0f), c10(0.0f), c11(0.0f);
        for (int kk = 0; kk < 128; kk += 16) {
            if (tid < 64u) {
                int tk = int(tid) >> 2;
                int c4 = int(tid) & 3;
                *reinterpret_cast<threadgroup half4*>(&sm_kt[tk][c4 * 4]) = (tk < n_kv)
                    ? half4(reinterpret_cast<device const char4*>(k_pool_buf + size_t(k_base + tk) * 128ul + size_t(kk))[c4])
                    : half4(0.0h);
            }
            for (int j = 0; j < 2; ++j) {
                int idx = j * 32 + int(lane);
                int lm = idx >> 2;
                int c4 = idx & 3;
                *reinterpret_cast<threadgroup half4*>(&sm_qt[sg][lm][c4 * 4]) =
                    half4(*reinterpret_cast<threadgroup char4*>(&sm_qi[sg][lm][kk + c4 * 4]));
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            for (int sk = 0; sk < 16; sk += 8) {
                simdgroup_half8x8 qa0, qa1, kb0, kb1;
                simdgroup_load(qa0, &sm_qt[sg][0][sk], 16);
                simdgroup_load(qa1, &sm_qt[sg][8][sk], 16);
                simdgroup_load(kb0, &sm_kt[0][sk], 16, ulong2(0), true);
                simdgroup_load(kb1, &sm_kt[8][sk], 16, ulong2(0), true);
                simdgroup_multiply_accumulate(c00, qa0, kb0, c00);
                simdgroup_multiply_accumulate(c01, qa0, kb1, c01);
                simdgroup_multiply_accumulate(c10, qa1, kb0, c10);
                simdgroup_multiply_accumulate(c11, qa1, kb1, c11);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        simdgroup_store(c00, &sm_sc[sg][0][0], 16);
        simdgroup_store(c01, &sm_sc[sg][0][8], 16);
        simdgroup_store(c10, &sm_sc[sg][8][0], 16);
        simdgroup_store(c11, &sm_sc[sg][8][8], 16);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (int idx = int(tid); idx < 256; idx += 128) {
            int lm = idx >> 4;
            int tk = idx & 15;
            int t_sub = qblk + lm;
            int t_glob = p.t_off + t_sub;
            int blk = k_base + tk;
            if (tk < n_kv && t_sub < p.sb_cur && t_glob < p.b_total) {
                int nv_t = (p.is_tree ? pos0 : (pos0 + t_glob + 1)) / p.kpool;
                if (blk < nv_t) {
                    float sc = sm_ks[tk] * (
                        max(0.0f, sm_sc[0][lm][tk] * sm_qs[0][lm]) +
                        max(0.0f, sm_sc[1][lm][tk] * sm_qs[1][lm]) +
                        max(0.0f, sm_sc[2][lm][tk] * sm_qs[2][lm]) +
                        max(0.0f, sm_sc[3][lm][tk] * sm_qs[3][lm]));
                    uint16_t u16 = mqsa_f32_to_u16_nonneg(sc);
                    scores[size_t(t_sub) * size_t(p.score_stride) + size_t(blk)] = u16;
                    atomic_fetch_add_explicit(&sm_h[(t_sub << 8) + int(u16 >> 7)], 1u, memory_order_relaxed);
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    for (int idx = int(tid); idx < p.sb_cur * 256; idx += 128) {
        uint c = atomic_load_explicit(&sm_h[idx], memory_order_relaxed);
        if (c) atomic_fetch_add_explicit(&g_hist[idx], c, memory_order_relaxed);
    }
}

kernel void mtl_qsa_score_i8_mma(
    device const char* q_idx_buf [[buffer(0)]],
    device const char* k_pool_buf [[buffer(1)]],
    device uint16_t* scores [[buffer(2)]],
    device atomic_uint* g_hist [[buffer(3)]],
    device const int* d_pos0 [[buffer(4)]],
    constant MqsaScoreParams& p [[buffer(5)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]]
) {
    int pos0 = p.has_dpos ? d_pos0[0] : p.pos0_imm;
    int nv_max = (p.is_tree ? pos0 : (pos0 + p.b_total)) / p.kpool;
    if (nv_max <= p.top_k_blocks) return;

    int sp = int(tgid.y);
    int chunk = (nv_max + p.n_splits - 1) / p.n_splits;
    int s_beg = sp * chunk;
    int s_end = min(nv_max, s_beg + chunk);
    if (s_beg >= s_end) return;

    device const float* q_s = reinterpret_cast<device const float*>(q_idx_buf + size_t(p.b_total) * 512ul);
    device const float* kp_s = reinterpret_cast<device const float*>(k_pool_buf + size_t(p.pool_cap) * 128ul);

    threadgroup char sm_qi[4][32][128];
    threadgroup half sm_qt[4][16][16];
    threadgroup half sm_k[16][128];
    threadgroup float sm_sc[4][16][16];
    threadgroup float sm_qs[4][32];
    threadgroup float sm_ks[16];

    int q_tile = p.fuse_hist ? 16 : 32;
    int qblk = int(tgid.x) * q_tile;
    uint lane = tid & 31u;
    for (int idx = int(tid); idx < 4 * q_tile * 32; idx += 128) {
        int hq = idx / (q_tile * 32);
        int rem = idx - hq * (q_tile * 32);
        int mq = rem >> 5;
        int c4 = rem & 31;
        int t_sub = qblk + mq;
        int t_glob = p.t_off + t_sub;
        threadgroup char4* dq = reinterpret_cast<threadgroup char4*>(&sm_qi[hq][mq][c4 * 4]);
        dq[0] = (t_sub < p.sb_cur && t_glob < p.b_total)
            ? reinterpret_cast<device const char4*>(q_idx_buf + (size_t(t_glob) * 4ul + size_t(hq)) * 128ul)[c4]
            : char4(0);
    }
    if (int(tid) < 4 * q_tile) {
        int hq = int(tid) / q_tile;
        int mq = int(tid) - hq * q_tile;
        int t_sub = qblk + mq;
        int t_glob = p.t_off + t_sub;
        sm_qs[hq][mq] = (t_sub < p.sb_cur && t_glob < p.b_total) ? q_s[size_t(t_glob) * 4ul + size_t(hq)] : 0.0f;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    int n_pass = p.fuse_hist ? 1 : 2;
    for (int k_base = s_beg; k_base < s_end; k_base += 16) {
        int n_kv = min(16, s_end - k_base);
        for (int idx = int(tid); idx < 16 * 32; idx += 128) {
            int tk = idx >> 5;
            int c4 = idx & 31;
            threadgroup half4* dk = reinterpret_cast<threadgroup half4*>(&sm_k[tk][c4 * 4]);
            dk[0] = (tk < n_kv)
                ? half4(reinterpret_cast<device const char4*>(k_pool_buf + size_t(k_base + tk) * 128ul)[c4])
                : half4(0.0h);
        }
        if (tid < 16u) sm_ks[tid] = (int(tid) < n_kv) ? kp_s[k_base + int(tid)] : 0.0f;
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (int pass = 0; pass < n_pass; ++pass) {
            int q_off = pass * 16;
            simdgroup_float8x8 c00(0.0f), c01(0.0f), c10(0.0f), c11(0.0f);
            for (int kk = 0; kk < 128; kk += 16) {
                for (int j = 0; j < 2; ++j) {
                    int idx = j * 32 + int(lane);
                    int lm = idx >> 2;
                    int c4 = idx & 3;
                    *reinterpret_cast<threadgroup half4*>(&sm_qt[sg][lm][c4 * 4]) =
                        half4(*reinterpret_cast<threadgroup char4*>(&sm_qi[sg][q_off + lm][kk + c4 * 4]));
                }
                simdgroup_barrier(mem_flags::mem_threadgroup);
                for (int sk = 0; sk < 16; sk += 8) {
                    simdgroup_half8x8 qa0, qa1, kb0, kb1;
                    simdgroup_load(qa0, &sm_qt[sg][0][sk], 16);
                    simdgroup_load(qa1, &sm_qt[sg][8][sk], 16);
                    simdgroup_load(kb0, &sm_k[0][kk + sk], 128, ulong2(0), true);
                    simdgroup_load(kb1, &sm_k[8][kk + sk], 128, ulong2(0), true);
                    simdgroup_multiply_accumulate(c00, qa0, kb0, c00);
                    simdgroup_multiply_accumulate(c01, qa0, kb1, c01);
                    simdgroup_multiply_accumulate(c10, qa1, kb0, c10);
                    simdgroup_multiply_accumulate(c11, qa1, kb1, c11);
                }
                simdgroup_barrier(mem_flags::mem_threadgroup);
            }
            simdgroup_store(c00, &sm_sc[sg][0][0], 16);
            simdgroup_store(c01, &sm_sc[sg][0][8], 16);
            simdgroup_store(c10, &sm_sc[sg][8][0], 16);
            simdgroup_store(c11, &sm_sc[sg][8][8], 16);
            threadgroup_barrier(mem_flags::mem_threadgroup);

            for (int idx = int(tid); idx < 256; idx += 128) {
                int lm = idx >> 4;
                int tk = idx & 15;
                int mq = q_off + lm;
                int t_sub = qblk + mq;
                int t_glob = p.t_off + t_sub;
                int blk = k_base + tk;
                if (tk < n_kv && t_sub < p.sb_cur && t_glob < p.b_total) {
                    int nv_t = (p.is_tree ? pos0 : (pos0 + t_glob + 1)) / p.kpool;
                    if (blk < nv_t) {
                        float sc = sm_ks[tk] * (
                            max(0.0f, sm_sc[0][lm][tk] * sm_qs[0][mq]) +
                            max(0.0f, sm_sc[1][lm][tk] * sm_qs[1][mq]) +
                            max(0.0f, sm_sc[2][lm][tk] * sm_qs[2][mq]) +
                            max(0.0f, sm_sc[3][lm][tk] * sm_qs[3][mq]));
                        uint16_t u16 = mqsa_f32_to_u16_nonneg(sc);
                        scores[size_t(t_sub) * size_t(p.score_stride) + size_t(blk)] = u16;
                        if (p.fuse_hist) {
                            atomic_fetch_add_explicit(&g_hist[size_t(t_sub) * 256ul + size_t(u16 >> 7)], 1u, memory_order_relaxed);
                        }
                    }
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
}

kernel void mtl_qsa_hist_thr(
    device uint* g_hist [[buffer(0)]],
    device uint* g_meta [[buffer(1)]],
    device int* out_n_sel [[buffer(2)]],
    device const int* d_pos0 [[buffer(3)]],
    constant MqsaTopParams& p [[buffer(4)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_threadgroup]]
) {
    int t = int(tgid);
    if (t >= p.b_cnt) return;
    int pos0 = p.has_dpos ? d_pos0[0] : p.pos0_imm;
    int nv = (p.is_tree ? pos0 : (pos0 + t + 1)) / p.kpool;
    device uint* h = g_hist + size_t(t) * 256ul;
    if (nv <= p.top_k_blocks) {
        if (lane == 0) { out_n_sel[t] = -1; g_meta[t * 8 + 0] = 256u; }
        return;
    }
    threadgroup uint sm_c[256];
    for (int i = int(lane); i < 256; i += 32) { sm_c[i] = h[i]; h[i] = 0u; }
    simdgroup_barrier(mem_flags::mem_threadgroup);
    if (lane == 0) {
        uint acc = 0u, thr = 0u;
        for (int k = 255; k >= 0; --k) {
            uint c = sm_c[k];
            if (acc + c >= uint(p.top_k_blocks)) { thr = uint(k); break; }
            acc += c;
        }
        g_meta[t * 8 + 0] = thr;
        g_meta[t * 8 + 1] = acc;
        g_meta[t * 8 + 2] = 0u;
        g_meta[t * 8 + 3] = 0u;
    }
}

kernel void mtl_qsa_filter_par(
    device const uint16_t* scores [[buffer(0)]],
    device atomic_uint* g_meta [[buffer(1)]],
    device uint* g_cand [[buffer(2)]],
    device int* out_top_blocks [[buffer(3)]],
    device const int* d_pos0 [[buffer(4)]],
    constant MqsaTopParams& p [[buffer(5)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    int t = int(tgid.x);
    int sp = int(tgid.y);
    uint thr1 = atomic_load_explicit(&g_meta[t * 8 + 0], memory_order_relaxed);
    if (thr1 >= 256u) return;

    int pos0 = p.has_dpos ? d_pos0[0] : p.pos0_imm;
    int nv = (p.is_tree ? pos0 : (pos0 + t + 1)) / p.kpool;
    int chunk = (nv + p.n_splits - 1) / p.n_splits;
    int s_beg = sp * chunk;
    int s_end = min(nv, s_beg + chunk);
    if (s_beg >= s_end) return;

    device const uint16_t* sc = scores + size_t(t) * size_t(p.score_stride);
    device int* dst = out_top_blocks + size_t(t) * size_t(p.top_k_blocks);
    device uint* cdst = g_cand + size_t(t) * size_t(p.score_stride);

    int v_beg = (s_beg + 3) & ~3;
    int head_end = min(v_beg, s_end);
    for (int blk = s_beg + int(tid); blk < head_end; blk += 256) {
        uint16_t u16 = sc[blk]; uint k1 = uint(u16) >> 7;
        if (k1 > thr1) { uint pos = atomic_fetch_add_explicit(&g_meta[t * 8 + 2], 1u, memory_order_relaxed); if (pos < uint(p.top_k_blocks)) dst[pos] = blk; }
        else if (k1 == thr1) { uint cp = atomic_fetch_add_explicit(&g_meta[t * 8 + 3], 1u, memory_order_relaxed); if (cp < uint(p.score_stride)) cdst[cp] = ((uint(u16) & 127u) << 24) | uint(blk); }
    }
    int v_end = s_end & ~3;
    for (int blk = v_beg + int(tid) * 4; blk < v_end; blk += 256 * 4) {
        ushort4 v = *reinterpret_cast<device const ushort4*>(sc + blk);
        ushort u[4] = {v.x, v.y, v.z, v.w};
        for (int j = 0; j < 4; ++j) {
            uint k1 = uint(u[j]) >> 7;
            if (k1 > thr1) { uint pos = atomic_fetch_add_explicit(&g_meta[t * 8 + 2], 1u, memory_order_relaxed); if (pos < uint(p.top_k_blocks)) dst[pos] = blk + j; }
            else if (k1 == thr1) { uint cp = atomic_fetch_add_explicit(&g_meta[t * 8 + 3], 1u, memory_order_relaxed); if (cp < uint(p.score_stride)) cdst[cp] = ((uint(u[j]) & 127u) << 24) | uint(blk + j); }
        }
    }
    for (int blk = max(v_beg, v_end) + int(tid); blk < s_end; blk += 256) {
        uint16_t u16 = sc[blk]; uint k1 = uint(u16) >> 7;
        if (k1 > thr1) { uint pos = atomic_fetch_add_explicit(&g_meta[t * 8 + 2], 1u, memory_order_relaxed); if (pos < uint(p.top_k_blocks)) dst[pos] = blk; }
        else if (k1 == thr1) { uint cp = atomic_fetch_add_explicit(&g_meta[t * 8 + 3], 1u, memory_order_relaxed); if (cp < uint(p.score_stride)) cdst[cp] = ((uint(u16) & 127u) << 24) | uint(blk); }
    }
}

kernel void mtl_qsa_cand_finish(
    device const uint* g_cand [[buffer(0)]],
    device const uint* g_meta [[buffer(1)]],
    device int* out_top_blocks [[buffer(2)]],
    device int* out_n_sel [[buffer(3)]],
    constant MqsaTopParams& p [[buffer(4)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    int t = int(tgid);
    if (t >= p.b_cnt || g_meta[t * 8 + 0] >= 256u) return;

    uint cur_cnt = g_meta[t * 8 + 2];
    uint cand_cnt = min(g_meta[t * 8 + 3], uint(p.score_stride));
    if (cur_cnt < uint(p.top_k_blocks)) {
        uint rem = uint(p.top_k_blocks) - cur_cnt;
        device const uint* csrc = g_cand + size_t(t) * size_t(p.score_stride);
        device int* dst = out_top_blocks + size_t(t) * size_t(p.top_k_blocks);

        threadgroup atomic_uint sm_h[128];
        threadgroup atomic_uint sm_pos;
        threadgroup uint sm_thr2;
        if (tid < 128) atomic_store_explicit(&sm_h[tid], 0u, memory_order_relaxed);
        if (tid == 0) atomic_store_explicit(&sm_pos, cur_cnt, memory_order_relaxed);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint i = tid; i < cand_cnt; i += 256u) {
            atomic_fetch_add_explicit(&sm_h[csrc[i] >> 24], 1u, memory_order_relaxed);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (tid == 0) {
            uint acc = 0u, thr2 = 0u;
            for (int k = 127; k >= 0; --k) {
                uint c = atomic_load_explicit(&sm_h[k], memory_order_relaxed);
                if (acc + c >= rem) { thr2 = uint(k); break; }
                acc += c;
            }
            sm_thr2 = thr2;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        uint thr2 = sm_thr2;
        for (uint i = tid; i < cand_cnt; i += 256u) {
            uint pack = csrc[i];
            if ((pack >> 24) > thr2) {
                uint pos = atomic_fetch_add_explicit(&sm_pos, 1u, memory_order_relaxed);
                if (pos < uint(p.top_k_blocks)) dst[pos] = int(pack & 0xFFFFFFu);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (atomic_load_explicit(&sm_pos, memory_order_relaxed) < uint(p.top_k_blocks)) {
            for (uint i = tid; i < cand_cnt; i += 256u) {
                if (atomic_load_explicit(&sm_pos, memory_order_relaxed) >= uint(p.top_k_blocks)) break;
                uint pack = csrc[i];
                if ((pack >> 24) == thr2) {
                    uint pos = atomic_fetch_add_explicit(&sm_pos, 1u, memory_order_relaxed);
                    if (pos < uint(p.top_k_blocks)) dst[pos] = int(pack & 0xFFFFFFu);
                }
            }
        }
    }
    if (tid == 0) out_n_sel[t] = p.top_k_blocks;
}

kernel void mtl_qsa_radix_top(
    device const uint16_t* scores [[buffer(0)]],
    device int* out_top_blocks [[buffer(1)]],
    device int* out_n_sel [[buffer(2)]],
    device const int* d_pos0 [[buffer(3)]],
    constant MqsaTopParams& p [[buffer(4)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    int t_sub = int(tgid);
    if (t_sub >= p.b_cnt) return;
    int t_glob = p.t_off + t_sub;
    int pos0 = p.has_dpos ? d_pos0[0] : p.pos0_imm;
    int nv = (p.is_tree ? pos0 : (pos0 + t_glob + 1)) / p.kpool;
    if (nv <= p.top_k_blocks) {
        if (tid == 0) out_n_sel[t_glob] = -1;
        return;
    }

    device const uint16_t* sc = scores + size_t(t_sub) * size_t(p.score_stride);
    device int* dst = out_top_blocks + size_t(t_glob) * size_t(p.top_k_blocks);

    threadgroup atomic_uint sm_h[256];
    threadgroup atomic_uint sm_pos, sm_ncand;
    threadgroup uint sm_thr1, sm_gt1, sm_thr2;
    threadgroup uint sm_cand[2048];
    atomic_store_explicit(&sm_h[tid], 0u, memory_order_relaxed);
    if (tid == 0) {
        atomic_store_explicit(&sm_pos, 0u, memory_order_relaxed);
        atomic_store_explicit(&sm_ncand, 0u, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    int nv4 = nv & ~3;
    for (int b = int(tid) * 4; b < nv4; b += 256 * 4) {
        ushort4 v = *reinterpret_cast<device const ushort4*>(sc + b);
        atomic_fetch_add_explicit(&sm_h[v.x >> 7], 1u, memory_order_relaxed);
        atomic_fetch_add_explicit(&sm_h[v.y >> 7], 1u, memory_order_relaxed);
        atomic_fetch_add_explicit(&sm_h[v.z >> 7], 1u, memory_order_relaxed);
        atomic_fetch_add_explicit(&sm_h[v.w >> 7], 1u, memory_order_relaxed);
    }
    for (int b = nv4 + int(tid); b < nv; b += 256) atomic_fetch_add_explicit(&sm_h[sc[b] >> 7], 1u, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid == 0) {
        uint acc = 0u, thr = 0u;
        for (int k = 255; k >= 0; --k) { uint c = atomic_load_explicit(&sm_h[k], memory_order_relaxed); if (acc + c >= uint(p.top_k_blocks)) { thr = uint(k); break; } acc += c; }
        sm_thr1 = thr; sm_gt1 = acc;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint thr1 = sm_thr1, gt1 = sm_gt1;
    atomic_store_explicit(&sm_h[tid], 0u, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (int b = int(tid) * 4; b < nv4; b += 256 * 4) {
        ushort4 v = *reinterpret_cast<device const ushort4*>(sc + b);
        ushort u[4] = {v.x, v.y, v.z, v.w};
        for (int j = 0; j < 4; ++j) {
            uint k1 = uint(u[j]) >> 7;
            if (k1 > thr1) { uint pos = atomic_fetch_add_explicit(&sm_pos, 1u, memory_order_relaxed); if (pos < uint(p.top_k_blocks)) dst[pos] = b + j; }
            else if (k1 == thr1) { uint k2 = uint(u[j]) & 127u; atomic_fetch_add_explicit(&sm_h[k2], 1u, memory_order_relaxed); uint ci = atomic_fetch_add_explicit(&sm_ncand, 1u, memory_order_relaxed); if (ci < 2048u) sm_cand[ci] = (k2 << 24) | uint(b + j); }
        }
    }
    for (int b = nv4 + int(tid); b < nv; b += 256) {
        uint16_t u16 = sc[b]; uint k1 = uint(u16) >> 7;
        if (k1 > thr1) { uint pos = atomic_fetch_add_explicit(&sm_pos, 1u, memory_order_relaxed); if (pos < uint(p.top_k_blocks)) dst[pos] = b; }
        else if (k1 == thr1) { uint k2 = uint(u16) & 127u; atomic_fetch_add_explicit(&sm_h[k2], 1u, memory_order_relaxed); uint ci = atomic_fetch_add_explicit(&sm_ncand, 1u, memory_order_relaxed); if (ci < 2048u) sm_cand[ci] = (k2 << 24) | uint(b); }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid == 0) {
        uint rem = uint(p.top_k_blocks) - gt1, acc = 0u, thr2 = 0u;
        for (int k = 127; k >= 0; --k) { uint c = atomic_load_explicit(&sm_h[k], memory_order_relaxed); if (acc + c >= rem) { thr2 = uint(k); break; } acc += c; }
        sm_thr2 = thr2;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint thr2 = sm_thr2;
    uint n_cand = atomic_load_explicit(&sm_ncand, memory_order_relaxed);
    if (n_cand <= 2048u) {
        for (uint i = tid; i < n_cand; i += 256u) {
            uint pack = sm_cand[i];
            if ((pack >> 24) > thr2) { uint pos = atomic_fetch_add_explicit(&sm_pos, 1u, memory_order_relaxed); if (pos < uint(p.top_k_blocks)) dst[pos] = int(pack & 0xFFFFFFu); }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (atomic_load_explicit(&sm_pos, memory_order_relaxed) < uint(p.top_k_blocks)) {
            for (uint i = tid; i < n_cand; i += 256u) {
                if (atomic_load_explicit(&sm_pos, memory_order_relaxed) >= uint(p.top_k_blocks)) break;
                uint pack = sm_cand[i];
                if ((pack >> 24) == thr2) { uint pos = atomic_fetch_add_explicit(&sm_pos, 1u, memory_order_relaxed); if (pos < uint(p.top_k_blocks)) dst[pos] = int(pack & 0xFFFFFFu); }
            }
        }
    } else {
        for (int b = int(tid); b < nv; b += 256) { uint16_t u16 = sc[b]; if ((uint(u16) >> 7) == thr1 && (uint(u16) & 127u) > thr2) { uint pos = atomic_fetch_add_explicit(&sm_pos, 1u, memory_order_relaxed); if (pos < uint(p.top_k_blocks)) dst[pos] = b; } }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (atomic_load_explicit(&sm_pos, memory_order_relaxed) < uint(p.top_k_blocks)) {
            for (int b = int(tid); b < nv; b += 256) { if (atomic_load_explicit(&sm_pos, memory_order_relaxed) >= uint(p.top_k_blocks)) break; uint16_t u16 = sc[b]; if ((uint(u16) >> 7) == thr1 && (uint(u16) & 127u) == thr2) { uint pos = atomic_fetch_add_explicit(&sm_pos, 1u, memory_order_relaxed); if (pos < uint(p.top_k_blocks)) dst[pos] = b; } }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0) out_n_sel[t_glob] = p.top_k_blocks;
}

kernel void mtl_qsa_group_union8(
    device const int* top_blocks [[buffer(0)]],
    device const int* n_sel [[buffer(1)]],
    device uint* grp_union [[buffer(2)]],
    device int* grp_union_cnt [[buffer(3)]],
    constant MqsaTopParams& p [[buffer(4)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    int grp = int(tgid);
    int t0 = grp * 8;
    if (t0 >= p.b_cnt) return;
    int ng = min(8, p.b_cnt - t0);

    threadgroup int sm_dense;
    if (tid == 0) {
        int d = 0;
        for (int g = 0; g < ng; ++g) if (n_sel[t0 + g] <= 0) { d = 1; break; }
        sm_dense = d;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sm_dense) {
        if (tid == 0) grp_union_cnt[grp] = -1;
        return;
    }

    threadgroup atomic_uint sm_ht[6144];
    threadgroup atomic_uint sm_cnt;
    for (uint i = tid; i < 6144u; i += 256u) atomic_store_explicit(&sm_ht[i], 0xFFFFFFFFu, memory_order_relaxed);
    if (tid == 0) atomic_store_explicit(&sm_cnt, 0u, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (int g = 0; g < ng; ++g) {
        int ns = n_sel[t0 + g];
        device const int* src = top_blocks + size_t(t0 + g) * size_t(p.top_k_blocks);
        uint bit = 1u << uint(g);
        for (int i = int(tid); i < ns; i += 256) {
            uint blk = uint(src[i]);
            uint key = blk << 8;
            uint h = (blk * 2654435761u) % 6144u;
            for (uint step = 0; step < 6144u; ++step) {
                uint slot = h + step;
                if (slot >= 6144u) slot -= 6144u;
                uint cur = atomic_load_explicit(&sm_ht[slot], memory_order_relaxed);
                while (cur == 0xFFFFFFFFu) {
                    if (atomic_compare_exchange_weak_explicit(&sm_ht[slot], &cur, key | bit, memory_order_relaxed, memory_order_relaxed)) {
                        cur = key | bit;
                        break;
                    }
                }
                if ((cur & 0xFFFFFF00u) == key) {
                    if ((cur & bit) == 0u) atomic_fetch_or_explicit(&sm_ht[slot], bit, memory_order_relaxed);
                    break;
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    device uint* out_u = grp_union + size_t(grp) * 4096ul;
    for (uint i = tid; i < 6144u; i += 256u) {
        uint v = atomic_load_explicit(&sm_ht[i], memory_order_relaxed);
        if (v != 0xFFFFFFFFu) {
            uint idx = atomic_fetch_add_explicit(&sm_cnt, 1u, memory_order_relaxed);
            if (idx < 4096u) out_u[idx] = v;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0) {
        uint c = atomic_load_explicit(&sm_cnt, memory_order_relaxed);
        grp_union_cnt[grp] = int(min(c, 4096u));
    }
}

kernel void mtl_qsa_gqa_f16_b1_dh256(
    device const float* Q [[buffer(0)]],
    device const half* K_cache [[buffer(1)]],
    device const half* V_cache [[buffer(2)]],
    device const int* top_blocks [[buffer(3)]],
    device const int* n_sel [[buffer(4)]],
    device float* sk_m [[buffer(5)]],
    device float* sk_l [[buffer(6)]],
    device float* sk_o [[buffer(7)]],
    device const int* d_pos0 [[buffer(8)]],
    constant MqsaAttnParams& p [[buffer(9)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    int kh = int(tgid.x);
    int sp = int(tgid.y);
    int gqa = p.n_head / p.n_head_kv;
    uint wid = tid >> 5;
    uint lane = tid & 31;
    if (kh >= p.n_head_kv) return;
    bool vq = (int(wid) < gqa);
    int h = vq ? (kh * gqa + int(wid)) : 0;

    int pos0 = p.has_dpos ? d_pos0[0] : p.pos0_imm;
    int end_tok = pos0 + 1;
    int nv_t = end_tok / p.kpool;
    int nsel = n_sel[0];
    bool use_sparse = (nsel > 0);
    float q_scale = 0.0625f * (p.softcap > 0.0f ? 1.0f : MQSA_LOG2E);
    size_t stride_kv = size_t(p.n_head_kv) * 256ul;
    uint d8 = lane * 8;

    float4 qr0 = float4(0.0f), qr1 = float4(0.0f);
    float4 oa0 = float4(0.0f), oa1 = float4(0.0f);
    if (vq) {
        device const float4* qp = reinterpret_cast<device const float4*>(Q + size_t(h) * 256ul + d8);
        qr0 = qp[0] * q_scale;
        qr1 = qp[1] * q_scale;
    }
    float mq = -1e30f, lq = 0.0f;

    threadgroup half4 sm_k[16][64];
    threadgroup int sm_tpos[16];
    threadgroup atomic_uint sm_vneed;

    int n_iter_end = use_sparse ? nsel : end_tok;
    int chunk = (n_iter_end + p.n_splits - 1) / p.n_splits;
    int beg = sp * chunk;
    int end = min(n_iter_end, beg + chunk);
    int step = use_sparse ? (16 / p.kpool) : 16;
    bool has_tail = (use_sparse && sp == 0 && (nv_t * p.kpool < end_tok));

    for (int phase = 0; phase < (has_tail ? 2 : 1); ++phase) {
        int l_beg = (phase == 0) ? beg : (nv_t * p.kpool);
        int l_end = (phase == 0) ? end : end_tok;
        int l_step = (phase == 0) ? step : 16;
        for (int idx = l_beg; idx < l_end; idx += l_step) {
            int n_kv;
            if (phase == 0 && use_sparse) {
                int nb = min(l_step, l_end - idx);
                n_kv = nb * p.kpool;
                if (tid < 16) {
                    int bl = int(tid) / p.kpool, sb = int(tid) % p.kpool;
                    sm_tpos[tid] = (bl < nb) ? (top_blocks[idx + bl] * p.kpool + sb) : -1;
                }
            } else {
                n_kv = min(16, l_end - idx);
                if (tid < 16) sm_tpos[tid] = (int(tid) < n_kv) ? (idx + int(tid)) : -1;
            }
            if (tid == 0) atomic_store_explicit(&sm_vneed, 0u, memory_order_relaxed);
            threadgroup_barrier(mem_flags::mem_threadgroup);

            for (int sub = 0; sub < 2; ++sub) {
                int tk = int(wid) + sub * 8;
                int ks = (tk < n_kv) ? sm_tpos[tk] : -1;
                if (ks >= 0) {
                    device const half4* kp = reinterpret_cast<device const half4*>(K_cache + size_t(ks) * stride_kv + size_t(kh) * 256ul + d8);
                    sm_k[tk][lane * 2 + 0] = kp[0];
                    sm_k[tk][lane * 2 + 1] = kp[1];
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            float sc[16];
            float tmax = -1e30f;
            if (vq) {
                for (int tk = 0; tk < n_kv; ++tk) {
                    if (sm_tpos[tk] >= 0) {
                        float acc = dot(qr0, float4(sm_k[tk][lane * 2 + 0])) + dot(qr1, float4(sm_k[tk][lane * 2 + 1]));
                        acc = simd_sum(acc);
                        if (p.softcap > 0.0f) acc = p.softcap * tanh(acc / p.softcap) * MQSA_LOG2E;
                        sc[tk] = acc;
                        tmax = max(tmax, acc);
                    } else sc[tk] = -1e30f;
                }
            }
            float m_new = max(mq, tmax);
            uint my_need = 0u;
            if (vq && tmax > -1e29f && tmax >= m_new - 24.0f) {
                float thr = m_new - 24.0f;
                for (int tk = 0; tk < n_kv; ++tk) if (sc[tk] >= thr) my_need |= (1u << uint(tk));
            }
            if (lane == 0 && my_need) atomic_fetch_or_explicit(&sm_vneed, my_need, memory_order_relaxed);
            threadgroup_barrier(mem_flags::mem_threadgroup);

            uint vneed = atomic_load_explicit(&sm_vneed, memory_order_relaxed);
            if (vneed == 0u) continue;
            for (int sub = 0; sub < 2; ++sub) {
                int tk = int(wid) + sub * 8;
                int ks = (tk < n_kv) ? sm_tpos[tk] : -1;
                if (ks >= 0 && ((vneed >> uint(tk)) & 1u)) {
                    device const half4* vp = reinterpret_cast<device const half4*>(V_cache + size_t(ks) * stride_kv + size_t(kh) * 256ul + d8);
                    sm_k[tk][lane * 2 + 0] = vp[0];
                    sm_k[tk][lane * 2 + 1] = vp[1];
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (vq && my_need) {
                float alpha = (mq > -1e29f) ? ((m_new > mq) ? exp2(mq - m_new) : 1.0f) : 0.0f;
                oa0 *= alpha; oa1 *= alpha;
                float ls = 0.0f;
                for (int tk = 0; tk < n_kv; ++tk) {
                    if ((my_need >> uint(tk)) & 1u) {
                        float w = exp2(sc[tk] - m_new);
                        ls += w;
                        oa0 = fma(w, float4(sm_k[tk][lane * 2 + 0]), oa0);
                        oa1 = fma(w, float4(sm_k[tk][lane * 2 + 1]), oa1);
                    }
                }
                lq = lq * alpha + ls;
                mq = m_new;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    if (vq) {
        size_t sidx = size_t(h) * size_t(p.n_splits) + size_t(sp);
        if (lane == 0) { sk_m[sidx] = mq; sk_l[sidx] = lq; }
        if (lq > 0.0f) {
            device float4* op = reinterpret_cast<device float4*>(sk_o + sidx * 256ul + d8);
            op[0] = oa0;
            op[1] = oa1;
        }
    }
}

kernel void mtl_qsa_gqa_f16_union8_dh256(
    device const float* Q [[buffer(0)]],
    device const half* K_cache [[buffer(1)]],
    device const half* V_cache [[buffer(2)]],
    device const ulong* d_tree_anc [[buffer(3)]],
    device const uint* grp_union [[buffer(4)]],
    device const int* grp_union_cnt [[buffer(5)]],
    device float* sk_m [[buffer(6)]],
    device float* sk_l [[buffer(7)]],
    device float* sk_o [[buffer(8)]],
    device float* out [[buffer(9)]],
    device const int* d_pos0 [[buffer(10)]],
    constant MqsaAttnParams& p [[buffer(11)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    int gqa = p.n_head / p.n_head_kv;
    int h = int(tgid.x);
    int kh = h / gqa;
    int grp = int(tgid.y);
    int sp = (p.n_splits > 1) ? int(tgid.z) : 0;
    int t_blk = grp * 8;
    if (h >= p.n_head || t_blk >= p.b_cnt) return;

    uint wid = tid >> 5;
    uint lane = tid & 31;
    int q_idx = t_blk + int(wid);
    bool vq = (q_idx < p.b_cnt);
    int pos0 = p.has_dpos ? d_pos0[0] : p.pos0_imm;
    int q_pos = pos0 + q_idx;
    int ng = min(8, p.b_cnt - t_blk);
    int max_end_tok = p.is_tree ? (pos0 + p.b_cnt) : (pos0 + t_blk + ng);
    ulong anc = (vq && p.is_tree && p.has_anc) ? d_tree_anc[q_idx] : ~0ul;
    float q_scale = 0.0625f * (p.softcap > 0.0f ? 1.0f : MQSA_LOG2E);
    size_t stride_q = size_t(p.n_head) * 256ul;
    size_t stride_kv = size_t(p.n_head_kv) * 256ul;
    uint d8 = lane * 8;

    float4 qr0 = float4(0.0f), qr1 = float4(0.0f);
    float4 oa0 = float4(0.0f), oa1 = float4(0.0f);
    if (vq) {
        device const float4* qp = reinterpret_cast<device const float4*>(Q + size_t(q_idx) * stride_q + size_t(h) * 256ul + d8);
        qr0 = qp[0] * q_scale;
        qr1 = qp[1] * q_scale;
    }
    float mq = -1e30f, lq = 0.0f;

    threadgroup half4 sm_k[16][64];
    threadgroup int sm_tpos[16];
    threadgroup uchar sm_tmask[16];
    threadgroup atomic_uint sm_vneed;
    uchar my_bit = uchar(1u << wid);

    int ucnt = grp_union_cnt[grp];
    bool use_sparse = (ucnt >= 0);
    int n_iter_end = use_sparse ? ucnt : max_end_tok;
    int chunk = (p.n_splits > 1) ? ((n_iter_end + p.n_splits - 1) / p.n_splits) : n_iter_end;
    int beg = (p.n_splits > 1) ? (sp * chunk) : 0;
    int end = (p.n_splits > 1) ? min(n_iter_end, beg + chunk) : n_iter_end;
    int step = use_sparse ? (16 / p.kpool) : 16;
    int tail_beg = p.is_tree ? ((pos0 / p.kpool) * p.kpool) : (((pos0 + t_blk + 1) / p.kpool) * p.kpool);
    bool has_tail = (use_sparse && sp == 0 && tail_beg < max_end_tok);
    device const uint* usrc = grp_union + size_t(grp) * 4096ul;

    for (int phase = 0; phase < (has_tail ? 2 : 1); ++phase) {
        int l_beg = (phase == 0) ? beg : tail_beg;
        int l_end = (phase == 0) ? end : max_end_tok;
        int l_step = (phase == 0) ? step : 16;
        bool check_mask = use_sparse;
        for (int idx = l_beg; idx < l_end; idx += l_step) {
            int n_kv;
            if (phase == 0 && use_sparse) {
                int nb = min(l_step, l_end - idx);
                n_kv = nb * p.kpool;
                if (tid < 16) {
                    int bl = int(tid) / p.kpool, sb = int(tid) % p.kpool;
                    if (bl < nb) {
                        uint e = usrc[idx + bl];
                        sm_tpos[tid] = int((e >> 8) * uint(p.kpool) + uint(sb));
                        sm_tmask[tid] = uchar(e & 0xFFu);
                    } else { sm_tpos[tid] = -1; sm_tmask[tid] = 0u; }
                }
            } else if (phase == 1) {
                n_kv = min(16, l_end - idx);
                if (tid < 16) {
                    int ks = (int(tid) < n_kv) ? (idx + int(tid)) : -1;
                    sm_tpos[tid] = ks;
                    if (p.is_tree) sm_tmask[tid] = 0xFFu;
                    else {
                        uchar m = 0u;
                        if (ks >= 0) {
                            for (int g = 0; g < ng; ++g) {
                                int nv_g = (pos0 + t_blk + g + 1) / p.kpool;
                                if (ks >= nv_g * p.kpool && ks <= pos0 + t_blk + g) m |= uchar(1u << uint(g));
                            }
                        }
                        sm_tmask[tid] = m;
                    }
                }
            } else {
                n_kv = min(16, l_end - idx);
                if (tid < 16) sm_tpos[tid] = (int(tid) < n_kv) ? (idx + int(tid)) : -1;
            }
            if (tid == 0) atomic_store_explicit(&sm_vneed, 0u, memory_order_relaxed);
            threadgroup_barrier(mem_flags::mem_threadgroup);

            for (int sub = 0; sub < 2; ++sub) {
                int tk = int(wid) + sub * 8;
                int ks = (tk < n_kv) ? sm_tpos[tk] : -1;
                if (ks >= 0) {
                    device const half4* kp = reinterpret_cast<device const half4*>(K_cache + size_t(ks) * stride_kv + size_t(kh) * 256ul + d8);
                    sm_k[tk][lane * 2 + 0] = kp[0];
                    sm_k[tk][lane * 2 + 1] = kp[1];
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            float sc[16];
            float tmax = -1e30f;
            if (vq) {
                for (int tk = 0; tk < n_kv; ++tk) {
                    int ks = sm_tpos[tk];
                    bool ok = (ks >= 0);
                    if (ok && check_mask && ((sm_tmask[tk] & my_bit) == 0u)) ok = false;
                    if (ok) {
                        if (p.is_tree) { if (ks >= pos0 && (((anc >> ulong(ks - pos0)) & 1ul) == 0ul)) ok = false; }
                        else { if (ks > q_pos) ok = false; }
                    }
                    if (ok) {
                        float acc = dot(qr0, float4(sm_k[tk][lane * 2 + 0])) + dot(qr1, float4(sm_k[tk][lane * 2 + 1]));
                        acc = simd_sum(acc);
                        if (p.softcap > 0.0f) acc = p.softcap * tanh(acc / p.softcap) * MQSA_LOG2E;
                        sc[tk] = acc;
                        tmax = max(tmax, acc);
                    } else sc[tk] = -1e30f;
                }
            }
            float m_new = max(mq, tmax);
            uint my_need = 0u;
            if (vq && tmax > -1e29f && tmax >= m_new - 24.0f) {
                float thr = m_new - 24.0f;
                for (int tk = 0; tk < n_kv; ++tk) if (sc[tk] >= thr) my_need |= (1u << uint(tk));
            }
            if (lane == 0 && my_need) atomic_fetch_or_explicit(&sm_vneed, my_need, memory_order_relaxed);
            threadgroup_barrier(mem_flags::mem_threadgroup);

            uint vneed = atomic_load_explicit(&sm_vneed, memory_order_relaxed);
            if (vneed == 0u) continue;
            for (int sub = 0; sub < 2; ++sub) {
                int tk = int(wid) + sub * 8;
                int ks = (tk < n_kv) ? sm_tpos[tk] : -1;
                if (ks >= 0 && ((vneed >> uint(tk)) & 1u)) {
                    device const half4* vp = reinterpret_cast<device const half4*>(V_cache + size_t(ks) * stride_kv + size_t(kh) * 256ul + d8);
                    sm_k[tk][lane * 2 + 0] = vp[0];
                    sm_k[tk][lane * 2 + 1] = vp[1];
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (vq && my_need) {
                float alpha = (mq > -1e29f) ? ((m_new > mq) ? exp2(mq - m_new) : 1.0f) : 0.0f;
                oa0 *= alpha; oa1 *= alpha;
                float ls = 0.0f;
                for (int tk = 0; tk < n_kv; ++tk) {
                    if ((my_need >> uint(tk)) & 1u) {
                        float w = exp2(sc[tk] - m_new);
                        ls += w;
                        oa0 = fma(w, float4(sm_k[tk][lane * 2 + 0]), oa0);
                        oa1 = fma(w, float4(sm_k[tk][lane * 2 + 1]), oa1);
                    }
                }
                lq = lq * alpha + ls;
                mq = m_new;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    if (vq) {
        if (p.n_splits > 1) {
            size_t sidx = (size_t(q_idx) * p.n_head + h) * size_t(p.n_splits) + size_t(sp);
            if (lane == 0) { sk_m[sidx] = mq; sk_l[sidx] = lq; }
            if (lq > 0.0f) {
                device float4* op = reinterpret_cast<device float4*>(sk_o + sidx * 256ul + d8);
                op[0] = oa0;
                op[1] = oa1;
            }
        } else {
            float inv_l = (lq > 0.0f) ? (1.0f / lq) : 0.0f;
            device float4* op = reinterpret_cast<device float4*>(out + size_t(q_idx) * stride_q + size_t(h) * 256ul + d8);
            op[0] = oa0 * inv_l;
            op[1] = oa1 * inv_l;
        }
    }
}

kernel void mtl_qsa_gqa_f16_union8_mma_dh256(
    device const float* Q [[buffer(0)]],
    device const half* K_cache [[buffer(1)]],
    device const half* V_cache [[buffer(2)]],
    device const ulong* d_tree_anc [[buffer(3)]],
    device const uint* grp_union [[buffer(4)]],
    device const int* grp_union_cnt [[buffer(5)]],
    device float* out [[buffer(6)]],
    device const int* d_pos0 [[buffer(7)]],
    constant MqsaAttnParams& p [[buffer(8)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]]
) {
    int gqa = p.n_head / p.n_head_kv;
    int h = int(tgid.x);
    int kh = h / gqa;
    int grp = int(tgid.y);
    int t_blk = grp * 8;
    if (h >= p.n_head || t_blk >= p.b_cnt) return;

    int ng = min(8, p.b_cnt - t_blk);
    int pos0 = p.has_dpos ? d_pos0[0] : p.pos0_imm;
    int max_end_tok = p.is_tree ? (pos0 + p.b_cnt) : (pos0 + t_blk + ng);
    float scale = 0.0625f;
    size_t stride_q = size_t(p.n_head) * 256ul;
    size_t stride_kv = size_t(p.n_head_kv) * 256ul;

    threadgroup half smQ[8][256];
    threadgroup half smKV[32][72];
    threadgroup half smP[8][32];
    threadgroup float smO[8][256];
    threadgroup float smM[8];
    threadgroup float smL[8];
    threadgroup int sm_tpos[32];
    threadgroup uchar sm_tmask[32];
    threadgroup atomic_uint sm_vneed;
    threadgroup float* smS = reinterpret_cast<threadgroup float*>(&smKV[0][0]);

    for (int idx = int(tid); idx < 8 * 64; idx += 128) {
        int m = idx >> 6;
        int d4 = idx & 63;
        threadgroup half4* dq = reinterpret_cast<threadgroup half4*>(&smQ[m][d4 * 4]);
        if (m < ng) {
            device const float4* sq = reinterpret_cast<device const float4*>(
                Q + size_t(t_blk + m) * stride_q + size_t(h) * 256ul + ulong(d4 * 4));
            dq[0] = half4(sq[0]);
        } else {
            dq[0] = half4(0.0h);
        }
    }
    for (int idx = int(tid); idx < 8 * 256; idx += 128) smO[idx >> 8][idx & 255] = 0.0f;
    if (tid < 8u) { smM[tid] = -1e30f; smL[tid] = 0.0f; }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    int ucnt = grp_union_cnt[grp];
    bool use_sparse = (ucnt >= 0);
    int n_iter_end = use_sparse ? ucnt : max_end_tok;
    int step = use_sparse ? (32 / p.kpool) : 32;
    int tail_beg = p.is_tree ? ((pos0 / p.kpool) * p.kpool) : (((pos0 + t_blk + 1) / p.kpool) * p.kpool);
    bool has_tail = (use_sparse && tail_beg < max_end_tok);
    device const uint* usrc = grp_union + size_t(grp) * 4096ul;
    uint sg_n = sg * 8u;
    int d0 = int(sg) * 16;

    for (int phase = 0; phase < (has_tail ? 2 : 1); ++phase) {
        int l_beg = (phase == 0) ? 0 : tail_beg;
        int l_end = (phase == 0) ? n_iter_end : max_end_tok;
        int l_step = (phase == 0) ? step : 32;
        bool check_mask = use_sparse;
        for (int idx = l_beg; idx < l_end; idx += l_step) {
            int n_kv;
            if (phase == 0 && use_sparse) {
                int nb = min(l_step, l_end - idx);
                n_kv = nb * p.kpool;
                if (tid < 32u) {
                    int bl = int(tid) / p.kpool, sb = int(tid) % p.kpool;
                    if (bl < nb) {
                        uint e = usrc[idx + bl];
                        sm_tpos[tid] = int((e >> 8) * uint(p.kpool) + uint(sb));
                        sm_tmask[tid] = uchar(e & 0xFFu);
                    } else { sm_tpos[tid] = -1; sm_tmask[tid] = 0u; }
                }
            } else if (phase == 1) {
                n_kv = min(32, l_end - idx);
                if (tid < 32u) {
                    int ks = (int(tid) < n_kv) ? (idx + int(tid)) : -1;
                    sm_tpos[tid] = ks;
                    if (p.is_tree) sm_tmask[tid] = 0xFFu;
                    else {
                        uchar m = 0u;
                        if (ks >= 0) {
                            for (int g = 0; g < ng; ++g) {
                                int nv_g = (pos0 + t_blk + g + 1) / p.kpool;
                                if (ks >= nv_g * p.kpool && ks <= pos0 + t_blk + g) m |= uchar(1u << uint(g));
                            }
                        }
                        sm_tmask[tid] = m;
                    }
                }
            } else {
                n_kv = min(32, l_end - idx);
                if (tid < 32u) sm_tpos[tid] = (int(tid) < n_kv) ? (idx + int(tid)) : -1;
            }
            if (tid == 0u) atomic_store_explicit(&sm_vneed, 0u, memory_order_relaxed);
            threadgroup_barrier(mem_flags::mem_threadgroup);

            simdgroup_float8x8 s0(0.0f);
            for (int qd = 0; qd < 4; ++qd) {
                int d_off = qd * 64;
                for (int li = int(tid); li < 32 * 16; li += 128) {
                    int j = li >> 4;
                    int d4 = li & 15;
                    threadgroup half4* dk = reinterpret_cast<threadgroup half4*>(&smKV[j][d4 * 4]);
                    int ks = (j < n_kv) ? sm_tpos[j] : -1;
                    if (ks >= 0) {
                        device const half4* sk = reinterpret_cast<device const half4*>(
                            K_cache + size_t(ks) * stride_kv + size_t(kh) * 256ul + ulong(d_off + d4 * 4));
                        dk[0] = sk[0];
                    } else {
                        dk[0] = half4(0.0h);
                    }
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                for (int kk = 0; kk < 64; kk += 8) {
                    simdgroup_half8x8 qa, ka;
                    simdgroup_load(qa, &smQ[0][d_off + kk], 256);
                    simdgroup_load(ka, &smKV[sg_n][kk], 72, ulong2(0), true);
                    simdgroup_multiply_accumulate(s0, qa, ka, s0);
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
            simdgroup_store(s0, smS + sg_n, 32);
            threadgroup_barrier(mem_flags::mem_threadgroup);

            for (int m = int(sg); m < ng; m += 4) {
                int q_idx = t_blk + m;
                int q_pos = pos0 + q_idx;
                int ks = (int(lane) < n_kv) ? sm_tpos[lane] : -1;
                bool ok = (ks >= 0);
                if (ok && check_mask && ((sm_tmask[lane] & uchar(1u << uint(m))) == 0u)) ok = false;
                if (ok) {
                    if (p.is_tree) {
                        ulong anc = p.has_anc ? d_tree_anc[q_idx] : ~0ul;
                        if (ks >= pos0 && (((anc >> ulong(ks - pos0)) & 1ul) == 0ul)) ok = false;
                    } else {
                        if (ks > q_pos) ok = false;
                    }
                }
                float sc = ok ? (smS[m * 32 + int(lane)] * scale) : -1e30f;
                if (ok && p.softcap > 0.0f) sc = p.softcap * tanh(sc / p.softcap);
                float sc_l2 = ok ? (sc * MQSA_LOG2E) : -1e30f;
                float row_m = simd_max(sc_l2);
                float old_m = smM[m];
                float new_m = max(old_m, row_m);
                bool need = (row_m > -1e29f) && (row_m >= new_m - 24.0f);
                if (need) {
                    if (lane == 0u) atomic_fetch_or_explicit(&sm_vneed, 1u, memory_order_relaxed);
                    float alpha = (old_m > -1e29f) ? ((new_m > old_m) ? exp2(old_m - new_m) : 1.0f) : 0.0f;
                    float pv = (ok && sc_l2 >= new_m - 24.0f) ? exp2(sc_l2 - new_m) : 0.0f;
                    float row_l = simd_sum(pv);
                    smP[m][lane] = half(pv);
                    if (lane == 0u) {
                        smM[m] = new_m;
                        smL[m] = smL[m] * alpha + row_l;
                    }
                    if (alpha != 1.0f) {
                        for (int d = int(lane); d < 256; d += 32) smO[m][d] *= alpha;
                    }
                } else {
                    smP[m][lane] = 0.0h;
                }
            }
            for (int m = ng + int(sg); m < 8; m += 4) smP[m][lane] = 0.0h;
            threadgroup_barrier(mem_flags::mem_threadgroup);

            if (atomic_load_explicit(&sm_vneed, memory_order_relaxed) == 0u) continue;
            for (int qd = 0; qd < 4; ++qd) {
                int d_off = qd * 64;
                for (int li = int(tid); li < 32 * 16; li += 128) {
                    int j = li >> 4;
                    int d4 = li & 15;
                    threadgroup half4* dv = reinterpret_cast<threadgroup half4*>(&smKV[j][d4 * 4]);
                    int ks = (j < n_kv) ? sm_tpos[j] : -1;
                    if (ks >= 0) {
                        device const half4* sv = reinterpret_cast<device const half4*>(
                            V_cache + size_t(ks) * stride_kv + size_t(kh) * 256ul + ulong(d_off + d4 * 4));
                        dv[0] = sv[0];
                    } else {
                        dv[0] = half4(0.0h);
                    }
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                simdgroup_float8x8 o0, o1;
                simdgroup_load(o0, &smO[0][d_off + d0], 256);
                simdgroup_load(o1, &smO[0][d_off + d0 + 8], 256);
                for (int kk = 0; kk < 32; kk += 8) {
                    simdgroup_half8x8 pm, v0, v1;
                    simdgroup_load(pm, &smP[0][kk], 32);
                    simdgroup_load(v0, &smKV[kk][d0], 72);
                    simdgroup_load(v1, &smKV[kk][d0 + 8], 72);
                    simdgroup_multiply_accumulate(o0, pm, v0, o0);
                    simdgroup_multiply_accumulate(o1, pm, v1, o1);
                }
                simdgroup_store(o0, &smO[0][d_off + d0], 256);
                simdgroup_store(o1, &smO[0][d_off + d0 + 8], 256);
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
        }
    }

    for (int idx = int(tid); idx < ng * 256; idx += 128) {
        int m = idx >> 8;
        int d = idx & 255;
        float inv_l = (smL[m] > 0.0f) ? (1.0f / smL[m]) : 0.0f;
        out[size_t(t_blk + m) * stride_q + size_t(h) * 256ul + ulong(d)] = smO[m][d] * inv_l;
    }
}

kernel void mtl_qsa_gqa_tq_b1_dh256(
    device const float* Q [[buffer(0)]],
    device const uint* k_tq [[buffer(1)]],
    device const uint* v_tq [[buffer(2)]],
    device const int* top_blocks [[buffer(3)]],
    device const int* n_sel [[buffer(4)]],
    device float* sk_m [[buffer(5)]],
    device float* sk_l [[buffer(6)]],
    device float* sk_o [[buffer(7)]],
    device const int* d_pos0 [[buffer(8)]],
    constant MqsaAttnParams& p [[buffer(9)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    int kh = int(tgid.x);
    int sp = int(tgid.y);
    int gqa = p.n_head / p.n_head_kv;
    uint wid = tid >> 5;
    uint lane = tid & 31;
    if (kh >= p.n_head_kv) return;
    bool vq = (int(wid) < gqa);
    int h = vq ? (kh * gqa + int(wid)) : 0;

    int pos0 = p.has_dpos ? d_pos0[0] : p.pos0_imm;
    int end_tok = pos0 + 1;
    int nv_t = end_tok / p.kpool;
    int nsel = n_sel[0];
    bool use_sparse = (nsel > 0);
    const float inv_sqrt_d = 0.0625f;
    float q_scale = inv_sqrt_d * (p.softcap > 0.0f ? 1.0f : MQSA_LOG2E);
    uint lmask = 1u << lane;
    int kw = 1 + 8 * (p.bits + 1);
    int vw = 1 + 8 * p.bits;

    float q1[8], q2[8], oa[8];
    for (int i = 0; i < 8; ++i) {
        int d = int(lane) * 8 + i;
        q1[i] = vq ? (Q[size_t(h) * 256ul + d] * q_scale * mqsa_sign(d, 0x51a7c3d9u)) : 0.0f;
        oa[i] = 0.0f;
    }
    if (vq) {
        mqsa_fwht_sg8(q1, lane, inv_sqrt_d);
        for (int i = 0; i < 8; ++i) q2[i] = q1[i] * mqsa_sign(int(lane) * 8 + i, 0xa3f19b27u);
        mqsa_fwht_sg8(q2, lane, inv_sqrt_d);
    } else {
        for (int i = 0; i < 8; ++i) q2[i] = 0.0f;
    }
    float mq = -1e30f, lq = 0.0f;

    threadgroup half sm_km[16][256];
    threadgroup half sm_kr[16][256];
    threadgroup int sm_tpos[16];
    threadgroup atomic_uint sm_vneed;

    int n_iter_end = use_sparse ? nsel : end_tok;
    int chunk = (n_iter_end + p.n_splits - 1) / p.n_splits;
    int beg = sp * chunk;
    int end = min(n_iter_end, beg + chunk);
    int step = use_sparse ? (16 / p.kpool) : 16;
    bool has_tail = (use_sparse && sp == 0 && (nv_t * p.kpool < end_tok));

    for (int phase = 0; phase < (has_tail ? 2 : 1); ++phase) {
        int l_beg = (phase == 0) ? beg : (nv_t * p.kpool);
        int l_end = (phase == 0) ? end : end_tok;
        int l_step = (phase == 0) ? step : 16;
        for (int idx = l_beg; idx < l_end; idx += l_step) {
            int n_kv;
            if (phase == 0 && use_sparse) {
                int nb = min(l_step, l_end - idx);
                n_kv = nb * p.kpool;
                if (tid < 16) {
                    int bl = int(tid) / p.kpool, sb = int(tid) % p.kpool;
                    sm_tpos[tid] = (bl < nb) ? (top_blocks[idx + bl] * p.kpool + sb) : -1;
                }
            } else {
                n_kv = min(16, l_end - idx);
                if (tid < 16) sm_tpos[tid] = (int(tid) < n_kv) ? (idx + int(tid)) : -1;
            }
            if (tid == 0) atomic_store_explicit(&sm_vneed, 0u, memory_order_relaxed);
            threadgroup_barrier(mem_flags::mem_threadgroup);

            for (int sub = 0; sub < 2; ++sub) {
                int tk = int(wid) + sub * 8;
                int ks = (tk < n_kv) ? sm_tpos[tk] : -1;
                if (ks >= 0) {
                    device const uint* kp = k_tq + (size_t(ks) * p.n_head_kv + kh) * kw;
                    half2 kh2 = as_type<half2>(kp[0]);
                    float sk = float(kh2.x), sr = float(kh2.y);
                    half hsr = half(sr), hnsr = half(-sr);
                    for (int i = 0; i < 8; ++i) {
                        int b0 = 1 + i * p.bits;
                        float cv = (p.bits == 3)
                            ? mqsatq3_dec(kp[b0], kp[b0 + 1], kp[b0 + 2], lmask)
                            : MQSATQ4_C[((kp[b0] & lmask) ? 1 : 0) | ((kp[b0 + 1] & lmask) ? 2 : 0) | ((kp[b0 + 2] & lmask) ? 4 : 0) | ((kp[b0 + 3] & lmask) ? 8 : 0)];
                        sm_km[tk][lane * 8 + i] = half(sk * cv);
                        sm_kr[tk][lane * 8 + i] = (kp[1 + 8 * p.bits + i] & lmask) ? hsr : hnsr;
                    }
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            float sc[16];
            float tmax = -1e30f;
            if (vq) {
                for (int tk = 0; tk < n_kv; ++tk) {
                    if (sm_tpos[tk] >= 0) {
                        float dot = 0.0f;
                        for (int i = 0; i < 8; ++i) {
                            dot = fma(q1[i], float(sm_km[tk][lane * 8 + i]), dot);
                            dot = fma(q2[i], float(sm_kr[tk][lane * 8 + i]), dot);
                        }
                        dot = simd_sum(dot);
                        if (p.softcap > 0.0f) dot = p.softcap * tanh(dot / p.softcap) * MQSA_LOG2E;
                        sc[tk] = dot;
                        tmax = max(tmax, dot);
                    } else sc[tk] = -1e30f;
                }
            }
            float m_new = max(mq, tmax);
            uint my_need = 0u;
            if (vq && tmax > -1e29f && tmax >= m_new - 20.0f) {
                float thr = m_new - 20.0f;
                for (int tk = 0; tk < n_kv; ++tk) if (sc[tk] >= thr) my_need |= (1u << uint(tk));
            }
            if (lane == 0 && my_need) atomic_fetch_or_explicit(&sm_vneed, my_need, memory_order_relaxed);
            threadgroup_barrier(mem_flags::mem_threadgroup);

            uint vneed = atomic_load_explicit(&sm_vneed, memory_order_relaxed);
            if (vneed == 0u) continue;
            for (int sub = 0; sub < 2; ++sub) {
                int tk = int(wid) + sub * 8;
                int ks = (tk < n_kv) ? sm_tpos[tk] : -1;
                if (ks >= 0 && ((vneed >> uint(tk)) & 1u)) {
                    device const uint* vp = v_tq + (size_t(ks) * p.n_head_kv + kh) * vw;
                    float sv = float(as_type<half2>(vp[0]).x);
                    for (int i = 0; i < 8; ++i) {
                        int b0 = 1 + i * p.bits;
                        float cv = (p.bits == 3)
                            ? mqsatq3_dec(vp[b0], vp[b0 + 1], vp[b0 + 2], lmask)
                            : MQSATQ4_C[((vp[b0] & lmask) ? 1 : 0) | ((vp[b0 + 1] & lmask) ? 2 : 0) | ((vp[b0 + 2] & lmask) ? 4 : 0) | ((vp[b0 + 3] & lmask) ? 8 : 0)];
                        sm_km[tk][lane * 8 + i] = half(sv * cv);
                    }
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (vq && my_need) {
                float alpha = (mq > -1e29f) ? ((m_new > mq) ? exp2(mq - m_new) : 1.0f) : 0.0f;
                if (alpha != 1.0f) for (int i = 0; i < 8; ++i) oa[i] *= alpha;
                float ls = 0.0f;
                for (int tk = 0; tk < n_kv; ++tk) {
                    if ((my_need >> uint(tk)) & 1u) {
                        float w = exp2(sc[tk] - m_new);
                        ls += w;
                        for (int i = 0; i < 8; ++i) oa[i] = fma(w, float(sm_km[tk][lane * 8 + i]), oa[i]);
                    }
                }
                lq = lq * alpha + ls;
                mq = m_new;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    if (vq) {
        size_t sidx = size_t(h) * size_t(p.n_splits) + size_t(sp);
        if (lane == 0) { sk_m[sidx] = mq; sk_l[sidx] = lq; }
        if (lq > 0.0f) {
            device float* op = sk_o + sidx * 256ul + lane * 8;
            for (int i = 0; i < 8; ++i) op[i] = oa[i];
        }
    }
}

kernel void mtl_qsa_gqa_tq_union8_dh256(
    device const float* Q [[buffer(0)]],
    device const uint* k_tq [[buffer(1)]],
    device const uint* v_tq [[buffer(2)]],
    device const ulong* d_tree_anc [[buffer(3)]],
    device const uint* grp_union [[buffer(4)]],
    device const int* grp_union_cnt [[buffer(5)]],
    device float* sk_m [[buffer(6)]],
    device float* sk_l [[buffer(7)]],
    device float* sk_o [[buffer(8)]],
    device float* out [[buffer(9)]],
    device const int* d_pos0 [[buffer(10)]],
    constant MqsaAttnParams& p [[buffer(11)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    int gqa = p.n_head / p.n_head_kv;
    int h = int(tgid.x);
    int kh = h / gqa;
    int grp = int(tgid.y);
    int sp = (p.n_splits > 1) ? int(tgid.z) : 0;
    int t_blk = grp * 8;
    if (h >= p.n_head || t_blk >= p.b_cnt) return;

    uint wid = tid >> 5;
    uint lane = tid & 31;
    int q_idx = t_blk + int(wid);
    bool vq = (q_idx < p.b_cnt);
    int pos0 = p.has_dpos ? d_pos0[0] : p.pos0_imm;
    int q_pos = pos0 + q_idx;
    int ng = min(8, p.b_cnt - t_blk);
    int max_end_tok = p.is_tree ? (pos0 + p.b_cnt) : (pos0 + t_blk + ng);
    ulong anc = (vq && p.is_tree && p.has_anc) ? d_tree_anc[q_idx] : ~0ul;
    const float inv_sqrt_d = 0.0625f;
    float q_scale = inv_sqrt_d * (p.softcap > 0.0f ? 1.0f : MQSA_LOG2E);
    uint lmask = 1u << lane;
    int kw = 1 + 8 * (p.bits + 1);
    int vw = 1 + 8 * p.bits;
    size_t stride_q = size_t(p.n_head) * 256ul;

    float q1[8], q2[8], oa[8];
    if (vq) {
        device const float* qp = Q + size_t(q_idx) * stride_q + size_t(h) * 256ul;
        for (int i = 0; i < 8; ++i) {
            int d = int(lane) * 8 + i;
            q1[i] = qp[d] * q_scale * mqsa_sign(d, 0x51a7c3d9u);
            oa[i] = 0.0f;
        }
        mqsa_fwht_sg8(q1, lane, inv_sqrt_d);
        for (int i = 0; i < 8; ++i) q2[i] = q1[i] * mqsa_sign(int(lane) * 8 + i, 0xa3f19b27u);
        mqsa_fwht_sg8(q2, lane, inv_sqrt_d);
    } else {
        for (int i = 0; i < 8; ++i) { q1[i] = 0.0f; q2[i] = 0.0f; oa[i] = 0.0f; }
    }
    float mq = -1e30f, lq = 0.0f;

    threadgroup half sm_km[16][256];
    threadgroup half sm_kr[16][256];
    threadgroup int sm_tpos[16];
    threadgroup uchar sm_tmask[16];
    threadgroup atomic_uint sm_vneed;
    uchar my_bit = uchar(1u << wid);

    int ucnt = grp_union_cnt[grp];
    bool use_sparse = (ucnt >= 0);
    int n_iter_end = use_sparse ? ucnt : max_end_tok;
    int chunk = (p.n_splits > 1) ? ((n_iter_end + p.n_splits - 1) / p.n_splits) : n_iter_end;
    int beg = (p.n_splits > 1) ? (sp * chunk) : 0;
    int end = (p.n_splits > 1) ? min(n_iter_end, beg + chunk) : n_iter_end;
    int step = use_sparse ? (16 / p.kpool) : 16;
    int tail_beg = p.is_tree ? ((pos0 / p.kpool) * p.kpool) : (((pos0 + t_blk + 1) / p.kpool) * p.kpool);
    bool has_tail = (use_sparse && sp == 0 && tail_beg < max_end_tok);
    device const uint* usrc = grp_union + size_t(grp) * 4096ul;

    for (int phase = 0; phase < (has_tail ? 2 : 1); ++phase) {
        int l_beg = (phase == 0) ? beg : tail_beg;
        int l_end = (phase == 0) ? end : max_end_tok;
        int l_step = (phase == 0) ? step : 16;
        bool check_mask = use_sparse;
        for (int idx = l_beg; idx < l_end; idx += l_step) {
            int n_kv;
            if (phase == 0 && use_sparse) {
                int nb = min(l_step, l_end - idx);
                n_kv = nb * p.kpool;
                if (tid < 16) {
                    int bl = int(tid) / p.kpool, sb = int(tid) % p.kpool;
                    if (bl < nb) {
                        uint e = usrc[idx + bl];
                        sm_tpos[tid] = int((e >> 8) * uint(p.kpool) + uint(sb));
                        sm_tmask[tid] = uchar(e & 0xFFu);
                    } else { sm_tpos[tid] = -1; sm_tmask[tid] = 0u; }
                }
            } else if (phase == 1) {
                n_kv = min(16, l_end - idx);
                if (tid < 16) {
                    int ks = (int(tid) < n_kv) ? (idx + int(tid)) : -1;
                    sm_tpos[tid] = ks;
                    if (p.is_tree) sm_tmask[tid] = 0xFFu;
                    else {
                        uchar m = 0u;
                        if (ks >= 0) {
                            for (int g = 0; g < ng; ++g) {
                                int nv_g = (pos0 + t_blk + g + 1) / p.kpool;
                                if (ks >= nv_g * p.kpool && ks <= pos0 + t_blk + g) m |= uchar(1u << uint(g));
                            }
                        }
                        sm_tmask[tid] = m;
                    }
                }
            } else {
                n_kv = min(16, l_end - idx);
                if (tid < 16) sm_tpos[tid] = (int(tid) < n_kv) ? (idx + int(tid)) : -1;
            }
            if (tid == 0) atomic_store_explicit(&sm_vneed, 0u, memory_order_relaxed);
            threadgroup_barrier(mem_flags::mem_threadgroup);

            for (int sub = 0; sub < 2; ++sub) {
                int tk = int(wid) + sub * 8;
                int ks = (tk < n_kv) ? sm_tpos[tk] : -1;
                if (ks >= 0) {
                    device const uint* kp = k_tq + (size_t(ks) * p.n_head_kv + kh) * kw;
                    half2 kh2 = as_type<half2>(kp[0]);
                    float sk = float(kh2.x), sr = float(kh2.y);
                    half hsr = half(sr), hnsr = half(-sr);
                    for (int i = 0; i < 8; ++i) {
                        int b0 = 1 + i * p.bits;
                        float cv = (p.bits == 3)
                            ? mqsatq3_dec(kp[b0], kp[b0 + 1], kp[b0 + 2], lmask)
                            : MQSATQ4_C[((kp[b0] & lmask) ? 1 : 0) | ((kp[b0 + 1] & lmask) ? 2 : 0) | ((kp[b0 + 2] & lmask) ? 4 : 0) | ((kp[b0 + 3] & lmask) ? 8 : 0)];
                        sm_km[tk][lane * 8 + i] = half(sk * cv);
                        sm_kr[tk][lane * 8 + i] = (kp[1 + 8 * p.bits + i] & lmask) ? hsr : hnsr;
                    }
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            float sc[16];
            float tmax = -1e30f;
            if (vq) {
                for (int tk = 0; tk < n_kv; ++tk) {
                    int ks = sm_tpos[tk];
                    bool ok = (ks >= 0);
                    if (ok && check_mask && ((sm_tmask[tk] & my_bit) == 0u)) ok = false;
                    if (ok) {
                        if (p.is_tree) { if (ks >= pos0 && (((anc >> ulong(ks - pos0)) & 1ul) == 0ul)) ok = false; }
                        else { if (ks > q_pos) ok = false; }
                    }
                    if (ok) {
                        float dot = 0.0f;
                        for (int i = 0; i < 8; ++i) {
                            dot = fma(q1[i], float(sm_km[tk][lane * 8 + i]), dot);
                            dot = fma(q2[i], float(sm_kr[tk][lane * 8 + i]), dot);
                        }
                        dot = simd_sum(dot);
                        if (p.softcap > 0.0f) dot = p.softcap * tanh(dot / p.softcap) * MQSA_LOG2E;
                        sc[tk] = dot;
                        tmax = max(tmax, dot);
                    } else sc[tk] = -1e30f;
                }
            }
            float m_new = max(mq, tmax);
            uint my_need = 0u;
            if (vq && tmax > -1e29f && tmax >= m_new - 20.0f) {
                float thr = m_new - 20.0f;
                for (int tk = 0; tk < n_kv; ++tk) if (sc[tk] >= thr) my_need |= (1u << uint(tk));
            }
            if (lane == 0 && my_need) atomic_fetch_or_explicit(&sm_vneed, my_need, memory_order_relaxed);
            threadgroup_barrier(mem_flags::mem_threadgroup);

            uint vneed = atomic_load_explicit(&sm_vneed, memory_order_relaxed);
            if (vneed == 0u) continue;
            for (int sub = 0; sub < 2; ++sub) {
                int tk = int(wid) + sub * 8;
                int ks = (tk < n_kv) ? sm_tpos[tk] : -1;
                if (ks >= 0 && ((vneed >> uint(tk)) & 1u)) {
                    device const uint* vp = v_tq + (size_t(ks) * p.n_head_kv + kh) * vw;
                    float sv = float(as_type<half2>(vp[0]).x);
                    for (int i = 0; i < 8; ++i) {
                        int b0 = 1 + i * p.bits;
                        float cv = (p.bits == 3)
                            ? mqsatq3_dec(vp[b0], vp[b0 + 1], vp[b0 + 2], lmask)
                            : MQSATQ4_C[((vp[b0] & lmask) ? 1 : 0) | ((vp[b0 + 1] & lmask) ? 2 : 0) | ((vp[b0 + 2] & lmask) ? 4 : 0) | ((vp[b0 + 3] & lmask) ? 8 : 0)];
                        sm_km[tk][lane * 8 + i] = half(sv * cv);
                    }
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (vq && my_need) {
                float alpha = (mq > -1e29f) ? ((m_new > mq) ? exp2(mq - m_new) : 1.0f) : 0.0f;
                if (alpha != 1.0f) for (int i = 0; i < 8; ++i) oa[i] *= alpha;
                float ls = 0.0f;
                for (int tk = 0; tk < n_kv; ++tk) {
                    if ((my_need >> uint(tk)) & 1u) {
                        float w = exp2(sc[tk] - m_new);
                        ls += w;
                        for (int i = 0; i < 8; ++i) oa[i] = fma(w, float(sm_km[tk][lane * 8 + i]), oa[i]);
                    }
                }
                lq = lq * alpha + ls;
                mq = m_new;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    if (vq) {
        if (p.n_splits > 1) {
            size_t sidx = (size_t(q_idx) * p.n_head + h) * size_t(p.n_splits) + size_t(sp);
            if (lane == 0) { sk_m[sidx] = mq; sk_l[sidx] = lq; }
            if (lq > 0.0f) {
                device float* op = sk_o + sidx * 256ul + lane * 8;
                for (int i = 0; i < 8; ++i) op[i] = oa[i];
            }
        } else {
            float inv_l = (lq > 0.0f) ? (1.0f / lq) : 0.0f;
            float fin[8];
            for (int i = 0; i < 8; ++i) fin[i] = oa[i] * inv_l;
            mqsa_fwht_sg8(fin, lane, inv_sqrt_d);
            device float* oh = out + size_t(q_idx) * stride_q + size_t(h) * 256ul;
            for (int i = 0; i < 8; ++i) {
                int d = int(lane) * 8 + i;
                oh[d] = fin[i] * mqsa_sign(d, 0x51a7c3d9u);
            }
        }
    }
}

kernel void mtl_qsa_reduce_f16(
    device const float* sk_m [[buffer(0)]],
    device const float* sk_l [[buffer(1)]],
    device const float* sk_o [[buffer(2)]],
    device float* out [[buffer(3)]],
    constant MqsaAttnParams& p [[buffer(4)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    int h = int(tgid.x), t = int(tgid.y);
    if (h >= p.n_head || tid >= 256) return;
    threadgroup float sm_m[64], sm_w[64], sm_inv;
    size_t base = (size_t(t) * p.n_head + h) * size_t(p.n_splits);
    if (tid < 64) sm_m[tid] = (int(tid) < p.n_splits) ? sk_m[base + tid] : -1e30f;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint st = 32; st > 0; st >>= 1) {
        if (tid < st) sm_m[tid] = max(sm_m[tid], sm_m[tid + st]);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    float mg = sm_m[0];
    if (tid < 64) {
        float ls = (int(tid) < p.n_splits) ? sk_l[base + tid] : 0.0f;
        float mv = (int(tid) < p.n_splits) ? sk_m[base + tid] : -1e30f;
        float w = (ls > 0.0f) ? exp2(mv - mg) : 0.0f;
        sm_w[tid] = w; sm_m[tid] = ls * w;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint st = 32; st > 0; st >>= 1) {
        if (tid < st) sm_m[tid] += sm_m[tid + st];
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (tid == 0) sm_inv = (sm_m[0] > 0.0f) ? (1.0f / sm_m[0]) : 0.0f;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float acc = 0.0f;
    for (int sp = 0; sp < p.n_splits; ++sp) {
        float ws = sm_w[sp];
        if (ws > 0.0f) acc = fma(ws, sk_o[(base + sp) * 256ul + tid], acc);
    }
    out[(size_t(t) * p.n_head + h) * 256ul + tid] = acc * sm_inv;
}

kernel void mtl_qsa_reduce_tq(
    device const float* sk_m [[buffer(0)]],
    device const float* sk_l [[buffer(1)]],
    device const float* sk_o [[buffer(2)]],
    device float* out [[buffer(3)]],
    constant MqsaAttnParams& p [[buffer(4)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_threadgroup]]
) {
    int h = int(tgid.x), t = int(tgid.y);
    if (h >= p.n_head) return;
    size_t base = (size_t(t) * p.n_head + h) * size_t(p.n_splits);
    float mv = (int(lane) < p.n_splits) ? sk_m[base + lane] : -1e30f;
    float ls = (int(lane) < p.n_splits) ? sk_l[base + lane] : 0.0f;
    float mg = simd_max(mv);
    float w = (ls > 0.0f) ? exp2(mv - mg) : 0.0f;
    float lsum = simd_sum(ls * w);
    float inv = (lsum > 0.0f) ? (1.0f / lsum) : 0.0f;
    threadgroup float sm_w[32];
    sm_w[lane] = w;
    simdgroup_barrier(mem_flags::mem_threadgroup);
    float fin[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    for (int sp = 0; sp < p.n_splits; ++sp) {
        float ws = sm_w[sp];
        if (ws > 0.0f) {
            device const float* op = sk_o + (base + sp) * 256ul + lane * 8;
            for (int i = 0; i < 8; ++i) fin[i] = fma(ws, op[i], fin[i]);
        }
    }
    for (int i = 0; i < 8; ++i) fin[i] *= inv;
    mqsa_fwht_sg8(fin, lane, 0.0625f);
    device float* oh = out + (size_t(t) * p.n_head + h) * 256ul;
    for (int i = 0; i < 8; ++i) {
        int d = int(lane) * 8 + i;
        oh[d] = fin[i] * mqsa_sign(d, 0x51a7c3d9u);
    }
}
