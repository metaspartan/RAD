constant float TQ3_C[8] = {
    -2.15194f, -1.34391f, -0.75601f, -0.24509f,
     0.24509f,  0.75601f,  1.34391f,  2.15194f
};

constant float TQ4_C[16] = {
    -2.73259f, -2.06902f, -1.61805f, -1.25615f,
    -0.94234f, -0.65676f, -0.38805f, -0.12840f,
     0.12840f,  0.38805f,  0.65676f,  0.94234f,
     1.25615f,  1.61805f,  2.06902f,  2.73259f
};

inline float tq_sign(int d, uint seed) {
    uint h = uint(d) * 0x9e3779b1u ^ seed;
    h ^= h >> 16;
    h *= 0x85ebca6bu;
    h ^= h >> 13;
    return (h & 1u) ? 1.0f : -1.0f;
}

inline int tq3_quant(float x) {
    if (x < 0.0f) {
        if (x < -1.04996f) return (x < -1.74792f) ? 0 : 1;
        return (x < -0.50055f) ? 2 : 3;
    }
    if (x < 1.04996f) return (x < 0.50055f) ? 4 : 5;
    return (x < 1.74792f) ? 6 : 7;
}

inline int tq4_quant(float x) {
    if (x < 0.0f) {
        if (x < -1.09925f) {
            if (x < -1.84354f) return (x < -2.40080f) ? 0 : 1;
            return (x < -1.43710f) ? 2 : 3;
        }
        if (x < -0.52240f) return (x < -0.79955f) ? 4 : 5;
        return (x < -0.25822f) ? 6 : 7;
    }
    if (x < 1.09925f) {
        if (x < 0.52240f) return (x < 0.25822f) ? 8 : 9;
        return (x < 0.79955f) ? 10 : 11;
    }
    if (x < 1.84354f) return (x < 1.43710f) ? 12 : 13;
    return (x < 2.40080f) ? 14 : 15;
}

inline void tq_fwht_warp(thread float* v, int dl, int lane, float inv_sqrt_d) {
    for (int i = 0; i < dl; i += 2) {
        float a = v[i], b = v[i + 1];
        v[i] = a + b;
        v[i + 1] = a - b;
    }
    if (dl >= 4) {
        for (int i = 0; i < dl; i += 4) {
            float a0 = v[i], b0 = v[i + 2];
            float a1 = v[i + 1], b1 = v[i + 3];
            v[i] = a0 + b0; v[i + 2] = a0 - b0;
            v[i + 1] = a1 + b1; v[i + 3] = a1 - b1;
        }
    }
    if (dl == 8) {
        for (int i = 0; i < 4; ++i) {
            float a = v[i], b = v[i + 4];
            v[i] = a + b; v[i + 4] = a - b;
        }
    }
    for (int off = 1; off <= 16; off <<= 1) {
        int hi = lane & off;
        for (int i = 0; i < dl; ++i) {
            float o = simd_shuffle_xor(v[i], ushort(off));
            v[i] = hi ? (o - v[i]) : (v[i] + o);
        }
    }
    for (int i = 0; i < dl; ++i) v[i] *= inv_sqrt_d;
}

inline uint tq_ballot32(bool pred) {
    simd_vote::vote_t v = static_cast<simd_vote::vote_t>(simd_ballot(pred));
    return uint(v & 0xffffffffull);
}

struct TqStoreParams {
    int b_cnt;
    int n_head_kv;
    int dh;
    int bits;
};

kernel void mtl_llm_tq_store_kv(
    const device float* k_in [[buffer(0)]],
    const device float* v_in [[buffer(1)]],
    device uint* k_tq [[buffer(2)]],
    device uint* v_tq [[buffer(3)]],
    const device int* d_kv_pos [[buffer(4)]],
    constant TqStoreParams& p [[buffer(5)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    int kh = int(tgid.x);
    int t = int(tgid.y);
    int lane = int(tid);
    if (kh >= p.n_head_kv || t >= p.b_cnt) return;
    int dl = p.dh >> 5;
    int pos = d_kv_pos[t];
    float inv_sqrt_d = rsqrt(float(p.dh));
    ulong in_off = (ulong(t) * ulong(p.n_head_kv) + ulong(kh)) * ulong(p.dh);
    int kw = 1 + dl * (p.bits + 1);
    int vw = 1 + dl * p.bits;
    device uint* kdst = k_tq + (ulong(pos) * ulong(p.n_head_kv) + ulong(kh)) * ulong(kw);
    device uint* vdst = v_tq + (ulong(pos) * ulong(p.n_head_kv) + ulong(kh)) * ulong(vw);

    float kv[8];
    float ss_k = 0.0f;
    for (int i = 0; i < dl; ++i) {
        int d = lane * dl + i;
        float x = k_in[in_off + ulong(d)];
        ss_k = fma(x, x, ss_k);
        kv[i] = x * tq_sign(d, 0x51a7c3d9u);
    }
    float norm_k = sqrt(simd_sum(ss_k));
    float sig_k = norm_k * inv_sqrt_d;
    float inv_sig_k = (sig_k > 1e-8f) ? (1.0f / sig_k) : 0.0f;
    tq_fwht_warp(kv, dl, lane, inv_sqrt_d);

    float rv[8];
    float ss_r = 0.0f;
    for (int i = 0; i < dl; ++i) {
        int d = lane * dl + i;
        int q = (p.bits == 3) ? tq3_quant(kv[i] * inv_sig_k) : tq4_quant(kv[i] * inv_sig_k);
        uint p0 = tq_ballot32((q & 1) != 0);
        uint p1 = tq_ballot32((q & 2) != 0);
        uint p2 = tq_ballot32((q & 4) != 0);
        if (lane == 0) {
            kdst[1 + i * p.bits + 0] = p0;
            kdst[1 + i * p.bits + 1] = p1;
            kdst[1 + i * p.bits + 2] = p2;
        }
        if (p.bits == 4) {
            uint p3 = tq_ballot32((q & 8) != 0);
            if (lane == 0) kdst[1 + i * p.bits + 3] = p3;
        }
        float c = (p.bits == 3) ? TQ3_C[q] : TQ4_C[q];
        float r = kv[i] - sig_k * c;
        ss_r = fma(r, r, ss_r);
        rv[i] = r * tq_sign(d, 0xa3f19b27u);
    }
    float norm_r = sqrt(simd_sum(ss_r));
    tq_fwht_warp(rv, dl, lane, inv_sqrt_d);
    for (int i = 0; i < dl; ++i) {
        uint ps = tq_ballot32(rv[i] >= 0.0f);
        if (lane == 0) kdst[1 + dl * p.bits + i] = ps;
    }
    if (lane == 0) {
        half2 hdr = half2(half(sig_k), half(norm_r * 1.2533141373f * inv_sqrt_d));
        kdst[0] = as_type<uint>(hdr);
    }

    float vv[8];
    float ss_v = 0.0f;
    for (int i = 0; i < dl; ++i) {
        int d = lane * dl + i;
        float x = v_in[in_off + ulong(d)];
        ss_v = fma(x, x, ss_v);
        vv[i] = x * tq_sign(d, 0x51a7c3d9u);
    }
    float norm_v = sqrt(simd_sum(ss_v));
    float sig_v = norm_v * inv_sqrt_d;
    float inv_sig_v = (sig_v > 1e-8f) ? (1.0f / sig_v) : 0.0f;
    tq_fwht_warp(vv, dl, lane, inv_sqrt_d);
    for (int i = 0; i < dl; ++i) {
        int q = (p.bits == 3) ? tq3_quant(vv[i] * inv_sig_v) : tq4_quant(vv[i] * inv_sig_v);
        uint p0 = tq_ballot32((q & 1) != 0);
        uint p1 = tq_ballot32((q & 2) != 0);
        uint p2 = tq_ballot32((q & 4) != 0);
        if (lane == 0) {
            vdst[1 + i * p.bits + 0] = p0;
            vdst[1 + i * p.bits + 1] = p1;
            vdst[1 + i * p.bits + 2] = p2;
        }
        if (p.bits == 4) {
            uint p3 = tq_ballot32((q & 8) != 0);
            if (lane == 0) vdst[1 + i * p.bits + 3] = p3;
        }
    }
    if (lane == 0) {
        half2 hdr = half2(half(sig_v), half(0.0f));
        vdst[0] = as_type<uint>(hdr);
    }
}

struct TqDecodeParams {
    int seq_len;
    int n_head;
    int n_head_kv;
    int dh;
    int swa_window;
    float softcap;
    int bits;
};

kernel void mtl_llm_gqa_decode_tq(
    const device float* q [[buffer(0)]],
    const device uint* k_tq [[buffer(1)]],
    const device uint* v_tq [[buffer(2)]],
    device float* out [[buffer(3)]],
    constant TqDecodeParams& p [[buffer(4)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    int h = int(tgid);
    if (h >= p.n_head) return;
    int dl = p.dh >> 5;
    int wid = int(tid >> 5);
    int lane = int(tid & 31u);
    int kh = h / (p.n_head / p.n_head_kv);
    int start = (p.swa_window > 0 && p.seq_len > p.swa_window) ? (p.seq_len - p.swa_window) : 0;
    float inv_sqrt_d = rsqrt(float(p.dh));
    const float LOG2E = 1.4426950408889634f;
    float q_scale = inv_sqrt_d * (p.softcap > 0.0f ? 1.0f : LOG2E);
    uint lmask = 1u << uint(lane);

    const device float* qh = q + ulong(h) * ulong(p.dh);
    float q1[8];
    float q2[8];
    for (int i = 0; i < dl; ++i) {
        int d = lane * dl + i;
        q1[i] = qh[d] * q_scale * tq_sign(d, 0x51a7c3d9u);
    }
    tq_fwht_warp(q1, dl, lane, inv_sqrt_d);
    for (int i = 0; i < dl; ++i) {
        int d = lane * dl + i;
        q2[i] = q1[i] * tq_sign(d, 0xa3f19b27u);
    }
    tq_fwht_warp(q2, dl, lane, inv_sqrt_d);

    int kw = 1 + dl * (p.bits + 1);
    int vw = 1 + dl * p.bits;
    float m_w = -1e30f;
    float l_w = 0.0f;
    float o_w[8];
    for (int i = 0; i < dl; ++i) o_w[i] = 0.0f;

    for (int pos = start + wid; pos < p.seq_len; pos += 4) {
        const device uint* kp = k_tq + (ulong(pos) * ulong(p.n_head_kv) + ulong(kh)) * ulong(kw);
        uint raw0 = (lane < kw) ? kp[lane] : 0u;
        uint raw1 = (lane + 32 < kw) ? kp[lane + 32] : 0u;
        uint kh_u = simd_shuffle(raw0, ushort(0));
        half2 kh2 = as_type<half2>(kh_u);
        float sk = float(kh2.x);
        float sr = float(kh2.y);
        float dm = 0.0f;
        float dr = 0.0f;
        for (int i = 0; i < dl; ++i) {
            int b0 = 1 + i * p.bits;
            uint w0 = (b0 < 32) ? simd_shuffle(raw0, ushort(b0)) : simd_shuffle(raw1, ushort(b0 - 32));
            uint w1 = (b0 + 1 < 32) ? simd_shuffle(raw0, ushort(b0 + 1)) : simd_shuffle(raw1, ushort(b0 - 31));
            uint w2 = (b0 + 2 < 32) ? simd_shuffle(raw0, ushort(b0 + 2)) : simd_shuffle(raw1, ushort(b0 - 30));
            int q_idx = ((w0 & lmask) ? 1 : 0) | ((w1 & lmask) ? 2 : 0) | ((w2 & lmask) ? 4 : 0);
            if (p.bits == 4) {
                uint w3 = (b0 + 3 < 32) ? simd_shuffle(raw0, ushort(b0 + 3)) : simd_shuffle(raw1, ushort(b0 - 29));
                q_idx |= ((w3 & lmask) ? 8 : 0);
            }
            float cv = (p.bits == 3) ? TQ3_C[q_idx] : TQ4_C[q_idx];
            dm = fma(q1[i], cv, dm);
            int ridx = 1 + dl * p.bits + i;
            uint qs = (ridx < 32) ? simd_shuffle(raw0, ushort(ridx)) : simd_shuffle(raw1, ushort(ridx - 32));
            dr += (qs & lmask) ? q2[i] : -q2[i];
        }
        float dot = simd_sum(fma(sk, dm, sr * dr));
        if (p.softcap > 0.0f) dot = p.softcap * tanh(dot / p.softcap) * LOG2E;
        if (dot < m_w - 18.0f) continue;
        const device uint* vp = v_tq + (ulong(pos) * ulong(p.n_head_kv) + ulong(kh)) * ulong(vw);
        uint vr0 = (lane < vw) ? vp[lane] : 0u;
        uint vr1 = (lane + 32 < vw) ? vp[lane + 32] : 0u;
        uint vh_u = simd_shuffle(vr0, ushort(0));
        float sv = float(as_type<half2>(vh_u).x);
        float eo = 1.0f, ec = 1.0f;
        if (dot > m_w) {
            eo = (m_w > -1e29f) ? exp2(m_w - dot) : 0.0f;
            l_w = fma(l_w, eo, 1.0f);
            m_w = dot;
        } else {
            ec = exp2(dot - m_w);
            l_w += ec;
        }
        float esv = ec * sv;
        for (int i = 0; i < dl; ++i) {
            int b0 = 1 + i * p.bits;
            uint w0 = (b0 < 32) ? simd_shuffle(vr0, ushort(b0)) : simd_shuffle(vr1, ushort(b0 - 32));
            uint w1 = (b0 + 1 < 32) ? simd_shuffle(vr0, ushort(b0 + 1)) : simd_shuffle(vr1, ushort(b0 - 31));
            uint w2 = (b0 + 2 < 32) ? simd_shuffle(vr0, ushort(b0 + 2)) : simd_shuffle(vr1, ushort(b0 - 30));
            int v_idx = ((w0 & lmask) ? 1 : 0) | ((w1 & lmask) ? 2 : 0) | ((w2 & lmask) ? 4 : 0);
            if (p.bits == 4) {
                uint w3 = (b0 + 3 < 32) ? simd_shuffle(vr0, ushort(b0 + 3)) : simd_shuffle(vr1, ushort(b0 - 29));
                v_idx |= ((w3 & lmask) ? 8 : 0);
            }
            float cv = (p.bits == 3) ? TQ3_C[v_idx] : TQ4_C[v_idx];
            o_w[i] = fma(o_w[i], eo, esv * cv);
        }
    }

    threadgroup float sm_m[4];
    threadgroup float sm_l[4];
    threadgroup float sm_o[4 * 256];
    if (lane == 0) {
        sm_m[wid] = m_w;
        sm_l[wid] = l_w;
    }
    for (int i = 0; i < dl; ++i) sm_o[wid * 256 + lane * dl + i] = o_w[i];
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (wid == 0) {
        float mg = fmax(fmax(sm_m[0], sm_m[1]), fmax(sm_m[2], sm_m[3]));
        float w0 = exp2(sm_m[0] - mg);
        float w1 = exp2(sm_m[1] - mg);
        float w2 = exp2(sm_m[2] - mg);
        float w3 = exp2(sm_m[3] - mg);
        float denom = sm_l[0] * w0 + sm_l[1] * w1 + sm_l[2] * w2 + sm_l[3] * w3;
        float inv = (denom > 0.0f) ? (1.0f / denom) : 0.0f;
        float fin[8];
        for (int i = 0; i < dl; ++i) {
            int d = lane * dl + i;
            fin[i] = (sm_o[0 * 256 + d] * w0 + sm_o[1 * 256 + d] * w1 + sm_o[2 * 256 + d] * w2 + sm_o[3 * 256 + d] * w3) * inv;
        }
        tq_fwht_warp(fin, dl, lane, inv_sqrt_d);
        device float* oh = out + ulong(h) * ulong(p.dh);
        for (int i = 0; i < dl; ++i) {
            int d = lane * dl + i;
            oh[d] = fin[i] * tq_sign(d, 0x51a7c3d9u);
        }
    }
}

struct TqBatchParams {
    int pos0;
    int b_cnt;
    int n_head;
    int n_head_kv;
    int dh;
    int swa_window;
    float softcap;
    int bits;
    int is_tree;
    int has_anc;
};

static inline float tq3_decode_bits(uint w0, uint w1, uint w2, uint lmask) {
    bool neg = (w2 & lmask) == 0u;
    bool x0 = ((w0 & lmask) != 0u) ^ neg;
    bool x1 = ((w1 & lmask) != 0u) ^ neg;
    float mag = x1 ? (x0 ? 2.15194f : 1.34391f) : (x0 ? 0.75601f : 0.24509f);
    return neg ? -mag : mag;
}

static inline float tq4_decode_bits(uint w0, uint w1, uint w2, uint w3, uint lmask) {
    bool neg = (w3 & lmask) == 0u;
    bool x0 = ((w0 & lmask) != 0u) ^ neg;
    bool x1 = ((w1 & lmask) != 0u) ^ neg;
    bool x2 = ((w2 & lmask) != 0u) ^ neg;
    float lo = x1 ? (x0 ? 0.94234f : 0.65676f) : (x0 ? 0.38805f : 0.12840f);
    float hi = x1 ? (x0 ? 2.73259f : 2.06902f) : (x0 ? 1.61805f : 1.25615f);
    float mag = x2 ? hi : lo;
    return neg ? -mag : mag;
}

kernel void mtl_llm_gqa_batch_tq(
    const device float* q [[buffer(0)]],
    const device uint* k_tq [[buffer(1)]],
    const device uint* v_tq [[buffer(2)]],
    const device ulong* d_tree_anc [[buffer(3)]],
    device float* out [[buffer(4)]],
    constant TqBatchParams& p [[buffer(5)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    int kh = int(tgid.x);
    int gqa = p.n_head / p.n_head_kv;
    int total_q = gqa * p.b_cnt;
    int wid = int(tid >> 5);
    int lane = int(tid & 31u);
    int qi_base = int(tgid.y) * 8;
    int qi = qi_base + wid;
    bool act = (kh < p.n_head_kv && qi < total_q);
    int dl = p.dh >> 5;
    int t = act ? (qi / gqa) : 0;
    int h = act ? (kh * gqa + (qi % gqa)) : 0;
    int end_all = p.pos0 + p.b_cnt;
    int t_min = qi_base / gqa;
    int t_max = min(p.b_cnt - 1, (qi_base + 7) / gqa);
    int s_end = (p.is_tree != 0) ? end_all : (p.pos0 + t_max + 1);
    int s_beg = (p.swa_window > 0 && (p.pos0 + t_min + 1) > p.swa_window) ? (p.pos0 + t_min + 1 - p.swa_window) : 0;
    if (p.is_tree != 0 && p.swa_window > 0 && end_all > p.swa_window) s_beg = end_all - p.swa_window;

    int q_end = (p.is_tree != 0) ? end_all : (p.pos0 + t + 1);
    int q_start = (p.swa_window > 0 && q_end > p.swa_window) ? (q_end - p.swa_window) : 0;
    float inv_sqrt_d = rsqrt(float(p.dh));
    const float LOG2E = 1.4426950408889634f;
    float q_scale = inv_sqrt_d * (p.softcap > 0.0f ? 1.0f : LOG2E);
    ulong anc = (act && p.is_tree != 0 && p.has_anc != 0) ? d_tree_anc[t] : ~0ul;
    uint lmask = 1u << uint(lane);

    half q1_h[8], q2_h[8];
    float o_reg[8];
    if (act) {
        const device float* qh = q + (ulong(t) * ulong(p.n_head) + ulong(h)) * ulong(p.dh);
        float q1[8], q2[8];
        for (int i = 0; i < dl; ++i) {
            int d = lane * dl + i;
            q1[i] = qh[d] * q_scale * tq_sign(d, 0x51a7c3d9u);
            o_reg[i] = 0.0f;
        }
        tq_fwht_warp(q1, dl, lane, inv_sqrt_d);
        for (int i = 0; i < dl; ++i) {
            int d = lane * dl + i;
            q1_h[i] = half(q1[i]);
            q2[i] = q1[i] * tq_sign(d, 0xa3f19b27u);
        }
        tq_fwht_warp(q2, dl, lane, inv_sqrt_d);
        for (int i = 0; i < dl; ++i) q2_h[i] = half(q2[i]);
    } else {
        for (int i = 0; i < dl; ++i) { q1_h[i] = half(0.0f); q2_h[i] = half(0.0f); o_reg[i] = 0.0f; }
    }

    int kw = 1 + dl * (p.bits + 1);
    int vw = 1 + dl * p.bits;
    threadgroup half sm_km[8][264];
    threadgroup half sm_kr[8][264];
    threadgroup atomic_uint sm_vneed;

    float m0 = -1e30f, l0 = 0.0f;
    for (int s0 = s_beg; s0 < s_end; s0 += 8) {
        if (tid == 0u) atomic_store_explicit(&sm_vneed, 0u, memory_order_relaxed);
        int tile_n = min(8, s_end - s0);
        if (wid < tile_n) {
            const device uint* kp = k_tq + (ulong(s0 + wid) * ulong(p.n_head_kv) + ulong(kh)) * ulong(kw);
            uint raw0 = (lane < kw) ? kp[lane] : 0u;
            uint raw1 = (lane + 32 < kw) ? kp[lane + 32] : 0u;
            uint kh_u = simd_shuffle(raw0, ushort(0));
            half2 kh2 = as_type<half2>(kh_u);
            float sk = float(kh2.x);
            half sr_p = kh2.y;
            half sr_n = half(-float(kh2.y));
            for (int i = 0; i < dl; ++i) {
                int b0 = 1 + i * p.bits;
                uint w0 = (b0 < 32) ? simd_shuffle(raw0, ushort(b0)) : simd_shuffle(raw1, ushort(b0 - 32));
                uint w1 = (b0 + 1 < 32) ? simd_shuffle(raw0, ushort(b0 + 1)) : simd_shuffle(raw1, ushort(b0 - 31));
                uint w2 = (b0 + 2 < 32) ? simd_shuffle(raw0, ushort(b0 + 2)) : simd_shuffle(raw1, ushort(b0 - 30));
                float cv;
                if (p.bits == 3) {
                    cv = tq3_decode_bits(w0, w1, w2, lmask);
                } else {
                    uint w3 = (b0 + 3 < 32) ? simd_shuffle(raw0, ushort(b0 + 3)) : simd_shuffle(raw1, ushort(b0 - 29));
                    cv = tq4_decode_bits(w0, w1, w2, w3, lmask);
                }
                sm_km[wid][lane * dl + i] = half(sk * cv);
                int ridx = 1 + dl * p.bits + i;
                uint qs = (ridx < 32) ? simd_shuffle(raw0, ushort(ridx)) : simd_shuffle(raw1, ushort(ridx - 32));
                sm_kr[wid][lane * dl + i] = (qs & lmask) ? sr_p : sr_n;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        float dots[8];
        uint wm = 0u;
        float mt = m0;
        if (act) {
            if (dl == 8) {
                half4 q1a = half4(q1_h[0], q1_h[1], q1_h[2], q1_h[3]);
                half4 q1b = half4(q1_h[4], q1_h[5], q1_h[6], q1_h[7]);
                half4 q2a = half4(q2_h[0], q2_h[1], q2_h[2], q2_h[3]);
                half4 q2b = half4(q2_h[4], q2_h[5], q2_h[6], q2_h[7]);
                int off = lane * 8;
                for (int k = 0; k < tile_n; ++k) {
                    int s = s0 + k;
                    if (s < q_start || s >= q_end || (p.is_tree != 0 && s >= p.pos0 && (((anc >> uint(s - p.pos0)) & 1ul) == 0ul))) {
                        dots[k] = -1e30f;
                        continue;
                    }
                    const threadgroup half4* km4 = reinterpret_cast<const threadgroup half4*>(&sm_km[k][off]);
                    const threadgroup half4* kr4 = reinterpret_cast<const threadgroup half4*>(&sm_kr[k][off]);
                    float4 acc4 = float4(q1a) * float4(km4[0]) + float4(q1b) * float4(km4[1])
                                + float4(q2a) * float4(kr4[0]) + float4(q2b) * float4(kr4[1]);
                    float dot = simd_sum(acc4.x + acc4.y + acc4.z + acc4.w);
                    if (p.softcap > 0.0f) dot = p.softcap * tanh(dot / p.softcap) * LOG2E;
                    dots[k] = dot;
                    if (dot > mt) mt = dot;
                }
            } else {
                for (int k = 0; k < tile_n; ++k) {
                    int s = s0 + k;
                    if (s < q_start || s >= q_end || (p.is_tree != 0 && s >= p.pos0 && (((anc >> uint(s - p.pos0)) & 1ul) == 0ul))) {
                        dots[k] = -1e30f;
                        continue;
                    }
                    float acc = 0.0f;
                    for (int i = 0; i < dl; ++i) {
                        acc = fma(float(q1_h[i]), float(sm_km[k][lane * dl + i]), acc);
                        acc = fma(float(q2_h[i]), float(sm_kr[k][lane * dl + i]), acc);
                    }
                    float dot = simd_sum(acc);
                    if (p.softcap > 0.0f) dot = p.softcap * tanh(dot / p.softcap) * LOG2E;
                    dots[k] = dot;
                    if (dot > mt) mt = dot;
                }
            }
            if (mt > -1e29f) {
                float thr = mt - 18.0f;
                for (int k = 0; k < tile_n; ++k) {
                    if (dots[k] >= thr) wm |= (1u << uint(k));
                }
            }
        }
        if (lane == 0 && wm != 0u) {
            atomic_fetch_or_explicit(&sm_vneed, wm, memory_order_relaxed);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        uint vneed = atomic_load_explicit(&sm_vneed, memory_order_relaxed);
        if (vneed != 0u) {
            if (wid < tile_n && ((vneed >> uint(wid)) & 1u) != 0u) {
                const device uint* vp = v_tq + (ulong(s0 + wid) * ulong(p.n_head_kv) + ulong(kh)) * ulong(vw);
                uint raw0 = (lane < vw) ? vp[lane] : 0u;
                uint raw1 = (lane + 32 < vw) ? vp[lane + 32] : 0u;
                uint vh_u = simd_shuffle(raw0, ushort(0));
                float sv = float(as_type<half2>(vh_u).x);
                for (int i = 0; i < dl; ++i) {
                    int b0 = 1 + i * p.bits;
                    uint w0 = (b0 < 32) ? simd_shuffle(raw0, ushort(b0)) : simd_shuffle(raw1, ushort(b0 - 32));
                    uint w1 = (b0 + 1 < 32) ? simd_shuffle(raw0, ushort(b0 + 1)) : simd_shuffle(raw1, ushort(b0 - 31));
                    uint w2 = (b0 + 2 < 32) ? simd_shuffle(raw0, ushort(b0 + 2)) : simd_shuffle(raw1, ushort(b0 - 30));
                    float cv;
                    if (p.bits == 3) {
                        cv = tq3_decode_bits(w0, w1, w2, lmask);
                    } else {
                        uint w3 = (b0 + 3 < 32) ? simd_shuffle(raw0, ushort(b0 + 3)) : simd_shuffle(raw1, ushort(b0 - 29));
                        cv = tq4_decode_bits(w0, w1, w2, w3, lmask);
                    }
                    sm_km[wid][lane * dl + i] = half(sv * cv);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (act && wm != 0u) {
                if (mt > m0) {
                    float eo = (m0 > -1e29f) ? exp2(m0 - mt) : 0.0f;
                    l0 *= eo;
                    for (int i = 0; i < dl; ++i) o_reg[i] *= eo;
                    m0 = mt;
                }
                if (dl == 8) {
                    int off = lane * 8;
                    for (int k = 0; k < tile_n; ++k) {
                        if (((wm >> uint(k)) & 1u) == 0u) continue;
                        float ec = exp2(dots[k] - m0);
                        l0 += ec;
                        const threadgroup half4* vm4 = reinterpret_cast<const threadgroup half4*>(&sm_km[k][off]);
                        float4 v0 = float4(vm4[0]);
                        float4 v1 = float4(vm4[1]);
                        o_reg[0] = fma(ec, v0.x, o_reg[0]);
                        o_reg[1] = fma(ec, v0.y, o_reg[1]);
                        o_reg[2] = fma(ec, v0.z, o_reg[2]);
                        o_reg[3] = fma(ec, v0.w, o_reg[3]);
                        o_reg[4] = fma(ec, v1.x, o_reg[4]);
                        o_reg[5] = fma(ec, v1.y, o_reg[5]);
                        o_reg[6] = fma(ec, v1.z, o_reg[6]);
                        o_reg[7] = fma(ec, v1.w, o_reg[7]);
                    }
                } else {
                    for (int k = 0; k < tile_n; ++k) {
                        if (((wm >> uint(k)) & 1u) == 0u) continue;
                        float ec = exp2(dots[k] - m0);
                        l0 += ec;
                        for (int i = 0; i < dl; ++i) o_reg[i] = fma(ec, float(sm_km[k][lane * dl + i]), o_reg[i]);
                    }
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        } else {
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
    if (act) {
        float inv = (l0 > 0.0f) ? (1.0f / l0) : 0.0f;
        for (int i = 0; i < dl; ++i) o_reg[i] *= inv;
        tq_fwht_warp(o_reg, dl, lane, inv_sqrt_d);
        device float* oh = out + (ulong(t) * ulong(p.n_head) + ulong(h)) * ulong(p.dh);
        for (int i = 0; i < dl; ++i) {
            int d = lane * dl + i;
            oh[d] = o_reg[i] * tq_sign(d, 0x51a7c3d9u);
        }
    }
}

struct TqBatchSplitParams {
    int pos0;
    int b_cnt;
    int n_head;
    int n_head_kv;
    int dh;
    int swa_window;
    float softcap;
    int bits;
    int is_tree;
    int has_anc;
    int n_splits;
};

kernel void mtl_llm_gqa_batch_tq_splitk(
    const device float* q [[buffer(0)]],
    const device uint* k_tq [[buffer(1)]],
    const device uint* v_tq [[buffer(2)]],
    const device ulong* d_tree_anc [[buffer(3)]],
    device float* sk_m [[buffer(4)]],
    device float* sk_l [[buffer(5)]],
    device float* sk_o [[buffer(6)]],
    constant TqBatchSplitParams& p [[buffer(7)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    int kh = int(tgid.x);
    int sp = int(tgid.z);
    int gqa = p.n_head / p.n_head_kv;
    int total_q = gqa * p.b_cnt;
    int wid = int(tid >> 5);
    int lane = int(tid & 31u);
    int qi = int(tgid.y) * 8 + wid;
    bool act = (kh < p.n_head_kv && qi < total_q);
    int dl = p.dh >> 5;
    int t = act ? (qi / gqa) : 0;
    int h = act ? (kh * gqa + (qi % gqa)) : 0;
    int end_all = p.pos0 + p.b_cnt;
    int start_all = (p.swa_window > 0 && end_all > p.swa_window) ? (end_all - p.swa_window) : 0;
    int span = end_all - start_all;
    int chunk = (span + p.n_splits - 1) / p.n_splits;
    int s_beg = start_all + sp * chunk;
    int s_end = min(end_all, s_beg + chunk);

    if (s_beg >= s_end) {
        if (lane == 0 && act) {
            ulong sidx = (ulong(t) * ulong(p.n_head) + ulong(h)) * ulong(p.n_splits) + ulong(sp);
            sk_m[sidx] = -1e30f;
            sk_l[sidx] = 0.0f;
        }
        return;
    }

    int q_end = (p.is_tree != 0) ? end_all : (p.pos0 + t + 1);
    int q_start = (p.swa_window > 0 && q_end > p.swa_window) ? (q_end - p.swa_window) : 0;
    float inv_sqrt_d = rsqrt(float(p.dh));
    const float LOG2E = 1.4426950408889634f;
    float q_scale = inv_sqrt_d * (p.softcap > 0.0f ? 1.0f : LOG2E);
    ulong anc = (act && p.is_tree != 0 && p.has_anc != 0) ? d_tree_anc[t] : ~0ul;
    uint lmask = 1u << uint(lane);

    half q1_h[8], q2_h[8];
    float o_reg[8];
    if (act) {
        const device float* qh = q + (ulong(t) * ulong(p.n_head) + ulong(h)) * ulong(p.dh);
        float q1[8], q2[8];
        for (int i = 0; i < dl; ++i) {
            int d = lane * dl + i;
            q1[i] = qh[d] * q_scale * tq_sign(d, 0x51a7c3d9u);
            o_reg[i] = 0.0f;
        }
        tq_fwht_warp(q1, dl, lane, inv_sqrt_d);
        for (int i = 0; i < dl; ++i) {
            int d = lane * dl + i;
            q1_h[i] = half(q1[i]);
            q2[i] = q1[i] * tq_sign(d, 0xa3f19b27u);
        }
        tq_fwht_warp(q2, dl, lane, inv_sqrt_d);
        for (int i = 0; i < dl; ++i) q2_h[i] = half(q2[i]);
    } else {
        for (int i = 0; i < dl; ++i) { q1_h[i] = half(0.0f); q2_h[i] = half(0.0f); o_reg[i] = 0.0f; }
    }

    int kw = 1 + dl * (p.bits + 1);
    int vw = 1 + dl * p.bits;
    threadgroup half sm_km[8][264];
    threadgroup half sm_kr[8][264];
    threadgroup atomic_uint sm_vneed;

    float m0 = -1e30f, l0 = 0.0f;
    for (int s0 = s_beg; s0 < s_end; s0 += 8) {
        if (tid == 0u) atomic_store_explicit(&sm_vneed, 0u, memory_order_relaxed);
        int tile_n = min(8, s_end - s0);
        if (wid < tile_n) {
            const device uint* kp = k_tq + (ulong(s0 + wid) * ulong(p.n_head_kv) + ulong(kh)) * ulong(kw);
            uint raw0 = (lane < kw) ? kp[lane] : 0u;
            uint raw1 = (lane + 32 < kw) ? kp[lane + 32] : 0u;
            uint kh_u = simd_shuffle(raw0, ushort(0));
            half2 kh2 = as_type<half2>(kh_u);
            float sk = float(kh2.x);
            half sr_p = kh2.y;
            half sr_n = half(-float(kh2.y));
            for (int i = 0; i < dl; ++i) {
                int b0 = 1 + i * p.bits;
                uint w0 = (b0 < 32) ? simd_shuffle(raw0, ushort(b0)) : simd_shuffle(raw1, ushort(b0 - 32));
                uint w1 = (b0 + 1 < 32) ? simd_shuffle(raw0, ushort(b0 + 1)) : simd_shuffle(raw1, ushort(b0 - 31));
                uint w2 = (b0 + 2 < 32) ? simd_shuffle(raw0, ushort(b0 + 2)) : simd_shuffle(raw1, ushort(b0 - 30));
                float cv;
                if (p.bits == 3) {
                    cv = tq3_decode_bits(w0, w1, w2, lmask);
                } else {
                    uint w3 = (b0 + 3 < 32) ? simd_shuffle(raw0, ushort(b0 + 3)) : simd_shuffle(raw1, ushort(b0 - 29));
                    cv = tq4_decode_bits(w0, w1, w2, w3, lmask);
                }
                sm_km[wid][lane * dl + i] = half(sk * cv);
                int ridx = 1 + dl * p.bits + i;
                uint qs = (ridx < 32) ? simd_shuffle(raw0, ushort(ridx)) : simd_shuffle(raw1, ushort(ridx - 32));
                sm_kr[wid][lane * dl + i] = (qs & lmask) ? sr_p : sr_n;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        float dots[8];
        uint wm = 0u;
        float mt = m0;
        if (act) {
            if (dl == 8) {
                half4 q1a = half4(q1_h[0], q1_h[1], q1_h[2], q1_h[3]);
                half4 q1b = half4(q1_h[4], q1_h[5], q1_h[6], q1_h[7]);
                half4 q2a = half4(q2_h[0], q2_h[1], q2_h[2], q2_h[3]);
                half4 q2b = half4(q2_h[4], q2_h[5], q2_h[6], q2_h[7]);
                int off = lane * 8;
                for (int k = 0; k < tile_n; ++k) {
                    int s = s0 + k;
                    if (s < q_start || s >= q_end || (p.is_tree != 0 && s >= p.pos0 && (((anc >> uint(s - p.pos0)) & 1ul) == 0ul))) {
                        dots[k] = -1e30f;
                        continue;
                    }
                    const threadgroup half4* km4 = reinterpret_cast<const threadgroup half4*>(&sm_km[k][off]);
                    const threadgroup half4* kr4 = reinterpret_cast<const threadgroup half4*>(&sm_kr[k][off]);
                    float4 acc4 = float4(q1a) * float4(km4[0]) + float4(q1b) * float4(km4[1])
                                + float4(q2a) * float4(kr4[0]) + float4(q2b) * float4(kr4[1]);
                    float dot = simd_sum(acc4.x + acc4.y + acc4.z + acc4.w);
                    if (p.softcap > 0.0f) dot = p.softcap * tanh(dot / p.softcap) * LOG2E;
                    dots[k] = dot;
                    if (dot > mt) mt = dot;
                }
            } else {
                for (int k = 0; k < tile_n; ++k) {
                    int s = s0 + k;
                    if (s < q_start || s >= q_end || (p.is_tree != 0 && s >= p.pos0 && (((anc >> uint(s - p.pos0)) & 1ul) == 0ul))) {
                        dots[k] = -1e30f;
                        continue;
                    }
                    float acc = 0.0f;
                    for (int i = 0; i < dl; ++i) {
                        acc = fma(float(q1_h[i]), float(sm_km[k][lane * dl + i]), acc);
                        acc = fma(float(q2_h[i]), float(sm_kr[k][lane * dl + i]), acc);
                    }
                    float dot = simd_sum(acc);
                    if (p.softcap > 0.0f) dot = p.softcap * tanh(dot / p.softcap) * LOG2E;
                    dots[k] = dot;
                    if (dot > mt) mt = dot;
                }
            }
            if (mt > -1e29f) {
                float thr = mt - 18.0f;
                for (int k = 0; k < tile_n; ++k) {
                    if (dots[k] >= thr) wm |= (1u << uint(k));
                }
            }
        }
        if (lane == 0 && wm != 0u) {
            atomic_fetch_or_explicit(&sm_vneed, wm, memory_order_relaxed);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        uint vneed = atomic_load_explicit(&sm_vneed, memory_order_relaxed);
        if (vneed != 0u) {
            if (wid < tile_n && ((vneed >> uint(wid)) & 1u) != 0u) {
                const device uint* vp = v_tq + (ulong(s0 + wid) * ulong(p.n_head_kv) + ulong(kh)) * ulong(vw);
                uint raw0 = (lane < vw) ? vp[lane] : 0u;
                uint raw1 = (lane + 32 < vw) ? vp[lane + 32] : 0u;
                uint vh_u = simd_shuffle(raw0, ushort(0));
                float sv = float(as_type<half2>(vh_u).x);
                for (int i = 0; i < dl; ++i) {
                    int b0 = 1 + i * p.bits;
                    uint w0 = (b0 < 32) ? simd_shuffle(raw0, ushort(b0)) : simd_shuffle(raw1, ushort(b0 - 32));
                    uint w1 = (b0 + 1 < 32) ? simd_shuffle(raw0, ushort(b0 + 1)) : simd_shuffle(raw1, ushort(b0 - 31));
                    uint w2 = (b0 + 2 < 32) ? simd_shuffle(raw0, ushort(b0 + 2)) : simd_shuffle(raw1, ushort(b0 - 30));
                    float cv;
                    if (p.bits == 3) {
                        cv = tq3_decode_bits(w0, w1, w2, lmask);
                    } else {
                        uint w3 = (b0 + 3 < 32) ? simd_shuffle(raw0, ushort(b0 + 3)) : simd_shuffle(raw1, ushort(b0 - 29));
                        cv = tq4_decode_bits(w0, w1, w2, w3, lmask);
                    }
                    sm_km[wid][lane * dl + i] = half(sv * cv);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (act && wm != 0u) {
                if (mt > m0) {
                    float eo = (m0 > -1e29f) ? exp2(m0 - mt) : 0.0f;
                    l0 *= eo;
                    for (int i = 0; i < dl; ++i) o_reg[i] *= eo;
                    m0 = mt;
                }
                if (dl == 8) {
                    int off = lane * 8;
                    for (int k = 0; k < tile_n; ++k) {
                        if (((wm >> uint(k)) & 1u) == 0u) continue;
                        float ec = exp2(dots[k] - m0);
                        l0 += ec;
                        const threadgroup half4* vm4 = reinterpret_cast<const threadgroup half4*>(&sm_km[k][off]);
                        float4 v0 = float4(vm4[0]);
                        float4 v1 = float4(vm4[1]);
                        o_reg[0] = fma(ec, v0.x, o_reg[0]);
                        o_reg[1] = fma(ec, v0.y, o_reg[1]);
                        o_reg[2] = fma(ec, v0.z, o_reg[2]);
                        o_reg[3] = fma(ec, v0.w, o_reg[3]);
                        o_reg[4] = fma(ec, v1.x, o_reg[4]);
                        o_reg[5] = fma(ec, v1.y, o_reg[5]);
                        o_reg[6] = fma(ec, v1.z, o_reg[6]);
                        o_reg[7] = fma(ec, v1.w, o_reg[7]);
                    }
                } else {
                    for (int k = 0; k < tile_n; ++k) {
                        if (((wm >> uint(k)) & 1u) == 0u) continue;
                        float ec = exp2(dots[k] - m0);
                        l0 += ec;
                        for (int i = 0; i < dl; ++i) o_reg[i] = fma(ec, float(sm_km[k][lane * dl + i]), o_reg[i]);
                    }
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        } else {
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
    if (act) {
        ulong sidx = (ulong(t) * ulong(p.n_head) + ulong(h)) * ulong(p.n_splits) + ulong(sp);
        if (lane == 0) {
            sk_m[sidx] = m0;
            sk_l[sidx] = l0;
        }
        if (l0 > 0.0f) {
            device float* op = sk_o + sidx * ulong(p.dh);
            for (int i = 0; i < dl; ++i) op[lane * dl + i] = o_reg[i];
        }
    }
}

kernel void mtl_llm_gqa_tq_splitk_reduce(
    const device float* sk_m [[buffer(0)]],
    const device float* sk_l [[buffer(1)]],
    const device float* sk_o [[buffer(2)]],
    device float* out [[buffer(3)]],
    constant TqBatchSplitParams& p [[buffer(4)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    int h = int(tgid.x);
    int t = int(tgid.y);
    int wid = int(tid >> 5);
    int lane = int(tid & 31u);
    int dl = p.dh >> 5;
    int n_splits = p.n_splits;
    ulong base = (ulong(t) * ulong(p.n_head) + ulong(h)) * ulong(n_splits);
    threadgroup float sm_m[128];
    threadgroup float sm_l[128];
    if (int(tid) < n_splits) {
        sm_m[tid] = sk_m[base + ulong(tid)];
        sm_l[tid] = sk_l[base + ulong(tid)];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float m_max = -1e30f;
    for (int sp = 0; sp < n_splits; ++sp) {
        float ms = sm_m[sp];
        if (ms > m_max) m_max = ms;
    }
    float l_part = 0.0f;
    float fin[8];
    for (int i = 0; i < dl; ++i) fin[i] = 0.0f;
    for (int sp = wid; sp < n_splits; sp += 4) {
        float ls = sm_l[sp];
        if (ls > 0.0f) {
            float w = exp2(sm_m[sp] - m_max);
            l_part += ls * w;
            const device float* op = sk_o + (base + ulong(sp)) * ulong(p.dh);
            for (int i = 0; i < dl; ++i) fin[i] = fma(w, op[lane * dl + i], fin[i]);
        }
    }
    threadgroup float sm_ls[4];
    threadgroup float sm_o[4][256];
    if (lane == 0) sm_ls[wid] = l_part;
    for (int i = 0; i < dl; ++i) sm_o[wid][lane * dl + i] = fin[i];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (wid == 0) {
        float l_sum = sm_ls[0] + sm_ls[1] + sm_ls[2] + sm_ls[3];
        float inv = (l_sum > 0.0f) ? (1.0f / l_sum) : 0.0f;
        for (int i = 0; i < dl; ++i) {
            int d = lane * dl + i;
            fin[i] = (sm_o[0][d] + sm_o[1][d] + sm_o[2][d] + sm_o[3][d]) * inv;
        }
        tq_fwht_warp(fin, dl, lane, rsqrt(float(p.dh)));
        device float* oh = out + (ulong(t) * ulong(p.n_head) + ulong(h)) * ulong(p.dh);
        for (int i = 0; i < dl; ++i) {
            int d = lane * dl + i;
            oh[d] = fin[i] * tq_sign(d, 0x51a7c3d9u);
        }
    }
}

struct TqDequantParams {
    int k_start;
    int k_end;
    int n_head_kv;
    int dh;
    int bits;
};

kernel void mtl_llm_tq_dequant_kv_f16(
    const device uint* k_tq [[buffer(0)]],
    const device uint* v_tq [[buffer(1)]],
    device half* k_f16 [[buffer(2)]],
    device half* v_f16 [[buffer(3)]],
    constant TqDequantParams& p [[buffer(4)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    int pos = p.k_start + int(tgid.x);
    int kh = int(tgid.y);
    int lane = int(tid);
    if (kh >= p.n_head_kv || pos >= p.k_end) return;
    int dl = p.dh >> 5;
    float inv_sqrt_d = rsqrt(float(p.dh));
    uint lmask = 1u << uint(lane);
    int kw = 1 + dl * (p.bits + 1);
    int vw = 1 + dl * p.bits;
    const device uint* kp = k_tq + (ulong(pos) * ulong(p.n_head_kv) + ulong(kh)) * ulong(kw);
    uint raw0 = (lane < kw) ? kp[lane] : 0u;
    uint raw1 = (lane + 32 < kw) ? kp[lane + 32] : 0u;
    uint kh_u = simd_shuffle(raw0, ushort(0));
    half2 kh2 = as_type<half2>(kh_u);
    float sk = float(kh2.x);
    float sr = float(kh2.y);
    float km[8];
    float kr[8];
    for (int i = 0; i < dl; ++i) {
        int b0 = 1 + i * p.bits;
        uint w0 = (b0 < 32) ? simd_shuffle(raw0, ushort(b0)) : simd_shuffle(raw1, ushort(b0 - 32));
        uint w1 = (b0 + 1 < 32) ? simd_shuffle(raw0, ushort(b0 + 1)) : simd_shuffle(raw1, ushort(b0 - 31));
        uint w2 = (b0 + 2 < 32) ? simd_shuffle(raw0, ushort(b0 + 2)) : simd_shuffle(raw1, ushort(b0 - 30));
        float cv;
        if (p.bits == 3) {
            cv = tq3_decode_bits(w0, w1, w2, lmask);
        } else {
            uint w3 = (b0 + 3 < 32) ? simd_shuffle(raw0, ushort(b0 + 3)) : simd_shuffle(raw1, ushort(b0 - 29));
            cv = tq4_decode_bits(w0, w1, w2, w3, lmask);
        }
        km[i] = sk * cv;
        int ridx = 1 + dl * p.bits + i;
        uint qs = (ridx < 32) ? simd_shuffle(raw0, ushort(ridx)) : simd_shuffle(raw1, ushort(ridx - 32));
        kr[i] = (qs & lmask) ? sr : -sr;
    }
    tq_fwht_warp(kr, dl, lane, inv_sqrt_d);
    for (int i = 0; i < dl; ++i) {
        int d = lane * dl + i;
        km[i] += kr[i] * tq_sign(d, 0xa3f19b27u);
    }
    tq_fwht_warp(km, dl, lane, inv_sqrt_d);
    ulong out_off = (ulong(pos) * ulong(p.n_head_kv) + ulong(kh)) * ulong(p.dh);
    device half* kdst = k_f16 + out_off;
    for (int i = 0; i < dl; ++i) {
        int d = lane * dl + i;
        kdst[d] = half(km[i] * tq_sign(d, 0x51a7c3d9u));
    }

    const device uint* vp = v_tq + (ulong(pos) * ulong(p.n_head_kv) + ulong(kh)) * ulong(vw);
    uint vraw0 = (lane < vw) ? vp[lane] : 0u;
    uint vraw1 = (lane + 32 < vw) ? vp[lane + 32] : 0u;
    uint vh_u = simd_shuffle(vraw0, ushort(0));
    float sv = float(as_type<half2>(vh_u).x);
    float vm[8];
    for (int i = 0; i < dl; ++i) {
        int b0 = 1 + i * p.bits;
        uint w0 = (b0 < 32) ? simd_shuffle(vraw0, ushort(b0)) : simd_shuffle(vraw1, ushort(b0 - 32));
        uint w1 = (b0 + 1 < 32) ? simd_shuffle(vraw0, ushort(b0 + 1)) : simd_shuffle(vraw1, ushort(b0 - 31));
        uint w2 = (b0 + 2 < 32) ? simd_shuffle(vraw0, ushort(b0 + 2)) : simd_shuffle(vraw1, ushort(b0 - 30));
        float cv;
        if (p.bits == 3) {
            cv = tq3_decode_bits(w0, w1, w2, lmask);
        } else {
            uint w3 = (b0 + 3 < 32) ? simd_shuffle(vraw0, ushort(b0 + 3)) : simd_shuffle(vraw1, ushort(b0 - 29));
            cv = tq4_decode_bits(w0, w1, w2, w3, lmask);
        }
        vm[i] = sv * cv;
    }
    tq_fwht_warp(vm, dl, lane, inv_sqrt_d);
    device half* vdst = v_f16 + out_off;
    for (int i = 0; i < dl; ++i) {
        int d = lane * dl + i;
        vdst[d] = half(vm[i] * tq_sign(d, 0x51a7c3d9u));
    }
}

struct TqCompactParams {
    int pos0;
    int n_head_kv;
    int kw;
    int vw;
    int n_acc;
};

kernel void mtl_llm_tq_compact_tree(
    device uint* k_tq [[buffer(0)]],
    device uint* v_tq [[buffer(1)]],
    const device int* d_path [[buffer(2)]],
    constant TqCompactParams& p [[buffer(3)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint tg_sz [[threads_per_threadgroup]]
) {
    int h = int(tgid);
    if (h >= p.n_head_kv) return;
    for (int step = 1; step < p.n_acc; ++step) {
        int src = d_path[step];
        if (src == step) continue;
        ulong ks = (ulong(p.pos0 + src) * ulong(p.n_head_kv) + ulong(h)) * ulong(p.kw);
        ulong kd = (ulong(p.pos0 + step) * ulong(p.n_head_kv) + ulong(h)) * ulong(p.kw);
        for (int w = int(tid); w < p.kw; w += int(tg_sz)) k_tq[kd + ulong(w)] = k_tq[ks + ulong(w)];
        ulong vs = (ulong(p.pos0 + src) * ulong(p.n_head_kv) + ulong(h)) * ulong(p.vw);
        ulong vd = (ulong(p.pos0 + step) * ulong(p.n_head_kv) + ulong(h)) * ulong(p.vw);
        for (int w = int(tid); w < p.vw; w += int(tg_sz)) v_tq[vd + ulong(w)] = v_tq[vs + ulong(w)];
    }
}

kernel void mtl_llm_tq_store_kv_multi8(
    const device float* k_in [[buffer(0)]],
    const device float* v_in [[buffer(1)]],
    const device int* d_kv_pos [[buffer(2)]],
    device uint* k0 [[buffer(3)]],
    device uint* k1 [[buffer(4)]],
    device uint* k2 [[buffer(5)]],
    device uint* k3 [[buffer(6)]],
    device uint* k4 [[buffer(7)]],
    device uint* k5 [[buffer(8)]],
    device uint* k6 [[buffer(9)]],
    device uint* k7 [[buffer(10)]],
    device uint* v0 [[buffer(11)]],
    device uint* v1 [[buffer(12)]],
    device uint* v2 [[buffer(13)]],
    device uint* v3 [[buffer(14)]],
    device uint* v4 [[buffer(15)]],
    device uint* v5 [[buffer(16)]],
    device uint* v6 [[buffer(17)]],
    device uint* v7 [[buffer(18)]],
    constant TqStoreParams& p [[buffer(19)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    int kh = int(tgid.x);
    int t = int(tgid.y);
    int lane = int(tid);
    if (kh >= p.n_head_kv || t >= p.b_cnt) return;
    int pos = d_kv_pos[t];
    if (pos < 0) return;
    device uint* k_tq = (t == 0) ? k0 : (t == 1) ? k1 : (t == 2) ? k2 : (t == 3) ? k3 : (t == 4) ? k4 : (t == 5) ? k5 : (t == 6) ? k6 : k7;
    device uint* v_tq = (t == 0) ? v0 : (t == 1) ? v1 : (t == 2) ? v2 : (t == 3) ? v3 : (t == 4) ? v4 : (t == 5) ? v5 : (t == 6) ? v6 : v7;
    int dl = p.dh >> 5;
    float inv_sqrt_d = rsqrt(float(p.dh));
    ulong in_off = (ulong(t) * ulong(p.n_head_kv) + ulong(kh)) * ulong(p.dh);
    int kw = 1 + dl * (p.bits + 1);
    int vw = 1 + dl * p.bits;
    device uint* kdst = k_tq + (ulong(pos) * ulong(p.n_head_kv) + ulong(kh)) * ulong(kw);
    device uint* vdst = v_tq + (ulong(pos) * ulong(p.n_head_kv) + ulong(kh)) * ulong(vw);

    float kv[8];
    float ss_k = 0.0f;
    for (int i = 0; i < dl; ++i) {
        int d = lane * dl + i;
        float x = k_in[in_off + ulong(d)];
        ss_k = fma(x, x, ss_k);
        kv[i] = x * tq_sign(d, 0x51a7c3d9u);
    }
    float sig_k = sqrt(simd_sum(ss_k)) * inv_sqrt_d;
    float inv_sig_k = (sig_k > 1e-8f) ? (1.0f / sig_k) : 0.0f;
    tq_fwht_warp(kv, dl, lane, inv_sqrt_d);

    float rv[8];
    float ss_r = 0.0f;
    for (int i = 0; i < dl; ++i) {
        int d = lane * dl + i;
        int q = (p.bits == 3) ? tq3_quant(kv[i] * inv_sig_k) : tq4_quant(kv[i] * inv_sig_k);
        uint p0 = tq_ballot32((q & 1) != 0);
        uint p1 = tq_ballot32((q & 2) != 0);
        uint p2 = tq_ballot32((q & 4) != 0);
        if (lane == 0) {
            kdst[1 + i * p.bits + 0] = p0;
            kdst[1 + i * p.bits + 1] = p1;
            kdst[1 + i * p.bits + 2] = p2;
        }
        if (p.bits == 4) {
            uint p3 = tq_ballot32((q & 8) != 0);
            if (lane == 0) kdst[1 + i * p.bits + 3] = p3;
        }
        float c = (p.bits == 3) ? TQ3_C[q] : TQ4_C[q];
        float r = kv[i] - sig_k * c;
        ss_r = fma(r, r, ss_r);
        rv[i] = r * tq_sign(d, 0xa3f19b27u);
    }
    float norm_r = sqrt(simd_sum(ss_r));
    tq_fwht_warp(rv, dl, lane, inv_sqrt_d);
    for (int i = 0; i < dl; ++i) {
        uint ps = tq_ballot32(rv[i] >= 0.0f);
        if (lane == 0) kdst[1 + dl * p.bits + i] = ps;
    }
    if (lane == 0) {
        half2 hdr = half2(half(sig_k), half(norm_r * 1.2533141373f * inv_sqrt_d));
        kdst[0] = as_type<uint>(hdr);
    }

    float vv[8];
    float ss_v = 0.0f;
    for (int i = 0; i < dl; ++i) {
        int d = lane * dl + i;
        float x = v_in[in_off + ulong(d)];
        ss_v = fma(x, x, ss_v);
        vv[i] = x * tq_sign(d, 0x51a7c3d9u);
    }
    float sig_v = sqrt(simd_sum(ss_v)) * inv_sqrt_d;
    float inv_sig_v = (sig_v > 1e-8f) ? (1.0f / sig_v) : 0.0f;
    tq_fwht_warp(vv, dl, lane, inv_sqrt_d);
    for (int i = 0; i < dl; ++i) {
        int q = (p.bits == 3) ? tq3_quant(vv[i] * inv_sig_v) : tq4_quant(vv[i] * inv_sig_v);
        uint p0 = tq_ballot32((q & 1) != 0);
        uint p1 = tq_ballot32((q & 2) != 0);
        uint p2 = tq_ballot32((q & 4) != 0);
        if (lane == 0) {
            vdst[1 + i * p.bits + 0] = p0;
            vdst[1 + i * p.bits + 1] = p1;
            vdst[1 + i * p.bits + 2] = p2;
        }
        if (p.bits == 4) {
            uint p3 = tq_ballot32((q & 8) != 0);
            if (lane == 0) vdst[1 + i * p.bits + 3] = p3;
        }
    }
    if (lane == 0) {
        half2 hdr = half2(half(sig_v), half(0.0f));
        vdst[0] = as_type<uint>(hdr);
    }
}

struct TqDecodeMultiParams {
    int b_cnt;
    int n_head;
    int n_head_kv;
    int dh;
    int swa_window;
    float softcap;
    int bits;
};

kernel void mtl_llm_gqa_decode_tq_multi8(
    const device float* q [[buffer(0)]],
    device float* out [[buffer(1)]],
    const device int* d_kv_pos [[buffer(2)]],
    const device uint* k0 [[buffer(3)]],
    const device uint* k1 [[buffer(4)]],
    const device uint* k2 [[buffer(5)]],
    const device uint* k3 [[buffer(6)]],
    const device uint* k4 [[buffer(7)]],
    const device uint* k5 [[buffer(8)]],
    const device uint* k6 [[buffer(9)]],
    const device uint* k7 [[buffer(10)]],
    const device uint* v0 [[buffer(11)]],
    const device uint* v1 [[buffer(12)]],
    const device uint* v2 [[buffer(13)]],
    const device uint* v3 [[buffer(14)]],
    const device uint* v4 [[buffer(15)]],
    const device uint* v5 [[buffer(16)]],
    const device uint* v6 [[buffer(17)]],
    const device uint* v7 [[buffer(18)]],
    constant TqDecodeMultiParams& p [[buffer(19)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    int h = int(tgid.x);
    int u = int(tgid.y);
    if (h >= p.n_head || u >= p.b_cnt) return;
    int seq_len = d_kv_pos[u] + 1;
    const device uint* k_tq = (u == 0) ? k0 : (u == 1) ? k1 : (u == 2) ? k2 : (u == 3) ? k3 : (u == 4) ? k4 : (u == 5) ? k5 : (u == 6) ? k6 : k7;
    const device uint* v_tq = (u == 0) ? v0 : (u == 1) ? v1 : (u == 2) ? v2 : (u == 3) ? v3 : (u == 4) ? v4 : (u == 5) ? v5 : (u == 6) ? v6 : v7;
    int dl = p.dh >> 5;
    int wid = int(tid >> 5);
    int lane = int(tid & 31u);
    int kh = h / (p.n_head / p.n_head_kv);
    int start = (p.swa_window > 0 && seq_len > p.swa_window) ? (seq_len - p.swa_window) : 0;
    float inv_sqrt_d = rsqrt(float(p.dh));
    const float LOG2E = 1.4426950408889634f;
    float q_scale = inv_sqrt_d * (p.softcap > 0.0f ? 1.0f : LOG2E);
    uint lmask = 1u << uint(lane);

    const device float* qh = q + (ulong(u) * ulong(p.n_head) + ulong(h)) * ulong(p.dh);
    float q1[8];
    float q2[8];
    for (int i = 0; i < dl; ++i) {
        int d = lane * dl + i;
        q1[i] = qh[d] * q_scale * tq_sign(d, 0x51a7c3d9u);
    }
    tq_fwht_warp(q1, dl, lane, inv_sqrt_d);
    for (int i = 0; i < dl; ++i) {
        int d = lane * dl + i;
        q2[i] = q1[i] * tq_sign(d, 0xa3f19b27u);
    }
    tq_fwht_warp(q2, dl, lane, inv_sqrt_d);

    int kw = 1 + dl * (p.bits + 1);
    int vw = 1 + dl * p.bits;
    float m_w = -1e30f;
    float l_w = 0.0f;
    float o_w[8];
    for (int i = 0; i < dl; ++i) o_w[i] = 0.0f;

    for (int pos = start + wid; pos < seq_len; pos += 4) {
        const device uint* kp = k_tq + (ulong(pos) * ulong(p.n_head_kv) + ulong(kh)) * ulong(kw);
        uint raw0 = (lane < kw) ? kp[lane] : 0u;
        uint raw1 = (lane + 32 < kw) ? kp[lane + 32] : 0u;
        uint kh_u = simd_shuffle(raw0, ushort(0));
        half2 kh2 = as_type<half2>(kh_u);
        float sk = float(kh2.x);
        float sr = float(kh2.y);
        float dm = 0.0f;
        float dr = 0.0f;
        for (int i = 0; i < dl; ++i) {
            int b0 = 1 + i * p.bits;
            uint w0 = (b0 < 32) ? simd_shuffle(raw0, ushort(b0)) : simd_shuffle(raw1, ushort(b0 - 32));
            uint w1 = (b0 + 1 < 32) ? simd_shuffle(raw0, ushort(b0 + 1)) : simd_shuffle(raw1, ushort(b0 - 31));
            uint w2 = (b0 + 2 < 32) ? simd_shuffle(raw0, ushort(b0 + 2)) : simd_shuffle(raw1, ushort(b0 - 30));
            float cv;
            if (p.bits == 3) {
                cv = tq3_decode_bits(w0, w1, w2, lmask);
            } else {
                uint w3 = (b0 + 3 < 32) ? simd_shuffle(raw0, ushort(b0 + 3)) : simd_shuffle(raw1, ushort(b0 - 29));
                cv = tq4_decode_bits(w0, w1, w2, w3, lmask);
            }
            dm = fma(q1[i], cv, dm);
            int ridx = 1 + dl * p.bits + i;
            uint qs = (ridx < 32) ? simd_shuffle(raw0, ushort(ridx)) : simd_shuffle(raw1, ushort(ridx - 32));
            dr += (qs & lmask) ? q2[i] : -q2[i];
        }
        float dot = simd_sum(fma(sk, dm, sr * dr));
        if (p.softcap > 0.0f) dot = p.softcap * tanh(dot / p.softcap) * LOG2E;
        if (dot < m_w - 18.0f) continue;
        const device uint* vp = v_tq + (ulong(pos) * ulong(p.n_head_kv) + ulong(kh)) * ulong(vw);
        uint vr0 = (lane < vw) ? vp[lane] : 0u;
        uint vr1 = (lane + 32 < vw) ? vp[lane + 32] : 0u;
        uint vh_u = simd_shuffle(vr0, ushort(0));
        float sv = float(as_type<half2>(vh_u).x);
        float eo = 1.0f, ec = 1.0f;
        if (dot > m_w) {
            eo = (m_w > -1e29f) ? exp2(m_w - dot) : 0.0f;
            l_w = fma(l_w, eo, 1.0f);
            m_w = dot;
        } else {
            ec = exp2(dot - m_w);
            l_w += ec;
        }
        float esv = ec * sv;
        for (int i = 0; i < dl; ++i) {
            int b0 = 1 + i * p.bits;
            uint w0 = (b0 < 32) ? simd_shuffle(vr0, ushort(b0)) : simd_shuffle(vr1, ushort(b0 - 32));
            uint w1 = (b0 + 1 < 32) ? simd_shuffle(vr0, ushort(b0 + 1)) : simd_shuffle(vr1, ushort(b0 - 31));
            uint w2 = (b0 + 2 < 32) ? simd_shuffle(vr0, ushort(b0 + 2)) : simd_shuffle(vr1, ushort(b0 - 30));
            float cv;
            if (p.bits == 3) {
                cv = tq3_decode_bits(w0, w1, w2, lmask);
            } else {
                uint w3 = (b0 + 3 < 32) ? simd_shuffle(vr0, ushort(b0 + 3)) : simd_shuffle(vr1, ushort(b0 - 29));
                cv = tq4_decode_bits(w0, w1, w2, w3, lmask);
            }
            o_w[i] = fma(o_w[i], eo, esv * cv);
        }
    }

    threadgroup float sm_m[4];
    threadgroup float sm_l[4];
    threadgroup float sm_o[4 * 256];
    if (lane == 0) {
        sm_m[wid] = m_w;
        sm_l[wid] = l_w;
    }
    for (int i = 0; i < dl; ++i) sm_o[wid * 256 + lane * dl + i] = o_w[i];
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (wid == 0) {
        float mg = fmax(fmax(sm_m[0], sm_m[1]), fmax(sm_m[2], sm_m[3]));
        float w0 = exp2(sm_m[0] - mg);
        float w1 = exp2(sm_m[1] - mg);
        float w2 = exp2(sm_m[2] - mg);
        float w3 = exp2(sm_m[3] - mg);
        float denom = sm_l[0] * w0 + sm_l[1] * w1 + sm_l[2] * w2 + sm_l[3] * w3;
        float inv = (denom > 0.0f) ? (1.0f / denom) : 0.0f;
        float fin[8];
        for (int i = 0; i < dl; ++i) {
            int d = lane * dl + i;
            fin[i] = (sm_o[0 * 256 + d] * w0 + sm_o[1 * 256 + d] * w1 + sm_o[2 * 256 + d] * w2 + sm_o[3 * 256 + d] * w3) * inv;
        }
        tq_fwht_warp(fin, dl, lane, inv_sqrt_d);
        device float* oh = out + (ulong(u) * ulong(p.n_head) + ulong(h)) * ulong(p.dh);
        for (int i = 0; i < dl; ++i) {
            int d = lane * dl + i;
            oh[d] = fin[i] * tq_sign(d, 0x51a7c3d9u);
        }
    }
}


struct F16StoreMultiParams {
    int b_cnt;
    int n_head_kv;
    int dh;
    int max_ctx;
};

kernel void mtl_llm_kv_store_f16_multi8(
    const device float* k_in [[buffer(0)]],
    const device float* v_in [[buffer(1)]],
    const device int* d_kv_pos [[buffer(2)]],
    device half* k0 [[buffer(3)]],
    device half* k1 [[buffer(4)]],
    device half* k2 [[buffer(5)]],
    device half* k3 [[buffer(6)]],
    device half* k4 [[buffer(7)]],
    device half* k5 [[buffer(8)]],
    device half* k6 [[buffer(9)]],
    device half* k7 [[buffer(10)]],
    device half* v0 [[buffer(11)]],
    device half* v1 [[buffer(12)]],
    device half* v2 [[buffer(13)]],
    device half* v3 [[buffer(14)]],
    device half* v4 [[buffer(15)]],
    device half* v5 [[buffer(16)]],
    device half* v6 [[buffer(17)]],
    device half* v7 [[buffer(18)]],
    constant F16StoreMultiParams& p [[buffer(19)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    int kh = int(tgid.x);
    int u = int(tgid.y);
    if (kh >= p.n_head_kv || u >= p.b_cnt) return;
    int pos = d_kv_pos[u];
    if (pos < 0 || pos >= p.max_ctx) return;
    device half* kc = (u == 0) ? k0 : (u == 1) ? k1 : (u == 2) ? k2 : (u == 3) ? k3 : (u == 4) ? k4 : (u == 5) ? k5 : (u == 6) ? k6 : k7;
    device half* vc = (u == 0) ? v0 : (u == 1) ? v1 : (u == 2) ? v2 : (u == 3) ? v3 : (u == 4) ? v4 : (u == 5) ? v5 : (u == 6) ? v6 : v7;
    ulong in_off = (ulong(u) * ulong(p.n_head_kv) + ulong(kh)) * ulong(p.dh);
    ulong dst_off = (ulong(pos) * ulong(p.n_head_kv) + ulong(kh)) * ulong(p.dh);
    for (int d = int(tid); d < p.dh; d += 32) {
        kc[dst_off + ulong(d)] = half(k_in[in_off + ulong(d)]);
        vc[dst_off + ulong(d)] = half(v_in[in_off + ulong(d)]);
    }
}

struct F16DecodeMultiParams {
    int b_cnt;
    int n_head;
    int n_head_kv;
    int dh;
    int max_ctx;
    int swa_window;
    float softcap;
};

kernel void mtl_llm_gqa_decode_f16_multi8(
    const device float* q [[buffer(0)]],
    device float* out [[buffer(1)]],
    const device int* d_kv_pos [[buffer(2)]],
    const device half* k0 [[buffer(3)]],
    const device half* k1 [[buffer(4)]],
    const device half* k2 [[buffer(5)]],
    const device half* k3 [[buffer(6)]],
    const device half* k4 [[buffer(7)]],
    const device half* k5 [[buffer(8)]],
    const device half* k6 [[buffer(9)]],
    const device half* k7 [[buffer(10)]],
    const device half* v0 [[buffer(11)]],
    const device half* v1 [[buffer(12)]],
    const device half* v2 [[buffer(13)]],
    const device half* v3 [[buffer(14)]],
    const device half* v4 [[buffer(15)]],
    const device half* v5 [[buffer(16)]],
    const device half* v6 [[buffer(17)]],
    const device half* v7 [[buffer(18)]],
    constant F16DecodeMultiParams& p [[buffer(19)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    int h = int(tgid.x);
    int u = int(tgid.y);
    if (h >= p.n_head || u >= p.b_cnt) return;
    int seq_len = d_kv_pos[u] + 1;
    if (seq_len > p.max_ctx) seq_len = p.max_ctx;
    const device half* kc = (u == 0) ? k0 : (u == 1) ? k1 : (u == 2) ? k2 : (u == 3) ? k3 : (u == 4) ? k4 : (u == 5) ? k5 : (u == 6) ? k6 : k7;
    const device half* vc = (u == 0) ? v0 : (u == 1) ? v1 : (u == 2) ? v2 : (u == 3) ? v3 : (u == 4) ? v4 : (u == 5) ? v5 : (u == 6) ? v6 : v7;
    int dl = p.dh >> 5;
    int wid = int(tid >> 5);
    int lane = int(tid & 31u);
    int kh = h * p.n_head_kv / p.n_head;
    int start = (p.swa_window > 0 && seq_len > p.swa_window) ? (seq_len - p.swa_window) : 0;
    const float LOG2E = 1.4426950408889634f;
    float q_sc = rsqrt(float(p.dh)) * (p.softcap > 0.0f ? 1.0f : LOG2E);
    const device float* qh = q + (ulong(u) * ulong(p.n_head) + ulong(h)) * ulong(p.dh);
    float qv[8];
    float ov[8];
    for (int i = 0; i < dl; ++i) {
        qv[i] = qh[lane * dl + i] * q_sc;
        ov[i] = 0.0f;
    }
    float m_w = -1e30f;
    float l_w = 0.0f;
    for (int pos = start + wid; pos < seq_len; pos += 4) {
        ulong off = (ulong(pos) * ulong(p.n_head_kv) + ulong(kh)) * ulong(p.dh) + ulong(lane * dl);
        const device half2* kp2 = reinterpret_cast<const device half2*>(kc + off);
        float dot = 0.0f;
        for (int i = 0; i < dl; i += 2) {
            float2 kf = float2(kp2[i >> 1]);
            dot = fma(qv[i], kf.x, fma(qv[i + 1], kf.y, dot));
        }
        dot = simd_sum(dot);
        if (p.softcap > 0.0f) dot = p.softcap * tanh(dot / p.softcap) * LOG2E;
        float eo = 1.0f;
        float ec = 1.0f;
        if (dot > m_w) {
            eo = (m_w > -1e29f) ? exp2(m_w - dot) : 0.0f;
            l_w = fma(l_w, eo, 1.0f);
            m_w = dot;
        } else {
            ec = exp2(dot - m_w);
            l_w += ec;
        }
        const device half2* vp2 = reinterpret_cast<const device half2*>(vc + off);
        for (int i = 0; i < dl; i += 2) {
            float2 vf = float2(vp2[i >> 1]);
            ov[i] = fma(ov[i], eo, ec * vf.x);
            ov[i + 1] = fma(ov[i + 1], eo, ec * vf.y);
        }
    }
    threadgroup float sm_m[4];
    threadgroup float sm_l[4];
    threadgroup float sm_o[4 * 256];
    if (lane == 0) {
        sm_m[wid] = m_w;
        sm_l[wid] = l_w;
    }
    for (int i = 0; i < dl; ++i) sm_o[wid * 256 + lane * dl + i] = ov[i];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (wid == 0) {
        float mg = fmax(fmax(sm_m[0], sm_m[1]), fmax(sm_m[2], sm_m[3]));
        float w0 = exp2(sm_m[0] - mg);
        float w1 = exp2(sm_m[1] - mg);
        float w2 = exp2(sm_m[2] - mg);
        float w3 = exp2(sm_m[3] - mg);
        float denom = sm_l[0] * w0 + sm_l[1] * w1 + sm_l[2] * w2 + sm_l[3] * w3;
        float inv = (denom > 0.0f) ? (1.0f / denom) : 0.0f;
        device float* oh = out + (ulong(u) * ulong(p.n_head) + ulong(h)) * ulong(p.dh);
        for (int i = 0; i < dl; ++i) {
            int d = lane * dl + i;
            oh[d] = (sm_o[0 * 256 + d] * w0 + sm_o[1 * 256 + d] * w1 + sm_o[2 * 256 + d] * w2 + sm_o[3 * 256 + d] * w3) * inv;
        }
    }
}
