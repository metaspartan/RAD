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
        half2 kh2 = as_type<half2>(kp[0]);
        float sk = float(kh2.x);
        float sr = float(kh2.y);
        float dm = 0.0f;
        float dr = 0.0f;
        for (int i = 0; i < dl; ++i) {
            int q_idx = ((kp[1 + i * p.bits + 0] & lmask) ? 1 : 0)
                      | ((kp[1 + i * p.bits + 1] & lmask) ? 2 : 0)
                      | ((kp[1 + i * p.bits + 2] & lmask) ? 4 : 0);
            if (p.bits == 4) q_idx |= ((kp[1 + i * p.bits + 3] & lmask) ? 8 : 0);
            float cv = (p.bits == 3) ? TQ3_C[q_idx] : TQ4_C[q_idx];
            dm = fma(q1[i], cv, dm);
            uint qs = kp[1 + dl * p.bits + i];
            dr += (qs & lmask) ? q2[i] : -q2[i];
        }
        float dot = simd_sum(fma(sk, dm, sr * dr));
        if (p.softcap > 0.0f) dot = p.softcap * tanh(dot / p.softcap) * LOG2E;
        const device uint* vp = v_tq + (ulong(pos) * ulong(p.n_head_kv) + ulong(kh)) * ulong(vw);
        float sv = float(as_type<half2>(vp[0]).x);
        if (dot > m_w) {
            float eo = exp2(m_w - dot);
            l_w = fma(l_w, eo, 1.0f);
            m_w = dot;
            for (int i = 0; i < dl; ++i) {
                int v_idx = ((vp[1 + i * p.bits + 0] & lmask) ? 1 : 0)
                          | ((vp[1 + i * p.bits + 1] & lmask) ? 2 : 0)
                          | ((vp[1 + i * p.bits + 2] & lmask) ? 4 : 0);
                if (p.bits == 4) v_idx |= ((vp[1 + i * p.bits + 3] & lmask) ? 8 : 0);
                float cv = (p.bits == 3) ? TQ3_C[v_idx] : TQ4_C[v_idx];
                o_w[i] = fma(o_w[i], eo, sv * cv);
            }
        } else {
            float ec = exp2(dot - m_w);
            l_w += ec;
            float esv = ec * sv;
            for (int i = 0; i < dl; ++i) {
                int v_idx = ((vp[1 + i * p.bits + 0] & lmask) ? 1 : 0)
                          | ((vp[1 + i * p.bits + 1] & lmask) ? 2 : 0)
                          | ((vp[1 + i * p.bits + 2] & lmask) ? 4 : 0);
                if (p.bits == 4) v_idx |= ((vp[1 + i * p.bits + 3] & lmask) ? 8 : 0);
                float cv = (p.bits == 3) ? TQ3_C[v_idx] : TQ4_C[v_idx];
                o_w[i] = fma(esv, cv, o_w[i]);
            }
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
    int qi = int(tgid.y) * 4 + wid;
    if (kh >= p.n_head_kv || qi >= total_q) return;
    int dl = p.dh >> 5;
    int t = qi / gqa;
    int h = kh * gqa + (qi % gqa);
    int end = (p.is_tree != 0) ? (p.pos0 + p.b_cnt) : (p.pos0 + t + 1);
    int start = (p.swa_window > 0 && end > p.swa_window) ? (end - p.swa_window) : 0;
    float inv_sqrt_d = rsqrt(float(p.dh));
    const float LOG2E = 1.4426950408889634f;
    float q_scale = inv_sqrt_d * (p.softcap > 0.0f ? 1.0f : LOG2E);
    ulong anc = (p.is_tree != 0 && p.has_anc != 0) ? d_tree_anc[t] : ~0ul;
    uint lmask = 1u << uint(lane);

    const device float* qh = q + (ulong(t) * ulong(p.n_head) + ulong(h)) * ulong(p.dh);
    float q1[8];
    float q2[8];
    float o_reg[8];
    for (int i = 0; i < dl; ++i) {
        int d = lane * dl + i;
        q1[i] = qh[d] * q_scale * tq_sign(d, 0x51a7c3d9u);
        o_reg[i] = 0.0f;
    }
    tq_fwht_warp(q1, dl, lane, inv_sqrt_d);
    for (int i = 0; i < dl; ++i) {
        int d = lane * dl + i;
        q2[i] = q1[i] * tq_sign(d, 0xa3f19b27u);
    }
    tq_fwht_warp(q2, dl, lane, inv_sqrt_d);

    int kw = 1 + dl * (p.bits + 1);
    int vw = 1 + dl * p.bits;
    float m_loc = -1e30f;
    float l_loc = 0.0f;
    for (int s = start; s < end; ++s) {
        if (p.is_tree != 0 && s >= p.pos0) {
            int j = s - p.pos0;
            if (((anc >> uint(j)) & 1ul) == 0ul) continue;
        }
        const device uint* kp = k_tq + (ulong(s) * ulong(p.n_head_kv) + ulong(kh)) * ulong(kw);
        half2 kh2 = as_type<half2>(kp[0]);
        float sk = float(kh2.x);
        float sr = float(kh2.y);
        float dm = 0.0f;
        float dr = 0.0f;
        for (int i = 0; i < dl; ++i) {
            int q_idx = ((kp[1 + i * p.bits + 0] & lmask) ? 1 : 0)
                      | ((kp[1 + i * p.bits + 1] & lmask) ? 2 : 0)
                      | ((kp[1 + i * p.bits + 2] & lmask) ? 4 : 0);
            if (p.bits == 4) q_idx |= ((kp[1 + i * p.bits + 3] & lmask) ? 8 : 0);
            float cv = (p.bits == 3) ? TQ3_C[q_idx] : TQ4_C[q_idx];
            dm = fma(q1[i], cv, dm);
            uint qs = kp[1 + dl * p.bits + i];
            dr += (qs & lmask) ? q2[i] : -q2[i];
        }
        float dot = simd_sum(fma(sk, dm, sr * dr));
        if (p.softcap > 0.0f) dot = p.softcap * tanh(dot / p.softcap) * LOG2E;
        const device uint* vp = v_tq + (ulong(s) * ulong(p.n_head_kv) + ulong(kh)) * ulong(vw);
        float sv = float(as_type<half2>(vp[0]).x);
        if (dot > m_loc) {
            float eo = exp2(m_loc - dot);
            l_loc = fma(l_loc, eo, 1.0f);
            m_loc = dot;
            for (int i = 0; i < dl; ++i) {
                int v_idx = ((vp[1 + i * p.bits + 0] & lmask) ? 1 : 0)
                          | ((vp[1 + i * p.bits + 1] & lmask) ? 2 : 0)
                          | ((vp[1 + i * p.bits + 2] & lmask) ? 4 : 0);
                if (p.bits == 4) v_idx |= ((vp[1 + i * p.bits + 3] & lmask) ? 8 : 0);
                float cv = (p.bits == 3) ? TQ3_C[v_idx] : TQ4_C[v_idx];
                o_reg[i] = fma(o_reg[i], eo, sv * cv);
            }
        } else {
            float ec = exp2(dot - m_loc);
            l_loc += ec;
            float esv = ec * sv;
            for (int i = 0; i < dl; ++i) {
                int v_idx = ((vp[1 + i * p.bits + 0] & lmask) ? 1 : 0)
                          | ((vp[1 + i * p.bits + 1] & lmask) ? 2 : 0)
                          | ((vp[1 + i * p.bits + 2] & lmask) ? 4 : 0);
                if (p.bits == 4) v_idx |= ((vp[1 + i * p.bits + 3] & lmask) ? 8 : 0);
                float cv = (p.bits == 3) ? TQ3_C[v_idx] : TQ4_C[v_idx];
                o_reg[i] = fma(esv, cv, o_reg[i]);
            }
        }
    }
    float inv = (l_loc > 0.0f) ? (1.0f / l_loc) : 0.0f;
    for (int i = 0; i < dl; ++i) o_reg[i] *= inv;
    tq_fwht_warp(o_reg, dl, lane, inv_sqrt_d);
    device float* oh = out + (ulong(t) * ulong(p.n_head) + ulong(h)) * ulong(p.dh);
    for (int i = 0; i < dl; ++i) {
        int d = lane * dl + i;
        oh[d] = o_reg[i] * tq_sign(d, 0x51a7c3d9u);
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
    bool active = (kh < p.n_head_kv && qi < total_q);
    int dl = p.dh >> 5;
    int t = active ? (qi / gqa) : 0;
    int h = active ? (kh * gqa + (qi % gqa)) : 0;
    int end_all = p.pos0 + p.b_cnt;
    int start_all = (p.swa_window > 0 && end_all > p.swa_window) ? (end_all - p.swa_window) : 0;
    int span = end_all - start_all;
    int chunk = (span + p.n_splits - 1) / p.n_splits;
    int s_beg = start_all + sp * chunk;
    int s_end = min(end_all, s_beg + chunk);
    int q_end = (p.is_tree != 0) ? end_all : (p.pos0 + t + 1);
    int q_start = (p.swa_window > 0 && q_end > p.swa_window) ? (q_end - p.swa_window) : 0;
    float inv_sqrt_d = rsqrt(float(p.dh));
    const float LOG2E = 1.4426950408889634f;
    float q_scale = inv_sqrt_d * (p.softcap > 0.0f ? 1.0f : LOG2E);
    ulong anc = (active && p.is_tree != 0 && p.has_anc != 0) ? d_tree_anc[t] : ~0ul;
    uint lmask = 1u << uint(lane);

    float q1[8];
    float q2[8];
    float o_reg[8];
    if (active) {
        const device float* qh = q + (ulong(t) * ulong(p.n_head) + ulong(h)) * ulong(p.dh);
        for (int i = 0; i < dl; ++i) {
            int d = lane * dl + i;
            q1[i] = qh[d] * q_scale * tq_sign(d, 0x51a7c3d9u);
            o_reg[i] = 0.0f;
        }
        tq_fwht_warp(q1, dl, lane, inv_sqrt_d);
        for (int i = 0; i < dl; ++i) {
            int d = lane * dl + i;
            q2[i] = q1[i] * tq_sign(d, 0xa3f19b27u);
        }
        tq_fwht_warp(q2, dl, lane, inv_sqrt_d);
    } else {
        for (int i = 0; i < dl; ++i) { q1[i] = 0.0f; q2[i] = 0.0f; o_reg[i] = 0.0f; }
    }

    int kw = 1 + dl * (p.bits + 1);
    int vw = 1 + dl * p.bits;
    threadgroup uint sm_k[8][42];

    float m_loc = -1e30f;
    float l_loc = 0.0f;
    for (int s0 = s_beg; s0 < s_end; s0 += 8) {
        int s_load = s0 + wid;
        if (s_load < s_end) {
            const device uint* kp = k_tq + (ulong(s_load) * ulong(p.n_head_kv) + ulong(kh)) * ulong(kw);
            for (int w = lane; w < kw; w += 32) sm_k[wid][w] = kp[w];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (active) {
            int tile_n = min(8, s_end - s0);
            for (int k = 0; k < tile_n; ++k) {
                int s = s0 + k;
                if (s < q_start || s >= q_end) continue;
                if (p.is_tree != 0 && s >= p.pos0) {
                    int j = s - p.pos0;
                    if (((anc >> uint(j)) & 1ul) == 0ul) continue;
                }
                const threadgroup uint* kp = sm_k[k];
                half2 kh2 = as_type<half2>(kp[0]);
                float sk = float(kh2.x);
                float sr = float(kh2.y);
                float dm = 0.0f;
                float dr = 0.0f;
                for (int i = 0; i < dl; ++i) {
                    float cv = (p.bits == 3)
                        ? tq3_decode_bits(kp[1 + i * 3 + 0], kp[1 + i * 3 + 1], kp[1 + i * 3 + 2], lmask)
                        : tq4_decode_bits(kp[1 + i * 4 + 0], kp[1 + i * 4 + 1], kp[1 + i * 4 + 2], kp[1 + i * 4 + 3], lmask);
                    dm = fma(q1[i], cv, dm);
                    uint qs = kp[1 + dl * p.bits + i];
                    dr += (qs & lmask) ? q2[i] : -q2[i];
                }
                float dot = simd_sum(fma(sk, dm, sr * dr));
                if (p.softcap > 0.0f) dot = p.softcap * tanh(dot / p.softcap) * LOG2E;
                if (dot > m_loc) {
                    float eo = exp2(m_loc - dot);
                    l_loc = fma(l_loc, eo, 1.0f);
                    m_loc = dot;
                    const device uint* vp = v_tq + (ulong(s) * ulong(p.n_head_kv) + ulong(kh)) * ulong(vw);
                    float sv = float(as_type<half2>(vp[0]).x);
                    for (int i = 0; i < dl; ++i) {
                        float cv = (p.bits == 3)
                            ? tq3_decode_bits(vp[1 + i * 3 + 0], vp[1 + i * 3 + 1], vp[1 + i * 3 + 2], lmask)
                            : tq4_decode_bits(vp[1 + i * 4 + 0], vp[1 + i * 4 + 1], vp[1 + i * 4 + 2], vp[1 + i * 4 + 3], lmask);
                        o_reg[i] = fma(o_reg[i], eo, sv * cv);
                    }
                } else if (dot >= m_loc - 24.0f) {
                    float ec = exp2(dot - m_loc);
                    l_loc += ec;
                    const device uint* vp = v_tq + (ulong(s) * ulong(p.n_head_kv) + ulong(kh)) * ulong(vw);
                    float sv = float(as_type<half2>(vp[0]).x);
                    float esv = ec * sv;
                    for (int i = 0; i < dl; ++i) {
                        float cv = (p.bits == 3)
                            ? tq3_decode_bits(vp[1 + i * 3 + 0], vp[1 + i * 3 + 1], vp[1 + i * 3 + 2], lmask)
                            : tq4_decode_bits(vp[1 + i * 4 + 0], vp[1 + i * 4 + 1], vp[1 + i * 4 + 2], vp[1 + i * 4 + 3], lmask);
                        o_reg[i] = fma(esv, cv, o_reg[i]);
                    }
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (active) {
        ulong sidx = (ulong(t) * ulong(p.n_head) + ulong(h)) * ulong(p.n_splits) + ulong(sp);
        if (lane == 0) {
            sk_m[sidx] = m_loc;
            sk_l[sidx] = l_loc;
        }
        device float* op = sk_o + sidx * ulong(p.dh);
        for (int i = 0; i < dl; ++i) op[lane * dl + i] = o_reg[i];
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
    int lane = int(tid);
    int dl = p.dh >> 5;
    ulong base = (ulong(t) * ulong(p.n_head) + ulong(h)) * ulong(p.n_splits);
    float m_max = -1e30f;
    for (int sp = 0; sp < p.n_splits; ++sp) {
        float ms = sk_m[base + ulong(sp)];
        if (ms > m_max) m_max = ms;
    }
    float l_sum = 0.0f;
    float fin[8];
    for (int i = 0; i < dl; ++i) fin[i] = 0.0f;
    for (int sp = 0; sp < p.n_splits; ++sp) {
        float ls = sk_l[base + ulong(sp)];
        if (ls > 0.0f) {
            float w = exp2(sk_m[base + ulong(sp)] - m_max);
            l_sum += ls * w;
            const device float* op = sk_o + (base + ulong(sp)) * ulong(p.dh);
            for (int i = 0; i < dl; ++i) fin[i] = fma(w, op[lane * dl + i], fin[i]);
        }
    }
    float inv = (l_sum > 0.0f) ? (1.0f / l_sum) : 0.0f;
    for (int i = 0; i < dl; ++i) fin[i] *= inv;
    tq_fwht_warp(fin, dl, lane, rsqrt(float(p.dh)));
    device float* oh = out + (ulong(t) * ulong(p.n_head) + ulong(h)) * ulong(p.dh);
    for (int i = 0; i < dl; ++i) {
        int d = lane * dl + i;
        oh[d] = fin[i] * tq_sign(d, 0x51a7c3d9u);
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
