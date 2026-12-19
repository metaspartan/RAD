struct DStreamerAttnF16Params {
    int kv_len;
    int blk_len;
    int n_head;
    int n_head_kv;
    int dh;
    int max_ctx;
    int attn_window;
    int has_kv;
};

struct DStreamerAttnTqParams {
    int kv_len;
    int blk_len;
    int n_head;
    int n_head_kv;
    int dh;
    int attn_window;
    int bits;
    int has_kv;
};

struct DStreamerGruParams {
    int batch;
    int gru_hidden;
    int has_bih;
    int has_bhh;
};

struct DStreamerSwiGluParams {
    int batch;
    int mlp_rank;
};

struct DStreamerConcatParams {
    int batch;
    int dim_a;
    int dim_b;
};

kernel void mtl_dstreamer_attn_f16(
    const device float* q [[buffer(0)]],
    const device float* k_blk [[buffer(1)]],
    const device float* v_blk [[buffer(2)]],
    const device half* k_cache [[buffer(3)]],
    const device half* v_cache [[buffer(4)]],
    device float* out [[buffer(5)]],
    constant DStreamerAttnF16Params& p [[buffer(6)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    int h = int(tgid.x);
    int t = int(tgid.y);
    if (h >= p.n_head || t >= p.blk_len) return;
    int group = max(1, p.n_head / p.n_head_kv);
    int kh = h / group;
    int lane = int(tid & 31u);
    int wid = int(tid >> 5u);
    float scale = rsqrt(float(p.dh));
    int lo = (p.attn_window > 0 && p.kv_len > p.attn_window) ? (p.kv_len - p.attn_window) : 0;
    const device float* qh = q + (ulong(t) * ulong(p.n_head) + ulong(h)) * ulong(p.dh);

    float qreg[8];
    int n_iters = (p.dh + 31) >> 5;
    for (int i = 0; i < n_iters; ++i) {
        int d = lane + i * 32;
        qreg[i] = (d < p.dh) ? (qh[d] * scale) : 0.0f;
    }

    float m_w = -1e30f;
    float l_w = 0.0f;
    float o_w[8];
    for (int i = 0; i < 8; ++i) o_w[i] = 0.0f;

    if (p.has_kv != 0 && p.kv_len > lo) {
        for (int pos = lo + wid; pos < p.kv_len; pos += 4) {
            ulong kv_off = (ulong(pos) * ulong(p.n_head_kv) + ulong(kh)) * ulong(p.dh);
            const device half* kp = k_cache + kv_off;
            const device half* vp = v_cache + kv_off;
            float dot = 0.0f;
            for (int i = 0; i < n_iters; ++i) {
                int d = lane + i * 32;
                if (d < p.dh) dot = fma(qreg[i], float(kp[d]), dot);
            }
            dot = simd_sum(dot);
            float nm = max(m_w, dot);
            float a = (m_w > -1e29f) ? exp(m_w - nm) : 0.0f;
            float b = exp(dot - nm);
            l_w = l_w * a + b;
            m_w = nm;
            for (int i = 0; i < n_iters; ++i) {
                int d = lane + i * 32;
                if (d < p.dh) o_w[i] = fma(o_w[i], a, b * float(vp[d]));
            }
        }
    }

    for (int j = wid; j < p.blk_len; j += 4) {
        const device float* kp = k_blk + (ulong(j) * ulong(p.n_head_kv) + ulong(kh)) * ulong(p.dh);
        const device float* vp = v_blk + (ulong(j) * ulong(p.n_head_kv) + ulong(kh)) * ulong(p.dh);
        float dot = 0.0f;
        for (int i = 0; i < n_iters; ++i) {
            int d = lane + i * 32;
            if (d < p.dh) dot = fma(qreg[i], kp[d], dot);
        }
        dot = simd_sum(dot);
        float nm = max(m_w, dot);
        float a = (m_w > -1e29f) ? exp(m_w - nm) : 0.0f;
        float b = exp(dot - nm);
        l_w = l_w * a + b;
        m_w = nm;
        for (int i = 0; i < n_iters; ++i) {
            int d = lane + i * 32;
            if (d < p.dh) o_w[i] = fma(o_w[i], a, b * vp[d]);
        }
    }

    threadgroup float sm_m[4];
    threadgroup float sm_l[4];
    threadgroup float sm_o[4][256];
    if (lane == 0) {
        sm_m[wid] = m_w;
        sm_l[wid] = l_w;
    }
    for (int i = 0; i < n_iters; ++i) {
        int d = lane + i * 32;
        if (d < p.dh) sm_o[wid][d] = o_w[i];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (wid == 0) {
        float mg = max(max(sm_m[0], sm_m[1]), max(sm_m[2], sm_m[3]));
        float w0 = (sm_l[0] > 0.0f) ? exp(sm_m[0] - mg) : 0.0f;
        float w1 = (sm_l[1] > 0.0f) ? exp(sm_m[1] - mg) : 0.0f;
        float w2 = (sm_l[2] > 0.0f) ? exp(sm_m[2] - mg) : 0.0f;
        float w3 = (sm_l[3] > 0.0f) ? exp(sm_m[3] - mg) : 0.0f;
        float denom = sm_l[0] * w0 + sm_l[1] * w1 + sm_l[2] * w2 + sm_l[3] * w3;
        float inv = (denom > 0.0f) ? (1.0f / denom) : 0.0f;
        device float* oh = out + (ulong(t) * ulong(p.n_head) + ulong(h)) * ulong(p.dh);
        for (int i = 0; i < n_iters; ++i) {
            int d = lane + i * 32;
            if (d < p.dh) {
                oh[d] = (sm_o[0][d] * w0 + sm_o[1][d] * w1 + sm_o[2][d] * w2 + sm_o[3][d] * w3) * inv;
            }
        }
    }
}

kernel void mtl_dstreamer_attn_tq(
    const device float* q [[buffer(0)]],
    const device float* k_blk [[buffer(1)]],
    const device float* v_blk [[buffer(2)]],
    const device uint* k_tq [[buffer(3)]],
    const device uint* v_tq [[buffer(4)]],
    device float* out [[buffer(5)]],
    constant DStreamerAttnTqParams& p [[buffer(6)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    int h = int(tgid.x);
    int t = int(tgid.y);
    if (h >= p.n_head || t >= p.blk_len) return;
    int group = max(1, p.n_head / p.n_head_kv);
    int kh = h / group;
    int lane = int(tid & 31u);
    int wid = int(tid >> 5u);
    uint lmask = 1u << uint(lane);
    int dl = p.dh >> 5;
    float inv_sqrt_d = rsqrt(float(p.dh));
    const float LOG2E = 1.4426950408889634f;
    float q_scale = inv_sqrt_d * LOG2E;
    int lo = (p.attn_window > 0 && p.kv_len > p.attn_window) ? (p.kv_len - p.attn_window) : 0;
    const device float* qh = q + (ulong(t) * ulong(p.n_head) + ulong(h)) * ulong(p.dh);

    float q1[8], q2[8];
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
    for (int i = 0; i < 8; ++i) o_w[i] = 0.0f;

    if (p.has_kv != 0 && p.kv_len > lo) {
        for (int pos = lo + wid; pos < p.kv_len; pos += 4) {
            const device uint* kp = k_tq + (ulong(pos) * ulong(p.n_head_kv) + ulong(kh)) * ulong(kw);
            uint raw0 = (lane < kw) ? kp[lane] : 0u;
            uint raw1 = (lane + 32 < kw) ? kp[lane + 32] : 0u;
            uint kh_u = simd_broadcast(raw0, 0);
            half2 kh2 = as_type<half2>(kh_u);
            float sk = float(kh2.x);
            float sr = float(kh2.y);
            float dm = 0.0f, dr = 0.0f;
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
            const device uint* vp = v_tq + (ulong(pos) * ulong(p.n_head_kv) + ulong(kh)) * ulong(vw);
            uint vr0 = (lane < vw) ? vp[lane] : 0u;
            uint vr1 = (lane + 32 < vw) ? vp[lane + 32] : 0u;
            uint vh_u = simd_broadcast(vr0, 0);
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
    }

    threadgroup float sm_m[4];
    threadgroup float sm_l[4];
    threadgroup float sm_o[4][256];
    if (lane == 0) {
        sm_m[wid] = m_w;
        sm_l[wid] = l_w;
    }
    for (int i = 0; i < dl; ++i) sm_o[wid][lane * dl + i] = o_w[i];
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (wid == 0) {
        float m_tq = max(max(sm_m[0], sm_m[1]), max(sm_m[2], sm_m[3]));
        float w0 = (sm_l[0] > 0.0f) ? exp2(sm_m[0] - m_tq) : 0.0f;
        float w1 = (sm_l[1] > 0.0f) ? exp2(sm_m[1] - m_tq) : 0.0f;
        float w2 = (sm_l[2] > 0.0f) ? exp2(sm_m[2] - m_tq) : 0.0f;
        float w3 = (sm_l[3] > 0.0f) ? exp2(sm_m[3] - m_tq) : 0.0f;
        float l_tq = sm_l[0] * w0 + sm_l[1] * w1 + sm_l[2] * w2 + sm_l[3] * w3;
        float o_tq[8];
        for (int i = 0; i < dl; ++i) {
            int d = lane * dl + i;
            o_tq[i] = sm_o[0][d] * w0 + sm_o[1][d] * w1 + sm_o[2][d] * w2 + sm_o[3][d] * w3;
        }
        if (l_tq > 0.0f) {
            tq_fwht_warp(o_tq, dl, lane, inv_sqrt_d);
            for (int i = 0; i < dl; ++i) o_tq[i] *= tq_sign(lane * dl + i, 0x51a7c3d9u);
        } else {
            for (int i = 0; i < dl; ++i) o_tq[i] = 0.0f;
            m_tq = -1e30f;
        }

        float m_blk = -1e30f;
        float l_blk = 0.0f;
        float o_blk[8];
        for (int i = 0; i < 8; ++i) o_blk[i] = 0.0f;

        for (int j = 0; j < p.blk_len; ++j) {
            const device float* kp = k_blk + (ulong(j) * ulong(p.n_head_kv) + ulong(kh)) * ulong(p.dh);
            const device float* vp = v_blk + (ulong(j) * ulong(p.n_head_kv) + ulong(kh)) * ulong(p.dh);
            float dot = 0.0f;
            for (int i = 0; i < dl; ++i) {
                int d = lane * dl + i;
                dot = fma(qh[d] * q_scale, kp[d], dot);
            }
            dot = simd_sum(dot);
            float eo = 1.0f, ec = 1.0f;
            if (dot > m_blk) {
                eo = (m_blk > -1e29f) ? exp2(m_blk - dot) : 0.0f;
                l_blk = fma(l_blk, eo, 1.0f);
                m_blk = dot;
            } else {
                ec = exp2(dot - m_blk);
                l_blk += ec;
            }
            for (int i = 0; i < dl; ++i) {
                int d = lane * dl + i;
                o_blk[i] = fma(o_blk[i], eo, ec * vp[d]);
            }
        }

        float m = max(m_tq, m_blk);
        float wt = (l_tq > 0.0f) ? exp2(m_tq - m) : 0.0f;
        float wb = (l_blk > 0.0f) ? exp2(m_blk - m) : 0.0f;
        float denom = l_tq * wt + l_blk * wb;
        float inv = (denom > 0.0f) ? (1.0f / denom) : 0.0f;
        device float* oh = out + (ulong(t) * ulong(p.n_head) + ulong(h)) * ulong(p.dh);
        for (int i = 0; i < dl; ++i) {
            int d = lane * dl + i;
            oh[d] = (o_tq[i] * wt + o_blk[i] * wb) * inv;
        }
    }
}

kernel void mtl_dstreamer_gru_step(
    const device float* ih [[buffer(0)]],
    const device float* hh [[buffer(1)]],
    const device float* b_ih [[buffer(2)]],
    const device float* b_hh [[buffer(3)]],
    const device float* g_in [[buffer(4)]],
    device float* g_out [[buffer(5)]],
    constant DStreamerGruParams& p [[buffer(6)]],
    uint gid [[thread_position_in_grid]]
) {
    int idx = int(gid);
    int total = p.batch * p.gru_hidden;
    if (idx >= total) return;
    int t = idx / p.gru_hidden;
    int j = idx - t * p.gru_hidden;
    int g3 = 3 * p.gru_hidden;
    const device float* iht = ih + ulong(t) * ulong(g3);
    const device float* hht = hh + ulong(t) * ulong(g3);
    float ir = iht[j] + (p.has_bih ? b_ih[j] : 0.0f);
    float iz = iht[p.gru_hidden + j] + (p.has_bih ? b_ih[p.gru_hidden + j] : 0.0f);
    float in_v = iht[2 * p.gru_hidden + j] + (p.has_bih ? b_ih[2 * p.gru_hidden + j] : 0.0f);
    float hr = hht[j] + (p.has_bhh ? b_hh[j] : 0.0f);
    float hz = hht[p.gru_hidden + j] + (p.has_bhh ? b_hh[p.gru_hidden + j] : 0.0f);
    float hn = hht[2 * p.gru_hidden + j] + (p.has_bhh ? b_hh[2 * p.gru_hidden + j] : 0.0f);
    float r = 1.0f / (1.0f + exp(-(ir + hr)));
    float z = 1.0f / (1.0f + exp(-(iz + hz)));
    float n = tanh(in_v + r * hn);
    g_out[idx] = (1.0f - z) * n + z * g_in[idx];
}

kernel void mtl_dstreamer_swiglu_split(
    const device float* gate_up [[buffer(0)]],
    device float* out [[buffer(1)]],
    constant DStreamerSwiGluParams& p [[buffer(2)]],
    uint gid [[thread_position_in_grid]]
) {
    int idx = int(gid);
    int total = p.batch * p.mlp_rank;
    if (idx >= total) return;
    int t = idx / p.mlp_rank;
    int j = idx - t * p.mlp_rank;
    const device float* src = gate_up + ulong(t) * ulong(2 * p.mlp_rank);
    float g = src[j];
    float u = src[p.mlp_rank + j];
    out[idx] = (g / (1.0f + exp(-g))) * u;
}

kernel void mtl_dstreamer_concat_f32(
    const device float* a [[buffer(0)]],
    const device float* b [[buffer(1)]],
    device float* out [[buffer(2)]],
    constant DStreamerConcatParams& p [[buffer(3)]],
    uint gid [[thread_position_in_grid]]
) {
    int dim_out = p.dim_a + p.dim_b;
    int idx = int(gid);
    int total = p.batch * dim_out;
    if (idx >= total) return;
    int t = idx / dim_out;
    int j = idx - t * dim_out;
    out[idx] = (j < p.dim_a) ? a[ulong(t) * ulong(p.dim_a) + ulong(j)] : b[ulong(t) * ulong(p.dim_b) + ulong(j - p.dim_a)];
}
