struct DStreamerAttnF16Params {
    int kv_len;
    int blk_len;
    int n_head;
    int n_head_kv;
    int dh;
    int max_ctx;
    int attn_window;
    int has_kv;
    int use_dpos;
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
    int has_hh;
};

struct DStreamerSwiGluParams {
    int batch;
    int mlp_rank;
    int write_f32;
    int write_q8;
};

struct DStreamerConcatParams {
    int batch;
    int dim_a;
    int dim_b;
};

struct DStreamerShortlistExtractParams {
    int vocab;
    int n_rows;
    int n_cand;
};

struct DStreamerShortlistLmHeadParams {
    int batch;
    int n_cand;
    int k_dim;
    int is_q4;
    float softcap;
};

kernel void mtl_dstreamer_attn_f16_d128(
    const device float* q [[buffer(0)]],
    const device float* k_blk [[buffer(1)]],
    const device float* v_blk [[buffer(2)]],
    const device half* k_cache [[buffer(3)]],
    const device half* v_cache [[buffer(4)]],
    device float* out [[buffer(5)]],
    const device int* d_kv_len [[buffer(6)]],
    constant DStreamerAttnF16Params& p [[buffer(7)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    int h = int(tgid.x);
    int t0 = int(tgid.y) * 4;
    if (h >= p.n_head || t0 >= p.blk_len) return;
    int nt = min(4, p.blk_len - t0);
    int kv_len = (p.use_dpos != 0) ? d_kv_len[0] : p.kv_len;
    int group = max(1, p.n_head / p.n_head_kv);
    int kh = h / group;
    int lane = int(tid & 31u);
    int wid = int(tid >> 5u);
    float scale = rsqrt(float(p.dh));
    bool causal_blk = (p.attn_window < 0);
    int eff_win = causal_blk ? -(p.attn_window + 1) : p.attn_window;
    int lo = (eff_win > 0 && kv_len > eff_win) ? (kv_len - eff_win) : 0;
    int n_iters = (p.dh + 31) >> 5;

    float qreg[4][4];
    float m_w[4];
    float l_w[4];
    float o_w[4][4];
    for (int qt = 0; qt < 4; ++qt) {
        m_w[qt] = -1e30f;
        l_w[qt] = 0.0f;
        for (int i = 0; i < 4; ++i) {
            qreg[qt][i] = 0.0f;
            o_w[qt][i] = 0.0f;
        }
    }
    for (int qt = 0; qt < nt; ++qt) {
        const device float* qh = q + (ulong(t0 + qt) * ulong(p.n_head) + ulong(h)) * ulong(p.dh);
        for (int i = 0; i < n_iters; ++i) {
            int d = lane + i * 32;
            qreg[qt][i] = (d < p.dh) ? (qh[d] * scale) : 0.0f;
        }
    }

    if (p.has_kv != 0 && kv_len > lo) {
        for (int pos = lo + wid; pos < kv_len; pos += 4) {
            ulong kv_off = (ulong(pos) * ulong(p.n_head_kv) + ulong(kh)) * ulong(p.dh);
            const device half* kp = k_cache + kv_off;
            const device half* vp = v_cache + kv_off;
            float k0 = (lane < p.dh) ? float(kp[lane]) : 0.0f;
            float k1 = (lane + 32 < p.dh) ? float(kp[lane + 32]) : 0.0f;
            float k2 = (lane + 64 < p.dh) ? float(kp[lane + 64]) : 0.0f;
            float k3 = (lane + 96 < p.dh) ? float(kp[lane + 96]) : 0.0f;
            float v0 = (lane < p.dh) ? float(vp[lane]) : 0.0f;
            float v1 = (lane + 32 < p.dh) ? float(vp[lane + 32]) : 0.0f;
            float v2 = (lane + 64 < p.dh) ? float(vp[lane + 64]) : 0.0f;
            float v3 = (lane + 96 < p.dh) ? float(vp[lane + 96]) : 0.0f;
            for (int qt = 0; qt < nt; ++qt) {
                float dot = fma(qreg[qt][0], k0, fma(qreg[qt][1], k1, fma(qreg[qt][2], k2, qreg[qt][3] * k3)));
                dot = simd_sum(dot);
                float nm = max(m_w[qt], dot);
                float a = (m_w[qt] > -1e29f) ? exp(m_w[qt] - nm) : 0.0f;
                float b = exp(dot - nm);
                l_w[qt] = l_w[qt] * a + b;
                m_w[qt] = nm;
                o_w[qt][0] = fma(o_w[qt][0], a, b * v0);
                o_w[qt][1] = fma(o_w[qt][1], a, b * v1);
                o_w[qt][2] = fma(o_w[qt][2], a, b * v2);
                o_w[qt][3] = fma(o_w[qt][3], a, b * v3);
            }
        }
    }

    int j_end = causal_blk ? min(p.blk_len, t0 + nt) : p.blk_len;
    for (int j = wid; j < j_end; j += 4) {
        const device float* kp = k_blk + (ulong(j) * ulong(p.n_head_kv) + ulong(kh)) * ulong(p.dh);
        const device float* vp = v_blk + (ulong(j) * ulong(p.n_head_kv) + ulong(kh)) * ulong(p.dh);
        float k0 = (lane < p.dh) ? kp[lane] : 0.0f;
        float k1 = (lane + 32 < p.dh) ? kp[lane + 32] : 0.0f;
        float k2 = (lane + 64 < p.dh) ? kp[lane + 64] : 0.0f;
        float k3 = (lane + 96 < p.dh) ? kp[lane + 96] : 0.0f;
        float v0 = (lane < p.dh) ? vp[lane] : 0.0f;
        float v1 = (lane + 32 < p.dh) ? vp[lane + 32] : 0.0f;
        float v2 = (lane + 64 < p.dh) ? vp[lane + 64] : 0.0f;
        float v3 = (lane + 96 < p.dh) ? vp[lane + 96] : 0.0f;
        for (int qt = 0; qt < nt; ++qt) {
            if (causal_blk && j > t0 + qt) continue;
            float dot = fma(qreg[qt][0], k0, fma(qreg[qt][1], k1, fma(qreg[qt][2], k2, qreg[qt][3] * k3)));
            dot = simd_sum(dot);
            float nm = max(m_w[qt], dot);
            float a = (m_w[qt] > -1e29f) ? exp(m_w[qt] - nm) : 0.0f;
            float b = exp(dot - nm);
            l_w[qt] = l_w[qt] * a + b;
            m_w[qt] = nm;
            o_w[qt][0] = fma(o_w[qt][0], a, b * v0);
            o_w[qt][1] = fma(o_w[qt][1], a, b * v1);
            o_w[qt][2] = fma(o_w[qt][2], a, b * v2);
            o_w[qt][3] = fma(o_w[qt][3], a, b * v3);
        }
    }

    threadgroup float sm_m[4];
    threadgroup float sm_l[4];
    threadgroup float sm_o[4][128];
    for (int qt = 0; qt < nt; ++qt) {
        if (lane == 0) {
            sm_m[wid] = m_w[qt];
            sm_l[wid] = l_w[qt];
        }
        for (int i = 0; i < n_iters; ++i) {
            int d = lane + i * 32;
            if (d < p.dh) sm_o[wid][d] = o_w[qt][i];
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
            device float* oh = out + (ulong(t0 + qt) * ulong(p.n_head) + ulong(h)) * ulong(p.dh);
            for (int i = 0; i < n_iters; ++i) {
                int d = lane + i * 32;
                if (d < p.dh) {
                    oh[d] = (sm_o[0][d] * w0 + sm_o[1][d] * w1 + sm_o[2][d] * w2 + sm_o[3][d] * w3) * inv;
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

kernel void mtl_dstreamer_attn_f16_d256(
    const device float* q [[buffer(0)]],
    const device float* k_blk [[buffer(1)]],
    const device float* v_blk [[buffer(2)]],
    const device half* k_cache [[buffer(3)]],
    const device half* v_cache [[buffer(4)]],
    device float* out [[buffer(5)]],
    const device int* d_kv_len [[buffer(6)]],
    constant DStreamerAttnF16Params& p [[buffer(7)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    int h = int(tgid.x);
    int t = int(tgid.y);
    if (h >= p.n_head || t >= p.blk_len) return;
    int kv_len = (p.use_dpos != 0) ? d_kv_len[0] : p.kv_len;
    int group = max(1, p.n_head / p.n_head_kv);
    int kh = h / group;
    int lane = int(tid & 31u);
    int wid = int(tid >> 5u);
    float scale = rsqrt(256.0f);
    bool causal_blk = (p.attn_window < 0);
    int eff_win = causal_blk ? -(p.attn_window + 1) : p.attn_window;
    int lo = (eff_win > 0 && kv_len > eff_win) ? (kv_len - eff_win) : 0;
    const device float4* qh4 = reinterpret_cast<const device float4*>(q + (ulong(t) * ulong(p.n_head) + ulong(h)) * 256ul);
    float4 q0 = qh4[lane * 2 + 0] * scale;
    float4 q1 = qh4[lane * 2 + 1] * scale;
    float4 o0 = float4(0.0f);
    float4 o1 = float4(0.0f);
    float m_w = -1e30f;
    float l_w = 0.0f;

    if (p.has_kv != 0 && kv_len > lo) {
        for (int pos = lo + wid; pos < kv_len; pos += 8) {
            ulong kv_off = (ulong(pos) * ulong(p.n_head_kv) + ulong(kh)) * 256ul;
            const device half4* kp4 = reinterpret_cast<const device half4*>(k_cache + kv_off);
            const device half4* vp4 = reinterpret_cast<const device half4*>(v_cache + kv_off);
            float4 k0 = float4(kp4[lane * 2 + 0]);
            float4 k1 = float4(kp4[lane * 2 + 1]);
            float d_val = simd_sum(dot(q0, k0) + dot(q1, k1));
            float nm = max(m_w, d_val);
            float a = (m_w > -1e29f) ? exp(m_w - nm) : 0.0f;
            float b = exp(d_val - nm);
            l_w = l_w * a + b;
            m_w = nm;
            float4 v0 = float4(vp4[lane * 2 + 0]);
            float4 v1 = float4(vp4[lane * 2 + 1]);
            o0 = fma(o0, float4(a), float4(b) * v0);
            o1 = fma(o1, float4(a), float4(b) * v1);
        }
    }

    int j_end = causal_blk ? (t + 1) : p.blk_len;
    for (int j = wid; j < j_end; j += 8) {
        ulong bk_off = (ulong(j) * ulong(p.n_head_kv) + ulong(kh)) * 256ul;
        const device float4* kp4 = reinterpret_cast<const device float4*>(k_blk + bk_off);
        const device float4* vp4 = reinterpret_cast<const device float4*>(v_blk + bk_off);
        float4 k0 = kp4[lane * 2 + 0];
        float4 k1 = kp4[lane * 2 + 1];
        float d_val = simd_sum(dot(q0, k0) + dot(q1, k1));
        float nm = max(m_w, d_val);
        float a = (m_w > -1e29f) ? exp(m_w - nm) : 0.0f;
        float b = exp(d_val - nm);
        l_w = l_w * a + b;
        m_w = nm;
        o0 = fma(o0, float4(a), float4(b) * vp4[lane * 2 + 0]);
        o1 = fma(o1, float4(a), float4(b) * vp4[lane * 2 + 1]);
    }

    threadgroup float sm_m[8];
    threadgroup float sm_l[8];
    threadgroup float4 sm_o[8][64];
    if (lane == 0) {
        sm_m[wid] = m_w;
        sm_l[wid] = l_w;
    }
    sm_o[wid][lane * 2 + 0] = o0;
    sm_o[wid][lane * 2 + 1] = o1;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (wid == 0) {
        float mg = sm_m[0];
        for (int w = 1; w < 8; ++w) mg = max(mg, sm_m[w]);
        float ww[8];
        float denom = 0.0f;
        for (int w = 0; w < 8; ++w) {
            ww[w] = (sm_l[w] > 0.0f) ? exp(sm_m[w] - mg) : 0.0f;
            denom += sm_l[w] * ww[w];
        }
        float inv = (denom > 0.0f) ? (1.0f / denom) : 0.0f;
        float4 a0 = float4(0.0f);
        float4 a1 = float4(0.0f);
        for (int w = 0; w < 8; ++w) {
            a0 = fma(sm_o[w][lane * 2 + 0], float4(ww[w]), a0);
            a1 = fma(sm_o[w][lane * 2 + 1], float4(ww[w]), a1);
        }
        device float4* oh4 = reinterpret_cast<device float4*>(out + (ulong(t) * ulong(p.n_head) + ulong(h)) * 256ul);
        oh4[lane * 2 + 0] = a0 * inv;
        oh4[lane * 2 + 1] = a1 * inv;
    }
}

kernel void mtl_dstreamer_attn_f16(
    const device float* q [[buffer(0)]],
    const device float* k_blk [[buffer(1)]],
    const device float* v_blk [[buffer(2)]],
    const device half* k_cache [[buffer(3)]],
    const device half* v_cache [[buffer(4)]],
    device float* out [[buffer(5)]],
    const device int* d_kv_len [[buffer(6)]],
    constant DStreamerAttnF16Params& p [[buffer(7)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    int h = int(tgid.x);
    int t = int(tgid.y);
    if (h >= p.n_head || t >= p.blk_len) return;
    int kv_len = (p.use_dpos != 0) ? d_kv_len[0] : p.kv_len;
    int group = max(1, p.n_head / p.n_head_kv);
    int kh = h / group;
    int lane = int(tid & 31u);
    int wid = int(tid >> 5u);
    float scale = rsqrt(float(p.dh));
    bool causal_blk = (p.attn_window < 0);
    int eff_win = causal_blk ? -(p.attn_window + 1) : p.attn_window;
    int lo = (eff_win > 0 && kv_len > eff_win) ? (kv_len - eff_win) : 0;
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

    if (p.has_kv != 0 && kv_len > lo) {
        for (int pos = lo + wid; pos < kv_len; pos += 4) {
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

    int j_end = causal_blk ? (t + 1) : p.blk_len;
    for (int j = wid; j < j_end; j += 4) {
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

kernel void mtl_dstreamer_swiglu_q8(
    const device float* gate_up [[buffer(0)]],
    device float* out_f32 [[buffer(1)]],
    device q8_1_blk* out_q8 [[buffer(2)]],
    constant DStreamerSwiGluParams& p [[buffer(3)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    int bi = int(tgid.x);
    int t = int(tgid.y);
    int nblk = p.mlp_rank >> 5;
    if (bi >= nblk || t >= p.batch) return;
    int lane = int(tid);
    int j = bi * 32 + lane;
    const device float* src = gate_up + ulong(t) * ulong(2 * p.mlp_rank);
    float g = src[j];
    float u = src[p.mlp_rank + j];
    float v = (g / (1.0f + exp(-g))) * u;
    if (p.write_f32 != 0) {
        out_f32[ulong(t) * ulong(p.mlp_rank) + ulong(j)] = v;
    }
    if (p.write_q8 != 0) {
        float amax = simd_max(abs(v));
        float d = amax / 127.0f;
        float inv = (d > 0.0f) ? (127.0f / amax) : 0.0f;
        int qi = clamp(int(rint(v * inv)), -127, 127);
        int qsum = simd_sum(qi);
        device q8_1_blk* dst = out_q8 + ulong(t) * ulong(nblk) + ulong(bi);
        if (lane == 0) {
            dst->d = d;
            dst->s = qsum;
        }
        device char* qb = reinterpret_cast<device char*>(dst->q);
        qb[lane] = char(qi);
    }
}

kernel void mtl_dstreamer_gru_step_split(
    const device float* ih_slot [[buffer(0)]],
    const device float* ih_emb [[buffer(1)]],
    const device float* hh [[buffer(2)]],
    const device float* b_ih [[buffer(3)]],
    const device float* b_hh [[buffer(4)]],
    const device float* g_in [[buffer(5)]],
    device float* g_out [[buffer(6)]],
    constant DStreamerGruParams& p [[buffer(7)]],
    uint gid [[thread_position_in_grid]]
) {
    int idx = int(gid);
    int total = p.batch * p.gru_hidden;
    if (idx >= total) return;
    int t = idx / p.gru_hidden;
    int j = idx - t * p.gru_hidden;
    int g3 = 3 * p.gru_hidden;
    const device float* is0 = ih_slot + ulong(t) * ulong(g3);
    const device float* ie0 = ih_emb + ulong(t) * ulong(g3);
    float ir = is0[j] + ie0[j] + (p.has_bih ? b_ih[j] : 0.0f);
    float iz = is0[p.gru_hidden + j] + ie0[p.gru_hidden + j] + (p.has_bih ? b_ih[p.gru_hidden + j] : 0.0f);
    float in_v = is0[2 * p.gru_hidden + j] + ie0[2 * p.gru_hidden + j] + (p.has_bih ? b_ih[2 * p.gru_hidden + j] : 0.0f);
    float hr = p.has_bhh ? b_hh[j] : 0.0f;
    float hz = p.has_bhh ? b_hh[p.gru_hidden + j] : 0.0f;
    float hn = p.has_bhh ? b_hh[2 * p.gru_hidden + j] : 0.0f;
    float gi = 0.0f;
    if (p.has_hh != 0) {
        const device float* hht = hh + ulong(t) * ulong(g3);
        hr += hht[j];
        hz += hht[p.gru_hidden + j];
        hn += hht[2 * p.gru_hidden + j];
        gi = g_in[idx];
    }
    float r = 1.0f / (1.0f + exp(-(ir + hr)));
    float z = 1.0f / (1.0f + exp(-(iz + hz)));
    float n = tanh(in_v + r * hn);
    g_out[idx] = (1.0f - z) * n + z * gi;
}

kernel void mtl_dstreamer_shortlist_extract(
    const device float* logits [[buffer(0)]],
    device int* out_ids [[buffer(1)]],
    constant DStreamerShortlistExtractParams& p [[buffer(2)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint ntg [[threads_per_threadgroup]]
) {
    int row = int(tgid);
    if (row >= p.n_rows) return;
    int nt = int(ntg);
    int lane = int(tid);
    int kpt = (p.n_cand + nt - 1) / nt;
    if (kpt > 8) kpt = 8;
    const device float* lr = logits + ulong(row) * ulong(p.vocab);
    float bv[8] = {-1e30f, -1e30f, -1e30f, -1e30f, -1e30f, -1e30f, -1e30f, -1e30f};
    int bi[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    for (int v = lane; v < p.vocab; v += nt) {
        float x = lr[v];
        if (x > bv[kpt - 1]) {
            int pos = kpt - 1;
            while (pos > 0 && x > bv[pos - 1]) {
                bv[pos] = bv[pos - 1];
                bi[pos] = bi[pos - 1];
                pos -= 1;
            }
            bv[pos] = x;
            bi[pos] = v;
        }
    }
    device int* dst = out_ids + ulong(row) * ulong(p.n_cand);
    int base = lane * kpt;
    for (int k = 0; k < kpt; ++k) {
        if (base + k < p.n_cand) dst[base + k] = bi[k];
    }
}

kernel void mtl_dstreamer_shortlist_lm_head(
    const device uchar* w_q4 [[buffer(0)]],
    const device ushort* w_bf16 [[buffer(1)]],
    const device float* x_f32 [[buffer(2)]],
    const device q8_1_blk* x_q8 [[buffer(3)]],
    const device int* cand_ids [[buffer(4)]],
    device int* out_top_ids [[buffer(5)]],
    device float* out_top_vals [[buffer(6)]],
    constant DStreamerShortlistLmHeadParams& p [[buffer(7)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    int b = int(tgid);
    if (b >= p.batch) return;
    int wid = int(tid >> 5u);
    int lane = int(tid & 31u);
    int nblk = p.k_dim >> 5;
    ulong rbytes = q4_soa_row_bytes(nblk);
    const device int* cids = cand_ids + ulong(b) * ulong(p.n_cand);
    const device float* xb_f32 = x_f32 + ulong(b) * ulong(p.k_dim);
    const device q8_1_blk* xb_q8 = x_q8 + ulong(b) * ulong(nblk);

    float bv0 = -1e30f;
    float bv1 = -1e30f;
    int bi0 = 0;
    int bi1 = 0;

    for (int c = wid; c < p.n_cand; c += 8) {
        int vid = cids[c];
        float acc = 0.0f;
        if (p.is_q4 == 2) {
            int n_tile = vid >> 5;
            int r_in = vid & 31;
            int cy = r_in & 7;
            int q_sub = r_in >> 3;
            ulong t_off = ulong(n_tile) * ulong(nblk) * 576ul;
            for (int bi = lane; bi < nblk; bi += 32) {
                const device uchar* bp = w_q4 + t_off + ulong(bi) * 576ul;
                float dw = float(reinterpret_cast<const device half*>(bp + 512ul)[cy * 4 + q_sub]);
                const device float4* xf = reinterpret_cast<const device float4*>(xb_f32 + ulong(bi) * 32ul);
                float bsum = 0.0f;
                for (int cx = 0; cx < 4; ++cx) {
                    int t_lane = (cx & 1) | ((cy & 3) << 1) | ((cx & 2) << 2) | ((cy & 4) << 2);
                    uint wq = reinterpret_cast<const device uint*>(bp)[t_lane * 4 + q_sub];
                    uchar4 qv = as_type<uchar4>(wq);
                    float4 lo = float4(int4(qv & uchar4(0x0Fu)) - 8);
                    float4 hi = float4(int4(qv >> 4u) - 8);
                    bsum += dot(lo, xf[cx]) + dot(hi, xf[cx + 4]);
                }
                acc = fma(dw, bsum, acc);
            }
        } else if (p.is_q4 != 0) {
            const device uchar* wrow = w_q4 + ulong(vid) * rbytes;
            const device half* wd = reinterpret_cast<const device half*>(wrow + ulong(nblk) * 16ul);
            for (int bi = lane; bi < nblk; bi += 32) {
                const device uchar4* qp = reinterpret_cast<const device uchar4*>(wrow + ulong(bi) * 16ul);
                const device float4* xf = reinterpret_cast<const device float4*>(xb_f32 + ulong(bi) * 32ul);
                float bsum = 0.0f;
                for (int j = 0; j < 4; ++j) {
                    uchar4 qv = qp[j];
                    float4 lo = float4(int4(qv & uchar4(0x0Fu)) - 8);
                    float4 hi = float4(int4(qv >> 4u) - 8);
                    bsum += dot(lo, xf[j]) + dot(hi, xf[j + 4]);
                }
                acc = fma(float(wd[bi]), bsum, acc);
            }
        } else {
            const device ushort* wrow = w_bf16 + ulong(vid) * ulong(p.k_dim);
            for (int d = lane; d < p.k_dim; d += 32) {
                acc = fma(bf16_to_f32(wrow[d]), xb_f32[d], acc);
            }
        }
        float val = simd_sum(acc);
        if (p.softcap > 0.0f) {
            val = p.softcap * tanh(val / p.softcap);
        }
        if (lane == 0) {
            if (val > bv0) {
                if (vid != bi0) {
                    bv1 = bv0;
                    bi1 = bi0;
                }
                bv0 = val;
                bi0 = vid;
            } else if (val > bv1 && vid != bi0) {
                bv1 = val;
                bi1 = vid;
            }
        }
    }

    threadgroup float sm_v0[8];
    threadgroup float sm_v1[8];
    threadgroup int sm_i0[8];
    threadgroup int sm_i1[8];
    if (lane == 0) {
        sm_v0[wid] = bv0;
        sm_v1[wid] = bv1;
        sm_i0[wid] = bi0;
        sm_i1[wid] = bi1;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid == 0u) {
        float g0 = -1e30f;
        float g1 = -1e30f;
        int gi0 = 0;
        int gi1 = 0;
        for (int w = 0; w < 8; ++w) {
            float cand_v[2] = {sm_v0[w], sm_v1[w]};
            int cand_i[2] = {sm_i0[w], sm_i1[w]};
            for (int k = 0; k < 2; ++k) {
                float cv = cand_v[k];
                int ci = cand_i[k];
                if (cv > g0) {
                    if (ci != gi0) {
                        g1 = g0;
                        gi1 = gi0;
                    }
                    g0 = cv;
                    gi0 = ci;
                } else if (cv > g1 && ci != gi0) {
                    g1 = cv;
                    gi1 = ci;
                }
            }
        }
        out_top_ids[b * 2 + 0] = gi0;
        out_top_ids[b * 2 + 1] = gi1;
        out_top_vals[b * 2 + 0] = g0;
        out_top_vals[b * 2 + 1] = g1;
    }
}

kernel void mtl_dstreamer_top2_logits(
    const device float* logits [[buffer(0)]],
    device int* out_top_ids [[buffer(1)]],
    device float* out_top_vals [[buffer(2)]],
    constant DStreamerShortlistLmHeadParams& p [[buffer(3)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    int b = int(tgid);
    if (b >= p.batch) return;
    int vocab = p.k_dim;
    const device float* lr = logits + ulong(b) * ulong(vocab);
    float bv0 = -1e30f;
    float bv1 = -1e30f;
    int bi0 = 0;
    int bi1 = 0;
    for (int v = int(tid); v < vocab; v += 256) {
        float val = lr[v];
        if (val > bv0) {
            bv1 = bv0;
            bi1 = bi0;
            bv0 = val;
            bi0 = v;
        } else if (val > bv1) {
            bv1 = val;
            bi1 = v;
        }
    }
    threadgroup float sm_v0[256];
    threadgroup float sm_v1[256];
    threadgroup int sm_i0[256];
    threadgroup int sm_i1[256];
    sm_v0[tid] = bv0;
    sm_v1[tid] = bv1;
    sm_i0[tid] = bi0;
    sm_i1[tid] = bi1;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint stride = 128u; stride > 0u; stride >>= 1u) {
        if (tid < stride) {
            float a0 = sm_v0[tid], a1 = sm_v1[tid];
            int ai0 = sm_i0[tid], ai1 = sm_i1[tid];
            float c0 = sm_v0[tid + stride], c1 = sm_v1[tid + stride];
            int ci0 = sm_i0[tid + stride], ci1 = sm_i1[tid + stride];
            if (c0 > a0) {
                if (ci0 != ai0) { a1 = a0; ai1 = ai0; }
                a0 = c0; ai0 = ci0;
            } else if (c0 > a1 && ci0 != ai0) {
                a1 = c0; ai1 = ci0;
            }
            if (c1 > a0) {
                if (ci1 != ai0) { a1 = a0; ai1 = ai0; }
                a0 = c1; ai0 = ci1;
            } else if (c1 > a1 && ci1 != ai0) {
                a1 = c1; ai1 = ci1;
            }
            sm_v0[tid] = a0; sm_v1[tid] = a1;
            sm_i0[tid] = ai0; sm_i1[tid] = ai1;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (tid == 0u) {
        out_top_ids[b * 2 + 0] = sm_i0[0];
        out_top_ids[b * 2 + 1] = sm_i1[0];
        out_top_vals[b * 2 + 0] = sm_v0[0];
        out_top_vals[b * 2 + 1] = sm_v1[0];
    }
}

kernel void mtl_dstreamer_shortlist_lm_head_part(
    const device uchar* w_q4 [[buffer(0)]],
    const device ushort* w_bf16 [[buffer(1)]],
    const device float* x_f32 [[buffer(2)]],
    const device int* cand_ids [[buffer(3)]],
    device int* part_ids [[buffer(4)]],
    device float* part_vals [[buffer(5)]],
    constant DStreamerShortlistLmHeadParams& p [[buffer(6)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    int part = int(tgid.x);
    int b = int(tgid.y);
    if (b >= p.batch) return;
    int n_parts = 32;
    int wid = int(tid >> 5u);
    int lane = int(tid & 31u);
    int nblk = p.k_dim >> 5;
    ulong rbytes = q4_soa_row_bytes(nblk);
    const device int* cids = cand_ids + ulong(b) * ulong(p.n_cand);
    const device float* xb_f32 = x_f32 + ulong(b) * ulong(p.k_dim);
    int stride = n_parts * 8;
    float bv0 = -1e30f;
    float bv1 = -1e30f;
    int bi0 = 0;
    int bi1 = 0;
    for (int c = part * 8 + wid; c < p.n_cand; c += stride) {
        int vid = cids[c];
        float acc = 0.0f;
        if (p.is_q4 == 2) {
            int n_tile = vid >> 5;
            int r_in = vid & 31;
            int cy = r_in & 7;
            int q_sub = r_in >> 3;
            ulong t_off = ulong(n_tile) * ulong(nblk) * 576ul;
            for (int bi = lane; bi < nblk; bi += 32) {
                const device uchar* bp = w_q4 + t_off + ulong(bi) * 576ul;
                float dw = float(reinterpret_cast<const device half*>(bp + 512ul)[cy * 4 + q_sub]);
                const device float4* xf = reinterpret_cast<const device float4*>(xb_f32 + ulong(bi) * 32ul);
                float bsum = 0.0f;
                for (int cx = 0; cx < 4; ++cx) {
                    int t_lane = (cx & 1) | ((cy & 3) << 1) | ((cx & 2) << 2) | ((cy & 4) << 2);
                    uint wq = reinterpret_cast<const device uint*>(bp)[t_lane * 4 + q_sub];
                    uchar4 qv = as_type<uchar4>(wq);
                    float4 lo = float4(int4(qv & uchar4(0x0Fu)) - 8);
                    float4 hi = float4(int4(qv >> 4u) - 8);
                    bsum += dot(lo, xf[cx]) + dot(hi, xf[cx + 4]);
                }
                acc = fma(dw, bsum, acc);
            }
        } else if (p.is_q4 != 0) {
            const device uchar* wrow = w_q4 + ulong(vid) * rbytes;
            const device half* wd = reinterpret_cast<const device half*>(wrow + ulong(nblk) * 16ul);
            for (int bi = lane; bi < nblk; bi += 32) {
                const device uchar4* qp = reinterpret_cast<const device uchar4*>(wrow + ulong(bi) * 16ul);
                const device float4* xf = reinterpret_cast<const device float4*>(xb_f32 + ulong(bi) * 32ul);
                float bsum = 0.0f;
                for (int j = 0; j < 4; ++j) {
                    uchar4 qv = qp[j];
                    float4 lo = float4(int4(qv & uchar4(0x0Fu)) - 8);
                    float4 hi = float4(int4(qv >> 4u) - 8);
                    bsum += dot(lo, xf[j]) + dot(hi, xf[j + 4]);
                }
                acc = fma(float(wd[bi]), bsum, acc);
            }
        } else {
            const device ushort* wrow = w_bf16 + ulong(vid) * ulong(p.k_dim);
            for (int d = lane; d < p.k_dim; d += 32) {
                acc = fma(bf16_to_f32(wrow[d]), xb_f32[d], acc);
            }
        }
        float val = simd_sum(acc);
        if (p.softcap > 0.0f) {
            val = p.softcap * tanh(val / p.softcap);
        }
        if (lane == 0) {
            if (val > bv0) {
                if (vid != bi0) { bv1 = bv0; bi1 = bi0; }
                bv0 = val; bi0 = vid;
            } else if (val > bv1 && vid != bi0) {
                bv1 = val; bi1 = vid;
            }
        }
    }
    threadgroup float sm_v0[8];
    threadgroup float sm_v1[8];
    threadgroup int sm_i0[8];
    threadgroup int sm_i1[8];
    if (lane == 0) {
        sm_v0[wid] = bv0; sm_v1[wid] = bv1;
        sm_i0[wid] = bi0; sm_i1[wid] = bi1;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
        float g0 = -1e30f, g1 = -1e30f;
        int gi0 = 0, gi1 = 0;
        for (int w = 0; w < 8; ++w) {
            float cv[2] = {sm_v0[w], sm_v1[w]};
            int ci[2] = {sm_i0[w], sm_i1[w]};
            for (int k = 0; k < 2; ++k) {
                if (cv[k] > g0) {
                    if (ci[k] != gi0) { g1 = g0; gi1 = gi0; }
                    g0 = cv[k]; gi0 = ci[k];
                } else if (cv[k] > g1 && ci[k] != gi0) {
                    g1 = cv[k]; gi1 = ci[k];
                }
            }
        }
        int o = (b * n_parts + part) * 2;
        part_ids[o + 0] = gi0;
        part_ids[o + 1] = gi1;
        part_vals[o + 0] = g0;
        part_vals[o + 1] = g1;
    }
}

kernel void mtl_dstreamer_shortlist_lm_head_reduce(
    const device int* part_ids [[buffer(0)]],
    const device float* part_vals [[buffer(1)]],
    device int* out_top_ids [[buffer(2)]],
    device float* out_top_vals [[buffer(3)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    int b = int(tgid);
    if (tid == 0u) {
        int base = b * 64;
        float g0 = -1e30f, g1 = -1e30f;
        int gi0 = 0, gi1 = 0;
        for (int i = 0; i < 64; ++i) {
            float v = part_vals[base + i];
            int idx = part_ids[base + i];
            if (v > g0) {
                if (idx != gi0) { g1 = g0; gi1 = gi0; }
                g0 = v; gi0 = idx;
            } else if (v > g1 && idx != gi0) {
                g1 = v; gi1 = idx;
            }
        }
        out_top_ids[b * 2 + 0] = gi0;
        out_top_ids[b * 2 + 1] = gi1;
        out_top_vals[b * 2 + 0] = g0;
        out_top_vals[b * 2 + 1] = g1;
    }
}
