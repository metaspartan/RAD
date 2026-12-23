struct GatherFeatsParams { int start_tok; int max_batch; int n_embd; int n_tok; };

kernel void mtl_gather_dspark_feats_batch(
    const device float* bsc_feats [[buffer(0)]],
    device float* dst [[buffer(1)]],
    constant GatherFeatsParams& p [[buffer(2)]],
    uint2 gid [[thread_position_in_grid]]
) {
    int j = int(gid.x);
    int t = int(gid.y);
    if (j >= p.n_embd || t >= p.n_tok) return;
    int tok_idx = p.start_tok + t;
    for (int f = 0; f < 4; ++f) {
        dst[(ulong(t) * 4ul + ulong(f)) * ulong(p.n_embd) + ulong(j)] =
            bsc_feats[(ulong(f) * ulong(p.max_batch) + ulong(tok_idx)) * ulong(p.n_embd) + ulong(j)];
    }
}

kernel void mtl_gather_dspark_feats_tree(
    const device float* bsc_feats [[buffer(0)]],
    device float* dst [[buffer(1)]],
    const device int* d_path [[buffer(2)]],
    constant GatherFeatsParams& p [[buffer(3)]],
    uint2 gid [[thread_position_in_grid]]
) {
    int j = int(gid.x);
    int t = int(gid.y);
    if (j >= p.n_embd || t >= p.n_tok) return;
    int tok_idx = d_path[t];
    for (int f = 0; f < 4; ++f) {
        dst[(ulong(t) * 4ul + ulong(f)) * ulong(p.n_embd) + ulong(j)] =
            bsc_feats[(ulong(f) * ulong(p.max_batch) + ulong(tok_idx)) * ulong(p.n_embd) + ulong(j)];
    }
}

struct DsparkFuseParams { int n_embd; int use_softmax; };

kernel void mtl_dspark_fuse(
    const device float* feats [[buffer(0)]],
    const device float* fuse_w [[buffer(1)]],
    device float* out [[buffer(2)]],
    constant DsparkFuseParams& p [[buffer(3)]],
    uint2 gid [[thread_position_in_grid]]
) {
    int j = int(gid.x);
    int row = int(gid.y);
    if (j >= p.n_embd) return;
    const device float* fw = fuse_w + ulong(row) * 4ul;
    float w0 = fw[0], w1 = fw[1], w2 = fw[2], w3 = fw[3];
    if (p.use_softmax) {
        float mx = fmax(fmax(w0, w1), fmax(w2, w3));
        float e0 = exp(w0 - mx), e1 = exp(w1 - mx), e2 = exp(w2 - mx), e3 = exp(w3 - mx);
        float inv = 1.0f / (e0 + e1 + e2 + e3);
        w0 = e0 * inv; w1 = e1 * inv; w2 = e2 * inv; w3 = e3 * inv;
    }
    out[ulong(row) * ulong(p.n_embd) + ulong(j)] =
        w0 * feats[j] + w1 * feats[p.n_embd + j] + w2 * feats[2 * p.n_embd + j] + w3 * feats[3 * p.n_embd + j];
}

struct Df2RopeCtxParams {
    int pos0;
    int use_dpos;
    int max_ctx;
    int n_head_kv;
    int dh;
    float freq_base;
    int is_swa;
    int n_tok;
};

kernel void mtl_dflash2_rope_norm_ctx(
    const device float* K_in [[buffer(0)]],
    const device float* V_in [[buffer(1)]],
    const device float* k_norm_w [[buffer(2)]],
    device half* kc [[buffer(3)]],
    device half* vc [[buffer(4)]],
    const device int* d_pos0 [[buffer(5)]],
    constant Df2RopeCtxParams& p [[buffer(6)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_threadgroup]]
) {
    int h = int(tgid.x);
    int t = int(tgid.y);
    if (h >= p.n_head_kv || t >= p.n_tok) return;
    int pos = (p.use_dpos ? d_pos0[0] : p.pos0) + t;
    int slot = p.is_swa ? (pos % p.max_ctx) : pos;
    int kv_dim = p.n_head_kv * p.dh;
    const device float* kh = K_in + ulong(t) * ulong(kv_dim) + ulong(h) * ulong(p.dh);
    const device float* vh = V_in + ulong(t) * ulong(kv_dim) + ulong(h) * ulong(p.dh);
    device half* kd = kc + (ulong(h) * ulong(p.max_ctx) + ulong(slot)) * ulong(p.dh);
    device half* vd = vc + (ulong(h) * ulong(p.max_ctx) + ulong(slot)) * ulong(p.dh);
    float kv[4];
    float ss = 0.0f;
    for (int q = 0; q < 4; ++q) {
        int d = int(lane) + q * 32;
        kv[q] = kh[d];
        ss = fma(kv[q], kv[q], ss);
        vd[d] = half(vh[d]);
    }
    float inv = rsqrt(simd_sum(ss) / float(p.dh) + 1e-6f);
    for (int q = 0; q < 4; ++q) {
        int d = int(lane) + q * 32;
        kv[q] = kv[q] * inv * k_norm_w[d];
    }
    int half_dh = p.dh >> 1;
    for (int q = 0; q < 2; ++q) {
        int d = int(lane) + q * 32;
        float theta = float(pos) * pow(p.freq_base, -2.0f * float(d) / float(p.dh));
        float ca = cos(theta);
        float sa = sin(theta);
        float x0 = kv[q], x1 = kv[q + 2];
        kd[d] = half(x0 * ca - x1 * sa);
        kd[d + half_dh] = half(x0 * sa + x1 * ca);
    }
}

kernel void mtl_dflash2_rope_norm_ctx_multi(
    const device float* K_in [[buffer(0)]],
    const device float* V_in [[buffer(1)]],
    const device float* k_norm_w [[buffer(2)]],
    device half* kc_pool [[buffer(3)]],
    device half* vc_pool [[buffer(4)]],
    const device int* d_seq [[buffer(5)]],
    const device int* d_pos [[buffer(6)]],
    constant Df2RopeCtxParams& p [[buffer(7)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_threadgroup]]
) {
    int h = int(tgid.x);
    int t = int(tgid.y);
    if (h >= p.n_head_kv || t >= p.n_tok) return;
    int seq = d_seq[t];
    int pos = d_pos[t];
    int slot = p.is_swa ? (pos % p.max_ctx) : pos;
    int kv_dim = p.n_head_kv * p.dh;
    const device float* kh = K_in + ulong(t) * ulong(kv_dim) + ulong(h) * ulong(p.dh);
    const device float* vh = V_in + ulong(t) * ulong(kv_dim) + ulong(h) * ulong(p.dh);
    ulong seq_off = ulong(seq) * ulong(p.n_head_kv) * ulong(p.max_ctx);
    device half* kd = kc_pool + (seq_off + ulong(h) * ulong(p.max_ctx) + ulong(slot)) * ulong(p.dh);
    device half* vd = vc_pool + (seq_off + ulong(h) * ulong(p.max_ctx) + ulong(slot)) * ulong(p.dh);
    float kv[4];
    float ss = 0.0f;
    for (int q = 0; q < 4; ++q) {
        int d = int(lane) + q * 32;
        kv[q] = kh[d];
        ss = fma(kv[q], kv[q], ss);
        vd[d] = half(vh[d]);
    }
    float inv = rsqrt(simd_sum(ss) / float(p.dh) + 1e-6f);
    for (int q = 0; q < 4; ++q) {
        int d = int(lane) + q * 32;
        kv[q] = kv[q] * inv * k_norm_w[d];
    }
    int half_dh = p.dh >> 1;
    for (int q = 0; q < 2; ++q) {
        int d = int(lane) + q * 32;
        float theta = float(pos) * pow(p.freq_base, -2.0f * float(d) / float(p.dh));
        float ca = cos(theta);
        float sa = sin(theta);
        float x0 = kv[q], x1 = kv[q + 2];
        kd[d] = half(x0 * ca - x1 * sa);
        kd[d + half_dh] = half(x0 * sa + x1 * ca);
    }
}

struct Df2RopeQkParams {
    int n_users;
    int K_len;
    int n_head;
    int n_head_kv;
    int dh;
    float freq_base;
    int is_multi;
};

kernel void mtl_dspark_rope_norm_qk(
    device float* Q [[buffer(0)]],
    device float* K [[buffer(1)]],
    const device float* q_norm_w [[buffer(2)]],
    const device float* k_norm_w [[buffer(3)]],
    const device int* d_pos0 [[buffer(4)]],
    constant Df2RopeQkParams& p [[buffer(5)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_threadgroup]]
) {
    int h = int(tgid.x);
    int bt = int(tgid.y);
    int u = p.is_multi ? (bt / p.K_len) : 0;
    int k_slot = p.is_multi ? (bt % p.K_len) : bt;
    int pos = d_pos0[u] + k_slot;
    int half_dh = p.dh >> 1;
    bool is_q = (h < p.n_head);
    int hh = is_q ? h : (h - p.n_head);
    device float* ptr = is_q
        ? (Q + (ulong(bt) * ulong(p.n_head) + ulong(hh)) * ulong(p.dh))
        : (K + (ulong(bt) * ulong(p.n_head_kv) + ulong(hh)) * ulong(p.dh));
    const device float* nw = is_q ? q_norm_w : k_norm_w;
    float vv[4];
    float ss = 0.0f;
    for (int q = 0; q < 4; ++q) {
        int d = int(lane) + q * 32;
        vv[q] = ptr[d];
        ss = fma(vv[q], vv[q], ss);
    }
    float inv = rsqrt(simd_sum(ss) / float(p.dh) + 1e-6f);
    for (int q = 0; q < 4; ++q) {
        int d = int(lane) + q * 32;
        vv[q] = vv[q] * inv * nw[d];
    }
    for (int q = 0; q < 2; ++q) {
        int d = int(lane) + q * 32;
        float theta = float(pos) * pow(p.freq_base, -2.0f * float(d) / float(p.dh));
        float ca = cos(theta);
        float sa = sin(theta);
        float x0 = vv[q], x1 = vv[q + 2];
        ptr[d] = x0 * ca - x1 * sa;
        ptr[d + half_dh] = x0 * sa + x1 * ca;
    }
}

struct DsparkAttnParams {
    int n_users;
    int K_len;
    int n_head;
    int n_head_kv;
    int dh;
    int swa_window;
    int is_swa;
    int max_ctx;
    int out_q8;
    int is_multi;
};

kernel void mtl_dspark_attn(
    const device float* Q [[buffer(0)]],
    const device float* K_blk [[buffer(1)]],
    const device float* V_blk [[buffer(2)]],
    const device half* kc_pool [[buffer(3)]],
    const device half* vc_pool [[buffer(4)]],
    const device int* d_seq_ids [[buffer(5)]],
    const device int* d_ctx_lens [[buffer(6)]],
    device uchar* out_buf [[buffer(7)]],
    constant DsparkAttnParams& p [[buffer(8)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint2 tg_sz_v [[threads_per_threadgroup]]
) {
    uint tg_sz = tg_sz_v.x;
    int h = int(tgid.x);
    int bt = int(tgid.y);
    int u = p.is_multi ? (bt / p.K_len) : 0;
    int seq = p.is_multi ? d_seq_ids[u] : 0;
    int ctx_len = d_ctx_lens[u];
    int kv_h = h / (p.n_head / p.n_head_kv);
    uint wid = tid >> 5;
    uint lane = tid & 31u;
    uint nw = tg_sz >> 5;

    threadgroup float qs[128];
    float q_scale = rsqrt(float(p.dh)) * 1.44269504f;
    for (int d = int(tid); d < p.dh; d += int(tg_sz)) {
        qs[d] = Q[(ulong(bt) * ulong(p.n_head) + ulong(h)) * ulong(p.dh) + ulong(d)] * q_scale;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    int t_start = p.is_swa ? max(0, ctx_len - p.swa_window) : 0;
    int ctx_n = ctx_len - t_start;
    int total_kv = ctx_n + p.K_len;
    const device half* kc_h = kc_pool + (ulong(seq) * ulong(p.n_head_kv) + ulong(kv_h)) * ulong(p.max_ctx) * ulong(p.dh);
    const device half* vc_h = vc_pool + (ulong(seq) * ulong(p.n_head_kv) + ulong(kv_h)) * ulong(p.max_ctx) * ulong(p.dh);

    int d0 = int(lane), d1 = int(lane) + 32, d2 = int(lane) + 64, d3 = int(lane) + 96;
    float q0 = qs[d0], q1 = qs[d1], q2 = qs[d2], q3 = qs[d3];
    float m = -1e30f;
    float l = 0.0f;
    float o0 = 0.0f, o1 = 0.0f, o2 = 0.0f, o3 = 0.0f;

    for (int idx = int(wid); idx < total_kv; idx += int(nw)) {
        float dot, v0, v1, v2, v3;
        if (idx < ctx_n) {
            int t = t_start + idx;
            int slot = p.is_swa ? (t % p.max_ctx) : t;
            const device half* kt = kc_h + ulong(slot) * ulong(p.dh);
            const device half* vt = vc_h + ulong(slot) * ulong(p.dh);
            dot = q0 * float(kt[d0]) + q1 * float(kt[d1]) + q2 * float(kt[d2]) + q3 * float(kt[d3]);
            v0 = float(vt[d0]); v1 = float(vt[d1]); v2 = float(vt[d2]); v3 = float(vt[d3]);
        } else {
            int bi = u * p.K_len + (idx - ctx_n);
            const device float* kt = K_blk + (ulong(bi) * ulong(p.n_head_kv) + ulong(kv_h)) * ulong(p.dh);
            const device float* vt = V_blk + (ulong(bi) * ulong(p.n_head_kv) + ulong(kv_h)) * ulong(p.dh);
            dot = q0 * kt[d0] + q1 * kt[d1] + q2 * kt[d2] + q3 * kt[d3];
            v0 = vt[d0]; v1 = vt[d1]; v2 = vt[d2]; v3 = vt[d3];
        }
        float score = simd_sum(dot);
        float m_new = fmax(m, score);
        float alpha = exp2(m - m_new);
        float prob = exp2(score - m_new);
        l = l * alpha + prob;
        m = m_new;
        o0 = fma(prob, v0, o0 * alpha);
        o1 = fma(prob, v1, o1 * alpha);
        o2 = fma(prob, v2, o2 * alpha);
        o3 = fma(prob, v3, o3 * alpha);
    }

    threadgroup float sm_m[8];
    threadgroup float sm_l[8];
    threadgroup float sm_o[8][128];
    if (lane == 0) { sm_m[wid] = m; sm_l[wid] = l; }
    sm_o[wid][d0] = o0; sm_o[wid][d1] = o1; sm_o[wid][d2] = o2; sm_o[wid][d3] = o3;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (wid == 0) {
        float gm = sm_m[0];
        for (uint w = 1; w < nw; ++w) gm = fmax(gm, sm_m[w]);
        float gl = 0.0f, go0 = 0.0f, go1 = 0.0f, go2 = 0.0f, go3 = 0.0f;
        for (uint w = 0; w < nw; ++w) {
            float sc = exp2(sm_m[w] - gm);
            gl += sm_l[w] * sc;
            go0 = fma(sm_o[w][d0], sc, go0);
            go1 = fma(sm_o[w][d1], sc, go1);
            go2 = fma(sm_o[w][d2], sc, go2);
            go3 = fma(sm_o[w][d3], sc, go3);
        }
        float inv_l = (gl > 0.0f) ? (1.0f / gl) : 0.0f;
        float r0 = go0 * inv_l, r1 = go1 * inv_l, r2 = go2 * inv_l, r3 = go3 * inv_l;
        if (p.out_q8) {
            int q_dim = p.n_head * p.dh;
            int nblk = q_dim >> 5;
            device q8_1_blk* dst = reinterpret_cast<device q8_1_blk*>(out_buf) + ulong(bt) * ulong(nblk) + ulong(h) * 4ul;
            store_q8_1_from_simd(r0, lane, dst + 0);
            store_q8_1_from_simd(r1, lane, dst + 1);
            store_q8_1_from_simd(r2, lane, dst + 2);
            store_q8_1_from_simd(r3, lane, dst + 3);
        } else {
            device float* oh = reinterpret_cast<device float*>(out_buf) + (ulong(bt) * ulong(p.n_head) + ulong(h)) * ulong(p.dh);
            oh[d0] = r0; oh[d1] = r1; oh[d2] = r2; oh[d3] = r3;
        }
    }
}

kernel void mtl_dspark_swiglu(
    const device float* gate [[buffer(0)]],
    const device float* up [[buffer(1)]],
    device float* out [[buffer(2)]],
    constant VecNParams& p [[buffer(3)]],
    uint gid [[thread_position_in_grid]]
) {
    if (int(gid) < p.n) {
        float g = gate[gid];
        out[gid] = (g / (1.0f + exp(-g))) * up[gid];
    }
}

kernel void mtl_dspark_swiglu_q8(
    const device float* gate [[buffer(0)]],
    const device float* up [[buffer(1)]],
    device q8_1_blk* out_q8 [[buffer(2)]],
    constant QuantQ8Params& p [[buffer(3)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    int nblk = p.k >> 5;
    int wid = int(tid >> 5);
    uint lane = tid & 31u;
    int b = int(tgid.x) * 4 + wid;
    int t = int(tgid.y);
    if (b >= nblk || t >= p.B) return;
    ulong idx = ulong(t) * ulong(p.k) + ulong(b << 5) + ulong(lane);
    float g = gate[idx];
    float v = (g / (1.0f + exp(-g))) * up[idx];
    store_q8_1_from_simd(v, lane, out_q8 + ulong(t) * ulong(nblk) + ulong(b));
}

struct Df2ConvParams {
    int n_embd;
    int block_size;
    int group_size;
    int side;
    int n_tokens;
    int mode;
};

kernel void mtl_dflash2_conv(
    const device float* hidden [[buffer(0)]],
    const device float* dynamic [[buffer(1)]],
    const device float* base_kernel [[buffer(2)]],
    device float* out [[buffer(3)]],
    constant Df2ConvParams& p [[buffer(4)]],
    uint2 gid [[thread_position_in_grid]]
) {
    int c = int(gid.x);
    int bt = int(gid.y);
    if (c >= p.n_embd || bt >= p.n_tokens) return;
    int pos_in_blk = bt % p.block_size;
    int n_groups = p.n_embd / p.group_size;
    int g = c / p.group_size;
    const device float* dyn_t = dynamic + ulong(bt) * ulong(4 * n_groups) + ulong(p.side * 2 * n_groups);
    const device float* base_s = base_kernel + ulong(p.side * 2 * p.n_embd);
    float w0 = base_s[c] + dyn_t[g];
    float w1 = base_s[p.n_embd + c] + dyn_t[n_groups + g];
    float v0 = hidden[ulong(bt) * ulong(p.n_embd) + ulong(c)];
    float v1 = (pos_in_blk > 0) ? hidden[ulong(bt - 1) * ulong(p.n_embd) + ulong(c)] : 0.0f;
    float res = w0 * v0 + w1 * v1;
    if (p.mode == 1) {
        out[ulong(bt) * ulong(p.n_embd) + ulong(c)] += res;
    } else {
        out[ulong(bt) * ulong(p.n_embd) + ulong(c)] = res;
    }
}

kernel void mtl_dflash2_conv_q8(
    const device float* hidden [[buffer(0)]],
    const device float* dynamic [[buffer(1)]],
    const device float* base_kernel [[buffer(2)]],
    device q8_1_blk* out_q8 [[buffer(3)]],
    constant Df2ConvParams& p [[buffer(4)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    int nblk = p.n_embd >> 5;
    int wid = int(tid >> 5);
    uint lane = tid & 31u;
    int b = int(tgid.x) * 4 + wid;
    int bt = int(tgid.y);
    if (b >= nblk || bt >= p.n_tokens) return;
    int c = (b << 5) + int(lane);
    int pos_in_blk = bt % p.block_size;
    int n_groups = p.n_embd / p.group_size;
    int g = c / p.group_size;
    const device float* dyn_t = dynamic + ulong(bt) * ulong(4 * n_groups) + ulong(p.side * 2 * n_groups);
    const device float* base_s = base_kernel + ulong(p.side * 2 * p.n_embd);
    float w0 = base_s[c] + dyn_t[g];
    float w1 = base_s[p.n_embd + c] + dyn_t[n_groups + g];
    float v0 = hidden[ulong(bt) * ulong(p.n_embd) + ulong(c)];
    float v1 = (pos_in_blk > 0) ? hidden[ulong(bt - 1) * ulong(p.n_embd) + ulong(c)] : 0.0f;
    store_q8_1_from_simd(w0 * v0 + w1 * v1, lane, out_q8 + ulong(bt) * ulong(nblk) + ulong(b));
}

kernel void mtl_dflash2_rmsnorm_q8(
    const device float* x [[buffer(0)]],
    const device float* w [[buffer(1)]],
    device float* y_f32 [[buffer(2)]],
    device q8_1_blk* y_q8 [[buffer(3)]],
    constant RmsNormParams& p [[buffer(4)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    int bt = int(tgid);
    if (bt >= p.B) return;
    const device float* xr = x + ulong(bt) * ulong(p.n);
    device float* yf = y_f32 + ulong(bt) * ulong(p.n);
    float ss = 0.0f;
    for (int i = int(tid); i < p.n; i += 256) { float v = xr[i]; ss = fma(v, v, ss); }
    ss = simd_sum(ss);
    threadgroup float red[8];
    uint wid = tid >> 5;
    uint lane = tid & 31u;
    if (lane == 0) red[wid] = ss;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    threadgroup float inv;
    if (tid == 0) {
        float tot = 0.0f;
        for (int i = 0; i < 8; ++i) tot += red[i];
        inv = rsqrt(tot / float(p.n) + p.eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    int nblk = p.n >> 5;
    for (int b = int(wid); b < nblk; b += 8) {
        int i = (b << 5) + int(lane);
        float v = xr[i] * inv * w[i];
        if (p.has_w) yf[i] = v;
        store_q8_1_from_simd(v, lane, y_q8 + ulong(bt) * ulong(nblk) + ulong(b));
    }
}

struct RmsNormPredMultiParams { int n; int n_users; int k_len; int out_mode; float eps; };

kernel void mtl_dflash2_rmsnorm_q8_pred_multi(
    const device float* x [[buffer(0)]],
    const device float* w [[buffer(1)]],
    device float* y_f32 [[buffer(2)]],
    device uchar* y_out [[buffer(3)]],
    constant RmsNormPredMultiParams& p [[buffer(4)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    int pred_per_u = p.k_len - 1;
    int bt = int(tgid);
    int n_pred = p.n_users * pred_per_u;
    if (bt >= n_pred) return;
    int u = bt / pred_per_u;
    int j = bt - u * pred_per_u;
    int src_row = u * p.k_len + 1 + j;
    const device float* xr = x + ulong(src_row) * ulong(p.n);
    device float* yf = y_f32 + ulong(bt) * ulong(p.n);
    float ss = 0.0f;
    for (int i = int(tid); i < p.n; i += 256) { float v = xr[i]; ss = fma(v, v, ss); }
    ss = simd_sum(ss);
    threadgroup float red[8];
    uint wid = tid >> 5;
    uint lane = tid & 31u;
    if (lane == 0) red[wid] = ss;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    threadgroup float inv;
    if (tid == 0) {
        float tot = 0.0f;
        for (int i = 0; i < 8; ++i) tot += red[i];
        inv = rsqrt(tot / float(p.n) + p.eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (p.out_mode == 2) {
        device half* yh = reinterpret_cast<device half*>(y_out) + ulong(bt) * ulong(p.n);
        for (int i = int(tid); i < p.n; i += 256) {
            float v = xr[i] * inv * w[i];
            yf[i] = v;
            yh[i] = half(v);
        }
    } else {
        int nblk = p.n >> 5;
        device q8_1_blk* yq = reinterpret_cast<device q8_1_blk*>(y_out) + ulong(bt) * ulong(nblk);
        for (int b = int(wid); b < nblk; b += 8) {
            int i = (b << 5) + int(lane);
            float v = xr[i] * inv * w[i];
            yf[i] = v;
            store_q8_1_from_simd(v, lane, yq + ulong(b));
        }
    }
}

struct Df2QkvParams { int k_dim; int q_dim; int kv_dim; int B; };

kernel void mtl_dflash2_qkv_q4(
    const device uchar* wq [[buffer(0)]],
    const device uchar* wk [[buffer(1)]],
    const device uchar* wv [[buffer(2)]],
    const device q8_1_blk* xq [[buffer(3)]],
    device float* Q [[buffer(4)]],
    device float* K [[buffer(5)]],
    device float* V [[buffer(6)]],
    constant Df2QkvParams& p [[buffer(7)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    int gid0 = int(tgid.x) * 32;
    int m0 = int(tgid.y) * 8;
    int tot = p.q_dim + 2 * p.kv_dim;
    if (gid0 >= tot || m0 >= p.B) return;
    const device uchar* W;
    device float* Y;
    int n0, n_out;
    if (gid0 < p.q_dim) { W = wq; Y = Q; n0 = gid0; n_out = p.q_dim; }
    else if (gid0 < p.q_dim + p.kv_dim) { W = wk; Y = K; n0 = gid0 - p.q_dim; n_out = p.kv_dim; }
    else { W = wv; Y = V; n0 = gid0 - p.q_dim - p.kv_dim; n_out = p.kv_dim; }

    int nblk = p.k_dim >> 5;
    ulong rbytes = q4_soa_row_bytes(nblk);
    threadgroup half smA[8][72];
    threadgroup half smB[32][72];
    uint sg = tid >> 5;
    uint sg_n = sg * 8;
    simdgroup_float8x8 c0(0.0f);

    for (int b0k = 0; b0k < nblk; b0k += 2) {
        if (tid < 16) {
            int gm = int(tid >> 1);
            int bk = int(tid & 1u);
            int b = b0k + bk;
            threadgroup half4* da = reinterpret_cast<threadgroup half4*>(&smA[gm][bk * 32]);
            if (m0 + gm < p.B && b < nblk) {
                q8_1_blk xb = xq[ulong(m0 + gm) * ulong(nblk) + ulong(b)];
                half hd = half(xb.d);
                for (int j = 0; j < 8; ++j) da[j] = half4(xb.q[j]) * hd;
            } else {
                for (int j = 0; j < 8; ++j) da[j] = half4(0.0h);
            }
        } else if (tid >= 64) {
            int i64 = int(tid - 64);
            int r = i64 >> 1;
            int bk = i64 & 1;
            int b = b0k + bk;
            int gn = n0 + r;
            threadgroup half4* dst = reinterpret_cast<threadgroup half4*>(&smB[r][bk * 32]);
            if (gn < n_out && b < nblk) {
                q4_dequant_to_half4(W + ulong(gn) * rbytes, nblk, b, dst);
            } else {
                for (int j = 0; j < 8; ++j) dst[j] = half4(0.0h);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (int kk = 0; kk < 64; kk += 8) {
            simdgroup_half8x8 a, bm;
            simdgroup_load(a, &smA[0][kk], 72);
            simdgroup_load(bm, &smB[sg_n][kk], 72, ulong2(0), true);
            simdgroup_multiply_accumulate(c0, a, bm, c0);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    threadgroup float smC[8][32];
    simdgroup_store(c0, &smC[0][sg_n], 32);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (int idx = int(tid); idx < 8 * 32; idx += 128) {
        int m = idx >> 5;
        int n = idx & 31;
        if (m0 + m < p.B && n0 + n < n_out) Y[ulong(m0 + m) * ulong(n_out) + ulong(n0 + n)] = smC[m][n];
    }
}

struct Df2GuParams { int n_ff; int k_dim; int B; };

kernel void mtl_dflash2_gu_swiglu_q8(
    const device uchar* wg [[buffer(0)]],
    const device uchar* wu [[buffer(1)]],
    const device q8_1_blk* xq [[buffer(2)]],
    device q8_1_blk* out_q8 [[buffer(3)]],
    constant Df2GuParams& p [[buffer(4)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    int n0 = int(tgid.x) * 32;
    int m0 = int(tgid.y) * 8;
    int nt = min(8, p.B - m0);
    if (nt <= 0) return;

    int nblk = p.k_dim >> 5;
    int nblk_ff = p.n_ff >> 5;
    ulong rbytes = q4_soa_row_bytes(nblk);
    threadgroup half smA[8][72];
    threadgroup half smBg[32][72];
    threadgroup half smBu[32][72];
    uint sg = tid >> 5;
    uint sg_n = sg * 8;
    simdgroup_float8x8 cg(0.0f), cu(0.0f);

    for (int b0k = 0; b0k < nblk; b0k += 2) {
        if (tid < 16) {
            int gm = int(tid >> 1);
            int bk = int(tid & 1u);
            int b = b0k + bk;
            threadgroup half4* da = reinterpret_cast<threadgroup half4*>(&smA[gm][bk * 32]);
            if (gm < nt && b < nblk) {
                q8_1_blk xb = xq[ulong(m0 + gm) * ulong(nblk) + ulong(b)];
                half hd = half(xb.d);
                for (int j = 0; j < 8; ++j) da[j] = half4(xb.q[j]) * hd;
            } else {
                for (int j = 0; j < 8; ++j) da[j] = half4(0.0h);
            }
        }
        if (tid < 64) {
            int r = int(tid >> 1);
            int bk = int(tid & 1u);
            int b = b0k + bk;
            int gn = n0 + r;
            threadgroup half4* dst = reinterpret_cast<threadgroup half4*>(&smBg[r][bk * 32]);
            if (gn < p.n_ff && b < nblk) {
                q4_dequant_to_half4(wg + ulong(gn) * rbytes, nblk, b, dst);
            } else {
                for (int j = 0; j < 8; ++j) dst[j] = half4(0.0h);
            }
        } else {
            int i64 = int(tid - 64);
            int r = i64 >> 1;
            int bk = i64 & 1;
            int b = b0k + bk;
            int gn = n0 + r;
            threadgroup half4* dst = reinterpret_cast<threadgroup half4*>(&smBu[r][bk * 32]);
            if (gn < p.n_ff && b < nblk) {
                q4_dequant_to_half4(wu + ulong(gn) * rbytes, nblk, b, dst);
            } else {
                for (int j = 0; j < 8; ++j) dst[j] = half4(0.0h);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (int kk = 0; kk < 64; kk += 8) {
            simdgroup_half8x8 a, bg, bu;
            simdgroup_load(a, &smA[0][kk], 72);
            simdgroup_load(bg, &smBg[sg_n][kk], 72, ulong2(0), true);
            simdgroup_load(bu, &smBu[sg_n][kk], 72, ulong2(0), true);
            simdgroup_multiply_accumulate(cg, a, bg, cg);
            simdgroup_multiply_accumulate(cu, a, bu, cu);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    threadgroup float* smCg = reinterpret_cast<threadgroup float*>(&smBg[0][0]);
    threadgroup float* smCu = reinterpret_cast<threadgroup float*>(&smBu[0][0]);
    simdgroup_store(cg, smCg + sg_n, 32);
    simdgroup_store(cu, smCu + sg_n, 32);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    int wid = int(tid >> 5);
    uint lane = tid & 31u;
    for (int m = wid; m < nt; m += 4) {
        float g = smCg[m * 32 + int(lane)];
        float v = (g / (1.0f + exp(-g))) * smCu[m * 32 + int(lane)];
        store_q8_1_from_simd(v, lane, out_q8 + ulong(m0 + m) * ulong(nblk_ff) + ulong(tgid.x));
    }
}

struct Df2ProjConvAddParams {
    int n_embd;
    int k_dim;
    int group_size;
    int side;
    int B;
};

kernel void mtl_dflash2_proj_conv_add_q4(
    const device uchar* W [[buffer(0)]],
    const device q8_1_blk* xq [[buffer(1)]],
    const device float* dynamic [[buffer(2)]],
    const device float* base_kernel [[buffer(3)]],
    device float* x_inout [[buffer(4)]],
    constant Df2ProjConvAddParams& p [[buffer(5)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    int n0 = int(tgid.x) * 32;
    int m0 = int(tgid.y) * 8;
    int nt = min(8, p.B - m0);
    if (nt <= 0) return;
    int nblk = p.k_dim >> 5;
    ulong rbytes = q4_soa_row_bytes(nblk);
    threadgroup half smA[8][72];
    threadgroup half smB[32][72];
    uint sg = tid >> 5;
    uint sg_n = sg * 8;
    simdgroup_float8x8 c0(0.0f);

    for (int b0k = 0; b0k < nblk; b0k += 2) {
        if (tid < 16) {
            int gm = int(tid >> 1);
            int bk = int(tid & 1u);
            int b = b0k + bk;
            threadgroup half4* da = reinterpret_cast<threadgroup half4*>(&smA[gm][bk * 32]);
            if (gm < nt && b < nblk) {
                q8_1_blk xb = xq[ulong(m0 + gm) * ulong(nblk) + ulong(b)];
                half hd = half(xb.d);
                for (int j = 0; j < 8; ++j) da[j] = half4(xb.q[j]) * hd;
            } else {
                for (int j = 0; j < 8; ++j) da[j] = half4(0.0h);
            }
        } else if (tid >= 64) {
            int i64 = int(tid - 64);
            int r = i64 >> 1;
            int bk = i64 & 1;
            int b = b0k + bk;
            int gn = n0 + r;
            threadgroup half4* dst = reinterpret_cast<threadgroup half4*>(&smB[r][bk * 32]);
            if (gn < p.n_embd && b < nblk) {
                q4_dequant_to_half4(W + ulong(gn) * rbytes, nblk, b, dst);
            } else {
                for (int j = 0; j < 8; ++j) dst[j] = half4(0.0h);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (int kk = 0; kk < 64; kk += 8) {
            simdgroup_half8x8 a, bm;
            simdgroup_load(a, &smA[0][kk], 72);
            simdgroup_load(bm, &smB[sg_n][kk], 72, ulong2(0), true);
            simdgroup_multiply_accumulate(c0, a, bm, c0);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    threadgroup float smC[8][32];
    simdgroup_store(c0, &smC[0][sg_n], 32);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid < 32) {
        int row = n0 + int(tid);
        if (row < p.n_embd) {
            int n_groups = p.n_embd / p.group_size;
            int g = row / p.group_size;
            const device float* base_s = base_kernel + ulong(p.side * 2 * p.n_embd);
            float b0 = base_s[row];
            float b1 = base_s[p.n_embd + row];
            for (int m = 0; m < nt; ++m) {
                int gm = m0 + m;
                const device float* dyn_t = dynamic + ulong(gm) * ulong(4 * n_groups) + ulong(p.side * 2 * n_groups);
                float w0 = b0 + dyn_t[g];
                float w1 = b1 + dyn_t[n_groups + g];
                float v0 = smC[m][tid];
                float v1 = (m > 0) ? smC[m - 1][tid] : 0.0f;
                x_inout[ulong(gm) * ulong(p.n_embd) + ulong(row)] += w0 * v0 + w1 * v1;
            }
        }
    }
}

struct Df2TopkParams { int vocab_padded; int vocab_unpadded; int n_rows; };
struct Df2TopkShardParams { int vocab_padded; int vocab_unpadded; int n_rows; int n_shards; };

kernel void mtl_dflash2_topk16_s1(
    const device float* logits [[buffer(0)]],
    device int* shard_ids [[buffer(1)]],
    device float* shard_vals [[buffer(2)]],
    constant Df2TopkShardParams& p [[buffer(3)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    int sh = int(tgid.x);
    int row = int(tgid.y);
    if (sh >= p.n_shards || row >= p.n_rows) return;
    int chunk = (p.vocab_unpadded + p.n_shards - 1) / p.n_shards;
    int s0 = sh * chunk;
    int s1 = min(s0 + chunk, p.vocab_unpadded);
    const device float* rp = logits + ulong(row) * ulong(p.vocab_padded);
    float bv[8];
    int bi[8];
    for (int k = 0; k < 8; ++k) { bv[k] = -1e30f; bi[k] = 0; }
    int a0 = (s0 + 3) & ~3;
    int a1 = s1 & ~3;
    for (int i = s0 + int(tid); i < min(a0, s1); i += 128) {
        float v = rp[i];
        if (v > bv[7]) {
            int pos = 7;
            while (pos > 0 && v > bv[pos - 1]) { bv[pos] = bv[pos - 1]; bi[pos] = bi[pos - 1]; --pos; }
            bv[pos] = v; bi[pos] = i;
        }
    }
    const device float4* rp4 = reinterpret_cast<const device float4*>(rp);
    for (int j = (a0 >> 2) + int(tid); j < (a1 >> 2); j += 128) {
        float4 vf = rp4[j];
        int base = j << 2;
        float vals[4] = {vf.x, vf.y, vf.z, vf.w};
        for (int q = 0; q < 4; ++q) {
            float v = vals[q];
            if (v > bv[7]) {
                int pos = 7;
                while (pos > 0 && v > bv[pos - 1]) { bv[pos] = bv[pos - 1]; bi[pos] = bi[pos - 1]; --pos; }
                bv[pos] = v; bi[pos] = base + q;
            }
        }
    }
    for (int i = max(a1, s0) + int(tid); i < s1; i += 128) {
        float v = rp[i];
        if (v > bv[7]) {
            int pos = 7;
            while (pos > 0 && v > bv[pos - 1]) { bv[pos] = bv[pos - 1]; bi[pos] = bi[pos - 1]; --pos; }
            bv[pos] = v; bi[pos] = i;
        }
    }
    threadgroup float sm_v[4];
    threadgroup int sm_i[4];
    threadgroup int sm_t[4];
    threadgroup int win_tid;
    uint wid = tid >> 5;
    uint lane = tid & 31u;
    int out_base = (row * p.n_shards + sh) * 16;
    for (int k = 0; k < 16; ++k) {
        float lv = bv[0];
        int li = bi[0];
        int lt = int(tid);
        for (uint off = 16u; off > 0u; off >>= 1u) {
            float ov = simd_shuffle_down(lv, off);
            int oi = simd_shuffle_down(li, off);
            int ot = simd_shuffle_down(lt, off);
            if (ov > lv || (ov == lv && ot < lt)) { lv = ov; li = oi; lt = ot; }
        }
        if (lane == 0u) { sm_v[wid] = lv; sm_i[wid] = li; sm_t[wid] = lt; }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid == 0u) {
            float mv = sm_v[0]; int mi = sm_i[0]; int mt = sm_t[0];
            for (int w = 1; w < 4; ++w) {
                if (sm_v[w] > mv || (sm_v[w] == mv && sm_t[w] < mt)) { mv = sm_v[w]; mi = sm_i[w]; mt = sm_t[w]; }
            }
            shard_ids[out_base + k] = mi;
            shard_vals[out_base + k] = mv;
            win_tid = mt;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (int(tid) == win_tid) {
            for (int r = 0; r < 7; ++r) { bv[r] = bv[r + 1]; bi[r] = bi[r + 1]; }
            bv[7] = -1e30f; bi[7] = 0;
        }
    }
}

kernel void mtl_dflash2_topk16_s2(
    const device int* shard_ids [[buffer(0)]],
    const device float* shard_vals [[buffer(1)]],
    device int* cand_ids [[buffer(2)]],
    device float* cand_vals [[buffer(3)]],
    constant Df2TopkShardParams& p [[buffer(4)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    int row = int(tgid);
    if (row >= p.n_rows) return;
    int tot = p.n_shards * 16;
    int base = row * tot;
    float lv = (int(tid) < tot) ? shard_vals[base + int(tid)] : -1e30f;
    int li = (int(tid) < tot) ? shard_ids[base + int(tid)] : 0;
    threadgroup float sm_v[8];
    threadgroup int sm_i[8];
    threadgroup int sm_t[8];
    threadgroup int win_tid;
    uint wid = tid >> 5;
    uint lane = tid & 31u;
    for (int k = 0; k < 16; ++k) {
        float v = lv;
        int idx = li;
        int lt = int(tid);
        for (uint off = 16u; off > 0u; off >>= 1u) {
            float ov = simd_shuffle_down(v, off);
            int oi = simd_shuffle_down(idx, off);
            int ot = simd_shuffle_down(lt, off);
            if (ov > v || (ov == v && ot < lt)) { v = ov; idx = oi; lt = ot; }
        }
        if (lane == 0u) { sm_v[wid] = v; sm_i[wid] = idx; sm_t[wid] = lt; }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid == 0u) {
            float mv = sm_v[0]; int mi = sm_i[0]; int mt = sm_t[0];
            for (int w = 1; w < 8; ++w) {
                if (sm_v[w] > mv || (sm_v[w] == mv && sm_t[w] < mt)) { mv = sm_v[w]; mi = sm_i[w]; mt = sm_t[w]; }
            }
            cand_ids[row * 16 + k] = mi;
            cand_vals[row * 16 + k] = mv;
            win_tid = mt;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (int(tid) == win_tid) { lv = -1e30f; li = 0; }
    }
}

kernel void mtl_dflash2_topk16(
    const device float* logits [[buffer(0)]],
    device int* cand_ids [[buffer(1)]],
    device float* cand_vals [[buffer(2)]],
    constant Df2TopkParams& p [[buffer(3)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    int row = int(tgid);
    if (row >= p.n_rows) return;
    const device float* rp = logits + ulong(row) * ulong(p.vocab_padded);
    float bv[16];
    int bi[16];
    for (int k = 0; k < 16; ++k) { bv[k] = -1e30f; bi[k] = 0; }
    int n4 = p.vocab_unpadded >> 2;
    const device float4* rp4 = reinterpret_cast<const device float4*>(rp);
    for (int j = int(tid); j < n4; j += 128) {
        float4 vf = rp4[j];
        int base = j << 2;
        float vals[4] = {vf.x, vf.y, vf.z, vf.w};
        for (int q = 0; q < 4; ++q) {
            float v = vals[q];
            if (v > bv[15]) {
                int pos = 15;
                while (pos > 0 && v > bv[pos - 1]) {
                    bv[pos] = bv[pos - 1];
                    bi[pos] = bi[pos - 1];
                    --pos;
                }
                bv[pos] = v;
                bi[pos] = base + q;
            }
        }
    }
    for (int i = (n4 << 2) + int(tid); i < p.vocab_unpadded; i += 128) {
        float v = rp[i];
        if (v > bv[15]) {
            int pos = 15;
            while (pos > 0 && v > bv[pos - 1]) {
                bv[pos] = bv[pos - 1];
                bi[pos] = bi[pos - 1];
                --pos;
            }
            bv[pos] = v;
            bi[pos] = i;
        }
    }
    threadgroup float sm_v[128 * 16];
    threadgroup int sm_i[128 * 16];
    for (int k = 0; k < 16; ++k) {
        sm_v[tid * 16 + k] = bv[k];
        sm_i[tid * 16 + k] = bi[k];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint stride = 64; stride > 0; stride >>= 1) {
        if (tid < stride) {
            float mv[16]; int mi[16];
            uint a = tid * 16, b = (tid + stride) * 16;
            uint pa = 0, pb = 0;
            for (int k = 0; k < 16; ++k) {
                if (sm_v[a + pa] >= sm_v[b + pb]) { mv[k] = sm_v[a + pa]; mi[k] = sm_i[a + pa]; ++pa; }
                else { mv[k] = sm_v[b + pb]; mi[k] = sm_i[b + pb]; ++pb; }
            }
            for (int k = 0; k < 16; ++k) { sm_v[a + k] = mv[k]; sm_i[a + k] = mi[k]; }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (tid < 16) {
        cand_ids[row * 16 + int(tid)] = sm_i[tid];
        cand_vals[row * 16 + int(tid)] = sm_v[tid];
    }
}

struct Df2SelectParams {
    int n_users;
    int K_len;
    int rank;
    int has_best_b;
    float softcap;
    float evict_alpha;
};

kernel void mtl_dflash2_select_path(
    const device int* cand_ids [[buffer(0)]],
    const device float* cand_vals [[buffer(1)]],
    const device float* h_proj [[buffer(2)]],
    const device ushort* pred_cb [[buffer(3)]],
    const device ushort* succ_cb [[buffer(4)]],
    device int* d_draft_toks [[buffer(5)]],
    device int* d_best_b [[buffer(6)]],
    constant Df2SelectParams& p [[buffer(7)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    int u = int(tgid);
    if (u >= p.n_users) return;
    device int* out_toks = d_draft_toks + u * p.K_len;
    const device int* cids = cand_ids + u * (p.K_len - 1) * 16;
    const device float* cvals = cand_vals + u * (p.K_len - 1) * 16;
    const device float* hp_base = h_proj + ulong(u) * ulong(p.K_len - 1) * ulong(p.rank);

    threadgroup float cond_s[256];
    threadgroup float scores_s[16];
    threadgroup int prev_tok;
    threadgroup float p_cum, e_emit, e2, e3, e4, e6;

    if (tid == 0) {
        prev_tok = out_toks[0];
        p_cum = 1.0f; e_emit = 1.0f; e2 = 1.0f; e3 = 1.0f; e4 = 1.0f; e6 = 1.0f;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (int slot = 1; slot < p.K_len; ++slot) {
        int pt = prev_tok;
        const device float* hp = hp_base + ulong(slot - 1) * ulong(p.rank);
        const device ushort* pb = pred_cb + ulong(pt) * ulong(p.rank);
        if (int(tid) < p.rank) cond_s[tid] = bf16_to_f32(pb[tid]) * hp[tid];
        threadgroup_barrier(mem_flags::mem_threadgroup);

        int cand_idx = int(tid >> 4);
        int lane16 = int(tid & 15u);
        int cid = cids[(slot - 1) * 16 + cand_idx];
        const device ushort* sb = succ_cb + ulong(cid) * ulong(p.rank);
        float dot = 0.0f;
        for (int r = lane16; r < p.rank; r += 16) dot = fma(bf16_to_f32(sb[r]), cond_s[r], dot);
        dot += simd_shuffle_down(dot, 8);
        dot += simd_shuffle_down(dot, 4);
        dot += simd_shuffle_down(dot, 2);
        dot += simd_shuffle_down(dot, 1);
        if (lane16 == 0) {
            float sc = cvals[(slot - 1) * 16 + cand_idx] + dot;
            if (p.softcap > 0.0f) sc = p.softcap * tanh(sc / p.softcap);
            scores_s[cand_idx] = sc;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (tid == 0) {
            float bv = scores_s[0];
            int bi = 0;
            for (int k = 1; k < 16; ++k) {
                if (scores_s[k] > bv) { bv = scores_s[k]; bi = k; }
            }
            float se = 0.0f;
            for (int k = 0; k < 16; ++k) se += exp(scores_s[k] - bv);
            int chosen = cids[(slot - 1) * 16 + bi];
            out_toks[slot] = chosen;
            prev_tok = chosen;
            if (p.has_best_b && p.evict_alpha > 0.0f) {
                float eff_a = (p.evict_alpha > 1.0f) ? (p.evict_alpha - 1.0f) : p.evict_alpha;
                float p_slot = fmin(1.0f, (1.0f / fmax(se, 1.0f)) * eff_a);
                p_cum *= p_slot;
                e_emit += p_cum;
                if (slot == 1) e2 = e_emit;
                if (slot == 2) e3 = e_emit;
                if (slot == 3) e4 = e_emit;
                if (slot == 5) e6 = e_emit;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (tid == 0 && p.has_best_b) {
        int best_b = p.K_len;
        if (p.evict_alpha > 0.0f && p.K_len == 8) {
            bool moe_c = (p.evict_alpha > 1.0f);
            float r2 = e2 / (moe_c ? 18.0f : 25.0f), r3 = e3 / (moe_c ? 24.0f : 32.0f), r4 = e4 / (moe_c ? 30.0f : 38.0f), r6 = e6 / (moe_c ? 42.0f : 50.0f), r8 = e_emit / (moe_c ? 54.0f : 61.0f);
            float br = r2; best_b = 2;
            if (r3 > br) { br = r3; best_b = 3; }
            if (r4 > br) { br = r4; best_b = 4; }
            if (r6 > br) { br = r6; best_b = 6; }
            if (r8 > br) { best_b = 8; }
        }
        d_best_b[u] = best_b;
    }
}

struct Df2TreeParams {
    int K_len;
    int tree_b;
    int rank;
    int has_best_b;
    float softcap;
    float evict_alpha;
};

kernel void mtl_dflash2_select_tree(
    const device int* cand_ids [[buffer(0)]],
    const device float* cand_vals [[buffer(1)]],
    const device float* h_proj [[buffer(2)]],
    const device ushort* pred_cb [[buffer(3)]],
    const device ushort* succ_cb [[buffer(4)]],
    device int* d_tree_toks [[buffer(5)]],
    device int* d_tree_parent [[buffer(6)]],
    device int* d_tree_depth [[buffer(7)]],
    device uint* d_tree_anc [[buffer(8)]],
    device int* d_best_b [[buffer(9)]],
    constant Df2TreeParams& p [[buffer(10)]],
    uint tid [[thread_index_in_threadgroup]]
) {
    threadgroup float cond_s[256];
    threadgroup float scores_s[16];
    threadgroup int node_tok[32];
    threadgroup int node_par[32];
    threadgroup int node_dep[32];
    threadgroup uint node_anc[32];
    threadgroup float node_lp[32];
    threadgroup float pool_lp[32][16];
    threadgroup int pool_tok[32][16];

    float lp_scale = (p.evict_alpha > 1.0f) ? p.evict_alpha : 1.0f;
    float log_a = (p.evict_alpha > 0.0f && p.evict_alpha < 1.0f) ? log(p.evict_alpha) : 0.0f;
    pool_lp[tid >> 4][tid & 15u] = -1e30f;
    pool_tok[tid >> 4][tid & 15u] = 0;
    pool_lp[(tid + 256u) >> 4][tid & 15u] = -1e30f;
    pool_tok[(tid + 256u) >> 4][tid & 15u] = 0;
    if (tid == 0) {
        node_tok[0] = d_tree_toks[0];
        node_par[0] = -1;
        node_dep[0] = 0;
        node_anc[0] = 1u;
        node_lp[0] = 0.0f;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (int step = 0; step < p.tree_b; ++step) {
        if (step > 0 && tid == 0) {
            float best_lp = -1e30f;
            int best_u = 0;
            int best_c = 0;
            for (int u = 0; u < step; ++u) {
                if (node_dep[u] >= p.K_len - 1) continue;
                for (int c = 0; c < 16; ++c) {
                    float v = pool_lp[u][c];
                    if (v > best_lp) {
                        best_lp = v;
                        best_u = u;
                        best_c = c;
                    }
                }
            }
            pool_lp[best_u][best_c] = -1e30f;
            node_tok[step] = pool_tok[best_u][best_c];
            node_par[step] = best_u;
            node_dep[step] = node_dep[best_u] + 1;
            node_anc[step] = node_anc[best_u] | (1u << uint(step));
            node_lp[step] = best_lp;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (step == p.tree_b - 1) break;
        int dep = node_dep[step];
        if (dep < p.K_len - 1) {
            int slot = dep + 1;
            int pt = node_tok[step];
            const device float* hp = h_proj + ulong(slot - 1) * ulong(p.rank);
            const device ushort* pb = pred_cb + ulong(pt) * ulong(p.rank);
            if (int(tid) < p.rank) cond_s[tid] = bf16_to_f32(pb[tid]) * hp[tid];
            threadgroup_barrier(mem_flags::mem_threadgroup);

            int cand_idx = int(tid >> 4);
            int lane16 = int(tid & 15u);
            int cid = cand_ids[(slot - 1) * 16 + cand_idx];
            const device ushort* sb = succ_cb + ulong(cid) * ulong(p.rank);
            float dot = 0.0f;
            for (int r = lane16; r < p.rank; r += 16) dot = fma(bf16_to_f32(sb[r]), cond_s[r], dot);
            dot += simd_shuffle_down(dot, 8);
            dot += simd_shuffle_down(dot, 4);
            dot += simd_shuffle_down(dot, 2);
            dot += simd_shuffle_down(dot, 1);
            if (lane16 == 0) {
                float sc = cand_vals[(slot - 1) * 16 + cand_idx] + dot;
                if (p.softcap > 0.0f) sc = p.softcap * tanh(sc / p.softcap);
                scores_s[cand_idx] = sc;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            if (tid == 0) {
                float mx = scores_s[0];
                for (int k = 1; k < 16; ++k) mx = fmax(mx, scores_s[k]);
                float se = 0.0f;
                for (int k = 0; k < 16; ++k) se += exp(scores_s[k] - mx);
                float lse = mx + log(fmax(se, 1e-30f));
                float base_lp = node_lp[step];
                for (int k = 0; k < 16; ++k) {
                    pool_lp[step][k] = base_lp + (scores_s[k] - lse);
                    pool_tok[step][k] = cand_ids[(slot - 1) * 16 + k];
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    if (int(tid) < p.tree_b) {
        d_tree_toks[tid] = node_tok[tid];
        d_tree_parent[tid] = node_par[tid];
        d_tree_depth[tid] = node_dep[tid];
        d_tree_anc[tid] = node_anc[tid];
    }
    if (tid == 0 && p.has_best_b) {
        int best_b = p.tree_b;
        if (p.evict_alpha > 0.0f) {
            float e_emit = 1.0f;
            float best_rate = 0.0f;
            for (int i = 1; i < p.tree_b; ++i) {
                e_emit += fmin(1.0f, exp(node_lp[i] * lp_scale + float(node_dep[i]) * log_a));
                int b_now = i + 1;
                float cost = 0.0f;
                if (b_now == 2) cost = 14.5f;
                else if (b_now == 3) cost = 15.5f;
                else if (b_now == 4) cost = 16.5f;
                else if (b_now == 5) cost = 17.3f;
                else if (b_now == 6) cost = 18.2f;
                else if (b_now == 7) cost = 19.1f;
                else if (b_now == 8) cost = 20.0f;
                else if (b_now == 9) cost = 21.0f;
                else if (b_now == 10) cost = 22.0f;
                else if (b_now == 12) cost = 24.0f;
                else if (b_now == 16) cost = 27.5f;
                else if (b_now == 20) cost = 30.5f;
                else if (b_now == 24) cost = 33.0f;
                else if (b_now == 32) cost = 38.0f;
                if (cost > 0.0f) {
                    float rate = e_emit / cost;
                    if (rate > best_rate) {
                        best_rate = rate;
                        best_b = b_now;
                    }
                }
            }
        }
        int leaf_idx = 0;
        for (int i = 1; i < p.tree_b; ++i) {
            if (node_dep[i] > node_dep[leaf_idx] || (node_dep[i] == node_dep[leaf_idx] && node_lp[i] > node_lp[leaf_idx])) {
                leaf_idx = i;
            }
        }
        d_best_b[0] = best_b;
        d_best_b[1] = leaf_idx;
        d_best_b[2] = as_type<int>(node_lp[leaf_idx]);
        d_best_b[3] = node_dep[leaf_idx];
    }
}

struct DsPackVerifyMetaParams { int pos0; int b; int is_tree; };

kernel void mtl_dstreamer_pack_verify_meta(
    const device int* d_tree_pack [[buffer(0)]],
    device int* d_verify_meta [[buffer(1)]],
    constant DsPackVerifyMetaParams& p [[buffer(2)]],
    uint gid [[thread_position_in_grid]]
) {
    int i = int(gid);
    if (i >= p.b || i >= 32) return;
    int tok = d_tree_pack[4 + i];
    int par = p.is_tree ? d_tree_pack[36 + i] : (i - 1);
    int dep = p.is_tree ? d_tree_pack[68 + i] : i;
    uint anc = p.is_tree ? as_type<uint>(d_tree_pack[100 + i]) : ((i >= 31) ? 0xFFFFFFFFu : ((1u << uint(i + 1)) - 1u));
    d_verify_meta[i] = tok;
    d_verify_meta[64 + i] = p.pos0 + dep;
    d_verify_meta[128 + i] = p.pos0 + i;
    d_verify_meta[192 + i] = par;
    d_verify_meta[256 + i * 2] = int(anc);
    d_verify_meta[256 + i * 2 + 1] = 0;
}

struct DsparkInitMultiParams { int n_embd; int n_users; int K_len; };

kernel void mtl_dspark_init_multi(
    const device float* anchors [[buffer(0)]],
    const device float* mask_embd [[buffer(1)]],
    device float* x [[buffer(2)]],
    constant DsparkInitMultiParams& p [[buffer(3)]],
    uint2 gid [[thread_position_in_grid]]
) {
    int c = int(gid.x);
    int bt = int(gid.y);
    if (c >= p.n_embd || bt >= p.n_users * p.K_len) return;
    int u = bt / p.K_len;
    int k = bt % p.K_len;
    x[ulong(bt) * ulong(p.n_embd) + ulong(c)] = (k == 0) ? anchors[ulong(u) * ulong(p.n_embd) + ulong(c)] : mask_embd[c];
}

struct DsparkScatterParams { int n_users; int K_len; int slot; };

kernel void mtl_dspark_scatter_toks(
    const device int* src_toks [[buffer(0)]],
    device int* dst_toks [[buffer(1)]],
    constant DsparkScatterParams& p [[buffer(2)]],
    uint gid [[thread_position_in_grid]]
) {
    int u = int(gid);
    if (u < p.n_users) dst_toks[u * p.K_len + p.slot] = src_toks[u];
}

struct DsparkMarkovParams { int n_embd; int rank; int mode; int n_users; int K_len; int slot; };

kernel void mtl_dspark_markov_inp(
    const device float* state [[buffer(0)]],
    const device ushort* w1_bf16 [[buffer(1)]],
    const device int* d_prev_tok [[buffer(2)]],
    const device float* hidden [[buffer(3)]],
    const device float* ctx_m [[buffer(4)]],
    const device int* d_seq_ids [[buffer(5)]],
    device float* out [[buffer(6)]],
    constant DsparkMarkovParams& p [[buffer(7)]],
    uint2 gid [[thread_position_in_grid]]
) {
    int c = int(gid.x);
    int u = int(gid.y);
    if (u >= p.n_users) return;
    int dim = p.rank + p.n_embd;
    if (c >= dim) return;
    int seq = (p.slot >= 0) ? d_seq_ids[u] : 0;
    int prev_tok = (p.slot >= 0) ? d_prev_tok[u * p.K_len + p.slot] : d_prev_tok[0];
    device float* dst = out + ulong(u) * ulong(dim);
    if (c < p.rank) {
        dst[c] = state[ulong(u) * ulong(p.rank) + ulong(c)];
    } else {
        int j = c - p.rank;
        float e = bf16_to_f32(w1_bf16[ulong(prev_tok) * ulong(p.n_embd) + ulong(j)]);
        float h = (p.slot >= 0)
            ? hidden[ulong(u * p.K_len + p.slot) * ulong(p.n_embd) + ulong(j)]
            : hidden[j];
        float cm = ctx_m[ulong(seq) * ulong(p.n_embd) + ulong(j)];
        dst[c] = (p.mode == 0) ? (e + h) : (e + cm);
    }
}

kernel void mtl_dspark_markov_update(
    const device float* joint [[buffer(0)]],
    const device float* bias [[buffer(1)]],
    device float* state [[buffer(2)]],
    device float* markov_out [[buffer(3)]],
    constant DsparkMarkovParams& p [[buffer(4)]],
    uint2 gid [[thread_position_in_grid]]
) {
    int i = int(gid.x);
    int u = int(gid.y);
    if (i >= p.rank || u >= p.n_users) return;
    const device float* jt = joint + ulong(u) * ulong(2 * p.rank);
    float s = tanh(jt[i] + bias[i]);
    float g = 1.0f / (1.0f + exp(-(jt[p.rank + i] + bias[p.rank + i])));
    float old = state[ulong(u) * ulong(p.rank) + ulong(i)];
    float ns = g * s + (1.0f - g) * old;
    state[ulong(u) * ulong(p.rank) + ulong(i)] = ns;
    markov_out[ulong(u) * ulong(p.rank) + ulong(i)] = ns;
}

kernel void mtl_dspark_add_bias(
    const device float* hidden [[buffer(0)]],
    const device float* delta [[buffer(1)]],
    const device float* bias [[buffer(2)]],
    device float* out [[buffer(3)]],
    constant DsparkMarkovParams& p [[buffer(4)]],
    uint2 gid [[thread_position_in_grid]]
) {
    int c = int(gid.x);
    int u = int(gid.y);
    if (c >= p.n_embd || u >= p.n_users) return;
    ulong hoff = (p.slot >= 0) ? (ulong(u * p.K_len + p.slot) * ulong(p.n_embd) + ulong(c)) : ulong(c);
    ulong uoff = ulong(u) * ulong(p.n_embd) + ulong(c);
    out[uoff] = hidden[hoff] + delta[uoff] + bias[c];
}

struct DsparkAttnSplitKParams {
    int K_len;
    int n_head;
    int n_head_kv;
    int dh;
    int swa_window;
    int is_swa;
    int max_ctx;
    int out_q8;
    int n_splits;
};

kernel void mtl_dspark_attn_gqa_splitk(
    const device float* Q [[buffer(0)]],
    const device float* K_blk [[buffer(1)]],
    const device float* V_blk [[buffer(2)]],
    const device half* kc_pool [[buffer(3)]],
    const device half* vc_pool [[buffer(4)]],
    const device int* d_ctx_lens [[buffer(5)]],
    device float* sk_m [[buffer(6)]],
    device float* sk_l [[buffer(7)]],
    device float* sk_o [[buffer(8)]],
    constant DsparkAttnSplitKParams& p [[buffer(9)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    int kv_h = int(tgid.x);
    int sp = int(tgid.z);
    if (kv_h >= p.n_head_kv || sp >= p.n_splits) return;
    uint wid = tid >> 5;
    uint lane = tid & 31u;
    int qh = int(wid >> 1);
    int h = kv_h * 4 + qh;
    int bt0 = int(wid & 1u) * 4;
    int nt = max(0, min(4, p.K_len - bt0));

    int ctx_len = d_ctx_lens[0];
    int t_start = p.is_swa ? max(0, ctx_len - p.swa_window) : 0;
    int ctx_n = max(0, ctx_len - t_start);
    int chunk = (ctx_n + p.n_splits - 1) / p.n_splits;
    int c_lo = sp * chunk;
    int c_hi = min(ctx_n, c_lo + chunk);
    if (sp > 0 && c_lo >= c_hi) {
        if (h < p.n_head) {
            for (int q_i = 0; q_i < nt; ++q_i) {
                int bt = bt0 + q_i;
                ulong idx = (ulong(bt) * ulong(p.n_head) + ulong(h)) * ulong(p.n_splits) + ulong(sp);
                if (lane == 0u) { sk_m[idx] = -1e30f; sk_l[idx] = 0.0f; }
                reinterpret_cast<device float4*>(sk_o + idx * 128ul)[lane] = float4(0.0f);
            }
        }
        return;
    }

    int q_dim = p.n_head * p.dh;
    float q_scale = rsqrt(float(p.dh)) * 1.44269504f;
    int bt_s0 = min(bt0, p.K_len - 1);
    int bt_s1 = min(bt0 + 1, p.K_len - 1);
    int bt_s2 = min(bt0 + 2, p.K_len - 1);
    int bt_s3 = min(bt0 + 3, p.K_len - 1);
    int h_s = min(h, p.n_head - 1);

    float4 qv0 = reinterpret_cast<const device float4*>(Q + ulong(bt_s0) * ulong(q_dim) + ulong(h_s) * 128ul)[lane] * q_scale;
    float4 qv1 = reinterpret_cast<const device float4*>(Q + ulong(bt_s1) * ulong(q_dim) + ulong(h_s) * 128ul)[lane] * q_scale;
    float4 qv2 = reinterpret_cast<const device float4*>(Q + ulong(bt_s2) * ulong(q_dim) + ulong(h_s) * 128ul)[lane] * q_scale;
    float4 qv3 = reinterpret_cast<const device float4*>(Q + ulong(bt_s3) * ulong(q_dim) + ulong(h_s) * 128ul)[lane] * q_scale;

    float m0 = -1e30f, l0 = 0.0f;
    float m1 = -1e30f, l1 = 0.0f;
    float m2 = -1e30f, l2 = 0.0f;
    float m3 = -1e30f, l3 = 0.0f;
    float4 o0(0.0f), o1(0.0f), o2(0.0f), o3(0.0f);

    alignas(16) threadgroup half ks_tg[16 * 128];
    alignas(16) threadgroup half vs_tg[16 * 128];

    const device half4* kc_h4 = reinterpret_cast<const device half4*>(kc_pool + ulong(kv_h) * ulong(p.max_ctx) * 128ul);
    const device half4* vc_h4 = reinterpret_cast<const device half4*>(vc_pool + ulong(kv_h) * ulong(p.max_ctx) * 128ul);

    for (int cb = c_lo; cb < c_hi; cb += 16) {
        int n_tile = min(16, c_hi - cb);
        int lim = n_tile * 32;
        for (int i = int(tid); i < lim; i += 256) {
            int kt = i >> 5;
            int c4 = i & 31;
            int tk = t_start + cb + kt;
            int slot = p.is_swa ? (tk % p.max_ctx) : tk;
            reinterpret_cast<threadgroup half4*>(ks_tg + kt * 128)[c4] = kc_h4[ulong(slot) * 32ul + ulong(c4)];
            reinterpret_cast<threadgroup half4*>(vs_tg + kt * 128)[c4] = vc_h4[ulong(slot) * 32ul + ulong(c4)];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (nt > 0 && h < p.n_head) {
            for (int kt = 0; kt < n_tile; ++kt) {
                float4 kv = float4(reinterpret_cast<threadgroup half4*>(ks_tg + kt * 128)[lane]);
                float4 vv = float4(reinterpret_cast<threadgroup half4*>(vs_tg + kt * 128)[lane]);
                float s0 = simd_sum(dot(qv0, kv));
                if (s0 > m0) { float a0 = exp2(m0 - s0); l0 = l0 * a0 + 1.0f; m0 = s0; o0 = fma(o0, a0, vv); }
                else { float pr0 = exp2(s0 - m0); l0 += pr0; o0 = fma(pr0, vv, o0); }
                if (nt > 1) {
                    float s1 = simd_sum(dot(qv1, kv));
                    if (s1 > m1) { float a1 = exp2(m1 - s1); l1 = l1 * a1 + 1.0f; m1 = s1; o1 = fma(o1, a1, vv); }
                    else { float pr1 = exp2(s1 - m1); l1 += pr1; o1 = fma(pr1, vv, o1); }
                }
                if (nt > 2) {
                    float s2 = simd_sum(dot(qv2, kv));
                    if (s2 > m2) { float a2 = exp2(m2 - s2); l2 = l2 * a2 + 1.0f; m2 = s2; o2 = fma(o2, a2, vv); }
                    else { float pr2 = exp2(s2 - m2); l2 += pr2; o2 = fma(pr2, vv, o2); }
                }
                if (nt > 3) {
                    float s3 = simd_sum(dot(qv3, kv));
                    if (s3 > m3) { float a3 = exp2(m3 - s3); l3 = l3 * a3 + 1.0f; m3 = s3; o3 = fma(o3, a3, vv); }
                    else { float pr3 = exp2(s3 - m3); l3 += pr3; o3 = fma(pr3, vv, o3); }
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (sp == 0) {
        int lim = p.K_len * 32;
        for (int i = int(tid); i < lim; i += 256) {
            int j = i >> 5;
            int c4 = i & 31;
            const device float4* kbf = reinterpret_cast<const device float4*>(K_blk + (ulong(j) * ulong(p.n_head_kv) + ulong(kv_h)) * 128ul);
            const device float4* vbf = reinterpret_cast<const device float4*>(V_blk + (ulong(j) * ulong(p.n_head_kv) + ulong(kv_h)) * 128ul);
            reinterpret_cast<threadgroup half4*>(ks_tg + j * 128)[c4] = half4(kbf[c4]);
            reinterpret_cast<threadgroup half4*>(vs_tg + j * 128)[c4] = half4(vbf[c4]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (nt > 0 && h < p.n_head) {
            for (int j = 0; j < p.K_len; ++j) {
                float4 kv = float4(reinterpret_cast<threadgroup half4*>(ks_tg + j * 128)[lane]);
                float4 vv = float4(reinterpret_cast<threadgroup half4*>(vs_tg + j * 128)[lane]);
                float s0 = simd_sum(dot(qv0, kv));
                if (s0 > m0) { float a0 = exp2(m0 - s0); l0 = l0 * a0 + 1.0f; m0 = s0; o0 = fma(o0, a0, vv); }
                else { float pr0 = exp2(s0 - m0); l0 += pr0; o0 = fma(pr0, vv, o0); }
                if (nt > 1) {
                    float s1 = simd_sum(dot(qv1, kv));
                    if (s1 > m1) { float a1 = exp2(m1 - s1); l1 = l1 * a1 + 1.0f; m1 = s1; o1 = fma(o1, a1, vv); }
                    else { float pr1 = exp2(s1 - m1); l1 += pr1; o1 = fma(pr1, vv, o1); }
                }
                if (nt > 2) {
                    float s2 = simd_sum(dot(qv2, kv));
                    if (s2 > m2) { float a2 = exp2(m2 - s2); l2 = l2 * a2 + 1.0f; m2 = s2; o2 = fma(o2, a2, vv); }
                    else { float pr2 = exp2(s2 - m2); l2 += pr2; o2 = fma(pr2, vv, o2); }
                }
                if (nt > 3) {
                    float s3 = simd_sum(dot(qv3, kv));
                    if (s3 > m3) { float a3 = exp2(m3 - s3); l3 = l3 * a3 + 1.0f; m3 = s3; o3 = fma(o3, a3, vv); }
                    else { float pr3 = exp2(s3 - m3); l3 += pr3; o3 = fma(pr3, vv, o3); }
                }
            }
        }
    }

    if (h < p.n_head) {
        if (nt > 0) {
            ulong idx = (ulong(bt0) * ulong(p.n_head) + ulong(h)) * ulong(p.n_splits) + ulong(sp);
            if (lane == 0u) { sk_m[idx] = m0; sk_l[idx] = l0; }
            reinterpret_cast<device float4*>(sk_o + idx * 128ul)[lane] = o0;
        }
        if (nt > 1) {
            ulong idx = (ulong(bt0 + 1) * ulong(p.n_head) + ulong(h)) * ulong(p.n_splits) + ulong(sp);
            if (lane == 0u) { sk_m[idx] = m1; sk_l[idx] = l1; }
            reinterpret_cast<device float4*>(sk_o + idx * 128ul)[lane] = o1;
        }
        if (nt > 2) {
            ulong idx = (ulong(bt0 + 2) * ulong(p.n_head) + ulong(h)) * ulong(p.n_splits) + ulong(sp);
            if (lane == 0u) { sk_m[idx] = m2; sk_l[idx] = l2; }
            reinterpret_cast<device float4*>(sk_o + idx * 128ul)[lane] = o2;
        }
        if (nt > 3) {
            ulong idx = (ulong(bt0 + 3) * ulong(p.n_head) + ulong(h)) * ulong(p.n_splits) + ulong(sp);
            if (lane == 0u) { sk_m[idx] = m3; sk_l[idx] = l3; }
            reinterpret_cast<device float4*>(sk_o + idx * 128ul)[lane] = o3;
        }
    }
}

kernel void mtl_dspark_attn_splitk_reduce(
    const device float* sk_m [[buffer(0)]],
    const device float* sk_l [[buffer(1)]],
    const device float* sk_o [[buffer(2)]],
    device uchar* out_buf [[buffer(3)]],
    constant DsparkAttnSplitKParams& p [[buffer(4)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_threadgroup]]
) {
    int h = int(tgid.x);
    int bt = int(tgid.y);
    if (h >= p.n_head || bt >= p.K_len) return;
    ulong base = (ulong(bt) * ulong(p.n_head) + ulong(h)) * ulong(p.n_splits);
    float gm = sk_m[base];
    for (int s = 1; s < p.n_splits; ++s) gm = fmax(gm, sk_m[base + ulong(s)]);
    if (p.out_q8 == 2 || p.out_q8 == 0) {
        float gl = 0.0f;
        float4 go(0.0f);
        for (int s = 0; s < p.n_splits; ++s) {
            float ms = sk_m[base + ulong(s)];
            if (ms <= -1e29f) continue;
            float sc = exp2(ms - gm);
            gl += sk_l[base + ulong(s)] * sc;
            float4 ov = reinterpret_cast<const device float4*>(sk_o + (base + ulong(s)) * 128ul)[lane];
            go = fma(ov, sc, go);
        }
        float4 res = go * (1.0f / gl);
        int q_dim = p.n_head * p.dh;
        if (p.out_q8 == 2) {
            reinterpret_cast<device half4*>(reinterpret_cast<device half*>(out_buf) + ulong(bt) * ulong(q_dim) + ulong(h) * 128ul)[lane] = half4(res);
        } else {
            reinterpret_cast<device float4*>(reinterpret_cast<device float*>(out_buf) + ulong(bt) * ulong(q_dim) + ulong(h) * 128ul)[lane] = res;
        }
        return;
    }
    int d0 = int(lane), d1 = int(lane) + 32, d2 = int(lane) + 64, d3 = int(lane) + 96;
    float gl = 0.0f, go0 = 0.0f, go1 = 0.0f, go2 = 0.0f, go3 = 0.0f;
    for (int s = 0; s < p.n_splits; ++s) {
        float ms = sk_m[base + ulong(s)];
        if (ms <= -1e29f) continue;
        float sc = exp2(ms - gm);
        gl += sk_l[base + ulong(s)] * sc;
        const device float* od = sk_o + (base + ulong(s)) * 128ul;
        go0 = fma(od[d0], sc, go0);
        go1 = fma(od[d1], sc, go1);
        go2 = fma(od[d2], sc, go2);
        go3 = fma(od[d3], sc, go3);
    }
    float inv_l = 1.0f / gl;
    float r0 = go0 * inv_l, r1 = go1 * inv_l, r2 = go2 * inv_l, r3 = go3 * inv_l;
    int q_dim = p.n_head * p.dh;
    int nblk = q_dim >> 5;
    device q8_1_blk* dst = reinterpret_cast<device q8_1_blk*>(out_buf) + ulong(bt) * ulong(nblk) + ulong(h) * 4ul;
    store_q8_1_from_simd(r0, lane, dst + 0);
    store_q8_1_from_simd(r1, lane, dst + 1);
    store_q8_1_from_simd(r2, lane, dst + 2);
    store_q8_1_from_simd(r3, lane, dst + 3);
}

kernel void mtl_dspark_attn_multi_gqa(
    const device float* Q [[buffer(0)]],
    const device float* K_blk [[buffer(1)]],
    const device float* V_blk [[buffer(2)]],
    const device half* kc_pool [[buffer(3)]],
    const device half* vc_pool [[buffer(4)]],
    const device int* d_seq_ids [[buffer(5)]],
    const device int* d_ctx_lens [[buffer(6)]],
    device uchar* out_buf [[buffer(7)]],
    constant DsparkAttnParams& p [[buffer(8)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    int kv_h = int(tgid.x);
    int u = int(tgid.y);
    int bt0 = int(tgid.z) * 4;
    if (kv_h >= p.n_head_kv || u >= p.n_users || bt0 >= p.K_len) return;
    int nt = min(4, p.K_len - bt0);
    uint wid = tid >> 5;
    uint lane = tid & 31u;
    int h = kv_h * 4 + int(wid);
    int seq = d_seq_ids[u];
    int ctx_len = d_ctx_lens[u];
    int t_start = p.is_swa ? max(0, ctx_len - p.swa_window) : 0;
    int ctx_n = max(0, ctx_len - t_start);

    int q_dim = p.n_head * p.dh;
    float q_scale = rsqrt(float(p.dh)) * 1.44269504f;
    int base_bt = u * p.K_len;
    int b0 = base_bt + bt0;
    int b1 = base_bt + min(bt0 + 1, p.K_len - 1);
    int b2 = base_bt + min(bt0 + 2, p.K_len - 1);
    int b3 = base_bt + min(bt0 + 3, p.K_len - 1);
    int hs = min(h, p.n_head - 1);

    float4 qv0 = reinterpret_cast<const device float4*>(Q + ulong(b0) * ulong(q_dim) + ulong(hs) * 128ul)[lane] * q_scale;
    float4 qv1 = reinterpret_cast<const device float4*>(Q + ulong(b1) * ulong(q_dim) + ulong(hs) * 128ul)[lane] * q_scale;
    float4 qv2 = reinterpret_cast<const device float4*>(Q + ulong(b2) * ulong(q_dim) + ulong(hs) * 128ul)[lane] * q_scale;
    float4 qv3 = reinterpret_cast<const device float4*>(Q + ulong(b3) * ulong(q_dim) + ulong(hs) * 128ul)[lane] * q_scale;

    float m0 = -1e30f, l0 = 0.0f;
    float m1 = -1e30f, l1 = 0.0f;
    float m2 = -1e30f, l2 = 0.0f;
    float m3 = -1e30f, l3 = 0.0f;
    float4 o0(0.0f), o1(0.0f), o2(0.0f), o3(0.0f);

    alignas(16) threadgroup half ks_tg[16 * 128];
    alignas(16) threadgroup half vs_tg[16 * 128];
    threadgroup float sm_q[4][128];

    ulong seq_kv_off = (ulong(seq) * ulong(p.n_head_kv) + ulong(kv_h)) * ulong(p.max_ctx) * 128ul;
    const device half4* kc_h4 = reinterpret_cast<const device half4*>(kc_pool + seq_kv_off);
    const device half4* vc_h4 = reinterpret_cast<const device half4*>(vc_pool + seq_kv_off);

    for (int cb = 0; cb < ctx_n; cb += 16) {
        int n_tile = min(16, ctx_n - cb);
        int lim = n_tile * 32;
        for (int i = int(tid); i < lim; i += 128) {
            int kt = i >> 5;
            int c4 = i & 31;
            int tk = t_start + cb + kt;
            int slot = p.is_swa ? (tk % p.max_ctx) : tk;
            reinterpret_cast<threadgroup half4*>(ks_tg + kt * 128)[c4] = kc_h4[ulong(slot) * 32ul + ulong(c4)];
            reinterpret_cast<threadgroup half4*>(vs_tg + kt * 128)[c4] = vc_h4[ulong(slot) * 32ul + ulong(c4)];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (h < p.n_head) {
            for (int kt = 0; kt < n_tile; ++kt) {
                float4 kv = float4(reinterpret_cast<threadgroup half4*>(ks_tg + kt * 128)[lane]);
                float4 vv = float4(reinterpret_cast<threadgroup half4*>(vs_tg + kt * 128)[lane]);
                float s0 = simd_sum(dot(qv0, kv));
                if (s0 > m0) { float a0 = exp2(m0 - s0); l0 = l0 * a0 + 1.0f; m0 = s0; o0 = fma(o0, a0, vv); }
                else { float pr0 = exp2(s0 - m0); l0 += pr0; o0 = fma(pr0, vv, o0); }
                if (nt > 1) {
                    float s1 = simd_sum(dot(qv1, kv));
                    if (s1 > m1) { float a1 = exp2(m1 - s1); l1 = l1 * a1 + 1.0f; m1 = s1; o1 = fma(o1, a1, vv); }
                    else { float pr1 = exp2(s1 - m1); l1 += pr1; o1 = fma(pr1, vv, o1); }
                }
                if (nt > 2) {
                    float s2 = simd_sum(dot(qv2, kv));
                    if (s2 > m2) { float a2 = exp2(m2 - s2); l2 = l2 * a2 + 1.0f; m2 = s2; o2 = fma(o2, a2, vv); }
                    else { float pr2 = exp2(s2 - m2); l2 += pr2; o2 = fma(pr2, vv, o2); }
                }
                if (nt > 3) {
                    float s3 = simd_sum(dot(qv3, kv));
                    if (s3 > m3) { float a3 = exp2(m3 - s3); l3 = l3 * a3 + 1.0f; m3 = s3; o3 = fma(o3, a3, vv); }
                    else { float pr3 = exp2(s3 - m3); l3 += pr3; o3 = fma(pr3, vv, o3); }
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    int lim_blk = p.K_len * 32;
    for (int i = int(tid); i < lim_blk; i += 128) {
        int j = i >> 5;
        int c4 = i & 31;
        int bi = base_bt + j;
        const device float4* kbf = reinterpret_cast<const device float4*>(K_blk + (ulong(bi) * ulong(p.n_head_kv) + ulong(kv_h)) * 128ul);
        const device float4* vbf = reinterpret_cast<const device float4*>(V_blk + (ulong(bi) * ulong(p.n_head_kv) + ulong(kv_h)) * 128ul);
        reinterpret_cast<threadgroup half4*>(ks_tg + j * 128)[c4] = half4(kbf[c4]);
        reinterpret_cast<threadgroup half4*>(vs_tg + j * 128)[c4] = half4(vbf[c4]);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (h < p.n_head) {
        for (int j = 0; j < p.K_len; ++j) {
            float4 kv = float4(reinterpret_cast<threadgroup half4*>(ks_tg + j * 128)[lane]);
            float4 vv = float4(reinterpret_cast<threadgroup half4*>(vs_tg + j * 128)[lane]);
            float s0 = simd_sum(dot(qv0, kv));
            if (s0 > m0) { float a0 = exp2(m0 - s0); l0 = l0 * a0 + 1.0f; m0 = s0; o0 = fma(o0, a0, vv); }
            else { float pr0 = exp2(s0 - m0); l0 += pr0; o0 = fma(pr0, vv, o0); }
            if (nt > 1) {
                float s1 = simd_sum(dot(qv1, kv));
                if (s1 > m1) { float a1 = exp2(m1 - s1); l1 = l1 * a1 + 1.0f; m1 = s1; o1 = fma(o1, a1, vv); }
                else { float pr1 = exp2(s1 - m1); l1 += pr1; o1 = fma(pr1, vv, o1); }
            }
            if (nt > 2) {
                float s2 = simd_sum(dot(qv2, kv));
                if (s2 > m2) { float a2 = exp2(m2 - s2); l2 = l2 * a2 + 1.0f; m2 = s2; o2 = fma(o2, a2, vv); }
                else { float pr2 = exp2(s2 - m2); l2 += pr2; o2 = fma(pr2, vv, o2); }
            }
            if (nt > 3) {
                float s3 = simd_sum(dot(qv3, kv));
                if (s3 > m3) { float a3 = exp2(m3 - s3); l3 = l3 * a3 + 1.0f; m3 = s3; o3 = fma(o3, a3, vv); }
                else { float pr3 = exp2(s3 - m3); l3 += pr3; o3 = fma(pr3, vv, o3); }
            }
        }
        float4 res[4] = { o0 * (1.0f / l0), o1 * (1.0f / l1), o2 * (1.0f / l2), o3 * (1.0f / l3) };
        if (p.out_q8 == 2) {
            for (int qi = 0; qi < nt; ++qi) {
                int bt = base_bt + bt0 + qi;
                reinterpret_cast<device half4*>(reinterpret_cast<device half*>(out_buf) + ulong(bt) * ulong(q_dim) + ulong(h) * 128ul)[lane] = half4(res[qi]);
            }
        } else if (p.out_q8 == 0) {
            for (int qi = 0; qi < nt; ++qi) {
                int bt = base_bt + bt0 + qi;
                reinterpret_cast<device float4*>(reinterpret_cast<device float*>(out_buf) + ulong(bt) * ulong(q_dim) + ulong(h) * 128ul)[lane] = res[qi];
            }
        } else {
            int nblk = q_dim >> 5;
            for (int qi = 0; qi < nt; ++qi) {
                int bt = base_bt + bt0 + qi;
                reinterpret_cast<threadgroup float4*>(&sm_q[wid][0])[lane] = res[qi];
                simdgroup_barrier(mem_flags::mem_threadgroup);
                device q8_1_blk* dst = reinterpret_cast<device q8_1_blk*>(out_buf) + ulong(bt) * ulong(nblk) + ulong(h) * 4ul;
                store_q8_1_from_simd(sm_q[wid][lane], lane, dst + 0);
                store_q8_1_from_simd(sm_q[wid][lane + 32u], lane, dst + 1);
                store_q8_1_from_simd(sm_q[wid][lane + 64u], lane, dst + 2);
                store_q8_1_from_simd(sm_q[wid][lane + 96u], lane, dst + 3);
                simdgroup_barrier(mem_flags::mem_threadgroup);
            }
        }
    }
}

struct Df2ConvPackedParams {
    int n_embd;
    int group_size;
    int side;
    int b_cnt;
    int add_mode;
};

kernel void mtl_dflash2_conv_packed(
    const device float* hidden [[buffer(0)]],
    const device float* dynamic [[buffer(1)]],
    const device float* base_kernel [[buffer(2)]],
    const device int* d_is_anchor [[buffer(3)]],
    device float* out [[buffer(4)]],
    constant Df2ConvPackedParams& p [[buffer(5)]],
    uint2 gid [[thread_position_in_grid]]
) {
    int c = int(gid.x);
    int bt = int(gid.y);
    if (c >= p.n_embd || bt >= p.b_cnt) return;
    int not_anchor = (d_is_anchor[bt] == 0);
    int n_groups = p.n_embd / p.group_size;
    int g = c / p.group_size;
    const device float* dyn_t = dynamic + ulong(bt) * ulong(4 * n_groups) + ulong(p.side * 2 * n_groups);
    const device float* base_s = base_kernel + ulong(p.side * 2 * p.n_embd);
    float w0 = base_s[c] + dyn_t[g];
    float w1 = base_s[p.n_embd + c] + dyn_t[n_groups + g];
    float v0 = hidden[ulong(bt) * ulong(p.n_embd) + ulong(c)];
    float v1 = not_anchor ? hidden[ulong(bt - 1) * ulong(p.n_embd) + ulong(c)] : 0.0f;
    float res = w0 * v0 + w1 * v1;
    if (p.add_mode != 0) out[ulong(bt) * ulong(p.n_embd) + ulong(c)] += res;
    else out[ulong(bt) * ulong(p.n_embd) + ulong(c)] = res;
}

kernel void mtl_dflash2_conv_packed_q8(
    const device float* hidden [[buffer(0)]],
    const device float* dynamic [[buffer(1)]],
    const device float* base_kernel [[buffer(2)]],
    const device int* d_is_anchor [[buffer(3)]],
    device q8_1_blk* out_q8 [[buffer(4)]],
    constant Df2ConvPackedParams& p [[buffer(5)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    int nblk = p.n_embd >> 5;
    int wid = int(tid >> 5);
    uint lane = tid & 31u;
    int b = int(tgid.x) * 4 + wid;
    int bt = int(tgid.y);
    if (b >= nblk || bt >= p.b_cnt) return;
    int c = (b << 5) + int(lane);
    int not_anchor = (d_is_anchor[bt] == 0);
    int n_groups = p.n_embd / p.group_size;
    int g = c / p.group_size;
    const device float* dyn_t = dynamic + ulong(bt) * ulong(4 * n_groups) + ulong(p.side * 2 * n_groups);
    const device float* base_s = base_kernel + ulong(p.side * 2 * p.n_embd);
    float w0 = base_s[c] + dyn_t[g];
    float w1 = base_s[p.n_embd + c] + dyn_t[n_groups + g];
    float v0 = hidden[ulong(bt) * ulong(p.n_embd) + ulong(c)];
    float v1 = not_anchor ? hidden[ulong(bt - 1) * ulong(p.n_embd) + ulong(c)] : 0.0f;
    float v = w0 * v0 + w1 * v1;
    store_q8_1_from_simd(v, lane, out_q8 + ulong(bt) * ulong(nblk) + ulong(b));
}

struct Df2GatherPredParams {
    int n_embd;
    int n_pred;
};

kernel void mtl_dflash2_gather_pred_f32(
    const device float* src [[buffer(0)]],
    device float* dst [[buffer(1)]],
    const device int* d_idx [[buffer(2)]],
    constant Df2GatherPredParams& p [[buffer(3)]],
    uint2 gid [[thread_position_in_grid]]
) {
    int j4 = int(gid.x);
    int row = int(gid.y);
    int n4 = p.n_embd >> 2;
    if (j4 >= n4 || row >= p.n_pred) return;
    int srow = d_idx[row];
    reinterpret_cast<device float4*>(dst + ulong(row) * ulong(p.n_embd))[j4] =
        reinterpret_cast<const device float4*>(src + ulong(srow) * ulong(p.n_embd))[j4];
}

struct Df2SelectPackedParams {
    int n_users;
    int rank;
    float softcap;
};

kernel void mtl_dflash2_select_path_packed(
    const device int* cand_ids [[buffer(0)]],
    const device float* cand_vals [[buffer(1)]],
    const device float* h_proj [[buffer(2)]],
    const device ushort* pred_cb [[buffer(3)]],
    const device ushort* succ_cb [[buffer(4)]],
    const device int* d_u_off [[buffer(5)]],
    const device int* d_u_len [[buffer(6)]],
    const device int* d_p_off [[buffer(7)]],
    device int* d_draft_toks [[buffer(8)]],
    constant Df2SelectPackedParams& p [[buffer(9)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    int u = int(tgid);
    if (u >= p.n_users) return;
    int uoff = d_u_off[u];
    int K_len = d_u_len[u];
    int poff = d_p_off[u];
    if (K_len <= 1) return;
    device int* out_toks = d_draft_toks + uoff;
    const device int* cids = cand_ids + poff * 16;
    const device float* cvals = cand_vals + poff * 16;
    const device float* hp_base = h_proj + ulong(poff) * ulong(p.rank);

    threadgroup float cond_s[256];
    threadgroup float scores_s[16];
    threadgroup int prev_tok;

    if (tid == 0) prev_tok = out_toks[0];
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (int slot = 1; slot < K_len; ++slot) {
        int pt = prev_tok;
        const device float* hp = hp_base + ulong(slot - 1) * ulong(p.rank);
        const device ushort* pb = pred_cb + ulong(pt) * ulong(p.rank);
        if (int(tid) < p.rank) cond_s[tid] = bf16_to_f32(pb[tid]) * hp[tid];
        threadgroup_barrier(mem_flags::mem_threadgroup);

        int cand_idx = int(tid >> 4);
        int lane16 = int(tid & 15u);
        int cid = cids[(slot - 1) * 16 + cand_idx];
        const device ushort* sb = succ_cb + ulong(cid) * ulong(p.rank);
        float dot = 0.0f;
        for (int r = lane16; r < p.rank; r += 16) dot = fma(bf16_to_f32(sb[r]), cond_s[r], dot);
        dot += simd_shuffle_down(dot, 8);
        dot += simd_shuffle_down(dot, 4);
        dot += simd_shuffle_down(dot, 2);
        dot += simd_shuffle_down(dot, 1);
        if (lane16 == 0) {
            float sc = cvals[(slot - 1) * 16 + cand_idx] + dot;
            if (p.softcap > 0.0f) sc = p.softcap * tanh(sc / p.softcap);
            scores_s[cand_idx] = sc;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (tid == 0) {
            float bv = scores_s[0];
            int bi = 0;
            for (int k = 1; k < 16; ++k) {
                if (scores_s[k] > bv) {
                    bv = scores_s[k];
                    bi = k;
                }
            }
            int chosen = cids[(slot - 1) * 16 + bi];
            out_toks[slot] = chosen;
            prev_tok = chosen;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}
