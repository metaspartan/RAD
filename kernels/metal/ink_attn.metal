inline void q8kv_quantize_store_128(
    float v0, float v1, float v2, float v3,
    uint lane,
    device char* dst,
    device half* dst_scale
) {
    float lm = fmax(fmax(fabs(v0), fabs(v1)), fmax(fabs(v2), fabs(v3)));
    float amax = simd_max(lm);
    float sc = amax / 127.0f;
    float inv = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
    if (lane == 0) *dst_scale = half(sc);
    dst[lane] = char(clamp(int(rint(v0 * inv)), -127, 127));
    dst[lane + 32] = char(clamp(int(rint(v1 * inv)), -127, 127));
    dst[lane + 64] = char(clamp(int(rint(v2 * inv)), -127, 127));
    dst[lane + 96] = char(clamp(int(rint(v3 * inv)), -127, 127));
}

struct QkvrPostParams {
    int is_swa;
    int n_head;
    int n_head_kv;
    int dh;
    int d_rel;
    float qk_thresh;
    float rel_thresh;
    float log_floor;
    float log_alpha;
};

kernel void mtl_qkvr_post(
    device float* Q [[buffer(0)]],
    device float* K [[buffer(1)]],
    device float* V [[buffer(2)]],
    device float* R [[buffer(3)]],
    const device float* q_clip [[buffer(4)]],
    const device float* rel_clip [[buffer(5)]],
    const device int* d_pos [[buffer(6)]],
    constant QkvrPostParams& p [[buffer(7)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_threadgroup]]
) {
    int h = int(tgid);
    float tau = 1.0f;
    if (!p.is_swa) {
        float ratio = fmax(1.0f, (float(*d_pos) + 1.0f) / p.log_floor);
        tau = 1.0f + p.log_alpha * log(ratio);
    }
    if (h < p.n_head) {
        device float* qh = Q + ulong(h) * ulong(p.dh);
        const device float* qch = q_clip + ulong(h) * ulong(p.dh);
        float ss = 0.0f;
        for (int d = int(lane); d < p.dh; d += 32) {
            float v = qh[d] * qch[d];
            qh[d] = v;
            ss = fma(v, v, ss);
        }
        float fac = fmin(1.0f, p.qk_thresh / (sqrt(simd_sum(ss)) + 1e-6f)) * tau;
        for (int d = int(lane); d < p.dh; d += 32) qh[d] *= fac;

        device float* rh = R + ulong(h) * ulong(p.d_rel);
        const device float* rch = rel_clip + ulong(h) * ulong(p.d_rel);
        float rv = (int(lane) < p.d_rel) ? (rh[lane] * rch[lane]) : 0.0f;
        float rfac = fmin(1.0f, p.rel_thresh / (sqrt(simd_sum(rv * rv)) + 1e-6f)) * tau;
        if (int(lane) < p.d_rel) rh[lane] = rv * rfac;
    } else if (h < p.n_head + p.n_head_kv) {
        int kh_idx = h - p.n_head;
        device float* kh = K + ulong(kh_idx) * ulong(p.dh);
        float kss = 0.0f;
        for (int d = int(lane); d < p.dh; d += 32) { float v = kh[d]; kss = fma(v, v, kss); }
        float kfac = fmin(1.0f, p.qk_thresh / (sqrt(simd_sum(kss)) + 1e-6f));
        for (int d = int(lane); d < p.dh; d += 32) kh[d] *= kfac;

        device float* vh = V + ulong(kh_idx) * ulong(p.dh);
        float vss = 0.0f;
        for (int d = int(lane); d < p.dh; d += 32) { float v = vh[d]; vss = fma(v, v, vss); }
        float vinv = rsqrt(simd_sum(vss) / float(p.dh) + 1e-6f);
        for (int d = int(lane); d < p.dh; d += 32) vh[d] *= vinv;
    }
}

struct KvStoreF16Params { int max_ctx; int n_head_kv; int dh; int is_swa; };

kernel void mtl_kv_store_f16(
    const device float* K [[buffer(0)]],
    const device float* V [[buffer(1)]],
    device half* kc [[buffer(2)]],
    device half* vc [[buffer(3)]],
    const device int* d_pos [[buffer(4)]],
    constant KvStoreF16Params& p [[buffer(5)]],
    uint gid [[thread_position_in_grid]]
) {
    int total = p.n_head_kv * p.dh;
    if (int(gid) >= total) return;
    int h = int(gid) / p.dh;
    int d = int(gid) % p.dh;
    int pos = *d_pos;
    int slot = p.is_swa ? (pos % p.max_ctx) : pos;
    ulong off = (ulong(h) * ulong(p.max_ctx) + ulong(slot)) * ulong(p.dh) + ulong(d);
    kc[off] = half(K[gid]);
    vc[off] = half(V[gid]);
}

struct KvConvStoreParams {
    int B;
    int n_users;
    int K_len;
    int is_swa;
    int n_head;
    int n_head_kv;
    int dh;
    int d_rel;
    int max_ctx;
    int has_dyn;
    int has_snap;
    int is_q8kv;
    int is_multi;
    float qk_thresh;
    float rel_thresh;
    float log_floor;
    float log_alpha;
};

kernel void mtl_kv_conv_qkvr_store_uni(
    device float* Q [[buffer(0)]],
    const device float* K_raw [[buffer(1)]],
    const device float* V_raw [[buffer(2)]],
    device float* R [[buffer(3)]],
    const device float* k_conv_w [[buffer(4)]],
    const device float* v_conv_w [[buffer(5)]],
    const device float* k_dyn [[buffer(6)]],
    const device float* v_dyn [[buffer(7)]],
    device float* k_hist [[buffer(8)]],
    device float* v_hist [[buffer(9)]],
    device float* k_snap [[buffer(10)]],
    device float* v_snap [[buffer(11)]],
    const device float* q_clip [[buffer(12)]],
    const device float* rel_clip [[buffer(13)]],
    device uchar* k_cache [[buffer(14)]],
    device uchar* v_cache [[buffer(15)]],
    device half* k_scale [[buffer(16)]],
    device half* v_scale [[buffer(17)]],
    const device int* d_pos0 [[buffer(18)]],
    const device int* d_seq_ids [[buffer(19)]],
    constant KvConvStoreParams& p [[buffer(20)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_threadgroup]]
) {
    int bid = int(tgid);
    int q_dim = p.n_head * p.dh;
    int kv_dim = p.n_head_kv * p.dh;
    int r_dim = p.n_head * p.d_rel;
    int dyn_dim = p.n_head_kv * 4;
    int total_q = p.n_head * p.B;

    if (bid < total_q) {
        int h = bid / p.B;
        int t = bid % p.B;
        int pos = p.is_multi ? d_pos0[t] : ((*d_pos0) + t);
        float tau = 1.0f;
        if (!p.is_swa) {
            float ratio = fmax(1.0f, (float(pos) + 1.0f) / p.log_floor);
            tau = 1.0f + p.log_alpha * log(ratio);
        }
        const device float* qch = q_clip + ulong(h) * ulong(p.dh);
        device float* qh = Q + ulong(t) * ulong(q_dim) + ulong(h) * ulong(p.dh);
        float q0 = qh[lane] * qch[lane];
        float q1 = qh[lane + 32] * qch[lane + 32];
        float q2 = qh[lane + 64] * qch[lane + 64];
        float q3 = qh[lane + 96] * qch[lane + 96];
        float ss = simd_sum(q0 * q0 + q1 * q1 + q2 * q2 + q3 * q3);
        float fac = fmin(1.0f, p.qk_thresh / (sqrt(ss) + 1e-6f)) * tau;
        qh[lane] = q0 * fac;
        qh[lane + 32] = q1 * fac;
        qh[lane + 64] = q2 * fac;
        qh[lane + 96] = q3 * fac;

        device float* rh = R + ulong(t) * ulong(r_dim) + ulong(h) * ulong(p.d_rel);
        const device float* rch = rel_clip + ulong(h) * ulong(p.d_rel);
        float rv = (int(lane) < p.d_rel) ? (rh[lane] * rch[lane]) : 0.0f;
        float rfac = fmin(1.0f, p.rel_thresh / (sqrt(simd_sum(rv * rv)) + 1e-6f)) * tau;
        if (int(lane) < p.d_rel) rh[lane] = rv * rfac;
    } else {
        int kv_bid = bid - total_q;
        int u = p.is_multi ? (kv_bid / p.n_head_kv) : 0;
        int kh_idx = p.is_multi ? (kv_bid % p.n_head_kv) : kv_bid;
        int n_steps = p.is_multi ? p.K_len : p.B;
        int t_base = p.is_multi ? (u * p.K_len) : 0;
        int seq = p.is_multi ? d_seq_ids[t_base] : 0;
        ulong kv3 = ulong(kv_dim) * 3ul;
        device float* kh_base = k_hist + ulong(seq) * kv3;
        device float* vh_base = v_hist + ulong(seq) * kv3;

        float sc = p.has_dyn ? rsqrt(9.0f) : rsqrt(5.0f);
        float kh0[4], kh1[4], kh2[4], vh0[4], vh1[4], vh2[4];
        for (int q = 0; q < 4; ++q) {
            int c = kh_idx * p.dh + int(lane) + q * 32;
            kh0[q] = kh_base[c * 3 + 0]; kh1[q] = kh_base[c * 3 + 1]; kh2[q] = kh_base[c * 3 + 2];
            vh0[q] = vh_base[c * 3 + 0]; vh1[q] = vh_base[c * 3 + 1]; vh2[q] = vh_base[c * 3 + 2];
        }

        for (int step = 0; step < n_steps; ++step) {
            int t = t_base + step;
            int pos = p.is_multi ? d_pos0[t] : ((*d_pos0) + t);
            int slot = p.is_swa ? (pos % p.max_ctx) : pos;
            float kd0 = 0, kd1 = 0, kd2 = 0, kd3 = 0;
            float vd0 = 0, vd1 = 0, vd2 = 0, vd3 = 0;
            if (p.has_dyn) {
                const device float* dk = k_dyn + ulong(t) * ulong(dyn_dim) + ulong(kh_idx) * 4ul;
                const device float* dv = v_dyn + ulong(t) * ulong(dyn_dim) + ulong(kh_idx) * 4ul;
                kd0 = dk[0]; kd1 = dk[1]; kd2 = dk[2]; kd3 = dk[3];
                vd0 = dv[0]; vd1 = dv[1]; vd2 = dv[2]; vd3 = dv[3];
            }
            float kv_v[4], vv_v[4];
            float kss = 0.0f, vss = 0.0f;
            for (int q = 0; q < 4; ++q) {
                int c = kh_idx * p.dh + int(lane) + q * 32;
                float kx = K_raw[ulong(t) * ulong(kv_dim) + ulong(c)];
                const device float* kwc = k_conv_w + ulong(c) * 4ul;
                float kacc = kwc[0] * kh0[q] + kwc[1] * kh1[q] + kwc[2] * kh2[q] + kwc[3] * kx;
                if (p.has_dyn) kacc += kd0 * kx + kd1 * kh2[q] + kd2 * kh1[q] + kd3 * kh0[q];
                kh0[q] = kh1[q]; kh1[q] = kh2[q]; kh2[q] = kx;
                float kout = (kx + kacc) * sc;
                kv_v[q] = kout;
                kss = fma(kout, kout, kss);

                float vx = V_raw[ulong(t) * ulong(kv_dim) + ulong(c)];
                const device float* vwc = v_conv_w + ulong(c) * 4ul;
                float vacc = vwc[0] * vh0[q] + vwc[1] * vh1[q] + vwc[2] * vh2[q] + vwc[3] * vx;
                if (p.has_dyn) vacc += vd0 * vx + vd1 * vh2[q] + vd2 * vh1[q] + vd3 * vh0[q];
                vh0[q] = vh1[q]; vh1[q] = vh2[q]; vh2[q] = vx;
                float vout = (vx + vacc) * sc;
                vv_v[q] = vout;
                vss = fma(vout, vout, vss);

                if (p.has_snap) {
                    device float* ks = k_snap + ulong(t) * kv3 + ulong(c) * 3ul;
                    ks[0] = kh0[q]; ks[1] = kh1[q]; ks[2] = kh2[q];
                    device float* vs = v_snap + ulong(t) * kv3 + ulong(c) * 3ul;
                    vs[0] = vh0[q]; vs[1] = vh1[q]; vs[2] = vh2[q];
                }
            }
            float kfac = fmin(1.0f, p.qk_thresh / (sqrt(simd_sum(kss)) + 1e-6f));
            float vinv = rsqrt(simd_sum(vss) / float(p.dh) + 1e-6f);
            ulong slot_idx = (ulong(seq) * ulong(p.n_head_kv) + ulong(kh_idx)) * ulong(p.max_ctx) + ulong(slot);
            if (p.is_q8kv) {
                device char* kcd = reinterpret_cast<device char*>(k_cache) + slot_idx * ulong(p.dh);
                device char* vcd = reinterpret_cast<device char*>(v_cache) + slot_idx * ulong(p.dh);
                q8kv_quantize_store_128(kv_v[0] * kfac, kv_v[1] * kfac, kv_v[2] * kfac, kv_v[3] * kfac, lane, kcd, k_scale + slot_idx);
                q8kv_quantize_store_128(vv_v[0] * vinv, vv_v[1] * vinv, vv_v[2] * vinv, vv_v[3] * vinv, lane, vcd, v_scale + slot_idx);
            } else {
                device half* kch = reinterpret_cast<device half*>(k_cache) + slot_idx * ulong(p.dh);
                device half* vch = reinterpret_cast<device half*>(v_cache) + slot_idx * ulong(p.dh);
                for (int q = 0; q < 4; ++q) {
                    int d = int(lane) + q * 32;
                    kch[d] = half(kv_v[q] * kfac);
                    vch[d] = half(vv_v[q] * vinv);
                }
            }
        }
        for (int q = 0; q < 4; ++q) {
            int c = kh_idx * p.dh + int(lane) + q * 32;
            kh_base[c * 3 + 0] = kh0[q]; kh_base[c * 3 + 1] = kh1[q]; kh_base[c * 3 + 2] = kh2[q];
            vh_base[c * 3 + 0] = vh0[q]; vh_base[c * 3 + 1] = vh1[q]; vh_base[c * 3 + 2] = vh2[q];
        }
    }
}

kernel void mtl_kv_conv_qkvr_store_par(
    device float* Q [[buffer(0)]],
    const device float* K_raw [[buffer(1)]],
    const device float* V_raw [[buffer(2)]],
    device float* R [[buffer(3)]],
    const device float* k_conv_w [[buffer(4)]],
    const device float* v_conv_w [[buffer(5)]],
    const device float* k_dyn [[buffer(6)]],
    const device float* v_dyn [[buffer(7)]],
    const device float* k_hist [[buffer(8)]],
    const device float* v_hist [[buffer(9)]],
    device float* k_snap [[buffer(10)]],
    device float* v_snap [[buffer(11)]],
    const device float* q_clip [[buffer(12)]],
    const device float* rel_clip [[buffer(13)]],
    device uchar* k_cache [[buffer(14)]],
    device uchar* v_cache [[buffer(15)]],
    device half* k_scale [[buffer(16)]],
    device half* v_scale [[buffer(17)]],
    const device int* d_pos0 [[buffer(18)]],
    const device int* d_seq_ids [[buffer(19)]],
    constant KvConvStoreParams& p [[buffer(20)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_threadgroup]]
) {
    int bid = int(tgid);
    int q_dim = p.n_head * p.dh;
    int kv_dim = p.n_head_kv * p.dh;
    int r_dim = p.n_head * p.d_rel;
    int dyn_dim = p.n_head_kv * 4;
    int total_q = p.n_head * p.B;

    if (bid < total_q) {
        int h = bid / p.B;
        int t = bid % p.B;
        int pos = (*d_pos0) + t;
        float tau = 1.0f;
        if (!p.is_swa) {
            float ratio = fmax(1.0f, (float(pos) + 1.0f) / p.log_floor);
            tau = 1.0f + p.log_alpha * log(ratio);
        }
        const device float* qch = q_clip + ulong(h) * ulong(p.dh);
        device float* qh = Q + ulong(t) * ulong(q_dim) + ulong(h) * ulong(p.dh);
        float q0 = qh[lane] * qch[lane];
        float q1 = qh[lane + 32] * qch[lane + 32];
        float q2 = qh[lane + 64] * qch[lane + 64];
        float q3 = qh[lane + 96] * qch[lane + 96];
        float ss = simd_sum(q0 * q0 + q1 * q1 + q2 * q2 + q3 * q3);
        float fac = fmin(1.0f, p.qk_thresh / (sqrt(ss) + 1e-6f)) * tau;
        qh[lane] = q0 * fac;
        qh[lane + 32] = q1 * fac;
        qh[lane + 64] = q2 * fac;
        qh[lane + 96] = q3 * fac;

        device float* rh = R + ulong(t) * ulong(r_dim) + ulong(h) * ulong(p.d_rel);
        const device float* rch = rel_clip + ulong(h) * ulong(p.d_rel);
        float rv = (int(lane) < p.d_rel) ? (rh[lane] * rch[lane]) : 0.0f;
        float rfac = fmin(1.0f, p.rel_thresh / (sqrt(simd_sum(rv * rv)) + 1e-6f)) * tau;
        if (int(lane) < p.d_rel) rh[lane] = rv * rfac;
    } else {
        int kv_bid = bid - total_q;
        int kh_idx = kv_bid / p.B;
        int t = kv_bid % p.B;
        int pos = (*d_pos0) + t;
        int slot = p.is_swa ? (pos % p.max_ctx) : pos;
        float sc = p.has_dyn ? rsqrt(9.0f) : rsqrt(5.0f);
        float kd0 = 0, kd1 = 0, kd2 = 0, kd3 = 0;
        float vd0 = 0, vd1 = 0, vd2 = 0, vd3 = 0;
        if (p.has_dyn) {
            const device float* dk = k_dyn + ulong(t) * ulong(dyn_dim) + ulong(kh_idx) * 4ul;
            const device float* dv = v_dyn + ulong(t) * ulong(dyn_dim) + ulong(kh_idx) * 4ul;
            kd0 = dk[0]; kd1 = dk[1]; kd2 = dk[2]; kd3 = dk[3];
            vd0 = dv[0]; vd1 = dv[1]; vd2 = dv[2]; vd3 = dv[3];
        }
        ulong kvd = ulong(kv_dim);
        ulong kv3 = kvd * 3ul;
        float kv_v[4], vv_v[4];
        float kss = 0.0f, vss = 0.0f;
        for (int q = 0; q < 4; ++q) {
            int c = kh_idx * p.dh + int(lane) + q * 32;
            const device float* khc = k_hist + ulong(c) * 3ul;
            const device float* vhc = v_hist + ulong(c) * 3ul;
            float kx = K_raw[ulong(t) * kvd + ulong(c)];
            float kh2 = (t >= 1) ? K_raw[ulong(t - 1) * kvd + ulong(c)] : khc[2];
            float kh1 = (t >= 2) ? K_raw[ulong(t - 2) * kvd + ulong(c)] : khc[t + 1];
            float kh0 = (t >= 3) ? K_raw[ulong(t - 3) * kvd + ulong(c)] : khc[t];
            const device float* kwc = k_conv_w + ulong(c) * 4ul;
            float kacc = kwc[0] * kh0 + kwc[1] * kh1 + kwc[2] * kh2 + kwc[3] * kx;
            if (p.has_dyn) kacc += kd0 * kx + kd1 * kh2 + kd2 * kh1 + kd3 * kh0;
            float kout = (kx + kacc) * sc;
            kv_v[q] = kout;
            kss = fma(kout, kout, kss);

            float vx = V_raw[ulong(t) * kvd + ulong(c)];
            float vh2 = (t >= 1) ? V_raw[ulong(t - 1) * kvd + ulong(c)] : vhc[2];
            float vh1 = (t >= 2) ? V_raw[ulong(t - 2) * kvd + ulong(c)] : vhc[t + 1];
            float vh0 = (t >= 3) ? V_raw[ulong(t - 3) * kvd + ulong(c)] : vhc[t];
            const device float* vwc = v_conv_w + ulong(c) * 4ul;
            float vacc = vwc[0] * vh0 + vwc[1] * vh1 + vwc[2] * vh2 + vwc[3] * vx;
            if (p.has_dyn) vacc += vd0 * vx + vd1 * vh2 + vd2 * vh1 + vd3 * vh0;
            float vout = (vx + vacc) * sc;
            vv_v[q] = vout;
            vss = fma(vout, vout, vss);

            if (p.has_snap) {
                device float* ks = k_snap + ulong(t) * kv3 + ulong(c) * 3ul;
                ks[0] = kh1; ks[1] = kh2; ks[2] = kx;
                device float* vs = v_snap + ulong(t) * kv3 + ulong(c) * 3ul;
                vs[0] = vh1; vs[1] = vh2; vs[2] = vx;
            }
        }
        float kfac = fmin(1.0f, p.qk_thresh / (sqrt(simd_sum(kss)) + 1e-6f));
        float vinv = rsqrt(simd_sum(vss) / float(p.dh) + 1e-6f);
        ulong slot_idx = ulong(kh_idx) * ulong(p.max_ctx) + ulong(slot);
        if (p.is_q8kv) {
            device char* kcd = reinterpret_cast<device char*>(k_cache) + slot_idx * ulong(p.dh);
            device char* vcd = reinterpret_cast<device char*>(v_cache) + slot_idx * ulong(p.dh);
            q8kv_quantize_store_128(kv_v[0] * kfac, kv_v[1] * kfac, kv_v[2] * kfac, kv_v[3] * kfac, lane, kcd, k_scale + slot_idx);
            q8kv_quantize_store_128(vv_v[0] * vinv, vv_v[1] * vinv, vv_v[2] * vinv, vv_v[3] * vinv, lane, vcd, v_scale + slot_idx);
        } else {
            device half* kch = reinterpret_cast<device half*>(k_cache) + slot_idx * ulong(p.dh);
            device half* vch = reinterpret_cast<device half*>(v_cache) + slot_idx * ulong(p.dh);
            for (int q = 0; q < 4; ++q) {
                int d = int(lane) + q * 32;
                kch[d] = half(kv_v[q] * kfac);
                vch[d] = half(vv_v[q] * vinv);
            }
        }
    }
}

kernel void mtl_kv_conv_hist_update(
    const device float* K_raw [[buffer(0)]],
    const device float* V_raw [[buffer(1)]],
    device float* k_hist [[buffer(2)]],
    device float* v_hist [[buffer(3)]],
    constant KvConvStoreParams& p [[buffer(4)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_threadgroup]]
) {
    int kh_idx = int(tgid);
    if (kh_idx >= p.n_head_kv) return;
    ulong kvd = ulong(p.n_head_kv * p.dh);
    int B = p.B;
    for (int q = 0; q < 4; ++q) {
        int c = kh_idx * p.dh + int(lane) + q * 32;
        device float* khc = k_hist + ulong(c) * 3ul;
        device float* vhc = v_hist + ulong(c) * 3ul;
        float kn0 = (B >= 3) ? K_raw[ulong(B - 3) * kvd + ulong(c)] : khc[B];
        float kn1 = (B >= 2) ? K_raw[ulong(B - 2) * kvd + ulong(c)] : khc[B + 1];
        float kn2 = (B >= 1) ? K_raw[ulong(B - 1) * kvd + ulong(c)] : khc[2];
        khc[0] = kn0; khc[1] = kn1; khc[2] = kn2;
        float vn0 = (B >= 3) ? V_raw[ulong(B - 3) * kvd + ulong(c)] : vhc[B];
        float vn1 = (B >= 2) ? V_raw[ulong(B - 2) * kvd + ulong(c)] : vhc[B + 1];
        float vn2 = (B >= 1) ? V_raw[ulong(B - 1) * kvd + ulong(c)] : vhc[2];
        vhc[0] = vn0; vhc[1] = vn1; vhc[2] = vn2;
    }
}

struct AttnUniParams {
    int n_head;
    int n_head_kv;
    int dh;
    int d_rel;
    int rel_extent;
    int swa_window;
    int is_swa;
    int max_ctx;
    int B;
    int has_gate;
    int is_q8kv;
    int out_q8;
    int is_multi;
};

kernel void mtl_attn_uni(
    const device float* Q [[buffer(0)]],
    const device float* R [[buffer(1)]],
    const device float* sinks [[buffer(2)]],
    const device float* rel_bias [[buffer(3)]],
    const device uchar* k_cache [[buffer(4)]],
    const device uchar* v_cache [[buffer(5)]],
    const device half* k_scale [[buffer(6)]],
    const device half* v_scale [[buffer(7)]],
    const device float* gate [[buffer(8)]],
    const device int* d_pos0 [[buffer(9)]],
    const device int* d_seq_ids [[buffer(10)]],
    device uchar* out_buf [[buffer(11)]],
    constant AttnUniParams& p [[buffer(12)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint2 tg_sz_v [[threads_per_threadgroup]]
) {
    uint tg_sz = tg_sz_v.x;
    int h = int(tgid.x);
    int bt = int(tgid.y);
    if (h >= p.n_head || bt >= p.B) return;
    int kv_h = h / (p.n_head / p.n_head_kv);
    uint wid = tid >> 5;
    uint lane = tid & 31u;
    uint nw = tg_sz >> 5;
    int q_dim = p.n_head * p.dh;
    int r_dim = p.n_head * p.d_rel;

    threadgroup float qs[128];
    threadgroup float rs[16];
    float q_scale = rsqrt(float(p.dh));
    for (int d = int(tid); d < p.dh; d += int(tg_sz)) {
        qs[d] = Q[ulong(bt) * ulong(q_dim) + ulong(h) * ulong(p.dh) + ulong(d)] * q_scale;
    }
    if (int(tid) < p.d_rel) {
        rs[tid] = R[ulong(bt) * ulong(r_dim) + ulong(h) * ulong(p.d_rel) + ulong(tid)];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    int pos = p.is_multi ? d_pos0[bt] : ((*d_pos0) + bt);
    int seq = p.is_multi ? d_seq_ids[bt] : 0;
    int t_start = p.is_swa ? max(0, pos - p.swa_window + 1) : 0;
    int t_end = pos + 1;
    float sink_h = sinks[ulong(bt) * ulong(p.n_head) + ulong(h)];
    ulong head_slot_base = (ulong(seq) * ulong(p.n_head_kv) + ulong(kv_h)) * ulong(p.max_ctx);

    float m = (wid == 0) ? 0.0f : -1e30f;
    float l = (wid == 0) ? 1.0f : 0.0f;
    float o0 = 0.0f, o1 = 0.0f, o2 = 0.0f, o3 = 0.0f;
    int d0 = int(lane), d1 = int(lane) + 32, d2 = int(lane) + 64, d3 = int(lane) + 96;
    float q0 = qs[d0], q1 = qs[d1], q2 = qs[d2], q3 = qs[d3];

    for (int t = t_start + int(wid); t < t_end; t += int(nw)) {
        int kv_slot = p.is_swa ? (t % p.max_ctx) : t;
        ulong sidx = head_slot_base + ulong(kv_slot);
        float dot, v0, v1, v2, v3;
        if (p.is_q8kv) {
            float ks = float(k_scale[sidx]);
            float vs = float(v_scale[sidx]);
            const device char* kt = reinterpret_cast<const device char*>(k_cache) + sidx * ulong(p.dh);
            const device char* vt = reinterpret_cast<const device char*>(v_cache) + sidx * ulong(p.dh);
            dot = (q0 * float(kt[d0]) + q1 * float(kt[d1]) + q2 * float(kt[d2]) + q3 * float(kt[d3])) * ks;
            v0 = float(vt[d0]) * vs;
            v1 = float(vt[d1]) * vs;
            v2 = float(vt[d2]) * vs;
            v3 = float(vt[d3]) * vs;
        } else {
            const device half* kt = reinterpret_cast<const device half*>(k_cache) + sidx * ulong(p.dh);
            const device half* vt = reinterpret_cast<const device half*>(v_cache) + sidx * ulong(p.dh);
            dot = q0 * float(kt[d0]) + q1 * float(kt[d1]) + q2 * float(kt[d2]) + q3 * float(kt[d3]);
            v0 = float(vt[d0]);
            v1 = float(vt[d1]);
            v2 = float(vt[d2]);
            v3 = float(vt[d3]);
        }
        float score = simd_sum(dot);
        int dist = pos - t;
        float rbias = 0.0f;
        if (dist < p.rel_extent) {
            const device float* rb = rel_bias + ulong(dist) * ulong(p.d_rel);
            float rp = (int(lane) < p.d_rel) ? (rb[lane] * rs[lane]) : 0.0f;
            rbias = simd_sum(rp);
        }
        score += rbias - sink_h;

        float m_new = fmax(m, score);
        float alpha = exp(m - m_new);
        float prob = exp(score - m_new);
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
            float sc = exp(sm_m[w] - gm);
            gl += sm_l[w] * sc;
            go0 = fma(sm_o[w][d0], sc, go0);
            go1 = fma(sm_o[w][d1], sc, go1);
            go2 = fma(sm_o[w][d2], sc, go2);
            go3 = fma(sm_o[w][d3], sc, go3);
        }
        float inv_l = 1.0f / gl;
        float r0 = go0 * inv_l, r1 = go1 * inv_l, r2 = go2 * inv_l, r3 = go3 * inv_l;
        if (p.has_gate) {
            const device float* gh = gate + ulong(bt) * ulong(q_dim) + ulong(h) * ulong(p.dh);
            r0 /= (1.0f + exp(-gh[d0]));
            r1 /= (1.0f + exp(-gh[d1]));
            r2 /= (1.0f + exp(-gh[d2]));
            r3 /= (1.0f + exp(-gh[d3]));
        }
        if (p.out_q8 == 2) {
            device half* oh = reinterpret_cast<device half*>(out_buf) + ulong(bt) * ulong(q_dim) + ulong(h) * ulong(p.dh);
            oh[d0] = half(r0); oh[d1] = half(r1); oh[d2] = half(r2); oh[d3] = half(r3);
        } else if (p.out_q8) {
            int nblk = q_dim >> 5;
            device q8_1_blk* dst = reinterpret_cast<device q8_1_blk*>(out_buf) + ulong(bt) * ulong(nblk) + ulong(h) * 4ul;
            store_q8_1_from_simd(r0, lane, dst + 0);
            store_q8_1_from_simd(r1, lane, dst + 1);
            store_q8_1_from_simd(r2, lane, dst + 2);
            store_q8_1_from_simd(r3, lane, dst + 3);
        } else {
            device float* oh = reinterpret_cast<device float*>(out_buf) + ulong(bt) * ulong(q_dim) + ulong(h) * ulong(p.dh);
            oh[d0] = r0; oh[d1] = r1; oh[d2] = r2; oh[d3] = r3;
        }
    }
}

kernel void mtl_attn_prefill4(
    const device float* Q [[buffer(0)]],
    const device float* R [[buffer(1)]],
    const device float* sinks [[buffer(2)]],
    const device float* rel_bias [[buffer(3)]],
    const device uchar* k_cache [[buffer(4)]],
    const device uchar* v_cache [[buffer(5)]],
    const device half* k_scale [[buffer(6)]],
    const device half* v_scale [[buffer(7)]],
    const device float* gate [[buffer(8)]],
    const device int* d_pos0 [[buffer(9)]],
    const device int* d_seq_ids [[buffer(10)]],
    device uchar* out_buf [[buffer(11)]],
    constant AttnUniParams& p [[buffer(12)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    int h = int(tgid.x);
    int bt0 = int(tgid.y) * 4;
    if (h >= p.n_head || bt0 >= p.B) return;
    int nt = min(4, p.B - bt0);
    int kv_h = h / (p.n_head / p.n_head_kv);
    uint wid = tid >> 5;
    uint lane = tid & 31u;
    int q_dim = p.n_head * p.dh;
    int r_dim = p.n_head * p.d_rel;
    float q_scale = rsqrt(float(p.dh));

    int pos0 = *d_pos0;
    int p0 = pos0 + bt0;
    int p_last = pos0 + bt0 + nt - 1;
    int t_start = p.is_swa ? max(0, p0 - p.swa_window + 1) : 0;
    int t_end = p_last + 1;
    ulong head_slot_base = ulong(kv_h) * ulong(p.max_ctx);

    int bt1 = bt0 + min(1, nt - 1);
    int bt2 = bt0 + min(2, nt - 1);
    int bt3 = bt0 + min(3, nt - 1);
    float4 qv0 = reinterpret_cast<const device float4*>(Q + ulong(bt0) * ulong(q_dim) + ulong(h) * 128ul)[lane] * q_scale;
    float4 qv1 = reinterpret_cast<const device float4*>(Q + ulong(bt1) * ulong(q_dim) + ulong(h) * 128ul)[lane] * q_scale;
    float4 qv2 = reinterpret_cast<const device float4*>(Q + ulong(bt2) * ulong(q_dim) + ulong(h) * 128ul)[lane] * q_scale;
    float4 qv3 = reinterpret_cast<const device float4*>(Q + ulong(bt3) * ulong(q_dim) + ulong(h) * 128ul)[lane] * q_scale;

    float rr0 = (int(lane) < p.d_rel) ? R[ulong(bt0) * ulong(r_dim) + ulong(h) * ulong(p.d_rel) + ulong(lane)] : 0.0f;
    float rr1 = (int(lane) < p.d_rel) ? R[ulong(bt1) * ulong(r_dim) + ulong(h) * ulong(p.d_rel) + ulong(lane)] : 0.0f;
    float rr2 = (int(lane) < p.d_rel) ? R[ulong(bt2) * ulong(r_dim) + ulong(h) * ulong(p.d_rel) + ulong(lane)] : 0.0f;
    float rr3 = (int(lane) < p.d_rel) ? R[ulong(bt3) * ulong(r_dim) + ulong(h) * ulong(p.d_rel) + ulong(lane)] : 0.0f;

    float sk0 = sinks[ulong(bt0) * ulong(p.n_head) + ulong(h)];
    float sk1 = sinks[ulong(bt1) * ulong(p.n_head) + ulong(h)];
    float sk2 = sinks[ulong(bt2) * ulong(p.n_head) + ulong(h)];
    float sk3 = sinks[ulong(bt3) * ulong(p.n_head) + ulong(h)];

    float m0 = (wid == 0) ? 0.0f : -1e30f, l0 = (wid == 0) ? 1.0f : 0.0f;
    float m1 = (wid == 0) ? 0.0f : -1e30f, l1 = (wid == 0) ? 1.0f : 0.0f;
    float m2 = (wid == 0) ? 0.0f : -1e30f, l2 = (wid == 0) ? 1.0f : 0.0f;
    float m3 = (wid == 0) ? 0.0f : -1e30f, l3 = (wid == 0) ? 1.0f : 0.0f;
    float4 o0(0.0f), o1(0.0f), o2(0.0f), o3(0.0f);

    if (p.is_q8kv) {
        const device char4* kc4 = reinterpret_cast<const device char4*>(k_cache) + head_slot_base * 32ul;
        const device char4* vc4 = reinterpret_cast<const device char4*>(v_cache) + head_slot_base * 32ul;
        const device half* ks_base = k_scale + head_slot_base;
        const device half* vs_base = v_scale + head_slot_base;
        for (int t = t_start + int(wid); t < t_end; t += 4) {
            int kv_slot = p.is_swa ? (t % p.max_ctx) : t;
            float ks = float(ks_base[kv_slot]);
            float vs = float(vs_base[kv_slot]);
            float4 kv = float4(kc4[ulong(kv_slot) * 32ul + ulong(lane)]) * ks;
            float4 vv = float4(vc4[ulong(kv_slot) * 32ul + ulong(lane)]) * vs;

            int d0 = p0 - t;
            if (d0 >= 0 && (!p.is_swa || d0 < p.swa_window)) {
                float rp = (d0 < p.rel_extent && int(lane) < p.d_rel) ? (rel_bias[ulong(d0) * ulong(p.d_rel) + ulong(lane)] * rr0) : 0.0f;
                float s = simd_sum(dot(qv0, kv) + rp) - sk0;
                float mn = fmax(m0, s); float a = exp(m0 - mn); float pr = exp(s - mn);
                l0 = l0 * a + pr; m0 = mn; o0 = fma(pr, vv, o0 * a);
            }
            if (nt > 1) {
                int d1 = p0 + 1 - t;
                if (d1 >= 0 && (!p.is_swa || d1 < p.swa_window)) {
                    float rp = (d1 < p.rel_extent && int(lane) < p.d_rel) ? (rel_bias[ulong(d1) * ulong(p.d_rel) + ulong(lane)] * rr1) : 0.0f;
                    float s = simd_sum(dot(qv1, kv) + rp) - sk1;
                    float mn = fmax(m1, s); float a = exp(m1 - mn); float pr = exp(s - mn);
                    l1 = l1 * a + pr; m1 = mn; o1 = fma(pr, vv, o1 * a);
                }
            }
            if (nt > 2) {
                int d2 = p0 + 2 - t;
                if (d2 >= 0 && (!p.is_swa || d2 < p.swa_window)) {
                    float rp = (d2 < p.rel_extent && int(lane) < p.d_rel) ? (rel_bias[ulong(d2) * ulong(p.d_rel) + ulong(lane)] * rr2) : 0.0f;
                    float s = simd_sum(dot(qv2, kv) + rp) - sk2;
                    float mn = fmax(m2, s); float a = exp(m2 - mn); float pr = exp(s - mn);
                    l2 = l2 * a + pr; m2 = mn; o2 = fma(pr, vv, o2 * a);
                }
            }
            if (nt > 3) {
                int d3 = p0 + 3 - t;
                if (d3 >= 0 && (!p.is_swa || d3 < p.swa_window)) {
                    float rp = (d3 < p.rel_extent && int(lane) < p.d_rel) ? (rel_bias[ulong(d3) * ulong(p.d_rel) + ulong(lane)] * rr3) : 0.0f;
                    float s = simd_sum(dot(qv3, kv) + rp) - sk3;
                    float mn = fmax(m3, s); float a = exp(m3 - mn); float pr = exp(s - mn);
                    l3 = l3 * a + pr; m3 = mn; o3 = fma(pr, vv, o3 * a);
                }
            }
        }
    } else {
        const device half4* kc4 = reinterpret_cast<const device half4*>(k_cache) + head_slot_base * 32ul;
        const device half4* vc4 = reinterpret_cast<const device half4*>(v_cache) + head_slot_base * 32ul;
        for (int t = t_start + int(wid); t < t_end; t += 4) {
            int kv_slot = p.is_swa ? (t % p.max_ctx) : t;
            float4 kv = float4(kc4[ulong(kv_slot) * 32ul + ulong(lane)]);
            float4 vv = float4(vc4[ulong(kv_slot) * 32ul + ulong(lane)]);

            int d0 = p0 - t;
            if (d0 >= 0 && (!p.is_swa || d0 < p.swa_window)) {
                float rp = (d0 < p.rel_extent && int(lane) < p.d_rel) ? (rel_bias[ulong(d0) * ulong(p.d_rel) + ulong(lane)] * rr0) : 0.0f;
                float s = simd_sum(dot(qv0, kv) + rp) - sk0;
                float mn = fmax(m0, s); float a = exp(m0 - mn); float pr = exp(s - mn);
                l0 = l0 * a + pr; m0 = mn; o0 = fma(pr, vv, o0 * a);
            }
            if (nt > 1) {
                int d1 = p0 + 1 - t;
                if (d1 >= 0 && (!p.is_swa || d1 < p.swa_window)) {
                    float rp = (d1 < p.rel_extent && int(lane) < p.d_rel) ? (rel_bias[ulong(d1) * ulong(p.d_rel) + ulong(lane)] * rr1) : 0.0f;
                    float s = simd_sum(dot(qv1, kv) + rp) - sk1;
                    float mn = fmax(m1, s); float a = exp(m1 - mn); float pr = exp(s - mn);
                    l1 = l1 * a + pr; m1 = mn; o1 = fma(pr, vv, o1 * a);
                }
            }
            if (nt > 2) {
                int d2 = p0 + 2 - t;
                if (d2 >= 0 && (!p.is_swa || d2 < p.swa_window)) {
                    float rp = (d2 < p.rel_extent && int(lane) < p.d_rel) ? (rel_bias[ulong(d2) * ulong(p.d_rel) + ulong(lane)] * rr2) : 0.0f;
                    float s = simd_sum(dot(qv2, kv) + rp) - sk2;
                    float mn = fmax(m2, s); float a = exp(m2 - mn); float pr = exp(s - mn);
                    l2 = l2 * a + pr; m2 = mn; o2 = fma(pr, vv, o2 * a);
                }
            }
            if (nt > 3) {
                int d3 = p0 + 3 - t;
                if (d3 >= 0 && (!p.is_swa || d3 < p.swa_window)) {
                    float rp = (d3 < p.rel_extent && int(lane) < p.d_rel) ? (rel_bias[ulong(d3) * ulong(p.d_rel) + ulong(lane)] * rr3) : 0.0f;
                    float s = simd_sum(dot(qv3, kv) + rp) - sk3;
                    float mn = fmax(m3, s); float a = exp(m3 - mn); float pr = exp(s - mn);
                    l3 = l3 * a + pr; m3 = mn; o3 = fma(pr, vv, o3 * a);
                }
            }
        }
    }

    threadgroup float sm_m[4][4];
    threadgroup float sm_l[4][4];
    threadgroup float sm_o[4][4][128];
    if (lane == 0) {
        sm_m[0][wid] = m0; sm_l[0][wid] = l0;
        sm_m[1][wid] = m1; sm_l[1][wid] = l1;
        sm_m[2][wid] = m2; sm_l[2][wid] = l2;
        sm_m[3][wid] = m3; sm_l[3][wid] = l3;
    }
    reinterpret_cast<threadgroup float4*>(sm_o[0][wid])[lane] = o0;
    reinterpret_cast<threadgroup float4*>(sm_o[1][wid])[lane] = o1;
    reinterpret_cast<threadgroup float4*>(sm_o[2][wid])[lane] = o2;
    reinterpret_cast<threadgroup float4*>(sm_o[3][wid])[lane] = o3;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    int q_idx = int(wid);
    if (q_idx < nt) {
        int bt = bt0 + q_idx;
        int d0 = int(lane), d1 = int(lane) + 32, d2 = int(lane) + 64, d3 = int(lane) + 96;
        float gm = fmax(fmax(sm_m[q_idx][0], sm_m[q_idx][1]), fmax(sm_m[q_idx][2], sm_m[q_idx][3]));
        float gl = 0.0f, go0 = 0.0f, go1 = 0.0f, go2 = 0.0f, go3 = 0.0f;
        for (int w = 0; w < 4; ++w) {
            float sc = exp(sm_m[q_idx][w] - gm);
            gl += sm_l[q_idx][w] * sc;
            go0 = fma(sm_o[q_idx][w][d0], sc, go0);
            go1 = fma(sm_o[q_idx][w][d1], sc, go1);
            go2 = fma(sm_o[q_idx][w][d2], sc, go2);
            go3 = fma(sm_o[q_idx][w][d3], sc, go3);
        }
        float inv_l = 1.0f / gl;
        float r0 = go0 * inv_l, r1 = go1 * inv_l, r2 = go2 * inv_l, r3 = go3 * inv_l;
        if (p.has_gate) {
            const device float* gh = gate + ulong(bt) * ulong(q_dim) + ulong(h) * 128ul;
            r0 /= (1.0f + exp(-gh[d0]));
            r1 /= (1.0f + exp(-gh[d1]));
            r2 /= (1.0f + exp(-gh[d2]));
            r3 /= (1.0f + exp(-gh[d3]));
        }
        if (p.out_q8 == 2) {
            device half* oh = reinterpret_cast<device half*>(out_buf) + ulong(bt) * ulong(q_dim) + ulong(h) * 128ul;
            oh[d0] = half(r0); oh[d1] = half(r1); oh[d2] = half(r2); oh[d3] = half(r3);
        } else if (p.out_q8) {
            int nblk = q_dim >> 5;
            device q8_1_blk* dst = reinterpret_cast<device q8_1_blk*>(out_buf) + ulong(bt) * ulong(nblk) + ulong(h) * 4ul;
            store_q8_1_from_simd(r0, lane, dst + 0);
            store_q8_1_from_simd(r1, lane, dst + 1);
            store_q8_1_from_simd(r2, lane, dst + 2);
            store_q8_1_from_simd(r3, lane, dst + 3);
        } else {
            device float* oh = reinterpret_cast<device float*>(out_buf) + ulong(bt) * ulong(q_dim) + ulong(h) * 128ul;
            oh[d0] = r0; oh[d1] = r1; oh[d2] = r2; oh[d3] = r3;
        }
    }
}

kernel void mtl_attn_gate_mul(
    const device float* attn_out [[buffer(0)]],
    const device float* gate [[buffer(1)]],
    device float* out [[buffer(2)]],
    constant VecNParams& p [[buffer(3)]],
    uint gid [[thread_position_in_grid]]
) {
    if (int(gid) < p.n) {
        out[gid] = attn_out[gid] / (1.0f + exp(-gate[gid]));
    }
}

kernel void mtl_kv_conv_qkvr_store_tree(
    device float* Q [[buffer(0)]],
    const device float* K_raw [[buffer(1)]],
    const device float* V_raw [[buffer(2)]],
    device float* R [[buffer(3)]],
    const device float* k_conv_w [[buffer(4)]],
    const device float* v_conv_w [[buffer(5)]],
    const device float* k_dyn [[buffer(6)]],
    const device float* v_dyn [[buffer(7)]],
    const device float* k_hist [[buffer(8)]],
    const device float* v_hist [[buffer(9)]],
    device float* k_snap [[buffer(10)]],
    device float* v_snap [[buffer(11)]],
    const device float* q_clip [[buffer(12)]],
    const device float* rel_clip [[buffer(13)]],
    device uchar* k_cache [[buffer(14)]],
    device uchar* v_cache [[buffer(15)]],
    device half* k_scale [[buffer(16)]],
    device half* v_scale [[buffer(17)]],
    const device int* d_pos0 [[buffer(18)]],
    const device int* tree_parent [[buffer(19)]],
    const device int* tree_depth [[buffer(20)]],
    constant KvConvStoreParams& p [[buffer(21)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_threadgroup]]
) {
    int bid = int(tgid);
    int q_dim = p.n_head * p.dh;
    int kv_dim = p.n_head_kv * p.dh;
    int r_dim = p.n_head * p.d_rel;
    int dyn_dim = p.n_head_kv * 4;
    int total_q = p.n_head * p.B;

    if (bid < total_q) {
        int h = bid / p.B;
        int t = bid % p.B;
        int pos = (*d_pos0) + tree_depth[t];
        float tau = 1.0f;
        if (!p.is_swa) {
            float ratio = fmax(1.0f, (float(pos) + 1.0f) / p.log_floor);
            tau = 1.0f + p.log_alpha * log(ratio);
        }
        const device float* qch = q_clip + ulong(h) * ulong(p.dh);
        device float* qh = Q + ulong(t) * ulong(q_dim) + ulong(h) * ulong(p.dh);
        float q0 = qh[lane] * qch[lane];
        float q1 = qh[lane + 32] * qch[lane + 32];
        float q2 = qh[lane + 64] * qch[lane + 64];
        float q3 = qh[lane + 96] * qch[lane + 96];
        float ss = simd_sum(q0 * q0 + q1 * q1 + q2 * q2 + q3 * q3);
        float fac = fmin(1.0f, p.qk_thresh / (sqrt(ss) + 1e-6f)) * tau;
        qh[lane] = q0 * fac;
        qh[lane + 32] = q1 * fac;
        qh[lane + 64] = q2 * fac;
        qh[lane + 96] = q3 * fac;

        device float* rh = R + ulong(t) * ulong(r_dim) + ulong(h) * ulong(p.d_rel);
        const device float* rch = rel_clip + ulong(h) * ulong(p.d_rel);
        float rv = (int(lane) < p.d_rel) ? (rh[lane] * rch[lane]) : 0.0f;
        float rfac = fmin(1.0f, p.rel_thresh / (sqrt(simd_sum(rv * rv)) + 1e-6f)) * tau;
        if (int(lane) < p.d_rel) rh[lane] = rv * rfac;
    } else {
        int kv_bid = bid - total_q;
        int kh_idx = kv_bid / p.B;
        int t = kv_bid % p.B;
        int pos_tmp = (*d_pos0) + t;
        int slot = p.is_swa ? (pos_tmp % p.max_ctx) : pos_tmp;
        float sc = p.has_dyn ? rsqrt(9.0f) : rsqrt(5.0f);
        float kd0 = 0, kd1 = 0, kd2 = 0, kd3 = 0;
        float vd0 = 0, vd1 = 0, vd2 = 0, vd3 = 0;
        if (p.has_dyn) {
            const device float* dk = k_dyn + ulong(t) * ulong(dyn_dim) + ulong(kh_idx) * 4ul;
            const device float* dv = v_dyn + ulong(t) * ulong(dyn_dim) + ulong(kh_idx) * 4ul;
            kd0 = dk[0]; kd1 = dk[1]; kd2 = dk[2]; kd3 = dk[3];
            vd0 = dv[0]; vd1 = dv[1]; vd2 = dv[2]; vd3 = dv[3];
        }
        int p1 = tree_parent[t];
        int p2 = (p1 >= 0) ? tree_parent[p1] : -1;
        int p3 = (p2 >= 0) ? tree_parent[p2] : -1;
        ulong kvd = ulong(kv_dim);
        ulong kv3 = kvd * 3ul;
        float kv_v[4], vv_v[4];
        float kss = 0.0f, vss = 0.0f;
        for (int q = 0; q < 4; ++q) {
            int c = kh_idx * p.dh + int(lane) + q * 32;
            const device float* khc = k_hist + ulong(c) * 3ul;
            const device float* vhc = v_hist + ulong(c) * 3ul;
            float kx = K_raw[ulong(t) * kvd + ulong(c)];
            float kh2 = (p1 >= 0) ? K_raw[ulong(p1) * kvd + ulong(c)] : khc[2];
            float kh1 = (p2 >= 0) ? K_raw[ulong(p2) * kvd + ulong(c)] : ((p1 >= 0) ? khc[2] : khc[1]);
            float kh0 = (p3 >= 0) ? K_raw[ulong(p3) * kvd + ulong(c)] : ((p2 >= 0) ? khc[2] : ((p1 >= 0) ? khc[1] : khc[0]));
            const device float* kwc = k_conv_w + ulong(c) * 4ul;
            float kacc = kwc[0] * kh0 + kwc[1] * kh1 + kwc[2] * kh2 + kwc[3] * kx;
            if (p.has_dyn) kacc += kd0 * kx + kd1 * kh2 + kd2 * kh1 + kd3 * kh0;
            float kout = (kx + kacc) * sc;
            kv_v[q] = kout;
            kss = fma(kout, kout, kss);

            float vx = V_raw[ulong(t) * kvd + ulong(c)];
            float vh2 = (p1 >= 0) ? V_raw[ulong(p1) * kvd + ulong(c)] : vhc[2];
            float vh1 = (p2 >= 0) ? V_raw[ulong(p2) * kvd + ulong(c)] : ((p1 >= 0) ? vhc[2] : vhc[1]);
            float vh0 = (p3 >= 0) ? V_raw[ulong(p3) * kvd + ulong(c)] : ((p2 >= 0) ? vhc[2] : ((p1 >= 0) ? vhc[1] : vhc[0]));
            const device float* vwc = v_conv_w + ulong(c) * 4ul;
            float vacc = vwc[0] * vh0 + vwc[1] * vh1 + vwc[2] * vh2 + vwc[3] * vx;
            if (p.has_dyn) vacc += vd0 * vx + vd1 * vh2 + vd2 * vh1 + vd3 * vh0;
            float vout = (vx + vacc) * sc;
            vv_v[q] = vout;
            vss = fma(vout, vout, vss);

            if (p.has_snap) {
                device float* ks = k_snap + ulong(t) * kv3 + ulong(c) * 3ul;
                ks[0] = kh1; ks[1] = kh2; ks[2] = kx;
                device float* vs = v_snap + ulong(t) * kv3 + ulong(c) * 3ul;
                vs[0] = vh1; vs[1] = vh2; vs[2] = vx;
            }
        }
        float kfac = fmin(1.0f, p.qk_thresh / (sqrt(simd_sum(kss)) + 1e-6f));
        float vinv = rsqrt(simd_sum(vss) / float(p.dh) + 1e-6f);
        ulong slot_idx = ulong(kh_idx) * ulong(p.max_ctx) + ulong(slot);
        if (p.is_q8kv) {
            device char* kcd = reinterpret_cast<device char*>(k_cache) + slot_idx * ulong(p.dh);
            device char* vcd = reinterpret_cast<device char*>(v_cache) + slot_idx * ulong(p.dh);
            q8kv_quantize_store_128(kv_v[0] * kfac, kv_v[1] * kfac, kv_v[2] * kfac, kv_v[3] * kfac, lane, kcd, k_scale + slot_idx);
            q8kv_quantize_store_128(vv_v[0] * vinv, vv_v[1] * vinv, vv_v[2] * vinv, vv_v[3] * vinv, lane, vcd, v_scale + slot_idx);
        } else {
            device half* kch = reinterpret_cast<device half*>(k_cache) + slot_idx * ulong(p.dh);
            device half* vch = reinterpret_cast<device half*>(v_cache) + slot_idx * ulong(p.dh);
            for (int q = 0; q < 4; ++q) {
                int d = int(lane) + q * 32;
                kch[d] = half(kv_v[q] * kfac);
                vch[d] = half(vv_v[q] * vinv);
            }
        }
    }
}

kernel void mtl_attn_tree(
    const device float* Q [[buffer(0)]],
    const device float* R [[buffer(1)]],
    const device float* sinks [[buffer(2)]],
    const device float* rel_bias [[buffer(3)]],
    const device uchar* k_cache [[buffer(4)]],
    const device uchar* v_cache [[buffer(5)]],
    const device half* k_scale [[buffer(6)]],
    const device half* v_scale [[buffer(7)]],
    const device float* gate [[buffer(8)]],
    const device int* d_pos0 [[buffer(9)]],
    const device int* tree_depth [[buffer(10)]],
    const device uint* tree_anc [[buffer(11)]],
    device uchar* out_buf [[buffer(12)]],
    constant AttnUniParams& p [[buffer(13)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    int h = int(tgid.x);
    int bt0 = int(tgid.y) * 4;
    if (h >= p.n_head || bt0 >= p.B) return;
    int nt = min(4, p.B - bt0);
    int kv_h = h / (p.n_head / p.n_head_kv);
    uint wid = tid >> 5;
    uint lane = tid & 31u;
    int q_dim = p.n_head * p.dh;
    int r_dim = p.n_head * p.d_rel;
    float q_scale = rsqrt(float(p.dh));

    int pos0 = *d_pos0;
    int t_start = p.is_swa ? max(0, pos0 - p.swa_window + 1) : 0;
    ulong head_slot_base = ulong(kv_h) * ulong(p.max_ctx);

    int bt1 = bt0 + min(1, nt - 1);
    int bt2 = bt0 + min(2, nt - 1);
    int bt3 = bt0 + min(3, nt - 1);
    float4 qv0 = reinterpret_cast<const device float4*>(Q + ulong(bt0) * ulong(q_dim) + ulong(h) * 128ul)[lane] * q_scale;
    float4 qv1 = reinterpret_cast<const device float4*>(Q + ulong(bt1) * ulong(q_dim) + ulong(h) * 128ul)[lane] * q_scale;
    float4 qv2 = reinterpret_cast<const device float4*>(Q + ulong(bt2) * ulong(q_dim) + ulong(h) * 128ul)[lane] * q_scale;
    float4 qv3 = reinterpret_cast<const device float4*>(Q + ulong(bt3) * ulong(q_dim) + ulong(h) * 128ul)[lane] * q_scale;

    float rr0 = (int(lane) < p.d_rel) ? R[ulong(bt0) * ulong(r_dim) + ulong(h) * ulong(p.d_rel) + ulong(lane)] : 0.0f;
    float rr1 = (int(lane) < p.d_rel) ? R[ulong(bt1) * ulong(r_dim) + ulong(h) * ulong(p.d_rel) + ulong(lane)] : 0.0f;
    float rr2 = (int(lane) < p.d_rel) ? R[ulong(bt2) * ulong(r_dim) + ulong(h) * ulong(p.d_rel) + ulong(lane)] : 0.0f;
    float rr3 = (int(lane) < p.d_rel) ? R[ulong(bt3) * ulong(r_dim) + ulong(h) * ulong(p.d_rel) + ulong(lane)] : 0.0f;

    float sk0 = sinks[ulong(bt0) * ulong(p.n_head) + ulong(h)];
    float sk1 = sinks[ulong(bt1) * ulong(p.n_head) + ulong(h)];
    float sk2 = sinks[ulong(bt2) * ulong(p.n_head) + ulong(h)];
    float sk3 = sinks[ulong(bt3) * ulong(p.n_head) + ulong(h)];

    int dep0 = tree_depth[bt0];
    int dep1 = tree_depth[bt1];
    int dep2 = tree_depth[bt2];
    int dep3 = tree_depth[bt3];
    uint anc0 = tree_anc[bt0];
    uint anc1 = tree_anc[bt1];
    uint anc2 = tree_anc[bt2];
    uint anc3 = tree_anc[bt3];

    float m0 = (wid == 0) ? 0.0f : -1e30f, l0 = (wid == 0) ? 1.0f : 0.0f;
    float m1 = (wid == 0) ? 0.0f : -1e30f, l1 = (wid == 0) ? 1.0f : 0.0f;
    float m2 = (wid == 0) ? 0.0f : -1e30f, l2 = (wid == 0) ? 1.0f : 0.0f;
    float m3 = (wid == 0) ? 0.0f : -1e30f, l3 = (wid == 0) ? 1.0f : 0.0f;
    float4 o0(0.0f), o1(0.0f), o2(0.0f), o3(0.0f);

    if (p.is_q8kv) {
        const device char4* kc4 = reinterpret_cast<const device char4*>(k_cache) + head_slot_base * 32ul;
        const device char4* vc4 = reinterpret_cast<const device char4*>(v_cache) + head_slot_base * 32ul;
        const device half* ks_base = k_scale + head_slot_base;
        const device half* vs_base = v_scale + head_slot_base;
        for (int t = t_start + int(wid); t < pos0; t += 4) {
            int kv_slot = p.is_swa ? (t % p.max_ctx) : t;
            float ks = float(ks_base[kv_slot]);
            float vs = float(vs_base[kv_slot]);
            float4 kv = float4(kc4[ulong(kv_slot) * 32ul + ulong(lane)]) * ks;
            float4 vv = float4(vc4[ulong(kv_slot) * 32ul + ulong(lane)]) * vs;

            int d0 = pos0 + dep0 - t;
            if (!p.is_swa || d0 < p.swa_window) {
                float rp = (d0 < p.rel_extent && int(lane) < p.d_rel) ? (rel_bias[ulong(d0) * ulong(p.d_rel) + ulong(lane)] * rr0) : 0.0f;
                float s = simd_sum(dot(qv0, kv) + rp) - sk0;
                float mn = fmax(m0, s); float a = exp(m0 - mn); float pr = exp(s - mn);
                l0 = l0 * a + pr; m0 = mn; o0 = fma(pr, vv, o0 * a);
            }
            if (nt > 1) {
                int d1 = pos0 + dep1 - t;
                if (!p.is_swa || d1 < p.swa_window) {
                    float rp = (d1 < p.rel_extent && int(lane) < p.d_rel) ? (rel_bias[ulong(d1) * ulong(p.d_rel) + ulong(lane)] * rr1) : 0.0f;
                    float s = simd_sum(dot(qv1, kv) + rp) - sk1;
                    float mn = fmax(m1, s); float a = exp(m1 - mn); float pr = exp(s - mn);
                    l1 = l1 * a + pr; m1 = mn; o1 = fma(pr, vv, o1 * a);
                }
            }
            if (nt > 2) {
                int d2 = pos0 + dep2 - t;
                if (!p.is_swa || d2 < p.swa_window) {
                    float rp = (d2 < p.rel_extent && int(lane) < p.d_rel) ? (rel_bias[ulong(d2) * ulong(p.d_rel) + ulong(lane)] * rr2) : 0.0f;
                    float s = simd_sum(dot(qv2, kv) + rp) - sk2;
                    float mn = fmax(m2, s); float a = exp(m2 - mn); float pr = exp(s - mn);
                    l2 = l2 * a + pr; m2 = mn; o2 = fma(pr, vv, o2 * a);
                }
            }
            if (nt > 3) {
                int d3 = pos0 + dep3 - t;
                if (!p.is_swa || d3 < p.swa_window) {
                    float rp = (d3 < p.rel_extent && int(lane) < p.d_rel) ? (rel_bias[ulong(d3) * ulong(p.d_rel) + ulong(lane)] * rr3) : 0.0f;
                    float s = simd_sum(dot(qv3, kv) + rp) - sk3;
                    float mn = fmax(m3, s); float a = exp(m3 - mn); float pr = exp(s - mn);
                    l3 = l3 * a + pr; m3 = mn; o3 = fma(pr, vv, o3 * a);
                }
            }
        }
        for (int j = int(wid); j < p.B; j += 4) {
            uint bit = 1u << uint(j);
            int kv_slot = p.is_swa ? ((pos0 + j) % p.max_ctx) : (pos0 + j);
            int dj = tree_depth[j];
            float ks = float(ks_base[kv_slot]);
            float vs = float(vs_base[kv_slot]);
            float4 kv = float4(kc4[ulong(kv_slot) * 32ul + ulong(lane)]) * ks;
            float4 vv = float4(vc4[ulong(kv_slot) * 32ul + ulong(lane)]) * vs;

            if ((anc0 & bit) != 0u) {
                int d0 = dep0 - dj;
                float rp = (d0 < p.rel_extent && int(lane) < p.d_rel) ? (rel_bias[ulong(d0) * ulong(p.d_rel) + ulong(lane)] * rr0) : 0.0f;
                float s = simd_sum(dot(qv0, kv) + rp) - sk0;
                float mn = fmax(m0, s); float a = exp(m0 - mn); float pr = exp(s - mn);
                l0 = l0 * a + pr; m0 = mn; o0 = fma(pr, vv, o0 * a);
            }
            if (nt > 1 && (anc1 & bit) != 0u) {
                int d1 = dep1 - dj;
                float rp = (d1 < p.rel_extent && int(lane) < p.d_rel) ? (rel_bias[ulong(d1) * ulong(p.d_rel) + ulong(lane)] * rr1) : 0.0f;
                float s = simd_sum(dot(qv1, kv) + rp) - sk1;
                float mn = fmax(m1, s); float a = exp(m1 - mn); float pr = exp(s - mn);
                l1 = l1 * a + pr; m1 = mn; o1 = fma(pr, vv, o1 * a);
            }
            if (nt > 2 && (anc2 & bit) != 0u) {
                int d2 = dep2 - dj;
                float rp = (d2 < p.rel_extent && int(lane) < p.d_rel) ? (rel_bias[ulong(d2) * ulong(p.d_rel) + ulong(lane)] * rr2) : 0.0f;
                float s = simd_sum(dot(qv2, kv) + rp) - sk2;
                float mn = fmax(m2, s); float a = exp(m2 - mn); float pr = exp(s - mn);
                l2 = l2 * a + pr; m2 = mn; o2 = fma(pr, vv, o2 * a);
            }
            if (nt > 3 && (anc3 & bit) != 0u) {
                int d3 = dep3 - dj;
                float rp = (d3 < p.rel_extent && int(lane) < p.d_rel) ? (rel_bias[ulong(d3) * ulong(p.d_rel) + ulong(lane)] * rr3) : 0.0f;
                float s = simd_sum(dot(qv3, kv) + rp) - sk3;
                float mn = fmax(m3, s); float a = exp(m3 - mn); float pr = exp(s - mn);
                l3 = l3 * a + pr; m3 = mn; o3 = fma(pr, vv, o3 * a);
            }
        }
    } else {
        const device half4* kc4 = reinterpret_cast<const device half4*>(k_cache) + head_slot_base * 32ul;
        const device half4* vc4 = reinterpret_cast<const device half4*>(v_cache) + head_slot_base * 32ul;
        for (int t = t_start + int(wid); t < pos0; t += 4) {
            int kv_slot = p.is_swa ? (t % p.max_ctx) : t;
            float4 kv = float4(kc4[ulong(kv_slot) * 32ul + ulong(lane)]);
            float4 vv = float4(vc4[ulong(kv_slot) * 32ul + ulong(lane)]);

            int d0 = pos0 + dep0 - t;
            if (!p.is_swa || d0 < p.swa_window) {
                float rp = (d0 < p.rel_extent && int(lane) < p.d_rel) ? (rel_bias[ulong(d0) * ulong(p.d_rel) + ulong(lane)] * rr0) : 0.0f;
                float s = simd_sum(dot(qv0, kv) + rp) - sk0;
                float mn = fmax(m0, s); float a = exp(m0 - mn); float pr = exp(s - mn);
                l0 = l0 * a + pr; m0 = mn; o0 = fma(pr, vv, o0 * a);
            }
            if (nt > 1) {
                int d1 = pos0 + dep1 - t;
                if (!p.is_swa || d1 < p.swa_window) {
                    float rp = (d1 < p.rel_extent && int(lane) < p.d_rel) ? (rel_bias[ulong(d1) * ulong(p.d_rel) + ulong(lane)] * rr1) : 0.0f;
                    float s = simd_sum(dot(qv1, kv) + rp) - sk1;
                    float mn = fmax(m1, s); float a = exp(m1 - mn); float pr = exp(s - mn);
                    l1 = l1 * a + pr; m1 = mn; o1 = fma(pr, vv, o1 * a);
                }
            }
            if (nt > 2) {
                int d2 = pos0 + dep2 - t;
                if (!p.is_swa || d2 < p.swa_window) {
                    float rp = (d2 < p.rel_extent && int(lane) < p.d_rel) ? (rel_bias[ulong(d2) * ulong(p.d_rel) + ulong(lane)] * rr2) : 0.0f;
                    float s = simd_sum(dot(qv2, kv) + rp) - sk2;
                    float mn = fmax(m2, s); float a = exp(m2 - mn); float pr = exp(s - mn);
                    l2 = l2 * a + pr; m2 = mn; o2 = fma(pr, vv, o2 * a);
                }
            }
            if (nt > 3) {
                int d3 = pos0 + dep3 - t;
                if (!p.is_swa || d3 < p.swa_window) {
                    float rp = (d3 < p.rel_extent && int(lane) < p.d_rel) ? (rel_bias[ulong(d3) * ulong(p.d_rel) + ulong(lane)] * rr3) : 0.0f;
                    float s = simd_sum(dot(qv3, kv) + rp) - sk3;
                    float mn = fmax(m3, s); float a = exp(m3 - mn); float pr = exp(s - mn);
                    l3 = l3 * a + pr; m3 = mn; o3 = fma(pr, vv, o3 * a);
                }
            }
        }
        for (int j = int(wid); j < p.B; j += 4) {
            uint bit = 1u << uint(j);
            int kv_slot = p.is_swa ? ((pos0 + j) % p.max_ctx) : (pos0 + j);
            int dj = tree_depth[j];
            float4 kv = float4(kc4[ulong(kv_slot) * 32ul + ulong(lane)]);
            float4 vv = float4(vc4[ulong(kv_slot) * 32ul + ulong(lane)]);

            if ((anc0 & bit) != 0u) {
                int d0 = dep0 - dj;
                float rp = (d0 < p.rel_extent && int(lane) < p.d_rel) ? (rel_bias[ulong(d0) * ulong(p.d_rel) + ulong(lane)] * rr0) : 0.0f;
                float s = simd_sum(dot(qv0, kv) + rp) - sk0;
                float mn = fmax(m0, s); float a = exp(m0 - mn); float pr = exp(s - mn);
                l0 = l0 * a + pr; m0 = mn; o0 = fma(pr, vv, o0 * a);
            }
            if (nt > 1 && (anc1 & bit) != 0u) {
                int d1 = dep1 - dj;
                float rp = (d1 < p.rel_extent && int(lane) < p.d_rel) ? (rel_bias[ulong(d1) * ulong(p.d_rel) + ulong(lane)] * rr1) : 0.0f;
                float s = simd_sum(dot(qv1, kv) + rp) - sk1;
                float mn = fmax(m1, s); float a = exp(m1 - mn); float pr = exp(s - mn);
                l1 = l1 * a + pr; m1 = mn; o1 = fma(pr, vv, o1 * a);
            }
            if (nt > 2 && (anc2 & bit) != 0u) {
                int d2 = dep2 - dj;
                float rp = (d2 < p.rel_extent && int(lane) < p.d_rel) ? (rel_bias[ulong(d2) * ulong(p.d_rel) + ulong(lane)] * rr2) : 0.0f;
                float s = simd_sum(dot(qv2, kv) + rp) - sk2;
                float mn = fmax(m2, s); float a = exp(m2 - mn); float pr = exp(s - mn);
                l2 = l2 * a + pr; m2 = mn; o2 = fma(pr, vv, o2 * a);
            }
            if (nt > 3 && (anc3 & bit) != 0u) {
                int d3 = dep3 - dj;
                float rp = (d3 < p.rel_extent && int(lane) < p.d_rel) ? (rel_bias[ulong(d3) * ulong(p.d_rel) + ulong(lane)] * rr3) : 0.0f;
                float s = simd_sum(dot(qv3, kv) + rp) - sk3;
                float mn = fmax(m3, s); float a = exp(m3 - mn); float pr = exp(s - mn);
                l3 = l3 * a + pr; m3 = mn; o3 = fma(pr, vv, o3 * a);
            }
        }
    }

    threadgroup float sm_m[4][4];
    threadgroup float sm_l[4][4];
    threadgroup float sm_o[4][4][128];
    if (lane == 0) {
        sm_m[0][wid] = m0; sm_l[0][wid] = l0;
        sm_m[1][wid] = m1; sm_l[1][wid] = l1;
        sm_m[2][wid] = m2; sm_l[2][wid] = l2;
        sm_m[3][wid] = m3; sm_l[3][wid] = l3;
    }
    reinterpret_cast<threadgroup float4*>(sm_o[0][wid])[lane] = o0;
    reinterpret_cast<threadgroup float4*>(sm_o[1][wid])[lane] = o1;
    reinterpret_cast<threadgroup float4*>(sm_o[2][wid])[lane] = o2;
    reinterpret_cast<threadgroup float4*>(sm_o[3][wid])[lane] = o3;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    int q_idx = int(wid);
    if (q_idx < nt) {
        int bt = bt0 + q_idx;
        int d0 = int(lane), d1 = int(lane) + 32, d2 = int(lane) + 64, d3 = int(lane) + 96;
        float gm = fmax(fmax(sm_m[q_idx][0], sm_m[q_idx][1]), fmax(sm_m[q_idx][2], sm_m[q_idx][3]));
        float gl = 0.0f, go0 = 0.0f, go1 = 0.0f, go2 = 0.0f, go3 = 0.0f;
        for (int w = 0; w < 4; ++w) {
            float sc = exp(sm_m[q_idx][w] - gm);
            gl += sm_l[q_idx][w] * sc;
            go0 = fma(sm_o[q_idx][w][d0], sc, go0);
            go1 = fma(sm_o[q_idx][w][d1], sc, go1);
            go2 = fma(sm_o[q_idx][w][d2], sc, go2);
            go3 = fma(sm_o[q_idx][w][d3], sc, go3);
        }
        float inv_l = 1.0f / gl;
        float r0 = go0 * inv_l, r1 = go1 * inv_l, r2 = go2 * inv_l, r3 = go3 * inv_l;
        if (p.has_gate) {
            const device float* gh = gate + ulong(bt) * ulong(q_dim) + ulong(h) * 128ul;
            r0 /= (1.0f + exp(-gh[d0]));
            r1 /= (1.0f + exp(-gh[d1]));
            r2 /= (1.0f + exp(-gh[d2]));
            r3 /= (1.0f + exp(-gh[d3]));
        }
        if (p.out_q8 == 2) {
            device half* oh = reinterpret_cast<device half*>(out_buf) + ulong(bt) * ulong(q_dim) + ulong(h) * 128ul;
            oh[d0] = half(r0); oh[d1] = half(r1); oh[d2] = half(r2); oh[d3] = half(r3);
        } else if (p.out_q8) {
            int nblk = q_dim >> 5;
            device q8_1_blk* dst = reinterpret_cast<device q8_1_blk*>(out_buf) + ulong(bt) * ulong(nblk) + ulong(h) * 4ul;
            store_q8_1_from_simd(r0, lane, dst + 0);
            store_q8_1_from_simd(r1, lane, dst + 1);
            store_q8_1_from_simd(r2, lane, dst + 2);
            store_q8_1_from_simd(r3, lane, dst + 3);
        } else {
            device float* oh = reinterpret_cast<device float*>(out_buf) + ulong(bt) * ulong(q_dim) + ulong(h) * 128ul;
            oh[d0] = r0; oh[d1] = r1; oh[d2] = r2; oh[d3] = r3;
        }
    }
}

struct TreeCompactParams {
    int pos0;
    int max_ctx;
    int n_head_kv;
    int dh;
    int is_swa;
    int is_q8kv;
    int n_acc;
};

kernel void mtl_tree_compact_kv_slot(
    device uchar* k_cache [[buffer(0)]],
    device uchar* v_cache [[buffer(1)]],
    device half* k_scale [[buffer(2)]],
    device half* v_scale [[buffer(3)]],
    const device int* d_path [[buffer(4)]],
    constant TreeCompactParams& p [[buffer(5)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    int h = int(tgid);
    int d = int(tid);
    if (h >= p.n_head_kv || d >= p.dh) return;
    ulong hbase = ulong(h) * ulong(p.max_ctx);
    for (int step = 1; step < p.n_acc; ++step) {
        int src_idx = d_path[step];
        if (src_idx == step) continue;
        int s_slot = p.is_swa ? ((p.pos0 + src_idx) % p.max_ctx) : (p.pos0 + src_idx);
        int d_slot = p.is_swa ? ((p.pos0 + step) % p.max_ctx) : (p.pos0 + step);
        ulong sidx = hbase + ulong(s_slot);
        ulong didx = hbase + ulong(d_slot);
        if (p.is_q8kv) {
            reinterpret_cast<device char*>(k_cache)[didx * ulong(p.dh) + ulong(d)] =
                reinterpret_cast<device char*>(k_cache)[sidx * ulong(p.dh) + ulong(d)];
            reinterpret_cast<device char*>(v_cache)[didx * ulong(p.dh) + ulong(d)] =
                reinterpret_cast<device char*>(v_cache)[sidx * ulong(p.dh) + ulong(d)];
            if (d == 0) {
                k_scale[didx] = k_scale[sidx];
                v_scale[didx] = v_scale[sidx];
            }
        } else {
            reinterpret_cast<device half*>(k_cache)[didx * ulong(p.dh) + ulong(d)] =
                reinterpret_cast<device half*>(k_cache)[sidx * ulong(p.dh) + ulong(d)];
            reinterpret_cast<device half*>(v_cache)[didx * ulong(p.dh) + ulong(d)] =
                reinterpret_cast<device half*>(v_cache)[sidx * ulong(p.dh) + ulong(d)];
        }
    }
}

struct AttnSplitKParams {
    int n_head;
    int n_head_kv;
    int dh;
    int d_rel;
    int rel_extent;
    int swa_window;
    int is_swa;
    int max_ctx;
    int B;
    int has_gate;
    int is_q8kv;
    int out_q8;
    int n_splits;
};

kernel void mtl_attn_tree_splitk(
    const device float* Q [[buffer(0)]],
    const device float* R [[buffer(1)]],
    const device float* sinks [[buffer(2)]],
    const device float* rel_bias [[buffer(3)]],
    const device uchar* k_cache [[buffer(4)]],
    const device uchar* v_cache [[buffer(5)]],
    const device half* k_scale [[buffer(6)]],
    const device half* v_scale [[buffer(7)]],
    const device int* d_pos0 [[buffer(8)]],
    const device int* tree_depth [[buffer(9)]],
    const device uint* tree_anc [[buffer(10)]],
    device float* sk_m [[buffer(11)]],
    device float* sk_l [[buffer(12)]],
    device float* sk_o [[buffer(13)]],
    constant AttnSplitKParams& p [[buffer(14)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    int nb = (p.B + 3) >> 2;
    int h = int(tgid.x) / nb;
    int bt0 = (int(tgid.x) - h * nb) * 4;
    int sp = int(tgid.z);
    if (h >= p.n_head || bt0 >= p.B || sp >= p.n_splits) return;
    int nt = min(4, p.B - bt0);
    int kv_h = h / (p.n_head / p.n_head_kv);
    uint wid = tid >> 5;
    uint lane = tid & 31u;
    int q_dim = p.n_head * p.dh;
    int r_dim = p.n_head * p.d_rel;
    constexpr float LOG2E = 1.44269504f;
    float q_scale = rsqrt(float(p.dh)) * LOG2E;

    int pos0 = *d_pos0;
    int t_start = p.is_swa ? max(0, pos0 - p.swa_window + 1) : 0;
    int len = max(0, pos0 - t_start);
    int chunk = (len + p.n_splits - 1) / p.n_splits;
    int t_lo = t_start + sp * chunk;
    int t_hi = min(pos0, t_lo + chunk);
    if (sp > 0 && t_lo >= t_hi) {
        if (int(wid) < nt) {
            int bt = bt0 + int(wid);
            ulong idx = (ulong(bt) * ulong(p.n_head) + ulong(h)) * ulong(p.n_splits) + ulong(sp);
            if (lane == 0u) { sk_m[idx] = -1e30f; sk_l[idx] = 0.0f; }
            device float* od = sk_o + idx * 128ul;
            od[lane] = 0.0f; od[lane + 32u] = 0.0f; od[lane + 64u] = 0.0f; od[lane + 96u] = 0.0f;
        }
        return;
    }

    ulong head_slot_base = ulong(kv_h) * ulong(p.max_ctx);
    int bt1 = bt0 + min(1, nt - 1);
    int bt2 = bt0 + min(2, nt - 1);
    int bt3 = bt0 + min(3, nt - 1);
    float4 qv0 = reinterpret_cast<const device float4*>(Q + ulong(bt0) * ulong(q_dim) + ulong(h) * 128ul)[lane] * q_scale;
    float4 qv1 = reinterpret_cast<const device float4*>(Q + ulong(bt1) * ulong(q_dim) + ulong(h) * 128ul)[lane] * q_scale;
    float4 qv2 = reinterpret_cast<const device float4*>(Q + ulong(bt2) * ulong(q_dim) + ulong(h) * 128ul)[lane] * q_scale;
    float4 qv3 = reinterpret_cast<const device float4*>(Q + ulong(bt3) * ulong(q_dim) + ulong(h) * 128ul)[lane] * q_scale;

    float rr0 = (int(lane) < p.d_rel) ? (R[ulong(bt0) * ulong(r_dim) + ulong(h) * ulong(p.d_rel) + ulong(lane)] * LOG2E) : 0.0f;
    float rr1 = (int(lane) < p.d_rel) ? (R[ulong(bt1) * ulong(r_dim) + ulong(h) * ulong(p.d_rel) + ulong(lane)] * LOG2E) : 0.0f;
    float rr2 = (int(lane) < p.d_rel) ? (R[ulong(bt2) * ulong(r_dim) + ulong(h) * ulong(p.d_rel) + ulong(lane)] * LOG2E) : 0.0f;
    float rr3 = (int(lane) < p.d_rel) ? (R[ulong(bt3) * ulong(r_dim) + ulong(h) * ulong(p.d_rel) + ulong(lane)] * LOG2E) : 0.0f;

    float sk0 = sinks[ulong(bt0) * ulong(p.n_head) + ulong(h)] * LOG2E;
    float sk1 = sinks[ulong(bt1) * ulong(p.n_head) + ulong(h)] * LOG2E;
    float sk2 = sinks[ulong(bt2) * ulong(p.n_head) + ulong(h)] * LOG2E;
    float sk3 = sinks[ulong(bt3) * ulong(p.n_head) + ulong(h)] * LOG2E;

    int dep0 = tree_depth[bt0];
    int dep1 = tree_depth[bt1];
    int dep2 = tree_depth[bt2];
    int dep3 = tree_depth[bt3];
    uint anc0 = tree_anc[bt0];
    uint anc1 = tree_anc[bt1];
    uint anc2 = tree_anc[bt2];
    uint anc3 = tree_anc[bt3];

    bool init_sink = (sp == 0 && wid == 0u);
    float m0 = init_sink ? 0.0f : -1e30f, l0 = init_sink ? 1.0f : 0.0f;
    float m1 = init_sink ? 0.0f : -1e30f, l1 = init_sink ? 1.0f : 0.0f;
    float m2 = init_sink ? 0.0f : -1e30f, l2 = init_sink ? 1.0f : 0.0f;
    float m3 = init_sink ? 0.0f : -1e30f, l3 = init_sink ? 1.0f : 0.0f;
    float4 o0(0.0f), o1(0.0f), o2(0.0f), o3(0.0f);

    if (p.is_q8kv) {
        const device char4* kc4 = reinterpret_cast<const device char4*>(k_cache) + head_slot_base * 32ul;
        const device char4* vc4 = reinterpret_cast<const device char4*>(v_cache) + head_slot_base * 32ul;
        const device half* ks_base = k_scale + head_slot_base;
        const device half* vs_base = v_scale + head_slot_base;
        int max_dep = max(max(dep0, dep1), max(dep2, dep3));
        int t_fast_lo = p.is_swa ? min(t_hi, max(t_lo, pos0 + max_dep - p.swa_window + 1)) : t_lo;
        int t_fast_hi = min(t_hi, max(t_fast_lo, pos0 - p.rel_extent));
        for (int t = t_lo + int(wid); t < t_fast_lo; t += 4) {
            int kv_slot = p.is_swa ? (t % p.max_ctx) : t;
            float ks = float(ks_base[kv_slot]);
            float vs = float(vs_base[kv_slot]);
            float4 kv = float4(kc4[ulong(kv_slot) * 32ul + ulong(lane)]) * ks;
            float4 vv = float4(vc4[ulong(kv_slot) * 32ul + ulong(lane)]) * vs;
            if (pos0 + dep0 - t < p.swa_window) {
                float s = simd_sum(dot(qv0, kv)) - sk0;
                float mn = fmax(m0, s); float a = exp2(m0 - mn); float pr = exp2(s - mn);
                l0 = l0 * a + pr; m0 = mn; o0 = fma(pr, vv, o0 * a);
            }
            if (nt > 1 && pos0 + dep1 - t < p.swa_window) {
                float s = simd_sum(dot(qv1, kv)) - sk1;
                float mn = fmax(m1, s); float a = exp2(m1 - mn); float pr = exp2(s - mn);
                l1 = l1 * a + pr; m1 = mn; o1 = fma(pr, vv, o1 * a);
            }
            if (nt > 2 && pos0 + dep2 - t < p.swa_window) {
                float s = simd_sum(dot(qv2, kv)) - sk2;
                float mn = fmax(m2, s); float a = exp2(m2 - mn); float pr = exp2(s - mn);
                l2 = l2 * a + pr; m2 = mn; o2 = fma(pr, vv, o2 * a);
            }
            if (nt > 3 && pos0 + dep3 - t < p.swa_window) {
                float s = simd_sum(dot(qv3, kv)) - sk3;
                float mn = fmax(m3, s); float a = exp2(m3 - mn); float pr = exp2(s - mn);
                l3 = l3 * a + pr; m3 = mn; o3 = fma(pr, vv, o3 * a);
            }
        }
        int q8_slot = p.is_swa ? ((t_fast_lo + int(wid)) % p.max_ctx) : (t_fast_lo + int(wid));
        for (int t = t_fast_lo + int(wid); t < t_fast_hi; t += 4) {
            int kv_slot = q8_slot;
            q8_slot += 4;
            if (p.is_swa && q8_slot >= p.max_ctx) q8_slot -= p.max_ctx;
            float ks = float(ks_base[kv_slot]);
            float vs = float(vs_base[kv_slot]);
            float4 kv = float4(kc4[ulong(kv_slot) * 32ul + ulong(lane)]) * ks;
            float4 vv = float4(vc4[ulong(kv_slot) * 32ul + ulong(lane)]) * vs;
            float s0 = simd_sum(dot(qv0, kv)) - sk0;
            if (s0 > m0) { float a0 = exp2(m0 - s0); l0 = l0 * a0 + 1.0f; m0 = s0; o0 = fma(o0, a0, vv); }
            else { float pr0 = exp2(s0 - m0); l0 += pr0; o0 = fma(pr0, vv, o0); }
            if (nt > 1) {
                float s1 = simd_sum(dot(qv1, kv)) - sk1;
                if (s1 > m1) { float a1 = exp2(m1 - s1); l1 = l1 * a1 + 1.0f; m1 = s1; o1 = fma(o1, a1, vv); }
                else { float pr1 = exp2(s1 - m1); l1 += pr1; o1 = fma(pr1, vv, o1); }
            }
            if (nt > 2) {
                float s2 = simd_sum(dot(qv2, kv)) - sk2;
                if (s2 > m2) { float a2 = exp2(m2 - s2); l2 = l2 * a2 + 1.0f; m2 = s2; o2 = fma(o2, a2, vv); }
                else { float pr2 = exp2(s2 - m2); l2 += pr2; o2 = fma(pr2, vv, o2); }
            }
            if (nt > 3) {
                float s3 = simd_sum(dot(qv3, kv)) - sk3;
                if (s3 > m3) { float a3 = exp2(m3 - s3); l3 = l3 * a3 + 1.0f; m3 = s3; o3 = fma(o3, a3, vv); }
                else { float pr3 = exp2(s3 - m3); l3 += pr3; o3 = fma(pr3, vv, o3); }
            }
        }
        for (int t = t_fast_hi + int(wid); t < t_hi; t += 4) {
            int kv_slot = p.is_swa ? (t % p.max_ctx) : t;
            float ks = float(ks_base[kv_slot]);
            float vs = float(vs_base[kv_slot]);
            float4 kv = float4(kc4[ulong(kv_slot) * 32ul + ulong(lane)]) * ks;
            float4 vv = float4(vc4[ulong(kv_slot) * 32ul + ulong(lane)]) * vs;
            int d0 = pos0 + dep0 - t;
            if (!p.is_swa || d0 < p.swa_window) {
                float rp = (d0 < p.rel_extent && int(lane) < p.d_rel) ? (rel_bias[ulong(d0) * ulong(p.d_rel) + ulong(lane)] * rr0) : 0.0f;
                float s = simd_sum(dot(qv0, kv) + rp) - sk0;
                float mn = fmax(m0, s); float a = exp2(m0 - mn); float pr = exp2(s - mn);
                l0 = l0 * a + pr; m0 = mn; o0 = fma(pr, vv, o0 * a);
            }
            if (nt > 1) {
                int d1 = pos0 + dep1 - t;
                if (!p.is_swa || d1 < p.swa_window) {
                    float rp = (d1 < p.rel_extent && int(lane) < p.d_rel) ? (rel_bias[ulong(d1) * ulong(p.d_rel) + ulong(lane)] * rr1) : 0.0f;
                    float s = simd_sum(dot(qv1, kv) + rp) - sk1;
                    float mn = fmax(m1, s); float a = exp2(m1 - mn); float pr = exp2(s - mn);
                    l1 = l1 * a + pr; m1 = mn; o1 = fma(pr, vv, o1 * a);
                }
            }
            if (nt > 2) {
                int d2 = pos0 + dep2 - t;
                if (!p.is_swa || d2 < p.swa_window) {
                    float rp = (d2 < p.rel_extent && int(lane) < p.d_rel) ? (rel_bias[ulong(d2) * ulong(p.d_rel) + ulong(lane)] * rr2) : 0.0f;
                    float s = simd_sum(dot(qv2, kv) + rp) - sk2;
                    float mn = fmax(m2, s); float a = exp2(m2 - mn); float pr = exp2(s - mn);
                    l2 = l2 * a + pr; m2 = mn; o2 = fma(pr, vv, o2 * a);
                }
            }
            if (nt > 3) {
                int d3 = pos0 + dep3 - t;
                if (!p.is_swa || d3 < p.swa_window) {
                    float rp = (d3 < p.rel_extent && int(lane) < p.d_rel) ? (rel_bias[ulong(d3) * ulong(p.d_rel) + ulong(lane)] * rr3) : 0.0f;
                    float s = simd_sum(dot(qv3, kv) + rp) - sk3;
                    float mn = fmax(m3, s); float a = exp2(m3 - mn); float pr = exp2(s - mn);
                    l3 = l3 * a + pr; m3 = mn; o3 = fma(pr, vv, o3 * a);
                }
            }
        }
        if (sp == 0) {
            for (int j = int(wid); j < p.B; j += 4) {
                uint bit = 1u << uint(j);
                int kv_slot = p.is_swa ? ((pos0 + j) % p.max_ctx) : (pos0 + j);
                int dj = tree_depth[j];
                float ks = float(ks_base[kv_slot]);
                float vs = float(vs_base[kv_slot]);
                float4 kv = float4(kc4[ulong(kv_slot) * 32ul + ulong(lane)]) * ks;
                float4 vv = float4(vc4[ulong(kv_slot) * 32ul + ulong(lane)]) * vs;
                if ((anc0 & bit) != 0u) {
                    int d0 = dep0 - dj;
                    float rp = (d0 < p.rel_extent && int(lane) < p.d_rel) ? (rel_bias[ulong(d0) * ulong(p.d_rel) + ulong(lane)] * rr0) : 0.0f;
                    float s = simd_sum(dot(qv0, kv) + rp) - sk0;
                    float mn = fmax(m0, s); float a = exp2(m0 - mn); float pr = exp2(s - mn);
                    l0 = l0 * a + pr; m0 = mn; o0 = fma(pr, vv, o0 * a);
                }
                if (nt > 1 && (anc1 & bit) != 0u) {
                    int d1 = dep1 - dj;
                    float rp = (d1 < p.rel_extent && int(lane) < p.d_rel) ? (rel_bias[ulong(d1) * ulong(p.d_rel) + ulong(lane)] * rr1) : 0.0f;
                    float s = simd_sum(dot(qv1, kv) + rp) - sk1;
                    float mn = fmax(m1, s); float a = exp2(m1 - mn); float pr = exp2(s - mn);
                    l1 = l1 * a + pr; m1 = mn; o1 = fma(pr, vv, o1 * a);
                }
                if (nt > 2 && (anc2 & bit) != 0u) {
                    int d2 = dep2 - dj;
                    float rp = (d2 < p.rel_extent && int(lane) < p.d_rel) ? (rel_bias[ulong(d2) * ulong(p.d_rel) + ulong(lane)] * rr2) : 0.0f;
                    float s = simd_sum(dot(qv2, kv) + rp) - sk2;
                    float mn = fmax(m2, s); float a = exp2(m2 - mn); float pr = exp2(s - mn);
                    l2 = l2 * a + pr; m2 = mn; o2 = fma(pr, vv, o2 * a);
                }
                if (nt > 3 && (anc3 & bit) != 0u) {
                    int d3 = dep3 - dj;
                    float rp = (d3 < p.rel_extent && int(lane) < p.d_rel) ? (rel_bias[ulong(d3) * ulong(p.d_rel) + ulong(lane)] * rr3) : 0.0f;
                    float s = simd_sum(dot(qv3, kv) + rp) - sk3;
                    float mn = fmax(m3, s); float a = exp2(m3 - mn); float pr = exp2(s - mn);
                    l3 = l3 * a + pr; m3 = mn; o3 = fma(pr, vv, o3 * a);
                }
            }
        }
    } else {
        const device half4* kc4 = reinterpret_cast<const device half4*>(k_cache) + head_slot_base * 32ul;
        const device half4* vc4 = reinterpret_cast<const device half4*>(v_cache) + head_slot_base * 32ul;
        int max_dep = max(max(dep0, dep1), max(dep2, dep3));
        int t_fast_lo = p.is_swa ? min(t_hi, max(t_lo, pos0 + max_dep - p.swa_window + 1)) : t_lo;
        int t_fast_hi = min(t_hi, max(t_fast_lo, pos0 - p.rel_extent));
        for (int t = t_lo + int(wid); t < t_fast_lo; t += 4) {
            int kv_slot = p.is_swa ? (t % p.max_ctx) : t;
            float4 kv = float4(kc4[ulong(kv_slot) * 32ul + ulong(lane)]);
            float4 vv = float4(vc4[ulong(kv_slot) * 32ul + ulong(lane)]);
            int d0 = pos0 + dep0 - t;
            if (d0 < p.swa_window) {
                float s = simd_sum(dot(qv0, kv)) - sk0;
                float mn = fmax(m0, s); float a = exp2(m0 - mn); float pr = exp2(s - mn);
                l0 = l0 * a + pr; m0 = mn; o0 = fma(pr, vv, o0 * a);
            }
            if (nt > 1) {
                int d1 = pos0 + dep1 - t;
                if (d1 < p.swa_window) {
                    float s = simd_sum(dot(qv1, kv)) - sk1;
                    float mn = fmax(m1, s); float a = exp2(m1 - mn); float pr = exp2(s - mn);
                    l1 = l1 * a + pr; m1 = mn; o1 = fma(pr, vv, o1 * a);
                }
            }
            if (nt > 2) {
                int d2 = pos0 + dep2 - t;
                if (d2 < p.swa_window) {
                    float s = simd_sum(dot(qv2, kv)) - sk2;
                    float mn = fmax(m2, s); float a = exp2(m2 - mn); float pr = exp2(s - mn);
                    l2 = l2 * a + pr; m2 = mn; o2 = fma(pr, vv, o2 * a);
                }
            }
            if (nt > 3) {
                int d3 = pos0 + dep3 - t;
                if (d3 < p.swa_window) {
                    float s = simd_sum(dot(qv3, kv)) - sk3;
                    float mn = fmax(m3, s); float a = exp2(m3 - mn); float pr = exp2(s - mn);
                    l3 = l3 * a + pr; m3 = mn; o3 = fma(pr, vv, o3 * a);
                }
            }
        }
        int f16_slot = p.is_swa ? ((t_fast_lo + int(wid)) % p.max_ctx) : (t_fast_lo + int(wid));
        for (int t = t_fast_lo + int(wid); t < t_fast_hi; t += 4) {
            int kv_slot = f16_slot;
            f16_slot += 4;
            if (p.is_swa && f16_slot >= p.max_ctx) f16_slot -= p.max_ctx;
            float4 kv = float4(kc4[ulong(kv_slot) * 32ul + ulong(lane)]);
            float4 vv = float4(vc4[ulong(kv_slot) * 32ul + ulong(lane)]);
            float s0 = simd_sum(dot(qv0, kv)) - sk0;
            if (s0 > m0) { float a0 = exp2(m0 - s0); l0 = l0 * a0 + 1.0f; m0 = s0; o0 = fma(o0, a0, vv); }
            else { float pr0 = exp2(s0 - m0); l0 += pr0; o0 = fma(pr0, vv, o0); }
            if (nt > 1) {
                float s1 = simd_sum(dot(qv1, kv)) - sk1;
                if (s1 > m1) { float a1 = exp2(m1 - s1); l1 = l1 * a1 + 1.0f; m1 = s1; o1 = fma(o1, a1, vv); }
                else { float pr1 = exp2(s1 - m1); l1 += pr1; o1 = fma(pr1, vv, o1); }
            }
            if (nt > 2) {
                float s2 = simd_sum(dot(qv2, kv)) - sk2;
                if (s2 > m2) { float a2 = exp2(m2 - s2); l2 = l2 * a2 + 1.0f; m2 = s2; o2 = fma(o2, a2, vv); }
                else { float pr2 = exp2(s2 - m2); l2 += pr2; o2 = fma(pr2, vv, o2); }
            }
            if (nt > 3) {
                float s3 = simd_sum(dot(qv3, kv)) - sk3;
                if (s3 > m3) { float a3 = exp2(m3 - s3); l3 = l3 * a3 + 1.0f; m3 = s3; o3 = fma(o3, a3, vv); }
                else { float pr3 = exp2(s3 - m3); l3 += pr3; o3 = fma(pr3, vv, o3); }
            }
        }
        for (int t = t_fast_hi + int(wid); t < t_hi; t += 4) {
            int kv_slot = p.is_swa ? (t % p.max_ctx) : t;
            float4 kv = float4(kc4[ulong(kv_slot) * 32ul + ulong(lane)]);
            float4 vv = float4(vc4[ulong(kv_slot) * 32ul + ulong(lane)]);
            int d0 = pos0 + dep0 - t;
            if (!p.is_swa || d0 < p.swa_window) {
                float rp = (d0 < p.rel_extent && int(lane) < p.d_rel) ? (rel_bias[ulong(d0) * ulong(p.d_rel) + ulong(lane)] * rr0) : 0.0f;
                float s = simd_sum(dot(qv0, kv) + rp) - sk0;
                float mn = fmax(m0, s); float a = exp2(m0 - mn); float pr = exp2(s - mn);
                l0 = l0 * a + pr; m0 = mn; o0 = fma(pr, vv, o0 * a);
            }
            if (nt > 1) {
                int d1 = pos0 + dep1 - t;
                if (!p.is_swa || d1 < p.swa_window) {
                    float rp = (d1 < p.rel_extent && int(lane) < p.d_rel) ? (rel_bias[ulong(d1) * ulong(p.d_rel) + ulong(lane)] * rr1) : 0.0f;
                    float s = simd_sum(dot(qv1, kv) + rp) - sk1;
                    float mn = fmax(m1, s); float a = exp2(m1 - mn); float pr = exp2(s - mn);
                    l1 = l1 * a + pr; m1 = mn; o1 = fma(pr, vv, o1 * a);
                }
            }
            if (nt > 2) {
                int d2 = pos0 + dep2 - t;
                if (!p.is_swa || d2 < p.swa_window) {
                    float rp = (d2 < p.rel_extent && int(lane) < p.d_rel) ? (rel_bias[ulong(d2) * ulong(p.d_rel) + ulong(lane)] * rr2) : 0.0f;
                    float s = simd_sum(dot(qv2, kv) + rp) - sk2;
                    float mn = fmax(m2, s); float a = exp2(m2 - mn); float pr = exp2(s - mn);
                    l2 = l2 * a + pr; m2 = mn; o2 = fma(pr, vv, o2 * a);
                }
            }
            if (nt > 3) {
                int d3 = pos0 + dep3 - t;
                if (!p.is_swa || d3 < p.swa_window) {
                    float rp = (d3 < p.rel_extent && int(lane) < p.d_rel) ? (rel_bias[ulong(d3) * ulong(p.d_rel) + ulong(lane)] * rr3) : 0.0f;
                    float s = simd_sum(dot(qv3, kv) + rp) - sk3;
                    float mn = fmax(m3, s); float a = exp2(m3 - mn); float pr = exp2(s - mn);
                    l3 = l3 * a + pr; m3 = mn; o3 = fma(pr, vv, o3 * a);
                }
            }
        }
        if (sp == 0) {
            for (int j = int(wid); j < p.B; j += 4) {
                uint bit = 1u << uint(j);
                int kv_slot = p.is_swa ? ((pos0 + j) % p.max_ctx) : (pos0 + j);
                int dj = tree_depth[j];
                float4 kv = float4(kc4[ulong(kv_slot) * 32ul + ulong(lane)]);
                float4 vv = float4(vc4[ulong(kv_slot) * 32ul + ulong(lane)]);
                if ((anc0 & bit) != 0u) {
                    int d0 = dep0 - dj;
                    float rp = (d0 < p.rel_extent && int(lane) < p.d_rel) ? (rel_bias[ulong(d0) * ulong(p.d_rel) + ulong(lane)] * rr0) : 0.0f;
                    float s = simd_sum(dot(qv0, kv) + rp) - sk0;
                    float mn = fmax(m0, s); float a = exp2(m0 - mn); float pr = exp2(s - mn);
                    l0 = l0 * a + pr; m0 = mn; o0 = fma(pr, vv, o0 * a);
                }
                if (nt > 1 && (anc1 & bit) != 0u) {
                    int d1 = dep1 - dj;
                    float rp = (d1 < p.rel_extent && int(lane) < p.d_rel) ? (rel_bias[ulong(d1) * ulong(p.d_rel) + ulong(lane)] * rr1) : 0.0f;
                    float s = simd_sum(dot(qv1, kv) + rp) - sk1;
                    float mn = fmax(m1, s); float a = exp2(m1 - mn); float pr = exp2(s - mn);
                    l1 = l1 * a + pr; m1 = mn; o1 = fma(pr, vv, o1 * a);
                }
                if (nt > 2 && (anc2 & bit) != 0u) {
                    int d2 = dep2 - dj;
                    float rp = (d2 < p.rel_extent && int(lane) < p.d_rel) ? (rel_bias[ulong(d2) * ulong(p.d_rel) + ulong(lane)] * rr2) : 0.0f;
                    float s = simd_sum(dot(qv2, kv) + rp) - sk2;
                    float mn = fmax(m2, s); float a = exp2(m2 - mn); float pr = exp2(s - mn);
                    l2 = l2 * a + pr; m2 = mn; o2 = fma(pr, vv, o2 * a);
                }
                if (nt > 3 && (anc3 & bit) != 0u) {
                    int d3 = dep3 - dj;
                    float rp = (d3 < p.rel_extent && int(lane) < p.d_rel) ? (rel_bias[ulong(d3) * ulong(p.d_rel) + ulong(lane)] * rr3) : 0.0f;
                    float s = simd_sum(dot(qv3, kv) + rp) - sk3;
                    float mn = fmax(m3, s); float a = exp2(m3 - mn); float pr = exp2(s - mn);
                    l3 = l3 * a + pr; m3 = mn; o3 = fma(pr, vv, o3 * a);
                }
            }
        }
    }

    threadgroup float sm_m[4][4];
    threadgroup float sm_l[4][4];
    threadgroup float sm_o[4][4][128];
    if (lane == 0u) {
        sm_m[0][wid] = m0; sm_l[0][wid] = l0;
        sm_m[1][wid] = m1; sm_l[1][wid] = l1;
        sm_m[2][wid] = m2; sm_l[2][wid] = l2;
        sm_m[3][wid] = m3; sm_l[3][wid] = l3;
    }
    reinterpret_cast<threadgroup float4*>(sm_o[0][wid])[lane] = o0;
    reinterpret_cast<threadgroup float4*>(sm_o[1][wid])[lane] = o1;
    reinterpret_cast<threadgroup float4*>(sm_o[2][wid])[lane] = o2;
    reinterpret_cast<threadgroup float4*>(sm_o[3][wid])[lane] = o3;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    int q_idx = int(wid);
    if (q_idx < nt) {
        int bt = bt0 + q_idx;
        int d0 = int(lane), d1 = int(lane) + 32, d2 = int(lane) + 64, d3 = int(lane) + 96;
        float gm = fmax(fmax(sm_m[q_idx][0], sm_m[q_idx][1]), fmax(sm_m[q_idx][2], sm_m[q_idx][3]));
        float gl = 0.0f, go0 = 0.0f, go1 = 0.0f, go2 = 0.0f, go3 = 0.0f;
        for (int w = 0; w < 4; ++w) {
            float ms = sm_m[q_idx][w];
            float sc = (ms > -1e29f) ? exp2(ms - gm) : 0.0f;
            gl += sm_l[q_idx][w] * sc;
            go0 = fma(sm_o[q_idx][w][d0], sc, go0);
            go1 = fma(sm_o[q_idx][w][d1], sc, go1);
            go2 = fma(sm_o[q_idx][w][d2], sc, go2);
            go3 = fma(sm_o[q_idx][w][d3], sc, go3);
        }
        ulong idx = (ulong(bt) * ulong(p.n_head) + ulong(h)) * ulong(p.n_splits) + ulong(sp);
        if (lane == 0u) { sk_m[idx] = gm; sk_l[idx] = gl; }
        device float* od = sk_o + idx * 128ul;
        od[d0] = go0; od[d1] = go1; od[d2] = go2; od[d3] = go3;
    }
}

kernel void mtl_attn_prefill4_splitk(
    const device float* Q [[buffer(0)]],
    const device float* R [[buffer(1)]],
    const device float* sinks [[buffer(2)]],
    const device float* rel_bias [[buffer(3)]],
    const device uchar* k_cache [[buffer(4)]],
    const device uchar* v_cache [[buffer(5)]],
    const device half* k_scale [[buffer(6)]],
    const device half* v_scale [[buffer(7)]],
    const device int* d_pos0 [[buffer(8)]],
    device float* sk_m [[buffer(9)]],
    device float* sk_l [[buffer(10)]],
    device float* sk_o [[buffer(11)]],
    constant AttnSplitKParams& p [[buffer(12)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    int h = int(tgid.x);
    int bt0 = int(tgid.y) * 4;
    int sp = int(tgid.z);
    if (h >= p.n_head || bt0 >= p.B || sp >= p.n_splits) return;
    int nt = min(4, p.B - bt0);
    int kv_h = h / (p.n_head / p.n_head_kv);
    uint wid = tid >> 5;
    uint lane = tid & 31u;
    int q_dim = p.n_head * p.dh;
    int r_dim = p.n_head * p.d_rel;
    constexpr float LOG2E = 1.44269504f;
    float q_scale = rsqrt(float(p.dh)) * LOG2E;

    int pos0 = *d_pos0;
    int p0 = pos0 + bt0;
    int p_last = p0 + nt - 1;
    int t_start = p.is_swa ? max(0, p0 - p.swa_window + 1) : 0;
    int t_end = p_last + 1;
    int len = max(0, t_end - t_start);
    int chunk = (len + p.n_splits - 1) / p.n_splits;
    int t_lo = t_start + sp * chunk;
    int t_hi = min(t_end, t_lo + chunk);
    if (sp > 0 && t_lo >= t_hi) {
        if (int(wid) < nt) {
            int bt = bt0 + int(wid);
            ulong idx = (ulong(bt) * ulong(p.n_head) + ulong(h)) * ulong(p.n_splits) + ulong(sp);
            if (lane == 0u) { sk_m[idx] = -1e30f; sk_l[idx] = 0.0f; }
            device float* od = sk_o + idx * 128ul;
            od[lane] = 0.0f; od[lane + 32u] = 0.0f; od[lane + 64u] = 0.0f; od[lane + 96u] = 0.0f;
        }
        return;
    }

    ulong head_slot_base = ulong(kv_h) * ulong(p.max_ctx);
    int bt1 = bt0 + min(1, nt - 1);
    int bt2 = bt0 + min(2, nt - 1);
    int bt3 = bt0 + min(3, nt - 1);
    float4 qv0 = reinterpret_cast<const device float4*>(Q + ulong(bt0) * ulong(q_dim) + ulong(h) * 128ul)[lane] * q_scale;
    float4 qv1 = reinterpret_cast<const device float4*>(Q + ulong(bt1) * ulong(q_dim) + ulong(h) * 128ul)[lane] * q_scale;
    float4 qv2 = reinterpret_cast<const device float4*>(Q + ulong(bt2) * ulong(q_dim) + ulong(h) * 128ul)[lane] * q_scale;
    float4 qv3 = reinterpret_cast<const device float4*>(Q + ulong(bt3) * ulong(q_dim) + ulong(h) * 128ul)[lane] * q_scale;

    float rr0 = (int(lane) < p.d_rel) ? (R[ulong(bt0) * ulong(r_dim) + ulong(h) * ulong(p.d_rel) + ulong(lane)] * LOG2E) : 0.0f;
    float rr1 = (int(lane) < p.d_rel) ? (R[ulong(bt1) * ulong(r_dim) + ulong(h) * ulong(p.d_rel) + ulong(lane)] * LOG2E) : 0.0f;
    float rr2 = (int(lane) < p.d_rel) ? (R[ulong(bt2) * ulong(r_dim) + ulong(h) * ulong(p.d_rel) + ulong(lane)] * LOG2E) : 0.0f;
    float rr3 = (int(lane) < p.d_rel) ? (R[ulong(bt3) * ulong(r_dim) + ulong(h) * ulong(p.d_rel) + ulong(lane)] * LOG2E) : 0.0f;

    float sk0 = sinks[ulong(bt0) * ulong(p.n_head) + ulong(h)] * LOG2E;
    float sk1 = sinks[ulong(bt1) * ulong(p.n_head) + ulong(h)] * LOG2E;
    float sk2 = sinks[ulong(bt2) * ulong(p.n_head) + ulong(h)] * LOG2E;
    float sk3 = sinks[ulong(bt3) * ulong(p.n_head) + ulong(h)] * LOG2E;

    bool init_sink = (sp == 0 && wid == 0u);
    float m0 = init_sink ? 0.0f : -1e30f, l0 = init_sink ? 1.0f : 0.0f;
    float m1 = init_sink ? 0.0f : -1e30f, l1 = init_sink ? 1.0f : 0.0f;
    float m2 = init_sink ? 0.0f : -1e30f, l2 = init_sink ? 1.0f : 0.0f;
    float m3 = init_sink ? 0.0f : -1e30f, l3 = init_sink ? 1.0f : 0.0f;
    float4 o0(0.0f), o1(0.0f), o2(0.0f), o3(0.0f);

    if (p.is_q8kv) {
        const device char4* kc4 = reinterpret_cast<const device char4*>(k_cache) + head_slot_base * 32ul;
        const device char4* vc4 = reinterpret_cast<const device char4*>(v_cache) + head_slot_base * 32ul;
        const device half* ks_base = k_scale + head_slot_base;
        const device half* vs_base = v_scale + head_slot_base;
        int t_fast_end = p.is_swa ? t_lo : min(t_hi, max(t_lo, p0 - p.rel_extent));
        for (int t = t_lo + int(wid); t < t_fast_end; t += 4) {
            float ks = float(ks_base[t]);
            float vs = float(vs_base[t]);
            float4 kv = float4(kc4[ulong(t) * 32ul + ulong(lane)]) * ks;
            float4 vv = float4(vc4[ulong(t) * 32ul + ulong(lane)]) * vs;
            float s0 = simd_sum(dot(qv0, kv)) - sk0;
            if (s0 > m0) { float a0 = exp2(m0 - s0); l0 = l0 * a0 + 1.0f; m0 = s0; o0 = fma(o0, a0, vv); }
            else { float pr0 = exp2(s0 - m0); l0 += pr0; o0 = fma(pr0, vv, o0); }
            if (nt > 1) {
                float s1 = simd_sum(dot(qv1, kv)) - sk1;
                if (s1 > m1) { float a1 = exp2(m1 - s1); l1 = l1 * a1 + 1.0f; m1 = s1; o1 = fma(o1, a1, vv); }
                else { float pr1 = exp2(s1 - m1); l1 += pr1; o1 = fma(pr1, vv, o1); }
            }
            if (nt > 2) {
                float s2 = simd_sum(dot(qv2, kv)) - sk2;
                if (s2 > m2) { float a2 = exp2(m2 - s2); l2 = l2 * a2 + 1.0f; m2 = s2; o2 = fma(o2, a2, vv); }
                else { float pr2 = exp2(s2 - m2); l2 += pr2; o2 = fma(pr2, vv, o2); }
            }
            if (nt > 3) {
                float s3 = simd_sum(dot(qv3, kv)) - sk3;
                if (s3 > m3) { float a3 = exp2(m3 - s3); l3 = l3 * a3 + 1.0f; m3 = s3; o3 = fma(o3, a3, vv); }
                else { float pr3 = exp2(s3 - m3); l3 += pr3; o3 = fma(pr3, vv, o3); }
            }
        }
        for (int t = t_fast_end + int(wid); t < t_hi; t += 4) {
            int kv_slot = p.is_swa ? (t % p.max_ctx) : t;
            float ks = float(ks_base[kv_slot]);
            float vs = float(vs_base[kv_slot]);
            float4 kv = float4(kc4[ulong(kv_slot) * 32ul + ulong(lane)]) * ks;
            float4 vv = float4(vc4[ulong(kv_slot) * 32ul + ulong(lane)]) * vs;
            int d0 = p0 - t;
            if (d0 >= 0 && (!p.is_swa || d0 < p.swa_window)) {
                float rp = (d0 < p.rel_extent && int(lane) < p.d_rel) ? (rel_bias[ulong(d0) * ulong(p.d_rel) + ulong(lane)] * rr0) : 0.0f;
                float s = simd_sum(dot(qv0, kv) + rp) - sk0;
                float mn = fmax(m0, s); float a = exp2(m0 - mn); float pr = exp2(s - mn);
                l0 = l0 * a + pr; m0 = mn; o0 = fma(pr, vv, o0 * a);
            }
            if (nt > 1) {
                int d1 = p0 + 1 - t;
                if (d1 >= 0 && (!p.is_swa || d1 < p.swa_window)) {
                    float rp = (d1 < p.rel_extent && int(lane) < p.d_rel) ? (rel_bias[ulong(d1) * ulong(p.d_rel) + ulong(lane)] * rr1) : 0.0f;
                    float s = simd_sum(dot(qv1, kv) + rp) - sk1;
                    float mn = fmax(m1, s); float a = exp2(m1 - mn); float pr = exp2(s - mn);
                    l1 = l1 * a + pr; m1 = mn; o1 = fma(pr, vv, o1 * a);
                }
            }
            if (nt > 2) {
                int d2 = p0 + 2 - t;
                if (d2 >= 0 && (!p.is_swa || d2 < p.swa_window)) {
                    float rp = (d2 < p.rel_extent && int(lane) < p.d_rel) ? (rel_bias[ulong(d2) * ulong(p.d_rel) + ulong(lane)] * rr2) : 0.0f;
                    float s = simd_sum(dot(qv2, kv) + rp) - sk2;
                    float mn = fmax(m2, s); float a = exp2(m2 - mn); float pr = exp2(s - mn);
                    l2 = l2 * a + pr; m2 = mn; o2 = fma(pr, vv, o2 * a);
                }
            }
            if (nt > 3) {
                int d3 = p0 + 3 - t;
                if (d3 >= 0 && (!p.is_swa || d3 < p.swa_window)) {
                    float rp = (d3 < p.rel_extent && int(lane) < p.d_rel) ? (rel_bias[ulong(d3) * ulong(p.d_rel) + ulong(lane)] * rr3) : 0.0f;
                    float s = simd_sum(dot(qv3, kv) + rp) - sk3;
                    float mn = fmax(m3, s); float a = exp2(m3 - mn); float pr = exp2(s - mn);
                    l3 = l3 * a + pr; m3 = mn; o3 = fma(pr, vv, o3 * a);
                }
            }
        }
    } else {
        const device half4* kc4 = reinterpret_cast<const device half4*>(k_cache) + head_slot_base * 32ul;
        const device half4* vc4 = reinterpret_cast<const device half4*>(v_cache) + head_slot_base * 32ul;
        for (int t = t_lo + int(wid); t < t_hi; t += 4) {
            int kv_slot = p.is_swa ? (t % p.max_ctx) : t;
            float4 kv = float4(kc4[ulong(kv_slot) * 32ul + ulong(lane)]);
            float4 vv = float4(vc4[ulong(kv_slot) * 32ul + ulong(lane)]);
            int d0 = p0 - t;
            if (d0 >= 0 && (!p.is_swa || d0 < p.swa_window)) {
                float rp = (d0 < p.rel_extent && int(lane) < p.d_rel) ? (rel_bias[ulong(d0) * ulong(p.d_rel) + ulong(lane)] * rr0) : 0.0f;
                float s = simd_sum(dot(qv0, kv) + rp) - sk0;
                float mn = fmax(m0, s); float a = exp2(m0 - mn); float pr = exp2(s - mn);
                l0 = l0 * a + pr; m0 = mn; o0 = fma(pr, vv, o0 * a);
            }
            if (nt > 1) {
                int d1 = p0 + 1 - t;
                if (d1 >= 0 && (!p.is_swa || d1 < p.swa_window)) {
                    float rp = (d1 < p.rel_extent && int(lane) < p.d_rel) ? (rel_bias[ulong(d1) * ulong(p.d_rel) + ulong(lane)] * rr1) : 0.0f;
                    float s = simd_sum(dot(qv1, kv) + rp) - sk1;
                    float mn = fmax(m1, s); float a = exp2(m1 - mn); float pr = exp2(s - mn);
                    l1 = l1 * a + pr; m1 = mn; o1 = fma(pr, vv, o1 * a);
                }
            }
            if (nt > 2) {
                int d2 = p0 + 2 - t;
                if (d2 >= 0 && (!p.is_swa || d2 < p.swa_window)) {
                    float rp = (d2 < p.rel_extent && int(lane) < p.d_rel) ? (rel_bias[ulong(d2) * ulong(p.d_rel) + ulong(lane)] * rr2) : 0.0f;
                    float s = simd_sum(dot(qv2, kv) + rp) - sk2;
                    float mn = fmax(m2, s); float a = exp2(m2 - mn); float pr = exp2(s - mn);
                    l2 = l2 * a + pr; m2 = mn; o2 = fma(pr, vv, o2 * a);
                }
            }
            if (nt > 3) {
                int d3 = p0 + 3 - t;
                if (d3 >= 0 && (!p.is_swa || d3 < p.swa_window)) {
                    float rp = (d3 < p.rel_extent && int(lane) < p.d_rel) ? (rel_bias[ulong(d3) * ulong(p.d_rel) + ulong(lane)] * rr3) : 0.0f;
                    float s = simd_sum(dot(qv3, kv) + rp) - sk3;
                    float mn = fmax(m3, s); float a = exp2(m3 - mn); float pr = exp2(s - mn);
                    l3 = l3 * a + pr; m3 = mn; o3 = fma(pr, vv, o3 * a);
                }
            }
        }
    }

    threadgroup float sm_m[4][4];
    threadgroup float sm_l[4][4];
    threadgroup float sm_o[4][4][128];
    if (lane == 0u) {
        sm_m[0][wid] = m0; sm_l[0][wid] = l0;
        sm_m[1][wid] = m1; sm_l[1][wid] = l1;
        sm_m[2][wid] = m2; sm_l[2][wid] = l2;
        sm_m[3][wid] = m3; sm_l[3][wid] = l3;
    }
    reinterpret_cast<threadgroup float4*>(sm_o[0][wid])[lane] = o0;
    reinterpret_cast<threadgroup float4*>(sm_o[1][wid])[lane] = o1;
    reinterpret_cast<threadgroup float4*>(sm_o[2][wid])[lane] = o2;
    reinterpret_cast<threadgroup float4*>(sm_o[3][wid])[lane] = o3;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    int q_idx = int(wid);
    if (q_idx < nt) {
        int bt = bt0 + q_idx;
        int d0 = int(lane), d1 = int(lane) + 32, d2 = int(lane) + 64, d3 = int(lane) + 96;
        float gm = fmax(fmax(sm_m[q_idx][0], sm_m[q_idx][1]), fmax(sm_m[q_idx][2], sm_m[q_idx][3]));
        float gl = 0.0f, go0 = 0.0f, go1 = 0.0f, go2 = 0.0f, go3 = 0.0f;
        for (int w = 0; w < 4; ++w) {
            float ms = sm_m[q_idx][w];
            float sc = (ms > -1e29f) ? exp2(ms - gm) : 0.0f;
            gl += sm_l[q_idx][w] * sc;
            go0 = fma(sm_o[q_idx][w][d0], sc, go0);
            go1 = fma(sm_o[q_idx][w][d1], sc, go1);
            go2 = fma(sm_o[q_idx][w][d2], sc, go2);
            go3 = fma(sm_o[q_idx][w][d3], sc, go3);
        }
        ulong idx = (ulong(bt) * ulong(p.n_head) + ulong(h)) * ulong(p.n_splits) + ulong(sp);
        if (lane == 0u) { sk_m[idx] = gm; sk_l[idx] = gl; }
        device float* od = sk_o + idx * 128ul;
        od[d0] = go0; od[d1] = go1; od[d2] = go2; od[d3] = go3;
    }
}

kernel void mtl_attn_splitk_reduce(
    const device float* sk_m [[buffer(0)]],
    const device float* sk_l [[buffer(1)]],
    const device float* sk_o [[buffer(2)]],
    const device float* gate [[buffer(3)]],
    device uchar* out_buf [[buffer(4)]],
    constant AttnSplitKParams& p [[buffer(5)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_threadgroup]]
) {
    int h = int(tgid.x);
    int bt = int(tgid.y);
    if (h >= p.n_head || bt >= p.B) return;
    ulong base = (ulong(bt) * ulong(p.n_head) + ulong(h)) * ulong(p.n_splits);
    float gm = -1e30f;
    for (int s = 0; s < p.n_splits; ++s) gm = fmax(gm, sk_m[base + ulong(s)]);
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
        if (p.has_gate) {
            float4 gv = reinterpret_cast<const device float4*>(gate + ulong(bt) * ulong(q_dim) + ulong(h) * 128ul)[lane];
            res /= (float4(1.0f) + exp(-gv));
        }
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
    if (p.has_gate) {
        const device float* gh = gate + ulong(bt) * ulong(q_dim) + ulong(h) * 128ul;
        r0 /= (1.0f + exp(-gh[d0]));
        r1 /= (1.0f + exp(-gh[d1]));
        r2 /= (1.0f + exp(-gh[d2]));
        r3 /= (1.0f + exp(-gh[d3]));
    }
    int nblk = q_dim >> 5;
    device q8_1_blk* dst = reinterpret_cast<device q8_1_blk*>(out_buf) + ulong(bt) * ulong(nblk) + ulong(h) * 4ul;
    store_q8_1_from_simd(r0, lane, dst + 0);
    store_q8_1_from_simd(r1, lane, dst + 1);
    store_q8_1_from_simd(r2, lane, dst + 2);
    store_q8_1_from_simd(r3, lane, dst + 3);
}
