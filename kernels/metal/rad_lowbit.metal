struct RadLlmLowBitParams { int n; int k; int B; };
struct RadLlmQ2GuParams { int n_ff; int k_dim; int act_kind; };
struct RadLlmQ2QkvParams { int n_q; int n_kv; int k_dim; };

kernel void mtl_rad_llm_q1_0_dequant_f16(
    const device uchar* W [[buffer(0)]],
    device half* dst [[buffer(1)]],
    constant RadLlmLowBitParams& p [[buffer(2)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]])
{
    int row = int(tgid);
    if (row >= p.n) return;
    int nblk = p.k >> 7;
    const device uchar* wrow = W + ulong(row) * ulong(nblk) * 18ul;
    device half4* drow = reinterpret_cast<device half4*>(dst + ulong(row) * ulong(p.k));
    int total_u16 = nblk * 8;
    for (int idx = int(tid); idx < total_u16; idx += 128) {
        int bi = idx >> 3;
        int sub = idx & 7;
        const device ushort* bp16 = reinterpret_cast<const device ushort*>(wrow + ulong(bi) * 18ul);
        ushort d_bits = bp16[0];
        uint w16 = uint(bp16[1 + sub]);
        uint nw = ~w16;
        ulong doff = ulong(bi) * 32ul + ulong(sub) * 4ul;
        ushort4 s0 = ushort4((nw << 15) & 0x8000u, (nw << 14) & 0x8000u, (nw << 13) & 0x8000u, (nw << 12) & 0x8000u);
        ushort4 s1 = ushort4((nw << 11) & 0x8000u, (nw << 10) & 0x8000u, (nw << 9) & 0x8000u, (nw << 8) & 0x8000u);
        ushort4 s2 = ushort4((nw << 7) & 0x8000u, (nw << 6) & 0x8000u, (nw << 5) & 0x8000u, (nw << 4) & 0x8000u);
        ushort4 s3 = ushort4((nw << 3) & 0x8000u, (nw << 2) & 0x8000u, (nw << 1) & 0x8000u, nw & 0x8000u);
        ushort4 dv = ushort4(d_bits);
        drow[doff + 0] = as_type<half4>(dv ^ s0);
        drow[doff + 1] = as_type<half4>(dv ^ s1);
        drow[doff + 2] = as_type<half4>(dv ^ s2);
        drow[doff + 3] = as_type<half4>(dv ^ s3);
    }
}

kernel void mtl_rad_llm_q2_0_dequant_f16(
    const device uchar* W [[buffer(0)]],
    device half* dst [[buffer(1)]],
    constant RadLlmLowBitParams& p [[buffer(2)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]])
{
    int row = int(tgid);
    if (row >= p.n) return;
    int nblk = p.k >> 6;
    const device uchar* wrow = W + ulong(row) * ulong(nblk) * 18ul;
    device half4* drow = reinterpret_cast<device half4*>(dst + ulong(row) * ulong(p.k));
    int total_u16 = nblk * 8;
    for (int idx = int(tid); idx < total_u16; idx += 128) {
        int bi = idx >> 3;
        int sub = idx & 7;
        const device ushort* bp16 = reinterpret_cast<const device ushort*>(wrow + ulong(bi) * 18ul);
        half d = as_type<half>(bp16[0]);
        uint w16 = uint(bp16[1 + sub]);
        ulong doff = ulong(bi) * 16ul + ulong(sub) * 2ul;
        half4 wv0 = half4(int(w16 & 3u) - 1, int((w16 >> 2) & 3u) - 1, int((w16 >> 4) & 3u) - 1, int((w16 >> 6) & 3u) - 1);
        half4 wv1 = half4(int((w16 >> 8) & 3u) - 1, int((w16 >> 10) & 3u) - 1, int((w16 >> 12) & 3u) - 1, int((w16 >> 14) & 3u) - 1);
        drow[doff + 0] = wv0 * d;
        drow[doff + 1] = wv1 * d;
    }
}

kernel void mtl_rad_llm_gemm_q1_0(
    const device uchar* W [[buffer(0)]],
    const device float* X [[buffer(1)]],
    device float* Y [[buffer(2)]],
    constant RadLlmLowBitParams& p [[buffer(3)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    int row = int(tgid.x) * 4 + int(sg);
    int bt = int(tgid.y);
    if (row >= p.n || bt >= p.B) return;
    int nblk = p.k >> 7;
    const device uchar* wrow = W + ulong(row) * ulong(nblk) * 18ul;
    const device float4* x4 = reinterpret_cast<const device float4*>(X + ulong(bt) * ulong(p.k));
    int sub = int(lane & 7u);
    int bi0 = int(lane >> 3u);
    float acc = 0.0f;
    for (int bi = bi0; bi < nblk; bi += 4) {
        const device ushort* bp = reinterpret_cast<const device ushort*>(wrow + ulong(bi) * 18ul);
        float d = float(as_type<half>(bp[0]));
        uint nw = ~uint(bp[1 + sub]);
        const device float4* xb = x4 + ulong(bi) * 32ul + ulong(sub) * 4ul;
        uint4 m0 = uint4(nw << 31, nw << 30, nw << 29, nw << 28) & 0x80000000u;
        uint4 m1 = uint4(nw << 27, nw << 26, nw << 25, nw << 24) & 0x80000000u;
        uint4 m2 = uint4(nw << 23, nw << 22, nw << 21, nw << 20) & 0x80000000u;
        uint4 m3 = uint4(nw << 19, nw << 18, nw << 17, nw << 16) & 0x80000000u;
        float4 s = (as_type<float4>(as_type<uint4>(xb[0]) ^ m0) + as_type<float4>(as_type<uint4>(xb[1]) ^ m1))
                 + (as_type<float4>(as_type<uint4>(xb[2]) ^ m2) + as_type<float4>(as_type<uint4>(xb[3]) ^ m3));
        acc = fma((s.x + s.y) + (s.z + s.w), d, acc);
    }
    acc = simd_sum(acc);
    if (lane == 0u) Y[ulong(bt) * ulong(p.n) + ulong(row)] = acc;
}

kernel void mtl_rad_llm_gemm_q1_0_multi(
    const device uchar* W [[buffer(0)]],
    const device float* X [[buffer(1)]],
    device float* Y [[buffer(2)]],
    constant RadLlmLowBitParams& p [[buffer(3)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    int row = int(tgid.x) * 4 + int(sg);
    int bt0 = int(tgid.y) * 8;
    if (row >= p.n || bt0 >= p.B) return;
    int cnt = min(8, p.B - bt0);
    int nblk = p.k >> 7;
    const device uchar* wrow = W + ulong(row) * ulong(nblk) * 18ul;
    int sub = int(lane & 7u);
    int bi0 = int(lane >> 3u);
    float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    ulong k4 = ulong(p.k >> 2);
    const device float4* xbase = reinterpret_cast<const device float4*>(X) + ulong(bt0) * k4;
    for (int bi = bi0; bi < nblk; bi += 4) {
        const device ushort* bp = reinterpret_cast<const device ushort*>(wrow + ulong(bi) * 18ul);
        float d = float(as_type<half>(bp[0]));
        uint nw = ~uint(bp[1 + sub]);
        uint4 m0 = uint4(nw << 31, nw << 30, nw << 29, nw << 28) & 0x80000000u;
        uint4 m1 = uint4(nw << 27, nw << 26, nw << 25, nw << 24) & 0x80000000u;
        uint4 m2 = uint4(nw << 23, nw << 22, nw << 21, nw << 20) & 0x80000000u;
        uint4 m3 = uint4(nw << 19, nw << 18, nw << 17, nw << 16) & 0x80000000u;
        ulong boff = ulong(bi) * 32ul + ulong(sub) * 4ul;
        for (int t = 0; t < cnt; ++t) {
            const device float4* xb = xbase + ulong(t) * k4 + boff;
            float4 s = (as_type<float4>(as_type<uint4>(xb[0]) ^ m0) + as_type<float4>(as_type<uint4>(xb[1]) ^ m1))
                     + (as_type<float4>(as_type<uint4>(xb[2]) ^ m2) + as_type<float4>(as_type<uint4>(xb[3]) ^ m3));
            acc[t] = fma((s.x + s.y) + (s.z + s.w), d, acc[t]);
        }
    }
    for (int t = 0; t < cnt; ++t) {
        float v = simd_sum(acc[t]);
        if (lane == 0u) Y[ulong(bt0 + t) * ulong(p.n) + ulong(row)] = v;
    }
}

inline float mtl_q2_sub_dot_h(const device ushort* bp, int sub, half4 x0, half4 x1, half4 x2, half4 x3, float xsum) {
    float d = float(as_type<half>(bp[0]));
    uint w0 = uint(bp[1 + sub * 2]);
    uint w1 = uint(bp[2 + sub * 2]);
    half4 q0 = half4(w0 & 3u, (w0 >> 2) & 3u, (w0 >> 4) & 3u, (w0 >> 6) & 3u);
    half4 q1 = half4((w0 >> 8) & 3u, (w0 >> 10) & 3u, (w0 >> 12) & 3u, (w0 >> 14) & 3u);
    half4 q2 = half4(w1 & 3u, (w1 >> 2) & 3u, (w1 >> 4) & 3u, (w1 >> 6) & 3u);
    half4 q3 = half4((w1 >> 8) & 3u, (w1 >> 10) & 3u, (w1 >> 12) & 3u, (w1 >> 14) & 3u);
    half4 s = fma(x0, q0, fma(x1, q1, fma(x2, q2, x3 * q3)));
    return ((float(s.x) + float(s.y)) + (float(s.z) + float(s.w)) - xsum) * d;
}

kernel void mtl_rad_llm_gemm_q2_0(
    const device uchar* W [[buffer(0)]],
    const device float* X [[buffer(1)]],
    device float* Y [[buffer(2)]],
    constant RadLlmLowBitParams& p [[buffer(3)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    int bt = int(tgid.y);
    int row0 = int(tgid.x) * 8 + int(sg) * 2;
    if (row0 >= p.n || bt >= p.B) return;
    int row1 = row0 + 1;
    bool has1 = (row1 < p.n);
    int nblk = p.k >> 6;
    ulong rbytes = ulong(nblk) * 18ul;
    const device uchar* wr0 = W + ulong(row0) * rbytes;
    const device uchar* wr1 = W + ulong(has1 ? row1 : row0) * rbytes;
    const device float4* x4 = reinterpret_cast<const device float4*>(X + ulong(bt) * ulong(p.k));
    int sub = int(lane & 3u);
    int bi0 = int(lane >> 2u);
    float acc0 = 0.0f;
    float acc1 = 0.0f;
    for (int bi = bi0; bi < nblk; bi += 8) {
        const device float4* xb = x4 + ulong(bi) * 16ul + ulong(sub) * 4ul;
        half4 x0 = half4(xb[0]), x1 = half4(xb[1]), x2 = half4(xb[2]), x3 = half4(xb[3]);
        half4 xs = (x0 + x1) + (x2 + x3);
        float xsum = (float(xs.x) + float(xs.y)) + (float(xs.z) + float(xs.w));
        const device ushort* bp0 = reinterpret_cast<const device ushort*>(wr0 + ulong(bi) * 18ul);
        acc0 += mtl_q2_sub_dot_h(bp0, sub, x0, x1, x2, x3, xsum);
        if (has1) {
            const device ushort* bp1 = reinterpret_cast<const device ushort*>(wr1 + ulong(bi) * 18ul);
            acc1 += mtl_q2_sub_dot_h(bp1, sub, x0, x1, x2, x3, xsum);
        }
    }
    acc0 = simd_sum(acc0);
    acc1 = simd_sum(acc1);
    if (lane == 0u) {
        ulong yb = ulong(bt) * ulong(p.n);
        Y[yb + ulong(row0)] = acc0;
        if (has1) Y[yb + ulong(row1)] = acc1;
    }
}

kernel void mtl_rad_llm_gu_act_q2_0_b1(
    const device uchar* Wg [[buffer(0)]],
    const device uchar* Wu [[buffer(1)]],
    const device float* X [[buffer(2)]],
    device float* out [[buffer(3)]],
    constant RadLlmQ2GuParams& p [[buffer(4)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    int row0 = int(tgid) * 8 + int(sg) * 2;
    if (row0 >= p.n_ff) return;
    int row1 = row0 + 1;
    bool has1 = (row1 < p.n_ff);
    int nblk = p.k_dim >> 6;
    ulong rbytes = ulong(nblk) * 18ul;
    const device uchar* wgr0 = Wg + ulong(row0) * rbytes;
    const device uchar* wur0 = Wu + ulong(row0) * rbytes;
    const device uchar* wgr1 = Wg + ulong(has1 ? row1 : row0) * rbytes;
    const device uchar* wur1 = Wu + ulong(has1 ? row1 : row0) * rbytes;
    const device float4* x4 = reinterpret_cast<const device float4*>(X);
    int sub = int(lane & 3u);
    int bi0 = int(lane >> 2u);
    float ag0 = 0.0f, au0 = 0.0f;
    float ag1 = 0.0f, au1 = 0.0f;
    for (int bi = bi0; bi < nblk; bi += 8) {
        const device float4* xb = x4 + ulong(bi) * 16ul + ulong(sub) * 4ul;
        half4 x0 = half4(xb[0]), x1 = half4(xb[1]), x2 = half4(xb[2]), x3 = half4(xb[3]);
        half4 xs = (x0 + x1) + (x2 + x3);
        float xsum = (float(xs.x) + float(xs.y)) + (float(xs.z) + float(xs.w));
        ag0 += mtl_q2_sub_dot_h(reinterpret_cast<const device ushort*>(wgr0 + ulong(bi) * 18ul), sub, x0, x1, x2, x3, xsum);
        au0 += mtl_q2_sub_dot_h(reinterpret_cast<const device ushort*>(wur0 + ulong(bi) * 18ul), sub, x0, x1, x2, x3, xsum);
        if (has1) {
            ag1 += mtl_q2_sub_dot_h(reinterpret_cast<const device ushort*>(wgr1 + ulong(bi) * 18ul), sub, x0, x1, x2, x3, xsum);
            au1 += mtl_q2_sub_dot_h(reinterpret_cast<const device ushort*>(wur1 + ulong(bi) * 18ul), sub, x0, x1, x2, x3, xsum);
        }
    }
    ag0 = simd_sum(ag0);
    au0 = simd_sum(au0);
    ag1 = simd_sum(ag1);
    au1 = simd_sum(au1);
    if (lane == 0u) {
        float act0 = (p.act_kind == 1)
            ? (0.5f * ag0 * (1.0f + tanh(0.7978845608f * (ag0 + 0.044715f * ag0 * ag0 * ag0))))
            : (ag0 / (1.0f + exp(-ag0)));
        out[row0] = act0 * au0;
        if (has1) {
            float act1 = (p.act_kind == 1)
                ? (0.5f * ag1 * (1.0f + tanh(0.7978845608f * (ag1 + 0.044715f * ag1 * ag1 * ag1))))
                : (ag1 / (1.0f + exp(-ag1)));
            out[row1] = act1 * au1;
        }
    }
}

kernel void mtl_rad_llm_qkv_q2_0_b1(
    const device uchar* Wq [[buffer(0)]],
    const device uchar* Wk [[buffer(1)]],
    const device uchar* Wv [[buffer(2)]],
    const device float* X [[buffer(3)]],
    device float* Q_out [[buffer(4)]],
    device float* K_out [[buffer(5)]],
    device float* V_out [[buffer(6)]],
    constant RadLlmQ2QkvParams& p [[buffer(7)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    int nt_q = (p.n_q + 7) >> 3;
    int nt_kv = (p.n_kv + 7) >> 3;
    int gid = int(tgid);
    const device uchar* W;
    device float* Y;
    int n_out;
    int tile;
    if (gid < nt_q) {
        W = Wq; Y = Q_out; n_out = p.n_q; tile = gid;
    } else if (gid < nt_q + nt_kv) {
        W = Wk; Y = K_out; n_out = p.n_kv; tile = gid - nt_q;
    } else {
        W = Wv; Y = V_out; n_out = p.n_kv; tile = gid - nt_q - nt_kv;
    }
    int row0 = tile * 8 + int(sg) * 2;
    if (row0 >= n_out) return;
    int row1 = row0 + 1;
    bool has1 = (row1 < n_out);
    int nblk = p.k_dim >> 6;
    ulong rbytes = ulong(nblk) * 18ul;
    const device uchar* wr0 = W + ulong(row0) * rbytes;
    const device uchar* wr1 = W + ulong(has1 ? row1 : row0) * rbytes;
    const device float4* x4 = reinterpret_cast<const device float4*>(X);
    int sub = int(lane & 3u);
    int bi0 = int(lane >> 2u);
    float acc0 = 0.0f;
    float acc1 = 0.0f;
    for (int bi = bi0; bi < nblk; bi += 8) {
        const device float4* xb = x4 + ulong(bi) * 16ul + ulong(sub) * 4ul;
        half4 x0 = half4(xb[0]), x1 = half4(xb[1]), x2 = half4(xb[2]), x3 = half4(xb[3]);
        half4 xs = (x0 + x1) + (x2 + x3);
        float xsum = (float(xs.x) + float(xs.y)) + (float(xs.z) + float(xs.w));
        const device ushort* bp0 = reinterpret_cast<const device ushort*>(wr0 + ulong(bi) * 18ul);
        acc0 += mtl_q2_sub_dot_h(bp0, sub, x0, x1, x2, x3, xsum);
        if (has1) {
            const device ushort* bp1 = reinterpret_cast<const device ushort*>(wr1 + ulong(bi) * 18ul);
            acc1 += mtl_q2_sub_dot_h(bp1, sub, x0, x1, x2, x3, xsum);
        }
    }
    acc0 = simd_sum(acc0);
    acc1 = simd_sum(acc1);
    if (lane == 0u) {
        Y[row0] = acc0;
        if (has1) Y[row1] = acc1;
    }
}

kernel void mtl_attn_b1_splitk(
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
    int sp = int(tgid.z);
    if (h >= p.n_head || sp >= p.n_splits) return;
    int pos = *d_pos0;
    int t_start = p.is_swa ? max(0, pos - p.swa_window + 1) : 0;
    int t_end = pos + 1;
    int len = max(0, t_end - t_start);
    int eff_splits = (len <= 128) ? 1 : p.n_splits;
    int chunk = (len + eff_splits - 1) / eff_splits;
    int t_lo = (sp < eff_splits) ? (t_start + sp * chunk) : t_end;
    int t_hi = min(t_end, t_lo + chunk);
    ulong out_idx = ulong(h) * ulong(p.n_splits) + ulong(sp);
    if (sp > 0 && t_lo >= t_hi) {
        if (tid == 0u) {
            sk_m[out_idx] = -1e30f;
            sk_l[out_idx] = 0.0f;
        }
        return;
    }

    uint wid = tid >> 5;
    uint lane = tid & 31u;
    int kv_h = h / (p.n_head / p.n_head_kv);
    constexpr float LOG2E = 1.44269504f;
    float q_scale = rsqrt(float(p.dh)) * LOG2E;
    float4 qv = reinterpret_cast<const device float4*>(Q + ulong(h) * 128ul)[lane] * q_scale;
    float rv = (int(lane) < p.d_rel) ? (R[ulong(h) * ulong(p.d_rel) + ulong(lane)] * LOG2E) : 0.0f;
    float sink_h = sinks[h] * LOG2E;
    ulong head_slot_base = ulong(kv_h) * ulong(p.max_ctx);

    bool init_sink = (sp == 0 && wid == 0u);
    float m = init_sink ? 0.0f : -1e30f;
    float l = init_sink ? 1.0f : 0.0f;
    float4 ov(0.0f);

    for (int t = t_lo + int(wid); t < t_hi; t += 4) {
        int kv_slot = p.is_swa ? (t % p.max_ctx) : t;
        ulong sidx = head_slot_base + ulong(kv_slot);
        float dp;
        float4 vv;
        if (p.is_q8kv) {
            float ks = float(k_scale[sidx]);
            float vs = float(v_scale[sidx]);
            char4 kt = reinterpret_cast<const device char4*>(k_cache + sidx * 128ul)[lane];
            char4 vt = reinterpret_cast<const device char4*>(v_cache + sidx * 128ul)[lane];
            dp = dot(qv, float4(kt)) * ks;
            vv = float4(vt) * vs;
        } else {
            half4 kt = reinterpret_cast<const device half4*>(reinterpret_cast<const device half*>(k_cache) + sidx * 128ul)[lane];
            half4 vt = reinterpret_cast<const device half4*>(reinterpret_cast<const device half*>(v_cache) + sidx * 128ul)[lane];
            dp = dot(qv, float4(kt));
            vv = float4(vt);
        }
        float score = simd_sum(dp);
        int dist = pos - t;
        if (dist < p.rel_extent) {
            const device float* rb = rel_bias + ulong(dist) * ulong(p.d_rel);
            float rp = (int(lane) < p.d_rel) ? (rb[lane] * rv) : 0.0f;
            score += simd_sum(rp);
        }
        score -= sink_h;
        float m_new = fmax(m, score);
        float alpha = exp2(m - m_new);
        float prob = exp2(score - m_new);
        l = l * alpha + prob;
        m = m_new;
        ov = fma(vv, prob, ov * alpha);
    }

    threadgroup float sm_m[4];
    threadgroup float sm_l[4];
    threadgroup float4 sm_o[4][32];
    if (lane == 0u) {
        sm_m[wid] = m;
        sm_l[wid] = l;
    }
    sm_o[wid][lane] = ov;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (wid == 0u) {
        float gm = fmax(fmax(sm_m[0], sm_m[1]), fmax(sm_m[2], sm_m[3]));
        float gl = 0.0f;
        float4 go(0.0f);
        for (int w = 0; w < 4; ++w) {
            if (sm_m[w] <= -1e29f) continue;
            float sc = exp2(sm_m[w] - gm);
            gl += sm_l[w] * sc;
            go = fma(sm_o[w][lane], sc, go);
        }
        if (lane == 0u) {
            sk_m[out_idx] = gm;
            sk_l[out_idx] = gl;
        }
        reinterpret_cast<device float4*>(sk_o + out_idx * 128ul)[lane] = go;
    }
}

kernel void mtl_attn_b1_gqa3_splitk(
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
    int kv_h = int(tgid.x);
    int sp = int(tgid.z);
    if (kv_h >= p.n_head_kv || sp >= p.n_splits) return;
    int h0 = kv_h * 3;
    int pos = *d_pos0;
    int t_start = p.is_swa ? max(0, pos - p.swa_window + 1) : 0;
    int t_end = pos + 1;
    int len = max(0, t_end - t_start);
    int eff_splits = (len <= 128) ? 1 : p.n_splits;
    int chunk = (len + eff_splits - 1) / eff_splits;
    int t_lo = (sp < eff_splits) ? (t_start + sp * chunk) : t_end;
    int t_hi = min(t_end, t_lo + chunk);
    if (sp > 0 && t_lo >= t_hi) {
        if (tid < 3u) {
            ulong oi = ulong(h0 + int(tid)) * ulong(p.n_splits) + ulong(sp);
            sk_m[oi] = (eff_splits == 1 && sp == 1) ? -2e30f : -1e30f;
            sk_l[oi] = 0.0f;
        }
        return;
    }

    uint wid = tid >> 5;
    uint lane = tid & 31u;
    constexpr float LOG2E = 1.44269504f;
    float q_scale = rsqrt(float(p.dh)) * LOG2E;
    float4 qv0 = reinterpret_cast<const device float4*>(Q + ulong(h0 + 0) * 128ul)[lane] * q_scale;
    float4 qv1 = reinterpret_cast<const device float4*>(Q + ulong(h0 + 1) * 128ul)[lane] * q_scale;
    float4 qv2 = reinterpret_cast<const device float4*>(Q + ulong(h0 + 2) * 128ul)[lane] * q_scale;
    float rv0 = (int(lane) < p.d_rel) ? (R[ulong(h0 + 0) * ulong(p.d_rel) + ulong(lane)] * LOG2E) : 0.0f;
    float rv1 = (int(lane) < p.d_rel) ? (R[ulong(h0 + 1) * ulong(p.d_rel) + ulong(lane)] * LOG2E) : 0.0f;
    float rv2 = (int(lane) < p.d_rel) ? (R[ulong(h0 + 2) * ulong(p.d_rel) + ulong(lane)] * LOG2E) : 0.0f;
    float sk0 = sinks[h0 + 0] * LOG2E;
    float sk1 = sinks[h0 + 1] * LOG2E;
    float sk2 = sinks[h0 + 2] * LOG2E;
    ulong head_slot_base = ulong(kv_h) * ulong(p.max_ctx);

    bool init_sink = (sp == 0 && wid == 0u);
    float m0 = init_sink ? 0.0f : -1e30f, l0 = init_sink ? 1.0f : 0.0f;
    float m1 = init_sink ? 0.0f : -1e30f, l1 = init_sink ? 1.0f : 0.0f;
    float m2 = init_sink ? 0.0f : -1e30f, l2 = init_sink ? 1.0f : 0.0f;
    float4 o0(0.0f), o1(0.0f), o2(0.0f);

    int t_fast_hi = max(t_lo, min(t_hi, pos - p.rel_extent + 1));
    if (p.is_q8kv) {
        const device char4* kc4 = reinterpret_cast<const device char4*>(k_cache) + head_slot_base * 32ul;
        const device char4* vc4 = reinterpret_cast<const device char4*>(v_cache) + head_slot_base * 32ul;
        const device half* ks_b = k_scale + head_slot_base;
        const device half* vs_b = v_scale + head_slot_base;
        int slot = p.is_swa ? ((t_lo + int(wid)) % p.max_ctx) : (t_lo + int(wid));
        for (int t = t_lo + int(wid); t < t_fast_hi; t += 4) {
            int kv_slot = slot;
            slot += 4;
            if (p.is_swa && slot >= p.max_ctx) slot -= p.max_ctx;
            float ks = float(ks_b[kv_slot]);
            float vs = float(vs_b[kv_slot]);
            float4 kv = float4(kc4[ulong(kv_slot) * 32ul + ulong(lane)]) * ks;
            float4 vv = float4(vc4[ulong(kv_slot) * 32ul + ulong(lane)]) * vs;
            float s0 = simd_sum(dot(qv0, kv)) - sk0;
            if (s0 > m0) { float a = exp2(m0 - s0); l0 = l0 * a + 1.0f; m0 = s0; o0 = fma(o0, a, vv); }
            else { float pr = exp2(s0 - m0); l0 += pr; o0 = fma(pr, vv, o0); }
            float s1 = simd_sum(dot(qv1, kv)) - sk1;
            if (s1 > m1) { float a = exp2(m1 - s1); l1 = l1 * a + 1.0f; m1 = s1; o1 = fma(o1, a, vv); }
            else { float pr = exp2(s1 - m1); l1 += pr; o1 = fma(pr, vv, o1); }
            float s2 = simd_sum(dot(qv2, kv)) - sk2;
            if (s2 > m2) { float a = exp2(m2 - s2); l2 = l2 * a + 1.0f; m2 = s2; o2 = fma(o2, a, vv); }
            else { float pr = exp2(s2 - m2); l2 += pr; o2 = fma(pr, vv, o2); }
        }
        int tslot = p.is_swa ? ((t_fast_hi + int(wid)) % p.max_ctx) : (t_fast_hi + int(wid));
        for (int t = t_fast_hi + int(wid); t < t_hi; t += 4) {
            int kv_slot = tslot;
            tslot += 4;
            if (p.is_swa && tslot >= p.max_ctx) tslot -= p.max_ctx;
            float ks = float(ks_b[kv_slot]);
            float vs = float(vs_b[kv_slot]);
            float4 kv = float4(kc4[ulong(kv_slot) * 32ul + ulong(lane)]) * ks;
            float4 vv = float4(vc4[ulong(kv_slot) * 32ul + ulong(lane)]) * vs;
            int dist = pos - t;
            float rbv = (int(lane) < p.d_rel) ? rel_bias[ulong(dist) * ulong(p.d_rel) + ulong(lane)] : 0.0f;
            float s0 = simd_sum(dot(qv0, kv) + rbv * rv0) - sk0;
            if (s0 > m0) { float a = exp2(m0 - s0); l0 = l0 * a + 1.0f; m0 = s0; o0 = fma(o0, a, vv); }
            else { float pr = exp2(s0 - m0); l0 += pr; o0 = fma(pr, vv, o0); }
            float s1 = simd_sum(dot(qv1, kv) + rbv * rv1) - sk1;
            if (s1 > m1) { float a = exp2(m1 - s1); l1 = l1 * a + 1.0f; m1 = s1; o1 = fma(o1, a, vv); }
            else { float pr = exp2(s1 - m1); l1 += pr; o1 = fma(pr, vv, o1); }
            float s2 = simd_sum(dot(qv2, kv) + rbv * rv2) - sk2;
            if (s2 > m2) { float a = exp2(m2 - s2); l2 = l2 * a + 1.0f; m2 = s2; o2 = fma(o2, a, vv); }
            else { float pr = exp2(s2 - m2); l2 += pr; o2 = fma(pr, vv, o2); }
        }
    } else {
        const device half4* kc4 = reinterpret_cast<const device half4*>(k_cache) + head_slot_base * 32ul;
        const device half4* vc4 = reinterpret_cast<const device half4*>(v_cache) + head_slot_base * 32ul;
        int slot = p.is_swa ? ((t_lo + int(wid)) % p.max_ctx) : (t_lo + int(wid));
        for (int t = t_lo + int(wid); t < t_fast_hi; t += 4) {
            int kv_slot = slot;
            slot += 4;
            if (p.is_swa && slot >= p.max_ctx) slot -= p.max_ctx;
            float4 kv = float4(kc4[ulong(kv_slot) * 32ul + ulong(lane)]);
            float4 vv = float4(vc4[ulong(kv_slot) * 32ul + ulong(lane)]);
            float s0 = simd_sum(dot(qv0, kv)) - sk0;
            if (s0 > m0) { float a = exp2(m0 - s0); l0 = l0 * a + 1.0f; m0 = s0; o0 = fma(o0, a, vv); }
            else { float pr = exp2(s0 - m0); l0 += pr; o0 = fma(pr, vv, o0); }
            float s1 = simd_sum(dot(qv1, kv)) - sk1;
            if (s1 > m1) { float a = exp2(m1 - s1); l1 = l1 * a + 1.0f; m1 = s1; o1 = fma(o1, a, vv); }
            else { float pr = exp2(s1 - m1); l1 += pr; o1 = fma(pr, vv, o1); }
            float s2 = simd_sum(dot(qv2, kv)) - sk2;
            if (s2 > m2) { float a = exp2(m2 - s2); l2 = l2 * a + 1.0f; m2 = s2; o2 = fma(o2, a, vv); }
            else { float pr = exp2(s2 - m2); l2 += pr; o2 = fma(pr, vv, o2); }
        }
        int tslot = p.is_swa ? ((t_fast_hi + int(wid)) % p.max_ctx) : (t_fast_hi + int(wid));
        for (int t = t_fast_hi + int(wid); t < t_hi; t += 4) {
            int kv_slot = tslot;
            tslot += 4;
            if (p.is_swa && tslot >= p.max_ctx) tslot -= p.max_ctx;
            float4 kv = float4(kc4[ulong(kv_slot) * 32ul + ulong(lane)]);
            float4 vv = float4(vc4[ulong(kv_slot) * 32ul + ulong(lane)]);
            int dist = pos - t;
            float rbv = (int(lane) < p.d_rel) ? rel_bias[ulong(dist) * ulong(p.d_rel) + ulong(lane)] : 0.0f;
            float s0 = simd_sum(dot(qv0, kv) + rbv * rv0) - sk0;
            if (s0 > m0) { float a = exp2(m0 - s0); l0 = l0 * a + 1.0f; m0 = s0; o0 = fma(o0, a, vv); }
            else { float pr = exp2(s0 - m0); l0 += pr; o0 = fma(pr, vv, o0); }
            float s1 = simd_sum(dot(qv1, kv) + rbv * rv1) - sk1;
            if (s1 > m1) { float a = exp2(m1 - s1); l1 = l1 * a + 1.0f; m1 = s1; o1 = fma(o1, a, vv); }
            else { float pr = exp2(s1 - m1); l1 += pr; o1 = fma(pr, vv, o1); }
            float s2 = simd_sum(dot(qv2, kv) + rbv * rv2) - sk2;
            if (s2 > m2) { float a = exp2(m2 - s2); l2 = l2 * a + 1.0f; m2 = s2; o2 = fma(o2, a, vv); }
            else { float pr = exp2(s2 - m2); l2 += pr; o2 = fma(pr, vv, o2); }
        }
    }

    threadgroup float sm_m[3][4];
    threadgroup float sm_l[3][4];
    threadgroup float4 sm_o[3][4][32];
    if (lane == 0u) {
        sm_m[0][wid] = m0; sm_l[0][wid] = l0;
        sm_m[1][wid] = m1; sm_l[1][wid] = l1;
        sm_m[2][wid] = m2; sm_l[2][wid] = l2;
    }
    sm_o[0][wid][lane] = o0;
    sm_o[1][wid][lane] = o1;
    sm_o[2][wid][lane] = o2;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (wid < 3u) {
        int q = int(wid);
        float gm = fmax(fmax(sm_m[q][0], sm_m[q][1]), fmax(sm_m[q][2], sm_m[q][3]));
        float gl = 0.0f;
        float4 go(0.0f);
        for (int w = 0; w < 4; ++w) {
            if (sm_m[q][w] <= -1e29f) continue;
            float sc = exp2(sm_m[q][w] - gm);
            gl += sm_l[q][w] * sc;
            go = fma(sm_o[q][w][lane], sc, go);
        }
        ulong oi = ulong(h0 + q) * ulong(p.n_splits) + ulong(sp);
        if (lane == 0u) {
            sk_m[oi] = gm;
            sk_l[oi] = gl;
        }
        reinterpret_cast<device float4*>(sk_o + oi * 128ul)[lane] = go;
    }
}

kernel void mtl_attn_multi_gqa3(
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
    int kv_h = int(tgid.x);
    int bt = int(tgid.y);
    if (kv_h >= p.n_head_kv || bt >= p.B) return;
    int h0 = kv_h * 3;
    uint wid = tid >> 5;
    uint lane = tid & 31u;
    uint nw = tg_sz_v.x >> 5;
    int q_dim = p.n_head * p.dh;
    int r_dim = p.n_head * p.d_rel;
    constexpr float LOG2E = 1.44269504f;
    float q_scale = rsqrt(float(p.dh)) * LOG2E;

    int pos = p.is_multi ? d_pos0[bt] : ((*d_pos0) + bt);
    int seq = p.is_multi ? d_seq_ids[bt] : 0;
    int t_start = p.is_swa ? max(0, pos - p.swa_window + 1) : 0;
    int t_end = pos + 1;
    ulong head_slot_base = (ulong(seq) * ulong(p.n_head_kv) + ulong(kv_h)) * ulong(p.max_ctx);

    const device float* q_bt = Q + ulong(bt) * ulong(q_dim);
    const device float* r_bt = R + ulong(bt) * ulong(r_dim);
    const device float* s_bt = sinks + ulong(bt) * ulong(p.n_head);
    float4 qv0 = reinterpret_cast<const device float4*>(q_bt + ulong(h0 + 0) * 128ul)[lane] * q_scale;
    float4 qv1 = reinterpret_cast<const device float4*>(q_bt + ulong(h0 + 1) * 128ul)[lane] * q_scale;
    float4 qv2 = reinterpret_cast<const device float4*>(q_bt + ulong(h0 + 2) * 128ul)[lane] * q_scale;
    float rv0 = (int(lane) < p.d_rel) ? (r_bt[ulong(h0 + 0) * ulong(p.d_rel) + ulong(lane)] * LOG2E) : 0.0f;
    float rv1 = (int(lane) < p.d_rel) ? (r_bt[ulong(h0 + 1) * ulong(p.d_rel) + ulong(lane)] * LOG2E) : 0.0f;
    float rv2 = (int(lane) < p.d_rel) ? (r_bt[ulong(h0 + 2) * ulong(p.d_rel) + ulong(lane)] * LOG2E) : 0.0f;
    float sk0 = s_bt[h0 + 0] * LOG2E;
    float sk1 = s_bt[h0 + 1] * LOG2E;
    float sk2 = s_bt[h0 + 2] * LOG2E;

    float m0 = (wid == 0u) ? 0.0f : -1e30f, l0 = (wid == 0u) ? 1.0f : 0.0f;
    float m1 = (wid == 0u) ? 0.0f : -1e30f, l1 = (wid == 0u) ? 1.0f : 0.0f;
    float m2 = (wid == 0u) ? 0.0f : -1e30f, l2 = (wid == 0u) ? 1.0f : 0.0f;
    float4 o0(0.0f), o1(0.0f), o2(0.0f);

    int t_fast_hi = max(t_start, min(t_end, pos - p.rel_extent + 1));
    int step = int(nw);
    if (p.is_q8kv) {
        const device char4* kc4 = reinterpret_cast<const device char4*>(k_cache) + head_slot_base * 32ul;
        const device char4* vc4 = reinterpret_cast<const device char4*>(v_cache) + head_slot_base * 32ul;
        const device half* ks_b = k_scale + head_slot_base;
        const device half* vs_b = v_scale + head_slot_base;
        int slot = p.is_swa ? ((t_start + int(wid)) % p.max_ctx) : (t_start + int(wid));
        for (int t = t_start + int(wid); t < t_fast_hi; t += step) {
            int kv_slot = slot;
            slot += step;
            if (p.is_swa && slot >= p.max_ctx) slot -= p.max_ctx;
            float ks = float(ks_b[kv_slot]);
            float vs = float(vs_b[kv_slot]);
            float4 kv = float4(kc4[ulong(kv_slot) * 32ul + ulong(lane)]) * ks;
            float4 vv = float4(vc4[ulong(kv_slot) * 32ul + ulong(lane)]) * vs;
            float s0 = simd_sum(dot(qv0, kv)) - sk0;
            if (s0 > m0) { float a = exp2(m0 - s0); l0 = l0 * a + 1.0f; m0 = s0; o0 = fma(o0, a, vv); }
            else { float pr = exp2(s0 - m0); l0 += pr; o0 = fma(pr, vv, o0); }
            float s1 = simd_sum(dot(qv1, kv)) - sk1;
            if (s1 > m1) { float a = exp2(m1 - s1); l1 = l1 * a + 1.0f; m1 = s1; o1 = fma(o1, a, vv); }
            else { float pr = exp2(s1 - m1); l1 += pr; o1 = fma(pr, vv, o1); }
            float s2 = simd_sum(dot(qv2, kv)) - sk2;
            if (s2 > m2) { float a = exp2(m2 - s2); l2 = l2 * a + 1.0f; m2 = s2; o2 = fma(o2, a, vv); }
            else { float pr = exp2(s2 - m2); l2 += pr; o2 = fma(pr, vv, o2); }
        }
        int tslot = p.is_swa ? ((t_fast_hi + int(wid)) % p.max_ctx) : (t_fast_hi + int(wid));
        for (int t = t_fast_hi + int(wid); t < t_end; t += step) {
            int kv_slot = tslot;
            tslot += step;
            if (p.is_swa && tslot >= p.max_ctx) tslot -= p.max_ctx;
            float ks = float(ks_b[kv_slot]);
            float vs = float(vs_b[kv_slot]);
            float4 kv = float4(kc4[ulong(kv_slot) * 32ul + ulong(lane)]) * ks;
            float4 vv = float4(vc4[ulong(kv_slot) * 32ul + ulong(lane)]) * vs;
            int dist = pos - t;
            float rbv = (int(lane) < p.d_rel) ? rel_bias[ulong(dist) * ulong(p.d_rel) + ulong(lane)] : 0.0f;
            float s0 = simd_sum(dot(qv0, kv) + rbv * rv0) - sk0;
            if (s0 > m0) { float a = exp2(m0 - s0); l0 = l0 * a + 1.0f; m0 = s0; o0 = fma(o0, a, vv); }
            else { float pr = exp2(s0 - m0); l0 += pr; o0 = fma(pr, vv, o0); }
            float s1 = simd_sum(dot(qv1, kv) + rbv * rv1) - sk1;
            if (s1 > m1) { float a = exp2(m1 - s1); l1 = l1 * a + 1.0f; m1 = s1; o1 = fma(o1, a, vv); }
            else { float pr = exp2(s1 - m1); l1 += pr; o1 = fma(pr, vv, o1); }
            float s2 = simd_sum(dot(qv2, kv) + rbv * rv2) - sk2;
            if (s2 > m2) { float a = exp2(m2 - s2); l2 = l2 * a + 1.0f; m2 = s2; o2 = fma(o2, a, vv); }
            else { float pr = exp2(s2 - m2); l2 += pr; o2 = fma(pr, vv, o2); }
        }
    } else {
        const device half4* kc4 = reinterpret_cast<const device half4*>(k_cache) + head_slot_base * 32ul;
        const device half4* vc4 = reinterpret_cast<const device half4*>(v_cache) + head_slot_base * 32ul;
        int slot = p.is_swa ? ((t_start + int(wid)) % p.max_ctx) : (t_start + int(wid));
        for (int t = t_start + int(wid); t < t_fast_hi; t += step) {
            int kv_slot = slot;
            slot += step;
            if (p.is_swa && slot >= p.max_ctx) slot -= p.max_ctx;
            float4 kv = float4(kc4[ulong(kv_slot) * 32ul + ulong(lane)]);
            float4 vv = float4(vc4[ulong(kv_slot) * 32ul + ulong(lane)]);
            float s0 = simd_sum(dot(qv0, kv)) - sk0;
            if (s0 > m0) { float a = exp2(m0 - s0); l0 = l0 * a + 1.0f; m0 = s0; o0 = fma(o0, a, vv); }
            else { float pr = exp2(s0 - m0); l0 += pr; o0 = fma(pr, vv, o0); }
            float s1 = simd_sum(dot(qv1, kv)) - sk1;
            if (s1 > m1) { float a = exp2(m1 - s1); l1 = l1 * a + 1.0f; m1 = s1; o1 = fma(o1, a, vv); }
            else { float pr = exp2(s1 - m1); l1 += pr; o1 = fma(pr, vv, o1); }
            float s2 = simd_sum(dot(qv2, kv)) - sk2;
            if (s2 > m2) { float a = exp2(m2 - s2); l2 = l2 * a + 1.0f; m2 = s2; o2 = fma(o2, a, vv); }
            else { float pr = exp2(s2 - m2); l2 += pr; o2 = fma(pr, vv, o2); }
        }
        int tslot = p.is_swa ? ((t_fast_hi + int(wid)) % p.max_ctx) : (t_fast_hi + int(wid));
        for (int t = t_fast_hi + int(wid); t < t_end; t += step) {
            int kv_slot = tslot;
            tslot += step;
            if (p.is_swa && tslot >= p.max_ctx) tslot -= p.max_ctx;
            float4 kv = float4(kc4[ulong(kv_slot) * 32ul + ulong(lane)]);
            float4 vv = float4(vc4[ulong(kv_slot) * 32ul + ulong(lane)]);
            int dist = pos - t;
            float rbv = (int(lane) < p.d_rel) ? rel_bias[ulong(dist) * ulong(p.d_rel) + ulong(lane)] : 0.0f;
            float s0 = simd_sum(dot(qv0, kv) + rbv * rv0) - sk0;
            if (s0 > m0) { float a = exp2(m0 - s0); l0 = l0 * a + 1.0f; m0 = s0; o0 = fma(o0, a, vv); }
            else { float pr = exp2(s0 - m0); l0 += pr; o0 = fma(pr, vv, o0); }
            float s1 = simd_sum(dot(qv1, kv) + rbv * rv1) - sk1;
            if (s1 > m1) { float a = exp2(m1 - s1); l1 = l1 * a + 1.0f; m1 = s1; o1 = fma(o1, a, vv); }
            else { float pr = exp2(s1 - m1); l1 += pr; o1 = fma(pr, vv, o1); }
            float s2 = simd_sum(dot(qv2, kv) + rbv * rv2) - sk2;
            if (s2 > m2) { float a = exp2(m2 - s2); l2 = l2 * a + 1.0f; m2 = s2; o2 = fma(o2, a, vv); }
            else { float pr = exp2(s2 - m2); l2 += pr; o2 = fma(pr, vv, o2); }
        }
    }

    threadgroup float sm_m[3][4];
    threadgroup float sm_l[3][4];
    threadgroup float4 sm_o[3][4][32];
    if (lane == 0u) {
        sm_m[0][wid] = m0; sm_l[0][wid] = l0;
        sm_m[1][wid] = m1; sm_l[1][wid] = l1;
        sm_m[2][wid] = m2; sm_l[2][wid] = l2;
    }
    sm_o[0][wid][lane] = o0;
    sm_o[1][wid][lane] = o1;
    sm_o[2][wid][lane] = o2;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (wid < 3u) {
        int q = int(wid);
        int h = h0 + q;
        float gm = fmax(fmax(sm_m[q][0], sm_m[q][1]), fmax(sm_m[q][2], sm_m[q][3]));
        float gl = 0.0f;
        float4 go(0.0f);
        for (int w = 0; w < 4; ++w) {
            if (sm_m[q][w] <= -1e29f) continue;
            float sc = exp2(sm_m[q][w] - gm);
            gl += sm_l[q][w] * sc;
            go = fma(sm_o[q][w][lane], sc, go);
        }
        float4 res = go * (1.0f / gl);
        if (p.has_gate) {
            float4 gv = reinterpret_cast<const device float4*>(gate + ulong(bt) * ulong(q_dim) + ulong(h) * 128ul)[lane];
            res /= (float4(1.0f) + exp(-gv));
        }
        if (p.out_q8 == 2) {
            reinterpret_cast<device half4*>(reinterpret_cast<device half*>(out_buf) + ulong(bt) * ulong(q_dim) + ulong(h) * 128ul)[lane] = half4(res);
        } else if (p.out_q8) {
            int nblk = q_dim >> 5;
            device q8_1_blk* dst = reinterpret_cast<device q8_1_blk*>(out_buf) + ulong(bt) * ulong(nblk) + ulong(h) * 4ul;
            sm_o[q][0][lane] = res;
            simdgroup_barrier(mem_flags::mem_threadgroup);
            const threadgroup float* rs = reinterpret_cast<const threadgroup float*>(&sm_o[q][0][0]);
            store_q8_1_from_simd(rs[lane], lane, dst + 0);
            store_q8_1_from_simd(rs[lane + 32u], lane, dst + 1);
            store_q8_1_from_simd(rs[lane + 64u], lane, dst + 2);
            store_q8_1_from_simd(rs[lane + 96u], lane, dst + 3);
        } else {
            reinterpret_cast<device float4*>(reinterpret_cast<device float*>(out_buf) + ulong(bt) * ulong(q_dim) + ulong(h) * 128ul)[lane] = res;
        }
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
    int n_eff = (p.n_splits > 1 && sk_m[base + 1ul] <= -1.5e30f) ? 1 : p.n_splits;
    float gm = sk_m[base];
    for (int s = 1; s < n_eff; ++s) gm = fmax(gm, sk_m[base + ulong(s)]);
    if (p.out_q8 == 2 || p.out_q8 == 0) {
        float gl = 0.0f;
        float4 go(0.0f);
        if (n_eff == 1) {
            gl = sk_l[base];
            go = reinterpret_cast<const device float4*>(sk_o + base * 128ul)[lane];
        } else {
            for (int s = 0; s < n_eff; ++s) {
                float ms = sk_m[base + ulong(s)];
                if (ms <= -1e29f) continue;
                float sc = exp2(ms - gm);
                gl += sk_l[base + ulong(s)] * sc;
                float4 ov = reinterpret_cast<const device float4*>(sk_o + (base + ulong(s)) * 128ul)[lane];
                go = fma(ov, sc, go);
            }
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
    if (n_eff == 1) {
        gl = sk_l[base];
        const device float* od = sk_o + base * 128ul;
        go0 = od[d0]; go1 = od[d1]; go2 = od[d2]; go3 = od[d3];
    } else {
        for (int s = 0; s < n_eff; ++s) {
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

kernel void mtl_gemv_f16_b1(
    const device half* W [[buffer(0)]],
    const device float* X [[buffer(1)]],
    device float* Y [[buffer(2)]],
    constant GemmParams& p [[buffer(3)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    uint sg = tid >> 5;
    uint lane = tid & 31u;
    int row = int(tgid) * 4 + int(sg);
    if (row >= p.n) return;
    int k4 = p.k >> 2;
    const device half4* w4 = reinterpret_cast<const device half4*>(W + ulong(row) * ulong(p.k));
    const device float4* x4 = reinterpret_cast<const device float4*>(X);
    float acc = 0.0f;
    for (int i = int(lane); i < k4; i += 32) {
        acc += dot(float4(w4[i]), x4[i]);
    }
    acc = simd_sum(acc);
    if (lane == 0u) Y[row] = acc;
}

struct RadLlmT4Params { int n; int k; int B; };
struct RadLlmT4GuParams { int n_ff; int k_dim; int act_kind; };
struct RadLlmT4QkvParams { int n_q; int n_kv; int k_dim; };

inline float lb_warp_sum16(float v) {
    v += simd_shuffle_xor(v, 8);
    v += simd_shuffle_xor(v, 4);
    v += simd_shuffle_xor(v, 2);
    v += simd_shuffle_xor(v, 1);
    return v;
}

inline void lb_init_t4_lut(threadgroup half4* lut, uint tid) {
    if (tid < 81u) {
        int v = int(tid);
        int w0 = (v % 3) - 1; v /= 3;
        int w1 = (v % 3) - 1; v /= 3;
        int w2 = (v % 3) - 1; v /= 3;
        int w3 = (v % 3) - 1;
        lut[tid] = half4(half(w0), half(w1), half(w2), half(w3));
    }
}

inline half4 lb_t4_dot16_word(uint w, const threadgroup half4* lut, half4 x0, half4 x1, half4 x2, half4 x3) {
    return fma(lut[w & 0x7Fu], x0, fma(lut[(w >> 7) & 0x7Fu], x1, fma(lut[(w >> 14) & 0x7Fu], x2, lut[(w >> 21) & 0x7Fu] * x3)));
}

inline half4 lb_t4_dot16_tail(uint4 w, const threadgroup half4* lut, half4 x0, half4 x1, half4 x2, half4 x3) {
    uint g12 = ((w.x >> 28) & 0xFu) | (((w.w >> 16) & 7u) << 4);
    uint g13 = ((w.y >> 28) & 0xFu) | (((w.w >> 19) & 7u) << 4);
    uint g14 = ((w.z >> 28) & 0xFu) | (((w.w >> 22) & 7u) << 4);
    uint g15 = (w.w >> 25) & 0x7Fu;
    return fma(lut[g12], x0, fma(lut[g13], x1, fma(lut[g14], x2, lut[g15] * x3)));
}

kernel void mtl_q2_0_to_t4(
    const device uchar* src [[buffer(0)]],
    device uchar* dst [[buffer(1)]],
    constant RadLlmT4Params& p [[buffer(2)]],
    uint gid [[thread_position_in_grid]])
{
    ulong nblk = ulong(p.k >> 6);
    ulong tot = ulong(p.n) * nblk;
    if (ulong(gid) >= tot) return;
    const device uchar* sb = src + ulong(gid) * 18ul;
    uint g[16];
    #pragma unroll
    for (int i = 0; i < 16; ++i) {
        uint bv = uint(sb[2 + i]);
        uint q0 = min(bv & 3u, 2u);
        uint q1 = min((bv >> 2) & 3u, 2u);
        uint q2 = min((bv >> 4) & 3u, 2u);
        uint q3 = min((bv >> 6) & 3u, 2u);
        g[i] = q0 + 3u * q1 + 9u * q2 + 27u * q3;
    }
    uint d_u16 = uint(sb[0]) | (uint(sb[1]) << 8);
    uint wx = g[0] | (g[1] << 7) | (g[2] << 14) | (g[3] << 21) | ((g[12] & 0xFu) << 28);
    uint wy = g[4] | (g[5] << 7) | (g[6] << 14) | (g[7] << 21) | ((g[13] & 0xFu) << 28);
    uint wz = g[8] | (g[9] << 7) | (g[10] << 14) | (g[11] << 21) | ((g[14] & 0xFu) << 28);
    uint ww = d_u16 | (((g[12] >> 4) & 7u) << 16) | (((g[13] >> 4) & 7u) << 19) | (((g[14] >> 4) & 7u) << 22) | (g[15] << 25);
    reinterpret_cast<device uint4*>(dst)[gid] = uint4(wx, wy, wz, ww);
}

kernel void mtl_q2_0_to_wi8(
    const device uchar* src [[buffer(0)]],
    device int8_t* dst [[buffer(1)]],
    device float* sw [[buffer(2)]],
    constant RadLlmT4Params& p [[buffer(3)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    int r = int(tgid);
    int n_pad = (p.n + 127) & ~127;
    if (r >= n_pad) return;
    int nblk = p.k >> 6;
    device uint4* row_out = reinterpret_cast<device uint4*>(dst + ulong(r) * ulong(p.k));
    if (r >= p.n) {
        int nq4 = p.k >> 4;
        for (int i = int(tid); i < nq4; i += 128) row_out[i] = uint4(0u);
        return;
    }
    const device uchar* srow = src + ulong(r) * ulong(nblk) * 18ul;
    float mx = 0.0f;
    for (int b = int(tid); b < nblk; b += 128) {
        const device uchar* sb = srow + ulong(b) * 18ul;
        half dh = as_type<half>(ushort(uint(sb[0]) | (uint(sb[1]) << 8)));
        mx = fmax(mx, fabs(float(dh)));
    }
    mx = simd_max(mx);
    threadgroup float sm[4];
    if (lane == 0u) sm[sg] = mx;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    threadgroup float sm_inv;
    if (tid == 0u) {
        float gm = fmax(fmax(sm[0], sm[1]), fmax(sm[2], sm[3]));
        sw[r] = gm * (1.0f / 127.0f);
        sm_inv = (gm > 1e-8f) ? (127.0f / gm) : 0.0f;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float inv = sm_inv;
    for (int b = int(tid); b < nblk; b += 128) {
        const device uchar* sb = srow + ulong(b) * 18ul;
        half dh = as_type<half>(ushort(uint(sb[0]) | (uint(sb[1]) << 8)));
        char4 sv = char4(int8_t(clamp(rint(float(dh) * inv), -127.0f, 127.0f)));
        device uint4* ob = row_out + ulong(b) * 4ul;
        #pragma unroll
        for (int g = 0; g < 4; ++g) {
            uchar b0 = sb[2 + g * 4 + 0];
            uchar b1 = sb[2 + g * 4 + 1];
            uchar b2 = sb[2 + g * 4 + 2];
            uchar b3 = sb[2 + g * 4 + 3];
            char4 c0 = char4(int(b0 & 3u) - 1, int((b0 >> 2) & 3u) - 1, int((b0 >> 4) & 3u) - 1, int((b0 >> 6) & 3u) - 1) * sv;
            char4 c1 = char4(int(b1 & 3u) - 1, int((b1 >> 2) & 3u) - 1, int((b1 >> 4) & 3u) - 1, int((b1 >> 6) & 3u) - 1) * sv;
            char4 c2 = char4(int(b2 & 3u) - 1, int((b2 >> 2) & 3u) - 1, int((b2 >> 4) & 3u) - 1, int((b2 >> 6) & 3u) - 1) * sv;
            char4 c3 = char4(int(b3 & 3u) - 1, int((b3 >> 2) & 3u) - 1, int((b3 >> 4) & 3u) - 1, int((b3 >> 6) & 3u) - 1) * sv;
            ob[g] = uint4(as_type<uint>(c0), as_type<uint>(c1), as_type<uint>(c2), as_type<uint>(c3));
        }
    }
}

kernel void mtl_gemv_q2_t4_b1(
    const device uchar* W [[buffer(0)]],
    const device float* X [[buffer(1)]],
    device float* Y [[buffer(2)]],
    constant RadLlmT4Params& p [[buffer(3)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]])
{
    threadgroup half4 t4_lut[81];
    lb_init_t4_lut(t4_lut, tid);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    int bt = int(tgid.y);
    int grp = int(tid >> 4);
    uint lane16 = tid & 15u;
    int r0 = int(tgid.x) * 32 + grp * 4;
    if (r0 >= p.n || bt >= p.B) return;
    int r1 = min(r0 + 1, p.n - 1);
    int r2 = min(r0 + 2, p.n - 1);
    int r3 = min(r0 + 3, p.n - 1);
    int nblk = p.k >> 6;
    const device uint4* W4 = reinterpret_cast<const device uint4*>(W);
    const device uint4* q0 = W4 + ulong(r0) * ulong(nblk);
    const device uint4* q1 = W4 + ulong(r1) * ulong(nblk);
    const device uint4* q2 = W4 + ulong(r2) * ulong(nblk);
    const device uint4* q3 = W4 + ulong(r3) * ulong(nblk);
    const device float4* x4 = reinterpret_cast<const device float4*>(X + ulong(bt) * ulong(p.k));
    float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
    for (int b = int(lane16); b < nblk; b += 16) {
        uint4 w0 = q0[b], w1 = q1[b], w2 = q2[b], w3 = q3[b];
        const device float4* xb = x4 + ulong(b) * 16ul;
        half4 x0 = half4(xb[0]), x1 = half4(xb[1]), x2 = half4(xb[2]), x3 = half4(xb[3]);
        half4 s0 = lb_t4_dot16_word(w0.x, t4_lut, x0, x1, x2, x3);
        half4 s1 = lb_t4_dot16_word(w1.x, t4_lut, x0, x1, x2, x3);
        half4 s2 = lb_t4_dot16_word(w2.x, t4_lut, x0, x1, x2, x3);
        half4 s3 = lb_t4_dot16_word(w3.x, t4_lut, x0, x1, x2, x3);
        x0 = half4(xb[4]); x1 = half4(xb[5]); x2 = half4(xb[6]); x3 = half4(xb[7]);
        s0 += lb_t4_dot16_word(w0.y, t4_lut, x0, x1, x2, x3);
        s1 += lb_t4_dot16_word(w1.y, t4_lut, x0, x1, x2, x3);
        s2 += lb_t4_dot16_word(w2.y, t4_lut, x0, x1, x2, x3);
        s3 += lb_t4_dot16_word(w3.y, t4_lut, x0, x1, x2, x3);
        x0 = half4(xb[8]); x1 = half4(xb[9]); x2 = half4(xb[10]); x3 = half4(xb[11]);
        s0 += lb_t4_dot16_word(w0.z, t4_lut, x0, x1, x2, x3);
        s1 += lb_t4_dot16_word(w1.z, t4_lut, x0, x1, x2, x3);
        s2 += lb_t4_dot16_word(w2.z, t4_lut, x0, x1, x2, x3);
        s3 += lb_t4_dot16_word(w3.z, t4_lut, x0, x1, x2, x3);
        x0 = half4(xb[12]); x1 = half4(xb[13]); x2 = half4(xb[14]); x3 = half4(xb[15]);
        s0 += lb_t4_dot16_tail(w0, t4_lut, x0, x1, x2, x3);
        s1 += lb_t4_dot16_tail(w1, t4_lut, x0, x1, x2, x3);
        s2 += lb_t4_dot16_tail(w2, t4_lut, x0, x1, x2, x3);
        s3 += lb_t4_dot16_tail(w3, t4_lut, x0, x1, x2, x3);
        acc0 = fma(float((s0.x + s0.y) + (s0.z + s0.w)), float(as_type<half>(ushort(w0.w & 0xFFFFu))), acc0);
        acc1 = fma(float((s1.x + s1.y) + (s1.z + s1.w)), float(as_type<half>(ushort(w1.w & 0xFFFFu))), acc1);
        acc2 = fma(float((s2.x + s2.y) + (s2.z + s2.w)), float(as_type<half>(ushort(w2.w & 0xFFFFu))), acc2);
        acc3 = fma(float((s3.x + s3.y) + (s3.z + s3.w)), float(as_type<half>(ushort(w3.w & 0xFFFFu))), acc3);
    }
    acc0 = lb_warp_sum16(acc0);
    acc1 = lb_warp_sum16(acc1);
    acc2 = lb_warp_sum16(acc2);
    acc3 = lb_warp_sum16(acc3);
    if (lane16 == 0u) {
        ulong yb = ulong(bt) * ulong(p.n);
        Y[yb + ulong(r0)] = acc0;
        if (r0 + 1 < p.n) Y[yb + ulong(r0 + 1)] = acc1;
        if (r0 + 2 < p.n) Y[yb + ulong(r0 + 2)] = acc2;
        if (r0 + 3 < p.n) Y[yb + ulong(r0 + 3)] = acc3;
    }
}

kernel void mtl_gemv_q2_t4_b1_2r(
    const device uchar* W [[buffer(0)]],
    const device float* X [[buffer(1)]],
    device float* Y [[buffer(2)]],
    constant RadLlmT4Params& p [[buffer(3)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]])
{
    threadgroup half4 t4_lut[81];
    lb_init_t4_lut(t4_lut, tid);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    int grp = int(tid >> 4);
    uint lane16 = tid & 15u;
    int r0 = int(tgid) * 16 + grp * 2;
    if (r0 >= p.n) return;
    int r1 = min(r0 + 1, p.n - 1);
    int nblk = p.k >> 6;
    const device uint4* W4 = reinterpret_cast<const device uint4*>(W);
    const device uint4* q0 = W4 + ulong(r0) * ulong(nblk);
    const device uint4* q1 = W4 + ulong(r1) * ulong(nblk);
    const device float4* x4 = reinterpret_cast<const device float4*>(X);
    float acc0 = 0.0f, acc1 = 0.0f;
    for (int b = int(lane16); b < nblk; b += 16) {
        uint4 w0 = q0[b], w1 = q1[b];
        const device float4* xb = x4 + ulong(b) * 16ul;
        half4 x0 = half4(xb[0]), x1 = half4(xb[1]), x2 = half4(xb[2]), x3 = half4(xb[3]);
        half4 s0 = lb_t4_dot16_word(w0.x, t4_lut, x0, x1, x2, x3);
        half4 s1 = lb_t4_dot16_word(w1.x, t4_lut, x0, x1, x2, x3);
        x0 = half4(xb[4]); x1 = half4(xb[5]); x2 = half4(xb[6]); x3 = half4(xb[7]);
        s0 += lb_t4_dot16_word(w0.y, t4_lut, x0, x1, x2, x3);
        s1 += lb_t4_dot16_word(w1.y, t4_lut, x0, x1, x2, x3);
        x0 = half4(xb[8]); x1 = half4(xb[9]); x2 = half4(xb[10]); x3 = half4(xb[11]);
        s0 += lb_t4_dot16_word(w0.z, t4_lut, x0, x1, x2, x3);
        s1 += lb_t4_dot16_word(w1.z, t4_lut, x0, x1, x2, x3);
        x0 = half4(xb[12]); x1 = half4(xb[13]); x2 = half4(xb[14]); x3 = half4(xb[15]);
        s0 += lb_t4_dot16_tail(w0, t4_lut, x0, x1, x2, x3);
        s1 += lb_t4_dot16_tail(w1, t4_lut, x0, x1, x2, x3);
        acc0 = fma(float((s0.x + s0.y) + (s0.z + s0.w)), float(as_type<half>(ushort(w0.w & 0xFFFFu))), acc0);
        acc1 = fma(float((s1.x + s1.y) + (s1.z + s1.w)), float(as_type<half>(ushort(w1.w & 0xFFFFu))), acc1);
    }
    acc0 = lb_warp_sum16(acc0);
    acc1 = lb_warp_sum16(acc1);
    if (lane16 == 0u) {
        Y[r0] = acc0;
        if (r0 + 1 < p.n) Y[r0 + 1] = acc1;
    }
}

kernel void mtl_gemm_q2_t4_b8(
    const device uchar* W [[buffer(0)]],
    const device float* X [[buffer(1)]],
    device float* Y [[buffer(2)]],
    constant RadLlmT4Params& p [[buffer(3)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]])
{
    threadgroup half4 t4_lut[81];
    lb_init_t4_lut(t4_lut, tid);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    int grp = int(tid >> 4);
    uint lane16 = tid & 15u;
    int r0 = int(tgid.x) * 8 + grp;
    int bt0 = int(tgid.y) * 8;
    if (r0 >= p.n || bt0 >= p.B) return;
    int nt = min(8, p.B - bt0);
    int nblk = p.k >> 6;
    const device uint4* q0 = reinterpret_cast<const device uint4*>(W) + ulong(r0) * ulong(nblk);
    ulong k4 = ulong(p.k >> 2);
    const device float4* x4 = reinterpret_cast<const device float4*>(X) + ulong(bt0) * k4;
    float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    int b = int(lane16);
    if (b < nblk) {
        uint4 w0 = q0[b];
        for (; b < nblk; b += 16) {
            uint4 w0_n;
            if (b + 16 < nblk) w0_n = q0[b + 16];
            float d = float(as_type<half>(ushort(w0.w & 0xFFFFu)));
            half4 v0 = t4_lut[w0.x & 0x7Fu];
            half4 v1 = t4_lut[(w0.x >> 7) & 0x7Fu];
            half4 v2 = t4_lut[(w0.x >> 14) & 0x7Fu];
            half4 v3 = t4_lut[(w0.x >> 21) & 0x7Fu];
            half4 v4 = t4_lut[w0.y & 0x7Fu];
            half4 v5 = t4_lut[(w0.y >> 7) & 0x7Fu];
            half4 v6 = t4_lut[(w0.y >> 14) & 0x7Fu];
            half4 v7 = t4_lut[(w0.y >> 21) & 0x7Fu];
            half4 v8 = t4_lut[w0.z & 0x7Fu];
            half4 v9 = t4_lut[(w0.z >> 7) & 0x7Fu];
            half4 v10 = t4_lut[(w0.z >> 14) & 0x7Fu];
            half4 v11 = t4_lut[(w0.z >> 21) & 0x7Fu];
            half4 v12 = t4_lut[((w0.x >> 28) & 0xFu) | (((w0.w >> 16) & 7u) << 4)];
            half4 v13 = t4_lut[((w0.y >> 28) & 0xFu) | (((w0.w >> 19) & 7u) << 4)];
            half4 v14 = t4_lut[((w0.z >> 28) & 0xFu) | (((w0.w >> 22) & 7u) << 4)];
            half4 v15 = t4_lut[(w0.w >> 25) & 0x7Fu];
            ulong boff = ulong(b) * 16ul;
            for (int j = 0; j < nt; ++j) {
                const device float4* xb = x4 + ulong(j) * k4 + boff;
                half4 s = fma(v0, half4(xb[0]), fma(v1, half4(xb[1]), fma(v2, half4(xb[2]), v3 * half4(xb[3]))));
                s = fma(v4, half4(xb[4]), fma(v5, half4(xb[5]), fma(v6, half4(xb[6]), fma(v7, half4(xb[7]), s))));
                s = fma(v8, half4(xb[8]), fma(v9, half4(xb[9]), fma(v10, half4(xb[10]), fma(v11, half4(xb[11]), s))));
                s = fma(v12, half4(xb[12]), fma(v13, half4(xb[13]), fma(v14, half4(xb[14]), fma(v15, half4(xb[15]), s))));
                acc[j] = fma(float((s.x + s.y) + (s.z + s.w)), d, acc[j]);
            }
            w0 = w0_n;
        }
    }
    for (int j = 0; j < nt; ++j) acc[j] = lb_warp_sum16(acc[j]);
    if (lane16 == 0u) {
        for (int j = 0; j < nt; ++j) Y[ulong(bt0 + j) * ulong(p.n) + ulong(r0)] = acc[j];
    }
}

template<int NB>
static inline void lb_gemm_q2_t4_f16_body(
    const device uchar* W,
    const device half* Xh,
    device float* Y,
    constant RadLlmT4Params& p,
    threadgroup half4* t4_lut,
    uint2 tgid,
    uint tid)
{
    lb_init_t4_lut(t4_lut, tid);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    int grp = int(tid >> 4);
    uint lane16 = tid & 15u;
    int r0 = int(tgid.x) * 8 + grp;
    int bt0 = int(tgid.y) * NB;
    if (r0 >= p.n || bt0 >= p.B) return;
    int nt = min(NB, p.B - bt0);
    int nblk = p.k >> 6;
    const device uint4* q0 = reinterpret_cast<const device uint4*>(W) + ulong(r0) * ulong(nblk);
    ulong k4 = ulong(p.k >> 2);
    const device half4* x4 = reinterpret_cast<const device half4*>(Xh) + ulong(bt0) * k4;
    float acc[NB];
    #pragma unroll
    for (int j = 0; j < NB; ++j) acc[j] = 0.0f;
    for (int b = int(lane16); b < nblk; b += 16) {
        uint4 w0 = q0[b];
        float d = float(as_type<half>(ushort(w0.w & 0xFFFFu)));
        ulong boff = ulong(b) * 16ul;
        half sh[NB];
        half4 v0 = t4_lut[w0.x & 0x7Fu];
        half4 v1 = t4_lut[(w0.x >> 7) & 0x7Fu];
        half4 v2 = t4_lut[(w0.x >> 14) & 0x7Fu];
        half4 v3 = t4_lut[(w0.x >> 21) & 0x7Fu];
        #pragma unroll
        for (int j = 0; j < NB; ++j) {
            const device half4* xb = x4 + ulong(min(j, nt - 1)) * k4 + boff;
            half4 s = fma(v0, xb[0], fma(v1, xb[1], fma(v2, xb[2], v3 * xb[3])));
            sh[j] = (s.x + s.y) + (s.z + s.w);
        }
        v0 = t4_lut[w0.y & 0x7Fu];
        v1 = t4_lut[(w0.y >> 7) & 0x7Fu];
        v2 = t4_lut[(w0.y >> 14) & 0x7Fu];
        v3 = t4_lut[(w0.y >> 21) & 0x7Fu];
        #pragma unroll
        for (int j = 0; j < NB; ++j) {
            const device half4* xb = x4 + ulong(min(j, nt - 1)) * k4 + boff + 4ul;
            half4 s = fma(v0, xb[0], fma(v1, xb[1], fma(v2, xb[2], v3 * xb[3])));
            sh[j] += (s.x + s.y) + (s.z + s.w);
        }
        v0 = t4_lut[w0.z & 0x7Fu];
        v1 = t4_lut[(w0.z >> 7) & 0x7Fu];
        v2 = t4_lut[(w0.z >> 14) & 0x7Fu];
        v3 = t4_lut[(w0.z >> 21) & 0x7Fu];
        #pragma unroll
        for (int j = 0; j < NB; ++j) {
            const device half4* xb = x4 + ulong(min(j, nt - 1)) * k4 + boff + 8ul;
            half4 s = fma(v0, xb[0], fma(v1, xb[1], fma(v2, xb[2], v3 * xb[3])));
            sh[j] += (s.x + s.y) + (s.z + s.w);
        }
        v0 = t4_lut[((w0.x >> 28) & 0xFu) | (((w0.w >> 16) & 7u) << 4)];
        v1 = t4_lut[((w0.y >> 28) & 0xFu) | (((w0.w >> 19) & 7u) << 4)];
        v2 = t4_lut[((w0.z >> 28) & 0xFu) | (((w0.w >> 22) & 7u) << 4)];
        v3 = t4_lut[(w0.w >> 25) & 0x7Fu];
        #pragma unroll
        for (int j = 0; j < NB; ++j) {
            const device half4* xb = x4 + ulong(min(j, nt - 1)) * k4 + boff + 12ul;
            half4 s = fma(v0, xb[0], fma(v1, xb[1], fma(v2, xb[2], v3 * xb[3])));
            acc[j] = fma(float(sh[j] + ((s.x + s.y) + (s.z + s.w))), d, acc[j]);
        }
    }
    #pragma unroll
    for (int j = 0; j < NB; ++j) acc[j] = lb_warp_sum16(acc[j]);
    if (lane16 == 0u) {
        #pragma unroll
        for (int j = 0; j < NB; ++j) {
            if (j < nt) Y[ulong(bt0 + j) * ulong(p.n) + ulong(r0)] = acc[j];
        }
    }
}

kernel void mtl_gemm_q2_t4_b4_f16(
    const device uchar* W [[buffer(0)]],
    const device half* Xh [[buffer(1)]],
    device float* Y [[buffer(2)]],
    constant RadLlmT4Params& p [[buffer(3)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]])
{
    threadgroup half4 t4_lut[81];
    lb_gemm_q2_t4_f16_body<4>(W, Xh, Y, p, t4_lut, tgid, tid);
}

kernel void mtl_gemm_q2_t4_b8_f16(
    const device uchar* W [[buffer(0)]],
    const device half* Xh [[buffer(1)]],
    device float* Y [[buffer(2)]],
    constant RadLlmT4Params& p [[buffer(3)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]])
{
    threadgroup half4 t4_lut[81];
    lb_gemm_q2_t4_f16_body<8>(W, Xh, Y, p, t4_lut, tgid, tid);
}

kernel void mtl_gemm_q2_t4_b16_f16(
    const device uchar* W [[buffer(0)]],
    const device half* Xh [[buffer(1)]],
    device float* Y [[buffer(2)]],
    constant RadLlmT4Params& p [[buffer(3)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]])
{
    threadgroup half4 t4_lut[81];
    lb_gemm_q2_t4_f16_body<16>(W, Xh, Y, p, t4_lut, tgid, tid);
}

kernel void mtl_gu_act_q2_t4_b1(
    const device uchar* Wg [[buffer(0)]],
    const device uchar* Wu [[buffer(1)]],
    const device float* X [[buffer(2)]],
    device float* out [[buffer(3)]],
    constant RadLlmT4GuParams& p [[buffer(4)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]])
{
    threadgroup half4 t4_lut[81];
    lb_init_t4_lut(t4_lut, tid);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    int grp = int(tid >> 4);
    uint lane16 = tid & 15u;
    int r0 = int(tgid) * 8 + grp;
    if (r0 >= p.n_ff) return;
    int nblk = p.k_dim >> 6;
    const device uint4* Wg4 = reinterpret_cast<const device uint4*>(Wg);
    const device uint4* Wu4 = reinterpret_cast<const device uint4*>(Wu);
    const device uint4* qg0 = Wg4 + ulong(r0) * ulong(nblk);
    const device uint4* qu0 = Wu4 + ulong(r0) * ulong(nblk);
    const device float4* x4 = reinterpret_cast<const device float4*>(X);
    float ag0 = 0.0f, au0 = 0.0f;
    for (int b = int(lane16); b < nblk; b += 16) {
        uint4 wg0 = qg0[b], wu0 = qu0[b];
        const device float4* xb = x4 + ulong(b) * 16ul;
        half4 x0 = half4(xb[0]), x1 = half4(xb[1]), x2 = half4(xb[2]), x3 = half4(xb[3]);
        half4 sg0 = lb_t4_dot16_word(wg0.x, t4_lut, x0, x1, x2, x3);
        half4 su0 = lb_t4_dot16_word(wu0.x, t4_lut, x0, x1, x2, x3);
        x0 = half4(xb[4]); x1 = half4(xb[5]); x2 = half4(xb[6]); x3 = half4(xb[7]);
        sg0 += lb_t4_dot16_word(wg0.y, t4_lut, x0, x1, x2, x3);
        su0 += lb_t4_dot16_word(wu0.y, t4_lut, x0, x1, x2, x3);
        x0 = half4(xb[8]); x1 = half4(xb[9]); x2 = half4(xb[10]); x3 = half4(xb[11]);
        sg0 += lb_t4_dot16_word(wg0.z, t4_lut, x0, x1, x2, x3);
        su0 += lb_t4_dot16_word(wu0.z, t4_lut, x0, x1, x2, x3);
        x0 = half4(xb[12]); x1 = half4(xb[13]); x2 = half4(xb[14]); x3 = half4(xb[15]);
        sg0 += lb_t4_dot16_tail(wg0, t4_lut, x0, x1, x2, x3);
        su0 += lb_t4_dot16_tail(wu0, t4_lut, x0, x1, x2, x3);
        ag0 = fma(float((sg0.x + sg0.y) + (sg0.z + sg0.w)), float(as_type<half>(ushort(wg0.w & 0xFFFFu))), ag0);
        au0 = fma(float((su0.x + su0.y) + (su0.z + su0.w)), float(as_type<half>(ushort(wu0.w & 0xFFFFu))), au0);
    }
    ag0 = lb_warp_sum16(ag0);
    au0 = lb_warp_sum16(au0);
    if (lane16 == 0u) {
        float act0 = (p.act_kind == 1)
            ? (0.5f * ag0 * (1.0f + tanh(0.7978845608f * (ag0 + 0.044715f * ag0 * ag0 * ag0))))
            : (ag0 / (1.0f + exp(-ag0)));
        out[r0] = act0 * au0;
    }
}

kernel void mtl_qkv_q2_t4_b1(
    const device uchar* Wq [[buffer(0)]],
    const device uchar* Wk [[buffer(1)]],
    const device uchar* Wv [[buffer(2)]],
    const device float* X [[buffer(3)]],
    device float* Q_out [[buffer(4)]],
    device float* K_out [[buffer(5)]],
    device float* V_out [[buffer(6)]],
    constant RadLlmT4QkvParams& p [[buffer(7)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]])
{
    threadgroup half4 t4_lut[81];
    lb_init_t4_lut(t4_lut, tid);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    int n_kv_abs = p.n_kv < 0 ? -p.n_kv : p.n_kv;
    int nt_q = (p.n_q + 15) >> 4;
    int nt_kv = (n_kv_abs + 15) >> 4;
    int gid = int(tgid);
    const device uchar* W;
    device float* Y;
    int n_out;
    int tile;
    if (gid < nt_q) {
        W = Wq; Y = Q_out; n_out = p.n_q; tile = gid;
    } else if (gid < nt_q + nt_kv) {
        W = Wk; Y = K_out; n_out = n_kv_abs; tile = gid - nt_q;
    } else {
        W = Wv; Y = V_out; n_out = n_kv_abs; tile = gid - nt_q - nt_kv;
    }
    int grp = int(tid >> 4);
    uint lane16 = tid & 15u;
    int r0 = tile * 16 + grp * 2;
    if (r0 >= n_out) return;
    int r1 = min(r0 + 1, n_out - 1);
    int nblk = p.k_dim >> 6;
    const device uint4* W4 = reinterpret_cast<const device uint4*>(W);
    const device uint4* q0 = W4 + ulong(r0) * ulong(nblk);
    const device uint4* q1 = W4 + ulong(r1) * ulong(nblk);
    const device float4* x4 = reinterpret_cast<const device float4*>(X);
    float acc0 = 0.0f, acc1 = 0.0f;
    for (int b = int(lane16); b < nblk; b += 16) {
        uint4 w0 = q0[b], w1 = q1[b];
        const device float4* xb = x4 + ulong(b) * 16ul;
        half4 x0 = half4(xb[0]), x1 = half4(xb[1]), x2 = half4(xb[2]), x3 = half4(xb[3]);
        half4 s0 = lb_t4_dot16_word(w0.x, t4_lut, x0, x1, x2, x3);
        half4 s1 = lb_t4_dot16_word(w1.x, t4_lut, x0, x1, x2, x3);
        x0 = half4(xb[4]); x1 = half4(xb[5]); x2 = half4(xb[6]); x3 = half4(xb[7]);
        s0 += lb_t4_dot16_word(w0.y, t4_lut, x0, x1, x2, x3);
        s1 += lb_t4_dot16_word(w1.y, t4_lut, x0, x1, x2, x3);
        x0 = half4(xb[8]); x1 = half4(xb[9]); x2 = half4(xb[10]); x3 = half4(xb[11]);
        s0 += lb_t4_dot16_word(w0.z, t4_lut, x0, x1, x2, x3);
        s1 += lb_t4_dot16_word(w1.z, t4_lut, x0, x1, x2, x3);
        x0 = half4(xb[12]); x1 = half4(xb[13]); x2 = half4(xb[14]); x3 = half4(xb[15]);
        s0 += lb_t4_dot16_tail(w0, t4_lut, x0, x1, x2, x3);
        s1 += lb_t4_dot16_tail(w1, t4_lut, x0, x1, x2, x3);
        acc0 = fma(float((s0.x + s0.y) + (s0.z + s0.w)), float(as_type<half>(ushort(w0.w & 0xFFFFu))), acc0);
        acc1 = fma(float((s1.x + s1.y) + (s1.z + s1.w)), float(as_type<half>(ushort(w1.w & 0xFFFFu))), acc1);
    }
    acc0 = lb_warp_sum16(acc0);
    acc1 = lb_warp_sum16(acc1);
    if (lane16 == 0u) {
        Y[r0] = acc0;
        if (r0 + 1 < n_out) Y[r0 + 1] = acc1;
    }
}

struct RadLlmGdnChunkParams { int n_k_heads; int n_v_heads; int head_dim; int B; float eps; };

kernel void mtl_rad_llm_gdn_prep_qk(
    device float* qkv_conv [[buffer(0)]],
    constant RadLlmGdnChunkParams& p [[buffer(1)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]])
{
    int t = int(tgid.x);
    int hk = int(tgid.y);
    if (t >= p.B || hk >= p.n_k_heads) return;
    int q_dim = p.n_k_heads * 128;
    int v_dim = p.n_v_heads * 128;
    int conv_dim = q_dim * 2 + v_dim;
    device float* qt = qkv_conv + ulong(t) * ulong(conv_dim);
    device float4* q4 = reinterpret_cast<device float4*>(qt + ulong(hk) * 128ul);
    device float4* k4 = reinterpret_cast<device float4*>(qt + ulong(q_dim) + ulong(hk) * 128ul);
    float4 qv = q4[lane];
    float4 kv = k4[lane];
    float inv_q = rsqrt(simd_sum(dot(qv, qv)) + p.eps) * rsqrt(128.0f);
    float inv_k = rsqrt(simd_sum(dot(kv, kv)) + p.eps);
    q4[lane] = qv * inv_q;
    k4[lane] = kv * inv_k;
}

kernel void mtl_rad_llm_gdn_prep_ab(
    const device float* alpha [[buffer(0)]],
    const device float* beta [[buffer(1)]],
    const device float* ssm_a [[buffer(2)]],
    const device float* ssm_dt [[buffer(3)]],
    device float2* dec_bv [[buffer(4)]],
    constant RadLlmGdnChunkParams& p [[buffer(5)]],
    uint gid [[thread_position_in_grid]])
{
    ulong tot = ulong(p.B) * ulong(p.n_v_heads);
    if (ulong(gid) >= tot) return;
    int hv = int(ulong(gid) % ulong(p.n_v_heads));
    float a_in = alpha[gid] + ssm_dt[hv];
    float sp = (a_in > 20.0f) ? a_in : log(1.0f + exp(a_in));
    float dec = exp(ssm_a[hv] * sp);
    float bv = 1.0f / (1.0f + exp(-beta[gid]));
    dec_bv[gid] = float2(dec, bv);
}

kernel void mtl_rad_llm_gdn_recur_fast(
    const device float* qkv_conv [[buffer(0)]],
    const device float2* dec_bv [[buffer(1)]],
    device float* ssm_state [[buffer(2)]],
    device float* out [[buffer(3)]],
    constant RadLlmGdnChunkParams& p [[buffer(4)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    int hv = int(tgid.y);
    int row0 = (int(tgid.x) * 4 + int(sg)) * 8;
    if (hv >= p.n_v_heads || row0 >= 128) return;
    int nk = (p.n_k_heads < 0) ? -p.n_k_heads : p.n_k_heads;
    int hk = (p.n_k_heads < 0) ? (hv / (p.n_v_heads / nk)) : (hv % nk);
    int q_dim = nk * 128;
    int v_dim = p.n_v_heads * 128;
    int conv_dim = q_dim * 2 + v_dim;
    ulong h_off = ulong(hv) * 16384ul;
    bool state_f16 = (p.head_dim < 0);
    float4 sr0, sr1, sr2, sr3, sr4, sr5, sr6, sr7;
    if (state_f16) {
        device half* ssm_h = reinterpret_cast<device half*>(ssm_state);
        sr0 = float4(reinterpret_cast<device half4*>(ssm_h + h_off + ulong(row0 + 0) * 128ul)[lane]);
        sr1 = float4(reinterpret_cast<device half4*>(ssm_h + h_off + ulong(row0 + 1) * 128ul)[lane]);
        sr2 = float4(reinterpret_cast<device half4*>(ssm_h + h_off + ulong(row0 + 2) * 128ul)[lane]);
        sr3 = float4(reinterpret_cast<device half4*>(ssm_h + h_off + ulong(row0 + 3) * 128ul)[lane]);
        sr4 = float4(reinterpret_cast<device half4*>(ssm_h + h_off + ulong(row0 + 4) * 128ul)[lane]);
        sr5 = float4(reinterpret_cast<device half4*>(ssm_h + h_off + ulong(row0 + 5) * 128ul)[lane]);
        sr6 = float4(reinterpret_cast<device half4*>(ssm_h + h_off + ulong(row0 + 6) * 128ul)[lane]);
        sr7 = float4(reinterpret_cast<device half4*>(ssm_h + h_off + ulong(row0 + 7) * 128ul)[lane]);
    } else {
        sr0 = reinterpret_cast<device float4*>(ssm_state + h_off + ulong(row0 + 0) * 128ul)[lane];
        sr1 = reinterpret_cast<device float4*>(ssm_state + h_off + ulong(row0 + 1) * 128ul)[lane];
        sr2 = reinterpret_cast<device float4*>(ssm_state + h_off + ulong(row0 + 2) * 128ul)[lane];
        sr3 = reinterpret_cast<device float4*>(ssm_state + h_off + ulong(row0 + 3) * 128ul)[lane];
        sr4 = reinterpret_cast<device float4*>(ssm_state + h_off + ulong(row0 + 4) * 128ul)[lane];
        sr5 = reinterpret_cast<device float4*>(ssm_state + h_off + ulong(row0 + 5) * 128ul)[lane];
        sr6 = reinterpret_cast<device float4*>(ssm_state + h_off + ulong(row0 + 6) * 128ul)[lane];
        sr7 = reinterpret_cast<device float4*>(ssm_state + h_off + ulong(row0 + 7) * 128ul)[lane];
    }
    if (p.B > 0) {
        const device float* qt = qkv_conv;
        float4 qv = reinterpret_cast<const device float4*>(qt + ulong(hk) * 128ul)[lane];
        float4 kv = reinterpret_cast<const device float4*>(qt + ulong(q_dim) + ulong(hk) * 128ul)[lane];
        const device float* vh = qt + ulong(q_dim * 2) + ulong(hv) * 128ul + ulong(row0);
        float4 v0 = *reinterpret_cast<const device float4*>(vh);
        float4 v1 = *reinterpret_cast<const device float4*>(vh + 4);
        float2 db = dec_bv[ulong(hv)];
        for (int t = 0; t < p.B; ++t) {
            float4 qv_n, kv_n, v0_n, v1_n;
            float2 db_n;
            if (t + 1 < p.B) {
                const device float* qtn = qkv_conv + ulong(t + 1) * ulong(conv_dim);
                qv_n = reinterpret_cast<const device float4*>(qtn + ulong(hk) * 128ul)[lane];
                kv_n = reinterpret_cast<const device float4*>(qtn + ulong(q_dim) + ulong(hk) * 128ul)[lane];
                const device float* vhn = qtn + ulong(q_dim * 2) + ulong(hv) * 128ul + ulong(row0);
                v0_n = *reinterpret_cast<const device float4*>(vhn);
                v1_n = *reinterpret_cast<const device float4*>(vhn + 4);
                db_n = dec_bv[ulong(t + 1) * ulong(p.n_v_heads) + ulong(hv)];
            }
            float decay = db.x;
            float bv = db.y;
            sr0 *= decay; sr1 *= decay; sr2 *= decay; sr3 *= decay;
            sr4 *= decay; sr5 *= decay; sr6 *= decay; sr7 *= decay;
            float km0 = simd_sum(dot(sr0, kv)), km1 = simd_sum(dot(sr1, kv));
            float km2 = simd_sum(dot(sr2, kv)), km3 = simd_sum(dot(sr3, kv));
            float km4 = simd_sum(dot(sr4, kv)), km5 = simd_sum(dot(sr5, kv));
            float km6 = simd_sum(dot(sr6, kv)), km7 = simd_sum(dot(sr7, kv));
            sr0 = fma(kv, (v0.x - km0) * bv, sr0);
            sr1 = fma(kv, (v0.y - km1) * bv, sr1);
            sr2 = fma(kv, (v0.z - km2) * bv, sr2);
            sr3 = fma(kv, (v0.w - km3) * bv, sr3);
            sr4 = fma(kv, (v1.x - km4) * bv, sr4);
            sr5 = fma(kv, (v1.y - km5) * bv, sr5);
            sr6 = fma(kv, (v1.z - km6) * bv, sr6);
            sr7 = fma(kv, (v1.w - km7) * bv, sr7);
            float y0 = simd_sum(dot(sr0, qv)), y1 = simd_sum(dot(sr1, qv));
            float y2 = simd_sum(dot(sr2, qv)), y3 = simd_sum(dot(sr3, qv));
            float y4 = simd_sum(dot(sr4, qv)), y5 = simd_sum(dot(sr5, qv));
            float y6 = simd_sum(dot(sr6, qv)), y7 = simd_sum(dot(sr7, qv));
            if (lane == 0u) {
                ulong ob = (ulong(t) * ulong(p.n_v_heads) + ulong(hv)) * 128ul + ulong(row0);
                *reinterpret_cast<device float4*>(out + ob) = float4(y0, y1, y2, y3);
                *reinterpret_cast<device float4*>(out + ob + 4ul) = float4(y4, y5, y6, y7);
            }
            qv = qv_n; kv = kv_n; v0 = v0_n; v1 = v1_n; db = db_n;
        }
    }
    if (state_f16) {
        device half* ssm_h = reinterpret_cast<device half*>(ssm_state);
        reinterpret_cast<device half4*>(ssm_h + h_off + ulong(row0 + 0) * 128ul)[lane] = half4(sr0);
        reinterpret_cast<device half4*>(ssm_h + h_off + ulong(row0 + 1) * 128ul)[lane] = half4(sr1);
        reinterpret_cast<device half4*>(ssm_h + h_off + ulong(row0 + 2) * 128ul)[lane] = half4(sr2);
        reinterpret_cast<device half4*>(ssm_h + h_off + ulong(row0 + 3) * 128ul)[lane] = half4(sr3);
        reinterpret_cast<device half4*>(ssm_h + h_off + ulong(row0 + 4) * 128ul)[lane] = half4(sr4);
        reinterpret_cast<device half4*>(ssm_h + h_off + ulong(row0 + 5) * 128ul)[lane] = half4(sr5);
        reinterpret_cast<device half4*>(ssm_h + h_off + ulong(row0 + 6) * 128ul)[lane] = half4(sr6);
        reinterpret_cast<device half4*>(ssm_h + h_off + ulong(row0 + 7) * 128ul)[lane] = half4(sr7);
    } else {
        reinterpret_cast<device float4*>(ssm_state + h_off + ulong(row0 + 0) * 128ul)[lane] = sr0;
        reinterpret_cast<device float4*>(ssm_state + h_off + ulong(row0 + 1) * 128ul)[lane] = sr1;
        reinterpret_cast<device float4*>(ssm_state + h_off + ulong(row0 + 2) * 128ul)[lane] = sr2;
        reinterpret_cast<device float4*>(ssm_state + h_off + ulong(row0 + 3) * 128ul)[lane] = sr3;
        reinterpret_cast<device float4*>(ssm_state + h_off + ulong(row0 + 4) * 128ul)[lane] = sr4;
        reinterpret_cast<device float4*>(ssm_state + h_off + ulong(row0 + 5) * 128ul)[lane] = sr5;
        reinterpret_cast<device float4*>(ssm_state + h_off + ulong(row0 + 6) * 128ul)[lane] = sr6;
        reinterpret_cast<device float4*>(ssm_state + h_off + ulong(row0 + 7) * 128ul)[lane] = sr7;
    }
}

struct RadLlmActFwhtParams { int n; int B; int act_kind; int has_signs; };

kernel void mtl_rad_llm_act_mul_fwht(
    const device float* gate [[buffer(0)]],
    const device float* up [[buffer(1)]],
    const device float* signs [[buffer(2)]],
    device float* rot_out [[buffer(3)]],
    constant RadLlmActFwhtParams& p [[buffer(4)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    int blk = int(tgid.x);
    int t = int(tgid.y);
    int col0 = blk * 1024;
    if (col0 >= p.n || t >= p.B) return;
    ulong row_off = ulong(t) * ulong(p.n) + ulong(col0) + ulong(tid) * 4ul;
    float4 g = *reinterpret_cast<const device float4*>(gate + row_off);
    float4 u_in = *reinterpret_cast<const device float4*>(up + row_off);
    float4 v;
    if (p.act_kind == 1) {
        float4 c = 0.7978845608f * (g + 0.044715f * g * g * g);
        v = 0.5f * g * (1.0f + tanh(c)) * u_in;
    } else {
        v = (g / (1.0f + exp(-g))) * u_in;
    }
    if (p.has_signs != 0) {
        v *= *reinterpret_cast<const device float4*>(signs + ulong(col0) + ulong(tid) * 4ul);
    }
    float a0 = v.x + v.y, a1 = v.x - v.y, a2 = v.z + v.w, a3 = v.z - v.w;
    float4 u = float4(a0 + a2, a1 + a3, a0 - a2, a1 - a3);
    #pragma unroll
    for (ushort m = 1; m <= 16; m <<= 1) {
        float4 peer = simd_shuffle_xor(u, m);
        u = ((lane & m) == 0u) ? (u + peer) : (peer - u);
    }
    threadgroup float4 sm4[256];
    sm4[tid] = u;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid < 32u) {
        constexpr float inv_sq = 0.03125f;
        float4 u0 = sm4[0 * 32 + tid], u1 = sm4[1 * 32 + tid];
        float4 u2 = sm4[2 * 32 + tid], u3 = sm4[3 * 32 + tid];
        float4 u4 = sm4[4 * 32 + tid], u5 = sm4[5 * 32 + tid];
        float4 u6 = sm4[6 * 32 + tid], u7 = sm4[7 * 32 + tid];
        float4 t0 = u0 + u1, t1 = u0 - u1, t2 = u2 + u3, t3 = u2 - u3;
        float4 t4 = u4 + u5, t5 = u4 - u5, t6 = u6 + u7, t7 = u6 - u7;
        float4 s0 = t0 + t2, s1 = t1 + t3, s2 = t0 - t2, s3 = t1 - t3;
        float4 s4 = t4 + t6, s5 = t5 + t7, s6 = t4 - t6, s7 = t5 - t7;
        device float4* yt4 = reinterpret_cast<device float4*>(rot_out + ulong(t) * ulong(p.n) + ulong(col0)) + ulong(tid);
        yt4[0 * 32] = (s0 + s4) * inv_sq; yt4[1 * 32] = (s1 + s5) * inv_sq;
        yt4[2 * 32] = (s2 + s6) * inv_sq; yt4[3 * 32] = (s3 + s7) * inv_sq;
        yt4[4 * 32] = (s0 - s4) * inv_sq; yt4[5 * 32] = (s1 - s5) * inv_sq;
        yt4[6 * 32] = (s2 - s6) * inv_sq; yt4[7 * 32] = (s3 - s7) * inv_sq;
    }
}

struct RadLlmPostResFwhtParams {
    int n; int B; float eps; float offset; int has_delta; int has_post; int has_signs; int write_norm;
};

kernel void mtl_rad_llm_post_res_rmsnorm_fwht(
    device float* cur [[buffer(0)]],
    const device float* delta [[buffer(1)]],
    const device float* post_w [[buffer(2)]],
    const device float* norm_w [[buffer(3)]],
    const device float* signs [[buffer(4)]],
    device float* norm_out [[buffer(5)]],
    device float* rot_out [[buffer(6)]],
    constant RadLlmPostResFwhtParams& p [[buffer(7)]],
    uint gid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    int row = int(gid);
    if (row >= p.B) return;
    int nblk = p.n >> 10;
    device float4* cr4 = reinterpret_cast<device float4*>(cur + ulong(row) * ulong(p.n));
    const device float4* dr4 = reinterpret_cast<const device float4*>(delta + ulong(row) * ulong(p.n));
    const device float4* pw4 = reinterpret_cast<const device float4*>(post_w);
    const device float4* nw4 = reinterpret_cast<const device float4*>(norm_w);
    const device float4* sg4 = reinterpret_cast<const device float4*>(signs);
    device float4* nr4 = reinterpret_cast<device float4*>(norm_out + ulong(row) * ulong(p.n));
    device float4* yr4 = reinterpret_cast<device float4*>(rot_out + ulong(row) * ulong(p.n));

    threadgroup float sm_r[8];
    threadgroup float sm_inv;
    threadgroup float4 sm4[5 * 256];
    float4 c_reg[8];
    float sq_c = 0.0f;

    if (p.has_delta != 0) {
        if (p.has_post != 0) {
            float4 d_reg[8];
            float sq_d = 0.0f;
            for (int blk = 0; blk < nblk; ++blk) {
                float4 dv = dr4[blk * 256 + int(tid)];
                d_reg[blk] = dv;
                sq_d += dot(dv, dv);
            }
            sq_d = simd_sum(sq_d);
            if (lane == 0u) sm_r[sg] = sq_d;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (tid == 0u) {
                float tot = (sm_r[0] + sm_r[1]) + (sm_r[2] + sm_r[3]) + (sm_r[4] + sm_r[5]) + (sm_r[6] + sm_r[7]);
                float peps = (p.has_post == 2) ? 1e-8f : p.eps;
                sm_inv = rsqrt(tot / float(p.n) + peps);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            float inv_d = sm_inv;
            float4 off4(p.offset);
            for (int blk = 0; blk < nblk; ++blk) {
                int idx = blk * 256 + int(tid);
                float4 c = fma(d_reg[blk] * inv_d, pw4[idx] + off4, cr4[idx]);
                c_reg[blk] = c;
                cr4[idx] = c;
                sq_c += dot(c, c);
            }
        } else {
            for (int blk = 0; blk < nblk; ++blk) {
                int idx = blk * 256 + int(tid);
                float4 c = cr4[idx] + dr4[idx];
                c_reg[blk] = c;
                cr4[idx] = c;
                sq_c += dot(c, c);
            }
        }
    } else {
        for (int blk = 0; blk < nblk; ++blk) {
            float4 c = cr4[blk * 256 + int(tid)];
            c_reg[blk] = c;
            sq_c += dot(c, c);
        }
    }

    sq_c = simd_sum(sq_c);
    if (lane == 0u) sm_r[sg] = sq_c;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
        float tot = (sm_r[0] + sm_r[1]) + (sm_r[2] + sm_r[3]) + (sm_r[4] + sm_r[5]) + (sm_r[6] + sm_r[7]);
        sm_r[0] = rsqrt(tot / float(p.n) + p.eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float inv_c = sm_r[0];
    float4 off4(p.offset);
    constexpr float inv_sq = 0.03125f;

    if (nblk <= 5) {
        for (int blk = 0; blk < nblk; ++blk) {
            int idx = blk * 256 + int(tid);
            float4 v = c_reg[blk] * inv_c * (nw4[idx] + off4);
            if (p.write_norm != 0) nr4[idx] = v;
            if (p.has_signs != 0) v *= sg4[idx];
            float a0 = v.x + v.y, a1 = v.x - v.y, a2 = v.z + v.w, a3 = v.z - v.w;
            float4 u = float4(a0 + a2, a1 + a3, a0 - a2, a1 - a3);
            #pragma unroll
            for (ushort m = 1; m <= 16; m <<= 1) {
                float4 peer = simd_shuffle_xor(u, m);
                u = ((lane & m) == 0u) ? (u + peer) : (peer - u);
            }
            sm4[blk * 256 + int(tid)] = u;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        int b_out = int(sg);
        if (b_out < nblk) {
            threadgroup float4* sb = sm4 + b_out * 256 + int(lane);
            float4 u0 = sb[0 * 32], u1 = sb[1 * 32];
            float4 u2 = sb[2 * 32], u3 = sb[3 * 32];
            float4 u4 = sb[4 * 32], u5 = sb[5 * 32];
            float4 u6 = sb[6 * 32], u7 = sb[7 * 32];
            float4 t0 = u0 + u1, t1 = u0 - u1, t2 = u2 + u3, t3 = u2 - u3;
            float4 t4 = u4 + u5, t5 = u4 - u5, t6 = u6 + u7, t7 = u6 - u7;
            float4 s0 = t0 + t2, s1 = t1 + t3, s2 = t0 - t2, s3 = t1 - t3;
            float4 s4 = t4 + t6, s5 = t5 + t7, s6 = t4 - t6, s7 = t5 - t7;
            device float4* yo = yr4 + b_out * 256 + int(lane);
            yo[0 * 32] = (s0 + s4) * inv_sq; yo[1 * 32] = (s1 + s5) * inv_sq;
            yo[2 * 32] = (s2 + s6) * inv_sq; yo[3 * 32] = (s3 + s7) * inv_sq;
            yo[4 * 32] = (s0 - s4) * inv_sq; yo[5 * 32] = (s1 - s5) * inv_sq;
            yo[6 * 32] = (s2 - s6) * inv_sq; yo[7 * 32] = (s3 - s7) * inv_sq;
        }
        return;
    }

    for (int blk = 0; blk < nblk; ++blk) {
        int idx = blk * 256 + int(tid);
        float4 v = c_reg[blk] * inv_c * (nw4[idx] + off4);
        if (p.write_norm != 0) nr4[idx] = v;
        if (p.has_signs != 0) v *= sg4[idx];
        float a0 = v.x + v.y, a1 = v.x - v.y, a2 = v.z + v.w, a3 = v.z - v.w;
        float4 u = float4(a0 + a2, a1 + a3, a0 - a2, a1 - a3);
        #pragma unroll
        for (ushort m = 1; m <= 16; m <<= 1) {
            float4 peer = simd_shuffle_xor(u, m);
            u = ((lane & m) == 0u) ? (u + peer) : (peer - u);
        }
        sm4[tid] = u;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid < 32u) {
            float4 u0 = sm4[0 * 32 + tid], u1 = sm4[1 * 32 + tid];
            float4 u2 = sm4[2 * 32 + tid], u3 = sm4[3 * 32 + tid];
            float4 u4 = sm4[4 * 32 + tid], u5 = sm4[5 * 32 + tid];
            float4 u6 = sm4[6 * 32 + tid], u7 = sm4[7 * 32 + tid];
            float4 t0 = u0 + u1, t1 = u0 - u1, t2 = u2 + u3, t3 = u2 - u3;
            float4 t4 = u4 + u5, t5 = u4 - u5, t6 = u6 + u7, t7 = u6 - u7;
            float4 s0 = t0 + t2, s1 = t1 + t3, s2 = t0 - t2, s3 = t1 - t3;
            float4 s4 = t4 + t6, s5 = t5 + t7, s6 = t4 - t6, s7 = t5 - t7;
            device float4* yo = yr4 + blk * 256 + int(tid);
            yo[0 * 32] = (s0 + s4) * inv_sq; yo[1 * 32] = (s1 + s5) * inv_sq;
            yo[2 * 32] = (s2 + s6) * inv_sq; yo[3 * 32] = (s3 + s7) * inv_sq;
            yo[4 * 32] = (s0 - s4) * inv_sq; yo[5 * 32] = (s1 - s5) * inv_sq;
            yo[6 * 32] = (s2 - s6) * inv_sq; yo[7 * 32] = (s3 - s7) * inv_sq;
        }
        if (blk + 1 < nblk) threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

struct RadLlmGdnNormFwhtParams { int n_k_heads; int n_v_heads; int B; int rep; int has_signs; float eps; };

kernel void mtl_rad_llm_gdn_norm_gate_fwht(
    const device float* out_in [[buffer(0)]],
    const device float* z [[buffer(1)]],
    const device float* ssm_norm [[buffer(2)]],
    const device float* signs [[buffer(3)]],
    device float* rot_out [[buffer(4)]],
    constant RadLlmGdnNormFwhtParams& p [[buffer(5)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    int blk = int(tgid.x);
    int t = int(tgid.y);
    int head_g = blk * 8 + int(sg);
    if (head_g >= p.n_v_heads || t >= p.B) return;
    int hv = head_g;
    if (p.rep > 1) {
        int hk = head_g / p.rep;
        int rr = head_g - hk * p.rep;
        hv = rr * p.n_k_heads + hk;
    }
    ulong base = (ulong(t) * ulong(p.n_v_heads) + ulong(hv)) * 128ul;
    const device float4* o4 = reinterpret_cast<const device float4*>(out_in + base);
    const device float4* z4 = reinterpret_cast<const device float4*>(z + base);
    const device float4* w4 = reinterpret_cast<const device float4*>(ssm_norm);
    float4 yv = o4[lane];
    float ss = simd_sum(dot(yv, yv));
    float inv = rsqrt(ss * 0.0078125f + p.eps);
    float4 zv = z4[lane];
    float4 sz = zv / (float4(1.0f) + exp(-zv));
    float4 v = yv * inv * w4[lane] * sz;
    int col0 = blk * 1024;
    if (p.has_signs != 0) {
        v *= reinterpret_cast<const device float4*>(signs + ulong(col0))[tid];
    }
    float a0 = v.x + v.y, a1 = v.x - v.y, a2 = v.z + v.w, a3 = v.z - v.w;
    float4 u = float4(a0 + a2, a1 + a3, a0 - a2, a1 - a3);
    #pragma unroll
    for (ushort m = 1; m <= 16; m <<= 1) {
        float4 peer = simd_shuffle_xor(u, m);
        u = ((lane & m) == 0u) ? (u + peer) : (peer - u);
    }
    threadgroup float4 sm4[256];
    sm4[tid] = u;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid < 32u) {
        constexpr float inv_sq = 0.03125f;
        float4 u0 = sm4[0 * 32 + tid], u1 = sm4[1 * 32 + tid];
        float4 u2 = sm4[2 * 32 + tid], u3 = sm4[3 * 32 + tid];
        float4 u4 = sm4[4 * 32 + tid], u5 = sm4[5 * 32 + tid];
        float4 u6 = sm4[6 * 32 + tid], u7 = sm4[7 * 32 + tid];
        float4 t0 = u0 + u1, t1 = u0 - u1, t2 = u2 + u3, t3 = u2 - u3;
        float4 t4 = u4 + u5, t5 = u4 - u5, t6 = u6 + u7, t7 = u6 - u7;
        float4 s0 = t0 + t2, s1 = t1 + t3, s2 = t0 - t2, s3 = t1 - t3;
        float4 s4 = t4 + t6, s5 = t5 + t7, s6 = t4 - t6, s7 = t5 - t7;
        device float4* yt4 = reinterpret_cast<device float4*>(rot_out + ulong(t) * ulong(p.n_v_heads) * 128ul + ulong(col0)) + ulong(tid);
        yt4[0 * 32] = (s0 + s4) * inv_sq; yt4[1 * 32] = (s1 + s5) * inv_sq;
        yt4[2 * 32] = (s2 + s6) * inv_sq; yt4[3 * 32] = (s3 + s7) * inv_sq;
        yt4[4 * 32] = (s0 - s4) * inv_sq; yt4[5 * 32] = (s1 - s5) * inv_sq;
        yt4[6 * 32] = (s2 - s6) * inv_sq; yt4[7 * 32] = (s3 - s7) * inv_sq;
    }
}

struct RadLlmElemGateFwhtParams { int n; int B; int has_signs; };

kernel void mtl_rad_llm_elem_gate_mul_fwht(
    const device float* attn_in [[buffer(0)]],
    const device float* gate [[buffer(1)]],
    const device float* signs [[buffer(2)]],
    device float* rot_out [[buffer(3)]],
    constant RadLlmElemGateFwhtParams& p [[buffer(4)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    int blk = int(tgid.x);
    int t = int(tgid.y);
    int col0 = blk * 1024;
    if (col0 >= p.n || t >= p.B) return;
    ulong row_off = ulong(t) * ulong(p.n) + ulong(col0) + ulong(tid) * 4ul;
    float4 a = *reinterpret_cast<const device float4*>(attn_in + row_off);
    float4 g = *reinterpret_cast<const device float4*>(gate + row_off);
    float4 v = a / (float4(1.0f) + exp(-g));
    if (p.has_signs != 0) {
        v *= *reinterpret_cast<const device float4*>(signs + ulong(col0) + ulong(tid) * 4ul);
    }
    float a0 = v.x + v.y, a1 = v.x - v.y, a2 = v.z + v.w, a3 = v.z - v.w;
    float4 u = float4(a0 + a2, a1 + a3, a0 - a2, a1 - a3);
    #pragma unroll
    for (ushort m = 1; m <= 16; m <<= 1) {
        float4 peer = simd_shuffle_xor(u, m);
        u = ((lane & m) == 0u) ? (u + peer) : (peer - u);
    }
    threadgroup float4 sm4[256];
    sm4[tid] = u;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid < 32u) {
        constexpr float inv_sq = 0.03125f;
        float4 u0 = sm4[0 * 32 + tid], u1 = sm4[1 * 32 + tid];
        float4 u2 = sm4[2 * 32 + tid], u3 = sm4[3 * 32 + tid];
        float4 u4 = sm4[4 * 32 + tid], u5 = sm4[5 * 32 + tid];
        float4 u6 = sm4[6 * 32 + tid], u7 = sm4[7 * 32 + tid];
        float4 t0 = u0 + u1, t1 = u0 - u1, t2 = u2 + u3, t3 = u2 - u3;
        float4 t4 = u4 + u5, t5 = u4 - u5, t6 = u6 + u7, t7 = u6 - u7;
        float4 s0 = t0 + t2, s1 = t1 + t3, s2 = t0 - t2, s3 = t1 - t3;
        float4 s4 = t4 + t6, s5 = t5 + t7, s6 = t4 - t6, s7 = t5 - t7;
        device float4* yt4 = reinterpret_cast<device float4*>(rot_out + ulong(t) * ulong(p.n) + ulong(col0)) + ulong(tid);
        yt4[0 * 32] = (s0 + s4) * inv_sq; yt4[1 * 32] = (s1 + s5) * inv_sq;
        yt4[2 * 32] = (s2 + s6) * inv_sq; yt4[3 * 32] = (s3 + s7) * inv_sq;
        yt4[4 * 32] = (s0 - s4) * inv_sq; yt4[5 * 32] = (s1 - s5) * inv_sq;
        yt4[6 * 32] = (s2 - s6) * inv_sq; yt4[7 * 32] = (s3 - s7) * inv_sq;
    }
}

struct RadLlmF16PairParams { int n_a; int n_b; int k; };

kernel void mtl_gemv_f16_pair_b1(
    const device half* Wa [[buffer(0)]],
    const device half* Wb [[buffer(1)]],
    const device float* X [[buffer(2)]],
    device float* Ya [[buffer(3)]],
    device float* Yb [[buffer(4)]],
    constant RadLlmF16PairParams& p [[buffer(5)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    int gid = int(tgid);
    const device half* W;
    device float* Y;
    int row;
    if (gid < p.n_a) {
        W = Wa; Y = Ya; row = gid;
    } else {
        row = gid - p.n_a;
        if (row >= p.n_b) return;
        W = Wb; Y = Yb;
    }
    int k4 = p.k >> 2;
    const device half4* w4 = reinterpret_cast<const device half4*>(W + ulong(row) * ulong(p.k));
    const device float4* x4 = reinterpret_cast<const device float4*>(X);
    float acc = 0.0f;
    for (int i = int(tid); i < k4; i += 128) {
        acc += dot(float4(w4[i]), x4[i]);
    }
    acc = simd_sum(acc);
    threadgroup float sm[4];
    if (lane == 0u) sm[sg] = acc;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) Y[row] = (sm[0] + sm[1]) + (sm[2] + sm[3]);
}
