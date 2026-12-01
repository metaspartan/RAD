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
    uint2 gid [[thread_position_in_grid]])
{
    int b = int(gid.x);
    int r = int(gid.y);
    int nblk = p.k >> 6;
    if (b >= nblk || r >= p.n) return;
    const device uchar* sb = src + (ulong(r) * ulong(nblk) + ulong(b)) * 18ul;
    uint g[16];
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
    reinterpret_cast<device uint4*>(dst)[ulong(r) * ulong(nblk) + ulong(b)] = uint4(wx, wy, wz, ww);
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
        float4 s0 = float4(lb_t4_dot16_word(w0.x, t4_lut, x0, x1, x2, x3));
        float4 s1 = float4(lb_t4_dot16_word(w1.x, t4_lut, x0, x1, x2, x3));
        float4 s2 = float4(lb_t4_dot16_word(w2.x, t4_lut, x0, x1, x2, x3));
        float4 s3 = float4(lb_t4_dot16_word(w3.x, t4_lut, x0, x1, x2, x3));
        x0 = half4(xb[4]); x1 = half4(xb[5]); x2 = half4(xb[6]); x3 = half4(xb[7]);
        s0 += float4(lb_t4_dot16_word(w0.y, t4_lut, x0, x1, x2, x3));
        s1 += float4(lb_t4_dot16_word(w1.y, t4_lut, x0, x1, x2, x3));
        s2 += float4(lb_t4_dot16_word(w2.y, t4_lut, x0, x1, x2, x3));
        s3 += float4(lb_t4_dot16_word(w3.y, t4_lut, x0, x1, x2, x3));
        x0 = half4(xb[8]); x1 = half4(xb[9]); x2 = half4(xb[10]); x3 = half4(xb[11]);
        s0 += float4(lb_t4_dot16_word(w0.z, t4_lut, x0, x1, x2, x3));
        s1 += float4(lb_t4_dot16_word(w1.z, t4_lut, x0, x1, x2, x3));
        s2 += float4(lb_t4_dot16_word(w2.z, t4_lut, x0, x1, x2, x3));
        s3 += float4(lb_t4_dot16_word(w3.z, t4_lut, x0, x1, x2, x3));
        x0 = half4(xb[12]); x1 = half4(xb[13]); x2 = half4(xb[14]); x3 = half4(xb[15]);
        s0 += float4(lb_t4_dot16_tail(w0, t4_lut, x0, x1, x2, x3));
        s1 += float4(lb_t4_dot16_tail(w1, t4_lut, x0, x1, x2, x3));
        s2 += float4(lb_t4_dot16_tail(w2, t4_lut, x0, x1, x2, x3));
        s3 += float4(lb_t4_dot16_tail(w3, t4_lut, x0, x1, x2, x3));
        acc0 += ((s0.x + s0.y) + (s0.z + s0.w)) * float(as_type<half>(ushort(w0.w & 0xFFFFu)));
        acc1 += ((s1.x + s1.y) + (s1.z + s1.w)) * float(as_type<half>(ushort(w1.w & 0xFFFFu)));
        acc2 += ((s2.x + s2.y) + (s2.z + s2.w)) * float(as_type<half>(ushort(w2.w & 0xFFFFu)));
        acc3 += ((s3.x + s3.y) + (s3.z + s3.w)) * float(as_type<half>(ushort(w3.w & 0xFFFFu)));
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
    int r0 = int(tgid) * 16 + grp * 2;
    int r1 = r0 + 1;
    if (r0 >= p.n_ff) return;
    int r1c = min(r1, p.n_ff - 1);
    int nblk = p.k_dim >> 6;
    const device uint4* Wg4 = reinterpret_cast<const device uint4*>(Wg);
    const device uint4* Wu4 = reinterpret_cast<const device uint4*>(Wu);
    const device uint4* qg0 = Wg4 + ulong(r0) * ulong(nblk);
    const device uint4* qu0 = Wu4 + ulong(r0) * ulong(nblk);
    const device uint4* qg1 = Wg4 + ulong(r1c) * ulong(nblk);
    const device uint4* qu1 = Wu4 + ulong(r1c) * ulong(nblk);
    const device float4* x4 = reinterpret_cast<const device float4*>(X);
    float ag0 = 0.0f, au0 = 0.0f, ag1 = 0.0f, au1 = 0.0f;
    for (int b = int(lane16); b < nblk; b += 16) {
        uint4 wg0 = qg0[b], wu0 = qu0[b], wg1 = qg1[b], wu1 = qu1[b];
        const device float4* xb = x4 + ulong(b) * 16ul;
        half4 x0 = half4(xb[0]), x1 = half4(xb[1]), x2 = half4(xb[2]), x3 = half4(xb[3]);
        float4 sg0 = float4(lb_t4_dot16_word(wg0.x, t4_lut, x0, x1, x2, x3));
        float4 su0 = float4(lb_t4_dot16_word(wu0.x, t4_lut, x0, x1, x2, x3));
        float4 sg1 = float4(lb_t4_dot16_word(wg1.x, t4_lut, x0, x1, x2, x3));
        float4 su1 = float4(lb_t4_dot16_word(wu1.x, t4_lut, x0, x1, x2, x3));
        x0 = half4(xb[4]); x1 = half4(xb[5]); x2 = half4(xb[6]); x3 = half4(xb[7]);
        sg0 += float4(lb_t4_dot16_word(wg0.y, t4_lut, x0, x1, x2, x3));
        su0 += float4(lb_t4_dot16_word(wu0.y, t4_lut, x0, x1, x2, x3));
        sg1 += float4(lb_t4_dot16_word(wg1.y, t4_lut, x0, x1, x2, x3));
        su1 += float4(lb_t4_dot16_word(wu1.y, t4_lut, x0, x1, x2, x3));
        x0 = half4(xb[8]); x1 = half4(xb[9]); x2 = half4(xb[10]); x3 = half4(xb[11]);
        sg0 += float4(lb_t4_dot16_word(wg0.z, t4_lut, x0, x1, x2, x3));
        su0 += float4(lb_t4_dot16_word(wu0.z, t4_lut, x0, x1, x2, x3));
        sg1 += float4(lb_t4_dot16_word(wg1.z, t4_lut, x0, x1, x2, x3));
        su1 += float4(lb_t4_dot16_word(wu1.z, t4_lut, x0, x1, x2, x3));
        x0 = half4(xb[12]); x1 = half4(xb[13]); x2 = half4(xb[14]); x3 = half4(xb[15]);
        sg0 += float4(lb_t4_dot16_tail(wg0, t4_lut, x0, x1, x2, x3));
        su0 += float4(lb_t4_dot16_tail(wu0, t4_lut, x0, x1, x2, x3));
        sg1 += float4(lb_t4_dot16_tail(wg1, t4_lut, x0, x1, x2, x3));
        su1 += float4(lb_t4_dot16_tail(wu1, t4_lut, x0, x1, x2, x3));
        ag0 += ((sg0.x + sg0.y) + (sg0.z + sg0.w)) * float(as_type<half>(ushort(wg0.w & 0xFFFFu)));
        au0 += ((su0.x + su0.y) + (su0.z + su0.w)) * float(as_type<half>(ushort(wu0.w & 0xFFFFu)));
        ag1 += ((sg1.x + sg1.y) + (sg1.z + sg1.w)) * float(as_type<half>(ushort(wg1.w & 0xFFFFu)));
        au1 += ((su1.x + su1.y) + (su1.z + su1.w)) * float(as_type<half>(ushort(wu1.w & 0xFFFFu)));
    }
    ag0 = lb_warp_sum16(ag0);
    au0 = lb_warp_sum16(au0);
    ag1 = lb_warp_sum16(ag1);
    au1 = lb_warp_sum16(au1);
    if (lane16 == 0u) {
        float act0 = (p.act_kind == 1)
            ? (0.5f * ag0 * (1.0f + tanh(0.7978845608f * (ag0 + 0.044715f * ag0 * ag0 * ag0))))
            : (ag0 / (1.0f + exp(-ag0)));
        out[r0] = act0 * au0;
        if (r1 < p.n_ff) {
            float act1 = (p.act_kind == 1)
                ? (0.5f * ag1 * (1.0f + tanh(0.7978845608f * (ag1 + 0.044715f * ag1 * ag1 * ag1))))
                : (ag1 / (1.0f + exp(-ag1)));
            out[r1] = act1 * au1;
        }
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
    int nt_q = (p.n_q + 31) >> 5;
    int nt_kv = (n_kv_abs + 31) >> 5;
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
    int r0 = tile * 32 + grp * 4;
    if (r0 >= n_out) return;
    int r1 = min(r0 + 1, n_out - 1);
    int r2 = min(r0 + 2, n_out - 1);
    int r3 = min(r0 + 3, n_out - 1);
    int nblk = p.k_dim >> 6;
    const device uint4* W4 = reinterpret_cast<const device uint4*>(W);
    const device uint4* q0 = W4 + ulong(r0) * ulong(nblk);
    const device uint4* q1 = W4 + ulong(r1) * ulong(nblk);
    const device uint4* q2 = W4 + ulong(r2) * ulong(nblk);
    const device uint4* q3 = W4 + ulong(r3) * ulong(nblk);
    const device float4* x4 = reinterpret_cast<const device float4*>(X);
    float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
    for (int b = int(lane16); b < nblk; b += 16) {
        uint4 w0 = q0[b], w1 = q1[b], w2 = q2[b], w3 = q3[b];
        const device float4* xb = x4 + ulong(b) * 16ul;
        half4 x0 = half4(xb[0]), x1 = half4(xb[1]), x2 = half4(xb[2]), x3 = half4(xb[3]);
        float4 s0 = float4(lb_t4_dot16_word(w0.x, t4_lut, x0, x1, x2, x3));
        float4 s1 = float4(lb_t4_dot16_word(w1.x, t4_lut, x0, x1, x2, x3));
        float4 s2 = float4(lb_t4_dot16_word(w2.x, t4_lut, x0, x1, x2, x3));
        float4 s3 = float4(lb_t4_dot16_word(w3.x, t4_lut, x0, x1, x2, x3));
        x0 = half4(xb[4]); x1 = half4(xb[5]); x2 = half4(xb[6]); x3 = half4(xb[7]);
        s0 += float4(lb_t4_dot16_word(w0.y, t4_lut, x0, x1, x2, x3));
        s1 += float4(lb_t4_dot16_word(w1.y, t4_lut, x0, x1, x2, x3));
        s2 += float4(lb_t4_dot16_word(w2.y, t4_lut, x0, x1, x2, x3));
        s3 += float4(lb_t4_dot16_word(w3.y, t4_lut, x0, x1, x2, x3));
        x0 = half4(xb[8]); x1 = half4(xb[9]); x2 = half4(xb[10]); x3 = half4(xb[11]);
        s0 += float4(lb_t4_dot16_word(w0.z, t4_lut, x0, x1, x2, x3));
        s1 += float4(lb_t4_dot16_word(w1.z, t4_lut, x0, x1, x2, x3));
        s2 += float4(lb_t4_dot16_word(w2.z, t4_lut, x0, x1, x2, x3));
        s3 += float4(lb_t4_dot16_word(w3.z, t4_lut, x0, x1, x2, x3));
        x0 = half4(xb[12]); x1 = half4(xb[13]); x2 = half4(xb[14]); x3 = half4(xb[15]);
        s0 += float4(lb_t4_dot16_tail(w0, t4_lut, x0, x1, x2, x3));
        s1 += float4(lb_t4_dot16_tail(w1, t4_lut, x0, x1, x2, x3));
        s2 += float4(lb_t4_dot16_tail(w2, t4_lut, x0, x1, x2, x3));
        s3 += float4(lb_t4_dot16_tail(w3, t4_lut, x0, x1, x2, x3));
        acc0 += ((s0.x + s0.y) + (s0.z + s0.w)) * float(as_type<half>(ushort(w0.w & 0xFFFFu)));
        acc1 += ((s1.x + s1.y) + (s1.z + s1.w)) * float(as_type<half>(ushort(w1.w & 0xFFFFu)));
        acc2 += ((s2.x + s2.y) + (s2.z + s2.w)) * float(as_type<half>(ushort(w2.w & 0xFFFFu)));
        acc3 += ((s3.x + s3.y) + (s3.z + s3.w)) * float(as_type<half>(ushort(w3.w & 0xFFFFu)));
    }
    acc0 = lb_warp_sum16(acc0);
    acc1 = lb_warp_sum16(acc1);
    acc2 = lb_warp_sum16(acc2);
    acc3 = lb_warp_sum16(acc3);
    if (lane16 == 0u) {
        Y[r0] = acc0;
        if (r0 + 1 < n_out) Y[r0 + 1] = acc1;
        if (r0 + 2 < n_out) Y[r0 + 2] = acc2;
        if (r0 + 3 < n_out) Y[r0 + 3] = acc3;
    }
}
