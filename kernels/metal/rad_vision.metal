struct VisGemmParams { int N; int K; int B; int has_bias; };

kernel void mtl_gemm_f16_bias(
    const device half* W [[buffer(0)]],
    const device float* bias [[buffer(1)]],
    const device float* X [[buffer(2)]],
    device float* Y [[buffer(3)]],
    constant VisGemmParams& p [[buffer(4)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    int n0 = int(tgid.x) * 32;
    int m0 = int(tgid.y) * 32;
    threadgroup half smA[32][32];
    threadgroup half smB[32][32];

    uint sg = tid >> 5;
    uint sg_m = (sg >> 1) * 16;
    uint sg_n = (sg & 1u) * 16;
    simdgroup_float8x8 c00(0.0f), c01(0.0f), c10(0.0f), c11(0.0f);

    for (int k0 = 0; k0 < p.K; k0 += 32) {
        for (int idx = int(tid); idx < 32 * 32; idx += 128) {
            int r = idx >> 5;
            int c = idx & 31;
            int gm = m0 + r;
            int gk = k0 + c;
            smA[r][c] = (gm < p.B && gk < p.K) ? half(clamp(X[ulong(gm) * ulong(p.K) + ulong(gk)], -65500.0f, 65500.0f)) : half(0.0f);

            int gn = n0 + r;
            smB[c][r] = (gn < p.N && gk < p.K) ? W[ulong(gn) * ulong(p.K) + ulong(gk)] : half(0.0f);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (int kk = 0; kk < 32; kk += 8) {
            simdgroup_half8x8 a0, a1, b0, b1;
            simdgroup_load(a0, &smA[sg_m + 0][kk], 32);
            simdgroup_load(a1, &smA[sg_m + 8][kk], 32);
            simdgroup_load(b0, &smB[kk][sg_n + 0], 32);
            simdgroup_load(b1, &smB[kk][sg_n + 8], 32);
            simdgroup_multiply_accumulate(c00, a0, b0, c00);
            simdgroup_multiply_accumulate(c01, a0, b1, c01);
            simdgroup_multiply_accumulate(c10, a1, b0, c10);
            simdgroup_multiply_accumulate(c11, a1, b1, c11);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    threadgroup float smC[32][32];
    simdgroup_store(c00, &smC[sg_m + 0][sg_n + 0], 32);
    simdgroup_store(c01, &smC[sg_m + 0][sg_n + 8], 32);
    simdgroup_store(c10, &smC[sg_m + 8][sg_n + 0], 32);
    simdgroup_store(c11, &smC[sg_m + 8][sg_n + 8], 32);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (int idx = int(tid); idx < 32 * 32; idx += 128) {
        int r = idx >> 5;
        int c = idx & 31;
        int gm = m0 + r;
        int gn = n0 + c;
        if (gm < p.B && gn < p.N) {
            float v = smC[r][c] + (p.has_bias ? bias[gn] : 0.0f);
            Y[ulong(gm) * ulong(p.N) + ulong(gn)] = v;
        }
    }
}

struct VisLnParams { int N; int rows; int has_b; float eps; };

kernel void mtl_layernorm_f32(
    const device float* X [[buffer(0)]],
    const device float* W [[buffer(1)]],
    const device float* B [[buffer(2)]],
    device float* Y [[buffer(3)]],
    constant VisLnParams& p [[buffer(4)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    int r = int(tgid);
    if (r >= p.rows) return;
    if ((p.N & 3) == 0) {
        int n4 = p.N >> 2;
        const device float4* xr4 = reinterpret_cast<const device float4*>(X + ulong(r) * ulong(p.N));
        const device float4* w4 = reinterpret_cast<const device float4*>(W);
        const device float4* b4 = reinterpret_cast<const device float4*>(B);
        device float4* yr4 = reinterpret_cast<device float4*>(Y + ulong(r) * ulong(p.N));
        float s = 0.0f;
        float sq = 0.0f;
        for (int i = int(tid); i < n4; i += 256) {
            float4 v = xr4[i];
            s += (v.x + v.y) + (v.z + v.w);
            sq += dot(v, v);
        }
        s = simd_sum(s);
        sq = simd_sum(sq);
        threadgroup float rs[8], rsq[8];
        uint wid = tid >> 5;
        if ((tid & 31u) == 0u) { rs[wid] = s; rsq[wid] = sq; }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        threadgroup float mean_s, inv_s;
        if (tid == 0) {
            float ts = 0.0f, tsq = 0.0f;
            for (int i = 0; i < 8; ++i) { ts += rs[i]; tsq += rsq[i]; }
            float mn = ts / float(p.N);
            float var = fmax(0.0f, tsq / float(p.N) - mn * mn);
            mean_s = mn;
            inv_s = rsqrt(var + p.eps);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float4 mn4(mean_s);
        float4 iv4(inv_s);
        for (int i = int(tid); i < n4; i += 256) {
            float4 v = (xr4[i] - mn4) * iv4 * w4[i];
            if (p.has_b) v += b4[i];
            yr4[i] = v;
        }
        return;
    }
    const device float* xr = X + ulong(r) * ulong(p.N);
    device float* yr = Y + ulong(r) * ulong(p.N);
    float s = 0.0f;
    for (int i = int(tid); i < p.N; i += 256) s += xr[i];
    s = simd_sum(s);
    threadgroup float rs[8], rsq[8];
    uint wid = tid >> 5;
    if ((tid & 31u) == 0u) rs[wid] = s;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    threadgroup float mean_s, inv_s;
    if (tid == 0) {
        float ts = 0.0f;
        for (int i = 0; i < 8; ++i) ts += rs[i];
        mean_s = ts / float(p.N);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float sq = 0.0f;
    float mn = mean_s;
    for (int i = int(tid); i < p.N; i += 256) {
        float d = xr[i] - mn;
        sq = fma(d, d, sq);
    }
    sq = simd_sum(sq);
    if ((tid & 31u) == 0u) rsq[wid] = sq;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0) {
        float tsq = 0.0f;
        for (int i = 0; i < 8; ++i) tsq += rsq[i];
        inv_s = rsqrt(tsq / float(p.N) + p.eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (int i = int(tid); i < p.N; i += 256) {
        float v = (xr[i] - mean_s) * inv_s * W[i];
        if (p.has_b) v += B[i];
        yr[i] = v;
    }
}

struct VisGeluParams { ulong n; };

inline float fast_erf(float x) {
    float a = fabs(x);
    float t = 1.0f / (1.0f + 0.3275911f * a);
    float poly = t * (0.254829592f + t * (-0.284496736f + t * (1.421413741f + t * (-1.453152027f + t * 1.061405429f))));
    float r = 1.0f - poly * exp(-a * a);
    return (x < 0.0f) ? -r : r;
}

kernel void mtl_gelu_f32(
    device float* X [[buffer(0)]],
    constant VisGeluParams& p [[buffer(1)]],
    uint gid [[thread_position_in_grid]]
) {
    ulong idx = ulong(gid) * 4ul;
    if (idx + 3ul < p.n) {
        float4 v = *reinterpret_cast<device float4*>(X + idx);
        v.x = 0.5f * v.x * (1.0f + fast_erf(v.x * 0.7071067811865475f));
        v.y = 0.5f * v.y * (1.0f + fast_erf(v.y * 0.7071067811865475f));
        v.z = 0.5f * v.z * (1.0f + fast_erf(v.z * 0.7071067811865475f));
        v.w = 0.5f * v.w * (1.0f + fast_erf(v.w * 0.7071067811865475f));
        *reinterpret_cast<device float4*>(X + idx) = v;
    } else {
        for (ulong j = idx; j < min(idx + 4ul, p.n); ++j) {
            float v = X[j];
            X[j] = 0.5f * v * (1.0f + fast_erf(v * 0.7071067811865475f));
        }
    }
}

struct VisLsParams { int N; int rows; };

kernel void mtl_ls_res_add_f32(
    device float* X [[buffer(0)]],
    const device float* delta [[buffer(1)]],
    const device float* ls_w [[buffer(2)]],
    constant VisLsParams& p [[buffer(3)]],
    uint2 gid [[thread_position_in_grid]]
) {
    int c4 = int(gid.x);
    int r = int(gid.y);
    int n4 = p.N >> 2;
    if (c4 < n4 && r < p.rows) {
        ulong idx = ulong(r) * ulong(n4) + ulong(c4);
        reinterpret_cast<device float4*>(X)[idx] += reinterpret_cast<const device float4*>(delta)[idx] * reinterpret_cast<const device float4*>(ls_w)[c4];
    }
}

struct VisAttnParams { int seq_len; int n_head; int dh; };

inline void mtl_vit_rope_angles(int tok, int gs, int dim_in_half, int half_dim, thread float& c_col, thread float& s_col, thread float& c_row, thread float& s_row) {
    if (tok <= 0 || gs <= 0) {
        c_col = 1.0f; s_col = 0.0f;
        c_row = 1.0f; s_row = 0.0f;
        return;
    }
    int p_idx = tok - 1;
    int row = (p_idx / gs) + 1;
    int col = (p_idx % gs) + 1;
    int pair = dim_in_half >> 1;
    float inv_freq = precise::pow(10000.0f, -float(2 * pair) / float(half_dim));
    float ac = float(col) * inv_freq;
    float ar = float(row) * inv_freq;
    c_col = precise::cos(ac);
    s_col = precise::sin(ac);
    c_row = precise::cos(ar);
    s_row = precise::sin(ar);
}

kernel void mtl_vit_attn_f32(
    const device float* Q [[buffer(0)]],
    const device float* K [[buffer(1)]],
    const device float* V [[buffer(2)]],
    device float* O [[buffer(3)]],
    constant VisAttnParams& p [[buffer(4)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    int h = int(tgid.x);
    uint warp = tid >> 5;
    uint lane = tid & 31u;
    int tq = int(tgid.y) * 4 + int(warp);
    int dim = p.n_head * p.dh;
    int half_dim = p.dh >> 1;
    int gs = int(rint(sqrt(float(max(p.seq_len - 1, 0)))));
    float scale = rsqrt(float(p.dh));
    float sign = (lane & 1u) ? 1.0f : -1.0f;

    float q0 = 0.0f, q1 = 0.0f;
    if (tq < p.seq_len) {
        const device float* qp = Q + ulong(tq) * ulong(dim) + ulong(h) * ulong(p.dh);
        float cc, sc, cr, sr;
        mtl_vit_rope_angles(tq, gs, int(lane), half_dim, cc, sc, cr, sr);
        uint pl = lane ^ 1u;
        q0 = (qp[lane] * cc + sign * qp[pl] * sc) * scale;
        q1 = (qp[lane + 32] * cr + sign * qp[pl + 32] * sr) * scale;
    }

    threadgroup float s_k[32][64];
    threadgroup float s_v[32][64];
    float m = -1e30f;
    float l = 0.0f;
    float o0 = 0.0f, o1 = 0.0f;

    for (int base = 0; base < p.seq_len; base += 32) {
        int tile = min(32, p.seq_len - base);
        for (int idx = int(tid); idx < tile * 32; idx += 128) {
            int r = idx >> 5;
            int d = idx & 31;
            int pd = d ^ 1;
            float sgn = (d & 1) ? 1.0f : -1.0f;
            int tk = base + r;
            const device float* kp = K + ulong(tk) * ulong(dim) + ulong(h) * 64ul;
            const device float* vp = V + ulong(tk) * ulong(dim) + ulong(h) * 64ul;
            float cc, sc, cr, sr;
            mtl_vit_rope_angles(tk, gs, d, half_dim, cc, sc, cr, sr);
            s_k[r][d] = kp[d] * cc + sgn * kp[pd] * sc;
            s_k[r][d + 32] = kp[d + 32] * cr + sgn * kp[pd + 32] * sr;
            s_v[r][d] = vp[d];
            s_v[r][d + 32] = vp[d + 32];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tq < p.seq_len) {
            for (int r = 0; r < tile; ++r) {
                float dot = simd_sum(q0 * s_k[r][lane] + q1 * s_k[r][lane + 32]);
                float m_new = fmax(m, dot);
                float alpha = exp(m - m_new);
                float prob = exp(dot - m_new);
                o0 = fma(prob, s_v[r][lane], o0 * alpha);
                o1 = fma(prob, s_v[r][lane + 32], o1 * alpha);
                l = l * alpha + prob;
                m = m_new;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (tq < p.seq_len) {
        float inv_l = (l > 0.0f) ? (1.0f / l) : 0.0f;
        device float* op = O + ulong(tq) * ulong(dim) + ulong(h) * ulong(p.dh);
        op[lane] = o0 * inv_l;
        op[lane + 32] = o1 * inv_l;
    }
}

struct VisMergeParams { int grid_h; int grid_w; int C; };

kernel void mtl_vit_merge_2x2(
    const device float* X [[buffer(0)]],
    device float* Y [[buffer(1)]],
    constant VisMergeParams& p [[buffer(2)]],
    uint2 gid [[thread_position_in_grid]]
) {
    int c = int(gid.x);
    int out_idx = int(gid.y);
    int out_w = p.grid_w / 2;
    int out_tokens = (p.grid_h / 2) * out_w;
    if (c >= p.C || out_idx >= out_tokens) return;
    int oh = out_idx / out_w;
    int ow = out_idx % out_w;
    device float* yp = Y + ulong(out_idx) * ulong(4 * p.C);
    for (int dy = 0; dy < 2; ++dy) {
        for (int dx = 0; dx < 2; ++dx) {
            int in_idx = (oh * 2 + dy) * p.grid_w + (ow * 2 + dx);
            yp[(dy * 2 + dx) * p.C + c] = X[ulong(in_idx) * ulong(p.C) + ulong(c)];
        }
    }
}

struct VisRopeF16Params { int seq_len; int seq_pad; int n_head; int dh; int gs; float q_scale; };

kernel void mtl_vit_qkv_rope_f16(
    const device float* Q [[buffer(0)]],
    const device float* K [[buffer(1)]],
    const device float* V [[buffer(2)]],
    device half* Qh [[buffer(3)]],
    device half* Kh [[buffer(4)]],
    device half* Vh [[buffer(5)]],
    constant VisRopeF16Params& p [[buffer(6)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    int h = int(tgid.x);
    int t = int(tgid.y) * 4 + int(tid >> 5);
    int d = int(tid & 31u);
    if (h >= p.n_head || t >= p.seq_pad) return;
    ulong dst_base = (ulong(h) * ulong(p.seq_pad) + ulong(t)) * 64ul;
    if (t >= p.seq_len) {
        Qh[dst_base + ulong(d)] = half(0.0h);
        Qh[dst_base + ulong(d + 32)] = half(0.0h);
        Kh[dst_base + ulong(d)] = half(0.0h);
        Kh[dst_base + ulong(d + 32)] = half(0.0h);
        Vh[dst_base + ulong(d)] = half(0.0h);
        Vh[dst_base + ulong(d + 32)] = half(0.0h);
        return;
    }
    int dim = p.n_head * 64;
    ulong src_base = ulong(t) * ulong(dim) + ulong(h) * 64ul;
    const device float* qp = Q + src_base;
    const device float* kp = K + src_base;
    const device float* vp = V + src_base;
    float cc, sc, cr, sr;
    mtl_vit_rope_angles(t, p.gs, d, 32, cc, sc, cr, sr);
    int pd = d ^ 1;
    float sgn = (d & 1) ? 1.0f : -1.0f;
    Qh[dst_base + ulong(d)] = half((qp[d] * cc + sgn * qp[pd] * sc) * p.q_scale);
    Qh[dst_base + ulong(d + 32)] = half((qp[d + 32] * cr + sgn * qp[pd + 32] * sr) * p.q_scale);
    Kh[dst_base + ulong(d)] = half(kp[d] * cc + sgn * kp[pd] * sc);
    Kh[dst_base + ulong(d + 32)] = half(kp[d + 32] * cr + sgn * kp[pd + 32] * sr);
    Vh[dst_base + ulong(d)] = half(vp[d]);
    Vh[dst_base + ulong(d + 32)] = half(vp[d + 32]);
}

kernel void mtl_vit_attn_simd_f16(
    const device half* Qh [[buffer(0)]],
    const device half* Kh [[buffer(1)]],
    const device half* Vh [[buffer(2)]],
    device float* O [[buffer(3)]],
    constant VisRopeF16Params& p [[buffer(4)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]]
) {
    int h = int(tgid.x);
    int q0 = int(tgid.y) * 32;
    if (h >= p.n_head || q0 >= p.seq_len) return;
    ulong h_off = ulong(h) * ulong(p.seq_pad) * 64ul;
    const device half* Qp = Qh + h_off;
    const device half* Kp = Kh + h_off;
    const device half* Vp = Vh + h_off;

    threadgroup half sm_q[32 * 64];
    threadgroup half sm_k[32 * 64];
    threadgroup half sm_v[32 * 64];
    threadgroup float sm_s[32 * 32];
    threadgroup half sm_p[32 * 32];
    threadgroup float sm_o[32 * 64];
    threadgroup float sm_m[32];
    threadgroup float sm_l[32];
    threadgroup float sm_eo[32];

    for (int idx4 = int(tid); idx4 < 32 * 16; idx4 += 128) {
        int r = idx4 >> 4;
        int c4 = idx4 & 15;
        reinterpret_cast<threadgroup half4*>(sm_q)[idx4] = (q0 + r < p.seq_len)
            ? reinterpret_cast<const device half4*>(Qp + ulong(q0 + r) * 64ul)[c4]
            : half4(0.0h);
    }
    if (tid < 32u) { sm_m[tid] = -1e30f; sm_l[tid] = 0.0f; sm_eo[tid] = 1.0f; }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    simdgroup_float8x8 acc_o[8];
    for (int i = 0; i < 8; ++i) acc_o[i] = simdgroup_float8x8(0.0f);
    uint qr_base = sg * 8u;

    for (int k0 = 0; k0 < p.seq_len; k0 += 32) {
        int klim = min(32, p.seq_len - k0);
        for (int idx4 = int(tid); idx4 < 32 * 16; idx4 += 128) {
            int r = idx4 >> 4;
            int c4 = idx4 & 15;
            if (r < klim) {
                reinterpret_cast<threadgroup half4*>(sm_k)[idx4] = reinterpret_cast<const device half4*>(Kp + ulong(k0 + r) * 64ul)[c4];
                reinterpret_cast<threadgroup half4*>(sm_v)[idx4] = reinterpret_cast<const device half4*>(Vp + ulong(k0 + r) * 64ul)[c4];
            } else {
                reinterpret_cast<threadgroup half4*>(sm_k)[idx4] = half4(0.0h);
                reinterpret_cast<threadgroup half4*>(sm_v)[idx4] = half4(0.0h);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        simdgroup_float8x8 s0(0.0f), s1(0.0f), s2(0.0f), s3(0.0f);
        for (int kk = 0; kk < 64; kk += 8) {
            simdgroup_half8x8 aq, bk0, bk1, bk2, bk3;
            simdgroup_load(aq, sm_q + qr_base * 64 + kk, 64, ulong2(0, 0), false);
            simdgroup_load(bk0, sm_k + 0 * 64 + kk, 64, ulong2(0, 0), true);
            simdgroup_load(bk1, sm_k + 8 * 64 + kk, 64, ulong2(0, 0), true);
            simdgroup_load(bk2, sm_k + 16 * 64 + kk, 64, ulong2(0, 0), true);
            simdgroup_load(bk3, sm_k + 24 * 64 + kk, 64, ulong2(0, 0), true);
            simdgroup_multiply_accumulate(s0, aq, bk0, s0);
            simdgroup_multiply_accumulate(s1, aq, bk1, s1);
            simdgroup_multiply_accumulate(s2, aq, bk2, s2);
            simdgroup_multiply_accumulate(s3, aq, bk3, s3);
        }
        simdgroup_store(s0, sm_s + qr_base * 32 + 0, 32);
        simdgroup_store(s1, sm_s + qr_base * 32 + 8, 32);
        simdgroup_store(s2, sm_s + qr_base * 32 + 16, 32);
        simdgroup_store(s3, sm_s + qr_base * 32 + 24, 32);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (int r = 0; r < 8; ++r) {
            int row = int(qr_base) + r;
            bool ok = (int(lane) < klim);
            float sc = ok ? sm_s[row * 32 + int(lane)] : -1e30f;
            float mt = simd_max(sc);
            float m_old = sm_m[row];
            float m_new = fmax(m_old, mt);
            float eo = (m_old > -1e29f) ? exp2(m_old - m_new) : 0.0f;
            float pv = ok ? exp2(sc - m_new) : 0.0f;
            float lsum = simd_sum(pv);
            sm_p[row * 32 + int(lane)] = half(pv);
            if (lane == 0u) {
                sm_eo[row] = eo;
                sm_m[row] = m_new;
                sm_l[row] = sm_l[row] * eo + lsum;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (int j = 0; j < 8; ++j) {
            simdgroup_store(acc_o[j], sm_o + qr_base * 64 + j * 8, 64);
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
        for (int r = 0; r < 8; ++r) {
            int row = int(qr_base) + r;
            float eo = sm_eo[row];
            sm_o[row * 64 + int(lane)] *= eo;
            sm_o[row * 64 + int(lane) + 32] *= eo;
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
        for (int j = 0; j < 8; ++j) {
            simdgroup_load(acc_o[j], sm_o + qr_base * 64 + j * 8, 64);
        }

        for (int kk = 0; kk < 32; kk += 8) {
            simdgroup_half8x8 ap;
            simdgroup_load(ap, sm_p + qr_base * 32 + kk, 32);
            for (int j = 0; j < 8; ++j) {
                simdgroup_half8x8 bv;
                simdgroup_load(bv, sm_v + kk * 64 + j * 8, 64);
                simdgroup_multiply_accumulate(acc_o[j], ap, bv, acc_o[j]);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    for (int j = 0; j < 8; ++j) {
        simdgroup_store(acc_o[j], sm_o + qr_base * 64 + j * 8, 64);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    int dim = p.n_head * 64;
    for (int r = 0; r < 8; ++r) {
        int row = int(qr_base) + r;
        int gt = q0 + row;
        if (gt < p.seq_len) {
            float inv_l = (sm_l[row] > 0.0f) ? (1.0f / sm_l[row]) : 0.0f;
            device float* op = O + ulong(gt) * ulong(dim) + ulong(h) * 64ul;
            op[lane] = sm_o[row * 64 + int(lane)] * inv_l;
            op[lane + 32] = sm_o[row * 64 + int(lane) + 32] * inv_l;
        }
    }
}
