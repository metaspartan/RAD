struct RadFluxModParams { int dim; int seq_len; float eps; int mode; };
struct RadFluxGateParams { int dim; int seq_len; int has_b; int use_tanh; };
struct RadFluxRopeParams { int seq_len; int n_head; int dh; float eps; };
struct RadFluxAttnParams { int q_len; int kv_len; int n_head; int dh; int is_causal; };
struct RadFluxVecOpParams { int n; int op; };
struct RadVaeRmsParams { int c; int hw; int do_silu; };
struct RadVaeDupUpParams { int c_in; int c_out; int h; int w; int factor_t; };
struct RadFluxSwiParams { int inner_dim; int seq_len; int write_q8; };
struct RadFluxEulerParams { int n; float dt; };
struct RadVaeGnParams { int c; int h; int w; int groups; float eps; int do_silu; };
struct RadVaeConvParams { int cin; int cout; int hin; int win; int hout; int wout; int kh; int kw; int stride; int pad; int has_bias; };
struct RadVaeUpParams { int c; int h; int w; };
struct RadVaeMidAttnParams { int c; int hw; };
struct RadVaePatchParams { int c_lat; int lh; int lw; float eps; };
struct RadVaeIm2ColParams { int cin; int hin; int win; int hout; int wout; int kh; int kw; int stride; int pad; int y0; int strip_h; int k_raw; int k_pad; };
struct RadVaePackWParams { int cout; int k_raw; int k_pad; };
struct RadVaeHwcChwParams { int cout; int hout; int wout; int y0; int strip_h; int has_bias; };
struct RadFluxQkvH16Params { int seq_len; int seq_pad; int n_head; int dh; };
struct RadVaeGnStatsParams { int c; int hw; int groups; int chunks; };
struct RadVaeGnApplyParams { int c; int hw; int groups; float eps; int do_silu; };
struct RadVaeChwHwcF16Params { int c; int hw; int hw_pad; };

kernel void mtl_rad_flux_adaln_mod(
    device const float* x [[buffer(0)]],
    device const float* mod_vec [[buffer(1)]],
    device float* y [[buffer(2)]],
    constant RadFluxModParams& p [[buffer(3)]],
    uint gid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    int row = int(gid);
    if (row >= p.seq_len) return;
    int no_shift = (p.mode == 2);
    int no_norm = (p.mode == 3 || p.mode == 4);
    int shift_off = (p.mode == 0 || no_norm) ? 0 : p.dim;
    int scale_off = (p.mode == 0 || no_norm) ? p.dim : 0;
    if ((p.dim & 3) == 0) {
        int d4 = p.dim >> 2;
        const device float4* x4 = reinterpret_cast<const device float4*>(x + ulong(row) * ulong(p.dim));
        device float4* y4 = reinterpret_cast<device float4*>(y + ulong(row) * ulong(p.dim));
        const device float4* sc4 = reinterpret_cast<const device float4*>(mod_vec + scale_off);
        const device float4* sh4 = no_shift ? sc4 : reinterpret_cast<const device float4*>(mod_vec + shift_off);
        if (no_norm) {
            for (int i = int(tid); i < d4; i += 256) y4[i] = fma(x4[i], float4(1.0f) + sc4[i], sh4[i]);
            return;
        }
        float s = 0.0f;
        float sq = 0.0f;
        for (int i = int(tid); i < d4; i += 256) {
            float4 v = x4[i];
            s += (v.x + v.y) + (v.z + v.w);
            sq += dot(v, v);
        }
        s = simd_sum(s);
        sq = simd_sum(sq);
        threadgroup float sm1[8];
        threadgroup float sm2[8];
        if (lane == 0) { sm1[sg] = s; sm2[sg] = sq; }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid == 0) {
            float t1 = 0.0f, t2 = 0.0f;
            for (int i = 0; i < 8; ++i) { t1 += sm1[i]; t2 += sm2[i]; }
            float mn = t1 / float(p.dim);
            float var = fmax(0.0f, t2 / float(p.dim) - mn * mn);
            sm1[0] = mn;
            sm2[0] = rsqrt(var + p.eps);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float4 mn4(sm1[0]);
        float4 iv4(sm2[0]);
        for (int i = int(tid); i < d4; i += 256) {
            float4 nh = (x4[i] - mn4) * iv4;
            float4 shv = no_shift ? float4(0.0f) : sh4[i];
            y4[i] = fma(nh, float4(1.0f) + sc4[i], shv);
        }
        return;
    }
    device const float* xr = x + ulong(row) * ulong(p.dim);
    device float* yr = y + ulong(row) * ulong(p.dim);
    float s = 0.0f;
    for (int i = int(tid); i < p.dim; i += 256) s += xr[i];
    s = simd_sum(s);
    threadgroup float sm[8];
    if (lane == 0) sm[sg] = s;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0) {
        float tot = 0.0f;
        for (int i = 0; i < 8; ++i) tot += sm[i];
        sm[0] = tot / float(p.dim);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float mean = sm[0];
    float var = 0.0f;
    for (int i = int(tid); i < p.dim; i += 256) {
        float d = xr[i] - mean;
        var += d * d;
    }
    var = simd_sum(var);
    if (lane == 0) sm[sg] = var;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0) {
        float tot = 0.0f;
        for (int i = 0; i < 8; ++i) tot += sm[i];
        sm[0] = rsqrt(tot / float(p.dim) + p.eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float inv = sm[0];
    for (int i = int(tid); i < p.dim; i += 256) {
        float nh = (xr[i] - mean) * inv;
        float sh = no_shift ? 0.0f : mod_vec[shift_off + i];
        yr[i] = nh * (1.0f + mod_vec[scale_off + i]) + sh;
    }
}

kernel void mtl_rad_flux_gated_res_add(
    device float* x [[buffer(0)]],
    device const float* a [[buffer(1)]],
    device const float* b_in [[buffer(2)]],
    device const float* gate [[buffer(3)]],
    constant RadFluxGateParams& p [[buffer(4)]],
    uint2 gid [[thread_position_in_grid]])
{
    int i4 = int(gid.x);
    int r = int(gid.y);
    int d4 = p.dim >> 2;
    if (i4 < d4 && r < p.seq_len) {
        ulong off = ulong(r) * ulong(d4) + ulong(i4);
        float4 g = reinterpret_cast<device const float4*>(gate)[i4];
        if (p.use_tanh) g = tanh(clamp(g, -10.0f, 10.0f));
        float4 av = reinterpret_cast<device const float4*>(a)[off];
        float4 bv = p.has_b ? reinterpret_cast<device const float4*>(b_in)[off] : float4(0.0f);
        reinterpret_cast<device float4*>(x)[off] += g * (av + bv);
    }
}

kernel void mtl_rad_flux_qk_norm_rope(
    device float* q [[buffer(0)]],
    device float* k [[buffer(1)]],
    device const float* norm_q [[buffer(2)]],
    device const float* norm_k [[buffer(3)]],
    device const float* cos_tbl [[buffer(4)]],
    device const float* sin_tbl [[buffer(5)]],
    constant RadFluxRopeParams& p [[buffer(6)]],
    uint2 gid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]])
{
    int h = int(gid.x);
    int t = int(gid.y);
    if (h >= p.n_head || t >= p.seq_len) return;
    int dh = p.dh;
    ulong off = (ulong(t) * ulong(p.n_head) + ulong(h)) * ulong(dh);
    if (p.eps <= -1.5f) {
        int half_d = dh >> 1;
        bool q_only = (p.eps <= -2.5f);
        ulong cs_base = (ulong(t) * ulong(p.n_head) + ulong(h)) * ulong(half_d);
        for (int i = int(tid); i < half_d; i += 32) {
            float c = cos_tbl[cs_base + ulong(i)];
            float s = sin_tbl[cs_base + ulong(i)];
            float q0 = q[off + ulong(i)];
            float q1 = q[off + ulong(i + half_d)];
            q[off + ulong(i)] = q0 * c - q1 * s;
            q[off + ulong(i + half_d)] = q1 * c + q0 * s;
            if (!q_only) {
                float k0 = k[off + ulong(i)];
                float k1 = k[off + ulong(i + half_d)];
                k[off + ulong(i)] = k0 * c - k1 * s;
                k[off + ulong(i + half_d)] = k1 * c + k0 * s;
            }
        }
        return;
    }
    if (p.eps == 0.0f) {
        int half_d = dh >> 1;
        device const float* ct = cos_tbl + ulong(t) * ulong(dh);
        device const float* st = sin_tbl + ulong(t) * ulong(dh);
        for (int i = int(tid); i < half_d; i += 32) {
            int i0 = 2 * i;
            int i1 = i0 + 1;
            float c = ct[i0];
            float s = st[i0];
            float q0 = q[off + ulong(i0)];
            float q1 = q[off + ulong(i1)];
            q[off + ulong(i0)] = q0 * c - q1 * s;
            q[off + ulong(i1)] = q0 * s + q1 * c;
            float k0 = k[off + ulong(i0)];
            float k1 = k[off + ulong(i1)];
            k[off + ulong(i0)] = k0 * c - k1 * s;
            k[off + ulong(i1)] = k0 * s + k1 * c;
        }
        return;
    }
    if (dh == 128) {
        ulong f4_off = (off >> 2) + ulong(tid);
        ulong cs_off = (ulong(t) * 32ul) + ulong(tid);
        float4 cv = reinterpret_cast<device const float4*>(cos_tbl)[cs_off];
        float4 sv = reinterpret_cast<device const float4*>(sin_tbl)[cs_off];
        float4 nq = reinterpret_cast<device const float4*>(norm_q)[tid];
        float4 nk = reinterpret_cast<device const float4*>(norm_k)[tid];

        float4 qv = reinterpret_cast<device float4*>(q)[f4_off];
        float inv_q = rsqrt(simd_sum(dot(qv, qv)) * (1.0f / 128.0f) + p.eps);
        qv = qv * inv_q * nq;
        reinterpret_cast<device float4*>(q)[f4_off] = float4(
            qv.x * cv.x - qv.y * sv.x,
            qv.x * sv.x + qv.y * cv.x,
            qv.z * cv.z - qv.w * sv.z,
            qv.z * sv.z + qv.w * cv.z
        );

        float4 kv = reinterpret_cast<device float4*>(k)[f4_off];
        float inv_k = rsqrt(simd_sum(dot(kv, kv)) * (1.0f / 128.0f) + p.eps);
        kv = kv * inv_k * nk;
        reinterpret_cast<device float4*>(k)[f4_off] = float4(
            kv.x * cv.x - kv.y * sv.x,
            kv.x * sv.x + kv.y * cv.x,
            kv.z * cv.z - kv.w * sv.z,
            kv.z * sv.z + kv.w * cv.z
        );
        return;
    }
    int half_d = dh >> 1;
    device const float* ct = cos_tbl + ulong(t) * ulong(dh);
    device const float* st = sin_tbl + ulong(t) * ulong(dh);
    threadgroup float sm_v[256];
    threadgroup float sm_inv[1];

    float sq = 0.0f;
    for (int d = int(tid); d < dh; d += 32) {
        float v = q[off + ulong(d)];
        sm_v[d] = v;
        sq += v * v;
    }
    sq = simd_sum(sq);
    if (tid == 0) sm_inv[0] = rsqrt(sq / float(dh) + p.eps);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float inv_q = sm_inv[0];
    for (int d = int(tid); d < dh; d += 32) sm_v[d] = sm_v[d] * inv_q * norm_q[d];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (int i = int(tid); i < half_d; i += 32) {
        int i0 = 2 * i;
        int i1 = i0 + 1;
        float x0 = sm_v[i0];
        float x1 = sm_v[i1];
        float c = ct[i0];
        float s = st[i0];
        q[off + ulong(i0)] = x0 * c - x1 * s;
        q[off + ulong(i1)] = x0 * s + x1 * c;
    }

    float sk = 0.0f;
    for (int d = int(tid); d < dh; d += 32) {
        float v = k[off + ulong(d)];
        sm_v[d] = v;
        sk += v * v;
    }
    sk = simd_sum(sk);
    if (tid == 0) sm_inv[0] = rsqrt(sk / float(dh) + p.eps);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float inv_k = sm_inv[0];
    for (int d = int(tid); d < dh; d += 32) sm_v[d] = sm_v[d] * inv_k * norm_k[d];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (int i = int(tid); i < half_d; i += 32) {
        int i0 = 2 * i;
        int i1 = i0 + 1;
        float x0 = sm_v[i0];
        float x1 = sm_v[i1];
        float c = ct[i0];
        float s = st[i0];
        k[off + ulong(i0)] = x0 * c - x1 * s;
        k[off + ulong(i1)] = x0 * s + x1 * c;
    }
}

kernel void mtl_rad_flux_bidir_attn(
    device const float* q [[buffer(0)]],
    device const float* k [[buffer(1)]],
    device const float* v [[buffer(2)]],
    device float* out [[buffer(3)]],
    constant RadFluxAttnParams& p [[buffer(4)]],
    uint2 gid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    int h = int(gid.x);
    int q0 = int(gid.y) * 16;
    if (h >= p.n_head || q0 >= p.q_len) return;
    int dh = p.dh;
    float scale = rsqrt(float(dh));
    int stride_tok = p.n_head * dh;

    threadgroup half sm_q[16 * 128];
    threadgroup half sm_kv[32 * 128];
    threadgroup float sm_o[16 * 128];
    threadgroup float sm_s[16 * 32];
    threadgroup half sm_p[16 * 32];
    threadgroup float sm_m[16];
    threadgroup float sm_l[16];
    threadgroup float sm_eo[16];

    for (int idx = int(tid); idx < 16 * 128; idx += 128) {
        int r = idx >> 7;
        int d = idx & 127;
        int gt = q0 + r;
        sm_q[idx] = (gt < p.q_len && d < dh) ? half(q[ulong(gt) * ulong(stride_tok) + ulong(h * dh + d)]) : half(0.0h);
        sm_o[idx] = 0.0f;
    }
    if (tid < 16u) {
        sm_m[tid] = -1e30f;
        sm_l[tid] = 0.0f;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    int sg_q = int(sg) >> 1;
    int sg_c = int(sg) & 1;

    int k_end = p.is_causal ? min(p.kv_len, q0 + 16) : p.kv_len;
    for (int k0 = 0; k0 < k_end; k0 += 32) {
        int klim = min(32, p.kv_len - k0);
        for (int idx = int(tid); idx < 32 * 128; idx += 128) {
            int r = idx >> 7;
            int d = idx & 127;
            sm_kv[idx] = (r < klim && d < dh) ? half(k[ulong(k0 + r) * ulong(stride_tok) + ulong(h * dh + d)]) : half(0.0h);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        simdgroup_float8x8 s0(0.0f), s1(0.0f);
        int qr = sg_q * 8;
        int kc0 = sg_c * 16;
        for (int kk = 0; kk < 128; kk += 8) {
            simdgroup_half8x8 qa, kb0, kb1;
            simdgroup_load(qa, &sm_q[qr * 128 + kk], 128);
            simdgroup_load(kb0, &sm_kv[kc0 * 128 + kk], 128, ulong2(0), true);
            simdgroup_load(kb1, &sm_kv[(kc0 + 8) * 128 + kk], 128, ulong2(0), true);
            simdgroup_multiply_accumulate(s0, qa, kb0, s0);
            simdgroup_multiply_accumulate(s1, qa, kb1, s1);
        }
        simdgroup_store(s0, &sm_s[qr * 32 + kc0], 32);
        simdgroup_store(s1, &sm_s[qr * 32 + kc0 + 8], 32);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (sg < 2u) {
            int rbase = int(sg) * 8;
            for (int r = 0; r < 8; ++r) {
                int row = rbase + r;
                int gq = q0 + row;
                int gk = k0 + int(lane);
                bool ok = (int(lane) < klim) && (!p.is_causal || gk <= gq);
                float sc = ok ? (sm_s[row * 32 + int(lane)] * scale) : -1e30f;
                float mt = simd_max(sc);
                float m_old = sm_m[row];
                float m_new = max(m_old, mt);
                float eo = (m_old > -1e29f) ? exp(m_old - m_new) : 0.0f;
                float pv = (sc > -1e20f) ? exp(sc - m_new) : 0.0f;
                float lsum = simd_sum(pv);
                sm_p[row * 32 + int(lane)] = half(pv);
                if (lane == 0u) {
                    sm_eo[row] = eo;
                    sm_m[row] = m_new;
                    sm_l[row] = sm_l[row] * eo + lsum;
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (int idx = int(tid); idx < 16 * 128; idx += 128) {
            int r = idx >> 7;
            sm_o[idx] *= sm_eo[r];
        }
        for (int idx = int(tid); idx < 32 * 128; idx += 128) {
            int r = idx >> 7;
            int d = idx & 127;
            sm_kv[idx] = (r < klim && d < dh) ? half(v[ulong(k0 + r) * ulong(stride_tok) + ulong(h * dh + d)]) : half(0.0h);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        int dbase = sg_c * 64;
        for (int db = 0; db < 64; db += 8) {
            simdgroup_float8x8 oacc;
            simdgroup_load(oacc, &sm_o[qr * 128 + dbase + db], 128);
            for (int kk = 0; kk < 32; kk += 8) {
                simdgroup_half8x8 pa, vb;
                simdgroup_load(pa, &sm_p[qr * 32 + kk], 32);
                simdgroup_load(vb, &sm_kv[kk * 128 + dbase + db], 128);
                simdgroup_multiply_accumulate(oacc, pa, vb, oacc);
            }
            simdgroup_store(oacc, &sm_o[qr * 128 + dbase + db], 128);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    for (int idx = int(tid); idx < 16 * 128; idx += 128) {
        int r = idx >> 7;
        int d = idx & 127;
        int gt = q0 + r;
        if (gt < p.q_len && d < dh) {
            float inv_l = sm_l[r] > 0.0f ? (1.0f / sm_l[r]) : 0.0f;
            out[ulong(gt) * ulong(stride_tok) + ulong(h * dh + d)] = sm_o[idx] * inv_l;
        }
    }
}

kernel void mtl_rad_flux_bidir_attn_scalar(
    device const float* q [[buffer(0)]],
    device const float* k [[buffer(1)]],
    device const float* v [[buffer(2)]],
    device float* out [[buffer(3)]],
    constant RadFluxAttnParams& p [[buffer(4)]],
    uint2 gid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    int h = int(gid.x);
    int t = int(gid.y);
    if (h >= p.n_head || t >= p.q_len) return;
    int dh = p.dh;
    float scale = rsqrt(float(dh));
    int stride_tok = p.n_head * dh;
    threadgroup float sm_q[2048];
    threadgroup float sm_o[2048];
    threadgroup float sm_red[4];
    ulong qoff = ulong(t) * ulong(stride_tok) + ulong(h * dh);
    for (int d = int(tid); d < dh; d += 128) {
        sm_q[d] = q[qoff + ulong(d)];
        sm_o[d] = 0.0f;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float m_loc = -1e30f;
    float l_loc = 0.0f;
    int k_end = p.is_causal ? min(p.kv_len, t + 1) : p.kv_len;
    for (int s = 0; s < k_end; ++s) {
        ulong koff = ulong(s) * ulong(stride_tok) + ulong(h * dh);
        float prod = 0.0f;
        for (int d = int(tid); d < dh; d += 128) {
            prod += sm_q[d] * k[koff + ulong(d)];
        }
        prod = simd_sum(prod);
        if (lane == 0u) sm_red[sg] = prod;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float sc = ((sm_red[0] + sm_red[1]) + (sm_red[2] + sm_red[3])) * scale;
        float m_new = max(m_loc, sc);
        float eo = exp(m_loc - m_new);
        float ec = exp(sc - m_new);
        l_loc = l_loc * eo + ec;
        for (int d = int(tid); d < dh; d += 128) {
            sm_o[d] = sm_o[d] * eo + ec * v[koff + ulong(d)];
        }
        m_loc = m_new;
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    float inv_l = l_loc > 0.0f ? (1.0f / l_loc) : 0.0f;
    for (int d = int(tid); d < dh; d += 128) {
        out[qoff + ulong(d)] = sm_o[d] * inv_l;
    }
}

kernel void mtl_rad_flux_swiglu_split(
    device const float* x [[buffer(0)]],
    device float* out_f32 [[buffer(1)]],
    device q8_1_blk* out_q8 [[buffer(2)]],
    constant RadFluxSwiParams& p [[buffer(3)]],
    uint2 gid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    int blk = int(gid.x) * 4 + int(sg);
    int r = int(gid.y);
    int nblk = p.inner_dim >> 5;
    if (blk >= nblk || r >= p.seq_len) return;
    int col = blk * 32 + int(lane);
    ulong src_base = ulong(r) * ulong(p.inner_dim * 2);
    float g = x[src_base + ulong(col)];
    float u = x[src_base + ulong(p.inner_dim + col)];
    float act = (g / (1.0f + exp(-g))) * u;
    out_f32[ulong(r) * ulong(p.inner_dim) + ulong(col)] = act;
    if (p.write_q8 != 0) {
        float amax = simd_max(fabs(act));
        float d = amax / 127.0f;
        float inv = d > 0.0f ? (1.0f / d) : 0.0f;
        int q = clamp(int(rint(act * inv)), -127, 127);
        int sumi = simd_sum(q);
        threadgroup char sm_q[128];
        sm_q[sg * 32 + lane] = char(q);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (lane < 8) {
            device q8_1_blk& dst = out_q8[ulong(r) * ulong(nblk) + ulong(blk)];
            if (lane == 0) {
                dst.d = d;
                dst.s = sumi;
            }
            int o = int(sg) * 32 + int(lane) * 4;
            dst.q[lane] = char4(sm_q[o], sm_q[o + 1], sm_q[o + 2], sm_q[o + 3]);
        }
    }
}

kernel void mtl_rad_flux_silu(
    device const float* x [[buffer(0)]],
    device float* y [[buffer(1)]],
    constant RadFluxEulerParams& p [[buffer(2)]],
    uint gid [[thread_position_in_grid]])
{
    if (int(gid) < p.n) {
        float v = x[gid];
        y[gid] = v / (1.0f + exp(-v));
    }
}

kernel void mtl_rad_flux_euler_step(
    device float* latents [[buffer(0)]],
    device const float* vel [[buffer(1)]],
    constant RadFluxEulerParams& p [[buffer(2)]],
    uint gid [[thread_position_in_grid]])
{
    if (int(gid) < p.n) {
        latents[gid] += p.dt * vel[gid];
    }
}

kernel void mtl_rad_vae_groupnorm_silu(
    device const float* x [[buffer(0)]],
    device const float* w [[buffer(1)]],
    device const float* b [[buffer(2)]],
    device float* y [[buffer(3)]],
    constant RadVaeGnParams& p [[buffer(4)]],
    uint gid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    int g = int(gid);
    if (g >= p.groups) return;
    int cpg = p.c / p.groups;
    int hw = p.h * p.w;
    int total = cpg * hw;
    int c0 = g * cpg;
    float s = 0.0f;
    for (int idx = int(tid); idx < total; idx += 256) {
        int lc = idx / hw;
        int sp = idx - lc * hw;
        s += x[ulong(c0 + lc) * ulong(hw) + ulong(sp)];
    }
    s = simd_sum(s);
    threadgroup float sm[8];
    if (lane == 0) sm[sg] = s;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0) {
        float tot = 0.0f;
        for (int i = 0; i < 8; ++i) tot += sm[i];
        sm[0] = tot / float(total);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float mean = sm[0];
    float var = 0.0f;
    for (int idx = int(tid); idx < total; idx += 256) {
        int lc = idx / hw;
        int sp = idx - lc * hw;
        float d = x[ulong(c0 + lc) * ulong(hw) + ulong(sp)] - mean;
        var += d * d;
    }
    var = simd_sum(var);
    if (lane == 0) sm[sg] = var;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0) {
        float tot = 0.0f;
        for (int i = 0; i < 8; ++i) tot += sm[i];
        sm[0] = rsqrt(tot / float(total) + p.eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float inv = sm[0];
    for (int idx = int(tid); idx < total; idx += 256) {
        int lc = idx / hw;
        int sp = idx - lc * hw;
        int ch = c0 + lc;
        ulong off = ulong(ch) * ulong(hw) + ulong(sp);
        float v = (x[off] - mean) * inv * w[ch] + b[ch];
        if (p.do_silu != 0) v = v / (1.0f + exp(-v));
        y[off] = v;
    }
}

kernel void mtl_rad_vae_conv2d(
    device const float* x [[buffer(0)]],
    device const float* weight [[buffer(1)]],
    device const float* bias [[buffer(2)]],
    device float* y [[buffer(3)]],
    constant RadVaeConvParams& p [[buffer(4)]],
    uint3 gid [[thread_position_in_grid]])
{
    int ox = int(gid.x);
    int oy = int(gid.y);
    int oc = int(gid.z);
    if (ox >= p.wout || oy >= p.hout || oc >= p.cout) return;
    float acc = p.has_bias != 0 ? bias[oc] : 0.0f;
    ulong in_hw = ulong(p.hin) * ulong(p.win);
    ulong w_oc_base = ulong(oc) * ulong(p.cin * p.kh * p.kw);
    if (p.kh == 1 && p.kw == 1) {
        int iy = oy * p.stride - p.pad;
        int ix = ox * p.stride - p.pad;
        if (iy >= 0 && iy < p.hin && ix >= 0 && ix < p.win) {
            ulong sp = ulong(iy) * ulong(p.win) + ulong(ix);
            for (int ic = 0; ic < p.cin; ++ic) {
                acc = fma(x[ulong(ic) * in_hw + sp], weight[w_oc_base + ulong(ic)], acc);
            }
        }
    } else {
        for (int ic = 0; ic < p.cin; ++ic) {
            ulong x_c = ulong(ic) * in_hw;
            ulong w_c = w_oc_base + ulong(ic) * ulong(p.kh * p.kw);
            for (int ky = 0; ky < p.kh; ++ky) {
                int iy = oy * p.stride - p.pad + ky;
                if (iy < 0 || iy >= p.hin) continue;
                ulong x_row = x_c + ulong(iy) * ulong(p.win);
                ulong w_row = w_c + ulong(ky) * ulong(p.kw);
                for (int kx = 0; kx < p.kw; ++kx) {
                    int ix = ox * p.stride - p.pad + kx;
                    if (ix >= 0 && ix < p.win) {
                        acc = fma(x[x_row + ulong(ix)], weight[w_row + ulong(kx)], acc);
                    }
                }
            }
        }
    }
    y[(ulong(oc) * ulong(p.hout) + ulong(oy)) * ulong(p.wout) + ulong(ox)] = acc;
}

kernel void mtl_rad_vae_upsample2x(
    device const float* x [[buffer(0)]],
    device float* y [[buffer(1)]],
    constant RadVaeUpParams& p [[buffer(2)]],
    uint3 gid [[thread_position_in_grid]])
{
    int ox = int(gid.x);
    int oy = int(gid.y);
    int c = int(gid.z);
    int oh = p.h * 2;
    int ow = p.w * 2;
    if (ox >= ow || oy >= oh || c >= p.c) return;
    int ix = ox >> 1;
    int iy = oy >> 1;
    y[(ulong(c) * ulong(oh) + ulong(oy)) * ulong(ow) + ulong(ox)] =
        x[(ulong(c) * ulong(p.h) + ulong(iy)) * ulong(p.w) + ulong(ix)];
}

kernel void mtl_rad_vae_mid_attn(
    device const float* q [[buffer(0)]],
    device const float* k [[buffer(1)]],
    device const float* v [[buffer(2)]],
    device float* out [[buffer(3)]],
    constant RadVaeMidAttnParams& p [[buffer(4)]],
    uint gid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    int qi = int(gid);
    if (qi >= p.hw) return;
    int c = p.c;
    ulong hw_u = ulong(p.hw);
    float scale = rsqrt(float(c));
    threadgroup float sm_q[2048];
    threadgroup float sm_o[2048];
    threadgroup float sm_red[8];
    for (int d = int(tid); d < c; d += 256) {
        sm_q[d] = q[ulong(d) * hw_u + ulong(qi)];
        sm_o[d] = 0.0f;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float m_loc = -1e30f;
    float l_loc = 0.0f;
    for (int ki = 0; ki < p.hw; ++ki) {
        float dot = 0.0f;
        for (int d = int(tid); d < c; d += 256) dot += sm_q[d] * k[ulong(d) * hw_u + ulong(ki)];
        dot = simd_sum(dot);
        if (lane == 0) sm_red[sg] = dot;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid == 0) {
            float tot = 0.0f;
            for (int i = 0; i < 8; ++i) tot += sm_red[i];
            sm_red[0] = tot * scale;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float sc = sm_red[0];
        float m_new = max(m_loc, sc);
        float eo = exp(m_loc - m_new);
        float ec = exp(sc - m_new);
        l_loc = l_loc * eo + ec;
        for (int d = int(tid); d < c; d += 256) {
            sm_o[d] = sm_o[d] * eo + ec * v[ulong(d) * hw_u + ulong(ki)];
        }
        m_loc = m_new;
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    float inv_l = l_loc > 0.0f ? (1.0f / l_loc) : 0.0f;
    for (int d = int(tid); d < c; d += 256) {
        out[ulong(d) * hw_u + ulong(qi)] = sm_o[d] * inv_l;
    }
}

kernel void mtl_rad_vae_bn_unpatchify(
    device const float* lat_seq [[buffer(0)]],
    device const float* bn_mean [[buffer(1)]],
    device const float* bn_var [[buffer(2)]],
    device float* out [[buffer(3)]],
    constant RadVaePatchParams& p [[buffer(4)]],
    uint3 gid [[thread_position_in_grid]])
{
    int x = int(gid.x);
    int y = int(gid.y);
    int c = int(gid.z);
    int oh = p.lh * 2;
    int ow = p.lw * 2;
    if (x >= ow || y >= oh || c >= p.c_lat) return;
    int py = y >> 1;
    int px = x >> 1;
    int ry = y & 1;
    int rx = x & 1;
    int ch_pack = c * 4 + ry * 2 + rx;
    int tok = py * p.lw + px;
    float v = lat_seq[ulong(tok) * ulong(p.c_lat * 4) + ulong(ch_pack)];
    float std_v = sqrt(bn_var[ch_pack] + p.eps);
    v = v * std_v + bn_mean[ch_pack];
    out[(ulong(c) * ulong(oh) + ulong(y)) * ulong(ow) + ulong(x)] = v;
}

kernel void mtl_rad_vae_patchify_bn(
    device const float* lat [[buffer(0)]],
    device const float* bn_mean [[buffer(1)]],
    device const float* bn_var [[buffer(2)]],
    device float* out_seq [[buffer(3)]],
    constant RadVaePatchParams& p [[buffer(4)]],
    uint3 gid [[thread_position_in_grid]])
{
    int x = int(gid.x);
    int y = int(gid.y);
    int c = int(gid.z);
    int oh = p.lh * 2;
    int ow = p.lw * 2;
    if (x >= ow || y >= oh || c >= p.c_lat) return;
    int py = y >> 1;
    int px = x >> 1;
    int ry = y & 1;
    int rx = x & 1;
    int ch_pack = c * 4 + ry * 2 + rx;
    int tok = py * p.lw + px;
    float v = lat[(ulong(c) * ulong(oh) + ulong(y)) * ulong(ow) + ulong(x)];
    float std_v = sqrt(bn_var[ch_pack] + p.eps);
    out_seq[ulong(tok) * ulong(p.c_lat * 4) + ulong(ch_pack)] = (v - bn_mean[ch_pack]) / std_v;
}

kernel void mtl_rad_vae_pack_w_f16(
    device const float* w [[buffer(0)]],
    device half* wh [[buffer(1)]],
    constant RadVaePackWParams& p [[buffer(2)]],
    uint2 gid [[thread_position_in_grid]])
{
    int k = int(gid.x);
    int oc = int(gid.y);
    if (k >= p.k_pad || oc >= p.cout) return;
    wh[ulong(oc) * ulong(p.k_pad) + ulong(k)] = (k < p.k_raw) ? half(w[ulong(oc) * ulong(p.k_raw) + ulong(k)]) : half(0.0h);
}

kernel void mtl_rad_vae_im2col_f16(
    device const float* x [[buffer(0)]],
    device half* xh [[buffer(1)]],
    constant RadVaeIm2ColParams& p [[buffer(2)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint2 ltid [[thread_position_in_threadgroup]])
{
    int p0 = int(tgid.x) * 16;
    int k0 = int(tgid.y) * 16;
    int total_pix = p.strip_h * p.wout;
    threadgroup half sm[16][17];
    int pix_r = p0 + int(ltid.x);
    int k_r = k0 + int(ltid.y);
    half hv = half(0.0h);
    if (pix_r < total_pix && k_r < p.k_raw) {
        int ly = pix_r / p.wout;
        int ox = pix_r - ly * p.wout;
        int oy = p.y0 + ly;
        int ksz = p.kh * p.kw;
        int ic = k_r / ksz;
        int rem = k_r - ic * ksz;
        int ky = rem / p.kw;
        int kx = rem - ky * p.kw;
        int iy = oy * p.stride - p.pad + ky;
        int ix = ox * p.stride - p.pad + kx;
        if (iy >= 0 && iy < p.hin && ix >= 0 && ix < p.win) {
            hv = half(x[(ulong(ic) * ulong(p.hin) + ulong(iy)) * ulong(p.win) + ulong(ix)]);
        }
    }
    sm[ltid.x][ltid.y] = hv;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    int pix_w = p0 + int(ltid.y);
    int k_w = k0 + int(ltid.x);
    if (pix_w < total_pix && k_w < p.k_pad) {
        xh[ulong(pix_w) * ulong(p.k_pad) + ulong(k_w)] = sm[ltid.y][ltid.x];
    }
}

kernel void mtl_rad_vae_im2col_3x3_f16(
    device const float* x [[buffer(0)]], device half* xh [[buffer(1)]],
    constant RadVaeIm2ColParams& p [[buffer(2)]],
    uint3 tgid [[threadgroup_position_in_grid]], uint3 ltid [[thread_position_in_threadgroup]])
{
    int ox0 = int(tgid.x) * 16, ly = int(tgid.y), ic0 = int(tgid.z) * 16;
    if (ly >= p.strip_h || ox0 >= p.wout || ic0 >= p.cin) return;
    int oy = p.y0 + ly, tid = int(ltid.y) * 16 + int(ltid.x), ch = int(ltid.y), ic = ic0 + ch;
    threadgroup half sm_in[16][3][18];
    threadgroup half sm_out[16][145];
    for (int ky = 0; ky < 3; ++ky) {
        int iy = oy - 1 + ky;
        bool row_ok = (ic < p.cin && iy >= 0 && iy < p.hin);
        ulong base = (ulong(ic) * ulong(p.hin) + ulong(iy)) * ulong(p.win);
        for (int dx = int(ltid.x); dx < 18; dx += 16) {
            int ix = ox0 - 1 + dx;
            sm_in[ch][ky][dx] = (row_ok && ix >= 0 && ix < p.win) ? half(x[base + ulong(ix)]) : half(0.0h);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    int px = int(ltid.x), tap0 = ch * 9;
    sm_out[px][tap0 + 0] = sm_in[ch][0][px + 0]; sm_out[px][tap0 + 1] = sm_in[ch][0][px + 1]; sm_out[px][tap0 + 2] = sm_in[ch][0][px + 2];
    sm_out[px][tap0 + 3] = sm_in[ch][1][px + 0]; sm_out[px][tap0 + 4] = sm_in[ch][1][px + 1]; sm_out[px][tap0 + 5] = sm_in[ch][1][px + 2];
    sm_out[px][tap0 + 6] = sm_in[ch][2][px + 0]; sm_out[px][tap0 + 7] = sm_in[ch][2][px + 1]; sm_out[px][tap0 + 8] = sm_in[ch][2][px + 2];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    int k_base = ic0 * 9, k_cnt = min(16, p.cin - ic0) * 9, pix_base = ly * p.wout + ox0;
    int w_lim = min(16, p.wout - ox0), k_end = (ic0 + 16 >= p.cin) ? (p.k_pad - k_base) : k_cnt;
    for (int idx = tid; idx < w_lim * k_end; idx += 256) {
        int lp = idx / k_end, lk = idx - lp * k_end;
        xh[ulong(pix_base + lp) * ulong(p.k_pad) + ulong(k_base + lk)] = (lk < k_cnt) ? sm_out[lp][lk] : half(0.0h);
    }
}

kernel void mtl_rad_vae_hwc_to_chw_bias(
    device const float* y_hwc [[buffer(0)]],
    device const float* bias [[buffer(1)]],
    device float* y_chw [[buffer(2)]],
    constant RadVaeHwcChwParams& p [[buffer(3)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint2 ltid [[thread_position_in_threadgroup]])
{
    int oc0 = int(tgid.x) * 16;
    int p0 = int(tgid.y) * 16;
    int total_pix = p.strip_h * p.wout;
    threadgroup float sm_b[16];
    threadgroup float sm[16][17];
    if (ltid.y == 0u) {
        int oc = oc0 + int(ltid.x);
        sm_b[ltid.x] = (p.has_bias != 0 && oc < p.cout) ? bias[oc] : 0.0f;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    int oc_r = oc0 + int(ltid.x);
    int pix_r = p0 + int(ltid.y);
    float v = 0.0f;
    if (oc_r < p.cout && pix_r < total_pix) {
        v = y_hwc[ulong(pix_r) * ulong(p.cout) + ulong(oc_r)] + sm_b[ltid.x];
    }
    sm[ltid.y][ltid.x] = v;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    int pix_w = p0 + int(ltid.x);
    int oc_w = oc0 + int(ltid.y);
    if (oc_w < p.cout && pix_w < total_pix) {
        int ly = pix_w / p.wout;
        int ox = pix_w - ly * p.wout;
        int oy = p.y0 + ly;
        y_chw[(ulong(oc_w) * ulong(p.hout) + ulong(oy)) * ulong(p.wout) + ulong(ox)] = sm[ltid.x][ltid.y];
    }
}

kernel void mtl_rad_flux_qkv_to_h16(
    device const float* q_in [[buffer(0)]],
    device const float* k_in [[buffer(1)]],
    device const float* v_in [[buffer(2)]],
    device half* q_out [[buffer(3)]],
    device half* k_out [[buffer(4)]],
    device half* v_out [[buffer(5)]],
    constant RadFluxQkvH16Params& p [[buffer(6)]],
    uint3 gid [[thread_position_in_grid]])
{
    int d4 = int(gid.x);
    int tok = int(gid.y);
    int h = int(gid.z) / 3;
    int which = int(gid.z) - h * 3;
    if (d4 >= (p.dh >> 2) || tok >= p.seq_pad || h >= p.n_head) return;
    device const float* src = (which == 0) ? q_in : ((which == 1) ? k_in : v_in);
    device half* dst = (which == 0) ? q_out : ((which == 1) ? k_out : v_out);
    ulong dst_off = (ulong(h) * ulong(p.seq_pad) + ulong(tok)) * ulong(p.dh) + ulong(d4 * 4);
    if (tok < p.seq_len) {
        ulong src_off = (ulong(tok) * ulong(p.n_head) + ulong(h)) * ulong(p.dh) + ulong(d4 * 4);
        *reinterpret_cast<device half4*>(dst + dst_off) = half4(clamp(*reinterpret_cast<device const float4*>(src + src_off), -65500.0f, 65500.0f));
    } else {
        *reinterpret_cast<device half4*>(dst + dst_off) = half4(0.0h);
    }
}

kernel void mtl_rad_flux_swiglu_f16(
    device const float* x [[buffer(0)]],
    device half* out_f16 [[buffer(1)]],
    constant RadFluxSwiParams& p [[buffer(2)]],
    uint2 gid [[thread_position_in_grid]])
{
    int col4 = int(gid.x);
    int r = int(gid.y);
    if (col4 >= (p.inner_dim >> 2) || r >= p.seq_len) return;
    ulong src_base = ulong(r) * ulong(p.inner_dim * 2) + ulong(col4 * 4);
    float4 g = *reinterpret_cast<device const float4*>(x + src_base);
    float4 u = *reinterpret_cast<device const float4*>(x + src_base + ulong(p.inner_dim));
    float4 act = (g / (float4(1.0f) + exp(-g))) * u;
    *reinterpret_cast<device half4*>(out_f16 + ulong(r) * ulong(p.inner_dim) + ulong(col4 * 4)) = half4(clamp(act, -65500.0f, 65500.0f));
}

kernel void mtl_rad_vae_chw_to_hwc_f16(
    device const float* q_in [[buffer(0)]],
    device const float* k_in [[buffer(1)]],
    device const float* v_in [[buffer(2)]],
    device half* q_out [[buffer(3)]],
    device half* k_out [[buffer(4)]],
    device half* v_out [[buffer(5)]],
    constant RadVaeChwHwcF16Params& p [[buffer(6)]],
    uint3 gid [[thread_position_in_grid]])
{
    int sp = int(gid.x);
    int ch = int(gid.y);
    int which = int(gid.z);
    if (sp >= p.hw_pad || ch >= p.c || which >= 3) return;
    device const float* src = (which == 0) ? q_in : ((which == 1) ? k_in : v_in);
    device half* dst = (which == 0) ? q_out : ((which == 1) ? k_out : v_out);
    half val = (sp < p.hw) ? half(clamp(src[ulong(ch) * ulong(p.hw) + ulong(sp)], -65500.0f, 65500.0f)) : half(0.0h);
    dst[ulong(sp) * ulong(p.c) + ulong(ch)] = val;
}

kernel void mtl_rad_vae_gn_stats_p1(
    device const float* x [[buffer(0)]],
    device float* partial [[buffer(1)]],
    constant RadVaeGnStatsParams& p [[buffer(2)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    int chunk = int(tgid.x);
    int g = int(tgid.y);
    if (chunk >= p.chunks || g >= p.groups) return;
    int cpg = p.c / p.groups;
    int total4 = (cpg * p.hw) >> 2;
    int per = (total4 + p.chunks - 1) / p.chunks;
    int lo = chunk * per;
    int hi = min(total4, lo + per);
    const device float4* x4 = reinterpret_cast<const device float4*>(x + ulong(g * cpg) * ulong(p.hw));
    float s = 0.0f;
    float s2 = 0.0f;
    for (int i = lo + int(tid); i < hi; i += 256) {
        float4 v = x4[i];
        s += v.x + v.y + v.z + v.w;
        s2 += dot(v, v);
    }
    s = simd_sum(s);
    s2 = simd_sum(s2);
    threadgroup float sm1[8];
    threadgroup float sm2[8];
    if (lane == 0u) { sm1[sg] = s; sm2[sg] = s2; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
        float t1 = 0.0f, t2 = 0.0f;
        for (int i = 0; i < 8; ++i) { t1 += sm1[i]; t2 += sm2[i]; }
        ulong idx = (ulong(g) * ulong(p.chunks) + ulong(chunk)) * 2ul;
        partial[idx + 0ul] = t1;
        partial[idx + 1ul] = t2;
    }
}

kernel void mtl_rad_vae_gn_stats_reduce(
    device const float* partial [[buffer(0)]],
    device float* stats [[buffer(1)]],
    constant RadVaeGnStatsParams& p [[buffer(2)]],
    uint g [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]])
{
    if (int(g) >= p.groups) return;
    int cpg = p.c / p.groups;
    float inv_n = 1.0f / float(cpg * p.hw);
    float s1 = 0.0f, s2 = 0.0f;
    for (int i = int(tid); i < p.chunks; i += 32) {
        ulong idx = (ulong(g) * ulong(p.chunks) + ulong(i)) * 2ul;
        s1 += partial[idx + 0ul];
        s2 += partial[idx + 1ul];
    }
    s1 = simd_sum(s1);
    s2 = simd_sum(s2);
    if (tid == 0u) {
        float mean = s1 * inv_n;
        float var = fmax(0.0f, s2 * inv_n - mean * mean);
        stats[g * 2u + 0u] = mean;
        stats[g * 2u + 1u] = var;
    }
}

kernel void mtl_rad_vae_gn_apply_p2(
    device const float* x [[buffer(0)]],
    device const float* w [[buffer(1)]],
    device const float* b [[buffer(2)]],
    device const float* stats [[buffer(3)]],
    device float* y [[buffer(4)]],
    constant RadVaeGnApplyParams& p [[buffer(5)]],
    uint2 gid [[thread_position_in_grid]])
{
    int sp4 = int(gid.x);
    int ch = int(gid.y);
    int hw4 = p.hw >> 2;
    if (sp4 >= hw4 || ch >= p.c) return;
    int cpg = p.c / p.groups;
    int g = ch / cpg;
    float mean = stats[g * 2 + 0];
    float inv = rsqrt(stats[g * 2 + 1] + p.eps);
    float scale = inv * w[ch];
    float bias = b[ch] - mean * scale;
    ulong off = ulong(ch) * ulong(p.hw) + ulong(sp4 * 4);
    float4 v = *reinterpret_cast<device const float4*>(x + off);
    v = fma(v, float4(scale), float4(bias));
    if (p.do_silu != 0) v = v / (float4(1.0f) + exp(-v));
    *reinterpret_cast<device float4*>(y + off) = v;
}

kernel void mtl_rad_flux_qkv_to_sage(
    device const float* q_in [[buffer(0)]],
    device const float* k_in [[buffer(1)]],
    device const float* v_in [[buffer(2)]],
    device int8_t* q_i8 [[buffer(3)]],
    device int8_t* k_i8 [[buffer(4)]],
    device half* v_h16 [[buffer(5)]],
    device float* sq [[buffer(6)]],
    device float* sk [[buffer(7)]],
    constant RadFluxQkvH16Params& p [[buffer(8)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]])
{
    int tok = int(tgid.x);
    int h = int(tgid.y);
    int which = int(tgid.z);
    if (tok >= p.seq_pad || h >= p.n_head || which >= 3) return;
    ulong ho = (ulong(h) * ulong(p.seq_pad) + ulong(tok)) * 128ul + ulong(lane) * 4ul;
    if (tok >= p.seq_len) {
        if (which == 0) {
            *reinterpret_cast<device char4*>(q_i8 + ho) = char4(0);
            if (lane == 0u) sq[ulong(h) * ulong(p.seq_pad) + ulong(tok)] = 0.0f;
        } else if (which == 1) {
            *reinterpret_cast<device char4*>(k_i8 + ho) = char4(0);
            if (lane == 0u) sk[ulong(h) * ulong(p.seq_pad) + ulong(tok)] = 0.0f;
        } else {
            *reinterpret_cast<device half4*>(v_h16 + ho) = half4(0.0h);
        }
        return;
    }
    bool in_dh = (int(lane) < (p.dh >> 2));
    int stride_tok = p.n_head * p.dh;
    ulong src_off = ulong(tok) * ulong(stride_tok) + ulong(h * p.dh) + ulong(lane) * 4ul;
    if (which == 2) {
        float4 fv = in_dh ? *reinterpret_cast<device const float4*>(v_in + src_off) : float4(0.0f);
        *reinterpret_cast<device half4*>(v_h16 + ho) = half4(fv);
        return;
    }
    device const float* src = (which == 0) ? q_in : k_in;
    float4 fv = in_dh ? *reinterpret_cast<device const float4*>(src + src_off) : float4(0.0f);
    float4 av = fabs(fv);
    float mx = simd_max(fmax(fmax(av.x, av.y), fmax(av.z, av.w)));
    float s = mx * (1.0f / 127.0f);
    float inv = (mx > 1e-8f) ? (127.0f / mx) : 0.0f;
    char4 qv = char4(clamp(rint(fv * inv), -127.0f, 127.0f));
    if (which == 0) {
        *reinterpret_cast<device char4*>(q_i8 + ho) = qv;
        if (lane == 0u) sq[ulong(h) * ulong(p.seq_pad) + ulong(tok)] = s;
    } else {
        *reinterpret_cast<device char4*>(k_i8 + ho) = qv;
        if (lane == 0u) sk[ulong(h) * ulong(p.seq_pad) + ulong(tok)] = s;
    }
}

struct RadLlmScaleAddParams { int n; int B; float scale; };

kernel void mtl_rad_llm_scale_add(
    device float* dst [[buffer(0)]],
    device const float* src [[buffer(1)]],
    constant RadLlmScaleAddParams& p [[buffer(2)]],
    uint2 gid [[thread_position_in_grid]])
{
    int i = int(gid.x);
    int r = int(gid.y);
    if (i >= p.n || r >= p.B) return;
    ulong off = ulong(r) * ulong(p.n) + ulong(i);
    dst[off] += src[off] * p.scale;
}

struct RadLlmActF16Params { int n; int B; int act_kind; };

kernel void mtl_rad_llm_act_mul_f16(
    device const float* gate [[buffer(0)]],
    device const float* up [[buffer(1)]],
    device half* out_h [[buffer(2)]],
    constant RadLlmActF16Params& p [[buffer(3)]],
    uint2 gid [[thread_position_in_grid]])
{
    int c4 = int(gid.x) * 4;
    int r = int(gid.y);
    if (c4 >= p.n || r >= p.B) return;
    ulong off = ulong(r) * ulong(p.n) + ulong(c4);
    float4 g = *reinterpret_cast<device const float4*>(gate + off);
    float4 u = *reinterpret_cast<device const float4*>(up + off);
    float4 a;
    if (p.act_kind == 1) {
        float4 gc = clamp(g, -10.0f, 10.0f);
        float4 k = clamp(0.7978845608f * (gc + 0.044715f * gc * gc * gc), -10.0f, 10.0f);
        a = 0.5f * g * (1.0f + tanh(k));
    } else {
        a = g / (1.0f + exp(-g));
    }
    *reinterpret_cast<device half4*>(out_h + off) = half4(a * u);
}

kernel void mtl_rad_vae_gn_apply_amax(
    device const float* x [[buffer(0)]],
    device const float* w [[buffer(1)]],
    device const float* b [[buffer(2)]],
    device const float* stats [[buffer(3)]],
    device float* y [[buffer(4)]],
    device float* amax_hw [[buffer(5)]],
    constant RadVaeGnApplyParams& p [[buffer(6)]],
    uint gid [[thread_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]])
{
    threadgroup float sm_scale[512];
    threadgroup float sm_bias[512];
    int cpg = p.c / p.groups;
    for (int ch = int(tid); ch < p.c; ch += 256) {
        int g = ch / cpg;
        float mean = stats[g * 2 + 0];
        float inv = rsqrt(stats[g * 2 + 1] + p.eps);
        float sc = inv * w[ch];
        sm_scale[ch] = sc;
        sm_bias[ch] = b[ch] - mean * sc;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    int sp4 = int(gid);
    int hw4 = p.hw >> 2;
    if (sp4 >= hw4) return;
    const device float4* x4 = reinterpret_cast<const device float4*>(x);
    device float4* y4 = reinterpret_cast<device float4*>(y);
    float4 mx = float4(0.0f);
    for (int ch = 0; ch < p.c; ++ch) {
        ulong off4 = ulong(ch) * ulong(hw4) + ulong(sp4);
        float4 v = fma(x4[off4], float4(sm_scale[ch]), float4(sm_bias[ch]));
        if (p.do_silu != 0) v = v / (float4(1.0f) + exp(-v));
        y4[off4] = v;
        mx = fmax(mx, fabs(v));
    }
    reinterpret_cast<device float4*>(amax_hw)[sp4] = mx;
}

struct RadFluxVColChunkParams { int seq_len; int n_head; int chunks; };

kernel void mtl_rad_flux_v_col_scale_p1(
    device const float* v_in [[buffer(0)]],
    device float4* partial [[buffer(1)]],
    constant RadFluxVColChunkParams& p [[buffer(2)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    int h = int(tgid.x);
    int ch = int(tgid.y);
    if (h >= p.n_head || ch >= p.chunks) return;
    int per = (p.seq_len + p.chunks - 1) / p.chunks;
    int lo = ch * per;
    int hi = min(p.seq_len, lo + per);
    int stride_tok = p.n_head * 32;
    const device float4* v4 = reinterpret_cast<const device float4*>(v_in);
    ulong h_d4 = ulong(h) * 32ul + ulong(lane);
    float4 mx = float4(0.0f);
    for (int t = lo + int(sg); t < hi; t += 8) {
        mx = fmax(mx, fabs(v4[ulong(t) * ulong(stride_tok) + h_d4]));
    }
    threadgroup float4 sm[8][32];
    sm[sg][lane] = mx;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u) {
        float4 gm = fmax(fmax(fmax(sm[0][lane], sm[1][lane]), fmax(sm[2][lane], sm[3][lane])),
                         fmax(fmax(sm[4][lane], sm[5][lane]), fmax(sm[6][lane], sm[7][lane])));
        partial[(ulong(h) * ulong(p.chunks) + ulong(ch)) * 32ul + ulong(lane)] = gm;
    }
}

kernel void mtl_rad_flux_v_col_scale_p2(
    device const float4* partial [[buffer(0)]],
    device float* sv [[buffer(1)]],
    device float* inv_sv [[buffer(2)]],
    constant RadFluxVColChunkParams& p [[buffer(3)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]])
{
    int h = int(tgid);
    if (h >= p.n_head) return;
    float4 gm = float4(0.0f);
    for (int ch = 0; ch < p.chunks; ++ch) {
        gm = fmax(gm, partial[(ulong(h) * ulong(p.chunks) + ulong(ch)) * 32ul + ulong(lane)]);
    }
    ulong o = ulong(h) * 32ul + ulong(lane);
    reinterpret_cast<device float4*>(sv)[o] = gm * (1.0f / 127.0f);
    reinterpret_cast<device float4*>(inv_sv)[o] = float4(
        (gm.x > 1e-8f) ? (127.0f / gm.x) : 0.0f,
        (gm.y > 1e-8f) ? (127.0f / gm.y) : 0.0f,
        (gm.z > 1e-8f) ? (127.0f / gm.z) : 0.0f,
        (gm.w > 1e-8f) ? (127.0f / gm.w) : 0.0f);
}

kernel void mtl_rad_flux_v_col_scale(
    device const float* v_in [[buffer(0)]],
    device float* sv [[buffer(1)]],
    device float* inv_sv [[buffer(2)]],
    constant RadFluxQkvH16Params& p [[buffer(3)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]])
{
    int h = int(tgid.x);
    int half_id = int(tgid.y);
    if (h >= p.n_head || half_id >= 2) return;
    int lane16 = int(tid & 15u);
    int grp = int(tid >> 4);
    int d4 = half_id * 16 + lane16;
    int d4_lim = p.dh >> 2;
    int stride_tok = p.n_head * d4_lim;
    const device float4* v4 = reinterpret_cast<const device float4*>(v_in);
    ulong h_d4 = ulong(h) * ulong(d4_lim) + ulong(d4);
    float4 mx = float4(0.0f);
    if (d4 < d4_lim) {
        for (int t = grp; t < p.seq_len; t += 16) {
            mx = fmax(mx, fabs(v4[ulong(t) * ulong(stride_tok) + h_d4]));
        }
    }
    threadgroup float4 sm[16][16];
    sm[grp][lane16] = mx;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid < 16u) {
        float4 gm = sm[0][tid];
        for (int i = 1; i < 16; ++i) gm = fmax(gm, sm[i][tid]);
        float4 s = gm * (1.0f / 127.0f);
        float4 iv = float4(
            (gm.x > 1e-8f) ? (127.0f / gm.x) : 0.0f,
            (gm.y > 1e-8f) ? (127.0f / gm.y) : 0.0f,
            (gm.z > 1e-8f) ? (127.0f / gm.z) : 0.0f,
            (gm.w > 1e-8f) ? (127.0f / gm.w) : 0.0f
        );
        ulong out_idx = ulong(h) * 32ul + ulong(half_id * 16 + int(tid));
        reinterpret_cast<device float4*>(sv)[out_idx] = s;
        reinterpret_cast<device float4*>(inv_sv)[out_idx] = iv;
    }
}

struct RadFluxRopeSage2Params { int seq_len; int seq_pad; int n_head; int dh; float eps; };

kernel void mtl_rad_flux_qk_norm_rope_to_sage2(
    device const float* q [[buffer(0)]],
    device const float* k [[buffer(1)]],
    device const float* norm_q [[buffer(2)]],
    device const float* norm_k [[buffer(3)]],
    device const float* cos_tbl [[buffer(4)]],
    device const float* sin_tbl [[buffer(5)]],
    device int8_t* q_i8 [[buffer(6)]],
    device int8_t* k_i8 [[buffer(7)]],
    device float* sq [[buffer(8)]],
    device float* sk [[buffer(9)]],
    constant RadFluxRopeSage2Params& p [[buffer(10)]],
    uint2 gid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]])
{
    int h = int(gid.x);
    int t = int(gid.y);
    if (h >= p.n_head || t >= p.seq_pad) return;
    ulong ho = (ulong(h) * ulong(p.seq_pad) + ulong(t)) * 128ul + ulong(tid) * 4ul;
    ulong so = ulong(h) * ulong(p.seq_pad) + ulong(t);
    if (t >= p.seq_len) {
        *reinterpret_cast<device char4*>(q_i8 + ho) = char4(0);
        *reinterpret_cast<device char4*>(k_i8 + ho) = char4(0);
        if (tid == 0u) {
            sq[so] = 0.0f;
            sk[so] = 0.0f;
        }
        return;
    }
    uint dh4 = uint(p.dh >> 2);
    bool active = (tid < dh4);
    float4 qr = float4(0.0f);
    float4 kr = float4(0.0f);
    float q_sq = 0.0f;
    float k_sq = 0.0f;
    float4 cv = float4(1.0f), sv = float4(0.0f), nq = float4(0.0f), nk = float4(0.0f), qv = float4(0.0f), kv = float4(0.0f);
    if (active) {
        ulong f4_off = (ulong(t) * ulong(p.n_head) + ulong(h)) * ulong(dh4) + ulong(tid);
        ulong cs_off = ulong(t) * ulong(dh4) + ulong(tid);
        cv = reinterpret_cast<device const float4*>(cos_tbl)[cs_off];
        sv = reinterpret_cast<device const float4*>(sin_tbl)[cs_off];
        nq = reinterpret_cast<device const float4*>(norm_q)[tid];
        nk = reinterpret_cast<device const float4*>(norm_k)[tid];
        qv = reinterpret_cast<device const float4*>(q)[f4_off];
        kv = reinterpret_cast<device const float4*>(k)[f4_off];
        q_sq = dot(qv, qv);
        k_sq = dot(kv, kv);
    }
    float inv_q = rsqrt(simd_sum(q_sq) / float(p.dh) + p.eps);
    float inv_k = rsqrt(simd_sum(k_sq) / float(p.dh) + p.eps);
    if (active) {
        qv = qv * inv_q * nq;
        qr = float4(qv.x * cv.x - qv.y * sv.x, qv.x * sv.x + qv.y * cv.x, qv.z * cv.z - qv.w * sv.z, qv.z * sv.z + qv.w * cv.z);
        kv = kv * inv_k * nk;
        kr = float4(kv.x * cv.x - kv.y * sv.x, kv.x * sv.x + kv.y * cv.x, kv.z * cv.z - kv.w * sv.z, kv.z * sv.z + kv.w * cv.z);
    }
    float4 aq = fabs(qr);
    float mq = simd_max(fmax(fmax(aq.x, aq.y), fmax(aq.z, aq.w)));
    float iq = (mq > 1e-8f) ? (127.0f / mq) : 0.0f;
    *reinterpret_cast<device char4*>(q_i8 + ho) = active ? char4(clamp(rint(qr * iq), -127.0f, 127.0f)) : char4(0);
    if (tid == 0u) sq[so] = mq * (1.0f / 127.0f);

    float4 ak = fabs(kr);
    float mk = simd_max(fmax(fmax(ak.x, ak.y), fmax(ak.z, ak.w)));
    float ik = (mk > 1e-8f) ? (127.0f / mk) : 0.0f;
    *reinterpret_cast<device char4*>(k_i8 + ho) = active ? char4(clamp(rint(kr * ik), -127.0f, 127.0f)) : char4(0);
    if (tid == 0u) sk[so] = mk * (1.0f / 127.0f);
}

kernel void mtl_rad_flux_v_to_sage2(
    device const float* v_in [[buffer(0)]],
    device int8_t* v_i8 [[buffer(1)]],
    device const float* inv_sv [[buffer(2)]],
    constant RadFluxQkvH16Params& p [[buffer(3)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]])
{
    int tok = int(tgid.x);
    int h = int(tgid.y);
    if (tok >= p.seq_pad || h >= p.n_head) return;
    ulong ho = (ulong(h) * ulong(p.seq_pad) + ulong(tok)) * 128ul + ulong(lane) * 4ul;
    if (tok >= p.seq_len || int(lane) * 4 >= p.dh) {
        *reinterpret_cast<device char4*>(v_i8 + ho) = char4(0);
        return;
    }
    int stride_tok = p.n_head * p.dh;
    ulong src_off = ulong(tok) * ulong(stride_tok) + ulong(h * p.dh) + ulong(lane) * 4ul;
    float4 fv = *reinterpret_cast<device const float4*>(v_in + src_off);
    float4 iv = reinterpret_cast<device const float4*>(inv_sv)[ulong(h) * 32ul + ulong(lane)];
    *reinterpret_cast<device char4*>(v_i8 + ho) = char4(clamp(rint(fv * iv), -127.0f, 127.0f));
}

kernel void mtl_rad_flux_qkv_to_sage2(
    device const float* q_in [[buffer(0)]],
    device const float* k_in [[buffer(1)]],
    device const float* v_in [[buffer(2)]],
    device int8_t* q_i8 [[buffer(3)]],
    device int8_t* k_i8 [[buffer(4)]],
    device int8_t* v_i8 [[buffer(5)]],
    device float* sq [[buffer(6)]],
    device float* sk [[buffer(7)]],
    device const float* inv_sv [[buffer(8)]],
    constant RadFluxQkvH16Params& p [[buffer(9)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]])
{
    int tok = int(tgid.x);
    int h = int(tgid.y);
    int which = int(tgid.z);
    if (tok >= p.seq_pad || h >= p.n_head || which >= 3) return;
    ulong ho = (ulong(h) * ulong(p.seq_pad) + ulong(tok)) * 128ul + ulong(lane) * 4ul;
    if (tok >= p.seq_len) {
        if (which == 0) {
            *reinterpret_cast<device char4*>(q_i8 + ho) = char4(0);
            if (lane == 0u) sq[ulong(h) * ulong(p.seq_pad) + ulong(tok)] = 0.0f;
        } else if (which == 1) {
            *reinterpret_cast<device char4*>(k_i8 + ho) = char4(0);
            if (lane == 0u) sk[ulong(h) * ulong(p.seq_pad) + ulong(tok)] = 0.0f;
        } else {
            *reinterpret_cast<device char4*>(v_i8 + ho) = char4(0);
        }
        return;
    }
    int d4_lim = p.dh >> 2;
    bool in_dh = (int(lane) < d4_lim);
    int stride_tok = p.n_head * p.dh;
    ulong src_off = ulong(tok) * ulong(stride_tok) + ulong(h * p.dh) + ulong(lane) * 4ul;
    if (which == 2) {
        float4 fv = in_dh ? *reinterpret_cast<device const float4*>(v_in + src_off) : float4(0.0f);
        float4 iv = reinterpret_cast<device const float4*>(inv_sv)[ulong(h) * 32ul + ulong(lane)];
        *reinterpret_cast<device char4*>(v_i8 + ho) = char4(clamp(rint(fv * iv), -127.0f, 127.0f));
        return;
    }
    device const float* src = (which == 0) ? q_in : k_in;
    float4 fv = in_dh ? *reinterpret_cast<device const float4*>(src + src_off) : float4(0.0f);
    float4 av = fabs(fv);
    float mx = simd_max(fmax(fmax(av.x, av.y), fmax(av.z, av.w)));
    float s = mx * (1.0f / 127.0f);
    float inv = (mx > 1e-8f) ? (127.0f / mx) : 0.0f;
    char4 qv = char4(clamp(rint(fv * inv), -127.0f, 127.0f));
    if (which == 0) {
        *reinterpret_cast<device char4*>(q_i8 + ho) = qv;
        if (lane == 0u) sq[ulong(h) * ulong(p.seq_pad) + ulong(tok)] = s;
    } else {
        *reinterpret_cast<device char4*>(k_i8 + ho) = qv;
        if (lane == 0u) sk[ulong(h) * ulong(p.seq_pad) + ulong(tok)] = s;
    }
}

kernel void mtl_rad_flux_vec_op(
    device const float* a [[buffer(0)]],
    device const float* b [[buffer(1)]],
    device float* y [[buffer(2)]],
    constant RadFluxVecOpParams& p [[buffer(3)]],
    uint gid [[thread_position_in_grid]])
{
    int i = int(gid);
    if (i >= p.n) return;
    float av = a[i];
    if (p.op == 0) {
        y[i] = av * (1.0f + b[i]);
    } else if (p.op == 1) {
        float ac = clamp(av, -10.0f, 10.0f);
        float u = clamp(0.7978845608f * (ac + 0.044715f * ac * ac * ac), -10.0f, 10.0f);
        y[i] = 0.5f * av * (1.0f + tanh(u));
    } else {
        y[i] = tanh(clamp(av, -10.0f, 10.0f));
    }
}

kernel void mtl_rad_vae_rmsnorm_silu(
    device const float* x [[buffer(0)]],
    device const float* gamma [[buffer(1)]],
    device float* y [[buffer(2)]],
    constant RadVaeRmsParams& p [[buffer(3)]],
    uint gid [[thread_position_in_grid]])
{
    if ((p.hw & 3) == 0) {
        int sp4 = int(gid);
        int hw4 = p.hw >> 2;
        if (sp4 >= hw4) return;
        const device float4* x4 = reinterpret_cast<const device float4*>(x);
        device float4* y4 = reinterpret_cast<device float4*>(y);
        float4 sq(0.0f);
        for (int ch = 0; ch < p.c; ++ch) {
            float4 v = x4[ulong(ch) * ulong(hw4) + ulong(sp4)];
            sq = fma(v, v, sq);
        }
        float4 inv = float4(sqrt(float(p.c))) / fmax(sqrt(sq), float4(1e-12f));
        for (int ch = 0; ch < p.c; ++ch) {
            ulong off = ulong(ch) * ulong(hw4) + ulong(sp4);
            float4 v = x4[off] * inv * gamma[ch];
            if (p.do_silu) v = v / (float4(1.0f) + exp(-v));
            y4[off] = v;
        }
        return;
    }
    int sp = int(gid);
    if (sp >= p.hw) return;
    float sq = 0.0f;
    for (int ch = 0; ch < p.c; ++ch) {
        float v = x[ulong(ch) * ulong(p.hw) + ulong(sp)];
        sq += v * v;
    }
    float inv = sqrt(float(p.c)) / fmax(sqrt(sq), 1e-12f);
    for (int ch = 0; ch < p.c; ++ch) {
        ulong off = ulong(ch) * ulong(p.hw) + ulong(sp);
        float v = x[off] * inv * gamma[ch];
        if (p.do_silu) v = v / (1.0f + exp(-v));
        y[off] = v;
    }
}

kernel void mtl_rad_vae_dup_up2x_add(
    device const float* x [[buffer(0)]],
    device float* y [[buffer(1)]],
    constant RadVaeDupUpParams& p [[buffer(2)]],
    uint3 gid [[thread_position_in_grid]])
{
    int ox = int(gid.x);
    int oy = int(gid.y);
    int oc = int(gid.z);
    int ow = p.w * 2;
    int oh = p.h * 2;
    if (ox >= ow || oy >= oh || oc >= p.c_out) return;
    int ft = p.factor_t < 0 ? -p.factor_t : p.factor_t;
    int dt = p.factor_t < 0 ? 0 : (ft - 1);
    int repeats = (p.c_out * ft * 4) / p.c_in;
    int dy = oy & 1;
    int dx = ox & 1;
    int k = ((oc * ft + dt) * 2 + dy) * 2 + dx;
    int ic = k / repeats;
    y[(ulong(oc) * ulong(oh) + ulong(oy)) * ulong(ow) + ulong(ox)] +=
        x[(ulong(ic) * ulong(p.h) + ulong(oy >> 1)) * ulong(p.w) + ulong(ox >> 1)];
}

kernel void mtl_rad_vae_mid_attn_simd(
    device const half* qh [[buffer(0)]],
    device const half* kh [[buffer(1)]],
    device const half* vh [[buffer(2)]],
    device float* out [[buffer(3)]],
    constant RadVaeChwHwcF16Params& p [[buffer(4)]],
    uint2 gid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    int c0 = int(gid.x) * 128;
    int q0 = int(gid.y) * 16;
    if (c0 >= p.c || q0 >= p.hw) return;
    int c_tot = p.c;
    float scale = rsqrt(float(c_tot));
    threadgroup half sm_q[16 * 64];
    threadgroup half sm_k[32 * 64];
    threadgroup half sm_v[32 * 128];
    threadgroup float sm_o[16 * 128];
    threadgroup float sm_s[16 * 32];
    threadgroup half sm_p[16 * 32];
    threadgroup float sm_m[16];
    threadgroup float sm_l[16];
    threadgroup float sm_eo[16];

    for (int idx = int(tid); idx < 16 * 128; idx += 128) sm_o[idx] = 0.0f;
    if (tid < 16u) { sm_m[tid] = -1e30f; sm_l[tid] = 0.0f; }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    int sg_q = int(sg) >> 1;
    int sg_c = int(sg) & 1;
    int qr = sg_q * 8;
    int kc0 = sg_c * 16;

    for (int k0 = 0; k0 < p.hw; k0 += 32) {
        int klim = min(32, p.hw - k0);
        simdgroup_float8x8 s0(0.0f), s1(0.0f);
        for (int d0 = 0; d0 < c_tot; d0 += 64) {
            for (int idx = int(tid); idx < 16 * 64; idx += 128) {
                int r = idx >> 6;
                int d = idx & 63;
                int gt = q0 + r;
                sm_q[idx] = (gt < p.hw) ? qh[ulong(gt) * ulong(c_tot) + ulong(d0 + d)] : half(0.0h);
            }
            for (int idx = int(tid); idx < 32 * 64; idx += 128) {
                int r = idx >> 6;
                int d = idx & 63;
                sm_k[idx] = (r < klim) ? kh[ulong(k0 + r) * ulong(c_tot) + ulong(d0 + d)] : half(0.0h);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            for (int kk = 0; kk < 64; kk += 8) {
                simdgroup_half8x8 qa, kb0, kb1;
                simdgroup_load(qa, &sm_q[qr * 64 + kk], 64);
                simdgroup_load(kb0, &sm_k[kc0 * 64 + kk], 64, ulong2(0), true);
                simdgroup_load(kb1, &sm_k[(kc0 + 8) * 64 + kk], 64, ulong2(0), true);
                simdgroup_multiply_accumulate(s0, qa, kb0, s0);
                simdgroup_multiply_accumulate(s1, qa, kb1, s1);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        simdgroup_store(s0, &sm_s[qr * 32 + kc0], 32);
        simdgroup_store(s1, &sm_s[qr * 32 + kc0 + 8], 32);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (sg < 2u) {
            int rbase = int(sg) * 8;
            for (int r = 0; r < 8; ++r) {
                int row = rbase + r;
                float sc = (int(lane) < klim) ? (sm_s[row * 32 + int(lane)] * scale) : -1e30f;
                float mt = simd_max(sc);
                float m_old = sm_m[row];
                float m_new = max(m_old, mt);
                float eo = (m_old > -1e29f) ? exp(m_old - m_new) : 0.0f;
                float pv = (sc > -1e20f) ? exp(sc - m_new) : 0.0f;
                float lsum = simd_sum(pv);
                sm_p[row * 32 + int(lane)] = half(pv);
                if (lane == 0u) { sm_eo[row] = eo; sm_m[row] = m_new; sm_l[row] = sm_l[row] * eo + lsum; }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (int idx = int(tid); idx < 16 * 128; idx += 128) sm_o[idx] *= sm_eo[idx >> 7];
        for (int idx = int(tid); idx < 32 * 128; idx += 128) {
            int r = idx >> 7;
            int d = idx & 127;
            sm_v[idx] = (r < klim) ? vh[ulong(k0 + r) * ulong(c_tot) + ulong(c0 + d)] : half(0.0h);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        int dbase = sg_c * 64;
        for (int db = 0; db < 64; db += 8) {
            simdgroup_float8x8 oacc;
            simdgroup_load(oacc, &sm_o[qr * 128 + dbase + db], 128);
            for (int kk = 0; kk < 32; kk += 8) {
                simdgroup_half8x8 pa, vb;
                simdgroup_load(pa, &sm_p[qr * 32 + kk], 32);
                simdgroup_load(vb, &sm_v[kk * 128 + dbase + db], 128);
                simdgroup_multiply_accumulate(oacc, pa, vb, oacc);
            }
            simdgroup_store(oacc, &sm_o[qr * 128 + dbase + db], 128);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    for (int idx = int(tid); idx < 16 * 128; idx += 128) {
        int r = idx >> 7;
        int d = idx & 127;
        int gt = q0 + r;
        if (gt < p.hw && c0 + d < c_tot) {
            float inv_l = sm_l[r] > 0.0f ? (1.0f / sm_l[r]) : 0.0f;
            out[ulong(c0 + d) * ulong(p.hw) + ulong(gt)] = sm_o[idx] * inv_l;
        }
    }
}

kernel void mtl_q4_0_soa_to_f16(
    const device uchar* W [[buffer(0)]],
    device half* Wh [[buffer(1)]],
    constant GemmParams& p [[buffer(2)]],
    uint gid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]])
{
    int r = int(gid);
    if (r >= p.n) return;
    int nblk = p.k >> 5;
    ulong rbytes = q4_soa_row_bytes(nblk);
    const device uchar* wrow = W + ulong(r) * rbytes;
    const device half* wd = reinterpret_cast<const device half*>(wrow + ulong(nblk) * 16ul);
    device half* dst = Wh + ulong(r) * ulong(p.k);
    for (int b = int(tid); b < nblk; b += 128) {
        half d = wd[b];
        const device uchar* q = wrow + ulong(b) * 16ul;
        device half* db = dst + ulong(b) * 32ul;
        for (int j = 0; j < 16; ++j) {
            uchar byte = q[j];
            db[j] = half(int(byte & 0x0fu) - 8) * d;
            db[j + 16] = half(int(byte >> 4) - 8) * d;
        }
    }
}

kernel void mtl_q8_0_to_f16(
    const device uchar* W [[buffer(0)]],
    device half* Wh [[buffer(1)]],
    constant GemmParams& p [[buffer(2)]],
    uint gid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]])
{
    int r = int(gid);
    if (r >= p.n) return;
    int nblk = p.k >> 5;
    const device uchar* wrow = W + ulong(r) * ulong(nblk) * 34ul;
    device half* dst = Wh + ulong(r) * ulong(p.k);
    for (int b = int(tid); b < nblk; b += 128) {
        const device uchar* bp = wrow + ulong(b) * 34ul;
        half d = *reinterpret_cast<const device half*>(bp);
        const device char* q = reinterpret_cast<const device char*>(bp + 2);
        device half* db = dst + ulong(b) * 32ul;
        for (int j = 0; j < 32; ++j) db[j] = half(q[j]) * d;
    }
}

kernel void mtl_q8_1_to_f16_row(
    const device q8_1_blk* Xq [[buffer(0)]],
    device half* Xh [[buffer(1)]],
    constant GemmParams& p [[buffer(2)]],
    uint gid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]])
{
    int t = int(gid);
    if (t >= p.B) return;
    int nblk = p.k >> 5;
    const device q8_1_blk* xr = Xq + ulong(t) * ulong(nblk);
    device half4* dst4 = reinterpret_cast<device half4*>(Xh + ulong(t) * ulong(p.k));
    for (int b = int(tid); b < nblk; b += 128) {
        const device q8_1_blk& xb = xr[b];
        float d = xb.d;
        device half4* db = dst4 + ulong(b) * 8ul;
        for (int j = 0; j < 8; ++j) {
            float4 v = float4(xb.q[j]) * d;
            db[j] = half4(clamp(v, -65500.0f, 65500.0f));
        }
    }
}

union GemmF16Simd64Sm {
    struct {
        half a[64][40];
        half b[64][40];
    } ab;
    float c[64][64];
};

kernel void mtl_gemm_f16_simd64x64(
    const device half* W [[buffer(0)]],
    const device half* X [[buffer(1)]],
    device float* Y [[buffer(2)]],
    constant GemmParams& p [[buffer(3)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]])
{
    int tiles_n = (p.n + 63) >> 6;
    int tiles_m = (p.B + 63) >> 6;
    int lin = int(tgid.y) * tiles_n + int(tgid.x);
    int gm = 8;
    int panel_size = gm * tiles_n;
    int panel = lin / panel_size;
    int rem = lin - panel * panel_size;
    int first_m = panel * gm;
    int cur_gm = min(gm, tiles_m - first_m);
    int tn = rem / cur_gm;
    int tm = first_m + (rem - tn * cur_gm);
    int n0 = tn * 64;
    int m0 = tm * 64;
    if (n0 >= p.n || m0 >= p.B) return;
    int nt = min(64, p.B - m0);
    int nn = min(64, p.n - n0);

    threadgroup GemmF16Simd64Sm sm;
    uint sg = tid >> 5;
    uint sg_m = (sg >> 1) * 32u;
    uint sg_n = (sg & 1u) * 32u;

    simdgroup_float8x8 c[4][4];
    for (int i = 0; i < 4; ++i)
        for (int j = 0; j < 4; ++j)
            c[i][j] = simdgroup_float8x8(0.0f);

    int r_base = int(tid >> 2);
    int c8 = int(tid & 3u) * 8;

    for (int k0 = 0; k0 < p.k; k0 += 32) {
        bool k_ok = (k0 + c8 < p.k);
        for (int pass = 0; pass < 2; ++pass) {
            int r = pass * 32 + r_base;
            threadgroup half4* da = reinterpret_cast<threadgroup half4*>(&sm.ab.a[r][c8]);
            if (r < nt && k_ok) {
                const device half4* sa = reinterpret_cast<const device half4*>(X + ulong(m0 + r) * ulong(p.k) + ulong(k0 + c8));
                da[0] = sa[0];
                da[1] = sa[1];
            } else {
                da[0] = half4(0.0h);
                da[1] = half4(0.0h);
            }
            threadgroup half4* db = reinterpret_cast<threadgroup half4*>(&sm.ab.b[r][c8]);
            if (r < nn && k_ok) {
                const device half4* sb = reinterpret_cast<const device half4*>(W + ulong(n0 + r) * ulong(p.k) + ulong(k0 + c8));
                db[0] = sb[0];
                db[1] = sb[1];
            } else {
                db[0] = half4(0.0h);
                db[1] = half4(0.0h);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (int kk = 0; kk < 32; kk += 8) {
            simdgroup_half8x8 a[4], b[4];
            for (int i = 0; i < 4; ++i) {
                simdgroup_load(a[i], &sm.ab.a[sg_m + uint(i * 8)][kk], 40);
                simdgroup_load(b[i], &sm.ab.b[sg_n + uint(i * 8)][kk], 40, ulong2(0), true);
            }
            for (int i = 0; i < 4; ++i)
                for (int j = 0; j < 4; ++j)
                    simdgroup_multiply_accumulate(c[i][j], a[i], b[j], c[i][j]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    for (int i = 0; i < 4; ++i)
        for (int j = 0; j < 4; ++j)
            simdgroup_store(c[i][j], &sm.c[sg_m + uint(i * 8)][sg_n + uint(j * 8)], 64);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if ((p.n & 3) == 0 && nn == 64) {
        int n4 = p.n >> 2;
        int n04 = n0 >> 2;
        device float4* y4 = reinterpret_cast<device float4*>(Y);
        for (int idx = int(tid); idx < nt * 16; idx += 128) {
            int m = idx >> 4;
            int col4 = idx & 15;
            const threadgroup float4* src4 = reinterpret_cast<const threadgroup float4*>(&sm.c[m][col4 * 4]);
            y4[ulong(m0 + m) * ulong(n4) + ulong(n04 + col4)] = *src4 * p.scale;
        }
    } else {
        for (int idx = int(tid); idx < nt * nn; idx += 128) {
            int m = idx / nn;
            int n = idx - m * nn;
            Y[ulong(m0 + m) * ulong(p.n) + ulong(n0 + n)] = sm.c[m][n] * p.scale;
        }
    }
}

struct RadFluxAttnH16Params { int q_len; int kv_len; int q_pad; int kv_pad; int n_head; int dh; int is_causal; };

kernel void mtl_rad_flux_mat_to_h16(
    device const float* src [[buffer(0)]],
    device half* dst [[buffer(1)]],
    constant RadFluxQkvH16Params& p [[buffer(2)]],
    uint3 gid [[thread_position_in_grid]])
{
    int d4 = int(gid.x);
    int tok = int(gid.y);
    int h = int(gid.z);
    if (d4 >= (p.dh >> 2) || tok >= p.seq_pad || h >= p.n_head) return;
    ulong dst_off = (ulong(h) * ulong(p.seq_pad) + ulong(tok)) * ulong(p.dh) + ulong(d4 * 4);
    if (tok < p.seq_len) {
        ulong src_off = (ulong(tok) * ulong(p.n_head) + ulong(h)) * ulong(p.dh) + ulong(d4 * 4);
        *reinterpret_cast<device half4*>(dst + dst_off) = half4(clamp(*reinterpret_cast<device const float4*>(src + src_off), -65500.0f, 65500.0f));
    } else {
        *reinterpret_cast<device half4*>(dst + dst_off) = half4(0.0h);
    }
}

union RadFluxAttn64Sm {
    half kv[32 * 136];
    float s[8][256];
};

kernel void mtl_rad_flux_bidir_attn_h16_32x32(
    device const half* qh [[buffer(0)]],
    device const half* kh [[buffer(1)]],
    device const half* vh [[buffer(2)]],
    device float* out [[buffer(3)]],
    constant RadFluxAttnH16Params& p [[buffer(4)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]])
{
    int h = int(tgid.x);
    int tg_q0 = int(tgid.y) * 64;
    if (h >= p.n_head || tg_q0 >= p.q_len) return;
    uint sg = tid >> 5;
    uint lane = tid & 31u;
    int q0 = tg_q0 + int(sg) * 8;
    bool active = (q0 < p.q_len);

    device const half* qh_head = qh + ulong(h) * ulong(p.q_pad) * 128ul;
    device const half* kh_head = kh + ulong(h) * ulong(p.kv_pad) * 128ul;
    device const half* vh_head = vh + ulong(h) * ulong(p.kv_pad) * 128ul;

    threadgroup half sm_q[64 * 136];
    threadgroup RadFluxAttn64Sm sm_u;
    threadgroup half sm_p[8][256];

    for (int idx = int(tid); idx < 64 * 16; idx += 256) {
        int r = idx >> 4;
        int c8 = (idx & 15) * 8;
        int gq = tg_q0 + r;
        threadgroup uint4* dst = reinterpret_cast<threadgroup uint4*>(&sm_q[r * 136 + c8]);
        if (gq < p.q_len) {
            *dst = *reinterpret_cast<const device uint4*>(qh_head + ulong(gq) * 128ul + ulong(c8));
        } else {
            *dst = uint4(0u);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float m_val[8];
    float l_val[8];
    for (int r = 0; r < 8; ++r) { m_val[r] = -1e30f; l_val[r] = 0.0f; }

    simdgroup_float8x8 o_acc[16];
    for (int kk = 0; kk < 16; ++kk) o_acc[kk] = simdgroup_float8x8(0.0f);

    float scale = rsqrt(128.0f) * 1.4426950408889634f;
    int tg_k_end = p.is_causal ? min(p.kv_len, tg_q0 + 64) : p.kv_len;
    int sq_row = int(sg) * 8 * 136;

    for (int k0 = 0; k0 < tg_k_end; k0 += 32) {
        int klim = min(32, p.kv_len - k0);
        device const half* kp = kh_head + ulong(k0) * 128ul;
        device const half* vp = vh_head + ulong(k0) * 128ul;

        for (int idx = int(tid); idx < 32 * 16; idx += 256) {
            int r = idx >> 4;
            int c8 = (idx & 15) * 8;
            *reinterpret_cast<threadgroup uint4*>(&sm_u.kv[r * 136 + c8]) =
                *reinterpret_cast<const device uint4*>(kp + ulong(r) * 128ul + ulong(c8));
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        simdgroup_float8x8 s0(0.0f), s1(0.0f), s2(0.0f), s3(0.0f);
        bool do_sg = active && (!p.is_causal || k0 < q0 + 8);
        if (do_sg) {
            #pragma unroll
            for (int kk = 0; kk < 16; ++kk) {
                simdgroup_half8x8 qa, kb0, kb1, kb2, kb3;
                int off = kk * 8;
                simdgroup_load(qa, &sm_q[sq_row + off], 136);
                simdgroup_load(kb0, &sm_u.kv[0 * 136 + off], 136, ulong2(0), true);
                simdgroup_load(kb1, &sm_u.kv[8 * 136 + off], 136, ulong2(0), true);
                simdgroup_load(kb2, &sm_u.kv[16 * 136 + off], 136, ulong2(0), true);
                simdgroup_load(kb3, &sm_u.kv[24 * 136 + off], 136, ulong2(0), true);
                simdgroup_multiply_accumulate(s0, qa, kb0, s0);
                simdgroup_multiply_accumulate(s1, qa, kb1, s1);
                simdgroup_multiply_accumulate(s2, qa, kb2, s2);
                simdgroup_multiply_accumulate(s3, qa, kb3, s3);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (do_sg) {
            simdgroup_store(s0, &sm_u.s[sg][0], 32);
            simdgroup_store(s1, &sm_u.s[sg][8], 32);
            simdgroup_store(s2, &sm_u.s[sg][16], 32);
            simdgroup_store(s3, &sm_u.s[sg][24], 32);
            simdgroup_barrier(mem_flags::mem_threadgroup);

            float eo_arr[8];
            bool any_rescale = false;
            for (int r = 0; r < 8; ++r) {
                int gq = q0 + r;
                int gk = k0 + int(lane);
                bool ok = (int(lane) < klim) && (!p.is_causal || gk <= gq);
                float sc = ok ? (sm_u.s[sg][r * 32 + int(lane)] * scale) : -1e30f;
                float mt = simd_max(sc);
                float m_old = m_val[r];
                float m_new = max(m_old, mt);
                float eo = (m_old > -1e29f && m_new > m_old) ? exp2(m_old - m_new) : 1.0f;
                float pv = (sc > -1e20f) ? exp2(sc - m_new) : 0.0f;
                float lsum = simd_sum(pv);
                sm_p[sg][r * 32 + int(lane)] = half(pv);
                m_val[r] = m_new;
                l_val[r] = l_val[r] * eo + lsum;
                eo_arr[r] = eo;
                if (eo != 1.0f) any_rescale = true;
            }
            if (any_rescale) {
                for (int db = 0; db < 4; ++db) {
                    simdgroup_store(o_acc[db * 4 + 0], &sm_u.s[sg][0], 32);
                    simdgroup_store(o_acc[db * 4 + 1], &sm_u.s[sg][8], 32);
                    simdgroup_store(o_acc[db * 4 + 2], &sm_u.s[sg][16], 32);
                    simdgroup_store(o_acc[db * 4 + 3], &sm_u.s[sg][24], 32);
                    simdgroup_barrier(mem_flags::mem_threadgroup);
                    for (int r = 0; r < 8; ++r) {
                        if (eo_arr[r] != 1.0f) sm_u.s[sg][r * 32 + int(lane)] *= eo_arr[r];
                    }
                    simdgroup_barrier(mem_flags::mem_threadgroup);
                    simdgroup_load(o_acc[db * 4 + 0], &sm_u.s[sg][0], 32);
                    simdgroup_load(o_acc[db * 4 + 1], &sm_u.s[sg][8], 32);
                    simdgroup_load(o_acc[db * 4 + 2], &sm_u.s[sg][16], 32);
                    simdgroup_load(o_acc[db * 4 + 3], &sm_u.s[sg][24], 32);
                    simdgroup_barrier(mem_flags::mem_threadgroup);
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (int idx = int(tid); idx < 32 * 16; idx += 256) {
            int r = idx >> 4;
            int c8 = (idx & 15) * 8;
            *reinterpret_cast<threadgroup uint4*>(&sm_u.kv[r * 136 + c8]) =
                *reinterpret_cast<const device uint4*>(vp + ulong(r) * 128ul + ulong(c8));
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (do_sg) {
            simdgroup_half8x8 pm[4];
            for (int j = 0; j < 4; ++j) simdgroup_load(pm[j], &sm_p[sg][j * 8], 32);
            #pragma unroll
            for (int db = 0; db < 16; db += 4) {
                int col = db * 8;
                #pragma unroll
                for (int kr = 0; kr < 4; ++kr) {
                    simdgroup_half8x8 v0, v1, v2, v3;
                    int r0 = kr * 8 * 136 + col;
                    simdgroup_load(v0, &sm_u.kv[r0 + 0], 136);
                    simdgroup_load(v1, &sm_u.kv[r0 + 8], 136);
                    simdgroup_load(v2, &sm_u.kv[r0 + 16], 136);
                    simdgroup_load(v3, &sm_u.kv[r0 + 24], 136);
                    simdgroup_multiply_accumulate(o_acc[db + 0], pm[kr], v0, o_acc[db + 0]);
                    simdgroup_multiply_accumulate(o_acc[db + 1], pm[kr], v1, o_acc[db + 1]);
                    simdgroup_multiply_accumulate(o_acc[db + 2], pm[kr], v2, o_acc[db + 2]);
                    simdgroup_multiply_accumulate(o_acc[db + 3], pm[kr], v3, o_acc[db + 3]);
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (active) {
        for (int db = 0; db < 4; ++db) {
            for (int j = 0; j < 4; ++j) simdgroup_store(o_acc[db * 4 + j], &sm_u.s[sg][j * 8], 32);
            simdgroup_barrier(mem_flags::mem_threadgroup);
            for (int r = 0; r < 8; ++r) {
                int gt = q0 + r;
                if (gt < p.q_len) {
                    float inv_l = (l_val[r] > 0.0f) ? (1.0f / l_val[r]) : 0.0f;
                    out[(ulong(gt) * ulong(p.n_head) + ulong(h)) * 128ul + ulong(db * 32 + int(lane))] = sm_u.s[sg][r * 32 + int(lane)] * inv_l;
                }
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
}

struct RadVaeSoftParams { int hw; int rows; float scale; };

kernel void mtl_rad_vae_f32_to_f16_flat(
    device const float* src [[buffer(0)]],
    device half* dst [[buffer(1)]],
    constant int& n [[buffer(2)]],
    uint gid [[thread_position_in_grid]])
{
    int i4 = int(gid) * 4;
    if (i4 + 3 < n) {
        *reinterpret_cast<device half4*>(dst + i4) = half4(clamp(*reinterpret_cast<device const float4*>(src + i4), -65500.0f, 65500.0f));
    } else {
        for (int i = i4; i < n; ++i) dst[i] = half(clamp(src[i], -65500.0f, 65500.0f));
    }
}

kernel void mtl_rad_vae_softmax_rows_to_f16(
    device const float* scores [[buffer(0)]],
    device half* probs [[buffer(1)]],
    constant RadVaeSoftParams& p [[buffer(2)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]])
{
    int r = int(tgid);
    if (r >= p.rows) return;
    int hw = p.hw;
    float sc = p.scale * 1.4426950408889634f;
    device const float* sr = scores + ulong(r) * ulong(hw);
    device half* pr = probs + ulong(r) * ulong(hw);
    float mx = -1e30f;
    for (int i = int(tid); i < hw; i += 256) mx = max(mx, sr[i] * sc);
    mx = simd_max(mx);
    threadgroup float sm[8];
    if ((tid & 31u) == 0u) sm[tid >> 5] = mx;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid < 32u) {
        float g = (tid < 8u) ? sm[tid] : -1e30f;
        g = simd_max(g);
        if (tid == 0u) sm[0] = g;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float mval = sm[0];
    float sum = 0.0f;
    for (int i = int(tid); i < hw; i += 256) sum += exp2(sr[i] * sc - mval);
    sum = simd_sum(sum);
    if ((tid & 31u) == 0u) sm[tid >> 5] = sum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid < 32u) {
        float g = (tid < 8u) ? sm[tid] : 0.0f;
        g = simd_sum(g);
        if (tid == 0u) sm[0] = (g > 0.0f) ? (1.0f / g) : 0.0f;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float inv = sm[0];
    for (int i = int(tid); i < hw; i += 256) pr[i] = half(exp2(sr[i] * sc - mval) * inv);
}

struct RadAceSnakeParams { int rows; int f_dim; };

kernel void mtl_rad_ace_snake_beta_2d(
    device const float* x [[buffer(0)]],
    device const float* alpha [[buffer(1)]],
    device const float* inv_beta [[buffer(2)]],
    device float* y [[buffer(3)]],
    constant RadAceSnakeParams& p [[buffer(4)]],
    uint gid [[thread_position_in_grid]])
{
    ulong tot = ulong(p.rows) * ulong(p.f_dim);
    ulong idx = ulong(gid);
    if (idx >= tot) return;
    int fi = int(idx % ulong(p.f_dim));
    float v = x[idx];
    float s = sin(v * alpha[fi]);
    y[idx] = fma(s * s, inv_beta[fi], v);
}

struct RadAcePhaseUpParams { int cout; int t; int f; int t_up; int f_up; int st; int sf; };

kernel void mtl_rad_ace_phase_upsample_add(
    device const float* h_up [[buffer(0)]],
    device const float* sc [[buffer(1)]],
    device const float* bias [[buffer(2)]],
    device float* out [[buffer(3)]],
    constant RadAcePhaseUpParams& p [[buffer(4)]],
    uint gid [[thread_position_in_grid]])
{
    int t_out = p.t * p.st;
    int f_out = p.f * p.sf;
    ulong hw_out = ulong(t_out) * ulong(f_out);
    ulong tot = ulong(p.cout) * hw_out;
    ulong idx = ulong(gid);
    if (idx >= tot) return;
    int co = int(idx / hw_out);
    ulong rem = idx - ulong(co) * hw_out;
    int yo = int(rem / ulong(f_out));
    int xo = int(rem - ulong(yo) * ulong(f_out));
    int off_t = (p.st > 1) ? (p.st >> 1) : 0;
    int off_f = (p.sf > 1) ? (p.sf >> 1) : 0;
    int yt_full = yo + off_t;
    int xf_full = xo + off_f;
    int ti = yt_full / p.st;
    int slot_t = yt_full - ti * p.st;
    int fi = xf_full / p.sf;
    int slot_f = xf_full - fi * p.sf;
    int ch_src = (co * p.st + slot_t) * p.sf + slot_f;
    ulong hw_up = ulong(p.t_up) * ulong(p.f_up);
    ulong hw_sc = ulong(p.t) * ulong(p.f);
    float v_up = h_up[ulong(ch_src) * hw_up + ulong(ti) * ulong(p.f_up) + ulong(fi)];
    float v_sc = sc[ulong(co) * hw_sc + ulong(yo / p.st) * ulong(p.f) + ulong(xo / p.sf)];
    out[idx] = v_up + v_sc + bias[co];
}

struct RadAceKvRepParams { int seq; int n_heads; int n_kv_heads; int head_dim; };

kernel void mtl_rad_ace_kv_repeat(
    device const float* src [[buffer(0)]],
    device float* dst [[buffer(1)]],
    constant RadAceKvRepParams& p [[buffer(2)]],
    uint gid [[thread_position_in_grid]])
{
    ulong q_dim = ulong(p.n_heads) * ulong(p.head_dim);
    ulong tot = ulong(p.seq) * q_dim;
    ulong idx = ulong(gid);
    if (idx >= tot) return;
    int t = int(idx / q_dim);
    int rem = int(idx - ulong(t) * q_dim);
    int h = rem / p.head_dim;
    int d = rem - h * p.head_dim;
    int rep = p.n_heads / p.n_kv_heads;
    int kh = h / rep;
    dst[idx] = src[(ulong(t) * ulong(p.n_kv_heads) + ulong(kh)) * ulong(p.head_dim) + ulong(d)];
}

struct RadAceRevParams { int seq; int dim; };

kernel void mtl_rad_ace_reverse_rows(
    device const float* src [[buffer(0)]],
    device float* dst [[buffer(1)]],
    constant RadAceRevParams& p [[buffer(2)]],
    uint gid [[thread_position_in_grid]])
{
    ulong tot = ulong(p.seq) * ulong(p.dim);
    ulong idx = ulong(gid);
    if (idx >= tot) return;
    int r = int(idx / ulong(p.dim));
    int c = int(idx - ulong(r) * ulong(p.dim));
    dst[idx] = src[ulong(p.seq - 1 - r) * ulong(p.dim) + ulong(c)];
}

struct RadAceOrthoParams {
    int rows;
    int h;
    int max_init_rows;
    float ortho_eps;
    int use_ortho;
    int use_init_state;
};

kernel void mtl_rad_ace_orthoinj(
    device float* x [[buffer(0)]],
    device float* write [[buffer(1)]],
    device const float* init_state [[buffer(2)]],
    device const float* scale [[buffer(3)]],
    device const float* decay [[buffer(4)]],
    device const int* d_pos [[buffer(5)]],
    constant RadAceOrthoParams& p [[buffer(6)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]])
{
    int r = int(tgid);
    if (r >= p.rows) return;
    int pos = 0;
    if (p.use_init_state != 0) {
        pos = d_pos[r];
        if (pos < 0) pos = 0;
        if (pos >= p.max_init_rows) pos = p.max_init_rows - 1;
    }
    ulong row_off = ulong(r) * ulong(p.h);
    ulong st_off = ulong(pos) * ulong(p.h);
    float va = 0.0f;
    float aa = 0.0f;
    for (int i = int(tid); i < p.h; i += 256) {
        float w = write[row_off + ulong(i)];
        if (p.use_init_state != 0) {
            w *= scale[i];
            write[row_off + ulong(i)] = w;
        }
        float st = (p.use_init_state != 0) ? init_state[st_off + ulong(i)] : x[row_off + ulong(i)];
        float ret = st * decay[i];
        va = fma(ret, w, va);
        aa = fma(w, w, aa);
    }
    threadgroup float sm_va[256];
    threadgroup float sm_aa[256];
    sm_va[tid] = va;
    sm_aa[tid] = aa;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint off = 128u; off > 0u; off >>= 1u) {
        if (tid < off) {
            sm_va[tid] += sm_va[tid + off];
            sm_aa[tid] += sm_aa[tid + off];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    float coeff = (p.use_ortho != 0) ? (sm_va[0] / (sm_aa[0] + p.ortho_eps)) : 0.0f;
    for (int i = int(tid); i < p.h; i += 256) {
        float w = write[row_off + ulong(i)];
        float st = (p.use_init_state != 0) ? init_state[st_off + ulong(i)] : x[row_off + ulong(i)];
        x[row_off + ulong(i)] = fma(-coeff, w, st * decay[i]) + w;
    }
}

struct RadAceRefinerParams {
    int audio_start;
    int audio_len;
    int seq;
    int q_stride;
    int n_heads;
    int head_dim;
    int n_keys;
    float scale;
    int reverse;
};

kernel void mtl_rad_ace_refiner_sdpa_add(
    device float* dst_proj [[buffer(0)]],
    device const float* q_buf [[buffer(1)]],
    device const float* rf_key [[buffer(2)]],
    device const float* rf_val [[buffer(3)]],
    constant RadAceRefinerParams& p [[buffer(4)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]])
{
    int hi = int(tgid.x);
    int ai = int(tgid.y);
    if (hi >= p.n_heads || ai >= p.audio_len) return;
    int pos = p.audio_start + ai;
    int src_t = (p.reverse != 0) ? (p.seq - 1 - pos) : pos;
    int h_dim = p.n_heads * p.head_dim;
    int q_off = hi * p.head_dim;
    float qv = (int(tid) < p.head_dim) ? q_buf[ulong(src_t) * ulong(p.q_stride) + ulong(q_off + int(tid))] : 0.0f;
    float inv_sqrt = rsqrt(float(p.head_dim));
    int nk = (p.n_keys < 64) ? p.n_keys : 64;
    threadgroup float sm_red[256];
    threadgroup float sm_prob[64];
    for (int ki = 0; ki < nk; ++ki) {
        float kv = (int(tid) < p.head_dim) ? rf_key[ulong(ki) * ulong(h_dim) + ulong(q_off + int(tid))] : 0.0f;
        sm_red[tid] = qv * kv;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint off = 128u; off > 0u; off >>= 1u) {
            if (tid < off) sm_red[tid] += sm_red[tid + off];
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        if (tid == 0u) sm_prob[ki] = sm_red[0] * inv_sqrt;
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (tid == 0u) {
        float mx = -1e30f;
        for (int ki = 0; ki < nk; ++ki) mx = max(mx, sm_prob[ki]);
        float denom = 0.0f;
        for (int ki = 0; ki < nk; ++ki) {
            float e = exp(sm_prob[ki] - mx);
            sm_prob[ki] = e;
            denom += e;
        }
        float inv_d = 1.0f / max(denom, 1e-12f);
        for (int ki = 0; ki < nk; ++ki) sm_prob[ki] *= inv_d;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (int(tid) < p.head_dim) {
        float acc = 0.0f;
        for (int ki = 0; ki < nk; ++ki) {
            acc = fma(sm_prob[ki], rf_val[ulong(ki) * ulong(h_dim) + ulong(q_off + int(tid))], acc);
        }
        dst_proj[ulong(pos) * ulong(h_dim) + ulong(q_off + int(tid))] += p.scale * acc;
    }
}

struct RadAceConvSmallParams {
    int cin;
    int cout;
    int hin;
    int win;
    int kh;
    int kw;
    int pad;
    int has_bias;
};

kernel void mtl_rad_ace_conv2d_small_cout(
    device const float* x [[buffer(0)]],
    device const float* weight [[buffer(1)]],
    device const float* bias [[buffer(2)]],
    device float* y [[buffer(3)]],
    constant RadAceConvSmallParams& p [[buffer(4)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint2 tid2 [[thread_position_in_threadgroup]])
{
    int tx = int(tid2.x);
    int ty = int(tid2.y);
    int ox0 = int(tgid.x) * 16;
    int oy0 = int(tgid.y) * 16;
    int ox = ox0 + tx;
    int oy = oy0 + ty;
    int th = 16 + p.kh - 1;
    int tw = 16 + p.kw - 1;
    threadgroup float sm_x[22 * 22];
    float acc[8];
    for (int oc = 0; oc < p.cout; ++oc) acc[oc] = (p.has_bias != 0) ? bias[oc] : 0.0f;
    ulong hw = ulong(p.hin) * ulong(p.win);
    int ksz = p.kh * p.kw;
    int t_tot = th * tw;
    int tid = ty * 16 + tx;
    for (int ic = 0; ic < p.cin; ++ic) {
        ulong xc = ulong(ic) * hw;
        for (int idx = tid; idx < t_tot; idx += 256) {
            int sy = idx / tw;
            int sx = idx - sy * tw;
            int iy = oy0 - p.pad + sy;
            int ix = ox0 - p.pad + sx;
            sm_x[idx] = (iy >= 0 && iy < p.hin && ix >= 0 && ix < p.win) ? x[xc + ulong(iy) * ulong(p.win) + ulong(ix)] : 0.0f;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (ox < p.win && oy < p.hin) {
            for (int ky = 0; ky < p.kh; ++ky) {
                int srow = (ty + ky) * tw + tx;
                for (int kx = 0; kx < p.kw; ++kx) {
                    float xv = sm_x[srow + kx];
                    int kidx = ky * p.kw + kx;
                    for (int oc = 0; oc < p.cout; ++oc) {
                        acc[oc] = fma(xv, weight[(ulong(oc) * ulong(p.cin) + ulong(ic)) * ulong(ksz) + ulong(kidx)], acc[oc]);
                    }
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (ox < p.win && oy < p.hin) {
        for (int oc = 0; oc < p.cout; ++oc) {
            y[ulong(oc) * hw + ulong(oy) * ulong(p.win) + ulong(ox)] = acc[oc];
        }
    }
}

struct RadAceBnTransParams { int t_frames; int c_2d; int f_dim; };

kernel void mtl_rad_ace_bn_add_transpose(
    device const float* h2 [[buffer(0)]],
    device const float* sc [[buffer(1)]],
    device float* out [[buffer(2)]],
    constant RadAceBnTransParams& p [[buffer(3)]],
    uint gid [[thread_position_in_grid]])
{
    ulong tf = ulong(p.t_frames) * ulong(p.f_dim);
    ulong tot = ulong(p.c_2d) * tf;
    ulong idx = ulong(gid);
    if (idx >= tot) return;
    int ch = int(idx / tf);
    ulong rem = idx - ulong(ch) * tf;
    int ti = int(rem / ulong(p.f_dim));
    int fi = int(rem - ulong(ti) * ulong(p.f_dim));
    ulong src = (ulong(ti) * ulong(p.c_2d) + ulong(ch)) * ulong(p.f_dim) + ulong(fi);
    out[idx] = h2[src] + sc[src];
}
