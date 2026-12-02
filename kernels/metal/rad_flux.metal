struct RadFluxModParams { int dim; int seq_len; float eps; int mode; };
struct RadFluxGateParams { int dim; int seq_len; int has_b; };
struct RadFluxRopeParams { int seq_len; int n_head; int dh; float eps; };
struct RadFluxAttnParams { int seq_len; int n_head; int dh; };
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
    int shift_off = (p.mode == 0) ? 0 : p.dim;
    int scale_off = (p.mode == 0) ? p.dim : 0;
    if ((p.dim & 3) == 0) {
        int d4 = p.dim >> 2;
        const device float4* x4 = reinterpret_cast<const device float4*>(x + ulong(row) * ulong(p.dim));
        device float4* y4 = reinterpret_cast<device float4*>(y + ulong(row) * ulong(p.dim));
        const device float4* sc4 = reinterpret_cast<const device float4*>(mod_vec + scale_off);
        const device float4* sh4 = reinterpret_cast<const device float4*>(mod_vec + shift_off);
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
            y4[i] = fma(nh, float4(1.0f) + sc4[i], sh4[i]);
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
        yr[i] = nh * (1.0f + mod_vec[scale_off + i]) + mod_vec[shift_off + i];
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
    if (h >= p.n_head || q0 >= p.seq_len) return;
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
        sm_q[idx] = (gt < p.seq_len) ? half(q[ulong(gt) * ulong(stride_tok) + ulong(h * dh + d)]) : half(0.0h);
        sm_o[idx] = 0.0f;
    }
    if (tid < 16u) {
        sm_m[tid] = -1e30f;
        sm_l[tid] = 0.0f;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    int sg_q = int(sg) >> 1;
    int sg_c = int(sg) & 1;

    for (int k0 = 0; k0 < p.seq_len; k0 += 32) {
        int klim = min(32, p.seq_len - k0);
        for (int idx = int(tid); idx < 32 * 128; idx += 128) {
            int r = idx >> 7;
            int d = idx & 127;
            sm_kv[idx] = (r < klim) ? half(k[ulong(k0 + r) * ulong(stride_tok) + ulong(h * dh + d)]) : half(0.0h);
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
                float sc = (int(lane) < klim) ? (sm_s[row * 32 + int(lane)] * scale) : -1e30f;
                float mt = simd_max(sc);
                float m_old = sm_m[row];
                float m_new = max(m_old, mt);
                float eo = exp(m_old - m_new);
                float pv = (int(lane) < klim) ? exp(sc - m_new) : 0.0f;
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
            sm_kv[idx] = (r < klim) ? half(v[ulong(k0 + r) * ulong(stride_tok) + ulong(h * dh + d)]) : half(0.0h);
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
        if (gt < p.seq_len) {
            float inv_l = sm_l[r] > 0.0f ? (1.0f / sm_l[r]) : 0.0f;
            out[ulong(gt) * ulong(stride_tok) + ulong(h * dh + d)] = sm_o[idx] * inv_l;
        }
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
    threadgroup float sm_q[512];
    threadgroup float sm_o[512];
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
    uint2 gid [[thread_position_in_grid]])
{
    int pix = int(gid.x);
    int k = int(gid.y);
    int total_pix = p.strip_h * p.wout;
    if (k >= p.k_pad || pix >= total_pix) return;
    half val = half(0.0h);
    if (k < p.k_raw) {
        int ly = pix / p.wout;
        int ox = pix - ly * p.wout;
        int oy = p.y0 + ly;
        int ksz = p.kh * p.kw;
        int ic = k / ksz;
        int rem = k - ic * ksz;
        int ky = rem / p.kw;
        int kx = rem - ky * p.kw;
        int iy = oy * p.stride - p.pad + ky;
        int ix = ox * p.stride - p.pad + kx;
        if (iy >= 0 && iy < p.hin && ix >= 0 && ix < p.win) {
            val = half(x[(ulong(ic) * ulong(p.hin) + ulong(iy)) * ulong(p.win) + ulong(ix)]);
        }
    }
    xh[ulong(pix) * ulong(p.k_pad) + ulong(k)] = val;
}

kernel void mtl_rad_vae_hwc_to_chw_bias(
    device const float* y_hwc [[buffer(0)]],
    device const float* bias [[buffer(1)]],
    device float* y_chw [[buffer(2)]],
    constant RadVaeHwcChwParams& p [[buffer(3)]],
    uint2 gid [[thread_position_in_grid]])
{
    int oc = int(gid.x);
    int pix = int(gid.y);
    int total_pix = p.strip_h * p.wout;
    if (oc >= p.cout || pix >= total_pix) return;
    int ly = pix / p.wout;
    int ox = pix - ly * p.wout;
    int oy = p.y0 + ly;
    float v = y_hwc[ulong(pix) * ulong(p.cout) + ulong(oc)];
    if (p.has_bias != 0) v += bias[oc];
    y_chw[(ulong(oc) * ulong(p.hout) + ulong(oy)) * ulong(p.wout) + ulong(ox)] = v;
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
        *reinterpret_cast<device half4*>(dst + dst_off) = half4(*reinterpret_cast<device const float4*>(src + src_off));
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
    *reinterpret_cast<device half4*>(out_f16 + ulong(r) * ulong(p.inner_dim) + ulong(col4 * 4)) = half4(act);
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
    half val = (sp < p.hw) ? half(src[ulong(ch) * ulong(p.hw) + ulong(sp)]) : half(0.0h);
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
    int stride_tok = p.n_head * p.dh;
    ulong src_off = ulong(tok) * ulong(stride_tok) + ulong(h * p.dh) + ulong(lane) * 4ul;
    if (which == 2) {
        float4 fv = *reinterpret_cast<device const float4*>(v_in + src_off);
        *reinterpret_cast<device half4*>(v_h16 + ho) = half4(fv);
        return;
    }
    device const float* src = (which == 0) ? q_in : k_in;
    float4 fv = *reinterpret_cast<device const float4*>(src + src_off);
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
        float4 k = 0.7978845608f * (g + 0.044715f * g * g * g);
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
