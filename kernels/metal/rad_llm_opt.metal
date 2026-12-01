kernel void mtl_rad_llm_gqa_prefill_simd16(
    const device float* q [[buffer(0)]],
    const device half* kc [[buffer(1)]],
    const device half* vc [[buffer(2)]],
    const device int* d_mask [[buffer(3)]],
    device float* out [[buffer(4)]],
    constant RadLlmGqaPreParams& p [[buffer(5)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    int h = int(tgid.x);
    int bt0 = int(tgid.y) * 16;
    if (h >= p.n_head || bt0 >= p.B) return;
    int nt = min(16, p.B - bt0);
    int kh = h * p.n_head_kv / p.n_head;
    int p0 = p.pos0 + bt0;
    int p_last = p0 + nt - 1;
    int t_start = (p.swa_window > 0 && (p0 + 1) > p.swa_window) ? (p0 + 1 - p.swa_window) : 0;
    int t_end = p_last + 1;
    bool use_exp2 = (p.softcap <= 0.0f);
    float q_scale = rsqrt(128.0f) * (use_exp2 ? 1.4426950408889634f : 1.0f);
    float inv_sc = (p.softcap > 0.0f) ? (1.0f / p.softcap) : 0.0f;
    float sc_l2 = p.softcap * 1.4426950408889634f;

    threadgroup half sm_q[16 * 128];
    threadgroup half sm_kv[32 * 128];
    threadgroup float sm_o[16 * 128];
    threadgroup float sm_s[16 * 32];
    threadgroup half sm_p[16 * 32];
    threadgroup float sm_m[16];
    threadgroup float sm_l[16];
    threadgroup float sm_eo[16];

    for (int idx4 = int(tid); idx4 < 16 * 32; idx4 += 128) {
        int r = idx4 >> 5;
        int d4 = idx4 & 31;
        half4 qh = half4(0.0h);
        if (r < nt) {
            ulong qoff = (ulong(bt0 + r) * ulong(p.n_head) + ulong(h)) * 32ul + ulong(d4);
            float4 qf = reinterpret_cast<const device float4*>(q)[qoff];
            qh = half4(qf * q_scale);
        }
        reinterpret_cast<threadgroup half4*>(sm_q)[idx4] = qh;
        reinterpret_cast<threadgroup float4*>(sm_o)[idx4] = float4(0.0f);
    }
    if (tid < 16u) {
        sm_m[tid] = -1e30f;
        sm_l[tid] = 0.0f;
        sm_eo[tid] = 1.0f;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    int sg_q = int(sg) >> 1;
    int sg_c = int(sg) & 1;
    int qr = sg_q * 8;
    int kc0 = sg_c * 16;
    const device half4* kc4 = reinterpret_cast<const device half4*>(kc);
    const device half4* vc4 = reinterpret_cast<const device half4*>(vc);

    for (int k0 = t_start; k0 < t_end; k0 += 32) {
        int klim = min(32, t_end - k0);
        for (int idx4 = int(tid); idx4 < 32 * 32; idx4 += 128) {
            int r = idx4 >> 5;
            int d4 = idx4 & 31;
            half4 hv = half4(0.0h);
            if (r < klim) {
                ulong koff = (ulong(k0 + r) * ulong(p.n_head_kv) + ulong(kh)) * 32ul + ulong(d4);
                hv = kc4[koff];
            }
            reinterpret_cast<threadgroup half4*>(sm_kv)[idx4] = hv;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        simdgroup_float8x8 s0(0.0f), s1(0.0f);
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
            int t = k0 + int(lane);
            bool tok_ok = (int(lane) < klim);
            if (tok_ok && p.use_mask != 0 && t >= p.pos0 && t < p.pos0 + p.B) {
                if (d_mask[t - p.pos0] == 0) tok_ok = false;
            }
            for (int r = 0; r < 8; ++r) {
                int row = rbase + r;
                int dist = (p0 + row) - t;
                bool valid = tok_ok && (row < nt) && (dist >= 0) && (p.swa_window <= 0 || dist < p.swa_window);
                float sc = -1e30f;
                if (valid) {
                    sc = sm_s[row * 32 + int(lane)];
                    if (!use_exp2) sc = sc_l2 * tanh(sc * inv_sc);
                }
                float mt = simd_max(sc);
                float m_old = sm_m[row];
                float m_new = fmax(m_old, mt);
                float eo = (m_old > -1e29f) ? ((m_new > m_old) ? exp2(m_old - m_new) : 1.0f) : 0.0f;
                float pv = (valid && m_new > -1e29f) ? exp2(sc - m_new) : 0.0f;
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

        for (int idx4 = int(tid); idx4 < 16 * 32; idx4 += 128) {
            int r = idx4 >> 5;
            float eo = sm_eo[r];
            if (eo != 1.0f) {
                reinterpret_cast<threadgroup float4*>(sm_o)[idx4] *= eo;
            }
        }
        for (int idx4 = int(tid); idx4 < 32 * 32; idx4 += 128) {
            int r = idx4 >> 5;
            int d4 = idx4 & 31;
            half4 hv = half4(0.0h);
            if (r < klim) {
                ulong voff = (ulong(k0 + r) * ulong(p.n_head_kv) + ulong(kh)) * 32ul + ulong(d4);
                hv = vc4[voff];
            }
            reinterpret_cast<threadgroup half4*>(sm_kv)[idx4] = hv;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        int oc0 = sg_c * 64;
        for (int cb = 0; cb < 64; cb += 16) {
            simdgroup_float8x8 o0, o1;
            simdgroup_load(o0, &sm_o[qr * 128 + oc0 + cb], 128);
            simdgroup_load(o1, &sm_o[qr * 128 + oc0 + cb + 8], 128);
            for (int ks = 0; ks < 32; ks += 8) {
                simdgroup_half8x8 pa, vb0, vb1;
                simdgroup_load(pa, &sm_p[qr * 32 + ks], 32);
                simdgroup_load(vb0, &sm_kv[ks * 128 + oc0 + cb], 128);
                simdgroup_load(vb1, &sm_kv[ks * 128 + oc0 + cb + 8], 128);
                simdgroup_multiply_accumulate(o0, pa, vb0, o0);
                simdgroup_multiply_accumulate(o1, pa, vb1, o1);
            }
            simdgroup_store(o0, &sm_o[qr * 128 + oc0 + cb], 128);
            simdgroup_store(o1, &sm_o[qr * 128 + oc0 + cb + 8], 128);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    for (int idx4 = int(tid); idx4 < nt * 32; idx4 += 128) {
        int r = idx4 >> 5;
        int d4 = idx4 & 31;
        float l = sm_l[r];
        float inv_l = (l > 0.0f) ? (1.0f / l) : 0.0f;
        ulong ooff = (ulong(bt0 + r) * ulong(p.n_head) + ulong(h)) * 32ul + ulong(d4);
        reinterpret_cast<device float4*>(out)[ooff] = reinterpret_cast<threadgroup float4*>(sm_o)[idx4] * inv_l;
    }
}

kernel void mtl_rad_llm_lfm_shortconv_par(
    const device float* bcx [[buffer(0)]],
    const device float* conv_w [[buffer(1)]],
    const device float* state [[buffer(2)]],
    device float* out [[buffer(3)]],
    constant RadLlmShortConvParams& p [[buffer(4)]],
    uint2 gid [[thread_position_in_grid]])
{
    int c = int(gid.x);
    int t0 = int(gid.y) * 4;
    if (c >= p.d_dim || t0 >= p.B) return;
    int L = p.l_cache;
    int slen = L > 1 ? (L - 1) : 0;
    ulong d = ulong(p.d_dim);
    ulong d3 = d * 3ul;
    const device float* wc = conv_w + ulong(c) * ulong(L);
    const device float* sc = state + ulong(c) * ulong(slen);
    float w[16];
    for (int k = 0; k < L; ++k) w[k] = wc[k];
    float hist[16];
    for (int k = 0; k < slen; ++k) {
        int ts = t0 - slen + k;
        if (ts < 0) {
            hist[k] = sc[slen + ts];
        } else {
            const device float* bts = bcx + ulong(ts) * d3;
            hist[k] = bts[c] * bts[d * 2ul + ulong(c)];
        }
    }
    int t_lim = min(4, p.B - t0);
    for (int j = 0; j < t_lim; ++j) {
        int t = t0 + j;
        const device float* bt = bcx + ulong(t) * d3;
        float bv = bt[c];
        float cv = bt[d + ulong(c)];
        float xv = bt[d * 2ul + ulong(c)];
        float u = bv * xv;
        float y = w[L - 1] * u;
        for (int k = 0; k < slen; ++k) y = fma(w[k], hist[k], y);
        for (int k = 0; k < slen - 1; ++k) hist[k] = hist[k + 1];
        if (slen > 0) hist[slen - 1] = u;
        out[ulong(t) * d + ulong(c)] = cv * y;
    }
}

kernel void mtl_rad_llm_lfm_shortconv_state(
    const device float* bcx [[buffer(0)]],
    device float* state [[buffer(1)]],
    constant RadLlmShortConvParams& p [[buffer(2)]],
    uint gid [[thread_position_in_grid]])
{
    int c = int(gid);
    if (c >= p.d_dim) return;
    int L = p.l_cache;
    int slen = L > 1 ? (L - 1) : 0;
    if (slen <= 0) return;
    ulong d = ulong(p.d_dim);
    ulong d3 = d * 3ul;
    device float* sc = state + ulong(c) * ulong(slen);
    float nxt[16];
    for (int k = 0; k < slen; ++k) {
        int ts = p.B - slen + k;
        if (ts < 0) {
            nxt[k] = sc[slen + ts];
        } else {
            const device float* bts = bcx + ulong(ts) * d3;
            nxt[k] = bts[c] * bts[d * 2ul + ulong(c)];
        }
    }
    for (int k = 0; k < slen; ++k) sc[k] = nxt[k];
}

kernel void mtl_q8_0_to_q8_soa(
    const device uchar* src [[buffer(0)]],
    device uchar* dst [[buffer(1)]],
    constant GemmParams& p [[buffer(2)]],
    uint gid [[thread_position_in_grid]])
{
    int nblk = p.k >> 5;
    ulong total = ulong(p.n) * ulong(nblk);
    if (ulong(gid) >= total) return;
    ulong row = ulong(gid) / ulong(nblk);
    int b = int(ulong(gid) % ulong(nblk));
    const device uchar* sp = src + ulong(gid) * 34ul;
    ushort dh = ushort(sp[0]) | (ushort(sp[1]) << 8);
    ulong rbytes = q8_soa_row_bytes(nblk);
    device uchar* dp = dst + row * rbytes;
    device uchar* qp = dp + ulong(b) * 32ul;
    for (int j = 0; j < 32; ++j) qp[j] = sp[2 + j];
    reinterpret_cast<device half*>(dp + ulong(nblk) * 32ul)[b] = as_type<half>(dh);
}

kernel void mtl_gemv_q8_soa_b1(
    const device uchar* W [[buffer(0)]],
    const device q8_1_blk* xq [[buffer(1)]],
    device float* Y [[buffer(2)]],
    constant GemmParams& p [[buffer(3)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]])
{
    int nblk = p.k >> 5;
    int grp = int(tid >> 3);
    uint lane8 = tid & 7u;
    int r0 = int(tgid) * 32 + grp * 2;
    int r1 = r0 + 1;
    if (r0 >= p.n) return;
    int r1c = min(r1, p.n - 1);
    ulong rbytes = q8_soa_row_bytes(nblk);
    const device uint4* q0 = reinterpret_cast<const device uint4*>(W + ulong(r0) * rbytes);
    const device half* d0 = reinterpret_cast<const device half*>(W + ulong(r0) * rbytes + ulong(nblk) * 32ul);
    const device uint4* q1 = reinterpret_cast<const device uint4*>(W + ulong(r1c) * rbytes);
    const device half* d1 = reinterpret_cast<const device half*>(W + ulong(r1c) * rbytes + ulong(nblk) * 32ul);
    float acc0 = 0.0f;
    float acc1 = 0.0f;
    for (int b = int(lane8); b < nblk; b += 8) {
        const device q8_1_blk& xb = xq[b];
        float xd = xb.d;
        half4 x0 = half4(xb.q[0]), x1 = half4(xb.q[1]), x2 = half4(xb.q[2]), x3 = half4(xb.q[3]);
        half4 x4 = half4(xb.q[4]), x5 = half4(xb.q[5]), x6 = half4(xb.q[6]), x7 = half4(xb.q[7]);
        {
            uint4 wlo = q0[b * 2];
            uint4 whi = q0[b * 2 + 1];
            half4 p0 = fma(half4(as_type<char4>(wlo.x)), x0, half4(as_type<char4>(wlo.y)) * x1);
            half4 p1 = fma(half4(as_type<char4>(wlo.z)), x2, half4(as_type<char4>(wlo.w)) * x3);
            half4 p2 = fma(half4(as_type<char4>(whi.x)), x4, half4(as_type<char4>(whi.y)) * x5);
            half4 p3 = fma(half4(as_type<char4>(whi.z)), x6, half4(as_type<char4>(whi.w)) * x7);
            float4 sf = (float4(p0) + float4(p1)) + (float4(p2) + float4(p3));
            acc0 = fma(float(d0[b]) * xd, (sf.x + sf.y) + (sf.z + sf.w), acc0);
        }
        {
            uint4 wlo = q1[b * 2];
            uint4 whi = q1[b * 2 + 1];
            half4 p0 = fma(half4(as_type<char4>(wlo.x)), x0, half4(as_type<char4>(wlo.y)) * x1);
            half4 p1 = fma(half4(as_type<char4>(wlo.z)), x2, half4(as_type<char4>(wlo.w)) * x3);
            half4 p2 = fma(half4(as_type<char4>(whi.x)), x4, half4(as_type<char4>(whi.y)) * x5);
            half4 p3 = fma(half4(as_type<char4>(whi.z)), x6, half4(as_type<char4>(whi.w)) * x7);
            float4 sf = (float4(p0) + float4(p1)) + (float4(p2) + float4(p3));
            acc1 = fma(float(d1[b]) * xd, (sf.x + sf.y) + (sf.z + sf.w), acc1);
        }
    }
    acc0 = warp_sum8(acc0);
    acc1 = warp_sum8(acc1);
    if (lane8 == 0u) {
        Y[r0] = acc0;
        if (r1 < p.n) Y[r1] = acc1;
    }
}
