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
        short4 x0 = short4(xb.q[0]), x1 = short4(xb.q[1]), x2 = short4(xb.q[2]), x3 = short4(xb.q[3]);
        short4 x4 = short4(xb.q[4]), x5 = short4(xb.q[5]), x6 = short4(xb.q[6]), x7 = short4(xb.q[7]);
        {
            uint4 wlo = q0[b * 2];
            uint4 whi = q0[b * 2 + 1];
            short4 a0 = short4(as_type<char4>(wlo.x)) * x0 + short4(as_type<char4>(wlo.y)) * x1;
            short4 a1 = short4(as_type<char4>(wlo.z)) * x2 + short4(as_type<char4>(wlo.w)) * x3;
            short4 a2 = short4(as_type<char4>(whi.x)) * x4 + short4(as_type<char4>(whi.y)) * x5;
            short4 a3 = short4(as_type<char4>(whi.z)) * x6 + short4(as_type<char4>(whi.w)) * x7;
            int4 si = (int4(a0) + int4(a1)) + (int4(a2) + int4(a3));
            acc0 = fma(float(d0[b]) * xd, float((si.x + si.y) + (si.z + si.w)), acc0);
        }
        {
            uint4 wlo = q1[b * 2];
            uint4 whi = q1[b * 2 + 1];
            short4 a0 = short4(as_type<char4>(wlo.x)) * x0 + short4(as_type<char4>(wlo.y)) * x1;
            short4 a1 = short4(as_type<char4>(wlo.z)) * x2 + short4(as_type<char4>(wlo.w)) * x3;
            short4 a2 = short4(as_type<char4>(whi.x)) * x4 + short4(as_type<char4>(whi.y)) * x5;
            short4 a3 = short4(as_type<char4>(whi.z)) * x6 + short4(as_type<char4>(whi.w)) * x7;
            int4 si = (int4(a0) + int4(a1)) + (int4(a2) + int4(a3));
            acc1 = fma(float(d1[b]) * xd, float((si.x + si.y) + (si.z + si.w)), acc1);
        }
    }
    acc0 = warp_sum8(acc0);
    acc1 = warp_sum8(acc1);
    if (lane8 == 0u) {
        Y[r0] = acc0;
        if (r1 < p.n) Y[r1] = acc1;
    }
}

struct RadLlmFwhtParams { int dim; int B; int block_size; int inverse; int perm_hd; int perm_nk; int perm_rep; int has_signs; };
struct RadLlmQGateParams { int n_head; int dh; int B; };
struct RadLlmElemGateParams { int n; int B; };
struct RadLlmGdnConvParams { int conv_dim; int d_conv; int B; };
struct RadLlmGdnRecurParams { int n_k_heads; int n_v_heads; int head_dim; int B; float eps; };
struct RadLlmCastF16Params { ulong n; };
struct RadLlmF16GemmParams { int n; int k; int B; float scale; };

kernel void mtl_rad_llm_fwht(
    const device float* x [[buffer(0)]],
    const device float* signs [[buffer(1)]],
    device float* y [[buffer(2)]],
    constant RadLlmFwhtParams& p [[buffer(3)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    int blk_idx = int(tgid.x);
    int t = int(tgid.y);
    int bs = p.block_size;
    int col0 = blk_idx * bs;
    if (col0 >= p.dim || t >= p.B) return;
    threadgroup float sm[1024];
    const device float* xt = x + ulong(t) * ulong(p.dim);
    device float* yt = y + ulong(t) * ulong(p.dim);
    int stride_hd = p.perm_hd;
    int nk = p.perm_nk;
    int rep = p.perm_rep;
    if (bs == 1024) {
        int base_i = int(tid) * 4;
        float4 v;
        if (rep > 1 && p.inverse != 1) {
            int col = col0 + base_i;
            int head_g = col / stride_hd;
            int d = col - head_g * stride_hd;
            int hk = head_g / rep;
            int r = head_g - hk * rep;
            int src_col = (r * nk + hk) * stride_hd + d;
            v = *reinterpret_cast<const device float4*>(xt + src_col);
        } else {
            v = *reinterpret_cast<const device float4*>(xt + col0 + base_i);
        }
        if (p.inverse == 0 && p.has_signs != 0) {
            v *= *reinterpret_cast<const device float4*>(signs + col0 + base_i);
        }
        float a0 = v.x + v.y, a1 = v.x - v.y, a2 = v.z + v.w, a3 = v.z - v.w;
        float4 u = float4(a0 + a2, a1 + a3, a0 - a2, a1 - a3);
        #pragma unroll
        for (ushort m = 1; m <= 16; m <<= 1) {
            float4 peer = float4(
                simd_shuffle_xor(u.x, m),
                simd_shuffle_xor(u.y, m),
                simd_shuffle_xor(u.z, m),
                simd_shuffle_xor(u.w, m));
            u = ((lane & uint(m)) == 0u) ? (u + peer) : (peer - u);
        }
        reinterpret_cast<threadgroup float4*>(sm)[tid] = u;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid < 32u) {
            constexpr float inv_sq = 0.03125f;
            threadgroup float4* sm4 = reinterpret_cast<threadgroup float4*>(sm);
            float4 u0 = sm4[0 * 32 + tid], u1 = sm4[1 * 32 + tid];
            float4 u2 = sm4[2 * 32 + tid], u3 = sm4[3 * 32 + tid];
            float4 u4 = sm4[4 * 32 + tid], u5 = sm4[5 * 32 + tid];
            float4 u6 = sm4[6 * 32 + tid], u7 = sm4[7 * 32 + tid];
            float4 t0 = u0 + u1, t1 = u0 - u1, t2 = u2 + u3, t3 = u2 - u3;
            float4 t4 = u4 + u5, t5 = u4 - u5, t6 = u6 + u7, t7 = u6 - u7;
            float4 s0 = t0 + t2, s1 = t1 + t3, s2 = t0 - t2, s3 = t1 - t3;
            float4 s4 = t4 + t6, s5 = t5 + t7, s6 = t4 - t6, s7 = t5 - t7;
            float4 r0 = (s0 + s4) * inv_sq, r1 = (s1 + s5) * inv_sq, r2 = (s2 + s6) * inv_sq, r3 = (s3 + s7) * inv_sq;
            float4 r4 = (s0 - s4) * inv_sq, r5 = (s1 - s5) * inv_sq, r6 = (s2 - s6) * inv_sq, r7 = (s3 - s7) * inv_sq;
            if (p.inverse != 0 && p.has_signs != 0) {
                const device float4* sg4 = reinterpret_cast<const device float4*>(signs + ulong(col0)) + ulong(tid);
                r0 *= sg4[0 * 32]; r1 *= sg4[1 * 32]; r2 *= sg4[2 * 32]; r3 *= sg4[3 * 32];
                r4 *= sg4[4 * 32]; r5 *= sg4[5 * 32]; r6 *= sg4[6 * 32]; r7 *= sg4[7 * 32];
            }
            device float4* yt4 = reinterpret_cast<device float4*>(yt + ulong(col0)) + ulong(tid);
            yt4[0 * 32] = r0; yt4[1 * 32] = r1; yt4[2 * 32] = r2; yt4[3 * 32] = r3;
            yt4[4 * 32] = r4; yt4[5 * 32] = r5; yt4[6 * 32] = r6; yt4[7 * 32] = r7;
        }
        return;
    }
    for (int i = int(tid); i < bs; i += 256) {
        int col = col0 + i;
        int src_col = col;
        if (rep > 1 && p.inverse != 1) {
            int head_g = col / stride_hd;
            int d = col - head_g * stride_hd;
            int hk = head_g / rep;
            int r = head_g - hk * rep;
            src_col = (r * nk + hk) * stride_hd + d;
        }
        float v = xt[src_col];
        if (p.inverse == 0 && p.has_signs != 0) v *= signs[col];
        sm[i] = v;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    int half_bs = bs >> 1;
    for (int step = 1; step < bs; step <<= 1) {
        for (int p_idx = int(tid); p_idx < half_bs; p_idx += 256) {
            int b_id = p_idx / step;
            int rem = p_idx & (step - 1);
            int i0 = b_id * (step << 1) + rem;
            int i1 = i0 + step;
            float a = sm[i0];
            float b_v = sm[i1];
            sm[i0] = a + b_v;
            sm[i1] = a - b_v;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    float inv_sq = rsqrt(float(bs));
    for (int i = int(tid); i < bs; i += 256) {
        int col = col0 + i;
        float v = sm[i] * inv_sq;
        if (p.inverse != 0 && p.has_signs != 0) v *= signs[col];
        yt[col] = v;
    }
}

kernel void mtl_rad_llm_q_gate_split(
    const device float* q_full [[buffer(0)]],
    device float* q_out [[buffer(1)]],
    device float* gate_out [[buffer(2)]],
    constant RadLlmQGateParams& p [[buffer(3)]],
    uint2 gid [[thread_position_in_grid]])
{
    int idx = int(gid.x);
    int t = int(gid.y);
    int tot = p.n_head * p.dh;
    if (idx >= tot || t >= p.B) return;
    int h = idx / p.dh;
    int d = idx - h * p.dh;
    ulong in_base = (ulong(t) * ulong(p.n_head) + ulong(h)) * ulong(p.dh * 2) + ulong(d);
    ulong out_off = ulong(t) * ulong(tot) + ulong(idx);
    q_out[out_off] = q_full[in_base];
    gate_out[out_off] = q_full[in_base + ulong(p.dh)];
}

kernel void mtl_rad_llm_q_gate_split_f16(
    const device half* q_full [[buffer(0)]],
    device float* q_out [[buffer(1)]],
    device float* gate_out [[buffer(2)]],
    constant RadLlmQGateParams& p [[buffer(3)]],
    uint2 gid [[thread_position_in_grid]])
{
    int idx = int(gid.x);
    int t = int(gid.y);
    int tot = p.n_head * p.dh;
    if (idx >= tot || t >= p.B) return;
    int h = idx / p.dh;
    int d = idx - h * p.dh;
    ulong in_base = (ulong(t) * ulong(p.n_head) + ulong(h)) * ulong(p.dh * 2) + ulong(d);
    ulong out_off = ulong(t) * ulong(tot) + ulong(idx);
    q_out[out_off] = float(q_full[in_base]);
    gate_out[out_off] = float(q_full[in_base + ulong(p.dh)]);
}

kernel void mtl_rad_llm_elem_gate_mul(
    device float* attn_out [[buffer(0)]],
    const device float* gate [[buffer(1)]],
    constant RadLlmElemGateParams& p [[buffer(2)]],
    uint2 gid [[thread_position_in_grid]])
{
    int idx = int(gid.x);
    int t = int(gid.y);
    if (idx >= p.n || t >= p.B) return;
    ulong off = ulong(t) * ulong(p.n) + ulong(idx);
    float g = gate[off];
    attn_out[off] *= 1.0f / (1.0f + exp(-g));
}

kernel void mtl_rad_llm_gdn_conv_silu(
    const device float* qkv [[buffer(0)]],
    const device float* conv_w [[buffer(1)]],
    const device float* conv_state [[buffer(2)]],
    device float* qkv_out [[buffer(3)]],
    constant RadLlmGdnConvParams& p [[buffer(4)]],
    uint2 gid [[thread_position_in_grid]])
{
    int c = int(gid.x);
    int t = int(gid.y);
    if (c >= p.conv_dim || t >= p.B) return;
    int d_conv = p.d_conv;
    int hist = d_conv - 1;
    const device float* cw = conv_w + ulong(c) * ulong(d_conv);
    float acc = 0.0f;
    for (int tap = 0; tap < d_conv; ++tap) {
        int st = t - hist + tap;
        float v = (st < 0)
            ? conv_state[ulong(st + hist) * ulong(p.conv_dim) + ulong(c)]
            : qkv[ulong(st) * ulong(p.conv_dim) + ulong(c)];
        acc = fma(v, cw[tap], acc);
    }
    qkv_out[ulong(t) * ulong(p.conv_dim) + ulong(c)] = acc / (1.0f + exp(-acc));
}

kernel void mtl_rad_llm_gdn_conv_silu_d4_tile16(
    const device float* qkv [[buffer(0)]],
    const device float* conv_w [[buffer(1)]],
    const device float* conv_state [[buffer(2)]],
    device float* qkv_out [[buffer(3)]],
    constant RadLlmGdnConvParams& p [[buffer(4)]],
    uint2 gid [[thread_position_in_grid]])
{
    int c = int(gid.x);
    int t0 = int(gid.y) * 16;
    if (c >= p.conv_dim || t0 >= p.B) return;
    float4 w4 = reinterpret_cast<const device float4*>(conv_w)[c];
    ulong cd = ulong(p.conv_dim);
    ulong cu = ulong(c);
    float v0 = (t0 >= 3) ? qkv[ulong(t0 - 3) * cd + cu] : conv_state[ulong(t0) * cd + cu];
    float v1 = (t0 >= 2) ? qkv[ulong(t0 - 2) * cd + cu] : conv_state[ulong(t0 + 1) * cd + cu];
    float v2 = (t0 >= 1) ? qkv[ulong(t0 - 1) * cd + cu] : conv_state[ulong(t0 + 2) * cd + cu];
    int tend = min(t0 + 16, p.B);
    for (int t = t0; t < tend; ++t) {
        float v3 = qkv[ulong(t) * cd + cu];
        float acc = fma(v0, w4.x, fma(v1, w4.y, fma(v2, w4.z, v3 * w4.w)));
        qkv_out[ulong(t) * cd + cu] = acc / (1.0f + exp(-acc));
        v0 = v1; v1 = v2; v2 = v3;
    }
}

kernel void mtl_rad_llm_gdn_conv_silu_d4_tile16_f16(
    const device half* qkv [[buffer(0)]],
    const device float* conv_w [[buffer(1)]],
    const device float* conv_state [[buffer(2)]],
    device float* qkv_out [[buffer(3)]],
    constant RadLlmGdnConvParams& p [[buffer(4)]],
    uint2 gid [[thread_position_in_grid]])
{
    int c = int(gid.x);
    int t0 = int(gid.y) * 16;
    if (c >= p.conv_dim || t0 >= p.B) return;
    float4 w4 = reinterpret_cast<const device float4*>(conv_w)[c];
    ulong cd = ulong(p.conv_dim);
    ulong cu = ulong(c);
    float v0 = (t0 >= 3) ? float(qkv[ulong(t0 - 3) * cd + cu]) : conv_state[ulong(t0) * cd + cu];
    float v1 = (t0 >= 2) ? float(qkv[ulong(t0 - 2) * cd + cu]) : conv_state[ulong(t0 + 1) * cd + cu];
    float v2 = (t0 >= 1) ? float(qkv[ulong(t0 - 1) * cd + cu]) : conv_state[ulong(t0 + 2) * cd + cu];
    int tend = min(t0 + 16, p.B);
    for (int t = t0; t < tend; ++t) {
        float v3 = float(qkv[ulong(t) * cd + cu]);
        float acc = fma(v0, w4.x, fma(v1, w4.y, fma(v2, w4.z, v3 * w4.w)));
        qkv_out[ulong(t) * cd + cu] = acc / (1.0f + exp(-acc));
        v0 = v1; v1 = v2; v2 = v3;
    }
}

kernel void mtl_rad_llm_gdn_conv_state_upd_f16(
    const device half* qkv [[buffer(0)]],
    device float* conv_state [[buffer(1)]],
    constant RadLlmGdnConvParams& p [[buffer(2)]],
    uint gid [[thread_position_in_grid]])
{
    int c = int(gid);
    if (c >= p.conv_dim) return;
    int hist = p.d_conv - 1;
    float tmp[8];
    for (int tap = 0; tap < hist; ++tap) {
        int st = p.B - hist + tap;
        tmp[tap] = (st < 0)
            ? conv_state[ulong(st + hist) * ulong(p.conv_dim) + ulong(c)]
            : float(qkv[ulong(st) * ulong(p.conv_dim) + ulong(c)]);
    }
    for (int tap = 0; tap < hist; ++tap) {
        conv_state[ulong(tap) * ulong(p.conv_dim) + ulong(c)] = tmp[tap];
    }
}

kernel void mtl_rad_llm_gdn_conv_state_upd(
    const device float* qkv [[buffer(0)]],
    device float* conv_state [[buffer(1)]],
    constant RadLlmGdnConvParams& p [[buffer(2)]],
    uint gid [[thread_position_in_grid]])
{
    int c = int(gid);
    if (c >= p.conv_dim) return;
    int hist = p.d_conv - 1;
    float tmp[8];
    for (int tap = 0; tap < hist; ++tap) {
        int st = p.B - hist + tap;
        tmp[tap] = (st < 0)
            ? conv_state[ulong(st + hist) * ulong(p.conv_dim) + ulong(c)]
            : qkv[ulong(st) * ulong(p.conv_dim) + ulong(c)];
    }
    for (int tap = 0; tap < hist; ++tap) {
        conv_state[ulong(tap) * ulong(p.conv_dim) + ulong(c)] = tmp[tap];
    }
}

kernel void mtl_rad_llm_gdn_conv_silu_b1(
    const device float* qkv [[buffer(0)]],
    const device float* conv_w [[buffer(1)]],
    device float* conv_state [[buffer(2)]],
    device float* qkv_out [[buffer(3)]],
    constant RadLlmGdnConvParams& p [[buffer(4)]],
    uint gid [[thread_position_in_grid]])
{
    int c = int(gid);
    if (c >= p.conv_dim) return;
    int d_conv = p.d_conv;
    int hist = d_conv - 1;
    const device float* cw = conv_w + ulong(c) * ulong(d_conv);
    float s_val[8];
    float acc = 0.0f;
    for (int tap = 0; tap < hist; ++tap) {
        float v = conv_state[ulong(tap) * ulong(p.conv_dim) + ulong(c)];
        s_val[tap] = v;
        acc = fma(v, cw[tap], acc);
    }
    float cur = qkv[c];
    acc = fma(cur, cw[hist], acc);
    qkv_out[c] = acc / (1.0f + exp(-acc));
    for (int tap = 0; tap < hist - 1; ++tap) {
        conv_state[ulong(tap) * ulong(p.conv_dim) + ulong(c)] = s_val[tap + 1];
    }
    if (hist > 0) {
        conv_state[ulong(hist - 1) * ulong(p.conv_dim) + ulong(c)] = cur;
    }
}

kernel void mtl_rad_llm_gdn_recur(
    const device float* qkv_conv [[buffer(0)]],
    const device float* alpha [[buffer(1)]],
    const device float* beta [[buffer(2)]],
    const device float* ssm_a [[buffer(3)]],
    const device float* ssm_dt [[buffer(4)]],
    device float* ssm_state [[buffer(5)]],
    device float* out [[buffer(6)]],
    constant RadLlmGdnRecurParams& p [[buffer(7)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    int hv = int(tgid.y);
    int r0 = int(tgid.x) * 32 + int(sg) * 8;
    bool state_f16 = (p.head_dim < 0);
    int hd = state_f16 ? -p.head_dim : p.head_dim;
    if (hv >= p.n_v_heads || r0 >= hd) return;
    int nk = (p.n_k_heads < 0) ? -p.n_k_heads : p.n_k_heads;
    int hk = (p.n_k_heads < 0) ? (hv / (p.n_v_heads / nk)) : (hv % nk);
    int q_dim = nk * hd;
    int v_dim = p.n_v_heads * hd;
    int conv_dim = q_dim * 2 + v_dim;
    float q_scale = rsqrt(float(hd));
    float sa = ssm_a[hv];
    float dt_b = ssm_dt[hv];
    ulong st_hv = ulong(hv) * ulong(hd);
    float4 sr[8];
    if (state_f16) {
        device half* ssm_h = reinterpret_cast<device half*>(ssm_state);
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            int ri = min(r0 + i, hd - 1);
            sr[i] = float4(reinterpret_cast<device half4*>(ssm_h + (st_hv + ulong(ri)) * ulong(hd))[lane]);
        }
    } else {
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            int ri = min(r0 + i, hd - 1);
            sr[i] = reinterpret_cast<device float4*>(ssm_state + (st_hv + ulong(ri)) * ulong(hd))[lane];
        }
    }
    for (int t = 0; t < p.B; ++t) {
        const device float* qt = qkv_conv + ulong(t) * ulong(conv_dim);
        const device float4* qh4 = reinterpret_cast<const device float4*>(qt + ulong(hk) * ulong(hd));
        const device float4* kh4 = reinterpret_cast<const device float4*>(qt + ulong(q_dim) + ulong(hk) * ulong(hd));
        const device float* vh = qt + ulong(q_dim * 2) + ulong(hv) * ulong(hd);
        float4 qv = qh4[lane];
        float4 kv = kh4[lane];
        float inv_q = rsqrt(simd_sum(dot(qv, qv)) + p.eps) * q_scale;
        float inv_k = rsqrt(simd_sum(dot(kv, kv)) + p.eps);
        qv *= inv_q;
        kv *= inv_k;
        float a_in = alpha[ulong(t) * ulong(p.n_v_heads) + ulong(hv)] + dt_b;
        float sp = (a_in > 20.0f) ? a_in : log(1.0f + exp(a_in));
        float decay = exp(sa * sp);
        float bv = 1.0f / (1.0f + exp(-beta[ulong(t) * ulong(p.n_v_heads) + ulong(hv)]));
        float yv[8];
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            int ri = min(r0 + i, hd - 1);
            sr[i] *= decay;
            float km = simd_sum(dot(sr[i], kv));
            float dl = (vh[ri] - km) * bv;
            sr[i] = fma(kv, float4(dl), sr[i]);
            yv[i] = simd_sum(dot(sr[i], qv));
        }
        if (lane == 0u) {
            device float* ot = out + (ulong(t) * ulong(p.n_v_heads) + ulong(hv)) * ulong(hd);
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                if (r0 + i < hd) ot[r0 + i] = yv[i];
            }
        }
    }
    if (state_f16) {
        device half* ssm_h = reinterpret_cast<device half*>(ssm_state);
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            if (r0 + i < hd) {
                reinterpret_cast<device half4*>(ssm_h + (st_hv + ulong(r0 + i)) * ulong(hd))[lane] = half4(sr[i]);
            }
        }
    } else {
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            if (r0 + i < hd) {
                reinterpret_cast<device float4*>(ssm_state + (st_hv + ulong(r0 + i)) * ulong(hd))[lane] = sr[i];
            }
        }
    }
}

kernel void mtl_gemv_f16_b1_1row(
    const device half* W [[buffer(0)]],
    const device float* X [[buffer(1)]],
    device float* Y [[buffer(2)]],
    constant GemmParams& p [[buffer(3)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    int row = int(tgid);
    if (row >= p.n) return;
    int k4 = p.k >> 2;
    const device half4* w4 = reinterpret_cast<const device half4*>(W + ulong(row) * ulong(p.k));
    const device float4* x4 = reinterpret_cast<const device float4*>(X);
    float acc = 0.0f;
    for (int j = int(tid); j < k4; j += 128) {
        acc += dot(float4(w4[j]), x4[j]);
    }
    acc = simd_sum(acc);
    threadgroup float sm[4];
    if (lane == 0u) sm[sg] = acc;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
        Y[row] = (sm[0] + sm[1]) + (sm[2] + sm[3]);
    }
}

static inline float qwen4_lane_sum4(float a0, float a1, float a2, float a3, uint lane) {
    bool o1 = (lane & 1u) != 0u;
    float s01 = (o1 ? a1 : a0) + simd_shuffle_xor(o1 ? a0 : a1, 1u);
    float s23 = (o1 ? a3 : a2) + simd_shuffle_xor(o1 ? a2 : a3, 1u);
    bool o2 = (lane & 2u) != 0u;
    float s = (o2 ? s23 : s01) + simd_shuffle_xor(o2 ? s01 : s23, 2u);
    s += simd_shuffle_xor(s, 4u);
    s += simd_shuffle_xor(s, 8u);
    s += simd_shuffle_xor(s, 16u);
    return s;
}

static inline float qwen4_lane_sum8(float a0, float a1, float a2, float a3, float a4, float a5, float a6, float a7, uint lane) {
    bool o1 = (lane & 1u) != 0u;
    float s01 = (o1 ? a1 : a0) + simd_shuffle_xor(o1 ? a0 : a1, 1u);
    float s23 = (o1 ? a3 : a2) + simd_shuffle_xor(o1 ? a2 : a3, 1u);
    float s45 = (o1 ? a5 : a4) + simd_shuffle_xor(o1 ? a4 : a5, 1u);
    float s67 = (o1 ? a7 : a6) + simd_shuffle_xor(o1 ? a6 : a7, 1u);
    bool o2 = (lane & 2u) != 0u;
    float s03 = (o2 ? s23 : s01) + simd_shuffle_xor(o2 ? s01 : s23, 2u);
    float s47 = (o2 ? s67 : s45) + simd_shuffle_xor(o2 ? s45 : s67, 2u);
    bool o4 = (lane & 4u) != 0u;
    float s = (o4 ? s47 : s03) + simd_shuffle_xor(o4 ? s03 : s47, 4u);
    s += simd_shuffle_xor(s, 8u);
    s += simd_shuffle_xor(s, 16u);
    return s;
}

kernel void mtl_gemv_f16_b4(
    const device half* W [[buffer(0)]],
    const device float* X [[buffer(1)]],
    device float* Y [[buffer(2)]],
    constant GemmParams& p [[buffer(3)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    int row = int(tgid);
    if (row >= p.n) return;
    int k4 = p.k >> 2;
    int b_cnt = p.B;
    const device half4* w4 = reinterpret_cast<const device half4*>(W + ulong(row) * ulong(p.k));
    const device float4* x0 = reinterpret_cast<const device float4*>(X);
    const device float4* x1 = reinterpret_cast<const device float4*>(X + ulong(p.k));
    const device float4* x2 = reinterpret_cast<const device float4*>(X + ulong(p.k) * 2ul);
    const device float4* x3 = reinterpret_cast<const device float4*>(X + ulong(p.k) * 3ul);
    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    for (int j = int(tid); j < k4; j += 128) {
        float4 wf = float4(w4[j]);
        a0 += dot(wf, x0[j]);
        a1 += dot(wf, x1[j]);
        if (b_cnt > 2) a2 += dot(wf, x2[j]);
        if (b_cnt > 3) a3 += dot(wf, x3[j]);
    }
    float ls = qwen4_lane_sum4(a0, a1, a2, a3, lane);
    threadgroup float sm[4][4];
    if (int(lane) < b_cnt) {
        sm[lane][sg] = ls;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (int(tid) < b_cnt) {
        Y[ulong(tid) * ulong(p.n) + ulong(row)] = (sm[tid][0] + sm[tid][1]) + (sm[tid][2] + sm[tid][3]);
    }
}

struct RadLlmF16PairB4Params { int n_a; int n_b; int k; int B; };

kernel void mtl_gemv_f16_pair_b4(
    const device half* Wa [[buffer(0)]],
    const device half* Wb [[buffer(1)]],
    const device float* X [[buffer(2)]],
    device float* Ya [[buffer(3)]],
    device float* Yb [[buffer(4)]],
    constant RadLlmF16PairB4Params& p [[buffer(5)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    int gid = int(tgid);
    if (gid >= p.n_a + p.n_b) return;
    bool is_b = (gid >= p.n_a);
    int row = is_b ? (gid - p.n_a) : gid;
    int n_out = is_b ? p.n_b : p.n_a;
    const device half* W = is_b ? Wb : Wa;
    device float* Y = is_b ? Yb : Ya;
    int k4 = p.k >> 2;
    int b_cnt = p.B;
    const device half4* w4 = reinterpret_cast<const device half4*>(W + ulong(row) * ulong(p.k));
    const device float4* x0 = reinterpret_cast<const device float4*>(X);
    const device float4* x1 = reinterpret_cast<const device float4*>(X + ulong(p.k));
    const device float4* x2 = reinterpret_cast<const device float4*>(X + ulong(p.k) * 2ul);
    const device float4* x3 = reinterpret_cast<const device float4*>(X + ulong(p.k) * 3ul);
    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    for (int j = int(tid); j < k4; j += 128) {
        float4 wf = float4(w4[j]);
        a0 += dot(wf, x0[j]);
        a1 += dot(wf, x1[j]);
        if (b_cnt > 2) a2 += dot(wf, x2[j]);
        if (b_cnt > 3) a3 += dot(wf, x3[j]);
    }
    float ls = qwen4_lane_sum4(a0, a1, a2, a3, lane);
    threadgroup float sm[4][4];
    if (int(lane) < b_cnt) {
        sm[lane][sg] = ls;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (int(tid) < b_cnt) {
        Y[ulong(tid) * ulong(n_out) + ulong(row)] = (sm[tid][0] + sm[tid][1]) + (sm[tid][2] + sm[tid][3]);
    }
}

kernel void mtl_gemv_f16_pair_b16(
    const device half* Wa [[buffer(0)]],
    const device half* Wb [[buffer(1)]],
    const device float* X [[buffer(2)]],
    device float* Ya [[buffer(3)]],
    device float* Yb [[buffer(4)]],
    constant RadLlmF16PairB4Params& p [[buffer(5)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    int gid = int(tgid);
    if (gid >= p.n_a + p.n_b) return;
    bool is_b = (gid >= p.n_a);
    int row = is_b ? (gid - p.n_a) : gid;
    int n_out = is_b ? p.n_b : p.n_a;
    const device half* W = is_b ? Wb : Wa;
    device float* Y = is_b ? Yb : Ya;
    int k4 = p.k >> 2;
    int b_cnt = p.B;
    const device half4* w4 = reinterpret_cast<const device half4*>(W + ulong(row) * ulong(p.k));
    threadgroup float sm[8][4];
    for (int m0 = 0; m0 < b_cnt; m0 += 8) {
        int nb = min(8, b_cnt - m0);
        float a[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
        for (int j = int(tid); j < k4; j += 128) {
            float4 wf = float4(w4[j]);
            for (int m = 0; m < nb; ++m) {
                const device float4* xm = reinterpret_cast<const device float4*>(X + ulong(m0 + m) * ulong(p.k));
                a[m] += dot(wf, xm[j]);
            }
        }
        for (int m = 0; m < nb; ++m) {
            float sv = simd_sum(a[m]);
            if (lane == 0u) sm[m][sg] = sv;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (int(tid) < nb) {
            Y[ulong(m0 + int(tid)) * ulong(n_out) + ulong(row)] = (sm[tid][0] + sm[tid][1]) + (sm[tid][2] + sm[tid][3]);
        }
        if (m0 + 8 < b_cnt) threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

kernel void mtl_rad_llm_gdn_norm_gate(
    device float* out [[buffer(0)]],
    const device float* z [[buffer(1)]],
    const device float* ssm_norm [[buffer(2)]],
    constant RadLlmGdnRecurParams& p [[buffer(3)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]])
{
    int hv = int(tgid.x);
    int t = int(tgid.y);
    if (hv >= p.n_v_heads || t >= p.B) return;
    ulong base = (ulong(t) * ulong(p.n_v_heads) + ulong(hv)) * ulong(p.head_dim);
    device float4* o4 = reinterpret_cast<device float4*>(out + base);
    const device float4* z4 = reinterpret_cast<const device float4*>(z + base);
    const device float4* w4 = reinterpret_cast<const device float4*>(ssm_norm);
    float4 yv = o4[lane];
    float ss = simd_sum(dot(yv, yv));
    float inv = rsqrt(ss / float(p.head_dim) + abs(p.eps));
    float4 zv = z4[lane];
    float4 num = (p.eps < 0.0f) ? float4(1.0f) : zv;
    float4 sz = num / (float4(1.0f) + exp(-zv));
    o4[lane] = yv * inv * w4[lane] * sz;
}

kernel void mtl_rad_llm_gdn_norm_gate_i8(
    const device float* out_in [[buffer(0)]],
    const device float* z [[buffer(1)]],
    const device float* ssm_norm [[buffer(2)]],
    device int8_t* dst_i8 [[buffer(3)]],
    device float* dst_sx [[buffer(4)]],
    constant RadLlmGdnRecurParams& p [[buffer(5)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    int t = int(tgid);
    if (t >= p.B) return;
    threadgroup half sm_v[4096];
    threadgroup float sm_m[8];
    const device float4* w4 = reinterpret_cast<const device float4*>(ssm_norm);
    float4 wv = w4[lane];
    float lmax = 0.0f;
    float aeps = abs(p.eps);
    bool use_sig = (p.eps < 0.0f);
    for (int hi = 0; hi < 4; ++hi) {
        int hv = int(sg) * 4 + hi;
        ulong base = (ulong(t) * 32ul + ulong(hv)) * 128ul;
        float4 yv = reinterpret_cast<const device float4*>(out_in + base)[lane];
        float ss = simd_sum(dot(yv, yv));
        float inv = rsqrt(ss * (1.0f / 128.0f) + aeps);
        float4 zv = reinterpret_cast<const device float4*>(z + base)[lane];
        float4 num = use_sig ? float4(1.0f) : zv;
        float4 sz = num / (float4(1.0f) + exp(-zv));
        float4 ov = yv * inv * wv * sz;
        float4 a4 = fabs(ov);
        lmax = fmax(lmax, fmax(fmax(a4.x, a4.y), fmax(a4.z, a4.w)));
        *reinterpret_cast<threadgroup half4*>(&sm_v[hv * 128 + int(lane) * 4]) = half4(ov);
    }
    lmax = simd_max(lmax);
    if (lane == 0u) sm_m[sg] = lmax;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
        float rmx = fmax(fmax(fmax(sm_m[0], sm_m[1]), fmax(sm_m[2], sm_m[3])),
                         fmax(fmax(sm_m[4], sm_m[5]), fmax(sm_m[6], sm_m[7])));
        sm_m[0] = (rmx > 1e-12f) ? (127.0f / rmx) : 0.0f;
        dst_sx[t] = (rmx > 1e-12f) ? (rmx * (1.0f / 127.0f)) : (1.0f / 127.0f);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float inv_q = sm_m[0];
    device char4* d4 = reinterpret_cast<device char4*>(dst_i8 + ulong(t) * 4096ul);
    for (int i = int(tid); i < 1024; i += 256) {
        float4 v = float4(*reinterpret_cast<threadgroup half4*>(&sm_v[i * 4]));
        d4[i] = char4(clamp(rint(v * inv_q), -127.0f, 127.0f));
    }
}

kernel void mtl_rad_llm_elem_gate_mul_i8(
    const device float* attn_in [[buffer(0)]],
    const device float* gate [[buffer(1)]],
    device int8_t* dst_i8 [[buffer(2)]],
    device float* dst_sx [[buffer(3)]],
    constant RadLlmElemGateParams& p [[buffer(4)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    int t = int(tgid);
    if (t >= p.B) return;
    int n4 = p.n >> 2;
    threadgroup half sm_v[4096];
    threadgroup float sm_m[8];
    const device float4* x4 = reinterpret_cast<const device float4*>(attn_in + ulong(t) * ulong(p.n));
    const device float4* g4 = reinterpret_cast<const device float4*>(gate + ulong(t) * ulong(p.n));
    float lmax = 0.0f;
    for (int i = int(tid); i < n4; i += 256) {
        float4 xv = x4[i];
        float4 gv = g4[i];
        float4 ov = xv / (float4(1.0f) + exp(-gv));
        float4 a4 = fabs(ov);
        lmax = fmax(lmax, fmax(fmax(a4.x, a4.y), fmax(a4.z, a4.w)));
        *reinterpret_cast<threadgroup half4*>(&sm_v[i * 4]) = half4(ov);
    }
    lmax = simd_max(lmax);
    if (lane == 0u) sm_m[sg] = lmax;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
        float rmx = fmax(fmax(fmax(sm_m[0], sm_m[1]), fmax(sm_m[2], sm_m[3])),
                         fmax(fmax(sm_m[4], sm_m[5]), fmax(sm_m[6], sm_m[7])));
        sm_m[0] = (rmx > 1e-12f) ? (127.0f / rmx) : 0.0f;
        dst_sx[t] = (rmx > 1e-12f) ? (rmx * (1.0f / 127.0f)) : (1.0f / 127.0f);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float inv_q = sm_m[0];
    device char4* d4 = reinterpret_cast<device char4*>(dst_i8 + ulong(t) * ulong(p.n));
    for (int i = int(tid); i < n4; i += 256) {
        float4 v = float4(*reinterpret_cast<threadgroup half4*>(&sm_v[i * 4]));
        d4[i] = char4(clamp(rint(v * inv_q), -127.0f, 127.0f));
    }
}

kernel void mtl_rad_llm_elem_gate_mul_f16(
    const device float* attn_in [[buffer(0)]],
    const device float* gate [[buffer(1)]],
    device half* dst_h [[buffer(2)]],
    constant RadLlmElemGateParams& p [[buffer(3)]],
    uint2 gid [[thread_position_in_grid]])
{
    int i4 = int(gid.x);
    int t = int(gid.y);
    int n4 = p.n >> 2;
    if (i4 >= n4 || t >= p.B) return;
    ulong base = ulong(t) * ulong(n4) + ulong(i4);
    float4 xv = reinterpret_cast<const device float4*>(attn_in)[base];
    float4 gv = reinterpret_cast<const device float4*>(gate)[base];
    float4 ov = xv / (float4(1.0f) + exp(-gv));
    reinterpret_cast<device half4*>(dst_h)[base] = half4(ov);
}

kernel void mtl_rad_llm_elem_gate_mul_q8_b1(
    const device float* attn_in [[buffer(0)]],
    const device float* gate [[buffer(1)]],
    device q8_1_blk* dst_q8 [[buffer(2)]],
    constant RadLlmElemGateParams& p [[buffer(3)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    int blk = int(tgid) * 4 + int(tid >> 5);
    int nblk = p.n >> 5;
    if (blk >= nblk) return;
    int idx = blk * 32 + int(lane);
    float xv = attn_in[idx];
    float gv = gate[idx];
    float ov = xv / (1.0f + exp(-gv));
    float amax = simd_max(fabs(ov));
    float d = amax / 127.0f;
    float id = d > 0.0f ? (1.0f / d) : 0.0f;
    int qi = clamp(int(rint(ov * id)), -127, 127);
    int s = simd_sum(qi);
    device q8_1_blk* out = dst_q8 + ulong(blk);
    if (lane == 0u) {
        out->d = d;
        out->s = s;
    }
    reinterpret_cast<device int8_t*>(out->q)[lane] = int8_t(qi);
}

struct RadLlmActI8Params { int n; int B; int act_kind; };

kernel void mtl_rad_llm_act_mul_i8(
    const device float* gate [[buffer(0)]],
    const device float* up [[buffer(1)]],
    device int8_t* dst_i8 [[buffer(2)]],
    device float* dst_sx [[buffer(3)]],
    constant RadLlmActI8Params& p [[buffer(4)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    int t = int(tgid);
    if (t >= p.B) return;
    int n4 = p.n >> 2;
    threadgroup half sm_v[4096];
    threadgroup float sm_m[8];
    const device float4* g4 = reinterpret_cast<const device float4*>(gate + ulong(t) * ulong(p.n));
    const device float4* u4 = reinterpret_cast<const device float4*>(up + ulong(t) * ulong(p.n));
    float lmax = 0.0f;
    for (int i = int(tid); i < n4; i += 256) {
        float4 gv = g4[i];
        float4 uv = u4[i];
        float4 a;
        if (p.act_kind == 1) {
            float4 gc = clamp(gv, -10.0f, 10.0f);
            float4 k = clamp(0.7978845608f * (gc + 0.044715f * gc * gc * gc), -10.0f, 10.0f);
            a = 0.5f * gv * (1.0f + tanh(k));
        } else {
            a = gv / (float4(1.0f) + exp(-gv));
        }
        float4 ov = a * uv;
        float4 a4 = fabs(ov);
        lmax = fmax(lmax, fmax(fmax(a4.x, a4.y), fmax(a4.z, a4.w)));
        *reinterpret_cast<threadgroup half4*>(&sm_v[i * 4]) = half4(ov);
    }
    lmax = simd_max(lmax);
    if (lane == 0u) sm_m[sg] = lmax;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
        float rmx = fmax(fmax(fmax(sm_m[0], sm_m[1]), fmax(sm_m[2], sm_m[3])),
                         fmax(fmax(sm_m[4], sm_m[5]), fmax(sm_m[6], sm_m[7])));
        sm_m[0] = (rmx > 1e-12f) ? (127.0f / rmx) : 0.0f;
        dst_sx[t] = (rmx > 1e-12f) ? (rmx * (1.0f / 127.0f)) : (1.0f / 127.0f);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float inv_q = sm_m[0];
    device char4* d4 = reinterpret_cast<device char4*>(dst_i8 + ulong(t) * ulong(p.n));
    for (int i = int(tid); i < n4; i += 256) {
        float4 v = float4(*reinterpret_cast<threadgroup half4*>(&sm_v[i * 4]));
        d4[i] = char4(clamp(rint(v * inv_q), -127.0f, 127.0f));
    }
}

kernel void mtl_rad_llm_gdn_norm_gate_i8_zf16(
    const device float* out_in [[buffer(0)]],
    const device half* z [[buffer(1)]],
    const device float* ssm_norm [[buffer(2)]],
    device int8_t* dst_i8 [[buffer(3)]],
    device float* dst_sx [[buffer(4)]],
    constant RadLlmGdnRecurParams& p [[buffer(5)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    int t = int(tgid);
    if (t >= p.B) return;
    threadgroup half sm_v[4096];
    threadgroup float sm_m[8];
    const device float4* w4 = reinterpret_cast<const device float4*>(ssm_norm);
    float4 wv = w4[lane];
    float lmax = 0.0f;
    float aeps = abs(p.eps);
    bool use_sig = (p.eps < 0.0f);
    for (int hi = 0; hi < 4; ++hi) {
        int hv = int(sg) * 4 + hi;
        ulong base = (ulong(t) * 32ul + ulong(hv)) * 128ul;
        float4 yv = reinterpret_cast<const device float4*>(out_in + base)[lane];
        float ss = simd_sum(dot(yv, yv));
        float inv = rsqrt(ss * (1.0f / 128.0f) + aeps);
        float4 zv = float4(reinterpret_cast<const device half4*>(z + base)[lane]);
        float4 num = use_sig ? float4(1.0f) : zv;
        float4 sz = num / (float4(1.0f) + exp(-zv));
        float4 ov = yv * inv * wv * sz;
        float4 a4 = fabs(ov);
        lmax = fmax(lmax, fmax(fmax(a4.x, a4.y), fmax(a4.z, a4.w)));
        *reinterpret_cast<threadgroup half4*>(&sm_v[hv * 128 + int(lane) * 4]) = half4(ov);
    }
    lmax = simd_max(lmax);
    if (lane == 0u) sm_m[sg] = lmax;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
        float rmx = fmax(fmax(fmax(sm_m[0], sm_m[1]), fmax(sm_m[2], sm_m[3])),
                         fmax(fmax(sm_m[4], sm_m[5]), fmax(sm_m[6], sm_m[7])));
        sm_m[0] = (rmx > 1e-12f) ? (127.0f / rmx) : 0.0f;
        dst_sx[t] = (rmx > 1e-12f) ? (rmx * (1.0f / 127.0f)) : (1.0f / 127.0f);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float inv_q = sm_m[0];
    device char4* d4 = reinterpret_cast<device char4*>(dst_i8 + ulong(t) * 4096ul);
    for (int i = int(tid); i < 1024; i += 256) {
        float4 v = float4(*reinterpret_cast<threadgroup half4*>(&sm_v[i * 4]));
        d4[i] = char4(clamp(rint(v * inv_q), -127.0f, 127.0f));
    }
}

kernel void mtl_rad_llm_gdn_norm_gate_i8_ozf16(
    const device half* out_in [[buffer(0)]],
    const device half* z [[buffer(1)]],
    const device float* ssm_norm [[buffer(2)]],
    device int8_t* dst_i8 [[buffer(3)]],
    device float* dst_sx [[buffer(4)]],
    constant RadLlmGdnRecurParams& p [[buffer(5)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    int t = int(tgid);
    if (t >= p.B) return;
    threadgroup half sm_v[4096];
    threadgroup float sm_m[8];
    const device float4* w4 = reinterpret_cast<const device float4*>(ssm_norm);
    float4 wv = w4[lane];
    float lmax = 0.0f;
    float aeps = abs(p.eps);
    bool use_sig = (p.eps < 0.0f);
    for (int hi = 0; hi < 4; ++hi) {
        int hv = int(sg) * 4 + hi;
        ulong base = (ulong(t) * 32ul + ulong(hv)) * 128ul;
        float4 yv = float4(reinterpret_cast<const device half4*>(out_in + base)[lane]);
        float ss = simd_sum(dot(yv, yv));
        float inv = rsqrt(ss * (1.0f / 128.0f) + aeps);
        float4 zv = float4(reinterpret_cast<const device half4*>(z + base)[lane]);
        float4 num = use_sig ? float4(1.0f) : zv;
        float4 sz = num / (float4(1.0f) + exp(-zv));
        float4 ov = yv * inv * wv * sz;
        float4 a4 = fabs(ov);
        lmax = fmax(lmax, fmax(fmax(a4.x, a4.y), fmax(a4.z, a4.w)));
        *reinterpret_cast<threadgroup half4*>(&sm_v[hv * 128 + int(lane) * 4]) = half4(ov);
    }
    lmax = simd_max(lmax);
    if (lane == 0u) sm_m[sg] = lmax;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
        float rmx = fmax(fmax(fmax(sm_m[0], sm_m[1]), fmax(sm_m[2], sm_m[3])),
                         fmax(fmax(sm_m[4], sm_m[5]), fmax(sm_m[6], sm_m[7])));
        sm_m[0] = (rmx > 1e-12f) ? (127.0f / rmx) : 0.0f;
        dst_sx[t] = (rmx > 1e-12f) ? (rmx * (1.0f / 127.0f)) : (1.0f / 127.0f);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float inv_q = sm_m[0];
    device char4* d4 = reinterpret_cast<device char4*>(dst_i8 + ulong(t) * 4096ul);
    for (int i = int(tid); i < 1024; i += 256) {
        float4 v = float4(*reinterpret_cast<threadgroup half4*>(&sm_v[i * 4]));
        d4[i] = char4(clamp(rint(v * inv_q), -127.0f, 127.0f));
    }
}

kernel void mtl_rad_llm_gdn_norm_gate_i8_of16(
    const device half* out_in [[buffer(0)]],
    const device float* z [[buffer(1)]],
    const device float* ssm_norm [[buffer(2)]],
    device int8_t* dst_i8 [[buffer(3)]],
    device float* dst_sx [[buffer(4)]],
    constant RadLlmGdnRecurParams& p [[buffer(5)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    int t = int(tgid);
    if (t >= p.B) return;
    threadgroup half sm_v[4096];
    threadgroup float sm_m[8];
    const device float4* w4 = reinterpret_cast<const device float4*>(ssm_norm);
    float4 wv = w4[lane];
    float lmax = 0.0f;
    float aeps = abs(p.eps);
    bool use_sig = (p.eps < 0.0f);
    for (int hi = 0; hi < 4; ++hi) {
        int hv = int(sg) * 4 + hi;
        ulong base = (ulong(t) * 32ul + ulong(hv)) * 128ul;
        float4 yv = float4(reinterpret_cast<const device half4*>(out_in + base)[lane]);
        float ss = simd_sum(dot(yv, yv));
        float inv = rsqrt(ss * (1.0f / 128.0f) + aeps);
        float4 zv = reinterpret_cast<const device float4*>(z + base)[lane];
        float4 num = use_sig ? float4(1.0f) : zv;
        float4 sz = num / (float4(1.0f) + exp(-zv));
        float4 ov = yv * inv * wv * sz;
        float4 a4 = fabs(ov);
        lmax = fmax(lmax, fmax(fmax(a4.x, a4.y), fmax(a4.z, a4.w)));
        *reinterpret_cast<threadgroup half4*>(&sm_v[hv * 128 + int(lane) * 4]) = half4(ov);
    }
    lmax = simd_max(lmax);
    if (lane == 0u) sm_m[sg] = lmax;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
        float rmx = fmax(fmax(fmax(sm_m[0], sm_m[1]), fmax(sm_m[2], sm_m[3])),
                         fmax(fmax(sm_m[4], sm_m[5]), fmax(sm_m[6], sm_m[7])));
        sm_m[0] = (rmx > 1e-12f) ? (127.0f / rmx) : 0.0f;
        dst_sx[t] = (rmx > 1e-12f) ? (rmx * (1.0f / 127.0f)) : (1.0f / 127.0f);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float inv_q = sm_m[0];
    device char4* d4 = reinterpret_cast<device char4*>(dst_i8 + ulong(t) * 4096ul);
    for (int i = int(tid); i < 1024; i += 256) {
        float4 v = float4(*reinterpret_cast<threadgroup half4*>(&sm_v[i * 4]));
        d4[i] = char4(clamp(rint(v * inv_q), -127.0f, 127.0f));
    }
}

kernel void mtl_rad_llm_act_mul_i8_f16(
    const device half* gate [[buffer(0)]],
    const device half* up [[buffer(1)]],
    device int8_t* dst_i8 [[buffer(2)]],
    device float* dst_sx [[buffer(3)]],
    constant RadLlmActI8Params& p [[buffer(4)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    int t = int(tgid);
    if (t >= p.B) return;
    int n4 = p.n >> 2;
    threadgroup half sm_v[4096];
    threadgroup float sm_m[8];
    const device half4* g4 = reinterpret_cast<const device half4*>(gate + ulong(t) * ulong(p.n));
    const device half4* u4 = reinterpret_cast<const device half4*>(up + ulong(t) * ulong(p.n));
    float lmax = 0.0f;
    for (int i = int(tid); i < n4; i += 256) {
        float4 gv = float4(g4[i]);
        float4 uv = float4(u4[i]);
        float4 a;
        if (p.act_kind == 1) {
            float4 gc = clamp(gv, -10.0f, 10.0f);
            float4 k = clamp(0.7978845608f * (gc + 0.044715f * gc * gc * gc), -10.0f, 10.0f);
            a = 0.5f * gv * (1.0f + tanh(k));
        } else {
            a = gv / (float4(1.0f) + exp(-gv));
        }
        float4 ov = a * uv;
        float4 a4 = fabs(ov);
        lmax = fmax(lmax, fmax(fmax(a4.x, a4.y), fmax(a4.z, a4.w)));
        *reinterpret_cast<threadgroup half4*>(&sm_v[i * 4]) = half4(ov);
    }
    lmax = simd_max(lmax);
    if (lane == 0u) sm_m[sg] = lmax;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
        float rmx = fmax(fmax(fmax(sm_m[0], sm_m[1]), fmax(sm_m[2], sm_m[3])),
                         fmax(fmax(sm_m[4], sm_m[5]), fmax(sm_m[6], sm_m[7])));
        sm_m[0] = (rmx > 1e-12f) ? (127.0f / rmx) : 0.0f;
        dst_sx[t] = (rmx > 1e-12f) ? (rmx * (1.0f / 127.0f)) : (1.0f / 127.0f);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float inv_q = sm_m[0];
    device char4* d4 = reinterpret_cast<device char4*>(dst_i8 + ulong(t) * ulong(p.n));
    for (int i = int(tid); i < n4; i += 256) {
        float4 v = float4(*reinterpret_cast<threadgroup half4*>(&sm_v[i * 4]));
        d4[i] = char4(clamp(rint(v * inv_q), -127.0f, 127.0f));
    }
}

kernel void mtl_rad_llm_act_mul_i8_f16_large(
    const device half* gate [[buffer(0)]],
    const device half* up [[buffer(1)]],
    device int8_t* dst_i8 [[buffer(2)]],
    device float* dst_sx [[buffer(3)]],
    constant RadLlmActI8Params& p [[buffer(4)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    int t = int(tgid);
    if (t >= p.B) return;
    int n4 = p.n >> 2;
    threadgroup float sm_m[8];
    const device half4* g4 = reinterpret_cast<const device half4*>(gate + ulong(t) * ulong(p.n));
    const device half4* u4 = reinterpret_cast<const device half4*>(up + ulong(t) * ulong(p.n));
    float lmax = 0.0f;
    for (int i = int(tid); i < n4; i += 256) {
        float4 gv = float4(g4[i]);
        float4 uv = float4(u4[i]);
        float4 a;
        if (p.act_kind == 1) {
            float4 gc = clamp(gv, -10.0f, 10.0f);
            float4 k = clamp(0.7978845608f * (gc + 0.044715f * gc * gc * gc), -10.0f, 10.0f);
            a = 0.5f * gv * (1.0f + tanh(k));
        } else {
            a = gv / (float4(1.0f) + exp(-gv));
        }
        float4 a4 = fabs(a * uv);
        lmax = fmax(lmax, fmax(fmax(a4.x, a4.y), fmax(a4.z, a4.w)));
    }
    lmax = simd_max(lmax);
    if (lane == 0u) sm_m[sg] = lmax;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
        float rmx = fmax(fmax(fmax(sm_m[0], sm_m[1]), fmax(sm_m[2], sm_m[3])),
                         fmax(fmax(sm_m[4], sm_m[5]), fmax(sm_m[6], sm_m[7])));
        sm_m[0] = (rmx > 1e-12f) ? (127.0f / rmx) : 0.0f;
        dst_sx[t] = (rmx > 1e-12f) ? (rmx * (1.0f / 127.0f)) : (1.0f / 127.0f);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float inv_q = sm_m[0];
    device char4* d4 = reinterpret_cast<device char4*>(dst_i8 + ulong(t) * ulong(p.n));
    for (int i = int(tid); i < n4; i += 256) {
        float4 gv = float4(g4[i]);
        float4 uv = float4(u4[i]);
        float4 a;
        if (p.act_kind == 1) {
            float4 gc = clamp(gv, -10.0f, 10.0f);
            float4 k = clamp(0.7978845608f * (gc + 0.044715f * gc * gc * gc), -10.0f, 10.0f);
            a = 0.5f * gv * (1.0f + tanh(k));
        } else {
            a = gv / (float4(1.0f) + exp(-gv));
        }
        d4[i] = char4(clamp(rint((a * uv) * inv_q), -127.0f, 127.0f));
    }
}

kernel void mtl_rad_llm_act_mul_i8_large(
    const device float* gate [[buffer(0)]],
    const device float* up [[buffer(1)]],
    device int8_t* dst_i8 [[buffer(2)]],
    device float* dst_sx [[buffer(3)]],
    constant RadLlmActI8Params& p [[buffer(4)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    int t = int(tgid);
    if (t >= p.B) return;
    int n4 = p.n >> 2;
    threadgroup float sm_m[8];
    const device float4* g4 = reinterpret_cast<const device float4*>(gate + ulong(t) * ulong(p.n));
    const device float4* u4 = reinterpret_cast<const device float4*>(up + ulong(t) * ulong(p.n));
    float lmax = 0.0f;
    for (int i = int(tid); i < n4; i += 256) {
        float4 gv = g4[i];
        float4 uv = u4[i];
        float4 a;
        if (p.act_kind == 1) {
            float4 gc = clamp(gv, -10.0f, 10.0f);
            float4 k = clamp(0.7978845608f * (gc + 0.044715f * gc * gc * gc), -10.0f, 10.0f);
            a = 0.5f * gv * (1.0f + tanh(k));
        } else {
            a = gv / (float4(1.0f) + exp(-gv));
        }
        float4 a4 = fabs(a * uv);
        lmax = fmax(lmax, fmax(fmax(a4.x, a4.y), fmax(a4.z, a4.w)));
    }
    lmax = simd_max(lmax);
    if (lane == 0u) sm_m[sg] = lmax;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
        float rmx = fmax(fmax(fmax(sm_m[0], sm_m[1]), fmax(sm_m[2], sm_m[3])),
                         fmax(fmax(sm_m[4], sm_m[5]), fmax(sm_m[6], sm_m[7])));
        sm_m[0] = (rmx > 1e-12f) ? (127.0f / rmx) : 0.0f;
        dst_sx[t] = (rmx > 1e-12f) ? (rmx * (1.0f / 127.0f)) : (1.0f / 127.0f);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float inv_q = sm_m[0];
    device char4* d4 = reinterpret_cast<device char4*>(dst_i8 + ulong(t) * ulong(p.n));
    for (int i = int(tid); i < n4; i += 256) {
        float4 gv = g4[i];
        float4 uv = u4[i];
        float4 a;
        if (p.act_kind == 1) {
            float4 gc = clamp(gv, -10.0f, 10.0f);
            float4 k = clamp(0.7978845608f * (gc + 0.044715f * gc * gc * gc), -10.0f, 10.0f);
            a = 0.5f * gv * (1.0f + tanh(k));
        } else {
            a = gv / (float4(1.0f) + exp(-gv));
        }
        d4[i] = char4(clamp(rint((a * uv) * inv_q), -127.0f, 127.0f));
    }
}

kernel void mtl_rad_f32_to_f16(
    const device float4* src [[buffer(0)]],
    device half4* dst [[buffer(1)]],
    constant RadLlmCastF16Params& p [[buffer(2)]],
    uint gid [[thread_position_in_grid]])
{
    ulong i4 = ulong(gid);
    if (i4 * 4ul < p.n) {
        dst[i4] = half4(clamp(src[i4], -65500.0f, 65500.0f));
    }
}

kernel void mtl_gemm_f16_simd32x64(
    const device half* W [[buffer(0)]],
    const device half* X [[buffer(1)]],
    device float* Y [[buffer(2)]],
    constant RadLlmF16GemmParams& p [[buffer(3)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]])
{
    int n0 = int(tgid.x) * 64;
    int m0 = int(tgid.y) * 32;
    if (n0 >= p.n || m0 >= p.B) return;
    int nt = min(32, p.B - m0);
    threadgroup half smA[32][40];
    threadgroup half smB[64][40];
    uint sg = tid >> 5;
    uint sg_m = (sg >> 1) * 16u;
    uint sg_n = (sg & 1u) * 32u;
    simdgroup_float8x8 c00(0.0f), c01(0.0f), c02(0.0f), c03(0.0f);
    simdgroup_float8x8 c10(0.0f), c11(0.0f), c12(0.0f), c13(0.0f);
    for (int k0 = 0; k0 < p.k; k0 += 32) {
        {
            int r = int(tid >> 2);
            int c8 = int(tid & 3u) * 8;
            threadgroup half4* da = reinterpret_cast<threadgroup half4*>(&smA[r][c8]);
            if (r < nt && k0 + c8 < p.k) {
                const device half4* sa = reinterpret_cast<const device half4*>(X + ulong(m0 + r) * ulong(p.k) + ulong(k0 + c8));
                da[0] = sa[0];
                da[1] = sa[1];
            } else {
                da[0] = half4(0.0h);
                da[1] = half4(0.0h);
            }
        }
        for (int pass = 0; pass < 2; ++pass) {
            int r = pass * 32 + int(tid >> 2);
            int c8 = int(tid & 3u) * 8;
            threadgroup half4* db = reinterpret_cast<threadgroup half4*>(&smB[r][c8]);
            if (n0 + r < p.n && k0 + c8 < p.k) {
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
            simdgroup_half8x8 a0, a1, b0, b1, b2, b3;
            simdgroup_load(a0, &smA[sg_m][kk], 40);
            simdgroup_load(a1, &smA[sg_m + 8u][kk], 40);
            simdgroup_load(b0, &smB[sg_n][kk], 40, ulong2(0), true);
            simdgroup_load(b1, &smB[sg_n + 8u][kk], 40, ulong2(0), true);
            simdgroup_load(b2, &smB[sg_n + 16u][kk], 40, ulong2(0), true);
            simdgroup_load(b3, &smB[sg_n + 24u][kk], 40, ulong2(0), true);
            simdgroup_multiply_accumulate(c00, a0, b0, c00);
            simdgroup_multiply_accumulate(c01, a0, b1, c01);
            simdgroup_multiply_accumulate(c02, a0, b2, c02);
            simdgroup_multiply_accumulate(c03, a0, b3, c03);
            simdgroup_multiply_accumulate(c10, a1, b0, c10);
            simdgroup_multiply_accumulate(c11, a1, b1, c11);
            simdgroup_multiply_accumulate(c12, a1, b2, c12);
            simdgroup_multiply_accumulate(c13, a1, b3, c13);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    threadgroup float smC[32][64];
    simdgroup_store(c00, &smC[sg_m][sg_n], 64);
    simdgroup_store(c01, &smC[sg_m][sg_n + 8u], 64);
    simdgroup_store(c02, &smC[sg_m][sg_n + 16u], 64);
    simdgroup_store(c03, &smC[sg_m][sg_n + 24u], 64);
    simdgroup_store(c10, &smC[sg_m + 8u][sg_n], 64);
    simdgroup_store(c11, &smC[sg_m + 8u][sg_n + 8u], 64);
    simdgroup_store(c12, &smC[sg_m + 8u][sg_n + 16u], 64);
    simdgroup_store(c13, &smC[sg_m + 8u][sg_n + 24u], 64);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (int idx = int(tid); idx < nt * 64; idx += 128) {
        int m = idx >> 6;
        int n = idx & 63;
        if (n0 + n < p.n) {
            Y[ulong(m0 + m) * ulong(p.n) + ulong(n0 + n)] = smC[m][n] * p.scale;
        }
    }
}

struct RadLlmQ2SoaParams { int n; int k; int B; };
struct RadLlmQ2SoaGuParams { int n_ff; int k_dim; int act_kind; };
struct RadLlmQ2SoaQkvParams { int n_q; int n_kv; int k_dim; };
struct RadLlmGqaSplit256Params { int seq_len; int n_head; int n_head_kv; int dh; int swa_window; int n_splits; float softcap; };

inline ulong q2_soa_row_bytes(int nblk) {
    return (ulong(nblk) * 18ul + 15ul) & ~15ul;
}

inline float warp_sum16(float v) {
    v += simd_shuffle_xor(v, 8);
    v += simd_shuffle_xor(v, 4);
    v += simd_shuffle_xor(v, 2);
    v += simd_shuffle_xor(v, 1);
    return v;
}

inline uint q2_pack_swz4(uchar b0, uchar b1, uchar b2, uchar b3) {
    uint c0 = (uint(b0) & 3u) | ((uint(b1) & 3u) << 2) | ((uint(b2) & 3u) << 4) | ((uint(b3) & 3u) << 6);
    uint c1 = ((uint(b0) >> 2) & 3u) | (((uint(b1) >> 2) & 3u) << 2) | (((uint(b2) >> 2) & 3u) << 4) | (((uint(b3) >> 2) & 3u) << 6);
    uint c2 = ((uint(b0) >> 4) & 3u) | (((uint(b1) >> 4) & 3u) << 2) | (((uint(b2) >> 4) & 3u) << 4) | (((uint(b3) >> 4) & 3u) << 6);
    uint c3 = ((uint(b0) >> 6) & 3u) | (((uint(b1) >> 6) & 3u) << 2) | (((uint(b2) >> 6) & 3u) << 4) | (((uint(b3) >> 6) & 3u) << 6);
    return c0 | (c1 << 8) | (c2 << 16) | (c3 << 24);
}

kernel void mtl_q2_0_to_q2_soa(
    const device uchar* src [[buffer(0)]],
    device uchar* dst [[buffer(1)]],
    constant RadLlmQ2SoaParams& p [[buffer(2)]],
    uint2 gid [[thread_position_in_grid]])
{
    int b = int(gid.x);
    int r = int(gid.y);
    int nblk = p.k >> 6;
    if (b >= nblk || r >= p.n) return;
    const device uchar* sb = src + (ulong(r) * ulong(nblk) + ulong(b)) * 18ul;
    ulong rbytes = q2_soa_row_bytes(nblk);
    device uchar* drow = dst + ulong(r) * rbytes;
    device uint* dq = reinterpret_cast<device uint*>(drow + ulong(b) * 16ul);
    for (int k = 0; k < 4; ++k) {
        uint lo = 0u;
        uint hi = 0u;
        for (int j = 0; j < 4; ++j) {
            uint bv = uint(sb[2 + k * 4 + j]);
            lo |= ((bv & 3u) << (j * 4)) | (((bv >> 4) & 3u) << (j * 4 + 2));
            hi |= (((bv >> 2) & 3u) << (j * 4)) | (((bv >> 6) & 3u) << (j * 4 + 2));
        }
        dq[k] = lo | (hi << 16);
    }
    device uchar* dd = drow + ulong(nblk) * 16ul + ulong(b) * 2ul;
    dd[0] = sb[0];
    dd[1] = sb[1];
}

kernel void mtl_q2_soa_build_i8_scales(
    const device uchar* W [[buffer(0)]],
    device int8_t* di8 [[buffer(1)]],
    device float* sw [[buffer(2)]],
    constant RadLlmQ2SoaParams& p [[buffer(3)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    int r = int(tgid);
    if (r >= p.n) return;
    int nblk = p.k >> 6;
    ulong rbytes = q2_soa_row_bytes(nblk);
    const device half* dd = reinterpret_cast<const device half*>(W + ulong(r) * rbytes + ulong(nblk) * 16ul);
    float mx = 0.0f;
    for (int b = int(tid); b < nblk; b += 128) {
        mx = fmax(mx, fabs(float(dd[b])));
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
    device int8_t* dst = di8 + ulong(r) * ulong(nblk);
    for (int b = int(tid); b < nblk; b += 128) {
        dst[b] = int8_t(clamp(rint(float(dd[b]) * inv), -127.0f, 127.0f));
    }
}

inline uint4 q2_soa16_to_u4(uint w, char4 sv) {
    char4 c0 = char4(int(w & 3u) - 1, int((w >> 16) & 3u) - 1, int((w >> 2) & 3u) - 1, int((w >> 18) & 3u) - 1) * sv;
    char4 c1 = char4(int((w >> 4) & 3u) - 1, int((w >> 20) & 3u) - 1, int((w >> 6) & 3u) - 1, int((w >> 22) & 3u) - 1) * sv;
    char4 c2 = char4(int((w >> 8) & 3u) - 1, int((w >> 24) & 3u) - 1, int((w >> 10) & 3u) - 1, int((w >> 26) & 3u) - 1) * sv;
    char4 c3 = char4(int((w >> 12) & 3u) - 1, int((w >> 28) & 3u) - 1, int((w >> 14) & 3u) - 1, int((w >> 30) & 3u) - 1) * sv;
    return uint4(as_type<uint>(c0), as_type<uint>(c1), as_type<uint>(c2), as_type<uint>(c3));
}

kernel void mtl_q2_tp_dequant_i8(
    const device uchar* W [[buffer(0)]],
    const device int8_t* di8 [[buffer(1)]],
    device int8_t* dst [[buffer(2)]],
    constant RadLlmQ2SoaParams& p [[buffer(3)]],
    uint2 gid [[thread_position_in_grid]])
{
    int b = int(gid.x);
    int r = int(gid.y);
    int nblk = p.k >> 6;
    int n_pad = (p.n + 127) & ~127;
    if (b >= nblk || r >= n_pad) return;
    device uint4* out4 = reinterpret_cast<device uint4*>(dst + ulong(r) * ulong(p.k) + ulong(b) * 64ul);
    if (r < p.n) {
        ulong rbytes = q2_soa_row_bytes(nblk);
        uint4 wv = reinterpret_cast<const device uint4*>(W + ulong(r) * rbytes)[b];
        char4 sv = char4(di8[ulong(r) * ulong(nblk) + ulong(b)]);
        out4[0] = q2_soa16_to_u4(wv.x, sv);
        out4[1] = q2_soa16_to_u4(wv.y, sv);
        out4[2] = q2_soa16_to_u4(wv.z, sv);
        out4[3] = q2_soa16_to_u4(wv.w, sv);
    } else {
        out4[0] = uint4(0u);
        out4[1] = uint4(0u);
        out4[2] = uint4(0u);
        out4[3] = uint4(0u);
    }
}

inline half2 q2_soa_dot16(uint w, half2 x0, half2 x1, half2 x2, half2 x3,
                          half2 x4, half2 x5, half2 x6, half2 x7) {
    half2 s = as_type<half2>(((w << 8) & 0x03000300u) | 0x44004400u) * x0;
    s = fma(as_type<half2>(((w << 6) & 0x03000300u) | 0x44004400u), x1, s);
    s = fma(as_type<half2>(((w << 4) & 0x03000300u) | 0x44004400u), x2, s);
    s = fma(as_type<half2>(((w << 2) & 0x03000300u) | 0x44004400u), x3, s);
    s = fma(as_type<half2>((w & 0x03000300u) | 0x44004400u), x4, s);
    s = fma(as_type<half2>(((w >> 2) & 0x03000300u) | 0x44004400u), x5, s);
    s = fma(as_type<half2>(((w >> 4) & 0x03000300u) | 0x44004400u), x6, s);
    s = fma(as_type<half2>(((w >> 6) & 0x03000300u) | 0x44004400u), x7, s);
    return s;
}

kernel void mtl_gemv_q2_soa_b1(
    const device uchar* W [[buffer(0)]],
    const device float* X [[buffer(1)]],
    device float* Y [[buffer(2)]],
    constant RadLlmQ2SoaParams& p [[buffer(3)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]])
{
    int bt = int(tgid.y);
    int grp = int(tid >> 4);
    uint lane16 = tid & 15u;
    int r0 = int(tgid.x) * 16 + grp * 2;
    if (r0 >= p.n || bt >= p.B) return;
    int r1 = min(r0 + 1, p.n - 1);
    int nblk = p.k >> 6;
    ulong rbytes = q2_soa_row_bytes(nblk);
    const device uint4* q0 = reinterpret_cast<const device uint4*>(W + ulong(r0) * rbytes);
    const device half* d0 = reinterpret_cast<const device half*>(W + ulong(r0) * rbytes + ulong(nblk) * 16ul);
    const device uint4* q1 = reinterpret_cast<const device uint4*>(W + ulong(r1) * rbytes);
    const device half* d1 = reinterpret_cast<const device half*>(W + ulong(r1) * rbytes + ulong(nblk) * 16ul);
    const device float4* x4 = reinterpret_cast<const device float4*>(X + ulong(bt) * ulong(p.k));
    float acc0 = 0.0f, acc1 = 0.0f;
    for (int b = int(lane16); b < nblk; b += 16) {
        uint4 w0 = q0[b], w1 = q1[b];
        float sc0 = float(d0[b]), sc1 = float(d1[b]);
        const device float4* xb = x4 + ulong(b) * 16ul;
        half2 s0 = half2(0.0h), s1 = half2(0.0h);
        half2 xsum2 = half2(0.0h);
        #pragma unroll
        for (int h = 0; h < 4; ++h) {
            float4 f0 = xb[h * 4 + 0], f1 = xb[h * 4 + 1], f2 = xb[h * 4 + 2], f3 = xb[h * 4 + 3];
            half2 x0 = half2(f0.xy), x1 = half2(f0.zw), x2 = half2(f1.xy), x3 = half2(f1.zw);
            half2 x4v = half2(f2.xy), x5 = half2(f2.zw), x6 = half2(f3.xy), x7 = half2(f3.zw);
            xsum2 += (x0 + x1) + (x2 + x3) + (x4v + x5) + (x6 + x7);
            s0 += q2_soa_dot16(w0[h], x0, x1, x2, x3, x4v, x5, x6, x7);
            s1 += q2_soa_dot16(w1[h], x0, x1, x2, x3, x4v, x5, x6, x7);
        }
        float bias = 5.0f * (float(xsum2.x) + float(xsum2.y));
        acc0 += (float(s0.x) + float(s0.y) - bias) * sc0;
        acc1 += (float(s1.x) + float(s1.y) - bias) * sc1;
    }
    acc0 = warp_sum16(acc0);
    acc1 = warp_sum16(acc1);
    if (lane16 == 0u) {
        ulong yb = ulong(bt) * ulong(p.n);
        Y[yb + ulong(r0)] = acc0;
        if (r0 + 1 < p.n) Y[yb + ulong(r0 + 1)] = acc1;
    }
}

kernel void mtl_gu_act_q2_soa_b1(
    const device uchar* Wg [[buffer(0)]],
    const device uchar* Wu [[buffer(1)]],
    const device float* X [[buffer(2)]],
    device float* out [[buffer(3)]],
    constant RadLlmQ2SoaGuParams& p [[buffer(4)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]])
{
    int grp = int(tid >> 4);
    uint lane16 = tid & 15u;
    int r0 = int(tgid) * 8 + grp;
    if (r0 >= p.n_ff) return;
    int nblk = p.k_dim >> 6;
    ulong rbytes = q2_soa_row_bytes(nblk);
    const device uint4* qg0 = reinterpret_cast<const device uint4*>(Wg + ulong(r0) * rbytes);
    const device half* dg0 = reinterpret_cast<const device half*>(Wg + ulong(r0) * rbytes + ulong(nblk) * 16ul);
    const device uint4* qu0 = reinterpret_cast<const device uint4*>(Wu + ulong(r0) * rbytes);
    const device half* du0 = reinterpret_cast<const device half*>(Wu + ulong(r0) * rbytes + ulong(nblk) * 16ul);
    const device float4* x4 = reinterpret_cast<const device float4*>(X);
    float ag0 = 0.0f, au0 = 0.0f;
    for (int b = int(lane16); b < nblk; b += 16) {
        uint4 wg0 = qg0[b], wu0 = qu0[b];
        float sg_d0 = float(dg0[b]), su_d0 = float(du0[b]);
        const device float4* xb = x4 + ulong(b) * 16ul;
        half2 sg0 = half2(0.0h), su0 = half2(0.0h);
        half2 xsum2 = half2(0.0h);
        #pragma unroll
        for (int h = 0; h < 4; ++h) {
            float4 f0 = xb[h * 4 + 0], f1 = xb[h * 4 + 1], f2 = xb[h * 4 + 2], f3 = xb[h * 4 + 3];
            half2 x0 = half2(f0.xy), x1 = half2(f0.zw), x2 = half2(f1.xy), x3 = half2(f1.zw);
            half2 x4v = half2(f2.xy), x5 = half2(f2.zw), x6 = half2(f3.xy), x7 = half2(f3.zw);
            xsum2 += (x0 + x1) + (x2 + x3) + (x4v + x5) + (x6 + x7);
            sg0 += q2_soa_dot16(wg0[h], x0, x1, x2, x3, x4v, x5, x6, x7);
            su0 += q2_soa_dot16(wu0[h], x0, x1, x2, x3, x4v, x5, x6, x7);
        }
        float bias = 5.0f * (float(xsum2.x) + float(xsum2.y));
        ag0 += (float(sg0.x) + float(sg0.y) - bias) * sg_d0;
        au0 += (float(su0.x) + float(su0.y) - bias) * su_d0;
    }
    ag0 = warp_sum16(ag0);
    au0 = warp_sum16(au0);
    if (lane16 == 0u) {
        float act0 = (p.act_kind == 1)
            ? (0.5f * ag0 * (1.0f + tanh(0.7978845608f * (ag0 + 0.044715f * ag0 * ag0 * ag0))))
            : (ag0 / (1.0f + exp(-ag0)));
        out[r0] = act0 * au0;
    }
}

kernel void mtl_qkv_q2_soa_b1(
    const device uchar* Wq [[buffer(0)]],
    const device uchar* Wk [[buffer(1)]],
    const device uchar* Wv [[buffer(2)]],
    const device float* X [[buffer(3)]],
    device float* Q_out [[buffer(4)]],
    device float* K_out [[buffer(5)]],
    device float* V_out [[buffer(6)]],
    constant RadLlmQ2SoaQkvParams& p [[buffer(7)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]])
{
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
    ulong rbytes = q2_soa_row_bytes(nblk);
    const device uint4* q0 = reinterpret_cast<const device uint4*>(W + ulong(r0) * rbytes);
    const device half* d0 = reinterpret_cast<const device half*>(W + ulong(r0) * rbytes + ulong(nblk) * 16ul);
    const device uint4* q1 = reinterpret_cast<const device uint4*>(W + ulong(r1) * rbytes);
    const device half* d1 = reinterpret_cast<const device half*>(W + ulong(r1) * rbytes + ulong(nblk) * 16ul);
    const device float4* x4 = reinterpret_cast<const device float4*>(X);
    float acc0 = 0.0f, acc1 = 0.0f;
    for (int b = int(lane16); b < nblk; b += 16) {
        uint4 w0 = q0[b], w1 = q1[b];
        float sc0 = float(d0[b]), sc1 = float(d1[b]);
        const device float4* xb = x4 + ulong(b) * 16ul;
        half2 s0 = half2(0.0h), s1 = half2(0.0h);
        half2 xsum2 = half2(0.0h);
        #pragma unroll
        for (int h = 0; h < 4; ++h) {
            float4 f0 = xb[h * 4 + 0], f1 = xb[h * 4 + 1], f2 = xb[h * 4 + 2], f3 = xb[h * 4 + 3];
            half2 x0 = half2(f0.xy), x1 = half2(f0.zw), x2 = half2(f1.xy), x3 = half2(f1.zw);
            half2 x4v = half2(f2.xy), x5 = half2(f2.zw), x6 = half2(f3.xy), x7 = half2(f3.zw);
            xsum2 += (x0 + x1) + (x2 + x3) + (x4v + x5) + (x6 + x7);
            s0 += q2_soa_dot16(w0[h], x0, x1, x2, x3, x4v, x5, x6, x7);
            s1 += q2_soa_dot16(w1[h], x0, x1, x2, x3, x4v, x5, x6, x7);
        }
        float bias = 5.0f * (float(xsum2.x) + float(xsum2.y));
        acc0 += (float(s0.x) + float(s0.y) - bias) * sc0;
        acc1 += (float(s1.x) + float(s1.y) - bias) * sc1;
    }
    acc0 = warp_sum16(acc0);
    acc1 = warp_sum16(acc1);
    if (lane16 == 0u) {
        Y[r0] = acc0;
        if (r0 + 1 < n_out) Y[r0 + 1] = acc1;
    }
}

inline void q2_soa_unpack16_col72(uint w, half2 dv, half2 m5d, threadgroup half* col) {
    half2 p0 = fma(as_type<half2>(((w << 8) & 0x03000300u) | 0x44004400u), dv, m5d);
    half2 p1 = fma(as_type<half2>(((w << 6) & 0x03000300u) | 0x44004400u), dv, m5d);
    half2 p2 = fma(as_type<half2>(((w << 4) & 0x03000300u) | 0x44004400u), dv, m5d);
    half2 p3 = fma(as_type<half2>(((w << 2) & 0x03000300u) | 0x44004400u), dv, m5d);
    half2 p4 = fma(as_type<half2>((w & 0x03000300u) | 0x44004400u), dv, m5d);
    half2 p5 = fma(as_type<half2>(((w >> 2) & 0x03000300u) | 0x44004400u), dv, m5d);
    half2 p6 = fma(as_type<half2>(((w >> 4) & 0x03000300u) | 0x44004400u), dv, m5d);
    half2 p7 = fma(as_type<half2>(((w >> 6) & 0x03000300u) | 0x44004400u), dv, m5d);
    col[0 * 72] = p0.x; col[1 * 72] = p0.y;
    col[2 * 72] = p1.x; col[3 * 72] = p1.y;
    col[4 * 72] = p2.x; col[5 * 72] = p2.y;
    col[6 * 72] = p3.x; col[7 * 72] = p3.y;
    col[8 * 72] = p4.x; col[9 * 72] = p4.y;
    col[10 * 72] = p5.x; col[11 * 72] = p5.y;
    col[12 * 72] = p6.x; col[13 * 72] = p6.y;
    col[14 * 72] = p7.x; col[15 * 72] = p7.y;
}

kernel void mtl_gemm_q2_soa_simd32x64(
    const device uchar* W [[buffer(0)]],
    const device half* X [[buffer(1)]],
    device float* Y [[buffer(2)]],
    constant RadLlmQ2SoaParams& p [[buffer(3)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    int n0 = int(tgid.x) * 64;
    int m0 = int(tgid.y) * 32;
    if (n0 >= p.n || m0 >= p.B) return;
    int nt = min(32, p.B - m0);
    int nblk = p.k >> 6;
    ulong rbytes = q2_soa_row_bytes(nblk);
    threadgroup half smA[32][72];
    threadgroup half smB[64][72];
    uint sg_m = (sg >> 1) * 16u;
    uint sg_n = (sg & 1u) * 32u;
    simdgroup_float8x8 c00(0.0f), c01(0.0f), c02(0.0f), c03(0.0f);
    simdgroup_float8x8 c10(0.0f), c11(0.0f), c12(0.0f), c13(0.0f);
    int ar = int(tid >> 2);
    int aq = int(tid & 3u);
    int br = int(tid & 63u);
    int bh = int(tid >> 6);
    int gn_b = n0 + br;
    const device uchar* wrow = (gn_b < p.n) ? (W + ulong(gn_b) * rbytes) : nullptr;
    const device uint4* wq4 = wrow ? reinterpret_cast<const device uint4*>(wrow) : nullptr;
    const device half* wd = wrow ? reinterpret_cast<const device half*>(wrow + ulong(nblk) * 16ul) : nullptr;
    for (int b = 0; b < nblk; ++b) {
        {
            threadgroup half4* da = reinterpret_cast<threadgroup half4*>(&smA[ar][aq * 16]);
            if (ar < nt) {
                const device half4* sa = reinterpret_cast<const device half4*>(X + ulong(m0 + ar) * ulong(p.k) + ulong(b * 64 + aq * 16));
                da[0] = sa[0]; da[1] = sa[1]; da[2] = sa[2]; da[3] = sa[3];
            } else {
                da[0] = half4(0.0h); da[1] = half4(0.0h); da[2] = half4(0.0h); da[3] = half4(0.0h);
            }
        }
        {
            threadgroup half* col = &smB[bh * 32][br];
            if (wq4 != nullptr) {
                uint4 wv = wq4[b];
                half2 dv = half2(wd[b]);
                half2 m5d = half2(-5.0h) * dv;
                if (bh == 0) {
                    q2_soa_unpack16_col72(wv.x, dv, m5d, col);
                    q2_soa_unpack16_col72(wv.y, dv, m5d, col + 16 * 72);
                } else {
                    q2_soa_unpack16_col72(wv.z, dv, m5d, col);
                    q2_soa_unpack16_col72(wv.w, dv, m5d, col + 16 * 72);
                }
            } else {
                #pragma unroll
                for (int i = 0; i < 32; ++i) col[i * 72] = 0.0h;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        #pragma unroll
        for (int kk = 0; kk < 64; kk += 8) {
            simdgroup_half8x8 a0, a1, b0, b1, b2, b3;
            simdgroup_load(a0, &smA[sg_m][kk], 72);
            simdgroup_load(a1, &smA[sg_m + 8u][kk], 72);
            simdgroup_load(b0, &smB[kk][sg_n], 72);
            simdgroup_load(b1, &smB[kk][sg_n + 8u], 72);
            simdgroup_load(b2, &smB[kk][sg_n + 16u], 72);
            simdgroup_load(b3, &smB[kk][sg_n + 24u], 72);
            simdgroup_multiply_accumulate(c00, a0, b0, c00);
            simdgroup_multiply_accumulate(c01, a0, b1, c01);
            simdgroup_multiply_accumulate(c02, a0, b2, c02);
            simdgroup_multiply_accumulate(c03, a0, b3, c03);
            simdgroup_multiply_accumulate(c10, a1, b0, c10);
            simdgroup_multiply_accumulate(c11, a1, b1, c11);
            simdgroup_multiply_accumulate(c12, a1, b2, c12);
            simdgroup_multiply_accumulate(c13, a1, b3, c13);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    threadgroup float* smC = reinterpret_cast<threadgroup float*>(&smB[0][0]);
    simdgroup_store(c00, smC + sg_m * 64u + sg_n, 64);
    simdgroup_store(c01, smC + sg_m * 64u + sg_n + 8u, 64);
    simdgroup_store(c02, smC + sg_m * 64u + sg_n + 16u, 64);
    simdgroup_store(c03, smC + sg_m * 64u + sg_n + 24u, 64);
    simdgroup_store(c10, smC + (sg_m + 8u) * 64u + sg_n, 64);
    simdgroup_store(c11, smC + (sg_m + 8u) * 64u + sg_n + 8u, 64);
    simdgroup_store(c12, smC + (sg_m + 8u) * 64u + sg_n + 16u, 64);
    simdgroup_store(c13, smC + (sg_m + 8u) * 64u + sg_n + 24u, 64);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (int idx = int(tid); idx < nt * 64; idx += 128) {
        int m = idx >> 6;
        int n = idx & 63;
        if (n0 + n < p.n) Y[ulong(m0 + m) * ulong(p.n) + ulong(n0 + n)] = smC[m * 64 + n];
    }
}

kernel void mtl_gemm_q2_soa_simd64x64_k32(
    const device uchar* W [[buffer(0)]],
    const device half* X [[buffer(1)]],
    device float* Y [[buffer(2)]],
    constant RadLlmQ2SoaParams& p [[buffer(3)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    uint gx = uint((p.n + 63) >> 6);
    uint gy = uint((p.B + 63) >> 6);
    uint at = tgid.y * 8u + tgid.x;
    if (at >= gx * gy) return;
    uint grp_m = 8u;
    uint band_tiles = grp_m * gx;
    uint band = at / band_tiles;
    uint rem = at - band * band_tiles;
    uint m_start = band * grp_m;
    uint m_rows = min(grp_m, gy - m_start);
    uint tx = rem / m_rows;
    uint ty = m_start + (rem - tx * m_rows);
    int n0 = int(tx) * 64;
    int m0 = int(ty) * 64;
    if (n0 >= p.n || m0 >= p.B) return;
    int nt = min(64, p.B - m0);
    int nblk = p.k >> 6;
    ulong rbytes = q2_soa_row_bytes(nblk);
    threadgroup half smRaw[4608];
    threadgroup half* smA = smRaw;
    threadgroup half* smB = smRaw + 2304;
    uint sg_m = (sg >> 1) * 32u;
    uint sg_n = (sg & 1u) * 32u;
    simdgroup_float8x8 c00(0.0f), c01(0.0f), c02(0.0f), c03(0.0f);
    simdgroup_float8x8 c10(0.0f), c11(0.0f), c12(0.0f), c13(0.0f);
    simdgroup_float8x8 c20(0.0f), c21(0.0f), c22(0.0f), c23(0.0f);
    simdgroup_float8x8 c30(0.0f), c31(0.0f), c32(0.0f), c33(0.0f);
    int ar0 = int(tid >> 2);
    int aq = int(tid & 3u);
    int br = int(tid & 63u);
    int bq = int(tid >> 6);
    int gn_b = n0 + br;
    const device uchar* wrow = (gn_b < p.n) ? (W + ulong(gn_b) * rbytes) : nullptr;
    const device uint4* wq4 = wrow ? reinterpret_cast<const device uint4*>(wrow) : nullptr;
    const device half* wd = wrow ? reinterpret_cast<const device half*>(wrow + ulong(nblk) * 16ul) : nullptr;
    uint4 wblk_cur = (wq4 != nullptr && nblk > 0) ? wq4[0] : uint4(0u);
    half d_cur = (wd != nullptr && nblk > 0) ? wd[0] : half(0.0h);
    for (int b = 0; b < nblk; ++b) {
        uint4 wblk = wblk_cur;
        half2 dv = half2(d_cur);
        half2 m5d = half2(-5.0h) * dv;
        uint4 wblk_nxt = (wq4 != nullptr && b + 1 < nblk) ? wq4[b + 1] : uint4(0u);
        half d_nxt = (wd != nullptr && b + 1 < nblk) ? wd[b + 1] : half(0.0h);
        #pragma unroll
        for (int h = 0; h < 2; ++h) {
            {
                int col_k = b * 64 + h * 32 + aq * 8;
                threadgroup half4* da0 = reinterpret_cast<threadgroup half4*>(smA + ar0 * 36 + aq * 8);
                if (ar0 < nt) {
                    const device half4* sa = reinterpret_cast<const device half4*>(X + ulong(m0 + ar0) * ulong(p.k) + ulong(col_k));
                    da0[0] = sa[0]; da0[1] = sa[1];
                } else {
                    da0[0] = half4(0.0h); da0[1] = half4(0.0h);
                }
                threadgroup half4* da1 = reinterpret_cast<threadgroup half4*>(smA + (ar0 + 32) * 36 + aq * 8);
                if (ar0 + 32 < nt) {
                    const device half4* sa = reinterpret_cast<const device half4*>(X + ulong(m0 + ar0 + 32) * ulong(p.k) + ulong(col_k));
                    da1[0] = sa[0]; da1[1] = sa[1];
                } else {
                    da1[0] = half4(0.0h); da1[1] = half4(0.0h);
                }
            }
            {
                threadgroup half* col = smB + (bq * 16) * 72 + br;
                if (wq4 != nullptr) {
                    uint w = (h == 0) ? (bq == 0 ? wblk.x : wblk.y) : (bq == 0 ? wblk.z : wblk.w);
                    q2_soa_unpack16_col72(w, dv, m5d, col);
                } else {
                    #pragma unroll
                    for (int i = 0; i < 16; ++i) col[i * 72] = 0.0h;
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            #pragma unroll
            for (int kk = 0; kk < 32; kk += 8) {
                simdgroup_half8x8 a0, a1, a2, a3, b0, b1, b2, b3;
                simdgroup_load(a0, smA + sg_m * 36u + uint(kk), 36);
                simdgroup_load(a1, smA + (sg_m + 8u) * 36u + uint(kk), 36);
                simdgroup_load(a2, smA + (sg_m + 16u) * 36u + uint(kk), 36);
                simdgroup_load(a3, smA + (sg_m + 24u) * 36u + uint(kk), 36);
                simdgroup_load(b0, smB + uint(kk) * 72u + sg_n, 72);
                simdgroup_load(b1, smB + uint(kk) * 72u + sg_n + 8u, 72);
                simdgroup_load(b2, smB + uint(kk) * 72u + sg_n + 16u, 72);
                simdgroup_load(b3, smB + uint(kk) * 72u + sg_n + 24u, 72);
                simdgroup_multiply_accumulate(c00, a0, b0, c00);
                simdgroup_multiply_accumulate(c01, a0, b1, c01);
                simdgroup_multiply_accumulate(c02, a0, b2, c02);
                simdgroup_multiply_accumulate(c03, a0, b3, c03);
                simdgroup_multiply_accumulate(c10, a1, b0, c10);
                simdgroup_multiply_accumulate(c11, a1, b1, c11);
                simdgroup_multiply_accumulate(c12, a1, b2, c12);
                simdgroup_multiply_accumulate(c13, a1, b3, c13);
                simdgroup_multiply_accumulate(c20, a2, b0, c20);
                simdgroup_multiply_accumulate(c21, a2, b1, c21);
                simdgroup_multiply_accumulate(c22, a2, b2, c22);
                simdgroup_multiply_accumulate(c23, a2, b3, c23);
                simdgroup_multiply_accumulate(c30, a3, b0, c30);
                simdgroup_multiply_accumulate(c31, a3, b1, c31);
                simdgroup_multiply_accumulate(c32, a3, b2, c32);
                simdgroup_multiply_accumulate(c33, a3, b3, c33);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        wblk_cur = wblk_nxt;
        d_cur = d_nxt;
    }
    threadgroup float* smC = reinterpret_cast<threadgroup float*>(smRaw);
    if (sg_m == 0u) {
        simdgroup_store(c00, smC + 0u * 64u + sg_n, 64);
        simdgroup_store(c01, smC + 0u * 64u + sg_n + 8u, 64);
        simdgroup_store(c02, smC + 0u * 64u + sg_n + 16u, 64);
        simdgroup_store(c03, smC + 0u * 64u + sg_n + 24u, 64);
        simdgroup_store(c10, smC + 8u * 64u + sg_n, 64);
        simdgroup_store(c11, smC + 8u * 64u + sg_n + 8u, 64);
        simdgroup_store(c12, smC + 8u * 64u + sg_n + 16u, 64);
        simdgroup_store(c13, smC + 8u * 64u + sg_n + 24u, 64);
        simdgroup_store(c20, smC + 16u * 64u + sg_n, 64);
        simdgroup_store(c21, smC + 16u * 64u + sg_n + 8u, 64);
        simdgroup_store(c22, smC + 16u * 64u + sg_n + 16u, 64);
        simdgroup_store(c23, smC + 16u * 64u + sg_n + 24u, 64);
        simdgroup_store(c30, smC + 24u * 64u + sg_n, 64);
        simdgroup_store(c31, smC + 24u * 64u + sg_n + 8u, 64);
        simdgroup_store(c32, smC + 24u * 64u + sg_n + 16u, 64);
        simdgroup_store(c33, smC + 24u * 64u + sg_n + 24u, 64);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    int nt0 = min(32, nt);
    for (int idx = int(tid); idx < nt0 * 64; idx += 128) {
        int m = idx >> 6;
        int n = idx & 63;
        if (n0 + n < p.n) Y[ulong(m0 + m) * ulong(p.n) + ulong(n0 + n)] = smC[m * 64 + n];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg_m == 32u) {
        simdgroup_store(c00, smC + 0u * 64u + sg_n, 64);
        simdgroup_store(c01, smC + 0u * 64u + sg_n + 8u, 64);
        simdgroup_store(c02, smC + 0u * 64u + sg_n + 16u, 64);
        simdgroup_store(c03, smC + 0u * 64u + sg_n + 24u, 64);
        simdgroup_store(c10, smC + 8u * 64u + sg_n, 64);
        simdgroup_store(c11, smC + 8u * 64u + sg_n + 8u, 64);
        simdgroup_store(c12, smC + 8u * 64u + sg_n + 16u, 64);
        simdgroup_store(c13, smC + 8u * 64u + sg_n + 24u, 64);
        simdgroup_store(c20, smC + 16u * 64u + sg_n, 64);
        simdgroup_store(c21, smC + 16u * 64u + sg_n + 8u, 64);
        simdgroup_store(c22, smC + 16u * 64u + sg_n + 16u, 64);
        simdgroup_store(c23, smC + 16u * 64u + sg_n + 24u, 64);
        simdgroup_store(c30, smC + 24u * 64u + sg_n, 64);
        simdgroup_store(c31, smC + 24u * 64u + sg_n + 8u, 64);
        simdgroup_store(c32, smC + 24u * 64u + sg_n + 16u, 64);
        simdgroup_store(c33, smC + 24u * 64u + sg_n + 24u, 64);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (nt > 32) {
        int nt1 = nt - 32;
        for (int idx = int(tid); idx < nt1 * 64; idx += 128) {
            int m = idx >> 6;
            int n = idx & 63;
            if (n0 + n < p.n) Y[ulong(m0 + 32 + m) * ulong(p.n) + ulong(n0 + n)] = smC[m * 64 + n];
        }
    }
}

kernel void mtl_rad_llm_gqa_decode_d256_split_p1(
    const device float* q [[buffer(0)]],
    const device half* kc [[buffer(1)]],
    const device half* vc [[buffer(2)]],
    device float* part [[buffer(3)]],
    constant RadLlmGqaSplit256Params& p [[buffer(4)]],
    uint2 gid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    int h = int(gid.x);
    int sp = int(gid.y);
    if (h >= p.n_head || sp >= p.n_splits) return;
    int kh = h * p.n_head_kv / p.n_head;
    constexpr float kLog2E = 1.4426950408889634f;
    float scale = rsqrt(256.0f);
    int start = (p.swa_window > 0 && p.seq_len > p.swa_window) ? (p.seq_len - p.swa_window) : 0;
    int total = p.seq_len - start;
    int chunk = (total + p.n_splits - 1) / p.n_splits;
    int s0 = start + sp * chunk;
    int s1 = min(p.seq_len, s0 + chunk);
    float q_sc = (p.softcap > 0.0f) ? scale : (scale * kLog2E);
    const device float4* q4 = reinterpret_cast<const device float4*>(q + ulong(h) * 256ul);
    float4 qv0 = q4[lane] * q_sc;
    float4 qv1 = q4[32u + lane] * q_sc;
    float m_loc = -1e30f;
    float l_loc = 0.0f;
    float4 o0 = float4(0.0f);
    float4 o1 = float4(0.0f);
    const device half4* kc4 = reinterpret_cast<const device half4*>(kc);
    const device half4* vc4 = reinterpret_cast<const device half4*>(vc);
    for (int s = s0 + int(sg); s < s1; s += 4) {
        ulong off4 = (ulong(s) * ulong(p.n_head_kv) + ulong(kh)) * 64ul + ulong(lane);
        float d0 = dot(qv0, float4(kc4[off4])) + dot(qv1, float4(kc4[off4 + 32ul]));
        float dot_v = simd_sum(d0);
        if (p.softcap > 0.0f) dot_v = p.softcap * tanh(dot_v / p.softcap) * kLog2E;
        float m_new = fmax(m_loc, dot_v);
        float exp_old = exp2(m_loc - m_new);
        float exp_cur = exp2(dot_v - m_new);
        l_loc = fma(l_loc, exp_old, exp_cur);
        o0 = o0 * exp_old + float4(vc4[off4]) * exp_cur;
        o1 = o1 * exp_old + float4(vc4[off4 + 32ul]) * exp_cur;
        m_loc = m_new;
    }
    threadgroup float sm_m[4];
    threadgroup float sm_l[4];
    threadgroup float4 sm_o0[4 * 32];
    threadgroup float4 sm_o1[4 * 32];
    if (lane == 0u) { sm_m[sg] = m_loc; sm_l[sg] = l_loc; }
    sm_o0[sg * 32u + lane] = o0;
    sm_o1[sg * 32u + lane] = o1;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u) {
        float mg = fmax(fmax(sm_m[0], sm_m[1]), fmax(sm_m[2], sm_m[3]));
        float w0 = exp2(sm_m[0] - mg), w1 = exp2(sm_m[1] - mg), w2 = exp2(sm_m[2] - mg), w3 = exp2(sm_m[3] - mg);
        float lg = sm_l[0] * w0 + sm_l[1] * w1 + sm_l[2] * w2 + sm_l[3] * w3;
        float4 acc0 = sm_o0[lane] * w0 + sm_o0[32u + lane] * w1 + sm_o0[64u + lane] * w2 + sm_o0[96u + lane] * w3;
        float4 acc1 = sm_o1[lane] * w0 + sm_o1[32u + lane] * w1 + sm_o1[64u + lane] * w2 + sm_o1[96u + lane] * w3;
        ulong base = (ulong(h) * ulong(p.n_splits) + ulong(sp)) * 260ul;
        if (lane == 0u) { part[base] = mg; part[base + 1ul] = lg; }
        reinterpret_cast<device float4*>(part + base + 4ul)[lane] = acc0;
        reinterpret_cast<device float4*>(part + base + 4ul)[32u + lane] = acc1;
    }
}

kernel void mtl_rad_llm_gqa_decode_d256_split_p2(
    const device float* part [[buffer(0)]],
    device float* out [[buffer(1)]],
    constant RadLlmGqaSplit256Params& p [[buffer(2)]],
    uint gid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]])
{
    int h = int(gid);
    if (h >= p.n_head) return;
    float mg = -1e30f;
    for (int sp = 0; sp < p.n_splits; ++sp) {
        ulong base = (ulong(h) * ulong(p.n_splits) + ulong(sp)) * 260ul;
        mg = fmax(mg, part[base]);
    }
    float lg = 0.0f;
    float4 acc0 = float4(0.0f);
    float4 acc1 = float4(0.0f);
    for (int sp = 0; sp < p.n_splits; ++sp) {
        ulong base = (ulong(h) * ulong(p.n_splits) + ulong(sp)) * 260ul;
        float w = exp2(part[base] - mg);
        lg += part[base + 1ul] * w;
        const device float4* po = reinterpret_cast<const device float4*>(part + base + 4ul);
        acc0 += po[lane] * w;
        acc1 += po[32u + lane] * w;
    }
    float inv_l = lg > 0.0f ? (1.0f / lg) : 0.0f;
    device float4* o4 = reinterpret_cast<device float4*>(out + ulong(h) * 256ul);
    o4[lane] = acc0 * inv_l;
    o4[32u + lane] = acc1 * inv_l;
}

kernel void mtl_rad_llm_gqa_prefill_simd16_d256(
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
    float scale = rsqrt(256.0f);
    constexpr float kLog2E = 1.4426950408889634f;
    int max_end = p.pos0 + bt0 + nt;
    int min_start = (p.swa_window > 0 && p.pos0 + bt0 + 1 > p.swa_window) ? (p.pos0 + bt0 + 1 - p.swa_window) : 0;
    threadgroup half smQ[16][256];
    threadgroup half smKV[32][72];
    threadgroup half smP[16][32];
    threadgroup float smO[16][256];
    threadgroup float smM[16];
    threadgroup float smL[16];
    threadgroup float* smS = reinterpret_cast<threadgroup float*>(&smKV[0][0]);
    for (int idx = int(tid); idx < 16 * 64; idx += 128) {
        int m = idx >> 6;
        int d4 = idx & 63;
        threadgroup half4* dq = reinterpret_cast<threadgroup half4*>(&smQ[m][d4 * 4]);
        if (m < nt) {
            const device float4* sq = reinterpret_cast<const device float4*>(
                q + (ulong(bt0 + m) * ulong(p.n_head) + ulong(h)) * 256ul + ulong(d4 * 4));
            dq[0] = half4(sq[0]);
        } else {
            dq[0] = half4(0.0h);
        }
    }
    for (int idx = int(tid); idx < 16 * 256; idx += 128) smO[idx >> 8][idx & 255] = 0.0f;
    if (tid < 16u) { smM[tid] = -1e30f; smL[tid] = 0.0f; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint sg_m = (sg >> 1) * 8u;
    uint sg_n = (sg & 1u) * 16u;
    for (int kb0 = min_start; kb0 < max_end; kb0 += 32) {
        int nk = min(32, max_end - kb0);
        simdgroup_float8x8 s0(0.0f), s1(0.0f);
        for (int qd = 0; qd < 4; ++qd) {
            int d_off = qd * 64;
            for (int idx = int(tid); idx < 32 * 16; idx += 128) {
                int j = idx >> 4;
                int d4 = idx & 15;
                threadgroup half4* dk = reinterpret_cast<threadgroup half4*>(&smKV[j][d4 * 4]);
                if (j < nk) {
                    const device half4* sk = reinterpret_cast<const device half4*>(
                        kc + (ulong(kb0 + j) * ulong(p.n_head_kv) + ulong(kh)) * 256ul + ulong(d_off + d4 * 4));
                    dk[0] = sk[0];
                } else {
                    dk[0] = half4(0.0h);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            for (int kk = 0; kk < 64; kk += 8) {
                simdgroup_half8x8 qa, ka0, ka1;
                simdgroup_load(qa, &smQ[sg_m][d_off + kk], 256);
                simdgroup_load(ka0, &smKV[sg_n][kk], 72, ulong2(0), true);
                simdgroup_load(ka1, &smKV[sg_n + 8u][kk], 72, ulong2(0), true);
                simdgroup_multiply_accumulate(s0, qa, ka0, s0);
                simdgroup_multiply_accumulate(s1, qa, ka1, s1);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        simdgroup_store(s0, smS + sg_m * 32u + sg_n, 32);
        simdgroup_store(s1, smS + sg_m * 32u + sg_n + 8u, 32);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (int m = int(sg); m < nt; m += 4) {
            int qpos = p.pos0 + bt0 + m;
            int kpos = kb0 + int(lane);
            bool valid = (int(lane) < nk) && (kpos <= qpos);
            if (valid && p.swa_window > 0 && kpos <= qpos - p.swa_window) valid = false;
            if (valid && p.use_mask != 0 && kpos >= p.pos0 && kpos < p.pos0 + p.B) {
                if (d_mask[kpos - p.pos0] == 0) valid = false;
            }
            float sc = valid ? (smS[m * 32 + int(lane)] * scale) : -1e30f;
            if (valid && p.softcap > 0.0f) sc = p.softcap * tanh(sc / p.softcap);
            float sc_l2 = valid ? (sc * kLog2E) : -1e30f;
            float row_m = simd_max(sc_l2);
            float old_m = smM[m];
            float new_m = fmax(old_m, row_m);
            float alpha = (old_m > -1e20f) ? exp2(old_m - new_m) : 0.0f;
            float pv = valid ? exp2(sc_l2 - new_m) : 0.0f;
            float row_l = simd_sum(pv);
            smP[m][lane] = half(pv);
            if (lane == 0u) {
                smM[m] = new_m;
                smL[m] = smL[m] * alpha + row_l;
            }
            for (int d = int(lane); d < 256; d += 32) smO[m][d] *= alpha;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (int qd = 0; qd < 4; ++qd) {
            int d_off = qd * 64;
            for (int idx = int(tid); idx < 32 * 16; idx += 128) {
                int j = idx >> 4;
                int d4 = idx & 15;
                threadgroup half4* dv = reinterpret_cast<threadgroup half4*>(&smKV[j][d4 * 4]);
                if (j < nk) {
                    const device half4* sv = reinterpret_cast<const device half4*>(
                        vc + (ulong(kb0 + j) * ulong(p.n_head_kv) + ulong(kh)) * 256ul + ulong(d_off + d4 * 4));
                    dv[0] = sv[0];
                } else {
                    dv[0] = half4(0.0h);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            int d0 = int(sg) * 16;
            simdgroup_float8x8 o00, o01, o10, o11;
            simdgroup_load(o00, &smO[0][d_off + d0], 256);
            simdgroup_load(o01, &smO[0][d_off + d0 + 8], 256);
            simdgroup_load(o10, &smO[8][d_off + d0], 256);
            simdgroup_load(o11, &smO[8][d_off + d0 + 8], 256);
            for (int kk = 0; kk < 32; kk += 8) {
                simdgroup_half8x8 p0, p1, v0, v1;
                simdgroup_load(p0, &smP[0][kk], 32);
                simdgroup_load(p1, &smP[8][kk], 32);
                simdgroup_load(v0, &smKV[kk][d0], 72);
                simdgroup_load(v1, &smKV[kk][d0 + 8], 72);
                simdgroup_multiply_accumulate(o00, p0, v0, o00);
                simdgroup_multiply_accumulate(o01, p0, v1, o01);
                simdgroup_multiply_accumulate(o10, p1, v0, o10);
                simdgroup_multiply_accumulate(o11, p1, v1, o11);
            }
            simdgroup_store(o00, &smO[0][d_off + d0], 256);
            simdgroup_store(o01, &smO[0][d_off + d0 + 8], 256);
            simdgroup_store(o10, &smO[8][d_off + d0], 256);
            simdgroup_store(o11, &smO[8][d_off + d0 + 8], 256);
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
    for (int m = int(sg); m < nt; m += 4) {
        float inv_l = (smL[m] > 0.0f) ? (1.0f / smL[m]) : 0.0f;
        device float* oh = out + (ulong(bt0 + m) * ulong(p.n_head) + ulong(h)) * 256ul;
        for (int d = int(lane); d < 256; d += 32) oh[d] = smO[m][d] * inv_l;
    }
}

kernel void mtl_rad_llm_gdn_conv_silu_multi8(
    const device float* qkv [[buffer(0)]],
    const device float* conv_w [[buffer(1)]],
    device float* qkv_out [[buffer(2)]],
    device float* cs0 [[buffer(3)]],
    device float* cs1 [[buffer(4)]],
    device float* cs2 [[buffer(5)]],
    device float* cs3 [[buffer(6)]],
    device float* cs4 [[buffer(7)]],
    device float* cs5 [[buffer(8)]],
    device float* cs6 [[buffer(9)]],
    device float* cs7 [[buffer(10)]],
    constant RadLlmGdnConvParams& p [[buffer(11)]],
    uint2 gid [[thread_position_in_grid]])
{
    int c = int(gid.x);
    int u = int(gid.y);
    if (c >= p.conv_dim || u >= p.B) return;
    device float* conv_state = (u == 0) ? cs0 : (u == 1) ? cs1 : (u == 2) ? cs2 : (u == 3) ? cs3
                             : (u == 4) ? cs4 : (u == 5) ? cs5 : (u == 6) ? cs6 : cs7;
    int d_conv = p.d_conv;
    int hist = d_conv - 1;
    const device float* cw = conv_w + ulong(c) * ulong(d_conv);
    float s_val[8];
    float acc = 0.0f;
    for (int tap = 0; tap < hist; ++tap) {
        float v = conv_state[ulong(tap) * ulong(p.conv_dim) + ulong(c)];
        s_val[tap] = v;
        acc = fma(v, cw[tap], acc);
    }
    ulong u_off = ulong(u) * ulong(p.conv_dim) + ulong(c);
    float cur = qkv[u_off];
    acc = fma(cur, cw[hist], acc);
    qkv_out[u_off] = acc / (1.0f + exp(-acc));
    for (int tap = 0; tap < hist - 1; ++tap) {
        conv_state[ulong(tap) * ulong(p.conv_dim) + ulong(c)] = s_val[tap + 1];
    }
    if (hist > 0) {
        conv_state[ulong(hist - 1) * ulong(p.conv_dim) + ulong(c)] = cur;
    }
}

kernel void mtl_rad_llm_gdn_recur_multi8(
    const device float* qkv_conv [[buffer(0)]],
    const device float* alpha [[buffer(1)]],
    const device float* beta [[buffer(2)]],
    const device float* ssm_a [[buffer(3)]],
    const device float* ssm_dt [[buffer(4)]],
    device float* out [[buffer(5)]],
    device float* ss0 [[buffer(6)]],
    device float* ss1 [[buffer(7)]],
    device float* ss2 [[buffer(8)]],
    device float* ss3 [[buffer(9)]],
    device float* ss4 [[buffer(10)]],
    device float* ss5 [[buffer(11)]],
    device float* ss6 [[buffer(12)]],
    device float* ss7 [[buffer(13)]],
    constant RadLlmGdnRecurParams& p [[buffer(14)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    int hv = int(tgid.y);
    int u = int(tgid.z);
    int hd = p.head_dim;
    int r0 = (int(tgid.x) * 4 + int(sg)) * 8;
    if (hv >= p.n_v_heads || u >= p.B || r0 >= hd) return;
    device float* ssm_state = (u == 0) ? ss0 : (u == 1) ? ss1 : (u == 2) ? ss2 : (u == 3) ? ss3
                            : (u == 4) ? ss4 : (u == 5) ? ss5 : (u == 6) ? ss6 : ss7;
    int nk = (p.n_k_heads < 0) ? -p.n_k_heads : p.n_k_heads;
    int hk = (p.n_k_heads < 0) ? (hv / (p.n_v_heads / nk)) : (hv % nk);
    int q_dim = nk * hd;
    int v_dim = p.n_v_heads * hd;
    int conv_dim = q_dim * 2 + v_dim;
    float q_scale = rsqrt(float(hd));
    float aeps = fabs(p.eps);
    const device float* qt = qkv_conv + ulong(u) * ulong(conv_dim);
    float4 qv = reinterpret_cast<const device float4*>(qt + ulong(hk) * ulong(hd))[lane];
    float4 kv = reinterpret_cast<const device float4*>(qt + ulong(q_dim) + ulong(hk) * ulong(hd))[lane];
    const device float* vh = qt + ulong(q_dim * 2) + ulong(hv) * ulong(hd);
    float qq = simd_sum(dot(qv, qv));
    float kk = simd_sum(dot(kv, kv));
    qv *= rsqrt(qq + aeps) * q_scale;
    kv *= rsqrt(kk + aeps);
    float a_in = alpha[ulong(u) * ulong(p.n_v_heads) + ulong(hv)] + ssm_dt[hv];
    float sp = (a_in > 20.0f) ? a_in : log(1.0f + exp(a_in));
    float decay = exp(ssm_a[hv] * sp);
    float bv = 1.0f / (1.0f + exp(-beta[ulong(u) * ulong(p.n_v_heads) + ulong(hv)]));
    ulong st_hv = ulong(hv) * ulong(hd);
    float yv[8];
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        int ri = min(r0 + i, hd - 1);
        device float4* sp_r = reinterpret_cast<device float4*>(ssm_state + (st_hv + ulong(ri)) * ulong(hd));
        float4 sr = sp_r[lane] * decay;
        float km = simd_sum(dot(sr, kv));
        sr = fma(kv, float4((vh[ri] - km) * bv), sr);
        yv[i] = simd_sum(dot(sr, qv));
        if (r0 + i < hd) sp_r[lane] = sr;
    }
    if (lane == 0u) {
        device float* ot = out + (ulong(u) * ulong(p.n_v_heads) + ulong(hv)) * ulong(hd);
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            if (r0 + i < hd) ot[r0 + i] = yv[i];
        }
    }
}

struct MtpFuseNormParams {
    int n_embd;
    int hc_mult;
    int b;
    int grouped_hnorm;
    float eps;
    float norm_offset;
};

struct MtpFuseFcParams {
    int n_embd;
    int hc_mult;
    int b;
    int nblk;
};

inline void mtl_opt_store_q8_1_sg(device q8_1_blk* dst, float val, uint lane) {
    float amax = simd_max(fabs(val));
    float d = amax / 127.0f;
    float id = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
    int qi = clamp(int(rint(val * id)), -127, 127);
    int sum = simd_sum(qi);
    int q0 = simd_shuffle_down(qi, 1u);
    int q1 = simd_shuffle_down(qi, 2u);
    int q2 = simd_shuffle_down(qi, 3u);
    if ((lane & 3u) == 0u) {
        dst->q[lane >> 2] = char4(char(qi), char(q0), char(q1), char(q2));
    }
    if (lane == 0u) {
        dst->d = d;
        dst->s = sum;
    }
}

kernel void mtl_llm_mtp_dual_norm_q8(
    const device float* emb [[buffer(0)]],
    const device float* hid [[buffer(1)]],
    const device float* norm_emb_w [[buffer(2)]],
    const device float* norm_hid_w [[buffer(3)]],
    device q8_1_blk* xq_emb [[buffer(4)]],
    device q8_1_blk* xq_hid [[buffer(5)]],
    constant MtpFuseNormParams& p [[buffer(6)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    int which = int(tgid.x);
    int t = int(tgid.y);
    if (t >= p.b) return;
    int n_embd = p.n_embd;
    int nblk = n_embd >> 5;
    threadgroup float sm[8];
    if (which == 0) {
        const device float* xr = emb + ulong(t) * ulong(n_embd);
        device q8_1_blk* dq = xq_emb + ulong(t) * ulong(nblk);
        float ss = 0.0f;
        for (int i = int(tid); i < n_embd; i += 256) {
            float v = xr[i];
            ss = fma(v, v, ss);
        }
        ss = simd_sum(ss);
        if (lane == 0u) sm[sg] = ss;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float tot = 0.0f;
        if (sg == 0u) {
            float v = (lane < 8u) ? sm[lane] : 0.0f;
            tot = simd_sum(v);
            if (lane == 0u) sm[0] = rsqrt(tot / float(n_embd) + p.eps);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float inv = sm[0];
        for (int bi = int(sg); bi < nblk; bi += 8) {
            int i = bi * 32 + int(lane);
            float val = xr[i] * inv * (norm_emb_w[i] + p.norm_offset);
            mtl_opt_store_q8_1_sg(dq + bi, val, lane);
        }
        return;
    }
    int hid_dim = p.hc_mult * n_embd;
    const device float* hr = hid + ulong(t) * ulong(hid_dim);
    device q8_1_blk* dqh = xq_hid + ulong(t) * ulong(p.hc_mult * nblk);
    if (p.grouped_hnorm == 0) {
        float ss = 0.0f;
        for (int i = int(tid); i < hid_dim; i += 256) {
            float v = hr[i];
            ss = fma(v, v, ss);
        }
        ss = simd_sum(ss);
        if (lane == 0u) sm[sg] = ss;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg == 0u) {
            float v = (lane < 8u) ? sm[lane] : 0.0f;
            float tot = simd_sum(v);
            if (lane == 0u) sm[0] = rsqrt(tot / float(hid_dim) + p.eps);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float inv = sm[0];
        int total_blk = p.hc_mult * nblk;
        for (int bi = int(sg); bi < total_blk; bi += 8) {
            int i = bi * 32 + int(lane);
            float val = hr[i] * inv * norm_hid_w[i];
            mtl_opt_store_q8_1_sg(dqh + bi, val, lane);
        }
    } else {
        for (int m = 0; m < p.hc_mult; ++m) {
            const device float* hrm = hr + ulong(m) * ulong(n_embd);
            const device float* wm = norm_hid_w + ulong(m) * ulong(n_embd);
            device q8_1_blk* dqm = dqh + ulong(m) * ulong(nblk);
            float ss = 0.0f;
            for (int i = int(tid); i < n_embd; i += 256) {
                float v = hrm[i];
                ss = fma(v, v, ss);
            }
            ss = simd_sum(ss);
            if (lane == 0u) sm[sg] = ss;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (sg == 0u) {
                float v = (lane < 8u) ? sm[lane] : 0.0f;
                float tot = simd_sum(v);
                if (lane == 0u) sm[0] = rsqrt(tot / float(n_embd) + p.eps);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            float inv = sm[0];
            for (int bi = int(sg); bi < nblk; bi += 8) {
                int i = bi * 32 + int(lane);
                float val = hrm[i] * inv * wm[i];
                mtl_opt_store_q8_1_sg(dqm + bi, val, lane);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
}

kernel void mtl_llm_mtp_fused_fc_hc_inject_q4_tp(
    const device uchar* w_fe [[buffer(0)]],
    const device uchar* w_fh [[buffer(1)]],
    const device q8_1_blk* xq_emb [[buffer(2)]],
    const device q8_1_blk* xq_hid [[buffer(3)]],
    device float* streams_out [[buffer(4)]],
    constant MtpFuseFcParams& p [[buffer(5)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    int n_tile = int(tgid.x);
    int t = int(tgid.y);
    int row_base = n_tile * 32;
    if (row_base >= p.n_embd || t >= p.b) return;
    int nblk = p.nblk;
    ulong tile_bytes = ulong(nblk) * 576ul;
    const device uchar* te = w_fe + ulong(n_tile) * tile_bytes;
    const device uchar* th = w_fh + ulong(n_tile) * tile_bytes;
    const device q8_1_blk* xe = xq_emb + ulong(t) * ulong(nblk);
    const device q8_1_blk* xh0 = xq_hid + ulong(t * 4 + 0) * ulong(nblk);
    const device q8_1_blk* xh1 = xq_hid + ulong(t * 4 + 1) * ulong(nblk);
    const device q8_1_blk* xh2 = xq_hid + ulong(t * 4 + 2) * ulong(nblk);
    const device q8_1_blk* xh3 = xq_hid + ulong(t * 4 + 3) * ulong(nblk);
    uint wid = tid >> 5;
    uint lane = tid & 31u;
    int cx = int((lane & 1u) | ((lane >> 2u) & 2u));
    int cy = int(((lane >> 1u) & 3u) | ((lane >> 2u) & 4u));
    float ae[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float ah0[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float ah1[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float ah2[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float ah3[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    int chunk = (nblk + 3) >> 2;
    int b0 = int(wid) * chunk;
    int b1 = min(nblk, b0 + chunk);
    for (int bi = b0; bi < b1; ++bi) {
        const device uchar* bpe = te + ulong(bi) * 576ul;
        uint4 wve = reinterpret_cast<const device uint4*>(bpe)[lane];
        half4 dwe = reinterpret_cast<const device half4*>(bpe + 512ul)[cy];
        const device q8_1_blk& xbe = xe[bi];
        half4 eqlo = half4(xbe.q[cx]);
        half4 eqhi = half4(xbe.q[4 + cx]);
        half2 eh2 = (eqlo.xy + eqlo.zw) + (eqhi.xy + eqhi.zw);
        half emq8 = half(-8.0h) * (eh2.x + eh2.y);
        float exd = xbe.d;
        uint we[4] = {wve.x, wve.y, wve.z, wve.w};
        float de[4] = {float(dwe.x) * exd, float(dwe.y) * exd, float(dwe.z) * exd, float(dwe.w) * exd};
        #pragma unroll
        for (int q = 0; q < 4; ++q) {
            half4 pr = fma(half4(as_type<uchar4>(we[q] & 0x0f0f0f0fu)), eqlo, half4(as_type<uchar4>((we[q] >> 4) & 0x0f0f0f0fu)) * eqhi);
            half2 p2 = pr.xy + pr.zw;
            ae[q] = fma(de[q], float((p2.x + p2.y) + emq8), ae[q]);
        }
        const device uchar* bph = th + ulong(bi) * 576ul;
        uint4 wvh = reinterpret_cast<const device uint4*>(bph)[lane];
        half4 dwh = reinterpret_cast<const device half4*>(bph + 512ul)[cy];
        uint wh[4] = {wvh.x, wvh.y, wvh.z, wvh.w};
        float dh_w[4] = {float(dwh.x), float(dwh.y), float(dwh.z), float(dwh.w)};

        const device q8_1_blk& b_0 = xh0[bi];
        half4 h0lo = half4(b_0.q[cx]), h0hi = half4(b_0.q[4 + cx]);
        half2 s0 = (h0lo.xy + h0lo.zw) + (h0hi.xy + h0hi.zw);
        half m0 = half(-8.0h) * (s0.x + s0.y);
        float d_0 = b_0.d;

        const device q8_1_blk& b_1 = xh1[bi];
        half4 h1lo = half4(b_1.q[cx]), h1hi = half4(b_1.q[4 + cx]);
        half2 s1 = (h1lo.xy + h1lo.zw) + (h1hi.xy + h1hi.zw);
        half m1 = half(-8.0h) * (s1.x + s1.y);
        float d_1 = b_1.d;

        const device q8_1_blk& b_2 = xh2[bi];
        half4 h2lo = half4(b_2.q[cx]), h2hi = half4(b_2.q[4 + cx]);
        half2 s2 = (h2lo.xy + h2lo.zw) + (h2hi.xy + h2hi.zw);
        half m2 = half(-8.0h) * (s2.x + s2.y);
        float d_2 = b_2.d;

        const device q8_1_blk& b_3 = xh3[bi];
        half4 h3lo = half4(b_3.q[cx]), h3hi = half4(b_3.q[4 + cx]);
        half2 s3 = (h3lo.xy + h3lo.zw) + (h3hi.xy + h3hi.zw);
        half m3 = half(-8.0h) * (s3.x + s3.y);
        float d_3 = b_3.d;

        #pragma unroll
        for (int q = 0; q < 4; ++q) {
            half4 wlo = half4(as_type<uchar4>(wh[q] & 0x0f0f0f0fu));
            half4 whi = half4(as_type<uchar4>((wh[q] >> 4) & 0x0f0f0f0fu));
            float dwq = dh_w[q];
            half4 p0 = fma(wlo, h0lo, whi * h0hi); half2 q0 = p0.xy + p0.zw; ah0[q] = fma(dwq * d_0, float((q0.x + q0.y) + m0), ah0[q]);
            half4 p1 = fma(wlo, h1lo, whi * h1hi); half2 q1 = p1.xy + p1.zw; ah1[q] = fma(dwq * d_1, float((q1.x + q1.y) + m1), ah1[q]);
            half4 p2 = fma(wlo, h2lo, whi * h2hi); half2 q2 = p2.xy + p2.zw; ah2[q] = fma(dwq * d_2, float((q2.x + q2.y) + m2), ah2[q]);
            half4 p3 = fma(wlo, h3lo, whi * h3hi); half2 q3 = p3.xy + p3.zw; ah3[q] = fma(dwq * d_3, float((q3.x + q3.y) + m3), ah3[q]);
        }
    }
    #pragma unroll
    for (int q = 0; q < 4; ++q) {
        ae[q] += simd_shuffle_xor(ae[q], 1u); ae[q] += simd_shuffle_xor(ae[q], 8u);
        ah0[q] += simd_shuffle_xor(ah0[q], 1u); ah0[q] += simd_shuffle_xor(ah0[q], 8u);
        ah1[q] += simd_shuffle_xor(ah1[q], 1u); ah1[q] += simd_shuffle_xor(ah1[q], 8u);
        ah2[q] += simd_shuffle_xor(ah2[q], 1u); ah2[q] += simd_shuffle_xor(ah2[q], 8u);
        ah3[q] += simd_shuffle_xor(ah3[q], 1u); ah3[q] += simd_shuffle_xor(ah3[q], 8u);
    }
    threadgroup float sm_e[4][32];
    threadgroup float sm_h[4][4][32];
    if (cx == 0) {
        for (int q = 0; q < 4; ++q) {
            int r_in = cy + q * 8;
            sm_e[wid][r_in] = ae[q];
            sm_h[0][wid][r_in] = ah0[q];
            sm_h[1][wid][r_in] = ah1[q];
            sm_h[2][wid][r_in] = ah2[q];
            sm_h[3][wid][r_in] = ah3[q];
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    int r = row_base + int(lane);
    if (r < p.n_embd) {
        float pe = (sm_e[0][lane] + sm_e[1][lane]) + (sm_e[2][lane] + sm_e[3][lane]);
        float hm = (sm_h[wid][0][lane] + sm_h[wid][1][lane]) + (sm_h[wid][2][lane] + sm_h[wid][3][lane]);
        streams_out[(ulong(t) * 4ul + ulong(wid)) * ulong(p.n_embd) + ulong(r)] = pe + hm;
    }
}

kernel void mtl_llm_mtp_fused_fc_hc_inject_q4_soa(
    const device uchar* w_fe [[buffer(0)]],
    const device uchar* w_fh [[buffer(1)]],
    const device q8_1_blk* xq_emb [[buffer(2)]],
    const device q8_1_blk* xq_hid [[buffer(3)]],
    device float* streams_out [[buffer(4)]],
    constant MtpFuseFcParams& p [[buffer(5)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    uint wid = tid >> 5;
    uint lane = tid & 31u;
    int r = int(tgid.x) * 8 + int(wid);
    int t = int(tgid.y);
    if (r >= p.n_embd || t >= p.b) return;
    int nblk = p.nblk;
    ulong rb = q4_soa_row_bytes(nblk);
    const device uchar* re = w_fe + ulong(r) * rb;
    const device uchar* rh = w_fh + ulong(r) * rb;
    const device uint4* qe = reinterpret_cast<const device uint4*>(re);
    const device half* de = reinterpret_cast<const device half*>(re + ulong(nblk) * 16ul);
    const device uint4* qh = reinterpret_cast<const device uint4*>(rh);
    const device half* dh = reinterpret_cast<const device half*>(rh + ulong(nblk) * 16ul);
    const device q8_1_blk* xe = xq_emb + ulong(t) * ulong(nblk);
    const device q8_1_blk* xh0 = xq_hid + ulong(t * 4 + 0) * ulong(nblk);
    const device q8_1_blk* xh1 = xq_hid + ulong(t * 4 + 1) * ulong(nblk);
    const device q8_1_blk* xh2 = xq_hid + ulong(t * 4 + 2) * ulong(nblk);
    const device q8_1_blk* xh3 = xq_hid + ulong(t * 4 + 3) * ulong(nblk);
    float ae = 0.0f, a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    for (int bi = int(lane); bi < nblk; bi += 32) {
        q8_1_blk xbe = xe[bi];
        ae += dot_q4_soa_q8_1_blk(qe[bi], float(de[bi]), xbe);
        uint4 wv = qh[bi];
        float dw = float(dh[bi]);
        q8_1_blk xb0 = xh0[bi];
        q8_1_blk xb1 = xh1[bi];
        q8_1_blk xb2 = xh2[bi];
        q8_1_blk xb3 = xh3[bi];
        a0 += dot_q4_soa_q8_1_blk(wv, dw, xb0);
        a1 += dot_q4_soa_q8_1_blk(wv, dw, xb1);
        a2 += dot_q4_soa_q8_1_blk(wv, dw, xb2);
        a3 += dot_q4_soa_q8_1_blk(wv, dw, xb3);
    }
    float pe = simd_sum(ae);
    float h0 = simd_sum(a0);
    float h1 = simd_sum(a1);
    float h2 = simd_sum(a2);
    float h3 = simd_sum(a3);
    if (lane == 0u) {
        ulong base = ulong(t) * 4ul * ulong(p.n_embd) + ulong(r);
        streams_out[base + 0ul * ulong(p.n_embd)] = pe + h0;
        streams_out[base + 1ul * ulong(p.n_embd)] = pe + h1;
        streams_out[base + 2ul * ulong(p.n_embd)] = pe + h2;
        streams_out[base + 3ul * ulong(p.n_embd)] = pe + h3;
    }
}

inline float mtl_opt_dot_q8_raw_q8_1(const device uchar* bp, thread const q8_1_blk& xb) {
    ushort dh_bits = ushort(bp[0]) | (ushort(bp[1]) << 8);
    float dw = float(as_type<half>(dh_bits));
    float s = 0.0f;
    const device uchar* qp = bp + 2;
    #pragma unroll
    for (int g = 0; g < 8; ++g) {
        char4 w4 = char4(char(qp[g * 4 + 0]), char(qp[g * 4 + 1]), char(qp[g * 4 + 2]), char(qp[g * 4 + 3]));
        s += dot(float4(w4), float4(xb.q[g]));
    }
    return dw * xb.d * s;
}

kernel void mtl_llm_mtp_fused_fc_hc_inject_q8(
    const device uchar* w_fe [[buffer(0)]],
    const device uchar* w_fh [[buffer(1)]],
    const device q8_1_blk* xq_emb [[buffer(2)]],
    const device q8_1_blk* xq_hid [[buffer(3)]],
    device float* streams_out [[buffer(4)]],
    constant MtpFuseFcParams& p [[buffer(5)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    uint wid = tid >> 5;
    uint lane = tid & 31u;
    int r = int(tgid.x) * 8 + int(wid);
    int t = int(tgid.y);
    if (r >= p.n_embd || t >= p.b) return;
    int nblk = p.nblk;
    ulong rb = ulong(nblk) * 34ul;
    const device uchar* re = w_fe + ulong(r) * rb;
    const device uchar* rh = w_fh + ulong(r) * rb;
    const device q8_1_blk* xe = xq_emb + ulong(t) * ulong(nblk);
    const device q8_1_blk* xh0 = xq_hid + ulong(t * 4 + 0) * ulong(nblk);
    const device q8_1_blk* xh1 = xq_hid + ulong(t * 4 + 1) * ulong(nblk);
    const device q8_1_blk* xh2 = xq_hid + ulong(t * 4 + 2) * ulong(nblk);
    const device q8_1_blk* xh3 = xq_hid + ulong(t * 4 + 3) * ulong(nblk);
    float ae = 0.0f, a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    for (int bi = int(lane); bi < nblk; bi += 32) {
        q8_1_blk xbe = xe[bi];
        ae += mtl_opt_dot_q8_raw_q8_1(re + ulong(bi) * 34ul, xbe);
        const device uchar* bh = rh + ulong(bi) * 34ul;
        q8_1_blk xb0 = xh0[bi];
        q8_1_blk xb1 = xh1[bi];
        q8_1_blk xb2 = xh2[bi];
        q8_1_blk xb3 = xh3[bi];
        a0 += mtl_opt_dot_q8_raw_q8_1(bh, xb0);
        a1 += mtl_opt_dot_q8_raw_q8_1(bh, xb1);
        a2 += mtl_opt_dot_q8_raw_q8_1(bh, xb2);
        a3 += mtl_opt_dot_q8_raw_q8_1(bh, xb3);
    }
    float pe = simd_sum(ae);
    float h0 = simd_sum(a0);
    float h1 = simd_sum(a1);
    float h2 = simd_sum(a2);
    float h3 = simd_sum(a3);
    if (lane == 0u) {
        ulong base = ulong(t) * 4ul * ulong(p.n_embd) + ulong(r);
        streams_out[base + 0ul * ulong(p.n_embd)] = pe + h0;
        streams_out[base + 1ul * ulong(p.n_embd)] = pe + h1;
        streams_out[base + 2ul * ulong(p.n_embd)] = pe + h2;
        streams_out[base + 3ul * ulong(p.n_embd)] = pe + h3;
    }
}

kernel void mtl_rad_llm_gdn_norm_gate_to_f16(
    const device float* out_in [[buffer(0)]],
    const device float* z [[buffer(1)]],
    const device float* ssm_norm [[buffer(2)]],
    device half* out_f16 [[buffer(3)]],
    constant RadLlmGdnRecurParams& p [[buffer(4)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]]
) {
    int hv = int(tgid.x);
    int t = int(tgid.y);
    if (hv >= p.n_v_heads || t >= p.B) return;
    ulong base = (ulong(t) * ulong(p.n_v_heads) + ulong(hv)) * ulong(p.head_dim);
    const device float4* i4 = reinterpret_cast<const device float4*>(out_in + base);
    const device float4* z4 = reinterpret_cast<const device float4*>(z + base);
    const device float4* w4 = reinterpret_cast<const device float4*>(ssm_norm);
    device half4* o4 = reinterpret_cast<device half4*>(out_f16 + base);
    float4 yv = i4[lane];
    float ss = simd_sum(dot(yv, yv));
    float inv = rsqrt(ss / float(p.head_dim) + fabs(p.eps));
    float4 zv = z4[lane];
    float4 num = (p.eps < 0.0f) ? float4(1.0f) : zv;
    float4 sz = num / (float4(1.0f) + exp(-zv));
    o4[lane] = half4(yv * inv * w4[lane] * sz);
}

struct MtlGdnCommitConvQkParams {
    int conv_dim;
    int qk_dim;
};

kernel void mtl_llm_gdn_commit_conv_qk(
    const device float* prev_qkv_raw [[buffer(0)]],
    const device int* d_prev_offs [[buffer(1)]],
    const device int* d_prev_accs [[buffer(2)]],
    device float* conv_state [[buffer(3)]],
    constant MtlGdnCommitConvQkParams& p [[buffer(4)]],
    uint gid [[thread_position_in_grid]]
) {
    int c = int(gid);
    if (c >= p.qk_dim) return;
    int p_acc = d_prev_accs[0];
    if (p_acc <= 0) return;
    ulong cd = ulong(p.conv_dim);
    ulong cu = ulong(c);
    float h0 = conv_state[cu];
    float h1 = conv_state[cd + cu];
    float h2 = conv_state[cd * 2ul + cu];
    const device float* pqr = prev_qkv_raw + ulong(d_prev_offs[0]) * cd;
    for (int t = 0; t < p_acc; ++t) {
        float x = pqr[ulong(t) * cd + cu];
        h0 = h1; h1 = h2; h2 = x;
    }
    conv_state[cu] = h0;
    conv_state[cd + cu] = h1;
    conv_state[cd * 2ul + cu] = h2;
}

struct MtlQwen4L0TableParams {
    int n_qkv;
    int n_z;
    int n_a;
    int n_b;
    int hc_mult;
    int stride;
    int row_off;
    int b_cnt;
};

kernel void mtl_qwen4_l0_pack_f16(
    const device float* qkv [[buffer(0)]],
    const device float* z [[buffer(1)]],
    const device float* alpha [[buffer(2)]],
    const device float* beta [[buffer(3)]],
    const device float* ig [[buffer(4)]],
    device half* table [[buffer(5)]],
    constant MtlQwen4L0TableParams& p [[buffer(6)]],
    uint2 gid [[thread_position_in_grid]]
) {
    int col = int(gid.x);
    int t = int(gid.y);
    if (col >= p.stride || t >= p.b_cnt) return;
    float v;
    int o1 = p.n_qkv;
    int o2 = o1 + p.n_z;
    int o3 = o2 + p.n_a;
    int o4 = o3 + p.n_b;
    if (col < o1) {
        v = qkv[ulong(t) * ulong(p.n_qkv) + ulong(col)];
    } else if (col < o2) {
        v = z[ulong(t) * ulong(p.n_z) + ulong(col - o1)];
    } else if (col < o3) {
        v = alpha[ulong(t) * ulong(p.n_a) + ulong(col - o2)];
    } else if (col < o4) {
        v = beta[ulong(t) * ulong(p.n_b) + ulong(col - o3)];
    } else {
        v = ig[ulong(t) * ulong(p.hc_mult) + ulong(col - o4)];
    }
    table[ulong(p.row_off + t) * ulong(p.stride) + ulong(col)] = half(v);
}

kernel void mtl_qwen4_l0_gather_f16(
    const device half* table [[buffer(0)]],
    const device int* toks [[buffer(1)]],
    device float* qkv [[buffer(2)]],
    device float* z [[buffer(3)]],
    device float* alpha [[buffer(4)]],
    device float* beta [[buffer(5)]],
    device float* ig [[buffer(6)]],
    constant MtlQwen4L0TableParams& p [[buffer(7)]],
    uint2 gid [[thread_position_in_grid]]
) {
    int col = int(gid.x);
    int t = int(gid.y);
    if (col >= p.stride || t >= p.b_cnt) return;
    int tid = toks[t];
    float v = float(table[ulong(tid) * ulong(p.stride) + ulong(col)]);
    int o1 = p.n_qkv;
    int o2 = o1 + p.n_z;
    int o3 = o2 + p.n_a;
    int o4 = o3 + p.n_b;
    if (col < o1) {
        qkv[ulong(t) * ulong(p.n_qkv) + ulong(col)] = v;
    } else if (col < o2) {
        z[ulong(t) * ulong(p.n_z) + ulong(col - o1)] = v;
    } else if (col < o3) {
        alpha[ulong(t) * ulong(p.n_a) + ulong(col - o2)] = v;
    } else if (col < o4) {
        beta[ulong(t) * ulong(p.n_b) + ulong(col - o3)] = v;
    } else {
        ig[ulong(t) * ulong(p.hc_mult) + ulong(col - o4)] = v;
    }
}

struct MtlGdnFusedB16Params {
    int off;
    int len;
    int conv_dim;
    int n_k_heads;
    int n_v_heads;
    int has_prev;
    int state_f16;
    float eps;
};

kernel void mtl_llm_gdn_fused_conv_recur_b16_128(
    const device float* prev_qkv_raw [[buffer(0)]],
    const device float* prev_qkv_conv [[buffer(1)]],
    const device float* prev_alpha [[buffer(2)]],
    const device float* prev_beta [[buffer(3)]],
    const device int* d_prev_offs [[buffer(4)]],
    const device int* d_prev_accs [[buffer(5)]],
    const device float* qkv_raw [[buffer(6)]],
    const device float* conv_w [[buffer(7)]],
    device float* qkv_conv [[buffer(8)]],
    const device float* z [[buffer(9)]],
    const device float* alpha [[buffer(10)]],
    const device float* beta [[buffer(11)]],
    const device float* ssm_a [[buffer(12)]],
    const device float* ssm_dt [[buffer(13)]],
    const device float* ssm_norm [[buffer(14)]],
    device float* conv_state [[buffer(15)]],
    device float* ssm_state [[buffer(16)]],
    device float* out [[buffer(17)]],
    constant MtlGdnFusedB16Params& p [[buffer(18)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    int hv = int(tgid);
    if (hv >= p.n_v_heads) return;
    int ku = p.len;
    if (ku <= 0 || ku > 16) return;
    uint sg = tid >> 5;
    uint lane = tid & 31u;
    int row0 = int(sg) * 8;
    int nk = (p.n_k_heads < 0) ? -p.n_k_heads : p.n_k_heads;
    int grp = p.n_v_heads / nk;
    int hk = (p.n_k_heads < 0) ? (hv / grp) : (hv % nk);
    bool owns_qk = (p.n_k_heads < 0) ? ((hv % grp) == 0) : (hv < nk);
    int q_dim = nk * 128;
    int v_dim = p.n_v_heads * 128;
    int conv_dim = p.conv_dim;
    ulong cd_ul = ulong(conv_dim);
    float aeps = fabs(p.eps);
    float sa = ssm_a[hv];
    float dt_b = ssm_dt[hv];
    int use_sig = (p.eps < 0.0f) ? 1 : 0;
    ulong h_off = ulong(hv) * 16384ul;

    threadgroup float4 sm_q[16][32];
    threadgroup float4 sm_k[16][32];
    threadgroup float sm_vy[16][128];
    threadgroup float sm_sc[16][2];

    float4 wv_norm = reinterpret_cast<const device float4*>(ssm_norm)[lane];
    float4 sr[8];
    if (p.has_prev == -2) {
        for (int i = 0; i < 8; ++i) sr[i] = float4(0.0f);
    } else if ((p.state_f16 & 1) != 0) {
        const device half* sh_base = reinterpret_cast<const device half*>(ssm_state);
        for (int i = 0; i < 8; ++i) {
            sr[i] = float4(reinterpret_cast<const device half4*>(sh_base + h_off + ulong(row0 + i) * 128ul)[lane]);
        }
    } else {
        for (int i = 0; i < 8; ++i) {
            sr[i] = reinterpret_cast<const device float4*>(ssm_state + h_off + ulong(row0 + i) * 128ul)[lane];
        }
    }

    int p_acc = (p.has_prev > 0) ? d_prev_accs[0] : 0;
    int p_off = (p_acc > 0) ? d_prev_offs[0] : 0;
    if (p_acc > 0 && (p.has_prev & 1) != 0) {
        const device float* pqkv = prev_qkv_conv + ulong(p_off) * cd_ul;
        const device float* pa_u = prev_alpha + ulong(p_off) * ulong(p.n_v_heads);
        const device float* pb_u = prev_beta + ulong(p_off) * ulong(p.n_v_heads);
        for (int p0 = 0; p0 < p_acc; p0 += 16) {
            int pblk = min(16, p_acc - p0);
            if (int(sg) < pblk) {
                int t = p0 + int(sg);
                const device float* qt = pqkv + ulong(t) * cd_ul;
                float4 kv = reinterpret_cast<const device float4*>(qt + ulong(q_dim) + ulong(hk) * 128ul)[lane];
                float inv_k = rsqrt(simd_sum(dot(kv, kv)) + aeps);
                sm_k[sg][lane] = kv * inv_k;
                if (lane == 0u) {
                    float a_in = pa_u[ulong(t) * ulong(p.n_v_heads) + ulong(hv)] + dt_b;
                    float sp = (a_in > 20.0f) ? a_in : log(1.0f + exp(a_in));
                    sm_sc[sg][0] = exp(sa * sp);
                    sm_sc[sg][1] = 1.0f / (1.0f + exp(-pb_u[ulong(t) * ulong(p.n_v_heads) + ulong(hv)]));
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            for (int j = 0; j < pblk; ++j) {
                const device float* qt = pqkv + ulong(p0 + j) * cd_ul;
                float4 kv = sm_k[j][lane];
                float decay = sm_sc[j][0], bv = sm_sc[j][1];
                const device float* vh = qt + ulong(q_dim * 2) + ulong(hv) * 128ul + ulong(row0);
                float4 vh0 = reinterpret_cast<const device float4*>(vh)[0];
                float4 vh1 = reinterpret_cast<const device float4*>(vh)[1];
                float v_arr[8] = {vh0.x, vh0.y, vh0.z, vh0.w, vh1.x, vh1.y, vh1.z, vh1.w};
                #pragma unroll
                for (int i = 0; i < 8; ++i) {
                    sr[i] *= decay;
                    float km = simd_sum(dot(sr[i], kv));
                    float di = (v_arr[i] - km) * bv;
                    sr[i] = fma(kv, float4(di), sr[i]);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        if ((p.state_f16 & 1) != 0) {
            device half* sh_base = reinterpret_cast<device half*>(ssm_state);
            for (int i = 0; i < 8; ++i) {
                reinterpret_cast<device half4*>(sh_base + h_off + ulong(row0 + i) * 128ul)[lane] = half4(sr[i]);
            }
        } else {
            for (int i = 0; i < 8; ++i) {
                reinterpret_cast<device float4*>(ssm_state + h_off + ulong(row0 + i) * 128ul)[lane] = sr[i];
            }
        }
    }

    int off = p.off;
    const device float* qr_u = qkv_raw + ulong(off) * cd_ul;
    device float* qc_u = qkv_conv + ulong(off) * cd_ul;
    const device float* z_u = z + ulong(off) * ulong(v_dim);
    const device float* a_u = alpha + ulong(off) * ulong(p.n_v_heads);
    const device float* b_u = beta + ulong(off) * ulong(p.n_v_heads);
    device float* out_u = out + ulong(off) * ulong(v_dim);
    device half* out_uh = reinterpret_cast<device half*>(out) + ulong(off) * ulong(v_dim);

    if (sg < 3u) {
        int ch4 = ((sg == 0u) ? (hk * 128) : ((sg == 1u) ? (q_dim + hk * 128) : (q_dim * 2 + hv * 128))) + int(lane) * 4;
        ulong ch_ul = ulong(ch4);
        bool do_write = (sg == 2u) || owns_qk;
        bool do_conv_prev = (p_acc > 0) && ((sg == 2u) ? ((p.has_prev & 4) != 0) : ((p.has_prev & 2) != 0));
        float4 h0 = (p.has_prev != -2) ? *reinterpret_cast<const device float4*>(conv_state + ch_ul) : float4(0.0f);
        float4 h1 = (p.has_prev != -2) ? *reinterpret_cast<const device float4*>(conv_state + cd_ul + ch_ul) : float4(0.0f);
        float4 h2 = (p.has_prev != -2) ? *reinterpret_cast<const device float4*>(conv_state + cd_ul * 2ul + ch_ul) : float4(0.0f);
        if (do_conv_prev) {
            const device float* pqr = prev_qkv_raw + ulong(p_off) * cd_ul;
            for (int t = 0; t < p_acc; ++t) {
                float4 x = *reinterpret_cast<const device float4*>(pqr + ulong(t) * cd_ul + ch_ul);
                h0 = h1; h1 = h2; h2 = x;
            }
            if (do_write) {
                *reinterpret_cast<device float4*>(conv_state + ch_ul) = h0;
                *reinterpret_cast<device float4*>(conv_state + cd_ul + ch_ul) = h1;
                *reinterpret_cast<device float4*>(conv_state + cd_ul * 2ul + ch_ul) = h2;
            }
        }
        const device float4* cw4 = reinterpret_cast<const device float4*>(conv_w);
        float4 cw0 = cw4[ch4 + 0], cw1 = cw4[ch4 + 1], cw2 = cw4[ch4 + 2], cw3 = cw4[ch4 + 3];
        float4 w0 = float4(cw0.x, cw1.x, cw2.x, cw3.x);
        float4 w1 = float4(cw0.y, cw1.y, cw2.y, cw3.y);
        float4 w2 = float4(cw0.z, cw1.z, cw2.z, cw3.z);
        float4 w3 = float4(cw0.w, cw1.w, cw2.w, cw3.w);
        for (int t = 0; t < ku; ++t) {
            float4 x = *reinterpret_cast<const device float4*>(qr_u + ulong(t) * cd_ul + ch_ul);
            float4 acc = fma(h0, w0, fma(h1, w1, fma(h2, w2, x * w3)));
            float4 val = acc / (float4(1.0f) + exp(-acc));
            h0 = h1; h1 = h2; h2 = x;
            if (do_write) {
                *reinterpret_cast<device float4*>(qc_u + ulong(t) * cd_ul + ch_ul) = val;
            }
            if (sg == 0u) {
                float inv_q = rsqrt(simd_sum(dot(val, val)) + aeps) * 0.08838834764831845f;
                sm_q[t][lane] = val * inv_q;
            } else if (sg == 1u) {
                float inv_k = rsqrt(simd_sum(dot(val, val)) + aeps);
                sm_k[t][lane] = val * inv_k;
            } else {
                *reinterpret_cast<threadgroup float4*>(&sm_vy[t][int(lane) * 4]) = val;
            }
        }
        if (p.has_prev < 0 && do_write) {
            *reinterpret_cast<device float4*>(conv_state + ch_ul) = h0;
            *reinterpret_cast<device float4*>(conv_state + cd_ul + ch_ul) = h1;
            *reinterpret_cast<device float4*>(conv_state + cd_ul * 2ul + ch_ul) = h2;
        }
    } else if (sg == 3u) {
        if (int(lane) < ku) {
            float a_in = a_u[ulong(lane) * ulong(p.n_v_heads) + ulong(hv)] + dt_b;
            float sp = (a_in > 20.0f) ? a_in : log(1.0f + exp(a_in));
            sm_sc[lane][0] = exp(sa * sp);
            sm_sc[lane][1] = 1.0f / (1.0f + exp(-b_u[ulong(lane) * ulong(p.n_v_heads) + ulong(hv)]));
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (int j = 0; j < ku; ++j) {
        float4 qv = sm_q[j][lane], kv = sm_k[j][lane];
        float decay = sm_sc[j][0], bv = sm_sc[j][1];
        float4 vh0 = *reinterpret_cast<threadgroup float4*>(&sm_vy[j][row0 + 0]);
        float4 vh1 = *reinterpret_cast<threadgroup float4*>(&sm_vy[j][row0 + 4]);
        float v_arr[8] = {vh0.x, vh0.y, vh0.z, vh0.w, vh1.x, vh1.y, vh1.z, vh1.w};
        float yv[8];
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            sr[i] *= decay;
            float km = simd_sum(dot(sr[i], kv));
            float di = (v_arr[i] - km) * bv;
            sr[i] = fma(kv, float4(di), sr[i]);
            yv[i] = simd_sum(dot(sr[i], qv));
        }
        if (lane == 0u) {
            *reinterpret_cast<threadgroup float4*>(&sm_vy[j][row0 + 0]) = float4(yv[0], yv[1], yv[2], yv[3]);
            *reinterpret_cast<threadgroup float4*>(&sm_vy[j][row0 + 4]) = float4(yv[4], yv[5], yv[6], yv[7]);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (int(sg) < ku) {
        ulong base = (ulong(sg) * ulong(p.n_v_heads) + ulong(hv)) * 128ul;
        float4 yo = reinterpret_cast<threadgroup float4*>(sm_vy[sg])[lane];
        float inv = rsqrt(simd_sum(dot(yo, yo)) * (1.0f / 128.0f) + aeps);
        float4 zv = reinterpret_cast<const device float4*>(z_u + base)[lane];
        float4 gv = use_sig ? (float4(1.0f) / (float4(1.0f) + exp(-zv))) : (zv / (float4(1.0f) + exp(-zv)));
        float4 res = yo * inv * wv_norm * gv;
        if ((p.state_f16 & 2) != 0) {
            reinterpret_cast<device half4*>(out_uh + base)[lane] = half4(res);
        } else {
            reinterpret_cast<device float4*>(out_u + base)[lane] = res;
        }
    }
    if (p.has_prev < 0) {
        if ((p.state_f16 & 1) != 0) {
            device half* sh_base = reinterpret_cast<device half*>(ssm_state);
            for (int i = 0; i < 8; ++i) {
                reinterpret_cast<device half4*>(sh_base + h_off + ulong(row0 + i) * 128ul)[lane] = half4(sr[i]);
            }
        } else {
            for (int i = 0; i < 8; ++i) {
                reinterpret_cast<device float4*>(ssm_state + h_off + ulong(row0 + i) * 128ul)[lane] = sr[i];
            }
        }
    }
}
