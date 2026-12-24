struct MoeSlotConvTreeF16Params {
    int n_embd;
    int n_used;
    int B;
    int has_snap;
    int has_block_dst;
};

kernel void mtl_moe_slot_reduce_conv_res_tree_f16(
    const device half* slots [[buffer(0)]],
    const device float* conv_w [[buffer(1)]],
    const device float* hist [[buffer(2)]],
    device float* snap [[buffer(3)]],
    const device float* add_src [[buffer(4)]],
    device float* block_dst [[buffer(5)]],
    device float* out [[buffer(6)]],
    const device int* tree_parent [[buffer(7)]],
    constant MoeSlotConvTreeF16Params& p [[buffer(8)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    uint wid = tid >> 5;
    uint lane = tid & 31u;
    int c = int(tgid) * 32 + int(lane);
    threadgroup int sm_par[32];
    threadgroup float sm_rx[32][32];
    if (int(tid) < p.B) sm_par[tid] = tree_parent[tid];
    ulong e = ulong(p.n_embd);
    int b = p.B;
    int nu = p.n_used;
    if (c < p.n_embd) {
        for (int t = int(wid); t < b; t += 2) {
            const device half* sp = slots + ulong(t) * ulong(nu) * e + ulong(c);
            float s = 0.0f;
            if (nu == 8) {
                s = ((float(sp[0]) + float(sp[e])) + (float(sp[2ul * e]) + float(sp[3ul * e]))) +
                    ((float(sp[4ul * e]) + float(sp[5ul * e])) + (float(sp[6ul * e]) + float(sp[7ul * e])));
            } else {
                for (int u = 0; u < nu; ++u) s += float(sp[ulong(u) * e]);
            }
            sm_rx[t][lane] = s;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (c >= p.n_embd) return;
    const device float* wc = conv_w + ulong(c) * 4ul;
    float w0 = wc[0], w1 = wc[1], w2 = wc[2], w3 = wc[3];
    const device float* hc = hist + ulong(c) * 3ul;
    float hc0 = hc[0], hc1 = hc[1], hc2 = hc[2];
    float inv_s5 = rsqrt(5.0f);
    for (int t = int(wid); t < b; t += 2) {
        int p1 = sm_par[t];
        int p2 = (p1 >= 0) ? sm_par[p1] : -1;
        int p3 = (p2 >= 0) ? sm_par[p2] : -1;
        float x = sm_rx[t][lane];
        float h2 = (p1 >= 0) ? sm_rx[p1][lane] : hc2;
        float h1 = (p2 >= 0) ? sm_rx[p2][lane] : ((p1 >= 0) ? hc2 : hc1);
        float h0 = (p3 >= 0) ? sm_rx[p3][lane] : ((p2 >= 0) ? hc2 : ((p1 >= 0) ? hc1 : hc0));
        ulong off = ulong(t) * e + ulong(c);
        float co = (x + w0 * h0 + w1 * h1 + w2 * h2 + w3 * x) * inv_s5;
        if (p.has_block_dst) {
            block_dst[off] = add_src[off];
            out[off] = co;
        } else {
            out[off] = add_src[off] + co;
        }
        if (p.has_snap) {
            device float* sn = snap + ulong(t) * e * 3ul + ulong(c) * 3ul;
            sn[0] = h1;
            sn[1] = h2;
            sn[2] = x;
        }
    }
}

struct NaxQ4hcMoeGuParams {
    int n_ff;
    int k_dim;
    int topk;
    int b_cnt;
    int act_kind;
    int x_is_f16;
};

struct NaxQ4hcMoeDnParams {
    int n_embd;
    int n_ff;
    int topk;
    int b_cnt;
};

struct NaxQ4hcMoeGuGrpParams {
    int n_ff;
    int k_dim;
    int topk;
    int act_kind;
    int x_is_f16;
};

struct NaxQ4hcMoeDnGrpParams {
    int n_embd;
    int n_ff;
    int topk;
};

inline void nax_q4hc_load_x(const device uchar* x_raw, int tok, int nblk, int b, int cx, int x_is_f16, thread half4& xl, thread half4& xh, thread half& sx) {
    if (x_is_f16 != 0) {
        const device half4* xf = reinterpret_cast<const device half4*>(x_raw) + ulong(tok) * ulong(nblk * 8);
        xl = xf[b * 8 + cx];
        xh = xf[b * 8 + 4 + cx];
    } else {
        const device q8_1_blk* xq = reinterpret_cast<const device q8_1_blk*>(x_raw);
        q8_1_blk xb = xq[ulong(tok) * ulong(nblk) + ulong(b)];
        half xd = half(xb.d);
        xl = half4(xb.q[cx]) * xd;
        xh = half4(xb.q[4 + cx]) * xd;
    }
    half2 h0 = (xl.xy + xl.zw) + (xh.xy + xh.zw);
    sx = half(-8.0h) * (h0.x + h0.y);
}

inline half4 nax_q4hc_load_x4(const device uchar* x_raw, int tok, int nblk, int b, int c4, int x_is_f16) {
    if (x_is_f16 != 0) {
        const device half4* xf = reinterpret_cast<const device half4*>(x_raw) + ulong(tok) * ulong(nblk * 8);
        return xf[b * 8 + c4];
    }
    const device q8_1_blk* xq = reinterpret_cast<const device q8_1_blk*>(x_raw);
    q8_1_blk xb = xq[ulong(tok) * ulong(nblk) + ulong(b)];
    return half4(xb.q[c4]) * half(xb.d);
}

inline float nax_q4hc_act(float g, float u, int act_kind) {
    if (act_kind == 3) {
        float gc = min(g, 10.0f);
        float uc = clamp(u, -10.0f, 10.0f);
        return (gc / (1.0f + exp(-gc))) * uc;
    }
    float act = (act_kind == 1)
        ? (0.5f * g * (1.0f + tanh(0.7978845608f * (g + 0.044715f * g * g * g))))
        : (g / (1.0f + exp(-g)));
    return act * u;
}

kernel void mtl_nax_llm_moe_gu_act_q4_tp(
    const device uchar* w_gate_exps [[buffer(0)]],
    const device uchar* w_up_exps [[buffer(1)]],
    const device uchar* x_raw [[buffer(2)]],
    const device int* d_itop [[buffer(3)]],
    device q8_1_blk* act_q8 [[buffer(4)]],
    constant NaxQ4hcMoeGuParams& p [[buffer(5)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    ushort lane [[thread_index_in_simdgroup]],
    ushort sg [[simdgroup_index_in_threadgroup]]
) {
    int pair = int(tgid.y);
    if (pair >= p.b_cnt * p.topk) return;
    int tok = pair / p.topk;
    int eid = d_itop[pair];
    int n_tile = int(tgid.x);
    int row_base = n_tile * 32;
    if (row_base >= p.n_ff) return;
    int nblk = p.k_dim >> 5;
    int n_tiles_ff = p.n_ff >> 5;
    ulong tile_bytes = ulong(nblk) * 576ul;
    int is_up = int(sg >> 1);
    int ks = int(sg & 1);
    const device uchar* wsrc = is_up ? w_up_exps : w_gate_exps;
    const device uchar* tbase = wsrc + (ulong(eid) * ulong(n_tiles_ff) + ulong(n_tile)) * tile_bytes;
    int cx = int((lane & 1u) | ((lane >> 2u) & 2u));
    int cy = int(((lane >> 1u) & 3u) | ((lane >> 2u) & 4u));

    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    int chunk = (nblk + 1) >> 1;
    int b0 = ks * chunk;
    int b1 = min(nblk, b0 + chunk);
    if (b0 < b1) {
        const device uchar* bp = tbase + ulong(b0) * 576ul;
        uint4 wv = reinterpret_cast<const device uint4*>(bp)[lane];
        half4 dw = reinterpret_cast<const device half4*>(bp + 512ul)[cy];
        half4 xl, xh;
        half sx;
        nax_q4hc_load_x(x_raw, tok, nblk, b0, cx, p.x_is_f16, xl, xh, sx);
        for (int b = b0; b < b1; ++b) {
            uint4 wv_n;
            half4 dw_n, xl_n, xh_n;
            half sx_n;
            if (b + 1 < b1) {
                const device uchar* bpn = tbase + ulong(b + 1) * 576ul;
                wv_n = reinterpret_cast<const device uint4*>(bpn)[lane];
                dw_n = reinterpret_cast<const device half4*>(bpn + 512ul)[cy];
                nax_q4hc_load_x(x_raw, tok, nblk, b + 1, cx, p.x_is_f16, xl_n, xh_n, sx_n);
            }
            half4 p0 = fma(q4_magic_nib_h4(wv.x), xl, q4_magic_nib_h4(wv.x >> 4) * xh);
            half2 q0 = p0.xy + p0.zw; a0 = fma(float(dw.x), float((q0.x + q0.y) + sx), a0);
            half4 p1 = fma(q4_magic_nib_h4(wv.y), xl, q4_magic_nib_h4(wv.y >> 4) * xh);
            half2 q1 = p1.xy + p1.zw; a1 = fma(float(dw.y), float((q1.x + q1.y) + sx), a1);
            half4 p2 = fma(q4_magic_nib_h4(wv.z), xl, q4_magic_nib_h4(wv.z >> 4) * xh);
            half2 q2 = p2.xy + p2.zw; a2 = fma(float(dw.z), float((q2.x + q2.y) + sx), a2);
            half4 p3 = fma(q4_magic_nib_h4(wv.w), xl, q4_magic_nib_h4(wv.w >> 4) * xh);
            half2 q3 = p3.xy + p3.zw; a3 = fma(float(dw.w), float((q3.x + q3.y) + sx), a3);
            wv = wv_n; dw = dw_n; xl = xl_n; xh = xh_n; sx = sx_n;
        }
    }
    a0 += simd_shuffle_xor(a0, 1u); a0 += simd_shuffle_xor(a0, 8u);
    a1 += simd_shuffle_xor(a1, 1u); a1 += simd_shuffle_xor(a1, 8u);
    a2 += simd_shuffle_xor(a2, 1u); a2 += simd_shuffle_xor(a2, 8u);
    a3 += simd_shuffle_xor(a3, 1u); a3 += simd_shuffle_xor(a3, 8u);
    threadgroup float sm_g[4][32];
    if (cx == 0) {
        sm_g[sg][cy + 0] = a0;
        sm_g[sg][cy + 8] = a1;
        sm_g[sg][cy + 16] = a2;
        sm_g[sg][cy + 24] = a3;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0) {
        float g = sm_g[0][lane] + sm_g[1][lane];
        float u = sm_g[2][lane] + sm_g[3][lane];
        float y = (row_base + int(lane) < p.n_ff) ? nax_q4hc_act(g, u, p.act_kind) : 0.0f;
        nax_store_q8_1_from_simd(y, lane, act_q8 + ulong(pair) * ulong(n_tiles_ff) + ulong(n_tile));
    }
}

kernel void mtl_nax_llm_moe_dn_q4_tp(
    const device uchar* w_down_exps [[buffer(0)]],
    const device q8_1_blk* act_q8 [[buffer(1)]],
    const device int* d_itop [[buffer(2)]],
    const device float* d_wtop [[buffer(3)]],
    device float* out_f32 [[buffer(4)]],
    constant NaxQ4hcMoeDnParams& p [[buffer(5)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    ushort lane [[thread_index_in_simdgroup]],
    ushort sg [[simdgroup_index_in_threadgroup]],
    ushort n_sg [[simdgroups_per_threadgroup]]
) {
    int tok = int(tgid.y);
    if (tok >= p.b_cnt) return;
    int n_tile = int(tgid.x);
    int row_base = n_tile * 32;
    if (row_base >= p.n_embd) return;
    int nblk = p.n_ff >> 5;
    int n_tiles_e = p.n_embd >> 5;
    ulong tile_bytes = ulong(nblk) * 576ul;
    int cx = int((lane & 1u) | ((lane >> 2u) & 2u));
    int cy = int(((lane >> 1u) & 3u) | ((lane >> 2u) & 4u));

    float t0 = 0.0f, t1 = 0.0f, t2 = 0.0f, t3 = 0.0f;
    for (int s = int(sg); s < p.topk; s += int(n_sg)) {
        int pair = tok * p.topk + s;
        int eid = d_itop[pair];
        float wt = d_wtop[pair];
        const device uchar* tbase = w_down_exps + (ulong(eid) * ulong(n_tiles_e) + ulong(n_tile)) * tile_bytes;
        const device q8_1_blk* xrow = act_q8 + ulong(pair) * ulong(nblk);
        float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
        int b = 0;
        if (b < nblk) {
            const device uchar* bp = tbase;
            uint4 wv = reinterpret_cast<const device uint4*>(bp)[lane];
            half4 dw = reinterpret_cast<const device half4*>(bp + 512ul)[cy];
            q8_1_blk xb = xrow[0];
            for (; b < nblk; ++b) {
                uint4 wv_n;
                half4 dw_n;
                q8_1_blk xb_n;
                if (b + 1 < nblk) {
                    const device uchar* bpn = tbase + ulong(b + 1) * 576ul;
                    wv_n = reinterpret_cast<const device uint4*>(bpn)[lane];
                    dw_n = reinterpret_cast<const device half4*>(bpn + 512ul)[cy];
                    xb_n = xrow[b + 1];
                }
                half xd = half(xb.d);
                half4 xl = half4(xb.q[cx]) * xd;
                half4 xh = half4(xb.q[4 + cx]) * xd;
                half2 h0 = (xl.xy + xl.zw) + (xh.xy + xh.zw);
                half sx = half(-8.0h) * (h0.x + h0.y);
                half4 p0 = fma(q4_magic_nib_h4(wv.x), xl, q4_magic_nib_h4(wv.x >> 4) * xh);
                half2 q0 = p0.xy + p0.zw; a0 = fma(float(dw.x), float((q0.x + q0.y) + sx), a0);
                half4 p1 = fma(q4_magic_nib_h4(wv.y), xl, q4_magic_nib_h4(wv.y >> 4) * xh);
                half2 q1 = p1.xy + p1.zw; a1 = fma(float(dw.y), float((q1.x + q1.y) + sx), a1);
                half4 p2 = fma(q4_magic_nib_h4(wv.z), xl, q4_magic_nib_h4(wv.z >> 4) * xh);
                half2 q2 = p2.xy + p2.zw; a2 = fma(float(dw.z), float((q2.x + q2.y) + sx), a2);
                half4 p3 = fma(q4_magic_nib_h4(wv.w), xl, q4_magic_nib_h4(wv.w >> 4) * xh);
                half2 q3 = p3.xy + p3.zw; a3 = fma(float(dw.w), float((q3.x + q3.y) + sx), a3);
                wv = wv_n; dw = dw_n; xb = xb_n;
            }
        }
        t0 = fma(wt, a0, t0);
        t1 = fma(wt, a1, t1);
        t2 = fma(wt, a2, t2);
        t3 = fma(wt, a3, t3);
    }
    t0 += simd_shuffle_xor(t0, 1u); t0 += simd_shuffle_xor(t0, 8u);
    t1 += simd_shuffle_xor(t1, 1u); t1 += simd_shuffle_xor(t1, 8u);
    t2 += simd_shuffle_xor(t2, 1u); t2 += simd_shuffle_xor(t2, 8u);
    t3 += simd_shuffle_xor(t3, 1u); t3 += simd_shuffle_xor(t3, 8u);
    threadgroup float sm_o[8][32];
    if (cx == 0) {
        sm_o[sg][cy + 0] = t0;
        sm_o[sg][cy + 8] = t1;
        sm_o[sg][cy + 16] = t2;
        sm_o[sg][cy + 24] = t3;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0 && row_base + int(lane) < p.n_embd) {
        float acc = sm_o[0][lane] + sm_o[1][lane] + sm_o[2][lane] + sm_o[3][lane];
        if (n_sg > 4u) acc += sm_o[4][lane] + sm_o[5][lane] + sm_o[6][lane] + sm_o[7][lane];
        out_f32[ulong(tok) * ulong(p.n_embd) + ulong(row_base + int(lane))] = acc;
    }
}

kernel void mtl_nax_llm_moe_gu_act_grouped_q4_tp(
    const device uchar* w_gate_exps [[buffer(0)]],
    const device uchar* w_up_exps [[buffer(1)]],
    const device uchar* x_raw [[buffer(2)]],
    const device int* d_act_exps [[buffer(3)]],
    const device int* d_exp_offsets [[buffer(4)]],
    const device int* d_exp_pairs [[buffer(5)]],
    const device int* d_n_act [[buffer(6)]],
    device q8_1_blk* act_q8 [[buffer(7)]],
    constant NaxQ4hcMoeGuGrpParams& p [[buffer(8)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    ushort lane [[thread_index_in_simdgroup]],
    ushort sg [[simdgroup_index_in_threadgroup]]
) {
    int grp = int(tgid.y);
    if (grp >= d_n_act[0]) return;
    int eid = d_act_exps[grp];
    int p0 = d_exp_offsets[grp];
    int p1 = d_exp_offsets[grp + 1];
    int cnt = p1 - p0;
    if (cnt <= 0) return;
    int n_tile = int(tgid.x);
    int row_base = n_tile * 32;
    if (row_base >= p.n_ff) return;
    int nblk = p.k_dim >> 5;
    int n_tiles_ff = p.n_ff >> 5;
    ulong tile_bytes = ulong(nblk) * 576ul;
    int is_up = int(sg >> 1);
    int ks = int(sg & 1);
    const device uchar* wsrc = is_up ? w_up_exps : w_gate_exps;
    const device uchar* tbase = wsrc + (ulong(eid) * ulong(n_tiles_ff) + ulong(n_tile)) * tile_bytes;
    int cx = int((lane & 1u) | ((lane >> 2u) & 2u));
    int cy = int(((lane >> 1u) & 3u) | ((lane >> 2u) & 4u));

    threadgroup union {
        float g[4][16 * 32];
        half x[2][32 * 32];
    } sm;
    threadgroup int sm_pair[32];
    threadgroup int sm_tok[32];

    if (cnt <= 4) {
        int pr[4];
        int tk[4];
        for (int m = 0; m < 4; ++m) {
            int pm = (m < cnt) ? d_exp_pairs[p0 + m] : d_exp_pairs[p0];
            pr[m] = pm;
            tk[m] = pm / p.topk;
        }
        float a0[4] = {0, 0, 0, 0}, a1[4] = {0, 0, 0, 0}, a2[4] = {0, 0, 0, 0}, a3[4] = {0, 0, 0, 0};
        for (int b = ks; b < nblk; b += 2) {
            const device uchar* bp = tbase + ulong(b) * 576ul;
            uint4 wv = reinterpret_cast<const device uint4*>(bp)[lane];
            half4 dw = reinterpret_cast<const device half4*>(bp + 512ul)[cy];
            uint w[4] = {wv.x, wv.y, wv.z, wv.w};
            float d[4] = {float(dw.x), float(dw.y), float(dw.z), float(dw.w)};
            half4 xl0, xh0, xl1, xh1, xl2, xh2, xl3, xh3;
            half sx0, sx1, sx2, sx3;
            nax_q4hc_load_x(x_raw, tk[0], nblk, b, cx, p.x_is_f16, xl0, xh0, sx0);
            xl1 = xl0; xh1 = xh0; sx1 = sx0; xl2 = xl0; xh2 = xh0; sx2 = sx0; xl3 = xl0; xh3 = xh0; sx3 = sx0;
            if (cnt > 1) nax_q4hc_load_x(x_raw, tk[1], nblk, b, cx, p.x_is_f16, xl1, xh1, sx1);
            if (cnt > 2) nax_q4hc_load_x(x_raw, tk[2], nblk, b, cx, p.x_is_f16, xl2, xh2, sx2);
            if (cnt > 3) nax_q4hc_load_x(x_raw, tk[3], nblk, b, cx, p.x_is_f16, xl3, xh3, sx3);
            #pragma unroll
            for (int q = 0; q < 4; ++q) {
                half4 vlo = half4(as_type<uchar4>(w[q] & 0x0f0f0f0fu));
                half4 vhi = half4(as_type<uchar4>((w[q] >> 4) & 0x0f0f0f0fu));
                half4 r0 = fma(vlo, xl0, vhi * xh0); half2 s0 = r0.xy + r0.zw; a0[q] = fma(d[q], float((s0.x + s0.y) + sx0), a0[q]);
                if (cnt > 1) { half4 r1 = fma(vlo, xl1, vhi * xh1); half2 s1 = r1.xy + r1.zw; a1[q] = fma(d[q], float((s1.x + s1.y) + sx1), a1[q]); }
                if (cnt > 2) { half4 r2 = fma(vlo, xl2, vhi * xh2); half2 s2 = r2.xy + r2.zw; a2[q] = fma(d[q], float((s2.x + s2.y) + sx2), a2[q]); }
                if (cnt > 3) { half4 r3 = fma(vlo, xl3, vhi * xh3); half2 s3 = r3.xy + r3.zw; a3[q] = fma(d[q], float((s3.x + s3.y) + sx3), a3[q]); }
            }
        }
        #pragma unroll
        for (int q = 0; q < 4; ++q) {
            a0[q] += simd_shuffle_xor(a0[q], 1u); a0[q] += simd_shuffle_xor(a0[q], 8u);
            if (cnt > 1) { a1[q] += simd_shuffle_xor(a1[q], 1u); a1[q] += simd_shuffle_xor(a1[q], 8u); }
            if (cnt > 2) { a2[q] += simd_shuffle_xor(a2[q], 1u); a2[q] += simd_shuffle_xor(a2[q], 8u); }
            if (cnt > 3) { a3[q] += simd_shuffle_xor(a3[q], 1u); a3[q] += simd_shuffle_xor(a3[q], 8u); }
        }
        if (cx == 0) {
            for (int q = 0; q < 4; ++q) {
                sm.g[sg][cy + q * 8] = a0[q];
                if (cnt > 1) sm.g[sg][32 + cy + q * 8] = a1[q];
                if (cnt > 2) sm.g[sg][64 + cy + q * 8] = a2[q];
                if (cnt > 3) sm.g[sg][96 + cy + q * 8] = a3[q];
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (int(sg) < cnt) {
            int off = int(sg) * 32 + int(lane);
            float g = sm.g[0][off] + sm.g[1][off];
            float u = sm.g[2][off] + sm.g[3][off];
            float y = (row_base + int(lane) < p.n_ff) ? nax_q4hc_act(g, u, p.act_kind) : 0.0f;
            nax_store_q8_1_from_simd(y, lane, act_q8 + ulong(pr[sg]) * ulong(n_tiles_ff) + ulong(n_tile));
        }
        return;
    }

    constexpr auto desc = matmul2d_descriptor(16, 32, 32, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroup> op;
    auto ct_b = op.template get_right_input_cooperative_tensor<half, half, float>();
    tensor<threadgroup half, dextents<int, 2>, tensor_inline> tA0(&sm.x[0][0], dextents<int, 2>(32, 16));
    tensor<threadgroup half, dextents<int, 2>, tensor_inline> tA1(&sm.x[1][0], dextents<int, 2>(32, 16));
    tensor<threadgroup half, dextents<int, 2>, tensor_inline> tA0_hi(&sm.x[0][16 * 32], dextents<int, 2>(32, 16));
    tensor<threadgroup half, dextents<int, 2>, tensor_inline> tA1_hi(&sm.x[1][16 * 32], dextents<int, 2>(32, 16));
    auto acc0 = op.template get_destination_cooperative_tensor<nax_unqual_t<decltype(tA0)>, nax_unqual_t<decltype(ct_b)>, float>();
    auto acc1 = op.template get_destination_cooperative_tensor<nax_unqual_t<decltype(tA0_hi)>, nax_unqual_t<decltype(ct_b)>, float>();

    for (int cur = p0; cur < p1; cur += 32) {
        int nt = min(32, p1 - cur);
        if (int(tid) < nt) {
            int pr = d_exp_pairs[cur + int(tid)];
            sm_pair[tid] = pr;
            sm_tok[tid] = pr / p.topk;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (ushort e = 0; e < acc0.get_capacity(); ++e) {
            acc0[e] = 0.0f;
            acc1[e] = 0.0f;
        }

        int tm = int(tid >> 3);
        int c4 = int(tid & 7u);
        for (int b0 = 0; b0 < nblk; b0 += 2) {
            if (tm < nt) {
                int tok_m = sm_tok[tm];
                *reinterpret_cast<threadgroup half4*>(&sm.x[0][tm * 32 + c4 * 4]) = nax_q4hc_load_x4(x_raw, tok_m, nblk, b0, c4, p.x_is_f16);
                *reinterpret_cast<threadgroup half4*>(&sm.x[1][tm * 32 + c4 * 4]) = (b0 + 1 < nblk) ? nax_q4hc_load_x4(x_raw, tok_m, nblk, b0 + 1, c4, p.x_is_f16) : half4(0.0h);
            } else {
                *reinterpret_cast<threadgroup half4*>(&sm.x[0][tm * 32 + c4 * 4]) = half4(0.0h);
                *reinterpret_cast<threadgroup half4*>(&sm.x[1][tm * 32 + c4 * 4]) = half4(0.0h);
            }
            if (nt > 16) {
                int tm2 = tm + 16;
                if (tm2 < nt) {
                    int tok_m2 = sm_tok[tm2];
                    *reinterpret_cast<threadgroup half4*>(&sm.x[0][tm2 * 32 + c4 * 4]) = nax_q4hc_load_x4(x_raw, tok_m2, nblk, b0, c4, p.x_is_f16);
                    *reinterpret_cast<threadgroup half4*>(&sm.x[1][tm2 * 32 + c4 * 4]) = (b0 + 1 < nblk) ? nax_q4hc_load_x4(x_raw, tok_m2, nblk, b0 + 1, c4, p.x_is_f16) : half4(0.0h);
                } else {
                    *reinterpret_cast<threadgroup half4*>(&sm.x[0][tm2 * 32 + c4 * 4]) = half4(0.0h);
                    *reinterpret_cast<threadgroup half4*>(&sm.x[1][tm2 * 32 + c4 * 4]) = half4(0.0h);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            int b = b0 + ks;
            if (b < nblk) {
                const device uchar* bp = tbase + ulong(b) * 576ul;
                uint4 wv = reinterpret_cast<const device uint4*>(bp)[lane];
                half4 dw = reinterpret_cast<const device half4*>(bp + 512ul)[cy];
                uint w[4] = {wv.x, wv.y, wv.z, wv.w};
                half d[4] = {dw.x, dw.y, dw.z, dw.w};
                #pragma unroll
                for (int q = 0; q < 4; ++q) {
                    half4 dv = half4(d[q]);
                    half4 md = dv * half(-8.0h);
                    half4 lo = fma(half4(as_type<uchar4>(w[q] & 0x0f0f0f0fu)), dv, md);
                    half4 hi = fma(half4(as_type<uchar4>((w[q] >> 4) & 0x0f0f0f0fu)), dv, md);
                    int pb = q * 4;
                    ct_b[pb + 0] = lo.x; ct_b[pb + 1] = lo.y; ct_b[pb + 2] = lo.z; ct_b[pb + 3] = lo.w;
                    ct_b[16 + pb + 0] = hi.x; ct_b[16 + pb + 1] = hi.y; ct_b[16 + pb + 2] = hi.z; ct_b[16 + pb + 3] = hi.w;
                }
                if (ks == 0) {
                    op.run(tA0, ct_b, acc0);
                    if (nt > 16) op.run(tA0_hi, ct_b, acc1);
                } else {
                    op.run(tA1, ct_b, acc0);
                    if (nt > 16) op.run(tA1_hi, ct_b, acc1);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        tensor<threadgroup float, dextents<int, 2>, tensor_inline> tS(&sm.g[sg][0], dextents<int, 2>(32, 16));
        acc0.store(tS);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        int nt0 = min(16, nt);
        for (int lm = int(sg); lm < nt0; lm += 4) {
            int off = lm * 32 + int(lane);
            float g = sm.g[0][off] + sm.g[1][off];
            float u = sm.g[2][off] + sm.g[3][off];
            float y = (row_base + int(lane) < p.n_ff) ? nax_q4hc_act(g, u, p.act_kind) : 0.0f;
            nax_store_q8_1_from_simd(y, lane, act_q8 + ulong(sm_pair[lm]) * ulong(n_tiles_ff) + ulong(n_tile));
        }
        if (nt > 16) {
            threadgroup_barrier(mem_flags::mem_threadgroup);
            acc1.store(tS);
            threadgroup_barrier(mem_flags::mem_threadgroup);
            int nt1 = nt - 16;
            for (int lm = int(sg); lm < nt1; lm += 4) {
                int off = lm * 32 + int(lane);
                float g = sm.g[0][off] + sm.g[1][off];
                float u = sm.g[2][off] + sm.g[3][off];
                float y = (row_base + int(lane) < p.n_ff) ? nax_q4hc_act(g, u, p.act_kind) : 0.0f;
                nax_store_q8_1_from_simd(y, lane, act_q8 + ulong(sm_pair[16 + lm]) * ulong(n_tiles_ff) + ulong(n_tile));
            }
        }
        if (cur + 32 < p1) threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

kernel void mtl_nax_llm_moe_dn_grouped_q4_tp(
    const device uchar* w_down_exps [[buffer(0)]],
    const device q8_1_blk* act_q8 [[buffer(1)]],
    const device float* d_wtop [[buffer(2)]],
    const device int* d_act_exps [[buffer(3)]],
    const device int* d_exp_offsets [[buffer(4)]],
    const device int* d_exp_pairs [[buffer(5)]],
    const device int* d_n_act [[buffer(6)]],
    device half* slots_f16 [[buffer(7)]],
    constant NaxQ4hcMoeDnGrpParams& p [[buffer(8)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    ushort lane [[thread_index_in_simdgroup]],
    ushort sg [[simdgroup_index_in_threadgroup]]
) {
    int grp = int(tgid.y);
    if (grp >= d_n_act[0]) return;
    int eid = d_act_exps[grp];
    int p0 = d_exp_offsets[grp];
    int p1 = d_exp_offsets[grp + 1];
    int cnt = p1 - p0;
    if (cnt <= 0) return;
    int n_tile = int(tgid.x);
    int row_base = n_tile * 32;
    if (row_base >= p.n_embd) return;
    int nblk = p.n_ff >> 5;
    int n_tiles_e = p.n_embd >> 5;
    ulong tile_bytes = ulong(nblk) * 576ul;
    const device uchar* tbase = w_down_exps + (ulong(eid) * ulong(n_tiles_e) + ulong(n_tile)) * tile_bytes;
    int cx = int((lane & 1u) | ((lane >> 2u) & 2u));
    int cy = int(((lane >> 1u) & 3u) | ((lane >> 2u) & 4u));

    threadgroup union {
        float g[4][16 * 32];
        half x[4][32 * 32];
    } sm;
    threadgroup int sm_pair[32];
    threadgroup float sm_wt[32];

    if (cnt <= 4) {
        int pr[4];
        float wt[4];
        for (int m = 0; m < 4; ++m) {
            int pm = (m < cnt) ? d_exp_pairs[p0 + m] : d_exp_pairs[p0];
            pr[m] = pm;
            wt[m] = (m < cnt) ? d_wtop[pm] : 0.0f;
        }
        float a0[4] = {0, 0, 0, 0}, a1[4] = {0, 0, 0, 0}, a2[4] = {0, 0, 0, 0}, a3[4] = {0, 0, 0, 0};
        for (int b = int(sg); b < nblk; b += 4) {
            const device uchar* bp = tbase + ulong(b) * 576ul;
            uint4 wv = reinterpret_cast<const device uint4*>(bp)[lane];
            half4 dw = reinterpret_cast<const device half4*>(bp + 512ul)[cy];
            uint w[4] = {wv.x, wv.y, wv.z, wv.w};
            float d[4] = {float(dw.x), float(dw.y), float(dw.z), float(dw.w)};
            q8_1_blk xb0 = act_q8[ulong(pr[0]) * ulong(nblk) + ulong(b)];
            half xd0 = half(xb0.d); half4 xl0 = half4(xb0.q[cx]) * xd0, xh0 = half4(xb0.q[4 + cx]) * xd0;
            half2 h0 = (xl0.xy + xl0.zw) + (xh0.xy + xh0.zw); half sx0 = half(-8.0h) * (h0.x + h0.y);
            half4 xl1 = xl0, xh1 = xh0, xl2 = xl0, xh2 = xh0, xl3 = xl0, xh3 = xh0;
            half sx1 = sx0, sx2 = sx0, sx3 = sx0;
            if (cnt > 1) { q8_1_blk xb = act_q8[ulong(pr[1]) * ulong(nblk) + ulong(b)]; half xd = half(xb.d); xl1 = half4(xb.q[cx]) * xd; xh1 = half4(xb.q[4 + cx]) * xd; half2 h = (xl1.xy + xl1.zw) + (xh1.xy + xh1.zw); sx1 = half(-8.0h) * (h.x + h.y); }
            if (cnt > 2) { q8_1_blk xb = act_q8[ulong(pr[2]) * ulong(nblk) + ulong(b)]; half xd = half(xb.d); xl2 = half4(xb.q[cx]) * xd; xh2 = half4(xb.q[4 + cx]) * xd; half2 h = (xl2.xy + xl2.zw) + (xh2.xy + xh2.zw); sx2 = half(-8.0h) * (h.x + h.y); }
            if (cnt > 3) { q8_1_blk xb = act_q8[ulong(pr[3]) * ulong(nblk) + ulong(b)]; half xd = half(xb.d); xl3 = half4(xb.q[cx]) * xd; xh3 = half4(xb.q[4 + cx]) * xd; half2 h = (xl3.xy + xl3.zw) + (xh3.xy + xh3.zw); sx3 = half(-8.0h) * (h.x + h.y); }
            #pragma unroll
            for (int q = 0; q < 4; ++q) {
                half4 vlo = half4(as_type<uchar4>(w[q] & 0x0f0f0f0fu));
                half4 vhi = half4(as_type<uchar4>((w[q] >> 4) & 0x0f0f0f0fu));
                half4 r0 = fma(vlo, xl0, vhi * xh0); half2 s0 = r0.xy + r0.zw; a0[q] = fma(d[q], float((s0.x + s0.y) + sx0), a0[q]);
                if (cnt > 1) { half4 r1 = fma(vlo, xl1, vhi * xh1); half2 s1 = r1.xy + r1.zw; a1[q] = fma(d[q], float((s1.x + s1.y) + sx1), a1[q]); }
                if (cnt > 2) { half4 r2 = fma(vlo, xl2, vhi * xh2); half2 s2 = r2.xy + r2.zw; a2[q] = fma(d[q], float((s2.x + s2.y) + sx2), a2[q]); }
                if (cnt > 3) { half4 r3 = fma(vlo, xl3, vhi * xh3); half2 s3 = r3.xy + r3.zw; a3[q] = fma(d[q], float((s3.x + s3.y) + sx3), a3[q]); }
            }
        }
        #pragma unroll
        for (int q = 0; q < 4; ++q) {
            a0[q] += simd_shuffle_xor(a0[q], 1u); a0[q] += simd_shuffle_xor(a0[q], 8u);
            if (cnt > 1) { a1[q] += simd_shuffle_xor(a1[q], 1u); a1[q] += simd_shuffle_xor(a1[q], 8u); }
            if (cnt > 2) { a2[q] += simd_shuffle_xor(a2[q], 1u); a2[q] += simd_shuffle_xor(a2[q], 8u); }
            if (cnt > 3) { a3[q] += simd_shuffle_xor(a3[q], 1u); a3[q] += simd_shuffle_xor(a3[q], 8u); }
        }
        if (cx == 0) {
            for (int q = 0; q < 4; ++q) {
                sm.g[sg][cy + q * 8] = a0[q];
                if (cnt > 1) sm.g[sg][32 + cy + q * 8] = a1[q];
                if (cnt > 2) sm.g[sg][64 + cy + q * 8] = a2[q];
                if (cnt > 3) sm.g[sg][96 + cy + q * 8] = a3[q];
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (int(sg) < cnt && row_base + int(lane) < p.n_embd) {
            int off = int(sg) * 32 + int(lane);
            float v = (sm.g[0][off] + sm.g[1][off]) + (sm.g[2][off] + sm.g[3][off]);
            slots_f16[ulong(pr[sg]) * ulong(p.n_embd) + ulong(row_base + int(lane))] = half(wt[sg] * v);
        }
        return;
    }

    constexpr auto desc = matmul2d_descriptor(16, 32, 32, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroup> op;
    auto ct_b = op.template get_right_input_cooperative_tensor<half, half, float>();
    tensor<threadgroup half, dextents<int, 2>, tensor_inline> tA0(&sm.x[0][0], dextents<int, 2>(32, 16));
    tensor<threadgroup half, dextents<int, 2>, tensor_inline> tA1(&sm.x[1][0], dextents<int, 2>(32, 16));
    tensor<threadgroup half, dextents<int, 2>, tensor_inline> tA2(&sm.x[2][0], dextents<int, 2>(32, 16));
    tensor<threadgroup half, dextents<int, 2>, tensor_inline> tA3(&sm.x[3][0], dextents<int, 2>(32, 16));
    tensor<threadgroup half, dextents<int, 2>, tensor_inline> tA0_hi(&sm.x[0][16 * 32], dextents<int, 2>(32, 16));
    tensor<threadgroup half, dextents<int, 2>, tensor_inline> tA1_hi(&sm.x[1][16 * 32], dextents<int, 2>(32, 16));
    tensor<threadgroup half, dextents<int, 2>, tensor_inline> tA2_hi(&sm.x[2][16 * 32], dextents<int, 2>(32, 16));
    tensor<threadgroup half, dextents<int, 2>, tensor_inline> tA3_hi(&sm.x[3][16 * 32], dextents<int, 2>(32, 16));
    auto acc0 = op.template get_destination_cooperative_tensor<nax_unqual_t<decltype(tA0)>, nax_unqual_t<decltype(ct_b)>, float>();
    auto acc1 = op.template get_destination_cooperative_tensor<nax_unqual_t<decltype(tA0_hi)>, nax_unqual_t<decltype(ct_b)>, float>();

    for (int cur = p0; cur < p1; cur += 32) {
        int nt = min(32, p1 - cur);
        if (int(tid) < nt) {
            int pr = d_exp_pairs[cur + int(tid)];
            sm_pair[tid] = pr;
            sm_wt[tid] = d_wtop[pr];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (ushort e = 0; e < acc0.get_capacity(); ++e) {
            acc0[e] = 0.0f;
            acc1[e] = 0.0f;
        }

        int tm = int(tid >> 3);
        int c4 = int(tid & 7u);
        for (int b0 = 0; b0 < nblk; b0 += 4) {
            for (int ksub = 0; ksub < 4; ++ksub) {
                if (tm < nt && b0 + ksub < nblk) {
                    q8_1_blk xb = act_q8[ulong(sm_pair[tm]) * ulong(nblk) + ulong(b0 + ksub)];
                    *reinterpret_cast<threadgroup half4*>(&sm.x[ksub][tm * 32 + c4 * 4]) = half4(xb.q[c4]) * half(xb.d);
                } else {
                    *reinterpret_cast<threadgroup half4*>(&sm.x[ksub][tm * 32 + c4 * 4]) = half4(0.0h);
                }
                if (nt > 16) {
                    int tm2 = tm + 16;
                    if (tm2 < nt && b0 + ksub < nblk) {
                        q8_1_blk xb2 = act_q8[ulong(sm_pair[tm2]) * ulong(nblk) + ulong(b0 + ksub)];
                        *reinterpret_cast<threadgroup half4*>(&sm.x[ksub][tm2 * 32 + c4 * 4]) = half4(xb2.q[c4]) * half(xb2.d);
                    } else {
                        *reinterpret_cast<threadgroup half4*>(&sm.x[ksub][tm2 * 32 + c4 * 4]) = half4(0.0h);
                    }
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            int b = b0 + int(sg);
            if (b < nblk) {
                const device uchar* bp = tbase + ulong(b) * 576ul;
                uint4 wv = reinterpret_cast<const device uint4*>(bp)[lane];
                half4 dw = reinterpret_cast<const device half4*>(bp + 512ul)[cy];
                uint w[4] = {wv.x, wv.y, wv.z, wv.w};
                half d[4] = {dw.x, dw.y, dw.z, dw.w};
                #pragma unroll
                for (int q = 0; q < 4; ++q) {
                    half4 dv = half4(d[q]);
                    half4 md = dv * half(-8.0h);
                    half4 lo = fma(half4(as_type<uchar4>(w[q] & 0x0f0f0f0fu)), dv, md);
                    half4 hi = fma(half4(as_type<uchar4>((w[q] >> 4) & 0x0f0f0f0fu)), dv, md);
                    int pb = q * 4;
                    ct_b[pb + 0] = lo.x; ct_b[pb + 1] = lo.y; ct_b[pb + 2] = lo.z; ct_b[pb + 3] = lo.w;
                    ct_b[16 + pb + 0] = hi.x; ct_b[16 + pb + 1] = hi.y; ct_b[16 + pb + 2] = hi.z; ct_b[16 + pb + 3] = hi.w;
                }
                if (sg == 0) { op.run(tA0, ct_b, acc0); if (nt > 16) op.run(tA0_hi, ct_b, acc1); }
                else if (sg == 1) { op.run(tA1, ct_b, acc0); if (nt > 16) op.run(tA1_hi, ct_b, acc1); }
                else if (sg == 2) { op.run(tA2, ct_b, acc0); if (nt > 16) op.run(tA2_hi, ct_b, acc1); }
                else { op.run(tA3, ct_b, acc0); if (nt > 16) op.run(tA3_hi, ct_b, acc1); }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        tensor<threadgroup float, dextents<int, 2>, tensor_inline> tS(&sm.g[sg][0], dextents<int, 2>(32, 16));
        acc0.store(tS);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        int nt0 = min(16, nt);
        if (row_base + int(lane) < p.n_embd) {
            for (int lm = int(sg); lm < nt0; lm += 4) {
                int off = lm * 32 + int(lane);
                float v = (sm.g[0][off] + sm.g[1][off]) + (sm.g[2][off] + sm.g[3][off]);
                slots_f16[ulong(sm_pair[lm]) * ulong(p.n_embd) + ulong(row_base + int(lane))] = half(sm_wt[lm] * v);
            }
        }
        if (nt > 16) {
            threadgroup_barrier(mem_flags::mem_threadgroup);
            acc1.store(tS);
            threadgroup_barrier(mem_flags::mem_threadgroup);
            int nt1 = nt - 16;
            if (row_base + int(lane) < p.n_embd) {
                for (int lm = int(sg); lm < nt1; lm += 4) {
                    int off = lm * 32 + int(lane);
                    float v = (sm.g[0][off] + sm.g[1][off]) + (sm.g[2][off] + sm.g[3][off]);
                    slots_f16[ulong(sm_pair[16 + lm]) * ulong(p.n_embd) + ulong(row_base + int(lane))] = half(sm_wt[16 + lm] * v);
                }
            }
        }
        if (cur + 32 < p1) threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

kernel void mtl_nax_llm_moe_gu_act_grp4_q4_tp(
    const device uchar* w_gate_exps [[buffer(0)]],
    const device uchar* w_up_exps [[buffer(1)]],
    const device uchar* x_raw [[buffer(2)]],
    const device int* d_act_exps [[buffer(3)]],
    const device int* d_exp_offsets [[buffer(4)]],
    const device int* d_exp_pairs [[buffer(5)]],
    const device int* d_n_act [[buffer(6)]],
    device q8_1_blk* act_q8 [[buffer(7)]],
    constant NaxQ4hcMoeGuGrpParams& p [[buffer(8)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    ushort lane [[thread_index_in_simdgroup]],
    ushort sg [[simdgroup_index_in_threadgroup]]
) {
    int grp = int(tgid.y);
    if (grp >= d_n_act[0]) return;
    int eid = d_act_exps[grp];
    int p0 = d_exp_offsets[grp];
    int p1 = d_exp_offsets[grp + 1];
    int cnt = p1 - p0;
    if (cnt <= 0) return;
    int n_tile = int(tgid.x);
    int row_base = n_tile * 32;
    if (row_base >= p.n_ff) return;
    int nblk = p.k_dim >> 5;
    int n_tiles_ff = p.n_ff >> 5;
    ulong tile_bytes = ulong(nblk) * 576ul;
    int is_up = int(sg >> 1);
    int ks = int(sg & 1);
    const device uchar* wsrc = is_up ? w_up_exps : w_gate_exps;
    const device uchar* tbase = wsrc + (ulong(eid) * ulong(n_tiles_ff) + ulong(n_tile)) * tile_bytes;
    int cx = int((lane & 1u) | ((lane >> 2u) & 2u));
    int cy = int(((lane >> 1u) & 3u) | ((lane >> 2u) & 4u));
    threadgroup float sm_g[4][4 * 32];
    for (int cur = p0; cur < p1; cur += 4) {
        int sub = min(4, p1 - cur);
        int pr[4];
        int tk[4];
        for (int m = 0; m < 4; ++m) {
            int pm = (m < sub) ? d_exp_pairs[cur + m] : d_exp_pairs[cur];
            pr[m] = pm;
            tk[m] = pm / p.topk;
        }
        float a0[4] = {0, 0, 0, 0}, a1[4] = {0, 0, 0, 0}, a2[4] = {0, 0, 0, 0}, a3[4] = {0, 0, 0, 0};
        for (int b = ks; b < nblk; b += 2) {
            const device uchar* bp = tbase + ulong(b) * 576ul;
            uint4 wv = reinterpret_cast<const device uint4*>(bp)[lane];
            half4 dw = reinterpret_cast<const device half4*>(bp + 512ul)[cy];
            uint w[4] = {wv.x, wv.y, wv.z, wv.w};
            float d[4] = {float(dw.x), float(dw.y), float(dw.z), float(dw.w)};
            half4 xl0, xh0, xl1, xh1, xl2, xh2, xl3, xh3;
            half sx0, sx1, sx2, sx3;
            nax_q4hc_load_x(x_raw, tk[0], nblk, b, cx, p.x_is_f16, xl0, xh0, sx0);
            xl1 = xl0; xh1 = xh0; sx1 = sx0; xl2 = xl0; xh2 = xh0; sx2 = sx0; xl3 = xl0; xh3 = xh0; sx3 = sx0;
            if (sub > 1) nax_q4hc_load_x(x_raw, tk[1], nblk, b, cx, p.x_is_f16, xl1, xh1, sx1);
            if (sub > 2) nax_q4hc_load_x(x_raw, tk[2], nblk, b, cx, p.x_is_f16, xl2, xh2, sx2);
            if (sub > 3) nax_q4hc_load_x(x_raw, tk[3], nblk, b, cx, p.x_is_f16, xl3, xh3, sx3);
            #pragma unroll
            for (int q = 0; q < 4; ++q) {
                half4 vlo = half4(as_type<uchar4>(w[q] & 0x0f0f0f0fu));
                half4 vhi = half4(as_type<uchar4>((w[q] >> 4) & 0x0f0f0f0fu));
                half4 r0 = fma(vlo, xl0, vhi * xh0); half2 s0 = r0.xy + r0.zw; a0[q] = fma(d[q], float((s0.x + s0.y) + sx0), a0[q]);
                if (sub > 1) { half4 r1 = fma(vlo, xl1, vhi * xh1); half2 s1 = r1.xy + r1.zw; a1[q] = fma(d[q], float((s1.x + s1.y) + sx1), a1[q]); }
                if (sub > 2) { half4 r2 = fma(vlo, xl2, vhi * xh2); half2 s2 = r2.xy + r2.zw; a2[q] = fma(d[q], float((s2.x + s2.y) + sx2), a2[q]); }
                if (sub > 3) { half4 r3 = fma(vlo, xl3, vhi * xh3); half2 s3 = r3.xy + r3.zw; a3[q] = fma(d[q], float((s3.x + s3.y) + sx3), a3[q]); }
            }
        }
        #pragma unroll
        for (int q = 0; q < 4; ++q) {
            a0[q] += simd_shuffle_xor(a0[q], 1u); a0[q] += simd_shuffle_xor(a0[q], 8u);
            if (sub > 1) { a1[q] += simd_shuffle_xor(a1[q], 1u); a1[q] += simd_shuffle_xor(a1[q], 8u); }
            if (sub > 2) { a2[q] += simd_shuffle_xor(a2[q], 1u); a2[q] += simd_shuffle_xor(a2[q], 8u); }
            if (sub > 3) { a3[q] += simd_shuffle_xor(a3[q], 1u); a3[q] += simd_shuffle_xor(a3[q], 8u); }
        }
        if (cx == 0) {
            for (int q = 0; q < 4; ++q) {
                sm_g[sg][cy + q * 8] = a0[q];
                if (sub > 1) sm_g[sg][32 + cy + q * 8] = a1[q];
                if (sub > 2) sm_g[sg][64 + cy + q * 8] = a2[q];
                if (sub > 3) sm_g[sg][96 + cy + q * 8] = a3[q];
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (int(sg) < sub) {
            int off = int(sg) * 32 + int(lane);
            float g = sm_g[0][off] + sm_g[1][off];
            float u = sm_g[2][off] + sm_g[3][off];
            float y = (row_base + int(lane) < p.n_ff) ? nax_q4hc_act(g, u, p.act_kind) : 0.0f;
            nax_store_q8_1_from_simd(y, lane, act_q8 + ulong(pr[sg]) * ulong(n_tiles_ff) + ulong(n_tile));
        }
        if (cur + 4 < p1) threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

kernel void mtl_nax_llm_moe_dn_grp4_q4_tp(
    const device uchar* w_down_exps [[buffer(0)]],
    const device q8_1_blk* act_q8 [[buffer(1)]],
    const device float* d_wtop [[buffer(2)]],
    const device int* d_act_exps [[buffer(3)]],
    const device int* d_exp_offsets [[buffer(4)]],
    const device int* d_exp_pairs [[buffer(5)]],
    const device int* d_n_act [[buffer(6)]],
    device half* slots_f16 [[buffer(7)]],
    constant NaxQ4hcMoeDnGrpParams& p [[buffer(8)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    ushort lane [[thread_index_in_simdgroup]],
    ushort sg [[simdgroup_index_in_threadgroup]]
) {
    int grp = int(tgid.y);
    if (grp >= d_n_act[0]) return;
    int eid = d_act_exps[grp];
    int p0 = d_exp_offsets[grp];
    int p1 = d_exp_offsets[grp + 1];
    int cnt = p1 - p0;
    if (cnt <= 0) return;
    int n_tile = int(tgid.x);
    int row_base = n_tile * 32;
    if (row_base >= p.n_embd) return;
    int nblk = p.n_ff >> 5;
    int n_tiles_e = p.n_embd >> 5;
    ulong tile_bytes = ulong(nblk) * 576ul;
    const device uchar* tbase = w_down_exps + (ulong(eid) * ulong(n_tiles_e) + ulong(n_tile)) * tile_bytes;
    int cx = int((lane & 1u) | ((lane >> 2u) & 2u));
    int cy = int(((lane >> 1u) & 3u) | ((lane >> 2u) & 4u));
    int pr[4];
    float wt[4];
    for (int m = 0; m < 4; ++m) {
        int pm = (m < cnt) ? d_exp_pairs[p0 + m] : d_exp_pairs[p0];
        pr[m] = pm;
        wt[m] = (m < cnt) ? d_wtop[pm] : 0.0f;
    }
    float a0[4] = {0, 0, 0, 0}, a1[4] = {0, 0, 0, 0}, a2[4] = {0, 0, 0, 0}, a3[4] = {0, 0, 0, 0};
    for (int b = int(sg); b < nblk; b += 4) {
        const device uchar* bp = tbase + ulong(b) * 576ul;
        uint4 wv = reinterpret_cast<const device uint4*>(bp)[lane];
        half4 dw = reinterpret_cast<const device half4*>(bp + 512ul)[cy];
        uint w[4] = {wv.x, wv.y, wv.z, wv.w};
        float d[4] = {float(dw.x), float(dw.y), float(dw.z), float(dw.w)};
        half4 xl0, xh0, xl1, xh1, xl2, xh2, xl3, xh3;
        half sx0, sx1, sx2, sx3;
        nax_q4hc_load_x(reinterpret_cast<const device uchar*>(act_q8), pr[0], nblk, b, cx, 0, xl0, xh0, sx0);
        xl1 = xl0; xh1 = xh0; sx1 = sx0; xl2 = xl0; xh2 = xh0; sx2 = sx0; xl3 = xl0; xh3 = xh0; sx3 = sx0;
        if (cnt > 1) nax_q4hc_load_x(reinterpret_cast<const device uchar*>(act_q8), pr[1], nblk, b, cx, 0, xl1, xh1, sx1);
        if (cnt > 2) nax_q4hc_load_x(reinterpret_cast<const device uchar*>(act_q8), pr[2], nblk, b, cx, 0, xl2, xh2, sx2);
        if (cnt > 3) nax_q4hc_load_x(reinterpret_cast<const device uchar*>(act_q8), pr[3], nblk, b, cx, 0, xl3, xh3, sx3);
        #pragma unroll
        for (int q = 0; q < 4; ++q) {
            half4 vlo = half4(as_type<uchar4>(w[q] & 0x0f0f0f0fu));
            half4 vhi = half4(as_type<uchar4>((w[q] >> 4) & 0x0f0f0f0fu));
            half4 r0 = fma(vlo, xl0, vhi * xh0); half2 s0 = r0.xy + r0.zw; a0[q] = fma(d[q], float((s0.x + s0.y) + sx0), a0[q]);
            if (cnt > 1) { half4 r1 = fma(vlo, xl1, vhi * xh1); half2 s1 = r1.xy + r1.zw; a1[q] = fma(d[q], float((s1.x + s1.y) + sx1), a1[q]); }
            if (cnt > 2) { half4 r2 = fma(vlo, xl2, vhi * xh2); half2 s2 = r2.xy + r2.zw; a2[q] = fma(d[q], float((s2.x + s2.y) + sx2), a2[q]); }
            if (cnt > 3) { half4 r3 = fma(vlo, xl3, vhi * xh3); half2 s3 = r3.xy + r3.zw; a3[q] = fma(d[q], float((s3.x + s3.y) + sx3), a3[q]); }
        }
    }
    #pragma unroll
    for (int q = 0; q < 4; ++q) {
        a0[q] += simd_shuffle_xor(a0[q], 1u); a0[q] += simd_shuffle_xor(a0[q], 8u);
        if (cnt > 1) { a1[q] += simd_shuffle_xor(a1[q], 1u); a1[q] += simd_shuffle_xor(a1[q], 8u); }
        if (cnt > 2) { a2[q] += simd_shuffle_xor(a2[q], 1u); a2[q] += simd_shuffle_xor(a2[q], 8u); }
        if (cnt > 3) { a3[q] += simd_shuffle_xor(a3[q], 1u); a3[q] += simd_shuffle_xor(a3[q], 8u); }
    }
    threadgroup float sm_g[4][4 * 32];
    if (cx == 0) {
        for (int q = 0; q < 4; ++q) {
            sm_g[sg][cy + q * 8] = a0[q];
            if (cnt > 1) sm_g[sg][32 + cy + q * 8] = a1[q];
            if (cnt > 2) sm_g[sg][64 + cy + q * 8] = a2[q];
            if (cnt > 3) sm_g[sg][96 + cy + q * 8] = a3[q];
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (int(sg) < cnt && row_base + int(lane) < p.n_embd) {
        int off = int(sg) * 32 + int(lane);
        float v = (sm_g[0][off] + sm_g[1][off]) + (sm_g[2][off] + sm_g[3][off]);
        slots_f16[ulong(pr[sg]) * ulong(p.n_embd) + ulong(row_base + int(lane))] = half(wt[sg] * v);
    }
}

inline void nax_q4hc_load_x_f32(const device uchar* x_raw, int tok, int nblk, int b, int cx, int x_is_f16, thread float4& xl, thread float4& xh) {
    if (x_is_f16 != 0) {
        const device half4* xf = reinterpret_cast<const device half4*>(x_raw) + ulong(tok) * ulong(nblk * 8);
        xl = float4(xf[b * 8 + cx]);
        xh = float4(xf[b * 8 + 4 + cx]);
    } else {
        const device q8_1_blk* xq = reinterpret_cast<const device q8_1_blk*>(x_raw);
        q8_1_blk xb = xq[ulong(tok) * ulong(nblk) + ulong(b)];
        float xd = xb.d;
        xl = float4(xb.q[cx]) * xd;
        xh = float4(xb.q[4 + cx]) * xd;
    }
}

kernel void mtl_nax_llm_moe_gu_act_grp8_q4_tp(
    const device uchar* w_gate_exps [[buffer(0)]],
    const device uchar* w_up_exps [[buffer(1)]],
    const device uchar* x_raw [[buffer(2)]],
    const device int* d_act_exps [[buffer(3)]],
    const device int* d_exp_offsets [[buffer(4)]],
    const device int* d_exp_pairs [[buffer(5)]],
    const device int* d_n_act [[buffer(6)]],
    device q8_1_blk* act_q8 [[buffer(7)]],
    constant NaxQ4hcMoeGuGrpParams& p [[buffer(8)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    ushort lane [[thread_index_in_simdgroup]],
    ushort sg [[simdgroup_index_in_threadgroup]]
) {
    int grp = int(tgid.y);
    if (grp >= d_n_act[0]) return;
    int eid = d_act_exps[grp];
    int p0 = d_exp_offsets[grp];
    int p1 = d_exp_offsets[grp + 1];
    int cnt = p1 - p0;
    if (cnt <= 0) return;
    int n_tile = int(tgid.x);
    int row_base = n_tile * 32;
    if (row_base >= p.n_ff) return;
    int nblk = p.k_dim >> 5;
    int n_tiles_ff = p.n_ff >> 5;
    ulong tile_bytes = ulong(nblk) * 576ul;
    int is_up = int(sg >> 1);
    int ks = int(sg & 1);
    const device uchar* wsrc = is_up ? w_up_exps : w_gate_exps;
    const device uchar* tbase = wsrc + (ulong(eid) * ulong(n_tiles_ff) + ulong(n_tile)) * tile_bytes;
    int cx = int((lane & 1u) | ((lane >> 2u) & 2u));
    int cy = int(((lane >> 1u) & 3u) | ((lane >> 2u) & 4u));
    threadgroup float sm_g[4][4 * 32];

    if (cnt == 1) {
        int pm = d_exp_pairs[p0];
        int tok = pm / p.topk;
        float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
        int chunk = (nblk + 1) >> 1;
        int b0 = ks * chunk;
        int b1 = min(nblk, b0 + chunk);
        if (b0 < b1) {
            const device uchar* bp = tbase + ulong(b0) * 576ul;
            uint4 wv = reinterpret_cast<const device uint4*>(bp)[lane];
            half4 dw = reinterpret_cast<const device half4*>(bp + 512ul)[cy];
            float4 xl, xh;
            nax_q4hc_load_x_f32(x_raw, tok, nblk, b0, cx, p.x_is_f16, xl, xh);
            for (int b = b0; b < b1; ++b) {
                uint4 wv_n;
                half4 dw_n;
                float4 xl_n, xh_n;
                if (b + 1 < b1) {
                    const device uchar* bpn = tbase + ulong(b + 1) * 576ul;
                    wv_n = reinterpret_cast<const device uint4*>(bpn)[lane];
                    dw_n = reinterpret_cast<const device half4*>(bpn + 512ul)[cy];
                    nax_q4hc_load_x_f32(x_raw, tok, nblk, b + 1, cx, p.x_is_f16, xl_n, xh_n);
                }
                float4 lo0 = q4_magic_nib_f4(wv.x);
                float4 hi0 = q4_magic_nib_f4(wv.x >> 4);
                a0 = fma(float(dw.x), dot(lo0, xl) + dot(hi0, xh), a0);
                float4 lo1 = q4_magic_nib_f4(wv.y);
                float4 hi1 = q4_magic_nib_f4(wv.y >> 4);
                a1 = fma(float(dw.y), dot(lo1, xl) + dot(hi1, xh), a1);
                float4 lo2 = q4_magic_nib_f4(wv.z);
                float4 hi2 = q4_magic_nib_f4(wv.z >> 4);
                a2 = fma(float(dw.z), dot(lo2, xl) + dot(hi2, xh), a2);
                float4 lo3 = q4_magic_nib_f4(wv.w);
                float4 hi3 = q4_magic_nib_f4(wv.w >> 4);
                a3 = fma(float(dw.w), dot(lo3, xl) + dot(hi3, xh), a3);
                wv = wv_n; dw = dw_n; xl = xl_n; xh = xh_n;
            }
        }
        a0 += simd_shuffle_xor(a0, 1u); a0 += simd_shuffle_xor(a0, 8u);
        a1 += simd_shuffle_xor(a1, 1u); a1 += simd_shuffle_xor(a1, 8u);
        a2 += simd_shuffle_xor(a2, 1u); a2 += simd_shuffle_xor(a2, 8u);
        a3 += simd_shuffle_xor(a3, 1u); a3 += simd_shuffle_xor(a3, 8u);
        if (cx == 0) {
            sm_g[sg][cy + 0] = a0;
            sm_g[sg][cy + 8] = a1;
            sm_g[sg][cy + 16] = a2;
            sm_g[sg][cy + 24] = a3;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg == 0) {
            float g = sm_g[0][lane] + sm_g[1][lane];
            float u = sm_g[2][lane] + sm_g[3][lane];
            float y = (row_base + int(lane) < p.n_ff) ? nax_q4hc_act(g, u, p.act_kind) : 0.0f;
            nax_store_q8_1_from_simd(y, lane, act_q8 + ulong(pm) * ulong(n_tiles_ff) + ulong(n_tile));
        }
        return;
    }

    if (cnt == 2) {
        int pm0 = d_exp_pairs[p0];
        int pm1 = d_exp_pairs[p0 + 1];
        int tk0 = pm0 / p.topk;
        int tk1 = pm1 / p.topk;
        float a0[4] = {0, 0, 0, 0}, a1[4] = {0, 0, 0, 0};
        int chunk = (nblk + 1) >> 1;
        int b0 = ks * chunk;
        int b1 = min(nblk, b0 + chunk);
        if (b0 < b1) {
            const device uchar* bp = tbase + ulong(b0) * 576ul;
            uint4 wv = reinterpret_cast<const device uint4*>(bp)[lane];
            half4 dw = reinterpret_cast<const device half4*>(bp + 512ul)[cy];
            float4 xl0, xh0, xl1, xh1;
            nax_q4hc_load_x_f32(x_raw, tk0, nblk, b0, cx, p.x_is_f16, xl0, xh0);
            nax_q4hc_load_x_f32(x_raw, tk1, nblk, b0, cx, p.x_is_f16, xl1, xh1);
            for (int b = b0; b < b1; ++b) {
                uint4 wv_n;
                half4 dw_n;
                float4 xl0_n, xh0_n, xl1_n, xh1_n;
                if (b + 1 < b1) {
                    const device uchar* bpn = tbase + ulong(b + 1) * 576ul;
                    wv_n = reinterpret_cast<const device uint4*>(bpn)[lane];
                    dw_n = reinterpret_cast<const device half4*>(bpn + 512ul)[cy];
                    nax_q4hc_load_x_f32(x_raw, tk0, nblk, b + 1, cx, p.x_is_f16, xl0_n, xh0_n);
                    nax_q4hc_load_x_f32(x_raw, tk1, nblk, b + 1, cx, p.x_is_f16, xl1_n, xh1_n);
                }
                uint w[4] = {wv.x, wv.y, wv.z, wv.w};
                float d[4] = {float(dw.x), float(dw.y), float(dw.z), float(dw.w)};
                #pragma unroll
                for (int q = 0; q < 4; ++q) {
                    float4 vlo = q4_magic_nib_f4(w[q]);
                    float4 vhi = q4_magic_nib_f4(w[q] >> 4);
                    a0[q] = fma(d[q], dot(vlo, xl0) + dot(vhi, xh0), a0[q]);
                    a1[q] = fma(d[q], dot(vlo, xl1) + dot(vhi, xh1), a1[q]);
                }
                wv = wv_n; dw = dw_n;
                xl0 = xl0_n; xh0 = xh0_n;
                xl1 = xl1_n; xh1 = xh1_n;
            }
        }
        #pragma unroll
        for (int q = 0; q < 4; ++q) {
            a0[q] += simd_shuffle_xor(a0[q], 1u); a0[q] += simd_shuffle_xor(a0[q], 8u);
            a1[q] += simd_shuffle_xor(a1[q], 1u); a1[q] += simd_shuffle_xor(a1[q], 8u);
        }
        if (cx == 0) {
            for (int q = 0; q < 4; ++q) {
                sm_g[sg][cy + q * 8] = a0[q];
                sm_g[sg][32 + cy + q * 8] = a1[q];
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg < 2) {
            int off = int(sg) * 32 + int(lane);
            float g = sm_g[0][off] + sm_g[1][off];
            float u = sm_g[2][off] + sm_g[3][off];
            float y = (row_base + int(lane) < p.n_ff) ? nax_q4hc_act(g, u, p.act_kind) : 0.0f;
            int pm = (sg == 0) ? pm0 : pm1;
            nax_store_q8_1_from_simd(y, lane, act_q8 + ulong(pm) * ulong(n_tiles_ff) + ulong(n_tile));
        }
        return;
    }

    for (int cur = p0; cur < p1; cur += 4) {
        int nc = min(4, p1 - cur);
        int pr[4];
        int tk[4];
        for (int m = 0; m < 4; ++m) {
            int pm = (m < nc) ? d_exp_pairs[cur + m] : d_exp_pairs[cur];
            pr[m] = pm;
            tk[m] = pm / p.topk;
        }
        float a0[4] = {0, 0, 0, 0}, a1[4] = {0, 0, 0, 0}, a2[4] = {0, 0, 0, 0}, a3[4] = {0, 0, 0, 0};
        int chunk = (nblk + 1) >> 1;
        int b0 = ks * chunk;
        int b1 = min(nblk, b0 + chunk);
        if (b0 < b1) {
            const device uchar* bp = tbase + ulong(b0) * 576ul;
            uint4 wv = reinterpret_cast<const device uint4*>(bp)[lane];
            half4 dw = reinterpret_cast<const device half4*>(bp + 512ul)[cy];
            for (int b = b0; b < b1; ++b) {
                uint4 wv_n;
                half4 dw_n;
                if (b + 1 < b1) {
                    const device uchar* bpn = tbase + ulong(b + 1) * 576ul;
                    wv_n = reinterpret_cast<const device uint4*>(bpn)[lane];
                    dw_n = reinterpret_cast<const device half4*>(bpn + 512ul)[cy];
                }
                uint w[4] = {wv.x, wv.y, wv.z, wv.w};
                float d[4] = {float(dw.x), float(dw.y), float(dw.z), float(dw.w)};
                half4 xl0, xh0, xl1, xh1, xl2, xh2, xl3, xh3;
                half sx0, sx1, sx2, sx3;
                nax_q4hc_load_x(x_raw, tk[0], nblk, b, cx, p.x_is_f16, xl0, xh0, sx0);
                xl1 = xl0; xh1 = xh0; sx1 = sx0; xl2 = xl0; xh2 = xh0; sx2 = sx0; xl3 = xl0; xh3 = xh0; sx3 = sx0;
                if (nc > 1) nax_q4hc_load_x(x_raw, tk[1], nblk, b, cx, p.x_is_f16, xl1, xh1, sx1);
                if (nc > 2) nax_q4hc_load_x(x_raw, tk[2], nblk, b, cx, p.x_is_f16, xl2, xh2, sx2);
                if (nc > 3) nax_q4hc_load_x(x_raw, tk[3], nblk, b, cx, p.x_is_f16, xl3, xh3, sx3);
                #pragma unroll
                for (int q = 0; q < 4; ++q) {
                    half4 vlo = q4_magic_nib_h4(w[q]);
                    half4 vhi = q4_magic_nib_h4(w[q] >> 4);
                    half4 p0 = fma(vlo, xl0, vhi * xh0); half2 q0 = p0.xy + p0.zw; a0[q] = fma(d[q], float((q0.x + q0.y) + sx0), a0[q]);
                    if (nc > 1) { half4 p1 = fma(vlo, xl1, vhi * xh1); half2 q1 = p1.xy + p1.zw; a1[q] = fma(d[q], float((q1.x + q1.y) + sx1), a1[q]); }
                    if (nc > 2) { half4 p2 = fma(vlo, xl2, vhi * xh2); half2 q2 = p2.xy + p2.zw; a2[q] = fma(d[q], float((q2.x + q2.y) + sx2), a2[q]); }
                    if (nc > 3) { half4 p3 = fma(vlo, xl3, vhi * xh3); half2 q3 = p3.xy + p3.zw; a3[q] = fma(d[q], float((q3.x + q3.y) + sx3), a3[q]); }
                }
                wv = wv_n; dw = dw_n;
            }
        }
        #pragma unroll
        for (int q = 0; q < 4; ++q) {
            a0[q] += simd_shuffle_xor(a0[q], 1u); a0[q] += simd_shuffle_xor(a0[q], 8u);
            if (nc > 1) { a1[q] += simd_shuffle_xor(a1[q], 1u); a1[q] += simd_shuffle_xor(a1[q], 8u); }
            if (nc > 2) { a2[q] += simd_shuffle_xor(a2[q], 1u); a2[q] += simd_shuffle_xor(a2[q], 8u); }
            if (nc > 3) { a3[q] += simd_shuffle_xor(a3[q], 1u); a3[q] += simd_shuffle_xor(a3[q], 8u); }
        }
        if (cx == 0) {
            for (int q = 0; q < 4; ++q) {
                sm_g[sg][cy + q * 8] = a0[q];
                if (nc > 1) sm_g[sg][32 + cy + q * 8] = a1[q];
                if (nc > 2) sm_g[sg][64 + cy + q * 8] = a2[q];
                if (nc > 3) sm_g[sg][96 + cy + q * 8] = a3[q];
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (int(sg) < nc) {
            int off = int(sg) * 32 + int(lane);
            float g = sm_g[0][off] + sm_g[1][off];
            float u = sm_g[2][off] + sm_g[3][off];
            float y = (row_base + int(lane) < p.n_ff) ? nax_q4hc_act(g, u, p.act_kind) : 0.0f;
            nax_store_q8_1_from_simd(y, lane, act_q8 + ulong(pr[sg]) * ulong(n_tiles_ff) + ulong(n_tile));
        }
        if (cur + 4 < p1) threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

kernel void mtl_nax_llm_moe_dn_grp8_q4_tp(
    const device uchar* w_down_exps [[buffer(0)]],
    const device q8_1_blk* act_q8 [[buffer(1)]],
    const device float* d_wtop [[buffer(2)]],
    const device int* d_act_exps [[buffer(3)]],
    const device int* d_exp_offsets [[buffer(4)]],
    const device int* d_exp_pairs [[buffer(5)]],
    const device int* d_n_act [[buffer(6)]],
    device half* slots_f16 [[buffer(7)]],
    constant NaxQ4hcMoeDnGrpParams& p [[buffer(8)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    ushort lane [[thread_index_in_simdgroup]],
    ushort sg [[simdgroup_index_in_threadgroup]]
) {
    int grp = int(tgid.y);
    if (grp >= d_n_act[0]) return;
    int eid = d_act_exps[grp];
    int p0 = d_exp_offsets[grp];
    int p1 = d_exp_offsets[grp + 1];
    int cnt = p1 - p0;
    if (cnt <= 0) return;
    int n_tile = int(tgid.x);
    int row_base = n_tile * 32;
    if (row_base >= p.n_embd) return;
    int nblk = p.n_ff >> 5;
    int n_tiles_e = p.n_embd >> 5;
    ulong tile_bytes = ulong(nblk) * 576ul;
    const device uchar* tbase = w_down_exps + (ulong(eid) * ulong(n_tiles_e) + ulong(n_tile)) * tile_bytes;
    int cx = int((lane & 1u) | ((lane >> 2u) & 2u));
    int cy = int(((lane >> 1u) & 3u) | ((lane >> 2u) & 4u));
    threadgroup float sm_g[4][4 * 32];

    if (cnt == 1) {
        int pm = d_exp_pairs[p0];
        float wt = d_wtop[pm];
        float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
        int chunk = (nblk + 3) >> 2;
        int b0 = int(sg) * chunk;
        int b1 = min(nblk, b0 + chunk);
        if (b0 < b1) {
            const device uchar* bp = tbase + ulong(b0) * 576ul;
            uint4 wv = reinterpret_cast<const device uint4*>(bp)[lane];
            half4 dw = reinterpret_cast<const device half4*>(bp + 512ul)[cy];
            q8_1_blk xb = act_q8[ulong(pm) * ulong(nblk) + ulong(b0)];
            for (int b = b0; b < b1; ++b) {
                uint4 wv_n;
                half4 dw_n;
                q8_1_blk xb_n;
                if (b + 1 < b1) {
                    const device uchar* bpn = tbase + ulong(b + 1) * 576ul;
                    wv_n = reinterpret_cast<const device uint4*>(bpn)[lane];
                    dw_n = reinterpret_cast<const device half4*>(bpn + 512ul)[cy];
                    xb_n = act_q8[ulong(pm) * ulong(nblk) + ulong(b + 1)];
                }
                float xd = xb.d;
                float4 xl = float4(xb.q[cx]);
                float4 xh = float4(xb.q[4 + cx]);
                float4 lo0 = q4_magic_nib_f4(wv.x);
                float4 hi0 = q4_magic_nib_f4(wv.x >> 4);
                a0 = fma(float(dw.x) * xd, dot(lo0, xl) + dot(hi0, xh), a0);
                float4 lo1 = q4_magic_nib_f4(wv.y);
                float4 hi1 = q4_magic_nib_f4(wv.y >> 4);
                a1 = fma(float(dw.y) * xd, dot(lo1, xl) + dot(hi1, xh), a1);
                float4 lo2 = q4_magic_nib_f4(wv.z);
                float4 hi2 = q4_magic_nib_f4(wv.z >> 4);
                a2 = fma(float(dw.z) * xd, dot(lo2, xl) + dot(hi2, xh), a2);
                float4 lo3 = q4_magic_nib_f4(wv.w);
                float4 hi3 = q4_magic_nib_f4(wv.w >> 4);
                a3 = fma(float(dw.w) * xd, dot(lo3, xl) + dot(hi3, xh), a3);
                wv = wv_n; dw = dw_n; xb = xb_n;
            }
        }
        a0 += simd_shuffle_xor(a0, 1u); a0 += simd_shuffle_xor(a0, 8u);
        a1 += simd_shuffle_xor(a1, 1u); a1 += simd_shuffle_xor(a1, 8u);
        a2 += simd_shuffle_xor(a2, 1u); a2 += simd_shuffle_xor(a2, 8u);
        a3 += simd_shuffle_xor(a3, 1u); a3 += simd_shuffle_xor(a3, 8u);
        if (cx == 0) {
            sm_g[sg][cy + 0] = a0;
            sm_g[sg][cy + 8] = a1;
            sm_g[sg][cy + 16] = a2;
            sm_g[sg][cy + 24] = a3;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg == 0 && row_base + int(lane) < p.n_embd) {
            float v = (sm_g[0][lane] + sm_g[1][lane]) + (sm_g[2][lane] + sm_g[3][lane]);
            slots_f16[ulong(pm) * ulong(p.n_embd) + ulong(row_base + int(lane))] = half(wt * v);
        }
        return;
    }

    if (cnt == 2) {
        int pm0 = d_exp_pairs[p0];
        int pm1 = d_exp_pairs[p0 + 1];
        float wt0 = d_wtop[pm0];
        float wt1 = d_wtop[pm1];
        float a0[4] = {0, 0, 0, 0}, a1[4] = {0, 0, 0, 0};
        int chunk = (nblk + 3) >> 2;
        int b0 = int(sg) * chunk;
        int b1 = min(nblk, b0 + chunk);
        if (b0 < b1) {
            const device uchar* bp = tbase + ulong(b0) * 576ul;
            uint4 wv = reinterpret_cast<const device uint4*>(bp)[lane];
            half4 dw = reinterpret_cast<const device half4*>(bp + 512ul)[cy];
            q8_1_blk xb0 = act_q8[ulong(pm0) * ulong(nblk) + ulong(b0)];
            q8_1_blk xb1 = act_q8[ulong(pm1) * ulong(nblk) + ulong(b0)];
            for (int b = b0; b < b1; ++b) {
                uint4 wv_n;
                half4 dw_n;
                q8_1_blk xb0_n, xb1_n;
                if (b + 1 < b1) {
                    const device uchar* bpn = tbase + ulong(b + 1) * 576ul;
                    wv_n = reinterpret_cast<const device uint4*>(bpn)[lane];
                    dw_n = reinterpret_cast<const device half4*>(bpn + 512ul)[cy];
                    xb0_n = act_q8[ulong(pm0) * ulong(nblk) + ulong(b + 1)];
                    xb1_n = act_q8[ulong(pm1) * ulong(nblk) + ulong(b + 1)];
                }
                float xd0 = xb0.d; float4 xl0 = float4(xb0.q[cx]), xh0 = float4(xb0.q[4 + cx]);
                float xd1 = xb1.d; float4 xl1 = float4(xb1.q[cx]), xh1 = float4(xb1.q[4 + cx]);
                uint w[4] = {wv.x, wv.y, wv.z, wv.w};
                float d[4] = {float(dw.x), float(dw.y), float(dw.z), float(dw.w)};
                #pragma unroll
                for (int q = 0; q < 4; ++q) {
                    float4 vlo = q4_magic_nib_f4(w[q]);
                    float4 vhi = q4_magic_nib_f4(w[q] >> 4);
                    a0[q] = fma(d[q] * xd0, dot(vlo, xl0) + dot(vhi, xh0), a0[q]);
                    a1[q] = fma(d[q] * xd1, dot(vlo, xl1) + dot(vhi, xh1), a1[q]);
                }
                wv = wv_n; dw = dw_n; xb0 = xb0_n; xb1 = xb1_n;
            }
        }
        #pragma unroll
        for (int q = 0; q < 4; ++q) {
            a0[q] += simd_shuffle_xor(a0[q], 1u); a0[q] += simd_shuffle_xor(a0[q], 8u);
            a1[q] += simd_shuffle_xor(a1[q], 1u); a1[q] += simd_shuffle_xor(a1[q], 8u);
        }
        if (cx == 0) {
            for (int q = 0; q < 4; ++q) {
                sm_g[sg][cy + q * 8] = a0[q];
                sm_g[sg][32 + cy + q * 8] = a1[q];
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg < 2 && row_base + int(lane) < p.n_embd) {
            int off = int(sg) * 32 + int(lane);
            float v = (sm_g[0][off] + sm_g[1][off]) + (sm_g[2][off] + sm_g[3][off]);
            int pm = (sg == 0) ? pm0 : pm1;
            float wt = (sg == 0) ? wt0 : wt1;
            slots_f16[ulong(pm) * ulong(p.n_embd) + ulong(row_base + int(lane))] = half(wt * v);
        }
        return;
    }

    for (int cur = p0; cur < p1; cur += 4) {
        int nc = min(4, p1 - cur);
        int pr[4];
        float wt[4];
        for (int m = 0; m < 4; ++m) {
            int pm = (m < nc) ? d_exp_pairs[cur + m] : d_exp_pairs[cur];
            pr[m] = pm;
            wt[m] = (m < nc) ? d_wtop[pm] : 0.0f;
        }
        float a0[4] = {0, 0, 0, 0}, a1[4] = {0, 0, 0, 0}, a2[4] = {0, 0, 0, 0}, a3[4] = {0, 0, 0, 0};
        int chunk = (nblk + 3) >> 2;
        int b0 = int(sg) * chunk;
        int b1 = min(nblk, b0 + chunk);
        if (b0 < b1) {
            const device uchar* bp = tbase + ulong(b0) * 576ul;
            uint4 wv = reinterpret_cast<const device uint4*>(bp)[lane];
            half4 dw = reinterpret_cast<const device half4*>(bp + 512ul)[cy];
            for (int b = b0; b < b1; ++b) {
                uint4 wv_n;
                half4 dw_n;
                if (b + 1 < b1) {
                    const device uchar* bpn = tbase + ulong(b + 1) * 576ul;
                    wv_n = reinterpret_cast<const device uint4*>(bpn)[lane];
                    dw_n = reinterpret_cast<const device half4*>(bpn + 512ul)[cy];
                }
                uint w[4] = {wv.x, wv.y, wv.z, wv.w};
                float d[4] = {float(dw.x), float(dw.y), float(dw.z), float(dw.w)};
                float4 xl0, xh0, xl1, xh1, xl2, xh2, xl3, xh3;
                nax_q4hc_load_x_f32(reinterpret_cast<const device uchar*>(act_q8), pr[0], nblk, b, cx, 0, xl0, xh0);
                xl1 = xl0; xh1 = xh0; xl2 = xl0; xh2 = xh0; xl3 = xl0; xh3 = xh0;
                if (nc > 1) nax_q4hc_load_x_f32(reinterpret_cast<const device uchar*>(act_q8), pr[1], nblk, b, cx, 0, xl1, xh1);
                if (nc > 2) nax_q4hc_load_x_f32(reinterpret_cast<const device uchar*>(act_q8), pr[2], nblk, b, cx, 0, xl2, xh2);
                if (nc > 3) nax_q4hc_load_x_f32(reinterpret_cast<const device uchar*>(act_q8), pr[3], nblk, b, cx, 0, xl3, xh3);
                #pragma unroll
                for (int q = 0; q < 4; ++q) {
                    float4 vlo = q4_magic_nib_f4(w[q]);
                    float4 vhi = q4_magic_nib_f4(w[q] >> 4);
                    a0[q] = fma(d[q], dot(vlo, xl0) + dot(vhi, xh0), a0[q]);
                    if (nc > 1) a1[q] = fma(d[q], dot(vlo, xl1) + dot(vhi, xh1), a1[q]);
                    if (nc > 2) a2[q] = fma(d[q], dot(vlo, xl2) + dot(vhi, xh2), a2[q]);
                    if (nc > 3) a3[q] = fma(d[q], dot(vlo, xl3) + dot(vhi, xh3), a3[q]);
                }
                wv = wv_n; dw = dw_n;
            }
        }
        #pragma unroll
        for (int q = 0; q < 4; ++q) {
            a0[q] += simd_shuffle_xor(a0[q], 1u); a0[q] += simd_shuffle_xor(a0[q], 8u);
            if (nc > 1) { a1[q] += simd_shuffle_xor(a1[q], 1u); a1[q] += simd_shuffle_xor(a1[q], 8u); }
            if (nc > 2) { a2[q] += simd_shuffle_xor(a2[q], 1u); a2[q] += simd_shuffle_xor(a2[q], 8u); }
            if (nc > 3) { a3[q] += simd_shuffle_xor(a3[q], 1u); a3[q] += simd_shuffle_xor(a3[q], 8u); }
        }
        if (cx == 0) {
            for (int q = 0; q < 4; ++q) {
                sm_g[sg][cy + q * 8] = a0[q];
                if (nc > 1) sm_g[sg][32 + cy + q * 8] = a1[q];
                if (nc > 2) sm_g[sg][64 + cy + q * 8] = a2[q];
                if (nc > 3) sm_g[sg][96 + cy + q * 8] = a3[q];
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (int(sg) < nc && row_base + int(lane) < p.n_embd) {
            int off = int(sg) * 32 + int(lane);
            float v = (sm_g[0][off] + sm_g[1][off]) + (sm_g[2][off] + sm_g[3][off]);
            slots_f16[ulong(pr[sg]) * ulong(p.n_embd) + ulong(row_base + int(lane))] = half(wt[sg] * v);
        }
        if (cur + 4 < p1) threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

struct NaxHcUpCollapseParams {
    int n_embd;
    int low_rank;
    int hc_mult;
    int b_cnt;
    int write_q8;
};

kernel void mtl_nax_hc_up_collapse_q4_tp_b1(
    const device uchar* W [[buffer(0)]],
    const device q8_1_blk* xq [[buffer(1)]],
    const device float* norm_buf [[buffer(2)]],
    device float* dst [[buffer(3)]],
    device q8_1_blk* q8_out [[buffer(4)]],
    constant NaxHcUpCollapseParams& p [[buffer(5)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    int n_tile = int(tgid);
    int row_base = n_tile * 32;
    if (row_base >= p.n_embd) return;
    uint wid = tid >> 5;
    uint lane = tid & 31u;
    int nblk = p.low_rank >> 5;
    int n_tiles_e = p.n_embd >> 5;
    ulong tile_bytes = ulong(nblk) * 576ul;
    int cx = int((lane & 1u) | ((lane >> 2u) & 2u));
    int cy = int(((lane >> 1u) & 3u) | ((lane >> 2u) & 4u));
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    if (int(wid) < p.hc_mult) {
        const device uchar* tbase = W + ulong(int(wid) * n_tiles_e + n_tile) * tile_bytes;
        if (nblk > 0) {
            const device uchar* bp = tbase;
            uint4 wv = reinterpret_cast<const device uint4*>(bp)[lane];
            half4 dw = reinterpret_cast<const device half4*>(bp + 512ul)[cy];
            for (int b = 0; b < nblk; ++b) {
                uint4 wv_n;
                half4 dw_n;
                if (b + 1 < nblk) {
                    const device uchar* bpn = tbase + ulong(b + 1) * 576ul;
                    wv_n = reinterpret_cast<const device uint4*>(bpn)[lane];
                    dw_n = reinterpret_cast<const device half4*>(bpn + 512ul)[cy];
                }
                const device q8_1_blk& xb = xq[b];
                half4 hqlo = half4(xb.q[cx]);
                half4 hqhi = half4(xb.q[4 + cx]);
                float xd = xb.d;
                half2 h2 = (hqlo.xy + hqlo.zw) + (hqhi.xy + hqhi.zw);
                half mq8 = half(-8.0h) * (h2.x + h2.y);
                uint w[4] = {wv.x, wv.y, wv.z, wv.w};
                float d[4] = {float(dw.x) * xd, float(dw.y) * xd, float(dw.z) * xd, float(dw.w) * xd};
                #pragma unroll
                for (int q = 0; q < 4; ++q) {
                    half4 p0 = fma(half4(as_type<uchar4>(w[q] & 0x0f0f0f0fu)), hqlo, half4(as_type<uchar4>((w[q] >> 4) & 0x0f0f0f0fu)) * hqhi);
                    half2 p02 = p0.xy + p0.zw;
                    acc[q] = fma(d[q], float((p02.x + p02.y) + mq8), acc[q]);
                }
                wv = wv_n;
                dw = dw_n;
            }
        }
        #pragma unroll
        for (int q = 0; q < 4; ++q) {
            acc[q] += simd_shuffle_xor(acc[q], 1u);
            acc[q] += simd_shuffle_xor(acc[q], 8u);
        }
    }
    threadgroup float sm[4][32];
    if (cx == 0 && int(wid) < p.hc_mult) {
        for (int q = 0; q < 4; ++q) sm[wid][cy + q * 8] = acc[q];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (wid == 0u) {
        int row = row_base + int(lane);
        float sum = 0.0f;
        if (row < p.n_embd) {
            for (int m = 0; m < p.hc_mult; ++m) {
                float g = 1.0f / (1.0f + exp(-sm[m][lane]));
                sum = fma(norm_buf[ulong(m) * ulong(p.n_embd) + ulong(row)], g, sum);
            }
        }
        float val = sum / float(p.hc_mult);
        if (row < p.n_embd) dst[row] = val;
        if (p.write_q8 != 0) nax_store_q8_1_from_simd(val, lane, q8_out + ulong(n_tile));
    }
}

kernel void mtl_nax_hc_up_collapse_q4_tp_b4(
    const device uchar* W [[buffer(0)]],
    const device half* Xh [[buffer(1)]],
    const device float* norm_buf [[buffer(2)]],
    device float* dst [[buffer(3)]],
    device half* dst_h [[buffer(4)]],
    constant NaxHcUpCollapseParams& p [[buffer(5)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    int n_tile = int(tgid.x);
    int row_base = n_tile * 32;
    int t0 = int(tgid.y) * 4;
    int b_cnt = min(4, p.b_cnt - t0);
    if (row_base >= p.n_embd || b_cnt <= 0) return;
    uint wid = tid >> 5;
    uint lane = tid & 31u;
    int nblk = p.low_rank >> 5;
    int n_tiles_e = p.n_embd >> 5;
    ulong tile_bytes = ulong(nblk) * 576ul;
    int cx = int((lane & 1u) | ((lane >> 2u) & 2u));
    int cy = int(((lane >> 1u) & 3u) | ((lane >> 2u) & 4u));
    ulong k_ul = ulong(p.low_rank);
    const device half* Xh_base = Xh + ulong(t0) * k_ul;
    float a0[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float a1[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float a2[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float a3[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    if (int(wid & 3u) < p.hc_mult) {
        int hm = int(wid & 3u);
        int ks = int(wid >> 2);
        int chunk = (nblk + 1) >> 1;
        int kb0 = ks * chunk;
        int kb1 = min(nblk, kb0 + chunk);
        const device uchar* tbase = W + ulong(hm * n_tiles_e + n_tile) * tile_bytes;
        if (kb0 < kb1) {
            const device uchar* bp = tbase + ulong(kb0) * 576ul;
            uint4 wv = reinterpret_cast<const device uint4*>(bp)[lane];
            half4 dw = reinterpret_cast<const device half4*>(bp + 512ul)[cy];
            for (int b = kb0; b < kb1; ++b) {
                uint4 wv_n;
                half4 dw_n;
                if (b + 1 < kb1) {
                    const device uchar* bpn = tbase + ulong(b + 1) * 576ul;
                    wv_n = reinterpret_cast<const device uint4*>(bpn)[lane];
                    dw_n = reinterpret_cast<const device half4*>(bpn + 512ul)[cy];
                }
                ulong x_off = ulong(b) * 32ul;
                const device half4* xm0 = reinterpret_cast<const device half4*>(Xh_base + x_off);
                half4 xl0 = xm0[cx], xh0 = xm0[4 + cx];
                half2 s20 = (xl0.xy + xl0.zw) + (xh0.xy + xh0.zw);
                half sx0 = half(-8.0h) * (s20.x + s20.y);
                half4 xl1 = half4(0.0h), xh1 = half4(0.0h), xl2 = half4(0.0h), xh2 = half4(0.0h), xl3 = half4(0.0h), xh3 = half4(0.0h);
                half sx1 = 0.0h, sx2 = 0.0h, sx3 = 0.0h;
                if (b_cnt > 1) {
                    const device half4* xm1 = reinterpret_cast<const device half4*>(Xh_base + k_ul + x_off);
                    xl1 = xm1[cx]; xh1 = xm1[4 + cx];
                    half2 s21 = (xl1.xy + xl1.zw) + (xh1.xy + xh1.zw);
                    sx1 = half(-8.0h) * (s21.x + s21.y);
                }
                if (b_cnt > 2) {
                    const device half4* xm2 = reinterpret_cast<const device half4*>(Xh_base + k_ul * 2ul + x_off);
                    xl2 = xm2[cx]; xh2 = xm2[4 + cx];
                    half2 s22 = (xl2.xy + xl2.zw) + (xh2.xy + xh2.zw);
                    sx2 = half(-8.0h) * (s22.x + s22.y);
                }
                if (b_cnt > 3) {
                    const device half4* xm3 = reinterpret_cast<const device half4*>(Xh_base + k_ul * 3ul + x_off);
                    xl3 = xm3[cx]; xh3 = xm3[4 + cx];
                    half2 s23 = (xl3.xy + xl3.zw) + (xh3.xy + xh3.zw);
                    sx3 = half(-8.0h) * (s23.x + s23.y);
                }
                uint w[4] = {wv.x, wv.y, wv.z, wv.w};
                float d[4] = {float(dw.x), float(dw.y), float(dw.z), float(dw.w)};
                #pragma unroll
                for (int q = 0; q < 4; ++q) {
                    half4 lq = half4(as_type<uchar4>(w[q] & 0x0f0f0f0fu));
                    half4 hq = half4(as_type<uchar4>((w[q] >> 4) & 0x0f0f0f0fu));
                    half4 p0 = fma(lq, xl0, hq * xh0); half2 q0 = p0.xy + p0.zw; a0[q] = fma(d[q], float((q0.x + q0.y) + sx0), a0[q]);
                    if (b_cnt > 1) { half4 p1 = fma(lq, xl1, hq * xh1); half2 q1 = p1.xy + p1.zw; a1[q] = fma(d[q], float((q1.x + q1.y) + sx1), a1[q]); }
                    if (b_cnt > 2) { half4 p2 = fma(lq, xl2, hq * xh2); half2 q2 = p2.xy + p2.zw; a2[q] = fma(d[q], float((q2.x + q2.y) + sx2), a2[q]); }
                    if (b_cnt > 3) { half4 p3 = fma(lq, xl3, hq * xh3); half2 q3 = p3.xy + p3.zw; a3[q] = fma(d[q], float((q3.x + q3.y) + sx3), a3[q]); }
                }
                wv = wv_n;
                dw = dw_n;
            }
        }
        #pragma unroll
        for (int q = 0; q < 4; ++q) {
            a0[q] += simd_shuffle_xor(a0[q], 1u); a0[q] += simd_shuffle_xor(a0[q], 8u);
            if (b_cnt > 1) { a1[q] += simd_shuffle_xor(a1[q], 1u); a1[q] += simd_shuffle_xor(a1[q], 8u); }
            if (b_cnt > 2) { a2[q] += simd_shuffle_xor(a2[q], 1u); a2[q] += simd_shuffle_xor(a2[q], 8u); }
            if (b_cnt > 3) { a3[q] += simd_shuffle_xor(a3[q], 1u); a3[q] += simd_shuffle_xor(a3[q], 8u); }
        }
    }
    threadgroup float sm[4][8][32];
    if (cx == 0 && int(wid & 3u) < p.hc_mult) {
        for (int q = 0; q < 4; ++q) {
            sm[0][wid][cy + q * 8] = a0[q];
            if (b_cnt > 1) sm[1][wid][cy + q * 8] = a1[q];
            if (b_cnt > 2) sm[2][wid][cy + q * 8] = a2[q];
            if (b_cnt > 3) sm[3][wid][cy + q * 8] = a3[q];
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (int(wid) < b_cnt && row_base + int(lane) < p.n_embd) {
        int t = int(wid);
        int tg = t0 + t;
        int row = row_base + int(lane);
        ulong base = ulong(tg) * ulong(p.hc_mult * p.n_embd);
        float sum = 0.0f;
        if ((p.write_q8 & 4) != 0) {
            const device half* nh = reinterpret_cast<const device half*>(norm_buf);
            for (int m = 0; m < p.hc_mult; ++m) {
                float g = 1.0f / (1.0f + exp(-(sm[t][m][lane] + sm[t][m + 4][lane])));
                sum = fma(float(nh[base + ulong(m) * ulong(p.n_embd) + ulong(row)]), g, sum);
            }
        } else {
            for (int m = 0; m < p.hc_mult; ++m) {
                float g = 1.0f / (1.0f + exp(-(sm[t][m][lane] + sm[t][m + 4][lane])));
                sum = fma(norm_buf[base + ulong(m) * ulong(p.n_embd) + ulong(row)], g, sum);
            }
        }
        float val = sum / float(p.hc_mult);
        ulong oi = ulong(tg) * ulong(p.n_embd) + ulong(row);
        dst[oi] = val;
        if ((p.write_q8 & 3) == 2) dst_h[oi] = half(val);
    }
}

struct NaxPairQ4Params { int n_a; int n_b; int k; int B; };

kernel void mtl_nax_pair_q4_tp_b1(
    const device uchar* wa [[buffer(0)]],
    const device uchar* wb [[buffer(1)]],
    const device q8_1_blk* xq [[buffer(2)]],
    device float* ya [[buffer(3)]],
    device float* yb [[buffer(4)]],
    constant NaxPairQ4Params& p [[buffer(5)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    int ta_cnt = (p.n_a + 63) >> 6;
    bool is_b = (int(tgid) >= ta_cnt);
    int nt0 = (is_b ? (int(tgid) - ta_cnt) : int(tgid)) * 2;
    int n_out = is_b ? p.n_b : p.n_a;
    int row0 = nt0 * 32;
    if (row0 >= n_out) return;
    bool has1 = (row0 + 32 < n_out);
    const device uchar* W = is_b ? wb : wa;
    device float* Y = is_b ? yb : ya;
    int nblk = p.k >> 5;
    ulong tile_bytes = ulong(nblk) * 576ul;
    const device uchar* t0 = W + ulong(nt0) * tile_bytes;
    const device uchar* t1 = has1 ? (t0 + tile_bytes) : t0;
    uint wid = tid >> 5;
    uint lane = tid & 31u;
    int cx = int((lane & 1u) | ((lane >> 2u) & 2u));
    int cy = int(((lane >> 1u) & 3u) | ((lane >> 2u) & 4u));
    float a0[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float a1[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    int chunk = (nblk + 3) >> 2;
    int b0 = int(wid) * chunk;
    int b1 = min(nblk, b0 + chunk);
    for (int b = b0; b < b1; ++b) {
        const device uchar* bp0 = t0 + ulong(b) * 576ul;
        uint4 wv0 = reinterpret_cast<const device uint4*>(bp0)[lane];
        half4 dw0 = reinterpret_cast<const device half4*>(bp0 + 512ul)[cy];
        const device q8_1_blk& xb = xq[b];
        half4 hqlo = half4(xb.q[cx]);
        half4 hqhi = half4(xb.q[4 + cx]);
        float xd = xb.d;
        half2 h2 = (hqlo.xy + hqlo.zw) + (hqhi.xy + hqhi.zw);
        half mq8 = half(-8.0h) * (h2.x + h2.y);
        uint w0[4] = {wv0.x, wv0.y, wv0.z, wv0.w};
        float d0[4] = {float(dw0.x) * xd, float(dw0.y) * xd, float(dw0.z) * xd, float(dw0.w) * xd};
        #pragma unroll
        for (int q = 0; q < 4; ++q) {
            half4 p0 = fma(half4(as_type<uchar4>(w0[q] & 0x0f0f0f0fu)), hqlo, half4(as_type<uchar4>((w0[q] >> 4) & 0x0f0f0f0fu)) * hqhi);
            half2 p02 = p0.xy + p0.zw;
            a0[q] = fma(d0[q], float((p02.x + p02.y) + mq8), a0[q]);
        }
        if (has1) {
            const device uchar* bp1 = t1 + ulong(b) * 576ul;
            uint4 wv1 = reinterpret_cast<const device uint4*>(bp1)[lane];
            half4 dw1 = reinterpret_cast<const device half4*>(bp1 + 512ul)[cy];
            uint w1[4] = {wv1.x, wv1.y, wv1.z, wv1.w};
            float d1[4] = {float(dw1.x) * xd, float(dw1.y) * xd, float(dw1.z) * xd, float(dw1.w) * xd};
            #pragma unroll
            for (int q = 0; q < 4; ++q) {
                half4 p1 = fma(half4(as_type<uchar4>(w1[q] & 0x0f0f0f0fu)), hqlo, half4(as_type<uchar4>((w1[q] >> 4) & 0x0f0f0f0fu)) * hqhi);
                half2 p12 = p1.xy + p1.zw;
                a1[q] = fma(d1[q], float((p12.x + p12.y) + mq8), a1[q]);
            }
        }
    }
    #pragma unroll
    for (int q = 0; q < 4; ++q) {
        a0[q] += simd_shuffle_xor(a0[q], 1u); a0[q] += simd_shuffle_xor(a0[q], 8u);
        a1[q] += simd_shuffle_xor(a1[q], 1u); a1[q] += simd_shuffle_xor(a1[q], 8u);
    }
    threadgroup float sm[2][4][32];
    if (cx == 0) {
        for (int q = 0; q < 4; ++q) {
            sm[0][wid][cy + q * 8] = a0[q];
            sm[1][wid][cy + q * 8] = a1[q];
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid < 32u) {
        if (row0 + int(tid) < n_out) Y[row0 + int(tid)] = sm[0][0][tid] + sm[0][1][tid] + sm[0][2][tid] + sm[0][3][tid];
        if (has1 && row0 + 32 + int(tid) < n_out) Y[row0 + 32 + int(tid)] = sm[1][0][tid] + sm[1][1][tid] + sm[1][2][tid] + sm[1][3][tid];
    }
}

kernel void mtl_nax_pair_q4_tp_b4(
    const device uchar* wa [[buffer(0)]],
    const device uchar* wb [[buffer(1)]],
    const device half* Xh [[buffer(2)]],
    device float* ya [[buffer(3)]],
    device float* yb [[buffer(4)]],
    constant NaxPairQ4Params& p [[buffer(5)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    int ta_cnt = (p.n_a + 31) >> 5;
    bool is_b = (int(tgid) >= ta_cnt);
    int n_tile = is_b ? (int(tgid) - ta_cnt) : int(tgid);
    int n_out = is_b ? p.n_b : p.n_a;
    int row_base = n_tile * 32;
    if (row_base >= n_out) return;
    const device uchar* W = is_b ? wb : wa;
    device float* Y = is_b ? yb : ya;
    int nblk = p.k >> 5;
    ulong tile_bytes = ulong(nblk) * 576ul;
    const device uchar* tbase = W + ulong(n_tile) * tile_bytes;
    uint wid = tid >> 5;
    uint lane = tid & 31u;
    int cx = int((lane & 1u) | ((lane >> 2u) & 2u));
    int cy = int(((lane >> 1u) & 3u) | ((lane >> 2u) & 4u));
    int b_cnt = p.B;
    float a0[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float a1[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float a2[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float a3[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    int chunk = (nblk + 7) >> 3;
    int kb0 = int(wid) * chunk;
    int kb1 = min(nblk, kb0 + chunk);
    ulong k_ul = ulong(p.k);
    if (kb0 < kb1) {
        const device uchar* bp = tbase + ulong(kb0) * 576ul;
        uint4 wv = reinterpret_cast<const device uint4*>(bp)[lane];
        half4 dw = reinterpret_cast<const device half4*>(bp + 512ul)[cy];
        for (int b = kb0; b < kb1; ++b) {
            uint4 wv_n;
            half4 dw_n;
            if (b + 1 < kb1) {
                const device uchar* bpn = tbase + ulong(b + 1) * 576ul;
                wv_n = reinterpret_cast<const device uint4*>(bpn)[lane];
                dw_n = reinterpret_cast<const device half4*>(bpn + 512ul)[cy];
            }
            ulong x_off = ulong(b) * 32ul;
            const device half4* xm0 = reinterpret_cast<const device half4*>(Xh + x_off);
            half4 xl0 = xm0[cx], xh0 = xm0[4 + cx];
            half2 s20 = (xl0.xy + xl0.zw) + (xh0.xy + xh0.zw);
            half sx0 = half(-8.0h) * (s20.x + s20.y);
            const device half4* xm1 = reinterpret_cast<const device half4*>(Xh + k_ul + x_off);
            half4 xl1 = xm1[cx], xh1 = xm1[4 + cx];
            half2 s21 = (xl1.xy + xl1.zw) + (xh1.xy + xh1.zw);
            half sx1 = half(-8.0h) * (s21.x + s21.y);
            half4 xl2 = half4(0.0h), xh2 = half4(0.0h), xl3 = half4(0.0h), xh3 = half4(0.0h);
            half sx2 = 0.0h, sx3 = 0.0h;
            if (b_cnt > 2) {
                const device half4* xm2 = reinterpret_cast<const device half4*>(Xh + k_ul * 2ul + x_off);
                xl2 = xm2[cx]; xh2 = xm2[4 + cx];
                half2 s22 = (xl2.xy + xl2.zw) + (xh2.xy + xh2.zw);
                sx2 = half(-8.0h) * (s22.x + s22.y);
            }
            if (b_cnt > 3) {
                const device half4* xm3 = reinterpret_cast<const device half4*>(Xh + k_ul * 3ul + x_off);
                xl3 = xm3[cx]; xh3 = xm3[4 + cx];
                half2 s23 = (xl3.xy + xl3.zw) + (xh3.xy + xh3.zw);
                sx3 = half(-8.0h) * (s23.x + s23.y);
            }
            uint w[4] = {wv.x, wv.y, wv.z, wv.w};
            float d[4] = {float(dw.x), float(dw.y), float(dw.z), float(dw.w)};
            #pragma unroll
            for (int q = 0; q < 4; ++q) {
                half4 lq = half4(as_type<uchar4>(w[q] & 0x0f0f0f0fu));
                half4 hq = half4(as_type<uchar4>((w[q] >> 4) & 0x0f0f0f0fu));
                half4 p0 = fma(lq, xl0, hq * xh0); half2 q0 = p0.xy + p0.zw; a0[q] = fma(d[q], float((q0.x + q0.y) + sx0), a0[q]);
                half4 p1 = fma(lq, xl1, hq * xh1); half2 q1 = p1.xy + p1.zw; a1[q] = fma(d[q], float((q1.x + q1.y) + sx1), a1[q]);
                if (b_cnt > 2) { half4 p2 = fma(lq, xl2, hq * xh2); half2 q2 = p2.xy + p2.zw; a2[q] = fma(d[q], float((q2.x + q2.y) + sx2), a2[q]); }
                if (b_cnt > 3) { half4 p3 = fma(lq, xl3, hq * xh3); half2 q3 = p3.xy + p3.zw; a3[q] = fma(d[q], float((q3.x + q3.y) + sx3), a3[q]); }
            }
            wv = wv_n;
            dw = dw_n;
        }
    }
    threadgroup float sm[4][8][32];
    #pragma unroll
    for (int q = 0; q < 4; ++q) {
        a0[q] += simd_shuffle_xor(a0[q], 1u); a0[q] += simd_shuffle_xor(a0[q], 8u);
        a1[q] += simd_shuffle_xor(a1[q], 1u); a1[q] += simd_shuffle_xor(a1[q], 8u);
        if (b_cnt > 2) { a2[q] += simd_shuffle_xor(a2[q], 1u); a2[q] += simd_shuffle_xor(a2[q], 8u); }
        if (b_cnt > 3) { a3[q] += simd_shuffle_xor(a3[q], 1u); a3[q] += simd_shuffle_xor(a3[q], 8u); }
    }
    if (cx == 0) {
        for (int q = 0; q < 4; ++q) {
            sm[0][wid][cy + q * 8] = a0[q];
            sm[1][wid][cy + q * 8] = a1[q];
            if (b_cnt > 2) sm[2][wid][cy + q * 8] = a2[q];
            if (b_cnt > 3) sm[3][wid][cy + q * 8] = a3[q];
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (int(wid) < b_cnt && row_base + int(lane) < n_out) {
        float s0 = (sm[wid][0][lane] + sm[wid][1][lane]) + (sm[wid][2][lane] + sm[wid][3][lane]);
        float s1 = (sm[wid][4][lane] + sm[wid][5][lane]) + (sm[wid][6][lane] + sm[wid][7][lane]);
        Y[ulong(wid) * ulong(n_out) + ulong(row_base + int(lane))] = s0 + s1;
    }
}

struct NaxGdnIn4Params { int n_qkv; int n_z; int n_a; int n_b; int k; int B; };

kernel void mtl_nax_gdn_in4_q4_f16_b1(
    const device uchar* wqkv [[buffer(0)]],
    const device uchar* wz [[buffer(1)]],
    const device half* wa [[buffer(2)]],
    const device half* wb [[buffer(3)]],
    const device q8_1_blk* xq [[buffer(4)]],
    const device float* xf [[buffer(5)]],
    device float* yqkv [[buffer(6)]],
    device float* yz [[buffer(7)]],
    device float* ya [[buffer(8)]],
    device float* yb [[buffer(9)]],
    constant NaxGdnIn4Params& p [[buffer(10)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    int tq_cnt = (p.n_qkv + 63) >> 6;
    int tz_cnt = (p.n_z + 63) >> 6;
    int ta_cnt = (p.n_a + 7) >> 3;
    int g = int(tgid);
    uint wid = tid >> 5;
    uint lane = tid & 31u;
    if (g >= tq_cnt + tz_cnt) {
        int fg = g - (tq_cnt + tz_cnt);
        bool is_beta = (fg >= ta_cnt);
        int local_g = is_beta ? (fg - ta_cnt) : fg;
        int n_out = is_beta ? p.n_b : p.n_a;
        const device half* W = is_beta ? wb : wa;
        device float* Y = is_beta ? yb : ya;
        int sub_row = int(tid >> 4);
        int sub_lane = int(tid & 15u);
        int row = local_g * 8 + sub_row;
        if (row >= n_out) return;
        int k4 = p.k >> 2;
        const device half4* wr = reinterpret_cast<const device half4*>(W + ulong(row) * ulong(p.k));
        const device float4* x4 = reinterpret_cast<const device float4*>(xf);
        float acc = 0.0f;
        for (int i = sub_lane; i < k4; i += 16) {
            acc += dot(float4(wr[i]), x4[i]);
        }
        acc += simd_shuffle_xor(acc, 1u);
        acc += simd_shuffle_xor(acc, 2u);
        acc += simd_shuffle_xor(acc, 4u);
        acc += simd_shuffle_xor(acc, 8u);
        if (sub_lane == 0) Y[row] = acc;
        return;
    }
    bool is_z = (g >= tq_cnt);
    int nt0 = (is_z ? (g - tq_cnt) : g) * 2;
    int n_out = is_z ? p.n_z : p.n_qkv;
    int row0 = nt0 * 32;
    if (row0 >= n_out) return;
    bool has1 = (row0 + 32 < n_out);
    const device uchar* W = is_z ? wz : wqkv;
    device float* Y = is_z ? yz : yqkv;
    int nblk = p.k >> 5;
    ulong tile_bytes = ulong(nblk) * 576ul;
    const device uchar* t0 = W + ulong(nt0) * tile_bytes;
    const device uchar* t1 = has1 ? (t0 + tile_bytes) : t0;
    int cx = int((lane & 1u) | ((lane >> 2u) & 2u));
    int cy = int(((lane >> 1u) & 3u) | ((lane >> 2u) & 4u));
    float a0[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float a1[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    int chunk = (nblk + 3) >> 2;
    int b0 = int(wid) * chunk;
    int b1 = min(nblk, b0 + chunk);
    for (int b = b0; b < b1; ++b) {
        const device uchar* bp0 = t0 + ulong(b) * 576ul;
        uint4 wv0 = reinterpret_cast<const device uint4*>(bp0)[lane];
        half4 dw0 = reinterpret_cast<const device half4*>(bp0 + 512ul)[cy];
        const device q8_1_blk& xb = xq[b];
        half4 hqlo = half4(xb.q[cx]);
        half4 hqhi = half4(xb.q[4 + cx]);
        float xd = xb.d;
        half2 h2 = (hqlo.xy + hqlo.zw) + (hqhi.xy + hqhi.zw);
        half mq8 = half(-8.0h) * (h2.x + h2.y);
        uint w0[4] = {wv0.x, wv0.y, wv0.z, wv0.w};
        float d0[4] = {float(dw0.x) * xd, float(dw0.y) * xd, float(dw0.z) * xd, float(dw0.w) * xd};
        #pragma unroll
        for (int q = 0; q < 4; ++q) {
            half4 p0 = fma(half4(as_type<uchar4>(w0[q] & 0x0f0f0f0fu)), hqlo, half4(as_type<uchar4>((w0[q] >> 4) & 0x0f0f0f0fu)) * hqhi);
            half2 p02 = p0.xy + p0.zw;
            a0[q] = fma(d0[q], float((p02.x + p02.y) + mq8), a0[q]);
        }
        if (has1) {
            const device uchar* bp1 = t1 + ulong(b) * 576ul;
            uint4 wv1 = reinterpret_cast<const device uint4*>(bp1)[lane];
            half4 dw1 = reinterpret_cast<const device half4*>(bp1 + 512ul)[cy];
            uint w1[4] = {wv1.x, wv1.y, wv1.z, wv1.w};
            float d1[4] = {float(dw1.x) * xd, float(dw1.y) * xd, float(dw1.z) * xd, float(dw1.w) * xd};
            #pragma unroll
            for (int q = 0; q < 4; ++q) {
                half4 p1 = fma(half4(as_type<uchar4>(w1[q] & 0x0f0f0f0fu)), hqlo, half4(as_type<uchar4>((w1[q] >> 4) & 0x0f0f0f0fu)) * hqhi);
                half2 p12 = p1.xy + p1.zw;
                a1[q] = fma(d1[q], float((p12.x + p12.y) + mq8), a1[q]);
            }
        }
    }
    #pragma unroll
    for (int q = 0; q < 4; ++q) {
        a0[q] += simd_shuffle_xor(a0[q], 1u); a0[q] += simd_shuffle_xor(a0[q], 8u);
        a1[q] += simd_shuffle_xor(a1[q], 1u); a1[q] += simd_shuffle_xor(a1[q], 8u);
    }
    threadgroup float sm[2][4][32];
    if (cx == 0) {
        for (int q = 0; q < 4; ++q) {
            sm[0][wid][cy + q * 8] = a0[q];
            sm[1][wid][cy + q * 8] = a1[q];
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid < 32u) {
        if (row0 + int(tid) < n_out) Y[row0 + int(tid)] = sm[0][0][tid] + sm[0][1][tid] + sm[0][2][tid] + sm[0][3][tid];
        if (has1 && row0 + 32 + int(tid) < n_out) Y[row0 + 32 + int(tid)] = sm[1][0][tid] + sm[1][1][tid] + sm[1][2][tid] + sm[1][3][tid];
    }
}

kernel void mtl_nax_gdn_in4_q4_f16_b4(
    const device uchar* wqkv [[buffer(0)]],
    const device uchar* wz [[buffer(1)]],
    const device half* wa [[buffer(2)]],
    const device half* wb [[buffer(3)]],
    const device half* Xh [[buffer(4)]],
    const device float* xf [[buffer(5)]],
    device float* yqkv [[buffer(6)]],
    device float* yz [[buffer(7)]],
    device float* ya [[buffer(8)]],
    device float* yb [[buffer(9)]],
    constant NaxGdnIn4Params& p [[buffer(10)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    int tq_cnt = (p.n_qkv + 31) >> 5;
    int tz_cnt = (p.n_z + 31) >> 5;
    int ta_cnt = (p.n_a + 7) >> 3;
    int g = int(tgid);
    uint wid = tid >> 5;
    uint lane = tid & 31u;
    int b_cnt = p.B;
    if (g >= tq_cnt + tz_cnt) {
        int fg = g - (tq_cnt + tz_cnt);
        bool is_beta = (fg >= ta_cnt);
        int local_g = is_beta ? (fg - ta_cnt) : fg;
        int n_out = is_beta ? p.n_b : p.n_a;
        const device half* W = is_beta ? wb : wa;
        device float* Y = is_beta ? yb : ya;
        int row = local_g * 8 + int(wid);
        if (row >= n_out) return;
        int k4 = p.k >> 2;
        const device half4* wr = reinterpret_cast<const device half4*>(W + ulong(row) * ulong(p.k));
        const device float4* x0 = reinterpret_cast<const device float4*>(xf);
        const device float4* x1 = reinterpret_cast<const device float4*>(xf + ulong(p.k));
        const device float4* x2 = reinterpret_cast<const device float4*>(xf + ulong(p.k) * 2ul);
        const device float4* x3 = reinterpret_cast<const device float4*>(xf + ulong(p.k) * 3ul);
        float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
        for (int i = int(lane); i < k4; i += 32) {
            float4 w4 = float4(wr[i]);
            a0 += dot(w4, x0[i]);
            a1 += dot(w4, x1[i]);
            if (b_cnt > 2) a2 += dot(w4, x2[i]);
            if (b_cnt > 3) a3 += dot(w4, x3[i]);
        }
        a0 = simd_sum(a0);
        a1 = simd_sum(a1);
        if (b_cnt > 2) a2 = simd_sum(a2);
        if (b_cnt > 3) a3 = simd_sum(a3);
        if (lane == 0u) {
            Y[ulong(row)] = a0;
            Y[ulong(n_out) + ulong(row)] = a1;
            if (b_cnt > 2) Y[ulong(n_out) * 2ul + ulong(row)] = a2;
            if (b_cnt > 3) Y[ulong(n_out) * 3ul + ulong(row)] = a3;
        }
        return;
    }
    bool is_z = (g >= tq_cnt);
    int n_tile = is_z ? (g - tq_cnt) : g;
    int n_out = is_z ? p.n_z : p.n_qkv;
    int row_base = n_tile * 32;
    if (row_base >= n_out) return;
    const device uchar* W = is_z ? wz : wqkv;
    device float* Y = is_z ? yz : yqkv;
    int nblk = p.k >> 5;
    ulong tile_bytes = ulong(nblk) * 576ul;
    const device uchar* tbase = W + ulong(n_tile) * tile_bytes;
    int cx = int((lane & 1u) | ((lane >> 2u) & 2u));
    int cy = int(((lane >> 1u) & 3u) | ((lane >> 2u) & 4u));
    float a0[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float a1[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float a2[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float a3[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    int chunk = (nblk + 7) >> 3;
    int kb0 = int(wid) * chunk;
    int kb1 = min(nblk, kb0 + chunk);
    ulong k_ul = ulong(p.k);
    if (kb0 < kb1) {
        const device uchar* bp = tbase + ulong(kb0) * 576ul;
        uint4 wv = reinterpret_cast<const device uint4*>(bp)[lane];
        half4 dw = reinterpret_cast<const device half4*>(bp + 512ul)[cy];
        for (int b = kb0; b < kb1; ++b) {
            uint4 wv_n;
            half4 dw_n;
            if (b + 1 < kb1) {
                const device uchar* bpn = tbase + ulong(b + 1) * 576ul;
                wv_n = reinterpret_cast<const device uint4*>(bpn)[lane];
                dw_n = reinterpret_cast<const device half4*>(bpn + 512ul)[cy];
            }
            ulong x_off = ulong(b) * 32ul;
            const device half4* xm0 = reinterpret_cast<const device half4*>(Xh + x_off);
            half4 xl0 = xm0[cx], xh0 = xm0[4 + cx];
            half2 s20 = (xl0.xy + xl0.zw) + (xh0.xy + xh0.zw);
            half sx0 = half(-8.0h) * (s20.x + s20.y);
            const device half4* xm1 = reinterpret_cast<const device half4*>(Xh + k_ul + x_off);
            half4 xl1 = xm1[cx], xh1 = xm1[4 + cx];
            half2 s21 = (xl1.xy + xl1.zw) + (xh1.xy + xh1.zw);
            half sx1 = half(-8.0h) * (s21.x + s21.y);
            half4 xl2 = half4(0.0h), xh2 = half4(0.0h), xl3 = half4(0.0h), xh3 = half4(0.0h);
            half sx2 = 0.0h, sx3 = 0.0h;
            if (b_cnt > 2) {
                const device half4* xm2 = reinterpret_cast<const device half4*>(Xh + k_ul * 2ul + x_off);
                xl2 = xm2[cx]; xh2 = xm2[4 + cx];
                half2 s22 = (xl2.xy + xl2.zw) + (xh2.xy + xh2.zw);
                sx2 = half(-8.0h) * (s22.x + s22.y);
            }
            if (b_cnt > 3) {
                const device half4* xm3 = reinterpret_cast<const device half4*>(Xh + k_ul * 3ul + x_off);
                xl3 = xm3[cx]; xh3 = xm3[4 + cx];
                half2 s23 = (xl3.xy + xl3.zw) + (xh3.xy + xh3.zw);
                sx3 = half(-8.0h) * (s23.x + s23.y);
            }
            uint w[4] = {wv.x, wv.y, wv.z, wv.w};
            float d[4] = {float(dw.x), float(dw.y), float(dw.z), float(dw.w)};
            #pragma unroll
            for (int q = 0; q < 4; ++q) {
                half4 lq = half4(as_type<uchar4>(w[q] & 0x0f0f0f0fu));
                half4 hq = half4(as_type<uchar4>((w[q] >> 4) & 0x0f0f0f0fu));
                half4 p0 = fma(lq, xl0, hq * xh0); half2 q0 = p0.xy + p0.zw; a0[q] = fma(d[q], float((q0.x + q0.y) + sx0), a0[q]);
                half4 p1 = fma(lq, xl1, hq * xh1); half2 q1 = p1.xy + p1.zw; a1[q] = fma(d[q], float((q1.x + q1.y) + sx1), a1[q]);
                if (b_cnt > 2) { half4 p2 = fma(lq, xl2, hq * xh2); half2 q2 = p2.xy + p2.zw; a2[q] = fma(d[q], float((q2.x + q2.y) + sx2), a2[q]); }
                if (b_cnt > 3) { half4 p3 = fma(lq, xl3, hq * xh3); half2 q3 = p3.xy + p3.zw; a3[q] = fma(d[q], float((q3.x + q3.y) + sx3), a3[q]); }
            }
            wv = wv_n;
            dw = dw_n;
        }
    }
    threadgroup float sm[4][8][32];
    #pragma unroll
    for (int q = 0; q < 4; ++q) {
        a0[q] += simd_shuffle_xor(a0[q], 1u); a0[q] += simd_shuffle_xor(a0[q], 8u);
        a1[q] += simd_shuffle_xor(a1[q], 1u); a1[q] += simd_shuffle_xor(a1[q], 8u);
        if (b_cnt > 2) { a2[q] += simd_shuffle_xor(a2[q], 1u); a2[q] += simd_shuffle_xor(a2[q], 8u); }
        if (b_cnt > 3) { a3[q] += simd_shuffle_xor(a3[q], 1u); a3[q] += simd_shuffle_xor(a3[q], 8u); }
    }
    if (cx == 0) {
        for (int q = 0; q < 4; ++q) {
            sm[0][wid][cy + q * 8] = a0[q];
            sm[1][wid][cy + q * 8] = a1[q];
            if (b_cnt > 2) sm[2][wid][cy + q * 8] = a2[q];
            if (b_cnt > 3) sm[3][wid][cy + q * 8] = a3[q];
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (int(wid) < b_cnt && row_base + int(lane) < n_out) {
        float s0 = (sm[wid][0][lane] + sm[wid][1][lane]) + (sm[wid][2][lane] + sm[wid][3][lane]);
        float s1 = (sm[wid][4][lane] + sm[wid][5][lane]) + (sm[wid][6][lane] + sm[wid][7][lane]);
        Y[ulong(wid) * ulong(n_out) + ulong(row_base + int(lane))] = s0 + s1;
    }
}

struct NaxQkvB4Params { int n_q; int n_kv; int k; int B; };

kernel void mtl_nax_qkv_q4_tp_b4(
    const device uchar* wq [[buffer(0)]],
    const device uchar* wk [[buffer(1)]],
    const device uchar* wv [[buffer(2)]],
    const device half* Xh [[buffer(3)]],
    device float* Q [[buffer(4)]],
    device float* K [[buffer(5)]],
    device float* V [[buffer(6)]],
    constant NaxQkvB4Params& p [[buffer(7)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    int tq = (p.n_q + 31) >> 5;
    int tk = (p.n_kv + 31) >> 5;
    int g = int(tgid);
    const device uchar* W;
    device float* Y;
    int n_tile, n_out;
    if (g < tq) { W = wq; Y = Q; n_tile = g; n_out = p.n_q; }
    else if (g < tq + tk) { W = wk; Y = K; n_tile = g - tq; n_out = p.n_kv; }
    else { W = wv; Y = V; n_tile = g - tq - tk; n_out = p.n_kv; }
    int row_base = n_tile * 32;
    if (row_base >= n_out) return;
    int nblk = p.k >> 5;
    ulong tile_bytes = ulong(nblk) * 576ul;
    const device uchar* tbase = W + ulong(n_tile) * tile_bytes;
    uint wid = tid >> 5;
    uint lane = tid & 31u;
    int cx = int((lane & 1u) | ((lane >> 2u) & 2u));
    int cy = int(((lane >> 1u) & 3u) | ((lane >> 2u) & 4u));
    int b_cnt = p.B;
    float a0[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float a1[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float a2[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float a3[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    int chunk = (nblk + 7) >> 3;
    int kb0 = int(wid) * chunk;
    int kb1 = min(nblk, kb0 + chunk);
    ulong k_ul = ulong(p.k);
    if (kb0 < kb1) {
        const device uchar* bp = tbase + ulong(kb0) * 576ul;
        uint4 wv0 = reinterpret_cast<const device uint4*>(bp)[lane];
        half4 dw0 = reinterpret_cast<const device half4*>(bp + 512ul)[cy];
        for (int b = kb0; b < kb1; ++b) {
            uint4 wv_n;
            half4 dw_n;
            if (b + 1 < kb1) {
                const device uchar* bpn = tbase + ulong(b + 1) * 576ul;
                wv_n = reinterpret_cast<const device uint4*>(bpn)[lane];
                dw_n = reinterpret_cast<const device half4*>(bpn + 512ul)[cy];
            }
            ulong x_off = ulong(b) * 32ul;
            const device half4* xm0 = reinterpret_cast<const device half4*>(Xh + x_off);
            half4 xl0 = xm0[cx], xh0 = xm0[4 + cx];
            half2 s20 = (xl0.xy + xl0.zw) + (xh0.xy + xh0.zw);
            half sx0 = half(-8.0h) * (s20.x + s20.y);
            const device half4* xm1 = reinterpret_cast<const device half4*>(Xh + k_ul + x_off);
            half4 xl1 = xm1[cx], xh1 = xm1[4 + cx];
            half2 s21 = (xl1.xy + xl1.zw) + (xh1.xy + xh1.zw);
            half sx1 = half(-8.0h) * (s21.x + s21.y);
            half4 xl2 = half4(0.0h), xh2 = half4(0.0h), xl3 = half4(0.0h), xh3 = half4(0.0h);
            half sx2 = 0.0h, sx3 = 0.0h;
            if (b_cnt > 2) {
                const device half4* xm2 = reinterpret_cast<const device half4*>(Xh + k_ul * 2ul + x_off);
                xl2 = xm2[cx]; xh2 = xm2[4 + cx];
                half2 s22 = (xl2.xy + xl2.zw) + (xh2.xy + xh2.zw);
                sx2 = half(-8.0h) * (s22.x + s22.y);
            }
            if (b_cnt > 3) {
                const device half4* xm3 = reinterpret_cast<const device half4*>(Xh + k_ul * 3ul + x_off);
                xl3 = xm3[cx]; xh3 = xm3[4 + cx];
                half2 s23 = (xl3.xy + xl3.zw) + (xh3.xy + xh3.zw);
                sx3 = half(-8.0h) * (s23.x + s23.y);
            }
            uint w[4] = {wv0.x, wv0.y, wv0.z, wv0.w};
            float d[4] = {float(dw0.x), float(dw0.y), float(dw0.z), float(dw0.w)};
            #pragma unroll
            for (int q = 0; q < 4; ++q) {
                half4 lq = half4(as_type<uchar4>(w[q] & 0x0f0f0f0fu));
                half4 hq = half4(as_type<uchar4>((w[q] >> 4) & 0x0f0f0f0fu));
                half4 p0 = fma(lq, xl0, hq * xh0); half2 q0 = p0.xy + p0.zw; a0[q] = fma(d[q], float((q0.x + q0.y) + sx0), a0[q]);
                half4 p1 = fma(lq, xl1, hq * xh1); half2 q1 = p1.xy + p1.zw; a1[q] = fma(d[q], float((q1.x + q1.y) + sx1), a1[q]);
                if (b_cnt > 2) { half4 p2 = fma(lq, xl2, hq * xh2); half2 q2 = p2.xy + p2.zw; a2[q] = fma(d[q], float((q2.x + q2.y) + sx2), a2[q]); }
                if (b_cnt > 3) { half4 p3 = fma(lq, xl3, hq * xh3); half2 q3 = p3.xy + p3.zw; a3[q] = fma(d[q], float((q3.x + q3.y) + sx3), a3[q]); }
            }
            wv0 = wv_n;
            dw0 = dw_n;
        }
    }
    threadgroup float sm[4][8][32];
    #pragma unroll
    for (int q = 0; q < 4; ++q) {
        a0[q] += simd_shuffle_xor(a0[q], 1u); a0[q] += simd_shuffle_xor(a0[q], 8u);
        a1[q] += simd_shuffle_xor(a1[q], 1u); a1[q] += simd_shuffle_xor(a1[q], 8u);
        if (b_cnt > 2) { a2[q] += simd_shuffle_xor(a2[q], 1u); a2[q] += simd_shuffle_xor(a2[q], 8u); }
        if (b_cnt > 3) { a3[q] += simd_shuffle_xor(a3[q], 1u); a3[q] += simd_shuffle_xor(a3[q], 8u); }
    }
    if (cx == 0) {
        for (int q = 0; q < 4; ++q) {
            sm[0][wid][cy + q * 8] = a0[q];
            sm[1][wid][cy + q * 8] = a1[q];
            if (b_cnt > 2) sm[2][wid][cy + q * 8] = a2[q];
            if (b_cnt > 3) sm[3][wid][cy + q * 8] = a3[q];
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (int(wid) < b_cnt && row_base + int(lane) < n_out) {
        float s0 = (sm[wid][0][lane] + sm[wid][1][lane]) + (sm[wid][2][lane] + sm[wid][3][lane]);
        float s1 = (sm[wid][4][lane] + sm[wid][5][lane]) + (sm[wid][6][lane] + sm[wid][7][lane]);
        Y[ulong(wid) * ulong(n_out) + ulong(row_base + int(lane))] = s0 + s1;
    }
}

struct NaxHcDownSiluParams {
    int n_out;
    int low_rank;
    int k_dim;
    int hc_mult;
    int b_cnt;
    int fused_inject;
};

kernel void mtl_nax_hc_down_silu_inject_q4_tp_b1(
    const device uchar* W [[buffer(0)]],
    const device q8_1_blk* xq [[buffer(1)]],
    device q8_1_blk* q8_out [[buffer(2)]],
    device float* inject_g [[buffer(3)]],
    constant NaxHcDownSiluParams& p [[buffer(4)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    int n_tile = int(tgid);
    int row_base = n_tile * 32;
    if (row_base >= p.n_out) return;
    int nblk = p.k_dim >> 5;
    ulong tile_bytes = ulong(nblk) * 576ul;
    const device uchar* tbase = W + ulong(n_tile) * tile_bytes;
    uint wid = tid >> 5;
    uint lane = tid & 31u;
    int cx = int((lane & 1u) | ((lane >> 2u) & 2u));
    int cy = int(((lane >> 1u) & 3u) | ((lane >> 2u) & 4u));
    float a[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    int chunk = (nblk + 15) >> 4;
    int kb0 = int(wid) * chunk;
    int kb1 = min(nblk, kb0 + chunk);
    if (kb0 < kb1) {
        const device uchar* bp = tbase + ulong(kb0) * 576ul;
        uint4 wv = reinterpret_cast<const device uint4*>(bp)[lane];
        half4 dw = reinterpret_cast<const device half4*>(bp + 512ul)[cy];
        for (int b = kb0; b < kb1; ++b) {
            uint4 wv_n;
            half4 dw_n;
            if (b + 1 < kb1) {
                const device uchar* bpn = tbase + ulong(b + 1) * 576ul;
                wv_n = reinterpret_cast<const device uint4*>(bpn)[lane];
                dw_n = reinterpret_cast<const device half4*>(bpn + 512ul)[cy];
            }
            const device q8_1_blk& xb = xq[b];
            half4 hqlo = half4(xb.q[cx]);
            half4 hqhi = half4(xb.q[4 + cx]);
            float xd = xb.d;
            half2 h2 = (hqlo.xy + hqlo.zw) + (hqhi.xy + hqhi.zw);
            half mq8 = half(-8.0h) * (h2.x + h2.y);
            uint w[4] = {wv.x, wv.y, wv.z, wv.w};
            float d[4] = {float(dw.x) * xd, float(dw.y) * xd, float(dw.z) * xd, float(dw.w) * xd};
            #pragma unroll
            for (int q = 0; q < 4; ++q) {
                half4 p0 = fma(half4(as_type<uchar4>(w[q] & 0x0f0f0f0fu)), hqlo, half4(as_type<uchar4>((w[q] >> 4) & 0x0f0f0f0fu)) * hqhi);
                half2 p02 = p0.xy + p0.zw;
                a[q] = fma(d[q], float((p02.x + p02.y) + mq8), a[q]);
            }
            wv = wv_n;
            dw = dw_n;
        }
    }
    #pragma unroll
    for (int q = 0; q < 4; ++q) {
        a[q] += simd_shuffle_xor(a[q], 1u);
        a[q] += simd_shuffle_xor(a[q], 8u);
    }
    threadgroup float sm[16][32];
    if (cx == 0) {
        for (int q = 0; q < 4; ++q) sm[wid][cy + q * 8] = a[q];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (wid == 0u) {
        float s0 = (sm[0][lane] + sm[1][lane]) + (sm[2][lane] + sm[3][lane]);
        float s1 = (sm[4][lane] + sm[5][lane]) + (sm[6][lane] + sm[7][lane]);
        float s2 = (sm[8][lane] + sm[9][lane]) + (sm[10][lane] + sm[11][lane]);
        float s3 = (sm[12][lane] + sm[13][lane]) + (sm[14][lane] + sm[15][lane]);
        float val = (s0 + s1) + (s2 + s3);
        float inv_hc = 1.0f / float(p.hc_mult);
        int row = row_base + int(lane);
        if (row_base < p.low_rank) {
            float v = val * inv_hc;
            v = v / (1.0f + exp(-v));
            nax_store_q8_1_from_simd((row < p.low_rank) ? v : 0.0f, lane, q8_out + ulong(n_tile));
        }
        if (p.fused_inject != 0 && row >= p.low_rank && row < p.low_rank + p.hc_mult) {
            float d = val * inv_hc;
            inject_g[row - p.low_rank] = 2.0f / (1.0f + exp(-d));
        }
    }
}

kernel void mtl_nax_hc_down_silu_inject_q4_tp_b4(
    const device uchar* W [[buffer(0)]],
    const device half* Xh [[buffer(1)]],
    device half* dst_h [[buffer(2)]],
    device float* inject_g [[buffer(3)]],
    constant NaxHcDownSiluParams& p [[buffer(4)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    int n_tile = int(tgid.x >> 2);
    int q_id = int(tgid.x & 3u);
    int row_base = n_tile * 32 + q_id * 8;
    int t0 = int(tgid.y) * 4;
    int b_cnt = min(4, p.b_cnt - t0);
    if (row_base >= p.n_out || b_cnt <= 0) return;
    int nblk = p.k_dim >> 5;
    ulong tile_bytes = ulong(nblk) * 576ul;
    const device uchar* tbase = W + ulong(n_tile) * tile_bytes;
    uint wid = tid >> 5;
    uint lane = tid & 31u;
    int cx = int((lane & 1u) | ((lane >> 2u) & 2u));
    int cy = int(((lane >> 1u) & 3u) | ((lane >> 2u) & 4u));
    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    ulong k_ul = ulong(p.k_dim);
    const device half* Xh_base = Xh + ulong(t0) * k_ul;
    ulong q_off = ulong(lane) * 16ul + ulong(q_id) * 4ul;
    ulong d_off = 512ul + ulong(cy) * 8ul + ulong(q_id) * 2ul;
    int chunk = (nblk + 7) >> 3;
    int kb0 = int(wid) * chunk;
    int kb1 = min(nblk, kb0 + chunk);
    if (kb0 < kb1) {
        const device uchar* bp = tbase + ulong(kb0) * 576ul;
        uint wv = *reinterpret_cast<const device uint*>(bp + q_off);
        half dw = *reinterpret_cast<const device half*>(bp + d_off);
        for (int b = kb0; b < kb1; ++b) {
            uint wv_n;
            half dw_n;
            if (b + 1 < kb1) {
                const device uchar* bpn = tbase + ulong(b + 1) * 576ul;
                wv_n = *reinterpret_cast<const device uint*>(bpn + q_off);
                dw_n = *reinterpret_cast<const device half*>(bpn + d_off);
            }
            ulong x_off = ulong(b) * 32ul;
            const device half4* xm0 = reinterpret_cast<const device half4*>(Xh_base + x_off);
            half4 xl0 = xm0[cx], xh0 = xm0[4 + cx];
            half2 s20 = (xl0.xy + xl0.zw) + (xh0.xy + xh0.zw);
            half sx0 = half(-8.0h) * (s20.x + s20.y);
            half4 xl1 = half4(0.0h), xh1 = half4(0.0h), xl2 = half4(0.0h), xh2 = half4(0.0h), xl3 = half4(0.0h), xh3 = half4(0.0h);
            half sx1 = 0.0h, sx2 = 0.0h, sx3 = 0.0h;
            if (b_cnt > 1) {
                const device half4* xm1 = reinterpret_cast<const device half4*>(Xh_base + k_ul + x_off);
                xl1 = xm1[cx]; xh1 = xm1[4 + cx];
                half2 s21 = (xl1.xy + xl1.zw) + (xh1.xy + xh1.zw);
                sx1 = half(-8.0h) * (s21.x + s21.y);
            }
            if (b_cnt > 2) {
                const device half4* xm2 = reinterpret_cast<const device half4*>(Xh_base + k_ul * 2ul + x_off);
                xl2 = xm2[cx]; xh2 = xm2[4 + cx];
                half2 s22 = (xl2.xy + xl2.zw) + (xh2.xy + xh2.zw);
                sx2 = half(-8.0h) * (s22.x + s22.y);
            }
            if (b_cnt > 3) {
                const device half4* xm3 = reinterpret_cast<const device half4*>(Xh_base + k_ul * 3ul + x_off);
                xl3 = xm3[cx]; xh3 = xm3[4 + cx];
                half2 s23 = (xl3.xy + xl3.zw) + (xh3.xy + xh3.zw);
                sx3 = half(-8.0h) * (s23.x + s23.y);
            }
            float d = float(dw);
            half4 lq = half4(as_type<uchar4>(wv & 0x0f0f0f0fu));
            half4 hq = half4(as_type<uchar4>((wv >> 4) & 0x0f0f0f0fu));
            half4 p0 = fma(lq, xl0, hq * xh0); half2 q0 = p0.xy + p0.zw; a0 = fma(d, float((q0.x + q0.y) + sx0), a0);
            if (b_cnt > 1) { half4 p1 = fma(lq, xl1, hq * xh1); half2 q1 = p1.xy + p1.zw; a1 = fma(d, float((q1.x + q1.y) + sx1), a1); }
            if (b_cnt > 2) { half4 p2 = fma(lq, xl2, hq * xh2); half2 q2 = p2.xy + p2.zw; a2 = fma(d, float((q2.x + q2.y) + sx2), a2); }
            if (b_cnt > 3) { half4 p3 = fma(lq, xl3, hq * xh3); half2 q3 = p3.xy + p3.zw; a3 = fma(d, float((q3.x + q3.y) + sx3), a3); }
            wv = wv_n;
            dw = dw_n;
        }
    }
    threadgroup float sm[4][8][8];
    a0 += simd_shuffle_xor(a0, 1u); a0 += simd_shuffle_xor(a0, 8u);
    if (b_cnt > 1) { a1 += simd_shuffle_xor(a1, 1u); a1 += simd_shuffle_xor(a1, 8u); }
    if (b_cnt > 2) { a2 += simd_shuffle_xor(a2, 1u); a2 += simd_shuffle_xor(a2, 8u); }
    if (b_cnt > 3) { a3 += simd_shuffle_xor(a3, 1u); a3 += simd_shuffle_xor(a3, 8u); }
    if (cx == 0) {
        sm[0][wid][cy] = a0;
        if (b_cnt > 1) sm[1][wid][cy] = a1;
        if (b_cnt > 2) sm[2][wid][cy] = a2;
        if (b_cnt > 3) sm[3][wid][cy] = a3;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (int(wid) < b_cnt && lane < 8u) {
        int row = row_base + int(lane);
        if (row < p.n_out) {
            float s0 = (sm[wid][0][lane] + sm[wid][1][lane]) + (sm[wid][2][lane] + sm[wid][3][lane]);
            float s1 = (sm[wid][4][lane] + sm[wid][5][lane]) + (sm[wid][6][lane] + sm[wid][7][lane]);
            float val = (s0 + s1) / float(p.hc_mult);
            ulong tk = ulong(t0 + int(wid));
            if (row < p.low_rank) {
                dst_h[tk * ulong(p.low_rank) + ulong(row)] = half(val / (1.0f + exp(-val)));
            } else if (p.fused_inject != 0 && row < p.low_rank + p.hc_mult) {
                inject_g[tk * ulong(p.hc_mult) + ulong(row - p.low_rank)] = 2.0f / (1.0f + exp(-val));
            }
        }
    }
}

kernel void mtl_nax_hc_down_silu_inject_q4_tp_b8(
    const device uchar* W [[buffer(0)]],
    const device half* Xh [[buffer(1)]],
    device half* dst_h [[buffer(2)]],
    device float* inject_g [[buffer(3)]],
    constant NaxHcDownSiluParams& p [[buffer(4)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    int n_tile = int(tgid >> 2);
    int q_id = int(tgid & 3u);
    int row_base = n_tile * 32 + q_id * 8;
    if (row_base >= p.n_out) return;
    int nblk = p.k_dim >> 5;
    ulong tile_bytes = ulong(nblk) * 576ul;
    const device uchar* tbase = W + ulong(n_tile) * tile_bytes;
    uint wid = tid >> 5;
    uint lane = tid & 31u;
    int cx = int((lane & 1u) | ((lane >> 2u) & 2u));
    int cy = int(((lane >> 1u) & 3u) | ((lane >> 2u) & 4u));
    int b_cnt = p.b_cnt;
    float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    ulong k_ul = ulong(p.k_dim);
    ulong q_off = ulong(lane) * 16ul + ulong(q_id) * 4ul;
    ulong d_off = 512ul + ulong(cy) * 8ul + ulong(q_id) * 2ul;
    int chunk = (nblk + 7) >> 3;
    int kb0 = int(wid) * chunk;
    int kb1 = min(nblk, kb0 + chunk);
    if (kb0 < kb1) {
        const device uchar* bp = tbase + ulong(kb0) * 576ul;
        uint wv = *reinterpret_cast<const device uint*>(bp + q_off);
        half dw = *reinterpret_cast<const device half*>(bp + d_off);
        for (int b = kb0; b < kb1; ++b) {
            uint wv_n;
            half dw_n;
            if (b + 1 < kb1) {
                const device uchar* bpn = tbase + ulong(b + 1) * 576ul;
                wv_n = *reinterpret_cast<const device uint*>(bpn + q_off);
                dw_n = *reinterpret_cast<const device half*>(bpn + d_off);
            }
            float d = float(dw);
            half4 lq = half4(as_type<uchar4>(wv & 0x0f0f0f0fu));
            half4 hq = half4(as_type<uchar4>((wv >> 4) & 0x0f0f0f0fu));
            ulong x_off = ulong(b) * 32ul;
            #pragma unroll
            for (int m = 0; m < 8; ++m) {
                if (m < b_cnt) {
                    const device half4* xm = reinterpret_cast<const device half4*>(Xh + k_ul * ulong(m) + x_off);
                    half4 xl = xm[cx], xh = xm[4 + cx];
                    half2 s2 = (xl.xy + xl.zw) + (xh.xy + xh.zw);
                    half sx = half(-8.0h) * (s2.x + s2.y);
                    half4 pr = fma(lq, xl, hq * xh);
                    half2 q2 = pr.xy + pr.zw;
                    acc[m] = fma(d, float((q2.x + q2.y) + sx), acc[m]);
                }
            }
            wv = wv_n;
            dw = dw_n;
        }
    }
    threadgroup float sm[8][8][8];
    #pragma unroll
    for (int m = 0; m < 8; ++m) {
        if (m < b_cnt) {
            acc[m] += simd_shuffle_xor(acc[m], 1u);
            acc[m] += simd_shuffle_xor(acc[m], 8u);
            if (cx == 0) sm[m][wid][cy] = acc[m];
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (int(wid) < b_cnt && lane < 8u) {
        int row = row_base + int(lane);
        if (row < p.n_out) {
            float s0 = (sm[wid][0][lane] + sm[wid][1][lane]) + (sm[wid][2][lane] + sm[wid][3][lane]);
            float s1 = (sm[wid][4][lane] + sm[wid][5][lane]) + (sm[wid][6][lane] + sm[wid][7][lane]);
            float val = (s0 + s1) / float(p.hc_mult);
            if (row < p.low_rank) {
                dst_h[ulong(wid) * ulong(p.low_rank) + ulong(row)] = half(val / (1.0f + exp(-val)));
            } else if (p.fused_inject != 0 && row < p.low_rank + p.hc_mult) {
                inject_g[ulong(wid) * ulong(p.hc_mult) + ulong(row - p.low_rank)] = 2.0f / (1.0f + exp(-val));
            }
        }
    }
}

kernel void mtl_nax_q8_0_pack_q6_tp(
    const device uchar* src [[buffer(0)]],
    device uchar* dst [[buffer(1)]],
    constant ConvQ4TpParams& p [[buffer(2)]],
    uint gid [[thread_position_in_grid]]
) {
    ulong total = p.n_rows * ulong(p.nblk);
    if (ulong(gid) >= total) return;
    ulong row = ulong(gid) / ulong(p.nblk);
    int b = int(ulong(gid) % ulong(p.nblk));
    ulong n_tile = row >> 5;
    int r_in = int(row & 31ul);
    int q = r_in >> 3;
    int cy = r_in & 7;
    const device uchar* sp = src + ulong(gid) * 34ul;
    ushort dh_bits = ushort(sp[0]) | (ushort(sp[1]) << 8);
    half d_in = as_type<half>(dh_bits);
    const device char* qs = reinterpret_cast<const device char*>(sp + 2);
    int amax = 0;
    for (int j = 0; j < 32; ++j) amax = max(amax, abs(int(qs[j])));
    float d_out = float(d_in) * (float(amax) / 31.0f);
    float inv = (amax > 0) ? (31.0f / float(amax)) : 0.0f;
    device uchar* bp = dst + (n_tile * ulong(p.nblk) + ulong(b)) * 832ul;
    reinterpret_cast<device half*>(bp + 768ul)[cy * 4 + q] = half(d_out);
    for (int cx = 0; cx < 4; ++cx) {
        uint wlo = 0u;
        ushort whi = 0u;
        for (int j = 0; j < 4; ++j) {
            int ql = clamp(int(rint(float(qs[cx * 4 + j]) * inv)), -31, 31) + 32;
            int qh = clamp(int(rint(float(qs[16 + cx * 4 + j]) * inv)), -31, 31) + 32;
            uint by = uint(ql & 0xF) | (uint(qh & 0xF) << 4);
            wlo |= (by << (j * 8));
            whi |= ushort((ql >> 4) & 3) << (j * 2);
            whi |= ushort((qh >> 4) & 3) << (8 + j * 2);
        }
        uint ln = nax_tp_lane_of(cx, cy);
        reinterpret_cast<device uint*>(bp)[ln * 4u + uint(q)] = wlo;
        reinterpret_cast<device ushort*>(bp + 512ul)[ln * 4u + uint(q)] = whi;
    }
}

kernel void mtl_nax_gemv_q6_0_tp_b1(
    const device uchar* W [[buffer(0)]],
    const device q8_1_blk* xq [[buffer(1)]],
    device float* Y [[buffer(2)]],
    constant GemmParams& p [[buffer(3)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    int n_tile = int(tgid);
    int row_base = n_tile * 32;
    if (row_base >= p.n) return;
    int nblk = p.k >> 5;
    ulong tile_bytes = ulong(nblk) * 832ul;
    const device uchar* tbase = W + ulong(n_tile) * tile_bytes;
    uint wid = tid >> 5;
    uint lane = tid & 31u;
    int cx = int((lane & 1u) | ((lane >> 2u) & 2u));
    int cy = int(((lane >> 1u) & 3u) | ((lane >> 2u) & 4u));
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    int chunk = (nblk + 3) >> 2;
    int kb0 = int(wid) * chunk;
    int kb1 = min(nblk, kb0 + chunk);
    if (kb0 < kb1) {
        const device uchar* bp = tbase + ulong(kb0) * 832ul;
        uint4 wlo = reinterpret_cast<const device uint4*>(bp)[lane];
        ushort4 whi = reinterpret_cast<const device ushort4*>(bp + 512ul)[lane];
        half4 dw = reinterpret_cast<const device half4*>(bp + 768ul)[cy];
        for (int b = kb0; b < kb1; ++b) {
            uint4 wlo_n; ushort4 whi_n; half4 dw_n;
            if (b + 1 < kb1) {
                const device uchar* bpn = tbase + ulong(b + 1) * 832ul;
                wlo_n = reinterpret_cast<const device uint4*>(bpn)[lane];
                whi_n = reinterpret_cast<const device ushort4*>(bpn + 512ul)[lane];
                dw_n = reinterpret_cast<const device half4*>(bpn + 768ul)[cy];
            }
            const device q8_1_blk& xb = xq[b];
            half4 hqlo = half4(xb.q[cx]);
            half4 hqhi = half4(xb.q[4 + cx]);
            half2 h2 = (hqlo.xy + hqlo.zw) + (hqhi.xy + hqhi.zw);
            half mq32 = half(-32.0h) * (h2.x + h2.y);
            float xd = xb.d;
            uint wl[4] = {wlo.x, wlo.y, wlo.z, wlo.w};
            uint wh[4] = {uint(whi.x), uint(whi.y), uint(whi.z), uint(whi.w)};
            float d[4] = {float(dw.x) * xd, float(dw.y) * xd, float(dw.z) * xd, float(dw.w) * xd};
            #pragma unroll
            for (int q = 0; q < 4; ++q) {
                uint h = wh[q];
                uint h_lo = ((h & 0x03u) << 4) | ((h & 0x0Cu) << 10) | ((h & 0x30u) << 16) | ((h & 0xC0u) << 22);
                uint h_hi = ((h & 0x0300u) >> 4) | ((h & 0x0C00u) << 2) | ((h & 0x3000u) << 8) | ((h & 0xC000u) << 14);
                half4 lq = half4(as_type<uchar4>((wl[q] & 0x0f0f0f0fu) | h_lo));
                half4 hq = half4(as_type<uchar4>(((wl[q] >> 4) & 0x0f0f0f0fu) | h_hi));
                half4 prod = fma(lq, hqlo, hq * hqhi);
                half2 p2 = prod.xy + prod.zw;
                acc[q] = fma(d[q], float((p2.x + p2.y) + mq32), acc[q]);
            }
            wlo = wlo_n; whi = whi_n; dw = dw_n;
        }
    }
    #pragma unroll
    for (int q = 0; q < 4; ++q) {
        acc[q] += simd_shuffle_xor(acc[q], 1u);
        acc[q] += simd_shuffle_xor(acc[q], 8u);
    }
    threadgroup float sm[4][32];
    if (cx == 0) {
        for (int q = 0; q < 4; ++q) sm[wid][cy + q * 8] = acc[q];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid < 32u && row_base + int(tid) < p.n) {
        Y[row_base + int(tid)] = (sm[0][tid] + sm[1][tid]) + (sm[2][tid] + sm[3][tid]);
    }
}

kernel void mtl_nax_gemv_q6_0_tp_b4(
    const device uchar* W [[buffer(0)]],
    const device half* Xh [[buffer(1)]],
    device float* Y [[buffer(2)]],
    constant GemmParams& p [[buffer(3)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    int n_tile = int(tgid);
    int row_base = n_tile * 32;
    if (row_base >= p.n) return;
    int nblk = p.k >> 5;
    ulong tile_bytes = ulong(nblk) * 832ul;
    const device uchar* tbase = W + ulong(n_tile) * tile_bytes;
    uint wid = tid >> 5;
    uint lane = tid & 31u;
    int cx = int((lane & 1u) | ((lane >> 2u) & 2u));
    int cy = int(((lane >> 1u) & 3u) | ((lane >> 2u) & 4u));
    int b_cnt = p.B;
    float a0[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float a1[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float a2[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float a3[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    ulong k_ul = ulong(p.k);
    int chunk = (nblk + 3) >> 2;
    int kb0 = int(wid) * chunk;
    int kb1 = min(nblk, kb0 + chunk);
    if (kb0 < kb1) {
        const device uchar* bp = tbase + ulong(kb0) * 832ul;
        uint4 wlo = reinterpret_cast<const device uint4*>(bp)[lane];
        ushort4 whi = reinterpret_cast<const device ushort4*>(bp + 512ul)[lane];
        half4 dw = reinterpret_cast<const device half4*>(bp + 768ul)[cy];
        for (int b = kb0; b < kb1; ++b) {
            uint4 wlo_n; ushort4 whi_n; half4 dw_n;
            if (b + 1 < kb1) {
                const device uchar* bpn = tbase + ulong(b + 1) * 832ul;
                wlo_n = reinterpret_cast<const device uint4*>(bpn)[lane];
                whi_n = reinterpret_cast<const device ushort4*>(bpn + 512ul)[lane];
                dw_n = reinterpret_cast<const device half4*>(bpn + 768ul)[cy];
            }
            ulong x_off = ulong(b) * 32ul;
            const device half4* xm0 = reinterpret_cast<const device half4*>(Xh + x_off);
            half4 xl0 = xm0[cx], xh0 = xm0[4 + cx];
            half2 s20 = (xl0.xy + xl0.zw) + (xh0.xy + xh0.zw);
            half sx0 = half(-32.0h) * (s20.x + s20.y);
            const device half4* xm1 = reinterpret_cast<const device half4*>(Xh + k_ul + x_off);
            half4 xl1 = xm1[cx], xh1 = xm1[4 + cx];
            half2 s21 = (xl1.xy + xl1.zw) + (xh1.xy + xh1.zw);
            half sx1 = half(-32.0h) * (s21.x + s21.y);
            half4 xl2 = half4(0.0h), xh2 = half4(0.0h), xl3 = half4(0.0h), xh3 = half4(0.0h);
            half sx2 = 0.0h, sx3 = 0.0h;
            if (b_cnt > 2) {
                const device half4* xm2 = reinterpret_cast<const device half4*>(Xh + k_ul * 2ul + x_off);
                xl2 = xm2[cx]; xh2 = xm2[4 + cx];
                half2 s22 = (xl2.xy + xl2.zw) + (xh2.xy + xh2.zw);
                sx2 = half(-32.0h) * (s22.x + s22.y);
            }
            if (b_cnt > 3) {
                const device half4* xm3 = reinterpret_cast<const device half4*>(Xh + k_ul * 3ul + x_off);
                xl3 = xm3[cx]; xh3 = xm3[4 + cx];
                half2 s23 = (xl3.xy + xl3.zw) + (xh3.xy + xh3.zw);
                sx3 = half(-32.0h) * (s23.x + s23.y);
            }
            uint wl[4] = {wlo.x, wlo.y, wlo.z, wlo.w};
            uint wh[4] = {uint(whi.x), uint(whi.y), uint(whi.z), uint(whi.w)};
            float d[4] = {float(dw.x), float(dw.y), float(dw.z), float(dw.w)};
            #pragma unroll
            for (int q = 0; q < 4; ++q) {
                uint h = wh[q];
                uint h_lo = ((h & 0x03u) << 4) | ((h & 0x0Cu) << 10) | ((h & 0x30u) << 16) | ((h & 0xC0u) << 22);
                uint h_hi = ((h & 0x0300u) >> 4) | ((h & 0x0C00u) << 2) | ((h & 0x3000u) << 8) | ((h & 0xC000u) << 14);
                half4 lq = half4(as_type<uchar4>((wl[q] & 0x0f0f0f0fu) | h_lo));
                half4 hq = half4(as_type<uchar4>(((wl[q] >> 4) & 0x0f0f0f0fu) | h_hi));
                half4 p0 = fma(lq, xl0, hq * xh0); half2 q0 = p0.xy + p0.zw; a0[q] = fma(d[q], float((q0.x + q0.y) + sx0), a0[q]);
                half4 p1 = fma(lq, xl1, hq * xh1); half2 q1 = p1.xy + p1.zw; a1[q] = fma(d[q], float((q1.x + q1.y) + sx1), a1[q]);
                if (b_cnt > 2) { half4 p2 = fma(lq, xl2, hq * xh2); half2 q2 = p2.xy + p2.zw; a2[q] = fma(d[q], float((q2.x + q2.y) + sx2), a2[q]); }
                if (b_cnt > 3) { half4 p3 = fma(lq, xl3, hq * xh3); half2 q3 = p3.xy + p3.zw; a3[q] = fma(d[q], float((q3.x + q3.y) + sx3), a3[q]); }
            }
            wlo = wlo_n; whi = whi_n; dw = dw_n;
        }
    }
    threadgroup float sm[4][4][32];
    #pragma unroll
    for (int q = 0; q < 4; ++q) {
        a0[q] += simd_shuffle_xor(a0[q], 1u); a0[q] += simd_shuffle_xor(a0[q], 8u);
        a1[q] += simd_shuffle_xor(a1[q], 1u); a1[q] += simd_shuffle_xor(a1[q], 8u);
        if (b_cnt > 2) { a2[q] += simd_shuffle_xor(a2[q], 1u); a2[q] += simd_shuffle_xor(a2[q], 8u); }
        if (b_cnt > 3) { a3[q] += simd_shuffle_xor(a3[q], 1u); a3[q] += simd_shuffle_xor(a3[q], 8u); }
    }
    if (cx == 0) {
        for (int q = 0; q < 4; ++q) {
            sm[0][wid][cy + q * 8] = a0[q];
            sm[1][wid][cy + q * 8] = a1[q];
            if (b_cnt > 2) sm[2][wid][cy + q * 8] = a2[q];
            if (b_cnt > 3) sm[3][wid][cy + q * 8] = a3[q];
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (int(wid) < b_cnt && row_base + int(lane) < p.n) {
        Y[ulong(wid) * ulong(p.n) + ulong(row_base + int(lane))] = (sm[wid][0][lane] + sm[wid][1][lane]) + (sm[wid][2][lane] + sm[wid][3][lane]);
    }
}

kernel void mtl_nax_gemm_q6_0_tp_f16_b16(
    const device uchar* W [[buffer(0)]],
    device half* Xh [[buffer(1)]],
    device float* Y [[buffer(2)]],
    constant GemmParams& p [[buffer(3)]],
    uint tgid [[threadgroup_position_in_grid]],
    ushort lane [[thread_index_in_simdgroup]],
    ushort sg [[simdgroup_index_in_threadgroup]]
) {
    int n_sub = int(sg >> 1);
    int ks = int(sg & 1);
    int n_tile = int(tgid) * 2 + n_sub;
    int row_base = n_tile * 32;
    int nblk = p.k >> 5;
    ulong tile_bytes = ulong(nblk) * 832ul;
    int cy = int(((lane >> 1u) & 3u) | ((lane >> 2u) & 4u));
    threadgroup float sm_p[4][16 * 32];
    if (row_base < p.n) {
        const device uchar* tbase = W + ulong(n_tile) * tile_bytes;
        tensor<device half, dextents<int, 2>, tensor_inline> tA(Xh, dextents<int, 2>(p.k, p.B + 64));
        constexpr auto desc = matmul2d_descriptor(16, 32, 32, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
        matmul2d<desc, execution_simdgroup> op;
        auto ct_b = op.template get_right_input_cooperative_tensor<half, half, float>();
        auto acc = op.template get_destination_cooperative_tensor<nax_unqual_t<decltype(tA)>, nax_unqual_t<decltype(ct_b)>, float>();
        for (ushort e = 0; e < acc.get_capacity(); ++e) acc[e] = 0.0f;
        int chunk = (nblk + 1) >> 1;
        int kb0 = ks * chunk;
        int kb1 = min(nblk, kb0 + chunk);
        if (kb0 < kb1) {
            const device uchar* bp = tbase + ulong(kb0) * 832ul;
            uint4 wlo = reinterpret_cast<const device uint4*>(bp)[lane];
            ushort4 whi = reinterpret_cast<const device ushort4*>(bp + 512ul)[lane];
            half4 dw = reinterpret_cast<const device half4*>(bp + 768ul)[cy];
            for (int b = kb0; b < kb1; ++b) {
                uint4 wlo_n; ushort4 whi_n; half4 dw_n;
                if (b + 1 < kb1) {
                    const device uchar* bpn = tbase + ulong(b + 1) * 832ul;
                    wlo_n = reinterpret_cast<const device uint4*>(bpn)[lane];
                    whi_n = reinterpret_cast<const device ushort4*>(bpn + 512ul)[lane];
                    dw_n = reinterpret_cast<const device half4*>(bpn + 768ul)[cy];
                }
                uint wl[4] = {wlo.x, wlo.y, wlo.z, wlo.w};
                uint wh[4] = {uint(whi.x), uint(whi.y), uint(whi.z), uint(whi.w)};
                half d[4] = {dw.x, dw.y, dw.z, dw.w};
                #pragma unroll
                for (int q = 0; q < 4; ++q) {
                    uint h = wh[q];
                    uint h_lo = ((h & 0x03u) << 4) | ((h & 0x0Cu) << 10) | ((h & 0x30u) << 16) | ((h & 0xC0u) << 22);
                    uint h_hi = ((h & 0x0300u) >> 4) | ((h & 0x0C00u) << 2) | ((h & 0x3000u) << 8) | ((h & 0xC000u) << 14);
                    half4 dv = half4(d[q]);
                    half4 md = dv * half(-32.0h);
                    half4 lo = fma(half4(as_type<uchar4>((wl[q] & 0x0f0f0f0fu) | h_lo)), dv, md);
                    half4 hi = fma(half4(as_type<uchar4>(((wl[q] >> 4) & 0x0f0f0f0fu) | h_hi)), dv, md);
                    int pb = q * 4;
                    ct_b[pb + 0] = lo.x; ct_b[pb + 1] = lo.y; ct_b[pb + 2] = lo.z; ct_b[pb + 3] = lo.w;
                    ct_b[16 + pb + 0] = hi.x; ct_b[16 + pb + 1] = hi.y; ct_b[16 + pb + 2] = hi.z; ct_b[16 + pb + 3] = hi.w;
                }
                auto sA = tA.slice(b * 32, 0);
                op.run(sA, ct_b, acc);
                wlo = wlo_n; whi = whi_n; dw = dw_n;
            }
        }
        tensor<threadgroup float, dextents<int, 2>, tensor_inline> tS(&sm_p[sg][0], dextents<int, 2>(32, 16));
        acc.store(tS);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (ks == 0 && row_base + int(lane) < p.n) {
        int s0 = n_sub * 2;
        for (int m = 0; m < p.B; ++m) {
            Y[ulong(m) * ulong(p.n) + ulong(row_base + int(lane))] = sm_p[s0][m * 32 + int(lane)] + sm_p[s0 + 1][m * 32 + int(lane)];
        }
    }
}

kernel void mtl_nax_llm_moe_gu_act_b1_sh_q4_tp(
    const device uchar* w_gate_exps [[buffer(0)]],
    const device uchar* w_up_exps [[buffer(1)]],
    const device uchar* x_raw [[buffer(2)]],
    const device int* d_itop [[buffer(3)]],
    device q8_1_blk* act_q8 [[buffer(4)]],
    const device uchar* sh_w_gate [[buffer(5)]],
    const device uchar* sh_w_up [[buffer(6)]],
    device q8_1_blk* sh_act_q8 [[buffer(7)]],
    constant NaxQ4hcMoeGuParams& p [[buffer(8)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    ushort lane [[thread_index_in_simdgroup]],
    ushort sg [[simdgroup_index_in_threadgroup]]
) {
    int slot = int(tgid.y);
    if (slot > p.topk) return;
    bool is_sh = (slot == p.topk);
    int n_tile = int(tgid.x);
    int row_base = n_tile * 32;
    if (row_base >= p.n_ff) return;
    int nblk = p.k_dim >> 5;
    int n_tiles_ff = p.n_ff >> 5;
    ulong tile_bytes = ulong(nblk) * 576ul;
    int is_up = int(sg >> 1);
    int ks = int(sg & 1);
    const device uchar* tbase;
    if (is_sh) {
        tbase = (is_up ? sh_w_up : sh_w_gate) + ulong(n_tile) * tile_bytes;
    } else {
        int eid = d_itop[slot];
        tbase = (is_up ? w_up_exps : w_gate_exps) + (ulong(eid) * ulong(n_tiles_ff) + ulong(n_tile)) * tile_bytes;
    }
    int cx = int((lane & 1u) | ((lane >> 2u) & 2u));
    int cy = int(((lane >> 1u) & 3u) | ((lane >> 2u) & 4u));
    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    int chunk = (nblk + 1) >> 1;
    int b0 = ks * chunk;
    int b1 = min(nblk, b0 + chunk);
    if (b0 < b1) {
        const device uchar* bp = tbase + ulong(b0) * 576ul;
        uint4 wv = reinterpret_cast<const device uint4*>(bp)[lane];
        half4 dw = reinterpret_cast<const device half4*>(bp + 512ul)[cy];
        half4 xl, xh;
        half sx;
        nax_q4hc_load_x(x_raw, 0, nblk, b0, cx, p.x_is_f16, xl, xh, sx);
        for (int b = b0; b < b1; ++b) {
            uint4 wv_n;
            half4 dw_n, xl_n, xh_n;
            half sx_n;
            if (b + 1 < b1) {
                const device uchar* bpn = tbase + ulong(b + 1) * 576ul;
                wv_n = reinterpret_cast<const device uint4*>(bpn)[lane];
                dw_n = reinterpret_cast<const device half4*>(bpn + 512ul)[cy];
                nax_q4hc_load_x(x_raw, 0, nblk, b + 1, cx, p.x_is_f16, xl_n, xh_n, sx_n);
            }
            half4 p0 = fma(q4_magic_nib_h4(wv.x), xl, q4_magic_nib_h4(wv.x >> 4) * xh);
            half2 q0 = p0.xy + p0.zw; a0 = fma(float(dw.x), float((q0.x + q0.y) + sx), a0);
            half4 p1 = fma(q4_magic_nib_h4(wv.y), xl, q4_magic_nib_h4(wv.y >> 4) * xh);
            half2 q1 = p1.xy + p1.zw; a1 = fma(float(dw.y), float((q1.x + q1.y) + sx), a1);
            half4 p2 = fma(q4_magic_nib_h4(wv.z), xl, q4_magic_nib_h4(wv.z >> 4) * xh);
            half2 q2 = p2.xy + p2.zw; a2 = fma(float(dw.z), float((q2.x + q2.y) + sx), a2);
            half4 p3 = fma(q4_magic_nib_h4(wv.w), xl, q4_magic_nib_h4(wv.w >> 4) * xh);
            half2 q3 = p3.xy + p3.zw; a3 = fma(float(dw.w), float((q3.x + q3.y) + sx), a3);
            wv = wv_n; dw = dw_n; xl = xl_n; xh = xh_n; sx = sx_n;
        }
    }
    a0 += simd_shuffle_xor(a0, 1u); a0 += simd_shuffle_xor(a0, 8u);
    a1 += simd_shuffle_xor(a1, 1u); a1 += simd_shuffle_xor(a1, 8u);
    a2 += simd_shuffle_xor(a2, 1u); a2 += simd_shuffle_xor(a2, 8u);
    a3 += simd_shuffle_xor(a3, 1u); a3 += simd_shuffle_xor(a3, 8u);
    threadgroup float sm_g[4][32];
    if (cx == 0) {
        sm_g[sg][cy + 0] = a0;
        sm_g[sg][cy + 8] = a1;
        sm_g[sg][cy + 16] = a2;
        sm_g[sg][cy + 24] = a3;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0) {
        float g = sm_g[0][lane] + sm_g[1][lane];
        float u = sm_g[2][lane] + sm_g[3][lane];
        float y = (row_base + int(lane) < p.n_ff) ? nax_q4hc_act(g, u, p.act_kind) : 0.0f;
        if (is_sh) {
            if (row_base + int(lane) < p.n_ff) {
                reinterpret_cast<device half*>(sh_act_q8)[row_base + int(lane)] = half(y);
            }
        } else {
            device q8_1_blk* dst = act_q8 + ulong(slot) * ulong(n_tiles_ff) + ulong(n_tile);
            nax_store_q8_1_from_simd(y, lane, dst);
        }
    }
}

kernel void mtl_nax_llm_moe_dn_b1_sh_q4_tp(
    const device uchar* w_down_exps [[buffer(0)]],
    const device q8_1_blk* act_q8 [[buffer(1)]],
    const device int* d_itop [[buffer(2)]],
    const device float* d_wtop [[buffer(3)]],
    device float* out_f32 [[buffer(4)]],
    const device uchar* sh_w_down [[buffer(5)]],
    const device q8_1_blk* sh_act_q8 [[buffer(6)]],
    device float* sh_out_f32 [[buffer(7)]],
    constant NaxQ4hcMoeDnParams& p [[buffer(8)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    ushort lane [[thread_index_in_simdgroup]],
    ushort sg [[simdgroup_index_in_threadgroup]],
    ushort n_sg [[simdgroups_per_threadgroup]]
) {
    bool is_sh = (tgid.y != 0u);
    int n_tile = int(tgid.x);
    int row_base = n_tile * 32;
    if (row_base >= p.n_embd) return;
    int nblk = p.n_ff >> 5;
    int n_tiles_e = p.n_embd >> 5;
    ulong tile_bytes = ulong(nblk) * 576ul;
    int cx = int((lane & 1u) | ((lane >> 2u) & 2u));
    int cy = int(((lane >> 1u) & 3u) | ((lane >> 2u) & 4u));
    float t0 = 0.0f, t1 = 0.0f, t2 = 0.0f, t3 = 0.0f;

    if (is_sh) {
        const device uchar* tbase = sh_w_down + ulong(n_tile) * tile_bytes;
        const device half* sh_xh = reinterpret_cast<const device half*>(sh_act_q8);
        int chunk = (nblk + int(n_sg) - 1) / int(n_sg);
        int b0 = int(sg) * chunk;
        int b1 = min(nblk, b0 + chunk);
        if (b0 < b1) {
            const device uchar* bp = tbase + ulong(b0) * 576ul;
            uint4 wv = reinterpret_cast<const device uint4*>(bp)[lane];
            half4 dw = reinterpret_cast<const device half4*>(bp + 512ul)[cy];
            const device half4* xm0 = reinterpret_cast<const device half4*>(sh_xh + ulong(b0) * 32ul);
            half4 xl = xm0[cx];
            half4 xh = xm0[4 + cx];
            for (int b = b0; b < b1; ++b) {
                uint4 wv_n; half4 dw_n; half4 xl_n, xh_n;
                if (b + 1 < b1) {
                    const device uchar* bpn = tbase + ulong(b + 1) * 576ul;
                    wv_n = reinterpret_cast<const device uint4*>(bpn)[lane];
                    dw_n = reinterpret_cast<const device half4*>(bpn + 512ul)[cy];
                    const device half4* xmn = reinterpret_cast<const device half4*>(sh_xh + ulong(b + 1) * 32ul);
                    xl_n = xmn[cx];
                    xh_n = xmn[4 + cx];
                }
                half2 h0 = (xl.xy + xl.zw) + (xh.xy + xh.zw);
                half sx = half(-8.0h) * (h0.x + h0.y);
                half4 p0 = fma(q4_magic_nib_h4(wv.x), xl, q4_magic_nib_h4(wv.x >> 4) * xh);
                half2 q0 = p0.xy + p0.zw; t0 = fma(float(dw.x), float((q0.x + q0.y) + sx), t0);
                half4 p1 = fma(q4_magic_nib_h4(wv.y), xl, q4_magic_nib_h4(wv.y >> 4) * xh);
                half2 q1 = p1.xy + p1.zw; t1 = fma(float(dw.y), float((q1.x + q1.y) + sx), t1);
                half4 p2 = fma(q4_magic_nib_h4(wv.z), xl, q4_magic_nib_h4(wv.z >> 4) * xh);
                half2 q2 = p2.xy + p2.zw; t2 = fma(float(dw.z), float((q2.x + q2.y) + sx), t2);
                half4 p3 = fma(q4_magic_nib_h4(wv.w), xl, q4_magic_nib_h4(wv.w >> 4) * xh);
                half2 q3 = p3.xy + p3.zw; t3 = fma(float(dw.w), float((q3.x + q3.y) + sx), t3);
                wv = wv_n; dw = dw_n; xl = xl_n; xh = xh_n;
            }
        }
    } else {
        for (int s = int(sg); s < p.topk; s += int(n_sg)) {
            int eid = d_itop[s];
            float wt = d_wtop[s];
            const device uchar* tbase = w_down_exps + (ulong(eid) * ulong(n_tiles_e) + ulong(n_tile)) * tile_bytes;
            const device q8_1_blk* xrow = act_q8 + ulong(s) * ulong(nblk);
            float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
            if (nblk > 0) {
                uint4 wv = reinterpret_cast<const device uint4*>(tbase)[lane];
                half4 dw = reinterpret_cast<const device half4*>(tbase + 512ul)[cy];
                q8_1_blk xb = xrow[0];
                for (int b = 0; b < nblk; ++b) {
                    uint4 wv_n; half4 dw_n; q8_1_blk xb_n;
                    if (b + 1 < nblk) {
                        const device uchar* bpn = tbase + ulong(b + 1) * 576ul;
                        wv_n = reinterpret_cast<const device uint4*>(bpn)[lane];
                        dw_n = reinterpret_cast<const device half4*>(bpn + 512ul)[cy];
                        xb_n = xrow[b + 1];
                    }
                    half xd = half(xb.d);
                    half4 xl = half4(xb.q[cx]) * xd;
                    half4 xh = half4(xb.q[4 + cx]) * xd;
                    half2 h0 = (xl.xy + xl.zw) + (xh.xy + xh.zw);
                    half sx = half(-8.0h) * (h0.x + h0.y);
                    half4 p0 = fma(q4_magic_nib_h4(wv.x), xl, q4_magic_nib_h4(wv.x >> 4) * xh);
                    half2 q0 = p0.xy + p0.zw; a0 = fma(float(dw.x), float((q0.x + q0.y) + sx), a0);
                    half4 p1 = fma(q4_magic_nib_h4(wv.y), xl, q4_magic_nib_h4(wv.y >> 4) * xh);
                    half2 q1 = p1.xy + p1.zw; a1 = fma(float(dw.y), float((q1.x + q1.y) + sx), a1);
                    half4 p2 = fma(q4_magic_nib_h4(wv.z), xl, q4_magic_nib_h4(wv.z >> 4) * xh);
                    half2 q2 = p2.xy + p2.zw; a2 = fma(float(dw.z), float((q2.x + q2.y) + sx), a2);
                    half4 p3 = fma(q4_magic_nib_h4(wv.w), xl, q4_magic_nib_h4(wv.w >> 4) * xh);
                    half2 q3 = p3.xy + p3.zw; a3 = fma(float(dw.w), float((q3.x + q3.y) + sx), a3);
                    wv = wv_n; dw = dw_n; xb = xb_n;
                }
            }
            t0 = fma(wt, a0, t0);
            t1 = fma(wt, a1, t1);
            t2 = fma(wt, a2, t2);
            t3 = fma(wt, a3, t3);
        }
    }
    t0 += simd_shuffle_xor(t0, 1u); t0 += simd_shuffle_xor(t0, 8u);
    t1 += simd_shuffle_xor(t1, 1u); t1 += simd_shuffle_xor(t1, 8u);
    t2 += simd_shuffle_xor(t2, 1u); t2 += simd_shuffle_xor(t2, 8u);
    t3 += simd_shuffle_xor(t3, 1u); t3 += simd_shuffle_xor(t3, 8u);
    threadgroup float sm_o[8][32];
    if (cx == 0) {
        sm_o[sg][cy + 0] = t0;
        sm_o[sg][cy + 8] = t1;
        sm_o[sg][cy + 16] = t2;
        sm_o[sg][cy + 24] = t3;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0 && row_base + int(lane) < p.n_embd) {
        float acc = sm_o[0][lane] + sm_o[1][lane] + sm_o[2][lane] + sm_o[3][lane];
        if (n_sg > 4u) acc += sm_o[4][lane] + sm_o[5][lane] + sm_o[6][lane] + sm_o[7][lane];
        if (is_sh) {
            sh_out_f32[row_base + int(lane)] = acc;
        } else {
            out_f32[row_base + int(lane)] = acc;
        }
    }
}

struct NaxQ4hcMoeGrpShParams {
    int n_ff;
    int k_dim;
    int topk;
    int act_kind;
    int x_is_f16;
    int max_grps;
    int b_cnt;
};

kernel void mtl_nax_llm_moe_gu_act_grp8_sh_q4_tp(
    const device uchar* w_gate_exps [[buffer(0)]],
    const device uchar* w_up_exps [[buffer(1)]],
    const device uchar* x_raw [[buffer(2)]],
    const device int* d_act_exps [[buffer(3)]],
    const device int* d_exp_offsets [[buffer(4)]],
    const device int* d_exp_pairs [[buffer(5)]],
    const device int* d_n_act [[buffer(6)]],
    device q8_1_blk* act_q8 [[buffer(7)]],
    const device uchar* sh_w_gate [[buffer(8)]],
    const device uchar* sh_w_up [[buffer(9)]],
    device q8_1_blk* sh_act_q8 [[buffer(10)]],
    constant NaxQ4hcMoeGrpShParams& p [[buffer(11)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    ushort lane [[thread_index_in_simdgroup]],
    ushort sg [[simdgroup_index_in_threadgroup]]
) {
    int grp = int(tgid.y);
    bool is_sh = (grp == p.max_grps);
    int n_tile = int(tgid.x);
    int row_base = n_tile * 32;
    if (row_base >= p.n_ff) return;
    int nblk = p.k_dim >> 5;
    int n_tiles_ff = p.n_ff >> 5;
    ulong tile_bytes = ulong(nblk) * 576ul;
    int is_up = int(sg >> 1);
    int ks = int(sg & 1);
    int cx = int((lane & 1u) | ((lane >> 2u) & 2u));
    int cy = int(((lane >> 1u) & 3u) | ((lane >> 2u) & 4u));
    threadgroup float sm_g[4][4 * 32];

    const device uchar* tbase;
    int p0, p1;
    if (is_sh) {
        tbase = (is_up ? sh_w_up : sh_w_gate) + ulong(n_tile) * tile_bytes;
        p0 = 0;
        p1 = p.b_cnt;
    } else {
        if (grp >= d_n_act[0]) return;
        int eid = d_act_exps[grp];
        p0 = d_exp_offsets[grp];
        p1 = d_exp_offsets[grp + 1];
        if (p1 <= p0) return;
        tbase = (is_up ? w_up_exps : w_gate_exps) + (ulong(eid) * ulong(n_tiles_ff) + ulong(n_tile)) * tile_bytes;
    }

    int cnt = p1 - p0;
    if (!is_sh && cnt == 1) {
        int pm = d_exp_pairs[p0];
        int tok = pm / p.topk;
        float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
        int chunk = (nblk + 1) >> 1;
        int b0 = ks * chunk;
        int b1 = min(nblk, b0 + chunk);
        if (b0 < b1) {
            const device uchar* bp = tbase + ulong(b0) * 576ul;
            uint4 wv = reinterpret_cast<const device uint4*>(bp)[lane];
            half4 dw = reinterpret_cast<const device half4*>(bp + 512ul)[cy];
            half4 xl, xh;
            half sx;
            nax_q4hc_load_x(x_raw, tok, nblk, b0, cx, p.x_is_f16, xl, xh, sx);
            for (int b = b0; b < b1; ++b) {
                uint4 wv_n; half4 dw_n, xl_n, xh_n; half sx_n;
                if (b + 1 < b1) {
                    const device uchar* bpn = tbase + ulong(b + 1) * 576ul;
                    wv_n = reinterpret_cast<const device uint4*>(bpn)[lane];
                    dw_n = reinterpret_cast<const device half4*>(bpn + 512ul)[cy];
                    nax_q4hc_load_x(x_raw, tok, nblk, b + 1, cx, p.x_is_f16, xl_n, xh_n, sx_n);
                }
                half4 p0 = fma(q4_magic_nib_h4(wv.x), xl, q4_magic_nib_h4(wv.x >> 4) * xh);
                half2 q0 = p0.xy + p0.zw; a0 = fma(float(dw.x), float((q0.x + q0.y) + sx), a0);
                half4 p1 = fma(q4_magic_nib_h4(wv.y), xl, q4_magic_nib_h4(wv.y >> 4) * xh);
                half2 q1 = p1.xy + p1.zw; a1 = fma(float(dw.y), float((q1.x + q1.y) + sx), a1);
                half4 p2 = fma(q4_magic_nib_h4(wv.z), xl, q4_magic_nib_h4(wv.z >> 4) * xh);
                half2 q2 = p2.xy + p2.zw; a2 = fma(float(dw.z), float((q2.x + q2.y) + sx), a2);
                half4 p3 = fma(q4_magic_nib_h4(wv.w), xl, q4_magic_nib_h4(wv.w >> 4) * xh);
                half2 q3 = p3.xy + p3.zw; a3 = fma(float(dw.w), float((q3.x + q3.y) + sx), a3);
                wv = wv_n; dw = dw_n; xl = xl_n; xh = xh_n; sx = sx_n;
            }
        }
        a0 += simd_shuffle_xor(a0, 1u); a0 += simd_shuffle_xor(a0, 8u);
        a1 += simd_shuffle_xor(a1, 1u); a1 += simd_shuffle_xor(a1, 8u);
        a2 += simd_shuffle_xor(a2, 1u); a2 += simd_shuffle_xor(a2, 8u);
        a3 += simd_shuffle_xor(a3, 1u); a3 += simd_shuffle_xor(a3, 8u);
        if (cx == 0) {
            sm_g[sg][cy + 0] = a0;
            sm_g[sg][cy + 8] = a1;
            sm_g[sg][cy + 16] = a2;
            sm_g[sg][cy + 24] = a3;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg == 0) {
            float g = sm_g[0][lane] + sm_g[1][lane];
            float u = sm_g[2][lane] + sm_g[3][lane];
            float y = (row_base + int(lane) < p.n_ff) ? nax_q4hc_act(g, u, p.act_kind) : 0.0f;
            nax_store_q8_1_from_simd(y, lane, act_q8 + ulong(pm) * ulong(n_tiles_ff) + ulong(n_tile));
        }
        return;
    }

    for (int cur = p0; cur < p1; cur += 4) {
        int nc = min(4, p1 - cur);
        int pr[4];
        int tk[4];
        for (int m = 0; m < 4; ++m) {
            if (is_sh) {
                int t = (m < nc) ? (cur + m) : cur;
                pr[m] = t;
                tk[m] = t;
            } else {
                int pm = (m < nc) ? d_exp_pairs[cur + m] : d_exp_pairs[cur];
                pr[m] = pm;
                tk[m] = pm / p.topk;
            }
        }
        float a0[4] = {0, 0, 0, 0}, a1[4] = {0, 0, 0, 0}, a2[4] = {0, 0, 0, 0}, a3[4] = {0, 0, 0, 0};
        int chunk = (nblk + 1) >> 1;
        int b0 = ks * chunk;
        int b1 = min(nblk, b0 + chunk);
        if (b0 < b1) {
            const device uchar* bp = tbase + ulong(b0) * 576ul;
            uint4 wv = reinterpret_cast<const device uint4*>(bp)[lane];
            half4 dw = reinterpret_cast<const device half4*>(bp + 512ul)[cy];
            for (int b = b0; b < b1; ++b) {
                uint4 wv_n; half4 dw_n;
                if (b + 1 < b1) {
                    const device uchar* bpn = tbase + ulong(b + 1) * 576ul;
                    wv_n = reinterpret_cast<const device uint4*>(bpn)[lane];
                    dw_n = reinterpret_cast<const device half4*>(bpn + 512ul)[cy];
                }
                uint w[4] = {wv.x, wv.y, wv.z, wv.w};
                float d[4] = {float(dw.x), float(dw.y), float(dw.z), float(dw.w)};
                half4 xl0, xh0, xl1, xh1, xl2, xh2, xl3, xh3;
                half sx0, sx1, sx2, sx3;
                nax_q4hc_load_x(x_raw, tk[0], nblk, b, cx, p.x_is_f16, xl0, xh0, sx0);
                xl1 = xl0; xh1 = xh0; sx1 = sx0; xl2 = xl0; xh2 = xh0; sx2 = sx0; xl3 = xl0; xh3 = xh0; sx3 = sx0;
                if (nc > 1) nax_q4hc_load_x(x_raw, tk[1], nblk, b, cx, p.x_is_f16, xl1, xh1, sx1);
                if (nc > 2) nax_q4hc_load_x(x_raw, tk[2], nblk, b, cx, p.x_is_f16, xl2, xh2, sx2);
                if (nc > 3) nax_q4hc_load_x(x_raw, tk[3], nblk, b, cx, p.x_is_f16, xl3, xh3, sx3);
                #pragma unroll
                for (int q = 0; q < 4; ++q) {
                    half4 vlo = q4_magic_nib_h4(w[q]);
                    half4 vhi = q4_magic_nib_h4(w[q] >> 4);
                    half4 p0 = fma(vlo, xl0, vhi * xh0); half2 q0 = p0.xy + p0.zw; a0[q] = fma(d[q], float((q0.x + q0.y) + sx0), a0[q]);
                    if (nc > 1) { half4 p1 = fma(vlo, xl1, vhi * xh1); half2 q1 = p1.xy + p1.zw; a1[q] = fma(d[q], float((q1.x + q1.y) + sx1), a1[q]); }
                    if (nc > 2) { half4 p2 = fma(vlo, xl2, vhi * xh2); half2 q2 = p2.xy + p2.zw; a2[q] = fma(d[q], float((q2.x + q2.y) + sx2), a2[q]); }
                    if (nc > 3) { half4 p3 = fma(vlo, xl3, vhi * xh3); half2 q3 = p3.xy + p3.zw; a3[q] = fma(d[q], float((q3.x + q3.y) + sx3), a3[q]); }
                }
                wv = wv_n; dw = dw_n;
            }
        }
        #pragma unroll
        for (int q = 0; q < 4; ++q) {
            a0[q] += simd_shuffle_xor(a0[q], 1u); a0[q] += simd_shuffle_xor(a0[q], 8u);
            if (nc > 1) { a1[q] += simd_shuffle_xor(a1[q], 1u); a1[q] += simd_shuffle_xor(a1[q], 8u); }
            if (nc > 2) { a2[q] += simd_shuffle_xor(a2[q], 1u); a2[q] += simd_shuffle_xor(a2[q], 8u); }
            if (nc > 3) { a3[q] += simd_shuffle_xor(a3[q], 1u); a3[q] += simd_shuffle_xor(a3[q], 8u); }
        }
        if (cx == 0) {
            for (int q = 0; q < 4; ++q) {
                sm_g[sg][cy + q * 8] = a0[q];
                if (nc > 1) sm_g[sg][32 + cy + q * 8] = a1[q];
                if (nc > 2) sm_g[sg][64 + cy + q * 8] = a2[q];
                if (nc > 3) sm_g[sg][96 + cy + q * 8] = a3[q];
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (int(sg) < nc) {
            int off = int(sg) * 32 + int(lane);
            float g = sm_g[0][off] + sm_g[1][off];
            float u = sm_g[2][off] + sm_g[3][off];
            float y = (row_base + int(lane) < p.n_ff) ? nax_q4hc_act(g, u, p.act_kind) : 0.0f;
            device q8_1_blk* dst = (is_sh ? sh_act_q8 : act_q8) + ulong(pr[sg]) * ulong(n_tiles_ff) + ulong(n_tile);
            nax_store_q8_1_from_simd(y, lane, dst);
        }
        if (cur + 4 < p1) threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

struct NaxQ4hcMoeDnGrpShParams {
    int n_embd;
    int n_ff;
    int topk;
    int max_grps;
    int b_cnt;
};

kernel void mtl_nax_llm_moe_dn_grp8_sh_q4_tp(
    const device uchar* w_down_exps [[buffer(0)]],
    const device q8_1_blk* act_q8 [[buffer(1)]],
    const device float* d_wtop [[buffer(2)]],
    const device int* d_act_exps [[buffer(3)]],
    const device int* d_exp_offsets [[buffer(4)]],
    const device int* d_exp_pairs [[buffer(5)]],
    const device int* d_n_act [[buffer(6)]],
    device half* slots_f16 [[buffer(7)]],
    const device uchar* sh_w_down [[buffer(8)]],
    const device q8_1_blk* sh_act_q8 [[buffer(9)]],
    device float* sh_out_f32 [[buffer(10)]],
    constant NaxQ4hcMoeDnGrpShParams& p [[buffer(11)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    ushort lane [[thread_index_in_simdgroup]],
    ushort sg [[simdgroup_index_in_threadgroup]]
) {
    int grp = int(tgid.y);
    bool is_sh = (grp == p.max_grps);
    int n_tile = int(tgid.x);
    int row_base = n_tile * 32;
    if (row_base >= p.n_embd) return;
    int nblk = p.n_ff >> 5;
    int n_tiles_e = p.n_embd >> 5;
    ulong tile_bytes = ulong(nblk) * 576ul;
    int cx = int((lane & 1u) | ((lane >> 2u) & 2u));
    int cy = int(((lane >> 1u) & 3u) | ((lane >> 2u) & 4u));
    threadgroup float sm_g[4][4 * 32];

    const device uchar* tbase;
    const device uchar* x_src = is_sh ? reinterpret_cast<const device uchar*>(sh_act_q8) : reinterpret_cast<const device uchar*>(act_q8);
    int p0, p1;
    if (is_sh) {
        tbase = sh_w_down + ulong(n_tile) * tile_bytes;
        p0 = 0;
        p1 = p.b_cnt;
    } else {
        if (grp >= d_n_act[0]) return;
        int eid = d_act_exps[grp];
        p0 = d_exp_offsets[grp];
        p1 = d_exp_offsets[grp + 1];
        if (p1 <= p0) return;
        tbase = w_down_exps + (ulong(eid) * ulong(n_tiles_e) + ulong(n_tile)) * tile_bytes;
    }

    int cnt = p1 - p0;
    if (!is_sh && cnt == 1) {
        int pm = d_exp_pairs[p0];
        float wt = d_wtop[pm];
        float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
        int chunk = (nblk + 3) >> 2;
        int b0 = int(sg) * chunk;
        int b1 = min(nblk, b0 + chunk);
        if (b0 < b1) {
            const device uchar* bp = tbase + ulong(b0) * 576ul;
            uint4 wv = reinterpret_cast<const device uint4*>(bp)[lane];
            half4 dw = reinterpret_cast<const device half4*>(bp + 512ul)[cy];
            q8_1_blk xb = act_q8[ulong(pm) * ulong(nblk) + ulong(b0)];
            for (int b = b0; b < b1; ++b) {
                uint4 wv_n; half4 dw_n; q8_1_blk xb_n;
                if (b + 1 < b1) {
                    const device uchar* bpn = tbase + ulong(b + 1) * 576ul;
                    wv_n = reinterpret_cast<const device uint4*>(bpn)[lane];
                    dw_n = reinterpret_cast<const device half4*>(bpn + 512ul)[cy];
                    xb_n = act_q8[ulong(pm) * ulong(nblk) + ulong(b + 1)];
                }
                half xd = half(xb.d);
                half4 xl = half4(xb.q[cx]) * xd;
                half4 xh = half4(xb.q[4 + cx]) * xd;
                half2 h0 = (xl.xy + xl.zw) + (xh.xy + xh.zw);
                half sx = half(-8.0h) * (h0.x + h0.y);
                half4 p0 = fma(q4_magic_nib_h4(wv.x), xl, q4_magic_nib_h4(wv.x >> 4) * xh);
                half2 q0 = p0.xy + p0.zw; a0 = fma(float(dw.x), float((q0.x + q0.y) + sx), a0);
                half4 p1 = fma(q4_magic_nib_h4(wv.y), xl, q4_magic_nib_h4(wv.y >> 4) * xh);
                half2 q1 = p1.xy + p1.zw; a1 = fma(float(dw.y), float((q1.x + q1.y) + sx), a1);
                half4 p2 = fma(q4_magic_nib_h4(wv.z), xl, q4_magic_nib_h4(wv.z >> 4) * xh);
                half2 q2 = p2.xy + p2.zw; a2 = fma(float(dw.z), float((q2.x + q2.y) + sx), a2);
                half4 p3 = fma(q4_magic_nib_h4(wv.w), xl, q4_magic_nib_h4(wv.w >> 4) * xh);
                half2 q3 = p3.xy + p3.zw; a3 = fma(float(dw.w), float((q3.x + q3.y) + sx), a3);
                wv = wv_n; dw = dw_n; xb = xb_n;
            }
        }
        a0 += simd_shuffle_xor(a0, 1u); a0 += simd_shuffle_xor(a0, 8u);
        a1 += simd_shuffle_xor(a1, 1u); a1 += simd_shuffle_xor(a1, 8u);
        a2 += simd_shuffle_xor(a2, 1u); a2 += simd_shuffle_xor(a2, 8u);
        a3 += simd_shuffle_xor(a3, 1u); a3 += simd_shuffle_xor(a3, 8u);
        if (cx == 0) {
            sm_g[sg][cy + 0] = a0;
            sm_g[sg][cy + 8] = a1;
            sm_g[sg][cy + 16] = a2;
            sm_g[sg][cy + 24] = a3;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg == 0 && row_base + int(lane) < p.n_embd) {
            float v = (sm_g[0][lane] + sm_g[1][lane]) + (sm_g[2][lane] + sm_g[3][lane]);
            slots_f16[ulong(pm) * ulong(p.n_embd) + ulong(row_base + int(lane))] = half(wt * v);
        }
        return;
    }

    for (int cur = p0; cur < p1; cur += 4) {
        int nc = min(4, p1 - cur);
        int pr[4];
        float wt[4];
        for (int m = 0; m < 4; ++m) {
            if (is_sh) {
                pr[m] = (m < nc) ? (cur + m) : cur;
                wt[m] = 1.0f;
            } else {
                int pm = (m < nc) ? d_exp_pairs[cur + m] : d_exp_pairs[cur];
                pr[m] = pm;
                wt[m] = (m < nc) ? d_wtop[pm] : 0.0f;
            }
        }
        float a0[4] = {0, 0, 0, 0}, a1[4] = {0, 0, 0, 0}, a2[4] = {0, 0, 0, 0}, a3[4] = {0, 0, 0, 0};
        int chunk = (nblk + 3) >> 2;
        int b0 = int(sg) * chunk;
        int b1 = min(nblk, b0 + chunk);
        if (b0 < b1) {
            const device uchar* bp = tbase + ulong(b0) * 576ul;
            uint4 wv = reinterpret_cast<const device uint4*>(bp)[lane];
            half4 dw = reinterpret_cast<const device half4*>(bp + 512ul)[cy];
            for (int b = b0; b < b1; ++b) {
                uint4 wv_n; half4 dw_n;
                if (b + 1 < b1) {
                    const device uchar* bpn = tbase + ulong(b + 1) * 576ul;
                    wv_n = reinterpret_cast<const device uint4*>(bpn)[lane];
                    dw_n = reinterpret_cast<const device half4*>(bpn + 512ul)[cy];
                }
                uint w[4] = {wv.x, wv.y, wv.z, wv.w};
                float d[4] = {float(dw.x), float(dw.y), float(dw.z), float(dw.w)};
                half4 xl0, xh0, xl1, xh1, xl2, xh2, xl3, xh3;
                half sx0, sx1, sx2, sx3;
                nax_q4hc_load_x(x_src, pr[0], nblk, b, cx, 0, xl0, xh0, sx0);
                xl1 = xl0; xh1 = xh0; sx1 = sx0; xl2 = xl0; xh2 = xh0; sx2 = sx0; xl3 = xl0; xh3 = xh0; sx3 = sx0;
                if (nc > 1) nax_q4hc_load_x(x_src, pr[1], nblk, b, cx, 0, xl1, xh1, sx1);
                if (nc > 2) nax_q4hc_load_x(x_src, pr[2], nblk, b, cx, 0, xl2, xh2, sx2);
                if (nc > 3) nax_q4hc_load_x(x_src, pr[3], nblk, b, cx, 0, xl3, xh3, sx3);
                #pragma unroll
                for (int q = 0; q < 4; ++q) {
                    half4 vlo = q4_magic_nib_h4(w[q]);
                    half4 vhi = q4_magic_nib_h4(w[q] >> 4);
                    half4 p0 = fma(vlo, xl0, vhi * xh0); half2 q0 = p0.xy + p0.zw; a0[q] = fma(d[q], float((q0.x + q0.y) + sx0), a0[q]);
                    if (nc > 1) { half4 p1 = fma(vlo, xl1, vhi * xh1); half2 q1 = p1.xy + p1.zw; a1[q] = fma(d[q], float((q1.x + q1.y) + sx1), a1[q]); }
                    if (nc > 2) { half4 p2 = fma(vlo, xl2, vhi * xh2); half2 q2 = p2.xy + p2.zw; a2[q] = fma(d[q], float((q2.x + q2.y) + sx2), a2[q]); }
                    if (nc > 3) { half4 p3 = fma(vlo, xl3, vhi * xh3); half2 q3 = p3.xy + p3.zw; a3[q] = fma(d[q], float((q3.x + q3.y) + sx3), a3[q]); }
                }
                wv = wv_n; dw = dw_n;
            }
        }
        #pragma unroll
        for (int q = 0; q < 4; ++q) {
            a0[q] += simd_shuffle_xor(a0[q], 1u); a0[q] += simd_shuffle_xor(a0[q], 8u);
            if (nc > 1) { a1[q] += simd_shuffle_xor(a1[q], 1u); a1[q] += simd_shuffle_xor(a1[q], 8u); }
            if (nc > 2) { a2[q] += simd_shuffle_xor(a2[q], 1u); a2[q] += simd_shuffle_xor(a2[q], 8u); }
            if (nc > 3) { a3[q] += simd_shuffle_xor(a3[q], 1u); a3[q] += simd_shuffle_xor(a3[q], 8u); }
        }
        if (cx == 0) {
            for (int q = 0; q < 4; ++q) {
                sm_g[sg][cy + q * 8] = a0[q];
                if (nc > 1) sm_g[sg][32 + cy + q * 8] = a1[q];
                if (nc > 2) sm_g[sg][64 + cy + q * 8] = a2[q];
                if (nc > 3) sm_g[sg][96 + cy + q * 8] = a3[q];
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (int(sg) < nc && row_base + int(lane) < p.n_embd) {
            int off = int(sg) * 32 + int(lane);
            float v = (sm_g[0][off] + sm_g[1][off]) + (sm_g[2][off] + sm_g[3][off]);
            if (is_sh) {
                sh_out_f32[ulong(pr[sg]) * ulong(p.n_embd) + ulong(row_base + int(lane))] = v;
            } else {
                slots_f16[ulong(pr[sg]) * ulong(p.n_embd) + ulong(row_base + int(lane))] = half(wt[sg] * v);
            }
        }
        if (cur + 4 < p1) threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

struct NaxHcFoldDownParams {
    int mode;
    int n_embd;
    int low_rank;
    int down_n_out;
    int hc_mult;
    int b_cnt;
    float eps;
    int out_is_q8;
};

kernel void mtl_nax_hc_fold_down_q4_tp_b14(
    const device float* streams_in [[buffer(0)]],
    const device float* delta_or_sh [[buffer(1)]],
    const device float* inject_g_in [[buffer(2)]],
    const device float* norm_w [[buffer(3)]],
    const device uchar* w_down [[buffer(4)]],
    const device float* x_norm [[buffer(5)]],
    const device float* gate_w [[buffer(6)]],
    const device float* moe_accum [[buffer(7)]],
    device float* streams_tmp [[buffer(8)]],
    device float* norm_buf [[buffer(9)]],
    device half* low_out_h [[buffer(10)]],
    device float* ig_tmp [[buffer(11)]],
    constant NaxHcFoldDownParams& p [[buffer(12)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    int n_tile = int(tgid.x >> 2);
    int q_id = int(tgid.x & 3u);
    int t = int(tgid.y);
    int row_base = n_tile * 32 + q_id * 8;
    if (row_base >= p.down_n_out || t >= p.b_cnt) return;
    uint wid = tid >> 5;
    uint lane = tid & 31u;
    int e = p.n_embd;
    int hc_dim = p.hc_mult * e;
    int nblk = hc_dim >> 5;
    ulong tile_bytes = ulong(nblk) * 576ul;
    const device uchar* tbase = w_down + ulong(n_tile) * tile_bytes;
    int cx = int((lane & 1u) | ((lane >> 2u) & 2u));
    int cy = int(((lane >> 1u) & 3u) | ((lane >> 2u) & 4u));
    ulong q_off = ulong(lane) * 16ul + ulong(q_id) * 4ul;
    ulong d_off = 512ul + ulong(cy) * 8ul + ulong(q_id) * 2ul;

    threadgroup half sm_x[8192];
    threadgroup float sm_red[8][8];

    float d_reg[8];
    if (p.mode != 0) {
        const device float* xn = x_norm + ulong(t) * ulong(e);
        float gd = 0.0f;
        for (int i = int(tid); i < e; i += 256) {
            gd = fma(xn[i], gate_w[i], gd);
        }
        gd = simd_sum(gd);
        if (lane == 0u) sm_red[wid][0] = gd;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid == 0u) {
            float tot = (sm_red[0][0] + sm_red[1][0]) + (sm_red[2][0] + sm_red[3][0]) + (sm_red[4][0] + sm_red[5][0]) + (sm_red[6][0] + sm_red[7][0]);
            sm_red[0][0] = 1.0f / (1.0f + exp(-tot));
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float sh_g = sm_red[0][0];
        const device float* sh_p = delta_or_sh + ulong(t) * ulong(e);
        const device float* ma_p = moe_accum + ulong(t) * ulong(e);
        int sl = 0;
        for (int i = int(tid); i < e; i += 256) {
            d_reg[sl++] = fma(sh_g, sh_p[i], ma_p[i]);
        }
    } else {
        const device float* dp = delta_or_sh + ulong(t) * ulong(e);
        int sl = 0;
        for (int i = int(tid); i < e; i += 256) {
            d_reg[sl++] = dp[i];
        }
    }

    float ig0 = inject_g_in[ulong(t) * 4ul + 0ul];
    float ig1 = inject_g_in[ulong(t) * 4ul + 1ul];
    float ig2 = inject_g_in[ulong(t) * 4ul + 2ul];
    float ig3 = inject_g_in[ulong(t) * 4ul + 3ul];
    ulong s_base = ulong(t) * ulong(hc_dim);
    float sv0[8], sv1[8], sv2[8], sv3[8];
    float ss0 = 0.0f, ss1 = 0.0f, ss2 = 0.0f, ss3 = 0.0f;
    int sl = 0;
    for (int i = int(tid); i < e; i += 256) {
        float dv = d_reg[sl];
        float v0 = fma(ig0, dv, streams_in[s_base + ulong(i)]);
        float v1 = fma(ig1, dv, streams_in[s_base + ulong(e) + ulong(i)]);
        float v2 = fma(ig2, dv, streams_in[s_base + ulong(2 * e) + ulong(i)]);
        float v3 = fma(ig3, dv, streams_in[s_base + ulong(3 * e) + ulong(i)]);
        sv0[sl] = v0; sv1[sl] = v1; sv2[sl] = v2; sv3[sl] = v3;
        ss0 = fma(v0, v0, ss0);
        ss1 = fma(v1, v1, ss1);
        ss2 = fma(v2, v2, ss2);
        ss3 = fma(v3, v3, ss3);
        ++sl;
    }

    int chunk = (nblk + 7) >> 3;
    int kb0 = int(wid) * chunk;
    int kb1 = min(nblk, kb0 + chunk);
    uint wv_pre = 0u;
    half dw_pre = 0.0h;
    if (kb0 < kb1) {
        const device uchar* bp0 = tbase + ulong(kb0) * 576ul;
        wv_pre = *reinterpret_cast<const device uint*>(bp0 + q_off);
        dw_pre = *reinterpret_cast<const device half*>(bp0 + d_off);
    }

    float ls_ss = qwen4_nax_lane_sum4(ss0, ss1, ss2, ss3, lane);
    if (lane < 4u) sm_red[wid][lane] = ls_ss;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid < 4u) {
        float tot = (sm_red[0][tid] + sm_red[1][tid]) + (sm_red[2][tid] + sm_red[3][tid]) + (sm_red[4][tid] + sm_red[5][tid]) + (sm_red[6][tid] + sm_red[7][tid]);
        sm_red[0][tid + 4u] = rsqrt(tot / float(e) + p.eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float inv0 = sm_red[0][4];
    float inv1 = sm_red[0][5];
    float inv2 = sm_red[0][6];
    float inv3 = sm_red[0][7];

    sl = 0;
    bool write_global = (tgid.x == 0u);
    for (int i = int(tid); i < e; i += 256) {
        float n0 = sv0[sl] * inv0 * norm_w[i];
        float n1 = sv1[sl] * inv1 * norm_w[e + i];
        float n2 = sv2[sl] * inv2 * norm_w[2 * e + i];
        float n3 = sv3[sl] * inv3 * norm_w[3 * e + i];
        sm_x[i] = half(n0);
        sm_x[e + i] = half(n1);
        sm_x[2 * e + i] = half(n2);
        sm_x[3 * e + i] = half(n3);
        if (write_global) {
            streams_tmp[s_base + ulong(i)] = sv0[sl];
            streams_tmp[s_base + ulong(e) + ulong(i)] = sv1[sl];
            streams_tmp[s_base + ulong(2 * e) + ulong(i)] = sv2[sl];
            streams_tmp[s_base + ulong(3 * e) + ulong(i)] = sv3[sl];
            norm_buf[s_base + ulong(i)] = n0;
            norm_buf[s_base + ulong(e) + ulong(i)] = n1;
            norm_buf[s_base + ulong(2 * e) + ulong(i)] = n2;
            norm_buf[s_base + ulong(3 * e) + ulong(i)] = n3;
        }
        ++sl;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float acc = 0.0f;
    if (kb0 < kb1) {
        uint wv = wv_pre;
        half dw = dw_pre;
        for (int b = kb0; b < kb1; ++b) {
            uint wv_n;
            half dw_n;
            if (b + 1 < kb1) {
                const device uchar* bpn = tbase + ulong(b + 1) * 576ul;
                wv_n = *reinterpret_cast<const device uint*>(bpn + q_off);
                dw_n = *reinterpret_cast<const device half*>(bpn + d_off);
            }
            const threadgroup half4* xm = reinterpret_cast<const threadgroup half4*>(sm_x + b * 32);
            half4 xl = xm[cx];
            half4 xh = xm[4 + cx];
            half2 s2 = (xl.xy + xl.zw) + (xh.xy + xh.zw);
            half sx = half(-8.0h) * (s2.x + s2.y);
            half4 p0 = fma(q4_magic_nib_h4(wv), xl, q4_magic_nib_h4(wv >> 4) * xh);
            half2 p02 = p0.xy + p0.zw;
            acc = fma(float(dw), float((p02.x + p02.y) + sx), acc);
            wv = wv_n;
            dw = dw_n;
        }
    }
    acc += simd_shuffle_xor(acc, 1u);
    acc += simd_shuffle_xor(acc, 8u);
    if (cx == 0) sm_red[wid][cy] = acc;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (wid == 0u && lane < 8u) {
        int row = row_base + int(lane);
        if (row < p.down_n_out) {
            float s0 = (sm_red[0][lane] + sm_red[1][lane]) + (sm_red[2][lane] + sm_red[3][lane]);
            float s1 = (sm_red[4][lane] + sm_red[5][lane]) + (sm_red[6][lane] + sm_red[7][lane]);
            float val = (s0 + s1) * 0.25f;
            if (row < p.low_rank) {
                low_out_h[ulong(t) * ulong(p.low_rank) + ulong(row)] = half(val / (1.0f + exp(-val)));
            } else if (row < p.low_rank + p.hc_mult) {
                ig_tmp[ulong(t) * ulong(p.hc_mult) + ulong(row - p.low_rank)] = 2.0f / (1.0f + exp(-val));
            }
        }
    }
}

kernel void mtl_nax_hc_up_collapse_q4_tp_b1_fold(
    const device uchar* W [[buffer(0)]],
    const device half* Xh [[buffer(1)]],
    const device float* norm_buf [[buffer(2)]],
    device float* dst [[buffer(3)]],
    device q8_1_blk* q8_out [[buffer(4)]],
    const device float* streams_tmp [[buffer(5)]],
    device float* streams_dst [[buffer(6)]],
    const device float* ig_tmp [[buffer(7)]],
    device float* ig_dst [[buffer(8)]],
    constant NaxHcUpCollapseParams& p [[buffer(9)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    int n_tile = int(tgid);
    int row_base = n_tile * 32;
    if (row_base >= p.n_embd) return;
    uint wid = tid >> 5;
    uint lane = tid & 31u;
    int nblk = p.low_rank >> 5;
    int n_tiles_e = p.n_embd >> 5;
    ulong tile_bytes = ulong(nblk) * 576ul;
    int cx = int((lane & 1u) | ((lane >> 2u) & 2u));
    int cy = int(((lane >> 1u) & 3u) | ((lane >> 2u) & 4u));
    if (int(wid) < p.hc_mult && row_base + int(lane) < p.n_embd) {
        ulong so = ulong(wid) * ulong(p.n_embd) + ulong(row_base + int(lane));
        streams_dst[so] = streams_tmp[so];
    }
    if (n_tile == 0 && int(tid) < p.hc_mult) {
        ig_dst[tid] = ig_tmp[tid];
    }
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    if (int(wid) < p.hc_mult) {
        const device uchar* tbase = W + ulong(int(wid) * n_tiles_e + n_tile) * tile_bytes;
        if (nblk > 0) {
            const device uchar* bp = tbase;
            uint4 wv = reinterpret_cast<const device uint4*>(bp)[lane];
            half4 dw = reinterpret_cast<const device half4*>(bp + 512ul)[cy];
            for (int b = 0; b < nblk; ++b) {
                uint4 wv_n; half4 dw_n;
                if (b + 1 < nblk) {
                    const device uchar* bpn = tbase + ulong(b + 1) * 576ul;
                    wv_n = reinterpret_cast<const device uint4*>(bpn)[lane];
                    dw_n = reinterpret_cast<const device half4*>(bpn + 512ul)[cy];
                }
                const device half4* xm = reinterpret_cast<const device half4*>(Xh + ulong(b) * 32ul);
                half4 xl = xm[cx];
                half4 xh = xm[4 + cx];
                half2 s2 = (xl.xy + xl.zw) + (xh.xy + xh.zw);
                half sx = half(-8.0h) * (s2.x + s2.y);
                uint w[4] = {wv.x, wv.y, wv.z, wv.w};
                float d[4] = {float(dw.x), float(dw.y), float(dw.z), float(dw.w)};
                #pragma unroll
                for (int q = 0; q < 4; ++q) {
                    half4 p0 = fma(q4_magic_nib_h4(w[q]), xl, q4_magic_nib_h4(w[q] >> 4) * xh);
                    half2 p02 = p0.xy + p0.zw;
                    acc[q] = fma(d[q], float((p02.x + p02.y) + sx), acc[q]);
                }
                wv = wv_n; dw = dw_n;
            }
        }
        #pragma unroll
        for (int q = 0; q < 4; ++q) {
            acc[q] += simd_shuffle_xor(acc[q], 1u);
            acc[q] += simd_shuffle_xor(acc[q], 8u);
        }
    }
    threadgroup float sm[4][32];
    if (cx == 0 && int(wid) < p.hc_mult) {
        for (int q = 0; q < 4; ++q) sm[wid][cy + q * 8] = acc[q];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (wid == 0u) {
        int row = row_base + int(lane);
        float sum = 0.0f;
        if (row < p.n_embd) {
            for (int m = 0; m < p.hc_mult; ++m) {
                float g = 1.0f / (1.0f + exp(-sm[m][lane]));
                sum = fma(norm_buf[ulong(m) * ulong(p.n_embd) + ulong(row)], g, sum);
            }
        }
        float val = sum / float(p.hc_mult);
        if (row < p.n_embd) dst[row] = val;
        if (p.write_q8 != 0) nax_store_q8_1_from_simd(val, lane, q8_out + ulong(n_tile));
    }
}

kernel void mtl_nax_hc_up_collapse_q4_tp_b4_fold(
    const device uchar* W [[buffer(0)]],
    const device half* Xh [[buffer(1)]],
    const device float* norm_buf [[buffer(2)]],
    device float* dst [[buffer(3)]],
    device half* dst_h [[buffer(4)]],
    const device float* streams_tmp [[buffer(5)]],
    device float* streams_dst [[buffer(6)]],
    const device float* ig_tmp [[buffer(7)]],
    device float* ig_dst [[buffer(8)]],
    constant NaxHcUpCollapseParams& p [[buffer(9)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    int n_tile = int(tgid.x);
    int row_base = n_tile * 32;
    int t0 = int(tgid.y) * 4;
    int b_cnt = min(4, p.b_cnt - t0);
    if (row_base >= p.n_embd || b_cnt <= 0) return;
    uint wid = tid >> 5;
    uint lane = tid & 31u;
    int nblk = p.low_rank >> 5;
    int n_tiles_e = p.n_embd >> 5;
    ulong tile_bytes = ulong(nblk) * 576ul;
    int cx = int((lane & 1u) | ((lane >> 2u) & 2u));
    int cy = int(((lane >> 1u) & 3u) | ((lane >> 2u) & 4u));
    if (int(wid) < p.hc_mult && row_base + int(lane) < p.n_embd) {
        for (int t = 0; t < b_cnt; ++t) {
            ulong so = (ulong(t0 + t) * ulong(p.hc_mult) + ulong(wid)) * ulong(p.n_embd) + ulong(row_base + int(lane));
            streams_dst[so] = streams_tmp[so];
        }
    }
    if (n_tile == 0 && int(tid) < b_cnt * p.hc_mult) {
        ulong io = ulong(t0) * ulong(p.hc_mult) + ulong(tid);
        ig_dst[io] = ig_tmp[io];
    }
    ulong k_ul = ulong(p.low_rank);
    const device half* Xh_base = Xh + ulong(t0) * k_ul;
    float a0[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float a1[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float a2[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float a3[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    if (int(wid & 3u) < p.hc_mult) {
        int hm = int(wid & 3u);
        int ks = int(wid >> 2);
        int chunk = (nblk + 1) >> 1;
        int kb0 = ks * chunk;
        int kb1 = min(nblk, kb0 + chunk);
        const device uchar* tbase = W + ulong(hm * n_tiles_e + n_tile) * tile_bytes;
        if (kb0 < kb1) {
            const device uchar* bp = tbase + ulong(kb0) * 576ul;
            uint4 wv = reinterpret_cast<const device uint4*>(bp)[lane];
            half4 dw = reinterpret_cast<const device half4*>(bp + 512ul)[cy];
            for (int b = kb0; b < kb1; ++b) {
                uint4 wv_n; half4 dw_n;
                if (b + 1 < kb1) {
                    const device uchar* bpn = tbase + ulong(b + 1) * 576ul;
                    wv_n = reinterpret_cast<const device uint4*>(bpn)[lane];
                    dw_n = reinterpret_cast<const device half4*>(bpn + 512ul)[cy];
                }
                ulong x_off = ulong(b) * 32ul;
                const device half4* xm0 = reinterpret_cast<const device half4*>(Xh_base + x_off);
                half4 xl0 = xm0[cx], xh0 = xm0[4 + cx];
                half2 s20 = (xl0.xy + xl0.zw) + (xh0.xy + xh0.zw);
                half sx0 = half(-8.0h) * (s20.x + s20.y);
                half4 xl1 = half4(0.0h), xh1 = half4(0.0h), xl2 = half4(0.0h), xh2 = half4(0.0h), xl3 = half4(0.0h), xh3 = half4(0.0h);
                half sx1 = 0.0h, sx2 = 0.0h, sx3 = 0.0h;
                if (b_cnt > 1) {
                    const device half4* xm1 = reinterpret_cast<const device half4*>(Xh_base + k_ul + x_off);
                    xl1 = xm1[cx]; xh1 = xm1[4 + cx];
                    half2 s21 = (xl1.xy + xl1.zw) + (xh1.xy + xh1.zw);
                    sx1 = half(-8.0h) * (s21.x + s21.y);
                }
                if (b_cnt > 2) {
                    const device half4* xm2 = reinterpret_cast<const device half4*>(Xh_base + k_ul * 2ul + x_off);
                    xl2 = xm2[cx]; xh2 = xm2[4 + cx];
                    half2 s22 = (xl2.xy + xl2.zw) + (xh2.xy + xh2.zw);
                    sx2 = half(-8.0h) * (s22.x + s22.y);
                }
                if (b_cnt > 3) {
                    const device half4* xm3 = reinterpret_cast<const device half4*>(Xh_base + k_ul * 3ul + x_off);
                    xl3 = xm3[cx]; xh3 = xm3[4 + cx];
                    half2 s23 = (xl3.xy + xl3.zw) + (xh3.xy + xh3.zw);
                    sx3 = half(-8.0h) * (s23.x + s23.y);
                }
                uint w[4] = {wv.x, wv.y, wv.z, wv.w};
                float d[4] = {float(dw.x), float(dw.y), float(dw.z), float(dw.w)};
                #pragma unroll
                for (int q = 0; q < 4; ++q) {
                    half4 lq = q4_magic_nib_h4(w[q]);
                    half4 hq = q4_magic_nib_h4(w[q] >> 4);
                    half4 p0 = fma(lq, xl0, hq * xh0); half2 q0 = p0.xy + p0.zw; a0[q] = fma(d[q], float((q0.x + q0.y) + sx0), a0[q]);
                    if (b_cnt > 1) { half4 p1 = fma(lq, xl1, hq * xh1); half2 q1 = p1.xy + p1.zw; a1[q] = fma(d[q], float((q1.x + q1.y) + sx1), a1[q]); }
                    if (b_cnt > 2) { half4 p2 = fma(lq, xl2, hq * xh2); half2 q2 = p2.xy + p2.zw; a2[q] = fma(d[q], float((q2.x + q2.y) + sx2), a2[q]); }
                    if (b_cnt > 3) { half4 p3 = fma(lq, xl3, hq * xh3); half2 q3 = p3.xy + p3.zw; a3[q] = fma(d[q], float((q3.x + q3.y) + sx3), a3[q]); }
                }
                wv = wv_n; dw = dw_n;
            }
        }
        #pragma unroll
        for (int q = 0; q < 4; ++q) {
            a0[q] += simd_shuffle_xor(a0[q], 1u); a0[q] += simd_shuffle_xor(a0[q], 8u);
            if (b_cnt > 1) { a1[q] += simd_shuffle_xor(a1[q], 1u); a1[q] += simd_shuffle_xor(a1[q], 8u); }
            if (b_cnt > 2) { a2[q] += simd_shuffle_xor(a2[q], 1u); a2[q] += simd_shuffle_xor(a2[q], 8u); }
            if (b_cnt > 3) { a3[q] += simd_shuffle_xor(a3[q], 1u); a3[q] += simd_shuffle_xor(a3[q], 8u); }
        }
    }
    threadgroup float sm[4][8][32];
    if (cx == 0 && int(wid & 3u) < p.hc_mult) {
        for (int q = 0; q < 4; ++q) {
            sm[0][wid][cy + q * 8] = a0[q];
            if (b_cnt > 1) sm[1][wid][cy + q * 8] = a1[q];
            if (b_cnt > 2) sm[2][wid][cy + q * 8] = a2[q];
            if (b_cnt > 3) sm[3][wid][cy + q * 8] = a3[q];
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (int(wid) < b_cnt && row_base + int(lane) < p.n_embd) {
        int t = int(wid);
        int tg = t0 + t;
        int row = row_base + int(lane);
        ulong base = ulong(tg) * ulong(p.hc_mult * p.n_embd);
        float sum = 0.0f;
        for (int m = 0; m < p.hc_mult; ++m) {
            float g = 1.0f / (1.0f + exp(-(sm[t][m][lane] + sm[t][m + 4][lane])));
            sum = fma(norm_buf[base + ulong(m) * ulong(p.n_embd) + ulong(row)], g, sum);
        }
        float val = sum / float(p.hc_mult);
        ulong oi = ulong(tg) * ulong(p.n_embd) + ulong(row);
        dst[oi] = val;
        if ((p.write_q8 & 3) == 2) dst_h[oi] = half(val);
    }
}
