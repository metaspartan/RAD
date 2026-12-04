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
            half4 p0 = fma(half4(as_type<uchar4>(wv.x & 0x0f0f0f0fu)), xl, half4(as_type<uchar4>((wv.x >> 4) & 0x0f0f0f0fu)) * xh);
            half2 q0 = p0.xy + p0.zw; a0 = fma(float(dw.x), float((q0.x + q0.y) + sx), a0);
            half4 p1 = fma(half4(as_type<uchar4>(wv.y & 0x0f0f0f0fu)), xl, half4(as_type<uchar4>((wv.y >> 4) & 0x0f0f0f0fu)) * xh);
            half2 q1 = p1.xy + p1.zw; a1 = fma(float(dw.y), float((q1.x + q1.y) + sx), a1);
            half4 p2 = fma(half4(as_type<uchar4>(wv.z & 0x0f0f0f0fu)), xl, half4(as_type<uchar4>((wv.z >> 4) & 0x0f0f0f0fu)) * xh);
            half2 q2 = p2.xy + p2.zw; a2 = fma(float(dw.z), float((q2.x + q2.y) + sx), a2);
            half4 p3 = fma(half4(as_type<uchar4>(wv.w & 0x0f0f0f0fu)), xl, half4(as_type<uchar4>((wv.w >> 4) & 0x0f0f0f0fu)) * xh);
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
                half4 p0 = fma(half4(as_type<uchar4>(wv.x & 0x0f0f0f0fu)), xl, half4(as_type<uchar4>((wv.x >> 4) & 0x0f0f0f0fu)) * xh);
                half2 q0 = p0.xy + p0.zw; a0 = fma(float(dw.x), float((q0.x + q0.y) + sx), a0);
                half4 p1 = fma(half4(as_type<uchar4>(wv.y & 0x0f0f0f0fu)), xl, half4(as_type<uchar4>((wv.y >> 4) & 0x0f0f0f0fu)) * xh);
                half2 q1 = p1.xy + p1.zw; a1 = fma(float(dw.y), float((q1.x + q1.y) + sx), a1);
                half4 p2 = fma(half4(as_type<uchar4>(wv.z & 0x0f0f0f0fu)), xl, half4(as_type<uchar4>((wv.z >> 4) & 0x0f0f0f0fu)) * xh);
                half2 q2 = p2.xy + p2.zw; a2 = fma(float(dw.z), float((q2.x + q2.y) + sx), a2);
                half4 p3 = fma(half4(as_type<uchar4>(wv.w & 0x0f0f0f0fu)), xl, half4(as_type<uchar4>((wv.w >> 4) & 0x0f0f0f0fu)) * xh);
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

    threadgroup float sm_g[4][16 * 32];
    threadgroup half sm_x[2][16 * 32];
    threadgroup int sm_pair[16];
    threadgroup int sm_tok[16];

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
                sm_g[sg][cy + q * 8] = a0[q];
                if (cnt > 1) sm_g[sg][32 + cy + q * 8] = a1[q];
                if (cnt > 2) sm_g[sg][64 + cy + q * 8] = a2[q];
                if (cnt > 3) sm_g[sg][96 + cy + q * 8] = a3[q];
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (int(sg) < cnt) {
            int off = int(sg) * 32 + int(lane);
            float g = sm_g[0][off] + sm_g[1][off];
            float u = sm_g[2][off] + sm_g[3][off];
            float y = (row_base + int(lane) < p.n_ff) ? nax_q4hc_act(g, u, p.act_kind) : 0.0f;
            nax_store_q8_1_from_simd(y, lane, act_q8 + ulong(pr[sg]) * ulong(n_tiles_ff) + ulong(n_tile));
        }
        return;
    }

    constexpr auto desc = matmul2d_descriptor(16, 32, 32, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroup> op;
    auto ct_b = op.template get_right_input_cooperative_tensor<half, half, float>();
    tensor<threadgroup half, dextents<int, 2>, tensor_inline> tA0(&sm_x[0][0], dextents<int, 2>(32, 16));
    tensor<threadgroup half, dextents<int, 2>, tensor_inline> tA1(&sm_x[1][0], dextents<int, 2>(32, 16));
    auto acc = op.template get_destination_cooperative_tensor<nax_unqual_t<decltype(tA0)>, nax_unqual_t<decltype(ct_b)>, float>();

    for (int cur = p0; cur < p1; cur += 16) {
        int nt = min(16, p1 - cur);
        if (int(tid) < nt) {
            int pr = d_exp_pairs[cur + int(tid)];
            sm_pair[tid] = pr;
            sm_tok[tid] = pr / p.topk;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (ushort e = 0; e < acc.get_capacity(); ++e) acc[e] = 0.0f;

        int tm = int(tid >> 3);
        int c4 = int(tid & 7u);
        for (int b0 = 0; b0 < nblk; b0 += 2) {
            if (tm < nt) {
                int tok_m = sm_tok[tm];
                *reinterpret_cast<threadgroup half4*>(&sm_x[0][tm * 32 + c4 * 4]) = nax_q4hc_load_x4(x_raw, tok_m, nblk, b0, c4, p.x_is_f16);
                *reinterpret_cast<threadgroup half4*>(&sm_x[1][tm * 32 + c4 * 4]) = (b0 + 1 < nblk) ? nax_q4hc_load_x4(x_raw, tok_m, nblk, b0 + 1, c4, p.x_is_f16) : half4(0.0h);
            } else {
                *reinterpret_cast<threadgroup half4*>(&sm_x[0][tm * 32 + c4 * 4]) = half4(0.0h);
                *reinterpret_cast<threadgroup half4*>(&sm_x[1][tm * 32 + c4 * 4]) = half4(0.0h);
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
                if (ks == 0) op.run(tA0, ct_b, acc);
                else op.run(tA1, ct_b, acc);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        tensor<threadgroup float, dextents<int, 2>, tensor_inline> tS(&sm_g[sg][0], dextents<int, 2>(32, 16));
        acc.store(tS);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (int lm = int(sg); lm < nt; lm += 4) {
            int off = lm * 32 + int(lane);
            float g = sm_g[0][off] + sm_g[1][off];
            float u = sm_g[2][off] + sm_g[3][off];
            float y = (row_base + int(lane) < p.n_ff) ? nax_q4hc_act(g, u, p.act_kind) : 0.0f;
            nax_store_q8_1_from_simd(y, lane, act_q8 + ulong(sm_pair[lm]) * ulong(n_tiles_ff) + ulong(n_tile));
        }
        if (cur + 16 < p1) threadgroup_barrier(mem_flags::mem_threadgroup);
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
    device float* out_f32 [[buffer(7)]],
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

    threadgroup float sm_g[4][16 * 32];
    threadgroup half sm_x[4][16 * 32];
    threadgroup int sm_pair[16];
    threadgroup float sm_wt[16];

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
            int tok = pr[sg] / p.topk;
            nax_atomic_add_f32(&out_f32[ulong(tok) * ulong(p.n_embd) + ulong(row_base + int(lane))], wt[sg] * v);
        }
        return;
    }

    constexpr auto desc = matmul2d_descriptor(16, 32, 32, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroup> op;
    auto ct_b = op.template get_right_input_cooperative_tensor<half, half, float>();
    tensor<threadgroup half, dextents<int, 2>, tensor_inline> tA0(&sm_x[0][0], dextents<int, 2>(32, 16));
    tensor<threadgroup half, dextents<int, 2>, tensor_inline> tA1(&sm_x[1][0], dextents<int, 2>(32, 16));
    tensor<threadgroup half, dextents<int, 2>, tensor_inline> tA2(&sm_x[2][0], dextents<int, 2>(32, 16));
    tensor<threadgroup half, dextents<int, 2>, tensor_inline> tA3(&sm_x[3][0], dextents<int, 2>(32, 16));
    auto acc = op.template get_destination_cooperative_tensor<nax_unqual_t<decltype(tA0)>, nax_unqual_t<decltype(ct_b)>, float>();

    for (int cur = p0; cur < p1; cur += 16) {
        int nt = min(16, p1 - cur);
        if (int(tid) < nt) {
            int pr = d_exp_pairs[cur + int(tid)];
            sm_pair[tid] = pr;
            sm_wt[tid] = d_wtop[pr];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (ushort e = 0; e < acc.get_capacity(); ++e) acc[e] = 0.0f;

        int tm = int(tid >> 3);
        int c4 = int(tid & 7u);
        for (int b0 = 0; b0 < nblk; b0 += 4) {
            for (int ksub = 0; ksub < 4; ++ksub) {
                if (tm < nt && b0 + ksub < nblk) {
                    q8_1_blk xb = act_q8[ulong(sm_pair[tm]) * ulong(nblk) + ulong(b0 + ksub)];
                    *reinterpret_cast<threadgroup half4*>(&sm_x[ksub][tm * 32 + c4 * 4]) = half4(xb.q[c4]) * half(xb.d);
                } else {
                    *reinterpret_cast<threadgroup half4*>(&sm_x[ksub][tm * 32 + c4 * 4]) = half4(0.0h);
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
                if (sg == 0) op.run(tA0, ct_b, acc);
                else if (sg == 1) op.run(tA1, ct_b, acc);
                else if (sg == 2) op.run(tA2, ct_b, acc);
                else op.run(tA3, ct_b, acc);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        tensor<threadgroup float, dextents<int, 2>, tensor_inline> tS(&sm_g[sg][0], dextents<int, 2>(32, 16));
        acc.store(tS);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (row_base + int(lane) < p.n_embd) {
            for (int lm = int(sg); lm < nt; lm += 4) {
                int off = lm * 32 + int(lane);
                float v = (sm_g[0][off] + sm_g[1][off]) + (sm_g[2][off] + sm_g[3][off]);
                int tok = sm_pair[lm] / p.topk;
                nax_atomic_add_f32(&out_f32[ulong(tok) * ulong(p.n_embd) + ulong(row_base + int(lane))], sm_wt[lm] * v);
            }
        }
        if (cur + 16 < p1) threadgroup_barrier(mem_flags::mem_threadgroup);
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
    if (int(sg) < cnt) {
        int off = int(sg) * 32 + int(lane);
        float g = sm_g[0][off] + sm_g[1][off];
        float u = sm_g[2][off] + sm_g[3][off];
        float y = (row_base + int(lane) < p.n_ff) ? nax_q4hc_act(g, u, p.act_kind) : 0.0f;
        nax_store_q8_1_from_simd(y, lane, act_q8 + ulong(pr[sg]) * ulong(n_tiles_ff) + ulong(n_tile));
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
    device float* out_f32 [[buffer(7)]],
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
        int tok = pr[sg] / p.topk;
        nax_atomic_add_f32(&out_f32[ulong(tok) * ulong(p.n_embd) + ulong(row_base + int(lane))], wt[sg] * v);
    }
}
