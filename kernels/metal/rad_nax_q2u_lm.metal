struct Q2uTpPackParams {
    int n;
    int nblk;
};

struct Q2uTpSubPackParams {
    int n_sub;
    int nblk;
    int start_tile;
    int n_tiles_sub;
};

struct Q2uTpScreenParams {
    int n_eff;
    int k;
    int n_tiles;
    int b;
};

struct Q2uF16RescoreParams {
    int n_tiles;
    int nblk;
    int target_m;
    int has_sub_ids;
    int has_conf;
    float softcap;
    float temp;
    int top_k;
    float top_p;
    float min_p;
    ulong seed;
    int has_row_err;
    int has_draft_toks;
    int vocab_n;
    int pad;
};

inline int nax_q2u_level(float w, float sh) {
    int lv = int(floor(w / sh + 2.0f));
    return lv < 0 ? 0 : (lv > 3 ? 3 : lv);
}

inline void nax_q2u_pack_one_blk(const device uchar* bp, thread uchar lv[32], thread half& out_d, thread float& out_err_sq) {
    ushort dh_bits = ushort(bp[0]) | (ushort(bp[1]) << 8);
    float d8 = float(as_type<half>(dh_bits));
    float w[32];
    float amax = 1e-9f;
    #pragma unroll
    for (int i = 0; i < 32; ++i) {
        float v = d8 * float(char(bp[2 + i]));
        w[i] = v;
        amax = max(amax, fabs(v));
    }
    float best_s = amax / 1.5f;
    float best_e = 1e30f;
    #pragma unroll
    for (int t = 0; t < 6; ++t) {
        float s = (amax / 1.5f) * (1.0f - 0.1f * float(t));
        float sh = float(half(s));
        if (sh < 1e-9f) sh = 1e-9f;
        float e = 0.0f;
        #pragma unroll
        for (int i = 0; i < 32; ++i) {
            float r = (float(nax_q2u_level(w[i], sh)) - 1.5f) * sh - w[i];
            e = fma(r, r, e);
        }
        if (e < best_e) {
            best_e = e;
            best_s = s;
        }
    }
    half hs = half(best_s);
    float sh = float(hs);
    if (sh < 1e-9f) sh = 1e-9f;
    float wq = 0.0f;
    float qq = 0.0f;
    #pragma unroll
    for (int i = 0; i < 32; ++i) {
        int l = nax_q2u_level(w[i], sh);
        lv[i] = uchar(l);
        float q = float(l) - 1.5f;
        wq = fma(w[i], q, wq);
        qq = fma(q, q, qq);
    }
    if (qq > 1e-12f && wq > 1e-12f) {
        hs = half(wq / qq);
        sh = max(float(hs), 1e-9f);
        wq = 0.0f;
        qq = 0.0f;
        #pragma unroll
        for (int i = 0; i < 32; ++i) {
            int l = nax_q2u_level(w[i], sh);
            lv[i] = uchar(l);
            float q = float(l) - 1.5f;
            wq = fma(w[i], q, wq);
            qq = fma(q, q, qq);
        }
        if (qq > 1e-12f && wq > 1e-12f) {
            hs = half(wq / qq);
        }
    }
    out_d = hs;
    half md = hs * half(-1.5h);
    float esq = 0.0f;
    #pragma unroll
    for (int i = 0; i < 32; ++i) {
        float deq = float(fma(half(lv[i]), hs, md));
        float diff = w[i] - deq;
        esq = fma(diff, diff, esq);
    }
    out_err_sq = esq;
}

inline void nax_q2u_pack_one_blk_f32(const thread float w[32], thread uchar lv[32], thread half& out_d, thread float& out_err_sq) {
    float amax = 1e-9f;
    #pragma unroll
    for (int i = 0; i < 32; ++i) amax = max(amax, fabs(w[i]));
    float best_s = amax / 1.5f;
    float best_e = 1e30f;
    #pragma unroll
    for (int t = 0; t < 6; ++t) {
        float s = (amax / 1.5f) * (1.0f - 0.1f * float(t));
        float sh = float(half(s));
        if (sh < 1e-9f) sh = 1e-9f;
        float e = 0.0f;
        #pragma unroll
        for (int i = 0; i < 32; ++i) {
            float r = (float(nax_q2u_level(w[i], sh)) - 1.5f) * sh - w[i];
            e = fma(r, r, e);
        }
        if (e < best_e) { best_e = e; best_s = s; }
    }
    half hs = half(best_s);
    float sh = max(float(hs), 1e-9f);
    float wq = 0.0f, qq = 0.0f;
    #pragma unroll
    for (int i = 0; i < 32; ++i) {
        int l = nax_q2u_level(w[i], sh);
        lv[i] = uchar(l);
        float q = float(l) - 1.5f;
        wq = fma(w[i], q, wq);
        qq = fma(q, q, qq);
    }
    if (qq > 1e-12f && wq > 1e-12f) {
        hs = half(wq / qq);
        sh = max(float(hs), 1e-9f);
        wq = 0.0f; qq = 0.0f;
        #pragma unroll
        for (int i = 0; i < 32; ++i) {
            int l = nax_q2u_level(w[i], sh);
            lv[i] = uchar(l);
            float q = float(l) - 1.5f;
            wq = fma(w[i], q, wq);
            qq = fma(q, q, qq);
        }
        if (qq > 1e-12f && wq > 1e-12f) hs = half(wq / qq);
    }
    out_d = hs;
    half md = hs * half(-1.5h);
    float esq = 0.0f;
    #pragma unroll
    for (int i = 0; i < 32; ++i) {
        float diff = w[i] - float(fma(half(lv[i]), hs, md));
        esq = fma(diff, diff, esq);
    }
    out_err_sq = esq;
}

inline void nax_q2u_decode_blk_fmt(const device uchar* src, int row, int b, int nblk, int w_fmt, thread float w[32]) {
    if (w_fmt == 8) {
        const device uchar* bp = src + (ulong(row) * ulong(nblk) + ulong(b)) * 34ul;
        float d = float(as_type<half>(ushort(ushort(bp[0]) | (ushort(bp[1]) << 8))));
        #pragma unroll
        for (int i = 0; i < 32; ++i) w[i] = d * float(char(bp[2 + i]));
    } else if (w_fmt == 1) {
        const device half* hp = reinterpret_cast<const device half*>(src) + (ulong(row) * ulong(nblk) + ulong(b)) * 32ul;
        #pragma unroll
        for (int i = 0; i < 32; ++i) w[i] = float(hp[i]);
    } else if (w_fmt == 2) {
        const device uchar* bp = src + (ulong(row) * ulong(nblk) + ulong(b)) * 18ul;
        float d = float(as_type<half>(ushort(ushort(bp[0]) | (ushort(bp[1]) << 8))));
        #pragma unroll
        for (int i = 0; i < 16; ++i) {
            uchar byte_v = bp[2 + i];
            w[i] = d * float(int(byte_v & 0xFu) - 8);
            w[16 + i] = d * float(int(byte_v >> 4) - 8);
        }
    } else {
        const device ushort* bp = reinterpret_cast<const device ushort*>(src) + (ulong(row) * ulong(nblk) + ulong(b)) * 32ul;
        #pragma unroll
        for (int i = 0; i < 32; ++i) w[i] = as_type<float>(uint(bp[i]) << 16);
    }
}

struct Q2uFmtPackParams {
    int n;
    int nblk;
    int w_fmt;
    int pad;
};

kernel void mtl_nax_fmt_to_q2u_tp(
    const device uchar* src [[buffer(0)]],
    device uchar* dst [[buffer(1)]],
    device float* row_err [[buffer(2)]],
    constant Q2uFmtPackParams& p [[buffer(3)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint tpg [[threads_per_threadgroup]]
) {
    int n_tile = int(tgid);
    int row_base = n_tile * 32;
    if (row_base >= p.n) return;
    int nblk = p.nblk;
    ulong tile_bytes = ulong(nblk) * 320ul;
    device uchar* tbase = dst + ulong(n_tile) * tile_bytes;
    int total = nblk * 16;
    float err0 = 0.0f;
    float err1 = 0.0f;
    for (int idx = int(tid); idx < total; idx += int(tpg)) {
        int b = idx >> 4;
        int pair = (idx >> 3) & 1;
        int cy = idx & 7;
        int r0 = row_base + pair * 16 + cy;
        int r1 = r0 + 8;
        uchar lv0[32], lv1[32];
        half d0 = 0.0h, d1 = 0.0h;
        float e0 = 0.0f, e1 = 0.0f;
        if (r0 < p.n) {
            float w0[32];
            nax_q2u_decode_blk_fmt(src, r0, b, nblk, p.w_fmt, w0);
            nax_q2u_pack_one_blk_f32(w0, lv0, d0, e0);
            err0 += e0;
        } else {
            for (int i = 0; i < 32; ++i) lv0[i] = 0;
        }
        if (r1 < p.n) {
            float w1[32];
            nax_q2u_decode_blk_fmt(src, r1, b, nblk, p.w_fmt, w1);
            nax_q2u_pack_one_blk_f32(w1, lv1, d1, e1);
            err1 += e1;
        } else {
            for (int i = 0; i < 32; ++i) lv1[i] = 0;
        }
        device uchar* bp = tbase + ulong(b) * 320ul;
        device half* dp = reinterpret_cast<device half*>(bp + 256ul);
        dp[cy * 4 + pair * 2 + 0] = d0;
        dp[cy * 4 + pair * 2 + 1] = d1;
        device uint* qp = reinterpret_cast<device uint*>(bp);
        #pragma unroll
        for (int cx = 0; cx < 4; ++cx) {
            uint w = 0u;
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                uint by = uint(lv0[cx * 4 + j])
                        | (uint(lv0[16 + cx * 4 + j]) << 2u)
                        | (uint(lv1[cx * 4 + j]) << 4u)
                        | (uint(lv1[16 + cx * 4 + j]) << 6u);
                w |= (by << (j * 8));
            }
            uint ln = nax_tp_lane_of(cx, cy);
            qp[ln * 2u + uint(pair)] = w;
        }
    }
    threadgroup float sm_err[8][32];
    int grp = int(tid >> 4);
    int l16 = int(tid & 15u);
    int pair_f = (l16 >> 3) & 1;
    int cy_f = l16 & 7;
    sm_err[grp][pair_f * 16 + cy_f] = err0;
    sm_err[grp][pair_f * 16 + cy_f + 8] = err1;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid < 32u) {
        float tot_e = 0.0f;
        for (int g = 0; g < 8; ++g) tot_e += sm_err[g][tid];
        int r = row_base + int(tid);
        float er = (r < p.n) ? (sqrt(tot_e) * 1.01f + 1e-4f) : 0.0f;
        if (r < p.n) row_err[r] = er;
        float tmax = simd_max(er);
        if (tid == 0u) {
            atomic_fetch_max_explicit(reinterpret_cast<device atomic_uint*>(&row_err[p.n]), as_type<uint>(tmax), memory_order_relaxed);
        }
    }
}

kernel void mtl_nax_q8_0_to_q2u_tp(
    const device uchar* src [[buffer(0)]],
    device uchar* dst [[buffer(1)]],
    device float* row_err [[buffer(2)]],
    constant Q2uTpPackParams& p [[buffer(3)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint tpg [[threads_per_threadgroup]]
) {
    int n_tile = int(tgid);
    int row_base = n_tile * 32;
    if (row_base >= p.n) return;
    int nblk = p.nblk;
    ulong src_rb = ulong(nblk) * 34ul;
    ulong tile_bytes = ulong(nblk) * 320ul;
    device uchar* tbase = dst + ulong(n_tile) * tile_bytes;
    int total = nblk * 16;
    float err0 = 0.0f;
    float err1 = 0.0f;
    for (int idx = int(tid); idx < total; idx += int(tpg)) {
        int b = idx >> 4;
        int pair = (idx >> 3) & 1;
        int cy = idx & 7;
        int r0 = row_base + pair * 16 + cy;
        int r1 = r0 + 8;
        uchar lv0[32];
        uchar lv1[32];
        half d0 = 0.0h;
        half d1 = 0.0h;
        float e0 = 0.0f;
        float e1 = 0.0f;
        if (r0 < p.n) {
            nax_q2u_pack_one_blk(src + ulong(r0) * src_rb + ulong(b) * 34ul, lv0, d0, e0);
            err0 += e0;
        } else {
            for (int i = 0; i < 32; ++i) lv0[i] = 0;
        }
        if (r1 < p.n) {
            nax_q2u_pack_one_blk(src + ulong(r1) * src_rb + ulong(b) * 34ul, lv1, d1, e1);
            err1 += e1;
        } else {
            for (int i = 0; i < 32; ++i) lv1[i] = 0;
        }
        device uchar* bp = tbase + ulong(b) * 320ul;
        device half* dp = reinterpret_cast<device half*>(bp + 256ul);
        dp[cy * 4 + pair * 2 + 0] = d0;
        dp[cy * 4 + pair * 2 + 1] = d1;
        device uint* qp = reinterpret_cast<device uint*>(bp);
        #pragma unroll
        for (int cx = 0; cx < 4; ++cx) {
            uint w = 0u;
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                uint by = uint(lv0[cx * 4 + j])
                        | (uint(lv0[16 + cx * 4 + j]) << 2u)
                        | (uint(lv1[cx * 4 + j]) << 4u)
                        | (uint(lv1[16 + cx * 4 + j]) << 6u);
                w |= (by << (j * 8));
            }
            uint ln = nax_tp_lane_of(cx, cy);
            qp[ln * 2u + uint(pair)] = w;
        }
    }
    threadgroup float sm_err[8][32];
    int grp = int(tid >> 4);
    int l16 = int(tid & 15u);
    int pair_f = (l16 >> 3) & 1;
    int cy_f = l16 & 7;
    sm_err[grp][pair_f * 16 + cy_f] = err0;
    sm_err[grp][pair_f * 16 + cy_f + 8] = err1;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid < 32u) {
        float tot_e = 0.0f;
        for (int g = 0; g < 8; ++g) tot_e += sm_err[g][tid];
        int r = row_base + int(tid);
        float er = (r < p.n) ? (sqrt(tot_e) * 1.01f + 1e-4f) : 0.0f;
        if (r < p.n) row_err[r] = er;
        float tmax = simd_max(er);
        if (tid == 0u) {
            atomic_fetch_max_explicit(reinterpret_cast<device atomic_uint*>(&row_err[p.n]), as_type<uint>(tmax), memory_order_relaxed);
        }
    }
}

inline void nax_q2u_tp_read_row_blk(
    const device uchar* q2_full,
    int src_row,
    int b,
    int nblk,
    thread uint& out_lo_hi_0,
    thread uint& out_lo_hi_1,
    thread uint& out_lo_hi_2,
    thread uint& out_lo_hi_3,
    thread half& out_d
) {
    int st = src_row >> 5;
    int rin = src_row & 31;
    int sq = rin >> 3;
    int scy = rin & 7;
    int spair = sq >> 1;
    uint sh = uint(sq & 1) * 4u;
    const device uchar* sbp = q2_full + (ulong(st) * ulong(nblk) + ulong(b)) * 320ul;
    out_d = reinterpret_cast<const device half*>(sbp + 256ul)[scy * 4 + sq];
    const device uint* sqp = reinterpret_cast<const device uint*>(sbp);
    uint l0 = nax_tp_lane_of(0, scy);
    uint l1 = nax_tp_lane_of(1, scy);
    uint l2 = nax_tp_lane_of(2, scy);
    uint l3 = nax_tp_lane_of(3, scy);
    out_lo_hi_0 = (sqp[l0 * 2u + uint(spair)] >> sh) & 0x0F0F0F0Fu;
    out_lo_hi_1 = (sqp[l1 * 2u + uint(spair)] >> sh) & 0x0F0F0F0Fu;
    out_lo_hi_2 = (sqp[l2 * 2u + uint(spair)] >> sh) & 0x0F0F0F0Fu;
    out_lo_hi_3 = (sqp[l3 * 2u + uint(spair)] >> sh) & 0x0F0F0F0Fu;
}

kernel void mtl_nax_q2u_tp_gather_subset(
    const device uchar* q2_full [[buffer(0)]],
    const device int* sub_ids [[buffer(1)]],
    device uchar* q2_sub [[buffer(2)]],
    constant Q2uTpSubPackParams& p [[buffer(3)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint tpg [[threads_per_threadgroup]]
) {
    int n_tile = p.start_tile + int(tgid);
    if (n_tile >= p.n_tiles_sub) return;
    int row_base = n_tile * 32;
    int nblk = p.nblk;
    device uchar* tbase = q2_sub + ulong(n_tile) * ulong(nblk) * 320ul;
    int total = nblk * 16;
    for (int idx = int(tid); idx < total; idx += int(tpg)) {
        int b = idx >> 4;
        int pair = (idx >> 3) & 1;
        int cy = idx & 7;
        int s0 = row_base + pair * 16 + cy;
        int s1 = s0 + 8;
        uint a0 = 0u, a1 = 0u, a2 = 0u, a3 = 0u;
        uint b0 = 0u, b1 = 0u, b2 = 0u, b3 = 0u;
        half d0 = 0.0h, d1 = 0.0h;
        if (s0 < p.n_sub) {
            nax_q2u_tp_read_row_blk(q2_full, sub_ids[s0], b, nblk, a0, a1, a2, a3, d0);
        }
        if (s1 < p.n_sub) {
            nax_q2u_tp_read_row_blk(q2_full, sub_ids[s1], b, nblk, b0, b1, b2, b3, d1);
        }
        device uchar* bp = tbase + ulong(b) * 320ul;
        device half* dp = reinterpret_cast<device half*>(bp + 256ul);
        dp[cy * 4 + pair * 2 + 0] = d0;
        dp[cy * 4 + pair * 2 + 1] = d1;
        device uint* qp = reinterpret_cast<device uint*>(bp);
        qp[nax_tp_lane_of(0, cy) * 2u + uint(pair)] = a0 | (b0 << 4u);
        qp[nax_tp_lane_of(1, cy) * 2u + uint(pair)] = a1 | (b1 << 4u);
        qp[nax_tp_lane_of(2, cy) * 2u + uint(pair)] = a2 | (b2 << 4u);
        qp[nax_tp_lane_of(3, cy) * 2u + uint(pair)] = a3 | (b3 << 4u);
    }
}

kernel void mtl_nax_q2u_tp_screen_b1(
    const device uchar* W [[buffer(0)]],
    const device q8_1_blk* xq [[buffer(1)]],
    device float* cand_scores [[buffer(2)]],
    device int* cand_ids [[buffer(3)]],
    device float* tile_max [[buffer(4)]],
    device float* tile_sum [[buffer(5)]],
    constant Q2uTpScreenParams& p [[buffer(6)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    int n_tile = int(tgid);
    int row_base = n_tile * 32;
    if (row_base >= p.n_eff) return;
    int nblk = p.k >> 5;
    ulong tile_bytes = ulong(nblk) * 320ul;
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
        const device uchar* bp = tbase + ulong(kb0) * 320ul;
        uint2 wq = reinterpret_cast<const device uint2*>(bp)[lane];
        half4 dw = reinterpret_cast<const device half4*>(bp + 256ul)[cy];
        for (int b = kb0; b < kb1; ++b) {
            uint2 wq_n;
            half4 dw_n;
            if (b + 1 < kb1) {
                const device uchar* bpn = tbase + ulong(b + 1) * 320ul;
                wq_n = reinterpret_cast<const device uint2*>(bpn)[lane];
                dw_n = reinterpret_cast<const device half4*>(bpn + 256ul)[cy];
            }
            const device q8_1_blk& xb = xq[b];
            half4 hqlo = half4(xb.q[cx]);
            half4 hqhi = half4(xb.q[4 + cx]);
            half2 h2 = (hqlo.xy + hqlo.zw) + (hqhi.xy + hqhi.zw);
            half mq = half(-1.5h) * (h2.x + h2.y);
            float xd = xb.d;
            uint w0 = wq.x;
            uint w1 = wq.y;
            {
                half4 l0 = half4(as_type<uchar4>(w0 & 0x03030303u));
                half4 h0 = half4(as_type<uchar4>((w0 >> 2u) & 0x03030303u));
                half4 pr = fma(l0, hqlo, h0 * hqhi);
                half2 p2 = pr.xy + pr.zw;
                acc[0] = fma(float(dw.x) * xd, float((p2.x + p2.y) + mq), acc[0]);
            }
            {
                half4 l1 = half4(as_type<uchar4>((w0 >> 4u) & 0x03030303u));
                half4 h1 = half4(as_type<uchar4>((w0 >> 6u) & 0x03030303u));
                half4 pr = fma(l1, hqlo, h1 * hqhi);
                half2 p2 = pr.xy + pr.zw;
                acc[1] = fma(float(dw.y) * xd, float((p2.x + p2.y) + mq), acc[1]);
            }
            {
                half4 l2 = half4(as_type<uchar4>(w1 & 0x03030303u));
                half4 h2v = half4(as_type<uchar4>((w1 >> 2u) & 0x03030303u));
                half4 pr = fma(l2, hqlo, h2v * hqhi);
                half2 p2 = pr.xy + pr.zw;
                acc[2] = fma(float(dw.z) * xd, float((p2.x + p2.y) + mq), acc[2]);
            }
            {
                half4 l3 = half4(as_type<uchar4>((w1 >> 4u) & 0x03030303u));
                half4 h3 = half4(as_type<uchar4>((w1 >> 6u) & 0x03030303u));
                half4 pr = fma(l3, hqlo, h3 * hqhi);
                half2 p2 = pr.xy + pr.zw;
                acc[3] = fma(float(dw.w) * xd, float((p2.x + p2.y) + mq), acc[3]);
            }
            wq = wq_n;
            dw = dw_n;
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
    if (wid == 0) {
        int r = row_base + int(lane);
        bool valid = (r < p.n_eff);
        float v = valid ? ((sm[0][lane] + sm[1][lane]) + (sm[2][lane] + sm[3][lane])) : -1e30f;
        float b1 = v;
        int i1 = int(lane);
        #pragma unroll
        for (ushort off = 16; off > 0; off >>= 1) {
            float ov = simd_shuffle_xor(b1, off);
            int oi = simd_shuffle_xor(i1, off);
            if (ov > b1 || (ov == b1 && oi < i1)) { b1 = ov; i1 = oi; }
        }
        float tsum = simd_sum(valid ? exp(v - b1) : 0.0f);
        float b2 = (valid && int(lane) != i1) ? v : -1e30f;
        int i2 = (valid && int(lane) != i1) ? int(lane) : i1;
        #pragma unroll
        for (ushort off = 16; off > 0; off >>= 1) {
            float ov = simd_shuffle_xor(b2, off);
            int oi = simd_shuffle_xor(i2, off);
            if (ov > b2 || (ov == b2 && oi < i2)) { b2 = ov; i2 = oi; }
        }
        if (lane == 0u) {
            ulong base = ulong(n_tile) * 2ul;
            cand_scores[base + 0] = b1;
            cand_ids[base + 0] = row_base + i1;
            cand_scores[base + 1] = b2;
            cand_ids[base + 1] = row_base + i2;
            tile_max[n_tile] = b1;
            tile_sum[n_tile] = tsum;
        }
    }
}

kernel void mtl_nax_q2u_tp_screen_b4(
    const device uchar* W [[buffer(0)]],
    const device half* Xh [[buffer(1)]],
    device float* cand_scores [[buffer(2)]],
    device int* cand_ids [[buffer(3)]],
    device float* tile_max [[buffer(4)]],
    device float* tile_sum [[buffer(5)]],
    constant Q2uTpScreenParams& p [[buffer(6)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    int n_tile = int(tgid);
    int row_base = n_tile * 32;
    if (row_base >= p.n_eff) return;
    int nblk = p.k >> 5;
    ulong tile_bytes = ulong(nblk) * 320ul;
    const device uchar* tbase = W + ulong(n_tile) * tile_bytes;
    uint wid = tid >> 5;
    uint lane = tid & 31u;
    int cx = int((lane & 1u) | ((lane >> 2u) & 2u));
    int cy = int(((lane >> 1u) & 3u) | ((lane >> 2u) & 4u));
    int b_cnt = p.b;
    float a0[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float a1[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float a2[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float a3[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    ulong k_ul = ulong(p.k);
    int chunk = (nblk + 3) >> 2;
    int kb0 = int(wid) * chunk;
    int kb1 = min(nblk, kb0 + chunk);
    if (kb0 < kb1) {
        const device uchar* bp = tbase + ulong(kb0) * 320ul;
        uint2 wq = reinterpret_cast<const device uint2*>(bp)[lane];
        half4 dw = reinterpret_cast<const device half4*>(bp + 256ul)[cy];
        for (int b = kb0; b < kb1; ++b) {
            uint2 wq_n;
            half4 dw_n;
            if (b + 1 < kb1) {
                const device uchar* bpn = tbase + ulong(b + 1) * 320ul;
                wq_n = reinterpret_cast<const device uint2*>(bpn)[lane];
                dw_n = reinterpret_cast<const device half4*>(bpn + 256ul)[cy];
            }
            ulong x_off = ulong(b) * 32ul;
            const device half4* xm0 = reinterpret_cast<const device half4*>(Xh + x_off);
            half4 xl0 = xm0[cx], xh0 = xm0[4 + cx];
            half2 s20 = (xl0.xy + xl0.zw) + (xh0.xy + xh0.zw);
            half sx0 = half(-1.5h) * (s20.x + s20.y);
            const device half4* xm1 = reinterpret_cast<const device half4*>(Xh + k_ul + x_off);
            half4 xl1 = xm1[cx], xh1 = xm1[4 + cx];
            half2 s21 = (xl1.xy + xl1.zw) + (xh1.xy + xh1.zw);
            half sx1 = half(-1.5h) * (s21.x + s21.y);
            half4 xl2 = half4(0.0h), xh2 = half4(0.0h), xl3 = half4(0.0h), xh3 = half4(0.0h);
            half sx2 = 0.0h, sx3 = 0.0h;
            if (b_cnt > 2) {
                const device half4* xm2 = reinterpret_cast<const device half4*>(Xh + k_ul * 2ul + x_off);
                xl2 = xm2[cx]; xh2 = xm2[4 + cx];
                half2 s22 = (xl2.xy + xl2.zw) + (xh2.xy + xh2.zw);
                sx2 = half(-1.5h) * (s22.x + s22.y);
            }
            if (b_cnt > 3) {
                const device half4* xm3 = reinterpret_cast<const device half4*>(Xh + k_ul * 3ul + x_off);
                xl3 = xm3[cx]; xh3 = xm3[4 + cx];
                half2 s23 = (xl3.xy + xl3.zw) + (xh3.xy + xh3.zw);
                sx3 = half(-1.5h) * (s23.x + s23.y);
            }
            uint ws[2] = {wq.x, wq.y};
            float d[4] = {float(dw.x), float(dw.y), float(dw.z), float(dw.w)};
            #pragma unroll
            for (int q = 0; q < 4; ++q) {
                uint ww = ws[q >> 1] >> ((q & 1) * 4u);
                half4 lq = half4(as_type<uchar4>(ww & 0x03030303u));
                half4 hq = half4(as_type<uchar4>((ww >> 2u) & 0x03030303u));
                half4 p0 = fma(lq, xl0, hq * xh0); half2 q0 = p0.xy + p0.zw; a0[q] = fma(d[q], float((q0.x + q0.y) + sx0), a0[q]);
                half4 p1 = fma(lq, xl1, hq * xh1); half2 q1 = p1.xy + p1.zw; a1[q] = fma(d[q], float((q1.x + q1.y) + sx1), a1[q]);
                if (b_cnt > 2) { half4 p2 = fma(lq, xl2, hq * xh2); half2 q2 = p2.xy + p2.zw; a2[q] = fma(d[q], float((q2.x + q2.y) + sx2), a2[q]); }
                if (b_cnt > 3) { half4 p3 = fma(lq, xl3, hq * xh3); half2 q3 = p3.xy + p3.zw; a3[q] = fma(d[q], float((q3.x + q3.y) + sx3), a3[q]); }
            }
            wq = wq_n;
            dw = dw_n;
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
    if (int(wid) < b_cnt) {
        int m = int(wid);
        int r = row_base + int(lane);
        bool valid = (r < p.n_eff);
        float v = valid ? ((sm[m][0][lane] + sm[m][1][lane]) + (sm[m][2][lane] + sm[m][3][lane])) : -1e30f;
        float b1 = v;
        int i1 = int(lane);
        #pragma unroll
        for (ushort off = 16; off > 0; off >>= 1) {
            float ov = simd_shuffle_xor(b1, off);
            int oi = simd_shuffle_xor(i1, off);
            if (ov > b1 || (ov == b1 && oi < i1)) { b1 = ov; i1 = oi; }
        }
        float tsum = simd_sum(valid ? exp(v - b1) : 0.0f);
        float b2 = (valid && int(lane) != i1) ? v : -1e30f;
        int i2 = (valid && int(lane) != i1) ? int(lane) : i1;
        #pragma unroll
        for (ushort off = 16; off > 0; off >>= 1) {
            float ov = simd_shuffle_xor(b2, off);
            int oi = simd_shuffle_xor(i2, off);
            if (ov > b2 || (ov == b2 && oi < i2)) { b2 = ov; i2 = oi; }
        }
        if (lane == 0u) {
            ulong base = (ulong(m) * ulong(p.n_tiles) + ulong(n_tile)) * 2ul;
            cand_scores[base + 0] = b1;
            cand_ids[base + 0] = row_base + i1;
            cand_scores[base + 1] = b2;
            cand_ids[base + 1] = row_base + i2;
            ulong toff = ulong(m) * ulong(p.n_tiles) + ulong(n_tile);
            tile_max[toff] = b1;
            tile_sum[toff] = tsum;
        }
    }
}

kernel void mtl_nax_q2u_tp_screen_b16(
    const device uchar* W [[buffer(0)]],
    device half* Xh [[buffer(1)]],
    device float* cand_scores [[buffer(2)]],
    device int* cand_ids [[buffer(3)]],
    device float* tile_max [[buffer(4)]],
    device float* tile_sum [[buffer(5)]],
    constant Q2uTpScreenParams& p [[buffer(6)]],
    uint tgid [[threadgroup_position_in_grid]],
    ushort lane [[thread_index_in_simdgroup]],
    ushort sg [[simdgroup_index_in_threadgroup]]
) {
    int n_sub = int(sg >> 1);
    int ks = int(sg & 1);
    int n_tile = int(tgid) * 2 + n_sub;
    int row_base = n_tile * 32;
    int nblk = p.k >> 5;
    ulong tile_bytes = ulong(nblk) * 320ul;
    int cy = int(((lane >> 1u) & 3u) | ((lane >> 2u) & 4u));
    threadgroup float sm_p[4][16 * 32];
    if (row_base < p.n_eff) {
        const device uchar* tbase = W + ulong(n_tile) * tile_bytes;
        tensor<device half, dextents<int, 2>, tensor_inline> tA(Xh, dextents<int, 2>(p.k, p.b + 64));
        constexpr auto desc = matmul2d_descriptor(16, 32, 32, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
        matmul2d<desc, execution_simdgroup> op;
        auto ct_b = op.template get_right_input_cooperative_tensor<half, half, float>();
        auto acc = op.template get_destination_cooperative_tensor<nax_unqual_t<decltype(tA)>, nax_unqual_t<decltype(ct_b)>, float>();
        for (ushort e = 0; e < acc.get_capacity(); ++e) acc[e] = 0.0f;
        int chunk = (nblk + 1) >> 1;
        int kb0 = ks * chunk;
        int kb1 = min(nblk, kb0 + chunk);
        if (kb0 < kb1) {
            const device uchar* bp = tbase + ulong(kb0) * 320ul;
            uint2 wq = reinterpret_cast<const device uint2*>(bp)[lane];
            half4 dw = reinterpret_cast<const device half4*>(bp + 256ul)[cy];
            for (int b = kb0; b < kb1; ++b) {
                uint2 wq_n;
                half4 dw_n;
                if (b + 1 < kb1) {
                    const device uchar* bpn = tbase + ulong(b + 1) * 320ul;
                    wq_n = reinterpret_cast<const device uint2*>(bpn)[lane];
                    dw_n = reinterpret_cast<const device half4*>(bpn + 256ul)[cy];
                }
                uint ws[2] = {wq.x, wq.y};
                half d[4] = {dw.x, dw.y, dw.z, dw.w};
                #pragma unroll
                for (int q = 0; q < 4; ++q) {
                    uint ww = ws[q >> 1] >> ((q & 1) * 4u);
                    half4 dv = half4(d[q]);
                    half4 md = dv * half(-1.5h);
                    half4 lo = fma(half4(as_type<uchar4>(ww & 0x03030303u)), dv, md);
                    half4 hi = fma(half4(as_type<uchar4>((ww >> 2u) & 0x03030303u)), dv, md);
                    int pb = q * 4;
                    ct_b[pb + 0] = lo.x; ct_b[pb + 1] = lo.y; ct_b[pb + 2] = lo.z; ct_b[pb + 3] = lo.w;
                    ct_b[16 + pb + 0] = hi.x; ct_b[16 + pb + 1] = hi.y; ct_b[16 + pb + 2] = hi.z; ct_b[16 + pb + 3] = hi.w;
                }
                auto sA = tA.slice(b * 32, 0);
                op.run(sA, ct_b, acc);
                wq = wq_n;
                dw = dw_n;
            }
        }
        tensor<threadgroup float, dextents<int, 2>, tensor_inline> tS(&sm_p[sg][0], dextents<int, 2>(32, 16));
        acc.store(tS);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (row_base < p.n_eff) {
        int s0 = n_sub * 2;
        int r = row_base + int(lane);
        bool valid = (r < p.n_eff);
        for (int m = ks; m < p.b; m += 2) {
            float v = valid ? (sm_p[s0][m * 32 + int(lane)] + sm_p[s0 + 1][m * 32 + int(lane)]) : -1e30f;
            float b1 = v;
            int i1 = int(lane);
            #pragma unroll
            for (ushort off = 16; off > 0; off >>= 1) {
                float ov = simd_shuffle_xor(b1, off);
                int oi = simd_shuffle_xor(i1, off);
                if (ov > b1 || (ov == b1 && oi < i1)) { b1 = ov; i1 = oi; }
            }
            float tsum = simd_sum(valid ? exp(v - b1) : 0.0f);
            float b2 = (valid && int(lane) != i1) ? v : -1e30f;
            int i2 = (valid && int(lane) != i1) ? int(lane) : i1;
            #pragma unroll
            for (ushort off = 16; off > 0; off >>= 1) {
                float ov = simd_shuffle_xor(b2, off);
                int oi = simd_shuffle_xor(i2, off);
                if (ov > b2 || (ov == b2 && oi < i2)) { b2 = ov; i2 = oi; }
            }
            if (lane == 0u) {
                ulong base = (ulong(m) * ulong(p.n_tiles) + ulong(n_tile)) * 2ul;
                cand_scores[base + 0] = b1;
                cand_ids[base + 0] = row_base + i1;
                cand_scores[base + 1] = b2;
                cand_ids[base + 1] = row_base + i2;
                ulong toff = ulong(m) * ulong(p.n_tiles) + ulong(n_tile);
                tile_max[toff] = b1;
                tile_sum[toff] = tsum;
            }
        }
    }
}

kernel void mtl_nax_q2u_tp_screen_b64(
    const device uchar* W [[buffer(0)]],
    device half* Xh [[buffer(1)]],
    device float* cand_scores [[buffer(2)]],
    device int* cand_ids [[buffer(3)]],
    device float* tile_max [[buffer(4)]],
    device float* tile_sum [[buffer(5)]],
    constant Q2uTpScreenParams& p [[buffer(6)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    ushort lane [[thread_index_in_simdgroup]],
    ushort sg [[simdgroup_index_in_threadgroup]]
) {
    int n_tile = int(tgid.x) * 4 + int(sg);
    int m_base = int(tgid.y) * 32;
    int row_base = n_tile * 32;
    if (row_base >= p.n_eff || m_base >= p.b) return;
    int nb = min(32, p.b - m_base);
    int nblk = p.k >> 5;
    ulong tile_bytes = ulong(nblk) * 320ul;
    const device uchar* tbase = W + ulong(n_tile) * tile_bytes;
    int cy = int(((lane >> 1u) & 3u) | ((lane >> 2u) & 4u));
    threadgroup float sm_p[4][32 * 32];

    tensor<device half, dextents<int, 2>, tensor_inline> tA(Xh, dextents<int, 2>(p.k, p.b + 64));
    constexpr auto desc = matmul2d_descriptor(32, 32, 32, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroup> op;
    auto ct_b = op.template get_right_input_cooperative_tensor<half, half, float>();
    auto acc = op.template get_destination_cooperative_tensor<nax_unqual_t<decltype(tA)>, nax_unqual_t<decltype(ct_b)>, float>();
    tensor<threadgroup float, dextents<int, 2>, tensor_inline> tS(&sm_p[sg][0], dextents<int, 2>(32, 32));
    int r = row_base + int(lane);
    bool valid = (r < p.n_eff);

    for (ushort e = 0; e < acc.get_capacity(); ++e) acc[e] = 0.0f;
    for (int b = 0; b < nblk; ++b) {
        const device uchar* bp = tbase + ulong(b) * 320ul;
        uint2 wq = reinterpret_cast<const device uint2*>(bp)[lane];
        half4 dw = reinterpret_cast<const device half4*>(bp + 256ul)[cy];
        uint ws[2] = {wq.x, wq.y};
        half d[4] = {dw.x, dw.y, dw.z, dw.w};
        #pragma unroll
        for (int q = 0; q < 4; ++q) {
            uint ww = ws[q >> 1] >> ((q & 1) * 4u);
            half4 dv = half4(d[q]);
            half4 md = dv * half(-1.5h);
            half4 lo = fma(half4(as_type<uchar4>(ww & 0x03030303u)), dv, md);
            half4 hi = fma(half4(as_type<uchar4>((ww >> 2u) & 0x03030303u)), dv, md);
            int pb = q * 4;
            ct_b[pb + 0] = lo.x; ct_b[pb + 1] = lo.y; ct_b[pb + 2] = lo.z; ct_b[pb + 3] = lo.w;
            ct_b[16 + pb + 0] = hi.x; ct_b[16 + pb + 1] = hi.y; ct_b[16 + pb + 2] = hi.z; ct_b[16 + pb + 3] = hi.w;
        }
        auto sA = tA.slice(b * 32, m_base);
        op.run(sA, ct_b, acc);
    }
    acc.store(tS);
    simdgroup_barrier(mem_flags::mem_threadgroup);
    for (int lm = 0; lm < nb; ++lm) {
        int m = m_base + lm;
        float v = valid ? sm_p[sg][lm * 32 + int(lane)] : -1e30f;
        float b1 = v;
        int i1 = int(lane);
        #pragma unroll
        for (ushort off = 16; off > 0; off >>= 1) {
            float ov = simd_shuffle_xor(b1, off);
            int oi = simd_shuffle_xor(i1, off);
            if (ov > b1 || (ov == b1 && oi < i1)) { b1 = ov; i1 = oi; }
        }
        float tsum = simd_sum(valid ? exp(v - b1) : 0.0f);
        float b2 = (valid && int(lane) != i1) ? v : -1e30f;
        int i2 = (valid && int(lane) != i1) ? int(lane) : i1;
        #pragma unroll
        for (ushort off = 16; off > 0; off >>= 1) {
            float ov = simd_shuffle_xor(b2, off);
            int oi = simd_shuffle_xor(i2, off);
            if (ov > b2 || (ov == b2 && oi < i2)) { b2 = ov; i2 = oi; }
        }
        if (lane == 0u) {
            ulong base = (ulong(m) * ulong(p.n_tiles) + ulong(n_tile)) * 2ul;
            cand_scores[base + 0] = b1;
            cand_ids[base + 0] = row_base + i1;
            cand_scores[base + 1] = b2;
            cand_ids[base + 1] = row_base + i2;
            ulong toff = ulong(m) * ulong(p.n_tiles) + ulong(n_tile);
            tile_max[toff] = b1;
            tile_sum[toff] = tsum;
        }
    }
}

inline float nax_q2u_prng_u01(ulong x) {
    x += 0x9e3779b97f4a7c15ul;
    x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ul;
    x = (x ^ (x >> 27)) * 0x94d049bb133111ebul;
    x = x ^ (x >> 31);
    return float((x >> 40) & 0xFFFFFFul) * (1.0f / 16777216.0f);
}

inline float nax_q2u_dot_exact_q8_f16_blk(const device uchar* bp, const device half4* xh_blk) {
    ushort dh_bits = ushort(bp[0]) | (ushort(bp[1]) << 8);
    float dw = float(as_type<half>(dh_bits));
    float s = 0.0f;
    const device uchar* qp = bp + 2;
    #pragma unroll
    for (int g = 0; g < 8; ++g) {
        char4 w4 = char4(char(qp[g * 4 + 0]), char(qp[g * 4 + 1]), char(qp[g * 4 + 2]), char(qp[g * 4 + 3]));
        s += dot(float4(w4), float4(xh_blk[g]));
    }
    return dw * s;
}

inline float nax_q2u_dot_exact_fmt_f16_blk(const device uchar* w_base, int row, int bi, int nblk, int w_fmt, const device half4* xh_blk) {
    if (w_fmt == 0 || w_fmt == 8) {
        const device uchar* bp = w_base + (ulong(row) * ulong(nblk) + ulong(bi)) * 34ul;
        return nax_q2u_dot_exact_q8_f16_blk(bp, xh_blk);
    }
    if (w_fmt == 1) {
        const device half4* hp = reinterpret_cast<const device half4*>(w_base) + (ulong(row) * ulong(nblk) + ulong(bi)) * 8ul;
        float s = 0.0f;
        #pragma unroll
        for (int g = 0; g < 8; ++g) s += dot(float4(hp[g]), float4(xh_blk[g]));
        return s;
    }
    if (w_fmt == 2) {
        const device uchar* bp = w_base + (ulong(row) * ulong(nblk) + ulong(bi)) * 18ul;
        float dw = float(as_type<half>(ushort(ushort(bp[0]) | (ushort(bp[1]) << 8))));
        float s = 0.0f;
        #pragma unroll
        for (int g = 0; g < 4; ++g) {
            uchar b0 = bp[2 + g * 4 + 0];
            uchar b1 = bp[2 + g * 4 + 1];
            uchar b2 = bp[2 + g * 4 + 2];
            uchar b3 = bp[2 + g * 4 + 3];
            float4 lo = float4(float(int(b0 & 0xFu) - 8), float(int(b1 & 0xFu) - 8), float(int(b2 & 0xFu) - 8), float(int(b3 & 0xFu) - 8));
            float4 hi = float4(float(int(b0 >> 4) - 8), float(int(b1 >> 4) - 8), float(int(b2 >> 4) - 8), float(int(b3 >> 4) - 8));
            s += dot(lo, float4(xh_blk[g])) + dot(hi, float4(xh_blk[4 + g]));
        }
        return dw * s;
    }
    const device ushort4* bf = reinterpret_cast<const device ushort4*>(w_base) + (ulong(row) * ulong(nblk) + ulong(bi)) * 8ul;
    float s = 0.0f;
    #pragma unroll
    for (int g = 0; g < 8; ++g) {
        ushort4 b4 = bf[g];
        float4 w4 = float4(as_type<float>(uint(b4.x) << 16), as_type<float>(uint(b4.y) << 16), as_type<float>(uint(b4.z) << 16), as_type<float>(uint(b4.w) << 16));
        s += dot(w4, float4(xh_blk[g]));
    }
    return s;
}

kernel void mtl_nax_q2u_rescore_exact_f16(
    const device uchar* w_exact_q8 [[buffer(0)]],
    const device half* Xh [[buffer(1)]],
    const device float* cand_scores [[buffer(2)]],
    const device int* cand_ids [[buffer(3)]],
    const device float* tile_max [[buffer(4)]],
    const device float* tile_sum [[buffer(5)]],
    const device int* sub_ids [[buffer(6)]],
    device int* tok_out [[buffer(7)]],
    device float* conf_out [[buffer(8)]],
    const device float* row_err [[buffer(9)]],
    const device int* draft_toks [[buffer(10)]],
    constant Q2uF16RescoreParams& p [[buffer(11)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    int m = int(tgid);
    int wid = int(tid >> 5);
    int lane = int(tid & 31u);

    threadgroup float sm_red[8];
    threadgroup int sm_wid[8];
    threadgroup float sm_gmax;
    threadgroup int sm_gmax_ti;
    threadgroup float sm_gsum;
    threadgroup float sm_xnorm;
    threadgroup float sm_seed_bar;
    threadgroup int sm_seed_id;
    threadgroup int sm_seed2_id;
    threadgroup atomic_uint sm_hist[256];
    threadgroup int sm_cut_bin;
    threadgroup atomic_uint sm_cnt;
    threadgroup int sm_cands[512];
    threadgroup float sm_exact[512];

    const device float* tm_p = tile_max + ulong(m) * ulong(p.n_tiles);
    const device float* ts_p = tile_sum + ulong(m) * ulong(p.n_tiles);
    float lmax = -1e30f;
    int lti = 0;
    for (int ti = int(tid); ti < p.n_tiles; ti += 256) {
        float tv = tm_p[ti];
        if (tv > lmax) {
            lmax = tv;
            lti = ti;
        }
    }
    #pragma unroll
    for (ushort off = 16; off > 0; off >>= 1) {
        float ov = simd_shuffle_xor(lmax, off);
        int oi = simd_shuffle_xor(lti, off);
        if (ov > lmax || (ov == lmax && oi < lti)) {
            lmax = ov;
            lti = oi;
        }
    }
    if (lane == 0) {
        sm_red[wid] = lmax;
        sm_wid[wid] = lti;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (wid == 0) {
        float v = (lane < 8) ? sm_red[lane] : -1e30f;
        int vi = (lane < 8) ? sm_wid[lane] : 0;
        #pragma unroll
        for (ushort off = 4; off > 0; off >>= 1) {
            float ov = simd_shuffle_xor(v, off);
            int oi = simd_shuffle_xor(vi, off);
            if (ov > v || (ov == v && oi < vi)) {
                v = ov;
                vi = oi;
            }
        }
        if (lane == 0) {
            sm_gmax = v;
            sm_gmax_ti = vi;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float gmax = sm_gmax;

    if (p.has_conf != 0) {
        float lsum = 0.0f;
        for (int ti = int(tid); ti < p.n_tiles; ti += 256) {
            lsum += ts_p[ti] * exp(tm_p[ti] - gmax);
        }
        lsum = simd_sum(lsum);
        if (lane == 0) sm_red[wid] = lsum;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (wid == 0) {
            float v = (lane < 8) ? sm_red[lane] : 0.0f;
            v = simd_sum(v);
            if (lane == 0) sm_gsum = v;
        }
    } else if (tid == 0) {
        sm_gsum = 1.0f;
    }

    int n_cands_in = p.n_tiles * 2;
    const device float* cs_p = cand_scores + ulong(m) * ulong(n_cands_in);
    const device int* ci_p = cand_ids + ulong(m) * ulong(n_cands_in);
    ulong q8_rb = ulong(p.nblk) * 34ul;
    const device half4* xrow = reinterpret_cast<const device half4*>(Xh + ulong(m) * ulong(p.nblk) * 32ul);

    bool use_exact_bar = (p.has_row_err != 0 && p.temp <= 1e-5f && p.top_k != -16);
    int w_fmt = p.pad;
    if (use_exact_bar) {
        int top_rid = ci_p[sm_gmax_ti * 2];
        int top2_rid = ci_p[sm_gmax_ti * 2 + 1];
        int seed1 = p.has_sub_ids ? sub_ids[top_rid] : top_rid;
        int seed3 = p.has_sub_ids ? sub_ids[top2_rid] : top2_rid;
        if (seed3 < 0 || seed3 >= p.vocab_n || seed3 == seed1) seed3 = -1;
        int seed2 = -1;
        if (p.has_draft_toks != 0) {
            int dt = draft_toks[m];
            if (dt >= 0 && dt < p.vocab_n && dt != seed1 && dt != seed3) seed2 = dt;
        }
        float xsq = 0.0f;
        int n_h4 = p.nblk * 8;
        for (int j = int(tid); j < n_h4; j += 256) {
            float4 xv = float4(xrow[j]);
            xsq += dot(xv, xv);
        }
        xsq = simd_sum(xsq);
        if (lane == 0) sm_red[wid] = xsq;
        float s1_val = -1e30f;
        float s2_val = -1e30f;
        float s3_val = -1e30f;
        if (wid == 0) {
            float acc = 0.0f;
            for (int bi = lane; bi < p.nblk; bi += 32) {
                acc += nax_q2u_dot_exact_fmt_f16_blk(w_exact_q8, seed1, bi, p.nblk, w_fmt, xrow + ulong(bi) * 8ul);
            }
            s1_val = simd_sum(acc);
        } else if (wid == 1 && seed2 >= 0) {
            float acc = 0.0f;
            for (int bi = lane; bi < p.nblk; bi += 32) {
                acc += nax_q2u_dot_exact_fmt_f16_blk(w_exact_q8, seed2, bi, p.nblk, w_fmt, xrow + ulong(bi) * 8ul);
            }
            s2_val = simd_sum(acc);
        } else if (wid == 2 && seed3 >= 0) {
            float acc = 0.0f;
            for (int bi = lane; bi < p.nblk; bi += 32) {
                acc += nax_q2u_dot_exact_fmt_f16_blk(w_exact_q8, seed3, bi, p.nblk, w_fmt, xrow + ulong(bi) * 8ul);
            }
            s3_val = simd_sum(acc);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (wid == 0 && lane == 0) {
            float tot_xsq = 0.0f;
            for (int w = 0; w < 8; ++w) tot_xsq += sm_red[w];
            sm_xnorm = sqrt(tot_xsq);
            sm_seed_bar = s1_val;
            sm_seed_id = seed1;
            sm_seed2_id = seed2;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (wid == 1 && lane == 0 && seed2 >= 0) {
            if (s2_val > sm_seed_bar || (s2_val == sm_seed_bar && seed2 < sm_seed_id)) {
                sm_seed_bar = s2_val;
                sm_seed_id = seed2;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (wid == 2 && lane == 0 && seed3 >= 0) {
            if (s3_val > sm_seed_bar || (s3_val == sm_seed_bar && seed3 < sm_seed_id)) {
                sm_seed_bar = s3_val;
                sm_seed_id = seed3;
            }
        }
        if (tid == 0) atomic_store_explicit(&sm_cnt, 0u, memory_order_relaxed);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        float x_norm = sm_xnorm;
        float best_bar = sm_seed_bar;
        int best_id = sm_seed_id;
        int skip1 = seed1;
        int skip2 = sm_seed2_id;
        int skip3 = seed3;
        float max_eb = row_err[p.vocab_n] * x_norm;
        float fast_cut = best_bar - max_eb;

        for (int i = int(tid); i < n_cands_in; i += 256) {
            float sc = cs_p[i];
            if (sc < fast_cut || sc <= -1e20f) continue;
            int rid = ci_p[i];
            int gid = p.has_sub_ids ? sub_ids[rid] : rid;
            if (gid == skip1 || gid == skip2 || gid == skip3) continue;
            if (sc + row_err[gid] * x_norm < best_bar) continue;
            uint dst = atomic_fetch_add_explicit(&sm_cnt, 1u, memory_order_relaxed);
            if (dst < 512u) sm_cands[dst] = gid;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        int n_surv = int(atomic_load_explicit(&sm_cnt, memory_order_relaxed));
        if (n_surv == 0) {
            if (tid == 0) {
                tok_out[m] = best_id;
                if (p.has_conf) {
                    float fv = (p.softcap > 0.0f) ? (p.softcap * tanh(best_bar / p.softcap)) : best_bar;
                    float pr = exp(fv - gmax) / max(sm_gsum, 1e-12f);
                    conf_out[m] = clamp(pr, 0.0f, 1.0f);
                }
            }
            return;
        }
        if (n_surv <= p.target_m && n_surv <= 512) {
            for (int ci = wid; ci < n_surv; ci += 8) {
                int row = sm_cands[ci];
                float acc = 0.0f;
                for (int bi = lane; bi < p.nblk; bi += 32) {
                    acc += nax_q2u_dot_exact_fmt_f16_blk(w_exact_q8, row, bi, p.nblk, w_fmt, xrow + ulong(bi) * 8ul);
                }
                float val = simd_sum(acc);
                if (lane == 0) sm_exact[ci] = val;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            float bval = best_bar;
            int bid = best_id;
            for (int ci = int(tid); ci < n_surv; ci += 256) {
                float v = sm_exact[ci];
                int rid = sm_cands[ci];
                if (v > bval || (v == bval && rid < bid)) {
                    bval = v;
                    bid = rid;
                }
            }
            #pragma unroll
            for (ushort off = 16; off > 0; off >>= 1) {
                float ov = simd_shuffle_xor(bval, off);
                int oi = simd_shuffle_xor(bid, off);
                if (ov > bval || (ov == bval && oi < bid)) {
                    bval = ov;
                    bid = oi;
                }
            }
            if (lane == 0) {
                sm_red[wid] = bval;
                sm_wid[wid] = bid;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (tid == 0) {
                float fv = sm_red[0];
                int fi = sm_wid[0];
                for (int w = 1; w < 8; ++w) {
                    if (sm_red[w] > fv || (sm_red[w] == fv && sm_wid[w] < fi)) {
                        fv = sm_red[w];
                        fi = sm_wid[w];
                    }
                }
                tok_out[m] = fi;
                if (p.has_conf) {
                    float fvc = (p.softcap > 0.0f) ? (p.softcap * tanh(fv / p.softcap)) : fv;
                    float pr = exp(fvc - gmax) / max(sm_gsum, 1e-12f);
                    conf_out[m] = clamp(pr, 0.0f, 1.0f);
                }
            }
            return;
        }
    }

    atomic_store_explicit(&sm_hist[tid], 0u, memory_order_relaxed);
    if (tid == 0) atomic_store_explicit(&sm_cnt, 0u, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (int i = int(tid); i < n_cands_in; i += 256) {
        float sc = cs_p[i];
        int bin = (sc > -1e20f) ? int((gmax - sc) * 8.0f) : 255;
        if (bin < 0) bin = 0;
        if (bin > 255) bin = 255;
        atomic_fetch_add_explicit(&sm_hist[bin], 1u, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid == 0) {
        uint acc = 0u;
        int cb = 255;
        for (int bi = 0; bi < 256; ++bi) {
            acc += atomic_load_explicit(&sm_hist[bi], memory_order_relaxed);
            if (int(acc) >= p.target_m) {
                cb = bi;
                break;
            }
        }
        sm_cut_bin = cb;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    int cut_bin = sm_cut_bin;

    for (int i = int(tid); i < n_cands_in; i += 256) {
        float sc = cs_p[i];
        if (sc <= -1e20f) continue;
        int bin = int((gmax - sc) * 8.0f);
        if (bin < 0) bin = 0;
        if (bin > 255) bin = 255;
        if (bin < cut_bin) {
            uint dst = atomic_fetch_add_explicit(&sm_cnt, 1u, memory_order_relaxed);
            if (dst < 512u) {
                int rid = ci_p[i];
                sm_cands[dst] = p.has_sub_ids ? sub_ids[rid] : rid;
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (int i = int(tid); i < n_cands_in; i += 256) {
        if (atomic_load_explicit(&sm_cnt, memory_order_relaxed) >= 512u) break;
        float sc = cs_p[i];
        if (sc <= -1e20f) continue;
        int bin = int((gmax - sc) * 8.0f);
        if (bin < 0) bin = 0;
        if (bin > 255) bin = 255;
        if (bin == cut_bin) {
            uint dst = atomic_fetch_add_explicit(&sm_cnt, 1u, memory_order_relaxed);
            if (dst < 512u) {
                int rid = ci_p[i];
                sm_cands[dst] = p.has_sub_ids ? sub_ids[rid] : rid;
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    int n_cand = int(atomic_load_explicit(&sm_cnt, memory_order_relaxed));
    if (n_cand > 512) n_cand = 512;
    if (n_cand <= 0) {
        if (tid == 0) {
            tok_out[m] = 0;
            if (p.has_conf) conf_out[m] = 0.0f;
        }
        return;
    }

    for (int ci = wid; ci < n_cand; ci += 8) {
        int row = sm_cands[ci];
        float acc = 0.0f;
        for (int bi = lane; bi < p.nblk; bi += 32) {
            acc += nax_q2u_dot_exact_fmt_f16_blk(w_exact_q8, row, bi, p.nblk, w_fmt, xrow + ulong(bi) * 8ul);
        }
        float val = simd_sum(acc);
        if (lane == 0) {
            if (p.softcap > 0.0f) val = p.softcap * tanh(val / p.softcap);
            sm_exact[ci] = val;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (p.top_k == -16) {
        if (tid == 0) {
            float top_v[16];
            int top_i[16];
            for (int k = 0; k < 16; ++k) {
                top_v[k] = -1e30f;
                top_i[k] = -1;
            }
            for (int ci = 0; ci < n_cand; ++ci) {
                float v = sm_exact[ci];
                int rid = sm_cands[ci];
                if (v > top_v[15]) {
                    int pos = 15;
                    while (pos > 0 && (v > top_v[pos - 1] || (v == top_v[pos - 1] && rid < top_i[pos - 1]))) {
                        top_v[pos] = top_v[pos - 1];
                        top_i[pos] = top_i[pos - 1];
                        --pos;
                    }
                    top_v[pos] = v;
                    top_i[pos] = rid;
                }
            }
            int out_base = m * 16;
            for (int k = 0; k < 16; ++k) {
                tok_out[out_base + k] = (top_i[k] >= 0) ? top_i[k] : 0;
                if (p.has_conf) conf_out[out_base + k] = top_v[k];
            }
        }
        return;
    }

    if (p.temp <= 1e-5f) {
        float bval = -1e30f;
        int bid = 0x7fffffff;
        for (int ci = int(tid); ci < n_cand; ci += 256) {
            float v = sm_exact[ci];
            int rid = sm_cands[ci];
            if (v > bval || (v == bval && rid < bid)) {
                bval = v;
                bid = rid;
            }
        }
        #pragma unroll
        for (ushort off = 16; off > 0; off >>= 1) {
            float ov = simd_shuffle_xor(bval, off);
            int oi = simd_shuffle_xor(bid, off);
            if (ov > bval || (ov == bval && oi < bid)) {
                bval = ov;
                bid = oi;
            }
        }
        if (lane == 0) {
            sm_red[wid] = bval;
            sm_wid[wid] = bid;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid == 0) {
            float fv = sm_red[0];
            int fi = sm_wid[0];
            for (int w = 1; w < 8; ++w) {
                if (sm_red[w] > fv || (sm_red[w] == fv && sm_wid[w] < fi)) {
                    fv = sm_red[w];
                    fi = sm_wid[w];
                }
            }
            tok_out[m] = fi;
            if (p.has_conf) {
                float pr = exp(fv - gmax) / max(sm_gsum, 1e-12f);
                conf_out[m] = clamp(pr, 0.0f, 1.0f);
            }
        }
        return;
    }

    if (tid == 0) {
        int eff_k = (p.top_k > 0 && p.top_k < n_cand) ? p.top_k : n_cand;
        if (eff_k > 64) eff_k = 64;
        float top_v[64];
        int top_i[64];
        for (int k = 0; k < eff_k; ++k) {
            top_v[k] = -1e30f;
            top_i[k] = -1;
        }
        for (int ci = 0; ci < n_cand; ++ci) {
            float v = sm_exact[ci];
            int rid = sm_cands[ci];
            if (v > top_v[eff_k - 1]) {
                int pos = eff_k - 1;
                while (pos > 0 && (v > top_v[pos - 1] || (v == top_v[pos - 1] && rid < top_i[pos - 1]))) {
                    top_v[pos] = top_v[pos - 1];
                    top_i[pos] = top_i[pos - 1];
                    --pos;
                }
                top_v[pos] = v;
                top_i[pos] = rid;
            }
        }
        float max_v = top_v[0];
        float inv_t = 1.0f / p.temp;
        float probs[64];
        float psum = 0.0f;
        for (int k = 0; k < eff_k; ++k) {
            if (top_i[k] < 0) { probs[k] = 0.0f; continue; }
            float pr = exp((top_v[k] - max_v) * inv_t);
            probs[k] = pr;
            psum += pr;
        }
        float inv_s = (psum > 0.0f) ? (1.0f / psum) : 0.0f;
        float p0_max = probs[0] * inv_s;
        float min_thr = (p.min_p > 0.0f) ? (p.min_p * p0_max) : 0.0f;
        float cum = 0.0f;
        int keep = 0;
        for (int k = 0; k < eff_k; ++k) {
            if (top_i[k] < 0) break;
            float pk = probs[k] * inv_s;
            if (k > 0 && min_thr > 0.0f && pk < min_thr) break;
            probs[k] = pk;
            cum += pk;
            keep = k + 1;
            if (p.top_p > 0.0f && p.top_p < 1.0f && cum >= p.top_p) break;
        }
        ulong row_seed = p.seed ^ (ulong(m) * 0x9e3779b97f4a7c15ul);
        float best_score = -1.0f;
        int chosen = top_i[0];
        float chosen_v = top_v[0];
        for (int k = 0; k < keep; ++k) {
            if (probs[k] <= 0.0f) continue;
            float u = nax_q2u_prng_u01(row_seed ^ (ulong(uint(top_i[k])) * 0xbf58476d1ce4e5b9ul));
            u = clamp(u, 1e-7f, 1.0f - 1e-7f);
            float sc = probs[k] / (-log(u));
            if (sc > best_score) {
                best_score = sc;
                chosen = top_i[k];
                chosen_v = top_v[k];
            }
        }
        tok_out[m] = chosen;
        if (p.has_conf) {
            float pr = exp(chosen_v - gmax) / max(sm_gsum, 1e-12f);
            conf_out[m] = clamp(pr, 0.0f, 1.0f);
        }
    }
}

struct NaxUbtGqaTreeSplitParams {
    int pos0;
    int b_cnt;
    int n_head;
    int n_head_kv;
    int dh;
    int swa_window;
    float softcap;
    int has_anc;
    int n_splits;
};

kernel void mtl_nax_llm_gqa_tree_d256_splitk(
    const device float* q [[buffer(0)]],
    device half* kc [[buffer(1)]],
    device half* vc [[buffer(2)]],
    const device ulong* d_tree_anc [[buffer(3)]],
    device float* sk_m [[buffer(4)]],
    device float* sk_l [[buffer(5)]],
    device float* sk_o [[buffer(6)]],
    constant NaxUbtGqaTreeSplitParams& p [[buffer(7)]],
    uint3 gid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]]
) {
    int kh = int(gid.x);
    int sp = int(gid.z);
    int gqa = p.n_head / p.n_head_kv;
    int total_q = gqa * p.b_cnt;
    int q0 = int(gid.y) * 32;
    if (kh >= p.n_head_kv || q0 >= total_q || sp >= p.n_splits) return;
    int nt = min(32, total_q - q0);
    float scale = rsqrt(256.0f);
    constexpr float kLog2E = 1.4426950408889634f;
    float scale_l2 = scale * kLog2E;
    int stride_q = p.n_head * 256;
    int stride_kv = p.n_head_kv * 256;

    int end_all = p.pos0 + p.b_cnt;
    int start_all = (p.swa_window > 0 && end_all > p.swa_window) ? (end_all - p.swa_window) : 0;
    int span = end_all - start_all;
    int chunk = (span + p.n_splits - 1) / p.n_splits;
    int k_start = start_all + sp * chunk;
    int k_end = min(end_all, k_start + chunk);

    threadgroup half sm_q0[32 * 128];
    threadgroup half sm_q1[32 * 128];
    threadgroup LlmNaxSP256 sm_sp;
    threadgroup ulong sm_anc[32];
    threadgroup float sm_m[32];
    threadgroup float sm_l[32];
    threadgroup float sm_eo[32];
    threadgroup int sm_any[4];

    for (int idx4 = int(tid); idx4 < 32 * 32; idx4 += 128) {
        int r = idx4 >> 5;
        int d4 = idx4 & 31;
        threadgroup half4* dst0 = reinterpret_cast<threadgroup half4*>(sm_q0 + r * 128 + d4 * 4);
        threadgroup half4* dst1 = reinterpret_cast<threadgroup half4*>(sm_q1 + r * 128 + d4 * 4);
        if (r < nt) {
            int qi = q0 + r;
            int t = qi / gqa;
            int h = kh * gqa + (qi % gqa);
            ulong qbase = ulong(t) * ulong(stride_q) + ulong(h) * 256ul;
            *dst0 = half4(*reinterpret_cast<const device float4*>(q + qbase + ulong(d4 * 4)));
            *dst1 = half4(*reinterpret_cast<const device float4*>(q + qbase + 128ul + ulong(d4 * 4)));
        } else {
            *dst0 = half4(0.0h);
            *dst1 = half4(0.0h);
        }
    }
    if (tid < 32u) {
        int r = int(tid);
        sm_m[r] = -1e30f;
        sm_l[r] = 0.0f;
        sm_eo[r] = 1.0f;
        if (r < nt) {
            int t = (q0 + r) / gqa;
            sm_anc[r] = (p.has_anc != 0) ? d_tree_anc[t] : ~0ul;
        } else {
            sm_anc[r] = 0ul;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    tensor<threadgroup half, dextents<int, 2>, tensor_inline> tQ0(sm_q0, dextents<int, 2>(128, 32));
    tensor<threadgroup half, dextents<int, 2>, tensor_inline> tQ1(sm_q1, dextents<int, 2>(128, 32));
    tensor<threadgroup half, dextents<int, 2>, tensor_inline> tKV(sm_sp.tail.kv, dextents<int, 2>(128, 32));
    tensor<threadgroup float, dextents<int, 2>, tensor_inline> tS32(sm_sp.tail.s, dextents<int, 2>(32, 32));
    tensor<threadgroup half, dextents<int, 2>, tensor_inline> tP32(reinterpret_cast<threadgroup half*>(sm_sp.tail.s), dextents<int, 2>(32, 32));
    tensor<threadgroup float, dextents<int, 2>, tensor_inline> tS64(sm_sp.s64, dextents<int, 2>(64, 32));
    tensor<threadgroup half, dextents<int, 2>, tensor_inline> tP64(sm_sp.p64, dextents<int, 2>(64, 32));

    constexpr auto desc_qk64_m = matmul2d_descriptor(32, 64, 128, false, true, false, matmul2d_descriptor::mode::multiply);
    constexpr auto desc_qk64_a = matmul2d_descriptor(32, 64, 128, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    constexpr auto desc_pv64 = matmul2d_descriptor(32, 128, 64, false, false, false, matmul2d_descriptor::mode::multiply_accumulate);
    constexpr auto desc_qk_m = matmul2d_descriptor(32, 32, 128, false, true, false, matmul2d_descriptor::mode::multiply);
    constexpr auto desc_qk_a = matmul2d_descriptor(32, 32, 128, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    constexpr auto desc_pv = matmul2d_descriptor(32, 128, 32, false, false, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc_qk64_m, execution_simdgroups<4>> op_qk64_m;
    matmul2d<desc_qk64_a, execution_simdgroups<4>> op_qk64_a;
    matmul2d<desc_pv64, execution_simdgroups<4>> op_pv64;
    matmul2d<desc_qk_m, execution_simdgroups<4>> op_qk_m;
    matmul2d<desc_qk_a, execution_simdgroups<4>> op_qk_a;
    matmul2d<desc_pv, execution_simdgroups<4>> op_pv;

    auto acc_o0 = op_pv.template get_destination_cooperative_tensor<nax_unqual_t<decltype(tP32)>, nax_unqual_t<decltype(tKV)>, float>();
    auto acc_o1 = op_pv.template get_destination_cooperative_tensor<nax_unqual_t<decltype(tP32)>, nax_unqual_t<decltype(tKV)>, float>();
    for (ushort e = 0; e < acc_o0.get_capacity(); ++e) { acc_o0[e] = 0.0f; acc_o1[e] = 0.0f; }

    int rbase = int(sg) * 8;
    int k0 = k_start;
    while (k0 < k_end) {
        int rem = k_end - k0;
        if (rem >= 64) {
            ulong kv_base = ulong(k0) * ulong(stride_kv) + ulong(kh) * 256ul;
            tensor<device half, dextents<int, 2>, tensor_inline> dK0(kc + kv_base, dextents<int, 2>(128, 64), array<int, 2>{1, stride_kv});
            tensor<device half, dextents<int, 2>, tensor_inline> dK1(kc + kv_base + 128ul, dextents<int, 2>(128, 64), array<int, 2>{1, stride_kv});
            auto acc_s = op_qk64_m.template get_destination_cooperative_tensor<nax_unqual_t<decltype(tQ0)>, nax_unqual_t<decltype(dK0)>, float>();
            op_qk64_m.run(tQ0, dK0, acc_s);
            op_qk64_a.run(tQ1, dK1, acc_s);
            acc_s.store(tS64);
            threadgroup_barrier(mem_flags::mem_threadgroup);

            half p_reg0[8], p_reg1[8];
            bool local_rescale = false;
            int c0 = int(lane);
            int c1 = c0 + 32;
            bool full_valid = (nt == 32 && (k0 + 63) < p.pos0 && p.softcap <= 0.0f);
            if (full_valid) {
                for (int r = 0; r < 8; ++r) {
                    int row = rbase + r;
                    float sc0 = sm_sp.s64[row * 64 + c0] * scale_l2;
                    float sc1 = sm_sp.s64[row * 64 + c1] * scale_l2;
                    float mt = simd_max(fmax(sc0, sc1));
                    float m_old = sm_m[row];
                    float m_new = fmax(m_old, mt);
                    float eo = (m_old > -1e29f) ? ((m_new > m_old) ? exp2(m_old - m_new) : 1.0f) : 0.0f;
                    if (eo != 1.0f) local_rescale = true;
                    float pv0 = exp2(sc0 - m_new);
                    float pv1 = exp2(sc1 - m_new);
                    float lsum = simd_sum(pv0 + pv1);
                    p_reg0[r] = half(pv0);
                    p_reg1[r] = half(pv1);
                    if (lane == 0u) { sm_eo[row] = eo; sm_m[row] = m_new; sm_l[row] = sm_l[row] * eo + lsum; }
                }
            } else {
                int ks0 = k0 + c0, ks1 = k0 + c1;
                for (int r = 0; r < 8; ++r) {
                    int row = rbase + r;
                    ulong anc = sm_anc[row];
                    bool v0 = (row < nt) && (ks0 < p.pos0 || ((anc >> uint(ks0 - p.pos0)) & 1ul) != 0ul);
                    bool v1 = (row < nt) && (ks1 < p.pos0 || ((anc >> uint(ks1 - p.pos0)) & 1ul) != 0ul);
                    float sc0 = -1e30f, sc1 = -1e30f;
                    if (v0) { sc0 = sm_sp.s64[row * 64 + c0] * scale; if (p.softcap > 0.0f) sc0 = p.softcap * tanh(sc0 / p.softcap); sc0 *= kLog2E; }
                    if (v1) { sc1 = sm_sp.s64[row * 64 + c1] * scale; if (p.softcap > 0.0f) sc1 = p.softcap * tanh(sc1 / p.softcap); sc1 *= kLog2E; }
                    float mt = simd_max(fmax(sc0, sc1));
                    float m_old = sm_m[row];
                    float m_new = fmax(m_old, mt);
                    float eo = (m_old > -1e29f) ? ((m_new > m_old) ? exp2(m_old - m_new) : 1.0f) : 0.0f;
                    if (eo != 1.0f) local_rescale = true;
                    float pv0 = (v0 && m_new > -1e29f) ? exp2(sc0 - m_new) : 0.0f;
                    float pv1 = (v1 && m_new > -1e29f) ? exp2(sc1 - m_new) : 0.0f;
                    float lsum = simd_sum(pv0 + pv1);
                    p_reg0[r] = half(pv0);
                    p_reg1[r] = half(pv1);
                    if (lane == 0u) { sm_eo[row] = eo; sm_m[row] = m_new; sm_l[row] = sm_l[row] * eo + lsum; }
                }
            }
            if (lane == 0u) sm_any[sg] = local_rescale ? 1 : 0;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            for (int r = 0; r < 8; ++r) {
                sm_sp.p64[(rbase + r) * 64 + c0] = p_reg0[r];
                sm_sp.p64[(rbase + r) * 64 + c1] = p_reg1[r];
            }
            if ((sm_any[0] | sm_any[1] | sm_any[2] | sm_any[3]) != 0) {
                for (ushort e = 0; e < acc_o0.get_capacity(); ++e) {
                    if (!acc_o0.is_valid_element(e)) continue;
                    float eo = sm_eo[int(acc_o0.get_multidimensional_index(e)[1])];
                    acc_o0[e] *= eo;
                    acc_o1[e] *= eo;
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            tensor<device half, dextents<int, 2>, tensor_inline> dV0(vc + kv_base, dextents<int, 2>(128, 64), array<int, 2>{1, stride_kv});
            tensor<device half, dextents<int, 2>, tensor_inline> dV1(vc + kv_base + 128ul, dextents<int, 2>(128, 64), array<int, 2>{1, stride_kv});
            op_pv64.run(tP64, dV0, acc_o0);
            op_pv64.run(tP64, dV1, acc_o1);
            threadgroup_barrier(mem_flags::mem_threadgroup);
            k0 += 64;
            continue;
        }
        int klim = min(32, rem);
        for (int idx4 = int(tid); idx4 < 32 * 32; idx4 += 128) {
            int r = idx4 >> 5, d4 = idx4 & 31;
            threadgroup half4* dk = reinterpret_cast<threadgroup half4*>(sm_sp.tail.kv + r * 128 + d4 * 4);
            if (r < klim) *dk = *reinterpret_cast<const device half4*>(kc + ulong(k0 + r) * ulong(stride_kv) + ulong(kh) * 256ul + ulong(d4 * 4));
            else *dk = half4(0.0h);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        auto acc_s = op_qk_m.template get_destination_cooperative_tensor<nax_unqual_t<decltype(tQ0)>, nax_unqual_t<decltype(tKV)>, float>();
        op_qk_m.run(tQ0, tKV, acc_s);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (int idx4 = int(tid); idx4 < 32 * 32; idx4 += 128) {
            int r = idx4 >> 5, d4 = idx4 & 31;
            threadgroup half4* dk = reinterpret_cast<threadgroup half4*>(sm_sp.tail.kv + r * 128 + d4 * 4);
            if (r < klim) *dk = *reinterpret_cast<const device half4*>(kc + ulong(k0 + r) * ulong(stride_kv) + ulong(kh) * 256ul + 128ul + ulong(d4 * 4));
            else *dk = half4(0.0h);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        op_qk_a.run(tQ1, tKV, acc_s);
        acc_s.store(tS32);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        half p_reg[8];
        bool local_rescale = false;
        int ks = k0 + int(lane);
        bool k_ok = (int(lane) < klim);
        for (int r = 0; r < 8; ++r) {
            int row = rbase + r;
            ulong anc = sm_anc[row];
            bool valid = (row < nt) && k_ok && (ks < p.pos0 || ((anc >> uint(ks - p.pos0)) & 1ul) != 0ul);
            float sc = -1e30f;
            if (valid) { sc = sm_sp.tail.s[row * 32 + int(lane)] * scale; if (p.softcap > 0.0f) sc = p.softcap * tanh(sc / p.softcap); sc *= kLog2E; }
            float mt = simd_max(sc);
            float m_old = sm_m[row];
            float m_new = fmax(m_old, mt);
            float eo = (m_old > -1e29f) ? ((m_new > m_old) ? exp2(m_old - m_new) : 1.0f) : 0.0f;
            if (eo != 1.0f) local_rescale = true;
            float pv = (valid && m_new > -1e29f) ? exp2(sc - m_new) : 0.0f;
            float lsum = simd_sum(pv);
            p_reg[r] = half(pv);
            if (lane == 0u) { sm_eo[row] = eo; sm_m[row] = m_new; sm_l[row] = sm_l[row] * eo + lsum; }
        }
        if (lane == 0u) sm_any[sg] = local_rescale ? 1 : 0;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        threadgroup half* sm_p32 = reinterpret_cast<threadgroup half*>(sm_sp.tail.s);
        for (int r = 0; r < 8; ++r) sm_p32[(rbase + r) * 32 + int(lane)] = p_reg[r];
        if ((sm_any[0] | sm_any[1] | sm_any[2] | sm_any[3]) != 0) {
            for (ushort e = 0; e < acc_o0.get_capacity(); ++e) {
                if (!acc_o0.is_valid_element(e)) continue;
                float eo = sm_eo[int(acc_o0.get_multidimensional_index(e)[1])];
                acc_o0[e] *= eo;
                acc_o1[e] *= eo;
            }
        }
        for (int idx4 = int(tid); idx4 < 32 * 32; idx4 += 128) {
            int r = idx4 >> 5, d4 = idx4 & 31;
            threadgroup half4* dv = reinterpret_cast<threadgroup half4*>(sm_sp.tail.kv + r * 128 + d4 * 4);
            if (r < klim) *dv = *reinterpret_cast<const device half4*>(vc + ulong(k0 + r) * ulong(stride_kv) + ulong(kh) * 256ul + ulong(d4 * 4));
            else *dv = half4(0.0h);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        op_pv.run(tP32, tKV, acc_o0);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (int idx4 = int(tid); idx4 < 32 * 32; idx4 += 128) {
            int r = idx4 >> 5, d4 = idx4 & 31;
            threadgroup half4* dv = reinterpret_cast<threadgroup half4*>(sm_sp.tail.kv + r * 128 + d4 * 4);
            if (r < klim) *dv = *reinterpret_cast<const device half4*>(vc + ulong(k0 + r) * ulong(stride_kv) + ulong(kh) * 256ul + 128ul + ulong(d4 * 4));
            else *dv = half4(0.0h);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        op_pv.run(tP32, tKV, acc_o1);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        k0 += 32;
    }

    if (int(tid) < nt) {
        int row = int(tid);
        int qi = q0 + row;
        int t = qi / gqa;
        int h = kh * gqa + (qi % gqa);
        ulong sidx = (ulong(t) * ulong(p.n_head) + ulong(h)) * ulong(p.n_splits) + ulong(sp);
        sk_m[sidx] = sm_m[row];
        sk_l[sidx] = sm_l[row];
    }
    for (ushort e = 0; e < acc_o0.get_capacity(); ++e) {
        if (!acc_o0.is_valid_element(e)) continue;
        auto idx = acc_o0.get_multidimensional_index(e);
        int col = int(idx[0]);
        int row = int(idx[1]);
        if (row < nt) {
            int qi = q0 + row;
            int t = qi / gqa;
            int h = kh * gqa + (qi % gqa);
            ulong sidx = (ulong(t) * ulong(p.n_head) + ulong(h)) * ulong(p.n_splits) + ulong(sp);
            device float* op = sk_o + sidx * 256ul;
            op[ulong(col)] = float(acc_o0[e]);
            op[128ul + ulong(col)] = float(acc_o1[e]);
        }
    }
}

kernel void mtl_nax_llm_gqa_tree_d128_splitk(
    const device float* q [[buffer(0)]],
    device half* kc [[buffer(1)]],
    device half* vc [[buffer(2)]],
    const device ulong* d_tree_anc [[buffer(3)]],
    device float* sk_m [[buffer(4)]],
    device float* sk_l [[buffer(5)]],
    device float* sk_o [[buffer(6)]],
    constant NaxUbtGqaTreeSplitParams& p [[buffer(7)]],
    uint3 gid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]]
) {
    int kh = int(gid.x);
    int sp = int(gid.z);
    int gqa = p.n_head / p.n_head_kv;
    int total_q = gqa * p.b_cnt;
    int q0 = int(gid.y) * 32;
    if (kh >= p.n_head_kv || q0 >= total_q || sp >= p.n_splits) return;
    int nt = min(32, total_q - q0);
    float scale = rsqrt(128.0f);
    constexpr float kLog2E = 1.4426950408889634f;
    float scale_l2 = scale * kLog2E;
    int stride_q = p.n_head * 128;
    int stride_kv = p.n_head_kv * 128;

    int end_all = p.pos0 + p.b_cnt;
    int start_all = (p.swa_window > 0 && end_all > p.swa_window) ? (end_all - p.swa_window) : 0;
    int span = end_all - start_all;
    int chunk = (span + p.n_splits - 1) / p.n_splits;
    int k_start = start_all + sp * chunk;
    int k_end = min(end_all, k_start + chunk);

    threadgroup half sm_q[32 * 128];
    threadgroup LlmNaxSP256 sm_sp;
    threadgroup ulong sm_anc[32];
    threadgroup float sm_m[32];
    threadgroup float sm_l[32];
    threadgroup float sm_eo[32];
    threadgroup int sm_any[4];

    for (int idx4 = int(tid); idx4 < 32 * 32; idx4 += 128) {
        int r = idx4 >> 5;
        int d4 = idx4 & 31;
        threadgroup half4* dst = reinterpret_cast<threadgroup half4*>(sm_q + r * 128 + d4 * 4);
        if (r < nt) {
            int qi = q0 + r;
            int t = qi / gqa;
            int h = kh * gqa + (qi % gqa);
            ulong qbase = ulong(t) * ulong(stride_q) + ulong(h) * 128ul;
            *dst = half4(clamp(*reinterpret_cast<const device float4*>(q + qbase + ulong(d4 * 4)), -65500.0f, 65500.0f));
        } else {
            *dst = half4(0.0h);
        }
    }
    if (tid < 32u) {
        int r = int(tid);
        sm_m[r] = -1e30f;
        sm_l[r] = 0.0f;
        sm_eo[r] = 1.0f;
        if (r < nt) {
            int t = (q0 + r) / gqa;
            sm_anc[r] = (p.has_anc != 0) ? d_tree_anc[t] : ~0ul;
        } else {
            sm_anc[r] = 0ul;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    tensor<threadgroup half, dextents<int, 2>, tensor_inline> tQ(sm_q, dextents<int, 2>(128, 32));
    tensor<threadgroup half, dextents<int, 2>, tensor_inline> tKV(sm_sp.tail.kv, dextents<int, 2>(128, 32));
    tensor<threadgroup float, dextents<int, 2>, tensor_inline> tS32(sm_sp.tail.s, dextents<int, 2>(32, 32));
    tensor<threadgroup half, dextents<int, 2>, tensor_inline> tP32(reinterpret_cast<threadgroup half*>(sm_sp.tail.s), dextents<int, 2>(32, 32));
    tensor<threadgroup float, dextents<int, 2>, tensor_inline> tS64(sm_sp.s64, dextents<int, 2>(64, 32));
    tensor<threadgroup half, dextents<int, 2>, tensor_inline> tP64(sm_sp.p64, dextents<int, 2>(64, 32));

    constexpr auto desc_qk64 = matmul2d_descriptor(32, 64, 128, false, true, false, matmul2d_descriptor::mode::multiply);
    constexpr auto desc_pv64 = matmul2d_descriptor(32, 128, 64, false, false, false, matmul2d_descriptor::mode::multiply_accumulate);
    constexpr auto desc_qk = matmul2d_descriptor(32, 32, 128, false, true, false, matmul2d_descriptor::mode::multiply);
    constexpr auto desc_pv = matmul2d_descriptor(32, 128, 32, false, false, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc_qk64, execution_simdgroups<4>> op_qk64;
    matmul2d<desc_pv64, execution_simdgroups<4>> op_pv64;
    matmul2d<desc_qk, execution_simdgroups<4>> op_qk;
    matmul2d<desc_pv, execution_simdgroups<4>> op_pv;

    auto acc_o = op_pv.template get_destination_cooperative_tensor<nax_unqual_t<decltype(tP32)>, nax_unqual_t<decltype(tKV)>, float>();
    for (ushort e = 0; e < acc_o.get_capacity(); ++e) acc_o[e] = 0.0f;

    int rbase = int(sg) * 8;
    int k0 = k_start;
    while (k0 < k_end) {
        int rem = k_end - k0;
        if (rem >= 64) {
            ulong kv_base = ulong(k0) * ulong(stride_kv) + ulong(kh) * 128ul;
            tensor<device half, dextents<int, 2>, tensor_inline> dK(kc + kv_base, dextents<int, 2>(128, 64), array<int, 2>{1, stride_kv});
            auto acc_s = op_qk64.template get_destination_cooperative_tensor<nax_unqual_t<decltype(tQ)>, nax_unqual_t<decltype(dK)>, float>();
            op_qk64.run(tQ, dK, acc_s);
            acc_s.store(tS64);
            threadgroup_barrier(mem_flags::mem_threadgroup);

            half p_reg0[8], p_reg1[8];
            bool local_rescale = false;
            int c0 = int(lane);
            int c1 = c0 + 32;
            bool full_valid = (nt == 32 && (k0 + 63) < p.pos0 && p.softcap <= 0.0f);
            if (full_valid) {
                for (int r = 0; r < 8; ++r) {
                    int row = rbase + r;
                    float sc0 = sm_sp.s64[row * 64 + c0] * scale_l2;
                    float sc1 = sm_sp.s64[row * 64 + c1] * scale_l2;
                    float mt = simd_max(fmax(sc0, sc1));
                    float m_old = sm_m[row];
                    float m_new = fmax(m_old, mt);
                    float eo = (m_old > -1e29f) ? ((m_new > m_old) ? exp2(m_old - m_new) : 1.0f) : 0.0f;
                    if (eo != 1.0f) local_rescale = true;
                    float pv0 = exp2(sc0 - m_new);
                    float pv1 = exp2(sc1 - m_new);
                    float lsum = simd_sum(pv0 + pv1);
                    p_reg0[r] = half(pv0);
                    p_reg1[r] = half(pv1);
                    if (lane == 0u) { sm_eo[row] = eo; sm_m[row] = m_new; sm_l[row] = sm_l[row] * eo + lsum; }
                }
            } else {
                int ks0 = k0 + c0, ks1 = k0 + c1;
                for (int r = 0; r < 8; ++r) {
                    int row = rbase + r;
                    ulong anc = sm_anc[row];
                    bool v0 = (row < nt) && (ks0 < p.pos0 || ((anc >> uint(ks0 - p.pos0)) & 1ul) != 0ul);
                    bool v1 = (row < nt) && (ks1 < p.pos0 || ((anc >> uint(ks1 - p.pos0)) & 1ul) != 0ul);
                    float sc0 = -1e30f, sc1 = -1e30f;
                    if (v0) { sc0 = sm_sp.s64[row * 64 + c0] * scale; if (p.softcap > 0.0f) sc0 = p.softcap * tanh(sc0 / p.softcap); sc0 *= kLog2E; }
                    if (v1) { sc1 = sm_sp.s64[row * 64 + c1] * scale; if (p.softcap > 0.0f) sc1 = p.softcap * tanh(sc1 / p.softcap); sc1 *= kLog2E; }
                    float mt = simd_max(fmax(sc0, sc1));
                    float m_old = sm_m[row];
                    float m_new = fmax(m_old, mt);
                    float eo = (m_old > -1e29f) ? ((m_new > m_old) ? exp2(m_old - m_new) : 1.0f) : 0.0f;
                    if (eo != 1.0f) local_rescale = true;
                    float pv0 = (v0 && m_new > -1e29f) ? exp2(sc0 - m_new) : 0.0f;
                    float pv1 = (v1 && m_new > -1e29f) ? exp2(sc1 - m_new) : 0.0f;
                    float lsum = simd_sum(pv0 + pv1);
                    p_reg0[r] = half(pv0);
                    p_reg1[r] = half(pv1);
                    if (lane == 0u) { sm_eo[row] = eo; sm_m[row] = m_new; sm_l[row] = sm_l[row] * eo + lsum; }
                }
            }
            if (lane == 0u) sm_any[sg] = local_rescale ? 1 : 0;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            for (int r = 0; r < 8; ++r) {
                sm_sp.p64[(rbase + r) * 64 + c0] = p_reg0[r];
                sm_sp.p64[(rbase + r) * 64 + c1] = p_reg1[r];
            }
            if ((sm_any[0] | sm_any[1] | sm_any[2] | sm_any[3]) != 0) {
                for (ushort e = 0; e < acc_o.get_capacity(); ++e) {
                    if (!acc_o.is_valid_element(e)) continue;
                    acc_o[e] *= sm_eo[int(acc_o.get_multidimensional_index(e)[1])];
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            tensor<device half, dextents<int, 2>, tensor_inline> dV(vc + kv_base, dextents<int, 2>(128, 64), array<int, 2>{1, stride_kv});
            op_pv64.run(tP64, dV, acc_o);
            threadgroup_barrier(mem_flags::mem_threadgroup);
            k0 += 64;
            continue;
        }
        int klim = min(32, rem);
        for (int idx4 = int(tid); idx4 < 32 * 32; idx4 += 128) {
            int r = idx4 >> 5, d4 = idx4 & 31;
            threadgroup half4* dk = reinterpret_cast<threadgroup half4*>(sm_sp.tail.kv + r * 128 + d4 * 4);
            if (r < klim) *dk = *reinterpret_cast<const device half4*>(kc + ulong(k0 + r) * ulong(stride_kv) + ulong(kh) * 128ul + ulong(d4 * 4));
            else *dk = half4(0.0h);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        auto acc_s = op_qk.template get_destination_cooperative_tensor<nax_unqual_t<decltype(tQ)>, nax_unqual_t<decltype(tKV)>, float>();
        op_qk.run(tQ, tKV, acc_s);
        acc_s.store(tS32);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        half p_reg[8];
        bool local_rescale = false;
        int ks = k0 + int(lane);
        bool k_ok = (int(lane) < klim);
        for (int r = 0; r < 8; ++r) {
            int row = rbase + r;
            ulong anc = sm_anc[row];
            bool valid = (row < nt) && k_ok && (ks < p.pos0 || ((anc >> uint(ks - p.pos0)) & 1ul) != 0ul);
            float sc = -1e30f;
            if (valid) { sc = sm_sp.tail.s[row * 32 + int(lane)] * scale; if (p.softcap > 0.0f) sc = p.softcap * tanh(sc / p.softcap); sc *= kLog2E; }
            float mt = simd_max(sc);
            float m_old = sm_m[row];
            float m_new = fmax(m_old, mt);
            float eo = (m_old > -1e29f) ? ((m_new > m_old) ? exp2(m_old - m_new) : 1.0f) : 0.0f;
            if (eo != 1.0f) local_rescale = true;
            float pv = (valid && m_new > -1e29f) ? exp2(sc - m_new) : 0.0f;
            float lsum = simd_sum(pv);
            p_reg[r] = half(pv);
            if (lane == 0u) { sm_eo[row] = eo; sm_m[row] = m_new; sm_l[row] = sm_l[row] * eo + lsum; }
        }
        if (lane == 0u) sm_any[sg] = local_rescale ? 1 : 0;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        threadgroup half* sm_p32 = reinterpret_cast<threadgroup half*>(sm_sp.tail.s);
        for (int r = 0; r < 8; ++r) sm_p32[(rbase + r) * 32 + int(lane)] = p_reg[r];
        if ((sm_any[0] | sm_any[1] | sm_any[2] | sm_any[3]) != 0) {
            for (ushort e = 0; e < acc_o.get_capacity(); ++e) {
                if (!acc_o.is_valid_element(e)) continue;
                acc_o[e] *= sm_eo[int(acc_o.get_multidimensional_index(e)[1])];
            }
        }
        for (int idx4 = int(tid); idx4 < 32 * 32; idx4 += 128) {
            int r = idx4 >> 5, d4 = idx4 & 31;
            threadgroup half4* dv = reinterpret_cast<threadgroup half4*>(sm_sp.tail.kv + r * 128 + d4 * 4);
            if (r < klim) *dv = *reinterpret_cast<const device half4*>(vc + ulong(k0 + r) * ulong(stride_kv) + ulong(kh) * 128ul + ulong(d4 * 4));
            else *dv = half4(0.0h);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        op_pv.run(tP32, tKV, acc_o);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        k0 += 32;
    }

    if (int(tid) < nt) {
        int row = int(tid);
        int qi = q0 + row;
        int t = qi / gqa;
        int h = kh * gqa + (qi % gqa);
        ulong sidx = (ulong(t) * ulong(p.n_head) + ulong(h)) * ulong(p.n_splits) + ulong(sp);
        sk_m[sidx] = sm_m[row];
        sk_l[sidx] = sm_l[row];
    }
    for (ushort e = 0; e < acc_o.get_capacity(); ++e) {
        if (!acc_o.is_valid_element(e)) continue;
        auto idx = acc_o.get_multidimensional_index(e);
        int col = int(idx[0]);
        int row = int(idx[1]);
        if (row < nt) {
            int qi = q0 + row;
            int t = qi / gqa;
            int h = kh * gqa + (qi % gqa);
            ulong sidx = (ulong(t) * ulong(p.n_head) + ulong(h)) * ulong(p.n_splits) + ulong(sp);
            sk_o[sidx * 128ul + ulong(col)] = float(acc_o[e]);
        }
    }
}

kernel void mtl_nax_llm_gqa_tree_d128(
    const device float* q [[buffer(0)]],
    device half* kc [[buffer(1)]],
    device half* vc [[buffer(2)]],
    const device ulong* d_tree_anc [[buffer(3)]],
    device float* out [[buffer(4)]],
    constant NaxUbtGqaTreeSplitParams& p [[buffer(5)]],
    uint2 gid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]]
) {
    int kh = int(gid.x);
    int gqa = p.n_head / p.n_head_kv;
    int total_q = gqa * p.b_cnt;
    int q0 = int(gid.y) * 32;
    if (kh >= p.n_head_kv || q0 >= total_q) return;
    int nt = min(32, total_q - q0);
    float scale = rsqrt(128.0f);
    constexpr float kLog2E = 1.4426950408889634f;
    float scale_l2 = scale * kLog2E;
    int stride_q = p.n_head * 128;
    int stride_kv = p.n_head_kv * 128;

    int k_end = p.pos0 + p.b_cnt;
    int k_start = (p.swa_window > 0 && k_end > p.swa_window) ? (k_end - p.swa_window) : 0;

    threadgroup half sm_q[32 * 128];
    threadgroup LlmNaxSP256 sm_sp;
    threadgroup ulong sm_anc[32];
    threadgroup float sm_m[32];
    threadgroup float sm_l[32];
    threadgroup float sm_eo[32];
    threadgroup int sm_any[4];

    for (int idx4 = int(tid); idx4 < 32 * 32; idx4 += 128) {
        int r = idx4 >> 5;
        int d4 = idx4 & 31;
        threadgroup half4* dst = reinterpret_cast<threadgroup half4*>(sm_q + r * 128 + d4 * 4);
        if (r < nt) {
            int qi = q0 + r;
            int t = qi / gqa;
            int h = kh * gqa + (qi % gqa);
            ulong qbase = ulong(t) * ulong(stride_q) + ulong(h) * 128ul;
            *dst = half4(clamp(*reinterpret_cast<const device float4*>(q + qbase + ulong(d4 * 4)), -65500.0f, 65500.0f));
        } else {
            *dst = half4(0.0h);
        }
    }
    if (tid < 32u) {
        int r = int(tid);
        sm_m[r] = -1e30f;
        sm_l[r] = 0.0f;
        sm_eo[r] = 1.0f;
        if (r < nt) {
            int t = (q0 + r) / gqa;
            sm_anc[r] = (p.has_anc != 0) ? d_tree_anc[t] : ~0ul;
        } else {
            sm_anc[r] = 0ul;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    tensor<threadgroup half, dextents<int, 2>, tensor_inline> tQ(sm_q, dextents<int, 2>(128, 32));
    tensor<threadgroup half, dextents<int, 2>, tensor_inline> tKV(sm_sp.tail.kv, dextents<int, 2>(128, 32));
    tensor<threadgroup float, dextents<int, 2>, tensor_inline> tS32(sm_sp.tail.s, dextents<int, 2>(32, 32));
    tensor<threadgroup half, dextents<int, 2>, tensor_inline> tP32(reinterpret_cast<threadgroup half*>(sm_sp.tail.s), dextents<int, 2>(32, 32));
    tensor<threadgroup float, dextents<int, 2>, tensor_inline> tS64(sm_sp.s64, dextents<int, 2>(64, 32));
    tensor<threadgroup half, dextents<int, 2>, tensor_inline> tP64(sm_sp.p64, dextents<int, 2>(64, 32));

    constexpr auto desc_qk64 = matmul2d_descriptor(32, 64, 128, false, true, false, matmul2d_descriptor::mode::multiply);
    constexpr auto desc_pv64 = matmul2d_descriptor(32, 128, 64, false, false, false, matmul2d_descriptor::mode::multiply_accumulate);
    constexpr auto desc_qk = matmul2d_descriptor(32, 32, 128, false, true, false, matmul2d_descriptor::mode::multiply);
    constexpr auto desc_pv = matmul2d_descriptor(32, 128, 32, false, false, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc_qk64, execution_simdgroups<4>> op_qk64;
    matmul2d<desc_pv64, execution_simdgroups<4>> op_pv64;
    matmul2d<desc_qk, execution_simdgroups<4>> op_qk;
    matmul2d<desc_pv, execution_simdgroups<4>> op_pv;

    auto acc_o = op_pv.template get_destination_cooperative_tensor<nax_unqual_t<decltype(tP32)>, nax_unqual_t<decltype(tKV)>, float>();
    for (ushort e = 0; e < acc_o.get_capacity(); ++e) acc_o[e] = 0.0f;

    int rbase = int(sg) * 8;
    int k0 = k_start;
    while (k0 < k_end) {
        int rem = k_end - k0;
        if (rem >= 64) {
            ulong kv_base = ulong(k0) * ulong(stride_kv) + ulong(kh) * 128ul;
            tensor<device half, dextents<int, 2>, tensor_inline> dK(kc + kv_base, dextents<int, 2>(128, 64), array<int, 2>{1, stride_kv});
            auto acc_s = op_qk64.template get_destination_cooperative_tensor<nax_unqual_t<decltype(tQ)>, nax_unqual_t<decltype(dK)>, float>();
            op_qk64.run(tQ, dK, acc_s);
            acc_s.store(tS64);
            threadgroup_barrier(mem_flags::mem_threadgroup);

            half p_reg0[8], p_reg1[8];
            bool local_rescale = false;
            int c0 = int(lane);
            int c1 = c0 + 32;
            bool full_valid = (nt == 32 && (k0 + 63) < p.pos0 && p.softcap <= 0.0f);
            if (full_valid) {
                for (int r = 0; r < 8; ++r) {
                    int row = rbase + r;
                    float sc0 = sm_sp.s64[row * 64 + c0] * scale_l2;
                    float sc1 = sm_sp.s64[row * 64 + c1] * scale_l2;
                    float mt = simd_max(fmax(sc0, sc1));
                    float m_old = sm_m[row];
                    float m_new = fmax(m_old, mt);
                    float eo = (m_old > -1e29f) ? ((m_new > m_old) ? exp2(m_old - m_new) : 1.0f) : 0.0f;
                    if (eo != 1.0f) local_rescale = true;
                    float pv0 = exp2(sc0 - m_new);
                    float pv1 = exp2(sc1 - m_new);
                    float lsum = simd_sum(pv0 + pv1);
                    p_reg0[r] = half(pv0);
                    p_reg1[r] = half(pv1);
                    if (lane == 0u) { sm_eo[row] = eo; sm_m[row] = m_new; sm_l[row] = sm_l[row] * eo + lsum; }
                }
            } else {
                int ks0 = k0 + c0, ks1 = k0 + c1;
                for (int r = 0; r < 8; ++r) {
                    int row = rbase + r;
                    ulong anc = sm_anc[row];
                    bool v0 = (row < nt) && (ks0 < p.pos0 || ((anc >> uint(ks0 - p.pos0)) & 1ul) != 0ul);
                    bool v1 = (row < nt) && (ks1 < p.pos0 || ((anc >> uint(ks1 - p.pos0)) & 1ul) != 0ul);
                    float sc0 = -1e30f, sc1 = -1e30f;
                    if (v0) { sc0 = sm_sp.s64[row * 64 + c0] * scale; if (p.softcap > 0.0f) sc0 = p.softcap * tanh(sc0 / p.softcap); sc0 *= kLog2E; }
                    if (v1) { sc1 = sm_sp.s64[row * 64 + c1] * scale; if (p.softcap > 0.0f) sc1 = p.softcap * tanh(sc1 / p.softcap); sc1 *= kLog2E; }
                    float mt = simd_max(fmax(sc0, sc1));
                    float m_old = sm_m[row];
                    float m_new = fmax(m_old, mt);
                    float eo = (m_old > -1e29f) ? ((m_new > m_old) ? exp2(m_old - m_new) : 1.0f) : 0.0f;
                    if (eo != 1.0f) local_rescale = true;
                    float pv0 = (v0 && m_new > -1e29f) ? exp2(sc0 - m_new) : 0.0f;
                    float pv1 = (v1 && m_new > -1e29f) ? exp2(sc1 - m_new) : 0.0f;
                    float lsum = simd_sum(pv0 + pv1);
                    p_reg0[r] = half(pv0);
                    p_reg1[r] = half(pv1);
                    if (lane == 0u) { sm_eo[row] = eo; sm_m[row] = m_new; sm_l[row] = sm_l[row] * eo + lsum; }
                }
            }
            if (lane == 0u) sm_any[sg] = local_rescale ? 1 : 0;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            for (int r = 0; r < 8; ++r) {
                sm_sp.p64[(rbase + r) * 64 + c0] = p_reg0[r];
                sm_sp.p64[(rbase + r) * 64 + c1] = p_reg1[r];
            }
            if ((sm_any[0] | sm_any[1] | sm_any[2] | sm_any[3]) != 0) {
                for (ushort e = 0; e < acc_o.get_capacity(); ++e) {
                    if (!acc_o.is_valid_element(e)) continue;
                    acc_o[e] *= sm_eo[int(acc_o.get_multidimensional_index(e)[1])];
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            tensor<device half, dextents<int, 2>, tensor_inline> dV(vc + kv_base, dextents<int, 2>(128, 64), array<int, 2>{1, stride_kv});
            op_pv64.run(tP64, dV, acc_o);
            threadgroup_barrier(mem_flags::mem_threadgroup);
            k0 += 64;
            continue;
        }
        int klim = min(32, rem);
        for (int idx4 = int(tid); idx4 < 32 * 32; idx4 += 128) {
            int r = idx4 >> 5, d4 = idx4 & 31;
            threadgroup half4* dk = reinterpret_cast<threadgroup half4*>(sm_sp.tail.kv + r * 128 + d4 * 4);
            if (r < klim) *dk = *reinterpret_cast<const device half4*>(kc + ulong(k0 + r) * ulong(stride_kv) + ulong(kh) * 128ul + ulong(d4 * 4));
            else *dk = half4(0.0h);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        auto acc_s = op_qk.template get_destination_cooperative_tensor<nax_unqual_t<decltype(tQ)>, nax_unqual_t<decltype(tKV)>, float>();
        op_qk.run(tQ, tKV, acc_s);
        acc_s.store(tS32);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        half p_reg[8];
        bool local_rescale = false;
        int ks = k0 + int(lane);
        bool k_ok = (int(lane) < klim);
        for (int r = 0; r < 8; ++r) {
            int row = rbase + r;
            ulong anc = sm_anc[row];
            bool valid = (row < nt) && k_ok && (ks < p.pos0 || ((anc >> uint(ks - p.pos0)) & 1ul) != 0ul);
            float sc = -1e30f;
            if (valid) { sc = sm_sp.tail.s[row * 32 + int(lane)] * scale; if (p.softcap > 0.0f) sc = p.softcap * tanh(sc / p.softcap); sc *= kLog2E; }
            float mt = simd_max(sc);
            float m_old = sm_m[row];
            float m_new = fmax(m_old, mt);
            float eo = (m_old > -1e29f) ? ((m_new > m_old) ? exp2(m_old - m_new) : 1.0f) : 0.0f;
            if (eo != 1.0f) local_rescale = true;
            float pv = (valid && m_new > -1e29f) ? exp2(sc - m_new) : 0.0f;
            float lsum = simd_sum(pv);
            p_reg[r] = half(pv);
            if (lane == 0u) { sm_eo[row] = eo; sm_m[row] = m_new; sm_l[row] = sm_l[row] * eo + lsum; }
        }
        if (lane == 0u) sm_any[sg] = local_rescale ? 1 : 0;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        threadgroup half* sm_p32 = reinterpret_cast<threadgroup half*>(sm_sp.tail.s);
        for (int r = 0; r < 8; ++r) sm_p32[(rbase + r) * 32 + int(lane)] = p_reg[r];
        if ((sm_any[0] | sm_any[1] | sm_any[2] | sm_any[3]) != 0) {
            for (ushort e = 0; e < acc_o.get_capacity(); ++e) {
                if (!acc_o.is_valid_element(e)) continue;
                acc_o[e] *= sm_eo[int(acc_o.get_multidimensional_index(e)[1])];
            }
        }
        for (int idx4 = int(tid); idx4 < 32 * 32; idx4 += 128) {
            int r = idx4 >> 5, d4 = idx4 & 31;
            threadgroup half4* dv = reinterpret_cast<threadgroup half4*>(sm_sp.tail.kv + r * 128 + d4 * 4);
            if (r < klim) *dv = *reinterpret_cast<const device half4*>(vc + ulong(k0 + r) * ulong(stride_kv) + ulong(kh) * 128ul + ulong(d4 * 4));
            else *dv = half4(0.0h);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        op_pv.run(tP32, tKV, acc_o);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        k0 += 32;
    }

    for (ushort e = 0; e < acc_o.get_capacity(); ++e) {
        if (!acc_o.is_valid_element(e)) continue;
        auto idx = acc_o.get_multidimensional_index(e);
        int col = int(idx[0]);
        int row = int(idx[1]);
        if (row < nt) {
            int qi = q0 + row;
            int t = qi / gqa;
            int h = kh * gqa + (qi % gqa);
            float inv_l = sm_l[row] > 0.0f ? (1.0f / sm_l[row]) : 0.0f;
            out[ulong(t) * ulong(stride_q) + ulong(h) * 128ul + ulong(col)] = float(acc_o[e]) * inv_l;
        }
    }
}
