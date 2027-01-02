kernel void mtl_nax_qkvrg_q4_tp_b1(
    const device uchar* wq [[buffer(0)]],
    const device uchar* wk [[buffer(1)]],
    const device uchar* wv [[buffer(2)]],
    const device uchar* wr [[buffer(3)]],
    const device uchar* wg [[buffer(4)]],
    const device q8_1_blk* Xq0 [[buffer(5)]],
    const device q8_1_blk* Xq1 [[buffer(6)]],
    const device q8_1_blk* Xq2 [[buffer(7)]],
    device float* Q [[buffer(8)]],
    device float* K [[buffer(9)]],
    device float* V [[buffer(10)]],
    device float* R [[buffer(11)]],
    device float* G [[buffer(12)]],
    const device ushort* wsink [[buffer(13)]],
    const device ushort* wkdyn [[buffer(14)]],
    const device ushort* wvdyn [[buffer(15)]],
    const device float* X0 [[buffer(16)]],
    const device float* X1 [[buffer(17)]],
    const device float* X2 [[buffer(18)]],
    device float* S [[buffer(19)]],
    device float* Kdyn [[buffer(20)]],
    device float* Vdyn [[buffer(21)]],
    constant QkvrgParams& p [[buffer(22)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    int o1 = p.q_dim;
    int o2 = o1 + p.kv_dim;
    int o3 = o2 + p.kv_dim;
    int o4 = o3 + p.r_dim;
    int o5 = o4 + p.q_dim;
    int q4_tgs = (o5 + 31) >> 5;
    uint wid = tid >> 5;
    uint lane = tid & 31u;

    if (int(tgid) >= q4_tgs) {
        int tail_tot = p.n_head + 2 * p.dyn_dim;
        int row = (int(tgid) - q4_tgs) * 4 + int(wid);
        if (row >= tail_tot) return;
        const device ushort* Wt;
        const device float* Xt;
        device float* Yt;
        int r_local;
        if (row < p.n_head) { Wt = wsink; Xt = X0; Yt = S; r_local = row; }
        else if (row < p.n_head + p.dyn_dim) { Wt = wkdyn; Xt = X1; Yt = Kdyn; r_local = row - p.n_head; }
        else { Wt = wvdyn; Xt = X2; Yt = Vdyn; r_local = row - p.n_head - p.dyn_dim; }
        const device ushort4* w4 = reinterpret_cast<const device ushort4*>(Wt + ulong(r_local) * ulong(p.k));
        const device float4* x4 = reinterpret_cast<const device float4*>(Xt);
        int k4 = p.k >> 2;
        float acc = 0.0f;
        for (int i = int(lane); i < k4; i += 32) {
            ushort4 wb = w4[i];
            float4 wf(
                as_type<float>(uint(wb.x) << 16),
                as_type<float>(uint(wb.y) << 16),
                as_type<float>(uint(wb.z) << 16),
                as_type<float>(uint(wb.w) << 16)
            );
            acc += dot(wf, x4[i]);
        }
        acc = simd_sum(acc);
        if (lane == 0u) Yt[r_local] = acc;
        return;
    }

    int gid0 = int(tgid) * 32;
    const device uchar* W;
    const device q8_1_blk* xq;
    device float* Y;
    int n0, n_out;
    if (gid0 < o1) { W = wq; xq = Xq0; Y = Q; n0 = gid0; n_out = p.q_dim; }
    else if (gid0 < o2) { W = wk; xq = Xq1; Y = K; n0 = gid0 - o1; n_out = p.kv_dim; }
    else if (gid0 < o3) { W = wv; xq = Xq2; Y = V; n0 = gid0 - o2; n_out = p.kv_dim; }
    else if (gid0 < o4) { W = wr; xq = Xq0; Y = R; n0 = gid0 - o3; n_out = p.r_dim; }
    else { W = wg; xq = Xq0; Y = G; n0 = gid0 - o4; n_out = p.q_dim; }

    int n_tile = n0 >> 5;
    int nblk = p.k >> 5;
    ulong tile_bytes = ulong(nblk) * 576ul;
    const device uchar* tbase = W + ulong(n_tile) * tile_bytes;
    int cx = int((lane & 1u) | ((lane >> 2u) & 2u));
    int cy = int(((lane >> 1u) & 3u) | ((lane >> 2u) & 4u));
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    int chunk = (nblk + 3) >> 2;
    int b0 = int(wid) * chunk;
    int b1 = min(nblk, b0 + chunk);
    for (int b = b0; b < b1; ++b) {
        const device uchar* bp = tbase + ulong(b) * 576ul;
        uint4 wv_u = reinterpret_cast<const device uint4*>(bp)[lane];
        half4 dw = reinterpret_cast<const device half4*>(bp + 512ul)[cy];
        const device q8_1_blk& xb = xq[b];
        half4 hqlo = half4(xb.q[cx]);
        half4 hqhi = half4(xb.q[4 + cx]);
        float xd = xb.d;
        half2 h2 = (hqlo.xy + hqlo.zw) + (hqhi.xy + hqhi.zw);
        half mq8 = half(-8.0h) * (h2.x + h2.y);
        uint w[4] = {wv_u.x, wv_u.y, wv_u.z, wv_u.w};
        float d[4] = {float(dw.x) * xd, float(dw.y) * xd, float(dw.z) * xd, float(dw.w) * xd};
        #pragma unroll
        for (int q = 0; q < 4; ++q) {
            half4 lo = half4(as_type<uchar4>(w[q] & 0x0f0f0f0fu));
            half4 hi = half4(as_type<uchar4>((w[q] >> 4) & 0x0f0f0f0fu));
            half4 prod = fma(lo, hqlo, hi * hqhi);
            half2 p2 = prod.xy + prod.zw;
            acc[q] = fma(d[q], float((p2.x + p2.y) + mq8), acc[q]);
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
    if (tid < 32u && n0 + int(tid) < n_out) {
        Y[n0 + int(tid)] = sm[0][tid] + sm[1][tid] + sm[2][tid] + sm[3][tid];
    }
}

kernel void mtl_nax_qkvrg_q4_tp_f16_b16(
    const device uchar* wq [[buffer(0)]],
    const device uchar* wk [[buffer(1)]],
    const device uchar* wv [[buffer(2)]],
    const device uchar* wr [[buffer(3)]],
    const device uchar* wg [[buffer(4)]],
    device half* Xh0 [[buffer(5)]],
    device half* Xh1 [[buffer(6)]],
    device half* Xh2 [[buffer(7)]],
    device float* Q [[buffer(8)]],
    device float* K [[buffer(9)]],
    device float* V [[buffer(10)]],
    device float* R [[buffer(11)]],
    device float* G [[buffer(12)]],
    const device ushort* wsink [[buffer(13)]],
    const device ushort* wkdyn [[buffer(14)]],
    const device ushort* wvdyn [[buffer(15)]],
    const device float* X0 [[buffer(16)]],
    const device float* X1 [[buffer(17)]],
    const device float* X2 [[buffer(18)]],
    device float* S [[buffer(19)]],
    device float* Kdyn [[buffer(20)]],
    device float* Vdyn [[buffer(21)]],
    constant QkvrgParams& p [[buffer(22)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    ushort lane [[thread_index_in_simdgroup]],
    ushort sg [[simdgroup_index_in_threadgroup]]
) {
    int m_base = int(tgid.y) * 16;
    if (m_base >= p.B) return;
    int m_cnt = min(16, p.B - m_base);
    int o1 = p.q_dim;
    int o2 = o1 + p.kv_dim;
    int o3 = o2 + p.kv_dim;
    int o4 = o3 + p.r_dim;
    int o5 = o4 + p.q_dim;
    int q4_tgs = (o5 + 31) >> 5;
    if (int(tgid.x) >= q4_tgs) {
        int tail_row = int(tgid.x) - q4_tgs;
        int tail_tot = p.n_head + 2 * p.dyn_dim;
        if (tail_row >= tail_tot) return;
        const device ushort* Wt;
        const device half* Xht;
        device float* Yt;
        int r_local, n_out;
        if (tail_row < p.n_head) { Wt = wsink; Xht = Xh0; Yt = S; r_local = tail_row; n_out = p.n_head; }
        else if (tail_row < p.n_head + p.dyn_dim) { Wt = wkdyn; Xht = Xh1; Yt = Kdyn; r_local = tail_row - p.n_head; n_out = p.dyn_dim; }
        else { Wt = wvdyn; Xht = Xh2; Yt = Vdyn; r_local = tail_row - p.n_head - p.dyn_dim; n_out = p.dyn_dim; }
        int k4 = p.k >> 2;
        const device ushort4* w4 = reinterpret_cast<const device ushort4*>(Wt + ulong(r_local) * ulong(p.k));
        float acc[16];
        for (int m = 0; m < m_cnt; ++m) acc[m] = 0.0f;
        uint tid = uint(sg) * 32u + uint(lane);
        for (int j = int(tid); j < k4; j += 128) {
            ushort4 wu = w4[j];
            float4 wv(as_type<float>(uint(wu.x) << 16), as_type<float>(uint(wu.y) << 16), as_type<float>(uint(wu.z) << 16), as_type<float>(uint(wu.w) << 16));
            for (int m = 0; m < m_cnt; ++m) {
                const device half4* xm = reinterpret_cast<const device half4*>(Xht + ulong(m_base + m) * ulong(p.k));
                acc[m] += dot(wv, float4(xm[j]));
            }
        }
        threadgroup float sm_t[4][16];
        for (int m = 0; m < m_cnt; ++m) {
            float s = simd_sum(acc[m]);
            if (lane == 0u) sm_t[sg][m] = s;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg == 0 && int(lane) < m_cnt) {
            Yt[ulong(m_base + int(lane)) * ulong(n_out) + ulong(r_local)] = sm_t[0][lane] + sm_t[1][lane] + sm_t[2][lane] + sm_t[3][lane];
        }
        return;
    }
    int gid0 = int(tgid.x) * 32;
    if (gid0 >= o5) return;

    const device uchar* W;
    device half* Xh;
    device float* Y;
    int n0, n_out;
    if (gid0 < o1) { W = wq; Xh = Xh0; Y = Q; n0 = gid0; n_out = p.q_dim; }
    else if (gid0 < o2) { W = wk; Xh = Xh1; Y = K; n0 = gid0 - o1; n_out = p.kv_dim; }
    else if (gid0 < o3) { W = wv; Xh = Xh2; Y = V; n0 = gid0 - o2; n_out = p.kv_dim; }
    else if (gid0 < o4) { W = wr; Xh = Xh0; Y = R; n0 = gid0 - o3; n_out = p.r_dim; }
    else { W = wg; Xh = Xh0; Y = G; n0 = gid0 - o4; n_out = p.q_dim; }

    int n_tile = n0 >> 5;
    int nblk = p.k >> 5;
    ulong tile_bytes = ulong(nblk) * 576ul;
    const device uchar* tbase = W + ulong(n_tile) * tile_bytes;
    int cy = int(((lane >> 1u) & 3u) | ((lane >> 2u) & 4u));

    tensor<device half, dextents<int, 2>, tensor_inline> tA(Xh, dextents<int, 2>(p.k, p.B + 64));
    constexpr auto desc = matmul2d_descriptor(16, 32, 32, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroup> op;
    auto ct_b = op.template get_right_input_cooperative_tensor<half, half, float>();
    auto acc = op.template get_destination_cooperative_tensor<nax_unqual_t<decltype(tA)>, nax_unqual_t<decltype(ct_b)>, float>();
    for (ushort e = 0; e < acc.get_capacity(); ++e) acc[e] = 0.0f;

    int b = int(sg);
    if (b < nblk) {
        const device uchar* bp = tbase + ulong(b) * 576ul;
        uint4 wv_u = reinterpret_cast<const device uint4*>(bp)[lane];
        half4 dw = reinterpret_cast<const device half4*>(bp + 512ul)[cy];
        for (; b < nblk; b += 4) {
            uint w[4] = {wv_u.x, wv_u.y, wv_u.z, wv_u.w};
            half d[4] = {dw.x, dw.y, dw.z, dw.w};
            uint4 wv_next;
            half4 dw_next;
            if (b + 4 < nblk) {
                const device uchar* bp_next = tbase + ulong(b + 4) * 576ul;
                wv_next = reinterpret_cast<const device uint4*>(bp_next)[lane];
                dw_next = reinterpret_cast<const device half4*>(bp_next + 512ul)[cy];
            }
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
            auto sA = tA.slice(b * 32, m_base);
            op.run(sA, ct_b, acc);
            wv_u = wv_next;
            dw = dw_next;
        }
    }

    threadgroup float sm_p[4][16 * 32];
    tensor<threadgroup float, dextents<int, 2>, tensor_inline> tS(&sm_p[sg][0], dextents<int, 2>(32, 16));
    acc.store(tS);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (n0 + int(lane) < n_out) {
        for (int lm = int(sg); lm < m_cnt; lm += 4) {
            int off = lm * 32 + int(lane);
            Y[ulong(m_base + lm) * ulong(n_out) + ulong(n0 + int(lane))] = sm_p[0][off] + sm_p[1][off] + sm_p[2][off] + sm_p[3][off];
        }
    }
}

kernel void mtl_nax_wo_conv_res_q4_tp_b1(
    const device uchar* W [[buffer(0)]],
    const device q8_1_blk* xq [[buffer(1)]],
    const device float* conv_w [[buffer(2)]],
    device float* hist [[buffer(3)]],
    device float* snap [[buffer(4)]],
    const device float* add_src [[buffer(5)]],
    device float* block_dst [[buffer(6)]],
    device float* out [[buffer(7)]],
    constant WoConvResParams& p [[buffer(8)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    int n_tile = int(tgid);
    int row_base = n_tile * 32;
    if (row_base >= p.n_embd) return;
    int nblk = p.q_dim >> 5;
    ulong tile_bytes = ulong(nblk) * 576ul;
    const device uchar* tbase = W + ulong(n_tile) * tile_bytes;
    uint wid = tid >> 5;
    uint lane = tid & 31u;
    int cx = int((lane & 1u) | ((lane >> 2u) & 2u));
    int cy = int(((lane >> 1u) & 3u) | ((lane >> 2u) & 4u));
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    int chunk = (nblk + 7) >> 3;
    int b0 = int(wid) * chunk;
    int b1 = min(nblk, b0 + chunk);
    for (int b = b0; b < b1; ++b) {
        const device uchar* bp = tbase + ulong(b) * 576ul;
        uint4 wv = reinterpret_cast<const device uint4*>(bp)[lane];
        half4 dw = reinterpret_cast<const device half4*>(bp + 512ul)[cy];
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
            half4 prod = fma(half4(as_type<uchar4>(w[q] & 0x0f0f0f0fu)), hqlo, half4(as_type<uchar4>((w[q] >> 4) & 0x0f0f0f0fu)) * hqhi);
            half2 p2 = prod.xy + prod.zw;
            acc[q] = fma(d[q], float((p2.x + p2.y) + mq8), acc[q]);
        }
    }
    #pragma unroll
    for (int q = 0; q < 4; ++q) {
        acc[q] += simd_shuffle_xor(acc[q], 1u);
        acc[q] += simd_shuffle_xor(acc[q], 8u);
    }
    threadgroup float sm[8][32];
    if (cx == 0) {
        for (int q = 0; q < 4; ++q) sm[wid][cy + q * 8] = acc[q];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid < 32u) {
        int row = row_base + int(tid);
        if (row < p.n_embd) {
            float o = (sm[0][tid] + sm[1][tid]) + (sm[2][tid] + sm[3][tid])
                    + (sm[4][tid] + sm[5][tid]) + (sm[6][tid] + sm[7][tid]);
            device float* hc = hist + ulong(row) * 3ul;
            float h0 = hc[0], h1 = hc[1], h2 = hc[2];
            const device float* wc = conv_w + ulong(row) * 4ul;
            float co = (o + wc[0] * h0 + wc[1] * h1 + wc[2] * h2 + wc[3] * o) * rsqrt(5.0f);
            hc[0] = h1; hc[1] = h2; hc[2] = o;
            if (p.has_snap) {
                device float* sd = snap + ulong(row) * 3ul;
                sd[0] = h1; sd[1] = h2; sd[2] = o;
            }
            if (p.has_block_dst) {
                block_dst[row] = add_src[row];
                out[row] = co;
            } else {
                out[row] = add_src[row] + co;
            }
        }
    }
}

kernel void mtl_nax_wo_conv_res_q4_tp_f16_b16(
    const device uchar* W [[buffer(0)]],
    device half* Xh [[buffer(1)]],
    const device float* conv_w [[buffer(2)]],
    device float* hist [[buffer(3)]],
    device float* snap [[buffer(4)]],
    const device float* add_src [[buffer(5)]],
    device float* block_dst [[buffer(6)]],
    device float* out [[buffer(7)]],
    constant WoConvResParams& p [[buffer(8)]],
    uint tgid [[threadgroup_position_in_grid]],
    ushort lane [[thread_index_in_simdgroup]],
    ushort sg [[simdgroup_index_in_threadgroup]]
) {
    int n_tile = int(tgid);
    int n0 = n_tile * 32;
    if (n0 >= p.n_embd) return;
    int nblk = p.q_dim >> 5;
    ulong tile_bytes = ulong(nblk) * 576ul;
    const device uchar* tbase = W + ulong(n_tile) * tile_bytes;
    int cy = int(((lane >> 1u) & 3u) | ((lane >> 2u) & 4u));

    tensor<device half, dextents<int, 2>, tensor_inline> tA(Xh, dextents<int, 2>(p.q_dim, p.B + 64));
    constexpr auto desc = matmul2d_descriptor(16, 32, 32, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroup> op;
    auto ct_b = op.template get_right_input_cooperative_tensor<half, half, float>();
    auto acc = op.template get_destination_cooperative_tensor<nax_unqual_t<decltype(tA)>, nax_unqual_t<decltype(ct_b)>, float>();
    for (ushort e = 0; e < acc.get_capacity(); ++e) acc[e] = 0.0f;

    int b = int(sg);
    if (b < nblk) {
        const device uchar* bp = tbase + ulong(b) * 576ul;
        uint4 wv = reinterpret_cast<const device uint4*>(bp)[lane];
        half4 dw = reinterpret_cast<const device half4*>(bp + 512ul)[cy];
        for (; b < nblk; b += 4) {
            uint w[4] = {wv.x, wv.y, wv.z, wv.w};
            half d[4] = {dw.x, dw.y, dw.z, dw.w};
            uint4 wv_next;
            half4 dw_next;
            if (b + 4 < nblk) {
                const device uchar* bpn = tbase + ulong(b + 4) * 576ul;
                wv_next = reinterpret_cast<const device uint4*>(bpn)[lane];
                dw_next = reinterpret_cast<const device half4*>(bpn + 512ul)[cy];
            }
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
            auto sA = tA.slice(b * 32, 0);
            op.run(sA, ct_b, acc);
            wv = wv_next;
            dw = dw_next;
        }
    }

    threadgroup float sm_c[4][16 * 32];
    tensor<threadgroup float, dextents<int, 2>, tensor_inline> tS(&sm_c[sg][0], dextents<int, 2>(32, 16));
    acc.store(tS);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sg == 0) {
        int row = n0 + int(lane);
        if (row < p.n_embd) {
            device float* hc = hist + ulong(row) * 3ul;
            float h0 = hc[0], h1 = hc[1], h2 = hc[2];
            const device float* wc = conv_w + ulong(row) * 4ul;
            float w0 = wc[0], w1 = wc[1], w2 = wc[2], w3 = wc[3];
            float sc = rsqrt(5.0f);
            ulong e3 = ulong(p.n_embd) * 3ul;
            for (int t = 0; t < p.B; ++t) {
                int off_s = t * 32 + int(lane);
                float o = sm_c[0][off_s] + sm_c[1][off_s] + sm_c[2][off_s] + sm_c[3][off_s];
                float co = (o + w0 * h0 + w1 * h1 + w2 * h2 + w3 * o) * sc;
                h0 = h1; h1 = h2; h2 = o;
                if (p.has_snap) {
                    device float* sd = snap + ulong(t) * e3 + ulong(row) * 3ul;
                    sd[0] = h0; sd[1] = h1; sd[2] = h2;
                }
                ulong off = ulong(t) * ulong(p.n_embd) + ulong(row);
                if (p.has_block_dst) {
                    block_dst[off] = add_src[off];
                    out[off] = co;
                } else {
                    out[off] = add_src[off] + co;
                }
            }
            hc[0] = h0; hc[1] = h1; hc[2] = h2;
        }
    }
}

template <int M>
static inline void nax_wo_conv_res_q4_tp_f16_tree_impl(
    const device uchar* W,
    device half* Xh,
    const device float* conv_w,
    const device float* hist,
    device float* snap,
    const device float* add_src,
    device float* block_dst,
    device float* out,
    const device int* tree_parent,
    constant WoConvResParams& p,
    threadgroup float (*sm_c)[M * 32],
    uint tgid,
    ushort lane,
    ushort sg
) {
    int n_tile = int(tgid);
    int n0 = n_tile * 32;
    if (n0 >= p.n_embd) return;
    int nblk = p.q_dim >> 5;
    ulong tile_bytes = ulong(nblk) * 576ul;
    const device uchar* tbase = W + ulong(n_tile) * tile_bytes;
    int cy = int(((lane >> 1u) & 3u) | ((lane >> 2u) & 4u));

    tensor<device half, dextents<int, 2>, tensor_inline> tA(Xh, dextents<int, 2>(p.q_dim, p.B + 64));
    constexpr auto desc = matmul2d_descriptor(M, 32, 32, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroup> op;
    auto ct_b = op.template get_right_input_cooperative_tensor<half, half, float>();
    auto acc = op.template get_destination_cooperative_tensor<nax_unqual_t<decltype(tA)>, nax_unqual_t<decltype(ct_b)>, float>();
    for (ushort e = 0; e < acc.get_capacity(); ++e) acc[e] = 0.0f;

    int b = int(sg);
    if (b < nblk) {
        const device uchar* bp = tbase + ulong(b) * 576ul;
        uint4 wv = reinterpret_cast<const device uint4*>(bp)[lane];
        half4 dw = reinterpret_cast<const device half4*>(bp + 512ul)[cy];
        for (; b < nblk; b += 4) {
            uint w[4] = {wv.x, wv.y, wv.z, wv.w};
            half d[4] = {dw.x, dw.y, dw.z, dw.w};
            uint4 wv_next;
            half4 dw_next;
            if (b + 4 < nblk) {
                const device uchar* bpn = tbase + ulong(b + 4) * 576ul;
                wv_next = reinterpret_cast<const device uint4*>(bpn)[lane];
                dw_next = reinterpret_cast<const device half4*>(bpn + 512ul)[cy];
            }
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
            auto sA = tA.slice(b * 32, 0);
            op.run(sA, ct_b, acc);
            wv = wv_next;
            dw = dw_next;
        }
    }

    tensor<threadgroup float, dextents<int, 2>, tensor_inline> tS(&sm_c[sg][0], dextents<int, 2>(32, M));
    acc.store(tS);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (int t = int(sg); t < p.B; t += 4) {
        int off_s = t * 32 + int(lane);
        sm_c[0][off_s] = sm_c[0][off_s] + sm_c[1][off_s] + sm_c[2][off_s] + sm_c[3][off_s];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    int row = n0 + int(lane);
    if (row < p.n_embd) {
        const device float* hc = hist + ulong(row) * 3ul;
        float rh0 = hc[0], rh1 = hc[1], rh2 = hc[2];
        const device float* wc = conv_w + ulong(row) * 4ul;
        float w0 = wc[0], w1 = wc[1], w2 = wc[2], w3 = wc[3];
        float sc = rsqrt(5.0f);
        ulong e = ulong(p.n_embd);
        ulong e3 = e * 3ul;
        for (int t = int(sg); t < p.B; t += 4) {
            int p1 = tree_parent[t];
            int p2 = (p1 >= 0) ? tree_parent[p1] : -1;
            int p3 = (p2 >= 0) ? tree_parent[p2] : -1;
            float x = sm_c[0][t * 32 + int(lane)];
            float h2 = (p1 >= 0) ? sm_c[0][p1 * 32 + int(lane)] : rh2;
            float h1 = (p2 >= 0) ? sm_c[0][p2 * 32 + int(lane)] : ((p1 >= 0) ? rh2 : rh1);
            float h0 = (p3 >= 0) ? sm_c[0][p3 * 32 + int(lane)] : ((p2 >= 0) ? rh2 : ((p1 >= 0) ? rh1 : rh0));
            float co = (x + w0 * h0 + w1 * h1 + w2 * h2 + w3 * x) * sc;
            ulong off = ulong(t) * e + ulong(row);
            if (p.has_block_dst) {
                block_dst[off] = add_src[off];
                out[off] = co;
            } else {
                out[off] = add_src[off] + co;
            }
            if (p.has_snap) {
                device float* sn = snap + ulong(t) * e3 + ulong(row) * 3ul;
                sn[0] = h1;
                sn[1] = h2;
                sn[2] = x;
            }
        }
    }
}

kernel void mtl_nax_wo_conv_res_q4_tp_f16_tree(
    const device uchar* W [[buffer(0)]], device half* Xh [[buffer(1)]], const device float* conv_w [[buffer(2)]],
    const device float* hist [[buffer(3)]], device float* snap [[buffer(4)]], const device float* add_src [[buffer(5)]],
    device float* block_dst [[buffer(6)]], device float* out [[buffer(7)]], const device int* tree_parent [[buffer(8)]],
    constant WoConvResParams& p [[buffer(9)]], uint tgid [[threadgroup_position_in_grid]],
    ushort lane [[thread_index_in_simdgroup]], ushort sg [[simdgroup_index_in_threadgroup]]
) {
    threadgroup float sm_c[4][16 * 32];
    nax_wo_conv_res_q4_tp_f16_tree_impl<16>(W, Xh, conv_w, hist, snap, add_src, block_dst, out, tree_parent, p, sm_c, tgid, lane, sg);
}

kernel void mtl_nax_wo_conv_res_q4_tp_f16_tree_32(
    const device uchar* W [[buffer(0)]], device half* Xh [[buffer(1)]], const device float* conv_w [[buffer(2)]],
    const device float* hist [[buffer(3)]], device float* snap [[buffer(4)]], const device float* add_src [[buffer(5)]],
    device float* block_dst [[buffer(6)]], device float* out [[buffer(7)]], const device int* tree_parent [[buffer(8)]],
    constant WoConvResParams& p [[buffer(9)]], uint tgid [[threadgroup_position_in_grid]],
    ushort lane [[thread_index_in_simdgroup]], ushort sg [[simdgroup_index_in_threadgroup]]
) {
    threadgroup float sm_c[4][32 * 32];
    nax_wo_conv_res_q4_tp_f16_tree_impl<32>(W, Xh, conv_w, hist, snap, add_src, block_dst, out, tree_parent, p, sm_c, tgid, lane, sg);
}

kernel void mtl_nax_q8_0_pack_tp(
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
    const device uchar* qs = sp + 2;
    device uchar* bp = dst + (n_tile * ulong(p.nblk) + ulong(b)) * 1088ul;
    reinterpret_cast<device half*>(bp + 1024ul)[cy * 4 + q] = d_in;
    for (int cx = 0; cx < 4; ++cx) {
        uint wlo = uint(qs[cx * 4 + 0]) | (uint(qs[cx * 4 + 1]) << 8) | (uint(qs[cx * 4 + 2]) << 16) | (uint(qs[cx * 4 + 3]) << 24);
        uint whi = uint(qs[16 + cx * 4 + 0]) | (uint(qs[16 + cx * 4 + 1]) << 8) | (uint(qs[16 + cx * 4 + 2]) << 16) | (uint(qs[16 + cx * 4 + 3]) << 24);
        uint ln = nax_tp_lane_of(cx, cy);
        reinterpret_cast<device uint*>(bp)[ln * 4u + uint(q)] = wlo;
        reinterpret_cast<device uint*>(bp + 512ul)[ln * 4u + uint(q)] = whi;
    }
}

kernel void mtl_nax_gemv_q8_0_tp_b1(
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
    ulong tile_bytes = ulong(nblk) * 1088ul;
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
        const device uchar* bp = tbase + ulong(kb0) * 1088ul;
        uint4 wlo = reinterpret_cast<const device uint4*>(bp)[lane];
        uint4 whi = reinterpret_cast<const device uint4*>(bp + 512ul)[lane];
        half4 dw = reinterpret_cast<const device half4*>(bp + 1024ul)[cy];
        for (int b = kb0; b < kb1; ++b) {
            uint4 wlo_n, whi_n;
            half4 dw_n;
            if (b + 1 < kb1) {
                const device uchar* bpn = tbase + ulong(b + 1) * 1088ul;
                wlo_n = reinterpret_cast<const device uint4*>(bpn)[lane];
                whi_n = reinterpret_cast<const device uint4*>(bpn + 512ul)[lane];
                dw_n = reinterpret_cast<const device half4*>(bpn + 1024ul)[cy];
            }
            const device q8_1_blk& xb = xq[b];
            short4 sqlo = short4(xb.q[cx]);
            short4 sqhi = short4(xb.q[4 + cx]);
            float xd = xb.d;
            uint wl[4] = {wlo.x, wlo.y, wlo.z, wlo.w};
            uint wh[4] = {whi.x, whi.y, whi.z, whi.w};
            float d[4] = {float(dw.x) * xd, float(dw.y) * xd, float(dw.z) * xd, float(dw.w) * xd};
            #pragma unroll
            for (int q = 0; q < 4; ++q) {
                short4 prod = short4(as_type<char4>(wl[q])) * sqlo + short4(as_type<char4>(wh[q])) * sqhi;
                int si = (int(prod.x) + int(prod.y)) + (int(prod.z) + int(prod.w));
                acc[q] = fma(d[q], float(si), acc[q]);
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
        Y[row_base + int(tid)] = sm[0][tid] + sm[1][tid] + sm[2][tid] + sm[3][tid];
    }
}

kernel void mtl_nax_gemm_q8_0_tp_f16_b16(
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
    ulong tile_bytes = ulong(nblk) * 1088ul;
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

        int b = ks;
        if (b < nblk) {
            const device uchar* bp = tbase + ulong(b) * 1088ul;
            uint4 wlo = reinterpret_cast<const device uint4*>(bp)[lane];
            uint4 whi = reinterpret_cast<const device uint4*>(bp + 512ul)[lane];
            half4 dw = reinterpret_cast<const device half4*>(bp + 1024ul)[cy];
            for (; b < nblk; b += 2) {
                uint wl[4] = {wlo.x, wlo.y, wlo.z, wlo.w};
                uint wh[4] = {whi.x, whi.y, whi.z, whi.w};
                half d[4] = {dw.x, dw.y, dw.z, dw.w};
                uint4 wlo_next, whi_next;
                half4 dw_next;
                if (b + 2 < nblk) {
                    const device uchar* bpn = tbase + ulong(b + 2) * 1088ul;
                    wlo_next = reinterpret_cast<const device uint4*>(bpn)[lane];
                    whi_next = reinterpret_cast<const device uint4*>(bpn + 512ul)[lane];
                    dw_next = reinterpret_cast<const device half4*>(bpn + 1024ul)[cy];
                }
                #pragma unroll
                for (int q = 0; q < 4; ++q) {
                    half4 dv = half4(d[q]);
                    half4 lo = half4(as_type<char4>(wl[q])) * dv;
                    half4 hi = half4(as_type<char4>(wh[q])) * dv;
                    int pb = q * 4;
                    ct_b[pb + 0] = lo.x; ct_b[pb + 1] = lo.y; ct_b[pb + 2] = lo.z; ct_b[pb + 3] = lo.w;
                    ct_b[16 + pb + 0] = hi.x; ct_b[16 + pb + 1] = hi.y; ct_b[16 + pb + 2] = hi.z; ct_b[16 + pb + 3] = hi.w;
                }
                auto sA = tA.slice(b * 32, 0);
                op.run(sA, ct_b, acc);
                wlo = wlo_next; whi = whi_next; dw = dw_next;
            }
        }
        tensor<threadgroup float, dextents<int, 2>, tensor_inline> tS(&sm_p[sg][0], dextents<int, 2>(32, 16));
        acc.store(tS);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (row_base + int(lane) < p.n) {
        int b0 = n_sub * 2;
        for (int lm = ks; lm < p.B; lm += 2) {
            Y[ulong(lm) * ulong(p.n) + ulong(row_base + int(lane))] = sm_p[b0][lm * 32 + int(lane)] + sm_p[b0 + 1][lm * 32 + int(lane)];
        }
    }
}

kernel void mtl_nax_gemm_q8_0_tp_f16_b32(
    const device uchar* W [[buffer(0)]],
    device half* Xh [[buffer(1)]],
    device float* Y [[buffer(2)]],
    constant GemmParams& p [[buffer(3)]],
    uint tgid [[threadgroup_position_in_grid]],
    ushort lane [[thread_index_in_simdgroup]],
    ushort sg [[simdgroup_index_in_threadgroup]]
) {
    int n_tile = int(tgid) * 4 + int(sg);
    int row_base = n_tile * 32;
    if (row_base >= p.n) return;
    int nblk = p.k >> 5;
    ulong tile_bytes = ulong(nblk) * 1088ul;
    const device uchar* tbase = W + ulong(n_tile) * tile_bytes;
    int cy = int(((lane >> 1u) & 3u) | ((lane >> 2u) & 4u));

    tensor<device half, dextents<int, 2>, tensor_inline> tA(Xh, dextents<int, 2>(p.k, p.B + 64));
    constexpr auto desc = matmul2d_descriptor(32, 32, 32, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroup> op;
    auto ct_b = op.template get_right_input_cooperative_tensor<half, half, float>();
    auto acc = op.template get_destination_cooperative_tensor<nax_unqual_t<decltype(tA)>, nax_unqual_t<decltype(ct_b)>, float>();
    for (ushort e = 0; e < acc.get_capacity(); ++e) acc[e] = 0.0f;

    if (nblk > 0) {
        uint4 wlo = reinterpret_cast<const device uint4*>(tbase)[lane];
        uint4 whi = reinterpret_cast<const device uint4*>(tbase + 512ul)[lane];
        half4 dw = reinterpret_cast<const device half4*>(tbase + 1024ul)[cy];
        for (int b = 0; b < nblk; ++b) {
            uint wl[4] = {wlo.x, wlo.y, wlo.z, wlo.w};
            uint wh[4] = {whi.x, whi.y, whi.z, whi.w};
            half d[4] = {dw.x, dw.y, dw.z, dw.w};
            uint4 wlo_next, whi_next;
            half4 dw_next;
            if (b + 1 < nblk) {
                const device uchar* bpn = tbase + ulong(b + 1) * 1088ul;
                wlo_next = reinterpret_cast<const device uint4*>(bpn)[lane];
                whi_next = reinterpret_cast<const device uint4*>(bpn + 512ul)[lane];
                dw_next = reinterpret_cast<const device half4*>(bpn + 1024ul)[cy];
            }
            #pragma unroll
            for (int q = 0; q < 4; ++q) {
                half4 dv = half4(d[q]);
                half4 lo = half4(as_type<char4>(wl[q])) * dv;
                half4 hi = half4(as_type<char4>(wh[q])) * dv;
                int pb = q * 4;
                ct_b[pb + 0] = lo.x; ct_b[pb + 1] = lo.y; ct_b[pb + 2] = lo.z; ct_b[pb + 3] = lo.w;
                ct_b[16 + pb + 0] = hi.x; ct_b[16 + pb + 1] = hi.y; ct_b[16 + pb + 2] = hi.z; ct_b[16 + pb + 3] = hi.w;
            }
            auto sA = tA.slice(b * 32, 0);
            op.run(sA, ct_b, acc);
            wlo = wlo_next; whi = whi_next; dw = dw_next;
        }
    }

    if (p.B >= 32 && row_base + 32 <= p.n) {
        tensor<device float, dextents<int, 2>, tensor_inline> tC(Y, dextents<int, 2>(p.n, p.B));
        auto sC = tC.slice(row_base, 0);
        acc.store(sC);
    } else {
        for (ushort e = 0; e < acc.get_capacity(); ++e) {
            if (!acc.is_valid_element(e)) continue;
            auto idx = acc.get_multidimensional_index(e);
            int gm = int(idx[1]);
            int gn = row_base + int(idx[0]);
            if (gm < p.B && gn < p.n) Y[ulong(gm) * ulong(p.n) + ulong(gn)] = float(acc[e]);
        }
    }
}

kernel void mtl_nax_gemm_q8_0_tp_f16_pf(
    const device uchar* W [[buffer(0)]],
    device half* Xh [[buffer(1)]],
    device float* Y [[buffer(2)]],
    constant GemmParams& p [[buffer(3)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    ushort lane [[thread_index_in_simdgroup]],
    ushort sg [[simdgroup_index_in_threadgroup]]
) {
    uint gx = uint((p.n + 63) >> 6);
    uint gy = uint((p.B + 63) >> 6);
    uint at = tgid.y * 16u + tgid.x;
    if (at >= gx * gy) return;
    uint2 tile = nax_f16_band2(at, gx, gy);
    int m_sg = int(sg >> 1);
    int n_sg = int(sg & 1);
    int m0 = int(tile.y) * 64 + m_sg * 32;
    int n_tile = int(tile.x) * 2 + n_sg;
    int row_base = n_tile * 32;
    if (m0 >= p.B || row_base >= p.n) return;

    int nblk = p.k >> 5;
    ulong tile_bytes = ulong(nblk) * 1088ul;
    const device uchar* tbase = W + ulong(n_tile) * tile_bytes;
    int cy = int(((lane >> 1u) & 3u) | ((lane >> 2u) & 4u));

    tensor<device half, dextents<int, 2>, tensor_inline> tA(Xh, dextents<int, 2>(p.k, p.B + 64));
    constexpr auto desc = matmul2d_descriptor(32, 32, 32, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroup> op;
    auto ct_b = op.template get_right_input_cooperative_tensor<half, half, float>();
    auto acc = op.template get_destination_cooperative_tensor<nax_unqual_t<decltype(tA)>, nax_unqual_t<decltype(ct_b)>, float>();
    for (ushort e = 0; e < acc.get_capacity(); ++e) acc[e] = 0.0f;

    for (int b = 0; b < nblk; ++b) {
        const device uchar* bp = tbase + ulong(b) * 1088ul;
        uint4 wlo = reinterpret_cast<const device uint4*>(bp)[lane];
        uint4 whi = reinterpret_cast<const device uint4*>(bp + 512ul)[lane];
        half4 dw = reinterpret_cast<const device half4*>(bp + 1024ul)[cy];
        uint wl[4] = {wlo.x, wlo.y, wlo.z, wlo.w};
        uint wh[4] = {whi.x, whi.y, whi.z, whi.w};
        half d[4] = {dw.x, dw.y, dw.z, dw.w};
        #pragma unroll
        for (int q = 0; q < 4; ++q) {
            half4 dv = half4(d[q]);
            half4 lo = half4(as_type<char4>(wl[q])) * dv;
            half4 hi = half4(as_type<char4>(wh[q])) * dv;
            int pb = q * 4;
            ct_b[pb + 0] = lo.x; ct_b[pb + 1] = lo.y; ct_b[pb + 2] = lo.z; ct_b[pb + 3] = lo.w;
            ct_b[16 + pb + 0] = hi.x; ct_b[16 + pb + 1] = hi.y; ct_b[16 + pb + 2] = hi.z; ct_b[16 + pb + 3] = hi.w;
        }
        auto sA = tA.slice(b * 32, m0);
        op.run(sA, ct_b, acc);
    }

    if (m0 + 32 <= p.B && row_base + 32 <= p.n) {
        tensor<device float, dextents<int, 2>, tensor_inline> tC(Y, dextents<int, 2>(p.n, p.B));
        auto sC = tC.slice(row_base, m0);
        acc.store(sC);
    } else {
        for (ushort e = 0; e < acc.get_capacity(); ++e) {
            if (!acc.is_valid_element(e)) continue;
            auto idx = acc.get_multidimensional_index(e);
            int gm = m0 + int(idx[1]);
            int gn = row_base + int(idx[0]);
            if (gm < p.B && gn < p.n) Y[ulong(gm) * ulong(p.n) + ulong(gn)] = float(acc[e]);
        }
    }
}

kernel void mtl_nax_qkvrg_q8_tp_b1(
    const device uchar* wq [[buffer(0)]],
    const device uchar* wk [[buffer(1)]],
    const device uchar* wv [[buffer(2)]],
    const device uchar* wr [[buffer(3)]],
    const device uchar* wg [[buffer(4)]],
    const device q8_1_blk* Xq0 [[buffer(5)]],
    const device q8_1_blk* Xq1 [[buffer(6)]],
    const device q8_1_blk* Xq2 [[buffer(7)]],
    device float* Q [[buffer(8)]],
    device float* K [[buffer(9)]],
    device float* V [[buffer(10)]],
    device float* R [[buffer(11)]],
    device float* G [[buffer(12)]],
    constant QkvrgParams& p [[buffer(13)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    int o1 = p.q_dim;
    int o2 = o1 + p.kv_dim;
    int o3 = o2 + p.kv_dim;
    int o4 = o3 + p.r_dim;
    int o5 = o4 + p.q_dim;
    int gid0 = int(tgid) * 32;
    if (gid0 >= o5) return;

    const device uchar* W;
    const device q8_1_blk* xq;
    device float* Y;
    int n0, n_out;
    if (gid0 < o1) { W = wq; xq = Xq0; Y = Q; n0 = gid0; n_out = p.q_dim; }
    else if (gid0 < o2) { W = wk; xq = Xq1; Y = K; n0 = gid0 - o1; n_out = p.kv_dim; }
    else if (gid0 < o3) { W = wv; xq = Xq2; Y = V; n0 = gid0 - o2; n_out = p.kv_dim; }
    else if (gid0 < o4) { W = wr; xq = Xq0; Y = R; n0 = gid0 - o3; n_out = p.r_dim; }
    else { W = wg; xq = Xq0; Y = G; n0 = gid0 - o4; n_out = p.q_dim; }

    int n_tile = n0 >> 5;
    int nblk = p.k >> 5;
    ulong tile_bytes = ulong(nblk) * 1088ul;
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
        const device uchar* bp = tbase + ulong(kb0) * 1088ul;
        uint4 wlo = reinterpret_cast<const device uint4*>(bp)[lane];
        uint4 whi = reinterpret_cast<const device uint4*>(bp + 512ul)[lane];
        half4 dw = reinterpret_cast<const device half4*>(bp + 1024ul)[cy];
        for (int b = kb0; b < kb1; ++b) {
            uint4 wlo_n, whi_n;
            half4 dw_n;
            if (b + 1 < kb1) {
                const device uchar* bpn = tbase + ulong(b + 1) * 1088ul;
                wlo_n = reinterpret_cast<const device uint4*>(bpn)[lane];
                whi_n = reinterpret_cast<const device uint4*>(bpn + 512ul)[lane];
                dw_n = reinterpret_cast<const device half4*>(bpn + 1024ul)[cy];
            }
            const device q8_1_blk& xb = xq[b];
            short4 sqlo = short4(xb.q[cx]);
            short4 sqhi = short4(xb.q[4 + cx]);
            float xd = xb.d;
            uint wl[4] = {wlo.x, wlo.y, wlo.z, wlo.w};
            uint wh[4] = {whi.x, whi.y, whi.z, whi.w};
            float d[4] = {float(dw.x) * xd, float(dw.y) * xd, float(dw.z) * xd, float(dw.w) * xd};
            #pragma unroll
            for (int q = 0; q < 4; ++q) {
                short4 prod = short4(as_type<char4>(wl[q])) * sqlo + short4(as_type<char4>(wh[q])) * sqhi;
                int si = (int(prod.x) + int(prod.y)) + (int(prod.z) + int(prod.w));
                acc[q] = fma(d[q], float(si), acc[q]);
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
    if (tid < 32u && n0 + int(tid) < n_out) {
        Y[n0 + int(tid)] = sm[0][tid] + sm[1][tid] + sm[2][tid] + sm[3][tid];
    }
}

kernel void mtl_nax_qkvrg_q8_tp_f16_b16(
    const device uchar* wq [[buffer(0)]],
    const device uchar* wk [[buffer(1)]],
    const device uchar* wv [[buffer(2)]],
    const device uchar* wr [[buffer(3)]],
    const device uchar* wg [[buffer(4)]],
    device half* Xh0 [[buffer(5)]],
    device half* Xh1 [[buffer(6)]],
    device half* Xh2 [[buffer(7)]],
    device float* Q [[buffer(8)]],
    device float* K [[buffer(9)]],
    device float* V [[buffer(10)]],
    device float* R [[buffer(11)]],
    device float* G [[buffer(12)]],
    const device ushort* wsink [[buffer(13)]],
    const device ushort* wkdyn [[buffer(14)]],
    const device ushort* wvdyn [[buffer(15)]],
    const device float* X0 [[buffer(16)]],
    const device float* X1 [[buffer(17)]],
    const device float* X2 [[buffer(18)]],
    device float* S [[buffer(19)]],
    device float* Kdyn [[buffer(20)]],
    device float* Vdyn [[buffer(21)]],
    constant QkvrgParams& p [[buffer(22)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    ushort lane [[thread_index_in_simdgroup]],
    ushort sg [[simdgroup_index_in_threadgroup]]
) {
    int m0 = int(tgid.y) * 16;
    if (m0 >= p.B) return;
    int nt = min(16, p.B - m0);
    int o1 = p.q_dim;
    int o2 = o1 + p.kv_dim;
    int o3 = o2 + p.kv_dim;
    int o4 = o3 + p.r_dim;
    int o5 = o4 + p.q_dim;
    int q8_tgs = (o5 + 31) >> 5;
    if (int(tgid.x) >= q8_tgs) {
        int tail_row = int(tgid.x) - q8_tgs;
        int tail_tot = p.n_head + 2 * p.dyn_dim;
        if (tail_row >= tail_tot) return;
        const device ushort* Wt;
        const device half* Xht;
        device float* Yt;
        int r_local, n_out;
        if (tail_row < p.n_head) { Wt = wsink; Xht = Xh0; Yt = S; r_local = tail_row; n_out = p.n_head; }
        else if (tail_row < p.n_head + p.dyn_dim) { Wt = wkdyn; Xht = Xh1; Yt = Kdyn; r_local = tail_row - p.n_head; n_out = p.dyn_dim; }
        else { Wt = wvdyn; Xht = Xh2; Yt = Vdyn; r_local = tail_row - p.n_head - p.dyn_dim; n_out = p.dyn_dim; }
        int k4 = p.k >> 2;
        const device ushort4* w4 = reinterpret_cast<const device ushort4*>(Wt + ulong(r_local) * ulong(p.k));
        float acc[16];
        for (int m = 0; m < nt; ++m) acc[m] = 0.0f;
        uint tid = uint(sg) * 32u + uint(lane);
        for (int j = int(tid); j < k4; j += 128) {
            ushort4 wu = w4[j];
            float4 wv(as_type<float>(uint(wu.x) << 16), as_type<float>(uint(wu.y) << 16), as_type<float>(uint(wu.z) << 16), as_type<float>(uint(wu.w) << 16));
            for (int m = 0; m < nt; ++m) {
                const device half4* xm = reinterpret_cast<const device half4*>(Xht + ulong(m0 + m) * ulong(p.k));
                acc[m] += dot(wv, float4(xm[j]));
            }
        }
        threadgroup float sm_t[4][16];
        for (int m = 0; m < nt; ++m) {
            float s = simd_sum(acc[m]);
            if (lane == 0u) sm_t[sg][m] = s;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg == 0 && int(lane) < nt) {
            Yt[ulong(m0 + int(lane)) * ulong(n_out) + ulong(r_local)] = sm_t[0][lane] + sm_t[1][lane] + sm_t[2][lane] + sm_t[3][lane];
        }
        return;
    }
    int gid0 = int(tgid.x) * 32;
    if (gid0 >= o5) return;

    const device uchar* W;
    device half* Xh;
    device float* Y;
    int n0, n_out;
    if (gid0 < o1) { W = wq; Xh = Xh0; Y = Q; n0 = gid0; n_out = p.q_dim; }
    else if (gid0 < o2) { W = wk; Xh = Xh1; Y = K; n0 = gid0 - o1; n_out = p.kv_dim; }
    else if (gid0 < o3) { W = wv; Xh = Xh2; Y = V; n0 = gid0 - o2; n_out = p.kv_dim; }
    else if (gid0 < o4) { W = wr; Xh = Xh0; Y = R; n0 = gid0 - o3; n_out = p.r_dim; }
    else { W = wg; Xh = Xh0; Y = G; n0 = gid0 - o4; n_out = p.q_dim; }

    int n_tile = n0 >> 5;
    int nblk = p.k >> 5;
    ulong tile_bytes = ulong(nblk) * 1088ul;
    const device uchar* tbase = W + ulong(n_tile) * tile_bytes;
    int cy = int(((lane >> 1u) & 3u) | ((lane >> 2u) & 4u));

    tensor<device half, dextents<int, 2>, tensor_inline> tA(Xh, dextents<int, 2>(p.k, p.B + 64));
    constexpr auto desc = matmul2d_descriptor(16, 32, 32, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroup> op;
    auto ct_b = op.template get_right_input_cooperative_tensor<half, half, float>();
    auto acc = op.template get_destination_cooperative_tensor<nax_unqual_t<decltype(tA)>, nax_unqual_t<decltype(ct_b)>, float>();
    for (ushort e = 0; e < acc.get_capacity(); ++e) acc[e] = 0.0f;

    int b = int(sg);
    if (b < nblk) {
        const device uchar* bp = tbase + ulong(b) * 1088ul;
        uint4 wlo = reinterpret_cast<const device uint4*>(bp)[lane];
        uint4 whi = reinterpret_cast<const device uint4*>(bp + 512ul)[lane];
        half4 dw = reinterpret_cast<const device half4*>(bp + 1024ul)[cy];
        for (; b < nblk; b += 4) {
            uint wl[4] = {wlo.x, wlo.y, wlo.z, wlo.w};
            uint wh[4] = {whi.x, whi.y, whi.z, whi.w};
            half d[4] = {dw.x, dw.y, dw.z, dw.w};
            uint4 wlo_next, whi_next;
            half4 dw_next;
            if (b + 4 < nblk) {
                const device uchar* bpn = tbase + ulong(b + 4) * 1088ul;
                wlo_next = reinterpret_cast<const device uint4*>(bpn)[lane];
                whi_next = reinterpret_cast<const device uint4*>(bpn + 512ul)[lane];
                dw_next = reinterpret_cast<const device half4*>(bpn + 1024ul)[cy];
            }
            #pragma unroll
            for (int q = 0; q < 4; ++q) {
                half4 dv = half4(d[q]);
                half4 lo = half4(as_type<char4>(wl[q])) * dv;
                half4 hi = half4(as_type<char4>(wh[q])) * dv;
                int pb = q * 4;
                ct_b[pb + 0] = lo.x; ct_b[pb + 1] = lo.y; ct_b[pb + 2] = lo.z; ct_b[pb + 3] = lo.w;
                ct_b[16 + pb + 0] = hi.x; ct_b[16 + pb + 1] = hi.y; ct_b[16 + pb + 2] = hi.z; ct_b[16 + pb + 3] = hi.w;
            }
            auto sA = tA.slice(b * 32, m0);
            op.run(sA, ct_b, acc);
            wlo = wlo_next; whi = whi_next; dw = dw_next;
        }
    }

    threadgroup float sm_p[4][16 * 32];
    tensor<threadgroup float, dextents<int, 2>, tensor_inline> tS(&sm_p[sg][0], dextents<int, 2>(32, 16));
    acc.store(tS);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (n0 + int(lane) < n_out) {
        for (int lm = int(sg); lm < nt; lm += 4) {
            int off = lm * 32 + int(lane);
            Y[ulong(m0 + lm) * ulong(n_out) + ulong(n0 + int(lane))] = sm_p[0][off] + sm_p[1][off] + sm_p[2][off] + sm_p[3][off];
        }
    }
}

template <int M>
static inline void nax_wo_conv_res_q8_tp_f16_tree_impl(
    const device uchar* W,
    device half* Xh,
    const device float* conv_w,
    const device float* hist,
    device float* snap,
    const device float* add_src,
    device float* block_dst,
    device float* out,
    const device int* tree_parent,
    constant WoConvResParams& p,
    threadgroup float (*sm_c)[M * 32],
    uint tgid,
    ushort lane,
    ushort sg
) {
    int n_tile = int(tgid);
    int n0 = n_tile * 32;
    if (n0 >= p.n_embd) return;
    int nblk = p.q_dim >> 5;
    ulong tile_bytes = ulong(nblk) * 1088ul;
    const device uchar* tbase = W + ulong(n_tile) * tile_bytes;
    int cy = int(((lane >> 1u) & 3u) | ((lane >> 2u) & 4u));

    tensor<device half, dextents<int, 2>, tensor_inline> tA(Xh, dextents<int, 2>(p.q_dim, p.B + 64));
    constexpr auto desc = matmul2d_descriptor(M, 32, 32, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroup> op;
    auto ct_b = op.template get_right_input_cooperative_tensor<half, half, float>();
    auto acc = op.template get_destination_cooperative_tensor<nax_unqual_t<decltype(tA)>, nax_unqual_t<decltype(ct_b)>, float>();
    for (ushort e = 0; e < acc.get_capacity(); ++e) acc[e] = 0.0f;

    int b = int(sg);
    if (b < nblk) {
        const device uchar* bp = tbase + ulong(b) * 1088ul;
        uint4 wlo = reinterpret_cast<const device uint4*>(bp)[lane];
        uint4 whi = reinterpret_cast<const device uint4*>(bp + 512ul)[lane];
        half4 dw = reinterpret_cast<const device half4*>(bp + 1024ul)[cy];
        for (; b < nblk; b += 4) {
            uint wl[4] = {wlo.x, wlo.y, wlo.z, wlo.w};
            uint wh[4] = {whi.x, whi.y, whi.z, whi.w};
            half d[4] = {dw.x, dw.y, dw.z, dw.w};
            uint4 wlo_next, whi_next;
            half4 dw_next;
            if (b + 4 < nblk) {
                const device uchar* bpn = tbase + ulong(b + 4) * 1088ul;
                wlo_next = reinterpret_cast<const device uint4*>(bpn)[lane];
                whi_next = reinterpret_cast<const device uint4*>(bpn + 512ul)[lane];
                dw_next = reinterpret_cast<const device half4*>(bpn + 1024ul)[cy];
            }
            #pragma unroll
            for (int q = 0; q < 4; ++q) {
                half4 dv = half4(d[q]);
                half4 lo = half4(as_type<char4>(wl[q])) * dv;
                half4 hi = half4(as_type<char4>(wh[q])) * dv;
                int pb = q * 4;
                ct_b[pb + 0] = lo.x; ct_b[pb + 1] = lo.y; ct_b[pb + 2] = lo.z; ct_b[pb + 3] = lo.w;
                ct_b[16 + pb + 0] = hi.x; ct_b[16 + pb + 1] = hi.y; ct_b[16 + pb + 2] = hi.z; ct_b[16 + pb + 3] = hi.w;
            }
            auto sA = tA.slice(b * 32, 0);
            op.run(sA, ct_b, acc);
            wlo = wlo_next; whi = whi_next; dw = dw_next;
        }
    }

    tensor<threadgroup float, dextents<int, 2>, tensor_inline> tS(&sm_c[sg][0], dextents<int, 2>(32, M));
    acc.store(tS);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (int t = int(sg); t < p.B; t += 4) {
        int off_s = t * 32 + int(lane);
        sm_c[0][off_s] = sm_c[0][off_s] + sm_c[1][off_s] + sm_c[2][off_s] + sm_c[3][off_s];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    int row = n0 + int(lane);
    if (row < p.n_embd) {
        const device float* hc = hist + ulong(row) * 3ul;
        float rh0 = hc[0], rh1 = hc[1], rh2 = hc[2];
        const device float* wc = conv_w + ulong(row) * 4ul;
        float w0 = wc[0], w1 = wc[1], w2 = wc[2], w3 = wc[3];
        float sc = rsqrt(5.0f);
        ulong e = ulong(p.n_embd);
        ulong e3 = e * 3ul;
        for (int t = int(sg); t < p.B; t += 4) {
            int p1 = tree_parent[t];
            int p2 = (p1 >= 0) ? tree_parent[p1] : -1;
            int p3 = (p2 >= 0) ? tree_parent[p2] : -1;
            float x = sm_c[0][t * 32 + int(lane)];
            float h2 = (p1 >= 0) ? sm_c[0][p1 * 32 + int(lane)] : rh2;
            float h1 = (p2 >= 0) ? sm_c[0][p2 * 32 + int(lane)] : ((p1 >= 0) ? rh2 : rh1);
            float h0 = (p3 >= 0) ? sm_c[0][p3 * 32 + int(lane)] : ((p2 >= 0) ? rh2 : ((p1 >= 0) ? rh1 : rh0));
            float co = (x + w0 * h0 + w1 * h1 + w2 * h2 + w3 * x) * sc;
            ulong off = ulong(t) * e + ulong(row);
            if (p.has_block_dst) {
                block_dst[off] = add_src[off];
                out[off] = co;
            } else {
                out[off] = add_src[off] + co;
            }
            if (p.has_snap) {
                device float* sn = snap + ulong(t) * e3 + ulong(row) * 3ul;
                sn[0] = h1;
                sn[1] = h2;
                sn[2] = x;
            }
        }
    }
}

kernel void mtl_nax_wo_conv_res_q8_tp_f16_tree(
    const device uchar* W [[buffer(0)]], device half* Xh [[buffer(1)]], const device float* conv_w [[buffer(2)]],
    const device float* hist [[buffer(3)]], device float* snap [[buffer(4)]], const device float* add_src [[buffer(5)]],
    device float* block_dst [[buffer(6)]], device float* out [[buffer(7)]], const device int* tree_parent [[buffer(8)]],
    constant WoConvResParams& p [[buffer(9)]], uint tgid [[threadgroup_position_in_grid]],
    ushort lane [[thread_index_in_simdgroup]], ushort sg [[simdgroup_index_in_threadgroup]]
) {
    threadgroup float sm_c[4][16 * 32];
    nax_wo_conv_res_q8_tp_f16_tree_impl<16>(W, Xh, conv_w, hist, snap, add_src, block_dst, out, tree_parent, p, sm_c, tgid, lane, sg);
}

kernel void mtl_nax_wo_conv_res_q8_tp_f16_tree_32(
    const device uchar* W [[buffer(0)]], device half* Xh [[buffer(1)]], const device float* conv_w [[buffer(2)]],
    const device float* hist [[buffer(3)]], device float* snap [[buffer(4)]], const device float* add_src [[buffer(5)]],
    device float* block_dst [[buffer(6)]], device float* out [[buffer(7)]], const device int* tree_parent [[buffer(8)]],
    constant WoConvResParams& p [[buffer(9)]], uint tgid [[threadgroup_position_in_grid]],
    ushort lane [[thread_index_in_simdgroup]], ushort sg [[simdgroup_index_in_threadgroup]]
) {
    threadgroup float sm_c[4][32 * 32];
    nax_wo_conv_res_q8_tp_f16_tree_impl<32>(W, Xh, conv_w, hist, snap, add_src, block_dst, out, tree_parent, p, sm_c, tgid, lane, sg);
}

kernel void mtl_nax_gemv_q4_0_tp_b4(
    const device uchar* W [[buffer(0)]],
    const device half* Xh [[buffer(1)]],
    device float* Y [[buffer(2)]],
    constant GemmParams& p [[buffer(3)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    int nt0 = int(tgid) * 2;
    int row0 = nt0 * 32;
    if (row0 >= p.n) return;
    bool has1 = (row0 + 32 < p.n);
    int nblk = p.k >> 5;
    ulong tile_bytes = ulong(nblk) * 576ul;
    const device uchar* t0 = W + ulong(nt0) * tile_bytes;
    const device uchar* t1 = has1 ? (t0 + tile_bytes) : t0;
    uint wid = tid >> 5;
    uint lane = tid & 31u;
    int cx = int((lane & 1u) | ((lane >> 2u) & 2u));
    int cy = int(((lane >> 1u) & 3u) | ((lane >> 2u) & 4u));
    int b_cnt = p.B;
    float a0[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float a1[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float a2[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float a3[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float b0a[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float b1a[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float b2a[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float b3a[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    int chunk = (nblk + 3) >> 2;
    int kb0 = int(wid) * chunk;
    int kb1 = min(nblk, kb0 + chunk);
    ulong k_ul = ulong(p.k);
    for (int b = kb0; b < kb1; ++b) {
        const device uchar* bp0 = t0 + ulong(b) * 576ul;
        uint4 wv0 = reinterpret_cast<const device uint4*>(bp0)[lane];
        half4 dw0 = reinterpret_cast<const device half4*>(bp0 + 512ul)[cy];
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
        uint w0[4] = {wv0.x, wv0.y, wv0.z, wv0.w};
        float d0[4] = {float(dw0.x), float(dw0.y), float(dw0.z), float(dw0.w)};
        #pragma unroll
        for (int q = 0; q < 4; ++q) {
            half4 lq = half4(as_type<uchar4>(w0[q] & 0x0f0f0f0fu));
            half4 hq = half4(as_type<uchar4>((w0[q] >> 4) & 0x0f0f0f0fu));
            half4 p0 = fma(lq, xl0, hq * xh0); half2 q0 = p0.xy + p0.zw; a0[q] = fma(d0[q], float((q0.x + q0.y) + sx0), a0[q]);
            half4 p1 = fma(lq, xl1, hq * xh1); half2 q1 = p1.xy + p1.zw; a1[q] = fma(d0[q], float((q1.x + q1.y) + sx1), a1[q]);
            if (b_cnt > 2) { half4 p2 = fma(lq, xl2, hq * xh2); half2 q2 = p2.xy + p2.zw; a2[q] = fma(d0[q], float((q2.x + q2.y) + sx2), a2[q]); }
            if (b_cnt > 3) { half4 p3 = fma(lq, xl3, hq * xh3); half2 q3 = p3.xy + p3.zw; a3[q] = fma(d0[q], float((q3.x + q3.y) + sx3), a3[q]); }
        }
        if (has1) {
            const device uchar* bp1 = t1 + ulong(b) * 576ul;
            uint4 wv1 = reinterpret_cast<const device uint4*>(bp1)[lane];
            half4 dw1 = reinterpret_cast<const device half4*>(bp1 + 512ul)[cy];
            uint w1[4] = {wv1.x, wv1.y, wv1.z, wv1.w};
            float d1[4] = {float(dw1.x), float(dw1.y), float(dw1.z), float(dw1.w)};
            #pragma unroll
            for (int q = 0; q < 4; ++q) {
                half4 lq = half4(as_type<uchar4>(w1[q] & 0x0f0f0f0fu));
                half4 hq = half4(as_type<uchar4>((w1[q] >> 4) & 0x0f0f0f0fu));
                half4 p0 = fma(lq, xl0, hq * xh0); half2 q0 = p0.xy + p0.zw; b0a[q] = fma(d1[q], float((q0.x + q0.y) + sx0), b0a[q]);
                half4 p1 = fma(lq, xl1, hq * xh1); half2 q1 = p1.xy + p1.zw; b1a[q] = fma(d1[q], float((q1.x + q1.y) + sx1), b1a[q]);
                if (b_cnt > 2) { half4 p2 = fma(lq, xl2, hq * xh2); half2 q2 = p2.xy + p2.zw; b2a[q] = fma(d1[q], float((q2.x + q2.y) + sx2), b2a[q]); }
                if (b_cnt > 3) { half4 p3 = fma(lq, xl3, hq * xh3); half2 q3 = p3.xy + p3.zw; b3a[q] = fma(d1[q], float((q3.x + q3.y) + sx3), b3a[q]); }
            }
        }
    }
    threadgroup float sm[2][4][4][32];
    #pragma unroll
    for (int q = 0; q < 4; ++q) {
        a0[q] += simd_shuffle_xor(a0[q], 1u); a0[q] += simd_shuffle_xor(a0[q], 8u);
        a1[q] += simd_shuffle_xor(a1[q], 1u); a1[q] += simd_shuffle_xor(a1[q], 8u);
        if (b_cnt > 2) { a2[q] += simd_shuffle_xor(a2[q], 1u); a2[q] += simd_shuffle_xor(a2[q], 8u); }
        if (b_cnt > 3) { a3[q] += simd_shuffle_xor(a3[q], 1u); a3[q] += simd_shuffle_xor(a3[q], 8u); }
        if (has1) {
            b0a[q] += simd_shuffle_xor(b0a[q], 1u); b0a[q] += simd_shuffle_xor(b0a[q], 8u);
            b1a[q] += simd_shuffle_xor(b1a[q], 1u); b1a[q] += simd_shuffle_xor(b1a[q], 8u);
            if (b_cnt > 2) { b2a[q] += simd_shuffle_xor(b2a[q], 1u); b2a[q] += simd_shuffle_xor(b2a[q], 8u); }
            if (b_cnt > 3) { b3a[q] += simd_shuffle_xor(b3a[q], 1u); b3a[q] += simd_shuffle_xor(b3a[q], 8u); }
        }
    }
    if (cx == 0) {
        for (int q = 0; q < 4; ++q) {
            sm[0][0][wid][cy + q * 8] = a0[q];
            sm[0][1][wid][cy + q * 8] = a1[q];
            if (b_cnt > 2) sm[0][2][wid][cy + q * 8] = a2[q];
            if (b_cnt > 3) sm[0][3][wid][cy + q * 8] = a3[q];
            if (has1) {
                sm[1][0][wid][cy + q * 8] = b0a[q];
                sm[1][1][wid][cy + q * 8] = b1a[q];
                if (b_cnt > 2) sm[1][2][wid][cy + q * 8] = b2a[q];
                if (b_cnt > 3) sm[1][3][wid][cy + q * 8] = b3a[q];
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (int(wid) < b_cnt) {
        if (row0 + int(lane) < p.n) Y[ulong(wid) * ulong(p.n) + ulong(row0 + int(lane))] = (sm[0][wid][0][lane] + sm[0][wid][1][lane]) + (sm[0][wid][2][lane] + sm[0][wid][3][lane]);
        if (has1 && row0 + 32 + int(lane) < p.n) Y[ulong(wid) * ulong(p.n) + ulong(row0 + 32 + int(lane))] = (sm[1][wid][0][lane] + sm[1][wid][1][lane]) + (sm[1][wid][2][lane] + sm[1][wid][3][lane]);
    }
}

kernel void mtl_nax_gemv_q4_0_tp_b4_8sg(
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
    ulong k_ul = ulong(p.k);
    int chunk = (nblk + 7) >> 3;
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
    if (int(wid) < b_cnt && row_base + int(lane) < p.n) {
        float s0 = (sm[wid][0][lane] + sm[wid][1][lane]) + (sm[wid][2][lane] + sm[wid][3][lane]);
        float s1 = (sm[wid][4][lane] + sm[wid][5][lane]) + (sm[wid][6][lane] + sm[wid][7][lane]);
        Y[ulong(wid) * ulong(p.n) + ulong(row_base + int(lane))] = s0 + s1;
    }
}

kernel void mtl_nax_gemv_q8_0_tp_b4(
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
    ulong tile_bytes = ulong(nblk) * 1088ul;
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
        const device uchar* bp = tbase + ulong(kb0) * 1088ul;
        uint4 wlo = reinterpret_cast<const device uint4*>(bp)[lane];
        uint4 whi = reinterpret_cast<const device uint4*>(bp + 512ul)[lane];
        half4 dw = reinterpret_cast<const device half4*>(bp + 1024ul)[cy];
        for (int b = kb0; b < kb1; ++b) {
            uint4 wlo_n, whi_n;
            half4 dw_n;
            if (b + 1 < kb1) {
                const device uchar* bpn = tbase + ulong(b + 1) * 1088ul;
                wlo_n = reinterpret_cast<const device uint4*>(bpn)[lane];
                whi_n = reinterpret_cast<const device uint4*>(bpn + 512ul)[lane];
                dw_n = reinterpret_cast<const device half4*>(bpn + 1024ul)[cy];
            }
        ulong x_off = ulong(b) * 32ul;
        const device half4* xm0 = reinterpret_cast<const device half4*>(Xh + x_off);
        half4 xl0 = xm0[cx], xh0 = xm0[4 + cx];
        const device half4* xm1 = reinterpret_cast<const device half4*>(Xh + k_ul + x_off);
        half4 xl1 = xm1[cx], xh1 = xm1[4 + cx];
        half4 xl2 = half4(0.0h), xh2 = half4(0.0h), xl3 = half4(0.0h), xh3 = half4(0.0h);
        if (b_cnt > 2) {
            const device half4* xm2 = reinterpret_cast<const device half4*>(Xh + k_ul * 2ul + x_off);
            xl2 = xm2[cx]; xh2 = xm2[4 + cx];
        }
        if (b_cnt > 3) {
            const device half4* xm3 = reinterpret_cast<const device half4*>(Xh + k_ul * 3ul + x_off);
            xl3 = xm3[cx]; xh3 = xm3[4 + cx];
        }
        uint wl[4] = {wlo.x, wlo.y, wlo.z, wlo.w};
        uint wh[4] = {whi.x, whi.y, whi.z, whi.w};
        float d[4] = {float(dw.x), float(dw.y), float(dw.z), float(dw.w)};
        float4 fl0 = float4(xl0), fh0 = float4(xh0);
        float4 fl1 = float4(xl1), fh1 = float4(xh1);
        float4 fl2 = float4(xl2), fh2 = float4(xh2);
        float4 fl3 = float4(xl3), fh3 = float4(xh3);
        #pragma unroll
        for (int q = 0; q < 4; ++q) {
            float4 lq = float4(as_type<char4>(wl[q]));
            float4 hq = float4(as_type<char4>(wh[q]));
            a0[q] = fma(d[q], dot(lq, fl0) + dot(hq, fh0), a0[q]);
            a1[q] = fma(d[q], dot(lq, fl1) + dot(hq, fh1), a1[q]);
            if (b_cnt > 2) a2[q] = fma(d[q], dot(lq, fl2) + dot(hq, fh2), a2[q]);
            if (b_cnt > 3) a3[q] = fma(d[q], dot(lq, fl3) + dot(hq, fh3), a3[q]);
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

struct NaxGemvB4SplitParams { int n; int k; int B; int n_splits; };

kernel void mtl_nax_gemv_q4_0_tp_b4_split(
    const device uchar* W [[buffer(0)]],
    const device half* Xh [[buffer(1)]],
    device float* part [[buffer(2)]],
    constant NaxGemvB4SplitParams& p [[buffer(3)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    int n_tile = int(tgid.x);
    int sp = int(tgid.y);
    int row_base = n_tile * 32;
    if (row_base >= p.n || sp >= p.n_splits) return;
    int nblk = p.k >> 5;
    int chunk = (nblk + p.n_splits - 1) / p.n_splits;
    int b_beg = sp * chunk;
    int b_end = min(nblk, b_beg + chunk);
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
    ulong k_ul = ulong(p.k);
    int b = b_beg + int(wid);
    if (b < b_end) {
        const device uchar* bp = tbase + ulong(b) * 576ul;
        uint4 wv = reinterpret_cast<const device uint4*>(bp)[lane];
        half4 dw = reinterpret_cast<const device half4*>(bp + 512ul)[cy];
        for (; b < b_end; b += 4) {
            uint4 wv_n;
            half4 dw_n;
            if (b + 4 < b_end) {
                const device uchar* bpn = tbase + ulong(b + 4) * 576ul;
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
        ulong p_off = (ulong(sp) * ulong(b_cnt) + ulong(wid)) * ulong(p.n) + ulong(row_base + int(lane));
        part[p_off] = (sm[wid][0][lane] + sm[wid][1][lane]) + (sm[wid][2][lane] + sm[wid][3][lane]);
    }
}

kernel void mtl_nax_gemv_b4_split_reduce(
    const device float* part [[buffer(0)]],
    device float* Y [[buffer(1)]],
    constant NaxGemvB4SplitParams& p [[buffer(2)]],
    uint2 gid [[thread_position_in_grid]]
) {
    int idx4 = int(gid.x);
    int m = int(gid.y);
    int n4 = p.n >> 2;
    if (idx4 >= n4 || m >= p.B) return;
    float4 s = float4(0.0f);
    for (int sp = 0; sp < p.n_splits; ++sp) {
        s += reinterpret_cast<const device float4*>(part + (ulong(sp) * ulong(p.B) + ulong(m)) * ulong(p.n))[idx4];
    }
    reinterpret_cast<device float4*>(Y + ulong(m) * ulong(p.n))[idx4] = s;
}

struct NaxGuActB4Params { int n_ff; int k; int B; int act_kind; };

kernel void mtl_nax_gu_act_q4_tp_b4(
    const device uchar* w_gate [[buffer(0)]],
    const device uchar* w_up [[buffer(1)]],
    const device half* Xh [[buffer(2)]],
    device half* act_h [[buffer(3)]],
    constant NaxGuActB4Params& p [[buffer(4)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    int n_tile = int(tgid.x >> 1);
    int half_hi = int(tgid.x & 1u);
    int row_base = n_tile * 32 + half_hi * 16;
    int t0 = int(tgid.y) * 4;
    int b_cnt = min(4, p.B - t0);
    if (row_base >= p.n_ff || b_cnt <= 0) return;
    int nblk = p.k >> 5;
    ulong tile_bytes = ulong(nblk) * 576ul;
    uint wid = tid >> 5;
    uint lane = tid & 31u;
    int is_up = int(wid >> 2);
    int ks = int(wid & 3u);
    const device uchar* wsrc = is_up ? w_up : w_gate;
    const device uchar* tbase = wsrc + ulong(n_tile) * tile_bytes;
    int cx = int((lane & 1u) | ((lane >> 2u) & 2u));
    int cy = int(((lane >> 1u) & 3u) | ((lane >> 2u) & 4u));
    float a0[2] = {0.0f, 0.0f};
    float a1[2] = {0.0f, 0.0f};
    float a2[2] = {0.0f, 0.0f};
    float a3[2] = {0.0f, 0.0f};
    ulong k_ul = ulong(p.k);
    const device half* Xh_base = Xh + ulong(t0) * k_ul;
    ulong q_off = ulong(lane) * 16ul + ulong(half_hi) * 8ul;
    ulong d_off = 512ul + ulong(cy) * 8ul + ulong(half_hi) * 4ul;
    int chunk = (nblk + 3) >> 2;
    int kb0 = ks * chunk;
    int kb1 = min(nblk, kb0 + chunk);
    if (kb0 < kb1) {
        const device uchar* bp = tbase + ulong(kb0) * 576ul;
        uint2 wv = *reinterpret_cast<const device uint2*>(bp + q_off);
        half2 dw = *reinterpret_cast<const device half2*>(bp + d_off);
        for (int b = kb0; b < kb1; ++b) {
            uint2 wv_n;
            half2 dw_n;
            if (b + 1 < kb1) {
                const device uchar* bpn = tbase + ulong(b + 1) * 576ul;
                wv_n = *reinterpret_cast<const device uint2*>(bpn + q_off);
                dw_n = *reinterpret_cast<const device half2*>(bpn + d_off);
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
            uint w[2] = {wv.x, wv.y};
            float d[2] = {float(dw.x), float(dw.y)};
            #pragma unroll
            for (int q = 0; q < 2; ++q) {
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
    threadgroup float sm[4][8][16];
    #pragma unroll
    for (int q = 0; q < 2; ++q) {
        a0[q] += simd_shuffle_xor(a0[q], 1u); a0[q] += simd_shuffle_xor(a0[q], 8u);
        if (b_cnt > 1) { a1[q] += simd_shuffle_xor(a1[q], 1u); a1[q] += simd_shuffle_xor(a1[q], 8u); }
        if (b_cnt > 2) { a2[q] += simd_shuffle_xor(a2[q], 1u); a2[q] += simd_shuffle_xor(a2[q], 8u); }
        if (b_cnt > 3) { a3[q] += simd_shuffle_xor(a3[q], 1u); a3[q] += simd_shuffle_xor(a3[q], 8u); }
    }
    if (cx == 0) {
        for (int q = 0; q < 2; ++q) {
            sm[0][wid][cy + q * 8] = a0[q];
            if (b_cnt > 1) sm[1][wid][cy + q * 8] = a1[q];
            if (b_cnt > 2) sm[2][wid][cy + q * 8] = a2[q];
            if (b_cnt > 3) sm[3][wid][cy + q * 8] = a3[q];
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (int(wid) < b_cnt && lane < 16u && row_base + int(lane) < p.n_ff) {
        float g = (sm[wid][0][lane] + sm[wid][1][lane]) + (sm[wid][2][lane] + sm[wid][3][lane]);
        float u = (sm[wid][4][lane] + sm[wid][5][lane]) + (sm[wid][6][lane] + sm[wid][7][lane]);
        float yv;
        if (p.act_kind == 3) {
            float gc = min(g, 10.0f);
            float uc = clamp(u, -10.0f, 10.0f);
            yv = (gc / (1.0f + exp(-gc))) * uc;
        } else if (p.act_kind == 1) {
            yv = 0.5f * g * (1.0f + tanh(0.7978845608f * (g + 0.044715f * g * g * g))) * u;
        } else {
            yv = (g / (1.0f + exp(-g))) * u;
        }
        act_h[ulong(t0 + int(wid)) * ulong(p.n_ff) + ulong(row_base + int(lane))] = half(yv);
    }
}

kernel void mtl_nax_gemm_q4_0_tp_i8_pf(
    const device uchar* W [[buffer(0)]],
    const device int8_t* Xi8 [[buffer(1)]],
    device float* Y [[buffer(2)]],
    const device float* sx [[buffer(3)]],
    constant GemmParams& p [[buffer(4)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    ushort lane [[thread_index_in_simdgroup]],
    ushort sg [[simdgroup_index_in_threadgroup]]
) {
    uint gx = uint((p.n + 63) >> 6);
    uint gy = uint((p.B + 63) >> 6);
    uint at = tgid.y * 16u + tgid.x;
    if (at >= gx * gy) return;
    uint2 tile = nax_f16_band2(at, gx, gy);
    int m_sg = int(sg >> 1);
    int n_sg = int(sg & 1);
    int m0 = int(tile.y) * 64 + m_sg * 32;
    int n_tile = int(tile.x) * 2 + n_sg;
    int row_base = n_tile * 32;
    if (m0 >= p.B || row_base >= p.n) return;

    int nblk = p.k >> 5;
    ulong tile_bytes = ulong(nblk) * 576ul;
    const device uchar* tbase = W + ulong(n_tile) * tile_bytes;
    short2 sc = nax_coord(lane);
    int cy = int(sc.y);
    int r_d = int(sc.x) & 4;
    int q_lo = int(sc.x) >> 3;
    int q_hi = q_lo + 2;
    bool has_second = (m0 + 16 < p.B);

    int m00 = min(m0 + cy, p.B - 1);
    int m01 = min(m0 + cy + 8, p.B - 1);
    int m10 = min(m0 + 16 + cy, p.B - 1);
    int m11 = min(m0 + 16 + cy + 8, p.B - 1);
    float s00 = sx[m00];
    float s01 = sx[m01];
    float s10 = has_second ? sx[m10] : 0.0f;
    float s11 = has_second ? sx[m11] : 0.0f;
    ulong off00 = ulong(m00) * ulong(p.k) + ulong(sc.x);
    ulong off01 = ulong(m01) * ulong(p.k) + ulong(sc.x);
    ulong off10 = ulong(m10) * ulong(p.k) + ulong(sc.x);
    ulong off11 = ulong(m11) * ulong(p.k) + ulong(sc.x);

    constexpr auto desc_set = matmul2d_descriptor(16, 32, 16, false, true, false, matmul2d_descriptor::mode::multiply);
    constexpr auto desc_acc = matmul2d_descriptor(16, 32, 16, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc_set, execution_simdgroup> op_set;
    matmul2d<desc_acc, execution_simdgroup> op_acc;
    auto ct_a = op_acc.template get_left_input_cooperative_tensor<int8_t, int8_t, int32_t>();
    auto ct_b = op_acc.template get_right_input_cooperative_tensor<int8_t, int8_t, int32_t>();
    auto t0 = op_acc.template get_destination_cooperative_tensor<nax_unqual_t<decltype(ct_a)>, nax_unqual_t<decltype(ct_b)>, int32_t>();
    auto t1 = op_acc.template get_destination_cooperative_tensor<nax_unqual_t<decltype(ct_a)>, nax_unqual_t<decltype(ct_b)>, int32_t>();

    float cf0[16], cf1[16];
    #pragma unroll
    for (int e = 0; e < 16; ++e) { cf0[e] = 0.0f; cf1[e] = 0.0f; }

    uint4 wv_cur = (nblk > 0) ? reinterpret_cast<const device uint4*>(tbase)[lane] : uint4(0u);
    for (int b = 0; b < nblk; ++b) {
        uint4 cw = wv_cur;
        if (b + 1 < nblk) {
            wv_cur = reinterpret_cast<const device uint4*>(tbase + ulong(b + 1) * 576ul)[lane];
        }
        uint w[4] = {cw.x, cw.y, cw.z, cw.w};
        ulong k0 = ulong(b) * 32ul;

        #pragma unroll
        for (int q = 0; q < 4; ++q) {
            char4 lo = char4(as_type<uchar4>(w[q] & 0x0f0f0f0fu)) - char4(8);
            ct_b[q * 4 + 0] = lo.x; ct_b[q * 4 + 1] = lo.y; ct_b[q * 4 + 2] = lo.z; ct_b[q * 4 + 3] = lo.w;
        }
        {
            char4 a0 = *reinterpret_cast<const device char4*>(Xi8 + off00 + k0);
            char4 a1 = *reinterpret_cast<const device char4*>(Xi8 + off01 + k0);
            ct_a[0] = a0.x; ct_a[1] = a0.y; ct_a[2] = a0.z; ct_a[3] = a0.w;
            ct_a[4] = a1.x; ct_a[5] = a1.y; ct_a[6] = a1.z; ct_a[7] = a1.w;
            op_set.run(ct_a, ct_b, t0);
        }
        if (has_second) {
            char4 a0 = *reinterpret_cast<const device char4*>(Xi8 + off10 + k0);
            char4 a1 = *reinterpret_cast<const device char4*>(Xi8 + off11 + k0);
            ct_a[0] = a0.x; ct_a[1] = a0.y; ct_a[2] = a0.z; ct_a[3] = a0.w;
            ct_a[4] = a1.x; ct_a[5] = a1.y; ct_a[6] = a1.z; ct_a[7] = a1.w;
            op_set.run(ct_a, ct_b, t1);
        }

        ulong k1 = k0 + 16ul;
        #pragma unroll
        for (int q = 0; q < 4; ++q) {
            char4 hi = char4(as_type<uchar4>((w[q] >> 4) & 0x0f0f0f0fu)) - char4(8);
            ct_b[q * 4 + 0] = hi.x; ct_b[q * 4 + 1] = hi.y; ct_b[q * 4 + 2] = hi.z; ct_b[q * 4 + 3] = hi.w;
        }
        {
            char4 a0 = *reinterpret_cast<const device char4*>(Xi8 + off00 + k1);
            char4 a1 = *reinterpret_cast<const device char4*>(Xi8 + off01 + k1);
            ct_a[0] = a0.x; ct_a[1] = a0.y; ct_a[2] = a0.z; ct_a[3] = a0.w;
            ct_a[4] = a1.x; ct_a[5] = a1.y; ct_a[6] = a1.z; ct_a[7] = a1.w;
            op_acc.run(ct_a, ct_b, t0);
        }
        if (has_second) {
            char4 a0 = *reinterpret_cast<const device char4*>(Xi8 + off10 + k1);
            char4 a1 = *reinterpret_cast<const device char4*>(Xi8 + off11 + k1);
            ct_a[0] = a0.x; ct_a[1] = a0.y; ct_a[2] = a0.z; ct_a[3] = a0.w;
            ct_a[4] = a1.x; ct_a[5] = a1.y; ct_a[6] = a1.z; ct_a[7] = a1.w;
            op_acc.run(ct_a, ct_b, t1);
        }

        const device half* dp = reinterpret_cast<const device half*>(tbase + ulong(b) * 576ul + 512ul);
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            float dlo = float(dp[(r_d + j) * 4 + q_lo]);
            float dhi = float(dp[(r_d + j) * 4 + q_hi]);
            cf0[j] = fma(dlo, float(t0[j]), cf0[j]);
            cf0[4 + j] = fma(dlo, float(t0[4 + j]), cf0[4 + j]);
            cf0[8 + j] = fma(dhi, float(t0[8 + j]), cf0[8 + j]);
            cf0[12 + j] = fma(dhi, float(t0[12 + j]), cf0[12 + j]);
            if (has_second) {
                cf1[j] = fma(dlo, float(t1[j]), cf1[j]);
                cf1[4 + j] = fma(dlo, float(t1[4 + j]), cf1[4 + j]);
                cf1[8 + j] = fma(dhi, float(t1[8 + j]), cf1[8 + j]);
                cf1[12 + j] = fma(dhi, float(t1[12 + j]), cf1[12 + j]);
            }
        }
    }

    auto store_row = [&](int gm, float sv, float v0, float v1, float v2, float v3, float v8, float v9, float v10, float v11) {
        if (gm >= p.B) return;
        int c0 = row_base + int(sc.x);
        int c1 = row_base + 16 + int(sc.x);
        if (c0 + 4 <= p.n) {
            *reinterpret_cast<device float4*>(Y + ulong(gm) * ulong(p.n) + ulong(c0)) = float4(v0, v1, v2, v3) * sv;
        } else {
            float arr[4] = {v0 * sv, v1 * sv, v2 * sv, v3 * sv};
            for (int j = 0; j < 4; ++j) if (c0 + j < p.n) Y[ulong(gm) * ulong(p.n) + ulong(c0 + j)] = arr[j];
        }
        if (c1 + 4 <= p.n) {
            *reinterpret_cast<device float4*>(Y + ulong(gm) * ulong(p.n) + ulong(c1)) = float4(v8, v9, v10, v11) * sv;
        } else {
            float arr[4] = {v8 * sv, v9 * sv, v10 * sv, v11 * sv};
            for (int j = 0; j < 4; ++j) if (c1 + j < p.n) Y[ulong(gm) * ulong(p.n) + ulong(c1 + j)] = arr[j];
        }
    };
    store_row(m0 + cy, s00, cf0[0], cf0[1], cf0[2], cf0[3], cf0[8], cf0[9], cf0[10], cf0[11]);
    store_row(m0 + cy + 8, s01, cf0[4], cf0[5], cf0[6], cf0[7], cf0[12], cf0[13], cf0[14], cf0[15]);
    if (has_second) {
        store_row(m0 + 16 + cy, s10, cf1[0], cf1[1], cf1[2], cf1[3], cf1[8], cf1[9], cf1[10], cf1[11]);
        store_row(m0 + 16 + cy + 8, s11, cf1[4], cf1[5], cf1[6], cf1[7], cf1[12], cf1[13], cf1[14], cf1[15]);
    }
}
