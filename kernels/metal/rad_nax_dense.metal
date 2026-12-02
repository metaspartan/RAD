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
    for (int b = int(wid); b < nblk; b += 4) {
        const device uchar* bp = tbase + ulong(b) * 1088ul;
        uint4 wlo = reinterpret_cast<const device uint4*>(bp)[lane];
        uint4 whi = reinterpret_cast<const device uint4*>(bp + 512ul)[lane];
        half4 dw = reinterpret_cast<const device half4*>(bp + 1024ul)[cy];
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
    uint2 tile = nax_f16_walk16(at, gx, gy);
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
    for (int b = int(wid); b < nblk; b += 4) {
        const device uchar* bp = tbase + ulong(b) * 1088ul;
        uint4 wlo = reinterpret_cast<const device uint4*>(bp)[lane];
        uint4 whi = reinterpret_cast<const device uint4*>(bp + 512ul)[lane];
        half4 dw = reinterpret_cast<const device half4*>(bp + 1024ul)[cy];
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
