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
    ulong tile_bytes = ulong(nblk) * 576ul;
    const device uchar* tbase = W + ulong(n_tile) * tile_bytes;
    threadgroup q8_1_blk smx[96];
    if (int(tid) < nblk) smx[tid] = xq[tid];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint wid = tid >> 5;
    uint lane = tid & 31u;
    int cx = int((lane & 1u) | ((lane >> 2u) & 2u));
    int cy = int(((lane >> 1u) & 3u) | ((lane >> 2u) & 4u));
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    for (int b = int(wid); b < nblk; b += 4) {
        const device uchar* bp = tbase + ulong(b) * 576ul;
        uint4 wv_u = reinterpret_cast<const device uint4*>(bp)[lane];
        half4 dw = reinterpret_cast<const device half4*>(bp + 512ul)[cy];
        threadgroup const q8_1_blk& xb = smx[b];
        short4 qlo = short4(xb.q[cx]);
        short4 qhi = short4(xb.q[4 + cx]);
        float xd = xb.d;
        uint w[4] = {wv_u.x, wv_u.y, wv_u.z, wv_u.w};
        float d[4] = {float(dw.x) * xd, float(dw.y) * xd, float(dw.z) * xd, float(dw.w) * xd};
        #pragma unroll
        for (int q = 0; q < 4; ++q) {
            short4 lo = short4(as_type<uchar4>(w[q] & 0x0f0f0f0fu)) - short4(8);
            short4 hi = short4(as_type<uchar4>((w[q] >> 4) & 0x0f0f0f0fu)) - short4(8);
            short4 prod = lo * qlo + hi * qhi;
            int si = int(prod.x) + int(prod.y) + int(prod.z) + int(prod.w);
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
    uint tgid [[threadgroup_position_in_grid]],
    ushort lane [[thread_index_in_simdgroup]],
    ushort sg [[simdgroup_index_in_threadgroup]]
) {
    int o1 = p.q_dim;
    int o2 = o1 + p.kv_dim;
    int o3 = o2 + p.kv_dim;
    int o4 = o3 + p.r_dim;
    int o5 = o4 + p.q_dim;
    int q4_tgs = (o5 + 31) >> 5;
    if (int(tgid) >= q4_tgs) {
        int tail_row = (int(tgid) - q4_tgs) * 2 + int(sg);
        int tail_tot = p.n_head + 2 * p.dyn_dim;
        if (tail_row >= tail_tot) return;
        const device ushort* Wt;
        const device float* Xt;
        device float* Yt;
        int r_local, n_out;
        if (tail_row < p.n_head) { Wt = wsink; Xt = X0; Yt = S; r_local = tail_row; n_out = p.n_head; }
        else if (tail_row < p.n_head + p.dyn_dim) { Wt = wkdyn; Xt = X1; Yt = Kdyn; r_local = tail_row - p.n_head; n_out = p.dyn_dim; }
        else { Wt = wvdyn; Xt = X2; Yt = Vdyn; r_local = tail_row - p.n_head - p.dyn_dim; n_out = p.dyn_dim; }
        int k4 = p.k >> 2;
        const device ushort4* w4 = reinterpret_cast<const device ushort4*>(Wt + ulong(r_local) * ulong(p.k));
        float acc[16];
        for (int m = 0; m < p.B; ++m) acc[m] = 0.0f;
        for (int j = int(lane); j < k4; j += 32) {
            ushort4 wu = w4[j];
            float4 wv(as_type<float>(uint(wu.x) << 16), as_type<float>(uint(wu.y) << 16), as_type<float>(uint(wu.z) << 16), as_type<float>(uint(wu.w) << 16));
            for (int m = 0; m < p.B; ++m) {
                const device float4* xm = reinterpret_cast<const device float4*>(Xt + ulong(m) * ulong(p.k));
                acc[m] += dot(wv, xm[j]);
            }
        }
        for (int m = 0; m < p.B; ++m) {
            float s = simd_sum(acc[m]);
            if (lane == 0u) Yt[ulong(m) * ulong(n_out) + ulong(r_local)] = s;
        }
        return;
    }
    int gid0 = int(tgid) * 32;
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
    auto acc = op.template get_destination_cooperative_tensor<decltype(tA), decltype(ct_b), float>();
    for (ushort e = 0; e < acc.get_capacity(); ++e) acc[e] = 0.0f;

    for (int b = int(sg); b < nblk; b += 2) {
        const device uchar* bp = tbase + ulong(b) * 576ul;
        uint4 wv_u = reinterpret_cast<const device uint4*>(bp)[lane];
        half4 dw = reinterpret_cast<const device half4*>(bp + 512ul)[cy];
        uint w[4] = {wv_u.x, wv_u.y, wv_u.z, wv_u.w};
        half d[4] = {dw.x, dw.y, dw.z, dw.w};
        #pragma unroll
        for (int q = 0; q < 4; ++q) {
            half4 lo = (half4(as_type<uchar4>(w[q] & 0x0f0f0f0fu)) - half4(8.0h)) * d[q];
            half4 hi = (half4(as_type<uchar4>((w[q] >> 4) & 0x0f0f0f0fu)) - half4(8.0h)) * d[q];
            int pb = q * 4;
            ct_b[pb + 0] = lo.x; ct_b[pb + 1] = lo.y; ct_b[pb + 2] = lo.z; ct_b[pb + 3] = lo.w;
            ct_b[16 + pb + 0] = hi.x; ct_b[16 + pb + 1] = hi.y; ct_b[16 + pb + 2] = hi.z; ct_b[16 + pb + 3] = hi.w;
        }
        auto sA = tA.slice(b * 32, 0);
        op.run(sA, ct_b, acc);
    }

    threadgroup float sm_p[16][32];
    if (sg == 1) {
        for (ushort e = 0; e < acc.get_capacity(); ++e) {
            if (!acc.is_valid_element(e)) continue;
            auto idx = acc.get_multidimensional_index(e);
            sm_p[idx[1]][idx[0]] = float(acc[e]);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0) {
        for (ushort e = 0; e < acc.get_capacity(); ++e) {
            if (!acc.is_valid_element(e)) continue;
            auto idx = acc.get_multidimensional_index(e);
            int lc = int(idx[0]), lm = int(idx[1]);
            if (lm < p.B && n0 + lc < n_out) {
                Y[ulong(lm) * ulong(n_out) + ulong(n0 + lc)] = float(acc[e]) + sm_p[lm][lc];
            }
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
    threadgroup q8_1_blk smx[96];
    if (int(tid) < nblk) smx[tid] = xq[tid];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint wid = tid >> 5;
    uint lane = tid & 31u;
    int cx = int((lane & 1u) | ((lane >> 2u) & 2u));
    int cy = int(((lane >> 1u) & 3u) | ((lane >> 2u) & 4u));
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    for (int b = int(wid); b < nblk; b += 4) {
        const device uchar* bp = tbase + ulong(b) * 576ul;
        uint4 wv = reinterpret_cast<const device uint4*>(bp)[lane];
        half4 dw = reinterpret_cast<const device half4*>(bp + 512ul)[cy];
        threadgroup const q8_1_blk& xb = smx[b];
        short4 qlo = short4(xb.q[cx]);
        short4 qhi = short4(xb.q[4 + cx]);
        float xd = xb.d;
        uint w[4] = {wv.x, wv.y, wv.z, wv.w};
        float d[4] = {float(dw.x) * xd, float(dw.y) * xd, float(dw.z) * xd, float(dw.w) * xd};
        #pragma unroll
        for (int q = 0; q < 4; ++q) {
            short4 lo = short4(as_type<uchar4>(w[q] & 0x0f0f0f0fu)) - short4(8);
            short4 hi = short4(as_type<uchar4>((w[q] >> 4) & 0x0f0f0f0fu)) - short4(8);
            short4 prod = lo * qlo + hi * qhi;
            int si = int(prod.x) + int(prod.y) + int(prod.z) + int(prod.w);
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
    if (tid < 32u) {
        int row = row_base + int(tid);
        if (row < p.n_embd) {
            float o = sm[0][tid] + sm[1][tid] + sm[2][tid] + sm[3][tid];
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
    auto acc = op.template get_destination_cooperative_tensor<decltype(tA), decltype(ct_b), float>();
    for (ushort e = 0; e < acc.get_capacity(); ++e) acc[e] = 0.0f;

    for (int b = int(sg); b < nblk; b += 2) {
        const device uchar* bp = tbase + ulong(b) * 576ul;
        uint4 wv = reinterpret_cast<const device uint4*>(bp)[lane];
        half4 dw = reinterpret_cast<const device half4*>(bp + 512ul)[cy];
        uint w[4] = {wv.x, wv.y, wv.z, wv.w};
        half d[4] = {dw.x, dw.y, dw.z, dw.w};
        #pragma unroll
        for (int q = 0; q < 4; ++q) {
            half4 lo = (half4(as_type<uchar4>(w[q] & 0x0f0f0f0fu)) - half4(8.0h)) * d[q];
            half4 hi = (half4(as_type<uchar4>((w[q] >> 4) & 0x0f0f0f0fu)) - half4(8.0h)) * d[q];
            int pb = q * 4;
            ct_b[pb + 0] = lo.x; ct_b[pb + 1] = lo.y; ct_b[pb + 2] = lo.z; ct_b[pb + 3] = lo.w;
            ct_b[16 + pb + 0] = hi.x; ct_b[16 + pb + 1] = hi.y; ct_b[16 + pb + 2] = hi.z; ct_b[16 + pb + 3] = hi.w;
        }
        auto sA = tA.slice(b * 32, 0);
        op.run(sA, ct_b, acc);
    }

    threadgroup float sm_c[16][32];
    if (sg == 1) {
        for (ushort e = 0; e < acc.get_capacity(); ++e) {
            if (!acc.is_valid_element(e)) continue;
            auto idx = acc.get_multidimensional_index(e);
            sm_c[idx[1]][idx[0]] = float(acc[e]);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0) {
        for (ushort e = 0; e < acc.get_capacity(); ++e) {
            if (!acc.is_valid_element(e)) continue;
            auto idx = acc.get_multidimensional_index(e);
            sm_c[idx[1]][idx[0]] += float(acc[e]);
        }
    }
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
                float o = sm_c[t][lane];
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

kernel void mtl_nax_wo_conv_res_q4_tp_f16_tree(
    const device uchar* W [[buffer(0)]],
    device half* Xh [[buffer(1)]],
    const device float* conv_w [[buffer(2)]],
    const device float* hist [[buffer(3)]],
    device float* snap [[buffer(4)]],
    const device float* add_src [[buffer(5)]],
    device float* block_dst [[buffer(6)]],
    device float* out [[buffer(7)]],
    const device int* tree_parent [[buffer(8)]],
    constant WoConvResParams& p [[buffer(9)]],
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
    auto acc = op.template get_destination_cooperative_tensor<decltype(tA), decltype(ct_b), float>();
    for (ushort e = 0; e < acc.get_capacity(); ++e) acc[e] = 0.0f;

    for (int b = int(sg); b < nblk; b += 2) {
        const device uchar* bp = tbase + ulong(b) * 576ul;
        uint4 wv = reinterpret_cast<const device uint4*>(bp)[lane];
        half4 dw = reinterpret_cast<const device half4*>(bp + 512ul)[cy];
        uint w[4] = {wv.x, wv.y, wv.z, wv.w};
        half d[4] = {dw.x, dw.y, dw.z, dw.w};
        #pragma unroll
        for (int q = 0; q < 4; ++q) {
            half4 lo = (half4(as_type<uchar4>(w[q] & 0x0f0f0f0fu)) - half4(8.0h)) * d[q];
            half4 hi = (half4(as_type<uchar4>((w[q] >> 4) & 0x0f0f0f0fu)) - half4(8.0h)) * d[q];
            int pb = q * 4;
            ct_b[pb + 0] = lo.x; ct_b[pb + 1] = lo.y; ct_b[pb + 2] = lo.z; ct_b[pb + 3] = lo.w;
            ct_b[16 + pb + 0] = hi.x; ct_b[16 + pb + 1] = hi.y; ct_b[16 + pb + 2] = hi.z; ct_b[16 + pb + 3] = hi.w;
        }
        auto sA = tA.slice(b * 32, 0);
        op.run(sA, ct_b, acc);
    }

    threadgroup float sm_c[16][32];
    if (sg == 1) {
        for (ushort e = 0; e < acc.get_capacity(); ++e) {
            if (!acc.is_valid_element(e)) continue;
            auto idx = acc.get_multidimensional_index(e);
            sm_c[idx[1]][idx[0]] = float(acc[e]);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0) {
        for (ushort e = 0; e < acc.get_capacity(); ++e) {
            if (!acc.is_valid_element(e)) continue;
            auto idx = acc.get_multidimensional_index(e);
            sm_c[idx[1]][idx[0]] += float(acc[e]);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sg == 0) {
        int row = n0 + int(lane);
        if (row < p.n_embd) {
            const device float* hc = hist + ulong(row) * 3ul;
            float rh0 = hc[0], rh1 = hc[1], rh2 = hc[2];
            const device float* wc = conv_w + ulong(row) * 4ul;
            float w0 = wc[0], w1 = wc[1], w2 = wc[2], w3 = wc[3];
            float sc = rsqrt(5.0f);
            ulong e = ulong(p.n_embd);
            ulong e3 = e * 3ul;
            for (int t = 0; t < p.B; ++t) {
                int p1 = tree_parent[t];
                int p2 = (p1 >= 0) ? tree_parent[p1] : -1;
                int p3 = (p2 >= 0) ? tree_parent[p2] : -1;
                float x = sm_c[t][lane];
                float h2 = (p1 >= 0) ? sm_c[p1][lane] : rh2;
                float h1 = (p2 >= 0) ? sm_c[p2][lane] : ((p1 >= 0) ? rh2 : rh1);
                float h0 = (p3 >= 0) ? sm_c[p3][lane] : ((p2 >= 0) ? rh2 : ((p1 >= 0) ? rh1 : rh0));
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
}
