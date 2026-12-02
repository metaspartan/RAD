struct Df2ConvF16Params { int n_embd; int block_size; int group_size; int side; int n_tokens; };
struct Df2QkvTpParams { int k_dim; int q_dim; int kv_dim; int B; };
struct Df2GuTpParams { int n_ff; int k_dim; int B; };
struct Df2ProjConvAddTpParams { int n_embd; int k_dim; int group_size; int side; int B; int block_size; };

kernel void mtl_nax_dflash2_conv_f16(
    const device float* hidden [[buffer(0)]],
    const device float* dynamic [[buffer(1)]],
    const device float* base_kernel [[buffer(2)]],
    device half* out_f16 [[buffer(3)]],
    constant Df2ConvF16Params& p [[buffer(4)]],
    uint2 gid [[thread_position_in_grid]]
) {
    int c = int(gid.x);
    int bt = int(gid.y);
    if (c >= p.n_embd || bt >= p.n_tokens) return;
    int pos_in_blk = bt % p.block_size;
    int n_groups = p.n_embd / p.group_size;
    int g = c / p.group_size;
    const device float* dyn_t = dynamic + ulong(bt) * ulong(4 * n_groups) + ulong(p.side * 2 * n_groups);
    const device float* base_s = base_kernel + ulong(p.side * 2 * p.n_embd);
    float w0 = base_s[c] + dyn_t[g];
    float w1 = base_s[p.n_embd + c] + dyn_t[n_groups + g];
    float v0 = hidden[ulong(bt) * ulong(p.n_embd) + ulong(c)];
    float v1 = (pos_in_blk > 0) ? hidden[ulong(bt - 1) * ulong(p.n_embd) + ulong(c)] : 0.0f;
    out_f16[ulong(bt) * ulong(p.n_embd) + ulong(c)] = half(w0 * v0 + w1 * v1);
}

kernel void mtl_nax_dflash2_qkv_q4_tp_f16(
    const device uchar* wq [[buffer(0)]],
    const device uchar* wk [[buffer(1)]],
    const device uchar* wv [[buffer(2)]],
    device half* Xh [[buffer(3)]],
    device float* Q [[buffer(4)]],
    device float* K [[buffer(5)]],
    device float* V [[buffer(6)]],
    constant Df2QkvTpParams& p [[buffer(7)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    ushort lane [[thread_index_in_simdgroup]],
    ushort sg [[simdgroup_index_in_threadgroup]]
) {
    int gid0 = int(tgid.x) * 32;
    int m0 = int(tgid.y) * 16;
    int tot = p.q_dim + 2 * p.kv_dim;
    if (gid0 >= tot || m0 >= p.B) return;
    int nt = min(16, p.B - m0);
    const device uchar* W;
    device float* Y;
    int n0, n_out;
    if (gid0 < p.q_dim) { W = wq; Y = Q; n0 = gid0; n_out = p.q_dim; }
    else if (gid0 < p.q_dim + p.kv_dim) { W = wk; Y = K; n0 = gid0 - p.q_dim; n_out = p.kv_dim; }
    else { W = wv; Y = V; n0 = gid0 - p.q_dim - p.kv_dim; n_out = p.kv_dim; }

    int n_tile = n0 >> 5;
    int nblk = p.k_dim >> 5;
    ulong tile_bytes = ulong(nblk) * 576ul;
    const device uchar* tbase = W + ulong(n_tile) * tile_bytes;
    int cy = int(((lane >> 1u) & 3u) | ((lane >> 2u) & 4u));

    tensor<device half, dextents<int, 2>, tensor_inline> tA(Xh, dextents<int, 2>(p.k_dim, p.B + 64));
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
        for (; b < nblk; b += 2) {
            uint4 wv_n;
            half4 dw_n;
            if (b + 2 < nblk) {
                const device uchar* bpn = tbase + ulong(b + 2) * 576ul;
                wv_n = reinterpret_cast<const device uint4*>(bpn)[lane];
                dw_n = reinterpret_cast<const device half4*>(bpn + 512ul)[cy];
            }
            uint w[4] = {wv_u.x, wv_u.y, wv_u.z, wv_u.w};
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
            auto sA = tA.slice(b * 32, m0);
            op.run(sA, ct_b, acc);
            wv_u = wv_n;
            dw = dw_n;
        }
    }

    threadgroup float sm_p[2][16 * 32];
    tensor<threadgroup float, dextents<int, 2>, tensor_inline> tS(&sm_p[sg][0], dextents<int, 2>(32, 16));
    acc.store(tS);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (n0 + int(lane) < n_out) {
        for (int lm = int(sg); lm < nt; lm += 2) {
            Y[ulong(m0 + lm) * ulong(n_out) + ulong(n0 + int(lane))] = sm_p[0][lm * 32 + int(lane)] + sm_p[1][lm * 32 + int(lane)];
        }
    }
}

kernel void mtl_nax_dflash2_gu_swiglu_q4_tp_f16(
    const device uchar* wg [[buffer(0)]],
    const device uchar* wu [[buffer(1)]],
    device half* Xh [[buffer(2)]],
    device half* out_f16 [[buffer(3)]],
    constant Df2GuTpParams& p [[buffer(4)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    ushort lane [[thread_index_in_simdgroup]],
    ushort sg [[simdgroup_index_in_threadgroup]]
) {
    int n_tile = int(tgid.x);
    int n0 = n_tile * 32;
    int m0 = int(tgid.y) * 16;
    if (n0 >= p.n_ff || m0 >= p.B) return;
    int nt = min(16, p.B - m0);
    int nblk = p.k_dim >> 5;
    ulong tile_bytes = ulong(nblk) * 576ul;
    const device uchar* tbase = ((sg < 2) ? wg : wu) + ulong(n_tile) * tile_bytes;
    int cy = int(((lane >> 1u) & 3u) | ((lane >> 2u) & 4u));

    tensor<device half, dextents<int, 2>, tensor_inline> tA(Xh, dextents<int, 2>(p.k_dim, p.B + 64));
    constexpr auto desc = matmul2d_descriptor(16, 32, 32, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroup> op;
    auto ct_b = op.template get_right_input_cooperative_tensor<half, half, float>();
    auto acc = op.template get_destination_cooperative_tensor<nax_unqual_t<decltype(tA)>, nax_unqual_t<decltype(ct_b)>, float>();
    for (ushort e = 0; e < acc.get_capacity(); ++e) acc[e] = 0.0f;

    int b = int(sg & 1u);
    if (b < nblk) {
        const device uchar* bp = tbase + ulong(b) * 576ul;
        uint4 wv_u = reinterpret_cast<const device uint4*>(bp)[lane];
        half4 dw = reinterpret_cast<const device half4*>(bp + 512ul)[cy];
        for (; b < nblk; b += 2) {
            uint4 wv_n;
            half4 dw_n;
            if (b + 2 < nblk) {
                const device uchar* bpn = tbase + ulong(b + 2) * 576ul;
                wv_n = reinterpret_cast<const device uint4*>(bpn)[lane];
                dw_n = reinterpret_cast<const device half4*>(bpn + 512ul)[cy];
            }
            uint w[4] = {wv_u.x, wv_u.y, wv_u.z, wv_u.w};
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
            auto sA = tA.slice(b * 32, m0);
            op.run(sA, ct_b, acc);
            wv_u = wv_n;
            dw = dw_n;
        }
    }

    threadgroup float sm_g[4][16 * 32];
    tensor<threadgroup float, dextents<int, 2>, tensor_inline> tS(&sm_g[sg][0], dextents<int, 2>(32, 16));
    acc.store(tS);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (n0 + int(lane) < p.n_ff) {
        for (int lm = int(sg); lm < nt; lm += 4) {
            int idx = lm * 32 + int(lane);
            float g = sm_g[0][idx] + sm_g[1][idx];
            float u = sm_g[2][idx] + sm_g[3][idx];
            out_f16[ulong(m0 + lm) * ulong(p.n_ff) + ulong(n0 + int(lane))] = half((g / (1.0f + exp(-g))) * u);
        }
    }
}

kernel void mtl_nax_dflash2_proj_conv_add_q4_tp_f16(
    const device uchar* W [[buffer(0)]],
    device half* Xh [[buffer(1)]],
    const device float* dynamic [[buffer(2)]],
    const device float* base_kernel [[buffer(3)]],
    device float* x_inout [[buffer(4)]],
    constant Df2ProjConvAddTpParams& p [[buffer(5)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    ushort lane [[thread_index_in_simdgroup]],
    ushort sg [[simdgroup_index_in_threadgroup]]
) {
    int n_tile = int(tgid.x);
    int n0 = n_tile * 32;
    int m0 = int(tgid.y) * 16;
    if (n0 >= p.n_embd || m0 >= p.B) return;
    int nt = min(16, p.B - m0);
    int nblk = p.k_dim >> 5;
    ulong tile_bytes = ulong(nblk) * 576ul;
    const device uchar* tbase = W + ulong(n_tile) * tile_bytes;
    int cy = int(((lane >> 1u) & 3u) | ((lane >> 2u) & 4u));

    tensor<device half, dextents<int, 2>, tensor_inline> tA(Xh, dextents<int, 2>(p.k_dim, p.B + 64));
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
            uint4 wv_n;
            half4 dw_n;
            if (b + 4 < nblk) {
                const device uchar* bpn = tbase + ulong(b + 4) * 576ul;
                wv_n = reinterpret_cast<const device uint4*>(bpn)[lane];
                dw_n = reinterpret_cast<const device half4*>(bpn + 512ul)[cy];
            }
            uint w[4] = {wv_u.x, wv_u.y, wv_u.z, wv_u.w};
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
            auto sA = tA.slice(b * 32, m0);
            op.run(sA, ct_b, acc);
            wv_u = wv_n;
            dw = dw_n;
        }
    }

    threadgroup float sm_p[4][16 * 32];
    tensor<threadgroup float, dextents<int, 2>, tensor_inline> tS(&sm_p[sg][0], dextents<int, 2>(32, 16));
    acc.store(tS);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0 && n0 + int(lane) < p.n_embd) {
        int row = n0 + int(lane);
        int n_groups = p.n_embd / p.group_size;
        int g = row / p.group_size;
        const device float* base_s = base_kernel + ulong(p.side * 2 * p.n_embd);
        float b0 = base_s[row];
        float b1 = base_s[p.n_embd + row];
        float prev = 0.0f;
        int bs = (p.block_size > 0) ? p.block_size : 8;
        for (int m = 0; m < nt; ++m) {
            int gm = m0 + m;
            if ((gm % bs) == 0) prev = 0.0f;
            int idx = m * 32 + int(lane);
            float cur = (sm_p[0][idx] + sm_p[1][idx]) + (sm_p[2][idx] + sm_p[3][idx]);
            const device float* dyn_t = dynamic + ulong(gm) * ulong(4 * n_groups) + ulong(p.side * 2 * n_groups);
            float w0 = b0 + dyn_t[g];
            float w1 = b1 + dyn_t[n_groups + g];
            x_inout[ulong(gm) * ulong(p.n_embd) + ulong(row)] += w0 * cur + w1 * prev;
            prev = cur;
        }
    }
}

kernel void mtl_nax_dflash2_qkv_f16(
    device half* wq [[buffer(0)]],
    device half* wk [[buffer(1)]],
    device half* wv [[buffer(2)]],
    device half* Xh [[buffer(3)]],
    device float* Q [[buffer(4)]],
    device float* K [[buffer(5)]],
    device float* V [[buffer(6)]],
    constant Df2QkvTpParams& p [[buffer(7)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    ushort lane [[thread_index_in_simdgroup]],
    ushort sg [[simdgroup_index_in_threadgroup]]
) {
    int gid0 = int(tgid.x) * 32;
    int m0 = int(tgid.y) * 16;
    int tot = p.q_dim + 2 * p.kv_dim;
    if (gid0 >= tot || m0 >= p.B) return;
    int nt = min(16, p.B - m0);
    device half* W;
    device float* Y;
    int n0, n_out;
    if (gid0 < p.q_dim) { W = wq; Y = Q; n0 = gid0; n_out = p.q_dim; }
    else if (gid0 < p.q_dim + p.kv_dim) { W = wk; Y = K; n0 = gid0 - p.q_dim; n_out = p.kv_dim; }
    else { W = wv; Y = V; n0 = gid0 - p.q_dim - p.kv_dim; n_out = p.kv_dim; }

    tensor<device half, dextents<int, 2>, tensor_inline> tA(Xh, dextents<int, 2>(p.k_dim, p.B + 64));
    tensor<device half, dextents<int, 2>, tensor_inline> tB(W, dextents<int, 2>(p.k_dim, n_out));
    constexpr auto desc = matmul2d_descriptor(16, 32, 64, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroup> op;
    auto acc = op.template get_destination_cooperative_tensor<nax_unqual_t<decltype(tA)>, nax_unqual_t<decltype(tB)>, float>();
    for (ushort e = 0; e < acc.get_capacity(); ++e) acc[e] = 0.0f;

    for (int k0 = int(sg) * 64; k0 < p.k_dim; k0 += 128) {
        auto sA = tA.slice(k0, m0);
        auto sB = tB.slice(k0, n0);
        op.run(sA, sB, acc);
    }

    threadgroup float sm_p[2][16 * 32];
    tensor<threadgroup float, dextents<int, 2>, tensor_inline> tS(&sm_p[sg][0], dextents<int, 2>(32, 16));
    acc.store(tS);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (n0 + int(lane) < n_out) {
        for (int lm = int(sg); lm < nt; lm += 2) {
            Y[ulong(m0 + lm) * ulong(n_out) + ulong(n0 + int(lane))] = sm_p[0][lm * 32 + int(lane)] + sm_p[1][lm * 32 + int(lane)];
        }
    }
}

kernel void mtl_nax_dflash2_gu_swiglu_f16(
    device half* wg [[buffer(0)]],
    device half* wu [[buffer(1)]],
    device half* Xh [[buffer(2)]],
    device half* out_f16 [[buffer(3)]],
    constant Df2GuTpParams& p [[buffer(4)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    ushort lane [[thread_index_in_simdgroup]],
    ushort sg [[simdgroup_index_in_threadgroup]]
) {
    int n0 = int(tgid.x) * 32;
    int m0 = int(tgid.y) * 16;
    if (n0 >= p.n_ff || m0 >= p.B) return;
    int nt = min(16, p.B - m0);
    device half* W = (sg < 2) ? wg : wu;

    tensor<device half, dextents<int, 2>, tensor_inline> tA(Xh, dextents<int, 2>(p.k_dim, p.B + 64));
    tensor<device half, dextents<int, 2>, tensor_inline> tB(W, dextents<int, 2>(p.k_dim, p.n_ff));
    constexpr auto desc = matmul2d_descriptor(16, 32, 64, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroup> op;
    auto acc = op.template get_destination_cooperative_tensor<nax_unqual_t<decltype(tA)>, nax_unqual_t<decltype(tB)>, float>();
    for (ushort e = 0; e < acc.get_capacity(); ++e) acc[e] = 0.0f;

    for (int k0 = int(sg & 1u) * 64; k0 < p.k_dim; k0 += 128) {
        auto sA = tA.slice(k0, m0);
        auto sB = tB.slice(k0, n0);
        op.run(sA, sB, acc);
    }

    threadgroup float sm_g[4][16 * 32];
    tensor<threadgroup float, dextents<int, 2>, tensor_inline> tS(&sm_g[sg][0], dextents<int, 2>(32, 16));
    acc.store(tS);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (n0 + int(lane) < p.n_ff) {
        for (int lm = int(sg); lm < nt; lm += 4) {
            int idx = lm * 32 + int(lane);
            float g = sm_g[0][idx] + sm_g[1][idx];
            float u = sm_g[2][idx] + sm_g[3][idx];
            out_f16[ulong(m0 + lm) * ulong(p.n_ff) + ulong(n0 + int(lane))] = half((g / (1.0f + exp(-g))) * u);
        }
    }
}

kernel void mtl_nax_dflash2_proj_conv_add_f16(
    device half* W [[buffer(0)]],
    device half* Xh [[buffer(1)]],
    const device float* dynamic [[buffer(2)]],
    const device float* base_kernel [[buffer(3)]],
    device float* x_inout [[buffer(4)]],
    constant Df2ProjConvAddTpParams& p [[buffer(5)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    ushort lane [[thread_index_in_simdgroup]],
    ushort sg [[simdgroup_index_in_threadgroup]]
) {
    int n0 = int(tgid.x) * 32;
    int m0 = int(tgid.y) * 16;
    if (n0 >= p.n_embd || m0 >= p.B) return;
    int nt = min(16, p.B - m0);

    tensor<device half, dextents<int, 2>, tensor_inline> tA(Xh, dextents<int, 2>(p.k_dim, p.B + 64));
    tensor<device half, dextents<int, 2>, tensor_inline> tB(W, dextents<int, 2>(p.k_dim, p.n_embd));
    constexpr auto desc = matmul2d_descriptor(16, 32, 64, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroup> op;
    auto acc = op.template get_destination_cooperative_tensor<nax_unqual_t<decltype(tA)>, nax_unqual_t<decltype(tB)>, float>();
    for (ushort e = 0; e < acc.get_capacity(); ++e) acc[e] = 0.0f;

    for (int k0 = int(sg) * 64; k0 < p.k_dim; k0 += 256) {
        auto sA = tA.slice(k0, m0);
        auto sB = tB.slice(k0, n0);
        op.run(sA, sB, acc);
    }

    threadgroup float sm_p[4][16 * 32];
    tensor<threadgroup float, dextents<int, 2>, tensor_inline> tS(&sm_p[sg][0], dextents<int, 2>(32, 16));
    acc.store(tS);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0 && n0 + int(lane) < p.n_embd) {
        int row = n0 + int(lane);
        int n_groups = p.n_embd / p.group_size;
        int g = row / p.group_size;
        const device float* base_s = base_kernel + ulong(p.side * 2 * p.n_embd);
        float b0 = base_s[row];
        float b1 = base_s[p.n_embd + row];
        float prev = 0.0f;
        int bs = (p.block_size > 0) ? p.block_size : 8;
        for (int m = 0; m < nt; ++m) {
            int gm = m0 + m;
            if ((gm % bs) == 0) prev = 0.0f;
            int idx = m * 32 + int(lane);
            float cur = (sm_p[0][idx] + sm_p[1][idx]) + (sm_p[2][idx] + sm_p[3][idx]);
            const device float* dyn_t = dynamic + ulong(gm) * ulong(4 * n_groups) + ulong(p.side * 2 * n_groups);
            float w0 = b0 + dyn_t[g];
            float w1 = b1 + dyn_t[n_groups + g];
            x_inout[ulong(gm) * ulong(p.n_embd) + ulong(row)] += w0 * cur + w1 * prev;
            prev = cur;
        }
    }
}

struct Df2SwigluF16Params { int k; int B; };

kernel void mtl_nax_dspark_swiglu_f16(
    const device float* gate [[buffer(0)]],
    const device float* up [[buffer(1)]],
    device half* out_f16 [[buffer(2)]],
    constant Df2SwigluF16Params& p [[buffer(3)]],
    uint gid [[thread_position_in_grid]]
) {
    ulong n = ulong(p.B) * ulong(p.k);
    ulong i = ulong(gid);
    if (i < n) {
        float g = gate[i];
        out_f16[i] = half((g / (1.0f + exp(-g))) * up[i]);
    }
}
