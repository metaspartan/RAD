inline half nax_fp4_ue4m3_h(uchar x) {
    ushort e = ushort(x >> 3) & 0xFu;
    ushort m = ushort(x) & 0x7u;
    half norm = as_type<half>(ushort(((e + 7u) << 10) | (m << 7)));
    half sub = half(m) * half(0.0009765625h);
    return select(select(norm, sub, e == 0u), half(0.0h), x == 0x7Fu);
}

inline half4 nax_fp4_u32_to_h4(uint u) {
    ushort4 n = ushort4(as_type<uchar4>(u));
    ushort4 mag = n & ushort4(7u);
    ushort4 h = select((mag + ushort4(30u)) << 9, mag * ushort4(0x3C00u), mag < ushort4(2u));
    return as_type<half4>(h | ((n & ushort4(8u)) << 12));
}

kernel void mtl_nax_nvfp4_pack_tp(
    const device uchar* src [[buffer(0)]],
    device uchar* dst [[buffer(1)]],
    constant ConvQ4TpParams& p [[buffer(2)]],
    uint gid [[thread_position_in_grid]]
) {
    ulong total = p.n_rows * ulong(p.nblk);
    if (ulong(gid) >= total) return;
    ulong row = ulong(gid) / ulong(p.nblk);
    int b_nv = int(ulong(gid) % ulong(p.nblk));
    int nblk_q4 = p.nblk * 2;
    ulong n_tile = row >> 5;
    int r_in = int(row & 31ul);
    int q = r_in >> 3;
    int cy = r_in & 7;
    const device uchar* sp = src + ulong(gid) * 36ul;
    for (int half_idx = 0; half_idx < 2; ++half_idx) {
        int sb_lo = half_idx * 2;
        int sb_hi = sb_lo + 1;
        const device uchar* qlo = sp + 4 + sb_lo * 8;
        const device uchar* qhi = sp + 4 + sb_hi * 8;
        uchar nlo[16], nhi[16];
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            nlo[i] = qlo[i] & 0xFu;
            nlo[4 + i] = qlo[i + 4] & 0xFu;
            nlo[8 + i] = qlo[i] >> 4;
            nlo[12 + i] = qlo[i + 4] >> 4;
            nhi[i] = qhi[i] & 0xFu;
            nhi[4 + i] = qhi[i + 4] & 0xFu;
            nhi[8 + i] = qhi[i] >> 4;
            nhi[12 + i] = qhi[i + 4] >> 4;
        }
        int b_q4 = b_nv * 2 + half_idx;
        device uchar* bp = dst + (n_tile * ulong(nblk_q4) + ulong(b_q4)) * 576ul;
        bp[512 + cy * 4 + q] = sp[sb_lo];
        bp[544 + cy * 4 + q] = sp[sb_hi];
        #pragma unroll
        for (int cx = 0; cx < 4; ++cx) {
            uchar c0 = nlo[cx * 4 + 0] | (nhi[cx * 4 + 0] << 4);
            uchar c1 = nlo[cx * 4 + 1] | (nhi[cx * 4 + 1] << 4);
            uchar c2 = nlo[cx * 4 + 2] | (nhi[cx * 4 + 2] << 4);
            uchar c3 = nlo[cx * 4 + 3] | (nhi[cx * 4 + 3] << 4);
            uint w = uint(c0) | (uint(c1) << 8) | (uint(c2) << 16) | (uint(c3) << 24);
            uint ln = nax_tp_lane_of(cx, cy);
            reinterpret_cast<device uint*>(bp)[ln * 4u + uint(q)] = w;
        }
    }
}

kernel void mtl_nax_moe_gather_f32_to_f16(
    const device float* x_f32 [[buffer(0)]],
    const device int* tok_sorted [[buffer(1)]],
    device half* x_sorted [[buffer(2)]],
    constant NaxMoeGatherF16Params& p [[buffer(3)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    int r = int(tgid);
    if (r >= p.n_routes) return;
    int t = tok_sorted[r];
    int k4 = p.k >> 2;
    const device float4* src = reinterpret_cast<const device float4*>(x_f32 + ulong(t) * ulong(p.k));
    device half4* dst = reinterpret_cast<device half4*>(x_sorted + ulong(r) * ulong(p.k));
    for (int i = int(tid); i < k4; i += 128) dst[i] = half4(src[i]);
}

kernel void mtl_nax_moe_gu_b1_nvfp4_tp(
    const device uchar* W [[buffer(0)]],
    const device float* scales [[buffer(1)]],
    const device q8_1_blk* xq [[buffer(2)]],
    const device int* itop [[buffer(3)]],
    device uchar* out_buf [[buffer(4)]],
    constant MoeGuParams& p [[buffer(5)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    int slot = int(tgid.y);
    int n_tile = int(tgid.x);
    int row_base = n_tile * 32;
    if (slot >= p.n_used || row_base >= p.n_ff) return;
    int exp_id = itop[slot];
    int nblk_k = p.k >> 5;
    int n_tiles_ff = p.n_ff >> 5;
    float sc = p.has_scales ? scales[exp_id] : 1.0f;
    ulong tile_bytes = ulong(nblk_k) * 576ul;
    ulong exp_tiles = ulong(2 * n_tiles_ff);
    const device uchar* gbase = W + (ulong(exp_id) * exp_tiles + ulong(n_tile)) * tile_bytes;
    const device uchar* ubase = gbase + ulong(n_tiles_ff) * tile_bytes;

    uint wid = tid >> 5;
    uint lane = tid & 31u;
    int cx = int((lane & 1u) | ((lane >> 2u) & 2u));
    int cy = int(((lane >> 1u) & 3u) | ((lane >> 2u) & 4u));
    uint half_w = wid & 3u;
    uint is_up = wid >> 2;
    const device uchar* wbase = (is_up == 0u) ? gbase : ubase;

    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    for (int b = int(half_w); b < nblk_k; b += 4) {
        const device uchar* bp = wbase + ulong(b) * 576ul;
        uint4 wv = reinterpret_cast<const device uint4*>(bp)[lane];
        uchar4 slo = reinterpret_cast<const device uchar4*>(bp + 512ul)[cy];
        uchar4 shi = reinterpret_cast<const device uchar4*>(bp + 544ul)[cy];
        const device q8_1_blk& xb = xq[b];
        float4 qlo = float4(xb.q[cx]);
        float4 qhi = float4(xb.q[4 + cx]);
        float xd = xb.d;
        uint w[4] = {wv.x, wv.y, wv.z, wv.w};
        uchar dl_u[4] = {slo.x, slo.y, slo.z, slo.w};
        uchar dh_u[4] = {shi.x, shi.y, shi.z, shi.w};
        #pragma unroll
        for (int q = 0; q < 4; ++q) {
            float4 lo = float4(nax_fp4_u32_to_h4(w[q] & 0x0f0f0f0fu));
            float4 hi = float4(nax_fp4_u32_to_h4((w[q] >> 4) & 0x0f0f0f0fu));
            float dl = float(nax_fp4_ue4m3_h(dl_u[q])) * xd;
            float dh = float(nax_fp4_ue4m3_h(dh_u[q])) * xd;
            acc[q] = fma(dl, dot(lo, qlo), fma(dh, dot(hi, qhi), acc[q]));
        }
    }
    #pragma unroll
    for (int q = 0; q < 4; ++q) {
        acc[q] += simd_shuffle_xor(acc[q], 1u);
        acc[q] += simd_shuffle_xor(acc[q], 8u);
    }
    threadgroup float sm[2][4][32];
    if (cx == 0) {
        for (int q = 0; q < 4; ++q) sm[is_up][half_w][cy + q * 8] = acc[q];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid < 32u) {
        float g = (sm[0][0][tid] + sm[0][1][tid] + sm[0][2][tid] + sm[0][3][tid]) * sc;
        float u = (sm[1][0][tid] + sm[1][1][tid] + sm[1][2][tid] + sm[1][3][tid]) * sc;
        float v = nax_moe_situ(g, u, p.beta, p.lb);
        if (p.to_q8) {
            device q8_1_blk* dst = reinterpret_cast<device q8_1_blk*>(out_buf) + ulong(slot) * ulong(n_tiles_ff) + ulong(n_tile);
            nax_store_q8_1_from_simd(v, tid, dst);
        } else {
            reinterpret_cast<device float*>(out_buf)[ulong(slot) * ulong(p.n_ff) + ulong(row_base + int(tid))] = v;
        }
    }
}

kernel void mtl_nax_moe_dn_b1_nvfp4_tp(
    const device uchar* W [[buffer(0)]],
    const device float* scales [[buffer(1)]],
    const device q8_1_blk* act_q [[buffer(2)]],
    const device int* itop [[buffer(3)]],
    const device float* wtop [[buffer(4)]],
    const device float* conv_w [[buffer(5)]],
    device float* hist [[buffer(6)]],
    const device float* ffn_inp [[buffer(7)]],
    device float* out [[buffer(8)]],
    constant MoeDnParams& p [[buffer(9)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    int n_tile = int(tgid);
    int row_base = n_tile * 32;
    if (row_base >= p.n_embd) return;
    int nblk_ff = p.n_ff >> 5;
    int n_tiles_e = p.n_embd >> 5;
    ulong tile_bytes = ulong(nblk_ff) * 576ul;
    uint wid = tid >> 5;
    uint lane = tid & 31u;
    int cx = int((lane & 1u) | ((lane >> 2u) & 2u));
    int cy = int(((lane >> 1u) & 3u) | ((lane >> 2u) & 4u));

    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    for (int s = int(wid); s < p.n_used; s += 4) {
        int exp_id = itop[s];
        float wt = wtop[s] * (p.has_scales ? scales[exp_id] : 1.0f);
        const device uchar* tbase = W + (ulong(exp_id) * ulong(n_tiles_e) + ulong(n_tile)) * tile_bytes;
        const device q8_1_blk* xqs = act_q + ulong(s) * ulong(nblk_ff);
        float ea[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        for (int b = 0; b < nblk_ff; ++b) {
            const device uchar* bp = tbase + ulong(b) * 576ul;
            uint4 wv = reinterpret_cast<const device uint4*>(bp)[lane];
            uchar4 slo = reinterpret_cast<const device uchar4*>(bp + 512ul)[cy];
            uchar4 shi = reinterpret_cast<const device uchar4*>(bp + 544ul)[cy];
            const device q8_1_blk& xb = xqs[b];
            float4 qlo = float4(xb.q[cx]);
            float4 qhi = float4(xb.q[4 + cx]);
            float xd = xb.d;
            uint w[4] = {wv.x, wv.y, wv.z, wv.w};
            uchar dl_u[4] = {slo.x, slo.y, slo.z, slo.w};
            uchar dh_u[4] = {shi.x, shi.y, shi.z, shi.w};
            #pragma unroll
            for (int q = 0; q < 4; ++q) {
                float4 lo = float4(nax_fp4_u32_to_h4(w[q] & 0x0f0f0f0fu));
                float4 hi = float4(nax_fp4_u32_to_h4((w[q] >> 4) & 0x0f0f0f0fu));
                float dl = float(nax_fp4_ue4m3_h(dl_u[q])) * xd;
                float dh = float(nax_fp4_ue4m3_h(dh_u[q])) * xd;
                ea[q] = fma(dl, dot(lo, qlo), fma(dh, dot(hi, qhi), ea[q]));
            }
        }
        #pragma unroll
        for (int q = 0; q < 4; ++q) acc[q] = fma(wt, ea[q], acc[q]);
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
        int c = row_base + int(tid);
        float x = sm[0][tid] + sm[1][tid] + sm[2][tid] + sm[3][tid];
        if (p.has_conv) {
            device float* hc = hist + ulong(c) * 3ul;
            const device float* wc = conv_w + ulong(c) * 4ul;
            float y = x + wc[0] * hc[0] + wc[1] * hc[1] + wc[2] * hc[2] + wc[3] * x;
            hc[0] = hc[1]; hc[1] = hc[2]; hc[2] = x;
            out[c] = ffn_inp[c] + y * rsqrt(5.0f);
        } else {
            out[c] = x;
        }
    }
}

kernel void mtl_nax_moe_gu_grouped_nvfp4_tp(
    const device uchar* W [[buffer(0)]],
    const device float* scales [[buffer(1)]],
    device half* x_sorted [[buffer(2)]],
    const device int* exp_counts [[buffer(3)]],
    const device int* exp_offsets [[buffer(4)]],
    device half* act_sorted [[buffer(5)]],
    constant MoeGuParams& p [[buffer(6)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    ushort lane [[thread_index_in_simdgroup]],
    ushort sg [[simdgroup_index_in_threadgroup]]
) {
    int exp_id = exp_counts[128 + int(tgid.y)];
    if (exp_id < 0) return;
    int cnt = exp_counts[exp_id];
    int t0 = int(tgid.z) * 16;
    if (cnt == 0 || t0 >= cnt) return;
    int nt = min(16, cnt - t0);
    int m0 = exp_offsets[exp_id] + t0;

    int n_tile = int(tgid.x);
    int row_base = n_tile * 32;
    if (row_base >= p.n_ff) return;
    int nblk_k = p.k >> 5;
    int n_tiles_ff = p.n_ff >> 5;
    float sc = p.has_scales ? scales[exp_id] : 1.0f;
    ulong tile_bytes = ulong(nblk_k) * 576ul;
    ulong exp_tiles = ulong(2 * n_tiles_ff);
    const device uchar* tbase = W + (ulong(exp_id) * exp_tiles + ulong(n_tile + int(sg) * n_tiles_ff)) * tile_bytes;
    int cy = int(((lane >> 1u) & 3u) | ((lane >> 2u) & 4u));

    int n_routes_pad = p.B * p.n_used + 64;
    tensor<device half, dextents<int, 2>, tensor_inline> tA(x_sorted, dextents<int, 2>(p.k, n_routes_pad));
    constexpr auto desc = matmul2d_descriptor(16, 32, 32, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroup> op;
    auto ct_b = op.template get_right_input_cooperative_tensor<half, half, float>();
    auto acc = op.template get_destination_cooperative_tensor<nax_unqual_t<decltype(tA)>, nax_unqual_t<decltype(ct_b)>, float>();
    for (ushort e = 0; e < acc.get_capacity(); ++e) acc[e] = 0.0f;

    for (int b = 0; b < nblk_k; ++b) {
        const device uchar* bp = tbase + ulong(b) * 576ul;
        uint4 wv = reinterpret_cast<const device uint4*>(bp)[lane];
        uchar4 slo = reinterpret_cast<const device uchar4*>(bp + 512ul)[cy];
        uchar4 shi = reinterpret_cast<const device uchar4*>(bp + 544ul)[cy];
        uint w[4] = {wv.x, wv.y, wv.z, wv.w};
        uchar dl_u[4] = {slo.x, slo.y, slo.z, slo.w};
        uchar dh_u[4] = {shi.x, shi.y, shi.z, shi.w};
        #pragma unroll
        for (int q = 0; q < 4; ++q) {
            half4 lo = nax_fp4_u32_to_h4(w[q] & 0x0f0f0f0fu) * nax_fp4_ue4m3_h(dl_u[q]);
            half4 hi = nax_fp4_u32_to_h4((w[q] >> 4) & 0x0f0f0f0fu) * nax_fp4_ue4m3_h(dh_u[q]);
            int pb = q * 4;
            ct_b[pb + 0] = lo.x; ct_b[pb + 1] = lo.y; ct_b[pb + 2] = lo.z; ct_b[pb + 3] = lo.w;
            ct_b[16 + pb + 0] = hi.x; ct_b[16 + pb + 1] = hi.y; ct_b[16 + pb + 2] = hi.z; ct_b[16 + pb + 3] = hi.w;
        }
        auto sA = tA.slice(b * 32, m0);
        op.run(sA, ct_b, acc);
    }

    threadgroup float sm_g[2][16 * 32];
    tensor<threadgroup float, dextents<int, 2>, tensor_inline> tS(&sm_g[sg][0], dextents<int, 2>(32, 16));
    acc.store(tS);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (row_base + int(lane) < p.n_ff) {
        for (int lm = int(sg); lm < nt; lm += 2) {
            float gv = sm_g[0][lm * 32 + int(lane)] * sc;
            float uv = sm_g[1][lm * 32 + int(lane)] * sc;
            act_sorted[ulong(m0 + lm) * ulong(p.n_ff) + ulong(row_base + int(lane))] = half(nax_moe_situ(gv, uv, p.beta, p.lb));
        }
    }
}

kernel void mtl_nax_moe_dn_grouped_nvfp4_tp(
    const device uchar* W [[buffer(0)]],
    device half* act_sorted [[buffer(1)]],
    const device int* exp_counts [[buffer(2)]],
    const device int* exp_offsets [[buffer(3)]],
    const device int* tok_sorted [[buffer(4)]],
    const device int* slot_sorted [[buffer(5)]],
    const device float* wt_sorted [[buffer(6)]],
    device float* y_out [[buffer(7)]],
    constant MoeDnParams& p [[buffer(8)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    ushort lane [[thread_index_in_simdgroup]],
    ushort sg [[simdgroup_index_in_threadgroup]]
) {
    int exp_id = exp_counts[128 + int(tgid.y)];
    if (exp_id < 0) return;
    int cnt = exp_counts[exp_id];
    int t0 = int(tgid.z) * 16;
    if (cnt == 0 || t0 >= cnt) return;
    int nt = min(16, cnt - t0);
    int m0 = exp_offsets[exp_id] + t0;

    int n_tile = int(tgid.x);
    int row_base = n_tile * 32;
    if (row_base >= p.n_embd) return;
    int nblk_ff = p.n_ff >> 5;
    int n_tiles_e = p.n_embd >> 5;
    ulong tile_bytes = ulong(nblk_ff) * 576ul;
    const device uchar* tbase = W + (ulong(exp_id) * ulong(n_tiles_e) + ulong(n_tile)) * tile_bytes;
    int cy = int(((lane >> 1u) & 3u) | ((lane >> 2u) & 4u));

    int n_routes_pad = p.B * p.n_used + 64;
    tensor<device half, dextents<int, 2>, tensor_inline> tA(act_sorted, dextents<int, 2>(p.n_ff, n_routes_pad));
    constexpr auto desc = matmul2d_descriptor(16, 32, 32, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroup> op;
    auto ct_b = op.template get_right_input_cooperative_tensor<half, half, float>();
    auto acc = op.template get_destination_cooperative_tensor<nax_unqual_t<decltype(tA)>, nax_unqual_t<decltype(ct_b)>, float>();
    for (ushort e = 0; e < acc.get_capacity(); ++e) acc[e] = 0.0f;

    for (int b = int(sg); b < nblk_ff; b += 2) {
        const device uchar* bp = tbase + ulong(b) * 576ul;
        uint4 wv = reinterpret_cast<const device uint4*>(bp)[lane];
        uchar4 slo = reinterpret_cast<const device uchar4*>(bp + 512ul)[cy];
        uchar4 shi = reinterpret_cast<const device uchar4*>(bp + 544ul)[cy];
        uint w[4] = {wv.x, wv.y, wv.z, wv.w};
        uchar dl_u[4] = {slo.x, slo.y, slo.z, slo.w};
        uchar dh_u[4] = {shi.x, shi.y, shi.z, shi.w};
        #pragma unroll
        for (int q = 0; q < 4; ++q) {
            half4 lo = nax_fp4_u32_to_h4(w[q] & 0x0f0f0f0fu) * nax_fp4_ue4m3_h(dl_u[q]);
            half4 hi = nax_fp4_u32_to_h4((w[q] >> 4) & 0x0f0f0f0fu) * nax_fp4_ue4m3_h(dh_u[q]);
            int pb = q * 4;
            ct_b[pb + 0] = lo.x; ct_b[pb + 1] = lo.y; ct_b[pb + 2] = lo.z; ct_b[pb + 3] = lo.w;
            ct_b[16 + pb + 0] = hi.x; ct_b[16 + pb + 1] = hi.y; ct_b[16 + pb + 2] = hi.z; ct_b[16 + pb + 3] = hi.w;
        }
        auto sA = tA.slice(b * 32, m0);
        op.run(sA, ct_b, acc);
    }

    threadgroup float sm_p[2][16 * 32];
    tensor<threadgroup float, dextents<int, 2>, tensor_inline> tS(&sm_p[sg][0], dextents<int, 2>(32, 16));
    acc.store(tS);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    int gn = row_base + int(lane);
    if (gn < p.n_embd) {
        for (int lm = int(sg); lm < nt; lm += 2) {
            int r = m0 + lm;
            float val = (sm_p[0][lm * 32 + int(lane)] + sm_p[1][lm * 32 + int(lane)]) * wt_sorted[r];
            if (p.use_slots) y_out[(ulong(tok_sorted[r]) * ulong(p.n_used) + ulong(slot_sorted[r])) * ulong(p.n_embd) + ulong(gn)] = val;
            else nax_atomic_add_f32(&y_out[ulong(tok_sorted[r]) * ulong(p.n_embd) + ulong(gn)], val);
        }
    }
}

kernel void mtl_nax_moe_gu_prefill_nvfp4_tp(
    const device uchar* W [[buffer(0)]],
    const device float* scales [[buffer(1)]],
    device half* x_sorted [[buffer(2)]],
    const device int* exp_counts [[buffer(3)]],
    const device int* exp_offsets [[buffer(4)]],
    device half* act_sorted [[buffer(5)]],
    constant MoeGuParams& p [[buffer(6)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint3 n_tgs [[threadgroups_per_grid]],
    ushort lane [[thread_index_in_simdgroup]],
    ushort sg [[simdgroup_index_in_threadgroup]]
) {
    int exp_id = exp_counts[128 + int(tgid.y)];
    if (exp_id < 0) return;
    int cnt = exp_counts[exp_id];
    int z_id = int(tgid.z);
    int nz = int(n_tgs.z);
    if (cnt == 0 || z_id * 32 >= cnt) return;
    int off0 = exp_offsets[exp_id];
    int n_tile = int(tgid.x);
    int row_base = n_tile * 32;
    if (row_base >= p.n_ff) return;

    int is_up = int(sg);
    int nblk_k = p.k >> 5;
    int n_tiles_ff = p.n_ff >> 5;
    float sc = p.has_scales ? scales[exp_id] : 1.0f;
    ulong tile_bytes = ulong(nblk_k) * 576ul;
    ulong exp_tiles = ulong(2 * n_tiles_ff);
    const device uchar* tbase = W + (ulong(exp_id) * exp_tiles + ulong(n_tile + is_up * n_tiles_ff)) * tile_bytes;
    int cy = int(((lane >> 1u) & 3u) | ((lane >> 2u) & 4u));

    int n_routes_pad = p.B * p.n_used + 64;
    tensor<device half, dextents<int, 2>, tensor_inline> tA(x_sorted, dextents<int, 2>(p.k, n_routes_pad));
    constexpr auto desc = matmul2d_descriptor(16, 32, 32, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroup> op;
    auto ct_b = op.template get_right_input_cooperative_tensor<half, half, float>();
    auto acc0 = op.template get_destination_cooperative_tensor<nax_unqual_t<decltype(tA)>, nax_unqual_t<decltype(ct_b)>, float>();
    auto acc1 = op.template get_destination_cooperative_tensor<nax_unqual_t<decltype(tA)>, nax_unqual_t<decltype(ct_b)>, float>();

    threadgroup float sm_g[2][32 * 32];

    for (int t0 = z_id * 32; t0 < cnt; t0 += nz * 32) {
        int nt = min(32, cnt - t0);
        bool has_second = (nt > 16);
        int m0 = off0 + t0;
        for (ushort e = 0; e < acc0.get_capacity(); ++e) { acc0[e] = 0.0f; acc1[e] = 0.0f; }

        if (has_second) {
            for (int b = 0; b < nblk_k; ++b) {
                const device uchar* bp = tbase + ulong(b) * 576ul;
                uint4 wv = reinterpret_cast<const device uint4*>(bp)[lane];
                uchar4 slo = reinterpret_cast<const device uchar4*>(bp + 512ul)[cy];
                uchar4 shi = reinterpret_cast<const device uchar4*>(bp + 544ul)[cy];
                uint w[4] = {wv.x, wv.y, wv.z, wv.w};
                uchar dl_u[4] = {slo.x, slo.y, slo.z, slo.w};
                uchar dh_u[4] = {shi.x, shi.y, shi.z, shi.w};
                #pragma unroll
                for (int q = 0; q < 4; ++q) {
                    half4 lo = nax_fp4_u32_to_h4(w[q] & 0x0f0f0f0fu) * nax_fp4_ue4m3_h(dl_u[q]);
                    half4 hi = nax_fp4_u32_to_h4((w[q] >> 4) & 0x0f0f0f0fu) * nax_fp4_ue4m3_h(dh_u[q]);
                    int pb = q * 4;
                    ct_b[pb + 0] = lo.x; ct_b[pb + 1] = lo.y; ct_b[pb + 2] = lo.z; ct_b[pb + 3] = lo.w;
                    ct_b[16 + pb + 0] = hi.x; ct_b[16 + pb + 1] = hi.y; ct_b[16 + pb + 2] = hi.z; ct_b[16 + pb + 3] = hi.w;
                }
                auto sA0 = tA.slice(b * 32, m0);
                auto sA1 = tA.slice(b * 32, m0 + 16);
                op.run(sA0, ct_b, acc0);
                op.run(sA1, ct_b, acc1);
            }
        } else {
            for (int b = 0; b < nblk_k; ++b) {
                const device uchar* bp = tbase + ulong(b) * 576ul;
                uint4 wv = reinterpret_cast<const device uint4*>(bp)[lane];
                uchar4 slo = reinterpret_cast<const device uchar4*>(bp + 512ul)[cy];
                uchar4 shi = reinterpret_cast<const device uchar4*>(bp + 544ul)[cy];
                uint w[4] = {wv.x, wv.y, wv.z, wv.w};
                uchar dl_u[4] = {slo.x, slo.y, slo.z, slo.w};
                uchar dh_u[4] = {shi.x, shi.y, shi.z, shi.w};
                #pragma unroll
                for (int q = 0; q < 4; ++q) {
                    half4 lo = nax_fp4_u32_to_h4(w[q] & 0x0f0f0f0fu) * nax_fp4_ue4m3_h(dl_u[q]);
                    half4 hi = nax_fp4_u32_to_h4((w[q] >> 4) & 0x0f0f0f0fu) * nax_fp4_ue4m3_h(dh_u[q]);
                    int pb = q * 4;
                    ct_b[pb + 0] = lo.x; ct_b[pb + 1] = lo.y; ct_b[pb + 2] = lo.z; ct_b[pb + 3] = lo.w;
                    ct_b[16 + pb + 0] = hi.x; ct_b[16 + pb + 1] = hi.y; ct_b[16 + pb + 2] = hi.z; ct_b[16 + pb + 3] = hi.w;
                }
                auto sA0 = tA.slice(b * 32, m0);
                op.run(sA0, ct_b, acc0);
            }
        }

        tensor<threadgroup float, dextents<int, 2>, tensor_inline> tS0(&sm_g[is_up][0], dextents<int, 2>(32, 16));
        acc0.store(tS0);
        if (has_second) {
            tensor<threadgroup float, dextents<int, 2>, tensor_inline> tS1(&sm_g[is_up][16 * 32], dextents<int, 2>(32, 16));
            acc1.store(tS1);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (row_base + int(lane) < p.n_ff) {
            for (int lm = is_up; lm < nt; lm += 2) {
                float gv = sm_g[0][lm * 32 + int(lane)] * sc;
                float uv = sm_g[1][lm * 32 + int(lane)] * sc;
                act_sorted[ulong(m0 + lm) * ulong(p.n_ff) + ulong(row_base + int(lane))] = half(nax_moe_situ(gv, uv, p.beta, p.lb));
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

kernel void mtl_nax_moe_dn_prefill_nvfp4_tp(
    const device uchar* W [[buffer(0)]],
    device half* act_sorted [[buffer(1)]],
    const device int* exp_counts [[buffer(2)]],
    const device int* exp_offsets [[buffer(3)]],
    const device int* tok_sorted [[buffer(4)]],
    const device int* slot_sorted [[buffer(5)]],
    const device float* wt_sorted [[buffer(6)]],
    device float* y_out [[buffer(7)]],
    constant MoeDnParams& p [[buffer(8)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint3 n_tgs [[threadgroups_per_grid]],
    ushort lane [[thread_index_in_simdgroup]],
    ushort sg [[simdgroup_index_in_threadgroup]]
) {
    int exp_id = exp_counts[128 + int(tgid.y)];
    if (exp_id < 0) return;
    int cnt = exp_counts[exp_id];
    int z_id = int(tgid.z);
    int nz = int(n_tgs.z);
    if (cnt == 0 || z_id * 32 >= cnt) return;
    int off0 = exp_offsets[exp_id];
    int n_tile = int(tgid.x) * 2 + int(sg);
    int row_base = n_tile * 32;
    if (row_base >= p.n_embd) return;

    int nblk_ff = p.n_ff >> 5;
    int n_tiles_e = p.n_embd >> 5;
    ulong tile_bytes = ulong(nblk_ff) * 576ul;
    const device uchar* tbase = W + (ulong(exp_id) * ulong(n_tiles_e) + ulong(n_tile)) * tile_bytes;
    int cy = int(((lane >> 1u) & 3u) | ((lane >> 2u) & 4u));

    int n_routes_pad = p.B * p.n_used + 64;
    tensor<device half, dextents<int, 2>, tensor_inline> tA(act_sorted, dextents<int, 2>(p.n_ff, n_routes_pad));
    constexpr auto desc = matmul2d_descriptor(16, 32, 32, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroup> op;
    auto ct_b = op.template get_right_input_cooperative_tensor<half, half, float>();
    auto acc0 = op.template get_destination_cooperative_tensor<nax_unqual_t<decltype(tA)>, nax_unqual_t<decltype(ct_b)>, float>();
    auto acc1 = op.template get_destination_cooperative_tensor<nax_unqual_t<decltype(tA)>, nax_unqual_t<decltype(ct_b)>, float>();

    threadgroup float sm_o[2][32 * 32];

    for (int t0 = z_id * 32; t0 < cnt; t0 += nz * 32) {
        int nt = min(32, cnt - t0);
        bool has_second = (nt > 16);
        int m0 = off0 + t0;
        for (ushort e = 0; e < acc0.get_capacity(); ++e) { acc0[e] = 0.0f; acc1[e] = 0.0f; }

        if (has_second) {
            for (int b = 0; b < nblk_ff; ++b) {
                const device uchar* bp = tbase + ulong(b) * 576ul;
                uint4 wv = reinterpret_cast<const device uint4*>(bp)[lane];
                uchar4 slo = reinterpret_cast<const device uchar4*>(bp + 512ul)[cy];
                uchar4 shi = reinterpret_cast<const device uchar4*>(bp + 544ul)[cy];
                uint w[4] = {wv.x, wv.y, wv.z, wv.w};
                uchar dl_u[4] = {slo.x, slo.y, slo.z, slo.w};
                uchar dh_u[4] = {shi.x, shi.y, shi.z, shi.w};
                #pragma unroll
                for (int q = 0; q < 4; ++q) {
                    half4 lo = nax_fp4_u32_to_h4(w[q] & 0x0f0f0f0fu) * nax_fp4_ue4m3_h(dl_u[q]);
                    half4 hi = nax_fp4_u32_to_h4((w[q] >> 4) & 0x0f0f0f0fu) * nax_fp4_ue4m3_h(dh_u[q]);
                    int pb = q * 4;
                    ct_b[pb + 0] = lo.x; ct_b[pb + 1] = lo.y; ct_b[pb + 2] = lo.z; ct_b[pb + 3] = lo.w;
                    ct_b[16 + pb + 0] = hi.x; ct_b[16 + pb + 1] = hi.y; ct_b[16 + pb + 2] = hi.z; ct_b[16 + pb + 3] = hi.w;
                }
                auto sA0 = tA.slice(b * 32, m0);
                auto sA1 = tA.slice(b * 32, m0 + 16);
                op.run(sA0, ct_b, acc0);
                op.run(sA1, ct_b, acc1);
            }
        } else {
            for (int b = 0; b < nblk_ff; ++b) {
                const device uchar* bp = tbase + ulong(b) * 576ul;
                uint4 wv = reinterpret_cast<const device uint4*>(bp)[lane];
                uchar4 slo = reinterpret_cast<const device uchar4*>(bp + 512ul)[cy];
                uchar4 shi = reinterpret_cast<const device uchar4*>(bp + 544ul)[cy];
                uint w[4] = {wv.x, wv.y, wv.z, wv.w};
                uchar dl_u[4] = {slo.x, slo.y, slo.z, slo.w};
                uchar dh_u[4] = {shi.x, shi.y, shi.z, shi.w};
                #pragma unroll
                for (int q = 0; q < 4; ++q) {
                    half4 lo = nax_fp4_u32_to_h4(w[q] & 0x0f0f0f0fu) * nax_fp4_ue4m3_h(dl_u[q]);
                    half4 hi = nax_fp4_u32_to_h4((w[q] >> 4) & 0x0f0f0f0fu) * nax_fp4_ue4m3_h(dh_u[q]);
                    int pb = q * 4;
                    ct_b[pb + 0] = lo.x; ct_b[pb + 1] = lo.y; ct_b[pb + 2] = lo.z; ct_b[pb + 3] = lo.w;
                    ct_b[16 + pb + 0] = hi.x; ct_b[16 + pb + 1] = hi.y; ct_b[16 + pb + 2] = hi.z; ct_b[16 + pb + 3] = hi.w;
                }
                auto sA0 = tA.slice(b * 32, m0);
                op.run(sA0, ct_b, acc0);
            }
        }

        tensor<threadgroup float, dextents<int, 2>, tensor_inline> tS0(&sm_o[sg][0], dextents<int, 2>(32, 16));
        acc0.store(tS0);
        if (has_second) {
            tensor<threadgroup float, dextents<int, 2>, tensor_inline> tS1(&sm_o[sg][16 * 32], dextents<int, 2>(32, 16));
            acc1.store(tS1);
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
        int gn = row_base + int(lane);
        if (gn < p.n_embd) {
            for (int lm = 0; lm < nt; ++lm) {
                int r = m0 + lm;
                float val = sm_o[sg][lm * 32 + int(lane)] * wt_sorted[r];
                if (p.use_slots) y_out[(ulong(tok_sorted[r]) * ulong(p.n_used) + ulong(slot_sorted[r])) * ulong(p.n_embd) + ulong(gn)] = val;
                else nax_atomic_add_f32(&y_out[ulong(tok_sorted[r]) * ulong(p.n_embd) + ulong(gn)], val);
            }
        }
    }
}
