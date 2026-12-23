struct NaxLoopCtrlParams { int n_embd; int rank; int max_B; int B; int has_nw; float eps; };

union NaxRouterSm {
    half x[16 * 256];
    float p[4][16 * 32];
};

kernel void mtl_nax_moe_gu_grouped_tp_f16_fast(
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
    int is_up = int(sg >> 1);
    int ks = int(sg & 1);
    const device uchar* tbase = W + (ulong(exp_id) * exp_tiles + ulong(n_tile + is_up * n_tiles_ff)) * tile_bytes;
    int cx = int((lane & 1u) | ((lane >> 2u) & 2u));
    int cy = int(((lane >> 1u) & 3u) | ((lane >> 2u) & 4u));

    threadgroup float sm_g[4][16 * 32];

    if (nt == 1) {
        const device half4* x0 = reinterpret_cast<const device half4*>(x_sorted + ulong(m0) * ulong(p.k));
        float a0[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        int chunk = (nblk_k + 1) >> 1;
        int b0 = ks * chunk;
        int b1 = min(nblk_k, b0 + chunk);
        int b = b0;
        if (b < b1) {
            const device uchar* bp = tbase + ulong(b) * 576ul;
            uint4 wv = reinterpret_cast<const device uint4*>(bp)[lane];
            half4 dw = reinterpret_cast<const device half4*>(bp + 512ul)[cy];
            half4 xl0 = x0[b * 8 + cx];
            half4 xh0 = x0[b * 8 + 4 + cx];
            for (; b < b1; ++b) {
                uint4 wv_next;
                half4 dw_next, xl0_next, xh0_next;
                if (b + 1 < b1) {
                    const device uchar* bpn = tbase + ulong(b + 1) * 576ul;
                    wv_next = reinterpret_cast<const device uint4*>(bpn)[lane];
                    dw_next = reinterpret_cast<const device half4*>(bpn + 512ul)[cy];
                    xl0_next = x0[(b + 1) * 8 + cx];
                    xh0_next = x0[(b + 1) * 8 + 4 + cx];
                }
                half2 h0 = (xl0.xy + xl0.zw) + (xh0.xy + xh0.zw);
                half sx0 = half(-8.0h) * (h0.x + h0.y);
                uint w[4] = {wv.x, wv.y, wv.z, wv.w};
                float d[4] = {float(dw.x), float(dw.y), float(dw.z), float(dw.w)};
                #pragma unroll
                for (int q = 0; q < 4; ++q) {
                    half4 p0 = fma(half4(as_type<uchar4>(w[q] & 0x0f0f0f0fu)), xl0, half4(as_type<uchar4>((w[q] >> 4) & 0x0f0f0f0fu)) * xh0);
                    half2 q0 = p0.xy + p0.zw;
                    a0[q] = fma(d[q], float((q0.x + q0.y) + sx0), a0[q]);
                }
                wv = wv_next; dw = dw_next; xl0 = xl0_next; xh0 = xh0_next;
            }
        }
        #pragma unroll
        for (int q = 0; q < 4; ++q) {
            a0[q] += simd_shuffle_xor(a0[q], 1u);
            a0[q] += simd_shuffle_xor(a0[q], 8u);
        }
        if (cx == 0) {
            for (int q = 0; q < 4; ++q) sm_g[sg][cy + q * 8] = a0[q];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg == 0 && row_base + int(lane) < p.n_ff) {
            float gv = (sm_g[0][lane] + sm_g[1][lane]) * sc;
            float uv = (sm_g[2][lane] + sm_g[3][lane]) * sc;
            act_sorted[ulong(m0) * ulong(p.n_ff) + ulong(row_base + int(lane))] = half(nax_moe_situ(gv, uv, p.beta, p.lb));
        }
        return;
    }

    if (nt == 2) {
        const device half4* x0 = reinterpret_cast<const device half4*>(x_sorted + ulong(m0) * ulong(p.k));
        const device half4* x1 = reinterpret_cast<const device half4*>(x_sorted + ulong(m0 + 1) * ulong(p.k));
        float a0[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        float a1[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        int chunk = (nblk_k + 1) >> 1;
        int b0 = ks * chunk;
        int b1 = min(nblk_k, b0 + chunk);
        int b = b0;
        if (b < b1) {
            const device uchar* bp = tbase + ulong(b) * 576ul;
            uint4 wv = reinterpret_cast<const device uint4*>(bp)[lane];
            half4 dw = reinterpret_cast<const device half4*>(bp + 512ul)[cy];
            half4 xl0 = x0[b * 8 + cx], xh0 = x0[b * 8 + 4 + cx];
            half4 xl1 = x1[b * 8 + cx], xh1 = x1[b * 8 + 4 + cx];
            for (; b < b1; ++b) {
                uint4 wv_next;
                half4 dw_next, xl0_next, xh0_next, xl1_next, xh1_next;
                if (b + 1 < b1) {
                    const device uchar* bpn = tbase + ulong(b + 1) * 576ul;
                    wv_next = reinterpret_cast<const device uint4*>(bpn)[lane];
                    dw_next = reinterpret_cast<const device half4*>(bpn + 512ul)[cy];
                    xl0_next = x0[(b + 1) * 8 + cx]; xh0_next = x0[(b + 1) * 8 + 4 + cx];
                    xl1_next = x1[(b + 1) * 8 + cx]; xh1_next = x1[(b + 1) * 8 + 4 + cx];
                }
                half2 h0 = (xl0.xy + xl0.zw) + (xh0.xy + xh0.zw);
                half2 h1 = (xl1.xy + xl1.zw) + (xh1.xy + xh1.zw);
                half sx0 = half(-8.0h) * (h0.x + h0.y);
                half sx1 = half(-8.0h) * (h1.x + h1.y);
                uint w[4] = {wv.x, wv.y, wv.z, wv.w};
                float d[4] = {float(dw.x), float(dw.y), float(dw.z), float(dw.w)};
                #pragma unroll
                for (int q = 0; q < 4; ++q) {
                    half4 vlo = half4(as_type<uchar4>(w[q] & 0x0f0f0f0fu));
                    half4 vhi = half4(as_type<uchar4>((w[q] >> 4) & 0x0f0f0f0fu));
                    half4 p0 = fma(vlo, xl0, vhi * xh0); half2 q0 = p0.xy + p0.zw; a0[q] = fma(d[q], float((q0.x + q0.y) + sx0), a0[q]);
                    half4 p1 = fma(vlo, xl1, vhi * xh1); half2 q1 = p1.xy + p1.zw; a1[q] = fma(d[q], float((q1.x + q1.y) + sx1), a1[q]);
                }
                wv = wv_next; dw = dw_next;
                xl0 = xl0_next; xh0 = xh0_next; xl1 = xl1_next; xh1 = xh1_next;
            }
        }
        #pragma unroll
        for (int q = 0; q < 4; ++q) {
            a0[q] += simd_shuffle_xor(a0[q], 1u);
            a0[q] += simd_shuffle_xor(a0[q], 8u);
            a1[q] += simd_shuffle_xor(a1[q], 1u);
            a1[q] += simd_shuffle_xor(a1[q], 8u);
        }
        if (cx == 0) {
            for (int q = 0; q < 4; ++q) {
                sm_g[sg][cy + q * 8] = a0[q];
                sm_g[sg][32 + cy + q * 8] = a1[q];
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (row_base + int(lane) < p.n_ff) {
            if (sg == 0) {
                float gv = (sm_g[0][lane] + sm_g[1][lane]) * sc;
                float uv = (sm_g[2][lane] + sm_g[3][lane]) * sc;
                act_sorted[ulong(m0) * ulong(p.n_ff) + ulong(row_base + int(lane))] = half(nax_moe_situ(gv, uv, p.beta, p.lb));
            } else if (sg == 1) {
                float gv = (sm_g[0][32 + lane] + sm_g[1][32 + lane]) * sc;
                float uv = (sm_g[2][32 + lane] + sm_g[3][32 + lane]) * sc;
                act_sorted[ulong(m0 + 1) * ulong(p.n_ff) + ulong(row_base + int(lane))] = half(nax_moe_situ(gv, uv, p.beta, p.lb));
            }
        }
        return;
    }

    if (nt <= 4) {
        const device half4* x0 = reinterpret_cast<const device half4*>(x_sorted + ulong(m0) * ulong(p.k));
        const device half4* x1 = reinterpret_cast<const device half4*>(x_sorted + ulong(m0 + 1) * ulong(p.k));
        const device half4* x2 = reinterpret_cast<const device half4*>(x_sorted + ulong(m0 + 2) * ulong(p.k));
        const device half4* x3 = reinterpret_cast<const device half4*>(x_sorted + ulong(m0 + (nt == 4 ? 3 : 2)) * ulong(p.k));
        float a0[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        float a1[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        float a2[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        float a3[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        int chunk = (nblk_k + 1) >> 1;
        int b0 = ks * chunk;
        int b1 = min(nblk_k, b0 + chunk);
        int b = b0;
        if (b < b1) {
            const device uchar* bp = tbase + ulong(b) * 576ul;
            uint4 wv = reinterpret_cast<const device uint4*>(bp)[lane];
            half4 dw = reinterpret_cast<const device half4*>(bp + 512ul)[cy];
            half4 xl0 = x0[b * 8 + cx], xh0 = x0[b * 8 + 4 + cx];
            half4 xl1 = x1[b * 8 + cx], xh1 = x1[b * 8 + 4 + cx];
            half4 xl2 = x2[b * 8 + cx], xh2 = x2[b * 8 + 4 + cx];
            half4 xl3 = x3[b * 8 + cx], xh3 = x3[b * 8 + 4 + cx];
            for (; b < b1; ++b) {
                uint4 wv_next;
                half4 dw_next, xl0_n, xh0_n, xl1_n, xh1_n, xl2_n, xh2_n, xl3_n, xh3_n;
                if (b + 1 < b1) {
                    const device uchar* bpn = tbase + ulong(b + 1) * 576ul;
                    wv_next = reinterpret_cast<const device uint4*>(bpn)[lane];
                    dw_next = reinterpret_cast<const device half4*>(bpn + 512ul)[cy];
                    int nb = (b + 1) * 8 + cx;
                    xl0_n = x0[nb]; xh0_n = x0[nb + 4];
                    xl1_n = x1[nb]; xh1_n = x1[nb + 4];
                    xl2_n = x2[nb]; xh2_n = x2[nb + 4];
                    xl3_n = x3[nb]; xh3_n = x3[nb + 4];
                }
                half2 h0 = (xl0.xy + xl0.zw) + (xh0.xy + xh0.zw);
                half2 h1 = (xl1.xy + xl1.zw) + (xh1.xy + xh1.zw);
                half2 h2 = (xl2.xy + xl2.zw) + (xh2.xy + xh2.zw);
                half2 h3 = (xl3.xy + xl3.zw) + (xh3.xy + xh3.zw);
                half sx0 = half(-8.0h) * (h0.x + h0.y);
                half sx1 = half(-8.0h) * (h1.x + h1.y);
                half sx2 = half(-8.0h) * (h2.x + h2.y);
                half sx3 = half(-8.0h) * (h3.x + h3.y);
                uint w[4] = {wv.x, wv.y, wv.z, wv.w};
                float d[4] = {float(dw.x), float(dw.y), float(dw.z), float(dw.w)};
                #pragma unroll
                for (int q = 0; q < 4; ++q) {
                    half4 vlo = half4(as_type<uchar4>(w[q] & 0x0f0f0f0fu));
                    half4 vhi = half4(as_type<uchar4>((w[q] >> 4) & 0x0f0f0f0fu));
                    half4 p0 = fma(vlo, xl0, vhi * xh0); half2 q0 = p0.xy + p0.zw; a0[q] = fma(d[q], float((q0.x + q0.y) + sx0), a0[q]);
                    half4 p1 = fma(vlo, xl1, vhi * xh1); half2 q1 = p1.xy + p1.zw; a1[q] = fma(d[q], float((q1.x + q1.y) + sx1), a1[q]);
                    half4 p2 = fma(vlo, xl2, vhi * xh2); half2 q2 = p2.xy + p2.zw; a2[q] = fma(d[q], float((q2.x + q2.y) + sx2), a2[q]);
                    half4 p3 = fma(vlo, xl3, vhi * xh3); half2 q3 = p3.xy + p3.zw; a3[q] = fma(d[q], float((q3.x + q3.y) + sx3), a3[q]);
                }
                wv = wv_next; dw = dw_next;
                xl0 = xl0_n; xh0 = xh0_n; xl1 = xl1_n; xh1 = xh1_n;
                xl2 = xl2_n; xh2 = xh2_n; xl3 = xl3_n; xh3 = xh3_n;
            }
        }
        #pragma unroll
        for (int q = 0; q < 4; ++q) {
            a0[q] += simd_shuffle_xor(a0[q], 1u); a0[q] += simd_shuffle_xor(a0[q], 8u);
            a1[q] += simd_shuffle_xor(a1[q], 1u); a1[q] += simd_shuffle_xor(a1[q], 8u);
            a2[q] += simd_shuffle_xor(a2[q], 1u); a2[q] += simd_shuffle_xor(a2[q], 8u);
            a3[q] += simd_shuffle_xor(a3[q], 1u); a3[q] += simd_shuffle_xor(a3[q], 8u);
        }
        if (cx == 0) {
            for (int q = 0; q < 4; ++q) {
                sm_g[sg][cy + q * 8] = a0[q];
                sm_g[sg][32 + cy + q * 8] = a1[q];
                sm_g[sg][64 + cy + q * 8] = a2[q];
                sm_g[sg][96 + cy + q * 8] = a3[q];
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (int(sg) < nt && row_base + int(lane) < p.n_ff) {
            int off = int(sg) * 32 + int(lane);
            float gv = (sm_g[0][off] + sm_g[1][off]) * sc;
            float uv = (sm_g[2][off] + sm_g[3][off]) * sc;
            act_sorted[ulong(m0 + int(sg)) * ulong(p.n_ff) + ulong(row_base + int(lane))] = half(nax_moe_situ(gv, uv, p.beta, p.lb));
        }
        return;
    }

    int n_routes_pad = p.B * p.n_used + 64;
    tensor<device half, dextents<int, 2>, tensor_inline> tA(x_sorted, dextents<int, 2>(p.k, n_routes_pad));
    constexpr auto desc = matmul2d_descriptor(16, 32, 32, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroup> op;
    auto ct_b = op.template get_right_input_cooperative_tensor<half, half, float>();
    auto acc = op.template get_destination_cooperative_tensor<nax_unqual_t<decltype(tA)>, nax_unqual_t<decltype(ct_b)>, float>();
    int z_stride = int(n_tgs.z) * 16;
    for (; t0 < cnt; t0 += z_stride) {
        nt = min(16, cnt - t0);
        m0 = exp_offsets[exp_id] + t0;
        for (ushort e = 0; e < acc.get_capacity(); ++e) acc[e] = 0.0f;

        int chunk = (nblk_k + 1) >> 1;
        int b0 = ks * chunk;
        int b1 = min(nblk_k, b0 + chunk);
        int b = b0;
        if (b < b1) {
            const device uchar* bp = tbase + ulong(b) * 576ul;
            uint4 wv = reinterpret_cast<const device uint4*>(bp)[lane];
            half4 dw = reinterpret_cast<const device half4*>(bp + 512ul)[cy];
            for (; b < b1; ++b) {
                uint w[4] = {wv.x, wv.y, wv.z, wv.w};
                half d[4] = {dw.x, dw.y, dw.z, dw.w};
                uint4 wv_next;
                half4 dw_next;
                if (b + 1 < b1) {
                    const device uchar* bp_next = tbase + ulong(b + 1) * 576ul;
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
                auto sA = tA.slice(b * 32, m0);
                op.run(sA, ct_b, acc);
                wv = wv_next;
                dw = dw_next;
            }
        }

        tensor<threadgroup float, dextents<int, 2>, tensor_inline> tS(&sm_g[sg][0], dextents<int, 2>(32, 16));
        acc.store(tS);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (row_base + int(lane) < p.n_ff) {
            for (int lm = int(sg); lm < nt; lm += 4) {
                int off = lm * 32 + int(lane);
                float gv = (sm_g[0][off] + sm_g[1][off]) * sc;
                float uv = (sm_g[2][off] + sm_g[3][off]) * sc;
                act_sorted[ulong(m0 + lm) * ulong(p.n_ff) + ulong(row_base + int(lane))] = half(nax_moe_situ(gv, uv, p.beta, p.lb));
            }
        }
        if (t0 + z_stride < cnt) threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

kernel void mtl_nax_moe_dn_grouped_tp_f16_fast(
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
    int cx = int((lane & 1u) | ((lane >> 2u) & 2u));
    int cy = int(((lane >> 1u) & 3u) | ((lane >> 2u) & 4u));

    threadgroup float sm_p[4][16 * 32];

    if (nt == 1) {
        const device half4* x0 = reinterpret_cast<const device half4*>(act_sorted + ulong(m0) * ulong(p.n_ff));
        float a0[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        int chunk = (nblk_ff + 3) >> 2;
        int b0 = int(sg) * chunk;
        int b1 = min(nblk_ff, b0 + chunk);
        int b = b0;
        if (b < b1) {
            const device uchar* bp = tbase + ulong(b) * 576ul;
            uint4 wv = reinterpret_cast<const device uint4*>(bp)[lane];
            half4 dw = reinterpret_cast<const device half4*>(bp + 512ul)[cy];
            half4 xl0 = x0[b * 8 + cx], xh0 = x0[b * 8 + 4 + cx];
            for (; b < b1; ++b) {
                uint4 wv_next;
                half4 dw_next, xl0_next, xh0_next;
                if (b + 1 < b1) {
                    const device uchar* bpn = tbase + ulong(b + 1) * 576ul;
                    wv_next = reinterpret_cast<const device uint4*>(bpn)[lane];
                    dw_next = reinterpret_cast<const device half4*>(bpn + 512ul)[cy];
                    xl0_next = x0[(b + 1) * 8 + cx]; xh0_next = x0[(b + 1) * 8 + 4 + cx];
                }
                half2 h0 = (xl0.xy + xl0.zw) + (xh0.xy + xh0.zw);
                half sx0 = half(-8.0h) * (h0.x + h0.y);
                uint w[4] = {wv.x, wv.y, wv.z, wv.w};
                float d[4] = {float(dw.x), float(dw.y), float(dw.z), float(dw.w)};
                #pragma unroll
                for (int q = 0; q < 4; ++q) {
                    half4 p0 = fma(half4(as_type<uchar4>(w[q] & 0x0f0f0f0fu)), xl0, half4(as_type<uchar4>((w[q] >> 4) & 0x0f0f0f0fu)) * xh0);
                    half2 q0 = p0.xy + p0.zw;
                    a0[q] = fma(d[q], float((q0.x + q0.y) + sx0), a0[q]);
                }
                wv = wv_next; dw = dw_next; xl0 = xl0_next; xh0 = xh0_next;
            }
        }
        #pragma unroll
        for (int q = 0; q < 4; ++q) {
            a0[q] += simd_shuffle_xor(a0[q], 1u);
            a0[q] += simd_shuffle_xor(a0[q], 8u);
        }
        if (cx == 0) {
            for (int q = 0; q < 4; ++q) sm_p[sg][cy + q * 8] = a0[q];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        int gn = row_base + int(lane);
        if (sg == 0 && gn < p.n_embd) {
            float val = (sm_p[0][lane] + sm_p[1][lane] + sm_p[2][lane] + sm_p[3][lane]) * wt_sorted[m0];
            ulong s_off = (ulong(tok_sorted[m0]) * ulong(p.n_used) + ulong(slot_sorted[m0])) * ulong(p.n_embd) + ulong(gn);
            if (p.use_slots == 2) reinterpret_cast<device half*>(y_out)[s_off] = half(val);
            else if (p.use_slots) y_out[s_off] = val;
            else nax_atomic_add_f32(&y_out[ulong(tok_sorted[m0]) * ulong(p.n_embd) + ulong(gn)], val);
        }
        return;
    }

    if (nt == 2) {
        const device half4* x0 = reinterpret_cast<const device half4*>(act_sorted + ulong(m0) * ulong(p.n_ff));
        const device half4* x1 = reinterpret_cast<const device half4*>(act_sorted + ulong(m0 + 1) * ulong(p.n_ff));
        float a0[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        float a1[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        int chunk = (nblk_ff + 3) >> 2;
        int b0 = int(sg) * chunk;
        int b1 = min(nblk_ff, b0 + chunk);
        int b = b0;
        if (b < b1) {
            const device uchar* bp = tbase + ulong(b) * 576ul;
            uint4 wv = reinterpret_cast<const device uint4*>(bp)[lane];
            half4 dw = reinterpret_cast<const device half4*>(bp + 512ul)[cy];
            half4 xl0 = x0[b * 8 + cx], xh0 = x0[b * 8 + 4 + cx];
            half4 xl1 = x1[b * 8 + cx], xh1 = x1[b * 8 + 4 + cx];
            for (; b < b1; ++b) {
                uint4 wv_next;
                half4 dw_next, xl0_next, xh0_next, xl1_next, xh1_next;
                if (b + 1 < b1) {
                    const device uchar* bpn = tbase + ulong(b + 1) * 576ul;
                    wv_next = reinterpret_cast<const device uint4*>(bpn)[lane];
                    dw_next = reinterpret_cast<const device half4*>(bpn + 512ul)[cy];
                    xl0_next = x0[(b + 1) * 8 + cx]; xh0_next = x0[(b + 1) * 8 + 4 + cx];
                    xl1_next = x1[(b + 1) * 8 + cx]; xh1_next = x1[(b + 1) * 8 + 4 + cx];
                }
                half2 h0 = (xl0.xy + xl0.zw) + (xh0.xy + xh0.zw);
                half2 h1 = (xl1.xy + xl1.zw) + (xh1.xy + xh1.zw);
                half sx0 = half(-8.0h) * (h0.x + h0.y);
                half sx1 = half(-8.0h) * (h1.x + h1.y);
                uint w[4] = {wv.x, wv.y, wv.z, wv.w};
                float d[4] = {float(dw.x), float(dw.y), float(dw.z), float(dw.w)};
                #pragma unroll
                for (int q = 0; q < 4; ++q) {
                    half4 vlo = half4(as_type<uchar4>(w[q] & 0x0f0f0f0fu));
                    half4 vhi = half4(as_type<uchar4>((w[q] >> 4) & 0x0f0f0f0fu));
                    half4 p0 = fma(vlo, xl0, vhi * xh0); half2 q0 = p0.xy + p0.zw; a0[q] = fma(d[q], float((q0.x + q0.y) + sx0), a0[q]);
                    half4 p1 = fma(vlo, xl1, vhi * xh1); half2 q1 = p1.xy + p1.zw; a1[q] = fma(d[q], float((q1.x + q1.y) + sx1), a1[q]);
                }
                wv = wv_next; dw = dw_next;
                xl0 = xl0_next; xh0 = xh0_next; xl1 = xl1_next; xh1 = xh1_next;
            }
        }
        #pragma unroll
        for (int q = 0; q < 4; ++q) {
            a0[q] += simd_shuffle_xor(a0[q], 1u);
            a0[q] += simd_shuffle_xor(a0[q], 8u);
            a1[q] += simd_shuffle_xor(a1[q], 1u);
            a1[q] += simd_shuffle_xor(a1[q], 8u);
        }
        if (cx == 0) {
            for (int q = 0; q < 4; ++q) {
                sm_p[sg][cy + q * 8] = a0[q];
                sm_p[sg][32 + cy + q * 8] = a1[q];
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        int gn = row_base + int(lane);
        if (gn < p.n_embd) {
            if (sg == 0) {
                float val = (sm_p[0][lane] + sm_p[1][lane] + sm_p[2][lane] + sm_p[3][lane]) * wt_sorted[m0];
                ulong s_off = (ulong(tok_sorted[m0]) * ulong(p.n_used) + ulong(slot_sorted[m0])) * ulong(p.n_embd) + ulong(gn);
                if (p.use_slots == 2) reinterpret_cast<device half*>(y_out)[s_off] = half(val);
                else if (p.use_slots) y_out[s_off] = val;
                else nax_atomic_add_f32(&y_out[ulong(tok_sorted[m0]) * ulong(p.n_embd) + ulong(gn)], val);
            } else if (sg == 1) {
                int r = m0 + 1;
                float val = (sm_p[0][32 + lane] + sm_p[1][32 + lane] + sm_p[2][32 + lane] + sm_p[3][32 + lane]) * wt_sorted[r];
                ulong s_off = (ulong(tok_sorted[r]) * ulong(p.n_used) + ulong(slot_sorted[r])) * ulong(p.n_embd) + ulong(gn);
                if (p.use_slots == 2) reinterpret_cast<device half*>(y_out)[s_off] = half(val);
                else if (p.use_slots) y_out[s_off] = val;
                else nax_atomic_add_f32(&y_out[ulong(tok_sorted[r]) * ulong(p.n_embd) + ulong(gn)], val);
            }
        }
        return;
    }

    if (nt <= 4) {
        const device half4* x0 = reinterpret_cast<const device half4*>(act_sorted + ulong(m0) * ulong(p.n_ff));
        const device half4* x1 = reinterpret_cast<const device half4*>(act_sorted + ulong(m0 + 1) * ulong(p.n_ff));
        const device half4* x2 = reinterpret_cast<const device half4*>(act_sorted + ulong(m0 + 2) * ulong(p.n_ff));
        const device half4* x3 = reinterpret_cast<const device half4*>(act_sorted + ulong(m0 + (nt == 4 ? 3 : 2)) * ulong(p.n_ff));
        float a0[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        float a1[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        float a2[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        float a3[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        int chunk = (nblk_ff + 3) >> 2;
        int b0 = int(sg) * chunk;
        int b1 = min(nblk_ff, b0 + chunk);
        int b = b0;
        if (b < b1) {
            const device uchar* bp = tbase + ulong(b) * 576ul;
            uint4 wv = reinterpret_cast<const device uint4*>(bp)[lane];
            half4 dw = reinterpret_cast<const device half4*>(bp + 512ul)[cy];
            half4 xl0 = x0[b * 8 + cx], xh0 = x0[b * 8 + 4 + cx];
            half4 xl1 = x1[b * 8 + cx], xh1 = x1[b * 8 + 4 + cx];
            half4 xl2 = x2[b * 8 + cx], xh2 = x2[b * 8 + 4 + cx];
            half4 xl3 = x3[b * 8 + cx], xh3 = x3[b * 8 + 4 + cx];
            for (; b < b1; ++b) {
                uint4 wv_next;
                half4 dw_next, xl0_n, xh0_n, xl1_n, xh1_n, xl2_n, xh2_n, xl3_n, xh3_n;
                if (b + 1 < b1) {
                    const device uchar* bpn = tbase + ulong(b + 1) * 576ul;
                    wv_next = reinterpret_cast<const device uint4*>(bpn)[lane];
                    dw_next = reinterpret_cast<const device half4*>(bpn + 512ul)[cy];
                    int nb = (b + 1) * 8 + cx;
                    xl0_n = x0[nb]; xh0_n = x0[nb + 4];
                    xl1_n = x1[nb]; xh1_n = x1[nb + 4];
                    xl2_n = x2[nb]; xh2_n = x2[nb + 4];
                    xl3_n = x3[nb]; xh3_n = x3[nb + 4];
                }
                half2 h0 = (xl0.xy + xl0.zw) + (xh0.xy + xh0.zw);
                half2 h1 = (xl1.xy + xl1.zw) + (xh1.xy + xh1.zw);
                half2 h2 = (xl2.xy + xl2.zw) + (xh2.xy + xh2.zw);
                half2 h3 = (xl3.xy + xl3.zw) + (xh3.xy + xh3.zw);
                half sx0 = half(-8.0h) * (h0.x + h0.y);
                half sx1 = half(-8.0h) * (h1.x + h1.y);
                half sx2 = half(-8.0h) * (h2.x + h2.y);
                half sx3 = half(-8.0h) * (h3.x + h3.y);
                uint w[4] = {wv.x, wv.y, wv.z, wv.w};
                float d[4] = {float(dw.x), float(dw.y), float(dw.z), float(dw.w)};
                #pragma unroll
                for (int q = 0; q < 4; ++q) {
                    half4 vlo = half4(as_type<uchar4>(w[q] & 0x0f0f0f0fu));
                    half4 vhi = half4(as_type<uchar4>((w[q] >> 4) & 0x0f0f0f0fu));
                    half4 p0 = fma(vlo, xl0, vhi * xh0); half2 q0 = p0.xy + p0.zw; a0[q] = fma(d[q], float((q0.x + q0.y) + sx0), a0[q]);
                    half4 p1 = fma(vlo, xl1, vhi * xh1); half2 q1 = p1.xy + p1.zw; a1[q] = fma(d[q], float((q1.x + q1.y) + sx1), a1[q]);
                    half4 p2 = fma(vlo, xl2, vhi * xh2); half2 q2 = p2.xy + p2.zw; a2[q] = fma(d[q], float((q2.x + q2.y) + sx2), a2[q]);
                    half4 p3 = fma(vlo, xl3, vhi * xh3); half2 q3 = p3.xy + p3.zw; a3[q] = fma(d[q], float((q3.x + q3.y) + sx3), a3[q]);
                }
                wv = wv_next; dw = dw_next;
                xl0 = xl0_n; xh0 = xh0_n; xl1 = xl1_n; xh1 = xh1_n;
                xl2 = xl2_n; xh2 = xh2_n; xl3 = xl3_n; xh3 = xh3_n;
            }
        }
        #pragma unroll
        for (int q = 0; q < 4; ++q) {
            a0[q] += simd_shuffle_xor(a0[q], 1u); a0[q] += simd_shuffle_xor(a0[q], 8u);
            a1[q] += simd_shuffle_xor(a1[q], 1u); a1[q] += simd_shuffle_xor(a1[q], 8u);
            a2[q] += simd_shuffle_xor(a2[q], 1u); a2[q] += simd_shuffle_xor(a2[q], 8u);
            a3[q] += simd_shuffle_xor(a3[q], 1u); a3[q] += simd_shuffle_xor(a3[q], 8u);
        }
        if (cx == 0) {
            for (int q = 0; q < 4; ++q) {
                sm_p[sg][cy + q * 8] = a0[q];
                sm_p[sg][32 + cy + q * 8] = a1[q];
                sm_p[sg][64 + cy + q * 8] = a2[q];
                sm_p[sg][96 + cy + q * 8] = a3[q];
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        int gn = row_base + int(lane);
        if (int(sg) < nt && gn < p.n_embd) {
            int r = m0 + int(sg);
            int off = int(sg) * 32 + int(lane);
            float val = (sm_p[0][off] + sm_p[1][off] + sm_p[2][off] + sm_p[3][off]) * wt_sorted[r];
            ulong s_off = (ulong(tok_sorted[r]) * ulong(p.n_used) + ulong(slot_sorted[r])) * ulong(p.n_embd) + ulong(gn);
            if (p.use_slots == 2) reinterpret_cast<device half*>(y_out)[s_off] = half(val);
            else if (p.use_slots) y_out[s_off] = val;
            else nax_atomic_add_f32(&y_out[ulong(tok_sorted[r]) * ulong(p.n_embd) + ulong(gn)], val);
        }
        return;
    }

    int n_routes_pad = p.B * p.n_used + 64;
    tensor<device half, dextents<int, 2>, tensor_inline> tA(act_sorted, dextents<int, 2>(p.n_ff, n_routes_pad));
    constexpr auto desc = matmul2d_descriptor(16, 32, 32, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroup> op;
    auto ct_b = op.template get_right_input_cooperative_tensor<half, half, float>();
    auto acc = op.template get_destination_cooperative_tensor<nax_unqual_t<decltype(tA)>, nax_unqual_t<decltype(ct_b)>, float>();
    int z_stride = int(n_tgs.z) * 16;
    for (; t0 < cnt; t0 += z_stride) {
        nt = min(16, cnt - t0);
        m0 = exp_offsets[exp_id] + t0;
        for (ushort e = 0; e < acc.get_capacity(); ++e) acc[e] = 0.0f;

        int chunk = (nblk_ff + 3) >> 2;
        int b0 = int(sg) * chunk;
        int b1 = min(nblk_ff, b0 + chunk);
        int b = b0;
        if (b < b1) {
            const device uchar* bp = tbase + ulong(b) * 576ul;
            uint4 wv = reinterpret_cast<const device uint4*>(bp)[lane];
            half4 dw = reinterpret_cast<const device half4*>(bp + 512ul)[cy];
            for (; b < b1; ++b) {
                uint w[4] = {wv.x, wv.y, wv.z, wv.w};
                half d[4] = {dw.x, dw.y, dw.z, dw.w};
                uint4 wv_next;
                half4 dw_next;
                if (b + 1 < b1) {
                    const device uchar* bpn = tbase + ulong(b + 1) * 576ul;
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
                auto sA = tA.slice(b * 32, m0);
                op.run(sA, ct_b, acc);
                wv = wv_next;
                dw = dw_next;
            }
        }

        tensor<threadgroup float, dextents<int, 2>, tensor_inline> tS(&sm_p[sg][0], dextents<int, 2>(32, 16));
        acc.store(tS);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        int gn = row_base + int(lane);
        if (gn < p.n_embd) {
            for (int lm = int(sg); lm < nt; lm += 4) {
                int r = m0 + lm;
                int off = lm * 32 + int(lane);
                float val = (sm_p[0][off] + sm_p[1][off] + sm_p[2][off] + sm_p[3][off]) * wt_sorted[r];
                ulong s_off = (ulong(tok_sorted[r]) * ulong(p.n_used) + ulong(slot_sorted[r])) * ulong(p.n_embd) + ulong(gn);
                if (p.use_slots == 2) reinterpret_cast<device half*>(y_out)[s_off] = half(val);
                else if (p.use_slots) y_out[s_off] = val;
                else nax_atomic_add_f32(&y_out[ulong(tok_sorted[r]) * ulong(p.n_embd) + ulong(gn)], val);
            }
        }
        if (t0 + z_stride < cnt) threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

kernel void mtl_nax_router_nax_b16_k(
    device half* W [[buffer(0)]],
    const device float* X [[buffer(1)]],
    device float* part [[buffer(2)]],
    constant GemmParams& p [[buffer(3)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint3 n_tgs [[threadgroups_per_grid]],
    uint tid [[thread_index_in_threadgroup]],
    ushort lane [[thread_index_in_simdgroup]],
    ushort sg [[simdgroup_index_in_threadgroup]]
) {
    int n0 = int(tgid.x) * 32;
    int m0 = int(tgid.z) * 16;
    if (n0 >= p.n || m0 >= p.B) return;
    int nt = min(16, p.B - m0);
    int sp = int(tgid.y);
    int ns = int(n_tgs.y);
    int nblk64 = p.k >> 6;
    int per = (nblk64 + ns - 1) / ns;
    int b_lo = sp * per;
    int b_hi = min(nblk64, b_lo + per);

    threadgroup NaxRouterSm sm;
    tensor<threadgroup half, dextents<int, 2>, tensor_inline> tX(sm.x, dextents<int, 2>(256, 16));
    tensor<device half, dextents<int, 2>, tensor_inline> tW(W, dextents<int, 2>(p.k, p.n));
    constexpr auto desc = matmul2d_descriptor(16, 32, 64, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroup> op;
    auto acc = op.template get_destination_cooperative_tensor<nax_unqual_t<decltype(tX)>, nax_unqual_t<decltype(tW)>, float>();
    for (ushort e = 0; e < acc.get_capacity(); ++e) acc[e] = 0.0f;

    for (int b0 = b_lo; b0 < b_hi; b0 += 4) {
        int nb = min(4, b_hi - b0);
        int k0 = b0 * 64;
        int klim = nb * 64;
        for (int idx4 = int(tid); idx4 < 16 * 64; idx4 += 128) {
            int m = idx4 >> 6;
            int c4 = idx4 & 63;
            threadgroup half4* dst = reinterpret_cast<threadgroup half4*>(sm.x + m * 256 + c4 * 4);
            if (m < nt && c4 * 4 < klim) {
                *dst = half4(*reinterpret_cast<const device float4*>(X + ulong(m0 + m) * ulong(p.k) + ulong(k0 + c4 * 4)));
            } else {
                *dst = half4(0.0h);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (int(sg) < nb) {
            auto sX = tX.slice(int(sg) * 64, 0);
            auto sW = tW.slice(k0 + int(sg) * 64, n0);
            op.run(sX, sW, acc);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    tensor<threadgroup float, dextents<int, 2>, tensor_inline> tS(&sm.p[sg][0], dextents<int, 2>(32, 16));
    acc.store(tS);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (n0 + int(lane) < p.n) {
        ulong sp_base = ulong(sp) * ulong(p.B) * ulong(p.n);
        for (int lm = int(sg); lm < nt; lm += 4) {
            int off = lm * 32 + int(lane);
            part[sp_base + ulong(m0 + lm) * ulong(p.n) + ulong(n0 + int(lane))] = sm.p[0][off] + sm.p[1][off] + sm.p[2][off] + sm.p[3][off];
        }
    }
}

kernel void mtl_nax_router_reduce(
    const device float* part [[buffer(0)]],
    device float* Y [[buffer(1)]],
    constant GemmParams& p [[buffer(2)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    int col = int(tgid.x) * 32 + int(tid);
    int m = int(tgid.y);
    if (col >= p.n || m >= p.B) return;
    int ns = p.k;
    ulong stride = ulong(p.B) * ulong(p.n);
    ulong off = ulong(m) * ulong(p.n) + ulong(col);
    float s = 0.0f;
    for (int sp = 0; sp < ns; ++sp) s += part[ulong(sp) * stride + off];
    Y[off] = s;
}

kernel void mtl_nax_router_b8_f16(
    const device half* W [[buffer(0)]],
    const device uchar* X [[buffer(1)]],
    device float* Y [[buffer(2)]],
    constant GemmParams& p [[buffer(3)]],
    uint tgid [[threadgroup_position_in_grid]],
    ushort lane [[thread_index_in_simdgroup]],
    ushort sg [[simdgroup_index_in_threadgroup]]
) {
    int row = int(tgid) * 8 + int(sg);
    if (row >= p.n) return;
    const device half4* w4 = reinterpret_cast<const device half4*>(W + ulong(row) * ulong(p.k));
    int k4 = p.k >> 2;
    int b_cnt = p.B;
    float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    if (p.scale > 1.5f) {
        const device half4* x4 = reinterpret_cast<const device half4*>(X);
        for (int i = int(lane); i < k4; i += 32) {
            float4 wv = float4(w4[i]);
            #pragma unroll
            for (int m = 0; m < 8; ++m) {
                if (m < b_cnt) acc[m] += dot(wv, float4(x4[ulong(m) * ulong(k4) + ulong(i)]));
            }
        }
    } else {
        const device float4* x4 = reinterpret_cast<const device float4*>(X);
        for (int i = int(lane); i < k4; i += 32) {
            float4 wv = float4(w4[i]);
            #pragma unroll
            for (int m = 0; m < 8; ++m) {
                if (m < b_cnt) acc[m] += dot(wv, x4[ulong(m) * ulong(k4) + ulong(i)]);
            }
        }
    }
    #pragma unroll
    for (int m = 0; m < 8; ++m) {
        if (m < b_cnt) {
            float s = simd_sum(acc[m]);
            if (lane == 0u) Y[ulong(m) * ulong(p.n) + ulong(row)] = s;
        }
    }
}

kernel void mtl_nax_loop_ctrl_norm3_f16(
    const device float* cur0 [[buffer(0)]],
    const device float* cur1 [[buffer(1)]],
    const device float* cur2 [[buffer(2)]],
    const device float* msgs [[buffer(3)]],
    device half* xh [[buffer(4)]],
    constant NaxLoopCtrlParams& p [[buffer(5)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    int m = int(tgid.x);
    int q = int(tgid.y);
    if (m >= p.B || q >= 3) return;
    const device float* cur = (q == 0) ? cur0 : ((q == 1) ? cur1 : cur2);
    const device float* msg = msgs + ulong(q) * ulong(p.max_B) * ulong(p.n_embd);
    const device float4* c4 = reinterpret_cast<const device float4*>(cur + ulong(m) * ulong(p.n_embd));
    const device float4* m4 = reinterpret_cast<const device float4*>(msg + ulong(m) * ulong(p.n_embd));
    int n4 = p.n_embd >> 2;
    float sc = 0.0f, sm = 0.0f;
    for (int i = int(tid); i < n4; i += 256) {
        float4 cv = c4[i];
        float4 mv = m4[i];
        sc += dot(cv, cv);
        sm += dot(mv, mv);
    }
    uint wid = tid >> 5;
    uint lane = tid & 31u;
    sc = simd_sum(sc);
    sm = simd_sum(sm);
    threadgroup float red_c[8];
    threadgroup float red_m[8];
    if (lane == 0u) { red_c[wid] = sc; red_m[wid] = sm; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float rc = 0.0f, rm = 0.0f;
    for (int i = 0; i < 8; ++i) { rc += red_c[i]; rm += red_m[i]; }
    rc = rsqrt(rc / float(p.n_embd) + 1e-6f);
    rm = rsqrt(rm / float(p.n_embd) + 1e-6f);
    int k2 = 2 * p.n_embd;
    device half4* dst = reinterpret_cast<device half4*>(xh + (ulong(q) * ulong(p.B + 16) + ulong(m)) * ulong(k2));
    for (int i = int(tid); i < n4; i += 256) {
        dst[i] = half4(c4[i] * rc);
        dst[n4 + i] = half4(m4[i] * rm);
    }
}

kernel void mtl_nax_loop_ctrl_norm1_f16(
    const device float* cur [[buffer(0)]],
    const device float* msg [[buffer(1)]],
    device half* xh [[buffer(2)]],
    constant NaxLoopCtrlParams& p [[buffer(3)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    int m = int(tgid);
    if (m >= p.B) return;
    const device float4* c4 = reinterpret_cast<const device float4*>(cur + ulong(m) * ulong(p.n_embd));
    const device float4* m4 = reinterpret_cast<const device float4*>(msg + ulong(m) * ulong(p.n_embd));
    int n4 = p.n_embd >> 2;
    float sc = 0.0f, sm = 0.0f;
    for (int i = int(tid); i < n4; i += 256) {
        float4 cv = c4[i];
        float4 mv = m4[i];
        sc += dot(cv, cv);
        sm += dot(mv, mv);
    }
    uint wid = tid >> 5;
    uint lane = tid & 31u;
    sc = simd_sum(sc);
    sm = simd_sum(sm);
    threadgroup float red_c[8];
    threadgroup float red_m[8];
    if (lane == 0u) { red_c[wid] = sc; red_m[wid] = sm; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float rc = 0.0f, rm = 0.0f;
    for (int i = 0; i < 8; ++i) { rc += red_c[i]; rm += red_m[i]; }
    rc = rsqrt(rc / float(p.n_embd) + 1e-6f);
    rm = rsqrt(rm / float(p.n_embd) + 1e-6f);
    int k2 = 2 * p.n_embd;
    device half4* dst = reinterpret_cast<device half4*>(xh + ulong(m) * ulong(k2));
    for (int i = int(tid); i < n4; i += 256) {
        dst[i] = half4(c4[i] * rc);
        dst[n4 + i] = half4(m4[i] * rm);
    }
}

kernel void mtl_nax_loop_ctrl_down_3_nax(
    device half* xh [[buffer(0)]],
    device half* wd0 [[buffer(1)]],
    device half* wd1 [[buffer(2)]],
    device half* wd2 [[buffer(3)]],
    device float* h_part [[buffer(4)]],
    constant NaxLoopCtrlParams& p [[buffer(5)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint3 n_tgs [[threadgroups_per_grid]],
    ushort lane [[thread_index_in_simdgroup]],
    ushort sg [[simdgroup_index_in_threadgroup]]
) {
    int r0 = int(tgid.x) * 32;
    int sp = int(tgid.y);
    int ns = int(n_tgs.y);
    int nm = (p.B + 15) >> 4;
    int q = int(tgid.z) / nm;
    int m0 = (int(tgid.z) - q * nm) * 16;
    if (r0 >= p.rank || q >= 3 || m0 >= p.B) return;
    int nt = min(16, p.B - m0);
    int k2 = 2 * p.n_embd;
    int nblk64 = k2 >> 6;
    int per = (nblk64 + ns - 1) / ns;
    int b_lo = sp * per;
    int b_hi = min(nblk64, b_lo + per);

    device half* xq = xh + ulong(q) * ulong(p.B + 16) * ulong(k2);
    device half* wd = (q == 0) ? wd0 : ((q == 1) ? wd1 : wd2);
    tensor<device half, dextents<int, 2>, tensor_inline> tA(xq, dextents<int, 2>(k2, p.B + 16));
    tensor<device half, dextents<int, 2>, tensor_inline> tB(wd, dextents<int, 2>(k2, p.rank));
    constexpr auto desc = matmul2d_descriptor(16, 32, 64, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroup> op;
    auto acc = op.template get_destination_cooperative_tensor<nax_unqual_t<decltype(tA)>, nax_unqual_t<decltype(tB)>, float>();
    for (ushort e = 0; e < acc.get_capacity(); ++e) acc[e] = 0.0f;

    for (int b = b_lo + int(sg); b < b_hi; b += 4) {
        auto sA = tA.slice(b * 64, m0);
        auto sB = tB.slice(b * 64, r0);
        op.run(sA, sB, acc);
    }

    threadgroup float sm_p[4][16 * 32];
    tensor<threadgroup float, dextents<int, 2>, tensor_inline> tS(&sm_p[sg][0], dextents<int, 2>(32, 16));
    acc.store(tS);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (r0 + int(lane) < p.rank) {
        ulong sp_stride = 3ul * ulong(p.B) * ulong(p.rank);
        ulong qb = ulong(q) * ulong(p.B);
        for (int lm = int(sg); lm < nt; lm += 4) {
            int off = lm * 32 + int(lane);
            h_part[ulong(sp) * sp_stride + (qb + ulong(m0 + lm)) * ulong(p.rank) + ulong(r0 + int(lane))] = sm_p[0][off] + sm_p[1][off] + sm_p[2][off] + sm_p[3][off];
        }
    }
}

kernel void mtl_nax_loop_ctrl_down_1_nax(
    device half* xh [[buffer(0)]],
    device half* wd [[buffer(1)]],
    device float* h_part [[buffer(2)]],
    constant NaxLoopCtrlParams& p [[buffer(3)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint3 n_tgs [[threadgroups_per_grid]],
    ushort lane [[thread_index_in_simdgroup]],
    ushort sg [[simdgroup_index_in_threadgroup]]
) {
    int r0 = int(tgid.x) * 32;
    int sp = int(tgid.y);
    int ns = int(n_tgs.y);
    int m0 = int(tgid.z) * 16;
    if (r0 >= p.rank || m0 >= p.B) return;
    int nt = min(16, p.B - m0);
    int k2 = 2 * p.n_embd;
    int nblk64 = k2 >> 6;
    int per = (nblk64 + ns - 1) / ns;
    int b_lo = sp * per;
    int b_hi = min(nblk64, b_lo + per);

    tensor<device half, dextents<int, 2>, tensor_inline> tA(xh, dextents<int, 2>(k2, p.B + 16));
    tensor<device half, dextents<int, 2>, tensor_inline> tB(wd, dextents<int, 2>(k2, p.rank));
    constexpr auto desc = matmul2d_descriptor(16, 32, 64, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroup> op;
    auto acc = op.template get_destination_cooperative_tensor<nax_unqual_t<decltype(tA)>, nax_unqual_t<decltype(tB)>, float>();
    for (ushort e = 0; e < acc.get_capacity(); ++e) acc[e] = 0.0f;

    for (int b = b_lo + int(sg); b < b_hi; b += 4) {
        auto sA = tA.slice(b * 64, m0);
        auto sB = tB.slice(b * 64, r0);
        op.run(sA, sB, acc);
    }

    threadgroup float sm_p[4][16 * 32];
    tensor<threadgroup float, dextents<int, 2>, tensor_inline> tS(&sm_p[sg][0], dextents<int, 2>(32, 16));
    acc.store(tS);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (r0 + int(lane) < p.rank) {
        ulong sp_stride = ulong(p.B) * ulong(p.rank);
        for (int lm = int(sg); lm < nt; lm += 4) {
            int off = lm * 32 + int(lane);
            h_part[ulong(sp) * sp_stride + ulong(m0 + lm) * ulong(p.rank) + ulong(r0 + int(lane))] = sm_p[0][off] + sm_p[1][off] + sm_p[2][off] + sm_p[3][off];
        }
    }
}

kernel void mtl_nax_loop_ctrl_up_3_nax(
    const device float* cur0 [[buffer(0)]],
    const device float* cur1 [[buffer(1)]],
    const device float* cur2 [[buffer(2)]],
    const device float* msgs [[buffer(3)]],
    const device float* h_part [[buffer(4)]],
    device half* wg0 [[buffer(5)]],
    device half* wg1 [[buffer(6)]],
    device half* wg2 [[buffer(7)]],
    device half* wf0 [[buffer(8)]],
    device half* wf1 [[buffer(9)]],
    device half* wf2 [[buffer(10)]],
    device float* out0 [[buffer(11)]],
    device float* out1 [[buffer(12)]],
    device float* out2 [[buffer(13)]],
    constant NaxLoopCtrlParams& p [[buffer(14)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    ushort lane [[thread_index_in_simdgroup]],
    ushort sg [[simdgroup_index_in_threadgroup]]
) {
    int n0 = int(tgid.x) * 64;
    int m0 = int(tgid.y) * 16;
    int q = int(tgid.z);
    if (n0 >= p.n_embd || m0 >= p.B || q >= 3) return;
    int nt = min(16, p.B - m0);
    threadgroup half sm_h[16 * 64];
    ulong qb = ulong(q) * ulong(p.B);
    ulong sp_stride = 3ul * ulong(p.B) * 64ul;
    for (int idx = int(tid); idx < 16 * 64; idx += 128) {
        int m = idx >> 6;
        int r = idx & 63;
        if (m < nt) {
            ulong off = (qb + ulong(m0 + m)) * 64ul + ulong(r);
            float hv = h_part[off] + h_part[sp_stride + off] + h_part[2ul * sp_stride + off] + h_part[3ul * sp_stride + off];
            sm_h[idx] = half(hv);
        } else {
            sm_h[idx] = half(0.0h);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    device half* wg_p = (q == 0) ? wg0 : ((q == 1) ? wg1 : wg2);
    device half* wf_p = (q == 0) ? wf0 : ((q == 1) ? wf1 : wf2);
    device half* wp = (sg < 2) ? wg_p : wf_p;
    int col_off = n0 + int(sg & 1) * 32;

    tensor<threadgroup half, dextents<int, 2>, tensor_inline> tH(sm_h, dextents<int, 2>(64, 16));
    tensor<device half, dextents<int, 2>, tensor_inline> tW(wp, dextents<int, 2>(64, p.n_embd));
    constexpr auto desc = matmul2d_descriptor(16, 32, 64, false, true, false, matmul2d_descriptor::mode::multiply);
    matmul2d<desc, execution_simdgroup> op;
    auto acc = op.template get_destination_cooperative_tensor<nax_unqual_t<decltype(tH)>, nax_unqual_t<decltype(tW)>, float>();
    auto sW = tW.slice(0, col_off);
    op.run(tH, sW, acc);

    threadgroup float sm_o[4][16 * 32];
    tensor<threadgroup float, dextents<int, 2>, tensor_inline> tS(&sm_o[sg][0], dextents<int, 2>(32, 16));
    acc.store(tS);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const device float* cur = (q == 0) ? cur0 : ((q == 1) ? cur1 : cur2);
    const device float* msg = msgs + ulong(q) * ulong(p.max_B) * ulong(p.n_embd);
    device float* out = (q == 0) ? out0 : ((q == 1) ? out1 : out2);
    int c0 = n0 + int(lane);
    int c1 = n0 + 32 + int(lane);
    for (int m = int(sg); m < nt; m += 4) {
        int off_s = m * 32 + int(lane);
        ulong off0 = ulong(m0 + m) * ulong(p.n_embd) + ulong(c0);
        float cv0 = cur[off0];
        out[off0] = cv0 - tanh(sm_o[2][off_s]) * cv0 + tanh(sm_o[0][off_s]) * msg[off0];
        ulong off1 = ulong(m0 + m) * ulong(p.n_embd) + ulong(c1);
        float cv1 = cur[off1];
        out[off1] = cv1 - tanh(sm_o[3][off_s]) * cv1 + tanh(sm_o[1][off_s]) * msg[off1];
    }
}

kernel void mtl_nax_loop_ctrl_up_1_nax(
    const device float* cur [[buffer(0)]],
    const device float* msg [[buffer(1)]],
    const device float* h_part [[buffer(2)]],
    device half* wg_p [[buffer(3)]],
    device half* wf_p [[buffer(4)]],
    device float* out [[buffer(5)]],
    constant NaxLoopCtrlParams& p [[buffer(6)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    ushort lane [[thread_index_in_simdgroup]],
    ushort sg [[simdgroup_index_in_threadgroup]]
) {
    int n0 = int(tgid.x) * 64;
    int m0 = int(tgid.y) * 16;
    if (n0 >= p.n_embd || m0 >= p.B) return;
    int nt = min(16, p.B - m0);
    threadgroup half sm_h[16 * 64];
    ulong sp_stride = ulong(p.B) * 64ul;
    for (int idx = int(tid); idx < 16 * 64; idx += 128) {
        int m = idx >> 6;
        int r = idx & 63;
        if (m < nt) {
            ulong off = ulong(m0 + m) * 64ul + ulong(r);
            float hv = 0.0f;
            for (int sp = 0; sp < 8; ++sp) hv += h_part[ulong(sp) * sp_stride + off];
            sm_h[idx] = half(hv);
        } else {
            sm_h[idx] = half(0.0h);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    device half* wp = (sg < 2) ? wg_p : wf_p;
    int col_off = n0 + int(sg & 1) * 32;

    tensor<threadgroup half, dextents<int, 2>, tensor_inline> tH(sm_h, dextents<int, 2>(64, 16));
    tensor<device half, dextents<int, 2>, tensor_inline> tW(wp, dextents<int, 2>(64, p.n_embd));
    constexpr auto desc = matmul2d_descriptor(16, 32, 64, false, true, false, matmul2d_descriptor::mode::multiply);
    matmul2d<desc, execution_simdgroup> op;
    auto acc = op.template get_destination_cooperative_tensor<nax_unqual_t<decltype(tH)>, nax_unqual_t<decltype(tW)>, float>();
    auto sW = tW.slice(0, col_off);
    op.run(tH, sW, acc);

    threadgroup float sm_o[4][16 * 32];
    tensor<threadgroup float, dextents<int, 2>, tensor_inline> tS(&sm_o[sg][0], dextents<int, 2>(32, 16));
    acc.store(tS);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    int c0 = n0 + int(lane);
    int c1 = n0 + 32 + int(lane);
    for (int m = int(sg); m < nt; m += 4) {
        int off_s = m * 32 + int(lane);
        ulong off0 = ulong(m0 + m) * ulong(p.n_embd) + ulong(c0);
        float cv0 = cur[off0];
        out[off0] = cv0 - tanh(sm_o[2][off_s]) * cv0 + tanh(sm_o[0][off_s]) * msg[off0];
        ulong off1 = ulong(m0 + m) * ulong(p.n_embd) + ulong(c1);
        float cv1 = cur[off1];
        out[off1] = cv1 - tanh(sm_o[3][off_s]) * cv1 + tanh(sm_o[1][off_s]) * msg[off1];
    }
}

kernel void mtl_nax_router_nax_b16(
    device half* W [[buffer(0)]],
    const device float* X [[buffer(1)]],
    device float* Y [[buffer(2)]],
    constant GemmParams& p [[buffer(3)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    ushort lane [[thread_index_in_simdgroup]],
    ushort sg [[simdgroup_index_in_threadgroup]]
) {
    int n0 = int(tgid) * 32;
    if (n0 >= p.n) return;
    threadgroup NaxRouterSm sm;
    tensor<threadgroup half, dextents<int, 2>, tensor_inline> tX(sm.x, dextents<int, 2>(256, 16));
    tensor<device half, dextents<int, 2>, tensor_inline> tW(W, dextents<int, 2>(p.k, p.n));
    constexpr auto desc = matmul2d_descriptor(16, 32, 64, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroup> op;
    auto acc = op.template get_destination_cooperative_tensor<nax_unqual_t<decltype(tX)>, nax_unqual_t<decltype(tW)>, float>();
    for (ushort e = 0; e < acc.get_capacity(); ++e) acc[e] = 0.0f;

    for (int k0 = 0; k0 < p.k; k0 += 256) {
        int klim = min(256, p.k - k0);
        for (int idx4 = int(tid); idx4 < 16 * 64; idx4 += 128) {
            int m = idx4 >> 6;
            int c4 = idx4 & 63;
            threadgroup half4* dst = reinterpret_cast<threadgroup half4*>(sm.x + m * 256 + c4 * 4);
            if (m < p.B && c4 * 4 < klim) {
                *dst = half4(*reinterpret_cast<const device float4*>(X + ulong(m) * ulong(p.k) + ulong(k0 + c4 * 4)));
            } else {
                *dst = half4(0.0h);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (k0 + int(sg) * 64 < p.k) {
            auto sX = tX.slice(int(sg) * 64, 0);
            auto sW = tW.slice(k0 + int(sg) * 64, n0);
            op.run(sX, sW, acc);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    tensor<threadgroup float, dextents<int, 2>, tensor_inline> tS(&sm.p[sg][0], dextents<int, 2>(32, 16));
    acc.store(tS);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (n0 + int(lane) < p.n) {
        for (int lm = int(sg); lm < p.B; lm += 4) {
            int off = lm * 32 + int(lane);
            Y[ulong(lm) * ulong(p.n) + ulong(n0 + int(lane))] = sm.p[0][off] + sm.p[1][off] + sm.p[2][off] + sm.p[3][off];
        }
    }
}

kernel void mtl_nax_loop_ctrl_up_3_f16(
    const device float* cur0 [[buffer(0)]],
    const device float* cur1 [[buffer(1)]],
    const device float* cur2 [[buffer(2)]],
    const device float* msgs [[buffer(3)]],
    const device float* h [[buffer(4)]],
    const device half* wg0 [[buffer(5)]],
    const device half* wg1 [[buffer(6)]],
    const device half* wg2 [[buffer(7)]],
    const device half* wf0 [[buffer(8)]],
    const device half* wf1 [[buffer(9)]],
    const device half* wf2 [[buffer(10)]],
    device float* out0 [[buffer(11)]],
    device float* out1 [[buffer(12)]],
    device float* out2 [[buffer(13)]],
    constant NaxLoopCtrlParams& p [[buffer(14)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    int i = int(tgid.x) * 64 + int(tid);
    int t0 = int(tgid.y) * 8;
    int q = int(tgid.z);
    if (t0 >= p.B || q >= 3) return;
    int nt = min(8, p.B - t0);
    threadgroup float hs[8][128];
    ulong qb = ulong(q) * ulong(p.B);
    for (int idx = int(tid); idx < nt * p.rank; idx += 64) {
        int k = idx / p.rank;
        int r = idx - k * p.rank;
        hs[k][r] = h[(qb + ulong(t0 + k)) * ulong(p.rank) + ulong(r)];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (i >= p.n_embd) return;
    const device float* cur = (q == 0) ? cur0 : ((q == 1) ? cur1 : cur2);
    const device float* msg = msgs + ulong(q) * ulong(p.max_B) * ulong(p.n_embd);
    const device half* wg_p = (q == 0) ? wg0 : ((q == 1) ? wg1 : wg2);
    const device half* wf_p = (q == 0) ? wf0 : ((q == 1) ? wf1 : wf2);
    device float* out = (q == 0) ? out0 : ((q == 1) ? out1 : out2);
    const device half4* wg4 = reinterpret_cast<const device half4*>(wg_p + ulong(i) * ulong(p.rank));
    const device half4* wf4 = reinterpret_cast<const device half4*>(wf_p + ulong(i) * ulong(p.rank));
    int r4 = p.rank >> 2;
    float g[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    float f[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    for (int r = 0; r < r4; ++r) {
        float4 wg = float4(wg4[r]);
        float4 wf = float4(wf4[r]);
        int rb = r * 4;
        for (int k = 0; k < nt; ++k) {
            float4 hv(hs[k][rb], hs[k][rb + 1], hs[k][rb + 2], hs[k][rb + 3]);
            g[k] += dot(wg, hv);
            f[k] += dot(wf, hv);
        }
    }
    for (int k = 0; k < nt; ++k) {
        ulong off = ulong(t0 + k) * ulong(p.n_embd) + ulong(i);
        float c = cur[off];
        out[off] = c - tanh(f[k]) * c + tanh(g[k]) * msg[off];
    }
}

kernel void mtl_nax_loop_ctrl_up_1_f16(
    const device float* cur [[buffer(0)]],
    const device float* msg [[buffer(1)]],
    const device float* h [[buffer(2)]],
    const device half* wg_p [[buffer(3)]],
    const device half* wf_p [[buffer(4)]],
    device float* out [[buffer(5)]],
    constant NaxLoopCtrlParams& p [[buffer(6)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    int i = int(tgid.x) * 64 + int(tid);
    int t0 = int(tgid.y) * 8;
    if (t0 >= p.B) return;
    int nt = min(8, p.B - t0);
    threadgroup float hs[8][128];
    for (int idx = int(tid); idx < nt * p.rank; idx += 64) {
        int k = idx / p.rank;
        int r = idx - k * p.rank;
        hs[k][r] = h[ulong(t0 + k) * ulong(p.rank) + ulong(r)];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (i >= p.n_embd) return;
    const device half4* wg4 = reinterpret_cast<const device half4*>(wg_p + ulong(i) * ulong(p.rank));
    const device half4* wf4 = reinterpret_cast<const device half4*>(wf_p + ulong(i) * ulong(p.rank));
    int r4 = p.rank >> 2;
    float g[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    float f[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    for (int r = 0; r < r4; ++r) {
        float4 wg = float4(wg4[r]);
        float4 wf = float4(wf4[r]);
        int rb = r * 4;
        for (int k = 0; k < nt; ++k) {
            float4 hv(hs[k][rb], hs[k][rb + 1], hs[k][rb + 2], hs[k][rb + 3]);
            g[k] += dot(wg, hv);
            f[k] += dot(wf, hv);
        }
    }
    for (int k = 0; k < nt; ++k) {
        ulong off = ulong(t0 + k) * ulong(p.n_embd) + ulong(i);
        float c = cur[off];
        out[off] = c - tanh(f[k]) * c + tanh(g[k]) * msg[off];
    }
}

kernel void mtl_nax_loop_ctrl_down_1_f16(
    const device float* cur [[buffer(0)]],
    const device float* msg [[buffer(1)]],
    const device half* wd [[buffer(2)]],
    device float* h_out [[buffer(3)]],
    constant NaxLoopCtrlParams& p [[buffer(4)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    int rr = int(tgid);
    if (rr >= p.rank) return;
    int n4 = p.n_embd >> 2;
    uint wid = tid >> 5;
    uint lane = tid & 31u;
    const device float4* c4 = reinterpret_cast<const device float4*>(cur);
    const device float4* m4 = reinterpret_cast<const device float4*>(msg);
    const device half4* wr = reinterpret_cast<const device half4*>(wd + ulong(rr) * ulong(2 * p.n_embd));
    float sc = 0.0f, sm = 0.0f, ac = 0.0f, am = 0.0f;
    for (int i = int(tid); i < n4; i += 128) {
        float4 cv = c4[i], mv = m4[i];
        sc += dot(cv, cv);
        sm += dot(mv, mv);
        ac += dot(float4(wr[i]), cv);
        am += dot(float4(wr[n4 + i]), mv);
    }
    sc = simd_sum(sc); sm = simd_sum(sm); ac = simd_sum(ac); am = simd_sum(am);
    threadgroup float rc[4], rm[4], ra[4], rb[4];
    if (lane == 0u) { rc[wid] = sc; rm[wid] = sm; ra[wid] = ac; rb[wid] = am; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
        float tc = (rc[0] + rc[1]) + (rc[2] + rc[3]);
        float tm = (rm[0] + rm[1]) + (rm[2] + rm[3]);
        float ta = (ra[0] + ra[1]) + (ra[2] + ra[3]);
        float tb = (rb[0] + rb[1]) + (rb[2] + rb[3]);
        h_out[rr] = ta * rsqrt(tc / float(p.n_embd) + 1e-6f) + tb * rsqrt(tm / float(p.n_embd) + 1e-6f);
    }
}

kernel void mtl_nax_loop_ctrl_down_3_f16_b1(
    const device float* cur0 [[buffer(0)]],
    const device float* cur1 [[buffer(1)]],
    const device float* cur2 [[buffer(2)]],
    const device float* msgs [[buffer(3)]],
    const device half* wd0 [[buffer(4)]],
    const device half* wd1 [[buffer(5)]],
    const device half* wd2 [[buffer(6)]],
    device float* h_out [[buffer(7)]],
    constant NaxLoopCtrlParams& p [[buffer(8)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    int rr = int(tgid.x);
    int q = int(tgid.z);
    if (rr >= p.rank || q >= 3) return;
    const device float* cur = (q == 0) ? cur0 : ((q == 1) ? cur1 : cur2);
    const device float* msg = msgs + ulong(q) * ulong(p.max_B) * ulong(p.n_embd);
    const device half* wd = (q == 0) ? wd0 : ((q == 1) ? wd1 : wd2);
    int n4 = p.n_embd >> 2;
    uint wid = tid >> 5;
    uint lane = tid & 31u;
    const device float4* c4 = reinterpret_cast<const device float4*>(cur);
    const device float4* m4 = reinterpret_cast<const device float4*>(msg);
    const device half4* wr = reinterpret_cast<const device half4*>(wd + ulong(rr) * ulong(2 * p.n_embd));
    float sc = 0.0f, sm = 0.0f, ac = 0.0f, am = 0.0f;
    for (int i = int(tid); i < n4; i += 128) {
        float4 cv = c4[i], mv = m4[i];
        sc += dot(cv, cv);
        sm += dot(mv, mv);
        ac += dot(float4(wr[i]), cv);
        am += dot(float4(wr[n4 + i]), mv);
    }
    sc = simd_sum(sc); sm = simd_sum(sm); ac = simd_sum(ac); am = simd_sum(am);
    threadgroup float rc[4], rm[4], ra[4], rb[4];
    if (lane == 0u) { rc[wid] = sc; rm[wid] = sm; ra[wid] = ac; rb[wid] = am; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
        float tc = (rc[0] + rc[1]) + (rc[2] + rc[3]);
        float tm = (rm[0] + rm[1]) + (rm[2] + rm[3]);
        float ta = (ra[0] + ra[1]) + (ra[2] + ra[3]);
        float tb = (rb[0] + rb[1]) + (rb[2] + rb[3]);
        h_out[ulong(q) * ulong(p.rank) + ulong(rr)] = ta * rsqrt(tc / float(p.n_embd) + 1e-6f) + tb * rsqrt(tm / float(p.n_embd) + 1e-6f);
    }
}

kernel void mtl_nax_loop_ctrl_down_3_f16(
    const device float* cur0 [[buffer(0)]],
    const device float* cur1 [[buffer(1)]],
    const device float* cur2 [[buffer(2)]],
    const device float* msgs [[buffer(3)]],
    const device half* wd0 [[buffer(4)]],
    const device half* wd1 [[buffer(5)]],
    const device half* wd2 [[buffer(6)]],
    device float* h_out [[buffer(7)]],
    constant NaxLoopCtrlParams& p [[buffer(8)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    int r0 = int(tgid.x) * 8;
    int t0 = int(tgid.y) * 4;
    int q = int(tgid.z);
    if (r0 >= p.rank || t0 >= p.B || q >= 3) return;
    int nr = min(8, p.rank - r0);
    int nt = min(4, p.B - t0);
    const device float* cur = (q == 0) ? cur0 : ((q == 1) ? cur1 : cur2);
    const device float* msg = msgs + ulong(q) * ulong(p.max_B) * ulong(p.n_embd);
    const device half* wd = (q == 0) ? wd0 : ((q == 1) ? wd1 : wd2);
    int n4 = p.n_embd >> 2;
    uint wid = tid >> 5;
    uint lane = tid & 31u;
    int j0 = int(tid), j1 = int(tid) + 256, j2 = int(tid) + 512;
    bool ok0 = (j0 < n4), ok1 = (j1 < n4), ok2 = (j2 < n4);
    float4 cv[4][3];
    float4 mv[4][3];
    threadgroup float red_c[4][8];
    threadgroup float red_m[4][8];
    threadgroup float rc_s[4];
    threadgroup float rm_s[4];
    for (int k = 0; k < 4; ++k) {
        if (k < nt) {
            const device float4* c4 = reinterpret_cast<const device float4*>(cur + ulong(t0 + k) * ulong(p.n_embd));
            const device float4* m4 = reinterpret_cast<const device float4*>(msg + ulong(t0 + k) * ulong(p.n_embd));
            cv[k][0] = ok0 ? c4[j0] : float4(0.0f);
            cv[k][1] = ok1 ? c4[j1] : float4(0.0f);
            cv[k][2] = ok2 ? c4[j2] : float4(0.0f);
            mv[k][0] = ok0 ? m4[j0] : float4(0.0f);
            mv[k][1] = ok1 ? m4[j1] : float4(0.0f);
            mv[k][2] = ok2 ? m4[j2] : float4(0.0f);
            float sc = simd_sum(dot(cv[k][0], cv[k][0]) + dot(cv[k][1], cv[k][1]) + dot(cv[k][2], cv[k][2]));
            float sm = simd_sum(dot(mv[k][0], mv[k][0]) + dot(mv[k][1], mv[k][1]) + dot(mv[k][2], mv[k][2]));
            if (lane == 0u) { red_c[k][wid] = sc; red_m[k][wid] = sm; }
        } else {
            cv[k][0] = cv[k][1] = cv[k][2] = float4(0.0f);
            mv[k][0] = mv[k][1] = mv[k][2] = float4(0.0f);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid < uint(nt)) {
        float tc = 0.0f, tm = 0.0f;
        for (int i = 0; i < 8; ++i) { tc += red_c[tid][i]; tm += red_m[tid][i]; }
        rc_s[tid] = rsqrt(tc / float(p.n_embd) + 1e-6f);
        rm_s[tid] = rsqrt(tm / float(p.n_embd) + 1e-6f);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (int k = 0; k < nt; ++k) {
        float rc = rc_s[k], rm = rm_s[k];
        cv[k][0] *= rc; cv[k][1] *= rc; cv[k][2] *= rc;
        mv[k][0] *= rm; mv[k][1] *= rm; mv[k][2] *= rm;
    }
    threadgroup float red_a[32][8];
    for (int rr = 0; rr < nr; ++rr) {
        const device half4* wr0 = reinterpret_cast<const device half4*>(wd + ulong(r0 + rr) * ulong(2 * p.n_embd));
        float4 w00 = ok0 ? float4(wr0[j0]) : float4(0.0f);
        float4 w10 = ok0 ? float4(wr0[n4 + j0]) : float4(0.0f);
        float4 w01 = ok1 ? float4(wr0[j1]) : float4(0.0f);
        float4 w11 = ok1 ? float4(wr0[n4 + j1]) : float4(0.0f);
        float4 w02 = ok2 ? float4(wr0[j2]) : float4(0.0f);
        float4 w12 = ok2 ? float4(wr0[n4 + j2]) : float4(0.0f);
        for (int k = 0; k < nt; ++k) {
            float a = dot(w00, cv[k][0]) + dot(w10, mv[k][0])
                    + dot(w01, cv[k][1]) + dot(w11, mv[k][1])
                    + dot(w02, cv[k][2]) + dot(w12, mv[k][2]);
            float s = simd_sum(a);
            if (lane == 0u) red_a[rr * 4 + k][wid] = s;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid < uint(nr * nt)) {
        int rr = int(tid) / nt;
        int m = int(tid) - rr * nt;
        float tot = 0.0f;
        for (int i = 0; i < 8; ++i) tot += red_a[rr * 4 + m][i];
        h_out[(ulong(q) * ulong(p.B) + ulong(t0 + m)) * ulong(p.rank) + ulong(r0 + rr)] = tot;
    }
}

kernel void mtl_nax_loop_ctrl_up_1_pf(
    const device float* cur [[buffer(0)]],
    const device float* msg [[buffer(1)]],
    const device float* h [[buffer(2)]],
    device half* wg_p [[buffer(3)]],
    device half* wf_p [[buffer(4)]],
    device float* out [[buffer(5)]],
    constant NaxLoopCtrlParams& p [[buffer(6)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    int n0 = int(tgid.x) * 64;
    int m0 = int(tgid.y) * 64;
    if (n0 >= p.n_embd || m0 >= p.B) return;
    threadgroup half sm_g[64 * 64];
    threadgroup half sm_f[64 * 64];
    for (int idx = int(tid); idx < 64 * 64; idx += 128) {
        int lm = idx >> 6;
        int r = idx & 63;
        int gm = m0 + lm;
        sm_g[idx] = (gm < p.B) ? half(h[ulong(gm) * 64ul + ulong(r)]) : half(0.0h);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    tensor<threadgroup half, dextents<int, 2>, tensor_inline> tH(sm_g, dextents<int, 2>(64, 64));
    tensor<device half, dextents<int, 2>, tensor_inline> tWg(wg_p, dextents<int, 2>(64, p.n_embd));
    tensor<device half, dextents<int, 2>, tensor_inline> tWf(wf_p, dextents<int, 2>(64, p.n_embd));
    constexpr auto desc = matmul2d_descriptor(64, 64, 64, false, true, false, matmul2d_descriptor::mode::multiply);
    matmul2d<desc, execution_simdgroups<4>> op;
    auto acc_g = op.template get_destination_cooperative_tensor<nax_unqual_t<decltype(tH)>, nax_unqual_t<decltype(tWg)>, float>();
    auto acc_f = op.template get_destination_cooperative_tensor<nax_unqual_t<decltype(tH)>, nax_unqual_t<decltype(tWf)>, float>();
    auto sWg = tWg.slice(0, n0);
    auto sWf = tWf.slice(0, n0);
    op.run(tH, sWg, acc_g);
    op.run(tH, sWf, acc_f);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (ushort e = 0; e < acc_g.get_capacity(); ++e) {
        if (!acc_g.is_valid_element(e)) continue;
        auto idx = acc_g.get_multidimensional_index(e);
        int pos = int(idx[1]) * 64 + int(idx[0]);
        sm_g[pos] = half(tanh(float(acc_g[e])));
        sm_f[pos] = half(tanh(float(acc_f[e])));
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    int c4 = int(tid & 15u);
    int nt = min(64, p.B - m0);
    for (int r = int(tid >> 4); r < nt; r += 8) {
        ulong off = ulong(m0 + r) * ulong(p.n_embd) + ulong(n0);
        float4 cv = reinterpret_cast<const device float4*>(cur + off)[c4];
        float4 mv = reinterpret_cast<const device float4*>(msg + off)[c4];
        float4 gv = float4(reinterpret_cast<threadgroup half4*>(sm_g + r * 64)[c4]);
        float4 fv = float4(reinterpret_cast<threadgroup half4*>(sm_f + r * 64)[c4]);
        reinterpret_cast<device float4*>(out + off)[c4] = cv - fv * cv + gv * mv;
    }
}

kernel void mtl_nax_loop_ctrl_up_3_pf(
    const device float* cur0 [[buffer(0)]],
    const device float* cur1 [[buffer(1)]],
    const device float* cur2 [[buffer(2)]],
    const device float* msgs [[buffer(3)]],
    const device float* h3 [[buffer(4)]],
    device half* wg0 [[buffer(5)]],
    device half* wg1 [[buffer(6)]],
    device half* wg2 [[buffer(7)]],
    device half* wf0 [[buffer(8)]],
    device half* wf1 [[buffer(9)]],
    device half* wf2 [[buffer(10)]],
    device float* out0 [[buffer(11)]],
    device float* out1 [[buffer(12)]],
    device float* out2 [[buffer(13)]],
    constant NaxLoopCtrlParams& p [[buffer(14)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    int n0 = int(tgid.x) * 64;
    int m0 = int(tgid.y) * 64;
    int q = int(tgid.z);
    if (n0 >= p.n_embd || m0 >= p.B || q >= 3) return;
    const device float* cur = (q == 0) ? cur0 : ((q == 1) ? cur1 : cur2);
    const device float* msg = msgs + ulong(q) * ulong(p.max_B) * ulong(p.n_embd);
    const device float* h = h3 + ulong(q) * ulong(p.B) * 64ul;
    device half* wg_p = (q == 0) ? wg0 : ((q == 1) ? wg1 : wg2);
    device half* wf_p = (q == 0) ? wf0 : ((q == 1) ? wf1 : wf2);
    device float* out = (q == 0) ? out0 : ((q == 1) ? out1 : out2);
    threadgroup half sm_g[64 * 64];
    threadgroup half sm_f[64 * 64];
    for (int idx = int(tid); idx < 64 * 64; idx += 128) {
        int lm = idx >> 6;
        int r = idx & 63;
        int gm = m0 + lm;
        sm_g[idx] = (gm < p.B) ? half(h[ulong(gm) * 64ul + ulong(r)]) : half(0.0h);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    tensor<threadgroup half, dextents<int, 2>, tensor_inline> tH(sm_g, dextents<int, 2>(64, 64));
    tensor<device half, dextents<int, 2>, tensor_inline> tWg(wg_p, dextents<int, 2>(64, p.n_embd));
    tensor<device half, dextents<int, 2>, tensor_inline> tWf(wf_p, dextents<int, 2>(64, p.n_embd));
    constexpr auto desc = matmul2d_descriptor(64, 64, 64, false, true, false, matmul2d_descriptor::mode::multiply);
    matmul2d<desc, execution_simdgroups<4>> op;
    auto acc_g = op.template get_destination_cooperative_tensor<nax_unqual_t<decltype(tH)>, nax_unqual_t<decltype(tWg)>, float>();
    auto acc_f = op.template get_destination_cooperative_tensor<nax_unqual_t<decltype(tH)>, nax_unqual_t<decltype(tWf)>, float>();
    auto sWg = tWg.slice(0, n0);
    auto sWf = tWf.slice(0, n0);
    op.run(tH, sWg, acc_g);
    op.run(tH, sWf, acc_f);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (ushort e = 0; e < acc_g.get_capacity(); ++e) {
        if (!acc_g.is_valid_element(e)) continue;
        auto idx = acc_g.get_multidimensional_index(e);
        int pos = int(idx[1]) * 64 + int(idx[0]);
        sm_g[pos] = half(tanh(float(acc_g[e])));
        sm_f[pos] = half(tanh(float(acc_f[e])));
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    int c4 = int(tid & 15u);
    int nt = min(64, p.B - m0);
    for (int r = int(tid >> 4); r < nt; r += 8) {
        ulong off = ulong(m0 + r) * ulong(p.n_embd) + ulong(n0);
        float4 cv = reinterpret_cast<const device float4*>(cur + off)[c4];
        float4 mv = reinterpret_cast<const device float4*>(msg + off)[c4];
        float4 gv = float4(reinterpret_cast<threadgroup half4*>(sm_g + r * 64)[c4]);
        float4 fv = float4(reinterpret_cast<threadgroup half4*>(sm_f + r * 64)[c4]);
        reinterpret_cast<device float4*>(out + off)[c4] = cv - fv * cv + gv * mv;
    }
}

kernel void mtl_nax_loop_ctrl_down_3_pf(
    device half* xh [[buffer(0)]],
    device half* wd0 [[buffer(1)]],
    device half* wd1 [[buffer(2)]],
    device half* wd2 [[buffer(3)]],
    device float* h3 [[buffer(4)]],
    constant NaxLoopCtrlParams& p [[buffer(5)]],
    uint3 tgid [[threadgroup_position_in_grid]]
) {
    int r0 = int(tgid.x) * 32;
    int m0 = int(tgid.y) * 64;
    int q = int(tgid.z);
    if (r0 >= p.rank || m0 >= p.B || q >= 3) return;
    int k2 = 2 * p.n_embd;
    device half* xq = xh + ulong(q) * ulong(p.B + 16) * ulong(k2);
    device half* wd = (q == 0) ? wd0 : ((q == 1) ? wd1 : wd2);
    device float* hq = h3 + ulong(q) * ulong(p.B) * ulong(p.rank);
    tensor<device half, dextents<int, 2>, tensor_inline> tA(xq, dextents<int, 2>(k2, p.B + 16));
    tensor<device half, dextents<int, 2>, tensor_inline> tB(wd, dextents<int, 2>(k2, p.rank));
    constexpr auto desc = matmul2d_descriptor(64, 32, 64, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroups<4>> op;
    auto acc = op.template get_destination_cooperative_tensor<nax_unqual_t<decltype(tA)>, nax_unqual_t<decltype(tB)>, float>();
    for (ushort e = 0; e < acc.get_capacity(); ++e) acc[e] = 0.0f;
    for (int k0 = 0; k0 < k2; k0 += 64) {
        auto sA = tA.slice(k0, m0);
        auto sB = tB.slice(k0, r0);
        op.run(sA, sB, acc);
    }
    if (m0 + 64 <= p.B && r0 + 32 <= p.rank) {
        tensor<device float, dextents<int, 2>, tensor_inline> tC(hq, dextents<int, 2>(p.rank, p.B));
        auto sC = tC.slice(r0, m0);
        acc.store(sC);
    } else {
        for (ushort e = 0; e < acc.get_capacity(); ++e) {
            if (!acc.is_valid_element(e)) continue;
            auto idx = acc.get_multidimensional_index(e);
            int gn = r0 + int(idx[0]), gm = m0 + int(idx[1]);
            if (gm < p.B && gn < p.rank) hq[ulong(gm) * ulong(p.rank) + ulong(gn)] = float(acc[e]);
        }
    }
}

struct MoeDequantGuParams {
    int n_experts;
    int n_ff;
    int k;
    int pad;
};

struct MoeTile {
    int e;
    int m0;
    int nt;
    int pad;
};

struct MoeTileBuildParams {
    int n_experts;
    int bm;
    int n_blocks;
    int pad;
};

kernel void mtl_nax_q4_0_tp_dequant_gu_i8(
    const device uchar* W [[buffer(0)]],
    device int8_t* dst [[buffer(1)]],
    device float* sw [[buffer(2)]],
    constant MoeDequantGuParams& p [[buffer(3)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    ushort lane [[thread_index_in_simdgroup]],
    ushort sg [[simdgroup_index_in_threadgroup]]
) {
    int n_tile = int(tgid);
    int row_base = n_tile * 32;
    int total_rows = p.n_experts * 2 * p.n_ff;
    if (row_base >= total_rows) return;
    int exp_rows = 2 * p.n_ff;
    int exp_id = row_base / exp_rows;
    int local = row_base - exp_id * exp_rows;
    int is_up = (local >= p.n_ff) ? 1 : 0;
    int ff_base = is_up ? (local - p.n_ff) : local;
    int dst_row_base = exp_id * exp_rows + (ff_base >> 6) * 128 + is_up * 64 + (ff_base & 32);

    int nblk = p.k >> 5;
    ulong tile_bytes = ulong(nblk) * 576ul;
    const device uchar* tbase = W + ulong(n_tile) * tile_bytes;
    int cx = int((lane & 1u) | ((lane >> 2u) & 2u));
    int cy = int(((lane >> 1u) & 3u) | ((lane >> 2u) & 4u));

    float md[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    for (int b = int(sg); b < nblk; b += 4) {
        const device uchar* bp = tbase + ulong(b) * 576ul;
        half4 dw = reinterpret_cast<const device half4*>(bp + 512ul)[cy];
        md[0] = fmax(md[0], fabs(float(dw.x)));
        md[1] = fmax(md[1], fabs(float(dw.y)));
        md[2] = fmax(md[2], fabs(float(dw.z)));
        md[3] = fmax(md[3], fabs(float(dw.w)));
    }
    threadgroup float sm_md[4][32];
    threadgroup float sm_inv[32];
    if (cx == 0) {
        for (int q = 0; q < 4; ++q) sm_md[sg][cy + q * 8] = md[q];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid < 32u) {
        float mx = fmax(fmax(sm_md[0][tid], sm_md[1][tid]), fmax(sm_md[2][tid], sm_md[3][tid]));
        float wmax = mx * 8.0f;
        sm_inv[tid] = (wmax > 1e-8f) ? (127.0f / wmax) : 0.0f;
        sw[dst_row_base + int(tid)] = wmax * (1.0f / 127.0f);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float inv_q[4];
    for (int q = 0; q < 4; ++q) inv_q[q] = sm_inv[cy + q * 8];

    for (int b = int(sg); b < nblk; b += 4) {
        const device uchar* bp = tbase + ulong(b) * 576ul;
        uint4 wv = reinterpret_cast<const device uint4*>(bp)[lane];
        half4 dw = reinterpret_cast<const device half4*>(bp + 512ul)[cy];
        uint w[4] = {wv.x, wv.y, wv.z, wv.w};
        float d[4] = {float(dw.x), float(dw.y), float(dw.z), float(dw.w)};
        int k0 = b * 32 + cx * 4;
        #pragma unroll
        for (int q = 0; q < 4; ++q) {
            int row = dst_row_base + cy + q * 8;
            float sc = d[q] * inv_q[q];
            float4 lo = (float4(as_type<uchar4>(w[q] & 0x0f0f0f0fu)) - 8.0f) * sc;
            float4 hi = (float4(as_type<uchar4>((w[q] >> 4) & 0x0f0f0f0fu)) - 8.0f) * sc;
            device int8_t* rdst = dst + ulong(row) * ulong(p.k) + ulong(k0);
            *reinterpret_cast<device char4*>(rdst) = char4(clamp(rint(lo), -127.0f, 127.0f));
            *reinterpret_cast<device char4*>(rdst + 16) = char4(clamp(rint(hi), -127.0f, 127.0f));
        }
    }
}

kernel void mtl_nax_moe_gather_i8_copy(
    const device int8_t* src [[buffer(0)]],
    const device float* sx_in [[buffer(1)]],
    const device int* tok_sorted [[buffer(2)]],
    device int8_t* dst [[buffer(3)]],
    device float* sx_out [[buffer(4)]],
    constant NaxMoeGatherF16Params& p [[buffer(5)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    int r = int(tgid);
    if (r >= p.n_routes) return;
    int tok = tok_sorted[r];
    if (tid == 0u) sx_out[r] = sx_in[tok];
    int k16 = p.k >> 4;
    const device uint4* s16 = reinterpret_cast<const device uint4*>(src + ulong(tok) * ulong(p.k));
    device uint4* d16 = reinterpret_cast<device uint4*>(dst + ulong(r) * ulong(p.k));
    for (int j = int(tid); j < k16; j += 128) {
        d16[j] = s16[j];
    }
}

kernel void mtl_nax_moe_build_tiles(
    const device int* exp_counts [[buffer(0)]],
    const device int* exp_offsets [[buffer(1)]],
    device MoeTile* tiles [[buffer(2)]],
    device uint* indirect [[buffer(3)]],
    constant MoeTileBuildParams& p [[buffer(4)]]
) {
    int n_tiles = 0;
    for (int e = 0; e < p.n_experts; ++e) {
        int cnt = exp_counts[e];
        int off = exp_offsets[e];
        for (int t0 = 0; t0 < cnt; t0 += p.bm) {
            tiles[n_tiles++] = MoeTile{e, off + t0, min(p.bm, cnt - t0), 0};
        }
    }
    indirect[0] = uint(n_tiles);
    indirect[1] = uint(p.n_blocks);
    indirect[2] = 1u;
    indirect[3] = 0u;
}

kernel void mtl_nax_moe_gu_w8a8_32x128(
    device int8_t* W [[buffer(0)]],
    const device float* sw [[buffer(1)]],
    const device float* scales [[buffer(2)]],
    device int8_t* x_sorted [[buffer(3)]],
    const device float* sx [[buffer(4)]],
    const device MoeTile* tiles [[buffer(5)]],
    device half* act_sorted [[buffer(6)]],
    constant MoeGuParams& p [[buffer(7)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    MoeTile tl = tiles[int(tgid.x)];
    int nb = int(tgid.y);
    int n0 = nb * 128;
    int out_n0 = nb * 64;
    int exp_id = tl.e;
    int m0 = tl.m0;
    int nt = tl.nt;
    float sc = p.has_scales ? scales[exp_id] : 1.0f;
    ulong exp_row = ulong(exp_id) * ulong(2 * p.n_ff);
    device int8_t* we = W + exp_row * ulong(p.k);
    const device float* swe = sw + exp_row + ulong(n0);

    threadgroup float sm_sx[32];
    threadgroup float sm_sw[128];
    threadgroup half sm_y[32 * 128];
    if (tid < 32u) sm_sx[tid] = (int(tid) < nt) ? sx[m0 + int(tid)] : 0.0f;
    sm_sw[tid] = swe[tid] * sc;
    sm_sw[tid + 64u] = swe[tid + 64u] * sc;

    int n_routes_pad = ((p.B * p.n_used + 255) & ~127);
    tensor<device int8_t, dextents<int, 2>, tensor_inline> tA(x_sorted, dextents<int, 2>(p.k, n_routes_pad));
    tensor<device int8_t, dextents<int, 2>, tensor_inline> tB(we, dextents<int, 2>(p.k, 2 * p.n_ff));
    constexpr auto desc = matmul2d_descriptor(32, 128, dynamic_extent, false, true, false, matmul2d_descriptor::mode::multiply);
    matmul2d<desc, execution_simdgroups<2>> op;
    auto acc = op.template get_destination_cooperative_tensor<nax_unqual_t<decltype(tA)>, nax_unqual_t<decltype(tB)>, int32_t>();
    auto sA = tA.slice(0, m0);
    auto sB = tB.slice(0, n0);
    op.run(sA, sB, acc);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (ushort i = 0; i < acc.get_capacity(); ++i) {
        if (!acc.is_valid_element(i)) continue;
        auto idx = acc.get_multidimensional_index(i);
        int ln = int(idx[0]), lm = int(idx[1]);
        sm_y[lm * 128 + ln] = half(float(acc[i]) * (sm_sx[lm] * sm_sw[ln]));
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    int c4 = int(tid & 15u);
    for (int r = int(tid >> 4); r < nt; r += 4) {
        float4 gv = float4(reinterpret_cast<threadgroup half4*>(sm_y + r * 128)[c4]);
        float4 uv = float4(reinterpret_cast<threadgroup half4*>(sm_y + r * 128 + 64)[c4]);
        half4 res = half4(
            nax_moe_situ(gv.x, uv.x, p.beta, p.lb),
            nax_moe_situ(gv.y, uv.y, p.beta, p.lb),
            nax_moe_situ(gv.z, uv.z, p.beta, p.lb),
            nax_moe_situ(gv.w, uv.w, p.beta, p.lb));
        reinterpret_cast<device half4*>(act_sorted + ulong(m0 + r) * ulong(p.n_ff) + ulong(out_n0))[c4] = res;
    }
}

template <int BM, int SG>
static inline void run_moe_dn_w8a8(
    device int8_t* W,
    const device float* sw,
    device int8_t* act_sorted,
    const device float* sa,
    const device MoeTile* tiles,
    const device int* tok_sorted,
    const device int* slot_sorted,
    const device float* wt_sorted,
    device half* y_slots,
    constant MoeDnParams& p,
    uint3 tgid,
    uint tid,
    threadgroup half* sm_y,
    threadgroup float* sm_sw,
    threadgroup float* sm_wtsa,
    threadgroup int* sm_tok,
    threadgroup int* sm_slot
) {
    MoeTile tl = tiles[int(tgid.x)];
    int n0 = int(tgid.y) * 128;
    int exp_id = tl.e;
    int m0 = tl.m0;
    int nt = tl.nt;
    ulong exp_row = ulong(exp_id) * ulong(p.n_embd);
    device int8_t* we = W + exp_row * ulong(p.n_ff);
    const device float* swe = sw + exp_row + ulong(n0);

    for (int i = int(tid); i < 128; i += SG * 32) sm_sw[i] = swe[i];
    for (int i = int(tid); i < BM; i += SG * 32) {
        if (i < nt) {
            int r = m0 + i;
            sm_wtsa[i] = wt_sorted[r] * sa[r];
            sm_tok[i] = tok_sorted[r];
            sm_slot[i] = slot_sorted[r];
        } else {
            sm_wtsa[i] = 0.0f;
            sm_tok[i] = 0;
            sm_slot[i] = 0;
        }
    }

    int n_routes_pad = ((p.B * p.n_used + 255) & ~127);
    tensor<device int8_t, dextents<int, 2>, tensor_inline> tA(act_sorted, dextents<int, 2>(p.n_ff, n_routes_pad));
    tensor<device int8_t, dextents<int, 2>, tensor_inline> tB(we, dextents<int, 2>(p.n_ff, p.n_embd));
    constexpr auto desc = matmul2d_descriptor(BM, 128, dynamic_extent, false, true, false, matmul2d_descriptor::mode::multiply);
    matmul2d<desc, execution_simdgroups<SG>> op;
    auto acc = op.template get_destination_cooperative_tensor<nax_unqual_t<decltype(tA)>, nax_unqual_t<decltype(tB)>, int32_t>();
    auto sA = tA.slice(0, m0);
    auto sB = tB.slice(0, n0);
    op.run(sA, sB, acc);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (ushort i = 0; i < acc.get_capacity(); ++i) {
        if (!acc.is_valid_element(i)) continue;
        auto idx = acc.get_multidimensional_index(i);
        int ln = int(idx[0]), lm = int(idx[1]);
        sm_y[lm * 128 + ln] = half(float(acc[i]) * (sm_wtsa[lm] * sm_sw[ln]));
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    int c4 = int(tid & 31u);
    for (int r = int(tid >> 5); r < nt; r += SG) {
        ulong dst_off = (ulong(sm_tok[r]) * ulong(p.n_used) + ulong(sm_slot[r])) * ulong(p.n_embd) + ulong(n0);
        reinterpret_cast<device half4*>(y_slots + dst_off)[c4] = reinterpret_cast<threadgroup half4*>(sm_y + r * 128)[c4];
    }
}

kernel void mtl_nax_moe_dn_w8a8_32x128(
    device int8_t* W [[buffer(0)]],
    const device float* sw [[buffer(1)]],
    device int8_t* act_sorted [[buffer(2)]],
    const device float* sa [[buffer(3)]],
    const device MoeTile* tiles [[buffer(4)]],
    const device int* tok_sorted [[buffer(5)]],
    const device int* slot_sorted [[buffer(6)]],
    const device float* wt_sorted [[buffer(7)]],
    device half* y_slots [[buffer(8)]],
    constant MoeDnParams& p [[buffer(9)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    threadgroup half sm_y[32 * 128];
    threadgroup float sm_sw[128];
    threadgroup float sm_wtsa[32];
    threadgroup int sm_tok[32];
    threadgroup int sm_slot[32];
    run_moe_dn_w8a8<32, 2>(W, sw, act_sorted, sa, tiles, tok_sorted, slot_sorted, wt_sorted, y_slots, p, tgid, tid, sm_y, sm_sw, sm_wtsa, sm_tok, sm_slot);
}

kernel void mtl_nax_moe_dn_w8a8_64x128(
    device int8_t* W [[buffer(0)]],
    const device float* sw [[buffer(1)]],
    device int8_t* act_sorted [[buffer(2)]],
    const device float* sa [[buffer(3)]],
    const device MoeTile* tiles [[buffer(4)]],
    const device int* tok_sorted [[buffer(5)]],
    const device int* slot_sorted [[buffer(6)]],
    const device float* wt_sorted [[buffer(7)]],
    device half* y_slots [[buffer(8)]],
    constant MoeDnParams& p [[buffer(9)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    threadgroup half sm_y[64 * 128];
    threadgroup float sm_sw[128];
    threadgroup float sm_wtsa[64];
    threadgroup int sm_tok[64];
    threadgroup int sm_slot[64];
    run_moe_dn_w8a8<64, 4>(W, sw, act_sorted, sa, tiles, tok_sorted, slot_sorted, wt_sorted, y_slots, p, tgid, tid, sm_y, sm_sw, sm_wtsa, sm_tok, sm_slot);
}
