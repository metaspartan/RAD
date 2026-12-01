kernel void mtl_nax_gemm_i8_128x128_8sg_k128_vae_chw_coal(
    device int8_t* W [[buffer(0)]],
    device int8_t* X [[buffer(1)]],
    const device float* sw [[buffer(2)]],
    const device float* sx [[buffer(3)]],
    const device float* bias [[buffer(4)]],
    device float* y_chw [[buffer(5)]],
    constant RadVaeGemmChwParams& p [[buffer(6)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]])
{
    uint gx = uint((p.cout + 127) >> 7);
    uint gy = uint((p.spix + 127) >> 7);
    uint at = tgid.y * 16u + tgid.x;
    if (at >= gx * gy) return;
    uint2 tile = nax_f16_walk16(at, gx, gy);
    int n0 = int(tile.x) * 128;
    int m0 = int(tile.y) * 128;
    if (m0 >= p.spix || n0 >= p.cout) return;

    threadgroup float sm_sw[128];
    threadgroup float sm_b[128];
    threadgroup float sm_sx[128];
    if (tid < 128u) {
        int gn = n0 + int(tid);
        sm_sw[tid] = (gn < p.cout) ? sw[gn] : 0.0f;
        sm_b[tid] = (p.has_bias != 0 && gn < p.cout) ? bias[gn] : 0.0f;
    } else {
        uint lt = tid - 128u;
        int gm = m0 + int(lt);
        sm_sx[lt] = (gm < p.spix) ? sx[gm] : 0.0f;
    }

    int m_pad = (p.spix + 127) & ~127;
    int n_pad = (p.cout + 127) & ~127;
    tensor<device int8_t, dextents<int, 2>, tensor_inline> tA(X, dextents<int, 2>(p.k_pad, m_pad));
    tensor<device int8_t, dextents<int, 2>, tensor_inline> tB(W, dextents<int, 2>(p.k_pad, n_pad));
    constexpr auto desc = matmul2d_descriptor(128, 128, 128, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroups<8>> op;
    auto acc = op.template get_destination_cooperative_tensor<decltype(tA), decltype(tB), int32_t>();
    for (ushort e = 0; e < acc.get_capacity(); ++e) acc[e] = 0;
    for (int k0 = 0; k0 < p.k_pad; k0 += 128) {
        auto sA = tA.slice(k0, m0);
        auto sB = tB.slice(k0, n0);
        op.run(sA, sB, acc);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    ulong hw_tot = ulong(p.hout) * ulong(p.wout);
    ulong pix_base = ulong(p.y0) * ulong(p.wout) + ulong(m0);
    bool aligned4 = (m0 + 128 <= p.spix) && ((pix_base & 3ul) == 0ul) && ((hw_tot & 3ul) == 0ul);
    alignas(16) threadgroup float sm_out[32 * 128];
    for (int cp = 0; cp < 4; ++cp) {
        int n_off = cp * 32;
        if (n0 + n_off >= p.cout) break;
        for (ushort e = 0; e < acc.get_capacity(); ++e) {
            if (!acc.is_valid_element(e)) continue;
            auto idx = acc.get_multidimensional_index(e);
            int ln = int(idx[0]);
            if (ln >= n_off && ln < n_off + 32) {
                int lm = int(idx[1]);
                sm_out[(ln - n_off) * 128 + lm] = fma(float(acc[e]) * sm_sx[lm], sm_sw[ln], sm_b[ln]);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (aligned4 && n0 + n_off + 32 <= p.cout) {
            uint col32 = tid & 31u;
            uint ch0 = tid >> 5;
            for (uint ch = ch0; ch < 32u; ch += 8u) {
                *reinterpret_cast<device float4*>(y_chw + ulong(n0 + n_off + int(ch)) * hw_tot + pix_base + ulong(col32) * 4ul) =
                    *reinterpret_cast<threadgroup float4*>(sm_out + ch * 128u + col32 * 4u);
            }
        } else {
            int c_lim = min(32, p.cout - (n0 + n_off));
            int m_lim = min(128, p.spix - m0);
            int total = c_lim * m_lim;
            for (int idx = int(tid); idx < total; idx += 256) {
                int lc = idx / m_lim;
                int lm = idx - lc * m_lim;
                y_chw[ulong(n0 + n_off + lc) * hw_tot + pix_base + ulong(lm)] = sm_out[lc * 128 + lm];
            }
        }
        if (cp < 3) threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

kernel void mtl_nax_gemm_i8_128x128_8sg_vae_chw_coal(
    device int8_t* W [[buffer(0)]],
    device int8_t* X [[buffer(1)]],
    const device float* sw [[buffer(2)]],
    const device float* sx [[buffer(3)]],
    const device float* bias [[buffer(4)]],
    device float* y_chw [[buffer(5)]],
    constant RadVaeGemmChwParams& p [[buffer(6)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]])
{
    uint gx = uint((p.cout + 127) >> 7);
    uint gy = uint((p.spix + 127) >> 7);
    uint at = tgid.y * 16u + tgid.x;
    if (at >= gx * gy) return;
    uint2 tile = nax_f16_walk16(at, gx, gy);
    int n0 = int(tile.x) * 128;
    int m0 = int(tile.y) * 128;
    if (m0 >= p.spix || n0 >= p.cout) return;

    threadgroup float sm_sw[128];
    threadgroup float sm_b[128];
    threadgroup float sm_sx[128];
    if (tid < 128u) {
        int gn = n0 + int(tid);
        sm_sw[tid] = (gn < p.cout) ? sw[gn] : 0.0f;
        sm_b[tid] = (p.has_bias != 0 && gn < p.cout) ? bias[gn] : 0.0f;
    } else {
        uint lt = tid - 128u;
        int gm = m0 + int(lt);
        sm_sx[lt] = (gm < p.spix) ? sx[gm] : 0.0f;
    }

    int m_pad = (p.spix + 127) & ~127;
    int n_pad = (p.cout + 127) & ~127;
    tensor<device int8_t, dextents<int, 2>, tensor_inline> tA(X, dextents<int, 2>(p.k_pad, m_pad));
    tensor<device int8_t, dextents<int, 2>, tensor_inline> tB(W, dextents<int, 2>(p.k_pad, n_pad));
    constexpr auto desc = matmul2d_descriptor(128, 128, 64, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroups<8>> op;
    auto acc = op.template get_destination_cooperative_tensor<decltype(tA), decltype(tB), int32_t>();
    for (ushort e = 0; e < acc.get_capacity(); ++e) acc[e] = 0;
    for (int k0 = 0; k0 < p.k_pad; k0 += 64) {
        auto sA = tA.slice(k0, m0);
        auto sB = tB.slice(k0, n0);
        op.run(sA, sB, acc);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    ulong hw_tot = ulong(p.hout) * ulong(p.wout);
    ulong pix_base = ulong(p.y0) * ulong(p.wout) + ulong(m0);
    bool aligned4 = (m0 + 128 <= p.spix) && ((pix_base & 3ul) == 0ul) && ((hw_tot & 3ul) == 0ul);
    alignas(16) threadgroup float sm_out[32 * 128];
    for (int cp = 0; cp < 4; ++cp) {
        int n_off = cp * 32;
        if (n0 + n_off >= p.cout) break;
        for (ushort e = 0; e < acc.get_capacity(); ++e) {
            if (!acc.is_valid_element(e)) continue;
            auto idx = acc.get_multidimensional_index(e);
            int ln = int(idx[0]);
            if (ln >= n_off && ln < n_off + 32) {
                int lm = int(idx[1]);
                sm_out[(ln - n_off) * 128 + lm] = fma(float(acc[e]) * sm_sx[lm], sm_sw[ln], sm_b[ln]);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (aligned4 && n0 + n_off + 32 <= p.cout) {
            uint col32 = tid & 31u;
            uint ch0 = tid >> 5;
            for (uint ch = ch0; ch < 32u; ch += 8u) {
                *reinterpret_cast<device float4*>(y_chw + ulong(n0 + n_off + int(ch)) * hw_tot + pix_base + ulong(col32) * 4ul) =
                    *reinterpret_cast<threadgroup float4*>(sm_out + ch * 128u + col32 * 4u);
            }
        } else {
            int c_lim = min(32, p.cout - (n0 + n_off));
            int m_lim = min(128, p.spix - m0);
            int total = c_lim * m_lim;
            for (int idx = int(tid); idx < total; idx += 256) {
                int lc = idx / m_lim;
                int lm = idx - lc * m_lim;
                y_chw[ulong(n0 + n_off + lc) * hw_tot + pix_base + ulong(lm)] = sm_out[lc * 128 + lm];
            }
        }
        if (cp < 3) threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

kernel void mtl_nax_gemv_q4_0_tp_b1_8sg(
    const device uchar* W [[buffer(0)]],
    const device q8_1_blk* xq [[buffer(1)]],
    device float* Y [[buffer(2)]],
    constant GemmParams& p [[buffer(3)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]])
{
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
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    for (int b = int(wid); b < nblk; b += 8) {
        const device uchar* bp = tbase + ulong(b) * 576ul;
        uint4 wv = reinterpret_cast<const device uint4*>(bp)[lane];
        half4 dw = reinterpret_cast<const device half4*>(bp + 512ul)[cy];
        const device q8_1_blk& xb = xq[b];
        half4 hqlo = half4(xb.q[cx]);
        half4 hqhi = half4(xb.q[4 + cx]);
        float qsum8 = 8.0f * (float(hqlo.x) + float(hqlo.y) + float(hqlo.z) + float(hqlo.w)
                            + float(hqhi.x) + float(hqhi.y) + float(hqhi.z) + float(hqhi.w));
        float xd = xb.d;
        uint w[4] = {wv.x, wv.y, wv.z, wv.w};
        float d[4] = {float(dw.x) * xd, float(dw.y) * xd, float(dw.z) * xd, float(dw.w) * xd};
        #pragma unroll
        for (int q = 0; q < 4; ++q) {
            half4 lo = half4(as_type<uchar4>(w[q] & 0x0f0f0f0fu));
            half4 hi = half4(as_type<uchar4>((w[q] >> 4) & 0x0f0f0f0fu));
            half4 prod = fma(lo, hqlo, hi * hqhi);
            float si = (float(prod.x) + float(prod.y) + float(prod.z) + float(prod.w)) - qsum8;
            acc[q] = fma(d[q], si, acc[q]);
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
    if (tid < 32u && row_base + int(tid) < p.n) {
        Y[row_base + int(tid)] = (sm[0][tid] + sm[1][tid] + sm[2][tid] + sm[3][tid])
                               + (sm[4][tid] + sm[5][tid] + sm[6][tid] + sm[7][tid]);
    }
}

kernel void mtl_nax_gemm_q4_0_tp_f16_b32(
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
    ulong tile_bytes = ulong(nblk) * 576ul;
    int cy = int(((lane >> 1u) & 3u) | ((lane >> 2u) & 4u));
    threadgroup float sm_p[4][32 * 32];

    if (row_base < p.n) {
        const device uchar* tbase = W + ulong(n_tile) * tile_bytes;
        tensor<device half, dextents<int, 2>, tensor_inline> tA(Xh, dextents<int, 2>(p.k, p.B + 64));
        constexpr auto desc = matmul2d_descriptor(32, 32, 32, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
        matmul2d<desc, execution_simdgroup> op;
        auto ct_b = op.template get_right_input_cooperative_tensor<half, half, float>();
        auto acc = op.template get_destination_cooperative_tensor<decltype(tA), decltype(ct_b), float>();
        for (ushort e = 0; e < acc.get_capacity(); ++e) acc[e] = 0.0f;

        int b = ks;
        if (b < nblk) {
            const device uchar* bp = tbase + ulong(b) * 576ul;
            uint4 wv = reinterpret_cast<const device uint4*>(bp)[lane];
            half4 dw = reinterpret_cast<const device half4*>(bp + 512ul)[cy];
            for (; b < nblk; b += 2) {
                uint w[4] = {wv.x, wv.y, wv.z, wv.w};
                half d[4] = {dw.x, dw.y, dw.z, dw.w};
                uint4 wv_next;
                half4 dw_next;
                if (b + 2 < nblk) {
                    const device uchar* bp_next = tbase + ulong(b + 2) * 576ul;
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
                auto sA = tA.slice(b * 32, 0);
                op.run(sA, ct_b, acc);
                wv = wv_next;
                dw = dw_next;
            }
        }
        tensor<threadgroup float, dextents<int, 2>, tensor_inline> tS(&sm_p[sg][0], dextents<int, 2>(32, 32));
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

kernel void mtl_nax_qkvrg_q4_tp_f16_b32(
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
        int tail_row = int(tgid) - q4_tgs;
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
        float acc[32];
        for (int m = 0; m < p.B; ++m) acc[m] = 0.0f;
        uint tid = uint(sg) * 32u + uint(lane);
        for (int j = int(tid); j < k4; j += 128) {
            ushort4 wu = w4[j];
            float4 wv(as_type<float>(uint(wu.x) << 16), as_type<float>(uint(wu.y) << 16), as_type<float>(uint(wu.z) << 16), as_type<float>(uint(wu.w) << 16));
            for (int m = 0; m < p.B; ++m) {
                const device half4* xm = reinterpret_cast<const device half4*>(Xht + ulong(m) * ulong(p.k));
                acc[m] += dot(wv, float4(xm[j]));
            }
        }
        threadgroup float sm_t[4][32];
        for (int m = 0; m < p.B; ++m) {
            float s = simd_sum(acc[m]);
            if (lane == 0u) sm_t[sg][m] = s;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg == 0 && int(lane) < p.B) {
            Yt[ulong(lane) * ulong(n_out) + ulong(r_local)] = sm_t[0][lane] + sm_t[1][lane] + sm_t[2][lane] + sm_t[3][lane];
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
    constexpr auto desc = matmul2d_descriptor(32, 32, 32, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroup> op;
    auto ct_b = op.template get_right_input_cooperative_tensor<half, half, float>();
    auto acc = op.template get_destination_cooperative_tensor<decltype(tA), decltype(ct_b), float>();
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
            auto sA = tA.slice(b * 32, 0);
            op.run(sA, ct_b, acc);
            wv_u = wv_next;
            dw = dw_next;
        }
    }

    threadgroup float sm_p[4][32 * 32];
    tensor<threadgroup float, dextents<int, 2>, tensor_inline> tS(&sm_p[sg][0], dextents<int, 2>(32, 32));
    acc.store(tS);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (n0 + int(lane) < n_out) {
        for (int lm = int(sg); lm < p.B; lm += 4) {
            int off = lm * 32 + int(lane);
            Y[ulong(lm) * ulong(n_out) + ulong(n0 + int(lane))] = sm_p[0][off] + sm_p[1][off] + sm_p[2][off] + sm_p[3][off];
        }
    }
}

kernel void mtl_nax_gemm_q2_soa_pf128x128(
    const device uchar* W [[buffer(0)]],
    device half* X [[buffer(1)]],
    device float* Y [[buffer(2)]],
    constant GemmParams& p [[buffer(3)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    uint gx = uint((p.n + 127) >> 7);
    uint gy = uint((p.B + 127) >> 7);
    uint at = tgid.y * 16u + tgid.x;
    if (at >= gx * gy) return;
    uint2 tile = nax_f16_walk16(at, gx, gy);
    int n0 = int(tile.x) * 128;
    int m0 = int(tile.y) * 128;
    if (m0 >= p.B || n0 >= p.n) return;
    int nblk = p.k >> 6;
    ulong rbytes = (ulong(nblk) * 18ul + 15ul) & ~15ul;
    threadgroup half smB[128][64];
    tensor<device half, dextents<int, 2>, tensor_inline> tA(X, dextents<int, 2>(p.k, p.B));
    tensor<threadgroup half, dextents<int, 2>, tensor_inline> tB(&smB[0][0], dextents<int, 2>(64, 128), array<int, 2>{1, 64});
    constexpr auto desc = matmul2d_descriptor(128, 128, 64, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroups<8>> op;
    auto acc = op.template get_destination_cooperative_tensor<decltype(tA), decltype(tB), float>();
    for (ushort e = 0; e < acc.get_capacity(); ++e) acc[e] = 0.0f;
    int br = int(tid >> 1);
    int bh = int(tid & 1u);
    int gn_b = n0 + br;
    const device uchar* wrow = (gn_b < p.n) ? (W + ulong(gn_b) * rbytes) : nullptr;
    const device uint2* wq2 = wrow ? reinterpret_cast<const device uint2*>(wrow) : nullptr;
    const device half* wd = wrow ? reinterpret_cast<const device half*>(wrow + ulong(nblk) * 16ul) : nullptr;
    for (int b = 0; b < nblk; ++b) {
        threadgroup half2* db = reinterpret_cast<threadgroup half2*>(&smB[br][bh * 32]);
        if (wrow != nullptr) {
            uint2 wv = wq2[b * 2 + bh];
            half2 dv = half2(wd[b]);
            half2 m5d = half2(-5.0h) * dv;
            nax_q2_soa_unpack16(wv.x, dv, m5d, db);
            nax_q2_soa_unpack16(wv.y, dv, m5d, db + 8);
        } else {
            #pragma unroll
            for (int i = 0; i < 16; ++i) db[i] = half2(0.0h);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        auto sA = tA.slice(b * 64, m0);
        op.run(sA, tB, acc);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (m0 + 128 <= p.B && n0 + 128 <= p.n) {
        tensor<device float, dextents<int, 2>, tensor_inline> tC(Y, dextents<int, 2>(p.n, p.B));
        auto sC = tC.slice(n0, m0);
        acc.store(sC);
    } else {
        for (ushort e = 0; e < acc.get_capacity(); ++e) {
            if (!acc.is_valid_element(e)) continue;
            auto idx = acc.get_multidimensional_index(e);
            int gn = n0 + int(idx[0]), gm = m0 + int(idx[1]);
            if (gm < p.B && gn < p.n) Y[ulong(gm) * ulong(p.n) + ulong(gn)] = float(acc[e]);
        }
    }
}
