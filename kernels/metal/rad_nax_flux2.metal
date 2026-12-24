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
    constexpr auto desc = matmul2d_descriptor(128, 128, dynamic_extent, false, true, false, matmul2d_descriptor::mode::multiply);
    matmul2d<desc, execution_simdgroups<8>> op;
    auto acc = op.template get_destination_cooperative_tensor<nax_unqual_t<decltype(tA)>, nax_unqual_t<decltype(tB)>, int32_t>();
    auto sA = tA.slice(0, m0);
    auto sB = tB.slice(0, n0);
    op.run(sA, sB, acc);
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
    constexpr auto desc = matmul2d_descriptor(128, 128, dynamic_extent, false, true, false, matmul2d_descriptor::mode::multiply);
    matmul2d<desc, execution_simdgroups<8>> op;
    auto acc = op.template get_destination_cooperative_tensor<nax_unqual_t<decltype(tA)>, nax_unqual_t<decltype(tB)>, int32_t>();
    auto sA = tA.slice(0, m0);
    auto sB = tB.slice(0, n0);
    op.run(sA, sB, acc);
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
            const device q8_1_blk& xb = xq[b];
            half4 hqlo = half4(xb.q[cx]);
            half4 hqhi = half4(xb.q[4 + cx]);
            half2 h2 = (hqlo.xy + hqlo.zw) + (hqhi.xy + hqhi.zw);
            half mq8 = half(-8.0h) * (h2.x + h2.y);
            float xd = xb.d;
            uint w[4] = {wv.x, wv.y, wv.z, wv.w};
            float d[4] = {float(dw.x) * xd, float(dw.y) * xd, float(dw.z) * xd, float(dw.w) * xd};
            #pragma unroll
            for (int q = 0; q < 4; ++q) {
                half4 prod = fma(half4(as_type<uchar4>(w[q] & 0x0f0f0f0fu)), hqlo, half4(as_type<uchar4>((w[q] >> 4) & 0x0f0f0f0fu)) * hqhi);
                half2 p2 = prod.xy + prod.zw;
                acc[q] = fma(d[q], float((p2.x + p2.y) + mq8), acc[q]);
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
    uint2 tgid [[threadgroup_position_in_grid]],
    ushort lane [[thread_index_in_simdgroup]],
    ushort sg [[simdgroup_index_in_threadgroup]]
) {
    int n_sub = int(sg >> 1);
    int ks = int(sg & 1);
    int n_tile = int(tgid.x) * 2 + n_sub;
    int m0 = int(tgid.y) * 32;
    if (m0 >= p.B) return;
    int nb = min(32, p.B - m0);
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
        auto acc = op.template get_destination_cooperative_tensor<nax_unqual_t<decltype(tA)>, nax_unqual_t<decltype(ct_b)>, float>();
        for (ushort e = 0; e < acc.get_capacity(); ++e) acc[e] = 0.0f;

        int chunk = (nblk + 1) >> 1;
        int b0 = ks * chunk;
        int b1 = min(nblk, b0 + chunk);
        if (b0 < b1) {
            const device uchar* bp = tbase + ulong(b0) * 576ul;
            uint4 wv = reinterpret_cast<const device uint4*>(bp)[lane];
            half4 dw = reinterpret_cast<const device half4*>(bp + 512ul)[cy];
            for (int b = b0; b < b1; ++b) {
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
        tensor<threadgroup float, dextents<int, 2>, tensor_inline> tS(&sm_p[sg][0], dextents<int, 2>(32, 32));
        acc.store(tS);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (row_base + int(lane) < p.n) {
        int b0 = n_sub * 2;
        for (int lm = ks; lm < nb; lm += 2) {
            Y[ulong(m0 + lm) * ulong(p.n) + ulong(row_base + int(lane))] = sm_p[b0][lm * 32 + int(lane)] + sm_p[b0 + 1][lm * 32 + int(lane)];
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

inline void nax_q2_swz16_i8(uint w, char4 sv, threadgroup char4* dst) {
    dst[0] = char4(int(w & 3u) - 1, int((w >> 16) & 3u) - 1, int((w >> 2) & 3u) - 1, int((w >> 18) & 3u) - 1) * sv;
    dst[1] = char4(int((w >> 4) & 3u) - 1, int((w >> 20) & 3u) - 1, int((w >> 6) & 3u) - 1, int((w >> 22) & 3u) - 1) * sv;
    dst[2] = char4(int((w >> 8) & 3u) - 1, int((w >> 24) & 3u) - 1, int((w >> 10) & 3u) - 1, int((w >> 26) & 3u) - 1) * sv;
    dst[3] = char4(int((w >> 12) & 3u) - 1, int((w >> 28) & 3u) - 1, int((w >> 14) & 3u) - 1, int((w >> 30) & 3u) - 1) * sv;
}

inline void nax_q2_swz64_i8(uint4 wv, int8_t s, threadgroup char4* dst) {
    char4 sv = char4(s);
    nax_q2_swz16_i8(wv.x, sv, dst);
    nax_q2_swz16_i8(wv.y, sv, dst + 4);
    nax_q2_swz16_i8(wv.z, sv, dst + 8);
    nax_q2_swz16_i8(wv.w, sv, dst + 12);
}

inline void nax_q2_swz16_f16_c(uint w, half4 dv, half4 mdv, threadgroup half4* dst) {
    dst[0] = fma(half4(as_type<uchar4>(w & 0x03030303u)), dv, mdv);
    dst[1] = fma(half4(as_type<uchar4>((w >> 2) & 0x03030303u)), dv, mdv);
    dst[2] = fma(half4(as_type<uchar4>((w >> 4) & 0x03030303u)), dv, mdv);
    dst[3] = fma(half4(as_type<uchar4>((w >> 6) & 0x03030303u)), dv, mdv);
}

kernel void mtl_nax_gemm_q2_soa_pf128x128(
    const device uchar* W [[buffer(0)]],
    device half* X [[buffer(1)]],
    device float* Y [[buffer(2)]],
    constant GemmParams& p [[buffer(3)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]]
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
    threadgroup half smB[128][64];
    tensor<device half, dextents<int, 2>, tensor_inline> tA(X, dextents<int, 2>(p.k, p.B));
    tensor<threadgroup half, dextents<int, 2>, tensor_inline> tB(&smB[0][0], dextents<int, 2>(64, 128), array<int, 2>{1, 64});
    constexpr auto desc = matmul2d_descriptor(128, 128, 64, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroups<8>> op;
    auto acc = op.template get_destination_cooperative_tensor<nax_unqual_t<decltype(tA)>, nax_unqual_t<decltype(tB)>, float>();
    for (ushort e = 0; e < acc.get_capacity(); ++e) acc[e] = 0.0f;
    int tr = int(sg >> 1);
    int bh = int(sg & 1u);
    int br = tr * 32 + int(lane);
    int ntiles = (p.n + 31) >> 5;
    int tile_id = (n0 >> 5) + tr;
    bool valid_t = (tile_id < ntiles);
    ulong tbase = ulong(tile_id) * ulong(nblk);
    for (int b = 0; b < nblk; ++b) {
        threadgroup half4* db = reinterpret_cast<threadgroup half4*>(&smB[br][bh * 32]);
        if (valid_t) {
            const device uchar* tb = W + (tbase + ulong(b)) * 576ul;
            uint4 wv = reinterpret_cast<const device uint4*>(tb)[lane];
            half4 dv = half4(reinterpret_cast<const device half*>(tb + 512ul)[lane]);
            half4 mdv = -dv;
            if (bh == 0) {
                nax_q2_swz16_f16_c(wv.x, dv, mdv, db);
                nax_q2_swz16_f16_c(wv.y, dv, mdv, db + 4);
            } else {
                nax_q2_swz16_f16_c(wv.z, dv, mdv, db);
                nax_q2_swz16_f16_c(wv.w, dv, mdv, db + 4);
            }
        } else {
            #pragma unroll
            for (int i = 0; i < 8; ++i) db[i] = half4(0.0h);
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

kernel void mtl_nax_gemm_q2_soa_i8_pf128x128(
    const device uchar* W [[buffer(0)]],
    const device int8_t* di8 [[buffer(1)]],
    device int8_t* X [[buffer(2)]],
    device float* Y [[buffer(3)]],
    const device float* sw [[buffer(4)]],
    const device float* sx [[buffer(5)]],
    constant GemmParams& p [[buffer(6)]],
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
    int m_pad = (p.B + 127) & ~127;
    threadgroup int8_t smB[128][128];
    tensor<device int8_t, dextents<int, 2>, tensor_inline> tA(X, dextents<int, 2>(p.k, m_pad));
    tensor<threadgroup int8_t, dextents<int, 2>, tensor_inline> tB(&smB[0][0], dextents<int, 2>(128, 128), array<int, 2>{1, 128});
    constexpr auto desc = matmul2d_descriptor(128, 128, 128, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroups<8>> op;
    auto acc = op.template get_destination_cooperative_tensor<nax_unqual_t<decltype(tA)>, nax_unqual_t<decltype(tB)>, int32_t>();
    for (ushort e = 0; e < acc.get_capacity(); ++e) acc[e] = 0;
    int br = int(tid >> 1);
    int bh = int(tid & 1u);
    int gn_b = n0 + br;
    const device uint4* wq4 = (gn_b < p.n) ? reinterpret_cast<const device uint4*>(W + ulong(gn_b) * rbytes) : nullptr;
    const device int8_t* drow = (gn_b < p.n) ? (di8 + ulong(gn_b) * ulong(nblk)) : nullptr;
    uint4 wv_cur = (wq4 != nullptr && bh < nblk) ? wq4[bh] : uint4(0u);
    int8_t ds_cur = (drow != nullptr && bh < nblk) ? drow[bh] : int8_t(0);
    for (int b0 = 0; b0 < nblk; b0 += 2) {
        threadgroup char4* dst = reinterpret_cast<threadgroup char4*>(&smB[br][bh * 64]);
        if (wq4 != nullptr && b0 + bh < nblk) {
            nax_q2_swz64_i8(wv_cur, ds_cur, dst);
        } else {
            #pragma unroll
            for (int i = 0; i < 16; ++i) dst[i] = char4(0);
        }
        uint4 wv_nxt = (wq4 != nullptr && b0 + 2 + bh < nblk) ? wq4[b0 + 2 + bh] : uint4(0u);
        int8_t ds_nxt = (drow != nullptr && b0 + 2 + bh < nblk) ? drow[b0 + 2 + bh] : int8_t(0);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        auto sA = tA.slice(b0 * 64, m0);
        op.run(sA, tB, acc);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        wv_cur = wv_nxt;
        ds_cur = ds_nxt;
    }
    threadgroup float* sm_sw = reinterpret_cast<threadgroup float*>(&smB[0][0]);
    threadgroup float* sm_sx = sm_sw + 128;
    if (tid < 128u) {
        sm_sw[tid] = (n0 + int(tid) < p.n) ? sw[n0 + int(tid)] : 0.0f;
    } else {
        uint lt = tid - 128u;
        sm_sx[lt] = (m0 + int(lt) < p.B) ? sx[m0 + int(lt)] : 0.0f;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (ushort e = 0; e < acc.get_capacity(); ++e) {
        if (!acc.is_valid_element(e)) continue;
        auto idx = acc.get_multidimensional_index(e);
        int ln = int(idx[0]), lm = int(idx[1]);
        int gn = n0 + ln, gm = m0 + lm;
        if (gm < p.B && gn < p.n) {
            Y[ulong(gm) * ulong(p.n) + ulong(gn)] = float(acc[e]) * sm_sx[lm] * sm_sw[ln];
        }
    }
}

kernel void mtl_nax_gemm_q2_soa_i8_pf64x128(
    const device uchar* W [[buffer(0)]],
    const device int8_t* di8 [[buffer(1)]],
    device int8_t* X [[buffer(2)]],
    device float* Y [[buffer(3)]],
    const device float* sw [[buffer(4)]],
    const device float* sx [[buffer(5)]],
    constant GemmParams& p [[buffer(6)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    uint gx = uint((p.n + 127) >> 7);
    uint gy = uint((p.B + 63) >> 6);
    uint at = tgid.y * 16u + tgid.x;
    if (at >= gx * gy) return;
    uint2 tile = nax_f16_walk16(at, gx, gy);
    int n0 = int(tile.x) * 128;
    int m0 = int(tile.y) * 64;
    if (m0 >= p.B || n0 >= p.n) return;
    int nblk = p.k >> 6;
    ulong rbytes = (ulong(nblk) * 18ul + 15ul) & ~15ul;
    int m_pad = (p.B + 63) & ~63;
    threadgroup int8_t smB[128][128];
    tensor<device int8_t, dextents<int, 2>, tensor_inline> tA(X, dextents<int, 2>(p.k, m_pad));
    tensor<threadgroup int8_t, dextents<int, 2>, tensor_inline> tB(&smB[0][0], dextents<int, 2>(128, 128), array<int, 2>{1, 128});
    constexpr auto desc = matmul2d_descriptor(64, 128, 128, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroups<4>> op;
    auto acc = op.template get_destination_cooperative_tensor<nax_unqual_t<decltype(tA)>, nax_unqual_t<decltype(tB)>, int32_t>();
    for (ushort e = 0; e < acc.get_capacity(); ++e) acc[e] = 0;
    int br = int(tid);
    int gn_b = n0 + br;
    const device uint4* wq4 = (gn_b < p.n) ? reinterpret_cast<const device uint4*>(W + ulong(gn_b) * rbytes) : nullptr;
    const device int8_t* drow = (gn_b < p.n) ? (di8 + ulong(gn_b) * ulong(nblk)) : nullptr;
    for (int b0 = 0; b0 < nblk; b0 += 2) {
        threadgroup char4* dst0 = reinterpret_cast<threadgroup char4*>(&smB[br][0]);
        threadgroup char4* dst1 = reinterpret_cast<threadgroup char4*>(&smB[br][64]);
        if (wq4 != nullptr) {
            nax_q2_swz64_i8(wq4[b0], drow[b0], dst0);
            if (b0 + 1 < nblk) {
                nax_q2_swz64_i8(wq4[b0 + 1], drow[b0 + 1], dst1);
            } else {
                #pragma unroll
                for (int i = 0; i < 16; ++i) dst1[i] = char4(0);
            }
        } else {
            #pragma unroll
            for (int i = 0; i < 16; ++i) { dst0[i] = char4(0); dst1[i] = char4(0); }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        auto sA = tA.slice(b0 * 64, m0);
        op.run(sA, tB, acc);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    threadgroup float* sm_sw = reinterpret_cast<threadgroup float*>(&smB[0][0]);
    threadgroup float* sm_sx = sm_sw + 128;
    sm_sw[tid] = (n0 + int(tid) < p.n) ? sw[n0 + int(tid)] : 0.0f;
    if (tid < 64u) sm_sx[tid] = (m0 + int(tid) < p.B) ? sx[m0 + int(tid)] : 0.0f;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (ushort e = 0; e < acc.get_capacity(); ++e) {
        if (!acc.is_valid_element(e)) continue;
        auto idx = acc.get_multidimensional_index(e);
        int ln = int(idx[0]), lm = int(idx[1]);
        int gn = n0 + ln, gm = m0 + lm;
        if (gm < p.B && gn < p.n) {
            Y[ulong(gm) * ulong(p.n) + ulong(gn)] = float(acc[e]) * sm_sx[lm] * sm_sw[ln];
        }
    }
}

struct RadLlmGqaPreNax256Params {
    int pos0; int B; int n_head; int n_head_kv; int dh; int max_ctx; int swa_window; float softcap; int use_mask;
};

union LlmNaxSP256 {
    float s64[32 * 64];
    half p64[32 * 64];
    struct {
        float s[32 * 32];
        half kv[32 * 128];
    } tail;
};

kernel void mtl_nax_llm_gqa_prefill_d256(
    device const float* q [[buffer(0)]],
    device half* kc [[buffer(1)]],
    device half* vc [[buffer(2)]],
    device const int* attn_mask [[buffer(3)]],
    device float* out [[buffer(4)]],
    constant RadLlmGqaPreNax256Params& p [[buffer(5)]],
    uint2 gid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    int h = int(gid.x);
    int q0 = int(gid.y) * 32;
    if (h >= p.n_head || q0 >= p.B) return;
    int kh = h * p.n_head_kv / p.n_head;
    float scale = rsqrt(256.0f);
    constexpr float kLog2E = 1.4426950408889634f;
    float scale_l2 = scale * kLog2E;
    int stride_q = p.n_head * 256;
    int stride_kv = p.n_head_kv * 256;

    threadgroup half sm_q0[32 * 128];
    threadgroup half sm_q1[32 * 128];
    threadgroup LlmNaxSP256 sm_sp;
    threadgroup float sm_m[32];
    threadgroup float sm_l[32];
    threadgroup float sm_eo[32];
    threadgroup int sm_any[4];

    for (int idx4 = int(tid); idx4 < 32 * 32; idx4 += 128) {
        int r = idx4 >> 5;
        int d4 = idx4 & 31;
        int gt = q0 + r;
        threadgroup half4* dst0 = reinterpret_cast<threadgroup half4*>(sm_q0 + r * 128 + d4 * 4);
        threadgroup half4* dst1 = reinterpret_cast<threadgroup half4*>(sm_q1 + r * 128 + d4 * 4);
        if (gt < p.B) {
            ulong qbase = ulong(gt) * ulong(stride_q) + ulong(h) * 256ul;
            *dst0 = half4(*reinterpret_cast<const device float4*>(q + qbase + ulong(d4 * 4)));
            *dst1 = half4(*reinterpret_cast<const device float4*>(q + qbase + 128ul + ulong(d4 * 4)));
        } else {
            *dst0 = half4(0.0h);
            *dst1 = half4(0.0h);
        }
    }
    if (tid < 32u) {
        sm_m[tid] = -1e30f;
        sm_l[tid] = 0.0f;
        sm_eo[tid] = 1.0f;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    int nt = min(32, p.B - q0);
    int max_q_pos = p.pos0 + min(q0 + 31, p.B - 1);
    int min_q_pos = p.pos0 + q0;
    int k_start = 0;
    if (p.swa_window > 0 && min_q_pos + 1 > p.swa_window) {
        k_start = (min_q_pos + 1 - p.swa_window) & ~31;
    }
    int k_end = max_q_pos + 1;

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
            bool full_valid = (nt == 32 && (k0 + 63) <= min_q_pos && p.use_mask == 0 && p.softcap <= 0.0f && (p.swa_window <= 0 || (max_q_pos - k0) < p.swa_window));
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
                    if (lane == 0u) {
                        sm_eo[row] = eo;
                        sm_m[row] = m_new;
                        sm_l[row] = sm_l[row] * eo + lsum;
                    }
                }
            } else {
                int ks0 = k0 + c0, ks1 = k0 + c1;
                bool km0 = true, km1 = true;
                if (p.use_mask != 0) {
                    int m0 = ks0 - p.pos0;
                    int m1 = ks1 - p.pos0;
                    if (m0 >= 0 && m0 < p.B && attn_mask[m0] == 0) km0 = false;
                    if (m1 >= 0 && m1 < p.B && attn_mask[m1] == 0) km1 = false;
                }
                for (int r = 0; r < 8; ++r) {
                    int row = rbase + r;
                    int gt = q0 + row;
                    int qpos = p.pos0 + gt;
                    int win_lo = (p.swa_window > 0 && qpos + 1 > p.swa_window) ? (qpos + 1 - p.swa_window) : 0;
                    bool v0 = (gt < p.B) && km0 && (ks0 <= qpos) && (ks0 >= win_lo);
                    bool v1 = (gt < p.B) && km1 && (ks1 <= qpos) && (ks1 >= win_lo);
                    float sc0 = -1e30f, sc1 = -1e30f;
                    if (v0) {
                        sc0 = sm_sp.s64[row * 64 + c0] * scale;
                        if (p.softcap > 0.0f) sc0 = p.softcap * tanh(sc0 / p.softcap);
                        sc0 *= kLog2E;
                    }
                    if (v1) {
                        sc1 = sm_sp.s64[row * 64 + c1] * scale;
                        if (p.softcap > 0.0f) sc1 = p.softcap * tanh(sc1 / p.softcap);
                        sc1 *= kLog2E;
                    }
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
                    if (lane == 0u) {
                        sm_eo[row] = eo;
                        sm_m[row] = m_new;
                        sm_l[row] = sm_l[row] * eo + lsum;
                    }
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
            int r = idx4 >> 5;
            int d4 = idx4 & 31;
            threadgroup half4* dk = reinterpret_cast<threadgroup half4*>(sm_sp.tail.kv + r * 128 + d4 * 4);
            if (r < klim) {
                ulong off = ulong(k0 + r) * ulong(stride_kv) + ulong(kh) * 256ul + ulong(d4 * 4);
                *dk = *reinterpret_cast<const device half4*>(kc + off);
            } else {
                *dk = half4(0.0h);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        auto acc_s = op_qk_m.template get_destination_cooperative_tensor<nax_unqual_t<decltype(tQ0)>, nax_unqual_t<decltype(tKV)>, float>();
        op_qk_m.run(tQ0, tKV, acc_s);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (int idx4 = int(tid); idx4 < 32 * 32; idx4 += 128) {
            int r = idx4 >> 5;
            int d4 = idx4 & 31;
            threadgroup half4* dk = reinterpret_cast<threadgroup half4*>(sm_sp.tail.kv + r * 128 + d4 * 4);
            if (r < klim) {
                ulong off = ulong(k0 + r) * ulong(stride_kv) + ulong(kh) * 256ul + 128ul + ulong(d4 * 4);
                *dk = *reinterpret_cast<const device half4*>(kc + off);
            } else {
                *dk = half4(0.0h);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        op_qk_a.run(tQ1, tKV, acc_s);
        acc_s.store(tS32);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        half p_reg[8];
        bool local_rescale = false;
        int ks = k0 + int(lane);
        bool k_mask_ok = (int(lane) < klim);
        if (k_mask_ok && p.use_mask != 0) {
            int m_idx = ks - p.pos0;
            if (m_idx >= 0 && m_idx < p.B && attn_mask[m_idx] == 0) {
                k_mask_ok = false;
            }
        }
        for (int r = 0; r < 8; ++r) {
            int row = rbase + r;
            int gt = q0 + row;
            int qpos = p.pos0 + gt;
            int win_lo = (p.swa_window > 0 && qpos + 1 > p.swa_window) ? (qpos + 1 - p.swa_window) : 0;
            bool valid = (gt < p.B) && k_mask_ok && (ks <= qpos) && (ks >= win_lo);
            float sc = -1e30f;
            if (valid) {
                sc = sm_sp.tail.s[row * 32 + int(lane)] * scale;
                if (p.softcap > 0.0f) {
                    sc = p.softcap * tanh(sc / p.softcap);
                }
                sc *= kLog2E;
            }
            float mt = simd_max(sc);
            float m_old = sm_m[row];
            float m_new = fmax(m_old, mt);
            float eo = (m_old > -1e29f) ? ((m_new > m_old) ? exp2(m_old - m_new) : 1.0f) : 0.0f;
            if (eo != 1.0f) local_rescale = true;
            float pv = (valid && m_new > -1e29f) ? exp2(sc - m_new) : 0.0f;
            float lsum = simd_sum(pv);
            p_reg[r] = half(pv);
            if (lane == 0u) {
                sm_eo[row] = eo;
                sm_m[row] = m_new;
                sm_l[row] = sm_l[row] * eo + lsum;
            }
        }
        if (lane == 0u) sm_any[sg] = local_rescale ? 1 : 0;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        threadgroup half* sm_p32 = reinterpret_cast<threadgroup half*>(sm_sp.tail.s);
        for (int r = 0; r < 8; ++r) {
            sm_p32[(rbase + r) * 32 + int(lane)] = p_reg[r];
        }
        if ((sm_any[0] | sm_any[1] | sm_any[2] | sm_any[3]) != 0) {
            for (ushort e = 0; e < acc_o0.get_capacity(); ++e) {
                if (!acc_o0.is_valid_element(e)) continue;
                float eo = sm_eo[int(acc_o0.get_multidimensional_index(e)[1])];
                acc_o0[e] *= eo;
                acc_o1[e] *= eo;
            }
        }
        for (int idx4 = int(tid); idx4 < 32 * 32; idx4 += 128) {
            int r = idx4 >> 5;
            int d4 = idx4 & 31;
            threadgroup half4* dv = reinterpret_cast<threadgroup half4*>(sm_sp.tail.kv + r * 128 + d4 * 4);
            if (r < klim) {
                ulong off = ulong(k0 + r) * ulong(stride_kv) + ulong(kh) * 256ul + ulong(d4 * 4);
                *dv = *reinterpret_cast<const device half4*>(vc + off);
            } else {
                *dv = half4(0.0h);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        op_pv.run(tP32, tKV, acc_o0);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (int idx4 = int(tid); idx4 < 32 * 32; idx4 += 128) {
            int r = idx4 >> 5;
            int d4 = idx4 & 31;
            threadgroup half4* dv = reinterpret_cast<threadgroup half4*>(sm_sp.tail.kv + r * 128 + d4 * 4);
            if (r < klim) {
                ulong off = ulong(k0 + r) * ulong(stride_kv) + ulong(kh) * 256ul + 128ul + ulong(d4 * 4);
                *dv = *reinterpret_cast<const device half4*>(vc + off);
            } else {
                *dv = half4(0.0h);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        op_pv.run(tP32, tKV, acc_o1);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        k0 += 32;
    }

    for (ushort e = 0; e < acc_o0.get_capacity(); ++e) {
        if (!acc_o0.is_valid_element(e)) continue;
        auto idx = acc_o0.get_multidimensional_index(e);
        int d = int(idx[0]);
        int r = int(idx[1]);
        int gt = q0 + r;
        if (gt < p.B && d < 128) {
            float inv_l = sm_l[r] > 0.0f ? (1.0f / sm_l[r]) : 0.0f;
            ulong obase = ulong(gt) * ulong(stride_q) + ulong(h) * 256ul;
            out[obase + ulong(d)] = float(acc_o0[e]) * inv_l;
            out[obase + 128ul + ulong(d)] = float(acc_o1[e]) * inv_l;
        }
    }
}

kernel void mtl_nax_gemm_i8_32x128_4sg_k128(
    device int8_t* W [[buffer(0)]],
    device int8_t* X [[buffer(1)]],
    device float* Y [[buffer(2)]],
    const device float* sw [[buffer(3)]],
    const device float* sx [[buffer(4)]],
    constant GemmParams& p [[buffer(5)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]])
{
    int n0 = int(tgid.x) * 128;
    int m0 = int(tgid.y) * 32;
    if (m0 >= p.B || n0 >= p.n) return;
    threadgroup float sm_sw[128];
    threadgroup float sm_sx[32];
    sm_sw[tid] = (n0 + int(tid) < p.n) ? sw[n0 + int(tid)] : 0.0f;
    if (tid < 32u) sm_sx[tid] = (m0 + int(tid) < p.B) ? sx[m0 + int(tid)] : 0.0f;

    int m_pad = (p.B + 31) & ~31;
    int n_pad = (p.n + 127) & ~127;
    tensor<device int8_t, dextents<int, 2>, tensor_inline> tA(X, dextents<int, 2>(p.k, m_pad));
    tensor<device int8_t, dextents<int, 2>, tensor_inline> tB(W, dextents<int, 2>(p.k, n_pad));
    constexpr auto desc = matmul2d_descriptor(32, 128, 128, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroups<4>> op;
    auto acc = op.template get_destination_cooperative_tensor<nax_unqual_t<decltype(tA)>, nax_unqual_t<decltype(tB)>, int32_t>();
    for (ushort e = 0; e < acc.get_capacity(); ++e) acc[e] = 0;
    for (int k0 = 0; k0 < p.k; k0 += 128) {
        auto sA = tA.slice(k0, m0);
        auto sB = tB.slice(k0, n0);
        op.run(sA, sB, acc);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (ushort e = 0; e < acc.get_capacity(); ++e) {
        if (!acc.is_valid_element(e)) continue;
        auto idx = acc.get_multidimensional_index(e);
        int ln = int(idx[0]);
        int lm = int(idx[1]);
        int gn = n0 + ln;
        int gm = m0 + lm;
        if (gm < p.B && gn < p.n) {
            Y[ulong(gm) * ulong(p.n) + ulong(gn)] = float(acc[e]) * sm_sx[lm] * sm_sw[ln];
        }
    }
}

kernel void mtl_nax_gemm_q2_t4_f16_b32(
    const device uchar* W [[buffer(0)]],
    device half* X [[buffer(1)]],
    device float* Y [[buffer(2)]],
    constant GemmParams& p [[buffer(3)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]])
{
    int n0 = int(tgid.x) * 64;
    int m0 = int(tgid.y) * 32;
    if (m0 >= p.B || n0 >= p.n) return;
    threadgroup half4 t4_lut[81];
    if (tid < 81u) {
        int v = int(tid);
        int w0 = (v % 3) - 1; v /= 3;
        int w1 = (v % 3) - 1; v /= 3;
        int w2 = (v % 3) - 1; v /= 3;
        int w3 = (v % 3) - 1;
        t4_lut[tid] = half4(half(w0), half(w1), half(w2), half(w3));
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    int nblk = p.k >> 6;
    alignas(16) threadgroup half smB[64][64];
    tensor<device half, dextents<int, 2>, tensor_inline> tA(X, dextents<int, 2>(p.k, p.B));
    tensor<threadgroup half, dextents<int, 2>, tensor_inline> tB(&smB[0][0], dextents<int, 2>(64, 64), array<int, 2>{1, 64});
    constexpr auto desc = matmul2d_descriptor(32, 64, 64, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroups<4>> op;
    auto acc = op.template get_destination_cooperative_tensor<nax_unqual_t<decltype(tA)>, nax_unqual_t<decltype(tB)>, float>();
    for (ushort e = 0; e < acc.get_capacity(); ++e) acc[e] = 0.0f;
    int br = int(tid >> 1);
    int bh = int(tid & 1u);
    int gn_b = n0 + br;
    const device uint4* wq4 = (gn_b < p.n) ? (reinterpret_cast<const device uint4*>(W) + ulong(gn_b) * ulong(nblk)) : nullptr;
    uint4 wv_cur = (wq4 != nullptr && nblk > 0) ? wq4[0] : uint4(0u);
    for (int b = 0; b < nblk; ++b) {
        threadgroup half4* db = reinterpret_cast<threadgroup half4*>(&smB[br][bh * 32]);
        if (wq4 != nullptr) {
            half4 dv = half4(as_type<half>(ushort(wv_cur.w & 0xFFFFu)));
            if (bh == 0) {
                db[0] = t4_lut[wv_cur.x & 0x7Fu] * dv;
                db[1] = t4_lut[(wv_cur.x >> 7) & 0x7Fu] * dv;
                db[2] = t4_lut[(wv_cur.x >> 14) & 0x7Fu] * dv;
                db[3] = t4_lut[(wv_cur.x >> 21) & 0x7Fu] * dv;
                db[4] = t4_lut[wv_cur.y & 0x7Fu] * dv;
                db[5] = t4_lut[(wv_cur.y >> 7) & 0x7Fu] * dv;
                db[6] = t4_lut[(wv_cur.y >> 14) & 0x7Fu] * dv;
                db[7] = t4_lut[(wv_cur.y >> 21) & 0x7Fu] * dv;
            } else {
                db[0] = t4_lut[wv_cur.z & 0x7Fu] * dv;
                db[1] = t4_lut[(wv_cur.z >> 7) & 0x7Fu] * dv;
                db[2] = t4_lut[(wv_cur.z >> 14) & 0x7Fu] * dv;
                db[3] = t4_lut[(wv_cur.z >> 21) & 0x7Fu] * dv;
                db[4] = t4_lut[((wv_cur.x >> 28) & 0xFu) | (((wv_cur.w >> 16) & 7u) << 4)] * dv;
                db[5] = t4_lut[((wv_cur.y >> 28) & 0xFu) | (((wv_cur.w >> 19) & 7u) << 4)] * dv;
                db[6] = t4_lut[((wv_cur.z >> 28) & 0xFu) | (((wv_cur.w >> 22) & 7u) << 4)] * dv;
                db[7] = t4_lut[(wv_cur.w >> 25) & 0x7Fu] * dv;
            }
        } else {
            #pragma unroll
            for (int i = 0; i < 8; ++i) db[i] = half4(0.0h);
        }
        uint4 wv_nxt = (wq4 != nullptr && b + 1 < nblk) ? wq4[b + 1] : uint4(0u);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        auto sA = tA.slice(b * 64, m0);
        op.run(sA, tB, acc);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        wv_cur = wv_nxt;
    }
    if (m0 + 32 <= p.B && n0 + 64 <= p.n) {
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

static inline void nax_unpack_t4_tile(
    threadgroup half4* dst,
    const threadgroup half4* t4_lut,
    uint4 wv,
    int bh,
    bool valid)
{
    if (valid) {
        half4 dv = half4(as_type<half>(ushort(wv.w & 0xFFFFu)));
        if (bh == 0) {
            dst[0] = t4_lut[wv.x & 0x7Fu] * dv;
            dst[1] = t4_lut[(wv.x >> 7) & 0x7Fu] * dv;
            dst[2] = t4_lut[(wv.x >> 14) & 0x7Fu] * dv;
            dst[3] = t4_lut[(wv.x >> 21) & 0x7Fu] * dv;
            dst[4] = t4_lut[wv.y & 0x7Fu] * dv;
            dst[5] = t4_lut[(wv.y >> 7) & 0x7Fu] * dv;
            dst[6] = t4_lut[(wv.y >> 14) & 0x7Fu] * dv;
            dst[7] = t4_lut[(wv.y >> 21) & 0x7Fu] * dv;
        } else {
            dst[0] = t4_lut[wv.z & 0x7Fu] * dv;
            dst[1] = t4_lut[(wv.z >> 7) & 0x7Fu] * dv;
            dst[2] = t4_lut[(wv.z >> 14) & 0x7Fu] * dv;
            dst[3] = t4_lut[(wv.z >> 21) & 0x7Fu] * dv;
            dst[4] = t4_lut[((wv.x >> 28) & 0xFu) | (((wv.w >> 16) & 7u) << 4)] * dv;
            dst[5] = t4_lut[((wv.y >> 28) & 0xFu) | (((wv.w >> 19) & 7u) << 4)] * dv;
            dst[6] = t4_lut[((wv.z >> 28) & 0xFu) | (((wv.w >> 22) & 7u) << 4)] * dv;
            dst[7] = t4_lut[(wv.w >> 25) & 0x7Fu] * dv;
        }
    } else {
        #pragma unroll
        for (int i = 0; i < 8; ++i) dst[i] = half4(0.0h);
    }
}

union Q2T4B16Sm {
    half smB[4][32][64];
    float red[4][16 * 32];
};

kernel void mtl_nax_gemm_q2_t4_f16_b16(
    const device uchar* W [[buffer(0)]],
    device half* X [[buffer(1)]],
    device float* Y [[buffer(2)]],
    constant GemmParams& p [[buffer(3)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    ushort lane [[thread_index_in_simdgroup]],
    ushort sg [[simdgroup_index_in_threadgroup]])
{
    int n0 = int(tgid.x) * 32;
    int m0 = int(tgid.y) * 16;
    if (m0 >= p.B || n0 >= p.n) return;
    threadgroup half4 t4_lut[81];
    if (tid < 81u) {
        int v = int(tid);
        int w0 = (v % 3) - 1; v /= 3;
        int w1 = (v % 3) - 1; v /= 3;
        int w2 = (v % 3) - 1; v /= 3;
        int w3 = (v % 3) - 1;
        t4_lut[tid] = half4(half(w0), half(w1), half(w2), half(w3));
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    int nblk = p.k >> 6;
    alignas(16) threadgroup Q2T4B16Sm sm;
    tensor<device half, dextents<int, 2>, tensor_inline> tA(X, dextents<int, 2>(p.k, p.B));
    tensor<threadgroup half, dextents<int, 2>, tensor_inline> tB(&sm.smB[sg][0][0], dextents<int, 2>(64, 32), array<int, 2>{1, 64});
    constexpr auto desc = matmul2d_descriptor(16, 32, 64, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroup> op;
    auto acc = op.template get_destination_cooperative_tensor<nax_unqual_t<decltype(tA)>, nax_unqual_t<decltype(tB)>, float>();
    for (ushort e = 0; e < acc.get_capacity(); ++e) acc[e] = 0.0f;
    int gn_b = n0 + int(lane);
    bool valid = (gn_b < p.n);
    const device uint4* wq4 = valid ? (reinterpret_cast<const device uint4*>(W) + ulong(gn_b) * ulong(nblk)) : nullptr;
    threadgroup half4* dst_lo = reinterpret_cast<threadgroup half4*>(&sm.smB[sg][lane][0]);
    threadgroup half4* dst_hi = reinterpret_cast<threadgroup half4*>(&sm.smB[sg][lane][32]);
    for (int b = int(sg); b < nblk; b += 4) {
        uint4 wv = valid ? wq4[b] : uint4(0u);
        nax_unpack_t4_tile(dst_lo, t4_lut, wv, 0, valid);
        nax_unpack_t4_tile(dst_hi, t4_lut, wv, 1, valid);
        simdgroup_barrier(mem_flags::mem_threadgroup);
        auto sA = tA.slice(b * 64, m0);
        op.run(sA, tB, acc);
        simdgroup_barrier(mem_flags::mem_threadgroup);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    tensor<threadgroup float, dextents<int, 2>, tensor_inline> tS(&sm.red[sg][0], dextents<int, 2>(32, 16));
    acc.store(tS);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (gn_b < p.n) {
        int m_lim = min(16, p.B - m0);
        for (int lm = int(sg); lm < m_lim; lm += 4) {
            int off = lm * 32 + int(lane);
            Y[ulong(m0 + lm) * ulong(p.n) + ulong(gn_b)] =
                (sm.red[0][off] + sm.red[1][off]) + (sm.red[2][off] + sm.red[3][off]);
        }
    }
}

kernel void mtl_nax_gemm_i8_64x128_4sg_dyn(
    device int8_t* W [[buffer(0)]],
    device int8_t* X [[buffer(1)]],
    device float* Y [[buffer(2)]],
    const device float* sw [[buffer(3)]],
    const device float* sx [[buffer(4)]],
    constant GemmParams& p [[buffer(5)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]])
{
    bool nf = (p.n >= 4096);
    int m0 = int(nf ? tgid.y : tgid.x) * 64;
    int n0 = int(nf ? tgid.x : tgid.y) * 128;
    if (m0 >= p.B || n0 >= p.n) return;
    threadgroup float sm_sw[128];
    threadgroup float sm_sx[64];
    sm_sw[tid] = (n0 + int(tid) < p.n) ? sw[n0 + int(tid)] : 0.0f;
    if (tid < 64u) sm_sx[tid] = (m0 + int(tid) < p.B) ? sx[m0 + int(tid)] : 0.0f;
    int m_pad = (p.B + 127) & ~127;
    int n_pad = (p.n + 127) & ~127;
    tensor<device int8_t, dextents<int, 2>, tensor_inline> tA(X, dextents<int, 2>(p.k, m_pad));
    tensor<device int8_t, dextents<int, 2>, tensor_inline> tB(W, dextents<int, 2>(p.k, n_pad));
    constexpr auto desc = matmul2d_descriptor(64, 128, dynamic_extent, false, true, false, matmul2d_descriptor::mode::multiply);
    matmul2d<desc, execution_simdgroups<4>> op;
    auto acc = op.template get_destination_cooperative_tensor<nax_unqual_t<decltype(tA)>, nax_unqual_t<decltype(tB)>, int32_t>();
    auto sA = tA.slice(0, m0);
    auto sB = tB.slice(0, n0);
    op.run(sA, sB, acc);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (ushort e = 0; e < acc.get_capacity(); ++e) {
        if (!acc.is_valid_element(e)) continue;
        auto idx = acc.get_multidimensional_index(e);
        int ln = int(idx[0]), lm = int(idx[1]);
        int gn = n0 + ln, gm = m0 + lm;
        if (gm < p.B && gn < p.n) {
            Y[ulong(gm) * ulong(p.n) + ulong(gn)] = float(acc[e]) * (sm_sx[lm] * sm_sw[ln]);
        }
    }
}

kernel void mtl_nax_gemm_i8_64x256_8sg_dyn(
    device int8_t* W [[buffer(0)]],
    device int8_t* X [[buffer(1)]],
    device float* Y [[buffer(2)]],
    const device float* sw [[buffer(3)]],
    const device float* sx [[buffer(4)]],
    constant GemmParams& p [[buffer(5)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]])
{
    bool nf = (p.n >= 4096);
    int m0 = int(nf ? tgid.y : tgid.x) * 64;
    int n0 = int(nf ? tgid.x : tgid.y) * 256;
    if (m0 >= p.B || n0 >= p.n) return;
    threadgroup float sm_sw[256];
    threadgroup float sm_sx[64];
    sm_sw[tid] = (n0 + int(tid) < p.n) ? sw[n0 + int(tid)] : 0.0f;
    if (tid < 64u) sm_sx[tid] = (m0 + int(tid) < p.B) ? sx[m0 + int(tid)] : 0.0f;
    int m_pad = (p.B + 127) & ~127;
    int n_pad = (p.n + 127) & ~127;
    tensor<device int8_t, dextents<int, 2>, tensor_inline> tA(X, dextents<int, 2>(p.k, m_pad));
    tensor<device int8_t, dextents<int, 2>, tensor_inline> tB(W, dextents<int, 2>(p.k, n_pad));
    constexpr auto desc = matmul2d_descriptor(64, 256, dynamic_extent, false, true, false, matmul2d_descriptor::mode::multiply);
    matmul2d<desc, execution_simdgroups<8>> op;
    auto acc = op.template get_destination_cooperative_tensor<nax_unqual_t<decltype(tA)>, nax_unqual_t<decltype(tB)>, int32_t>();
    auto sA = tA.slice(0, m0);
    auto sB = tB.slice(0, n0);
    op.run(sA, sB, acc);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (ushort e = 0; e < acc.get_capacity(); ++e) {
        if (!acc.is_valid_element(e)) continue;
        auto idx = acc.get_multidimensional_index(e);
        int ln = int(idx[0]), lm = int(idx[1]);
        int gn = n0 + ln, gm = m0 + lm;
        if (gm < p.B && gn < p.n) {
            Y[ulong(gm) * ulong(p.n) + ulong(gn)] = float(acc[e]) * (sm_sx[lm] * sm_sw[ln]);
        }
    }
}

kernel void mtl_nax_gemm_i8_64x256_8sg_dyn_f16(
    device int8_t* W [[buffer(0)]],
    device int8_t* X [[buffer(1)]],
    device half* Y [[buffer(2)]],
    const device float* sw [[buffer(3)]],
    const device float* sx [[buffer(4)]],
    constant GemmParams& p [[buffer(5)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]])
{
    bool nf = (p.n >= 4096);
    int m0 = int(nf ? tgid.y : tgid.x) * 64;
    int n0 = int(nf ? tgid.x : tgid.y) * 256;
    if (m0 >= p.B || n0 >= p.n) return;
    threadgroup float sm_sw[256];
    threadgroup float sm_sx[64];
    sm_sw[tid] = (n0 + int(tid) < p.n) ? sw[n0 + int(tid)] : 0.0f;
    if (tid < 64u) sm_sx[tid] = (m0 + int(tid) < p.B) ? sx[m0 + int(tid)] : 0.0f;
    int m_pad = (p.B + 127) & ~127;
    int n_pad = (p.n + 127) & ~127;
    tensor<device int8_t, dextents<int, 2>, tensor_inline> tA(X, dextents<int, 2>(p.k, m_pad));
    tensor<device int8_t, dextents<int, 2>, tensor_inline> tB(W, dextents<int, 2>(p.k, n_pad));
    constexpr auto desc = matmul2d_descriptor(64, 256, dynamic_extent, false, true, false, matmul2d_descriptor::mode::multiply);
    matmul2d<desc, execution_simdgroups<8>> op;
    auto acc = op.template get_destination_cooperative_tensor<nax_unqual_t<decltype(tA)>, nax_unqual_t<decltype(tB)>, int32_t>();
    auto sA = tA.slice(0, m0);
    auto sB = tB.slice(0, n0);
    op.run(sA, sB, acc);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (ushort e = 0; e < acc.get_capacity(); ++e) {
        if (!acc.is_valid_element(e)) continue;
        auto idx = acc.get_multidimensional_index(e);
        int ln = int(idx[0]);
        int lm = int(idx[1]);
        int gm = m0 + lm;
        int gn = n0 + ln;
        if (gm < p.B && gn < p.n) {
            float v = float(acc[e]) * (sm_sx[lm] * sm_sw[ln]);
            Y[ulong(gm) * ulong(p.n) + ulong(gn)] = half(clamp(v, -65500.0f, 65500.0f));
        }
    }
}

kernel void mtl_nax_gemm_i8_64x128_4sg_dyn_f16(
    device int8_t* W [[buffer(0)]],
    device int8_t* X [[buffer(1)]],
    device half* Y [[buffer(2)]],
    const device float* sw [[buffer(3)]],
    const device float* sx [[buffer(4)]],
    constant GemmParams& p [[buffer(5)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]])
{
    int m0 = int(tgid.y) * 64;
    int n0 = int(tgid.x) * 128;
    if (m0 >= p.B || n0 >= p.n) return;
    threadgroup float sm_sw[128];
    threadgroup float sm_sx[64];
    sm_sw[tid] = (n0 + int(tid) < p.n) ? sw[n0 + int(tid)] : 0.0f;
    if (tid < 64u) sm_sx[tid] = (m0 + int(tid) < p.B) ? sx[m0 + int(tid)] : 0.0f;
    int m_pad = (p.B + 127) & ~127;
    int n_pad = (p.n + 127) & ~127;
    tensor<device int8_t, dextents<int, 2>, tensor_inline> tA(X, dextents<int, 2>(p.k, m_pad));
    tensor<device int8_t, dextents<int, 2>, tensor_inline> tB(W, dextents<int, 2>(p.k, n_pad));
    constexpr auto desc = matmul2d_descriptor(64, 128, dynamic_extent, false, true, false, matmul2d_descriptor::mode::multiply);
    matmul2d<desc, execution_simdgroups<4>> op;
    auto acc = op.template get_destination_cooperative_tensor<nax_unqual_t<decltype(tA)>, nax_unqual_t<decltype(tB)>, int32_t>();
    auto sA = tA.slice(0, m0);
    auto sB = tB.slice(0, n0);
    op.run(sA, sB, acc);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    alignas(16) threadgroup half sm_out[64 * 128];
    for (ushort e = 0; e < acc.get_capacity(); ++e) {
        if (!acc.is_valid_element(e)) continue;
        auto idx = acc.get_multidimensional_index(e);
        int ln = int(idx[0]), lm = int(idx[1]);
        float val = float(acc[e]) * (sm_sx[lm] * sm_sw[ln]);
        sm_out[lm * 128 + ln] = half(clamp(val, -65500.0f, 65500.0f));
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (m0 + 64 <= p.B && n0 + 128 <= p.n && (p.n & 7) == 0) {
        uint lane16 = tid & 15u;
        uint row0 = tid >> 4;
        for (uint r = row0; r < 64u; r += 8u) {
            *reinterpret_cast<device uint4*>(Y + ulong(m0 + int(r)) * ulong(p.n) + ulong(n0 + int(lane16) * 8)) =
                *reinterpret_cast<threadgroup uint4*>(sm_out + r * 128u + lane16 * 8u);
        }
    } else {
        int m_lim = min(64, p.B - m0);
        int n_lim = min(128, p.n - n0);
        for (int idx = int(tid); idx < m_lim * n_lim; idx += 128) {
            int lm = idx / n_lim;
            int ln = idx - lm * n_lim;
            Y[ulong(m0 + lm) * ulong(p.n) + ulong(n0 + ln)] = sm_out[lm * 128 + ln];
        }
    }
}

kernel void mtl_nax_gemm_i8_128x128_8sg_dyn(
    device int8_t* W [[buffer(0)]],
    device int8_t* X [[buffer(1)]],
    device float* Y [[buffer(2)]],
    const device float* sw [[buffer(3)]],
    const device float* sx [[buffer(4)]],
    constant GemmParams& p [[buffer(5)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]])
{
    uint gx = uint((p.n + 127) >> 7);
    uint gy = uint((p.B + 127) >> 7);
    uint at = tgid.y * 16u + tgid.x;
    if (at >= gx * gy) return;
    uint2 tile = nax_f16_walk16(at, gx, gy);
    int n0 = int(tile.x) * 128;
    int m0 = int(tile.y) * 128;
    if (m0 >= p.B || n0 >= p.n) return;
    threadgroup float sm_sw[128];
    threadgroup float sm_sx[128];
    if (tid < 128u) {
        sm_sw[tid] = (n0 + int(tid) < p.n) ? sw[n0 + int(tid)] : 0.0f;
    } else {
        uint lt = tid - 128u;
        sm_sx[lt] = (m0 + int(lt) < p.B) ? sx[m0 + int(lt)] : 0.0f;
    }
    int m_pad = (p.B + 127) & ~127;
    int n_pad = (p.n + 127) & ~127;
    tensor<device int8_t, dextents<int, 2>, tensor_inline> tA(X, dextents<int, 2>(p.k, m_pad));
    tensor<device int8_t, dextents<int, 2>, tensor_inline> tB(W, dextents<int, 2>(p.k, n_pad));
    constexpr auto desc = matmul2d_descriptor(128, 128, dynamic_extent, false, true, false, matmul2d_descriptor::mode::multiply);
    matmul2d<desc, execution_simdgroups<8>> op;
    auto acc = op.template get_destination_cooperative_tensor<nax_unqual_t<decltype(tA)>, nax_unqual_t<decltype(tB)>, int32_t>();
    auto sA = tA.slice(0, m0);
    auto sB = tB.slice(0, n0);
    op.run(sA, sB, acc);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    alignas(16) threadgroup float sm_out[32 * 128];
    bool aligned4 = (m0 + 128 <= p.B && n0 + 128 <= p.n && (p.n & 3) == 0);
    for (int mp = 0; mp < 4; ++mp) {
        int m_off = mp * 32;
        if (m0 + m_off >= p.B) break;
        for (ushort e = 0; e < acc.get_capacity(); ++e) {
            if (!acc.is_valid_element(e)) continue;
            auto idx = acc.get_multidimensional_index(e);
            int lm = int(idx[1]);
            if (lm >= m_off && lm < m_off + 32) {
                int ln = int(idx[0]);
                sm_out[(lm - m_off) * 128 + ln] = float(acc[e]) * (sm_sx[lm] * sm_sw[ln]);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (aligned4) {
            uint lane32 = tid & 31u;
            uint row0 = tid >> 5;
            for (uint r = row0; r < 32u; r += 8u) {
                *reinterpret_cast<device float4*>(Y + ulong(m0 + m_off + int(r)) * ulong(p.n) + ulong(n0 + int(lane32) * 4)) =
                    *reinterpret_cast<threadgroup float4*>(sm_out + r * 128u + lane32 * 4u);
            }
        } else {
            int m_lim = min(32, p.B - (m0 + m_off));
            int n_lim = min(128, p.n - n0);
            for (int idx = int(tid); idx < m_lim * n_lim; idx += 256) {
                int lm = idx / n_lim;
                int ln = idx - lm * n_lim;
                Y[ulong(m0 + m_off + lm) * ulong(p.n) + ulong(n0 + ln)] = sm_out[lm * 128 + ln];
            }
        }
        if (mp < 3) threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

kernel void mtl_nax_gemm_i8_128x128_8sg_dyn_f16(
    device int8_t* W [[buffer(0)]],
    device int8_t* X [[buffer(1)]],
    device half* Y [[buffer(2)]],
    const device float* sw [[buffer(3)]],
    const device float* sx [[buffer(4)]],
    constant GemmParams& p [[buffer(5)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]])
{
    uint gx = uint((p.n + 127) >> 7);
    uint gy = uint((p.B + 127) >> 7);
    uint at = tgid.y * 16u + tgid.x;
    if (at >= gx * gy) return;
    uint2 tile = nax_f16_walk16(at, gx, gy);
    int n0 = int(tile.x) * 128;
    int m0 = int(tile.y) * 128;
    if (m0 >= p.B || n0 >= p.n) return;
    threadgroup float sm_sw[128];
    threadgroup float sm_sx[128];
    if (tid < 128u) {
        sm_sw[tid] = (n0 + int(tid) < p.n) ? sw[n0 + int(tid)] : 0.0f;
    } else {
        uint lt = tid - 128u;
        sm_sx[lt] = (m0 + int(lt) < p.B) ? sx[m0 + int(lt)] : 0.0f;
    }
    int m_pad = (p.B + 127) & ~127;
    int n_pad = (p.n + 127) & ~127;
    tensor<device int8_t, dextents<int, 2>, tensor_inline> tA(X, dextents<int, 2>(p.k, m_pad));
    tensor<device int8_t, dextents<int, 2>, tensor_inline> tB(W, dextents<int, 2>(p.k, n_pad));
    constexpr auto desc = matmul2d_descriptor(128, 128, dynamic_extent, false, true, false, matmul2d_descriptor::mode::multiply);
    matmul2d<desc, execution_simdgroups<8>> op;
    auto acc = op.template get_destination_cooperative_tensor<nax_unqual_t<decltype(tA)>, nax_unqual_t<decltype(tB)>, int32_t>();
    auto sA = tA.slice(0, m0);
    auto sB = tB.slice(0, n0);
    op.run(sA, sB, acc);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    alignas(16) threadgroup half sm_out[64 * 128];
    bool aligned8 = (m0 + 128 <= p.B && n0 + 128 <= p.n && (p.n & 7) == 0);
    for (int mp = 0; mp < 2; ++mp) {
        int m_off = mp * 64;
        if (m0 + m_off >= p.B) break;
        for (ushort e = 0; e < acc.get_capacity(); ++e) {
            if (!acc.is_valid_element(e)) continue;
            auto idx = acc.get_multidimensional_index(e);
            int lm = int(idx[1]);
            if (lm >= m_off && lm < m_off + 64) {
                int ln = int(idx[0]);
                float val = float(acc[e]) * (sm_sx[lm] * sm_sw[ln]);
                sm_out[(lm - m_off) * 128 + ln] = half(clamp(val, -65500.0f, 65500.0f));
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (aligned8) {
            uint lane16 = tid & 15u;
            uint row0 = tid >> 4;
            for (uint r = row0; r < 64u; r += 16u) {
                *reinterpret_cast<device uint4*>(Y + ulong(m0 + m_off + int(r)) * ulong(p.n) + ulong(n0 + int(lane16) * 8)) =
                    *reinterpret_cast<threadgroup uint4*>(sm_out + r * 128u + lane16 * 8u);
            }
        } else {
            int m_lim = min(64, p.B - (m0 + m_off));
            int n_lim = min(128, p.n - n0);
            for (int idx = int(tid); idx < m_lim * n_lim; idx += 256) {
                int lm = idx / n_lim;
                int ln = idx - lm * n_lim;
                Y[ulong(m0 + m_off + lm) * ulong(p.n) + ulong(n0 + ln)] = sm_out[lm * 128 + ln];
            }
        }
        if (mp == 0) threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

kernel void mtl_nax_moe_dn_b1_tp_sp2(
    const device uchar* W [[buffer(0)]],
    const device float* scales [[buffer(1)]],
    const device q8_1_blk* act_q [[buffer(2)]],
    const device int* itop [[buffer(3)]],
    const device float* wtop [[buffer(4)]],
    device float* part [[buffer(5)]],
    constant MoeDnParams& p [[buffer(6)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    int n_tile = int(tgid.x);
    int sp = int(tgid.y);
    int row_base = n_tile * 32;
    if (row_base >= p.n_embd) return;
    int nblk_ff = p.n_ff >> 5;
    int n_tiles_e = p.n_embd >> 5;
    ulong tile_bytes = ulong(nblk_ff) * 576ul;
    uint wid = tid >> 5;
    uint lane = tid & 31u;
    int cx = int((lane & 1u) | ((lane >> 2u) & 2u));
    int cy = int(((lane >> 1u) & 3u) | ((lane >> 2u) & 4u));
    int s = sp * 4 + int(wid);
    int exp_id = itop[s];
    float wt = wtop[s] * (p.has_scales ? scales[exp_id] : 1.0f);
    const device uchar* tbase = W + (ulong(exp_id) * ulong(n_tiles_e) + ulong(n_tile)) * tile_bytes;
    const device q8_1_blk* xqs = act_q + ulong(s) * ulong(nblk_ff);
    float ea[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    for (int b = 0; b < nblk_ff; ++b) {
        const device uchar* bp = tbase + ulong(b) * 576ul;
        uint4 wv = reinterpret_cast<const device uint4*>(bp)[lane];
        half4 dw = reinterpret_cast<const device half4*>(bp + 512ul)[cy];
        const device q8_1_blk& xb = xqs[b];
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
            ea[q] = fma(d[q], float((p2.x + p2.y) + mq8), ea[q]);
        }
    }
    float acc[4];
    #pragma unroll
    for (int q = 0; q < 4; ++q) {
        acc[q] = wt * ea[q];
        acc[q] += simd_shuffle_xor(acc[q], 1u);
        acc[q] += simd_shuffle_xor(acc[q], 8u);
    }
    threadgroup float sm[4][32];
    if (cx == 0) {
        for (int q = 0; q < 4; ++q) sm[wid][cy + q * 8] = acc[q];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid < 32u) {
        part[ulong(sp) * ulong(p.n_embd) + ulong(row_base + int(tid))] = sm[0][tid] + sm[1][tid] + sm[2][tid] + sm[3][tid];
    }
}

kernel void mtl_nax_moe_dn_b1_sp2_red(
    const device float* part [[buffer(0)]],
    const device float* conv_w [[buffer(1)]],
    device float* hist [[buffer(2)]],
    const device float* ffn_inp [[buffer(3)]],
    device float* out [[buffer(4)]],
    constant MoeDnParams& p [[buffer(5)]],
    uint gid [[thread_position_in_grid]]
) {
    int c = int(gid);
    if (c >= p.n_embd) return;
    float x = part[c] + part[p.n_embd + c];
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

struct NaxUbtGqaTreeParams {
    int pos0;
    int b_cnt;
    int n_head;
    int n_head_kv;
    int dh;
    int swa_window;
    float softcap;
    int has_anc;
};

kernel void mtl_nax_llm_gqa_tree_d256(
    const device float* q [[buffer(0)]],
    device half* kc [[buffer(1)]],
    device half* vc [[buffer(2)]],
    const device ulong* d_tree_anc [[buffer(3)]],
    device float* out [[buffer(4)]],
    constant NaxUbtGqaTreeParams& p [[buffer(5)]],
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
    float scale = rsqrt(256.0f);
    constexpr float kLog2E = 1.4426950408889634f;
    float scale_l2 = scale * kLog2E;
    int stride_q = p.n_head * 256;
    int stride_kv = p.n_head_kv * 256;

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

    int k_end = p.pos0 + p.b_cnt;
    int k_start = (p.swa_window > 0 && k_end > p.swa_window) ? (k_end - p.swa_window) : 0;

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
                    if (lane == 0u) {
                        sm_eo[row] = eo;
                        sm_m[row] = m_new;
                        sm_l[row] = sm_l[row] * eo + lsum;
                    }
                }
            } else {
                int ks0 = k0 + c0, ks1 = k0 + c1;
                for (int r = 0; r < 8; ++r) {
                    int row = rbase + r;
                    ulong anc = sm_anc[row];
                    bool v0 = (row < nt) && (ks0 < p.pos0 || ((anc >> uint(ks0 - p.pos0)) & 1ul) != 0ul);
                    bool v1 = (row < nt) && (ks1 < p.pos0 || ((anc >> uint(ks1 - p.pos0)) & 1ul) != 0ul);
                    float sc0 = -1e30f, sc1 = -1e30f;
                    if (v0) {
                        sc0 = sm_sp.s64[row * 64 + c0] * scale;
                        if (p.softcap > 0.0f) sc0 = p.softcap * tanh(sc0 / p.softcap);
                        sc0 *= kLog2E;
                    }
                    if (v1) {
                        sc1 = sm_sp.s64[row * 64 + c1] * scale;
                        if (p.softcap > 0.0f) sc1 = p.softcap * tanh(sc1 / p.softcap);
                        sc1 *= kLog2E;
                    }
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
                    if (lane == 0u) {
                        sm_eo[row] = eo;
                        sm_m[row] = m_new;
                        sm_l[row] = sm_l[row] * eo + lsum;
                    }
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
            int r = idx4 >> 5;
            int d4 = idx4 & 31;
            threadgroup half4* dk = reinterpret_cast<threadgroup half4*>(sm_sp.tail.kv + r * 128 + d4 * 4);
            if (r < klim) {
                ulong off = ulong(k0 + r) * ulong(stride_kv) + ulong(kh) * 256ul + ulong(d4 * 4);
                *dk = *reinterpret_cast<const device half4*>(kc + off);
            } else {
                *dk = half4(0.0h);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        auto acc_s = op_qk_m.template get_destination_cooperative_tensor<nax_unqual_t<decltype(tQ0)>, nax_unqual_t<decltype(tKV)>, float>();
        op_qk_m.run(tQ0, tKV, acc_s);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (int idx4 = int(tid); idx4 < 32 * 32; idx4 += 128) {
            int r = idx4 >> 5;
            int d4 = idx4 & 31;
            threadgroup half4* dk = reinterpret_cast<threadgroup half4*>(sm_sp.tail.kv + r * 128 + d4 * 4);
            if (r < klim) {
                ulong off = ulong(k0 + r) * ulong(stride_kv) + ulong(kh) * 256ul + 128ul + ulong(d4 * 4);
                *dk = *reinterpret_cast<const device half4*>(kc + off);
            } else {
                *dk = half4(0.0h);
            }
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
            if (valid) {
                sc = sm_sp.tail.s[row * 32 + int(lane)] * scale;
                if (p.softcap > 0.0f) sc = p.softcap * tanh(sc / p.softcap);
                sc *= kLog2E;
            }
            float mt = simd_max(sc);
            float m_old = sm_m[row];
            float m_new = fmax(m_old, mt);
            float eo = (m_old > -1e29f) ? ((m_new > m_old) ? exp2(m_old - m_new) : 1.0f) : 0.0f;
            if (eo != 1.0f) local_rescale = true;
            float pv = (valid && m_new > -1e29f) ? exp2(sc - m_new) : 0.0f;
            float lsum = simd_sum(pv);
            p_reg[r] = half(pv);
            if (lane == 0u) {
                sm_eo[row] = eo;
                sm_m[row] = m_new;
                sm_l[row] = sm_l[row] * eo + lsum;
            }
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
            int r = idx4 >> 5;
            int d4 = idx4 & 31;
            threadgroup half4* dv = reinterpret_cast<threadgroup half4*>(sm_sp.tail.kv + r * 128 + d4 * 4);
            if (r < klim) {
                ulong off = ulong(k0 + r) * ulong(stride_kv) + ulong(kh) * 256ul + ulong(d4 * 4);
                *dv = *reinterpret_cast<const device half4*>(vc + off);
            } else {
                *dv = half4(0.0h);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        op_pv.run(tP32, tKV, acc_o0);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (int idx4 = int(tid); idx4 < 32 * 32; idx4 += 128) {
            int r = idx4 >> 5;
            int d4 = idx4 & 31;
            threadgroup half4* dv = reinterpret_cast<threadgroup half4*>(sm_sp.tail.kv + r * 128 + d4 * 4);
            if (r < klim) {
                ulong off = ulong(k0 + r) * ulong(stride_kv) + ulong(kh) * 256ul + 128ul + ulong(d4 * 4);
                *dv = *reinterpret_cast<const device half4*>(vc + off);
            } else {
                *dv = half4(0.0h);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        op_pv.run(tP32, tKV, acc_o1);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        k0 += 32;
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
            float inv_l = (sm_l[row] > 0.0f) ? (1.0f / sm_l[row]) : 0.0f;
            ulong obase = ulong(t) * ulong(stride_q) + ulong(h) * 256ul;
            out[obase + ulong(col)] = float(acc_o0[e]) * inv_l;
            out[obase + 128ul + ulong(col)] = float(acc_o1[e]) * inv_l;
        }
    }
}

kernel void mtl_nax_gemm_q2_soa_b16(
    const device uchar* W [[buffer(0)]],
    device half* X [[buffer(1)]],
    device float* Y [[buffer(2)]],
    constant GemmParams& p [[buffer(3)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    int n0 = int(tgid) * 64;
    if (n0 >= p.n) return;
    int nblk = p.k >> 6;
    ulong rbytes = (ulong(nblk) * 18ul + 15ul) & ~15ul;
    threadgroup half smB[64][64];
    tensor<device half, dextents<int, 2>, tensor_inline> tA(X, dextents<int, 2>(p.k, p.B));
    tensor<threadgroup half, dextents<int, 2>, tensor_inline> tB(&smB[0][0], dextents<int, 2>(64, 64), array<int, 2>{1, 64});
    constexpr auto desc = matmul2d_descriptor(16, 64, 64, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroups<4>> op;
    auto acc = op.template get_destination_cooperative_tensor<nax_unqual_t<decltype(tA)>, nax_unqual_t<decltype(tB)>, float>();
    for (ushort e = 0; e < acc.get_capacity(); ++e) acc[e] = 0.0f;
    int br = int(tid >> 1);
    int bh = int(tid & 1u);
    int gn_b = n0 + br;
    const device uchar* wrow = (gn_b < p.n) ? (W + ulong(gn_b) * rbytes) : nullptr;
    const device uint4* wq4 = wrow ? reinterpret_cast<const device uint4*>(wrow) : nullptr;
    const device half* wd = wrow ? reinterpret_cast<const device half*>(wrow + ulong(nblk) * 16ul) : nullptr;
    uint4 wv_cur = (wq4 != nullptr && nblk > 0) ? wq4[0] : uint4(0u);
    half d_cur = (wd != nullptr && nblk > 0) ? wd[0] : half(0.0h);
    for (int b = 0; b < nblk; ++b) {
        threadgroup half2* db = reinterpret_cast<threadgroup half2*>(&smB[br][bh * 32]);
        if (wq4 != nullptr) {
            half2 dv = half2(d_cur);
            half2 m5d = half2(-5.0h) * dv;
            if (bh == 0) {
                nax_q2_swz16_f16(wv_cur.x, dv, m5d, db);
                nax_q2_swz16_f16(wv_cur.y, dv, m5d, db + 8);
            } else {
                nax_q2_swz16_f16(wv_cur.z, dv, m5d, db);
                nax_q2_swz16_f16(wv_cur.w, dv, m5d, db + 8);
            }
        } else {
            #pragma unroll
            for (int i = 0; i < 16; ++i) db[i] = half2(0.0h);
        }
        uint4 wv_nxt = (wq4 != nullptr && b + 1 < nblk) ? wq4[b + 1] : uint4(0u);
        half d_nxt = (wd != nullptr && b + 1 < nblk) ? wd[b + 1] : half(0.0h);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        auto sA = tA.slice(b * 64, 0);
        op.run(sA, tB, acc);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        wv_cur = wv_nxt;
        d_cur = d_nxt;
    }
    for (ushort e = 0; e < acc.get_capacity(); ++e) {
        if (!acc.is_valid_element(e)) continue;
        auto idx = acc.get_multidimensional_index(e);
        int gn = n0 + int(idx[0]), gm = int(idx[1]);
        if (gm < p.B && gn < p.n) Y[ulong(gm) * ulong(p.n) + ulong(gn)] = float(acc[e]);
    }
}
