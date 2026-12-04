struct RadFluxCrossSage2Params {
    int q_len;
    int kv_len;
    int q_pad;
    int kv_pad;
    int n_head;
    int dh;
    int is_causal;
};

struct RadFluxMatSage2Params {
    int seq_len;
    int seq_pad;
    int n_head;
    int dh;
};

kernel void mtl_nax_flux_mat_to_sage2(
    device const float* src [[buffer(0)]],
    device int8_t* dst_i8 [[buffer(1)]],
    device float* dst_s [[buffer(2)]],
    constant RadFluxMatSage2Params& p [[buffer(3)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]])
{
    int tok = int(tgid.x);
    int h = int(tgid.y);
    if (tok >= p.seq_pad || h >= p.n_head) return;
    ulong ho = (ulong(h) * ulong(p.seq_pad) + ulong(tok)) * 128ul + ulong(lane) * 4ul;
    if (tok >= p.seq_len) {
        *reinterpret_cast<device char4*>(dst_i8 + ho) = char4(0);
        if (lane == 0u) dst_s[ulong(h) * ulong(p.seq_pad) + ulong(tok)] = 0.0f;
        return;
    }
    int stride_tok = p.n_head * p.dh;
    float4 fv = float4(0.0f);
    if (int(lane) * 4 < p.dh) {
        ulong src_off = ulong(tok) * ulong(stride_tok) + ulong(h * p.dh) + ulong(lane) * 4ul;
        fv = *reinterpret_cast<device const float4*>(src + src_off);
    }
    float4 av = abs(fv);
    float mx = simd_max(fmax(fmax(av.x, av.y), fmax(av.z, av.w)));
    float inv = (mx > 1e-8f) ? (127.0f / mx) : 0.0f;
    *reinterpret_cast<device char4*>(dst_i8 + ho) = char4(clamp(rint(fv * inv), -127.0f, 127.0f));
    if (lane == 0u) dst_s[ulong(h) * ulong(p.seq_pad) + ulong(tok)] = mx * (1.0f / 127.0f);
}

kernel void mtl_nax_flux_cross_attn_sage2_32x128(
    device int8_t* q_i8 [[buffer(0)]],
    device int8_t* k_i8 [[buffer(1)]],
    device int8_t* v_i8 [[buffer(2)]],
    const device float* sq [[buffer(3)]],
    const device float* sk [[buffer(4)]],
    const device float* sv [[buffer(5)]],
    device float* out [[buffer(6)]],
    constant RadFluxCrossSage2Params& p [[buffer(7)]],
    uint2 gid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    int h = int(gid.x);
    int q0 = int(gid.y) * 32;
    if (h >= p.n_head || q0 >= p.q_len) return;
    constexpr float LOG2E = 1.44269504f;
    float scale = rsqrt(float(p.dh)) * LOG2E;
    int stride_tok = p.n_head * p.dh;

    ulong qh_off = ulong(h) * ulong(p.q_pad) * 128ul;
    ulong kvh_off = ulong(h) * ulong(p.kv_pad) * 128ul;
    ulong sq_off = ulong(h) * ulong(p.q_pad);
    ulong sk_off = ulong(h) * ulong(p.kv_pad);

    threadgroup int32_t sm_si[32 * 128];
    threadgroup int8_t sm_pi8[32 * 128];
    threadgroup float sm_m[32];
    threadgroup float sm_l[32];
    threadgroup float sm_eo[32];
    threadgroup float sm_sq[32];
    threadgroup float sm_sk[128];
    threadgroup float sm_sv[128];
    threadgroup int sm_any[4];

    if (tid < 32u) {
        sm_m[tid] = -1e30f;
        sm_l[tid] = 0.0f;
        sm_eo[tid] = 1.0f;
        int gt = q0 + int(tid);
        sm_sq[tid] = (gt < p.q_len) ? (sq[sq_off + ulong(gt)] * scale) : 0.0f;
    }
    sm_sv[tid] = sv[ulong(h) * 128ul + ulong(tid)] * (1.0f / 127.0f);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    tensor<device int8_t, dextents<int, 2>, tensor_inline> tQ(q_i8 + qh_off, dextents<int, 2>(128, p.q_pad));
    tensor<device int8_t, dextents<int, 2>, tensor_inline> tK(k_i8 + kvh_off, dextents<int, 2>(128, p.kv_pad));
    tensor<device int8_t, dextents<int, 2>, tensor_inline> tV(v_i8 + kvh_off, dextents<int, 2>(128, p.kv_pad));
    tensor<threadgroup int32_t, dextents<int, 2>, tensor_inline> tS(sm_si, dextents<int, 2>(128, 32));
    tensor<threadgroup int8_t, dextents<int, 2>, tensor_inline> tP(sm_pi8, dextents<int, 2>(128, 32));

    constexpr auto desc_qk = matmul2d_descriptor(32, 128, 128, false, true, false, matmul2d_descriptor::mode::multiply);
    matmul2d<desc_qk, execution_simdgroups<4>> op_qk;
    constexpr auto desc_pv = matmul2d_descriptor(32, 128, 128, false, false, false, matmul2d_descriptor::mode::multiply);
    matmul2d<desc_pv, execution_simdgroups<4>> op_pv;

    auto acc_tile = op_pv.template get_destination_cooperative_tensor<nax_unqual_t<decltype(tP)>, nax_unqual_t<decltype(tV)>, int32_t>();
    float acc_o[32];
    uchar row_of_e[32];
    ushort cap = acc_tile.get_capacity();
    for (ushort e = 0; e < 32; ++e) {
        acc_o[e] = 0.0f;
        row_of_e[e] = (e < cap && acc_tile.is_valid_element(e)) ? uchar(acc_tile.get_multidimensional_index(e)[1]) : uchar(0);
    }

    auto sQ = tQ.slice(0, q0);
    int rbase = int(sg) * 8;
    int c0 = int(lane);
    int c1 = c0 + 32;
    int c2 = c0 + 64;
    int c3 = c0 + 96;
    int kv_end = (p.is_causal != 0) ? min(p.kv_len, q0 + 32) : p.kv_len;
    for (int k0 = 0; k0 < kv_end; k0 += 128) {
        int klim = min(128, kv_end - k0);
        auto acc_s = op_qk.template get_destination_cooperative_tensor<nax_unqual_t<decltype(tQ)>, nax_unqual_t<decltype(tK)>, int32_t>();
        auto sK = tK.slice(0, k0);
        op_qk.run(sQ, sK, acc_s);
        acc_s.store(tS);
        sm_sk[tid] = (int(tid) < klim) ? sk[sk_off + ulong(k0 + int(tid))] : 0.0f;
        threadgroup_barrier(mem_flags::mem_threadgroup);

        bool local_rescale = false;
        float k0s = sm_sk[c0], k1s = sm_sk[c1], k2s = sm_sk[c2], k3s = sm_sk[c3];
        bool full_unmasked = (klim == 128) && (p.is_causal == 0 || (k0 + 128 <= q0));
        if (full_unmasked) {
            for (int r = 0; r < 8; ++r) {
                int row = rbase + r;
                float qs = sm_sq[row];
                int ro = row * 128;
                float sc0 = float(sm_si[ro + c0]) * qs * k0s;
                float sc1 = float(sm_si[ro + c1]) * qs * k1s;
                float sc2 = float(sm_si[ro + c2]) * qs * k2s;
                float sc3 = float(sm_si[ro + c3]) * qs * k3s;
                float mt = simd_max(fmax(fmax(sc0, sc1), fmax(sc2, sc3)));
                float m_old = sm_m[row];
                float m_new = fmax(m_old, mt);
                float eo = (m_old > -1e29f) ? ((m_new > m_old) ? exp2(m_old - m_new) : 1.0f) : 0.0f;
                if (eo != 1.0f) local_rescale = true;
                float p0v = exp2(sc0 - m_new);
                float p1v = exp2(sc1 - m_new);
                float p2v = exp2(sc2 - m_new);
                float p3v = exp2(sc3 - m_new);
                float lsum = simd_sum((p0v + p1v) + (p2v + p3v));
                sm_pi8[ro + c0] = int8_t(fma(p0v, 127.0f, 0.5f));
                sm_pi8[ro + c1] = int8_t(fma(p1v, 127.0f, 0.5f));
                sm_pi8[ro + c2] = int8_t(fma(p2v, 127.0f, 0.5f));
                sm_pi8[ro + c3] = int8_t(fma(p3v, 127.0f, 0.5f));
                if (lane == 0u) {
                    sm_eo[row] = eo;
                    sm_m[row] = m_new;
                    sm_l[row] = sm_l[row] * eo + lsum;
                }
            }
        } else {
            for (int r = 0; r < 8; ++r) {
                int row = rbase + r;
                int row_lim = (p.is_causal != 0) ? min(klim, q0 + row + 1 - k0) : klim;
                float qs = sm_sq[row];
                int ro = row * 128;
                float sc0 = (c0 < row_lim) ? (float(sm_si[ro + c0]) * qs * k0s) : -1e30f;
                float sc1 = (c1 < row_lim) ? (float(sm_si[ro + c1]) * qs * k1s) : -1e30f;
                float sc2 = (c2 < row_lim) ? (float(sm_si[ro + c2]) * qs * k2s) : -1e30f;
                float sc3 = (c3 < row_lim) ? (float(sm_si[ro + c3]) * qs * k3s) : -1e30f;
                float mt = simd_max(fmax(fmax(sc0, sc1), fmax(sc2, sc3)));
                float m_old = sm_m[row];
                float m_new = fmax(m_old, mt);
                float eo = (m_old > -1e29f) ? ((m_new > m_old) ? exp2(m_old - m_new) : 1.0f) : 0.0f;
                if (eo != 1.0f) local_rescale = true;
                float p0v = (c0 < row_lim && m_new > -1e29f) ? exp2(sc0 - m_new) : 0.0f;
                float p1v = (c1 < row_lim && m_new > -1e29f) ? exp2(sc1 - m_new) : 0.0f;
                float p2v = (c2 < row_lim && m_new > -1e29f) ? exp2(sc2 - m_new) : 0.0f;
                float p3v = (c3 < row_lim && m_new > -1e29f) ? exp2(sc3 - m_new) : 0.0f;
                float lsum = simd_sum((p0v + p1v) + (p2v + p3v));
                sm_pi8[ro + c0] = int8_t(fma(p0v, 127.0f, 0.5f));
                sm_pi8[ro + c1] = int8_t(fma(p1v, 127.0f, 0.5f));
                sm_pi8[ro + c2] = int8_t(fma(p2v, 127.0f, 0.5f));
                sm_pi8[ro + c3] = int8_t(fma(p3v, 127.0f, 0.5f));
                if (lane == 0u) {
                    sm_eo[row] = eo;
                    sm_m[row] = m_new;
                    sm_l[row] = sm_l[row] * eo + lsum;
                }
            }
        }
        if (lane == 0u) sm_any[sg] = local_rescale ? 1 : 0;
        threadgroup_barrier(mem_flags::mem_threadgroup);

        bool any_r = ((sm_any[0] | sm_any[1] | sm_any[2] | sm_any[3]) != 0);
        auto sV = tV.slice(0, k0);
        op_pv.run(tP, sV, acc_tile);
        if (k0 == 0) {
            for (ushort e = 0; e < cap; ++e) {
                if (!acc_tile.is_valid_element(e)) continue;
                acc_o[e] = float(acc_tile[e]);
            }
        } else if (any_r) {
            for (ushort e = 0; e < cap; ++e) {
                if (!acc_tile.is_valid_element(e)) continue;
                acc_o[e] = fma(acc_o[e], sm_eo[row_of_e[e]], float(acc_tile[e]));
            }
        } else {
            for (ushort e = 0; e < cap; ++e) {
                if (!acc_tile.is_valid_element(e)) continue;
                acc_o[e] += float(acc_tile[e]);
            }
        }
    }

    for (ushort e = 0; e < acc_tile.get_capacity(); ++e) {
        if (!acc_tile.is_valid_element(e)) continue;
        auto idx = acc_tile.get_multidimensional_index(e);
        int d = int(idx[0]);
        int r = int(idx[1]);
        int gt = q0 + r;
        if (gt < p.q_len && d < p.dh) {
            float inv_l = sm_l[r] > 0.0f ? (1.0f / sm_l[r]) : 0.0f;
            out[ulong(gt) * ulong(stride_tok) + ulong(h * p.dh + d)] = acc_o[e] * sm_sv[d] * inv_l;
        }
    }
}

struct NaxRmsToI8Params {
    int n;
    int b;
    float eps;
    float offset;
};

kernel void mtl_nax_rmsnorm_to_i8(
    device const float* x [[buffer(0)]],
    device const float* w [[buffer(1)]],
    device int8_t* dst_i8 [[buffer(2)]],
    device float* dst_s [[buffer(3)]],
    constant NaxRmsToI8Params& p [[buffer(4)]],
    uint row [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    if (int(row) >= p.b) return;
    int n4 = p.n >> 2;
    const device float4* xr = reinterpret_cast<const device float4*>(x + ulong(row) * ulong(p.n));
    const device float4* wr = reinterpret_cast<const device float4*>(w);
    device char4* dr = reinterpret_cast<device char4*>(dst_i8 + ulong(row) * ulong(p.n));
    threadgroup float sm[8];
    float ss = 0.0f;
    for (int i = int(tid); i < n4; i += 256) {
        float4 v = xr[i];
        ss += dot(v, v);
    }
    ss = simd_sum(ss);
    if (lane == 0u) sm[sg] = ss;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u) {
        float t = (lane < 8u) ? sm[lane] : 0.0f;
        t = simd_sum(t);
        if (lane == 0u) sm[0] = rsqrt(t / float(p.n) + p.eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float inv_r = sm[0];
    float am = 0.0f;
    for (int i = int(tid); i < n4; i += 256) {
        float4 v = xr[i] * inv_r * (wr[i] + p.offset);
        float4 a = abs(v);
        am = fmax(am, fmax(fmax(a.x, a.y), fmax(a.z, a.w)));
    }
    am = simd_max(am);
    if (lane == 0u) sm[sg] = am;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u) {
        float t = (lane < 8u) ? sm[lane] : 0.0f;
        t = simd_max(t);
        if (lane == 0u) sm[0] = t;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float mx = sm[0];
    float inv_s = (mx > 1e-8f) ? (127.0f / mx) : 0.0f;
    if (tid == 0u) dst_s[row] = mx * (1.0f / 127.0f);
    for (int i = int(tid); i < n4; i += 256) {
        float4 v = xr[i] * inv_r * (wr[i] + p.offset);
        dr[i] = char4(clamp(rint(v * inv_s), -127.0f, 127.0f));
    }
}
