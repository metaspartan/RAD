struct RadFluxAttnNaxParams { int seq_len; int n_head; int dh; };
struct RadFluxAttnH16Params { int seq_len; int seq_pad; int n_head; int dh; };
struct RadVaeMidNaxParams { int c; int hw; int hw_pad; };

union FluxNaxSP {
    float s[32 * 32];
    half p[32 * 32];
};

union FluxNaxSP32x128 {
    float s[32 * 128];
    int si[32 * 128];
    half p[32 * 128];
};

kernel void mtl_nax_flux_bidir_attn(
    device const float* q [[buffer(0)]],
    device const float* k [[buffer(1)]],
    device const float* v [[buffer(2)]],
    device float* out [[buffer(3)]],
    constant RadFluxAttnNaxParams& p [[buffer(4)]],
    uint2 gid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    int h = int(gid.x);
    int q0 = int(gid.y) * 32;
    if (h >= p.n_head || q0 >= p.seq_len) return;
    int dh = p.dh;
    float scale = rsqrt(float(dh));
    int stride_tok = p.n_head * dh;

    threadgroup half sm_q[32 * 128];
    threadgroup half sm_k[32 * 128];
    threadgroup half sm_v[32 * 128];
    threadgroup FluxNaxSP sm_sp;
    threadgroup float sm_m[32];
    threadgroup float sm_l[32];
    threadgroup float sm_eo[32];

    for (int idx4 = int(tid); idx4 < 32 * 32; idx4 += 128) {
        int r = idx4 >> 5;
        int d4 = idx4 & 31;
        int gt = q0 + r;
        threadgroup half4* dst = reinterpret_cast<threadgroup half4*>(sm_q + r * 128 + d4 * 4);
        if (gt < p.seq_len) {
            float4 fv = *reinterpret_cast<const device float4*>(q + ulong(gt) * ulong(stride_tok) + ulong(h * dh + d4 * 4));
            *dst = half4(fv);
        } else {
            *dst = half4(0.0h);
        }
    }
    if (tid < 32u) {
        sm_m[tid] = -1e30f;
        sm_l[tid] = 0.0f;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    tensor<threadgroup half, dextents<int, 2>, tensor_inline> tQ(sm_q, dextents<int, 2>(128, 32));
    tensor<threadgroup half, dextents<int, 2>, tensor_inline> tK(sm_k, dextents<int, 2>(128, 32));
    tensor<threadgroup half, dextents<int, 2>, tensor_inline> tV(sm_v, dextents<int, 2>(128, 32));
    tensor<threadgroup float, dextents<int, 2>, tensor_inline> tS(sm_sp.s, dextents<int, 2>(32, 32));
    tensor<threadgroup half, dextents<int, 2>, tensor_inline> tP(sm_sp.p, dextents<int, 2>(32, 32));

    constexpr auto desc_qk = matmul2d_descriptor(32, 32, 128, false, true, false, matmul2d_descriptor::mode::multiply);
    matmul2d<desc_qk, execution_simdgroups<4>> op_qk;

    constexpr auto desc_pv = matmul2d_descriptor(32, 128, 32, false, false, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc_pv, execution_simdgroups<4>> op_pv;

    auto acc_o = op_pv.template get_destination_cooperative_tensor<decltype(tP), decltype(tV), float>();
    for (ushort e = 0; e < acc_o.get_capacity(); ++e) acc_o[e] = 0.0f;

    for (int k0 = 0; k0 < p.seq_len; k0 += 32) {
        int klim = min(32, p.seq_len - k0);
        for (int idx4 = int(tid); idx4 < 32 * 32; idx4 += 128) {
            int r = idx4 >> 5;
            int d4 = idx4 & 31;
            threadgroup half4* dk = reinterpret_cast<threadgroup half4*>(sm_k + r * 128 + d4 * 4);
            threadgroup half4* dv = reinterpret_cast<threadgroup half4*>(sm_v + r * 128 + d4 * 4);
            if (r < klim) {
                ulong off = ulong(k0 + r) * ulong(stride_tok) + ulong(h * dh + d4 * 4);
                *dk = half4(*reinterpret_cast<const device float4*>(k + off));
                *dv = half4(*reinterpret_cast<const device float4*>(v + off));
            } else {
                *dk = half4(0.0h);
                *dv = half4(0.0h);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        auto acc_s = op_qk.template get_destination_cooperative_tensor<decltype(tQ), decltype(tK), float>();
        op_qk.run(tQ, tK, acc_s);
        acc_s.store(tS);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        half p_reg[8];
        int rbase = int(sg) * 8;
        for (int r = 0; r < 8; ++r) {
            int row = rbase + r;
            float sc = (int(lane) < klim) ? (sm_sp.s[row * 32 + int(lane)] * scale) : -1e30f;
            float mt = simd_max(sc);
            float m_old = sm_m[row];
            float m_new = max(m_old, mt);
            float eo = exp(m_old - m_new);
            float pv = (int(lane) < klim) ? exp(sc - m_new) : 0.0f;
            float lsum = simd_sum(pv);
            p_reg[r] = half(pv);
            if (lane == 0u) {
                sm_eo[row] = eo;
                sm_m[row] = m_new;
                sm_l[row] = sm_l[row] * eo + lsum;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (int r = 0; r < 8; ++r) {
            sm_sp.p[(rbase + r) * 32 + int(lane)] = p_reg[r];
        }
        for (ushort e = 0; e < acc_o.get_capacity(); ++e) {
            if (!acc_o.is_valid_element(e)) continue;
            auto idx = acc_o.get_multidimensional_index(e);
            acc_o[e] = acc_o[e] * sm_eo[int(idx[1])];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        op_pv.run(tP, tV, acc_o);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    for (ushort e = 0; e < acc_o.get_capacity(); ++e) {
        if (!acc_o.is_valid_element(e)) continue;
        auto idx = acc_o.get_multidimensional_index(e);
        int d = int(idx[0]);
        int r = int(idx[1]);
        int gt = q0 + r;
        if (gt < p.seq_len && d < dh) {
            float inv_l = sm_l[r] > 0.0f ? (1.0f / sm_l[r]) : 0.0f;
            out[ulong(gt) * ulong(stride_tok) + ulong(h * dh + d)] = float(acc_o[e]) * inv_l;
        }
    }
}

kernel void mtl_nax_flux_bidir_attn_sage(
    device int8_t* q_i8 [[buffer(0)]],
    device int8_t* k_i8 [[buffer(1)]],
    device half* v_h16 [[buffer(2)]],
    const device float* sq [[buffer(3)]],
    const device float* sk [[buffer(4)]],
    device float* out [[buffer(5)]],
    constant RadFluxAttnH16Params& p [[buffer(6)]],
    uint2 gid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    int h = int(gid.x);
    int q0 = int(gid.y) * 32;
    if (h >= p.n_head || q0 >= p.seq_len) return;
    constexpr float LOG2E = 1.44269504f;
    float scale = rsqrt(float(p.dh)) * LOG2E;
    int stride_tok = p.n_head * p.dh;

    ulong h_off = ulong(h) * ulong(p.seq_pad) * 128ul;
    ulong s_off = ulong(h) * ulong(p.seq_pad);

    threadgroup FluxNaxSP32x128 sm_sp;
    threadgroup float sm_m[32];
    threadgroup float sm_l[32];
    threadgroup float sm_eo[32];
    threadgroup float sm_sq[32];
    threadgroup float sm_sk[128];
    threadgroup int sm_any[4];

    if (tid < 32u) {
        sm_m[tid] = -1e30f;
        sm_l[tid] = 0.0f;
        sm_eo[tid] = 1.0f;
        int gt = q0 + int(tid);
        sm_sq[tid] = (gt < p.seq_len) ? (sq[s_off + ulong(gt)] * scale) : 0.0f;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    tensor<device int8_t, dextents<int, 2>, tensor_inline> tQ(q_i8 + h_off, dextents<int, 2>(128, p.seq_pad));
    tensor<device int8_t, dextents<int, 2>, tensor_inline> tK(k_i8 + h_off, dextents<int, 2>(128, p.seq_pad));
    tensor<device half, dextents<int, 2>, tensor_inline> tV(v_h16 + h_off, dextents<int, 2>(128, p.seq_pad));
    tensor<threadgroup int32_t, dextents<int, 2>, tensor_inline> tS(sm_sp.si, dextents<int, 2>(128, 32));
    tensor<threadgroup half, dextents<int, 2>, tensor_inline> tP(sm_sp.p, dextents<int, 2>(128, 32));

    constexpr auto desc_qk = matmul2d_descriptor(32, 128, 128, false, true, false, matmul2d_descriptor::mode::multiply);
    matmul2d<desc_qk, execution_simdgroups<4>> op_qk;
    constexpr auto desc_pv = matmul2d_descriptor(32, 128, 128, false, false, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc_pv, execution_simdgroups<4>> op_pv;

    auto acc_o = op_pv.template get_destination_cooperative_tensor<decltype(tP), decltype(tV), float>();
    for (ushort e = 0; e < acc_o.get_capacity(); ++e) acc_o[e] = 0.0f;

    auto sQ = tQ.slice(0, q0);
    int rbase = int(sg) * 8;
    int c0 = int(lane);
    int c1 = c0 + 32;
    int c2 = c0 + 64;
    int c3 = c0 + 96;
    for (int k0 = 0; k0 < p.seq_len; k0 += 128) {
        int klim = min(128, p.seq_len - k0);
        auto acc_s = op_qk.template get_destination_cooperative_tensor<decltype(tQ), decltype(tK), int32_t>();
        auto sK = tK.slice(0, k0);
        op_qk.run(sQ, sK, acc_s);
        acc_s.store(tS);
        sm_sk[tid] = (int(tid) < klim) ? sk[s_off + ulong(k0 + int(tid))] : 0.0f;
        threadgroup_barrier(mem_flags::mem_threadgroup);

        half pv[8][4];
        bool local_rescale = false;
        float k0s = sm_sk[c0], k1s = sm_sk[c1], k2s = sm_sk[c2], k3s = sm_sk[c3];
        for (int r = 0; r < 8; ++r) {
            int row = rbase + r;
            float qs = sm_sq[row];
            float sc0 = (c0 < klim) ? (float(sm_sp.si[row * 128 + c0]) * qs * k0s) : -1e30f;
            float sc1 = (c1 < klim) ? (float(sm_sp.si[row * 128 + c1]) * qs * k1s) : -1e30f;
            float sc2 = (c2 < klim) ? (float(sm_sp.si[row * 128 + c2]) * qs * k2s) : -1e30f;
            float sc3 = (c3 < klim) ? (float(sm_sp.si[row * 128 + c3]) * qs * k3s) : -1e30f;
            float mt = simd_max(fmax(fmax(sc0, sc1), fmax(sc2, sc3)));
            float m_old = sm_m[row];
            float m_new = fmax(m_old, mt);
            float eo = (m_old > -1e29f) ? ((m_new > m_old) ? exp2(m_old - m_new) : 1.0f) : 0.0f;
            if (eo != 1.0f) local_rescale = true;
            float p0v = (c0 < klim && m_new > -1e29f) ? exp2(sc0 - m_new) : 0.0f;
            float p1v = (c1 < klim && m_new > -1e29f) ? exp2(sc1 - m_new) : 0.0f;
            float p2v = (c2 < klim && m_new > -1e29f) ? exp2(sc2 - m_new) : 0.0f;
            float p3v = (c3 < klim && m_new > -1e29f) ? exp2(sc3 - m_new) : 0.0f;
            float lsum = simd_sum((p0v + p1v) + (p2v + p3v));
            pv[r][0] = half(p0v);
            pv[r][1] = half(p1v);
            pv[r][2] = half(p2v);
            pv[r][3] = half(p3v);
            if (lane == 0u) {
                sm_eo[row] = eo;
                sm_m[row] = m_new;
                sm_l[row] = sm_l[row] * eo + lsum;
            }
        }
        if (lane == 0u) sm_any[sg] = local_rescale ? 1 : 0;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (int r = 0; r < 8; ++r) {
            int row = rbase + r;
            sm_sp.p[row * 128 + c0] = pv[r][0];
            sm_sp.p[row * 128 + c1] = pv[r][1];
            sm_sp.p[row * 128 + c2] = pv[r][2];
            sm_sp.p[row * 128 + c3] = pv[r][3];
        }
        if ((sm_any[0] | sm_any[1] | sm_any[2] | sm_any[3]) != 0) {
            for (ushort e = 0; e < acc_o.get_capacity(); ++e) {
                if (!acc_o.is_valid_element(e)) continue;
                acc_o[e] *= sm_eo[int(acc_o.get_multidimensional_index(e)[1])];
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        auto sV = tV.slice(0, k0);
        op_pv.run(tP, sV, acc_o);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    for (ushort e = 0; e < acc_o.get_capacity(); ++e) {
        if (!acc_o.is_valid_element(e)) continue;
        auto idx = acc_o.get_multidimensional_index(e);
        int d = int(idx[0]);
        int r = int(idx[1]);
        int gt = q0 + r;
        if (gt < p.seq_len && d < p.dh) {
            float inv_l = sm_l[r] > 0.0f ? (1.0f / sm_l[r]) : 0.0f;
            out[ulong(gt) * ulong(stride_tok) + ulong(h * p.dh + d)] = float(acc_o[e]) * inv_l;
        }
    }
}

kernel void mtl_nax_vae_mid_attn_f16(
    device half* q_hwc [[buffer(0)]],
    device half* k_hwc [[buffer(1)]],
    device half* v_hwc [[buffer(2)]],
    device float* out_chw [[buffer(3)]],
    constant RadVaeMidNaxParams& p [[buffer(4)]],
    uint2 gid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    int c_chunk = int(gid.x) * 128;
    int q0 = int(gid.y) * 32;
    if (c_chunk >= p.c || q0 >= p.hw) return;
    constexpr float LOG2E = 1.44269504f;
    float scale = rsqrt(float(p.c)) * LOG2E;

    threadgroup FluxNaxSP32x128 sm_sp;
    threadgroup float sm_m[32];
    threadgroup float sm_l[32];
    threadgroup float sm_eo[32];
    threadgroup int sm_any[4];

    if (tid < 32u) {
        sm_m[tid] = -1e30f;
        sm_l[tid] = 0.0f;
        sm_eo[tid] = 1.0f;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    tensor<device half, dextents<int, 2>, tensor_inline> tQ(q_hwc, dextents<int, 2>(p.c, p.hw_pad));
    tensor<device half, dextents<int, 2>, tensor_inline> tK(k_hwc, dextents<int, 2>(p.c, p.hw_pad));
    tensor<device half, dextents<int, 2>, tensor_inline> tV(v_hwc, dextents<int, 2>(p.c, p.hw_pad));
    tensor<threadgroup float, dextents<int, 2>, tensor_inline> tS(sm_sp.s, dextents<int, 2>(128, 32));
    tensor<threadgroup half, dextents<int, 2>, tensor_inline> tP(sm_sp.p, dextents<int, 2>(128, 32));

    constexpr auto desc_qk = matmul2d_descriptor(32, 128, 128, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc_qk, execution_simdgroups<4>> op_qk;
    constexpr auto desc_pv = matmul2d_descriptor(32, 128, 128, false, false, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc_pv, execution_simdgroups<4>> op_pv;

    auto acc_o = op_pv.template get_destination_cooperative_tensor<decltype(tP), decltype(tV), float>();
    for (ushort e = 0; e < acc_o.get_capacity(); ++e) acc_o[e] = 0.0f;

    int rbase = int(sg) * 8;
    int c0 = int(lane);
    int c1 = c0 + 32;
    int c2 = c0 + 64;
    int c3 = c0 + 96;
    for (int k0 = 0; k0 < p.hw; k0 += 128) {
        int klim = min(128, p.hw - k0);
        auto acc_s = op_qk.template get_destination_cooperative_tensor<decltype(tQ), decltype(tK), float>();
        for (ushort e = 0; e < acc_s.get_capacity(); ++e) acc_s[e] = 0.0f;
        for (int cc = 0; cc < p.c; cc += 128) {
            auto sQ = tQ.slice(cc, q0);
            auto sK = tK.slice(cc, k0);
            op_qk.run(sQ, sK, acc_s);
        }
        acc_s.store(tS);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        half pv[8][4];
        bool local_rescale = false;
        for (int r = 0; r < 8; ++r) {
            int row = rbase + r;
            float sc0 = (c0 < klim) ? (sm_sp.s[row * 128 + c0] * scale) : -1e30f;
            float sc1 = (c1 < klim) ? (sm_sp.s[row * 128 + c1] * scale) : -1e30f;
            float sc2 = (c2 < klim) ? (sm_sp.s[row * 128 + c2] * scale) : -1e30f;
            float sc3 = (c3 < klim) ? (sm_sp.s[row * 128 + c3] * scale) : -1e30f;
            float mt = simd_max(fmax(fmax(sc0, sc1), fmax(sc2, sc3)));
            float m_old = sm_m[row];
            float m_new = fmax(m_old, mt);
            float eo = (m_old > -1e29f) ? ((m_new > m_old) ? exp2(m_old - m_new) : 1.0f) : 0.0f;
            if (eo != 1.0f) local_rescale = true;
            float p0v = (c0 < klim && m_new > -1e29f) ? exp2(sc0 - m_new) : 0.0f;
            float p1v = (c1 < klim && m_new > -1e29f) ? exp2(sc1 - m_new) : 0.0f;
            float p2v = (c2 < klim && m_new > -1e29f) ? exp2(sc2 - m_new) : 0.0f;
            float p3v = (c3 < klim && m_new > -1e29f) ? exp2(sc3 - m_new) : 0.0f;
            float lsum = simd_sum((p0v + p1v) + (p2v + p3v));
            pv[r][0] = half(p0v);
            pv[r][1] = half(p1v);
            pv[r][2] = half(p2v);
            pv[r][3] = half(p3v);
            if (lane == 0u) {
                sm_eo[row] = eo;
                sm_m[row] = m_new;
                sm_l[row] = sm_l[row] * eo + lsum;
            }
        }
        if (lane == 0u) sm_any[sg] = local_rescale ? 1 : 0;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (int r = 0; r < 8; ++r) {
            int row = rbase + r;
            sm_sp.p[row * 128 + c0] = pv[r][0];
            sm_sp.p[row * 128 + c1] = pv[r][1];
            sm_sp.p[row * 128 + c2] = pv[r][2];
            sm_sp.p[row * 128 + c3] = pv[r][3];
        }
        if ((sm_any[0] | sm_any[1] | sm_any[2] | sm_any[3]) != 0) {
            for (ushort e = 0; e < acc_o.get_capacity(); ++e) {
                if (!acc_o.is_valid_element(e)) continue;
                acc_o[e] *= sm_eo[int(acc_o.get_multidimensional_index(e)[1])];
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        auto sV = tV.slice(c_chunk, k0);
        op_pv.run(tP, sV, acc_o);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    for (ushort e = 0; e < acc_o.get_capacity(); ++e) {
        if (!acc_o.is_valid_element(e)) continue;
        auto idx = acc_o.get_multidimensional_index(e);
        int d = int(idx[0]);
        int r = int(idx[1]);
        int gt = q0 + r;
        int ch = c_chunk + d;
        if (gt < p.hw && ch < p.c) {
            float inv_l = sm_l[r] > 0.0f ? (1.0f / sm_l[r]) : 0.0f;
            out_chw[ulong(ch) * ulong(p.hw) + ulong(gt)] = float(acc_o[e]) * inv_l;
        }
    }
}

kernel void mtl_nax_q4_0_tp_dequant_i8(
    const device uchar* W [[buffer(0)]],
    device int8_t* dst [[buffer(1)]],
    device float* sw [[buffer(2)]],
    constant GemmParams& p [[buffer(3)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    ushort lane [[thread_index_in_simdgroup]],
    ushort sg [[simdgroup_index_in_threadgroup]])
{
    int n_tile = int(tgid);
    int row_base = n_tile * 32;
    if (row_base >= p.n) return;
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
        float s = wmax * (1.0f / 127.0f);
        sm_inv[tid] = (wmax > 1e-8f) ? (127.0f / wmax) : 0.0f;
        if (row_base + int(tid) < p.n) sw[row_base + int(tid)] = s;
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
            int row = row_base + cy + q * 8;
            float sc = d[q] * inv_q[q];
            float4 lo = (float4(as_type<uchar4>(w[q] & 0x0f0f0f0fu)) - 8.0f) * sc;
            float4 hi = (float4(as_type<uchar4>((w[q] >> 4) & 0x0f0f0f0fu)) - 8.0f) * sc;
            device int8_t* rdst = dst + ulong(row) * ulong(p.k) + ulong(k0);
            *reinterpret_cast<device char4*>(rdst) = char4(clamp(rint(lo), -127.0f, 127.0f));
            *reinterpret_cast<device char4*>(rdst + 16) = char4(clamp(rint(hi), -127.0f, 127.0f));
        }
    }
}

kernel void mtl_nax_f16_to_i8_row(
    const device half* src [[buffer(0)]],
    device int8_t* dst [[buffer(1)]],
    device float* sx [[buffer(2)]],
    constant GemmParams& p [[buffer(3)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    int m = int(tgid);
    if (m >= p.B) return;
    int k4 = p.k >> 2;
    const device half4* s4 = reinterpret_cast<const device half4*>(src + ulong(m) * ulong(p.k));
    device char4* d4 = reinterpret_cast<device char4*>(dst + ulong(m) * ulong(p.k));
    float mx = 0.0f;
    for (int j = int(tid); j < k4; j += 256) {
        float4 v = fabs(float4(s4[j]));
        mx = fmax(mx, fmax(fmax(v.x, v.y), fmax(v.z, v.w)));
    }
    mx = simd_max(mx);
    threadgroup float sm[8];
    if (lane == 0u) sm[sg] = mx;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    threadgroup float sm_inv;
    if (tid == 0u) {
        float gm = fmax(fmax(fmax(sm[0], sm[1]), fmax(sm[2], sm[3])), fmax(fmax(sm[4], sm[5]), fmax(sm[6], sm[7])));
        sx[m] = gm * (1.0f / 127.0f);
        sm_inv = (gm > 1e-8f) ? (127.0f / gm) : 0.0f;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float inv = sm_inv;
    for (int j = int(tid); j < k4; j += 256) {
        d4[j] = char4(clamp(rint(float4(s4[j]) * inv), -127.0f, 127.0f));
    }
}

kernel void mtl_nax_gemm_i8_128x128(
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
        sm_sx[tid] = (m0 + int(tid) < p.B) ? sx[m0 + int(tid)] : 0.0f;
    }

    tensor<device int8_t, dextents<int, 2>, tensor_inline> tA(X, dextents<int, 2>(p.k, p.B));
    tensor<device int8_t, dextents<int, 2>, tensor_inline> tB(W, dextents<int, 2>(p.k, p.n));
    constexpr auto desc = matmul2d_descriptor(128, 128, 128, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroups<8>> op;
    auto acc = op.template get_destination_cooperative_tensor<decltype(tA), decltype(tB), int32_t>();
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
