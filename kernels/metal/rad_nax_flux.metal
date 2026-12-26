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
    int8_t pi8[32 * 128];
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
        if (gt < p.seq_len && d4 * 4 < dh) {
            float4 fv = *reinterpret_cast<const device float4*>(q + ulong(gt) * ulong(stride_tok) + ulong(h * dh + d4 * 4));
            *dst = half4(clamp(fv, -65500.0f, 65500.0f));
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

    auto acc_o = op_pv.template get_destination_cooperative_tensor<nax_unqual_t<decltype(tP)>, nax_unqual_t<decltype(tV)>, float>();
    for (ushort e = 0; e < acc_o.get_capacity(); ++e) acc_o[e] = 0.0f;

    for (int k0 = 0; k0 < p.seq_len; k0 += 32) {
        int klim = min(32, p.seq_len - k0);
        for (int idx4 = int(tid); idx4 < 32 * 32; idx4 += 128) {
            int r = idx4 >> 5;
            int d4 = idx4 & 31;
            threadgroup half4* dk = reinterpret_cast<threadgroup half4*>(sm_k + r * 128 + d4 * 4);
            threadgroup half4* dv = reinterpret_cast<threadgroup half4*>(sm_v + r * 128 + d4 * 4);
            if (r < klim && d4 * 4 < dh) {
                ulong off = ulong(k0 + r) * ulong(stride_tok) + ulong(h * dh + d4 * 4);
                *dk = half4(clamp(*reinterpret_cast<const device float4*>(k + off), -65500.0f, 65500.0f));
                *dv = half4(clamp(*reinterpret_cast<const device float4*>(v + off), -65500.0f, 65500.0f));
            } else {
                *dk = half4(0.0h);
                *dv = half4(0.0h);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        auto acc_s = op_qk.template get_destination_cooperative_tensor<nax_unqual_t<decltype(tQ)>, nax_unqual_t<decltype(tK)>, float>();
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
            float eo = (m_old > -1e29f) ? ((m_new > m_old) ? exp(m_old - m_new) : 1.0f) : 0.0f;
            float pv = (int(lane) < klim && m_new > -1e29f) ? exp(sc - m_new) : 0.0f;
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

kernel void mtl_nax_flux_bidir_attn_d256(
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

    threadgroup half sm_q0[32 * 128];
    threadgroup half sm_q1[32 * 128];
    threadgroup half sm_kv[32 * 128];
    threadgroup FluxNaxSP sm_sp;
    threadgroup float sm_m[32];
    threadgroup float sm_l[32];
    threadgroup float sm_eo[32];

    for (int idx4 = int(tid); idx4 < 32 * 32; idx4 += 128) {
        int r = idx4 >> 5;
        int d4 = idx4 & 31;
        int gt = q0 + r;
        threadgroup half4* dst0 = reinterpret_cast<threadgroup half4*>(sm_q0 + r * 128 + d4 * 4);
        threadgroup half4* dst1 = reinterpret_cast<threadgroup half4*>(sm_q1 + r * 128 + d4 * 4);
        if (gt < p.seq_len) {
            ulong qbase = ulong(gt) * ulong(stride_tok) + ulong(h * dh);
            *dst0 = half4(clamp(*reinterpret_cast<const device float4*>(q + qbase + ulong(d4 * 4)), -65500.0f, 65500.0f));
            *dst1 = (128 + d4 * 4 < dh)
                ? half4(clamp(*reinterpret_cast<const device float4*>(q + qbase + 128ul + ulong(d4 * 4)), -65500.0f, 65500.0f))
                : half4(0.0h);
        } else {
            *dst0 = half4(0.0h);
            *dst1 = half4(0.0h);
        }
    }
    if (tid < 32u) {
        sm_m[tid] = -1e30f;
        sm_l[tid] = 0.0f;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    tensor<threadgroup half, dextents<int, 2>, tensor_inline> tQ0(sm_q0, dextents<int, 2>(128, 32));
    tensor<threadgroup half, dextents<int, 2>, tensor_inline> tQ1(sm_q1, dextents<int, 2>(128, 32));
    tensor<threadgroup half, dextents<int, 2>, tensor_inline> tKV(sm_kv, dextents<int, 2>(128, 32));
    tensor<threadgroup float, dextents<int, 2>, tensor_inline> tS(sm_sp.s, dextents<int, 2>(32, 32));
    tensor<threadgroup half, dextents<int, 2>, tensor_inline> tP(sm_sp.p, dextents<int, 2>(32, 32));

    constexpr auto desc_qk_m = matmul2d_descriptor(32, 32, 128, false, true, false, matmul2d_descriptor::mode::multiply);
    constexpr auto desc_qk_a = matmul2d_descriptor(32, 32, 128, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    constexpr auto desc_pv = matmul2d_descriptor(32, 128, 32, false, false, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc_qk_m, execution_simdgroups<4>> op_qk_m;
    matmul2d<desc_qk_a, execution_simdgroups<4>> op_qk_a;
    matmul2d<desc_pv, execution_simdgroups<4>> op_pv;

    auto acc_o0 = op_pv.template get_destination_cooperative_tensor<nax_unqual_t<decltype(tP)>, nax_unqual_t<decltype(tKV)>, float>();
    auto acc_o1 = op_pv.template get_destination_cooperative_tensor<nax_unqual_t<decltype(tP)>, nax_unqual_t<decltype(tKV)>, float>();
    for (ushort e = 0; e < acc_o0.get_capacity(); ++e) { acc_o0[e] = 0.0f; acc_o1[e] = 0.0f; }

    for (int k0 = 0; k0 < p.seq_len; k0 += 32) {
        int klim = min(32, p.seq_len - k0);
        for (int idx4 = int(tid); idx4 < 32 * 32; idx4 += 128) {
            int r = idx4 >> 5;
            int d4 = idx4 & 31;
            threadgroup half4* dk = reinterpret_cast<threadgroup half4*>(sm_kv + r * 128 + d4 * 4);
            if (r < klim) {
                ulong off = ulong(k0 + r) * ulong(stride_tok) + ulong(h * dh + d4 * 4);
                *dk = half4(clamp(*reinterpret_cast<const device float4*>(k + off), -65500.0f, 65500.0f));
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
            threadgroup half4* dk = reinterpret_cast<threadgroup half4*>(sm_kv + r * 128 + d4 * 4);
            if (r < klim && 128 + d4 * 4 < dh) {
                ulong off = ulong(k0 + r) * ulong(stride_tok) + ulong(h * dh + 128 + d4 * 4);
                *dk = half4(clamp(*reinterpret_cast<const device float4*>(k + off), -65500.0f, 65500.0f));
            } else {
                *dk = half4(0.0h);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        op_qk_a.run(tQ1, tKV, acc_s);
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
            float eo = (m_old > -1e29f) ? ((m_new > m_old) ? exp(m_old - m_new) : 1.0f) : 0.0f;
            float pv = (int(lane) < klim && m_new > -1e29f) ? exp(sc - m_new) : 0.0f;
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
        for (ushort e = 0; e < acc_o0.get_capacity(); ++e) {
            if (!acc_o0.is_valid_element(e)) continue;
            auto idx = acc_o0.get_multidimensional_index(e);
            float eo = sm_eo[int(idx[1])];
            acc_o0[e] = acc_o0[e] * eo;
            acc_o1[e] = acc_o1[e] * eo;
        }
        for (int idx4 = int(tid); idx4 < 32 * 32; idx4 += 128) {
            int r = idx4 >> 5;
            int d4 = idx4 & 31;
            threadgroup half4* dv = reinterpret_cast<threadgroup half4*>(sm_kv + r * 128 + d4 * 4);
            if (r < klim) {
                ulong off = ulong(k0 + r) * ulong(stride_tok) + ulong(h * dh + d4 * 4);
                *dv = half4(clamp(*reinterpret_cast<const device float4*>(v + off), -65500.0f, 65500.0f));
            } else {
                *dv = half4(0.0h);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        op_pv.run(tP, tKV, acc_o0);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (int idx4 = int(tid); idx4 < 32 * 32; idx4 += 128) {
            int r = idx4 >> 5;
            int d4 = idx4 & 31;
            threadgroup half4* dv = reinterpret_cast<threadgroup half4*>(sm_kv + r * 128 + d4 * 4);
            if (r < klim && 128 + d4 * 4 < dh) {
                ulong off = ulong(k0 + r) * ulong(stride_tok) + ulong(h * dh + 128 + d4 * 4);
                *dv = half4(clamp(*reinterpret_cast<const device float4*>(v + off), -65500.0f, 65500.0f));
            } else {
                *dv = half4(0.0h);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        op_pv.run(tP, tKV, acc_o1);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    for (ushort e = 0; e < acc_o0.get_capacity(); ++e) {
        if (!acc_o0.is_valid_element(e)) continue;
        auto idx = acc_o0.get_multidimensional_index(e);
        int d = int(idx[0]);
        int r = int(idx[1]);
        int gt = q0 + r;
        if (gt < p.seq_len) {
            float inv_l = sm_l[r] > 0.0f ? (1.0f / sm_l[r]) : 0.0f;
            ulong obase = ulong(gt) * ulong(stride_tok) + ulong(h * dh);
            out[obase + ulong(d)] = float(acc_o0[e]) * inv_l;
            if (128 + d < dh) {
                out[obase + ulong(128 + d)] = float(acc_o1[e]) * inv_l;
            }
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

    auto acc_o = op_pv.template get_destination_cooperative_tensor<nax_unqual_t<decltype(tP)>, nax_unqual_t<decltype(tV)>, float>();
    for (ushort e = 0; e < acc_o.get_capacity(); ++e) acc_o[e] = 0.0f;

    auto sQ = tQ.slice(0, q0);
    int rbase = int(sg) * 8;
    int c0 = int(lane);
    int c1 = c0 + 32;
    int c2 = c0 + 64;
    int c3 = c0 + 96;
    for (int k0 = 0; k0 < p.seq_len; k0 += 128) {
        int klim = min(128, p.seq_len - k0);
        auto acc_s = op_qk.template get_destination_cooperative_tensor<nax_unqual_t<decltype(tQ)>, nax_unqual_t<decltype(tK)>, int32_t>();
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

kernel void mtl_nax_flux_bidir_attn_sage2(
    device int8_t* q_i8 [[buffer(0)]],
    device int8_t* k_i8 [[buffer(1)]],
    device int8_t* v_i8 [[buffer(2)]],
    const device float* sq [[buffer(3)]],
    const device float* sk [[buffer(4)]],
    const device float* sv [[buffer(5)]],
    device float* out [[buffer(6)]],
    constant RadFluxAttnH16Params& p [[buffer(7)]],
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

    threadgroup int32_t sm_si[32 * 128];
    threadgroup int8_t sm_pi8[32 * 128];
    threadgroup float sm_m[32];
    threadgroup float sm_l[32];
    threadgroup float sm_eo[32];
    threadgroup float sm_et[32];
    threadgroup float sm_sq[32];
    threadgroup float sm_sk[128];
    threadgroup float sm_sv[128];

    if (tid < 32u) {
        sm_m[tid] = -1e30f;
        sm_l[tid] = 0.0f;
        sm_eo[tid] = 1.0f;
        sm_et[tid] = 1.0f;
        int gt = q0 + int(tid);
        sm_sq[tid] = (gt < p.seq_len) ? (sq[s_off + ulong(gt)] * scale) : 0.0f;
    }
    sm_sv[tid] = sv[ulong(h) * 128ul + ulong(tid)];
    threadgroup_barrier(mem_flags::mem_threadgroup);

    tensor<device int8_t, dextents<int, 2>, tensor_inline> tQ(q_i8 + h_off, dextents<int, 2>(128, p.seq_pad));
    tensor<device int8_t, dextents<int, 2>, tensor_inline> tK(k_i8 + h_off, dextents<int, 2>(128, p.seq_pad));
    tensor<device int8_t, dextents<int, 2>, tensor_inline> tV(v_i8 + h_off, dextents<int, 2>(128, p.seq_pad));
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
    for (int k0 = 0; k0 < p.seq_len; k0 += 128) {
        int klim = min(128, p.seq_len - k0);
        auto acc_s = op_qk.template get_destination_cooperative_tensor<nax_unqual_t<decltype(tQ)>, nax_unqual_t<decltype(tK)>, int32_t>();
        auto sK = tK.slice(0, k0);
        op_qk.run(sQ, sK, acc_s);
        acc_s.store(tS);
        sm_sk[tid] = (int(tid) < klim) ? sk[s_off + ulong(k0 + int(tid))] : 0.0f;
        threadgroup_barrier(mem_flags::mem_threadgroup);

        float k0s = sm_sk[c0], k1s = sm_sk[c1], k2s = sm_sk[c2], k3s = sm_sk[c3];
        if (klim == 128) {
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
                float et = (mt > -1e29f && m_new > -1e29f) ? exp2(mt - m_new) : 0.0f;
                float p0v = (mt > -1e29f) ? exp2(sc0 - mt) : 0.0f;
                float p1v = (mt > -1e29f) ? exp2(sc1 - mt) : 0.0f;
                float p2v = (mt > -1e29f) ? exp2(sc2 - mt) : 0.0f;
                float p3v = (mt > -1e29f) ? exp2(sc3 - mt) : 0.0f;
                int8_t q0v = int8_t(clamp(fma(p0v, 127.0f, 0.5f), 0.0f, 127.0f));
                int8_t q1v = int8_t(clamp(fma(p1v, 127.0f, 0.5f), 0.0f, 127.0f));
                int8_t q2v = int8_t(clamp(fma(p2v, 127.0f, 0.5f), 0.0f, 127.0f));
                int8_t q3v = int8_t(clamp(fma(p3v, 127.0f, 0.5f), 0.0f, 127.0f));
                sm_pi8[ro + c0] = q0v;
                sm_pi8[ro + c1] = q1v;
                sm_pi8[ro + c2] = q2v;
                sm_pi8[ro + c3] = q3v;
                int lsum_i = simd_sum((int(q0v) + int(q1v)) + (int(q2v) + int(q3v)));
                if (lane == 0u) {
                    sm_eo[row] = eo;
                    sm_et[row] = et;
                    sm_m[row] = m_new;
                    sm_l[row] = sm_l[row] * eo + float(lsum_i) * et;
                }
            }
        } else {
            for (int r = 0; r < 8; ++r) {
                int row = rbase + r;
                float qs = sm_sq[row];
                int ro = row * 128;
                float sc0 = (c0 < klim) ? (float(sm_si[ro + c0]) * qs * k0s) : -1e30f;
                float sc1 = (c1 < klim) ? (float(sm_si[ro + c1]) * qs * k1s) : -1e30f;
                float sc2 = (c2 < klim) ? (float(sm_si[ro + c2]) * qs * k2s) : -1e30f;
                float sc3 = (c3 < klim) ? (float(sm_si[ro + c3]) * qs * k3s) : -1e30f;
                float mt = simd_max(fmax(fmax(sc0, sc1), fmax(sc2, sc3)));
                float m_old = sm_m[row];
                float m_new = fmax(m_old, mt);
                float eo = (m_old > -1e29f) ? ((m_new > m_old) ? exp2(m_old - m_new) : 1.0f) : 0.0f;
                float et = (mt > -1e29f && m_new > -1e29f) ? exp2(mt - m_new) : 0.0f;
                float p0v = (c0 < klim && mt > -1e29f) ? exp2(sc0 - mt) : 0.0f;
                float p1v = (c1 < klim && mt > -1e29f) ? exp2(sc1 - mt) : 0.0f;
                float p2v = (c2 < klim && mt > -1e29f) ? exp2(sc2 - mt) : 0.0f;
                float p3v = (c3 < klim && mt > -1e29f) ? exp2(sc3 - mt) : 0.0f;
                int8_t q0v = int8_t(clamp(fma(p0v, 127.0f, 0.5f), 0.0f, 127.0f));
                int8_t q1v = int8_t(clamp(fma(p1v, 127.0f, 0.5f), 0.0f, 127.0f));
                int8_t q2v = int8_t(clamp(fma(p2v, 127.0f, 0.5f), 0.0f, 127.0f));
                int8_t q3v = int8_t(clamp(fma(p3v, 127.0f, 0.5f), 0.0f, 127.0f));
                sm_pi8[ro + c0] = q0v;
                sm_pi8[ro + c1] = q1v;
                sm_pi8[ro + c2] = q2v;
                sm_pi8[ro + c3] = q3v;
                int lsum_i = simd_sum((int(q0v) + int(q1v)) + (int(q2v) + int(q3v)));
                if (lane == 0u) {
                    sm_eo[row] = eo;
                    sm_et[row] = et;
                    sm_m[row] = m_new;
                    sm_l[row] = sm_l[row] * eo + float(lsum_i) * et;
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        auto sV = tV.slice(0, k0);
        op_pv.run(tP, sV, acc_tile);
        if (k0 == 0) {
            for (ushort e = 0; e < cap; ++e) {
                if (!acc_tile.is_valid_element(e)) continue;
                acc_o[e] = float(acc_tile[e]) * sm_et[row_of_e[e]];
            }
        } else {
            for (ushort e = 0; e < cap; ++e) {
                if (!acc_tile.is_valid_element(e)) continue;
                uchar r = row_of_e[e];
                acc_o[e] = fma(acc_o[e], sm_eo[r], float(acc_tile[e]) * sm_et[r]);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    for (ushort e = 0; e < acc_tile.get_capacity(); ++e) {
        if (!acc_tile.is_valid_element(e)) continue;
        auto idx = acc_tile.get_multidimensional_index(e);
        int d = int(idx[0]);
        int r = int(idx[1]);
        int gt = q0 + r;
        if (gt < p.seq_len && d < p.dh) {
            float inv_l = sm_l[r] > 0.0f ? (1.0f / sm_l[r]) : 0.0f;
            out[ulong(gt) * ulong(stride_tok) + ulong(h * p.dh + d)] = acc_o[e] * sm_sv[d] * inv_l;
        }
    }
}

kernel void mtl_nax_vae_mid_attn_f16_512(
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
    int q0 = int(gid.y) * 32;
    if (q0 >= p.hw) return;
    constexpr float LOG2E = 1.44269504f;
    float scale = rsqrt(512.0f) * LOG2E;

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

    tensor<device half, dextents<int, 2>, tensor_inline> tQ(q_hwc, dextents<int, 2>(512, p.hw_pad));
    tensor<device half, dextents<int, 2>, tensor_inline> tK(k_hwc, dextents<int, 2>(512, p.hw_pad));
    tensor<device half, dextents<int, 2>, tensor_inline> tV(v_hwc, dextents<int, 2>(512, p.hw_pad));
    tensor<threadgroup float, dextents<int, 2>, tensor_inline> tS(sm_sp.s, dextents<int, 2>(128, 32));
    tensor<threadgroup half, dextents<int, 2>, tensor_inline> tP(sm_sp.p, dextents<int, 2>(128, 32));

    constexpr auto desc_qk = matmul2d_descriptor(32, 128, 128, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc_qk, execution_simdgroups<4>> op_qk;
    constexpr auto desc_pv = matmul2d_descriptor(32, 128, 128, false, false, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc_pv, execution_simdgroups<4>> op_pv;

    auto acc0 = op_pv.template get_destination_cooperative_tensor<nax_unqual_t<decltype(tP)>, nax_unqual_t<decltype(tV)>, float>();
    auto acc1 = op_pv.template get_destination_cooperative_tensor<nax_unqual_t<decltype(tP)>, nax_unqual_t<decltype(tV)>, float>();
    auto acc2 = op_pv.template get_destination_cooperative_tensor<nax_unqual_t<decltype(tP)>, nax_unqual_t<decltype(tV)>, float>();
    auto acc3 = op_pv.template get_destination_cooperative_tensor<nax_unqual_t<decltype(tP)>, nax_unqual_t<decltype(tV)>, float>();
    for (ushort e = 0; e < acc0.get_capacity(); ++e) {
        acc0[e] = 0.0f; acc1[e] = 0.0f; acc2[e] = 0.0f; acc3[e] = 0.0f;
    }

    int rbase = int(sg) * 8;
    int c0 = int(lane), c1 = c0 + 32, c2 = c0 + 64, c3 = c0 + 96;
    for (int k0 = 0; k0 < p.hw; k0 += 128) {
        int klim = min(128, p.hw - k0);
        auto acc_s = op_qk.template get_destination_cooperative_tensor<nax_unqual_t<decltype(tQ)>, nax_unqual_t<decltype(tK)>, float>();
        for (ushort e = 0; e < acc_s.get_capacity(); ++e) acc_s[e] = 0.0f;
        for (int cc = 0; cc < 512; cc += 128) {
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
            pv[r][0] = half(p0v); pv[r][1] = half(p1v); pv[r][2] = half(p2v); pv[r][3] = half(p3v);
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
            for (ushort e = 0; e < acc0.get_capacity(); ++e) {
                if (!acc0.is_valid_element(e)) continue;
                float eo = sm_eo[int(acc0.get_multidimensional_index(e)[1])];
                acc0[e] *= eo; acc1[e] *= eo; acc2[e] *= eo; acc3[e] *= eo;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        auto sV0 = tV.slice(0, k0);
        auto sV1 = tV.slice(128, k0);
        auto sV2 = tV.slice(256, k0);
        auto sV3 = tV.slice(384, k0);
        op_pv.run(tP, sV0, acc0);
        op_pv.run(tP, sV1, acc1);
        op_pv.run(tP, sV2, acc2);
        op_pv.run(tP, sV3, acc3);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    for (ushort e = 0; e < acc0.get_capacity(); ++e) {
        if (!acc0.is_valid_element(e)) continue;
        auto idx = acc0.get_multidimensional_index(e);
        int d = int(idx[0]);
        int r = int(idx[1]);
        int gt = q0 + r;
        if (gt < p.hw) {
            float inv_l = sm_l[r] > 0.0f ? (1.0f / sm_l[r]) : 0.0f;
            out_chw[ulong(d) * ulong(p.hw) + ulong(gt)] = float(acc0[e]) * inv_l;
            out_chw[ulong(128 + d) * ulong(p.hw) + ulong(gt)] = float(acc1[e]) * inv_l;
            out_chw[ulong(256 + d) * ulong(p.hw) + ulong(gt)] = float(acc2[e]) * inv_l;
            out_chw[ulong(384 + d) * ulong(p.hw) + ulong(gt)] = float(acc3[e]) * inv_l;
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

    auto acc_o = op_pv.template get_destination_cooperative_tensor<nax_unqual_t<decltype(tP)>, nax_unqual_t<decltype(tV)>, float>();
    for (ushort e = 0; e < acc_o.get_capacity(); ++e) acc_o[e] = 0.0f;

    int rbase = int(sg) * 8;
    int c0 = int(lane);
    int c1 = c0 + 32;
    int c2 = c0 + 64;
    int c3 = c0 + 96;
    for (int k0 = 0; k0 < p.hw; k0 += 128) {
        int klim = min(128, p.hw - k0);
        auto acc_s = op_qk.template get_destination_cooperative_tensor<nax_unqual_t<decltype(tQ)>, nax_unqual_t<decltype(tK)>, float>();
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

kernel void mtl_nax_q8_0_tp_dequant_i8(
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
    ulong tile_bytes = ulong(nblk) * 1088ul;
    const device uchar* tbase = W + ulong(n_tile) * tile_bytes;
    int cx = int((lane & 1u) | ((lane >> 2u) & 2u));
    int cy = int(((lane >> 1u) & 3u) | ((lane >> 2u) & 4u));

    float md[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    for (int b = int(sg); b < nblk; b += 4) {
        const device uchar* bp = tbase + ulong(b) * 1088ul;
        half4 dw = reinterpret_cast<const device half4*>(bp + 1024ul)[cy];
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
        float wmax = mx * 127.0f;
        float s = wmax * (1.0f / 127.0f);
        sm_inv[tid] = (wmax > 1e-8f) ? (127.0f / wmax) : 0.0f;
        if (row_base + int(tid) < p.n) sw[row_base + int(tid)] = s;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float inv_q[4];
    for (int q = 0; q < 4; ++q) inv_q[q] = sm_inv[cy + q * 8];

    for (int b = int(sg); b < nblk; b += 4) {
        const device uchar* bp = tbase + ulong(b) * 1088ul;
        uint4 wlov = reinterpret_cast<const device uint4*>(bp)[lane];
        uint4 whiv = reinterpret_cast<const device uint4*>(bp + 512ul)[lane];
        half4 dw = reinterpret_cast<const device half4*>(bp + 1024ul)[cy];
        uint wlo[4] = {wlov.x, wlov.y, wlov.z, wlov.w};
        uint whi[4] = {whiv.x, whiv.y, whiv.z, whiv.w};
        float d[4] = {float(dw.x), float(dw.y), float(dw.z), float(dw.w)};
        int k0 = b * 32 + cx * 4;
        #pragma unroll
        for (int q = 0; q < 4; ++q) {
            int row = row_base + cy + q * 8;
            float sc = d[q] * inv_q[q];
            float4 lo = float4(as_type<char4>(wlo[q])) * sc;
            float4 hi = float4(as_type<char4>(whi[q])) * sc;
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
    if (k4 <= 2048) {
        float4 reg[8];
        int ri = 0;
        for (int j = int(tid); j < k4; j += 256, ++ri) {
            float4 v = float4(s4[j]);
            reg[ri] = v;
            float4 av = fabs(v);
            mx = fmax(mx, fmax(fmax(av.x, av.y), fmax(av.z, av.w)));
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
        ri = 0;
        for (int j = int(tid); j < k4; j += 256, ++ri) {
            d4[j] = char4(clamp(rint(reg[ri] * inv), -127.0f, 127.0f));
        }
        return;
    }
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

kernel void mtl_nax_i8_row_to_f16(
    const device int8_t* src [[buffer(0)]],
    const device float* sx [[buffer(1)]],
    device half* dst [[buffer(2)]],
    constant GemmParams& p [[buffer(3)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]])
{
    int m = int(tgid);
    if (m >= p.B) return;
    int k4 = p.k >> 2;
    float sc = sx[m];
    const device char4* s4 = reinterpret_cast<const device char4*>(src + ulong(m) * ulong(p.k));
    device half4* d4 = reinterpret_cast<device half4*>(dst + ulong(m) * ulong(p.k));
    for (int j = int(tid); j < k4; j += 256) {
        d4[j] = half4(float4(s4[j]) * sc);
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

    int m_pad = (p.B + 127) & ~127;
    int n_pad = (p.n + 127) & ~127;
    tensor<device int8_t, dextents<int, 2>, tensor_inline> tA(X, dextents<int, 2>(p.k, m_pad));
    tensor<device int8_t, dextents<int, 2>, tensor_inline> tB(W, dextents<int, 2>(p.k, n_pad));
    constexpr auto desc = matmul2d_descriptor(128, 128, 64, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroups<8>> op;
    auto acc = op.template get_destination_cooperative_tensor<nax_unqual_t<decltype(tA)>, nax_unqual_t<decltype(tB)>, int32_t>();
    for (ushort e = 0; e < acc.get_capacity(); ++e) acc[e] = 0;
    for (int k0 = 0; k0 < p.k; k0 += 64) {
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

kernel void mtl_nax_gemm_i8_128x64(
    device int8_t* W [[buffer(0)]],
    device int8_t* X [[buffer(1)]],
    device float* Y [[buffer(2)]],
    const device float* sw [[buffer(3)]],
    const device float* sx [[buffer(4)]],
    constant GemmParams& p [[buffer(5)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]])
{
    uint gx = uint((p.n + 63) >> 6);
    uint gy = uint((p.B + 127) >> 7);
    uint at = tgid.y * 16u + tgid.x;
    if (at >= gx * gy) return;
    uint2 tile = nax_f16_walk16(at, gx, gy);
    int n0 = int(tile.x) * 64;
    int m0 = int(tile.y) * 128;
    if (m0 >= p.B || n0 >= p.n) return;

    threadgroup float sm_sw[64];
    threadgroup float sm_sx[128];
    if (tid < 64u) {
        sm_sw[tid] = (n0 + int(tid) < p.n) ? sw[n0 + int(tid)] : 0.0f;
    }
    if (tid < 128u) {
        sm_sx[tid] = (m0 + int(tid) < p.B) ? sx[m0 + int(tid)] : 0.0f;
    }

    int m_pad = (p.B + 127) & ~127;
    int n_pad = (p.n + 63) & ~63;
    tensor<device int8_t, dextents<int, 2>, tensor_inline> tA(X, dextents<int, 2>(p.k, m_pad));
    tensor<device int8_t, dextents<int, 2>, tensor_inline> tB(W, dextents<int, 2>(p.k, n_pad));
    constexpr auto desc = matmul2d_descriptor(128, 64, 64, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroups<4>> op;
    auto acc = op.template get_destination_cooperative_tensor<nax_unqual_t<decltype(tA)>, nax_unqual_t<decltype(tB)>, int32_t>();
    for (ushort e = 0; e < acc.get_capacity(); ++e) acc[e] = 0;
    for (int k0 = 0; k0 < p.k; k0 += 64) {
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

kernel void mtl_nax_f32_to_i8_row(
    const device float* src [[buffer(0)]],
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
    const device float4* s4 = reinterpret_cast<const device float4*>(src + ulong(m) * ulong(p.k));
    device char4* d4 = reinterpret_cast<device char4*>(dst + ulong(m) * ulong(p.k));
    float mx = 0.0f;
    if (k4 <= 2048) {
        float4 reg[8];
        int ri = 0;
        for (int j = int(tid); j < k4; j += 256, ++ri) {
            float4 v = float4(s4[j]);
            reg[ri] = v;
            float4 av = fabs(v);
            mx = fmax(mx, fmax(fmax(av.x, av.y), fmax(av.z, av.w)));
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
        ri = 0;
        for (int j = int(tid); j < k4; j += 256, ++ri) {
            d4[j] = char4(clamp(rint(reg[ri] * inv), -127.0f, 127.0f));
        }
        return;
    }
    for (int j = int(tid); j < k4; j += 256) {
        float4 v = fabs(s4[j]);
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
        d4[j] = char4(clamp(rint(s4[j] * inv), -127.0f, 127.0f));
    }
}

kernel void mtl_rad_flux_swiglu_to_i8(
    const device float* x [[buffer(0)]],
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
    ulong src_base = ulong(m) * ulong(p.k * 2);
    const device float4* g4 = reinterpret_cast<const device float4*>(x + src_base);
    const device float4* u4 = reinterpret_cast<const device float4*>(x + src_base + ulong(p.k));
    device char4* d4 = reinterpret_cast<device char4*>(dst + ulong(m) * ulong(p.k));
    float4 cache[14];
    int n_iter = (k4 + 255) >> 8;
    float mx = 0.0f;
    if (n_iter <= 14) {
        for (int it = 0; it < n_iter; ++it) {
            int j = it * 256 + int(tid);
            if (j < k4) {
                float4 g = g4[j];
                float4 act = (g / (float4(1.0f) + exp(-g))) * u4[j];
                cache[it] = act;
                float4 av = fabs(act);
                mx = fmax(mx, fmax(fmax(av.x, av.y), fmax(av.z, av.w)));
            }
        }
    } else {
        for (int j = int(tid); j < k4; j += 256) {
            float4 g = g4[j];
            float4 act = (g / (float4(1.0f) + exp(-g))) * u4[j];
            float4 av = fabs(act);
            mx = fmax(mx, fmax(fmax(av.x, av.y), fmax(av.z, av.w)));
        }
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
    if (n_iter <= 14) {
        for (int it = 0; it < n_iter; ++it) {
            int j = it * 256 + int(tid);
            if (j < k4) d4[j] = char4(clamp(rint(cache[it] * inv), -127.0f, 127.0f));
        }
    } else {
        for (int j = int(tid); j < k4; j += 256) {
            float4 g = g4[j];
            float4 act = (g / (float4(1.0f) + exp(-g))) * u4[j];
            d4[j] = char4(clamp(rint(act * inv), -127.0f, 127.0f));
        }
    }
}

struct RadVaePackWI8Params { int cout; int k_raw; int k_pad; };
struct RadVaePixAmaxParams { int cin; int hin; int win; };
struct RadVaeIm2ColI8Params { int cin; int hin; int win; int hout; int wout; int kh; int kw; int stride; int pad; int y0; int strip_h; int k_raw; int k_pad; };
struct RadVaeHwcChwCoalParams { int cout; int hout; int wout; int y0; int strip_h; int has_bias; };

kernel void mtl_rad_vae_pack_w_i8(
    const device float* w [[buffer(0)]],
    device int8_t* wi8 [[buffer(1)]],
    device float* sw [[buffer(2)]],
    constant RadVaePackWI8Params& p [[buffer(3)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    int oc = int(tgid);
    if (oc >= p.cout) return;
    const device float* wr = w + ulong(oc) * ulong(p.k_raw);
    device int8_t* dr = wi8 + ulong(oc) * ulong(p.k_pad);
    float mx = 0.0f;
    for (int j = int(tid); j < p.k_raw; j += 256) mx = fmax(mx, fabs(wr[j]));
    mx = simd_max(mx);
    threadgroup float sm[8];
    if (lane == 0u) sm[sg] = mx;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    threadgroup float sm_inv;
    if (tid == 0u) {
        float gm = fmax(fmax(fmax(sm[0], sm[1]), fmax(sm[2], sm[3])), fmax(fmax(sm[4], sm[5]), fmax(sm[6], sm[7])));
        sw[oc] = gm * (1.0f / 127.0f);
        sm_inv = (gm > 1e-8f) ? (127.0f / gm) : 0.0f;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float inv = sm_inv;
    for (int j = int(tid); j < p.k_pad; j += 256) {
        dr[j] = (j < p.k_raw) ? int8_t(clamp(rint(wr[j] * inv), -127.0f, 127.0f)) : int8_t(0);
    }
}

kernel void mtl_rad_vae_pix_amax(
    const device float* x [[buffer(0)]],
    device float* amax_hw [[buffer(1)]],
    constant RadVaePixAmaxParams& p [[buffer(2)]],
    uint gid [[thread_position_in_grid]])
{
    int hw = p.hin * p.win;
    int sp4 = int(gid);
    if ((hw & 3) == 0) {
        int hw4 = hw >> 2;
        if (sp4 >= hw4) return;
        const device float4* x4 = reinterpret_cast<const device float4*>(x);
        float4 mx = float4(0.0f);
        for (int c = 0; c < p.cin; ++c) {
            mx = fmax(mx, fabs(x4[ulong(c) * ulong(hw4) + ulong(sp4)]));
        }
        reinterpret_cast<device float4*>(amax_hw)[sp4] = mx;
    } else {
        int sp = int(gid);
        if (sp >= hw) return;
        ulong hw_u = ulong(hw);
        float mx = 0.0f;
        for (int c = 0; c < p.cin; ++c) {
            mx = fmax(mx, fabs(x[ulong(c) * hw_u + ulong(sp)]));
        }
        amax_hw[sp] = mx;
    }
}

kernel void mtl_rad_vae_im2col_i8_3x3(
    const device float* x [[buffer(0)]],
    const device float* inv_sx [[buffer(1)]],
    device int8_t* xi8 [[buffer(2)]],
    constant RadVaeIm2ColI8Params& p [[buffer(3)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint3 ltid [[thread_position_in_threadgroup]])
{
    int ox0 = int(tgid.x) * 16;
    int ly0 = int(tgid.y) * 4;
    int ic0 = int(tgid.z) * 8;
    if (ly0 >= p.strip_h || ox0 >= p.wout || ic0 >= p.cin) return;
    int oy0 = p.y0 + ly0;
    int tid = int(ltid.y) * 16 + int(ltid.x);
    int tx = int(ltid.x);
    int ty = int(ltid.y);
    int n_rows = min(4, p.strip_h - ly0);

    threadgroup float sm_inv[4][16];
    threadgroup float sm_x[8][6][18];
    if (ty < 4) {
        int ly = ly0 + ty;
        int ox = ox0 + tx;
        sm_inv[ty][tx] = (ly < p.strip_h && ox < p.wout) ? inv_sx[ly * p.wout + ox] : 0.0f;
    }

    int ic = ic0 + ty;
    bool valid_ic = (ic < p.cin);
    ulong c_base = ulong(ic) * ulong(p.hin) * ulong(p.win);
    int n_in_rows = n_rows + 2;
    for (int ky = 0; ky < n_in_rows; ++ky) {
        int iy = oy0 - 1 + ky;
        bool valid_y = valid_ic && (iy >= 0 && iy < p.hin);
        ulong r_base = c_base + ulong(iy) * ulong(p.win);
        int ix = ox0 - 1 + tx;
        sm_x[ty][ky][tx] = (valid_y && ix >= 0 && ix < p.win) ? x[r_base + ulong(ix)] : 0.0f;
        if (tx < 2) {
            int ix2 = ox0 + 15 + tx;
            sm_x[ty][ky][16 + tx] = (valid_y && ix2 >= 0 && ix2 < p.win) ? x[r_base + ulong(ix2)] : 0.0f;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    int k_base = ic0 * 9;
    int n_ch = min(8, p.cin - ic0);
    int k_valid = n_ch * 9;
    int k_end = (ic0 + 8 >= p.cin) ? p.k_pad : (k_base + k_valid);
    int k_span = k_end - k_base;
    int n_pix = min(16, p.wout - ox0);
    if (n_ch == 8 && (k_span & 3) == 0) {
        alignas(16) threadgroup int8_t sm_out[16][72];
        int dst_c = ty * 9;
        int lp = tid >> 3;
        int t8 = tid & 7;
        int k_span4 = k_span >> 2;
        for (int r = 0; r < n_rows; ++r) {
            float iv = sm_inv[r][tx];
            #pragma unroll
            for (int ky = 0; ky < 3; ++ky) {
                sm_out[tx][dst_c + ky * 3 + 0] = int8_t(clamp(rint(sm_x[ty][r + ky][tx + 0] * iv), -127.0f, 127.0f));
                sm_out[tx][dst_c + ky * 3 + 1] = int8_t(clamp(rint(sm_x[ty][r + ky][tx + 1] * iv), -127.0f, 127.0f));
                sm_out[tx][dst_c + ky * 3 + 2] = int8_t(clamp(rint(sm_x[ty][r + ky][tx + 2] * iv), -127.0f, 127.0f));
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (lp < n_pix) {
                int pix = (ly0 + r) * p.wout + ox0 + lp;
                device char4* dst4 = reinterpret_cast<device char4*>(xi8 + ulong(pix) * ulong(p.k_pad) + ulong(k_base));
                const threadgroup char4* src4 = reinterpret_cast<const threadgroup char4*>(sm_out[lp]);
                for (int c4 = t8; c4 < k_span4; c4 += 8) {
                    dst4[c4] = (c4 < 18) ? src4[c4] : char4(0);
                }
            }
            if (r + 1 < n_rows) threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        return;
    }
    int total = n_pix * k_span;
    for (int r = 0; r < n_rows; ++r) {
        for (int idx = tid; idx < total; idx += 128) {
            int lp = idx / k_span;
            int lk = idx - lp * k_span;
            int pix = (ly0 + r) * p.wout + ox0 + lp;
            int8_t qv = 0;
            if (lk < k_valid) {
                int lc = lk / 9;
                int rem = lk - lc * 9;
                int ky = rem / 3;
                int kx = rem - ky * 3;
                float v = sm_x[lc][r + ky][lp + kx];
                qv = int8_t(clamp(rint(v * sm_inv[r][lp]), -127.0f, 127.0f));
            }
            xi8[ulong(pix) * ulong(p.k_pad) + ulong(k_base + lk)] = qv;
        }
    }
}

kernel void mtl_rad_vae_strip_sx(
    const device float* amax_hw [[buffer(0)]],
    device float* sx [[buffer(1)]],
    device float* inv_sx [[buffer(2)]],
    constant RadVaeIm2ColI8Params& p [[buffer(3)]],
    uint gid [[thread_position_in_grid]])
{
    int total_pix = p.strip_h * p.wout;
    int pix = int(gid);
    if (pix >= total_pix) return;
    int ly = pix / p.wout;
    int ox = pix - ly * p.wout;
    int oy = p.y0 + ly;
    float mx = 0.0f;
    for (int ky = 0; ky < p.kh; ++ky) {
        int iy = oy * p.stride - p.pad + ky;
        if (iy < 0 || iy >= p.hin) continue;
        int row_off = iy * p.win;
        for (int kx = 0; kx < p.kw; ++kx) {
            int ix = ox * p.stride - p.pad + kx;
            if (ix >= 0 && ix < p.win) {
                mx = fmax(mx, amax_hw[row_off + ix]);
            }
        }
    }
    sx[pix] = mx * (1.0f / 127.0f);
    inv_sx[pix] = (mx > 1e-8f) ? (127.0f / mx) : 0.0f;
}

kernel void mtl_rad_vae_im2col_i8(
    const device float* x [[buffer(0)]],
    const device float* inv_sx [[buffer(1)]],
    device int8_t* xi8 [[buffer(2)]],
    constant RadVaeIm2ColI8Params& p [[buffer(3)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint2 ltid [[thread_position_in_threadgroup]])
{
    int p0 = int(tgid.x) * 16;
    int k0 = int(tgid.y) * 16;
    int total_pix = p.strip_h * p.wout;
    threadgroup float sm_inv[16];
    threadgroup int8_t sm[16][17];
    if (ltid.y == 0u) {
        int pix = p0 + int(ltid.x);
        sm_inv[ltid.x] = (pix < total_pix) ? inv_sx[pix] : 0.0f;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    int pix_r = p0 + int(ltid.x);
    int k_r = k0 + int(ltid.y);
    int8_t qv = 0;
    if (pix_r < total_pix && k_r < p.k_raw) {
        int ly = pix_r / p.wout;
        int ox = pix_r - ly * p.wout;
        int oy = p.y0 + ly;
        int ksz = p.kh * p.kw;
        int ic = k_r / ksz;
        int rem = k_r - ic * ksz;
        int ky = rem / p.kw;
        int kx = rem - ky * p.kw;
        int iy = oy * p.stride - p.pad + ky;
        int ix = ox * p.stride - p.pad + kx;
        if (iy >= 0 && iy < p.hin && ix >= 0 && ix < p.win) {
            float v = x[(ulong(ic) * ulong(p.hin) + ulong(iy)) * ulong(p.win) + ulong(ix)];
            qv = int8_t(clamp(rint(v * sm_inv[ltid.x]), -127.0f, 127.0f));
        }
    }
    sm[ltid.x][ltid.y] = qv;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    int pix_w = p0 + int(ltid.y);
    int k_w = k0 + int(ltid.x);
    if (pix_w < total_pix && k_w < p.k_pad) {
        xi8[ulong(pix_w) * ulong(p.k_pad) + ulong(k_w)] = sm[ltid.y][ltid.x];
    }
}

kernel void mtl_rad_vae_im2col_f16_coal(
    const device float* x [[buffer(0)]],
    device half* xh [[buffer(1)]],
    constant RadVaeIm2ColI8Params& p [[buffer(2)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint2 ltid [[thread_position_in_threadgroup]])
{
    int p0 = int(tgid.x) * 16;
    int k0 = int(tgid.y) * 16;
    int total_pix = p.strip_h * p.wout;
    threadgroup half sm[16][17];

    int pix_r = p0 + int(ltid.x);
    int k_r = k0 + int(ltid.y);
    half hv = half(0.0h);
    if (pix_r < total_pix && k_r < p.k_raw) {
        int ly = pix_r / p.wout;
        int ox = pix_r - ly * p.wout;
        int oy = p.y0 + ly;
        int ksz = p.kh * p.kw;
        int ic = k_r / ksz;
        int rem = k_r - ic * ksz;
        int ky = rem / p.kw;
        int kx = rem - ky * p.kw;
        int iy = oy * p.stride - p.pad + ky;
        int ix = ox * p.stride - p.pad + kx;
        if (iy >= 0 && iy < p.hin && ix >= 0 && ix < p.win) {
            hv = half(x[(ulong(ic) * ulong(p.hin) + ulong(iy)) * ulong(p.win) + ulong(ix)]);
        }
    }
    sm[ltid.x][ltid.y] = hv;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    int pix_w = p0 + int(ltid.y);
    int k_w = k0 + int(ltid.x);
    if (pix_w < total_pix && k_w < p.k_pad) {
        xh[ulong(pix_w) * ulong(p.k_pad) + ulong(k_w)] = sm[ltid.y][ltid.x];
    }
}

kernel void mtl_rad_vae_hwc_to_chw_bias_coal(
    const device float* y_hwc [[buffer(0)]],
    const device float* bias [[buffer(1)]],
    device float* y_chw [[buffer(2)]],
    constant RadVaeHwcChwCoalParams& p [[buffer(3)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint2 ltid [[thread_position_in_threadgroup]])
{
    int oc0 = int(tgid.x) * 16;
    int p0 = int(tgid.y) * 16;
    int total_pix = p.strip_h * p.wout;
    threadgroup float sm_b[16];
    threadgroup float sm[16][17];
    if (ltid.y == 0u) {
        int oc = oc0 + int(ltid.x);
        sm_b[ltid.x] = (p.has_bias != 0 && oc < p.cout) ? bias[oc] : 0.0f;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    int oc_r = oc0 + int(ltid.x);
    int pix_r = p0 + int(ltid.y);
    float v = 0.0f;
    if (oc_r < p.cout && pix_r < total_pix) {
        v = y_hwc[ulong(pix_r) * ulong(p.cout) + ulong(oc_r)] + sm_b[ltid.x];
    }
    sm[ltid.y][ltid.x] = v;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    int pix_w = p0 + int(ltid.x);
    int oc_w = oc0 + int(ltid.y);
    if (oc_w < p.cout && pix_w < total_pix) {
        int ly = pix_w / p.wout;
        int ox = pix_w - ly * p.wout;
        int oy = p.y0 + ly;
        y_chw[(ulong(oc_w) * ulong(p.hout) + ulong(oy)) * ulong(p.wout) + ulong(ox)] = sm[ltid.x][ltid.y];
    }
}

kernel void mtl_nax_gemm_i8_128x128_8sg(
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
    constexpr auto desc = matmul2d_descriptor(128, 128, 64, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroups<8>> op;
    auto acc = op.template get_destination_cooperative_tensor<nax_unqual_t<decltype(tA)>, nax_unqual_t<decltype(tB)>, int32_t>();
    for (ushort e = 0; e < acc.get_capacity(); ++e) acc[e] = 0;
    for (int k0 = 0; k0 < p.k; k0 += 64) {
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

kernel void mtl_nax_gemm_i8_128x128_8sg_k128(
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

struct RadVaeGemmChwParams { int cout; int k_pad; int spix; int hout; int wout; int y0; int has_bias; };

kernel void mtl_nax_gemm_i8_128x128_8sg_vae_chw(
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
    auto acc = op.template get_destination_cooperative_tensor<nax_unqual_t<decltype(tA)>, nax_unqual_t<decltype(tB)>, int32_t>();
    for (ushort e = 0; e < acc.get_capacity(); ++e) acc[e] = 0;
    for (int k0 = 0; k0 < p.k_pad; k0 += 64) {
        auto sA = tA.slice(k0, m0);
        auto sB = tB.slice(k0, n0);
        op.run(sA, sB, acc);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    ulong hw_tot = ulong(p.hout) * ulong(p.wout);
    ulong pix_base = ulong(p.y0) * ulong(p.wout);
    for (ushort e = 0; e < acc.get_capacity(); ++e) {
        if (!acc.is_valid_element(e)) continue;
        auto idx = acc.get_multidimensional_index(e);
        int ln = int(idx[0]);
        int lm = int(idx[1]);
        int gn = n0 + ln;
        int gm = m0 + lm;
        if (gm < p.spix && gn < p.cout) {
            y_chw[ulong(gn) * hw_tot + pix_base + ulong(gm)] = fma(float(acc[e]) * sm_sx[lm], sm_sw[ln], sm_b[ln]);
        }
    }
}

kernel void mtl_nax_gemm_i8_128x64_vae_chw(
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
    uint gx = uint((p.cout + 63) >> 6);
    uint gy = uint((p.spix + 127) >> 7);
    uint at = tgid.y * 16u + tgid.x;
    if (at >= gx * gy) return;
    uint2 tile = nax_f16_walk16(at, gx, gy);
    int n0 = int(tile.x) * 64;
    int m0 = int(tile.y) * 128;
    if (m0 >= p.spix || n0 >= p.cout) return;

    threadgroup float sm_sw[64];
    threadgroup float sm_b[64];
    threadgroup float sm_sx[128];
    if (tid < 64u) {
        int gn = n0 + int(tid);
        sm_sw[tid] = (gn < p.cout) ? sw[gn] : 0.0f;
        sm_b[tid] = (p.has_bias != 0 && gn < p.cout) ? bias[gn] : 0.0f;
    }
    if (tid < 128u) {
        int gm = m0 + int(tid);
        sm_sx[tid] = (gm < p.spix) ? sx[gm] : 0.0f;
    }

    int m_pad = (p.spix + 127) & ~127;
    int n_pad = (p.cout + 63) & ~63;
    tensor<device int8_t, dextents<int, 2>, tensor_inline> tA(X, dextents<int, 2>(p.k_pad, m_pad));
    tensor<device int8_t, dextents<int, 2>, tensor_inline> tB(W, dextents<int, 2>(p.k_pad, n_pad));
    constexpr auto desc = matmul2d_descriptor(128, 64, 64, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroups<4>> op;
    auto acc = op.template get_destination_cooperative_tensor<nax_unqual_t<decltype(tA)>, nax_unqual_t<decltype(tB)>, int32_t>();
    for (ushort e = 0; e < acc.get_capacity(); ++e) acc[e] = 0;
    for (int k0 = 0; k0 < p.k_pad; k0 += 64) {
        auto sA = tA.slice(k0, m0);
        auto sB = tB.slice(k0, n0);
        op.run(sA, sB, acc);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    ulong hw_tot = ulong(p.hout) * ulong(p.wout);
    ulong pix_base = ulong(p.y0) * ulong(p.wout);
    for (ushort e = 0; e < acc.get_capacity(); ++e) {
        if (!acc.is_valid_element(e)) continue;
        auto idx = acc.get_multidimensional_index(e);
        int ln = int(idx[0]);
        int lm = int(idx[1]);
        int gn = n0 + ln;
        int gm = m0 + lm;
        if (gm < p.spix && gn < p.cout) {
            y_chw[ulong(gn) * hw_tot + pix_base + ulong(gm)] = fma(float(acc[e]) * sm_sx[lm], sm_sw[ln], sm_b[ln]);
        }
    }
}

kernel void mtl_nax_gemm_i8_128x64_f16(
    device int8_t* W [[buffer(0)]],
    device int8_t* X [[buffer(1)]],
    device half* Y [[buffer(2)]],
    const device float* sw [[buffer(3)]],
    const device float* sx [[buffer(4)]],
    constant GemmParams& p [[buffer(5)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]])
{
    uint gx = uint((p.n + 63) >> 6);
    uint gy = uint((p.B + 127) >> 7);
    uint at = tgid.y * 16u + tgid.x;
    if (at >= gx * gy) return;
    uint2 tile = nax_f16_walk16(at, gx, gy);
    int n0 = int(tile.x) * 64;
    int m0 = int(tile.y) * 128;
    if (m0 >= p.B || n0 >= p.n) return;

    threadgroup float sm_sw[64];
    threadgroup float sm_sx[128];
    if (tid < 64u) {
        sm_sw[tid] = (n0 + int(tid) < p.n) ? sw[n0 + int(tid)] : 0.0f;
    }
    if (tid < 128u) {
        sm_sx[tid] = (m0 + int(tid) < p.B) ? sx[m0 + int(tid)] : 0.0f;
    }

    int m_pad = (p.B + 127) & ~127;
    int n_pad = (p.n + 63) & ~63;
    tensor<device int8_t, dextents<int, 2>, tensor_inline> tA(X, dextents<int, 2>(p.k, m_pad));
    tensor<device int8_t, dextents<int, 2>, tensor_inline> tB(W, dextents<int, 2>(p.k, n_pad));
    constexpr auto desc = matmul2d_descriptor(128, 64, 128, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroups<4>> op;
    auto acc = op.template get_destination_cooperative_tensor<nax_unqual_t<decltype(tA)>, nax_unqual_t<decltype(tB)>, int32_t>();
    for (ushort e = 0; e < acc.get_capacity(); ++e) acc[e] = 0;
    for (int k0 = 0; k0 < p.k; k0 += 128) {
        auto sA = tA.slice(k0, m0);
        auto sB = tB.slice(k0, n0);
        op.run(sA, sB, acc);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    threadgroup half sm_out[128 * 64];
    for (ushort e = 0; e < acc.get_capacity(); ++e) {
        if (!acc.is_valid_element(e)) continue;
        auto idx = acc.get_multidimensional_index(e);
        int ln = int(idx[0]);
        int lm = int(idx[1]);
        sm_out[lm * 64 + ln] = half(float(acc[e]) * sm_sx[lm] * sm_sw[ln]);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (m0 + 128 <= p.B && n0 + 64 <= p.n && (p.n & 7) == 0) {
        uint lane8 = tid & 7u;
        uint row0 = tid >> 3;
        for (uint r = row0; r < 128u; r += 16u) {
            *reinterpret_cast<device uint4*>(Y + ulong(m0 + int(r)) * ulong(p.n) + ulong(n0 + int(lane8) * 8)) =
                *reinterpret_cast<threadgroup uint4*>(sm_out + r * 64u + lane8 * 8u);
        }
    } else {
        int m_lim = min(128, p.B - m0);
        int n_lim = min(64, p.n - n0);
        for (int idx = int(tid); idx < m_lim * n_lim; idx += 128) {
            int lm = idx / n_lim;
            int ln = idx % n_lim;
            Y[ulong(m0 + lm) * ulong(p.n) + ulong(n0 + ln)] = sm_out[lm * 64 + ln];
        }
    }
}

struct RadFluxModI8Params { int dim; int seq_len; int row_off; float eps; };

kernel void mtl_rad_flux_adaln_mod_to_i8(
    const device float* x [[buffer(0)]],
    const device float* mod_vec [[buffer(1)]],
    device int8_t* dst_i8 [[buffer(2)]],
    device float* sx [[buffer(3)]],
    constant RadFluxModI8Params& p [[buffer(4)]],
    uint gid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    int row = int(gid);
    if (row >= p.seq_len) return;
    int d4 = p.dim >> 2;
    bool is_m2 = (p.eps < 0.0f);
    bool no_norm = (p.eps == 0.0f);
    const device float4* x4 = reinterpret_cast<const device float4*>(x + ulong(row) * ulong(p.dim));
    const device float4* sh4 = is_m2 ? nullptr : reinterpret_cast<const device float4*>(mod_vec);
    const device float4* sc4 = reinterpret_cast<const device float4*>(is_m2 ? mod_vec : (mod_vec + p.dim));
    device char4* d4_out = reinterpret_cast<device char4*>(dst_i8 + ulong(p.row_off + row) * ulong(p.dim));
    float4 cache[6];
    int n_iter = (d4 + 255) >> 8;
    threadgroup float sm1[8];
    threadgroup float sm2[8];
    float4 mn4(0.0f);
    float4 iv4(1.0f);
    if (!no_norm) {
        float s = 0.0f;
        float sq = 0.0f;
        if (n_iter <= 6) {
            for (int it = 0; it < n_iter; ++it) {
                int i = it * 256 + int(tid);
                if (i < d4) { float4 v = x4[i]; cache[it] = v; s += (v.x + v.y) + (v.z + v.w); sq += dot(v, v); }
            }
        } else {
            for (int i = int(tid); i < d4; i += 256) { float4 v = x4[i]; s += (v.x + v.y) + (v.z + v.w); sq += dot(v, v); }
        }
        s = simd_sum(s); sq = simd_sum(sq);
        if (lane == 0u) { sm1[sg] = s; sm2[sg] = sq; }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid == 0u) {
            float t1 = (sm1[0] + sm1[1]) + (sm1[2] + sm1[3]) + (sm1[4] + sm1[5]) + (sm1[6] + sm1[7]);
            float t2 = (sm2[0] + sm2[1]) + (sm2[2] + sm2[3]) + (sm2[4] + sm2[5]) + (sm2[6] + sm2[7]);
            float mn = t1 / float(p.dim);
            sm1[0] = mn;
            sm2[0] = rsqrt(fmax(0.0f, t2 / float(p.dim) - mn * mn) + fabs(p.eps));
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        mn4 = float4(sm1[0]); iv4 = float4(sm2[0]);
    }
    float mx = 0.0f;
    if (n_iter <= 6) {
        for (int it = 0; it < n_iter; ++it) {
            int i = it * 256 + int(tid);
            if (i < d4) {
                float4 nh = no_norm ? x4[i] : ((cache[it] - mn4) * iv4);
                float4 yv = is_m2 ? (nh * (float4(1.0f) + sc4[i])) : fma(nh, float4(1.0f) + sc4[i], sh4[i]);
                cache[it] = yv;
                float4 av = fabs(yv);
                mx = fmax(mx, fmax(fmax(av.x, av.y), fmax(av.z, av.w)));
            }
        }
    } else {
        for (int i = int(tid); i < d4; i += 256) {
            float4 nh = no_norm ? x4[i] : ((x4[i] - mn4) * iv4);
            float4 yv = is_m2 ? (nh * (float4(1.0f) + sc4[i])) : fma(nh, float4(1.0f) + sc4[i], sh4[i]);
            float4 av = fabs(yv);
            mx = fmax(mx, fmax(fmax(av.x, av.y), fmax(av.z, av.w)));
        }
    }
    mx = simd_max(mx);
    if (lane == 0u) sm1[sg] = mx;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
        float gm = fmax(fmax(fmax(sm1[0], sm1[1]), fmax(sm1[2], sm1[3])), fmax(fmax(sm1[4], sm1[5]), fmax(sm1[6], sm1[7])));
        sx[p.row_off + row] = gm * (1.0f / 127.0f);
        sm2[0] = (gm > 1e-8f) ? (127.0f / gm) : 0.0f;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float inv_q = sm2[0];
    if (n_iter <= 6) {
        for (int it = 0; it < n_iter; ++it) {
            int i = it * 256 + int(tid);
            if (i < d4) d4_out[i] = char4(clamp(rint(cache[it] * inv_q), -127.0f, 127.0f));
        }
    } else {
        for (int i = int(tid); i < d4; i += 256) {
            float4 nh = no_norm ? x4[i] : ((x4[i] - mn4) * iv4);
            float4 yv = fma(nh, float4(1.0f) + sc4[i], sh4[i]);
            d4_out[i] = char4(clamp(rint(yv * inv_q), -127.0f, 127.0f));
        }
    }
}

kernel void mtl_nax_gemm_i8_128x128_8sg_k128_vae_chw(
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
    auto acc = op.template get_destination_cooperative_tensor<nax_unqual_t<decltype(tA)>, nax_unqual_t<decltype(tB)>, int32_t>();
    for (ushort e = 0; e < acc.get_capacity(); ++e) acc[e] = 0;
    for (int k0 = 0; k0 < p.k_pad; k0 += 128) {
        auto sA = tA.slice(k0, m0);
        auto sB = tB.slice(k0, n0);
        op.run(sA, sB, acc);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    ulong hw_tot = ulong(p.hout) * ulong(p.wout);
    ulong pix_base = ulong(p.y0) * ulong(p.wout);
    for (ushort e = 0; e < acc.get_capacity(); ++e) {
        if (!acc.is_valid_element(e)) continue;
        auto idx = acc.get_multidimensional_index(e);
        int ln = int(idx[0]);
        int lm = int(idx[1]);
        int gn = n0 + ln;
        int gm = m0 + lm;
        if (gm < p.spix && gn < p.cout) {
            y_chw[ulong(gn) * hw_tot + pix_base + ulong(gm)] = fma(float(acc[e]) * sm_sx[lm], sm_sw[ln], sm_b[ln]);
        }
    }
}

kernel void mtl_rad_flux_swiglu_f16_to_i8(
    const device half* x [[buffer(0)]],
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
    ulong src_base = ulong(m) * ulong(p.k * 2);
    const device half4* g4 = reinterpret_cast<const device half4*>(x + src_base);
    const device half4* u4 = reinterpret_cast<const device half4*>(x + src_base + ulong(p.k));
    device char4* d4 = reinterpret_cast<device char4*>(dst + ulong(m) * ulong(p.k));
    float4 cache[14];
    int n_iter = (k4 + 255) >> 8;
    float mx = 0.0f;
    if (n_iter <= 14) {
        for (int it = 0; it < n_iter; ++it) {
            int j = it * 256 + int(tid);
            if (j < k4) {
                float4 g = float4(g4[j]);
                float4 act = (g / (float4(1.0f) + exp(-g))) * float4(u4[j]);
                cache[it] = act;
                float4 av = fabs(act);
                mx = fmax(mx, fmax(fmax(av.x, av.y), fmax(av.z, av.w)));
            }
        }
    } else {
        for (int j = int(tid); j < k4; j += 256) {
            float4 g = float4(g4[j]);
            float4 act = (g / (float4(1.0f) + exp(-g))) * float4(u4[j]);
            float4 av = fabs(act);
            mx = fmax(mx, fmax(fmax(av.x, av.y), fmax(av.z, av.w)));
        }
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
    if (n_iter <= 14) {
        for (int it = 0; it < n_iter; ++it) {
            int j = it * 256 + int(tid);
            if (j < k4) d4[j] = char4(clamp(rint(cache[it] * inv), -127.0f, 127.0f));
        }
    } else {
        for (int j = int(tid); j < k4; j += 256) {
            float4 g = float4(g4[j]);
            float4 act = (g / (float4(1.0f) + exp(-g))) * float4(u4[j]);
            d4[j] = char4(clamp(rint(act * inv), -127.0f, 127.0f));
        }
    }
}
