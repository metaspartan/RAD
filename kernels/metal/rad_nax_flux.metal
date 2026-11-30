struct RadFluxAttnNaxParams { int seq_len; int n_head; int dh; };

union FluxNaxSP {
    float s[32 * 32];
    half p[32 * 32];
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
