struct RadLlmGqaPreNaxParams {
    int pos0; int B; int n_head; int n_head_kv; int dh; int max_ctx; int swa_window; float softcap; int use_mask;
};

union LlmNaxSP {
    float s[32 * 32];
    half p[32 * 32];
};

kernel void mtl_nax_llm_gqa_prefill(
    device const float* q [[buffer(0)]],
    device const half* kc [[buffer(1)]],
    device const half* vc [[buffer(2)]],
    device const int* attn_mask [[buffer(3)]],
    device float* out [[buffer(4)]],
    constant RadLlmGqaPreNaxParams& p [[buffer(5)]],
    uint2 gid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    int h = int(gid.x);
    int q0 = int(gid.y) * 32;
    if (h >= p.n_head || q0 >= p.B) return;
    int kh = h * p.n_head_kv / p.n_head;
    int dh = p.dh;
    float scale = rsqrt(float(dh));
    int stride_q = p.n_head * dh;
    int stride_kv = p.n_head_kv * dh;

    threadgroup half sm_q[32 * 128];
    threadgroup half sm_k[32 * 128];
    threadgroup half sm_v[32 * 128];
    threadgroup LlmNaxSP sm_sp;
    threadgroup float sm_m[32];
    threadgroup float sm_l[32];
    threadgroup float sm_eo[32];
    threadgroup int sm_any[4];

    for (int idx4 = int(tid); idx4 < 32 * 32; idx4 += 128) {
        int r = idx4 >> 5;
        int d4 = idx4 & 31;
        int gt = q0 + r;
        threadgroup half4* dst = reinterpret_cast<threadgroup half4*>(sm_q + r * 128 + d4 * 4);
        if (gt < p.B) {
            float4 fv = *reinterpret_cast<const device float4*>(q + ulong(gt) * ulong(stride_q) + ulong(h * dh + d4 * 4));
            *dst = half4(fv);
        } else {
            *dst = half4(0.0h);
        }
    }
    if (tid < 32u) {
        sm_m[tid] = -1e30f;
        sm_l[tid] = 0.0f;
        sm_eo[tid] = 1.0f;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    int max_q_pos = p.pos0 + min(q0 + 31, p.B - 1);
    int min_q_pos = p.pos0 + q0;
    int k_start = 0;
    if (p.swa_window > 0 && min_q_pos + 1 > p.swa_window) {
        k_start = (min_q_pos + 1 - p.swa_window) & ~31;
    }
    int k_end = max_q_pos + 1;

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

    int rbase = int(sg) * 8;
    for (int k0 = k_start; k0 < k_end; k0 += 32) {
        int klim = min(32, k_end - k0);
        for (int idx4 = int(tid); idx4 < 32 * 32; idx4 += 128) {
            int r = idx4 >> 5;
            int d4 = idx4 & 31;
            threadgroup half4* dk = reinterpret_cast<threadgroup half4*>(sm_k + r * 128 + d4 * 4);
            threadgroup half4* dv = reinterpret_cast<threadgroup half4*>(sm_v + r * 128 + d4 * 4);
            if (r < klim) {
                ulong off = ulong(k0 + r) * ulong(stride_kv) + ulong(kh * dh + d4 * 4);
                *dk = *reinterpret_cast<const device half4*>(kc + off);
                *dv = *reinterpret_cast<const device half4*>(vc + off);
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
                sc = sm_sp.s[row * 32 + int(lane)] * scale;
                if (p.softcap > 0.0f) {
                    sc = p.softcap * tanh(sc / p.softcap);
                }
            }
            float mt = simd_max(sc);
            float m_old = sm_m[row];
            float m_new = fmax(m_old, mt);
            float eo = (m_old > -1e29f) ? ((m_new > m_old) ? exp(m_old - m_new) : 1.0f) : 0.0f;
            if (eo != 1.0f) local_rescale = true;
            float pv = (valid && m_new > -1e29f) ? exp(sc - m_new) : 0.0f;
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
        for (int r = 0; r < 8; ++r) {
            sm_sp.p[(rbase + r) * 32 + int(lane)] = p_reg[r];
        }
        if ((sm_any[0] | sm_any[1] | sm_any[2] | sm_any[3]) != 0) {
            for (ushort e = 0; e < acc_o.get_capacity(); ++e) {
                if (!acc_o.is_valid_element(e)) continue;
                acc_o[e] *= sm_eo[int(acc_o.get_multidimensional_index(e)[1])];
            }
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
        if (gt < p.B && d < dh) {
            float inv_l = sm_l[r] > 0.0f ? (1.0f / sm_l[r]) : 0.0f;
            out[ulong(gt) * ulong(stride_q) + ulong(h * dh + d)] = float(acc_o[e]) * inv_l;
        }
    }
}
