struct RadLlmGqaPreNaxParams {
    int pos0; int B; int n_head; int n_head_kv; int dh; int max_ctx; int swa_window; float softcap; int use_mask;
};

struct LlmNaxTail32 {
    half kv[32 * 128];
    float s[32 * 32];
};

union LlmNaxSP {
    LlmNaxTail32 tail;
    float s64[32 * 64];
    half p64[32 * 64];
};

kernel void mtl_nax_llm_gqa_prefill(
    device const float* q [[buffer(0)]],
    device half* kc [[buffer(1)]],
    device half* vc [[buffer(2)]],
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
    constexpr float kLog2E = 1.4426950408889634f;
    float scale_l2 = scale * kLog2E;
    int stride_q = p.n_head * dh;
    int stride_kv = p.n_head_kv * dh;

    threadgroup half sm_q[32 * 128];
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
            float4 fv = clamp(*reinterpret_cast<const device float4*>(q + ulong(gt) * ulong(stride_q) + ulong(h * dh + d4 * 4)), -65500.0f, 65500.0f);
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

    int nt = min(32, p.B - q0);
    int max_q_pos = p.pos0 + min(q0 + 31, p.B - 1);
    int min_q_pos = p.pos0 + q0;
    int k_start = 0;
    if (p.swa_window > 0 && min_q_pos + 1 > p.swa_window) {
        k_start = (min_q_pos + 1 - p.swa_window) & ~31;
    }
    int k_end = max_q_pos + 1;

    tensor<threadgroup half, dextents<int, 2>, tensor_inline> tQ(sm_q, dextents<int, 2>(128, 32));
    tensor<threadgroup half, dextents<int, 2>, tensor_inline> tKV(sm_sp.tail.kv, dextents<int, 2>(128, 32));
    tensor<threadgroup float, dextents<int, 2>, tensor_inline> tS32(sm_sp.tail.s, dextents<int, 2>(32, 32));
    tensor<threadgroup half, dextents<int, 2>, tensor_inline> tP32(reinterpret_cast<threadgroup half*>(sm_sp.tail.s), dextents<int, 2>(32, 32));
    tensor<threadgroup float, dextents<int, 2>, tensor_inline> tS64(sm_sp.s64, dextents<int, 2>(64, 32));
    tensor<threadgroup half, dextents<int, 2>, tensor_inline> tP64(sm_sp.p64, dextents<int, 2>(64, 32));

    constexpr auto desc_qk64 = matmul2d_descriptor(32, 64, 128, false, true, false, matmul2d_descriptor::mode::multiply);
    constexpr auto desc_pv64 = matmul2d_descriptor(32, 128, 64, false, false, false, matmul2d_descriptor::mode::multiply_accumulate);
    constexpr auto desc_qk = matmul2d_descriptor(32, 32, 128, false, true, false, matmul2d_descriptor::mode::multiply);
    constexpr auto desc_pv = matmul2d_descriptor(32, 128, 32, false, false, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc_qk64, execution_simdgroups<4>> op_qk64;
    matmul2d<desc_pv64, execution_simdgroups<4>> op_pv64;
    matmul2d<desc_qk, execution_simdgroups<4>> op_qk;
    matmul2d<desc_pv, execution_simdgroups<4>> op_pv;

    auto acc_o = op_pv.template get_destination_cooperative_tensor<nax_unqual_t<decltype(tP32)>, nax_unqual_t<decltype(tKV)>, float>();
    for (ushort e = 0; e < acc_o.get_capacity(); ++e) acc_o[e] = 0.0f;

    int rbase = int(sg) * 8;
    int k0 = k_start;
    while (k0 < k_end) {
        int rem = k_end - k0;
        if (rem >= 64) {
            ulong kv_base = ulong(k0) * ulong(stride_kv) + ulong(kh * dh);
            tensor<device half, dextents<int, 2>, tensor_inline> dK(kc + kv_base, dextents<int, 2>(128, 64), array<int, 2>{1, stride_kv});
            auto acc_s = op_qk64.template get_destination_cooperative_tensor<nax_unqual_t<decltype(tQ)>, nax_unqual_t<decltype(dK)>, float>();
            op_qk64.run(tQ, dK, acc_s);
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
                for (ushort e = 0; e < acc_o.get_capacity(); ++e) {
                    if (!acc_o.is_valid_element(e)) continue;
                    acc_o[e] *= sm_eo[int(acc_o.get_multidimensional_index(e)[1])];
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            tensor<device half, dextents<int, 2>, tensor_inline> dV(vc + kv_base, dextents<int, 2>(128, 64), array<int, 2>{1, stride_kv});
            op_pv64.run(tP64, dV, acc_o);
            threadgroup_barrier(mem_flags::mem_threadgroup);
            k0 += 64;
        } else {
            int klim = min(32, rem);
            for (int idx4 = int(tid); idx4 < 32 * 32; idx4 += 128) {
                int r = idx4 >> 5;
                int d4 = idx4 & 31;
                threadgroup half4* dk = reinterpret_cast<threadgroup half4*>(sm_sp.tail.kv + r * 128 + d4 * 4);
                if (r < klim) {
                    ulong off = ulong(k0 + r) * ulong(stride_kv) + ulong(kh * dh + d4 * 4);
                    *dk = *reinterpret_cast<const device half4*>(kc + off);
                } else {
                    *dk = half4(0.0h);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            auto acc_s = op_qk.template get_destination_cooperative_tensor<nax_unqual_t<decltype(tQ)>, nax_unqual_t<decltype(tKV)>, float>();
            op_qk.run(tQ, tKV, acc_s);
            acc_s.store(tS32);
            threadgroup_barrier(mem_flags::mem_threadgroup);

            half p_reg[8];
            bool local_rescale = false;
            int ks = k0 + int(lane);
            bool k_mask_ok = (int(lane) < klim);
            if (k_mask_ok && p.use_mask != 0) {
                int m_idx = ks - p.pos0;
                if (m_idx >= 0 && m_idx < p.B && attn_mask[m_idx] == 0) k_mask_ok = false;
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
            for (int r = 0; r < 8; ++r) {
                sm_p32[(rbase + r) * 32 + int(lane)] = p_reg[r];
            }
            for (int idx4 = int(tid); idx4 < 32 * 32; idx4 += 128) {
                int r = idx4 >> 5;
                int d4 = idx4 & 31;
                threadgroup half4* dv = reinterpret_cast<threadgroup half4*>(sm_sp.tail.kv + r * 128 + d4 * 4);
                if (r < klim) {
                    ulong off = ulong(k0 + r) * ulong(stride_kv) + ulong(kh * dh + d4 * 4);
                    *dv = *reinterpret_cast<const device half4*>(vc + off);
                } else {
                    *dv = half4(0.0h);
                }
            }
            if ((sm_any[0] | sm_any[1] | sm_any[2] | sm_any[3]) != 0) {
                for (ushort e = 0; e < acc_o.get_capacity(); ++e) {
                    if (!acc_o.is_valid_element(e)) continue;
                    acc_o[e] *= sm_eo[int(acc_o.get_multidimensional_index(e)[1])];
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            op_pv.run(tP32, tKV, acc_o);
            threadgroup_barrier(mem_flags::mem_threadgroup);
            k0 += 32;
        }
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

union NaxAttnPrefillScratch {
    float s128[32 * 128];
    half p128[32 * 128];
    struct {
        half kv[32 * 128];
        union {
            float s32[32 * 32];
            half p32[32 * 32];
        } sp;
    } fb;
};

kernel void mtl_nax_attn_prefill_32x64(
    const device float* Q [[buffer(0)]],
    const device float* R [[buffer(1)]],
    const device float* sinks [[buffer(2)]],
    const device float* rel_bias [[buffer(3)]],
    const device uchar* k_cache [[buffer(4)]],
    const device uchar* v_cache [[buffer(5)]],
    const device half* k_scale [[buffer(6)]],
    const device half* v_scale [[buffer(7)]],
    const device float* gate [[buffer(8)]],
    const device int* d_pos0 [[buffer(9)]],
    const device int* d_seq_ids [[buffer(10)]],
    device uchar* out_buf [[buffer(11)]],
    constant AttnUniParams& p [[buffer(12)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    ushort lane [[thread_index_in_simdgroup]],
    ushort sg [[simdgroup_index_in_threadgroup]])
{
    int h = int(tgid.x);
    int k_len = (p.is_multi > 0) ? p.is_multi : p.B;
    int k_off = int(tgid.y) * 32;
    int u = (p.is_multi > 0) ? int(tgid.z) : 0;
    if (h >= p.n_head || k_off >= k_len) return;
    int nt = min(32, k_len - k_off);
    int bt0 = u * k_len + k_off;
    int kv_h = h / (p.n_head / p.n_head_kv);
    int q_dim = p.n_head * 128;
    int r_dim = p.n_head * p.d_rel;
    constexpr float kLog2E = 1.44269504f;
    float q_scale = rsqrt(128.0f) * kLog2E;

    int seq = (p.is_multi > 0) ? d_seq_ids[bt0] : 0;
    int p0 = (p.is_multi > 0) ? d_pos0[bt0] : ((*d_pos0) + k_off);
    int p_last = p0 + nt - 1;
    int t_start = p.is_swa ? max(0, p0 - p.swa_window + 1) : 0;
    int t_end = p_last + 1;
    ulong head_slot_base = (ulong(seq) * ulong(p.n_head_kv) + ulong(kv_h)) * ulong(p.max_ctx);

    alignas(16) threadgroup half q_tg[32 * 128];
    alignas(16) threadgroup NaxAttnPrefillScratch sm_sc;
    threadgroup float sm_m[32];
    threadgroup float sm_l[32];
    threadgroup float sm_eo[32];
    threadgroup float sm_sk[32];
    threadgroup half sm_r[32 * 16];
    threadgroup int sm_any[4];

    for (int idx4 = int(tid); idx4 < 32 * 32; idx4 += 128) {
        int qr = idx4 >> 5;
        int c4 = idx4 & 31;
        threadgroup half4* dst = reinterpret_cast<threadgroup half4*>(q_tg + qr * 128 + c4 * 4);
        if (qr < nt) {
            float4 qv = reinterpret_cast<const device float4*>(Q + ulong(bt0 + qr) * ulong(q_dim) + ulong(h) * 128ul)[c4] * q_scale;
            *dst = half4(qv);
        } else {
            *dst = half4(0.0h);
        }
    }
    if (tid < 32u) {
        sm_m[tid] = 0.0f;
        sm_l[tid] = 1.0f;
        sm_eo[tid] = 1.0f;
        sm_sk[tid] = (int(tid) < nt) ? (sinks[ulong(bt0 + int(tid)) * ulong(p.n_head) + ulong(h)] * kLog2E) : 0.0f;
    }
    if (p.d_rel == 16) {
        for (int idx4 = int(tid); idx4 < 32 * 4; idx4 += 128) {
            int r = idx4 >> 2;
            int c4 = idx4 & 3;
            threadgroup half4* dst = reinterpret_cast<threadgroup half4*>(sm_r + r * 16 + c4 * 4);
            if (r < nt) {
                const device float4* src = reinterpret_cast<const device float4*>(R + ulong(bt0 + r) * ulong(r_dim) + ulong(h) * 16ul);
                *dst = half4(src[c4] * kLog2E);
            } else {
                *dst = half4(0.0h);
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    device half* kh_raw = const_cast<device half*>(reinterpret_cast<const device half*>(k_cache)) + head_slot_base * 128ul;
    device half* vh_raw = const_cast<device half*>(reinterpret_cast<const device half*>(v_cache)) + head_slot_base * 128ul;
    const device char4* kc4 = reinterpret_cast<const device char4*>(k_cache) + head_slot_base * 32ul;
    const device char4* vc4 = reinterpret_cast<const device char4*>(v_cache) + head_slot_base * 32ul;
    const device half4* kh4 = reinterpret_cast<const device half4*>(kh_raw);
    const device half4* vh4 = reinterpret_cast<const device half4*>(vh_raw);
    const device half* ks_base = k_scale + head_slot_base;
    const device half* vs_base = v_scale + head_slot_base;

    tensor<threadgroup half, dextents<int, 2>, tensor_inline> tQ(q_tg, dextents<int, 2>(128, 32));
    tensor<threadgroup half, dextents<int, 2>, tensor_inline> tKV(sm_sc.fb.kv, dextents<int, 2>(128, 32));
    tensor<device half, dextents<int, 2>, tensor_inline> tKc(kh_raw, dextents<int, 2>(128, p.max_ctx));
    tensor<device half, dextents<int, 2>, tensor_inline> tVc(vh_raw, dextents<int, 2>(128, p.max_ctx));
    tensor<threadgroup float, dextents<int, 2>, tensor_inline> tS128(sm_sc.s128, dextents<int, 2>(128, 32));
    tensor<threadgroup half, dextents<int, 2>, tensor_inline> tP128(sm_sc.p128, dextents<int, 2>(128, 32));
    tensor<threadgroup float, dextents<int, 2>, tensor_inline> tS64(sm_sc.s128, dextents<int, 2>(64, 32));
    tensor<threadgroup half, dextents<int, 2>, tensor_inline> tP64(sm_sc.p128, dextents<int, 2>(64, 32));
    tensor<threadgroup float, dextents<int, 2>, tensor_inline> tS32(sm_sc.fb.sp.s32, dextents<int, 2>(32, 32));
    tensor<threadgroup half, dextents<int, 2>, tensor_inline> tP32(sm_sc.fb.sp.p32, dextents<int, 2>(32, 32));

    constexpr auto desc_qk128 = matmul2d_descriptor(32, 128, 128, false, true, false, matmul2d_descriptor::mode::multiply);
    constexpr auto desc_pv128 = matmul2d_descriptor(32, 128, 128, false, false, false, matmul2d_descriptor::mode::multiply_accumulate);
    constexpr auto desc_qk64 = matmul2d_descriptor(32, 64, 128, false, true, false, matmul2d_descriptor::mode::multiply);
    constexpr auto desc_pv64 = matmul2d_descriptor(32, 128, 64, false, false, false, matmul2d_descriptor::mode::multiply_accumulate);
    constexpr auto desc_qk32 = matmul2d_descriptor(32, 32, 128, false, true, false, matmul2d_descriptor::mode::multiply);
    constexpr auto desc_pv32 = matmul2d_descriptor(32, 128, 32, false, false, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc_qk128, execution_simdgroups<4>> op_qk128;
    matmul2d<desc_pv128, execution_simdgroups<4>> op_pv128;
    matmul2d<desc_qk64, execution_simdgroups<4>> op_qk64;
    matmul2d<desc_pv64, execution_simdgroups<4>> op_pv64;
    matmul2d<desc_qk32, execution_simdgroups<4>> op_qk32;
    matmul2d<desc_pv32, execution_simdgroups<4>> op_pv32;

    auto running = op_pv128.template get_destination_cooperative_tensor<nax_unqual_t<decltype(tP128)>, nax_unqual_t<decltype(tVc)>, float>();
    for (ushort e = 0; e < running.get_capacity(); ++e) {
        if (running.is_valid_element(e)) running[e] = 0.0f;
    }

    int rbase = int(sg) * 8;
    int t0 = t_start;
    while (t0 < t_end) {
        int rem = t_end - t0;
        int slot0 = p.is_swa ? (t0 % p.max_ctx) : t0;
        bool direct128 = (!p.is_q8kv) && (rem >= 128) && (!p.is_swa || slot0 + 128 <= p.max_ctx);
        if (direct128) {
            auto acc_s = op_qk128.template get_destination_cooperative_tensor<nax_unqual_t<decltype(tQ)>, nax_unqual_t<decltype(tKc)>, float>();
            auto sKc = tKc.slice(0, slot0);
            op_qk128.run(tQ, sKc, acc_s);
            acc_s.store(tS128);
            threadgroup_barrier(mem_flags::mem_threadgroup);

            half p_reg0[8], p_reg1[8], p_reg2[8], p_reg3[8];
            bool local_rescale = false;
            int c0 = int(lane);
            int c1 = c0 + 32;
            int c2 = c0 + 64;
            int c3 = c0 + 96;
            bool no_rel = (p0 - (t0 + 127) >= p.rel_extent);
            bool full_valid = (nt == 32 && t0 + 127 <= p0 && (!p.is_swa || (p_last - t0) < p.swa_window));
            if (full_valid && no_rel) {
                for (int r = 0; r < 8; ++r) {
                    int row = rbase + r;
                    float sk = sm_sk[row];
                    float sc0 = sm_sc.s128[row * 128 + c0] - sk;
                    float sc1 = sm_sc.s128[row * 128 + c1] - sk;
                    float sc2 = sm_sc.s128[row * 128 + c2] - sk;
                    float sc3 = sm_sc.s128[row * 128 + c3] - sk;
                    float mt = simd_max(fmax(fmax(sc0, sc1), fmax(sc2, sc3)));
                    float m_old = sm_m[row];
                    float m_new = fmax(m_old, mt);
                    float eo = (m_new > m_old) ? exp2(m_old - m_new) : 1.0f;
                    if (eo != 1.0f) local_rescale = true;
                    float pv0 = exp2(sc0 - m_new);
                    float pv1 = exp2(sc1 - m_new);
                    float pv2 = exp2(sc2 - m_new);
                    float pv3 = exp2(sc3 - m_new);
                    float lsum = simd_sum((pv0 + pv1) + (pv2 + pv3));
                    p_reg0[r] = half(pv0);
                    p_reg1[r] = half(pv1);
                    p_reg2[r] = half(pv2);
                    p_reg3[r] = half(pv3);
                    if (lane == 0u) {
                        sm_eo[row] = eo;
                        sm_m[row] = m_new;
                        sm_l[row] = sm_l[row] * eo + lsum;
                    }
                }
            } else {
                for (int r = 0; r < 8; ++r) {
                    int row = rbase + r;
                    int q_pos = p0 + row;
                    float sk = sm_sk[row];
                    const threadgroup half4* rh = reinterpret_cast<const threadgroup half4*>(sm_r + row * 16);
                    float4 rh0 = float4(rh[0]), rh1 = float4(rh[1]), rh2 = float4(rh[2]), rh3 = float4(rh[3]);
                    float scv[4] = {-1e30f, -1e30f, -1e30f, -1e30f};
                    bool vv[4];
                    #pragma unroll
                    for (int k = 0; k < 4; ++k) {
                        int cc = c0 + k * 32;
                        int dd = q_pos - (t0 + cc);
                        bool ok = (row < nt && dd >= 0 && (!p.is_swa || dd < p.swa_window));
                        vv[k] = ok;
                        if (ok) {
                            float rb = 0.0f;
                            if (!no_rel && dd < p.rel_extent && p.d_rel == 16) {
                                const device float4* rb4 = reinterpret_cast<const device float4*>(rel_bias + ulong(dd) * 16ul);
                                rb = dot(rh0, rb4[0]) + dot(rh1, rb4[1]) + dot(rh2, rb4[2]) + dot(rh3, rb4[3]);
                            }
                            scv[k] = sm_sc.s128[row * 128 + cc] + rb - sk;
                        }
                    }
                    float mt = simd_max(fmax(fmax(scv[0], scv[1]), fmax(scv[2], scv[3])));
                    float m_old = sm_m[row];
                    float m_new = fmax(m_old, mt);
                    float eo = (m_new > m_old) ? exp2(m_old - m_new) : 1.0f;
                    if (eo != 1.0f) local_rescale = true;
                    float pv0 = vv[0] ? exp2(scv[0] - m_new) : 0.0f;
                    float pv1 = vv[1] ? exp2(scv[1] - m_new) : 0.0f;
                    float pv2 = vv[2] ? exp2(scv[2] - m_new) : 0.0f;
                    float pv3 = vv[3] ? exp2(scv[3] - m_new) : 0.0f;
                    float lsum = simd_sum((pv0 + pv1) + (pv2 + pv3));
                    p_reg0[r] = half(pv0);
                    p_reg1[r] = half(pv1);
                    p_reg2[r] = half(pv2);
                    p_reg3[r] = half(pv3);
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
                sm_sc.p128[(rbase + r) * 128 + c0] = p_reg0[r];
                sm_sc.p128[(rbase + r) * 128 + c1] = p_reg1[r];
                sm_sc.p128[(rbase + r) * 128 + c2] = p_reg2[r];
                sm_sc.p128[(rbase + r) * 128 + c3] = p_reg3[r];
            }
            if ((sm_any[0] | sm_any[1] | sm_any[2] | sm_any[3]) != 0) {
                for (ushort e = 0; e < running.get_capacity(); ++e) {
                    if (!running.is_valid_element(e)) continue;
                    running[e] *= sm_eo[int(running.get_multidimensional_index(e)[1])];
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            auto sVc = tVc.slice(0, slot0);
            op_pv128.run(tP128, sVc, running);
            threadgroup_barrier(mem_flags::mem_threadgroup);
            t0 += 128;
            continue;
        }
        bool direct64 = (!p.is_q8kv) && (rem >= 64) && (!p.is_swa || slot0 + 64 <= p.max_ctx);
        if (direct64) {
            auto acc_s = op_qk64.template get_destination_cooperative_tensor<nax_unqual_t<decltype(tQ)>, nax_unqual_t<decltype(tKc)>, float>();
            auto sKc = tKc.slice(0, slot0);
            op_qk64.run(tQ, sKc, acc_s);
            acc_s.store(tS64);
            threadgroup_barrier(mem_flags::mem_threadgroup);

            half p_reg0[8], p_reg1[8];
            bool local_rescale = false;
            int c0 = int(lane);
            int c1 = c0 + 32;
            bool no_rel = (p0 - (t0 + 63) >= p.rel_extent);
            bool full_valid = (nt == 32 && t0 + 63 <= p0 && (!p.is_swa || (p_last - t0) < p.swa_window));
            if (full_valid && no_rel) {
                for (int r = 0; r < 8; ++r) {
                    int row = rbase + r;
                    float sk = sm_sk[row];
                    float sc0 = sm_sc.s128[row * 64 + c0] - sk;
                    float sc1 = sm_sc.s128[row * 64 + c1] - sk;
                    float mt = simd_max(fmax(sc0, sc1));
                    float m_old = sm_m[row];
                    float m_new = fmax(m_old, mt);
                    float eo = (m_new > m_old) ? exp2(m_old - m_new) : 1.0f;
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
                for (int r = 0; r < 8; ++r) {
                    int row = rbase + r;
                    int q_pos = p0 + row;
                    float sk = sm_sk[row];
                    int d0 = q_pos - (t0 + c0);
                    int d1 = q_pos - (t0 + c1);
                    bool v0 = (row < nt && d0 >= 0 && (!p.is_swa || d0 < p.swa_window));
                    bool v1 = (row < nt && d1 >= 0 && (!p.is_swa || d1 < p.swa_window));
                    float sc0 = -1e30f;
                    float sc1 = -1e30f;
                    if (v0) {
                        float rb0 = 0.0f;
                        if (!no_rel && d0 < p.rel_extent && p.d_rel == 16) {
                            const device float4* rb4 = reinterpret_cast<const device float4*>(rel_bias + ulong(d0) * 16ul);
                            const threadgroup half4* rh = reinterpret_cast<const threadgroup half4*>(sm_r + row * 16);
                            rb0 = dot(float4(rh[0]), rb4[0]) + dot(float4(rh[1]), rb4[1]) + dot(float4(rh[2]), rb4[2]) + dot(float4(rh[3]), rb4[3]);
                        }
                        sc0 = sm_sc.s128[row * 64 + c0] + rb0 - sk;
                    }
                    if (v1) {
                        float rb1 = 0.0f;
                        if (!no_rel && d1 < p.rel_extent && p.d_rel == 16) {
                            const device float4* rb4 = reinterpret_cast<const device float4*>(rel_bias + ulong(d1) * 16ul);
                            const threadgroup half4* rh = reinterpret_cast<const threadgroup half4*>(sm_r + row * 16);
                            rb1 = dot(float4(rh[0]), rb4[0]) + dot(float4(rh[1]), rb4[1]) + dot(float4(rh[2]), rb4[2]) + dot(float4(rh[3]), rb4[3]);
                        }
                        sc1 = sm_sc.s128[row * 64 + c1] + rb1 - sk;
                    }
                    float mt = simd_max(fmax(sc0, sc1));
                    float m_old = sm_m[row];
                    float m_new = fmax(m_old, mt);
                    float eo = (m_new > m_old) ? exp2(m_old - m_new) : 1.0f;
                    if (eo != 1.0f) local_rescale = true;
                    float pv0 = v0 ? exp2(sc0 - m_new) : 0.0f;
                    float pv1 = v1 ? exp2(sc1 - m_new) : 0.0f;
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
                sm_sc.p128[(rbase + r) * 64 + c0] = p_reg0[r];
                sm_sc.p128[(rbase + r) * 64 + c1] = p_reg1[r];
            }
            if ((sm_any[0] | sm_any[1] | sm_any[2] | sm_any[3]) != 0) {
                for (ushort e = 0; e < running.get_capacity(); ++e) {
                    if (!running.is_valid_element(e)) continue;
                    running[e] *= sm_eo[int(running.get_multidimensional_index(e)[1])];
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            auto sVc = tVc.slice(0, slot0);
            op_pv64.run(tP64, sVc, running);
            threadgroup_barrier(mem_flags::mem_threadgroup);
            t0 += 64;
            continue;
        }

        int n_tile = min(32, rem);
        bool direct32 = (!p.is_q8kv) && (n_tile == 32) && (!p.is_swa || slot0 + 32 <= p.max_ctx);
        auto acc_s = op_qk32.template get_destination_cooperative_tensor<nax_unqual_t<decltype(tQ)>, nax_unqual_t<decltype(tKc)>, float>();
        if (direct32) {
            auto sKc = tKc.slice(0, slot0);
            op_qk32.run(tQ, sKc, acc_s);
        } else {
            if (p.is_q8kv) {
                for (int idx4 = int(tid); idx4 < 32 * 32; idx4 += 128) {
                    int kr = idx4 >> 5;
                    int c4 = idx4 & 31;
                    threadgroup half4* dk = reinterpret_cast<threadgroup half4*>(sm_sc.fb.kv + kr * 128 + c4 * 4);
                    if (kr < n_tile) {
                        int tk = t0 + kr;
                        int sl = p.is_swa ? (tk % p.max_ctx) : tk;
                        *dk = half4(kc4[ulong(sl) * 32ul + ulong(c4)]) * ks_base[sl];
                    } else {
                        *dk = half4(0.0h);
                    }
                }
            } else {
                for (int idx4 = int(tid); idx4 < 32 * 32; idx4 += 128) {
                    int kr = idx4 >> 5;
                    int c4 = idx4 & 31;
                    threadgroup half4* dk = reinterpret_cast<threadgroup half4*>(sm_sc.fb.kv + kr * 128 + c4 * 4);
                    if (kr < n_tile) {
                        int tk = t0 + kr;
                        int sl = p.is_swa ? (tk % p.max_ctx) : tk;
                        *dk = kh4[ulong(sl) * 32ul + ulong(c4)];
                    } else {
                        *dk = half4(0.0h);
                    }
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            op_qk32.run(tQ, tKV, acc_s);
        }
        acc_s.store(tS32);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        half p_reg[8];
        bool local_rescale = false;
        bool no_rel = (p0 - (t0 + n_tile - 1) >= p.rel_extent);
        for (int r = 0; r < 8; ++r) {
            int row = rbase + r;
            int q_pos = p0 + row;
            int tk = t0 + int(lane);
            int dist = q_pos - tk;
            bool valid = (row < nt && int(lane) < n_tile && dist >= 0 && (!p.is_swa || dist < p.swa_window));
            float sc = -1e30f;
            if (valid) {
                float rb = 0.0f;
                if (!no_rel && dist < p.rel_extent && p.d_rel == 16) {
                    const device float4* rb4 = reinterpret_cast<const device float4*>(rel_bias + ulong(dist) * 16ul);
                    const threadgroup half4* rh = reinterpret_cast<const threadgroup half4*>(sm_r + row * 16);
                    rb = dot(float4(rh[0]), rb4[0]) + dot(float4(rh[1]), rb4[1]) + dot(float4(rh[2]), rb4[2]) + dot(float4(rh[3]), rb4[3]);
                }
                sc = sm_sc.fb.sp.s32[row * 32 + int(lane)] + rb - sm_sk[row];
            }
            float mt = simd_max(sc);
            float m_old = sm_m[row];
            float m_new = fmax(m_old, mt);
            float eo = (m_new > m_old) ? exp2(m_old - m_new) : 1.0f;
            if (eo != 1.0f) local_rescale = true;
            float pv = valid ? exp2(sc - m_new) : 0.0f;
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
        for (int r = 0; r < 8; ++r) sm_sc.fb.sp.p32[(rbase + r) * 32 + int(lane)] = p_reg[r];
        if ((sm_any[0] | sm_any[1] | sm_any[2] | sm_any[3]) != 0) {
            for (ushort e = 0; e < running.get_capacity(); ++e) {
                if (!running.is_valid_element(e)) continue;
                running[e] *= sm_eo[int(running.get_multidimensional_index(e)[1])];
            }
        }
        if (!direct32) {
            if (p.is_q8kv) {
                for (int idx4 = int(tid); idx4 < 32 * 32; idx4 += 128) {
                    int kr = idx4 >> 5;
                    int c4 = idx4 & 31;
                    threadgroup half4* dv = reinterpret_cast<threadgroup half4*>(sm_sc.fb.kv + kr * 128 + c4 * 4);
                    if (kr < n_tile) {
                        int tk = t0 + kr;
                        int sl = p.is_swa ? (tk % p.max_ctx) : tk;
                        *dv = half4(vc4[ulong(sl) * 32ul + ulong(c4)]) * vs_base[sl];
                    } else {
                        *dv = half4(0.0h);
                    }
                }
            } else {
                for (int idx4 = int(tid); idx4 < 32 * 32; idx4 += 128) {
                    int kr = idx4 >> 5;
                    int c4 = idx4 & 31;
                    threadgroup half4* dv = reinterpret_cast<threadgroup half4*>(sm_sc.fb.kv + kr * 128 + c4 * 4);
                    if (kr < n_tile) {
                        int tk = t0 + kr;
                        int sl = p.is_swa ? (tk % p.max_ctx) : tk;
                        *dv = vh4[ulong(sl) * 32ul + ulong(c4)];
                    } else {
                        *dv = half4(0.0h);
                    }
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (direct32) {
            auto sVc = tVc.slice(0, slot0);
            op_pv32.run(tP32, sVc, running);
        } else {
            op_pv32.run(tP32, tKV, running);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        t0 += n_tile;
    }

    if (p.out_q8 == 2) {
        device half* oh = reinterpret_cast<device half*>(out_buf);
        for (ushort e = 0; e < running.get_capacity(); ++e) {
            if (!running.is_valid_element(e)) continue;
            auto idx = running.get_multidimensional_index(e);
            int d = int(idx[0]);
            int qr = int(idx[1]);
            if (qr < nt) {
                float v = running[e] / sm_l[qr];
                if (p.has_gate) {
                    float g = gate[ulong(bt0 + qr) * ulong(q_dim) + ulong(h) * 128ul + ulong(d)];
                    v /= (1.0f + fast::exp(-g));
                }
                oh[ulong(bt0 + qr) * ulong(q_dim) + ulong(h) * 128ul + ulong(d)] = half(v);
            }
        }
    } else {
        device float* of = reinterpret_cast<device float*>(out_buf);
        for (ushort e = 0; e < running.get_capacity(); ++e) {
            if (!running.is_valid_element(e)) continue;
            auto idx = running.get_multidimensional_index(e);
            int d = int(idx[0]);
            int qr = int(idx[1]);
            if (qr < nt) {
                float v = running[e] / sm_l[qr];
                if (p.has_gate) {
                    float g = gate[ulong(bt0 + qr) * ulong(q_dim) + ulong(h) * 128ul + ulong(d)];
                    v /= (1.0f + fast::exp(-g));
                }
                of[ulong(bt0 + qr) * ulong(q_dim) + ulong(h) * 128ul + ulong(d)] = v;
            }
        }
    }
}

struct NaxVisRopeParams { int seq_len; int seq_pad; int n_head; int dh; int gs; float q_scale; };

kernel void mtl_nax_vit_attn_f16_32x64(
    device half* Qh [[buffer(0)]],
    device half* Kh [[buffer(1)]],
    device half* Vh [[buffer(2)]],
    device float* O [[buffer(3)]],
    constant NaxVisRopeParams& p [[buffer(4)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    ushort lane [[thread_index_in_simdgroup]],
    ushort sg [[simdgroup_index_in_threadgroup]])
{
    int h = int(tgid.x);
    int q0 = int(tgid.y) * 32;
    if (h >= p.n_head || q0 >= p.seq_len) return;
    ulong h_off = ulong(h) * ulong(p.seq_pad) * 64ul;

    alignas(16) threadgroup NaxAttnSP64 sm_sp;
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

    tensor<device half, dextents<int, 2>, tensor_inline> tQ(Qh + h_off + ulong(q0) * 64ul, dextents<int, 2>(64, 32));
    tensor<device half, dextents<int, 2>, tensor_inline> tK(Kh + h_off, dextents<int, 2>(64, p.seq_pad));
    tensor<device half, dextents<int, 2>, tensor_inline> tV(Vh + h_off, dextents<int, 2>(64, p.seq_pad));
    tensor<threadgroup float, dextents<int, 2>, tensor_inline> tS(sm_sp.s, dextents<int, 2>(64, 32));
    tensor<threadgroup half, dextents<int, 2>, tensor_inline> tP(sm_sp.p, dextents<int, 2>(64, 32));

    constexpr auto desc_qk = matmul2d_descriptor(32, 64, 64, false, true, false, matmul2d_descriptor::mode::multiply);
    constexpr auto desc_pv = matmul2d_descriptor(32, 64, 64, false, false, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc_qk, execution_simdgroups<4>> op_qk;
    matmul2d<desc_pv, execution_simdgroups<4>> op_pv;

    auto acc_o = op_pv.template get_destination_cooperative_tensor<nax_unqual_t<decltype(tP)>, nax_unqual_t<decltype(tV)>, float>();
    for (ushort e = 0; e < acc_o.get_capacity(); ++e) acc_o[e] = 0.0f;

    int rbase = int(sg) * 8;
    int c0 = int(lane);
    int c1 = c0 + 32;
    for (int k0 = 0; k0 < p.seq_len; k0 += 64) {
        auto acc_s = op_qk.template get_destination_cooperative_tensor<nax_unqual_t<decltype(tQ)>, nax_unqual_t<decltype(tK)>, float>();
        auto sK = tK.slice(0, k0);
        op_qk.run(tQ, sK, acc_s);
        acc_s.store(tS);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        half p_reg0[8], p_reg1[8];
        bool local_rescale = false;
        bool v0 = (k0 + c0 < p.seq_len);
        bool v1 = (k0 + c1 < p.seq_len);
        for (int r = 0; r < 8; ++r) {
            int row = rbase + r;
            float sc0 = v0 ? sm_sp.s[row * 64 + c0] : -1e30f;
            float sc1 = v1 ? sm_sp.s[row * 64 + c1] : -1e30f;
            float mt = simd_max(fmax(sc0, sc1));
            float m_old = sm_m[row];
            float m_new = fmax(m_old, mt);
            float eo = (m_old > -1e29f) ? ((m_new > m_old) ? exp2(m_old - m_new) : 1.0f) : 0.0f;
            if (eo != 1.0f) local_rescale = true;
            float pv0 = v0 ? exp2(sc0 - m_new) : 0.0f;
            float pv1 = v1 ? exp2(sc1 - m_new) : 0.0f;
            float lsum = simd_sum(pv0 + pv1);
            p_reg0[r] = half(pv0);
            p_reg1[r] = half(pv1);
            if (lane == 0u) {
                sm_eo[row] = eo;
                sm_m[row] = m_new;
                sm_l[row] = sm_l[row] * eo + lsum;
            }
        }
        if (lane == 0u) sm_any[sg] = local_rescale ? 1 : 0;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (int r = 0; r < 8; ++r) {
            sm_sp.p[(rbase + r) * 64 + c0] = p_reg0[r];
            sm_sp.p[(rbase + r) * 64 + c1] = p_reg1[r];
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

    int dim = p.n_head * 64;
    for (ushort e = 0; e < acc_o.get_capacity(); ++e) {
        if (!acc_o.is_valid_element(e)) continue;
        auto idx = acc_o.get_multidimensional_index(e);
        int d = int(idx[0]);
        int r = int(idx[1]);
        int gt = q0 + r;
        if (gt < p.seq_len && d < 64) {
            float inv_l = (sm_l[r] > 0.0f) ? (1.0f / sm_l[r]) : 0.0f;
            O[ulong(gt) * ulong(dim) + ulong(h) * 64ul + ulong(d)] = float(acc_o[e]) * inv_l;
        }
    }
}

kernel void mtl_nax_attn_tree_splitk_h16_32x64(
    device half* Q_h16 [[buffer(0)]],
    const device float* R [[buffer(1)]],
    const device float* sinks [[buffer(2)]],
    const device float* rel_bias [[buffer(3)]],
    device uchar* k_cache [[buffer(4)]],
    device uchar* v_cache [[buffer(5)]],
    const device half* k_scale [[buffer(6)]],
    const device half* v_scale [[buffer(7)]],
    const device int* d_pos0 [[buffer(8)]],
    const device int* tree_depth [[buffer(9)]],
    const device uint* tree_anc [[buffer(10)]],
    device float* sk_m [[buffer(11)]],
    device float* sk_l [[buffer(12)]],
    device float* sk_o [[buffer(13)]],
    constant NaxAttnSplitKParams& p [[buffer(14)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    ushort lane [[thread_index_in_simdgroup]],
    ushort sg [[simdgroup_index_in_threadgroup]])
{
    int kv_h = int(tgid.x);
    int row_base = int(tgid.y) * 32;
    int sp = int(tgid.z);
    int total_rows = 3 * p.B;
    if (kv_h >= p.n_head_kv || row_base >= total_rows || sp >= p.n_splits) return;
    int pos0 = *d_pos0;
    int t_start = p.is_swa ? max(0, pos0 - p.swa_window + 1) : 0;
    int len = max(0, pos0 - t_start);
    int past_splits = max(1, p.n_splits - 1);
    int chunk = (len + past_splits - 1) / past_splits;
    int t_lo = (sp == 0) ? pos0 : (t_start + (sp - 1) * chunk);
    int t_hi = (sp == 0) ? pos0 : min(pos0, t_lo + chunk);
    if (sp > 0 && t_lo >= t_hi) {
        if (tid < 32u) {
            int g = row_base + int(tid);
            if (g < total_rows) {
                int qh = g / p.B;
                int bt = g - qh * p.B;
                int h = kv_h * 3 + qh;
                ulong idx = (ulong(bt) * ulong(p.n_head) + ulong(h)) * ulong(p.n_splits) + ulong(sp);
                sk_m[idx] = -2e30f;
            }
        }
        return;
    }

    constexpr float LOG2E = 1.44269504f;
    float q_scale = rsqrt(float(p.dh)) * LOG2E;
    int r_dim = p.n_head * p.d_rel;
    int row_stride = ((3 * p.B + 31) >> 5) << 5;

    threadgroup half sm_kv[32 * 128];
    threadgroup NaxAttnSP64 sm_sp;
    threadgroup half sm_r[32 * 16];
    threadgroup half sm_rb[80 * 16];
    threadgroup float sm_m[32];
    threadgroup float sm_l[32];
    threadgroup float sm_eo[32];
    threadgroup float sm_sk[32];
    threadgroup int sm_dep[32];
    threadgroup uint sm_anc[32];
    threadgroup int sm_row_bt[32];
    threadgroup int sm_row_h[32];
    threadgroup int sm_any[4];
    threadgroup int sm_max_dep;

    for (int idx = int(tid); idx < 32 * 16; idx += 128) {
        int r = idx >> 4;
        int d = idx & 15;
        int g = row_base + r;
        if (g < total_rows) {
            int qh = g / p.B;
            int bt = g - qh * p.B;
            int h = kv_h * 3 + qh;
            sm_r[idx] = half(R[ulong(bt) * ulong(r_dim) + ulong(h) * ulong(p.d_rel) + ulong(d)] * LOG2E);
        } else {
            sm_r[idx] = half(0.0h);
        }
    }
    if (tid < 32u) {
        if (int(tid) < p.B) {
            sm_dep[tid] = p.is_tree ? tree_depth[tid] : int(tid);
            sm_anc[tid] = p.is_tree ? tree_anc[tid] : ((tid == 31u) ? 0xffffffffu : ((2u << tid) - 1u));
        } else {
            sm_dep[tid] = 0;
            sm_anc[tid] = 0u;
        }
        int g = row_base + int(tid);
        if (g < total_rows) {
            int qh = g / p.B;
            int bt = g - qh * p.B;
            int h = kv_h * 3 + qh;
            sm_row_bt[tid] = bt;
            sm_row_h[tid] = h;
            sm_sk[tid] = sinks[ulong(bt) * ulong(p.n_head) + ulong(h)] * LOG2E;
            sm_m[tid] = (sp == 0) ? 0.0f : -1e30f;
            sm_l[tid] = (sp == 0) ? 1.0f : 0.0f;
            sm_eo[tid] = 1.0f;
        } else {
            sm_row_bt[tid] = -1;
            sm_row_h[tid] = -1;
            sm_sk[tid] = 0.0f;
            sm_m[tid] = -1e30f;
            sm_l[tid] = 0.0f;
            sm_eo[tid] = 1.0f;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
        int md = 0;
        for (int i = 0; i < p.B; ++i) md = max(md, sm_dep[i]);
        sm_max_dep = md;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    int max_dep = sm_max_dep;

    ulong head_slot_base = ulong(kv_h) * ulong(p.max_ctx);
    const device char4* kc_q8 = reinterpret_cast<const device char4*>(k_cache) + head_slot_base * 32ul;
    const device char4* vc_q8 = reinterpret_cast<const device char4*>(v_cache) + head_slot_base * 32ul;
    const device half* ks_base = k_scale + head_slot_base;
    const device half* vs_base = v_scale + head_slot_base;
    device half* kc_h = reinterpret_cast<device half*>(k_cache) + head_slot_base * 128ul;
    device half* vc_h = reinterpret_cast<device half*>(v_cache) + head_slot_base * 128ul;
    const device half4* kc_f16 = reinterpret_cast<const device half4*>(kc_h);
    const device half4* vc_f16 = reinterpret_cast<const device half4*>(vc_h);

    tensor<device half, dextents<int, 2>, tensor_inline> tQ(Q_h16 + ulong(kv_h * row_stride + row_base) * 128ul, dextents<int, 2>(128, 32));
    tensor<threadgroup half, dextents<int, 2>, tensor_inline> tKV(sm_kv, dextents<int, 2>(128, 32));
    tensor<device half, dextents<int, 2>, tensor_inline> tKc(kc_h, dextents<int, 2>(128, p.max_ctx));
    tensor<device half, dextents<int, 2>, tensor_inline> tVc(vc_h, dextents<int, 2>(128, p.max_ctx));
    tensor<threadgroup float, dextents<int, 2>, tensor_inline> tS64(sm_sp.s, dextents<int, 2>(64, 32));
    tensor<threadgroup half, dextents<int, 2>, tensor_inline> tP64(sm_sp.p, dextents<int, 2>(64, 32));
    tensor<threadgroup float, dextents<int, 2>, tensor_inline> tS32(sm_sp.s, dextents<int, 2>(32, 32));
    tensor<threadgroup half, dextents<int, 2>, tensor_inline> tP32(sm_sp.p, dextents<int, 2>(32, 32));

    constexpr auto desc_qk64 = matmul2d_descriptor(32, 64, 128, false, true, false, matmul2d_descriptor::mode::multiply);
    constexpr auto desc_pv64 = matmul2d_descriptor(32, 128, 64, false, false, false, matmul2d_descriptor::mode::multiply_accumulate);
    constexpr auto desc_qk32 = matmul2d_descriptor(32, 32, 128, false, true, false, matmul2d_descriptor::mode::multiply);
    constexpr auto desc_pv32 = matmul2d_descriptor(32, 128, 32, false, false, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc_qk64, execution_simdgroups<4>> op_qk64;
    matmul2d<desc_pv64, execution_simdgroups<4>> op_pv64;
    matmul2d<desc_qk32, execution_simdgroups<4>> op_qk32;
    matmul2d<desc_pv32, execution_simdgroups<4>> op_pv32;

    auto acc_o = op_pv64.template get_destination_cooperative_tensor<nax_unqual_t<decltype(tP64)>, nax_unqual_t<decltype(tVc)>, float>();
    for (ushort e = 0; e < acc_o.get_capacity(); ++e) acc_o[e] = 0.0f;

    int rbase = int(sg) * 8;
    int t_base = t_lo;
    while (t_base < t_hi) {
        int rem = t_hi - t_base;
        int slot0 = p.is_swa ? (t_base % p.max_ctx) : t_base;
        bool direct64 = (!p.is_q8kv) && (rem >= 64) && (!p.is_swa || slot0 + 64 <= p.max_ctx);
        if (direct64) {
            bool all_in_swa = (!p.is_swa) || (pos0 + max_dep - t_base < p.swa_window);
            bool no_rel = (pos0 - (t_base + 63) >= p.rel_extent);
            auto acc_s = op_qk64.template get_destination_cooperative_tensor<nax_unqual_t<decltype(tQ)>, nax_unqual_t<decltype(tKc)>, float>();
            auto sKc = tKc.slice(0, slot0);
            op_qk64.run(tQ, sKc, acc_s);
            acc_s.store(tS64);
            int rb_d0 = pos0 - (t_base + 63);
            int rb_span = max_dep + 64;
            bool use_sm_rb = (!no_rel) && (rb_span <= 80);
            if (use_sm_rb) {
                const device float4* rb4 = reinterpret_cast<const device float4*>(rel_bias);
                for (int idx4 = int(tid); idx4 < rb_span * 4; idx4 += 128) {
                    int rd = idx4 >> 2;
                    int c4 = idx4 & 3;
                    int dval = rb_d0 + rd;
                    threadgroup half4* dst_rb = reinterpret_cast<threadgroup half4*>(sm_rb + rd * 16 + c4 * 4);
                    *dst_rb = (dval >= 0 && dval < p.rel_extent) ? half4(rb4[ulong(dval) * 4ul + ulong(c4)]) : half4(0.0h);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            half p_reg0[8], p_reg1[8];
            bool local_rescale = false;
            int c0 = int(lane);
            int c1 = c0 + 32;
            if (no_rel && all_in_swa) {
                for (int r = 0; r < 8; ++r) {
                    int row = rbase + r;
                    if (sm_row_bt[row] < 0) {
                        p_reg0[r] = half(0.0h);
                        p_reg1[r] = half(0.0h);
                        if (lane == 0u) sm_eo[row] = 1.0f;
                        continue;
                    }
                    float sk = sm_sk[row];
                    float sc0 = sm_sp.s[row * 64 + c0] * q_scale - sk;
                    float sc1 = sm_sp.s[row * 64 + c1] * q_scale - sk;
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
                for (int r = 0; r < 8; ++r) {
                    int row = rbase + r;
                    int bt = sm_row_bt[row];
                    if (bt < 0) {
                        p_reg0[r] = half(0.0h);
                        p_reg1[r] = half(0.0h);
                        if (lane == 0u) sm_eo[row] = 1.0f;
                        continue;
                    }
                    int q_pos = pos0 + sm_dep[bt];
                    int d0 = q_pos - (t_base + c0);
                    int d1 = q_pos - (t_base + c1);
                    bool v0 = all_in_swa || (d0 < p.swa_window);
                    bool v1 = all_in_swa || (d1 < p.swa_window);
                    float sk = sm_sk[row];
                    float sc0 = -1e30f, sc1 = -1e30f;
                    const threadgroup half4* rh = reinterpret_cast<const threadgroup half4*>(sm_r + row * 16);
                    half4 rh0 = rh[0], rh1 = rh[1], rh2 = rh[2], rh3 = rh[3];
                    if (v0) {
                        sc0 = sm_sp.s[row * 64 + c0] * q_scale - sk;
                        if (!no_rel && d0 >= 0 && d0 < p.rel_extent) {
                            if (use_sm_rb) {
                                const threadgroup half4* rb = reinterpret_cast<const threadgroup half4*>(sm_rb + (d0 - rb_d0) * 16);
                                half4 rs = fma(rh0, rb[0], fma(rh1, rb[1], fma(rh2, rb[2], rh3 * rb[3])));
                                half2 rs2 = rs.xy + rs.zw;
                                sc0 += float(rs2.x + rs2.y);
                            } else {
                                const device float4* rb = reinterpret_cast<const device float4*>(rel_bias + ulong(d0) * 16ul);
                                sc0 += dot(float4(rh0), rb[0]) + dot(float4(rh1), rb[1]) + dot(float4(rh2), rb[2]) + dot(float4(rh3), rb[3]);
                            }
                        }
                    }
                    if (v1) {
                        sc1 = sm_sp.s[row * 64 + c1] * q_scale - sk;
                        if (!no_rel && d1 >= 0 && d1 < p.rel_extent) {
                            if (use_sm_rb) {
                                const threadgroup half4* rb = reinterpret_cast<const threadgroup half4*>(sm_rb + (d1 - rb_d0) * 16);
                                half4 rs = fma(rh0, rb[0], fma(rh1, rb[1], fma(rh2, rb[2], rh3 * rb[3])));
                                half2 rs2 = rs.xy + rs.zw;
                                sc1 += float(rs2.x + rs2.y);
                            } else {
                                const device float4* rb = reinterpret_cast<const device float4*>(rel_bias + ulong(d1) * 16ul);
                                sc1 += dot(float4(rh0), rb[0]) + dot(float4(rh1), rb[1]) + dot(float4(rh2), rb[2]) + dot(float4(rh3), rb[3]);
                            }
                        }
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
                sm_sp.p[(rbase + r) * 64 + c0] = p_reg0[r];
                sm_sp.p[(rbase + r) * 64 + c1] = p_reg1[r];
            }
            if ((sm_any[0] | sm_any[1] | sm_any[2] | sm_any[3]) != 0) {
                for (ushort e = 0; e < acc_o.get_capacity(); ++e) {
                    if (!acc_o.is_valid_element(e)) continue;
                    acc_o[e] *= sm_eo[int(acc_o.get_multidimensional_index(e)[1])];
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            auto sVc = tVc.slice(0, slot0);
            op_pv64.run(tP64, sVc, acc_o);
            threadgroup_barrier(mem_flags::mem_threadgroup);
            t_base += 64;
            continue;
        }

        int n_tile = min(32, rem);
        bool all_in_swa = (!p.is_swa) || (pos0 + max_dep - t_base < p.swa_window);
        bool no_rel = (pos0 - (t_base + n_tile - 1) >= p.rel_extent);
        bool direct = (!p.is_q8kv) && (n_tile == 32) && (!p.is_swa || slot0 + 32 <= p.max_ctx);
        auto acc_s = op_qk32.template get_destination_cooperative_tensor<nax_unqual_t<decltype(tQ)>, nax_unqual_t<decltype(tKc)>, float>();
        if (direct) {
            auto sKc = tKc.slice(0, slot0);
            op_qk32.run(tQ, sKc, acc_s);
        } else {
            if (p.is_q8kv) {
                for (int idx4 = int(tid); idx4 < 32 * 32; idx4 += 128) {
                    int kt = idx4 >> 5;
                    int c4 = idx4 & 31;
                    threadgroup half4* dk = reinterpret_cast<threadgroup half4*>(sm_kv + kt * 128 + c4 * 4);
                    if (kt < n_tile) {
                        int tk = t_base + kt;
                        int slot = p.is_swa ? (tk % p.max_ctx) : tk;
                        *dk = half4(kc_q8[ulong(slot) * 32ul + ulong(c4)]) * ks_base[slot];
                    } else {
                        *dk = half4(0.0h);
                    }
                }
            } else {
                for (int idx4 = int(tid); idx4 < 32 * 32; idx4 += 128) {
                    int kt = idx4 >> 5;
                    int c4 = idx4 & 31;
                    threadgroup half4* dk = reinterpret_cast<threadgroup half4*>(sm_kv + kt * 128 + c4 * 4);
                    if (kt < n_tile) {
                        int tk = t_base + kt;
                        int slot = p.is_swa ? (tk % p.max_ctx) : tk;
                        *dk = kc_f16[ulong(slot) * 32ul + ulong(c4)];
                    } else {
                        *dk = half4(0.0h);
                    }
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            op_qk32.run(tQ, tKV, acc_s);
        }
        acc_s.store(tS32);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        half p_reg[8];
        bool local_rescale = false;
        for (int r = 0; r < 8; ++r) {
            int row = rbase + r;
            int bt = sm_row_bt[row];
            if (bt < 0) {
                p_reg[r] = half(0.0h);
                if (lane == 0u) sm_eo[row] = 1.0f;
                continue;
            }
            bool valid = (int(lane) < n_tile);
            int dist = pos0 + sm_dep[bt] - (t_base + int(lane));
            if (!all_in_swa && valid && dist >= p.swa_window) valid = false;
            float sc = -1e30f;
            if (valid) {
                sc = sm_sp.s[row * 32 + int(lane)] * q_scale - sm_sk[row];
                if (!no_rel && dist >= 0 && dist < p.rel_extent) {
                    const threadgroup half4* rh = reinterpret_cast<const threadgroup half4*>(sm_r + row * 16);
                    const device float4* rb = reinterpret_cast<const device float4*>(rel_bias + ulong(dist) * 16ul);
                    sc += dot(float4(rh[0]), rb[0]) + dot(float4(rh[1]), rb[1]) + dot(float4(rh[2]), rb[2]) + dot(float4(rh[3]), rb[3]);
                }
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
        for (int r = 0; r < 8; ++r) sm_sp.p[(rbase + r) * 32 + int(lane)] = p_reg[r];
        if ((sm_any[0] | sm_any[1] | sm_any[2] | sm_any[3]) != 0) {
            for (ushort e = 0; e < acc_o.get_capacity(); ++e) {
                if (!acc_o.is_valid_element(e)) continue;
                acc_o[e] *= sm_eo[int(acc_o.get_multidimensional_index(e)[1])];
            }
        }
        if (!direct) {
            if (p.is_q8kv) {
                for (int idx4 = int(tid); idx4 < 32 * 32; idx4 += 128) {
                    int kt = idx4 >> 5;
                    int c4 = idx4 & 31;
                    threadgroup half4* dv = reinterpret_cast<threadgroup half4*>(sm_kv + kt * 128 + c4 * 4);
                    if (kt < n_tile) {
                        int tk = t_base + kt;
                        int slot = p.is_swa ? (tk % p.max_ctx) : tk;
                        *dv = half4(vc_q8[ulong(slot) * 32ul + ulong(c4)]) * vs_base[slot];
                    } else {
                        *dv = half4(0.0h);
                    }
                }
            } else {
                for (int idx4 = int(tid); idx4 < 32 * 32; idx4 += 128) {
                    int kt = idx4 >> 5;
                    int c4 = idx4 & 31;
                    threadgroup half4* dv = reinterpret_cast<threadgroup half4*>(sm_kv + kt * 128 + c4 * 4);
                    if (kt < n_tile) {
                        int tk = t_base + kt;
                        int slot = p.is_swa ? (tk % p.max_ctx) : tk;
                        *dv = vc_f16[ulong(slot) * 32ul + ulong(c4)];
                    } else {
                        *dv = half4(0.0h);
                    }
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (direct) {
            auto sVc = tVc.slice(0, slot0);
            op_pv32.run(tP32, sVc, acc_o);
        } else {
            op_pv32.run(tP32, tKV, acc_o);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        t_base += n_tile;
    }

    if (sp == 0) {
        if (p.is_q8kv) {
            for (int idx4 = int(tid); idx4 < 32 * 32; idx4 += 128) {
                int kt = idx4 >> 5;
                int c4 = idx4 & 31;
                threadgroup half4* dk = reinterpret_cast<threadgroup half4*>(sm_kv + kt * 128 + c4 * 4);
                if (kt < p.B) {
                    int slot = p.is_swa ? ((pos0 + kt) % p.max_ctx) : (pos0 + kt);
                    *dk = half4(kc_q8[ulong(slot) * 32ul + ulong(c4)]) * ks_base[slot];
                } else {
                    *dk = half4(0.0h);
                }
            }
        } else {
            for (int idx4 = int(tid); idx4 < 32 * 32; idx4 += 128) {
                int kt = idx4 >> 5;
                int c4 = idx4 & 31;
                threadgroup half4* dk = reinterpret_cast<threadgroup half4*>(sm_kv + kt * 128 + c4 * 4);
                if (kt < p.B) {
                    int slot = p.is_swa ? ((pos0 + kt) % p.max_ctx) : (pos0 + kt);
                    *dk = kc_f16[ulong(slot) * 32ul + ulong(c4)];
                } else {
                    *dk = half4(0.0h);
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        auto acc_s = op_qk32.template get_destination_cooperative_tensor<nax_unqual_t<decltype(tQ)>, nax_unqual_t<decltype(tKV)>, float>();
        op_qk32.run(tQ, tKV, acc_s);
        acc_s.store(tS32);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        half p_reg[8];
        bool local_rescale = false;
        int dj = (int(lane) < p.B) ? sm_dep[lane] : 0;
        uint bit = (int(lane) < p.B) ? (1u << uint(lane)) : 0u;
        for (int r = 0; r < 8; ++r) {
            int row = rbase + r;
            int bt = sm_row_bt[row];
            if (bt < 0) {
                p_reg[r] = half(0.0h);
                if (lane == 0u) sm_eo[row] = 1.0f;
                continue;
            }
            bool valid = (int(lane) < p.B) && ((sm_anc[bt] & bit) != 0u);
            float sc = -1e30f;
            if (valid) {
                sc = sm_sp.s[row * 32 + int(lane)] * q_scale - sm_sk[row];
                int dist = sm_dep[bt] - dj;
                if (dist >= 0 && dist < p.rel_extent) {
                    const device float4* rb = reinterpret_cast<const device float4*>(rel_bias + ulong(dist) * 16ul);
                    const threadgroup half4* rh = reinterpret_cast<const threadgroup half4*>(sm_r + row * 16);
                    sc += dot(float4(rh[0]), rb[0]) + dot(float4(rh[1]), rb[1]) + dot(float4(rh[2]), rb[2]) + dot(float4(rh[3]), rb[3]);
                }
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
        for (int r = 0; r < 8; ++r) sm_sp.p[(rbase + r) * 32 + int(lane)] = p_reg[r];
        if ((sm_any[0] | sm_any[1] | sm_any[2] | sm_any[3]) != 0) {
            for (ushort e = 0; e < acc_o.get_capacity(); ++e) {
                if (!acc_o.is_valid_element(e)) continue;
                acc_o[e] *= sm_eo[int(acc_o.get_multidimensional_index(e)[1])];
            }
        }
        if (p.is_q8kv) {
            for (int idx4 = int(tid); idx4 < 32 * 32; idx4 += 128) {
                int kt = idx4 >> 5;
                int c4 = idx4 & 31;
                threadgroup half4* dv = reinterpret_cast<threadgroup half4*>(sm_kv + kt * 128 + c4 * 4);
                if (kt < p.B) {
                    int slot = p.is_swa ? ((pos0 + kt) % p.max_ctx) : (pos0 + kt);
                    *dv = half4(vc_q8[ulong(slot) * 32ul + ulong(c4)]) * vs_base[slot];
                } else {
                    *dv = half4(0.0h);
                }
            }
        } else {
            for (int idx4 = int(tid); idx4 < 32 * 32; idx4 += 128) {
                int kt = idx4 >> 5;
                int c4 = idx4 & 31;
                threadgroup half4* dv = reinterpret_cast<threadgroup half4*>(sm_kv + kt * 128 + c4 * 4);
                if (kt < p.B) {
                    int slot = p.is_swa ? ((pos0 + kt) % p.max_ctx) : (pos0 + kt);
                    *dv = vc_f16[ulong(slot) * 32ul + ulong(c4)];
                } else {
                    *dv = half4(0.0h);
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        op_pv32.run(tP32, tKV, acc_o);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (tid < 32u) {
        int bt = sm_row_bt[tid];
        if (bt >= 0) {
            int h = sm_row_h[tid];
            ulong idx = (ulong(bt) * ulong(p.n_head) + ulong(h)) * ulong(p.n_splits) + ulong(sp);
            sk_m[idx] = sm_m[tid];
            sk_l[idx] = sm_l[tid];
        }
    }
    for (ushort e = 0; e < acc_o.get_capacity(); ++e) {
        if (!acc_o.is_valid_element(e)) continue;
        auto ix = acc_o.get_multidimensional_index(e);
        int d = int(ix[0]);
        int r = int(ix[1]);
        int bt = sm_row_bt[r];
        if (bt >= 0 && d < 128) {
            int h = sm_row_h[r];
            ulong idx = (ulong(bt) * ulong(p.n_head) + ulong(h)) * ulong(p.n_splits) + ulong(sp);
            sk_o[idx * 128ul + ulong(d)] = float(acc_o[e]);
        }
    }
}

union NaxAttnSP16x64 {
    float s[16 * 64];
    half p[16 * 64];
};

kernel void mtl_nax_attn_tree_direct_h16_16x64(
    device half* Q_h16 [[buffer(0)]],
    const device float* R [[buffer(1)]],
    const device float* sinks [[buffer(2)]],
    const device float* rel_bias [[buffer(3)]],
    device uchar* k_cache [[buffer(4)]],
    device uchar* v_cache [[buffer(5)]],
    const device half* k_scale [[buffer(6)]],
    const device half* v_scale [[buffer(7)]],
    const device float* gate [[buffer(8)]],
    const device int* d_pos0 [[buffer(9)]],
    const device int* tree_depth [[buffer(10)]],
    const device uint* tree_anc [[buffer(11)]],
    device uchar* out_buf [[buffer(12)]],
    constant NaxAttnSplitKParams& p [[buffer(13)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    ushort lane [[thread_index_in_simdgroup]],
    ushort sg [[simdgroup_index_in_threadgroup]])
{
    int h = int(tgid);
    if (h >= p.n_head) return;
    int kv_h = h / 3;
    int qh = h - kv_h * 3;
    int pos0 = *d_pos0;
    int t_start = p.is_swa ? max(0, pos0 - p.swa_window + 1) : 0;

    constexpr float LOG2E = 1.44269504f;
    float q_scale = rsqrt(float(p.dh)) * LOG2E;
    int q_dim = p.n_head * 128;
    int r_dim = p.n_head * p.d_rel;
    int row_stride = ((3 * p.B + 31) >> 5) << 5;

    threadgroup half sm_kv[32 * 128];
    threadgroup NaxAttnSP16x64 sm_sp;
    threadgroup half sm_r[16 * 16];
    threadgroup half sm_rb[80 * 16];
    threadgroup float sm_m[16];
    threadgroup float sm_l[16];
    threadgroup float sm_eo[16];
    threadgroup float sm_sk[16];
    threadgroup int sm_dep[16];
    threadgroup uint sm_anc[16];
    threadgroup int sm_any[2];
    threadgroup int sm_max_dep;

    for (int idx = int(tid); idx < 16 * 16; idx += 64) {
        int bt = idx >> 4;
        int d = idx & 15;
        sm_r[idx] = (bt < p.B) ? half(R[ulong(bt) * ulong(r_dim) + ulong(h) * ulong(p.d_rel) + ulong(d)] * LOG2E) : half(0.0h);
    }
    if (tid < 16u) {
        if (int(tid) < p.B) {
            sm_dep[tid] = p.is_tree ? tree_depth[tid] : int(tid);
            sm_anc[tid] = p.is_tree ? tree_anc[tid] : ((2u << tid) - 1u);
            sm_sk[tid] = sinks[ulong(tid) * ulong(p.n_head) + ulong(h)] * LOG2E;
            sm_m[tid] = 0.0f;
            sm_l[tid] = 1.0f;
            sm_eo[tid] = 1.0f;
        } else {
            sm_dep[tid] = 0;
            sm_anc[tid] = 0u;
            sm_sk[tid] = 0.0f;
            sm_m[tid] = -1e30f;
            sm_l[tid] = 0.0f;
            sm_eo[tid] = 1.0f;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
        int md = 0;
        for (int i = 0; i < p.B; ++i) md = max(md, sm_dep[i]);
        sm_max_dep = md;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    int max_dep = sm_max_dep;

    ulong head_slot_base = ulong(kv_h) * ulong(p.max_ctx);
    const device char4* kc_q8 = reinterpret_cast<const device char4*>(k_cache) + head_slot_base * 32ul;
    const device char4* vc_q8 = reinterpret_cast<const device char4*>(v_cache) + head_slot_base * 32ul;
    const device half* ks_base = k_scale + head_slot_base;
    const device half* vs_base = v_scale + head_slot_base;
    device half* kc_h = reinterpret_cast<device half*>(k_cache) + head_slot_base * 128ul;
    device half* vc_h = reinterpret_cast<device half*>(v_cache) + head_slot_base * 128ul;
    const device half4* kc_f16 = reinterpret_cast<const device half4*>(kc_h);
    const device half4* vc_f16 = reinterpret_cast<const device half4*>(vc_h);

    tensor<device half, dextents<int, 2>, tensor_inline> tQ(Q_h16 + ulong(kv_h * row_stride + qh * p.B) * 128ul, dextents<int, 2>(128, 16));
    tensor<threadgroup half, dextents<int, 2>, tensor_inline> tKV(sm_kv, dextents<int, 2>(128, 32));
    tensor<device half, dextents<int, 2>, tensor_inline> tKc(kc_h, dextents<int, 2>(128, p.max_ctx));
    tensor<device half, dextents<int, 2>, tensor_inline> tVc(vc_h, dextents<int, 2>(128, p.max_ctx));
    tensor<threadgroup float, dextents<int, 2>, tensor_inline> tS64(sm_sp.s, dextents<int, 2>(64, 16));
    tensor<threadgroup half, dextents<int, 2>, tensor_inline> tP64(sm_sp.p, dextents<int, 2>(64, 16));
    tensor<threadgroup float, dextents<int, 2>, tensor_inline> tS32(sm_sp.s, dextents<int, 2>(32, 16));
    tensor<threadgroup half, dextents<int, 2>, tensor_inline> tP32(sm_sp.p, dextents<int, 2>(32, 16));

    constexpr auto desc_qk64 = matmul2d_descriptor(16, 64, 128, false, true, false, matmul2d_descriptor::mode::multiply);
    constexpr auto desc_pv64 = matmul2d_descriptor(16, 128, 64, false, false, false, matmul2d_descriptor::mode::multiply_accumulate);
    constexpr auto desc_qk32 = matmul2d_descriptor(16, 32, 128, false, true, false, matmul2d_descriptor::mode::multiply);
    constexpr auto desc_pv32 = matmul2d_descriptor(16, 128, 32, false, false, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc_qk64, execution_simdgroups<2>> op_qk64;
    matmul2d<desc_pv64, execution_simdgroups<2>> op_pv64;
    matmul2d<desc_qk32, execution_simdgroups<2>> op_qk32;
    matmul2d<desc_pv32, execution_simdgroups<2>> op_pv32;

    auto acc_o = op_pv64.template get_destination_cooperative_tensor<nax_unqual_t<decltype(tP64)>, nax_unqual_t<decltype(tVc)>, float>();
    for (ushort e = 0; e < acc_o.get_capacity(); ++e) acc_o[e] = 0.0f;

    int rbase = int(sg) * 8;
    int t_base = t_start;
    while (t_base < pos0) {
        int rem = pos0 - t_base;
        int slot0 = p.is_swa ? (t_base % p.max_ctx) : t_base;
        bool direct64 = (!p.is_q8kv) && (rem >= 64) && (!p.is_swa || slot0 + 64 <= p.max_ctx);
        if (direct64) {
            bool all_in_swa = (!p.is_swa) || (pos0 + max_dep - t_base < p.swa_window);
            bool no_rel = (pos0 - (t_base + 63) >= p.rel_extent);
            auto acc_s = op_qk64.template get_destination_cooperative_tensor<nax_unqual_t<decltype(tQ)>, nax_unqual_t<decltype(tKc)>, float>();
            auto sKc = tKc.slice(0, slot0);
            op_qk64.run(tQ, sKc, acc_s);
            acc_s.store(tS64);
            int rb_d0 = pos0 - (t_base + 63);
            int rb_span = max_dep + 64;
            bool use_sm_rb = (!no_rel) && (rb_span <= 80);
            if (use_sm_rb) {
                const device float4* rb4 = reinterpret_cast<const device float4*>(rel_bias);
                for (int idx4 = int(tid); idx4 < rb_span * 4; idx4 += 64) {
                    int rd = idx4 >> 2;
                    int c4 = idx4 & 3;
                    int dval = rb_d0 + rd;
                    threadgroup half4* dst_rb = reinterpret_cast<threadgroup half4*>(sm_rb + rd * 16 + c4 * 4);
                    *dst_rb = (dval >= 0 && dval < p.rel_extent) ? half4(rb4[ulong(dval) * 4ul + ulong(c4)]) : half4(0.0h);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            half p_reg0[8], p_reg1[8];
            bool local_rescale = false;
            int c0 = int(lane);
            int c1 = c0 + 32;
            if (no_rel && all_in_swa) {
                for (int r = 0; r < 8; ++r) {
                    int row = rbase + r;
                    if (row >= p.B) {
                        p_reg0[r] = half(0.0h);
                        p_reg1[r] = half(0.0h);
                        if (lane == 0u) sm_eo[row] = 1.0f;
                        continue;
                    }
                    float sk = sm_sk[row];
                    float sc0 = sm_sp.s[row * 64 + c0] * q_scale - sk;
                    float sc1 = sm_sp.s[row * 64 + c1] * q_scale - sk;
                    float mt = simd_max(fmax(sc0, sc1));
                    float m_old = sm_m[row];
                    float m_new = fmax(m_old, mt);
                    float eo = (m_new > m_old) ? exp2(m_old - m_new) : 1.0f;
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
                for (int r = 0; r < 8; ++r) {
                    int row = rbase + r;
                    if (row >= p.B) {
                        p_reg0[r] = half(0.0h);
                        p_reg1[r] = half(0.0h);
                        if (lane == 0u) sm_eo[row] = 1.0f;
                        continue;
                    }
                    int q_pos = pos0 + sm_dep[row];
                    int d0 = q_pos - (t_base + c0);
                    int d1 = q_pos - (t_base + c1);
                    bool v0 = all_in_swa || (d0 < p.swa_window);
                    bool v1 = all_in_swa || (d1 < p.swa_window);
                    float sk = sm_sk[row];
                    float sc0 = -1e30f, sc1 = -1e30f;
                    const threadgroup half4* rh = reinterpret_cast<const threadgroup half4*>(sm_r + row * 16);
                    half4 rh0 = rh[0], rh1 = rh[1], rh2 = rh[2], rh3 = rh[3];
                    if (v0) {
                        sc0 = sm_sp.s[row * 64 + c0] * q_scale - sk;
                        if (!no_rel && d0 >= 0 && d0 < p.rel_extent) {
                            if (use_sm_rb) {
                                const threadgroup half4* rb = reinterpret_cast<const threadgroup half4*>(sm_rb + (d0 - rb_d0) * 16);
                                half4 rs = fma(rh0, rb[0], fma(rh1, rb[1], fma(rh2, rb[2], rh3 * rb[3])));
                                half2 rs2 = rs.xy + rs.zw;
                                sc0 += float(rs2.x + rs2.y);
                            } else {
                                const device float4* rb = reinterpret_cast<const device float4*>(rel_bias + ulong(d0) * 16ul);
                                sc0 += dot(float4(rh0), rb[0]) + dot(float4(rh1), rb[1]) + dot(float4(rh2), rb[2]) + dot(float4(rh3), rb[3]);
                            }
                        }
                    }
                    if (v1) {
                        sc1 = sm_sp.s[row * 64 + c1] * q_scale - sk;
                        if (!no_rel && d1 >= 0 && d1 < p.rel_extent) {
                            if (use_sm_rb) {
                                const threadgroup half4* rb = reinterpret_cast<const threadgroup half4*>(sm_rb + (d1 - rb_d0) * 16);
                                half4 rs = fma(rh0, rb[0], fma(rh1, rb[1], fma(rh2, rb[2], rh3 * rb[3])));
                                half2 rs2 = rs.xy + rs.zw;
                                sc1 += float(rs2.x + rs2.y);
                            } else {
                                const device float4* rb = reinterpret_cast<const device float4*>(rel_bias + ulong(d1) * 16ul);
                                sc1 += dot(float4(rh0), rb[0]) + dot(float4(rh1), rb[1]) + dot(float4(rh2), rb[2]) + dot(float4(rh3), rb[3]);
                            }
                        }
                    }
                    float mt = simd_max(fmax(sc0, sc1));
                    float m_old = sm_m[row];
                    float m_new = fmax(m_old, mt);
                    float eo = (m_new > m_old) ? exp2(m_old - m_new) : 1.0f;
                    if (eo != 1.0f) local_rescale = true;
                    float pv0 = v0 ? exp2(sc0 - m_new) : 0.0f;
                    float pv1 = v1 ? exp2(sc1 - m_new) : 0.0f;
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
                sm_sp.p[(rbase + r) * 64 + c0] = p_reg0[r];
                sm_sp.p[(rbase + r) * 64 + c1] = p_reg1[r];
            }
            if ((sm_any[0] | sm_any[1]) != 0) {
                for (ushort e = 0; e < acc_o.get_capacity(); ++e) {
                    if (!acc_o.is_valid_element(e)) continue;
                    acc_o[e] *= sm_eo[int(acc_o.get_multidimensional_index(e)[1])];
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            auto sVc = tVc.slice(0, slot0);
            op_pv64.run(tP64, sVc, acc_o);
            threadgroup_barrier(mem_flags::mem_threadgroup);
            t_base += 64;
            continue;
        }

        int n_tile = min(32, rem);
        bool all_in_swa = (!p.is_swa) || (pos0 + max_dep - t_base < p.swa_window);
        bool no_rel = (pos0 - (t_base + n_tile - 1) >= p.rel_extent);
        bool direct = (!p.is_q8kv) && (n_tile == 32) && (!p.is_swa || slot0 + 32 <= p.max_ctx);
        auto acc_s = op_qk32.template get_destination_cooperative_tensor<nax_unqual_t<decltype(tQ)>, nax_unqual_t<decltype(tKc)>, float>();
        if (direct) {
            auto sKc = tKc.slice(0, slot0);
            op_qk32.run(tQ, sKc, acc_s);
        } else {
            for (int idx4 = int(tid); idx4 < 32 * 32; idx4 += 64) {
                int kt = idx4 >> 5;
                int c4 = idx4 & 31;
                threadgroup half4* dk = reinterpret_cast<threadgroup half4*>(sm_kv + kt * 128 + c4 * 4);
                if (kt < n_tile) {
                    int tk = t_base + kt;
                    int slot = p.is_swa ? (tk % p.max_ctx) : tk;
                    *dk = p.is_q8kv ? (half4(kc_q8[ulong(slot) * 32ul + ulong(c4)]) * ks_base[slot]) : kc_f16[ulong(slot) * 32ul + ulong(c4)];
                } else {
                    *dk = half4(0.0h);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            op_qk32.run(tQ, tKV, acc_s);
        }
        acc_s.store(tS32);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        half p_reg[8];
        bool local_rescale = false;
        for (int r = 0; r < 8; ++r) {
            int row = rbase + r;
            if (row >= p.B) {
                p_reg[r] = half(0.0h);
                if (lane == 0u) sm_eo[row] = 1.0f;
                continue;
            }
            bool valid = (int(lane) < n_tile);
            int dist = pos0 + sm_dep[row] - (t_base + int(lane));
            if (!all_in_swa && valid && dist >= p.swa_window) valid = false;
            float sc = -1e30f;
            if (valid) {
                sc = sm_sp.s[row * 32 + int(lane)] * q_scale - sm_sk[row];
                if (!no_rel && dist >= 0 && dist < p.rel_extent) {
                    const threadgroup half4* rh = reinterpret_cast<const threadgroup half4*>(sm_r + row * 16);
                    const device float4* rb = reinterpret_cast<const device float4*>(rel_bias + ulong(dist) * 16ul);
                    sc += dot(float4(rh[0]), rb[0]) + dot(float4(rh[1]), rb[1]) + dot(float4(rh[2]), rb[2]) + dot(float4(rh[3]), rb[3]);
                }
            }
            float mt = simd_max(sc);
            float m_old = sm_m[row];
            float m_new = fmax(m_old, mt);
            float eo = (m_new > m_old) ? exp2(m_old - m_new) : 1.0f;
            if (eo != 1.0f) local_rescale = true;
            float pv = valid ? exp2(sc - m_new) : 0.0f;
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
        for (int r = 0; r < 8; ++r) sm_sp.p[(rbase + r) * 32 + int(lane)] = p_reg[r];
        if ((sm_any[0] | sm_any[1]) != 0) {
            for (ushort e = 0; e < acc_o.get_capacity(); ++e) {
                if (!acc_o.is_valid_element(e)) continue;
                acc_o[e] *= sm_eo[int(acc_o.get_multidimensional_index(e)[1])];
            }
        }
        if (!direct) {
            for (int idx4 = int(tid); idx4 < 32 * 32; idx4 += 64) {
                int kt = idx4 >> 5;
                int c4 = idx4 & 31;
                threadgroup half4* dv = reinterpret_cast<threadgroup half4*>(sm_kv + kt * 128 + c4 * 4);
                if (kt < n_tile) {
                    int tk = t_base + kt;
                    int slot = p.is_swa ? (tk % p.max_ctx) : tk;
                    *dv = p.is_q8kv ? (half4(vc_q8[ulong(slot) * 32ul + ulong(c4)]) * vs_base[slot]) : vc_f16[ulong(slot) * 32ul + ulong(c4)];
                } else {
                    *dv = half4(0.0h);
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (direct) {
            auto sVc = tVc.slice(0, slot0);
            op_pv32.run(tP32, sVc, acc_o);
        } else {
            op_pv32.run(tP32, tKV, acc_o);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        t_base += n_tile;
    }

    for (int idx4 = int(tid); idx4 < 32 * 32; idx4 += 64) {
        int kt = idx4 >> 5;
        int c4 = idx4 & 31;
        threadgroup half4* dk = reinterpret_cast<threadgroup half4*>(sm_kv + kt * 128 + c4 * 4);
        if (kt < p.B) {
            int slot = p.is_swa ? ((pos0 + kt) % p.max_ctx) : (pos0 + kt);
            *dk = p.is_q8kv ? (half4(kc_q8[ulong(slot) * 32ul + ulong(c4)]) * ks_base[slot]) : kc_f16[ulong(slot) * 32ul + ulong(c4)];
        } else {
            *dk = half4(0.0h);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    auto acc_s = op_qk32.template get_destination_cooperative_tensor<nax_unqual_t<decltype(tQ)>, nax_unqual_t<decltype(tKV)>, float>();
    op_qk32.run(tQ, tKV, acc_s);
    acc_s.store(tS32);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    half p_reg[8];
    bool local_rescale = false;
    int dj = (int(lane) < p.B) ? sm_dep[lane] : 0;
    uint bit = (int(lane) < p.B) ? (1u << uint(lane)) : 0u;
    for (int r = 0; r < 8; ++r) {
        int row = rbase + r;
        if (row >= p.B) {
            p_reg[r] = half(0.0h);
            if (lane == 0u) sm_eo[row] = 1.0f;
            continue;
        }
        bool valid = (int(lane) < p.B) && ((sm_anc[row] & bit) != 0u);
        float sc = -1e30f;
        if (valid) {
            sc = sm_sp.s[row * 32 + int(lane)] * q_scale - sm_sk[row];
            int dist = sm_dep[row] - dj;
            if (dist >= 0 && dist < p.rel_extent) {
                const device float4* rb = reinterpret_cast<const device float4*>(rel_bias + ulong(dist) * 16ul);
                const threadgroup half4* rh = reinterpret_cast<const threadgroup half4*>(sm_r + row * 16);
                sc += dot(float4(rh[0]), rb[0]) + dot(float4(rh[1]), rb[1]) + dot(float4(rh[2]), rb[2]) + dot(float4(rh[3]), rb[3]);
            }
        }
        float mt = simd_max(sc);
        float m_old = sm_m[row];
        float m_new = fmax(m_old, mt);
        float eo = (m_new > m_old) ? exp2(m_old - m_new) : 1.0f;
        if (eo != 1.0f) local_rescale = true;
        float pv = valid ? exp2(sc - m_new) : 0.0f;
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
    for (int r = 0; r < 8; ++r) sm_sp.p[(rbase + r) * 32 + int(lane)] = p_reg[r];
    if ((sm_any[0] | sm_any[1]) != 0) {
        for (ushort e = 0; e < acc_o.get_capacity(); ++e) {
            if (!acc_o.is_valid_element(e)) continue;
            acc_o[e] *= sm_eo[int(acc_o.get_multidimensional_index(e)[1])];
        }
    }
    for (int idx4 = int(tid); idx4 < 32 * 32; idx4 += 64) {
        int kt = idx4 >> 5;
        int c4 = idx4 & 31;
        threadgroup half4* dv = reinterpret_cast<threadgroup half4*>(sm_kv + kt * 128 + c4 * 4);
        if (kt < p.B) {
            int slot = p.is_swa ? ((pos0 + kt) % p.max_ctx) : (pos0 + kt);
            *dv = p.is_q8kv ? (half4(vc_q8[ulong(slot) * 32ul + ulong(c4)]) * vs_base[slot]) : vc_f16[ulong(slot) * 32ul + ulong(c4)];
        } else {
            *dv = half4(0.0h);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    op_pv32.run(tP32, tKV, acc_o);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (p.out_q8 == 2) {
        device half* oh = reinterpret_cast<device half*>(out_buf);
        for (ushort e = 0; e < acc_o.get_capacity(); ++e) {
            if (!acc_o.is_valid_element(e)) continue;
            auto ix = acc_o.get_multidimensional_index(e);
            int d = int(ix[0]);
            int bt = int(ix[1]);
            if (bt < p.B && d < 128) {
                float v = float(acc_o[e]) / sm_l[bt];
                if (p.has_gate) {
                    float g = gate[ulong(bt) * ulong(q_dim) + ulong(h) * 128ul + ulong(d)];
                    v /= (1.0f + exp(-g));
                }
                oh[ulong(bt) * ulong(q_dim) + ulong(h) * 128ul + ulong(d)] = half(v);
            }
        }
    } else {
        device float* of = reinterpret_cast<device float*>(out_buf);
        for (ushort e = 0; e < acc_o.get_capacity(); ++e) {
            if (!acc_o.is_valid_element(e)) continue;
            auto ix = acc_o.get_multidimensional_index(e);
            int d = int(ix[0]);
            int bt = int(ix[1]);
            if (bt < p.B && d < 128) {
                float v = float(acc_o[e]) / sm_l[bt];
                if (p.has_gate) {
                    float g = gate[ulong(bt) * ulong(q_dim) + ulong(h) * 128ul + ulong(d)];
                    v /= (1.0f + exp(-g));
                }
                of[ulong(bt) * ulong(q_dim) + ulong(h) * 128ul + ulong(d)] = v;
            }
        }
    }
}
