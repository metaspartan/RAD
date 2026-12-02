struct NaxAttnSplitKParams {
    int n_head;
    int n_head_kv;
    int dh;
    int d_rel;
    int rel_extent;
    int swa_window;
    int is_swa;
    int max_ctx;
    int B;
    int has_gate;
    int is_q8kv;
    int out_q8;
    int n_splits;
    int is_tree;
};

union NaxAttnSP16 {
    float s[16 * 32];
    half p[16 * 32];
};

union NaxAttnSP32 {
    float s[32 * 32];
    half p[32 * 32];
};

union NaxAttnSP64 {
    float s[32 * 64];
    int si[32 * 64];
    half p[32 * 64];
};

struct NaxDsparkAttnSplitKParams {
    int K_len;
    int n_head;
    int n_head_kv;
    int dh;
    int swa_window;
    int is_swa;
    int max_ctx;
    int out_q8;
    int n_splits;
};

kernel void mtl_nax_attn_tree_splitk(
    const device float* Q [[buffer(0)]],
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
    ushort sg [[simdgroup_index_in_threadgroup]]
) {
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
        for (int r = int(sg); r < 32; r += 4) {
            int g = row_base + r;
            if (g < total_rows) {
                int qh = g / p.B;
                int bt = g - qh * p.B;
                int h = kv_h * 3 + qh;
                ulong idx = (ulong(bt) * ulong(p.n_head) + ulong(h)) * ulong(p.n_splits) + ulong(sp);
                if (lane == 0u) { sk_m[idx] = -1e30f; sk_l[idx] = 0.0f; }
                reinterpret_cast<device float4*>(sk_o + idx * 128ul)[lane] = float4(0.0f);
            }
        }
        return;
    }

    constexpr float LOG2E = 1.44269504f;
    float q_scale = rsqrt(float(p.dh)) * LOG2E;
    int q_dim = p.n_head * p.dh;
    int r_dim = p.n_head * p.d_rel;

    threadgroup half sm_q[32 * 128];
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

    for (int idx4 = int(tid); idx4 < 32 * 32; idx4 += 128) {
        int r = idx4 >> 5;
        int c4 = idx4 & 31;
        int g = row_base + r;
        threadgroup half4* dst = reinterpret_cast<threadgroup half4*>(sm_q + r * 128 + c4 * 4);
        if (g < total_rows) {
            int qh = g / p.B;
            int bt = g - qh * p.B;
            int h = kv_h * 3 + qh;
            const device float4* src = reinterpret_cast<const device float4*>(Q + ulong(bt) * ulong(q_dim) + ulong(h) * 128ul);
            *dst = half4(src[c4]);
        } else {
            *dst = half4(0.0h);
        }
    }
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

    tensor<threadgroup half, dextents<int, 2>, tensor_inline> tQ(sm_q, dextents<int, 2>(128, 32));
    tensor<threadgroup half, dextents<int, 2>, tensor_inline> tKV(sm_kv, dextents<int, 2>(128, 32));
    tensor<device half, dextents<int, 2>, tensor_inline> tKc(kc_h, dextents<int, 2>(128, p.max_ctx));
    tensor<device half, dextents<int, 2>, tensor_inline> tVc(vc_h, dextents<int, 2>(128, p.max_ctx));
    tensor<threadgroup float, dextents<int, 2>, tensor_inline> tS32(sm_sp.s, dextents<int, 2>(32, 32));
    tensor<threadgroup half, dextents<int, 2>, tensor_inline> tP32(sm_sp.p, dextents<int, 2>(32, 32));
    tensor<threadgroup float, dextents<int, 2>, tensor_inline> tS64(sm_sp.s, dextents<int, 2>(64, 32));
    tensor<threadgroup half, dextents<int, 2>, tensor_inline> tP64(sm_sp.p, dextents<int, 2>(64, 32));

    constexpr auto desc_qk32 = matmul2d_descriptor(32, 32, 128, false, true, false, matmul2d_descriptor::mode::multiply);
    matmul2d<desc_qk32, execution_simdgroups<4>> op_qk32;
    constexpr auto desc_pv32 = matmul2d_descriptor(32, 128, 32, false, false, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc_pv32, execution_simdgroups<4>> op_pv32;
    constexpr auto desc_qk64 = matmul2d_descriptor(32, 64, 128, false, true, false, matmul2d_descriptor::mode::multiply);
    matmul2d<desc_qk64, execution_simdgroups<4>> op_qk64;
    constexpr auto desc_pv64 = matmul2d_descriptor(32, 128, 64, false, false, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc_pv64, execution_simdgroups<4>> op_pv64;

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
            for (int r = 0; r < 8; ++r) {
                int row = rbase + r;
                int bt = sm_row_bt[row];
                if (bt < 0) {
                    p_reg0[r] = half(0.0h);
                    p_reg1[r] = half(0.0h);
                    if (lane == 0u) sm_eo[row] = 1.0f;
                    continue;
                }
                int dist0 = pos0 + sm_dep[bt] - (t_base + c0);
                int dist1 = dist0 - 32;
                bool v0 = all_in_swa || (dist0 < p.swa_window);
                bool v1 = all_in_swa || (dist1 < p.swa_window);
                float sc0 = -1e30f, sc1 = -1e30f;
                if (v0) {
                    sc0 = sm_sp.s[row * 64 + c0] * q_scale - sm_sk[row];
                    if (!no_rel && dist0 >= 0 && dist0 < p.rel_extent) {
                        const threadgroup half4* rh = reinterpret_cast<const threadgroup half4*>(&sm_r[row * 16]);
                        if (use_sm_rb) {
                            const threadgroup half4* rb = reinterpret_cast<const threadgroup half4*>(&sm_rb[(dist0 - rb_d0) * 16]);
                            sc0 += dot(float4(rh[0]), float4(rb[0])) + dot(float4(rh[1]), float4(rb[1])) + dot(float4(rh[2]), float4(rb[2])) + dot(float4(rh[3]), float4(rb[3]));
                        } else {
                            const device float4* rb = reinterpret_cast<const device float4*>(rel_bias + ulong(dist0) * 16ul);
                            sc0 += dot(float4(rh[0]), rb[0]) + dot(float4(rh[1]), rb[1]) + dot(float4(rh[2]), rb[2]) + dot(float4(rh[3]), rb[3]);
                        }
                    }
                }
                if (v1) {
                    sc1 = sm_sp.s[row * 64 + c1] * q_scale - sm_sk[row];
                    if (!no_rel && dist1 >= 0 && dist1 < p.rel_extent) {
                        const threadgroup half4* rh = reinterpret_cast<const threadgroup half4*>(&sm_r[row * 16]);
                        if (use_sm_rb) {
                            const threadgroup half4* rb = reinterpret_cast<const threadgroup half4*>(&sm_rb[(dist1 - rb_d0) * 16]);
                            sc1 += dot(float4(rh[0]), float4(rb[0])) + dot(float4(rh[1]), float4(rb[1])) + dot(float4(rh[2]), float4(rb[2])) + dot(float4(rh[3]), float4(rb[3]));
                        } else {
                            const device float4* rb = reinterpret_cast<const device float4*>(rel_bias + ulong(dist1) * 16ul);
                            sc1 += dot(float4(rh[0]), rb[0]) + dot(float4(rh[1]), rb[1]) + dot(float4(rh[2]), rb[2]) + dot(float4(rh[3]), rb[3]);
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
                        half ks = ks_base[slot];
                        *dk = half4(kc_q8[ulong(slot) * 32ul + ulong(c4)]) * ks;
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
        int rb_d0 = pos0 - (t_base + n_tile - 1);
        int rb_span = max_dep + n_tile;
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
                    const threadgroup half4* rh = reinterpret_cast<const threadgroup half4*>(&sm_r[row * 16]);
                    if (use_sm_rb) {
                        const threadgroup half4* rb = reinterpret_cast<const threadgroup half4*>(&sm_rb[(dist - rb_d0) * 16]);
                        sc += dot(float4(rh[0]), float4(rb[0])) + dot(float4(rh[1]), float4(rb[1])) + dot(float4(rh[2]), float4(rb[2])) + dot(float4(rh[3]), float4(rb[3]));
                    } else {
                        const device float4* rb = reinterpret_cast<const device float4*>(rel_bias + ulong(dist) * 16ul);
                        sc += dot(float4(rh[0]), rb[0]) + dot(float4(rh[1]), rb[1]) + dot(float4(rh[2]), rb[2]) + dot(float4(rh[3]), rb[3]);
                    }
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
                        half vs = vs_base[slot];
                        *dv = half4(vc_q8[ulong(slot) * 32ul + ulong(c4)]) * vs;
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
                    half ks = ks_base[slot];
                    *dk = half4(kc_q8[ulong(slot) * 32ul + ulong(c4)]) * ks;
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
                    const threadgroup half4* rh = reinterpret_cast<const threadgroup half4*>(&sm_r[row * 16]);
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
                    half vs = vs_base[slot];
                    *dv = half4(vc_q8[ulong(slot) * 32ul + ulong(c4)]) * vs;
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

struct NaxKvConvStoreParams {
    int B;
    int n_users;
    int K_len;
    int is_swa;
    int n_head;
    int n_head_kv;
    int dh;
    int d_rel;
    int max_ctx;
    int has_dyn;
    int has_snap;
    int is_q8kv;
    int is_multi;
    float qk_thresh;
    float rel_thresh;
    float log_floor;
    float log_alpha;
};

inline void nax_q8kv_quantize_store_128(float v0, float v1, float v2, float v3, uint lane, device char* dst, device half* sc_dst) {
    float mx = fmax(fmax(fabs(v0), fabs(v1)), fmax(fabs(v2), fabs(v3)));
    mx = simd_max(mx);
    float sc = mx * (1.0f / 127.0f);
    float inv = (mx > 1e-8f) ? (127.0f / mx) : 0.0f;
    dst[lane] = char(clamp(int(rint(v0 * inv)), -127, 127));
    dst[lane + 32u] = char(clamp(int(rint(v1 * inv)), -127, 127));
    dst[lane + 64u] = char(clamp(int(rint(v2 * inv)), -127, 127));
    dst[lane + 96u] = char(clamp(int(rint(v3 * inv)), -127, 127));
    if (lane == 0u) *sc_dst = half(sc);
}

kernel void mtl_nax_kv_conv_qkvr_store_tree_h16(
    device float* Q [[buffer(0)]],
    const device float* K_raw [[buffer(1)]],
    const device float* V_raw [[buffer(2)]],
    device float* R [[buffer(3)]],
    const device float* k_conv_w [[buffer(4)]],
    const device float* v_conv_w [[buffer(5)]],
    const device float* k_dyn [[buffer(6)]],
    const device float* v_dyn [[buffer(7)]],
    const device float* k_hist [[buffer(8)]],
    const device float* v_hist [[buffer(9)]],
    device float* k_snap [[buffer(10)]],
    device float* v_snap [[buffer(11)]],
    const device float* q_clip [[buffer(12)]],
    const device float* rel_clip [[buffer(13)]],
    device uchar* k_cache [[buffer(14)]],
    device uchar* v_cache [[buffer(15)]],
    device half* k_scale [[buffer(16)]],
    device half* v_scale [[buffer(17)]],
    const device int* d_pos0 [[buffer(18)]],
    const device int* tree_parent [[buffer(19)]],
    const device int* tree_depth [[buffer(20)]],
    device half* Q_h16 [[buffer(21)]],
    constant NaxKvConvStoreParams& p [[buffer(22)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_threadgroup]]
) {
    int bid = int(tgid);
    int q_dim = p.n_head * p.dh;
    int kv_dim = p.n_head_kv * p.dh;
    int r_dim = p.n_head * p.d_rel;
    int dyn_dim = p.n_head_kv * 4;
    int total_q = p.n_head * p.B;

    if (bid < total_q) {
        int h = bid / p.B;
        int t = bid % p.B;
        int pos = (*d_pos0) + tree_depth[t];
        float tau = 1.0f;
        if (!p.is_swa) {
            float ratio = fmax(1.0f, (float(pos) + 1.0f) / p.log_floor);
            tau = 1.0f + p.log_alpha * log(ratio);
        }
        const device float* qch = q_clip + ulong(h) * ulong(p.dh);
        device float* qh_ptr = Q + ulong(t) * ulong(q_dim) + ulong(h) * ulong(p.dh);
        float q0 = qh_ptr[lane] * qch[lane];
        float q1 = qh_ptr[lane + 32u] * qch[lane + 32u];
        float q2 = qh_ptr[lane + 64u] * qch[lane + 64u];
        float q3 = qh_ptr[lane + 96u] * qch[lane + 96u];
        float ss = simd_sum(q0 * q0 + q1 * q1 + q2 * q2 + q3 * q3);
        float fac = fmin(1.0f, p.qk_thresh / (sqrt(ss) + 1e-6f)) * tau;

        int kv_h = h / 3;
        int qh = h - kv_h * 3;
        int row_stride = ((3 * p.B + 31) >> 5) << 5;
        int row = qh * p.B + t;
        device half* dst_h = Q_h16 + ulong(kv_h * row_stride + row) * 128ul;
        dst_h[lane] = half(q0 * fac);
        dst_h[lane + 32u] = half(q1 * fac);
        dst_h[lane + 64u] = half(q2 * fac);
        dst_h[lane + 96u] = half(q3 * fac);
        if (qh == 0 && t == 0) {
            for (int rr = 3 * p.B; rr < row_stride; ++rr) {
                device half* zp = Q_h16 + ulong(kv_h * row_stride + rr) * 128ul;
                zp[lane] = half(0.0h);
                zp[lane + 32u] = half(0.0h);
                zp[lane + 64u] = half(0.0h);
                zp[lane + 96u] = half(0.0h);
            }
        }

        device float* rh = R + ulong(t) * ulong(r_dim) + ulong(h) * ulong(p.d_rel);
        const device float* rch = rel_clip + ulong(h) * ulong(p.d_rel);
        float rv = (int(lane) < p.d_rel) ? (rh[lane] * rch[lane]) : 0.0f;
        float rfac = fmin(1.0f, p.rel_thresh / (sqrt(simd_sum(rv * rv)) + 1e-6f)) * tau;
        if (int(lane) < p.d_rel) rh[lane] = rv * rfac;
    } else {
        int kv_bid = bid - total_q;
        int kh_idx = kv_bid / p.B;
        int t = kv_bid % p.B;
        int pos_tmp = (*d_pos0) + t;
        int slot = p.is_swa ? (pos_tmp % p.max_ctx) : pos_tmp;
        float sc = p.has_dyn ? rsqrt(9.0f) : rsqrt(5.0f);
        float kd0 = 0, kd1 = 0, kd2 = 0, kd3 = 0;
        float vd0 = 0, vd1 = 0, vd2 = 0, vd3 = 0;
        if (p.has_dyn) {
            const device float* dk = k_dyn + ulong(t) * ulong(dyn_dim) + ulong(kh_idx) * 4ul;
            const device float* dv = v_dyn + ulong(t) * ulong(dyn_dim) + ulong(kh_idx) * 4ul;
            kd0 = dk[0]; kd1 = dk[1]; kd2 = dk[2]; kd3 = dk[3];
            vd0 = dv[0]; vd1 = dv[1]; vd2 = dv[2]; vd3 = dv[3];
        }
        int p1 = tree_parent[t];
        int p2 = (p1 >= 0) ? tree_parent[p1] : -1;
        int p3 = (p2 >= 0) ? tree_parent[p2] : -1;
        ulong kvd = ulong(kv_dim);
        ulong kv3 = kvd * 3ul;
        float kv_v[4], vv_v[4];
        float kss = 0.0f, vss = 0.0f;
        for (int q = 0; q < 4; ++q) {
            int c = kh_idx * p.dh + int(lane) + q * 32;
            const device float* khc = k_hist + ulong(c) * 3ul;
            const device float* vhc = v_hist + ulong(c) * 3ul;
            float kx = K_raw[ulong(t) * kvd + ulong(c)];
            float kh2 = (p1 >= 0) ? K_raw[ulong(p1) * kvd + ulong(c)] : khc[2];
            float kh1 = (p2 >= 0) ? K_raw[ulong(p2) * kvd + ulong(c)] : ((p1 >= 0) ? khc[2] : khc[1]);
            float kh0 = (p3 >= 0) ? K_raw[ulong(p3) * kvd + ulong(c)] : ((p2 >= 0) ? khc[2] : ((p1 >= 0) ? khc[1] : khc[0]));
            const device float* kwc = k_conv_w + ulong(c) * 4ul;
            float kacc = kwc[0] * kh0 + kwc[1] * kh1 + kwc[2] * kh2 + kwc[3] * kx;
            if (p.has_dyn) kacc += kd0 * kx + kd1 * kh2 + kd2 * kh1 + kd3 * kh0;
            float kout = (kx + kacc) * sc;
            kv_v[q] = kout;
            kss = fma(kout, kout, kss);

            float vx = V_raw[ulong(t) * kvd + ulong(c)];
            float vh2 = (p1 >= 0) ? V_raw[ulong(p1) * kvd + ulong(c)] : vhc[2];
            float vh1 = (p2 >= 0) ? V_raw[ulong(p2) * kvd + ulong(c)] : ((p1 >= 0) ? vhc[2] : vhc[1]);
            float vh0 = (p3 >= 0) ? V_raw[ulong(p3) * kvd + ulong(c)] : ((p2 >= 0) ? vhc[2] : ((p1 >= 0) ? vhc[1] : vhc[0]));
            const device float* vwc = v_conv_w + ulong(c) * 4ul;
            float vacc = vwc[0] * vh0 + vwc[1] * vh1 + vwc[2] * vh2 + vwc[3] * vx;
            if (p.has_dyn) vacc += vd0 * vx + vd1 * vh2 + vd2 * vh1 + vd3 * vh0;
            float vout = (vx + vacc) * sc;
            vv_v[q] = vout;
            vss = fma(vout, vout, vss);

            if (p.has_snap) {
                device float* ks = k_snap + ulong(t) * kv3 + ulong(c) * 3ul;
                ks[0] = kh1; ks[1] = kh2; ks[2] = kx;
                device float* vs = v_snap + ulong(t) * kv3 + ulong(c) * 3ul;
                vs[0] = vh1; vs[1] = vh2; vs[2] = vx;
            }
        }
        float kfac = fmin(1.0f, p.qk_thresh / (sqrt(simd_sum(kss)) + 1e-6f));
        float vinv = rsqrt(simd_sum(vss) / float(p.dh) + 1e-6f);
        ulong slot_idx = ulong(kh_idx) * ulong(p.max_ctx) + ulong(slot);
        if (p.is_q8kv) {
            device char* kcd = reinterpret_cast<device char*>(k_cache) + slot_idx * ulong(p.dh);
            device char* vcd = reinterpret_cast<device char*>(v_cache) + slot_idx * ulong(p.dh);
            nax_q8kv_quantize_store_128(kv_v[0] * kfac, kv_v[1] * kfac, kv_v[2] * kfac, kv_v[3] * kfac, lane, kcd, k_scale + slot_idx);
            nax_q8kv_quantize_store_128(vv_v[0] * vinv, vv_v[1] * vinv, vv_v[2] * vinv, vv_v[3] * vinv, lane, vcd, v_scale + slot_idx);
        } else {
            device half* kch = reinterpret_cast<device half*>(k_cache) + slot_idx * ulong(p.dh);
            device half* vch = reinterpret_cast<device half*>(v_cache) + slot_idx * ulong(p.dh);
            for (int q = 0; q < 4; ++q) {
                int d = int(lane) + q * 32;
                kch[d] = half(kv_v[q] * kfac);
                vch[d] = half(vv_v[q] * vinv);
            }
        }
    }
}

kernel void mtl_nax_attn_tree_splitk_h16(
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
    ushort sg [[simdgroup_index_in_threadgroup]]
) {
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
        for (int r = int(sg); r < 32; r += 4) {
            int g = row_base + r;
            if (g < total_rows) {
                int qh = g / p.B;
                int bt = g - qh * p.B;
                int h = kv_h * 3 + qh;
                ulong idx = (ulong(bt) * ulong(p.n_head) + ulong(h)) * ulong(p.n_splits) + ulong(sp);
                if (lane == 0u) { sk_m[idx] = -1e30f; sk_l[idx] = 0.0f; }
                reinterpret_cast<device float4*>(sk_o + idx * 128ul)[lane] = float4(0.0f);
            }
        }
        return;
    }

    constexpr float LOG2E = 1.44269504f;
    float q_scale = rsqrt(float(p.dh)) * LOG2E;
    int r_dim = p.n_head * p.d_rel;
    int row_stride = ((3 * p.B + 31) >> 5) << 5;

    threadgroup half sm_kv[32 * 128];
    threadgroup NaxAttnSP32 sm_sp;
    threadgroup half sm_r[32 * 16];
    threadgroup half sm_rb[48 * 16];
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
    tensor<threadgroup float, dextents<int, 2>, tensor_inline> tS(sm_sp.s, dextents<int, 2>(32, 32));
    tensor<threadgroup half, dextents<int, 2>, tensor_inline> tP(sm_sp.p, dextents<int, 2>(32, 32));

    constexpr auto desc_qk = matmul2d_descriptor(32, 32, 128, false, true, false, matmul2d_descriptor::mode::multiply);
    matmul2d<desc_qk, execution_simdgroups<4>> op_qk;
    constexpr auto desc_pv = matmul2d_descriptor(32, 128, 32, false, false, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc_pv, execution_simdgroups<4>> op_pv;

    auto acc_o = op_pv.template get_destination_cooperative_tensor<nax_unqual_t<decltype(tP)>, nax_unqual_t<decltype(tVc)>, float>();
    for (ushort e = 0; e < acc_o.get_capacity(); ++e) acc_o[e] = 0.0f;

    int rbase = int(sg) * 8;
    for (int t_base = t_lo; t_base < t_hi; t_base += 32) {
        int n_tile = min(32, t_hi - t_base);
        bool all_in_swa = (!p.is_swa) || (pos0 + max_dep - t_base < p.swa_window);
        bool no_rel = (pos0 - (t_base + n_tile - 1) >= p.rel_extent);
        int slot0 = p.is_swa ? (t_base % p.max_ctx) : t_base;
        bool direct = (!p.is_q8kv) && (n_tile == 32) && (!p.is_swa || slot0 + 32 <= p.max_ctx);

        auto acc_s = op_qk.template get_destination_cooperative_tensor<nax_unqual_t<decltype(tQ)>, nax_unqual_t<decltype(tKc)>, float>();
        if (direct) {
            auto sKc = tKc.slice(0, slot0);
            op_qk.run(tQ, sKc, acc_s);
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
            op_qk.run(tQ, tKV, acc_s);
        }
        acc_s.store(tS);
        int rb_d0 = pos0 - (t_base + n_tile - 1);
        int rb_span = max_dep + n_tile;
        bool use_sm_rb = (!no_rel) && (rb_span <= 48);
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

        half p_reg[8];
        bool local_rescale = false;
        if (no_rel && all_in_swa) {
            bool lane_valid = (int(lane) < n_tile);
            for (int r = 0; r < 8; ++r) {
                int row = rbase + r;
                if (sm_row_bt[row] < 0) {
                    p_reg[r] = half(0.0h);
                    if (lane == 0u) sm_eo[row] = 1.0f;
                    continue;
                }
                float sc = lane_valid ? (sm_sp.s[row * 32 + int(lane)] * q_scale - sm_sk[row]) : -1e30f;
                float mt = simd_max(sc);
                float m_old = sm_m[row];
                float m_new = fmax(m_old, mt);
                float eo = (m_old > -1e29f) ? ((m_new > m_old) ? exp2(m_old - m_new) : 1.0f) : 0.0f;
                if (eo != 1.0f) local_rescale = true;
                float pv = (lane_valid && m_new > -1e29f) ? exp2(sc - m_new) : 0.0f;
                float lsum = simd_sum(pv);
                p_reg[r] = half(pv);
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
                        const threadgroup half4* rh = reinterpret_cast<const threadgroup half4*>(&sm_r[row * 16]);
                        if (use_sm_rb) {
                            const threadgroup half4* rb = reinterpret_cast<const threadgroup half4*>(&sm_rb[(dist - rb_d0) * 16]);
                            sc += dot(float4(rh[0]), float4(rb[0])) + dot(float4(rh[1]), float4(rb[1])) + dot(float4(rh[2]), float4(rb[2])) + dot(float4(rh[3]), float4(rb[3]));
                        } else {
                            const device float4* rb = reinterpret_cast<const device float4*>(rel_bias + ulong(dist) * 16ul);
                            sc += dot(float4(rh[0]), rb[0]) + dot(float4(rh[1]), rb[1]) + dot(float4(rh[2]), rb[2]) + dot(float4(rh[3]), rb[3]);
                        }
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
            op_pv.run(tP, sVc, acc_o);
        } else {
            op_pv.run(tP, tKV, acc_o);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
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
        auto acc_s = op_qk.template get_destination_cooperative_tensor<nax_unqual_t<decltype(tQ)>, nax_unqual_t<decltype(tKV)>, float>();
        op_qk.run(tQ, tKV, acc_s);
        acc_s.store(tS);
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
                    const threadgroup half4* rh = reinterpret_cast<const threadgroup half4*>(&sm_r[row * 16]);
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
        op_pv.run(tP, tKV, acc_o);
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
kernel void mtl_nax_dspark_attn_gqa_splitk(
    const device float* Q [[buffer(0)]],
    const device float* K_blk [[buffer(1)]],
    const device float* V_blk [[buffer(2)]],
    device half* kc_pool [[buffer(3)]],
    device half* vc_pool [[buffer(4)]],
    const device int* d_ctx_lens [[buffer(5)]],
    device float* sk_m [[buffer(6)]],
    device float* sk_l [[buffer(7)]],
    device float* sk_o [[buffer(8)]],
    constant NaxDsparkAttnSplitKParams& p [[buffer(9)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    ushort lane [[thread_index_in_simdgroup]],
    ushort sg [[simdgroup_index_in_threadgroup]]
) {
    int kv_h = int(tgid.x);
    int sp = int(tgid.z);
    if (kv_h >= p.n_head_kv || sp >= p.n_splits) return;

    int ctx_len = d_ctx_lens[0];
    int t_start = p.is_swa ? max(0, ctx_len - p.swa_window) : 0;
    int ctx_n = max(0, ctx_len - t_start);
    int chunk = (ctx_n + p.n_splits - 1) / p.n_splits;
    int c_lo = sp * chunk;
    int c_hi = min(ctx_n, c_lo + chunk);
    if (sp > 0 && c_lo >= c_hi) {
        int h = kv_h * 4 + int(sg);
        if (h < p.n_head) {
            for (int bt = 0; bt < p.K_len; ++bt) {
                ulong idx = (ulong(bt) * ulong(p.n_head) + ulong(h)) * ulong(p.n_splits) + ulong(sp);
                if (lane == 0u) { sk_m[idx] = -1e30f; sk_l[idx] = 0.0f; }
                reinterpret_cast<device float4*>(sk_o + idx * 128ul)[lane] = float4(0.0f);
            }
        }
        return;
    }

    constexpr float LOG2E = 1.44269504f;
    float q_scale = rsqrt(float(p.dh)) * LOG2E;
    int q_dim = p.n_head * p.dh;

    threadgroup half sm_q[32 * 128];
    threadgroup half sm_kv[32 * 128];
    threadgroup NaxAttnSP64 sm_sp;
    threadgroup float sm_m[32];
    threadgroup float sm_l[32];
    threadgroup float sm_eo[32];
    threadgroup int sm_any[4];

    for (int idx4 = int(tid); idx4 < 32 * 32; idx4 += 128) {
        int r = idx4 >> 5;
        int c4 = idx4 & 31;
        int qh = r >> 3;
        int bt = r & 7;
        int h = kv_h * 4 + qh;
        threadgroup half4* dst = reinterpret_cast<threadgroup half4*>(sm_q + r * 128 + c4 * 4);
        if (bt < p.K_len && h < p.n_head) {
            const device float4* src = reinterpret_cast<const device float4*>(Q + ulong(bt) * ulong(q_dim) + ulong(h) * 128ul);
            *dst = half4(src[c4]);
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

    device half* kc_h = kc_pool + ulong(kv_h) * ulong(p.max_ctx) * 128ul;
    device half* vc_h = vc_pool + ulong(kv_h) * ulong(p.max_ctx) * 128ul;
    const device half4* kc_h4 = reinterpret_cast<const device half4*>(kc_h);
    const device half4* vc_h4 = reinterpret_cast<const device half4*>(vc_h);

    tensor<threadgroup half, dextents<int, 2>, tensor_inline> tQ(sm_q, dextents<int, 2>(128, 32));
    tensor<threadgroup half, dextents<int, 2>, tensor_inline> tKV(sm_kv, dextents<int, 2>(128, 32));
    tensor<device half, dextents<int, 2>, tensor_inline> tKc(kc_h, dextents<int, 2>(128, p.max_ctx));
    tensor<device half, dextents<int, 2>, tensor_inline> tVc(vc_h, dextents<int, 2>(128, p.max_ctx));
    tensor<threadgroup float, dextents<int, 2>, tensor_inline> tS32(sm_sp.s, dextents<int, 2>(32, 32));
    tensor<threadgroup half, dextents<int, 2>, tensor_inline> tP32(sm_sp.p, dextents<int, 2>(32, 32));
    tensor<threadgroup float, dextents<int, 2>, tensor_inline> tS64(sm_sp.s, dextents<int, 2>(64, 32));
    tensor<threadgroup half, dextents<int, 2>, tensor_inline> tP64(sm_sp.p, dextents<int, 2>(64, 32));

    constexpr auto desc_qk32 = matmul2d_descriptor(32, 32, 128, false, true, false, matmul2d_descriptor::mode::multiply);
    matmul2d<desc_qk32, execution_simdgroups<4>> op_qk32;
    constexpr auto desc_pv32 = matmul2d_descriptor(32, 128, 32, false, false, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc_pv32, execution_simdgroups<4>> op_pv32;
    constexpr auto desc_qk64 = matmul2d_descriptor(32, 64, 128, false, true, false, matmul2d_descriptor::mode::multiply);
    matmul2d<desc_qk64, execution_simdgroups<4>> op_qk64;
    constexpr auto desc_pv64 = matmul2d_descriptor(32, 128, 64, false, false, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc_pv64, execution_simdgroups<4>> op_pv64;

    auto acc_o = op_pv64.template get_destination_cooperative_tensor<nax_unqual_t<decltype(tP64)>, nax_unqual_t<decltype(tVc)>, float>();
    for (ushort e = 0; e < acc_o.get_capacity(); ++e) acc_o[e] = 0.0f;

    int rbase = int(sg) * 8;
    int cb = c_lo;
    while (cb < c_hi) {
        int rem = c_hi - cb;
        int t0 = t_start + cb;
        int slot0 = p.is_swa ? (t0 % p.max_ctx) : t0;
        bool direct64 = (rem >= 64) && (!p.is_swa || slot0 + 64 <= p.max_ctx);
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
            for (int r = 0; r < 8; ++r) {
                int row = rbase + r;
                float sc0 = sm_sp.s[row * 64 + c0] * q_scale;
                float sc1 = sm_sp.s[row * 64 + c1] * q_scale;
                float mt = simd_max(fmax(sc0, sc1));
                float m_old = sm_m[row];
                float m_new = fmax(m_old, mt);
                float eo = (m_old > -1e29f) ? ((m_new > m_old) ? exp2(m_old - m_new) : 1.0f) : 0.0f;
                if (eo != 1.0f) local_rescale = true;
                float pv0 = (m_new > -1e29f) ? exp2(sc0 - m_new) : 0.0f;
                float pv1 = (m_new > -1e29f) ? exp2(sc1 - m_new) : 0.0f;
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
            auto sVc = tVc.slice(0, slot0);
            op_pv64.run(tP64, sVc, acc_o);
            threadgroup_barrier(mem_flags::mem_threadgroup);
            cb += 64;
            continue;
        }
        int n_tile = min(32, rem);
        bool direct = (n_tile == 32) && (!p.is_swa || slot0 + 32 <= p.max_ctx);

        auto acc_s = op_qk32.template get_destination_cooperative_tensor<nax_unqual_t<decltype(tQ)>, nax_unqual_t<decltype(tKc)>, float>();
        if (direct) {
            auto sKc = tKc.slice(0, slot0);
            op_qk32.run(tQ, sKc, acc_s);
        } else {
            for (int idx4 = int(tid); idx4 < 32 * 32; idx4 += 128) {
                int kt = idx4 >> 5;
                int c4 = idx4 & 31;
                threadgroup half4* dk = reinterpret_cast<threadgroup half4*>(sm_kv + kt * 128 + c4 * 4);
                if (kt < n_tile) {
                    int sl = p.is_swa ? ((t0 + kt) % p.max_ctx) : (t0 + kt);
                    *dk = kc_h4[ulong(sl) * 32ul + ulong(c4)];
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
            float sc = (int(lane) < n_tile) ? (sm_sp.s[row * 32 + int(lane)] * q_scale) : -1e30f;
            float mt = simd_max(sc);
            float m_old = sm_m[row];
            float m_new = fmax(m_old, mt);
            float eo = (m_old > -1e29f) ? ((m_new > m_old) ? exp2(m_old - m_new) : 1.0f) : 0.0f;
            if (eo != 1.0f) local_rescale = true;
            float pv = (int(lane) < n_tile && m_new > -1e29f) ? exp2(sc - m_new) : 0.0f;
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
            for (int idx4 = int(tid); idx4 < 32 * 32; idx4 += 128) {
                int kt = idx4 >> 5;
                int c4 = idx4 & 31;
                threadgroup half4* dv = reinterpret_cast<threadgroup half4*>(sm_kv + kt * 128 + c4 * 4);
                if (kt < n_tile) {
                    int sl = p.is_swa ? ((t0 + kt) % p.max_ctx) : (t0 + kt);
                    *dv = vc_h4[ulong(sl) * 32ul + ulong(c4)];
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
        cb += n_tile;
    }

    if (sp == 0) {
        for (int idx4 = int(tid); idx4 < 32 * 32; idx4 += 128) {
            int j = idx4 >> 5;
            int c4 = idx4 & 31;
            threadgroup half4* dk = reinterpret_cast<threadgroup half4*>(sm_kv + j * 128 + c4 * 4);
            if (j < p.K_len) {
                const device float4* kbf = reinterpret_cast<const device float4*>(K_blk + (ulong(j) * ulong(p.n_head_kv) + ulong(kv_h)) * 128ul);
                *dk = half4(kbf[c4]);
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
        for (int r = 0; r < 8; ++r) {
            int row = rbase + r;
            float sc = (int(lane) < p.K_len) ? (sm_sp.s[row * 32 + int(lane)] * q_scale) : -1e30f;
            float mt = simd_max(sc);
            float m_old = sm_m[row];
            float m_new = fmax(m_old, mt);
            float eo = (m_old > -1e29f) ? ((m_new > m_old) ? exp2(m_old - m_new) : 1.0f) : 0.0f;
            if (eo != 1.0f) local_rescale = true;
            float pv = (int(lane) < p.K_len && m_new > -1e29f) ? exp2(sc - m_new) : 0.0f;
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
        for (int idx4 = int(tid); idx4 < 32 * 32; idx4 += 128) {
            int j = idx4 >> 5;
            int c4 = idx4 & 31;
            threadgroup half4* dv = reinterpret_cast<threadgroup half4*>(sm_kv + j * 128 + c4 * 4);
            if (j < p.K_len) {
                const device float4* vbf = reinterpret_cast<const device float4*>(V_blk + (ulong(j) * ulong(p.n_head_kv) + ulong(kv_h)) * 128ul);
                *dv = half4(vbf[c4]);
            } else {
                *dv = half4(0.0h);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        op_pv32.run(tP32, tKV, acc_o);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (tid < 32u) {
        int qh = int(tid >> 3);
        int bt = int(tid & 7u);
        int h = kv_h * 4 + qh;
        if (bt < p.K_len && h < p.n_head) {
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
        int qh = r >> 3;
        int bt = r & 7;
        int h = kv_h * 4 + qh;
        if (bt < p.K_len && h < p.n_head && d < 128) {
            ulong idx = (ulong(bt) * ulong(p.n_head) + ulong(h)) * ulong(p.n_splits) + ulong(sp);
            sk_o[idx * 128ul + ulong(d)] = float(acc_o[e]);
        }
    }
}

union NaxQ8AttnScratch {
    half kv64[64 * 128];
    int8_t k_i8[64 * 128];
    int32_t si64[32 * 64];
    float s64[32 * 64];
};

kernel void mtl_nax_attn_prefill_q8_64(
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
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    ushort lane [[thread_index_in_simdgroup]],
    ushort sg [[simdgroup_index_in_threadgroup]])
{
    (void)d_seq_ids;
    int h = int(tgid.x);
    int bt0 = int(tgid.y) * 32;
    if (h >= p.n_head || bt0 >= p.B) return;
    int nt = min(32, p.B - bt0);
    int kv_h = h / (p.n_head / p.n_head_kv);
    int q_dim = p.n_head * 128;
    int r_dim = p.n_head * p.d_rel;
    constexpr float kLog2E = 1.44269504f;
    float q_scale = rsqrt(128.0f) * kLog2E;

    int pos0 = *d_pos0;
    int p0 = pos0 + bt0;
    int p_last = pos0 + bt0 + nt - 1;
    int t_start = p.is_swa ? max(0, p0 - p.swa_window + 1) : 0;
    int t_end = p_last + 1;
    ulong head_slot_base = ulong(kv_h) * ulong(p.max_ctx);

    alignas(16) threadgroup int8_t q_i8[32 * 128];
    alignas(16) threadgroup half p_tg[32 * 64];
    alignas(16) threadgroup NaxQ8AttnScratch sm_sc;
    threadgroup float sm_sq[32];
    threadgroup float sm_ks[64];
    threadgroup float sm_m[32];
    threadgroup float sm_l[32];
    threadgroup float sm_eo[32];
    threadgroup float sm_sk[32];
    threadgroup half sm_r[32 * 16];
    threadgroup int sm_any[4];

    for (int qr = int(sg); qr < 32; qr += 4) {
        threadgroup char4* dst = reinterpret_cast<threadgroup char4*>(q_i8 + qr * 128 + int(lane) * 4);
        if (qr < nt) {
            float4 qv = reinterpret_cast<const device float4*>(Q + ulong(bt0 + qr) * ulong(q_dim) + ulong(h) * 128ul)[lane] * q_scale;
            float4 av = fabs(qv);
            float lm = fmax(fmax(av.x, av.y), fmax(av.z, av.w));
            float gm = simd_max(lm);
            float inv = (gm > 1e-8f) ? (127.0f / gm) : 0.0f;
            if (lane == 0u) sm_sq[qr] = gm * (1.0f / 127.0f);
            *dst = char4(clamp(rint(qv * inv), -127.0f, 127.0f));
        } else {
            if (lane == 0u) sm_sq[qr] = 0.0f;
            *dst = char4(0);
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
            int r = idx4 >> 2, c4 = idx4 & 3;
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

    device int8_t* kc_raw = const_cast<device int8_t*>(reinterpret_cast<const device int8_t*>(k_cache)) + head_slot_base * 128ul;
    const device char4* kc4 = reinterpret_cast<const device char4*>(k_cache) + head_slot_base * 32ul;
    const device char4* vc4 = reinterpret_cast<const device char4*>(v_cache) + head_slot_base * 32ul;
    const device half* ks_base = k_scale + head_slot_base;
    const device half* vs_base = v_scale + head_slot_base;

    tensor<threadgroup int8_t, dextents<int, 2>, tensor_inline> tQi(q_i8, dextents<int, 2>(128, 32));
    tensor<threadgroup int8_t, dextents<int, 2>, tensor_inline> tKi(sm_sc.k_i8, dextents<int, 2>(128, 64));
    tensor<device int8_t, dextents<int, 2>, tensor_inline> tKd(kc_raw, dextents<int, 2>(128, p.max_ctx));
    tensor<threadgroup int32_t, dextents<int, 2>, tensor_inline> tSi(sm_sc.si64, dextents<int, 2>(64, 32));
    tensor<threadgroup half, dextents<int, 2>, tensor_inline> tKV(sm_sc.kv64, dextents<int, 2>(128, 64));
    tensor<threadgroup half, dextents<int, 2>, tensor_inline> tP(p_tg, dextents<int, 2>(64, 32));

    constexpr auto desc_qk = matmul2d_descriptor(32, 64, 128, false, true, false, matmul2d_descriptor::mode::multiply);
    constexpr auto desc_pv = matmul2d_descriptor(32, 128, 64, false, false, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc_qk, execution_simdgroups<4>> op_qk;
    matmul2d<desc_pv, execution_simdgroups<4>> op_pv;

    auto running = op_pv.template get_destination_cooperative_tensor<nax_unqual_t<decltype(tP)>, nax_unqual_t<decltype(tKV)>, float>();
    for (ushort e = 0; e < running.get_capacity(); ++e) {
        if (running.is_valid_element(e)) running[e] = 0.0f;
    }

    int rbase = int(sg) * 8;
    int c0 = int(lane), c1 = c0 + 32;
    for (int t0 = t_start; t0 < t_end; t0 += 64) {
        int n_tile = min(64, t_end - t0);
        int slot0 = p.is_swa ? (t0 % p.max_ctx) : t0;
        if (tid < 64u) {
            if (int(tid) < n_tile) {
                int tk = t0 + int(tid);
                int sl = p.is_swa ? (tk % p.max_ctx) : tk;
                sm_ks[tid] = float(ks_base[sl]);
            } else {
                sm_ks[tid] = 0.0f;
            }
        }
        bool direct_k = (n_tile == 64) && (!p.is_swa || slot0 + 64 <= p.max_ctx);
        auto acc_s = op_qk.template get_destination_cooperative_tensor<nax_unqual_t<decltype(tQi)>, nax_unqual_t<decltype(tKi)>, int32_t>();
        if (direct_k) {
            auto sKd = tKd.slice(0, slot0);
            op_qk.run(tQi, sKd, acc_s);
        } else {
            for (int idx4 = int(tid); idx4 < 64 * 32; idx4 += 128) {
                int kr = idx4 >> 5, c4 = idx4 & 31;
                threadgroup char4* dk = reinterpret_cast<threadgroup char4*>(sm_sc.k_i8 + kr * 128 + c4 * 4);
                if (kr < n_tile) {
                    int tk = t0 + kr;
                    int sl = p.is_swa ? (tk % p.max_ctx) : tk;
                    *dk = kc4[ulong(sl) * 32ul + ulong(c4)];
                } else {
                    *dk = char4(0);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            op_qk.run(tQi, tKi, acc_s);
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        acc_s.store(tSi);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        bool local_rescale = false;
        bool no_rel = (p0 - (t0 + n_tile - 1) >= p.rel_extent);
        bool full_valid = (nt == 32 && n_tile == 64 && t0 + 63 <= p0 && (!p.is_swa || (p_last - t0) < p.swa_window));
        float ks0 = sm_ks[c0], ks1 = sm_ks[c1];
        if (full_valid && no_rel) {
            for (int r = 0; r < 8; ++r) {
                int row = rbase + r;
                float sq = sm_sq[row];
                float sk = sm_sk[row];
                float sc0 = float(sm_sc.si64[row * 64 + c0]) * (sq * ks0) - sk;
                float sc1 = float(sm_sc.si64[row * 64 + c1]) * (sq * ks1) - sk;
                float m_old = sm_m[row], m_new = fmax(m_old, simd_max(fmax(sc0, sc1)));
                float eo = (m_new > m_old) ? exp2(m_old - m_new) : 1.0f;
                if (eo != 1.0f) local_rescale = true;
                float pv0 = exp2(sc0 - m_new), pv1 = exp2(sc1 - m_new), lsum = simd_sum(pv0 + pv1);
                p_tg[row * 64 + c0] = half(pv0); p_tg[row * 64 + c1] = half(pv1);
                if (lane == 0u) { sm_eo[row] = eo; sm_m[row] = m_new; sm_l[row] = sm_l[row] * eo + lsum; }
            }
        } else {
            for (int r = 0; r < 8; ++r) {
                int row = rbase + r, q_pos = p0 + row;
                float sq = sm_sq[row];
                float sk = sm_sk[row], sc0 = -1e30f, sc1 = -1e30f;
                int d0 = q_pos - (t0 + c0), d1 = q_pos - (t0 + c1);
                bool v0 = (row < nt && c0 < n_tile && d0 >= 0 && (!p.is_swa || d0 < p.swa_window));
                bool v1 = (row < nt && c1 < n_tile && d1 >= 0 && (!p.is_swa || d1 < p.swa_window));
                const threadgroup half4* rh = reinterpret_cast<const threadgroup half4*>(sm_r + row * 16);
                float4 rh0 = float4(rh[0]), rh1 = float4(rh[1]), rh2 = float4(rh[2]), rh3 = float4(rh[3]);
                if (v0) {
                    float rb0 = 0.0f;
                    if (!no_rel && d0 < p.rel_extent && p.d_rel == 16) {
                        const device float4* rb4 = reinterpret_cast<const device float4*>(rel_bias + ulong(d0) * 16ul);
                        rb0 = dot(rh0, rb4[0]) + dot(rh1, rb4[1]) + dot(rh2, rb4[2]) + dot(rh3, rb4[3]);
                    }
                    sc0 = float(sm_sc.si64[row * 64 + c0]) * (sq * ks0) + rb0 - sk;
                }
                if (v1) {
                    float rb1 = 0.0f;
                    if (!no_rel && d1 < p.rel_extent && p.d_rel == 16) {
                        const device float4* rb4 = reinterpret_cast<const device float4*>(rel_bias + ulong(d1) * 16ul);
                        rb1 = dot(rh0, rb4[0]) + dot(rh1, rb4[1]) + dot(rh2, rb4[2]) + dot(rh3, rb4[3]);
                    }
                    sc1 = float(sm_sc.si64[row * 64 + c1]) * (sq * ks1) + rb1 - sk;
                }
                float m_old = sm_m[row], m_new = fmax(m_old, simd_max(fmax(sc0, sc1)));
                float eo = (m_new > m_old) ? exp2(m_old - m_new) : 1.0f;
                if (eo != 1.0f) local_rescale = true;
                float pv0 = v0 ? exp2(sc0 - m_new) : 0.0f, pv1 = v1 ? exp2(sc1 - m_new) : 0.0f, lsum = simd_sum(pv0 + pv1);
                p_tg[row * 64 + c0] = half(pv0); p_tg[row * 64 + c1] = half(pv1);
                if (lane == 0u) { sm_eo[row] = eo; sm_m[row] = m_new; sm_l[row] = sm_l[row] * eo + lsum; }
            }
        }
        if (lane == 0u) sm_any[sg] = local_rescale ? 1 : 0;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if ((sm_any[0] | sm_any[1] | sm_any[2] | sm_any[3]) != 0) {
            for (ushort e = 0; e < running.get_capacity(); ++e) {
                if (!running.is_valid_element(e)) continue;
                running[e] *= sm_eo[int(running.get_multidimensional_index(e)[1])];
            }
        }
        for (int idx4 = int(tid); idx4 < 64 * 32; idx4 += 128) {
            int kr = idx4 >> 5, c4 = idx4 & 31;
            threadgroup half4* dv = reinterpret_cast<threadgroup half4*>(sm_sc.kv64 + kr * 128 + c4 * 4);
            if (kr < n_tile) {
                int tk = t0 + kr;
                int sl = p.is_swa ? (tk % p.max_ctx) : tk;
                *dv = half4(vc4[ulong(sl) * 32ul + ulong(c4)]) * vs_base[sl];
            } else {
                *dv = half4(0.0h);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        op_pv.run(tP, tKV, running);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (p.out_q8 == 2) {
        device half* oh = reinterpret_cast<device half*>(out_buf);
        for (ushort e = 0; e < running.get_capacity(); ++e) {
            if (!running.is_valid_element(e)) continue;
            auto idx = running.get_multidimensional_index(e);
            int d = int(idx[0]), qr = int(idx[1]);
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
            int d = int(idx[0]), qr = int(idx[1]);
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
