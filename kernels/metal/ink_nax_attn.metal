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
    int chunk = (len + p.n_splits - 1) / p.n_splits;
    int t_lo = t_start + sp * chunk;
    int t_hi = min(pos0, t_lo + chunk);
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
    tensor<threadgroup float, dextents<int, 2>, tensor_inline> tS(sm_sp.s, dextents<int, 2>(32, 32));
    tensor<threadgroup half, dextents<int, 2>, tensor_inline> tP(sm_sp.p, dextents<int, 2>(32, 32));

    constexpr auto desc_qk = matmul2d_descriptor(32, 32, 128, false, true, false, matmul2d_descriptor::mode::multiply);
    matmul2d<desc_qk, execution_simdgroups<4>> op_qk;
    constexpr auto desc_pv = matmul2d_descriptor(32, 128, 32, false, false, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc_pv, execution_simdgroups<4>> op_pv;

    auto acc_o = op_pv.template get_destination_cooperative_tensor<decltype(tP), decltype(tVc), float>();
    for (ushort e = 0; e < acc_o.get_capacity(); ++e) acc_o[e] = 0.0f;

    int rbase = int(sg) * 8;
    for (int t_base = t_lo; t_base < t_hi; t_base += 32) {
        int n_tile = min(32, t_hi - t_base);
        bool all_in_swa = (!p.is_swa) || (pos0 + max_dep - t_base < p.swa_window);
        bool no_rel = (pos0 - (t_base + n_tile - 1) >= p.rel_extent);
        int slot0 = p.is_swa ? (t_base % p.max_ctx) : t_base;
        bool direct = (!p.is_q8kv) && (n_tile == 32) && (!p.is_swa || slot0 + 32 <= p.max_ctx);

        auto acc_s = op_qk.template get_destination_cooperative_tensor<decltype(tQ), decltype(tKc), float>();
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

        auto acc_s = op_qk.template get_destination_cooperative_tensor<decltype(tQ), decltype(tKV), float>();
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

union NaxAttnSP48 {
    float s[32 * 32];
    half p[48 * 32];
};

kernel void mtl_nax_attn_tree_splitk_48(
    const device float* Q [[buffer(0)]],
    const device float* R [[buffer(1)]],
    const device float* sinks [[buffer(2)]],
    const device float* rel_bias [[buffer(3)]],
    device uchar* kc_buf [[buffer(4)]],
    device uchar* vc_buf [[buffer(5)]],
    const device half* ks_buf [[buffer(6)]],
    const device half* vs_buf [[buffer(7)]],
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
    int sp = int(tgid.z);
    if (kv_h >= p.n_head_kv || sp >= p.n_splits) return;
    int tot_rows = 3 * p.B;

    int pos0 = d_pos0[0];
    int past_start = p.is_swa ? max(0, pos0 - p.swa_window + 1) : 0;
    int past_n = max(0, pos0 - past_start);
    int chunk = (past_n + p.n_splits - 1) / p.n_splits;
    int c_lo = sp * chunk;
    int c_hi = min(past_n, c_lo + chunk);
    if (sp > 0 && c_lo >= c_hi) {
        for (int r = int(sg); r < tot_rows; r += 4) {
            int h = kv_h * 3 + (r % 3);
            int bt = r / 3;
            ulong idx = (ulong(bt) * ulong(p.n_head) + ulong(h)) * ulong(p.n_splits) + ulong(sp);
            if (lane == 0u) { sk_m[idx] = -1e30f; sk_l[idx] = 0.0f; }
            reinterpret_cast<device float4*>(sk_o + idx * 128ul)[lane] = float4(0.0f);
        }
        return;
    }

    constexpr float LOG2E = 1.44269504f;
    float q_scale = rsqrt(float(p.dh)) * LOG2E;
    int q_dim = p.n_head * p.dh;
    int r_dim = p.n_head * p.d_rel;

    threadgroup half sm_q[48 * 128];
    threadgroup half sm_kv[32 * 128];
    threadgroup NaxAttnSP48 sm_sp;
    threadgroup half sm_r[48 * 16];
    threadgroup half sm_rb[48 * 16];
    threadgroup float sm_m[48];
    threadgroup float sm_l[48];
    threadgroup float sm_eo[48];
    threadgroup float sm_sk[48];
    threadgroup int sm_dep[16];
    threadgroup uint sm_anc[16];
    threadgroup int sm_row_bt[48];
    threadgroup int sm_row_h[48];
    threadgroup int sm_any[4];

    if (int(tid) < p.B) {
        sm_dep[tid] = p.is_tree ? tree_depth[tid] : int(tid);
        sm_anc[tid] = p.is_tree ? tree_anc[tid] : ((2u << tid) - 1u);
    }
    if (tid < 48u) {
        int r = int(tid);
        if (r < tot_rows) {
            int bt = r / 3;
            int h = kv_h * 3 + (r - bt * 3);
            sm_row_bt[r] = bt;
            sm_row_h[r] = h;
            sm_sk[r] = sinks[ulong(bt) * ulong(p.n_head) + ulong(h)] * LOG2E;
            sm_m[r] = (sp == 0) ? 0.0f : -1e30f;
            sm_l[r] = (sp == 0) ? 1.0f : 0.0f;
        } else {
            sm_row_bt[r] = -1;
            sm_row_h[r] = 0;
            sm_sk[r] = 0.0f;
            sm_m[r] = -1e30f;
            sm_l[r] = 0.0f;
        }
        sm_eo[r] = 1.0f;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (int idx4 = int(tid); idx4 < 48 * 32; idx4 += 128) {
        int r = idx4 >> 5;
        int c4 = idx4 & 31;
        int bt = sm_row_bt[r];
        threadgroup half4* dst = reinterpret_cast<threadgroup half4*>(sm_q + r * 128 + c4 * 4);
        if (bt >= 0) {
            int h = sm_row_h[r];
            const device float4* src = reinterpret_cast<const device float4*>(Q + ulong(bt) * ulong(q_dim) + ulong(h) * 128ul);
            *dst = half4(src[c4]);
        } else {
            *dst = half4(0.0h);
        }
    }
    for (int idx4 = int(tid); idx4 < 48 * 4; idx4 += 128) {
        int r = idx4 >> 2;
        int c4 = idx4 & 3;
        int bt = sm_row_bt[r];
        threadgroup half4* dst = reinterpret_cast<threadgroup half4*>(sm_r + r * 16 + c4 * 4);
        if (bt >= 0) {
            int h = sm_row_h[r];
            const device float4* src = reinterpret_cast<const device float4*>(R + ulong(bt) * ulong(r_dim) + ulong(h) * 16ul);
            *dst = half4(src[c4] * LOG2E);
        } else {
            *dst = half4(0.0h);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    int max_dep = 0;
    for (int t = 0; t < p.B; ++t) max_dep = max(max_dep, sm_dep[t]);

    ulong kv_off = ulong(kv_h) * ulong(p.max_ctx);
    device half* kc_f16_base = reinterpret_cast<device half*>(kc_buf) + kv_off * 128ul;
    device half* vc_f16_base = reinterpret_cast<device half*>(vc_buf) + kv_off * 128ul;
    const device half4* kc_f16 = reinterpret_cast<const device half4*>(kc_f16_base);
    const device half4* vc_f16 = reinterpret_cast<const device half4*>(vc_f16_base);
    const device char4* kc_q8 = reinterpret_cast<const device char4*>(reinterpret_cast<const device char*>(kc_buf) + kv_off * 128ul);
    const device char4* vc_q8 = reinterpret_cast<const device char4*>(reinterpret_cast<const device char*>(vc_buf) + kv_off * 128ul);
    const device half* ks_base = ks_buf ? (ks_buf + kv_off) : nullptr;
    const device half* vs_base = vs_buf ? (vs_buf + kv_off) : nullptr;
    const device float4* rb4 = reinterpret_cast<const device float4*>(rel_bias);

    tensor<threadgroup half, dextents<int, 2>, tensor_inline> tQ0(sm_q, dextents<int, 2>(128, 32));
    tensor<threadgroup half, dextents<int, 2>, tensor_inline> tQ1(sm_q + 32 * 128, dextents<int, 2>(128, 16));
    tensor<threadgroup half, dextents<int, 2>, tensor_inline> tKV(sm_kv, dextents<int, 2>(128, 32));
    tensor<device half, dextents<int, 2>, tensor_inline> tKc(kc_f16_base, dextents<int, 2>(128, p.max_ctx));
    tensor<device half, dextents<int, 2>, tensor_inline> tVc(vc_f16_base, dextents<int, 2>(128, p.max_ctx));
    tensor<threadgroup float, dextents<int, 2>, tensor_inline> tS0(sm_sp.s, dextents<int, 2>(32, 32));
    tensor<threadgroup float, dextents<int, 2>, tensor_inline> tS1(sm_sp.s, dextents<int, 2>(32, 16));
    tensor<threadgroup half, dextents<int, 2>, tensor_inline> tP0(sm_sp.p, dextents<int, 2>(32, 32));
    tensor<threadgroup half, dextents<int, 2>, tensor_inline> tP1(sm_sp.p + 32 * 32, dextents<int, 2>(32, 16));

    constexpr auto desc_qk0 = matmul2d_descriptor(32, 32, 128, false, true, false, matmul2d_descriptor::mode::multiply);
    constexpr auto desc_qk1 = matmul2d_descriptor(16, 32, 128, false, true, false, matmul2d_descriptor::mode::multiply);
    matmul2d<desc_qk0, execution_simdgroups<4>> op_qk0;
    matmul2d<desc_qk1, execution_simdgroups<4>> op_qk1;
    constexpr auto desc_pv0 = matmul2d_descriptor(32, 128, 32, false, false, false, matmul2d_descriptor::mode::multiply_accumulate);
    constexpr auto desc_pv1 = matmul2d_descriptor(16, 128, 32, false, false, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc_pv0, execution_simdgroups<4>> op_pv0;
    matmul2d<desc_pv1, execution_simdgroups<4>> op_pv1;

    auto acc_o0 = op_pv0.template get_destination_cooperative_tensor<decltype(tP0), decltype(tVc), float>();
    auto acc_o1 = op_pv1.template get_destination_cooperative_tensor<decltype(tP1), decltype(tVc), float>();
    for (ushort e = 0; e < acc_o0.get_capacity(); ++e) acc_o0[e] = 0.0f;
    for (ushort e = 0; e < acc_o1.get_capacity(); ++e) acc_o1[e] = 0.0f;

    int rbase0 = int(sg) * 8;
    int rbase1 = 32 + int(sg) * 4;

    for (int cb = c_lo; cb < c_hi; cb += 32) {
        int n_tile = min(32, c_hi - cb);
        int t_base = past_start + cb;
        int slot0 = p.is_swa ? (t_base % p.max_ctx) : t_base;
        bool direct = (!p.is_q8kv) && (n_tile == 32) && (!p.is_swa || slot0 + 32 <= p.max_ctx);

        if (!direct) {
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
        }

        auto acc_s0 = op_qk0.template get_destination_cooperative_tensor<decltype(tQ0), decltype(tKc), float>();
        auto acc_s1 = op_qk1.template get_destination_cooperative_tensor<decltype(tQ1), decltype(tKc), float>();
        if (direct) {
            auto sKc = tKc.slice(0, slot0);
            op_qk0.run(tQ0, sKc, acc_s0);
            op_qk1.run(tQ1, sKc, acc_s1);
        } else {
            op_qk0.run(tQ0, tKV, acc_s0);
            op_qk1.run(tQ1, tKV, acc_s1);
        }

        int rb_d0 = pos0 - (t_base + n_tile - 1);
        int rb_d1 = pos0 + max_dep - t_base;
        bool no_rel = (rb_d0 >= p.rel_extent);
        bool use_sm_rb = (!no_rel) && ((rb_d1 - rb_d0) < 48);
        bool all_in_swa = (!p.is_swa) || (rb_d1 < p.swa_window);
        if (use_sm_rb) {
            int n_rd = rb_d1 - rb_d0 + 1;
            for (int idx4 = int(tid); idx4 < n_rd * 4; idx4 += 128) {
                int rd = idx4 >> 2;
                int c4 = idx4 & 3;
                int dval = rb_d0 + rd;
                threadgroup half4* dst_rb = reinterpret_cast<threadgroup half4*>(sm_rb + rd * 16 + c4 * 4);
                *dst_rb = (dval >= 0 && dval < p.rel_extent) ? half4(rb4[ulong(dval) * 4ul + ulong(c4)]) : half4(0.0h);
            }
        }

        acc_s0.store(tS0);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        half p_reg0[8];
        bool local_rescale0 = false;
        for (int r = 0; r < 8; ++r) {
            int row = rbase0 + r;
            int bt = sm_row_bt[row];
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
            if (eo != 1.0f) local_rescale0 = true;
            float pv = (valid && m_new > -1e29f) ? exp2(sc - m_new) : 0.0f;
            float lsum = simd_sum(pv);
            p_reg0[r] = half(pv);
            if (lane == 0u) {
                sm_eo[row] = eo;
                sm_m[row] = m_new;
                sm_l[row] = sm_l[row] * eo + lsum;
            }
        }
        if (lane == 0u) sm_any[sg] = local_rescale0 ? 1 : 0;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if ((sm_any[0] | sm_any[1] | sm_any[2] | sm_any[3]) != 0) {
            for (ushort e = 0; e < acc_o0.get_capacity(); ++e) {
                if (!acc_o0.is_valid_element(e)) continue;
                acc_o0[e] *= sm_eo[int(acc_o0.get_multidimensional_index(e)[1])];
            }
        }

        acc_s1.store(tS1);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        half p_reg1[4];
        bool local_rescale1 = false;
        for (int r = 0; r < 4; ++r) {
            int row = rbase1 + r;
            int bt = sm_row_bt[row];
            if (bt < 0) {
                p_reg1[r] = half(0.0h);
                if (lane == 0u) sm_eo[row] = 1.0f;
                continue;
            }
            bool valid = (int(lane) < n_tile);
            int dist = pos0 + sm_dep[bt] - (t_base + int(lane));
            if (!all_in_swa && valid && dist >= p.swa_window) valid = false;
            float sc = -1e30f;
            if (valid) {
                sc = sm_sp.s[(row - 32) * 32 + int(lane)] * q_scale - sm_sk[row];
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
            if (eo != 1.0f) local_rescale1 = true;
            float pv = (valid && m_new > -1e29f) ? exp2(sc - m_new) : 0.0f;
            float lsum = simd_sum(pv);
            p_reg1[r] = half(pv);
            if (lane == 0u) {
                sm_eo[row] = eo;
                sm_m[row] = m_new;
                sm_l[row] = sm_l[row] * eo + lsum;
            }
        }
        if (lane == 0u) sm_any[sg] = local_rescale1 ? 1 : 0;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (int r = 0; r < 8; ++r) sm_sp.p[(rbase0 + r) * 32 + int(lane)] = p_reg0[r];
        for (int r = 0; r < 4; ++r) sm_sp.p[(rbase1 + r) * 32 + int(lane)] = p_reg1[r];
        if ((sm_any[0] | sm_any[1] | sm_any[2] | sm_any[3]) != 0) {
            for (ushort e = 0; e < acc_o1.get_capacity(); ++e) {
                if (!acc_o1.is_valid_element(e)) continue;
                acc_o1[e] *= sm_eo[32 + int(acc_o1.get_multidimensional_index(e)[1])];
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
            op_pv0.run(tP0, sVc, acc_o0);
            op_pv1.run(tP1, sVc, acc_o1);
        } else {
            op_pv0.run(tP0, tKV, acc_o0);
            op_pv1.run(tP1, tKV, acc_o1);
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

        auto acc_s0 = op_qk0.template get_destination_cooperative_tensor<decltype(tQ0), decltype(tKV), float>();
        auto acc_s1 = op_qk1.template get_destination_cooperative_tensor<decltype(tQ1), decltype(tKV), float>();
        op_qk0.run(tQ0, tKV, acc_s0);
        op_qk1.run(tQ1, tKV, acc_s1);

        acc_s0.store(tS0);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        half p_reg0[8];
        bool local_rescale0 = false;
        int dj = (int(lane) < p.B) ? sm_dep[lane] : 0;
        uint bit = (int(lane) < p.B) ? (1u << uint(lane)) : 0u;
        for (int r = 0; r < 8; ++r) {
            int row = rbase0 + r;
            int bt = sm_row_bt[row];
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
            if (eo != 1.0f) local_rescale0 = true;
            float pv = (valid && m_new > -1e29f) ? exp2(sc - m_new) : 0.0f;
            float lsum = simd_sum(pv);
            p_reg0[r] = half(pv);
            if (lane == 0u) {
                sm_eo[row] = eo;
                sm_m[row] = m_new;
                sm_l[row] = sm_l[row] * eo + lsum;
            }
        }
        if (lane == 0u) sm_any[sg] = local_rescale0 ? 1 : 0;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if ((sm_any[0] | sm_any[1] | sm_any[2] | sm_any[3]) != 0) {
            for (ushort e = 0; e < acc_o0.get_capacity(); ++e) {
                if (!acc_o0.is_valid_element(e)) continue;
                acc_o0[e] *= sm_eo[int(acc_o0.get_multidimensional_index(e)[1])];
            }
        }

        acc_s1.store(tS1);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        half p_reg1[4];
        bool local_rescale1 = false;
        for (int r = 0; r < 4; ++r) {
            int row = rbase1 + r;
            int bt = sm_row_bt[row];
            if (bt < 0) {
                p_reg1[r] = half(0.0h);
                if (lane == 0u) sm_eo[row] = 1.0f;
                continue;
            }
            bool valid = (int(lane) < p.B) && ((sm_anc[bt] & bit) != 0u);
            float sc = -1e30f;
            if (valid) {
                sc = sm_sp.s[(row - 32) * 32 + int(lane)] * q_scale - sm_sk[row];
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
            if (eo != 1.0f) local_rescale1 = true;
            float pv = (valid && m_new > -1e29f) ? exp2(sc - m_new) : 0.0f;
            float lsum = simd_sum(pv);
            p_reg1[r] = half(pv);
            if (lane == 0u) {
                sm_eo[row] = eo;
                sm_m[row] = m_new;
                sm_l[row] = sm_l[row] * eo + lsum;
            }
        }
        if (lane == 0u) sm_any[sg] = local_rescale1 ? 1 : 0;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (int r = 0; r < 8; ++r) sm_sp.p[(rbase0 + r) * 32 + int(lane)] = p_reg0[r];
        for (int r = 0; r < 4; ++r) sm_sp.p[(rbase1 + r) * 32 + int(lane)] = p_reg1[r];
        if ((sm_any[0] | sm_any[1] | sm_any[2] | sm_any[3]) != 0) {
            for (ushort e = 0; e < acc_o1.get_capacity(); ++e) {
                if (!acc_o1.is_valid_element(e)) continue;
                acc_o1[e] *= sm_eo[32 + int(acc_o1.get_multidimensional_index(e)[1])];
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
        op_pv0.run(tP0, tKV, acc_o0);
        op_pv1.run(tP1, tKV, acc_o1);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (tid < 48u) {
        int bt = sm_row_bt[tid];
        if (bt >= 0) {
            int h = sm_row_h[tid];
            ulong idx = (ulong(bt) * ulong(p.n_head) + ulong(h)) * ulong(p.n_splits) + ulong(sp);
            sk_m[idx] = sm_m[tid];
            sk_l[idx] = sm_l[tid];
        }
    }
    for (ushort e = 0; e < acc_o0.get_capacity(); ++e) {
        if (!acc_o0.is_valid_element(e)) continue;
        auto ix = acc_o0.get_multidimensional_index(e);
        int d = int(ix[0]);
        int r = int(ix[1]);
        int bt = sm_row_bt[r];
        if (bt >= 0 && d < 128) {
            int h = sm_row_h[r];
            ulong idx = (ulong(bt) * ulong(p.n_head) + ulong(h)) * ulong(p.n_splits) + ulong(sp);
            sk_o[idx * 128ul + ulong(d)] = float(acc_o0[e]);
        }
    }
    for (ushort e = 0; e < acc_o1.get_capacity(); ++e) {
        if (!acc_o1.is_valid_element(e)) continue;
        auto ix = acc_o1.get_multidimensional_index(e);
        int d = int(ix[0]);
        int r = 32 + int(ix[1]);
        int bt = sm_row_bt[r];
        if (bt >= 0 && d < 128) {
            int h = sm_row_h[r];
            ulong idx = (ulong(bt) * ulong(p.n_head) + ulong(h)) * ulong(p.n_splits) + ulong(sp);
            sk_o[idx * 128ul + ulong(d)] = float(acc_o1[e]);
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
    threadgroup NaxAttnSP32 sm_sp;
    threadgroup float sm_m[32];
    threadgroup float sm_l[32];
    threadgroup float sm_eo[32];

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
    tensor<threadgroup float, dextents<int, 2>, tensor_inline> tS(sm_sp.s, dextents<int, 2>(32, 32));
    tensor<threadgroup half, dextents<int, 2>, tensor_inline> tP(sm_sp.p, dextents<int, 2>(32, 32));

    constexpr auto desc_qk = matmul2d_descriptor(32, 32, 128, false, true, false, matmul2d_descriptor::mode::multiply);
    matmul2d<desc_qk, execution_simdgroups<4>> op_qk;
    constexpr auto desc_pv = matmul2d_descriptor(32, 128, 32, false, false, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc_pv, execution_simdgroups<4>> op_pv;

    auto acc_o = op_pv.template get_destination_cooperative_tensor<decltype(tP), decltype(tVc), float>();
    for (ushort e = 0; e < acc_o.get_capacity(); ++e) acc_o[e] = 0.0f;

    for (int cb = c_lo; cb < c_hi; cb += 32) {
        int n_tile = min(32, c_hi - cb);
        int t0 = t_start + cb;
        int slot0 = p.is_swa ? (t0 % p.max_ctx) : t0;
        bool direct = (n_tile == 32) && (!p.is_swa || slot0 + 32 <= p.max_ctx);

        auto acc_s = op_qk.template get_destination_cooperative_tensor<decltype(tQ), decltype(tKc), float>();
        if (direct) {
            auto sKc = tKc.slice(0, slot0);
            op_qk.run(tQ, sKc, acc_s);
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
            op_qk.run(tQ, tKV, acc_s);
        }
        acc_s.store(tS);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        half p_reg[8];
        int rbase = int(sg) * 8;
        for (int r = 0; r < 8; ++r) {
            int row = rbase + r;
            float sc = (int(lane) < n_tile) ? (sm_sp.s[row * 32 + int(lane)] * q_scale) : -1e30f;
            float mt = simd_max(sc);
            float m_old = sm_m[row];
            float m_new = fmax(m_old, mt);
            float eo = (m_old > -1e29f) ? ((m_new > m_old) ? exp2(m_old - m_new) : 1.0f) : 0.0f;
            float pv = (int(lane) < n_tile && m_new > -1e29f) ? exp2(sc - m_new) : 0.0f;
            float lsum = simd_sum(pv);
            p_reg[r] = half(pv);
            if (lane == 0u) {
                sm_eo[row] = eo;
                sm_m[row] = m_new;
                sm_l[row] = sm_l[row] * eo + lsum;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (int r = 0; r < 8; ++r) sm_sp.p[(rbase + r) * 32 + int(lane)] = p_reg[r];
        for (ushort e = 0; e < acc_o.get_capacity(); ++e) {
            if (!acc_o.is_valid_element(e)) continue;
            acc_o[e] *= sm_eo[int(acc_o.get_multidimensional_index(e)[1])];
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
            op_pv.run(tP, sVc, acc_o);
        } else {
            op_pv.run(tP, tKV, acc_o);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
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
        auto acc_s = op_qk.template get_destination_cooperative_tensor<decltype(tQ), decltype(tKV), float>();
        op_qk.run(tQ, tKV, acc_s);
        acc_s.store(tS);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        half p_reg[8];
        int rbase = int(sg) * 8;
        for (int r = 0; r < 8; ++r) {
            int row = rbase + r;
            float sc = (int(lane) < p.K_len) ? (sm_sp.s[row * 32 + int(lane)] * q_scale) : -1e30f;
            float mt = simd_max(sc);
            float m_old = sm_m[row];
            float m_new = fmax(m_old, mt);
            float eo = (m_old > -1e29f) ? ((m_new > m_old) ? exp2(m_old - m_new) : 1.0f) : 0.0f;
            float pv = (int(lane) < p.K_len && m_new > -1e29f) ? exp2(sc - m_new) : 0.0f;
            float lsum = simd_sum(pv);
            p_reg[r] = half(pv);
            if (lane == 0u) {
                sm_eo[row] = eo;
                sm_m[row] = m_new;
                sm_l[row] = sm_l[row] * eo + lsum;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (int r = 0; r < 8; ++r) sm_sp.p[(rbase + r) * 32 + int(lane)] = p_reg[r];
        for (ushort e = 0; e < acc_o.get_capacity(); ++e) {
            if (!acc_o.is_valid_element(e)) continue;
            acc_o[e] *= sm_eo[int(acc_o.get_multidimensional_index(e)[1])];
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
        op_pv.run(tP, tKV, acc_o);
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
