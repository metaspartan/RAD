struct NaxGdnChunkParams {
    int n_k_heads;
    int n_v_heads;
    int b_cnt;
    int n_chunks;
    float eps;
};

kernel void mtl_nax_gdn_chunk32_prep(
    const device float* qkv_conv [[buffer(0)]],
    const device float* alpha [[buffer(1)]],
    const device float* beta [[buffer(2)]],
    const device float* ssm_a [[buffer(3)]],
    const device float* ssm_dt [[buffer(4)]],
    device half* W_buf [[buffer(5)]],
    device half* U_buf [[buffer(6)]],
    device half* Q_buf [[buffer(7)]],
    device half* K_buf [[buffer(8)]],
    device half* M_buf [[buffer(9)]],
    device float* decay_buf [[buffer(10)]],
    constant NaxGdnChunkParams& p [[buffer(11)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    ushort lane [[thread_index_in_simdgroup]],
    ushort sg [[simdgroup_index_in_threadgroup]]
) {
    int c = int(tgid.x);
    int hv = int(tgid.y);
    if (c >= p.n_chunks || hv >= p.n_v_heads) return;
    int nk = (p.n_k_heads < 0) ? -p.n_k_heads : p.n_k_heads;
    int hk = (p.n_k_heads < 0) ? (hv / (p.n_v_heads / nk)) : (hv % nk);
    int q_dim = nk * 128;
    int v_dim = p.n_v_heads * 128;
    int conv_dim = q_dim * 2 + v_dim;
    int t0 = c * 32;
    int ct = min(32, p.b_cnt - t0);
    float q_scale = rsqrt(128.0f);
    float sa = ssm_a[hv];
    float dt_b = ssm_dt[hv];

    threadgroup half sm_k[32 * 128];
    threadgroup half sm_q[32 * 128];
    threadgroup float sm_A[32 * 32];
    threadgroup float sm_T[32 * 32];
    threadgroup half sm_Th[32 * 32];
    threadgroup float sm_g[32];
    threadgroup float sm_G[32];
    threadgroup float sm_beta[32];
    threadgroup float sm_eg[32];
    threadgroup float sm_inv_eg[32];
    threadgroup float sm_beg[32];
    threadgroup float sm_eg_k[32];
    threadgroup int sm_fast_exp;

    for (int i = int(sg); i < 32; i += 4) {
        if (i < ct) {
            const device float* qt = qkv_conv + ulong(t0 + i) * ulong(conv_dim);
            float4 qv = reinterpret_cast<const device float4*>(qt + ulong(hk) * 128ul)[lane];
            float4 kv = reinterpret_cast<const device float4*>(qt + ulong(q_dim) + ulong(hk) * 128ul)[lane];
            float qq = simd_sum(dot(qv, qv));
            float kk = simd_sum(dot(kv, kv));
            float inv_q = rsqrt(qq + p.eps) * q_scale;
            float inv_k = rsqrt(kk + p.eps);
            *reinterpret_cast<threadgroup half4*>(&sm_q[i * 128 + int(lane) * 4]) = half4(qv * inv_q);
            *reinterpret_cast<threadgroup half4*>(&sm_k[i * 128 + int(lane) * 4]) = half4(kv * inv_k);
            if (lane == 0u) {
                float a_in = alpha[ulong(t0 + i) * ulong(p.n_v_heads) + ulong(hv)] + dt_b;
                float sp = (a_in > 20.0f) ? a_in : log(1.0f + exp(a_in));
                sm_g[i] = sa * sp;
                sm_beta[i] = 1.0f / (1.0f + exp(-beta[ulong(t0 + i) * ulong(p.n_v_heads) + ulong(hv)]));
            }
        } else {
            *reinterpret_cast<threadgroup half4*>(&sm_q[i * 128 + int(lane) * 4]) = half4(0.0h);
            *reinterpret_cast<threadgroup half4*>(&sm_k[i * 128 + int(lane) * 4]) = half4(0.0h);
            if (lane == 0u) {
                sm_g[i] = 0.0f;
                sm_beta[i] = 0.0f;
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sg == 0u) {
        float acc = simd_prefix_inclusive_sum(sm_g[lane]);
        sm_G[lane] = acc;
        float G_end = simd_broadcast(acc, ushort(ct - 1));
        if (lane == 0u) {
            decay_buf[ulong(hv) * ulong(p.n_chunks) + ulong(c)] = exp(G_end);
            sm_fast_exp = (G_end > -40.0f) ? 1 : 0;
        }
        float eg = (int(lane) < ct) ? exp(acc) : 0.0f;
        sm_eg[lane] = eg;
        sm_inv_eg[lane] = (int(lane) < ct && G_end > -40.0f) ? exp(-acc) : 0.0f;
        sm_beg[lane] = sm_beta[lane] * eg;
        sm_eg_k[lane] = (int(lane) < ct) ? exp(G_end - acc) : 0.0f;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    tensor<threadgroup half, dextents<int, 2>, tensor_inline> tK(sm_k, dextents<int, 2>(128, 32));
    tensor<threadgroup half, dextents<int, 2>, tensor_inline> tQ(sm_q, dextents<int, 2>(128, 32));
    tensor<threadgroup float, dextents<int, 2>, tensor_inline> tA(sm_A, dextents<int, 2>(32, 32));
    tensor<threadgroup half, dextents<int, 2>, tensor_inline> tTh(sm_Th, dextents<int, 2>(32, 32));

    constexpr auto desc_kk = matmul2d_descriptor(32, 32, 128, false, true, false, matmul2d_descriptor::mode::multiply);
    matmul2d<desc_kk, execution_simdgroups<4>> op_kk;
    auto acc_kk = op_kk.template get_destination_cooperative_tensor<nax_unqual_t<decltype(tK)>, nax_unqual_t<decltype(tK)>, float>();
    op_kk.run(tK, tK, acc_kk);
    acc_kk.store(tA);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    int j = int(lane);
    int fe = sm_fast_exp;
    for (int i = int(sg); i < 32; i += 4) {
        if (j < i && i < ct) {
            float d_ij = fe ? (sm_eg[i] * sm_inv_eg[j]) : exp(sm_G[i] - sm_G[j]);
            sm_A[i * 32 + j] = sm_beta[i] * d_ij * sm_A[i * 32 + j];
        } else {
            sm_A[i * 32 + j] = 0.0f;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sg == 0u) {
        for (int i = 0; i < 32; ++i) {
            float tv = 0.0f;
            if (i == j) tv = 1.0f;
            else if (i > j) {
                float s = 0.0f;
                for (int m = j; m < i; ++m) s = fma(sm_A[i * 32 + m], sm_T[m * 32 + j], s);
                tv = -s;
            }
            sm_T[i * 32 + j] = tv;
            sm_Th[i * 32 + j] = half(tv);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    auto acc_qk = op_kk.template get_destination_cooperative_tensor<nax_unqual_t<decltype(tQ)>, nax_unqual_t<decltype(tK)>, float>();
    op_kk.run(tQ, tK, acc_qk);
    acc_qk.store(tA);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    ulong ch_idx = ulong(hv) * ulong(p.n_chunks) + ulong(c);
    device half* M_out = M_buf + ch_idx * 1024ul;
    for (int i = int(sg); i < 32; i += 4) {
        if (j <= i && i < ct) {
            float d_ij = fe ? (sm_eg[i] * sm_inv_eg[j]) : exp(sm_G[i] - sm_G[j]);
            M_out[i * 32 + j] = half(d_ij * sm_A[i * 32 + j]);
        } else {
            M_out[i * 32 + j] = half(0.0h);
        }
    }

    device half* W_out = W_buf + ch_idx * 4096ul;
    device half* U_out = U_buf + ch_idx * 4096ul;
    device half* Q_out = Q_buf + ch_idx * 4096ul;
    device half* K_out = K_buf + ch_idx * 4096ul;

    for (int i = int(sg); i < 32; i += 4) {
        half4 q4 = *reinterpret_cast<threadgroup half4*>(&sm_q[i * 128 + int(lane) * 4]);
        half4 k4 = *reinterpret_cast<threadgroup half4*>(&sm_k[i * 128 + int(lane) * 4]);
        *reinterpret_cast<device half4*>(Q_out + i * 128 + int(lane) * 4) = q4 * half(sm_eg[i]);
        *reinterpret_cast<device half4*>(K_out + i * 128 + int(lane) * 4) = k4 * half(sm_eg_k[i]);
        *reinterpret_cast<threadgroup half4*>(&sm_k[i * 128 + int(lane) * 4]) = k4 * half(sm_beg[i]);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    constexpr auto desc_tw = matmul2d_descriptor(32, 128, 32, false, false, false, matmul2d_descriptor::mode::multiply);
    matmul2d<desc_tw, execution_simdgroups<4>> op_tw;
    auto acc_w = op_tw.template get_destination_cooperative_tensor<nax_unqual_t<decltype(tTh)>, nax_unqual_t<decltype(tK)>, float>();
    op_tw.run(tTh, tK, acc_w);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (int i = int(sg); i < 32; i += 4) {
        if (i < ct) {
            const device float* vh = qkv_conv + ulong(t0 + i) * ulong(conv_dim) + ulong(q_dim * 2) + ulong(hv) * 128ul;
            float4 vv = reinterpret_cast<const device float4*>(vh)[lane];
            *reinterpret_cast<threadgroup half4*>(&sm_q[i * 128 + int(lane) * 4]) = half4(vv * sm_beta[i]);
        } else {
            *reinterpret_cast<threadgroup half4*>(&sm_q[i * 128 + int(lane) * 4]) = half4(0.0h);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    auto acc_u = op_tw.template get_destination_cooperative_tensor<nax_unqual_t<decltype(tTh)>, nax_unqual_t<decltype(tQ)>, float>();
    op_tw.run(tTh, tQ, acc_u);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (ushort e = 0; e < acc_w.get_capacity(); ++e) {
        if (!acc_w.is_valid_element(e)) continue;
        auto idx = acc_w.get_multidimensional_index(e);
        sm_k[int(idx[1]) * 128 + int(idx[0])] = half(acc_w[e]);
        sm_q[int(idx[1]) * 128 + int(idx[0])] = half(acc_u[e]);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (int i = int(sg); i < 32; i += 4) {
        *reinterpret_cast<device half4*>(W_out + i * 128 + int(lane) * 4) = *reinterpret_cast<threadgroup half4*>(&sm_k[i * 128 + int(lane) * 4]);
        *reinterpret_cast<device half4*>(U_out + i * 128 + int(lane) * 4) = *reinterpret_cast<threadgroup half4*>(&sm_q[i * 128 + int(lane) * 4]);
    }
}

kernel void mtl_nax_gdn_chunk32_state(
    device half* W_buf [[buffer(0)]],
    const device half* U_buf [[buffer(1)]],
    device half* Q_buf [[buffer(2)]],
    device half* K_buf [[buffer(3)]],
    device half* M_buf [[buffer(4)]],
    const device float* decay_buf [[buffer(5)]],
    device float* ssm_state [[buffer(6)]],
    device float* out [[buffer(7)]],
    constant NaxGdnChunkParams& p [[buffer(8)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    ushort lane [[thread_index_in_simdgroup]],
    ushort sg [[simdgroup_index_in_threadgroup]]
) {
    int r_blk = int(tgid.x);
    int hv = int(tgid.y);
    int row0 = r_blk * 16;
    bool state_f16 = (p.n_v_heads < 0);
    int nv = state_f16 ? -p.n_v_heads : p.n_v_heads;
    if (hv >= nv || row0 >= 128) return;

    threadgroup half sm_Sh[16 * 128];
    threadgroup half sm_Ut[16 * 32];
    threadgroup half sm_Uc[32 * 16];
    threadgroup float sm_tmp[16 * 32];
    threadgroup float sm_tmp2[16 * 32];
    threadgroup float sm_dS[16 * 128];

    ulong h_off = ulong(hv) * 16384ul;
    float s_reg[16];
    if (state_f16) {
        device half* ssm_h = reinterpret_cast<device half*>(ssm_state);
        for (int r = 0; r < 16; ++r) {
            half hv_s = ssm_h[h_off + ulong(row0 + r) * 128ul + ulong(tid)];
            s_reg[r] = float(hv_s);
            sm_Sh[r * 128 + int(tid)] = hv_s;
        }
    } else {
        for (int r = 0; r < 16; ++r) {
            float sv = ssm_state[h_off + ulong(row0 + r) * 128ul + ulong(tid)];
            s_reg[r] = sv;
            sm_Sh[r * 128 + int(tid)] = half(sv);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    tensor<threadgroup half, dextents<int, 2>, tensor_inline> tSh(sm_Sh, dextents<int, 2>(128, 16));
    tensor<threadgroup half, dextents<int, 2>, tensor_inline> tUt(sm_Ut, dextents<int, 2>(32, 16));
    tensor<threadgroup float, dextents<int, 2>, tensor_inline> tTmp(sm_tmp, dextents<int, 2>(32, 16));
    tensor<threadgroup float, dextents<int, 2>, tensor_inline> tTmp2(sm_tmp2, dextents<int, 2>(32, 16));
    tensor<threadgroup float, dextents<int, 2>, tensor_inline> tDs(sm_dS, dextents<int, 2>(128, 16));

    constexpr auto desc_ws = matmul2d_descriptor(16, 32, 128, false, true, false, matmul2d_descriptor::mode::multiply);
    constexpr auto desc_um = matmul2d_descriptor(16, 32, 32, false, true, false, matmul2d_descriptor::mode::multiply);
    constexpr auto desc_su = matmul2d_descriptor(16, 128, 32, false, false, false, matmul2d_descriptor::mode::multiply);
    matmul2d<desc_ws, execution_simdgroups<4>> op_ws;
    matmul2d<desc_um, execution_simdgroups<4>> op_um;
    matmul2d<desc_su, execution_simdgroups<4>> op_su;

    int tk = int(lane);
    int ut = int(tid >> 2);
    int uc4 = int(tid & 3u) * 4;
    for (int c = 0; c < p.n_chunks; ++c) {
        ulong ch_idx = ulong(hv) * ulong(p.n_chunks) + ulong(c);
        device half* Wc = W_buf + ch_idx * 4096ul;
        const device half* Uc = U_buf + ch_idx * 4096ul;
        device half* Qc = Q_buf + ch_idx * 4096ul;
        device half* Kc = K_buf + ch_idx * 4096ul;
        device half* Mc = M_buf + ch_idx * 1024ul;
        float dec = decay_buf[ch_idx];
        int t0 = c * 32;
        int ct = min(32, p.b_cnt - t0);

        *reinterpret_cast<threadgroup half4*>(&sm_Uc[ut * 16 + uc4]) = *reinterpret_cast<const device half4*>(Uc + ut * 128 + row0 + uc4);

        tensor<device half, dextents<int, 2>, tensor_inline> dWc(Wc, dextents<int, 2>(128, 32));
        auto acc_ws = op_ws.template get_destination_cooperative_tensor<nax_unqual_t<decltype(tSh)>, nax_unqual_t<decltype(dWc)>, float>();
        op_ws.run(tSh, dWc, acc_ws);
        acc_ws.store(tTmp);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (int r = int(sg); r < 16; r += 4) {
            sm_Ut[r * 32 + tk] = half(float(sm_Uc[tk * 16 + r]) - sm_tmp[r * 32 + tk]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        tensor<device half, dextents<int, 2>, tensor_inline> dQc(Qc, dextents<int, 2>(128, 32));
        auto acc_sq = op_ws.template get_destination_cooperative_tensor<nax_unqual_t<decltype(tSh)>, nax_unqual_t<decltype(dQc)>, float>();
        op_ws.run(tSh, dQc, acc_sq);
        acc_sq.store(tTmp);

        tensor<device half, dextents<int, 2>, tensor_inline> dMc(Mc, dextents<int, 2>(32, 32));
        auto acc_um = op_um.template get_destination_cooperative_tensor<nax_unqual_t<decltype(tUt)>, nax_unqual_t<decltype(dMc)>, float>();
        op_um.run(tUt, dMc, acc_um);
        acc_um.store(tTmp2);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (int r = int(sg); r < 16; r += 4) {
            sm_dS[tk * 16 + r] = sm_tmp[r * 32 + tk] + sm_tmp2[r * 32 + tk];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (ut < ct) {
            ulong ob = (ulong(t0 + ut) * ulong(nv) + ulong(hv)) * 128ul + ulong(row0 + uc4);
            *reinterpret_cast<device float4*>(out + ob) = *reinterpret_cast<const threadgroup float4*>(&sm_dS[ut * 16 + uc4]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        tensor<device half, dextents<int, 2>, tensor_inline> dKc(Kc, dextents<int, 2>(128, 32));
        auto acc_su = op_su.template get_destination_cooperative_tensor<nax_unqual_t<decltype(tUt)>, nax_unqual_t<decltype(dKc)>, float>();
        op_su.run(tUt, dKc, acc_su);
        acc_su.store(tDs);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (int r = 0; r < 16; ++r) {
            int idx = r * 128 + int(tid);
            float nv = fma(s_reg[r], dec, sm_dS[idx]);
            s_reg[r] = nv;
            sm_Sh[idx] = half(nv);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (state_f16) {
        device half* ssm_h = reinterpret_cast<device half*>(ssm_state);
        for (int r = 0; r < 16; ++r) {
            ssm_h[h_off + ulong(row0 + r) * 128ul + ulong(tid)] = half(s_reg[r]);
        }
    } else {
        for (int r = 0; r < 16; ++r) {
            ssm_state[h_off + ulong(row0 + r) * 128ul + ulong(tid)] = s_reg[r];
        }
    }
}

union NaxGdnR32Shared {
    struct {
        float tmp[32 * 32];
        float tmp2[32 * 32];
        half uc[32 * 32];
    } a;
    float dS[32 * 128];
};

kernel void mtl_nax_gdn_chunk32_state_r32(
    device half* W_buf [[buffer(0)]],
    const device half* U_buf [[buffer(1)]],
    device half* Q_buf [[buffer(2)]],
    device half* K_buf [[buffer(3)]],
    device half* M_buf [[buffer(4)]],
    const device float* decay_buf [[buffer(5)]],
    device float* ssm_state [[buffer(6)]],
    device float* out [[buffer(7)]],
    constant NaxGdnChunkParams& p [[buffer(8)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    ushort lane [[thread_index_in_simdgroup]],
    ushort sg [[simdgroup_index_in_threadgroup]]
) {
    int r_blk = int(tgid.x);
    int hv = int(tgid.y);
    int row0 = r_blk * 32;
    bool state_f16 = (p.n_v_heads < 0);
    int nv = state_f16 ? -p.n_v_heads : p.n_v_heads;
    if (hv >= nv || row0 >= 128) return;

    threadgroup half sm_Sh[32 * 128];
    threadgroup half sm_Ut[32 * 32];
    threadgroup NaxGdnR32Shared sm_u;

    ulong h_off = ulong(hv) * 16384ul;
    int col = int(tid & 127u);
    int r_half = int(tid >> 7);
    float s_reg[16];
    if (state_f16) {
        device half* ssm_h = reinterpret_cast<device half*>(ssm_state);
        for (int r = 0; r < 16; ++r) {
            int rr = r_half * 16 + r;
            half hv_s = ssm_h[h_off + ulong(row0 + rr) * 128ul + ulong(col)];
            s_reg[r] = float(hv_s);
            sm_Sh[rr * 128 + col] = hv_s;
        }
    } else {
        for (int r = 0; r < 16; ++r) {
            int rr = r_half * 16 + r;
            float sv = ssm_state[h_off + ulong(row0 + rr) * 128ul + ulong(col)];
            s_reg[r] = sv;
            sm_Sh[rr * 128 + col] = half(sv);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    tensor<threadgroup half, dextents<int, 2>, tensor_inline> tSh(sm_Sh, dextents<int, 2>(128, 32));
    tensor<threadgroup half, dextents<int, 2>, tensor_inline> tUt(sm_Ut, dextents<int, 2>(32, 32));
    tensor<threadgroup float, dextents<int, 2>, tensor_inline> tTmp(sm_u.a.tmp, dextents<int, 2>(32, 32));
    tensor<threadgroup float, dextents<int, 2>, tensor_inline> tTmp2(sm_u.a.tmp2, dextents<int, 2>(32, 32));
    tensor<threadgroup float, dextents<int, 2>, tensor_inline> tDs(sm_u.dS, dextents<int, 2>(128, 32));

    constexpr auto desc_ws = matmul2d_descriptor(32, 32, 128, false, true, false, matmul2d_descriptor::mode::multiply);
    constexpr auto desc_um = matmul2d_descriptor(32, 32, 32, false, true, false, matmul2d_descriptor::mode::multiply);
    constexpr auto desc_su = matmul2d_descriptor(32, 128, 32, false, false, false, matmul2d_descriptor::mode::multiply);
    matmul2d<desc_ws, execution_simdgroups<8>> op_ws;
    matmul2d<desc_um, execution_simdgroups<8>> op_um;
    matmul2d<desc_su, execution_simdgroups<8>> op_su;

    int tk = int(lane);
    int ut = int(tid >> 3);
    int uc4 = int(tid & 7u) * 4;
    for (int c = 0; c < p.n_chunks; ++c) {
        ulong ch_idx = ulong(hv) * ulong(p.n_chunks) + ulong(c);
        device half* Wc = W_buf + ch_idx * 4096ul;
        const device half* Uc = U_buf + ch_idx * 4096ul;
        device half* Qc = Q_buf + ch_idx * 4096ul;
        device half* Kc = K_buf + ch_idx * 4096ul;
        device half* Mc = M_buf + ch_idx * 1024ul;
        float dec = decay_buf[ch_idx];
        int t0 = c * 32;
        int ct = min(32, p.b_cnt - t0);

        *reinterpret_cast<threadgroup half4*>(&sm_u.a.uc[ut * 32 + uc4]) = *reinterpret_cast<const device half4*>(Uc + ut * 128 + row0 + uc4);

        tensor<device half, dextents<int, 2>, tensor_inline> dWc(Wc, dextents<int, 2>(128, 32));
        auto acc_ws = op_ws.template get_destination_cooperative_tensor<nax_unqual_t<decltype(tSh)>, nax_unqual_t<decltype(dWc)>, float>();
        op_ws.run(tSh, dWc, acc_ws);
        acc_ws.store(tTmp);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (int r = int(sg); r < 32; r += 8) {
            sm_Ut[r * 32 + tk] = half(float(sm_u.a.uc[tk * 32 + r]) - sm_u.a.tmp[r * 32 + tk]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        tensor<device half, dextents<int, 2>, tensor_inline> dQc(Qc, dextents<int, 2>(128, 32));
        auto acc_sq = op_ws.template get_destination_cooperative_tensor<nax_unqual_t<decltype(tSh)>, nax_unqual_t<decltype(dQc)>, float>();
        op_ws.run(tSh, dQc, acc_sq);
        acc_sq.store(tTmp);

        tensor<device half, dextents<int, 2>, tensor_inline> dMc(Mc, dextents<int, 2>(32, 32));
        auto acc_um = op_um.template get_destination_cooperative_tensor<nax_unqual_t<decltype(tUt)>, nax_unqual_t<decltype(dMc)>, float>();
        op_um.run(tUt, dMc, acc_um);
        acc_um.store(tTmp2);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (ut < ct) {
            float4 ov = float4(
                sm_u.a.tmp[(uc4 + 0) * 32 + ut] + sm_u.a.tmp2[(uc4 + 0) * 32 + ut],
                sm_u.a.tmp[(uc4 + 1) * 32 + ut] + sm_u.a.tmp2[(uc4 + 1) * 32 + ut],
                sm_u.a.tmp[(uc4 + 2) * 32 + ut] + sm_u.a.tmp2[(uc4 + 2) * 32 + ut],
                sm_u.a.tmp[(uc4 + 3) * 32 + ut] + sm_u.a.tmp2[(uc4 + 3) * 32 + ut]
            );
            ulong ob = (ulong(t0 + ut) * ulong(nv) + ulong(hv)) * 128ul + ulong(row0 + uc4);
            *reinterpret_cast<device float4*>(out + ob) = ov;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        tensor<device half, dextents<int, 2>, tensor_inline> dKc(Kc, dextents<int, 2>(128, 32));
        auto acc_su = op_su.template get_destination_cooperative_tensor<nax_unqual_t<decltype(tUt)>, nax_unqual_t<decltype(dKc)>, float>();
        op_su.run(tUt, dKc, acc_su);
        acc_su.store(tDs);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (int r = 0; r < 16; ++r) {
            int rr = r_half * 16 + r;
            int idx = rr * 128 + col;
            float nv_s = fma(s_reg[r], dec, sm_u.dS[idx]);
            s_reg[r] = nv_s;
            sm_Sh[idx] = half(nv_s);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (state_f16) {
        device half* ssm_h = reinterpret_cast<device half*>(ssm_state);
        for (int r = 0; r < 16; ++r) {
            int rr = r_half * 16 + r;
            ssm_h[h_off + ulong(row0 + rr) * 128ul + ulong(col)] = half(s_reg[r]);
        }
    } else {
        for (int r = 0; r < 16; ++r) {
            int rr = r_half * 16 + r;
            ssm_state[h_off + ulong(row0 + rr) * 128ul + ulong(col)] = s_reg[r];
        }
    }
}

kernel void mtl_nax_llm_moe_gu_act_prefill_n64_q4_tp(
    const device uchar* w_gate_exps [[buffer(0)]],
    const device uchar* w_up_exps [[buffer(1)]],
    const device uchar* x_raw [[buffer(2)]],
    const device int* d_act_exps [[buffer(3)]],
    const device int* d_exp_offsets [[buffer(4)]],
    const device int* d_exp_pairs [[buffer(5)]],
    const device int* d_n_act [[buffer(6)]],
    device q8_1_blk* act_q8 [[buffer(7)]],
    constant NaxQ4hcMoeGuGrpParams& p [[buffer(8)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    ushort lane [[thread_index_in_simdgroup]],
    ushort sg [[simdgroup_index_in_threadgroup]]
) {
    int grp = int(tgid.y);
    if (grp >= d_n_act[0]) return;
    int eid = d_act_exps[grp];
    int p0 = d_exp_offsets[grp];
    int p1 = d_exp_offsets[grp + 1];
    if (p0 >= p1) return;
    int n_tile = int(tgid.x) * 2 + int(sg >> 1);
    int row_base = n_tile * 32;
    int is_up = int(sg & 1);
    int nblk = p.k_dim >> 5;
    int n_tiles_ff = p.n_ff >> 5;
    ulong tile_bytes = ulong(nblk) * 576ul;
    const device uchar* wsrc = is_up ? w_up_exps : w_gate_exps;
    const device uchar* tbase = wsrc + (ulong(eid) * ulong(n_tiles_ff) + ulong(n_tile)) * tile_bytes;
    int cy = int(((lane >> 1u) & 3u) | ((lane >> 2u) & 4u));

    threadgroup float sm_g[4][16 * 32];
    threadgroup half sm_x[2][32 * 32];
    threadgroup int sm_pair[32];
    threadgroup int sm_tok[32];

    constexpr auto desc = matmul2d_descriptor(16, 32, 32, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroup> op;
    auto ct_b = op.template get_right_input_cooperative_tensor<half, half, float>();
    tensor<threadgroup half, dextents<int, 2>, tensor_inline> tA0(&sm_x[0][0], dextents<int, 2>(32, 16));
    tensor<threadgroup half, dextents<int, 2>, tensor_inline> tA1(&sm_x[1][0], dextents<int, 2>(32, 16));
    tensor<threadgroup half, dextents<int, 2>, tensor_inline> tA0_hi(&sm_x[0][16 * 32], dextents<int, 2>(32, 16));
    tensor<threadgroup half, dextents<int, 2>, tensor_inline> tA1_hi(&sm_x[1][16 * 32], dextents<int, 2>(32, 16));
    auto acc0 = op.template get_destination_cooperative_tensor<nax_unqual_t<decltype(tA0)>, nax_unqual_t<decltype(ct_b)>, float>();
    auto acc1 = op.template get_destination_cooperative_tensor<nax_unqual_t<decltype(tA0_hi)>, nax_unqual_t<decltype(ct_b)>, float>();

    int tm = int(tid >> 3);
    int c4 = int(tid & 7u);
    for (int cur = p0; cur < p1; cur += 32) {
        int nt = min(32, p1 - cur);
        if (int(tid) < nt) {
            int pr = d_exp_pairs[cur + int(tid)];
            sm_pair[tid] = pr;
            sm_tok[tid] = pr / p.topk;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (ushort e = 0; e < acc0.get_capacity(); ++e) {
            acc0[e] = 0.0f;
            acc1[e] = 0.0f;
        }
        for (int b0 = 0; b0 < nblk; b0 += 2) {
            if (tm < nt) {
                int tok_m = sm_tok[tm];
                *reinterpret_cast<threadgroup half4*>(&sm_x[0][tm * 32 + c4 * 4]) = nax_q4hc_load_x4(x_raw, tok_m, nblk, b0, c4, p.x_is_f16);
                *reinterpret_cast<threadgroup half4*>(&sm_x[1][tm * 32 + c4 * 4]) = (b0 + 1 < nblk) ? nax_q4hc_load_x4(x_raw, tok_m, nblk, b0 + 1, c4, p.x_is_f16) : half4(0.0h);
            } else {
                *reinterpret_cast<threadgroup half4*>(&sm_x[0][tm * 32 + c4 * 4]) = half4(0.0h);
                *reinterpret_cast<threadgroup half4*>(&sm_x[1][tm * 32 + c4 * 4]) = half4(0.0h);
            }
            if (nt > 16) {
                int tm2 = tm + 16;
                if (tm2 < nt) {
                    int tok_m2 = sm_tok[tm2];
                    *reinterpret_cast<threadgroup half4*>(&sm_x[0][tm2 * 32 + c4 * 4]) = nax_q4hc_load_x4(x_raw, tok_m2, nblk, b0, c4, p.x_is_f16);
                    *reinterpret_cast<threadgroup half4*>(&sm_x[1][tm2 * 32 + c4 * 4]) = (b0 + 1 < nblk) ? nax_q4hc_load_x4(x_raw, tok_m2, nblk, b0 + 1, c4, p.x_is_f16) : half4(0.0h);
                } else {
                    *reinterpret_cast<threadgroup half4*>(&sm_x[0][tm2 * 32 + c4 * 4]) = half4(0.0h);
                    *reinterpret_cast<threadgroup half4*>(&sm_x[1][tm2 * 32 + c4 * 4]) = half4(0.0h);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            #pragma unroll
            for (int kb = 0; kb < 2; ++kb) {
                int b = b0 + kb;
                if (b < nblk && row_base < p.n_ff) {
                    const device uchar* bp = tbase + ulong(b) * 576ul;
                    uint4 wv = reinterpret_cast<const device uint4*>(bp)[lane];
                    half4 dw = reinterpret_cast<const device half4*>(bp + 512ul)[cy];
                    uint w[4] = {wv.x, wv.y, wv.z, wv.w};
                    half d[4] = {dw.x, dw.y, dw.z, dw.w};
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
                    if (kb == 0) {
                        op.run(tA0, ct_b, acc0);
                        if (nt > 16) op.run(tA0_hi, ct_b, acc1);
                    } else {
                        op.run(tA1, ct_b, acc0);
                        if (nt > 16) op.run(tA1_hi, ct_b, acc1);
                    }
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        tensor<threadgroup float, dextents<int, 2>, tensor_inline> tS(&sm_g[sg][0], dextents<int, 2>(32, 16));
        acc0.store(tS);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        int nt0 = min(16, nt);
        int g_sg = int(sg & 2);
        int u_sg = g_sg + 1;
        if (row_base < p.n_ff) {
            for (int lm = is_up; lm < nt0; lm += 2) {
                int off = lm * 32 + int(lane);
                float y = (row_base + int(lane) < p.n_ff) ? nax_q4hc_act(sm_g[g_sg][off], sm_g[u_sg][off], p.act_kind) : 0.0f;
                nax_store_q8_1_from_simd(y, lane, act_q8 + ulong(sm_pair[lm]) * ulong(n_tiles_ff) + ulong(n_tile));
            }
        }
        if (nt > 16) {
            threadgroup_barrier(mem_flags::mem_threadgroup);
            acc1.store(tS);
            threadgroup_barrier(mem_flags::mem_threadgroup);
            int nt1 = nt - 16;
            if (row_base < p.n_ff) {
                for (int lm = is_up; lm < nt1; lm += 2) {
                    int off = lm * 32 + int(lane);
                    float y = (row_base + int(lane) < p.n_ff) ? nax_q4hc_act(sm_g[g_sg][off], sm_g[u_sg][off], p.act_kind) : 0.0f;
                    nax_store_q8_1_from_simd(y, lane, act_q8 + ulong(sm_pair[16 + lm]) * ulong(n_tiles_ff) + ulong(n_tile));
                }
            }
        }
        if (cur + 32 < p1) threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

kernel void mtl_nax_llm_moe_dn_prefill_n128_q4_tp(
    const device uchar* w_down_exps [[buffer(0)]],
    const device q8_1_blk* act_q8 [[buffer(1)]],
    const device float* d_wtop [[buffer(2)]],
    const device int* d_act_exps [[buffer(3)]],
    const device int* d_exp_offsets [[buffer(4)]],
    const device int* d_exp_pairs [[buffer(5)]],
    const device int* d_n_act [[buffer(6)]],
    device half* slots_f16 [[buffer(7)]],
    constant NaxQ4hcMoeDnGrpParams& p [[buffer(8)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    ushort lane [[thread_index_in_simdgroup]],
    ushort sg [[simdgroup_index_in_threadgroup]]
) {
    int grp = int(tgid.y);
    if (grp >= d_n_act[0]) return;
    int eid = d_act_exps[grp];
    int p0 = d_exp_offsets[grp];
    int p1 = d_exp_offsets[grp + 1];
    if (p0 >= p1) return;
    int n_tile = int(tgid.x) * 4 + int(sg);
    int row_base = n_tile * 32;
    int nblk = p.n_ff >> 5;
    int n_tiles_e = p.n_embd >> 5;
    ulong tile_bytes = ulong(nblk) * 576ul;
    const device uchar* tbase = w_down_exps + (ulong(eid) * ulong(n_tiles_e) + ulong(n_tile)) * tile_bytes;
    int cy = int(((lane >> 1u) & 3u) | ((lane >> 2u) & 4u));

    threadgroup float sm_g[4][16 * 32];
    threadgroup half sm_x[2][32 * 32];
    threadgroup int sm_pair[32];
    threadgroup float sm_wt[32];

    constexpr auto desc = matmul2d_descriptor(16, 32, 32, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroup> op;
    auto ct_b = op.template get_right_input_cooperative_tensor<half, half, float>();
    tensor<threadgroup half, dextents<int, 2>, tensor_inline> tA0(&sm_x[0][0], dextents<int, 2>(32, 16));
    tensor<threadgroup half, dextents<int, 2>, tensor_inline> tA1(&sm_x[1][0], dextents<int, 2>(32, 16));
    tensor<threadgroup half, dextents<int, 2>, tensor_inline> tA0_hi(&sm_x[0][16 * 32], dextents<int, 2>(32, 16));
    tensor<threadgroup half, dextents<int, 2>, tensor_inline> tA1_hi(&sm_x[1][16 * 32], dextents<int, 2>(32, 16));
    auto acc0 = op.template get_destination_cooperative_tensor<nax_unqual_t<decltype(tA0)>, nax_unqual_t<decltype(ct_b)>, float>();
    auto acc1 = op.template get_destination_cooperative_tensor<nax_unqual_t<decltype(tA0_hi)>, nax_unqual_t<decltype(ct_b)>, float>();

    int tm = int(tid >> 3);
    int c4 = int(tid & 7u);
    for (int cur = p0; cur < p1; cur += 32) {
        int nt = min(32, p1 - cur);
        if (int(tid) < nt) {
            int pr = d_exp_pairs[cur + int(tid)];
            sm_pair[tid] = pr;
            sm_wt[tid] = d_wtop[pr];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (ushort e = 0; e < acc0.get_capacity(); ++e) {
            acc0[e] = 0.0f;
            acc1[e] = 0.0f;
        }
        for (int b0 = 0; b0 < nblk; b0 += 2) {
            for (int ksub = 0; ksub < 2; ++ksub) {
                if (tm < nt && b0 + ksub < nblk) {
                    q8_1_blk xb = act_q8[ulong(sm_pair[tm]) * ulong(nblk) + ulong(b0 + ksub)];
                    *reinterpret_cast<threadgroup half4*>(&sm_x[ksub][tm * 32 + c4 * 4]) = half4(xb.q[c4]) * half(xb.d);
                } else {
                    *reinterpret_cast<threadgroup half4*>(&sm_x[ksub][tm * 32 + c4 * 4]) = half4(0.0h);
                }
                if (nt > 16) {
                    int tm2 = tm + 16;
                    if (tm2 < nt && b0 + ksub < nblk) {
                        q8_1_blk xb2 = act_q8[ulong(sm_pair[tm2]) * ulong(nblk) + ulong(b0 + ksub)];
                        *reinterpret_cast<threadgroup half4*>(&sm_x[ksub][tm2 * 32 + c4 * 4]) = half4(xb2.q[c4]) * half(xb2.d);
                    } else {
                        *reinterpret_cast<threadgroup half4*>(&sm_x[ksub][tm2 * 32 + c4 * 4]) = half4(0.0h);
                    }
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            #pragma unroll
            for (int kb = 0; kb < 2; ++kb) {
                int b = b0 + kb;
                if (b < nblk && row_base < p.n_embd) {
                    const device uchar* bp = tbase + ulong(b) * 576ul;
                    uint4 wv = reinterpret_cast<const device uint4*>(bp)[lane];
                    half4 dw = reinterpret_cast<const device half4*>(bp + 512ul)[cy];
                    uint w[4] = {wv.x, wv.y, wv.z, wv.w};
                    half d[4] = {dw.x, dw.y, dw.z, dw.w};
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
                    if (kb == 0) {
                        op.run(tA0, ct_b, acc0);
                        if (nt > 16) op.run(tA0_hi, ct_b, acc1);
                    } else {
                        op.run(tA1, ct_b, acc0);
                        if (nt > 16) op.run(tA1_hi, ct_b, acc1);
                    }
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        tensor<threadgroup float, dextents<int, 2>, tensor_inline> tS(&sm_g[sg][0], dextents<int, 2>(32, 16));
        acc0.store(tS);
        simdgroup_barrier(mem_flags::mem_threadgroup);
        int nt0 = min(16, nt);
        if (row_base + int(lane) < p.n_embd) {
            for (int lm = 0; lm < nt0; ++lm) {
                slots_f16[ulong(sm_pair[lm]) * ulong(p.n_embd) + ulong(row_base + int(lane))] = half(sm_wt[lm] * sm_g[sg][lm * 32 + int(lane)]);
            }
        }
        if (nt > 16) {
            simdgroup_barrier(mem_flags::mem_threadgroup);
            acc1.store(tS);
            simdgroup_barrier(mem_flags::mem_threadgroup);
            int nt1 = nt - 16;
            if (row_base + int(lane) < p.n_embd) {
                for (int lm = 0; lm < nt1; ++lm) {
                    slots_f16[ulong(sm_pair[16 + lm]) * ulong(p.n_embd) + ulong(row_base + int(lane))] = half(sm_wt[16 + lm] * sm_g[sg][lm * 32 + int(lane)]);
                }
            }
        }
        if (cur + 32 < p1) threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

kernel void mtl_nax_llm_moe_gu_act_prefill_n128_f16_q4_tp(
    const device uchar* w_gate_exps [[buffer(0)]],
    const device uchar* w_up_exps [[buffer(1)]],
    const device uchar* x_raw [[buffer(2)]],
    const device int* d_act_exps [[buffer(3)]],
    const device int* d_exp_offsets [[buffer(4)]],
    const device int* d_exp_pairs [[buffer(5)]],
    const device int* d_n_act [[buffer(6)]],
    device half* act_f16 [[buffer(7)]],
    constant NaxQ4hcMoeGuGrpParams& p [[buffer(8)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    ushort lane [[thread_index_in_simdgroup]],
    ushort sg [[simdgroup_index_in_threadgroup]]
) {
    int grp = int(tgid.y);
    if (grp >= d_n_act[0]) return;
    int eid = d_act_exps[grp];
    int p0 = d_exp_offsets[grp];
    int p1 = d_exp_offsets[grp + 1];
    if (p0 >= p1) return;
    int n_tile = int(tgid.x) * 4 + int(sg >> 1);
    int row_base = n_tile * 32;
    int is_up = int(sg & 1);
    int nblk = p.k_dim >> 5;
    int n_tiles_ff = p.n_ff >> 5;
    ulong tile_bytes = ulong(nblk) * 576ul;
    const device uchar* wsrc = is_up ? w_up_exps : w_gate_exps;
    const device uchar* tbase = wsrc + (ulong(eid) * ulong(n_tiles_ff) + ulong(n_tile)) * tile_bytes;
    int cy = int(((lane >> 1u) & 3u) | ((lane >> 2u) & 4u));

    threadgroup uint sm_buf[4096];
    threadgroup int sm_pair[32];
    threadgroup int sm_tok[32];
    threadgroup half* sm_x = reinterpret_cast<threadgroup half*>(sm_buf);
    threadgroup float* sm_g = reinterpret_cast<threadgroup float*>(sm_buf);

    constexpr auto desc = matmul2d_descriptor(16, 32, 32, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroup> op;
    auto ct_b = op.template get_right_input_cooperative_tensor<half, half, float>();
    tensor<threadgroup half, dextents<int, 2>, tensor_inline> tA0(sm_x, dextents<int, 2>(32, 16));
    auto acc0 = op.template get_destination_cooperative_tensor<nax_unqual_t<decltype(tA0)>, nax_unqual_t<decltype(ct_b)>, float>();
    auto acc1 = op.template get_destination_cooperative_tensor<nax_unqual_t<decltype(tA0)>, nax_unqual_t<decltype(ct_b)>, float>();

    int tm = int(tid >> 3);
    int c4 = int(tid & 7u);
    int tm16 = int(tid >> 4);
    int kb_par = int((tid >> 3) & 1u);
    bool rvalid = (row_base < p.n_ff);
    for (int cur = p0; cur < p1; cur += 32) {
        int nt = min(32, p1 - cur);
        if (int(tid) < nt) {
            int pr = d_exp_pairs[cur + int(tid)];
            sm_pair[tid] = pr;
            sm_tok[tid] = pr / p.topk;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (ushort e = 0; e < acc0.get_capacity(); ++e) {
            acc0[e] = 0.0f;
            acc1[e] = 0.0f;
        }
        if (nt <= 16) {
            for (int b0 = 0; b0 < nblk; b0 += 8) {
                if (tm16 < nt) {
                    int tok_m = sm_tok[tm16];
                    #pragma unroll
                    for (int kb = 0; kb < 8; kb += 2) {
                        int kbi = kb + kb_par;
                        *reinterpret_cast<threadgroup half4*>(sm_x + kbi * 512 + tm16 * 32 + c4 * 4) = nax_q4hc_load_x4(x_raw, tok_m, nblk, b0 + kbi, c4, p.x_is_f16);
                    }
                } else {
                    #pragma unroll
                    for (int kb = 0; kb < 8; kb += 2) {
                        int kbi = kb + kb_par;
                        *reinterpret_cast<threadgroup half4*>(sm_x + kbi * 512 + tm16 * 32 + c4 * 4) = half4(0.0h);
                    }
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                if (rvalid) {
                    #pragma unroll
                    for (int kb = 0; kb < 8; ++kb) {
                        const device uchar* bp = tbase + ulong(b0 + kb) * 576ul;
                        uint4 wv = reinterpret_cast<const device uint4*>(bp)[lane];
                        half4 dw = reinterpret_cast<const device half4*>(bp + 512ul)[cy];
                        uint w[4] = {wv.x, wv.y, wv.z, wv.w};
                        half d[4] = {dw.x, dw.y, dw.z, dw.w};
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
                        tensor<threadgroup half, dextents<int, 2>, tensor_inline> tAk(sm_x + kb * 512, dextents<int, 2>(32, 16));
                        op.run(tAk, ct_b, acc0);
                    }
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
        } else {
            for (int b0 = 0; b0 < nblk; b0 += 8) {
                if (tm < nt) {
                    int tok_m = sm_tok[tm];
                    #pragma unroll
                    for (int kb = 0; kb < 8; ++kb) {
                        *reinterpret_cast<threadgroup half4*>(sm_x + kb * 1024 + tm * 32 + c4 * 4) = nax_q4hc_load_x4(x_raw, tok_m, nblk, b0 + kb, c4, p.x_is_f16);
                    }
                } else {
                    #pragma unroll
                    for (int kb = 0; kb < 8; ++kb) {
                        *reinterpret_cast<threadgroup half4*>(sm_x + kb * 1024 + tm * 32 + c4 * 4) = half4(0.0h);
                    }
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                if (rvalid) {
                    #pragma unroll
                    for (int kb = 0; kb < 8; ++kb) {
                        const device uchar* bp = tbase + ulong(b0 + kb) * 576ul;
                        uint4 wv = reinterpret_cast<const device uint4*>(bp)[lane];
                        half4 dw = reinterpret_cast<const device half4*>(bp + 512ul)[cy];
                        uint w[4] = {wv.x, wv.y, wv.z, wv.w};
                        half d[4] = {dw.x, dw.y, dw.z, dw.w};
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
                        tensor<threadgroup half, dextents<int, 2>, tensor_inline> tAk(sm_x + kb * 1024, dextents<int, 2>(32, 16));
                        tensor<threadgroup half, dextents<int, 2>, tensor_inline> tAk_hi(sm_x + kb * 1024 + 512, dextents<int, 2>(32, 16));
                        op.run(tAk, ct_b, acc0);
                        op.run(tAk_hi, ct_b, acc1);
                    }
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
        }
        tensor<threadgroup float, dextents<int, 2>, tensor_inline> tS(sm_g + int(sg) * 512, dextents<int, 2>(32, 16));
        acc0.store(tS);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        int nt0 = min(16, nt);
        int g_sg = int(sg & 6);
        int u_sg = g_sg + 1;
        int col = row_base + int(lane);
        if (col < p.n_ff) {
            for (int lm = is_up; lm < nt0; lm += 2) {
                int off = lm * 32 + int(lane);
                float y = nax_q4hc_act(sm_g[g_sg * 512 + off], sm_g[u_sg * 512 + off], p.act_kind);
                act_f16[ulong(sm_pair[lm]) * ulong(p.n_ff) + ulong(col)] = half(y);
            }
        }
        if (nt > 16) {
            threadgroup_barrier(mem_flags::mem_threadgroup);
            acc1.store(tS);
            threadgroup_barrier(mem_flags::mem_threadgroup);
            int nt1 = nt - 16;
            if (col < p.n_ff) {
                for (int lm = is_up; lm < nt1; lm += 2) {
                    int off = lm * 32 + int(lane);
                    float y = nax_q4hc_act(sm_g[g_sg * 512 + off], sm_g[u_sg * 512 + off], p.act_kind);
                    act_f16[ulong(sm_pair[16 + lm]) * ulong(p.n_ff) + ulong(col)] = half(y);
                }
            }
        }
        if (cur + 32 < p1) threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

kernel void mtl_nax_llm_moe_dn_prefill_n256_f16_q4_tp(
    const device uchar* w_down_exps [[buffer(0)]],
    const device half* act_f16 [[buffer(1)]],
    const device float* d_wtop [[buffer(2)]],
    const device int* d_act_exps [[buffer(3)]],
    const device int* d_exp_offsets [[buffer(4)]],
    const device int* d_exp_pairs [[buffer(5)]],
    const device int* d_n_act [[buffer(6)]],
    device half* slots_f16 [[buffer(7)]],
    constant NaxQ4hcMoeDnGrpParams& p [[buffer(8)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    ushort lane [[thread_index_in_simdgroup]],
    ushort sg [[simdgroup_index_in_threadgroup]]
) {
    int grp = int(tgid.y);
    if (grp >= d_n_act[0]) return;
    int eid = d_act_exps[grp];
    int p0 = d_exp_offsets[grp];
    int p1 = d_exp_offsets[grp + 1];
    if (p0 >= p1) return;
    int n_tile = int(tgid.x) * 8 + int(sg);
    int row_base = n_tile * 32;
    int nblk = p.n_ff >> 5;
    int n_tiles_e = p.n_embd >> 5;
    ulong tile_bytes = ulong(nblk) * 576ul;
    const device uchar* tbase = w_down_exps + (ulong(eid) * ulong(n_tiles_e) + ulong(n_tile)) * tile_bytes;
    int cy = int(((lane >> 1u) & 3u) | ((lane >> 2u) & 4u));

    threadgroup uint sm_buf[4096];
    threadgroup int sm_pair[32];
    threadgroup float sm_wt[32];
    threadgroup half* sm_x = reinterpret_cast<threadgroup half*>(sm_buf);
    threadgroup float* sm_g = reinterpret_cast<threadgroup float*>(sm_buf);

    constexpr auto desc = matmul2d_descriptor(16, 32, 32, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroup> op;
    auto ct_b = op.template get_right_input_cooperative_tensor<half, half, float>();
    tensor<threadgroup half, dextents<int, 2>, tensor_inline> tA0(sm_x, dextents<int, 2>(32, 16));
    auto acc0 = op.template get_destination_cooperative_tensor<nax_unqual_t<decltype(tA0)>, nax_unqual_t<decltype(ct_b)>, float>();
    auto acc1 = op.template get_destination_cooperative_tensor<nax_unqual_t<decltype(tA0)>, nax_unqual_t<decltype(ct_b)>, float>();

    int tm = int(tid >> 3);
    int c4 = int(tid & 7u);
    int tm16 = int(tid >> 4);
    int kb_par = int((tid >> 3) & 1u);
    bool rvalid = (row_base < p.n_embd);
    for (int cur = p0; cur < p1; cur += 32) {
        int nt = min(32, p1 - cur);
        if (int(tid) < nt) {
            int pr = d_exp_pairs[cur + int(tid)];
            sm_pair[tid] = pr;
            sm_wt[tid] = d_wtop[pr];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (ushort e = 0; e < acc0.get_capacity(); ++e) {
            acc0[e] = 0.0f;
            acc1[e] = 0.0f;
        }
        if (nt <= 16) {
            for (int b0 = 0; b0 < nblk; b0 += 8) {
                if (tm16 < nt) {
                    ulong ab = ulong(sm_pair[tm16]) * ulong(p.n_ff) + ulong(b0 * 32 + c4 * 4);
                    #pragma unroll
                    for (int kb = 0; kb < 8; kb += 2) {
                        int kbi = kb + kb_par;
                        *reinterpret_cast<threadgroup half4*>(sm_x + kbi * 512 + tm16 * 32 + c4 * 4) = *reinterpret_cast<const device half4*>(act_f16 + ab + ulong(kbi * 32));
                    }
                } else {
                    #pragma unroll
                    for (int kb = 0; kb < 8; kb += 2) {
                        int kbi = kb + kb_par;
                        *reinterpret_cast<threadgroup half4*>(sm_x + kbi * 512 + tm16 * 32 + c4 * 4) = half4(0.0h);
                    }
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                if (rvalid) {
                    #pragma unroll
                    for (int kb = 0; kb < 8; ++kb) {
                        const device uchar* bp = tbase + ulong(b0 + kb) * 576ul;
                        uint4 wv = reinterpret_cast<const device uint4*>(bp)[lane];
                        half4 dw = reinterpret_cast<const device half4*>(bp + 512ul)[cy];
                        uint w[4] = {wv.x, wv.y, wv.z, wv.w};
                        half d[4] = {dw.x, dw.y, dw.z, dw.w};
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
                        tensor<threadgroup half, dextents<int, 2>, tensor_inline> tAk(sm_x + kb * 512, dextents<int, 2>(32, 16));
                        op.run(tAk, ct_b, acc0);
                    }
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
        } else {
            for (int b0 = 0; b0 < nblk; b0 += 8) {
                if (tm < nt) {
                    ulong ab = ulong(sm_pair[tm]) * ulong(p.n_ff) + ulong(b0 * 32 + c4 * 4);
                    #pragma unroll
                    for (int kb = 0; kb < 8; ++kb) {
                        *reinterpret_cast<threadgroup half4*>(sm_x + kb * 1024 + tm * 32 + c4 * 4) = *reinterpret_cast<const device half4*>(act_f16 + ab + ulong(kb * 32));
                    }
                } else {
                    #pragma unroll
                    for (int kb = 0; kb < 8; ++kb) {
                        *reinterpret_cast<threadgroup half4*>(sm_x + kb * 1024 + tm * 32 + c4 * 4) = half4(0.0h);
                    }
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                if (rvalid) {
                    #pragma unroll
                    for (int kb = 0; kb < 8; ++kb) {
                        const device uchar* bp = tbase + ulong(b0 + kb) * 576ul;
                        uint4 wv = reinterpret_cast<const device uint4*>(bp)[lane];
                        half4 dw = reinterpret_cast<const device half4*>(bp + 512ul)[cy];
                        uint w[4] = {wv.x, wv.y, wv.z, wv.w};
                        half d[4] = {dw.x, dw.y, dw.z, dw.w};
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
                        tensor<threadgroup half, dextents<int, 2>, tensor_inline> tAk(sm_x + kb * 1024, dextents<int, 2>(32, 16));
                        tensor<threadgroup half, dextents<int, 2>, tensor_inline> tAk_hi(sm_x + kb * 1024 + 512, dextents<int, 2>(32, 16));
                        op.run(tAk, ct_b, acc0);
                        op.run(tAk_hi, ct_b, acc1);
                    }
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
        }
        tensor<threadgroup float, dextents<int, 2>, tensor_inline> tS(sm_g + int(sg) * 512, dextents<int, 2>(32, 16));
        acc0.store(tS);
        simdgroup_barrier(mem_flags::mem_threadgroup);
        int nt0 = min(16, nt);
        int col = row_base + int(lane);
        if (col < p.n_embd) {
            for (int lm = 0; lm < nt0; ++lm) {
                slots_f16[ulong(sm_pair[lm]) * ulong(p.n_embd) + ulong(col)] = half(sm_g[int(sg) * 512 + lm * 32 + int(lane)] * sm_wt[lm]);
            }
        }
        if (nt > 16) {
            simdgroup_barrier(mem_flags::mem_threadgroup);
            acc1.store(tS);
            simdgroup_barrier(mem_flags::mem_threadgroup);
            int nt1 = nt - 16;
            if (col < p.n_embd) {
                for (int lm = 0; lm < nt1; ++lm) {
                    slots_f16[ulong(sm_pair[16 + lm]) * ulong(p.n_embd) + ulong(col)] = half(sm_g[int(sg) * 512 + lm * 32 + int(lane)] * sm_wt[16 + lm]);
                }
            }
        }
        if (cur + 32 < p1) threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

kernel void mtl_nax_llm_moe_gu_act_prefill_n64_f16_q4_tp(
    const device uchar* w_gate_exps [[buffer(0)]],
    const device uchar* w_up_exps [[buffer(1)]],
    const device uchar* x_raw [[buffer(2)]],
    const device int* d_act_exps [[buffer(3)]],
    const device int* d_exp_offsets [[buffer(4)]],
    const device int* d_exp_pairs [[buffer(5)]],
    const device int* d_n_act [[buffer(6)]],
    device half* act_f16 [[buffer(7)]],
    constant NaxQ4hcMoeGuGrpParams& p [[buffer(8)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    ushort lane [[thread_index_in_simdgroup]],
    ushort sg [[simdgroup_index_in_threadgroup]]
) {
    int grp = int(tgid.y);
    if (grp >= d_n_act[0]) return;
    int eid = d_act_exps[grp];
    int p0 = d_exp_offsets[grp];
    int p1 = d_exp_offsets[grp + 1];
    if (p0 >= p1) return;
    int n_tile = int(tgid.x) * 2 + int(sg >> 1);
    int row_base = n_tile * 32;
    int is_up = int(sg & 1);
    int nblk = p.k_dim >> 5;
    int n_tiles_ff = p.n_ff >> 5;
    ulong tile_bytes = ulong(nblk) * 576ul;
    const device uchar* wsrc = is_up ? w_up_exps : w_gate_exps;
    const device uchar* tbase = wsrc + (ulong(eid) * ulong(n_tiles_ff) + ulong(n_tile)) * tile_bytes;
    int cy = int(((lane >> 1u) & 3u) | ((lane >> 2u) & 4u));

    threadgroup uint sm_buf[2048];
    threadgroup int sm_pair[32];
    threadgroup int sm_tok[32];
    threadgroup half* sm_x = reinterpret_cast<threadgroup half*>(sm_buf);
    threadgroup float* sm_g = reinterpret_cast<threadgroup float*>(sm_buf);

    constexpr auto desc = matmul2d_descriptor(16, 32, 32, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroup> op;
    auto ct_b = op.template get_right_input_cooperative_tensor<half, half, float>();
    tensor<threadgroup half, dextents<int, 2>, tensor_inline> tA0(sm_x, dextents<int, 2>(32, 16));
    auto acc0 = op.template get_destination_cooperative_tensor<nax_unqual_t<decltype(tA0)>, nax_unqual_t<decltype(ct_b)>, float>();
    auto acc1 = op.template get_destination_cooperative_tensor<nax_unqual_t<decltype(tA0)>, nax_unqual_t<decltype(ct_b)>, float>();

    int tm = int(tid >> 3);
    int c4 = int(tid & 7u);
    bool rvalid = (row_base < p.n_ff);
    for (int cur = p0; cur < p1; cur += 32) {
        int nt = min(32, p1 - cur);
        if (int(tid) < nt) {
            int pr = d_exp_pairs[cur + int(tid)];
            sm_pair[tid] = pr;
            sm_tok[tid] = pr / p.topk;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (ushort e = 0; e < acc0.get_capacity(); ++e) {
            acc0[e] = 0.0f;
            acc1[e] = 0.0f;
        }
        for (int b0 = 0; b0 < nblk; b0 += 4) {
            if (tm < nt) {
                int tok_m = sm_tok[tm];
                #pragma unroll
                for (int kb = 0; kb < 4; ++kb) {
                    *reinterpret_cast<threadgroup half4*>(sm_x + kb * 1024 + tm * 32 + c4 * 4) = nax_q4hc_load_x4(x_raw, tok_m, nblk, b0 + kb, c4, p.x_is_f16);
                }
            } else {
                #pragma unroll
                for (int kb = 0; kb < 4; ++kb) {
                    *reinterpret_cast<threadgroup half4*>(sm_x + kb * 1024 + tm * 32 + c4 * 4) = half4(0.0h);
                }
            }
            if (nt > 16) {
                int tm2 = tm + 16;
                if (tm2 < nt) {
                    int tok_m2 = sm_tok[tm2];
                    #pragma unroll
                    for (int kb = 0; kb < 4; ++kb) {
                        *reinterpret_cast<threadgroup half4*>(sm_x + kb * 1024 + tm2 * 32 + c4 * 4) = nax_q4hc_load_x4(x_raw, tok_m2, nblk, b0 + kb, c4, p.x_is_f16);
                    }
                } else {
                    #pragma unroll
                    for (int kb = 0; kb < 4; ++kb) {
                        *reinterpret_cast<threadgroup half4*>(sm_x + kb * 1024 + tm2 * 32 + c4 * 4) = half4(0.0h);
                    }
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (rvalid) {
                #pragma unroll
                for (int kb = 0; kb < 4; ++kb) {
                    const device uchar* bp = tbase + ulong(b0 + kb) * 576ul;
                    uint4 wv = reinterpret_cast<const device uint4*>(bp)[lane];
                    half4 dw = reinterpret_cast<const device half4*>(bp + 512ul)[cy];
                    uint w[4] = {wv.x, wv.y, wv.z, wv.w};
                    half d[4] = {dw.x, dw.y, dw.z, dw.w};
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
                    tensor<threadgroup half, dextents<int, 2>, tensor_inline> tAk(sm_x + kb * 1024, dextents<int, 2>(32, 16));
                    op.run(tAk, ct_b, acc0);
                    if (nt > 16) {
                        tensor<threadgroup half, dextents<int, 2>, tensor_inline> tAk_hi(sm_x + kb * 1024 + 512, dextents<int, 2>(32, 16));
                        op.run(tAk_hi, ct_b, acc1);
                    }
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        tensor<threadgroup float, dextents<int, 2>, tensor_inline> tS(sm_g + int(sg) * 512, dextents<int, 2>(32, 16));
        acc0.store(tS);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        int nt0 = min(16, nt);
        int g_sg = int(sg & 2);
        int u_sg = g_sg + 1;
        int col = row_base + int(lane);
        if (col < p.n_ff) {
            for (int lm = is_up; lm < nt0; lm += 2) {
                int off = lm * 32 + int(lane);
                float y = nax_q4hc_act(sm_g[g_sg * 512 + off], sm_g[u_sg * 512 + off], p.act_kind);
                act_f16[ulong(sm_pair[lm]) * ulong(p.n_ff) + ulong(col)] = half(y);
            }
        }
        if (nt > 16) {
            threadgroup_barrier(mem_flags::mem_threadgroup);
            acc1.store(tS);
            threadgroup_barrier(mem_flags::mem_threadgroup);
            int nt1 = nt - 16;
            if (col < p.n_ff) {
                for (int lm = is_up; lm < nt1; lm += 2) {
                    int off = lm * 32 + int(lane);
                    float y = nax_q4hc_act(sm_g[g_sg * 512 + off], sm_g[u_sg * 512 + off], p.act_kind);
                    act_f16[ulong(sm_pair[16 + lm]) * ulong(p.n_ff) + ulong(col)] = half(y);
                }
            }
        }
        if (cur + 32 < p1) threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

kernel void mtl_nax_llm_moe_dn_prefill_n128_f16_q4_tp(
    const device uchar* w_down_exps [[buffer(0)]],
    const device half* act_f16 [[buffer(1)]],
    const device float* d_wtop [[buffer(2)]],
    const device int* d_act_exps [[buffer(3)]],
    const device int* d_exp_offsets [[buffer(4)]],
    const device int* d_exp_pairs [[buffer(5)]],
    const device int* d_n_act [[buffer(6)]],
    device half* slots_f16 [[buffer(7)]],
    constant NaxQ4hcMoeDnGrpParams& p [[buffer(8)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    ushort lane [[thread_index_in_simdgroup]],
    ushort sg [[simdgroup_index_in_threadgroup]]
) {
    int grp = int(tgid.y);
    if (grp >= d_n_act[0]) return;
    int eid = d_act_exps[grp];
    int p0 = d_exp_offsets[grp];
    int p1 = d_exp_offsets[grp + 1];
    if (p0 >= p1) return;
    int n_tile = int(tgid.x) * 4 + int(sg);
    int row_base = n_tile * 32;
    int nblk = p.n_ff >> 5;
    int n_tiles_e = p.n_embd >> 5;
    ulong tile_bytes = ulong(nblk) * 576ul;
    const device uchar* tbase = w_down_exps + (ulong(eid) * ulong(n_tiles_e) + ulong(n_tile)) * tile_bytes;
    int cy = int(((lane >> 1u) & 3u) | ((lane >> 2u) & 4u));

    threadgroup uint sm_buf[2048];
    threadgroup int sm_pair[32];
    threadgroup float sm_wt[32];
    threadgroup half* sm_x = reinterpret_cast<threadgroup half*>(sm_buf);
    threadgroup float* sm_g = reinterpret_cast<threadgroup float*>(sm_buf);

    constexpr auto desc = matmul2d_descriptor(16, 32, 32, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroup> op;
    auto ct_b = op.template get_right_input_cooperative_tensor<half, half, float>();
    tensor<threadgroup half, dextents<int, 2>, tensor_inline> tA0(sm_x, dextents<int, 2>(32, 16));
    auto acc0 = op.template get_destination_cooperative_tensor<nax_unqual_t<decltype(tA0)>, nax_unqual_t<decltype(ct_b)>, float>();
    auto acc1 = op.template get_destination_cooperative_tensor<nax_unqual_t<decltype(tA0)>, nax_unqual_t<decltype(ct_b)>, float>();

    int tm = int(tid >> 3);
    int c4 = int(tid & 7u);
    bool rvalid = (row_base < p.n_embd);
    for (int cur = p0; cur < p1; cur += 32) {
        int nt = min(32, p1 - cur);
        if (int(tid) < nt) {
            int pr = d_exp_pairs[cur + int(tid)];
            sm_pair[tid] = pr;
            sm_wt[tid] = d_wtop[pr];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (ushort e = 0; e < acc0.get_capacity(); ++e) {
            acc0[e] = 0.0f;
            acc1[e] = 0.0f;
        }
        for (int b0 = 0; b0 < nblk; b0 += 4) {
            if (tm < nt) {
                ulong ab = ulong(sm_pair[tm]) * ulong(p.n_ff) + ulong(b0 * 32 + c4 * 4);
                #pragma unroll
                for (int kb = 0; kb < 4; ++kb) {
                    *reinterpret_cast<threadgroup half4*>(sm_x + kb * 1024 + tm * 32 + c4 * 4) = *reinterpret_cast<const device half4*>(act_f16 + ab + ulong(kb * 32));
                }
            } else {
                #pragma unroll
                for (int kb = 0; kb < 4; ++kb) {
                    *reinterpret_cast<threadgroup half4*>(sm_x + kb * 1024 + tm * 32 + c4 * 4) = half4(0.0h);
                }
            }
            if (nt > 16) {
                int tm2 = tm + 16;
                if (tm2 < nt) {
                    ulong ab2 = ulong(sm_pair[tm2]) * ulong(p.n_ff) + ulong(b0 * 32 + c4 * 4);
                    #pragma unroll
                    for (int kb = 0; kb < 4; ++kb) {
                        *reinterpret_cast<threadgroup half4*>(sm_x + kb * 1024 + tm2 * 32 + c4 * 4) = *reinterpret_cast<const device half4*>(act_f16 + ab2 + ulong(kb * 32));
                    }
                } else {
                    #pragma unroll
                    for (int kb = 0; kb < 4; ++kb) {
                        *reinterpret_cast<threadgroup half4*>(sm_x + kb * 1024 + tm2 * 32 + c4 * 4) = half4(0.0h);
                    }
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (rvalid) {
                #pragma unroll
                for (int kb = 0; kb < 4; ++kb) {
                    const device uchar* bp = tbase + ulong(b0 + kb) * 576ul;
                    uint4 wv = reinterpret_cast<const device uint4*>(bp)[lane];
                    half4 dw = reinterpret_cast<const device half4*>(bp + 512ul)[cy];
                    uint w[4] = {wv.x, wv.y, wv.z, wv.w};
                    half d[4] = {dw.x, dw.y, dw.z, dw.w};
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
                    tensor<threadgroup half, dextents<int, 2>, tensor_inline> tAk(sm_x + kb * 1024, dextents<int, 2>(32, 16));
                    op.run(tAk, ct_b, acc0);
                    if (nt > 16) {
                        tensor<threadgroup half, dextents<int, 2>, tensor_inline> tAk_hi(sm_x + kb * 1024 + 512, dextents<int, 2>(32, 16));
                        op.run(tAk_hi, ct_b, acc1);
                    }
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        tensor<threadgroup float, dextents<int, 2>, tensor_inline> tS(sm_g + int(sg) * 512, dextents<int, 2>(32, 16));
        acc0.store(tS);
        simdgroup_barrier(mem_flags::mem_threadgroup);
        int nt0 = min(16, nt);
        if (row_base + int(lane) < p.n_embd) {
            for (int lm = 0; lm < nt0; ++lm) {
                slots_f16[ulong(sm_pair[lm]) * ulong(p.n_embd) + ulong(row_base + int(lane))] = half(sm_wt[lm] * sm_g[int(sg) * 512 + lm * 32 + int(lane)]);
            }
        }
        if (nt > 16) {
            simdgroup_barrier(mem_flags::mem_threadgroup);
            acc1.store(tS);
            simdgroup_barrier(mem_flags::mem_threadgroup);
            int nt1 = nt - 16;
            if (row_base + int(lane) < p.n_embd) {
                for (int lm = 0; lm < nt1; ++lm) {
                    slots_f16[ulong(sm_pair[16 + lm]) * ulong(p.n_embd) + ulong(row_base + int(lane))] = half(sm_wt[16 + lm] * sm_g[int(sg) * 512 + lm * 32 + int(lane)]);
                }
            }
        }
        if (cur + 32 < p1) threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

struct MoeGatherXParams {
    int total_pairs;
    int k_dim;
    int topk;
    int x_is_f16;
};

kernel void mtl_moe_gather_x_f16(
    const device uchar* x_raw [[buffer(0)]],
    const device int* d_exp_pairs [[buffer(1)]],
    device half* x_sorted [[buffer(2)]],
    constant MoeGatherXParams& p [[buffer(3)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    int idx = int(tgid);
    if (idx >= p.total_pairs) return;
    int tok = d_exp_pairs[idx] / p.topk;
    device half4* dst4 = reinterpret_cast<device half4*>(x_sorted + ulong(idx) * ulong(p.k_dim));
    int k4 = p.k_dim >> 2;
    if (p.x_is_f16 != 0) {
        const device half4* src4 = reinterpret_cast<const device half4*>(reinterpret_cast<const device half*>(x_raw) + ulong(tok) * ulong(p.k_dim));
        for (int i = int(tid); i < k4; i += 128) dst4[i] = src4[i];
    } else {
        int nblk = p.k_dim >> 5;
        const device q8_1_blk* xb = reinterpret_cast<const device q8_1_blk*>(x_raw) + ulong(tok) * ulong(nblk);
        for (int i = int(tid); i < k4; i += 128) {
            q8_1_blk bk = xb[i >> 3];
            dst4[i] = half4(bk.q[i & 7]) * half(bk.d);
        }
    }
}

kernel void mtl_nax_llm_moe_gu_act_sorted_n64_q4_tp(
    const device uchar* w_gate_exps [[buffer(0)]],
    const device uchar* w_up_exps [[buffer(1)]],
    device half* x_sorted [[buffer(2)]],
    const device int* d_act_exps [[buffer(3)]],
    const device int* d_exp_offsets [[buffer(4)]],
    const device int* d_n_act [[buffer(5)]],
    device half* act_sorted [[buffer(6)]],
    constant NaxQ4hcMoeGuGrpParams& p [[buffer(7)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    ushort lane [[thread_index_in_simdgroup]],
    ushort sg [[simdgroup_index_in_threadgroup]]
) {
    int grp = int(tgid.y);
    if (grp >= d_n_act[0]) return;
    int eid = d_act_exps[grp];
    int p0 = d_exp_offsets[grp];
    int p1 = d_exp_offsets[grp + 1];
    if (p0 >= p1) return;
    int n_tile = int(tgid.x) * 2 + int(sg >> 1);
    int row_base = n_tile * 32;
    int is_up = int(sg & 1);
    int nblk = p.k_dim >> 5;
    int n_tiles_ff = p.n_ff >> 5;
    ulong tile_bytes = ulong(nblk) * 576ul;
    const device uchar* wsrc = is_up ? w_up_exps : w_gate_exps;
    const device uchar* tbase = wsrc + (ulong(eid) * ulong(n_tiles_ff) + ulong(n_tile)) * tile_bytes;
    int cy = int(((lane >> 1u) & 3u) | ((lane >> 2u) & 4u));
    int total_pairs = p.x_is_f16;

    threadgroup float sm_g[4][16 * 32];
    tensor<device half, dextents<int, 2>, tensor_inline> tA(x_sorted, dextents<int, 2>(p.k_dim, total_pairs + 64));
    constexpr auto desc = matmul2d_descriptor(16, 32, 32, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroup> op;
    auto ct_b = op.template get_right_input_cooperative_tensor<half, half, float>();
    auto acc0 = op.template get_destination_cooperative_tensor<nax_unqual_t<decltype(tA)>, nax_unqual_t<decltype(ct_b)>, float>();
    auto acc1 = op.template get_destination_cooperative_tensor<nax_unqual_t<decltype(tA)>, nax_unqual_t<decltype(ct_b)>, float>();
    tensor<threadgroup float, dextents<int, 2>, tensor_inline> tS(&sm_g[sg][0], dextents<int, 2>(32, 16));

    int col = row_base + int(lane);
    bool rvalid = (row_base < p.n_ff);
    int g_sg = int(sg & 2);
    int u_sg = g_sg + 1;
    for (int cur = p0; cur < p1; cur += 32) {
        int nt = min(32, p1 - cur);
        for (ushort e = 0; e < acc0.get_capacity(); ++e) {
            acc0[e] = 0.0f;
            acc1[e] = 0.0f;
        }
        if (rvalid) {
            for (int b = 0; b < nblk; ++b) {
                const device uchar* bp = tbase + ulong(b) * 576ul;
                uint4 wv = reinterpret_cast<const device uint4*>(bp)[lane];
                half4 dw = reinterpret_cast<const device half4*>(bp + 512ul)[cy];
                uint w[4] = {wv.x, wv.y, wv.z, wv.w};
                half d[4] = {dw.x, dw.y, dw.z, dw.w};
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
                auto sA0 = tA.slice(b * 32, cur);
                op.run(sA0, ct_b, acc0);
                if (nt > 16) {
                    auto sA1 = tA.slice(b * 32, cur + 16);
                    op.run(sA1, ct_b, acc1);
                }
            }
        }
        acc0.store(tS);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        int nt0 = min(16, nt);
        if (col < p.n_ff) {
            for (int lm = is_up; lm < nt0; lm += 2) {
                int off = lm * 32 + int(lane);
                act_sorted[ulong(cur + lm) * ulong(p.n_ff) + ulong(col)] = half(nax_q4hc_act(sm_g[g_sg][off], sm_g[u_sg][off], p.act_kind));
            }
        }
        if (nt > 16) {
            threadgroup_barrier(mem_flags::mem_threadgroup);
            acc1.store(tS);
            threadgroup_barrier(mem_flags::mem_threadgroup);
            int nt1 = nt - 16;
            if (col < p.n_ff) {
                for (int lm = is_up; lm < nt1; lm += 2) {
                    int off = lm * 32 + int(lane);
                    act_sorted[ulong(cur + 16 + lm) * ulong(p.n_ff) + ulong(col)] = half(nax_q4hc_act(sm_g[g_sg][off], sm_g[u_sg][off], p.act_kind));
                }
            }
        }
        if (cur + 32 < p1) threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

kernel void mtl_nax_llm_moe_dn_sorted_n128_q4_tp(
    const device uchar* w_down_exps [[buffer(0)]],
    device half* act_sorted [[buffer(1)]],
    const device float* d_wtop [[buffer(2)]],
    const device int* d_act_exps [[buffer(3)]],
    const device int* d_exp_offsets [[buffer(4)]],
    const device int* d_exp_pairs [[buffer(5)]],
    const device int* d_n_act [[buffer(6)]],
    device half* slots_f16 [[buffer(7)]],
    constant NaxQ4hcMoeDnGrpParams& p [[buffer(8)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    ushort lane [[thread_index_in_simdgroup]],
    ushort sg [[simdgroup_index_in_threadgroup]]
) {
    int grp = int(tgid.y);
    if (grp >= d_n_act[0]) return;
    int eid = d_act_exps[grp];
    int p0 = d_exp_offsets[grp];
    int p1 = d_exp_offsets[grp + 1];
    if (p0 >= p1) return;
    int n_tile = int(tgid.x) * 4 + int(sg);
    int n0 = int(tgid.x) * 128;
    int row_base = n_tile * 32;
    int nblk = p.n_ff >> 5;
    int n_tiles_e = p.n_embd >> 5;
    ulong tile_bytes = ulong(nblk) * 576ul;
    const device uchar* tbase = w_down_exps + (ulong(eid) * ulong(n_tiles_e) + ulong(n_tile)) * tile_bytes;
    int cy = int(((lane >> 1u) & 3u) | ((lane >> 2u) & 4u));
    int total_pairs = p.topk;

    threadgroup float sm_g[4][16 * 32];
    threadgroup half sm_out[16 * 128];
    threadgroup int sm_pair[32];
    threadgroup float sm_wt[32];

    tensor<device half, dextents<int, 2>, tensor_inline> tA(act_sorted, dextents<int, 2>(p.n_ff, total_pairs + 64));
    constexpr auto desc = matmul2d_descriptor(16, 32, 32, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroup> op;
    auto ct_b = op.template get_right_input_cooperative_tensor<half, half, float>();
    auto acc0 = op.template get_destination_cooperative_tensor<nax_unqual_t<decltype(tA)>, nax_unqual_t<decltype(ct_b)>, float>();
    auto acc1 = op.template get_destination_cooperative_tensor<nax_unqual_t<decltype(tA)>, nax_unqual_t<decltype(ct_b)>, float>();
    tensor<threadgroup float, dextents<int, 2>, tensor_inline> tS(&sm_g[sg][0], dextents<int, 2>(32, 16));

    bool rvalid = (row_base < p.n_embd);
    int c4 = int(lane);
    for (int cur = p0; cur < p1; cur += 32) {
        int nt = min(32, p1 - cur);
        if (int(tid) < nt) {
            int pr = d_exp_pairs[cur + int(tid)];
            sm_pair[tid] = pr;
            sm_wt[tid] = d_wtop[pr];
        }
        for (ushort e = 0; e < acc0.get_capacity(); ++e) {
            acc0[e] = 0.0f;
            acc1[e] = 0.0f;
        }
        if (rvalid) {
            for (int b = 0; b < nblk; ++b) {
                const device uchar* bp = tbase + ulong(b) * 576ul;
                uint4 wv = reinterpret_cast<const device uint4*>(bp)[lane];
                half4 dw = reinterpret_cast<const device half4*>(bp + 512ul)[cy];
                uint w[4] = {wv.x, wv.y, wv.z, wv.w};
                half d[4] = {dw.x, dw.y, dw.z, dw.w};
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
                auto sA0 = tA.slice(b * 32, cur);
                op.run(sA0, ct_b, acc0);
                if (nt > 16) {
                    auto sA1 = tA.slice(b * 32, cur + 16);
                    op.run(sA1, ct_b, acc1);
                }
            }
        }
        acc0.store(tS);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        int nt0 = min(16, nt);
        for (int lm = 0; lm < nt0; ++lm) {
            sm_out[lm * 128 + int(sg) * 32 + int(lane)] = half(sm_wt[lm] * sm_g[sg][lm * 32 + int(lane)]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (int lm = int(sg); lm < nt0; lm += 4) {
            ulong dst_off = ulong(sm_pair[lm]) * ulong(p.n_embd) + ulong(n0);
            reinterpret_cast<device half4*>(slots_f16 + dst_off)[c4] = reinterpret_cast<threadgroup half4*>(sm_out + lm * 128)[c4];
        }
        if (nt > 16) {
            threadgroup_barrier(mem_flags::mem_threadgroup);
            acc1.store(tS);
            threadgroup_barrier(mem_flags::mem_threadgroup);
            int nt1 = nt - 16;
            for (int lm = 0; lm < nt1; ++lm) {
                sm_out[lm * 128 + int(sg) * 32 + int(lane)] = half(sm_wt[16 + lm] * sm_g[sg][lm * 32 + int(lane)]);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            for (int lm = int(sg); lm < nt1; lm += 4) {
                ulong dst_off = ulong(sm_pair[16 + lm]) * ulong(p.n_embd) + ulong(n0);
                reinterpret_cast<device half4*>(slots_f16 + dst_off)[c4] = reinterpret_cast<threadgroup half4*>(sm_out + lm * 128)[c4];
            }
        }
        if (cur + 32 < p1) threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

struct NaxHcDownSplitParams {
    int n_out;
    int low_rank;
    int k_dim;
    int hc_mult;
    int b_cnt;
    int fused_inject;
    int n_splits;
};

kernel void mtl_nax_hc_down_b16_split(
    const device uchar* W [[buffer(0)]],
    device half* Xh [[buffer(1)]],
    device float* part [[buffer(2)]],
    constant NaxHcDownSplitParams& p [[buffer(3)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    ushort lane [[thread_index_in_simdgroup]],
    ushort sg [[simdgroup_index_in_threadgroup]]
) {
    int n_tile = int(tgid.x);
    int split_id = int(tgid.y);
    int row_base = n_tile * 32;
    if (row_base >= p.n_out) return;
    int nblk = p.k_dim >> 5;
    ulong tile_bytes = ulong(nblk) * 576ul;
    const device uchar* tbase = W + ulong(n_tile) * tile_bytes;
    int cy = int(((lane >> 1u) & 3u) | ((lane >> 2u) & 4u));
    tensor<device half, dextents<int, 2>, tensor_inline> tA(Xh, dextents<int, 2>(p.k_dim, p.b_cnt + 64));
    constexpr auto desc = matmul2d_descriptor(16, 32, 32, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroup> op;
    auto ct_b = op.template get_right_input_cooperative_tensor<half, half, float>();
    auto acc = op.template get_destination_cooperative_tensor<nax_unqual_t<decltype(tA)>, nax_unqual_t<decltype(ct_b)>, float>();
    for (ushort e = 0; e < acc.get_capacity(); ++e) acc[e] = 0.0f;
    int tot_sg = p.n_splits * 4;
    int chunk = (nblk + tot_sg - 1) / tot_sg;
    int kb0 = (split_id * 4 + int(sg)) * chunk;
    int kb1 = min(nblk, kb0 + chunk);
    if (kb0 < kb1) {
        const device uchar* bp = tbase + ulong(kb0) * 576ul;
        uint4 wv = reinterpret_cast<const device uint4*>(bp)[lane];
        half4 dw = reinterpret_cast<const device half4*>(bp + 512ul)[cy];
        for (int b = kb0; b < kb1; ++b) {
            uint w[4] = {wv.x, wv.y, wv.z, wv.w};
            half d[4] = {dw.x, dw.y, dw.z, dw.w};
            uint4 wv_n;
            half4 dw_n;
            if (b + 1 < kb1) {
                const device uchar* bpn = tbase + ulong(b + 1) * 576ul;
                wv_n = reinterpret_cast<const device uint4*>(bpn)[lane];
                dw_n = reinterpret_cast<const device half4*>(bpn + 512ul)[cy];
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
            wv = wv_n;
            dw = dw_n;
        }
    }
    threadgroup float sm_p[4][16 * 32];
    tensor<threadgroup float, dextents<int, 2>, tensor_inline> tS(&sm_p[sg][0], dextents<int, 2>(32, 16));
    acc.store(tS);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    int row = row_base + int(lane);
    if (row < p.n_out) {
        ulong s_off = ulong(split_id) * ulong(p.b_cnt) * ulong(p.n_out);
        for (int m = int(sg); m < p.b_cnt; m += 4) {
            int off = m * 32 + int(lane);
            part[s_off + ulong(m) * ulong(p.n_out) + ulong(row)] = (sm_p[0][off] + sm_p[1][off]) + (sm_p[2][off] + sm_p[3][off]);
        }
    }
}

kernel void mtl_nax_hc_down_b16_split_silu(
    const device float* part [[buffer(0)]],
    device half* dst_h [[buffer(1)]],
    device float* inject_g [[buffer(2)]],
    constant NaxHcDownSplitParams& p [[buffer(3)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    int row = int(tgid.x) * 32 + int(tid);
    int m = int(tgid.y);
    if (row >= p.n_out || m >= p.b_cnt) return;
    ulong stride = ulong(p.b_cnt) * ulong(p.n_out);
    ulong base = ulong(m) * ulong(p.n_out) + ulong(row);
    float s = 0.0f;
    for (int sp = 0; sp < p.n_splits; ++sp) {
        s += part[ulong(sp) * stride + base];
    }
    float val = s / float(p.hc_mult);
    if (row < p.low_rank) {
        dst_h[ulong(m) * ulong(p.low_rank) + ulong(row)] = half(val / (1.0f + exp(-val)));
    } else if (p.fused_inject != 0 && row < p.low_rank + p.hc_mult) {
        inject_g[ulong(m) * ulong(p.hc_mult) + ulong(row - p.low_rank)] = 2.0f / (1.0f + exp(-val));
    }
}

kernel void mtl_nax_hc_up_collapse_q4_tp_b16(
    const device uchar* W [[buffer(0)]],
    device half* Xh [[buffer(1)]],
    const device float* norm_buf [[buffer(2)]],
    device float* dst [[buffer(3)]],
    device half* dst_h [[buffer(4)]],
    constant NaxHcUpCollapseParams& p [[buffer(5)]],
    uint tgid [[threadgroup_position_in_grid]],
    ushort lane [[thread_index_in_simdgroup]],
    ushort sg [[simdgroup_index_in_threadgroup]]
) {
    int n_tile = int(tgid);
    int row_base = n_tile * 32;
    if (row_base >= p.n_embd) return;
    int nblk = p.low_rank >> 5;
    int n_tiles_e = p.n_embd >> 5;
    ulong tile_bytes = ulong(nblk) * 576ul;
    int cy = int(((lane >> 1u) & 3u) | ((lane >> 2u) & 4u));
    threadgroup float sm_p[4][16 * 32];
    if (int(sg) < p.hc_mult) {
        const device uchar* tbase = W + ulong(int(sg) * n_tiles_e + n_tile) * tile_bytes;
        tensor<device half, dextents<int, 2>, tensor_inline> tA(Xh, dextents<int, 2>(p.low_rank, p.b_cnt + 64));
        constexpr auto desc = matmul2d_descriptor(16, 32, 32, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
        matmul2d<desc, execution_simdgroup> op;
        auto ct_b = op.template get_right_input_cooperative_tensor<half, half, float>();
        auto acc = op.template get_destination_cooperative_tensor<nax_unqual_t<decltype(tA)>, nax_unqual_t<decltype(ct_b)>, float>();
        for (ushort e = 0; e < acc.get_capacity(); ++e) acc[e] = 0.0f;
        if (nblk > 0) {
            const device uchar* bp = tbase;
            uint4 wv = reinterpret_cast<const device uint4*>(bp)[lane];
            half4 dw = reinterpret_cast<const device half4*>(bp + 512ul)[cy];
            for (int b = 0; b < nblk; ++b) {
                uint w[4] = {wv.x, wv.y, wv.z, wv.w};
                half d[4] = {dw.x, dw.y, dw.z, dw.w};
                uint4 wv_n;
                half4 dw_n;
                if (b + 1 < nblk) {
                    const device uchar* bpn = tbase + ulong(b + 1) * 576ul;
                    wv_n = reinterpret_cast<const device uint4*>(bpn)[lane];
                    dw_n = reinterpret_cast<const device half4*>(bpn + 512ul)[cy];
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
                wv = wv_n;
                dw = dw_n;
            }
        }
        tensor<threadgroup float, dextents<int, 2>, tensor_inline> tS(&sm_p[sg][0], dextents<int, 2>(32, 16));
        acc.store(tS);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    int row = row_base + int(lane);
    if (row < p.n_embd) {
        float inv_hc = 1.0f / float(p.hc_mult);
        for (int t = int(sg); t < p.b_cnt; t += 4) {
            ulong base = ulong(t) * ulong(p.hc_mult * p.n_embd);
            float sum = 0.0f;
            for (int hm = 0; hm < p.hc_mult; ++hm) {
                float g = 1.0f / (1.0f + exp(-sm_p[hm][t * 32 + int(lane)]));
                sum = fma(norm_buf[base + ulong(hm) * ulong(p.n_embd) + ulong(row)], g, sum);
            }
            float val = sum * inv_hc;
            ulong oi = ulong(t) * ulong(p.n_embd) + ulong(row);
            dst[oi] = val;
            if (p.write_q8 == 2) dst_h[oi] = half(val);
        }
    }
}

kernel void mtl_nax_gu_act_q4_tp_b16(
    const device uchar* Wg [[buffer(0)]],
    const device uchar* Wu [[buffer(1)]],
    device half* Xh [[buffer(2)]],
    device half* dst_h [[buffer(3)]],
    constant NaxGuActB4Params& p [[buffer(4)]],
    uint tgid [[threadgroup_position_in_grid]],
    ushort lane [[thread_index_in_simdgroup]],
    ushort sg [[simdgroup_index_in_threadgroup]]
) {
    int n_tile = int(tgid);
    int row_base = n_tile * 32;
    if (row_base >= p.n_ff) return;
    int nblk = p.k >> 5;
    ulong tile_bytes = ulong(nblk) * 576ul;
    int is_up = int(sg >> 1);
    int ks = int(sg & 1);
    const device uchar* tbase = (is_up ? Wu : Wg) + ulong(n_tile) * tile_bytes;
    int cy = int(((lane >> 1u) & 3u) | ((lane >> 2u) & 4u));
    tensor<device half, dextents<int, 2>, tensor_inline> tA(Xh, dextents<int, 2>(p.k, p.B + 64));
    constexpr auto desc = matmul2d_descriptor(16, 32, 32, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroup> op;
    auto ct_b = op.template get_right_input_cooperative_tensor<half, half, float>();
    auto acc = op.template get_destination_cooperative_tensor<nax_unqual_t<decltype(tA)>, nax_unqual_t<decltype(ct_b)>, float>();
    for (ushort e = 0; e < acc.get_capacity(); ++e) acc[e] = 0.0f;
    int chunk = (nblk + 1) >> 1;
    int kb0 = ks * chunk;
    int kb1 = min(nblk, kb0 + chunk);
    if (kb0 < kb1) {
        const device uchar* bp = tbase + ulong(kb0) * 576ul;
        uint4 wv = reinterpret_cast<const device uint4*>(bp)[lane];
        half4 dw = reinterpret_cast<const device half4*>(bp + 512ul)[cy];
        for (int b = kb0; b < kb1; ++b) {
            uint w[4] = {wv.x, wv.y, wv.z, wv.w};
            half d[4] = {dw.x, dw.y, dw.z, dw.w};
            uint4 wv_n;
            half4 dw_n;
            if (b + 1 < kb1) {
                const device uchar* bpn = tbase + ulong(b + 1) * 576ul;
                wv_n = reinterpret_cast<const device uint4*>(bpn)[lane];
                dw_n = reinterpret_cast<const device half4*>(bpn + 512ul)[cy];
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
            wv = wv_n;
            dw = dw_n;
        }
    }
    threadgroup float sm_p[4][16 * 32];
    tensor<threadgroup float, dextents<int, 2>, tensor_inline> tS(&sm_p[sg][0], dextents<int, 2>(32, 16));
    acc.store(tS);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    int row = row_base + int(lane);
    if (row < p.n_ff) {
        for (int m = int(sg); m < p.B; m += 4) {
            int off = m * 32 + int(lane);
            float g = sm_p[0][off] + sm_p[1][off];
            float u = sm_p[2][off] + sm_p[3][off];
            dst_h[ulong(m) * ulong(p.n_ff) + ulong(row)] = half(nax_q4hc_act(g, u, p.act_kind));
        }
    }
}

kernel void mtl_nax_pair_q4_tp_b16(
    const device uchar* Wa [[buffer(0)]],
    const device uchar* Wb [[buffer(1)]],
    device half* Xh [[buffer(2)]],
    device float* Ya [[buffer(3)]],
    device float* Yb [[buffer(4)]],
    constant NaxPairQ4Params& p [[buffer(5)]],
    uint tgid [[threadgroup_position_in_grid]],
    ushort lane [[thread_index_in_simdgroup]],
    ushort sg [[simdgroup_index_in_threadgroup]]
) {
    int nta = (p.n_a + 31) >> 5;
    bool is_b = (int(tgid) >= nta);
    int n_tile = is_b ? (int(tgid) - nta) : int(tgid);
    int n_out = is_b ? p.n_b : p.n_a;
    int row_base = n_tile * 32;
    if (row_base >= n_out) return;
    int nblk = p.k >> 5;
    ulong tile_bytes = ulong(nblk) * 576ul;
    const device uchar* tbase = (is_b ? Wb : Wa) + ulong(n_tile) * tile_bytes;
    device float* Y = is_b ? Yb : Ya;
    int cy = int(((lane >> 1u) & 3u) | ((lane >> 2u) & 4u));
    tensor<device half, dextents<int, 2>, tensor_inline> tA(Xh, dextents<int, 2>(p.k, p.B + 64));
    constexpr auto desc = matmul2d_descriptor(16, 32, 32, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroup> op;
    auto ct_b = op.template get_right_input_cooperative_tensor<half, half, float>();
    auto acc = op.template get_destination_cooperative_tensor<nax_unqual_t<decltype(tA)>, nax_unqual_t<decltype(ct_b)>, float>();
    for (ushort e = 0; e < acc.get_capacity(); ++e) acc[e] = 0.0f;
    int chunk = (nblk + 3) >> 2;
    int kb0 = int(sg) * chunk;
    int kb1 = min(nblk, kb0 + chunk);
    if (kb0 < kb1) {
        const device uchar* bp = tbase + ulong(kb0) * 576ul;
        uint4 wv = reinterpret_cast<const device uint4*>(bp)[lane];
        half4 dw = reinterpret_cast<const device half4*>(bp + 512ul)[cy];
        for (int b = kb0; b < kb1; ++b) {
            uint w[4] = {wv.x, wv.y, wv.z, wv.w};
            half d[4] = {dw.x, dw.y, dw.z, dw.w};
            uint4 wv_n;
            half4 dw_n;
            if (b + 1 < kb1) {
                const device uchar* bpn = tbase + ulong(b + 1) * 576ul;
                wv_n = reinterpret_cast<const device uint4*>(bpn)[lane];
                dw_n = reinterpret_cast<const device half4*>(bpn + 512ul)[cy];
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
            wv = wv_n;
            dw = dw_n;
        }
    }
    threadgroup float sm_p[4][16 * 32];
    tensor<threadgroup float, dextents<int, 2>, tensor_inline> tS(&sm_p[sg][0], dextents<int, 2>(32, 16));
    acc.store(tS);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    int row = row_base + int(lane);
    if (row < n_out) {
        for (int m = int(sg); m < p.B; m += 4) {
            int off = m * 32 + int(lane);
            Y[ulong(m) * ulong(n_out) + ulong(row)] = (sm_p[0][off] + sm_p[1][off]) + (sm_p[2][off] + sm_p[3][off]);
        }
    }
}

kernel void mtl_nax_qkv_q4_tp_b16(
    const device uchar* Wq [[buffer(0)]],
    const device uchar* Wk [[buffer(1)]],
    const device uchar* Wv [[buffer(2)]],
    device half* Xh [[buffer(3)]],
    device float* Q [[buffer(4)]],
    device float* K [[buffer(5)]],
    device float* V [[buffer(6)]],
    constant NaxQkvB4Params& p [[buffer(7)]],
    uint tgid [[threadgroup_position_in_grid]],
    ushort lane [[thread_index_in_simdgroup]],
    ushort sg [[simdgroup_index_in_threadgroup]]
) {
    int ntq = (p.n_q + 31) >> 5;
    int ntk = (p.n_kv + 31) >> 5;
    int g = int(tgid);
    const device uchar* W;
    device float* Y;
    int n_tile, n_out;
    if (g < ntq) {
        W = Wq; Y = Q; n_tile = g; n_out = p.n_q;
    } else if (g < ntq + ntk) {
        W = Wk; Y = K; n_tile = g - ntq; n_out = p.n_kv;
    } else {
        W = Wv; Y = V; n_tile = g - ntq - ntk; n_out = p.n_kv;
    }
    int row_base = n_tile * 32;
    if (row_base >= n_out) return;
    int nblk = p.k >> 5;
    ulong tile_bytes = ulong(nblk) * 576ul;
    const device uchar* tbase = W + ulong(n_tile) * tile_bytes;
    int cy = int(((lane >> 1u) & 3u) | ((lane >> 2u) & 4u));
    tensor<device half, dextents<int, 2>, tensor_inline> tA(Xh, dextents<int, 2>(p.k, p.B + 64));
    constexpr auto desc = matmul2d_descriptor(16, 32, 32, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroup> op;
    auto ct_b = op.template get_right_input_cooperative_tensor<half, half, float>();
    auto acc = op.template get_destination_cooperative_tensor<nax_unqual_t<decltype(tA)>, nax_unqual_t<decltype(ct_b)>, float>();
    for (ushort e = 0; e < acc.get_capacity(); ++e) acc[e] = 0.0f;
    int chunk = (nblk + 3) >> 2;
    int kb0 = int(sg) * chunk;
    int kb1 = min(nblk, kb0 + chunk);
    if (kb0 < kb1) {
        const device uchar* bp = tbase + ulong(kb0) * 576ul;
        uint4 wv = reinterpret_cast<const device uint4*>(bp)[lane];
        half4 dw = reinterpret_cast<const device half4*>(bp + 512ul)[cy];
        for (int b = kb0; b < kb1; ++b) {
            uint w[4] = {wv.x, wv.y, wv.z, wv.w};
            half d[4] = {dw.x, dw.y, dw.z, dw.w};
            uint4 wv_n;
            half4 dw_n;
            if (b + 1 < kb1) {
                const device uchar* bpn = tbase + ulong(b + 1) * 576ul;
                wv_n = reinterpret_cast<const device uint4*>(bpn)[lane];
                dw_n = reinterpret_cast<const device half4*>(bpn + 512ul)[cy];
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
            wv = wv_n;
            dw = dw_n;
        }
    }
    threadgroup float sm_p[4][16 * 32];
    tensor<threadgroup float, dextents<int, 2>, tensor_inline> tS(&sm_p[sg][0], dextents<int, 2>(32, 16));
    acc.store(tS);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    int row = row_base + int(lane);
    if (row < n_out) {
        for (int m = int(sg); m < p.B; m += 4) {
            int off = m * 32 + int(lane);
            Y[ulong(m) * ulong(n_out) + ulong(row)] = (sm_p[0][off] + sm_p[1][off]) + (sm_p[2][off] + sm_p[3][off]);
        }
    }
}

kernel void mtl_nax_hc_down_b64_split(
    const device uchar* W [[buffer(0)]],
    device half* Xh [[buffer(1)]],
    device float* part [[buffer(2)]],
    constant NaxHcDownSplitParams& p [[buffer(3)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    ushort lane [[thread_index_in_simdgroup]],
    ushort sg [[simdgroup_index_in_threadgroup]]
) {
    int n_tile = int(tgid.x);
    int split_id = int(tgid.y);
    int m0 = int(tgid.z) * 32;
    int row_base = n_tile * 32;
    if (row_base >= p.n_out || m0 >= p.b_cnt) return;
    int nb = min(32, p.b_cnt - m0);
    int nblk = p.k_dim >> 5;
    ulong tile_bytes = ulong(nblk) * 576ul;
    const device uchar* tbase = W + ulong(n_tile) * tile_bytes;
    int cy = int(((lane >> 1u) & 3u) | ((lane >> 2u) & 4u));
    tensor<device half, dextents<int, 2>, tensor_inline> tA(Xh, dextents<int, 2>(p.k_dim, p.b_cnt + 64));
    constexpr auto desc = matmul2d_descriptor(16, 32, 32, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroup> op;
    auto ct_b = op.template get_right_input_cooperative_tensor<half, half, float>();
    auto acc0 = op.template get_destination_cooperative_tensor<nax_unqual_t<decltype(tA)>, nax_unqual_t<decltype(ct_b)>, float>();
    auto acc1 = op.template get_destination_cooperative_tensor<nax_unqual_t<decltype(tA)>, nax_unqual_t<decltype(ct_b)>, float>();
    threadgroup float sm_p[4][16 * 32];
    tensor<threadgroup float, dextents<int, 2>, tensor_inline> tS(&sm_p[sg][0], dextents<int, 2>(32, 16));
    int tot_sg = p.n_splits * 4;
    int chunk = (nblk + tot_sg - 1) / tot_sg;
    int kb0 = (split_id * 4 + int(sg)) * chunk;
    int kb1 = min(nblk, kb0 + chunk);
    int row = row_base + int(lane);
    ulong s_off = ulong(split_id) * ulong(p.b_cnt) * ulong(p.n_out);
    for (ushort e = 0; e < acc0.get_capacity(); ++e) {
        acc0[e] = 0.0f;
        acc1[e] = 0.0f;
    }
    for (int b = kb0; b < kb1; ++b) {
        const device uchar* bp = tbase + ulong(b) * 576ul;
        uint4 wv = reinterpret_cast<const device uint4*>(bp)[lane];
        half4 dw = reinterpret_cast<const device half4*>(bp + 512ul)[cy];
        uint w[4] = {wv.x, wv.y, wv.z, wv.w};
        half d[4] = {dw.x, dw.y, dw.z, dw.w};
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
        auto sA0 = tA.slice(b * 32, m0);
        op.run(sA0, ct_b, acc0);
        if (nb > 16) {
            auto sA1 = tA.slice(b * 32, m0 + 16);
            op.run(sA1, ct_b, acc1);
        }
    }
    acc0.store(tS);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    int nb0 = min(16, nb);
    if (row < p.n_out) {
        for (int lm = int(sg); lm < nb0; lm += 4) {
            int off = lm * 32 + int(lane);
            part[s_off + ulong(m0 + lm) * ulong(p.n_out) + ulong(row)] = (sm_p[0][off] + sm_p[1][off]) + (sm_p[2][off] + sm_p[3][off]);
        }
    }
    if (nb > 16) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        acc1.store(tS);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        int nb1 = nb - 16;
        if (row < p.n_out) {
            for (int lm = int(sg); lm < nb1; lm += 4) {
                int off = lm * 32 + int(lane);
                part[s_off + ulong(m0 + 16 + lm) * ulong(p.n_out) + ulong(row)] = (sm_p[0][off] + sm_p[1][off]) + (sm_p[2][off] + sm_p[3][off]);
            }
        }
    }
}

kernel void mtl_nax_hc_down_b64_fused(
    const device uchar* W [[buffer(0)]],
    device half* Xh [[buffer(1)]],
    device half* dst_h [[buffer(2)]],
    device float* inject_g [[buffer(3)]],
    constant NaxHcDownSplitParams& p [[buffer(4)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    ushort lane [[thread_index_in_simdgroup]],
    ushort sg [[simdgroup_index_in_threadgroup]]
) {
    int n_tile = int(tgid.x);
    int m0 = int(tgid.y) * 32;
    int row_base = n_tile * 32;
    if (row_base >= p.n_out || m0 >= p.b_cnt) return;
    int nb = min(32, p.b_cnt - m0);
    int nblk = p.k_dim >> 5;
    ulong tile_bytes = ulong(nblk) * 576ul;
    const device uchar* tbase = W + ulong(n_tile) * tile_bytes;
    int cy = int(((lane >> 1u) & 3u) | ((lane >> 2u) & 4u));
    tensor<device half, dextents<int, 2>, tensor_inline> tA(Xh, dextents<int, 2>(p.k_dim, p.b_cnt + 64));
    constexpr auto desc = matmul2d_descriptor(16, 32, 32, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroup> op;
    auto ct_b = op.template get_right_input_cooperative_tensor<half, half, float>();
    auto acc0 = op.template get_destination_cooperative_tensor<nax_unqual_t<decltype(tA)>, nax_unqual_t<decltype(ct_b)>, float>();
    auto acc1 = op.template get_destination_cooperative_tensor<nax_unqual_t<decltype(tA)>, nax_unqual_t<decltype(ct_b)>, float>();
    threadgroup float sm_p[4][16 * 32];
    tensor<threadgroup float, dextents<int, 2>, tensor_inline> tS(&sm_p[sg][0], dextents<int, 2>(32, 16));
    int chunk = (nblk + 3) >> 2;
    int kb0 = int(sg) * chunk;
    int kb1 = min(nblk, kb0 + chunk);
    for (ushort e = 0; e < acc0.get_capacity(); ++e) {
        acc0[e] = 0.0f;
        acc1[e] = 0.0f;
    }
    for (int b = kb0; b < kb1; ++b) {
        const device uchar* bp = tbase + ulong(b) * 576ul;
        uint4 wv = reinterpret_cast<const device uint4*>(bp)[lane];
        half4 dw = reinterpret_cast<const device half4*>(bp + 512ul)[cy];
        uint w[4] = {wv.x, wv.y, wv.z, wv.w};
        half d[4] = {dw.x, dw.y, dw.z, dw.w};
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
        auto sA0 = tA.slice(b * 32, m0);
        op.run(sA0, ct_b, acc0);
        if (nb > 16) {
            auto sA1 = tA.slice(b * 32, m0 + 16);
            op.run(sA1, ct_b, acc1);
        }
    }
    acc0.store(tS);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    int row = row_base + int(lane);
    float inv_hc = 1.0f / float(p.hc_mult);
    int nb0 = min(16, nb);
    if (row < p.n_out) {
        for (int lm = int(sg); lm < nb0; lm += 4) {
            int off = lm * 32 + int(lane);
            float val = ((sm_p[0][off] + sm_p[1][off]) + (sm_p[2][off] + sm_p[3][off])) * inv_hc;
            int m = m0 + lm;
            if (row < p.low_rank) {
                dst_h[ulong(m) * ulong(p.low_rank) + ulong(row)] = half(val / (1.0f + exp(-val)));
            } else if (p.fused_inject != 0 && row < p.low_rank + p.hc_mult) {
                inject_g[ulong(m) * ulong(p.hc_mult) + ulong(row - p.low_rank)] = 2.0f / (1.0f + exp(-val));
            }
        }
    }
    if (nb > 16) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        acc1.store(tS);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        int nb1 = nb - 16;
        if (row < p.n_out) {
            for (int lm = int(sg); lm < nb1; lm += 4) {
                int off = lm * 32 + int(lane);
                float val = ((sm_p[0][off] + sm_p[1][off]) + (sm_p[2][off] + sm_p[3][off])) * inv_hc;
                int m = m0 + 16 + lm;
                if (row < p.low_rank) {
                    dst_h[ulong(m) * ulong(p.low_rank) + ulong(row)] = half(val / (1.0f + exp(-val)));
                } else if (p.fused_inject != 0 && row < p.low_rank + p.hc_mult) {
                    inject_g[ulong(m) * ulong(p.hc_mult) + ulong(row - p.low_rank)] = 2.0f / (1.0f + exp(-val));
                }
            }
        }
    }
}

kernel void mtl_nax_hc_down_b64_bm64(
    const device uchar* W [[buffer(0)]],
    device half* Xh [[buffer(1)]],
    device half* dst_h [[buffer(2)]],
    device float* inject_g [[buffer(3)]],
    constant NaxHcDownSplitParams& p [[buffer(4)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    ushort lane [[thread_index_in_simdgroup]],
    ushort sg [[simdgroup_index_in_threadgroup]]
) {
    int n_tile = int(tgid.x);
    int m0 = int(tgid.y) * 64;
    int row_base = n_tile * 32;
    if (row_base >= p.n_out || m0 >= p.b_cnt) return;
    int nb = min(64, p.b_cnt - m0);
    int nblk = p.k_dim >> 5;
    ulong tile_bytes = ulong(nblk) * 576ul;
    const device uchar* tbase = W + ulong(n_tile) * tile_bytes;
    int cy = int(((lane >> 1u) & 3u) | ((lane >> 2u) & 4u));
    tensor<device half, dextents<int, 2>, tensor_inline> tA(Xh, dextents<int, 2>(p.k_dim, p.b_cnt + 64));
    constexpr auto desc = matmul2d_descriptor(16, 32, 32, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroup> op;
    auto ct_b = op.template get_right_input_cooperative_tensor<half, half, float>();
    auto acc0 = op.template get_destination_cooperative_tensor<nax_unqual_t<decltype(tA)>, nax_unqual_t<decltype(ct_b)>, float>();
    auto acc1 = op.template get_destination_cooperative_tensor<nax_unqual_t<decltype(tA)>, nax_unqual_t<decltype(ct_b)>, float>();
    auto acc2 = op.template get_destination_cooperative_tensor<nax_unqual_t<decltype(tA)>, nax_unqual_t<decltype(ct_b)>, float>();
    auto acc3 = op.template get_destination_cooperative_tensor<nax_unqual_t<decltype(tA)>, nax_unqual_t<decltype(ct_b)>, float>();
    threadgroup float sm_p[4][16 * 32];
    tensor<threadgroup float, dextents<int, 2>, tensor_inline> tS(&sm_p[sg][0], dextents<int, 2>(32, 16));
    int chunk = (nblk + 3) >> 2;
    int kb0 = int(sg) * chunk;
    int kb1 = min(nblk, kb0 + chunk);
    for (ushort e = 0; e < acc0.get_capacity(); ++e) {
        acc0[e] = 0.0f; acc1[e] = 0.0f; acc2[e] = 0.0f; acc3[e] = 0.0f;
    }
    for (int b = kb0; b < kb1; ++b) {
        const device uchar* bp = tbase + ulong(b) * 576ul;
        uint4 wv = reinterpret_cast<const device uint4*>(bp)[lane];
        half4 dw = reinterpret_cast<const device half4*>(bp + 512ul)[cy];
        uint w[4] = {wv.x, wv.y, wv.z, wv.w};
        half d[4] = {dw.x, dw.y, dw.z, dw.w};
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
        auto sA0 = tA.slice(b * 32, m0);
        op.run(sA0, ct_b, acc0);
        if (nb > 16) { auto sA1 = tA.slice(b * 32, m0 + 16); op.run(sA1, ct_b, acc1); }
        if (nb > 32) { auto sA2 = tA.slice(b * 32, m0 + 32); op.run(sA2, ct_b, acc2); }
        if (nb > 48) { auto sA3 = tA.slice(b * 32, m0 + 48); op.run(sA3, ct_b, acc3); }
    }
    int row = row_base + int(lane);
    float inv_hc = 1.0f / float(p.hc_mult);
    for (int sub = 0; sub < 4; ++sub) {
        int m_sub = sub * 16;
        if (m_sub >= nb) break;
        if (sub > 0) threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sub == 0) acc0.store(tS);
        else if (sub == 1) acc1.store(tS);
        else if (sub == 2) acc2.store(tS);
        else acc3.store(tS);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        int nbs = min(16, nb - m_sub);
        if (row < p.n_out) {
            for (int lm = int(sg); lm < nbs; lm += 4) {
                int off = lm * 32 + int(lane);
                float val = ((sm_p[0][off] + sm_p[1][off]) + (sm_p[2][off] + sm_p[3][off])) * inv_hc;
                int m = m0 + m_sub + lm;
                if (row < p.low_rank) {
                    dst_h[ulong(m) * ulong(p.low_rank) + ulong(row)] = half(val / (1.0f + exp(-val)));
                } else if (p.fused_inject != 0 && row < p.low_rank + p.hc_mult) {
                    inject_g[ulong(m) * ulong(p.hc_mult) + ulong(row - p.low_rank)] = 2.0f / (1.0f + exp(-val));
                }
            }
        }
    }
}

kernel void mtl_nax_hc_up_collapse_q4_tp_b64_h(
    const device uchar* W [[buffer(0)]],
    device half* Xh [[buffer(1)]],
    const device half* norm_h [[buffer(2)]],
    device float* dst [[buffer(3)]],
    device half* dst_h [[buffer(4)]],
    constant NaxHcUpCollapseParams& p [[buffer(5)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    ushort lane [[thread_index_in_simdgroup]],
    ushort sg [[simdgroup_index_in_threadgroup]]
) {
    int n_tile = int(tgid.x);
    int m0 = int(tgid.y) * 64;
    int row_base = n_tile * 32;
    if (row_base >= p.n_embd || m0 >= p.b_cnt) return;
    int nb = min(64, p.b_cnt - m0);
    int nblk = p.low_rank >> 5;
    int n_tiles_e = p.n_embd >> 5;
    ulong tile_bytes = ulong(nblk) * 576ul;
    int cy = int(((lane >> 1u) & 3u) | ((lane >> 2u) & 4u));
    threadgroup float sm_p[4][16 * 32];
    tensor<threadgroup float, dextents<int, 2>, tensor_inline> tS(&sm_p[sg][0], dextents<int, 2>(32, 16));
    tensor<device half, dextents<int, 2>, tensor_inline> tA(Xh, dextents<int, 2>(p.low_rank, p.b_cnt + 64));
    constexpr auto desc = matmul2d_descriptor(16, 32, 32, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroup> op;
    auto ct_b = op.template get_right_input_cooperative_tensor<half, half, float>();
    auto acc0 = op.template get_destination_cooperative_tensor<nax_unqual_t<decltype(tA)>, nax_unqual_t<decltype(ct_b)>, float>();
    auto acc1 = op.template get_destination_cooperative_tensor<nax_unqual_t<decltype(tA)>, nax_unqual_t<decltype(ct_b)>, float>();
    auto acc2 = op.template get_destination_cooperative_tensor<nax_unqual_t<decltype(tA)>, nax_unqual_t<decltype(ct_b)>, float>();
    auto acc3 = op.template get_destination_cooperative_tensor<nax_unqual_t<decltype(tA)>, nax_unqual_t<decltype(ct_b)>, float>();
    if (int(sg) < p.hc_mult) {
        const device uchar* tbase = W + ulong(int(sg) * n_tiles_e + n_tile) * tile_bytes;
        for (ushort e = 0; e < acc0.get_capacity(); ++e) {
            acc0[e] = 0.0f; acc1[e] = 0.0f; acc2[e] = 0.0f; acc3[e] = 0.0f;
        }
        for (int b = 0; b < nblk; ++b) {
            const device uchar* bp = tbase + ulong(b) * 576ul;
            uint4 wv = reinterpret_cast<const device uint4*>(bp)[lane];
            half4 dw = reinterpret_cast<const device half4*>(bp + 512ul)[cy];
            uint w[4] = {wv.x, wv.y, wv.z, wv.w};
            half d[4] = {dw.x, dw.y, dw.z, dw.w};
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
            auto sA0 = tA.slice(b * 32, m0);
            op.run(sA0, ct_b, acc0);
            if (nb > 16) { auto sA1 = tA.slice(b * 32, m0 + 16); op.run(sA1, ct_b, acc1); }
            if (nb > 32) { auto sA2 = tA.slice(b * 32, m0 + 32); op.run(sA2, ct_b, acc2); }
            if (nb > 48) { auto sA3 = tA.slice(b * 32, m0 + 48); op.run(sA3, ct_b, acc3); }
        }
    }
    int row = row_base + int(lane);
    float inv_hc = 1.0f / float(p.hc_mult);
    for (int sub = 0; sub < 4; ++sub) {
        int m_sub = sub * 16;
        if (m_sub >= nb) break;
        if (sub > 0) threadgroup_barrier(mem_flags::mem_threadgroup);
        if (int(sg) < p.hc_mult) {
            if (sub == 0) acc0.store(tS);
            else if (sub == 1) acc1.store(tS);
            else if (sub == 2) acc2.store(tS);
            else acc3.store(tS);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        int nbs = min(16, nb - m_sub);
        if (row < p.n_embd) {
            for (int lm = int(sg); lm < nbs; lm += 4) {
                int t = m0 + m_sub + lm;
                ulong base = ulong(t) * ulong(p.hc_mult * p.n_embd);
                float sum = 0.0f;
                for (int hm = 0; hm < p.hc_mult; ++hm) {
                    float g = 1.0f / (1.0f + exp(-sm_p[hm][lm * 32 + int(lane)]));
                    sum = fma(float(norm_h[base + ulong(hm) * ulong(p.n_embd) + ulong(row)]), g, sum);
                }
                float val = sum * inv_hc;
                ulong oi = ulong(t) * ulong(p.n_embd) + ulong(row);
                dst[oi] = val;
                if (p.write_q8 == 2) dst_h[oi] = half(val);
            }
        }
    }
}

kernel void mtl_nax_hc_up_collapse_q4_tp_b64(
    const device uchar* W [[buffer(0)]],
    device half* Xh [[buffer(1)]],
    const device float* norm_buf [[buffer(2)]],
    device float* dst [[buffer(3)]],
    device half* dst_h [[buffer(4)]],
    constant NaxHcUpCollapseParams& p [[buffer(5)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    ushort lane [[thread_index_in_simdgroup]],
    ushort sg [[simdgroup_index_in_threadgroup]]
) {
    int n_tile = int(tgid.x);
    int m0 = int(tgid.y) * 32;
    int row_base = n_tile * 32;
    if (row_base >= p.n_embd || m0 >= p.b_cnt) return;
    int nb = min(32, p.b_cnt - m0);
    int nblk = p.low_rank >> 5;
    int n_tiles_e = p.n_embd >> 5;
    ulong tile_bytes = ulong(nblk) * 576ul;
    int cy = int(((lane >> 1u) & 3u) | ((lane >> 2u) & 4u));
    threadgroup float sm_p[4][16 * 32];
    tensor<threadgroup float, dextents<int, 2>, tensor_inline> tS(&sm_p[sg][0], dextents<int, 2>(32, 16));
    tensor<device half, dextents<int, 2>, tensor_inline> tA(Xh, dextents<int, 2>(p.low_rank, p.b_cnt + 64));
    constexpr auto desc = matmul2d_descriptor(16, 32, 32, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroup> op;
    auto ct_b = op.template get_right_input_cooperative_tensor<half, half, float>();
    auto acc0 = op.template get_destination_cooperative_tensor<nax_unqual_t<decltype(tA)>, nax_unqual_t<decltype(ct_b)>, float>();
    auto acc1 = op.template get_destination_cooperative_tensor<nax_unqual_t<decltype(tA)>, nax_unqual_t<decltype(ct_b)>, float>();
    if (int(sg) < p.hc_mult) {
        const device uchar* tbase = W + ulong(int(sg) * n_tiles_e + n_tile) * tile_bytes;
        for (ushort e = 0; e < acc0.get_capacity(); ++e) {
            acc0[e] = 0.0f;
            acc1[e] = 0.0f;
        }
        for (int b = 0; b < nblk; ++b) {
            const device uchar* bp = tbase + ulong(b) * 576ul;
            uint4 wv = reinterpret_cast<const device uint4*>(bp)[lane];
            half4 dw = reinterpret_cast<const device half4*>(bp + 512ul)[cy];
            uint w[4] = {wv.x, wv.y, wv.z, wv.w};
            half d[4] = {dw.x, dw.y, dw.z, dw.w};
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
            auto sA0 = tA.slice(b * 32, m0);
            op.run(sA0, ct_b, acc0);
            if (nb > 16) {
                auto sA1 = tA.slice(b * 32, m0 + 16);
                op.run(sA1, ct_b, acc1);
            }
        }
        acc0.store(tS);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    int row = row_base + int(lane);
    float inv_hc = 1.0f / float(p.hc_mult);
    int nb0 = min(16, nb);
    if (row < p.n_embd) {
        for (int lm = int(sg); lm < nb0; lm += 4) {
            int t = m0 + lm;
            ulong base = ulong(t) * ulong(p.hc_mult * p.n_embd);
            float sum = 0.0f;
            for (int hm = 0; hm < p.hc_mult; ++hm) {
                float g = 1.0f / (1.0f + exp(-sm_p[hm][lm * 32 + int(lane)]));
                sum = fma(norm_buf[base + ulong(hm) * ulong(p.n_embd) + ulong(row)], g, sum);
            }
            float val = sum * inv_hc;
            ulong oi = ulong(t) * ulong(p.n_embd) + ulong(row);
            dst[oi] = val;
            if (p.write_q8 == 2) dst_h[oi] = half(val);
        }
    }
    if (nb > 16) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (int(sg) < p.hc_mult) acc1.store(tS);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        int nb1 = nb - 16;
        if (row < p.n_embd) {
            for (int lm = int(sg); lm < nb1; lm += 4) {
                int t = m0 + 16 + lm;
                ulong base = ulong(t) * ulong(p.hc_mult * p.n_embd);
                float sum = 0.0f;
                for (int hm = 0; hm < p.hc_mult; ++hm) {
                    float g = 1.0f / (1.0f + exp(-sm_p[hm][lm * 32 + int(lane)]));
                    sum = fma(norm_buf[base + ulong(hm) * ulong(p.n_embd) + ulong(row)], g, sum);
                }
                float val = sum * inv_hc;
                ulong oi = ulong(t) * ulong(p.n_embd) + ulong(row);
                dst[oi] = val;
                if (p.write_q8 == 2) dst_h[oi] = half(val);
            }
        }
    }
}

kernel void mtl_nax_gu_act_q4_tp_b64(
    const device uchar* Wg [[buffer(0)]],
    const device uchar* Wu [[buffer(1)]],
    device half* Xh [[buffer(2)]],
    device half* dst_h [[buffer(3)]],
    constant NaxGuActB4Params& p [[buffer(4)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    ushort lane [[thread_index_in_simdgroup]],
    ushort sg [[simdgroup_index_in_threadgroup]]
) {
    int n_tile = int(tgid.x);
    int m0 = int(tgid.y) * 32;
    int row_base = n_tile * 32;
    if (row_base >= p.n_ff || m0 >= p.B) return;
    int nb = min(32, p.B - m0);
    int nblk = p.k >> 5;
    ulong tile_bytes = ulong(nblk) * 576ul;
    int is_up = int(sg >> 1);
    int ks = int(sg & 1);
    const device uchar* tbase = (is_up ? Wu : Wg) + ulong(n_tile) * tile_bytes;
    int cy = int(((lane >> 1u) & 3u) | ((lane >> 2u) & 4u));
    threadgroup float sm_p[4][16 * 32];
    tensor<threadgroup float, dextents<int, 2>, tensor_inline> tS(&sm_p[sg][0], dextents<int, 2>(32, 16));
    tensor<device half, dextents<int, 2>, tensor_inline> tA(Xh, dextents<int, 2>(p.k, p.B + 64));
    constexpr auto desc = matmul2d_descriptor(16, 32, 32, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroup> op;
    auto ct_b = op.template get_right_input_cooperative_tensor<half, half, float>();
    auto acc0 = op.template get_destination_cooperative_tensor<nax_unqual_t<decltype(tA)>, nax_unqual_t<decltype(ct_b)>, float>();
    auto acc1 = op.template get_destination_cooperative_tensor<nax_unqual_t<decltype(tA)>, nax_unqual_t<decltype(ct_b)>, float>();
    int chunk = (nblk + 1) >> 1;
    int kb0 = ks * chunk;
    int kb1 = min(nblk, kb0 + chunk);
    for (ushort e = 0; e < acc0.get_capacity(); ++e) {
        acc0[e] = 0.0f;
        acc1[e] = 0.0f;
    }
    for (int b = kb0; b < kb1; ++b) {
        const device uchar* bp = tbase + ulong(b) * 576ul;
        uint4 wv = reinterpret_cast<const device uint4*>(bp)[lane];
        half4 dw = reinterpret_cast<const device half4*>(bp + 512ul)[cy];
        uint w[4] = {wv.x, wv.y, wv.z, wv.w};
        half d[4] = {dw.x, dw.y, dw.z, dw.w};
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
        auto sA0 = tA.slice(b * 32, m0);
        op.run(sA0, ct_b, acc0);
        if (nb > 16) {
            auto sA1 = tA.slice(b * 32, m0 + 16);
            op.run(sA1, ct_b, acc1);
        }
    }
    acc0.store(tS);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    int row = row_base + int(lane);
    int nb0 = min(16, nb);
    if (row < p.n_ff) {
        for (int lm = int(sg); lm < nb0; lm += 4) {
            int off = lm * 32 + int(lane);
            float g = sm_p[0][off] + sm_p[1][off];
            float u = sm_p[2][off] + sm_p[3][off];
            dst_h[ulong(m0 + lm) * ulong(p.n_ff) + ulong(row)] = half(nax_q4hc_act(g, u, p.act_kind));
        }
    }
    if (nb > 16) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        acc1.store(tS);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        int nb1 = nb - 16;
        if (row < p.n_ff) {
            for (int lm = int(sg); lm < nb1; lm += 4) {
                int off = lm * 32 + int(lane);
                float g = sm_p[0][off] + sm_p[1][off];
                float u = sm_p[2][off] + sm_p[3][off];
                dst_h[ulong(m0 + 16 + lm) * ulong(p.n_ff) + ulong(row)] = half(nax_q4hc_act(g, u, p.act_kind));
            }
        }
    }
}

kernel void mtl_nax_pair_q4_tp_b64(
    const device uchar* Wa [[buffer(0)]],
    const device uchar* Wb [[buffer(1)]],
    device half* Xh [[buffer(2)]],
    device float* Ya [[buffer(3)]],
    device float* Yb [[buffer(4)]],
    constant NaxPairQ4Params& p [[buffer(5)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    ushort lane [[thread_index_in_simdgroup]],
    ushort sg [[simdgroup_index_in_threadgroup]]
) {
    int nta = (p.n_a + 31) >> 5;
    bool is_b = (int(tgid.x) >= nta);
    int n_tile = is_b ? (int(tgid.x) - nta) : int(tgid.x);
    int m0 = int(tgid.y) * 32;
    int n_out = is_b ? p.n_b : p.n_a;
    int row_base = n_tile * 32;
    if (row_base >= n_out || m0 >= p.B) return;
    int nb = min(32, p.B - m0);
    int nblk = p.k >> 5;
    ulong tile_bytes = ulong(nblk) * 576ul;
    const device uchar* tbase = (is_b ? Wb : Wa) + ulong(n_tile) * tile_bytes;
    device float* Y = is_b ? Yb : Ya;
    int cy = int(((lane >> 1u) & 3u) | ((lane >> 2u) & 4u));
    tensor<device half, dextents<int, 2>, tensor_inline> tA(Xh, dextents<int, 2>(p.k, p.B + 64));
    constexpr auto desc = matmul2d_descriptor(16, 32, 32, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroup> op;
    auto ct_b = op.template get_right_input_cooperative_tensor<half, half, float>();
    auto acc0 = op.template get_destination_cooperative_tensor<nax_unqual_t<decltype(tA)>, nax_unqual_t<decltype(ct_b)>, float>();
    auto acc1 = op.template get_destination_cooperative_tensor<nax_unqual_t<decltype(tA)>, nax_unqual_t<decltype(ct_b)>, float>();
    threadgroup float sm_p[4][16 * 32];
    tensor<threadgroup float, dextents<int, 2>, tensor_inline> tS(&sm_p[sg][0], dextents<int, 2>(32, 16));
    int chunk = (nblk + 3) >> 2;
    int kb0 = int(sg) * chunk;
    int kb1 = min(nblk, kb0 + chunk);
    int row = row_base + int(lane);
    for (ushort e = 0; e < acc0.get_capacity(); ++e) {
        acc0[e] = 0.0f;
        acc1[e] = 0.0f;
    }
    for (int b = kb0; b < kb1; ++b) {
        const device uchar* bp = tbase + ulong(b) * 576ul;
        uint4 wv = reinterpret_cast<const device uint4*>(bp)[lane];
        half4 dw = reinterpret_cast<const device half4*>(bp + 512ul)[cy];
        uint w[4] = {wv.x, wv.y, wv.z, wv.w};
        half d[4] = {dw.x, dw.y, dw.z, dw.w};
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
        auto sA0 = tA.slice(b * 32, m0);
        op.run(sA0, ct_b, acc0);
        if (nb > 16) {
            auto sA1 = tA.slice(b * 32, m0 + 16);
            op.run(sA1, ct_b, acc1);
        }
    }
    acc0.store(tS);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    int nb0 = min(16, nb);
    if (row < n_out) {
        for (int lm = int(sg); lm < nb0; lm += 4) {
            int off = lm * 32 + int(lane);
            Y[ulong(m0 + lm) * ulong(n_out) + ulong(row)] = (sm_p[0][off] + sm_p[1][off]) + (sm_p[2][off] + sm_p[3][off]);
        }
    }
    if (nb > 16) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        acc1.store(tS);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        int nb1 = nb - 16;
        if (row < n_out) {
            for (int lm = int(sg); lm < nb1; lm += 4) {
                int off = lm * 32 + int(lane);
                Y[ulong(m0 + 16 + lm) * ulong(n_out) + ulong(row)] = (sm_p[0][off] + sm_p[1][off]) + (sm_p[2][off] + sm_p[3][off]);
            }
        }
    }
}

kernel void mtl_nax_qkv_q4_tp_b64(
    const device uchar* Wq [[buffer(0)]],
    const device uchar* Wk [[buffer(1)]],
    const device uchar* Wv [[buffer(2)]],
    device half* Xh [[buffer(3)]],
    device float* Q [[buffer(4)]],
    device float* K [[buffer(5)]],
    device float* V [[buffer(6)]],
    constant NaxQkvB4Params& p [[buffer(7)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    ushort lane [[thread_index_in_simdgroup]],
    ushort sg [[simdgroup_index_in_threadgroup]]
) {
    int ntq = (p.n_q + 31) >> 5;
    int ntk = (p.n_kv + 31) >> 5;
    int g = int(tgid.x);
    int m0 = int(tgid.y) * 32;
    const device uchar* W;
    device float* Y;
    int n_tile, n_out;
    if (g < ntq) {
        W = Wq; Y = Q; n_tile = g; n_out = p.n_q;
    } else if (g < ntq + ntk) {
        W = Wk; Y = K; n_tile = g - ntq; n_out = p.n_kv;
    } else {
        W = Wv; Y = V; n_tile = g - ntq - ntk; n_out = p.n_kv;
    }
    int row_base = n_tile * 32;
    if (row_base >= n_out || m0 >= p.B) return;
    int nb = min(32, p.B - m0);
    int nblk = p.k >> 5;
    ulong tile_bytes = ulong(nblk) * 576ul;
    const device uchar* tbase = W + ulong(n_tile) * tile_bytes;
    int cy = int(((lane >> 1u) & 3u) | ((lane >> 2u) & 4u));
    tensor<device half, dextents<int, 2>, tensor_inline> tA(Xh, dextents<int, 2>(p.k, p.B + 64));
    constexpr auto desc = matmul2d_descriptor(16, 32, 32, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroup> op;
    auto ct_b = op.template get_right_input_cooperative_tensor<half, half, float>();
    auto acc0 = op.template get_destination_cooperative_tensor<nax_unqual_t<decltype(tA)>, nax_unqual_t<decltype(ct_b)>, float>();
    auto acc1 = op.template get_destination_cooperative_tensor<nax_unqual_t<decltype(tA)>, nax_unqual_t<decltype(ct_b)>, float>();
    threadgroup float sm_p[4][16 * 32];
    tensor<threadgroup float, dextents<int, 2>, tensor_inline> tS(&sm_p[sg][0], dextents<int, 2>(32, 16));
    int chunk = (nblk + 3) >> 2;
    int kb0 = int(sg) * chunk;
    int kb1 = min(nblk, kb0 + chunk);
    int row = row_base + int(lane);
    for (ushort e = 0; e < acc0.get_capacity(); ++e) {
        acc0[e] = 0.0f;
        acc1[e] = 0.0f;
    }
    for (int b = kb0; b < kb1; ++b) {
        const device uchar* bp = tbase + ulong(b) * 576ul;
        uint4 wv = reinterpret_cast<const device uint4*>(bp)[lane];
        half4 dw = reinterpret_cast<const device half4*>(bp + 512ul)[cy];
        uint w[4] = {wv.x, wv.y, wv.z, wv.w};
        half d[4] = {dw.x, dw.y, dw.z, dw.w};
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
        auto sA0 = tA.slice(b * 32, m0);
        op.run(sA0, ct_b, acc0);
        if (nb > 16) {
            auto sA1 = tA.slice(b * 32, m0 + 16);
            op.run(sA1, ct_b, acc1);
        }
    }
    acc0.store(tS);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    int nb0 = min(16, nb);
    if (row < n_out) {
        for (int lm = int(sg); lm < nb0; lm += 4) {
            int off = lm * 32 + int(lane);
            Y[ulong(m0 + lm) * ulong(n_out) + ulong(row)] = (sm_p[0][off] + sm_p[1][off]) + (sm_p[2][off] + sm_p[3][off]);
        }
    }
    if (nb > 16) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        acc1.store(tS);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        int nb1 = nb - 16;
        if (row < n_out) {
            for (int lm = int(sg); lm < nb1; lm += 4) {
                int off = lm * 32 + int(lane);
                Y[ulong(m0 + 16 + lm) * ulong(n_out) + ulong(row)] = (sm_p[0][off] + sm_p[1][off]) + (sm_p[2][off] + sm_p[3][off]);
            }
        }
    }
}

struct F16PairB64Params {
    int n_a;
    int n_b;
    int k;
    int B;
};

kernel void mtl_gemm_f16_pair_b64(
    const device half* Wa [[buffer(0)]],
    const device half* Wb [[buffer(1)]],
    const device float* X [[buffer(2)]],
    device float* Ya [[buffer(3)]],
    device float* Yb [[buffer(4)]],
    constant F16PairB64Params& p [[buffer(5)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    ushort lane [[thread_index_in_simdgroup]],
    ushort sg [[simdgroup_index_in_threadgroup]]
) {
    int g = int(tgid.x);
    int m0 = int(tgid.y) * 16;
    if (g >= p.n_a + p.n_b || m0 >= p.B) return;
    bool is_b = (g >= p.n_a);
    int row = is_b ? (g - p.n_a) : g;
    int n_out = is_b ? p.n_b : p.n_a;
    const device half4* w4 = reinterpret_cast<const device half4*>((is_b ? Wb : Wa) + ulong(row) * ulong(p.k));
    device float* Y = is_b ? Yb : Ya;
    int nb = min(16, p.B - m0);
    int k4 = p.k >> 2;
    float acc[16];
    for (int m = 0; m < 16; ++m) acc[m] = 0.0f;
    for (int i = int(tid); i < k4; i += 128) {
        float4 wv = float4(w4[i]);
        for (int m = 0; m < nb; ++m) {
            float4 xv = reinterpret_cast<const device float4*>(X + ulong(m0 + m) * ulong(p.k))[i];
            acc[m] += dot(wv, xv);
        }
    }
    threadgroup float sm[4][16];
    for (int m = 0; m < nb; ++m) {
        float s = simd_sum(acc[m]);
        if (lane == 0u) sm[sg][m] = s;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid < uint(nb)) {
        Y[ulong(m0 + int(tid)) * ulong(n_out) + ulong(row)] = (sm[0][tid] + sm[1][tid]) + (sm[2][tid] + sm[3][tid]);
    }
}

kernel void mtl_nax_gemm_f16_pair_b64(
    device half* Wa [[buffer(0)]],
    device half* Wb [[buffer(1)]],
    device half* Xh [[buffer(2)]],
    device float* Ya [[buffer(3)]],
    device float* Yb [[buffer(4)]],
    constant F16PairB64Params& p [[buffer(5)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    int nta = p.n_a >> 5;
    int gx = int(tgid.x);
    int m0 = int(tgid.y) * 64;
    if (m0 >= p.B) return;
    bool is_b = (gx >= nta);
    int n0 = (is_b ? (gx - nta) : gx) * 32;
    int n_out = is_b ? p.n_b : p.n_a;
    device half* W = is_b ? Wb : Wa;
    device float* Y = is_b ? Yb : Ya;
    int nb = min(64, p.B - m0);
    tensor<device half, dextents<int, 2>, tensor_inline> tA(Xh, dextents<int, 2>(p.k, p.B + 64));
    tensor<device half, dextents<int, 2>, tensor_inline> tB(W, dextents<int, 2>(p.k, n_out));
    constexpr auto desc = matmul2d_descriptor(64, 32, dynamic_extent, false, true, false, matmul2d_descriptor::mode::multiply);
    matmul2d<desc, execution_simdgroups<4>> op;
    auto acc = op.template get_destination_cooperative_tensor<nax_unqual_t<decltype(tA)>, nax_unqual_t<decltype(tB)>, float>();
    auto sA = tA.slice(0, m0);
    auto sB = tB.slice(0, n0);
    op.run(sA, sB, acc);
    threadgroup float sm_y[64 * 32];
    for (ushort i = 0; i < acc.get_capacity(); ++i) {
        if (!acc.is_valid_element(i)) continue;
        auto idx = acc.get_multidimensional_index(i);
        sm_y[int(idx[1]) * 32 + int(idx[0])] = acc[i];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    int c4 = int(tid & 7u);
    for (int r = int(tid >> 3); r < nb; r += 16) {
        reinterpret_cast<device float4*>(Y + ulong(m0 + r) * ulong(n_out) + ulong(n0))[c4] =
            reinterpret_cast<threadgroup float4*>(sm_y + r * 32)[c4];
    }
}

kernel void mtl_nax_hc_down_w8a8_64x64(
    device int8_t* W [[buffer(0)]],
    const device float* sw [[buffer(1)]],
    device int8_t* Xi8 [[buffer(2)]],
    const device float* sx [[buffer(3)]],
    device half* dst_h [[buffer(4)]],
    device float* inject_g [[buffer(5)]],
    constant NaxHcDownSplitParams& p [[buffer(6)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    int n0 = int(tgid.x) * 64;
    int m0 = int(tgid.y) * 64;
    if (n0 >= p.n_out || m0 >= p.b_cnt) return;
    int nb = min(64, p.b_cnt - m0);
    int n_pad = ((p.n_out + 127) & ~127);
    int b_pad = ((p.b_cnt + 127) & ~63);
    threadgroup float sm_sx[64];
    threadgroup float sm_sw[64];
    float inv_hc = 1.0f / float(p.hc_mult);
    if (tid < 64u) {
        sm_sx[tid] = (int(tid) < nb) ? (sx[m0 + int(tid)] * inv_hc) : 0.0f;
        sm_sw[tid] = (n0 + int(tid) < p.n_out) ? sw[n0 + int(tid)] : 0.0f;
    }
    tensor<device int8_t, dextents<int, 2>, tensor_inline> tA(Xi8, dextents<int, 2>(p.k_dim, b_pad));
    tensor<device int8_t, dextents<int, 2>, tensor_inline> tB(W, dextents<int, 2>(p.k_dim, n_pad));
    constexpr auto desc = matmul2d_descriptor(64, 64, dynamic_extent, false, true, false, matmul2d_descriptor::mode::multiply);
    matmul2d<desc, execution_simdgroups<4>> op;
    auto acc = op.template get_destination_cooperative_tensor<nax_unqual_t<decltype(tA)>, nax_unqual_t<decltype(tB)>, int32_t>();
    auto sA = tA.slice(0, m0);
    auto sB = tB.slice(0, n0);
    op.run(sA, sB, acc);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    threadgroup float sm_y[64 * 64];
    for (ushort i = 0; i < acc.get_capacity(); ++i) {
        if (!acc.is_valid_element(i)) continue;
        auto idx = acc.get_multidimensional_index(i);
        int ln = int(idx[0]);
        int lm = int(idx[1]);
        sm_y[lm * 64 + ln] = float(acc[i]) * (sm_sx[lm] * sm_sw[ln]);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (int idx = int(tid); idx < nb * 64; idx += 128) {
        int lm = idx >> 6;
        int ln = idx & 63;
        int row = n0 + ln;
        if (row < p.n_out) {
            float val = sm_y[idx];
            int m = m0 + lm;
            if (row < p.low_rank) {
                dst_h[ulong(m) * ulong(p.low_rank) + ulong(row)] = half(val / (1.0f + exp(-val)));
            } else if (p.fused_inject != 0 && row < p.low_rank + p.hc_mult) {
                inject_g[ulong(m) * ulong(p.hc_mult) + ulong(row - p.low_rank)] = 2.0f / (1.0f + exp(-val));
            }
        }
    }
}

kernel void mtl_nax_hc_up_collapse_w8a8_64x64(
    device int8_t* W [[buffer(0)]],
    const device float* sw [[buffer(1)]],
    device int8_t* Xi8 [[buffer(2)]],
    const device float* sx [[buffer(3)]],
    const device half* norm_h [[buffer(4)]],
    device float* dst [[buffer(5)]],
    device half* dst_h [[buffer(6)]],
    constant NaxHcUpCollapseParams& p [[buffer(7)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    int n0 = int(tgid.x) * 64;
    int m0 = int(tgid.y) * 64;
    if (n0 >= p.n_embd || m0 >= p.b_cnt) return;
    int nb = min(64, p.b_cnt - m0);
    int n_tot = p.hc_mult * p.n_embd;
    int n_pad = ((n_tot + 127) & ~127);
    int b_pad = ((p.b_cnt + 127) & ~63);
    threadgroup float sm_sx[64];
    threadgroup float sm_sw[64];
    threadgroup float sm_sum[64 * 64];
    if (tid < 64u) {
        sm_sx[tid] = (int(tid) < nb) ? sx[m0 + int(tid)] : 0.0f;
    }
    for (int i = int(tid); i < 64 * 64; i += 128) sm_sum[i] = 0.0f;
    tensor<device int8_t, dextents<int, 2>, tensor_inline> tA(Xi8, dextents<int, 2>(p.low_rank, b_pad));
    tensor<device int8_t, dextents<int, 2>, tensor_inline> tB(W, dextents<int, 2>(p.low_rank, n_pad));
    constexpr auto desc = matmul2d_descriptor(64, 64, dynamic_extent, false, true, false, matmul2d_descriptor::mode::multiply);
    matmul2d<desc, execution_simdgroups<4>> op;
    auto acc = op.template get_destination_cooperative_tensor<nax_unqual_t<decltype(tA)>, nax_unqual_t<decltype(tB)>, int32_t>();
    auto sA = tA.slice(0, m0);
    for (int hm = 0; hm < p.hc_mult; ++hm) {
        int wr0 = hm * p.n_embd + n0;
        if (tid < 64u) sm_sw[tid] = sw[wr0 + int(tid)];
        threadgroup_barrier(mem_flags::mem_threadgroup);
        auto sB = tB.slice(0, wr0);
        op.run(sA, sB, acc);
        for (ushort i = 0; i < acc.get_capacity(); ++i) {
            if (!acc.is_valid_element(i)) continue;
            auto idx = acc.get_multidimensional_index(i);
            int ln = int(idx[0]);
            int lm = int(idx[1]);
            if (lm < nb) {
                float v = float(acc[i]) * (sm_sx[lm] * sm_sw[ln]);
                float g = 1.0f / (1.0f + exp(-v));
                sm_sum[lm * 64 + ln] += float(norm_h[ulong(m0 + lm) * ulong(n_tot) + ulong(wr0 + ln)]) * g;
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    int c4 = int(tid & 15u);
    float inv_hc = 1.0f / float(p.hc_mult);
    for (int lm = int(tid >> 4); lm < nb; lm += 8) {
        float4 ov = reinterpret_cast<threadgroup float4*>(sm_sum + lm * 64)[c4] * inv_hc;
        ulong oi = ulong(m0 + lm) * ulong(p.n_embd) + ulong(n0);
        reinterpret_cast<device float4*>(dst + oi)[c4] = ov;
        if (p.write_q8 == 2) {
            reinterpret_cast<device half4*>(dst_h + oi)[c4] = half4(ov);
        }
    }
}
