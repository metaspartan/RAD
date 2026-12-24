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
        sm_T[i * 32 + j] = 0.0f;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (lane < 8u) {
        int b0 = int(sg) * 8;
        int jc = int(lane);
        for (int r = 0; r < 8; ++r) {
            float tv = 0.0f;
            if (r == jc) tv = 1.0f;
            else if (r > jc) {
                float s = 0.0f;
                for (int m = jc; m < r; ++m) s = fma(sm_A[(b0 + r) * 32 + (b0 + m)], sm_T[(b0 + m) * 32 + (b0 + jc)], s);
                tv = -s;
            }
            sm_T[(b0 + r) * 32 + (b0 + jc)] = tv;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    {
        int blk = int(sg) >> 1;
        int sub = int(sg) & 1;
        int lr = int(lane >> 3);
        int lc = int(lane & 7u);
        int base = blk * 16;
        int row = base + 8 + sub * 4 + lr;
        int col = base + lc;
        float xv = 0.0f;
        for (int m = lc; m < 8; ++m) xv = fma(sm_A[row * 32 + (base + m)], sm_T[(base + m) * 32 + col], xv);
        sm_T[row * 32 + col] = xv;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float tv = 0.0f;
        int rlim = sub * 4 + lr;
        for (int m = 0; m <= rlim; ++m) tv = fma(sm_T[row * 32 + (base + 8 + m)], sm_T[(base + 8 + m) * 32 + col], tv);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        sm_T[row * 32 + col] = -tv;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    {
        int lc = int(lane & 15u);
        int rh = int(lane >> 4);
        int r0 = 16 + int(sg) * 4 + rh * 2;
        int r1 = r0 + 1;
        float x0 = 0.0f, x1 = 0.0f;
        for (int m = lc; m < 16; ++m) {
            float tm = sm_T[m * 32 + lc];
            x0 = fma(sm_A[r0 * 32 + m], tm, x0);
            x1 = fma(sm_A[r1 * 32 + m], tm, x1);
        }
        sm_T[r0 * 32 + lc] = x0;
        sm_T[r1 * 32 + lc] = x1;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float t0v = 0.0f, t1v = 0.0f;
        int l0 = r0 - 16, l1 = r1 - 16;
        for (int m = 0; m <= l0; ++m) t0v = fma(sm_T[r0 * 32 + (16 + m)], sm_T[(16 + m) * 32 + lc], t0v);
        for (int m = 0; m <= l1; ++m) t1v = fma(sm_T[r1 * 32 + (16 + m)], sm_T[(16 + m) * 32 + lc], t1v);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        sm_T[r0 * 32 + lc] = -t0v;
        sm_T[r1 * 32 + lc] = -t1v;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (int i = int(sg); i < 32; i += 4) {
        sm_Th[i * 32 + j] = half(sm_T[i * 32 + j]);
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
        if (rvalid && nblk > 0) {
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
                auto sA0 = tA.slice(b * 32, cur);
                op.run(sA0, ct_b, acc0);
                if (nt > 16) {
                    auto sA1 = tA.slice(b * 32, cur + 16);
                    op.run(sA1, ct_b, acc1);
                }
                wv = wv_n;
                dw = dw_n;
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
        if (rvalid && nblk > 0) {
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
                auto sA0 = tA.slice(b * 32, cur);
                op.run(sA0, ct_b, acc0);
                if (nt > 16) {
                    auto sA1 = tA.slice(b * 32, cur + 16);
                    op.run(sA1, ct_b, acc1);
                }
                wv = wv_n;
                dw = dw_n;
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

struct NaxQkvgB4Params {
    int n_q;
    int n_kv;
    int n_g;
    int k;
    int B;
};

kernel void mtl_nax_qkvg_q4_tp_b16(
    const device uchar* Wq [[buffer(0)]],
    const device uchar* Wk [[buffer(1)]],
    const device uchar* Wv [[buffer(2)]],
    const device uchar* Wg [[buffer(3)]],
    device half* Xh [[buffer(4)]],
    device float* Q [[buffer(5)]],
    device float* K [[buffer(6)]],
    device float* V [[buffer(7)]],
    device float* G [[buffer(8)]],
    constant NaxQkvgB4Params& p [[buffer(9)]],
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
    } else if (g < ntq + 2 * ntk) {
        W = Wv; Y = V; n_tile = g - ntq - ntk; n_out = p.n_kv;
    } else {
        W = Wg; Y = G; n_tile = g - ntq - 2 * ntk; n_out = p.n_g;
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

kernel void mtl_nax_qkvg_q4_tp_b64(
    const device uchar* Wq [[buffer(0)]],
    const device uchar* Wk [[buffer(1)]],
    const device uchar* Wv [[buffer(2)]],
    const device uchar* Wg [[buffer(3)]],
    device half* Xh [[buffer(4)]],
    device float* Q [[buffer(5)]],
    device float* K [[buffer(6)]],
    device float* V [[buffer(7)]],
    device float* G [[buffer(8)]],
    constant NaxQkvgB4Params& p [[buffer(9)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    ushort lane [[thread_index_in_simdgroup]],
    ushort sg [[simdgroup_index_in_threadgroup]]
) {
    int m0 = int(tgid.y) * 32;
    if (m0 >= p.B) return;
    int nb = min(32, p.B - m0);
    int ntq = (p.n_q + 31) >> 5;
    int ntk = (p.n_kv + 31) >> 5;
    int g = int(tgid.x);
    const device uchar* W;
    device float* Y;
    int n_tile, n_out;
    if (g < ntq) {
        W = Wq; Y = Q; n_tile = g; n_out = p.n_q;
    } else if (g < ntq + ntk) {
        W = Wk; Y = K; n_tile = g - ntq; n_out = p.n_kv;
    } else if (g < ntq + 2 * ntk) {
        W = Wv; Y = V; n_tile = g - ntq - ntk; n_out = p.n_kv;
    } else {
        W = Wg; Y = G; n_tile = g - ntq - 2 * ntk; n_out = p.n_g;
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
    auto acc0 = op.template get_destination_cooperative_tensor<nax_unqual_t<decltype(tA)>, nax_unqual_t<decltype(ct_b)>, float>();
    auto acc1 = op.template get_destination_cooperative_tensor<nax_unqual_t<decltype(tA)>, nax_unqual_t<decltype(ct_b)>, float>();
    for (ushort e = 0; e < acc0.get_capacity(); ++e) { acc0[e] = 0.0f; acc1[e] = 0.0f; }
    int chunk = (nblk + 3) >> 2;
    int kb0 = int(sg) * chunk;
    int kb1 = min(nblk, kb0 + chunk);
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
    threadgroup float sm_p[4][16 * 32];
    tensor<threadgroup float, dextents<int, 2>, tensor_inline> tS(&sm_p[sg][0], dextents<int, 2>(32, 16));
    int row = row_base + int(lane);
    acc0.store(tS);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    int n0 = min(16, nb);
    if (row < n_out) {
        for (int m = int(sg); m < n0; m += 4) {
            int off = m * 32 + int(lane);
            Y[ulong(m0 + m) * ulong(n_out) + ulong(row)] = (sm_p[0][off] + sm_p[1][off]) + (sm_p[2][off] + sm_p[3][off]);
        }
    }
    if (nb > 16) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        acc1.store(tS);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        int n1 = nb - 16;
        if (row < n_out) {
            for (int m = int(sg); m < n1; m += 4) {
                int off = m * 32 + int(lane);
                Y[ulong(m0 + 16 + m) * ulong(n_out) + ulong(row)] = (sm_p[0][off] + sm_p[1][off]) + (sm_p[2][off] + sm_p[3][off]);
            }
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

struct NaxGdnIn4ChunkParams { int n_qkv; int n_z; int n_a; int n_b; int k; int B; };

kernel void mtl_nax_gdn_in4_q4_f16_b16(
    const device uchar* Wqkv [[buffer(0)]],
    const device uchar* Wz [[buffer(1)]],
    device half* Wa [[buffer(2)]],
    device half* Wb [[buffer(3)]],
    device half* Xh [[buffer(4)]],
    device float* Yqkv [[buffer(5)]],
    device float* Yz [[buffer(6)]],
    device float* Ya [[buffer(7)]],
    device float* Yb [[buffer(8)]],
    constant NaxGdnIn4ChunkParams& p [[buffer(9)]],
    uint tgid [[threadgroup_position_in_grid]],
    ushort lane [[thread_index_in_simdgroup]],
    ushort sg [[simdgroup_index_in_threadgroup]]
) {
    int ntq = (p.n_qkv + 31) >> 5;
    int ntz = (p.n_z + 31) >> 5;
    int nta = (p.n_a + 31) >> 5;
    int g = int(tgid);
    int nblk = p.k >> 5;
    tensor<device half, dextents<int, 2>, tensor_inline> tA(Xh, dextents<int, 2>(p.k, p.B + 64));
    constexpr auto desc = matmul2d_descriptor(16, 32, 32, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroup> op;
    threadgroup float sm_p[4][16 * 32];
    tensor<threadgroup float, dextents<int, 2>, tensor_inline> tS(&sm_p[sg][0], dextents<int, 2>(32, 16));
    int chunk = (nblk + 3) >> 2;
    int kb0 = int(sg) * chunk;
    int kb1 = min(nblk, kb0 + chunk);
    if (g >= ntq + ntz) {
        int fg = g - (ntq + ntz);
        bool is_beta = (fg >= nta);
        int n_tile = is_beta ? (fg - nta) : fg;
        int n_out = is_beta ? p.n_b : p.n_a;
        int row_base = n_tile * 32;
        if (row_base >= n_out) return;
        device half* Wf = is_beta ? Wb : Wa;
        device float* Y = is_beta ? Yb : Ya;
        tensor<device half, dextents<int, 2>, tensor_inline> tB(Wf, dextents<int, 2>(p.k, n_out));
        auto acc = op.template get_destination_cooperative_tensor<nax_unqual_t<decltype(tA)>, nax_unqual_t<decltype(tB)>, float>();
        for (ushort e = 0; e < acc.get_capacity(); ++e) acc[e] = 0.0f;
        for (int b = kb0; b < kb1; ++b) {
            auto sA = tA.slice(b * 32, 0);
            auto sB = tB.slice(b * 32, row_base);
            op.run(sA, sB, acc);
        }
        acc.store(tS);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        int row = row_base + int(lane);
        if (row < n_out) {
            for (int m = int(sg); m < p.B; m += 4) {
                int off = m * 32 + int(lane);
                Y[ulong(m) * ulong(n_out) + ulong(row)] = (sm_p[0][off] + sm_p[1][off]) + (sm_p[2][off] + sm_p[3][off]);
            }
        }
        return;
    }
    bool is_z = (g >= ntq);
    int n_tile = is_z ? (g - ntq) : g;
    int n_out = is_z ? p.n_z : p.n_qkv;
    int row_base = n_tile * 32;
    if (row_base >= n_out) return;
    ulong tile_bytes = ulong(nblk) * 576ul;
    const device uchar* tbase = (is_z ? Wz : Wqkv) + ulong(n_tile) * tile_bytes;
    device float* Y = is_z ? Yz : Yqkv;
    int cy = int(((lane >> 1u) & 3u) | ((lane >> 2u) & 4u));
    auto ct_b = op.template get_right_input_cooperative_tensor<half, half, float>();
    auto acc = op.template get_destination_cooperative_tensor<nax_unqual_t<decltype(tA)>, nax_unqual_t<decltype(ct_b)>, float>();
    for (ushort e = 0; e < acc.get_capacity(); ++e) acc[e] = 0.0f;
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

kernel void mtl_nax_gdn_in4_q4_f16_b64(
    const device uchar* Wqkv [[buffer(0)]],
    const device uchar* Wz [[buffer(1)]],
    device half* Wa [[buffer(2)]],
    device half* Wb [[buffer(3)]],
    device half* Xh [[buffer(4)]],
    device float* Yqkv [[buffer(5)]],
    device float* Yz [[buffer(6)]],
    device float* Ya [[buffer(7)]],
    device float* Yb [[buffer(8)]],
    constant NaxGdnIn4ChunkParams& p [[buffer(9)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    ushort lane [[thread_index_in_simdgroup]],
    ushort sg [[simdgroup_index_in_threadgroup]]
) {
    int ntq = (p.n_qkv + 31) >> 5;
    int ntz = (p.n_z + 31) >> 5;
    int nta = (p.n_a + 31) >> 5;
    int g = int(tgid.x);
    int m0 = int(tgid.y) * 32;
    if (m0 >= p.B) return;
    int nb = min(32, p.B - m0);
    int nblk = p.k >> 5;
    tensor<device half, dextents<int, 2>, tensor_inline> tA(Xh, dextents<int, 2>(p.k, p.B + 64));
    constexpr auto desc = matmul2d_descriptor(16, 32, 32, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroup> op;
    threadgroup float sm_p[4][16 * 32];
    tensor<threadgroup float, dextents<int, 2>, tensor_inline> tS(&sm_p[sg][0], dextents<int, 2>(32, 16));
    int chunk = (nblk + 3) >> 2;
    int kb0 = int(sg) * chunk;
    int kb1 = min(nblk, kb0 + chunk);
    if (g >= ntq + ntz) {
        int fg = g - (ntq + ntz);
        bool is_beta = (fg >= nta);
        int n_tile = is_beta ? (fg - nta) : fg;
        int n_out = is_beta ? p.n_b : p.n_a;
        int row_base = n_tile * 32;
        if (row_base >= n_out) return;
        device half* Wf = is_beta ? Wb : Wa;
        device float* Y = is_beta ? Yb : Ya;
        tensor<device half, dextents<int, 2>, tensor_inline> tB(Wf, dextents<int, 2>(p.k, n_out));
        auto acc0 = op.template get_destination_cooperative_tensor<nax_unqual_t<decltype(tA)>, nax_unqual_t<decltype(tB)>, float>();
        auto acc1 = op.template get_destination_cooperative_tensor<nax_unqual_t<decltype(tA)>, nax_unqual_t<decltype(tB)>, float>();
        for (ushort e = 0; e < acc0.get_capacity(); ++e) { acc0[e] = 0.0f; acc1[e] = 0.0f; }
        for (int b = kb0; b < kb1; ++b) {
            auto sA0 = tA.slice(b * 32, m0);
            auto sB = tB.slice(b * 32, row_base);
            op.run(sA0, sB, acc0);
            if (nb > 16) {
                auto sA1 = tA.slice(b * 32, m0 + 16);
                op.run(sA1, sB, acc1);
            }
        }
        int row = row_base + int(lane);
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
        return;
    }
    bool is_z = (g >= ntq);
    int n_tile = is_z ? (g - ntq) : g;
    int n_out = is_z ? p.n_z : p.n_qkv;
    int row_base = n_tile * 32;
    if (row_base >= n_out) return;
    ulong tile_bytes = ulong(nblk) * 576ul;
    const device uchar* tbase = (is_z ? Wz : Wqkv) + ulong(n_tile) * tile_bytes;
    device float* Y = is_z ? Yz : Yqkv;
    int cy = int(((lane >> 1u) & 3u) | ((lane >> 2u) & 4u));
    auto ct_b = op.template get_right_input_cooperative_tensor<half, half, float>();
    auto acc0 = op.template get_destination_cooperative_tensor<nax_unqual_t<decltype(tA)>, nax_unqual_t<decltype(ct_b)>, float>();
    auto acc1 = op.template get_destination_cooperative_tensor<nax_unqual_t<decltype(tA)>, nax_unqual_t<decltype(ct_b)>, float>();
    int row = row_base + int(lane);
    for (ushort e = 0; e < acc0.get_capacity(); ++e) { acc0[e] = 0.0f; acc1[e] = 0.0f; }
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
    int m0 = int(tgid.y) * 32;
    if (m0 >= p.B) return;
    bool is_b = (gx >= nta);
    int n0 = (is_b ? (gx - nta) : gx) * 32;
    int n_out = is_b ? p.n_b : p.n_a;
    device half* W = is_b ? Wb : Wa;
    device float* Y = is_b ? Yb : Ya;
    tensor<device half, dextents<int, 2>, tensor_inline> tA(Xh, dextents<int, 2>(p.k, p.B + 64));
    tensor<device half, dextents<int, 2>, tensor_inline> tB(W, dextents<int, 2>(p.k, n_out));
    constexpr auto desc = matmul2d_descriptor(32, 32, dynamic_extent, false, true, false, matmul2d_descriptor::mode::multiply);
    matmul2d<desc, execution_simdgroups<2>> op;
    auto acc = op.template get_destination_cooperative_tensor<nax_unqual_t<decltype(tA)>, nax_unqual_t<decltype(tB)>, float>();
    auto sA = tA.slice(0, m0);
    auto sB = tB.slice(0, n0);
    op.run(sA, sB, acc);
    if (m0 + 32 <= p.B && n0 + 32 <= n_out) {
        tensor<device float, dextents<int, 2>, tensor_inline> tC(Y, dextents<int, 2>(n_out, p.B));
        auto sC = tC.slice(n0, m0);
        acc.store(sC);
    } else {
        int nb = min(32, p.B - m0);
        threadgroup float sm_y[32 * 32];
        tensor<threadgroup float, dextents<int, 2>, tensor_inline> tS(sm_y, dextents<int, 2>(32, 32));
        acc.store(tS);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        int c4 = int(tid & 7u);
        for (int r = int(tid >> 3); r < nb; r += 8) {
            reinterpret_cast<device float4*>(Y + ulong(m0 + r) * ulong(n_out) + ulong(n0))[c4] =
                reinterpret_cast<threadgroup float4*>(sm_y + r * 32)[c4];
        }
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

kernel void mtl_nax_hc_down_w8a8_64x256_i8(
    device int8_t* W [[buffer(0)]],
    const device float* sw [[buffer(1)]],
    device int8_t* Xi8 [[buffer(2)]],
    const device float* sx [[buffer(3)]],
    device int8_t* low_xi8 [[buffer(4)]],
    device float* low_sx [[buffer(5)]],
    device float* inject_g [[buffer(6)]],
    constant NaxHcDownSplitParams& p [[buffer(7)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    int m0 = int(tgid.y) * 64;
    if (m0 >= p.b_cnt) return;
    int nb = min(64, p.b_cnt - m0);
    int n_pad = ((p.n_out + 127) & ~127);
    int b_pad = ((p.b_cnt + 127) & ~63);
    threadgroup float sm_sx[64];
    threadgroup float sm_sw[256];
    threadgroup half sm_y[32 * 256];
    float inv_hc = 1.0f / float(p.hc_mult);
    sm_sw[tid] = sw[tid];
    if (tid < 64u) {
        sm_sx[tid] = (int(tid) < nb) ? (sx[m0 + int(tid)] * inv_hc) : 0.0f;
    }
    tensor<device int8_t, dextents<int, 2>, tensor_inline> tA(Xi8, dextents<int, 2>(p.k_dim, b_pad));
    tensor<device int8_t, dextents<int, 2>, tensor_inline> tB(W, dextents<int, 2>(p.k_dim, n_pad));
    constexpr auto desc_k = matmul2d_descriptor(64, 256, 2048, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    constexpr auto desc_ig_k = matmul2d_descriptor(64, 32, 2048, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc_k, execution_simdgroups<8>> op_k;
    matmul2d<desc_ig_k, execution_simdgroups<8>> op_ig_k;
    auto acc = op_k.template get_destination_cooperative_tensor<nax_unqual_t<decltype(tA)>, nax_unqual_t<decltype(tB)>, int32_t>();
    auto acc_ig = op_ig_k.template get_destination_cooperative_tensor<nax_unqual_t<decltype(tA)>, nax_unqual_t<decltype(tB)>, int32_t>();
    if ((p.k_dim & 2047) == 0 && p.fused_inject != 0) {
        for (ushort i = 0; i < acc.get_capacity(); ++i) if (acc.is_valid_element(i)) acc[i] = 0;
        for (ushort i = 0; i < acc_ig.get_capacity(); ++i) if (acc_ig.is_valid_element(i)) acc_ig[i] = 0;
        for (int k0 = 0; k0 < p.k_dim; k0 += 2048) {
            auto sA = tA.slice(k0, m0);
            auto sB = tB.slice(k0, 0);
            auto sBig = tB.slice(k0, 256);
            op_k.run(sA, sB, acc);
            op_ig_k.run(sA, sBig, acc_ig);
        }
    } else {
        constexpr auto desc = matmul2d_descriptor(64, 256, dynamic_extent, false, true, false, matmul2d_descriptor::mode::multiply);
        matmul2d<desc, execution_simdgroups<8>> op;
        auto sA = tA.slice(0, m0);
        auto sB = tB.slice(0, 0);
        op.run(sA, sB, acc);
        if (p.fused_inject != 0) {
            constexpr auto desc_ig = matmul2d_descriptor(64, 32, dynamic_extent, false, true, false, matmul2d_descriptor::mode::multiply);
            matmul2d<desc_ig, execution_simdgroups<8>> op_ig;
            auto sBig = tB.slice(0, 256);
            op_ig.run(sA, sBig, acc_ig);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint sg = tid >> 5;
    uint lane = tid & 31u;
    for (int h = 0; h < 2; ++h) {
        int r_base = h * 32;
        int r_lim = min(32, nb - r_base);
        if (r_lim <= 0) break;
        for (ushort i = 0; i < acc.get_capacity(); ++i) {
            if (!acc.is_valid_element(i)) continue;
            auto idx = acc.get_multidimensional_index(i);
            int lm = int(idx[1]);
            if (lm >= r_base && lm < r_base + 32) {
                int ln = int(idx[0]);
                float v = float(acc[i]) * (sm_sx[lm] * sm_sw[ln]);
                sm_y[(lm - r_base) * 256 + ln] = half(v / (1.0f + exp(-v)));
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (int r = int(sg); r < r_lim; r += 8) {
            float4 a0 = float4(*reinterpret_cast<threadgroup half4*>(&sm_y[r * 256 + int(lane) * 8 + 0]));
            float4 a1 = float4(*reinterpret_cast<threadgroup half4*>(&sm_y[r * 256 + int(lane) * 8 + 4]));
            float4 mx4 = fmax(fabs(a0), fabs(a1));
            float lmax = fmax(fmax(mx4.x, mx4.y), fmax(mx4.z, mx4.w));
            float rmax = simd_max(lmax);
            float sc = (rmax > 1e-12f) ? (rmax * (1.0f / 127.0f)) : (1.0f / 127.0f);
            float inv = (rmax > 1e-12f) ? (127.0f / rmax) : 0.0f;
            int gm = m0 + r_base + r;
            if (lane == 0u) low_sx[gm] = sc;
            device char4* dp = reinterpret_cast<device char4*>(low_xi8 + ulong(gm) * 256ul);
            dp[lane * 2u + 0u] = char4(clamp(rint(a0 * inv), -127.0f, 127.0f));
            dp[lane * 2u + 1u] = char4(clamp(rint(a1 * inv), -127.0f, 127.0f));
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (p.fused_inject != 0) {
        if (tid < 32u) {
            sm_sw[tid] = (256 + int(tid) < p.n_out) ? sw[256 + int(tid)] : 0.0f;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (ushort i = 0; i < acc_ig.get_capacity(); ++i) {
            if (!acc_ig.is_valid_element(i)) continue;
            auto idx = acc_ig.get_multidimensional_index(i);
            int ln = int(idx[0]);
            int lm = int(idx[1]);
            if (lm < nb && ln < p.hc_mult) {
                float val = float(acc_ig[i]) * (sm_sx[lm] * sm_sw[ln]);
                inject_g[ulong(m0 + lm) * ulong(p.hc_mult) + ulong(ln)] = 2.0f / (1.0f + exp(-val));
            }
        }
    }
}

kernel void mtl_nax_hc_down_w8a8_16x256_i8(
    device int8_t* W [[buffer(0)]],
    const device float* sw [[buffer(1)]],
    device int8_t* Xi8 [[buffer(2)]],
    const device float* sx [[buffer(3)]],
    device int8_t* low_xi8 [[buffer(4)]],
    device float* low_sx [[buffer(5)]],
    device float* inject_g [[buffer(6)]],
    constant NaxHcDownSplitParams& p [[buffer(7)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    int m0 = int(tgid.y) * 16;
    if (m0 >= p.b_cnt) return;
    int nb = min(16, p.b_cnt - m0);
    int n_pad = ((p.n_out + 127) & ~127);
    int b_pad = ((p.b_cnt + 127) & ~63);
    threadgroup float sm_sx[16];
    threadgroup float sm_sw[256];
    threadgroup half sm_y[16 * 256];
    float inv_hc = 1.0f / float(p.hc_mult);
    sm_sw[tid] = sw[tid];
    sm_sw[tid + 128u] = sw[tid + 128u];
    if (tid < 16u) {
        sm_sx[tid] = (int(tid) < nb) ? (sx[m0 + int(tid)] * inv_hc) : 0.0f;
    }
    tensor<device int8_t, dextents<int, 2>, tensor_inline> tA(Xi8, dextents<int, 2>(p.k_dim, b_pad));
    tensor<device int8_t, dextents<int, 2>, tensor_inline> tB(W, dextents<int, 2>(p.k_dim, n_pad));
    constexpr auto desc_k = matmul2d_descriptor(16, 256, 2048, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    constexpr auto desc_ig_k = matmul2d_descriptor(16, 32, 2048, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc_k, execution_simdgroups<4>> op_k;
    matmul2d<desc_ig_k, execution_simdgroups<4>> op_ig_k;
    auto acc = op_k.template get_destination_cooperative_tensor<nax_unqual_t<decltype(tA)>, nax_unqual_t<decltype(tB)>, int32_t>();
    auto acc_ig = op_ig_k.template get_destination_cooperative_tensor<nax_unqual_t<decltype(tA)>, nax_unqual_t<decltype(tB)>, int32_t>();
    if ((p.k_dim & 2047) == 0 && p.fused_inject != 0) {
        for (ushort i = 0; i < acc.get_capacity(); ++i) if (acc.is_valid_element(i)) acc[i] = 0;
        for (ushort i = 0; i < acc_ig.get_capacity(); ++i) if (acc_ig.is_valid_element(i)) acc_ig[i] = 0;
        for (int k0 = 0; k0 < p.k_dim; k0 += 2048) {
            auto sA = tA.slice(k0, m0);
            auto sB = tB.slice(k0, 0);
            auto sBig = tB.slice(k0, 256);
            op_k.run(sA, sB, acc);
            op_ig_k.run(sA, sBig, acc_ig);
        }
    } else {
        constexpr auto desc = matmul2d_descriptor(16, 256, dynamic_extent, false, true, false, matmul2d_descriptor::mode::multiply);
        matmul2d<desc, execution_simdgroups<4>> op;
        auto sA = tA.slice(0, m0);
        auto sB = tB.slice(0, 0);
        op.run(sA, sB, acc);
        if (p.fused_inject != 0) {
            constexpr auto desc_ig = matmul2d_descriptor(16, 32, dynamic_extent, false, true, false, matmul2d_descriptor::mode::multiply);
            matmul2d<desc_ig, execution_simdgroups<4>> op_ig;
            auto sBig = tB.slice(0, 256);
            op_ig.run(sA, sBig, acc_ig);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint sg = tid >> 5;
    uint lane = tid & 31u;
    for (ushort i = 0; i < acc.get_capacity(); ++i) {
        if (!acc.is_valid_element(i)) continue;
        auto idx = acc.get_multidimensional_index(i);
        int lm = int(idx[1]);
        if (lm < nb) {
            int ln = int(idx[0]);
            float v = float(acc[i]) * (sm_sx[lm] * sm_sw[ln]);
            sm_y[lm * 256 + ln] = half(v / (1.0f + exp(-v)));
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (int r = int(sg); r < nb; r += 4) {
        float4 a0 = float4(*reinterpret_cast<threadgroup half4*>(&sm_y[r * 256 + int(lane) * 8 + 0]));
        float4 a1 = float4(*reinterpret_cast<threadgroup half4*>(&sm_y[r * 256 + int(lane) * 8 + 4]));
        float4 mx4 = fmax(fabs(a0), fabs(a1));
        float lmax = fmax(fmax(mx4.x, mx4.y), fmax(mx4.z, mx4.w));
        float rmax = simd_max(lmax);
        float sc = (rmax > 1e-12f) ? (rmax * (1.0f / 127.0f)) : (1.0f / 127.0f);
        float inv = (rmax > 1e-12f) ? (127.0f / rmax) : 0.0f;
        int gm = m0 + r;
        if (lane == 0u) low_sx[gm] = sc;
        device char4* dp = reinterpret_cast<device char4*>(low_xi8 + ulong(gm) * 256ul);
        dp[lane * 2u + 0u] = char4(clamp(rint(a0 * inv), -127.0f, 127.0f));
        dp[lane * 2u + 1u] = char4(clamp(rint(a1 * inv), -127.0f, 127.0f));
    }
    if (p.fused_inject != 0) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid < 32u) {
            sm_sw[tid] = (256 + int(tid) < p.n_out) ? sw[256 + int(tid)] : 0.0f;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (ushort i = 0; i < acc_ig.get_capacity(); ++i) {
            if (!acc_ig.is_valid_element(i)) continue;
            auto idx = acc_ig.get_multidimensional_index(i);
            int ln = int(idx[0]);
            int lm = int(idx[1]);
            if (lm < nb && ln < p.hc_mult) {
                float val = float(acc_ig[i]) * (sm_sx[lm] * sm_sw[ln]);
                inject_g[ulong(m0 + lm) * ulong(p.hc_mult) + ulong(ln)] = 2.0f / (1.0f + exp(-val));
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

kernel void mtl_nax_hc_up_collapse_w8a8_i8_64x64(
    device int8_t* W [[buffer(0)]],
    const device float* sw [[buffer(1)]],
    device int8_t* Xi8 [[buffer(2)]],
    const device float* sx [[buffer(3)]],
    const device int8_t* norm_i8 [[buffer(4)]],
    const device float* norm_sx [[buffer(5)]],
    device float* dst [[buffer(6)]],
    device half* dst_h [[buffer(7)]],
    constant NaxHcUpCollapseParams& p [[buffer(8)]],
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
    threadgroup float sm_nsx[64];
    threadgroup float sm_sw[64];
    float inv_hc = 1.0f / float(p.hc_mult);
    if (tid < 64u) {
        sm_sx[tid] = (int(tid) < nb) ? sx[m0 + int(tid)] : 0.0f;
        sm_nsx[tid] = (int(tid) < nb) ? (norm_sx[m0 + int(tid)] * inv_hc) : 0.0f;
    }
    tensor<device int8_t, dextents<int, 2>, tensor_inline> tA(Xi8, dextents<int, 2>(p.low_rank, b_pad));
    tensor<device int8_t, dextents<int, 2>, tensor_inline> tB(W, dextents<int, 2>(p.low_rank, n_pad));
    constexpr auto desc = matmul2d_descriptor(64, 64, dynamic_extent, false, true, false, matmul2d_descriptor::mode::multiply);
    matmul2d<desc, execution_simdgroups<4>> op;
    auto acc = op.template get_destination_cooperative_tensor<nax_unqual_t<decltype(tA)>, nax_unqual_t<decltype(tB)>, int32_t>();
    auto sA = tA.slice(0, m0);
    float sum_reg[32];
    for (int k = 0; k < 32; ++k) sum_reg[k] = 0.0f;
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
                float nv = float(norm_i8[ulong(m0 + lm) * ulong(n_tot) + ulong(wr0 + ln)]) * sm_nsx[lm];
                sum_reg[i] = fma(nv, g, sum_reg[i]);
            }
        }
    }
    for (ushort i = 0; i < acc.get_capacity(); ++i) {
        if (!acc.is_valid_element(i)) continue;
        auto idx = acc.get_multidimensional_index(i);
        int ln = int(idx[0]);
        int lm = int(idx[1]);
        if (lm < nb) {
            ulong oi = ulong(m0 + lm) * ulong(p.n_embd) + ulong(n0 + ln);
            float ov = sum_reg[i];
            if (p.write_q8 != 3) dst[oi] = ov;
            if (p.write_q8 >= 2) {
                dst_h[oi] = half(ov);
            }
        }
    }
}

kernel void mtl_nax_hc_up_collapse_w8a8_i8_64x128(
    device int8_t* W [[buffer(0)]],
    const device float* sw [[buffer(1)]],
    device int8_t* Xi8 [[buffer(2)]],
    const device float* sx [[buffer(3)]],
    const device int8_t* norm_i8 [[buffer(4)]],
    const device float* norm_sx [[buffer(5)]],
    device float* dst [[buffer(6)]],
    device half* dst_h [[buffer(7)]],
    constant NaxHcUpCollapseParams& p [[buffer(8)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    int n0 = int(tgid.x) * 128;
    int m0 = int(tgid.y) * 64;
    if (n0 >= p.n_embd || m0 >= p.b_cnt) return;
    int nb = min(64, p.b_cnt - m0);
    int n_tot = p.hc_mult * p.n_embd;
    int n_pad = ((n_tot + 127) & ~127);
    int b_pad = ((p.b_cnt + 127) & ~63);
    threadgroup float sm_sx[64];
    threadgroup float sm_nsx[64];
    threadgroup float sm_sw[128];
    threadgroup half sm_g[64 * 128];
    float inv_hc = 1.0f / float(p.hc_mult);
    if (tid < 64u) {
        sm_sx[tid] = (int(tid) < nb) ? sx[m0 + int(tid)] : 0.0f;
        sm_nsx[tid] = (int(tid) < nb) ? (norm_sx[m0 + int(tid)] * inv_hc) : 0.0f;
    }
    tensor<device int8_t, dextents<int, 2>, tensor_inline> tA(Xi8, dextents<int, 2>(p.low_rank, b_pad));
    tensor<device int8_t, dextents<int, 2>, tensor_inline> tB(W, dextents<int, 2>(p.low_rank, n_pad));
    constexpr auto desc = matmul2d_descriptor(64, 128, dynamic_extent, false, true, false, matmul2d_descriptor::mode::multiply);
    matmul2d<desc, execution_simdgroups<4>> op;
    auto acc = op.template get_destination_cooperative_tensor<nax_unqual_t<decltype(tA)>, nax_unqual_t<decltype(tB)>, int32_t>();
    auto sA = tA.slice(0, m0);
    float4 sum_reg[16];
    for (int ri = 0; ri < 16; ++ri) sum_reg[ri] = float4(0.0f);
    int c4 = int(tid & 31u);
    int r0 = int(tid >> 5);
    for (int hm = 0; hm < p.hc_mult; ++hm) {
        int wr0 = hm * p.n_embd + n0;
        sm_sw[tid] = sw[wr0 + int(tid)];
        threadgroup_barrier(mem_flags::mem_threadgroup);
        auto sB = tB.slice(0, wr0);
        op.run(sA, sB, acc);
        for (ushort i = 0; i < acc.get_capacity(); ++i) {
            if (!acc.is_valid_element(i)) continue;
            auto idx = acc.get_multidimensional_index(i);
            int ln = int(idx[0]);
            int lm = int(idx[1]);
            float v = float(acc[i]) * (sm_sx[lm] * sm_sw[ln]);
            sm_g[lm * 128 + ln] = half(1.0f / (1.0f + exp(-v)));
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (int ri = 0; ri < 16; ++ri) {
            int lm = r0 + ri * 4;
            if (lm < nb) {
                char4 n4 = reinterpret_cast<const device char4*>(norm_i8 + ulong(m0 + lm) * ulong(n_tot) + ulong(wr0))[c4];
                half4 g4 = reinterpret_cast<threadgroup half4*>(sm_g + lm * 128)[c4];
                sum_reg[ri] = fma(float4(n4) * sm_nsx[lm], float4(g4), sum_reg[ri]);
            }
        }
        if (hm + 1 < p.hc_mult) threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    for (int ri = 0; ri < 16; ++ri) {
        int lm = r0 + ri * 4;
        if (lm < nb) {
            ulong oi = ulong(m0 + lm) * ulong(p.n_embd) + ulong(n0);
            reinterpret_cast<device float4*>(dst + oi)[c4] = sum_reg[ri];
            if (p.write_q8 == 2) {
                reinterpret_cast<device half4*>(dst_h + oi)[c4] = half4(sum_reg[ri]);
            }
        }
    }
}

struct GdnMultiChunkDesc {
    int t0;
    int ct;
    int u_t0;
    int u_len;
};

struct GdnMultiUserDesc {
    uint64_t ssm_ptr;
    int t0;
    int len;
    int c0;
    int n_chunks;
};

struct NaxGdnMultiChunkParams {
    int n_k_heads;
    int n_v_heads;
    int total_chunks;
    int n_users;
    float eps;
    int pad;
};

kernel void mtl_nax_gdn_chunk32_prep_conv_multi(
    const device float* qkv_raw [[buffer(0)]],
    const device float* conv_w [[buffer(1)]],
    const device float* alpha [[buffer(2)]],
    const device float* beta [[buffer(3)]],
    const device float* ssm_a [[buffer(4)]],
    const device float* ssm_dt [[buffer(5)]],
    const device GdnMultiChunkDesc* chunks [[buffer(6)]],
    device half* W_buf [[buffer(7)]],
    device half* U_buf [[buffer(8)]],
    device half* Q_buf [[buffer(9)]],
    device half* K_buf [[buffer(10)]],
    device half* M_buf [[buffer(11)]],
    device float* decay_buf [[buffer(12)]],
    constant NaxGdnMultiChunkParams& p [[buffer(13)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    ushort lane [[thread_index_in_simdgroup]],
    ushort sg [[simdgroup_index_in_threadgroup]]
) {
    int c = int(tgid.x);
    int hv = int(tgid.y);
    if (c >= p.total_chunks || hv >= p.n_v_heads) return;
    GdnMultiChunkDesc cd = chunks[c];
    int nk = (p.n_k_heads < 0) ? -p.n_k_heads : p.n_k_heads;
    int hk = (p.n_k_heads < 0) ? (hv / (p.n_v_heads / nk)) : (hv % nk);
    int q_dim = nk * 128;
    int v_dim = p.n_v_heads * 128;
    int conv_dim = q_dim * 2 + v_dim;
    int t0 = cd.t0;
    int ct = cd.ct;
    int u_t0 = cd.u_t0;
    float q_scale = rsqrt(128.0f);
    float sa = ssm_a[hv];
    float dt_b = ssm_dt[hv];

    const device float4* cw4 = reinterpret_cast<const device float4*>(conv_w);
    int q_ch = hk * 128 + int(lane) * 4;
    int k_ch = q_dim + q_ch;
    int v_ch = q_dim * 2 + hv * 128 + int(lane) * 4;

    float4 qw0 = cw4[q_ch + 0], qw1 = cw4[q_ch + 1], qw2 = cw4[q_ch + 2], qw3 = cw4[q_ch + 3];
    float4 qtw0 = float4(qw0.x, qw1.x, qw2.x, qw3.x);
    float4 qtw1 = float4(qw0.y, qw1.y, qw2.y, qw3.y);
    float4 qtw2 = float4(qw0.z, qw1.z, qw2.z, qw3.z);
    float4 qtw3 = float4(qw0.w, qw1.w, qw2.w, qw3.w);

    float4 kw0 = cw4[k_ch + 0], kw1 = cw4[k_ch + 1], kw2 = cw4[k_ch + 2], kw3 = cw4[k_ch + 3];
    float4 ktw0 = float4(kw0.x, kw1.x, kw2.x, kw3.x);
    float4 ktw1 = float4(kw0.y, kw1.y, kw2.y, kw3.y);
    float4 ktw2 = float4(kw0.z, kw1.z, kw2.z, kw3.z);
    float4 ktw3 = float4(kw0.w, kw1.w, kw2.w, kw3.w);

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

    ulong cd_ul = ulong(conv_dim);
    for (int i = int(sg); i < 32; i += 4) {
        if (i < ct) {
            int gt = t0 + i;
            float4 qr0 = (gt - 3 >= u_t0) ? *reinterpret_cast<const device float4*>(qkv_raw + ulong(gt - 3) * cd_ul + ulong(q_ch)) : float4(0.0f);
            float4 qr1 = (gt - 2 >= u_t0) ? *reinterpret_cast<const device float4*>(qkv_raw + ulong(gt - 2) * cd_ul + ulong(q_ch)) : float4(0.0f);
            float4 qr2 = (gt - 1 >= u_t0) ? *reinterpret_cast<const device float4*>(qkv_raw + ulong(gt - 1) * cd_ul + ulong(q_ch)) : float4(0.0f);
            float4 qr3 = *reinterpret_cast<const device float4*>(qkv_raw + ulong(gt) * cd_ul + ulong(q_ch));
            float4 qa = fma(qr0, qtw0, fma(qr1, qtw1, fma(qr2, qtw2, qr3 * qtw3)));
            float4 qv = qa / (float4(1.0f) + exp(-qa));

            float4 kr0 = (gt - 3 >= u_t0) ? *reinterpret_cast<const device float4*>(qkv_raw + ulong(gt - 3) * cd_ul + ulong(k_ch)) : float4(0.0f);
            float4 kr1 = (gt - 2 >= u_t0) ? *reinterpret_cast<const device float4*>(qkv_raw + ulong(gt - 2) * cd_ul + ulong(k_ch)) : float4(0.0f);
            float4 kr2 = (gt - 1 >= u_t0) ? *reinterpret_cast<const device float4*>(qkv_raw + ulong(gt - 1) * cd_ul + ulong(k_ch)) : float4(0.0f);
            float4 kr3 = *reinterpret_cast<const device float4*>(qkv_raw + ulong(gt) * cd_ul + ulong(k_ch));
            float4 ka = fma(kr0, ktw0, fma(kr1, ktw1, fma(kr2, ktw2, kr3 * ktw3)));
            float4 kv = ka / (float4(1.0f) + exp(-ka));

            float qq = simd_sum(dot(qv, qv));
            float kk = simd_sum(dot(kv, kv));
            float inv_q = rsqrt(qq + p.eps) * q_scale;
            float inv_k = rsqrt(kk + p.eps);
            *reinterpret_cast<threadgroup half4*>(&sm_q[i * 128 + int(lane) * 4]) = half4(qv * inv_q);
            *reinterpret_cast<threadgroup half4*>(&sm_k[i * 128 + int(lane) * 4]) = half4(kv * inv_k);
            if (lane == 0u) {
                float a_in = alpha[ulong(gt) * ulong(p.n_v_heads) + ulong(hv)] + dt_b;
                float sp = (a_in > 20.0f) ? a_in : log(1.0f + exp(a_in));
                sm_g[i] = sa * sp;
                sm_beta[i] = 1.0f / (1.0f + exp(-beta[ulong(gt) * ulong(p.n_v_heads) + ulong(hv)]));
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
            decay_buf[ulong(hv) * ulong(p.total_chunks) + ulong(c)] = exp(G_end);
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
        sm_T[i * 32 + j] = 0.0f;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (lane < 8u) {
        int b0 = int(sg) * 8;
        int jc = int(lane);
        for (int r = 0; r < 8; ++r) {
            float tv = 0.0f;
            if (r == jc) tv = 1.0f;
            else if (r > jc) {
                float s = 0.0f;
                for (int m = jc; m < r; ++m) s = fma(sm_A[(b0 + r) * 32 + (b0 + m)], sm_T[(b0 + m) * 32 + (b0 + jc)], s);
                tv = -s;
            }
            sm_T[(b0 + r) * 32 + (b0 + jc)] = tv;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    {
        int blk = int(sg) >> 1;
        int sub = int(sg) & 1;
        int lr = int(lane >> 3);
        int lc = int(lane & 7u);
        int base = blk * 16;
        int row = base + 8 + sub * 4 + lr;
        int col = base + lc;
        float xv = 0.0f;
        for (int m = lc; m < 8; ++m) xv = fma(sm_A[row * 32 + (base + m)], sm_T[(base + m) * 32 + col], xv);
        sm_T[row * 32 + col] = xv;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float tv = 0.0f;
        int rlim = sub * 4 + lr;
        for (int m = 0; m <= rlim; ++m) tv = fma(sm_T[row * 32 + (base + 8 + m)], sm_T[(base + 8 + m) * 32 + col], tv);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        sm_T[row * 32 + col] = -tv;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    {
        int lc = int(lane & 15u);
        int rh = int(lane >> 4);
        int r0 = 16 + int(sg) * 4 + rh * 2;
        int r1 = r0 + 1;
        float x0 = 0.0f, x1 = 0.0f;
        for (int m = lc; m < 16; ++m) {
            float tm = sm_T[m * 32 + lc];
            x0 = fma(sm_A[r0 * 32 + m], tm, x0);
            x1 = fma(sm_A[r1 * 32 + m], tm, x1);
        }
        sm_T[r0 * 32 + lc] = x0;
        sm_T[r1 * 32 + lc] = x1;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float t0v = 0.0f, t1v = 0.0f;
        int l0 = r0 - 16, l1 = r1 - 16;
        for (int m = 0; m <= l0; ++m) t0v = fma(sm_T[r0 * 32 + (16 + m)], sm_T[(16 + m) * 32 + lc], t0v);
        for (int m = 0; m <= l1; ++m) t1v = fma(sm_T[r1 * 32 + (16 + m)], sm_T[(16 + m) * 32 + lc], t1v);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        sm_T[r0 * 32 + lc] = -t0v;
        sm_T[r1 * 32 + lc] = -t1v;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (int i = int(sg); i < 32; i += 4) {
        sm_Th[i * 32 + j] = half(sm_T[i * 32 + j]);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    auto acc_qk = op_kk.template get_destination_cooperative_tensor<nax_unqual_t<decltype(tQ)>, nax_unqual_t<decltype(tK)>, float>();
    op_kk.run(tQ, tK, acc_qk);
    acc_qk.store(tA);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    ulong ch_idx = ulong(hv) * ulong(p.total_chunks) + ulong(c);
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

    float4 vw0 = cw4[v_ch + 0], vw1 = cw4[v_ch + 1], vw2 = cw4[v_ch + 2], vw3 = cw4[v_ch + 3];
    float4 vtw0 = float4(vw0.x, vw1.x, vw2.x, vw3.x);
    float4 vtw1 = float4(vw0.y, vw1.y, vw2.y, vw3.y);
    float4 vtw2 = float4(vw0.z, vw1.z, vw2.z, vw3.z);
    float4 vtw3 = float4(vw0.w, vw1.w, vw2.w, vw3.w);
    for (int i = int(sg); i < 32; i += 4) {
        if (i < ct) {
            int gt = t0 + i;
            float4 vr0 = (gt - 3 >= u_t0) ? *reinterpret_cast<const device float4*>(qkv_raw + ulong(gt - 3) * cd_ul + ulong(v_ch)) : float4(0.0f);
            float4 vr1 = (gt - 2 >= u_t0) ? *reinterpret_cast<const device float4*>(qkv_raw + ulong(gt - 2) * cd_ul + ulong(v_ch)) : float4(0.0f);
            float4 vr2 = (gt - 1 >= u_t0) ? *reinterpret_cast<const device float4*>(qkv_raw + ulong(gt - 1) * cd_ul + ulong(v_ch)) : float4(0.0f);
            float4 vr3 = *reinterpret_cast<const device float4*>(qkv_raw + ulong(gt) * cd_ul + ulong(v_ch));
            float4 va = fma(vr0, vtw0, fma(vr1, vtw1, fma(vr2, vtw2, vr3 * vtw3)));
            float4 vv = va / (float4(1.0f) + exp(-va));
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

kernel void mtl_nax_gdn_chunk32_state_r32_multi(
    device half* W_buf [[buffer(0)]],
    const device half* U_buf [[buffer(1)]],
    device half* Q_buf [[buffer(2)]],
    device half* K_buf [[buffer(3)]],
    device half* M_buf [[buffer(4)]],
    const device float* decay_buf [[buffer(5)]],
    const device GdnMultiUserDesc* users [[buffer(6)]],
    device float* out [[buffer(7)]],
    constant NaxGdnMultiChunkParams& p [[buffer(8)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    ushort lane [[thread_index_in_simdgroup]],
    ushort sg [[simdgroup_index_in_threadgroup]]
) {
    int r_blk = int(tgid.x);
    int hv = int(tgid.y);
    int u = int(tgid.z);
    int row0 = r_blk * 32;
    bool state_f16 = (p.n_v_heads < 0);
    int nv = state_f16 ? -p.n_v_heads : p.n_v_heads;
    if (hv >= nv || row0 >= 128 || u >= p.n_users) return;
    GdnMultiUserDesc ud = users[u];

    threadgroup half sm_Sh[32 * 128];
    threadgroup half sm_Ut[32 * 32];
    threadgroup NaxGdnR32Shared sm_u;

    int col = int(tid & 127u);
    int r_half = int(tid >> 7);
    float s_reg[16];
    for (int r = 0; r < 16; ++r) {
        s_reg[r] = 0.0f;
        sm_Sh[(r_half * 16 + r) * 128 + col] = 0.0h;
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
    for (int lc = 0; lc < ud.n_chunks; ++lc) {
        int c = ud.c0 + lc;
        ulong ch_idx = ulong(hv) * ulong(p.total_chunks) + ulong(c);
        device half* Wc = W_buf + ch_idx * 4096ul;
        const device half* Uc = U_buf + ch_idx * 4096ul;
        device half* Qc = Q_buf + ch_idx * 4096ul;
        device half* Kc = K_buf + ch_idx * 4096ul;
        device half* Mc = M_buf + ch_idx * 1024ul;
        float dec = decay_buf[ch_idx];
        int t0 = ud.t0 + lc * 32;
        int ct = min(32, ud.len - lc * 32);

        *reinterpret_cast<threadgroup half4*>(&sm_u.a.uc[ut * 32 + uc4]) = *reinterpret_cast<const device half4*>(Uc + ut * 128 + row0 + uc4);

        if (lc == 0) {
            threadgroup_barrier(mem_flags::mem_threadgroup);
            for (int r = int(sg); r < 32; r += 8) {
                sm_Ut[r * 32 + tk] = sm_u.a.uc[tk * 32 + r];
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            tensor<device half, dextents<int, 2>, tensor_inline> dMc(Mc, dextents<int, 2>(32, 32));
            auto acc_um = op_um.template get_destination_cooperative_tensor<nax_unqual_t<decltype(tUt)>, nax_unqual_t<decltype(dMc)>, float>();
            op_um.run(tUt, dMc, acc_um);
            acc_um.store(tTmp2);
            threadgroup_barrier(mem_flags::mem_threadgroup);

            if (ut < ct) {
                float4 ov = float4(
                    sm_u.a.tmp2[(uc4 + 0) * 32 + ut],
                    sm_u.a.tmp2[(uc4 + 1) * 32 + ut],
                    sm_u.a.tmp2[(uc4 + 2) * 32 + ut],
                    sm_u.a.tmp2[(uc4 + 3) * 32 + ut]
                );
                ulong ob = (ulong(t0 + ut) * ulong(nv) + ulong(hv)) * 128ul + ulong(row0 + uc4);
                if (p.pad != 0) *reinterpret_cast<device half4*>(reinterpret_cast<device half*>(out) + ob) = half4(ov);
                else *reinterpret_cast<device float4*>(out + ob) = ov;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        } else {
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
                if (p.pad != 0) *reinterpret_cast<device half4*>(reinterpret_cast<device half*>(out) + ob) = half4(ov);
                else *reinterpret_cast<device float4*>(out + ob) = ov;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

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

    ulong h_off = ulong(hv) * 16384ul;
    if (state_f16) {
        device half* ssm_h = reinterpret_cast<device half*>(ud.ssm_ptr);
        for (int r = 0; r < 16; ++r) {
            int rr = r_half * 16 + r;
            ssm_h[h_off + ulong(row0 + rr) * 128ul + ulong(col)] = half(s_reg[r]);
        }
    } else {
        device float* ssm_f = reinterpret_cast<device float*>(ud.ssm_ptr);
        for (int r = 0; r < 16; ++r) {
            int rr = r_half * 16 + r;
            ssm_f[h_off + ulong(row0 + rr) * 128ul + ulong(col)] = s_reg[r];
        }
    }
}

struct MtlGdnSaveConvParams {
    uint64_t ptrs[256];
    uint16_t off[256];
    uint16_t len[256];
    int n_users;
    int conv_dim;
};

kernel void mtl_llm_gdn_save_conv_all256(
    const device float* qkv_raw [[buffer(0)]],
    constant MtlGdnSaveConvParams& p [[buffer(1)]],
    uint2 gid [[thread_position_in_grid]]
) {
    int c = int(gid.x);
    int u = int(gid.y);
    if (c >= p.conv_dim || u >= p.n_users) return;
    int l = int(p.len[u]);
    int o = int(p.off[u]);
    device float* cs = reinterpret_cast<device float*>(p.ptrs[u]);
    ulong cd = ulong(p.conv_dim);
    ulong cu = ulong(c);
    for (int tap = 0; tap < 3; ++tap) {
        int st = l - 3 + tap;
        cs[ulong(tap) * cd + cu] = (st >= 0) ? qkv_raw[ulong(o + st) * cd + cu] : 0.0f;
    }
}

kernel void mtl_llm_gdn_save_conv_all256_f16(
    const device half* qkv_raw [[buffer(0)]],
    constant MtlGdnSaveConvParams& p [[buffer(1)]],
    uint2 gid [[thread_position_in_grid]]
) {
    int c = int(gid.x);
    int u = int(gid.y);
    if (c >= p.conv_dim || u >= p.n_users) return;
    int l = int(p.len[u]);
    int o = int(p.off[u]);
    device float* cs = reinterpret_cast<device float*>(p.ptrs[u]);
    ulong cd = ulong(p.conv_dim);
    ulong cu = ulong(c);
    for (int tap = 0; tap < 3; ++tap) {
        int st = l - 3 + tap;
        cs[ulong(tap) * cd + cu] = (st >= 0) ? float(qkv_raw[ulong(o + st) * cd + cu]) : 0.0f;
    }
}

union NaxGdnTMat {
    float f[32 * 32];
    half h[32 * 32];
};

union NaxGdnR64Out {
    half h[32 * 64];
    float f[32 * 64];
};

kernel void mtl_nax_gdn_chunk32_state_r64_multi(
    device half* W_buf [[buffer(0)]],
    const device half* U_buf [[buffer(1)]],
    device half* Q_buf [[buffer(2)]],
    device half* K_buf [[buffer(3)]],
    device half* M_buf [[buffer(4)]],
    const device float* decay_buf [[buffer(5)]],
    const device GdnMultiUserDesc* users [[buffer(6)]],
    device float* out [[buffer(7)]],
    constant NaxGdnMultiChunkParams& p [[buffer(8)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    int r_blk = int(tgid.x);
    int hv = int(tgid.y);
    int u = int(tgid.z);
    int row0 = r_blk * 64;
    bool state_f16 = (p.n_v_heads < 0);
    int nv = state_f16 ? -p.n_v_heads : p.n_v_heads;
    if (hv >= nv || row0 >= 128 || u >= p.n_users) return;
    GdnMultiUserDesc ud = users[u];

    threadgroup half sm_Sh[64 * 128];
    threadgroup half sm_Ut[64 * 32];
    alignas(16) threadgroup NaxGdnR64Out sm_out;

    for (int i = int(tid); i < 64 * 16; i += 256) {
        reinterpret_cast<threadgroup uint4*>(sm_Sh)[i] = uint4(0u);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    tensor<threadgroup half, dextents<int, 2>, tensor_inline> tSh(sm_Sh, dextents<int, 2>(128, 64));
    tensor<threadgroup half, dextents<int, 2>, tensor_inline> tUt(sm_Ut, dextents<int, 2>(32, 64));
    tensor<device half, dextents<int, 2>, tensor_inline> dK0(K_buf, dextents<int, 2>(128, 32));

    constexpr auto desc_ws = matmul2d_descriptor(64, 32, 128, false, true, false, matmul2d_descriptor::mode::multiply);
    constexpr auto desc_um_m = matmul2d_descriptor(64, 32, 32, false, true, false, matmul2d_descriptor::mode::multiply);
    constexpr auto desc_um_a = matmul2d_descriptor(64, 32, 32, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    constexpr auto desc_su_a = matmul2d_descriptor(64, 128, 32, false, false, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc_ws, execution_simdgroups<8>> op_ws;
    matmul2d<desc_um_m, execution_simdgroups<8>> op_um_m;
    matmul2d<desc_um_a, execution_simdgroups<8>> op_um_a;
    matmul2d<desc_su_a, execution_simdgroups<8>> op_su_a;

    auto s_acc = op_su_a.template get_destination_cooperative_tensor<nax_unqual_t<decltype(tUt)>, nax_unqual_t<decltype(dK0)>, float>();
    for (ushort e = 0; e < s_acc.get_capacity(); ++e) {
        if (s_acc.is_valid_element(e)) s_acc[e] = 0.0f;
    }

    int ut = int(tid >> 3);
    int uc8 = int(tid & 7u) * 8;
    for (int lc = 0; lc < ud.n_chunks; ++lc) {
        int c = ud.c0 + lc;
        ulong ch_idx = ulong(hv) * ulong(p.total_chunks) + ulong(c);
        device half* Wc = W_buf + ch_idx * 4096ul;
        const device half* Uc = U_buf + ch_idx * 4096ul;
        device half* Qc = Q_buf + ch_idx * 4096ul;
        device half* Kc = K_buf + ch_idx * 4096ul;
        device half* Mc = M_buf + ch_idx * 1024ul;
        float dec = decay_buf[ch_idx];
        int t0 = ud.t0 + lc * 32;
        int ct = min(32, ud.len - lc * 32);

        half4 u0 = *reinterpret_cast<const device half4*>(Uc + ut * 128 + row0 + uc8);
        half4 u1 = *reinterpret_cast<const device half4*>(Uc + ut * 128 + row0 + uc8 + 4);
        sm_Ut[(uc8 + 0) * 32 + ut] = u0.x;
        sm_Ut[(uc8 + 1) * 32 + ut] = u0.y;
        sm_Ut[(uc8 + 2) * 32 + ut] = u0.z;
        sm_Ut[(uc8 + 3) * 32 + ut] = u0.w;
        sm_Ut[(uc8 + 4) * 32 + ut] = u1.x;
        sm_Ut[(uc8 + 5) * 32 + ut] = u1.y;
        sm_Ut[(uc8 + 6) * 32 + ut] = u1.z;
        sm_Ut[(uc8 + 7) * 32 + ut] = u1.w;

        if (lc == 0) {
            threadgroup_barrier(mem_flags::mem_threadgroup);
            tensor<device half, dextents<int, 2>, tensor_inline> dMc(Mc, dextents<int, 2>(32, 32));
            auto acc_sq = op_um_m.template get_destination_cooperative_tensor<nax_unqual_t<decltype(tUt)>, nax_unqual_t<decltype(dMc)>, float>();
            op_um_m.run(tUt, dMc, acc_sq);
            if (p.pad != 0) {
                for (ushort e = 0; e < acc_sq.get_capacity(); ++e) {
                    if (!acc_sq.is_valid_element(e)) continue;
                    auto idx = acc_sq.get_multidimensional_index(e);
                    sm_out.h[int(idx[0]) * 64 + int(idx[1])] = half(acc_sq[e]);
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                if (ut < ct) {
                    ulong ob = (ulong(t0 + ut) * ulong(nv) + ulong(hv)) * 128ul + ulong(row0 + uc8);
                    *reinterpret_cast<device uint4*>(reinterpret_cast<device half*>(out) + ob) =
                        *reinterpret_cast<threadgroup uint4*>(&sm_out.h[ut * 64 + uc8]);
                }
            } else {
                for (ushort e = 0; e < acc_sq.get_capacity(); ++e) {
                    if (!acc_sq.is_valid_element(e)) continue;
                    auto idx = acc_sq.get_multidimensional_index(e);
                    sm_out.f[int(idx[0]) * 64 + int(idx[1])] = acc_sq[e];
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                if (ut < ct) {
                    ulong ob = (ulong(t0 + ut) * ulong(nv) + ulong(hv)) * 128ul + ulong(row0 + uc8);
                    *reinterpret_cast<device float4*>(out + ob) = *reinterpret_cast<threadgroup float4*>(&sm_out.f[ut * 64 + uc8]);
                    *reinterpret_cast<device float4*>(out + ob + 4ul) = *reinterpret_cast<threadgroup float4*>(&sm_out.f[ut * 64 + uc8 + 4]);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        } else {
            tensor<device half, dextents<int, 2>, tensor_inline> dWc(Wc, dextents<int, 2>(128, 32));
            auto acc_ws = op_ws.template get_destination_cooperative_tensor<nax_unqual_t<decltype(tSh)>, nax_unqual_t<decltype(dWc)>, float>();
            op_ws.run(tSh, dWc, acc_ws);
            threadgroup_barrier(mem_flags::mem_threadgroup);
            for (ushort e = 0; e < acc_ws.get_capacity(); ++e) {
                if (!acc_ws.is_valid_element(e)) continue;
                auto idx = acc_ws.get_multidimensional_index(e);
                int ti = int(idx[0]);
                int ri = int(idx[1]);
                sm_Ut[ri * 32 + ti] = half(float(sm_Ut[ri * 32 + ti]) - acc_ws[e]);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            tensor<device half, dextents<int, 2>, tensor_inline> dQc(Qc, dextents<int, 2>(128, 32));
            tensor<device half, dextents<int, 2>, tensor_inline> dMc(Mc, dextents<int, 2>(32, 32));
            auto acc_sq = op_ws.template get_destination_cooperative_tensor<nax_unqual_t<decltype(tSh)>, nax_unqual_t<decltype(dQc)>, float>();
            op_ws.run(tSh, dQc, acc_sq);
            op_um_a.run(tUt, dMc, acc_sq);
            if (p.pad != 0) {
                for (ushort e = 0; e < acc_sq.get_capacity(); ++e) {
                    if (!acc_sq.is_valid_element(e)) continue;
                    auto idx = acc_sq.get_multidimensional_index(e);
                    sm_out.h[int(idx[0]) * 64 + int(idx[1])] = half(acc_sq[e]);
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                if (ut < ct) {
                    ulong ob = (ulong(t0 + ut) * ulong(nv) + ulong(hv)) * 128ul + ulong(row0 + uc8);
                    *reinterpret_cast<device uint4*>(reinterpret_cast<device half*>(out) + ob) =
                        *reinterpret_cast<threadgroup uint4*>(&sm_out.h[ut * 64 + uc8]);
                }
            } else {
                for (ushort e = 0; e < acc_sq.get_capacity(); ++e) {
                    if (!acc_sq.is_valid_element(e)) continue;
                    auto idx = acc_sq.get_multidimensional_index(e);
                    sm_out.f[int(idx[0]) * 64 + int(idx[1])] = acc_sq[e];
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                if (ut < ct) {
                    ulong ob = (ulong(t0 + ut) * ulong(nv) + ulong(hv)) * 128ul + ulong(row0 + uc8);
                    *reinterpret_cast<device float4*>(out + ob) = *reinterpret_cast<threadgroup float4*>(&sm_out.f[ut * 64 + uc8]);
                    *reinterpret_cast<device float4*>(out + ob + 4ul) = *reinterpret_cast<threadgroup float4*>(&sm_out.f[ut * 64 + uc8 + 4]);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        for (ushort e = 0; e < s_acc.get_capacity(); ++e) {
            if (s_acc.is_valid_element(e)) s_acc[e] *= dec;
        }
        tensor<device half, dextents<int, 2>, tensor_inline> dKc(Kc, dextents<int, 2>(128, 32));
        op_su_a.run(tUt, dKc, s_acc);
        for (ushort e = 0; e < s_acc.get_capacity(); ++e) {
            if (!s_acc.is_valid_element(e)) continue;
            auto idx = s_acc.get_multidimensional_index(e);
            sm_Sh[int(idx[1]) * 128 + int(idx[0])] = half(s_acc[e]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    ulong h_off = ulong(hv) * 16384ul;
    if (state_f16) {
        device half* ssm_h = reinterpret_cast<device half*>(ud.ssm_ptr);
        for (ushort e = 0; e < s_acc.get_capacity(); ++e) {
            if (!s_acc.is_valid_element(e)) continue;
            auto idx = s_acc.get_multidimensional_index(e);
            ssm_h[h_off + ulong(row0 + int(idx[1])) * 128ul + ulong(int(idx[0]))] = half(s_acc[e]);
        }
    } else {
        device float* ssm_f = reinterpret_cast<device float*>(ud.ssm_ptr);
        for (ushort e = 0; e < s_acc.get_capacity(); ++e) {
            if (!s_acc.is_valid_element(e)) continue;
            auto idx = s_acc.get_multidimensional_index(e);
            ssm_f[h_off + ulong(row0 + int(idx[1])) * 128ul + ulong(int(idx[0]))] = s_acc[e];
        }
    }
}

kernel void mtl_nax_gdn_chunk32_prep_conv_multi_f16(
    const device half* qkv_raw [[buffer(0)]],
    const device float* conv_w [[buffer(1)]],
    const device float* alpha [[buffer(2)]],
    const device float* beta [[buffer(3)]],
    const device float* ssm_a [[buffer(4)]],
    const device float* ssm_dt [[buffer(5)]],
    const device GdnMultiChunkDesc* chunks [[buffer(6)]],
    device half* W_buf [[buffer(7)]],
    device half* U_buf [[buffer(8)]],
    device half* Q_buf [[buffer(9)]],
    device half* K_buf [[buffer(10)]],
    device half* M_buf [[buffer(11)]],
    device float* decay_buf [[buffer(12)]],
    constant NaxGdnMultiChunkParams& p [[buffer(13)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    ushort lane [[thread_index_in_simdgroup]],
    ushort sg [[simdgroup_index_in_threadgroup]]
) {
    int c = int(tgid.x);
    int hv = int(tgid.y);
    if (c >= p.total_chunks || hv >= p.n_v_heads) return;
    GdnMultiChunkDesc cd = chunks[c];
    int nk = (p.n_k_heads < 0) ? -p.n_k_heads : p.n_k_heads;
    int hk = (p.n_k_heads < 0) ? (hv / (p.n_v_heads / nk)) : (hv % nk);
    int q_dim = nk * 128;
    int v_dim = p.n_v_heads * 128;
    int conv_dim = q_dim * 2 + v_dim;
    int t0 = cd.t0;
    int ct = cd.ct;
    int u_t0 = cd.u_t0;
    float q_scale = rsqrt(128.0f);
    float sa = ssm_a[hv];
    float dt_b = ssm_dt[hv];

    const device float4* cw4 = reinterpret_cast<const device float4*>(conv_w);
    int q_ch = hk * 128 + int(lane) * 4;
    int k_ch = q_dim + q_ch;
    int v_ch = q_dim * 2 + hv * 128 + int(lane) * 4;

    float4 qw0 = cw4[q_ch + 0], qw1 = cw4[q_ch + 1], qw2 = cw4[q_ch + 2], qw3 = cw4[q_ch + 3];
    float4 qtw0 = float4(qw0.x, qw1.x, qw2.x, qw3.x);
    float4 qtw1 = float4(qw0.y, qw1.y, qw2.y, qw3.y);
    float4 qtw2 = float4(qw0.z, qw1.z, qw2.z, qw3.z);
    float4 qtw3 = float4(qw0.w, qw1.w, qw2.w, qw3.w);

    float4 kw0 = cw4[k_ch + 0], kw1 = cw4[k_ch + 1], kw2 = cw4[k_ch + 2], kw3 = cw4[k_ch + 3];
    float4 ktw0 = float4(kw0.x, kw1.x, kw2.x, kw3.x);
    float4 ktw1 = float4(kw0.y, kw1.y, kw2.y, kw3.y);
    float4 ktw2 = float4(kw0.z, kw1.z, kw2.z, kw3.z);
    float4 ktw3 = float4(kw0.w, kw1.w, kw2.w, kw3.w);

    alignas(16) threadgroup union {
        struct {
            half k[32 * 128];
            half q[32 * 128];
        } h;
        float f[32 * 128];
    } sm_kq;
    threadgroup float sm_A[32 * 32];
    threadgroup NaxGdnTMat sm_T;
    threadgroup float sm_g[32];
    threadgroup float sm_G[32];
    threadgroup float sm_beta[32];
    threadgroup float sm_eg[32];
    threadgroup float sm_inv_eg[32];
    threadgroup float sm_beg[32];
    threadgroup float sm_eg_k[32];
    threadgroup int sm_fast_exp;
    threadgroup half* sm_k = sm_kq.h.k;
    threadgroup half* sm_q = sm_kq.h.q;

    ulong cd_ul = ulong(conv_dim);
    int i0 = int(sg) * 8;
    int gt0 = t0 + i0;
    float4 qr0 = (i0 < ct && gt0 - 3 >= u_t0) ? float4(*reinterpret_cast<const device half4*>(qkv_raw + ulong(gt0 - 3) * cd_ul + ulong(q_ch))) : float4(0.0f);
    float4 qr1 = (i0 < ct && gt0 - 2 >= u_t0) ? float4(*reinterpret_cast<const device half4*>(qkv_raw + ulong(gt0 - 2) * cd_ul + ulong(q_ch))) : float4(0.0f);
    float4 qr2 = (i0 < ct && gt0 - 1 >= u_t0) ? float4(*reinterpret_cast<const device half4*>(qkv_raw + ulong(gt0 - 1) * cd_ul + ulong(q_ch))) : float4(0.0f);
    float4 kr0 = (i0 < ct && gt0 - 3 >= u_t0) ? float4(*reinterpret_cast<const device half4*>(qkv_raw + ulong(gt0 - 3) * cd_ul + ulong(k_ch))) : float4(0.0f);
    float4 kr1 = (i0 < ct && gt0 - 2 >= u_t0) ? float4(*reinterpret_cast<const device half4*>(qkv_raw + ulong(gt0 - 2) * cd_ul + ulong(k_ch))) : float4(0.0f);
    float4 kr2 = (i0 < ct && gt0 - 1 >= u_t0) ? float4(*reinterpret_cast<const device half4*>(qkv_raw + ulong(gt0 - 1) * cd_ul + ulong(k_ch))) : float4(0.0f);
    for (int k = 0; k < 8; ++k) {
        int i = i0 + k;
        if (i < ct) {
            int gt = t0 + i;
            float4 qr3 = float4(*reinterpret_cast<const device half4*>(qkv_raw + ulong(gt) * cd_ul + ulong(q_ch)));
            float4 qa = fma(qr0, qtw0, fma(qr1, qtw1, fma(qr2, qtw2, qr3 * qtw3)));
            float4 qv = qa / (float4(1.0f) + exp(-qa));
            qr0 = qr1; qr1 = qr2; qr2 = qr3;

            float4 kr3 = float4(*reinterpret_cast<const device half4*>(qkv_raw + ulong(gt) * cd_ul + ulong(k_ch)));
            float4 ka = fma(kr0, ktw0, fma(kr1, ktw1, fma(kr2, ktw2, kr3 * ktw3)));
            float4 kv = ka / (float4(1.0f) + exp(-ka));
            kr0 = kr1; kr1 = kr2; kr2 = kr3;

            float qq = simd_sum(dot(qv, qv));
            float kk = simd_sum(dot(kv, kv));
            float inv_q = rsqrt(qq + p.eps) * q_scale;
            float inv_k = rsqrt(kk + p.eps);
            *reinterpret_cast<threadgroup half4*>(&sm_q[i * 128 + int(lane) * 4]) = half4(qv * inv_q);
            *reinterpret_cast<threadgroup half4*>(&sm_k[i * 128 + int(lane) * 4]) = half4(kv * inv_k);
            if (lane == 0u) {
                float a_in = alpha[ulong(gt) * ulong(p.n_v_heads) + ulong(hv)] + dt_b;
                float sp = (a_in > 20.0f) ? a_in : log(1.0f + exp(a_in));
                sm_g[i] = sa * sp;
                sm_beta[i] = 1.0f / (1.0f + exp(-beta[ulong(gt) * ulong(p.n_v_heads) + ulong(hv)]));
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
            decay_buf[ulong(hv) * ulong(p.total_chunks) + ulong(c)] = exp(G_end);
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
    tensor<threadgroup half, dextents<int, 2>, tensor_inline> tTh(sm_T.h, dextents<int, 2>(32, 32));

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
        sm_T.f[i * 32 + j] = 0.0f;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (lane < 8u) {
        int b0 = int(sg) * 8;
        int jc = int(lane);
        for (int r = 0; r < 8; ++r) {
            float tv = 0.0f;
            if (r == jc) tv = 1.0f;
            else if (r > jc) {
                float s = 0.0f;
                for (int m = jc; m < r; ++m) s = fma(sm_A[(b0 + r) * 32 + (b0 + m)], sm_T.f[(b0 + m) * 32 + (b0 + jc)], s);
                tv = -s;
            }
            sm_T.f[(b0 + r) * 32 + (b0 + jc)] = tv;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    {
        int blk = int(sg) >> 1;
        int sub = int(sg) & 1;
        int lr = int(lane >> 3);
        int lc = int(lane & 7u);
        int base = blk * 16;
        int row = base + 8 + sub * 4 + lr;
        int col = base + lc;
        float xv = 0.0f;
        for (int m = lc; m < 8; ++m) xv = fma(sm_A[row * 32 + (base + m)], sm_T.f[(base + m) * 32 + col], xv);
        sm_T.f[row * 32 + col] = xv;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float tv = 0.0f;
        int rlim = sub * 4 + lr;
        for (int m = 0; m <= rlim; ++m) tv = fma(sm_T.f[row * 32 + (base + 8 + m)], sm_T.f[(base + 8 + m) * 32 + col], tv);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        sm_T.f[row * 32 + col] = -tv;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    {
        int lc = int(lane & 15u);
        int rh = int(lane >> 4);
        int r0 = 16 + int(sg) * 4 + rh * 2;
        int r1 = r0 + 1;
        float x0 = 0.0f, x1 = 0.0f;
        for (int m = lc; m < 16; ++m) {
            float tm = sm_T.f[m * 32 + lc];
            x0 = fma(sm_A[r0 * 32 + m], tm, x0);
            x1 = fma(sm_A[r1 * 32 + m], tm, x1);
        }
        sm_T.f[r0 * 32 + lc] = x0;
        sm_T.f[r1 * 32 + lc] = x1;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float t0v = 0.0f, t1v = 0.0f;
        int l0 = r0 - 16, l1 = r1 - 16;
        for (int m = 0; m <= l0; ++m) t0v = fma(sm_T.f[r0 * 32 + (16 + m)], sm_T.f[(16 + m) * 32 + lc], t0v);
        for (int m = 0; m <= l1; ++m) t1v = fma(sm_T.f[r1 * 32 + (16 + m)], sm_T.f[(16 + m) * 32 + lc], t1v);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        sm_T.f[r0 * 32 + lc] = -t0v;
        sm_T.f[r1 * 32 + lc] = -t1v;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    half th_reg[8];
    for (int k = 0; k < 8; ++k) th_reg[k] = half(sm_T.f[(int(sg) + k * 4) * 32 + j]);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (int k = 0; k < 8; ++k) sm_T.h[(int(sg) + k * 4) * 32 + j] = th_reg[k];
    threadgroup_barrier(mem_flags::mem_threadgroup);

    auto acc_qk = op_kk.template get_destination_cooperative_tensor<nax_unqual_t<decltype(tQ)>, nax_unqual_t<decltype(tK)>, float>();
    op_kk.run(tQ, tK, acc_qk);
    acc_qk.store(tA);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    ulong ch_idx = ulong(hv) * ulong(p.total_chunks) + ulong(c);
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
    {
        auto acc_w = op_tw.template get_destination_cooperative_tensor<nax_unqual_t<decltype(tTh)>, nax_unqual_t<decltype(tK)>, float>();
        op_tw.run(tTh, tK, acc_w);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (ushort e = 0; e < acc_w.get_capacity(); ++e) {
            if (!acc_w.is_valid_element(e)) continue;
            auto idx = acc_w.get_multidimensional_index(e);
            sm_k[int(idx[1]) * 128 + int(idx[0])] = half(acc_w[e]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (int i = int(sg); i < 32; i += 4) {
            *reinterpret_cast<device half4*>(W_out + i * 128 + int(lane) * 4) = *reinterpret_cast<threadgroup half4*>(&sm_k[i * 128 + int(lane) * 4]);
        }
    }

    float4 vw0 = cw4[v_ch + 0], vw1 = cw4[v_ch + 1], vw2 = cw4[v_ch + 2], vw3 = cw4[v_ch + 3];
    float4 vtw0 = float4(vw0.x, vw1.x, vw2.x, vw3.x);
    float4 vtw1 = float4(vw0.y, vw1.y, vw2.y, vw3.y);
    float4 vtw2 = float4(vw0.z, vw1.z, vw2.z, vw3.z);
    float4 vtw3 = float4(vw0.w, vw1.w, vw2.w, vw3.w);
    float4 vr0 = (i0 < ct && gt0 - 3 >= u_t0) ? float4(*reinterpret_cast<const device half4*>(qkv_raw + ulong(gt0 - 3) * cd_ul + ulong(v_ch))) : float4(0.0f);
    float4 vr1 = (i0 < ct && gt0 - 2 >= u_t0) ? float4(*reinterpret_cast<const device half4*>(qkv_raw + ulong(gt0 - 2) * cd_ul + ulong(v_ch))) : float4(0.0f);
    float4 vr2 = (i0 < ct && gt0 - 1 >= u_t0) ? float4(*reinterpret_cast<const device half4*>(qkv_raw + ulong(gt0 - 1) * cd_ul + ulong(v_ch))) : float4(0.0f);
    for (int k = 0; k < 8; ++k) {
        int i = i0 + k;
        if (i < ct) {
            int gt = t0 + i;
            float4 vr3 = float4(*reinterpret_cast<const device half4*>(qkv_raw + ulong(gt) * cd_ul + ulong(v_ch)));
            float4 va = fma(vr0, vtw0, fma(vr1, vtw1, fma(vr2, vtw2, vr3 * vtw3)));
            float4 vv = va / (float4(1.0f) + exp(-va));
            vr0 = vr1; vr1 = vr2; vr2 = vr3;
            *reinterpret_cast<threadgroup half4*>(&sm_q[i * 128 + int(lane) * 4]) = half4(vv * sm_beta[i]);
        } else {
            *reinterpret_cast<threadgroup half4*>(&sm_q[i * 128 + int(lane) * 4]) = half4(0.0h);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    auto acc_u = op_tw.template get_destination_cooperative_tensor<nax_unqual_t<decltype(tTh)>, nax_unqual_t<decltype(tQ)>, float>();
    op_tw.run(tTh, tQ, acc_u);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (ushort e = 0; e < acc_u.get_capacity(); ++e) {
        if (!acc_u.is_valid_element(e)) continue;
        auto idx = acc_u.get_multidimensional_index(e);
        sm_q[int(idx[1]) * 128 + int(idx[0])] = half(acc_u[e]);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (int i = int(sg); i < 32; i += 4) {
        *reinterpret_cast<device half4*>(U_out + i * 128 + int(lane) * 4) = *reinterpret_cast<threadgroup half4*>(&sm_q[i * 128 + int(lane) * 4]);
    }
}

struct NaxGdnVerifyParams {
    int n_k_heads;
    int n_v_heads;
    int b_cnt;
    int n_chunks;
    float eps;
    int write_state;
    int init_zero;
};

kernel void mtl_nax_gdn_chunk32_state_r32_verify(
    device half* W_buf [[buffer(0)]],
    const device half* U_buf [[buffer(1)]],
    device half* Q_buf [[buffer(2)]],
    device half* K_buf [[buffer(3)]],
    device half* M_buf [[buffer(4)]],
    const device float* decay_buf [[buffer(5)]],
    device float* ssm_state [[buffer(6)]],
    device float* out [[buffer(7)]],
    constant NaxGdnVerifyParams& p [[buffer(8)]],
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
    if (p.init_zero != 0) {
        for (int r = 0; r < 16; ++r) {
            int rr = r_half * 16 + r;
            s_reg[r] = 0.0f;
            sm_Sh[rr * 128 + col] = 0.0h;
        }
    } else if (state_f16) {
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
        if (c + 1 < p.n_chunks || p.write_state != 0) {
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
    }

    if (p.write_state != 0) {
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
}

struct NaxGdnDprevParams {
    int n_k_heads;
    int n_v_heads;
    int max_chunks;
    float eps;
};

kernel void mtl_nax_gdn_chunk32_prep_dprev(
    const device float* prev_qkv_conv [[buffer(0)]],
    const device float* prev_alpha [[buffer(1)]],
    const device float* prev_beta [[buffer(2)]],
    const device int* d_prev_offs [[buffer(3)]],
    const device int* d_prev_accs [[buffer(4)]],
    const device float* ssm_a [[buffer(5)]],
    const device float* ssm_dt [[buffer(6)]],
    device half* W_buf [[buffer(7)]],
    device half* U_buf [[buffer(8)]],
    device half* K_buf [[buffer(9)]],
    device float* decay_buf [[buffer(10)]],
    constant NaxGdnDprevParams& p [[buffer(11)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    ushort lane [[thread_index_in_simdgroup]],
    ushort sg [[simdgroup_index_in_threadgroup]]
) {
    int p_acc = d_prev_accs[0];
    int c = int(tgid.x);
    int hv = int(tgid.y);
    if (p_acc < 24 || c >= p.max_chunks || hv >= p.n_v_heads) return;
    int t_local = c * 32;
    if (t_local >= p_acc) return;
    int ct = min(32, p_acc - t_local);
    int p_off = d_prev_offs[0];
    int t0 = p_off + t_local;
    int nk = (p.n_k_heads < 0) ? -p.n_k_heads : p.n_k_heads;
    int hk = (p.n_k_heads < 0) ? (hv / (p.n_v_heads / nk)) : (hv % nk);
    int q_dim = nk * 128;
    int v_dim = p.n_v_heads * 128;
    int conv_dim = q_dim * 2 + v_dim;
    float sa = ssm_a[hv];
    float dt_b = ssm_dt[hv];

    threadgroup half sm_k[32 * 128];
    threadgroup half sm_v[32 * 128];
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
            const device float* qt = prev_qkv_conv + ulong(t0 + i) * ulong(conv_dim);
            float4 kv = reinterpret_cast<const device float4*>(qt + ulong(q_dim) + ulong(hk) * 128ul)[lane];
            float kk = simd_sum(dot(kv, kv));
            float inv_k = rsqrt(kk + p.eps);
            *reinterpret_cast<threadgroup half4*>(&sm_k[i * 128 + int(lane) * 4]) = half4(kv * inv_k);
            if (lane == 0u) {
                float a_in = prev_alpha[ulong(t0 + i) * ulong(p.n_v_heads) + ulong(hv)] + dt_b;
                float sp = (a_in > 20.0f) ? a_in : log(1.0f + exp(a_in));
                sm_g[i] = sa * sp;
                sm_beta[i] = 1.0f / (1.0f + exp(-prev_beta[ulong(t0 + i) * ulong(p.n_v_heads) + ulong(hv)]));
            }
        } else {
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
            decay_buf[ulong(hv) * ulong(p.max_chunks) + ulong(c)] = exp(G_end);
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
    tensor<threadgroup half, dextents<int, 2>, tensor_inline> tV(sm_v, dextents<int, 2>(128, 32));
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
        sm_T[i * 32 + j] = 0.0f;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (lane < 8u) {
        int b0 = int(sg) * 8;
        int jc = int(lane);
        for (int r = 0; r < 8; ++r) {
            float tv = 0.0f;
            if (r == jc) tv = 1.0f;
            else if (r > jc) {
                float s = 0.0f;
                for (int m = jc; m < r; ++m) s = fma(sm_A[(b0 + r) * 32 + (b0 + m)], sm_T[(b0 + m) * 32 + (b0 + jc)], s);
                tv = -s;
            }
            sm_T[(b0 + r) * 32 + (b0 + jc)] = tv;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    {
        int blk = int(sg) >> 1;
        int sub = int(sg) & 1;
        int lr = int(lane >> 3);
        int lc = int(lane & 7u);
        int base = blk * 16;
        int row = base + 8 + sub * 4 + lr;
        int col = base + lc;
        float xv = 0.0f;
        for (int m = lc; m < 8; ++m) xv = fma(sm_A[row * 32 + (base + m)], sm_T[(base + m) * 32 + col], xv);
        sm_T[row * 32 + col] = xv;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float tv = 0.0f;
        int rlim = sub * 4 + lr;
        for (int m = 0; m <= rlim; ++m) tv = fma(sm_T[row * 32 + (base + 8 + m)], sm_T[(base + 8 + m) * 32 + col], tv);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        sm_T[row * 32 + col] = -tv;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    {
        int lc = int(lane & 15u);
        int rh = int(lane >> 4);
        int r0 = 16 + int(sg) * 4 + rh * 2;
        int r1 = r0 + 1;
        float x0 = 0.0f, x1 = 0.0f;
        for (int m = lc; m < 16; ++m) {
            float tm = sm_T[m * 32 + lc];
            x0 = fma(sm_A[r0 * 32 + m], tm, x0);
            x1 = fma(sm_A[r1 * 32 + m], tm, x1);
        }
        sm_T[r0 * 32 + lc] = x0;
        sm_T[r1 * 32 + lc] = x1;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float t0v = 0.0f, t1v = 0.0f;
        int l0 = r0 - 16, l1 = r1 - 16;
        for (int m = 0; m <= l0; ++m) t0v = fma(sm_T[r0 * 32 + (16 + m)], sm_T[(16 + m) * 32 + lc], t0v);
        for (int m = 0; m <= l1; ++m) t1v = fma(sm_T[r1 * 32 + (16 + m)], sm_T[(16 + m) * 32 + lc], t1v);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        sm_T[r0 * 32 + lc] = -t0v;
        sm_T[r1 * 32 + lc] = -t1v;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (int i = int(sg); i < 32; i += 4) {
        sm_Th[i * 32 + j] = half(sm_T[i * 32 + j]);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    ulong ch_idx = ulong(hv) * ulong(p.max_chunks) + ulong(c);
    device half* W_out = W_buf + ch_idx * 4096ul;
    device half* U_out = U_buf + ch_idx * 4096ul;
    device half* K_out = K_buf + ch_idx * 4096ul;

    for (int i = int(sg); i < 32; i += 4) {
        half4 k4 = *reinterpret_cast<threadgroup half4*>(&sm_k[i * 128 + int(lane) * 4]);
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
            const device float* vh = prev_qkv_conv + ulong(t0 + i) * ulong(conv_dim) + ulong(q_dim * 2) + ulong(hv) * 128ul;
            float4 vv = reinterpret_cast<const device float4*>(vh)[lane];
            *reinterpret_cast<threadgroup half4*>(&sm_v[i * 128 + int(lane) * 4]) = half4(vv * sm_beta[i]);
        } else {
            *reinterpret_cast<threadgroup half4*>(&sm_v[i * 128 + int(lane) * 4]) = half4(0.0h);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    auto acc_u = op_tw.template get_destination_cooperative_tensor<nax_unqual_t<decltype(tTh)>, nax_unqual_t<decltype(tV)>, float>();
    op_tw.run(tTh, tV, acc_u);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (ushort e = 0; e < acc_w.get_capacity(); ++e) {
        if (!acc_w.is_valid_element(e)) continue;
        auto idx = acc_w.get_multidimensional_index(e);
        sm_k[int(idx[1]) * 128 + int(idx[0])] = half(acc_w[e]);
        sm_v[int(idx[1]) * 128 + int(idx[0])] = half(acc_u[e]);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (int i = int(sg); i < 32; i += 4) {
        *reinterpret_cast<device half4*>(W_out + i * 128 + int(lane) * 4) = *reinterpret_cast<threadgroup half4*>(&sm_k[i * 128 + int(lane) * 4]);
        *reinterpret_cast<device half4*>(U_out + i * 128 + int(lane) * 4) = *reinterpret_cast<threadgroup half4*>(&sm_v[i * 128 + int(lane) * 4]);
    }
}

kernel void mtl_nax_gdn_chunk32_commit_dprev_r32(
    device half* W_buf [[buffer(0)]],
    const device half* U_buf [[buffer(1)]],
    device half* K_buf [[buffer(2)]],
    const device float* decay_buf [[buffer(3)]],
    const device float* prev_qkv_conv [[buffer(4)]],
    const device float* prev_alpha [[buffer(5)]],
    const device float* prev_beta [[buffer(6)]],
    const device int* d_prev_offs [[buffer(7)]],
    const device int* d_prev_accs [[buffer(8)]],
    const device float* ssm_a [[buffer(9)]],
    const device float* ssm_dt [[buffer(10)]],
    device float* ssm_state [[buffer(11)]],
    constant NaxGdnDprevParams& p [[buffer(12)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    ushort lane [[thread_index_in_simdgroup]],
    ushort sg [[simdgroup_index_in_threadgroup]]
) {
    int p_acc = d_prev_accs[0];
    if (p_acc <= 0) return;
    int r_blk = int(tgid.x);
    int hv = int(tgid.y);
    int row0 = r_blk * 32;
    bool state_f16 = (p.n_v_heads < 0);
    int nv = state_f16 ? -p.n_v_heads : p.n_v_heads;
    if (hv >= nv || row0 >= 128) return;
    ulong h_off = ulong(hv) * 16384ul;

    if (p_acc < 24) {
        int nk = (p.n_k_heads < 0) ? -p.n_k_heads : p.n_k_heads;
        int hk = (p.n_k_heads < 0) ? (hv / (nv / nk)) : (hv % nk);
        int q_dim = nk * 128;
        int v_dim = nv * 128;
        int conv_dim = q_dim * 2 + v_dim;
        int p_off = d_prev_offs[0];
        const device float* pqkv = prev_qkv_conv + ulong(p_off) * ulong(conv_dim);
        const device float* pa_u = prev_alpha + ulong(p_off) * ulong(nv);
        const device float* pb_u = prev_beta + ulong(p_off) * ulong(nv);
        float sa = ssm_a[hv];
        float dt_b = ssm_dt[hv];
        int my_row = row0 + int(sg) * 4;
        float4 sr0, sr1, sr2, sr3;
        if (state_f16) {
            const device half* sh = reinterpret_cast<const device half*>(ssm_state);
            sr0 = float4(reinterpret_cast<const device half4*>(sh + h_off + ulong(my_row + 0) * 128ul)[lane]);
            sr1 = float4(reinterpret_cast<const device half4*>(sh + h_off + ulong(my_row + 1) * 128ul)[lane]);
            sr2 = float4(reinterpret_cast<const device half4*>(sh + h_off + ulong(my_row + 2) * 128ul)[lane]);
            sr3 = float4(reinterpret_cast<const device half4*>(sh + h_off + ulong(my_row + 3) * 128ul)[lane]);
        } else {
            sr0 = reinterpret_cast<const device float4*>(ssm_state + h_off + ulong(my_row + 0) * 128ul)[lane];
            sr1 = reinterpret_cast<const device float4*>(ssm_state + h_off + ulong(my_row + 1) * 128ul)[lane];
            sr2 = reinterpret_cast<const device float4*>(ssm_state + h_off + ulong(my_row + 2) * 128ul)[lane];
            sr3 = reinterpret_cast<const device float4*>(ssm_state + h_off + ulong(my_row + 3) * 128ul)[lane];
        }
        for (int t = 0; t < p_acc; ++t) {
            const device float* qt = pqkv + ulong(t) * ulong(conv_dim);
            float4 kv = reinterpret_cast<const device float4*>(qt + ulong(q_dim) + ulong(hk) * 128ul)[lane];
            kv *= rsqrt(simd_sum(dot(kv, kv)) + p.eps);
            float a_in = pa_u[ulong(t) * ulong(nv) + ulong(hv)] + dt_b;
            float sp = (a_in > 20.0f) ? a_in : log(1.0f + exp(a_in));
            float decay = exp(sa * sp);
            float bv = 1.0f / (1.0f + exp(-pb_u[ulong(t) * ulong(nv) + ulong(hv)]));
            float4 vh = *reinterpret_cast<const device float4*>(qt + ulong(q_dim * 2) + ulong(hv) * 128ul + ulong(my_row));
            sr0 *= decay; sr0 = fma(kv, float4((vh.x - simd_sum(dot(sr0, kv))) * bv), sr0);
            sr1 *= decay; sr1 = fma(kv, float4((vh.y - simd_sum(dot(sr1, kv))) * bv), sr1);
            sr2 *= decay; sr2 = fma(kv, float4((vh.z - simd_sum(dot(sr2, kv))) * bv), sr2);
            sr3 *= decay; sr3 = fma(kv, float4((vh.w - simd_sum(dot(sr3, kv))) * bv), sr3);
        }
        if (state_f16) {
            device half* sh = reinterpret_cast<device half*>(ssm_state);
            reinterpret_cast<device half4*>(sh + h_off + ulong(my_row + 0) * 128ul)[lane] = half4(sr0);
            reinterpret_cast<device half4*>(sh + h_off + ulong(my_row + 1) * 128ul)[lane] = half4(sr1);
            reinterpret_cast<device half4*>(sh + h_off + ulong(my_row + 2) * 128ul)[lane] = half4(sr2);
            reinterpret_cast<device half4*>(sh + h_off + ulong(my_row + 3) * 128ul)[lane] = half4(sr3);
        } else {
            reinterpret_cast<device float4*>(ssm_state + h_off + ulong(my_row + 0) * 128ul)[lane] = sr0;
            reinterpret_cast<device float4*>(ssm_state + h_off + ulong(my_row + 1) * 128ul)[lane] = sr1;
            reinterpret_cast<device float4*>(ssm_state + h_off + ulong(my_row + 2) * 128ul)[lane] = sr2;
            reinterpret_cast<device float4*>(ssm_state + h_off + ulong(my_row + 3) * 128ul)[lane] = sr3;
        }
        return;
    }

    int n_chunks = min(p.max_chunks, (p_acc + 31) >> 5);
    threadgroup half sm_Sh[32 * 128];
    threadgroup half sm_Ut[32 * 32];
    threadgroup NaxGdnR32Shared sm_u;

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
    tensor<threadgroup float, dextents<int, 2>, tensor_inline> tDs(sm_u.dS, dextents<int, 2>(128, 32));

    constexpr auto desc_ws = matmul2d_descriptor(32, 32, 128, false, true, false, matmul2d_descriptor::mode::multiply);
    constexpr auto desc_su = matmul2d_descriptor(32, 128, 32, false, false, false, matmul2d_descriptor::mode::multiply);
    matmul2d<desc_ws, execution_simdgroups<8>> op_ws;
    matmul2d<desc_su, execution_simdgroups<8>> op_su;

    int tk = int(lane);
    int ut = int(tid >> 3);
    int uc4 = int(tid & 7u) * 4;
    for (int c = 0; c < n_chunks; ++c) {
        ulong ch_idx = ulong(hv) * ulong(p.max_chunks) + ulong(c);
        device half* Wc = W_buf + ch_idx * 4096ul;
        const device half* Uc = U_buf + ch_idx * 4096ul;
        device half* Kc = K_buf + ch_idx * 4096ul;
        float dec = decay_buf[ch_idx];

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

struct NaxGdnSingleConvParams {
    int n_k_heads;
    int n_v_heads;
    int b_cnt;
    int n_chunks;
    float eps;
    int init_zero;
};

struct NaxGdnSingleR64Params {
    int n_k_heads;
    int n_v_heads;
    int b_cnt;
    int n_chunks;
    float eps;
    int write_state;
    int init_zero;
    int out_f16;
};

template <typename RawT, typename Raw4T>
kernel void mtl_nax_gdn_chunk32_prep_conv_single_t(
    const device RawT* qkv_raw [[buffer(0)]],
    const device float* conv_w [[buffer(1)]],
    device float* conv_state [[buffer(2)]],
    const device float* alpha [[buffer(3)]],
    const device float* beta [[buffer(4)]],
    const device float* ssm_a [[buffer(5)]],
    const device float* ssm_dt [[buffer(6)]],
    device half* W_buf [[buffer(7)]],
    device half* U_buf [[buffer(8)]],
    device half* Q_buf [[buffer(9)]],
    device half* K_buf [[buffer(10)]],
    device half* M_buf [[buffer(11)]],
    device float* decay_buf [[buffer(12)]],
    constant NaxGdnSingleConvParams& p [[buffer(13)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    ushort lane [[thread_index_in_simdgroup]],
    ushort sg [[simdgroup_index_in_threadgroup]]
) {
    int c = int(tgid.x);
    int hv = int(tgid.y);
    if (c >= p.n_chunks || hv >= p.n_v_heads) return;
    int nk = (p.n_k_heads < 0) ? -p.n_k_heads : p.n_k_heads;
    int grp = p.n_v_heads / nk;
    int hk = (p.n_k_heads < 0) ? (hv / grp) : (hv % nk);
    bool owns_qk = (p.n_k_heads < 0) ? ((hv % grp) == 0) : (hv < nk);
    int q_dim = nk * 128;
    int v_dim = p.n_v_heads * 128;
    int conv_dim = q_dim * 2 + v_dim;
    int t0 = c * 32;
    int ct = min(32, p.b_cnt - t0);
    float q_scale = rsqrt(128.0f);
    float sa = ssm_a[hv];
    float dt_b = ssm_dt[hv];

    const device float4* cw4 = reinterpret_cast<const device float4*>(conv_w);
    int q_ch = hk * 128 + int(lane) * 4;
    int k_ch = q_dim + q_ch;
    int v_ch = q_dim * 2 + hv * 128 + int(lane) * 4;

    float4 qw0 = cw4[q_ch + 0], qw1 = cw4[q_ch + 1], qw2 = cw4[q_ch + 2], qw3 = cw4[q_ch + 3];
    float4 qtw0 = float4(qw0.x, qw1.x, qw2.x, qw3.x);
    float4 qtw1 = float4(qw0.y, qw1.y, qw2.y, qw3.y);
    float4 qtw2 = float4(qw0.z, qw1.z, qw2.z, qw3.z);
    float4 qtw3 = float4(qw0.w, qw1.w, qw2.w, qw3.w);

    float4 kw0 = cw4[k_ch + 0], kw1 = cw4[k_ch + 1], kw2 = cw4[k_ch + 2], kw3 = cw4[k_ch + 3];
    float4 ktw0 = float4(kw0.x, kw1.x, kw2.x, kw3.x);
    float4 ktw1 = float4(kw0.y, kw1.y, kw2.y, kw3.y);
    float4 ktw2 = float4(kw0.z, kw1.z, kw2.z, kw3.z);
    float4 ktw3 = float4(kw0.w, kw1.w, kw2.w, kw3.w);

    alignas(16) threadgroup union {
        struct {
            half k[32 * 128];
            half q[32 * 128];
        } h;
        float f[32 * 128];
    } sm_kq;
    threadgroup float sm_A[32 * 32];
    threadgroup NaxGdnTMat sm_T;
    threadgroup float sm_g[32];
    threadgroup float sm_G[32];
    threadgroup float sm_beta[32];
    threadgroup float sm_eg[32];
    threadgroup float sm_inv_eg[32];
    threadgroup float sm_beg[32];
    threadgroup float sm_eg_k[32];
    threadgroup int sm_fast_exp;
    threadgroup half* sm_k = sm_kq.h.k;
    threadgroup half* sm_q = sm_kq.h.q;

    ulong cd_ul = ulong(conv_dim);
    int i0 = int(sg) * 8;
    int gt0 = t0 + i0;
    float4 qr0 = float4(0.0f), qr1 = float4(0.0f), qr2 = float4(0.0f);
    float4 kr0 = float4(0.0f), kr1 = float4(0.0f), kr2 = float4(0.0f);
    if (i0 < ct) {
        if (gt0 >= 3) {
            qr0 = float4(*reinterpret_cast<const device Raw4T*>(qkv_raw + ulong(gt0 - 3) * cd_ul + ulong(q_ch)));
            qr1 = float4(*reinterpret_cast<const device Raw4T*>(qkv_raw + ulong(gt0 - 2) * cd_ul + ulong(q_ch)));
            qr2 = float4(*reinterpret_cast<const device Raw4T*>(qkv_raw + ulong(gt0 - 1) * cd_ul + ulong(q_ch)));
            kr0 = float4(*reinterpret_cast<const device Raw4T*>(qkv_raw + ulong(gt0 - 3) * cd_ul + ulong(k_ch)));
            kr1 = float4(*reinterpret_cast<const device Raw4T*>(qkv_raw + ulong(gt0 - 2) * cd_ul + ulong(k_ch)));
            kr2 = float4(*reinterpret_cast<const device Raw4T*>(qkv_raw + ulong(gt0 - 1) * cd_ul + ulong(k_ch)));
        } else if (p.init_zero == 0) {
            qr0 = *reinterpret_cast<const device float4*>(conv_state + ulong(q_ch));
            qr1 = *reinterpret_cast<const device float4*>(conv_state + cd_ul + ulong(q_ch));
            qr2 = *reinterpret_cast<const device float4*>(conv_state + cd_ul * 2ul + ulong(q_ch));
            kr0 = *reinterpret_cast<const device float4*>(conv_state + ulong(k_ch));
            kr1 = *reinterpret_cast<const device float4*>(conv_state + cd_ul + ulong(k_ch));
            kr2 = *reinterpret_cast<const device float4*>(conv_state + cd_ul * 2ul + ulong(k_ch));
        }
    }
    for (int k = 0; k < 8; ++k) {
        int i = i0 + k;
        if (i < ct) {
            int gt = t0 + i;
            float4 qr3 = float4(*reinterpret_cast<const device Raw4T*>(qkv_raw + ulong(gt) * cd_ul + ulong(q_ch)));
            float4 qa = fma(qr0, qtw0, fma(qr1, qtw1, fma(qr2, qtw2, qr3 * qtw3)));
            float4 qv = qa / (float4(1.0f) + exp(-qa));
            qr0 = qr1; qr1 = qr2; qr2 = qr3;

            float4 kr3 = float4(*reinterpret_cast<const device Raw4T*>(qkv_raw + ulong(gt) * cd_ul + ulong(k_ch)));
            float4 ka = fma(kr0, ktw0, fma(kr1, ktw1, fma(kr2, ktw2, kr3 * ktw3)));
            float4 kv = ka / (float4(1.0f) + exp(-ka));
            kr0 = kr1; kr1 = kr2; kr2 = kr3;

            float qq = simd_sum(dot(qv, qv));
            float kk = simd_sum(dot(kv, kv));
            float inv_q = rsqrt(qq + p.eps) * q_scale;
            float inv_k = rsqrt(kk + p.eps);
            *reinterpret_cast<threadgroup half4*>(&sm_q[i * 128 + int(lane) * 4]) = half4(qv * inv_q);
            *reinterpret_cast<threadgroup half4*>(&sm_k[i * 128 + int(lane) * 4]) = half4(kv * inv_k);
            if (lane == 0u) {
                float a_in = alpha[ulong(gt) * ulong(p.n_v_heads) + ulong(hv)] + dt_b;
                float sp = (a_in > 20.0f) ? a_in : log(1.0f + exp(a_in));
                sm_g[i] = sa * sp;
                sm_beta[i] = 1.0f / (1.0f + exp(-beta[ulong(gt) * ulong(p.n_v_heads) + ulong(hv)]));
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
    tensor<threadgroup half, dextents<int, 2>, tensor_inline> tTh(sm_T.h, dextents<int, 2>(32, 32));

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
        sm_T.f[i * 32 + j] = 0.0f;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (lane < 8u) {
        int b0 = int(sg) * 8;
        int jc = int(lane);
        for (int r = 0; r < 8; ++r) {
            float tv = 0.0f;
            if (r == jc) tv = 1.0f;
            else if (r > jc) {
                float s = 0.0f;
                for (int m = jc; m < r; ++m) s = fma(sm_A[(b0 + r) * 32 + (b0 + m)], sm_T.f[(b0 + m) * 32 + (b0 + jc)], s);
                tv = -s;
            }
            sm_T.f[(b0 + r) * 32 + (b0 + jc)] = tv;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    {
        int blk = int(sg) >> 1;
        int sub = int(sg) & 1;
        int lr = int(lane >> 3);
        int lc = int(lane & 7u);
        int base = blk * 16;
        int row = base + 8 + sub * 4 + lr;
        int col = base + lc;
        float xv = 0.0f;
        for (int m = lc; m < 8; ++m) xv = fma(sm_A[row * 32 + (base + m)], sm_T.f[(base + m) * 32 + col], xv);
        sm_T.f[row * 32 + col] = xv;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float tv = 0.0f;
        int rlim = sub * 4 + lr;
        for (int m = 0; m <= rlim; ++m) tv = fma(sm_T.f[row * 32 + (base + 8 + m)], sm_T.f[(base + 8 + m) * 32 + col], tv);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        sm_T.f[row * 32 + col] = -tv;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    {
        int lc = int(lane & 15u);
        int rh = int(lane >> 4);
        int r0 = 16 + int(sg) * 4 + rh * 2;
        int r1 = r0 + 1;
        float x0 = 0.0f, x1 = 0.0f;
        for (int m = lc; m < 16; ++m) {
            float tm = sm_T.f[m * 32 + lc];
            x0 = fma(sm_A[r0 * 32 + m], tm, x0);
            x1 = fma(sm_A[r1 * 32 + m], tm, x1);
        }
        sm_T.f[r0 * 32 + lc] = x0;
        sm_T.f[r1 * 32 + lc] = x1;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float t0v = 0.0f, t1v = 0.0f;
        int l0 = r0 - 16, l1 = r1 - 16;
        for (int m = 0; m <= l0; ++m) t0v = fma(sm_T.f[r0 * 32 + (16 + m)], sm_T.f[(16 + m) * 32 + lc], t0v);
        for (int m = 0; m <= l1; ++m) t1v = fma(sm_T.f[r1 * 32 + (16 + m)], sm_T.f[(16 + m) * 32 + lc], t1v);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        sm_T.f[r0 * 32 + lc] = -t0v;
        sm_T.f[r1 * 32 + lc] = -t1v;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    half th_reg[8];
    for (int k = 0; k < 8; ++k) th_reg[k] = half(sm_T.f[(int(sg) + k * 4) * 32 + j]);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (int k = 0; k < 8; ++k) sm_T.h[(int(sg) + k * 4) * 32 + j] = th_reg[k];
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

    bool skip_wq = (c == 0 && p.init_zero != 0);
    for (int i = int(sg); i < 32; i += 4) {
        half4 k4 = *reinterpret_cast<threadgroup half4*>(&sm_k[i * 128 + int(lane) * 4]);
        *reinterpret_cast<device half4*>(K_out + i * 128 + int(lane) * 4) = k4 * half(sm_eg_k[i]);
        if (!skip_wq) {
            half4 q4 = *reinterpret_cast<threadgroup half4*>(&sm_q[i * 128 + int(lane) * 4]);
            *reinterpret_cast<device half4*>(Q_out + i * 128 + int(lane) * 4) = q4 * half(sm_eg[i]);
            *reinterpret_cast<threadgroup half4*>(&sm_k[i * 128 + int(lane) * 4]) = k4 * half(sm_beg[i]);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    constexpr auto desc_tw = matmul2d_descriptor(32, 128, 32, false, false, false, matmul2d_descriptor::mode::multiply);
    matmul2d<desc_tw, execution_simdgroups<4>> op_tw;
    tensor<threadgroup float, dextents<int, 2>, tensor_inline> tWf(sm_kq.f, dextents<int, 2>(128, 32));
    if (!skip_wq) {
        auto acc_w = op_tw.template get_destination_cooperative_tensor<nax_unqual_t<decltype(tTh)>, nax_unqual_t<decltype(tK)>, float>();
        op_tw.run(tTh, tK, acc_w);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        acc_w.store(tWf);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (int i = int(sg); i < 32; i += 4) {
            *reinterpret_cast<device half4*>(W_out + i * 128 + int(lane) * 4) = half4(*reinterpret_cast<threadgroup float4*>(&sm_kq.f[i * 128 + int(lane) * 4]));
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    float4 vw0 = cw4[v_ch + 0], vw1 = cw4[v_ch + 1], vw2 = cw4[v_ch + 2], vw3 = cw4[v_ch + 3];
    float4 vtw0 = float4(vw0.x, vw1.x, vw2.x, vw3.x);
    float4 vtw1 = float4(vw0.y, vw1.y, vw2.y, vw3.y);
    float4 vtw2 = float4(vw0.z, vw1.z, vw2.z, vw3.z);
    float4 vtw3 = float4(vw0.w, vw1.w, vw2.w, vw3.w);
    float4 vr0 = float4(0.0f), vr1 = float4(0.0f), vr2 = float4(0.0f);
    if (i0 < ct) {
        if (gt0 >= 3) {
            vr0 = float4(*reinterpret_cast<const device Raw4T*>(qkv_raw + ulong(gt0 - 3) * cd_ul + ulong(v_ch)));
            vr1 = float4(*reinterpret_cast<const device Raw4T*>(qkv_raw + ulong(gt0 - 2) * cd_ul + ulong(v_ch)));
            vr2 = float4(*reinterpret_cast<const device Raw4T*>(qkv_raw + ulong(gt0 - 1) * cd_ul + ulong(v_ch)));
        } else if (p.init_zero == 0) {
            vr0 = *reinterpret_cast<const device float4*>(conv_state + ulong(v_ch));
            vr1 = *reinterpret_cast<const device float4*>(conv_state + cd_ul + ulong(v_ch));
            vr2 = *reinterpret_cast<const device float4*>(conv_state + cd_ul * 2ul + ulong(v_ch));
        }
    }
    for (int k = 0; k < 8; ++k) {
        int i = i0 + k;
        if (i < ct) {
            int gt = t0 + i;
            float4 vr3 = float4(*reinterpret_cast<const device Raw4T*>(qkv_raw + ulong(gt) * cd_ul + ulong(v_ch)));
            float4 va = fma(vr0, vtw0, fma(vr1, vtw1, fma(vr2, vtw2, vr3 * vtw3)));
            float4 vv = va / (float4(1.0f) + exp(-va));
            vr0 = vr1; vr1 = vr2; vr2 = vr3;
            *reinterpret_cast<threadgroup half4*>(&sm_q[i * 128 + int(lane) * 4]) = half4(vv * sm_beta[i]);
        } else {
            *reinterpret_cast<threadgroup half4*>(&sm_q[i * 128 + int(lane) * 4]) = half4(0.0h);
        }
    }
    if (p.init_zero != 0 && c == p.n_chunks - 1 && sg < 3u) {
        int st = p.b_cnt - 3 + int(sg);
        ulong dst_row = ulong(sg) * cd_ul;
        float4 vs = (st >= 0) ? float4(*reinterpret_cast<const device Raw4T*>(qkv_raw + ulong(st) * cd_ul + ulong(v_ch))) : float4(0.0f);
        *reinterpret_cast<device float4*>(conv_state + dst_row + ulong(v_ch)) = vs;
        if (owns_qk) {
            float4 qs = (st >= 0) ? float4(*reinterpret_cast<const device Raw4T*>(qkv_raw + ulong(st) * cd_ul + ulong(q_ch))) : float4(0.0f);
            float4 ks = (st >= 0) ? float4(*reinterpret_cast<const device Raw4T*>(qkv_raw + ulong(st) * cd_ul + ulong(k_ch))) : float4(0.0f);
            *reinterpret_cast<device float4*>(conv_state + dst_row + ulong(q_ch)) = qs;
            *reinterpret_cast<device float4*>(conv_state + dst_row + ulong(k_ch)) = ks;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    auto acc_u = op_tw.template get_destination_cooperative_tensor<nax_unqual_t<decltype(tTh)>, nax_unqual_t<decltype(tQ)>, float>();
    op_tw.run(tTh, tQ, acc_u);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    acc_u.store(tWf);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (int i = int(sg); i < 32; i += 4) {
        *reinterpret_cast<device half4*>(U_out + i * 128 + int(lane) * 4) = half4(*reinterpret_cast<threadgroup float4*>(&sm_kq.f[i * 128 + int(lane) * 4]));
    }
}

template [[host_name("mtl_nax_gdn_chunk32_prep_conv_single_f16")]] kernel void mtl_nax_gdn_chunk32_prep_conv_single_t<half, half4>(
    const device half*, const device float*, device float*, const device float*, const device float*, const device float*, const device float*,
    device half*, device half*, device half*, device half*, device half*, device float*, constant NaxGdnSingleConvParams&, uint2, ushort, ushort
);

template [[host_name("mtl_nax_gdn_chunk32_prep_conv_single_f32")]] kernel void mtl_nax_gdn_chunk32_prep_conv_single_t<float, float4>(
    const device float*, const device float*, device float*, const device float*, const device float*, const device float*, const device float*,
    device half*, device half*, device half*, device half*, device half*, device float*, constant NaxGdnSingleConvParams&, uint2, ushort, ushort
);

kernel void mtl_nax_gdn_chunk32_state_r64_single(
    device half* W_buf [[buffer(0)]],
    const device half* U_buf [[buffer(1)]],
    device half* Q_buf [[buffer(2)]],
    device half* K_buf [[buffer(3)]],
    device half* M_buf [[buffer(4)]],
    const device float* decay_buf [[buffer(5)]],
    device float* ssm_state [[buffer(6)]],
    device float* out [[buffer(7)]],
    constant NaxGdnSingleR64Params& p [[buffer(8)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    int r_blk = int(tgid.x);
    int hv = int(tgid.y);
    int row0 = r_blk * 64;
    bool state_f16 = (p.n_v_heads < 0);
    int nv = state_f16 ? -p.n_v_heads : p.n_v_heads;
    if (hv >= nv || row0 >= 128) return;

    threadgroup half sm_Sh[64 * 128];
    threadgroup half sm_Ut[64 * 32];
    alignas(16) threadgroup NaxGdnR64Out sm_out;

    tensor<threadgroup half, dextents<int, 2>, tensor_inline> tSh(sm_Sh, dextents<int, 2>(128, 64));
    tensor<threadgroup half, dextents<int, 2>, tensor_inline> tUt(sm_Ut, dextents<int, 2>(32, 64));
    tensor<device half, dextents<int, 2>, tensor_inline> dK0(K_buf, dextents<int, 2>(128, 32));

    constexpr auto desc_ws = matmul2d_descriptor(64, 32, 128, false, true, false, matmul2d_descriptor::mode::multiply);
    constexpr auto desc_um_m = matmul2d_descriptor(64, 32, 32, false, true, false, matmul2d_descriptor::mode::multiply);
    constexpr auto desc_um_a = matmul2d_descriptor(64, 32, 32, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    constexpr auto desc_su_a = matmul2d_descriptor(64, 128, 32, false, false, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc_ws, execution_simdgroups<8>> op_ws;
    matmul2d<desc_um_m, execution_simdgroups<8>> op_um_m;
    matmul2d<desc_um_a, execution_simdgroups<8>> op_um_a;
    matmul2d<desc_su_a, execution_simdgroups<8>> op_su_a;

    ulong h_off = ulong(hv) * 16384ul;
    auto s_acc = op_su_a.template get_destination_cooperative_tensor<nax_unqual_t<decltype(tUt)>, nax_unqual_t<decltype(dK0)>, float>();
    if (p.init_zero != 0) {
        for (int i = int(tid); i < 64 * 16; i += 256) {
            reinterpret_cast<threadgroup uint4*>(sm_Sh)[i] = uint4(0u);
        }
        for (ushort e = 0; e < s_acc.get_capacity(); ++e) {
            if (s_acc.is_valid_element(e)) s_acc[e] = 0.0f;
        }
    } else if (state_f16) {
        const device half* ssm_h = reinterpret_cast<const device half*>(ssm_state);
        for (ushort e = 0; e < s_acc.get_capacity(); ++e) {
            if (!s_acc.is_valid_element(e)) continue;
            auto idx = s_acc.get_multidimensional_index(e);
            int r = int(idx[1]);
            int col = int(idx[0]);
            half hv_s = ssm_h[h_off + ulong(row0 + r) * 128ul + ulong(col)];
            s_acc[e] = float(hv_s);
            sm_Sh[r * 128 + col] = hv_s;
        }
    } else {
        for (ushort e = 0; e < s_acc.get_capacity(); ++e) {
            if (!s_acc.is_valid_element(e)) continue;
            auto idx = s_acc.get_multidimensional_index(e);
            int r = int(idx[1]);
            int col = int(idx[0]);
            float sv = ssm_state[h_off + ulong(row0 + r) * 128ul + ulong(col)];
            s_acc[e] = sv;
            sm_Sh[r * 128 + col] = half(sv);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    int ut = int(tid >> 3);
    int uc8 = int(tid & 7u) * 8;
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

        half4 u0 = *reinterpret_cast<const device half4*>(Uc + ut * 128 + row0 + uc8);
        half4 u1 = *reinterpret_cast<const device half4*>(Uc + ut * 128 + row0 + uc8 + 4);
        sm_Ut[(uc8 + 0) * 32 + ut] = u0.x;
        sm_Ut[(uc8 + 1) * 32 + ut] = u0.y;
        sm_Ut[(uc8 + 2) * 32 + ut] = u0.z;
        sm_Ut[(uc8 + 3) * 32 + ut] = u0.w;
        sm_Ut[(uc8 + 4) * 32 + ut] = u1.x;
        sm_Ut[(uc8 + 5) * 32 + ut] = u1.y;
        sm_Ut[(uc8 + 6) * 32 + ut] = u1.z;
        sm_Ut[(uc8 + 7) * 32 + ut] = u1.w;

        if (c == 0 && p.init_zero != 0) {
            threadgroup_barrier(mem_flags::mem_threadgroup);
            tensor<device half, dextents<int, 2>, tensor_inline> dMc(Mc, dextents<int, 2>(32, 32));
            auto acc_sq = op_um_m.template get_destination_cooperative_tensor<nax_unqual_t<decltype(tUt)>, nax_unqual_t<decltype(dMc)>, float>();
            op_um_m.run(tUt, dMc, acc_sq);
            if (p.out_f16 != 0) {
                for (ushort e = 0; e < acc_sq.get_capacity(); ++e) {
                    if (!acc_sq.is_valid_element(e)) continue;
                    auto idx = acc_sq.get_multidimensional_index(e);
                    sm_out.h[int(idx[0]) * 64 + int(idx[1])] = half(acc_sq[e]);
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                if (ut < ct) {
                    ulong ob = (ulong(t0 + ut) * ulong(nv) + ulong(hv)) * 128ul + ulong(row0 + uc8);
                    *reinterpret_cast<device uint4*>(reinterpret_cast<device half*>(out) + ob) =
                        *reinterpret_cast<threadgroup uint4*>(&sm_out.h[ut * 64 + uc8]);
                }
            } else {
                for (ushort e = 0; e < acc_sq.get_capacity(); ++e) {
                    if (!acc_sq.is_valid_element(e)) continue;
                    auto idx = acc_sq.get_multidimensional_index(e);
                    sm_out.f[int(idx[0]) * 64 + int(idx[1])] = acc_sq[e];
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                if (ut < ct) {
                    ulong ob = (ulong(t0 + ut) * ulong(nv) + ulong(hv)) * 128ul + ulong(row0 + uc8);
                    *reinterpret_cast<device float4*>(out + ob) = *reinterpret_cast<threadgroup float4*>(&sm_out.f[ut * 64 + uc8]);
                    *reinterpret_cast<device float4*>(out + ob + 4ul) = *reinterpret_cast<threadgroup float4*>(&sm_out.f[ut * 64 + uc8 + 4]);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        } else {
            tensor<device half, dextents<int, 2>, tensor_inline> dWc(Wc, dextents<int, 2>(128, 32));
            auto acc_ws = op_ws.template get_destination_cooperative_tensor<nax_unqual_t<decltype(tSh)>, nax_unqual_t<decltype(dWc)>, float>();
            op_ws.run(tSh, dWc, acc_ws);
            threadgroup_barrier(mem_flags::mem_threadgroup);
            for (ushort e = 0; e < acc_ws.get_capacity(); ++e) {
                if (!acc_ws.is_valid_element(e)) continue;
                auto idx = acc_ws.get_multidimensional_index(e);
                int ti = int(idx[0]);
                int ri = int(idx[1]);
                sm_Ut[ri * 32 + ti] = half(float(sm_Ut[ri * 32 + ti]) - acc_ws[e]);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            tensor<device half, dextents<int, 2>, tensor_inline> dQc(Qc, dextents<int, 2>(128, 32));
            tensor<device half, dextents<int, 2>, tensor_inline> dMc(Mc, dextents<int, 2>(32, 32));
            auto acc_sq = op_ws.template get_destination_cooperative_tensor<nax_unqual_t<decltype(tSh)>, nax_unqual_t<decltype(dQc)>, float>();
            op_ws.run(tSh, dQc, acc_sq);
            op_um_a.run(tUt, dMc, acc_sq);
            if (p.out_f16 != 0) {
                for (ushort e = 0; e < acc_sq.get_capacity(); ++e) {
                    if (!acc_sq.is_valid_element(e)) continue;
                    auto idx = acc_sq.get_multidimensional_index(e);
                    sm_out.h[int(idx[0]) * 64 + int(idx[1])] = half(acc_sq[e]);
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                if (ut < ct) {
                    ulong ob = (ulong(t0 + ut) * ulong(nv) + ulong(hv)) * 128ul + ulong(row0 + uc8);
                    *reinterpret_cast<device uint4*>(reinterpret_cast<device half*>(out) + ob) =
                        *reinterpret_cast<threadgroup uint4*>(&sm_out.h[ut * 64 + uc8]);
                }
            } else {
                for (ushort e = 0; e < acc_sq.get_capacity(); ++e) {
                    if (!acc_sq.is_valid_element(e)) continue;
                    auto idx = acc_sq.get_multidimensional_index(e);
                    sm_out.f[int(idx[0]) * 64 + int(idx[1])] = acc_sq[e];
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                if (ut < ct) {
                    ulong ob = (ulong(t0 + ut) * ulong(nv) + ulong(hv)) * 128ul + ulong(row0 + uc8);
                    *reinterpret_cast<device float4*>(out + ob) = *reinterpret_cast<threadgroup float4*>(&sm_out.f[ut * 64 + uc8]);
                    *reinterpret_cast<device float4*>(out + ob + 4ul) = *reinterpret_cast<threadgroup float4*>(&sm_out.f[ut * 64 + uc8 + 4]);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        if (c + 1 < p.n_chunks || p.write_state != 0) {
            for (ushort e = 0; e < s_acc.get_capacity(); ++e) {
                if (s_acc.is_valid_element(e)) s_acc[e] *= dec;
            }
            tensor<device half, dextents<int, 2>, tensor_inline> dKc(Kc, dextents<int, 2>(128, 32));
            op_su_a.run(tUt, dKc, s_acc);
            if (c + 1 < p.n_chunks) {
                for (ushort e = 0; e < s_acc.get_capacity(); ++e) {
                    if (!s_acc.is_valid_element(e)) continue;
                    auto idx = s_acc.get_multidimensional_index(e);
                    sm_Sh[int(idx[1]) * 128 + int(idx[0])] = half(s_acc[e]);
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
        }
    }

    if (p.write_state != 0) {
        if (state_f16) {
            device half* ssm_h = reinterpret_cast<device half*>(ssm_state);
            for (ushort e = 0; e < s_acc.get_capacity(); ++e) {
                if (!s_acc.is_valid_element(e)) continue;
                auto idx = s_acc.get_multidimensional_index(e);
                ssm_h[h_off + ulong(row0 + int(idx[1])) * 128ul + ulong(int(idx[0]))] = half(s_acc[e]);
            }
        } else {
            for (ushort e = 0; e < s_acc.get_capacity(); ++e) {
                if (!s_acc.is_valid_element(e)) continue;
                auto idx = s_acc.get_multidimensional_index(e);
                ssm_state[h_off + ulong(row0 + int(idx[1])) * 128ul + ulong(int(idx[0]))] = s_acc[e];
            }
        }
    }
}

kernel void mtl_nax_gdn_chunk32_state_r32_fast(
    device half* W_buf [[buffer(0)]],
    const device half* U_buf [[buffer(1)]],
    device half* Q_buf [[buffer(2)]],
    device half* K_buf [[buffer(3)]],
    device half* M_buf [[buffer(4)]],
    const device float* decay_buf [[buffer(5)]],
    device float* ssm_state [[buffer(6)]],
    device float* out [[buffer(7)]],
    constant NaxGdnSingleR64Params& p [[buffer(8)]],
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
    if (p.init_zero != 0) {
        for (int r = 0; r < 16; ++r) {
            int rr = r_half * 16 + r;
            s_reg[r] = 0.0f;
            sm_Sh[rr * 128 + col] = 0.0h;
        }
    } else if (state_f16) {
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
    tensor<threadgroup float, dextents<int, 2>, tensor_inline> tDs(sm_u.dS, dextents<int, 2>(128, 32));

    constexpr auto desc_ws = matmul2d_descriptor(32, 32, 128, false, true, false, matmul2d_descriptor::mode::multiply);
    constexpr auto desc_um_m = matmul2d_descriptor(32, 32, 32, false, true, false, matmul2d_descriptor::mode::multiply);
    constexpr auto desc_um_a = matmul2d_descriptor(32, 32, 32, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    constexpr auto desc_su = matmul2d_descriptor(32, 128, 32, false, false, false, matmul2d_descriptor::mode::multiply);
    matmul2d<desc_ws, execution_simdgroups<8>> op_ws;
    matmul2d<desc_um_m, execution_simdgroups<8>> op_um_m;
    matmul2d<desc_um_a, execution_simdgroups<8>> op_um_a;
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

        if (c == 0 && p.init_zero != 0) {
            half4 u0 = *reinterpret_cast<const device half4*>(Uc + ut * 128 + row0 + uc4);
            sm_Ut[(uc4 + 0) * 32 + ut] = u0.x;
            sm_Ut[(uc4 + 1) * 32 + ut] = u0.y;
            sm_Ut[(uc4 + 2) * 32 + ut] = u0.z;
            sm_Ut[(uc4 + 3) * 32 + ut] = u0.w;
            threadgroup_barrier(mem_flags::mem_threadgroup);

            tensor<device half, dextents<int, 2>, tensor_inline> dMc(Mc, dextents<int, 2>(32, 32));
            auto acc_sq = op_um_m.template get_destination_cooperative_tensor<nax_unqual_t<decltype(tUt)>, nax_unqual_t<decltype(dMc)>, float>();
            op_um_m.run(tUt, dMc, acc_sq);
            acc_sq.store(tTmp);
            threadgroup_barrier(mem_flags::mem_threadgroup);
        } else {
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
            tensor<device half, dextents<int, 2>, tensor_inline> dMc(Mc, dextents<int, 2>(32, 32));
            auto acc_sq = op_ws.template get_destination_cooperative_tensor<nax_unqual_t<decltype(tSh)>, nax_unqual_t<decltype(dQc)>, float>();
            op_ws.run(tSh, dQc, acc_sq);
            op_um_a.run(tUt, dMc, acc_sq);
            acc_sq.store(tTmp);
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        if (ut < ct) {
            float4 ov = float4(
                sm_u.a.tmp[(uc4 + 0) * 32 + ut],
                sm_u.a.tmp[(uc4 + 1) * 32 + ut],
                sm_u.a.tmp[(uc4 + 2) * 32 + ut],
                sm_u.a.tmp[(uc4 + 3) * 32 + ut]
            );
            ulong ob = (ulong(t0 + ut) * ulong(nv) + ulong(hv)) * 128ul + ulong(row0 + uc4);
            if (p.out_f16 != 0) {
                *reinterpret_cast<device half4*>(reinterpret_cast<device half*>(out) + ob) = half4(ov);
            } else {
                *reinterpret_cast<device float4*>(out + ob) = ov;
            }
        }
        if (c + 1 < p.n_chunks || p.write_state != 0) {
            threadgroup_barrier(mem_flags::mem_threadgroup);
            tensor<device half, dextents<int, 2>, tensor_inline> dKc(Kc, dextents<int, 2>(128, 32));
            auto acc_su = op_su.template get_destination_cooperative_tensor<nax_unqual_t<decltype(tUt)>, nax_unqual_t<decltype(dKc)>, float>();
            op_su.run(tUt, dKc, acc_su);
            acc_su.store(tDs);
            threadgroup_barrier(mem_flags::mem_threadgroup);

            if (c + 1 < p.n_chunks) {
                for (int r = 0; r < 16; ++r) {
                    int rr = r_half * 16 + r;
                    int idx = rr * 128 + col;
                    float nv_s = fma(s_reg[r], dec, sm_u.dS[idx]);
                    s_reg[r] = nv_s;
                    sm_Sh[idx] = half(nv_s);
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
            } else {
                for (int r = 0; r < 16; ++r) {
                    int rr = r_half * 16 + r;
                    s_reg[r] = fma(s_reg[r], dec, sm_u.dS[rr * 128 + col]);
                }
            }
        }
    }

    if (p.write_state != 0) {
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
}
