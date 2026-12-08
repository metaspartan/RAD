struct SgGdnChunkParams {
    int n_k_heads;
    int n_v_heads;
    int b_cnt;
    int n_chunks;
    float eps;
};

kernel void mtl_sg_gdn_chunk32_prep(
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
    constant SgGdnChunkParams& p [[buffer(11)]],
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

    int r0 = int(sg) * 8;
    {
        simdgroup_float8x8 acc0(0.0f), acc1(0.0f), acc2(0.0f), acc3(0.0f);
        for (int k = 0; k < 128; k += 8) {
            simdgroup_half8x8 ma, mb0, mb1, mb2, mb3;
            simdgroup_load(ma, &sm_k[r0 * 128 + k], 128, ulong2(0), false);
            simdgroup_load(mb0, &sm_k[0 * 128 + k], 128, ulong2(0), true);
            simdgroup_load(mb1, &sm_k[8 * 128 + k], 128, ulong2(0), true);
            simdgroup_load(mb2, &sm_k[16 * 128 + k], 128, ulong2(0), true);
            simdgroup_load(mb3, &sm_k[24 * 128 + k], 128, ulong2(0), true);
            simdgroup_multiply_accumulate(acc0, ma, mb0, acc0);
            simdgroup_multiply_accumulate(acc1, ma, mb1, acc1);
            simdgroup_multiply_accumulate(acc2, ma, mb2, acc2);
            simdgroup_multiply_accumulate(acc3, ma, mb3, acc3);
        }
        simdgroup_store(acc0, &sm_A[r0 * 32 + 0], 32);
        simdgroup_store(acc1, &sm_A[r0 * 32 + 8], 32);
        simdgroup_store(acc2, &sm_A[r0 * 32 + 16], 32);
        simdgroup_store(acc3, &sm_A[r0 * 32 + 24], 32);
    }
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

    {
        simdgroup_float8x8 acc0(0.0f), acc1(0.0f), acc2(0.0f), acc3(0.0f);
        for (int k = 0; k < 128; k += 8) {
            simdgroup_half8x8 ma, mb0, mb1, mb2, mb3;
            simdgroup_load(ma, &sm_q[r0 * 128 + k], 128, ulong2(0), false);
            simdgroup_load(mb0, &sm_k[0 * 128 + k], 128, ulong2(0), true);
            simdgroup_load(mb1, &sm_k[8 * 128 + k], 128, ulong2(0), true);
            simdgroup_load(mb2, &sm_k[16 * 128 + k], 128, ulong2(0), true);
            simdgroup_load(mb3, &sm_k[24 * 128 + k], 128, ulong2(0), true);
            simdgroup_multiply_accumulate(acc0, ma, mb0, acc0);
            simdgroup_multiply_accumulate(acc1, ma, mb1, acc1);
            simdgroup_multiply_accumulate(acc2, ma, mb2, acc2);
            simdgroup_multiply_accumulate(acc3, ma, mb3, acc3);
        }
        simdgroup_store(acc0, &sm_A[r0 * 32 + 0], 32);
        simdgroup_store(acc1, &sm_A[r0 * 32 + 8], 32);
        simdgroup_store(acc2, &sm_A[r0 * 32 + 16], 32);
        simdgroup_store(acc3, &sm_A[r0 * 32 + 24], 32);
    }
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

    for (int i = 0; i < 32; ++i) {
        int idx = i * 128 + int(tid);
        Q_out[idx] = half(float(sm_q[idx]) * sm_eg[i]);
        K_out[idx] = half(float(sm_k[idx]) * sm_eg_k[i]);
        sm_k[idx] = half(float(sm_k[idx]) * sm_beg[i]);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (int cb = 0; cb < 128; cb += 32) {
        simdgroup_float8x8 acc0(0.0f), acc1(0.0f), acc2(0.0f), acc3(0.0f);
        for (int k = 0; k < 32; k += 8) {
            simdgroup_half8x8 ma, mb0, mb1, mb2, mb3;
            simdgroup_load(ma, &sm_Th[r0 * 32 + k], 32, ulong2(0), false);
            simdgroup_load(mb0, &sm_k[k * 128 + cb + 0], 128, ulong2(0), false);
            simdgroup_load(mb1, &sm_k[k * 128 + cb + 8], 128, ulong2(0), false);
            simdgroup_load(mb2, &sm_k[k * 128 + cb + 16], 128, ulong2(0), false);
            simdgroup_load(mb3, &sm_k[k * 128 + cb + 24], 128, ulong2(0), false);
            simdgroup_multiply_accumulate(acc0, ma, mb0, acc0);
            simdgroup_multiply_accumulate(acc1, ma, mb1, acc1);
            simdgroup_multiply_accumulate(acc2, ma, mb2, acc2);
            simdgroup_multiply_accumulate(acc3, ma, mb3, acc3);
        }
        simdgroup_store(acc0, &sm_A[r0 * 32 + 0], 32);
        simdgroup_store(acc1, &sm_A[r0 * 32 + 8], 32);
        simdgroup_store(acc2, &sm_A[r0 * 32 + 16], 32);
        simdgroup_store(acc3, &sm_A[r0 * 32 + 24], 32);
        simdgroup_barrier(mem_flags::mem_threadgroup);
        for (int r = 0; r < 8; ++r) {
            W_out[(r0 + r) * 128 + cb + j] = half(sm_A[(r0 + r) * 32 + j]);
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
    }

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

    for (int cb = 0; cb < 128; cb += 32) {
        simdgroup_float8x8 acc0(0.0f), acc1(0.0f), acc2(0.0f), acc3(0.0f);
        for (int k = 0; k < 32; k += 8) {
            simdgroup_half8x8 ma, mb0, mb1, mb2, mb3;
            simdgroup_load(ma, &sm_Th[r0 * 32 + k], 32, ulong2(0), false);
            simdgroup_load(mb0, &sm_q[k * 128 + cb + 0], 128, ulong2(0), false);
            simdgroup_load(mb1, &sm_q[k * 128 + cb + 8], 128, ulong2(0), false);
            simdgroup_load(mb2, &sm_q[k * 128 + cb + 16], 128, ulong2(0), false);
            simdgroup_load(mb3, &sm_q[k * 128 + cb + 24], 128, ulong2(0), false);
            simdgroup_multiply_accumulate(acc0, ma, mb0, acc0);
            simdgroup_multiply_accumulate(acc1, ma, mb1, acc1);
            simdgroup_multiply_accumulate(acc2, ma, mb2, acc2);
            simdgroup_multiply_accumulate(acc3, ma, mb3, acc3);
        }
        simdgroup_store(acc0, &sm_A[r0 * 32 + 0], 32);
        simdgroup_store(acc1, &sm_A[r0 * 32 + 8], 32);
        simdgroup_store(acc2, &sm_A[r0 * 32 + 16], 32);
        simdgroup_store(acc3, &sm_A[r0 * 32 + 24], 32);
        simdgroup_barrier(mem_flags::mem_threadgroup);
        for (int r = 0; r < 8; ++r) {
            U_out[(r0 + r) * 128 + cb + j] = half(sm_A[(r0 + r) * 32 + j]);
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
    }
}

kernel void mtl_sg_gdn_chunk32_state(
    const device half* W_buf [[buffer(0)]],
    const device half* U_buf [[buffer(1)]],
    const device half* Q_buf [[buffer(2)]],
    const device half* K_buf [[buffer(3)]],
    const device half* M_buf [[buffer(4)]],
    const device float* decay_buf [[buffer(5)]],
    device float* ssm_state [[buffer(6)]],
    device float* out [[buffer(7)]],
    constant SgGdnChunkParams& p [[buffer(8)]],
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

    int sg_r = int(sg >> 1) * 8;
    int sg_c16 = int(sg & 1u) * 16;
    int sg_c64 = int(sg & 1u) * 64;
    int tk = int(lane);
    int ut = int(tid >> 2);
    int uc4 = int(tid & 3u) * 4;

    for (int c = 0; c < p.n_chunks; ++c) {
        ulong ch_idx = ulong(hv) * ulong(p.n_chunks) + ulong(c);
        const device half* Wc = W_buf + ch_idx * 4096ul;
        const device half* Uc = U_buf + ch_idx * 4096ul;
        const device half* Qc = Q_buf + ch_idx * 4096ul;
        const device half* Kc = K_buf + ch_idx * 4096ul;
        const device half* Mc = M_buf + ch_idx * 1024ul;
        float dec = decay_buf[ch_idx];
        int t0 = c * 32;
        int ct = min(32, p.b_cnt - t0);

        *reinterpret_cast<threadgroup half4*>(&sm_Uc[ut * 16 + uc4]) = *reinterpret_cast<const device half4*>(Uc + ut * 128 + row0 + uc4);

        {
            simdgroup_float8x8 acc0(0.0f), acc1(0.0f);
            for (int k = 0; k < 128; k += 8) {
                simdgroup_half8x8 ma, mb0, mb1;
                simdgroup_load(ma, &sm_Sh[sg_r * 128 + k], 128, ulong2(0), false);
                simdgroup_load(mb0, Wc + sg_c16 * 128 + k, 128, ulong2(0), true);
                simdgroup_load(mb1, Wc + (sg_c16 + 8) * 128 + k, 128, ulong2(0), true);
                simdgroup_multiply_accumulate(acc0, ma, mb0, acc0);
                simdgroup_multiply_accumulate(acc1, ma, mb1, acc1);
            }
            simdgroup_store(acc0, &sm_tmp[sg_r * 32 + sg_c16], 32);
            simdgroup_store(acc1, &sm_tmp[sg_r * 32 + sg_c16 + 8], 32);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (int r = int(sg); r < 16; r += 4) {
            sm_Ut[r * 32 + tk] = half(float(sm_Uc[tk * 16 + r]) - sm_tmp[r * 32 + tk]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        {
            simdgroup_float8x8 acc0(0.0f), acc1(0.0f);
            for (int k = 0; k < 128; k += 8) {
                simdgroup_half8x8 ma, mb0, mb1;
                simdgroup_load(ma, &sm_Sh[sg_r * 128 + k], 128, ulong2(0), false);
                simdgroup_load(mb0, Qc + sg_c16 * 128 + k, 128, ulong2(0), true);
                simdgroup_load(mb1, Qc + (sg_c16 + 8) * 128 + k, 128, ulong2(0), true);
                simdgroup_multiply_accumulate(acc0, ma, mb0, acc0);
                simdgroup_multiply_accumulate(acc1, ma, mb1, acc1);
            }
            simdgroup_store(acc0, &sm_tmp[sg_r * 32 + sg_c16], 32);
            simdgroup_store(acc1, &sm_tmp[sg_r * 32 + sg_c16 + 8], 32);
        }
        {
            simdgroup_float8x8 acc0(0.0f), acc1(0.0f);
            for (int k = 0; k < 32; k += 8) {
                simdgroup_half8x8 ma, mb0, mb1;
                simdgroup_load(ma, &sm_Ut[sg_r * 32 + k], 32, ulong2(0), false);
                simdgroup_load(mb0, Mc + sg_c16 * 32 + k, 32, ulong2(0), true);
                simdgroup_load(mb1, Mc + (sg_c16 + 8) * 32 + k, 32, ulong2(0), true);
                simdgroup_multiply_accumulate(acc0, ma, mb0, acc0);
                simdgroup_multiply_accumulate(acc1, ma, mb1, acc1);
            }
            simdgroup_store(acc0, &sm_tmp2[sg_r * 32 + sg_c16], 32);
            simdgroup_store(acc1, &sm_tmp2[sg_r * 32 + sg_c16 + 8], 32);
        }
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

        for (int cb = 0; cb < 64; cb += 16) {
            simdgroup_float8x8 acc0(0.0f), acc1(0.0f);
            for (int k = 0; k < 32; k += 8) {
                simdgroup_half8x8 ma, mb0, mb1;
                simdgroup_load(ma, &sm_Ut[sg_r * 32 + k], 32, ulong2(0), false);
                simdgroup_load(mb0, Kc + k * 128 + sg_c64 + cb, 128, ulong2(0), false);
                simdgroup_load(mb1, Kc + k * 128 + sg_c64 + cb + 8, 128, ulong2(0), false);
                simdgroup_multiply_accumulate(acc0, ma, mb0, acc0);
                simdgroup_multiply_accumulate(acc1, ma, mb1, acc1);
            }
            simdgroup_store(acc0, &sm_dS[sg_r * 128 + sg_c64 + cb], 128);
            simdgroup_store(acc1, &sm_dS[sg_r * 128 + sg_c64 + cb + 8], 128);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (int r = 0; r < 16; ++r) {
            int idx = r * 128 + int(tid);
            float nv_val = fma(s_reg[r], dec, sm_dS[idx]);
            s_reg[r] = nv_val;
            sm_Sh[idx] = half(nv_val);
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

struct SgSplitKParams {
    int n;
    int k;
    int n_splits;
    int pad;
};

kernel void mtl_gemv_q4_0_b1_splitk(
    const device uchar* W [[buffer(0)]],
    const device q8_1_blk* Xq [[buffer(1)]],
    device float* part [[buffer(2)]],
    constant SgSplitKParams& p [[buffer(3)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    int nblk = p.k >> 5;
    int sp = int(tgid.y);
    int chunk = (nblk + p.n_splits - 1) / p.n_splits;
    int b0 = sp * chunk;
    int b1 = min(nblk, b0 + chunk);
    int cnt = b1 - b0;
    if (cnt <= 0) return;

    int grp = int(tid >> 3);
    uint lane8 = tid & 7u;
    int r0 = int(tgid.x) * 32 + grp * 2;
    int r1 = r0 + 1;
    if (r0 >= p.n) return;
    int r1c = min(r1, p.n - 1);
    ulong rbytes = q4_soa_row_bytes(nblk);
    const device uint4* q0 = reinterpret_cast<const device uint4*>(W + ulong(r0) * rbytes);
    const device half* d0 = reinterpret_cast<const device half*>(W + ulong(r0) * rbytes + ulong(nblk) * 16ul);
    const device uint4* q1 = reinterpret_cast<const device uint4*>(W + ulong(r1c) * rbytes);
    const device half* d1 = reinterpret_cast<const device half*>(W + ulong(r1c) * rbytes + ulong(nblk) * 16ul);

    threadgroup short4 sm_x[64 * 8];
    threadgroup float sm_d[64];
    threadgroup int sm_s[64];
    float acc0 = 0.0f, acc1 = 0.0f;
    for (int t0 = b0; t0 < b1; t0 += 64) {
        int tc = min(64, b1 - t0);
        if (int(tid) < tc) {
            q8_1_blk xb = Xq[t0 + int(tid)];
            sm_d[tid] = xb.d;
            sm_s[tid] = -8 * xb.s;
            for (int j = 0; j < 8; ++j) sm_x[tid * 8 + j] = short4(xb.q[j]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (int lb = int(lane8); lb < tc; lb += 8) {
            int bi = t0 + lb;
            const threadgroup short4* sx = sm_x + lb * 8;
            float xd = sm_d[lb];
            int xs = sm_s[lb];
            acc0 += dot_q4_smx_blk(q0[bi], float(d0[bi]), sx, xd, xs);
            acc1 += dot_q4_smx_blk(q1[bi], float(d1[bi]), sx, xd, xs);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    acc0 = warp_sum8(acc0);
    acc1 = warp_sum8(acc1);
    if (lane8 == 0) {
        ulong base = ulong(sp) * ulong(p.n);
        part[base + ulong(r0)] = acc0;
        if (r1 < p.n) part[base + ulong(r1)] = acc1;
    }
}

kernel void mtl_gemv_q4_0_b1_splitk_reduce(
    const device float* part [[buffer(0)]],
    device float* Y [[buffer(1)]],
    constant SgSplitKParams& p [[buffer(2)]],
    uint gid [[thread_position_in_grid]]
) {
    int r = int(gid);
    if (r >= p.n) return;
    float s = 0.0f;
    for (int sp = 0; sp < p.n_splits; ++sp) {
        s += part[ulong(sp) * ulong(p.n) + ulong(r)];
    }
    Y[r] = s;
}

struct SgPairParams {
    int n_a;
    int n_b;
    int k;
    int b;
};

kernel void mtl_sg_pair_q4_b1(
    const device uchar* Wa [[buffer(0)]],
    const device uchar* Wb [[buffer(1)]],
    const device q8_1_blk* Xq [[buffer(2)]],
    device float* Ya [[buffer(3)]],
    device float* Yb [[buffer(4)]],
    constant SgPairParams& p [[buffer(5)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    int ga = (p.n_a + 31) >> 5;
    bool is_b = (int(tgid) >= ga);
    const device uchar* W = is_b ? Wb : Wa;
    device float* Y = is_b ? Yb : Ya;
    int n = is_b ? p.n_b : p.n_a;
    int local_tg = is_b ? (int(tgid) - ga) : int(tgid);
    int nblk = p.k >> 5;
    int grp = int(tid >> 3);
    uint lane8 = tid & 7u;
    int r0 = local_tg * 32 + grp * 2;
    int r1 = r0 + 1;
    if (r0 >= n) return;
    int r1c = min(r1, n - 1);
    ulong rbytes = q4_soa_row_bytes(nblk);
    const device uint4* q0 = reinterpret_cast<const device uint4*>(W + ulong(r0) * rbytes);
    const device half* d0 = reinterpret_cast<const device half*>(W + ulong(r0) * rbytes + ulong(nblk) * 16ul);
    const device uint4* q1 = reinterpret_cast<const device uint4*>(W + ulong(r1c) * rbytes);
    const device half* d1 = reinterpret_cast<const device half*>(W + ulong(r1c) * rbytes + ulong(nblk) * 16ul);

    threadgroup short4 sm_x[64 * 8];
    threadgroup float sm_d[64];
    threadgroup int sm_s[64];
    float acc0 = 0.0f, acc1 = 0.0f;
    for (int t0 = 0; t0 < nblk; t0 += 64) {
        int tc = min(64, nblk - t0);
        if (int(tid) < tc) {
            q8_1_blk xb = Xq[t0 + int(tid)];
            sm_d[tid] = xb.d;
            sm_s[tid] = -8 * xb.s;
            for (int j = 0; j < 8; ++j) sm_x[tid * 8 + j] = short4(xb.q[j]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (int lb = int(lane8); lb < tc; lb += 8) {
            int bi = t0 + lb;
            const threadgroup short4* sx = sm_x + lb * 8;
            float xd = sm_d[lb];
            int xs = sm_s[lb];
            acc0 += dot_q4_smx_blk(q0[bi], float(d0[bi]), sx, xd, xs);
            acc1 += dot_q4_smx_blk(q1[bi], float(d1[bi]), sx, xd, xs);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    acc0 = warp_sum8(acc0);
    acc1 = warp_sum8(acc1);
    if (lane8 == 0) {
        Y[r0] = acc0;
        if (r1 < n) Y[r1] = acc1;
    }
}

struct SgCastF16Params {
    ulong n;
};

kernel void mtl_sg_f32_to_f16(
    const device float* src [[buffer(0)]],
    device half* dst [[buffer(1)]],
    constant SgCastF16Params& p [[buffer(2)]],
    uint gid [[thread_position_in_grid]]
) {
    ulong idx = ulong(gid) * 4ul;
    if (idx + 3ul < p.n) {
        float4 v = *reinterpret_cast<const device float4*>(src + idx);
        *reinterpret_cast<device half4*>(dst + idx) = half4(v);
    } else {
        for (ulong i = idx; i < p.n; ++i) dst[i] = half(src[i]);
    }
}
