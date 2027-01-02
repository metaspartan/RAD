struct NaxQsaTopParams {
    int pos0_imm;
    int has_dpos;
    int b_cnt;
    int t_off;
    int kpool;
    int top_k_blocks;
    int is_tree;
    int score_stride;
    int n_splits;
};

struct NaxQsaAttnParams {
    int pos0_imm;
    int has_dpos;
    int b_cnt;
    int n_head;
    int n_head_kv;
    int max_ctx;
    int kpool;
    int top_k_blocks;
    float softcap;
    int is_tree;
    int has_anc;
    int n_splits;
    int bits;
};

kernel void mtl_nax_qsa_group_union4(
    device const int* top_blocks [[buffer(0)]],
    device const int* n_sel [[buffer(1)]],
    device uint* grp_union [[buffer(2)]],
    device int* grp_union_cnt [[buffer(3)]],
    constant NaxQsaTopParams& p [[buffer(4)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    int grp = int(tgid);
    int t0 = grp * 4;
    if (t0 >= p.b_cnt) return;
    int ng = min(4, p.b_cnt - t0);
    threadgroup int sm_dense;
    if (tid == 0u) {
        int d = 0;
        for (int g = 0; g < ng; ++g) {
            if (n_sel[t0 + g] <= 0) { d = 1; break; }
        }
        sm_dense = d;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sm_dense) {
        if (tid == 0u) grp_union_cnt[grp] = -1;
        return;
    }
    threadgroup atomic_uint sm_ht[2048];
    threadgroup atomic_uint sm_cnt;
    for (uint i = tid; i < 2048u; i += 128u) atomic_store_explicit(&sm_ht[i], 0xFFFFFFFFu, memory_order_relaxed);
    if (tid == 0u) atomic_store_explicit(&sm_cnt, 0u, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (int g = 0; g < ng; ++g) {
        int ns = n_sel[t0 + g];
        device const int* src = top_blocks + size_t(t0 + g) * size_t(p.top_k_blocks);
        uint bit = 1u << uint(g);
        for (int i = int(tid); i < ns; i += 128) {
            uint blk = uint(src[i]);
            uint key = blk << 8;
            uint h = (blk * 2654435761u) & 2047u;
            for (uint step = 0u; step < 2048u; ++step) {
                uint slot = (h + step) & 2047u;
                uint cur = atomic_load_explicit(&sm_ht[slot], memory_order_relaxed);
                while (cur == 0xFFFFFFFFu) {
                    if (atomic_compare_exchange_weak_explicit(&sm_ht[slot], &cur, key | bit, memory_order_relaxed, memory_order_relaxed)) {
                        cur = key | bit;
                        break;
                    }
                }
                if ((cur & 0xFFFFFF00u) == key) {
                    if ((cur & bit) == 0u) atomic_fetch_or_explicit(&sm_ht[slot], bit, memory_order_relaxed);
                    break;
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    device uint* out_u = grp_union + size_t(grp) * 1024ul;
    for (uint i = tid; i < 2048u; i += 128u) {
        uint v = atomic_load_explicit(&sm_ht[i], memory_order_relaxed);
        if (v != 0xFFFFFFFFu) {
            uint idx = atomic_fetch_add_explicit(&sm_cnt, 1u, memory_order_relaxed);
            if (idx < 1024u) out_u[idx] = v;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
        uint c = atomic_load_explicit(&sm_cnt, memory_order_relaxed);
        grp_union_cnt[grp] = int(min(c, 1024u));
    }
}

union NaxQsaSP64 {
    float s[64 * 32];
    half p[64 * 32];
};

struct NaxQsaPackQParams {
    int b_cnt;
    int b_pad;
    int n_head;
    int n_head_kv;
};

kernel void mtl_nax_qsa_pack_q_f16(
    device const float* Q [[buffer(0)]],
    device half* Qh [[buffer(1)]],
    constant NaxQsaPackQParams& p [[buffer(2)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    int t = int(tgid.x);
    int h = int(tgid.y);
    if (t >= p.b_pad || h >= p.n_head) return;
    int kh = h >> 3;
    int qh = h & 7;
    device half4* dst = reinterpret_cast<device half4*>(Qh + (size_t(kh) * size_t(p.b_pad) * 8ul + size_t(t) * 8ul + size_t(qh)) * 256ul);
    if (t < p.b_cnt) {
        const device float4* src = reinterpret_cast<const device float4*>(Q + (size_t(t) * size_t(p.n_head) + size_t(h)) * 256ul);
        dst[tid] = half4(src[tid]);
    } else {
        dst[tid] = half4(0.0h);
    }
}

kernel void mtl_nax_qsa_gqa8_dh256_qg8(
    device half* Qh [[buffer(0)]],
    device half* K_cache [[buffer(1)]],
    device half* V_cache [[buffer(2)]],
    device const ulong* d_tree_anc [[buffer(3)]],
    device const uint* grp_union [[buffer(4)]],
    device const int* grp_union_cnt [[buffer(5)]],
    device float* out [[buffer(6)]],
    device const int* d_pos0 [[buffer(7)]],
    constant NaxQsaAttnParams& p [[buffer(8)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    ushort lane [[thread_index_in_simdgroup]],
    ushort sg [[simdgroup_index_in_threadgroup]]
) {
    int kh = int(tgid.x);
    int grp = p.is_tree ? int(tgid.y) : (((p.b_cnt + 7) >> 3) - 1 - int(tgid.y));
    int t_blk = grp * 8;
    if (kh >= p.n_head_kv || grp < 0 || t_blk >= p.b_cnt) return;
    int ng = min(8, p.b_cnt - t_blk);
    int b_pad = ((p.b_cnt + 7) & ~7);
    int pos0 = p.has_dpos ? d_pos0[0] : p.pos0_imm;
    int max_end_tok = p.is_tree ? (pos0 + p.b_cnt) : (pos0 + t_blk + ng);
    const float kLog2E = 1.4426950408889634f;
    const float scale = 0.0625f;
    const float scale_l2 = scale * kLog2E;
    size_t stride_q = size_t(p.n_head) * 256ul;
    size_t stride_kv = size_t(p.n_head_kv) * 256ul;

    threadgroup half sm_kv[32 * 256];
    threadgroup NaxQsaSP64 sm_sp;
    threadgroup float sm_m[64];
    threadgroup float sm_l[64];
    threadgroup float sm_eo[64];
    threadgroup int sm_tpos[32];
    threadgroup uchar sm_tmask[32];
    threadgroup int sm_any[8];
    threadgroup int sm_vneed[8];

    if (tid < 64u) {
        sm_m[tid] = -1e30f;
        sm_l[tid] = 0.0f;
        sm_eo[tid] = 1.0f;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    device half* qh_kh = Qh + size_t(kh) * size_t(b_pad) * 8ul * 256ul;
    tensor<device half, dextents<int, 2>, tensor_inline> tQ(qh_kh, dextents<int, 2>(256, b_pad * 8));
    tensor<device half, dextents<int, 2>, tensor_inline> tK_dev(K_cache, dextents<int, 2>(int(stride_kv), p.max_ctx));
    tensor<device half, dextents<int, 2>, tensor_inline> tV_dev(V_cache, dextents<int, 2>(int(stride_kv), p.max_ctx));
    tensor<threadgroup half, dextents<int, 2>, tensor_inline> tKV_sm(sm_kv, dextents<int, 2>(256, 32));
    tensor<threadgroup float, dextents<int, 2>, tensor_inline> tS(sm_sp.s, dextents<int, 2>(32, 64));
    tensor<threadgroup half, dextents<int, 2>, tensor_inline> tP(sm_sp.p, dextents<int, 2>(32, 64));

    constexpr auto desc_qk = matmul2d_descriptor(64, 32, 256, false, true, false, matmul2d_descriptor::mode::multiply);
    constexpr auto desc_pv = matmul2d_descriptor(64, 128, 32, false, false, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc_qk, execution_simdgroups<8>> op_qk;
    matmul2d<desc_pv, execution_simdgroups<8>> op_pv;

    auto sQ = tQ.slice(0, t_blk * 8);
    auto running0 = op_pv.template get_destination_cooperative_tensor<nax_unqual_t<decltype(tP)>, nax_unqual_t<decltype(tV_dev)>, float>();
    auto running1 = op_pv.template get_destination_cooperative_tensor<nax_unqual_t<decltype(tP)>, nax_unqual_t<decltype(tV_dev)>, float>();
    for (ushort e = 0; e < running0.get_capacity(); ++e) {
        if (running0.is_valid_element(e)) running0[e] = 0.0f;
        if (running1.is_valid_element(e)) running1[e] = 0.0f;
    }

    int ucnt = grp_union_cnt[grp];
    bool use_sparse = (ucnt >= 0);
    int n_iter_end = use_sparse ? ucnt : max_end_tok;
    int step = use_sparse ? (32 / p.kpool) : 32;
    int tail_beg = p.is_tree ? ((pos0 / p.kpool) * p.kpool) : (((pos0 + t_blk + 1) / p.kpool) * p.kpool);
    bool has_tail = (use_sparse && tail_beg < max_end_tok);
    device const uint* usrc = grp_union + size_t(grp) * 4096ul;
    int rbase = int(sg) * 8;

    if (!p.is_tree && p.softcap == 0.0f && max_end_tok >= 64 && max_end_tok <= p.max_ctx && (!use_sparse || (max_end_tok <= 8192 && ucnt * p.kpool >= max_end_tok / 2))) {
        threadgroup uchar sm_bmask[1024];
        if (use_sparse) {
            int n_blks = (max_end_tok + p.kpool - 1) / p.kpool;
            for (int i = int(tid); i < n_blks; i += 256) sm_bmask[i] = 0u;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            for (int i = int(tid); i < ucnt; i += 256) {
                uint e = usrc[i];
                int bi = int(e >> 8);
                if (bi < n_blks) sm_bmask[bi] = uchar(e & 0xFFu);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        threadgroup float* sm_s64 = reinterpret_cast<threadgroup float*>(sm_kv);
        threadgroup half* sm_p64 = reinterpret_cast<threadgroup half*>(sm_kv);
        tensor<threadgroup float, dextents<int, 2>, tensor_inline> tS64(sm_s64, dextents<int, 2>(64, 64));
        tensor<threadgroup half, dextents<int, 2>, tensor_inline> tP64(sm_p64, dextents<int, 2>(64, 64));
        constexpr auto desc_qk64 = matmul2d_descriptor(64, 64, 256, false, true, false, matmul2d_descriptor::mode::multiply);
        constexpr auto desc_pv64 = matmul2d_descriptor(64, 128, 64, false, false, false, matmul2d_descriptor::mode::multiply_accumulate);
        matmul2d<desc_qk64, execution_simdgroups<8>> op_qk64;
        matmul2d<desc_pv64, execution_simdgroups<8>> op_pv64;
        int full_end = max_end_tok & ~63;
        bool kp16 = (p.kpool == 16);
        int sg_m = int(sg);
        int q_lim_sg = pos0 + t_blk + sg_m;
        int nv_lim_sg = kp16 ? ((q_lim_sg + 1) & ~15) : (((q_lim_sg + 1) / p.kpool) * p.kpool);
        uchar sg_bit = uchar(1u << uint(sg_m));
        bool sg_valid = (sg_m < ng);
        for (int idx = 0; idx < full_end; idx += 64) {
            if (use_sparse && idx + 64 <= tail_beg) {
                uchar any_b = 0u;
                int b0 = kp16 ? (idx >> 4) : (idx / p.kpool);
                int b1 = kp16 ? ((idx + 63) >> 4) : ((idx + 63) / p.kpool);
                for (int bi = b0; bi <= b1; ++bi) any_b |= sm_bmask[bi];
                if (any_b == 0u) continue;
            }
            auto acc_s = op_qk64.template get_destination_cooperative_tensor<nax_unqual_t<decltype(sQ)>, nax_unqual_t<decltype(tK_dev)>, float>();
            auto sK = tK_dev.slice(kh * 256, idx);
            op_qk64.run(sQ, sK, acc_s);
            acc_s.store(tS64);
            threadgroup_barrier(mem_flags::mem_threadgroup);

            int ks0 = idx + int(lane);
            int ks1 = idx + int(lane) + 32;
            uchar mk0 = use_sparse ? sm_bmask[kp16 ? (ks0 >> 4) : (ks0 / p.kpool)] : 0xFFu;
            uchar mk1 = use_sparse ? sm_bmask[kp16 ? (ks1 >> 4) : (ks1 / p.kpool)] : 0xFFu;
            bool ok0 = sg_valid && (ks0 <= q_lim_sg) && (!use_sparse || ks0 >= nv_lim_sg || ((mk0 & sg_bit) != 0u));
            bool ok1 = sg_valid && (ks1 <= q_lim_sg) && (!use_sparse || ks1 >= nv_lim_sg || ((mk1 & sg_bit) != 0u));
            bool local_rescale = false;
            bool local_vneed = false;
            half p0_reg[8];
            half p1_reg[8];
            for (int r = 0; r < 8; ++r) {
                int qr = rbase + r;
                float sc0 = ok0 ? (sm_s64[qr * 64 + int(lane)] * scale_l2) : -1e30f;
                float sc1 = ok1 ? (sm_s64[qr * 64 + int(lane) + 32] * scale_l2) : -1e30f;
                float row_m = simd_max(fmax(sc0, sc1));
                float old_m = sm_m[qr];
                float new_m = fmax(old_m, row_m);
                bool need = sg_valid && (row_m > -1e29f) && (row_m >= new_m - 24.0f);
                if (need) {
                    local_vneed = true;
                    float alpha = (old_m > -1e29f) ? ((new_m > old_m) ? exp2(old_m - new_m) : 1.0f) : 0.0f;
                    if (old_m > -1e29f && new_m > old_m) local_rescale = true;
                    float pv0 = (ok0 && sc0 >= new_m - 24.0f) ? exp2(sc0 - new_m) : 0.0f;
                    float pv1 = (ok1 && sc1 >= new_m - 24.0f) ? exp2(sc1 - new_m) : 0.0f;
                    float row_l = simd_sum(pv0 + pv1);
                    p0_reg[r] = half(pv0);
                    p1_reg[r] = half(pv1);
                    if (lane == 0u) {
                        sm_eo[qr] = (old_m > -1e29f) ? alpha : 1.0f;
                        sm_m[qr] = new_m;
                        sm_l[qr] = sm_l[qr] * alpha + row_l;
                    }
                } else {
                    p0_reg[r] = 0.0h;
                    p1_reg[r] = 0.0h;
                    if (lane == 0u) sm_eo[qr] = 1.0f;
                }
            }
            if (lane == 0u) {
                sm_any[sg] = local_rescale ? 1 : 0;
                sm_vneed[sg] = local_vneed ? 1 : 0;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if ((sm_vneed[0] | sm_vneed[1] | sm_vneed[2] | sm_vneed[3] | sm_vneed[4] | sm_vneed[5] | sm_vneed[6] | sm_vneed[7]) == 0) continue;
            for (int r = 0; r < 8; ++r) {
                sm_p64[(rbase + r) * 64 + int(lane)] = p0_reg[r];
                sm_p64[(rbase + r) * 64 + int(lane) + 32] = p1_reg[r];
            }
            if ((sm_any[0] | sm_any[1] | sm_any[2] | sm_any[3] | sm_any[4] | sm_any[5] | sm_any[6] | sm_any[7]) != 0) {
                for (ushort e = 0; e < running0.get_capacity(); ++e) {
                    if (!running0.is_valid_element(e)) continue;
                    float eo = sm_eo[int(running0.get_multidimensional_index(e)[1])];
                    running0[e] *= eo;
                    running1[e] *= eo;
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            auto sV0 = tV_dev.slice(kh * 256, idx);
            auto sV1 = tV_dev.slice(kh * 256 + 128, idx);
            op_pv64.run(tP64, sV0, running0);
            op_pv64.run(tP64, sV1, running1);
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        if (full_end < max_end_tok) {
            for (int idx = full_end; idx < max_end_tok; idx += 32) {
                int n_kv = min(32, max_end_tok - idx);
                bool direct_kv = (idx + 32 <= p.max_ctx);
                if (direct_kv) {
                    auto acc_s = op_qk.template get_destination_cooperative_tensor<nax_unqual_t<decltype(sQ)>, nax_unqual_t<decltype(tK_dev)>, float>();
                    auto sK = tK_dev.slice(kh * 256, idx);
                    op_qk.run(sQ, sK, acc_s);
                    acc_s.store(tS);
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                } else {
                    for (int li = int(tid); li < 32 * 32; li += 256) {
                        int j = li >> 5;
                        int d8 = li & 31;
                        threadgroup uint4* dk = reinterpret_cast<threadgroup uint4*>(sm_kv + j * 256 + d8 * 8);
                        dk[0] = (j < n_kv) ? *reinterpret_cast<const device uint4*>(K_cache + size_t(idx + j) * stride_kv + size_t(kh) * 256ul + ulong(d8 * 8)) : uint4(0u);
                    }
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                    auto acc_s = op_qk.template get_destination_cooperative_tensor<nax_unqual_t<decltype(sQ)>, nax_unqual_t<decltype(tKV_sm)>, float>();
                    op_qk.run(sQ, tKV_sm, acc_s);
                    acc_s.store(tS);
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                }
                int ks = (int(lane) < n_kv) ? (idx + int(lane)) : -1;
                uchar mk = (use_sparse && ks >= 0) ? sm_bmask[ks / p.kpool] : 0xFFu;
                bool local_rescale = false;
                bool local_vneed = false;
                half p_reg[8];
                for (int r = 0; r < 8; ++r) {
                    int qr = rbase + r;
                    int m = qr >> 3;
                    int q_lim = pos0 + t_blk + m;
                    int nv_lim = ((q_lim + 1) / p.kpool) * p.kpool;
                    bool ok = (m < ng) && (ks >= 0) && (ks <= q_lim) && (!use_sparse || ks >= nv_lim || ((mk & uchar(1u << uint(m))) != 0u));
                    float sc_l2 = ok ? (sm_sp.s[qr * 32 + int(lane)] * scale_l2) : -1e30f;
                    float row_m = simd_max(sc_l2);
                    float old_m = sm_m[qr];
                    float new_m = fmax(old_m, row_m);
                    bool need = (m < ng) && (row_m > -1e29f) && (row_m >= new_m - 24.0f);
                    if (need) {
                        local_vneed = true;
                        float alpha = (old_m > -1e29f) ? ((new_m > old_m) ? exp2(old_m - new_m) : 1.0f) : 0.0f;
                        if (old_m > -1e29f && new_m > old_m) local_rescale = true;
                        float pv = (ok && sc_l2 >= new_m - 24.0f) ? exp2(sc_l2 - new_m) : 0.0f;
                        float row_l = simd_sum(pv);
                        p_reg[r] = half(pv);
                        if (lane == 0u) {
                            sm_eo[qr] = (old_m > -1e29f) ? alpha : 1.0f;
                            sm_m[qr] = new_m;
                            sm_l[qr] = sm_l[qr] * alpha + row_l;
                        }
                    } else {
                        p_reg[r] = 0.0h;
                        if (lane == 0u) sm_eo[qr] = 1.0f;
                    }
                }
                if (lane == 0u) {
                    sm_any[sg] = local_rescale ? 1 : 0;
                    sm_vneed[sg] = local_vneed ? 1 : 0;
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                if ((sm_vneed[0] | sm_vneed[1] | sm_vneed[2] | sm_vneed[3] | sm_vneed[4] | sm_vneed[5] | sm_vneed[6] | sm_vneed[7]) == 0) continue;
                for (int r = 0; r < 8; ++r) sm_sp.p[(rbase + r) * 32 + int(lane)] = p_reg[r];
                if ((sm_any[0] | sm_any[1] | sm_any[2] | sm_any[3] | sm_any[4] | sm_any[5] | sm_any[6] | sm_any[7]) != 0) {
                    for (ushort e = 0; e < running0.get_capacity(); ++e) {
                        if (!running0.is_valid_element(e)) continue;
                        float eo = sm_eo[int(running0.get_multidimensional_index(e)[1])];
                        running0[e] *= eo;
                        running1[e] *= eo;
                    }
                }
                if (direct_kv) {
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                    auto sV0 = tV_dev.slice(kh * 256, idx);
                    auto sV1 = tV_dev.slice(kh * 256 + 128, idx);
                    op_pv.run(tP, sV0, running0);
                    op_pv.run(tP, sV1, running1);
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                } else {
                    for (int li = int(tid); li < 32 * 32; li += 256) {
                        int j = li >> 5;
                        int d8 = li & 31;
                        threadgroup uint4* dv = reinterpret_cast<threadgroup uint4*>(sm_kv + j * 256 + d8 * 8);
                        dv[0] = (j < n_kv) ? *reinterpret_cast<const device uint4*>(V_cache + size_t(idx + j) * stride_kv + size_t(kh) * 256ul + ulong(d8 * 8)) : uint4(0u);
                    }
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                    auto sV0 = tKV_sm.slice(0, 0);
                    auto sV1 = tKV_sm.slice(128, 0);
                    op_pv.run(tP, sV0, running0);
                    op_pv.run(tP, sV1, running1);
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                }
            }
        }
        for (ushort e = 0; e < running0.get_capacity(); ++e) {
            if (!running0.is_valid_element(e)) continue;
            auto idx = running0.get_multidimensional_index(e);
            int d = int(idx[0]);
            int qr = int(idx[1]);
            int m = qr >> 3;
            if (m < ng) {
                int h = kh * 8 + (qr & 7);
                float inv_l = (sm_l[qr] > 0.0f) ? (1.0f / sm_l[qr]) : 0.0f;
                size_t base_o = size_t(t_blk + m) * stride_q + size_t(h) * 256ul;
                out[base_o + ulong(d)] = running0[e] * inv_l;
                out[base_o + ulong(128 + d)] = running1[e] * inv_l;
            }
        }
        return;
    }

    for (int phase = 0; phase < (has_tail ? 2 : 1); ++phase) {
        int l_beg = (phase == 0) ? 0 : tail_beg;
        int l_end = (phase == 0) ? n_iter_end : max_end_tok;
        int l_step = (phase == 0) ? step : 32;
        bool check_mask = use_sparse;
        for (int idx = l_beg; idx < l_end; idx += l_step) {
            int n_kv;
            bool direct_kv = false;
            if (phase == 0 && use_sparse) {
                int nb = min(l_step, l_end - idx);
                n_kv = nb * p.kpool;
                if (tid < 32u) {
                    int bl = int(tid) / p.kpool;
                    int sb = int(tid) % p.kpool;
                    if (bl < nb) {
                        uint e = usrc[idx + bl];
                        sm_tpos[tid] = int((e >> 8) * uint(p.kpool) + uint(sb));
                        sm_tmask[tid] = uchar(e & 0xFFu);
                    } else {
                        sm_tpos[tid] = -1;
                        sm_tmask[tid] = 0u;
                    }
                }
            } else if (phase == 1) {
                n_kv = min(32, l_end - idx);
                if (tid < 32u) {
                    int ks = (int(tid) < n_kv) ? (idx + int(tid)) : -1;
                    sm_tpos[tid] = ks;
                    if (p.is_tree) {
                        sm_tmask[tid] = 0xFFu;
                    } else {
                        uchar mk = 0u;
                        if (ks >= 0) {
                            for (int g = 0; g < ng; ++g) {
                                int nv_g = (pos0 + t_blk + g + 1) / p.kpool;
                                if (ks >= nv_g * p.kpool && ks <= pos0 + t_blk + g) mk |= uchar(1u << uint(g));
                            }
                        }
                        sm_tmask[tid] = mk;
                    }
                }
            } else {
                n_kv = min(32, l_end - idx);
                direct_kv = (idx + 32 <= p.max_ctx);
                if (tid < 32u) {
                    sm_tpos[tid] = (int(tid) < n_kv) ? (idx + int(tid)) : -1;
                    sm_tmask[tid] = 0xFFu;
                }
            }
            if (direct_kv) {
                auto acc_s = op_qk.template get_destination_cooperative_tensor<nax_unqual_t<decltype(sQ)>, nax_unqual_t<decltype(tK_dev)>, float>();
                auto sK = tK_dev.slice(kh * 256, idx);
                op_qk.run(sQ, sK, acc_s);
                acc_s.store(tS);
                threadgroup_barrier(mem_flags::mem_threadgroup);
            } else {
                threadgroup_barrier(mem_flags::mem_threadgroup);
                for (int li = int(tid); li < 32 * 32; li += 256) {
                    int j = li >> 5;
                    int d8 = li & 31;
                    threadgroup uint4* dk = reinterpret_cast<threadgroup uint4*>(sm_kv + j * 256 + d8 * 8);
                    int ks = (j < n_kv) ? sm_tpos[j] : -1;
                    dk[0] = (ks >= 0) ? *reinterpret_cast<const device uint4*>(K_cache + size_t(ks) * stride_kv + size_t(kh) * 256ul + ulong(d8 * 8)) : uint4(0u);
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                auto acc_s = op_qk.template get_destination_cooperative_tensor<nax_unqual_t<decltype(sQ)>, nax_unqual_t<decltype(tKV_sm)>, float>();
                op_qk.run(sQ, tKV_sm, acc_s);
                acc_s.store(tS);
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }

            int ks = (int(lane) < n_kv) ? sm_tpos[lane] : -1;
            uchar tmk = sm_tmask[lane];
            bool local_rescale = false;
            bool local_vneed = false;
            half p_reg[8];
            for (int r = 0; r < 8; ++r) {
                int qr = rbase + r;
                int m = qr >> 3;
                bool ok = (m < ng) && (ks >= 0);
                if (ok && check_mask && ((tmk & uchar(1u << uint(m))) == 0u)) ok = false;
                if (ok) {
                    int q_idx = t_blk + m;
                    if (p.is_tree) {
                        ulong anc = p.has_anc ? d_tree_anc[q_idx] : ~0ul;
                        if (ks >= pos0 && (((anc >> ulong(ks - pos0)) & 1ul) == 0ul)) ok = false;
                    } else {
                        if (ks > pos0 + q_idx) ok = false;
                    }
                }
                float sc_l2 = -1e30f;
                if (ok) {
                    if (p.softcap > 0.0f) {
                        float sc = sm_sp.s[qr * 32 + int(lane)] * scale;
                        sc_l2 = p.softcap * tanh(sc / p.softcap) * kLog2E;
                    } else {
                        sc_l2 = sm_sp.s[qr * 32 + int(lane)] * scale_l2;
                    }
                }
                float row_m = simd_max(sc_l2);
                float old_m = sm_m[qr];
                float new_m = fmax(old_m, row_m);
                bool need = (m < ng) && (row_m > -1e29f) && (row_m >= new_m - 24.0f);
                if (need) {
                    local_vneed = true;
                    float alpha = (old_m > -1e29f) ? ((new_m > old_m) ? exp2(old_m - new_m) : 1.0f) : 0.0f;
                    if (old_m > -1e29f && new_m > old_m) local_rescale = true;
                    float pv = (ok && sc_l2 >= new_m - 24.0f) ? exp2(sc_l2 - new_m) : 0.0f;
                    float row_l = simd_sum(pv);
                    p_reg[r] = half(pv);
                    if (lane == 0u) {
                        sm_eo[qr] = (old_m > -1e29f) ? alpha : 1.0f;
                        sm_m[qr] = new_m;
                        sm_l[qr] = sm_l[qr] * alpha + row_l;
                    }
                } else {
                    p_reg[r] = 0.0h;
                    if (lane == 0u) sm_eo[qr] = 1.0f;
                }
            }
            if (lane == 0u) {
                sm_any[sg] = local_rescale ? 1 : 0;
                sm_vneed[sg] = local_vneed ? 1 : 0;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if ((sm_vneed[0] | sm_vneed[1] | sm_vneed[2] | sm_vneed[3] | sm_vneed[4] | sm_vneed[5] | sm_vneed[6] | sm_vneed[7]) == 0) continue;
            for (int r = 0; r < 8; ++r) sm_sp.p[(rbase + r) * 32 + int(lane)] = p_reg[r];
            if ((sm_any[0] | sm_any[1] | sm_any[2] | sm_any[3] | sm_any[4] | sm_any[5] | sm_any[6] | sm_any[7]) != 0) {
                for (ushort e = 0; e < running0.get_capacity(); ++e) {
                    if (!running0.is_valid_element(e)) continue;
                    float eo = sm_eo[int(running0.get_multidimensional_index(e)[1])];
                    running0[e] *= eo;
                    running1[e] *= eo;
                }
            }
            if (direct_kv) {
                threadgroup_barrier(mem_flags::mem_threadgroup);
                auto sV0 = tV_dev.slice(kh * 256, idx);
                auto sV1 = tV_dev.slice(kh * 256 + 128, idx);
                op_pv.run(tP, sV0, running0);
                op_pv.run(tP, sV1, running1);
                threadgroup_barrier(mem_flags::mem_threadgroup);
            } else {
                for (int li = int(tid); li < 32 * 32; li += 256) {
                    int j = li >> 5;
                    int d8 = li & 31;
                    threadgroup uint4* dv = reinterpret_cast<threadgroup uint4*>(sm_kv + j * 256 + d8 * 8);
                    int ks2 = (j < n_kv) ? sm_tpos[j] : -1;
                    dv[0] = (ks2 >= 0) ? *reinterpret_cast<const device uint4*>(V_cache + size_t(ks2) * stride_kv + size_t(kh) * 256ul + ulong(d8 * 8)) : uint4(0u);
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                auto sV0 = tKV_sm.slice(0, 0);
                auto sV1 = tKV_sm.slice(128, 0);
                op_pv.run(tP, sV0, running0);
                op_pv.run(tP, sV1, running1);
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
        }
    }
    for (ushort e = 0; e < running0.get_capacity(); ++e) {
        if (!running0.is_valid_element(e)) continue;
        auto idx = running0.get_multidimensional_index(e);
        int d = int(idx[0]);
        int qr = int(idx[1]);
        int m = qr >> 3;
        if (m < ng) {
            int h = kh * 8 + (qr & 7);
            float inv_l = (sm_l[qr] > 0.0f) ? (1.0f / sm_l[qr]) : 0.0f;
            size_t base_o = size_t(t_blk + m) * stride_q + size_t(h) * 256ul;
            out[base_o + ulong(d)] = running0[e] * inv_l;
            out[base_o + ulong(128 + d)] = running1[e] * inv_l;
        }
    }
}

union NaxQsaSP32 {
    float s[32 * 32];
    half p[32 * 32];
};

kernel void mtl_nax_qsa_gqa8_dh256_qg4(
    device const float* Q [[buffer(0)]],
    device const half* K_cache [[buffer(1)]],
    device const half* V_cache [[buffer(2)]],
    device const ulong* d_tree_anc [[buffer(3)]],
    device const uint* grp_union [[buffer(4)]],
    device const int* grp_union_cnt [[buffer(5)]],
    device float* out [[buffer(6)]],
    device const int* d_pos0 [[buffer(7)]],
    constant NaxQsaAttnParams& p [[buffer(8)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    ushort lane [[thread_index_in_simdgroup]],
    ushort sg [[simdgroup_index_in_threadgroup]]
) {
    int kh = int(tgid.x);
    int grp = int(tgid.y);
    int t_blk = grp * 4;
    if (kh >= p.n_head_kv || t_blk >= p.b_cnt) return;
    int ng = min(4, p.b_cnt - t_blk);
    int pos0 = p.has_dpos ? d_pos0[0] : p.pos0_imm;
    int max_end_tok = p.is_tree ? (pos0 + p.b_cnt) : (pos0 + t_blk + ng);
    const float kLog2E = 1.4426950408889634f;
    const float scale = 0.0625f;
    const float scale_l2 = scale * kLog2E;
    size_t stride_q = size_t(p.n_head) * 256ul;
    size_t stride_kv = size_t(p.n_head_kv) * 256ul;

    threadgroup half sm_q0[32 * 128];
    threadgroup half sm_q1[32 * 128];
    threadgroup half sm_kv[32 * 128];
    threadgroup NaxQsaSP32 sm_sp;
    threadgroup float sm_m[32];
    threadgroup float sm_l[32];
    threadgroup float sm_eo[32];
    threadgroup int sm_tpos[32];
    threadgroup uchar sm_tmask[32];
    threadgroup int sm_any[4];
    threadgroup int sm_vneed[4];

    for (int idx4 = int(tid); idx4 < 32 * 32; idx4 += 128) {
        int qr = idx4 >> 5;
        int d4 = idx4 & 31;
        int m = qr >> 3;
        int qh = qr & 7;
        threadgroup half4* dq0 = reinterpret_cast<threadgroup half4*>(sm_q0 + qr * 128 + d4 * 4);
        threadgroup half4* dq1 = reinterpret_cast<threadgroup half4*>(sm_q1 + qr * 128 + d4 * 4);
        if (m < ng) {
            int h = kh * 8 + qh;
            const device float4* sq0 = reinterpret_cast<const device float4*>(Q + size_t(t_blk + m) * stride_q + size_t(h) * 256ul + ulong(d4 * 4));
            const device float4* sq1 = reinterpret_cast<const device float4*>(Q + size_t(t_blk + m) * stride_q + size_t(h) * 256ul + ulong(128 + d4 * 4));
            dq0[0] = half4(sq0[0]);
            dq1[0] = half4(sq1[0]);
        } else {
            dq0[0] = half4(0.0h);
            dq1[0] = half4(0.0h);
        }
    }
    if (tid < 32u) {
        sm_m[tid] = -1e30f;
        sm_l[tid] = 0.0f;
        sm_eo[tid] = 1.0f;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    tensor<threadgroup half, dextents<int, 2>, tensor_inline> tQ0(sm_q0, dextents<int, 2>(128, 32));
    tensor<threadgroup half, dextents<int, 2>, tensor_inline> tQ1(sm_q1, dextents<int, 2>(128, 32));
    tensor<threadgroup half, dextents<int, 2>, tensor_inline> tKV(sm_kv, dextents<int, 2>(128, 32));
    tensor<threadgroup float, dextents<int, 2>, tensor_inline> tS(sm_sp.s, dextents<int, 2>(32, 32));
    tensor<threadgroup half, dextents<int, 2>, tensor_inline> tP(sm_sp.p, dextents<int, 2>(32, 32));

    constexpr auto desc_qk0 = matmul2d_descriptor(32, 32, 128, false, true, false, matmul2d_descriptor::mode::multiply);
    constexpr auto desc_qk1 = matmul2d_descriptor(32, 32, 128, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    constexpr auto desc_pv = matmul2d_descriptor(32, 128, 32, false, false, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc_qk0, execution_simdgroups<4>> op_qk0;
    matmul2d<desc_qk1, execution_simdgroups<4>> op_qk1;
    matmul2d<desc_pv, execution_simdgroups<4>> op_pv;

    auto running0 = op_pv.template get_destination_cooperative_tensor<nax_unqual_t<decltype(tP)>, nax_unqual_t<decltype(tKV)>, float>();
    auto running1 = op_pv.template get_destination_cooperative_tensor<nax_unqual_t<decltype(tP)>, nax_unqual_t<decltype(tKV)>, float>();
    for (ushort e = 0; e < running0.get_capacity(); ++e) {
        if (running0.is_valid_element(e)) running0[e] = 0.0f;
        if (running1.is_valid_element(e)) running1[e] = 0.0f;
    }

    int ucnt = grp_union_cnt[grp];
    bool use_sparse = (ucnt >= 0);
    int n_iter_end = use_sparse ? ucnt : max_end_tok;
    int step = use_sparse ? (32 / p.kpool) : 32;
    int tail_beg = p.is_tree ? ((pos0 / p.kpool) * p.kpool) : (((pos0 + t_blk + 1) / p.kpool) * p.kpool);
    bool has_tail = (use_sparse && tail_beg < max_end_tok);
    device const uint* usrc = grp_union + size_t(grp) * 1024ul;

    int rbase = int(sg) * 8;
    for (int phase = 0; phase < (has_tail ? 2 : 1); ++phase) {
        int l_beg = (phase == 0) ? 0 : tail_beg;
        int l_end = (phase == 0) ? n_iter_end : max_end_tok;
        int l_step = (phase == 0) ? step : 32;
        bool check_mask = use_sparse;
        for (int idx = l_beg; idx < l_end; idx += l_step) {
            int n_kv;
            if (phase == 0 && use_sparse) {
                int nb = min(l_step, l_end - idx);
                n_kv = nb * p.kpool;
                if (tid < 32u) {
                    int bl = int(tid) / p.kpool;
                    int sb = int(tid) % p.kpool;
                    if (bl < nb) {
                        uint e = usrc[idx + bl];
                        sm_tpos[tid] = int((e >> 8) * uint(p.kpool) + uint(sb));
                        sm_tmask[tid] = uchar(e & 0xFFu);
                    } else {
                        sm_tpos[tid] = -1;
                        sm_tmask[tid] = 0u;
                    }
                }
            } else if (phase == 1) {
                n_kv = min(32, l_end - idx);
                if (tid < 32u) {
                    int ks = (int(tid) < n_kv) ? (idx + int(tid)) : -1;
                    sm_tpos[tid] = ks;
                    if (p.is_tree) {
                        sm_tmask[tid] = 0xFFu;
                    } else {
                        uchar mk = 0u;
                        if (ks >= 0) {
                            for (int g = 0; g < ng; ++g) {
                                int nv_g = (pos0 + t_blk + g + 1) / p.kpool;
                                if (ks >= nv_g * p.kpool && ks <= pos0 + t_blk + g) mk |= uchar(1u << uint(g));
                            }
                        }
                        sm_tmask[tid] = mk;
                    }
                }
            } else {
                n_kv = min(32, l_end - idx);
                if (tid < 32u) {
                    sm_tpos[tid] = (int(tid) < n_kv) ? (idx + int(tid)) : -1;
                    sm_tmask[tid] = 0xFFu;
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            for (int li = int(tid); li < 32 * 16; li += 128) {
                int j = li >> 4;
                int d8 = li & 15;
                threadgroup uint4* dk = reinterpret_cast<threadgroup uint4*>(sm_kv + j * 128 + d8 * 8);
                int ks = (j < n_kv) ? sm_tpos[j] : -1;
                dk[0] = (ks >= 0) ? *reinterpret_cast<const device uint4*>(K_cache + size_t(ks) * stride_kv + size_t(kh) * 256ul + ulong(d8 * 8)) : uint4(0u);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            auto acc_s = op_qk0.template get_destination_cooperative_tensor<nax_unqual_t<decltype(tQ0)>, nax_unqual_t<decltype(tKV)>, float>();
            op_qk0.run(tQ0, tKV, acc_s);
            threadgroup_barrier(mem_flags::mem_threadgroup);
            for (int li = int(tid); li < 32 * 16; li += 128) {
                int j = li >> 4;
                int d8 = li & 15;
                threadgroup uint4* dk = reinterpret_cast<threadgroup uint4*>(sm_kv + j * 128 + d8 * 8);
                int ks = (j < n_kv) ? sm_tpos[j] : -1;
                dk[0] = (ks >= 0) ? *reinterpret_cast<const device uint4*>(K_cache + size_t(ks) * stride_kv + size_t(kh) * 256ul + ulong(128 + d8 * 8)) : uint4(0u);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            op_qk1.run(tQ1, tKV, acc_s);
            acc_s.store(tS);
            threadgroup_barrier(mem_flags::mem_threadgroup);

            int ks = (int(lane) < n_kv) ? sm_tpos[lane] : -1;
            uchar tmk = sm_tmask[lane];
            bool local_rescale = false;
            bool local_vneed = false;
            half p_reg[8];
            for (int r = 0; r < 8; ++r) {
                int qr = rbase + r;
                int m = qr >> 3;
                bool ok = (m < ng) && (ks >= 0);
                if (ok && check_mask && ((tmk & uchar(1u << uint(m))) == 0u)) ok = false;
                if (ok) {
                    int q_idx = t_blk + m;
                    if (p.is_tree) {
                        ulong anc = p.has_anc ? d_tree_anc[q_idx] : ~0ul;
                        if (ks >= pos0 && (((anc >> ulong(ks - pos0)) & 1ul) == 0ul)) ok = false;
                    } else {
                        if (ks > pos0 + q_idx) ok = false;
                    }
                }
                float sc_l2 = -1e30f;
                if (ok) {
                    if (p.softcap > 0.0f) {
                        float sc = sm_sp.s[qr * 32 + int(lane)] * scale;
                        sc_l2 = p.softcap * tanh(sc / p.softcap) * kLog2E;
                    } else {
                        sc_l2 = sm_sp.s[qr * 32 + int(lane)] * scale_l2;
                    }
                }
                float row_m = simd_max(sc_l2);
                float old_m = sm_m[qr];
                float new_m = fmax(old_m, row_m);
                bool need = (m < ng) && (row_m > -1e29f) && (row_m >= new_m - 24.0f);
                if (need) {
                    local_vneed = true;
                    float alpha = (old_m > -1e29f) ? ((new_m > old_m) ? exp2(old_m - new_m) : 1.0f) : 0.0f;
                    if (old_m > -1e29f && new_m > old_m) local_rescale = true;
                    float pv = (ok && sc_l2 >= new_m - 24.0f) ? exp2(sc_l2 - new_m) : 0.0f;
                    float row_l = simd_sum(pv);
                    p_reg[r] = half(pv);
                    if (lane == 0u) {
                        sm_eo[qr] = (old_m > -1e29f) ? alpha : 1.0f;
                        sm_m[qr] = new_m;
                        sm_l[qr] = sm_l[qr] * alpha + row_l;
                    }
                } else {
                    p_reg[r] = 0.0h;
                    if (lane == 0u) sm_eo[qr] = 1.0f;
                }
            }
            if (lane == 0u) {
                sm_any[sg] = local_rescale ? 1 : 0;
                sm_vneed[sg] = local_vneed ? 1 : 0;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if ((sm_vneed[0] | sm_vneed[1] | sm_vneed[2] | sm_vneed[3]) == 0) continue;
            for (int r = 0; r < 8; ++r) sm_sp.p[(rbase + r) * 32 + int(lane)] = p_reg[r];
            if ((sm_any[0] | sm_any[1] | sm_any[2] | sm_any[3]) != 0) {
                for (ushort e = 0; e < running0.get_capacity(); ++e) {
                    if (!running0.is_valid_element(e)) continue;
                    float eo = sm_eo[int(running0.get_multidimensional_index(e)[1])];
                    running0[e] *= eo;
                    running1[e] *= eo;
                }
            }
            for (int li = int(tid); li < 32 * 16; li += 128) {
                int j = li >> 4;
                int d8 = li & 15;
                threadgroup uint4* dv = reinterpret_cast<threadgroup uint4*>(sm_kv + j * 128 + d8 * 8);
                int ks2 = (j < n_kv) ? sm_tpos[j] : -1;
                dv[0] = (ks2 >= 0) ? *reinterpret_cast<const device uint4*>(V_cache + size_t(ks2) * stride_kv + size_t(kh) * 256ul + ulong(d8 * 8)) : uint4(0u);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            op_pv.run(tP, tKV, running0);
            threadgroup_barrier(mem_flags::mem_threadgroup);
            for (int li = int(tid); li < 32 * 16; li += 128) {
                int j = li >> 4;
                int d8 = li & 15;
                threadgroup uint4* dv = reinterpret_cast<threadgroup uint4*>(sm_kv + j * 128 + d8 * 8);
                int ks2 = (j < n_kv) ? sm_tpos[j] : -1;
                dv[0] = (ks2 >= 0) ? *reinterpret_cast<const device uint4*>(V_cache + size_t(ks2) * stride_kv + size_t(kh) * 256ul + ulong(128 + d8 * 8)) : uint4(0u);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            op_pv.run(tP, tKV, running1);
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
    for (ushort e = 0; e < running0.get_capacity(); ++e) {
        if (!running0.is_valid_element(e)) continue;
        auto idx = running0.get_multidimensional_index(e);
        int d = int(idx[0]);
        int qr = int(idx[1]);
        int m = qr >> 3;
        if (m < ng) {
            int h = kh * 8 + (qr & 7);
            float inv_l = (sm_l[qr] > 0.0f) ? (1.0f / sm_l[qr]) : 0.0f;
            size_t base = size_t(t_blk + m) * stride_q + size_t(h) * 256ul;
            out[base + ulong(d)] = running0[e] * inv_l;
            out[base + ulong(128 + d)] = running1[e] * inv_l;
        }
    }
}

kernel void mtl_nax_qsa_group_union2(
    device const int* top_blocks [[buffer(0)]],
    device const int* n_sel [[buffer(1)]],
    device uint* grp_union [[buffer(2)]],
    device int* grp_union_cnt [[buffer(3)]],
    constant NaxQsaTopParams& p [[buffer(4)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    int grp = int(tgid);
    int t0 = grp * 2;
    if (t0 >= p.b_cnt) return;
    int ng = min(2, p.b_cnt - t0);

    threadgroup int sm_dense;
    if (tid == 0u) {
        int d = 0;
        for (int g = 0; g < ng; ++g) {
            if (n_sel[t0 + g] <= 0) { d = 1; break; }
        }
        sm_dense = d;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sm_dense) {
        if (tid == 0u) grp_union_cnt[grp] = -1;
        return;
    }

    threadgroup atomic_uint sm_ht[2048];
    threadgroup atomic_uint sm_cnt;
    for (uint i = tid; i < 2048u; i += 128u) atomic_store_explicit(&sm_ht[i], 0xFFFFFFFFu, memory_order_relaxed);
    if (tid == 0u) atomic_store_explicit(&sm_cnt, 0u, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (int g = 0; g < ng; ++g) {
        int ns = n_sel[t0 + g];
        device const int* src = top_blocks + size_t(t0 + g) * size_t(p.top_k_blocks);
        uint bit = 1u << uint(g);
        for (int i = int(tid); i < ns; i += 128) {
            uint blk = uint(src[i]);
            uint key = blk << 8;
            uint h = (blk * 2654435761u) & 2047u;
            for (uint step = 0u; step < 2048u; ++step) {
                uint slot = (h + step) & 2047u;
                uint cur = atomic_load_explicit(&sm_ht[slot], memory_order_relaxed);
                while (cur == 0xFFFFFFFFu) {
                    if (atomic_compare_exchange_weak_explicit(&sm_ht[slot], &cur, key | bit, memory_order_relaxed, memory_order_relaxed)) {
                        cur = key | bit;
                        break;
                    }
                }
                if ((cur & 0xFFFFFF00u) == key) {
                    if ((cur & bit) == 0u) atomic_fetch_or_explicit(&sm_ht[slot], bit, memory_order_relaxed);
                    break;
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    device uint* out_u = grp_union + size_t(grp) * 1024ul;
    for (uint i = tid; i < 2048u; i += 128u) {
        uint v = atomic_load_explicit(&sm_ht[i], memory_order_relaxed);
        if (v != 0xFFFFFFFFu) {
            uint idx = atomic_fetch_add_explicit(&sm_cnt, 1u, memory_order_relaxed);
            if (idx < 1024u) out_u[idx] = v;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
        uint c = atomic_load_explicit(&sm_cnt, memory_order_relaxed);
        grp_union_cnt[grp] = int(min(c, 1024u));
    }
}

kernel void mtl_nax_qsa_gqa8_dh256_qg2(
    device const float* Q [[buffer(0)]],
    device const half* K_cache [[buffer(1)]],
    device const half* V_cache [[buffer(2)]],
    device const ulong* d_tree_anc [[buffer(3)]],
    device const uint* grp_union [[buffer(4)]],
    device const int* grp_union_cnt [[buffer(5)]],
    device float* out [[buffer(6)]],
    device const int* d_pos0 [[buffer(7)]],
    constant NaxQsaAttnParams& p [[buffer(8)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    ushort lane [[thread_index_in_simdgroup]],
    ushort sg [[simdgroup_index_in_threadgroup]]
) {
    int kh = int(tgid.x);
    int grp = int(tgid.y);
    int t_blk = grp * 2;
    if (kh >= p.n_head_kv || t_blk >= p.b_cnt) return;

    int ng = min(2, p.b_cnt - t_blk);
    int pos0 = p.has_dpos ? d_pos0[0] : p.pos0_imm;
    int max_end_tok = p.is_tree ? (pos0 + p.b_cnt) : (pos0 + t_blk + ng);
    const float kLog2E = 1.4426950408889634f;
    const float scale = 0.0625f;
    const float scale_l2 = scale * kLog2E;
    size_t stride_q = size_t(p.n_head) * 256ul;
    size_t stride_kv = size_t(p.n_head_kv) * 256ul;

    threadgroup half sm_q0[16 * 128];
    threadgroup half sm_q1[16 * 128];
    threadgroup half sm_kv[32 * 128];
    threadgroup float sm_s[16 * 32];
    threadgroup half sm_p[16 * 32];
    threadgroup float sm_m[16];
    threadgroup float sm_l[16];
    threadgroup float sm_eo[16];
    threadgroup int sm_tpos[32];
    threadgroup uchar sm_tmask[32];
    threadgroup int sm_any[4];
    threadgroup int sm_vneed[4];

    for (int idx4 = int(tid); idx4 < 16 * 32; idx4 += 128) {
        int qr = idx4 >> 5;
        int d4 = idx4 & 31;
        int m = qr >> 3;
        int qh = qr & 7;
        threadgroup half4* dq0 = reinterpret_cast<threadgroup half4*>(sm_q0 + qr * 128 + d4 * 4);
        threadgroup half4* dq1 = reinterpret_cast<threadgroup half4*>(sm_q1 + qr * 128 + d4 * 4);
        if (m < ng) {
            int h = kh * 8 + qh;
            const device float4* sq0 = reinterpret_cast<const device float4*>(
                Q + size_t(t_blk + m) * stride_q + size_t(h) * 256ul + ulong(d4 * 4));
            const device float4* sq1 = reinterpret_cast<const device float4*>(
                Q + size_t(t_blk + m) * stride_q + size_t(h) * 256ul + ulong(128 + d4 * 4));
            dq0[0] = half4(sq0[0]);
            dq1[0] = half4(sq1[0]);
        } else {
            dq0[0] = half4(0.0h);
            dq1[0] = half4(0.0h);
        }
    }
    if (tid < 16u) {
        sm_m[tid] = -1e30f;
        sm_l[tid] = 0.0f;
        sm_eo[tid] = 1.0f;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    tensor<threadgroup half, dextents<int, 2>, tensor_inline> tQ0(sm_q0, dextents<int, 2>(128, 16));
    tensor<threadgroup half, dextents<int, 2>, tensor_inline> tQ1(sm_q1, dextents<int, 2>(128, 16));
    tensor<threadgroup half, dextents<int, 2>, tensor_inline> tKV(sm_kv, dextents<int, 2>(128, 32));
    tensor<threadgroup float, dextents<int, 2>, tensor_inline> tS(sm_s, dextents<int, 2>(32, 16));
    tensor<threadgroup half, dextents<int, 2>, tensor_inline> tP(sm_p, dextents<int, 2>(32, 16));

    constexpr auto desc_qk0 = matmul2d_descriptor(16, 32, 128, false, true, false, matmul2d_descriptor::mode::multiply);
    constexpr auto desc_qk1 = matmul2d_descriptor(16, 32, 128, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    constexpr auto desc_pv = matmul2d_descriptor(16, 128, 32, false, false, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc_qk0, execution_simdgroups<4>> op_qk0;
    matmul2d<desc_qk1, execution_simdgroups<4>> op_qk1;
    matmul2d<desc_pv, execution_simdgroups<4>> op_pv;

    auto running0 = op_pv.template get_destination_cooperative_tensor<nax_unqual_t<decltype(tP)>, nax_unqual_t<decltype(tKV)>, float>();
    auto running1 = op_pv.template get_destination_cooperative_tensor<nax_unqual_t<decltype(tP)>, nax_unqual_t<decltype(tKV)>, float>();
    for (ushort e = 0; e < running0.get_capacity(); ++e) {
        if (running0.is_valid_element(e)) running0[e] = 0.0f;
        if (running1.is_valid_element(e)) running1[e] = 0.0f;
    }

    int ucnt = grp_union_cnt[grp];
    bool use_sparse = (ucnt >= 0);
    int n_iter_end = use_sparse ? ucnt : max_end_tok;
    int step = use_sparse ? (32 / p.kpool) : 32;
    int tail_beg = p.is_tree ? ((pos0 / p.kpool) * p.kpool) : (((pos0 + t_blk + 1) / p.kpool) * p.kpool);
    bool has_tail = (use_sparse && tail_beg < max_end_tok);
    device const uint* usrc = grp_union + size_t(grp) * 1024ul;

    int rbase = int(sg) * 4;
    for (int phase = 0; phase < (has_tail ? 2 : 1); ++phase) {
        int l_beg = (phase == 0) ? 0 : tail_beg;
        int l_end = (phase == 0) ? n_iter_end : max_end_tok;
        int l_step = (phase == 0) ? step : 32;
        bool check_mask = use_sparse;
        for (int idx = l_beg; idx < l_end; idx += l_step) {
            int n_kv;
            if (phase == 0 && use_sparse) {
                int nb = min(l_step, l_end - idx);
                n_kv = nb * p.kpool;
                if (tid < 32u) {
                    int bl = int(tid) / p.kpool;
                    int sb = int(tid) % p.kpool;
                    if (bl < nb) {
                        uint e = usrc[idx + bl];
                        sm_tpos[tid] = int((e >> 8) * uint(p.kpool) + uint(sb));
                        sm_tmask[tid] = uchar(e & 0xFFu);
                    } else {
                        sm_tpos[tid] = -1;
                        sm_tmask[tid] = 0u;
                    }
                }
            } else if (phase == 1) {
                n_kv = min(32, l_end - idx);
                if (tid < 32u) {
                    int ks = (int(tid) < n_kv) ? (idx + int(tid)) : -1;
                    sm_tpos[tid] = ks;
                    if (p.is_tree) {
                        sm_tmask[tid] = 0xFFu;
                    } else {
                        uchar mk = 0u;
                        if (ks >= 0) {
                            for (int g = 0; g < ng; ++g) {
                                int nv_g = (pos0 + t_blk + g + 1) / p.kpool;
                                if (ks >= nv_g * p.kpool && ks <= pos0 + t_blk + g) mk |= uchar(1u << uint(g));
                            }
                        }
                        sm_tmask[tid] = mk;
                    }
                }
            } else {
                n_kv = min(32, l_end - idx);
                if (tid < 32u) {
                    sm_tpos[tid] = (int(tid) < n_kv) ? (idx + int(tid)) : -1;
                    sm_tmask[tid] = 0xFFu;
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            for (int li = int(tid); li < 32 * 16; li += 128) {
                int j = li >> 4;
                int d8 = li & 15;
                threadgroup uint4* dk = reinterpret_cast<threadgroup uint4*>(sm_kv + j * 128 + d8 * 8);
                int ks = (j < n_kv) ? sm_tpos[j] : -1;
                if (ks >= 0) {
                    const device uint4* sk = reinterpret_cast<const device uint4*>(
                        K_cache + size_t(ks) * stride_kv + size_t(kh) * 256ul + ulong(d8 * 8));
                    dk[0] = sk[0];
                } else {
                    dk[0] = uint4(0u);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            auto acc_s = op_qk0.template get_destination_cooperative_tensor<nax_unqual_t<decltype(tQ0)>, nax_unqual_t<decltype(tKV)>, float>();
            op_qk0.run(tQ0, tKV, acc_s);
            threadgroup_barrier(mem_flags::mem_threadgroup);

            for (int li = int(tid); li < 32 * 16; li += 128) {
                int j = li >> 4;
                int d8 = li & 15;
                threadgroup uint4* dk = reinterpret_cast<threadgroup uint4*>(sm_kv + j * 128 + d8 * 8);
                int ks = (j < n_kv) ? sm_tpos[j] : -1;
                if (ks >= 0) {
                    const device uint4* sk = reinterpret_cast<const device uint4*>(
                        K_cache + size_t(ks) * stride_kv + size_t(kh) * 256ul + ulong(128 + d8 * 8));
                    dk[0] = sk[0];
                } else {
                    dk[0] = uint4(0u);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            op_qk1.run(tQ1, tKV, acc_s);
            acc_s.store(tS);
            threadgroup_barrier(mem_flags::mem_threadgroup);

            int ks = (int(lane) < n_kv) ? sm_tpos[lane] : -1;
            uchar tmk = sm_tmask[lane];
            bool local_rescale = false;
            bool local_vneed = false;
            for (int r = 0; r < 4; ++r) {
                int qr = rbase + r;
                int m = qr >> 3;
                bool ok = (m < ng) && (ks >= 0);
                if (ok && check_mask && ((tmk & uchar(1u << uint(m))) == 0u)) ok = false;
                if (ok) {
                    int q_idx = t_blk + m;
                    if (p.is_tree) {
                        ulong anc = p.has_anc ? d_tree_anc[q_idx] : ~0ul;
                        if (ks >= pos0 && (((anc >> ulong(ks - pos0)) & 1ul) == 0ul)) ok = false;
                    } else {
                        if (ks > pos0 + q_idx) ok = false;
                    }
                }
                float sc_l2 = -1e30f;
                if (ok) {
                    if (p.softcap > 0.0f) {
                        float sc = sm_s[qr * 32 + int(lane)] * scale;
                        sc_l2 = p.softcap * tanh(sc / p.softcap) * kLog2E;
                    } else {
                        sc_l2 = sm_s[qr * 32 + int(lane)] * scale_l2;
                    }
                }
                float row_m = simd_max(sc_l2);
                float old_m = sm_m[qr];
                float new_m = fmax(old_m, row_m);
                bool need = (m < ng) && (row_m > -1e29f) && (row_m >= new_m - 24.0f);
                if (need) {
                    local_vneed = true;
                    float alpha = (old_m > -1e29f) ? ((new_m > old_m) ? exp2(old_m - new_m) : 1.0f) : 0.0f;
                    if (old_m > -1e29f && new_m > old_m) local_rescale = true;
                    float pv = (ok && sc_l2 >= new_m - 24.0f) ? exp2(sc_l2 - new_m) : 0.0f;
                    float row_l = simd_sum(pv);
                    sm_p[qr * 32 + int(lane)] = half(pv);
                    if (lane == 0u) {
                        sm_eo[qr] = (old_m > -1e29f) ? alpha : 1.0f;
                        sm_m[qr] = new_m;
                        sm_l[qr] = sm_l[qr] * alpha + row_l;
                    }
                } else {
                    sm_p[qr * 32 + int(lane)] = 0.0h;
                    if (lane == 0u) sm_eo[qr] = 1.0f;
                }
            }
            if (lane == 0u) {
                sm_any[sg] = local_rescale ? 1 : 0;
                sm_vneed[sg] = local_vneed ? 1 : 0;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if ((sm_vneed[0] | sm_vneed[1] | sm_vneed[2] | sm_vneed[3]) == 0) continue;

            if ((sm_any[0] | sm_any[1] | sm_any[2] | sm_any[3]) != 0) {
                for (ushort e = 0; e < running0.get_capacity(); ++e) {
                    if (!running0.is_valid_element(e)) continue;
                    float eo = sm_eo[int(running0.get_multidimensional_index(e)[1])];
                    running0[e] *= eo;
                    running1[e] *= eo;
                }
            }

            for (int li = int(tid); li < 32 * 16; li += 128) {
                int j = li >> 4;
                int d8 = li & 15;
                threadgroup uint4* dv = reinterpret_cast<threadgroup uint4*>(sm_kv + j * 128 + d8 * 8);
                int ks2 = (j < n_kv) ? sm_tpos[j] : -1;
                if (ks2 >= 0) {
                    const device uint4* sv = reinterpret_cast<const device uint4*>(
                        V_cache + size_t(ks2) * stride_kv + size_t(kh) * 256ul + ulong(d8 * 8));
                    dv[0] = sv[0];
                } else {
                    dv[0] = uint4(0u);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            op_pv.run(tP, tKV, running0);
            threadgroup_barrier(mem_flags::mem_threadgroup);

            for (int li = int(tid); li < 32 * 16; li += 128) {
                int j = li >> 4;
                int d8 = li & 15;
                threadgroup uint4* dv = reinterpret_cast<threadgroup uint4*>(sm_kv + j * 128 + d8 * 8);
                int ks2 = (j < n_kv) ? sm_tpos[j] : -1;
                if (ks2 >= 0) {
                    const device uint4* sv = reinterpret_cast<const device uint4*>(
                        V_cache + size_t(ks2) * stride_kv + size_t(kh) * 256ul + ulong(128 + d8 * 8));
                    dv[0] = sv[0];
                } else {
                    dv[0] = uint4(0u);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            op_pv.run(tP, tKV, running1);
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    for (ushort e = 0; e < running0.get_capacity(); ++e) {
        if (!running0.is_valid_element(e)) continue;
        auto idx = running0.get_multidimensional_index(e);
        int d = int(idx[0]);
        int qr = int(idx[1]);
        int m = qr >> 3;
        if (m < ng) {
            int h = kh * 8 + (qr & 7);
            float inv_l = (sm_l[qr] > 0.0f) ? (1.0f / sm_l[qr]) : 0.0f;
            size_t base = size_t(t_blk + m) * stride_q + size_t(h) * 256ul;
            out[base + ulong(d)] = running0[e] * inv_l;
            out[base + ulong(128 + d)] = running1[e] * inv_l;
        }
    }
}

struct Q4hcMoeTile {
    int e;
    int m0;
    int nt;
    int pad;
};

struct Q4hcMoeGatherI8Params {
    int total_pairs;
    int k_dim;
    int topk;
    int pad;
};

struct Q4hcMoeTileBuildParams {
    int bm;
    int n_blocks;
};

struct Q4hcMoeGuW8Params {
    int n_ff;
    int k_dim;
    int total_pairs;
    int act_kind;
};

struct Q4hcMoeDnW8Params {
    int n_embd;
    int n_ff;
    int total_pairs;
    int pad;
};

kernel void mtl_nax_q4hc_moe_gather_i8(
    const device int8_t* xtok [[buffer(0)]],
    const device float* sxtok [[buffer(1)]],
    const device int* d_exp_pairs [[buffer(2)]],
    device int8_t* xi8_out [[buffer(3)]],
    device float* sx_out [[buffer(4)]],
    constant Q4hcMoeGatherI8Params& p [[buffer(5)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    int r = int(tgid);
    if (r >= p.total_pairs) return;
    int tok = d_exp_pairs[r] / p.topk;
    if (tid == 0u) sx_out[r] = sxtok[tok];
    int k16 = p.k_dim >> 4;
    const device int4* src = reinterpret_cast<const device int4*>(xtok + ulong(tok) * ulong(p.k_dim));
    device int4* dst = reinterpret_cast<device int4*>(xi8_out + ulong(r) * ulong(p.k_dim));
    for (int i = int(tid); i < k16; i += 128) dst[i] = src[i];
}

kernel void mtl_nax_q4hc_moe_build_tiles(
    const device int* d_n_act [[buffer(0)]],
    const device int* d_act_exps [[buffer(1)]],
    const device int* d_exp_offsets [[buffer(2)]],
    device Q4hcMoeTile* tiles [[buffer(3)]],
    device uint* indirect [[buffer(4)]],
    constant Q4hcMoeTileBuildParams& p [[buffer(5)]]
) {
    int n_act = d_n_act[0];
    int n_tiles = 0;
    for (int g = 0; g < n_act; ++g) {
        int eid = d_act_exps[g];
        int p0 = d_exp_offsets[g];
        int p1 = d_exp_offsets[g + 1];
        int cnt = p1 - p0;
        for (int t0 = 0; t0 < cnt; t0 += p.bm) {
            tiles[n_tiles++] = Q4hcMoeTile{eid, p0 + t0, min(p.bm, cnt - t0), 0};
        }
    }
    indirect[0] = uint(n_tiles);
    indirect[1] = uint(p.n_blocks);
    indirect[2] = 1u;
    indirect[3] = 0u;
}

kernel void mtl_nax_q4hc_moe_build_tiles_par(
    const device int* d_n_act [[buffer(0)]],
    const device int* d_act_exps [[buffer(1)]],
    const device int* d_exp_offsets [[buffer(2)]],
    device Q4hcMoeTile* tiles [[buffer(3)]],
    device uint* indirect [[buffer(4)]],
    constant Q4hcMoeTileBuildParams& p [[buffer(5)]],
    uint tid [[thread_index_in_threadgroup]],
    uint wid [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    int n_act = d_n_act[0];
    int g = int(tid);
    int p0 = 0;
    int cnt = 0;
    int nt_e = 0;
    int eid = 0;
    if (g < n_act) {
        eid = d_act_exps[g];
        p0 = d_exp_offsets[g];
        cnt = d_exp_offsets[g + 1] - p0;
        nt_e = (cnt + p.bm - 1) / p.bm;
    }
    int p_inc = simd_prefix_inclusive_sum(nt_e);
    threadgroup int sm_w[8];
    if (lane == 31u) sm_w[wid] = p_inc;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
        int acc = 0;
        for (int w = 0; w < 8; ++w) {
            int t = sm_w[w];
            sm_w[w] = acc;
            acc += t;
        }
        indirect[0] = uint(acc);
        indirect[1] = uint(p.n_blocks & 0xFFFF);
        indirect[2] = 1u;
        indirect[3] = 0u;
        indirect[4] = uint(acc);
        indirect[5] = uint((p.n_blocks >> 16) & 0xFFFF);
        indirect[6] = 1u;
        indirect[7] = 0u;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (nt_e > 0) {
        int base = sm_w[wid] + p_inc - nt_e;
        for (int k = 0; k < nt_e; ++k) {
            int t0 = k * p.bm;
            tiles[base + k] = Q4hcMoeTile{eid, p0 + t0, min(p.bm, cnt - t0), 0};
        }
    }
}

template <int BM, int SG>
static inline void run_q4hc_moe_gu_w8a8(
    device int8_t* Wg,
    const device float* swg,
    device int8_t* Wu,
    const device float* swu,
    device int8_t* x_sorted,
    const device float* sx,
    const device Q4hcMoeTile* tiles,
    device half* act_f16,
    constant Q4hcMoeGuW8Params& p,
    uint3 tgid,
    uint tid,
    threadgroup float* sm_sx,
    threadgroup float* sm_swg,
    threadgroup float* sm_swu,
    threadgroup half* sm_y
) {
    Q4hcMoeTile tl = tiles[int(tgid.x)];
    int n0 = int(tgid.y) * 64;
    int exp_id = tl.e;
    int m0 = tl.m0;
    int nt = tl.nt;
    ulong exp_row = ulong(exp_id) * ulong(p.n_ff);
    device int8_t* wge = Wg + exp_row * ulong(p.k_dim);
    device int8_t* wue = Wu + exp_row * ulong(p.k_dim);
    const device float* swge = swg + exp_row + ulong(n0);
    const device float* swue = swu + exp_row + ulong(n0);

    for (int i = int(tid); i < BM; i += SG * 32) sm_sx[i] = (i < nt) ? sx[m0 + i] : 0.0f;
    for (int i = int(tid); i < 64; i += SG * 32) {
        sm_swg[i] = swge[i];
        sm_swu[i] = swue[i];
    }

    int n_pad = ((p.total_pairs + 255) & ~127);
    tensor<device int8_t, dextents<int, 2>, tensor_inline> tA(x_sorted, dextents<int, 2>(p.k_dim, n_pad));
    tensor<device int8_t, dextents<int, 2>, tensor_inline> tBg(wge, dextents<int, 2>(p.k_dim, p.n_ff));
    tensor<device int8_t, dextents<int, 2>, tensor_inline> tBu(wue, dextents<int, 2>(p.k_dim, p.n_ff));
    constexpr auto desc = matmul2d_descriptor(BM, 64, dynamic_extent, false, true, false, matmul2d_descriptor::mode::multiply);
    matmul2d<desc, execution_simdgroups<SG>> op;
    auto acc_g = op.template get_destination_cooperative_tensor<nax_unqual_t<decltype(tA)>, nax_unqual_t<decltype(tBg)>, int32_t>();
    auto acc_u = op.template get_destination_cooperative_tensor<nax_unqual_t<decltype(tA)>, nax_unqual_t<decltype(tBu)>, int32_t>();
    auto sA = tA.slice(0, m0);
    auto sBg = tBg.slice(0, n0);
    auto sBu = tBu.slice(0, n0);
    op.run(sA, sBg, acc_g);
    op.run(sA, sBu, acc_u);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (ushort i = 0; i < acc_g.get_capacity(); ++i) {
        if (!acc_g.is_valid_element(i)) continue;
        auto idx = acc_g.get_multidimensional_index(i);
        int ln = int(idx[0]);
        int lm = int(idx[1]);
        float sxv = sm_sx[lm];
        float g = float(acc_g[i]) * (sxv * sm_swg[ln]);
        float u = float(acc_u[i]) * (sxv * sm_swu[ln]);
        sm_y[lm * 64 + ln] = half(nax_q4hc_act(g, u, p.act_kind));
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    int c4 = int(tid & 15u);
    for (int r = int(tid >> 4); r < nt; r += SG * 2) {
        reinterpret_cast<device half4*>(act_f16 + ulong(m0 + r) * ulong(p.n_ff) + ulong(n0))[c4] =
            reinterpret_cast<threadgroup half4*>(sm_y + r * 64)[c4];
    }
}

kernel void mtl_nax_q4hc_moe_gu_w8a8_16x64(
    device int8_t* Wg [[buffer(0)]],
    const device float* swg [[buffer(1)]],
    device int8_t* Wu [[buffer(2)]],
    const device float* swu [[buffer(3)]],
    device int8_t* x_sorted [[buffer(4)]],
    const device float* sx [[buffer(5)]],
    const device Q4hcMoeTile* tiles [[buffer(6)]],
    device half* act_f16 [[buffer(7)]],
    constant Q4hcMoeGuW8Params& p [[buffer(8)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    threadgroup float sm_sx[16];
    threadgroup float sm_swg[64];
    threadgroup float sm_swu[64];
    threadgroup half sm_y[16 * 64];
    run_q4hc_moe_gu_w8a8<16, 1>(Wg, swg, Wu, swu, x_sorted, sx, tiles, act_f16, p, tgid, tid, sm_sx, sm_swg, sm_swu, sm_y);
}

kernel void mtl_nax_q4hc_moe_gu_w8a8_32x64(
    device int8_t* Wg [[buffer(0)]],
    const device float* swg [[buffer(1)]],
    device int8_t* Wu [[buffer(2)]],
    const device float* swu [[buffer(3)]],
    device int8_t* x_sorted [[buffer(4)]],
    const device float* sx [[buffer(5)]],
    const device Q4hcMoeTile* tiles [[buffer(6)]],
    device half* act_f16 [[buffer(7)]],
    constant Q4hcMoeGuW8Params& p [[buffer(8)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    threadgroup float sm_sx[32];
    threadgroup float sm_swg[64];
    threadgroup float sm_swu[64];
    threadgroup half sm_y[32 * 64];
    run_q4hc_moe_gu_w8a8<32, 2>(Wg, swg, Wu, swu, x_sorted, sx, tiles, act_f16, p, tgid, tid, sm_sx, sm_swg, sm_swu, sm_y);
}

template <int BM, int BN, int SG>
static inline void run_q4hc_moe_gu_w8a8_bn(
    device int8_t* Wg,
    const device float* swg,
    device int8_t* Wu,
    const device float* swu,
    device int8_t* x_sorted,
    const device float* sx,
    const device Q4hcMoeTile* tiles,
    device half* act_f16,
    constant Q4hcMoeGuW8Params& p,
    uint3 tgid,
    uint tid,
    threadgroup float* sm_sx,
    threadgroup float* sm_swg,
    threadgroup float* sm_swu,
    threadgroup half* sm_y
) {
    Q4hcMoeTile tl = tiles[int(tgid.x)];
    int n0 = int(tgid.y) * BN;
    int exp_id = tl.e;
    int m0 = tl.m0;
    int nt = tl.nt;
    ulong exp_row = ulong(exp_id) * ulong(p.n_ff);
    device int8_t* wge = Wg + exp_row * ulong(p.k_dim);
    device int8_t* wue = Wu + exp_row * ulong(p.k_dim);
    const device float* swge = swg + exp_row + ulong(n0);
    const device float* swue = swu + exp_row + ulong(n0);

    for (int i = int(tid); i < BM; i += SG * 32) sm_sx[i] = (i < nt) ? sx[m0 + i] : 0.0f;
    for (int i = int(tid); i < BN; i += SG * 32) {
        sm_swg[i] = swge[i];
        sm_swu[i] = swue[i];
    }

    int n_pad = ((p.total_pairs + 255) & ~127);
    tensor<device int8_t, dextents<int, 2>, tensor_inline> tA(x_sorted, dextents<int, 2>(p.k_dim, n_pad));
    tensor<device int8_t, dextents<int, 2>, tensor_inline> tBg(wge, dextents<int, 2>(p.k_dim, p.n_ff));
    tensor<device int8_t, dextents<int, 2>, tensor_inline> tBu(wue, dextents<int, 2>(p.k_dim, p.n_ff));
    constexpr auto desc = matmul2d_descriptor(BM, BN, dynamic_extent, false, true, false, matmul2d_descriptor::mode::multiply);
    matmul2d<desc, execution_simdgroups<SG>> op;
    auto acc_g = op.template get_destination_cooperative_tensor<nax_unqual_t<decltype(tA)>, nax_unqual_t<decltype(tBg)>, int32_t>();
    auto acc_u = op.template get_destination_cooperative_tensor<nax_unqual_t<decltype(tA)>, nax_unqual_t<decltype(tBu)>, int32_t>();
    auto sA = tA.slice(0, m0);
    auto sBg = tBg.slice(0, n0);
    auto sBu = tBu.slice(0, n0);
    op.run(sA, sBg, acc_g);
    op.run(sA, sBu, acc_u);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (ushort i = 0; i < acc_g.get_capacity(); ++i) {
        if (!acc_g.is_valid_element(i)) continue;
        auto idx = acc_g.get_multidimensional_index(i);
        int ln = int(idx[0]);
        int lm = int(idx[1]);
        float sxv = sm_sx[lm];
        float g = float(acc_g[i]) * (sxv * sm_swg[ln]);
        float u = float(acc_u[i]) * (sxv * sm_swu[ln]);
        sm_y[lm * BN + ln] = half(nax_q4hc_act(g, u, p.act_kind));
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    int n4 = BN >> 2;
    int c4 = int(tid & uint(n4 - 1));
    int rstep = (SG * 32) / n4;
    for (int r = int(tid / uint(n4)); r < nt; r += rstep) {
        reinterpret_cast<device half4*>(act_f16 + ulong(m0 + r) * ulong(p.n_ff) + ulong(n0))[c4] =
            reinterpret_cast<threadgroup half4*>(sm_y + r * BN)[c4];
    }
}

kernel void mtl_nax_q4hc_moe_gu_w8a8_16x128(
    device int8_t* Wg [[buffer(0)]],
    const device float* swg [[buffer(1)]],
    device int8_t* Wu [[buffer(2)]],
    const device float* swu [[buffer(3)]],
    device int8_t* x_sorted [[buffer(4)]],
    const device float* sx [[buffer(5)]],
    const device Q4hcMoeTile* tiles [[buffer(6)]],
    device half* act_f16 [[buffer(7)]],
    constant Q4hcMoeGuW8Params& p [[buffer(8)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    threadgroup float sm_sx[16];
    threadgroup float sm_swg[128];
    threadgroup float sm_swu[128];
    threadgroup half sm_y[16 * 128];
    run_q4hc_moe_gu_w8a8_bn<16, 128, 4>(Wg, swg, Wu, swu, x_sorted, sx, tiles, act_f16, p, tgid, tid, sm_sx, sm_swg, sm_swu, sm_y);
}

kernel void mtl_nax_q4hc_moe_gu_w8a8_32x128(
    device int8_t* Wg [[buffer(0)]],
    const device float* swg [[buffer(1)]],
    device int8_t* Wu [[buffer(2)]],
    const device float* swu [[buffer(3)]],
    device int8_t* x_sorted [[buffer(4)]],
    const device float* sx [[buffer(5)]],
    const device Q4hcMoeTile* tiles [[buffer(6)]],
    device half* act_f16 [[buffer(7)]],
    constant Q4hcMoeGuW8Params& p [[buffer(8)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    threadgroup float sm_sx[32];
    threadgroup float sm_swg[128];
    threadgroup float sm_swu[128];
    threadgroup half sm_y[32 * 128];
    run_q4hc_moe_gu_w8a8_bn<32, 128, 4>(Wg, swg, Wu, swu, x_sorted, sx, tiles, act_f16, p, tgid, tid, sm_sx, sm_swg, sm_swu, sm_y);
}

kernel void mtl_nax_q4hc_moe_gu_w8a8_64x128(
    device int8_t* Wg [[buffer(0)]],
    const device float* swg [[buffer(1)]],
    device int8_t* Wu [[buffer(2)]],
    const device float* swu [[buffer(3)]],
    device int8_t* x_sorted [[buffer(4)]],
    const device float* sx [[buffer(5)]],
    const device Q4hcMoeTile* tiles [[buffer(6)]],
    device half* act_f16 [[buffer(7)]],
    constant Q4hcMoeGuW8Params& p [[buffer(8)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    threadgroup float sm_sx[64];
    threadgroup float sm_swg[128];
    threadgroup float sm_swu[128];
    threadgroup half sm_y[64 * 128];
    run_q4hc_moe_gu_w8a8_bn<64, 128, 8>(Wg, swg, Wu, swu, x_sorted, sx, tiles, act_f16, p, tgid, tid, sm_sx, sm_swg, sm_swu, sm_y);
}

kernel void mtl_nax_q4hc_moe_gu_w8a8_64x256(
    device int8_t* Wg [[buffer(0)]],
    const device float* swg [[buffer(1)]],
    device int8_t* Wu [[buffer(2)]],
    const device float* swu [[buffer(3)]],
    device int8_t* x_sorted [[buffer(4)]],
    const device float* sx [[buffer(5)]],
    const device Q4hcMoeTile* tiles [[buffer(6)]],
    device half* act_f16 [[buffer(7)]],
    constant Q4hcMoeGuW8Params& p [[buffer(8)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    Q4hcMoeTile tl = tiles[int(tgid.x)];
    int n0 = int(tgid.y) * 256;
    int exp_id = tl.e;
    int m0 = tl.m0;
    int nt = tl.nt;
    ulong exp_row = ulong(exp_id) * ulong(p.n_ff);
    device int8_t* wge = Wg + exp_row * ulong(p.k_dim);
    device int8_t* wue = Wu + exp_row * ulong(p.k_dim);
    const device float* swge = swg + exp_row + ulong(n0);
    const device float* swue = swu + exp_row + ulong(n0);

    threadgroup float sm_sx[64];
    threadgroup float sm_swg[256];
    threadgroup float sm_swu[256];

    if (tid < 64u) sm_sx[tid] = (int(tid) < nt) ? sx[m0 + int(tid)] : 0.0f;
    sm_swg[tid] = swge[tid];
    sm_swu[tid] = swue[tid];

    int n_pad = ((p.total_pairs + 255) & ~127);
    tensor<device int8_t, dextents<int, 2>, tensor_inline> tA(x_sorted, dextents<int, 2>(p.k_dim, n_pad));
    tensor<device int8_t, dextents<int, 2>, tensor_inline> tBg(wge, dextents<int, 2>(p.k_dim, p.n_ff));
    tensor<device int8_t, dextents<int, 2>, tensor_inline> tBu(wue, dextents<int, 2>(p.k_dim, p.n_ff));
    constexpr auto desc = matmul2d_descriptor(64, 256, dynamic_extent, false, true, false, matmul2d_descriptor::mode::multiply);
    matmul2d<desc, execution_simdgroups<8>> op;
    auto acc_g = op.template get_destination_cooperative_tensor<nax_unqual_t<decltype(tA)>, nax_unqual_t<decltype(tBg)>, int32_t>();
    auto acc_u = op.template get_destination_cooperative_tensor<nax_unqual_t<decltype(tA)>, nax_unqual_t<decltype(tBu)>, int32_t>();
    auto sA = tA.slice(0, m0);
    auto sBg = tBg.slice(0, n0);
    auto sBu = tBu.slice(0, n0);
    op.run(sA, sBg, acc_g);
    op.run(sA, sBu, acc_u);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (ushort i = 0; i < acc_g.get_capacity(); ++i) {
        if (!acc_g.is_valid_element(i)) continue;
        auto idx = acc_g.get_multidimensional_index(i);
        int lm = int(idx[1]);
        if (lm < nt) {
            int ln = int(idx[0]);
            float sxv = sm_sx[lm];
            float g = float(acc_g[i]) * (sxv * sm_swg[ln]);
            float u = float(acc_u[i]) * (sxv * sm_swu[ln]);
            act_f16[ulong(m0 + lm) * ulong(p.n_ff) + ulong(n0 + ln)] = half(nax_q4hc_act(g, u, p.act_kind));
        }
    }
}

kernel void mtl_nax_q4hc_moe_gu_w8a8_64x64(
    device int8_t* Wg [[buffer(0)]],
    const device float* swg [[buffer(1)]],
    device int8_t* Wu [[buffer(2)]],
    const device float* swu [[buffer(3)]],
    device int8_t* x_sorted [[buffer(4)]],
    const device float* sx [[buffer(5)]],
    const device Q4hcMoeTile* tiles [[buffer(6)]],
    device half* act_f16 [[buffer(7)]],
    constant Q4hcMoeGuW8Params& p [[buffer(8)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    threadgroup float sm_sx[64];
    threadgroup float sm_swg[64];
    threadgroup float sm_swu[64];
    threadgroup half sm_y[64 * 64];
    run_q4hc_moe_gu_w8a8<64, 4>(Wg, swg, Wu, swu, x_sorted, sx, tiles, act_f16, p, tgid, tid, sm_sx, sm_swg, sm_swu, sm_y);
}

template <int BM, int BN, int SG>
static inline void run_q4hc_moe_dn_w8a8(
    device int8_t* W,
    const device float* sw,
    device int8_t* act_sorted,
    const device float* sa,
    const device float* d_wtop,
    const device int* d_exp_pairs,
    const device Q4hcMoeTile* tiles,
    device half* slots_f16,
    constant Q4hcMoeDnW8Params& p,
    uint3 tgid,
    uint tid,
    threadgroup half* sm_y,
    threadgroup float* sm_sw,
    threadgroup float* sm_wtsa,
    threadgroup int* sm_pair
) {
    Q4hcMoeTile tl = tiles[int(tgid.x)];
    int n0 = int(tgid.y) * BN;
    int exp_id = tl.e;
    int m0 = tl.m0;
    int nt = tl.nt;
    ulong exp_row = ulong(exp_id) * ulong(p.n_embd);
    device int8_t* we = W + exp_row * ulong(p.n_ff);
    const device float* swe = sw + exp_row + ulong(n0);

    for (int i = int(tid); i < BN; i += SG * 32) sm_sw[i] = swe[i];
    for (int i = int(tid); i < BM; i += SG * 32) {
        if (i < nt) {
            int r = m0 + i;
            int pr = d_exp_pairs[r];
            sm_pair[i] = pr;
            sm_wtsa[i] = d_wtop[pr] * sa[r];
        } else {
            sm_pair[i] = 0;
            sm_wtsa[i] = 0.0f;
        }
    }

    int n_pad = ((p.total_pairs + 255) & ~127);
    tensor<device int8_t, dextents<int, 2>, tensor_inline> tA(act_sorted, dextents<int, 2>(p.n_ff, n_pad));
    tensor<device int8_t, dextents<int, 2>, tensor_inline> tB(we, dextents<int, 2>(p.n_ff, p.n_embd));
    constexpr auto desc = matmul2d_descriptor(BM, BN, dynamic_extent, false, true, false, matmul2d_descriptor::mode::multiply);
    matmul2d<desc, execution_simdgroups<SG>> op;
    auto acc = op.template get_destination_cooperative_tensor<nax_unqual_t<decltype(tA)>, nax_unqual_t<decltype(tB)>, int32_t>();
    auto sA = tA.slice(0, m0);
    auto sB = tB.slice(0, n0);
    op.run(sA, sB, acc);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (ushort i = 0; i < acc.get_capacity(); ++i) {
        if (!acc.is_valid_element(i)) continue;
        auto idx = acc.get_multidimensional_index(i);
        int ln = int(idx[0]);
        int lm = int(idx[1]);
        sm_y[lm * BN + ln] = half(float(acc[i]) * (sm_wtsa[lm] * sm_sw[ln]));
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    int c4 = int(tid & 31u);
    for (int r = int(tid >> 5); r < nt; r += SG) {
        ulong dst_off = ulong(sm_pair[r]) * ulong(p.n_embd) + ulong(n0);
        reinterpret_cast<device half4*>(slots_f16 + dst_off)[c4] = reinterpret_cast<threadgroup half4*>(sm_y + r * BN)[c4];
    }
}

kernel void mtl_nax_q4hc_moe_dn_w8a8_16x128(
    device int8_t* W [[buffer(0)]],
    const device float* sw [[buffer(1)]],
    device int8_t* act_sorted [[buffer(2)]],
    const device float* sa [[buffer(3)]],
    const device float* d_wtop [[buffer(4)]],
    const device int* d_exp_pairs [[buffer(5)]],
    const device Q4hcMoeTile* tiles [[buffer(6)]],
    device half* slots_f16 [[buffer(7)]],
    constant Q4hcMoeDnW8Params& p [[buffer(8)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    threadgroup half sm_y[16 * 128];
    threadgroup float sm_sw[128];
    threadgroup float sm_wtsa[16];
    threadgroup int sm_pair[16];
    run_q4hc_moe_dn_w8a8<16, 128, 1>(W, sw, act_sorted, sa, d_wtop, d_exp_pairs, tiles, slots_f16, p, tgid, tid, sm_y, sm_sw, sm_wtsa, sm_pair);
}

kernel void mtl_nax_q4hc_moe_dn_w8a8_32x128(
    device int8_t* W [[buffer(0)]],
    const device float* sw [[buffer(1)]],
    device int8_t* act_sorted [[buffer(2)]],
    const device float* sa [[buffer(3)]],
    const device float* d_wtop [[buffer(4)]],
    const device int* d_exp_pairs [[buffer(5)]],
    const device Q4hcMoeTile* tiles [[buffer(6)]],
    device half* slots_f16 [[buffer(7)]],
    constant Q4hcMoeDnW8Params& p [[buffer(8)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    threadgroup half sm_y[32 * 128];
    threadgroup float sm_sw[128];
    threadgroup float sm_wtsa[32];
    threadgroup int sm_pair[32];
    run_q4hc_moe_dn_w8a8<32, 128, 2>(W, sw, act_sorted, sa, d_wtop, d_exp_pairs, tiles, slots_f16, p, tgid, tid, sm_y, sm_sw, sm_wtsa, sm_pair);
}

kernel void mtl_nax_q4hc_moe_dn_w8a8_16x128_4sg(
    device int8_t* W [[buffer(0)]],
    const device float* sw [[buffer(1)]],
    device int8_t* act_sorted [[buffer(2)]],
    const device float* sa [[buffer(3)]],
    const device float* d_wtop [[buffer(4)]],
    const device int* d_exp_pairs [[buffer(5)]],
    const device Q4hcMoeTile* tiles [[buffer(6)]],
    device half* slots_f16 [[buffer(7)]],
    constant Q4hcMoeDnW8Params& p [[buffer(8)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    threadgroup half sm_y[16 * 128];
    threadgroup float sm_sw[128];
    threadgroup float sm_wtsa[16];
    threadgroup int sm_pair[16];
    run_q4hc_moe_dn_w8a8<16, 128, 4>(W, sw, act_sorted, sa, d_wtop, d_exp_pairs, tiles, slots_f16, p, tgid, tid, sm_y, sm_sw, sm_wtsa, sm_pair);
}

kernel void mtl_nax_q4hc_moe_dn_w8a8_32x128_4sg(
    device int8_t* W [[buffer(0)]],
    const device float* sw [[buffer(1)]],
    device int8_t* act_sorted [[buffer(2)]],
    const device float* sa [[buffer(3)]],
    const device float* d_wtop [[buffer(4)]],
    const device int* d_exp_pairs [[buffer(5)]],
    const device Q4hcMoeTile* tiles [[buffer(6)]],
    device half* slots_f16 [[buffer(7)]],
    constant Q4hcMoeDnW8Params& p [[buffer(8)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    threadgroup half sm_y[32 * 128];
    threadgroup float sm_sw[128];
    threadgroup float sm_wtsa[32];
    threadgroup int sm_pair[32];
    run_q4hc_moe_dn_w8a8<32, 128, 4>(W, sw, act_sorted, sa, d_wtop, d_exp_pairs, tiles, slots_f16, p, tgid, tid, sm_y, sm_sw, sm_wtsa, sm_pair);
}

kernel void mtl_nax_q4hc_moe_dn_w8a8_64x128(
    device int8_t* W [[buffer(0)]],
    const device float* sw [[buffer(1)]],
    device int8_t* act_sorted [[buffer(2)]],
    const device float* sa [[buffer(3)]],
    const device float* d_wtop [[buffer(4)]],
    const device int* d_exp_pairs [[buffer(5)]],
    const device Q4hcMoeTile* tiles [[buffer(6)]],
    device half* slots_f16 [[buffer(7)]],
    constant Q4hcMoeDnW8Params& p [[buffer(8)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    threadgroup half sm_y[64 * 128];
    threadgroup float sm_sw[128];
    threadgroup float sm_wtsa[64];
    threadgroup int sm_pair[64];
    run_q4hc_moe_dn_w8a8<64, 128, 4>(W, sw, act_sorted, sa, d_wtop, d_exp_pairs, tiles, slots_f16, p, tgid, tid, sm_y, sm_sw, sm_wtsa, sm_pair);
}

kernel void mtl_nax_q4hc_moe_dn_w8a8_64x256(
    device int8_t* W [[buffer(0)]],
    const device float* sw [[buffer(1)]],
    device int8_t* act_sorted [[buffer(2)]],
    const device float* sa [[buffer(3)]],
    const device float* d_wtop [[buffer(4)]],
    const device int* d_exp_pairs [[buffer(5)]],
    const device Q4hcMoeTile* tiles [[buffer(6)]],
    device half* slots_f16 [[buffer(7)]],
    constant Q4hcMoeDnW8Params& p [[buffer(8)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    Q4hcMoeTile tl = tiles[int(tgid.x)];
    int n0 = int(tgid.y) * 256;
    int exp_id = tl.e;
    int m0 = tl.m0;
    int nt = tl.nt;
    ulong exp_row = ulong(exp_id) * ulong(p.n_embd);
    device int8_t* we = W + exp_row * ulong(p.n_ff);
    const device float* swe = sw + exp_row + ulong(n0);

    alignas(16) threadgroup half sm_y[32 * 256];
    threadgroup float sm_sw[256];
    threadgroup float sm_wtsa[64];
    threadgroup int sm_pair[64];

    sm_sw[tid] = swe[tid];
    if (tid < 64u) {
        if (int(tid) < nt) {
            int r = m0 + int(tid);
            int pr = d_exp_pairs[r];
            sm_pair[tid] = pr;
            sm_wtsa[tid] = d_wtop[pr] * sa[r];
        } else {
            sm_pair[tid] = 0;
            sm_wtsa[tid] = 0.0f;
        }
    }

    int n_pad = ((p.total_pairs + 255) & ~127);
    tensor<device int8_t, dextents<int, 2>, tensor_inline> tA(act_sorted, dextents<int, 2>(p.n_ff, n_pad));
    tensor<device int8_t, dextents<int, 2>, tensor_inline> tB(we, dextents<int, 2>(p.n_ff, p.n_embd));
    constexpr auto desc = matmul2d_descriptor(64, 256, dynamic_extent, false, true, false, matmul2d_descriptor::mode::multiply);
    matmul2d<desc, execution_simdgroups<8>> op;
    auto acc = op.template get_destination_cooperative_tensor<nax_unqual_t<decltype(tA)>, nax_unqual_t<decltype(tB)>, int32_t>();
    auto sA = tA.slice(0, m0);
    auto sB = tB.slice(0, n0);
    op.run(sA, sB, acc);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    int c8 = int(tid & 31u);
    int r0 = int(tid >> 5);
    for (int h = 0; h < 2; ++h) {
        int rb = h * 32;
        int rlim = min(32, nt - rb);
        if (rlim <= 0) break;
        for (ushort i = 0; i < acc.get_capacity(); ++i) {
            if (!acc.is_valid_element(i)) continue;
            auto idx = acc.get_multidimensional_index(i);
            int lm = int(idx[1]);
            if (lm >= rb && lm < rb + 32) {
                int ln = int(idx[0]);
                sm_y[(lm - rb) * 256 + ln] = half(float(acc[i]) * (sm_wtsa[lm] * sm_sw[ln]));
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (int r = r0; r < rlim; r += 8) {
            ulong dst_off = ulong(sm_pair[rb + r]) * ulong(p.n_embd) + ulong(n0);
            reinterpret_cast<device uint4*>(slots_f16 + dst_off)[c8] =
                reinterpret_cast<threadgroup uint4*>(sm_y + r * 256)[c8];
        }
        if (h == 0 && nt > 32) threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

struct GqaMultiQBlkDesc {
    device half* kc;
    device half* vc;
    int q_off;
    int t_blk;
    int seq_len;
    int pos0;
};

struct NaxGqaMultiParams {
    int n_head;
    int n_head_kv;
    int n_blks;
    int b_pad;
};

kernel void mtl_nax_gqa8_dh256_prefill_multi(
    device half* Qh [[buffer(0)]],
    device const GqaMultiQBlkDesc* descs [[buffer(1)]],
    device float* out [[buffer(2)]],
    constant NaxGqaMultiParams& p [[buffer(3)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    ushort lane [[thread_index_in_simdgroup]],
    ushort sg [[simdgroup_index_in_threadgroup]]
) {
    int kh = int(tgid.x);
    int bi = int(tgid.y);
    if (kh >= p.n_head_kv || bi >= p.n_blks) return;
    GqaMultiQBlkDesc d = descs[bi];
    int ng = min(8, d.seq_len - d.t_blk);
    int kv_len = d.pos0 + d.seq_len;
    int max_end_tok = d.pos0 + d.t_blk + ng;
    const float kLog2E = 1.4426950408889634f;
    const float scale_l2 = 0.0625f * kLog2E;
    size_t stride_q = size_t(p.n_head) * 256ul;
    size_t stride_kv = size_t(p.n_head_kv) * 256ul;

    threadgroup half sm_kv[32 * 256];
    threadgroup NaxQsaSP64 sm_sp;
    threadgroup float sm_m[64];
    threadgroup float sm_l[64];
    threadgroup float sm_eo[64];
    threadgroup int sm_any[8];
    threadgroup int sm_vneed[8];

    if (tid < 64u) {
        sm_m[tid] = -1e30f;
        sm_l[tid] = 0.0f;
        sm_eo[tid] = 1.0f;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    device half* Qh_kh = Qh + size_t(kh) * size_t(p.b_pad) * 2048ul;
    tensor<device half, dextents<int, 2>, tensor_inline> tQ(Qh_kh, dextents<int, 2>(256, p.b_pad * 8));
    auto sQ = tQ.slice(0, (d.q_off + d.t_blk) * 8);
    tensor<threadgroup half, dextents<int, 2>, tensor_inline> tKV_sm(sm_kv, dextents<int, 2>(256, 32));
    tensor<device half, dextents<int, 2>, tensor_inline> tK_dev(d.kc, dextents<int, 2>(int(stride_kv), kv_len));
    tensor<device half, dextents<int, 2>, tensor_inline> tV_dev(d.vc, dextents<int, 2>(int(stride_kv), kv_len));
    tensor<threadgroup float, dextents<int, 2>, tensor_inline> tS32(sm_sp.s, dextents<int, 2>(32, 64));
    tensor<threadgroup half, dextents<int, 2>, tensor_inline> tP32(sm_sp.p, dextents<int, 2>(32, 64));
    threadgroup float* sm_s64 = reinterpret_cast<threadgroup float*>(sm_kv);
    threadgroup half* sm_p64 = reinterpret_cast<threadgroup half*>(sm_kv);
    tensor<threadgroup float, dextents<int, 2>, tensor_inline> tS64(sm_s64, dextents<int, 2>(64, 64));
    tensor<threadgroup half, dextents<int, 2>, tensor_inline> tP64(sm_p64, dextents<int, 2>(64, 64));

    constexpr auto desc_qk64 = matmul2d_descriptor(64, 64, 256, false, true, false, matmul2d_descriptor::mode::multiply);
    constexpr auto desc_pv64 = matmul2d_descriptor(64, 128, 64, false, false, false, matmul2d_descriptor::mode::multiply_accumulate);
    constexpr auto desc_qk32 = matmul2d_descriptor(64, 32, 256, false, true, false, matmul2d_descriptor::mode::multiply);
    constexpr auto desc_pv32 = matmul2d_descriptor(64, 128, 32, false, false, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc_qk64, execution_simdgroups<8>> op_qk64;
    matmul2d<desc_pv64, execution_simdgroups<8>> op_pv64;
    matmul2d<desc_qk32, execution_simdgroups<8>> op_qk32;
    matmul2d<desc_pv32, execution_simdgroups<8>> op_pv32;

    auto running0 = op_pv32.template get_destination_cooperative_tensor<nax_unqual_t<decltype(tP32)>, nax_unqual_t<decltype(tV_dev)>, float>();
    auto running1 = op_pv32.template get_destination_cooperative_tensor<nax_unqual_t<decltype(tP32)>, nax_unqual_t<decltype(tV_dev)>, float>();
    for (ushort e = 0; e < running0.get_capacity(); ++e) {
        if (running0.is_valid_element(e)) running0[e] = 0.0f;
        if (running1.is_valid_element(e)) running1[e] = 0.0f;
    }

    int rbase = int(sg) * 8;
    int sg_m = int(sg);
    int q_lim_sg = d.pos0 + d.t_blk + sg_m;
    bool sg_valid = (sg_m < ng);
    int full_end = min(max_end_tok, kv_len) & ~63;

    for (int idx = 0; idx < full_end; idx += 64) {
        auto acc_s = op_qk64.template get_destination_cooperative_tensor<nax_unqual_t<decltype(sQ)>, nax_unqual_t<decltype(tK_dev)>, float>();
        auto sK = tK_dev.slice(kh * 256, idx);
        op_qk64.run(sQ, sK, acc_s);
        acc_s.store(tS64);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        int ks0 = idx + int(lane);
        int ks1 = idx + int(lane) + 32;
        bool ok0 = sg_valid && (ks0 <= q_lim_sg);
        bool ok1 = sg_valid && (ks1 <= q_lim_sg);
        bool local_rescale = false;
        bool local_vneed = false;
        half p0_reg[8];
        half p1_reg[8];
        for (int r = 0; r < 8; ++r) {
            int qr = rbase + r;
            float sc0 = ok0 ? (sm_s64[qr * 64 + int(lane)] * scale_l2) : -1e30f;
            float sc1 = ok1 ? (sm_s64[qr * 64 + int(lane) + 32] * scale_l2) : -1e30f;
            float row_m = simd_max(fmax(sc0, sc1));
            float old_m = sm_m[qr];
            float new_m = fmax(old_m, row_m);
            bool need = sg_valid && (row_m > -1e29f) && (row_m >= new_m - 24.0f);
            if (need) {
                local_vneed = true;
                float alpha = (old_m > -1e29f) ? ((new_m > old_m) ? exp2(old_m - new_m) : 1.0f) : 0.0f;
                if (old_m > -1e29f && new_m > old_m) local_rescale = true;
                float pv0 = (ok0 && sc0 >= new_m - 24.0f) ? exp2(sc0 - new_m) : 0.0f;
                float pv1 = (ok1 && sc1 >= new_m - 24.0f) ? exp2(sc1 - new_m) : 0.0f;
                float row_l = simd_sum(pv0 + pv1);
                p0_reg[r] = half(pv0);
                p1_reg[r] = half(pv1);
                if (lane == 0u) {
                    sm_eo[qr] = (old_m > -1e29f) ? alpha : 1.0f;
                    sm_m[qr] = new_m;
                    sm_l[qr] = sm_l[qr] * alpha + row_l;
                }
            } else {
                p0_reg[r] = 0.0h;
                p1_reg[r] = 0.0h;
                if (lane == 0u) sm_eo[qr] = 1.0f;
            }
        }
        if (lane == 0u) {
            sm_any[sg] = local_rescale ? 1 : 0;
            sm_vneed[sg] = local_vneed ? 1 : 0;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if ((sm_vneed[0] | sm_vneed[1] | sm_vneed[2] | sm_vneed[3] | sm_vneed[4] | sm_vneed[5] | sm_vneed[6] | sm_vneed[7]) == 0) continue;
        for (int r = 0; r < 8; ++r) {
            sm_p64[(rbase + r) * 64 + int(lane)] = p0_reg[r];
            sm_p64[(rbase + r) * 64 + int(lane) + 32] = p1_reg[r];
        }
        if ((sm_any[0] | sm_any[1] | sm_any[2] | sm_any[3] | sm_any[4] | sm_any[5] | sm_any[6] | sm_any[7]) != 0) {
            for (ushort e = 0; e < running0.get_capacity(); ++e) {
                if (!running0.is_valid_element(e)) continue;
                float eo = sm_eo[int(running0.get_multidimensional_index(e)[1])];
                running0[e] *= eo;
                running1[e] *= eo;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        auto sV0 = tV_dev.slice(kh * 256, idx);
        auto sV1 = tV_dev.slice(kh * 256 + 128, idx);
        op_pv64.run(tP64, sV0, running0);
        op_pv64.run(tP64, sV1, running1);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    for (int idx = full_end; idx < max_end_tok; idx += 32) {
        int n_kv = min(32, max_end_tok - idx);
        for (int li = int(tid); li < 32 * 32; li += 256) {
            int j = li >> 5;
            int d8 = li & 31;
            threadgroup uint4* dk = reinterpret_cast<threadgroup uint4*>(sm_kv + j * 256 + d8 * 8);
            dk[0] = (j < n_kv) ? *reinterpret_cast<const device uint4*>(d.kc + size_t(idx + j) * stride_kv + size_t(kh) * 256ul + ulong(d8 * 8)) : uint4(0u);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        auto acc_s = op_qk32.template get_destination_cooperative_tensor<nax_unqual_t<decltype(sQ)>, nax_unqual_t<decltype(tKV_sm)>, float>();
        op_qk32.run(sQ, tKV_sm, acc_s);
        acc_s.store(tS32);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        int ks = (int(lane) < n_kv) ? (idx + int(lane)) : -1;
        bool ok = sg_valid && (ks >= 0) && (ks <= q_lim_sg);
        bool local_rescale = false;
        bool local_vneed = false;
        half p_reg[8];
        for (int r = 0; r < 8; ++r) {
            int qr = rbase + r;
            float sc_l2 = ok ? (sm_sp.s[qr * 32 + int(lane)] * scale_l2) : -1e30f;
            float row_m = simd_max(sc_l2);
            float old_m = sm_m[qr];
            float new_m = fmax(old_m, row_m);
            bool need = sg_valid && (row_m > -1e29f) && (row_m >= new_m - 24.0f);
            if (need) {
                local_vneed = true;
                float alpha = (old_m > -1e29f) ? ((new_m > old_m) ? exp2(old_m - new_m) : 1.0f) : 0.0f;
                if (old_m > -1e29f && new_m > old_m) local_rescale = true;
                float pv = (ok && sc_l2 >= new_m - 24.0f) ? exp2(sc_l2 - new_m) : 0.0f;
                float row_l = simd_sum(pv);
                p_reg[r] = half(pv);
                if (lane == 0u) {
                    sm_eo[qr] = (old_m > -1e29f) ? alpha : 1.0f;
                    sm_m[qr] = new_m;
                    sm_l[qr] = sm_l[qr] * alpha + row_l;
                }
            } else {
                p_reg[r] = 0.0h;
                if (lane == 0u) sm_eo[qr] = 1.0f;
            }
        }
        if (lane == 0u) {
            sm_any[sg] = local_rescale ? 1 : 0;
            sm_vneed[sg] = local_vneed ? 1 : 0;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if ((sm_vneed[0] | sm_vneed[1] | sm_vneed[2] | sm_vneed[3] | sm_vneed[4] | sm_vneed[5] | sm_vneed[6] | sm_vneed[7]) == 0) continue;
        for (int r = 0; r < 8; ++r) sm_sp.p[(rbase + r) * 32 + int(lane)] = p_reg[r];
        if ((sm_any[0] | sm_any[1] | sm_any[2] | sm_any[3] | sm_any[4] | sm_any[5] | sm_any[6] | sm_any[7]) != 0) {
            for (ushort e = 0; e < running0.get_capacity(); ++e) {
                if (!running0.is_valid_element(e)) continue;
                float eo = sm_eo[int(running0.get_multidimensional_index(e)[1])];
                running0[e] *= eo;
                running1[e] *= eo;
            }
        }
        for (int li = int(tid); li < 32 * 32; li += 256) {
            int j = li >> 5;
            int d8 = li & 31;
            threadgroup uint4* dv = reinterpret_cast<threadgroup uint4*>(sm_kv + j * 256 + d8 * 8);
            dv[0] = (j < n_kv) ? *reinterpret_cast<const device uint4*>(d.vc + size_t(idx + j) * stride_kv + size_t(kh) * 256ul + ulong(d8 * 8)) : uint4(0u);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        auto sV0 = tKV_sm.slice(0, 0);
        auto sV1 = tKV_sm.slice(128, 0);
        op_pv32.run(tP32, sV0, running0);
        op_pv32.run(tP32, sV1, running1);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    for (ushort e = 0; e < running0.get_capacity(); ++e) {
        if (!running0.is_valid_element(e)) continue;
        auto idx = running0.get_multidimensional_index(e);
        int d_col = int(idx[0]);
        int qr = int(idx[1]);
        int m = qr >> 3;
        if (m < ng) {
            int h = kh * 8 + (qr & 7);
            float inv_l = (sm_l[qr] > 0.0f) ? (1.0f / sm_l[qr]) : 0.0f;
            size_t base_o = size_t(d.q_off + d.t_blk + m) * stride_q + size_t(h) * 256ul;
            out[base_o + ulong(d_col)] = running0[e] * inv_l;
            out[base_o + ulong(128 + d_col)] = running1[e] * inv_l;
        }
    }
}

struct Q4hcMoeAheadGuParams {
    int n_ff;
    int k_dim;
    int topk;
    int act_kind;
    int total_pairs;
    int pad0;
    int pad1;
    int pad2;
};

struct Q4hcMoeAheadDnParams {
    int n_embd;
    int n_ff;
    int total_pairs;
    int pad0;
};

static inline half4 qsa_q4_nib_m8_h4(uint w) {
    half2 h0 = as_type<half2>((w & 0x000f000fu) | 0x64006400u);
    half2 h1 = as_type<half2>(((w >> 8) & 0x000f000fu) | 0x64006400u);
    return half4(h0.x, h1.x, h0.y, h1.y) - half4(1032.0h);
}

template <int KF, int KA>
static inline void run_moe_gu_ahead_q4(
    const device uchar* tbase_g,
    const device uchar* tbase_u,
    const device half* Xh,
    const uint x_off[4][2],
    device half* act_sorted,
    int nblk,
    int m0,
    int nt,
    int col_base,
    int sg_half,
    int n_ff,
    int act_kind,
    short2 sc,
    ushort lane
) {
    int cy = int(sc.y);
    ulong q_off = ulong(lane) * 16ul + ulong(sg_half) * 8ul;
    ulong d_off = 512ul + ulong(cy) * 8ul + ulong(sg_half) * 4ul;
    constexpr auto desc = matmul2d_descriptor(16, 32, 16, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroup> op;
    auto ct_a = op.template get_left_input_cooperative_tensor<half, half, float>();
    auto ct_b = op.template get_right_input_cooperative_tensor<half, half, float>();
    auto c0 = op.template get_destination_cooperative_tensor<nax_unqual_t<decltype(ct_a)>, nax_unqual_t<decltype(ct_b)>, float>();
    auto c1 = op.template get_destination_cooperative_tensor<nax_unqual_t<decltype(ct_a)>, nax_unqual_t<decltype(ct_b)>, float>();
    auto c2 = op.template get_destination_cooperative_tensor<nax_unqual_t<decltype(ct_a)>, nax_unqual_t<decltype(ct_b)>, float>();
    auto c3 = op.template get_destination_cooperative_tensor<nax_unqual_t<decltype(ct_a)>, nax_unqual_t<decltype(ct_b)>, float>();
    #pragma unroll
    for (ushort e = 0; e < 16; ++e) {
        c0[e] = 0.0f;
        if constexpr (KF > 1) c1[e] = 0.0f;
        if constexpr (KF > 2) c2[e] = 0.0f;
        if constexpr (KF > 3) c3[e] = 0.0f;
    }

    uint2 wvg[KA];
    half2 dwg[KA];
    uint2 wvu[KA];
    half2 dwu[KA];
    #pragma unroll
    for (int a = 0; a < KA; ++a) {
        if (a < nblk) {
            const device uchar* bpg = tbase_g + ulong(a) * 576ul;
            const device uchar* bpu = tbase_u + ulong(a) * 576ul;
            wvg[a] = *reinterpret_cast<const device uint2*>(bpg + q_off);
            dwg[a] = *reinterpret_cast<const device half2*>(bpg + d_off);
            wvu[a] = *reinterpret_cast<const device uint2*>(bpu + q_off);
            dwu[a] = *reinterpret_cast<const device half2*>(bpu + d_off);
        }
    }

    for (int b = 0; b < nblk; ++b) {
        uint2 cg_w = wvg[0];
        half2 cg_d = dwg[0];
        uint2 cu_w = wvu[0];
        half2 cu_d = dwu[0];
        #pragma unroll
        for (int a = 0; a + 1 < KA; ++a) {
            wvg[a] = wvg[a + 1];
            dwg[a] = dwg[a + 1];
            wvu[a] = wvu[a + 1];
            dwu[a] = dwu[a + 1];
        }
        uint w[4] = {cg_w.x, cg_w.y, cu_w.x, cu_w.y};
        half d[4] = {cg_d.x, cg_d.y, cu_d.x, cu_d.y};

        uint k0 = uint(b) * 32u;
        half4 a0 = *reinterpret_cast<const device half4*>(Xh + ulong(x_off[0][0] + k0));
        half4 a1 = *reinterpret_cast<const device half4*>(Xh + ulong(x_off[0][1] + k0));

        half4 dv[4];
        #pragma unroll
        for (int q = 0; q < 4; ++q) {
            dv[q] = half4(d[q]);
            half4 lo = qsa_q4_nib_m8_h4(w[q]) * dv[q];
            ct_b[q * 4 + 0] = lo.x; ct_b[q * 4 + 1] = lo.y; ct_b[q * 4 + 2] = lo.z; ct_b[q * 4 + 3] = lo.w;
        }
        ct_a[0] = a0.x; ct_a[1] = a0.y; ct_a[2] = a0.z; ct_a[3] = a0.w;
        ct_a[4] = a1.x; ct_a[5] = a1.y; ct_a[6] = a1.z; ct_a[7] = a1.w;
        op.run(ct_a, ct_b, c0);
        if constexpr (KF > 1) {
            a0 = *reinterpret_cast<const device half4*>(Xh + ulong(x_off[1][0] + k0));
            a1 = *reinterpret_cast<const device half4*>(Xh + ulong(x_off[1][1] + k0));
            ct_a[0] = a0.x; ct_a[1] = a0.y; ct_a[2] = a0.z; ct_a[3] = a0.w;
            ct_a[4] = a1.x; ct_a[5] = a1.y; ct_a[6] = a1.z; ct_a[7] = a1.w;
            op.run(ct_a, ct_b, c1);
        }
        if constexpr (KF > 2) {
            a0 = *reinterpret_cast<const device half4*>(Xh + ulong(x_off[2][0] + k0));
            a1 = *reinterpret_cast<const device half4*>(Xh + ulong(x_off[2][1] + k0));
            ct_a[0] = a0.x; ct_a[1] = a0.y; ct_a[2] = a0.z; ct_a[3] = a0.w;
            ct_a[4] = a1.x; ct_a[5] = a1.y; ct_a[6] = a1.z; ct_a[7] = a1.w;
            op.run(ct_a, ct_b, c2);
        }
        if constexpr (KF > 3) {
            a0 = *reinterpret_cast<const device half4*>(Xh + ulong(x_off[3][0] + k0));
            a1 = *reinterpret_cast<const device half4*>(Xh + ulong(x_off[3][1] + k0));
            ct_a[0] = a0.x; ct_a[1] = a0.y; ct_a[2] = a0.z; ct_a[3] = a0.w;
            ct_a[4] = a1.x; ct_a[5] = a1.y; ct_a[6] = a1.z; ct_a[7] = a1.w;
            op.run(ct_a, ct_b, c3);
        }

        if (b + KA < nblk) {
            const device uchar* bpg = tbase_g + ulong(b + KA) * 576ul;
            wvg[KA - 1] = *reinterpret_cast<const device uint2*>(bpg + q_off);
            dwg[KA - 1] = *reinterpret_cast<const device half2*>(bpg + d_off);
        }

        uint k1 = k0 + 16u;
        a0 = *reinterpret_cast<const device half4*>(Xh + ulong(x_off[0][0] + k1));
        a1 = *reinterpret_cast<const device half4*>(Xh + ulong(x_off[0][1] + k1));

        #pragma unroll
        for (int q = 0; q < 4; ++q) {
            half4 hi = qsa_q4_nib_m8_h4(w[q] >> 4) * dv[q];
            ct_b[q * 4 + 0] = hi.x; ct_b[q * 4 + 1] = hi.y; ct_b[q * 4 + 2] = hi.z; ct_b[q * 4 + 3] = hi.w;
        }
        ct_a[0] = a0.x; ct_a[1] = a0.y; ct_a[2] = a0.z; ct_a[3] = a0.w;
        ct_a[4] = a1.x; ct_a[5] = a1.y; ct_a[6] = a1.z; ct_a[7] = a1.w;
        op.run(ct_a, ct_b, c0);
        if constexpr (KF > 1) {
            a0 = *reinterpret_cast<const device half4*>(Xh + ulong(x_off[1][0] + k1));
            a1 = *reinterpret_cast<const device half4*>(Xh + ulong(x_off[1][1] + k1));
            ct_a[0] = a0.x; ct_a[1] = a0.y; ct_a[2] = a0.z; ct_a[3] = a0.w;
            ct_a[4] = a1.x; ct_a[5] = a1.y; ct_a[6] = a1.z; ct_a[7] = a1.w;
            op.run(ct_a, ct_b, c1);
        }
        if constexpr (KF > 2) {
            a0 = *reinterpret_cast<const device half4*>(Xh + ulong(x_off[2][0] + k1));
            a1 = *reinterpret_cast<const device half4*>(Xh + ulong(x_off[2][1] + k1));
            ct_a[0] = a0.x; ct_a[1] = a0.y; ct_a[2] = a0.z; ct_a[3] = a0.w;
            ct_a[4] = a1.x; ct_a[5] = a1.y; ct_a[6] = a1.z; ct_a[7] = a1.w;
            op.run(ct_a, ct_b, c2);
        }
        if constexpr (KF > 3) {
            a0 = *reinterpret_cast<const device half4*>(Xh + ulong(x_off[3][0] + k1));
            a1 = *reinterpret_cast<const device half4*>(Xh + ulong(x_off[3][1] + k1));
            ct_a[0] = a0.x; ct_a[1] = a0.y; ct_a[2] = a0.z; ct_a[3] = a0.w;
            ct_a[4] = a1.x; ct_a[5] = a1.y; ct_a[6] = a1.z; ct_a[7] = a1.w;
            op.run(ct_a, ct_b, c3);
        }

        if (b + KA < nblk) {
            const device uchar* bpu = tbase_u + ulong(b + KA) * 576ul;
            wvu[KA - 1] = *reinterpret_cast<const device uint2*>(bpu + q_off);
            dwu[KA - 1] = *reinterpret_cast<const device half2*>(bpu + d_off);
        }
    }

    auto store_frag = [&](int fi, thread auto& c) {
        int r0 = fi * 16 + int(sc.y);
        if (r0 < nt) {
            ulong base = ulong(m0 + r0) * ulong(n_ff) + ulong(col_base + int(sc.x));
            *reinterpret_cast<device half4*>(act_sorted + base) = half4(
                half(nax_q4hc_act(c[0], c[8], act_kind)),
                half(nax_q4hc_act(c[1], c[9], act_kind)),
                half(nax_q4hc_act(c[2], c[10], act_kind)),
                half(nax_q4hc_act(c[3], c[11], act_kind)));
        }
        int r1 = r0 + 8;
        if (r1 < nt) {
            ulong base = ulong(m0 + r1) * ulong(n_ff) + ulong(col_base + int(sc.x));
            *reinterpret_cast<device half4*>(act_sorted + base) = half4(
                half(nax_q4hc_act(c[4], c[12], act_kind)),
                half(nax_q4hc_act(c[5], c[13], act_kind)),
                half(nax_q4hc_act(c[6], c[14], act_kind)),
                half(nax_q4hc_act(c[7], c[15], act_kind)));
        }
    };
    store_frag(0, c0);
    if constexpr (KF > 1) store_frag(1, c1);
    if constexpr (KF > 2) store_frag(2, c2);
    if constexpr (KF > 3) store_frag(3, c3);
}

kernel void mtl_nax_llm_moe_gu_act_ahead_q4_tp(
    const device uchar* w_gate_exps [[buffer(0)]],
    const device uchar* w_up_exps [[buffer(1)]],
    const device half* Xh [[buffer(2)]],
    const device int* d_exp_pairs [[buffer(3)]],
    const device Q4hcMoeTile* tiles [[buffer(4)]],
    const device uint* indirect [[buffer(5)]],
    device half* act_sorted [[buffer(6)]],
    constant Q4hcMoeAheadGuParams& p [[buffer(7)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    ushort lane [[thread_index_in_simdgroup]],
    ushort sg [[simdgroup_index_in_threadgroup]]
) {
    int tile = int(tgid.y);
    if (tile >= int(indirect[0])) return;
    Q4hcMoeTile tl = tiles[tile];
    int eid = tl.e;
    int m0 = tl.m0;
    int nt = tl.nt;
    if (nt <= 0) return;
    int sg_half = int(sg & 1u);
    int n_tile = int(tgid.x) * 2 + int(sg >> 1);
    int col_base = n_tile * 32 + sg_half * 16;
    if (col_base >= p.n_ff) return;
    int nblk = p.k_dim >> 5;
    int n_tiles_ff = p.n_ff >> 5;
    ulong tile_bytes = ulong(nblk) * 576ul;
    ulong exp_off = (ulong(eid) * ulong(n_tiles_ff) + ulong(n_tile)) * tile_bytes;
    const device uchar* tbase_g = w_gate_exps + exp_off;
    const device uchar* tbase_u = w_up_exps + exp_off;
    short2 sc = nax_coord(lane);
    int m_frags = (nt + 15) >> 4;
    uint x_off[4][2];
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        #pragma unroll
        for (int h = 0; h < 2; ++h) {
            if (i < m_frags) {
                int sr = m0 + min(i * 16 + int(sc.y) + h * 8, nt - 1);
                int tok = d_exp_pairs[sr] / p.topk;
                x_off[i][h] = uint(tok) * uint(p.k_dim) + uint(sc.x);
            } else {
                x_off[i][h] = 0u;
            }
        }
    }
    if (m_frags <= 1) {
        run_moe_gu_ahead_q4<1, 3>(tbase_g, tbase_u, Xh, x_off, act_sorted, nblk, m0, nt, col_base, sg_half, p.n_ff, p.act_kind, sc, lane);
    } else if (m_frags == 2) {
        run_moe_gu_ahead_q4<2, 3>(tbase_g, tbase_u, Xh, x_off, act_sorted, nblk, m0, nt, col_base, sg_half, p.n_ff, p.act_kind, sc, lane);
    } else if (m_frags == 3) {
        run_moe_gu_ahead_q4<3, 2>(tbase_g, tbase_u, Xh, x_off, act_sorted, nblk, m0, nt, col_base, sg_half, p.n_ff, p.act_kind, sc, lane);
    } else {
        run_moe_gu_ahead_q4<4, 2>(tbase_g, tbase_u, Xh, x_off, act_sorted, nblk, m0, nt, col_base, sg_half, p.n_ff, p.act_kind, sc, lane);
    }
}

template <int KF, int KA>
static inline void run_moe_dn_ahead_q4(
    const device uchar* tbase,
    const device half* act_sorted,
    const device int* d_exp_pairs,
    const device float* d_wtop,
    device half* slots_f16,
    int nblk,
    int m0,
    int nt,
    int n_ff,
    int row_base,
    int n_embd,
    short2 sc,
    ushort lane
) {
    int cy = int(sc.y);
    uint u_nff = uint(n_ff);
    uint u_scx = uint(sc.x);
    uint x_off[4][2];
    #pragma unroll
    for (int i = 0; i < KF; ++i) {
        x_off[i][0] = uint(m0 + min(i * 16 + cy, nt - 1)) * u_nff + u_scx;
        x_off[i][1] = uint(m0 + min(i * 16 + cy + 8, nt - 1)) * u_nff + u_scx;
    }
    constexpr auto desc = matmul2d_descriptor(16, 32, 16, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroup> op;
    auto ct_a = op.template get_left_input_cooperative_tensor<half, half, float>();
    auto ct_b = op.template get_right_input_cooperative_tensor<half, half, float>();
    auto c0 = op.template get_destination_cooperative_tensor<nax_unqual_t<decltype(ct_a)>, nax_unqual_t<decltype(ct_b)>, float>();
    auto c1 = op.template get_destination_cooperative_tensor<nax_unqual_t<decltype(ct_a)>, nax_unqual_t<decltype(ct_b)>, float>();
    auto c2 = op.template get_destination_cooperative_tensor<nax_unqual_t<decltype(ct_a)>, nax_unqual_t<decltype(ct_b)>, float>();
    auto c3 = op.template get_destination_cooperative_tensor<nax_unqual_t<decltype(ct_a)>, nax_unqual_t<decltype(ct_b)>, float>();
    #pragma unroll
    for (ushort e = 0; e < 16; ++e) {
        c0[e] = 0.0f;
        if constexpr (KF > 1) c1[e] = 0.0f;
        if constexpr (KF > 2) c2[e] = 0.0f;
        if constexpr (KF > 3) c3[e] = 0.0f;
    }

    uint4 wv[KA];
    half4 dw[KA];
    #pragma unroll
    for (int a = 0; a < KA; ++a) {
        if (a < nblk) {
            const device uchar* bp = tbase + ulong(a) * 576ul;
            wv[a] = reinterpret_cast<const device uint4*>(bp)[lane];
            dw[a] = reinterpret_cast<const device half4*>(bp + 512ul)[cy];
        }
    }

    for (int b = 0; b < nblk; ++b) {
        uint4 cw = wv[0];
        half4 cd = dw[0];
        #pragma unroll
        for (int a = 0; a + 1 < KA; ++a) {
            wv[a] = wv[a + 1];
            dw[a] = dw[a + 1];
        }
        uint w[4] = {cw.x, cw.y, cw.z, cw.w};
        half d[4] = {cd.x, cd.y, cd.z, cd.w};

        uint k0 = uint(b) * 32u;
        half4 a0 = *reinterpret_cast<const device half4*>(act_sorted + ulong(x_off[0][0] + k0));
        half4 a1 = *reinterpret_cast<const device half4*>(act_sorted + ulong(x_off[0][1] + k0));

        half4 dv[4];
        #pragma unroll
        for (int q = 0; q < 4; ++q) {
            dv[q] = half4(d[q]);
            half4 lo = qsa_q4_nib_m8_h4(w[q]) * dv[q];
            ct_b[q * 4 + 0] = lo.x; ct_b[q * 4 + 1] = lo.y; ct_b[q * 4 + 2] = lo.z; ct_b[q * 4 + 3] = lo.w;
        }
        ct_a[0] = a0.x; ct_a[1] = a0.y; ct_a[2] = a0.z; ct_a[3] = a0.w;
        ct_a[4] = a1.x; ct_a[5] = a1.y; ct_a[6] = a1.z; ct_a[7] = a1.w;
        op.run(ct_a, ct_b, c0);
        if constexpr (KF > 1) {
            a0 = *reinterpret_cast<const device half4*>(act_sorted + ulong(x_off[1][0] + k0));
            a1 = *reinterpret_cast<const device half4*>(act_sorted + ulong(x_off[1][1] + k0));
            ct_a[0] = a0.x; ct_a[1] = a0.y; ct_a[2] = a0.z; ct_a[3] = a0.w;
            ct_a[4] = a1.x; ct_a[5] = a1.y; ct_a[6] = a1.z; ct_a[7] = a1.w;
            op.run(ct_a, ct_b, c1);
        }
        if constexpr (KF > 2) {
            a0 = *reinterpret_cast<const device half4*>(act_sorted + ulong(x_off[2][0] + k0));
            a1 = *reinterpret_cast<const device half4*>(act_sorted + ulong(x_off[2][1] + k0));
            ct_a[0] = a0.x; ct_a[1] = a0.y; ct_a[2] = a0.z; ct_a[3] = a0.w;
            ct_a[4] = a1.x; ct_a[5] = a1.y; ct_a[6] = a1.z; ct_a[7] = a1.w;
            op.run(ct_a, ct_b, c2);
        }
        if constexpr (KF > 3) {
            a0 = *reinterpret_cast<const device half4*>(act_sorted + ulong(x_off[3][0] + k0));
            a1 = *reinterpret_cast<const device half4*>(act_sorted + ulong(x_off[3][1] + k0));
            ct_a[0] = a0.x; ct_a[1] = a0.y; ct_a[2] = a0.z; ct_a[3] = a0.w;
            ct_a[4] = a1.x; ct_a[5] = a1.y; ct_a[6] = a1.z; ct_a[7] = a1.w;
            op.run(ct_a, ct_b, c3);
        }

        if (b + KA < nblk) {
            const device uchar* bpn = tbase + ulong(b + KA) * 576ul;
            wv[KA - 1] = reinterpret_cast<const device uint4*>(bpn)[lane];
            dw[KA - 1] = reinterpret_cast<const device half4*>(bpn + 512ul)[cy];
        }

        uint k1 = k0 + 16u;
        a0 = *reinterpret_cast<const device half4*>(act_sorted + ulong(x_off[0][0] + k1));
        a1 = *reinterpret_cast<const device half4*>(act_sorted + ulong(x_off[0][1] + k1));

        #pragma unroll
        for (int q = 0; q < 4; ++q) {
            half4 hi = qsa_q4_nib_m8_h4(w[q] >> 4) * dv[q];
            ct_b[q * 4 + 0] = hi.x; ct_b[q * 4 + 1] = hi.y; ct_b[q * 4 + 2] = hi.z; ct_b[q * 4 + 3] = hi.w;
        }
        ct_a[0] = a0.x; ct_a[1] = a0.y; ct_a[2] = a0.z; ct_a[3] = a0.w;
        ct_a[4] = a1.x; ct_a[5] = a1.y; ct_a[6] = a1.z; ct_a[7] = a1.w;
        op.run(ct_a, ct_b, c0);
        if constexpr (KF > 1) {
            a0 = *reinterpret_cast<const device half4*>(act_sorted + ulong(x_off[1][0] + k1));
            a1 = *reinterpret_cast<const device half4*>(act_sorted + ulong(x_off[1][1] + k1));
            ct_a[0] = a0.x; ct_a[1] = a0.y; ct_a[2] = a0.z; ct_a[3] = a0.w;
            ct_a[4] = a1.x; ct_a[5] = a1.y; ct_a[6] = a1.z; ct_a[7] = a1.w;
            op.run(ct_a, ct_b, c1);
        }
        if constexpr (KF > 2) {
            a0 = *reinterpret_cast<const device half4*>(act_sorted + ulong(x_off[2][0] + k1));
            a1 = *reinterpret_cast<const device half4*>(act_sorted + ulong(x_off[2][1] + k1));
            ct_a[0] = a0.x; ct_a[1] = a0.y; ct_a[2] = a0.z; ct_a[3] = a0.w;
            ct_a[4] = a1.x; ct_a[5] = a1.y; ct_a[6] = a1.z; ct_a[7] = a1.w;
            op.run(ct_a, ct_b, c2);
        }
        if constexpr (KF > 3) {
            a0 = *reinterpret_cast<const device half4*>(act_sorted + ulong(x_off[3][0] + k1));
            a1 = *reinterpret_cast<const device half4*>(act_sorted + ulong(x_off[3][1] + k1));
            ct_a[0] = a0.x; ct_a[1] = a0.y; ct_a[2] = a0.z; ct_a[3] = a0.w;
            ct_a[4] = a1.x; ct_a[5] = a1.y; ct_a[6] = a1.z; ct_a[7] = a1.w;
            op.run(ct_a, ct_b, c3);
        }
    }

    auto store_frag = [&](int fi, thread auto& c) {
        int r0 = fi * 16 + cy;
        if (r0 < nt) {
            int pr = d_exp_pairs[m0 + r0];
            float wt = d_wtop[pr];
            ulong base = ulong(pr) * ulong(n_embd) + ulong(row_base);
            *reinterpret_cast<device half4*>(slots_f16 + base + ulong(sc.x)) = half4(
                half(c[0] * wt), half(c[1] * wt), half(c[2] * wt), half(c[3] * wt));
            *reinterpret_cast<device half4*>(slots_f16 + base + ulong(16 + sc.x)) = half4(
                half(c[8] * wt), half(c[9] * wt), half(c[10] * wt), half(c[11] * wt));
        }
        int r1 = r0 + 8;
        if (r1 < nt) {
            int pr = d_exp_pairs[m0 + r1];
            float wt = d_wtop[pr];
            ulong base = ulong(pr) * ulong(n_embd) + ulong(row_base);
            *reinterpret_cast<device half4*>(slots_f16 + base + ulong(sc.x)) = half4(
                half(c[4] * wt), half(c[5] * wt), half(c[6] * wt), half(c[7] * wt));
            *reinterpret_cast<device half4*>(slots_f16 + base + ulong(16 + sc.x)) = half4(
                half(c[12] * wt), half(c[13] * wt), half(c[14] * wt), half(c[15] * wt));
        }
    };
    store_frag(0, c0);
    if constexpr (KF > 1) store_frag(1, c1);
    if constexpr (KF > 2) store_frag(2, c2);
    if constexpr (KF > 3) store_frag(3, c3);
}

template <int SG_N>
static inline void dispatch_moe_dn_ahead_q4(
    const device uchar* w_down_exps,
    const device half* act_sorted,
    const device float* d_wtop,
    const device int* d_exp_pairs,
    const device Q4hcMoeTile* tiles,
    const device uint* indirect,
    device half* slots_f16,
    constant Q4hcMoeAheadDnParams& p,
    uint2 tgid,
    ushort lane,
    ushort sg
) {
    int tile = int(tgid.y);
    if (tile >= int(indirect[0])) return;
    Q4hcMoeTile tl = tiles[tile];
    int eid = tl.e;
    int m0 = tl.m0;
    int nt = tl.nt;
    if (nt <= 0) return;
    int n_tile = int(tgid.x) * SG_N + int(sg);
    int row_base = n_tile * 32;
    if (row_base >= p.n_embd) return;
    int nblk = p.n_ff >> 5;
    int n_tiles_e = p.n_embd >> 5;
    ulong tile_bytes = ulong(nblk) * 576ul;
    const device uchar* tbase = w_down_exps + (ulong(eid) * ulong(n_tiles_e) + ulong(n_tile)) * tile_bytes;
    short2 sc = nax_coord(lane);
    int m_frags = (nt + 15) >> 4;
    if (m_frags <= 1) {
        run_moe_dn_ahead_q4<1, 1>(tbase, act_sorted, d_exp_pairs, d_wtop, slots_f16, nblk, m0, nt, p.n_ff, row_base, p.n_embd, sc, lane);
    } else if (m_frags == 2) {
        run_moe_dn_ahead_q4<2, 1>(tbase, act_sorted, d_exp_pairs, d_wtop, slots_f16, nblk, m0, nt, p.n_ff, row_base, p.n_embd, sc, lane);
    } else if (m_frags == 3) {
        run_moe_dn_ahead_q4<3, 1>(tbase, act_sorted, d_exp_pairs, d_wtop, slots_f16, nblk, m0, nt, p.n_ff, row_base, p.n_embd, sc, lane);
    } else {
        run_moe_dn_ahead_q4<4, 1>(tbase, act_sorted, d_exp_pairs, d_wtop, slots_f16, nblk, m0, nt, p.n_ff, row_base, p.n_embd, sc, lane);
    }
}

kernel void mtl_nax_llm_moe_dn_ahead_n64_q4_tp(
    const device uchar* w_down_exps [[buffer(0)]],
    const device half* act_sorted [[buffer(1)]],
    const device float* d_wtop [[buffer(2)]],
    const device int* d_exp_pairs [[buffer(3)]],
    const device Q4hcMoeTile* tiles [[buffer(4)]],
    const device uint* indirect [[buffer(5)]],
    device half* slots_f16 [[buffer(6)]],
    constant Q4hcMoeAheadDnParams& p [[buffer(7)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    ushort lane [[thread_index_in_simdgroup]],
    ushort sg [[simdgroup_index_in_threadgroup]]
) {
    dispatch_moe_dn_ahead_q4<2>(w_down_exps, act_sorted, d_wtop, d_exp_pairs, tiles, indirect, slots_f16, p, tgid, lane, sg);
}

kernel void mtl_nax_llm_moe_dn_ahead_n128_q4_tp(
    const device uchar* w_down_exps [[buffer(0)]],
    const device half* act_sorted [[buffer(1)]],
    const device float* d_wtop [[buffer(2)]],
    const device int* d_exp_pairs [[buffer(3)]],
    const device Q4hcMoeTile* tiles [[buffer(4)]],
    const device uint* indirect [[buffer(5)]],
    device half* slots_f16 [[buffer(6)]],
    constant Q4hcMoeAheadDnParams& p [[buffer(7)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    ushort lane [[thread_index_in_simdgroup]],
    ushort sg [[simdgroup_index_in_threadgroup]]
) {
    dispatch_moe_dn_ahead_q4<4>(w_down_exps, act_sorted, d_wtop, d_exp_pairs, tiles, indirect, slots_f16, p, tgid, lane, sg);
}

template <int KF, int KA>
static inline void run_moe_gu_ahead_q4_i8(
    const device uchar* tbase_g,
    const device uchar* tbase_u,
    const device int8_t* Xi8,
    const thread uint (&x_off)[4][2],
    const thread float (&sx_f)[4][2],
    device half* act_sorted,
    int nblk,
    int m0,
    int nt,
    int col_base,
    int sg_half,
    int n_ff,
    int act_kind,
    short2 sc,
    ushort lane
) {
    constexpr auto desc_set = matmul2d_descriptor(16, 32, 16, false, true, false, matmul2d_descriptor::mode::multiply);
    constexpr auto desc_acc = matmul2d_descriptor(16, 32, 16, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc_set, execution_simdgroup> op_set;
    matmul2d<desc_acc, execution_simdgroup> op_acc;
    auto ct_a = op_acc.template get_left_input_cooperative_tensor<int8_t, int8_t, int32_t>();
    auto ct_b = op_acc.template get_right_input_cooperative_tensor<int8_t, int8_t, int32_t>();
    auto t0 = op_acc.template get_destination_cooperative_tensor<nax_unqual_t<decltype(ct_a)>, nax_unqual_t<decltype(ct_b)>, int32_t>();
    auto t1 = op_acc.template get_destination_cooperative_tensor<nax_unqual_t<decltype(ct_a)>, nax_unqual_t<decltype(ct_b)>, int32_t>();
    auto t2 = op_acc.template get_destination_cooperative_tensor<nax_unqual_t<decltype(ct_a)>, nax_unqual_t<decltype(ct_b)>, int32_t>();
    auto t3 = op_acc.template get_destination_cooperative_tensor<nax_unqual_t<decltype(ct_a)>, nax_unqual_t<decltype(ct_b)>, int32_t>();

    float cf0[16], cf1[16], cf2[16], cf3[16];
    #pragma unroll
    for (int e = 0; e < 16; ++e) {
        cf0[e] = 0.0f;
        if constexpr (KF > 1) cf1[e] = 0.0f;
        if constexpr (KF > 2) cf2[e] = 0.0f;
        if constexpr (KF > 3) cf3[e] = 0.0f;
    }

    ulong q_off = ulong(lane) * 16ul + ulong(sg_half) * 8ul;
    int r_d = int(sc.x) & 4;
    int q_d = sg_half * 2 + (int(sc.x) >> 3);

    uint2 wvg[KA];
    uint2 wvu[KA];
    #pragma unroll
    for (int a = 0; a < KA; ++a) {
        if (a < nblk) {
            wvg[a] = *reinterpret_cast<const device uint2*>(tbase_g + ulong(a) * 576ul + q_off);
            wvu[a] = *reinterpret_cast<const device uint2*>(tbase_u + ulong(a) * 576ul + q_off);
        }
    }

    for (int b = 0; b < nblk; ++b) {
        uint2 cg_w = wvg[0];
        uint2 cu_w = wvu[0];
        #pragma unroll
        for (int a = 0; a + 1 < KA; ++a) {
            wvg[a] = wvg[a + 1];
            wvu[a] = wvu[a + 1];
        }
        uint w[4] = {cg_w.x, cg_w.y, cu_w.x, cu_w.y};
        uint k0 = uint(b) * 32u;

        #pragma unroll
        for (int q = 0; q < 4; ++q) {
            char4 lo = char4(as_type<uchar4>(w[q] & 0x0f0f0f0fu)) - char4(8);
            ct_b[q * 4 + 0] = lo.x; ct_b[q * 4 + 1] = lo.y; ct_b[q * 4 + 2] = lo.z; ct_b[q * 4 + 3] = lo.w;
        }
        {
            char4 a0 = *reinterpret_cast<const device char4*>(Xi8 + ulong(x_off[0][0] + k0));
            char4 a1 = *reinterpret_cast<const device char4*>(Xi8 + ulong(x_off[0][1] + k0));
            ct_a[0] = a0.x; ct_a[1] = a0.y; ct_a[2] = a0.z; ct_a[3] = a0.w;
            ct_a[4] = a1.x; ct_a[5] = a1.y; ct_a[6] = a1.z; ct_a[7] = a1.w;
            op_set.run(ct_a, ct_b, t0);
        }
        if constexpr (KF > 1) {
            char4 a0 = *reinterpret_cast<const device char4*>(Xi8 + ulong(x_off[1][0] + k0));
            char4 a1 = *reinterpret_cast<const device char4*>(Xi8 + ulong(x_off[1][1] + k0));
            ct_a[0] = a0.x; ct_a[1] = a0.y; ct_a[2] = a0.z; ct_a[3] = a0.w;
            ct_a[4] = a1.x; ct_a[5] = a1.y; ct_a[6] = a1.z; ct_a[7] = a1.w;
            op_set.run(ct_a, ct_b, t1);
        }
        if constexpr (KF > 2) {
            char4 a0 = *reinterpret_cast<const device char4*>(Xi8 + ulong(x_off[2][0] + k0));
            char4 a1 = *reinterpret_cast<const device char4*>(Xi8 + ulong(x_off[2][1] + k0));
            ct_a[0] = a0.x; ct_a[1] = a0.y; ct_a[2] = a0.z; ct_a[3] = a0.w;
            ct_a[4] = a1.x; ct_a[5] = a1.y; ct_a[6] = a1.z; ct_a[7] = a1.w;
            op_set.run(ct_a, ct_b, t2);
        }
        if constexpr (KF > 3) {
            char4 a0 = *reinterpret_cast<const device char4*>(Xi8 + ulong(x_off[3][0] + k0));
            char4 a1 = *reinterpret_cast<const device char4*>(Xi8 + ulong(x_off[3][1] + k0));
            ct_a[0] = a0.x; ct_a[1] = a0.y; ct_a[2] = a0.z; ct_a[3] = a0.w;
            ct_a[4] = a1.x; ct_a[5] = a1.y; ct_a[6] = a1.z; ct_a[7] = a1.w;
            op_set.run(ct_a, ct_b, t3);
        }

        if (b + KA < nblk) {
            wvg[KA - 1] = *reinterpret_cast<const device uint2*>(tbase_g + ulong(b + KA) * 576ul + q_off);
        }

        uint k1 = k0 + 16u;
        #pragma unroll
        for (int q = 0; q < 4; ++q) {
            char4 hi = char4(as_type<uchar4>((w[q] >> 4) & 0x0f0f0f0fu)) - char4(8);
            ct_b[q * 4 + 0] = hi.x; ct_b[q * 4 + 1] = hi.y; ct_b[q * 4 + 2] = hi.z; ct_b[q * 4 + 3] = hi.w;
        }
        {
            char4 a0 = *reinterpret_cast<const device char4*>(Xi8 + ulong(x_off[0][0] + k1));
            char4 a1 = *reinterpret_cast<const device char4*>(Xi8 + ulong(x_off[0][1] + k1));
            ct_a[0] = a0.x; ct_a[1] = a0.y; ct_a[2] = a0.z; ct_a[3] = a0.w;
            ct_a[4] = a1.x; ct_a[5] = a1.y; ct_a[6] = a1.z; ct_a[7] = a1.w;
            op_acc.run(ct_a, ct_b, t0);
        }
        if constexpr (KF > 1) {
            char4 a0 = *reinterpret_cast<const device char4*>(Xi8 + ulong(x_off[1][0] + k1));
            char4 a1 = *reinterpret_cast<const device char4*>(Xi8 + ulong(x_off[1][1] + k1));
            ct_a[0] = a0.x; ct_a[1] = a0.y; ct_a[2] = a0.z; ct_a[3] = a0.w;
            ct_a[4] = a1.x; ct_a[5] = a1.y; ct_a[6] = a1.z; ct_a[7] = a1.w;
            op_acc.run(ct_a, ct_b, t1);
        }
        if constexpr (KF > 2) {
            char4 a0 = *reinterpret_cast<const device char4*>(Xi8 + ulong(x_off[2][0] + k1));
            char4 a1 = *reinterpret_cast<const device char4*>(Xi8 + ulong(x_off[2][1] + k1));
            ct_a[0] = a0.x; ct_a[1] = a0.y; ct_a[2] = a0.z; ct_a[3] = a0.w;
            ct_a[4] = a1.x; ct_a[5] = a1.y; ct_a[6] = a1.z; ct_a[7] = a1.w;
            op_acc.run(ct_a, ct_b, t2);
        }
        if constexpr (KF > 3) {
            char4 a0 = *reinterpret_cast<const device char4*>(Xi8 + ulong(x_off[3][0] + k1));
            char4 a1 = *reinterpret_cast<const device char4*>(Xi8 + ulong(x_off[3][1] + k1));
            ct_a[0] = a0.x; ct_a[1] = a0.y; ct_a[2] = a0.z; ct_a[3] = a0.w;
            ct_a[4] = a1.x; ct_a[5] = a1.y; ct_a[6] = a1.z; ct_a[7] = a1.w;
            op_acc.run(ct_a, ct_b, t3);
        }

        const device half* dpg = reinterpret_cast<const device half*>(tbase_g + ulong(b) * 576ul + 512ul);
        const device half* dpu = reinterpret_cast<const device half*>(tbase_u + ulong(b) * 576ul + 512ul);
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            float dg = float(dpg[(r_d + j) * 4 + q_d]);
            float du = float(dpu[(r_d + j) * 4 + q_d]);
            cf0[j] = fma(dg, float(t0[j]), cf0[j]);
            cf0[4 + j] = fma(dg, float(t0[4 + j]), cf0[4 + j]);
            cf0[8 + j] = fma(du, float(t0[8 + j]), cf0[8 + j]);
            cf0[12 + j] = fma(du, float(t0[12 + j]), cf0[12 + j]);
            if constexpr (KF > 1) {
                cf1[j] = fma(dg, float(t1[j]), cf1[j]);
                cf1[4 + j] = fma(dg, float(t1[4 + j]), cf1[4 + j]);
                cf1[8 + j] = fma(du, float(t1[8 + j]), cf1[8 + j]);
                cf1[12 + j] = fma(du, float(t1[12 + j]), cf1[12 + j]);
            }
            if constexpr (KF > 2) {
                cf2[j] = fma(dg, float(t2[j]), cf2[j]);
                cf2[4 + j] = fma(dg, float(t2[4 + j]), cf2[4 + j]);
                cf2[8 + j] = fma(du, float(t2[8 + j]), cf2[8 + j]);
                cf2[12 + j] = fma(du, float(t2[12 + j]), cf2[12 + j]);
            }
            if constexpr (KF > 3) {
                cf3[j] = fma(dg, float(t3[j]), cf3[j]);
                cf3[4 + j] = fma(dg, float(t3[4 + j]), cf3[4 + j]);
                cf3[8 + j] = fma(du, float(t3[8 + j]), cf3[8 + j]);
                cf3[12 + j] = fma(du, float(t3[12 + j]), cf3[12 + j]);
            }
        }

        if (b + KA < nblk) {
            wvu[KA - 1] = *reinterpret_cast<const device uint2*>(tbase_u + ulong(b + KA) * 576ul + q_off);
        }
    }

    auto store_frag = [&](int fi, const thread float (&c)[16]) {
        int r0 = fi * 16 + int(sc.y);
        if (r0 < nt) {
            float s0 = sx_f[fi][0];
            ulong base = ulong(m0 + r0) * ulong(n_ff) + ulong(col_base + int(sc.x));
            *reinterpret_cast<device half4*>(act_sorted + base) = half4(
                half(nax_q4hc_act(c[0] * s0, c[8] * s0, act_kind)),
                half(nax_q4hc_act(c[1] * s0, c[9] * s0, act_kind)),
                half(nax_q4hc_act(c[2] * s0, c[10] * s0, act_kind)),
                half(nax_q4hc_act(c[3] * s0, c[11] * s0, act_kind)));
        }
        int r1 = r0 + 8;
        if (r1 < nt) {
            float s1 = sx_f[fi][1];
            ulong base = ulong(m0 + r1) * ulong(n_ff) + ulong(col_base + int(sc.x));
            *reinterpret_cast<device half4*>(act_sorted + base) = half4(
                half(nax_q4hc_act(c[4] * s1, c[12] * s1, act_kind)),
                half(nax_q4hc_act(c[5] * s1, c[13] * s1, act_kind)),
                half(nax_q4hc_act(c[6] * s1, c[14] * s1, act_kind)),
                half(nax_q4hc_act(c[7] * s1, c[15] * s1, act_kind)));
        }
    };
    store_frag(0, cf0);
    if constexpr (KF > 1) store_frag(1, cf1);
    if constexpr (KF > 2) store_frag(2, cf2);
    if constexpr (KF > 3) store_frag(3, cf3);
}

kernel void mtl_nax_llm_moe_gu_act_ahead_q4_i8(
    const device uchar* w_gate_exps [[buffer(0)]],
    const device uchar* w_up_exps [[buffer(1)]],
    const device int8_t* Xi8 [[buffer(2)]],
    const device float* sx [[buffer(3)]],
    const device int* d_exp_pairs [[buffer(4)]],
    const device Q4hcMoeTile* tiles [[buffer(5)]],
    const device uint* indirect [[buffer(6)]],
    device half* act_sorted [[buffer(7)]],
    constant Q4hcMoeAheadGuParams& p [[buffer(8)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    ushort lane [[thread_index_in_simdgroup]],
    ushort sg [[simdgroup_index_in_threadgroup]]
) {
    int tile = int(tgid.y);
    if (tile >= int(indirect[0])) return;
    Q4hcMoeTile tl = tiles[tile];
    int eid = tl.e;
    int m0 = tl.m0;
    int nt = tl.nt;
    if (nt <= 0) return;
    int sg_half = int(sg & 1u);
    int n_tile = int(tgid.x) * 2 + int(sg >> 1);
    int col_base = n_tile * 32 + sg_half * 16;
    if (col_base >= p.n_ff) return;
    int nblk = p.k_dim >> 5;
    int n_tiles_ff = p.n_ff >> 5;
    ulong tile_bytes = ulong(nblk) * 576ul;
    ulong exp_off = (ulong(eid) * ulong(n_tiles_ff) + ulong(n_tile)) * tile_bytes;
    const device uchar* tbase_g = w_gate_exps + exp_off;
    const device uchar* tbase_u = w_up_exps + exp_off;
    short2 sc = nax_coord(lane);
    int m_frags = (nt + 15) >> 4;
    uint x_off[4][2];
    float sx_f[4][2];
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        #pragma unroll
        for (int h = 0; h < 2; ++h) {
            if (i < m_frags) {
                int sr = m0 + min(i * 16 + int(sc.y) + h * 8, nt - 1);
                int tok = d_exp_pairs[sr] / p.topk;
                x_off[i][h] = uint(tok) * uint(p.k_dim) + uint(sc.x);
                sx_f[i][h] = sx[tok];
            } else {
                x_off[i][h] = 0u;
                sx_f[i][h] = 0.0f;
            }
        }
    }
    if (m_frags <= 1) {
        run_moe_gu_ahead_q4_i8<1, 3>(tbase_g, tbase_u, Xi8, x_off, sx_f, act_sorted, nblk, m0, nt, col_base, sg_half, p.n_ff, p.act_kind, sc, lane);
    } else if (m_frags == 2) {
        run_moe_gu_ahead_q4_i8<2, 3>(tbase_g, tbase_u, Xi8, x_off, sx_f, act_sorted, nblk, m0, nt, col_base, sg_half, p.n_ff, p.act_kind, sc, lane);
    } else if (m_frags == 3) {
        run_moe_gu_ahead_q4_i8<3, 2>(tbase_g, tbase_u, Xi8, x_off, sx_f, act_sorted, nblk, m0, nt, col_base, sg_half, p.n_ff, p.act_kind, sc, lane);
    } else {
        run_moe_gu_ahead_q4_i8<4, 2>(tbase_g, tbase_u, Xi8, x_off, sx_f, act_sorted, nblk, m0, nt, col_base, sg_half, p.n_ff, p.act_kind, sc, lane);
    }
}

template <int KF, int KA>
static inline void run_moe_dn_ahead_q4_i8(
    const device uchar* tbase,
    const device int8_t* act_i8,
    const device float* sa,
    const device int* d_exp_pairs,
    const device float* d_wtop,
    device half* slots_f16,
    int nblk,
    int m0,
    int nt,
    int n_ff,
    int row_base,
    int n_embd,
    short2 sc,
    ushort lane
) {
    int cy = int(sc.y);
    uint u_nff = uint(n_ff);
    uint u_scx = uint(sc.x);
    uint x_off[4][2];
    #pragma unroll
    for (int i = 0; i < KF; ++i) {
        x_off[i][0] = uint(m0 + min(i * 16 + cy, nt - 1)) * u_nff + u_scx;
        x_off[i][1] = uint(m0 + min(i * 16 + cy + 8, nt - 1)) * u_nff + u_scx;
    }
    constexpr auto desc_set = matmul2d_descriptor(16, 32, 16, false, true, false, matmul2d_descriptor::mode::multiply);
    constexpr auto desc_acc = matmul2d_descriptor(16, 32, 16, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc_set, execution_simdgroup> op_set;
    matmul2d<desc_acc, execution_simdgroup> op_acc;
    auto ct_a = op_acc.template get_left_input_cooperative_tensor<int8_t, int8_t, int32_t>();
    auto ct_b = op_acc.template get_right_input_cooperative_tensor<int8_t, int8_t, int32_t>();
    auto t0 = op_acc.template get_destination_cooperative_tensor<nax_unqual_t<decltype(ct_a)>, nax_unqual_t<decltype(ct_b)>, int32_t>();
    auto t1 = op_acc.template get_destination_cooperative_tensor<nax_unqual_t<decltype(ct_a)>, nax_unqual_t<decltype(ct_b)>, int32_t>();
    auto t2 = op_acc.template get_destination_cooperative_tensor<nax_unqual_t<decltype(ct_a)>, nax_unqual_t<decltype(ct_b)>, int32_t>();
    auto t3 = op_acc.template get_destination_cooperative_tensor<nax_unqual_t<decltype(ct_a)>, nax_unqual_t<decltype(ct_b)>, int32_t>();

    float cf0[16], cf1[16], cf2[16], cf3[16];
    #pragma unroll
    for (int e = 0; e < 16; ++e) {
        cf0[e] = 0.0f;
        if constexpr (KF > 1) cf1[e] = 0.0f;
        if constexpr (KF > 2) cf2[e] = 0.0f;
        if constexpr (KF > 3) cf3[e] = 0.0f;
    }

    int r_d = int(sc.x) & 4;
    int q_lo = int(sc.x) >> 3;
    int q_hi = q_lo + 2;

    uint4 wv[KA];
    #pragma unroll
    for (int a = 0; a < KA; ++a) {
        if (a < nblk) {
            wv[a] = reinterpret_cast<const device uint4*>(tbase + ulong(a) * 576ul)[lane];
        }
    }

    for (int b = 0; b < nblk; ++b) {
        uint4 cw = wv[0];
        #pragma unroll
        for (int a = 0; a + 1 < KA; ++a) {
            wv[a] = wv[a + 1];
        }
        uint w[4] = {cw.x, cw.y, cw.z, cw.w};
        uint k0 = uint(b) * 32u;

        #pragma unroll
        for (int q = 0; q < 4; ++q) {
            char4 lo = char4(as_type<uchar4>(w[q] & 0x0f0f0f0fu)) - char4(8);
            ct_b[q * 4 + 0] = lo.x; ct_b[q * 4 + 1] = lo.y; ct_b[q * 4 + 2] = lo.z; ct_b[q * 4 + 3] = lo.w;
        }
        {
            char4 a0 = *reinterpret_cast<const device char4*>(act_i8 + ulong(x_off[0][0] + k0));
            char4 a1 = *reinterpret_cast<const device char4*>(act_i8 + ulong(x_off[0][1] + k0));
            ct_a[0] = a0.x; ct_a[1] = a0.y; ct_a[2] = a0.z; ct_a[3] = a0.w;
            ct_a[4] = a1.x; ct_a[5] = a1.y; ct_a[6] = a1.z; ct_a[7] = a1.w;
            op_set.run(ct_a, ct_b, t0);
        }
        if constexpr (KF > 1) {
            char4 a0 = *reinterpret_cast<const device char4*>(act_i8 + ulong(x_off[1][0] + k0));
            char4 a1 = *reinterpret_cast<const device char4*>(act_i8 + ulong(x_off[1][1] + k0));
            ct_a[0] = a0.x; ct_a[1] = a0.y; ct_a[2] = a0.z; ct_a[3] = a0.w;
            ct_a[4] = a1.x; ct_a[5] = a1.y; ct_a[6] = a1.z; ct_a[7] = a1.w;
            op_set.run(ct_a, ct_b, t1);
        }
        if constexpr (KF > 2) {
            char4 a0 = *reinterpret_cast<const device char4*>(act_i8 + ulong(x_off[2][0] + k0));
            char4 a1 = *reinterpret_cast<const device char4*>(act_i8 + ulong(x_off[2][1] + k0));
            ct_a[0] = a0.x; ct_a[1] = a0.y; ct_a[2] = a0.z; ct_a[3] = a0.w;
            ct_a[4] = a1.x; ct_a[5] = a1.y; ct_a[6] = a1.z; ct_a[7] = a1.w;
            op_set.run(ct_a, ct_b, t2);
        }
        if constexpr (KF > 3) {
            char4 a0 = *reinterpret_cast<const device char4*>(act_i8 + ulong(x_off[3][0] + k0));
            char4 a1 = *reinterpret_cast<const device char4*>(act_i8 + ulong(x_off[3][1] + k0));
            ct_a[0] = a0.x; ct_a[1] = a0.y; ct_a[2] = a0.z; ct_a[3] = a0.w;
            ct_a[4] = a1.x; ct_a[5] = a1.y; ct_a[6] = a1.z; ct_a[7] = a1.w;
            op_set.run(ct_a, ct_b, t3);
        }

        if (b + KA < nblk) {
            wv[KA - 1] = reinterpret_cast<const device uint4*>(tbase + ulong(b + KA) * 576ul)[lane];
        }

        uint k1 = k0 + 16u;
        #pragma unroll
        for (int q = 0; q < 4; ++q) {
            char4 hi = char4(as_type<uchar4>((w[q] >> 4) & 0x0f0f0f0fu)) - char4(8);
            ct_b[q * 4 + 0] = hi.x; ct_b[q * 4 + 1] = hi.y; ct_b[q * 4 + 2] = hi.z; ct_b[q * 4 + 3] = hi.w;
        }
        {
            char4 a0 = *reinterpret_cast<const device char4*>(act_i8 + ulong(x_off[0][0] + k1));
            char4 a1 = *reinterpret_cast<const device char4*>(act_i8 + ulong(x_off[0][1] + k1));
            ct_a[0] = a0.x; ct_a[1] = a0.y; ct_a[2] = a0.z; ct_a[3] = a0.w;
            ct_a[4] = a1.x; ct_a[5] = a1.y; ct_a[6] = a1.z; ct_a[7] = a1.w;
            op_acc.run(ct_a, ct_b, t0);
        }
        if constexpr (KF > 1) {
            char4 a0 = *reinterpret_cast<const device char4*>(act_i8 + ulong(x_off[1][0] + k1));
            char4 a1 = *reinterpret_cast<const device char4*>(act_i8 + ulong(x_off[1][1] + k1));
            ct_a[0] = a0.x; ct_a[1] = a0.y; ct_a[2] = a0.z; ct_a[3] = a0.w;
            ct_a[4] = a1.x; ct_a[5] = a1.y; ct_a[6] = a1.z; ct_a[7] = a1.w;
            op_acc.run(ct_a, ct_b, t1);
        }
        if constexpr (KF > 2) {
            char4 a0 = *reinterpret_cast<const device char4*>(act_i8 + ulong(x_off[2][0] + k1));
            char4 a1 = *reinterpret_cast<const device char4*>(act_i8 + ulong(x_off[2][1] + k1));
            ct_a[0] = a0.x; ct_a[1] = a0.y; ct_a[2] = a0.z; ct_a[3] = a0.w;
            ct_a[4] = a1.x; ct_a[5] = a1.y; ct_a[6] = a1.z; ct_a[7] = a1.w;
            op_acc.run(ct_a, ct_b, t2);
        }
        if constexpr (KF > 3) {
            char4 a0 = *reinterpret_cast<const device char4*>(act_i8 + ulong(x_off[3][0] + k1));
            char4 a1 = *reinterpret_cast<const device char4*>(act_i8 + ulong(x_off[3][1] + k1));
            ct_a[0] = a0.x; ct_a[1] = a0.y; ct_a[2] = a0.z; ct_a[3] = a0.w;
            ct_a[4] = a1.x; ct_a[5] = a1.y; ct_a[6] = a1.z; ct_a[7] = a1.w;
            op_acc.run(ct_a, ct_b, t3);
        }

        const device half* dp = reinterpret_cast<const device half*>(tbase + ulong(b) * 576ul + 512ul);
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            float dlo = float(dp[(r_d + j) * 4 + q_lo]);
            float dhi = float(dp[(r_d + j) * 4 + q_hi]);
            cf0[j] = fma(dlo, float(t0[j]), cf0[j]);
            cf0[4 + j] = fma(dlo, float(t0[4 + j]), cf0[4 + j]);
            cf0[8 + j] = fma(dhi, float(t0[8 + j]), cf0[8 + j]);
            cf0[12 + j] = fma(dhi, float(t0[12 + j]), cf0[12 + j]);
            if constexpr (KF > 1) {
                cf1[j] = fma(dlo, float(t1[j]), cf1[j]);
                cf1[4 + j] = fma(dlo, float(t1[4 + j]), cf1[4 + j]);
                cf1[8 + j] = fma(dhi, float(t1[8 + j]), cf1[8 + j]);
                cf1[12 + j] = fma(dhi, float(t1[12 + j]), cf1[12 + j]);
            }
            if constexpr (KF > 2) {
                cf2[j] = fma(dlo, float(t2[j]), cf2[j]);
                cf2[4 + j] = fma(dlo, float(t2[4 + j]), cf2[4 + j]);
                cf2[8 + j] = fma(dhi, float(t2[8 + j]), cf2[8 + j]);
                cf2[12 + j] = fma(dhi, float(t2[12 + j]), cf2[12 + j]);
            }
            if constexpr (KF > 3) {
                cf3[j] = fma(dlo, float(t3[j]), cf3[j]);
                cf3[4 + j] = fma(dlo, float(t3[4 + j]), cf3[4 + j]);
                cf3[8 + j] = fma(dhi, float(t3[8 + j]), cf3[8 + j]);
                cf3[12 + j] = fma(dhi, float(t3[12 + j]), cf3[12 + j]);
            }
        }
    }

    auto store_frag = [&](int fi, const thread float (&c)[16]) {
        int r0 = fi * 16 + cy;
        if (r0 < nt) {
            int pr = d_exp_pairs[m0 + r0];
            float wt = d_wtop[pr] * sa[m0 + r0];
            ulong base = ulong(pr) * ulong(n_embd) + ulong(row_base);
            *reinterpret_cast<device half4*>(slots_f16 + base + ulong(sc.x)) = half4(
                half(c[0] * wt), half(c[1] * wt), half(c[2] * wt), half(c[3] * wt));
            *reinterpret_cast<device half4*>(slots_f16 + base + ulong(16 + sc.x)) = half4(
                half(c[8] * wt), half(c[9] * wt), half(c[10] * wt), half(c[11] * wt));
        }
        int r1 = r0 + 8;
        if (r1 < nt) {
            int pr = d_exp_pairs[m0 + r1];
            float wt = d_wtop[pr] * sa[m0 + r1];
            ulong base = ulong(pr) * ulong(n_embd) + ulong(row_base);
            *reinterpret_cast<device half4*>(slots_f16 + base + ulong(sc.x)) = half4(
                half(c[4] * wt), half(c[5] * wt), half(c[6] * wt), half(c[7] * wt));
            *reinterpret_cast<device half4*>(slots_f16 + base + ulong(16 + sc.x)) = half4(
                half(c[12] * wt), half(c[13] * wt), half(c[14] * wt), half(c[15] * wt));
        }
    };
    store_frag(0, cf0);
    if constexpr (KF > 1) store_frag(1, cf1);
    if constexpr (KF > 2) store_frag(2, cf2);
    if constexpr (KF > 3) store_frag(3, cf3);
}

template <int SG_N>
static inline void dispatch_moe_dn_ahead_q4_i8(
    const device uchar* w_down_exps,
    const device int8_t* act_i8,
    const device float* sa,
    const device float* d_wtop,
    const device int* d_exp_pairs,
    const device Q4hcMoeTile* tiles,
    const device uint* indirect,
    device half* slots_f16,
    constant Q4hcMoeAheadDnParams& p,
    uint2 tgid,
    ushort lane,
    ushort sg
) {
    int tile = int(tgid.y);
    if (tile >= int(indirect[0])) return;
    Q4hcMoeTile tl = tiles[tile];
    int eid = tl.e;
    int m0 = tl.m0;
    int nt = tl.nt;
    if (nt <= 0) return;
    int n_tile = int(tgid.x) * SG_N + int(sg);
    int row_base = n_tile * 32;
    if (row_base >= p.n_embd) return;
    int nblk = p.n_ff >> 5;
    int n_tiles_e = p.n_embd >> 5;
    ulong tile_bytes = ulong(nblk) * 576ul;
    const device uchar* tbase = w_down_exps + (ulong(eid) * ulong(n_tiles_e) + ulong(n_tile)) * tile_bytes;
    short2 sc = nax_coord(lane);
    int m_frags = (nt + 15) >> 4;
    if (m_frags <= 1) {
        run_moe_dn_ahead_q4_i8<1, 2>(tbase, act_i8, sa, d_exp_pairs, d_wtop, slots_f16, nblk, m0, nt, p.n_ff, row_base, p.n_embd, sc, lane);
    } else if (m_frags == 2) {
        run_moe_dn_ahead_q4_i8<2, 2>(tbase, act_i8, sa, d_exp_pairs, d_wtop, slots_f16, nblk, m0, nt, p.n_ff, row_base, p.n_embd, sc, lane);
    } else if (m_frags == 3) {
        run_moe_dn_ahead_q4_i8<3, 1>(tbase, act_i8, sa, d_exp_pairs, d_wtop, slots_f16, nblk, m0, nt, p.n_ff, row_base, p.n_embd, sc, lane);
    } else {
        run_moe_dn_ahead_q4_i8<4, 1>(tbase, act_i8, sa, d_exp_pairs, d_wtop, slots_f16, nblk, m0, nt, p.n_ff, row_base, p.n_embd, sc, lane);
    }
}

kernel void mtl_nax_llm_moe_dn_ahead_n64_q4_i8(
    const device uchar* w_down_exps [[buffer(0)]],
    const device int8_t* act_i8 [[buffer(1)]],
    const device float* sa [[buffer(2)]],
    const device float* d_wtop [[buffer(3)]],
    const device int* d_exp_pairs [[buffer(4)]],
    const device Q4hcMoeTile* tiles [[buffer(5)]],
    const device uint* indirect [[buffer(6)]],
    device half* slots_f16 [[buffer(7)]],
    constant Q4hcMoeAheadDnParams& p [[buffer(8)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    ushort lane [[thread_index_in_simdgroup]],
    ushort sg [[simdgroup_index_in_threadgroup]]
) {
    dispatch_moe_dn_ahead_q4_i8<2>(w_down_exps, act_i8, sa, d_wtop, d_exp_pairs, tiles, indirect, slots_f16, p, tgid, lane, sg);
}

kernel void mtl_nax_llm_moe_dn_ahead_n128_q4_i8(
    const device uchar* w_down_exps [[buffer(0)]],
    const device int8_t* act_i8 [[buffer(1)]],
    const device float* sa [[buffer(2)]],
    const device float* d_wtop [[buffer(3)]],
    const device int* d_exp_pairs [[buffer(4)]],
    const device Q4hcMoeTile* tiles [[buffer(5)]],
    const device uint* indirect [[buffer(6)]],
    device half* slots_f16 [[buffer(7)]],
    constant Q4hcMoeAheadDnParams& p [[buffer(8)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    ushort lane [[thread_index_in_simdgroup]],
    ushort sg [[simdgroup_index_in_threadgroup]]
) {
    dispatch_moe_dn_ahead_q4_i8<4>(w_down_exps, act_i8, sa, d_wtop, d_exp_pairs, tiles, indirect, slots_f16, p, tgid, lane, sg);
}

struct NaxHcDownDealParams {
    int n_out;
    int low_rank;
    int k_dim;
    int hc_mult;
    int b_cnt;
    int fused_inject;
    int split_k;
    int k_chunk;
};

kernel void mtl_nax_hc_down_w8a8_deal_64x64(
    device int8_t* W [[buffer(0)]],
    device int8_t* Xi8 [[buffer(1)]],
    device int32_t* part_down [[buffer(2)]],
    device int32_t* part_ig [[buffer(3)]],
    constant NaxHcDownDealParams& p [[buffer(4)]],
    uint2 tgid [[threadgroup_position_in_grid]]
) {
    int n_m = (p.b_cnt + 63) >> 6;
    int tg = int(tgid.x);
    int ks = int(tgid.y);
    if (ks >= p.split_k) return;
    int n_pad = ((p.n_out + 127) & ~127);
    int b_pad = ((p.b_cnt + 127) & ~63);
    int k_beg = ks * p.k_chunk;
    int k_end = min(p.k_dim, k_beg + p.k_chunk);
    tensor<device int8_t, dextents<int, 2>, tensor_inline> tA(Xi8, dextents<int, 2>(p.k_dim, b_pad));
    tensor<device int8_t, dextents<int, 2>, tensor_inline> tB(W, dextents<int, 2>(p.k_dim, n_pad));

    if (tg < n_m * 4) {
        int m_blk = tg >> 2;
        int n_blk = tg & 3;
        int m0 = m_blk * 64;
        int n0 = n_blk * 64;
        constexpr auto desc_k = matmul2d_descriptor(64, 64, 2048, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
        matmul2d<desc_k, execution_simdgroups<4>> op_k;
        auto acc = op_k.template get_destination_cooperative_tensor<nax_unqual_t<decltype(tA)>, nax_unqual_t<decltype(tB)>, int32_t>();
        for (ushort i = 0; i < acc.get_capacity(); ++i) if (acc.is_valid_element(i)) acc[i] = 0;
        for (int k0 = k_beg; k0 < k_end; k0 += 2048) {
            auto sA = tA.slice(k0, m0);
            auto sB = tB.slice(k0, n0);
            op_k.run(sA, sB, acc);
        }
        tensor<device int32_t, dextents<int, 2>, tensor_inline> tOut(part_down + ulong(ks) * ulong(b_pad) * 256ul, dextents<int, 2>(256, b_pad));
        auto sOut = tOut.slice(n0, m0);
        acc.store(sOut);
    } else if (p.fused_inject != 0) {
        int m_blk = tg - n_m * 4;
        if (m_blk >= n_m) return;
        int m0 = m_blk * 64;
        int nb = min(64, p.b_cnt - m0);
        constexpr auto desc_ig = matmul2d_descriptor(64, 32, 2048, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
        matmul2d<desc_ig, execution_simdgroups<4>> op_ig;
        auto acc_ig = op_ig.template get_destination_cooperative_tensor<nax_unqual_t<decltype(tA)>, nax_unqual_t<decltype(tB)>, int32_t>();
        for (ushort i = 0; i < acc_ig.get_capacity(); ++i) if (acc_ig.is_valid_element(i)) acc_ig[i] = 0;
        for (int k0 = k_beg; k0 < k_end; k0 += 2048) {
            auto sA = tA.slice(k0, m0);
            auto sB = tB.slice(k0, 256);
            op_ig.run(sA, sB, acc_ig);
        }
        for (ushort i = 0; i < acc_ig.get_capacity(); ++i) {
            if (!acc_ig.is_valid_element(i)) continue;
            auto idx = acc_ig.get_multidimensional_index(i);
            int ln = int(idx[0]);
            int lm = int(idx[1]);
            if (lm < nb && ln < p.hc_mult) {
                part_ig[(ulong(ks) * ulong(b_pad) + ulong(m0 + lm)) * 4ul + ulong(ln)] = acc_ig[i];
            }
        }
    }
}

kernel void mtl_nax_hc_down_deal_silu_i8_reduce(
    const device int32_t* part_down [[buffer(0)]],
    const device int32_t* part_ig [[buffer(1)]],
    const device float* sw [[buffer(2)]],
    const device float* sx [[buffer(3)]],
    device int8_t* low_xi8 [[buffer(4)]],
    device float* low_sx [[buffer(5)]],
    device float* inject_g [[buffer(6)]],
    constant NaxHcDownDealParams& p [[buffer(7)]],
    uint tgid [[threadgroup_position_in_grid]],
    ushort sg [[simdgroup_index_in_threadgroup]],
    ushort lane [[thread_index_in_simdgroup]]
) {
    int m = int(tgid) * 4 + int(sg);
    if (m >= p.b_cnt) return;
    int b_pad = ((p.b_cnt + 127) & ~63);
    float sxi = sx[m] * (1.0f / float(p.hc_mult));
    int c4_0 = int(lane) * 2;
    int c4_1 = c4_0 + 1;
    int4 s0 = int4(0);
    int4 s1 = int4(0);
    for (int ks = 0; ks < p.split_k; ++ks) {
        const device int4* rp = reinterpret_cast<const device int4*>(part_down + (ulong(ks) * ulong(b_pad) + ulong(m)) * 256ul);
        s0 += rp[c4_0];
        s1 += rp[c4_1];
    }
    const device float4* sw4 = reinterpret_cast<const device float4*>(sw);
    float4 v0 = float4(s0) * (sxi * sw4[c4_0]);
    float4 v1 = float4(s1) * (sxi * sw4[c4_1]);
    float4 a0 = v0 / (1.0f + exp(-v0));
    float4 a1 = v1 / (1.0f + exp(-v1));
    float4 mx4 = fmax(fabs(a0), fabs(a1));
    float lmax = fmax(fmax(mx4.x, mx4.y), fmax(mx4.z, mx4.w));
    float rmax = simd_max(lmax);
    float sc = (rmax > 1e-12f) ? (rmax * (1.0f / 127.0f)) : (1.0f / 127.0f);
    float inv = (rmax > 1e-12f) ? (127.0f / rmax) : 0.0f;
    if (lane == 0u) low_sx[m] = sc;
    device char4* dp = reinterpret_cast<device char4*>(low_xi8 + ulong(m) * 256ul);
    dp[c4_0] = char4(clamp(rint(a0 * inv), -127.0f, 127.0f));
    dp[c4_1] = char4(clamp(rint(a1 * inv), -127.0f, 127.0f));
    if (p.fused_inject != 0 && int(lane) < p.hc_mult) {
        int32_t sig = 0;
        for (int ks = 0; ks < p.split_k; ++ks) {
            sig += part_ig[(ulong(ks) * ulong(b_pad) + ulong(m)) * 4ul + ulong(lane)];
        }
        float val = float(sig) * (sxi * sw[256 + int(lane)]);
        inject_g[ulong(m) * ulong(p.hc_mult) + ulong(lane)] = 2.0f / (1.0f + exp(-val));
    }
}

template <int BM>
static inline void run_hc_up_collapse_w8a8_i8_128(
    device int8_t* W,
    const device float* sw,
    device int8_t* Xi8,
    const device float* sx,
    const device int8_t* norm_i8,
    const device float* norm_sx,
    device float* dst,
    device half* dst_h,
    constant NaxHcUpCollapseParams& p,
    uint2 tgid,
    uint tid,
    threadgroup float* sm_sx,
    threadgroup float* sm_nsx,
    threadgroup float* sm_sw,
    threadgroup half* sm_g
) {
    int n0 = int(tgid.x) * 128;
    int m0 = int(tgid.y) * BM;
    if (n0 >= p.n_embd || m0 >= p.b_cnt) return;
    int nb = min(BM, p.b_cnt - m0);
    int n_tot = p.hc_mult * p.n_embd;
    int n_pad = ((n_tot + 127) & ~127);
    int b_pad = ((p.b_cnt + 127) & ~63);
    float inv_hc = 1.0f / float(p.hc_mult);
    if (int(tid) < BM) {
        sm_sx[tid] = (int(tid) < nb) ? sx[m0 + int(tid)] : 0.0f;
        sm_nsx[tid] = (int(tid) < nb) ? (norm_sx[m0 + int(tid)] * inv_hc) : 0.0f;
    }
    for (int hm = 0; hm < p.hc_mult; ++hm) {
        sm_sw[hm * 128 + int(tid)] = sw[hm * p.n_embd + n0 + int(tid)];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    tensor<device int8_t, dextents<int, 2>, tensor_inline> tA(Xi8, dextents<int, 2>(p.low_rank, b_pad));
    tensor<device int8_t, dextents<int, 2>, tensor_inline> tB(W, dextents<int, 2>(p.low_rank, n_pad));
    constexpr auto desc = matmul2d_descriptor(BM, 128, 256, false, true, false, matmul2d_descriptor::mode::multiply);
    matmul2d<desc, execution_simdgroups<4>> op;
    auto acc = op.template get_destination_cooperative_tensor<nax_unqual_t<decltype(tA)>, nax_unqual_t<decltype(tB)>, int32_t>();
    auto sA = tA.slice(0, m0);
    constexpr int NR = BM >> 2;
    float4 sum_reg[NR];
    #pragma unroll
    for (int ri = 0; ri < NR; ++ri) sum_reg[ri] = float4(0.0f);
    int c4 = int(tid & 31u);
    int r0 = int(tid >> 5);
    for (int hm = 0; hm < p.hc_mult; ++hm) {
        int wr0 = hm * p.n_embd + n0;
        const threadgroup float* swh = sm_sw + hm * 128;
        auto sB = tB.slice(0, wr0);
        op.run(sA, sB, acc);
        for (ushort i = 0; i < acc.get_capacity(); ++i) {
            if (!acc.is_valid_element(i)) continue;
            auto idx = acc.get_multidimensional_index(i);
            int ln = int(idx[0]);
            int lm = int(idx[1]);
            float v = float(acc[i]) * (sm_sx[lm] * swh[ln]);
            sm_g[lm * 128 + ln] = half(1.0f / (1.0f + exp(-v)));
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        #pragma unroll
        for (int ri = 0; ri < NR; ++ri) {
            int lm = r0 + ri * 4;
            if (lm < nb) {
                char4 n4 = reinterpret_cast<const device char4*>(norm_i8 + ulong(m0 + lm) * ulong(n_tot) + ulong(wr0))[c4];
                half4 g4 = reinterpret_cast<threadgroup half4*>(sm_g + lm * 128)[c4];
                sum_reg[ri] = fma(float4(n4) * sm_nsx[lm], float4(g4), sum_reg[ri]);
            }
        }
        if (hm + 1 < p.hc_mult) threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    #pragma unroll
    for (int ri = 0; ri < NR; ++ri) {
        int lm = r0 + ri * 4;
        if (lm < nb) {
            ulong oi = ulong(m0 + lm) * ulong(p.n_embd) + ulong(n0);
            if (p.write_q8 != 3) reinterpret_cast<device float4*>(dst + oi)[c4] = sum_reg[ri];
            if (p.write_q8 >= 2) reinterpret_cast<device half4*>(dst_h + oi)[c4] = half4(sum_reg[ri]);
        }
    }
}

kernel void mtl_nax_hc_up_collapse_w8a8_i8_32x128_v2(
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
    threadgroup float sm_sx[32];
    threadgroup float sm_nsx[32];
    threadgroup float sm_sw[4 * 128];
    threadgroup half sm_g[32 * 128];
    run_hc_up_collapse_w8a8_i8_128<32>(W, sw, Xi8, sx, norm_i8, norm_sx, dst, dst_h, p, tgid, tid, sm_sx, sm_nsx, sm_sw, sm_g);
}

kernel void mtl_nax_gemm_i8_32x64_2sg_dyn(
    device int8_t* W [[buffer(0)]],
    device int8_t* X [[buffer(1)]],
    device float* Y [[buffer(2)]],
    const device float* sw [[buffer(3)]],
    const device float* sx [[buffer(4)]],
    constant GemmParams& p [[buffer(5)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    int n0 = int(tgid.x) * 64;
    int m0 = int(tgid.y) * 32;
    if (m0 >= p.B || n0 >= p.n) return;
    threadgroup float sm_sw[64];
    threadgroup float sm_sx[32];
    sm_sw[tid] = (n0 + int(tid) < p.n) ? sw[n0 + int(tid)] : 0.0f;
    if (tid < 32u) sm_sx[tid] = (m0 + int(tid) < p.B) ? sx[m0 + int(tid)] : 0.0f;
    int m_pad = (p.B + 127) & ~127;
    int n_pad = (p.n + 127) & ~127;
    tensor<device int8_t, dextents<int, 2>, tensor_inline> tA(X, dextents<int, 2>(p.k, m_pad));
    tensor<device int8_t, dextents<int, 2>, tensor_inline> tB(W, dextents<int, 2>(p.k, n_pad));
    constexpr auto desc = matmul2d_descriptor(32, 64, dynamic_extent, false, true, false, matmul2d_descriptor::mode::multiply);
    matmul2d<desc, execution_simdgroups<2>> op;
    auto acc = op.template get_destination_cooperative_tensor<nax_unqual_t<decltype(tA)>, nax_unqual_t<decltype(tB)>, int32_t>();
    auto sA = tA.slice(0, m0);
    auto sB = tB.slice(0, n0);
    op.run(sA, sB, acc);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (ushort e = 0; e < acc.get_capacity(); ++e) {
        if (!acc.is_valid_element(e)) continue;
        auto idx = acc.get_multidimensional_index(e);
        int ln = int(idx[0]), lm = int(idx[1]);
        int gn = n0 + ln, gm = m0 + lm;
        if (gm < p.B && gn < p.n) {
            Y[ulong(gm) * ulong(p.n) + ulong(gn)] = float(acc[e]) * (sm_sx[lm] * sm_sw[ln]);
        }
    }
}

kernel void mtl_nax_gemm_i8_32x64_2sg_dyn_f16(
    device int8_t* W [[buffer(0)]],
    device int8_t* X [[buffer(1)]],
    device half* Y [[buffer(2)]],
    const device float* sw [[buffer(3)]],
    const device float* sx [[buffer(4)]],
    constant GemmParams& p [[buffer(5)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    int n0 = int(tgid.x) * 64;
    int m0 = int(tgid.y) * 32;
    if (m0 >= p.B || n0 >= p.n) return;
    threadgroup float sm_sw[64];
    threadgroup float sm_sx[32];
    sm_sw[tid] = (n0 + int(tid) < p.n) ? sw[n0 + int(tid)] : 0.0f;
    if (tid < 32u) sm_sx[tid] = (m0 + int(tid) < p.B) ? sx[m0 + int(tid)] : 0.0f;
    int m_pad = (p.B + 127) & ~127;
    int n_pad = (p.n + 127) & ~127;
    tensor<device int8_t, dextents<int, 2>, tensor_inline> tA(X, dextents<int, 2>(p.k, m_pad));
    tensor<device int8_t, dextents<int, 2>, tensor_inline> tB(W, dextents<int, 2>(p.k, n_pad));
    constexpr auto desc = matmul2d_descriptor(32, 64, dynamic_extent, false, true, false, matmul2d_descriptor::mode::multiply);
    matmul2d<desc, execution_simdgroups<2>> op;
    auto acc = op.template get_destination_cooperative_tensor<nax_unqual_t<decltype(tA)>, nax_unqual_t<decltype(tB)>, int32_t>();
    auto sA = tA.slice(0, m0);
    auto sB = tB.slice(0, n0);
    op.run(sA, sB, acc);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    alignas(16) threadgroup half sm_out[32 * 64];
    for (ushort e = 0; e < acc.get_capacity(); ++e) {
        if (!acc.is_valid_element(e)) continue;
        auto idx = acc.get_multidimensional_index(e);
        int ln = int(idx[0]), lm = int(idx[1]);
        float val = float(acc[e]) * (sm_sx[lm] * sm_sw[ln]);
        sm_out[lm * 64 + ln] = half(clamp(val, -65500.0f, 65500.0f));
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (m0 + 32 <= p.B && n0 + 64 <= p.n && (p.n & 7) == 0) {
        uint lane8 = tid & 7u;
        uint row0 = tid >> 3;
        for (uint r = row0; r < 32u; r += 8u) {
            *reinterpret_cast<device uint4*>(Y + ulong(m0 + int(r)) * ulong(p.n) + ulong(n0 + int(lane8) * 8)) =
                *reinterpret_cast<threadgroup uint4*>(sm_out + r * 64u + lane8 * 8u);
        }
    } else {
        int m_lim = min(32, p.B - m0);
        int n_lim = min(64, p.n - n0);
        for (int idx = int(tid); idx < m_lim * n_lim; idx += 64) {
            int lm = idx / n_lim;
            int ln = idx - lm * n_lim;
            Y[ulong(m0 + lm) * ulong(p.n) + ulong(n0 + ln)] = sm_out[lm * 64 + ln];
        }
    }
}

kernel void mtl_nax_gemm_i8_32x128_4sg_dyn(
    device int8_t* W [[buffer(0)]],
    device int8_t* X [[buffer(1)]],
    device float* Y [[buffer(2)]],
    const device float* sw [[buffer(3)]],
    const device float* sx [[buffer(4)]],
    constant GemmParams& p [[buffer(5)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    int n0 = int(tgid.x) * 128;
    int m0 = int(tgid.y) * 32;
    if (m0 >= p.B || n0 >= p.n) return;
    threadgroup float sm_sw[128];
    threadgroup float sm_sx[32];
    sm_sw[tid] = (n0 + int(tid) < p.n) ? sw[n0 + int(tid)] : 0.0f;
    if (tid < 32u) sm_sx[tid] = (m0 + int(tid) < p.B) ? sx[m0 + int(tid)] : 0.0f;
    int m_pad = (p.B + 127) & ~127;
    int n_pad = (p.n + 127) & ~127;
    tensor<device int8_t, dextents<int, 2>, tensor_inline> tA(X, dextents<int, 2>(p.k, m_pad));
    tensor<device int8_t, dextents<int, 2>, tensor_inline> tB(W, dextents<int, 2>(p.k, n_pad));
    constexpr auto desc = matmul2d_descriptor(32, 128, dynamic_extent, false, true, false, matmul2d_descriptor::mode::multiply);
    matmul2d<desc, execution_simdgroups<4>> op;
    auto acc = op.template get_destination_cooperative_tensor<nax_unqual_t<decltype(tA)>, nax_unqual_t<decltype(tB)>, int32_t>();
    auto sA = tA.slice(0, m0);
    auto sB = tB.slice(0, n0);
    op.run(sA, sB, acc);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (ushort e = 0; e < acc.get_capacity(); ++e) {
        if (!acc.is_valid_element(e)) continue;
        auto idx = acc.get_multidimensional_index(e);
        int ln = int(idx[0]), lm = int(idx[1]);
        int gn = n0 + ln, gm = m0 + lm;
        if (gm < p.B && gn < p.n) {
            Y[ulong(gm) * ulong(p.n) + ulong(gn)] = float(acc[e]) * (sm_sx[lm] * sm_sw[ln]);
        }
    }
}

kernel void mtl_nax_sh_gu_silu_i8_16x512(
    device int8_t* Wg [[buffer(0)]],
    const device float* swg [[buffer(1)]],
    device int8_t* Wu [[buffer(2)]],
    const device float* swu [[buffer(3)]],
    device int8_t* X [[buffer(4)]],
    const device float* sx [[buffer(5)]],
    device int8_t* dst_i8 [[buffer(6)]],
    device float* dst_sx [[buffer(7)]],
    constant GemmParams& p [[buffer(8)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    ushort sg [[simdgroup_index_in_threadgroup]],
    ushort lane [[thread_index_in_simdgroup]]
) {
    int m0 = int(tgid) * 16;
    if (m0 >= p.B) return;
    int m_pad = (p.B + 127) & ~127;
    int n_pad = 512;
    int n0 = int(sg) * 64;
    tensor<device int8_t, dextents<int, 2>, tensor_inline> tA(X, dextents<int, 2>(p.k, m_pad));
    tensor<device int8_t, dextents<int, 2>, tensor_inline> tBg(Wg, dextents<int, 2>(p.k, n_pad));
    tensor<device int8_t, dextents<int, 2>, tensor_inline> tBu(Wu, dextents<int, 2>(p.k, n_pad));
    constexpr auto desc = matmul2d_descriptor(16, 64, dynamic_extent, false, true, false, matmul2d_descriptor::mode::multiply);
    matmul2d<desc, execution_simdgroup> op;
    auto acc_g = op.template get_destination_cooperative_tensor<nax_unqual_t<decltype(tA)>, nax_unqual_t<decltype(tBg)>, int32_t>();
    auto acc_u = op.template get_destination_cooperative_tensor<nax_unqual_t<decltype(tA)>, nax_unqual_t<decltype(tBu)>, int32_t>();
    auto sA = tA.slice(0, m0);
    auto sBg = tBg.slice(0, n0);
    auto sBu = tBu.slice(0, n0);
    op.run(sA, sBg, acc_g);
    op.run(sA, sBu, acc_u);
    threadgroup float sm_sx[16];
    threadgroup float sm_swg[512];
    threadgroup float sm_swu[512];
    if (tid < 16u) sm_sx[tid] = (m0 + int(tid) < p.B) ? sx[m0 + int(tid)] : 0.0f;
    sm_swg[tid] = swg[tid];
    sm_swg[tid + 256u] = swg[tid + 256u];
    sm_swu[tid] = swu[tid];
    sm_swu[tid + 256u] = swu[tid + 256u];
    alignas(16) threadgroup half sm_act[16 * 512];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (ushort e = 0; e < acc_g.get_capacity(); ++e) {
        if (!acc_g.is_valid_element(e)) continue;
        auto idx = acc_g.get_multidimensional_index(e);
        int ln = int(idx[0]), lm = int(idx[1]);
        float rx = sm_sx[lm];
        int gn = n0 + ln;
        float g = float(acc_g[e]) * (rx * sm_swg[gn]);
        float u = float(acc_u[e]) * (rx * sm_swu[gn]);
        float y = (g / (1.0f + exp(-g))) * u;
        sm_act[lm * 512 + gn] = half(clamp(y, -65500.0f, 65500.0f));
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (int ri = 0; ri < 2; ++ri) {
        int r = int(sg) * 2 + ri;
        if (m0 + r >= p.B) continue;
        const threadgroup half4* row4 = reinterpret_cast<const threadgroup half4*>(sm_act + r * 512);
        half4 v0 = row4[lane];
        half4 v1 = row4[lane + 32u];
        half4 v2 = row4[lane + 64u];
        half4 v3 = row4[lane + 96u];
        half4 m4 = fmax(fmax(fabs(v0), fabs(v1)), fmax(fabs(v2), fabs(v3)));
        float lmx = float(fmax(fmax(m4.x, m4.y), fmax(m4.z, m4.w)));
        float rmx = simd_max(lmx);
        if (lane == 0u) dst_sx[m0 + r] = rmx * (1.0f / 127.0f);
        float inv_q = (rmx > 1e-8f) ? (127.0f / rmx) : 0.0f;
        device char4* out4 = reinterpret_cast<device char4*>(dst_i8 + ulong(m0 + r) * 512ul);
        out4[lane] = char4(clamp(rint(float4(v0) * inv_q), -127.0f, 127.0f));
        out4[lane + 32u] = char4(clamp(rint(float4(v1) * inv_q), -127.0f, 127.0f));
        out4[lane + 64u] = char4(clamp(rint(float4(v2) * inv_q), -127.0f, 127.0f));
        out4[lane + 96u] = char4(clamp(rint(float4(v3) * inv_q), -127.0f, 127.0f));
    }
}

kernel void mtl_nax_sh_gu_silu_i8_32x512(
    device int8_t* Wg [[buffer(0)]],
    const device float* swg [[buffer(1)]],
    device int8_t* Wu [[buffer(2)]],
    const device float* swu [[buffer(3)]],
    device int8_t* X [[buffer(4)]],
    const device float* sx [[buffer(5)]],
    device int8_t* dst_i8 [[buffer(6)]],
    device float* dst_sx [[buffer(7)]],
    constant GemmParams& p [[buffer(8)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    ushort sg [[simdgroup_index_in_threadgroup]],
    ushort lane [[thread_index_in_simdgroup]]
) {
    int m0 = int(tgid) * 32;
    if (m0 >= p.B) return;
    int m_pad = (p.B + 127) & ~127;
    int n_pad = 512;
    int n0 = int(sg) * 64;
    tensor<device int8_t, dextents<int, 2>, tensor_inline> tA(X, dextents<int, 2>(p.k, m_pad));
    tensor<device int8_t, dextents<int, 2>, tensor_inline> tBg(Wg, dextents<int, 2>(p.k, n_pad));
    tensor<device int8_t, dextents<int, 2>, tensor_inline> tBu(Wu, dextents<int, 2>(p.k, n_pad));
    constexpr auto desc = matmul2d_descriptor(32, 64, dynamic_extent, false, true, false, matmul2d_descriptor::mode::multiply);
    matmul2d<desc, execution_simdgroup> op;
    auto acc_g = op.template get_destination_cooperative_tensor<nax_unqual_t<decltype(tA)>, nax_unqual_t<decltype(tBg)>, int32_t>();
    auto acc_u = op.template get_destination_cooperative_tensor<nax_unqual_t<decltype(tA)>, nax_unqual_t<decltype(tBu)>, int32_t>();
    auto sA = tA.slice(0, m0);
    auto sBg = tBg.slice(0, n0);
    auto sBu = tBu.slice(0, n0);
    op.run(sA, sBg, acc_g);
    op.run(sA, sBu, acc_u);
    threadgroup float sm_sx[32];
    threadgroup float sm_swg[512];
    threadgroup float sm_swu[512];
    if (tid < 32u) sm_sx[tid] = (m0 + int(tid) < p.B) ? sx[m0 + int(tid)] : 0.0f;
    sm_swg[tid] = swg[tid];
    sm_swg[tid + 256u] = swg[tid + 256u];
    sm_swu[tid] = swu[tid];
    sm_swu[tid + 256u] = swu[tid + 256u];
    alignas(16) threadgroup half sm_act[16 * 512];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (int pass = 0; pass < 2; ++pass) {
        int r_base = pass * 16;
        for (ushort e = 0; e < acc_g.get_capacity(); ++e) {
            if (!acc_g.is_valid_element(e)) continue;
            auto idx = acc_g.get_multidimensional_index(e);
            int lm = int(idx[1]);
            if (lm < r_base || lm >= r_base + 16) continue;
            int ln = int(idx[0]);
            float rx = sm_sx[lm];
            int gn = n0 + ln;
            float g = float(acc_g[e]) * (rx * sm_swg[gn]);
            float u = float(acc_u[e]) * (rx * sm_swu[gn]);
            float y = (g / (1.0f + exp(-g))) * u;
            sm_act[(lm - r_base) * 512 + gn] = half(clamp(y, -65500.0f, 65500.0f));
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (int ri = 0; ri < 2; ++ri) {
            int rl = int(sg) * 2 + ri;
            int r = r_base + rl;
            if (m0 + r >= p.B) continue;
            const threadgroup half4* row4 = reinterpret_cast<const threadgroup half4*>(sm_act + rl * 512);
            half4 v0 = row4[lane];
            half4 v1 = row4[lane + 32u];
            half4 v2 = row4[lane + 64u];
            half4 v3 = row4[lane + 96u];
            half4 m4 = fmax(fmax(fabs(v0), fabs(v1)), fmax(fabs(v2), fabs(v3)));
            float lmx = float(fmax(fmax(m4.x, m4.y), fmax(m4.z, m4.w)));
            float rmx = simd_max(lmx);
            if (lane == 0u) dst_sx[m0 + r] = rmx * (1.0f / 127.0f);
            float inv_q = (rmx > 1e-8f) ? (127.0f / rmx) : 0.0f;
            device char4* out4 = reinterpret_cast<device char4*>(dst_i8 + ulong(m0 + r) * 512ul);
            out4[lane] = char4(clamp(rint(float4(v0) * inv_q), -127.0f, 127.0f));
            out4[lane + 32u] = char4(clamp(rint(float4(v1) * inv_q), -127.0f, 127.0f));
            out4[lane + 64u] = char4(clamp(rint(float4(v2) * inv_q), -127.0f, 127.0f));
            out4[lane + 96u] = char4(clamp(rint(float4(v3) * inv_q), -127.0f, 127.0f));
        }
        if (pass == 0) threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

static inline uint2 qsa_walk16(uint at, uint gx, uint gy) {
    uint sw = 16u;
    uint grp = at / (sw * gy);
    uint rem = at - grp * (sw * gy);
    uint gw = min(sw, gx - grp * sw);
    uint ty = rem / gw;
    uint tx = grp * sw + (rem - ty * gw);
    return uint2(tx, ty);
}

struct DenseGuW8Params { int n_ff; int k_dim; int B; int act_kind; };

kernel void mtl_nax_gu_act_w8a8_64x128_f16(
    device int8_t* Wg [[buffer(0)]],
    const device float* swg [[buffer(1)]],
    device int8_t* Wu [[buffer(2)]],
    const device float* swu [[buffer(3)]],
    device int8_t* X [[buffer(4)]],
    const device float* sx [[buffer(5)]],
    device half* act_f16 [[buffer(6)]],
    constant DenseGuW8Params& p [[buffer(7)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    uint gx = uint((p.n_ff + 127) >> 7);
    uint gy = uint((p.B + 63) >> 6);
    uint at = tgid.y * 16u + tgid.x;
    if (at >= gx * gy) return;
    uint2 tl = qsa_walk16(at, gx, gy);
    int n0 = int(tl.x) * 128;
    int m0 = int(tl.y) * 64;
    if (n0 >= p.n_ff || m0 >= p.B) return;
    int nb = min(64, p.B - m0);
    int m_pad = (p.B + 127) & ~127;
    int n_pad = (p.n_ff + 127) & ~127;
    threadgroup float sm_sx[64];
    threadgroup float sm_swg[128];
    threadgroup float sm_swu[128];
    if (tid < 64u) sm_sx[tid] = (int(tid) < nb) ? sx[m0 + int(tid)] : 0.0f;
    sm_swg[tid] = swg[n0 + int(tid)];
    sm_swu[tid] = swu[n0 + int(tid)];
    tensor<device int8_t, dextents<int, 2>, tensor_inline> tA(X, dextents<int, 2>(p.k_dim, m_pad));
    tensor<device int8_t, dextents<int, 2>, tensor_inline> tBg(Wg, dextents<int, 2>(p.k_dim, n_pad));
    tensor<device int8_t, dextents<int, 2>, tensor_inline> tBu(Wu, dextents<int, 2>(p.k_dim, n_pad));
    constexpr auto desc = matmul2d_descriptor(64, 128, dynamic_extent, false, true, false, matmul2d_descriptor::mode::multiply);
    matmul2d<desc, execution_simdgroups<4>> op;
    auto acc_g = op.template get_destination_cooperative_tensor<nax_unqual_t<decltype(tA)>, nax_unqual_t<decltype(tBg)>, int32_t>();
    auto acc_u = op.template get_destination_cooperative_tensor<nax_unqual_t<decltype(tA)>, nax_unqual_t<decltype(tBu)>, int32_t>();
    auto sA = tA.slice(0, m0);
    auto sBg = tBg.slice(0, n0);
    auto sBu = tBu.slice(0, n0);
    op.run(sA, sBg, acc_g);
    op.run(sA, sBu, acc_u);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (ushort i = 0; i < acc_g.get_capacity(); ++i) {
        if (!acc_g.is_valid_element(i)) continue;
        auto idx = acc_g.get_multidimensional_index(i);
        int lm = int(idx[1]);
        if (lm < nb) {
            int ln = int(idx[0]);
            float sxv = sm_sx[lm];
            float g = float(acc_g[i]) * (sxv * sm_swg[ln]);
            float u = float(acc_u[i]) * (sxv * sm_swu[ln]);
            act_f16[ulong(m0 + lm) * ulong(p.n_ff) + ulong(n0 + ln)] = half(clamp(nax_q4hc_act(g, u, p.act_kind), -65500.0f, 65500.0f));
        }
    }
}

kernel void mtl_nax_gu_act_w8a8_64x128_8sg_f16(
    device int8_t* Wg [[buffer(0)]],
    const device float* swg [[buffer(1)]],
    device int8_t* Wu [[buffer(2)]],
    const device float* swu [[buffer(3)]],
    device int8_t* X [[buffer(4)]],
    const device float* sx [[buffer(5)]],
    device half* act_f16 [[buffer(6)]],
    constant DenseGuW8Params& p [[buffer(7)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    uint gx = uint((p.n_ff + 127) >> 7);
    uint gy = uint((p.B + 63) >> 6);
    uint at = tgid.y * 16u + tgid.x;
    if (at >= gx * gy) return;
    uint2 tl = qsa_walk16(at, gx, gy);
    int n0 = int(tl.x) * 128;
    int m0 = int(tl.y) * 64;
    if (n0 >= p.n_ff || m0 >= p.B) return;
    int nb = min(64, p.B - m0);
    int m_pad = (p.B + 127) & ~127;
    int n_pad = (p.n_ff + 127) & ~127;
    threadgroup float sm_sx[64];
    threadgroup float sm_swg[128];
    threadgroup float sm_swu[128];
    if (tid < 64u) sm_sx[tid] = (int(tid) < nb) ? sx[m0 + int(tid)] : 0.0f;
    if (tid < 128u) {
        sm_swg[tid] = swg[n0 + int(tid)];
        sm_swu[tid] = swu[n0 + int(tid)];
    }
    tensor<device int8_t, dextents<int, 2>, tensor_inline> tA(X, dextents<int, 2>(p.k_dim, m_pad));
    tensor<device int8_t, dextents<int, 2>, tensor_inline> tBg(Wg, dextents<int, 2>(p.k_dim, n_pad));
    tensor<device int8_t, dextents<int, 2>, tensor_inline> tBu(Wu, dextents<int, 2>(p.k_dim, n_pad));
    constexpr auto desc = matmul2d_descriptor(64, 128, dynamic_extent, false, true, false, matmul2d_descriptor::mode::multiply);
    matmul2d<desc, execution_simdgroups<8>> op;
    auto acc_g = op.template get_destination_cooperative_tensor<nax_unqual_t<decltype(tA)>, nax_unqual_t<decltype(tBg)>, int32_t>();
    auto acc_u = op.template get_destination_cooperative_tensor<nax_unqual_t<decltype(tA)>, nax_unqual_t<decltype(tBu)>, int32_t>();
    auto sA = tA.slice(0, m0);
    auto sBg = tBg.slice(0, n0);
    auto sBu = tBu.slice(0, n0);
    op.run(sA, sBg, acc_g);
    op.run(sA, sBu, acc_u);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    alignas(16) threadgroup half sm_out[64 * 128];
    for (ushort i = 0; i < acc_g.get_capacity(); ++i) {
        if (!acc_g.is_valid_element(i)) continue;
        auto idx = acc_g.get_multidimensional_index(i);
        int lm = int(idx[1]);
        int ln = int(idx[0]);
        float sxv = sm_sx[lm];
        float g = float(acc_g[i]) * (sxv * sm_swg[ln]);
        float u = float(acc_u[i]) * (sxv * sm_swu[ln]);
        sm_out[lm * 128 + ln] = half(clamp(nax_q4hc_act(g, u, p.act_kind), -65500.0f, 65500.0f));
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (nb == 64 && (p.n_ff & 7) == 0) {
        uint lane16 = tid & 15u;
        uint row0 = tid >> 4;
        for (uint r = row0; r < 64u; r += 16u) {
            *reinterpret_cast<device uint4*>(act_f16 + ulong(m0 + int(r)) * ulong(p.n_ff) + ulong(n0 + int(lane16) * 8)) =
                *reinterpret_cast<threadgroup uint4*>(sm_out + r * 128u + lane16 * 8u);
        }
    } else {
        for (int idx = int(tid); idx < nb * 128; idx += 256) {
            int lm = idx >> 7;
            int ln = idx & 127;
            act_f16[ulong(m0 + lm) * ulong(p.n_ff) + ulong(n0 + ln)] = sm_out[lm * 128 + ln];
        }
    }
}

kernel void mtl_nax_gu_act_w8a8_128x64_8sg_f16(
    device int8_t* Wg [[buffer(0)]],
    const device float* swg [[buffer(1)]],
    device int8_t* Wu [[buffer(2)]],
    const device float* swu [[buffer(3)]],
    device int8_t* X [[buffer(4)]],
    const device float* sx [[buffer(5)]],
    device half* act_f16 [[buffer(6)]],
    constant DenseGuW8Params& p [[buffer(7)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    uint gx = uint((p.n_ff + 63) >> 6);
    uint gy = uint((p.B + 127) >> 7);
    uint at = tgid.y * 16u + tgid.x;
    if (at >= gx * gy) return;
    uint2 tl = qsa_walk16(at, gx, gy);
    int n0 = int(tl.x) * 64;
    int m0 = int(tl.y) * 128;
    if (n0 >= p.n_ff || m0 >= p.B) return;
    int nb = min(128, p.B - m0);
    int m_pad = (p.B + 127) & ~127;
    int n_pad = (p.n_ff + 127) & ~127;
    threadgroup float sm_sx[128];
    threadgroup float sm_swg[64];
    threadgroup float sm_swu[64];
    if (tid < 128u) sm_sx[tid] = (int(tid) < nb) ? sx[m0 + int(tid)] : 0.0f;
    if (tid < 64u) {
        sm_swg[tid] = swg[n0 + int(tid)];
        sm_swu[tid] = swu[n0 + int(tid)];
    }
    tensor<device int8_t, dextents<int, 2>, tensor_inline> tA(X, dextents<int, 2>(p.k_dim, m_pad));
    tensor<device int8_t, dextents<int, 2>, tensor_inline> tBg(Wg, dextents<int, 2>(p.k_dim, n_pad));
    tensor<device int8_t, dextents<int, 2>, tensor_inline> tBu(Wu, dextents<int, 2>(p.k_dim, n_pad));
    constexpr auto desc = matmul2d_descriptor(128, 64, dynamic_extent, false, true, false, matmul2d_descriptor::mode::multiply);
    matmul2d<desc, execution_simdgroups<8>> op;
    auto acc_g = op.template get_destination_cooperative_tensor<nax_unqual_t<decltype(tA)>, nax_unqual_t<decltype(tBg)>, int32_t>();
    auto acc_u = op.template get_destination_cooperative_tensor<nax_unqual_t<decltype(tA)>, nax_unqual_t<decltype(tBu)>, int32_t>();
    auto sA = tA.slice(0, m0);
    auto sBg = tBg.slice(0, n0);
    auto sBu = tBu.slice(0, n0);
    op.run(sA, sBg, acc_g);
    op.run(sA, sBu, acc_u);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    alignas(16) threadgroup half sm_out[128 * 64];
    for (ushort i = 0; i < acc_g.get_capacity(); ++i) {
        if (!acc_g.is_valid_element(i)) continue;
        auto idx = acc_g.get_multidimensional_index(i);
        int lm = int(idx[1]);
        int ln = int(idx[0]);
        float sxv = sm_sx[lm];
        float g = float(acc_g[i]) * (sxv * sm_swg[ln]);
        float u = float(acc_u[i]) * (sxv * sm_swu[ln]);
        sm_out[lm * 64 + ln] = half(clamp(nax_q4hc_act(g, u, p.act_kind), -65500.0f, 65500.0f));
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (nb == 128 && (p.n_ff & 7) == 0) {
        uint lane8 = tid & 7u;
        uint row0 = tid >> 3;
        for (uint r = row0; r < 128u; r += 32u) {
            *reinterpret_cast<device uint4*>(act_f16 + ulong(m0 + int(r)) * ulong(p.n_ff) + ulong(n0 + int(lane8) * 8)) =
                *reinterpret_cast<threadgroup uint4*>(sm_out + r * 64u + lane8 * 8u);
        }
    } else {
        for (int idx = int(tid); idx < nb * 64; idx += 256) {
            int lm = idx >> 6;
            int ln = idx & 63;
            act_f16[ulong(m0 + lm) * ulong(p.n_ff) + ulong(n0 + ln)] = sm_out[lm * 64 + ln];
        }
    }
}

kernel void mtl_nax_gemm_i8_32x128_4sg_dyn_f16(
    device int8_t* W [[buffer(0)]],
    device int8_t* X [[buffer(1)]],
    device half* Y [[buffer(2)]],
    const device float* sw [[buffer(3)]],
    const device float* sx [[buffer(4)]],
    constant GemmParams& p [[buffer(5)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    int n0 = int(tgid.x) * 128;
    int m0 = int(tgid.y) * 32;
    if (m0 >= p.B || n0 >= p.n) return;
    threadgroup float sm_sw[128];
    threadgroup float sm_sx[32];
    sm_sw[tid] = (n0 + int(tid) < p.n) ? sw[n0 + int(tid)] : 0.0f;
    if (tid < 32u) sm_sx[tid] = (m0 + int(tid) < p.B) ? sx[m0 + int(tid)] : 0.0f;
    int m_pad = (p.B + 127) & ~127;
    int n_pad = (p.n + 127) & ~127;
    tensor<device int8_t, dextents<int, 2>, tensor_inline> tA(X, dextents<int, 2>(p.k, m_pad));
    tensor<device int8_t, dextents<int, 2>, tensor_inline> tB(W, dextents<int, 2>(p.k, n_pad));
    constexpr auto desc = matmul2d_descriptor(32, 128, dynamic_extent, false, true, false, matmul2d_descriptor::mode::multiply);
    matmul2d<desc, execution_simdgroups<4>> op;
    auto acc = op.template get_destination_cooperative_tensor<nax_unqual_t<decltype(tA)>, nax_unqual_t<decltype(tB)>, int32_t>();
    auto sA = tA.slice(0, m0);
    auto sB = tB.slice(0, n0);
    op.run(sA, sB, acc);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    alignas(16) threadgroup half sm_out[32 * 128];
    for (ushort e = 0; e < acc.get_capacity(); ++e) {
        if (!acc.is_valid_element(e)) continue;
        auto idx = acc.get_multidimensional_index(e);
        int ln = int(idx[0]), lm = int(idx[1]);
        float val = float(acc[e]) * (sm_sx[lm] * sm_sw[ln]);
        sm_out[lm * 128 + ln] = half(clamp(val, -65500.0f, 65500.0f));
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (m0 + 32 <= p.B && n0 + 128 <= p.n && (p.n & 7) == 0) {
        uint lane16 = tid & 15u;
        uint row0 = tid >> 4;
        for (uint r = row0; r < 32u; r += 8u) {
            *reinterpret_cast<device uint4*>(Y + ulong(m0 + int(r)) * ulong(p.n) + ulong(n0 + int(lane16) * 8)) =
                *reinterpret_cast<threadgroup uint4*>(sm_out + r * 128u + lane16 * 8u);
        }
    } else {
        int m_lim = min(32, p.B - m0);
        int n_lim = min(128, p.n - n0);
        for (int idx = int(tid); idx < m_lim * n_lim; idx += 128) {
            int lm = idx / n_lim;
            int ln = idx - lm * n_lim;
            Y[ulong(m0 + lm) * ulong(p.n) + ulong(n0 + ln)] = sm_out[lm * 128 + ln];
        }
    }
}

kernel void mtl_nax_gemm_i8_64x128_4sg_w8_f16(
    device int8_t* W [[buffer(0)]],
    device int8_t* X [[buffer(1)]],
    device half* Y [[buffer(2)]],
    const device float* sw [[buffer(3)]],
    const device float* sx [[buffer(4)]],
    constant GemmParams& p [[buffer(5)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    uint gx = uint((p.n + 127) >> 7);
    uint gy = uint((p.B + 63) >> 6);
    uint at = tgid.y * gx + tgid.x;
    if (at >= gx * gy) return;
    uint sw_b = 8u;
    uint grp = at / (sw_b * gy);
    uint rem = at - grp * (sw_b * gy);
    uint gw = min(sw_b, gx - grp * sw_b);
    uint ty = rem / gw;
    uint tx = grp * sw_b + (rem - ty * gw);
    int n0 = int(tx) * 128;
    int m0 = int(ty) * 64;
    if (m0 >= p.B || n0 >= p.n) return;
    threadgroup float sm_sw[128];
    threadgroup float sm_sx[64];
    sm_sw[tid] = (n0 + int(tid) < p.n) ? sw[n0 + int(tid)] : 0.0f;
    if (tid < 64u) sm_sx[tid] = (m0 + int(tid) < p.B) ? sx[m0 + int(tid)] : 0.0f;
    int m_pad = (p.B + 127) & ~127;
    int n_pad = (p.n + 127) & ~127;
    tensor<device int8_t, dextents<int, 2>, tensor_inline> tA(X, dextents<int, 2>(p.k, m_pad));
    tensor<device int8_t, dextents<int, 2>, tensor_inline> tB(W, dextents<int, 2>(p.k, n_pad));
    constexpr auto desc = matmul2d_descriptor(64, 128, dynamic_extent, false, true, false, matmul2d_descriptor::mode::multiply);
    matmul2d<desc, execution_simdgroups<4>> op;
    auto acc = op.template get_destination_cooperative_tensor<nax_unqual_t<decltype(tA)>, nax_unqual_t<decltype(tB)>, int32_t>();
    auto sA = tA.slice(0, m0);
    auto sB = tB.slice(0, n0);
    op.run(sA, sB, acc);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    alignas(16) threadgroup half sm_out[64 * 128];
    for (ushort e = 0; e < acc.get_capacity(); ++e) {
        if (!acc.is_valid_element(e)) continue;
        auto idx = acc.get_multidimensional_index(e);
        int ln = int(idx[0]), lm = int(idx[1]);
        float val = float(acc[e]) * (sm_sx[lm] * sm_sw[ln]);
        sm_out[lm * 128 + ln] = half(clamp(val, -65500.0f, 65500.0f));
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (m0 + 64 <= p.B && n0 + 128 <= p.n && (p.n & 7) == 0) {
        uint lane16 = tid & 15u;
        uint row0 = tid >> 4;
        for (uint r = row0; r < 64u; r += 8u) {
            *reinterpret_cast<device uint4*>(Y + ulong(m0 + int(r)) * ulong(p.n) + ulong(n0 + int(lane16) * 8)) =
                *reinterpret_cast<threadgroup uint4*>(sm_out + r * 128u + lane16 * 8u);
        }
    } else {
        int m_lim = min(64, p.B - m0);
        int n_lim = min(128, p.n - n0);
        for (int idx = int(tid); idx < m_lim * n_lim; idx += 128) {
            int lm = idx / n_lim;
            int ln = idx - lm * n_lim;
            Y[ulong(m0 + lm) * ulong(p.n) + ulong(n0 + ln)] = sm_out[lm * 128 + ln];
        }
    }
}

kernel void mtl_nax_gemm_i8_64x128_4sg_nt_f16(
    device int8_t* W [[buffer(0)]],
    device int8_t* X [[buffer(1)]],
    device half* Y [[buffer(2)]],
    const device float* sw [[buffer(3)]],
    const device float* sx [[buffer(4)]],
    constant GemmParams& p [[buffer(5)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    uint gx = uint((p.n + 127) >> 7);
    uint gy = uint((p.B + 63) >> 6);
    uint at = tgid.y * 16u + tgid.x;
    if (at >= gx * gy) return;
    uint2 tile = qsa_walk16(at, gx, gy);
    int n0 = int(tile.x) * 128;
    int m0 = int(tile.y) * 64;
    if (m0 >= p.B || n0 >= p.n) return;
    threadgroup float sm_sw[128];
    threadgroup float sm_sx[64];
    sm_sw[tid] = (n0 + int(tid) < p.n) ? sw[n0 + int(tid)] : 0.0f;
    if (tid < 64u) sm_sx[tid] = (m0 + int(tid) < p.B) ? sx[m0 + int(tid)] : 0.0f;
    int m_pad = (p.B + 127) & ~127;
    int n_pad = (p.n + 127) & ~127;
    tensor<device int8_t, dextents<int, 2>, tensor_inline> tA(X, dextents<int, 2>(p.k, m_pad));
    tensor<device int8_t, dextents<int, 2>, tensor_inline> tB(W, dextents<int, 2>(p.k, n_pad));
    constexpr auto desc = matmul2d_descriptor(64, 128, dynamic_extent, false, true, false, matmul2d_descriptor::mode::multiply);
    matmul2d<desc, execution_simdgroups<4>> op;
    auto acc = op.template get_destination_cooperative_tensor<nax_unqual_t<decltype(tA)>, nax_unqual_t<decltype(tB)>, int32_t>();
    auto sA = tA.slice(0, m0);
    auto sB = tB.slice(0, n0);
    op.run(sA, sB, acc);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (ushort e = 0; e < acc.get_capacity(); ++e) {
        if (!acc.is_valid_element(e)) continue;
        auto idx = acc.get_multidimensional_index(e);
        int ln = int(idx[0]), lm = int(idx[1]);
        int gn = n0 + ln, gm = m0 + lm;
        if (gm < p.B && gn < p.n) {
            float v = float(acc[e]) * (sm_sx[lm] * sm_sw[ln]);
            Y[ulong(gm) * ulong(p.n) + ulong(gn)] = half(clamp(v, -65500.0f, 65500.0f));
        }
    }
}

kernel void mtl_nax_gemm_i8_64x128_4sg_nt(
    device int8_t* W [[buffer(0)]],
    device int8_t* X [[buffer(1)]],
    device float* Y [[buffer(2)]],
    const device float* sw [[buffer(3)]],
    const device float* sx [[buffer(4)]],
    constant GemmParams& p [[buffer(5)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    uint gx = uint((p.n + 127) >> 7);
    uint gy = uint((p.B + 63) >> 6);
    uint at = tgid.y * 16u + tgid.x;
    if (at >= gx * gy) return;
    uint2 tile = qsa_walk16(at, gx, gy);
    int n0 = int(tile.x) * 128;
    int m0 = int(tile.y) * 64;
    if (m0 >= p.B || n0 >= p.n) return;
    threadgroup float sm_sw[128];
    threadgroup float sm_sx[64];
    sm_sw[tid] = (n0 + int(tid) < p.n) ? sw[n0 + int(tid)] : 0.0f;
    if (tid < 64u) sm_sx[tid] = (m0 + int(tid) < p.B) ? sx[m0 + int(tid)] : 0.0f;
    int m_pad = (p.B + 127) & ~127;
    int n_pad = (p.n + 127) & ~127;
    tensor<device int8_t, dextents<int, 2>, tensor_inline> tA(X, dextents<int, 2>(p.k, m_pad));
    tensor<device int8_t, dextents<int, 2>, tensor_inline> tB(W, dextents<int, 2>(p.k, n_pad));
    constexpr auto desc = matmul2d_descriptor(64, 128, dynamic_extent, false, true, false, matmul2d_descriptor::mode::multiply);
    matmul2d<desc, execution_simdgroups<4>> op;
    auto acc = op.template get_destination_cooperative_tensor<nax_unqual_t<decltype(tA)>, nax_unqual_t<decltype(tB)>, int32_t>();
    auto sA = tA.slice(0, m0);
    auto sB = tB.slice(0, n0);
    op.run(sA, sB, acc);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (ushort e = 0; e < acc.get_capacity(); ++e) {
        if (!acc.is_valid_element(e)) continue;
        auto idx = acc.get_multidimensional_index(e);
        int ln = int(idx[0]), lm = int(idx[1]);
        int gn = n0 + ln, gm = m0 + lm;
        if (gm < p.B && gn < p.n) {
            Y[ulong(gm) * ulong(p.n) + ulong(gn)] = float(acc[e]) * (sm_sx[lm] * sm_sw[ln]);
        }
    }
}

kernel void mtl_nax_gemm_i8_128x128_8sg_nt_f16(
    device int8_t* W [[buffer(0)]],
    device int8_t* X [[buffer(1)]],
    device half* Y [[buffer(2)]],
    const device float* sw [[buffer(3)]],
    const device float* sx [[buffer(4)]],
    constant GemmParams& p [[buffer(5)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    uint gx = uint((p.n + 127) >> 7);
    uint gy = uint((p.B + 127) >> 7);
    uint at = tgid.y * 16u + tgid.x;
    if (at >= gx * gy) return;
    uint2 tile = qsa_walk16(at, gx, gy);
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
    device half* Ybase = Y + ulong(m0) * ulong(p.n) + ulong(n0);
    if (m0 + 128 <= p.B && n0 + 128 <= p.n) {
        for (ushort e = 0; e < acc.get_capacity(); ++e) {
            if (!acc.is_valid_element(e)) continue;
            auto idx = acc.get_multidimensional_index(e);
            int ln = int(idx[0]), lm = int(idx[1]);
            float v = float(acc[e]) * (sm_sx[lm] * sm_sw[ln]);
            Ybase[ulong(lm) * ulong(p.n) + ulong(ln)] = half(clamp(v, -65500.0f, 65500.0f));
        }
    } else {
        for (ushort e = 0; e < acc.get_capacity(); ++e) {
            if (!acc.is_valid_element(e)) continue;
            auto idx = acc.get_multidimensional_index(e);
            int ln = int(idx[0]), lm = int(idx[1]);
            int gn = n0 + ln, gm = m0 + lm;
            if (gm < p.B && gn < p.n) {
                float v = float(acc[e]) * (sm_sx[lm] * sm_sw[ln]);
                Y[ulong(gm) * ulong(p.n) + ulong(gn)] = half(clamp(v, -65500.0f, 65500.0f));
            }
        }
    }
}

kernel void mtl_nax_gemm_i8_128x128_8sg_nt(
    device int8_t* W [[buffer(0)]],
    device int8_t* X [[buffer(1)]],
    device float* Y [[buffer(2)]],
    const device float* sw [[buffer(3)]],
    const device float* sx [[buffer(4)]],
    constant GemmParams& p [[buffer(5)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    uint gx = uint((p.n + 127) >> 7);
    uint gy = uint((p.B + 127) >> 7);
    uint at = tgid.y * 16u + tgid.x;
    if (at >= gx * gy) return;
    uint2 tile = qsa_walk16(at, gx, gy);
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
        int ln = int(idx[0]), lm = int(idx[1]);
        int gn = n0 + ln, gm = m0 + lm;
        if (gm < p.B && gn < p.n) {
            Y[ulong(gm) * ulong(p.n) + ulong(gn)] = float(acc[e]) * (sm_sx[lm] * sm_sw[ln]);
        }
    }
}

