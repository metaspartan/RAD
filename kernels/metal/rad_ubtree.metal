struct UbtGqaTreeParams {
    int pos0;
    int b_cnt;
    int n_head;
    int n_head_kv;
    int dh;
    int swa_window;
    float softcap;
    int has_anc;
    int n_splits;
};

kernel void mtl_llm_gqa_tree_splitk_dpos(
    const device float* q [[buffer(0)]],
    const device half* kc [[buffer(1)]],
    const device half* vc [[buffer(2)]],
    const device ulong* d_tree_anc [[buffer(3)]],
    const device int* d_pos0 [[buffer(4)]],
    device float* sk_m [[buffer(5)]],
    device float* sk_l [[buffer(6)]],
    device float* sk_o [[buffer(7)]],
    constant UbtGqaTreeParams& p [[buffer(8)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    int kh = int(tgid.x);
    int sp = int(tgid.z);
    int gqa = p.n_head / p.n_head_kv;
    int total_q = gqa * p.b_cnt;
    int wid = int(tid >> 5);
    int lane = int(tid & 31u);
    int qi = int(tgid.y) * 8 + wid;
    bool active = (kh < p.n_head_kv && qi < total_q);
    int t = active ? (qi / gqa) : 0;
    int h = active ? (kh * gqa + (qi % gqa)) : 0;
    int pos0 = d_pos0[0];
    int end_all = pos0 + p.b_cnt;
    int start_all = (p.swa_window > 0 && end_all > p.swa_window) ? (end_all - p.swa_window) : 0;
    int span = end_all - start_all;
    int chunk = (span + p.n_splits - 1) / p.n_splits;
    int s_beg = start_all + sp * chunk;
    int s_end = min(end_all, s_beg + chunk);
    const float LOG2E = 1.4426950408889634f;
    float scale = rsqrt(float(p.dh)) * (p.softcap > 0.0f ? 1.0f : LOG2E);
    ulong anc = (active && p.has_anc != 0) ? d_tree_anc[t] : ~0ul;

    int d_per_lane = (p.dh + 31) >> 5;
    float q_reg[8];
    float o_reg[8];
    if (active) {
        const device float* qh = q + (ulong(t) * ulong(p.n_head) + ulong(h)) * ulong(p.dh);
        for (int i = 0; i < d_per_lane; ++i) {
            int d = lane + i * 32;
            q_reg[i] = (d < p.dh) ? (qh[d] * scale) : 0.0f;
            o_reg[i] = 0.0f;
        }
    }

    threadgroup half sm_k[8 * 256];
    threadgroup half sm_v[8 * 256];

    float m_loc = -1e30f;
    float l_loc = 0.0f;
    for (int s0 = s_beg; s0 < s_end; s0 += 8) {
        int s_load = s0 + wid;
        if (s_load < s_end) {
            ulong off = (ulong(s_load) * ulong(p.n_head_kv) + ulong(kh)) * ulong(p.dh);
            for (int d = lane; d < p.dh; d += 32) {
                sm_k[wid * 256 + d] = kc[off + ulong(d)];
                sm_v[wid * 256 + d] = vc[off + ulong(d)];
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (active) {
            int tile_n = s_end - s0;
            if (tile_n > 8) tile_n = 8;
            for (int k = 0; k < tile_n; ++k) {
                int s = s0 + k;
                if (s >= pos0) {
                    int j = s - pos0;
                    if (((anc >> uint(j)) & 1ul) == 0ul) continue;
                }
                const threadgroup half* kp = sm_k + k * 256;
                const threadgroup half* vp = sm_v + k * 256;
                float dot = 0.0f;
                for (int i = 0; i < d_per_lane; ++i) {
                    int d = lane + i * 32;
                    if (d < p.dh) dot = fma(q_reg[i], float(kp[d]), dot);
                }
                dot = simd_sum(dot);
                if (p.softcap > 0.0f) dot = p.softcap * tanh(dot / p.softcap) * LOG2E;
                if (dot > m_loc) {
                    float eo = exp2(m_loc - dot);
                    l_loc = fma(l_loc, eo, 1.0f);
                    m_loc = dot;
                    for (int i = 0; i < d_per_lane; ++i) {
                        int d = lane + i * 32;
                        float vv = (d < p.dh) ? float(vp[d]) : 0.0f;
                        o_reg[i] = fma(o_reg[i], eo, vv);
                    }
                } else {
                    float ec = exp2(dot - m_loc);
                    l_loc += ec;
                    for (int i = 0; i < d_per_lane; ++i) {
                        int d = lane + i * 32;
                        float vv = (d < p.dh) ? float(vp[d]) : 0.0f;
                        o_reg[i] = fma(ec, vv, o_reg[i]);
                    }
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (active) {
        ulong sidx = (ulong(t) * ulong(p.n_head) + ulong(h)) * ulong(p.n_splits) + ulong(sp);
        if (lane == 0) {
            sk_m[sidx] = m_loc;
            sk_l[sidx] = l_loc;
        }
        device float* op = sk_o + sidx * ulong(p.dh);
        for (int i = 0; i < d_per_lane; ++i) {
            int d = lane + i * 32;
            if (d < p.dh) op[d] = o_reg[i];
        }
    }
}

kernel void mtl_llm_gqa_tree_splitk(
    const device float* q [[buffer(0)]],
    const device half* kc [[buffer(1)]],
    const device half* vc [[buffer(2)]],
    const device ulong* d_tree_anc [[buffer(3)]],
    device float* sk_m [[buffer(4)]],
    device float* sk_l [[buffer(5)]],
    device float* sk_o [[buffer(6)]],
    constant UbtGqaTreeParams& p [[buffer(7)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    int kh = int(tgid.x);
    int sp = int(tgid.z);
    int gqa = p.n_head / p.n_head_kv;
    int total_q = gqa * p.b_cnt;
    int wid = int(tid >> 5);
    int lane = int(tid & 31u);
    int qi = int(tgid.y) * 8 + wid;
    bool active = (kh < p.n_head_kv && qi < total_q);
    int t = active ? (qi / gqa) : 0;
    int h = active ? (kh * gqa + (qi % gqa)) : 0;
    int end_all = p.pos0 + p.b_cnt;
    int start_all = (p.swa_window > 0 && end_all > p.swa_window) ? (end_all - p.swa_window) : 0;
    int span = end_all - start_all;
    int chunk = (span + p.n_splits - 1) / p.n_splits;
    int s_beg = start_all + sp * chunk;
    int s_end = min(end_all, s_beg + chunk);
    const float LOG2E = 1.4426950408889634f;
    float scale = rsqrt(float(p.dh)) * (p.softcap > 0.0f ? 1.0f : LOG2E);
    ulong anc = (active && p.has_anc != 0) ? d_tree_anc[t] : ~0ul;

    int d_per_lane = (p.dh + 31) >> 5;
    float q_reg[8];
    float o_reg[8];
    if (active) {
        const device float* qh = q + (ulong(t) * ulong(p.n_head) + ulong(h)) * ulong(p.dh);
        for (int i = 0; i < d_per_lane; ++i) {
            int d = lane + i * 32;
            q_reg[i] = (d < p.dh) ? (qh[d] * scale) : 0.0f;
            o_reg[i] = 0.0f;
        }
    }

    threadgroup half sm_k[8 * 256];
    threadgroup half sm_v[8 * 256];

    float m_loc = -1e30f;
    float l_loc = 0.0f;
    for (int s0 = s_beg; s0 < s_end; s0 += 8) {
        int s_load = s0 + wid;
        if (s_load < s_end) {
            ulong off = (ulong(s_load) * ulong(p.n_head_kv) + ulong(kh)) * ulong(p.dh);
            for (int d = lane; d < p.dh; d += 32) {
                sm_k[wid * 256 + d] = kc[off + ulong(d)];
                sm_v[wid * 256 + d] = vc[off + ulong(d)];
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (active) {
            int tile_n = s_end - s0;
            if (tile_n > 8) tile_n = 8;
            for (int k = 0; k < tile_n; ++k) {
                int s = s0 + k;
                if (s >= p.pos0) {
                    int j = s - p.pos0;
                    if (((anc >> uint(j)) & 1ul) == 0ul) continue;
                }
                const threadgroup half* kp = sm_k + k * 256;
                const threadgroup half* vp = sm_v + k * 256;
                float dot = 0.0f;
                for (int i = 0; i < d_per_lane; ++i) {
                    int d = lane + i * 32;
                    if (d < p.dh) dot = fma(q_reg[i], float(kp[d]), dot);
                }
                dot = simd_sum(dot);
                if (p.softcap > 0.0f) dot = p.softcap * tanh(dot / p.softcap) * LOG2E;
                if (dot > m_loc) {
                    float eo = exp2(m_loc - dot);
                    l_loc = fma(l_loc, eo, 1.0f);
                    m_loc = dot;
                    for (int i = 0; i < d_per_lane; ++i) {
                        int d = lane + i * 32;
                        float vv = (d < p.dh) ? float(vp[d]) : 0.0f;
                        o_reg[i] = fma(o_reg[i], eo, vv);
                    }
                } else {
                    float ec = exp2(dot - m_loc);
                    l_loc += ec;
                    for (int i = 0; i < d_per_lane; ++i) {
                        int d = lane + i * 32;
                        float vv = (d < p.dh) ? float(vp[d]) : 0.0f;
                        o_reg[i] = fma(ec, vv, o_reg[i]);
                    }
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (active) {
        ulong sidx = (ulong(t) * ulong(p.n_head) + ulong(h)) * ulong(p.n_splits) + ulong(sp);
        if (lane == 0) {
            sk_m[sidx] = m_loc;
            sk_l[sidx] = l_loc;
        }
        device float* op = sk_o + sidx * ulong(p.dh);
        for (int i = 0; i < d_per_lane; ++i) {
            int d = lane + i * 32;
            if (d < p.dh) op[d] = o_reg[i];
        }
    }
}

kernel void mtl_llm_gqa_tree_splitk_reduce(
    const device float* sk_m [[buffer(0)]],
    const device float* sk_l [[buffer(1)]],
    const device float* sk_o [[buffer(2)]],
    device float* out [[buffer(3)]],
    constant UbtGqaTreeParams& p [[buffer(4)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint2 tg_sz [[threads_per_threadgroup]]
) {
    int h = int(tgid.x);
    int t = int(tgid.y);
    ulong base = (ulong(t) * ulong(p.n_head) + ulong(h)) * ulong(p.n_splits);
    float m_max = -1e30f;
    for (int sp = 0; sp < p.n_splits; ++sp) {
        float ms = sk_m[base + ulong(sp)];
        if (ms > m_max) m_max = ms;
    }
    float l_sum = 0.0f;
    float w_sp[16];
    for (int sp = 0; sp < p.n_splits; ++sp) {
        float ls = sk_l[base + ulong(sp)];
        float w = (ls > 0.0f) ? exp2(sk_m[base + ulong(sp)] - m_max) : 0.0f;
        w_sp[sp] = w;
        l_sum += ls * w;
    }
    float inv_l = (l_sum > 0.0f) ? (1.0f / l_sum) : 0.0f;
    device float* oh = out + (ulong(t) * ulong(p.n_head) + ulong(h)) * ulong(p.dh);
    for (int d = int(tid); d < p.dh; d += int(tg_sz.x)) {
        float acc = 0.0f;
        for (int sp = 0; sp < p.n_splits; ++sp) {
            acc = fma(w_sp[sp], sk_o[(base + ulong(sp)) * ulong(p.dh) + ulong(d)], acc);
        }
        oh[d] = acc * inv_l;
    }
}

kernel void mtl_llm_gqa_tree(
    const device float* q [[buffer(0)]],
    const device half* kc [[buffer(1)]],
    const device half* vc [[buffer(2)]],
    const device ulong* d_tree_anc [[buffer(3)]],
    device float* out [[buffer(4)]],
    constant UbtGqaTreeParams& p [[buffer(5)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    int kh = int(tgid.x);
    int gqa = p.n_head / p.n_head_kv;
    int total_q = gqa * p.b_cnt;
    int wid = int(tid >> 5);
    int lane = int(tid & 31u);
    int qi = int(tgid.y) * 8 + wid;
    bool active = (kh < p.n_head_kv && qi < total_q);
    int t = active ? (qi / gqa) : 0;
    int h = active ? (kh * gqa + (qi % gqa)) : 0;
    int end = p.pos0 + p.b_cnt;
    int start = (p.swa_window > 0 && end > p.swa_window) ? (end - p.swa_window) : 0;
    const float LOG2E = 1.4426950408889634f;
    float scale = rsqrt(float(p.dh)) * (p.softcap > 0.0f ? 1.0f : LOG2E);
    ulong anc = (active && p.has_anc != 0) ? d_tree_anc[t] : ~0ul;

    int d_per_lane = (p.dh + 31) >> 5;
    float q_reg[8];
    float o_reg[8];
    if (active) {
        const device float* qh = q + (ulong(t) * ulong(p.n_head) + ulong(h)) * ulong(p.dh);
        for (int i = 0; i < d_per_lane; ++i) {
            int d = lane + i * 32;
            q_reg[i] = (d < p.dh) ? (qh[d] * scale) : 0.0f;
            o_reg[i] = 0.0f;
        }
    }

    threadgroup half sm_k[8 * 256];
    threadgroup half sm_v[8 * 256];

    float m_loc = -1e30f;
    float l_loc = 0.0f;
    for (int s0 = start; s0 < end; s0 += 8) {
        int s_load = s0 + wid;
        if (s_load < end) {
            ulong off = (ulong(s_load) * ulong(p.n_head_kv) + ulong(kh)) * ulong(p.dh);
            for (int d = lane; d < p.dh; d += 32) {
                sm_k[wid * 256 + d] = kc[off + ulong(d)];
                sm_v[wid * 256 + d] = vc[off + ulong(d)];
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (active) {
            int tile_n = end - s0;
            if (tile_n > 8) tile_n = 8;
            for (int k = 0; k < tile_n; ++k) {
                int s = s0 + k;
                if (s >= p.pos0) {
                    int j = s - p.pos0;
                    if (((anc >> uint(j)) & 1ul) == 0ul) continue;
                }
                const threadgroup half* kp = sm_k + k * 256;
                const threadgroup half* vp = sm_v + k * 256;
                float dot = 0.0f;
                for (int i = 0; i < d_per_lane; ++i) {
                    int d = lane + i * 32;
                    if (d < p.dh) dot = fma(q_reg[i], float(kp[d]), dot);
                }
                dot = simd_sum(dot);
                if (p.softcap > 0.0f) dot = p.softcap * tanh(dot / p.softcap) * LOG2E;
                if (dot > m_loc) {
                    float eo = exp2(m_loc - dot);
                    l_loc = fma(l_loc, eo, 1.0f);
                    m_loc = dot;
                    for (int i = 0; i < d_per_lane; ++i) {
                        int d = lane + i * 32;
                        float vv = (d < p.dh) ? float(vp[d]) : 0.0f;
                        o_reg[i] = fma(o_reg[i], eo, vv);
                    }
                } else {
                    float ec = exp2(dot - m_loc);
                    l_loc += ec;
                    for (int i = 0; i < d_per_lane; ++i) {
                        int d = lane + i * 32;
                        float vv = (d < p.dh) ? float(vp[d]) : 0.0f;
                        o_reg[i] = fma(ec, vv, o_reg[i]);
                    }
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (active) {
        float inv_l = (l_loc > 0.0f) ? (1.0f / l_loc) : 0.0f;
        device float* oh = out + (ulong(t) * ulong(p.n_head) + ulong(h)) * ulong(p.dh);
        for (int i = 0; i < d_per_lane; ++i) {
            int d = lane + i * 32;
            if (d < p.dh) oh[d] = o_reg[i] * inv_l;
        }
    }
}

struct UbtKvCompactParams {
    int pos0;
    int n_head_kv;
    int dh;
    int n_acc;
};

kernel void mtl_llm_kv_compact_tree(
    device half* kc [[buffer(0)]],
    device half* vc [[buffer(1)]],
    const device int* d_path [[buffer(2)]],
    constant UbtKvCompactParams& p [[buffer(3)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint tg_sz [[threads_per_threadgroup]]
) {
    int h = int(tgid);
    if (h >= p.n_head_kv) return;
    for (int step = 1; step < p.n_acc; ++step) {
        int src = d_path[step];
        if (src == step) continue;
        ulong soff = (ulong(p.pos0 + src) * ulong(p.n_head_kv) + ulong(h)) * ulong(p.dh);
        ulong doff = (ulong(p.pos0 + step) * ulong(p.n_head_kv) + ulong(h)) * ulong(p.dh);
        for (int d = int(tid); d < p.dh; d += int(tg_sz)) {
            kc[doff + d] = kc[soff + d];
            vc[doff + d] = vc[soff + d];
        }
    }
}

struct UbtGdnConvParams {
    int conv_dim;
    int d_conv;
    int b_cnt;
};

kernel void mtl_llm_gdn_conv_silu_tree(
    const device float* qkv [[buffer(0)]],
    const device float* conv_w [[buffer(1)]],
    const device float* conv_state [[buffer(2)]],
    const device int* d_tree_parent [[buffer(3)]],
    device float* qkv_out [[buffer(4)]],
    constant UbtGdnConvParams& p [[buffer(5)]],
    uint2 gid [[thread_position_in_grid]]
) {
    int c = int(gid.x);
    int t = int(gid.y);
    if (c >= p.conv_dim || t >= p.b_cnt) return;
    int hist = p.d_conv - 1;
    const device float* cw = conv_w + ulong(c) * ulong(p.d_conv);
    int nodes[8];
    int cur = t;
    for (int back = 0; back < p.d_conv; ++back) {
        nodes[p.d_conv - 1 - back] = cur;
        cur = (cur >= 0) ? d_tree_parent[cur] : (cur - 1);
    }
    float acc = 0.0f;
    for (int tap = 0; tap < p.d_conv; ++tap) {
        int nid = nodes[tap];
        float v;
        if (nid >= 0) {
            v = qkv[ulong(nid) * ulong(p.conv_dim) + ulong(c)];
        } else {
            int hs = hist + nid;
            v = (hs >= 0 && hs < hist) ? conv_state[ulong(hs) * ulong(p.conv_dim) + ulong(c)] : 0.0f;
        }
        acc = fma(v, cw[tap], acc);
    }
    qkv_out[ulong(t) * ulong(p.conv_dim) + ulong(c)] = acc / (1.0f + exp(-acc));
}

struct UbtGdnRecurParams {
    int n_k_heads;
    int n_v_heads;
    int head_dim;
    int b_cnt;
    float eps;
};

kernel void mtl_llm_gdn_recur_tree(
    const device float* qkv_conv [[buffer(0)]],
    const device float* alpha [[buffer(1)]],
    const device float* beta [[buffer(2)]],
    const device float* ssm_a [[buffer(3)]],
    const device float* ssm_dt [[buffer(4)]],
    const device float* ssm_state [[buffer(5)]],
    device float* tree_ssm [[buffer(6)]],
    const device int* d_tree_parent [[buffer(7)]],
    device float* out [[buffer(8)]],
    constant UbtGdnRecurParams& p [[buffer(9)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    int sg = int(tid >> 5);
    int lane = int(tid & 31u);
    int hv = int(tgid.y);
    int row0 = (int(tgid.x) * 4 + sg) * 8;
    if (hv >= p.n_v_heads || row0 >= p.head_dim) return;
    int nk = (p.n_k_heads < 0) ? -p.n_k_heads : p.n_k_heads;
    int hk = (p.n_k_heads < 0) ? (hv / (p.n_v_heads / nk)) : (hv % nk);
    int q_dim = nk * p.head_dim;
    int v_dim = p.n_v_heads * p.head_dim;
    int conv_dim = q_dim * 2 + v_dim;
    float q_scale = rsqrt(float(p.head_dim));
    float sa = ssm_a[hv];
    float dt_b = ssm_dt[hv];
    ulong layer_elems = ulong(p.n_v_heads) * ulong(p.head_dim) * ulong(p.head_dim);
    ulong h_off = ulong(hv) * ulong(p.head_dim) * ulong(p.head_dim);

    ulong need_store = 0ul;
    for (int j = 1; j < p.b_cnt; ++j) {
        int par_j = d_tree_parent[j];
        if (par_j >= 0 && j != par_j + 1) need_store |= (1ul << uint(par_j));
    }

    float4 sr[8];
    #pragma unroll
    for (int i = 0; i < 8; ++i) sr[i] = float4(0.0f);
    int last_t = -2;
    for (int t = 0; t < p.b_cnt; ++t) {
        int par = d_tree_parent[t];
        if (par != last_t) {
            const device float* src = (par < 0) ? ssm_state : (tree_ssm + ulong(par) * layer_elems);
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                int ri = min(row0 + i, p.head_dim - 1);
                sr[i] = reinterpret_cast<const device float4*>(src + h_off + ulong(ri) * ulong(p.head_dim))[lane];
            }
        }
        const device float* qt = qkv_conv + ulong(t) * ulong(conv_dim);
        const device float4* qh4 = reinterpret_cast<const device float4*>(qt + ulong(hk) * ulong(p.head_dim));
        const device float4* kh4 = reinterpret_cast<const device float4*>(qt + ulong(q_dim) + ulong(hk) * ulong(p.head_dim));
        const device float* vh = qt + ulong(q_dim * 2) + ulong(hv) * ulong(p.head_dim);
        float4 qv = qh4[lane];
        float4 kv = kh4[lane];
        float qq = simd_sum(dot(qv, qv));
        float kk = simd_sum(dot(kv, kv));
        float aeps = fabs(p.eps);
        qv *= rsqrt(qq + aeps) * q_scale;
        kv *= rsqrt(kk + aeps);
        float a_in = alpha[ulong(t) * ulong(p.n_v_heads) + ulong(hv)] + dt_b;
        float sp = (a_in > 20.0f) ? a_in : log(1.0f + exp(a_in));
        float decay = exp(sa * sp);
        float bv = 1.0f / (1.0f + exp(-beta[ulong(t) * ulong(p.n_v_heads) + ulong(hv)]));
        float kd[8];
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            sr[i] *= decay;
            kd[i] = dot(sr[i], kv);
        }
        float k_ls = qwen4_lane_sum8(kd[0], kd[1], kd[2], kd[3], kd[4], kd[5], kd[6], kd[7], uint(lane));
        float qd[8];
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            int ri = min(row0 + i, p.head_dim - 1);
            float km = simd_shuffle(k_ls, ushort(i));
            sr[i] = fma(kv, float4((vh[ri] - km) * bv), sr[i]);
            qd[i] = dot(sr[i], qv);
        }
        float y_ls = qwen4_lane_sum8(qd[0], qd[1], qd[2], qd[3], qd[4], qd[5], qd[6], qd[7], uint(lane));
        if (lane < 8 && row0 + lane < p.head_dim) {
            ulong ob = (ulong(t) * ulong(p.n_v_heads) + ulong(hv)) * ulong(p.head_dim) + ulong(row0 + lane);
            out[ob] = y_ls;
        }
        if (((need_store >> uint(t)) & 1ul) != 0ul) {
            device float* dst = tree_ssm + ulong(t) * layer_elems;
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                if (row0 + i < p.head_dim) {
                    reinterpret_cast<device float4*>(dst + h_off + ulong(row0 + i) * ulong(p.head_dim))[lane] = sr[i];
                }
            }
        }
        last_t = t;
    }
}

kernel void mtl_llm_gdn_recur_norm_gate_tree_128(
    const device float* qkv_conv [[buffer(0)]],
    const device float* z [[buffer(1)]],
    const device float* alpha [[buffer(2)]],
    const device float* beta [[buffer(3)]],
    const device float* ssm_a [[buffer(4)]],
    const device float* ssm_dt [[buffer(5)]],
    const device float* ssm_norm [[buffer(6)]],
    const device float* ssm_state [[buffer(7)]],
    device float* tree_ssm [[buffer(8)]],
    const device int* d_tree_parent [[buffer(9)]],
    device float* out [[buffer(10)]],
    constant UbtGdnRecurParams& p [[buffer(11)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    int hv = int(tgid);
    if (hv >= p.n_v_heads) return;
    int sg = int(tid >> 5);
    int lane = int(tid & 31u);
    int row0 = sg * 8;
    int nk = (p.n_k_heads < 0) ? -p.n_k_heads : p.n_k_heads;
    int hk = (p.n_k_heads < 0) ? (hv / (p.n_v_heads / nk)) : (hv % nk);
    int q_dim = nk * 128;
    int v_dim = p.n_v_heads * 128;
    int conv_dim = q_dim * 2 + v_dim;
    float q_scale = 0.08838834764831845f;
    float aeps = fabs(p.eps);
    int use_sig = (p.eps < 0.0f) ? 1 : 0;
    float sa = ssm_a[hv];
    float dt_b = ssm_dt[hv];
    ulong layer_elems = ulong(p.n_v_heads) * 16384ul;
    ulong h_off = ulong(hv) * 16384ul;

    ulong need_store = 0ul;
    for (int j = 1; j < p.b_cnt; ++j) {
        int par_j = d_tree_parent[j];
        if (par_j >= 0 && j != par_j + 1) need_store |= (1ul << uint(par_j));
    }

    threadgroup float4 sm_q[16][32];
    threadgroup float4 sm_k[16][32];
    threadgroup float sm_y[16][128];
    threadgroup float sm_sc[16][2];

    float4 wv_norm = reinterpret_cast<const device float4*>(ssm_norm)[lane];
    bool state_f16 = (p.head_dim < 0);
    float4 sr[8];
    #pragma unroll
    for (int i = 0; i < 8; ++i) sr[i] = float4(0.0f);
    int last_t = -2;
    for (int t0 = 0; t0 < p.b_cnt; t0 += 16) {
        int tb = min(16, p.b_cnt - t0);
        if (sg < tb) {
            int t = t0 + sg;
            const device float* qt = qkv_conv + ulong(t) * ulong(conv_dim);
            float4 qv = reinterpret_cast<const device float4*>(qt + ulong(hk) * 128ul)[lane];
            float qq = simd_sum(dot(qv, qv));
            sm_q[sg][lane] = qv * (rsqrt(qq + aeps) * q_scale);
            float4 kv = reinterpret_cast<const device float4*>(qt + ulong(q_dim) + ulong(hk) * 128ul)[lane];
            float kk = simd_sum(dot(kv, kv));
            sm_k[sg][lane] = kv * rsqrt(kk + aeps);
            if (lane == 0) {
                float a_in = alpha[ulong(t) * ulong(p.n_v_heads) + ulong(hv)] + dt_b;
                float sp = (a_in > 20.0f) ? a_in : log(1.0f + exp(a_in));
                sm_sc[sg][0] = exp(sa * sp);
                sm_sc[sg][1] = 1.0f / (1.0f + exp(-beta[ulong(t) * ulong(p.n_v_heads) + ulong(hv)]));
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (int ti = 0; ti < tb; ++ti) {
            int t = t0 + ti;
            int par = d_tree_parent[t];
            if (par != last_t) {
                if (state_f16) {
                    const device half* srch = (par < 0) ? reinterpret_cast<const device half*>(ssm_state) : (reinterpret_cast<const device half*>(tree_ssm) + ulong(par) * layer_elems);
                    #pragma unroll
                    for (int i = 0; i < 8; ++i) sr[i] = float4(reinterpret_cast<const device half4*>(srch + h_off + ulong(row0 + i) * 128ul)[lane]);
                } else {
                    const device float* src = (par < 0) ? ssm_state : (tree_ssm + ulong(par) * layer_elems);
                    #pragma unroll
                    for (int i = 0; i < 8; ++i) sr[i] = reinterpret_cast<const device float4*>(src + h_off + ulong(row0 + i) * 128ul)[lane];
                }
            }
            float4 qv = sm_q[ti][lane], kv = sm_k[ti][lane];
            float decay = sm_sc[ti][0], bv = sm_sc[ti][1];
            const device float* vh = qkv_conv + ulong(t) * ulong(conv_dim) + ulong(q_dim * 2) + ulong(hv) * 128ul + ulong(row0);
            float4 vh0 = reinterpret_cast<const device float4*>(vh)[0], vh1 = reinterpret_cast<const device float4*>(vh)[1];
            float v_arr[8] = {vh0.x, vh0.y, vh0.z, vh0.w, vh1.x, vh1.y, vh1.z, vh1.w};
            float kd[8];
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                sr[i] *= decay;
                kd[i] = dot(sr[i], kv);
            }
            float k_ls = qwen4_lane_sum8(kd[0], kd[1], kd[2], kd[3], kd[4], kd[5], kd[6], kd[7], uint(lane));
            float qd[8];
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                float km = simd_shuffle(k_ls, ushort(i));
                sr[i] = fma(kv, float4((v_arr[i] - km) * bv), sr[i]);
                qd[i] = dot(sr[i], qv);
            }
            float y_ls = qwen4_lane_sum8(qd[0], qd[1], qd[2], qd[3], qd[4], qd[5], qd[6], qd[7], uint(lane));
            if (lane < 8) {
                sm_y[ti][row0 + lane] = y_ls;
            }
            if (((need_store >> uint(t)) & 1ul) != 0ul) {
                if (state_f16) {
                    device half* dsth = reinterpret_cast<device half*>(tree_ssm) + ulong(t) * layer_elems;
                    #pragma unroll
                    for (int i = 0; i < 8; ++i) reinterpret_cast<device half4*>(dsth + h_off + ulong(row0 + i) * 128ul)[lane] = half4(sr[i]);
                } else {
                    device float* dst = tree_ssm + ulong(t) * layer_elems;
                    #pragma unroll
                    for (int i = 0; i < 8; ++i) reinterpret_cast<device float4*>(dst + h_off + ulong(row0 + i) * 128ul)[lane] = sr[i];
                }
            }
            last_t = t;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg < tb) {
            int t = t0 + sg;
            ulong base = (ulong(t) * ulong(p.n_v_heads) + ulong(hv)) * 128ul;
            float4 yo = reinterpret_cast<const threadgroup float4*>(sm_y[sg])[lane];
            float ss = simd_sum(dot(yo, yo));
            float inv = rsqrt(ss * (1.0f / 128.0f) + aeps);
            float4 zv = reinterpret_cast<const device float4*>(z + base)[lane];
            float gx = use_sig ? (1.0f / (1.0f + exp(-zv.x))) : (zv.x / (1.0f + exp(-zv.x)));
            float gy = use_sig ? (1.0f / (1.0f + exp(-zv.y))) : (zv.y / (1.0f + exp(-zv.y)));
            float gz = use_sig ? (1.0f / (1.0f + exp(-zv.z))) : (zv.z / (1.0f + exp(-zv.z)));
            float gw = use_sig ? (1.0f / (1.0f + exp(-zv.w))) : (zv.w / (1.0f + exp(-zv.w)));
            reinterpret_cast<device float4*>(out + base)[lane] = float4(
                yo.x * inv * wv_norm.x * gx, yo.y * inv * wv_norm.y * gy,
                yo.z * inv * wv_norm.z * gz, yo.w * inv * wv_norm.w * gw);
        }
        if (t0 + 16 < p.b_cnt) threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

struct UbtGdnConvRollParams {
    int conv_dim4;
    int b_cnt;
    int has_prev;
};

kernel void mtl_llm_gdn_conv_silu_tree_roll_f4(
    const device float* prev_qkv_raw [[buffer(0)]],
    const device int* d_prev_path [[buffer(1)]],
    const device int* d_prev_nacc [[buffer(2)]],
    const device float* qkv [[buffer(3)]],
    const device float* conv_w [[buffer(4)]],
    device float* conv_state [[buffer(5)]],
    const device int* d_tree_parent [[buffer(6)]],
    device float* qkv_out [[buffer(7)]],
    constant UbtGdnConvRollParams& p [[buffer(8)]],
    uint gid [[thread_position_in_grid]]
) {
    int c4 = int(gid);
    if (c4 >= p.conv_dim4) return;
    device float4* cs4 = reinterpret_cast<device float4*>(conv_state);
    const device float4* pq4 = reinterpret_cast<const device float4*>(prev_qkv_raw);
    const device float4* q4 = reinterpret_cast<const device float4*>(qkv);
    device float4* qo4 = reinterpret_cast<device float4*>(qkv_out);
    float4 h0 = cs4[ulong(0) * ulong(p.conv_dim4) + ulong(c4)];
    float4 h1 = cs4[ulong(1) * ulong(p.conv_dim4) + ulong(c4)];
    float4 h2 = cs4[ulong(2) * ulong(p.conv_dim4) + ulong(c4)];
    int p_acc = (p.has_prev & 1) ? d_prev_nacc[0] : 0;
    if (p_acc > 0) {
        for (int k = 0; k < p_acc; ++k) {
            int pid = d_prev_path[k];
            float4 x = pq4[ulong(pid) * ulong(p.conv_dim4) + ulong(c4)];
            h0 = h1;
            h1 = h2;
            h2 = x;
        }
        cs4[ulong(0) * ulong(p.conv_dim4) + ulong(c4)] = h0;
        cs4[ulong(1) * ulong(p.conv_dim4) + ulong(c4)] = h1;
        cs4[ulong(2) * ulong(p.conv_dim4) + ulong(c4)] = h2;
    }
    const device float4* cw4 = reinterpret_cast<const device float4*>(conv_w) + ulong(c4) * 4ul;
    float4 w0v = cw4[0], w1v = cw4[1], w2v = cw4[2], w3v = cw4[3];
    for (int t = 0; t < p.b_cnt; ++t) {
        int p1 = d_tree_parent[t];
        int p2 = (p1 >= 0) ? d_tree_parent[p1] : (p1 - 1);
        int p3 = (p2 >= 0) ? d_tree_parent[p2] : (p2 - 1);
        float4 x3 = q4[ulong(t) * ulong(p.conv_dim4) + ulong(c4)];
        float4 x2 = (p1 >= 0) ? q4[ulong(p1) * ulong(p.conv_dim4) + ulong(c4)] : h2;
        float4 x1 = (p2 >= 0) ? q4[ulong(p2) * ulong(p.conv_dim4) + ulong(c4)] : ((p2 == -1) ? h2 : h1);
        float4 x0 = (p3 >= 0) ? q4[ulong(p3) * ulong(p.conv_dim4) + ulong(c4)] : ((p3 == -1) ? h2 : ((p3 == -2) ? h1 : h0));
        float a0 = fma(x0.x, w0v.x, fma(x1.x, w0v.y, fma(x2.x, w0v.z, x3.x * w0v.w)));
        float a1 = fma(x0.y, w1v.x, fma(x1.y, w1v.y, fma(x2.y, w1v.z, x3.y * w1v.w)));
        float a2 = fma(x0.z, w2v.x, fma(x1.z, w2v.y, fma(x2.z, w2v.z, x3.z * w2v.w)));
        float a3 = fma(x0.w, w3v.x, fma(x1.w, w3v.y, fma(x2.w, w3v.z, x3.w * w3v.w)));
        qo4[ulong(t) * ulong(p.conv_dim4) + ulong(c4)] = float4(
            a0 / (1.0f + exp(-a0)),
            a1 / (1.0f + exp(-a1)),
            a2 / (1.0f + exp(-a2)),
            a3 / (1.0f + exp(-a3))
        );
    }
}

struct UbtGdnRecurRollParams {
    int n_k_heads;
    int n_v_heads;
    int head_dim;
    int b_cnt;
    int has_prev;
    float eps;
};

kernel void mtl_llm_gdn_recur_norm_gate_tree_roll_128(
    const device float* prev_qkv_conv [[buffer(0)]],
    const device float* prev_alpha [[buffer(1)]],
    const device float* prev_beta [[buffer(2)]],
    const device int* d_prev_path [[buffer(3)]],
    const device int* d_prev_nacc [[buffer(4)]],
    const device float* qkv_conv [[buffer(5)]],
    const device float* z [[buffer(6)]],
    const device float* alpha [[buffer(7)]],
    const device float* beta [[buffer(8)]],
    const device float* ssm_a [[buffer(9)]],
    const device float* ssm_dt [[buffer(10)]],
    const device float* ssm_norm [[buffer(11)]],
    device float* ssm_state [[buffer(12)]],
    device float* tree_ssm [[buffer(13)]],
    const device int* d_tree_parent [[buffer(14)]],
    device float* out [[buffer(15)]],
    constant UbtGdnRecurRollParams& p [[buffer(16)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    int hv = int(tgid);
    if (hv >= p.n_v_heads) return;
    int sg = int(tid >> 5);
    int lane = int(tid & 31u);
    int row0 = sg * 8;
    int nk = (p.n_k_heads < 0) ? -p.n_k_heads : p.n_k_heads;
    int hk = (p.n_k_heads < 0) ? (hv / (p.n_v_heads / nk)) : (hv % nk);
    int q_dim = nk * 128;
    int v_dim = p.n_v_heads * 128;
    int conv_dim = q_dim * 2 + v_dim;
    float q_scale = 0.08838834764831845f;
    float aeps = fabs(p.eps);
    int use_sig = (p.eps < 0.0f) ? 1 : 0;
    float sa = ssm_a[hv];
    float dt_b = ssm_dt[hv];
    ulong layer_elems = ulong(p.n_v_heads) * 16384ul;
    ulong h_off = ulong(hv) * 16384ul;

    ulong need_store = 0ul;
    ulong has_child = 0ul;
    for (int j = 1; j < p.b_cnt; ++j) {
        int par_j = d_tree_parent[j];
        if (par_j >= 0) {
            has_child |= (1ul << uint(par_j));
            if (j != par_j + 1) need_store |= (1ul << uint(par_j));
        }
    }

    threadgroup float4 sm_q[16][32];
    threadgroup float4 sm_k[16][32];
    threadgroup float sm_y[16][128];
    threadgroup float sm_sc[16][2];

    float4 wv_norm = reinterpret_cast<const device float4*>(ssm_norm)[lane];
    bool state_f16 = (p.head_dim < 0);
    float4 sr[8];
    if (state_f16) {
        const device half* srch = reinterpret_cast<const device half*>(ssm_state);
        #pragma unroll
        for (int i = 0; i < 8; ++i) sr[i] = float4(reinterpret_cast<const device half4*>(srch + h_off + ulong(row0 + i) * 128ul)[lane]);
    } else {
        #pragma unroll
        for (int i = 0; i < 8; ++i) sr[i] = reinterpret_cast<const device float4*>(ssm_state + h_off + ulong(row0 + i) * 128ul)[lane];
    }

    int p_acc = (p.has_prev & 1) ? d_prev_nacc[0] : 0;
    if (p_acc > 0) {
        for (int p0 = 0; p0 < p_acc; p0 += 16) {
            int pb = min(16, p_acc - p0);
            if (sg < pb) {
                int pid = d_prev_path[p0 + sg];
                const device float* qt = prev_qkv_conv + ulong(pid) * ulong(conv_dim);
                float4 kv = reinterpret_cast<const device float4*>(qt + ulong(q_dim) + ulong(hk) * 128ul)[lane];
                float kk = simd_sum(dot(kv, kv));
                sm_k[sg][lane] = kv * rsqrt(kk + aeps);
                if (lane == 0) {
                    float a_in = prev_alpha[ulong(pid) * ulong(p.n_v_heads) + ulong(hv)] + dt_b;
                    float sp = (a_in > 20.0f) ? a_in : log(1.0f + exp(a_in));
                    sm_sc[sg][0] = exp(sa * sp);
                    sm_sc[sg][1] = 1.0f / (1.0f + exp(-prev_beta[ulong(pid) * ulong(p.n_v_heads) + ulong(hv)]));
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            for (int pi = 0; pi < pb; ++pi) {
                int pid = d_prev_path[p0 + pi];
                float4 kv = sm_k[pi][lane];
                float decay = sm_sc[pi][0], bv = sm_sc[pi][1];
                const device float* vh = prev_qkv_conv + ulong(pid) * ulong(conv_dim) + ulong(q_dim * 2) + ulong(hv) * 128ul + ulong(row0);
                float4 vh0 = reinterpret_cast<const device float4*>(vh)[0], vh1 = reinterpret_cast<const device float4*>(vh)[1];
                float v_arr[8] = {vh0.x, vh0.y, vh0.z, vh0.w, vh1.x, vh1.y, vh1.z, vh1.w};
                float kd[8];
                #pragma unroll
                for (int i = 0; i < 8; ++i) {
                    sr[i] *= decay;
                    kd[i] = dot(sr[i], kv);
                }
                float k_ls = qwen4_lane_sum8(kd[0], kd[1], kd[2], kd[3], kd[4], kd[5], kd[6], kd[7], uint(lane));
                #pragma unroll
                for (int i = 0; i < 8; ++i) {
                    float km = simd_shuffle(k_ls, ushort(i));
                    sr[i] = fma(kv, float4((v_arr[i] - km) * bv), sr[i]);
                }
            }
            if (p0 + 16 < p_acc) threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        if (state_f16) {
            device half* dsth = reinterpret_cast<device half*>(ssm_state);
            #pragma unroll
            for (int i = 0; i < 8; ++i) reinterpret_cast<device half4*>(dsth + h_off + ulong(row0 + i) * 128ul)[lane] = half4(sr[i]);
        } else {
            #pragma unroll
            for (int i = 0; i < 8; ++i) reinterpret_cast<device float4*>(ssm_state + h_off + ulong(row0 + i) * 128ul)[lane] = sr[i];
        }
    }

    int last_t = -1;
    for (int t0 = 0; t0 < p.b_cnt; t0 += 16) {
        int tb = min(16, p.b_cnt - t0);
        if (p_acc > 0 || t0 > 0) threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg < tb) {
            int t = t0 + sg;
            const device float* qt = qkv_conv + ulong(t) * ulong(conv_dim);
            float4 qv = reinterpret_cast<const device float4*>(qt + ulong(hk) * 128ul)[lane];
            float qq = simd_sum(dot(qv, qv));
            sm_q[sg][lane] = qv * (rsqrt(qq + aeps) * q_scale);
            float4 kv = reinterpret_cast<const device float4*>(qt + ulong(q_dim) + ulong(hk) * 128ul)[lane];
            float kk = simd_sum(dot(kv, kv));
            sm_k[sg][lane] = kv * rsqrt(kk + aeps);
            if (lane == 0) {
                float a_in = alpha[ulong(t) * ulong(p.n_v_heads) + ulong(hv)] + dt_b;
                float sp = (a_in > 20.0f) ? a_in : log(1.0f + exp(a_in));
                sm_sc[sg][0] = exp(sa * sp);
                sm_sc[sg][1] = 1.0f / (1.0f + exp(-beta[ulong(t) * ulong(p.n_v_heads) + ulong(hv)]));
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (int ti = 0; ti < tb; ++ti) {
            int t = t0 + ti;
            int par = d_tree_parent[t];
            if (par != last_t) {
                if (state_f16) {
                    const device half* srch = (par < 0) ? reinterpret_cast<const device half*>(ssm_state) : (reinterpret_cast<const device half*>(tree_ssm) + ulong(par) * layer_elems);
                    #pragma unroll
                    for (int i = 0; i < 8; ++i) sr[i] = float4(reinterpret_cast<const device half4*>(srch + h_off + ulong(row0 + i) * 128ul)[lane]);
                } else {
                    const device float* src = (par < 0) ? ssm_state : (tree_ssm + ulong(par) * layer_elems);
                    #pragma unroll
                    for (int i = 0; i < 8; ++i) sr[i] = reinterpret_cast<const device float4*>(src + h_off + ulong(row0 + i) * 128ul)[lane];
                }
                last_t = par;
            }
            float4 qv = sm_q[ti][lane], kv = sm_k[ti][lane];
            float decay = sm_sc[ti][0], bv = sm_sc[ti][1];
            bool need_up = (((has_child >> uint(t)) & 1ul) != 0ul);
            const device float* vh = qkv_conv + ulong(t) * ulong(conv_dim) + ulong(q_dim * 2) + ulong(hv) * 128ul + ulong(row0);
            float4 vh0 = reinterpret_cast<const device float4*>(vh)[0], vh1 = reinterpret_cast<const device float4*>(vh)[1];
            float v_arr[8] = {vh0.x, vh0.y, vh0.z, vh0.w, vh1.x, vh1.y, vh1.z, vh1.w};
            float y_ls;
            if (need_up) {
                float kd[8];
                #pragma unroll
                for (int i = 0; i < 8; ++i) {
                    sr[i] *= decay;
                    kd[i] = dot(sr[i], kv);
                }
                float k_ls = qwen4_lane_sum8(kd[0], kd[1], kd[2], kd[3], kd[4], kd[5], kd[6], kd[7], uint(lane));
                float qd[8];
                #pragma unroll
                for (int i = 0; i < 8; ++i) {
                    float km = simd_shuffle(k_ls, ushort(i));
                    sr[i] = fma(kv, float4((v_arr[i] - km) * bv), sr[i]);
                    qd[i] = dot(sr[i], qv);
                }
                y_ls = qwen4_lane_sum8(qd[0], qd[1], qd[2], qd[3], qd[4], qd[5], qd[6], qd[7], uint(lane));
            } else {
                float kq = simd_sum(dot(kv, qv));
                float kd[8], qd[8];
                #pragma unroll
                for (int i = 0; i < 8; ++i) {
                    kd[i] = dot(sr[i], kv);
                    qd[i] = dot(sr[i], qv);
                }
                float k_ls = qwen4_lane_sum8(kd[0], kd[1], kd[2], kd[3], kd[4], kd[5], kd[6], kd[7], uint(lane));
                float q_ls = qwen4_lane_sum8(qd[0], qd[1], qd[2], qd[3], qd[4], qd[5], qd[6], qd[7], uint(lane));
                float v_lane = (lane < 8) ? v_arr[lane] : 0.0f;
                y_ls = fma((v_lane - k_ls * decay) * bv, kq, q_ls * decay);
            }
            if (lane < 8) {
                sm_y[ti][row0 + lane] = y_ls;
            }
            if (((need_store >> uint(t)) & 1ul) != 0ul) {
                if (state_f16) {
                    device half* dsth = reinterpret_cast<device half*>(tree_ssm) + ulong(t) * layer_elems;
                    #pragma unroll
                    for (int i = 0; i < 8; ++i) reinterpret_cast<device half4*>(dsth + h_off + ulong(row0 + i) * 128ul)[lane] = half4(sr[i]);
                } else {
                    device float* dst = tree_ssm + ulong(t) * layer_elems;
                    #pragma unroll
                    for (int i = 0; i < 8; ++i) reinterpret_cast<device float4*>(dst + h_off + ulong(row0 + i) * 128ul)[lane] = sr[i];
                }
            }
            if (need_up) last_t = t;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg < tb) {
            int t = t0 + sg;
            ulong base = (ulong(t) * ulong(p.n_v_heads) + ulong(hv)) * 128ul;
            float4 yo = reinterpret_cast<const threadgroup float4*>(sm_y[sg])[lane];
            float ss = simd_sum(dot(yo, yo));
            float inv = rsqrt(ss * (1.0f / 128.0f) + aeps);
            float4 zv = reinterpret_cast<const device float4*>(z + base)[lane];
            float gx = use_sig ? (1.0f / (1.0f + exp(-zv.x))) : (zv.x / (1.0f + exp(-zv.x)));
            float gy = use_sig ? (1.0f / (1.0f + exp(-zv.y))) : (zv.y / (1.0f + exp(-zv.y)));
            float gz = use_sig ? (1.0f / (1.0f + exp(-zv.z))) : (zv.z / (1.0f + exp(-zv.z)));
            float gw = use_sig ? (1.0f / (1.0f + exp(-zv.w))) : (zv.w / (1.0f + exp(-zv.w)));
            float4 out_v = float4(
                yo.x * inv * wv_norm.x * gx, yo.y * inv * wv_norm.y * gy,
                yo.z * inv * wv_norm.z * gz, yo.w * inv * wv_norm.w * gw);
            if ((p.has_prev & 2) != 0) {
                reinterpret_cast<device half4*>(reinterpret_cast<device half*>(out) + base)[lane] = half4(out_v);
            } else {
                reinterpret_cast<device float4*>(out + base)[lane] = out_v;
            }
        }
    }
}

kernel void mtl_llm_gdn_recur_norm_gate_b1_128(
    const device float* qkv_conv [[buffer(0)]],
    const device float* z [[buffer(1)]],
    const device float* alpha [[buffer(2)]],
    const device float* beta [[buffer(3)]],
    const device float* ssm_a [[buffer(4)]],
    const device float* ssm_dt [[buffer(5)]],
    const device float* ssm_norm [[buffer(6)]],
    device float* ssm_state [[buffer(7)]],
    device float* out [[buffer(8)]],
    constant UbtGdnRecurParams& p [[buffer(9)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    int hv = int(tgid);
    if (hv >= p.n_v_heads) return;
    int sg = int(tid >> 5);
    int lane = int(tid & 31u);
    int row0 = sg * 8;
    int nk = (p.n_k_heads < 0) ? -p.n_k_heads : p.n_k_heads;
    int hk = (p.n_k_heads < 0) ? (hv / (p.n_v_heads / nk)) : (hv % nk);
    int q_dim = nk * 128;
    float aeps = fabs(p.eps);
    int use_sig = (p.eps < 0.0f) ? 1 : 0;

    threadgroup float4 sm_q[32];
    threadgroup float4 sm_k[32];
    threadgroup float sm_y[128];
    threadgroup float sm_sc[2];

    if (sg == 0) {
        float4 qv = reinterpret_cast<const device float4*>(qkv_conv + ulong(hk) * 128ul)[lane];
        float qq = simd_sum(dot(qv, qv));
        sm_q[lane] = qv * (rsqrt(qq + aeps) * 0.08838834764831845f);
        if (lane == 0) {
            float a_in = alpha[hv] + ssm_dt[hv];
            float sp = (a_in > 20.0f) ? a_in : log(1.0f + exp(a_in));
            sm_sc[0] = exp(ssm_a[hv] * sp);
            sm_sc[1] = 1.0f / (1.0f + exp(-beta[hv]));
        }
    } else if (sg == 1) {
        float4 kv = reinterpret_cast<const device float4*>(qkv_conv + ulong(q_dim) + ulong(hk) * 128ul)[lane];
        float kk = simd_sum(dot(kv, kv));
        sm_k[lane] = kv * rsqrt(kk + aeps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float4 qv = sm_q[lane];
    float4 kv = sm_k[lane];
    float decay = sm_sc[0];
    float bv = sm_sc[1];
    const device float* vh = qkv_conv + ulong(q_dim * 2) + ulong(hv) * 128ul + ulong(row0);
    float4 vh0 = reinterpret_cast<const device float4*>(vh)[0];
    float4 vh1 = reinterpret_cast<const device float4*>(vh)[1];
    float v_arr[8] = {vh0.x, vh0.y, vh0.z, vh0.w, vh1.x, vh1.y, vh1.z, vh1.w};
    ulong h_off = ulong(hv) * 16384ul;
    bool state_f16 = (p.head_dim < 0);
    float y_ls;
    if (state_f16) {
        device half* ssm_h = reinterpret_cast<device half*>(ssm_state);
        float4 sr[8];
        float kd[8];
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            device half4* sp4 = reinterpret_cast<device half4*>(ssm_h + h_off + ulong(row0 + i) * 128ul);
            sr[i] = float4(sp4[lane]) * decay;
            kd[i] = dot(sr[i], kv);
        }
        float k_ls = qwen4_lane_sum8(kd[0], kd[1], kd[2], kd[3], kd[4], kd[5], kd[6], kd[7], uint(lane));
        float qd[8];
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            float km = simd_shuffle(k_ls, ushort(i));
            sr[i] = fma(kv, float4((v_arr[i] - km) * bv), sr[i]);
            device half4* sp4 = reinterpret_cast<device half4*>(ssm_h + h_off + ulong(row0 + i) * 128ul);
            sp4[lane] = half4(sr[i]);
            qd[i] = dot(sr[i], qv);
        }
        y_ls = qwen4_lane_sum8(qd[0], qd[1], qd[2], qd[3], qd[4], qd[5], qd[6], qd[7], uint(lane));
    } else {
        float4 sr[8];
        float kd[8];
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            device float4* sp4 = reinterpret_cast<device float4*>(ssm_state + h_off + ulong(row0 + i) * 128ul);
            sr[i] = sp4[lane] * decay;
            kd[i] = dot(sr[i], kv);
        }
        float k_ls = qwen4_lane_sum8(kd[0], kd[1], kd[2], kd[3], kd[4], kd[5], kd[6], kd[7], uint(lane));
        float qd[8];
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            float km = simd_shuffle(k_ls, ushort(i));
            sr[i] = fma(kv, float4((v_arr[i] - km) * bv), sr[i]);
            device float4* sp4 = reinterpret_cast<device float4*>(ssm_state + h_off + ulong(row0 + i) * 128ul);
            sp4[lane] = sr[i];
            qd[i] = dot(sr[i], qv);
        }
        y_ls = qwen4_lane_sum8(qd[0], qd[1], qd[2], qd[3], qd[4], qd[5], qd[6], qd[7], uint(lane));
    }
    if (lane < 8) {
        sm_y[row0 + lane] = y_ls;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sg == 0) {
        ulong base = ulong(hv) * 128ul;
        float4 yo = reinterpret_cast<threadgroup float4*>(sm_y)[lane];
        float ss = simd_sum(dot(yo, yo));
        float inv = rsqrt(ss * (1.0f / 128.0f) + aeps);
        float4 zv = reinterpret_cast<const device float4*>(z + base)[lane];
        float4 wv = reinterpret_cast<const device float4*>(ssm_norm)[lane];
        float gx = use_sig ? (1.0f / (1.0f + exp(-zv.x))) : (zv.x / (1.0f + exp(-zv.x)));
        float gy = use_sig ? (1.0f / (1.0f + exp(-zv.y))) : (zv.y / (1.0f + exp(-zv.y)));
        float gz = use_sig ? (1.0f / (1.0f + exp(-zv.z))) : (zv.z / (1.0f + exp(-zv.z)));
        float gw = use_sig ? (1.0f / (1.0f + exp(-zv.w))) : (zv.w / (1.0f + exp(-zv.w)));
        reinterpret_cast<device float4*>(out + base)[lane] = float4(
            yo.x * inv * wv.x * gx,
            yo.y * inv * wv.y * gy,
            yo.z * inv * wv.z * gz,
            yo.w * inv * wv.w * gw);
    }
}

kernel void mtl_llm_gdn_conv_recur_norm_gate_q8_b1_128(
    const device float* qkv_raw [[buffer(0)]],
    const device float* conv_w [[buffer(1)]],
    device float* conv_state [[buffer(2)]],
    const device float* z [[buffer(3)]],
    const device float* alpha [[buffer(4)]],
    const device float* beta [[buffer(5)]],
    const device float* ssm_a [[buffer(6)]],
    const device float* ssm_dt [[buffer(7)]],
    const device float* ssm_norm [[buffer(8)]],
    device float* ssm_state [[buffer(9)]],
    device float* out [[buffer(10)]],
    device q8_1_blk* q8_out [[buffer(11)]],
    constant UbtGdnRecurParams& p [[buffer(12)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    int nk = (p.n_k_heads < 0) ? -p.n_k_heads : p.n_k_heads;
    int hk = int(tgid);
    if (hk >= nk) return;
    int rep = p.n_v_heads / nk;
    int sg = int(tid >> 5);
    int lane = int(tid & 31u);
    int row0 = sg * 8;
    int q_dim = nk * 128;
    ulong conv_dim = ulong(q_dim * 2 + p.n_v_heads * 128);
    float aeps = fabs(p.eps);
    int use_sig = (p.eps < 0.0f) ? 1 : 0;

    threadgroup float4 sm_q[32];
    threadgroup float4 sm_k[32];
    threadgroup float sm_v[128];
    threadgroup float sm_y[128];
    threadgroup float sm_sc[2];

    if (sg == 0) {
        ulong c0 = ulong(hk) * 128ul + ulong(lane) * 4ul;
        float4 s0 = *reinterpret_cast<const device float4*>(conv_state + c0);
        float4 s1 = *reinterpret_cast<const device float4*>(conv_state + conv_dim + c0);
        float4 s2 = *reinterpret_cast<const device float4*>(conv_state + conv_dim * 2ul + c0);
        float4 cur = *reinterpret_cast<const device float4*>(qkv_raw + c0);
        float4 w0 = reinterpret_cast<const device float4*>(conv_w + (c0 + 0ul) * 4ul)[0];
        float4 w1 = reinterpret_cast<const device float4*>(conv_w + (c0 + 1ul) * 4ul)[0];
        float4 w2 = reinterpret_cast<const device float4*>(conv_w + (c0 + 2ul) * 4ul)[0];
        float4 w3 = reinterpret_cast<const device float4*>(conv_w + (c0 + 3ul) * 4ul)[0];
        float a0 = fma(cur.x, w0.w, fma(s2.x, w0.z, fma(s1.x, w0.y, s0.x * w0.x)));
        float a1 = fma(cur.y, w1.w, fma(s2.y, w1.z, fma(s1.y, w1.y, s0.y * w1.x)));
        float a2 = fma(cur.z, w2.w, fma(s2.z, w2.z, fma(s1.z, w2.y, s0.z * w2.x)));
        float a3 = fma(cur.w, w3.w, fma(s2.w, w3.z, fma(s1.w, w3.y, s0.w * w3.x)));
        *reinterpret_cast<device float4*>(conv_state + c0) = s1;
        *reinterpret_cast<device float4*>(conv_state + conv_dim + c0) = s2;
        *reinterpret_cast<device float4*>(conv_state + conv_dim * 2ul + c0) = cur;
        float4 qv = float4(
            a0 / (1.0f + exp(-a0)),
            a1 / (1.0f + exp(-a1)),
            a2 / (1.0f + exp(-a2)),
            a3 / (1.0f + exp(-a3)));
        float qq = simd_sum(dot(qv, qv));
        sm_q[lane] = qv * (rsqrt(qq + aeps) * 0.08838834764831845f);
    } else if (sg == 1) {
        ulong c0 = ulong(q_dim) + ulong(hk) * 128ul + ulong(lane) * 4ul;
        float4 s0 = *reinterpret_cast<const device float4*>(conv_state + c0);
        float4 s1 = *reinterpret_cast<const device float4*>(conv_state + conv_dim + c0);
        float4 s2 = *reinterpret_cast<const device float4*>(conv_state + conv_dim * 2ul + c0);
        float4 cur = *reinterpret_cast<const device float4*>(qkv_raw + c0);
        float4 w0 = reinterpret_cast<const device float4*>(conv_w + (c0 + 0ul) * 4ul)[0];
        float4 w1 = reinterpret_cast<const device float4*>(conv_w + (c0 + 1ul) * 4ul)[0];
        float4 w2 = reinterpret_cast<const device float4*>(conv_w + (c0 + 2ul) * 4ul)[0];
        float4 w3 = reinterpret_cast<const device float4*>(conv_w + (c0 + 3ul) * 4ul)[0];
        float a0 = fma(cur.x, w0.w, fma(s2.x, w0.z, fma(s1.x, w0.y, s0.x * w0.x)));
        float a1 = fma(cur.y, w1.w, fma(s2.y, w1.z, fma(s1.y, w1.y, s0.y * w1.x)));
        float a2 = fma(cur.z, w2.w, fma(s2.z, w2.z, fma(s1.z, w2.y, s0.z * w2.x)));
        float a3 = fma(cur.w, w3.w, fma(s2.w, w3.z, fma(s1.w, w3.y, s0.w * w3.x)));
        *reinterpret_cast<device float4*>(conv_state + c0) = s1;
        *reinterpret_cast<device float4*>(conv_state + conv_dim + c0) = s2;
        *reinterpret_cast<device float4*>(conv_state + conv_dim * 2ul + c0) = cur;
        float4 kv = float4(
            a0 / (1.0f + exp(-a0)),
            a1 / (1.0f + exp(-a1)),
            a2 / (1.0f + exp(-a2)),
            a3 / (1.0f + exp(-a3)));
        float kk = simd_sum(dot(kv, kv));
        sm_k[lane] = kv * rsqrt(kk + aeps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float4 qv = sm_q[lane];
    float4 kv = sm_k[lane];
    bool state_f16 = (p.head_dim < 0);

    for (int r = 0; r < rep; ++r) {
        int hv = (p.n_k_heads < 0) ? (hk * rep + r) : (r * nk + hk);
        if (sg == 0) {
            ulong c0 = ulong(q_dim * 2) + ulong(hv) * 128ul + ulong(lane) * 4ul;
            float4 s0 = *reinterpret_cast<const device float4*>(conv_state + c0);
            float4 s1 = *reinterpret_cast<const device float4*>(conv_state + conv_dim + c0);
            float4 s2 = *reinterpret_cast<const device float4*>(conv_state + conv_dim * 2ul + c0);
            float4 cur = *reinterpret_cast<const device float4*>(qkv_raw + c0);
            float4 w0 = reinterpret_cast<const device float4*>(conv_w + (c0 + 0ul) * 4ul)[0];
            float4 w1 = reinterpret_cast<const device float4*>(conv_w + (c0 + 1ul) * 4ul)[0];
            float4 w2 = reinterpret_cast<const device float4*>(conv_w + (c0 + 2ul) * 4ul)[0];
            float4 w3 = reinterpret_cast<const device float4*>(conv_w + (c0 + 3ul) * 4ul)[0];
            float a0 = fma(cur.x, w0.w, fma(s2.x, w0.z, fma(s1.x, w0.y, s0.x * w0.x)));
            float a1 = fma(cur.y, w1.w, fma(s2.y, w1.z, fma(s1.y, w1.y, s0.y * w1.x)));
            float a2 = fma(cur.z, w2.w, fma(s2.z, w2.z, fma(s1.z, w2.y, s0.z * w2.x)));
            float a3 = fma(cur.w, w3.w, fma(s2.w, w3.z, fma(s1.w, w3.y, s0.w * w3.x)));
            *reinterpret_cast<device float4*>(conv_state + c0) = s1;
            *reinterpret_cast<device float4*>(conv_state + conv_dim + c0) = s2;
            *reinterpret_cast<device float4*>(conv_state + conv_dim * 2ul + c0) = cur;
            reinterpret_cast<threadgroup float4*>(sm_v)[lane] = float4(
                a0 / (1.0f + exp(-a0)),
                a1 / (1.0f + exp(-a1)),
                a2 / (1.0f + exp(-a2)),
                a3 / (1.0f + exp(-a3)));
            if (lane == 0) {
                float a_in = alpha[hv] + ssm_dt[hv];
                float sp = (a_in > 20.0f) ? a_in : log(1.0f + exp(a_in));
                sm_sc[0] = exp(ssm_a[hv] * sp);
                sm_sc[1] = 1.0f / (1.0f + exp(-beta[hv]));
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        float decay = sm_sc[0];
        float bv = sm_sc[1];
        float4 vh0 = *reinterpret_cast<const threadgroup float4*>(sm_v + row0);
        float4 vh1 = *reinterpret_cast<const threadgroup float4*>(sm_v + row0 + 4);
        float v_arr[8] = {vh0.x, vh0.y, vh0.z, vh0.w, vh1.x, vh1.y, vh1.z, vh1.w};
        ulong h_off = ulong(hv) * 16384ul;
        float y_ls;
        if (state_f16) {
            device half* ssm_h = reinterpret_cast<device half*>(ssm_state);
            float4 sr[8];
            float kd[8];
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                device half4* sp4 = reinterpret_cast<device half4*>(ssm_h + h_off + ulong(row0 + i) * 128ul);
                sr[i] = float4(sp4[lane]) * decay;
                kd[i] = dot(sr[i], kv);
            }
            float k_ls = qwen4_lane_sum8(kd[0], kd[1], kd[2], kd[3], kd[4], kd[5], kd[6], kd[7], uint(lane));
            float qd[8];
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                float km = simd_shuffle(k_ls, ushort(i));
                sr[i] = fma(kv, float4((v_arr[i] - km) * bv), sr[i]);
                device half4* sp4 = reinterpret_cast<device half4*>(ssm_h + h_off + ulong(row0 + i) * 128ul);
                sp4[lane] = half4(sr[i]);
                qd[i] = dot(sr[i], qv);
            }
            y_ls = qwen4_lane_sum8(qd[0], qd[1], qd[2], qd[3], qd[4], qd[5], qd[6], qd[7], uint(lane));
        } else {
            float4 sr[8];
            float kd[8];
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                device float4* sp4 = reinterpret_cast<device float4*>(ssm_state + h_off + ulong(row0 + i) * 128ul);
                sr[i] = sp4[lane] * decay;
                kd[i] = dot(sr[i], kv);
            }
            float k_ls = qwen4_lane_sum8(kd[0], kd[1], kd[2], kd[3], kd[4], kd[5], kd[6], kd[7], uint(lane));
            float qd[8];
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                float km = simd_shuffle(k_ls, ushort(i));
                sr[i] = fma(kv, float4((v_arr[i] - km) * bv), sr[i]);
                device float4* sp4 = reinterpret_cast<device float4*>(ssm_state + h_off + ulong(row0 + i) * 128ul);
                sp4[lane] = sr[i];
                qd[i] = dot(sr[i], qv);
            }
            y_ls = qwen4_lane_sum8(qd[0], qd[1], qd[2], qd[3], qd[4], qd[5], qd[6], qd[7], uint(lane));
        }
        if (lane < 8) {
            sm_y[row0 + lane] = y_ls;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (sg == 0) {
            ulong base = ulong(hv) * 128ul;
            float4 yo = reinterpret_cast<threadgroup float4*>(sm_y)[lane];
            float ss = simd_sum(dot(yo, yo));
            float inv = rsqrt(ss * (1.0f / 128.0f) + aeps);
            float4 zv = reinterpret_cast<const device float4*>(z + base)[lane];
            float4 wv = reinterpret_cast<const device float4*>(ssm_norm)[lane];
            float gx = use_sig ? (1.0f / (1.0f + exp(-zv.x))) : (zv.x / (1.0f + exp(-zv.x)));
            float gy = use_sig ? (1.0f / (1.0f + exp(-zv.y))) : (zv.y / (1.0f + exp(-zv.y)));
            float gz = use_sig ? (1.0f / (1.0f + exp(-zv.z))) : (zv.z / (1.0f + exp(-zv.z)));
            float gw = use_sig ? (1.0f / (1.0f + exp(-zv.w))) : (zv.w / (1.0f + exp(-zv.w)));
            float4 res = float4(
                yo.x * inv * wv.x * gx,
                yo.y * inv * wv.y * gy,
                yo.z * inv * wv.z * gz,
                yo.w * inv * wv.w * gw);
            reinterpret_cast<device float4*>(out + base)[lane] = res;
            mtl_store_q8_1_quad(q8_out + ulong(hv) * 4ul + ulong(lane >> 3), res, uint(lane));
        }
        if (r + 1 < rep) {
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
}

kernel void mtl_llm_gdn_recur_norm_gate_multi8_128(
    const device float* qkv_conv [[buffer(0)]],
    const device float* z [[buffer(1)]],
    const device float* alpha [[buffer(2)]],
    const device float* beta [[buffer(3)]],
    const device float* ssm_a [[buffer(4)]],
    const device float* ssm_dt [[buffer(5)]],
    const device float* ssm_norm [[buffer(6)]],
    device float* out [[buffer(7)]],
    device float* s0 [[buffer(8)]],
    device float* s1 [[buffer(9)]],
    device float* s2 [[buffer(10)]],
    device float* s3 [[buffer(11)]],
    device float* s4 [[buffer(12)]],
    device float* s5 [[buffer(13)]],
    device float* s6 [[buffer(14)]],
    device float* s7 [[buffer(15)]],
    constant UbtGdnRecurParams& p [[buffer(16)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    int hv = int(tgid.x);
    int u = int(tgid.y);
    if (hv >= p.n_v_heads || u >= p.b_cnt) return;
    device float* ssm_state = (u == 0) ? s0 : (u == 1) ? s1 : (u == 2) ? s2 : (u == 3) ? s3 : (u == 4) ? s4 : (u == 5) ? s5 : (u == 6) ? s6 : s7;
    int sg = int(tid >> 5);
    int lane = int(tid & 31u);
    int row0 = sg * 16;
    int nk = (p.n_k_heads < 0) ? -p.n_k_heads : p.n_k_heads;
    int hk = (p.n_k_heads < 0) ? (hv / (p.n_v_heads / nk)) : (hv % nk);
    int q_dim = nk * 128;
    int v_dim = p.n_v_heads * 128;
    int conv_dim = q_dim * 2 + v_dim;
    float aeps = fabs(p.eps);
    int use_sig = (p.eps < 0.0f) ? 1 : 0;

    threadgroup float4 sm_q[32];
    threadgroup float4 sm_k[32];
    threadgroup float sm_y[128];
    threadgroup float sm_sc[2];

    const device float* qt = qkv_conv + ulong(u) * ulong(conv_dim);
    if (sg == 0) {
        float4 qv = reinterpret_cast<const device float4*>(qt + ulong(hk) * 128ul)[lane];
        float qq = simd_sum(dot(qv, qv));
        sm_q[lane] = qv * (rsqrt(qq + aeps) * 0.08838834764831845f);
        if (lane == 0) {
            float a_in = alpha[ulong(u) * ulong(p.n_v_heads) + ulong(hv)] + ssm_dt[hv];
            float sp = (a_in > 20.0f) ? a_in : log(1.0f + exp(a_in));
            sm_sc[0] = exp(ssm_a[hv] * sp);
            sm_sc[1] = 1.0f / (1.0f + exp(-beta[ulong(u) * ulong(p.n_v_heads) + ulong(hv)]));
        }
    } else if (sg == 1) {
        float4 kv = reinterpret_cast<const device float4*>(qt + ulong(q_dim) + ulong(hk) * 128ul)[lane];
        float kk = simd_sum(dot(kv, kv));
        sm_k[lane] = kv * rsqrt(kk + aeps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float4 qv = sm_q[lane];
    float4 kv = sm_k[lane];
    float decay = sm_sc[0];
    float bv = sm_sc[1];
    const device float* vh = qt + ulong(q_dim * 2) + ulong(hv) * 128ul + ulong(row0);
    float4 vh0 = reinterpret_cast<const device float4*>(vh)[0];
    float4 vh1 = reinterpret_cast<const device float4*>(vh)[1];
    float4 vh2 = reinterpret_cast<const device float4*>(vh)[2];
    float4 vh3 = reinterpret_cast<const device float4*>(vh)[3];
    float v_arr[16] = {
        vh0.x, vh0.y, vh0.z, vh0.w, vh1.x, vh1.y, vh1.z, vh1.w,
        vh2.x, vh2.y, vh2.z, vh2.w, vh3.x, vh3.y, vh3.z, vh3.w
    };
    ulong h_off = ulong(hv) * 16384ul;
    bool state_f16 = (p.head_dim < 0);
    float yv[16];
    if (state_f16) {
        device half* ssm_h = reinterpret_cast<device half*>(ssm_state);
        #pragma unroll
        for (int i = 0; i < 16; i += 2) {
            device half4* sp0 = reinterpret_cast<device half4*>(ssm_h + h_off + ulong(row0 + i) * 128ul);
            device half4* sp1 = reinterpret_cast<device half4*>(ssm_h + h_off + ulong(row0 + i + 1) * 128ul);
            float4 sr0 = float4(sp0[lane]) * decay;
            float4 sr1 = float4(sp1[lane]) * decay;
            float km0 = simd_sum(dot(sr0, kv));
            float km1 = simd_sum(dot(sr1, kv));
            sr0 = fma(kv, float4((v_arr[i] - km0) * bv), sr0);
            sr1 = fma(kv, float4((v_arr[i + 1] - km1) * bv), sr1);
            sp0[lane] = half4(sr0);
            sp1[lane] = half4(sr1);
            yv[i] = simd_sum(dot(sr0, qv));
            yv[i + 1] = simd_sum(dot(sr1, qv));
        }
    } else {
        #pragma unroll
        for (int i = 0; i < 16; i += 2) {
            device float4* sp0 = reinterpret_cast<device float4*>(ssm_state + h_off + ulong(row0 + i) * 128ul);
            device float4* sp1 = reinterpret_cast<device float4*>(ssm_state + h_off + ulong(row0 + i + 1) * 128ul);
            float4 sr0 = sp0[lane] * decay;
            float4 sr1 = sp1[lane] * decay;
            float km0 = simd_sum(dot(sr0, kv));
            float km1 = simd_sum(dot(sr1, kv));
            sr0 = fma(kv, float4((v_arr[i] - km0) * bv), sr0);
            sr1 = fma(kv, float4((v_arr[i + 1] - km1) * bv), sr1);
            sp0[lane] = sr0;
            sp1[lane] = sr1;
            yv[i] = simd_sum(dot(sr0, qv));
            yv[i + 1] = simd_sum(dot(sr1, qv));
        }
    }
    if (lane == 0) {
        reinterpret_cast<threadgroup float4*>(sm_y + row0)[0] = float4(yv[0], yv[1], yv[2], yv[3]);
        reinterpret_cast<threadgroup float4*>(sm_y + row0)[1] = float4(yv[4], yv[5], yv[6], yv[7]);
        reinterpret_cast<threadgroup float4*>(sm_y + row0)[2] = float4(yv[8], yv[9], yv[10], yv[11]);
        reinterpret_cast<threadgroup float4*>(sm_y + row0)[3] = float4(yv[12], yv[13], yv[14], yv[15]);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sg == 0) {
        ulong base = (ulong(u) * ulong(p.n_v_heads) + ulong(hv)) * 128ul;
        float4 yo = reinterpret_cast<threadgroup float4*>(sm_y)[lane];
        float ss = simd_sum(dot(yo, yo));
        float inv = rsqrt(ss * (1.0f / 128.0f) + aeps);
        float4 zv = reinterpret_cast<const device float4*>(z + base)[lane];
        float4 wv = reinterpret_cast<const device float4*>(ssm_norm)[lane];
        float gx = use_sig ? (1.0f / (1.0f + exp(-zv.x))) : (zv.x / (1.0f + exp(-zv.x)));
        float gy = use_sig ? (1.0f / (1.0f + exp(-zv.y))) : (zv.y / (1.0f + exp(-zv.y)));
        float gz = use_sig ? (1.0f / (1.0f + exp(-zv.z))) : (zv.z / (1.0f + exp(-zv.z)));
        float gw = use_sig ? (1.0f / (1.0f + exp(-zv.w))) : (zv.w / (1.0f + exp(-zv.w)));
        reinterpret_cast<device float4*>(out + base)[lane] = float4(
            yo.x * inv * wv.x * gx,
            yo.y * inv * wv.y * gy,
            yo.z * inv * wv.z * gz,
            yo.w * inv * wv.w * gw);
    }
}

struct MtlGdnArAllParams {
    device float* ptrs[256];
    int conv_dim;
    int d_conv;
    int n_k_heads;
    int n_v_heads;
    int head_dim;
    int b_cnt;
    float eps;
    int pad;
};

kernel void mtl_rad_llm_gdn_conv_silu_all(
    const device float* qkv [[buffer(0)]],
    const device float* conv_w [[buffer(1)]],
    device float* qkv_out [[buffer(2)]],
    constant MtlGdnArAllParams& p [[buffer(3)]],
    uint2 gid [[thread_position_in_grid]]
) {
    int c = int(gid.x);
    int u = int(gid.y);
    if (c >= p.conv_dim || u >= p.b_cnt) return;
    device float* cs = p.ptrs[u];
    int hist = p.d_conv - 1;
    const device float* wc = conv_w + ulong(c) * ulong(p.d_conv);
    float x = qkv[ulong(u) * ulong(p.conv_dim) + ulong(c)];
    float acc = 0.0f;
    for (int k = 0; k < hist; ++k) {
        acc = fma(cs[ulong(k) * ulong(p.conv_dim) + ulong(c)], wc[k], acc);
    }
    acc = fma(x, wc[hist], acc);
    for (int k = 0; k + 1 < hist; ++k) {
        cs[ulong(k) * ulong(p.conv_dim) + ulong(c)] = cs[ulong(k + 1) * ulong(p.conv_dim) + ulong(c)];
    }
    if (hist > 0) cs[ulong(hist - 1) * ulong(p.conv_dim) + ulong(c)] = x;
    qkv_out[ulong(u) * ulong(p.conv_dim) + ulong(c)] = acc / (1.0f + exp(-acc));
}

kernel void mtl_llm_gdn_recur_norm_gate_all_128(
    const device float* qkv_conv [[buffer(0)]],
    const device float* z [[buffer(1)]],
    const device float* alpha [[buffer(2)]],
    const device float* beta [[buffer(3)]],
    const device float* ssm_a [[buffer(4)]],
    const device float* ssm_dt [[buffer(5)]],
    const device float* ssm_norm [[buffer(6)]],
    device float* out [[buffer(7)]],
    constant MtlGdnArAllParams& p [[buffer(8)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    int hv = int(tgid.x);
    int u = int(tgid.y);
    if (hv >= p.n_v_heads || u >= p.b_cnt) return;
    device float* ssm_state = p.ptrs[u];
    int sg = int(tid >> 5);
    int lane = int(tid & 31u);
    int row0 = sg * 16;
    int nk = (p.n_k_heads < 0) ? -p.n_k_heads : p.n_k_heads;
    int hk = (p.n_k_heads < 0) ? (hv / (p.n_v_heads / nk)) : (hv % nk);
    int q_dim = nk * 128;
    int v_dim = p.n_v_heads * 128;
    int conv_dim = q_dim * 2 + v_dim;
    float aeps = fabs(p.eps);
    int use_sig = (p.eps < 0.0f) ? 1 : 0;

    threadgroup float4 sm_q[32];
    threadgroup float4 sm_k[32];
    threadgroup float sm_y[128];
    threadgroup float sm_sc[2];

    const device float* qt = qkv_conv + ulong(u) * ulong(conv_dim);
    if (sg == 0) {
        float4 qv = reinterpret_cast<const device float4*>(qt + ulong(hk) * 128ul)[lane];
        float qq = simd_sum(dot(qv, qv));
        sm_q[lane] = qv * (rsqrt(qq + aeps) * 0.08838834764831845f);
        if (lane == 0) {
            float a_in = alpha[ulong(u) * ulong(p.n_v_heads) + ulong(hv)] + ssm_dt[hv];
            float sp = (a_in > 20.0f) ? a_in : log(1.0f + exp(a_in));
            sm_sc[0] = exp(ssm_a[hv] * sp);
            sm_sc[1] = 1.0f / (1.0f + exp(-beta[ulong(u) * ulong(p.n_v_heads) + ulong(hv)]));
        }
    } else if (sg == 1) {
        float4 kv = reinterpret_cast<const device float4*>(qt + ulong(q_dim) + ulong(hk) * 128ul)[lane];
        float kk = simd_sum(dot(kv, kv));
        sm_k[lane] = kv * rsqrt(kk + aeps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float4 qv = sm_q[lane];
    float4 kv = sm_k[lane];
    float decay = sm_sc[0];
    float bv = sm_sc[1];
    const device float* vh = qt + ulong(q_dim * 2) + ulong(hv) * 128ul + ulong(row0);
    float4 vh0 = reinterpret_cast<const device float4*>(vh)[0];
    float4 vh1 = reinterpret_cast<const device float4*>(vh)[1];
    float4 vh2 = reinterpret_cast<const device float4*>(vh)[2];
    float4 vh3 = reinterpret_cast<const device float4*>(vh)[3];
    float v_arr[16] = {
        vh0.x, vh0.y, vh0.z, vh0.w, vh1.x, vh1.y, vh1.z, vh1.w,
        vh2.x, vh2.y, vh2.z, vh2.w, vh3.x, vh3.y, vh3.z, vh3.w
    };
    ulong h_off = ulong(hv) * 16384ul;
    bool state_f16 = (p.head_dim < 0);
    float yv[16];
    if (state_f16) {
        device half* ssm_h = reinterpret_cast<device half*>(ssm_state);
        #pragma unroll
        for (int i = 0; i < 16; i += 2) {
            device half4* sp0 = reinterpret_cast<device half4*>(ssm_h + h_off + ulong(row0 + i) * 128ul);
            device half4* sp1 = reinterpret_cast<device half4*>(ssm_h + h_off + ulong(row0 + i + 1) * 128ul);
            float4 sr0 = float4(sp0[lane]) * decay;
            float4 sr1 = float4(sp1[lane]) * decay;
            float km0 = simd_sum(dot(sr0, kv));
            float km1 = simd_sum(dot(sr1, kv));
            sr0 = fma(kv, float4((v_arr[i] - km0) * bv), sr0);
            sr1 = fma(kv, float4((v_arr[i + 1] - km1) * bv), sr1);
            sp0[lane] = half4(sr0);
            sp1[lane] = half4(sr1);
            yv[i] = simd_sum(dot(sr0, qv));
            yv[i + 1] = simd_sum(dot(sr1, qv));
        }
    } else {
        #pragma unroll
        for (int i = 0; i < 16; i += 2) {
            device float4* sp0 = reinterpret_cast<device float4*>(ssm_state + h_off + ulong(row0 + i) * 128ul);
            device float4* sp1 = reinterpret_cast<device float4*>(ssm_state + h_off + ulong(row0 + i + 1) * 128ul);
            float4 sr0 = sp0[lane] * decay;
            float4 sr1 = sp1[lane] * decay;
            float km0 = simd_sum(dot(sr0, kv));
            float km1 = simd_sum(dot(sr1, kv));
            sr0 = fma(kv, float4((v_arr[i] - km0) * bv), sr0);
            sr1 = fma(kv, float4((v_arr[i + 1] - km1) * bv), sr1);
            sp0[lane] = sr0;
            sp1[lane] = sr1;
            yv[i] = simd_sum(dot(sr0, qv));
            yv[i + 1] = simd_sum(dot(sr1, qv));
        }
    }
    if (lane == 0) {
        reinterpret_cast<threadgroup float4*>(sm_y + row0)[0] = float4(yv[0], yv[1], yv[2], yv[3]);
        reinterpret_cast<threadgroup float4*>(sm_y + row0)[1] = float4(yv[4], yv[5], yv[6], yv[7]);
        reinterpret_cast<threadgroup float4*>(sm_y + row0)[2] = float4(yv[8], yv[9], yv[10], yv[11]);
        reinterpret_cast<threadgroup float4*>(sm_y + row0)[3] = float4(yv[12], yv[13], yv[14], yv[15]);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sg == 0) {
        ulong base = (ulong(u) * ulong(p.n_v_heads) + ulong(hv)) * 128ul;
        float4 yo = reinterpret_cast<threadgroup float4*>(sm_y)[lane];
        float ss = simd_sum(dot(yo, yo));
        float inv = rsqrt(ss * (1.0f / 128.0f) + aeps);
        float4 zv = reinterpret_cast<const device float4*>(z + base)[lane];
        float4 wv = reinterpret_cast<const device float4*>(ssm_norm)[lane];
        float gx = use_sig ? (1.0f / (1.0f + exp(-zv.x))) : (zv.x / (1.0f + exp(-zv.x)));
        float gy = use_sig ? (1.0f / (1.0f + exp(-zv.y))) : (zv.y / (1.0f + exp(-zv.y)));
        float gz = use_sig ? (1.0f / (1.0f + exp(-zv.z))) : (zv.z / (1.0f + exp(-zv.z)));
        float gw = use_sig ? (1.0f / (1.0f + exp(-zv.w))) : (zv.w / (1.0f + exp(-zv.w)));
        reinterpret_cast<device float4*>(out + base)[lane] = float4(
            yo.x * inv * wv.x * gx,
            yo.y * inv * wv.y * gy,
            yo.z * inv * wv.z * gz,
            yo.w * inv * wv.w * gw);
    }
}

kernel void mtl_llm_gdn_norm_gate_tree(
    device float* out [[buffer(0)]],
    const device float* z [[buffer(1)]],
    const device float* ssm_norm [[buffer(2)]],
    constant UbtGdnRecurParams& p [[buffer(3)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_threadgroup]]
) {
    int hv = int(tgid.x);
    int t = int(tgid.y);
    if (hv >= p.n_v_heads || t >= p.b_cnt) return;
    ulong base = (ulong(t) * ulong(p.n_v_heads) + ulong(hv)) * ulong(p.head_dim);
    device float4* o4 = reinterpret_cast<device float4*>(out + base);
    const device float4* z4 = reinterpret_cast<const device float4*>(z + base);
    const device float4* w4 = reinterpret_cast<const device float4*>(ssm_norm);
    float4 yv = o4[lane];
    float ss = simd_sum(dot(yv, yv));
    int use_sig = (p.eps < 0.0f) ? 1 : 0;
    float inv = rsqrt(ss / float(p.head_dim) + fabs(p.eps));
    float4 zv = z4[lane];
    float4 wv = w4[lane];
    float gx = use_sig ? (1.0f / (1.0f + exp(-zv.x))) : (zv.x / (1.0f + exp(-zv.x)));
    float gy = use_sig ? (1.0f / (1.0f + exp(-zv.y))) : (zv.y / (1.0f + exp(-zv.y)));
    float gz = use_sig ? (1.0f / (1.0f + exp(-zv.z))) : (zv.z / (1.0f + exp(-zv.z)));
    float gw = use_sig ? (1.0f / (1.0f + exp(-zv.w))) : (zv.w / (1.0f + exp(-zv.w)));
    o4[lane] = float4(
        yv.x * inv * wv.x * gx,
        yv.y * inv * wv.y * gy,
        yv.z * inv * wv.z * gz,
        yv.w * inv * wv.w * gw);
}

kernel void mtl_llm_gdn_commit_conv(
    const device float* qkv_raw [[buffer(0)]],
    const device int* d_path [[buffer(1)]],
    device float* conv_state [[buffer(2)]],
    constant UbtGdnConvParams& p [[buffer(3)]],
    uint gid [[thread_position_in_grid]]
) {
    int c = int(gid);
    if (c >= p.conv_dim) return;
    int hist = p.d_conv - 1;
    float tmp[8];
    for (int tap = 0; tap < hist; ++tap) {
        int idx = p.b_cnt - hist + tap;
        if (idx < 0) {
            tmp[tap] = conv_state[ulong(idx + hist) * ulong(p.conv_dim) + ulong(c)];
        } else {
            int nid = d_path[idx];
            tmp[tap] = qkv_raw[ulong(nid) * ulong(p.conv_dim) + ulong(c)];
        }
    }
    for (int tap = 0; tap < hist; ++tap) {
        conv_state[ulong(tap) * ulong(p.conv_dim) + ulong(c)] = tmp[tap];
    }
}

kernel void mtl_llm_gdn_commit_ssm_128(
    const device float* qkv_conv [[buffer(0)]],
    const device float* alpha [[buffer(1)]],
    const device float* beta [[buffer(2)]],
    const device float* ssm_a [[buffer(3)]],
    const device float* ssm_dt [[buffer(4)]],
    const device int* d_path [[buffer(5)]],
    device float* ssm_state [[buffer(6)]],
    constant UbtGdnRecurParams& p [[buffer(7)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    int hv = int(tgid);
    if (hv >= p.n_v_heads) return;
    int sg = int(tid >> 5);
    int lane = int(tid & 31u);
    int row0 = sg * 8;
    bool state_f16 = (p.head_dim < 0);
    int nk = (p.n_k_heads < 0) ? -p.n_k_heads : p.n_k_heads;
    int hk = (p.n_k_heads < 0) ? (hv / (p.n_v_heads / nk)) : (hv % nk);
    int q_dim = nk * 128;
    int v_dim = p.n_v_heads * 128;
    int conv_dim = q_dim * 2 + v_dim;
    float aeps = fabs(p.eps);
    float sa = ssm_a[hv];
    float dt_b = ssm_dt[hv];
    ulong h_off = ulong(hv) * 16384ul;
    threadgroup float4 sm_k[32];
    threadgroup float sm_sc[2];
    float4 sr[8];
    if (state_f16) {
        device half* ssm_h = reinterpret_cast<device half*>(ssm_state);
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            sr[i] = float4(reinterpret_cast<device half4*>(ssm_h + h_off + ulong(row0 + i) * 128ul)[lane]);
        }
    } else {
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            sr[i] = reinterpret_cast<device float4*>(ssm_state + h_off + ulong(row0 + i) * 128ul)[lane];
        }
    }
    for (int k = 0; k < p.b_cnt; ++k) {
        int t = d_path[k];
        const device float* qt = qkv_conv + ulong(t) * ulong(conv_dim);
        if (sg == 0) {
            float4 kv = reinterpret_cast<const device float4*>(qt + ulong(q_dim) + ulong(hk) * 128ul)[lane];
            float kk = simd_sum(dot(kv, kv));
            sm_k[lane] = kv * rsqrt(kk + aeps);
            if (lane == 0) {
                float a_in = alpha[ulong(t) * ulong(p.n_v_heads) + ulong(hv)] + dt_b;
                float sp = (a_in > 20.0f) ? a_in : log(1.0f + exp(a_in));
                sm_sc[0] = exp(sa * sp);
                sm_sc[1] = 1.0f / (1.0f + exp(-beta[ulong(t) * ulong(p.n_v_heads) + ulong(hv)]));
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float4 kv = sm_k[lane];
        float decay = sm_sc[0];
        float bv = sm_sc[1];
        const device float* vh = qt + ulong(q_dim * 2) + ulong(hv) * 128ul + ulong(row0);
        float4 vh0 = reinterpret_cast<const device float4*>(vh)[0];
        float4 vh1 = reinterpret_cast<const device float4*>(vh)[1];
        float v_arr[8] = {vh0.x, vh0.y, vh0.z, vh0.w, vh1.x, vh1.y, vh1.z, vh1.w};
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            sr[i] *= decay;
            float km = simd_sum(dot(sr[i], kv));
            sr[i] = fma(kv, float4((v_arr[i] - km) * bv), sr[i]);
        }
        if (k + 1 < p.b_cnt) threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (state_f16) {
        device half* ssm_h = reinterpret_cast<device half*>(ssm_state);
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            reinterpret_cast<device half4*>(ssm_h + h_off + ulong(row0 + i) * 128ul)[lane] = half4(sr[i]);
        }
    } else {
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            reinterpret_cast<device float4*>(ssm_state + h_off + ulong(row0 + i) * 128ul)[lane] = sr[i];
        }
    }
}

kernel void mtl_llm_gdn_commit_ssm(
    const device float* qkv_conv [[buffer(0)]],
    const device float* alpha [[buffer(1)]],
    const device float* beta [[buffer(2)]],
    const device float* ssm_a [[buffer(3)]],
    const device float* ssm_dt [[buffer(4)]],
    const device int* d_path [[buffer(5)]],
    device float* ssm_state [[buffer(6)]],
    constant UbtGdnRecurParams& p [[buffer(7)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    int sg = int(tid >> 5);
    int lane = int(tid & 31u);
    int hv = int(tgid.y);
    int row0 = (int(tgid.x) * 4 + sg) * 8;
    bool state_f16 = (p.head_dim < 0);
    int hd = state_f16 ? -p.head_dim : p.head_dim;
    if (hv >= p.n_v_heads || row0 >= hd) return;
    int nk = (p.n_k_heads < 0) ? -p.n_k_heads : p.n_k_heads;
    int hk = (p.n_k_heads < 0) ? (hv / (p.n_v_heads / nk)) : (hv % nk);
    int q_dim = nk * hd;
    int v_dim = p.n_v_heads * hd;
    int conv_dim = q_dim * 2 + v_dim;
    float sa = ssm_a[hv];
    float dt_b = ssm_dt[hv];
    ulong h_off = ulong(hv) * ulong(hd) * ulong(hd);
    float4 sr[8];
    if (state_f16) {
        device half* ssm_h = reinterpret_cast<device half*>(ssm_state);
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            int ri = min(row0 + i, hd - 1);
            sr[i] = float4(reinterpret_cast<device half4*>(ssm_h + h_off + ulong(ri) * ulong(hd))[lane]);
        }
    } else {
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            int ri = min(row0 + i, hd - 1);
            sr[i] = reinterpret_cast<device float4*>(ssm_state + h_off + ulong(ri) * ulong(hd))[lane];
        }
    }
    for (int k = 0; k < p.b_cnt; ++k) {
        int t = d_path[k];
        const device float* qt = qkv_conv + ulong(t) * ulong(conv_dim);
        const device float4* kh4 = reinterpret_cast<const device float4*>(qt + ulong(q_dim) + ulong(hk) * ulong(hd));
        const device float* vh = qt + ulong(q_dim * 2) + ulong(hv) * ulong(hd);
        float4 kv = kh4[lane];
        float kk = simd_sum(dot(kv, kv));
        kv *= rsqrt(kk + fabs(p.eps));
        float a_in = alpha[ulong(t) * ulong(p.n_v_heads) + ulong(hv)] + dt_b;
        float sp = (a_in > 20.0f) ? a_in : log(1.0f + exp(a_in));
        float decay = exp(sa * sp);
        float bv = 1.0f / (1.0f + exp(-beta[ulong(t) * ulong(p.n_v_heads) + ulong(hv)]));
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            int ri = min(row0 + i, hd - 1);
            sr[i] *= decay;
            float km = simd_sum(dot(sr[i], kv));
            sr[i] = fma(kv, float4((vh[ri] - km) * bv), sr[i]);
        }
    }
    if (state_f16) {
        device half* ssm_h = reinterpret_cast<device half*>(ssm_state);
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            if (row0 + i < hd) {
                reinterpret_cast<device half4*>(ssm_h + h_off + ulong(row0 + i) * ulong(hd))[lane] = half4(sr[i]);
            }
        }
    } else {
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            if (row0 + i < hd) {
                reinterpret_cast<device float4*>(ssm_state + h_off + ulong(row0 + i) * ulong(hd))[lane] = sr[i];
            }
        }
    }
}

struct UbtTopkParams {
    int vocab_size;
};

kernel void mtl_llm_topk64_rows(
    const device float* logits [[buffer(0)]],
    device float* out_vals [[buffer(1)]],
    device int* out_ids [[buffer(2)]],
    constant UbtTopkParams& p [[buffer(3)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    int row = int(tgid);
    const device float* rp = logits + ulong(row) * ulong(p.vocab_size);
    threadgroup float sm_v[256];
    threadgroup int sm_i[256];
    threadgroup int sm_t[256];
    threadgroup float picked_v[64];
    threadgroup int picked_i[64];
    threadgroup float sm_ovf;

    float lv[8];
    int li[8];
    for (int j = 0; j < 8; ++j) {
        lv[j] = -1e30f;
        li[j] = -1;
    }
    float ninth = -1e30f;
    for (int i = int(tid); i < p.vocab_size; i += 256) {
        float v = rp[i];
        if (v > lv[7]) {
            if (lv[7] > ninth) ninth = lv[7];
            int pos = 7;
            while (pos > 0 && (v > lv[pos - 1] || (v == lv[pos - 1] && i < li[pos - 1]))) {
                lv[pos] = lv[pos - 1];
                li[pos] = li[pos - 1];
                --pos;
            }
            lv[pos] = v;
            li[pos] = i;
        } else if (v > ninth) {
            ninth = v;
        }
    }
    sm_v[tid] = ninth;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint st = 128u; st > 0u; st >>= 1u) {
        if (tid < st && sm_v[tid + st] > sm_v[tid]) sm_v[tid] = sm_v[tid + st];
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (tid == 0u) sm_ovf = sm_v[0];
    threadgroup_barrier(mem_flags::mem_threadgroup);

    int cur = 0;
    for (int k = 0; k < 64; ++k) {
        sm_v[tid] = (cur < 8) ? lv[cur] : -1e30f;
        sm_i[tid] = (cur < 8) ? li[cur] : -1;
        sm_t[tid] = int(tid);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint st = 128u; st > 0u; st >>= 1u) {
            if (tid < st) {
                float vb = sm_v[tid + st];
                int ib = sm_i[tid + st];
                if (vb > sm_v[tid] || (vb == sm_v[tid] && ib >= 0 && (sm_i[tid] < 0 || ib < sm_i[tid]))) {
                    sm_v[tid] = vb;
                    sm_i[tid] = ib;
                    sm_t[tid] = sm_t[tid + st];
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        if (tid == 0u) {
            picked_v[k] = sm_v[0];
            picked_i[k] = sm_i[0];
        }
        if (int(tid) == sm_t[0] && cur < 8) cur += 1;
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (sm_ovf >= picked_v[63]) {
        for (int k = 0; k < 64; ++k) {
            float bv = -1e30f;
            int bi = -1;
            for (int i = int(tid); i < p.vocab_size; i += 256) {
                float v = rp[i];
                if (v > bv) {
                    bool dup = false;
                    for (int q = 0; q < k; ++q) {
                        if (picked_i[q] == i) { dup = true; break; }
                    }
                    if (!dup) { bv = v; bi = i; }
                }
            }
            sm_v[tid] = bv;
            sm_i[tid] = bi;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            for (uint st = 128u; st > 0u; st >>= 1u) {
                if (tid < st) {
                    if (sm_v[tid + st] > sm_v[tid] || (sm_v[tid + st] == sm_v[tid] && sm_i[tid + st] < sm_i[tid])) {
                        sm_v[tid] = sm_v[tid + st];
                        sm_i[tid] = sm_i[tid + st];
                    }
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
            if (tid == 0u) {
                picked_v[k] = sm_v[0];
                picked_i[k] = sm_i[0];
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    if (tid < 64u) {
        out_vals[ulong(row) * 64ul + ulong(tid)] = picked_v[tid];
        out_ids[ulong(row) * 64ul + ulong(tid)] = picked_i[tid];
    }
}

kernel void mtl_llm_silu(
    device float* x [[buffer(0)]],
    constant UbtTopkParams& p [[buffer(1)]],
    uint gid [[thread_position_in_grid]]
) {
    int i = int(gid);
    if (i < p.vocab_size) {
        float v = x[i];
        x[i] = v / (1.0f + exp(-v));
    }
}
