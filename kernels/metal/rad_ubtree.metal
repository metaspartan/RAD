struct UbtGqaTreeParams {
    int pos0;
    int b_cnt;
    int n_head;
    int n_head_kv;
    int dh;
    int swa_window;
    float softcap;
    int has_anc;
};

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
    int row0 = (int(tgid.x) * 4 + sg) * 4;
    if (hv >= p.n_v_heads || row0 >= p.head_dim) return;
    int r1 = min(row0 + 1, p.head_dim - 1);
    int r2 = min(row0 + 2, p.head_dim - 1);
    int r3 = min(row0 + 3, p.head_dim - 1);
    int hk = hv % p.n_k_heads;
    int q_dim = p.n_k_heads * p.head_dim;
    int v_dim = p.n_v_heads * p.head_dim;
    int conv_dim = q_dim * 2 + v_dim;
    float q_scale = rsqrt(float(p.head_dim));
    float sa = ssm_a[hv];
    float dt_b = ssm_dt[hv];
    ulong layer_elems = ulong(p.n_v_heads) * ulong(p.head_dim) * ulong(p.head_dim);
    ulong h_off = ulong(hv) * ulong(p.head_dim) * ulong(p.head_dim);
    ulong o0 = h_off + ulong(row0) * ulong(p.head_dim);
    ulong o1 = h_off + ulong(r1) * ulong(p.head_dim);
    ulong o2 = h_off + ulong(r2) * ulong(p.head_dim);
    ulong o3 = h_off + ulong(r3) * ulong(p.head_dim);

    ulong need_store = 0ul;
    for (int j = 1; j < p.b_cnt; ++j) {
        int par_j = d_tree_parent[j];
        if (par_j >= 0 && j != par_j + 1) need_store |= (1ul << uint(par_j));
    }

    float4 sr0(0.0f), sr1(0.0f), sr2(0.0f), sr3(0.0f);
    int last_t = -2;
    for (int t = 0; t < p.b_cnt; ++t) {
        int par = d_tree_parent[t];
        if (par != last_t) {
            const device float* src = (par < 0) ? ssm_state : (tree_ssm + ulong(par) * layer_elems);
            sr0 = reinterpret_cast<const device float4*>(src + o0)[lane];
            sr1 = reinterpret_cast<const device float4*>(src + o1)[lane];
            sr2 = reinterpret_cast<const device float4*>(src + o2)[lane];
            sr3 = reinterpret_cast<const device float4*>(src + o3)[lane];
        }
        const device float* qt = qkv_conv + ulong(t) * ulong(conv_dim);
        const device float4* qh4 = reinterpret_cast<const device float4*>(qt + ulong(hk) * ulong(p.head_dim));
        const device float4* kh4 = reinterpret_cast<const device float4*>(qt + ulong(q_dim) + ulong(hk) * ulong(p.head_dim));
        const device float* vh = qt + ulong(q_dim * 2) + ulong(hv) * ulong(p.head_dim);
        float4 qv = qh4[lane];
        float4 kv = kh4[lane];
        float qq = simd_sum(dot(qv, qv));
        float kk = simd_sum(dot(kv, kv));
        qv *= rsqrt(qq + p.eps) * q_scale;
        kv *= rsqrt(kk + p.eps);
        float a_in = alpha[ulong(t) * ulong(p.n_v_heads) + ulong(hv)] + dt_b;
        float sp = (a_in > 20.0f) ? a_in : log(1.0f + exp(a_in));
        float decay = exp(sa * sp);
        float bv = 1.0f / (1.0f + exp(-beta[ulong(t) * ulong(p.n_v_heads) + ulong(hv)]));
        sr0 *= decay; sr1 *= decay; sr2 *= decay; sr3 *= decay;
        float km0 = simd_sum(dot(sr0, kv));
        float km1 = simd_sum(dot(sr1, kv));
        float km2 = simd_sum(dot(sr2, kv));
        float km3 = simd_sum(dot(sr3, kv));
        float4 v4 = (row0 + 3 < p.head_dim)
            ? *reinterpret_cast<const device float4*>(vh + row0)
            : float4(vh[row0], vh[r1], vh[r2], vh[r3]);
        sr0 = fma(kv, (v4.x - km0) * bv, sr0);
        sr1 = fma(kv, (v4.y - km1) * bv, sr1);
        sr2 = fma(kv, (v4.z - km2) * bv, sr2);
        sr3 = fma(kv, (v4.w - km3) * bv, sr3);
        float y0 = simd_sum(dot(sr0, qv));
        float y1 = simd_sum(dot(sr1, qv));
        float y2 = simd_sum(dot(sr2, qv));
        float y3 = simd_sum(dot(sr3, qv));
        if (lane == 0) {
            ulong ob = (ulong(t) * ulong(p.n_v_heads) + ulong(hv)) * ulong(p.head_dim) + ulong(row0);
            if (row0 + 3 < p.head_dim) {
                *reinterpret_cast<device float4*>(out + ob) = float4(y0, y1, y2, y3);
            } else {
                out[ob] = y0;
                if (row0 + 1 < p.head_dim) out[ob + 1] = y1;
                if (row0 + 2 < p.head_dim) out[ob + 2] = y2;
            }
        }
        if (((need_store >> uint(t)) & 1ul) != 0ul) {
            device float* dst = tree_ssm + ulong(t) * layer_elems;
            reinterpret_cast<device float4*>(dst + o0)[lane] = sr0;
            if (row0 + 1 < p.head_dim) reinterpret_cast<device float4*>(dst + o1)[lane] = sr1;
            if (row0 + 2 < p.head_dim) reinterpret_cast<device float4*>(dst + o2)[lane] = sr2;
            if (row0 + 3 < p.head_dim) reinterpret_cast<device float4*>(dst + o3)[lane] = sr3;
        }
        last_t = t;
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
    float inv = rsqrt(ss / float(p.head_dim) + p.eps);
    float4 zv = z4[lane];
    float4 wv = w4[lane];
    o4[lane] = float4(
        yv.x * inv * wv.x * (zv.x / (1.0f + exp(-zv.x))),
        yv.y * inv * wv.y * (zv.y / (1.0f + exp(-zv.y))),
        yv.z * inv * wv.z * (zv.z / (1.0f + exp(-zv.z))),
        yv.w * inv * wv.w * (zv.w / (1.0f + exp(-zv.w))));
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
    int row0 = (int(tgid.x) * 4 + sg) * 4;
    if (hv >= p.n_v_heads || row0 >= p.head_dim) return;
    int r1 = min(row0 + 1, p.head_dim - 1);
    int r2 = min(row0 + 2, p.head_dim - 1);
    int r3 = min(row0 + 3, p.head_dim - 1);
    int hk = hv % p.n_k_heads;
    int q_dim = p.n_k_heads * p.head_dim;
    int v_dim = p.n_v_heads * p.head_dim;
    int conv_dim = q_dim * 2 + v_dim;
    float sa = ssm_a[hv];
    float dt_b = ssm_dt[hv];
    ulong h_off = ulong(hv) * ulong(p.head_dim) * ulong(p.head_dim);
    device float4* sp0 = reinterpret_cast<device float4*>(ssm_state + h_off + ulong(row0) * ulong(p.head_dim));
    device float4* sp1 = reinterpret_cast<device float4*>(ssm_state + h_off + ulong(r1) * ulong(p.head_dim));
    device float4* sp2 = reinterpret_cast<device float4*>(ssm_state + h_off + ulong(r2) * ulong(p.head_dim));
    device float4* sp3 = reinterpret_cast<device float4*>(ssm_state + h_off + ulong(r3) * ulong(p.head_dim));
    float4 sr0 = sp0[lane], sr1 = sp1[lane], sr2 = sp2[lane], sr3 = sp3[lane];
    for (int k = 0; k < p.b_cnt; ++k) {
        int t = d_path[k];
        const device float* qt = qkv_conv + ulong(t) * ulong(conv_dim);
        const device float4* kh4 = reinterpret_cast<const device float4*>(qt + ulong(q_dim) + ulong(hk) * ulong(p.head_dim));
        const device float* vh = qt + ulong(q_dim * 2) + ulong(hv) * ulong(p.head_dim);
        float4 kv = kh4[lane];
        float kk = simd_sum(dot(kv, kv));
        kv *= rsqrt(kk + p.eps);
        float a_in = alpha[ulong(t) * ulong(p.n_v_heads) + ulong(hv)] + dt_b;
        float sp = (a_in > 20.0f) ? a_in : log(1.0f + exp(a_in));
        float decay = exp(sa * sp);
        float bv = 1.0f / (1.0f + exp(-beta[ulong(t) * ulong(p.n_v_heads) + ulong(hv)]));
        sr0 *= decay; sr1 *= decay; sr2 *= decay; sr3 *= decay;
        float km0 = simd_sum(dot(sr0, kv));
        float km1 = simd_sum(dot(sr1, kv));
        float km2 = simd_sum(dot(sr2, kv));
        float km3 = simd_sum(dot(sr3, kv));
        float4 v4 = (row0 + 3 < p.head_dim)
            ? *reinterpret_cast<const device float4*>(vh + row0)
            : float4(vh[row0], vh[r1], vh[r2], vh[r3]);
        sr0 = fma(kv, (v4.x - km0) * bv, sr0);
        sr1 = fma(kv, (v4.y - km1) * bv, sr1);
        sr2 = fma(kv, (v4.z - km2) * bv, sr2);
        sr3 = fma(kv, (v4.w - km3) * bv, sr3);
    }
    sp0[lane] = sr0;
    if (row0 + 1 < p.head_dim) sp1[lane] = sr1;
    if (row0 + 2 < p.head_dim) sp2[lane] = sr2;
    if (row0 + 3 < p.head_dim) sp3[lane] = sr3;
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
