struct MoeRouterParams {
    int n_expert;
    int k_dim;
    int n_used;
    int B;
    int has_bias;
    int has_scales;
    float route_scale;
};

inline void simd_topk_route_128(
    const device float* lr,
    const device float* bias,
    int n_expert,
    int n_used,
    int has_bias,
    float route_scale,
    uint lane,
    thread int* out_e,
    thread float* out_w
) {
    float pr[4];
    float sel[4];
    for (int k = 0; k < 4; ++k) {
        int e = int(lane) + k * 32;
        if (e < n_expert) {
            float v = 1.0f / (1.0f + exp(-lr[e]));
            pr[k] = v;
            sel[k] = has_bias ? (v + bias[e]) : v;
        } else {
            pr[k] = 0.0f;
            sel[k] = -1e30f;
        }
    }
    float wsum = 0.0f;
    for (int t = 0; t < n_used; ++t) {
        float lv = sel[0];
        int li = int(lane);
        for (int k = 1; k < 4; ++k) {
            int e = int(lane) + k * 32;
            if (sel[k] > lv) { lv = sel[k]; li = e; }
        }
        float gmax = simd_max(lv);
        int win_e = simd_min((lv == gmax) ? li : 999999);
        float wp = 0.0f;
        for (int k = 0; k < 4; ++k) {
            int e = int(lane) + k * 32;
            if (e == win_e) {
                wp = pr[k];
                sel[k] = -1e30f;
            }
        }
        float gw = simd_sum(wp);
        out_e[t] = win_e;
        out_w[t] = gw;
        wsum += gw;
    }
    float inv = route_scale / (wsum + 1e-20f);
    for (int t = 0; t < n_used; ++t) out_w[t] *= inv;
}

kernel void mtl_moe_router_fused(
    const device float* w_router [[buffer(0)]],
    const device float* x [[buffer(1)]],
    const device float* bias [[buffer(2)]],
    device float* wtop [[buffer(3)]],
    device int* itop [[buffer(4)]],
    constant MoeRouterParams& p [[buffer(5)]],
    uint tid [[thread_index_in_threadgroup]],
    uint tg_sz [[threads_per_threadgroup]]
) {
    threadgroup float probs[256];
    threadgroup float sel[256];
    uint wid = tid >> 5;
    uint lane = tid & 31u;
    uint nw = tg_sz >> 5;
    for (int e = int(wid); e < p.n_expert; e += int(nw)) {
        const device float* wr = w_router + ulong(e) * ulong(p.k_dim);
        float acc = 0.0f;
        for (int j = int(lane); j < p.k_dim; j += 32) acc = fma(wr[j], x[j], acc);
        acc = simd_sum(acc);
        if (lane == 0) {
            float pr = 1.0f / (1.0f + exp(-acc));
            probs[e] = pr;
            sel[e] = p.has_bias ? (pr + bias[e]) : pr;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0) {
        float wsum = 0.0f;
        for (int t = 0; t < p.n_used; ++t) {
            float best = -1e30f;
            int bi = 0;
            for (int i = 0; i < p.n_expert; ++i) {
                if (sel[i] > best) { best = sel[i]; bi = i; }
            }
            sel[bi] = -1e30f;
            itop[t] = bi;
            wtop[t] = probs[bi];
            wsum += probs[bi];
        }
        float inv = p.route_scale / (wsum + 1e-20f);
        for (int t = 0; t < p.n_used; ++t) wtop[t] *= inv;
    }
}

kernel void mtl_moe_router_batch(
    const device float* logits [[buffer(0)]],
    const device float* bias [[buffer(1)]],
    device float* wtop [[buffer(2)]],
    device int* itop [[buffer(3)]],
    constant MoeRouterParams& p [[buffer(4)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_threadgroup]]
) {
    int bt = int(tgid);
    if (bt >= p.B) return;
    const device float* lr = logits + ulong(bt) * ulong(p.n_expert);
    int oe[16];
    float ow[16];
    simd_topk_route_128(lr, bias, p.n_expert, p.n_used, p.has_bias, p.route_scale, lane, oe, ow);
    if (lane == 0) {
        device int* it = itop + ulong(bt) * ulong(p.n_used);
        device float* wt = wtop + ulong(bt) * ulong(p.n_used);
        for (int t = 0; t < p.n_used; ++t) {
            it[t] = oe[t];
            wt[t] = ow[t];
        }
    }
}

struct B1RouterQ8Params {
    int n_expert;
    int n_used;
    int has_bias;
    int k;
    float route_scale;
};

kernel void mtl_b1_router_and_q8(
    const device float* logits [[buffer(0)]],
    const device float* bias [[buffer(1)]],
    device float* wtop [[buffer(2)]],
    device int* itop [[buffer(3)]],
    const device float* x_in [[buffer(4)]],
    device q8_1_blk* xq_out [[buffer(5)]],
    constant B1RouterQ8Params& p [[buffer(6)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_threadgroup]]
) {
    if (tgid == 0u) {
        int oe[16];
        float ow[16];
        simd_topk_route_128(logits, bias, p.n_expert, p.n_used, p.has_bias, p.route_scale, lane, oe, ow);
        if (lane == 0u) {
            for (int t = 0; t < p.n_used; ++t) {
                itop[t] = oe[t];
                wtop[t] = ow[t];
            }
        }
        return;
    }
    int blk = int(tgid) - 1;
    int idx = blk * 32 + int(lane);
    float v = (idx < p.k) ? x_in[idx] : 0.0f;
    float amax = simd_max(fabs(v));
    float d = amax / 127.0f;
    float id = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
    int qi = clamp(int(rint(v * id)), -127, 127);
    float s = simd_sum(v);
    device char* dst_q = reinterpret_cast<device char*>(xq_out[blk].q);
    dst_q[lane] = char(qi);
    if (lane == 0u) {
        xq_out[blk].d = d;
        xq_out[blk].s = s;
    }
}

kernel void mtl_moe_build_groups(
    const device int* itop [[buffer(0)]],
    const device float* wtop [[buffer(1)]],
    const device float* scales [[buffer(2)]],
    device int* exp_counts [[buffer(3)]],
    device int* exp_offsets [[buffer(4)]],
    device int* tok_sorted [[buffer(5)]],
    device int* slot_sorted [[buffer(6)]],
    device float* wt_sorted [[buffer(7)]],
    constant MoeRouterParams& p [[buffer(8)]],
    uint tid [[thread_index_in_threadgroup]]
) {
    threadgroup atomic_uint sm_cnt[128];
    threadgroup atomic_uint sm_cur[128];
    threadgroup int sm_off[128];
    if (tid < 128) {
        atomic_store_explicit(&sm_cnt[tid], 0u, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    int total = p.B * p.n_used;
    for (int i = int(tid); i < total; i += 128) {
        int e = itop[i];
        if (e >= 0 && e < 128) {
            atomic_fetch_add_explicit(&sm_cnt[e], 1u, memory_order_relaxed);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid == 0) {
        int off = 0;
        int n_act = 0;
        for (int e = 0; e < 128; ++e) {
            int c = int(atomic_load_explicit(&sm_cnt[e], memory_order_relaxed));
            exp_counts[e] = c;
            exp_offsets[e] = off;
            sm_off[e] = off;
            atomic_store_explicit(&sm_cur[e], uint(off), memory_order_relaxed);
            off += c;
            if (c > 0) {
                exp_counts[128 + n_act] = e;
                n_act += 1;
            }
        }
        for (int i = n_act; i < 128; ++i) exp_counts[128 + i] = -1;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (int i = int(tid); i < total; i += 128) {
        int bt = i / p.n_used;
        int sl = i % p.n_used;
        int e = itop[i];
        uint dst = atomic_fetch_add_explicit(&sm_cur[e], 1u, memory_order_relaxed);
        tok_sorted[dst] = bt;
        slot_sorted[dst] = sl;
        float sc = p.has_scales ? scales[e] : 1.0f;
        wt_sorted[dst] = wtop[i] * sc;
    }
}

kernel void mtl_moe_router_and_groups(
    const device float* logits [[buffer(0)]],
    const device float* bias [[buffer(1)]],
    const device float* scales [[buffer(2)]],
    device int* exp_counts [[buffer(3)]],
    device int* exp_offsets [[buffer(4)]],
    device int* tok_sorted [[buffer(5)]],
    device int* slot_sorted [[buffer(6)]],
    device float* wt_sorted [[buffer(7)]],
    constant MoeRouterParams& p [[buffer(8)]],
    uint tid [[thread_index_in_threadgroup]],
    uint tg_sz [[threads_per_threadgroup]]
) {
    threadgroup int sm_e[1024];
    threadgroup float sm_w[1024];
    threadgroup atomic_uint sm_cnt[128];
    threadgroup atomic_uint sm_cur[128];
    threadgroup int sm_wc[4];
    threadgroup int sm_wa[4];
    if (tid < 128u) {
        atomic_store_explicit(&sm_cnt[tid], 0u, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint wid = tid >> 5;
    uint lane = tid & 31u;
    int nw = int(tg_sz >> 5);
    int ns = p.k_dim;
    for (int bt = int(wid); bt < p.B; bt += nw) {
        int oe[8];
        float ow[8];
        if (ns > 0) {
            float pr[4];
            float sel[4];
            ulong stride = ulong(p.B) * 128ul;
            ulong bt_off = ulong(bt) * 128ul;
            for (int k = 0; k < 4; ++k) {
                int e = int(lane) + k * 32;
                float s = 0.0f;
                for (int sp = 0; sp < ns; ++sp) s += logits[ulong(sp) * stride + bt_off + ulong(e)];
                float v = 1.0f / (1.0f + exp(-s));
                pr[k] = v;
                sel[k] = p.has_bias ? (v + bias[e]) : v;
            }
            float wsum = 0.0f;
            for (int t = 0; t < 8; ++t) {
                float lv = sel[0];
                int li = int(lane);
                for (int k = 1; k < 4; ++k) {
                    int e = int(lane) + k * 32;
                    if (sel[k] > lv) { lv = sel[k]; li = e; }
                }
                float gmax = simd_max(lv);
                int win_e = simd_min((lv == gmax) ? li : 999999);
                float wp = 0.0f;
                for (int k = 0; k < 4; ++k) {
                    int e = int(lane) + k * 32;
                    if (e == win_e) {
                        wp = pr[k];
                        sel[k] = -1e30f;
                    }
                }
                float gw = simd_sum(wp);
                oe[t] = win_e;
                ow[t] = gw;
                wsum += gw;
            }
            float inv = p.route_scale / (wsum + 1e-20f);
            for (int t = 0; t < 8; ++t) ow[t] *= inv;
        } else {
            const device float* lr = logits + ulong(bt) * 128ul;
            simd_topk_route_128(lr, bias, 128, 8, p.has_bias, p.route_scale, lane, oe, ow);
        }
        if (lane < 8u) {
            int e = oe[lane];
            sm_e[bt * 8 + int(lane)] = e;
            sm_w[bt * 8 + int(lane)] = ow[lane];
            atomic_fetch_add_explicit(&sm_cnt[e], 1u, memory_order_relaxed);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    int my_c = 0;
    int my_act = 0;
    int my_c_exc = 0;
    int my_a_exc = 0;
    if (tid < 128u) {
        my_c = int(atomic_load_explicit(&sm_cnt[tid], memory_order_relaxed));
        my_act = (my_c > 0) ? 1 : 0;
        my_c_exc = simd_prefix_exclusive_sum(my_c);
        my_a_exc = simd_prefix_exclusive_sum(my_act);
        if (lane == 31u) {
            sm_wc[wid] = my_c_exc + my_c;
            sm_wa[wid] = my_a_exc + my_act;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid < 128u) {
        int c_base = 0;
        int a_base = 0;
        for (uint w = 0u; w < wid; ++w) {
            c_base += sm_wc[w];
            a_base += sm_wa[w];
        }
        int off = c_base + my_c_exc;
        exp_counts[tid] = my_c;
        exp_offsets[tid] = off;
        atomic_store_explicit(&sm_cur[tid], uint(off), memory_order_relaxed);
        if (my_c > 0) {
            exp_counts[128 + a_base + my_a_exc] = int(tid);
        }
    } else if (tid < 256u) {
        int n_act = sm_wa[0] + sm_wa[1] + sm_wa[2] + sm_wa[3];
        int idx = int(tid) - 128;
        if (idx >= n_act) {
            exp_counts[128 + idx] = -1;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    int total = p.B * 8;
    for (int i = int(tid); i < total; i += int(tg_sz)) {
        int bt = i >> 3;
        int sl = i & 7;
        int e = sm_e[i];
        uint dst = atomic_fetch_add_explicit(&sm_cur[e], 1u, memory_order_relaxed);
        tok_sorted[dst] = bt;
        slot_sorted[dst] = sl;
        float sc = p.has_scales ? scales[e] : 1.0f;
        wt_sorted[dst] = sm_w[i] * sc;
    }
}

struct MoeGuParams {
    int n_ff;
    int k;
    int n_used;
    int B;
    int has_scales;
    int to_q8;
    int fmt;
    float beta;
    float lb;
};

kernel void mtl_moe_gu_b1(
    const device uchar* W [[buffer(0)]],
    const device float* scales [[buffer(1)]],
    const device uchar* x_in [[buffer(2)]],
    const device int* itop [[buffer(3)]],
    device uchar* out_buf [[buffer(4)]],
    constant MoeGuParams& p [[buffer(5)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    int slot = int(tgid.y);
    if (slot >= p.n_used) return;
    int exp_id = itop[slot];
    int grp = int(tid >> 3);
    uint lane8 = tid & 7u;
    int row_base = int(tgid.x) * 32;
    int row = row_base + grp;
    int nblk_k = p.k >> 5;
    float sc = p.has_scales ? scales[exp_id] : 1.0f;

    threadgroup float sm_act[32];
    threadgroup short4 sm_x[72 * 8];
    threadgroup float sm_d[72];
    threadgroup int sm_s[72];

    if (p.fmt == 0 && nblk_k <= 72) {
        const device q8_1_blk* xq = reinterpret_cast<const device q8_1_blk*>(x_in);
        for (int b = int(tid); b < nblk_k; b += 256) {
            q8_1_blk xb = xq[b];
            sm_d[b] = xb.d;
            sm_s[b] = -8 * xb.s;
            for (int j = 0; j < 8; ++j) sm_x[b * 8 + j] = short4(xb.q[j]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    float ag = 0.0f, au = 0.0f;
    if (row < p.n_ff) {
        if (p.fmt == 0) {
            ulong rbytes = q4_soa_row_bytes(nblk_k);
            ulong exp_bytes = ulong(2 * p.n_ff) * rbytes;
            const device uchar* base = W + ulong(exp_id) * exp_bytes;
            const device uchar* wg = base + ulong(row) * rbytes;
            const device uchar* wu = base + ulong(p.n_ff + row) * rbytes;
            const device uint4* qg = reinterpret_cast<const device uint4*>(wg);
            const device half* dg = reinterpret_cast<const device half*>(wg + ulong(nblk_k) * 16ul);
            const device uint4* qu = reinterpret_cast<const device uint4*>(wu);
            const device half* du = reinterpret_cast<const device half*>(wu + ulong(nblk_k) * 16ul);
            if (nblk_k <= 72) {
                for (int b = int(lane8); b < nblk_k; b += 8) {
                    const threadgroup short4* sx = sm_x + b * 8;
                    float xd = sm_d[b];
                    int xs = sm_s[b];
                    ag += dot_q4_smx_blk(qg[b], float(dg[b]), sx, xd, xs);
                    au += dot_q4_smx_blk(qu[b], float(du[b]), sx, xd, xs);
                }
            } else {
                const device q8_1_blk* xq = reinterpret_cast<const device q8_1_blk*>(x_in);
                for (int b = int(lane8); b < nblk_k; b += 8) {
                    q8_1_blk xb = xq[b];
                    ag += dot_q4_soa_q8_1_blk(qg[b], float(dg[b]), xb);
                    au += dot_q4_soa_q8_1_blk(qu[b], float(du[b]), xb);
                }
            }
        } else if (p.fmt == 1) {
            int nblk = p.k >> 6;
            ulong rbytes = ulong(nblk) * 36ul;
            ulong exp_bytes = ulong(2 * p.n_ff) * rbytes;
            const device uchar* base = W + ulong(exp_id) * exp_bytes;
            const device uchar* wg = base + ulong(row) * rbytes;
            const device uchar* wu = base + ulong(p.n_ff + row) * rbytes;
            const device q8_1_blk* xq = reinterpret_cast<const device q8_1_blk*>(x_in);
            for (int b = int(lane8); b < nblk; b += 8) {
                const device q8_1_blk* xq2 = xq + (b << 1);
                ag += dot_nvfp4_q8_1_blk(wg + ulong(b) * 36ul, xq2);
                au += dot_nvfp4_q8_1_blk(wu + ulong(b) * 36ul, xq2);
            }
        } else if (p.fmt == 2) {
            int nblk = p.k >> 6;
            ulong rbytes = ulong(nblk) * 36ul;
            ulong exp_bytes = ulong(2 * p.n_ff) * rbytes;
            const device uchar* base = W + ulong(exp_id) * exp_bytes;
            const device uchar* wg = base + ulong(row) * rbytes;
            const device uchar* wu = base + ulong(p.n_ff + row) * rbytes;
            const device float* xf = reinterpret_cast<const device float*>(x_in);
            for (int b = int(lane8); b < nblk; b += 8) {
                ag += dot_nvfp4_f32_blk(wg + ulong(b) * 36ul, xf + (b << 6));
                au += dot_nvfp4_f32_blk(wu + ulong(b) * 36ul, xf + (b << 6));
            }
        } else {
            ulong rbytes = ulong(nblk_k) * 34ul;
            ulong exp_bytes = ulong(2 * p.n_ff) * rbytes;
            const device uchar* base = W + ulong(exp_id) * exp_bytes;
            const device uchar* wg = base + ulong(row) * rbytes;
            const device uchar* wu = base + ulong(p.n_ff + row) * rbytes;
            const device float* xf = reinterpret_cast<const device float*>(x_in);
            for (int b = int(lane8); b < nblk_k; b += 8) {
                ag += dot_q8_0_f32_blk(wg + ulong(b) * 34ul, xf + (b << 5));
                au += dot_q8_0_f32_blk(wu + ulong(b) * 34ul, xf + (b << 5));
            }
        }
        float g = warp_sum8(ag) * sc;
        float u = warp_sum8(au) * sc;
        if (lane8 == 0) {
            float sg = 1.0f / (1.0f + exp(-g));
            float act = p.beta * tanh(g / p.beta) * sg;
            float up = (p.lb > 0.0f) ? (p.lb * tanh(u / p.lb)) : u;
            float val = act * up;
            if (p.to_q8) sm_act[grp] = val;
            else reinterpret_cast<device float*>(out_buf)[ulong(slot) * ulong(p.n_ff) + ulong(row)] = val;
        }
    }
    if (p.to_q8) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid < 32) {
            int nblk_ff = p.n_ff >> 5;
            device q8_1_blk* dst = reinterpret_cast<device q8_1_blk*>(out_buf) + ulong(slot) * ulong(nblk_ff) + ulong(tgid.x);
            store_q8_1_from_simd(sm_act[tid], tid, dst);
        }
    }
}

inline float moe_situ(float g, float u, float beta, float lb) {
    float sg = 1.0f / (1.0f + exp(-g));
    float act = beta * tanh(g / beta) * sg;
    float up = (lb > 0.0f) ? (lb * tanh(u / lb)) : u;
    return act * up;
}

kernel void mtl_moe_gu_grouped(
    const device uchar* W [[buffer(0)]],
    const device float* scales [[buffer(1)]],
    const device q8_1_blk* xq [[buffer(2)]],
    const device int* exp_counts [[buffer(3)]],
    const device int* exp_offsets [[buffer(4)]],
    const device int* tok_sorted [[buffer(5)]],
    const device int* slot_sorted [[buffer(6)]],
    device uchar* out_buf [[buffer(7)]],
    constant MoeGuParams& p [[buffer(8)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    int exp_id = exp_counts[128 + int(tgid.y)];
    if (exp_id < 0) return;
    int cnt = exp_counts[exp_id];
    int z_id = int(tgid.z);
    if (cnt == 0 || z_id * 8 >= cnt) return;
    int off0 = exp_offsets[exp_id];

    int row_base = int(tgid.x) * 32;
    int nblk_k = p.k >> 5;
    int nblk_ff = p.n_ff >> 5;
    float sc = p.has_scales ? scales[exp_id] : 1.0f;

    threadgroup int sm_tids[8];
    threadgroup int sm_sids[8];
    threadgroup half smA[8][72];
    threadgroup half smBg[32][72];
    threadgroup half smBu[32][72];
    int t0 = z_id * 8;
    int nt = min(8, cnt - t0);
    if (int(tid) < nt) {
        sm_tids[tid] = tok_sorted[off0 + t0 + int(tid)];
        sm_sids[tid] = slot_sorted[off0 + t0 + int(tid)];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (p.fmt == 0 && nt <= 2 && nblk_k <= 72) {
        threadgroup short4* sm_x0 = reinterpret_cast<threadgroup short4*>(&smBg[0][0]);
        threadgroup short4* sm_x1 = reinterpret_cast<threadgroup short4*>(&smBu[0][0]);
        threadgroup float* sm_d0 = reinterpret_cast<threadgroup float*>(&smA[0][0]);
        threadgroup int* sm_s0 = reinterpret_cast<threadgroup int*>(&smA[2][0]);
        threadgroup float* sm_d1 = reinterpret_cast<threadgroup float*>(&smA[4][0]);
        threadgroup int* sm_s1 = reinterpret_cast<threadgroup int*>(&smA[6][0]);
        const device q8_1_blk* x0 = xq + ulong(sm_tids[0]) * ulong(nblk_k);
        for (int b = int(tid); b < nblk_k; b += 128) {
            q8_1_blk xb = x0[b];
            sm_d0[b] = xb.d;
            sm_s0[b] = -8 * xb.s;
            for (int j = 0; j < 8; ++j) sm_x0[b * 8 + j] = short4(xb.q[j]);
        }
        if (nt == 2) {
            const device q8_1_blk* x1 = xq + ulong(sm_tids[1]) * ulong(nblk_k);
            for (int b = int(tid); b < nblk_k; b += 128) {
                q8_1_blk xb = x1[b];
                sm_d1[b] = xb.d;
                sm_s1[b] = -8 * xb.s;
                for (int j = 0; j < 8; ++j) sm_x1[b * 8 + j] = short4(xb.q[j]);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        int grp = int(tid >> 3);
        uint lane8 = tid & 7u;
        int r0 = row_base + grp * 2;
        int r1 = r0 + 1;
        float out_v00 = 0, out_v01 = 0, out_v10 = 0, out_v11 = 0;
        if (r0 < p.n_ff) {
            int r1c = min(r1, p.n_ff - 1);
            ulong rbytes = q4_soa_row_bytes(nblk_k);
            ulong exp_bytes = ulong(2 * p.n_ff) * rbytes;
            const device uchar* base = W + ulong(exp_id) * exp_bytes;
            const device uint4* qg0 = reinterpret_cast<const device uint4*>(base + ulong(r0) * rbytes);
            const device half* dg0 = reinterpret_cast<const device half*>(base + ulong(r0) * rbytes + ulong(nblk_k) * 16ul);
            const device uint4* qu0 = reinterpret_cast<const device uint4*>(base + ulong(p.n_ff + r0) * rbytes);
            const device half* du0 = reinterpret_cast<const device half*>(base + ulong(p.n_ff + r0) * rbytes + ulong(nblk_k) * 16ul);
            const device uint4* qg1 = reinterpret_cast<const device uint4*>(base + ulong(r1c) * rbytes);
            const device half* dg1 = reinterpret_cast<const device half*>(base + ulong(r1c) * rbytes + ulong(nblk_k) * 16ul);
            const device uint4* qu1 = reinterpret_cast<const device uint4*>(base + ulong(p.n_ff + r1c) * rbytes);
            const device half* du1 = reinterpret_cast<const device half*>(base + ulong(p.n_ff + r1c) * rbytes + ulong(nblk_k) * 16ul);
            if (nt == 1) {
                float ag0 = 0, au0 = 0, ag1 = 0, au1 = 0;
                int b = int(lane8);
                if (b < nblk_k) {
                    uint4 v_qg0 = qg0[b], v_qu0 = qu0[b], v_qg1 = qg1[b], v_qu1 = qu1[b];
                    float v_dg0 = float(dg0[b]), v_du0 = float(du0[b]), v_dg1 = float(dg1[b]), v_du1 = float(du1[b]);
                    for (; b < nblk_k; b += 8) {
                        uint4 n_qg0, n_qu0, n_qg1, n_qu1;
                        float n_dg0 = 0, n_du0 = 0, n_dg1 = 0, n_du1 = 0;
                        if (b + 8 < nblk_k) {
                            n_qg0 = qg0[b + 8]; n_qu0 = qu0[b + 8]; n_qg1 = qg1[b + 8]; n_qu1 = qu1[b + 8];
                            n_dg0 = float(dg0[b + 8]); n_du0 = float(du0[b + 8]); n_dg1 = float(dg1[b + 8]); n_du1 = float(du1[b + 8]);
                        }
                        const threadgroup short4* sx = sm_x0 + b * 8;
                        float xd = sm_d0[b];
                        int xs = sm_s0[b];
                        ag0 += dot_q4_smx_blk(v_qg0, v_dg0, sx, xd, xs);
                        au0 += dot_q4_smx_blk(v_qu0, v_du0, sx, xd, xs);
                        ag1 += dot_q4_smx_blk(v_qg1, v_dg1, sx, xd, xs);
                        au1 += dot_q4_smx_blk(v_qu1, v_du1, sx, xd, xs);
                        v_qg0 = n_qg0; v_qu0 = n_qu0; v_qg1 = n_qg1; v_qu1 = n_qu1;
                        v_dg0 = n_dg0; v_du0 = n_du0; v_dg1 = n_dg1; v_du1 = n_du1;
                    }
                }
                float g0 = warp_sum8(ag0) * sc, u0 = warp_sum8(au0) * sc;
                float g1 = warp_sum8(ag1) * sc, u1 = warp_sum8(au1) * sc;
                if (lane8 == 0) {
                    out_v00 = moe_situ(g0, u0, p.beta, p.lb);
                    out_v01 = moe_situ(g1, u1, p.beta, p.lb);
                }
            } else {
                float ag00 = 0, au00 = 0, ag01 = 0, au01 = 0;
                float ag10 = 0, au10 = 0, ag11 = 0, au11 = 0;
                int b = int(lane8);
                if (b < nblk_k) {
                    uint4 v_qg0 = qg0[b], v_qu0 = qu0[b], v_qg1 = qg1[b], v_qu1 = qu1[b];
                    float v_dg0 = float(dg0[b]), v_du0 = float(du0[b]), v_dg1 = float(dg1[b]), v_du1 = float(du1[b]);
                    for (; b < nblk_k; b += 8) {
                        uint4 n_qg0, n_qu0, n_qg1, n_qu1;
                        float n_dg0 = 0, n_du0 = 0, n_dg1 = 0, n_du1 = 0;
                        if (b + 8 < nblk_k) {
                            n_qg0 = qg0[b + 8]; n_qu0 = qu0[b + 8]; n_qg1 = qg1[b + 8]; n_qu1 = qu1[b + 8];
                            n_dg0 = float(dg0[b + 8]); n_du0 = float(du0[b + 8]); n_dg1 = float(dg1[b + 8]); n_du1 = float(du1[b + 8]);
                        }
                        const threadgroup short4* sx0 = sm_x0 + b * 8;
                        const threadgroup short4* sx1 = sm_x1 + b * 8;
                        float xd0 = sm_d0[b], xd1 = sm_d1[b];
                        int xs0 = sm_s0[b], xs1 = sm_s1[b];
                        ag00 += dot_q4_smx_blk(v_qg0, v_dg0, sx0, xd0, xs0);
                        au00 += dot_q4_smx_blk(v_qu0, v_du0, sx0, xd0, xs0);
                        ag01 += dot_q4_smx_blk(v_qg1, v_dg1, sx0, xd0, xs0);
                        au01 += dot_q4_smx_blk(v_qu1, v_du1, sx0, xd0, xs0);
                        ag10 += dot_q4_smx_blk(v_qg0, v_dg0, sx1, xd1, xs1);
                        au10 += dot_q4_smx_blk(v_qu0, v_du0, sx1, xd1, xs1);
                        ag11 += dot_q4_smx_blk(v_qg1, v_dg1, sx1, xd1, xs1);
                        au11 += dot_q4_smx_blk(v_qu1, v_du1, sx1, xd1, xs1);
                        v_qg0 = n_qg0; v_qu0 = n_qu0; v_qg1 = n_qg1; v_qu1 = n_qu1;
                        v_dg0 = n_dg0; v_du0 = n_du0; v_dg1 = n_dg1; v_du1 = n_du1;
                    }
                }
                float g00 = warp_sum8(ag00) * sc, u00 = warp_sum8(au00) * sc;
                float g01 = warp_sum8(ag01) * sc, u01 = warp_sum8(au01) * sc;
                float g10 = warp_sum8(ag10) * sc, u10 = warp_sum8(au10) * sc;
                float g11 = warp_sum8(ag11) * sc, u11 = warp_sum8(au11) * sc;
                if (lane8 == 0) {
                    out_v00 = moe_situ(g00, u00, p.beta, p.lb);
                    out_v01 = moe_situ(g01, u01, p.beta, p.lb);
                    out_v10 = moe_situ(g10, u10, p.beta, p.lb);
                    out_v11 = moe_situ(g11, u11, p.beta, p.lb);
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        threadgroup float* sm_out = reinterpret_cast<threadgroup float*>(&smA[0][0]);
        if (lane8 == 0 && r0 < p.n_ff) {
            if (p.to_q8) {
                sm_out[grp * 2 + 0] = out_v00;
                sm_out[grp * 2 + 1] = out_v01;
                if (nt == 2) {
                    sm_out[32 + grp * 2 + 0] = out_v10;
                    sm_out[32 + grp * 2 + 1] = out_v11;
                }
            } else {
                device float* dst0 = reinterpret_cast<device float*>(out_buf) + (ulong(sm_tids[0]) * ulong(p.n_used) + ulong(sm_sids[0])) * ulong(p.n_ff);
                dst0[r0] = out_v00;
                if (r1 < p.n_ff) dst0[r1] = out_v01;
                if (nt == 2) {
                    device float* dst1 = reinterpret_cast<device float*>(out_buf) + (ulong(sm_tids[1]) * ulong(p.n_used) + ulong(sm_sids[1])) * ulong(p.n_ff);
                    dst1[r0] = out_v10;
                    if (r1 < p.n_ff) dst1[r1] = out_v11;
                }
            }
        }
        if (p.to_q8) {
            threadgroup_barrier(mem_flags::mem_threadgroup);
            int wid = int(tid >> 5);
            uint lane = tid & 31u;
            if (wid < nt) {
                device q8_1_blk* dst = reinterpret_cast<device q8_1_blk*>(out_buf)
                    + (ulong(sm_tids[wid]) * ulong(p.n_used) + ulong(sm_sids[wid])) * ulong(nblk_ff) + ulong(tgid.x);
                store_q8_1_from_simd(sm_out[wid * 32 + int(lane)], lane, dst);
            }
        }
        return;
    }

    if (p.fmt == 0) {
        ulong rbytes = q4_soa_row_bytes(nblk_k);
        ulong exp_bytes = ulong(2 * p.n_ff) * rbytes;
        const device uchar* base = W + ulong(exp_id) * exp_bytes;
        uint sg = tid >> 5;
        uint sg_n = sg * 8;
        simdgroup_float8x8 cg(0.0f), cu(0.0f);

        for (int b0k = 0; b0k < nblk_k; b0k += 2) {
            if (tid < 16) {
                int gm = int(tid >> 1);
                int bk = int(tid & 1u);
                int b = b0k + bk;
                threadgroup half4* da = reinterpret_cast<threadgroup half4*>(&smA[gm][bk * 32]);
                if (gm < nt && b < nblk_k) {
                    q8_1_blk xb = xq[ulong(sm_tids[gm]) * ulong(nblk_k) + ulong(b)];
                    half hd = half(xb.d);
                    for (int j = 0; j < 8; ++j) da[j] = half4(xb.q[j]) * hd;
                } else {
                    for (int j = 0; j < 8; ++j) da[j] = half4(0.0h);
                }
            }
            if (tid < 64) {
                int r = int(tid >> 1);
                int bk = int(tid & 1u);
                int b = b0k + bk;
                int gn = row_base + r;
                threadgroup half4* dst = reinterpret_cast<threadgroup half4*>(&smBg[r][bk * 32]);
                if (gn < p.n_ff && b < nblk_k) {
                    q4_dequant_to_half4(base + ulong(gn) * rbytes, nblk_k, b, dst);
                } else {
                    for (int j = 0; j < 8; ++j) dst[j] = half4(0.0h);
                }
            } else {
                int i64 = int(tid - 64);
                int r = i64 >> 1;
                int bk = i64 & 1;
                int b = b0k + bk;
                int gn = row_base + r;
                threadgroup half4* dst = reinterpret_cast<threadgroup half4*>(&smBu[r][bk * 32]);
                if (gn < p.n_ff && b < nblk_k) {
                    q4_dequant_to_half4(base + ulong(p.n_ff + gn) * rbytes, nblk_k, b, dst);
                } else {
                    for (int j = 0; j < 8; ++j) dst[j] = half4(0.0h);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            for (int kk = 0; kk < 64; kk += 8) {
                simdgroup_half8x8 a, bg, bu;
                simdgroup_load(a, &smA[0][kk], 72);
                simdgroup_load(bg, &smBg[sg_n][kk], 72, ulong2(0), true);
                simdgroup_load(bu, &smBu[sg_n][kk], 72, ulong2(0), true);
                simdgroup_multiply_accumulate(cg, a, bg, cg);
                simdgroup_multiply_accumulate(cu, a, bu, cu);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        threadgroup float* smCg = reinterpret_cast<threadgroup float*>(&smBg[0][0]);
        threadgroup float* smCu = reinterpret_cast<threadgroup float*>(&smBu[0][0]);
        simdgroup_store(cg, smCg + sg_n, 32);
        simdgroup_store(cu, smCu + sg_n, 32);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        int wid = int(tid >> 5);
        uint lane = tid & 31u;
        for (int m = wid; m < nt; m += 4) {
            float val = moe_situ(smCg[m * 32 + int(lane)] * sc, smCu[m * 32 + int(lane)] * sc, p.beta, p.lb);
            if (p.to_q8) {
                device q8_1_blk* dst = reinterpret_cast<device q8_1_blk*>(out_buf)
                    + (ulong(sm_tids[m]) * ulong(p.n_used) + ulong(sm_sids[m])) * ulong(nblk_ff) + ulong(tgid.x);
                store_q8_1_from_simd(val, lane, dst);
            } else if (row_base + int(lane) < p.n_ff) {
                reinterpret_cast<device float*>(out_buf)[(ulong(sm_tids[m]) * ulong(p.n_used) + ulong(sm_sids[m])) * ulong(p.n_ff) + ulong(row_base + int(lane))] = val;
            }
        }
        return;
    }

    int grp = int(tid >> 3);
    uint lane8 = tid & 7u;
    int nblk_nv = p.k >> 6;
    ulong rbytes = ulong(nblk_nv) * 36ul;
    ulong exp_bytes = ulong(2 * p.n_ff) * rbytes;
    const device uchar* base = W + ulong(exp_id) * exp_bytes;
    threadgroup float sm_act[8][32];
    for (int sub = 0; sub < 2; ++sub) {
        int r = row_base + grp * 2 + sub;
        if (r >= p.n_ff) break;
        const device uchar* wg = base + ulong(r) * rbytes;
        const device uchar* wu = base + ulong(p.n_ff + r) * rbytes;
        float ag[8] = {0,0,0,0,0,0,0,0};
        float au[8] = {0,0,0,0,0,0,0,0};
        for (int b = int(lane8); b < nblk_nv; b += 8) {
            const device uchar* pg = wg + ulong(b) * 36ul;
            const device uchar* pu = wu + ulong(b) * 36ul;
            for (int m = 0; m < nt; ++m) {
                const device q8_1_blk* xq2 = xq + ulong(sm_tids[m]) * ulong(nblk_k) + ulong(b << 1);
                ag[m] += dot_nvfp4_q8_1_blk(pg, xq2);
                au[m] += dot_nvfp4_q8_1_blk(pu, xq2);
            }
        }
        for (int m = 0; m < nt; ++m) {
            float g = warp_sum8(ag[m]) * sc;
            float u = warp_sum8(au[m]) * sc;
            if (lane8 == 0) {
                float val = moe_situ(g, u, p.beta, p.lb);
                if (p.to_q8) sm_act[m][grp * 2 + sub] = val;
                else reinterpret_cast<device float*>(out_buf)[(ulong(sm_tids[m]) * ulong(p.n_used) + ulong(sm_sids[m])) * ulong(p.n_ff) + ulong(r)] = val;
            }
        }
    }
    if (p.to_q8) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        int wid = int(tid >> 5);
        uint lane = tid & 31u;
        for (int m = wid; m < nt; m += 4) {
            device q8_1_blk* dst = reinterpret_cast<device q8_1_blk*>(out_buf)
                + (ulong(sm_tids[m]) * ulong(p.n_used) + ulong(sm_sids[m])) * ulong(nblk_ff) + ulong(tgid.x);
            store_q8_1_from_simd(sm_act[m][lane], lane, dst);
        }
    }
}

struct MoeDnParams {
    int n_embd;
    int n_ff;
    int n_used;
    int B;
    int has_scales;
    int has_conv;
    int fmt;
    int use_slots;
};

kernel void mtl_moe_dn_b1(
    const device uchar* W [[buffer(0)]],
    const device float* scales [[buffer(1)]],
    const device uchar* act_in [[buffer(2)]],
    const device int* itop [[buffer(3)]],
    const device float* wtop [[buffer(4)]],
    const device float* conv_w [[buffer(5)]],
    device float* hist [[buffer(6)]],
    const device float* ffn_inp [[buffer(7)]],
    device float* out [[buffer(8)]],
    constant MoeDnParams& p [[buffer(9)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    int nblk = p.n_ff >> 5;
    if (p.fmt == 0 && nblk <= 36 && p.n_used <= 8) {
        threadgroup short4 sm_a[8 * 36 * 8];
        threadgroup float sm_ad[8 * 36];
        threadgroup int sm_as[8 * 36];
        threadgroup int sm_exp[8];
        threadgroup float sm_wt[8];
        if (int(tid) < p.n_used) {
            int eid = itop[tid];
            sm_exp[tid] = eid;
            sm_wt[tid] = wtop[tid] * (p.has_scales ? scales[eid] : 1.0f);
        }
        const device q8_1_blk* aq = reinterpret_cast<const device q8_1_blk*>(act_in);
        int tot_blk = p.n_used * nblk;
        for (int idx = int(tid); idx < tot_blk; idx += 128) {
            q8_1_blk ab = aq[idx];
            sm_ad[idx] = ab.d;
            sm_as[idx] = -8 * ab.s;
            for (int j = 0; j < 8; ++j) sm_a[idx * 8 + j] = short4(ab.q[j]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        int grp = int(tid >> 3);
        uint lane8 = tid & 7u;
        int r0 = int(tgid) * 32 + grp * 2;
        int r1 = r0 + 1;
        if (r0 >= p.n_embd) return;
        int r1c = min(r1, p.n_embd - 1);
        ulong rbytes = q4_soa_row_bytes(nblk);
        ulong exp_bytes = ulong(p.n_embd) * rbytes;
        float tot0 = 0.0f, tot1 = 0.0f;
        for (int s = 0; s < p.n_used; ++s) {
            int exp_id = sm_exp[s];
            float wt = sm_wt[s];
            const device uchar* ebase = W + ulong(exp_id) * exp_bytes;
            const device uint4* q0 = reinterpret_cast<const device uint4*>(ebase + ulong(r0) * rbytes);
            const device half* d0 = reinterpret_cast<const device half*>(ebase + ulong(r0) * rbytes + ulong(nblk) * 16ul);
            const device uint4* q1 = reinterpret_cast<const device uint4*>(ebase + ulong(r1c) * rbytes);
            const device half* d1 = reinterpret_cast<const device half*>(ebase + ulong(r1c) * rbytes + ulong(nblk) * 16ul);
            float a0 = 0.0f, a1 = 0.0f;
            int sb = s * nblk;
            for (int b = int(lane8); b < nblk; b += 8) {
                const threadgroup short4* sa = sm_a + (sb + b) * 8;
                float ad = sm_ad[sb + b];
                int as_v = sm_as[sb + b];
                a0 += dot_q4_smx_blk(q0[b], float(d0[b]), sa, ad, as_v);
                a1 += dot_q4_smx_blk(q1[b], float(d1[b]), sa, ad, as_v);
            }
            tot0 = fma(a0, wt, tot0);
            tot1 = fma(a1, wt, tot1);
        }
        float v0 = warp_sum8(tot0);
        float v1 = warp_sum8(tot1);
        if (lane8 == 0) {
            float sc = rsqrt(5.0f);
            for (int k = 0; k < 2; ++k) {
                int row = (k == 0) ? r0 : r1;
                if (row >= p.n_embd) break;
                float v = (k == 0) ? v0 : v1;
                if (p.has_conv) {
                    device float* hc = hist + ulong(row) * 3ul;
                    const device float* wc = conv_w + ulong(row) * 4ul;
                    float h0 = hc[0], h1 = hc[1], h2 = hc[2];
                    float co = (v + wc[0] * h0 + wc[1] * h1 + wc[2] * h2 + wc[3] * v) * sc;
                    hc[0] = h1; hc[1] = h2; hc[2] = v;
                    out[row] = ffn_inp[row] + co;
                } else {
                    out[row] = v;
                }
            }
        }
        return;
    }

    int grp = int(tid >> 3);
    uint lane8 = tid & 7u;
    int r0 = int(tgid) * 32 + grp * 2;
    for (int k = 0; k < 2; ++k) {
        int row = r0 + k;
        if (row >= p.n_embd) break;
        float total = 0.0f;
        if (p.fmt == 0) {
            ulong rbytes = q4_soa_row_bytes(nblk);
            ulong exp_bytes = ulong(p.n_embd) * rbytes;
            const device q8_1_blk* aq = reinterpret_cast<const device q8_1_blk*>(act_in);
            for (int s = 0; s < p.n_used; ++s) {
                int exp_id = itop[s];
                float wt = wtop[s] * (p.has_scales ? scales[exp_id] : 1.0f);
                const device uchar* wrow = W + ulong(exp_id) * exp_bytes + ulong(row) * rbytes;
                const device uint4* qrow = reinterpret_cast<const device uint4*>(wrow);
                const device half* drow = reinterpret_cast<const device half*>(wrow + ulong(nblk) * 16ul);
                const device q8_1_blk* as_p = aq + ulong(s) * ulong(nblk);
                float acc = 0.0f;
                for (int b = int(lane8); b < nblk; b += 8) {
                    q8_1_blk ab = as_p[b];
                    acc += dot_q4_soa_q8_1_blk(qrow[b], float(drow[b]), ab);
                }
                total = fma(acc, wt, total);
            }
        } else if (p.fmt == 1) {
            int nblk_nv = p.n_ff >> 6;
            ulong rbytes = ulong(nblk_nv) * 36ul;
            ulong exp_bytes = ulong(p.n_embd) * rbytes;
            const device q8_1_blk* aq = reinterpret_cast<const device q8_1_blk*>(act_in);
            for (int s = 0; s < p.n_used; ++s) {
                int exp_id = itop[s];
                float wt = wtop[s] * (p.has_scales ? scales[exp_id] : 1.0f);
                const device uchar* wrow = W + ulong(exp_id) * exp_bytes + ulong(row) * rbytes;
                const device q8_1_blk* as_p = aq + ulong(s) * ulong(nblk);
                float acc = 0.0f;
                for (int b = int(lane8); b < nblk_nv; b += 8) {
                    acc += dot_nvfp4_q8_1_blk(wrow + ulong(b) * 36ul, as_p + (b << 1));
                }
                total = fma(acc, wt, total);
            }
        } else if (p.fmt == 2) {
            int nblk_nv = p.n_ff >> 6;
            ulong rbytes = ulong(nblk_nv) * 36ul;
            ulong exp_bytes = ulong(p.n_embd) * rbytes;
            const device float* af = reinterpret_cast<const device float*>(act_in);
            for (int s = 0; s < p.n_used; ++s) {
                int exp_id = itop[s];
                float wt = wtop[s] * (p.has_scales ? scales[exp_id] : 1.0f);
                const device uchar* wrow = W + ulong(exp_id) * exp_bytes + ulong(row) * rbytes;
                const device float* as_p = af + ulong(s) * ulong(p.n_ff);
                float acc = 0.0f;
                for (int b = int(lane8); b < nblk_nv; b += 8) {
                    acc += dot_nvfp4_f32_blk(wrow + ulong(b) * 36ul, as_p + (b << 6));
                }
                total = fma(acc, wt, total);
            }
        } else {
            ulong rbytes = ulong(nblk) * 34ul;
            ulong exp_bytes = ulong(p.n_embd) * rbytes;
            const device float* af = reinterpret_cast<const device float*>(act_in);
            for (int s = 0; s < p.n_used; ++s) {
                int exp_id = itop[s];
                float wt = wtop[s] * (p.has_scales ? scales[exp_id] : 1.0f);
                const device uchar* wrow = W + ulong(exp_id) * exp_bytes + ulong(row) * rbytes;
                const device float* as_p = af + ulong(s) * ulong(p.n_ff);
                float acc = 0.0f;
                for (int b = int(lane8); b < nblk; b += 8) {
                    acc += dot_q8_0_f32_blk(wrow + ulong(b) * 34ul, as_p + (b << 5));
                }
                total = fma(acc, wt, total);
            }
        }
        float v = warp_sum8(total);
        if (lane8 == 0) {
            if (p.has_conv) {
                device float* hc = hist + ulong(row) * 3ul;
                const device float* wc = conv_w + ulong(row) * 4ul;
                float h0 = hc[0], h1 = hc[1], h2 = hc[2];
                float co = (v + wc[0] * h0 + wc[1] * h1 + wc[2] * h2 + wc[3] * v) * rsqrt(5.0f);
                hc[0] = h1; hc[1] = h2; hc[2] = v;
                out[row] = ffn_inp[row] + co;
            } else {
                out[row] = v;
            }
        }
    }
}

kernel void mtl_moe_dn_grouped(
    const device uchar* W [[buffer(0)]],
    const device q8_1_blk* act_q [[buffer(1)]],
    const device int* exp_counts [[buffer(2)]],
    const device int* exp_offsets [[buffer(3)]],
    const device int* tok_sorted [[buffer(4)]],
    const device int* slot_sorted [[buffer(5)]],
    const device float* wt_sorted [[buffer(6)]],
    device float* y_out [[buffer(7)]],
    constant MoeDnParams& p [[buffer(8)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    int exp_id = exp_counts[128 + int(tgid.y)];
    if (exp_id < 0) return;
    int cnt = exp_counts[exp_id];
    int z_id = int(tgid.z);
    if (cnt == 0 || z_id * 8 >= cnt) return;
    int off0 = exp_offsets[exp_id];

    int t0 = z_id * 8;
    int nt = min(8, cnt - t0);
    int nblk = p.n_ff >> 5;

    threadgroup int sm_tids[8];
    threadgroup int sm_sids[8];
    threadgroup float sm_wt[8];
    threadgroup half smA[8][72];
    threadgroup half smB[32][72];
    if (int(tid) < nt) {
        sm_tids[tid] = tok_sorted[off0 + t0 + int(tid)];
        sm_sids[tid] = slot_sorted[off0 + t0 + int(tid)];
        sm_wt[tid] = wt_sorted[off0 + t0 + int(tid)];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (p.fmt == 0 && nt <= 2 && nblk <= 36) {
        threadgroup short4* sm_a0 = reinterpret_cast<threadgroup short4*>(&smB[0][0]);
        threadgroup short4* sm_a1 = reinterpret_cast<threadgroup short4*>(&smB[16][0]);
        threadgroup float* sm_ad0 = reinterpret_cast<threadgroup float*>(&smA[0][0]);
        threadgroup int* sm_as0 = reinterpret_cast<threadgroup int*>(&smA[2][0]);
        threadgroup float* sm_ad1 = reinterpret_cast<threadgroup float*>(&smA[4][0]);
        threadgroup int* sm_as1 = reinterpret_cast<threadgroup int*>(&smA[6][0]);
        const device q8_1_blk* a0p = act_q + (ulong(sm_tids[0]) * ulong(p.n_used) + ulong(sm_sids[0])) * ulong(nblk);
        for (int b = int(tid); b < nblk; b += 128) {
            q8_1_blk ab = a0p[b];
            sm_ad0[b] = ab.d;
            sm_as0[b] = -8 * ab.s;
            for (int j = 0; j < 8; ++j) sm_a0[b * 8 + j] = short4(ab.q[j]);
        }
        if (nt == 2) {
            const device q8_1_blk* a1p = act_q + (ulong(sm_tids[1]) * ulong(p.n_used) + ulong(sm_sids[1])) * ulong(nblk);
            for (int b = int(tid); b < nblk; b += 128) {
                q8_1_blk ab = a1p[b];
                sm_ad1[b] = ab.d;
                sm_as1[b] = -8 * ab.s;
                for (int j = 0; j < 8; ++j) sm_a1[b * 8 + j] = short4(ab.q[j]);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        int grp = int(tid >> 2);
        uint lane4 = tid & 3u;
        int row = int(tgid.x) * 32 + grp;
        if (row >= p.n_embd) return;
        ulong rbytes = q4_soa_row_bytes(nblk);
        ulong exp_bytes = ulong(p.n_embd) * rbytes;
        const device uchar* wrow = W + ulong(exp_id) * exp_bytes + ulong(row) * rbytes;
        const device uint4* qrow = reinterpret_cast<const device uint4*>(wrow);
        const device half* drow = reinterpret_cast<const device half*>(wrow + ulong(nblk) * 16ul);
        float acc0 = 0.0f, acc1 = 0.0f;
        int b = int(lane4);
        if (b < nblk) {
            uint4 qv = qrow[b];
            float dw = float(drow[b]);
            for (; b < nblk; b += 4) {
                uint4 qv_next;
                float dw_next = 0.0f;
                if (b + 4 < nblk) {
                    qv_next = qrow[b + 4];
                    dw_next = float(drow[b + 4]);
                }
                acc0 += dot_q4_smx_blk(qv, dw, sm_a0 + b * 8, sm_ad0[b], sm_as0[b]);
                if (nt == 2) acc1 += dot_q4_smx_blk(qv, dw, sm_a1 + b * 8, sm_ad1[b], sm_as1[b]);
                qv = qv_next;
                dw = dw_next;
            }
        }
        float v0 = warp_sum4(acc0) * sm_wt[0];
        float v1 = (nt == 2) ? (warp_sum4(acc1) * sm_wt[1]) : 0.0f;
        if (lane4 == 0) {
            if (p.use_slots) {
                y_out[(ulong(sm_tids[0]) * ulong(p.n_used) + ulong(sm_sids[0])) * ulong(p.n_embd) + ulong(row)] = v0;
                if (nt == 2) y_out[(ulong(sm_tids[1]) * ulong(p.n_used) + ulong(sm_sids[1])) * ulong(p.n_embd) + ulong(row)] = v1;
            } else {
                device atomic_float* ya = reinterpret_cast<device atomic_float*>(y_out);
                atomic_fetch_add_explicit(&ya[ulong(sm_tids[0]) * ulong(p.n_embd) + ulong(row)], v0, memory_order_relaxed);
                if (nt == 2) atomic_fetch_add_explicit(&ya[ulong(sm_tids[1]) * ulong(p.n_embd) + ulong(row)], v1, memory_order_relaxed);
            }
        }
        return;
    }

    if (p.fmt == 0) {
        int n0 = int(tgid.x) * 32;
        ulong rbytes = q4_soa_row_bytes(nblk);
        ulong exp_bytes = ulong(p.n_embd) * rbytes;
        const device uchar* ebase = W + ulong(exp_id) * exp_bytes;
        uint sg = tid >> 5;
        uint sg_n = sg * 8;
        simdgroup_float8x8 c0(0.0f);

        for (int b0k = 0; b0k < nblk; b0k += 2) {
            if (tid < 16) {
                int gm = int(tid >> 1);
                int bk = int(tid & 1u);
                int b = b0k + bk;
                threadgroup half4* da = reinterpret_cast<threadgroup half4*>(&smA[gm][bk * 32]);
                if (gm < nt && b < nblk) {
                    q8_1_blk xb = act_q[(ulong(sm_tids[gm]) * ulong(p.n_used) + ulong(sm_sids[gm])) * ulong(nblk) + ulong(b)];
                    half hd = half(xb.d);
                    for (int j = 0; j < 8; ++j) da[j] = half4(xb.q[j]) * hd;
                } else {
                    for (int j = 0; j < 8; ++j) da[j] = half4(0.0h);
                }
            } else if (tid >= 64) {
                int i64 = int(tid - 64);
                int r = i64 >> 1;
                int bk = i64 & 1;
                int b = b0k + bk;
                int gn = n0 + r;
                threadgroup half4* dst = reinterpret_cast<threadgroup half4*>(&smB[r][bk * 32]);
                if (gn < p.n_embd && b < nblk) {
                    q4_dequant_to_half4(ebase + ulong(gn) * rbytes, nblk, b, dst);
                } else {
                    for (int j = 0; j < 8; ++j) dst[j] = half4(0.0h);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            for (int kk = 0; kk < 64; kk += 8) {
                simdgroup_half8x8 a, bm;
                simdgroup_load(a, &smA[0][kk], 72);
                simdgroup_load(bm, &smB[sg_n][kk], 72, ulong2(0), true);
                simdgroup_multiply_accumulate(c0, a, bm, c0);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        threadgroup float* smC = reinterpret_cast<threadgroup float*>(&smB[0][0]);
        simdgroup_store(c0, smC + sg_n, 32);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        device atomic_float* ya = reinterpret_cast<device atomic_float*>(y_out);
        for (int idx = int(tid); idx < nt * 32; idx += 128) {
            int m = idx >> 5;
            int n = idx & 31;
            int row = n0 + n;
            if (row < p.n_embd) {
                float v = smC[m * 32 + n] * sm_wt[m];
                if (p.use_slots) {
                    y_out[(ulong(sm_tids[m]) * ulong(p.n_used) + ulong(sm_sids[m])) * ulong(p.n_embd) + ulong(row)] = v;
                } else {
                    atomic_fetch_add_explicit(&ya[ulong(sm_tids[m]) * ulong(p.n_embd) + ulong(row)], v, memory_order_relaxed);
                }
            }
        }
        return;
    }

    int grp = int(tid >> 2);
    uint lane4 = tid & 3u;
    int row = int(tgid.x) * 32 + grp;
    if (row >= p.n_embd) return;

    float a0 = 0, a1 = 0, a2 = 0, a3 = 0, a4 = 0, a5 = 0, a6 = 0, a7 = 0;
    {
        int nblk_nv = p.n_ff >> 6;
        ulong rbytes = ulong(nblk_nv) * 36ul;
        ulong exp_bytes = ulong(p.n_embd) * rbytes;
        const device uchar* wrow = W + ulong(exp_id) * exp_bytes + ulong(row) * rbytes;
        for (int b = int(lane4); b < nblk_nv; b += 4) {
            const device uchar* bp = wrow + ulong(b) * 36ul;
            a0 += dot_nvfp4_q8_1_blk(bp, act_q + (ulong(sm_tids[0]) * ulong(p.n_used) + ulong(sm_sids[0])) * ulong(nblk) + ulong(b << 1));
            if (nt > 1) a1 += dot_nvfp4_q8_1_blk(bp, act_q + (ulong(sm_tids[1]) * ulong(p.n_used) + ulong(sm_sids[1])) * ulong(nblk) + ulong(b << 1));
            if (nt > 2) a2 += dot_nvfp4_q8_1_blk(bp, act_q + (ulong(sm_tids[2]) * ulong(p.n_used) + ulong(sm_sids[2])) * ulong(nblk) + ulong(b << 1));
            if (nt > 3) a3 += dot_nvfp4_q8_1_blk(bp, act_q + (ulong(sm_tids[3]) * ulong(p.n_used) + ulong(sm_sids[3])) * ulong(nblk) + ulong(b << 1));
            if (nt > 4) a4 += dot_nvfp4_q8_1_blk(bp, act_q + (ulong(sm_tids[4]) * ulong(p.n_used) + ulong(sm_sids[4])) * ulong(nblk) + ulong(b << 1));
            if (nt > 5) a5 += dot_nvfp4_q8_1_blk(bp, act_q + (ulong(sm_tids[5]) * ulong(p.n_used) + ulong(sm_sids[5])) * ulong(nblk) + ulong(b << 1));
            if (nt > 6) a6 += dot_nvfp4_q8_1_blk(bp, act_q + (ulong(sm_tids[6]) * ulong(p.n_used) + ulong(sm_sids[6])) * ulong(nblk) + ulong(b << 1));
            if (nt > 7) a7 += dot_nvfp4_q8_1_blk(bp, act_q + (ulong(sm_tids[7]) * ulong(p.n_used) + ulong(sm_sids[7])) * ulong(nblk) + ulong(b << 1));
        }
    }
    float accs[8] = {a0, a1, a2, a3, a4, a5, a6, a7};
    device atomic_float* ya = reinterpret_cast<device atomic_float*>(y_out);
    for (int m = 0; m < nt; ++m) {
        float v = warp_sum4(accs[m]) * sm_wt[m];
        if (lane4 == 0) {
            if (p.use_slots) {
                y_out[(ulong(sm_tids[m]) * ulong(p.n_used) + ulong(sm_sids[m])) * ulong(p.n_embd) + ulong(row)] = v;
            } else {
                atomic_fetch_add_explicit(&ya[ulong(sm_tids[m]) * ulong(p.n_embd) + ulong(row)], v, memory_order_relaxed);
            }
        }
    }
}

struct MoeSlotRedParams { int n_embd; int n_used; int B; int add_mode; };

kernel void mtl_moe_slot_reduce(
    const device float4* slots [[buffer(0)]],
    device float4* y_out [[buffer(1)]],
    constant MoeSlotRedParams& p [[buffer(2)]],
    uint2 gid [[thread_position_in_grid]]
) {
    int c4 = int(gid.x);
    int bt = int(gid.y);
    int n4 = p.n_embd >> 2;
    if (c4 >= n4 || bt >= p.B) return;
    ulong base = ulong(bt) * ulong(p.n_used) * ulong(n4) + ulong(c4);
    float4 acc = float4(0.0f);
    for (int s = 0; s < p.n_used; ++s) {
        acc += slots[base + ulong(s) * ulong(n4)];
    }
    ulong dst = ulong(bt) * ulong(n4) + ulong(c4);
    if (p.add_mode) y_out[dst] += acc;
    else y_out[dst] = acc;
}

kernel void mtl_moe_slot_reduce_f16(
    const device half4* slots [[buffer(0)]],
    device float4* y_out [[buffer(1)]],
    constant MoeSlotRedParams& p [[buffer(2)]],
    uint2 gid [[thread_position_in_grid]]
) {
    int c4 = int(gid.x);
    int bt = int(gid.y);
    int n4 = p.n_embd >> 2;
    if (c4 >= n4 || bt >= p.B) return;
    ulong base = ulong(bt) * ulong(p.n_used) * ulong(n4) + ulong(c4);
    float4 acc = float4(0.0f);
    for (int s = 0; s < p.n_used; ++s) {
        acc += float4(slots[base + ulong(s) * ulong(n4)]);
    }
    ulong dst = ulong(bt) * ulong(n4) + ulong(c4);
    if (p.add_mode) y_out[dst] += acc;
    else y_out[dst] = acc;
}

kernel void mtl_moe_slot_reduce_f16_v8(
    const device uint4* slots [[buffer(0)]],
    device float4* y_out [[buffer(1)]],
    constant MoeSlotRedParams& p [[buffer(2)]],
    uint2 gid [[thread_position_in_grid]]
) {
    int c8 = int(gid.x);
    int bt = int(gid.y);
    int n8 = p.n_embd >> 3;
    if (c8 >= n8 || bt >= p.B) return;
    ulong base = ulong(bt) * ulong(p.n_used) * ulong(n8) + ulong(c8);
    float4 acc0 = float4(0.0f);
    float4 acc1 = float4(0.0f);
    if (p.n_used == 8) {
        #pragma unroll
        for (int s = 0; s < 8; ++s) {
            uint4 v = slots[base + ulong(s) * ulong(n8)];
            acc0 += float4(as_type<half4>(v.xy));
            acc1 += float4(as_type<half4>(v.zw));
        }
    } else {
        for (int s = 0; s < p.n_used; ++s) {
            uint4 v = slots[base + ulong(s) * ulong(n8)];
            acc0 += float4(as_type<half4>(v.xy));
            acc1 += float4(as_type<half4>(v.zw));
        }
    }
    ulong dst = ulong(bt) * ulong(n8) * 2ul + ulong(c8) * 2ul;
    if (p.add_mode) {
        y_out[dst + 0ul] += acc0;
        y_out[dst + 1ul] += acc1;
    } else {
        y_out[dst + 0ul] = acc0;
        y_out[dst + 1ul] = acc1;
    }
}
