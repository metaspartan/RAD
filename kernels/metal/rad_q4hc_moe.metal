struct HcBasicParams {
    int n_embd;
    int hc_mult;
    int b_cnt;
    int has_w;
    float eps;
};

struct MoeRouteParams {
    int n_exp;
    int topk;
    int b_cnt;
    int use_sigmoid;
    int norm_topk;
    float scale;
    int has_bias;
};

struct Q4hcMoeGuParams {
    int n_ff;
    int k_dim;
    int topk;
    int b_cnt;
    int act_kind;
};

struct Q4hcMoeDnParams {
    int n_embd;
    int n_ff;
    int topk;
    int b_cnt;
};

struct FluxAdalnQ8Params {
    int dim;
    int seq_len;
    float eps;
    int mode;
    int write_q8;
};

inline float qm_mtl_dot_q4_u4(uint4 wv, float df, q8_1_blk xb) {
    uint w[4] = {wv.x, wv.y, wv.z, wv.w};
    int sum = 0;
    for (int i = 0; i < 4; ++i) {
        uchar4 b = as_type<uchar4>(w[i]);
        char4 xl = xb.q[i];
        char4 xh = xb.q[i + 4];
        sum += int(b.x & 0xFu) * int(xl.x) + int(b.y & 0xFu) * int(xl.y)
             + int(b.z & 0xFu) * int(xl.z) + int(b.w & 0xFu) * int(xl.w)
             + int(b.x >> 4) * int(xh.x) + int(b.y >> 4) * int(xh.y)
             + int(b.z >> 4) * int(xh.z) + int(b.w >> 4) * int(xh.w);
    }
    return df * xb.d * float(sum - 8 * xb.s);
}

inline float qm_mtl_dot_q4_soa(const device uchar* qs, half dh, const device q8_1_blk& xb) {
    uint4 wv = *reinterpret_cast<const device uint4*>(qs);
    return qm_mtl_dot_q4_u4(wv, float(dh), xb);
}

kernel void mtl_llm_hc_init(
    const device float* x_in [[buffer(0)]],
    device float* streams [[buffer(1)]],
    constant HcBasicParams& p [[buffer(2)]],
    uint2 gid [[thread_position_in_grid]]
) {
    int j = int(gid.x);
    int t = int(gid.y);
    if (j >= p.n_embd || t >= p.b_cnt) return;
    float v = x_in[ulong(t) * ulong(p.n_embd) + ulong(j)];
    ulong base = ulong(t) * ulong(p.hc_mult * p.n_embd);
    for (int m = 0; m < p.hc_mult; ++m) {
        streams[base + ulong(m) * ulong(p.n_embd) + ulong(j)] = v;
    }
}

kernel void mtl_llm_hc_group_rmsnorm(
    const device float* streams [[buffer(0)]],
    const device float* w_norm [[buffer(1)]],
    device float* norm_buf [[buffer(2)]],
    constant HcBasicParams& p [[buffer(3)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    int m = int(tgid.x);
    int t = int(tgid.y);
    if (m >= p.hc_mult || t >= p.b_cnt) return;
    ulong off = (ulong(t) * ulong(p.hc_mult) + ulong(m)) * ulong(p.n_embd);
    const device float* x = streams + off;
    const device float* w = w_norm + ulong(m) * ulong(p.n_embd);
    device float* y = norm_buf + off;
    threadgroup float sm[8];
    float ss = 0.0f;
    for (int i = int(tid); i < p.n_embd; i += 256) {
        float v = x[i];
        ss = fma(v, v, ss);
    }
    ss = simd_sum(ss);
    if (lane == 0) sm[sg] = ss;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0) {
        float tot = 0.0f;
        for (int k = 0; k < 8; ++k) tot += sm[k];
        sm[0] = rsqrt(tot / float(p.n_embd) + p.eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float inv = sm[0];
    for (int i = int(tid); i < p.n_embd; i += 256) {
        y[i] = x[i] * inv * w[i];
    }
}

kernel void mtl_llm_hc_scale_silu(
    device float* x [[buffer(0)]],
    constant HcBasicParams& p [[buffer(1)]],
    uint gid [[thread_position_in_grid]]
) {
    int i = int(gid);
    if (i < p.n_embd) {
        float v = x[i] * p.eps;
        x[i] = v / (1.0f + exp(-v));
    }
}

kernel void mtl_llm_hc_mean_collapse(
    const device float* src [[buffer(0)]],
    const device float* gate [[buffer(1)]],
    device float* dst [[buffer(2)]],
    constant HcBasicParams& p [[buffer(3)]],
    uint2 gid [[thread_position_in_grid]]
) {
    int j = int(gid.x);
    int t = int(gid.y);
    if (j >= p.n_embd || t >= p.b_cnt) return;
    ulong base = ulong(t) * ulong(p.hc_mult * p.n_embd);
    float acc = 0.0f;
    if (p.has_w != 0) {
        for (int m = 0; m < p.hc_mult; ++m) {
            ulong idx = base + ulong(m) * ulong(p.n_embd) + ulong(j);
            float g = 1.0f / (1.0f + exp(-gate[idx]));
            acc = fma(src[idx], g, acc);
        }
    } else {
        for (int m = 0; m < p.hc_mult; ++m) {
            acc += src[base + ulong(m) * ulong(p.n_embd) + ulong(j)];
        }
    }
    dst[ulong(t) * ulong(p.n_embd) + ulong(j)] = acc / float(p.hc_mult);
}

inline void qm_mtl_store_q8_1_sg(device q8_1_blk* dst, float v, uint lane) {
    float amax = simd_max(fabs(v));
    float d = amax / 127.0f;
    float inv_q = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
    int qi = clamp(int(rint(v * inv_q)), -127, 127);
    int qsum = simd_sum(qi);
    reinterpret_cast<device char*>(dst->q)[lane] = char(qi);
    if (lane == 0) {
        dst->d = d;
        dst->s = qsum;
    }
}

struct HcFusedParams {
    int n_embd;
    int hc_mult;
    int b_cnt;
    int flag;
    int write_q8;
    float eps;
};

kernel void mtl_llm_hc_group_rmsnorm_q8(
    const device float* streams [[buffer(0)]],
    const device float* w_norm [[buffer(1)]],
    device float* norm_buf [[buffer(2)]],
    device q8_1_blk* q8_out [[buffer(3)]],
    constant HcFusedParams& p [[buffer(4)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    int m = int(tgid.x);
    int t = int(tgid.y);
    if (m >= p.hc_mult || t >= p.b_cnt) return;
    ulong off = (ulong(t) * ulong(p.hc_mult) + ulong(m)) * ulong(p.n_embd);
    const device float* x = streams + off;
    const device float* w = w_norm + ulong(m) * ulong(p.n_embd);
    device float* y = norm_buf + off;
    threadgroup float sm[8];
    float ss = 0.0f;
    float vr[8];
    if (p.n_embd <= 2048) {
        for (int k = 0, i = int(tid); i < p.n_embd; ++k, i += 256) {
            float v = x[i];
            vr[k] = v;
            ss = fma(v, v, ss);
        }
        ss = simd_sum(ss);
        if (lane == 0) sm[sg] = ss;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid == 0) {
            float tot = 0.0f;
            for (int k = 0; k < 8; ++k) tot += sm[k];
            sm[0] = rsqrt(tot / float(p.n_embd) + p.eps);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float inv = sm[0];
        ulong qbase = (ulong(t) * ulong(p.hc_mult) + ulong(m)) * ulong(p.n_embd >> 5);
        device half* h_out = reinterpret_cast<device half*>(q8_out);
        for (int k = 0, i = int(tid); i < p.n_embd; ++k, i += 256) {
            float v = vr[k] * inv * w[i];
            y[i] = v;
            if (p.write_q8 == 2) {
                h_out[off + ulong(i)] = half(v);
            } else if (p.write_q8 != 0) {
                qm_mtl_store_q8_1_sg(q8_out + qbase + ulong(i >> 5), v, lane);
            }
        }
        return;
    }
    for (int i = int(tid); i < p.n_embd; i += 256) {
        float v = x[i];
        ss = fma(v, v, ss);
    }
    ss = simd_sum(ss);
    if (lane == 0) sm[sg] = ss;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0) {
        float tot = 0.0f;
        for (int k = 0; k < 8; ++k) tot += sm[k];
        sm[0] = rsqrt(tot / float(p.n_embd) + p.eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float inv = sm[0];
    ulong qbase = (ulong(t) * ulong(p.hc_mult) + ulong(m)) * ulong(p.n_embd >> 5);
    device half* h_out = reinterpret_cast<device half*>(q8_out);
    for (int i = int(tid); i < p.n_embd; i += 256) {
        float v = x[i] * inv * w[i];
        y[i] = v;
        if (p.write_q8 == 2) {
            h_out[off + ulong(i)] = half(v);
        } else if (p.write_q8 != 0) {
            qm_mtl_store_q8_1_sg(q8_out + qbase + ulong(i >> 5), v, lane);
        }
    }
}

kernel void mtl_llm_hc_scale_silu_inject_q8(
    const device float* low_in [[buffer(0)]],
    device float* low_out [[buffer(1)]],
    device float* inject_g [[buffer(2)]],
    device q8_1_blk* q8_out [[buffer(3)]],
    constant HcFusedParams& p [[buffer(4)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    int t = int(tgid);
    if (t >= p.b_cnt) return;
    int low_rank = p.n_embd;
    int low_stride = p.flag;
    float inv_hc = 1.0f / float(p.hc_mult);
    const device float* inp = low_in + ulong(t) * ulong(low_stride);
    device float* outp = low_out + ulong(t) * ulong(low_rank);
    ulong qbase = ulong(t) * ulong(low_rank >> 5);
    device half* h_out = reinterpret_cast<device half*>(q8_out) + ulong(t) * ulong(low_rank);
    for (int i = int(tid); i < low_rank; i += 256) {
        float v = inp[i] * inv_hc;
        v = v / (1.0f + exp(-v));
        outp[i] = v;
        if (p.write_q8 == 2) {
            h_out[i] = half(v);
        } else if (p.write_q8 != 0) {
            qm_mtl_store_q8_1_sg(q8_out + qbase + ulong(i >> 5), v, lane);
        }
    }
    if (p.eps > 0.5f && int(tid) < p.hc_mult) {
        float d = inp[low_rank + int(tid)] * inv_hc;
        inject_g[ulong(t) * ulong(p.hc_mult) + ulong(tid)] = 2.0f / (1.0f + exp(-d));
    }
}

kernel void mtl_llm_hc_mean_collapse_q8(
    const device float* src [[buffer(0)]],
    const device float* gate [[buffer(1)]],
    device float* dst [[buffer(2)]],
    device q8_1_blk* q8_out [[buffer(3)]],
    constant HcFusedParams& p [[buffer(4)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    int t = int(tgid.y);
    int j = int(tgid.x) * 256 + int(tid);
    if (t >= p.b_cnt || j >= p.n_embd) return;
    ulong base = ulong(t) * ulong(p.hc_mult * p.n_embd);
    float val;
    if (p.flag != 0 && p.hc_mult == 4) {
        ulong i0 = base + ulong(j);
        ulong i1 = i0 + ulong(p.n_embd);
        ulong i2 = i1 + ulong(p.n_embd);
        ulong i3 = i2 + ulong(p.n_embd);
        float acc = src[i0] / (1.0f + exp(-gate[i0]))
                  + src[i1] / (1.0f + exp(-gate[i1]))
                  + src[i2] / (1.0f + exp(-gate[i2]))
                  + src[i3] / (1.0f + exp(-gate[i3]));
        val = acc * 0.25f;
    } else {
        float acc = 0.0f;
        if (p.flag != 0) {
            for (int m = 0; m < p.hc_mult; ++m) {
                ulong idx = base + ulong(m) * ulong(p.n_embd) + ulong(j);
                acc = fma(src[idx], 1.0f / (1.0f + exp(-gate[idx])), acc);
            }
        } else {
            for (int m = 0; m < p.hc_mult; ++m) {
                acc += src[base + ulong(m) * ulong(p.n_embd) + ulong(j)];
            }
        }
        val = acc / float(p.hc_mult);
    }
    ulong out_i = ulong(t) * ulong(p.n_embd) + ulong(j);
    dst[out_i] = val;
    if (p.write_q8 == 2) {
        reinterpret_cast<device half*>(q8_out)[out_i] = half(val);
    } else if (p.write_q8 != 0) {
        qm_mtl_store_q8_1_sg(q8_out + ulong(t) * ulong(p.n_embd >> 5) + ulong(j >> 5), val, lane);
    }
}

kernel void mtl_llm_hc_inject_scalars(
    device float* streams [[buffer(0)]],
    const device float* delta [[buffer(1)]],
    const device float* inject_g [[buffer(2)]],
    constant HcBasicParams& p [[buffer(3)]],
    uint2 gid [[thread_position_in_grid]]
) {
    int j = int(gid.x);
    int t = int(gid.y);
    if (j >= p.n_embd || t >= p.b_cnt) return;
    float dv = delta[ulong(t) * ulong(p.n_embd) + ulong(j)];
    device float* st = streams + ulong(t) * ulong(p.hc_mult * p.n_embd);
    const device float* gs = inject_g + ulong(t) * ulong(p.hc_mult);
    for (int m = 0; m < p.hc_mult; ++m) {
        st[ulong(m) * ulong(p.n_embd) + ulong(j)] = fma(gs[m], dv, st[ulong(m) * ulong(p.n_embd) + ulong(j)]);
    }
}

kernel void mtl_llm_hc_inject(
    device float* streams [[buffer(0)]],
    const device float* norm_buf [[buffer(1)]],
    const device float* delta [[buffer(2)]],
    const device float* inject_w [[buffer(3)]],
    constant HcBasicParams& p [[buffer(4)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    int t = int(tgid);
    if (t >= p.b_cnt) return;
    int hc_dim = p.hc_mult * p.n_embd;
    const device float* nrm = norm_buf + ulong(t) * ulong(hc_dim);
    const device float* del = delta + ulong(t) * ulong(p.n_embd);
    device float* st = streams + ulong(t) * ulong(hc_dim);
    threadgroup float sm[8];
    threadgroup float s_g[16];
    float inv_hc = 1.0f / float(p.hc_mult);
    for (int m = 0; m < p.hc_mult; ++m) {
        if (p.has_w != 0) {
            const device float* wm = inject_w + ulong(m) * ulong(hc_dim);
            float acc = 0.0f;
            for (int i = int(tid); i < hc_dim; i += 256) acc = fma(wm[i], nrm[i], acc);
            acc = simd_sum(acc);
            if (lane == 0) sm[sg] = acc;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (tid == 0) {
                float tot = 0.0f;
                for (int w = 0; w < 8; ++w) tot += sm[w];
                s_g[m] = 2.0f / (1.0f + exp(-(tot * inv_hc)));
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        } else {
            if (tid == 0) s_g[m] = 1.0f;
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
    for (int j = int(tid); j < p.n_embd; j += 256) {
        float dv = del[j];
        for (int m = 0; m < p.hc_mult; ++m) {
            st[ulong(m) * ulong(p.n_embd) + ulong(j)] = fma(s_g[m], dv, st[ulong(m) * ulong(p.n_embd) + ulong(j)]);
        }
    }
}

kernel void mtl_llm_shared_gate(
    const device float* norm_buf [[buffer(0)]],
    const device float* gate_w [[buffer(1)]],
    device float* proj_out [[buffer(2)]],
    constant HcBasicParams& p [[buffer(3)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    int t = int(tgid);
    if (t >= p.b_cnt) return;
    const device float* nr = norm_buf + ulong(t) * ulong(p.n_embd);
    device float* pr = proj_out + ulong(t) * ulong(p.n_embd);
    threadgroup float sm[8];
    float acc = 0.0f;
    for (int i = int(tid); i < p.n_embd; i += 256) acc = fma(nr[i], gate_w[i], acc);
    acc = simd_sum(acc);
    if (lane == 0) sm[sg] = acc;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0) {
        float tot = 0.0f;
        for (int w = 0; w < 8; ++w) tot += sm[w];
        sm[0] = 1.0f / (1.0f + exp(-tot));
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float g = sm[0];
    for (int i = int(tid); i < p.n_embd; i += 256) pr[i] *= g;
}

kernel void mtl_llm_shared_gate_res_hc_inject(
    const device float* norm_buf [[buffer(0)]],
    const device float* gate_w [[buffer(1)]],
    const device float* sh_out [[buffer(2)]],
    const device float* moe_accum [[buffer(3)]],
    device float* streams [[buffer(4)]],
    const device float* inject_g [[buffer(5)]],
    constant HcBasicParams& p [[buffer(6)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    int t = int(tgid);
    if (t >= p.b_cnt) return;
    const device float4* nr4 = reinterpret_cast<const device float4*>(norm_buf + ulong(t) * ulong(p.n_embd));
    const device float4* gw4 = reinterpret_cast<const device float4*>(gate_w);
    const device float4* sh4 = reinterpret_cast<const device float4*>(sh_out + ulong(t) * ulong(p.n_embd));
    const device half4* shh4 = reinterpret_cast<const device half4*>(sh_out) + ulong(t) * ulong(p.n_embd >> 2);
    const device float4* ma4 = reinterpret_cast<const device float4*>(moe_accum + ulong(t) * ulong(p.n_embd));
    bool sh_f16 = ((p.has_w & 2) != 0);
    int n4 = p.n_embd >> 2;
    threadgroup float sm[8];
    float acc = 0.0f;
    for (int i = int(tid); i < n4; i += 256) acc += dot(nr4[i], gw4[i]);
    acc = simd_sum(acc);
    if (lane == 0) sm[sg] = acc;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0) {
        float tot = (sm[0] + sm[1] + sm[2] + sm[3]) + (sm[4] + sm[5] + sm[6] + sm[7]);
        sm[0] = 1.0f / (1.0f + exp(-tot));
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float g = sm[0];
    const device float* gs = inject_g + ulong(t) * ulong(p.hc_mult);
    float ig0 = gs[0];
    float ig1 = (p.hc_mult > 1) ? gs[1] : 0.0f;
    float ig2 = (p.hc_mult > 2) ? gs[2] : 0.0f;
    float ig3 = (p.hc_mult > 3) ? gs[3] : 0.0f;
    device float* st_base = streams + ulong(t) * ulong(p.hc_mult * p.n_embd);
    device float4* s0 = reinterpret_cast<device float4*>(st_base);
    device float4* s1 = reinterpret_cast<device float4*>(st_base + ulong(p.n_embd));
    device float4* s2 = reinterpret_cast<device float4*>(st_base + ulong(p.n_embd) * 2ul);
    device float4* s3 = reinterpret_cast<device float4*>(st_base + ulong(p.n_embd) * 3ul);
    for (int i = int(tid); i < n4; i += 256) {
        float4 sv = sh_f16 ? float4(shh4[i]) : sh4[i];
        float4 dv = fma(float4(g), sv, ma4[i]);
        s0[i] = fma(float4(ig0), dv, s0[i]);
        if (p.hc_mult > 1) s1[i] = fma(float4(ig1), dv, s1[i]);
        if (p.hc_mult > 2) s2[i] = fma(float4(ig2), dv, s2[i]);
        if (p.hc_mult > 3) s3[i] = fma(float4(ig3), dv, s3[i]);
    }
}

kernel void mtl_llm_shared_gate_res_hc_inject_group_rmsnorm_q8(
    const device float* norm_in [[buffer(0)]],
    const device float* gate_w [[buffer(1)]],
    const device float* sh_out [[buffer(2)]],
    const device float* moe_accum [[buffer(3)]],
    device float* streams [[buffer(4)]],
    const device float* inject_g [[buffer(5)]],
    const device float* w_next [[buffer(6)]],
    device float* next_norm_buf [[buffer(7)]],
    device q8_1_blk* q8_out [[buffer(8)]],
    constant HcFusedParams& p [[buffer(9)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    int m = int(tgid.x);
    int t = int(tgid.y);
    if (m >= p.hc_mult || t >= p.b_cnt) return;
    int n4 = p.n_embd >> 2;
    const device float4* nr4 = reinterpret_cast<const device float4*>(norm_in + ulong(t) * ulong(p.n_embd));
    const device float4* gw4 = reinterpret_cast<const device float4*>(gate_w);
    threadgroup float sm[8];
    float gacc = 0.0f;
    for (int i = int(tid); i < n4; i += 256) gacc += dot(nr4[i], gw4[i]);
    gacc = simd_sum(gacc);
    if (lane == 0) sm[sg] = gacc;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0) {
        float tot = (sm[0] + sm[1] + sm[2] + sm[3]) + (sm[4] + sm[5] + sm[6] + sm[7]);
        sm[0] = 1.0f / (1.0f + exp(-tot));
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float g = sm[0];
    float ig = inject_g[ulong(t) * ulong(p.hc_mult) + ulong(m)];
    ulong off = (ulong(t) * ulong(p.hc_mult) + ulong(m)) * ulong(p.n_embd);
    device float* x = streams + off;
    const device float* sh = sh_out + ulong(t) * ulong(p.n_embd);
    const device float* ma = moe_accum + ulong(t) * ulong(p.n_embd);
    const device float* w = w_next + ulong(m) * ulong(p.n_embd);
    device float* y = next_norm_buf + off;
    float ss = 0.0f;
    for (int i = int(tid); i < p.n_embd; i += 256) {
        float dv = fma(g, sh[i], ma[i]);
        float v = fma(ig, dv, x[i]);
        x[i] = v;
        ss = fma(v, v, ss);
    }
    ss = simd_sum(ss);
    if (lane == 0) sm[sg] = ss;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0) {
        float tot = (sm[0] + sm[1] + sm[2] + sm[3]) + (sm[4] + sm[5] + sm[6] + sm[7]);
        sm[0] = rsqrt(tot / float(p.n_embd) + p.eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float inv = sm[0];
    ulong qbase = (ulong(t) * ulong(p.hc_mult) + ulong(m)) * ulong(p.n_embd >> 5);
    device half* h_out = reinterpret_cast<device half*>(q8_out);
    for (int i = int(tid); i < p.n_embd; i += 256) {
        float v = x[i] * inv * w[i];
        y[i] = v;
        if (p.write_q8 == 2) {
            h_out[off + ulong(i)] = half(v);
        } else if (p.write_q8 != 0) {
            qm_mtl_store_q8_1_sg(q8_out + qbase + ulong(i >> 5), v, lane);
        }
    }
}

kernel void mtl_llm_hc_inject_group_rmsnorm_q8(
    device float* streams [[buffer(0)]],
    const device float* delta [[buffer(1)]],
    const device float* inject_g [[buffer(2)]],
    const device float* w_norm [[buffer(3)]],
    device float* norm_buf [[buffer(4)]],
    device q8_1_blk* q8_out [[buffer(5)]],
    constant HcFusedParams& p [[buffer(6)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    int m = int(tgid.x);
    int t = int(tgid.y);
    if (m >= p.hc_mult || t >= p.b_cnt) return;
    ulong off = (ulong(t) * ulong(p.hc_mult) + ulong(m)) * ulong(p.n_embd);
    device float* x = streams + off;
    const device float* del = delta + ulong(t) * ulong(p.n_embd);
    const device float* w = w_norm + ulong(m) * ulong(p.n_embd);
    device float* y = norm_buf + off;
    float ig = inject_g[ulong(t) * ulong(p.hc_mult) + ulong(m)];
    threadgroup float sm[8];
    float ss = 0.0f;
    for (int i = int(tid); i < p.n_embd; i += 256) {
        float v = fma(ig, del[i], x[i]);
        x[i] = v;
        ss = fma(v, v, ss);
    }
    ss = simd_sum(ss);
    if (lane == 0) sm[sg] = ss;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0) {
        float tot = (sm[0] + sm[1] + sm[2] + sm[3]) + (sm[4] + sm[5] + sm[6] + sm[7]);
        sm[0] = rsqrt(tot / float(p.n_embd) + p.eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float inv = sm[0];
    ulong qbase = (ulong(t) * ulong(p.hc_mult) + ulong(m)) * ulong(p.n_embd >> 5);
    device half* h_out = reinterpret_cast<device half*>(q8_out);
    for (int i = int(tid); i < p.n_embd; i += 256) {
        float v = x[i] * inv * w[i];
        y[i] = v;
        if (p.write_q8 == 2) {
            h_out[off + ulong(i)] = half(v);
        } else if (p.write_q8 != 0) {
            qm_mtl_store_q8_1_sg(q8_out + qbase + ulong(i >> 5), v, lane);
        }
    }
}

kernel void mtl_llm_moe_route_topk_sg(
    const device float* logits [[buffer(0)]],
    const device float* bias [[buffer(1)]],
    device int* d_itop [[buffer(2)]],
    device float* d_wtop [[buffer(3)]],
    constant MoeRouteParams& p [[buffer(4)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]]
) {
    int t = int(tgid);
    if (t >= p.b_cnt) return;
    const device float* lr = logits + ulong(t) * ulong(p.n_exp);
    int n_slots = (p.n_exp + 31) >> 5;
    float sp[16];
    float ss[16];
    if (p.use_sigmoid == 0 && p.has_bias == 0 && p.norm_topk != 0) {
        for (int j = 0; j < n_slots; ++j) {
            int idx = int(lane) + (j << 5);
            ss[j] = (idx < p.n_exp) ? lr[idx] : -1e30f;
        }
        int sel_i[16];
        float sel_v[16];
        for (int k = 0; k < p.topk; ++k) {
            float lv = -1e30f;
            int li = 0x7fffffff;
            for (int j = 0; j < n_slots; ++j) {
                if (ss[j] > lv) {
                    lv = ss[j];
                    li = int(lane) + (j << 5);
                }
            }
            float gm = simd_max(lv);
            int win = simd_min((lv == gm) ? li : 0x7fffffff);
            int wlane = win & 31;
            int wj = win >> 5;
            if (int(lane) == wlane && wj < n_slots) ss[wj] = -1e30f;
            if (lane == 0u) {
                sel_i[k] = win;
                sel_v[k] = gm;
            }
        }
        if (lane == 0u) {
            float m0 = sel_v[0];
            float ssum = 0.0f;
            for (int k = 0; k < p.topk; ++k) {
                sel_v[k] = exp(sel_v[k] - m0);
                ssum += sel_v[k];
            }
            float inv = (ssum > 0.0f) ? (p.scale / ssum) : p.scale;
            ulong ob = ulong(t) * ulong(p.topk);
            for (int k = 0; k < p.topk; ++k) {
                d_itop[ob + ulong(k)] = sel_i[k];
                d_wtop[ob + ulong(k)] = sel_v[k] * inv;
            }
        }
        return;
    }
    if (p.use_sigmoid == 2) {
        for (int j = 0; j < n_slots; ++j) {
            int idx = int(lane) + (j << 5);
            if (idx < p.n_exp) {
                float v = lr[idx];
                float spl = (v > 20.0f) ? v : log(1.0f + exp(v));
                float pr = sqrt(max(spl, 0.0f));
                sp[j] = pr;
                ss[j] = (p.has_bias != 0) ? (pr + bias[idx]) : pr;
            } else {
                sp[j] = 0.0f;
                ss[j] = -1e30f;
            }
        }
    } else if (p.use_sigmoid != 0) {
        for (int j = 0; j < n_slots; ++j) {
            int idx = int(lane) + (j << 5);
            if (idx < p.n_exp) {
                float pr = 1.0f / (1.0f + exp(-lr[idx]));
                sp[j] = pr;
                ss[j] = (p.has_bias != 0) ? (pr + bias[idx]) : pr;
            } else {
                sp[j] = 0.0f;
                ss[j] = -1e30f;
            }
        }
    } else {
        float mx = -1e30f;
        for (int j = 0; j < n_slots; ++j) {
            int idx = int(lane) + (j << 5);
            if (idx < p.n_exp) {
                float v = lr[idx];
                sp[j] = v;
                mx = max(mx, v);
            } else {
                sp[j] = -1e30f;
            }
        }
        float gmax = simd_max(mx);
        float lsum = 0.0f;
        for (int j = 0; j < n_slots; ++j) {
            int idx = int(lane) + (j << 5);
            if (idx < p.n_exp) {
                float e = exp(sp[j] - gmax);
                sp[j] = e;
                lsum += e;
            } else {
                sp[j] = 0.0f;
            }
        }
        float tot = simd_sum(lsum);
        float inv = (tot > 0.0f) ? (1.0f / tot) : 0.0f;
        for (int j = 0; j < n_slots; ++j) {
            int idx = int(lane) + (j << 5);
            if (idx < p.n_exp) {
                float pr = sp[j] * inv;
                sp[j] = pr;
                ss[j] = (p.has_bias != 0) ? (pr + bias[idx]) : pr;
            } else {
                ss[j] = -1e30f;
            }
        }
    }
    int sel_i[16];
    float sel_w[16];
    for (int k = 0; k < p.topk; ++k) {
        float lv = -1e30f;
        int li = 0x7fffffff;
        for (int j = 0; j < n_slots; ++j) {
            if (ss[j] > lv) {
                lv = ss[j];
                li = int(lane) + (j << 5);
            }
        }
        float gm = simd_max(lv);
        int win = simd_min((lv == gm) ? li : 0x7fffffff);
        int wlane = win & 31;
        int wj = win >> 5;
        float my_p = (int(lane) == wlane && wj < n_slots) ? sp[wj] : 0.0f;
        float wp = simd_sum(my_p);
        if (int(lane) == wlane && wj < n_slots) ss[wj] = -1e30f;
        if (lane == 0u) {
            sel_i[k] = win;
            sel_w[k] = wp;
        }
    }
    if (lane == 0u) {
        float ssum = 0.0f;
        if (p.norm_topk != 0) {
            for (int k = 0; k < p.topk; ++k) ssum += sel_w[k];
        }
        float inv = (p.norm_topk != 0 && ssum > 0.0f) ? (p.scale / ssum) : p.scale;
        device int* ito = d_itop + ulong(t) * ulong(p.topk);
        device float* wto = d_wtop + ulong(t) * ulong(p.topk);
        for (int k = 0; k < p.topk; ++k) {
            ito[k] = sel_i[k];
            wto[k] = sel_w[k] * inv;
        }
    }
}

kernel void mtl_llm_moe_route_topk(
    const device float* logits [[buffer(0)]],
    const device float* bias [[buffer(1)]],
    device int* d_itop [[buffer(2)]],
    device float* d_wtop [[buffer(3)]],
    constant MoeRouteParams& p [[buffer(4)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    int t = int(tgid);
    if (t >= p.b_cnt) return;
    const device float* lr = logits + ulong(t) * ulong(p.n_exp);
    threadgroup float sm[8];
    threadgroup float s_prob[1024];
    threadgroup float s_score[1024];
    if (p.use_sigmoid == 2) {
        for (int i = int(tid); i < p.n_exp; i += 256) {
            float v = lr[i];
            float spl = (v > 20.0f) ? v : log(1.0f + exp(v));
            float pr = sqrt(max(spl, 0.0f));
            s_prob[i] = pr;
            s_score[i] = (p.has_bias != 0) ? (pr + bias[i]) : pr;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    } else if (p.use_sigmoid != 0) {
        for (int i = int(tid); i < p.n_exp; i += 256) {
            float pr = 1.0f / (1.0f + exp(-lr[i]));
            s_prob[i] = pr;
            s_score[i] = (p.has_bias != 0) ? (pr + bias[i]) : pr;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    } else {
        float mx = -1e30f;
        for (int i = int(tid); i < p.n_exp; i += 256) mx = max(mx, lr[i]);
        mx = simd_max(mx);
        if (lane == 0) sm[sg] = mx;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid == 0) {
            float gm = sm[0];
            for (int w = 1; w < 8; ++w) gm = max(gm, sm[w]);
            sm[0] = gm;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float gmax = sm[0];
        float sum = 0.0f;
        for (int i = int(tid); i < p.n_exp; i += 256) {
            float e = exp(lr[i] - gmax);
            s_prob[i] = e;
            sum += e;
        }
        sum = simd_sum(sum);
        if (lane == 0) sm[sg] = sum;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid == 0) {
            float tot = 0.0f;
            for (int w = 0; w < 8; ++w) tot += sm[w];
            sm[0] = (tot > 0.0f) ? (1.0f / tot) : 0.0f;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float inv = sm[0];
        for (int i = int(tid); i < p.n_exp; i += 256) {
            float pr = s_prob[i] * inv;
            s_prob[i] = pr;
            s_score[i] = (p.has_bias != 0) ? (pr + bias[i]) : pr;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (tid == 0) {
        float sel_w[32];
        int sel_i[32];
        for (int k = 0; k < p.topk; ++k) {
            float bv = -1e30f;
            int bi = 0;
            for (int i = 0; i < p.n_exp; ++i) {
                if (s_score[i] > bv) { bv = s_score[i]; bi = i; }
            }
            sel_i[k] = bi;
            sel_w[k] = s_prob[bi];
            s_score[bi] = -1e30f;
        }
        float ssum = 0.0f;
        if (p.norm_topk != 0) {
            for (int k = 0; k < p.topk; ++k) ssum += sel_w[k];
        }
        float inv = (p.norm_topk != 0 && ssum > 0.0f) ? (p.scale / ssum) : p.scale;
        device int* ito = d_itop + ulong(t) * ulong(p.topk);
        device float* wto = d_wtop + ulong(t) * ulong(p.topk);
        for (int k = 0; k < p.topk; ++k) {
            ito[k] = sel_i[k];
            wto[k] = sel_w[k] * inv;
        }
    }
}

struct MoeRouteGroupParams {
    int n_exp;
    int topk;
    int b_cnt;
    float scale;
};

kernel void mtl_llm_moe_route_topk_sg8(
    const device float* logits [[buffer(0)]],
    const device float* bias [[buffer(1)]],
    device int* d_itop [[buffer(2)]],
    device float* d_wtop [[buffer(3)]],
    constant MoeRouteParams& p [[buffer(4)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint wid [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    (void)bias;
    int t = int(tgid) * 8 + int(wid);
    if (t >= p.b_cnt) return;
    const device float* lr = logits + ulong(t) * ulong(p.n_exp);
    float s0 = (int(lane) + 0 < p.n_exp) ? lr[lane + 0] : -1e30f;
    float s1 = (int(lane) + 32 < p.n_exp) ? lr[lane + 32] : -1e30f;
    float s2 = (int(lane) + 64 < p.n_exp) ? lr[lane + 64] : -1e30f;
    float s3 = (int(lane) + 96 < p.n_exp) ? lr[lane + 96] : -1e30f;
    float s4 = (int(lane) + 128 < p.n_exp) ? lr[lane + 128] : -1e30f;
    float s5 = (int(lane) + 160 < p.n_exp) ? lr[lane + 160] : -1e30f;
    float s6 = (int(lane) + 192 < p.n_exp) ? lr[lane + 192] : -1e30f;
    float s7 = (int(lane) + 224 < p.n_exp) ? lr[lane + 224] : -1e30f;
    threadgroup int sm_itop[8][16];
    threadgroup float sm_vtop[8][16];
    for (int k = 0; k < p.topk; ++k) {
        float lv = s0; int li = int(lane);
        if (s1 > lv) { lv = s1; li = int(lane) + 32; }
        if (s2 > lv) { lv = s2; li = int(lane) + 64; }
        if (s3 > lv) { lv = s3; li = int(lane) + 96; }
        if (s4 > lv) { lv = s4; li = int(lane) + 128; }
        if (s5 > lv) { lv = s5; li = int(lane) + 160; }
        if (s6 > lv) { lv = s6; li = int(lane) + 192; }
        if (s7 > lv) { lv = s7; li = int(lane) + 224; }
        float bv = lv; int bi = li;
        for (ushort off = 16; off > 0; off >>= 1) {
            float ov = simd_shuffle_xor(bv, off);
            int oi = simd_shuffle_xor(bi, off);
            if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
        }
        if (int(lane) == (bi & 31)) {
            int wj = bi >> 5;
            if (wj == 0) s0 = -1e30f;
            else if (wj == 1) s1 = -1e30f;
            else if (wj == 2) s2 = -1e30f;
            else if (wj == 3) s3 = -1e30f;
            else if (wj == 4) s4 = -1e30f;
            else if (wj == 5) s5 = -1e30f;
            else if (wj == 6) s6 = -1e30f;
            else if (wj == 7) s7 = -1e30f;
        }
        if (lane == 0u) {
            sm_itop[wid][k] = bi;
            sm_vtop[wid][k] = bv;
        }
    }
    simdgroup_barrier(mem_flags::mem_threadgroup);
    float m0 = sm_vtop[wid][0];
    float ev = (int(lane) < p.topk) ? exp(sm_vtop[wid][lane] - m0) : 0.0f;
    float ssum = ev;
    for (ushort off = 8; off > 0; off >>= 1) ssum += simd_shuffle_xor(ssum, off);
    float inv = (ssum > 0.0f) ? (p.scale / ssum) : p.scale;
    if (int(lane) < p.topk) {
        ulong ob = ulong(t) * ulong(p.topk) + ulong(lane);
        d_itop[ob] = sm_itop[wid][lane];
        d_wtop[ob] = ev * inv;
    }
}

kernel void mtl_llm_moe_route_and_group_256(
    const device float* logits [[buffer(0)]],
    device int* d_itop [[buffer(1)]],
    device float* d_wtop [[buffer(2)]],
    device int* d_act_exps [[buffer(3)]],
    device int* d_exp_offsets [[buffer(4)]],
    device int* d_exp_pairs [[buffer(5)]],
    device int* d_n_act [[buffer(6)]],
    constant MoeRouteGroupParams& p [[buffer(7)]],
    uint tid [[thread_index_in_threadgroup]],
    uint wid [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    threadgroup atomic_int s_cnt[256];
    threadgroup atomic_int s_pos[256];
    threadgroup int sm_itop[8][8];
    threadgroup float sm_vtop[8][8];
    threadgroup int sm_wa[8];
    threadgroup int sm_wo[8];
    atomic_store_explicit(&s_cnt[tid], 0, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (int t = int(wid); t < p.b_cnt; t += 8) {
        const device float* lr = logits + ulong(t) * ulong(p.n_exp);
        float s0 = (int(lane) + 0 < p.n_exp) ? lr[lane + 0] : -1e30f;
        float s1 = (int(lane) + 32 < p.n_exp) ? lr[lane + 32] : -1e30f;
        float s2 = (int(lane) + 64 < p.n_exp) ? lr[lane + 64] : -1e30f;
        float s3 = (int(lane) + 96 < p.n_exp) ? lr[lane + 96] : -1e30f;
        float s4 = (int(lane) + 128 < p.n_exp) ? lr[lane + 128] : -1e30f;
        float s5 = (int(lane) + 160 < p.n_exp) ? lr[lane + 160] : -1e30f;
        float s6 = (int(lane) + 192 < p.n_exp) ? lr[lane + 192] : -1e30f;
        float s7 = (int(lane) + 224 < p.n_exp) ? lr[lane + 224] : -1e30f;
        for (int k = 0; k < p.topk; ++k) {
            float lv = s0; int li = int(lane);
            if (s1 > lv) { lv = s1; li = int(lane) + 32; }
            if (s2 > lv) { lv = s2; li = int(lane) + 64; }
            if (s3 > lv) { lv = s3; li = int(lane) + 96; }
            if (s4 > lv) { lv = s4; li = int(lane) + 128; }
            if (s5 > lv) { lv = s5; li = int(lane) + 160; }
            if (s6 > lv) { lv = s6; li = int(lane) + 192; }
            if (s7 > lv) { lv = s7; li = int(lane) + 224; }
            float bv = lv; int bi = li;
            for (ushort off = 16; off > 0; off >>= 1) {
                float ov = simd_shuffle_xor(bv, off);
                int oi = simd_shuffle_xor(bi, off);
                if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
            }
            if (int(lane) == (bi & 31)) {
                int wj = bi >> 5;
                if (wj == 0) s0 = -1e30f;
                else if (wj == 1) s1 = -1e30f;
                else if (wj == 2) s2 = -1e30f;
                else if (wj == 3) s3 = -1e30f;
                else if (wj == 4) s4 = -1e30f;
                else if (wj == 5) s5 = -1e30f;
                else if (wj == 6) s6 = -1e30f;
                else if (wj == 7) s7 = -1e30f;
            }
            if (lane == 0) {
                sm_itop[wid][k] = bi;
                sm_vtop[wid][k] = bv;
                if (bi >= 0 && bi < p.n_exp) {
                    atomic_fetch_add_explicit(&s_cnt[bi], 1, memory_order_relaxed);
                }
            }
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
        float m0 = sm_vtop[wid][0];
        float ev = (int(lane) < p.topk) ? exp(sm_vtop[wid][lane] - m0) : 0.0f;
        float ssum = ev;
        for (ushort off = 4; off > 0; off >>= 1) ssum += simd_shuffle_xor(ssum, off);
        float inv = (ssum > 0.0f) ? (p.scale / ssum) : p.scale;
        if (int(lane) < p.topk) {
            ulong ob = ulong(t) * ulong(p.topk) + ulong(lane);
            d_itop[ob] = sm_itop[wid][lane];
            d_wtop[ob] = ev * inv;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    int c = (int(tid) < p.n_exp) ? atomic_load_explicit(&s_cnt[tid], memory_order_relaxed) : 0;
    int act = (c > 0) ? 1 : 0;
    int p_act = act;
    int p_off = c;
    for (ushort off = 1; off < 32; off <<= 1) {
        int va = simd_shuffle_up(p_act, off);
        int vo = simd_shuffle_up(p_off, off);
        if (lane >= off) { p_act += va; p_off += vo; }
    }
    if (lane == 31) {
        sm_wa[wid] = p_act;
        sm_wo[wid] = p_off;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0) {
        int sa = 0;
        int so = 0;
        for (int w = 0; w < 8; ++w) {
            int ta = sm_wa[w];
            int to = sm_wo[w];
            sm_wa[w] = sa;
            sm_wo[w] = so;
            sa += ta;
            so += to;
        }
        d_exp_offsets[sa] = so;
        d_n_act[0] = sa;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (act != 0) {
        int na_i = sm_wa[wid] + p_act - 1;
        int of_i = sm_wo[wid] + p_off - c;
        d_act_exps[na_i] = int(tid);
        d_exp_offsets[na_i] = of_i;
        atomic_store_explicit(&s_pos[tid], of_i, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);
    int total_pairs = p.b_cnt * p.topk;
    if (p.b_cnt <= 8) {
        if (int(tid) < total_pairs) {
            int t = int(tid) / p.topk;
            int k = int(tid) - t * p.topk;
            int e = sm_itop[t][k];
            if (e >= 0 && e < p.n_exp) {
                int dst = atomic_fetch_add_explicit(&s_pos[e], 1, memory_order_relaxed);
                d_exp_pairs[dst] = int(tid);
            }
        }
    } else {
        for (int pr = int(tid); pr < total_pairs; pr += 256) {
            int e = d_itop[pr];
            if (e >= 0 && e < p.n_exp) {
                int dst = atomic_fetch_add_explicit(&s_pos[e], 1, memory_order_relaxed);
                d_exp_pairs[dst] = pr;
            }
        }
    }
}

kernel void mtl_llm_moe_gu_act_q4_0(
    const device uchar* w_gate_exps [[buffer(0)]],
    const device uchar* w_up_exps [[buffer(1)]],
    const device q8_1_blk* xq [[buffer(2)]],
    const device int* d_itop [[buffer(3)]],
    device q8_1_blk* act_q8 [[buffer(4)]],
    constant Q4hcMoeGuParams& p [[buffer(5)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    int n_tile = int(tgid.x);
    int pair = int(tgid.y);
    int row_base = n_tile * 32;
    if (row_base >= p.n_ff || pair >= p.b_cnt * p.topk) return;
    int tok = pair / p.topk;
    int eid = d_itop[pair];
    int nblk = p.k_dim >> 5;
    ulong rbytes = q4_soa_row_bytes(nblk);
    ulong ebytes = ulong(p.n_ff) * rbytes;
    const device uchar* wg = w_gate_exps + ulong(eid) * ebytes;
    const device uchar* wu = w_up_exps + ulong(eid) * ebytes;
    const device q8_1_blk* xqt = xq + ulong(tok) * ulong(nblk);
    threadgroup q8_1_blk smx[128];
    bool use_smx = (nblk <= 128);
    if (use_smx && int(tid) < nblk) smx[tid] = xqt[tid];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float ag[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float au[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    for (int bi = int(lane); bi < nblk; bi += 32) {
        q8_1_blk xb = use_smx ? smx[bi] : xqt[bi];
        for (int j = 0; j < 4; ++j) {
            int rc = min(row_base + int(sg) * 4 + j, p.n_ff - 1);
            ulong off = ulong(rc) * rbytes;
            uint4 gv = reinterpret_cast<const device uint4*>(wg + off)[bi];
            float gd = float(reinterpret_cast<const device half*>(wg + off + ulong(nblk) * 16ul)[bi]);
            uint4 uv = reinterpret_cast<const device uint4*>(wu + off)[bi];
            float ud = float(reinterpret_cast<const device half*>(wu + off + ulong(nblk) * 16ul)[bi]);
            ag[j] += qm_mtl_dot_q4_u4(gv, gd, xb);
            au[j] += qm_mtl_dot_q4_u4(uv, ud, xb);
        }
    }
    threadgroup float sm_g[32];
    threadgroup float sm_u[32];
    float sgv = qwen4_lane_sum4(ag[0], ag[1], ag[2], ag[3], lane);
    float suv = qwen4_lane_sum4(au[0], au[1], au[2], au[3], lane);
    if (lane < 4u) {
        sm_g[int(sg) * 4 + int(lane)] = sgv;
        sm_u[int(sg) * 4 + int(lane)] = suv;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid < 32) {
        float g = sm_g[tid];
        float u = sm_u[tid];
        float yv;
        if (p.act_kind == 3) {
            float gc = min(g, 10.0f);
            float uc = clamp(u, -10.0f, 10.0f);
            yv = (gc / (1.0f + exp(-gc))) * uc;
        } else if (p.act_kind == 1) {
            yv = 0.5f * g * (1.0f + tanh(0.7978845608f * (g + 0.044715f * g * g * g))) * u;
        } else {
            yv = (g / (1.0f + exp(-g))) * u;
        }
        float y = (row_base + int(tid) < p.n_ff) ? yv : 0.0f;
        float amax = simd_max(fabs(y));
        float d = amax / 127.0f;
        float inv_q = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
        int qi = clamp(int(rint(y * inv_q)), -127, 127);
        int qsum = simd_sum(qi);
        device q8_1_blk* dst = act_q8 + ulong(pair) * ulong(p.n_ff >> 5) + ulong(n_tile);
        reinterpret_cast<device char*>(dst->q)[tid] = char(qi);
        if (tid == 0) {
            dst->d = d;
            dst->s = qsum;
        }
    }
}

kernel void mtl_llm_moe_dn_q4_0(
    const device uchar* w_down_exps [[buffer(0)]],
    const device q8_1_blk* act_q8 [[buffer(1)]],
    const device int* d_itop [[buffer(2)]],
    const device float* d_wtop [[buffer(3)]],
    device float* out_f32 [[buffer(4)]],
    constant Q4hcMoeDnParams& p [[buffer(5)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    int tok = int(tgid.y);
    if (tok >= p.b_cnt) return;
    int nblk = p.n_ff >> 5;
    ulong rbytes = q4_soa_row_bytes(nblk);
    ulong ebytes = ulong(p.n_embd) * rbytes;
    if (nblk <= 16) {
        threadgroup q8_1_blk sm_act[16 * 16];
        threadgroup int sm_eid[16];
        threadgroup float sm_wt[16];
        bool use_sm = (p.topk <= 16);
        if (use_sm) {
            if (int(tid) < p.topk) {
                int pair = tok * p.topk + int(tid);
                sm_eid[tid] = d_itop[pair];
                sm_wt[tid] = d_wtop[pair];
            }
            int tot_b = p.topk * nblk;
            const device q8_1_blk* xbase = act_q8 + ulong(tok * p.topk) * ulong(nblk);
            for (int i = int(tid); i < tot_b; i += 256) sm_act[i] = xbase[i];
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        int half_id = int(lane >> 4);
        int hl = int(lane & 15);
        int row = int(tgid.x) * 16 + int(sg) * 2 + half_id;
        if (row >= p.n_embd) return;
        float total = 0.0f;
        for (int s = 0; s < p.topk; ++s) {
            int pair = tok * p.topk + s;
            int eid = use_sm ? sm_eid[s] : d_itop[pair];
            float wt = use_sm ? sm_wt[s] : d_wtop[pair];
            float acc = 0.0f;
            if (hl < nblk) {
                const device uchar* wr = w_down_exps + ulong(eid) * ebytes + ulong(row) * rbytes;
                uint4 wv = reinterpret_cast<const device uint4*>(wr)[hl];
                float wdv = float(reinterpret_cast<const device half*>(wr + ulong(nblk) * 16ul)[hl]);
                q8_1_blk xb = use_sm ? sm_act[s * nblk + hl] : act_q8[ulong(pair) * ulong(nblk) + ulong(hl)];
                acc = qm_mtl_dot_q4_u4(wv, wdv, xb);
            }
            for (ushort off = 8; off > 0; off >>= 1) acc += simd_shuffle_xor(acc, off);
            total += wt * acc;
        }
        if (hl == 0) out_f32[ulong(tok) * ulong(p.n_embd) + ulong(row)] = total;
        return;
    }
    int row = int(tgid.x) * 8 + int(sg);
    if (row >= p.n_embd) return;
    float total = 0.0f;
    for (int s = 0; s < p.topk; ++s) {
        int pair = tok * p.topk + s;
        int eid = d_itop[pair];
        float wt = d_wtop[pair];
        const device uchar* wr = w_down_exps + ulong(eid) * ebytes + ulong(row) * rbytes;
        const device half* wd = reinterpret_cast<const device half*>(wr + ulong(nblk) * 16ul);
        const device q8_1_blk* xq = act_q8 + ulong(pair) * ulong(nblk);
        float acc = 0.0f;
        for (int bi = int(lane); bi < nblk; bi += 32) {
            acc += qm_mtl_dot_q4_soa(wr + ulong(bi) * 16ul, wd[bi], xq[bi]);
        }
        total += wt * simd_sum(acc);
    }
    if (lane == 0) out_f32[ulong(tok) * ulong(p.n_embd) + ulong(row)] = total;
}

kernel void mtl_flux_adaln_mod_q8(
    const device float* x [[buffer(0)]],
    const device float* mod_vec [[buffer(1)]],
    device float* y [[buffer(2)]],
    device q8_1_blk* q8_out [[buffer(3)]],
    constant FluxAdalnQ8Params& p [[buffer(4)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    int row = int(tgid);
    if (row >= p.seq_len) return;
    const device float* xr = x + ulong(row) * ulong(p.dim);
    device float* yr = y + ulong(row) * ulong(p.dim);
    threadgroup float sm[8];
    int no_shift = (p.mode == 2);
    int shift_off = (p.mode == 0) ? 0 : p.dim;
    int scale_off = (p.mode == 0) ? p.dim : 0;
    float s = 0.0f;
    for (int i = int(tid); i < p.dim; i += 256) s += xr[i];
    s = simd_sum(s);
    if (lane == 0) sm[sg] = s;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0) {
        float tot = 0.0f;
        for (int w = 0; w < 8; ++w) tot += sm[w];
        sm[0] = tot / float(p.dim);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float mean = sm[0];
    float var = 0.0f;
    for (int i = int(tid); i < p.dim; i += 256) {
        float d = xr[i] - mean;
        var = fma(d, d, var);
    }
    var = simd_sum(var);
    if (lane == 0) sm[sg] = var;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0) {
        float tot = 0.0f;
        for (int w = 0; w < 8; ++w) tot += sm[w];
        sm[0] = rsqrt(tot / float(p.dim) + p.eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float inv = sm[0];
    for (int i = int(tid); i < p.dim; i += 256) {
        float sc = mod_vec[scale_off + i];
        float sh = no_shift ? 0.0f : mod_vec[shift_off + i];
        yr[i] = fma((xr[i] - mean) * inv, 1.0f + sc, sh);
    }
    (void)q8_out;
}

struct MtpPreFcParams {
    int n_embd;
    int b_cnt;
    float eps;
    float offset;
};

struct SituMulParams {
    int n;
    float beta;
};

struct SampleTopkParams {
    int vocab;
    int b_cnt;
    float temp;
    int top_k;
    float top_p;
    float min_p;
    ulong seed;
};

kernel void mtl_llm_mtp_pre_fc(
    const device float* emb [[buffer(0)]],
    const device float* hid [[buffer(1)]],
    const device float* w_emb [[buffer(2)]],
    const device float* w_hid [[buffer(3)]],
    device float* out_concat [[buffer(4)]],
    constant MtpPreFcParams& p [[buffer(5)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    int branch = int(tgid.x);
    int tok = int(tgid.y);
    if (tok >= p.b_cnt) return;
    const device float* src = (branch == 0 ? emb : hid) + ulong(tok) * ulong(p.n_embd);
    const device float* w = (branch == 0 ? w_emb : w_hid);
    device float* dst = out_concat + (ulong(tok) * 2ul + ulong(branch)) * ulong(p.n_embd);
    threadgroup float sm[8];
    float ss = 0.0f;
    for (int i = int(tid); i < p.n_embd; i += 256) {
        float v = src[i];
        ss = fma(v, v, ss);
    }
    ss = simd_sum(ss);
    if (lane == 0) sm[sg] = ss;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0) {
        float tot = 0.0f;
        for (int k = 0; k < 8; ++k) tot += sm[k];
        sm[0] = rsqrt(tot / float(p.n_embd) + p.eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float inv = sm[0];
    for (int i = int(tid); i < p.n_embd; i += 256) {
        dst[i] = src[i] * inv * (w[i] + p.offset);
    }
}

kernel void mtl_llm_situ_mul(
    const device float* gate [[buffer(0)]],
    const device float* up [[buffer(1)]],
    device float* out [[buffer(2)]],
    constant SituMulParams& p [[buffer(3)]],
    uint gid [[thread_position_in_grid]]
) {
    int i = int(gid);
    if (i < p.n) {
        float g = gate[i];
        float s = g / (1.0f + exp(-p.beta * g));
        out[i] = s * up[i];
    }
}

kernel void mtl_llm_sample_topk_topp(
    const device float* logits [[buffer(0)]],
    device int* d_out_tok [[buffer(1)]],
    constant SampleTopkParams& p [[buffer(2)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    int row = int(tgid);
    if (row >= p.b_cnt) return;
    const device float* row_l = logits + ulong(row) * ulong(p.vocab);
    threadgroup float cand_v[1024];
    threadgroup int cand_i[1024];
    threadgroup float top_v[64];
    threadgroup int top_i[64];
    threadgroup float red_v[8];
    threadgroup int red_i[8];

    int v_lim = (p.vocab == 248320) ? 248077 : p.vocab;
    if (p.temp <= 1e-5f) {
        float bv = -1e30f;
        int bi = 0;
        for (int i = int(tid); i < v_lim; i += 256) {
            float v = row_l[i];
            if (v > bv) {
                bv = v;
                bi = i;
            }
        }
        for (ushort off = 16; off > 0; off >>= 1) {
            float ov = simd_shuffle_xor(bv, off);
            int oi = simd_shuffle_xor(bi, off);
            if (ov > bv || (ov == bv && oi < bi)) {
                bv = ov;
                bi = oi;
            }
        }
        if (lane == 0) {
            red_v[sg] = bv;
            red_i[sg] = bi;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid == 0) {
            float fv = red_v[0];
            int fi = red_i[0];
            for (int w = 1; w < 8; ++w) {
                if (red_v[w] > fv || (red_v[w] == fv && red_i[w] < fi)) {
                    fv = red_v[w];
                    fi = red_i[w];
                }
            }
            d_out_tok[row] = fi;
        }
        return;
    }

    float tv[4] = {-1e30f, -1e30f, -1e30f, -1e30f};
    int ti[4] = {0, 0, 0, 0};
    for (int i = int(tid); i < v_lim; i += 256) {
        float v = row_l[i];
        if (v > tv[3]) {
            int pos = 3;
            while (pos > 0 && v > tv[pos - 1]) {
                tv[pos] = tv[pos - 1];
                ti[pos] = ti[pos - 1];
                --pos;
            }
            tv[pos] = v;
            ti[pos] = i;
        }
    }
    for (int j = 0; j < 4; ++j) {
        cand_v[tid * 4 + j] = tv[j];
        cand_i[tid * 4 + j] = ti[j];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    int k_eff = (p.top_k > 0 && p.top_k <= 64) ? p.top_k : 64;
    if (k_eff > p.vocab) k_eff = p.vocab;
    for (int r = 0; r < k_eff; ++r) {
        float bv = -1e30f;
        int bslot = -1;
        for (int c = int(tid); c < 1024; c += 256) {
            float v = cand_v[c];
            if (v > bv) {
                bv = v;
                bslot = c;
            }
        }
        for (ushort off = 16; off > 0; off >>= 1) {
            float ov = simd_shuffle_xor(bv, off);
            int os = simd_shuffle_xor(bslot, off);
            if (ov > bv) {
                bv = ov;
                bslot = os;
            }
        }
        if (lane == 0) {
            red_v[sg] = bv;
            red_i[sg] = bslot;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid == 0) {
            float fv = red_v[0];
            int fs = red_i[0];
            for (int w = 1; w < 8; ++w) {
                if (red_v[w] > fv) {
                    fv = red_v[w];
                    fs = red_i[w];
                }
            }
            top_v[r] = fv;
            top_i[r] = (fs >= 0) ? cand_i[fs] : 0;
            if (fs >= 0) cand_v[fs] = -1e30f;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (tid == 0) {
        float inv_t = 1.0f / p.temp;
        float vmax = top_v[0];
        float probs[64];
        float sum_p = 0.0f;
        for (int r = 0; r < k_eff; ++r) {
            float pr = exp((top_v[r] - vmax) * inv_t);
            probs[r] = pr;
            sum_p += pr;
        }
        float inv_sum = (sum_p > 0.0f) ? (1.0f / sum_p) : 1.0f;
        for (int r = 0; r < k_eff; ++r) probs[r] *= inv_sum;
        if (p.min_p > 0.0f) {
            float cut = p.min_p * probs[0];
            for (int r = 1; r < k_eff; ++r) {
                if (probs[r] < cut) probs[r] = 0.0f;
            }
        }
        int keep = k_eff;
        if (p.top_p > 0.0f && p.top_p < 1.0f) {
            float cdf = 0.0f;
            for (int r = 0; r < k_eff; ++r) {
                cdf += probs[r];
                if (cdf >= p.top_p) {
                    keep = r + 1;
                    break;
                }
            }
        }
        ulong row_seed = p.seed ^ (ulong(row) * 0x9e3779b97f4a7c15ul);
        float best_score = -1.0f;
        int chosen = top_i[0];
        for (int r = 0; r < keep; ++r) {
            if (probs[r] <= 0.0f) continue;
            ulong z = (row_seed ^ (ulong(uint(top_i[r])) * 0xbf58476d1ce4e5b9ul)) + 0x9e3779b97f4a7c15ul;
            z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ul;
            z = (z ^ (z >> 27)) * 0x94d049bb133111ebul;
            z = z ^ (z >> 31);
            float u = clamp(float(z >> 40) * (1.0f / 16777216.0f), 1e-7f, 1.0f - 1e-7f);
            float sc = probs[r] / (-log(u));
            if (sc > best_score) {
                best_score = sc;
                chosen = top_i[r];
            }
        }
        d_out_tok[row] = chosen;
    }
}

struct MoeGroupParams {
    int n_exp;
    int total_pairs;
};

struct MoeGuGroupedParams {
    int n_ff;
    int k_dim;
    int topk;
    int act_kind;
};

struct MoeDnGroupedParams {
    int n_embd;
    int n_ff;
    int topk;
};

kernel void mtl_llm_moe_group_experts(
    const device int* d_itop [[buffer(0)]],
    device int* d_act_exps [[buffer(1)]],
    device int* d_exp_offsets [[buffer(2)]],
    device int* d_exp_pairs [[buffer(3)]],
    device int* d_n_act [[buffer(4)]],
    constant MoeGroupParams& p [[buffer(5)]],
    uint tid [[thread_index_in_threadgroup]]
) {
    threadgroup atomic_int s_cnt[1024];
    threadgroup atomic_int s_pos[1024];
    for (int i = int(tid); i < p.n_exp; i += 256) {
        atomic_store_explicit(&s_cnt[i], 0, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (int pr = int(tid); pr < p.total_pairs; pr += 256) {
        int e = d_itop[pr];
        if (e >= 0 && e < p.n_exp) {
            atomic_fetch_add_explicit(&s_cnt[e], 1, memory_order_relaxed);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (p.n_exp <= 256) {
        uint wid = tid >> 5;
        uint lane = tid & 31u;
        int c = (int(tid) < p.n_exp) ? atomic_load_explicit(&s_cnt[tid], memory_order_relaxed) : 0;
        int act = (c > 0) ? 1 : 0;
        int p_act = simd_prefix_inclusive_sum(act);
        int p_off = simd_prefix_inclusive_sum(c);
        threadgroup int sm_wa[8];
        threadgroup int sm_wo[8];
        if (lane == 31u) { sm_wa[wid] = p_act; sm_wo[wid] = p_off; }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid == 0) {
            int sa = 0, so = 0;
            for (int w = 0; w < 8; ++w) {
                int ta = sm_wa[w], to = sm_wo[w];
                sm_wa[w] = sa; sm_wo[w] = so;
                sa += ta; so += to;
            }
            d_exp_offsets[sa] = so;
            d_n_act[0] = sa;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (act != 0) {
            int na_i = sm_wa[wid] + p_act - 1;
            int of_i = sm_wo[wid] + p_off - c;
            d_act_exps[na_i] = int(tid);
            d_exp_offsets[na_i] = of_i;
            atomic_store_explicit(&s_pos[tid], of_i, memory_order_relaxed);
        }
    } else if (tid == 0) {
        int na = 0;
        int off = 0;
        for (int e = 0; e < p.n_exp; ++e) {
            int c = atomic_load_explicit(&s_cnt[e], memory_order_relaxed);
            if (c > 0) {
                d_act_exps[na] = e;
                d_exp_offsets[na] = off;
                atomic_store_explicit(&s_pos[e], off, memory_order_relaxed);
                off += c;
                na += 1;
            }
        }
        d_exp_offsets[na] = off;
        d_n_act[0] = na;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (int pr = int(tid); pr < p.total_pairs; pr += 256) {
        int e = d_itop[pr];
        if (e >= 0 && e < p.n_exp) {
            int dst = atomic_fetch_add_explicit(&s_pos[e], 1, memory_order_relaxed);
            d_exp_pairs[dst] = pr;
        }
    }
}

kernel void mtl_llm_moe_group_experts_1024(
    const device int* d_itop [[buffer(0)]],
    device int* d_act_exps [[buffer(1)]],
    device int* d_exp_offsets [[buffer(2)]],
    device int* d_exp_pairs [[buffer(3)]],
    device int* d_n_act [[buffer(4)]],
    constant MoeGroupParams& p [[buffer(5)]],
    uint tid [[thread_index_in_threadgroup]]
) {
    threadgroup atomic_int s_cnt[256];
    threadgroup atomic_int s_pos[256];
    if (tid < 256u) {
        atomic_store_explicit(&s_cnt[tid], 0, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (int pr = int(tid); pr < p.total_pairs; pr += 1024) {
        int e = d_itop[pr];
        if (e >= 0 && e < p.n_exp) {
            atomic_fetch_add_explicit(&s_cnt[e], 1, memory_order_relaxed);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    threadgroup int sm_wa[8];
    threadgroup int sm_wo[8];
    if (tid < 256u) {
        uint wid = tid >> 5;
        uint lane = tid & 31u;
        int c = (int(tid) < p.n_exp) ? atomic_load_explicit(&s_cnt[tid], memory_order_relaxed) : 0;
        int act = (c > 0) ? 1 : 0;
        int p_act = simd_prefix_inclusive_sum(act);
        int p_off = simd_prefix_inclusive_sum(c);
        if (lane == 31u) { sm_wa[wid] = p_act; sm_wo[wid] = p_off; }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
        int sa = 0, so = 0;
        for (int w = 0; w < 8; ++w) {
            int ta = sm_wa[w], to = sm_wo[w];
            sm_wa[w] = sa; sm_wo[w] = so;
            sa += ta; so += to;
        }
        d_exp_offsets[sa] = so;
        d_n_act[0] = sa;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid < 256u) {
        uint wid = tid >> 5;
        int c = (int(tid) < p.n_exp) ? atomic_load_explicit(&s_cnt[tid], memory_order_relaxed) : 0;
        int act = (c > 0) ? 1 : 0;
        int p_act = simd_prefix_inclusive_sum(act);
        int p_off = simd_prefix_inclusive_sum(c);
        if (act != 0) {
            int na_i = sm_wa[wid] + p_act - 1;
            int of_i = sm_wo[wid] + p_off - c;
            d_act_exps[na_i] = int(tid);
            d_exp_offsets[na_i] = of_i;
            atomic_store_explicit(&s_pos[tid], of_i, memory_order_relaxed);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (int pr = int(tid); pr < p.total_pairs; pr += 1024) {
        int e = d_itop[pr];
        if (e >= 0 && e < p.n_exp) {
            int dst = atomic_fetch_add_explicit(&s_pos[e], 1, memory_order_relaxed);
            d_exp_pairs[dst] = pr;
        }
    }
}

kernel void mtl_llm_moe_gu_act_grouped_q4_0(
    const device uchar* w_gate_exps [[buffer(0)]],
    const device uchar* w_up_exps [[buffer(1)]],
    const device q8_1_blk* xq [[buffer(2)]],
    const device int* d_act_exps [[buffer(3)]],
    const device int* d_exp_offsets [[buffer(4)]],
    const device int* d_exp_pairs [[buffer(5)]],
    const device int* d_n_act [[buffer(6)]],
    device q8_1_blk* act_q8 [[buffer(7)]],
    constant MoeGuGroupedParams& p [[buffer(8)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    int n_tile = int(tgid.x);
    int ai = int(tgid.y);
    int row_base = n_tile * 32;
    if (row_base >= p.n_ff || ai >= d_n_act[0]) return;
    int eid = d_act_exps[ai];
    int p0 = d_exp_offsets[ai];
    int p1 = d_exp_offsets[ai + 1];
    int nblk = p.k_dim >> 5;
    int ff_nblk = p.n_ff >> 5;
    ulong rbytes = q4_soa_row_bytes(nblk);
    ulong ebytes = ulong(p.n_ff) * rbytes;
    const device uchar* wg = w_gate_exps + ulong(eid) * ebytes;
    const device uchar* wu = w_up_exps + ulong(eid) * ebytes;
    const device uint4* gq[4];
    const device half* gd[4];
    const device uint4* uq[4];
    const device half* ud[4];
    for (int j = 0; j < 4; ++j) {
        int rc = min(row_base + int(sg) * 4 + j, p.n_ff - 1);
        ulong off = ulong(rc) * rbytes;
        gq[j] = reinterpret_cast<const device uint4*>(wg + off);
        gd[j] = reinterpret_cast<const device half*>(wg + off + ulong(nblk) * 16ul);
        uq[j] = reinterpret_cast<const device uint4*>(wu + off);
        ud[j] = reinterpret_cast<const device half*>(wu + off + ulong(nblk) * 16ul);
    }
    threadgroup float sm_g[2][32];
    threadgroup float sm_u[2][32];
    threadgroup q8_1_blk sm_x0[64];
    threadgroup q8_1_blk sm_x1[64];
    bool use_smx = (nblk <= 64);
    uint tid_g = sg * 32u + lane;
    for (int cur = p0; cur < p1; cur += 2) {
        int pr0 = d_exp_pairs[cur];
        int tok0 = pr0 / p.topk;
        bool has1 = (cur + 1 < p1);
        int pr1 = has1 ? d_exp_pairs[cur + 1] : pr0;
        int tok1 = pr1 / p.topk;
        if (use_smx) {
            if (int(tid_g) < nblk) sm_x0[tid_g] = xq[ulong(tok0) * ulong(nblk) + ulong(tid_g)];
            if (has1 && int(tid_g) >= 64 && int(tid_g) < 64 + nblk) sm_x1[tid_g - 64u] = xq[ulong(tok1) * ulong(nblk) + ulong(tid_g - 64u)];
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        float ag0[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        float au0[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        float ag1[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        float au1[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        for (int bi = int(lane); bi < nblk; bi += 32) {
            q8_1_blk xb0 = use_smx ? sm_x0[bi] : xq[ulong(tok0) * ulong(nblk) + ulong(bi)];
            q8_1_blk xb1 = has1 ? (use_smx ? sm_x1[bi] : xq[ulong(tok1) * ulong(nblk) + ulong(bi)]) : xb0;
            for (int j = 0; j < 4; ++j) {
                uint4 gv = gq[j][bi];
                float gdv = float(gd[j][bi]);
                uint4 uv = uq[j][bi];
                float udv = float(ud[j][bi]);
                ag0[j] += qm_mtl_dot_q4_u4(gv, gdv, xb0);
                au0[j] += qm_mtl_dot_q4_u4(uv, udv, xb0);
                if (has1) {
                    ag1[j] += qm_mtl_dot_q4_u4(gv, gdv, xb1);
                    au1[j] += qm_mtl_dot_q4_u4(uv, udv, xb1);
                }
            }
        }
        float vg0 = qwen4_lane_sum4(ag0[0], ag0[1], ag0[2], ag0[3], lane);
        float vu0 = qwen4_lane_sum4(au0[0], au0[1], au0[2], au0[3], lane);
        if (lane < 4u) {
            sm_g[0][int(sg) * 4 + int(lane)] = vg0;
            sm_u[0][int(sg) * 4 + int(lane)] = vu0;
        }
        if (has1) {
            float vg1 = qwen4_lane_sum4(ag1[0], ag1[1], ag1[2], ag1[3], lane);
            float vu1 = qwen4_lane_sum4(au1[0], au1[1], au1[2], au1[3], lane);
            if (lane < 4u) {
                sm_g[1][int(sg) * 4 + int(lane)] = vg1;
                sm_u[1][int(sg) * 4 + int(lane)] = vu1;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        int cnt = has1 ? 2 : 1;
        if (int(sg) < cnt) {
            float g = sm_g[sg][lane];
            float u = sm_u[sg][lane];
            float yv;
            if (p.act_kind == 3) {
                float gc = min(g, 10.0f);
                float uc = clamp(u, -10.0f, 10.0f);
                yv = (gc / (1.0f + exp(-gc))) * uc;
            } else if (p.act_kind == 1) {
                yv = 0.5f * g * (1.0f + tanh(0.7978845608f * (g + 0.044715f * g * g * g))) * u;
            } else {
                yv = (g / (1.0f + exp(-g))) * u;
            }
            float y = (row_base + int(lane) < p.n_ff) ? yv : 0.0f;
            float amax = simd_max(fabs(y));
            float d = amax / 127.0f;
            float inv = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
            int q = clamp(int(rint(y * inv)), -127, 127);
            int qs = simd_sum(q);
            int pr = (sg == 0) ? pr0 : pr1;
            device q8_1_blk* dst = act_q8 + ulong(pr) * ulong(ff_nblk) + ulong(n_tile);
            reinterpret_cast<device char*>(dst->q)[lane] = char(q);
            if (lane == 0) { dst->d = d; dst->s = qs; }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

kernel void mtl_llm_moe_gu_act_grouped_sg_q4_0(
    const device uchar* w_gate_exps [[buffer(0)]],
    const device uchar* w_up_exps [[buffer(1)]],
    const device q8_1_blk* xq [[buffer(2)]],
    const device int* d_act_exps [[buffer(3)]],
    const device int* d_exp_offsets [[buffer(4)]],
    const device int* d_exp_pairs [[buffer(5)]],
    const device int* d_n_act [[buffer(6)]],
    device q8_1_blk* act_q8 [[buffer(7)]],
    constant MoeGuGroupedParams& p [[buffer(8)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    int n_tile = int(tgid.x);
    int ai = int(tgid.y);
    int row_base = n_tile * 32;
    if (row_base >= p.n_ff || ai >= d_n_act[0]) return;
    int eid = d_act_exps[ai];
    int p0 = d_exp_offsets[ai];
    int p1 = d_exp_offsets[ai + 1];
    if (p0 >= p1) return;
    int nblk = p.k_dim >> 5;
    int ff_nblk = p.n_ff >> 5;
    ulong rbytes = q4_soa_row_bytes(nblk);
    ulong ebytes = ulong(p.n_ff) * rbytes;
    const device uchar* wg = w_gate_exps + ulong(eid) * ebytes;
    const device uchar* wu = w_up_exps + ulong(eid) * ebytes;
    threadgroup half smA[16][72];
    threadgroup half smWg[32][72];
    threadgroup half smWu[32][72];
    threadgroup int sm_pair[16];
    threadgroup int sm_tok[16];
    int is_up = int(sg >> 1);
    uint sg_n = (sg & 1u) * 16u;
    int am = int(tid >> 3);
    int abk = int((tid >> 2) & 1u);
    int aq2 = int(tid & 3u);
    int wr = int((tid & 63u) >> 1);
    int wbk = int(tid & 1u);
    const device uchar* wrow = (row_base + wr < p.n_ff) ? ((tid < 64u ? wg : wu) + ulong(row_base + wr) * rbytes) : nullptr;
    for (int cur = p0; cur < p1; cur += 16) {
        int cnt = min(16, p1 - cur);
        if (tid < 16u) {
            int pr = (int(tid) < cnt) ? d_exp_pairs[cur + int(tid)] : d_exp_pairs[cur];
            sm_pair[tid] = pr;
            sm_tok[tid] = pr / p.topk;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        simdgroup_float8x8 c00(0.0f), c01(0.0f), c10(0.0f), c11(0.0f);
        for (int b0 = 0; b0 < nblk; b0 += 2) {
            int ba = b0 + abk;
            threadgroup half4* da = reinterpret_cast<threadgroup half4*>(&smA[am][abk * 32 + aq2 * 8]);
            if (am < cnt && ba < nblk) {
                const device q8_1_blk& xb = xq[ulong(sm_tok[am]) * ulong(nblk) + ulong(ba)];
                half hd = half(xb.d * (1.0f / 256.0f));
                da[0] = half4(xb.q[aq2 * 2 + 0]) * hd;
                da[1] = half4(xb.q[aq2 * 2 + 1]) * hd;
            } else {
                da[0] = half4(0.0h);
                da[1] = half4(0.0h);
            }
            int bw = b0 + wbk;
            threadgroup half4* db = reinterpret_cast<threadgroup half4*>(tid < 64u ? &smWg[wr][wbk * 32] : &smWu[wr][wbk * 32]);
            if (wrow != nullptr && bw < nblk) q4_dequant_to_half4(wrow, nblk, bw, db);
            else { for (int j = 0; j < 8; ++j) db[j] = half4(0.0h); }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            threadgroup half (*smW)[72] = is_up ? smWu : smWg;
            for (int kk = 0; kk < 64; kk += 8) {
                simdgroup_half8x8 a0, b0m, b1m;
                simdgroup_load(a0, &smA[0][kk], 72);
                simdgroup_load(b0m, &smW[sg_n][kk], 72, ulong2(0), true);
                simdgroup_load(b1m, &smW[sg_n + 8u][kk], 72, ulong2(0), true);
                simdgroup_multiply_accumulate(c00, a0, b0m, c00);
                simdgroup_multiply_accumulate(c01, a0, b1m, c01);
                if (cnt > 8) {
                    simdgroup_half8x8 a1;
                    simdgroup_load(a1, &smA[8][kk], 72);
                    simdgroup_multiply_accumulate(c10, a1, b0m, c10);
                    simdgroup_multiply_accumulate(c11, a1, b1m, c11);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        threadgroup float* sm_g = reinterpret_cast<threadgroup float*>(&smWg[0][0]);
        threadgroup float* sm_u = reinterpret_cast<threadgroup float*>(&smWu[0][0]);
        threadgroup float* smOut = is_up ? sm_u : sm_g;
        simdgroup_store(c00, smOut + sg_n, 32);
        simdgroup_store(c01, smOut + sg_n + 8u, 32);
        if (cnt > 8) {
            simdgroup_store(c10, smOut + 8u * 32u + sg_n, 32);
            simdgroup_store(c11, smOut + 8u * 32u + sg_n + 8u, 32);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (int m = int(sg); m < cnt; m += 4) {
            float g = sm_g[m * 32 + int(lane)] * 256.0f;
            float u = sm_u[m * 32 + int(lane)] * 256.0f;
            float yv;
            if (p.act_kind == 3) {
                float gc = min(g, 10.0f);
                float uc = clamp(u, -10.0f, 10.0f);
                yv = (gc / (1.0f + exp(-gc))) * uc;
            } else if (p.act_kind == 1) {
                yv = 0.5f * g * (1.0f + tanh(0.7978845608f * (g + 0.044715f * g * g * g))) * u;
            } else {
                yv = (g / (1.0f + exp(-g))) * u;
            }
            float y = (row_base + int(lane) < p.n_ff) ? yv : 0.0f;
            float amax = simd_max(fabs(y));
            float d = amax / 127.0f;
            float inv = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
            int q = clamp(int(rint(y * inv)), -127, 127);
            int qs = simd_sum(q);
            device q8_1_blk* dst = act_q8 + ulong(sm_pair[m]) * ulong(ff_nblk) + ulong(n_tile);
            reinterpret_cast<device char*>(dst->q)[lane] = char(q);
            if (lane == 0) { dst->d = d; dst->s = qs; }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

kernel void mtl_llm_moe_dn_grouped_slots_q4_0(
    const device uchar* w_down_exps [[buffer(0)]],
    const device q8_1_blk* act_q8 [[buffer(1)]],
    const device float* d_wtop [[buffer(2)]],
    const device int* d_act_exps [[buffer(3)]],
    const device int* d_exp_offsets [[buffer(4)]],
    const device int* d_exp_pairs [[buffer(5)]],
    const device int* d_n_act [[buffer(6)]],
    device half* slots_f16 [[buffer(7)]],
    constant MoeDnGroupedParams& p [[buffer(8)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    int ai = int(tgid.y);
    if (ai >= d_n_act[0]) return;
    int eid = d_act_exps[ai];
    int p0 = d_exp_offsets[ai];
    int p1 = d_exp_offsets[ai + 1];
    int nblk = p.n_ff >> 5;
    ulong rbytes = q4_soa_row_bytes(nblk);
    ulong ebytes = ulong(p.n_embd) * rbytes;
    if (nblk <= 16) {
        int half_id = int(lane >> 4);
        int hl = int(lane & 15);
        int row = int(tgid.x) * 16 + int(sg) * 2 + half_id;
        if (row >= p.n_embd) return;
        uint4 wv = uint4(0);
        float wdv = 0.0f;
        if (hl < nblk) {
            const device uchar* wr = w_down_exps + ulong(eid) * ebytes + ulong(row) * rbytes;
            wv = reinterpret_cast<const device uint4*>(wr)[hl];
            wdv = float(reinterpret_cast<const device half*>(wr + ulong(nblk) * 16ul)[hl]);
        }
        for (int cur = p0; cur < p1; ++cur) {
            int pr = d_exp_pairs[cur];
            float acc = (hl < nblk) ? qm_mtl_dot_q4_u4(wv, wdv, act_q8[ulong(pr) * ulong(nblk) + ulong(hl)]) : 0.0f;
            for (ushort off = 8; off > 0; off >>= 1) acc += simd_shuffle_xor(acc, off);
            if (hl == 0) slots_f16[ulong(pr) * ulong(p.n_embd) + ulong(row)] = half(d_wtop[pr] * acc);
        }
        return;
    }
    int row = int(tgid.x) * 8 + int(sg);
    if (row >= p.n_embd) return;
    const device uchar* wr = w_down_exps + ulong(eid) * ebytes + ulong(row) * rbytes;
    const device half* wd = reinterpret_cast<const device half*>(wr + ulong(nblk) * 16ul);
    for (int cur = p0; cur < p1; cur += 2) {
        int pr0 = d_exp_pairs[cur];
        bool has1 = (cur + 1 < p1);
        int pr1 = has1 ? d_exp_pairs[cur + 1] : pr0;
        float acc0 = 0.0f, acc1 = 0.0f;
        for (int bi = int(lane); bi < nblk; bi += 32) {
            const device uchar* wp = wr + ulong(bi) * 16ul;
            half wdv = wd[bi];
            acc0 += qm_mtl_dot_q4_soa(wp, wdv, act_q8[ulong(pr0) * ulong(nblk) + ulong(bi)]);
            if (has1) acc1 += qm_mtl_dot_q4_soa(wp, wdv, act_q8[ulong(pr1) * ulong(nblk) + ulong(bi)]);
        }
        float v0 = simd_sum(acc0);
        if (lane == 0) slots_f16[ulong(pr0) * ulong(p.n_embd) + ulong(row)] = half(d_wtop[pr0] * v0);
        if (has1) {
            float v1 = simd_sum(acc1);
            if (lane == 0) slots_f16[ulong(pr1) * ulong(p.n_embd) + ulong(row)] = half(d_wtop[pr1] * v1);
        }
    }
}

kernel void mtl_llm_moe_dn_grouped_sg_slots_q4_0(
    const device uchar* w_down_exps [[buffer(0)]],
    const device q8_1_blk* act_q8 [[buffer(1)]],
    const device float* d_wtop [[buffer(2)]],
    const device int* d_act_exps [[buffer(3)]],
    const device int* d_exp_offsets [[buffer(4)]],
    const device int* d_exp_pairs [[buffer(5)]],
    const device int* d_n_act [[buffer(6)]],
    device half* slots_f16 [[buffer(7)]],
    constant MoeDnGroupedParams& p [[buffer(8)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]]
) {
    int row_base = int(tgid.x) * 64;
    int ai = int(tgid.y);
    if (row_base >= p.n_embd || ai >= d_n_act[0]) return;
    int eid = d_act_exps[ai];
    int p0 = d_exp_offsets[ai];
    int p1 = d_exp_offsets[ai + 1];
    if (p0 >= p1) return;
    int nblk = p.n_ff >> 5;
    ulong rbytes = q4_soa_row_bytes(nblk);
    ulong ebytes = ulong(p.n_embd) * rbytes;
    const device uchar* wd = w_down_exps + ulong(eid) * ebytes;
    threadgroup half smA[16][72];
    threadgroup half smW[64][72];
    threadgroup int sm_pair[16];
    threadgroup float sm_wt[16];
    uint sg_n = sg * 16u;
    int am = int(tid >> 3);
    int abk = int((tid >> 2) & 1u);
    int aq2 = int(tid & 3u);
    int br = int(tid >> 1);
    int bbk = int(tid & 1u);
    const device uchar* wrow = (row_base + br < p.n_embd) ? (wd + ulong(row_base + br) * rbytes) : nullptr;
    for (int cur = p0; cur < p1; cur += 16) {
        int cnt = min(16, p1 - cur);
        if (tid < 16u) {
            int pr = (int(tid) < cnt) ? d_exp_pairs[cur + int(tid)] : d_exp_pairs[cur];
            sm_pair[tid] = pr;
            sm_wt[tid] = (int(tid) < cnt) ? d_wtop[pr] : 0.0f;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        simdgroup_float8x8 c00(0.0f), c01(0.0f), c10(0.0f), c11(0.0f);
        for (int b0 = 0; b0 < nblk; b0 += 2) {
            int ba = b0 + abk;
            threadgroup half4* da = reinterpret_cast<threadgroup half4*>(&smA[am][abk * 32 + aq2 * 8]);
            if (am < cnt && ba < nblk) {
                const device q8_1_blk& xb = act_q8[ulong(sm_pair[am]) * ulong(nblk) + ulong(ba)];
                half hd = half(xb.d * (1.0f / 256.0f));
                da[0] = half4(xb.q[aq2 * 2 + 0]) * hd;
                da[1] = half4(xb.q[aq2 * 2 + 1]) * hd;
            } else {
                da[0] = half4(0.0h);
                da[1] = half4(0.0h);
            }
            int bw = b0 + bbk;
            threadgroup half4* db = reinterpret_cast<threadgroup half4*>(&smW[br][bbk * 32]);
            if (wrow != nullptr && bw < nblk) q4_dequant_to_half4(wrow, nblk, bw, db);
            else { for (int j = 0; j < 8; ++j) db[j] = half4(0.0h); }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            for (int kk = 0; kk < 64; kk += 8) {
                simdgroup_half8x8 a0, b0m, b1m;
                simdgroup_load(a0, &smA[0][kk], 72);
                simdgroup_load(b0m, &smW[sg_n][kk], 72, ulong2(0), true);
                simdgroup_load(b1m, &smW[sg_n + 8u][kk], 72, ulong2(0), true);
                simdgroup_multiply_accumulate(c00, a0, b0m, c00);
                simdgroup_multiply_accumulate(c01, a0, b1m, c01);
                if (cnt > 8) {
                    simdgroup_half8x8 a1;
                    simdgroup_load(a1, &smA[8][kk], 72);
                    simdgroup_multiply_accumulate(c10, a1, b0m, c10);
                    simdgroup_multiply_accumulate(c11, a1, b1m, c11);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        threadgroup float* smC = reinterpret_cast<threadgroup float*>(&smW[0][0]);
        simdgroup_store(c00, smC + sg_n, 64);
        simdgroup_store(c01, smC + sg_n + 8u, 64);
        if (cnt > 8) {
            simdgroup_store(c10, smC + 8u * 64u + sg_n, 64);
            simdgroup_store(c11, smC + 8u * 64u + sg_n + 8u, 64);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (int idx = int(tid); idx < cnt * 64; idx += 128) {
            int m = idx >> 6;
            int c = idx & 63;
            int gr = row_base + c;
            if (gr < p.n_embd) {
                slots_f16[ulong(sm_pair[m]) * ulong(p.n_embd) + ulong(gr)] = half(sm_wt[m] * smC[m * 64 + c] * 256.0f);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

kernel void mtl_gemm_q8_soa_b8_fast(
    const device uchar* W [[buffer(0)]],
    const device q8_1_blk* Xq [[buffer(1)]],
    device float* Y [[buffer(2)]],
    constant GemmParams& p [[buffer(3)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    int n0 = int(tgid.x) * 16;
    int m0 = int(tgid.y) * 8;
    int nblk = p.k >> 5;
    ulong rbytes = q8_soa_row_bytes(nblk);
    threadgroup half smA[8][264];
    threadgroup half smB[16][264];
    uint sg = tid >> 5;
    uint sg_n = (sg & 1u) * 8;
    int kk0 = int(sg >> 1) * 128;
    simdgroup_float8x8 c0(0.0f);
    int r_w = int(tid >> 3);
    int bk_w = int(tid & 7u);
    int gn_w = n0 + r_w;
    const device uint4* qrow = (gn_w < p.n) ? reinterpret_cast<const device uint4*>(W + ulong(gn_w) * rbytes) : nullptr;
    const device half* drow = (gn_w < p.n) ? reinterpret_cast<const device half*>(W + ulong(gn_w) * rbytes + ulong(nblk) * 32ul) : nullptr;
    for (int b0k = 0; b0k < nblk; b0k += 8) {
        if (tid < 64) {
            int gm = int(tid >> 3);
            int bk = int(tid & 7u);
            int b = b0k + bk;
            threadgroup half4* da = reinterpret_cast<threadgroup half4*>(&smA[gm][bk * 32]);
            if (m0 + gm < p.B && b < nblk) {
                q8_1_blk xb = Xq[ulong(m0 + gm) * ulong(nblk) + ulong(b)];
                half hd = half(xb.d);
                for (int j = 0; j < 8; ++j) da[j] = half4(xb.q[j]) * hd;
            } else {
                for (int j = 0; j < 8; ++j) da[j] = half4(0.0h);
            }
        }
        int bw = b0k + bk_w;
        threadgroup half4* db = reinterpret_cast<threadgroup half4*>(&smB[r_w][bk_w * 32]);
        if (qrow != nullptr && bw < nblk) {
            uint4 w0 = qrow[bw * 2], w1 = qrow[bw * 2 + 1];
            half hd = drow[bw];
            db[0] = half4(as_type<char4>(w0.x)) * hd;
            db[1] = half4(as_type<char4>(w0.y)) * hd;
            db[2] = half4(as_type<char4>(w0.z)) * hd;
            db[3] = half4(as_type<char4>(w0.w)) * hd;
            db[4] = half4(as_type<char4>(w1.x)) * hd;
            db[5] = half4(as_type<char4>(w1.y)) * hd;
            db[6] = half4(as_type<char4>(w1.z)) * hd;
            db[7] = half4(as_type<char4>(w1.w)) * hd;
        } else {
            for (int j = 0; j < 8; ++j) db[j] = half4(0.0h);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (int kk = kk0; kk < kk0 + 128; kk += 8) {
            simdgroup_half8x8 a, bm;
            simdgroup_load(a, &smA[0][kk], 264);
            simdgroup_load(bm, &smB[sg_n][kk], 264, ulong2(0), true);
            simdgroup_multiply_accumulate(c0, a, bm, c0);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    threadgroup float* smC = reinterpret_cast<threadgroup float*>(&smB[0][0]);
    simdgroup_store(c0, smC + (sg >> 1) * 128 + sg_n, 16);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    int m = int(tid >> 4);
    int n = int(tid & 15u);
    if (m0 + m < p.B && n0 + n < p.n) {
        Y[ulong(m0 + m) * ulong(p.n) + ulong(n0 + n)] = smC[m * 16 + n] + smC[128 + m * 16 + n];
    }
}

struct PleIq4Params {
    int nblk;
    int b_cnt;
};

constant char MTL_IQ4NL_LUT[16] = {
    -127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113
};

kernel void mtl_llm_ple_dequant_iq4nl_q8(
    const device uchar* raw [[buffer(0)]],
    device q8_1_blk* q8_out [[buffer(1)]],
    constant PleIq4Params& p [[buffer(2)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]]
) {
    int bi = int(tgid.x);
    int t = int(tgid.y);
    if (bi >= p.nblk || t >= p.b_cnt) return;
    const device uchar* bp = raw + (ulong(t) * ulong(p.nblk) + ulong(bi)) * 18ul;
    ushort dh = ushort(bp[0]) | (ushort(bp[1]) << 8);
    float d = float(as_type<half>(dh));
    uchar byte = bp[2 + (lane & 15u)];
    uint nib = (lane < 16u) ? (byte & 0x0fu) : (byte >> 4);
    float v = d * float(MTL_IQ4NL_LUT[nib]);
    store_q8_1_from_simd(v, lane, q8_out + ulong(t) * ulong(p.nblk) + ulong(bi));
}

struct PleConvParams {
    int hc_dim;
    int kern;
    int dil;
    int b_cnt;
};

kernel void mtl_llm_ple_gate_val(
    const device float* key_normed [[buffer(0)]],
    const device float* q_normed [[buffer(1)]],
    const device float* val [[buffer(2)]],
    device float* gv_out [[buffer(3)]],
    constant HcBasicParams& p [[buffer(4)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    int m = int(tgid.x);
    int t = int(tgid.y);
    if (m >= p.hc_mult || t >= p.b_cnt) return;
    ulong off = (ulong(t) * ulong(p.hc_mult) + ulong(m)) * ulong(p.n_embd);
    const device float* kp = key_normed + off;
    const device float* qp = q_normed + off;
    const device float* vp = val + ulong(t) * ulong(p.n_embd);
    device float* gp = gv_out + off;
    threadgroup float sm[8];
    float acc = 0.0f;
    for (int i = int(tid); i < p.n_embd; i += 256) acc = fma(kp[i], qp[i], acc);
    acc = simd_sum(acc);
    if (lane == 0) sm[sg] = acc;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0) {
        float tot = 0.0f;
        for (int w = 0; w < 8; ++w) tot += sm[w];
        float dot = tot * rsqrt(float(p.n_embd));
        float mag = sqrt(max(fabs(dot), 1e-6f));
        float sgn = (dot > 0.0f) ? 1.0f : ((dot < 0.0f) ? -1.0f : 0.0f);
        sm[0] = 1.0f / (1.0f + exp(-(sgn * mag)));
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float g = sm[0];
    for (int i = int(tid); i < p.n_embd; i += 256) gp[i] = g * vp[i];
}

kernel void mtl_llm_ple_conv_add(
    const device float* gv [[buffer(0)]],
    const device float* gv_normed [[buffer(1)]],
    const device float* conv_w [[buffer(2)]],
    device float* conv_state [[buffer(3)]],
    device float* streams [[buffer(4)]],
    constant PleConvParams& p [[buffer(5)]],
    uint gid [[thread_position_in_grid]]
) {
    int c = int(gid);
    if (c >= p.hc_dim) return;
    int hist = (p.kern - 1) * p.dil;
    float w[8];
    const device float* cw = conv_w + ulong(c) * ulong(p.kern);
    for (int k = 0; k < p.kern; ++k) w[k] = cw[k];
    for (int t = 0; t < p.b_cnt; ++t) {
        float acc = 0.0f;
        for (int k = 0; k < p.kern; ++k) {
            int lag = (p.kern - 1 - k) * p.dil;
            int st = t - lag;
            float v = (st >= 0) ? gv_normed[ulong(st) * ulong(p.hc_dim) + ulong(c)]
                                : conv_state[ulong(hist + st) * ulong(p.hc_dim) + ulong(c)];
            acc = fma(v, w[k], acc);
        }
        float co = acc / (1.0f + exp(-acc));
        ulong idx = ulong(t) * ulong(p.hc_dim) + ulong(c);
        streams[idx] += gv[idx] + co;
    }
    float ns[16];
    for (int h = 0; h < hist; ++h) {
        int pos = p.b_cnt + h - hist;
        ns[h] = (pos >= 0) ? gv_normed[ulong(pos) * ulong(p.hc_dim) + ulong(c)]
                           : conv_state[ulong(hist + pos) * ulong(p.hc_dim) + ulong(c)];
    }
    for (int h = 0; h < hist; ++h) {
        conv_state[ulong(h) * ulong(p.hc_dim) + ulong(c)] = ns[h];
    }
}

kernel void mtl_llm_ple_conv_add_par(
    const device float* gv [[buffer(0)]],
    const device float* gv_normed [[buffer(1)]],
    const device float* conv_w [[buffer(2)]],
    const device float* conv_state [[buffer(3)]],
    device float* streams [[buffer(4)]],
    constant PleConvParams& p [[buffer(5)]],
    uint2 gid [[thread_position_in_grid]]
) {
    int c = int(gid.x);
    int t0 = int(gid.y) * 8;
    if (c >= p.hc_dim || t0 >= p.b_cnt) return;
    int t1 = min(t0 + 8, p.b_cnt);
    int hist = (p.kern - 1) * p.dil;
    float w[8];
    const device float* cw = conv_w + ulong(c) * ulong(p.kern);
    for (int k = 0; k < p.kern; ++k) w[k] = cw[k];
    for (int t = t0; t < t1; ++t) {
        float acc = 0.0f;
        for (int k = 0; k < p.kern; ++k) {
            int lag = (p.kern - 1 - k) * p.dil;
            int st = t - lag;
            float v = (st >= 0) ? gv_normed[ulong(st) * ulong(p.hc_dim) + ulong(c)]
                                : conv_state[ulong(hist + st) * ulong(p.hc_dim) + ulong(c)];
            acc = fma(v, w[k], acc);
        }
        float co = acc / (1.0f + exp(-acc));
        ulong idx = ulong(t) * ulong(p.hc_dim) + ulong(c);
        streams[idx] += gv[idx] + co;
    }
}

kernel void mtl_llm_ple_conv_state_upd(
    const device float* gv_normed [[buffer(0)]],
    device float* conv_state [[buffer(1)]],
    constant PleConvParams& p [[buffer(2)]],
    uint gid [[thread_position_in_grid]]
) {
    int c = int(gid);
    if (c >= p.hc_dim) return;
    int hist = (p.kern - 1) * p.dil;
    float ns[16];
    for (int h = 0; h < hist; ++h) {
        int pos = p.b_cnt + h - hist;
        ns[h] = (pos >= 0) ? gv_normed[ulong(pos) * ulong(p.hc_dim) + ulong(c)]
                           : conv_state[ulong(hist + pos) * ulong(p.hc_dim) + ulong(c)];
    }
    for (int h = 0; h < hist; ++h) {
        conv_state[ulong(h) * ulong(p.hc_dim) + ulong(c)] = ns[h];
    }
}

kernel void mtl_llm_ple_conv_add_tree(
    const device float* gv [[buffer(0)]],
    const device float* gv_normed [[buffer(1)]],
    const device float* conv_w [[buffer(2)]],
    const device float* conv_state [[buffer(3)]],
    const device int* d_parent [[buffer(4)]],
    device float* streams [[buffer(5)]],
    constant PleConvParams& p [[buffer(6)]],
    uint2 gid [[thread_position_in_grid]]
) {
    int c = int(gid.x);
    int t = int(gid.y);
    if (c >= p.hc_dim || t >= p.b_cnt) return;
    int hist = (p.kern - 1) * p.dil;
    int taps[8];
    int cur = t;
    taps[p.kern - 1] = cur;
    for (int step = 1; step <= hist; ++step) {
        cur = (cur >= 0) ? d_parent[cur] : (cur - 1);
        if ((step % p.dil) == 0) {
            taps[p.kern - 1 - (step / p.dil)] = cur;
        }
    }
    const device float* cw = conv_w + ulong(c) * ulong(p.kern);
    float acc = 0.0f;
    for (int k = 0; k < p.kern; ++k) {
        int nid = taps[k];
        float v;
        if (nid >= 0) {
            v = gv_normed[ulong(nid) * ulong(p.hc_dim) + ulong(c)];
        } else {
            int hs = hist + nid;
            v = (hs >= 0 && hs < hist) ? conv_state[ulong(hs) * ulong(p.hc_dim) + ulong(c)] : 0.0f;
        }
        acc = fma(v, cw[k], acc);
    }
    float co = acc / (1.0f + exp(-acc));
    ulong idx = ulong(t) * ulong(p.hc_dim) + ulong(c);
    streams[idx] += gv[idx] + co;
}

kernel void mtl_llm_ple_conv_commit(
    const device float* gv_normed [[buffer(0)]],
    const device int* d_path [[buffer(1)]],
    device float* conv_state [[buffer(2)]],
    constant PleConvParams& p [[buffer(3)]],
    uint gid [[thread_position_in_grid]]
) {
    int c = int(gid);
    if (c >= p.hc_dim) return;
    int hist = p.kern;
    int n_acc = p.b_cnt;
    float ns[16];
    for (int h = 0; h < hist; ++h) {
        int pos = n_acc + h - hist;
        ns[h] = (pos >= 0) ? gv_normed[ulong(d_path[pos]) * ulong(p.hc_dim) + ulong(c)]
                           : conv_state[ulong(hist + pos) * ulong(p.hc_dim) + ulong(c)];
    }
    for (int h = 0; h < hist; ++h) {
        conv_state[ulong(h) * ulong(p.hc_dim) + ulong(c)] = ns[h];
    }
}

struct Dsv41MhcPreParams {
    int d;
    int has_prev_pre;
    int has_next_pre;
    float rms_eps;
    float hc_eps;
};

struct Dsv41MhcMixParams {
    int d;
    int sinkhorn_iters;
    float hc_eps;
};

struct Dsv41EngramParams {
    int d;
    float rms_eps;
};

struct Dsv41KvPrepParams {
    int n_head;
    int head_dim;
    int rope_dim;
    int start_pos;
    int ring;
    int c_start;
    float rope_theta;
    int yarn_orig;
    float yarn_factor;
    float rms_eps;
};

struct Dsv41MqaParams {
    int n_head;
    int head_dim;
    int rope_dim;
    int start_pos;
    int raw_ring;
    int swa_win;
    int comp_ratio;
    int has_comp;
    int has_sinks;
    float rope_theta;
    int yarn_orig;
    float yarn_factor;
    float scale;
};

static inline float mtl_dsv41_yarn_angle(int pos, int ri, int rope_dim, float theta, int orig_len, float factor) {
    float freq = exp2(-((float)(2 * ri) / (float)rope_dim) * log2(theta));
    if (orig_len > 0 && factor > 1.0f) {
        float orig_ctx = (float)orig_len;
        float inv_2logt = 0.5f / log(theta);
        float low = max(floor((float)rope_dim * log(orig_ctx / (32.0f * 6.2831853f)) * inv_2logt), 0.0f);
        float high = min(ceil((float)rope_dim * log(orig_ctx / 6.2831853f) * inv_2logt), (float)(rope_dim - 1));
        float ramp = clamp(((float)ri - low) / max(high - low, 0.001f), 0.0f, 1.0f);
        freq = (freq / factor) * ramp + freq * (1.0f - ramp);
    }
    return (float)pos * freq;
}

static inline float mtl_dsv41_tg_sum256(float v, threadgroup float* sm, uint tid, uint sg, uint lane) {
    v = simd_sum(v);
    if (lane == 0u) sm[sg] = v;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
        float tot = 0.0f;
        for (int w = 0; w < 8; ++w) tot += sm[w];
        sm[0] = tot;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float res = sm[0];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    return res;
}

kernel void mtl_dsv41_mhc_pre_mix(
    const device float* streams [[buffer(0)]],
    device float* h_coeff [[buffer(1)]],
    const device float* hc_base [[buffer(2)]],
    const device float* hc_scale [[buffer(3)]],
    const device float* prev_pre [[buffer(4)]],
    const device float* norm_w [[buffer(5)]],
    device float* next_pre [[buffer(6)]],
    device float* norm_out [[buffer(7)]],
    constant Dsv41MhcPreParams& p [[buffer(8)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    int mr = int(tgid);
    int d = p.d;
    int d4 = d * 4;
    const device float* sr = streams + ulong(mr) * ulong(d4);
    threadgroup float sm[8];
    threadgroup float s_pre[4];
    float ss4 = 0.0f;
    for (int i = int(tid); i < d4; i += 256) {
        float v = sr[i];
        ss4 = fma(v, v, ss4);
    }
    float rsq4 = rsqrt(mtl_dsv41_tg_sum256(ss4, sm, tid, sg, lane) / float(d4) + p.rms_eps);
    if (int(tid) < 24) {
        int c = int(tid);
        int sc_idx = (c < 4) ? 0 : ((c < 8) ? 1 : 2);
        float val = (h_coeff[ulong(mr) * 24ul + ulong(c)] * rsq4) * hc_scale[sc_idx] + hc_base[c];
        h_coeff[ulong(mr) * 24ul + ulong(c)] = val;
        if (c < 4 && p.has_next_pre != 0) {
            next_pre[ulong(mr) * 4ul + ulong(c)] = 1.0f / (1.0f + exp(-val)) + p.hc_eps;
        }
    }
    if (int(tid) < 4) {
        s_pre[tid] = (p.has_prev_pre != 0) ? prev_pre[ulong(mr) * 4ul + ulong(tid)] : ((tid == 0u) ? 1.0f : 0.0f);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float p0 = s_pre[0], p1 = s_pre[1], p2 = s_pre[2], p3 = s_pre[3];
    device float* yo = norm_out + ulong(mr) * ulong(d);
    float ss = 0.0f;
    for (int i = int(tid); i < d; i += 256) {
        float v = p0 * sr[i] + p1 * sr[d + i] + p2 * sr[2 * d + i] + p3 * sr[3 * d + i];
        yo[i] = v;
        ss = fma(v, v, ss);
    }
    float inv = rsqrt(mtl_dsv41_tg_sum256(ss, sm, tid, sg, lane) / float(d) + p.rms_eps);
    for (int i = int(tid); i < d; i += 256) yo[i] = yo[i] * inv * norm_w[i];
}

kernel void mtl_dsv41_mhc_sinkhorn_mix(
    device float* streams [[buffer(0)]],
    device float* branch_io [[buffer(1)]],
    const device float* h_coeff [[buffer(2)]],
    constant Dsv41MhcMixParams& p [[buffer(3)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    int mr = int(tgid.y);
    int i = int(tgid.x) * 256 + int(tid);
    int d = p.d;
    device float* sr = streams + ulong(mr) * 4ul * ulong(d);
    if (p.sinkhorn_iters < 0) {
        if (i < d) {
            float v = branch_io[ulong(mr) * ulong(d) + ulong(i)];
            sr[i] = v; sr[d + i] = v; sr[2 * d + i] = v; sr[3 * d + i] = v;
        }
        return;
    }
    if (p.sinkhorn_iters == 0) {
        if (i < d) {
            branch_io[ulong(mr) * ulong(d) + ulong(i)] = 0.25f * (sr[i] + sr[d + i] + sr[2 * d + i] + sr[3 * d + i]);
        }
        return;
    }
    threadgroup float s_post[4];
    threadgroup float s_res[16];
    if (tid == 0u) {
        const device float* hc = h_coeff + ulong(mr) * 24ul;
        for (int k = 0; k < 4; ++k) s_post[k] = 2.0f / (1.0f + exp(-hc[4 + k]));
        float m[4][4];
        for (int r = 0; r < 4; ++r) {
            float rmax = hc[8 + r * 4];
            for (int c = 1; c < 4; ++c) rmax = max(rmax, hc[8 + r * 4 + c]);
            float rs = 0.0f;
            for (int c = 0; c < 4; ++c) { m[r][c] = exp(hc[8 + r * 4 + c] - rmax); rs += m[r][c]; }
            float inv = 1.0f / rs;
            for (int c = 0; c < 4; ++c) m[r][c] = m[r][c] * inv + p.hc_eps;
        }
        for (int c = 0; c < 4; ++c) {
            float inv = 1.0f / (m[0][c] + m[1][c] + m[2][c] + m[3][c] + p.hc_eps);
            for (int r = 0; r < 4; ++r) m[r][c] *= inv;
        }
        for (int it = 1; it < p.sinkhorn_iters; ++it) {
            for (int r = 0; r < 4; ++r) {
                float inv = 1.0f / (m[r][0] + m[r][1] + m[r][2] + m[r][3] + p.hc_eps);
                for (int c = 0; c < 4; ++c) m[r][c] *= inv;
            }
            for (int c = 0; c < 4; ++c) {
                float inv = 1.0f / (m[0][c] + m[1][c] + m[2][c] + m[3][c] + p.hc_eps);
                for (int r = 0; r < 4; ++r) m[r][c] *= inv;
            }
        }
        for (int r = 0; r < 4; ++r)
            for (int c = 0; c < 4; ++c)
                s_res[r * 4 + c] = m[r][c];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (i < d) {
        float x0 = sr[i], x1 = sr[d + i], x2 = sr[2 * d + i], x3 = sr[3 * d + i];
        float bv = branch_io[ulong(mr) * ulong(d) + ulong(i)];
        for (int r = 0; r < 4; ++r) {
            sr[r * d + i] = s_res[r] * x0 + s_res[4 + r] * x1 + s_res[8 + r] * x2 + s_res[12 + r] * x3 + s_post[r] * bv;
        }
    }
}

kernel void mtl_dsv41_engram_gate(
    device float* streams [[buffer(0)]],
    const device float* kv [[buffer(1)]],
    const device float* gate_w [[buffer(2)]],
    constant Dsv41EngramParams& p [[buffer(3)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    int r = int(tgid.x);
    int mr = int(tgid.y);
    int d = p.d;
    device float* sr = streams + (ulong(mr) * 4ul + ulong(r)) * ulong(d);
    const device float* kr = kv + (ulong(mr) * 5ul + ulong(r)) * ulong(d);
    const device float* vr = kv + (ulong(mr) * 5ul + 4ul) * ulong(d);
    const device float* gw = gate_w + ulong(r) * ulong(d);
    threadgroup float sm[8];
    float qss = 0.0f, kss = 0.0f;
    for (int i = int(tid); i < d; i += 256) {
        float qv = sr[i], kvv = kr[i];
        qss = fma(qv, qv, qss);
        kss = fma(kvv, kvv, kss);
    }
    float qinv = rsqrt(mtl_dsv41_tg_sum256(qss, sm, tid, sg, lane) / float(d) + p.rms_eps);
    float kinv = rsqrt(mtl_dsv41_tg_sum256(kss, sm, tid, sg, lane) / float(d) + p.rms_eps);
    float dot = 0.0f;
    for (int i = int(tid); i < d; i += 256) dot = fma((sr[i] * qinv) * (kr[i] * kinv), gw[i], dot);
    float sc = mtl_dsv41_tg_sum256(dot, sm, tid, sg, lane) * rsqrt(float(d));
    float sc_s = copysign(sqrt(max(fabs(sc), 1e-6f)), sc);
    float gate = 1.0f / (1.0f + exp(-sc_s));
    for (int i = int(tid); i < d; i += 256) sr[i] += gate * vr[i];
}

kernel void mtl_dsv41_q_rope(
    device float* q [[buffer(0)]],
    constant Dsv41KvPrepParams& p [[buffer(1)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    int h = int(tgid.x);
    int mr = int(tgid.y);
    int ri = int(tid);
    if (ri >= (p.rope_dim >> 1)) return;
    int roff = p.head_dim - p.rope_dim;
    device float* qh = q + (ulong(mr) * ulong(p.n_head) + ulong(h)) * ulong(p.head_dim) + ulong(roff);
    float ang = mtl_dsv41_yarn_angle(p.start_pos + mr, ri, p.rope_dim, p.rope_theta, p.yarn_orig, p.yarn_factor);
    float sn = sin(ang), cs = cos(ang);
    float x0 = qh[2 * ri], x1 = qh[2 * ri + 1];
    qh[2 * ri] = x0 * cs - x1 * sn;
    qh[2 * ri + 1] = x0 * sn + x1 * cs;
}

kernel void mtl_dsv41_kv_norm_rope_store(
    const device float* kv_in [[buffer(0)]],
    const device float* norm_w [[buffer(1)]],
    device half* k_dst [[buffer(2)]],
    constant Dsv41KvPrepParams& p [[buffer(3)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    int mr = int(tgid);
    const device float* xi = kv_in + ulong(mr) * ulong(p.head_dim);
    threadgroup float sv[512];
    threadgroup float sm[8];
    float ss = 0.0f;
    for (int i = int(tid); i < p.head_dim; i += 256) { float v = xi[i]; sv[i] = v; ss = fma(v, v, ss); }
    float inv = rsqrt(mtl_dsv41_tg_sum256(ss, sm, tid, sg, lane) / float(p.head_dim) + p.rms_eps);
    for (int i = int(tid); i < p.head_dim; i += 256) sv[i] = sv[i] * inv * norm_w[i];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    int half_r = p.rope_dim >> 1;
    int roff = p.head_dim - p.rope_dim;
    if (int(tid) < half_r) {
        int ri = int(tid);
        float ang = mtl_dsv41_yarn_angle(p.start_pos + mr, ri, p.rope_dim, p.rope_theta, p.yarn_orig, p.yarn_factor);
        float sn = sin(ang), cs = cos(ang);
        float x0 = sv[roff + 2 * ri], x1 = sv[roff + 2 * ri + 1];
        sv[roff + 2 * ri] = x0 * cs - x1 * sn;
        sv[roff + 2 * ri + 1] = x0 * sn + x1 * cs;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    int pos = (p.ring > 0) ? ((p.start_pos + mr) % p.ring) : (p.start_pos + mr);
    device half* dst = k_dst + ulong(pos) * ulong(p.head_dim);
    for (int i = int(tid); i < p.head_dim; i += 256) dst[i] = half(sv[i]);
}

kernel void mtl_dsv41_raw_scatter(
    const device float* raw_kv [[buffer(0)]],
    const device float* raw_gate [[buffer(1)]],
    device half* dst_kv [[buffer(2)]],
    device half* dst_gate [[buffer(3)]],
    constant Dsv41KvPrepParams& p [[buffer(4)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    int mr = int(tgid);
    int pos = (p.start_pos + mr) % p.ring;
    const device float* rk = raw_kv + ulong(mr) * ulong(p.head_dim);
    const device float* rg = raw_gate + ulong(mr) * ulong(p.head_dim);
    device half* dk = dst_kv + ulong(pos) * ulong(p.head_dim);
    device half* dg = dst_gate + ulong(pos) * ulong(p.head_dim);
    for (int i = int(tid); i < p.head_dim; i += 256) {
        dk[i] = half(rk[i]);
        dg[i] = half(rg[i]);
    }
}

kernel void mtl_dsv41_csa2_pair(
    const device half* raw_kv [[buffer(0)]],
    const device half* raw_gate [[buffer(1)]],
    const device float* norm_w [[buffer(2)]],
    device half* comp_out [[buffer(3)]],
    constant Dsv41KvPrepParams& p [[buffer(4)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    int c = p.c_start + int(tgid);
    int r0 = (2 * c) % p.ring;
    int r1 = (2 * c + 1) % p.ring;
    const device half* k0 = raw_kv + ulong(r0) * ulong(p.head_dim);
    const device half* k1 = raw_kv + ulong(r1) * ulong(p.head_dim);
    const device half* g0 = raw_gate + ulong(r0) * ulong(p.head_dim);
    const device half* g1 = raw_gate + ulong(r1) * ulong(p.head_dim);
    threadgroup float sv[512];
    threadgroup float sm[8];
    float ss = 0.0f;
    for (int i = int(tid); i < p.head_dim; i += 256) {
        float sc0 = float(g0[i]), sc1 = float(g1[i]);
        float mx = max(sc0, sc1);
        float e0 = exp(sc0 - mx), e1 = exp(sc1 - mx);
        float w0 = e0 / (e0 + e1);
        float v = w0 * float(k0[i]) + (1.0f - w0) * float(k1[i]);
        sv[i] = v;
        ss = fma(v, v, ss);
    }
    float inv = rsqrt(mtl_dsv41_tg_sum256(ss, sm, tid, sg, lane) / float(p.head_dim) + p.rms_eps);
    for (int i = int(tid); i < p.head_dim; i += 256) sv[i] = sv[i] * inv * norm_w[i];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    int half_r = p.rope_dim >> 1;
    int roff = p.head_dim - p.rope_dim;
    if (int(tid) < half_r) {
        int ri = int(tid);
        float ang = mtl_dsv41_yarn_angle(2 * c, ri, p.rope_dim, p.rope_theta, p.yarn_orig, p.yarn_factor);
        float sn = sin(ang), cs = cos(ang);
        float x0 = sv[roff + 2 * ri], x1 = sv[roff + 2 * ri + 1];
        sv[roff + 2 * ri] = x0 * cs - x1 * sn;
        sv[roff + 2 * ri + 1] = x0 * sn + x1 * cs;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    device half* dst = comp_out + ulong(c) * ulong(p.head_dim);
    for (int i = int(tid); i < p.head_dim; i += 256) dst[i] = half(sv[i]);
}

kernel void mtl_dsv41_mqa_attn(
    const device float* q [[buffer(0)]],
    const device half* k_local [[buffer(1)]],
    const device half* comp_kv [[buffer(2)]],
    const device float* sinks [[buffer(3)]],
    device float* out [[buffer(4)]],
    constant Dsv41MqaParams& p [[buffer(5)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    int h = int(tgid.x);
    int mr = int(tgid.y);
    int seq_len = p.start_pos + mr + 1;
    int p_start = (p.swa_win > 0 && seq_len > p.swa_win) ? (seq_len - p.swa_win) : 0;
    const device float* qh = q + (ulong(mr) * ulong(p.n_head) + ulong(h)) * ulong(p.head_dim);
    threadgroup float sm[8];
    float q0 = (2 * int(tid) < p.head_dim) ? qh[2 * int(tid)] : 0.0f;
    float q1 = (2 * int(tid) + 1 < p.head_dim) ? qh[2 * int(tid) + 1] : 0.0f;
    float a0 = 0.0f, a1 = 0.0f;
    float m_max = (p.has_sinks != 0) ? sinks[h] : -1e30f;
    float l_sum = (p.has_sinks != 0) ? 1.0f : 0.0f;
    for (int pos = p_start; pos < seq_len; ++pos) {
        int pr = pos % p.raw_ring;
        const device half* kp = k_local + ulong(pr) * ulong(p.head_dim);
        float k0 = (2 * int(tid) < p.head_dim) ? float(kp[2 * int(tid)]) : 0.0f;
        float k1 = (2 * int(tid) + 1 < p.head_dim) ? float(kp[2 * int(tid) + 1]) : 0.0f;
        float dot = mtl_dsv41_tg_sum256(fma(q0, k0, q1 * k1), sm, tid, sg, lane) * p.scale;
        float nm = max(m_max, dot);
        float alpha = exp(m_max - nm);
        float beta = exp(dot - nm);
        l_sum = l_sum * alpha + beta;
        m_max = nm;
        a0 = fma(a0, alpha, beta * k0);
        a1 = fma(a1, alpha, beta * k1);
    }
    if (p.has_comp != 0 && p.comp_ratio > 0) {
        int n_comp = seq_len / p.comp_ratio;
        for (int c = 0; c < n_comp; ++c) {
            const device half* kp = comp_kv + ulong(c) * ulong(p.head_dim);
            float k0 = (2 * int(tid) < p.head_dim) ? float(kp[2 * int(tid)]) : 0.0f;
            float k1 = (2 * int(tid) + 1 < p.head_dim) ? float(kp[2 * int(tid) + 1]) : 0.0f;
            float dot = mtl_dsv41_tg_sum256(fma(q0, k0, q1 * k1), sm, tid, sg, lane) * p.scale;
            float nm = max(m_max, dot);
            float alpha = exp(m_max - nm);
            float beta = exp(dot - nm);
            l_sum = l_sum * alpha + beta;
            m_max = nm;
            a0 = fma(a0, alpha, beta * k0);
            a1 = fma(a1, alpha, beta * k1);
        }
    }
    float inv = 1.0f / max(l_sum, 1e-20f);
    float ox = a0 * inv, oy = a1 * inv;
    int roff2 = (p.head_dim - p.rope_dim) >> 1;
    if (p.rope_dim > 0 && int(tid) >= roff2 && (2 * int(tid) + 1) < p.head_dim) {
        float ang = mtl_dsv41_yarn_angle(p.start_pos + mr, int(tid) - roff2, p.rope_dim, p.rope_theta, p.yarn_orig, p.yarn_factor);
        float sn = -sin(ang), cs = cos(ang);
        float rx = ox * cs - oy * sn;
        float ry = ox * sn + oy * cs;
        ox = rx; oy = ry;
    }
    device float* oh = out + (ulong(mr) * ulong(p.n_head) + ulong(h)) * ulong(p.head_dim);
    if (2 * int(tid) < p.head_dim) oh[2 * int(tid)] = ox;
    if (2 * int(tid) + 1 < p.head_dim) oh[2 * int(tid) + 1] = oy;
}

struct PleMixParams {
    int n_embd;
    int hc_mult;
    int b_cnt;
    int kern;
    int dil;
    float eps;
    int fuse_conv;
};

kernel void mtl_llm_ple_mix(
    const device float* d_key [[buffer(0)]],
    device float* streams [[buffer(1)]],
    const device float* d_val [[buffer(2)]],
    const device float* norm_key [[buffer(3)]],
    const device float* norm_query [[buffer(4)]],
    const device float* norm_conv [[buffer(5)]],
    const device float* conv_w [[buffer(6)]],
    device float* conv_state [[buffer(7)]],
    device float* d_gv [[buffer(8)]],
    device float* d_gv_norm [[buffer(9)]],
    constant PleMixParams& p [[buffer(10)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    int m = int(tgid.x);
    int t = int(tgid.y);
    if (m >= p.hc_mult || t >= p.b_cnt) return;
    int e = p.n_embd;
    int hc_dim = p.hc_mult * e;
    ulong stream_off = (ulong(t) * ulong(p.hc_mult) + ulong(m)) * ulong(e);
    ulong w_off = ulong(m) * ulong(e);
    const device float* kp = d_key + stream_off;
    device float* qp = streams + stream_off;
    const device float* vp = d_val + ulong(t) * ulong(e);
    const device float* nkp = norm_key + w_off;
    const device float* nqp = norm_query + w_off;
    const device float* ncp = norm_conv + w_off;

    float v_reg[8];
    float q_reg[8];
    float ss_k = 0.0f;
    float ss_q = 0.0f;
    float ss_v = 0.0f;
    float raw_dot = 0.0f;
    bool cache_regs = (e <= 2048);
    int slot = 0;
    for (int i = int(tid); i < e; i += 256) {
        float kv = kp[i];
        float qv = qp[i];
        float vv = vp[i];
        if (cache_regs) {
            v_reg[slot] = vv;
            q_reg[slot] = qv;
            ++slot;
        }
        ss_k = fma(kv, kv, ss_k);
        ss_q = fma(qv, qv, ss_q);
        ss_v = fma(vv, vv, ss_v);
        raw_dot = fma(kv * nkp[i], qv * nqp[i], raw_dot);
    }
    float ls = qwen4_lane_sum4(ss_k, ss_q, ss_v, raw_dot, lane);
    threadgroup float sm[4][8];
    if (lane < 4u) {
        sm[lane][sg] = ls;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
        float tk = (sm[0][0] + sm[0][1]) + (sm[0][2] + sm[0][3]) + (sm[0][4] + sm[0][5]) + (sm[0][6] + sm[0][7]);
        float tq = (sm[1][0] + sm[1][1]) + (sm[1][2] + sm[1][3]) + (sm[1][4] + sm[1][5]) + (sm[1][6] + sm[1][7]);
        float tv = (sm[2][0] + sm[2][1]) + (sm[2][2] + sm[2][3]) + (sm[2][4] + sm[2][5]) + (sm[2][6] + sm[2][7]);
        float td = (sm[3][0] + sm[3][1]) + (sm[3][2] + sm[3][3]) + (sm[3][4] + sm[3][5]) + (sm[3][6] + sm[3][7]);
        float inv_e = 1.0f / float(e);
        float inv_k = rsqrt(tk * inv_e + p.eps);
        float inv_q = rsqrt(tq * inv_e + p.eps);
        float dot_v = (td * inv_k * inv_q) * rsqrt(float(e));
        float mag = sqrt(max(fabs(dot_v), 1e-6f));
        float sgn = (dot_v > 0.0f) ? 1.0f : ((dot_v < 0.0f) ? -1.0f : 0.0f);
        float g = 1.0f / (1.0f + exp(-(sgn * mag)));
        float inv_gv = rsqrt((g * g * tv) * inv_e + p.eps);
        sm[0][0] = g;
        sm[0][1] = inv_gv;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float g = sm[0][0];
    float inv_gv = sm[0][1];
    float g_scale = g * inv_gv;

    if (p.fuse_conv != 0 && p.b_cnt == 1) {
        int hist = (p.kern - 1) * p.dil;
        slot = 0;
        for (int i = int(tid); i < e; i += 256) {
            float vv = cache_regs ? v_reg[slot] : vp[i];
            float qv = cache_regs ? q_reg[slot] : qp[i];
            ++slot;
            float gv = g * vv;
            float gvn = vv * g_scale * ncp[i];
            int c = m * e + i;
            const device float* cw = conv_w + ulong(c) * ulong(p.kern);
            float acc = gvn * cw[p.kern - 1];
            for (int k = 0; k + 1 < p.kern; ++k) {
                int lag = (p.kern - 1 - k) * p.dil;
                float hv = conv_state[ulong(hist - lag) * ulong(hc_dim) + ulong(c)];
                acc = fma(hv, cw[k], acc);
            }
            float co = acc / (1.0f + exp(-acc));
            qp[i] = qv + gv + co;
            for (int h = 0; h + 1 < hist; ++h) {
                conv_state[ulong(h) * ulong(hc_dim) + ulong(c)] = conv_state[ulong(h + 1) * ulong(hc_dim) + ulong(c)];
            }
            if (hist > 0) {
                conv_state[ulong(hist - 1) * ulong(hc_dim) + ulong(c)] = gvn;
            }
        }
        return;
    }

    device float* gvp = d_gv + stream_off;
    device float* gvnp = d_gv_norm + stream_off;
    slot = 0;
    for (int i = int(tid); i < e; i += 256) {
        float vv = cache_regs ? v_reg[slot++] : vp[i];
        gvp[i] = g * vv;
        gvnp[i] = vv * g_scale * ncp[i];
    }
}

struct MtpAnchorParams {
    int n_embd;
    int hc_mult;
    float strength;
};

kernel void mtl_llm_mtp_anchor_residual(
    const device float* last_target [[buffer(0)]],
    const device float* target_mix [[buffer(1)]],
    const device float* head_mix [[buffer(2)]],
    device float* out_res [[buffer(3)]],
    constant MtpAnchorParams& p [[buffer(4)]],
    uint gid [[thread_position_in_grid]]
) {
    int j = int(gid);
    if (j >= p.n_embd) return;
    float delta = p.strength * (head_mix[j] - target_mix[j]);
    for (int m = 0; m < p.hc_mult; ++m) {
        ulong idx = ulong(m) * ulong(p.n_embd) + ulong(j);
        out_res[idx] = last_target[idx] + delta;
    }
}

struct ArgmaxPartParams {
    int vocab;
    int eff_vocab;
    int b_cnt;
    int n_parts;
    int chunk;
};

kernel void mtl_llm_argmax_part(
    const device float* logits [[buffer(0)]],
    device float* part_v [[buffer(1)]],
    device int* part_i [[buffer(2)]],
    constant ArgmaxPartParams& p [[buffer(3)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    int pid = int(tgid.x);
    int row = int(tgid.y);
    if (pid >= p.n_parts || row >= p.b_cnt) return;
    int beg = pid * p.chunk;
    int end = min(p.eff_vocab, beg + p.chunk);
    const device float* row_l = logits + ulong(row) * ulong(p.vocab);
    float bv = -1e30f;
    int bi = beg;
    for (int i = beg + int(tid); i < end; i += 256) {
        float v = row_l[i];
        if (v > bv) {
            bv = v;
            bi = i;
        }
    }
    for (ushort off = 16; off > 0; off >>= 1) {
        float ov = simd_shuffle_xor(bv, off);
        int oi = simd_shuffle_xor(bi, off);
        if (ov > bv || (ov == bv && oi < bi)) {
            bv = ov;
            bi = oi;
        }
    }
    threadgroup float red_v[8];
    threadgroup int red_i[8];
    if (lane == 0u) {
        red_v[sg] = bv;
        red_i[sg] = bi;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
        float fv = red_v[0];
        int fi = red_i[0];
        for (int w = 1; w < 8; ++w) {
            if (red_v[w] > fv || (red_v[w] == fv && red_i[w] < fi)) {
                fv = red_v[w];
                fi = red_i[w];
            }
        }
        ulong out_idx = ulong(row) * ulong(p.n_parts) + ulong(pid);
        part_v[out_idx] = fv;
        part_i[out_idx] = fi;
    }
}

kernel void mtl_llm_argmax_final(
    const device float* part_v [[buffer(0)]],
    const device int* part_i [[buffer(1)]],
    device int* d_out_tok [[buffer(2)]],
    constant ArgmaxPartParams& p [[buffer(3)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]]
) {
    int row = int(tgid);
    if (row >= p.b_cnt) return;
    ulong base = ulong(row) * ulong(p.n_parts);
    float bv = (int(lane) < p.n_parts) ? part_v[base + ulong(lane)] : -1e30f;
    int bi = (int(lane) < p.n_parts) ? part_i[base + ulong(lane)] : 0;
    for (ushort off = 16; off > 0; off >>= 1) {
        float ov = simd_shuffle_xor(bv, off);
        int oi = simd_shuffle_xor(bi, off);
        if (ov > bv || (ov == bv && oi < bi)) {
            bv = ov;
            bi = oi;
        }
    }
    if (lane == 0u) {
        d_out_tok[row] = bi;
    }
}

struct PleMlxShardDesc {
    ulong row_start;
    ulong row_count;
    ulong w_gpu_addr;
    ulong s_gpu_addr;
    ulong b_gpu_addr;
    uint w_row_bytes;
    uint s_row_bytes;
    uint b_row_bytes;
    uint s_dtype;
    uint bits;
    uint group_size;
    float fp8_scale;
    uint pad0;
};

struct PleGatherParams {
    int b_cnt;
    int ngram_size;
    int heads_per_ngram;
    int n_heads;
    int head_dim;
    int eos_token_id;
    int n_shards;
    int ggml_type;
    ulong table_rows;
    ulong row_bytes;
    ulong table_off;
};

inline float ple_decode_bf16(const device uchar* p) {
    uint bits = uint(p[0]) | (uint(p[1]) << 8);
    return as_type<float>(bits << 16);
}

inline float ple_decode_f16(const device uchar* p) {
    ushort bits = ushort(p[0]) | (ushort(p[1]) << 8);
    return float(as_type<half>(bits));
}

inline float ple_decode_f32(const device uchar* p) {
    uint bits = uint(p[0]) | (uint(p[1]) << 8) | (uint(p[2]) << 16) | (uint(p[3]) << 24);
    return as_type<float>(bits);
}

inline float ple_decode_sb(const device uchar* raw, uint idx, uint dt) {
    if (dt == 1u) return ple_decode_bf16(raw + idx * 2u);
    if (dt == 2u) return ple_decode_f16(raw + idx * 2u);
    return ple_decode_f32(raw + idx * 4u);
}

inline float ple_fp8_e4m3(uchar b) {
    uint sign = (uint(b) >> 7) & 1u;
    uint exp = (uint(b) >> 3) & 15u;
    uint man = uint(b) & 7u;
    float v;
    if (exp == 0u) {
        v = float(man) * 0.001953125f;
    } else if (exp == 15u && man == 7u) {
        v = 0.0f;
    } else {
        v = as_type<float>(((exp + 120u) << 23) | (man << 20));
    }
    return sign ? -v : v;
}

inline ulong ple_compute_row(
    const device int* tokens,
    const device int* prev_tokens,
    const device ulong* multipliers,
    const device ulong* head_vocab_sizes,
    const device ulong* head_offsets,
    int i,
    int h_i,
    constant PleGatherParams& p
) {
    int n_prev = p.ngram_size - 1;
    int ord = (h_i / p.heads_per_ngram) + 2;
    int t0 = tokens[i];
    ulong mixed = ulong(long(t0)) * multipliers[0];
    bool cut = false;
    for (int shift = 1; shift < ord; ++shift) {
        int t;
        if (cut) {
            t = -1;
        } else if (i >= shift) {
            t = tokens[i - shift];
        } else {
            int need_back = shift - i;
            t = (need_back <= n_prev) ? prev_tokens[n_prev - need_back] : -1;
        }
        int cv;
        if (t < 0 || t == p.eos_token_id) {
            cut = true;
            cv = p.eos_token_id;
        } else {
            cv = t;
        }
        mixed ^= ulong(long(cv)) * multipliers[shift];
    }
    return (mixed % head_vocab_sizes[h_i]) + head_offsets[h_i];
}

kernel void mtl_ple_ngram_gather_dequant_mlx(
    const device int* tokens [[buffer(0)]],
    const device int* prev_tokens [[buffer(1)]],
    const device ulong* multipliers [[buffer(2)]],
    const device ulong* head_vocab_sizes [[buffer(3)]],
    const device ulong* head_offsets [[buffer(4)]],
    const device PleMlxShardDesc* shards [[buffer(5)]],
    device float* dst [[buffer(6)]],
    constant PleGatherParams& p [[buffer(7)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    int h_i = int(tgid.x);
    int tok_i = int(tgid.y);
    if (h_i >= p.n_heads || tok_i >= p.b_cnt) return;
    ulong row = ple_compute_row(tokens, prev_tokens, multipliers, head_vocab_sizes, head_offsets, tok_i, h_i, p);
    device float* out = dst + (ulong(tok_i) * ulong(p.n_heads) + ulong(h_i)) * ulong(p.head_dim);
    int lo = 0;
    int hi = p.n_shards;
    while (lo < hi) {
        int mid = (lo + hi) >> 1;
        if (shards[mid].row_start + shards[mid].row_count <= row) {
            lo = mid + 1;
        } else {
            hi = mid;
        }
    }
    if (lo >= p.n_shards) {
        for (int c = int(tid); c < p.head_dim; c += 128) out[c] = 0.0f;
        return;
    }
    PleMlxShardDesc sh = shards[lo];
    if (row < sh.row_start || row >= sh.row_start + sh.row_count) {
        for (int c = int(tid); c < p.head_dim; c += 128) out[c] = 0.0f;
        return;
    }
    ulong lr = row - sh.row_start;
    const device uchar* wb = reinterpret_cast<const device uchar*>(sh.w_gpu_addr + lr * ulong(sh.w_row_bytes));
    if (sh.bits == 4u) {
        const device uchar* sb = reinterpret_cast<const device uchar*>(sh.s_gpu_addr + lr * ulong(sh.s_row_bytes));
        const device uchar* bb = reinterpret_cast<const device uchar*>(sh.b_gpu_addr + lr * ulong(sh.b_row_bytes));
        uint gs = max(sh.group_size, 1u);
        for (int c = int(tid); c < p.head_dim; c += 128) {
            uint g = uint(c) / gs;
            float sc = ple_decode_sb(sb, g, sh.s_dtype);
            float bi = ple_decode_sb(bb, g, sh.s_dtype);
            uint wi = uint(c) >> 3;
            uint shift = (uint(c) & 7u) << 2;
            uint o = wi << 2;
            uint w0 = uint(wb[o]) | (uint(wb[o + 1u]) << 8) | (uint(wb[o + 2u]) << 16) | (uint(wb[o + 3u]) << 24);
            uint q = (w0 >> shift) & 0xFu;
            out[c] = float(q) * sc + bi;
        }
        return;
    }
    if (sh.bits == 0u) {
        if (sh.s_dtype == 1u) {
            for (int c = int(tid); c < p.head_dim; c += 128) out[c] = ple_decode_bf16(wb + ulong(c) * 2ul);
        } else if (sh.s_dtype == 2u) {
            for (int c = int(tid); c < p.head_dim; c += 128) out[c] = ple_decode_f16(wb + ulong(c) * 2ul);
        } else if (sh.s_dtype == 3u) {
            float sc = sh.fp8_scale;
            for (int c = int(tid); c < p.head_dim; c += 128) out[c] = ple_fp8_e4m3(wb[c]) * sc;
        } else if (sh.s_dtype == 4u) {
            const device uchar* sb = reinterpret_cast<const device uchar*>(sh.s_gpu_addr + lr * ulong(sh.s_row_bytes));
            float sc = ple_decode_bf16(sb);
            for (int c = int(tid); c < p.head_dim; c += 128) {
                uchar by = wb[c >> 1];
                uint q = ((c & 1) == 0) ? (uint(by) & 0xFu) : (uint(by) >> 4);
                out[c] = sc * (float(q) - 7.5f);
            }
        } else {
            for (int c = int(tid); c < p.head_dim; c += 128) out[c] = ple_decode_f32(wb + ulong(c) * 4ul);
        }
        return;
    }
    const device uchar* sb = reinterpret_cast<const device uchar*>(sh.s_gpu_addr + lr * ulong(sh.s_row_bytes));
    const device uchar* bb = reinterpret_cast<const device uchar*>(sh.b_gpu_addr + lr * ulong(sh.b_row_bytes));
    uint gs = max(sh.group_size, 1u);
    uint mask = (1u << sh.bits) - 1u;
    for (int c = int(tid); c < p.head_dim; c += 128) {
        uint bit_pos = uint(c) * sh.bits;
        uint wi = bit_pos >> 5;
        uint bo = bit_pos & 31u;
        uint o = wi << 2;
        uint w0 = uint(wb[o]) | (uint(wb[o + 1u]) << 8) | (uint(wb[o + 2u]) << 16) | (uint(wb[o + 3u]) << 24);
        uint q;
        if (bo + sh.bits <= 32u) {
            q = (w0 >> bo) & mask;
        } else {
            uint o1 = (wi + 1u) << 2;
            uint w1 = uint(wb[o1]) | (uint(wb[o1 + 1u]) << 8) | (uint(wb[o1 + 2u]) << 16) | (uint(wb[o1 + 3u]) << 24);
            q = ((w0 >> bo) | (w1 << (32u - bo))) & mask;
        }
        uint g = uint(c) / gs;
        float sc = ple_decode_sb(sb, g, sh.s_dtype);
        float bi = ple_decode_sb(bb, g, sh.s_dtype);
        out[c] = float(q) * sc + bi;
    }
}

constant int k_ple_iq4nl_lut[16] = {
    -127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113
};

kernel void mtl_ple_ngram_gather_dequant_gguf(
    const device int* tokens [[buffer(0)]],
    const device int* prev_tokens [[buffer(1)]],
    const device ulong* multipliers [[buffer(2)]],
    const device ulong* head_vocab_sizes [[buffer(3)]],
    const device ulong* head_offsets [[buffer(4)]],
    const device uchar* table_buf [[buffer(5)]],
    device float* dst [[buffer(6)]],
    constant PleGatherParams& p [[buffer(7)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    int h_i = int(tgid.x);
    int tok_i = int(tgid.y);
    if (h_i >= p.n_heads || tok_i >= p.b_cnt) return;
    ulong row = ple_compute_row(tokens, prev_tokens, multipliers, head_vocab_sizes, head_offsets, tok_i, h_i, p);
    device float* out = dst + (ulong(tok_i) * ulong(p.n_heads) + ulong(h_i)) * ulong(p.head_dim);
    if (row >= p.table_rows) {
        for (int c = int(tid); c < p.head_dim; c += 128) out[c] = 0.0f;
        return;
    }
    const device uchar* rb = table_buf + p.table_off + row * p.row_bytes;
    if (p.ggml_type == 20) {
        for (int c = int(tid); c < p.head_dim; c += 128) {
            int b = c >> 5;
            int l = c & 31;
            const device uchar* blk = rb + ulong(b) * 18ul;
            float d = ple_decode_f16(blk);
            uchar by = blk[2 + (l & 15)];
            uint q = (l < 16) ? (uint(by) & 0xFu) : (uint(by) >> 4);
            out[c] = d * float(k_ple_iq4nl_lut[q]);
        }
    } else if (p.ggml_type == 2) {
        for (int c = int(tid); c < p.head_dim; c += 128) {
            int b = c >> 5;
            int l = c & 31;
            const device uchar* blk = rb + ulong(b) * 18ul;
            float d = ple_decode_f16(blk);
            uchar by = blk[2 + (l & 15)];
            int q = (l < 16) ? int(by & 0xFu) : int(by >> 4);
            out[c] = d * float(q - 8);
        }
    } else if (p.ggml_type == 8) {
        for (int c = int(tid); c < p.head_dim; c += 128) {
            int b = c >> 5;
            int l = c & 31;
            const device uchar* blk = rb + ulong(b) * 34ul;
            float d = ple_decode_f16(blk);
            out[c] = d * float(char(blk[2 + l]));
        }
    } else if (p.ggml_type == 30) {
        for (int c = int(tid); c < p.head_dim; c += 128) out[c] = ple_decode_bf16(rb + ulong(c) * 2ul);
    } else if (p.ggml_type == 1) {
        for (int c = int(tid); c < p.head_dim; c += 128) out[c] = ple_decode_f16(rb + ulong(c) * 2ul);
    } else if (p.ggml_type == 0) {
        for (int c = int(tid); c < p.head_dim; c += 128) out[c] = ple_decode_f32(rb + ulong(c) * 4ul);
    }
}

kernel void mtl_llm_shared_gate_res_hc4_slots8_inject_group_rmsnorm_i8_v2(
    const device float* norm_in [[buffer(0)]],
    const device float* gate_w [[buffer(1)]],
    const device float* sh_out [[buffer(2)]],
    const device half* moe_slots [[buffer(3)]],
    device half* streams_h [[buffer(4)]],
    const device float* inject_g [[buffer(5)]],
    const device float* w_next [[buffer(6)]],
    device float* next_norm_buf [[buffer(7)]],
    device half* dst_h [[buffer(8)]],
    device int8_t* dst_i8 [[buffer(9)]],
    device float* dst_sx [[buffer(10)]],
    constant HcFusedParams& p [[buffer(11)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    (void)next_norm_buf;
    (void)dst_h;
    int t = int(tgid);
    if (t >= p.b_cnt) return;
    int n4 = p.n_embd >> 2;
    ulong t4 = ulong(t) * ulong(n4);
    ulong base4 = ulong(t) * ulong(4 * n4);
    const device float4* nr4 = reinterpret_cast<const device float4*>(norm_in) + t4;
    const device half4* nrh4 = reinterpret_cast<const device half4*>(norm_in) + t4;
    const device float4* gw4 = reinterpret_cast<const device float4*>(gate_w);
    const device float4* sh4 = reinterpret_cast<const device float4*>(sh_out) + t4;
    const device half4* shh4 = reinterpret_cast<const device half4*>(sh_out) + t4;
    const device half4* sl4 = reinterpret_cast<const device half4*>(moe_slots) + ulong(t) * 8ul * ulong(n4);
    device half4* st4 = reinterpret_cast<device half4*>(streams_h) + base4;
    const device float4* wn4 = reinterpret_cast<const device float4*>(w_next);
    device char4* i8_4 = reinterpret_cast<device char4*>(dst_i8) + base4;

    threadgroup float sm[4][8];
    threadgroup float sm_g[8];
    float gacc = 0.0f;
    if ((p.flag & 4) != 0) {
        for (int i = int(tid); i < n4; i += 256) gacc += dot(float4(nrh4[i]), gw4[i]);
    } else {
        for (int i = int(tid); i < n4; i += 256) gacc += dot(nr4[i], gw4[i]);
    }
    gacc = simd_sum(gacc);
    if (lane == 0u) sm_g[sg] = gacc;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float sg_val = 1.0f / (1.0f + exp(-(((sm_g[0] + sm_g[1]) + (sm_g[2] + sm_g[3])) + ((sm_g[4] + sm_g[5]) + (sm_g[6] + sm_g[7])))));

    const device float* gs = inject_g + ulong(t) * 4ul;
    float4 g0 = float4(gs[0]), g1 = float4(gs[1]), g2 = float4(gs[2]), g3 = float4(gs[3]);
    float4 sgv = float4(sg_val);
    float4 r0[2], r1[2], r2[2], r3[2];
    float ss0 = 0.0f, ss1 = 0.0f, ss2 = 0.0f, ss3 = 0.0f;
    bool sh_f16 = ((p.flag & 2) != 0);
    if (n4 == 512) {
        int i0 = int(tid) * 2;
        ulong u0 = ulong(tid);
        const device uint4* sl8 = reinterpret_cast<const device uint4*>(sl4);
        device uint4* st8 = reinterpret_cast<device uint4*>(st4);
        uint4 s0u = sl8[u0];
        uint4 s1u = sl8[256ul + u0];
        uint4 s2u = sl8[512ul + u0];
        uint4 s3u = sl8[768ul + u0];
        uint4 s4u = sl8[1024ul + u0];
        uint4 s5u = sl8[1280ul + u0];
        uint4 s6u = sl8[1536ul + u0];
        uint4 s7u = sl8[1792ul + u0];
        float4 ma0 = (float4(as_type<half4>(s0u.xy)) + float4(as_type<half4>(s1u.xy)))
                   + (float4(as_type<half4>(s2u.xy)) + float4(as_type<half4>(s3u.xy)))
                   + (float4(as_type<half4>(s4u.xy)) + float4(as_type<half4>(s5u.xy)))
                   + (float4(as_type<half4>(s6u.xy)) + float4(as_type<half4>(s7u.xy)));
        float4 ma1 = (float4(as_type<half4>(s0u.zw)) + float4(as_type<half4>(s1u.zw)))
                   + (float4(as_type<half4>(s2u.zw)) + float4(as_type<half4>(s3u.zw)))
                   + (float4(as_type<half4>(s4u.zw)) + float4(as_type<half4>(s5u.zw)))
                   + (float4(as_type<half4>(s6u.zw)) + float4(as_type<half4>(s7u.zw)));
        float4 sv0, sv1;
        if (sh_f16) {
            uint4 sh8 = reinterpret_cast<const device uint4*>(shh4)[u0];
            sv0 = float4(as_type<half4>(sh8.xy));
            sv1 = float4(as_type<half4>(sh8.zw));
        } else {
            sv0 = sh4[i0];
            sv1 = sh4[i0 + 1];
        }
        float4 dv0 = fma(sgv, sv0, ma0);
        float4 dv1 = fma(sgv, sv1, ma1);
        uint4 x0u = st8[u0];
        uint4 x1u = st8[256ul + u0];
        uint4 x2u = st8[512ul + u0];
        uint4 x3u = st8[768ul + u0];
        r0[0] = fma(g0, dv0, float4(as_type<half4>(x0u.xy)));
        r0[1] = fma(g0, dv1, float4(as_type<half4>(x0u.zw)));
        r1[0] = fma(g1, dv0, float4(as_type<half4>(x1u.xy)));
        r1[1] = fma(g1, dv1, float4(as_type<half4>(x1u.zw)));
        r2[0] = fma(g2, dv0, float4(as_type<half4>(x2u.xy)));
        r2[1] = fma(g2, dv1, float4(as_type<half4>(x2u.zw)));
        r3[0] = fma(g3, dv0, float4(as_type<half4>(x3u.xy)));
        r3[1] = fma(g3, dv1, float4(as_type<half4>(x3u.zw)));
        st8[u0] = uint4(as_type<uint2>(half4(r0[0])), as_type<uint2>(half4(r0[1])));
        st8[256ul + u0] = uint4(as_type<uint2>(half4(r1[0])), as_type<uint2>(half4(r1[1])));
        st8[512ul + u0] = uint4(as_type<uint2>(half4(r2[0])), as_type<uint2>(half4(r2[1])));
        st8[768ul + u0] = uint4(as_type<uint2>(half4(r3[0])), as_type<uint2>(half4(r3[1])));
        ss0 = dot(r0[0], r0[0]) + dot(r0[1], r0[1]);
        ss1 = dot(r1[0], r1[0]) + dot(r1[1], r1[1]);
        ss2 = dot(r2[0], r2[0]) + dot(r2[1], r2[1]);
        ss3 = dot(r3[0], r3[0]) + dot(r3[1], r3[1]);
    } else {
        #pragma unroll
        for (int k = 0; k < 2; ++k) {
            int i = int(tid) + k * 256;
            if (i < n4) {
                ulong ui = ulong(i);
                ulong un = ulong(n4);
                float4 ma = (float4(sl4[ui]) + float4(sl4[un + ui]))
                          + (float4(sl4[2ul * un + ui]) + float4(sl4[3ul * un + ui]))
                          + (float4(sl4[4ul * un + ui]) + float4(sl4[5ul * un + ui]))
                          + (float4(sl4[6ul * un + ui]) + float4(sl4[7ul * un + ui]));
                float4 sv = sh_f16 ? float4(shh4[i]) : sh4[i];
                float4 dv = fma(sgv, sv, ma);
                float4 v0 = fma(g0, dv, float4(st4[i]));
                float4 v1 = fma(g1, dv, float4(st4[n4 + i]));
                float4 v2 = fma(g2, dv, float4(st4[2 * n4 + i]));
                float4 v3 = fma(g3, dv, float4(st4[3 * n4 + i]));
                st4[i] = half4(v0);
                st4[n4 + i] = half4(v1);
                st4[2 * n4 + i] = half4(v2);
                st4[3 * n4 + i] = half4(v3);
                r0[k] = v0; r1[k] = v1; r2[k] = v2; r3[k] = v3;
                ss0 += dot(v0, v0);
                ss1 += dot(v1, v1);
                ss2 += dot(v2, v2);
                ss3 += dot(v3, v3);
            }
        }
    }
    ss0 = simd_sum(ss0); ss1 = simd_sum(ss1); ss2 = simd_sum(ss2); ss3 = simd_sum(ss3);
    if (lane == 0u) { sm[0][sg] = ss0; sm[1][sg] = ss1; sm[2][sg] = ss2; sm[3][sg] = ss3; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float inv_e = 1.0f / float(p.n_embd);
    float inv0 = rsqrt((((sm[0][0] + sm[0][1]) + (sm[0][2] + sm[0][3])) + ((sm[0][4] + sm[0][5]) + (sm[0][6] + sm[0][7]))) * inv_e + p.eps);
    float inv1 = rsqrt((((sm[1][0] + sm[1][1]) + (sm[1][2] + sm[1][3])) + ((sm[1][4] + sm[1][5]) + (sm[1][6] + sm[1][7]))) * inv_e + p.eps);
    float inv2 = rsqrt((((sm[2][0] + sm[2][1]) + (sm[2][2] + sm[2][3])) + ((sm[2][4] + sm[2][5]) + (sm[2][6] + sm[2][7]))) * inv_e + p.eps);
    float inv3 = rsqrt((((sm[3][0] + sm[3][1]) + (sm[3][2] + sm[3][3])) + ((sm[3][4] + sm[3][5]) + (sm[3][6] + sm[3][7]))) * inv_e + p.eps);

    float mx = 0.0f;
    if (n4 == 512) {
        int i0 = int(tid) * 2;
        #pragma unroll
        for (int k = 0; k < 2; ++k) {
            int i = i0 + k;
            float4 o0 = r0[k] * (inv0 * wn4[i]);
            float4 o1 = r1[k] * (inv1 * wn4[512 + i]);
            float4 o2 = r2[k] * (inv2 * wn4[1024 + i]);
            float4 o3 = r3[k] * (inv3 * wn4[1536 + i]);
            r0[k] = o0; r1[k] = o1; r2[k] = o2; r3[k] = o3;
            float4 am = fmax(fmax(fabs(o0), fabs(o1)), fmax(fabs(o2), fabs(o3)));
            mx = fmax(mx, fmax(fmax(am.x, am.y), fmax(am.z, am.w)));
        }
    } else {
        #pragma unroll
        for (int k = 0; k < 2; ++k) {
            int i = int(tid) + k * 256;
            if (i < n4) {
                float4 o0 = r0[k] * (inv0 * wn4[i]);
                float4 o1 = r1[k] * (inv1 * wn4[n4 + i]);
                float4 o2 = r2[k] * (inv2 * wn4[2 * n4 + i]);
                float4 o3 = r3[k] * (inv3 * wn4[3 * n4 + i]);
                r0[k] = o0; r1[k] = o1; r2[k] = o2; r3[k] = o3;
                float4 am = fmax(fmax(fabs(o0), fabs(o1)), fmax(fabs(o2), fabs(o3)));
                mx = fmax(mx, fmax(fmax(am.x, am.y), fmax(am.z, am.w)));
            }
        }
    }
    mx = simd_max(mx);
    if (lane == 0u) sm_g[sg] = mx;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float rmx = fmax(fmax(fmax(sm_g[0], sm_g[1]), fmax(sm_g[2], sm_g[3])), fmax(fmax(sm_g[4], sm_g[5]), fmax(sm_g[6], sm_g[7])));
    if (tid == 0u) dst_sx[t] = rmx * (1.0f / 127.0f);
    float inv_q = (rmx > 1e-8f) ? (127.0f / rmx) : 0.0f;
    if (n4 == 512) {
        ulong u0 = ulong(tid);
        device uint2* i8_8 = reinterpret_cast<device uint2*>(i8_4);
        i8_8[u0] = uint2(as_type<uint>(char4(clamp(rint(r0[0] * inv_q), -127.0f, 127.0f))), as_type<uint>(char4(clamp(rint(r0[1] * inv_q), -127.0f, 127.0f))));
        i8_8[256ul + u0] = uint2(as_type<uint>(char4(clamp(rint(r1[0] * inv_q), -127.0f, 127.0f))), as_type<uint>(char4(clamp(rint(r1[1] * inv_q), -127.0f, 127.0f))));
        i8_8[512ul + u0] = uint2(as_type<uint>(char4(clamp(rint(r2[0] * inv_q), -127.0f, 127.0f))), as_type<uint>(char4(clamp(rint(r2[1] * inv_q), -127.0f, 127.0f))));
        i8_8[768ul + u0] = uint2(as_type<uint>(char4(clamp(rint(r3[0] * inv_q), -127.0f, 127.0f))), as_type<uint>(char4(clamp(rint(r3[1] * inv_q), -127.0f, 127.0f))));
    } else {
        #pragma unroll
        for (int k = 0; k < 2; ++k) {
            int i = int(tid) + k * 256;
            if (i < n4) {
                i8_4[i] = char4(clamp(rint(r0[k] * inv_q), -127.0f, 127.0f));
                i8_4[n4 + i] = char4(clamp(rint(r1[k] * inv_q), -127.0f, 127.0f));
                i8_4[2 * n4 + i] = char4(clamp(rint(r2[k] * inv_q), -127.0f, 127.0f));
                i8_4[3 * n4 + i] = char4(clamp(rint(r3[k] * inv_q), -127.0f, 127.0f));
            }
        }
    }
}
