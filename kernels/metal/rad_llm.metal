struct RadLlmEmbedParams { int n_embd; int B; int fmt; float scale; };
struct RadLlmRmsParams { int n; int B; float eps; float offset; };
struct RadLlmBiasParams { int n; int B; };
struct RadLlmQkRopeParams {
    int B; int n_head; int n_head_kv; int dh; int rope_dim; int max_ctx;
    float rope_theta; float eps; int neox; float norm_offset;
    int has_qn; int has_kn; int store_kv;
};
struct RadLlmGqaDecParams {
    int seq_len; int n_head; int n_head_kv; int dh; int max_ctx; int swa_window; float softcap;
};
struct RadLlmGqaPreParams {
    int pos0; int B; int n_head; int n_head_kv; int dh; int max_ctx; int swa_window; float softcap; int use_mask;
};
struct RadLlmActParams { int n; int B; int act_kind; int write_q8; };

inline void mtl_store_q8_1_warp(device q8_1_blk* dst, float v, uint lane) {
    float amax = simd_max(fabs(v));
    float d = amax / 127.0f;
    float inv_q = amax > 0.0f ? (127.0f / amax) : 0.0f;
    int qi = clamp(int(rint(v * inv_q)), -127, 127);
    int qsum = simd_sum(qi);
    int q1 = simd_shuffle_down(qi, 1);
    int q2 = simd_shuffle_down(qi, 2);
    int q3 = simd_shuffle_down(qi, 3);
    if (lane == 0u) {
        dst->d = d;
        dst->s = qsum;
    }
    if ((lane & 3u) == 0u) {
        dst->q[lane >> 2] = char4(char(qi), char(q1), char(q2), char(q3));
    }
}

inline void mtl_store_q8_1_quad(device q8_1_blk* dst, float4 v, uint lane) {
    uint sub = lane & 7u;
    float4 av = fabs(v);
    float amax = fmax(fmax(av.x, av.y), fmax(av.z, av.w));
    amax = fmax(amax, simd_shuffle_xor(amax, 1u));
    amax = fmax(amax, simd_shuffle_xor(amax, 2u));
    amax = fmax(amax, simd_shuffle_xor(amax, 4u));
    float d = amax * (1.0f / 127.0f);
    float inv_q = amax > 0.0f ? (127.0f / amax) : 0.0f;
    int4 qi = clamp(int4(rint(v * inv_q)), int4(-127), int4(127));
    int qsum = (qi.x + qi.y) + (qi.z + qi.w);
    qsum += simd_shuffle_xor(qsum, 1u);
    qsum += simd_shuffle_xor(qsum, 2u);
    qsum += simd_shuffle_xor(qsum, 4u);
    if (sub == 0u) {
        dst->d = d;
        dst->s = qsum;
    }
    dst->q[sub] = char4(char(qi.x), char(qi.y), char(qi.z), char(qi.w));
}

kernel void mtl_rad_llm_embed_lookup(
    device const uchar* embd [[buffer(0)]],
    device const int* d_toks [[buffer(1)]],
    device float* out [[buffer(2)]],
    constant RadLlmEmbedParams& p [[buffer(3)]],
    uint gid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint tpg [[threads_per_threadgroup]])
{
    int b = int(gid);
    if (b >= p.B) return;
    int tok = d_toks[b];
    device float* dst = out + ulong(b) * ulong(p.n_embd);
    if (p.fmt == 8) {
        int nblk = p.n_embd >> 5;
        device const uchar* row = embd + ulong(tok) * ulong(nblk) * 34ul;
        for (int i = int(tid); i < p.n_embd; i += int(tpg)) {
            int bi = i >> 5;
            int j = i & 31;
            device const uchar* blk = row + ulong(bi) * 34ul;
            ushort dh_bits = ushort(blk[0]) | (ushort(blk[1]) << 8);
            float d = float(as_type<half>(dh_bits));
            float q = float(char(blk[2 + j]));
            dst[i] = d * q * p.scale;
        }
    } else if (p.fmt == 41) {
        int nblk = p.n_embd >> 7;
        device const uchar* row = embd + ulong(tok) * ulong(nblk) * 18ul;
        for (int i = int(tid); i < p.n_embd; i += int(tpg)) {
            int bi = i >> 7;
            int j = i & 127;
            device const uchar* blk = row + ulong(bi) * 18ul;
            ushort dh_bits = ushort(blk[0]) | (ushort(blk[1]) << 8);
            float d = float(as_type<half>(dh_bits));
            float sgn = ((blk[2 + (j >> 3)] >> (j & 7)) & 1u) ? 1.0f : -1.0f;
            dst[i] = d * sgn * p.scale;
        }
    } else if (p.fmt == 42) {
        int nblk = p.n_embd >> 6;
        device const uchar* row = embd + ulong(tok) * ulong(nblk) * 18ul;
        for (int i = int(tid); i < p.n_embd; i += int(tpg)) {
            int bi = i >> 6;
            int j = i & 63;
            device const uchar* blk = row + ulong(bi) * 18ul;
            ushort dh_bits = ushort(blk[0]) | (ushort(blk[1]) << 8);
            float d = float(as_type<half>(dh_bits));
            int q = int((blk[2 + (j >> 2)] >> ((j & 3) * 2)) & 3u) - 1;
            dst[i] = d * float(q) * p.scale;
        }
    } else if (p.fmt == 2) {
        int nblk = p.n_embd >> 5;
        ulong qb = ulong(nblk) * 16ul;
        ulong rb = qb + ((ulong(nblk) * 2ul + 15ul) & ~15ul);
        device const uchar* row = embd + ulong(tok) * rb;
        device const half* dp = reinterpret_cast<device const half*>(row + qb);
        for (int i = int(tid); i < p.n_embd; i += int(tpg)) {
            int bi = i >> 5;
            int j = i & 31;
            uchar by = row[bi * 16 + (j & 15)];
            dst[i] = float(dp[bi]) * float(int(j < 16 ? (by & 0x0fu) : (by >> 4)) - 8) * p.scale;
        }
    } else if (p.fmt == 30) {
        device const ushort* row = reinterpret_cast<device const ushort*>(embd) + ulong(tok) * ulong(p.n_embd);
        for (int i = int(tid); i < p.n_embd; i += int(tpg)) {
            dst[i] = bf16_to_f32(row[i]) * p.scale;
        }
    } else {
        device const float* row = reinterpret_cast<device const float*>(embd) + ulong(tok) * ulong(p.n_embd);
        for (int i = int(tid); i < p.n_embd; i += int(tpg)) {
            dst[i] = row[i] * p.scale;
        }
    }
}

kernel void mtl_rad_llm_rmsnorm(
    device const float* x [[buffer(0)]],
    device const float* w [[buffer(1)]],
    device float* y [[buffer(2)]],
    constant RadLlmRmsParams& p [[buffer(3)]],
    uint gid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    int row = int(gid);
    if (row >= p.B) return;
    device const float* xr = x + ulong(row) * ulong(p.n);
    device float* yr = y + ulong(row) * ulong(p.n);
    float sum = 0.0f;
    for (int i = int(tid); i < p.n; i += 256) {
        float v = xr[i];
        sum += v * v;
    }
    sum = simd_sum(sum);
    threadgroup float sm[8];
    if (lane == 0) sm[sg] = sum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0) {
        float tot = 0.0f;
        for (int i = 0; i < 8; ++i) tot += sm[i];
        sm[0] = rsqrt(tot / float(p.n) + p.eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float inv = sm[0];
    for (int i = int(tid); i < p.n; i += 256) {
        yr[i] = xr[i] * inv * (w[i] + p.offset);
    }
}

kernel void mtl_rad_llm_add_bias(
    device float* y [[buffer(0)]],
    device const float* bias [[buffer(1)]],
    constant RadLlmBiasParams& p [[buffer(2)]],
    uint2 gid [[thread_position_in_grid]])
{
    int i = int(gid.x);
    int b = int(gid.y);
    if (i < p.n && b < p.B) {
        y[ulong(b) * ulong(p.n) + ulong(i)] += bias[i];
    }
}

kernel void mtl_rad_llm_res_add_batch(
    device float* x [[buffer(0)]],
    device const float* delta [[buffer(1)]],
    constant RadLlmBiasParams& p [[buffer(2)]],
    uint2 gid [[thread_position_in_grid]])
{
    int i = int(gid.x);
    int b = int(gid.y);
    if (i < p.n && b < p.B) {
        ulong idx = ulong(b) * ulong(p.n) + ulong(i);
        x[idx] += delta[idx];
    }
}

kernel void mtl_rad_llm_qk_norm_rope_kv(
    device float* q [[buffer(0)]],
    device float* k [[buffer(1)]],
    device const float* v [[buffer(2)]],
    device const float* q_norm_w [[buffer(3)]],
    device const float* k_norm_w [[buffer(4)]],
    device half* kc [[buffer(5)]],
    device half* vc [[buffer(6)]],
    device const int* d_pos [[buffer(7)]],
    device const int* d_kv_pos [[buffer(8)]],
    constant RadLlmQkRopeParams& p [[buffer(9)]],
    uint2 gid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]])
{
    int h = int(gid.x);
    int t = int(gid.y);
    if (t >= p.B) return;
    int pos = d_pos[t];
    int kv_pos = d_kv_pos[t];
    int dh = p.dh;
    int half_r = p.rope_dim >> 1;
    threadgroup float sm_v[256];
    threadgroup float sm_sq[32];

    if (h < p.n_head) {
        device float* qh = q + (ulong(t) * ulong(p.n_head) + ulong(h)) * ulong(dh);
        float sq = 0.0f;
        for (int d = int(tid); d < dh; d += 32) {
            float val = qh[d];
            sm_v[d] = val;
            sq += val * val;
        }
        sq = simd_sum(sq);
        if (tid == 0) sm_sq[0] = rsqrt(sq / float(dh) + p.eps);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (p.has_qn != 0) {
            float inv = sm_sq[0];
            for (int d = int(tid); d < dh; d += 32) {
                sm_v[d] = sm_v[d] * inv * (q_norm_w[d] + p.norm_offset);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        if (p.neox == 2) {
            int half_dh = dh >> 1;
            for (int d = int(tid); d < dh; d += 32) qh[d] = sm_v[d];
            for (int i = int(tid); i < half_r; i += 32) {
                float ang = float(pos) * pow(p.rope_theta, -2.0f * float(i) / float(dh));
                float c = cos(ang);
                float s = sin(ang);
                int i0 = i;
                int i1 = i + half_dh;
                float x0 = sm_v[i0];
                float x1 = sm_v[i1];
                qh[i0] = x0 * c - x1 * s;
                qh[i1] = x0 * s + x1 * c;
            }
        } else {
            for (int i = int(tid); i < half_r; i += 32) {
                float ang = float(pos) * pow(p.rope_theta, -2.0f * float(i) / float(p.rope_dim));
                float c = cos(ang);
                float s = sin(ang);
                int i0 = p.neox != 0 ? i : (2 * i);
                int i1 = p.neox != 0 ? (i + half_r) : (2 * i + 1);
                float x0 = sm_v[i0];
                float x1 = sm_v[i1];
                qh[i0] = x0 * c - x1 * s;
                qh[i1] = x0 * s + x1 * c;
            }
            for (int d = p.rope_dim + int(tid); d < dh; d += 32) {
                qh[d] = sm_v[d];
            }
        }
    } else {
        int kh_idx = h - p.n_head;
        if (kh_idx >= p.n_head_kv) return;
        device float* kh = k + (ulong(t) * ulong(p.n_head_kv) + ulong(kh_idx)) * ulong(dh);
        device const float* vh = v + (ulong(t) * ulong(p.n_head_kv) + ulong(kh_idx)) * ulong(dh);
        float sq = 0.0f;
        for (int d = int(tid); d < dh; d += 32) {
            float val = kh[d];
            sm_v[d] = val;
            sq += val * val;
        }
        sq = simd_sum(sq);
        if (tid == 0) sm_sq[0] = rsqrt(sq / float(dh) + p.eps);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (p.has_kn != 0) {
            float inv = sm_sq[0];
            for (int d = int(tid); d < dh; d += 32) {
                sm_v[d] = sm_v[d] * inv * (k_norm_w[d] + p.norm_offset);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        if (p.neox == 2) {
            int half_dh = dh >> 1;
            for (int d = int(tid); d < dh; d += 32) kh[d] = sm_v[d];
            for (int i = int(tid); i < half_r; i += 32) {
                float ang = float(pos) * pow(p.rope_theta, -2.0f * float(i) / float(dh));
                float c = cos(ang);
                float s = sin(ang);
                int i0 = i;
                int i1 = i + half_dh;
                float x0 = sm_v[i0];
                float x1 = sm_v[i1];
                float r0 = x0 * c - x1 * s;
                float r1 = x0 * s + x1 * c;
                kh[i0] = r0;
                kh[i1] = r1;
                sm_v[i0] = r0;
                sm_v[i1] = r1;
            }
        } else {
            for (int i = int(tid); i < half_r; i += 32) {
                float ang = float(pos) * pow(p.rope_theta, -2.0f * float(i) / float(p.rope_dim));
                float c = cos(ang);
                float s = sin(ang);
                int i0 = p.neox != 0 ? i : (2 * i);
                int i1 = p.neox != 0 ? (i + half_r) : (2 * i + 1);
                float x0 = sm_v[i0];
                float x1 = sm_v[i1];
                float r0 = x0 * c - x1 * s;
                float r1 = x0 * s + x1 * c;
                kh[i0] = r0;
                kh[i1] = r1;
                sm_v[i0] = r0;
                sm_v[i1] = r1;
            }
            for (int d = p.rope_dim + int(tid); d < dh; d += 32) {
                kh[d] = sm_v[d];
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (p.store_kv != 0 && kv_pos >= 0 && kv_pos < p.max_ctx) {
            ulong off = (ulong(kv_pos) * ulong(p.n_head_kv) + ulong(kh_idx)) * ulong(dh);
            for (int d = int(tid); d < dh; d += 32) {
                kc[off + ulong(d)] = half(clamp(sm_v[d], -65500.0f, 65500.0f));
                vc[off + ulong(d)] = half(clamp(vh[d], -65500.0f, 65500.0f));
            }
        }
    }
}

kernel void mtl_rad_llm_gqa_decode(
    device const float* q [[buffer(0)]],
    device const half* kc [[buffer(1)]],
    device const half* vc [[buffer(2)]],
    device float* out [[buffer(3)]],
    constant RadLlmGqaDecParams& p [[buffer(4)]],
    uint gid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    int h = int(gid);
    if (h >= p.n_head) return;
    int kh = h * p.n_head_kv / p.n_head;
    int dh = p.dh;
    constexpr float kLog2E = 1.4426950408889634f;
    float scale = rsqrt(float(dh));
    int start = (p.swa_window > 0 && p.seq_len > p.swa_window) ? (p.seq_len - p.swa_window) : 0;

    if (dh == 128) {
        float q_sc = (p.softcap > 0.0f) ? scale : (scale * kLog2E);
        float4 qv = reinterpret_cast<device const float4*>(q + ulong(h) * 128ul)[lane] * q_sc;
        float m_loc = -1e30f;
        float l_loc = 0.0f;
        float4 o_loc = float4(0.0f);
        device const half4* kc4 = reinterpret_cast<device const half4*>(kc);
        device const half4* vc4 = reinterpret_cast<device const half4*>(vc);
        for (int s = start + int(sg); s < p.seq_len; s += 4) {
            ulong off4 = (ulong(s) * ulong(p.n_head_kv) + ulong(kh)) * 32ul + ulong(lane);
            float dot_v = simd_sum(dot(qv, float4(kc4[off4])));
            if (p.softcap > 0.0f) {
                dot_v = p.softcap * tanh(dot_v / p.softcap) * kLog2E;
            }
            float m_new = fmax(m_loc, dot_v);
            float exp_old = exp2(m_loc - m_new);
            float exp_cur = exp2(dot_v - m_new);
            l_loc = fma(l_loc, exp_old, exp_cur);
            o_loc = o_loc * exp_old + float4(vc4[off4]) * exp_cur;
            m_loc = m_new;
        }
        threadgroup float sm_m[4];
        threadgroup float sm_l[4];
        threadgroup float4 sm_o4[4 * 32];
        if (lane == 0u) {
            sm_m[sg] = m_loc;
            sm_l[sg] = l_loc;
        }
        sm_o4[sg * 32u + lane] = o_loc;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg == 0u) {
            float mg = fmax(fmax(sm_m[0], sm_m[1]), fmax(sm_m[2], sm_m[3]));
            float w0 = exp2(sm_m[0] - mg);
            float w1 = exp2(sm_m[1] - mg);
            float w2 = exp2(sm_m[2] - mg);
            float w3 = exp2(sm_m[3] - mg);
            float lg = sm_l[0] * w0 + sm_l[1] * w1 + sm_l[2] * w2 + sm_l[3] * w3;
            float inv_l = lg > 0.0f ? (1.0f / lg) : 0.0f;
            float4 acc = sm_o4[0 * 32 + lane] * w0
                       + sm_o4[1 * 32 + lane] * w1
                       + sm_o4[2 * 32 + lane] * w2
                       + sm_o4[3 * 32 + lane] * w3;
            reinterpret_cast<device float4*>(out + ulong(h) * 128ul)[lane] = acc * inv_l;
        }
        return;
    }

    float qv[8];
    int elems = (dh + 31) / 32;
    device const float* qh = q + ulong(h) * ulong(dh);
    for (int e = 0; e < elems; ++e) {
        int d = int(lane) + e * 32;
        qv[e] = (d < dh) ? qh[d] : 0.0f;
    }

    float m_loc = -1e30f;
    float l_loc = 0.0f;
    float o_loc[8] = {0, 0, 0, 0, 0, 0, 0, 0};

    for (int s = start + int(sg); s < p.seq_len; s += 4) {
        ulong off = (ulong(s) * ulong(p.n_head_kv) + ulong(kh)) * ulong(dh);
        float dot = 0.0f;
        for (int e = 0; e < elems; ++e) {
            int d = int(lane) + e * 32;
            if (d < dh) dot += qv[e] * float(kc[off + ulong(d)]);
        }
        dot = simd_sum(dot) * scale;
        if (p.softcap > 0.0f) {
            dot = p.softcap * tanh(dot / p.softcap);
        }
        float m_new = max(m_loc, dot);
        float exp_old = exp(m_loc - m_new);
        float exp_cur = exp(dot - m_new);
        l_loc = l_loc * exp_old + exp_cur;
        for (int e = 0; e < elems; ++e) {
            int d = int(lane) + e * 32;
            float vv = (d < dh) ? float(vc[off + ulong(d)]) : 0.0f;
            o_loc[e] = o_loc[e] * exp_old + exp_cur * vv;
        }
        m_loc = m_new;
    }

    threadgroup float sm_m[4];
    threadgroup float sm_l[4];
    threadgroup float sm_o[4 * 256];
    if (lane == 0) {
        sm_m[sg] = m_loc;
        sm_l[sg] = l_loc;
    }
    for (int e = 0; e < elems; ++e) {
        int d = int(lane) + e * 32;
        if (d < dh) sm_o[sg * 256 + d] = o_loc[e];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sg == 0) {
        float mg = max(max(sm_m[0], sm_m[1]), max(sm_m[2], sm_m[3]));
        float w0 = exp(sm_m[0] - mg);
        float w1 = exp(sm_m[1] - mg);
        float w2 = exp(sm_m[2] - mg);
        float w3 = exp(sm_m[3] - mg);
        float lg = sm_l[0] * w0 + sm_l[1] * w1 + sm_l[2] * w2 + sm_l[3] * w3;
        float inv_l = lg > 0.0f ? (1.0f / lg) : 0.0f;
        device float* oh = out + ulong(h) * ulong(dh);
        for (int e = 0; e < elems; ++e) {
            int d = int(lane) + e * 32;
            if (d < dh) {
                float acc = sm_o[0 * 256 + d] * w0
                          + sm_o[1 * 256 + d] * w1
                          + sm_o[2 * 256 + d] * w2
                          + sm_o[3 * 256 + d] * w3;
                oh[d] = acc * inv_l;
            }
        }
    }
}

struct RadLlmGqaSplitParams {
    int seq_len; int n_head; int n_head_kv; int dh; int swa_window; int n_splits; float softcap;
};

kernel void mtl_rad_llm_gqa_decode_split_p1(
    device const float* q [[buffer(0)]],
    device const half* kc [[buffer(1)]],
    device const half* vc [[buffer(2)]],
    device float* part [[buffer(3)]],
    constant RadLlmGqaSplitParams& p [[buffer(4)]],
    uint2 gid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    int h = int(gid.x);
    int sp = int(gid.y);
    if (h >= p.n_head || sp >= p.n_splits) return;
    int kh = h * p.n_head_kv / p.n_head;
    constexpr float kLog2E = 1.4426950408889634f;
    float scale = rsqrt(128.0f);
    float q_sc = (p.softcap > 0.0f) ? scale : (scale * kLog2E);
    int start = (p.swa_window > 0 && p.seq_len > p.swa_window) ? (p.seq_len - p.swa_window) : 0;
    int total = p.seq_len - start;
    int chunk = (total + p.n_splits - 1) / p.n_splits;
    int s_beg = start + sp * chunk;
    int s_end = min(p.seq_len, s_beg + chunk);

    float4 qv = reinterpret_cast<device const float4*>(q + ulong(h) * 128ul)[lane] * q_sc;
    float m_loc = -1e30f;
    float l_loc = 0.0f;
    float4 o_loc = float4(0.0f);
    device const half4* kc4 = reinterpret_cast<device const half4*>(kc);
    device const half4* vc4 = reinterpret_cast<device const half4*>(vc);
    for (int s = s_beg + int(sg); s < s_end; s += 4) {
        ulong off4 = (ulong(s) * ulong(p.n_head_kv) + ulong(kh)) * 32ul + ulong(lane);
        float dot_v = simd_sum(dot(qv, float4(kc4[off4])));
        if (p.softcap > 0.0f) {
            dot_v = p.softcap * tanh(dot_v / p.softcap) * kLog2E;
        }
        float m_new = fmax(m_loc, dot_v);
        float exp_old = exp2(m_loc - m_new);
        float exp_cur = exp2(dot_v - m_new);
        l_loc = fma(l_loc, exp_old, exp_cur);
        o_loc = o_loc * exp_old + float4(vc4[off4]) * exp_cur;
        m_loc = m_new;
    }

    threadgroup float sm_m[4];
    threadgroup float sm_l[4];
    threadgroup float4 sm_o4[4 * 32];
    if (lane == 0u) {
        sm_m[sg] = m_loc;
        sm_l[sg] = l_loc;
    }
    sm_o4[sg * 32u + lane] = o_loc;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sg == 0u) {
        float mg = fmax(fmax(sm_m[0], sm_m[1]), fmax(sm_m[2], sm_m[3]));
        float w0 = exp2(sm_m[0] - mg);
        float w1 = exp2(sm_m[1] - mg);
        float w2 = exp2(sm_m[2] - mg);
        float w3 = exp2(sm_m[3] - mg);
        float lg = sm_l[0] * w0 + sm_l[1] * w1 + sm_l[2] * w2 + sm_l[3] * w3;
        float4 acc = sm_o4[0 * 32 + lane] * w0
                   + sm_o4[1 * 32 + lane] * w1
                   + sm_o4[2 * 32 + lane] * w2
                   + sm_o4[3 * 32 + lane] * w3;
        ulong base = (ulong(h) * ulong(p.n_splits) + ulong(sp)) * 132ul;
        if (lane == 0u) {
            part[base + 0ul] = mg;
            part[base + 1ul] = lg;
        }
        reinterpret_cast<device float4*>(part + base + 4ul)[lane] = acc;
    }
}

kernel void mtl_rad_llm_gqa_decode_split_p2(
    device const float* part [[buffer(0)]],
    device float* out [[buffer(1)]],
    constant RadLlmGqaSplitParams& p [[buffer(2)]],
    uint gid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]])
{
    int h = int(gid);
    if (h >= p.n_head) return;
    float mg = -1e30f;
    for (int sp = 0; sp < p.n_splits; ++sp) {
        ulong base = (ulong(h) * ulong(p.n_splits) + ulong(sp)) * 132ul;
        mg = fmax(mg, part[base]);
    }
    float lg = 0.0f;
    float4 acc = float4(0.0f);
    for (int sp = 0; sp < p.n_splits; ++sp) {
        ulong base = (ulong(h) * ulong(p.n_splits) + ulong(sp)) * 132ul;
        float w = exp2(part[base] - mg);
        lg = fma(part[base + 1ul], w, lg);
        acc += reinterpret_cast<device const float4*>(part + base + 4ul)[lane] * w;
    }
    float inv_l = lg > 0.0f ? (1.0f / lg) : 0.0f;
    reinterpret_cast<device float4*>(out + ulong(h) * 128ul)[lane] = acc * inv_l;
}

kernel void mtl_rad_llm_gqa_prefill(
    device const float* q [[buffer(0)]],
    device const half* kc [[buffer(1)]],
    device const half* vc [[buffer(2)]],
    device const int* d_mask [[buffer(3)]],
    device float* out [[buffer(4)]],
    constant RadLlmGqaPreParams& p [[buffer(5)]],
    uint2 gid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    int h = int(gid.x);
    int t = int(gid.y) * 4 + int(sg);
    if (h >= p.n_head || t >= p.B) return;
    int kh = h * p.n_head_kv / p.n_head;
    int dh = p.dh;
    float scale = rsqrt(float(dh));
    int qpos = p.pos0 + t;
    int end = qpos + 1;
    int start = (p.swa_window > 0 && end > p.swa_window) ? (end - p.swa_window) : 0;

    int elems = (dh + 31) / 32;
    float qv[8];
    float ov[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    device const float* qh = q + (ulong(t) * ulong(p.n_head) + ulong(h)) * ulong(dh);
    for (int e = 0; e < elems; ++e) {
        int d = int(lane) + e * 32;
        qv[e] = (d < dh) ? qh[d] : 0.0f;
    }

    float m_loc = -1e30f;
    float l_loc = 0.0f;
    for (int s = start; s < end; ++s) {
        if (p.use_mask != 0 && s >= p.pos0 && s < p.pos0 + p.B) {
            if (d_mask[s - p.pos0] == 0) continue;
        }
        ulong off = (ulong(s) * ulong(p.n_head_kv) + ulong(kh)) * ulong(dh);
        float dot = 0.0f;
        for (int e = 0; e < elems; ++e) {
            int d = int(lane) + e * 32;
            if (d < dh) dot += qv[e] * float(kc[off + ulong(d)]);
        }
        dot = simd_sum(dot) * scale;
        if (p.softcap > 0.0f) {
            dot = p.softcap * tanh(dot / p.softcap);
        }
        float m_new = max(m_loc, dot);
        float exp_old = exp(m_loc - m_new);
        float exp_cur = exp(dot - m_new);
        l_loc = l_loc * exp_old + exp_cur;
        for (int e = 0; e < elems; ++e) {
            int d = int(lane) + e * 32;
            float vv = (d < dh) ? float(vc[off + ulong(d)]) : 0.0f;
            ov[e] = ov[e] * exp_old + exp_cur * vv;
        }
        m_loc = m_new;
    }
    float inv_l = l_loc > 0.0f ? (1.0f / l_loc) : 0.0f;
    device float* oh = out + (ulong(t) * ulong(p.n_head) + ulong(h)) * ulong(dh);
    for (int e = 0; e < elems; ++e) {
        int d = int(lane) + e * 32;
        if (d < dh) oh[d] = ov[e] * inv_l;
    }
}

kernel void mtl_rad_llm_act_mul_f32(
    device const float4* gate [[buffer(0)]],
    device const float4* up [[buffer(1)]],
    device float4* out_f32 [[buffer(2)]],
    constant RadLlmActParams& p [[buffer(3)]],
    uint gid [[thread_position_in_grid]])
{
    ulong tot4 = (ulong(p.B) * ulong(p.n)) >> 2;
    if (ulong(gid) >= tot4) return;
    float4 g = gate[gid];
    float4 u = up[gid];
    float4 act;
    if (p.act_kind == 4) {
        float4 r = max(g, float4(0.0f));
        act = 16.0f * tanh((r * r) * 0.0625f);
    } else if (p.act_kind == 3) {
        float4 gc = min(g, float4(10.0f));
        float4 uc = clamp(u, float4(-10.0f), float4(10.0f));
        act = (gc / (1.0f + exp(-gc))) * uc;
    } else if (p.act_kind == 1) {
        float4 gc = clamp(g, -10.0f, 10.0f);
        float4 c = clamp(0.7978845608f * (gc + 0.044715f * gc * gc * gc), -10.0f, 10.0f);
        act = 0.5f * g * (1.0f + tanh(c)) * u;
    } else {
        act = (g / (1.0f + exp(-g))) * u;
    }
    out_f32[gid] = act;
}

kernel void mtl_rad_llm_act_mul_q8(
    device const float* gate [[buffer(0)]],
    device const float* up [[buffer(1)]],
    device float* out_f32 [[buffer(2)]],
    device q8_1_blk* out_q8 [[buffer(3)]],
    constant RadLlmActParams& p [[buffer(4)]],
    uint2 gid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    int blk = int(gid.x) * 4 + int(sg);
    int b = int(gid.y);
    int nblk = p.n >> 5;
    if (blk >= nblk || b >= p.B) return;
    int col = blk * 32 + int(lane);
    ulong idx = ulong(b) * ulong(p.n) + ulong(col);
    float g = gate[idx];
    float u = up[idx];
    float act;
    if (p.act_kind == 4) {
        float r = max(g, 0.0f);
        act = 16.0f * tanh((r * r) * 0.0625f);
    } else if (p.act_kind == 3) {
        float gc = min(g, 10.0f);
        float uc = clamp(u, -10.0f, 10.0f);
        act = (gc / (1.0f + exp(-gc))) * uc;
    } else if (p.act_kind == 1) {
        float gc = clamp(g, -10.0f, 10.0f);
        float c = clamp(0.7978845608f * (gc + 0.044715f * gc * gc * gc), -10.0f, 10.0f);
        act = 0.5f * g * (1.0f + tanh(c)) * u;
    } else {
        act = (g / (1.0f + exp(-g))) * u;
    }
    out_f32[idx] = act;
    if (p.write_q8 != 0) {
        float amax = simd_max(fabs(act));
        float d = amax / 127.0f;
        float inv = d > 0.0f ? (1.0f / d) : 0.0f;
        int q = clamp(int(rint(act * inv)), -127, 127);
        int sumi = simd_sum(q);
        threadgroup char sm_q[128];
        sm_q[sg * 32 + lane] = char(q);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (lane < 8) {
            device q8_1_blk& dst = out_q8[ulong(b) * ulong(nblk) + ulong(blk)];
            if (lane == 0) {
                dst.d = d;
                dst.s = sumi;
            }
            int o = int(sg) * 32 + int(lane) * 4;
            dst.q[lane] = char4(sm_q[o], sm_q[o + 1], sm_q[o + 2], sm_q[o + 3]);
        }
    }
}

kernel void mtl_mix_batch_1_576(
    const device float* blocks [[buffer(0)]],
    const device float* cur [[buffer(1)]],
    const device float* query [[buffer(2)]],
    const device float* w0 [[buffer(3)]],
    const device float* w1 [[buffer(4)]],
    const device float* w2 [[buffer(5)]],
    device float* out [[buffer(6)]],
    constant MixBatchParams& p [[buffer(7)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]])
{
    (void)w1; (void)w2;
    int t = int(tgid.y);
    int n_states = p.n_blocks + 1;
    uint wid = tid >> 5;
    float inv_sqrt_d = rsqrt(float(p.n_embd));
    float4 qv = reinterpret_cast<const device float4*>(query)[tid];
    float4 cv = reinterpret_cast<const device float4*>(cur + ulong(t) * ulong(p.n_embd))[tid];
    device float4* ov = reinterpret_cast<device float4*>(out + ulong(t) * ulong(p.n_embd));

    threadgroup float red_ss[16][18];
    threadgroup float red_dt[16][18];
    threadgroup float scores[16];
    float4 bv[12];
    for (int s = 0; s < n_states; ++s) {
        float4 v;
        if (s < p.n_blocks) {
            v = reinterpret_cast<const device float4*>(blocks + (ulong(s) * ulong(p.max_B) + ulong(t)) * ulong(p.n_embd))[tid];
            if (s < 12) bv[s] = v;
        } else {
            v = cv;
        }
        float ss = simd_sum(dot(v, v));
        float dt = simd_sum(dot(v, qv));
        if ((tid & 31u) == 0u) { red_ss[s][wid] = ss; red_dt[s][wid] = dt; }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint lane = tid & 31u;
    if (int(wid) < n_states) {
        float tss = simd_sum((lane < 18u) ? red_ss[wid][lane] : 0.0f);
        float tdt = simd_sum((lane < 18u) ? red_dt[wid][lane] : 0.0f);
        if (lane == 0u) {
            float inv = rsqrt(tss / float(p.n_embd) + 1e-6f);
            red_ss[wid][0] = inv;
            scores[wid] = tdt * inv * inv_sqrt_d;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (wid == 0u) {
        float sc = (int(lane) < n_states) ? scores[lane] : -1e30f;
        float mx = simd_max(sc);
        float ex = (int(lane) < n_states) ? exp(sc - mx) : 0.0f;
        float inv_sum = 1.0f / simd_sum(ex);
        if (int(lane) < n_states) scores[lane] = ex * inv_sum * red_ss[lane][0];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float4 acc = scores[p.n_blocks] * cv;
    int lim = min(p.n_blocks, 12);
    for (int s = 0; s < lim; ++s) acc = fma(float4(scores[s]), bv[s], acc);
    for (int s = 12; s < p.n_blocks; ++s) {
        float4 v = reinterpret_cast<const device float4*>(blocks + (ulong(s) * ulong(p.max_B) + ulong(t)) * ulong(p.n_embd))[tid];
        acc = fma(float4(scores[s]), v, acc);
    }
    if (p.has_w0) {
        float oss = simd_sum(dot(acc, acc));
        threadgroup float red_o[18];
        threadgroup float inv_out;
        if (lane == 0u) red_o[wid] = oss;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (wid == 0u) {
            float tot = simd_sum((lane < 18u) ? red_o[lane] : 0.0f);
            if (lane == 0u) inv_out = rsqrt(tot / float(p.n_embd) + 1e-6f);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float4 wv = reinterpret_cast<const device float4*>(w0)[tid];
        acc = acc * inv_out * wv;
    }
    ov[tid] = acc;
}

kernel void mtl_moe_gu_prefill_m32(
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
    uint3 ntg [[threadgroups_per_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    int exp_id = exp_counts[128 + int(tgid.y)];
    if (exp_id < 0) return;
    int cnt = exp_counts[exp_id];
    if (cnt == 0) return;
    int off0 = exp_offsets[exp_id];
    int row_base = int(tgid.x) * 32;
    int nblk_k = p.k >> 5;
    int nblk_ff = p.n_ff >> 5;
    float sc = p.has_scales ? scales[exp_id] : 1.0f;

    threadgroup int sm_tids[32];
    threadgroup int sm_sids[32];
    threadgroup half smA[32][72];
    threadgroup half smBg[32][72];
    threadgroup half smBu[32][72];
    ulong rbytes = q4_soa_row_bytes(nblk_k);
    ulong exp_bytes = ulong(2 * p.n_ff) * rbytes;
    const device uchar* base = W + ulong(exp_id) * exp_bytes;
    uint sg = tid >> 5;
    uint sg_m = (sg >> 1) * 16u;
    uint sg_n = (sg & 1u) * 16u;
    int z_step = int(ntg.z) * 32;
    for (int t0 = int(tgid.z) * 32; t0 < cnt; t0 += z_step) {
    int nt = min(32, cnt - t0);
    if (int(tid) < nt) {
        sm_tids[tid] = tok_sorted[off0 + t0 + int(tid)];
        sm_sids[tid] = slot_sorted[off0 + t0 + int(tid)];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    simdgroup_float8x8 cg00(0.0f), cg01(0.0f), cg10(0.0f), cg11(0.0f);
    simdgroup_float8x8 cu00(0.0f), cu01(0.0f), cu10(0.0f), cu11(0.0f);

    for (int b0k = 0; b0k < nblk_k; b0k += 2) {
        {
            int gm = int(tid >> 2);
            int bk = int((tid >> 1) & 1u);
            int h2 = int(tid & 1u);
            int b = b0k + bk;
            threadgroup half4* da = reinterpret_cast<threadgroup half4*>(&smA[gm][bk * 32 + h2 * 16]);
            if (gm < nt && b < nblk_k) {
                const device q8_1_blk& xb = xq[ulong(sm_tids[gm]) * ulong(nblk_k) + ulong(b)];
                half hd = half(xb.d);
                #pragma unroll
                for (int j = 0; j < 4; ++j) da[j] = half4(xb.q[h2 * 4 + j]) * hd;
            } else {
                #pragma unroll
                for (int j = 0; j < 4; ++j) da[j] = half4(0.0h);
            }
        }
        if (tid < 64u) {
            int gm = int(tid >> 1);
            int bk = int(tid & 1u);
            int b = b0k + bk;
            int gn = row_base + gm;
            threadgroup half4* dst = reinterpret_cast<threadgroup half4*>(&smBg[gm][bk * 32]);
            if (gn < p.n_ff && b < nblk_k) {
                q4_dequant_to_half4(base + ulong(gn) * rbytes, nblk_k, b, dst);
            } else {
                for (int j = 0; j < 8; ++j) dst[j] = half4(0.0h);
            }
        } else {
            int i64 = int(tid - 64u);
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
            simdgroup_half8x8 a0, a1, bg0, bg1, bu0, bu1;
            simdgroup_load(a0, &smA[sg_m][kk], 72);
            simdgroup_load(a1, &smA[sg_m + 8u][kk], 72);
            simdgroup_load(bg0, &smBg[sg_n][kk], 72, ulong2(0), true);
            simdgroup_load(bg1, &smBg[sg_n + 8u][kk], 72, ulong2(0), true);
            simdgroup_load(bu0, &smBu[sg_n][kk], 72, ulong2(0), true);
            simdgroup_load(bu1, &smBu[sg_n + 8u][kk], 72, ulong2(0), true);
            simdgroup_multiply_accumulate(cg00, a0, bg0, cg00);
            simdgroup_multiply_accumulate(cg01, a0, bg1, cg01);
            simdgroup_multiply_accumulate(cg10, a1, bg0, cg10);
            simdgroup_multiply_accumulate(cg11, a1, bg1, cg11);
            simdgroup_multiply_accumulate(cu00, a0, bu0, cu00);
            simdgroup_multiply_accumulate(cu01, a0, bu1, cu01);
            simdgroup_multiply_accumulate(cu10, a1, bu0, cu10);
            simdgroup_multiply_accumulate(cu11, a1, bu1, cu11);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    threadgroup float* smCg = reinterpret_cast<threadgroup float*>(&smBg[0][0]);
    threadgroup float* smCu = reinterpret_cast<threadgroup float*>(&smBu[0][0]);
    simdgroup_store(cg00, smCg + sg_m * 32u + sg_n, 32);
    simdgroup_store(cg01, smCg + sg_m * 32u + sg_n + 8u, 32);
    simdgroup_store(cg10, smCg + (sg_m + 8u) * 32u + sg_n, 32);
    simdgroup_store(cg11, smCg + (sg_m + 8u) * 32u + sg_n + 8u, 32);
    simdgroup_store(cu00, smCu + sg_m * 32u + sg_n, 32);
    simdgroup_store(cu01, smCu + sg_m * 32u + sg_n + 8u, 32);
    simdgroup_store(cu10, smCu + (sg_m + 8u) * 32u + sg_n, 32);
    simdgroup_store(cu11, smCu + (sg_m + 8u) * 32u + sg_n + 8u, 32);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint lane = tid & 31u;
    for (int m = int(sg); m < nt; m += 4) {
        float val = moe_situ(smCg[m * 32 + int(lane)] * sc, smCu[m * 32 + int(lane)] * sc, p.beta, p.lb);
        if (p.to_q8) {
            device q8_1_blk* dst = reinterpret_cast<device q8_1_blk*>(out_buf)
                + (ulong(sm_tids[m]) * ulong(p.n_used) + ulong(sm_sids[m])) * ulong(nblk_ff) + ulong(tgid.x);
            store_q8_1_from_simd(val, lane, dst);
        } else if (row_base + int(lane) < p.n_ff) {
            reinterpret_cast<device float*>(out_buf)[(ulong(sm_tids[m]) * ulong(p.n_used) + ulong(sm_sids[m])) * ulong(p.n_ff) + ulong(row_base + int(lane))] = val;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

kernel void mtl_moe_dn_prefill_m32(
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
    uint3 ntg [[threadgroups_per_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    int exp_id = exp_counts[128 + int(tgid.y)];
    if (exp_id < 0) return;
    int cnt = exp_counts[exp_id];
    if (cnt == 0) return;
    int off0 = exp_offsets[exp_id];
    int n0 = int(tgid.x) * 64;
    int nblk = p.n_ff >> 5;

    threadgroup int sm_tids[32];
    threadgroup int sm_sids[32];
    threadgroup float sm_wt[32];
    threadgroup half smA[32][72];
    threadgroup half smB[64][72];
    ulong rbytes = q4_soa_row_bytes(nblk);
    ulong exp_bytes = ulong(p.n_embd) * rbytes;
    const device uchar* ebase = W + ulong(exp_id) * exp_bytes;
    uint sg = tid >> 5;
    uint sg_m = (sg >> 1) * 16u;
    uint sg_n = (sg & 1u) * 32u;
    int z_step = int(ntg.z) * 32;
    for (int t0 = int(tgid.z) * 32; t0 < cnt; t0 += z_step) {
    int nt = min(32, cnt - t0);
    if (int(tid) < nt) {
        sm_tids[tid] = tok_sorted[off0 + t0 + int(tid)];
        sm_sids[tid] = slot_sorted[off0 + t0 + int(tid)];
        sm_wt[tid] = wt_sorted[off0 + t0 + int(tid)];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    simdgroup_float8x8 c00(0.0f), c01(0.0f), c02(0.0f), c03(0.0f);
    simdgroup_float8x8 c10(0.0f), c11(0.0f), c12(0.0f), c13(0.0f);

    for (int b0k = 0; b0k < nblk; b0k += 2) {
        if (tid < 64u) {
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
        }
        {
            int r = int(tid >> 1);
            int bk = int(tid & 1u);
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
            simdgroup_half8x8 a0, a1, b0, b1, b2, b3;
            simdgroup_load(a0, &smA[sg_m][kk], 72);
            simdgroup_load(a1, &smA[sg_m + 8u][kk], 72);
            simdgroup_load(b0, &smB[sg_n][kk], 72, ulong2(0), true);
            simdgroup_load(b1, &smB[sg_n + 8u][kk], 72, ulong2(0), true);
            simdgroup_load(b2, &smB[sg_n + 16u][kk], 72, ulong2(0), true);
            simdgroup_load(b3, &smB[sg_n + 24u][kk], 72, ulong2(0), true);
            simdgroup_multiply_accumulate(c00, a0, b0, c00);
            simdgroup_multiply_accumulate(c01, a0, b1, c01);
            simdgroup_multiply_accumulate(c02, a0, b2, c02);
            simdgroup_multiply_accumulate(c03, a0, b3, c03);
            simdgroup_multiply_accumulate(c10, a1, b0, c10);
            simdgroup_multiply_accumulate(c11, a1, b1, c11);
            simdgroup_multiply_accumulate(c12, a1, b2, c12);
            simdgroup_multiply_accumulate(c13, a1, b3, c13);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    threadgroup float* smC = reinterpret_cast<threadgroup float*>(&smB[0][0]);
    simdgroup_store(c00, smC + sg_m * 64u + sg_n, 64);
    simdgroup_store(c01, smC + sg_m * 64u + sg_n + 8u, 64);
    simdgroup_store(c02, smC + sg_m * 64u + sg_n + 16u, 64);
    simdgroup_store(c03, smC + sg_m * 64u + sg_n + 24u, 64);
    simdgroup_store(c10, smC + (sg_m + 8u) * 64u + sg_n, 64);
    simdgroup_store(c11, smC + (sg_m + 8u) * 64u + sg_n + 8u, 64);
    simdgroup_store(c12, smC + (sg_m + 8u) * 64u + sg_n + 16u, 64);
    simdgroup_store(c13, smC + (sg_m + 8u) * 64u + sg_n + 24u, 64);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    device atomic_float* ya = reinterpret_cast<device atomic_float*>(y_out);
    for (int idx = int(tid); idx < nt * 64; idx += 128) {
        int m = idx >> 6;
        int n = idx & 63;
        int row = n0 + n;
        if (row < p.n_embd) {
            float v = smC[m * 64 + n] * sm_wt[m];
            if (p.use_slots == 2) {
                reinterpret_cast<device half*>(y_out)[(ulong(sm_tids[m]) * ulong(p.n_used) + ulong(sm_sids[m])) * ulong(p.n_embd) + ulong(row)] = half(v);
            } else if (p.use_slots) {
                y_out[(ulong(sm_tids[m]) * ulong(p.n_used) + ulong(sm_sids[m])) * ulong(p.n_embd) + ulong(row)] = v;
            } else {
                atomic_fetch_add_explicit(&ya[ulong(sm_tids[m]) * ulong(p.n_embd) + ulong(row)], v, memory_order_relaxed);
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

kernel void mtl_attn_prefill_simd16(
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
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]]
) {
    int h = int(tgid.x);
    int bt0 = int(tgid.y) * 16;
    if (h >= p.n_head || bt0 >= p.B) return;
    int nt = min(16, p.B - bt0);
    int kv_h = h / (p.n_head / p.n_head_kv);
    int q_dim = p.n_head * 128;
    int r_dim = p.n_head * p.d_rel;
    float q_scale = rsqrt(128.0f);

    int pos0 = *d_pos0;
    int p0 = pos0 + bt0;
    int p_last = p0 + nt - 1;
    int t_start = p.is_swa ? max(0, p0 - p.swa_window + 1) : 0;
    int t_end = p_last + 1;
    ulong head_slot_base = ulong(kv_h) * ulong(p.max_ctx);

    threadgroup half sm_q[16 * 128];
    threadgroup half sm_kv[32 * 128];
    threadgroup float sm_o[16 * 128];
    threadgroup float sm_s[16 * 32];
    threadgroup half sm_p[16 * 32];
    threadgroup float sm_r[16 * 16];
    threadgroup float sm_sk[16];
    threadgroup float sm_m[16];
    threadgroup float sm_l[16];
    threadgroup float sm_eo[16];

    for (int idx = int(tid); idx < 16 * 128; idx += 128) {
        int r = idx >> 7;
        int d = idx & 127;
        sm_q[idx] = (r < nt) ? half(Q[ulong(bt0 + r) * ulong(q_dim) + ulong(h) * 128ul + ulong(d)] * q_scale) : half(0.0h);
        sm_o[idx] = 0.0f;
    }
    for (int idx = int(tid); idx < 16 * 16; idx += 128) {
        int r = idx >> 4;
        int j = idx & 15;
        sm_r[idx] = (r < nt && j < p.d_rel) ? R[ulong(bt0 + r) * ulong(r_dim) + ulong(h) * ulong(p.d_rel) + ulong(j)] : 0.0f;
    }
    if (tid < 16u) {
        sm_sk[tid] = (int(tid) < nt) ? sinks[ulong(bt0 + int(tid)) * ulong(p.n_head) + ulong(h)] : 0.0f;
        sm_m[tid] = 0.0f;
        sm_l[tid] = 1.0f;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    int sg_q = int(sg) >> 1;
    int sg_c = int(sg) & 1;
    int qr = sg_q * 8;
    int kc0 = sg_c * 16;

    const device char4* kc4_q8 = reinterpret_cast<const device char4*>(k_cache) + head_slot_base * 32ul;
    const device char4* vc4_q8 = reinterpret_cast<const device char4*>(v_cache) + head_slot_base * 32ul;
    const device half* ks_base = k_scale + head_slot_base;
    const device half* vs_base = v_scale + head_slot_base;
    const device half4* kc4_f16 = reinterpret_cast<const device half4*>(k_cache) + head_slot_base * 32ul;
    const device half4* vc4_f16 = reinterpret_cast<const device half4*>(v_cache) + head_slot_base * 32ul;

    for (int k0 = t_start; k0 < t_end; k0 += 32) {
        int klim = min(32, t_end - k0);
        for (int idx = int(tid); idx < 32 * 32; idx += 128) {
            int r = idx >> 5;
            int d4 = idx & 31;
            half4 hv = half4(0.0h);
            if (r < klim) {
                int t = k0 + r;
                int kv_slot = p.is_swa ? (t % p.max_ctx) : t;
                if (p.is_q8kv) {
                    hv = half4(float4(kc4_q8[ulong(kv_slot) * 32ul + ulong(d4)]) * float(ks_base[kv_slot]));
                } else {
                    hv = kc4_f16[ulong(kv_slot) * 32ul + ulong(d4)];
                }
            }
            reinterpret_cast<threadgroup half4*>(sm_kv)[idx] = hv;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        simdgroup_float8x8 s0(0.0f), s1(0.0f);
        for (int kk = 0; kk < 128; kk += 8) {
            simdgroup_half8x8 qa, kb0, kb1;
            simdgroup_load(qa, &sm_q[qr * 128 + kk], 128);
            simdgroup_load(kb0, &sm_kv[kc0 * 128 + kk], 128, ulong2(0), true);
            simdgroup_load(kb1, &sm_kv[(kc0 + 8) * 128 + kk], 128, ulong2(0), true);
            simdgroup_multiply_accumulate(s0, qa, kb0, s0);
            simdgroup_multiply_accumulate(s1, qa, kb1, s1);
        }
        simdgroup_store(s0, &sm_s[qr * 32 + kc0], 32);
        simdgroup_store(s1, &sm_s[qr * 32 + kc0 + 8], 32);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (sg < 2u) {
            int rbase = int(sg) * 8;
            int t = k0 + int(lane);
            for (int r = 0; r < 8; ++r) {
                int row = rbase + r;
                int dist = (p0 + row) - t;
                bool valid = (row < nt) && (int(lane) < klim) && (dist >= 0) && (!p.is_swa || dist < p.swa_window);
                float sc = -1e30f;
                if (valid) {
                    float rp = 0.0f;
                    if (dist < p.rel_extent && p.d_rel > 0) {
                        if (p.d_rel == 16) {
                            const device float4* rb4 = reinterpret_cast<const device float4*>(rel_bias + ulong(dist) * 16ul);
                            const threadgroup float4* rr4 = reinterpret_cast<const threadgroup float4*>(sm_r + row * 16);
                            rp = dot(rr4[0], rb4[0]) + dot(rr4[1], rb4[1]) + dot(rr4[2], rb4[2]) + dot(rr4[3], rb4[3]);
                        } else {
                            for (int j = 0; j < p.d_rel; ++j) {
                                rp += sm_r[row * 16 + j] * rel_bias[ulong(dist) * ulong(p.d_rel) + ulong(j)];
                            }
                        }
                    }
                    sc = sm_s[row * 32 + int(lane)] + rp - sm_sk[row];
                }
                float mt = simd_max(sc);
                float m_old = sm_m[row];
                float m_new = fmax(m_old, mt);
                float eo = exp(m_old - m_new);
                float pv = valid ? exp(sc - m_new) : 0.0f;
                float lsum = simd_sum(pv);
                sm_p[row * 32 + int(lane)] = half(pv);
                if (lane == 0u) {
                    sm_eo[row] = eo;
                    sm_m[row] = m_new;
                    sm_l[row] = sm_l[row] * eo + lsum;
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (int idx = int(tid); idx < 16 * 32; idx += 128) {
            int r = idx >> 5;
            reinterpret_cast<threadgroup float4*>(sm_o)[idx] *= sm_eo[r];
        }
        for (int idx = int(tid); idx < 32 * 32; idx += 128) {
            int r = idx >> 5;
            int d4 = idx & 31;
            half4 hv = half4(0.0h);
            if (r < klim) {
                int t = k0 + r;
                int kv_slot = p.is_swa ? (t % p.max_ctx) : t;
                if (p.is_q8kv) {
                    hv = half4(float4(vc4_q8[ulong(kv_slot) * 32ul + ulong(d4)]) * float(vs_base[kv_slot]));
                } else {
                    hv = vc4_f16[ulong(kv_slot) * 32ul + ulong(d4)];
                }
            }
            reinterpret_cast<threadgroup half4*>(sm_kv)[idx] = hv;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        int dbase = sg_c * 64;
        for (int db = 0; db < 64; db += 8) {
            simdgroup_float8x8 oacc;
            simdgroup_load(oacc, &sm_o[qr * 128 + dbase + db], 128);
            for (int kk = 0; kk < 32; kk += 8) {
                simdgroup_half8x8 pa, vb;
                simdgroup_load(pa, &sm_p[qr * 32 + kk], 32);
                simdgroup_load(vb, &sm_kv[kk * 128 + dbase + db], 128);
                simdgroup_multiply_accumulate(oacc, pa, vb, oacc);
            }
            simdgroup_store(oacc, &sm_o[qr * 128 + dbase + db], 128);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    int d0 = int(lane), d1 = int(lane) + 32, d2 = int(lane) + 64, d3 = int(lane) + 96;
    for (int r = int(sg); r < nt; r += 4) {
        int bt = bt0 + r;
        float inv_l = 1.0f / sm_l[r];
        float r0 = sm_o[r * 128 + d0] * inv_l;
        float r1 = sm_o[r * 128 + d1] * inv_l;
        float r2 = sm_o[r * 128 + d2] * inv_l;
        float r3 = sm_o[r * 128 + d3] * inv_l;
        if (p.has_gate) {
            const device float* gh = gate + ulong(bt) * ulong(q_dim) + ulong(h) * 128ul;
            r0 /= (1.0f + exp(-gh[d0]));
            r1 /= (1.0f + exp(-gh[d1]));
            r2 /= (1.0f + exp(-gh[d2]));
            r3 /= (1.0f + exp(-gh[d3]));
        }
        if (p.out_q8 == 2) {
            device half* oh = reinterpret_cast<device half*>(out_buf) + ulong(bt) * ulong(q_dim) + ulong(h) * 128ul;
            oh[d0] = half(r0); oh[d1] = half(r1); oh[d2] = half(r2); oh[d3] = half(r3);
        } else if (p.out_q8) {
            int nblk = q_dim >> 5;
            device q8_1_blk* dst = reinterpret_cast<device q8_1_blk*>(out_buf) + ulong(bt) * ulong(nblk) + ulong(h) * 4ul;
            store_q8_1_from_simd(r0, lane, dst + 0);
            store_q8_1_from_simd(r1, lane, dst + 1);
            store_q8_1_from_simd(r2, lane, dst + 2);
            store_q8_1_from_simd(r3, lane, dst + 3);
        } else {
            device float* oh = reinterpret_cast<device float*>(out_buf) + ulong(bt) * ulong(q_dim) + ulong(h) * 128ul;
            oh[d0] = r0; oh[d1] = r1; oh[d2] = r2; oh[d3] = r3;
        }
    }
}

struct RadLlmShortConvParams { int d_dim; int l_cache; int B; int write_q8; };

kernel void mtl_rad_llm_lfm_shortconv(
    const device float* bcx [[buffer(0)]],
    const device float* conv_w [[buffer(1)]],
    device float* state [[buffer(2)]],
    device float* out [[buffer(3)]],
    device q8_1_blk* out_q8 [[buffer(4)]],
    constant RadLlmShortConvParams& p [[buffer(5)]],
    uint gid [[thread_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]])
{
    int c = int(gid);
    if (c >= p.d_dim) return;
    int L = p.l_cache;
    int slen = L > 1 ? (L - 1) : 0;
    float w[16];
    float st[16];
    const device float* wc = conv_w + ulong(c) * ulong(L);
    for (int k = 0; k < L; ++k) w[k] = wc[k];
    device float* sc = state + ulong(c) * ulong(slen);
    for (int k = 0; k < slen; ++k) st[k] = sc[k];
    ulong d3 = ulong(p.d_dim) * 3ul;
    float last_y = 0.0f;
    for (int t = 0; t < p.B; ++t) {
        const device float* bt = bcx + ulong(t) * d3;
        float bv = bt[c];
        float cv = bt[p.d_dim + c];
        float xv = bt[p.d_dim * 2 + c];
        float u = bv * xv;
        float y = w[L - 1] * u;
        for (int k = 0; k < slen; ++k) y = fma(w[k], st[k], y);
        for (int k = 0; k < slen - 1; ++k) st[k] = st[k + 1];
        if (slen > 0) st[slen - 1] = u;
        last_y = cv * y;
        out[ulong(t) * ulong(p.d_dim) + ulong(c)] = last_y;
    }
    for (int k = 0; k < slen; ++k) sc[k] = st[k];
    if (p.write_q8 != 0 && p.B == 1) {
        mtl_store_q8_1_warp(out_q8 + ulong(c >> 5), last_y, lane);
    }
}

struct RadLlmHeadGateParams { int n_head; int dh; int B; int write_q8; };

kernel void mtl_rad_llm_head_gate_mul(
    device float* attn_out [[buffer(0)]],
    const device float* gate_logits [[buffer(1)]],
    device q8_1_blk* out_q8 [[buffer(2)]],
    constant RadLlmHeadGateParams& p [[buffer(3)]],
    uint gid [[thread_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]])
{
    ulong total = ulong(p.B) * ulong(p.n_head) * ulong(p.dh);
    if (ulong(gid) >= total) return;
    ulong hd = ulong(gid) / ulong(p.dh);
    float g = 1.0f / (1.0f + exp(-gate_logits[hd]));
    float v = attn_out[gid] * g;
    attn_out[gid] = v;
    if (p.write_q8 != 0 && p.B == 1) {
        mtl_store_q8_1_warp(out_q8 + ulong(gid >> 5), v, lane);
    }
}

struct RadLlmPostResRmsParams {
    int n; int B; float eps; float offset; int has_delta; int has_post; int write_q8;
};

kernel void mtl_rad_llm_post_res_rmsnorm_q8(
    device float* cur [[buffer(0)]],
    device const float* delta [[buffer(1)]],
    device const float* post_w [[buffer(2)]],
    device const float* norm_w [[buffer(3)]],
    device float* norm_out [[buffer(4)]],
    device q8_1_blk* q8_out [[buffer(5)]],
    constant RadLlmPostResRmsParams& p [[buffer(6)]],
    uint gid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    int row = int(gid);
    if (row >= p.B) return;
    device float* cr = cur + ulong(row) * ulong(p.n);
    device const float* dr = delta + ulong(row) * ulong(p.n);
    device float* nr = norm_out + ulong(row) * ulong(p.n);
    threadgroup float sm[8];
    threadgroup float sm_inv;

    if ((p.n & 31) == 0 && p.n <= 8192) {
        int n4 = p.n >> 2;
        int nblk = p.n >> 5;
        device float4* cr4 = reinterpret_cast<device float4*>(cr);
        device const float4* dr4 = reinterpret_cast<device const float4*>(dr);
        device const float4* pw4 = reinterpret_cast<device const float4*>(post_w);
        device const float4* nw4 = reinterpret_cast<device const float4*>(norm_w);
        device float4* nr4 = reinterpret_cast<device float4*>(nr);
        float4 d_reg[8];
        float4 c_reg[8];
        int k_it = 0;
        float sq_c = 0.0f;
        if (p.has_delta != 0) {
            if (p.has_post != 0) {
                float sq_d = 0.0f;
                for (int i = int(tid); i < n4; i += 256, ++k_it) {
                    float4 dv = dr4[i];
                    d_reg[k_it] = dv;
                    sq_d += dot(dv, dv);
                }
                sq_d = simd_sum(sq_d);
                if (lane == 0u) sm[sg] = sq_d;
                threadgroup_barrier(mem_flags::mem_threadgroup);
                if (tid == 0u) {
                    float tot = (sm[0] + sm[1]) + (sm[2] + sm[3]) + (sm[4] + sm[5]) + (sm[6] + sm[7]);
                    float peps = (p.has_post == 2) ? 1e-8f : p.eps;
                    sm_inv = rsqrt(tot / float(p.n) + peps);
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                float inv_d = sm_inv;
                float4 off4(p.offset);
                k_it = 0;
                for (int i = int(tid); i < n4; i += 256, ++k_it) {
                    float4 c = fma(d_reg[k_it] * inv_d, pw4[i] + off4, cr4[i]);
                    c_reg[k_it] = c;
                    cr4[i] = c;
                    sq_c += dot(c, c);
                }
            } else {
                for (int i = int(tid); i < n4; i += 256, ++k_it) {
                    float4 c = cr4[i] + dr4[i];
                    c_reg[k_it] = c;
                    cr4[i] = c;
                    sq_c += dot(c, c);
                }
            }
        } else {
            for (int i = int(tid); i < n4; i += 256, ++k_it) {
                float4 c = cr4[i];
                c_reg[k_it] = c;
                sq_c += dot(c, c);
            }
        }
        sq_c = simd_sum(sq_c);
        if (lane == 0u) sm[sg] = sq_c;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid == 0u) {
            float tot = (sm[0] + sm[1]) + (sm[2] + sm[3]) + (sm[4] + sm[5]) + (sm[6] + sm[7]);
            sm_inv = rsqrt(tot / float(p.n) + p.eps);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float inv_c = sm_inv;
        float4 off4(p.offset);
        device q8_1_blk* qr = q8_out + ulong(row) * ulong(nblk);
        k_it = 0;
        if (p.write_q8 == 1) {
            for (int i = int(tid); i < n4; i += 256, ++k_it) {
                float4 y4 = c_reg[k_it] * inv_c * (nw4[i] + off4);
                nr4[i] = y4;
                mtl_store_q8_1_quad(qr + (i >> 3), y4, lane);
            }
        } else if (p.write_q8 == 2) {
            device half4* qh4 = reinterpret_cast<device half4*>(q8_out) + ulong(row) * ulong(n4);
            for (int i = int(tid); i < n4; i += 256, ++k_it) {
                float4 y4 = c_reg[k_it] * inv_c * (nw4[i] + off4);
                nr4[i] = y4;
                qh4[i] = half4(y4);
            }
        } else {
            for (int i = int(tid); i < n4; i += 256, ++k_it) {
                nr4[i] = c_reg[k_it] * inv_c * (nw4[i] + off4);
            }
        }
        return;
    }

    float sq_c = 0.0f;
    if (p.has_delta != 0) {
        if (p.has_post != 0) {
            float sq_d = 0.0f;
            for (int i = int(tid); i < p.n; i += 256) {
                float dv = dr[i];
                sq_d = fma(dv, dv, sq_d);
            }
            sq_d = simd_sum(sq_d);
            if (lane == 0u) sm[sg] = sq_d;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (tid == 0u) {
                float tot = 0.0f;
                for (int k = 0; k < 8; ++k) tot += sm[k];
                float peps = (p.has_post == 2) ? 1e-8f : p.eps;
                sm_inv = rsqrt(tot / float(p.n) + peps);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            float inv_d = sm_inv;
            for (int i = int(tid); i < p.n; i += 256) {
                float c = cr[i] + dr[i] * inv_d * (post_w[i] + p.offset);
                cr[i] = c;
                sq_c = fma(c, c, sq_c);
            }
        } else {
            for (int i = int(tid); i < p.n; i += 256) {
                float c = cr[i] + dr[i];
                cr[i] = c;
                sq_c = fma(c, c, sq_c);
            }
        }
    } else {
        for (int i = int(tid); i < p.n; i += 256) {
            float c = cr[i];
            sq_c = fma(c, c, sq_c);
        }
    }

    sq_c = simd_sum(sq_c);
    if (lane == 0u) sm[sg] = sq_c;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
        float tot = 0.0f;
        for (int k = 0; k < 8; ++k) tot += sm[k];
        sm_inv = rsqrt(tot / float(p.n) + p.eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float inv_c = sm_inv;

    if (p.write_q8 != 0 && (p.n & 31) == 0) {
        int nblk = p.n >> 5;
        device q8_1_blk* qr = q8_out + ulong(row) * ulong(nblk);
        for (int bi = int(sg); bi < nblk; bi += 8) {
            int i = (bi << 5) + int(lane);
            float y = cr[i] * inv_c * (norm_w[i] + p.offset);
            nr[i] = y;
            mtl_store_q8_1_warp(qr + bi, y, lane);
        }
    } else {
        for (int i = int(tid); i < p.n; i += 256) {
            nr[i] = cr[i] * inv_c * (norm_w[i] + p.offset);
        }
    }
}

kernel void mtl_rad_llm_post_res_rmsnorm_i8(
    device float* cur [[buffer(0)]],
    device const float* delta [[buffer(1)]],
    device const float* post_w [[buffer(2)]],
    device const float* norm_w [[buffer(3)]],
    device float* norm_out [[buffer(4)]],
    device int8_t* xi8_out [[buffer(5)]],
    device float* sx_out [[buffer(6)]],
    constant RadLlmPostResRmsParams& p [[buffer(7)]],
    uint gid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    int row = int(gid);
    if (row >= p.B) return;
    int n4 = p.n >> 2;
    device float4* cr4 = reinterpret_cast<device float4*>(cur + ulong(row) * ulong(p.n));
    device const float4* dr4 = reinterpret_cast<device const float4*>(delta + ulong(row) * ulong(p.n));
    device const float4* pw4 = reinterpret_cast<device const float4*>(post_w);
    device const float4* nw4 = reinterpret_cast<device const float4*>(norm_w);
    device float4* nr4 = reinterpret_cast<device float4*>(norm_out + ulong(row) * ulong(p.n));
    device char4* qi4 = reinterpret_cast<device char4*>(xi8_out + ulong(row) * ulong(p.n));
    threadgroup float sm[8];
    threadgroup float sm_inv;
    float4 d_reg[8];
    float4 c_reg[8];
    int k_it = 0;
    float sq_c = 0.0f;
    if (p.has_delta != 0) {
        if (p.has_post != 0) {
            float sq_d = 0.0f;
            for (int i = int(tid); i < n4; i += 256, ++k_it) {
                float4 dv = dr4[i];
                d_reg[k_it] = dv;
                sq_d += dot(dv, dv);
            }
            sq_d = simd_sum(sq_d);
            if (lane == 0u) sm[sg] = sq_d;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (tid == 0u) {
                float tot = (sm[0] + sm[1]) + (sm[2] + sm[3]) + (sm[4] + sm[5]) + (sm[6] + sm[7]);
                float peps = (p.has_post == 2) ? 1e-8f : p.eps;
                sm_inv = rsqrt(tot / float(p.n) + peps);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            float inv_d = sm_inv;
            float4 off4(p.offset);
            k_it = 0;
            for (int i = int(tid); i < n4; i += 256, ++k_it) {
                float4 c = fma(d_reg[k_it] * inv_d, pw4[i] + off4, cr4[i]);
                c_reg[k_it] = c;
                cr4[i] = c;
                sq_c += dot(c, c);
            }
        } else {
            for (int i = int(tid); i < n4; i += 256, ++k_it) {
                float4 c = cr4[i] + dr4[i];
                c_reg[k_it] = c;
                cr4[i] = c;
                sq_c += dot(c, c);
            }
        }
    } else {
        for (int i = int(tid); i < n4; i += 256, ++k_it) {
            float4 c = cr4[i];
            c_reg[k_it] = c;
            sq_c += dot(c, c);
        }
    }
    sq_c = simd_sum(sq_c);
    if (lane == 0u) sm[sg] = sq_c;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
        float tot = (sm[0] + sm[1]) + (sm[2] + sm[3]) + (sm[4] + sm[5]) + (sm[6] + sm[7]);
        sm_inv = rsqrt(tot / float(p.n) + p.eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float inv_c = sm_inv;
    float4 off4(p.offset);
    float lmx = 0.0f;
    k_it = 0;
    for (int i = int(tid); i < n4; i += 256, ++k_it) {
        float4 y4 = c_reg[k_it] * inv_c * (nw4[i] + off4);
        c_reg[k_it] = y4;
        nr4[i] = y4;
        float4 a4 = fabs(y4);
        lmx = fmax(lmx, fmax(fmax(a4.x, a4.y), fmax(a4.z, a4.w)));
    }
    lmx = simd_max(lmx);
    if (lane == 0u) sm[sg] = lmx;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
        float rmx = fmax(fmax(fmax(sm[0], sm[1]), fmax(sm[2], sm[3])), fmax(fmax(sm[4], sm[5]), fmax(sm[6], sm[7])));
        sx_out[row] = rmx * (1.0f / 127.0f);
        sm_inv = (rmx > 1e-8f) ? (127.0f / rmx) : 0.0f;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float inv_q = sm_inv;
    k_it = 0;
    for (int i = int(tid); i < n4; i += 256, ++k_it) {
        qi4[i] = char4(clamp(rint(c_reg[k_it] * inv_q), -127.0f, 127.0f));
    }
}

struct RadLlmGuActParams { int n_ff; int k_dim; int act_kind; };

kernel void mtl_nax_gu_act_q8_q4_tp_b1(
    const device uchar* Wg [[buffer(0)]],
    const device uchar* Wu [[buffer(1)]],
    const device q8_1_blk* xq [[buffer(2)]],
    device q8_1_blk* out_q8 [[buffer(3)]],
    constant RadLlmGuActParams& p [[buffer(4)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]])
{
    int n_tile = int(tgid);
    int row_base = n_tile * 32;
    if (row_base >= p.n_ff) return;
    int nblk = p.k_dim >> 5;
    ulong tile_bytes = ulong(nblk) * 576ul;
    const device uchar* tg_base = Wg + ulong(n_tile) * tile_bytes;
    const device uchar* tu_base = Wu + ulong(n_tile) * tile_bytes;
    uint wid = tid >> 5;
    uint lane = tid & 31u;
    int cx = int((lane & 1u) | ((lane >> 2u) & 2u));
    int cy = int(((lane >> 1u) & 3u) | ((lane >> 2u) & 4u));
    float ag[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float au[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    for (int b = int(wid); b < nblk; b += 8) {
        const device q8_1_blk& xb = xq[b];
        half4 hqlo = half4(xb.q[cx]);
        half4 hqhi = half4(xb.q[4 + cx]);
        float qsum8 = 8.0f * (float(hqlo.x) + float(hqlo.y) + float(hqlo.z) + float(hqlo.w)
                            + float(hqhi.x) + float(hqhi.y) + float(hqhi.z) + float(hqhi.w));
        float xd = xb.d;
        {
            const device uchar* bg = tg_base + ulong(b) * 576ul;
            uint4 wg = reinterpret_cast<const device uint4*>(bg)[lane];
            half4 dg = reinterpret_cast<const device half4*>(bg + 512ul)[cy];
            uint wv[4] = {wg.x, wg.y, wg.z, wg.w};
            float dv[4] = {float(dg.x) * xd, float(dg.y) * xd, float(dg.z) * xd, float(dg.w) * xd};
            #pragma unroll
            for (int q = 0; q < 4; ++q) {
                half4 lo = half4(as_type<uchar4>(wv[q] & 0x0f0f0f0fu));
                half4 hi = half4(as_type<uchar4>((wv[q] >> 4) & 0x0f0f0f0fu));
                half4 prod = fma(lo, hqlo, hi * hqhi);
                float si = (float(prod.x) + float(prod.y) + float(prod.z) + float(prod.w)) - qsum8;
                ag[q] = fma(dv[q], si, ag[q]);
            }
        }
        {
            const device uchar* bu = tu_base + ulong(b) * 576ul;
            uint4 wu = reinterpret_cast<const device uint4*>(bu)[lane];
            half4 du = reinterpret_cast<const device half4*>(bu + 512ul)[cy];
            uint wv[4] = {wu.x, wu.y, wu.z, wu.w};
            float dv[4] = {float(du.x) * xd, float(du.y) * xd, float(du.z) * xd, float(du.w) * xd};
            #pragma unroll
            for (int q = 0; q < 4; ++q) {
                half4 lo = half4(as_type<uchar4>(wv[q] & 0x0f0f0f0fu));
                half4 hi = half4(as_type<uchar4>((wv[q] >> 4) & 0x0f0f0f0fu));
                half4 prod = fma(lo, hqlo, hi * hqhi);
                float si = (float(prod.x) + float(prod.y) + float(prod.z) + float(prod.w)) - qsum8;
                au[q] = fma(dv[q], si, au[q]);
            }
        }
    }
    #pragma unroll
    for (int q = 0; q < 4; ++q) {
        ag[q] += simd_shuffle_xor(ag[q], 1u);
        ag[q] += simd_shuffle_xor(ag[q], 8u);
        au[q] += simd_shuffle_xor(au[q], 1u);
        au[q] += simd_shuffle_xor(au[q], 8u);
    }
    threadgroup float sm_g[8][32];
    threadgroup float sm_u[8][32];
    if (cx == 0) {
        for (int q = 0; q < 4; ++q) {
            sm_g[wid][cy + q * 8] = ag[q];
            sm_u[wid][cy + q * 8] = au[q];
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid < 32u) {
        float g = (sm_g[0][tid] + sm_g[1][tid]) + (sm_g[2][tid] + sm_g[3][tid])
                + (sm_g[4][tid] + sm_g[5][tid]) + (sm_g[6][tid] + sm_g[7][tid]);
        float u = (sm_u[0][tid] + sm_u[1][tid]) + (sm_u[2][tid] + sm_u[3][tid])
                + (sm_u[4][tid] + sm_u[5][tid]) + (sm_u[6][tid] + sm_u[7][tid]);
        float act = (p.act_kind == 1)
            ? (0.5f * g * (1.0f + tanh(0.7978845608f * (g + 0.044715f * g * g * g))))
            : (g / (1.0f + exp(-g)));
        float y = (row_base + int(tid) < p.n_ff) ? (act * u) : 0.0f;
        mtl_store_q8_1_warp(out_q8 + ulong(n_tile), y, lane);
    }
}

struct RadNaxGemvSplitParams { int n; int k; int n_splits; };

kernel void mtl_nax_gemv_q4_0_tp_b1_split(
    const device uchar* W [[buffer(0)]],
    const device q8_1_blk* xq [[buffer(1)]],
    device float* part [[buffer(2)]],
    constant RadNaxGemvSplitParams& p [[buffer(3)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]])
{
    int n_tile = int(tgid.x);
    int sp = int(tgid.y);
    int row_base = n_tile * 32;
    if (row_base >= p.n || sp >= p.n_splits) return;
    int nblk = p.k >> 5;
    int chunk = (nblk + p.n_splits - 1) / p.n_splits;
    int b_beg = sp * chunk;
    int b_end = min(nblk, b_beg + chunk);
    ulong tile_bytes = ulong(nblk) * 576ul;
    const device uchar* tbase = W + ulong(n_tile) * tile_bytes;
    uint wid = tid >> 5;
    uint lane = tid & 31u;
    int cx = int((lane & 1u) | ((lane >> 2u) & 2u));
    int cy = int(((lane >> 1u) & 3u) | ((lane >> 2u) & 4u));
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    for (int b = b_beg + int(wid); b < b_end; b += 4) {
        const device uchar* bp = tbase + ulong(b) * 576ul;
        uint4 wv = reinterpret_cast<const device uint4*>(bp)[lane];
        half4 dw = reinterpret_cast<const device half4*>(bp + 512ul)[cy];
        const device q8_1_blk& xb = xq[b];
        half4 hqlo = half4(xb.q[cx]);
        half4 hqhi = half4(xb.q[4 + cx]);
        float qsum8 = 8.0f * (float(hqlo.x) + float(hqlo.y) + float(hqlo.z) + float(hqlo.w)
                            + float(hqhi.x) + float(hqhi.y) + float(hqhi.z) + float(hqhi.w));
        float xd = xb.d;
        uint w[4] = {wv.x, wv.y, wv.z, wv.w};
        float d[4] = {float(dw.x) * xd, float(dw.y) * xd, float(dw.z) * xd, float(dw.w) * xd};
        #pragma unroll
        for (int q = 0; q < 4; ++q) {
            half4 lo = half4(as_type<uchar4>(w[q] & 0x0f0f0f0fu));
            half4 hi = half4(as_type<uchar4>((w[q] >> 4) & 0x0f0f0f0fu));
            half4 prod = fma(lo, hqlo, hi * hqhi);
            float si = (float(prod.x) + float(prod.y) + float(prod.z) + float(prod.w)) - qsum8;
            acc[q] = fma(d[q], si, acc[q]);
        }
    }
    #pragma unroll
    for (int q = 0; q < 4; ++q) {
        acc[q] += simd_shuffle_xor(acc[q], 1u);
        acc[q] += simd_shuffle_xor(acc[q], 8u);
    }
    threadgroup float sm[4][32];
    if (cx == 0) {
        for (int q = 0; q < 4; ++q) sm[wid][cy + q * 8] = acc[q];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid < 32u && row_base + int(tid) < p.n) {
        part[ulong(sp) * ulong(p.n) + ulong(row_base + int(tid))] = sm[0][tid] + sm[1][tid] + sm[2][tid] + sm[3][tid];
    }
}

kernel void mtl_nax_gemv_split_reduce(
    const device float* part [[buffer(0)]],
    device float* Y [[buffer(1)]],
    constant RadNaxGemvSplitParams& p [[buffer(2)]],
    uint gid [[thread_position_in_grid]])
{
    int idx4 = int(gid);
    int n4 = p.n >> 2;
    if (idx4 >= n4) return;
    float4 s = float4(0.0f);
    for (int sp = 0; sp < p.n_splits; ++sp) {
        s += reinterpret_cast<const device float4*>(part + ulong(sp) * ulong(p.n))[idx4];
    }
    reinterpret_cast<device float4*>(Y)[idx4] = s;
}

kernel void mtl_rad_llm_gu_act_q8_q4_b1(
    const device uchar* Wg [[buffer(0)]],
    const device uchar* Wu [[buffer(1)]],
    const device q8_1_blk* xq [[buffer(2)]],
    device q8_1_blk* out_q8 [[buffer(3)]],
    constant RadLlmGuActParams& p [[buffer(4)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]])
{
    int n_tile = int(tgid);
    int row_base = n_tile * 32;
    if (row_base >= p.n_ff) return;
    int nblk = p.k_dim >> 5;
    int grp = int(tid >> 3);
    uint lane8 = tid & 7u;
    int r0 = row_base + grp * 2;
    int r1 = r0 + 1;
    int r0c = min(r0, p.n_ff - 1);
    int r1c = min(r1, p.n_ff - 1);
    ulong rbytes = q4_soa_row_bytes(nblk);
    const device uint4* gq0 = reinterpret_cast<const device uint4*>(Wg + ulong(r0c) * rbytes);
    const device half* gd0 = reinterpret_cast<const device half*>(Wg + ulong(r0c) * rbytes + ulong(nblk) * 16ul);
    const device uint4* gq1 = reinterpret_cast<const device uint4*>(Wg + ulong(r1c) * rbytes);
    const device half* gd1 = reinterpret_cast<const device half*>(Wg + ulong(r1c) * rbytes + ulong(nblk) * 16ul);
    const device uint4* uq0 = reinterpret_cast<const device uint4*>(Wu + ulong(r0c) * rbytes);
    const device half* ud0 = reinterpret_cast<const device half*>(Wu + ulong(r0c) * rbytes + ulong(nblk) * 16ul);
    const device uint4* uq1 = reinterpret_cast<const device uint4*>(Wu + ulong(r1c) * rbytes);
    const device half* ud1 = reinterpret_cast<const device half*>(Wu + ulong(r1c) * rbytes + ulong(nblk) * 16ul);
    float ag0 = 0.0f, ag1 = 0.0f, au0 = 0.0f, au1 = 0.0f;
    for (int b = int(lane8); b < nblk; b += 8) {
        q8_1_blk xb = xq[b];
        ag0 += dot_q4_soa_q8_1_blk(gq0[b], float(gd0[b]), xb);
        ag1 += dot_q4_soa_q8_1_blk(gq1[b], float(gd1[b]), xb);
        au0 += dot_q4_soa_q8_1_blk(uq0[b], float(ud0[b]), xb);
        au1 += dot_q4_soa_q8_1_blk(uq1[b], float(ud1[b]), xb);
    }
    ag0 = warp_sum8(ag0);
    ag1 = warp_sum8(ag1);
    au0 = warp_sum8(au0);
    au1 = warp_sum8(au1);
    threadgroup float sm_g[32];
    threadgroup float sm_u[32];
    if (lane8 == 0u) {
        sm_g[grp * 2] = ag0;
        sm_g[grp * 2 + 1] = ag1;
        sm_u[grp * 2] = au0;
        sm_u[grp * 2 + 1] = au1;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid < 32u) {
        uint lane = tid;
        float g = sm_g[tid];
        float u = sm_u[tid];
        float act = (p.act_kind == 1)
            ? (0.5f * g * (1.0f + tanh(0.7978845608f * (g + 0.044715f * g * g * g))))
            : (g / (1.0f + exp(-g)));
        float y = (row_base + int(tid) < p.n_ff) ? (act * u) : 0.0f;
        mtl_store_q8_1_warp(out_q8 + ulong(n_tile), y, lane);
    }
}

struct RadLlmQkvgB1Params { int n_q; int n_kv; int n_g; int k_dim; };

kernel void mtl_nax_qkvg_q4_tp_b1(
    const device uchar* Wq [[buffer(0)]],
    const device uchar* Wk [[buffer(1)]],
    const device uchar* Wv [[buffer(2)]],
    const device uchar* Wg [[buffer(3)]],
    const device q8_1_blk* xq [[buffer(4)]],
    device float* Q_out [[buffer(5)]],
    device float* K_out [[buffer(6)]],
    device float* V_out [[buffer(7)]],
    device float* G_out [[buffer(8)]],
    constant RadLlmQkvgB1Params& p [[buffer(9)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]])
{
    int nt_q = (p.n_q + 31) >> 5;
    int nt_kv = (p.n_kv + 31) >> 5;
    int gid = int(tgid);
    const device uchar* W;
    device float* Y;
    int n_out;
    int n_tile;
    if (gid < nt_q) {
        W = Wq; Y = Q_out; n_out = p.n_q; n_tile = gid;
    } else if (gid < nt_q + nt_kv) {
        W = Wk; Y = K_out; n_out = p.n_kv; n_tile = gid - nt_q;
    } else if (gid < nt_q + 2 * nt_kv) {
        W = Wv; Y = V_out; n_out = p.n_kv; n_tile = gid - nt_q - nt_kv;
    } else {
        W = Wg; Y = G_out; n_out = p.n_g; n_tile = gid - nt_q - 2 * nt_kv;
    }
    int row_base = n_tile * 32;
    if (row_base >= n_out) return;
    int nblk = p.k_dim >> 5;
    ulong tile_bytes = ulong(nblk) * 576ul;
    const device uchar* tbase = W + ulong(n_tile) * tile_bytes;
    uint wid = tid >> 5;
    uint lane = tid & 31u;
    int cx = int((lane & 1u) | ((lane >> 2u) & 2u));
    int cy = int(((lane >> 1u) & 3u) | ((lane >> 2u) & 4u));
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    for (int b = int(wid); b < nblk; b += 4) {
        const device uchar* bp = tbase + ulong(b) * 576ul;
        uint4 wv = reinterpret_cast<const device uint4*>(bp)[lane];
        half4 dw = reinterpret_cast<const device half4*>(bp + 512ul)[cy];
        const device q8_1_blk& xb = xq[b];
        half4 hqlo = half4(xb.q[cx]);
        half4 hqhi = half4(xb.q[4 + cx]);
        float qsum8 = 8.0f * (float(hqlo.x) + float(hqlo.y) + float(hqlo.z) + float(hqlo.w)
                            + float(hqhi.x) + float(hqhi.y) + float(hqhi.z) + float(hqhi.w));
        float xd = xb.d;
        uint w[4] = {wv.x, wv.y, wv.z, wv.w};
        float d[4] = {float(dw.x) * xd, float(dw.y) * xd, float(dw.z) * xd, float(dw.w) * xd};
        #pragma unroll
        for (int q = 0; q < 4; ++q) {
            half4 lo = half4(as_type<uchar4>(w[q] & 0x0f0f0f0fu));
            half4 hi = half4(as_type<uchar4>((w[q] >> 4) & 0x0f0f0f0fu));
            half4 prod = fma(lo, hqlo, hi * hqhi);
            float si = (float(prod.x) + float(prod.y) + float(prod.z) + float(prod.w)) - qsum8;
            acc[q] = fma(d[q], si, acc[q]);
        }
    }
    #pragma unroll
    for (int q = 0; q < 4; ++q) {
        acc[q] += simd_shuffle_xor(acc[q], 1u);
        acc[q] += simd_shuffle_xor(acc[q], 8u);
    }
    threadgroup float sm[4][32];
    if (cx == 0) {
        for (int q = 0; q < 4; ++q) sm[wid][cy + q * 8] = acc[q];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid < 32u && row_base + int(tid) < n_out) {
        Y[row_base + int(tid)] = sm[0][tid] + sm[1][tid] + sm[2][tid] + sm[3][tid];
    }
}

struct RadLlmQkvB1Params { int n_q; int n_kv; int k_dim; };

kernel void mtl_nax_qkv_q4_tp_b1(
    const device uchar* Wq [[buffer(0)]],
    const device uchar* Wk [[buffer(1)]],
    const device uchar* Wv [[buffer(2)]],
    const device q8_1_blk* xq [[buffer(3)]],
    device float* Q_out [[buffer(4)]],
    device float* K_out [[buffer(5)]],
    device float* V_out [[buffer(6)]],
    constant RadLlmQkvB1Params& p [[buffer(7)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]])
{
    int nt_q = (p.n_q + 31) >> 5;
    int nt_kv = (p.n_kv + 31) >> 5;
    int gid = int(tgid);
    const device uchar* W;
    device float* Y;
    int n_out;
    int n_tile;
    if (gid < nt_q) {
        W = Wq; Y = Q_out; n_out = p.n_q; n_tile = gid;
    } else if (gid < nt_q + nt_kv) {
        W = Wk; Y = K_out; n_out = p.n_kv; n_tile = gid - nt_q;
    } else {
        W = Wv; Y = V_out; n_out = p.n_kv; n_tile = gid - nt_q - nt_kv;
    }
    int row_base = n_tile * 32;
    if (row_base >= n_out) return;
    int nblk = p.k_dim >> 5;
    ulong tile_bytes = ulong(nblk) * 576ul;
    const device uchar* tbase = W + ulong(n_tile) * tile_bytes;
    uint wid = tid >> 5;
    uint lane = tid & 31u;
    int cx = int((lane & 1u) | ((lane >> 2u) & 2u));
    int cy = int(((lane >> 1u) & 3u) | ((lane >> 2u) & 4u));
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    for (int b = int(wid); b < nblk; b += 4) {
        const device uchar* bp = tbase + ulong(b) * 576ul;
        uint4 wv = reinterpret_cast<const device uint4*>(bp)[lane];
        half4 dw = reinterpret_cast<const device half4*>(bp + 512ul)[cy];
        const device q8_1_blk& xb = xq[b];
        half4 hqlo = half4(xb.q[cx]);
        half4 hqhi = half4(xb.q[4 + cx]);
        float qsum8 = 8.0f * (float(hqlo.x) + float(hqlo.y) + float(hqlo.z) + float(hqlo.w)
                            + float(hqhi.x) + float(hqhi.y) + float(hqhi.z) + float(hqhi.w));
        float xd = xb.d;
        uint w[4] = {wv.x, wv.y, wv.z, wv.w};
        float d[4] = {float(dw.x) * xd, float(dw.y) * xd, float(dw.z) * xd, float(dw.w) * xd};
        #pragma unroll
        for (int q = 0; q < 4; ++q) {
            half4 lo = half4(as_type<uchar4>(w[q] & 0x0f0f0f0fu));
            half4 hi = half4(as_type<uchar4>((w[q] >> 4) & 0x0f0f0f0fu));
            half4 prod = fma(lo, hqlo, hi * hqhi);
            float si = (float(prod.x) + float(prod.y) + float(prod.z) + float(prod.w)) - qsum8;
            acc[q] = fma(d[q], si, acc[q]);
        }
    }
    #pragma unroll
    for (int q = 0; q < 4; ++q) {
        acc[q] += simd_shuffle_xor(acc[q], 1u);
        acc[q] += simd_shuffle_xor(acc[q], 8u);
    }
    threadgroup float sm[4][32];
    if (cx == 0) {
        for (int q = 0; q < 4; ++q) sm[wid][cy + q * 8] = acc[q];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid < 32u && row_base + int(tid) < n_out) {
        Y[row_base + int(tid)] = sm[0][tid] + sm[1][tid] + sm[2][tid] + sm[3][tid];
    }
}

kernel void mtl_rad_llm_qkv_q4_b1(
    const device uchar* Wq [[buffer(0)]],
    const device uchar* Wk [[buffer(1)]],
    const device uchar* Wv [[buffer(2)]],
    const device q8_1_blk* xq [[buffer(3)]],
    device float* Q_out [[buffer(4)]],
    device float* K_out [[buffer(5)]],
    device float* V_out [[buffer(6)]],
    constant RadLlmQkvB1Params& p [[buffer(7)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]])
{
    int nt_q = (p.n_q + 31) >> 5;
    int nt_kv = (p.n_kv + 31) >> 5;
    int gid = int(tgid);
    const device uchar* W;
    device float* Y;
    int n_out;
    int n_tile;
    if (gid < nt_q) {
        W = Wq; Y = Q_out; n_out = p.n_q; n_tile = gid;
    } else if (gid < nt_q + nt_kv) {
        W = Wk; Y = K_out; n_out = p.n_kv; n_tile = gid - nt_q;
    } else {
        W = Wv; Y = V_out; n_out = p.n_kv; n_tile = gid - nt_q - nt_kv;
    }
    int nblk = p.k_dim >> 5;
    int grp = int(tid >> 3);
    uint lane8 = tid & 7u;
    int r0 = n_tile * 32 + grp * 2;
    int r1 = r0 + 1;
    if (r0 >= n_out) return;
    int r1c = min(r1, n_out - 1);
    ulong rbytes = q4_soa_row_bytes(nblk);
    const device uint4* q0 = reinterpret_cast<const device uint4*>(W + ulong(r0) * rbytes);
    const device half* d0 = reinterpret_cast<const device half*>(W + ulong(r0) * rbytes + ulong(nblk) * 16ul);
    const device uint4* q1 = reinterpret_cast<const device uint4*>(W + ulong(r1c) * rbytes);
    const device half* d1 = reinterpret_cast<const device half*>(W + ulong(r1c) * rbytes + ulong(nblk) * 16ul);
    float acc0 = 0.0f, acc1 = 0.0f;
    for (int b = int(lane8); b < nblk; b += 8) {
        q8_1_blk xb = xq[b];
        acc0 += dot_q4_soa_q8_1_blk(q0[b], float(d0[b]), xb);
        acc1 += dot_q4_soa_q8_1_blk(q1[b], float(d1[b]), xb);
    }
    acc0 = warp_sum8(acc0);
    acc1 = warp_sum8(acc1);
    if (lane8 == 0u) {
        Y[r0] = acc0;
        if (r1 < n_out) Y[r1] = acc1;
    }
}

kernel void mtl_gemv_q4_0_b1_anyk(
    const device uchar* W [[buffer(0)]],
    const device q8_1_blk* Xq [[buffer(1)]],
    device float* Y [[buffer(2)]],
    constant GemmParams& p [[buffer(3)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]])
{
    int nblk = p.k >> 5;
    int grp = int(tid >> 3);
    uint lane8 = tid & 7u;
    int r0 = int(tgid) * 32 + grp * 2;
    int r1 = r0 + 1;
    if (r0 >= p.n) return;
    int r1c = min(r1, p.n - 1);
    ulong rbytes = q4_soa_row_bytes(nblk);
    const device uint4* q0 = reinterpret_cast<const device uint4*>(W + ulong(r0) * rbytes);
    const device half* d0 = reinterpret_cast<const device half*>(W + ulong(r0) * rbytes + ulong(nblk) * 16ul);
    const device uint4* q1 = reinterpret_cast<const device uint4*>(W + ulong(r1c) * rbytes);
    const device half* d1 = reinterpret_cast<const device half*>(W + ulong(r1c) * rbytes + ulong(nblk) * 16ul);
    float acc0 = 0.0f, acc1 = 0.0f;
    for (int b = int(lane8); b < nblk; b += 8) {
        q8_1_blk xb = Xq[b];
        acc0 += dot_q4_soa_q8_1_blk(q0[b], float(d0[b]), xb);
        acc1 += dot_q4_soa_q8_1_blk(q1[b], float(d1[b]), xb);
    }
    acc0 = warp_sum8(acc0);
    acc1 = warp_sum8(acc1);
    if (lane8 == 0u) {
        Y[r0] = acc0;
        if (r1 < p.n) Y[r1] = acc1;
    }
}
