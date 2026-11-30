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
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (p.store_kv != 0 && kv_pos >= 0 && kv_pos < p.max_ctx) {
            ulong off = (ulong(kv_pos) * ulong(p.n_head_kv) + ulong(kh_idx)) * ulong(dh);
            for (int d = int(tid); d < dh; d += 32) {
                kc[off + ulong(d)] = half(sm_v[d]);
                vc[off + ulong(d)] = half(vh[d]);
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
    float scale = rsqrt(float(dh));
    int start = (p.swa_window > 0 && p.seq_len > p.swa_window) ? (p.seq_len - p.swa_window) : 0;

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
    if (p.act_kind == 1) {
        float c = 0.7978845608f * (g + 0.044715f * g * g * g);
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
