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
    if (tid == 0) {
        float invs[16];
        float mx = -1e30f;
        for (int s = 0; s < n_states; ++s) {
            float tss = 0.0f, tdt = 0.0f;
            for (int w = 0; w < 18; ++w) { tss += red_ss[s][w]; tdt += red_dt[s][w]; }
            float inv = rsqrt(tss / float(p.n_embd) + 1e-6f);
            invs[s] = inv;
            float sc = tdt * inv * inv_sqrt_d;
            scores[s] = sc;
            mx = fmax(mx, sc);
        }
        float sum = 0.0f;
        for (int s = 0; s < n_states; ++s) { scores[s] = exp(scores[s] - mx); sum += scores[s]; }
        float inv_sum = 1.0f / sum;
        for (int s = 0; s < n_states; ++s) scores[s] *= inv_sum * invs[s];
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
        if ((tid & 31u) == 0u) red_o[wid] = oss;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid == 0) {
            float tot = 0.0f;
            for (int w = 0; w < 18; ++w) tot += red_o[w];
            inv_out = rsqrt(tot / float(p.n_embd) + 1e-6f);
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
    uint tid [[thread_index_in_threadgroup]]
) {
    int exp_id = exp_counts[128 + int(tgid.y)];
    if (exp_id < 0) return;
    int cnt = exp_counts[exp_id];
    int t0 = int(tgid.z) * 32;
    if (cnt == 0 || t0 >= cnt) return;
    int off0 = exp_offsets[exp_id];
    int nt = min(32, cnt - t0);
    int row_base = int(tgid.x) * 32;
    int nblk_k = p.k >> 5;
    int nblk_ff = p.n_ff >> 5;
    float sc = p.has_scales ? scales[exp_id] : 1.0f;

    threadgroup int sm_tids[32];
    threadgroup int sm_sids[32];
    threadgroup half smA[32][72];
    threadgroup half smBg[32][72];
    threadgroup half smBu[32][72];
    if (int(tid) < nt) {
        sm_tids[tid] = tok_sorted[off0 + t0 + int(tid)];
        sm_sids[tid] = slot_sorted[off0 + t0 + int(tid)];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    ulong rbytes = q4_soa_row_bytes(nblk_k);
    ulong exp_bytes = ulong(2 * p.n_ff) * rbytes;
    const device uchar* base = W + ulong(exp_id) * exp_bytes;
    uint sg = tid >> 5;
    uint sg_m = (sg >> 1) * 16u;
    uint sg_n = (sg & 1u) * 16u;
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
    uint tid [[thread_index_in_threadgroup]]
) {
    int exp_id = exp_counts[128 + int(tgid.y)];
    if (exp_id < 0) return;
    int cnt = exp_counts[exp_id];
    int t0 = int(tgid.z) * 32;
    if (cnt == 0 || t0 >= cnt) return;
    int off0 = exp_offsets[exp_id];
    int nt = min(32, cnt - t0);
    int n0 = int(tgid.x) * 64;
    int nblk = p.n_ff >> 5;

    threadgroup int sm_tids[32];
    threadgroup int sm_sids[32];
    threadgroup float sm_wt[32];
    threadgroup half smA[32][72];
    threadgroup half smB[64][72];
    if (int(tid) < nt) {
        sm_tids[tid] = tok_sorted[off0 + t0 + int(tid)];
        sm_sids[tid] = slot_sorted[off0 + t0 + int(tid)];
        sm_wt[tid] = wt_sorted[off0 + t0 + int(tid)];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    ulong rbytes = q4_soa_row_bytes(nblk);
    ulong exp_bytes = ulong(p.n_embd) * rbytes;
    const device uchar* ebase = W + ulong(exp_id) * exp_bytes;
    uint sg = tid >> 5;
    uint sg_m = (sg >> 1) * 16u;
    uint sg_n = (sg & 1u) * 32u;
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
            if (p.use_slots) {
                y_out[(ulong(sm_tids[m]) * ulong(p.n_used) + ulong(sm_sids[m])) * ulong(p.n_embd) + ulong(row)] = v;
            } else {
                atomic_fetch_add_explicit(&ya[ulong(sm_tids[m]) * ulong(p.n_embd) + ulong(row)], v, memory_order_relaxed);
            }
        }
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

struct RadLlmLowBitParams { int n; int k; int B; };

kernel void mtl_rad_llm_q1_0_dequant_f16(
    const device uchar* W [[buffer(0)]],
    device half* dst [[buffer(1)]],
    constant RadLlmLowBitParams& p [[buffer(2)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]])
{
    int row = int(tgid.x);
    int nblk = p.k >> 7;
    if (row >= p.n) return;
    const device uchar* wrow = W + ulong(row) * ulong(nblk) * 18ul;
    device half4* drow = reinterpret_cast<device half4*>(dst + ulong(row) * ulong(p.k));
    int total_u16 = nblk * 8;
    for (int idx = int(tid); idx < total_u16; idx += 128) {
        int bi = idx >> 3;
        int sub = idx & 7;
        const device ushort* bp16 = reinterpret_cast<const device ushort*>(wrow + ulong(bi) * 18ul);
        ushort dh = bp16[0];
        ushort nw = ~bp16[1 + sub];
        ulong doff = ulong(bi) * 32ul + ulong(sub) * 4ul;
        ushort4 s0 = (ushort4(nw << 15, nw << 14, nw << 13, nw << 12) & ushort4(0x8000u)) ^ ushort4(dh);
        ushort4 s1 = (ushort4(nw << 11, nw << 10, nw << 9,  nw << 8)  & ushort4(0x8000u)) ^ ushort4(dh);
        ushort4 s2 = (ushort4(nw << 7,  nw << 6,  nw << 5,  nw << 4)  & ushort4(0x8000u)) ^ ushort4(dh);
        ushort4 s3 = (ushort4(nw << 3,  nw << 2,  nw << 1,  nw)       & ushort4(0x8000u)) ^ ushort4(dh);
        drow[doff + 0] = as_type<half4>(s0);
        drow[doff + 1] = as_type<half4>(s1);
        drow[doff + 2] = as_type<half4>(s2);
        drow[doff + 3] = as_type<half4>(s3);
    }
}

kernel void mtl_rad_llm_q2_0_dequant_f16(
    const device uchar* W [[buffer(0)]],
    device half* dst [[buffer(1)]],
    constant RadLlmLowBitParams& p [[buffer(2)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]])
{
    int row = int(tgid.x);
    int nblk = p.k >> 6;
    if (row >= p.n) return;
    const device uchar* wrow = W + ulong(row) * ulong(nblk) * 18ul;
    device half4* drow = reinterpret_cast<device half4*>(dst + ulong(row) * ulong(p.k));
    int total_u16 = nblk * 8;
    for (int idx = int(tid); idx < total_u16; idx += 128) {
        int bi = idx >> 3;
        int sub = idx & 7;
        const device ushort* bp16 = reinterpret_cast<const device ushort*>(wrow + ulong(bi) * 18ul);
        half d = as_type<half>(bp16[0]);
        uint w16 = uint(bp16[1 + sub]);
        ulong doff = ulong(bi) * 16ul + ulong(sub) * 2ul;
        half4 wv0 = half4(int(w16 & 3u) - 1, int((w16 >> 2) & 3u) - 1, int((w16 >> 4) & 3u) - 1, int((w16 >> 6) & 3u) - 1);
        half4 wv1 = half4(int((w16 >> 8) & 3u) - 1, int((w16 >> 10) & 3u) - 1, int((w16 >> 12) & 3u) - 1, int((w16 >> 14) & 3u) - 1);
        drow[doff + 0] = wv0 * d;
        drow[doff + 1] = wv1 * d;
    }
}

kernel void mtl_rad_llm_gemm_q1_0(
    const device uchar* W [[buffer(0)]],
    const device float* X [[buffer(1)]],
    device float* Y [[buffer(2)]],
    constant RadLlmLowBitParams& p [[buffer(3)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    int row = int(tgid.x) * 4 + int(sg);
    int bt = int(tgid.y);
    if (row >= p.n || bt >= p.B) return;
    int nblk = p.k >> 7;
    const device uchar* wrow = W + ulong(row) * ulong(nblk) * 18ul;
    const device float4* x4 = reinterpret_cast<const device float4*>(X + ulong(bt) * ulong(p.k));
    int sub = int(lane & 7u);
    int bi0 = int(lane >> 3u);
    float acc = 0.0f;
    for (int bi = bi0; bi < nblk; bi += 4) {
        const device ushort* bp = reinterpret_cast<const device ushort*>(wrow + ulong(bi) * 18ul);
        float d = float(as_type<half>(bp[0]));
        uint nw = ~uint(bp[1 + sub]);
        const device float4* xb = x4 + ulong(bi) * 32ul + ulong(sub) * 4ul;
        uint4 m0 = uint4(nw << 31, nw << 30, nw << 29, nw << 28) & 0x80000000u;
        uint4 m1 = uint4(nw << 27, nw << 26, nw << 25, nw << 24) & 0x80000000u;
        uint4 m2 = uint4(nw << 23, nw << 22, nw << 21, nw << 20) & 0x80000000u;
        uint4 m3 = uint4(nw << 19, nw << 18, nw << 17, nw << 16) & 0x80000000u;
        float4 s = (as_type<float4>(as_type<uint4>(xb[0]) ^ m0) + as_type<float4>(as_type<uint4>(xb[1]) ^ m1))
                 + (as_type<float4>(as_type<uint4>(xb[2]) ^ m2) + as_type<float4>(as_type<uint4>(xb[3]) ^ m3));
        acc = fma((s.x + s.y) + (s.z + s.w), d, acc);
    }
    acc = simd_sum(acc);
    if (lane == 0u) Y[ulong(bt) * ulong(p.n) + ulong(row)] = acc;
}

kernel void mtl_rad_llm_gemm_q2_0(
    const device uchar* W [[buffer(0)]],
    const device float* X [[buffer(1)]],
    device float* Y [[buffer(2)]],
    constant RadLlmLowBitParams& p [[buffer(3)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    int row = int(tgid.x) * 4 + int(sg);
    int bt = int(tgid.y);
    if (row >= p.n || bt >= p.B) return;
    int nblk = p.k >> 6;
    const device uchar* wrow = W + ulong(row) * ulong(nblk) * 18ul;
    const device float4* x4 = reinterpret_cast<const device float4*>(X + ulong(bt) * ulong(p.k));
    float acc = 0.0f;
    for (int bi = int(lane); bi < nblk; bi += 32) {
        const device ushort* bp = reinterpret_cast<const device ushort*>(wrow + ulong(bi) * 18ul);
        float d = float(as_type<half>(bp[0]));
        const device float4* xb = x4 + ulong(bi) * 16ul;
        float bsum = 0.0f;
        for (int s = 0; s < 8; ++s) {
            uint w16 = uint(bp[1 + s]);
            float4 wv0 = float4(int(w16 & 3u) - 1, int((w16 >> 2) & 3u) - 1, int((w16 >> 4) & 3u) - 1, int((w16 >> 6) & 3u) - 1);
            float4 wv1 = float4(int((w16 >> 8) & 3u) - 1, int((w16 >> 10) & 3u) - 1, int((w16 >> 12) & 3u) - 1, int((w16 >> 14) & 3u) - 1);
            bsum += dot(xb[s * 2 + 0], wv0) + dot(xb[s * 2 + 1], wv1);
        }
        acc = fma(bsum, d, acc);
    }
    acc = simd_sum(acc);
    if (lane == 0u) Y[ulong(bt) * ulong(p.n) + ulong(row)] = acc;
}
