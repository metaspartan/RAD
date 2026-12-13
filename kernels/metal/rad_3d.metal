struct Rad3dGeluParams {
    int n;
    int approx;
};

kernel void mtl_3d_gelu(
    device const float* x [[buffer(0)]],
    device float* y [[buffer(1)]],
    constant Rad3dGeluParams& p [[buffer(2)]],
    uint gid [[thread_position_in_grid]]
) {
    if ((int)gid >= p.n) return;
    float v = x[gid];
    if (p.approx != 0) {
        float c = 0.7978845608028654f * (v + 0.044715f * v * v * v);
        float t = tanh(clamp(c, -15.0f, 15.0f));
        y[gid] = 0.5f * v * (1.0f + t);
    } else {
        float a = abs(v) * 0.7071067811865475f;
        float t = 1.0f / (1.0f + 0.3275911f * a);
        float poly = t * (0.254829592f + t * (-0.284496736f + t * (1.421413741f + t * (-1.453152027f + t * 1.061405429f))));
        float erfa = 1.0f - poly * exp(-a * a);
        float erfv = v >= 0.0f ? erfa : -erfa;
        y[gid] = 0.5f * v * (1.0f + erfv);
    }
}

struct Rad3dLnAdalnParams {
    int n_tokens;
    int dim;
    float eps;
    int flags;
};

kernel void mtl_3d_layernorm_adaln(
    device const float* x [[buffer(0)]],
    device const float* gamma [[buffer(1)]],
    device const float* beta [[buffer(2)]],
    device const float* shift [[buffer(3)]],
    device const float* scale [[buffer(4)]],
    device float* y [[buffer(5)]],
    constant Rad3dLnAdalnParams& p [[buffer(6)]],
    uint row [[threadgroup_position_in_grid]],
    uint tid [[thread_position_in_threadgroup]],
    uint tpg [[threads_per_threadgroup]]
) {
    if ((int)row >= p.n_tokens) return;
    threadgroup float s_sum[256];
    threadgroup float s_sq[256];
    device const float* xr = x + (size_t)row * (size_t)p.dim;
    device float* yr = y + (size_t)row * (size_t)p.dim;
    float sum = 0.0f;
    for (int i = (int)tid; i < p.dim; i += (int)tpg) {
        sum += xr[i];
    }
    s_sum[tid] = sum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint s = tpg >> 1; s > 0; s >>= 1) {
        if (tid < s) s_sum[tid] += s_sum[tid + s];
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    float mean = s_sum[0] / (float)p.dim;
    float sq = 0.0f;
    for (int i = (int)tid; i < p.dim; i += (int)tpg) {
        float d = xr[i] - mean;
        sq += d * d;
    }
    s_sq[tid] = sq;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint s = tpg >> 1; s > 0; s >>= 1) {
        if (tid < s) s_sq[tid] += s_sq[tid + s];
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    float inv = rsqrt(s_sq[0] / (float)p.dim + p.eps);
    bool has_g = (p.flags & 1) != 0;
    bool has_b = (p.flags & 2) != 0;
    bool has_mod = (p.flags & 4) != 0;
    bool per_tok = (p.flags & 8) != 0;
    bool strided6 = (p.flags & 16) != 0;
    size_t mod_off = strided6 ? ((size_t)row * 6 * (size_t)p.dim) : (per_tok ? ((size_t)row * (size_t)p.dim) : 0);
    for (int i = (int)tid; i < p.dim; i += (int)tpg) {
        float v = (xr[i] - mean) * inv;
        if (has_g) v *= gamma[i];
        if (has_b) v += beta[i];
        if (has_mod) v = v * (1.0f + scale[mod_off + i]) + shift[mod_off + i];
        yr[i] = v;
    }
}

struct Rad3dQkRopeParams {
    int n_tokens;
    int n_heads;
    int dh;
    float eps;
    float rope_base;
    int flags;
};

kernel void mtl_3d_qk_rmsnorm_rope3d(
    device float* q [[buffer(0)]],
    device float* k [[buffer(1)]],
    device const float* q_gamma [[buffer(2)]],
    device const float* k_gamma [[buffer(3)]],
    device const int* coords [[buffer(4)]],
    constant Rad3dQkRopeParams& p [[buffer(5)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint2 tid_v [[thread_position_in_threadgroup]],
    uint2 tpg_v [[threads_per_threadgroup]]
) {
    uint tid = tid_v.x;
    uint tpg = tpg_v.x;
    int h = (int)tgid.x;
    int tok = (int)tgid.y;
    if (h >= p.n_heads || tok >= p.n_tokens) return;
    bool has_k = (p.flags & 1) != 0;
    bool has_qg = (p.flags & 2) != 0;
    bool has_kg = (p.flags & 4) != 0;
    bool norm_first = (p.flags & 8) != 0;
    bool per_head = (p.flags & 16) != 0;
    bool has_coords = (p.flags & 32) != 0;
    size_t base = ((size_t)tok * (size_t)p.n_heads + (size_t)h) * (size_t)p.dh;
    int fdim = (p.dh / 2) / 3;
    float cx = has_coords ? (float)coords[tok * 3 + 0] : 0.0f;
    float cy = has_coords ? (float)coords[tok * 3 + 1] : 0.0f;
    float cz = has_coords ? (float)coords[tok * 3 + 2] : 0.0f;
    threadgroup float s_buf[256];
    for (int pass = 0; pass < (has_k ? 2 : 1); ++pass) {
        device float* ptr = (pass == 0) ? (q + base) : (k + base);
        bool do_g = (pass == 0) ? has_qg : has_kg;
        device const float* gptr = (pass == 0) ? q_gamma : k_gamma;
        size_t goff = per_head ? (size_t)h * (size_t)p.dh : 0;
        if (!norm_first && has_coords && fdim > 0) {
            for (int m = (int)tid; m < 3 * fdim; m += (int)tpg) {
                int axis = m / fdim;
                int fi = m - axis * fdim;
                float coord = (axis == 0) ? cx : ((axis == 1) ? cy : cz);
                float omega = 1.0f / pow(p.rope_base, (float)fi / (float)fdim);
                float ang = coord * omega;
                float c = cos(ang);
                float s = sin(ang);
                float v0 = ptr[2 * m];
                float v1 = ptr[2 * m + 1];
                ptr[2 * m] = v0 * c - v1 * s;
                ptr[2 * m + 1] = v0 * s + v1 * c;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        if (do_g) {
            float ss = 0.0f;
            for (int i = (int)tid; i < p.dh; i += (int)tpg) {
                float v = ptr[i];
                ss += v * v;
            }
            s_buf[tid] = ss;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            for (uint s = tpg >> 1; s > 0; s >>= 1) {
                if (tid < s) s_buf[tid] += s_buf[tid + s];
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
            float inv = rsqrt(s_buf[0] / (float)p.dh + p.eps);
            for (int i = (int)tid; i < p.dh; i += (int)tpg) {
                ptr[i] = ptr[i] * inv * gptr[goff + i];
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        if (norm_first && has_coords && fdim > 0) {
            for (int m = (int)tid; m < 3 * fdim; m += (int)tpg) {
                int axis = m / fdim;
                int fi = m - axis * fdim;
                float coord = (axis == 0) ? cx : ((axis == 1) ? cy : cz);
                float omega = 1.0f / pow(p.rope_base, (float)fi / (float)fdim);
                float ang = coord * omega;
                float c = cos(ang);
                float s = sin(ang);
                float v0 = ptr[2 * m];
                float v1 = ptr[2 * m + 1];
                ptr[2 * m] = v0 * c - v1 * s;
                ptr[2 * m + 1] = v0 * s + v1 * c;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
}

struct Rad3dRope2dParams {
    int n_tokens;
    int n_prefix;
    int n_heads;
    int dh;
};

kernel void mtl_3d_rope2d(
    device float* q [[buffer(0)]],
    device float* k [[buffer(1)]],
    device const float* cos_tbl [[buffer(2)]],
    device const float* sin_tbl [[buffer(3)]],
    constant Rad3dRope2dParams& p [[buffer(4)]],
    uint3 gid [[thread_position_in_grid]]
) {
    int half_d = p.dh >> 1;
    int m = (int)gid.x;
    int h = (int)gid.y;
    int tok = (int)gid.z + p.n_prefix;
    if (m >= half_d || h >= p.n_heads || tok >= p.n_tokens) return;
    int pt = tok - p.n_prefix;
    float c = cos_tbl[(size_t)pt * (size_t)p.dh + (size_t)m];
    float s = sin_tbl[(size_t)pt * (size_t)p.dh + (size_t)m];
    size_t base = ((size_t)tok * (size_t)p.n_heads + (size_t)h) * (size_t)p.dh;
    float q0 = q[base + m];
    float q1 = q[base + m + half_d];
    q[base + m] = q0 * c - q1 * s;
    q[base + m + half_d] = q1 * c + q0 * s;
    float k0 = k[base + m];
    float k1 = k[base + m + half_d];
    k[base + m] = k0 * c - k1 * s;
    k[base + m + half_d] = k1 * c + k0 * s;
}

struct Rad3dSparseGatherParams {
    int n_vox;
    int c_in;
    int k_tap;
};

kernel void mtl_3d_sparse_gather(
    device const float* x [[buffer(0)]],
    device const int* nbr_idx [[buffer(1)]],
    device float* out [[buffer(2)]],
    constant Rad3dSparseGatherParams& p [[buffer(3)]],
    uint2 gid [[thread_position_in_grid]]
) {
    int c = (int)gid.x;
    int n = (int)gid.y;
    if (c >= p.c_in || n >= p.n_vox) return;
    int src = nbr_idx[(size_t)n * 27 + (size_t)p.k_tap];
    out[(size_t)n * (size_t)p.c_in + (size_t)c] = (src >= 0) ? x[(size_t)src * (size_t)p.c_in + (size_t)c] : 0.0f;
}

struct Rad3dSparseConvParams {
    int n_vox;
    int c_in;
    int c_out;
    int has_bias;
};

kernel void mtl_3d_sparse_conv3d(
    device const float* x [[buffer(0)]],
    device const float* w [[buffer(1)]],
    device const float* bias [[buffer(2)]],
    device const int* nbr_idx [[buffer(3)]],
    device float* y [[buffer(4)]],
    constant Rad3dSparseConvParams& p [[buffer(5)]],
    uint2 gid [[thread_position_in_grid]]
) {
    int co = (int)gid.x;
    int n = (int)gid.y;
    if (co >= p.c_out || n >= p.n_vox) return;
    float acc = p.has_bias ? bias[co] : 0.0f;
    size_t w_co = (size_t)co * 27 * (size_t)p.c_in;
    device const int* nbr = nbr_idx + (size_t)n * 27;
    for (int k = 0; k < 27; ++k) {
        int src = nbr[k];
        if (src < 0) continue;
        device const float* xp = x + (size_t)src * (size_t)p.c_in;
        device const float* wp = w + w_co + (size_t)k * (size_t)p.c_in;
        int ci = 0;
        for (; ci + 3 < p.c_in; ci += 4) {
            acc += xp[ci] * wp[ci] + xp[ci + 1] * wp[ci + 1] + xp[ci + 2] * wp[ci + 2] + xp[ci + 3] * wp[ci + 3];
        }
        for (; ci < p.c_in; ++ci) acc += xp[ci] * wp[ci];
    }
    y[(size_t)n * (size_t)p.c_out + (size_t)co] = acc;
}

struct Rad3dVarlenAttnParams {
    int n_windows;
    int n_tokens;
    int n_heads;
    int dh;
    int head_offset;
    int head_count;
};

kernel void mtl_3d_varlen_attn(
    device const float* q [[buffer(0)]],
    device const float* k [[buffer(1)]],
    device const float* v [[buffer(2)]],
    device float* out [[buffer(3)]],
    device const int* fwd_idx [[buffer(4)]],
    device const int* cu_seqlens [[buffer(5)]],
    constant Rad3dVarlenAttnParams& p [[buffer(6)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint2 tid_v [[thread_position_in_threadgroup]]
) {
    int qi = (int)tgid.x;
    int lh = (int)tgid.y;
    int lane = (int)tid_v.x;
    if (qi >= p.n_tokens || lh >= p.head_count) return;
    int lo = 0;
    int hi = p.n_windows - 1;
    while (lo < hi) {
        int mid = (lo + hi + 1) >> 1;
        if (cu_seqlens[mid] <= qi) lo = mid;
        else hi = mid - 1;
    }
    int s0 = cu_seqlens[lo];
    int s1 = cu_seqlens[lo + 1];
    int h = p.head_offset + lh;
    float scale = rsqrt((float)p.dh);
    int q_tok = fwd_idx[qi];
    device const float* qp = q + ((size_t)q_tok * (size_t)p.n_heads + (size_t)h) * (size_t)p.dh;
    float q_r[4];
    float acc[4];
    for (int r = 0; r < 4; ++r) {
        int d = lane + r * 32;
        q_r[r] = (d < p.dh) ? qp[d] : 0.0f;
        acc[r] = 0.0f;
    }
    float m_max = -1e30f;
    float l_sum = 0.0f;
    for (int ki = s0; ki < s1; ++ki) {
        int k_tok = fwd_idx[ki];
        size_t kv_off = ((size_t)k_tok * (size_t)p.n_heads + (size_t)h) * (size_t)p.dh;
        device const float* kp = k + kv_off;
        device const float* vp = v + kv_off;
        float dot = 0.0f;
        for (int r = 0; r < 4; ++r) {
            int d = lane + r * 32;
            if (d < p.dh) dot = fma(q_r[r], kp[d], dot);
        }
        dot = simd_sum(dot);
        float sc = dot * scale;
        float m_new = max(m_max, sc);
        float alpha = exp(m_max - m_new);
        float beta = exp(sc - m_new);
        l_sum = l_sum * alpha + beta;
        for (int r = 0; r < 4; ++r) {
            int d = lane + r * 32;
            if (d < p.dh) acc[r] = fma(beta, vp[d], acc[r] * alpha);
        }
        m_max = m_new;
    }
    float inv_l = 1.0f / max(l_sum, 1e-12f);
    device float* op = out + ((size_t)q_tok * (size_t)p.n_heads + (size_t)h) * (size_t)p.dh;
    for (int r = 0; r < 4; ++r) {
        int d = lane + r * 32;
        if (d < p.dh) op[d] = acc[r] * inv_l;
    }
}

struct Rad3dStridedGateParams {
    int n_rows;
    int dim;
    int gate_stride;
    int gate_offset;
};

kernel void mtl_3d_strided_gated_add(
    device float* h [[buffer(0)]],
    device const float* u [[buffer(1)]],
    device const float* gate_buf [[buffer(2)]],
    constant Rad3dStridedGateParams& p [[buffer(3)]],
    uint gid [[thread_position_in_grid]]
) {
    size_t total = (size_t)p.n_rows * (size_t)p.dim;
    if ((size_t)gid >= total) return;
    size_t row = (size_t)gid / (size_t)p.dim;
    size_t c = (size_t)gid - row * (size_t)p.dim;
    float g = gate_buf[row * (size_t)p.gate_stride + (size_t)p.gate_offset + c];
    h[gid] = fma(g, u[gid], h[gid]);
}

struct Rad3dConvDenseParams {
    int c_in;
    int c_out;
    int d;
    int h;
    int w_sp;
    int has_bias;
};

kernel void mtl_3d_conv3d_dense(
    device const float* x [[buffer(0)]],
    device const float* w [[buffer(1)]],
    device const float* bias [[buffer(2)]],
    device float* y [[buffer(3)]],
    constant Rad3dConvDenseParams& p [[buffer(4)]],
    uint2 gid [[thread_position_in_grid]]
) {
    int spatial = p.d * p.h * p.w_sp;
    int idx = (int)gid.x;
    int co = (int)gid.y;
    if (idx >= spatial || co >= p.c_out) return;
    int wz = idx % p.w_sp;
    int tmp = idx / p.w_sp;
    int hy = tmp % p.h;
    int dx = tmp / p.h;
    float acc = p.has_bias ? bias[co] : 0.0f;
    size_t hw = (size_t)p.h * (size_t)p.w_sp;
    size_t dhw = (size_t)spatial;
    size_t w_co = (size_t)co * (size_t)p.c_in * 27;
    for (int ci = 0; ci < p.c_in; ++ci) {
        size_t xc = (size_t)ci * dhw;
        size_t wc = w_co + (size_t)ci * 27;
        for (int kd = 0; kd < 3; ++kd) {
            int ix = dx + kd - 1;
            if (ix < 0 || ix >= p.d) continue;
            for (int kh = 0; kh < 3; ++kh) {
                int iy = hy + kh - 1;
                if (iy < 0 || iy >= p.h) continue;
                size_t x_row = xc + (size_t)ix * hw + (size_t)iy * (size_t)p.w_sp;
                size_t w_row = wc + (size_t)(kd * 9 + kh * 3);
                if (wz > 0) acc += x[x_row + wz - 1] * w[w_row + 0];
                acc += x[x_row + wz] * w[w_row + 1];
                if (wz + 1 < p.w_sp) acc += x[x_row + wz + 1] * w[w_row + 2];
            }
        }
    }
    y[(size_t)co * dhw + (size_t)idx] = acc;
}

struct Rad3dChanLnParams {
    int c;
    int spatial;
    float eps;
    int flags;
};

kernel void mtl_3d_channel_ln_silu(
    device const float* x [[buffer(0)]],
    device const float* gamma [[buffer(1)]],
    device const float* beta [[buffer(2)]],
    device float* y [[buffer(3)]],
    constant Rad3dChanLnParams& p [[buffer(4)]],
    uint pos [[threadgroup_position_in_grid]],
    uint tid [[thread_position_in_threadgroup]],
    uint tpg [[threads_per_threadgroup]]
) {
    if ((int)pos >= p.spatial) return;
    threadgroup float s_sum[256];
    threadgroup float s_sq[256];
    float sum = 0.0f;
    for (int ci = (int)tid; ci < p.c; ci += (int)tpg) {
        sum += x[(size_t)ci * (size_t)p.spatial + (size_t)pos];
    }
    s_sum[tid] = sum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint s = tpg >> 1; s > 0; s >>= 1) {
        if (tid < s) s_sum[tid] += s_sum[tid + s];
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    float mean = s_sum[0] / (float)p.c;
    float sq = 0.0f;
    for (int ci = (int)tid; ci < p.c; ci += (int)tpg) {
        float d = x[(size_t)ci * (size_t)p.spatial + (size_t)pos] - mean;
        sq += d * d;
    }
    s_sq[tid] = sq;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint s = tpg >> 1; s > 0; s >>= 1) {
        if (tid < s) s_sq[tid] += s_sq[tid + s];
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    float inv = rsqrt(s_sq[0] / (float)p.c + p.eps);
    bool has_g = (p.flags & 1) != 0;
    bool has_b = (p.flags & 2) != 0;
    bool do_silu = (p.flags & 4) != 0;
    for (int ci = (int)tid; ci < p.c; ci += (int)tpg) {
        float v = (x[(size_t)ci * (size_t)p.spatial + (size_t)pos] - mean) * inv;
        if (has_g) v *= gamma[ci];
        if (has_b) v += beta[ci];
        if (do_silu) v = v / (1.0f + exp(-v));
        y[(size_t)ci * (size_t)p.spatial + (size_t)pos] = v;
    }
}

struct Rad3dShuffleParams {
    int c_out;
    int d;
    int h;
    int w_sp;
};

kernel void mtl_3d_pixel_shuffle3d(
    device const float* x [[buffer(0)]],
    device float* y [[buffer(1)]],
    constant Rad3dShuffleParams& p [[buffer(2)]],
    uint2 gid [[thread_position_in_grid]]
) {
    int d2 = p.d * 2;
    int h2 = p.h * 2;
    int w2 = p.w_sp * 2;
    int out_sp = d2 * h2 * w2;
    int idx = (int)gid.x;
    int co = (int)gid.y;
    if (idx >= out_sp || co >= p.c_out) return;
    int ow = idx % w2;
    int tmp = idx / w2;
    int oh = tmp % h2;
    int od = tmp / h2;
    int id = od >> 1;
    int ih = oh >> 1;
    int iw = ow >> 1;
    int sub = ((od & 1) << 2) | ((oh & 1) << 1) | (ow & 1);
    int ci = co * 8 + sub;
    size_t in_idx = ((size_t)ci * (size_t)(p.d * p.h * p.w_sp)) + (size_t)((id * p.h + ih) * p.w_sp + iw);
    y[(size_t)co * (size_t)out_sp + (size_t)idx] = x[in_idx];
}
