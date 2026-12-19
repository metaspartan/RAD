struct JangtParams {
    int n;
    int k;
    int b;
    int bits_x2;
    int words;
    int n_out;
    uint mult;
    float mu0;
    float mu1;
    float isd0;
    float isd1;
    int flags;
};

struct JanghParams {
    int n;
    int k;
    int b;
    int bits;
    int words;
};

struct AffineG64Params {
    int n;
    int k;
    int b;
    int bits;
    int row_words;
};

inline float mtl_f16_bits_to_f32(ushort h) {
    return float(as_type<half>(h));
}

inline void mtl_fwht_tg(threadgroup float* s, int blk, uint tid) {
    float inv = (blk == 128) ? 0.08838834764831845f : 0.1767766952966369f;
    for (int len = 1; len < blk; len <<= 1) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (int(tid) < (blk >> 1)) {
            int g = int(tid) / len;
            int j = int(tid) - g * len;
            int idx = g * (len << 1) + j;
            float a = s[idx];
            float b = s[idx + len];
            s[idx] = a + b;
            s[idx + len] = a - b;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (int(tid) < blk) s[tid] *= inv;
    threadgroup_barrier(mem_flags::mem_threadgroup);
}

kernel void mtl_jangt_gemm_f32(
    device const uint* jt_packed [[buffer(0)]],
    device const float* jt_scale [[buffer(1)]],
    device const float* jt_su [[buffer(2)]],
    device const float* jt_cs [[buffer(3)]],
    device const int* jt_ocol [[buffer(4)]],
    device const ushort* jt_wout [[buffer(5)]],
    device const float* x [[buffer(6)]],
    device float* y [[buffer(7)]],
    constant JangtParams& p [[buffer(8)]],
    uint2 gid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    int row = int(gid.x);
    int m = int(gid.y);
    if (row >= p.n || m >= p.b) return;
    threadgroup float s_x[128];
    threadgroup float s_red[128];
    device const float* xm = x + ulong(m) * ulong(p.k);
    device const uint* wp = jt_packed + ulong(row) * ulong(p.words);
    uint b2 = uint(p.bits_x2);
    float acc = 0.0f;
    for (int k0 = 0; k0 < p.k; k0 += 128) {
        int c = k0 + int(tid);
        float v = xm[c];
        if ((p.flags & 1) != 0) v *= jt_su[c];
        if ((p.flags & 2) != 0) v *= jt_cs[c];
        if ((p.flags & 4) != 0) {
            for (int oj = 0; oj < p.n_out; ++oj) {
                if (jt_ocol[oj] == c) v = 0.0f;
            }
        }
        s_x[tid] = v;
        mtl_fwht_tg(s_x, 128, tid);
        if (tid < 64u) {
            uint t = uint((k0 >> 1) + int(tid));
            uint bit = t * b2 - ((b2 & 1u) ? (t & 1u) : 0u);
            uint wi = bit >> 5;
            uint sh = bit & 31u;
            uint st = wp[wi] >> sh;
            if (sh + 12u > 32u && wi + 1u < uint(p.words)) st |= wp[wi + 1u] << (32u - sh);
            st &= 4095u;
            uint pat = ((st * p.mult) & 0x8fff8fffu) | 0x30003000u;
            float w0 = (mtl_f16_bits_to_f32(ushort(pat & 0xffffu)) - p.mu0) * p.isd0;
            float w1 = (mtl_f16_bits_to_f32(ushort(pat >> 16)) - p.mu1) * p.isd1;
            acc = fma(s_x[tid * 2u], w0, fma(s_x[tid * 2u + 1u], w1, acc));
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    s_red[tid] = (tid < 64u) ? acc : 0.0f;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint s = 32u; s > 0u; s >>= 1) {
        if (tid < s) s_red[tid] += s_red[tid + s];
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (tid == 0u) {
        float val = s_red[0] * jt_scale[row];
        if ((p.flags & 4) != 0) {
            device const ushort* wo = jt_wout + ulong(row) * ulong(p.n_out);
            for (int oj = 0; oj < p.n_out; ++oj) {
                int col = jt_ocol[oj];
                if (col >= 0 && col < p.k) val = fma(xm[col], mtl_f16_bits_to_f32(wo[oj]), val);
            }
        }
        y[ulong(m) * ulong(p.n) + ulong(row)] = val;
    }
}

kernel void mtl_jangh_gemm_f32(
    device const uint* tq2_packed [[buffer(0)]],
    device const ushort* tq2_scales [[buffer(1)]],
    device const float* x [[buffer(2)]],
    device float* y [[buffer(3)]],
    constant JanghParams& p [[buffer(4)]],
    uint2 gid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    int row = int(gid.x);
    int m = int(gid.y);
    if (row >= p.n || m >= p.b) return;
    threadgroup float s_lv[16];
    threadgroup float s_x[32];
    threadgroup float s_red[32];
    if (int(tid) < (1 << p.bits)) {
        float alpha = (p.bits == 2) ? 0.893f : ((p.bits == 3) ? 0.47125f : 0.2405f);
        float beta = (p.bits == 2) ? 0.05065f : ((p.bits == 3) ? 0.0116f : 0.0021f);
        float u = float(tid) - 0.5f * float((1 << p.bits) - 1);
        s_lv[tid] = u * (alpha + beta * u * u);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    device const float* xm = x + ulong(m) * ulong(p.k);
    device const uint* wp = tq2_packed + ulong(row) * ulong(p.words);
    uint mask = (1u << p.bits) - 1u;
    float acc = 0.0f;
    for (int k0 = 0; k0 < p.k; k0 += 32) {
        if (tid < 32u) s_x[tid] = xm[k0 + int(tid)];
        mtl_fwht_tg(s_x, 32, tid);
        if (tid < 32u) {
            uint bit = uint((k0 + int(tid)) * p.bits);
            uint wi = bit >> 5;
            uint sh = bit & 31u;
            uint q = wp[wi] >> sh;
            if (sh + uint(p.bits) > 32u && wi + 1u < uint(p.words)) q |= wp[wi + 1u] << (32u - sh);
            acc = fma(s_x[tid], s_lv[q & mask], acc);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (tid < 32u) s_red[tid] = acc;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint s = 16u; s > 0u; s >>= 1) {
        if (tid < s) s_red[tid] += s_red[tid + s];
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (tid == 0u) {
        y[ulong(m) * ulong(p.n) + ulong(row)] = s_red[0] * mtl_f16_bits_to_f32(tq2_scales[row]);
    }
}

kernel void mtl_affine_g64_gemm_f32(
    device const uint* weight [[buffer(0)]],
    device const ushort* scales_bf16 [[buffer(1)]],
    device const ushort* biases_bf16 [[buffer(2)]],
    device const float* x [[buffer(3)]],
    device float* y [[buffer(4)]],
    constant AffineG64Params& p [[buffer(5)]],
    uint2 gid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    int row = int(gid.x);
    int m = int(gid.y);
    if (row >= p.n || m >= p.b) return;
    threadgroup float s_red[64];
    int groups = p.k >> 6;
    device const float* xm = x + ulong(m) * ulong(p.k);
    device const uint* wr = weight + ulong(row) * ulong(p.row_words);
    device const ushort* scr = scales_bf16 + ulong(row) * ulong(groups);
    device const ushort* bir = biases_bf16 + ulong(row) * ulong(groups);
    uint mask = (1u << p.bits) - 1u;
    float acc = 0.0f;
    for (int g = 0; g < groups; ++g) {
        float s = as_type<float>(uint(scr[g]) << 16);
        float bi = as_type<float>(uint(bir[g]) << 16);
        int c = (g << 6) + int(tid);
        uint bit = uint(c * p.bits);
        uint wi = bit >> 5;
        uint sh = bit & 31u;
        uint q = wr[wi] >> sh;
        if (sh + uint(p.bits) > 32u && wi + 1u < uint(p.row_words)) q |= wr[wi + 1u] << (32u - sh);
        acc = fma(xm[c], fma(float(q & mask), s, bi), acc);
    }
    s_red[tid] = acc;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint s = 32u; s > 0u; s >>= 1) {
        if (tid < s) s_red[tid] += s_red[tid + s];
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (tid == 0u) y[ulong(m) * ulong(p.n) + ulong(row)] = s_red[0];
}
