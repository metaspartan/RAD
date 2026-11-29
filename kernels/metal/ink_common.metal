#include <metal_stdlib>
#include <metal_simdgroup_matrix>
using namespace metal;

struct q8_1_blk {
    float d;
    int s;
    char4 q[8];
};

inline float bf16_to_f32(ushort u) {
    return as_type<float>(uint(u) << 16);
}

inline float ue4m3_to_f32(uchar x) {
    if (x == 0 || x == 0x7F) return 0.0f;
    uint exp = (uint(x) >> 3) & 0xFu;
    uint man = uint(x) & 0x7u;
    if (exp == 0) return float(man) * 0.0009765625f;
    return as_type<float>(((exp + 119u) << 23) | (man << 20));
}

inline float fp4_nibble_f32(uint q) {
    uint n = q & 7u;
    uint e = n >> 1;
    uint m = n & 1u;
    int v = (e == 0u) ? int(m) : int((2u + m) << (e - 1u));
    return (q & 8u) ? -float(v) : float(v);
}

inline int fp4_nibble_i8(uint q) {
    uint n = q & 7u;
    uint e = n >> 1;
    uint m = n & 1u;
    int v = (e == 0u) ? int(m) : int((2u + m) << (e - 1u));
    return (q & 8u) ? -v : v;
}

inline ulong q4_soa_row_bytes(int nblk) {
    return ulong(nblk) * 16ul + ((ulong(nblk) * 2ul + 15ul) & ~15ul);
}

inline ulong q8_soa_row_bytes(int nblk) {
    return ulong(nblk) * 32ul + ((ulong(nblk) * 2ul + 15ul) & ~15ul);
}

inline float warp_sum8(float v) {
    v += simd_shuffle_down(v, 4);
    v += simd_shuffle_down(v, 2);
    v += simd_shuffle_down(v, 1);
    return v;
}

inline float warp_sum4(float v) {
    v += simd_shuffle_down(v, 2);
    v += simd_shuffle_down(v, 1);
    return v;
}

inline float dot_q4_soa_q8_1_blk(uint4 q4, float dw, thread const q8_1_blk& xb) {
    uchar4 b0 = as_type<uchar4>(q4.x);
    uchar4 b1 = as_type<uchar4>(q4.y);
    uchar4 b2 = as_type<uchar4>(q4.z);
    uchar4 b3 = as_type<uchar4>(q4.w);
    short4 a0 = short4(b0 & 0x0Fu) * short4(xb.q[0])
              + short4(b1 & 0x0Fu) * short4(xb.q[1])
              + short4(b2 & 0x0Fu) * short4(xb.q[2])
              + short4(b3 & 0x0Fu) * short4(xb.q[3]);
    short4 a1 = short4(b0 >> 4) * short4(xb.q[4])
              + short4(b1 >> 4) * short4(xb.q[5])
              + short4(b2 >> 4) * short4(xb.q[6])
              + short4(b3 >> 4) * short4(xb.q[7]);
    int sumi = int(a0.x) + int(a0.y) + int(a0.z) + int(a0.w)
             + int(a1.x) + int(a1.y) + int(a1.z) + int(a1.w);
    return dw * xb.d * float(sumi - 8 * xb.s);
}

inline float dot_q4_smx_blk(uint4 q4, float dw, const threadgroup short4* sx, float xd, int xs) {
    uchar4 b0 = as_type<uchar4>(q4.x);
    uchar4 b1 = as_type<uchar4>(q4.y);
    uchar4 b2 = as_type<uchar4>(q4.z);
    uchar4 b3 = as_type<uchar4>(q4.w);
    short4 a0 = short4(b0 & 0x0Fu) * sx[0]
              + short4(b1 & 0x0Fu) * sx[1]
              + short4(b2 & 0x0Fu) * sx[2]
              + short4(b3 & 0x0Fu) * sx[3];
    short4 a1 = short4(b0 >> 4) * sx[4]
              + short4(b1 >> 4) * sx[5]
              + short4(b2 >> 4) * sx[6]
              + short4(b3 >> 4) * sx[7];
    int sumi = int(a0.x) + int(a0.y) + int(a0.z) + int(a0.w)
             + int(a1.x) + int(a1.y) + int(a1.z) + int(a1.w) + xs;
    return (dw * xd) * float(sumi);
}

inline float dot_q8_soa_q8_1_blk(const device uchar* qp, float dw, thread const q8_1_blk& xb) {
    const device char4* qc = reinterpret_cast<const device char4*>(qp);
    int s = 0;
    for (int j = 0; j < 8; ++j) {
        short4 p = short4(qc[j]) * short4(xb.q[j]);
        s += int(p.x) + int(p.y) + int(p.z) + int(p.w);
    }
    return dw * xb.d * float(s);
}

inline float dot_q8_0_q8_1_blk(const device uchar* bp, q8_1_blk xb) {
    const device ushort* up = reinterpret_cast<const device ushort*>(bp);
    float dw = float(as_type<half>(up[0]));
    int s = 0;
    for (int j = 0; j < 8; ++j) {
        ushort u0 = up[1 + j * 2];
        ushort u1 = up[2 + j * 2];
        char2 c0 = as_type<char2>(u0);
        char2 c1 = as_type<char2>(u1);
        short4 p = short4(c0.x, c0.y, c1.x, c1.y) * short4(xb.q[j]);
        s += int(p.x) + int(p.y) + int(p.z) + int(p.w);
    }
    return dw * xb.d * float(s);
}

inline float dot_q8_0_f32_blk(const device uchar* bp, const device float* xb) {
    ushort dh_bits = ushort(bp[0]) | (ushort(bp[1]) << 8);
    float d = float(as_type<half>(dh_bits));
    const device float4* x4 = reinterpret_cast<const device float4*>(xb);
    float s = 0.0f;
    for (int j = 0; j < 8; ++j) {
        const device char* qj = reinterpret_cast<const device char*>(bp + 2 + j * 4);
        float4 xv = x4[j];
        s = fma(float(qj[0]), xv.x, s);
        s = fma(float(qj[1]), xv.y, s);
        s = fma(float(qj[2]), xv.z, s);
        s = fma(float(qj[3]), xv.w, s);
    }
    return d * s;
}

inline float dot_nvfp4_f32_blk(const device uchar* bp, const device float* xb) {
    const device float4* x4 = reinterpret_cast<const device float4*>(xb);
    float acc = 0.0f;
    for (int sb = 0; sb < 4; ++sb) {
        float d = ue4m3_to_f32(bp[sb]);
        const device uchar* q = bp + 4 + sb * 8;
        float4 x0 = x4[sb * 4 + 0];
        float4 x1 = x4[sb * 4 + 1];
        float4 x2 = x4[sb * 4 + 2];
        float4 x3 = x4[sb * 4 + 3];
        float s = 0.0f;
        s = fma(fp4_nibble_f32(q[0]), x0.x, s); s = fma(fp4_nibble_f32(q[0] >> 4), x2.x, s);
        s = fma(fp4_nibble_f32(q[1]), x0.y, s); s = fma(fp4_nibble_f32(q[1] >> 4), x2.y, s);
        s = fma(fp4_nibble_f32(q[2]), x0.z, s); s = fma(fp4_nibble_f32(q[2] >> 4), x2.z, s);
        s = fma(fp4_nibble_f32(q[3]), x0.w, s); s = fma(fp4_nibble_f32(q[3] >> 4), x2.w, s);
        s = fma(fp4_nibble_f32(q[4]), x1.x, s); s = fma(fp4_nibble_f32(q[4] >> 4), x3.x, s);
        s = fma(fp4_nibble_f32(q[5]), x1.y, s); s = fma(fp4_nibble_f32(q[5] >> 4), x3.y, s);
        s = fma(fp4_nibble_f32(q[6]), x1.z, s); s = fma(fp4_nibble_f32(q[6] >> 4), x3.z, s);
        s = fma(fp4_nibble_f32(q[7]), x1.w, s); s = fma(fp4_nibble_f32(q[7] >> 4), x3.w, s);
        acc = fma(d, s, acc);
    }
    return acc;
}

inline float dot_nvfp4_q8_1_blk(const device uchar* bp, const device q8_1_blk* xq2) {
    float acc = 0.0f;
    for (int sb = 0; sb < 4; ++sb) {
        float d = ue4m3_to_f32(bp[sb]);
        const device uchar* q = bp + 4 + sb * 8;
        q8_1_blk xb = xq2[sb >> 1];
        int qoff = (sb & 1) * 4;
        short4 w0(fp4_nibble_i8(q[0]), fp4_nibble_i8(q[1]), fp4_nibble_i8(q[2]), fp4_nibble_i8(q[3]));
        short4 w1(fp4_nibble_i8(q[4]), fp4_nibble_i8(q[5]), fp4_nibble_i8(q[6]), fp4_nibble_i8(q[7]));
        short4 w2(fp4_nibble_i8(q[0] >> 4), fp4_nibble_i8(q[1] >> 4), fp4_nibble_i8(q[2] >> 4), fp4_nibble_i8(q[3] >> 4));
        short4 w3(fp4_nibble_i8(q[4] >> 4), fp4_nibble_i8(q[5] >> 4), fp4_nibble_i8(q[6] >> 4), fp4_nibble_i8(q[7] >> 4));
        short4 p = w0 * short4(xb.q[qoff + 0]) + w1 * short4(xb.q[qoff + 1])
                 + w2 * short4(xb.q[qoff + 2]) + w3 * short4(xb.q[qoff + 3]);
        int sumi = int(p.x) + int(p.y) + int(p.z) + int(p.w);
        acc = fma(d * xb.d, float(sumi), acc);
    }
    return acc;
}

inline void store_q8_1_from_simd(float v, uint lane, device q8_1_blk* dst) {
    float amax = simd_max(fabs(v));
    float d = amax / 127.0f;
    float inv = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
    int qi = clamp(int(rint(v * inv)), -127, 127);
    int qsum = simd_sum(qi);
    int q1 = simd_shuffle_down(qi, 1);
    int q2 = simd_shuffle_down(qi, 2);
    int q3 = simd_shuffle_down(qi, 3);
    if (lane == 0) {
        dst->d = d;
        dst->s = qsum;
    }
    if ((lane & 3u) == 0u) {
        dst->q[lane >> 2] = char4(char(qi), char(q1), char(q2), char(q3));
    }
}

struct ConvQ4Params {
    ulong n_rows;
    int nblk;
};

kernel void mtl_q8_0_to_q4_0(
    const device uchar* src [[buffer(0)]],
    device uchar* dst [[buffer(1)]],
    constant ConvQ4Params& p [[buffer(2)]],
    uint gid [[thread_position_in_grid]]
) {
    ulong total = p.n_rows * ulong(p.nblk);
    if (ulong(gid) >= total) return;
    ulong row = ulong(gid) / ulong(p.nblk);
    int b = int(ulong(gid) % ulong(p.nblk));
    const device uchar* sp = src + ulong(gid) * 34ul;
    ushort dh_bits = ushort(sp[0]) | (ushort(sp[1]) << 8);
    float d_in = float(as_type<half>(dh_bits));
    const device char* qs = reinterpret_cast<const device char*>(sp + 2);
    float vals[32];
    float amax = 0.0f;
    for (int j = 0; j < 32; ++j) {
        float v = d_in * float(qs[j]);
        vals[j] = v;
        amax = fmax(amax, fabs(v));
    }
    float d_out = amax / 7.5f;
    float inv = (d_out > 0.0f) ? (1.0f / d_out) : 0.0f;
    ulong rbytes = q4_soa_row_bytes(p.nblk);
    device uchar* drow = dst + row * rbytes;
    reinterpret_cast<device half*>(drow + ulong(p.nblk) * 16ul)[b] = half(d_out);
    device uchar* qo = drow + ulong(b) * 16ul;
    for (int j = 0; j < 16; ++j) {
        int q0 = clamp(int(floor(vals[j] * inv + 8.5f)), 0, 15);
        int q1 = clamp(int(floor(vals[j + 16] * inv + 8.5f)), 0, 15);
        qo[j] = uchar(q0 | (q1 << 4));
    }
}

kernel void mtl_nvfp4_to_q4_0(
    const device uchar* src [[buffer(0)]],
    device uchar* dst [[buffer(1)]],
    constant ConvQ4Params& p [[buffer(2)]],
    uint gid [[thread_position_in_grid]]
) {
    ulong total = p.n_rows * ulong(p.nblk);
    if (ulong(gid) >= total) return;
    ulong row = ulong(gid) / ulong(p.nblk);
    int b_nv = int(ulong(gid) % ulong(p.nblk));
    int nblk_q4 = p.nblk * 2;
    ulong rbytes = q4_soa_row_bytes(nblk_q4);
    device uchar* drow = dst + row * rbytes;
    const device uchar* sp = src + ulong(gid) * 36ul;
    for (int half_idx = 0; half_idx < 2; ++half_idx) {
        float vals[32];
        float amax = 0.0f;
        for (int sb_l = 0; sb_l < 2; ++sb_l) {
            int sb = half_idx * 2 + sb_l;
            float d = ue4m3_to_f32(sp[sb]);
            const device uchar* q = sp + 4 + sb * 8;
            int base = sb_l * 16;
            for (int i = 0; i < 4; ++i) {
                float v0 = float(fp4_nibble_i8(q[i])) * d;
                float v1 = float(fp4_nibble_i8(q[i + 4])) * d;
                float v2 = float(fp4_nibble_i8(q[i] >> 4)) * d;
                float v3 = float(fp4_nibble_i8(q[i + 4] >> 4)) * d;
                vals[base + i] = v0;
                vals[base + 4 + i] = v1;
                vals[base + 8 + i] = v2;
                vals[base + 12 + i] = v3;
                amax = fmax(amax, fmax(fmax(fabs(v0), fabs(v1)), fmax(fabs(v2), fabs(v3))));
            }
        }
        float d_out = amax / 7.5f;
        float inv = (d_out > 0.0f) ? (1.0f / d_out) : 0.0f;
        int b_q4 = b_nv * 2 + half_idx;
        reinterpret_cast<device half*>(drow + ulong(nblk_q4) * 16ul)[b_q4] = half(d_out);
        device uchar* qo = drow + ulong(b_q4) * 16ul;
        for (int j = 0; j < 16; ++j) {
            int q0 = clamp(int(floor(vals[j] * inv + 8.5f)), 0, 15);
            int q1 = clamp(int(floor(vals[j + 16] * inv + 8.5f)), 0, 15);
            qo[j] = uchar(q0 | (q1 << 4));
        }
    }
}

kernel void mtl_bf16_to_q4_0(
    const device ushort* src [[buffer(0)]],
    device uchar* dst [[buffer(1)]],
    constant ConvQ4Params& p [[buffer(2)]],
    uint gid [[thread_position_in_grid]]
) {
    ulong total = p.n_rows * ulong(p.nblk);
    if (ulong(gid) >= total) return;
    ulong row = ulong(gid) / ulong(p.nblk);
    int b = int(ulong(gid) % ulong(p.nblk));
    const device ushort* sp = src + ulong(gid) * 32ul;
    float vals[32];
    float amax = 0.0f;
    for (int j = 0; j < 32; ++j) {
        float v = bf16_to_f32(sp[j]);
        vals[j] = v;
        amax = fmax(amax, fabs(v));
    }
    float d_out = amax / 7.5f;
    float inv = (d_out > 0.0f) ? (1.0f / d_out) : 0.0f;
    ulong rbytes = q4_soa_row_bytes(p.nblk);
    device uchar* drow = dst + row * rbytes;
    reinterpret_cast<device half*>(drow + ulong(p.nblk) * 16ul)[b] = half(d_out);
    device uchar* qo = drow + ulong(b) * 16ul;
    for (int j = 0; j < 16; ++j) {
        int q0 = clamp(int(floor(vals[j] * inv + 8.5f)), 0, 15);
        int q1 = clamp(int(floor(vals[j + 16] * inv + 8.5f)), 0, 15);
        qo[j] = uchar(q0 | (q1 << 4));
    }
}

kernel void mtl_bf16_to_q8_0(
    const device ushort* src [[buffer(0)]],
    device uchar* dst [[buffer(1)]],
    constant ConvQ4Params& p [[buffer(2)]],
    uint gid [[thread_position_in_grid]]
) {
    ulong total = p.n_rows * ulong(p.nblk);
    if (ulong(gid) >= total) return;
    const device ushort* sp = src + ulong(gid) * 32ul;
    device uchar* dp = dst + ulong(gid) * 34ul;
    float vals[32];
    float amax = 0.0f;
    for (int j = 0; j < 32; ++j) {
        float v = bf16_to_f32(sp[j]);
        vals[j] = v;
        amax = fmax(amax, fabs(v));
    }
    float d = amax / 127.0f;
    float inv = (d > 0.0f) ? (1.0f / d) : 0.0f;
    ushort dh = as_type<ushort>(half(d));
    dp[0] = uchar(dh & 0xFFu);
    dp[1] = uchar(dh >> 8);
    for (int j = 0; j < 32; ++j) {
        int q = clamp(int(rint(vals[j] * inv)), -127, 127);
        dp[2 + j] = uchar(char(q));
    }
}

kernel void mtl_bf16_to_q8_soa(
    const device ushort* src [[buffer(0)]],
    device uchar* dst [[buffer(1)]],
    constant ConvQ4Params& p [[buffer(2)]],
    uint gid [[thread_position_in_grid]]
) {
    ulong total = p.n_rows * ulong(p.nblk);
    if (ulong(gid) >= total) return;
    ulong row = ulong(gid) / ulong(p.nblk);
    int b = int(ulong(gid) % ulong(p.nblk));
    const device ushort* sp = src + ulong(gid) * 32ul;
    float vals[32];
    float amax = 0.0f;
    for (int j = 0; j < 32; ++j) {
        float v = bf16_to_f32(sp[j]);
        vals[j] = v;
        amax = fmax(amax, fabs(v));
    }
    float d = amax / 127.0f;
    float inv = (d > 0.0f) ? (1.0f / d) : 0.0f;
    ulong rbytes = q8_soa_row_bytes(p.nblk);
    device uchar* drow = dst + row * rbytes;
    reinterpret_cast<device half*>(drow + ulong(p.nblk) * 32ul)[b] = half(d);
    device uchar* qo = drow + ulong(b) * 32ul;
    for (int j = 0; j < 32; ++j) {
        int q = clamp(int(rint(vals[j] * inv)), -127, 127);
        qo[j] = uchar(char(q));
    }
}

struct Bf16F32Params { ulong n; };

kernel void mtl_bf16_to_f32(
    const device ushort* src [[buffer(0)]],
    device float* dst [[buffer(1)]],
    constant Bf16F32Params& p [[buffer(2)]],
    uint gid [[thread_position_in_grid]]
) {
    if (ulong(gid) < p.n) dst[gid] = bf16_to_f32(src[gid]);
}

struct QuantQ8Params { int k; int B; };

kernel void mtl_quantize_q8_1(
    const device float* x [[buffer(0)]],
    device q8_1_blk* y [[buffer(1)]],
    constant QuantQ8Params& p [[buffer(2)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    int nblk = p.k >> 5;
    int wid = int(tid >> 5);
    uint lane = tid & 31u;
    int b = int(tgid.x) * 4 + wid;
    int t = int(tgid.y);
    if (b >= nblk || t >= p.B) return;
    float v = x[ulong(t) * ulong(p.k) + ulong(b << 5) + ulong(lane)];
    store_q8_1_from_simd(v, lane, y + ulong(t) * ulong(nblk) + ulong(b));
}

kernel void mtl_quantize_q8_1_x3(
    const device float* x0 [[buffer(0)]],
    const device float* x1 [[buffer(1)]],
    const device float* x2 [[buffer(2)]],
    device q8_1_blk* y0 [[buffer(3)]],
    device q8_1_blk* y1 [[buffer(4)]],
    device q8_1_blk* y2 [[buffer(5)]],
    constant QuantQ8Params& p [[buffer(6)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    int nblk = p.k >> 5;
    int wid = int(tid >> 5);
    uint lane = tid & 31u;
    int b = int(tgid.x) * 4 + wid;
    int t = int(tgid.y);
    int which = int(tgid.z);
    if (b >= nblk || t >= p.B) return;
    const device float* xs = (which == 0) ? x0 : ((which == 1) ? x1 : x2);
    device q8_1_blk* ys = (which == 0) ? y0 : ((which == 1) ? y1 : y2);
    float v = xs[ulong(t) * ulong(p.k) + ulong(b << 5) + ulong(lane)];
    store_q8_1_from_simd(v, lane, ys + ulong(t) * ulong(nblk) + ulong(b));
}

struct EmbedParams { int n_embd; int has_norm; int B; };

kernel void mtl_embed_q8_0_norm_batch(
    const device uchar* tok_embd [[buffer(0)]],
    const device float* tok_norm [[buffer(1)]],
    const device int* d_toks [[buffer(2)]],
    device float* out [[buffer(3)]],
    constant EmbedParams& p [[buffer(4)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint tg_sz [[threads_per_threadgroup]]
) {
    int t = int(tgid);
    if (t >= p.B) return;
    int tok = d_toks[t];
    int nblk = p.n_embd >> 5;
    const device uchar* row = tok_embd + ulong(tok) * ulong(nblk) * 34ul;
    device float* dst = out + ulong(t) * ulong(p.n_embd);
    float ss = 0.0f;
    for (int idx = int(tid); idx < p.n_embd; idx += int(tg_sz)) {
        int b = idx >> 5;
        int j = idx & 31;
        const device uchar* bp = row + ulong(b) * 34ul;
        ushort dh_bits = ushort(bp[0]) | (ushort(bp[1]) << 8);
        float d = float(as_type<half>(dh_bits));
        float v = d * float(reinterpret_cast<const device char*>(bp + 2)[j]);
        dst[idx] = v;
        ss += v * v;
    }
    ss = simd_sum(ss);
    threadgroup float red[8];
    uint wid = tid >> 5;
    if ((tid & 31u) == 0u) red[wid] = ss;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    threadgroup float inv;
    if (tid == 0) {
        float tot = 0.0f;
        uint nw = tg_sz >> 5;
        for (uint i = 0; i < nw; ++i) tot += red[i];
        inv = rsqrt(tot / float(p.n_embd) + 1e-6f);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (int idx = int(tid); idx < p.n_embd; idx += int(tg_sz)) {
        dst[idx] = p.has_norm ? (dst[idx] * inv * tok_norm[idx]) : (dst[idx] * inv);
    }
}

struct RmsNormParams { int n; int B; int has_w; float eps; };

kernel void mtl_rmsnorm_batch(
    const device float* x [[buffer(0)]],
    const device float* w [[buffer(1)]],
    device float* y [[buffer(2)]],
    constant RmsNormParams& p [[buffer(3)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint tg_sz [[threads_per_threadgroup]]
) {
    int t = int(tgid);
    if (t >= p.B) return;
    const device float* xr = x + ulong(t) * ulong(p.n);
    device float* yr = y + ulong(t) * ulong(p.n);
    float ss = 0.0f;
    for (int j = int(tid); j < p.n; j += int(tg_sz)) {
        float v = xr[j];
        ss += v * v;
    }
    ss = simd_sum(ss);
    threadgroup float red[8];
    uint wid = tid >> 5;
    if ((tid & 31u) == 0u) red[wid] = ss;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    threadgroup float inv;
    if (tid == 0) {
        float tot = 0.0f;
        uint nw = tg_sz >> 5;
        for (uint i = 0; i < nw; ++i) tot += red[i];
        inv = rsqrt(tot / float(p.n) + p.eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (int j = int(tid); j < p.n; j += int(tg_sz)) {
        yr[j] = p.has_w ? (xr[j] * inv * w[j]) : (xr[j] * inv);
    }
}

struct MixBatchParams {
    int n_blocks;
    int max_B;
    int n_embd;
    int n_queries;
    int has_w0;
    int has_w1;
    int has_w2;
    float eps;
};

kernel void mtl_mix_batch(
    const device float* blocks [[buffer(0)]],
    const device float* cur [[buffer(1)]],
    const device float* query [[buffer(2)]],
    const device float* w0 [[buffer(3)]],
    const device float* w1 [[buffer(4)]],
    const device float* w2 [[buffer(5)]],
    device float* out [[buffer(6)]],
    constant MixBatchParams& p [[buffer(7)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint2 tg_sz_v [[threads_per_threadgroup]]
) {
    uint tg_sz = tg_sz_v.x;
    int q = int(tgid.x);
    int t = int(tgid.y);
    const device float* qv = query + ulong(q) * ulong(p.n_embd);
    const device float* cur_t = cur + ulong(t) * ulong(p.n_embd);
    device float* ov = out + (ulong(q) * ulong(p.max_B) + ulong(t)) * ulong(p.n_embd);
    int has_nw = (q == 0) ? p.has_w0 : ((q == 1) ? p.has_w1 : p.has_w2);
    const device float* nw = (q == 0) ? w0 : ((q == 1) ? w1 : w2);
    int n_states = p.n_blocks + 1;
    threadgroup float red_ss[8];
    threadgroup float red_dot[8];
    threadgroup float invs[16];
    threadgroup float scores[16];
    uint wid = tid >> 5;
    uint nw_tg = tg_sz >> 5;
    float inv_sqrt_d = rsqrt(float(p.n_embd));

    int n4 = p.n_embd >> 2;
    const device float4* qv4 = reinterpret_cast<const device float4*>(qv);
    const device float4* cur4 = reinterpret_cast<const device float4*>(cur_t);
    device float4* ov4 = reinterpret_cast<device float4*>(ov);
    int j0 = int(tid), j1 = j0 + int(tg_sz), j2 = j1 + int(tg_sz);
    float4 q0 = (j0 < n4) ? qv4[j0] : float4(0.0f);
    float4 q1 = (j1 < n4) ? qv4[j1] : float4(0.0f);
    float4 q2 = (j2 < n4) ? qv4[j2] : float4(0.0f);

    threadgroup float red_all_ss[16][8];
    threadgroup float red_all_dot[16][8];
    for (int s = 0; s < n_states; ++s) {
        const device float4* sv4 = (s < p.n_blocks)
            ? reinterpret_cast<const device float4*>(blocks + (ulong(s) * ulong(p.max_B) + ulong(t)) * ulong(p.n_embd))
            : cur4;
        float ss = 0.0f;
        float dt = 0.0f;
        if (j0 < n4) { float4 v = sv4[j0]; ss += dot(v, v); dt += dot(v, q0); }
        if (j1 < n4) { float4 v = sv4[j1]; ss += dot(v, v); dt += dot(v, q1); }
        if (j2 < n4) { float4 v = sv4[j2]; ss += dot(v, v); dt += dot(v, q2); }
        for (int j = j2 + int(tg_sz); j < n4; j += int(tg_sz)) {
            float4 v = sv4[j];
            ss += dot(v, v);
            dt += dot(v, qv4[j]);
        }
        ss = simd_sum(ss);
        dt = simd_sum(dt);
        if ((tid & 31u) == 0u) {
            red_all_ss[s][wid] = ss;
            red_all_dot[s][wid] = dt;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0) {
        float mx = -1e30f;
        for (int s = 0; s < n_states; ++s) {
            float tss = 0.0f, tdot = 0.0f;
            for (uint i = 0; i < nw_tg; ++i) { tss += red_all_ss[s][i]; tdot += red_all_dot[s][i]; }
            float inv = rsqrt(tss / float(p.n_embd) + 1e-6f);
            invs[s] = inv;
            float sc = tdot * inv * inv_sqrt_d;
            scores[s] = sc;
            mx = fmax(mx, sc);
        }
        float sum = 0.0f;
        for (int s = 0; s < n_states; ++s) {
            scores[s] = exp(scores[s] - mx);
            sum += scores[s];
        }
        float inv_sum = 1.0f / sum;
        for (int s = 0; s < n_states; ++s) scores[s] *= inv_sum * invs[s];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float sc_cur = scores[p.n_blocks];
    float4 a0 = (j0 < n4) ? (sc_cur * cur4[j0]) : float4(0.0f);
    float4 a1 = (j1 < n4) ? (sc_cur * cur4[j1]) : float4(0.0f);
    float4 a2 = (j2 < n4) ? (sc_cur * cur4[j2]) : float4(0.0f);
    for (int s = 0; s < p.n_blocks; ++s) {
        float scs = scores[s];
        const device float4* b4 = reinterpret_cast<const device float4*>(blocks + (ulong(s) * ulong(p.max_B) + ulong(t)) * ulong(p.n_embd));
        if (j0 < n4) a0 = fma(float4(scs), b4[j0], a0);
        if (j1 < n4) a1 = fma(float4(scs), b4[j1], a1);
        if (j2 < n4) a2 = fma(float4(scs), b4[j2], a2);
    }
    float out_ss = 0.0f;
    if (j0 < n4) out_ss += dot(a0, a0);
    if (j1 < n4) out_ss += dot(a1, a1);
    if (j2 < n4) out_ss += dot(a2, a2);
    for (int j = j2 + int(tg_sz); j < n4; j += int(tg_sz)) {
        float4 acc = sc_cur * cur4[j];
        for (int s = 0; s < p.n_blocks; ++s) {
            const device float4* b4 = reinterpret_cast<const device float4*>(blocks + (ulong(s) * ulong(p.max_B) + ulong(t)) * ulong(p.n_embd));
            acc = fma(float4(scores[s]), b4[j], acc);
        }
        ov4[j] = acc;
        out_ss += dot(acc, acc);
    }
    if (has_nw) {
        out_ss = simd_sum(out_ss);
        if ((tid & 31u) == 0u) red_ss[wid] = out_ss;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        threadgroup float inv_out;
        if (tid == 0) {
            float tot = 0.0f;
            for (uint i = 0; i < nw_tg; ++i) tot += red_ss[i];
            inv_out = rsqrt(tot / float(p.n_embd) + p.eps);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const device float4* nw4 = reinterpret_cast<const device float4*>(nw);
        float io = inv_out;
        if (j0 < n4) ov4[j0] = a0 * io * nw4[j0];
        if (j1 < n4) ov4[j1] = a1 * io * nw4[j1];
        if (j2 < n4) ov4[j2] = a2 * io * nw4[j2];
        for (int j = j2 + int(tg_sz); j < n4; j += int(tg_sz)) {
            ov4[j] = ov4[j] * io * nw4[j];
        }
    } else {
        if (j0 < n4) ov4[j0] = a0;
        if (j1 < n4) ov4[j1] = a1;
        if (j2 < n4) ov4[j2] = a2;
    }
}

struct LoopCtrlParams { int n_embd; int rank; int max_B; int B; int has_nw; float eps; };

kernel void mtl_loop_ctrl_down(
    const device float* cur [[buffer(0)]],
    const device float* msg [[buffer(1)]],
    const device float* w_down [[buffer(2)]],
    device float* h_out [[buffer(3)]],
    constant LoopCtrlParams& p [[buffer(4)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint2 tg_sz_v [[threads_per_threadgroup]]
) {
    uint tg_sz = tg_sz_v.x;
    int r = int(tgid.x);
    int t = int(tgid.y);
    if (r >= p.rank || t >= p.B) return;
    int n4 = p.n_embd >> 2;
    const device float4* cur4 = reinterpret_cast<const device float4*>(cur + ulong(t) * ulong(p.n_embd));
    const device float4* msg4 = reinterpret_cast<const device float4*>(msg + ulong(t) * ulong(p.n_embd));
    threadgroup float red_c[8];
    threadgroup float red_m[8];
    threadgroup float rc_s, rm_s;
    uint wid = tid >> 5;
    uint nw = tg_sz >> 5;
    float sc = 0.0f, sm = 0.0f;
    for (int j = int(tid); j < n4; j += int(tg_sz)) {
        float4 vc = cur4[j], vm = msg4[j];
        sc += dot(vc, vc);
        sm += dot(vm, vm);
    }
    sc = simd_sum(sc);
    sm = simd_sum(sm);
    if ((tid & 31u) == 0u) { red_c[wid] = sc; red_m[wid] = sm; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0) {
        float tc = 0.0f, tm = 0.0f;
        for (uint i = 0; i < nw; ++i) { tc += red_c[i]; tm += red_m[i]; }
        rc_s = rsqrt(tc / float(p.n_embd) + 1e-6f);
        rm_s = rsqrt(tm / float(p.n_embd) + 1e-6f);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const device float4* wr0 = reinterpret_cast<const device float4*>(w_down + ulong(r) * ulong(2 * p.n_embd));
    const device float4* wr1 = wr0 + n4;
    float rc = rc_s, rm = rm_s;
    float acc = 0.0f;
    for (int j = int(tid); j < n4; j += int(tg_sz)) {
        acc += dot(wr0[j], cur4[j]) * rc + dot(wr1[j], msg4[j]) * rm;
    }
    acc = simd_sum(acc);
    if ((tid & 31u) == 0u) red_c[wid] = acc;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0) {
        float tot = 0.0f;
        for (uint i = 0; i < nw; ++i) tot += red_c[i];
        h_out[ulong(t) * ulong(p.rank) + ulong(r)] = tot;
    }
}

kernel void mtl_loop_ctrl_up_fast(
    const device float* cur [[buffer(0)]],
    const device float* msg [[buffer(1)]],
    const device float* h [[buffer(2)]],
    const device float* w_gain [[buffer(3)]],
    const device float* w_forget [[buffer(4)]],
    device float* out [[buffer(5)]],
    constant LoopCtrlParams& p [[buffer(6)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    int i = int(tgid.x) * 128 + int(tid);
    int t = int(tgid.y);
    if (t >= p.B) return;
    threadgroup float hs[128];
    const device float* ht = h + ulong(t) * ulong(p.rank);
    if (int(tid) < p.rank) hs[tid] = ht[tid];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (i >= p.n_embd) return;
    const device float4* wg4 = reinterpret_cast<const device float4*>(w_gain + ulong(i) * ulong(p.rank));
    const device float4* wf4 = reinterpret_cast<const device float4*>(w_forget + ulong(i) * ulong(p.rank));
    int r4 = p.rank >> 2;
    float g = 0.0f, f = 0.0f;
    for (int r = 0; r < r4; ++r) {
        float4 hv(hs[r * 4 + 0], hs[r * 4 + 1], hs[r * 4 + 2], hs[r * 4 + 3]);
        g += dot(wg4[r], hv);
        f += dot(wf4[r], hv);
    }
    ulong off = ulong(t) * ulong(p.n_embd) + ulong(i);
    float c = cur[off];
    out[off] = c - tanh(f) * c + tanh(g) * msg[off];
}

kernel void mtl_loop_ctrl_down_3(
    const device float* cur0 [[buffer(0)]],
    const device float* cur1 [[buffer(1)]],
    const device float* cur2 [[buffer(2)]],
    const device float* msgs [[buffer(3)]],
    const device float* wd0 [[buffer(4)]],
    const device float* wd1 [[buffer(5)]],
    const device float* wd2 [[buffer(6)]],
    device float* h_out [[buffer(7)]],
    constant LoopCtrlParams& p [[buffer(8)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint3 tg_sz_v [[threads_per_threadgroup]]
) {
    uint tg_sz = tg_sz_v.x;
    int r = int(tgid.x);
    int t = int(tgid.y);
    int q = int(tgid.z);
    if (r >= p.rank || t >= p.B || q >= 3) return;
    const device float* cur = (q == 0) ? cur0 : ((q == 1) ? cur1 : cur2);
    const device float* msg = msgs + ulong(q) * ulong(p.max_B) * ulong(p.n_embd);
    const device float* wd = (q == 0) ? wd0 : ((q == 1) ? wd1 : wd2);
    int n4 = p.n_embd >> 2;
    const device float4* cur4 = reinterpret_cast<const device float4*>(cur + ulong(t) * ulong(p.n_embd));
    const device float4* msg4 = reinterpret_cast<const device float4*>(msg + ulong(t) * ulong(p.n_embd));
    threadgroup float red_c[8];
    threadgroup float red_m[8];
    threadgroup float rc_s, rm_s;
    uint wid = tid >> 5;
    uint nw = tg_sz >> 5;
    float sc = 0.0f, sm = 0.0f;
    for (int j = int(tid); j < n4; j += int(tg_sz)) {
        float4 vc = cur4[j], vm = msg4[j];
        sc += dot(vc, vc);
        sm += dot(vm, vm);
    }
    sc = simd_sum(sc);
    sm = simd_sum(sm);
    if ((tid & 31u) == 0u) { red_c[wid] = sc; red_m[wid] = sm; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0) {
        float tc = 0.0f, tm = 0.0f;
        for (uint i = 0; i < nw; ++i) { tc += red_c[i]; tm += red_m[i]; }
        rc_s = rsqrt(tc / float(p.n_embd) + 1e-6f);
        rm_s = rsqrt(tm / float(p.n_embd) + 1e-6f);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const device float4* wr0 = reinterpret_cast<const device float4*>(wd + ulong(r) * ulong(2 * p.n_embd));
    const device float4* wr1 = wr0 + n4;
    float rc = rc_s, rm = rm_s;
    float acc = 0.0f;
    for (int j = int(tid); j < n4; j += int(tg_sz)) {
        acc += dot(wr0[j], cur4[j]) * rc + dot(wr1[j], msg4[j]) * rm;
    }
    acc = simd_sum(acc);
    if ((tid & 31u) == 0u) red_c[wid] = acc;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0) {
        float tot = 0.0f;
        for (uint i = 0; i < nw; ++i) tot += red_c[i];
        h_out[(ulong(q) * ulong(p.B) + ulong(t)) * ulong(p.rank) + ulong(r)] = tot;
    }
}

kernel void mtl_loop_ctrl_down_batch(
    const device float* cur [[buffer(0)]],
    const device float* msg [[buffer(1)]],
    const device float* w_down [[buffer(2)]],
    device float* h_out [[buffer(3)]],
    constant LoopCtrlParams& p [[buffer(4)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    int t0 = int(tgid) * 4;
    if (t0 >= p.B) return;
    int nt = min(4, p.B - t0);
    int n4 = p.n_embd >> 2;
    threadgroup float red_c[8];
    threadgroup float red_m[8];
    threadgroup float rc_arr[4];
    threadgroup float rm_arr[4];
    uint wid = tid >> 5;
    uint lane = tid & 31u;
    for (int k = 0; k < nt; ++k) {
        const device float4* c4 = reinterpret_cast<const device float4*>(cur + ulong(t0 + k) * ulong(p.n_embd));
        const device float4* m4 = reinterpret_cast<const device float4*>(msg + ulong(t0 + k) * ulong(p.n_embd));
        float sc = 0.0f, sm = 0.0f;
        for (int j = int(tid); j < n4; j += 256) {
            float4 vc = c4[j], vm = m4[j];
            sc += dot(vc, vc);
            sm += dot(vm, vm);
        }
        sc = simd_sum(sc);
        sm = simd_sum(sm);
        if (lane == 0u) { red_c[wid] = sc; red_m[wid] = sm; }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid == 0u) {
            float tc = 0.0f, tm = 0.0f;
            for (int i = 0; i < 8; ++i) { tc += red_c[i]; tm += red_m[i]; }
            rc_arr[k] = rsqrt(tc / float(p.n_embd) + 1e-6f);
            rm_arr[k] = rsqrt(tm / float(p.n_embd) + 1e-6f);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    const device float4* c0 = reinterpret_cast<const device float4*>(cur + ulong(t0 + 0) * ulong(p.n_embd));
    const device float4* c1 = reinterpret_cast<const device float4*>(cur + ulong(t0 + min(1, nt - 1)) * ulong(p.n_embd));
    const device float4* c2 = reinterpret_cast<const device float4*>(cur + ulong(t0 + min(2, nt - 1)) * ulong(p.n_embd));
    const device float4* c3 = reinterpret_cast<const device float4*>(cur + ulong(t0 + min(3, nt - 1)) * ulong(p.n_embd));
    const device float4* m0 = reinterpret_cast<const device float4*>(msg + ulong(t0 + 0) * ulong(p.n_embd));
    const device float4* m1 = reinterpret_cast<const device float4*>(msg + ulong(t0 + min(1, nt - 1)) * ulong(p.n_embd));
    const device float4* m2 = reinterpret_cast<const device float4*>(msg + ulong(t0 + min(2, nt - 1)) * ulong(p.n_embd));
    const device float4* m3 = reinterpret_cast<const device float4*>(msg + ulong(t0 + min(3, nt - 1)) * ulong(p.n_embd));
    float rc0 = rc_arr[0], rc1 = rc_arr[min(1, nt - 1)], rc2 = rc_arr[min(2, nt - 1)], rc3 = rc_arr[min(3, nt - 1)];
    float rm0 = rm_arr[0], rm1 = rm_arr[min(1, nt - 1)], rm2 = rm_arr[min(2, nt - 1)], rm3 = rm_arr[min(3, nt - 1)];
    for (int r = int(wid); r < p.rank; r += 8) {
        const device float4* wr0 = reinterpret_cast<const device float4*>(w_down + ulong(r) * ulong(2 * p.n_embd));
        const device float4* wr1 = wr0 + n4;
        float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
        float b0 = 0.0f, b1 = 0.0f, b2 = 0.0f, b3 = 0.0f;
        for (int j = int(lane); j < n4; j += 32) {
            float4 w0 = wr0[j], w1 = wr1[j];
            a0 += dot(w0, c0[j]); b0 += dot(w1, m0[j]);
            if (nt > 1) { a1 += dot(w0, c1[j]); b1 += dot(w1, m1[j]); }
            if (nt > 2) { a2 += dot(w0, c2[j]); b2 += dot(w1, m2[j]); }
            if (nt > 3) { a3 += dot(w0, c3[j]); b3 += dot(w1, m3[j]); }
        }
        float v0 = simd_sum(a0 * rc0 + b0 * rm0);
        if (lane == 0u) h_out[ulong(t0 + 0) * ulong(p.rank) + ulong(r)] = v0;
        if (nt > 1) { float v1 = simd_sum(a1 * rc1 + b1 * rm1); if (lane == 0u) h_out[ulong(t0 + 1) * ulong(p.rank) + ulong(r)] = v1; }
        if (nt > 2) { float v2 = simd_sum(a2 * rc2 + b2 * rm2); if (lane == 0u) h_out[ulong(t0 + 2) * ulong(p.rank) + ulong(r)] = v2; }
        if (nt > 3) { float v3 = simd_sum(a3 * rc3 + b3 * rm3); if (lane == 0u) h_out[ulong(t0 + 3) * ulong(p.rank) + ulong(r)] = v3; }
    }
}

kernel void mtl_loop_ctrl_down_3_batch(
    const device float* cur0 [[buffer(0)]],
    const device float* cur1 [[buffer(1)]],
    const device float* cur2 [[buffer(2)]],
    const device float* msgs [[buffer(3)]],
    const device float* wd0 [[buffer(4)]],
    const device float* wd1 [[buffer(5)]],
    const device float* wd2 [[buffer(6)]],
    device float* h_out [[buffer(7)]],
    constant LoopCtrlParams& p [[buffer(8)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    int t0 = int(tgid.x) * 4;
    int q = int(tgid.y);
    if (t0 >= p.B || q >= 3) return;
    int nt = min(4, p.B - t0);
    const device float* cur = (q == 0) ? cur0 : ((q == 1) ? cur1 : cur2);
    const device float* msg = msgs + ulong(q) * ulong(p.max_B) * ulong(p.n_embd);
    const device float* wd = (q == 0) ? wd0 : ((q == 1) ? wd1 : wd2);
    int n4 = p.n_embd >> 2;
    threadgroup float red_c[8];
    threadgroup float red_m[8];
    threadgroup float rc_arr[4];
    threadgroup float rm_arr[4];
    uint wid = tid >> 5;
    uint lane = tid & 31u;
    for (int k = 0; k < nt; ++k) {
        const device float4* c4 = reinterpret_cast<const device float4*>(cur + ulong(t0 + k) * ulong(p.n_embd));
        const device float4* m4 = reinterpret_cast<const device float4*>(msg + ulong(t0 + k) * ulong(p.n_embd));
        float sc = 0.0f, sm = 0.0f;
        for (int j = int(tid); j < n4; j += 256) {
            float4 vc = c4[j], vm = m4[j];
            sc += dot(vc, vc);
            sm += dot(vm, vm);
        }
        sc = simd_sum(sc);
        sm = simd_sum(sm);
        if (lane == 0u) { red_c[wid] = sc; red_m[wid] = sm; }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid == 0u) {
            float tc = 0.0f, tm = 0.0f;
            for (int i = 0; i < 8; ++i) { tc += red_c[i]; tm += red_m[i]; }
            rc_arr[k] = rsqrt(tc / float(p.n_embd) + 1e-6f);
            rm_arr[k] = rsqrt(tm / float(p.n_embd) + 1e-6f);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    const device float4* c0 = reinterpret_cast<const device float4*>(cur + ulong(t0 + 0) * ulong(p.n_embd));
    const device float4* c1 = reinterpret_cast<const device float4*>(cur + ulong(t0 + min(1, nt - 1)) * ulong(p.n_embd));
    const device float4* c2 = reinterpret_cast<const device float4*>(cur + ulong(t0 + min(2, nt - 1)) * ulong(p.n_embd));
    const device float4* c3 = reinterpret_cast<const device float4*>(cur + ulong(t0 + min(3, nt - 1)) * ulong(p.n_embd));
    const device float4* m0 = reinterpret_cast<const device float4*>(msg + ulong(t0 + 0) * ulong(p.n_embd));
    const device float4* m1 = reinterpret_cast<const device float4*>(msg + ulong(t0 + min(1, nt - 1)) * ulong(p.n_embd));
    const device float4* m2 = reinterpret_cast<const device float4*>(msg + ulong(t0 + min(2, nt - 1)) * ulong(p.n_embd));
    const device float4* m3 = reinterpret_cast<const device float4*>(msg + ulong(t0 + min(3, nt - 1)) * ulong(p.n_embd));
    float rc0 = rc_arr[0], rc1 = rc_arr[min(1, nt - 1)], rc2 = rc_arr[min(2, nt - 1)], rc3 = rc_arr[min(3, nt - 1)];
    float rm0 = rm_arr[0], rm1 = rm_arr[min(1, nt - 1)], rm2 = rm_arr[min(2, nt - 1)], rm3 = rm_arr[min(3, nt - 1)];
    ulong qbase = ulong(q) * ulong(p.B);
    for (int r = int(wid); r < p.rank; r += 8) {
        const device float4* wr0 = reinterpret_cast<const device float4*>(wd + ulong(r) * ulong(2 * p.n_embd));
        const device float4* wr1 = wr0 + n4;
        float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
        float b0 = 0.0f, b1 = 0.0f, b2 = 0.0f, b3 = 0.0f;
        for (int j = int(lane); j < n4; j += 32) {
            float4 w0 = wr0[j], w1 = wr1[j];
            a0 += dot(w0, c0[j]); b0 += dot(w1, m0[j]);
            if (nt > 1) { a1 += dot(w0, c1[j]); b1 += dot(w1, m1[j]); }
            if (nt > 2) { a2 += dot(w0, c2[j]); b2 += dot(w1, m2[j]); }
            if (nt > 3) { a3 += dot(w0, c3[j]); b3 += dot(w1, m3[j]); }
        }
        float v0 = simd_sum(a0 * rc0 + b0 * rm0);
        if (lane == 0u) h_out[(qbase + ulong(t0 + 0)) * ulong(p.rank) + ulong(r)] = v0;
        if (nt > 1) { float v1 = simd_sum(a1 * rc1 + b1 * rm1); if (lane == 0u) h_out[(qbase + ulong(t0 + 1)) * ulong(p.rank) + ulong(r)] = v1; }
        if (nt > 2) { float v2 = simd_sum(a2 * rc2 + b2 * rm2); if (lane == 0u) h_out[(qbase + ulong(t0 + 2)) * ulong(p.rank) + ulong(r)] = v2; }
        if (nt > 3) { float v3 = simd_sum(a3 * rc3 + b3 * rm3); if (lane == 0u) h_out[(qbase + ulong(t0 + 3)) * ulong(p.rank) + ulong(r)] = v3; }
    }
}

kernel void mtl_loop_ctrl_up_fast_b4(
    const device float* cur [[buffer(0)]],
    const device float* msg [[buffer(1)]],
    const device float* h [[buffer(2)]],
    const device float* w_gain [[buffer(3)]],
    const device float* w_forget [[buffer(4)]],
    device float* out [[buffer(5)]],
    constant LoopCtrlParams& p [[buffer(6)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    int i = int(tgid.x) * 128 + int(tid);
    int t0 = int(tgid.y) * 4;
    if (t0 >= p.B) return;
    int nt = min(4, p.B - t0);
    threadgroup float hs[4][128];
    if (int(tid) < p.rank) {
        for (int k = 0; k < nt; ++k) hs[k][tid] = h[ulong(t0 + k) * ulong(p.rank) + ulong(tid)];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (i >= p.n_embd) return;
    const device float4* wg4 = reinterpret_cast<const device float4*>(w_gain + ulong(i) * ulong(p.rank));
    const device float4* wf4 = reinterpret_cast<const device float4*>(w_forget + ulong(i) * ulong(p.rank));
    int r4 = p.rank >> 2;
    float g0 = 0, f0 = 0, g1 = 0, f1 = 0, g2 = 0, f2 = 0, g3 = 0, f3 = 0;
    for (int r = 0; r < r4; ++r) {
        float4 wg = wg4[r], wf = wf4[r];
        float4 hv0(hs[0][r*4], hs[0][r*4+1], hs[0][r*4+2], hs[0][r*4+3]);
        g0 += dot(wg, hv0); f0 += dot(wf, hv0);
        if (nt > 1) { float4 hv1(hs[1][r*4], hs[1][r*4+1], hs[1][r*4+2], hs[1][r*4+3]); g1 += dot(wg, hv1); f1 += dot(wf, hv1); }
        if (nt > 2) { float4 hv2(hs[2][r*4], hs[2][r*4+1], hs[2][r*4+2], hs[2][r*4+3]); g2 += dot(wg, hv2); f2 += dot(wf, hv2); }
        if (nt > 3) { float4 hv3(hs[3][r*4], hs[3][r*4+1], hs[3][r*4+2], hs[3][r*4+3]); g3 += dot(wg, hv3); f3 += dot(wf, hv3); }
    }
    { ulong off = ulong(t0 + 0) * ulong(p.n_embd) + ulong(i); float c = cur[off]; out[off] = c - tanh(f0) * c + tanh(g0) * msg[off]; }
    if (nt > 1) { ulong off = ulong(t0 + 1) * ulong(p.n_embd) + ulong(i); float c = cur[off]; out[off] = c - tanh(f1) * c + tanh(g1) * msg[off]; }
    if (nt > 2) { ulong off = ulong(t0 + 2) * ulong(p.n_embd) + ulong(i); float c = cur[off]; out[off] = c - tanh(f2) * c + tanh(g2) * msg[off]; }
    if (nt > 3) { ulong off = ulong(t0 + 3) * ulong(p.n_embd) + ulong(i); float c = cur[off]; out[off] = c - tanh(f3) * c + tanh(g3) * msg[off]; }
}

kernel void mtl_loop_ctrl_up_3_b4(
    const device float* cur0 [[buffer(0)]],
    const device float* cur1 [[buffer(1)]],
    const device float* cur2 [[buffer(2)]],
    const device float* msgs [[buffer(3)]],
    const device float* h [[buffer(4)]],
    const device float* wg0 [[buffer(5)]],
    const device float* wg1 [[buffer(6)]],
    const device float* wg2 [[buffer(7)]],
    const device float* wf0 [[buffer(8)]],
    const device float* wf1 [[buffer(9)]],
    const device float* wf2 [[buffer(10)]],
    device float* out0 [[buffer(11)]],
    device float* out1 [[buffer(12)]],
    device float* out2 [[buffer(13)]],
    constant LoopCtrlParams& p [[buffer(14)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    int i = int(tgid.x) * 128 + int(tid);
    int t0 = int(tgid.y) * 4;
    int q = int(tgid.z);
    if (t0 >= p.B || q >= 3) return;
    int nt = min(4, p.B - t0);
    threadgroup float hs[4][128];
    if (int(tid) < p.rank) {
        ulong qb = ulong(q) * ulong(p.B);
        for (int k = 0; k < nt; ++k) hs[k][tid] = h[(qb + ulong(t0 + k)) * ulong(p.rank) + ulong(tid)];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (i >= p.n_embd) return;
    const device float* cur = (q == 0) ? cur0 : ((q == 1) ? cur1 : cur2);
    const device float* msg = msgs + ulong(q) * ulong(p.max_B) * ulong(p.n_embd);
    const device float* wg_p = (q == 0) ? wg0 : ((q == 1) ? wg1 : wg2);
    const device float* wf_p = (q == 0) ? wf0 : ((q == 1) ? wf1 : wf2);
    device float* out = (q == 0) ? out0 : ((q == 1) ? out1 : out2);
    const device float4* wg4 = reinterpret_cast<const device float4*>(wg_p + ulong(i) * ulong(p.rank));
    const device float4* wf4 = reinterpret_cast<const device float4*>(wf_p + ulong(i) * ulong(p.rank));
    int r4 = p.rank >> 2;
    float g0 = 0, f0 = 0, g1 = 0, f1 = 0, g2 = 0, f2 = 0, g3 = 0, f3 = 0;
    for (int r = 0; r < r4; ++r) {
        float4 wg = wg4[r], wf = wf4[r];
        float4 hv0(hs[0][r*4], hs[0][r*4+1], hs[0][r*4+2], hs[0][r*4+3]);
        g0 += dot(wg, hv0); f0 += dot(wf, hv0);
        if (nt > 1) { float4 hv1(hs[1][r*4], hs[1][r*4+1], hs[1][r*4+2], hs[1][r*4+3]); g1 += dot(wg, hv1); f1 += dot(wf, hv1); }
        if (nt > 2) { float4 hv2(hs[2][r*4], hs[2][r*4+1], hs[2][r*4+2], hs[2][r*4+3]); g2 += dot(wg, hv2); f2 += dot(wf, hv2); }
        if (nt > 3) { float4 hv3(hs[3][r*4], hs[3][r*4+1], hs[3][r*4+2], hs[3][r*4+3]); g3 += dot(wg, hv3); f3 += dot(wf, hv3); }
    }
    { ulong off = ulong(t0 + 0) * ulong(p.n_embd) + ulong(i); float c = cur[off]; out[off] = c - tanh(f0) * c + tanh(g0) * msg[off]; }
    if (nt > 1) { ulong off = ulong(t0 + 1) * ulong(p.n_embd) + ulong(i); float c = cur[off]; out[off] = c - tanh(f1) * c + tanh(g1) * msg[off]; }
    if (nt > 2) { ulong off = ulong(t0 + 2) * ulong(p.n_embd) + ulong(i); float c = cur[off]; out[off] = c - tanh(f2) * c + tanh(g2) * msg[off]; }
    if (nt > 3) { ulong off = ulong(t0 + 3) * ulong(p.n_embd) + ulong(i); float c = cur[off]; out[off] = c - tanh(f3) * c + tanh(g3) * msg[off]; }
}

kernel void mtl_loop_ctrl_up_3(
    const device float* cur0 [[buffer(0)]],
    const device float* cur1 [[buffer(1)]],
    const device float* cur2 [[buffer(2)]],
    const device float* msgs [[buffer(3)]],
    const device float* h [[buffer(4)]],
    const device float* wg0 [[buffer(5)]],
    const device float* wg1 [[buffer(6)]],
    const device float* wg2 [[buffer(7)]],
    const device float* wf0 [[buffer(8)]],
    const device float* wf1 [[buffer(9)]],
    const device float* wf2 [[buffer(10)]],
    device float* out0 [[buffer(11)]],
    device float* out1 [[buffer(12)]],
    device float* out2 [[buffer(13)]],
    constant LoopCtrlParams& p [[buffer(14)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    int i = int(tgid.x) * 128 + int(tid);
    int t = int(tgid.y);
    int q = int(tgid.z);
    if (t >= p.B || q >= 3) return;
    threadgroup float hs[128];
    const device float* ht = h + (ulong(q) * ulong(p.B) + ulong(t)) * ulong(p.rank);
    if (int(tid) < p.rank) hs[tid] = ht[tid];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (i >= p.n_embd) return;
    const device float* cur = (q == 0) ? cur0 : ((q == 1) ? cur1 : cur2);
    const device float* msg = msgs + ulong(q) * ulong(p.max_B) * ulong(p.n_embd);
    const device float* wg = (q == 0) ? wg0 : ((q == 1) ? wg1 : wg2);
    const device float* wf = (q == 0) ? wf0 : ((q == 1) ? wf1 : wf2);
    device float* out = (q == 0) ? out0 : ((q == 1) ? out1 : out2);
    const device float4* wg4 = reinterpret_cast<const device float4*>(wg + ulong(i) * ulong(p.rank));
    const device float4* wf4 = reinterpret_cast<const device float4*>(wf + ulong(i) * ulong(p.rank));
    int r4 = p.rank >> 2;
    float g = 0.0f, f = 0.0f;
    for (int r = 0; r < r4; ++r) {
        float4 hv(hs[r * 4 + 0], hs[r * 4 + 1], hs[r * 4 + 2], hs[r * 4 + 3]);
        g += dot(wg4[r], hv);
        f += dot(wf4[r], hv);
    }
    ulong off = ulong(t) * ulong(p.n_embd) + ulong(i);
    float c = cur[off];
    out[off] = c - tanh(f) * c + tanh(g) * msg[off];
}

kernel void mtl_rmsnorm_batch_3(
    device float* x0 [[buffer(0)]],
    device float* x1 [[buffer(1)]],
    device float* x2 [[buffer(2)]],
    const device float* w0 [[buffer(3)]],
    const device float* w1 [[buffer(4)]],
    const device float* w2 [[buffer(5)]],
    constant RmsNormParams& p [[buffer(6)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint2 tg_sz_v [[threads_per_threadgroup]]
) {
    uint tg_sz = tg_sz_v.x;
    int t = int(tgid.x);
    int q = int(tgid.y);
    if (t >= p.B || q >= 3) return;
    device float* xr = ((q == 0) ? x0 : ((q == 1) ? x1 : x2)) + ulong(t) * ulong(p.n);
    const device float* wr = (q == 0) ? w0 : ((q == 1) ? w1 : w2);
    int n4 = p.n >> 2;
    device float4* x4 = reinterpret_cast<device float4*>(xr);
    const device float4* w4 = reinterpret_cast<const device float4*>(wr);
    float ss = 0.0f;
    for (int j = int(tid); j < n4; j += int(tg_sz)) {
        float4 v = x4[j];
        ss += dot(v, v);
    }
    ss = simd_sum(ss);
    threadgroup float red[8];
    uint wid = tid >> 5;
    if ((tid & 31u) == 0u) red[wid] = ss;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    threadgroup float inv;
    if (tid == 0) {
        float tot = 0.0f;
        uint nw = tg_sz >> 5;
        for (uint i = 0; i < nw; ++i) tot += red[i];
        inv = rsqrt(tot / float(p.n) + p.eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float iv = inv;
    for (int j = int(tid); j < n4; j += int(tg_sz)) {
        x4[j] = x4[j] * iv * w4[j];
    }
}

struct ShortConvParams { int n_channels; int n_heads_dyn; int has_dyn; };

kernel void mtl_shortconv(
    const device float* cur [[buffer(0)]],
    const device float* weight [[buffer(1)]],
    const device float* dynamic [[buffer(2)]],
    device float* hist [[buffer(3)]],
    device float* out [[buffer(4)]],
    constant ShortConvParams& p [[buffer(5)]],
    uint gid [[thread_position_in_grid]]
) {
    int c = int(gid);
    if (c >= p.n_channels) return;
    device float* hc = hist + ulong(c) * 3ul;
    float h0 = hc[0], h1 = hc[1], h2 = hc[2];
    float x = cur[c];
    const device float* wc = weight + ulong(c) * 4ul;
    float acc = wc[0] * h0 + wc[1] * h1 + wc[2] * h2 + wc[3] * x;
    float scale;
    if (p.has_dyn) {
        int head_dim = p.n_channels / p.n_heads_dyn;
        int head = c / head_dim;
        const device float* dc = dynamic + ulong(head) * 4ul;
        acc += dc[0] * x + dc[1] * h2 + dc[2] * h1 + dc[3] * h0;
        scale = rsqrt(9.0f);
    } else {
        scale = rsqrt(5.0f);
    }
    hc[0] = h1; hc[1] = h2; hc[2] = x;
    out[c] = (x + acc) * scale;
}

struct ShortConvResBatchParams {
    int n_embd;
    int B;
    int has_snap;
    int has_block_dst;
    int clear_raw;
};

kernel void mtl_shortconv_res_batch_snap(
    device float* raw [[buffer(0)]],
    const device float* conv_w [[buffer(1)]],
    device float* hist [[buffer(2)]],
    device float* snap [[buffer(3)]],
    const device float* add_src [[buffer(4)]],
    device float* block_dst [[buffer(5)]],
    device float* out [[buffer(6)]],
    constant ShortConvResBatchParams& p [[buffer(7)]],
    uint gid [[thread_position_in_grid]]
) {
    int c = int(gid);
    if (c >= p.n_embd) return;
    device float* hc = hist + ulong(c) * 3ul;
    float h0 = hc[0], h1 = hc[1], h2 = hc[2];
    const device float* wc = conv_w + ulong(c) * 4ul;
    float w0 = wc[0], w1 = wc[1], w2 = wc[2], w3 = wc[3];
    float sc = rsqrt(5.0f);
    ulong e_stride = ulong(p.n_embd) * 3ul;
    for (int t = 0; t < p.B; ++t) {
        ulong off = ulong(t) * ulong(p.n_embd) + ulong(c);
        float x = raw[off];
        if (p.clear_raw) raw[off] = 0.0f;
        float acc = w0 * h0 + w1 * h1 + w2 * h2 + w3 * x;
        float co = (x + acc) * sc;
        h0 = h1; h1 = h2; h2 = x;
        if (p.has_snap) {
            device float* sc_dst = snap + ulong(t) * e_stride + ulong(c) * 3ul;
            sc_dst[0] = h0; sc_dst[1] = h1; sc_dst[2] = h2;
        }
        if (p.has_block_dst) {
            block_dst[off] = add_src[off];
            out[off] = co;
        } else {
            out[off] = add_src[off] + co;
        }
    }
    hc[0] = h0; hc[1] = h1; hc[2] = h2;
}

kernel void mtl_shortconv_res_par(
    const device float* raw [[buffer(0)]],
    const device float* conv_w [[buffer(1)]],
    const device float* hist [[buffer(2)]],
    device float* snap [[buffer(3)]],
    const device float* add_src [[buffer(4)]],
    device float* block_dst [[buffer(5)]],
    device float* out [[buffer(6)]],
    constant ShortConvResBatchParams& p [[buffer(7)]],
    uint2 gid [[thread_position_in_grid]]
) {
    int c = int(gid.x);
    int t = int(gid.y);
    if (c >= p.n_embd || t >= p.B) return;
    const device float* hc = hist + ulong(c) * 3ul;
    const device float* wc = conv_w + ulong(c) * 4ul;
    ulong e = ulong(p.n_embd);
    ulong off = ulong(t) * e + ulong(c);
    float x = raw[off];
    float h2 = (t >= 1) ? raw[ulong(t - 1) * e + ulong(c)] : hc[2];
    float h1 = (t >= 2) ? raw[ulong(t - 2) * e + ulong(c)] : hc[t + 1];
    float h0 = (t >= 3) ? raw[ulong(t - 3) * e + ulong(c)] : hc[t];
    float co = (x + wc[0] * h0 + wc[1] * h1 + wc[2] * h2 + wc[3] * x) * rsqrt(5.0f);
    if (p.has_snap) {
        device float* sc_dst = snap + ulong(t) * (e * 3ul) + ulong(c) * 3ul;
        sc_dst[0] = h1; sc_dst[1] = h2; sc_dst[2] = x;
    }
    if (p.has_block_dst) {
        block_dst[off] = add_src[off];
        out[off] = co;
    } else {
        out[off] = add_src[off] + co;
    }
}

kernel void mtl_shortconv_hist_update(
    const device float* raw [[buffer(0)]],
    device float* hist [[buffer(1)]],
    constant ShortConvResBatchParams& p [[buffer(2)]],
    uint gid [[thread_position_in_grid]]
) {
    int c = int(gid);
    if (c >= p.n_embd) return;
    device float* hc = hist + ulong(c) * 3ul;
    ulong e = ulong(p.n_embd);
    int B = p.B;
    float n0 = (B >= 3) ? raw[ulong(B - 3) * e + ulong(c)] : hc[B];
    float n1 = (B >= 2) ? raw[ulong(B - 2) * e + ulong(c)] : hc[B + 1];
    float n2 = (B >= 1) ? raw[ulong(B - 1) * e + ulong(c)] : hc[2];
    hc[0] = n0; hc[1] = n1; hc[2] = n2;
}

struct ShortConvResMultiParams {
    int n_embd;
    int n_users;
    int K;
    int has_snap;
    int has_block_dst;
    int clear_raw;
};

kernel void mtl_shortconv_res_multi_snap(
    device float* raw [[buffer(0)]],
    const device float* conv_w [[buffer(1)]],
    device float* hist_pool [[buffer(2)]],
    device float* snap_pool [[buffer(3)]],
    const device float* add_src [[buffer(4)]],
    device float* block_dst [[buffer(5)]],
    device float* out [[buffer(6)]],
    const device int* d_seq_ids [[buffer(7)]],
    constant ShortConvResMultiParams& p [[buffer(8)]],
    uint2 gid [[thread_position_in_grid]]
) {
    int c = int(gid.x);
    int u = int(gid.y);
    if (c >= p.n_embd || u >= p.n_users) return;
    int seq = d_seq_ids[u * p.K];
    ulong e3 = ulong(p.n_embd) * 3ul;
    device float* hc = hist_pool + ulong(seq) * e3 + ulong(c) * 3ul;
    float h0 = hc[0], h1 = hc[1], h2 = hc[2];
    const device float* wc = conv_w + ulong(c) * 4ul;
    float w0 = wc[0], w1 = wc[1], w2 = wc[2], w3 = wc[3];
    float sc = rsqrt(5.0f);
    for (int k = 0; k < p.K; ++k) {
        int t = u * p.K + k;
        ulong off = ulong(t) * ulong(p.n_embd) + ulong(c);
        float x = raw[off];
        if (p.clear_raw) raw[off] = 0.0f;
        float acc = w0 * h0 + w1 * h1 + w2 * h2 + w3 * x;
        float co = (x + acc) * sc;
        h0 = h1; h1 = h2; h2 = x;
        if (p.has_snap) {
            device float* sd = snap_pool + ulong(t) * e3 + ulong(c) * 3ul;
            sd[0] = h0; sd[1] = h1; sd[2] = h2;
        }
        if (p.has_block_dst) {
            block_dst[off] = add_src[off];
            out[off] = co;
        } else {
            out[off] = add_src[off] + co;
        }
    }
    hc[0] = h0; hc[1] = h1; hc[2] = h2;
}

struct VecNParams { int n; };

kernel void mtl_vec_add(
    const device float* a [[buffer(0)]],
    const device float* b [[buffer(1)]],
    device float* y [[buffer(2)]],
    constant VecNParams& p [[buffer(3)]],
    uint gid [[thread_position_in_grid]]
) {
    if (int(gid) < p.n) y[gid] = a[gid] + b[gid];
}

kernel void mtl_copy_f32(
    const device float* src [[buffer(0)]],
    device float* dst [[buffer(1)]],
    constant VecNParams& p [[buffer(2)]],
    uint gid [[thread_position_in_grid]]
) {
    if (int(gid) < p.n) dst[gid] = src[gid];
}

kernel void mtl_zero_f32(
    device float* ptr [[buffer(0)]],
    constant VecNParams& p [[buffer(1)]],
    uint gid [[thread_position_in_grid]]
) {
    if (int(gid) < p.n) ptr[gid] = 0.0f;
}

struct SoftcapParams {
    float cap;
    int vocab_padded;
    int n_unpadded;
    int B;
};

kernel void mtl_softcap_argmax_batch(
    device float* logits [[buffer(0)]],
    device int* out_toks [[buffer(1)]],
    constant SoftcapParams& p [[buffer(2)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint tg_sz [[threads_per_threadgroup]]
) {
    int row = int(tgid);
    if (row >= p.B) return;
    device float* lr = logits + ulong(row) * ulong(p.vocab_padded);
    int n4 = p.n_unpadded >> 2;
    device float4* lr4 = reinterpret_cast<device float4*>(lr);
    float bv = -1e30f;
    int bi = 0;
    if (p.cap > 0.0f) {
        float inv_cap = 1.0f / p.cap;
        for (int j = int(tid); j < n4; j += int(tg_sz)) {
            float4 v = p.cap * tanh(lr4[j] * inv_cap);
            lr4[j] = v;
            int base = j << 2;
            if (v.x > bv) { bv = v.x; bi = base + 0; }
            if (v.y > bv) { bv = v.y; bi = base + 1; }
            if (v.z > bv) { bv = v.z; bi = base + 2; }
            if (v.w > bv) { bv = v.w; bi = base + 3; }
        }
        for (int i = (n4 << 2) + int(tid); i < p.n_unpadded; i += int(tg_sz)) {
            float v = p.cap * tanh(lr[i] * inv_cap);
            lr[i] = v;
            if (v > bv) { bv = v; bi = i; }
        }
    } else {
        for (int j = int(tid); j < n4; j += int(tg_sz)) {
            float4 v = lr4[j];
            int base = j << 2;
            if (v.x > bv) { bv = v.x; bi = base + 0; }
            if (v.y > bv) { bv = v.y; bi = base + 1; }
            if (v.z > bv) { bv = v.z; bi = base + 2; }
            if (v.w > bv) { bv = v.w; bi = base + 3; }
        }
        for (int i = (n4 << 2) + int(tid); i < p.n_unpadded; i += int(tg_sz)) {
            float v = lr[i];
            if (v > bv) { bv = v; bi = i; }
        }
    }
    threadgroup float rv[8];
    threadgroup int ri[8];
    uint lane = tid & 31u;
    uint wid = tid >> 5;
    for (uint off = 16; off > 0; off >>= 1) {
        float ov = simd_shuffle_down(bv, off);
        int oi = simd_shuffle_down(bi, off);
        if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
    }
    if (lane == 0) { rv[wid] = bv; ri[wid] = bi; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0) {
        float fbv = rv[0];
        int fbi = ri[0];
        uint nw = tg_sz >> 5;
        for (uint w = 1; w < nw; ++w) {
            if (rv[w] > fbv || (rv[w] == fbv && ri[w] < fbi)) {
                fbv = rv[w];
                fbi = ri[w];
            }
        }
        out_toks[row] = fbi;
    }
}

kernel void mtl_logits_topk64_batch(
    const device float* logits [[buffer(0)]],
    device float* out_vals [[buffer(1)]],
    device int* out_ids [[buffer(2)]],
    constant SoftcapParams& p [[buffer(3)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    int row = int(tgid);
    if (row >= p.B) return;
    const device float* lr = logits + ulong(row) * ulong(p.vocab_padded);
    threadgroup float sm_v[256];
    threadgroup int sm_i[256];
    float bv = -1e30f;
    int bi = 0;
    for (int i = int(tid); i < p.n_unpadded; i += 256) {
        float v = lr[i];
        if (v > bv) { bv = v; bi = i; }
    }
    sm_v[tid] = bv;
    sm_i[tid] = bi;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0) {
        for (int k = 0; k < 64; ++k) {
            float best = -1e30f;
            int idx = 0;
            for (int j = 0; j < 256; ++j) {
                if (sm_v[j] > best) { best = sm_v[j]; idx = j; }
            }
            out_vals[row * 64 + k] = best;
            out_ids[row * 64 + k] = sm_i[idx];
            sm_v[idx] = -1e30f;
        }
    }
}

kernel void mtl_shortconv_res_tree(
    const device float* raw [[buffer(0)]],
    const device float* conv_w [[buffer(1)]],
    const device float* hist [[buffer(2)]],
    device float* snap [[buffer(3)]],
    const device float* add_src [[buffer(4)]],
    device float* block_dst [[buffer(5)]],
    device float* out [[buffer(6)]],
    const device int* tree_parent [[buffer(7)]],
    constant ShortConvResBatchParams& p [[buffer(8)]],
    uint2 gid [[thread_position_in_grid]]
) {
    int c = int(gid.x);
    int t = int(gid.y);
    if (c >= p.n_embd || t >= p.B) return;
    ulong e = ulong(p.n_embd);
    const device float* wc = conv_w + ulong(c) * 4ul;
    const device float* hc = hist + ulong(c) * 3ul;
    int p1 = tree_parent[t];
    int p2 = (p1 >= 0) ? tree_parent[p1] : -1;
    int p3 = (p2 >= 0) ? tree_parent[p2] : -1;
    float x = raw[ulong(t) * e + ulong(c)];
    float h2 = (p1 >= 0) ? raw[ulong(p1) * e + ulong(c)] : hc[2];
    float h1 = (p2 >= 0) ? raw[ulong(p2) * e + ulong(c)] : ((p1 >= 0) ? hc[2] : hc[1]);
    float h0 = (p3 >= 0) ? raw[ulong(p3) * e + ulong(c)] : ((p2 >= 0) ? hc[2] : ((p1 >= 0) ? hc[1] : hc[0]));
    ulong off = ulong(t) * e + ulong(c);
    float co = (x + wc[0] * h0 + wc[1] * h1 + wc[2] * h2 + wc[3] * x) * rsqrt(5.0f);
    if (p.has_block_dst) {
        block_dst[off] = add_src[off];
        out[off] = co;
    } else {
        out[off] = add_src[off] + co;
    }
    if (p.has_snap) {
        device float* sn = snap + ulong(t) * e * 3ul + ulong(c) * 3ul;
        sn[0] = h1;
        sn[1] = h2;
        sn[2] = x;
    }
}
