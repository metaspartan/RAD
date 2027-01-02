#include <metal_stdlib>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace metal;
using namespace mpp::tensor_ops;
template <typename T> struct nax_strip_as { using type = T; };
#if __METAL_VERSION__ >= 410
template <typename T> struct nax_strip_as<thread T> { using type = T; };
#endif
template <typename T> using nax_unqual_t = typename nax_strip_as<T>::type;

struct q8_1_blk {
    float d;
    int s;
    char4 q[8];
};

inline ulong nax_q4_row_bytes(int nblk) {
    return ulong(nblk) * 16ul + ((ulong(nblk) * 2ul + 15ul) & ~15ul);
}

inline short2 nax_coord(ushort lane) {
    const short qid = lane >> 2;
    return short2(((qid & 2) | (lane & 1)) * 4, (qid & 4) | ((lane >> 1) & 3));
}

inline float nax_moe_situ(float g, float u, float beta, float lb) {
    float sg = 1.0f / (1.0f + exp(-g));
    float act = beta * tanh(g / beta) * sg;
    float up = (lb > 0.0f) ? (lb * tanh(u / lb)) : u;
    return act * up;
}

inline float nax_bf16_to_f32(ushort u) {
    return as_type<float>(uint(u) << 16);
}

inline float nax_dot_q4_q8_l1(uint4 w, float dw, const device q8_1_blk& xb) {
    uchar4 b0 = as_type<uchar4>(w.x);
    uchar4 b1 = as_type<uchar4>(w.y);
    uchar4 b2 = as_type<uchar4>(w.z);
    uchar4 b3 = as_type<uchar4>(w.w);
    short4 p0 = short4(b0 & uchar4(0xf)) * short4(xb.q[0]) + short4(b0 >> 4) * short4(xb.q[4]);
    short4 p1 = short4(b1 & uchar4(0xf)) * short4(xb.q[1]) + short4(b1 >> 4) * short4(xb.q[5]);
    short4 p2 = short4(b2 & uchar4(0xf)) * short4(xb.q[2]) + short4(b2 >> 4) * short4(xb.q[6]);
    short4 p3 = short4(b3 & uchar4(0xf)) * short4(xb.q[3]) + short4(b3 >> 4) * short4(xb.q[7]);
    int4 sum4 = int4(p0) + int4(p1) + int4(p2) + int4(p3);
    int isum = (sum4.x + sum4.y) + (sum4.z + sum4.w) - 8 * xb.s;
    return float(isum) * dw * xb.d;
}

inline float nax_warp_sum8(float v) {
    v += simd_shuffle_xor(v, 4u);
    v += simd_shuffle_xor(v, 2u);
    v += simd_shuffle_xor(v, 1u);
    return v;
}

inline void nax_store_q8_1_from_simd(float val, uint lane, device q8_1_blk* dst) {
    float amax = simd_max(fabs(val));
    float d = amax / 127.0f;
    float id = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
    int qi = clamp(int(rint(val * id)), -127, 127);
    int sum = simd_sum(qi);
    int q0 = simd_shuffle_down(qi, 1u);
    int q1 = simd_shuffle_down(qi, 2u);
    int q2 = simd_shuffle_down(qi, 3u);
    if ((lane & 3u) == 0u) {
        dst->q[lane >> 2] = char4(char(qi), char(q0), char(q1), char(q2));
    }
    if (lane == 0u) {
        dst->d = d;
        dst->s = sum;
    }
}

inline void nax_atomic_add_f32(device float* addr, float val) {
    atomic_fetch_add_explicit(reinterpret_cast<device atomic<float>*>(addr), val, memory_order_relaxed);
}

struct GemmParams { int n; int k; int B; float scale; };
struct QkvrgParams { int k; int q_dim; int kv_dim; int r_dim; int n_head; int dyn_dim; int B; int is_q4; };
struct WoConvResParams { int n_embd; int q_dim; int B; int is_q4; int has_snap; int has_block_dst; };
struct MoeGuParams { int n_ff; int k; int n_used; int B; int has_scales; int to_q8; int fmt; float beta; float lb; };
struct MoeDnParams { int n_embd; int n_ff; int n_used; int B; int has_scales; int has_conv; int fmt; int use_slots; };
struct VisGemmParams { int N; int K; int B; int has_bias; };

inline uint2 nax_walk16(uint at, uint gx, uint gy) {
    constexpr uint S = 16u;
    uint blk = at / (S * gx);
    uint h = min(S, gy - blk * S);
    uint i = at - blk * S * gx;
    return uint2(i / h, blk * S + i % h);
}

kernel void mtl_nax_gemm_q4_0_i8(
    const device uchar* W [[buffer(0)]],
    const device q8_1_blk* Xq [[buffer(1)]],
    device float* Y [[buffer(2)]],
    constant GemmParams& p [[buffer(3)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    ushort lane [[thread_index_in_simdgroup]],
    ushort sg [[simdgroup_index_in_threadgroup]]
) {
    uint gx = uint((p.n + 63) / 64);
    uint gy = uint((p.B + 31) / 32);
    uint at = tgid.y * 16u + tgid.x;
    if (at >= gx * gy) return;
    uint2 tile = nax_walk16(at, gx, gy);

    int m0 = int(tile.y) * 32;
    int n0 = int(tile.x) * 64 + int(sg) * 32;
    if (m0 >= p.B || n0 >= p.n) return;

    constexpr auto desc_set = matmul2d_descriptor(16, 32, 16, false, true, false, matmul2d_descriptor::mode::multiply);
    constexpr auto desc_acc = matmul2d_descriptor(16, 32, 16, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc_set, execution_simdgroup> op_set;
    matmul2d<desc_acc, execution_simdgroup> op_acc;
    auto ct_a = op_acc.template get_left_input_cooperative_tensor<int8_t, int8_t, int32_t>();
    auto ct_b = op_acc.template get_right_input_cooperative_tensor<int8_t, int8_t, int32_t>();
    auto acc0 = op_acc.template get_destination_cooperative_tensor<nax_unqual_t<decltype(ct_a)>, nax_unqual_t<decltype(ct_b)>, int32_t>();
    auto acc1 = op_acc.template get_destination_cooperative_tensor<nax_unqual_t<decltype(ct_a)>, nax_unqual_t<decltype(ct_b)>, int32_t>();

    float cf0[16], cf1[16];
    for (int e = 0; e < 16; ++e) { cf0[e] = 0.0f; cf1[e] = 0.0f; }

    short2 coord = nax_coord(lane);
    int cx = coord.x >> 2;
    int nblk = p.k >> 5;
    ulong rbytes = nax_q4_row_bytes(nblk);
    int m_base = m0 + int(coord.y);
    bool has_second = (m0 + 16 < p.B);

    const device uchar* wptr[4];
    for (int q = 0; q < 4; ++q) {
        int col = min(n0 + int(coord.y) + (q & 1) * 8 + (q >> 1) * 16, p.n - 1);
        wptr[q] = W + ulong(col) * rbytes;
    }
    const device half* dptr[8];
    for (int h = 0; h < 2; ++h) {
        for (int j = 0; j < 4; ++j) {
            int c = min(n0 + int(coord.x) + h * 16 + j, p.n - 1);
            dptr[h * 4 + j] = reinterpret_cast<const device half*>(W + ulong(c) * rbytes + ulong(nblk) * 16ul);
        }
    }

    for (int b = 0; b < nblk; ++b) {
        uint wv[4];
        for (int q = 0; q < 4; ++q) {
            wv[q] = *reinterpret_cast<const device uint*>(wptr[q] + ulong(b) * 16ul + ulong(cx) * 4ul);
        }
        for (int q = 0; q < 4; ++q) {
            char4 s = char4(as_type<uchar4>(wv[q] & 0x0f0f0f0fu)) - char4(8);
            int base = (q >> 1) * 8 + (q & 1) * 4;
            ct_b[base + 0] = s.x; ct_b[base + 1] = s.y; ct_b[base + 2] = s.z; ct_b[base + 3] = s.w;
        }
        float sa0[2], sa1[2];
        for (int r = 0; r < 2; ++r) {
            int mr = min(m_base + r * 8, p.B - 1);
            const device q8_1_blk& xb = Xq[ulong(mr) * ulong(nblk) + ulong(b)];
            sa0[r] = xb.d;
            char4 qv = xb.q[cx];
            ct_a[r * 4 + 0] = qv.x; ct_a[r * 4 + 1] = qv.y; ct_a[r * 4 + 2] = qv.z; ct_a[r * 4 + 3] = qv.w;
        }
        op_set.run(ct_a, ct_b, acc0);
        if (has_second) {
            for (int r = 0; r < 2; ++r) {
                int mr = min(m_base + 16 + r * 8, p.B - 1);
                const device q8_1_blk& xb = Xq[ulong(mr) * ulong(nblk) + ulong(b)];
                sa1[r] = xb.d;
                char4 qv = xb.q[cx];
                ct_a[r * 4 + 0] = qv.x; ct_a[r * 4 + 1] = qv.y; ct_a[r * 4 + 2] = qv.z; ct_a[r * 4 + 3] = qv.w;
            }
            op_set.run(ct_a, ct_b, acc1);
        }

        for (int q = 0; q < 4; ++q) {
            char4 s = char4(as_type<uchar4>((wv[q] >> 4) & 0x0f0f0f0fu)) - char4(8);
            int base = (q >> 1) * 8 + (q & 1) * 4;
            ct_b[base + 0] = s.x; ct_b[base + 1] = s.y; ct_b[base + 2] = s.z; ct_b[base + 3] = s.w;
        }
        for (int r = 0; r < 2; ++r) {
            int mr = min(m_base + r * 8, p.B - 1);
            char4 qv = Xq[ulong(mr) * ulong(nblk) + ulong(b)].q[4 + cx];
            ct_a[r * 4 + 0] = qv.x; ct_a[r * 4 + 1] = qv.y; ct_a[r * 4 + 2] = qv.z; ct_a[r * 4 + 3] = qv.w;
        }
        op_acc.run(ct_a, ct_b, acc0);
        if (has_second) {
            for (int r = 0; r < 2; ++r) {
                int mr = min(m_base + 16 + r * 8, p.B - 1);
                char4 qv = Xq[ulong(mr) * ulong(nblk) + ulong(b)].q[4 + cx];
                ct_a[r * 4 + 0] = qv.x; ct_a[r * 4 + 1] = qv.y; ct_a[r * 4 + 2] = qv.z; ct_a[r * 4 + 3] = qv.w;
            }
            op_acc.run(ct_a, ct_b, acc1);
        }

        float dw[8];
        for (int j = 0; j < 8; ++j) dw[j] = float(dptr[j][b]);
        for (int e = 0; e < 16; ++e) {
            int r = (e & 7) >> 2;
            int col_i = (e >> 3) * 4 + (e & 3);
            cf0[e] = fma(sa0[r] * dw[col_i], float(acc0[e]), cf0[e]);
            if (has_second) cf1[e] = fma(sa1[r] * dw[col_i], float(acc1[e]), cf1[e]);
        }
    }

    for (int e = 0; e < 16; ++e) {
        int r = (e & 7) >> 2;
        int c = n0 + int(coord.x) + (e >> 3) * 16 + (e & 3);
        int m = m_base + r * 8;
        if (m < p.B && c < p.n) Y[ulong(m) * ulong(p.n) + ulong(c)] = cf0[e];
        int m2 = m + 16;
        if (has_second && m2 < p.B && c < p.n) Y[ulong(m2) * ulong(p.n) + ulong(c)] = cf1[e];
    }
}

inline void nax_q4_i8_b16_split2(
    const device uchar* W,
    const device q8_1_blk* Xq,
    int n0, int n_out, int nblk, int m0, int B,
    ushort lane, ushort sg,
    thread float (&cf)[16]
) {
    constexpr auto desc_set = matmul2d_descriptor(16, 32, 16, false, true, false, matmul2d_descriptor::mode::multiply);
    constexpr auto desc_acc = matmul2d_descriptor(16, 32, 16, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc_set, execution_simdgroup> op_set;
    matmul2d<desc_acc, execution_simdgroup> op_acc;
    auto ct_a = op_acc.template get_left_input_cooperative_tensor<int8_t, int8_t, int32_t>();
    auto ct_b = op_acc.template get_right_input_cooperative_tensor<int8_t, int8_t, int32_t>();
    auto acc = op_acc.template get_destination_cooperative_tensor<nax_unqual_t<decltype(ct_a)>, nax_unqual_t<decltype(ct_b)>, int32_t>();

    for (int e = 0; e < 16; ++e) cf[e] = 0.0f;

    short2 coord = nax_coord(lane);
    int cx = coord.x >> 2;
    ulong rbytes = nax_q4_row_bytes(nblk);
    int m_base = m0 + int(coord.y);

    const device uchar* wptr[4];
    for (int q = 0; q < 4; ++q) {
        int col = min(n0 + int(coord.y) + (q & 1) * 8 + (q >> 1) * 16, n_out - 1);
        wptr[q] = W + ulong(col) * rbytes;
    }
    const device half* dptr[8];
    for (int h = 0; h < 2; ++h) {
        for (int j = 0; j < 4; ++j) {
            int c = min(n0 + int(coord.x) + h * 16 + j, n_out - 1);
            dptr[h * 4 + j] = reinterpret_cast<const device half*>(W + ulong(c) * rbytes + ulong(nblk) * 16ul);
        }
    }

    for (int b = int(sg); b < nblk; b += 2) {
        uint wv[4];
        for (int q = 0; q < 4; ++q) {
            wv[q] = *reinterpret_cast<const device uint*>(wptr[q] + ulong(b) * 16ul + ulong(cx) * 4ul);
        }
        for (int q = 0; q < 4; ++q) {
            char4 s = char4(as_type<uchar4>(wv[q] & 0x0f0f0f0fu)) - char4(8);
            int base = (q >> 1) * 8 + (q & 1) * 4;
            ct_b[base + 0] = s.x; ct_b[base + 1] = s.y; ct_b[base + 2] = s.z; ct_b[base + 3] = s.w;
        }
        float sa[2];
        for (int r = 0; r < 2; ++r) {
            int mr = min(m_base + r * 8, B - 1);
            const device q8_1_blk& xb = Xq[ulong(mr) * ulong(nblk) + ulong(b)];
            sa[r] = xb.d;
            char4 qv = xb.q[cx];
            ct_a[r * 4 + 0] = qv.x; ct_a[r * 4 + 1] = qv.y; ct_a[r * 4 + 2] = qv.z; ct_a[r * 4 + 3] = qv.w;
        }
        op_set.run(ct_a, ct_b, acc);

        for (int q = 0; q < 4; ++q) {
            char4 s = char4(as_type<uchar4>((wv[q] >> 4) & 0x0f0f0f0fu)) - char4(8);
            int base = (q >> 1) * 8 + (q & 1) * 4;
            ct_b[base + 0] = s.x; ct_b[base + 1] = s.y; ct_b[base + 2] = s.z; ct_b[base + 3] = s.w;
        }
        for (int r = 0; r < 2; ++r) {
            int mr = min(m_base + r * 8, B - 1);
            char4 qv = Xq[ulong(mr) * ulong(nblk) + ulong(b)].q[4 + cx];
            ct_a[r * 4 + 0] = qv.x; ct_a[r * 4 + 1] = qv.y; ct_a[r * 4 + 2] = qv.z; ct_a[r * 4 + 3] = qv.w;
        }
        op_acc.run(ct_a, ct_b, acc);

        float dw[8];
        for (int j = 0; j < 8; ++j) dw[j] = float(dptr[j][b]);
        for (int e = 0; e < 16; ++e) {
            int r = (e & 7) >> 2;
            int col_i = (e >> 3) * 4 + (e & 3);
            cf[e] = fma(sa[r] * dw[col_i], float(acc[e]), cf[e]);
        }
    }
}

kernel void mtl_nax_gemm_q4_0_i8_b16(
    const device uchar* W [[buffer(0)]],
    const device q8_1_blk* Xq [[buffer(1)]],
    device float* Y [[buffer(2)]],
    constant GemmParams& p [[buffer(3)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    ushort lane [[thread_index_in_simdgroup]],
    ushort sg [[simdgroup_index_in_threadgroup]]
) {
    int n0 = int(tgid.x) * 32;
    int m0 = int(tgid.y) * 16;
    if (n0 >= p.n || m0 >= p.B) return;

    float cf[16];
    nax_q4_i8_b16_split2(W, Xq, n0, p.n, p.k >> 5, m0, p.B, lane, sg, cf);

    threadgroup float sm_p[16][32];
    short2 coord = nax_coord(lane);
    if (sg == 1) {
        for (int e = 0; e < 16; ++e) {
            int m = int(coord.y) + ((e & 7) >> 2) * 8;
            int c = int(coord.x) + (e >> 3) * 16 + (e & 3);
            sm_p[m][c] = cf[e];
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0) {
        for (int e = 0; e < 16; ++e) {
            int lm = int(coord.y) + ((e & 7) >> 2) * 8;
            int lc = int(coord.x) + (e >> 3) * 16 + (e & 3);
            int gm = m0 + lm;
            int gn = n0 + lc;
            if (gm < p.B && gn < p.n) {
                Y[ulong(gm) * ulong(p.n) + ulong(gn)] = cf[e] + sm_p[lm][lc];
            }
        }
    }
}

kernel void mtl_nax_qkvrg_q4_i8(
    const device uchar* wq [[buffer(0)]],
    const device uchar* wk [[buffer(1)]],
    const device uchar* wv [[buffer(2)]],
    const device uchar* wr [[buffer(3)]],
    const device uchar* wg [[buffer(4)]],
    const device ushort* wsink [[buffer(5)]],
    const device ushort* wkdyn [[buffer(6)]],
    const device ushort* wvdyn [[buffer(7)]],
    const device q8_1_blk* Xq0 [[buffer(8)]],
    const device q8_1_blk* Xq1 [[buffer(9)]],
    const device q8_1_blk* Xq2 [[buffer(10)]],
    const device float* X0 [[buffer(11)]],
    const device float* X1 [[buffer(12)]],
    const device float* X2 [[buffer(13)]],
    device float* Q [[buffer(14)]],
    device float* K [[buffer(15)]],
    device float* V [[buffer(16)]],
    device float* R [[buffer(17)]],
    device float* G [[buffer(18)]],
    device float* S [[buffer(19)]],
    device float* Kdyn [[buffer(20)]],
    device float* Vdyn [[buffer(21)]],
    constant QkvrgParams& p [[buffer(22)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    ushort lane [[thread_index_in_simdgroup]],
    ushort sg [[simdgroup_index_in_threadgroup]]
) {
    int o1 = p.q_dim;
    int o2 = o1 + p.kv_dim;
    int o3 = o2 + p.kv_dim;
    int o4 = o3 + p.r_dim;
    int o5 = o4 + p.q_dim;
    int gid0 = int(tgid.x) * 32;
    int m0 = int(tgid.y) * 16;
    if (gid0 >= o5 || m0 >= p.B) return;

    const device uchar* W;
    const device q8_1_blk* Xq;
    device float* Y;
    int n0, n_out;
    if (gid0 < o1) { W = wq; Xq = Xq0; Y = Q; n0 = gid0; n_out = p.q_dim; }
    else if (gid0 < o2) { W = wk; Xq = Xq1; Y = K; n0 = gid0 - o1; n_out = p.kv_dim; }
    else if (gid0 < o3) { W = wv; Xq = Xq2; Y = V; n0 = gid0 - o2; n_out = p.kv_dim; }
    else if (gid0 < o4) { W = wr; Xq = Xq0; Y = R; n0 = gid0 - o3; n_out = p.r_dim; }
    else { W = wg; Xq = Xq0; Y = G; n0 = gid0 - o4; n_out = p.q_dim; }

    float cf[16];
    nax_q4_i8_b16_split2(W, Xq, n0, n_out, p.k >> 5, m0, p.B, lane, sg, cf);

    threadgroup float sm_p[16][32];
    short2 coord = nax_coord(lane);
    if (sg == 1) {
        for (int e = 0; e < 16; ++e) {
            int lm = int(coord.y) + ((e & 7) >> 2) * 8;
            int lc = int(coord.x) + (e >> 3) * 16 + (e & 3);
            sm_p[lm][lc] = cf[e];
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0) {
        for (int e = 0; e < 16; ++e) {
            int lm = int(coord.y) + ((e & 7) >> 2) * 8;
            int lc = int(coord.x) + (e >> 3) * 16 + (e & 3);
            int gm = m0 + lm;
            int gn = n0 + lc;
            if (gm < p.B && gn < n_out) {
                Y[ulong(gm) * ulong(n_out) + ulong(gn)] = cf[e] + sm_p[lm][lc];
            }
        }
    }
}

kernel void mtl_nax_wo_conv_res_q4_i8(
    const device uchar* W [[buffer(0)]],
    const device q8_1_blk* Xq [[buffer(1)]],
    const device float* conv_w [[buffer(2)]],
    device float* hist [[buffer(3)]],
    device float* snap [[buffer(4)]],
    const device float* add_src [[buffer(5)]],
    device float* block_dst [[buffer(6)]],
    device float* out [[buffer(7)]],
    constant WoConvResParams& p [[buffer(8)]],
    uint tgid [[threadgroup_position_in_grid]],
    ushort lane [[thread_index_in_simdgroup]],
    ushort sg [[simdgroup_index_in_threadgroup]]
) {
    int n0 = int(tgid) * 32;
    if (n0 >= p.n_embd) return;

    float cf[16];
    nax_q4_i8_b16_split2(W, Xq, n0, p.n_embd, p.q_dim >> 5, 0, p.B, lane, sg, cf);

    threadgroup float sm_c[16][32];
    short2 coord = nax_coord(lane);
    if (sg == 1) {
        for (int e = 0; e < 16; ++e) {
            int lm = int(coord.y) + ((e & 7) >> 2) * 8;
            int lc = int(coord.x) + (e >> 3) * 16 + (e & 3);
            sm_c[lm][lc] = cf[e];
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0) {
        for (int e = 0; e < 16; ++e) {
            int lm = int(coord.y) + ((e & 7) >> 2) * 8;
            int lc = int(coord.x) + (e >> 3) * 16 + (e & 3);
            sm_c[lm][lc] += cf[e];
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sg == 0) {
        int row = n0 + int(lane);
        if (row < p.n_embd) {
            device float* hc = hist + ulong(row) * 3ul;
            float h0 = hc[0], h1 = hc[1], h2 = hc[2];
            const device float* wc = conv_w + ulong(row) * 4ul;
            float w0 = wc[0], w1 = wc[1], w2 = wc[2], w3 = wc[3];
            float sc = rsqrt(5.0f);
            ulong e3 = ulong(p.n_embd) * 3ul;
            for (int t = 0; t < p.B; ++t) {
                float o = sm_c[t][lane];
                float co = (o + w0 * h0 + w1 * h1 + w2 * h2 + w3 * o) * sc;
                h0 = h1; h1 = h2; h2 = o;
                if (p.has_snap) {
                    device float* sd = snap + ulong(t) * e3 + ulong(row) * 3ul;
                    sd[0] = h0; sd[1] = h1; sd[2] = h2;
                }
                ulong off = ulong(t) * ulong(p.n_embd) + ulong(row);
                if (p.has_block_dst) {
                    block_dst[off] = add_src[off];
                    out[off] = co;
                } else {
                    out[off] = add_src[off] + co;
                }
            }
            hc[0] = h0; hc[1] = h1; hc[2] = h2;
        }
    }
}

kernel void mtl_nax_moe_gu_grouped_i8(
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
    ushort lane [[thread_index_in_simdgroup]],
    ushort sg [[simdgroup_index_in_threadgroup]]
) {
    int exp_id = exp_counts[128 + int(tgid.y)];
    if (exp_id < 0) return;
    int cnt = exp_counts[exp_id];
    int z_id = int(tgid.z);
    int t0 = z_id * 16;
    if (cnt == 0 || t0 >= cnt) return;
    int off0 = exp_offsets[exp_id];
    int nt = min(16, cnt - t0);

    int row_base = int(tgid.x) * 32;
    int nblk_k = p.k >> 5;
    int nblk_ff = p.n_ff >> 5;
    float sc = p.has_scales ? scales[exp_id] : 1.0f;
    ulong rbytes = nax_q4_row_bytes(nblk_k);
    ulong exp_bytes = ulong(2 * p.n_ff) * rbytes;
    const device uchar* base = W + ulong(exp_id) * exp_bytes;

    threadgroup int sm_tids[16];
    threadgroup int sm_sids[16];
    threadgroup float sm_g[16][32];
    uint tid = uint(sg) * 32u + uint(lane);
    if (int(tid) < nt) {
        sm_tids[tid] = tok_sorted[off0 + t0 + int(tid)];
        sm_sids[tid] = slot_sorted[off0 + t0 + int(tid)];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (nt <= 2) {
        int grp = int(tid >> 3);
        uint lane8 = tid & 7u;
        const device q8_1_blk* x0 = xq + ulong(sm_tids[0]) * ulong(nblk_k);
        const device q8_1_blk* x1 = (nt == 2) ? (xq + ulong(sm_tids[1]) * ulong(nblk_k)) : x0;
        for (int sub = 0; sub < 4; ++sub) {
            int row = row_base + sub * 8 + grp;
            if (row >= p.n_ff) continue;
            const device uint4* qg = reinterpret_cast<const device uint4*>(base + ulong(row) * rbytes);
            const device half* dg = reinterpret_cast<const device half*>(base + ulong(row) * rbytes + ulong(nblk_k) * 16ul);
            const device uint4* qu = reinterpret_cast<const device uint4*>(base + ulong(p.n_ff + row) * rbytes);
            const device half* du = reinterpret_cast<const device half*>(base + ulong(p.n_ff + row) * rbytes + ulong(nblk_k) * 16ul);
            if (nt == 1) {
                float ag = 0.0f, au = 0.0f;
                for (int b = int(lane8); b < nblk_k; b += 8) {
                    const device q8_1_blk& xb = x0[b];
                    ag += nax_dot_q4_q8_l1(qg[b], float(dg[b]), xb);
                    au += nax_dot_q4_q8_l1(qu[b], float(du[b]), xb);
                }
                float g = nax_warp_sum8(ag) * sc;
                float u = nax_warp_sum8(au) * sc;
                if (lane8 == 0u) {
                    float val = nax_moe_situ(g, u, p.beta, p.lb);
                    if (p.to_q8) sm_g[0][sub * 8 + grp] = val;
                    else reinterpret_cast<device float*>(out_buf)[(ulong(sm_tids[0]) * ulong(p.n_used) + ulong(sm_sids[0])) * ulong(p.n_ff) + ulong(row)] = val;
                }
            } else {
                float ag0 = 0.0f, au0 = 0.0f, ag1 = 0.0f, au1 = 0.0f;
                for (int b = int(lane8); b < nblk_k; b += 8) {
                    uint4 vqg = qg[b], vqu = qu[b];
                    float vdg = float(dg[b]), vdu = float(du[b]);
                    const device q8_1_blk& xb0 = x0[b];
                    const device q8_1_blk& xb1 = x1[b];
                    ag0 += nax_dot_q4_q8_l1(vqg, vdg, xb0);
                    au0 += nax_dot_q4_q8_l1(vqu, vdu, xb0);
                    ag1 += nax_dot_q4_q8_l1(vqg, vdg, xb1);
                    au1 += nax_dot_q4_q8_l1(vqu, vdu, xb1);
                }
                float g0 = nax_warp_sum8(ag0) * sc, u0 = nax_warp_sum8(au0) * sc;
                float g1 = nax_warp_sum8(ag1) * sc, u1 = nax_warp_sum8(au1) * sc;
                if (lane8 == 0u) {
                    float v0 = nax_moe_situ(g0, u0, p.beta, p.lb);
                    float v1 = nax_moe_situ(g1, u1, p.beta, p.lb);
                    if (p.to_q8) {
                        sm_g[0][sub * 8 + grp] = v0;
                        sm_g[1][sub * 8 + grp] = v1;
                    } else {
                        reinterpret_cast<device float*>(out_buf)[(ulong(sm_tids[0]) * ulong(p.n_used) + ulong(sm_sids[0])) * ulong(p.n_ff) + ulong(row)] = v0;
                        reinterpret_cast<device float*>(out_buf)[(ulong(sm_tids[1]) * ulong(p.n_used) + ulong(sm_sids[1])) * ulong(p.n_ff) + ulong(row)] = v1;
                    }
                }
            }
        }
        if (p.to_q8) {
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (int(sg) < nt) {
                device q8_1_blk* dst = reinterpret_cast<device q8_1_blk*>(out_buf)
                    + (ulong(sm_tids[sg]) * ulong(p.n_used) + ulong(sm_sids[sg])) * ulong(nblk_ff) + ulong(tgid.x);
                nax_store_q8_1_from_simd(sm_g[sg][lane], lane, dst);
            }
        }
        return;
    }

    constexpr auto desc_set = matmul2d_descriptor(16, 32, 16, false, true, false, matmul2d_descriptor::mode::multiply);
    constexpr auto desc_acc = matmul2d_descriptor(16, 32, 16, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc_set, execution_simdgroup> op_set;
    matmul2d<desc_acc, execution_simdgroup> op_acc;
    auto ct_a = op_acc.template get_left_input_cooperative_tensor<int8_t, int8_t, int32_t>();
    auto ct_b = op_acc.template get_right_input_cooperative_tensor<int8_t, int8_t, int32_t>();
    auto acc = op_acc.template get_destination_cooperative_tensor<nax_unqual_t<decltype(ct_a)>, nax_unqual_t<decltype(ct_b)>, int32_t>();

    float cf[16];
    for (int e = 0; e < 16; ++e) cf[e] = 0.0f;

    short2 coord = nax_coord(lane);
    int cx = coord.x >> 2;
    const device uchar* wbase = (sg == 0) ? base : (base + ulong(p.n_ff) * rbytes);

    const device uchar* wptr[4];
    for (int q = 0; q < 4; ++q) {
        int col = min(row_base + int(coord.y) + (q & 1) * 8 + (q >> 1) * 16, p.n_ff - 1);
        wptr[q] = wbase + ulong(col) * rbytes;
    }
    const device half* dptr[8];
    for (int h = 0; h < 2; ++h) {
        for (int j = 0; j < 4; ++j) {
            int c = min(row_base + int(coord.x) + h * 16 + j, p.n_ff - 1);
            dptr[h * 4 + j] = reinterpret_cast<const device half*>(wbase + ulong(c) * rbytes + ulong(nblk_k) * 16ul);
        }
    }
    int mr0 = sm_tids[min(int(coord.y), nt - 1)];
    int mr1 = sm_tids[min(int(coord.y) + 8, nt - 1)];

    for (int b = 0; b < nblk_k; ++b) {
        uint wv[4];
        for (int q = 0; q < 4; ++q) {
            wv[q] = *reinterpret_cast<const device uint*>(wptr[q] + ulong(b) * 16ul + ulong(cx) * 4ul);
        }
        for (int q = 0; q < 4; ++q) {
            char4 s = char4(as_type<uchar4>(wv[q] & 0x0f0f0f0fu)) - char4(8);
            int pb = (q >> 1) * 8 + (q & 1) * 4;
            ct_b[pb + 0] = s.x; ct_b[pb + 1] = s.y; ct_b[pb + 2] = s.z; ct_b[pb + 3] = s.w;
        }
        const device q8_1_blk& xb0 = xq[ulong(mr0) * ulong(nblk_k) + ulong(b)];
        const device q8_1_blk& xb1 = xq[ulong(mr1) * ulong(nblk_k) + ulong(b)];
        float sa[2] = {xb0.d, xb1.d};
        char4 q0 = xb0.q[cx], q1 = xb1.q[cx];
        ct_a[0] = q0.x; ct_a[1] = q0.y; ct_a[2] = q0.z; ct_a[3] = q0.w;
        ct_a[4] = q1.x; ct_a[5] = q1.y; ct_a[6] = q1.z; ct_a[7] = q1.w;
        op_set.run(ct_a, ct_b, acc);

        for (int q = 0; q < 4; ++q) {
            char4 s = char4(as_type<uchar4>((wv[q] >> 4) & 0x0f0f0f0fu)) - char4(8);
            int pb = (q >> 1) * 8 + (q & 1) * 4;
            ct_b[pb + 0] = s.x; ct_b[pb + 1] = s.y; ct_b[pb + 2] = s.z; ct_b[pb + 3] = s.w;
        }
        char4 q0h = xb0.q[4 + cx], q1h = xb1.q[4 + cx];
        ct_a[0] = q0h.x; ct_a[1] = q0h.y; ct_a[2] = q0h.z; ct_a[3] = q0h.w;
        ct_a[4] = q1h.x; ct_a[5] = q1h.y; ct_a[6] = q1h.z; ct_a[7] = q1h.w;
        op_acc.run(ct_a, ct_b, acc);

        float dw[8];
        for (int j = 0; j < 8; ++j) dw[j] = float(dptr[j][b]);
        for (int e = 0; e < 16; ++e) {
            int r = (e & 7) >> 2;
            int col_i = (e >> 3) * 4 + (e & 3);
            cf[e] = fma(sa[r] * dw[col_i], float(acc[e]), cf[e]);
        }
    }

    if (sg == 0) {
        for (int e = 0; e < 16; ++e) {
            int lm = int(coord.y) + ((e & 7) >> 2) * 8;
            int lc = int(coord.x) + (e >> 3) * 16 + (e & 3);
            sm_g[lm][lc] = cf[e] * sc;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 1) {
        for (int e = 0; e < 16; ++e) {
            int lm = int(coord.y) + ((e & 7) >> 2) * 8;
            int lc = int(coord.x) + (e >> 3) * 16 + (e & 3);
            if (lm < nt) {
                float val = nax_moe_situ(sm_g[lm][lc], cf[e] * sc, p.beta, p.lb);
                if (p.to_q8) sm_g[lm][lc] = val;
                else if (row_base + lc < p.n_ff) {
                    reinterpret_cast<device float*>(out_buf)[(ulong(sm_tids[lm]) * ulong(p.n_used) + ulong(sm_sids[lm])) * ulong(p.n_ff) + ulong(row_base + lc)] = val;
                }
            }
        }
    }
    if (p.to_q8) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (int m = int(sg); m < nt; m += 2) {
            device q8_1_blk* dst = reinterpret_cast<device q8_1_blk*>(out_buf)
                + (ulong(sm_tids[m]) * ulong(p.n_used) + ulong(sm_sids[m])) * ulong(nblk_ff) + ulong(tgid.x);
            nax_store_q8_1_from_simd(sm_g[m][lane], lane, dst);
        }
    }
}

kernel void mtl_nax_moe_dn_grouped_i8(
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
    ushort lane [[thread_index_in_simdgroup]],
    ushort sg [[simdgroup_index_in_threadgroup]]
) {
    int exp_id = exp_counts[128 + int(tgid.y)];
    if (exp_id < 0) return;
    int cnt = exp_counts[exp_id];
    int z_id = int(tgid.z);
    int t0 = z_id * 16;
    if (cnt == 0 || t0 >= cnt) return;
    int off0 = exp_offsets[exp_id];
    int nt = min(16, cnt - t0);

    int row_base = int(tgid.x) * 32;
    if (row_base >= p.n_embd) return;
    int nblk_ff = p.n_ff >> 5;
    ulong rbytes = nax_q4_row_bytes(nblk_ff);
    ulong exp_bytes = ulong(p.n_embd) * rbytes;
    const device uchar* base = W + ulong(exp_id) * exp_bytes;

    threadgroup int sm_tids[16];
    threadgroup int sm_sids[16];
    threadgroup float sm_wts[16];
    uint tid = uint(sg) * 32u + uint(lane);
    if (int(tid) < nt) {
        sm_tids[tid] = tok_sorted[off0 + t0 + int(tid)];
        sm_sids[tid] = slot_sorted[off0 + t0 + int(tid)];
        sm_wts[tid] = wt_sorted[off0 + t0 + int(tid)];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (nt <= 2) {
        int grp = int(tid >> 3);
        uint lane8 = tid & 7u;
        const device q8_1_blk* a0 = act_q + (ulong(sm_tids[0]) * ulong(p.n_used) + ulong(sm_sids[0])) * ulong(nblk_ff);
        const device q8_1_blk* a1 = (nt == 2) ? (act_q + (ulong(sm_tids[1]) * ulong(p.n_used) + ulong(sm_sids[1])) * ulong(nblk_ff)) : a0;
        for (int sub = 0; sub < 4; ++sub) {
            int row = row_base + sub * 8 + grp;
            if (row >= p.n_embd) continue;
            const device uint4* qrow = reinterpret_cast<const device uint4*>(base + ulong(row) * rbytes);
            const device half* drow = reinterpret_cast<const device half*>(base + ulong(row) * rbytes + ulong(nblk_ff) * 16ul);
            if (nt == 1) {
                float acc = 0.0f;
                for (int b = int(lane8); b < nblk_ff; b += 8) {
                    acc += nax_dot_q4_q8_l1(qrow[b], float(drow[b]), a0[b]);
                }
                float v = nax_warp_sum8(acc) * sm_wts[0];
                if (lane8 == 0u) {
                    if (p.use_slots) y_out[(ulong(sm_tids[0]) * ulong(p.n_used) + ulong(sm_sids[0])) * ulong(p.n_embd) + ulong(row)] = v;
                    else nax_atomic_add_f32(&y_out[ulong(sm_tids[0]) * ulong(p.n_embd) + ulong(row)], v);
                }
            } else {
                float acc0 = 0.0f, acc1 = 0.0f;
                for (int b = int(lane8); b < nblk_ff; b += 8) {
                    uint4 vq = qrow[b];
                    float vd = float(drow[b]);
                    acc0 += nax_dot_q4_q8_l1(vq, vd, a0[b]);
                    acc1 += nax_dot_q4_q8_l1(vq, vd, a1[b]);
                }
                float v0 = nax_warp_sum8(acc0) * sm_wts[0];
                float v1 = nax_warp_sum8(acc1) * sm_wts[1];
                if (lane8 == 0u) {
                    if (p.use_slots) {
                        y_out[(ulong(sm_tids[0]) * ulong(p.n_used) + ulong(sm_sids[0])) * ulong(p.n_embd) + ulong(row)] = v0;
                        y_out[(ulong(sm_tids[1]) * ulong(p.n_used) + ulong(sm_sids[1])) * ulong(p.n_embd) + ulong(row)] = v1;
                    } else {
                        nax_atomic_add_f32(&y_out[ulong(sm_tids[0]) * ulong(p.n_embd) + ulong(row)], v0);
                        nax_atomic_add_f32(&y_out[ulong(sm_tids[1]) * ulong(p.n_embd) + ulong(row)], v1);
                    }
                }
            }
        }
        return;
    }

    constexpr auto desc_set = matmul2d_descriptor(16, 32, 16, false, true, false, matmul2d_descriptor::mode::multiply);
    constexpr auto desc_acc = matmul2d_descriptor(16, 32, 16, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc_set, execution_simdgroup> op_set;
    matmul2d<desc_acc, execution_simdgroup> op_acc;
    auto ct_a = op_acc.template get_left_input_cooperative_tensor<int8_t, int8_t, int32_t>();
    auto ct_b = op_acc.template get_right_input_cooperative_tensor<int8_t, int8_t, int32_t>();
    auto acc = op_acc.template get_destination_cooperative_tensor<nax_unqual_t<decltype(ct_a)>, nax_unqual_t<decltype(ct_b)>, int32_t>();

    float cf[16];
    for (int e = 0; e < 16; ++e) cf[e] = 0.0f;

    short2 coord = nax_coord(lane);
    int cx = coord.x >> 2;
    const device uchar* wptr[4];
    for (int q = 0; q < 4; ++q) {
        int col = min(row_base + int(coord.y) + (q & 1) * 8 + (q >> 1) * 16, p.n_embd - 1);
        wptr[q] = base + ulong(col) * rbytes;
    }
    const device half* dptr[8];
    for (int h = 0; h < 2; ++h) {
        for (int j = 0; j < 4; ++j) {
            int c = min(row_base + int(coord.x) + h * 16 + j, p.n_embd - 1);
            dptr[h * 4 + j] = reinterpret_cast<const device half*>(base + ulong(c) * rbytes + ulong(nblk_ff) * 16ul);
        }
    }
    int idx0 = min(int(coord.y), nt - 1);
    int idx1 = min(int(coord.y) + 8, nt - 1);
    ulong aoff0 = (ulong(sm_tids[idx0]) * ulong(p.n_used) + ulong(sm_sids[idx0])) * ulong(nblk_ff);
    ulong aoff1 = (ulong(sm_tids[idx1]) * ulong(p.n_used) + ulong(sm_sids[idx1])) * ulong(nblk_ff);

    for (int b = int(sg); b < nblk_ff; b += 2) {
        uint wv[4];
        for (int q = 0; q < 4; ++q) {
            wv[q] = *reinterpret_cast<const device uint*>(wptr[q] + ulong(b) * 16ul + ulong(cx) * 4ul);
        }
        for (int q = 0; q < 4; ++q) {
            char4 s = char4(as_type<uchar4>(wv[q] & 0x0f0f0f0fu)) - char4(8);
            int pb = (q >> 1) * 8 + (q & 1) * 4;
            ct_b[pb + 0] = s.x; ct_b[pb + 1] = s.y; ct_b[pb + 2] = s.z; ct_b[pb + 3] = s.w;
        }
        const device q8_1_blk& xb0 = act_q[aoff0 + ulong(b)];
        const device q8_1_blk& xb1 = act_q[aoff1 + ulong(b)];
        float sa[2] = {xb0.d, xb1.d};
        char4 q0 = xb0.q[cx], q1 = xb1.q[cx];
        ct_a[0] = q0.x; ct_a[1] = q0.y; ct_a[2] = q0.z; ct_a[3] = q0.w;
        ct_a[4] = q1.x; ct_a[5] = q1.y; ct_a[6] = q1.z; ct_a[7] = q1.w;
        op_set.run(ct_a, ct_b, acc);

        for (int q = 0; q < 4; ++q) {
            char4 s = char4(as_type<uchar4>((wv[q] >> 4) & 0x0f0f0f0fu)) - char4(8);
            int pb = (q >> 1) * 8 + (q & 1) * 4;
            ct_b[pb + 0] = s.x; ct_b[pb + 1] = s.y; ct_b[pb + 2] = s.z; ct_b[pb + 3] = s.w;
        }
        char4 q0h = xb0.q[4 + cx], q1h = xb1.q[4 + cx];
        ct_a[0] = q0h.x; ct_a[1] = q0h.y; ct_a[2] = q0h.z; ct_a[3] = q0h.w;
        ct_a[4] = q1h.x; ct_a[5] = q1h.y; ct_a[6] = q1h.z; ct_a[7] = q1h.w;
        op_acc.run(ct_a, ct_b, acc);

        float dw[8];
        for (int j = 0; j < 8; ++j) dw[j] = float(dptr[j][b]);
        for (int e = 0; e < 16; ++e) {
            int r = (e & 7) >> 2;
            int col_i = (e >> 3) * 4 + (e & 3);
            cf[e] = fma(sa[r] * dw[col_i], float(acc[e]), cf[e]);
        }
    }

    threadgroup float sm_p[16][32];
    if (sg == 1) {
        for (int e = 0; e < 16; ++e) {
            int lm = int(coord.y) + ((e & 7) >> 2) * 8;
            int lc = int(coord.x) + (e >> 3) * 16 + (e & 3);
            sm_p[lm][lc] = cf[e];
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0) {
        for (int e = 0; e < 16; ++e) {
            int lm = int(coord.y) + ((e & 7) >> 2) * 8;
            int lc = int(coord.x) + (e >> 3) * 16 + (e & 3);
            int gn = row_base + lc;
            if (lm < nt && gn < p.n_embd) {
                float val = (cf[e] + sm_p[lm][lc]) * sm_wts[lm];
                if (p.use_slots) {
                    y_out[(ulong(sm_tids[lm]) * ulong(p.n_used) + ulong(sm_sids[lm])) * ulong(p.n_embd) + ulong(gn)] = val;
                } else {
                    nax_atomic_add_f32(&y_out[ulong(sm_tids[lm]) * ulong(p.n_embd) + ulong(gn)], val);
                }
            }
        }
    }
}

struct Df2QkvParams { int k_dim; int q_dim; int kv_dim; int B; };
struct Df2GuParams { int n_ff; int k_dim; int B; };
struct Df2ProjConvAddParams { int n_embd; int k_dim; int group_size; int side; int B; };

kernel void mtl_nax_dflash2_qkv_q4(
    const device uchar* wq [[buffer(0)]],
    const device uchar* wk [[buffer(1)]],
    const device uchar* wv [[buffer(2)]],
    const device q8_1_blk* xq [[buffer(3)]],
    device float* Q [[buffer(4)]],
    device float* K [[buffer(5)]],
    device float* V [[buffer(6)]],
    constant Df2QkvParams& p [[buffer(7)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    ushort lane [[thread_index_in_simdgroup]],
    ushort sg [[simdgroup_index_in_threadgroup]]
) {
    int gid0 = int(tgid.x) * 32;
    int m0 = int(tgid.y) * 16;
    int tot = p.q_dim + 2 * p.kv_dim;
    if (gid0 >= tot || m0 >= p.B) return;

    const device uchar* W;
    device float* Y;
    int n0, n_out;
    if (gid0 < p.q_dim) { W = wq; Y = Q; n0 = gid0; n_out = p.q_dim; }
    else if (gid0 < p.q_dim + p.kv_dim) { W = wk; Y = K; n0 = gid0 - p.q_dim; n_out = p.kv_dim; }
    else { W = wv; Y = V; n0 = gid0 - p.q_dim - p.kv_dim; n_out = p.kv_dim; }

    float cf[16];
    nax_q4_i8_b16_split2(W, xq, n0, n_out, p.k_dim >> 5, m0, p.B, lane, sg, cf);

    threadgroup float sm_p[16][32];
    short2 coord = nax_coord(lane);
    if (sg == 1) {
        for (int e = 0; e < 16; ++e) {
            int lm = int(coord.y) + ((e & 7) >> 2) * 8;
            int lc = int(coord.x) + (e >> 3) * 16 + (e & 3);
            sm_p[lm][lc] = cf[e];
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0) {
        for (int e = 0; e < 16; ++e) {
            int lm = int(coord.y) + ((e & 7) >> 2) * 8;
            int lc = int(coord.x) + (e >> 3) * 16 + (e & 3);
            int gm = m0 + lm;
            int gn = n0 + lc;
            if (gm < p.B && gn < n_out) Y[ulong(gm) * ulong(n_out) + ulong(gn)] = cf[e] + sm_p[lm][lc];
        }
    }
}

kernel void mtl_nax_dflash2_gu_swiglu_q8(
    const device uchar* wg [[buffer(0)]],
    const device uchar* wu [[buffer(1)]],
    const device q8_1_blk* xq [[buffer(2)]],
    device q8_1_blk* out_q8 [[buffer(3)]],
    constant Df2GuParams& p [[buffer(4)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    ushort lane [[thread_index_in_simdgroup]],
    ushort sg [[simdgroup_index_in_threadgroup]]
) {
    int n0 = int(tgid.x) * 32;
    int m0 = int(tgid.y) * 16;
    if (n0 >= p.n_ff || m0 >= p.B) return;
    int nt = min(16, p.B - m0);
    int nblk = p.k_dim >> 5;
    int nblk_ff = p.n_ff >> 5;
    ulong rbytes = nax_q4_row_bytes(nblk);

    constexpr auto desc_set = matmul2d_descriptor(16, 32, 16, false, true, false, matmul2d_descriptor::mode::multiply);
    constexpr auto desc_acc = matmul2d_descriptor(16, 32, 16, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc_set, execution_simdgroup> op_set;
    matmul2d<desc_acc, execution_simdgroup> op_acc;
    auto ct_a = op_acc.template get_left_input_cooperative_tensor<int8_t, int8_t, int32_t>();
    auto ct_b = op_acc.template get_right_input_cooperative_tensor<int8_t, int8_t, int32_t>();
    auto acc = op_acc.template get_destination_cooperative_tensor<nax_unqual_t<decltype(ct_a)>, nax_unqual_t<decltype(ct_b)>, int32_t>();

    float cf[16];
    for (int e = 0; e < 16; ++e) cf[e] = 0.0f;

    short2 coord = nax_coord(lane);
    int cx = coord.x >> 2;
    const device uchar* wbase = (sg == 0) ? wg : wu;
    const device uchar* wptr[4];
    for (int q = 0; q < 4; ++q) {
        int col = min(n0 + int(coord.y) + (q & 1) * 8 + (q >> 1) * 16, p.n_ff - 1);
        wptr[q] = wbase + ulong(col) * rbytes;
    }
    const device half* dptr[8];
    for (int h = 0; h < 2; ++h) {
        for (int j = 0; j < 4; ++j) {
            int c = min(n0 + int(coord.x) + h * 16 + j, p.n_ff - 1);
            dptr[h * 4 + j] = reinterpret_cast<const device half*>(wbase + ulong(c) * rbytes + ulong(nblk) * 16ul);
        }
    }
    int mr0 = min(m0 + int(coord.y), p.B - 1);
    int mr1 = min(m0 + int(coord.y) + 8, p.B - 1);

    for (int b = 0; b < nblk; ++b) {
        uint wv[4];
        for (int q = 0; q < 4; ++q) {
            wv[q] = *reinterpret_cast<const device uint*>(wptr[q] + ulong(b) * 16ul + ulong(cx) * 4ul);
        }
        for (int q = 0; q < 4; ++q) {
            char4 s = char4(as_type<uchar4>(wv[q] & 0x0f0f0f0fu)) - char4(8);
            int pb = (q >> 1) * 8 + (q & 1) * 4;
            ct_b[pb + 0] = s.x; ct_b[pb + 1] = s.y; ct_b[pb + 2] = s.z; ct_b[pb + 3] = s.w;
        }
        const device q8_1_blk& xb0 = xq[ulong(mr0) * ulong(nblk) + ulong(b)];
        const device q8_1_blk& xb1 = xq[ulong(mr1) * ulong(nblk) + ulong(b)];
        float sa[2] = {xb0.d, xb1.d};
        char4 q0 = xb0.q[cx], q1 = xb1.q[cx];
        ct_a[0] = q0.x; ct_a[1] = q0.y; ct_a[2] = q0.z; ct_a[3] = q0.w;
        ct_a[4] = q1.x; ct_a[5] = q1.y; ct_a[6] = q1.z; ct_a[7] = q1.w;
        op_set.run(ct_a, ct_b, acc);

        for (int q = 0; q < 4; ++q) {
            char4 s = char4(as_type<uchar4>((wv[q] >> 4) & 0x0f0f0f0fu)) - char4(8);
            int pb = (q >> 1) * 8 + (q & 1) * 4;
            ct_b[pb + 0] = s.x; ct_b[pb + 1] = s.y; ct_b[pb + 2] = s.z; ct_b[pb + 3] = s.w;
        }
        char4 q0h = xb0.q[4 + cx], q1h = xb1.q[4 + cx];
        ct_a[0] = q0h.x; ct_a[1] = q0h.y; ct_a[2] = q0h.z; ct_a[3] = q0h.w;
        ct_a[4] = q1h.x; ct_a[5] = q1h.y; ct_a[6] = q1h.z; ct_a[7] = q1h.w;
        op_acc.run(ct_a, ct_b, acc);

        float dw[8];
        for (int j = 0; j < 8; ++j) dw[j] = float(dptr[j][b]);
        for (int e = 0; e < 16; ++e) {
            int r = (e & 7) >> 2;
            int col_i = (e >> 3) * 4 + (e & 3);
            cf[e] = fma(sa[r] * dw[col_i], float(acc[e]), cf[e]);
        }
    }

    threadgroup float sm_g[16][32];
    if (sg == 0) {
        for (int e = 0; e < 16; ++e) {
            int lm = int(coord.y) + ((e & 7) >> 2) * 8;
            int lc = int(coord.x) + (e >> 3) * 16 + (e & 3);
            sm_g[lm][lc] = cf[e];
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 1) {
        for (int e = 0; e < 16; ++e) {
            int lm = int(coord.y) + ((e & 7) >> 2) * 8;
            int lc = int(coord.x) + (e >> 3) * 16 + (e & 3);
            float g = sm_g[lm][lc];
            float u = cf[e];
            sm_g[lm][lc] = (g / (1.0f + exp(-g))) * u;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (int m = int(sg); m < nt; m += 2) {
        device q8_1_blk* dst = out_q8 + ulong(m0 + m) * ulong(nblk_ff) + ulong(tgid.x);
        nax_store_q8_1_from_simd(sm_g[m][lane], lane, dst);
    }
}

kernel void mtl_nax_dflash2_proj_conv_add_q4(
    const device uchar* W [[buffer(0)]],
    const device q8_1_blk* xq [[buffer(1)]],
    const device float* dynamic [[buffer(2)]],
    const device float* base_kernel [[buffer(3)]],
    device float* x_inout [[buffer(4)]],
    constant Df2ProjConvAddParams& p [[buffer(5)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    ushort lane [[thread_index_in_simdgroup]],
    ushort sg [[simdgroup_index_in_threadgroup]]
) {
    int n0 = int(tgid.x) * 32;
    int m0 = int(tgid.y) * 8;
    int nt = min(8, p.B - m0);
    if (n0 >= p.n_embd || nt <= 0) return;

    float cf[16];
    nax_q4_i8_b16_split2(W, xq, n0, p.n_embd, p.k_dim >> 5, m0, m0 + nt, lane, sg, cf);

    threadgroup float sm_c[8][32];
    short2 coord = nax_coord(lane);
    if (sg == 1) {
        for (int e = 0; e < 16; ++e) {
            int lm = int(coord.y) + ((e & 7) >> 2) * 8;
            int lc = int(coord.x) + (e >> 3) * 16 + (e & 3);
            if (lm < 8) sm_c[lm][lc] = cf[e];
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0) {
        for (int e = 0; e < 16; ++e) {
            int lm = int(coord.y) + ((e & 7) >> 2) * 8;
            int lc = int(coord.x) + (e >> 3) * 16 + (e & 3);
            if (lm < 8) sm_c[lm][lc] += cf[e];
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sg == 0) {
        int row = n0 + int(lane);
        if (row < p.n_embd) {
            int n_groups = p.n_embd / p.group_size;
            int g = row / p.group_size;
            const device float* base_s = base_kernel + ulong(p.side * 2 * p.n_embd);
            float b0 = base_s[row];
            float b1 = base_s[p.n_embd + row];
            for (int m = 0; m < nt; ++m) {
                int gm = m0 + m;
                const device float* dyn_t = dynamic + ulong(gm) * ulong(4 * n_groups) + ulong(p.side * 2 * n_groups);
                float w0 = b0 + dyn_t[g];
                float w1 = b1 + dyn_t[n_groups + g];
                float v0 = sm_c[m][lane];
                float v1 = (m > 0) ? sm_c[m - 1][lane] : 0.0f;
                x_inout[ulong(gm) * ulong(p.n_embd) + ulong(row)] += w0 * v0 + w1 * v1;
            }
        }
    }
}

kernel void mtl_nax_gemm_f16_bias(
    const device half* W [[buffer(0)]],
    const device float* bias [[buffer(1)]],
    const device float* X [[buffer(2)]],
    device float* Y [[buffer(3)]],
    constant VisGemmParams& p [[buffer(4)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    int n0 = int(tgid.x) * 64;
    int m0 = int(tgid.y) * 32;
    if (m0 >= p.B || n0 >= p.N) return;

    threadgroup half smA[32][32];
    threadgroup half smB[64][32];

    tensor<threadgroup half, dextents<int, 2>, tensor_inline> tA(&smA[0][0], dextents<int, 2>(32, 32), array<int, 2>{1, 32});
    tensor<threadgroup half, dextents<int, 2>, tensor_inline> tB(&smB[0][0], dextents<int, 2>(32, 64), array<int, 2>{1, 32});
    constexpr auto desc = matmul2d_descriptor(32, 64, 32, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroups<4>> op;
    auto acc = op.template get_destination_cooperative_tensor<nax_unqual_t<decltype(tA)>, nax_unqual_t<decltype(tB)>, float>();
    for (ushort e = 0; e < acc.get_capacity(); ++e) acc[e] = 0.0f;

    for (int k0 = 0; k0 < p.K; k0 += 32) {
        for (int idx = int(tid); idx < 32 * 32; idx += 128) {
            int r = idx >> 5;
            int c = idx & 31;
            int gm = m0 + r;
            int gk = k0 + c;
            smA[r][c] = (gm < p.B && gk < p.K) ? half(clamp(X[ulong(gm) * ulong(p.K) + ulong(gk)], -65500.0f, 65500.0f)) : half(0.0h);
        }
        for (int idx = int(tid); idx < 64 * 32; idx += 128) {
            int r = idx >> 5;
            int c = idx & 31;
            int gn = n0 + r;
            int gk = k0 + c;
            smB[r][c] = (gn < p.N && gk < p.K) ? W[ulong(gn) * ulong(p.K) + ulong(gk)] : half(0.0h);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        op.run(tA, tB, acc);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    for (ushort e = 0; e < acc.get_capacity(); ++e) {
        if (!acc.is_valid_element(e)) continue;
        auto idx = acc.get_multidimensional_index(e);
        int gn = n0 + int(idx[0]);
        int gm = m0 + int(idx[1]);
        if (gm < p.B && gn < p.N) {
            float bv = p.has_bias ? bias[gn] : 0.0f;
            Y[ulong(gm) * ulong(p.N) + ulong(gn)] = float(acc[e]) + bv;
        }
    }
}

struct AttnUniParams {
    int n_head;
    int n_head_kv;
    int dh;
    int d_rel;
    int rel_extent;
    int swa_window;
    int is_swa;
    int max_ctx;
    int B;
    int has_gate;
    int is_q8kv;
    int out_q8;
    int is_multi;
};

kernel void mtl_nax_attn_prefill(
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
    uint tid [[thread_index_in_threadgroup]]
) {
    int h = int(tgid.x);
    int bt0 = int(tgid.y) * 32;
    if (h >= p.n_head || bt0 >= p.B) return;
    int nt = min(32, p.B - bt0);
    int kv_h = h / (p.n_head / p.n_head_kv);
    int q_dim = p.n_head * 128;
    int r_dim = p.n_head * p.d_rel;
    constexpr float kLog2E = 1.44269504f;
    float q_scale = rsqrt(128.0f) * kLog2E;

    int pos0 = *d_pos0;
    int p0 = pos0 + bt0;
    int p_last = pos0 + bt0 + nt - 1;
    int t_start = p.is_swa ? max(0, p0 - p.swa_window + 1) : 0;
    int t_end = p_last + 1;
    ulong head_slot_base = ulong(kv_h) * ulong(p.max_ctx);

    alignas(16) threadgroup half q_tg[32 * 128];
    alignas(16) threadgroup half kv_tg[32 * 128];
    alignas(16) threadgroup float s_tg[32 * 32];
    alignas(16) threadgroup half p_tg[32 * 32];
    threadgroup float row_sum[32];
    threadgroup float prev_scale[32];
    threadgroup uint tg_rescale;

    for (int idx = int(tid); idx < 32 * 32; idx += 128) {
        int qr = idx >> 5;
        int c4 = idx & 31;
        if (qr < nt) {
            float4 qv = reinterpret_cast<const device float4*>(Q + ulong(bt0 + qr) * ulong(q_dim) + ulong(h) * 128ul)[c4] * q_scale;
            reinterpret_cast<threadgroup half4*>(q_tg + qr * 128)[c4] = half4(qv);
        } else {
            reinterpret_cast<threadgroup half4*>(q_tg + qr * 128)[c4] = half4(0.0h);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    tensor<threadgroup half, dextents<int, 2>, tensor_inline> tQ(&q_tg[0], dextents<int, 2>(128, 32), array<int, 2>{1, 128});
    tensor<threadgroup half, dextents<int, 2>, tensor_inline> tK(&kv_tg[0], dextents<int, 2>(128, 32), array<int, 2>{1, 128});
    tensor<threadgroup float, dextents<int, 2>, tensor_inline> tS(&s_tg[0], dextents<int, 2>(32, 32), array<int, 2>{1, 32});
    tensor<threadgroup half, dextents<int, 2>, tensor_inline> tP(&p_tg[0], dextents<int, 2>(32, 32), array<int, 2>{1, 32});
    tensor<threadgroup half, dextents<int, 2>, tensor_inline> tV(&kv_tg[0], dextents<int, 2>(128, 32), array<int, 2>{1, 128});

    constexpr auto qk_desc = matmul2d_descriptor(32, 32, 128, false, true, false);
    constexpr auto pv_desc = matmul2d_descriptor(32, 128, 32, false, false, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<qk_desc, execution_simdgroups<4>> qk_op;
    matmul2d<pv_desc, execution_simdgroups<4>> pv_op;
    auto running = pv_op.template get_destination_cooperative_tensor<nax_unqual_t<decltype(tP)>, nax_unqual_t<decltype(tV)>, float>();
    for (ushort e = 0; e < running.get_capacity(); ++e) {
        if (running.is_valid_element(e)) running[e] = 0.0f;
    }

    const ushort row = ushort(tid >> 2);
    const ushort part = ushort(tid & 3u);
    float running_max = 0.0f;
    float running_sum = 1.0f;
    int q_pos = p0 + int(row);
    float sink_r = ((int(row) < nt) ? sinks[ulong(bt0 + int(row)) * ulong(p.n_head) + ulong(h)] : 0.0f) * kLog2E;
    float4 rv0(0.0f), rv1(0.0f), rv2(0.0f), rv3(0.0f);
    if (int(row) < nt && p.d_rel == 16) {
        const device float4* rr4 = reinterpret_cast<const device float4*>(R + ulong(bt0 + int(row)) * ulong(r_dim) + ulong(h) * 16ul);
        rv0 = rr4[0] * kLog2E; rv1 = rr4[1] * kLog2E; rv2 = rr4[2] * kLog2E; rv3 = rr4[3] * kLog2E;
    }
    const threadgroup float4* row_scores = reinterpret_cast<const threadgroup float4*>(s_tg + int(row) * 32);
    threadgroup half4* row_probs = reinterpret_cast<threadgroup half4*>(p_tg + int(row) * 32);

    const device char4* kc4 = reinterpret_cast<const device char4*>(k_cache) + head_slot_base * 32ul;
    const device char4* vc4 = reinterpret_cast<const device char4*>(v_cache) + head_slot_base * 32ul;
    const device half4* kh4 = reinterpret_cast<const device half4*>(k_cache) + head_slot_base * 32ul;
    const device half4* vh4 = reinterpret_cast<const device half4*>(v_cache) + head_slot_base * 32ul;
    const device half* ks_base = k_scale + head_slot_base;
    const device half* vs_base = v_scale + head_slot_base;

    if (p.is_q8kv) {
        for (int t0 = t_start; t0 < t_end; t0 += 32) {
            for (int idx = int(tid); idx < 32 * 32; idx += 128) {
                int kr = idx >> 5;
                int c4 = idx & 31;
                int tk = t0 + kr;
                if (tk < t_end) {
                    int slot = p.is_swa ? (tk % p.max_ctx) : tk;
                    half ks = ks_base[slot];
                    reinterpret_cast<threadgroup half4*>(kv_tg + kr * 128)[c4] = half4(kc4[ulong(slot) * 32ul + ulong(c4)]) * ks;
                } else {
                    reinterpret_cast<threadgroup half4*>(kv_tg + kr * 128)[c4] = half4(0.0h);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            auto scores = qk_op.template get_destination_cooperative_tensor<nax_unqual_t<decltype(tQ)>, nax_unqual_t<decltype(tK)>, float>();
            qk_op.run(tQ, tK, scores);
            scores.store(tS);
            threadgroup_barrier(mem_flags::mem_threadgroup);

            float logits[8];
            float tile_max = -INFINITY;
            bool no_rel = (p0 - (t0 + 31) >= p.rel_extent);
            bool full_valid = (nt == 32 && t0 + 31 <= p0 && (!p.is_swa || (p_last - t0) < p.swa_window));
            if (full_valid && no_rel) {
                for (int r = 0; r < 2; ++r) {
                    float4 sc = row_scores[r * 4 + int(part)] - sink_r;
                    logits[r * 4 + 0] = sc.x; logits[r * 4 + 1] = sc.y;
                    logits[r * 4 + 2] = sc.z; logits[r * 4 + 3] = sc.w;
                    tile_max = fmax(tile_max, fmax(fmax(sc.x, sc.y), fmax(sc.z, sc.w)));
                }
            } else {
                for (int r = 0; r < 2; ++r) {
                    int run = r * 4 + int(part);
                    float4 sc = row_scores[run];
                    for (int j = 0; j < 4; ++j) {
                        int col = run * 4 + j;
                        int tk = t0 + col;
                        int dist = q_pos - tk;
                        float val = -INFINITY;
                        if (int(row) < nt && tk < t_end && dist >= 0 && (!p.is_swa || dist < p.swa_window)) {
                            float rb = 0.0f;
                            if (!no_rel && dist < p.rel_extent && p.d_rel == 16) {
                                const device float4* rb4 = reinterpret_cast<const device float4*>(rel_bias + ulong(dist) * 16ul);
                                rb = dot(rv0, rb4[0]) + dot(rv1, rb4[1]) + dot(rv2, rb4[2]) + dot(rv3, rb4[3]);
                            } else if (!no_rel && dist < p.rel_extent) {
                                const device float* rrow = R + ulong(bt0 + int(row)) * ulong(r_dim) + ulong(h) * ulong(p.d_rel);
                                const device float* rbp = rel_bias + ulong(dist) * ulong(p.d_rel);
                                for (int rd = 0; rd < p.d_rel; ++rd) rb += rrow[rd] * rbp[rd];
                                rb *= kLog2E;
                            }
                            val = sc[j] + rb - sink_r;
                        }
                        logits[r * 4 + j] = val;
                        tile_max = fmax(tile_max, val);
                    }
                }
            }
            tile_max = fmax(tile_max, simd_shuffle_xor(tile_max, 1u));
            tile_max = fmax(tile_max, simd_shuffle_xor(tile_max, 2u));
            float next_max = fmax(running_max, tile_max);
            float scale = exp2(running_max - next_max);
            float tile_sum = 0.0f;
            for (int r = 0; r < 2; ++r) {
                float4 ex(
                    exp2(logits[r * 4 + 0] - next_max),
                    exp2(logits[r * 4 + 1] - next_max),
                    exp2(logits[r * 4 + 2] - next_max),
                    exp2(logits[r * 4 + 3] - next_max)
                );
                tile_sum += (ex.x + ex.y) + (ex.z + ex.w);
                row_probs[r * 4 + int(part)] = half4(ex);
            }
            tile_sum += simd_shuffle_xor(tile_sum, 1u);
            tile_sum += simd_shuffle_xor(tile_sum, 2u);
            running_sum = running_sum * scale + tile_sum;
            running_max = next_max;
            if (tid == 0) tg_rescale = 0u;
            if (part == 0u) {
                prev_scale[row] = scale;
                row_sum[row] = running_sum;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (part == 0u && scale != 1.0f) tg_rescale = 1u;

            for (int idx = int(tid); idx < 32 * 32; idx += 128) {
                int kr = idx >> 5;
                int c4 = idx & 31;
                int tk = t0 + kr;
                if (tk < t_end) {
                    int slot = p.is_swa ? (tk % p.max_ctx) : tk;
                    half vs = vs_base[slot];
                    reinterpret_cast<threadgroup half4*>(kv_tg + kr * 128)[c4] = half4(vc4[ulong(slot) * 32ul + ulong(c4)]) * vs;
                } else {
                    reinterpret_cast<threadgroup half4*>(kv_tg + kr * 128)[c4] = half4(0.0h);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            if (tg_rescale != 0u) {
                for (ushort e = 0; e < running.get_capacity(); ++e) {
                    if (!running.is_valid_element(e)) continue;
                    auto idx = running.get_multidimensional_index(e);
                    running[e] *= prev_scale[idx[1]];
                }
            }
            pv_op.run(tP, tV, running);
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    } else {
        device half* kh_raw = const_cast<device half*>(reinterpret_cast<const device half*>(k_cache)) + head_slot_base * 128ul;
        device half* vh_raw = const_cast<device half*>(reinterpret_cast<const device half*>(v_cache)) + head_slot_base * 128ul;
        for (int t0 = t_start; t0 < t_end; t0 += 32) {
            int slot0 = p.is_swa ? (t0 % p.max_ctx) : t0;
            bool direct = (t0 + 32 <= t_end) && (!p.is_swa || slot0 + 32 <= p.max_ctx);
            if (direct) {
                tensor<device half, dextents<int, 2>, tensor_inline> dK(kh_raw + ulong(slot0) * 128ul, dextents<int, 2>(128, 32), array<int, 2>{1, 128});
                auto scores = qk_op.template get_destination_cooperative_tensor<nax_unqual_t<decltype(tQ)>, nax_unqual_t<decltype(dK)>, float>();
                qk_op.run(tQ, dK, scores);
                scores.store(tS);
            } else {
                for (int idx = int(tid); idx < 32 * 32; idx += 128) {
                    int kr = idx >> 5;
                    int c4 = idx & 31;
                    int tk = t0 + kr;
                    if (tk < t_end) {
                        int slot = p.is_swa ? (tk % p.max_ctx) : tk;
                        reinterpret_cast<threadgroup half4*>(kv_tg + kr * 128)[c4] = kh4[ulong(slot) * 32ul + ulong(c4)];
                    } else {
                        reinterpret_cast<threadgroup half4*>(kv_tg + kr * 128)[c4] = half4(0.0h);
                    }
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                auto scores = qk_op.template get_destination_cooperative_tensor<nax_unqual_t<decltype(tQ)>, nax_unqual_t<decltype(tK)>, float>();
                qk_op.run(tQ, tK, scores);
                scores.store(tS);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            float logits[8];
            float tile_max = -INFINITY;
            bool no_rel = (p0 - (t0 + 31) >= p.rel_extent);
            bool full_valid = (nt == 32 && t0 + 31 <= p0 && (!p.is_swa || (p_last - t0) < p.swa_window));
            if (full_valid && no_rel) {
                for (int r = 0; r < 2; ++r) {
                    float4 sc = row_scores[r * 4 + int(part)] - sink_r;
                    logits[r * 4 + 0] = sc.x; logits[r * 4 + 1] = sc.y;
                    logits[r * 4 + 2] = sc.z; logits[r * 4 + 3] = sc.w;
                    tile_max = fmax(tile_max, fmax(fmax(sc.x, sc.y), fmax(sc.z, sc.w)));
                }
            } else {
                for (int r = 0; r < 2; ++r) {
                    int run = r * 4 + int(part);
                    float4 sc = row_scores[run];
                    for (int j = 0; j < 4; ++j) {
                        int col = run * 4 + j;
                        int tk = t0 + col;
                        int dist = q_pos - tk;
                        float val = -INFINITY;
                        if (int(row) < nt && tk < t_end && dist >= 0 && (!p.is_swa || dist < p.swa_window)) {
                            float rb = 0.0f;
                            if (!no_rel && dist < p.rel_extent && p.d_rel == 16) {
                                const device float4* rb4 = reinterpret_cast<const device float4*>(rel_bias + ulong(dist) * 16ul);
                                rb = dot(rv0, rb4[0]) + dot(rv1, rb4[1]) + dot(rv2, rb4[2]) + dot(rv3, rb4[3]);
                            } else if (!no_rel && dist < p.rel_extent) {
                                const device float* rrow = R + ulong(bt0 + int(row)) * ulong(r_dim) + ulong(h) * ulong(p.d_rel);
                                const device float* rbp = rel_bias + ulong(dist) * ulong(p.d_rel);
                                for (int rd = 0; rd < p.d_rel; ++rd) rb += rrow[rd] * rbp[rd];
                                rb *= kLog2E;
                            }
                            val = sc[j] + rb - sink_r;
                        }
                        logits[r * 4 + j] = val;
                        tile_max = fmax(tile_max, val);
                    }
                }
            }
            tile_max = fmax(tile_max, simd_shuffle_xor(tile_max, 1u));
            tile_max = fmax(tile_max, simd_shuffle_xor(tile_max, 2u));
            float next_max = fmax(running_max, tile_max);
            float scale = exp2(running_max - next_max);
            float tile_sum = 0.0f;
            for (int r = 0; r < 2; ++r) {
                float4 ex(
                    exp2(logits[r * 4 + 0] - next_max),
                    exp2(logits[r * 4 + 1] - next_max),
                    exp2(logits[r * 4 + 2] - next_max),
                    exp2(logits[r * 4 + 3] - next_max)
                );
                tile_sum += (ex.x + ex.y) + (ex.z + ex.w);
                row_probs[r * 4 + int(part)] = half4(ex);
            }
            tile_sum += simd_shuffle_xor(tile_sum, 1u);
            tile_sum += simd_shuffle_xor(tile_sum, 2u);
            running_sum = running_sum * scale + tile_sum;
            running_max = next_max;
            if (tid == 0) tg_rescale = 0u;
            if (part == 0u) {
                prev_scale[row] = scale;
                row_sum[row] = running_sum;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (part == 0u && scale != 1.0f) tg_rescale = 1u;

            if (direct) {
                threadgroup_barrier(mem_flags::mem_threadgroup);
                if (tg_rescale != 0u) {
                    for (ushort e = 0; e < running.get_capacity(); ++e) {
                        if (!running.is_valid_element(e)) continue;
                        auto idx = running.get_multidimensional_index(e);
                        running[e] *= prev_scale[idx[1]];
                    }
                }
                tensor<device half, dextents<int, 2>, tensor_inline> dV(vh_raw + ulong(slot0) * 128ul, dextents<int, 2>(128, 32), array<int, 2>{1, 128});
                pv_op.run(tP, dV, running);
            } else {
                for (int idx = int(tid); idx < 32 * 32; idx += 128) {
                    int kr = idx >> 5;
                    int c4 = idx & 31;
                    int tk = t0 + kr;
                    if (tk < t_end) {
                        int slot = p.is_swa ? (tk % p.max_ctx) : tk;
                        reinterpret_cast<threadgroup half4*>(kv_tg + kr * 128)[c4] = vh4[ulong(slot) * 32ul + ulong(c4)];
                    } else {
                        reinterpret_cast<threadgroup half4*>(kv_tg + kr * 128)[c4] = half4(0.0h);
                    }
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                if (tg_rescale != 0u) {
                    for (ushort e = 0; e < running.get_capacity(); ++e) {
                        if (!running.is_valid_element(e)) continue;
                        auto idx = running.get_multidimensional_index(e);
                        running[e] *= prev_scale[idx[1]];
                    }
                }
                pv_op.run(tP, tV, running);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    if (p.out_q8 == 2) {
        device half* oh = reinterpret_cast<device half*>(out_buf);
        for (ushort e = 0; e < running.get_capacity(); ++e) {
            if (!running.is_valid_element(e)) continue;
            auto idx = running.get_multidimensional_index(e);
            int d = int(idx[0]);
            int qr = int(idx[1]);
            if (qr < nt) {
                float v = running[e] / row_sum[qr];
                if (p.has_gate) {
                    float g = gate[ulong(bt0 + qr) * ulong(q_dim) + ulong(h) * 128ul + ulong(d)];
                    v /= (1.0f + fast::exp(-g));
                }
                oh[ulong(bt0 + qr) * ulong(q_dim) + ulong(h) * 128ul + ulong(d)] = half(v);
            }
        }
    } else if (p.out_q8 == 1) {
        for (ushort e = 0; e < running.get_capacity(); ++e) {
            if (!running.is_valid_element(e)) continue;
            auto idx = running.get_multidimensional_index(e);
            int d = int(idx[0]);
            int qr = int(idx[1]);
            if (qr < nt) {
                float v = running[e] / row_sum[qr];
                if (p.has_gate) {
                    float g = gate[ulong(bt0 + qr) * ulong(q_dim) + ulong(h) * 128ul + ulong(d)];
                    v /= (1.0f + exp(-g));
                }
                kv_tg[qr * 128 + d] = half(v);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        uint sg = tid >> 5;
        uint lane = tid & 31u;
        int nblk = q_dim >> 5;
        for (int qr = int(sg); qr < nt; qr += 4) {
            device q8_1_blk* dst = reinterpret_cast<device q8_1_blk*>(out_buf) + ulong(bt0 + qr) * ulong(nblk) + ulong(h) * 4ul;
            nax_store_q8_1_from_simd(float(kv_tg[qr * 128 + int(lane)]), lane, dst + 0);
            nax_store_q8_1_from_simd(float(kv_tg[qr * 128 + int(lane) + 32]), lane, dst + 1);
            nax_store_q8_1_from_simd(float(kv_tg[qr * 128 + int(lane) + 64]), lane, dst + 2);
            nax_store_q8_1_from_simd(float(kv_tg[qr * 128 + int(lane) + 96]), lane, dst + 3);
        }
    } else {
        for (ushort e = 0; e < running.get_capacity(); ++e) {
            if (!running.is_valid_element(e)) continue;
            auto idx = running.get_multidimensional_index(e);
            int d = int(idx[0]);
            int qr = int(idx[1]);
            if (qr < nt) {
                float v = running[e] / row_sum[qr];
                if (p.has_gate) {
                    float g = gate[ulong(bt0 + qr) * ulong(q_dim) + ulong(h) * 128ul + ulong(d)];
                    v /= (1.0f + exp(-g));
                }
                reinterpret_cast<device float*>(out_buf)[ulong(bt0 + qr) * ulong(q_dim) + ulong(h) * 128ul + ulong(d)] = v;
            }
        }
    }
}

kernel void mtl_nax_moe_gu_prefill_i8(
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
    uint3 n_tgs [[threadgroups_per_grid]],
    ushort lane [[thread_index_in_simdgroup]],
    ushort sg [[simdgroup_index_in_threadgroup]]
) {
    int exp_id = exp_counts[128 + int(tgid.y)];
    if (exp_id < 0) return;
    int cnt = exp_counts[exp_id];
    int z_id = int(tgid.z);
    int nz = int(n_tgs.z);
    if (cnt == 0 || z_id * 32 >= cnt) return;
    int off0 = exp_offsets[exp_id];

    int row_base = int(tgid.x) * 32;
    int nblk_k = p.k >> 5;
    int nblk_ff = p.n_ff >> 5;
    float sc = p.has_scales ? scales[exp_id] : 1.0f;
    ulong rbytes = nax_q4_row_bytes(nblk_k);
    ulong exp_bytes = ulong(2 * p.n_ff) * rbytes;
    const device uchar* base = W + ulong(exp_id) * exp_bytes;

    threadgroup int sm_tids[32];
    threadgroup int sm_sids[32];
    threadgroup float sm_g[32][32];
    uint tid = uint(sg) * 32u + uint(lane);

    constexpr auto desc_set = matmul2d_descriptor(16, 32, 16, false, true, false, matmul2d_descriptor::mode::multiply);
    constexpr auto desc_acc = matmul2d_descriptor(16, 32, 16, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc_set, execution_simdgroup> op_set;
    matmul2d<desc_acc, execution_simdgroup> op_acc;
    auto ct_a = op_acc.template get_left_input_cooperative_tensor<int8_t, int8_t, int32_t>();
    auto ct_b = op_acc.template get_right_input_cooperative_tensor<int8_t, int8_t, int32_t>();
    auto acc0 = op_acc.template get_destination_cooperative_tensor<nax_unqual_t<decltype(ct_a)>, nax_unqual_t<decltype(ct_b)>, int32_t>();
    auto acc1 = op_acc.template get_destination_cooperative_tensor<nax_unqual_t<decltype(ct_a)>, nax_unqual_t<decltype(ct_b)>, int32_t>();

    short2 coord = nax_coord(lane);
    int cx = coord.x >> 2;
    const device uchar* wbase = (sg == 0) ? base : (base + ulong(p.n_ff) * rbytes);

    const device uchar* wptr[4];
    #pragma unroll
    for (int q = 0; q < 4; ++q) {
        int col = min(row_base + int(coord.y) + (q & 1) * 8 + (q >> 1) * 16, p.n_ff - 1);
        wptr[q] = wbase + ulong(col) * rbytes;
    }
    const device half* dptr[8];
    #pragma unroll
    for (int h = 0; h < 2; ++h) {
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            int c = min(row_base + int(coord.x) + h * 16 + j, p.n_ff - 1);
            dptr[h * 4 + j] = reinterpret_cast<const device half*>(wbase + ulong(c) * rbytes + ulong(nblk_k) * 16ul);
        }
    }

    for (int t0 = z_id * 32; t0 < cnt; t0 += nz * 32) {
        int nt = min(32, cnt - t0);
        bool has_second = (nt > 16);
        if (int(tid) < nt) {
            sm_tids[tid] = tok_sorted[off0 + t0 + int(tid)];
            sm_sids[tid] = slot_sorted[off0 + t0 + int(tid)];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        float cf0[16], cf1[16];
        #pragma unroll
        for (int e = 0; e < 16; ++e) { cf0[e] = 0.0f; cf1[e] = 0.0f; }

        int mr0 = sm_tids[min(int(coord.y), nt - 1)];
        int mr1 = sm_tids[min(int(coord.y) + 8, nt - 1)];
        int mr2 = sm_tids[min(int(coord.y) + 16, nt - 1)];
        int mr3 = sm_tids[min(int(coord.y) + 24, nt - 1)];

        for (int b = 0; b < nblk_k; ++b) {
            uint wv[4];
            #pragma unroll
            for (int q = 0; q < 4; ++q) {
                wv[q] = *reinterpret_cast<const device uint*>(wptr[q] + ulong(b) * 16ul + ulong(cx) * 4ul);
            }
            #pragma unroll
            for (int q = 0; q < 4; ++q) {
                char4 s = char4(as_type<uchar4>(wv[q] & 0x0f0f0f0fu)) - char4(8);
                int pb = (q >> 1) * 8 + (q & 1) * 4;
                ct_b[pb + 0] = s.x; ct_b[pb + 1] = s.y; ct_b[pb + 2] = s.z; ct_b[pb + 3] = s.w;
            }
            const device q8_1_blk& xb0 = xq[ulong(mr0) * ulong(nblk_k) + ulong(b)];
            const device q8_1_blk& xb1 = xq[ulong(mr1) * ulong(nblk_k) + ulong(b)];
            float sa0[2] = {xb0.d, xb1.d};
            char4 q0 = xb0.q[cx], q1 = xb1.q[cx];
            ct_a[0] = q0.x; ct_a[1] = q0.y; ct_a[2] = q0.z; ct_a[3] = q0.w;
            ct_a[4] = q1.x; ct_a[5] = q1.y; ct_a[6] = q1.z; ct_a[7] = q1.w;
            op_set.run(ct_a, ct_b, acc0);
            float sa1[2] = {0.0f, 0.0f};
            if (has_second) {
                const device q8_1_blk& xb2 = xq[ulong(mr2) * ulong(nblk_k) + ulong(b)];
                const device q8_1_blk& xb3 = xq[ulong(mr3) * ulong(nblk_k) + ulong(b)];
                sa1[0] = xb2.d; sa1[1] = xb3.d;
                char4 q2 = xb2.q[cx], q3 = xb3.q[cx];
                ct_a[0] = q2.x; ct_a[1] = q2.y; ct_a[2] = q2.z; ct_a[3] = q2.w;
                ct_a[4] = q3.x; ct_a[5] = q3.y; ct_a[6] = q3.z; ct_a[7] = q3.w;
                op_set.run(ct_a, ct_b, acc1);
            }

            #pragma unroll
            for (int q = 0; q < 4; ++q) {
                char4 s = char4(as_type<uchar4>((wv[q] >> 4) & 0x0f0f0f0fu)) - char4(8);
                int pb = (q >> 1) * 8 + (q & 1) * 4;
                ct_b[pb + 0] = s.x; ct_b[pb + 1] = s.y; ct_b[pb + 2] = s.z; ct_b[pb + 3] = s.w;
            }
            char4 q0h = xb0.q[4 + cx], q1h = xb1.q[4 + cx];
            ct_a[0] = q0h.x; ct_a[1] = q0h.y; ct_a[2] = q0h.z; ct_a[3] = q0h.w;
            ct_a[4] = q1h.x; ct_a[5] = q1h.y; ct_a[6] = q1h.z; ct_a[7] = q1h.w;
            op_acc.run(ct_a, ct_b, acc0);
            if (has_second) {
                char4 q2h = xq[ulong(mr2) * ulong(nblk_k) + ulong(b)].q[4 + cx];
                char4 q3h = xq[ulong(mr3) * ulong(nblk_k) + ulong(b)].q[4 + cx];
                ct_a[0] = q2h.x; ct_a[1] = q2h.y; ct_a[2] = q2h.z; ct_a[3] = q2h.w;
                ct_a[4] = q3h.x; ct_a[5] = q3h.y; ct_a[6] = q3h.z; ct_a[7] = q3h.w;
                op_acc.run(ct_a, ct_b, acc1);
            }

            float dw[8];
            #pragma unroll
            for (int j = 0; j < 8; ++j) dw[j] = float(dptr[j][b]);
            #pragma unroll
            for (int e = 0; e < 16; ++e) {
                int r = (e & 7) >> 2;
                int col_i = (e >> 3) * 4 + (e & 3);
                cf0[e] = fma(sa0[r] * dw[col_i], float(acc0[e]), cf0[e]);
                if (has_second) cf1[e] = fma(sa1[r] * dw[col_i], float(acc1[e]), cf1[e]);
            }
        }

        if (sg == 0) {
            #pragma unroll
            for (int e = 0; e < 16; ++e) {
                int lm = int(coord.y) + ((e & 7) >> 2) * 8;
                int lc = int(coord.x) + (e >> 3) * 16 + (e & 3);
                sm_g[lm][lc] = cf0[e] * sc;
                if (has_second) sm_g[lm + 16][lc] = cf1[e] * sc;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg == 1) {
            #pragma unroll
            for (int e = 0; e < 16; ++e) {
                int lm = int(coord.y) + ((e & 7) >> 2) * 8;
                int lc = int(coord.x) + (e >> 3) * 16 + (e & 3);
                if (lm < nt) {
                    float val = nax_moe_situ(sm_g[lm][lc], cf0[e] * sc, p.beta, p.lb);
                    if (p.to_q8) sm_g[lm][lc] = val;
                    else if (row_base + lc < p.n_ff) {
                        reinterpret_cast<device float*>(out_buf)[(ulong(sm_tids[lm]) * ulong(p.n_used) + ulong(sm_sids[lm])) * ulong(p.n_ff) + ulong(row_base + lc)] = val;
                    }
                }
                int lm2 = lm + 16;
                if (has_second && lm2 < nt) {
                    float val = nax_moe_situ(sm_g[lm2][lc], cf1[e] * sc, p.beta, p.lb);
                    if (p.to_q8) sm_g[lm2][lc] = val;
                    else if (row_base + lc < p.n_ff) {
                        reinterpret_cast<device float*>(out_buf)[(ulong(sm_tids[lm2]) * ulong(p.n_used) + ulong(sm_sids[lm2])) * ulong(p.n_ff) + ulong(row_base + lc)] = val;
                    }
                }
            }
        }
        if (p.to_q8) {
            threadgroup_barrier(mem_flags::mem_threadgroup);
            for (int m = int(sg); m < nt; m += 2) {
                device q8_1_blk* dst = reinterpret_cast<device q8_1_blk*>(out_buf)
                    + (ulong(sm_tids[m]) * ulong(p.n_used) + ulong(sm_sids[m])) * ulong(nblk_ff) + ulong(tgid.x);
                nax_store_q8_1_from_simd(sm_g[m][lane], lane, dst);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

kernel void mtl_nax_moe_dn_prefill_i8(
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
    uint3 n_tgs [[threadgroups_per_grid]],
    ushort lane [[thread_index_in_simdgroup]],
    ushort sg [[simdgroup_index_in_threadgroup]]
) {
    int exp_id = exp_counts[128 + int(tgid.y)];
    if (exp_id < 0) return;
    int cnt = exp_counts[exp_id];
    int z_id = int(tgid.z);
    int nz = int(n_tgs.z);
    if (cnt == 0 || z_id * 32 >= cnt) return;
    int off0 = exp_offsets[exp_id];

    int row_base = int(tgid.x) * 32;
    if (row_base >= p.n_embd) return;
    int nblk_ff = p.n_ff >> 5;
    ulong rbytes = nax_q4_row_bytes(nblk_ff);
    ulong exp_bytes = ulong(p.n_embd) * rbytes;
    const device uchar* base = W + ulong(exp_id) * exp_bytes;

    threadgroup int sm_tids[32];
    threadgroup int sm_sids[32];
    threadgroup float sm_wts[32];
    threadgroup float sm_p[32][32];
    uint tid = uint(sg) * 32u + uint(lane);

    constexpr auto desc_set = matmul2d_descriptor(16, 32, 16, false, true, false, matmul2d_descriptor::mode::multiply);
    constexpr auto desc_acc = matmul2d_descriptor(16, 32, 16, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc_set, execution_simdgroup> op_set;
    matmul2d<desc_acc, execution_simdgroup> op_acc;
    auto ct_a = op_acc.template get_left_input_cooperative_tensor<int8_t, int8_t, int32_t>();
    auto ct_b = op_acc.template get_right_input_cooperative_tensor<int8_t, int8_t, int32_t>();
    auto acc0 = op_acc.template get_destination_cooperative_tensor<nax_unqual_t<decltype(ct_a)>, nax_unqual_t<decltype(ct_b)>, int32_t>();
    auto acc1 = op_acc.template get_destination_cooperative_tensor<nax_unqual_t<decltype(ct_a)>, nax_unqual_t<decltype(ct_b)>, int32_t>();

    short2 coord = nax_coord(lane);
    int cx = coord.x >> 2;
    const device uchar* wptr[4];
    #pragma unroll
    for (int q = 0; q < 4; ++q) {
        int col = min(row_base + int(coord.y) + (q & 1) * 8 + (q >> 1) * 16, p.n_embd - 1);
        wptr[q] = base + ulong(col) * rbytes;
    }
    const device half* dptr[8];
    #pragma unroll
    for (int h = 0; h < 2; ++h) {
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            int c = min(row_base + int(coord.x) + h * 16 + j, p.n_embd - 1);
            dptr[h * 4 + j] = reinterpret_cast<const device half*>(base + ulong(c) * rbytes + ulong(nblk_ff) * 16ul);
        }
    }

    for (int t0 = z_id * 32; t0 < cnt; t0 += nz * 32) {
        int nt = min(32, cnt - t0);
        bool has_second = (nt > 16);
        if (int(tid) < nt) {
            sm_tids[tid] = tok_sorted[off0 + t0 + int(tid)];
            sm_sids[tid] = slot_sorted[off0 + t0 + int(tid)];
            sm_wts[tid] = wt_sorted[off0 + t0 + int(tid)];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        float cf0[16], cf1[16];
        #pragma unroll
        for (int e = 0; e < 16; ++e) { cf0[e] = 0.0f; cf1[e] = 0.0f; }

        int i0 = min(int(coord.y), nt - 1);
        int i1 = min(int(coord.y) + 8, nt - 1);
        int i2 = min(int(coord.y) + 16, nt - 1);
        int i3 = min(int(coord.y) + 24, nt - 1);
        ulong a0 = (ulong(sm_tids[i0]) * ulong(p.n_used) + ulong(sm_sids[i0])) * ulong(nblk_ff);
        ulong a1 = (ulong(sm_tids[i1]) * ulong(p.n_used) + ulong(sm_sids[i1])) * ulong(nblk_ff);
        ulong a2 = (ulong(sm_tids[i2]) * ulong(p.n_used) + ulong(sm_sids[i2])) * ulong(nblk_ff);
        ulong a3 = (ulong(sm_tids[i3]) * ulong(p.n_used) + ulong(sm_sids[i3])) * ulong(nblk_ff);

        for (int b = int(sg); b < nblk_ff; b += 2) {
            uint wv[4];
            #pragma unroll
            for (int q = 0; q < 4; ++q) {
                wv[q] = *reinterpret_cast<const device uint*>(wptr[q] + ulong(b) * 16ul + ulong(cx) * 4ul);
            }
            #pragma unroll
            for (int q = 0; q < 4; ++q) {
                char4 s = char4(as_type<uchar4>(wv[q] & 0x0f0f0f0fu)) - char4(8);
                int pb = (q >> 1) * 8 + (q & 1) * 4;
                ct_b[pb + 0] = s.x; ct_b[pb + 1] = s.y; ct_b[pb + 2] = s.z; ct_b[pb + 3] = s.w;
            }
            const device q8_1_blk& xb0 = act_q[a0 + ulong(b)];
            const device q8_1_blk& xb1 = act_q[a1 + ulong(b)];
            float sa0[2] = {xb0.d, xb1.d};
            char4 q0 = xb0.q[cx], q1 = xb1.q[cx];
            ct_a[0] = q0.x; ct_a[1] = q0.y; ct_a[2] = q0.z; ct_a[3] = q0.w;
            ct_a[4] = q1.x; ct_a[5] = q1.y; ct_a[6] = q1.z; ct_a[7] = q1.w;
            op_set.run(ct_a, ct_b, acc0);
            float sa1[2] = {0.0f, 0.0f};
            if (has_second) {
                const device q8_1_blk& xb2 = act_q[a2 + ulong(b)];
                const device q8_1_blk& xb3 = act_q[a3 + ulong(b)];
                sa1[0] = xb2.d; sa1[1] = xb3.d;
                char4 q2 = xb2.q[cx], q3 = xb3.q[cx];
                ct_a[0] = q2.x; ct_a[1] = q2.y; ct_a[2] = q2.z; ct_a[3] = q2.w;
                ct_a[4] = q3.x; ct_a[5] = q3.y; ct_a[6] = q3.z; ct_a[7] = q3.w;
                op_set.run(ct_a, ct_b, acc1);
            }

            #pragma unroll
            for (int q = 0; q < 4; ++q) {
                char4 s = char4(as_type<uchar4>((wv[q] >> 4) & 0x0f0f0f0fu)) - char4(8);
                int pb = (q >> 1) * 8 + (q & 1) * 4;
                ct_b[pb + 0] = s.x; ct_b[pb + 1] = s.y; ct_b[pb + 2] = s.z; ct_b[pb + 3] = s.w;
            }
            char4 q0h = xb0.q[4 + cx], q1h = xb1.q[4 + cx];
            ct_a[0] = q0h.x; ct_a[1] = q0h.y; ct_a[2] = q0h.z; ct_a[3] = q0h.w;
            ct_a[4] = q1h.x; ct_a[5] = q1h.y; ct_a[6] = q1h.z; ct_a[7] = q1h.w;
            op_acc.run(ct_a, ct_b, acc0);
            if (has_second) {
                char4 q2h = act_q[a2 + ulong(b)].q[4 + cx];
                char4 q3h = act_q[a3 + ulong(b)].q[4 + cx];
                ct_a[0] = q2h.x; ct_a[1] = q2h.y; ct_a[2] = q2h.z; ct_a[3] = q2h.w;
                ct_a[4] = q3h.x; ct_a[5] = q3h.y; ct_a[6] = q3h.z; ct_a[7] = q3h.w;
                op_acc.run(ct_a, ct_b, acc1);
            }

            float dw[8];
            #pragma unroll
            for (int j = 0; j < 8; ++j) dw[j] = float(dptr[j][b]);
            #pragma unroll
            for (int e = 0; e < 16; ++e) {
                int r = (e & 7) >> 2;
                int col_i = (e >> 3) * 4 + (e & 3);
                cf0[e] = fma(sa0[r] * dw[col_i], float(acc0[e]), cf0[e]);
                if (has_second) cf1[e] = fma(sa1[r] * dw[col_i], float(acc1[e]), cf1[e]);
            }
        }

        if (sg == 1) {
            #pragma unroll
            for (int e = 0; e < 16; ++e) {
                int lm = int(coord.y) + ((e & 7) >> 2) * 8;
                int lc = int(coord.x) + (e >> 3) * 16 + (e & 3);
                sm_p[lm][lc] = cf0[e];
                if (has_second) sm_p[lm + 16][lc] = cf1[e];
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg == 0) {
            #pragma unroll
            for (int e = 0; e < 16; ++e) {
                int lm = int(coord.y) + ((e & 7) >> 2) * 8;
                int lc = int(coord.x) + (e >> 3) * 16 + (e & 3);
                int gn = row_base + lc;
                if (lm < nt && gn < p.n_embd) {
                    float val = (cf0[e] + sm_p[lm][lc]) * sm_wts[lm];
                    if (p.use_slots) y_out[(ulong(sm_tids[lm]) * ulong(p.n_used) + ulong(sm_sids[lm])) * ulong(p.n_embd) + ulong(gn)] = val;
                    else nax_atomic_add_f32(&y_out[ulong(sm_tids[lm]) * ulong(p.n_embd) + ulong(gn)], val);
                }
                int lm2 = lm + 16;
                if (has_second && lm2 < nt && gn < p.n_embd) {
                    float val = (cf1[e] + sm_p[lm2][lc]) * sm_wts[lm2];
                    if (p.use_slots) y_out[(ulong(sm_tids[lm2]) * ulong(p.n_used) + ulong(sm_sids[lm2])) * ulong(p.n_embd) + ulong(gn)] = val;
                    else nax_atomic_add_f32(&y_out[ulong(sm_tids[lm2]) * ulong(p.n_embd) + ulong(gn)], val);
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}
