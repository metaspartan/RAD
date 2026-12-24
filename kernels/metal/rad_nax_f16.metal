struct NaxF16CastParams { uint64_t n; };
struct NaxMoeGatherF16Params { int n_routes; int k; };
struct NaxLoopNormF16Params { int n_embd; int max_B; int B; };

inline uint2 nax_f16_walk16(uint at, uint gx, uint gy) {
    constexpr uint S = 16u;
    uint blk = at / (S * gx);
    uint h = min(S, gy - blk * S);
    uint i = at - blk * S * gx;
    return uint2(i / h, blk * S + i % h);
}

inline uint2 nax_f16_band2(uint at, uint gx, uint gy) {
    uint band_tiles = 2u * gy;
    uint first = (at / band_tiles) * 2u;
    uint width = min(2u, gx - first);
    uint j = at - first * gy;
    return uint2(first + (j % width), j / width);
}

static inline float qwen4_nax_lane_sum4(float a0, float a1, float a2, float a3, uint lane) {
    bool o1 = (lane & 1u) != 0u;
    float s01 = (o1 ? a1 : a0) + simd_shuffle_xor(o1 ? a0 : a1, 1u);
    float s23 = (o1 ? a3 : a2) + simd_shuffle_xor(o1 ? a2 : a3, 1u);
    bool o2 = (lane & 2u) != 0u;
    float s = (o2 ? s23 : s01) + simd_shuffle_xor(o2 ? s01 : s23, 2u);
    s += simd_shuffle_xor(s, 4u);
    s += simd_shuffle_xor(s, 8u);
    s += simd_shuffle_xor(s, 16u);
    return s;
}

static inline float qwen4_nax_lane_sum8(float a0, float a1, float a2, float a3, float a4, float a5, float a6, float a7, uint lane) {
    bool o1 = (lane & 1u) != 0u;
    float s01 = (o1 ? a1 : a0) + simd_shuffle_xor(o1 ? a0 : a1, 1u);
    float s23 = (o1 ? a3 : a2) + simd_shuffle_xor(o1 ? a2 : a3, 1u);
    float s45 = (o1 ? a5 : a4) + simd_shuffle_xor(o1 ? a4 : a5, 1u);
    float s67 = (o1 ? a7 : a6) + simd_shuffle_xor(o1 ? a6 : a7, 1u);
    bool o2 = (lane & 2u) != 0u;
    float s03 = (o2 ? s23 : s01) + simd_shuffle_xor(o2 ? s01 : s23, 2u);
    float s47 = (o2 ? s67 : s45) + simd_shuffle_xor(o2 ? s45 : s67, 2u);
    bool o4 = (lane & 4u) != 0u;
    float s = (o4 ? s47 : s03) + simd_shuffle_xor(o4 ? s03 : s47, 4u);
    s += simd_shuffle_xor(s, 8u);
    s += simd_shuffle_xor(s, 16u);
    return s;
}

static inline float4 q4_magic_nib_f4(uint w) {
    uint4 u = uint4(w & 0xFu, (w >> 8) & 0xFu, (w >> 16) & 0xFu, (w >> 24) & 0xFu);
    return as_type<float4>(u | 0x4B000000u) - 8388616.0f;
}

static inline half4 q4_magic_nib_h4(uint w) {
    ushort4 u = ushort4(ushort(w & 0xFu), ushort((w >> 8) & 0xFu), ushort((w >> 16) & 0xFu), ushort((w >> 24) & 0xFu));
    return as_type<half4>(u | ushort4(0x6400u)) - half4(1024.0h);
}

kernel void mtl_nax_f32_to_f16(
    const device float* src [[buffer(0)]],
    device half* dst [[buffer(1)]],
    constant NaxF16CastParams& p [[buffer(2)]],
    uint gid [[thread_position_in_grid]]
) {
    ulong i4 = ulong(gid) * 4ul;
    if (i4 + 4ul <= p.n) {
        float4 v = clamp(*reinterpret_cast<const device float4*>(src + i4), -65500.0f, 65500.0f);
        *reinterpret_cast<device half4*>(dst + i4) = half4(v);
    } else {
        for (ulong i = i4; i < p.n; ++i) dst[i] = half(clamp(src[i], -65500.0f, 65500.0f));
    }
}

kernel void mtl_nax_f32_to_f16_x3(
    const device float* s0 [[buffer(0)]],
    const device float* s1 [[buffer(1)]],
    const device float* s2 [[buffer(2)]],
    device half* d0 [[buffer(3)]],
    device half* d1 [[buffer(4)]],
    device half* d2 [[buffer(5)]],
    constant NaxF16CastParams& p [[buffer(6)]],
    uint3 gid [[thread_position_in_grid]]
) {
    const device float* src = (gid.z == 0u) ? s0 : ((gid.z == 1u) ? s1 : s2);
    device half* dst = (gid.z == 0u) ? d0 : ((gid.z == 1u) ? d1 : d2);
    ulong i4 = ulong(gid.x) * 4ul;
    if (i4 + 4ul <= p.n) {
        float4 v = clamp(*reinterpret_cast<const device float4*>(src + i4), -65500.0f, 65500.0f);
        *reinterpret_cast<device half4*>(dst + i4) = half4(v);
    } else {
        for (ulong i = i4; i < p.n; ++i) dst[i] = half(clamp(src[i], -65500.0f, 65500.0f));
    }
}

kernel void mtl_nax_bf16_to_f16(
    const device ushort* src [[buffer(0)]],
    device half* dst [[buffer(1)]],
    constant NaxF16CastParams& p [[buffer(2)]],
    uint gid [[thread_position_in_grid]]
) {
    ulong i4 = ulong(gid) * 4ul;
    if (i4 + 4ul <= p.n) {
        ushort4 u = *reinterpret_cast<const device ushort4*>(src + i4);
        half4 h(
            half(clamp(float(as_type<bfloat>(u.x)), -65500.0f, 65500.0f)),
            half(clamp(float(as_type<bfloat>(u.y)), -65500.0f, 65500.0f)),
            half(clamp(float(as_type<bfloat>(u.z)), -65500.0f, 65500.0f)),
            half(clamp(float(as_type<bfloat>(u.w)), -65500.0f, 65500.0f))
        );
        *reinterpret_cast<device half4*>(dst + i4) = h;
    } else {
        for (ulong i = i4; i < p.n; ++i) dst[i] = half(clamp(float(as_type<bfloat>(src[i])), -65500.0f, 65500.0f));
    }
}

kernel void mtl_nax_loop_ctrl_norm_f16(
    const device float* cur [[buffer(0)]],
    const device float* msg [[buffer(1)]],
    device half* dst [[buffer(2)]],
    constant NaxLoopNormF16Params& p [[buffer(3)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    int t = int(tgid);
    if (t >= p.B) return;
    int n4 = p.n_embd >> 2;
    const device float4* c4 = reinterpret_cast<const device float4*>(cur + ulong(t) * ulong(p.n_embd));
    const device float4* m4 = reinterpret_cast<const device float4*>(msg + ulong(t) * ulong(p.n_embd));
    threadgroup float red_c[8];
    threadgroup float red_m[8];
    threadgroup float rc_s;
    threadgroup float rm_s;
    if (tid == 0u) { rc_s = 0.0f; rm_s = 0.0f; }
    uint wid = tid >> 5;
    uint lane = tid & 31u;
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
        rc_s = rsqrt(tc / float(p.n_embd) + 1e-6f);
        rm_s = rsqrt(tm / float(p.n_embd) + 1e-6f);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float rc = rc_s, rm = rm_s;
    device half4* d0 = reinterpret_cast<device half4*>(dst + ulong(t) * ulong(2 * p.n_embd));
    device half4* d1 = d0 + n4;
    for (int j = int(tid); j < n4; j += 256) {
        d0[j] = half4(c4[j] * rc);
        d1[j] = half4(m4[j] * rm);
    }
}

kernel void mtl_nax_gemm_f16_pf64(
    device half* W [[buffer(0)]],
    device half* X [[buffer(1)]],
    device float* Y [[buffer(2)]],
    constant GemmParams& p [[buffer(3)]],
    uint2 tgid [[threadgroup_position_in_grid]]
) {
    uint gx = uint((p.n + 63) >> 6);
    uint gy = uint((p.B + 63) >> 6);
    uint at = tgid.y * gx + tgid.x;
    if (at >= gx * gy) return;
    uint2 tile = nax_f16_band2(at, gx, gy);
    int n0 = int(tile.x) * 64;
    int m0 = int(tile.y) * 64;
    if (m0 >= p.B || n0 >= p.n) return;
    tensor<device half, dextents<int, 2>, tensor_inline> tA(X, dextents<int, 2>(p.k, p.B));
    tensor<device half, dextents<int, 2>, tensor_inline> tB(W, dextents<int, 2>(p.k, p.n));
    constexpr auto desc = matmul2d_descriptor(64, 64, 64, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroups<4>> op;
    auto acc = op.template get_destination_cooperative_tensor<nax_unqual_t<decltype(tA)>, nax_unqual_t<decltype(tB)>, float>();
    for (ushort e = 0; e < acc.get_capacity(); ++e) acc[e] = 0.0f;
    for (int k0 = 0; k0 < p.k; k0 += 64) {
        auto sA = tA.slice(k0, m0);
        auto sB = tB.slice(k0, n0);
        op.run(sA, sB, acc);
    }
    if (m0 + 64 <= p.B && n0 + 64 <= p.n) {
        tensor<device float, dextents<int, 2>, tensor_inline> tC(Y, dextents<int, 2>(p.n, p.B));
        auto sC = tC.slice(n0, m0);
        acc.store(sC);
    } else {
        for (ushort e = 0; e < acc.get_capacity(); ++e) {
            if (!acc.is_valid_element(e)) continue;
            auto idx = acc.get_multidimensional_index(e);
            int gn = n0 + int(idx[0]), gm = m0 + int(idx[1]);
            if (gm < p.B && gn < p.n) Y[ulong(gm) * ulong(p.n) + ulong(gn)] = float(acc[e]);
        }
    }
}

kernel void mtl_nax_gemm_f16_pf32(
    device half* W [[buffer(0)]],
    device half* X [[buffer(1)]],
    device float* Y [[buffer(2)]],
    constant GemmParams& p [[buffer(3)]],
    uint2 tgid [[threadgroup_position_in_grid]]
) {
    uint gx = uint((p.n + 31) >> 5);
    uint gy = uint((p.B + 31) >> 5);
    uint at = tgid.y * gx + tgid.x;
    if (at >= gx * gy) return;
    uint2 tile = nax_f16_band2(at, gx, gy);
    int n0 = int(tile.x) * 32;
    int m0 = int(tile.y) * 32;
    if (m0 >= p.B || n0 >= p.n) return;
    tensor<device half, dextents<int, 2>, tensor_inline> tA(X, dextents<int, 2>(p.k, p.B));
    tensor<device half, dextents<int, 2>, tensor_inline> tB(W, dextents<int, 2>(p.k, p.n));
    constexpr auto desc = matmul2d_descriptor(32, 32, 64, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroups<2>> op;
    auto acc = op.template get_destination_cooperative_tensor<nax_unqual_t<decltype(tA)>, nax_unqual_t<decltype(tB)>, float>();
    for (ushort e = 0; e < acc.get_capacity(); ++e) acc[e] = 0.0f;
    for (int k0 = 0; k0 < p.k; k0 += 64) {
        auto sA = tA.slice(k0, m0);
        auto sB = tB.slice(k0, n0);
        op.run(sA, sB, acc);
    }
    if (m0 + 32 <= p.B && n0 + 32 <= p.n) {
        tensor<device float, dextents<int, 2>, tensor_inline> tC(Y, dextents<int, 2>(p.n, p.B));
        auto sC = tC.slice(n0, m0);
        acc.store(sC);
    } else {
        for (ushort e = 0; e < acc.get_capacity(); ++e) {
            if (!acc.is_valid_element(e)) continue;
            auto idx = acc.get_multidimensional_index(e);
            int gn = n0 + int(idx[0]), gm = m0 + int(idx[1]);
            if (gm < p.B && gn < p.n) Y[ulong(gm) * ulong(p.n) + ulong(gn)] = float(acc[e]);
        }
    }
}

kernel void mtl_nax_gemm_q4_0_f16(
    const device uchar* W [[buffer(0)]],
    device half* X [[buffer(1)]],
    device float* Y [[buffer(2)]],
    constant GemmParams& p [[buffer(3)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    ushort lane [[thread_index_in_simdgroup]],
    ushort sg [[simdgroup_index_in_threadgroup]]
) {
    uint gx = uint((p.n + 63) / 64);
    uint gy = uint((p.B + 63) / 64);
    uint at = tgid.y * 16u + tgid.x;
    if (at >= gx * gy) return;
    uint2 tile = nax_f16_band2(at, gx, gy);

    int m0 = int(tile.y) * 64 + int(sg >> 1) * 32;
    int n0 = int(tile.x) * 64 + int(sg & 1) * 32;
    if (m0 >= p.B || n0 >= p.n) return;

    constexpr auto desc = matmul2d_descriptor(16, 32, 32, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroup> op;
    auto ct_b = op.template get_right_input_cooperative_tensor<half, half, float>();
    tensor<device half, dextents<int, 2>, tensor_inline> tA(X, dextents<int, 2>(p.k, p.B));
    auto acc0 = op.template get_destination_cooperative_tensor<nax_unqual_t<decltype(tA)>, nax_unqual_t<decltype(ct_b)>, float>();
    auto acc1 = op.template get_destination_cooperative_tensor<nax_unqual_t<decltype(tA)>, nax_unqual_t<decltype(ct_b)>, float>();
    for (ushort e = 0; e < acc0.get_capacity(); ++e) { acc0[e] = 0.0f; acc1[e] = 0.0f; }

    int cx = int((lane & 1u) | ((lane >> 2u) & 2u));
    int cy = int(((lane >> 1u) & 3u) | ((lane >> 2u) & 4u));
    int nblk = p.k >> 5;
    ulong rbytes = nax_q4_row_bytes(nblk);
    bool has_second = (m0 + 16 < p.B);

    const device uchar* wptr[4];
    const device half* dptr[4];
    #pragma unroll
    for (int q = 0; q < 4; ++q) {
        int col = min(n0 + cy + q * 8, p.n - 1);
        wptr[q] = W + ulong(col) * rbytes;
        dptr[q] = reinterpret_cast<const device half*>(wptr[q] + ulong(nblk) * 16ul);
    }

    for (int b = 0; b < nblk; ++b) {
        #pragma unroll
        for (int q = 0; q < 4; ++q) {
            uint wv = *reinterpret_cast<const device uint*>(wptr[q] + ulong(b) * 16ul + ulong(cx) * 4ul);
            half dw = dptr[q][b];
            half4 lo = (half4(as_type<uchar4>(wv & 0x0f0f0f0fu)) - half4(8.0h)) * dw;
            half4 hi = (half4(as_type<uchar4>((wv >> 4) & 0x0f0f0f0fu)) - half4(8.0h)) * dw;
            int pb = q * 4;
            ct_b[pb + 0] = lo.x; ct_b[pb + 1] = lo.y; ct_b[pb + 2] = lo.z; ct_b[pb + 3] = lo.w;
            ct_b[16 + pb + 0] = hi.x; ct_b[16 + pb + 1] = hi.y; ct_b[16 + pb + 2] = hi.z; ct_b[16 + pb + 3] = hi.w;
        }
        auto sA0 = tA.slice(b * 32, m0);
        op.run(sA0, ct_b, acc0);
        if (has_second) {
            auto sA1 = tA.slice(b * 32, m0 + 16);
            op.run(sA1, ct_b, acc1);
        }
    }

    if (m0 + 32 <= p.B && n0 + 32 <= p.n) {
        tensor<device float, dextents<int, 2>, tensor_inline> tC(Y, dextents<int, 2>(p.n, p.B));
        auto sC0 = tC.slice(n0, m0);
        auto sC1 = tC.slice(n0, m0 + 16);
        acc0.store(sC0);
        acc1.store(sC1);
    } else {
        for (ushort e = 0; e < acc0.get_capacity(); ++e) {
            if (!acc0.is_valid_element(e)) continue;
            auto idx = acc0.get_multidimensional_index(e);
            int gn = n0 + int(idx[0]), gm = m0 + int(idx[1]);
            if (gm < p.B && gn < p.n) Y[ulong(gm) * ulong(p.n) + ulong(gn)] = float(acc0[e]);
        }
        if (has_second) {
            for (ushort e = 0; e < acc1.get_capacity(); ++e) {
                if (!acc1.is_valid_element(e)) continue;
                auto idx = acc1.get_multidimensional_index(e);
                int gn = n0 + int(idx[0]), gm = m0 + 16 + int(idx[1]);
                if (gm < p.B && gn < p.n) Y[ulong(gm) * ulong(p.n) + ulong(gn)] = float(acc1[e]);
            }
        }
    }
}

kernel void mtl_nax_moe_gather_f16(
    const device half* x_f16 [[buffer(0)]],
    const device int* tok_sorted [[buffer(1)]],
    device half* x_sorted [[buffer(2)]],
    constant NaxMoeGatherF16Params& p [[buffer(3)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    int r = int(tgid);
    if (r >= p.n_routes) return;
    int t = tok_sorted[r];
    int k4 = p.k >> 2;
    const device half4* src = reinterpret_cast<const device half4*>(x_f16 + ulong(t) * ulong(p.k));
    device half4* dst = reinterpret_cast<device half4*>(x_sorted + ulong(r) * ulong(p.k));
    for (int i = int(tid); i < k4; i += 128) dst[i] = src[i];
}

kernel void mtl_nax_moe_gu_prefill_f16(
    const device uchar* W [[buffer(0)]],
    const device float* scales [[buffer(1)]],
    device half* x_sorted [[buffer(2)]],
    const device int* exp_counts [[buffer(3)]],
    const device int* exp_offsets [[buffer(4)]],
    device half* act_sorted [[buffer(5)]],
    constant MoeGuParams& p [[buffer(6)]],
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
    int n_sg = int(sg >> 1);
    int is_up = int(sg & 1);
    int row_base = int(tgid.x) * 64 + n_sg * 32;
    if (row_base >= p.n_ff) return;

    int nblk_k = p.k >> 5;
    float sc = p.has_scales ? scales[exp_id] : 1.0f;
    ulong rbytes = nax_q4_row_bytes(nblk_k);
    ulong exp_bytes = ulong(2 * p.n_ff) * rbytes;
    const device uchar* base = W + ulong(exp_id) * exp_bytes;
    const device uchar* wbase = (is_up == 0) ? base : (base + ulong(p.n_ff) * rbytes);

    int cx = int((lane & 1u) | ((lane >> 2u) & 2u));
    int cy = int(((lane >> 1u) & 3u) | ((lane >> 2u) & 4u));
    const device uchar* wptr[4];
    const device half* dptr[4];
    #pragma unroll
    for (int q = 0; q < 4; ++q) {
        int col = min(row_base + cy + q * 8, p.n_ff - 1);
        wptr[q] = wbase + ulong(col) * rbytes;
        dptr[q] = reinterpret_cast<const device half*>(wptr[q] + ulong(nblk_k) * 16ul);
    }

    int n_routes_pad = p.B * p.n_used + 64;
    tensor<device half, dextents<int, 2>, tensor_inline> tA(x_sorted, dextents<int, 2>(p.k, n_routes_pad));
    constexpr auto desc = matmul2d_descriptor(16, 32, 32, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroup> op;
    auto ct_b = op.template get_right_input_cooperative_tensor<half, half, float>();
    auto acc0 = op.template get_destination_cooperative_tensor<nax_unqual_t<decltype(tA)>, nax_unqual_t<decltype(ct_b)>, float>();
    auto acc1 = op.template get_destination_cooperative_tensor<nax_unqual_t<decltype(tA)>, nax_unqual_t<decltype(ct_b)>, float>();

    threadgroup float sm_g[32][64];

    for (int t0 = z_id * 32; t0 < cnt; t0 += nz * 32) {
        int nt = min(32, cnt - t0);
        bool has_second = (nt > 16);
        int m0 = off0 + t0;
        for (ushort e = 0; e < acc0.get_capacity(); ++e) { acc0[e] = 0.0f; acc1[e] = 0.0f; }

        for (int b = 0; b < nblk_k; ++b) {
            #pragma unroll
            for (int q = 0; q < 4; ++q) {
                uint wv = *reinterpret_cast<const device uint*>(wptr[q] + ulong(b) * 16ul + ulong(cx) * 4ul);
                half dw = dptr[q][b];
                half4 lo = (half4(as_type<uchar4>(wv & 0x0f0f0f0fu)) - half4(8.0h)) * dw;
                half4 hi = (half4(as_type<uchar4>((wv >> 4) & 0x0f0f0f0fu)) - half4(8.0h)) * dw;
                int pb = q * 4;
                ct_b[pb + 0] = lo.x; ct_b[pb + 1] = lo.y; ct_b[pb + 2] = lo.z; ct_b[pb + 3] = lo.w;
                ct_b[16 + pb + 0] = hi.x; ct_b[16 + pb + 1] = hi.y; ct_b[16 + pb + 2] = hi.z; ct_b[16 + pb + 3] = hi.w;
            }
            auto sA0 = tA.slice(b * 32, m0);
            op.run(sA0, ct_b, acc0);
            if (has_second) {
                auto sA1 = tA.slice(b * 32, m0 + 16);
                op.run(sA1, ct_b, acc1);
            }
        }

        if (is_up == 0) {
            for (ushort e = 0; e < acc0.get_capacity(); ++e) {
                if (!acc0.is_valid_element(e)) continue;
                auto idx = acc0.get_multidimensional_index(e);
                sm_g[idx[1]][n_sg * 32 + int(idx[0])] = float(acc0[e]) * sc;
            }
            if (has_second) {
                for (ushort e = 0; e < acc1.get_capacity(); ++e) {
                    if (!acc1.is_valid_element(e)) continue;
                    auto idx = acc1.get_multidimensional_index(e);
                    sm_g[16 + int(idx[1])][n_sg * 32 + int(idx[0])] = float(acc1[e]) * sc;
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (is_up == 1) {
            for (ushort e = 0; e < acc0.get_capacity(); ++e) {
                if (!acc0.is_valid_element(e)) continue;
                auto idx = acc0.get_multidimensional_index(e);
                int lc = int(idx[0]), lm = int(idx[1]);
                if (lm < nt && row_base + lc < p.n_ff) {
                    float val = nax_moe_situ(sm_g[lm][n_sg * 32 + lc], float(acc0[e]) * sc, p.beta, p.lb);
                    act_sorted[ulong(m0 + lm) * ulong(p.n_ff) + ulong(row_base + lc)] = half(val);
                }
            }
            if (has_second) {
                for (ushort e = 0; e < acc1.get_capacity(); ++e) {
                    if (!acc1.is_valid_element(e)) continue;
                    auto idx = acc1.get_multidimensional_index(e);
                    int lc = int(idx[0]), lm = 16 + int(idx[1]);
                    if (lm < nt && row_base + lc < p.n_ff) {
                        float val = nax_moe_situ(sm_g[lm][n_sg * 32 + lc], float(acc1[e]) * sc, p.beta, p.lb);
                        act_sorted[ulong(m0 + lm) * ulong(p.n_ff) + ulong(row_base + lc)] = half(val);
                    }
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

kernel void mtl_nax_moe_dn_prefill_f16(
    const device uchar* W [[buffer(0)]],
    device half* act_sorted [[buffer(1)]],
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
    if (cnt == 0 || z_id * 64 >= cnt) return;
    int off0 = exp_offsets[exp_id];
    int m_sg = int(sg >> 1);
    int n_sg = int(sg & 1);
    int row_base = int(tgid.x) * 64 + n_sg * 32;
    if (row_base >= p.n_embd) return;

    int nblk_ff = p.n_ff >> 5;
    ulong rbytes = nax_q4_row_bytes(nblk_ff);
    ulong exp_bytes = ulong(p.n_embd) * rbytes;
    const device uchar* base = W + ulong(exp_id) * exp_bytes;

    int cx = int((lane & 1u) | ((lane >> 2u) & 2u));
    int cy = int(((lane >> 1u) & 3u) | ((lane >> 2u) & 4u));
    const device uchar* wptr[4];
    const device half* dptr[4];
    #pragma unroll
    for (int q = 0; q < 4; ++q) {
        int col = min(row_base + cy + q * 8, p.n_embd - 1);
        wptr[q] = base + ulong(col) * rbytes;
        dptr[q] = reinterpret_cast<const device half*>(wptr[q] + ulong(nblk_ff) * 16ul);
    }

    int n_routes_pad = p.B * p.n_used + 64;
    tensor<device half, dextents<int, 2>, tensor_inline> tA(act_sorted, dextents<int, 2>(p.n_ff, n_routes_pad));
    constexpr auto desc = matmul2d_descriptor(16, 32, 32, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroup> op;
    auto ct_b = op.template get_right_input_cooperative_tensor<half, half, float>();
    auto acc0 = op.template get_destination_cooperative_tensor<nax_unqual_t<decltype(tA)>, nax_unqual_t<decltype(ct_b)>, float>();
    auto acc1 = op.template get_destination_cooperative_tensor<nax_unqual_t<decltype(tA)>, nax_unqual_t<decltype(ct_b)>, float>();

    for (int t0 = z_id * 64; t0 < cnt; t0 += nz * 64) {
        int nt_tg = min(64, cnt - t0);
        int nt_sg = min(32, max(0, nt_tg - m_sg * 32));
        if (nt_sg <= 0) continue;
        bool has_second = (nt_sg > 16);
        int m0 = off0 + t0 + m_sg * 32;
        for (ushort e = 0; e < acc0.get_capacity(); ++e) { acc0[e] = 0.0f; acc1[e] = 0.0f; }

        for (int b = 0; b < nblk_ff; ++b) {
            #pragma unroll
            for (int q = 0; q < 4; ++q) {
                uint wv = *reinterpret_cast<const device uint*>(wptr[q] + ulong(b) * 16ul + ulong(cx) * 4ul);
                half dw = dptr[q][b];
                half4 lo = (half4(as_type<uchar4>(wv & 0x0f0f0f0fu)) - half4(8.0h)) * dw;
                half4 hi = (half4(as_type<uchar4>((wv >> 4) & 0x0f0f0f0fu)) - half4(8.0h)) * dw;
                int pb = q * 4;
                ct_b[pb + 0] = lo.x; ct_b[pb + 1] = lo.y; ct_b[pb + 2] = lo.z; ct_b[pb + 3] = lo.w;
                ct_b[16 + pb + 0] = hi.x; ct_b[16 + pb + 1] = hi.y; ct_b[16 + pb + 2] = hi.z; ct_b[16 + pb + 3] = hi.w;
            }
            auto sA0 = tA.slice(b * 32, m0);
            op.run(sA0, ct_b, acc0);
            if (has_second) {
                auto sA1 = tA.slice(b * 32, m0 + 16);
                op.run(sA1, ct_b, acc1);
            }
        }

        for (ushort e = 0; e < acc0.get_capacity(); ++e) {
            if (!acc0.is_valid_element(e)) continue;
            auto idx = acc0.get_multidimensional_index(e);
            int lc = int(idx[0]), lm = int(idx[1]);
            int gn = row_base + lc;
            if (lm < nt_sg && gn < p.n_embd) {
                int r = m0 + lm;
                float val = float(acc0[e]) * wt_sorted[r];
                if (p.use_slots == 2) reinterpret_cast<device half*>(y_out)[(ulong(tok_sorted[r]) * ulong(p.n_used) + ulong(slot_sorted[r])) * ulong(p.n_embd) + ulong(gn)] = half(val);
                else if (p.use_slots) y_out[(ulong(tok_sorted[r]) * ulong(p.n_used) + ulong(slot_sorted[r])) * ulong(p.n_embd) + ulong(gn)] = val;
                else nax_atomic_add_f32(&y_out[ulong(tok_sorted[r]) * ulong(p.n_embd) + ulong(gn)], val);
            }
        }
        if (has_second) {
            for (ushort e = 0; e < acc1.get_capacity(); ++e) {
                if (!acc1.is_valid_element(e)) continue;
                auto idx = acc1.get_multidimensional_index(e);
                int lc = int(idx[0]), lm = 16 + int(idx[1]);
                int gn = row_base + lc;
                if (lm < nt_sg && gn < p.n_embd) {
                    int r = m0 + lm;
                    float val = float(acc1[e]) * wt_sorted[r];
                    if (p.use_slots == 2) reinterpret_cast<device half*>(y_out)[(ulong(tok_sorted[r]) * ulong(p.n_used) + ulong(slot_sorted[r])) * ulong(p.n_embd) + ulong(gn)] = half(val);
                    else if (p.use_slots) y_out[(ulong(tok_sorted[r]) * ulong(p.n_used) + ulong(slot_sorted[r])) * ulong(p.n_embd) + ulong(gn)] = val;
                    else nax_atomic_add_f32(&y_out[ulong(tok_sorted[r]) * ulong(p.n_embd) + ulong(gn)], val);
                }
            }
        }
    }
}

struct ConvQ4TpParams { uint64_t n_rows; int nblk; };

inline uchar nax_tp_ue4m3_exp(uchar u) { return u; }

inline float nax_tp_ue4m3_to_f32(uchar x) {
    if (x == 0 || x == 0x7F) return 0.0f;
    uint exp = (uint(x) >> 3) & 0xFu;
    uint man = uint(x) & 0x7u;
    if (exp == 0) return float(man) * 0.0009765625f;
    return as_type<float>(((exp + 119u) << 23) | (man << 20));
}

constant int k_nax_fp4_lut[16] = {0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12};

inline int nax_tp_fp4_i8(uchar nib) {
    return k_nax_fp4_lut[nib & 15u];
}

inline uint nax_tp_lane_of(int cx, int cy) {
    return uint(cx & 1) | (uint(cy & 3) << 1) | (uint(cx & 2) << 2) | (uint(cy & 4) << 2);
}

kernel void mtl_nax_nvfp4_to_q4_0_tp(
    const device uchar* src [[buffer(0)]],
    device uchar* dst [[buffer(1)]],
    constant ConvQ4TpParams& p [[buffer(2)]],
    uint gid [[thread_position_in_grid]]
) {
    ulong total = p.n_rows * ulong(p.nblk);
    if (ulong(gid) >= total) return;
    ulong row = ulong(gid) / ulong(p.nblk);
    int b_nv = int(ulong(gid) % ulong(p.nblk));
    int nblk_q4 = p.nblk * 2;
    ulong n_tile = row >> 5;
    int r_in = int(row & 31ul);
    int q = r_in >> 3;
    int cy = r_in & 7;
    const device uchar* sp = src + ulong(gid) * 36ul;
    for (int half_idx = 0; half_idx < 2; ++half_idx) {
        float vals[32];
        float amax = 0.0f;
        for (int sb_l = 0; sb_l < 2; ++sb_l) {
            int sb = half_idx * 2 + sb_l;
            float d = nax_tp_ue4m3_to_f32(sp[sb]);
            const device uchar* qb = sp + 4 + sb * 8;
            int base = sb_l * 16;
            for (int i = 0; i < 4; ++i) {
                float v0 = float(nax_tp_fp4_i8(qb[i])) * d;
                float v1 = float(nax_tp_fp4_i8(qb[i + 4])) * d;
                float v2 = float(nax_tp_fp4_i8(qb[i] >> 4)) * d;
                float v3 = float(nax_tp_fp4_i8(qb[i + 4] >> 4)) * d;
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
        device uchar* bp = dst + (n_tile * ulong(nblk_q4) + ulong(b_q4)) * 576ul;
        reinterpret_cast<device half*>(bp + 512ul)[cy * 4 + q] = half(d_out);
        uchar qo[16];
        for (int j = 0; j < 16; ++j) {
            int q0 = clamp(int(floor(vals[j] * inv + 8.5f)), 0, 15);
            int q1 = clamp(int(floor(vals[j + 16] * inv + 8.5f)), 0, 15);
            qo[j] = uchar(q0 | (q1 << 4));
        }
        for (int cx = 0; cx < 4; ++cx) {
            uint w = uint(qo[cx * 4 + 0]) | (uint(qo[cx * 4 + 1]) << 8) | (uint(qo[cx * 4 + 2]) << 16) | (uint(qo[cx * 4 + 3]) << 24);
            uint ln = nax_tp_lane_of(cx, cy);
            reinterpret_cast<device uint*>(bp)[ln * 4u + uint(q)] = w;
        }
    }
}

kernel void mtl_nax_q8_0_to_q4_0_tp(
    const device uchar* src [[buffer(0)]],
    device uchar* dst [[buffer(1)]],
    constant ConvQ4TpParams& p [[buffer(2)]],
    uint gid [[thread_position_in_grid]]
) {
    ulong total = p.n_rows * ulong(p.nblk);
    if (ulong(gid) >= total) return;
    ulong row = ulong(gid) / ulong(p.nblk);
    int b = int(ulong(gid) % ulong(p.nblk));
    ulong n_tile = row >> 5;
    int r_in = int(row & 31ul);
    int q = r_in >> 3;
    int cy = r_in & 7;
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
    device uchar* bp = dst + (n_tile * ulong(p.nblk) + ulong(b)) * 576ul;
    reinterpret_cast<device half*>(bp + 512ul)[cy * 4 + q] = half(d_out);
    uchar qo[16];
    for (int j = 0; j < 16; ++j) {
        int q0 = clamp(int(floor(vals[j] * inv + 8.5f)), 0, 15);
        int q1 = clamp(int(floor(vals[j + 16] * inv + 8.5f)), 0, 15);
        qo[j] = uchar(q0 | (q1 << 4));
    }
    for (int cx = 0; cx < 4; ++cx) {
        uint w = uint(qo[cx * 4 + 0]) | (uint(qo[cx * 4 + 1]) << 8) | (uint(qo[cx * 4 + 2]) << 16) | (uint(qo[cx * 4 + 3]) << 24);
        uint ln = nax_tp_lane_of(cx, cy);
        reinterpret_cast<device uint*>(bp)[ln * 4u + uint(q)] = w;
    }
}

kernel void mtl_nax_bf16_to_q4_0_tp(
    const device ushort* src [[buffer(0)]],
    device uchar* dst [[buffer(1)]],
    constant ConvQ4TpParams& p [[buffer(2)]],
    uint gid [[thread_position_in_grid]]
) {
    ulong total = p.n_rows * ulong(p.nblk);
    if (ulong(gid) >= total) return;
    ulong row = ulong(gid) / ulong(p.nblk);
    int b = int(ulong(gid) % ulong(p.nblk));
    ulong n_tile = row >> 5;
    int r_in = int(row & 31ul);
    int q = r_in >> 3;
    int cy = r_in & 7;
    const device ushort* sp = src + ulong(gid) * 32ul;
    float vals[32];
    float amax = 0.0f;
    for (int j = 0; j < 32; ++j) {
        float v = as_type<float>(uint(sp[j]) << 16);
        vals[j] = v;
        amax = fmax(amax, fabs(v));
    }
    float d_out = amax / 7.5f;
    float inv = (d_out > 0.0f) ? (1.0f / d_out) : 0.0f;
    device uchar* bp = dst + (n_tile * ulong(p.nblk) + ulong(b)) * 576ul;
    reinterpret_cast<device half*>(bp + 512ul)[cy * 4 + q] = half(d_out);
    uchar qo[16];
    for (int j = 0; j < 16; ++j) {
        int q0 = clamp(int(floor(vals[j] * inv + 8.5f)), 0, 15);
        int q1 = clamp(int(floor(vals[j + 16] * inv + 8.5f)), 0, 15);
        qo[j] = uchar(q0 | (q1 << 4));
    }
    for (int cx = 0; cx < 4; ++cx) {
        uint w = uint(qo[cx * 4 + 0]) | (uint(qo[cx * 4 + 1]) << 8) | (uint(qo[cx * 4 + 2]) << 16) | (uint(qo[cx * 4 + 3]) << 24);
        uint ln = nax_tp_lane_of(cx, cy);
        reinterpret_cast<device uint*>(bp)[ln * 4u + uint(q)] = w;
    }
}

kernel void mtl_nax_moe_gu_b1_tp(
    const device uchar* W [[buffer(0)]],
    const device float* scales [[buffer(1)]],
    const device q8_1_blk* xq [[buffer(2)]],
    const device int* itop [[buffer(3)]],
    device uchar* out_buf [[buffer(4)]],
    constant MoeGuParams& p [[buffer(5)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    int slot = int(tgid.y);
    int n_tile = int(tgid.x);
    int row_base = n_tile * 32;
    if (slot >= p.n_used || row_base >= p.n_ff) return;
    int exp_id = itop[slot];
    int nblk_k = p.k >> 5;
    int n_tiles_ff = p.n_ff >> 5;
    float sc = p.has_scales ? scales[exp_id] : 1.0f;
    ulong tile_bytes = ulong(nblk_k) * 576ul;
    ulong exp_tiles = ulong(2 * n_tiles_ff);
    const device uchar* gbase = W + (ulong(exp_id) * exp_tiles + ulong(n_tile)) * tile_bytes;
    const device uchar* ubase = gbase + ulong(n_tiles_ff) * tile_bytes;

    uint wid = tid >> 5;
    uint lane = tid & 31u;
    int cx = int((lane & 1u) | ((lane >> 2u) & 2u));
    int cy = int(((lane >> 1u) & 3u) | ((lane >> 2u) & 4u));

    float ag[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float au[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    int chunk = (nblk_k + 3) >> 2;
    int b0 = int(wid) * chunk;
    int b1 = min(nblk_k, b0 + chunk);
    for (int b = b0; b < b1; ++b) {
        const device uchar* bg = gbase + ulong(b) * 576ul;
        const device uchar* bu = ubase + ulong(b) * 576ul;
        uint4 wg = reinterpret_cast<const device uint4*>(bg)[lane];
        half4 dg = reinterpret_cast<const device half4*>(bg + 512ul)[cy];
        uint4 wu = reinterpret_cast<const device uint4*>(bu)[lane];
        half4 du = reinterpret_cast<const device half4*>(bu + 512ul)[cy];
        const device q8_1_blk& xb = xq[b];
        half4 hqlo = half4(xb.q[cx]);
        half4 hqhi = half4(xb.q[4 + cx]);
        float xd = xb.d;
        half2 h2 = (hqlo.xy + hqlo.zw) + (hqhi.xy + hqhi.zw);
        half mq8 = half(-8.0h) * (h2.x + h2.y);
        uint wgv[4] = {wg.x, wg.y, wg.z, wg.w};
        uint wuv[4] = {wu.x, wu.y, wu.z, wu.w};
        float dgf[4] = {float(dg.x) * xd, float(dg.y) * xd, float(dg.z) * xd, float(dg.w) * xd};
        float duf[4] = {float(du.x) * xd, float(du.y) * xd, float(du.z) * xd, float(du.w) * xd};
        #pragma unroll
        for (int q = 0; q < 4; ++q) {
            half4 pg = fma(half4(as_type<uchar4>(wgv[q] & 0x0f0f0f0fu)), hqlo, half4(as_type<uchar4>((wgv[q] >> 4) & 0x0f0f0f0fu)) * hqhi);
            half2 pg2 = pg.xy + pg.zw;
            ag[q] = fma(dgf[q], float((pg2.x + pg2.y) + mq8), ag[q]);
            half4 pu = fma(half4(as_type<uchar4>(wuv[q] & 0x0f0f0f0fu)), hqlo, half4(as_type<uchar4>((wuv[q] >> 4) & 0x0f0f0f0fu)) * hqhi);
            half2 pu2 = pu.xy + pu.zw;
            au[q] = fma(duf[q], float((pu2.x + pu2.y) + mq8), au[q]);
        }
    }
    #pragma unroll
    for (int q = 0; q < 4; ++q) {
        ag[q] += simd_shuffle_xor(ag[q], 1u);
        ag[q] += simd_shuffle_xor(ag[q], 8u);
        au[q] += simd_shuffle_xor(au[q], 1u);
        au[q] += simd_shuffle_xor(au[q], 8u);
    }
    threadgroup float sm[2][4][32];
    if (cx == 0) {
        for (int q = 0; q < 4; ++q) {
            sm[0][wid][cy + q * 8] = ag[q];
            sm[1][wid][cy + q * 8] = au[q];
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid < 32u) {
        float g = (sm[0][0][tid] + sm[0][1][tid] + sm[0][2][tid] + sm[0][3][tid]) * sc;
        float u = (sm[1][0][tid] + sm[1][1][tid] + sm[1][2][tid] + sm[1][3][tid]) * sc;
        float v = nax_moe_situ(g, u, p.beta, p.lb);
        if (p.to_q8) {
            device q8_1_blk* dst = reinterpret_cast<device q8_1_blk*>(out_buf) + ulong(slot) * ulong(n_tiles_ff) + ulong(n_tile);
            nax_store_q8_1_from_simd(v, tid, dst);
        } else {
            reinterpret_cast<device float*>(out_buf)[ulong(slot) * ulong(p.n_ff) + ulong(row_base + int(tid))] = v;
        }
    }
}

kernel void mtl_nax_moe_dn_b1_tp(
    const device uchar* W [[buffer(0)]],
    const device float* scales [[buffer(1)]],
    const device q8_1_blk* act_q [[buffer(2)]],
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
    int n_tile = int(tgid);
    int row_base = n_tile * 32;
    if (row_base >= p.n_embd) return;
    int nblk_ff = p.n_ff >> 5;
    int n_tiles_e = p.n_embd >> 5;
    ulong tile_bytes = ulong(nblk_ff) * 576ul;
    uint wid = tid >> 5;
    uint lane = tid & 31u;
    int cx = int((lane & 1u) | ((lane >> 2u) & 2u));
    int cy = int(((lane >> 1u) & 3u) | ((lane >> 2u) & 4u));

    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    for (int s = int(wid); s < p.n_used; s += 8) {
        int exp_id = itop[s];
        float wt = wtop[s] * (p.has_scales ? scales[exp_id] : 1.0f);
        const device uchar* tbase = W + (ulong(exp_id) * ulong(n_tiles_e) + ulong(n_tile)) * tile_bytes;
        const device q8_1_blk* xqs = act_q + ulong(s) * ulong(nblk_ff);
        float ea[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        for (int b = 0; b < nblk_ff; ++b) {
            const device uchar* bp = tbase + ulong(b) * 576ul;
            uint4 wv = reinterpret_cast<const device uint4*>(bp)[lane];
            half4 dw = reinterpret_cast<const device half4*>(bp + 512ul)[cy];
            const device q8_1_blk& xb = xqs[b];
            half4 hqlo = half4(xb.q[cx]);
            half4 hqhi = half4(xb.q[4 + cx]);
            float xd = xb.d;
            half2 h2 = (hqlo.xy + hqlo.zw) + (hqhi.xy + hqhi.zw);
            half mq8 = half(-8.0h) * (h2.x + h2.y);
            uint w[4] = {wv.x, wv.y, wv.z, wv.w};
            float d[4] = {float(dw.x) * xd, float(dw.y) * xd, float(dw.z) * xd, float(dw.w) * xd};
            #pragma unroll
            for (int q = 0; q < 4; ++q) {
                half4 lo = half4(as_type<uchar4>(w[q] & 0x0f0f0f0fu));
                half4 hi = half4(as_type<uchar4>((w[q] >> 4) & 0x0f0f0f0fu));
                half4 prod = fma(lo, hqlo, hi * hqhi);
                half2 p2 = prod.xy + prod.zw;
                ea[q] = fma(d[q], float((p2.x + p2.y) + mq8), ea[q]);
            }
        }
        #pragma unroll
        for (int q = 0; q < 4; ++q) acc[q] = fma(wt, ea[q], acc[q]);
    }
    #pragma unroll
    for (int q = 0; q < 4; ++q) {
        acc[q] += simd_shuffle_xor(acc[q], 1u);
        acc[q] += simd_shuffle_xor(acc[q], 8u);
    }
    threadgroup float sm[8][32];
    if (cx == 0) {
        for (int q = 0; q < 4; ++q) sm[wid][cy + q * 8] = acc[q];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid < 32u) {
        int c = row_base + int(tid);
        float x = sm[0][tid] + sm[1][tid] + sm[2][tid] + sm[3][tid]
                + sm[4][tid] + sm[5][tid] + sm[6][tid] + sm[7][tid];
        if (p.has_conv) {
            device float* hc = hist + ulong(c) * 3ul;
            const device float* wc = conv_w + ulong(c) * 4ul;
            float y = x + wc[0] * hc[0] + wc[1] * hc[1] + wc[2] * hc[2] + wc[3] * x;
            hc[0] = hc[1]; hc[1] = hc[2]; hc[2] = x;
            out[c] = ffn_inp[c] + y * rsqrt(5.0f);
        } else {
            out[c] = x;
        }
    }
}

kernel void mtl_nax_moe_gu_grouped_tp(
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
    int t0 = int(tgid.z) * 16;
    if (cnt == 0 || t0 >= cnt) return;
    int nt = min(16, cnt - t0);
    int off0 = exp_offsets[exp_id] + t0;

    int n_tile = int(tgid.x);
    int row_base = n_tile * 32;
    int nblk_k = p.k >> 5;
    int n_tiles_ff = p.n_ff >> 5;
    float sc = p.has_scales ? scales[exp_id] : 1.0f;
    ulong tile_bytes = ulong(nblk_k) * 576ul;
    ulong exp_tiles = ulong(2 * n_tiles_ff);
    const device uchar* tbase = W + (ulong(exp_id) * exp_tiles + ulong(n_tile + int(sg) * n_tiles_ff)) * tile_bytes;

    threadgroup int sm_tids[16];
    threadgroup int sm_sids[16];
    threadgroup float sm_g[16][32];
    uint tid = uint(sg) * 32u + uint(lane);
    if (int(tid) < nt) {
        sm_tids[tid] = tok_sorted[off0 + int(tid)];
        sm_sids[tid] = slot_sorted[off0 + int(tid)];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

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
    int d_idx[8];
    #pragma unroll
    for (int h = 0; h < 2; ++h) {
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            int lc = int(coord.x) + h * 16 + j;
            d_idx[h * 4 + j] = (lc & 7) * 4 + (lc >> 3);
        }
    }
    int mr0 = sm_tids[min(int(coord.y), nt - 1)];
    int mr1 = sm_tids[min(int(coord.y) + 8, nt - 1)];

    for (int b = 0; b < nblk_k; ++b) {
        const device uchar* bp = tbase + ulong(b) * 576ul;
        uint4 wv = reinterpret_cast<const device uint4*>(bp)[lane];
        uint w[4] = {wv.x, wv.y, wv.z, wv.w};
        #pragma unroll
        for (int q = 0; q < 4; ++q) {
            char4 s = char4(as_type<uchar4>(w[q] & 0x0f0f0f0fu)) - char4(8);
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

        #pragma unroll
        for (int q = 0; q < 4; ++q) {
            char4 s = char4(as_type<uchar4>((w[q] >> 4) & 0x0f0f0f0fu)) - char4(8);
            int pb = (q >> 1) * 8 + (q & 1) * 4;
            ct_b[pb + 0] = s.x; ct_b[pb + 1] = s.y; ct_b[pb + 2] = s.z; ct_b[pb + 3] = s.w;
        }
        char4 q0h = xb0.q[4 + cx], q1h = xb1.q[4 + cx];
        ct_a[0] = q0h.x; ct_a[1] = q0h.y; ct_a[2] = q0h.z; ct_a[3] = q0h.w;
        ct_a[4] = q1h.x; ct_a[5] = q1h.y; ct_a[6] = q1h.z; ct_a[7] = q1h.w;
        op_acc.run(ct_a, ct_b, acc);

        const device half* dbase = reinterpret_cast<const device half*>(bp + 512ul);
        float dw[8];
        #pragma unroll
        for (int j = 0; j < 8; ++j) dw[j] = float(dbase[d_idx[j]]);
        #pragma unroll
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
                + (ulong(sm_tids[m]) * ulong(p.n_used) + ulong(sm_sids[m])) * ulong(n_tiles_ff) + ulong(n_tile);
            nax_store_q8_1_from_simd(sm_g[m][lane], lane, dst);
        }
    }
}

kernel void mtl_nax_moe_dn_grouped_tp(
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
    int t0 = int(tgid.z) * 16;
    if (cnt == 0 || t0 >= cnt) return;
    int nt = min(16, cnt - t0);
    int off0 = exp_offsets[exp_id] + t0;

    int n_tile = int(tgid.x);
    int row_base = n_tile * 32;
    if (row_base >= p.n_embd) return;
    int nblk_ff = p.n_ff >> 5;
    int n_tiles_e = p.n_embd >> 5;
    ulong tile_bytes = ulong(nblk_ff) * 576ul;
    const device uchar* tbase = W + (ulong(exp_id) * ulong(n_tiles_e) + ulong(n_tile)) * tile_bytes;

    threadgroup int sm_tids[16];
    threadgroup int sm_sids[16];
    threadgroup float sm_wts[16];
    threadgroup float sm_p[16][32];
    uint tid = uint(sg) * 32u + uint(lane);
    if (int(tid) < nt) {
        sm_tids[tid] = tok_sorted[off0 + int(tid)];
        sm_sids[tid] = slot_sorted[off0 + int(tid)];
        sm_wts[tid] = wt_sorted[off0 + int(tid)];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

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
    int d_idx[8];
    #pragma unroll
    for (int h = 0; h < 2; ++h) {
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            int lc = int(coord.x) + h * 16 + j;
            d_idx[h * 4 + j] = (lc & 7) * 4 + (lc >> 3);
        }
    }
    int r0 = min(int(coord.y), nt - 1);
    int r1 = min(int(coord.y) + 8, nt - 1);
    ulong a0 = (ulong(sm_tids[r0]) * ulong(p.n_used) + ulong(sm_sids[r0])) * ulong(nblk_ff);
    ulong a1 = (ulong(sm_tids[r1]) * ulong(p.n_used) + ulong(sm_sids[r1])) * ulong(nblk_ff);

    for (int b = int(sg); b < nblk_ff; b += 2) {
        const device uchar* bp = tbase + ulong(b) * 576ul;
        uint4 wv = reinterpret_cast<const device uint4*>(bp)[lane];
        uint w[4] = {wv.x, wv.y, wv.z, wv.w};
        #pragma unroll
        for (int q = 0; q < 4; ++q) {
            char4 s = char4(as_type<uchar4>(w[q] & 0x0f0f0f0fu)) - char4(8);
            int pb = (q >> 1) * 8 + (q & 1) * 4;
            ct_b[pb + 0] = s.x; ct_b[pb + 1] = s.y; ct_b[pb + 2] = s.z; ct_b[pb + 3] = s.w;
        }
        const device q8_1_blk& xb0 = act_q[a0 + ulong(b)];
        const device q8_1_blk& xb1 = act_q[a1 + ulong(b)];
        float sa[2] = {xb0.d, xb1.d};
        char4 q0 = xb0.q[cx], q1 = xb1.q[cx];
        ct_a[0] = q0.x; ct_a[1] = q0.y; ct_a[2] = q0.z; ct_a[3] = q0.w;
        ct_a[4] = q1.x; ct_a[5] = q1.y; ct_a[6] = q1.z; ct_a[7] = q1.w;
        op_set.run(ct_a, ct_b, acc);

        #pragma unroll
        for (int q = 0; q < 4; ++q) {
            char4 s = char4(as_type<uchar4>((w[q] >> 4) & 0x0f0f0f0fu)) - char4(8);
            int pb = (q >> 1) * 8 + (q & 1) * 4;
            ct_b[pb + 0] = s.x; ct_b[pb + 1] = s.y; ct_b[pb + 2] = s.z; ct_b[pb + 3] = s.w;
        }
        char4 q0h = xb0.q[4 + cx], q1h = xb1.q[4 + cx];
        ct_a[0] = q0h.x; ct_a[1] = q0h.y; ct_a[2] = q0h.z; ct_a[3] = q0h.w;
        ct_a[4] = q1h.x; ct_a[5] = q1h.y; ct_a[6] = q1h.z; ct_a[7] = q1h.w;
        op_acc.run(ct_a, ct_b, acc);

        const device half* dbase = reinterpret_cast<const device half*>(bp + 512ul);
        float dw[8];
        #pragma unroll
        for (int j = 0; j < 8; ++j) dw[j] = float(dbase[d_idx[j]]);
        #pragma unroll
        for (int e = 0; e < 16; ++e) {
            int r = (e & 7) >> 2;
            int col_i = (e >> 3) * 4 + (e & 3);
            cf[e] = fma(sa[r] * dw[col_i], float(acc[e]), cf[e]);
        }
    }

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
                if (p.use_slots) y_out[(ulong(sm_tids[lm]) * ulong(p.n_used) + ulong(sm_sids[lm])) * ulong(p.n_embd) + ulong(gn)] = val;
                else nax_atomic_add_f32(&y_out[ulong(sm_tids[lm]) * ulong(p.n_embd) + ulong(gn)], val);
            }
        }
    }
}

kernel void mtl_nax_moe_gu_prefill_tp(
    const device uchar* W [[buffer(0)]],
    const device float* scales [[buffer(1)]],
    device half* x_sorted [[buffer(2)]],
    const device int* exp_counts [[buffer(3)]],
    const device int* exp_offsets [[buffer(4)]],
    device half* act_sorted [[buffer(5)]],
    constant MoeGuParams& p [[buffer(6)]],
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
    int n_sg = int(sg >> 1);
    int is_up = int(sg & 1);
    int n_tile = int(tgid.x) * 2 + n_sg;
    int row_base = n_tile * 32;
    if (row_base >= p.n_ff) return;

    int nblk_k = p.k >> 5;
    int n_tiles_ff = p.n_ff >> 5;
    float sc = p.has_scales ? scales[exp_id] : 1.0f;
    ulong tile_bytes = ulong(nblk_k) * 576ul;
    ulong exp_tiles = ulong(2 * n_tiles_ff);
    const device uchar* tbase = W + (ulong(exp_id) * exp_tiles + ulong(n_tile + is_up * n_tiles_ff)) * tile_bytes;
    int cy = int(((lane >> 1u) & 3u) | ((lane >> 2u) & 4u));

    int n_routes_pad = p.B * p.n_used + 128;
    tensor<device half, dextents<int, 2>, tensor_inline> tA(x_sorted, dextents<int, 2>(p.k, n_routes_pad));
    constexpr auto desc = matmul2d_descriptor(32, 32, 32, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroup> op;
    auto ct_b = op.template get_right_input_cooperative_tensor<half, half, float>();
    auto acc = op.template get_destination_cooperative_tensor<nax_unqual_t<decltype(tA)>, nax_unqual_t<decltype(ct_b)>, float>();

    threadgroup float sm_g[2][2][32 * 32];

    for (int t0 = z_id * 32; t0 < cnt; t0 += nz * 32) {
        int nt = min(32, cnt - t0);
        int m0 = off0 + t0;
        for (ushort e = 0; e < acc.get_capacity(); ++e) acc[e] = 0.0f;
        uint4 wv = reinterpret_cast<const device uint4*>(tbase)[lane];
        half4 dw = reinterpret_cast<const device half4*>(tbase + 512ul)[cy];
        for (int b = 0; b < nblk_k; ++b) {
            uint w[4] = {wv.x, wv.y, wv.z, wv.w};
            half d[4] = {dw.x, dw.y, dw.z, dw.w};
            uint4 wv_next;
            half4 dw_next;
            if (b + 1 < nblk_k) {
                const device uchar* bpn = tbase + ulong(b + 1) * 576ul;
                wv_next = reinterpret_cast<const device uint4*>(bpn)[lane];
                dw_next = reinterpret_cast<const device half4*>(bpn + 512ul)[cy];
            }
            #pragma unroll
            for (int q = 0; q < 4; ++q) {
                half4 dv = half4(d[q]);
                half4 md = dv * half(-8.0h);
                half4 lo = fma(half4(as_type<uchar4>(w[q] & 0x0f0f0f0fu)), dv, md);
                half4 hi = fma(half4(as_type<uchar4>((w[q] >> 4) & 0x0f0f0f0fu)), dv, md);
                int pb = q * 4;
                ct_b[pb + 0] = lo.x; ct_b[pb + 1] = lo.y; ct_b[pb + 2] = lo.z; ct_b[pb + 3] = lo.w;
                ct_b[16 + pb + 0] = hi.x; ct_b[16 + pb + 1] = hi.y; ct_b[16 + pb + 2] = hi.z; ct_b[16 + pb + 3] = hi.w;
            }
            auto sA = tA.slice(b * 32, m0);
            op.run(sA, ct_b, acc);
            wv = wv_next;
            dw = dw_next;
        }
        tensor<threadgroup float, dextents<int, 2>, tensor_inline> tS(&sm_g[n_sg][is_up][0], dextents<int, 2>(32, 32));
        acc.store(tS);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (row_base + int(lane) < p.n_ff) {
            for (int lm = is_up; lm < nt; lm += 2) {
                float gv = sm_g[n_sg][0][lm * 32 + int(lane)] * sc;
                float uv = sm_g[n_sg][1][lm * 32 + int(lane)] * sc;
                act_sorted[ulong(m0 + lm) * ulong(p.n_ff) + ulong(row_base + int(lane))] = half(nax_moe_situ(gv, uv, p.beta, p.lb));
            }
        }
        if (t0 + nz * 32 < cnt) threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

kernel void mtl_nax_moe_dn_prefill_tp(
    const device uchar* W [[buffer(0)]],
    device half* act_sorted [[buffer(1)]],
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
    int n_tile = int(tgid.x) * 4 + int(sg);
    int row_base = n_tile * 32;
    if (row_base >= p.n_embd) return;

    int nblk_ff = p.n_ff >> 5;
    int n_tiles_e = p.n_embd >> 5;
    ulong tile_bytes = ulong(nblk_ff) * 576ul;
    const device uchar* tbase = W + (ulong(exp_id) * ulong(n_tiles_e) + ulong(n_tile)) * tile_bytes;
    int cy = int(((lane >> 1u) & 3u) | ((lane >> 2u) & 4u));

    int n_routes_pad = p.B * p.n_used + 128;
    tensor<device half, dextents<int, 2>, tensor_inline> tA(act_sorted, dextents<int, 2>(p.n_ff, n_routes_pad));
    constexpr auto desc = matmul2d_descriptor(32, 32, 32, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroup> op;
    auto ct_b = op.template get_right_input_cooperative_tensor<half, half, float>();
    auto acc = op.template get_destination_cooperative_tensor<nax_unqual_t<decltype(tA)>, nax_unqual_t<decltype(ct_b)>, float>();

    threadgroup float sm_o[4][32 * 32];

    for (int t0 = z_id * 32; t0 < cnt; t0 += nz * 32) {
        int nt = min(32, cnt - t0);
        int m0 = off0 + t0;
        for (ushort e = 0; e < acc.get_capacity(); ++e) acc[e] = 0.0f;

        uint4 wv = reinterpret_cast<const device uint4*>(tbase)[lane];
        half4 dw = reinterpret_cast<const device half4*>(tbase + 512ul)[cy];
        for (int b = 0; b < nblk_ff; ++b) {
            uint w[4] = {wv.x, wv.y, wv.z, wv.w};
            half d[4] = {dw.x, dw.y, dw.z, dw.w};
            uint4 wv_next;
            half4 dw_next;
            if (b + 1 < nblk_ff) {
                const device uchar* bpn = tbase + ulong(b + 1) * 576ul;
                wv_next = reinterpret_cast<const device uint4*>(bpn)[lane];
                dw_next = reinterpret_cast<const device half4*>(bpn + 512ul)[cy];
            }
            #pragma unroll
            for (int q = 0; q < 4; ++q) {
                half4 dv = half4(d[q]);
                half4 md = dv * half(-8.0h);
                half4 lo = fma(half4(as_type<uchar4>(w[q] & 0x0f0f0f0fu)), dv, md);
                half4 hi = fma(half4(as_type<uchar4>((w[q] >> 4) & 0x0f0f0f0fu)), dv, md);
                int pb = q * 4;
                ct_b[pb + 0] = lo.x; ct_b[pb + 1] = lo.y; ct_b[pb + 2] = lo.z; ct_b[pb + 3] = lo.w;
                ct_b[16 + pb + 0] = hi.x; ct_b[16 + pb + 1] = hi.y; ct_b[16 + pb + 2] = hi.z; ct_b[16 + pb + 3] = hi.w;
            }
            auto sA = tA.slice(b * 32, m0);
            op.run(sA, ct_b, acc);
            wv = wv_next;
            dw = dw_next;
        }

        int gn = row_base + int(lane);
        tensor<threadgroup float, dextents<int, 2>, tensor_inline> tS(&sm_o[sg][0], dextents<int, 2>(32, 32));
        acc.store(tS);
        simdgroup_barrier(mem_flags::mem_threadgroup);
        if (gn < p.n_embd) {
            for (int lm = 0; lm < nt; ++lm) {
                int r = m0 + lm;
                float val = sm_o[sg][lm * 32 + int(lane)] * wt_sorted[r];
                if (p.use_slots == 2) reinterpret_cast<device half*>(y_out)[(ulong(tok_sorted[r]) * ulong(p.n_used) + ulong(slot_sorted[r])) * ulong(p.n_embd) + ulong(gn)] = half(val);
                else if (p.use_slots) y_out[(ulong(tok_sorted[r]) * ulong(p.n_used) + ulong(slot_sorted[r])) * ulong(p.n_embd) + ulong(gn)] = val;
                else nax_atomic_add_f32(&y_out[ulong(tok_sorted[r]) * ulong(p.n_embd) + ulong(gn)], val);
            }
        }
        if (t0 + nz * 32 < cnt) simdgroup_barrier(mem_flags::mem_threadgroup);
    }
}

kernel void mtl_nax_moe_gu_grouped_tp_f16(
    const device uchar* W [[buffer(0)]],
    const device float* scales [[buffer(1)]],
    device half* x_sorted [[buffer(2)]],
    const device int* exp_counts [[buffer(3)]],
    const device int* exp_offsets [[buffer(4)]],
    device half* act_sorted [[buffer(5)]],
    constant MoeGuParams& p [[buffer(6)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    ushort lane [[thread_index_in_simdgroup]],
    ushort sg [[simdgroup_index_in_threadgroup]]
) {
    int exp_id = exp_counts[128 + int(tgid.y)];
    if (exp_id < 0) return;
    int cnt = exp_counts[exp_id];
    int t0 = int(tgid.z) * 16;
    if (cnt == 0 || t0 >= cnt) return;
    int nt = min(16, cnt - t0);
    int m0 = exp_offsets[exp_id] + t0;

    int n_tile = int(tgid.x);
    int row_base = n_tile * 32;
    if (row_base >= p.n_ff) return;
    int nblk_k = p.k >> 5;
    int n_tiles_ff = p.n_ff >> 5;
    float sc = p.has_scales ? scales[exp_id] : 1.0f;
    ulong tile_bytes = ulong(nblk_k) * 576ul;
    ulong exp_tiles = ulong(2 * n_tiles_ff);
    const device uchar* tbase = W + (ulong(exp_id) * exp_tiles + ulong(n_tile + int(sg) * n_tiles_ff)) * tile_bytes;
    int cy = int(((lane >> 1u) & 3u) | ((lane >> 2u) & 4u));

    int n_routes_pad = p.B * p.n_used + 64;
    tensor<device half, dextents<int, 2>, tensor_inline> tA(x_sorted, dextents<int, 2>(p.k, n_routes_pad));
    constexpr auto desc = matmul2d_descriptor(16, 32, 32, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroup> op;
    auto ct_b = op.template get_right_input_cooperative_tensor<half, half, float>();
    auto acc = op.template get_destination_cooperative_tensor<nax_unqual_t<decltype(tA)>, nax_unqual_t<decltype(ct_b)>, float>();
    for (ushort e = 0; e < acc.get_capacity(); ++e) acc[e] = 0.0f;

    for (int b = 0; b < nblk_k; ++b) {
        const device uchar* bp = tbase + ulong(b) * 576ul;
        uint4 wv = reinterpret_cast<const device uint4*>(bp)[lane];
        half4 dw = reinterpret_cast<const device half4*>(bp + 512ul)[cy];
        uint w[4] = {wv.x, wv.y, wv.z, wv.w};
        half d[4] = {dw.x, dw.y, dw.z, dw.w};
        #pragma unroll
        for (int q = 0; q < 4; ++q) {
            half4 dv = half4(d[q]);
            half4 md = dv * half(-8.0h);
            half4 lo = fma(half4(as_type<uchar4>(w[q] & 0x0f0f0f0fu)), dv, md);
            half4 hi = fma(half4(as_type<uchar4>((w[q] >> 4) & 0x0f0f0f0fu)), dv, md);
            int pb = q * 4;
            ct_b[pb + 0] = lo.x; ct_b[pb + 1] = lo.y; ct_b[pb + 2] = lo.z; ct_b[pb + 3] = lo.w;
            ct_b[16 + pb + 0] = hi.x; ct_b[16 + pb + 1] = hi.y; ct_b[16 + pb + 2] = hi.z; ct_b[16 + pb + 3] = hi.w;
        }
        auto sA = tA.slice(b * 32, m0);
        op.run(sA, ct_b, acc);
    }

    threadgroup float sm_g[2][16 * 32];
    tensor<threadgroup float, dextents<int, 2>, tensor_inline> tS(&sm_g[sg][0], dextents<int, 2>(32, 16));
    acc.store(tS);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (row_base + int(lane) < p.n_ff) {
        for (int lm = int(sg); lm < nt; lm += 2) {
            float gv = sm_g[0][lm * 32 + int(lane)] * sc;
            float uv = sm_g[1][lm * 32 + int(lane)] * sc;
            act_sorted[ulong(m0 + lm) * ulong(p.n_ff) + ulong(row_base + int(lane))] = half(nax_moe_situ(gv, uv, p.beta, p.lb));
        }
    }
}

kernel void mtl_nax_moe_dn_grouped_tp_f16(
    const device uchar* W [[buffer(0)]],
    device half* act_sorted [[buffer(1)]],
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
    int t0 = int(tgid.z) * 16;
    if (cnt == 0 || t0 >= cnt) return;
    int nt = min(16, cnt - t0);
    int m0 = exp_offsets[exp_id] + t0;

    int n_tile = int(tgid.x);
    int row_base = n_tile * 32;
    if (row_base >= p.n_embd) return;
    int nblk_ff = p.n_ff >> 5;
    int n_tiles_e = p.n_embd >> 5;
    ulong tile_bytes = ulong(nblk_ff) * 576ul;
    const device uchar* tbase = W + (ulong(exp_id) * ulong(n_tiles_e) + ulong(n_tile)) * tile_bytes;
    int cy = int(((lane >> 1u) & 3u) | ((lane >> 2u) & 4u));

    int n_routes_pad = p.B * p.n_used + 64;
    tensor<device half, dextents<int, 2>, tensor_inline> tA(act_sorted, dextents<int, 2>(p.n_ff, n_routes_pad));
    constexpr auto desc = matmul2d_descriptor(16, 32, 32, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroup> op;
    auto ct_b = op.template get_right_input_cooperative_tensor<half, half, float>();
    auto acc = op.template get_destination_cooperative_tensor<nax_unqual_t<decltype(tA)>, nax_unqual_t<decltype(ct_b)>, float>();
    for (ushort e = 0; e < acc.get_capacity(); ++e) acc[e] = 0.0f;

    for (int b = int(sg); b < nblk_ff; b += 2) {
        const device uchar* bp = tbase + ulong(b) * 576ul;
        uint4 wv = reinterpret_cast<const device uint4*>(bp)[lane];
        half4 dw = reinterpret_cast<const device half4*>(bp + 512ul)[cy];
        uint w[4] = {wv.x, wv.y, wv.z, wv.w};
        half d[4] = {dw.x, dw.y, dw.z, dw.w};
        #pragma unroll
        for (int q = 0; q < 4; ++q) {
            half4 dv = half4(d[q]);
            half4 md = dv * half(-8.0h);
            half4 lo = fma(half4(as_type<uchar4>(w[q] & 0x0f0f0f0fu)), dv, md);
            half4 hi = fma(half4(as_type<uchar4>((w[q] >> 4) & 0x0f0f0f0fu)), dv, md);
            int pb = q * 4;
            ct_b[pb + 0] = lo.x; ct_b[pb + 1] = lo.y; ct_b[pb + 2] = lo.z; ct_b[pb + 3] = lo.w;
            ct_b[16 + pb + 0] = hi.x; ct_b[16 + pb + 1] = hi.y; ct_b[16 + pb + 2] = hi.z; ct_b[16 + pb + 3] = hi.w;
        }
        auto sA = tA.slice(b * 32, m0);
        op.run(sA, ct_b, acc);
    }

    threadgroup float sm_p[2][16 * 32];
    tensor<threadgroup float, dextents<int, 2>, tensor_inline> tS(&sm_p[sg][0], dextents<int, 2>(32, 16));
    acc.store(tS);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    int gn = row_base + int(lane);
    if (gn < p.n_embd) {
        for (int lm = int(sg); lm < nt; lm += 2) {
            int r = m0 + lm;
            float val = (sm_p[0][lm * 32 + int(lane)] + sm_p[1][lm * 32 + int(lane)]) * wt_sorted[r];
            if (p.use_slots) y_out[(ulong(tok_sorted[r]) * ulong(p.n_used) + ulong(slot_sorted[r])) * ulong(p.n_embd) + ulong(gn)] = val;
            else nax_atomic_add_f32(&y_out[ulong(tok_sorted[r]) * ulong(p.n_embd) + ulong(gn)], val);
        }
    }
}

kernel void mtl_nax_gemv_q4_0_tp_b1(
    const device uchar* W [[buffer(0)]],
    const device q8_1_blk* xq [[buffer(1)]],
    device float* Y [[buffer(2)]],
    constant GemmParams& p [[buffer(3)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    int nt0 = int(tgid) * 2;
    int row0 = nt0 * 32;
    if (row0 >= p.n) return;
    bool has1 = (row0 + 32 < p.n);
    int nblk = p.k >> 5;
    ulong tile_bytes = ulong(nblk) * 576ul;
    const device uchar* t0 = W + ulong(nt0) * tile_bytes;
    const device uchar* t1 = has1 ? (t0 + tile_bytes) : t0;
    uint wid = tid >> 5;
    uint lane = tid & 31u;
    int cx = int((lane & 1u) | ((lane >> 2u) & 2u));
    int cy = int(((lane >> 1u) & 3u) | ((lane >> 2u) & 4u));
    float a0[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float a1[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    int chunk = (nblk + 3) >> 2;
    int b0 = int(wid) * chunk;
    int b1 = min(nblk, b0 + chunk);
    for (int b = b0; b < b1; ++b) {
        const device uchar* bp0 = t0 + ulong(b) * 576ul;
        uint4 wv0 = reinterpret_cast<const device uint4*>(bp0)[lane];
        half4 dw0 = reinterpret_cast<const device half4*>(bp0 + 512ul)[cy];
        const device q8_1_blk& xb = xq[b];
        half4 hqlo = half4(xb.q[cx]);
        half4 hqhi = half4(xb.q[4 + cx]);
        float xd = xb.d;
        half2 h2 = (hqlo.xy + hqlo.zw) + (hqhi.xy + hqhi.zw);
        half mq8 = half(-8.0h) * (h2.x + h2.y);
        uint w0[4] = {wv0.x, wv0.y, wv0.z, wv0.w};
        float d0[4] = {float(dw0.x) * xd, float(dw0.y) * xd, float(dw0.z) * xd, float(dw0.w) * xd};
        #pragma unroll
        for (int q = 0; q < 4; ++q) {
            half4 p0 = fma(half4(as_type<uchar4>(w0[q] & 0x0f0f0f0fu)), hqlo, half4(as_type<uchar4>((w0[q] >> 4) & 0x0f0f0f0fu)) * hqhi);
            half2 p02 = p0.xy + p0.zw;
            a0[q] = fma(d0[q], float((p02.x + p02.y) + mq8), a0[q]);
        }
        if (has1) {
            const device uchar* bp1 = t1 + ulong(b) * 576ul;
            uint4 wv1 = reinterpret_cast<const device uint4*>(bp1)[lane];
            half4 dw1 = reinterpret_cast<const device half4*>(bp1 + 512ul)[cy];
            uint w1[4] = {wv1.x, wv1.y, wv1.z, wv1.w};
            float d1[4] = {float(dw1.x) * xd, float(dw1.y) * xd, float(dw1.z) * xd, float(dw1.w) * xd};
            #pragma unroll
            for (int q = 0; q < 4; ++q) {
                half4 p1 = fma(half4(as_type<uchar4>(w1[q] & 0x0f0f0f0fu)), hqlo, half4(as_type<uchar4>((w1[q] >> 4) & 0x0f0f0f0fu)) * hqhi);
                half2 p12 = p1.xy + p1.zw;
                a1[q] = fma(d1[q], float((p12.x + p12.y) + mq8), a1[q]);
            }
        }
    }
    #pragma unroll
    for (int q = 0; q < 4; ++q) {
        a0[q] += simd_shuffle_xor(a0[q], 1u);
        a0[q] += simd_shuffle_xor(a0[q], 8u);
        a1[q] += simd_shuffle_xor(a1[q], 1u);
        a1[q] += simd_shuffle_xor(a1[q], 8u);
    }
    threadgroup float sm[2][4][32];
    if (cx == 0) {
        for (int q = 0; q < 4; ++q) {
            sm[0][wid][cy + q * 8] = a0[q];
            sm[1][wid][cy + q * 8] = a1[q];
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid < 32u) {
        if (row0 + int(tid) < p.n) Y[row0 + int(tid)] = sm[0][0][tid] + sm[0][1][tid] + sm[0][2][tid] + sm[0][3][tid];
        if (has1 && row0 + 32 + int(tid) < p.n) Y[row0 + 32 + int(tid)] = sm[1][0][tid] + sm[1][1][tid] + sm[1][2][tid] + sm[1][3][tid];
    }
}

kernel void mtl_nax_gemm_q4_0_tp_f16_b16(
    const device uchar* W [[buffer(0)]],
    device half* Xh [[buffer(1)]],
    device float* Y [[buffer(2)]],
    constant GemmParams& p [[buffer(3)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    ushort lane [[thread_index_in_simdgroup]],
    ushort sg [[simdgroup_index_in_threadgroup]]
) {
    int m_base = int(tgid.y) * 16;
    if (m_base >= p.B) return;
    int m_cnt = min(16, p.B - m_base);
    int ks = int(sg);
    int n_tile = int(tgid.x);
    int row_base = n_tile * 32;
    int nblk = p.k >> 5;
    ulong tile_bytes = ulong(nblk) * 576ul;
    int cy = int(((lane >> 1u) & 3u) | ((lane >> 2u) & 4u));
    threadgroup float sm_p[4][16 * 32];

    if (row_base < p.n) {
        const device uchar* tbase = W + ulong(n_tile) * tile_bytes;
        tensor<device half, dextents<int, 2>, tensor_inline> tA(Xh, dextents<int, 2>(p.k, p.B + 64));
        constexpr auto desc = matmul2d_descriptor(16, 32, 32, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
        matmul2d<desc, execution_simdgroup> op;
        auto ct_b = op.template get_right_input_cooperative_tensor<half, half, float>();
        auto acc = op.template get_destination_cooperative_tensor<nax_unqual_t<decltype(tA)>, nax_unqual_t<decltype(ct_b)>, float>();
        for (ushort e = 0; e < acc.get_capacity(); ++e) acc[e] = 0.0f;

        int chunk = (nblk + 3) >> 2;
        int b0 = ks * chunk;
        int b1 = min(nblk, b0 + chunk);
        if (b0 < b1) {
            const device uchar* bp = tbase + ulong(b0) * 576ul;
            uint4 wv = reinterpret_cast<const device uint4*>(bp)[lane];
            half4 dw = reinterpret_cast<const device half4*>(bp + 512ul)[cy];
            for (int b = b0; b < b1; ++b) {
                uint w[4] = {wv.x, wv.y, wv.z, wv.w};
                half d[4] = {dw.x, dw.y, dw.z, dw.w};
                uint4 wv_next;
                half4 dw_next;
                if (b + 1 < b1) {
                    const device uchar* bp_next = tbase + ulong(b + 1) * 576ul;
                    wv_next = reinterpret_cast<const device uint4*>(bp_next)[lane];
                    dw_next = reinterpret_cast<const device half4*>(bp_next + 512ul)[cy];
                }
                #pragma unroll
                for (int q = 0; q < 4; ++q) {
                    half4 dv = half4(d[q]);
                    half4 md = dv * half(-8.0h);
                    half4 lo = fma(half4(as_type<uchar4>(w[q] & 0x0f0f0f0fu)), dv, md);
                    half4 hi = fma(half4(as_type<uchar4>((w[q] >> 4) & 0x0f0f0f0fu)), dv, md);
                    int pb = q * 4;
                    ct_b[pb + 0] = lo.x; ct_b[pb + 1] = lo.y; ct_b[pb + 2] = lo.z; ct_b[pb + 3] = lo.w;
                    ct_b[16 + pb + 0] = hi.x; ct_b[16 + pb + 1] = hi.y; ct_b[16 + pb + 2] = hi.z; ct_b[16 + pb + 3] = hi.w;
                }
                auto sA = tA.slice(b * 32, m_base);
                op.run(sA, ct_b, acc);
                wv = wv_next;
                dw = dw_next;
            }
        }
        tensor<threadgroup float, dextents<int, 2>, tensor_inline> tS(&sm_p[sg][0], dextents<int, 2>(32, 16));
        acc.store(tS);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (row_base + int(lane) < p.n) {
        for (int lm = ks; lm < m_cnt; lm += 4) {
            int off = lm * 32 + int(lane);
            Y[ulong(m_base + lm) * ulong(p.n) + ulong(row_base + int(lane))] = (sm_p[0][off] + sm_p[1][off]) + (sm_p[2][off] + sm_p[3][off]);
        }
    }
}

kernel void mtl_nax_gemm_q4_0_tp_f16_pf(
    const device uchar* W [[buffer(0)]],
    device half* Xh [[buffer(1)]],
    device float* Y [[buffer(2)]],
    constant GemmParams& p [[buffer(3)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    ushort lane [[thread_index_in_simdgroup]],
    ushort sg [[simdgroup_index_in_threadgroup]]
) {
    uint gx = uint((p.n + 63) >> 6);
    uint gy = uint((p.B + 63) >> 6);
    uint at = tgid.y * 16u + tgid.x;
    if (at >= gx * gy) return;
    uint2 tile = nax_f16_band2(at, gx, gy);
    int m_sg = int(sg >> 1);
    int n_sg = int(sg & 1);
    int m0 = int(tile.y) * 64 + m_sg * 32;
    int n_tile = int(tile.x) * 2 + n_sg;
    int row_base = n_tile * 32;
    if (m0 >= p.B || row_base >= p.n) return;

    int nblk = p.k >> 5;
    ulong tile_bytes = ulong(nblk) * 576ul;
    const device uchar* tbase = W + ulong(n_tile) * tile_bytes;
    int cy = int(((lane >> 1u) & 3u) | ((lane >> 2u) & 4u));

    tensor<device half, dextents<int, 2>, tensor_inline> tA(Xh, dextents<int, 2>(p.k, p.B + 64));
    constexpr auto desc = matmul2d_descriptor(32, 32, 32, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroup> op;
    auto ct_b = op.template get_right_input_cooperative_tensor<half, half, float>();
    auto acc = op.template get_destination_cooperative_tensor<nax_unqual_t<decltype(tA)>, nax_unqual_t<decltype(ct_b)>, float>();
    for (ushort e = 0; e < acc.get_capacity(); ++e) acc[e] = 0.0f;

    for (int b = 0; b < nblk; ++b) {
        const device uchar* bp = tbase + ulong(b) * 576ul;
        uint4 wv = reinterpret_cast<const device uint4*>(bp)[lane];
        half4 dw = reinterpret_cast<const device half4*>(bp + 512ul)[cy];
        uint w[4] = {wv.x, wv.y, wv.z, wv.w};
        half d[4] = {dw.x, dw.y, dw.z, dw.w};
        #pragma unroll
        for (int q = 0; q < 4; ++q) {
            half4 dv = half4(d[q]);
            half4 md = dv * half(-8.0h);
            half4 lo = fma(half4(as_type<uchar4>(w[q] & 0x0f0f0f0fu)), dv, md);
            half4 hi = fma(half4(as_type<uchar4>((w[q] >> 4) & 0x0f0f0f0fu)), dv, md);
            int pb = q * 4;
            ct_b[pb + 0] = lo.x; ct_b[pb + 1] = lo.y; ct_b[pb + 2] = lo.z; ct_b[pb + 3] = lo.w;
            ct_b[16 + pb + 0] = hi.x; ct_b[16 + pb + 1] = hi.y; ct_b[16 + pb + 2] = hi.z; ct_b[16 + pb + 3] = hi.w;
        }
        auto sA = tA.slice(b * 32, m0);
        op.run(sA, ct_b, acc);
    }

    if (m0 + 32 <= p.B && row_base + 32 <= p.n) {
        tensor<device float, dextents<int, 2>, tensor_inline> tC(Y, dextents<int, 2>(p.n, p.B));
        auto sC = tC.slice(row_base, m0);
        acc.store(sC);
    } else {
        for (ushort e = 0; e < acc.get_capacity(); ++e) {
            if (!acc.is_valid_element(e)) continue;
            auto idx = acc.get_multidimensional_index(e);
            int gm = m0 + int(idx[1]);
            int gn = row_base + int(idx[0]);
            if (gm < p.B && gn < p.n) Y[ulong(gm) * ulong(p.n) + ulong(gn)] = float(acc[e]);
        }
    }
}

kernel void mtl_nax_gemm_f16_b16(
    device half* W [[buffer(0)]],
    device half* X [[buffer(1)]],
    device float* Y [[buffer(2)]],
    constant GemmParams& p [[buffer(3)]],
    uint tgid [[threadgroup_position_in_grid]],
    ushort lane [[thread_index_in_simdgroup]],
    ushort sg [[simdgroup_index_in_threadgroup]]
) {
    int n0 = int(tgid) * 32;
    if (n0 >= p.n) return;
    tensor<device half, dextents<int, 2>, tensor_inline> tA(X, dextents<int, 2>(p.k, p.B + 64));
    tensor<device half, dextents<int, 2>, tensor_inline> tB(W, dextents<int, 2>(p.k, p.n));
    constexpr auto desc = matmul2d_descriptor(16, 32, 64, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroup> op;
    auto acc = op.template get_destination_cooperative_tensor<nax_unqual_t<decltype(tA)>, nax_unqual_t<decltype(tB)>, float>();
    for (ushort e = 0; e < acc.get_capacity(); ++e) acc[e] = 0.0f;
    for (int k0 = int(sg) * 64; k0 < p.k; k0 += 128) {
        auto sA = tA.slice(k0, 0);
        auto sB = tB.slice(k0, n0);
        op.run(sA, sB, acc);
    }
    threadgroup float sm_p[2][16 * 32];
    tensor<threadgroup float, dextents<int, 2>, tensor_inline> tS(&sm_p[sg][0], dextents<int, 2>(32, 16));
    acc.store(tS);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (n0 + int(lane) < p.n) {
        for (int lm = int(sg); lm < p.B; lm += 2) {
            Y[ulong(lm) * ulong(p.n) + ulong(n0 + int(lane))] = sm_p[0][lm * 32 + int(lane)] + sm_p[1][lm * 32 + int(lane)];
        }
    }
}

kernel void mtl_nax_q4_0_tp_dequant_f16(
    const device uchar* W [[buffer(0)]],
    device half* dst [[buffer(1)]],
    constant GemmParams& p [[buffer(2)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    ushort lane [[thread_index_in_simdgroup]],
    ushort sg [[simdgroup_index_in_threadgroup]]
) {
    int n_tile = int(tgid.x);
    int b = int(tgid.y) * 4 + int(sg);
    int nblk = p.k >> 5;
    int row_base = n_tile * 32;
    if (row_base >= p.n || b >= nblk) return;
    ulong tile_bytes = ulong(nblk) * 576ul;
    const device uchar* bp = W + ulong(n_tile) * tile_bytes + ulong(b) * 576ul;
    int cx = int((lane & 1u) | ((lane >> 2u) & 2u));
    int cy = int(((lane >> 1u) & 3u) | ((lane >> 2u) & 4u));
    uint4 wv = reinterpret_cast<const device uint4*>(bp)[lane];
    half4 dw = reinterpret_cast<const device half4*>(bp + 512ul)[cy];
    uint w[4] = {wv.x, wv.y, wv.z, wv.w};
    half d[4] = {dw.x, dw.y, dw.z, dw.w};
    int k0 = b * 32 + cx * 4;
    #pragma unroll
    for (int q = 0; q < 4; ++q) {
        int row = row_base + cy + q * 8;
        half4 dv = half4(d[q]);
        half4 md = dv * half(-8.0h);
        half4 lo = fma(half4(as_type<uchar4>(w[q] & 0x0f0f0f0fu)), dv, md);
        half4 hi = fma(half4(as_type<uchar4>((w[q] >> 4) & 0x0f0f0f0fu)), dv, md);
        device half* rdst = dst + ulong(row) * ulong(p.k) + ulong(k0);
        *reinterpret_cast<device half4*>(rdst) = lo;
        *reinterpret_cast<device half4*>(rdst + 16) = hi;
    }
}

kernel void mtl_nax_gemm_f16_pf64_w(
    device half* W [[buffer(0)]],
    device half* X [[buffer(1)]],
    device float* Y [[buffer(2)]],
    constant GemmParams& p [[buffer(3)]],
    uint2 tgid [[threadgroup_position_in_grid]]
) {
    uint gx = uint((p.n + 63) >> 6);
    uint gy = uint((p.B + 63) >> 6);
    uint at = tgid.y * 16u + tgid.x;
    if (at >= gx * gy) return;
    uint2 tile = nax_f16_band2(at, gx, gy);
    int n0 = int(tile.x) * 64;
    int m0 = int(tile.y) * 64;
    if (m0 >= p.B || n0 >= p.n) return;
    tensor<device half, dextents<int, 2>, tensor_inline> tA(X, dextents<int, 2>(p.k, p.B));
    tensor<device half, dextents<int, 2>, tensor_inline> tB(W, dextents<int, 2>(p.k, p.n));
    constexpr auto desc = matmul2d_descriptor(64, 64, 64, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroups<4>> op;
    auto acc = op.template get_destination_cooperative_tensor<nax_unqual_t<decltype(tA)>, nax_unqual_t<decltype(tB)>, float>();
    for (ushort e = 0; e < acc.get_capacity(); ++e) acc[e] = 0.0f;
    for (int k0 = 0; k0 < p.k; k0 += 64) {
        auto sA = tA.slice(k0, m0);
        auto sB = tB.slice(k0, n0);
        op.run(sA, sB, acc);
    }
    if (m0 + 64 <= p.B && n0 + 64 <= p.n) {
        tensor<device float, dextents<int, 2>, tensor_inline> tC(Y, dextents<int, 2>(p.n, p.B));
        auto sC = tC.slice(n0, m0);
        acc.store(sC);
    } else {
        for (ushort e = 0; e < acc.get_capacity(); ++e) {
            if (!acc.is_valid_element(e)) continue;
            auto idx = acc.get_multidimensional_index(e);
            int gn = n0 + int(idx[0]), gm = m0 + int(idx[1]);
            if (gm < p.B && gn < p.n) Y[ulong(gm) * ulong(p.n) + ulong(gn)] = float(acc[e]);
        }
    }
}

kernel void mtl_nax_gemm_f16_pf128x64(
    device half* W [[buffer(0)]],
    device half* X [[buffer(1)]],
    device float* Y [[buffer(2)]],
    constant GemmParams& p [[buffer(3)]],
    uint2 tgid [[threadgroup_position_in_grid]]
) {
    uint gx = uint((p.n + 63) >> 6);
    uint gy = uint((p.B + 127) >> 7);
    uint at = tgid.y * 16u + tgid.x;
    if (at >= gx * gy) return;
    uint2 tile = nax_f16_band2(at, gx, gy);
    int n0 = int(tile.x) * 64;
    int m0 = int(tile.y) * 128;
    if (m0 >= p.B || n0 >= p.n) return;
    tensor<device half, dextents<int, 2>, tensor_inline> tA(X, dextents<int, 2>(p.k, p.B));
    tensor<device half, dextents<int, 2>, tensor_inline> tB(W, dextents<int, 2>(p.k, p.n));
    constexpr auto desc = matmul2d_descriptor(128, 64, 64, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroups<4>> op;
    auto acc = op.template get_destination_cooperative_tensor<nax_unqual_t<decltype(tA)>, nax_unqual_t<decltype(tB)>, float>();
    for (ushort e = 0; e < acc.get_capacity(); ++e) acc[e] = 0.0f;
    for (int k0 = 0; k0 < p.k; k0 += 64) {
        auto sA = tA.slice(k0, m0);
        auto sB = tB.slice(k0, n0);
        op.run(sA, sB, acc);
    }
    if (m0 + 128 <= p.B && n0 + 64 <= p.n) {
        tensor<device float, dextents<int, 2>, tensor_inline> tC(Y, dextents<int, 2>(p.n, p.B));
        auto sC = tC.slice(n0, m0);
        acc.store(sC);
    } else {
        for (ushort e = 0; e < acc.get_capacity(); ++e) {
            if (!acc.is_valid_element(e)) continue;
            auto idx = acc.get_multidimensional_index(e);
            int gn = n0 + int(idx[0]), gm = m0 + int(idx[1]);
            if (gm < p.B && gn < p.n) Y[ulong(gm) * ulong(p.n) + ulong(gn)] = float(acc[e]);
        }
    }
}

inline void nax_q2_swz16_f16(uint w, half2 dv, half2 m5d, threadgroup half2* dst) {
    dst[0] = fma(as_type<half2>(((w << 8) & 0x03000300u) | 0x44004400u), dv, m5d);
    dst[1] = fma(as_type<half2>(((w << 6) & 0x03000300u) | 0x44004400u), dv, m5d);
    dst[2] = fma(as_type<half2>(((w << 4) & 0x03000300u) | 0x44004400u), dv, m5d);
    dst[3] = fma(as_type<half2>(((w << 2) & 0x03000300u) | 0x44004400u), dv, m5d);
    dst[4] = fma(as_type<half2>((w & 0x03000300u) | 0x44004400u), dv, m5d);
    dst[5] = fma(as_type<half2>(((w >> 2) & 0x03000300u) | 0x44004400u), dv, m5d);
    dst[6] = fma(as_type<half2>(((w >> 4) & 0x03000300u) | 0x44004400u), dv, m5d);
    dst[7] = fma(as_type<half2>(((w >> 6) & 0x03000300u) | 0x44004400u), dv, m5d);
}

kernel void mtl_nax_gemm_q2_soa_pf128x64(
    const device uchar* W [[buffer(0)]],
    device half* X [[buffer(1)]],
    device float* Y [[buffer(2)]],
    constant GemmParams& p [[buffer(3)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    uint gx = uint((p.n + 63) >> 6);
    uint gy = uint((p.B + 127) >> 7);
    uint at = tgid.y * 16u + tgid.x;
    if (at >= gx * gy) return;
    uint2 tile = nax_f16_band2(at, gx, gy);
    int n0 = int(tile.x) * 64;
    int m0 = int(tile.y) * 128;
    if (m0 >= p.B || n0 >= p.n) return;
    int nblk = p.k >> 6;
    ulong rbytes = (ulong(nblk) * 18ul + 15ul) & ~15ul;
    threadgroup half smB[64][64];
    tensor<device half, dextents<int, 2>, tensor_inline> tA(X, dextents<int, 2>(p.k, p.B));
    tensor<threadgroup half, dextents<int, 2>, tensor_inline> tB(&smB[0][0], dextents<int, 2>(64, 64), array<int, 2>{1, 64});
    constexpr auto desc = matmul2d_descriptor(128, 64, 64, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroups<4>> op;
    auto acc = op.template get_destination_cooperative_tensor<nax_unqual_t<decltype(tA)>, nax_unqual_t<decltype(tB)>, float>();
    for (ushort e = 0; e < acc.get_capacity(); ++e) acc[e] = 0.0f;
    int br = int(tid >> 1);
    int bh = int(tid & 1u);
    int gn_b = n0 + br;
    const device uchar* wrow = (gn_b < p.n) ? (W + ulong(gn_b) * rbytes) : nullptr;
    const device uint4* wq4 = wrow ? reinterpret_cast<const device uint4*>(wrow) : nullptr;
    const device half* wd = wrow ? reinterpret_cast<const device half*>(wrow + ulong(nblk) * 16ul) : nullptr;
    uint4 wv_cur = (wq4 != nullptr && nblk > 0) ? wq4[0] : uint4(0u);
    half d_cur = (wd != nullptr && nblk > 0) ? wd[0] : half(0.0h);
    for (int b = 0; b < nblk; ++b) {
        threadgroup half2* db = reinterpret_cast<threadgroup half2*>(&smB[br][bh * 32]);
        if (wq4 != nullptr) {
            half2 dv = half2(d_cur);
            half2 m5d = half2(-5.0h) * dv;
            if (bh == 0) {
                nax_q2_swz16_f16(wv_cur.x, dv, m5d, db);
                nax_q2_swz16_f16(wv_cur.y, dv, m5d, db + 8);
            } else {
                nax_q2_swz16_f16(wv_cur.z, dv, m5d, db);
                nax_q2_swz16_f16(wv_cur.w, dv, m5d, db + 8);
            }
        } else {
            #pragma unroll
            for (int i = 0; i < 16; ++i) db[i] = half2(0.0h);
        }
        uint4 wv_nxt = (wq4 != nullptr && b + 1 < nblk) ? wq4[b + 1] : uint4(0u);
        half d_nxt = (wd != nullptr && b + 1 < nblk) ? wd[b + 1] : half(0.0h);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        auto sA = tA.slice(b * 64, m0);
        op.run(sA, tB, acc);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        wv_cur = wv_nxt;
        d_cur = d_nxt;
    }
    if (m0 + 128 <= p.B && n0 + 64 <= p.n) {
        tensor<device float, dextents<int, 2>, tensor_inline> tC(Y, dextents<int, 2>(p.n, p.B));
        auto sC = tC.slice(n0, m0);
        acc.store(sC);
    } else {
        for (ushort e = 0; e < acc.get_capacity(); ++e) {
            if (!acc.is_valid_element(e)) continue;
            auto idx = acc.get_multidimensional_index(e);
            int gn = n0 + int(idx[0]), gm = m0 + int(idx[1]);
            if (gm < p.B && gn < p.n) Y[ulong(gm) * ulong(p.n) + ulong(gn)] = float(acc[e]);
        }
    }
}

kernel void mtl_nax_gemm_q2_soa_pf64x64(
    const device uchar* W [[buffer(0)]],
    device half* X [[buffer(1)]],
    device float* Y [[buffer(2)]],
    constant GemmParams& p [[buffer(3)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    uint gx = uint((p.n + 63) >> 6);
    uint gy = uint((p.B + 63) >> 6);
    uint at = tgid.y * 16u + tgid.x;
    if (at >= gx * gy) return;
    uint2 tile = nax_f16_band2(at, gx, gy);
    int n0 = int(tile.x) * 64;
    int m0 = int(tile.y) * 64;
    if (m0 >= p.B || n0 >= p.n) return;
    int nblk = p.k >> 6;
    ulong rbytes = (ulong(nblk) * 18ul + 15ul) & ~15ul;
    threadgroup half smB[64][64];
    tensor<device half, dextents<int, 2>, tensor_inline> tA(X, dextents<int, 2>(p.k, p.B));
    tensor<threadgroup half, dextents<int, 2>, tensor_inline> tB(&smB[0][0], dextents<int, 2>(64, 64), array<int, 2>{1, 64});
    constexpr auto desc = matmul2d_descriptor(64, 64, 64, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroups<4>> op;
    auto acc = op.template get_destination_cooperative_tensor<nax_unqual_t<decltype(tA)>, nax_unqual_t<decltype(tB)>, float>();
    for (ushort e = 0; e < acc.get_capacity(); ++e) acc[e] = 0.0f;
    int br = int(tid >> 1);
    int bh = int(tid & 1u);
    int gn_b = n0 + br;
    const device uchar* wrow = (gn_b < p.n) ? (W + ulong(gn_b) * rbytes) : nullptr;
    const device uint4* wq4 = wrow ? reinterpret_cast<const device uint4*>(wrow) : nullptr;
    const device half* wd = wrow ? reinterpret_cast<const device half*>(wrow + ulong(nblk) * 16ul) : nullptr;
    uint4 wv_cur = (wq4 != nullptr && nblk > 0) ? wq4[0] : uint4(0u);
    half d_cur = (wd != nullptr && nblk > 0) ? wd[0] : half(0.0h);
    for (int b = 0; b < nblk; ++b) {
        threadgroup half2* db = reinterpret_cast<threadgroup half2*>(&smB[br][bh * 32]);
        if (wq4 != nullptr) {
            half2 dv = half2(d_cur);
            half2 m5d = half2(-5.0h) * dv;
            if (bh == 0) {
                nax_q2_swz16_f16(wv_cur.x, dv, m5d, db);
                nax_q2_swz16_f16(wv_cur.y, dv, m5d, db + 8);
            } else {
                nax_q2_swz16_f16(wv_cur.z, dv, m5d, db);
                nax_q2_swz16_f16(wv_cur.w, dv, m5d, db + 8);
            }
        } else {
            #pragma unroll
            for (int i = 0; i < 16; ++i) db[i] = half2(0.0h);
        }
        uint4 wv_nxt = (wq4 != nullptr && b + 1 < nblk) ? wq4[b + 1] : uint4(0u);
        half d_nxt = (wd != nullptr && b + 1 < nblk) ? wd[b + 1] : half(0.0h);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        auto sA = tA.slice(b * 64, m0);
        op.run(sA, tB, acc);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        wv_cur = wv_nxt;
        d_cur = d_nxt;
    }
    if (m0 + 64 <= p.B && n0 + 64 <= p.n) {
        tensor<device float, dextents<int, 2>, tensor_inline> tC(Y, dextents<int, 2>(p.n, p.B));
        auto sC = tC.slice(n0, m0);
        acc.store(sC);
    } else {
        for (ushort e = 0; e < acc.get_capacity(); ++e) {
            if (!acc.is_valid_element(e)) continue;
            auto idx = acc.get_multidimensional_index(e);
            int gn = n0 + int(idx[0]), gm = m0 + int(idx[1]);
            if (gm < p.B && gn < p.n) Y[ulong(gm) * ulong(p.n) + ulong(gn)] = float(acc[e]);
        }
    }
}
