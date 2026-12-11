struct NaxVisGemmParams { int N; int K; int B; int has_bias; int B_pad; };

kernel void mtl_nax_f32_to_f16_pad(
    const device float* src [[buffer(0)]],
    device half* dst [[buffer(1)]],
    constant NaxVisGemmParams& p [[buffer(2)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]])
{
    int m = int(tgid.y);
    int c4 = int(tgid.x) * 256 + int(tid);
    int k4 = p.K >> 2;
    if (m >= p.B_pad || c4 >= k4) return;
    device half4* d4 = reinterpret_cast<device half4*>(dst + ulong(m) * ulong(p.K));
    if (m < p.B) {
        const device float4* s4 = reinterpret_cast<const device float4*>(src + ulong(m) * ulong(p.K));
        d4[c4] = half4(clamp(s4[c4], -65500.0f, 65500.0f));
    } else {
        d4[c4] = half4(0.0h);
    }
}

kernel void mtl_nax_gemm_f16_bias_128x64(
    device half* W [[buffer(0)]],
    const device float* bias [[buffer(1)]],
    device half* Xh [[buffer(2)]],
    device float* Y [[buffer(3)]],
    constant NaxVisGemmParams& p [[buffer(4)]],
    uint2 tgid [[threadgroup_position_in_grid]])
{
    uint gx = uint((p.N + 63) >> 6);
    uint gy = uint((p.B + 127) >> 7);
    uint at = tgid.y * 16u + tgid.x;
    if (at >= gx * gy) return;
    uint2 tile = nax_f16_walk16(at, gx, gy);
    int n0 = int(tile.x) * 64;
    int m0 = int(tile.y) * 128;
    if (m0 >= p.B || n0 >= p.N) return;

    tensor<device half, dextents<int, 2>, tensor_inline> tA(Xh, dextents<int, 2>(p.K, p.B_pad));
    tensor<device half, dextents<int, 2>, tensor_inline> tB(W, dextents<int, 2>(p.K, p.N));
    constexpr auto desc = matmul2d_descriptor(128, 64, 64, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroups<4>> op;
    auto acc = op.template get_destination_cooperative_tensor<nax_unqual_t<decltype(tA)>, nax_unqual_t<decltype(tB)>, float>();
    for (ushort e = 0; e < acc.get_capacity(); ++e) acc[e] = 0.0f;
    for (int k0 = 0; k0 < p.K; k0 += 64) {
        auto sA = tA.slice(k0, m0);
        auto sB = tB.slice(k0, n0);
        op.run(sA, sB, acc);
    }
    if (p.has_bias) {
        for (ushort e = 0; e < acc.get_capacity(); ++e) {
            if (!acc.is_valid_element(e)) continue;
            auto idx = acc.get_multidimensional_index(e);
            int gn = n0 + int(idx[0]);
            int gm = m0 + int(idx[1]);
            if (gm < p.B && gn < p.N) {
                Y[ulong(gm) * ulong(p.N) + ulong(gn)] = float(acc[e]) + bias[gn];
            }
        }
    } else if (m0 + 128 <= p.B && n0 + 64 <= p.N) {
        tensor<device float, dextents<int, 2>, tensor_inline> tC(Y, dextents<int, 2>(p.N, p.B));
        auto sC = tC.slice(n0, m0);
        acc.store(sC);
    } else {
        for (ushort e = 0; e < acc.get_capacity(); ++e) {
            if (!acc.is_valid_element(e)) continue;
            auto idx = acc.get_multidimensional_index(e);
            int gn = n0 + int(idx[0]);
            int gm = m0 + int(idx[1]);
            if (gm < p.B && gn < p.N) {
                Y[ulong(gm) * ulong(p.N) + ulong(gn)] = float(acc[e]);
            }
        }
    }
}

kernel void mtl_nax_gemm_f16_bias_128x128_8sg(
    device half* W [[buffer(0)]],
    const device float* bias [[buffer(1)]],
    device half* Xh [[buffer(2)]],
    device float* Y [[buffer(3)]],
    constant NaxVisGemmParams& p [[buffer(4)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]])
{
    uint gx = uint((p.N + 127) >> 7);
    uint gy = uint((p.B + 127) >> 7);
    uint at = tgid.y * 16u + tgid.x;
    if (at >= gx * gy) return;
    uint2 tile = nax_f16_walk16(at, gx, gy);
    int n0 = int(tile.x) * 128;
    int m0 = int(tile.y) * 128;
    if (m0 >= p.B || n0 >= p.N) return;

    threadgroup float sm_b[128];
    if (tid < 128u) {
        int gn = n0 + int(tid);
        sm_b[tid] = (p.has_bias != 0 && gn < p.N) ? bias[gn] : 0.0f;
    }

    tensor<device half, dextents<int, 2>, tensor_inline> tA(Xh, dextents<int, 2>(p.K, p.B_pad));
    tensor<device half, dextents<int, 2>, tensor_inline> tB(W, dextents<int, 2>(p.K, p.N));
    constexpr auto desc = matmul2d_descriptor(128, 128, 64, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroups<8>> op;
    auto acc = op.template get_destination_cooperative_tensor<nax_unqual_t<decltype(tA)>, nax_unqual_t<decltype(tB)>, float>();
    for (ushort e = 0; e < acc.get_capacity(); ++e) acc[e] = 0.0f;
    for (int k0 = 0; k0 < p.K; k0 += 64) {
        auto sA = tA.slice(k0, m0);
        auto sB = tB.slice(k0, n0);
        op.run(sA, sB, acc);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (p.has_bias == 0 && m0 + 128 <= p.B && n0 + 128 <= p.N) {
        tensor<device float, dextents<int, 2>, tensor_inline> tC(Y, dextents<int, 2>(p.N, p.B));
        auto sC = tC.slice(n0, m0);
        acc.store(sC);
    } else {
        for (ushort e = 0; e < acc.get_capacity(); ++e) {
            if (!acc.is_valid_element(e)) continue;
            auto idx = acc.get_multidimensional_index(e);
            int ln = int(idx[0]);
            int gm = m0 + int(idx[1]);
            int gn = n0 + ln;
            if (gm < p.B && gn < p.N) {
                Y[ulong(gm) * ulong(p.N) + ulong(gn)] = float(acc[e]) + sm_b[ln];
            }
        }
    }
}

kernel void mtl_nax_f16_to_i8_row_vis(
    const device half* src [[buffer(0)]],
    device int8_t* dst [[buffer(1)]],
    device float* scales [[buffer(2)]],
    constant NaxVisGemmParams& p [[buffer(3)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    int row = int(tgid);
    int n_pad = (p.N + 127) & ~127;
    if (row >= n_pad) return;
    int k4 = p.K >> 2;
    device char4* d4 = reinterpret_cast<device char4*>(dst + ulong(row) * ulong(p.K));
    if (row >= p.N) {
        if (tid == 0u) scales[row] = 0.0f;
        for (int c = int(tid); c < k4; c += 256) d4[c] = char4(0);
        return;
    }
    const device half4* s4 = reinterpret_cast<const device half4*>(src + ulong(row) * ulong(p.K));
    float mx = 0.0f;
    for (int c = int(tid); c < k4; c += 256) {
        float4 v = abs(float4(s4[c]));
        mx = fmax(mx, fmax(fmax(v.x, v.y), fmax(v.z, v.w)));
    }
    mx = simd_max(mx);
    threadgroup float sm[8];
    if (lane == 0u) sm[sg] = mx;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
        float g = 0.0f;
        for (int i = 0; i < 8; ++i) g = fmax(g, sm[i]);
        sm[0] = (g > 1e-12f) ? (127.0f / g) : 0.0f;
        scales[row] = g / 127.0f;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float inv = sm[0];
    for (int c = int(tid); c < k4; c += 256) {
        float4 v = clamp(rint(float4(s4[c]) * inv), -127.0f, 127.0f);
        d4[c] = char4(v);
    }
}

kernel void mtl_nax_f32_to_i8_pad_vis(
    const device float* src [[buffer(0)]],
    device int8_t* dst [[buffer(1)]],
    device float* scales [[buffer(2)]],
    constant NaxVisGemmParams& p [[buffer(3)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    int row = int(tgid);
    if (row >= p.B_pad) return;
    int k4 = p.K >> 2;
    device char4* d4 = reinterpret_cast<device char4*>(dst + ulong(row) * ulong(p.K));
    if (row >= p.B) {
        if (tid == 0u) scales[row] = 0.0f;
        for (int c = int(tid); c < k4; c += 256) d4[c] = char4(0);
        return;
    }
    const device float4* s4 = reinterpret_cast<const device float4*>(src + ulong(row) * ulong(p.K));
    float mx = 0.0f;
    for (int c = int(tid); c < k4; c += 256) {
        float4 v = abs(s4[c]);
        mx = fmax(mx, fmax(fmax(v.x, v.y), fmax(v.z, v.w)));
    }
    mx = simd_max(mx);
    threadgroup float sm[8];
    if (lane == 0u) sm[sg] = mx;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
        float g = 0.0f;
        for (int i = 0; i < 8; ++i) g = fmax(g, sm[i]);
        sm[0] = (g > 1e-12f) ? (127.0f / g) : 0.0f;
        scales[row] = g / 127.0f;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float inv = sm[0];
    for (int c = int(tid); c < k4; c += 256) {
        float4 v = clamp(rint(s4[c] * inv), -127.0f, 127.0f);
        d4[c] = char4(v);
    }
}

kernel void mtl_nax_gemm_i8_bias_128x128_8sg(
    device int8_t* W [[buffer(0)]],
    const device float* bias [[buffer(1)]],
    device int8_t* X [[buffer(2)]],
    device float* Y [[buffer(3)]],
    const device float* sw [[buffer(4)]],
    const device float* sx [[buffer(5)]],
    constant NaxVisGemmParams& p [[buffer(6)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]])
{
    uint gx = uint((p.N + 127) >> 7);
    uint gy = uint((p.B + 127) >> 7);
    uint at = tgid.y * 16u + tgid.x;
    if (at >= gx * gy) return;
    uint2 tile = nax_f16_walk16(at, gx, gy);
    int n0 = int(tile.x) * 128;
    int m0 = int(tile.y) * 128;
    if (m0 >= p.B || n0 >= p.N) return;

    threadgroup float sm_sw[128];
    threadgroup float sm_b[128];
    threadgroup float sm_sx[128];
    if (tid < 128u) {
        int gn = n0 + int(tid);
        sm_sw[tid] = (gn < p.N) ? sw[gn] : 0.0f;
        sm_b[tid] = (p.has_bias != 0 && gn < p.N) ? bias[gn] : 0.0f;
    } else {
        uint lt = tid - 128u;
        int gm = m0 + int(lt);
        sm_sx[lt] = (gm < p.B) ? sx[gm] : 0.0f;
    }

    int n_pad = (p.N + 127) & ~127;
    tensor<device int8_t, dextents<int, 2>, tensor_inline> tA(X, dextents<int, 2>(p.K, p.B_pad));
    tensor<device int8_t, dextents<int, 2>, tensor_inline> tB(W, dextents<int, 2>(p.K, n_pad));
    constexpr auto desc = matmul2d_descriptor(128, 128, 64, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroups<8>> op;
    auto acc = op.template get_destination_cooperative_tensor<nax_unqual_t<decltype(tA)>, nax_unqual_t<decltype(tB)>, int32_t>();
    for (ushort e = 0; e < acc.get_capacity(); ++e) acc[e] = 0;
    for (int k0 = 0; k0 < p.K; k0 += 64) {
        auto sA = tA.slice(k0, m0);
        auto sB = tB.slice(k0, n0);
        op.run(sA, sB, acc);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (ushort e = 0; e < acc.get_capacity(); ++e) {
        if (!acc.is_valid_element(e)) continue;
        auto idx = acc.get_multidimensional_index(e);
        int ln = int(idx[0]);
        int lm = int(idx[1]);
        int gn = n0 + ln;
        int gm = m0 + lm;
        if (gm < p.B && gn < p.N) {
            Y[ulong(gm) * ulong(p.N) + ulong(gn)] = fma(float(acc[e]) * sm_sx[lm], sm_sw[ln], sm_b[ln]);
        }
    }
}
