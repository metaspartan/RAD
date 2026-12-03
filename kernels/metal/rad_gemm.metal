struct GemmParams {
    int n;
    int k;
    int B;
    float scale;
};

kernel void mtl_gemm_f32(
    const device float* W [[buffer(0)]],
    const device float* X [[buffer(1)]],
    device float* Y [[buffer(2)]],
    constant GemmParams& p [[buffer(3)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    uint warp = tid >> 5;
    uint lane = tid & 31u;
    int row = int(tgid.x) * 4 + int(warp);
    if (row >= p.n) return;
    int t0 = int(tgid.y) * 8;
    int nt = min(8, p.B - t0);
    if (nt <= 0) return;
    if ((p.k & 3) == 0) {
        int k4 = p.k >> 2;
        const device float4* w4 = reinterpret_cast<const device float4*>(W + ulong(row) * ulong(p.k));
        if (nt == 1) {
            const device float4* x4 = reinterpret_cast<const device float4*>(X + ulong(t0) * ulong(p.k));
            float a0 = 0.0f;
            for (int j = int(lane); j < k4; j += 32) a0 += dot(w4[j], x4[j]);
            float v = simd_sum(a0);
            if (lane == 0) Y[ulong(t0) * ulong(p.n) + ulong(row)] = v;
            return;
        }
        float a0 = 0, a1 = 0, a2 = 0, a3 = 0, a4 = 0, a5 = 0, a6 = 0, a7 = 0;
        const device float4* x0 = reinterpret_cast<const device float4*>(X + ulong(t0 + 0) * ulong(p.k));
        const device float4* x1 = reinterpret_cast<const device float4*>(X + ulong(t0 + min(1, nt - 1)) * ulong(p.k));
        const device float4* x2 = reinterpret_cast<const device float4*>(X + ulong(t0 + min(2, nt - 1)) * ulong(p.k));
        const device float4* x3 = reinterpret_cast<const device float4*>(X + ulong(t0 + min(3, nt - 1)) * ulong(p.k));
        const device float4* x4p = reinterpret_cast<const device float4*>(X + ulong(t0 + min(4, nt - 1)) * ulong(p.k));
        const device float4* x5 = reinterpret_cast<const device float4*>(X + ulong(t0 + min(5, nt - 1)) * ulong(p.k));
        const device float4* x6 = reinterpret_cast<const device float4*>(X + ulong(t0 + min(6, nt - 1)) * ulong(p.k));
        const device float4* x7 = reinterpret_cast<const device float4*>(X + ulong(t0 + min(7, nt - 1)) * ulong(p.k));
        for (int j = int(lane); j < k4; j += 32) {
            float4 wv = w4[j];
            a0 += dot(wv, x0[j]);
            if (nt > 1) a1 += dot(wv, x1[j]);
            if (nt > 2) a2 += dot(wv, x2[j]);
            if (nt > 3) a3 += dot(wv, x3[j]);
            if (nt > 4) a4 += dot(wv, x4p[j]);
            if (nt > 5) a5 += dot(wv, x5[j]);
            if (nt > 6) a6 += dot(wv, x6[j]);
            if (nt > 7) a7 += dot(wv, x7[j]);
        }
        float v0 = simd_sum(a0); if (lane == 0) Y[ulong(t0 + 0) * ulong(p.n) + ulong(row)] = v0;
        if (nt > 1) { float v1 = simd_sum(a1); if (lane == 0) Y[ulong(t0 + 1) * ulong(p.n) + ulong(row)] = v1; }
        if (nt > 2) { float v2 = simd_sum(a2); if (lane == 0) Y[ulong(t0 + 2) * ulong(p.n) + ulong(row)] = v2; }
        if (nt > 3) { float v3 = simd_sum(a3); if (lane == 0) Y[ulong(t0 + 3) * ulong(p.n) + ulong(row)] = v3; }
        if (nt > 4) { float v4 = simd_sum(a4); if (lane == 0) Y[ulong(t0 + 4) * ulong(p.n) + ulong(row)] = v4; }
        if (nt > 5) { float v5 = simd_sum(a5); if (lane == 0) Y[ulong(t0 + 5) * ulong(p.n) + ulong(row)] = v5; }
        if (nt > 6) { float v6 = simd_sum(a6); if (lane == 0) Y[ulong(t0 + 6) * ulong(p.n) + ulong(row)] = v6; }
        if (nt > 7) { float v7 = simd_sum(a7); if (lane == 0) Y[ulong(t0 + 7) * ulong(p.n) + ulong(row)] = v7; }
    } else {
        const device float* wrow = W + ulong(row) * ulong(p.k);
        float acc[8] = {0,0,0,0,0,0,0,0};
        for (int j = int(lane); j < p.k; j += 32) {
            float wv = wrow[j];
            for (int m = 0; m < nt; ++m) acc[m] = fma(wv, X[ulong(t0 + m) * ulong(p.k) + ulong(j)], acc[m]);
        }
        for (int m = 0; m < nt; ++m) {
            float v = simd_sum(acc[m]);
            if (lane == 0) Y[ulong(t0 + m) * ulong(p.n) + ulong(row)] = v;
        }
    }
}

kernel void mtl_gemm_bf16(
    const device ushort* W [[buffer(0)]],
    const device float* X [[buffer(1)]],
    device float* Y [[buffer(2)]],
    constant GemmParams& p [[buffer(3)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    uint warp = tid >> 5;
    uint lane = tid & 31u;
    int row = int(tgid.x) * 4 + int(warp);
    if (row >= p.n) return;
    int t0 = int(tgid.y) * 8;
    int nt = min(8, p.B - t0);
    if (nt <= 0) return;
    const device ushort* wrow = W + ulong(row) * ulong(p.k);
    if (nt == 1) {
        const device float* xr = X + ulong(t0) * ulong(p.k);
        float acc = 0.0f;
        for (int j = int(lane); j < p.k; j += 32) acc = fma(bf16_to_f32(wrow[j]), xr[j], acc);
        float v = simd_sum(acc);
        if (lane == 0) Y[ulong(t0) * ulong(p.n) + ulong(row)] = v;
        return;
    }
    float acc[8] = {0,0,0,0,0,0,0,0};
    for (int j = int(lane); j < p.k; j += 32) {
        float wv = bf16_to_f32(wrow[j]);
        for (int m = 0; m < nt; ++m) acc[m] = fma(wv, X[ulong(t0 + m) * ulong(p.k) + ulong(j)], acc[m]);
    }
    for (int m = 0; m < nt; ++m) {
        float v = simd_sum(acc[m]);
        if (lane == 0) Y[ulong(t0 + m) * ulong(p.n) + ulong(row)] = v;
    }
}

kernel void mtl_gemm_q8_0(
    const device uchar* W [[buffer(0)]],
    const device float* X [[buffer(1)]],
    device float* Y [[buffer(2)]],
    constant GemmParams& p [[buffer(3)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    uint warp = tid >> 5;
    uint lane = tid & 31u;
    int row = int(tgid.x) * 4 + int(warp);
    if (row >= p.n) return;
    int t0 = int(tgid.y) * 8;
    int nt = min(8, p.B - t0);
    if (nt <= 0) return;
    int nblk = p.k >> 5;
    const device uchar* wrow = W + ulong(row) * ulong(nblk) * 34ul;
    if (nt == 1) {
        const device float* xr = X + ulong(t0) * ulong(p.k);
        float acc = 0.0f;
        for (int b = int(lane); b < nblk; b += 32) {
            acc += dot_q8_0_f32_blk(wrow + ulong(b) * 34ul, xr + ulong(b << 5));
        }
        float v = simd_sum(acc);
        if (lane == 0) Y[ulong(t0) * ulong(p.n) + ulong(row)] = v;
        return;
    }
    float acc[8] = {0,0,0,0,0,0,0,0};
    for (int b = int(lane); b < nblk; b += 32) {
        const device uchar* bp = wrow + ulong(b) * 34ul;
        for (int m = 0; m < nt; ++m) {
            acc[m] += dot_q8_0_f32_blk(bp, X + ulong(t0 + m) * ulong(p.k) + ulong(b << 5));
        }
    }
    for (int m = 0; m < nt; ++m) {
        float v = simd_sum(acc[m]);
        if (lane == 0) Y[ulong(t0 + m) * ulong(p.n) + ulong(row)] = v;
    }
}

kernel void mtl_gemv_nvfp4(
    const device uchar* W [[buffer(0)]],
    const device float* X [[buffer(1)]],
    device float* Y [[buffer(2)]],
    constant GemmParams& p [[buffer(3)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    uint warp = tid >> 5;
    uint lane = tid & 31u;
    int row = int(tgid) * 4 + int(warp);
    if (row >= p.n) return;
    int nblk = p.k >> 6;
    const device uchar* wrow = W + ulong(row) * ulong(nblk) * 36ul;
    float acc = 0.0f;
    for (int b = int(lane); b < nblk; b += 32) {
        acc += dot_nvfp4_f32_blk(wrow + ulong(b) * 36ul, X + ulong(b << 6));
    }
    float v = simd_sum(acc);
    if (lane == 0) Y[row] = v * p.scale;
}

inline void q4_unpack_s4(uint4 qv, thread short4& w0, thread short4& w1, thread short4& w2, thread short4& w3, thread short4& w4, thread short4& w5, thread short4& w6, thread short4& w7) {
    uchar4 b0 = as_type<uchar4>(qv.x);
    uchar4 b1 = as_type<uchar4>(qv.y);
    uchar4 b2 = as_type<uchar4>(qv.z);
    uchar4 b3 = as_type<uchar4>(qv.w);
    w0 = short4(b0 & 0x0Fu); w1 = short4(b1 & 0x0Fu); w2 = short4(b2 & 0x0Fu); w3 = short4(b3 & 0x0Fu);
    w4 = short4(b0 >> 4);    w5 = short4(b1 >> 4);    w6 = short4(b2 >> 4);    w7 = short4(b3 >> 4);
}

inline float q4_dot_unpacked(
    short4 w0, short4 w1, short4 w2, short4 w3, short4 w4, short4 w5, short4 w6, short4 w7,
    float dw, q8_1_blk xb
) {
    short4 a0 = w0 * short4(xb.q[0]) + w1 * short4(xb.q[1]) + w2 * short4(xb.q[2]) + w3 * short4(xb.q[3]);
    short4 a1 = w4 * short4(xb.q[4]) + w5 * short4(xb.q[5]) + w6 * short4(xb.q[6]) + w7 * short4(xb.q[7]);
    int si = int(a0.x) + int(a0.y) + int(a0.z) + int(a0.w) + int(a1.x) + int(a1.y) + int(a1.z) + int(a1.w) - 8 * xb.s;
    return (dw * xb.d) * float(si);
}

inline void q4_dequant_to_half4(const device uchar* wrow, int nblk, int b, threadgroup half4* dst) {
    half dw = reinterpret_cast<const device half*>(wrow + ulong(nblk) * 16ul)[b];
    uint4 qv = reinterpret_cast<const device uint4*>(wrow)[b];
    uchar4 c0b = as_type<uchar4>(qv.x);
    uchar4 c1b = as_type<uchar4>(qv.y);
    uchar4 c2b = as_type<uchar4>(qv.z);
    uchar4 c3b = as_type<uchar4>(qv.w);
    dst[0] = (half4(c0b & 0x0Fu) - half4(8.0h)) * dw;
    dst[1] = (half4(c1b & 0x0Fu) - half4(8.0h)) * dw;
    dst[2] = (half4(c2b & 0x0Fu) - half4(8.0h)) * dw;
    dst[3] = (half4(c3b & 0x0Fu) - half4(8.0h)) * dw;
    dst[4] = (half4(c0b >> 4) - half4(8.0h)) * dw;
    dst[5] = (half4(c1b >> 4) - half4(8.0h)) * dw;
    dst[6] = (half4(c2b >> 4) - half4(8.0h)) * dw;
    dst[7] = (half4(c3b >> 4) - half4(8.0h)) * dw;
}

kernel void mtl_gemv_q4_0_b1(
    const device uchar* W [[buffer(0)]],
    const device q8_1_blk* Xq [[buffer(1)]],
    device float* Y [[buffer(2)]],
    constant GemmParams& p [[buffer(3)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    int nblk = p.k >> 5;
    threadgroup short4 sm_x[72 * 8];
    threadgroup float sm_d[72];
    threadgroup int sm_s[72];
    for (int b = int(tid); b < nblk; b += 128) {
        q8_1_blk xb = Xq[b];
        sm_d[b] = xb.d;
        sm_s[b] = -8 * xb.s;
        for (int j = 0; j < 8; ++j) sm_x[b * 8 + j] = short4(xb.q[j]);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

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
        const threadgroup short4* sx = sm_x + b * 8;
        float xd = sm_d[b];
        int xs = sm_s[b];
        acc0 += dot_q4_smx_blk(q0[b], float(d0[b]), sx, xd, xs);
        acc1 += dot_q4_smx_blk(q1[b], float(d1[b]), sx, xd, xs);
    }
    acc0 = warp_sum8(acc0);
    acc1 = warp_sum8(acc1);
    if (lane8 == 0) {
        Y[r0] = acc0;
        if (r1 < p.n) Y[r1] = acc1;
    }
}

kernel void mtl_gemm_q4_0_b8_sg(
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
    ulong rbytes = q4_soa_row_bytes(nblk);
    threadgroup half smA[8][264];
    threadgroup half smB[16][264];
    uint sg = tid >> 5;
    uint sg_n = (sg & 1u) * 8;
    int kk0 = int(sg >> 1) * 128;
    simdgroup_float8x8 c0(0.0f);
    int r_w = int(tid >> 3);
    int bk_w = int(tid & 7u);
    int gn_w = n0 + r_w;
    const device uchar* wrow = (gn_w < p.n) ? (W + ulong(gn_w) * rbytes) : nullptr;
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
        if (wrow != nullptr && bw < nblk) {
            q4_dequant_to_half4(wrow, nblk, bw, db);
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

kernel void mtl_gemm_q4_0_b16_sg(
    const device uchar* W [[buffer(0)]],
    const device q8_1_blk* Xq [[buffer(1)]],
    device float* Y [[buffer(2)]],
    constant GemmParams& p [[buffer(3)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    int n0 = int(tgid.x) * 32;
    int m0 = int(tgid.y) * 16;
    int nblk = p.k >> 5;
    ulong rbytes = q4_soa_row_bytes(nblk);
    threadgroup half smA[16][136];
    threadgroup half smB[32][136];
    uint sg = tid >> 5;
    uint sg_n = sg * 8;
    simdgroup_float8x8 c0(0.0f), c1(0.0f);
    int r_w = int(tid >> 2);
    int bk_w = int(tid & 3u);
    int gn_w = n0 + r_w;
    const device uchar* wrow = (gn_w < p.n) ? (W + ulong(gn_w) * rbytes) : nullptr;
    int gm_a = int(tid >> 2);
    int bk_a = int(tid & 3u);
    for (int b0k = 0; b0k < nblk; b0k += 4) {
        if (tid < 64) {
            int b = b0k + bk_a;
            threadgroup half4* da = reinterpret_cast<threadgroup half4*>(&smA[gm_a][bk_a * 32]);
            if (m0 + gm_a < p.B && b < nblk) {
                q8_1_blk xb = Xq[ulong(m0 + gm_a) * ulong(nblk) + ulong(b)];
                half hd = half(xb.d * (1.0f / 256.0f));
                for (int j = 0; j < 8; ++j) da[j] = half4(xb.q[j]) * hd;
            } else {
                for (int j = 0; j < 8; ++j) da[j] = half4(0.0h);
            }
        }
        int bw = b0k + bk_w;
        threadgroup half4* db = reinterpret_cast<threadgroup half4*>(&smB[r_w][bk_w * 32]);
        if (wrow != nullptr && bw < nblk) q4_dequant_to_half4(wrow, nblk, bw, db);
        else { for (int j = 0; j < 8; ++j) db[j] = half4(0.0h); }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (int kk = 0; kk < 128; kk += 8) {
            simdgroup_half8x8 a0, a1, bm;
            simdgroup_load(a0, &smA[0][kk], 136);
            simdgroup_load(a1, &smA[8][kk], 136);
            simdgroup_load(bm, &smB[sg_n][kk], 136, ulong2(0), true);
            simdgroup_multiply_accumulate(c0, a0, bm, c0);
            simdgroup_multiply_accumulate(c1, a1, bm, c1);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    threadgroup float* smC = reinterpret_cast<threadgroup float*>(&smB[0][0]);
    simdgroup_store(c0, smC + sg_n, 32);
    simdgroup_store(c1, smC + 8 * 32 + sg_n, 32);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (int idx = int(tid); idx < 16 * 32; idx += 128) {
        int m = idx >> 5;
        int n = idx & 31;
        if (m0 + m < p.B && n0 + n < p.n) Y[ulong(m0 + m) * ulong(p.n) + ulong(n0 + n)] = smC[m * 32 + n] * 256.0f;
    }
}

kernel void mtl_gemm_q4_0_sudot4(
    const device uchar* W [[buffer(0)]],
    const device q8_1_blk* Xq [[buffer(1)]],
    device float* Y [[buffer(2)]],
    constant GemmParams& p [[buffer(3)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    int grp = int(tid >> 3);
    uint lane8 = tid & 7u;
    int row = int(tgid.x) * 16 + grp;
    if (row >= p.n) return;
    int t0 = int(tgid.y) * 8;
    int nt = min(8, p.B - t0);
    if (nt <= 0) return;
    int nblk = p.k >> 5;
    ulong rbytes = q4_soa_row_bytes(nblk);
    const device uchar* wrow = W + ulong(row) * rbytes;
    const device uint4* qrow = reinterpret_cast<const device uint4*>(wrow);
    const device half* drow = reinterpret_cast<const device half*>(wrow + ulong(nblk) * 16ul);

    float a0 = 0, a1 = 0, a2 = 0, a3 = 0, a4 = 0, a5 = 0, a6 = 0, a7 = 0;
    for (int b = int(lane8); b < nblk; b += 8) {
        short4 w0, w1, w2, w3, w4, w5, w6, w7;
        q4_unpack_s4(qrow[b], w0, w1, w2, w3, w4, w5, w6, w7);
        float dw = float(drow[b]);
        a0 += q4_dot_unpacked(w0, w1, w2, w3, w4, w5, w6, w7, dw, Xq[ulong(t0 + 0) * ulong(nblk) + ulong(b)]);
        if (nt > 1) a1 += q4_dot_unpacked(w0, w1, w2, w3, w4, w5, w6, w7, dw, Xq[ulong(t0 + 1) * ulong(nblk) + ulong(b)]);
        if (nt > 2) a2 += q4_dot_unpacked(w0, w1, w2, w3, w4, w5, w6, w7, dw, Xq[ulong(t0 + 2) * ulong(nblk) + ulong(b)]);
        if (nt > 3) a3 += q4_dot_unpacked(w0, w1, w2, w3, w4, w5, w6, w7, dw, Xq[ulong(t0 + 3) * ulong(nblk) + ulong(b)]);
        if (nt > 4) a4 += q4_dot_unpacked(w0, w1, w2, w3, w4, w5, w6, w7, dw, Xq[ulong(t0 + 4) * ulong(nblk) + ulong(b)]);
        if (nt > 5) a5 += q4_dot_unpacked(w0, w1, w2, w3, w4, w5, w6, w7, dw, Xq[ulong(t0 + 5) * ulong(nblk) + ulong(b)]);
        if (nt > 6) a6 += q4_dot_unpacked(w0, w1, w2, w3, w4, w5, w6, w7, dw, Xq[ulong(t0 + 6) * ulong(nblk) + ulong(b)]);
        if (nt > 7) a7 += q4_dot_unpacked(w0, w1, w2, w3, w4, w5, w6, w7, dw, Xq[ulong(t0 + 7) * ulong(nblk) + ulong(b)]);
    }
    a0 = warp_sum8(a0); if (lane8 == 0) Y[ulong(t0 + 0) * ulong(p.n) + ulong(row)] = a0;
    if (nt > 1) { a1 = warp_sum8(a1); if (lane8 == 0) Y[ulong(t0 + 1) * ulong(p.n) + ulong(row)] = a1; }
    if (nt > 2) { a2 = warp_sum8(a2); if (lane8 == 0) Y[ulong(t0 + 2) * ulong(p.n) + ulong(row)] = a2; }
    if (nt > 3) { a3 = warp_sum8(a3); if (lane8 == 0) Y[ulong(t0 + 3) * ulong(p.n) + ulong(row)] = a3; }
    if (nt > 4) { a4 = warp_sum8(a4); if (lane8 == 0) Y[ulong(t0 + 4) * ulong(p.n) + ulong(row)] = a4; }
    if (nt > 5) { a5 = warp_sum8(a5); if (lane8 == 0) Y[ulong(t0 + 5) * ulong(p.n) + ulong(row)] = a5; }
    if (nt > 6) { a6 = warp_sum8(a6); if (lane8 == 0) Y[ulong(t0 + 6) * ulong(p.n) + ulong(row)] = a6; }
    if (nt > 7) { a7 = warp_sum8(a7); if (lane8 == 0) Y[ulong(t0 + 7) * ulong(p.n) + ulong(row)] = a7; }
}

kernel void mtl_gemm_q4_0_simdgroup(
    const device uchar* W [[buffer(0)]],
    const device q8_1_blk* Xq [[buffer(1)]],
    device float* Y [[buffer(2)]],
    constant GemmParams& p [[buffer(3)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    int n0 = int(tgid.x) * 32;
    int m0 = int(tgid.y) * 32;
    int nblk = p.k >> 5;
    ulong rbytes = q4_soa_row_bytes(nblk);
    threadgroup half smA[32][32];
    threadgroup half smB[32][32];

    uint sg = tid >> 5;
    uint sg_m = (sg >> 1) * 16;
    uint sg_n = (sg & 1u) * 16;
    simdgroup_float8x8 c00(0.0f), c01(0.0f), c10(0.0f), c11(0.0f);

    for (int b = 0; b < nblk; ++b) {
        if (tid < 32) {
            int r = int(tid);
            int gm = m0 + r;
            if (gm < p.B) {
                q8_1_blk xb = Xq[ulong(gm) * ulong(nblk) + ulong(b)];
                half hd = half(xb.d * (1.0f / 256.0f));
                for (int j = 0; j < 8; ++j) {
                    half4 hv = half4(xb.q[j]) * hd;
                    smA[r][j * 4 + 0] = hv.x; smA[r][j * 4 + 1] = hv.y; smA[r][j * 4 + 2] = hv.z; smA[r][j * 4 + 3] = hv.w;
                }
            } else {
                for (int c = 0; c < 32; ++c) smA[r][c] = half(0.0f);
            }
        } else if (tid < 64) {
            int r = int(tid - 32);
            int gn = n0 + r;
            if (gn < p.n) {
                const device uchar* wrow = W + ulong(gn) * rbytes;
                half dw = reinterpret_cast<const device half*>(wrow + ulong(nblk) * 16ul)[b];
                uint4 qv = reinterpret_cast<const device uint4*>(wrow)[b];
                uchar4 bs[4] = {as_type<uchar4>(qv.x), as_type<uchar4>(qv.y), as_type<uchar4>(qv.z), as_type<uchar4>(qv.w)};
                for (int j = 0; j < 4; ++j) {
                    half4 lo = (half4(bs[j] & 0x0Fu) - half4(8.0h)) * dw;
                    half4 hi = (half4(bs[j] >> 4) - half4(8.0h)) * dw;
                    smB[j * 4 + 0][r] = lo.x; smB[j * 4 + 1][r] = lo.y; smB[j * 4 + 2][r] = lo.z; smB[j * 4 + 3][r] = lo.w;
                    smB[16 + j * 4 + 0][r] = hi.x; smB[16 + j * 4 + 1][r] = hi.y; smB[16 + j * 4 + 2][r] = hi.z; smB[16 + j * 4 + 3][r] = hi.w;
                }
            } else {
                for (int c = 0; c < 32; ++c) smB[c][r] = half(0.0f);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (int kk = 0; kk < 32; kk += 8) {
            simdgroup_half8x8 a0, a1, b0, b1;
            simdgroup_load(a0, &smA[sg_m + 0][kk], 32);
            simdgroup_load(a1, &smA[sg_m + 8][kk], 32);
            simdgroup_load(b0, &smB[kk][sg_n + 0], 32);
            simdgroup_load(b1, &smB[kk][sg_n + 8], 32);
            simdgroup_multiply_accumulate(c00, a0, b0, c00);
            simdgroup_multiply_accumulate(c01, a0, b1, c01);
            simdgroup_multiply_accumulate(c10, a1, b0, c10);
            simdgroup_multiply_accumulate(c11, a1, b1, c11);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    threadgroup float smC[32][32];
    simdgroup_store(c00, &smC[sg_m + 0][sg_n + 0], 32);
    simdgroup_store(c01, &smC[sg_m + 0][sg_n + 8], 32);
    simdgroup_store(c10, &smC[sg_m + 8][sg_n + 0], 32);
    simdgroup_store(c11, &smC[sg_m + 8][sg_n + 8], 32);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (int idx = int(tid); idx < 32 * 32; idx += 128) {
        int r = idx >> 5;
        int c = idx & 31;
        int gm = m0 + r;
        int gn = n0 + c;
        if (gm < p.B && gn < p.n) {
            Y[ulong(gm) * ulong(p.n) + ulong(gn)] = smC[r][c] * 256.0f;
        }
    }
}

kernel void mtl_gemm_q4_0_simdgroup_32x64(
    const device uchar* W [[buffer(0)]],
    const device q8_1_blk* Xq [[buffer(1)]],
    device float* Y [[buffer(2)]],
    constant GemmParams& p [[buffer(3)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    int n0 = int(tgid.x) * 64;
    int m0 = int(tgid.y) * 32;
    int nblk = p.k >> 5;
    ulong rbytes = q4_soa_row_bytes(nblk);
    threadgroup half smA[32][72];
    threadgroup half smB[64][72];

    uint sg = tid >> 5;
    uint sg_m = (sg >> 1) * 16u;
    uint sg_n = (sg & 1u) * 32u;
    simdgroup_float8x8 c00(0.0f), c01(0.0f), c02(0.0f), c03(0.0f);
    simdgroup_float8x8 c10(0.0f), c11(0.0f), c12(0.0f), c13(0.0f);

    int am = int(tid >> 2);
    int abk = int((tid >> 1) & 1u);
    int ah2 = int(tid & 1u);
    int gm_ld = m0 + am;
    int br = int(tid >> 1);
    int bbk = int(tid & 1u);
    int gn_ld = n0 + br;
    const device uchar* wrow = (gn_ld < p.n) ? (W + ulong(gn_ld) * rbytes) : nullptr;

    for (int b0k = 0; b0k < nblk; b0k += 2) {
        int ba = b0k + abk;
        threadgroup half4* da = reinterpret_cast<threadgroup half4*>(&smA[am][abk * 32 + ah2 * 16]);
        if (gm_ld < p.B && ba < nblk) {
            const device q8_1_blk& xb = Xq[ulong(gm_ld) * ulong(nblk) + ulong(ba)];
            half hd = half(xb.d * (1.0f / 256.0f));
            #pragma unroll
            for (int j = 0; j < 4; ++j) da[j] = half4(xb.q[ah2 * 4 + j]) * hd;
        } else {
            #pragma unroll
            for (int j = 0; j < 4; ++j) da[j] = half4(0.0h);
        }
        int bw = b0k + bbk;
        threadgroup half4* db = reinterpret_cast<threadgroup half4*>(&smB[br][bbk * 32]);
        if (wrow != nullptr && bw < nblk) {
            q4_dequant_to_half4(wrow, nblk, bw, db);
        } else {
            #pragma unroll
            for (int j = 0; j < 8; ++j) db[j] = half4(0.0h);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        #pragma unroll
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

    for (int idx = int(tid); idx < 32 * 64; idx += 128) {
        int r = idx >> 6;
        int c = idx & 63;
        int gm = m0 + r;
        int gn = n0 + c;
        if (gm < p.B && gn < p.n) {
            Y[ulong(gm) * ulong(p.n) + ulong(gn)] = smC[r * 64 + c] * 256.0f;
        }
    }
}

kernel void mtl_gemm_f32_sg32x64(
    const device float* W [[buffer(0)]],
    const device float* X [[buffer(1)]],
    device float* Y [[buffer(2)]],
    constant GemmParams& p [[buffer(3)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    int n0 = int(tgid.x) * 64;
    int m0 = int(tgid.y) * 32;
    threadgroup half smA[32][40];
    threadgroup half smB[64][40];
    uint sg = tid >> 5;
    uint sg_m = (sg >> 1) * 16u;
    uint sg_n = (sg & 1u) * 32u;
    simdgroup_float8x8 c00(0.0f), c01(0.0f), c02(0.0f), c03(0.0f);
    simdgroup_float8x8 c10(0.0f), c11(0.0f), c12(0.0f), c13(0.0f);

    int ar = int(tid >> 2);
    int ac4 = int(tid & 3u) * 8;
    int br = int(tid >> 1);
    int bc4 = int(tid & 1u) * 16;

    for (int k0 = 0; k0 < p.k; k0 += 32) {
        int gm = m0 + ar;
        if (gm < p.B && k0 + ac4 + 7 < p.k) {
            const device float4* sp = reinterpret_cast<const device float4*>(X + ulong(gm) * ulong(p.k) + ulong(k0 + ac4));
            *reinterpret_cast<threadgroup half4*>(&smA[ar][ac4]) = half4(sp[0]);
            *reinterpret_cast<threadgroup half4*>(&smA[ar][ac4 + 4]) = half4(sp[1]);
        } else {
            for (int j = 0; j < 8; ++j) smA[ar][ac4 + j] = (gm < p.B && k0 + ac4 + j < p.k) ? half(X[ulong(gm) * ulong(p.k) + ulong(k0 + ac4 + j)]) : half(0.0h);
        }
        int gn = n0 + br;
        if (gn < p.n && k0 + bc4 + 15 < p.k) {
            const device float4* wp = reinterpret_cast<const device float4*>(W + ulong(gn) * ulong(p.k) + ulong(k0 + bc4));
            #pragma unroll
            for (int j = 0; j < 4; ++j) *reinterpret_cast<threadgroup half4*>(&smB[br][bc4 + j * 4]) = half4(wp[j]);
        } else {
            for (int j = 0; j < 16; ++j) smB[br][bc4 + j] = (gn < p.n && k0 + bc4 + j < p.k) ? half(W[ulong(gn) * ulong(p.k) + ulong(k0 + bc4 + j)]) : half(0.0h);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        #pragma unroll
        for (int kk = 0; kk < 32; kk += 8) {
            simdgroup_half8x8 a0, a1, b0, b1, b2, b3;
            simdgroup_load(a0, &smA[sg_m][kk], 40);
            simdgroup_load(a1, &smA[sg_m + 8u][kk], 40);
            simdgroup_load(b0, &smB[sg_n][kk], 40, ulong2(0), true);
            simdgroup_load(b1, &smB[sg_n + 8u][kk], 40, ulong2(0), true);
            simdgroup_load(b2, &smB[sg_n + 16u][kk], 40, ulong2(0), true);
            simdgroup_load(b3, &smB[sg_n + 24u][kk], 40, ulong2(0), true);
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

    threadgroup float smC[32][64];
    simdgroup_store(c00, &smC[sg_m][sg_n], 64);
    simdgroup_store(c01, &smC[sg_m][sg_n + 8u], 64);
    simdgroup_store(c02, &smC[sg_m][sg_n + 16u], 64);
    simdgroup_store(c03, &smC[sg_m][sg_n + 24u], 64);
    simdgroup_store(c10, &smC[sg_m + 8u][sg_n], 64);
    simdgroup_store(c11, &smC[sg_m + 8u][sg_n + 8u], 64);
    simdgroup_store(c12, &smC[sg_m + 8u][sg_n + 16u], 64);
    simdgroup_store(c13, &smC[sg_m + 8u][sg_n + 24u], 64);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (int idx = int(tid); idx < 32 * 64; idx += 128) {
        int r = idx >> 6;
        int c = idx & 63;
        if (m0 + r < p.B && n0 + c < p.n) Y[ulong(m0 + r) * ulong(p.n) + ulong(n0 + c)] = smC[r][c];
    }
}

kernel void mtl_gemm_bf16_sg32x64(
    const device ushort* W [[buffer(0)]],
    const device float* X [[buffer(1)]],
    device float* Y [[buffer(2)]],
    constant GemmParams& p [[buffer(3)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    int n0 = int(tgid.x) * 64;
    int m0 = int(tgid.y) * 32;
    threadgroup half smA[32][40];
    threadgroup half smB[64][40];
    uint sg = tid >> 5;
    uint sg_m = (sg >> 1) * 16u;
    uint sg_n = (sg & 1u) * 32u;
    simdgroup_float8x8 c00(0.0f), c01(0.0f), c02(0.0f), c03(0.0f);
    simdgroup_float8x8 c10(0.0f), c11(0.0f), c12(0.0f), c13(0.0f);

    int ar = int(tid >> 2);
    int ac4 = int(tid & 3u) * 8;
    int br = int(tid >> 1);
    int bc4 = int(tid & 1u) * 16;

    for (int k0 = 0; k0 < p.k; k0 += 32) {
        int gm = m0 + ar;
        if (gm < p.B && k0 + ac4 + 7 < p.k) {
            const device float4* sp = reinterpret_cast<const device float4*>(X + ulong(gm) * ulong(p.k) + ulong(k0 + ac4));
            *reinterpret_cast<threadgroup half4*>(&smA[ar][ac4]) = half4(sp[0]);
            *reinterpret_cast<threadgroup half4*>(&smA[ar][ac4 + 4]) = half4(sp[1]);
        } else {
            for (int j = 0; j < 8; ++j) smA[ar][ac4 + j] = (gm < p.B && k0 + ac4 + j < p.k) ? half(X[ulong(gm) * ulong(p.k) + ulong(k0 + ac4 + j)]) : half(0.0h);
        }
        int gn = n0 + br;
        if (gn < p.n && k0 + bc4 + 15 < p.k) {
            const device ushort4* wp = reinterpret_cast<const device ushort4*>(W + ulong(gn) * ulong(p.k) + ulong(k0 + bc4));
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                ushort4 u = wp[j];
                float4 fv = float4(as_type<float>(uint(u.x) << 16), as_type<float>(uint(u.y) << 16), as_type<float>(uint(u.z) << 16), as_type<float>(uint(u.w) << 16));
                *reinterpret_cast<threadgroup half4*>(&smB[br][bc4 + j * 4]) = half4(fv);
            }
        } else {
            for (int j = 0; j < 16; ++j) smB[br][bc4 + j] = (gn < p.n && k0 + bc4 + j < p.k) ? half(as_type<float>(uint(W[ulong(gn) * ulong(p.k) + ulong(k0 + bc4 + j)]) << 16)) : half(0.0h);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        #pragma unroll
        for (int kk = 0; kk < 32; kk += 8) {
            simdgroup_half8x8 a0, a1, b0, b1, b2, b3;
            simdgroup_load(a0, &smA[sg_m][kk], 40);
            simdgroup_load(a1, &smA[sg_m + 8u][kk], 40);
            simdgroup_load(b0, &smB[sg_n][kk], 40, ulong2(0), true);
            simdgroup_load(b1, &smB[sg_n + 8u][kk], 40, ulong2(0), true);
            simdgroup_load(b2, &smB[sg_n + 16u][kk], 40, ulong2(0), true);
            simdgroup_load(b3, &smB[sg_n + 24u][kk], 40, ulong2(0), true);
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

    threadgroup float smC[32][64];
    simdgroup_store(c00, &smC[sg_m][sg_n], 64);
    simdgroup_store(c01, &smC[sg_m][sg_n + 8u], 64);
    simdgroup_store(c02, &smC[sg_m][sg_n + 16u], 64);
    simdgroup_store(c03, &smC[sg_m][sg_n + 24u], 64);
    simdgroup_store(c10, &smC[sg_m + 8u][sg_n], 64);
    simdgroup_store(c11, &smC[sg_m + 8u][sg_n + 8u], 64);
    simdgroup_store(c12, &smC[sg_m + 8u][sg_n + 16u], 64);
    simdgroup_store(c13, &smC[sg_m + 8u][sg_n + 24u], 64);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (int idx = int(tid); idx < 32 * 64; idx += 128) {
        int r = idx >> 6;
        int c = idx & 63;
        if (m0 + r < p.B && n0 + c < p.n) Y[ulong(m0 + r) * ulong(p.n) + ulong(n0 + c)] = smC[r][c];
    }
}

kernel void mtl_gemm_q8_0_sudot4(
    const device uchar* W [[buffer(0)]],
    const device q8_1_blk* Xq [[buffer(1)]],
    device float* Y [[buffer(2)]],
    constant GemmParams& p [[buffer(3)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    uint warp = tid >> 5;
    uint lane = tid & 31u;
    int row = int(tgid.x) * 4 + int(warp);
    if (row >= p.n) return;
    int t0 = int(tgid.y) * 8;
    int nt = min(8, p.B - t0);
    if (nt <= 0) return;
    int nblk = p.k >> 5;
    const device uchar* wrow = W + ulong(row) * ulong(nblk) * 34ul;
    if (nt == 1) {
        float acc = 0.0f;
        for (int b = int(lane); b < nblk; b += 32) {
            q8_1_blk xb = Xq[ulong(t0) * ulong(nblk) + ulong(b)];
            acc += dot_q8_0_q8_1_blk(wrow + ulong(b) * 34ul, xb);
        }
        float v = simd_sum(acc);
        if (lane == 0) Y[ulong(t0) * ulong(p.n) + ulong(row)] = v;
        return;
    }
    float acc[8] = {0,0,0,0,0,0,0,0};
    for (int b = int(lane); b < nblk; b += 32) {
        const device uchar* bp = wrow + ulong(b) * 34ul;
        half dw = as_type<half>(ushort(ushort(bp[0]) | (ushort(bp[1]) << 8)));
        float df = float(dw);
        char4 wq[8];
        for (int j = 0; j < 8; ++j) {
            int o = 2 + j * 4;
            wq[j] = char4(char(bp[o]), char(bp[o + 1]), char(bp[o + 2]), char(bp[o + 3]));
        }
        for (int m = 0; m < nt; ++m) {
            q8_1_blk xb = Xq[ulong(t0 + m) * ulong(nblk) + ulong(b)];
            int s = 0;
            for (int j = 0; j < 8; ++j) {
                char4 a = wq[j], c = xb.q[j];
                s += int(a.x)*int(c.x) + int(a.y)*int(c.y) + int(a.z)*int(c.z) + int(a.w)*int(c.w);
            }
            acc[m] += df * xb.d * float(s);
        }
    }
    for (int m = 0; m < nt; ++m) {
        float v = simd_sum(acc[m]);
        if (lane == 0) Y[ulong(t0 + m) * ulong(p.n) + ulong(row)] = v;
    }
}

kernel void mtl_gemm_q8_soa_sudot4(
    const device uchar* W [[buffer(0)]],
    const device q8_1_blk* Xq [[buffer(1)]],
    device float* Y [[buffer(2)]],
    constant GemmParams& p [[buffer(3)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    uint warp = tid >> 5;
    uint lane = tid & 31u;
    int row = int(tgid.x) * 4 + int(warp);
    if (row >= p.n) return;
    int t0 = int(tgid.y) * 8;
    int nt = min(8, p.B - t0);
    if (nt <= 0) return;
    int nblk = p.k >> 5;
    ulong rbytes = q8_soa_row_bytes(nblk);
    const device uchar* wrow = W + ulong(row) * rbytes;
    const device half* drow = reinterpret_cast<const device half*>(wrow + ulong(nblk) * 32ul);
    if (nt == 1) {
        float acc = 0.0f;
        for (int b = int(lane); b < nblk; b += 32) {
            q8_1_blk xb = Xq[ulong(t0) * ulong(nblk) + ulong(b)];
            acc += dot_q8_soa_q8_1_blk(wrow + ulong(b) * 32ul, float(drow[b]), xb);
        }
        float v = simd_sum(acc);
        if (lane == 0) Y[ulong(t0) * ulong(p.n) + ulong(row)] = v;
        return;
    }
    float acc[8] = {0,0,0,0,0,0,0,0};
    for (int b = int(lane); b < nblk; b += 32) {
        float dw = float(drow[b]);
        const device uchar* qp = wrow + ulong(b) * 32ul;
        for (int m = 0; m < nt; ++m) {
            q8_1_blk xb = Xq[ulong(t0 + m) * ulong(nblk) + ulong(b)];
            acc[m] += dot_q8_soa_q8_1_blk(qp, dw, xb);
        }
    }
    for (int m = 0; m < nt; ++m) {
        float v = simd_sum(acc[m]);
        if (lane == 0) Y[ulong(t0 + m) * ulong(p.n) + ulong(row)] = v;
    }
}

struct QkvrgParams {
    int k;
    int q_dim;
    int kv_dim;
    int r_dim;
    int n_head;
    int dyn_dim;
    int B;
    int is_q4;
};

kernel void mtl_qkvrg_gemv_q4_b1(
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
    uint tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    int o1 = p.q_dim;
    int o2 = o1 + p.kv_dim;
    int o3 = o2 + p.kv_dim;
    int o4 = o3 + p.r_dim;
    int o5 = o4 + p.q_dim;
    int gid0 = int(tgid) * 32;
    if (gid0 >= o5) return;

    const device uchar* W;
    const device q8_1_blk* Xq;
    device float* Y;
    int base_row, n_out;
    if (gid0 < o1) { W = wq; Xq = Xq0; Y = Q; base_row = gid0; n_out = p.q_dim; }
    else if (gid0 < o2) { W = wk; Xq = Xq1; Y = K; base_row = gid0 - o1; n_out = p.kv_dim; }
    else if (gid0 < o3) { W = wv; Xq = Xq2; Y = V; base_row = gid0 - o2; n_out = p.kv_dim; }
    else if (gid0 < o4) { W = wr; Xq = Xq0; Y = R; base_row = gid0 - o3; n_out = p.r_dim; }
    else { W = wg; Xq = Xq0; Y = G; base_row = gid0 - o4; n_out = p.q_dim; }

    int nblk = p.k >> 5;
    threadgroup short4 sm_x[72 * 8];
    threadgroup float sm_d[72];
    threadgroup int sm_s[72];
    for (int b = int(tid); b < nblk; b += 128) {
        q8_1_blk xb = Xq[b];
        sm_d[b] = xb.d;
        sm_s[b] = -8 * xb.s;
        for (int j = 0; j < 8; ++j) sm_x[b * 8 + j] = short4(xb.q[j]);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    int grp = int(tid >> 3);
    uint lane8 = tid & 7u;
    int r0 = base_row + grp * 2;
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
        const threadgroup short4* sx = sm_x + b * 8;
        float xd = sm_d[b];
        int xs = sm_s[b];
        acc0 += dot_q4_smx_blk(q0[b], float(d0[b]), sx, xd, xs);
        acc1 += dot_q4_smx_blk(q1[b], float(d1[b]), sx, xd, xs);
    }
    acc0 = warp_sum8(acc0);
    acc1 = warp_sum8(acc1);
    if (lane8 == 0) {
        Y[r0] = acc0;
        if (r1 < n_out) Y[r1] = acc1;
    }
}

kernel void mtl_qkvrg_bf16_tail(
    const device ushort* wsink [[buffer(0)]],
    const device ushort* wkdyn [[buffer(1)]],
    const device ushort* wvdyn [[buffer(2)]],
    const device float* X0 [[buffer(3)]],
    const device float* X1 [[buffer(4)]],
    const device float* X2 [[buffer(5)]],
    device float* S [[buffer(6)]],
    device float* Kdyn [[buffer(7)]],
    device float* Vdyn [[buffer(8)]],
    constant QkvrgParams& p [[buffer(9)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    uint warp = tid >> 5;
    uint lane = tid & 31u;
    int gid = int(tgid.x) * 4 + int(warp);
    int m0 = int(tgid.y) * 8;
    int nt = min(8, p.B - m0);
    int tot = p.n_head + 2 * p.dyn_dim;
    if (gid >= tot || nt <= 0) return;

    const device ushort* W;
    const device float* X;
    device float* Y;
    int row, n_out;
    if (gid < p.n_head) { W = wsink; X = X0; Y = S; row = gid; n_out = p.n_head; }
    else if (gid < p.n_head + p.dyn_dim) { W = wkdyn; X = X1; Y = Kdyn; row = gid - p.n_head; n_out = p.dyn_dim; }
    else { W = wvdyn; X = X2; Y = Vdyn; row = gid - p.n_head - p.dyn_dim; n_out = p.dyn_dim; }

    int k4 = p.k >> 2;
    const device ushort4* w4 = reinterpret_cast<const device ushort4*>(W + ulong(row) * ulong(p.k));
    if (nt == 1) {
        const device float4* x4 = reinterpret_cast<const device float4*>(X + ulong(m0) * ulong(p.k));
        float acc = 0.0f;
        for (int j = int(lane); j < k4; j += 32) {
            ushort4 u = w4[j];
            float4 wv(bf16_to_f32(u.x), bf16_to_f32(u.y), bf16_to_f32(u.z), bf16_to_f32(u.w));
            acc += dot(wv, x4[j]);
        }
        float v = simd_sum(acc);
        if (lane == 0) Y[ulong(m0) * ulong(n_out) + ulong(row)] = v;
        return;
    }
    const device float4* xp0 = reinterpret_cast<const device float4*>(X + ulong(m0 + 0) * ulong(p.k));
    const device float4* xp1 = reinterpret_cast<const device float4*>(X + ulong(m0 + min(1, nt - 1)) * ulong(p.k));
    const device float4* xp2 = reinterpret_cast<const device float4*>(X + ulong(m0 + min(2, nt - 1)) * ulong(p.k));
    const device float4* xp3 = reinterpret_cast<const device float4*>(X + ulong(m0 + min(3, nt - 1)) * ulong(p.k));
    const device float4* xp4 = reinterpret_cast<const device float4*>(X + ulong(m0 + min(4, nt - 1)) * ulong(p.k));
    const device float4* xp5 = reinterpret_cast<const device float4*>(X + ulong(m0 + min(5, nt - 1)) * ulong(p.k));
    const device float4* xp6 = reinterpret_cast<const device float4*>(X + ulong(m0 + min(6, nt - 1)) * ulong(p.k));
    const device float4* xp7 = reinterpret_cast<const device float4*>(X + ulong(m0 + min(7, nt - 1)) * ulong(p.k));
    float a0 = 0, a1 = 0, a2 = 0, a3 = 0, a4 = 0, a5 = 0, a6 = 0, a7 = 0;
    for (int j = int(lane); j < k4; j += 32) {
        ushort4 u = w4[j];
        float4 wv(bf16_to_f32(u.x), bf16_to_f32(u.y), bf16_to_f32(u.z), bf16_to_f32(u.w));
        a0 += dot(wv, xp0[j]);
        if (nt > 1) a1 += dot(wv, xp1[j]);
        if (nt > 2) a2 += dot(wv, xp2[j]);
        if (nt > 3) a3 += dot(wv, xp3[j]);
        if (nt > 4) a4 += dot(wv, xp4[j]);
        if (nt > 5) a5 += dot(wv, xp5[j]);
        if (nt > 6) a6 += dot(wv, xp6[j]);
        if (nt > 7) a7 += dot(wv, xp7[j]);
    }
    a0 = simd_sum(a0); if (lane == 0) Y[ulong(m0 + 0) * ulong(n_out) + ulong(row)] = a0;
    if (nt > 1) { a1 = simd_sum(a1); if (lane == 0) Y[ulong(m0 + 1) * ulong(n_out) + ulong(row)] = a1; }
    if (nt > 2) { a2 = simd_sum(a2); if (lane == 0) Y[ulong(m0 + 2) * ulong(n_out) + ulong(row)] = a2; }
    if (nt > 3) { a3 = simd_sum(a3); if (lane == 0) Y[ulong(m0 + 3) * ulong(n_out) + ulong(row)] = a3; }
    if (nt > 4) { a4 = simd_sum(a4); if (lane == 0) Y[ulong(m0 + 4) * ulong(n_out) + ulong(row)] = a4; }
    if (nt > 5) { a5 = simd_sum(a5); if (lane == 0) Y[ulong(m0 + 5) * ulong(n_out) + ulong(row)] = a5; }
    if (nt > 6) { a6 = simd_sum(a6); if (lane == 0) Y[ulong(m0 + 6) * ulong(n_out) + ulong(row)] = a6; }
    if (nt > 7) { a7 = simd_sum(a7); if (lane == 0) Y[ulong(m0 + 7) * ulong(n_out) + ulong(row)] = a7; }
}

kernel void mtl_qkvrg_bf16_tail_b16(
    const device ushort* wsink [[buffer(0)]],
    const device ushort* wkdyn [[buffer(1)]],
    const device ushort* wvdyn [[buffer(2)]],
    const device float* X0 [[buffer(3)]],
    const device float* X1 [[buffer(4)]],
    const device float* X2 [[buffer(5)]],
    device float* S [[buffer(6)]],
    device float* Kdyn [[buffer(7)]],
    device float* Vdyn [[buffer(8)]],
    constant QkvrgParams& p [[buffer(9)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    int gid = int(tgid.x);
    int m0 = int(tgid.y) * 8;
    int nt = min(8, p.B - m0);
    int tot = p.n_head + 2 * p.dyn_dim;
    if (gid >= tot || nt <= 0) return;

    const device ushort* W;
    const device float* X;
    device float* Y;
    int row, n_out;
    if (gid < p.n_head) { W = wsink; X = X0; Y = S; row = gid; n_out = p.n_head; }
    else if (gid < p.n_head + p.dyn_dim) { W = wkdyn; X = X1; Y = Kdyn; row = gid - p.n_head; n_out = p.dyn_dim; }
    else { W = wvdyn; X = X2; Y = Vdyn; row = gid - p.n_head - p.dyn_dim; n_out = p.dyn_dim; }

    int k4 = p.k >> 2;
    const device ushort4* w4 = reinterpret_cast<const device ushort4*>(W + ulong(row) * ulong(p.k));
    const device float4* xp0 = reinterpret_cast<const device float4*>(X + ulong(m0 + 0) * ulong(p.k));
    const device float4* xp1 = reinterpret_cast<const device float4*>(X + ulong(m0 + min(1, nt - 1)) * ulong(p.k));
    const device float4* xp2 = reinterpret_cast<const device float4*>(X + ulong(m0 + min(2, nt - 1)) * ulong(p.k));
    const device float4* xp3 = reinterpret_cast<const device float4*>(X + ulong(m0 + min(3, nt - 1)) * ulong(p.k));
    const device float4* xp4 = reinterpret_cast<const device float4*>(X + ulong(m0 + min(4, nt - 1)) * ulong(p.k));
    const device float4* xp5 = reinterpret_cast<const device float4*>(X + ulong(m0 + min(5, nt - 1)) * ulong(p.k));
    const device float4* xp6 = reinterpret_cast<const device float4*>(X + ulong(m0 + min(6, nt - 1)) * ulong(p.k));
    const device float4* xp7 = reinterpret_cast<const device float4*>(X + ulong(m0 + min(7, nt - 1)) * ulong(p.k));
    float a0 = 0, a1 = 0, a2 = 0, a3 = 0, a4 = 0, a5 = 0, a6 = 0, a7 = 0;
    for (int j = int(tid); j < k4; j += 128) {
        ushort4 u = w4[j];
        float4 wv(bf16_to_f32(u.x), bf16_to_f32(u.y), bf16_to_f32(u.z), bf16_to_f32(u.w));
        a0 += dot(wv, xp0[j]);
        if (nt > 1) a1 += dot(wv, xp1[j]);
        if (nt > 2) a2 += dot(wv, xp2[j]);
        if (nt > 3) a3 += dot(wv, xp3[j]);
        if (nt > 4) a4 += dot(wv, xp4[j]);
        if (nt > 5) a5 += dot(wv, xp5[j]);
        if (nt > 6) a6 += dot(wv, xp6[j]);
        if (nt > 7) a7 += dot(wv, xp7[j]);
    }
    threadgroup float sm[4][8];
    uint wid = tid >> 5;
    uint lane = tid & 31u;
    a0 = simd_sum(a0); a1 = simd_sum(a1); a2 = simd_sum(a2); a3 = simd_sum(a3);
    a4 = simd_sum(a4); a5 = simd_sum(a5); a6 = simd_sum(a6); a7 = simd_sum(a7);
    if (lane == 0u) {
        sm[wid][0] = a0; sm[wid][1] = a1; sm[wid][2] = a2; sm[wid][3] = a3;
        sm[wid][4] = a4; sm[wid][5] = a5; sm[wid][6] = a6; sm[wid][7] = a7;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (int(tid) < nt) {
        Y[ulong(m0 + int(tid)) * ulong(n_out) + ulong(row)] = sm[0][tid] + sm[1][tid] + sm[2][tid] + sm[3][tid];
    }
}

kernel void mtl_gemm_f32_b16(
    const device float* W [[buffer(0)]],
    const device float* X [[buffer(1)]],
    device float* Y [[buffer(2)]],
    constant GemmParams& p [[buffer(3)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_threadgroup]]
) {
    int r0 = int(tgid.x) * 2;
    int r1 = r0 + 1;
    int t0 = int(tgid.y) * 8;
    int nt = min(8, p.B - t0);
    if (r0 >= p.n || nt <= 0) return;
    bool has1 = (r1 < p.n);
    int k4 = p.k >> 2;
    const device float4* w0 = reinterpret_cast<const device float4*>(W + ulong(r0) * ulong(p.k));
    const device float4* w1 = reinterpret_cast<const device float4*>(W + ulong(has1 ? r1 : r0) * ulong(p.k));
    const device float4* x0 = reinterpret_cast<const device float4*>(X + ulong(t0 + 0) * ulong(p.k));
    const device float4* x1 = reinterpret_cast<const device float4*>(X + ulong(t0 + min(1, nt - 1)) * ulong(p.k));
    const device float4* x2 = reinterpret_cast<const device float4*>(X + ulong(t0 + min(2, nt - 1)) * ulong(p.k));
    const device float4* x3 = reinterpret_cast<const device float4*>(X + ulong(t0 + min(3, nt - 1)) * ulong(p.k));
    const device float4* x4p = reinterpret_cast<const device float4*>(X + ulong(t0 + min(4, nt - 1)) * ulong(p.k));
    const device float4* x5 = reinterpret_cast<const device float4*>(X + ulong(t0 + min(5, nt - 1)) * ulong(p.k));
    const device float4* x6 = reinterpret_cast<const device float4*>(X + ulong(t0 + min(6, nt - 1)) * ulong(p.k));
    const device float4* x7 = reinterpret_cast<const device float4*>(X + ulong(t0 + min(7, nt - 1)) * ulong(p.k));
    float a0 = 0, a1 = 0, a2 = 0, a3 = 0, a4 = 0, a5 = 0, a6 = 0, a7 = 0;
    float b0 = 0, b1 = 0, b2 = 0, b3 = 0, b4 = 0, b5 = 0, b6 = 0, b7 = 0;
    for (int j = int(lane); j < k4; j += 32) {
        float4 wa = w0[j];
        float4 wb = w1[j];
        float4 v0 = x0[j]; a0 += dot(wa, v0); b0 += dot(wb, v0);
        if (nt > 1) { float4 v = x1[j]; a1 += dot(wa, v); b1 += dot(wb, v); }
        if (nt > 2) { float4 v = x2[j]; a2 += dot(wa, v); b2 += dot(wb, v); }
        if (nt > 3) { float4 v = x3[j]; a3 += dot(wa, v); b3 += dot(wb, v); }
        if (nt > 4) { float4 v = x4p[j]; a4 += dot(wa, v); b4 += dot(wb, v); }
        if (nt > 5) { float4 v = x5[j]; a5 += dot(wa, v); b5 += dot(wb, v); }
        if (nt > 6) { float4 v = x6[j]; a6 += dot(wa, v); b6 += dot(wb, v); }
        if (nt > 7) { float4 v = x7[j]; a7 += dot(wa, v); b7 += dot(wb, v); }
    }
    float s0 = simd_sum(a0), t_0 = simd_sum(b0);
    if (lane == 0u) { Y[ulong(t0 + 0) * ulong(p.n) + ulong(r0)] = s0; if (has1) Y[ulong(t0 + 0) * ulong(p.n) + ulong(r1)] = t_0; }
    if (nt > 1) { float s = simd_sum(a1), tb = simd_sum(b1); if (lane == 0u) { Y[ulong(t0 + 1) * ulong(p.n) + ulong(r0)] = s; if (has1) Y[ulong(t0 + 1) * ulong(p.n) + ulong(r1)] = tb; } }
    if (nt > 2) { float s = simd_sum(a2), tb = simd_sum(b2); if (lane == 0u) { Y[ulong(t0 + 2) * ulong(p.n) + ulong(r0)] = s; if (has1) Y[ulong(t0 + 2) * ulong(p.n) + ulong(r1)] = tb; } }
    if (nt > 3) { float s = simd_sum(a3), tb = simd_sum(b3); if (lane == 0u) { Y[ulong(t0 + 3) * ulong(p.n) + ulong(r0)] = s; if (has1) Y[ulong(t0 + 3) * ulong(p.n) + ulong(r1)] = tb; } }
    if (nt > 4) { float s = simd_sum(a4), tb = simd_sum(b4); if (lane == 0u) { Y[ulong(t0 + 4) * ulong(p.n) + ulong(r0)] = s; if (has1) Y[ulong(t0 + 4) * ulong(p.n) + ulong(r1)] = tb; } }
    if (nt > 5) { float s = simd_sum(a5), tb = simd_sum(b5); if (lane == 0u) { Y[ulong(t0 + 5) * ulong(p.n) + ulong(r0)] = s; if (has1) Y[ulong(t0 + 5) * ulong(p.n) + ulong(r1)] = tb; } }
    if (nt > 6) { float s = simd_sum(a6), tb = simd_sum(b6); if (lane == 0u) { Y[ulong(t0 + 6) * ulong(p.n) + ulong(r0)] = s; if (has1) Y[ulong(t0 + 6) * ulong(p.n) + ulong(r1)] = tb; } }
    if (nt > 7) { float s = simd_sum(a7), tb = simd_sum(b7); if (lane == 0u) { Y[ulong(t0 + 7) * ulong(p.n) + ulong(r0)] = s; if (has1) Y[ulong(t0 + 7) * ulong(p.n) + ulong(r1)] = tb; } }
}

kernel void mtl_qkvrg_gemm_q4_b8_sg(
    const device uchar* wq [[buffer(0)]], const device uchar* wk [[buffer(1)]], const device uchar* wv [[buffer(2)]], const device uchar* wr [[buffer(3)]], const device uchar* wg [[buffer(4)]],
    const device ushort* wsink [[buffer(5)]], const device ushort* wkdyn [[buffer(6)]], const device ushort* wvdyn [[buffer(7)]],
    const device q8_1_blk* Xq0 [[buffer(8)]], const device q8_1_blk* Xq1 [[buffer(9)]], const device q8_1_blk* Xq2 [[buffer(10)]],
    const device float* X0 [[buffer(11)]], const device float* X1 [[buffer(12)]], const device float* X2 [[buffer(13)]],
    device float* Q [[buffer(14)]], device float* K [[buffer(15)]], device float* V [[buffer(16)]], device float* R [[buffer(17)]], device float* G [[buffer(18)]],
    device float* S [[buffer(19)]], device float* Kdyn [[buffer(20)]], device float* Vdyn [[buffer(21)]],
    constant QkvrgParams& p [[buffer(22)]], uint2 tgid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]
) {
    int o1 = p.q_dim, o2 = o1 + p.kv_dim, o3 = o2 + p.kv_dim, o4 = o3 + p.r_dim, o5 = o4 + p.q_dim;
    int gid0 = int(tgid.x) * 32, m0 = int(tgid.y) * 8;
    if (gid0 >= o5 || m0 >= p.B) return;
    const device uchar* W; const device q8_1_blk* Xq; device float* Y; int n0, n_out;
    if (gid0 < o1) { W = wq; Xq = Xq0; Y = Q; n0 = gid0; n_out = p.q_dim; }
    else if (gid0 < o2) { W = wk; Xq = Xq1; Y = K; n0 = gid0 - o1; n_out = p.kv_dim; }
    else if (gid0 < o3) { W = wv; Xq = Xq2; Y = V; n0 = gid0 - o2; n_out = p.kv_dim; }
    else if (gid0 < o4) { W = wr; Xq = Xq0; Y = R; n0 = gid0 - o3; n_out = p.r_dim; }
    else { W = wg; Xq = Xq0; Y = G; n0 = gid0 - o4; n_out = p.q_dim; }
    int nblk = p.k >> 5;
    ulong rbytes = q4_soa_row_bytes(nblk);
    threadgroup half smA[8][136];
    threadgroup half smB[32][136];
    uint sg = tid >> 5, sg_n = sg * 8;
    simdgroup_float8x8 c0(0.0f);
    int r_w = int(tid >> 2), bk_w = int(tid & 3u), gn_w = n0 + r_w;
    const device uchar* wrow = (gn_w < n_out) ? (W + ulong(gn_w) * rbytes) : nullptr;
    for (int b0k = 0; b0k < nblk; b0k += 4) {
        if (tid < 32) {
            int gm = int(tid >> 2), bk = int(tid & 3u), b = b0k + bk;
            threadgroup half4* da = reinterpret_cast<threadgroup half4*>(&smA[gm][bk * 32]);
            if (m0 + gm < p.B && b < nblk) {
                q8_1_blk xb = Xq[ulong(m0 + gm) * ulong(nblk) + ulong(b)];
                half hd = half(xb.d);
                for (int j = 0; j < 8; ++j) da[j] = half4(xb.q[j]) * hd;
            } else { for (int j = 0; j < 8; ++j) da[j] = half4(0.0h); }
        }
        int bw = b0k + bk_w;
        threadgroup half4* db = reinterpret_cast<threadgroup half4*>(&smB[r_w][bk_w * 32]);
        if (wrow != nullptr && bw < nblk) q4_dequant_to_half4(wrow, nblk, bw, db);
        else { for (int j = 0; j < 8; ++j) db[j] = half4(0.0h); }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (int kk = 0; kk < 128; kk += 8) {
            simdgroup_half8x8 a, bm;
            simdgroup_load(a, &smA[0][kk], 136);
            simdgroup_load(bm, &smB[sg_n][kk], 136, ulong2(0), true);
            simdgroup_multiply_accumulate(c0, a, bm, c0);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    threadgroup float* smC = reinterpret_cast<threadgroup float*>(&smB[0][0]);
    simdgroup_store(c0, smC + sg_n, 32);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (int idx = int(tid); idx < 8 * 32; idx += 128) {
        int m = idx >> 5, n = idx & 31;
        if (m0 + m < p.B && n0 + n < n_out) Y[ulong(m0 + m) * ulong(n_out) + ulong(n0 + n)] = smC[m * 32 + n];
    }
}

kernel void mtl_qkvrg_gemm_q4_b16_sg(
    const device uchar* wq [[buffer(0)]], const device uchar* wk [[buffer(1)]], const device uchar* wv [[buffer(2)]], const device uchar* wr [[buffer(3)]], const device uchar* wg [[buffer(4)]],
    const device ushort* wsink [[buffer(5)]], const device ushort* wkdyn [[buffer(6)]], const device ushort* wvdyn [[buffer(7)]],
    const device q8_1_blk* Xq0 [[buffer(8)]], const device q8_1_blk* Xq1 [[buffer(9)]], const device q8_1_blk* Xq2 [[buffer(10)]],
    const device float* X0 [[buffer(11)]], const device float* X1 [[buffer(12)]], const device float* X2 [[buffer(13)]],
    device float* Q [[buffer(14)]], device float* K [[buffer(15)]], device float* V [[buffer(16)]], device float* R [[buffer(17)]], device float* G [[buffer(18)]],
    device float* S [[buffer(19)]], device float* Kdyn [[buffer(20)]], device float* Vdyn [[buffer(21)]],
    constant QkvrgParams& p [[buffer(22)]], uint2 tgid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]
) {
    int o1 = p.q_dim, o2 = o1 + p.kv_dim, o3 = o2 + p.kv_dim, o4 = o3 + p.r_dim, o5 = o4 + p.q_dim;
    int gid0 = int(tgid.x) * 32, m0 = int(tgid.y) * 16;
    if (gid0 >= o5 || m0 >= p.B) return;
    const device uchar* W; const device q8_1_blk* Xq; device float* Y; int n0, n_out;
    if (gid0 < o1) { W = wq; Xq = Xq0; Y = Q; n0 = gid0; n_out = p.q_dim; }
    else if (gid0 < o2) { W = wk; Xq = Xq1; Y = K; n0 = gid0 - o1; n_out = p.kv_dim; }
    else if (gid0 < o3) { W = wv; Xq = Xq2; Y = V; n0 = gid0 - o2; n_out = p.kv_dim; }
    else if (gid0 < o4) { W = wr; Xq = Xq0; Y = R; n0 = gid0 - o3; n_out = p.r_dim; }
    else { W = wg; Xq = Xq0; Y = G; n0 = gid0 - o4; n_out = p.q_dim; }
    int nblk = p.k >> 5;
    ulong rbytes = q4_soa_row_bytes(nblk);
    threadgroup half smA[16][136];
    threadgroup half smB[32][136];
    uint sg = tid >> 5, sg_n = sg * 8;
    simdgroup_float8x8 c0(0.0f), c1(0.0f);
    int r_w = int(tid >> 2), bk_w = int(tid & 3u), gn_w = n0 + r_w;
    const device uchar* wrow = (gn_w < n_out) ? (W + ulong(gn_w) * rbytes) : nullptr;
    for (int b0k = 0; b0k < nblk; b0k += 4) {
        if (tid < 64) {
            int gm = int(tid >> 2), bk = int(tid & 3u), b = b0k + bk;
            threadgroup half4* da = reinterpret_cast<threadgroup half4*>(&smA[gm][bk * 32]);
            if (m0 + gm < p.B && b < nblk) {
                q8_1_blk xb = Xq[ulong(m0 + gm) * ulong(nblk) + ulong(b)];
                half hd = half(xb.d);
                for (int j = 0; j < 8; ++j) da[j] = half4(xb.q[j]) * hd;
            } else { for (int j = 0; j < 8; ++j) da[j] = half4(0.0h); }
        }
        int bw = b0k + bk_w;
        threadgroup half4* db = reinterpret_cast<threadgroup half4*>(&smB[r_w][bk_w * 32]);
        if (wrow != nullptr && bw < nblk) q4_dequant_to_half4(wrow, nblk, bw, db);
        else { for (int j = 0; j < 8; ++j) db[j] = half4(0.0h); }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (int kk = 0; kk < 128; kk += 8) {
            simdgroup_half8x8 a0, a1, bm;
            simdgroup_load(a0, &smA[0][kk], 136);
            simdgroup_load(a1, &smA[8][kk], 136);
            simdgroup_load(bm, &smB[sg_n][kk], 136, ulong2(0), true);
            simdgroup_multiply_accumulate(c0, a0, bm, c0);
            simdgroup_multiply_accumulate(c1, a1, bm, c1);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    threadgroup float* smC = reinterpret_cast<threadgroup float*>(&smB[0][0]);
    simdgroup_store(c0, smC + sg_n, 32);
    simdgroup_store(c1, smC + 8 * 32 + sg_n, 32);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (int idx = int(tid); idx < 16 * 32; idx += 128) {
        int m = idx >> 5, n = idx & 31;
        if (m0 + m < p.B && n0 + n < n_out) Y[ulong(m0 + m) * ulong(n_out) + ulong(n0 + n)] = smC[m * 32 + n];
    }
}

kernel void mtl_qkvrg_gemm_sudot4(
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
    uint tid [[thread_index_in_threadgroup]]
) {
    int grp = int(tid >> 3);
    uint lane8 = tid & 7u;
    int gid = int(tgid.x) * 16 + grp;
    int t0 = int(tgid.y) * 8;
    int nt = min(8, p.B - t0);
    if (nt <= 0) return;

    int o1 = p.q_dim;
    int o2 = o1 + p.kv_dim;
    int o3 = o2 + p.kv_dim;
    int o4 = o3 + p.r_dim;
    int o5 = o4 + p.q_dim;
    int o6 = o5 + p.n_head;
    int o7 = o6 + p.dyn_dim;
    int o8 = o7 + p.dyn_dim;
    if (gid >= o8) return;

    if (gid < o5) {
        const device uchar* W;
        const device q8_1_blk* Xq;
        device float* Y;
        int row, n_out;
        if (gid < o1) { W = wq; Xq = Xq0; Y = Q; row = gid; n_out = p.q_dim; }
        else if (gid < o2) { W = wk; Xq = Xq1; Y = K; row = gid - o1; n_out = p.kv_dim; }
        else if (gid < o3) { W = wv; Xq = Xq2; Y = V; row = gid - o2; n_out = p.kv_dim; }
        else if (gid < o4) { W = wr; Xq = Xq0; Y = R; row = gid - o3; n_out = p.r_dim; }
        else { W = wg; Xq = Xq0; Y = G; row = gid - o4; n_out = p.q_dim; }
        int nblk = p.k >> 5;
        float a0 = 0, a1 = 0, a2 = 0, a3 = 0, a4 = 0, a5 = 0, a6 = 0, a7 = 0;
        if (p.is_q4) {
            ulong rbytes = q4_soa_row_bytes(nblk);
            const device uchar* wrow = W + ulong(row) * rbytes;
            const device uint4* qrow = reinterpret_cast<const device uint4*>(wrow);
            const device half* drow = reinterpret_cast<const device half*>(wrow + ulong(nblk) * 16ul);
            for (int b = int(lane8); b < nblk; b += 8) {
                short4 w0, w1, w2, w3, w4, w5, w6, w7;
                q4_unpack_s4(qrow[b], w0, w1, w2, w3, w4, w5, w6, w7);
                float dw = float(drow[b]);
                a0 += q4_dot_unpacked(w0, w1, w2, w3, w4, w5, w6, w7, dw, Xq[ulong(t0 + 0) * ulong(nblk) + ulong(b)]);
                if (nt > 1) a1 += q4_dot_unpacked(w0, w1, w2, w3, w4, w5, w6, w7, dw, Xq[ulong(t0 + 1) * ulong(nblk) + ulong(b)]);
                if (nt > 2) a2 += q4_dot_unpacked(w0, w1, w2, w3, w4, w5, w6, w7, dw, Xq[ulong(t0 + 2) * ulong(nblk) + ulong(b)]);
                if (nt > 3) a3 += q4_dot_unpacked(w0, w1, w2, w3, w4, w5, w6, w7, dw, Xq[ulong(t0 + 3) * ulong(nblk) + ulong(b)]);
                if (nt > 4) a4 += q4_dot_unpacked(w0, w1, w2, w3, w4, w5, w6, w7, dw, Xq[ulong(t0 + 4) * ulong(nblk) + ulong(b)]);
                if (nt > 5) a5 += q4_dot_unpacked(w0, w1, w2, w3, w4, w5, w6, w7, dw, Xq[ulong(t0 + 5) * ulong(nblk) + ulong(b)]);
                if (nt > 6) a6 += q4_dot_unpacked(w0, w1, w2, w3, w4, w5, w6, w7, dw, Xq[ulong(t0 + 6) * ulong(nblk) + ulong(b)]);
                if (nt > 7) a7 += q4_dot_unpacked(w0, w1, w2, w3, w4, w5, w6, w7, dw, Xq[ulong(t0 + 7) * ulong(nblk) + ulong(b)]);
            }
        } else {
            const device uchar* wrow = W + ulong(row) * ulong(nblk) * 34ul;
            for (int b = int(lane8); b < nblk; b += 8) {
                const device uchar* bp = wrow + ulong(b) * 34ul;
                a0 += dot_q8_0_q8_1_blk(bp, Xq[ulong(t0 + 0) * ulong(nblk) + ulong(b)]);
                if (nt > 1) a1 += dot_q8_0_q8_1_blk(bp, Xq[ulong(t0 + 1) * ulong(nblk) + ulong(b)]);
                if (nt > 2) a2 += dot_q8_0_q8_1_blk(bp, Xq[ulong(t0 + 2) * ulong(nblk) + ulong(b)]);
                if (nt > 3) a3 += dot_q8_0_q8_1_blk(bp, Xq[ulong(t0 + 3) * ulong(nblk) + ulong(b)]);
                if (nt > 4) a4 += dot_q8_0_q8_1_blk(bp, Xq[ulong(t0 + 4) * ulong(nblk) + ulong(b)]);
                if (nt > 5) a5 += dot_q8_0_q8_1_blk(bp, Xq[ulong(t0 + 5) * ulong(nblk) + ulong(b)]);
                if (nt > 6) a6 += dot_q8_0_q8_1_blk(bp, Xq[ulong(t0 + 6) * ulong(nblk) + ulong(b)]);
                if (nt > 7) a7 += dot_q8_0_q8_1_blk(bp, Xq[ulong(t0 + 7) * ulong(nblk) + ulong(b)]);
            }
        }
        a0 = warp_sum8(a0); if (lane8 == 0) Y[ulong(t0 + 0) * ulong(n_out) + ulong(row)] = a0;
        if (nt > 1) { a1 = warp_sum8(a1); if (lane8 == 0) Y[ulong(t0 + 1) * ulong(n_out) + ulong(row)] = a1; }
        if (nt > 2) { a2 = warp_sum8(a2); if (lane8 == 0) Y[ulong(t0 + 2) * ulong(n_out) + ulong(row)] = a2; }
        if (nt > 3) { a3 = warp_sum8(a3); if (lane8 == 0) Y[ulong(t0 + 3) * ulong(n_out) + ulong(row)] = a3; }
        if (nt > 4) { a4 = warp_sum8(a4); if (lane8 == 0) Y[ulong(t0 + 4) * ulong(n_out) + ulong(row)] = a4; }
        if (nt > 5) { a5 = warp_sum8(a5); if (lane8 == 0) Y[ulong(t0 + 5) * ulong(n_out) + ulong(row)] = a5; }
        if (nt > 6) { a6 = warp_sum8(a6); if (lane8 == 0) Y[ulong(t0 + 6) * ulong(n_out) + ulong(row)] = a6; }
        if (nt > 7) { a7 = warp_sum8(a7); if (lane8 == 0) Y[ulong(t0 + 7) * ulong(n_out) + ulong(row)] = a7; }
    } else {
        const device ushort* W;
        const device float* X;
        device float* Y;
        int row, n_out;
        if (gid < o6) { W = wsink; X = X0; Y = S; row = gid - o5; n_out = p.n_head; }
        else if (gid < o7) { W = wkdyn; X = X1; Y = Kdyn; row = gid - o6; n_out = p.dyn_dim; }
        else { W = wvdyn; X = X2; Y = Vdyn; row = gid - o7; n_out = p.dyn_dim; }
        const device ushort* wrow = W + ulong(row) * ulong(p.k);
        float a0 = 0, a1 = 0, a2 = 0, a3 = 0, a4 = 0, a5 = 0, a6 = 0, a7 = 0;
        for (int j = int(lane8); j < p.k; j += 8) {
            float wv_f = bf16_to_f32(wrow[j]);
            a0 = fma(wv_f, X[ulong(t0 + 0) * ulong(p.k) + ulong(j)], a0);
            if (nt > 1) a1 = fma(wv_f, X[ulong(t0 + 1) * ulong(p.k) + ulong(j)], a1);
            if (nt > 2) a2 = fma(wv_f, X[ulong(t0 + 2) * ulong(p.k) + ulong(j)], a2);
            if (nt > 3) a3 = fma(wv_f, X[ulong(t0 + 3) * ulong(p.k) + ulong(j)], a3);
            if (nt > 4) a4 = fma(wv_f, X[ulong(t0 + 4) * ulong(p.k) + ulong(j)], a4);
            if (nt > 5) a5 = fma(wv_f, X[ulong(t0 + 5) * ulong(p.k) + ulong(j)], a5);
            if (nt > 6) a6 = fma(wv_f, X[ulong(t0 + 6) * ulong(p.k) + ulong(j)], a6);
            if (nt > 7) a7 = fma(wv_f, X[ulong(t0 + 7) * ulong(p.k) + ulong(j)], a7);
        }
        a0 = warp_sum8(a0); if (lane8 == 0) Y[ulong(t0 + 0) * ulong(n_out) + ulong(row)] = a0;
        if (nt > 1) { a1 = warp_sum8(a1); if (lane8 == 0) Y[ulong(t0 + 1) * ulong(n_out) + ulong(row)] = a1; }
        if (nt > 2) { a2 = warp_sum8(a2); if (lane8 == 0) Y[ulong(t0 + 2) * ulong(n_out) + ulong(row)] = a2; }
        if (nt > 3) { a3 = warp_sum8(a3); if (lane8 == 0) Y[ulong(t0 + 3) * ulong(n_out) + ulong(row)] = a3; }
        if (nt > 4) { a4 = warp_sum8(a4); if (lane8 == 0) Y[ulong(t0 + 4) * ulong(n_out) + ulong(row)] = a4; }
        if (nt > 5) { a5 = warp_sum8(a5); if (lane8 == 0) Y[ulong(t0 + 5) * ulong(n_out) + ulong(row)] = a5; }
        if (nt > 6) { a6 = warp_sum8(a6); if (lane8 == 0) Y[ulong(t0 + 6) * ulong(n_out) + ulong(row)] = a6; }
        if (nt > 7) { a7 = warp_sum8(a7); if (lane8 == 0) Y[ulong(t0 + 7) * ulong(n_out) + ulong(row)] = a7; }
    }
}

struct WoConvResParams {
    int n_embd;
    int q_dim;
    int B;
    int is_q4;
    int has_snap;
    int has_block_dst;
};

kernel void mtl_wo_conv_res_q4_b1(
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
    uint tid [[thread_index_in_threadgroup]]
) {
    int nblk = p.q_dim >> 5;
    threadgroup short4 sm_x[96 * 8];
    threadgroup float sm_d[96];
    threadgroup int sm_s[96];
    for (int b = int(tid); b < nblk; b += 128) {
        q8_1_blk xb = Xq[b];
        sm_d[b] = xb.d;
        sm_s[b] = -8 * xb.s;
        for (int j = 0; j < 8; ++j) sm_x[b * 8 + j] = short4(xb.q[j]);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    int grp = int(tid >> 3);
    uint lane8 = tid & 7u;
    int r0 = int(tgid) * 32 + grp * 2;
    int r1 = r0 + 1;
    if (r0 >= p.n_embd) return;
    int r1c = min(r1, p.n_embd - 1);
    ulong rbytes = q4_soa_row_bytes(nblk);
    const device uint4* q0 = reinterpret_cast<const device uint4*>(W + ulong(r0) * rbytes);
    const device half* d0 = reinterpret_cast<const device half*>(W + ulong(r0) * rbytes + ulong(nblk) * 16ul);
    const device uint4* q1 = reinterpret_cast<const device uint4*>(W + ulong(r1c) * rbytes);
    const device half* d1 = reinterpret_cast<const device half*>(W + ulong(r1c) * rbytes + ulong(nblk) * 16ul);

    float acc0 = 0.0f, acc1 = 0.0f;
    for (int b = int(lane8); b < nblk; b += 8) {
        const threadgroup short4* sx = sm_x + b * 8;
        float xd = sm_d[b];
        int xs = sm_s[b];
        acc0 += dot_q4_smx_blk(q0[b], float(d0[b]), sx, xd, xs);
        acc1 += dot_q4_smx_blk(q1[b], float(d1[b]), sx, xd, xs);
    }
    acc0 = warp_sum8(acc0);
    acc1 = warp_sum8(acc1);
    if (lane8 == 0) {
        float sc = rsqrt(5.0f);
        for (int k = 0; k < 2; ++k) {
            int row = (k == 0) ? r0 : r1;
            if (row >= p.n_embd) break;
            float o = (k == 0) ? acc0 : acc1;
            device float* hc = hist + ulong(row) * 3ul;
            float h0 = hc[0], h1 = hc[1], h2 = hc[2];
            const device float* wc = conv_w + ulong(row) * 4ul;
            float co = (o + wc[0] * h0 + wc[1] * h1 + wc[2] * h2 + wc[3] * o) * sc;
            hc[0] = h1; hc[1] = h2; hc[2] = o;
            if (p.has_snap) {
                device float* sd = snap + ulong(row) * 3ul;
                sd[0] = h1; sd[1] = h2; sd[2] = o;
            }
            if (p.has_block_dst) {
                block_dst[row] = add_src[row];
                out[row] = co;
            } else {
                out[row] = add_src[row] + co;
            }
        }
    }
}

kernel void mtl_wo_conv_res_q4_b8_sg(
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
    uint tid [[thread_index_in_threadgroup]]
) {
    int n0 = int(tgid) * 32;
    int nblk = p.q_dim >> 5;
    ulong rbytes = q4_soa_row_bytes(nblk);
    threadgroup half smA[8][136];
    threadgroup half smB[32][136];
    uint sg = tid >> 5;
    uint sg_n = sg * 8;
    simdgroup_float8x8 c0(0.0f);
    int r_w = int(tid >> 2);
    int bk_w = int(tid & 3u);
    int gn_w = n0 + r_w;
    const device uchar* wrow = (gn_w < p.n_embd) ? (W + ulong(gn_w) * rbytes) : nullptr;

    for (int b0k = 0; b0k < nblk; b0k += 4) {
        if (tid < 32) {
            int gm = int(tid >> 2);
            int bk = int(tid & 3u);
            int b = b0k + bk;
            threadgroup half4* da = reinterpret_cast<threadgroup half4*>(&smA[gm][bk * 32]);
            if (gm < p.B && b < nblk) {
                q8_1_blk xb = Xq[ulong(gm) * ulong(nblk) + ulong(b)];
                half hd = half(xb.d);
                for (int j = 0; j < 8; ++j) da[j] = half4(xb.q[j]) * hd;
            } else {
                for (int j = 0; j < 8; ++j) da[j] = half4(0.0h);
            }
        }
        int bw = b0k + bk_w;
        threadgroup half4* dst = reinterpret_cast<threadgroup half4*>(&smB[r_w][bk_w * 32]);
        if (wrow != nullptr && bw < nblk) {
            q4_dequant_to_half4(wrow, nblk, bw, dst);
        } else {
            for (int j = 0; j < 8; ++j) dst[j] = half4(0.0h);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (int kk = 0; kk < 128; kk += 8) {
            simdgroup_half8x8 a, bm;
            simdgroup_load(a, &smA[0][kk], 136);
            simdgroup_load(bm, &smB[sg_n][kk], 136, ulong2(0), true);
            simdgroup_multiply_accumulate(c0, a, bm, c0);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    threadgroup float* smC = reinterpret_cast<threadgroup float*>(&smB[0][0]);
    simdgroup_store(c0, smC + sg_n, 32);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid < 32) {
        int row = n0 + int(tid);
        if (row < p.n_embd) {
            device float* hc = hist + ulong(row) * 3ul;
            float h0 = hc[0], h1 = hc[1], h2 = hc[2];
            const device float* wc = conv_w + ulong(row) * 4ul;
            float w0 = wc[0], w1 = wc[1], w2 = wc[2], w3 = wc[3];
            float sc = rsqrt(5.0f);
            ulong e3 = ulong(p.n_embd) * 3ul;
            for (int t = 0; t < p.B; ++t) {
                float o = smC[t * 32 + int(tid)];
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

kernel void mtl_wo_conv_res_q4_batch_snap(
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
    uint tid [[thread_index_in_threadgroup]]
) {
    int grp = int(tid >> 3);
    uint lane8 = tid & 7u;
    int row = int(tgid) * 16 + grp;
    if (row >= p.n_embd) return;
    int nblk = p.q_dim >> 5;
    ulong rbytes = p.is_q4 ? q4_soa_row_bytes(nblk) : (ulong(nblk) * 34ul);
    const device uchar* wrow = W + ulong(row) * rbytes;
    const device uint4* qrow = reinterpret_cast<const device uint4*>(wrow);
    const device half* drow = reinterpret_cast<const device half*>(wrow + ulong(nblk) * 16ul);

    float a0 = 0, a1 = 0, a2 = 0, a3 = 0, a4 = 0, a5 = 0, a6 = 0, a7 = 0;
    for (int b = int(lane8); b < nblk; b += 8) {
        if (p.is_q4) {
            short4 w0, w1, w2, w3, w4, w5, w6, w7;
            q4_unpack_s4(qrow[b], w0, w1, w2, w3, w4, w5, w6, w7);
            float dw = float(drow[b]);
            a0 += q4_dot_unpacked(w0, w1, w2, w3, w4, w5, w6, w7, dw, Xq[0ul * ulong(nblk) + ulong(b)]);
            if (p.B > 1) a1 += q4_dot_unpacked(w0, w1, w2, w3, w4, w5, w6, w7, dw, Xq[1ul * ulong(nblk) + ulong(b)]);
            if (p.B > 2) a2 += q4_dot_unpacked(w0, w1, w2, w3, w4, w5, w6, w7, dw, Xq[2ul * ulong(nblk) + ulong(b)]);
            if (p.B > 3) a3 += q4_dot_unpacked(w0, w1, w2, w3, w4, w5, w6, w7, dw, Xq[3ul * ulong(nblk) + ulong(b)]);
            if (p.B > 4) a4 += q4_dot_unpacked(w0, w1, w2, w3, w4, w5, w6, w7, dw, Xq[4ul * ulong(nblk) + ulong(b)]);
            if (p.B > 5) a5 += q4_dot_unpacked(w0, w1, w2, w3, w4, w5, w6, w7, dw, Xq[5ul * ulong(nblk) + ulong(b)]);
            if (p.B > 6) a6 += q4_dot_unpacked(w0, w1, w2, w3, w4, w5, w6, w7, dw, Xq[6ul * ulong(nblk) + ulong(b)]);
            if (p.B > 7) a7 += q4_dot_unpacked(w0, w1, w2, w3, w4, w5, w6, w7, dw, Xq[7ul * ulong(nblk) + ulong(b)]);
        } else {
            const device uchar* bp = wrow + ulong(b) * 34ul;
            a0 += dot_q8_0_q8_1_blk(bp, Xq[0ul * ulong(nblk) + ulong(b)]);
            if (p.B > 1) a1 += dot_q8_0_q8_1_blk(bp, Xq[1ul * ulong(nblk) + ulong(b)]);
            if (p.B > 2) a2 += dot_q8_0_q8_1_blk(bp, Xq[2ul * ulong(nblk) + ulong(b)]);
            if (p.B > 3) a3 += dot_q8_0_q8_1_blk(bp, Xq[3ul * ulong(nblk) + ulong(b)]);
            if (p.B > 4) a4 += dot_q8_0_q8_1_blk(bp, Xq[4ul * ulong(nblk) + ulong(b)]);
            if (p.B > 5) a5 += dot_q8_0_q8_1_blk(bp, Xq[5ul * ulong(nblk) + ulong(b)]);
            if (p.B > 6) a6 += dot_q8_0_q8_1_blk(bp, Xq[6ul * ulong(nblk) + ulong(b)]);
            if (p.B > 7) a7 += dot_q8_0_q8_1_blk(bp, Xq[7ul * ulong(nblk) + ulong(b)]);
        }
    }
    float vals[8];
    vals[0] = warp_sum8(a0);
    if (p.B > 1) vals[1] = warp_sum8(a1);
    if (p.B > 2) vals[2] = warp_sum8(a2);
    if (p.B > 3) vals[3] = warp_sum8(a3);
    if (p.B > 4) vals[4] = warp_sum8(a4);
    if (p.B > 5) vals[5] = warp_sum8(a5);
    if (p.B > 6) vals[6] = warp_sum8(a6);
    if (p.B > 7) vals[7] = warp_sum8(a7);
    if (lane8 == 0) {
        device float* hc = hist + ulong(row) * 3ul;
        float h0 = hc[0], h1 = hc[1], h2 = hc[2];
        const device float* wc = conv_w + ulong(row) * 4ul;
        float w0 = wc[0], w1 = wc[1], w2 = wc[2], w3 = wc[3];
        float sc = rsqrt(5.0f);
        ulong e3 = ulong(p.n_embd) * 3ul;
        for (int t = 0; t < p.B; ++t) {
            float o = vals[t];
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

kernel void mtl_loop_ctrl_down_3_b16(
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
    uint tid [[thread_index_in_threadgroup]]
) {
    int r0 = int(tgid.x) * 8;
    int t0 = int(tgid.y) * 2;
    int q = int(tgid.z);
    if (r0 >= p.rank || t0 >= p.B || q >= 3) return;
    int nr = min(8, p.rank - r0);
    int nt = min(2, p.B - t0);
    const device float* cur = (q == 0) ? cur0 : ((q == 1) ? cur1 : cur2);
    const device float* msg = msgs + ulong(q) * ulong(p.max_B) * ulong(p.n_embd);
    const device float* wd = (q == 0) ? wd0 : ((q == 1) ? wd1 : wd2);
    int n4 = p.n_embd >> 2;
    uint wid = tid >> 5;
    uint lane = tid & 31u;
    int j0 = int(tid), j1 = int(tid) + 256, j2 = int(tid) + 512;
    bool ok0 = (j0 < n4), ok1 = (j1 < n4), ok2 = (j2 < n4);
    const device float4* c40 = reinterpret_cast<const device float4*>(cur + ulong(t0) * ulong(p.n_embd));
    const device float4* m40 = reinterpret_cast<const device float4*>(msg + ulong(t0) * ulong(p.n_embd));
    const device float4* c41 = reinterpret_cast<const device float4*>(cur + ulong(t0 + (nt > 1 ? 1 : 0)) * ulong(p.n_embd));
    const device float4* m41 = reinterpret_cast<const device float4*>(msg + ulong(t0 + (nt > 1 ? 1 : 0)) * ulong(p.n_embd));
    float4 cv00 = ok0 ? c40[j0] : float4(0.0f);
    float4 cv01 = ok1 ? c40[j1] : float4(0.0f);
    float4 cv02 = ok2 ? c40[j2] : float4(0.0f);
    float4 mv00 = ok0 ? m40[j0] : float4(0.0f);
    float4 mv01 = ok1 ? m40[j1] : float4(0.0f);
    float4 mv02 = ok2 ? m40[j2] : float4(0.0f);
    float4 cv10 = (nt > 1 && ok0) ? c41[j0] : float4(0.0f);
    float4 cv11 = (nt > 1 && ok1) ? c41[j1] : float4(0.0f);
    float4 cv12 = (nt > 1 && ok2) ? c41[j2] : float4(0.0f);
    float4 mv10 = (nt > 1 && ok0) ? m41[j0] : float4(0.0f);
    float4 mv11 = (nt > 1 && ok1) ? m41[j1] : float4(0.0f);
    float4 mv12 = (nt > 1 && ok2) ? m41[j2] : float4(0.0f);
    float sc0 = simd_sum(dot(cv00, cv00) + dot(cv01, cv01) + dot(cv02, cv02));
    float sm0 = simd_sum(dot(mv00, mv00) + dot(mv01, mv01) + dot(mv02, mv02));
    float sc1 = (nt > 1) ? simd_sum(dot(cv10, cv10) + dot(cv11, cv11) + dot(cv12, cv12)) : 0.0f;
    float sm1 = (nt > 1) ? simd_sum(dot(mv10, mv10) + dot(mv11, mv11) + dot(mv12, mv12)) : 0.0f;
    threadgroup float red_c[2][8];
    threadgroup float red_m[2][8];
    threadgroup float rc_s[2];
    threadgroup float rm_s[2];
    if (lane == 0u) {
        red_c[0][wid] = sc0; red_m[0][wid] = sm0;
        red_c[1][wid] = sc1; red_m[1][wid] = sm1;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid < uint(nt)) {
        float tc = 0.0f, tm = 0.0f;
        for (int i = 0; i < 8; ++i) { tc += red_c[tid][i]; tm += red_m[tid][i]; }
        rc_s[tid] = rsqrt(tc / float(p.n_embd) + 1e-6f);
        rm_s[tid] = rsqrt(tm / float(p.n_embd) + 1e-6f);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float rc0 = rc_s[0], rm0 = rm_s[0];
    float rc1 = (nt > 1) ? rc_s[1] : 0.0f, rm1 = (nt > 1) ? rm_s[1] : 0.0f;
    cv00 *= rc0; cv01 *= rc0; cv02 *= rc0;
    mv00 *= rm0; mv01 *= rm0; mv02 *= rm0;
    if (nt > 1) {
        cv10 *= rc1; cv11 *= rc1; cv12 *= rc1;
        mv10 *= rm1; mv11 *= rm1; mv12 *= rm1;
    }
    threadgroup float red_a[16][8];
    for (int rr = 0; rr < nr; ++rr) {
        const device float4* wr0 = reinterpret_cast<const device float4*>(wd + ulong(r0 + rr) * ulong(2 * p.n_embd));
        float a0 = 0.0f, a1 = 0.0f;
        if (ok0) {
            float4 w0 = wr0[j0], w1 = wr0[n4 + j0];
            a0 += dot(w0, cv00) + dot(w1, mv00);
            if (nt > 1) a1 += dot(w0, cv10) + dot(w1, mv10);
        }
        if (ok1) {
            float4 w0 = wr0[j1], w1 = wr0[n4 + j1];
            a0 += dot(w0, cv01) + dot(w1, mv01);
            if (nt > 1) a1 += dot(w0, cv11) + dot(w1, mv11);
        }
        if (ok2) {
            float4 w0 = wr0[j2], w1 = wr0[n4 + j2];
            a0 += dot(w0, cv02) + dot(w1, mv02);
            if (nt > 1) a1 += dot(w0, cv12) + dot(w1, mv12);
        }
        float s0 = simd_sum(a0);
        float s1 = (nt > 1) ? simd_sum(a1) : 0.0f;
        if (lane == 0u) {
            red_a[rr * 2 + 0][wid] = s0;
            if (nt > 1) red_a[rr * 2 + 1][wid] = s1;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid < uint(nr * nt)) {
        int rr = int(tid) / nt;
        int m = int(tid) - rr * nt;
        float tot = 0.0f;
        for (int i = 0; i < 8; ++i) tot += red_a[rr * 2 + m][i];
        h_out[(ulong(q) * ulong(p.B) + ulong(t0 + m)) * ulong(p.rank) + ulong(r0 + rr)] = tot;
    }
}

union LoopDownSgSm {
    struct {
        half a[32][40];
        half b[64][40];
    } ab;
    float c[32][64];
};

inline void loop_ctrl_down_sg32x64_core(
    const device float* cur,
    const device float* msg,
    const device float* wd,
    device float* h_dst,
    threadgroup float* sm_rc,
    threadgroup float* sm_rm,
    threadgroup LoopDownSgSm& sm,
    int n_embd, int rank, int B,
    int r0, int t0,
    uint tid, uint sg, uint lane
) {
    int nt = min(32, B - t0);
    int nr = min(64, rank - r0);
    int n4 = n_embd >> 2;
    for (int m = int(sg); m < nt; m += 4) {
        const device float4* c4 = reinterpret_cast<const device float4*>(cur + ulong(t0 + m) * ulong(n_embd));
        const device float4* m4 = reinterpret_cast<const device float4*>(msg + ulong(t0 + m) * ulong(n_embd));
        float sc = 0.0f, smv = 0.0f;
        for (int j = int(lane); j < n4; j += 32) {
            float4 vc = c4[j], vm = m4[j];
            sc += dot(vc, vc);
            smv += dot(vm, vm);
        }
        sc = simd_sum(sc);
        smv = simd_sum(smv);
        if (lane == 0u) {
            sm_rc[m] = rsqrt(sc / float(n_embd) + 1e-6f);
            sm_rm[m] = rsqrt(smv / float(n_embd) + 1e-6f);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    simdgroup_float8x8 acc[2][4];
    for (int i = 0; i < 2; ++i)
        for (int j = 0; j < 4; ++j)
            acc[i][j] = simdgroup_float8x8(0.0f);

    uint sg_m = (sg >> 1) * 16u;
    uint sg_n = (sg & 1u) * 32u;
    int row16 = int(tid >> 3);
    int c4 = int(tid & 7u);
    int w_stride4 = n4 * 2;
    const device float4* cur4_all = reinterpret_cast<const device float4*>(cur);
    const device float4* msg4_all = reinterpret_cast<const device float4*>(msg);
    const device float4* wd4_all = reinterpret_cast<const device float4*>(wd);

    for (int k0 = 0; k0 < n_embd; k0 += 32) {
        int k4 = k0 >> 2;
        for (int pass = 0; pass < 2; ++pass) {
            const device float4* x4 = (pass == 0) ? cur4_all : msg4_all;
            const threadgroup float* r_arr = (pass == 0) ? sm_rc : sm_rm;
            int wk4 = k4 + pass * n4;
            for (int ms = 0; ms < 2; ++ms) {
                int lm = row16 + ms * 16;
                half4 hv = (lm < nt) ? half4(x4[ulong(t0 + lm) * ulong(n4) + ulong(k4 + c4)] * r_arr[lm]) : half4(0.0h);
                *reinterpret_cast<threadgroup half4*>(&sm.ab.a[lm][c4 * 4]) = hv;
            }
            for (int ns = 0; ns < 4; ++ns) {
                int lr = row16 + ns * 16;
                half4 hv = (lr < nr) ? half4(wd4_all[ulong(r0 + lr) * ulong(w_stride4) + ulong(wk4 + c4)]) : half4(0.0h);
                *reinterpret_cast<threadgroup half4*>(&sm.ab.b[lr][c4 * 4]) = hv;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            for (int kk = 0; kk < 32; kk += 8) {
                simdgroup_half8x8 a0, a1, b0, b1, b2, b3;
                simdgroup_load(a0, &sm.ab.a[sg_m + 0u][kk], 40);
                simdgroup_load(a1, &sm.ab.a[sg_m + 8u][kk], 40);
                simdgroup_load(b0, &sm.ab.b[sg_n + 0u][kk], 40, ulong2(0), true);
                simdgroup_load(b1, &sm.ab.b[sg_n + 8u][kk], 40, ulong2(0), true);
                simdgroup_load(b2, &sm.ab.b[sg_n + 16u][kk], 40, ulong2(0), true);
                simdgroup_load(b3, &sm.ab.b[sg_n + 24u][kk], 40, ulong2(0), true);
                simdgroup_multiply_accumulate(acc[0][0], a0, b0, acc[0][0]);
                simdgroup_multiply_accumulate(acc[0][1], a0, b1, acc[0][1]);
                simdgroup_multiply_accumulate(acc[0][2], a0, b2, acc[0][2]);
                simdgroup_multiply_accumulate(acc[0][3], a0, b3, acc[0][3]);
                simdgroup_multiply_accumulate(acc[1][0], a1, b0, acc[1][0]);
                simdgroup_multiply_accumulate(acc[1][1], a1, b1, acc[1][1]);
                simdgroup_multiply_accumulate(acc[1][2], a1, b2, acc[1][2]);
                simdgroup_multiply_accumulate(acc[1][3], a1, b3, acc[1][3]);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    for (int i = 0; i < 2; ++i)
        for (int j = 0; j < 4; ++j)
            simdgroup_store(acc[i][j], &sm.c[sg_m + uint(i * 8)][sg_n + uint(j * 8)], 64);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (int idx = int(tid); idx < nt * nr; idx += 128) {
        int lm = idx / nr;
        int lr = idx - lm * nr;
        h_dst[ulong(t0 + lm) * ulong(rank) + ulong(r0 + lr)] = sm.c[lm][lr];
    }
}

kernel void mtl_loop_ctrl_down_sg32x64(
    const device float* cur [[buffer(0)]],
    const device float* msg [[buffer(1)]],
    const device float* w_down [[buffer(2)]],
    device float* h_out [[buffer(3)]],
    constant LoopCtrlParams& p [[buffer(4)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    int r0 = int(tgid.x) * 64;
    int t0 = int(tgid.y) * 32;
    if (r0 >= p.rank || t0 >= p.B) return;
    threadgroup float sm_rc[32];
    threadgroup float sm_rm[32];
    threadgroup LoopDownSgSm sm;
    loop_ctrl_down_sg32x64_core(cur, msg, w_down, h_out, sm_rc, sm_rm, sm, p.n_embd, p.rank, p.B, r0, t0, tid, tid >> 5, tid & 31u);
}

kernel void mtl_loop_ctrl_down_3_sg32x64(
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
    uint tid [[thread_index_in_threadgroup]]
) {
    int r0 = int(tgid.x) * 64;
    int t0 = int(tgid.y) * 32;
    int q = int(tgid.z);
    if (r0 >= p.rank || t0 >= p.B || q >= 3) return;
    const device float* cur = (q == 0) ? cur0 : ((q == 1) ? cur1 : cur2);
    const device float* msg = msgs + ulong(q) * ulong(p.max_B) * ulong(p.n_embd);
    const device float* wd = (q == 0) ? wd0 : ((q == 1) ? wd1 : wd2);
    device float* h_dst = h_out + ulong(q) * ulong(p.B) * ulong(p.rank);
    threadgroup float sm_rc[32];
    threadgroup float sm_rm[32];
    threadgroup LoopDownSgSm sm;
    loop_ctrl_down_sg32x64_core(cur, msg, wd, h_dst, sm_rc, sm_rm, sm, p.n_embd, p.rank, p.B, r0, t0, tid, tid >> 5, tid & 31u);
}
