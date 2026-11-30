struct RadLlmLowBitParams { int n; int k; int B; };
struct RadLlmQ2GuParams { int n_ff; int k_dim; int act_kind; };
struct RadLlmQ2QkvParams { int n_q; int n_kv; int k_dim; };

kernel void mtl_rad_llm_q1_0_dequant_f16(
    const device uchar* W [[buffer(0)]],
    device half* dst [[buffer(1)]],
    constant RadLlmLowBitParams& p [[buffer(2)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]])
{
    int row = int(tgid);
    if (row >= p.n) return;
    int nblk = p.k >> 7;
    const device uchar* wrow = W + ulong(row) * ulong(nblk) * 18ul;
    device half4* drow = reinterpret_cast<device half4*>(dst + ulong(row) * ulong(p.k));
    int total_u16 = nblk * 8;
    for (int idx = int(tid); idx < total_u16; idx += 128) {
        int bi = idx >> 3;
        int sub = idx & 7;
        const device ushort* bp16 = reinterpret_cast<const device ushort*>(wrow + ulong(bi) * 18ul);
        ushort d_bits = bp16[0];
        uint w16 = uint(bp16[1 + sub]);
        uint nw = ~w16;
        ulong doff = ulong(bi) * 32ul + ulong(sub) * 4ul;
        ushort4 s0 = ushort4((nw << 15) & 0x8000u, (nw << 14) & 0x8000u, (nw << 13) & 0x8000u, (nw << 12) & 0x8000u);
        ushort4 s1 = ushort4((nw << 11) & 0x8000u, (nw << 10) & 0x8000u, (nw << 9) & 0x8000u, (nw << 8) & 0x8000u);
        ushort4 s2 = ushort4((nw << 7) & 0x8000u, (nw << 6) & 0x8000u, (nw << 5) & 0x8000u, (nw << 4) & 0x8000u);
        ushort4 s3 = ushort4((nw << 3) & 0x8000u, (nw << 2) & 0x8000u, (nw << 1) & 0x8000u, nw & 0x8000u);
        ushort4 dv = ushort4(d_bits);
        drow[doff + 0] = as_type<half4>(dv ^ s0);
        drow[doff + 1] = as_type<half4>(dv ^ s1);
        drow[doff + 2] = as_type<half4>(dv ^ s2);
        drow[doff + 3] = as_type<half4>(dv ^ s3);
    }
}

kernel void mtl_rad_llm_q2_0_dequant_f16(
    const device uchar* W [[buffer(0)]],
    device half* dst [[buffer(1)]],
    constant RadLlmLowBitParams& p [[buffer(2)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]])
{
    int row = int(tgid);
    if (row >= p.n) return;
    int nblk = p.k >> 6;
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

inline float mtl_q2_sub_dot(const device ushort* bp, int sub, float4 x0, float4 x1, float4 x2, float4 x3, float xsum) {
    float d = float(as_type<half>(bp[0]));
    uint w0 = uint(bp[1 + sub * 2]);
    uint w1 = uint(bp[2 + sub * 2]);
    float4 q0 = float4(w0 & 3u, (w0 >> 2) & 3u, (w0 >> 4) & 3u, (w0 >> 6) & 3u);
    float4 q1 = float4((w0 >> 8) & 3u, (w0 >> 10) & 3u, (w0 >> 12) & 3u, (w0 >> 14) & 3u);
    float4 q2 = float4(w1 & 3u, (w1 >> 2) & 3u, (w1 >> 4) & 3u, (w1 >> 6) & 3u);
    float4 q3 = float4((w1 >> 8) & 3u, (w1 >> 10) & 3u, (w1 >> 12) & 3u, (w1 >> 14) & 3u);
    return ((dot(x0, q0) + dot(x1, q1)) + (dot(x2, q2) + dot(x3, q3)) - xsum) * d;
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
    int sub = int(lane & 3u);
    int bi0 = int(lane >> 2u);
    float acc = 0.0f;
    for (int bi = bi0; bi < nblk; bi += 8) {
        const device ushort* bp = reinterpret_cast<const device ushort*>(wrow + ulong(bi) * 18ul);
        const device float4* xb = x4 + ulong(bi) * 16ul + ulong(sub) * 4ul;
        float4 x0 = xb[0], x1 = xb[1], x2 = xb[2], x3 = xb[3];
        float4 xs = (x0 + x1) + (x2 + x3);
        float xsum = (xs.x + xs.y) + (xs.z + xs.w);
        acc += mtl_q2_sub_dot(bp, sub, x0, x1, x2, x3, xsum);
    }
    acc = simd_sum(acc);
    if (lane == 0u) Y[ulong(bt) * ulong(p.n) + ulong(row)] = acc;
}

kernel void mtl_rad_llm_gu_act_q2_0_b1(
    const device uchar* Wg [[buffer(0)]],
    const device uchar* Wu [[buffer(1)]],
    const device float* X [[buffer(2)]],
    device float* out [[buffer(3)]],
    constant RadLlmQ2GuParams& p [[buffer(4)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    int row = int(tgid) * 4 + int(sg);
    if (row >= p.n_ff) return;
    int nblk = p.k_dim >> 6;
    ulong rbytes = ulong(nblk) * 18ul;
    const device uchar* wgr = Wg + ulong(row) * rbytes;
    const device uchar* wur = Wu + ulong(row) * rbytes;
    const device float4* x4 = reinterpret_cast<const device float4*>(X);
    int sub = int(lane & 3u);
    int bi0 = int(lane >> 2u);
    float ag = 0.0f;
    float au = 0.0f;
    for (int bi = bi0; bi < nblk; bi += 8) {
        const device float4* xb = x4 + ulong(bi) * 16ul + ulong(sub) * 4ul;
        float4 x0 = xb[0], x1 = xb[1], x2 = xb[2], x3 = xb[3];
        float4 xs = (x0 + x1) + (x2 + x3);
        float xsum = (xs.x + xs.y) + (xs.z + xs.w);
        const device ushort* bg = reinterpret_cast<const device ushort*>(wgr + ulong(bi) * 18ul);
        const device ushort* bu = reinterpret_cast<const device ushort*>(wur + ulong(bi) * 18ul);
        ag += mtl_q2_sub_dot(bg, sub, x0, x1, x2, x3, xsum);
        au += mtl_q2_sub_dot(bu, sub, x0, x1, x2, x3, xsum);
    }
    ag = simd_sum(ag);
    au = simd_sum(au);
    if (lane == 0u) {
        float act = (p.act_kind == 1)
            ? (0.5f * ag * (1.0f + tanh(0.7978845608f * (ag + 0.044715f * ag * ag * ag))))
            : (ag / (1.0f + exp(-ag)));
        out[row] = act * au;
    }
}

kernel void mtl_rad_llm_qkv_q2_0_b1(
    const device uchar* Wq [[buffer(0)]],
    const device uchar* Wk [[buffer(1)]],
    const device uchar* Wv [[buffer(2)]],
    const device float* X [[buffer(3)]],
    device float* Q_out [[buffer(4)]],
    device float* K_out [[buffer(5)]],
    device float* V_out [[buffer(6)]],
    constant RadLlmQ2QkvParams& p [[buffer(7)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    int nt_q = (p.n_q + 3) >> 2;
    int nt_kv = (p.n_kv + 3) >> 2;
    int gid = int(tgid);
    const device uchar* W;
    device float* Y;
    int n_out;
    int tile;
    if (gid < nt_q) {
        W = Wq; Y = Q_out; n_out = p.n_q; tile = gid;
    } else if (gid < nt_q + nt_kv) {
        W = Wk; Y = K_out; n_out = p.n_kv; tile = gid - nt_q;
    } else {
        W = Wv; Y = V_out; n_out = p.n_kv; tile = gid - nt_q - nt_kv;
    }
    int row = tile * 4 + int(sg);
    if (row >= n_out) return;
    int nblk = p.k_dim >> 6;
    const device uchar* wrow = W + ulong(row) * ulong(nblk) * 18ul;
    const device float4* x4 = reinterpret_cast<const device float4*>(X);
    int sub = int(lane & 3u);
    int bi0 = int(lane >> 2u);
    float acc = 0.0f;
    for (int bi = bi0; bi < nblk; bi += 8) {
        const device ushort* bp = reinterpret_cast<const device ushort*>(wrow + ulong(bi) * 18ul);
        const device float4* xb = x4 + ulong(bi) * 16ul + ulong(sub) * 4ul;
        float4 x0 = xb[0], x1 = xb[1], x2 = xb[2], x3 = xb[3];
        float4 xs = (x0 + x1) + (x2 + x3);
        float xsum = (xs.x + xs.y) + (xs.z + xs.w);
        acc += mtl_q2_sub_dot(bp, sub, x0, x1, x2, x3, xsum);
    }
    acc = simd_sum(acc);
    if (lane == 0u) Y[row] = acc;
}
