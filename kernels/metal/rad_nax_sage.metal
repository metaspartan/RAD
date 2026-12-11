struct RadFluxCrossSage2Params {
    int q_len;
    int kv_len;
    int q_pad;
    int kv_pad;
    int n_head;
    int dh;
    int is_causal;
};

struct RadFluxMatSage2Params {
    int seq_len;
    int seq_pad;
    int n_head;
    int dh;
};

kernel void mtl_nax_flux_mat_to_sage2(
    device const float* src [[buffer(0)]],
    device int8_t* dst_i8 [[buffer(1)]],
    device float* dst_s [[buffer(2)]],
    constant RadFluxMatSage2Params& p [[buffer(3)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]])
{
    int tok = int(tgid.x);
    int h = int(tgid.y);
    if (tok >= p.seq_pad || h >= p.n_head) return;
    ulong ho = (ulong(h) * ulong(p.seq_pad) + ulong(tok)) * 128ul + ulong(lane) * 4ul;
    if (tok >= p.seq_len) {
        *reinterpret_cast<device char4*>(dst_i8 + ho) = char4(0);
        if (lane == 0u) dst_s[ulong(h) * ulong(p.seq_pad) + ulong(tok)] = 0.0f;
        return;
    }
    int stride_tok = p.n_head * p.dh;
    float4 fv = float4(0.0f);
    if (int(lane) * 4 < p.dh) {
        ulong src_off = ulong(tok) * ulong(stride_tok) + ulong(h * p.dh) + ulong(lane) * 4ul;
        fv = *reinterpret_cast<device const float4*>(src + src_off);
    }
    float4 av = abs(fv);
    float mx = simd_max(fmax(fmax(av.x, av.y), fmax(av.z, av.w)));
    float inv = (mx > 1e-8f) ? (127.0f / mx) : 0.0f;
    *reinterpret_cast<device char4*>(dst_i8 + ho) = char4(clamp(rint(fv * inv), -127.0f, 127.0f));
    if (lane == 0u) dst_s[ulong(h) * ulong(p.seq_pad) + ulong(tok)] = mx * (1.0f / 127.0f);
}

kernel void mtl_nax_flux_cross_attn_sage2_32x128(
    device int8_t* q_i8 [[buffer(0)]],
    device int8_t* k_i8 [[buffer(1)]],
    device int8_t* v_i8 [[buffer(2)]],
    const device float* sq [[buffer(3)]],
    const device float* sk [[buffer(4)]],
    const device float* sv [[buffer(5)]],
    device float* out [[buffer(6)]],
    constant RadFluxCrossSage2Params& p [[buffer(7)]],
    uint2 gid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    int h = int(gid.x);
    int q0 = int(gid.y) * 32;
    if (h >= p.n_head || q0 >= p.q_len) return;
    constexpr float LOG2E = 1.44269504f;
    float scale = rsqrt(float(p.dh)) * LOG2E;
    int stride_tok = p.n_head * p.dh;

    ulong qh_off = ulong(h) * ulong(p.q_pad) * 128ul;
    ulong kvh_off = ulong(h) * ulong(p.kv_pad) * 128ul;
    ulong sq_off = ulong(h) * ulong(p.q_pad);
    ulong sk_off = ulong(h) * ulong(p.kv_pad);

    threadgroup int32_t sm_si[32 * 128];
    threadgroup int8_t sm_pi8[32 * 128];
    threadgroup float sm_m[32];
    threadgroup float sm_l[32];
    threadgroup float sm_eo[32];
    threadgroup float sm_et[32];
    threadgroup float sm_sq[32];
    threadgroup float sm_sk[128];
    threadgroup float sm_sv[128];

    if (tid < 32u) {
        sm_m[tid] = -1e30f;
        sm_l[tid] = 0.0f;
        sm_eo[tid] = 1.0f;
        sm_et[tid] = 1.0f;
        int gt = q0 + int(tid);
        sm_sq[tid] = (gt < p.q_len) ? (sq[sq_off + ulong(gt)] * scale) : 0.0f;
    }
    sm_sv[tid] = sv[ulong(h) * 128ul + ulong(tid)];
    threadgroup_barrier(mem_flags::mem_threadgroup);

    tensor<device int8_t, dextents<int, 2>, tensor_inline> tQ(q_i8 + qh_off, dextents<int, 2>(128, p.q_pad));
    tensor<device int8_t, dextents<int, 2>, tensor_inline> tK(k_i8 + kvh_off, dextents<int, 2>(128, p.kv_pad));
    tensor<device int8_t, dextents<int, 2>, tensor_inline> tV(v_i8 + kvh_off, dextents<int, 2>(128, p.kv_pad));
    tensor<threadgroup int32_t, dextents<int, 2>, tensor_inline> tS(sm_si, dextents<int, 2>(128, 32));
    tensor<threadgroup int8_t, dextents<int, 2>, tensor_inline> tP(sm_pi8, dextents<int, 2>(128, 32));

    constexpr auto desc_qk = matmul2d_descriptor(32, 128, 128, false, true, false, matmul2d_descriptor::mode::multiply);
    matmul2d<desc_qk, execution_simdgroups<4>> op_qk;
    constexpr auto desc_pv = matmul2d_descriptor(32, 128, 128, false, false, false, matmul2d_descriptor::mode::multiply);
    matmul2d<desc_pv, execution_simdgroups<4>> op_pv;

    auto acc_tile = op_pv.template get_destination_cooperative_tensor<nax_unqual_t<decltype(tP)>, nax_unqual_t<decltype(tV)>, int32_t>();
    float acc_o[32];
    uchar row_of_e[32];
    ushort cap = acc_tile.get_capacity();
    for (ushort e = 0; e < 32; ++e) {
        acc_o[e] = 0.0f;
        row_of_e[e] = (e < cap && acc_tile.is_valid_element(e)) ? uchar(acc_tile.get_multidimensional_index(e)[1]) : uchar(0);
    }

    auto sQ = tQ.slice(0, q0);
    int rbase = int(sg) * 8;
    int c0 = int(lane);
    int c1 = c0 + 32;
    int c2 = c0 + 64;
    int c3 = c0 + 96;
    int kv_end = (p.is_causal != 0) ? min(p.kv_len, q0 + 32) : p.kv_len;
    for (int k0 = 0; k0 < kv_end; k0 += 128) {
        int klim = min(128, kv_end - k0);
        auto acc_s = op_qk.template get_destination_cooperative_tensor<nax_unqual_t<decltype(tQ)>, nax_unqual_t<decltype(tK)>, int32_t>();
        auto sK = tK.slice(0, k0);
        op_qk.run(sQ, sK, acc_s);
        acc_s.store(tS);
        sm_sk[tid] = (int(tid) < klim) ? sk[sk_off + ulong(k0 + int(tid))] : 0.0f;
        threadgroup_barrier(mem_flags::mem_threadgroup);

        float k0s = sm_sk[c0], k1s = sm_sk[c1], k2s = sm_sk[c2], k3s = sm_sk[c3];
        bool full_unmasked = (klim == 128) && (p.is_causal == 0 || (k0 + 128 <= q0));
        if (full_unmasked) {
            for (int r = 0; r < 8; ++r) {
                int row = rbase + r;
                float qs = sm_sq[row];
                int ro = row * 128;
                float sc0 = float(sm_si[ro + c0]) * qs * k0s;
                float sc1 = float(sm_si[ro + c1]) * qs * k1s;
                float sc2 = float(sm_si[ro + c2]) * qs * k2s;
                float sc3 = float(sm_si[ro + c3]) * qs * k3s;
                float mt = simd_max(fmax(fmax(sc0, sc1), fmax(sc2, sc3)));
                float m_old = sm_m[row];
                float m_new = fmax(m_old, mt);
                float eo = (m_old > -1e29f) ? ((m_new > m_old) ? exp2(m_old - m_new) : 1.0f) : 0.0f;
                float et = (mt > -1e29f && m_new > -1e29f) ? exp2(mt - m_new) : 0.0f;
                float p0v = (mt > -1e29f) ? exp2(sc0 - mt) : 0.0f;
                float p1v = (mt > -1e29f) ? exp2(sc1 - mt) : 0.0f;
                float p2v = (mt > -1e29f) ? exp2(sc2 - mt) : 0.0f;
                float p3v = (mt > -1e29f) ? exp2(sc3 - mt) : 0.0f;
                int8_t q0v = int8_t(clamp(fma(p0v, 127.0f, 0.5f), 0.0f, 127.0f));
                int8_t q1v = int8_t(clamp(fma(p1v, 127.0f, 0.5f), 0.0f, 127.0f));
                int8_t q2v = int8_t(clamp(fma(p2v, 127.0f, 0.5f), 0.0f, 127.0f));
                int8_t q3v = int8_t(clamp(fma(p3v, 127.0f, 0.5f), 0.0f, 127.0f));
                sm_pi8[ro + c0] = q0v;
                sm_pi8[ro + c1] = q1v;
                sm_pi8[ro + c2] = q2v;
                sm_pi8[ro + c3] = q3v;
                int lsum_i = simd_sum((int(q0v) + int(q1v)) + (int(q2v) + int(q3v)));
                if (lane == 0u) {
                    sm_eo[row] = eo;
                    sm_et[row] = et;
                    sm_m[row] = m_new;
                    sm_l[row] = sm_l[row] * eo + float(lsum_i) * et;
                }
            }
        } else {
            for (int r = 0; r < 8; ++r) {
                int row = rbase + r;
                int row_lim = (p.is_causal != 0) ? min(klim, q0 + row + 1 - k0) : klim;
                float qs = sm_sq[row];
                int ro = row * 128;
                float sc0 = (c0 < row_lim) ? (float(sm_si[ro + c0]) * qs * k0s) : -1e30f;
                float sc1 = (c1 < row_lim) ? (float(sm_si[ro + c1]) * qs * k1s) : -1e30f;
                float sc2 = (c2 < row_lim) ? (float(sm_si[ro + c2]) * qs * k2s) : -1e30f;
                float sc3 = (c3 < row_lim) ? (float(sm_si[ro + c3]) * qs * k3s) : -1e30f;
                float mt = simd_max(fmax(fmax(sc0, sc1), fmax(sc2, sc3)));
                float m_old = sm_m[row];
                float m_new = fmax(m_old, mt);
                float eo = (m_old > -1e29f) ? ((m_new > m_old) ? exp2(m_old - m_new) : 1.0f) : 0.0f;
                float et = (mt > -1e29f && m_new > -1e29f) ? exp2(mt - m_new) : 0.0f;
                float p0v = (c0 < row_lim && mt > -1e29f) ? exp2(sc0 - mt) : 0.0f;
                float p1v = (c1 < row_lim && mt > -1e29f) ? exp2(sc1 - mt) : 0.0f;
                float p2v = (c2 < row_lim && mt > -1e29f) ? exp2(sc2 - mt) : 0.0f;
                float p3v = (c3 < row_lim && mt > -1e29f) ? exp2(sc3 - mt) : 0.0f;
                int8_t q0v = int8_t(clamp(fma(p0v, 127.0f, 0.5f), 0.0f, 127.0f));
                int8_t q1v = int8_t(clamp(fma(p1v, 127.0f, 0.5f), 0.0f, 127.0f));
                int8_t q2v = int8_t(clamp(fma(p2v, 127.0f, 0.5f), 0.0f, 127.0f));
                int8_t q3v = int8_t(clamp(fma(p3v, 127.0f, 0.5f), 0.0f, 127.0f));
                sm_pi8[ro + c0] = q0v;
                sm_pi8[ro + c1] = q1v;
                sm_pi8[ro + c2] = q2v;
                sm_pi8[ro + c3] = q3v;
                int lsum_i = simd_sum((int(q0v) + int(q1v)) + (int(q2v) + int(q3v)));
                if (lane == 0u) {
                    sm_eo[row] = eo;
                    sm_et[row] = et;
                    sm_m[row] = m_new;
                    sm_l[row] = sm_l[row] * eo + float(lsum_i) * et;
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        auto sV = tV.slice(0, k0);
        op_pv.run(tP, sV, acc_tile);
        if (k0 == 0) {
            for (ushort e = 0; e < cap; ++e) {
                if (!acc_tile.is_valid_element(e)) continue;
                acc_o[e] = float(acc_tile[e]) * sm_et[row_of_e[e]];
            }
        } else {
            for (ushort e = 0; e < cap; ++e) {
                if (!acc_tile.is_valid_element(e)) continue;
                uchar r = row_of_e[e];
                acc_o[e] = fma(acc_o[e], sm_eo[r], float(acc_tile[e]) * sm_et[r]);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    for (ushort e = 0; e < acc_tile.get_capacity(); ++e) {
        if (!acc_tile.is_valid_element(e)) continue;
        auto idx = acc_tile.get_multidimensional_index(e);
        int d = int(idx[0]);
        int r = int(idx[1]);
        int gt = q0 + r;
        if (gt < p.q_len && d < p.dh) {
            float inv_l = sm_l[r] > 0.0f ? (1.0f / sm_l[r]) : 0.0f;
            out[ulong(gt) * ulong(stride_tok) + ulong(h * p.dh + d)] = acc_o[e] * sm_sv[d] * inv_l;
        }
    }
}

struct NaxRmsToI8Params {
    int n;
    int b;
    float eps;
    float offset;
};

kernel void mtl_nax_rmsnorm_to_i8(
    device const float* x [[buffer(0)]],
    device const float* w [[buffer(1)]],
    device int8_t* dst_i8 [[buffer(2)]],
    device float* dst_s [[buffer(3)]],
    constant NaxRmsToI8Params& p [[buffer(4)]],
    uint row [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    if (int(row) >= p.b) return;
    int n4 = p.n >> 2;
    const device float4* xr = reinterpret_cast<const device float4*>(x + ulong(row) * ulong(p.n));
    const device float4* wr = reinterpret_cast<const device float4*>(w);
    device char4* dr = reinterpret_cast<device char4*>(dst_i8 + ulong(row) * ulong(p.n));
    threadgroup float sm[8];
    float ss = 0.0f;
    for (int i = int(tid); i < n4; i += 256) {
        float4 v = xr[i];
        ss += dot(v, v);
    }
    ss = simd_sum(ss);
    if (lane == 0u) sm[sg] = ss;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u) {
        float t = (lane < 8u) ? sm[lane] : 0.0f;
        t = simd_sum(t);
        if (lane == 0u) sm[0] = rsqrt(t / float(p.n) + p.eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float inv_r = sm[0];
    float am = 0.0f;
    for (int i = int(tid); i < n4; i += 256) {
        float4 v = xr[i] * inv_r * (wr[i] + p.offset);
        float4 a = abs(v);
        am = fmax(am, fmax(fmax(a.x, a.y), fmax(a.z, a.w)));
    }
    am = simd_max(am);
    if (lane == 0u) sm[sg] = am;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u) {
        float t = (lane < 8u) ? sm[lane] : 0.0f;
        t = simd_max(t);
        if (lane == 0u) sm[0] = t;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float mx = sm[0];
    float inv_s = (mx > 1e-8f) ? (127.0f / mx) : 0.0f;
    if (tid == 0u) dst_s[row] = mx * (1.0f / 127.0f);
    for (int i = int(tid); i < n4; i += 256) {
        float4 v = xr[i] * inv_r * (wr[i] + p.offset);
        dr[i] = char4(clamp(rint(v * inv_s), -127.0f, 127.0f));
    }
}

struct RadLlmBiasF16Params { int n; int B; };

kernel void mtl_rad_llm_add_bias_f16(
    device half* y [[buffer(0)]],
    device const float* bias [[buffer(1)]],
    constant RadLlmBiasF16Params& p [[buffer(2)]],
    uint2 gid [[thread_position_in_grid]])
{
    int col = int(gid.x);
    int row = int(gid.y);
    if (col >= p.n || row >= p.B) return;
    ulong idx = ulong(row) * ulong(p.n) + ulong(col);
    y[idx] = half(float(y[idx]) + bias[col]);
}

struct Q8DirectI8Params { int n; int k; int B; float scale; };

kernel void mtl_nax_q8_0_direct_dequant_i8(
    const device uchar* W [[buffer(0)]],
    device int8_t* dst [[buffer(1)]],
    device float* sw [[buffer(2)]],
    constant Q8DirectI8Params& p [[buffer(3)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    ushort lane [[thread_index_in_simdgroup]],
    ushort sg [[simdgroup_index_in_threadgroup]])
{
    int row = int(tgid);
    if (row >= p.n) return;
    int nblk = p.k >> 5;
    const device uchar* rsrc = W + ulong(row) * ulong(nblk) * 34ul;
    float mx = 0.0f;
    for (int b = int(tid); b < nblk; b += 128) {
        const device uchar* bp = rsrc + ulong(b) * 34ul;
        ushort dh_bits = ushort(bp[0]) | (ushort(bp[1]) << 8);
        mx = fmax(mx, fabs(float(as_type<half>(dh_bits))));
    }
    mx = simd_max(mx);
    threadgroup float sm[4];
    if (lane == 0u) sm[sg] = mx;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
        float gm = fmax(fmax(sm[0], sm[1]), fmax(sm[2], sm[3]));
        sm[0] = gm;
        sw[row] = gm;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float gm = sm[0];
    float inv = (gm > 1e-10f) ? (1.0f / gm) : 0.0f;
    device int8_t* rdst = dst + ulong(row) * ulong(p.k);
    for (int b = int(sg); b < nblk; b += 4) {
        const device uchar* bp = rsrc + ulong(b) * 34ul;
        ushort dh_bits = ushort(bp[0]) | (ushort(bp[1]) << 8);
        float sc = float(as_type<half>(dh_bits)) * inv;
        int8_t qv = as_type<int8_t>(bp[2 + int(lane)]);
        rdst[b * 32 + int(lane)] = int8_t(clamp(rint(float(qv) * sc), -127.0f, 127.0f));
    }
}

struct RadFluxQkvPackedRopeParams { int seq_len; int seq_pad; int n_head; int dh; float eps; };
struct RadFluxQkvPackedVParams { int seq_len; int seq_pad; int n_head; int dh; int n_chunks; };

kernel void mtl_rad_flux_qkv_f16_qk_norm_rope_to_sage2(
    device const half* qkv [[buffer(0)]],
    device const float* norm_q [[buffer(1)]],
    device const float* norm_k [[buffer(2)]],
    device const float* cos_tbl [[buffer(3)]],
    device const float* sin_tbl [[buffer(4)]],
    device int8_t* q_i8 [[buffer(5)]],
    device int8_t* k_i8 [[buffer(6)]],
    device float* sq [[buffer(7)]],
    device float* sk [[buffer(8)]],
    constant RadFluxQkvPackedRopeParams& p [[buffer(9)]],
    uint2 gid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]])
{
    int h = int(gid.x);
    int t = int(gid.y);
    if (h >= p.n_head || t >= p.seq_pad) return;
    ulong ho = (ulong(h) * ulong(p.seq_pad) + ulong(t)) * 128ul + ulong(tid) * 4ul;
    ulong so = ulong(h) * ulong(p.seq_pad) + ulong(t);
    if (t >= p.seq_len) {
        *reinterpret_cast<device char4*>(q_i8 + ho) = char4(0);
        *reinterpret_cast<device char4*>(k_i8 + ho) = char4(0);
        if (tid == 0u) { sq[so] = 0.0f; sk[so] = 0.0f; }
        return;
    }
    uint dh4 = uint(p.dh >> 2);
    bool active = (tid < dh4);
    float4 qr = float4(0.0f), kr = float4(0.0f);
    float q_sq = 0.0f, k_sq = 0.0f;
    float4 cv = float4(1.0f), sv = float4(0.0f), nq = float4(0.0f), nk = float4(0.0f), qv = float4(0.0f), kv = float4(0.0f);
    if (active) {
        ulong q_dim4 = ulong(p.n_head) * ulong(dh4);
        ulong row4 = ulong(t) * (q_dim4 * 3ul);
        ulong h4 = ulong(h) * ulong(dh4) + ulong(tid);
        ulong cs_off = ulong(t) * ulong(dh4) + ulong(tid);
        cv = reinterpret_cast<device const float4*>(cos_tbl)[cs_off];
        sv = reinterpret_cast<device const float4*>(sin_tbl)[cs_off];
        nq = reinterpret_cast<device const float4*>(norm_q)[tid];
        nk = reinterpret_cast<device const float4*>(norm_k)[tid];
        qv = float4(reinterpret_cast<device const half4*>(qkv)[row4 + h4]);
        kv = float4(reinterpret_cast<device const half4*>(qkv)[row4 + q_dim4 + h4]);
        q_sq = dot(qv, qv);
        k_sq = dot(kv, kv);
    }
    float inv_q = rsqrt(simd_sum(q_sq) / float(p.dh) + p.eps);
    float inv_k = rsqrt(simd_sum(k_sq) / float(p.dh) + p.eps);
    if (active) {
        qv = qv * inv_q * nq;
        qr = float4(qv.x * cv.x - qv.y * sv.x, qv.x * sv.x + qv.y * cv.x, qv.z * cv.z - qv.w * sv.z, qv.z * sv.z + qv.w * cv.z);
        kv = kv * inv_k * nk;
        kr = float4(kv.x * cv.x - kv.y * sv.x, kv.x * sv.x + kv.y * cv.x, kv.z * cv.z - kv.w * sv.z, kv.z * sv.z + kv.w * cv.z);
    }
    float4 aq = fabs(qr);
    float mq = simd_max(fmax(fmax(aq.x, aq.y), fmax(aq.z, aq.w)));
    float iq = (mq > 1e-8f) ? (127.0f / mq) : 0.0f;
    *reinterpret_cast<device char4*>(q_i8 + ho) = active ? char4(clamp(rint(qr * iq), -127.0f, 127.0f)) : char4(0);
    if (tid == 0u) sq[so] = mq * (1.0f / 127.0f);

    float4 ak = fabs(kr);
    float mk = simd_max(fmax(fmax(ak.x, ak.y), fmax(ak.z, ak.w)));
    float ik = (mk > 1e-8f) ? (127.0f / mk) : 0.0f;
    *reinterpret_cast<device char4*>(k_i8 + ho) = active ? char4(clamp(rint(kr * ik), -127.0f, 127.0f)) : char4(0);
    if (tid == 0u) sk[so] = mk * (1.0f / 127.0f);
}

kernel void mtl_rad_flux_qkv_f32_qk_norm_rope_to_sage2(
    device const float* qkv [[buffer(0)]],
    device const float* norm_q [[buffer(1)]],
    device const float* norm_k [[buffer(2)]],
    device const float* cos_tbl [[buffer(3)]],
    device const float* sin_tbl [[buffer(4)]],
    device int8_t* q_i8 [[buffer(5)]],
    device int8_t* k_i8 [[buffer(6)]],
    device float* sq [[buffer(7)]],
    device float* sk [[buffer(8)]],
    constant RadFluxQkvPackedRopeParams& p [[buffer(9)]],
    uint2 gid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]])
{
    int h = int(gid.x);
    int t = int(gid.y);
    if (h >= p.n_head || t >= p.seq_pad) return;
    ulong ho = (ulong(h) * ulong(p.seq_pad) + ulong(t)) * 128ul + ulong(tid) * 4ul;
    ulong so = ulong(h) * ulong(p.seq_pad) + ulong(t);
    if (t >= p.seq_len) {
        *reinterpret_cast<device char4*>(q_i8 + ho) = char4(0);
        *reinterpret_cast<device char4*>(k_i8 + ho) = char4(0);
        if (tid == 0u) { sq[so] = 0.0f; sk[so] = 0.0f; }
        return;
    }
    uint dh4 = uint(p.dh >> 2);
    bool active = (tid < dh4);
    float4 qr = float4(0.0f), kr = float4(0.0f);
    float q_sq = 0.0f, k_sq = 0.0f;
    float4 cv = float4(1.0f), sv = float4(0.0f), nq = float4(0.0f), nk = float4(0.0f), qv = float4(0.0f), kv = float4(0.0f);
    if (active) {
        ulong q_dim4 = ulong(p.n_head) * ulong(dh4);
        ulong row4 = ulong(t) * (q_dim4 * 3ul);
        ulong h4 = ulong(h) * ulong(dh4) + ulong(tid);
        ulong cs_off = ulong(t) * ulong(dh4) + ulong(tid);
        cv = reinterpret_cast<device const float4*>(cos_tbl)[cs_off];
        sv = reinterpret_cast<device const float4*>(sin_tbl)[cs_off];
        nq = reinterpret_cast<device const float4*>(norm_q)[tid];
        nk = reinterpret_cast<device const float4*>(norm_k)[tid];
        qv = reinterpret_cast<device const float4*>(qkv)[row4 + h4];
        kv = reinterpret_cast<device const float4*>(qkv)[row4 + q_dim4 + h4];
        q_sq = dot(qv, qv);
        k_sq = dot(kv, kv);
    }
    float inv_q = rsqrt(simd_sum(q_sq) / float(p.dh) + p.eps);
    float inv_k = rsqrt(simd_sum(k_sq) / float(p.dh) + p.eps);
    if (active) {
        qv = qv * inv_q * nq;
        qr = float4(qv.x * cv.x - qv.y * sv.x, qv.x * sv.x + qv.y * cv.x, qv.z * cv.z - qv.w * sv.z, qv.z * sv.z + qv.w * cv.z);
        kv = kv * inv_k * nk;
        kr = float4(kv.x * cv.x - kv.y * sv.x, kv.x * sv.x + kv.y * cv.x, kv.z * cv.z - kv.w * sv.z, kv.z * sv.z + kv.w * cv.z);
    }
    float4 aq = fabs(qr);
    float mq = simd_max(fmax(fmax(aq.x, aq.y), fmax(aq.z, aq.w)));
    float iq = (mq > 1e-8f) ? (127.0f / mq) : 0.0f;
    *reinterpret_cast<device char4*>(q_i8 + ho) = active ? char4(clamp(rint(qr * iq), -127.0f, 127.0f)) : char4(0);
    if (tid == 0u) sq[so] = mq * (1.0f / 127.0f);

    float4 ak = fabs(kr);
    float mk = simd_max(fmax(fmax(ak.x, ak.y), fmax(ak.z, ak.w)));
    float ik = (mk > 1e-8f) ? (127.0f / mk) : 0.0f;
    *reinterpret_cast<device char4*>(k_i8 + ho) = active ? char4(clamp(rint(kr * ik), -127.0f, 127.0f)) : char4(0);
    if (tid == 0u) sk[so] = mk * (1.0f / 127.0f);
}

kernel void mtl_rad_flux_qkv_f16_v_col_scale_p1(
    device const half* qkv [[buffer(0)]],
    device float* part [[buffer(1)]],
    constant RadFluxQkvPackedVParams& p [[buffer(2)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]])
{
    int h = int(tgid.x);
    int ch = int(tgid.y);
    if (h >= p.n_head || ch >= p.n_chunks) return;
    int d4 = int(tid & 31u);
    int grp = int(tid >> 5);
    int d4_lim = p.dh >> 2;
    ulong q_dim4 = ulong(p.n_head) * ulong(d4_lim);
    ulong stride_tok = q_dim4 * 3ul;
    ulong v_base = q_dim4 * 2ul + ulong(h) * ulong(d4_lim) + ulong(d4);
    int t_per = (p.seq_len + p.n_chunks - 1) / p.n_chunks;
    int t0 = ch * t_per;
    int t1 = min(p.seq_len, t0 + t_per);
    const device half4* v4 = reinterpret_cast<const device half4*>(qkv);
    float4 mx = float4(0.0f);
    if (d4 < d4_lim) {
        for (int t = t0 + grp; t < t1; t += 8) {
            mx = fmax(mx, fabs(float4(v4[ulong(t) * stride_tok + v_base])));
        }
    }
    threadgroup float4 sm[8][32];
    sm[grp][d4] = mx;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid < 32u) {
        float4 gm = fmax(fmax(fmax(sm[0][tid], sm[1][tid]), fmax(sm[2][tid], sm[3][tid])),
                         fmax(fmax(sm[4][tid], sm[5][tid]), fmax(sm[6][tid], sm[7][tid])));
        reinterpret_cast<device float4*>(part)[(ulong(h) * ulong(p.n_chunks) + ulong(ch)) * 32ul + ulong(tid)] = gm;
    }
}

kernel void mtl_rad_flux_qkv_f32_v_col_scale_p1(
    device const float* qkv [[buffer(0)]],
    device float* part [[buffer(1)]],
    constant RadFluxQkvPackedVParams& p [[buffer(2)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]])
{
    int h = int(tgid.x);
    int ch = int(tgid.y);
    if (h >= p.n_head || ch >= p.n_chunks) return;
    int d4 = int(tid & 31u);
    int grp = int(tid >> 5);
    int d4_lim = p.dh >> 2;
    ulong q_dim4 = ulong(p.n_head) * ulong(d4_lim);
    ulong stride_tok = q_dim4 * 3ul;
    ulong v_base = q_dim4 * 2ul + ulong(h) * ulong(d4_lim) + ulong(d4);
    int t_per = (p.seq_len + p.n_chunks - 1) / p.n_chunks;
    int t0 = ch * t_per;
    int t1 = min(p.seq_len, t0 + t_per);
    const device float4* v4 = reinterpret_cast<const device float4*>(qkv);
    float4 mx = float4(0.0f);
    if (d4 < d4_lim) {
        for (int t = t0 + grp; t < t1; t += 8) {
            mx = fmax(mx, fabs(v4[ulong(t) * stride_tok + v_base]));
        }
    }
    threadgroup float4 sm[8][32];
    sm[grp][d4] = mx;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid < 32u) {
        float4 gm = fmax(fmax(fmax(sm[0][tid], sm[1][tid]), fmax(sm[2][tid], sm[3][tid])),
                         fmax(fmax(sm[4][tid], sm[5][tid]), fmax(sm[6][tid], sm[7][tid])));
        reinterpret_cast<device float4*>(part)[(ulong(h) * ulong(p.n_chunks) + ulong(ch)) * 32ul + ulong(tid)] = gm;
    }
}

kernel void mtl_rad_flux_qkv_f16_v_to_sage2(
    device const half* qkv [[buffer(0)]],
    device int8_t* v_i8 [[buffer(1)]],
    device const float* inv_sv [[buffer(2)]],
    constant RadFluxQkvPackedVParams& p [[buffer(3)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]])
{
    int tok = int(tgid.x);
    int h = int(tgid.y);
    if (tok >= p.seq_pad || h >= p.n_head) return;
    ulong ho = (ulong(h) * ulong(p.seq_pad) + ulong(tok)) * 128ul + ulong(lane) * 4ul;
    int d4_lim = p.dh >> 2;
    if (tok >= p.seq_len || int(lane) >= d4_lim) {
        *reinterpret_cast<device char4*>(v_i8 + ho) = char4(0);
        return;
    }
    ulong q_dim4 = ulong(p.n_head) * ulong(d4_lim);
    ulong src4 = ulong(tok) * (q_dim4 * 3ul) + q_dim4 * 2ul + ulong(h) * ulong(d4_lim) + ulong(lane);
    float4 fv = float4(reinterpret_cast<device const half4*>(qkv)[src4]);
    float4 iv = reinterpret_cast<device const float4*>(inv_sv)[ulong(h) * 32ul + ulong(lane)];
    *reinterpret_cast<device char4*>(v_i8 + ho) = char4(clamp(rint(fv * iv), -127.0f, 127.0f));
}

kernel void mtl_rad_flux_qkv_f32_v_to_sage2(
    device const float* qkv [[buffer(0)]],
    device int8_t* v_i8 [[buffer(1)]],
    device const float* inv_sv [[buffer(2)]],
    constant RadFluxQkvPackedVParams& p [[buffer(3)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]])
{
    int tok = int(tgid.x);
    int h = int(tgid.y);
    if (tok >= p.seq_pad || h >= p.n_head) return;
    ulong ho = (ulong(h) * ulong(p.seq_pad) + ulong(tok)) * 128ul + ulong(lane) * 4ul;
    int d4_lim = p.dh >> 2;
    if (tok >= p.seq_len || int(lane) >= d4_lim) {
        *reinterpret_cast<device char4*>(v_i8 + ho) = char4(0);
        return;
    }
    ulong q_dim4 = ulong(p.n_head) * ulong(d4_lim);
    ulong src4 = ulong(tok) * (q_dim4 * 3ul) + q_dim4 * 2ul + ulong(h) * ulong(d4_lim) + ulong(lane);
    float4 fv = reinterpret_cast<device const float4*>(qkv)[src4];
    float4 iv = reinterpret_cast<device const float4*>(inv_sv)[ulong(h) * 32ul + ulong(lane)];
    *reinterpret_cast<device char4*>(v_i8 + ho) = char4(clamp(rint(fv * iv), -127.0f, 127.0f));
}

kernel void mtl_nax_flux_bidir_attn_d64(
    device const float* q [[buffer(0)]],
    device const float* k [[buffer(1)]],
    device const float* v [[buffer(2)]],
    device float* out [[buffer(3)]],
    constant RadFluxAttnNaxParams& p [[buffer(4)]],
    uint2 gid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    int h = int(gid.x);
    int q0 = int(gid.y) * 32;
    if (h >= p.n_head || q0 >= p.seq_len) return;
    int dh = p.dh;
    float scale = rsqrt(float(dh));
    int stride_tok = p.n_head * dh;

    threadgroup half sm_q[32 * 64];
    threadgroup half sm_k[32 * 64];
    threadgroup half sm_v[32 * 64];
    threadgroup FluxNaxSP sm_sp;
    threadgroup float sm_m[32];
    threadgroup float sm_l[32];
    threadgroup float sm_eo[32];

    for (int idx4 = int(tid); idx4 < 32 * 16; idx4 += 128) {
        int r = idx4 >> 4;
        int d4 = idx4 & 15;
        int gt = q0 + r;
        threadgroup half4* dst = reinterpret_cast<threadgroup half4*>(sm_q + r * 64 + d4 * 4);
        if (gt < p.seq_len && d4 * 4 < dh) {
            float4 fv = *reinterpret_cast<const device float4*>(q + ulong(gt) * ulong(stride_tok) + ulong(h * dh + d4 * 4));
            *dst = half4(clamp(fv, -65500.0f, 65500.0f));
        } else {
            *dst = half4(0.0h);
        }
    }
    if (tid < 32u) {
        sm_m[tid] = -1e30f;
        sm_l[tid] = 0.0f;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    tensor<threadgroup half, dextents<int, 2>, tensor_inline> tQ(sm_q, dextents<int, 2>(64, 32));
    tensor<threadgroup half, dextents<int, 2>, tensor_inline> tK(sm_k, dextents<int, 2>(64, 32));
    tensor<threadgroup half, dextents<int, 2>, tensor_inline> tV(sm_v, dextents<int, 2>(64, 32));
    tensor<threadgroup float, dextents<int, 2>, tensor_inline> tS(sm_sp.s, dextents<int, 2>(32, 32));
    tensor<threadgroup half, dextents<int, 2>, tensor_inline> tP(sm_sp.p, dextents<int, 2>(32, 32));

    constexpr auto desc_qk = matmul2d_descriptor(32, 32, 64, false, true, false, matmul2d_descriptor::mode::multiply);
    matmul2d<desc_qk, execution_simdgroups<4>> op_qk;

    constexpr auto desc_pv = matmul2d_descriptor(32, 64, 32, false, false, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc_pv, execution_simdgroups<4>> op_pv;

    auto acc_o = op_pv.template get_destination_cooperative_tensor<nax_unqual_t<decltype(tP)>, nax_unqual_t<decltype(tV)>, float>();
    for (ushort e = 0; e < acc_o.get_capacity(); ++e) acc_o[e] = 0.0f;

    for (int k0 = 0; k0 < p.seq_len; k0 += 32) {
        int klim = min(32, p.seq_len - k0);
        for (int idx4 = int(tid); idx4 < 32 * 16; idx4 += 128) {
            int r = idx4 >> 4;
            int d4 = idx4 & 15;
            threadgroup half4* dk = reinterpret_cast<threadgroup half4*>(sm_k + r * 64 + d4 * 4);
            threadgroup half4* dv = reinterpret_cast<threadgroup half4*>(sm_v + r * 64 + d4 * 4);
            if (r < klim && d4 * 4 < dh) {
                ulong off = ulong(k0 + r) * ulong(stride_tok) + ulong(h * dh + d4 * 4);
                *dk = half4(clamp(*reinterpret_cast<const device float4*>(k + off), -65500.0f, 65500.0f));
                *dv = half4(clamp(*reinterpret_cast<const device float4*>(v + off), -65500.0f, 65500.0f));
            } else {
                *dk = half4(0.0h);
                *dv = half4(0.0h);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        auto acc_s = op_qk.template get_destination_cooperative_tensor<nax_unqual_t<decltype(tQ)>, nax_unqual_t<decltype(tK)>, float>();
        op_qk.run(tQ, tK, acc_s);
        acc_s.store(tS);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        half p_reg[8];
        int rbase = int(sg) * 8;
        for (int r = 0; r < 8; ++r) {
            int row = rbase + r;
            float sc = (int(lane) < klim) ? (sm_sp.s[row * 32 + int(lane)] * scale) : -1e30f;
            float mt = simd_max(sc);
            float m_old = sm_m[row];
            float m_new = max(m_old, mt);
            float eo = (m_old > -1e29f) ? ((m_new > m_old) ? exp(m_old - m_new) : 1.0f) : 0.0f;
            float pv = (int(lane) < klim && m_new > -1e29f) ? exp(sc - m_new) : 0.0f;
            float lsum = simd_sum(pv);
            p_reg[r] = half(pv);
            if (lane == 0u) {
                sm_eo[row] = eo;
                sm_m[row] = m_new;
                sm_l[row] = sm_l[row] * eo + lsum;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (int r = 0; r < 8; ++r) {
            sm_sp.p[(rbase + r) * 32 + int(lane)] = p_reg[r];
        }
        for (ushort e = 0; e < acc_o.get_capacity(); ++e) {
            if (!acc_o.is_valid_element(e)) continue;
            auto idx = acc_o.get_multidimensional_index(e);
            acc_o[e] = acc_o[e] * sm_eo[int(idx[1])];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        op_pv.run(tP, tV, acc_o);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    for (ushort e = 0; e < acc_o.get_capacity(); ++e) {
        if (!acc_o.is_valid_element(e)) continue;
        auto idx = acc_o.get_multidimensional_index(e);
        int d = int(idx[0]);
        int r = int(idx[1]);
        int gt = q0 + r;
        if (gt < p.seq_len && d < dh) {
            float inv_l = sm_l[r] > 0.0f ? (1.0f / sm_l[r]) : 0.0f;
            out[ulong(gt) * ulong(stride_tok) + ulong(h * dh + d)] = float(acc_o[e]) * inv_l;
        }
    }
}
