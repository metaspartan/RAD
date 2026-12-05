struct Q2uPackParams {
    int n;
    int nblk;
};

struct Q2uGatherParams {
    int n_sub;
    int start_idx;
    int row_u4;
};

struct Q2uScreenParams {
    int n_eff;
    int nblk;
    int n_tiles;
    int b;
};

struct Q2uRescoreParams {
    int n_tiles;
    int nblk;
    int target_m;
    int has_sub_ids;
    int has_conf;
    float softcap;
    float temp;
    int top_k;
    float top_p;
    float min_p;
    ulong seed;
};

inline ulong mtl_q2u_row_bytes(int nblk) {
    return (ulong(nblk) * 10ul + 15ul) & ~15ul;
}

inline int mtl_q2u_level(float w, float sh) {
    int lv = int(floor(w / sh + 2.0f));
    return lv < 0 ? 0 : (lv > 3 ? 3 : lv);
}

inline float mtl_q2u_dot_blk(uint2 qw, float dw, thread const q8_1_blk& xb) {
    uint p0 = qw.x;
    uint p1 = qw.y;
    float s = 0.0f;
    s += dot(float4(as_type<uchar4>(p0 & 0x03030303u)), float4(xb.q[0]));
    s += dot(float4(as_type<uchar4>((p0 >> 2) & 0x03030303u)), float4(xb.q[1]));
    s += dot(float4(as_type<uchar4>((p0 >> 4) & 0x03030303u)), float4(xb.q[2]));
    s += dot(float4(as_type<uchar4>((p0 >> 6) & 0x03030303u)), float4(xb.q[3]));
    s += dot(float4(as_type<uchar4>(p1 & 0x03030303u)), float4(xb.q[4]));
    s += dot(float4(as_type<uchar4>((p1 >> 2) & 0x03030303u)), float4(xb.q[5]));
    s += dot(float4(as_type<uchar4>((p1 >> 4) & 0x03030303u)), float4(xb.q[6]));
    s += dot(float4(as_type<uchar4>((p1 >> 6) & 0x03030303u)), float4(xb.q[7]));
    return dw * xb.d * (s - 1.5f * float(xb.s));
}

inline float mtl_q2u_dot_exact_q8_blk(const device uchar* bp, thread const q8_1_blk& xb) {
    ushort dh_bits = ushort(bp[0]) | (ushort(bp[1]) << 8);
    float dw = float(as_type<half>(dh_bits));
    float s = 0.0f;
    const device uchar* qp = bp + 2;
    #pragma unroll
    for (int g = 0; g < 8; ++g) {
        char4 w4 = char4(char(qp[g * 4 + 0]), char(qp[g * 4 + 1]), char(qp[g * 4 + 2]), char(qp[g * 4 + 3]));
        s += dot(float4(w4), float4(xb.q[g]));
    }
    return dw * xb.d * s;
}

kernel void mtl_q8_0_to_q2u(
    const device uchar* src [[buffer(0)]],
    device uchar* dst [[buffer(1)]],
    constant Q2uPackParams& p [[buffer(2)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint tpg [[threads_per_threadgroup]])
{
    int row = int(tgid);
    if (row >= p.n) return;
    int nblk = p.nblk;
    ulong src_rb = ulong(nblk) * 34ul;
    ulong dst_rb = mtl_q2u_row_bytes(nblk);
    const device uchar* sr = src + ulong(row) * src_rb;
    device uchar* dr = dst + ulong(row) * dst_rb;
    device uint2* dq = reinterpret_cast<device uint2*>(dr);
    device half* dd = reinterpret_cast<device half*>(dr + ulong(nblk) * 8ul);
    for (int bi = int(tid); bi < nblk; bi += int(tpg)) {
        const device uchar* bp = sr + ulong(bi) * 34ul;
        ushort dh_bits = ushort(bp[0]) | (ushort(bp[1]) << 8);
        float d8 = float(as_type<half>(dh_bits));
        float w[32];
        float amax = 1e-9f;
        #pragma unroll
        for (int i = 0; i < 32; ++i) {
            float v = d8 * float(char(bp[2 + i]));
            w[i] = v;
            amax = max(amax, fabs(v));
        }
        float best_s = amax / 1.5f;
        float best_e = 1e30f;
        #pragma unroll
        for (int t = 0; t < 6; ++t) {
            float s = (amax / 1.5f) * (1.0f - 0.1f * float(t));
            float sh = float(half(s));
            if (sh < 1e-9f) sh = 1e-9f;
            float e = 0.0f;
            #pragma unroll
            for (int i = 0; i < 32; ++i) {
                float r = (float(mtl_q2u_level(w[i], sh)) - 1.5f) * sh - w[i];
                e = fma(r, r, e);
            }
            if (e < best_e) {
                best_e = e;
                best_s = s;
            }
        }
        half hs = half(best_s);
        float sh = float(hs);
        if (sh < 1e-9f) sh = 1e-9f;
        float ww = 0.0f;
        float wr = 0.0f;
        uint p0 = 0u;
        uint p1 = 0u;
        #pragma unroll
        for (int g = 0; g < 4; ++g) {
            #pragma unroll
            for (int c = 0; c < 4; ++c) {
                int i0 = g * 4 + c;
                int i1 = 16 + i0;
                int lv0 = mtl_q2u_level(w[i0], sh);
                int lv1 = mtl_q2u_level(w[i1], sh);
                float r0 = (float(lv0) - 1.5f) * sh;
                float r1 = (float(lv1) - 1.5f) * sh;
                ww = fma(w[i0], w[i0], fma(w[i1], w[i1], ww));
                wr = fma(w[i0], r0, fma(w[i1], r1, wr));
                p0 |= uint(lv0) << (c * 8 + g * 2);
                p1 |= uint(lv1) << (c * 8 + g * 2);
            }
        }
        if (wr > 1e-12f) {
            hs = half(sh * sqrt(ww / wr));
        }
        dq[bi] = uint2(p0, p1);
        dd[bi] = hs;
    }
}

kernel void mtl_q2u_gather_subset(
    const device uchar* q2_full [[buffer(0)]],
    const device int* sub_ids [[buffer(1)]],
    device uchar* q2_sub [[buffer(2)]],
    constant Q2uGatherParams& p [[buffer(3)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint tpg [[threads_per_threadgroup]])
{
    int idx = p.start_idx + int(tgid);
    if (idx >= p.n_sub) return;
    int src_row = sub_ids[idx];
    const device uint4* sp = reinterpret_cast<const device uint4*>(q2_full + ulong(src_row) * ulong(p.row_u4) * 16ul);
    device uint4* dp = reinterpret_cast<device uint4*>(q2_sub + ulong(idx) * ulong(p.row_u4) * 16ul);
    for (int i = int(tid); i < p.row_u4; i += int(tpg)) {
        dp[i] = sp[i];
    }
}

kernel void mtl_q2u_screen_topk_b1(
    const device uchar* q2w [[buffer(0)]],
    const device q8_1_blk* xq [[buffer(1)]],
    device float* cand_scores [[buffer(2)]],
    device int* cand_ids [[buffer(3)]],
    device float* tile_max [[buffer(4)]],
    device float* tile_sum [[buffer(5)]],
    constant Q2uScreenParams& p [[buffer(6)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]])
{
    int tile = int(tgid);
    int row_base = tile * 32;
    if (row_base >= p.n_eff) return;
    int wid = int(tid >> 5);
    int lane = int(tid & 31u);
    int nblk = p.nblk;
    ulong rbytes = mtl_q2u_row_bytes(nblk);

    const device uint2* wq[4];
    const device half* wd[4];
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        int r = min(row_base + wid * 4 + j, p.n_eff - 1);
        const device uchar* rp = q2w + ulong(r) * rbytes;
        wq[j] = reinterpret_cast<const device uint2*>(rp);
        wd[j] = reinterpret_cast<const device half*>(rp + ulong(nblk) * 8ul);
    }

    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    for (int bi = lane; bi < nblk; bi += 32) {
        q8_1_blk xb = xq[bi];
        a0 += mtl_q2u_dot_blk(wq[0][bi], float(wd[0][bi]), xb);
        a1 += mtl_q2u_dot_blk(wq[1][bi], float(wd[1][bi]), xb);
        a2 += mtl_q2u_dot_blk(wq[2][bi], float(wd[2][bi]), xb);
        a3 += mtl_q2u_dot_blk(wq[3][bi], float(wd[3][bi]), xb);
    }

    threadgroup float sm_sc[32];
    float v0 = simd_sum(a0);
    float v1 = simd_sum(a1);
    float v2 = simd_sum(a2);
    float v3 = simd_sum(a3);
    if (lane == 0) {
        int o = wid * 4;
        sm_sc[o + 0] = v0;
        sm_sc[o + 1] = v1;
        sm_sc[o + 2] = v2;
        sm_sc[o + 3] = v3;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (wid == 0) {
        int r = row_base + lane;
        bool valid = (r < p.n_eff);
        float v = valid ? sm_sc[lane] : -1e30f;
        float b1 = v;
        int i1 = lane;
        #pragma unroll
        for (ushort off = 16; off > 0; off >>= 1) {
            float ov = simd_shuffle_xor(b1, off);
            int oi = simd_shuffle_xor(i1, off);
            if (ov > b1 || (ov == b1 && oi < i1)) { b1 = ov; i1 = oi; }
        }
        float tsum = simd_sum(valid ? exp(v - b1) : 0.0f);
        float b2 = (valid && lane != i1) ? v : -1e30f;
        int i2 = (valid && lane != i1) ? lane : i1;
        #pragma unroll
        for (ushort off = 16; off > 0; off >>= 1) {
            float ov = simd_shuffle_xor(b2, off);
            int oi = simd_shuffle_xor(i2, off);
            if (ov > b2 || (ov == b2 && oi < i2)) { b2 = ov; i2 = oi; }
        }
        if (lane == 0) {
            ulong base = ulong(tile) * 2ul;
            cand_scores[base + 0] = b1;
            cand_ids[base + 0] = row_base + i1;
            cand_scores[base + 1] = b2;
            cand_ids[base + 1] = row_base + i2;
            tile_max[tile] = b1;
            tile_sum[tile] = tsum;
        }
    }
}

template <int NT>
kernel void mtl_q2u_screen_topk_t(
    const device uchar* q2w [[buffer(0)]],
    const device q8_1_blk* xq [[buffer(1)]],
    device float* cand_scores [[buffer(2)]],
    device int* cand_ids [[buffer(3)]],
    device float* tile_max [[buffer(4)]],
    device float* tile_sum [[buffer(5)]],
    constant Q2uScreenParams& p [[buffer(6)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]])
{
    int tile = int(tgid);
    int row_base = tile * 32;
    if (row_base >= p.n_eff) return;
    int wid = int(tid >> 5);
    int lane = int(tid & 31u);
    int nblk = p.nblk;
    ulong rbytes = mtl_q2u_row_bytes(nblk);

    const device uint2* wq[4];
    const device half* wd[4];
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        int r = min(row_base + wid * 4 + j, p.n_eff - 1);
        const device uchar* rp = q2w + ulong(r) * rbytes;
        wq[j] = reinterpret_cast<const device uint2*>(rp);
        wd[j] = reinterpret_cast<const device half*>(rp + ulong(nblk) * 8ul);
    }

    float a0[NT], a1[NT], a2[NT], a3[NT];
    #pragma unroll
    for (int m = 0; m < NT; ++m) {
        a0[m] = 0.0f; a1[m] = 0.0f; a2[m] = 0.0f; a3[m] = 0.0f;
    }

    threadgroup q8_1_blk smx[NT][32];
    for (int b0 = 0; b0 < nblk; b0 += 32) {
        int bi = b0 + lane;
        for (int m = wid; m < NT; m += 8) {
            if (bi < nblk) smx[m][lane] = xq[ulong(m) * ulong(nblk) + ulong(bi)];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (bi < nblk) {
            uint2 q0 = wq[0][bi], q1 = wq[1][bi], q2 = wq[2][bi], q3 = wq[3][bi];
            float d0 = float(wd[0][bi]), d1 = float(wd[1][bi]);
            float d2 = float(wd[2][bi]), d3 = float(wd[3][bi]);
            #pragma unroll
            for (int m = 0; m < NT; ++m) {
                q8_1_blk xb = smx[m][lane];
                a0[m] += mtl_q2u_dot_blk(q0, d0, xb);
                a1[m] += mtl_q2u_dot_blk(q1, d1, xb);
                a2[m] += mtl_q2u_dot_blk(q2, d2, xb);
                a3[m] += mtl_q2u_dot_blk(q3, d3, xb);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    threadgroup float sm_sc[NT][32];
    #pragma unroll
    for (int m = 0; m < NT; ++m) {
        float v0 = simd_sum(a0[m]);
        float v1 = simd_sum(a1[m]);
        float v2 = simd_sum(a2[m]);
        float v3 = simd_sum(a3[m]);
        if (lane == 0) {
            int o = wid * 4;
            sm_sc[m][o + 0] = v0;
            sm_sc[m][o + 1] = v1;
            sm_sc[m][o + 2] = v2;
            sm_sc[m][o + 3] = v3;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (int m = wid; m < NT; m += 8) {
        int r = row_base + lane;
        bool valid = (r < p.n_eff);
        float v = valid ? sm_sc[m][lane] : -1e30f;
        float b1 = v;
        int i1 = lane;
        #pragma unroll
        for (ushort off = 16; off > 0; off >>= 1) {
            float ov = simd_shuffle_xor(b1, off);
            int oi = simd_shuffle_xor(i1, off);
            if (ov > b1 || (ov == b1 && oi < i1)) { b1 = ov; i1 = oi; }
        }
        float tsum = simd_sum(valid ? exp(v - b1) : 0.0f);
        float b2 = (valid && lane != i1) ? v : -1e30f;
        int i2 = (valid && lane != i1) ? lane : i1;
        #pragma unroll
        for (ushort off = 16; off > 0; off >>= 1) {
            float ov = simd_shuffle_xor(b2, off);
            int oi = simd_shuffle_xor(i2, off);
            if (ov > b2 || (ov == b2 && oi < i2)) { b2 = ov; i2 = oi; }
        }
        if (lane == 0) {
            ulong base = (ulong(m) * ulong(p.n_tiles) + ulong(tile)) * 2ul;
            cand_scores[base + 0] = b1;
            cand_ids[base + 0] = row_base + i1;
            cand_scores[base + 1] = b2;
            cand_ids[base + 1] = row_base + i2;
            tile_max[ulong(m) * ulong(p.n_tiles) + ulong(tile)] = b1;
            tile_sum[ulong(m) * ulong(p.n_tiles) + ulong(tile)] = tsum;
        }
    }
}

template [[host_name("mtl_q2u_screen_topk_b2")]] kernel void mtl_q2u_screen_topk_t<2>(const device uchar*, const device q8_1_blk*, device float*, device int*, device float*, device float*, constant Q2uScreenParams&, uint, uint);
template [[host_name("mtl_q2u_screen_topk_b3")]] kernel void mtl_q2u_screen_topk_t<3>(const device uchar*, const device q8_1_blk*, device float*, device int*, device float*, device float*, constant Q2uScreenParams&, uint, uint);
template [[host_name("mtl_q2u_screen_topk_b4")]] kernel void mtl_q2u_screen_topk_t<4>(const device uchar*, const device q8_1_blk*, device float*, device int*, device float*, device float*, constant Q2uScreenParams&, uint, uint);
template [[host_name("mtl_q2u_screen_topk_b5")]] kernel void mtl_q2u_screen_topk_t<5>(const device uchar*, const device q8_1_blk*, device float*, device int*, device float*, device float*, constant Q2uScreenParams&, uint, uint);
template [[host_name("mtl_q2u_screen_topk_b6")]] kernel void mtl_q2u_screen_topk_t<6>(const device uchar*, const device q8_1_blk*, device float*, device int*, device float*, device float*, constant Q2uScreenParams&, uint, uint);
template [[host_name("mtl_q2u_screen_topk_b7")]] kernel void mtl_q2u_screen_topk_t<7>(const device uchar*, const device q8_1_blk*, device float*, device int*, device float*, device float*, constant Q2uScreenParams&, uint, uint);
template [[host_name("mtl_q2u_screen_topk_b8")]] kernel void mtl_q2u_screen_topk_t<8>(const device uchar*, const device q8_1_blk*, device float*, device int*, device float*, device float*, constant Q2uScreenParams&, uint, uint);

inline float mtl_q2u_prng_u01(ulong x) {
    x += 0x9e3779b97f4a7c15ul;
    x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ul;
    x = (x ^ (x >> 27)) * 0x94d049bb133111ebul;
    x = x ^ (x >> 31);
    return float(x >> 40) * (1.0f / 16777216.0f);
}

kernel void mtl_q2u_rescore_exact(
    const device uchar* w_exact_q8 [[buffer(0)]],
    const device q8_1_blk* xq [[buffer(1)]],
    const device float* cand_scores [[buffer(2)]],
    const device int* cand_ids [[buffer(3)]],
    const device float* tile_max [[buffer(4)]],
    const device float* tile_sum [[buffer(5)]],
    const device int* sub_ids [[buffer(6)]],
    device int* tok_out [[buffer(7)]],
    device float* conf_out [[buffer(8)]],
    constant Q2uRescoreParams& p [[buffer(9)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]])
{
    int m = int(tgid);
    int wid = int(tid >> 5);
    int lane = int(tid & 31u);

    threadgroup float sm_red[8];
    threadgroup int sm_wid[8];
    threadgroup atomic_uint sm_hist[256];
    threadgroup int sm_cands[512];
    threadgroup float sm_exact[512];
    threadgroup atomic_uint sm_cnt;
    threadgroup int sm_cut_bin;
    threadgroup float sm_gmax;
    threadgroup float sm_gsum;

    const device float* tm_p = tile_max + ulong(m) * ulong(p.n_tiles);
    const device float* ts_p = tile_sum + ulong(m) * ulong(p.n_tiles);
    float lmax = -1e30f;
    for (int ti = int(tid); ti < p.n_tiles; ti += 256) {
        lmax = max(lmax, tm_p[ti]);
    }
    lmax = simd_max(lmax);
    if (lane == 0) sm_red[wid] = lmax;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (wid == 0) {
        float v = (lane < 8) ? sm_red[lane] : -1e30f;
        v = simd_max(v);
        if (lane == 0) sm_gmax = v;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float gmax = sm_gmax;

    float lsum = 0.0f;
    for (int ti = int(tid); ti < p.n_tiles; ti += 256) {
        lsum += ts_p[ti] * exp(tm_p[ti] - gmax);
    }
    lsum = simd_sum(lsum);
    if (lane == 0) sm_red[wid] = lsum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (wid == 0) {
        float v = (lane < 8) ? sm_red[lane] : 0.0f;
        v = simd_sum(v);
        if (lane == 0) sm_gsum = v;
    }
    atomic_store_explicit(&sm_hist[tid], 0u, memory_order_relaxed);
    if (tid == 0) atomic_store_explicit(&sm_cnt, 0u, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    int n_cands_in = p.n_tiles * 2;
    const device float* cs_p = cand_scores + ulong(m) * ulong(n_cands_in);
    const device int* ci_p = cand_ids + ulong(m) * ulong(n_cands_in);
    for (int i = int(tid); i < n_cands_in; i += 256) {
        float sc = cs_p[i];
        int bin = (sc > -1e20f) ? int((gmax - sc) * 8.0f) : 255;
        if (bin < 0) bin = 0;
        if (bin > 255) bin = 255;
        atomic_fetch_add_explicit(&sm_hist[bin], 1u, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid == 0) {
        uint acc = 0u;
        int cb = 255;
        for (int bi = 0; bi < 256; ++bi) {
            acc += atomic_load_explicit(&sm_hist[bi], memory_order_relaxed);
            if (int(acc) >= p.target_m) {
                cb = bi;
                break;
            }
        }
        sm_cut_bin = cb;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    int cut_bin = sm_cut_bin;

    for (int i = int(tid); i < n_cands_in; i += 256) {
        float sc = cs_p[i];
        if (sc <= -1e20f) continue;
        int bin = int((gmax - sc) * 8.0f);
        if (bin < 0) bin = 0;
        if (bin > 255) bin = 255;
        if (bin < cut_bin) {
            uint dst = atomic_fetch_add_explicit(&sm_cnt, 1u, memory_order_relaxed);
            if (dst < 512u) {
                int rid = ci_p[i];
                sm_cands[dst] = p.has_sub_ids ? sub_ids[rid] : rid;
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (int i = int(tid); i < n_cands_in; i += 256) {
        if (atomic_load_explicit(&sm_cnt, memory_order_relaxed) >= 512u) break;
        float sc = cs_p[i];
        if (sc <= -1e20f) continue;
        int bin = int((gmax - sc) * 8.0f);
        if (bin < 0) bin = 0;
        if (bin > 255) bin = 255;
        if (bin == cut_bin) {
            uint dst = atomic_fetch_add_explicit(&sm_cnt, 1u, memory_order_relaxed);
            if (dst < 512u) {
                int rid = ci_p[i];
                sm_cands[dst] = p.has_sub_ids ? sub_ids[rid] : rid;
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    int n_cand = int(atomic_load_explicit(&sm_cnt, memory_order_relaxed));
    if (n_cand > 512) n_cand = 512;
    if (n_cand <= 0) {
        if (tid == 0) {
            tok_out[m] = 0;
            if (p.has_conf) conf_out[m] = 0.0f;
        }
        return;
    }

    ulong q8_rb = ulong(p.nblk) * 34ul;
    const device q8_1_blk* xrow = xq + ulong(m) * ulong(p.nblk);
    for (int ci = wid; ci < n_cand; ci += 8) {
        int row = sm_cands[ci];
        const device uchar* rp = w_exact_q8 + ulong(row) * q8_rb;
        float acc = 0.0f;
        for (int bi = lane; bi < p.nblk; bi += 32) {
            q8_1_blk xb = xrow[bi];
            acc += mtl_q2u_dot_exact_q8_blk(rp + ulong(bi) * 34ul, xb);
        }
        float val = simd_sum(acc);
        if (lane == 0) {
            if (p.softcap > 0.0f) val = p.softcap * tanh(val / p.softcap);
            sm_exact[ci] = val;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (p.top_k == -16) {
        if (tid == 0) {
            float top_v[16];
            int top_i[16];
            for (int k = 0; k < 16; ++k) {
                top_v[k] = -1e30f;
                top_i[k] = -1;
            }
            for (int ci = 0; ci < n_cand; ++ci) {
                float v = sm_exact[ci];
                int rid = sm_cands[ci];
                if (v > top_v[15]) {
                    int pos = 15;
                    while (pos > 0 && (v > top_v[pos - 1] || (v == top_v[pos - 1] && rid < top_i[pos - 1]))) {
                        top_v[pos] = top_v[pos - 1];
                        top_i[pos] = top_i[pos - 1];
                        --pos;
                    }
                    top_v[pos] = v;
                    top_i[pos] = rid;
                }
            }
            int out_base = m * 16;
            for (int k = 0; k < 16; ++k) {
                tok_out[out_base + k] = (top_i[k] >= 0) ? top_i[k] : 0;
                if (p.has_conf) conf_out[out_base + k] = top_v[k];
            }
        }
        return;
    }

    if (p.temp <= 1e-5f) {
        float bval = -1e30f;
        int bid = 0x7fffffff;
        for (int ci = int(tid); ci < n_cand; ci += 256) {
            float v = sm_exact[ci];
            int rid = sm_cands[ci];
            if (v > bval || (v == bval && rid < bid)) {
                bval = v;
                bid = rid;
            }
        }
        #pragma unroll
        for (ushort off = 16; off > 0; off >>= 1) {
            float ov = simd_shuffle_xor(bval, off);
            int oi = simd_shuffle_xor(bid, off);
            if (ov > bval || (ov == bval && oi < bid)) {
                bval = ov;
                bid = oi;
            }
        }
        if (lane == 0) {
            sm_red[wid] = bval;
            sm_wid[wid] = bid;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid == 0) {
            float fv = sm_red[0];
            int fi = sm_wid[0];
            for (int w = 1; w < 8; ++w) {
                if (sm_red[w] > fv || (sm_red[w] == fv && sm_wid[w] < fi)) {
                    fv = sm_red[w];
                    fi = sm_wid[w];
                }
            }
            tok_out[m] = fi;
            if (p.has_conf) {
                float pr = exp(fv - gmax) / max(sm_gsum, 1e-12f);
                conf_out[m] = clamp(pr, 0.0f, 1.0f);
            }
        }
        return;
    }

    if (tid == 0) {
        int eff_k = (p.top_k > 0 && p.top_k < n_cand) ? p.top_k : n_cand;
        if (eff_k > 64) eff_k = 64;
        float top_v[64];
        int top_i[64];
        for (int k = 0; k < eff_k; ++k) {
            top_v[k] = -1e30f;
            top_i[k] = -1;
        }
        for (int ci = 0; ci < n_cand; ++ci) {
            float v = sm_exact[ci];
            int rid = sm_cands[ci];
            if (v > top_v[eff_k - 1]) {
                int pos = eff_k - 1;
                while (pos > 0 && (v > top_v[pos - 1] || (v == top_v[pos - 1] && rid < top_i[pos - 1]))) {
                    top_v[pos] = top_v[pos - 1];
                    top_i[pos] = top_i[pos - 1];
                    --pos;
                }
                top_v[pos] = v;
                top_i[pos] = rid;
            }
        }
        float max_v = top_v[0];
        float inv_t = 1.0f / p.temp;
        float probs[64];
        float psum = 0.0f;
        for (int k = 0; k < eff_k; ++k) {
            if (top_i[k] < 0) { probs[k] = 0.0f; continue; }
            float pr = exp((top_v[k] - max_v) * inv_t);
            probs[k] = pr;
            psum += pr;
        }
        float inv_s = (psum > 0.0f) ? (1.0f / psum) : 0.0f;
        float p0_max = probs[0] * inv_s;
        float min_thr = (p.min_p > 0.0f) ? (p.min_p * p0_max) : 0.0f;
        float cum = 0.0f;
        int keep = 0;
        for (int k = 0; k < eff_k; ++k) {
            if (top_i[k] < 0) break;
            float pk = probs[k] * inv_s;
            if (k > 0 && min_thr > 0.0f && pk < min_thr) break;
            probs[k] = pk;
            cum += pk;
            keep = k + 1;
            if (p.top_p > 0.0f && p.top_p < 1.0f && cum >= p.top_p) break;
        }
        ulong row_seed = p.seed ^ (ulong(m) * 0x9e3779b97f4a7c15ul);
        float best_score = -1.0f;
        int chosen = top_i[0];
        float chosen_v = top_v[0];
        for (int k = 0; k < keep; ++k) {
            if (probs[k] <= 0.0f) continue;
            float u = mtl_q2u_prng_u01(row_seed ^ (ulong(uint(top_i[k])) * 0xbf58476d1ce4e5b9ul));
            u = clamp(u, 1e-7f, 1.0f - 1e-7f);
            float sc = probs[k] / (-log(u));
            if (sc > best_score) {
                best_score = sc;
                chosen = top_i[k];
                chosen_v = top_v[k];
            }
        }
        tok_out[m] = chosen;
        if (p.has_conf) {
            float pr = exp(chosen_v - gmax) / max(sm_gsum, 1e-12f);
            conf_out[m] = clamp(pr, 0.0f, 1.0f);
        }
    }
}
