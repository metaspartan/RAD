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
    int has_row_err;
    int has_draft_toks;
    int vocab_n;
    int pad;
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
    device float* row_err [[buffer(2)]],
    constant Q2uPackParams& p [[buffer(3)]],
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
    float err_sq = 0.0f;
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
        float sh = max(float(hs), 1e-9f);
        float wq = 0.0f;
        float qq = 0.0f;
        uchar lvs[32];
        #pragma unroll
        for (int i = 0; i < 32; ++i) {
            int lv = mtl_q2u_level(w[i], sh);
            lvs[i] = uchar(lv);
            float q = float(lv) - 1.5f;
            wq = fma(w[i], q, wq);
            qq = fma(q, q, qq);
        }
        if (qq > 1e-12f && wq > 1e-12f) {
            hs = half(wq / qq);
            sh = max(float(hs), 1e-9f);
            wq = 0.0f;
            qq = 0.0f;
            #pragma unroll
            for (int i = 0; i < 32; ++i) {
                int lv = mtl_q2u_level(w[i], sh);
                lvs[i] = uchar(lv);
                float q = float(lv) - 1.5f;
                wq = fma(w[i], q, wq);
                qq = fma(q, q, qq);
            }
            if (qq > 1e-12f && wq > 1e-12f) {
                hs = half(wq / qq);
            }
        }
        uint p0 = 0u;
        uint p1 = 0u;
        #pragma unroll
        for (int g = 0; g < 4; ++g) {
            #pragma unroll
            for (int c = 0; c < 4; ++c) {
                int i0 = g * 4 + c;
                int i1 = 16 + i0;
                p0 |= uint(lvs[i0]) << (c * 8 + g * 2);
                p1 |= uint(lvs[i1]) << (c * 8 + g * 2);
            }
        }
        dq[bi] = uint2(p0, p1);
        dd[bi] = hs;
        float fh = float(hs);
        #pragma unroll
        for (int i = 0; i < 32; ++i) {
            float diff = w[i] - (float(lvs[i]) - 1.5f) * fh;
            err_sq = fma(diff, diff, err_sq);
        }
    }
    threadgroup float sm_e[8];
    uint wid = tid >> 5;
    uint lane = tid & 31u;
    float s_e = simd_sum(err_sq);
    if (lane == 0u) sm_e[wid] = s_e;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
        uint n_w = (tpg + 31u) >> 5;
        float tot = 0.0f;
        for (uint w = 0u; w < n_w; ++w) tot += sm_e[w];
        float er = sqrt(tot) * 1.01f + 1e-4f;
        row_err[row] = er;
        atomic_fetch_max_explicit(reinterpret_cast<device atomic_uint*>(&row_err[p.n]), as_type<uint>(er), memory_order_relaxed);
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

    threadgroup float sm_sc[NT][32];
    for (int j = 0; j < 4; ++j) {
        int r = min(row_base + wid * 4 + j, p.n_eff - 1);
        const device uchar* rp = q2w + ulong(r) * rbytes;
        const device uint2* wq = reinterpret_cast<const device uint2*>(rp);
        const device half* wd = reinterpret_cast<const device half*>(rp + ulong(nblk) * 8ul);
        float a[NT];
        #pragma unroll
        for (int m = 0; m < NT; ++m) a[m] = 0.0f;
        for (int bi = lane; bi < nblk; bi += 32) {
            uint2 qw = wq[bi];
            float dw = float(wd[bi]);
            #pragma unroll
            for (int m = 0; m < NT; ++m) {
                q8_1_blk xb = xq[ulong(m) * ulong(nblk) + ulong(bi)];
                a[m] += mtl_q2u_dot_blk(qw, dw, xb);
            }
        }
        int o = wid * 4 + j;
        #pragma unroll
        for (int m = 0; m < NT; ++m) {
            float v = simd_sum(a[m]);
            if (lane == 0) sm_sc[m][o] = v;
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
    const device float* row_err [[buffer(9)]],
    const device int* draft_toks [[buffer(10)]],
    constant Q2uRescoreParams& p [[buffer(11)]],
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
    threadgroup int sm_gmax_ti;
    threadgroup float sm_gsum;
    threadgroup float sm_xnorm;
    threadgroup float sm_seed_bar;
    threadgroup int sm_seed_id;
    threadgroup int sm_seed2_id;

    const device float* tm_p = tile_max + ulong(m) * ulong(p.n_tiles);
    const device float* ts_p = tile_sum + ulong(m) * ulong(p.n_tiles);
    float lmax = -1e30f;
    int lti = 0;
    for (int ti = int(tid); ti < p.n_tiles; ti += 256) {
        float tv = tm_p[ti];
        if (tv > lmax) {
            lmax = tv;
            lti = ti;
        }
    }
    #pragma unroll
    for (ushort off = 16; off > 0; off >>= 1) {
        float ov = simd_shuffle_xor(lmax, off);
        int oi = simd_shuffle_xor(lti, off);
        if (ov > lmax || (ov == lmax && oi < lti)) {
            lmax = ov;
            lti = oi;
        }
    }
    if (lane == 0) {
        sm_red[wid] = lmax;
        sm_wid[wid] = lti;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (wid == 0) {
        float v = (lane < 8) ? sm_red[lane] : -1e30f;
        int vi = (lane < 8) ? sm_wid[lane] : 0;
        #pragma unroll
        for (ushort off = 4; off > 0; off >>= 1) {
            float ov = simd_shuffle_xor(v, off);
            int oi = simd_shuffle_xor(vi, off);
            if (ov > v || (ov == v && oi < vi)) {
                v = ov;
                vi = oi;
            }
        }
        if (lane == 0) {
            sm_gmax = v;
            sm_gmax_ti = vi;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float gmax = sm_gmax;

    if (p.has_conf != 0) {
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
    } else if (tid == 0) {
        sm_gsum = 1.0f;
    }

    int n_cands_in = p.n_tiles * 2;
    const device float* cs_p = cand_scores + ulong(m) * ulong(n_cands_in);
    const device int* ci_p = cand_ids + ulong(m) * ulong(n_cands_in);
    ulong q8_rb = ulong(p.nblk) * 34ul;
    const device q8_1_blk* xrow = xq + ulong(m) * ulong(p.nblk);

    bool use_exact_bar = (p.has_row_err != 0 && p.temp <= 1e-5f && p.top_k != -16);
    if (use_exact_bar) {
        int top_rid = ci_p[sm_gmax_ti * 2];
        int top2_rid = ci_p[sm_gmax_ti * 2 + 1];
        int seed1 = p.has_sub_ids ? sub_ids[top_rid] : top_rid;
        int seed3 = p.has_sub_ids ? sub_ids[top2_rid] : top2_rid;
        if (seed3 < 0 || seed3 >= p.vocab_n || seed3 == seed1) seed3 = -1;
        int seed2 = -1;
        if (p.has_draft_toks != 0) {
            int dt = draft_toks[m];
            if (dt >= 0 && dt < p.vocab_n && dt != seed1 && dt != seed3) seed2 = dt;
        }
        float xsq = 0.0f;
        for (int bi = int(tid); bi < p.nblk; bi += 256) {
            q8_1_blk xb = xrow[bi];
            float bs = 0.0f;
            #pragma unroll
            for (int g = 0; g < 8; ++g) {
                float4 qf = float4(xb.q[g]);
                bs += dot(qf, qf);
            }
            xsq += bs * xb.d * xb.d;
        }
        xsq = simd_sum(xsq);
        if (lane == 0) sm_red[wid] = xsq;
        float s1_val = -1e30f;
        float s2_val = -1e30f;
        float s3_val = -1e30f;
        if (wid == 0) {
            const device uchar* rp1 = w_exact_q8 + ulong(seed1) * q8_rb;
            float acc = 0.0f;
            for (int bi = lane; bi < p.nblk; bi += 32) {
                q8_1_blk xb = xrow[bi];
                acc += mtl_q2u_dot_exact_q8_blk(rp1 + ulong(bi) * 34ul, xb);
            }
            s1_val = simd_sum(acc);
        } else if (wid == 1 && seed2 >= 0) {
            const device uchar* rp2 = w_exact_q8 + ulong(seed2) * q8_rb;
            float acc = 0.0f;
            for (int bi = lane; bi < p.nblk; bi += 32) {
                q8_1_blk xb = xrow[bi];
                acc += mtl_q2u_dot_exact_q8_blk(rp2 + ulong(bi) * 34ul, xb);
            }
            s2_val = simd_sum(acc);
        } else if (wid == 2 && seed3 >= 0) {
            const device uchar* rp3 = w_exact_q8 + ulong(seed3) * q8_rb;
            float acc = 0.0f;
            for (int bi = lane; bi < p.nblk; bi += 32) {
                q8_1_blk xb = xrow[bi];
                acc += mtl_q2u_dot_exact_q8_blk(rp3 + ulong(bi) * 34ul, xb);
            }
            s3_val = simd_sum(acc);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (wid == 0 && lane == 0) {
            float tot_xsq = 0.0f;
            for (int w = 0; w < 8; ++w) tot_xsq += sm_red[w];
            sm_xnorm = sqrt(tot_xsq);
            sm_seed_bar = s1_val;
            sm_seed_id = seed1;
            sm_seed2_id = seed2;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (wid == 1 && lane == 0 && seed2 >= 0) {
            if (s2_val > sm_seed_bar || (s2_val == sm_seed_bar && seed2 < sm_seed_id)) {
                sm_seed_bar = s2_val;
                sm_seed_id = seed2;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (wid == 2 && lane == 0 && seed3 >= 0) {
            if (s3_val > sm_seed_bar || (s3_val == sm_seed_bar && seed3 < sm_seed_id)) {
                sm_seed_bar = s3_val;
                sm_seed_id = seed3;
            }
        }
        if (tid == 0) atomic_store_explicit(&sm_cnt, 0u, memory_order_relaxed);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        float x_norm = sm_xnorm;
        float best_bar = sm_seed_bar;
        int best_id = sm_seed_id;
        int skip1 = seed1;
        int skip2 = sm_seed2_id;
        int skip3 = seed3;
        float max_eb = row_err[p.vocab_n] * x_norm;
        float fast_cut = best_bar - max_eb;

        for (int i = int(tid); i < n_cands_in; i += 256) {
            float sc = cs_p[i];
            if (sc < fast_cut || sc <= -1e20f) continue;
            int rid = ci_p[i];
            int gid = p.has_sub_ids ? sub_ids[rid] : rid;
            if (gid == skip1 || gid == skip2 || gid == skip3) continue;
            if (sc + row_err[gid] * x_norm < best_bar) continue;
            uint dst = atomic_fetch_add_explicit(&sm_cnt, 1u, memory_order_relaxed);
            if (dst < 512u) sm_cands[dst] = gid;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        int n_surv = int(atomic_load_explicit(&sm_cnt, memory_order_relaxed));
        if (n_surv == 0) {
            if (tid == 0) {
                tok_out[m] = best_id;
                if (p.has_conf) {
                    float fv = (p.softcap > 0.0f) ? (p.softcap * tanh(best_bar / p.softcap)) : best_bar;
                    float pr = exp(fv - gmax) / max(sm_gsum, 1e-12f);
                    conf_out[m] = clamp(pr, 0.0f, 1.0f);
                }
            }
            return;
        }
        if (n_surv <= p.target_m && n_surv <= 512) {
            for (int ci = wid; ci < n_surv; ci += 8) {
                int row = sm_cands[ci];
                const device uchar* rp = w_exact_q8 + ulong(row) * q8_rb;
                float acc = 0.0f;
                for (int bi = lane; bi < p.nblk; bi += 32) {
                    q8_1_blk xb = xrow[bi];
                    acc += mtl_q2u_dot_exact_q8_blk(rp + ulong(bi) * 34ul, xb);
                }
                float val = simd_sum(acc);
                if (lane == 0) sm_exact[ci] = val;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            float bval = best_bar;
            int bid = best_id;
            for (int ci = int(tid); ci < n_surv; ci += 256) {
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
                    float fvc = (p.softcap > 0.0f) ? (p.softcap * tanh(fv / p.softcap)) : fv;
                    float pr = exp(fvc - gmax) / max(sm_gsum, 1e-12f);
                    conf_out[m] = clamp(pr, 0.0f, 1.0f);
                }
            }
            return;
        }
    }

    atomic_store_explicit(&sm_hist[tid], 0u, memory_order_relaxed);
    if (tid == 0) atomic_store_explicit(&sm_cnt, 0u, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);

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

struct MtlCapPackParams {
    int n_embd;
    int n_cap;
    int ci;
    int skip;
    int keep;
};

struct MtlCapGatherParams {
    short idx[64];
    int cap_b;
    int n_embd;
    int n_cap;
    int n_tok;
};

kernel void mtl_llm_cap_pack_f32(
    device const float* src [[buffer(0)]],
    device float* dst [[buffer(1)]],
    constant MtlCapPackParams& p [[buffer(2)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    int t = int(tgid.y);
    if (t >= p.keep) return;
    int idx4 = int(tgid.x) * 256 + int(tid);
    int n4 = p.n_embd >> 2;
    if (idx4 < n4) {
        device const float4* sp = reinterpret_cast<device const float4*>(src + ulong(p.skip + t) * ulong(p.n_embd));
        device float4* dp = reinterpret_cast<device float4*>(dst + (ulong(t) * ulong(p.n_cap) + ulong(p.ci)) * ulong(p.n_embd));
        dp[idx4] = sp[idx4];
    }
}

kernel void mtl_llm_cap_gather_f32(
    device const float* src [[buffer(0)]],
    device float* dst [[buffer(1)]],
    constant MtlCapGatherParams& p [[buffer(2)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    int ci = int(tgid.y);
    int i = int(tgid.z);
    if (ci >= p.n_cap || i >= p.n_tok) return;
    int t = p.idx[i];
    if (t < 0 || t >= p.cap_b) return;
    int idx4 = int(tgid.x) * 256 + int(tid);
    int n4 = p.n_embd >> 2;
    if (idx4 < n4) {
        device const float4* sp = reinterpret_cast<device const float4*>(src + (ulong(ci) * ulong(p.cap_b) + ulong(t)) * ulong(p.n_embd));
        device float4* dp = reinterpret_cast<device float4*>(dst + (ulong(i) * ulong(p.n_cap) + ulong(ci)) * ulong(p.n_embd));
        dp[idx4] = sp[idx4];
    }
}

kernel void mtl_llm_hc_mean_collapse_q8_v4(
    const device float* src [[buffer(0)]],
    const device float* gate [[buffer(1)]],
    device float* dst [[buffer(2)]],
    device half* dst_h [[buffer(3)]],
    constant HcFusedParams& p [[buffer(4)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    int t = int(tgid.y);
    int n4 = p.n_embd >> 2;
    int j4 = int(tgid.x) * 256 + int(tid);
    if (t >= p.b_cnt || j4 >= n4) return;
    ulong base4 = ulong(t) * ulong(p.hc_mult * n4);
    const device float4* s4 = reinterpret_cast<const device float4*>(src);
    const device float4* g4 = reinterpret_cast<const device float4*>(gate);
    float4 val;
    if (p.flag != 0 && p.hc_mult == 4) {
        ulong i0 = base4 + ulong(j4);
        ulong i1 = i0 + ulong(n4);
        ulong i2 = i1 + ulong(n4);
        ulong i3 = i2 + ulong(n4);
        float4 a0 = s4[i0] / (1.0f + exp(-g4[i0]));
        float4 a1 = s4[i1] / (1.0f + exp(-g4[i1]));
        float4 a2 = s4[i2] / (1.0f + exp(-g4[i2]));
        float4 a3 = s4[i3] / (1.0f + exp(-g4[i3]));
        val = ((a0 + a1) + (a2 + a3)) * 0.25f;
    } else {
        float4 acc = float4(0.0f);
        if (p.flag != 0) {
            for (int m = 0; m < p.hc_mult; ++m) {
                ulong idx = base4 + ulong(m) * ulong(n4) + ulong(j4);
                acc += s4[idx] / (1.0f + exp(-g4[idx]));
            }
        } else {
            for (int m = 0; m < p.hc_mult; ++m) {
                acc += s4[base4 + ulong(m) * ulong(n4) + ulong(j4)];
            }
        }
        val = acc / float(p.hc_mult);
    }
    ulong oi4 = ulong(t) * ulong(n4) + ulong(j4);
    reinterpret_cast<device float4*>(dst)[oi4] = val;
    if (p.write_q8 == 2) {
        reinterpret_cast<device half4*>(dst_h)[oi4] = half4(val);
    }
}

kernel void mtl_llm_hc4_inject_group_rmsnorm_q8(
    device float* streams [[buffer(0)]],
    const device float* delta [[buffer(1)]],
    const device float* inject_g [[buffer(2)]],
    const device float* w_norm [[buffer(3)]],
    device float* norm_buf [[buffer(4)]],
    device half* dst_h [[buffer(5)]],
    constant HcFusedParams& p [[buffer(6)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    int t = int(tgid);
    if (t >= p.b_cnt) return;
    int n4 = p.n_embd >> 2;
    ulong base4 = ulong(t) * ulong(4 * n4);
    const device float4* d4 = reinterpret_cast<const device float4*>(delta) + ulong(t) * ulong(n4);
    device float4* st4 = reinterpret_cast<device float4*>(streams) + base4;
    const device float4* wn4 = reinterpret_cast<const device float4*>(w_norm);
    device float4* nb4 = reinterpret_cast<device float4*>(norm_buf) + base4;
    device half4* h4 = reinterpret_cast<device half4*>(dst_h) + base4;
    const device float* gs = inject_g + ulong(t) * 4ul;
    float g0 = gs[0], g1 = gs[1], g2 = gs[2], g3 = gs[3];
    threadgroup float sm[4][8];
    float ss0 = 0.0f, ss1 = 0.0f, ss2 = 0.0f, ss3 = 0.0f;
    if (n4 <= 512) {
        float4 r0[2], r1[2], r2[2], r3[2];
        for (int k = 0, i = int(tid); i < n4; ++k, i += 256) {
            float4 dv = d4[i];
            float4 v0 = fma(float4(g0), dv, st4[i]);
            float4 v1 = fma(float4(g1), dv, st4[n4 + i]);
            float4 v2 = fma(float4(g2), dv, st4[2 * n4 + i]);
            float4 v3 = fma(float4(g3), dv, st4[3 * n4 + i]);
            st4[i] = v0;
            st4[n4 + i] = v1;
            st4[2 * n4 + i] = v2;
            st4[3 * n4 + i] = v3;
            r0[k] = v0; r1[k] = v1; r2[k] = v2; r3[k] = v3;
            ss0 += dot(v0, v0);
            ss1 += dot(v1, v1);
            ss2 += dot(v2, v2);
            ss3 += dot(v3, v3);
        }
        ss0 = simd_sum(ss0); ss1 = simd_sum(ss1); ss2 = simd_sum(ss2); ss3 = simd_sum(ss3);
        if (lane == 0u) { sm[0][sg] = ss0; sm[1][sg] = ss1; sm[2][sg] = ss2; sm[3][sg] = ss3; }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid < 4u) {
            float tot = (sm[tid][0] + sm[tid][1] + sm[tid][2] + sm[tid][3]) + (sm[tid][4] + sm[tid][5] + sm[tid][6] + sm[tid][7]);
            sm[tid][0] = rsqrt(tot / float(p.n_embd) + p.eps);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float inv0 = sm[0][0], inv1 = sm[1][0], inv2 = sm[2][0], inv3 = sm[3][0];
        for (int k = 0, i = int(tid); i < n4; ++k, i += 256) {
            float4 o0 = r0[k] * inv0 * wn4[i];
            float4 o1 = r1[k] * inv1 * wn4[n4 + i];
            float4 o2 = r2[k] * inv2 * wn4[2 * n4 + i];
            float4 o3 = r3[k] * inv3 * wn4[3 * n4 + i];
            if (p.write_q8 != 3) {
                nb4[i] = o0; nb4[n4 + i] = o1; nb4[2 * n4 + i] = o2; nb4[3 * n4 + i] = o3;
            }
            if (p.write_q8 >= 2) {
                h4[i] = half4(o0); h4[n4 + i] = half4(o1); h4[2 * n4 + i] = half4(o2); h4[3 * n4 + i] = half4(o3);
            }
        }
        return;
    }
    for (int i = int(tid); i < n4; i += 256) {
        float4 dv = d4[i];
        float4 v0 = fma(float4(g0), dv, st4[i]);
        float4 v1 = fma(float4(g1), dv, st4[n4 + i]);
        float4 v2 = fma(float4(g2), dv, st4[2 * n4 + i]);
        float4 v3 = fma(float4(g3), dv, st4[3 * n4 + i]);
        st4[i] = v0; st4[n4 + i] = v1; st4[2 * n4 + i] = v2; st4[3 * n4 + i] = v3;
        ss0 += dot(v0, v0); ss1 += dot(v1, v1); ss2 += dot(v2, v2); ss3 += dot(v3, v3);
    }
    ss0 = simd_sum(ss0); ss1 = simd_sum(ss1); ss2 = simd_sum(ss2); ss3 = simd_sum(ss3);
    if (lane == 0u) { sm[0][sg] = ss0; sm[1][sg] = ss1; sm[2][sg] = ss2; sm[3][sg] = ss3; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid < 4u) {
        float tot = (sm[tid][0] + sm[tid][1] + sm[tid][2] + sm[tid][3]) + (sm[tid][4] + sm[tid][5] + sm[tid][6] + sm[tid][7]);
        sm[tid][0] = rsqrt(tot / float(p.n_embd) + p.eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float inv0 = sm[0][0], inv1 = sm[1][0], inv2 = sm[2][0], inv3 = sm[3][0];
    for (int i = int(tid); i < n4; i += 256) {
        float4 o0 = st4[i] * inv0 * wn4[i];
        float4 o1 = st4[n4 + i] * inv1 * wn4[n4 + i];
        float4 o2 = st4[2 * n4 + i] * inv2 * wn4[2 * n4 + i];
        float4 o3 = st4[3 * n4 + i] * inv3 * wn4[3 * n4 + i];
        if (p.write_q8 != 3) {
            nb4[i] = o0; nb4[n4 + i] = o1; nb4[2 * n4 + i] = o2; nb4[3 * n4 + i] = o3;
        }
        if (p.write_q8 >= 2) {
            h4[i] = half4(o0); h4[n4 + i] = half4(o1); h4[2 * n4 + i] = half4(o2); h4[3 * n4 + i] = half4(o3);
        }
    }
}

kernel void mtl_nax_f16_to_f32(
    const device half* src [[buffer(0)]],
    device float* dst [[buffer(1)]],
    constant ulong& n [[buffer(2)]],
    uint gid [[thread_position_in_grid]]
) {
    ulong i = ulong(gid) * 4ul;
    if (i + 3ul < n) {
        *reinterpret_cast<device float4*>(dst + i) = float4(*reinterpret_cast<const device half4*>(src + i));
    } else {
        for (ulong j = i; j < n && j < i + 4ul; ++j) dst[j] = float(src[j]);
    }
}

kernel void mtl_llm_hc4_inject_group_rmsnorm_q8_sh(
    device half* streams_h [[buffer(0)]],
    const device float* delta [[buffer(1)]],
    const device float* inject_g [[buffer(2)]],
    const device float* w_norm [[buffer(3)]],
    device float* norm_buf [[buffer(4)]],
    device half* dst_h [[buffer(5)]],
    device int8_t* dst_i8 [[buffer(6)]],
    device float* dst_sx [[buffer(7)]],
    constant HcFusedParams& p [[buffer(8)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    int t = int(tgid);
    if (t >= p.b_cnt) return;
    int n4 = p.n_embd >> 2;
    ulong base4 = ulong(t) * ulong(4 * n4);
    const device float4* d4 = reinterpret_cast<const device float4*>(delta) + ulong(t) * ulong(n4);
    const device half4* dh4 = reinterpret_cast<const device half4*>(delta) + ulong(t) * ulong(n4);
    device half4* st4 = reinterpret_cast<device half4*>(streams_h) + base4;
    const device float4* wn4 = reinterpret_cast<const device float4*>(w_norm);
    device float4* nb4 = reinterpret_cast<device float4*>(norm_buf) + base4;
    device half4* h4 = reinterpret_cast<device half4*>(dst_h) + base4;
    const device float* gs = inject_g + ulong(t) * 4ul;
    float g0 = gs[0], g1 = gs[1], g2 = gs[2], g3 = gs[3];
    threadgroup float sm[4][8];
    float ss0 = 0.0f, ss1 = 0.0f, ss2 = 0.0f, ss3 = 0.0f;
    if (n4 <= 512) {
        float4 r0[2], r1[2], r2[2], r3[2];
        for (int k = 0, i = int(tid); i < n4; ++k, i += 256) {
            float4 dv = (p.flag == 2) ? float4(dh4[i]) : d4[i];
            float4 v0 = fma(float4(g0), dv, float4(st4[i]));
            float4 v1 = fma(float4(g1), dv, float4(st4[n4 + i]));
            float4 v2 = fma(float4(g2), dv, float4(st4[2 * n4 + i]));
            float4 v3 = fma(float4(g3), dv, float4(st4[3 * n4 + i]));
            st4[i] = half4(v0);
            st4[n4 + i] = half4(v1);
            st4[2 * n4 + i] = half4(v2);
            st4[3 * n4 + i] = half4(v3);
            r0[k] = v0; r1[k] = v1; r2[k] = v2; r3[k] = v3;
            ss0 += dot(v0, v0); ss1 += dot(v1, v1); ss2 += dot(v2, v2); ss3 += dot(v3, v3);
        }
        ss0 = simd_sum(ss0); ss1 = simd_sum(ss1); ss2 = simd_sum(ss2); ss3 = simd_sum(ss3);
        if (lane == 0u) { sm[0][sg] = ss0; sm[1][sg] = ss1; sm[2][sg] = ss2; sm[3][sg] = ss3; }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid < 4u) {
            float tot = (sm[tid][0] + sm[tid][1] + sm[tid][2] + sm[tid][3]) + (sm[tid][4] + sm[tid][5] + sm[tid][6] + sm[tid][7]);
            sm[tid][0] = rsqrt(tot / float(p.n_embd) + p.eps);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float inv0 = sm[0][0], inv1 = sm[1][0], inv2 = sm[2][0], inv3 = sm[3][0];
        if (p.write_q8 == 4) {
            float mx = 0.0f;
            for (int k = 0, i = int(tid); i < n4; ++k, i += 256) {
                float4 o0 = r0[k] * inv0 * wn4[i];
                float4 o1 = r1[k] * inv1 * wn4[n4 + i];
                float4 o2 = r2[k] * inv2 * wn4[2 * n4 + i];
                float4 o3 = r3[k] * inv3 * wn4[3 * n4 + i];
                r0[k] = o0; r1[k] = o1; r2[k] = o2; r3[k] = o3;
                float4 am = fmax(fmax(fabs(o0), fabs(o1)), fmax(fabs(o2), fabs(o3)));
                mx = fmax(mx, fmax(fmax(am.x, am.y), fmax(am.z, am.w)));
            }
            mx = simd_max(mx);
            if (lane == 0u) sm[0][sg] = mx;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (tid == 0u) {
                float rmx = fmax(fmax(fmax(sm[0][0], sm[0][1]), fmax(sm[0][2], sm[0][3])),
                                 fmax(fmax(sm[0][4], sm[0][5]), fmax(sm[0][6], sm[0][7])));
                sm[0][0] = (rmx > 1e-8f) ? (127.0f / rmx) : 0.0f;
                dst_sx[t] = rmx * (1.0f / 127.0f);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            float inv_q = sm[0][0];
            device char4* i8_4 = reinterpret_cast<device char4*>(dst_i8) + base4;
            for (int k = 0, i = int(tid); i < n4; ++k, i += 256) {
                i8_4[i] = char4(clamp(rint(r0[k] * inv_q), -127.0f, 127.0f));
                i8_4[n4 + i] = char4(clamp(rint(r1[k] * inv_q), -127.0f, 127.0f));
                i8_4[2 * n4 + i] = char4(clamp(rint(r2[k] * inv_q), -127.0f, 127.0f));
                i8_4[3 * n4 + i] = char4(clamp(rint(r3[k] * inv_q), -127.0f, 127.0f));
            }
            return;
        }
        for (int k = 0, i = int(tid); i < n4; ++k, i += 256) {
            float4 o0 = r0[k] * inv0 * wn4[i];
            float4 o1 = r1[k] * inv1 * wn4[n4 + i];
            float4 o2 = r2[k] * inv2 * wn4[2 * n4 + i];
            float4 o3 = r3[k] * inv3 * wn4[3 * n4 + i];
            if (p.write_q8 != 3) {
                nb4[i] = o0; nb4[n4 + i] = o1; nb4[2 * n4 + i] = o2; nb4[3 * n4 + i] = o3;
            }
            if (p.write_q8 >= 2) {
                h4[i] = half4(o0); h4[n4 + i] = half4(o1); h4[2 * n4 + i] = half4(o2); h4[3 * n4 + i] = half4(o3);
            }
        }
        return;
    }
    for (int i = int(tid); i < n4; i += 256) {
        float4 dv = d4[i];
        float4 v0 = fma(float4(g0), dv, float4(st4[i]));
        float4 v1 = fma(float4(g1), dv, float4(st4[n4 + i]));
        float4 v2 = fma(float4(g2), dv, float4(st4[2 * n4 + i]));
        float4 v3 = fma(float4(g3), dv, float4(st4[3 * n4 + i]));
        st4[i] = half4(v0); st4[n4 + i] = half4(v1); st4[2 * n4 + i] = half4(v2); st4[3 * n4 + i] = half4(v3);
        ss0 += dot(v0, v0); ss1 += dot(v1, v1); ss2 += dot(v2, v2); ss3 += dot(v3, v3);
    }
    ss0 = simd_sum(ss0); ss1 = simd_sum(ss1); ss2 = simd_sum(ss2); ss3 = simd_sum(ss3);
    if (lane == 0u) { sm[0][sg] = ss0; sm[1][sg] = ss1; sm[2][sg] = ss2; sm[3][sg] = ss3; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid < 4u) {
        float tot = (sm[tid][0] + sm[tid][1] + sm[tid][2] + sm[tid][3]) + (sm[tid][4] + sm[tid][5] + sm[tid][6] + sm[tid][7]);
        sm[tid][0] = rsqrt(tot / float(p.n_embd) + p.eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float inv0 = sm[0][0], inv1 = sm[1][0], inv2 = sm[2][0], inv3 = sm[3][0];
    for (int i = int(tid); i < n4; i += 256) {
        float4 o0 = float4(st4[i]) * inv0 * wn4[i];
        float4 o1 = float4(st4[n4 + i]) * inv1 * wn4[n4 + i];
        float4 o2 = float4(st4[2 * n4 + i]) * inv2 * wn4[2 * n4 + i];
        float4 o3 = float4(st4[3 * n4 + i]) * inv3 * wn4[3 * n4 + i];
        if (p.write_q8 != 3) {
            nb4[i] = o0; nb4[n4 + i] = o1; nb4[2 * n4 + i] = o2; nb4[3 * n4 + i] = o3;
        }
        if (p.write_q8 >= 2) {
            h4[i] = half4(o0); h4[n4 + i] = half4(o1); h4[2 * n4 + i] = half4(o2); h4[3 * n4 + i] = half4(o3);
        }
    }
}

kernel void mtl_llm_shared_gate_res_hc4_inject_group_rmsnorm_q8_sh(
    const device float* norm_in [[buffer(0)]],
    const device float* gate_w [[buffer(1)]],
    const device float* sh_out [[buffer(2)]],
    const device float* moe_accum [[buffer(3)]],
    device half* streams_h [[buffer(4)]],
    const device float* inject_g [[buffer(5)]],
    const device float* w_next [[buffer(6)]],
    device float* next_norm_buf [[buffer(7)]],
    device half* dst_h [[buffer(8)]],
    device int8_t* dst_i8 [[buffer(9)]],
    device float* dst_sx [[buffer(10)]],
    constant HcFusedParams& p [[buffer(11)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    int t = int(tgid);
    if (t >= p.b_cnt) return;
    int n4 = p.n_embd >> 2;
    ulong t4 = ulong(t) * ulong(n4);
    ulong base4 = ulong(t) * ulong(4 * n4);
    const device float4* nr4 = reinterpret_cast<const device float4*>(norm_in) + t4;
    const device half4* nrh4 = reinterpret_cast<const device half4*>(norm_in) + t4;
    const device float4* gw4 = reinterpret_cast<const device float4*>(gate_w);
    const device float4* sh4 = reinterpret_cast<const device float4*>(sh_out) + t4;
    const device half4* shh4 = reinterpret_cast<const device half4*>(sh_out) + t4;
    const device float4* ma4 = reinterpret_cast<const device float4*>(moe_accum) + t4;
    device half4* st4 = reinterpret_cast<device half4*>(streams_h) + base4;
    const device float4* wn4 = reinterpret_cast<const device float4*>(w_next);
    device float4* nb4 = reinterpret_cast<device float4*>(next_norm_buf) + base4;
    device half4* h4 = reinterpret_cast<device half4*>(dst_h) + base4;
    threadgroup float sm[4][8];
    threadgroup float sm_gate[8];
    threadgroup float sm_sg;
    float gacc = 0.0f;
    if ((p.flag & 4) != 0) {
        for (int i = int(tid); i < n4; i += 256) gacc += dot(float4(nrh4[i]), gw4[i]);
    } else {
        for (int i = int(tid); i < n4; i += 256) gacc += dot(nr4[i], gw4[i]);
    }
    gacc = simd_sum(gacc);
    if (lane == 0u) sm_gate[sg] = gacc;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
        float tot = (sm_gate[0] + sm_gate[1] + sm_gate[2] + sm_gate[3]) + (sm_gate[4] + sm_gate[5] + sm_gate[6] + sm_gate[7]);
        sm_sg = 1.0f / (1.0f + exp(-tot));
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float sg_val = sm_sg;
    const device float* gs = inject_g + ulong(t) * 4ul;
    float g0 = gs[0], g1 = gs[1], g2 = gs[2], g3 = gs[3];
    float ss0 = 0.0f, ss1 = 0.0f, ss2 = 0.0f, ss3 = 0.0f;
    if (n4 <= 512) {
        float4 r0[2], r1[2], r2[2], r3[2];
        for (int k = 0, i = int(tid); i < n4; ++k, i += 256) {
            float4 sv = ((p.flag & 2) != 0) ? float4(shh4[i]) : sh4[i];
            float4 dv = fma(float4(sg_val), sv, ma4[i]);
            float4 v0 = fma(float4(g0), dv, float4(st4[i]));
            float4 v1 = fma(float4(g1), dv, float4(st4[n4 + i]));
            float4 v2 = fma(float4(g2), dv, float4(st4[2 * n4 + i]));
            float4 v3 = fma(float4(g3), dv, float4(st4[3 * n4 + i]));
            st4[i] = half4(v0); st4[n4 + i] = half4(v1); st4[2 * n4 + i] = half4(v2); st4[3 * n4 + i] = half4(v3);
            r0[k] = v0; r1[k] = v1; r2[k] = v2; r3[k] = v3;
            ss0 += dot(v0, v0); ss1 += dot(v1, v1); ss2 += dot(v2, v2); ss3 += dot(v3, v3);
        }
        ss0 = simd_sum(ss0); ss1 = simd_sum(ss1); ss2 = simd_sum(ss2); ss3 = simd_sum(ss3);
        if (lane == 0u) { sm[0][sg] = ss0; sm[1][sg] = ss1; sm[2][sg] = ss2; sm[3][sg] = ss3; }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid < 4u) {
            float tot = (sm[tid][0] + sm[tid][1] + sm[tid][2] + sm[tid][3]) + (sm[tid][4] + sm[tid][5] + sm[tid][6] + sm[tid][7]);
            sm[tid][0] = rsqrt(tot / float(p.n_embd) + p.eps);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float inv0 = sm[0][0], inv1 = sm[1][0], inv2 = sm[2][0], inv3 = sm[3][0];
        if (p.write_q8 == 4) {
            float mx = 0.0f;
            for (int k = 0, i = int(tid); i < n4; ++k, i += 256) {
                float4 o0 = r0[k] * inv0 * wn4[i];
                float4 o1 = r1[k] * inv1 * wn4[n4 + i];
                float4 o2 = r2[k] * inv2 * wn4[2 * n4 + i];
                float4 o3 = r3[k] * inv3 * wn4[3 * n4 + i];
                r0[k] = o0; r1[k] = o1; r2[k] = o2; r3[k] = o3;
                float4 am = fmax(fmax(fabs(o0), fabs(o1)), fmax(fabs(o2), fabs(o3)));
                mx = fmax(mx, fmax(fmax(am.x, am.y), fmax(am.z, am.w)));
            }
            mx = simd_max(mx);
            if (lane == 0u) sm[0][sg] = mx;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (tid == 0u) {
                float rmx = fmax(fmax(fmax(sm[0][0], sm[0][1]), fmax(sm[0][2], sm[0][3])),
                                 fmax(fmax(sm[0][4], sm[0][5]), fmax(sm[0][6], sm[0][7])));
                sm[0][0] = (rmx > 1e-8f) ? (127.0f / rmx) : 0.0f;
                dst_sx[t] = rmx * (1.0f / 127.0f);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            float inv_q = sm[0][0];
            device char4* i8_4 = reinterpret_cast<device char4*>(dst_i8) + base4;
            for (int k = 0, i = int(tid); i < n4; ++k, i += 256) {
                i8_4[i] = char4(clamp(rint(r0[k] * inv_q), -127.0f, 127.0f));
                i8_4[n4 + i] = char4(clamp(rint(r1[k] * inv_q), -127.0f, 127.0f));
                i8_4[2 * n4 + i] = char4(clamp(rint(r2[k] * inv_q), -127.0f, 127.0f));
                i8_4[3 * n4 + i] = char4(clamp(rint(r3[k] * inv_q), -127.0f, 127.0f));
            }
            return;
        }
        for (int k = 0, i = int(tid); i < n4; ++k, i += 256) {
            float4 o0 = r0[k] * inv0 * wn4[i];
            float4 o1 = r1[k] * inv1 * wn4[n4 + i];
            float4 o2 = r2[k] * inv2 * wn4[2 * n4 + i];
            float4 o3 = r3[k] * inv3 * wn4[3 * n4 + i];
            if (p.write_q8 != 3) {
                nb4[i] = o0; nb4[n4 + i] = o1; nb4[2 * n4 + i] = o2; nb4[3 * n4 + i] = o3;
            }
            if (p.write_q8 >= 2) {
                h4[i] = half4(o0); h4[n4 + i] = half4(o1); h4[2 * n4 + i] = half4(o2); h4[3 * n4 + i] = half4(o3);
            }
        }
        return;
    }
    for (int i = int(tid); i < n4; i += 256) {
        float4 dv = fma(float4(sg_val), sh4[i], ma4[i]);
        float4 v0 = fma(float4(g0), dv, float4(st4[i]));
        float4 v1 = fma(float4(g1), dv, float4(st4[n4 + i]));
        float4 v2 = fma(float4(g2), dv, float4(st4[2 * n4 + i]));
        float4 v3 = fma(float4(g3), dv, float4(st4[3 * n4 + i]));
        st4[i] = half4(v0); st4[n4 + i] = half4(v1); st4[2 * n4 + i] = half4(v2); st4[3 * n4 + i] = half4(v3);
        ss0 += dot(v0, v0); ss1 += dot(v1, v1); ss2 += dot(v2, v2); ss3 += dot(v3, v3);
    }
    ss0 = simd_sum(ss0); ss1 = simd_sum(ss1); ss2 = simd_sum(ss2); ss3 = simd_sum(ss3);
    if (lane == 0u) { sm[0][sg] = ss0; sm[1][sg] = ss1; sm[2][sg] = ss2; sm[3][sg] = ss3; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid < 4u) {
        float tot = (sm[tid][0] + sm[tid][1] + sm[tid][2] + sm[tid][3]) + (sm[tid][4] + sm[tid][5] + sm[tid][6] + sm[tid][7]);
        sm[tid][0] = rsqrt(tot / float(p.n_embd) + p.eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float inv0 = sm[0][0], inv1 = sm[1][0], inv2 = sm[2][0], inv3 = sm[3][0];
    for (int i = int(tid); i < n4; i += 256) {
        float4 o0 = float4(st4[i]) * inv0 * wn4[i];
        float4 o1 = float4(st4[n4 + i]) * inv1 * wn4[n4 + i];
        float4 o2 = float4(st4[2 * n4 + i]) * inv2 * wn4[2 * n4 + i];
        float4 o3 = float4(st4[3 * n4 + i]) * inv3 * wn4[3 * n4 + i];
        if (p.write_q8 != 3) {
            nb4[i] = o0; nb4[n4 + i] = o1; nb4[2 * n4 + i] = o2; nb4[3 * n4 + i] = o3;
        }
        if (p.write_q8 >= 2) {
            h4[i] = half4(o0); h4[n4 + i] = half4(o1); h4[2 * n4 + i] = half4(o2); h4[3 * n4 + i] = half4(o3);
        }
    }
}

kernel void mtl_llm_shared_gate_res_hc4_slots8_inject_group_rmsnorm_q8_sh(
    const device float* norm_in [[buffer(0)]],
    const device float* gate_w [[buffer(1)]],
    const device float* sh_out [[buffer(2)]],
    const device half* moe_slots [[buffer(3)]],
    device half* streams_h [[buffer(4)]],
    const device float* inject_g [[buffer(5)]],
    const device float* w_next [[buffer(6)]],
    device float* next_norm_buf [[buffer(7)]],
    device half* dst_h [[buffer(8)]],
    device int8_t* dst_i8 [[buffer(9)]],
    device float* dst_sx [[buffer(10)]],
    constant HcFusedParams& p [[buffer(11)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    int t = int(tgid);
    if (t >= p.b_cnt) return;
    int n4 = p.n_embd >> 2;
    ulong t4 = ulong(t) * ulong(n4);
    ulong base4 = ulong(t) * ulong(4 * n4);
    const device float4* nr4 = reinterpret_cast<const device float4*>(norm_in) + t4;
    const device half4* nrh4 = reinterpret_cast<const device half4*>(norm_in) + t4;
    const device float4* gw4 = reinterpret_cast<const device float4*>(gate_w);
    const device float4* sh4 = reinterpret_cast<const device float4*>(sh_out) + t4;
    const device half4* shh4 = reinterpret_cast<const device half4*>(sh_out) + t4;
    const device half4* sl4 = reinterpret_cast<const device half4*>(moe_slots) + ulong(t) * 8ul * ulong(n4);
    device half4* st4 = reinterpret_cast<device half4*>(streams_h) + base4;
    const device float4* wn4 = reinterpret_cast<const device float4*>(w_next);
    device float4* nb4 = reinterpret_cast<device float4*>(next_norm_buf) + base4;
    device half4* h4 = reinterpret_cast<device half4*>(dst_h) + base4;
    threadgroup float sm[4][8];
    threadgroup float sm_gate[8];
    threadgroup float sm_sg;
    float gacc = 0.0f;
    if ((p.flag & 4) != 0) {
        for (int i = int(tid); i < n4; i += 256) gacc += dot(float4(nrh4[i]), gw4[i]);
    } else {
        for (int i = int(tid); i < n4; i += 256) gacc += dot(nr4[i], gw4[i]);
    }
    gacc = simd_sum(gacc);
    if (lane == 0u) sm_gate[sg] = gacc;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
        float tot = (sm_gate[0] + sm_gate[1] + sm_gate[2] + sm_gate[3]) + (sm_gate[4] + sm_gate[5] + sm_gate[6] + sm_gate[7]);
        sm_sg = 1.0f / (1.0f + exp(-tot));
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float sg_val = sm_sg;
    const device float* gs = inject_g + ulong(t) * 4ul;
    float g0 = gs[0], g1 = gs[1], g2 = gs[2], g3 = gs[3];
    float ss0 = 0.0f, ss1 = 0.0f, ss2 = 0.0f, ss3 = 0.0f;
    if (n4 <= 512) {
        float4 r0[2], r1[2], r2[2], r3[2];
        for (int k = 0, i = int(tid); i < n4; ++k, i += 256) {
            float4 ma = float4(sl4[i]);
            #pragma unroll
            for (int s = 1; s < 8; ++s) ma += float4(sl4[ulong(s) * ulong(n4) + ulong(i)]);
            float4 sv = ((p.flag & 2) != 0) ? float4(shh4[i]) : sh4[i];
            float4 dv = fma(float4(sg_val), sv, ma);
            float4 v0 = fma(float4(g0), dv, float4(st4[i]));
            float4 v1 = fma(float4(g1), dv, float4(st4[n4 + i]));
            float4 v2 = fma(float4(g2), dv, float4(st4[2 * n4 + i]));
            float4 v3 = fma(float4(g3), dv, float4(st4[3 * n4 + i]));
            st4[i] = half4(v0); st4[n4 + i] = half4(v1); st4[2 * n4 + i] = half4(v2); st4[3 * n4 + i] = half4(v3);
            r0[k] = v0; r1[k] = v1; r2[k] = v2; r3[k] = v3;
            ss0 += dot(v0, v0); ss1 += dot(v1, v1); ss2 += dot(v2, v2); ss3 += dot(v3, v3);
        }
        ss0 = simd_sum(ss0); ss1 = simd_sum(ss1); ss2 = simd_sum(ss2); ss3 = simd_sum(ss3);
        if (lane == 0u) { sm[0][sg] = ss0; sm[1][sg] = ss1; sm[2][sg] = ss2; sm[3][sg] = ss3; }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid < 4u) {
            float tot = (sm[tid][0] + sm[tid][1] + sm[tid][2] + sm[tid][3]) + (sm[tid][4] + sm[tid][5] + sm[tid][6] + sm[tid][7]);
            sm[tid][0] = rsqrt(tot / float(p.n_embd) + p.eps);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float inv0 = sm[0][0], inv1 = sm[1][0], inv2 = sm[2][0], inv3 = sm[3][0];
        if (p.write_q8 == 4) {
            float mx = 0.0f;
            for (int k = 0, i = int(tid); i < n4; ++k, i += 256) {
                float4 o0 = r0[k] * inv0 * wn4[i];
                float4 o1 = r1[k] * inv1 * wn4[n4 + i];
                float4 o2 = r2[k] * inv2 * wn4[2 * n4 + i];
                float4 o3 = r3[k] * inv3 * wn4[3 * n4 + i];
                r0[k] = o0; r1[k] = o1; r2[k] = o2; r3[k] = o3;
                float4 am = fmax(fmax(fabs(o0), fabs(o1)), fmax(fabs(o2), fabs(o3)));
                mx = fmax(mx, fmax(fmax(am.x, am.y), fmax(am.z, am.w)));
            }
            mx = simd_max(mx);
            if (lane == 0u) sm[0][sg] = mx;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (tid == 0u) {
                float rmx = fmax(fmax(fmax(sm[0][0], sm[0][1]), fmax(sm[0][2], sm[0][3])),
                                 fmax(fmax(sm[0][4], sm[0][5]), fmax(sm[0][6], sm[0][7])));
                sm[0][0] = (rmx > 1e-8f) ? (127.0f / rmx) : 0.0f;
                dst_sx[t] = rmx * (1.0f / 127.0f);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            float inv_q = sm[0][0];
            device char4* i8_4 = reinterpret_cast<device char4*>(dst_i8) + base4;
            for (int k = 0, i = int(tid); i < n4; ++k, i += 256) {
                i8_4[i] = char4(clamp(rint(r0[k] * inv_q), -127.0f, 127.0f));
                i8_4[n4 + i] = char4(clamp(rint(r1[k] * inv_q), -127.0f, 127.0f));
                i8_4[2 * n4 + i] = char4(clamp(rint(r2[k] * inv_q), -127.0f, 127.0f));
                i8_4[3 * n4 + i] = char4(clamp(rint(r3[k] * inv_q), -127.0f, 127.0f));
            }
            return;
        }
        for (int k = 0, i = int(tid); i < n4; ++k, i += 256) {
            float4 o0 = r0[k] * inv0 * wn4[i];
            float4 o1 = r1[k] * inv1 * wn4[n4 + i];
            float4 o2 = r2[k] * inv2 * wn4[2 * n4 + i];
            float4 o3 = r3[k] * inv3 * wn4[3 * n4 + i];
            if (p.write_q8 != 3) {
                nb4[i] = o0; nb4[n4 + i] = o1; nb4[2 * n4 + i] = o2; nb4[3 * n4 + i] = o3;
            }
            if (p.write_q8 >= 2) {
                h4[i] = half4(o0); h4[n4 + i] = half4(o1); h4[2 * n4 + i] = half4(o2); h4[3 * n4 + i] = half4(o3);
            }
        }
        return;
    }
}

kernel void mtl_llm_shared_gate_res_hc4_inject_group_rmsnorm_q8(
    const device float* norm_in [[buffer(0)]],
    const device float* gate_w [[buffer(1)]],
    const device float* sh_out [[buffer(2)]],
    const device float* moe_accum [[buffer(3)]],
    device float* streams [[buffer(4)]],
    const device float* inject_g [[buffer(5)]],
    const device float* w_next [[buffer(6)]],
    device float* next_norm_buf [[buffer(7)]],
    device half* dst_h [[buffer(8)]],
    constant HcFusedParams& p [[buffer(9)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    int t = int(tgid);
    if (t >= p.b_cnt) return;
    int n4 = p.n_embd >> 2;
    ulong t4 = ulong(t) * ulong(n4);
    ulong base4 = ulong(t) * ulong(4 * n4);
    const device float4* nr4 = reinterpret_cast<const device float4*>(norm_in) + t4;
    const device float4* gw4 = reinterpret_cast<const device float4*>(gate_w);
    const device float4* sh4 = reinterpret_cast<const device float4*>(sh_out) + t4;
    const device half4* shh4 = reinterpret_cast<const device half4*>(sh_out) + t4;
    const device float4* ma4 = reinterpret_cast<const device float4*>(moe_accum) + t4;
    device float4* st4 = reinterpret_cast<device float4*>(streams) + base4;
    const device float4* wn4 = reinterpret_cast<const device float4*>(w_next);
    device float4* nb4 = reinterpret_cast<device float4*>(next_norm_buf) + base4;
    device half4* h4 = reinterpret_cast<device half4*>(dst_h) + base4;
    threadgroup float sm[4][8];
    threadgroup float sm_gate[8];
    threadgroup float sm_sg;
    float gacc = 0.0f;
    for (int i = int(tid); i < n4; i += 256) gacc += dot(nr4[i], gw4[i]);
    gacc = simd_sum(gacc);
    if (lane == 0u) sm_gate[sg] = gacc;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
        float tot = (sm_gate[0] + sm_gate[1] + sm_gate[2] + sm_gate[3]) + (sm_gate[4] + sm_gate[5] + sm_gate[6] + sm_gate[7]);
        sm_sg = 1.0f / (1.0f + exp(-tot));
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float sg_val = sm_sg;
    const device float* gs = inject_g + ulong(t) * 4ul;
    float g0 = gs[0], g1 = gs[1], g2 = gs[2], g3 = gs[3];
    float ss0 = 0.0f, ss1 = 0.0f, ss2 = 0.0f, ss3 = 0.0f;
    if (n4 <= 512) {
        float4 r0[2], r1[2], r2[2], r3[2];
        for (int k = 0, i = int(tid); i < n4; ++k, i += 256) {
            float4 sv = ((p.flag & 2) != 0) ? float4(shh4[i]) : sh4[i];
            float4 dv = fma(float4(sg_val), sv, ma4[i]);
            float4 v0 = fma(float4(g0), dv, st4[i]);
            float4 v1 = fma(float4(g1), dv, st4[n4 + i]);
            float4 v2 = fma(float4(g2), dv, st4[2 * n4 + i]);
            float4 v3 = fma(float4(g3), dv, st4[3 * n4 + i]);
            st4[i] = v0; st4[n4 + i] = v1; st4[2 * n4 + i] = v2; st4[3 * n4 + i] = v3;
            r0[k] = v0; r1[k] = v1; r2[k] = v2; r3[k] = v3;
            ss0 += dot(v0, v0); ss1 += dot(v1, v1); ss2 += dot(v2, v2); ss3 += dot(v3, v3);
        }
        ss0 = simd_sum(ss0); ss1 = simd_sum(ss1); ss2 = simd_sum(ss2); ss3 = simd_sum(ss3);
        if (lane == 0u) { sm[0][sg] = ss0; sm[1][sg] = ss1; sm[2][sg] = ss2; sm[3][sg] = ss3; }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid < 4u) {
            float tot = (sm[tid][0] + sm[tid][1] + sm[tid][2] + sm[tid][3]) + (sm[tid][4] + sm[tid][5] + sm[tid][6] + sm[tid][7]);
            sm[tid][0] = rsqrt(tot / float(p.n_embd) + p.eps);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float inv0 = sm[0][0], inv1 = sm[1][0], inv2 = sm[2][0], inv3 = sm[3][0];
        for (int k = 0, i = int(tid); i < n4; ++k, i += 256) {
            float4 o0 = r0[k] * inv0 * wn4[i];
            float4 o1 = r1[k] * inv1 * wn4[n4 + i];
            float4 o2 = r2[k] * inv2 * wn4[2 * n4 + i];
            float4 o3 = r3[k] * inv3 * wn4[3 * n4 + i];
            if (p.write_q8 != 3) {
                nb4[i] = o0; nb4[n4 + i] = o1; nb4[2 * n4 + i] = o2; nb4[3 * n4 + i] = o3;
            }
            if (p.write_q8 >= 2) {
                h4[i] = half4(o0); h4[n4 + i] = half4(o1); h4[2 * n4 + i] = half4(o2); h4[3 * n4 + i] = half4(o3);
            }
        }
        return;
    }
    for (int i = int(tid); i < n4; i += 256) {
        float4 dv = fma(float4(sg_val), sh4[i], ma4[i]);
        float4 v0 = fma(float4(g0), dv, st4[i]);
        float4 v1 = fma(float4(g1), dv, st4[n4 + i]);
        float4 v2 = fma(float4(g2), dv, st4[2 * n4 + i]);
        float4 v3 = fma(float4(g3), dv, st4[3 * n4 + i]);
        st4[i] = v0; st4[n4 + i] = v1; st4[2 * n4 + i] = v2; st4[3 * n4 + i] = v3;
        ss0 += dot(v0, v0); ss1 += dot(v1, v1); ss2 += dot(v2, v2); ss3 += dot(v3, v3);
    }
    ss0 = simd_sum(ss0); ss1 = simd_sum(ss1); ss2 = simd_sum(ss2); ss3 = simd_sum(ss3);
    if (lane == 0u) { sm[0][sg] = ss0; sm[1][sg] = ss1; sm[2][sg] = ss2; sm[3][sg] = ss3; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid < 4u) {
        float tot = (sm[tid][0] + sm[tid][1] + sm[tid][2] + sm[tid][3]) + (sm[tid][4] + sm[tid][5] + sm[tid][6] + sm[tid][7]);
        sm[tid][0] = rsqrt(tot / float(p.n_embd) + p.eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float inv0 = sm[0][0], inv1 = sm[1][0], inv2 = sm[2][0], inv3 = sm[3][0];
    for (int i = int(tid); i < n4; i += 256) {
        float4 o0 = st4[i] * inv0 * wn4[i];
        float4 o1 = st4[n4 + i] * inv1 * wn4[n4 + i];
        float4 o2 = st4[2 * n4 + i] * inv2 * wn4[2 * n4 + i];
        float4 o3 = st4[3 * n4 + i] * inv3 * wn4[3 * n4 + i];
        if (p.write_q8 != 3) {
            nb4[i] = o0; nb4[n4 + i] = o1; nb4[2 * n4 + i] = o2; nb4[3 * n4 + i] = o3;
        }
        if (p.write_q8 >= 2) {
            h4[i] = half4(o0); h4[n4 + i] = half4(o1); h4[2 * n4 + i] = half4(o2); h4[3 * n4 + i] = half4(o3);
        }
    }
}

kernel void mtl_llm_shared_gate_res_hc4_slots8_inject_group_rmsnorm_q8(
    const device float* norm_in [[buffer(0)]],
    const device float* gate_w [[buffer(1)]],
    const device float* sh_out [[buffer(2)]],
    const device half* moe_slots [[buffer(3)]],
    device float* streams [[buffer(4)]],
    const device float* inject_g [[buffer(5)]],
    const device float* w_next [[buffer(6)]],
    device float* next_norm_buf [[buffer(7)]],
    device half* dst_h [[buffer(8)]],
    constant HcFusedParams& p [[buffer(9)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    int t = int(tgid);
    if (t >= p.b_cnt) return;
    int n4 = p.n_embd >> 2;
    ulong t4 = ulong(t) * ulong(n4);
    ulong base4 = ulong(t) * ulong(4 * n4);
    const device float4* nr4 = reinterpret_cast<const device float4*>(norm_in) + t4;
    const device float4* gw4 = reinterpret_cast<const device float4*>(gate_w);
    const device float4* sh4 = reinterpret_cast<const device float4*>(sh_out) + t4;
    const device half4* shh4 = reinterpret_cast<const device half4*>(sh_out) + t4;
    const device half4* sl4 = reinterpret_cast<const device half4*>(moe_slots) + ulong(t) * 8ul * ulong(n4);
    device float4* st4 = reinterpret_cast<device float4*>(streams) + base4;
    const device float4* wn4 = reinterpret_cast<const device float4*>(w_next);
    device float4* nb4 = reinterpret_cast<device float4*>(next_norm_buf) + base4;
    device half4* h4 = reinterpret_cast<device half4*>(dst_h) + base4;
    threadgroup float sm[4][8];
    threadgroup float sm_gate[8];
    threadgroup float sm_sg;
    float gacc = 0.0f;
    for (int i = int(tid); i < n4; i += 256) gacc += dot(nr4[i], gw4[i]);
    gacc = simd_sum(gacc);
    if (lane == 0u) sm_gate[sg] = gacc;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
        float tot = (sm_gate[0] + sm_gate[1] + sm_gate[2] + sm_gate[3]) + (sm_gate[4] + sm_gate[5] + sm_gate[6] + sm_gate[7]);
        sm_sg = 1.0f / (1.0f + exp(-tot));
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float sg_val = sm_sg;
    const device float* gs = inject_g + ulong(t) * 4ul;
    float g0 = gs[0], g1 = gs[1], g2 = gs[2], g3 = gs[3];
    float ss0 = 0.0f, ss1 = 0.0f, ss2 = 0.0f, ss3 = 0.0f;
    float4 r0[2], r1[2], r2[2], r3[2];
    for (int k = 0, i = int(tid); i < n4; ++k, i += 256) {
        float4 ma = float4(sl4[i]);
        #pragma unroll
        for (int s = 1; s < 8; ++s) ma += float4(sl4[ulong(s) * ulong(n4) + ulong(i)]);
        float4 sv = ((p.flag & 2) != 0) ? float4(shh4[i]) : sh4[i];
        float4 dv = fma(float4(sg_val), sv, ma);
        float4 v0 = fma(float4(g0), dv, st4[i]);
        float4 v1 = fma(float4(g1), dv, st4[n4 + i]);
        float4 v2 = fma(float4(g2), dv, st4[2 * n4 + i]);
        float4 v3 = fma(float4(g3), dv, st4[3 * n4 + i]);
        st4[i] = v0; st4[n4 + i] = v1; st4[2 * n4 + i] = v2; st4[3 * n4 + i] = v3;
        r0[k] = v0; r1[k] = v1; r2[k] = v2; r3[k] = v3;
        ss0 += dot(v0, v0); ss1 += dot(v1, v1); ss2 += dot(v2, v2); ss3 += dot(v3, v3);
    }
    ss0 = simd_sum(ss0); ss1 = simd_sum(ss1); ss2 = simd_sum(ss2); ss3 = simd_sum(ss3);
    if (lane == 0u) { sm[0][sg] = ss0; sm[1][sg] = ss1; sm[2][sg] = ss2; sm[3][sg] = ss3; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid < 4u) {
        float tot = (sm[tid][0] + sm[tid][1] + sm[tid][2] + sm[tid][3]) + (sm[tid][4] + sm[tid][5] + sm[tid][6] + sm[tid][7]);
        sm[tid][0] = rsqrt(tot / float(p.n_embd) + p.eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float inv0 = sm[0][0], inv1 = sm[1][0], inv2 = sm[2][0], inv3 = sm[3][0];
    for (int k = 0, i = int(tid); i < n4; ++k, i += 256) {
        float4 o0 = r0[k] * inv0 * wn4[i];
        float4 o1 = r1[k] * inv1 * wn4[n4 + i];
        float4 o2 = r2[k] * inv2 * wn4[2 * n4 + i];
        float4 o3 = r3[k] * inv3 * wn4[3 * n4 + i];
        if (p.write_q8 != 3) {
            nb4[i] = o0; nb4[n4 + i] = o1; nb4[2 * n4 + i] = o2; nb4[3 * n4 + i] = o3;
        }
        if (p.write_q8 >= 2) {
            h4[i] = half4(o0); h4[n4 + i] = half4(o1); h4[2 * n4 + i] = half4(o2); h4[3 * n4 + i] = half4(o3);
        }
    }
}

struct MtlKvMulti8Params {
    int off[8];
    int len[8];
    int cap[8];
    int nb;
    int n_head;
    int n_head_kv;
    int dh;
    int rope_dim;
    float rope_theta;
    float eps;
    int neox;
    float norm_offset;
    int store_kv;
    int has_q_norm;
    int has_k_norm;
};

kernel void mtl_llm_qk_norm_rope_kv_multi8(
    device float* q [[buffer(0)]],
    device float* k [[buffer(1)]],
    const device float* v [[buffer(2)]],
    const device float* q_norm_w [[buffer(3)]],
    const device float* k_norm_w [[buffer(4)]],
    const device int* d_pos [[buffer(5)]],
    const device int* d_kv_pos [[buffer(6)]],
    device half* kc0 [[buffer(7)]],
    device half* kc1 [[buffer(8)]],
    device half* kc2 [[buffer(9)]],
    device half* kc3 [[buffer(10)]],
    device half* kc4 [[buffer(11)]],
    device half* kc5 [[buffer(12)]],
    device half* kc6 [[buffer(13)]],
    device half* kc7 [[buffer(14)]],
    device half* vc0 [[buffer(15)]],
    device half* vc1 [[buffer(16)]],
    device half* vc2 [[buffer(17)]],
    device half* vc3 [[buffer(18)]],
    device half* vc4 [[buffer(19)]],
    device half* vc5 [[buffer(20)]],
    device half* vc6 [[buffer(21)]],
    device half* vc7 [[buffer(22)]],
    constant MtlKvMulti8Params& p [[buffer(23)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_threadgroup]]
) {
    int h = int(tgid.x);
    int lt = int(tgid.y);
    int u = int(tgid.z);
    if (u >= p.nb || lt >= p.len[u]) return;
    int t = p.off[u] + lt;
    int pos = d_pos[t];
    int kv_pos = d_kv_pos[t];
    int max_ctx = p.cap[u];
    int half_r = p.rope_dim >> 1;
    threadgroup float sm_v[256];
    if (h < p.n_head) {
        device float* qh = q + (ulong(t) * ulong(p.n_head) + ulong(h)) * ulong(p.dh);
        float sq = 0.0f;
        for (int d = int(lane); d < p.dh; d += 32) {
            float val = qh[d];
            sm_v[d] = val;
            sq = fma(val, val, sq);
        }
        sq = simd_sum(sq);
        if (p.has_q_norm != 0) {
            float inv = rsqrt(sq / float(p.dh) + p.eps);
            for (int d = int(lane); d < p.dh; d += 32) sm_v[d] = sm_v[d] * inv * (q_norm_w[d] + p.norm_offset);
            simdgroup_barrier(mem_flags::mem_threadgroup);
        }
        if (p.neox == 2) {
            int half_dh = p.dh >> 1;
            for (int d = int(lane); d < p.dh; d += 32) qh[d] = sm_v[d];
            for (int i = int(lane); i < half_r; i += 32) {
                float ang = float(pos) * pow(p.rope_theta, -2.0f * float(i) / float(p.dh));
                float c = cos(ang), s = sin(ang);
                float x0 = sm_v[i], x1 = sm_v[i + half_dh];
                qh[i] = x0 * c - x1 * s;
                qh[i + half_dh] = x0 * s + x1 * c;
            }
        } else {
            for (int i = int(lane); i < half_r; i += 32) {
                float ang = float(pos) * pow(p.rope_theta, -2.0f * float(i) / float(p.rope_dim));
                float c = cos(ang), s = sin(ang);
                int i0 = p.neox ? i : (2 * i);
                int i1 = p.neox ? (i + half_r) : (2 * i + 1);
                float x0 = sm_v[i0], x1 = sm_v[i1];
                qh[i0] = x0 * c - x1 * s;
                qh[i1] = x0 * s + x1 * c;
            }
            for (int d = p.rope_dim + int(lane); d < p.dh; d += 32) qh[d] = sm_v[d];
        }
    } else {
        int kh_idx = h - p.n_head;
        if (kh_idx >= p.n_head_kv) return;
        device float* kh = k + (ulong(t) * ulong(p.n_head_kv) + ulong(kh_idx)) * ulong(p.dh);
        const device float* vh = v + (ulong(t) * ulong(p.n_head_kv) + ulong(kh_idx)) * ulong(p.dh);
        float sq = 0.0f;
        for (int d = int(lane); d < p.dh; d += 32) {
            float val = kh[d];
            sm_v[d] = val;
            sq = fma(val, val, sq);
        }
        sq = simd_sum(sq);
        if (p.has_k_norm != 0) {
            float inv = rsqrt(sq / float(p.dh) + p.eps);
            for (int d = int(lane); d < p.dh; d += 32) sm_v[d] = sm_v[d] * inv * (k_norm_w[d] + p.norm_offset);
            simdgroup_barrier(mem_flags::mem_threadgroup);
        }
        if (p.neox == 2) {
            int half_dh = p.dh >> 1;
            for (int d = int(lane); d < p.dh; d += 32) kh[d] = sm_v[d];
            for (int i = int(lane); i < half_r; i += 32) {
                float ang = float(pos) * pow(p.rope_theta, -2.0f * float(i) / float(p.dh));
                float c = cos(ang), s = sin(ang);
                float x0 = sm_v[i], x1 = sm_v[i + half_dh];
                float r0 = x0 * c - x1 * s, r1 = x0 * s + x1 * c;
                kh[i] = r0; kh[i + half_dh] = r1;
                sm_v[i] = r0; sm_v[i + half_dh] = r1;
            }
        } else {
            for (int i = int(lane); i < half_r; i += 32) {
                float ang = float(pos) * pow(p.rope_theta, -2.0f * float(i) / float(p.rope_dim));
                float c = cos(ang), s = sin(ang);
                int i0 = p.neox ? i : (2 * i);
                int i1 = p.neox ? (i + half_r) : (2 * i + 1);
                float x0 = sm_v[i0], x1 = sm_v[i1];
                float r0 = x0 * c - x1 * s, r1 = x0 * s + x1 * c;
                kh[i0] = r0; kh[i1] = r1;
                sm_v[i0] = r0; sm_v[i1] = r1;
            }
            for (int d = p.rope_dim + int(lane); d < p.dh; d += 32) kh[d] = sm_v[d];
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
        if (p.store_kv != 0 && kv_pos >= 0 && kv_pos < max_ctx) {
            device half* kcs[8] = {kc0, kc1, kc2, kc3, kc4, kc5, kc6, kc7};
            device half* vcs[8] = {vc0, vc1, vc2, vc3, vc4, vc5, vc6, vc7};
            device half* kc = kcs[u];
            device half* vc = vcs[u];
            ulong off = (ulong(kv_pos) * ulong(p.n_head_kv) + ulong(kh_idx)) * ulong(p.dh);
            for (int d = int(lane); d < p.dh; d += 32) {
                kc[off + ulong(d)] = half(sm_v[d]);
                vc[off + ulong(d)] = half(vh[d]);
            }
        }
    }
}

struct MtlGdnMulti8Params {
    int off[8];
    int len[8];
    int nb;
    int u_base;
    int conv_dim;
    int d_conv;
    int n_k_heads;
    int n_v_heads;
    int has_prev;
    int state_f16;
    float eps;
};

kernel void mtl_llm_gdn_conv_silu_chain_multi8_roll(
    const device float* prev_qkv_raw [[buffer(0)]],
    const device int* d_prev_offs [[buffer(1)]],
    const device int* d_prev_accs [[buffer(2)]],
    const device float* qkv_raw [[buffer(3)]],
    const device float* conv_w [[buffer(4)]],
    device float* qkv_out [[buffer(5)]],
    device float* c0 [[buffer(6)]],
    device float* c1 [[buffer(7)]],
    device float* c2 [[buffer(8)]],
    device float* c3 [[buffer(9)]],
    device float* c4 [[buffer(10)]],
    device float* c5 [[buffer(11)]],
    device float* c6 [[buffer(12)]],
    device float* c7 [[buffer(13)]],
    constant MtlGdnMulti8Params& p [[buffer(14)]],
    uint2 gid [[thread_position_in_grid]]
) {
    int c = int(gid.x);
    int u = int(gid.y);
    if (c >= p.conv_dim || u >= p.nb) return;
    int ku = p.len[u];
    if (ku <= 0) return;
    device float* cs_arr[8] = {c0, c1, c2, c3, c4, c5, c6, c7};
    device float* cs = cs_arr[u];
    int hist = p.d_conv - 1;
    float h0 = (p.has_prev != -2 && hist >= 1) ? cs[ulong(c)] : 0.0f;
    float h1 = (p.has_prev != -2 && hist >= 2) ? cs[ulong(p.conv_dim) + ulong(c)] : 0.0f;
    float h2 = (p.has_prev != -2 && hist >= 3) ? cs[ulong(p.conv_dim) * 2ul + ulong(c)] : 0.0f;
    int p_acc = (p.has_prev > 0) ? d_prev_accs[p.u_base + u] : 0;
    if (p_acc > 0) {
        const device float* pqr = prev_qkv_raw + ulong(d_prev_offs[p.u_base + u]) * ulong(p.conv_dim);
        for (int t = 0; t < p_acc; ++t) {
            float x = pqr[ulong(t) * ulong(p.conv_dim) + ulong(c)];
            h0 = h1; h1 = h2; h2 = x;
        }
        if (hist >= 1) cs[ulong(c)] = h0;
        if (hist >= 2) cs[ulong(p.conv_dim) + ulong(c)] = h1;
        if (hist >= 3) cs[ulong(p.conv_dim) * 2ul + ulong(c)] = h2;
    }
    const device float* qr = qkv_raw + ulong(p.off[u]) * ulong(p.conv_dim);
    device float* qo = qkv_out + ulong(p.off[u]) * ulong(p.conv_dim);
    const device float* wc = conv_w + ulong(c) * ulong(p.d_conv);
    float w0 = wc[0];
    float w1 = (p.d_conv > 1) ? wc[1] : 0.0f;
    float w2 = (p.d_conv > 2) ? wc[2] : 0.0f;
    float w3 = (p.d_conv > 3) ? wc[3] : 0.0f;
    for (int t = 0; t < ku; ++t) {
        float x = qr[ulong(t) * ulong(p.conv_dim) + ulong(c)];
        float acc = (p.d_conv == 4) ? fma(h0, w0, fma(h1, w1, fma(h2, w2, x * w3))) : (x * w0);
        qo[ulong(t) * ulong(p.conv_dim) + ulong(c)] = acc / (1.0f + exp(-acc));
        h0 = h1; h1 = h2; h2 = x;
    }
    if (p.has_prev < 0) {
        if (hist >= 1) cs[ulong(c)] = h0;
        if (hist >= 2) cs[ulong(p.conv_dim) + ulong(c)] = h1;
        if (hist >= 3) cs[ulong(p.conv_dim) * 2ul + ulong(c)] = h2;
    }
}

inline float4 mtl_gdn_load4_f16(const device float* base, ulong elem_off, uint lane) {
    const device half4* p = reinterpret_cast<const device half4*>(reinterpret_cast<const device half*>(base) + elem_off);
    return float4(p[lane]);
}

inline void mtl_gdn_store4_f16(device float* base, ulong elem_off, uint lane, float4 v) {
    device half4* p = reinterpret_cast<device half4*>(reinterpret_cast<device half*>(base) + elem_off);
    p[lane] = half4(v);
}

kernel void mtl_llm_gdn_recur_chain_multi8_roll_128(
    const device float* prev_qkv_conv [[buffer(0)]],
    const device float* prev_alpha [[buffer(1)]],
    const device float* prev_beta [[buffer(2)]],
    const device int* d_prev_offs [[buffer(3)]],
    const device int* d_prev_accs [[buffer(4)]],
    const device float* qkv_conv [[buffer(5)]],
    const device float* z [[buffer(6)]],
    const device float* alpha [[buffer(7)]],
    const device float* beta [[buffer(8)]],
    const device float* ssm_a [[buffer(9)]],
    const device float* ssm_dt [[buffer(10)]],
    const device float* ssm_norm [[buffer(11)]],
    device float* out [[buffer(12)]],
    device float* s0 [[buffer(13)]],
    device float* s1 [[buffer(14)]],
    device float* s2 [[buffer(15)]],
    device float* s3 [[buffer(16)]],
    device float* s4 [[buffer(17)]],
    device float* s5 [[buffer(18)]],
    device float* s6 [[buffer(19)]],
    device float* s7 [[buffer(20)]],
    constant MtlGdnMulti8Params& p [[buffer(21)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    int hv = int(tgid.x);
    int u = int(tgid.y);
    if (hv >= p.n_v_heads || u >= p.nb) return;
    int ku = p.len[u];
    if (ku <= 0) return;
    device float* ss_arr[8] = {s0, s1, s2, s3, s4, s5, s6, s7};
    device float* ssm_state = ss_arr[u];
    uint sg = tid >> 5;
    uint lane = tid & 31u;
    int row0 = int(sg) * 8;
    int nk = (p.n_k_heads < 0) ? -p.n_k_heads : p.n_k_heads;
    int hk = (p.n_k_heads < 0) ? (hv / (p.n_v_heads / nk)) : (hv % nk);
    int q_dim = nk * 128;
    int v_dim = p.n_v_heads * 128;
    int conv_dim = q_dim * 2 + v_dim;
    float aeps = fabs(p.eps);
    float sa = ssm_a[hv];
    float dt_b = ssm_dt[hv];
    int use_sig = (p.eps < 0.0f) ? 1 : 0;
    ulong h_off = ulong(hv) * 16384ul;
    threadgroup float4 sm_q[16][32];
    threadgroup float4 sm_k[16][32];
    threadgroup float sm_y[16][128];
    threadgroup float sm_sc[16][2];
    float4 wv_norm = reinterpret_cast<const device float4*>(ssm_norm)[lane];
    float4 sr[8];
    if (p.has_prev == -2) {
        for (int i = 0; i < 8; ++i) sr[i] = float4(0.0f);
    } else if ((p.state_f16 & 1) != 0) {
        for (int i = 0; i < 8; ++i) sr[i] = mtl_gdn_load4_f16(ssm_state, h_off + ulong(row0 + i) * 128ul, lane);
    } else {
        for (int i = 0; i < 8; ++i) sr[i] = reinterpret_cast<const device float4*>(ssm_state + h_off + ulong(row0 + i) * 128ul)[lane];
    }
    int p_acc = (p.has_prev > 0) ? d_prev_accs[p.u_base + u] : 0;
    if (p_acc > 0) {
        int p_off = d_prev_offs[p.u_base + u];
        const device float* pqkv = prev_qkv_conv + ulong(p_off) * ulong(conv_dim);
        const device float* pa_u = prev_alpha + ulong(p_off) * ulong(p.n_v_heads);
        const device float* pb_u = prev_beta + ulong(p_off) * ulong(p.n_v_heads);
        for (int p0 = 0; p0 < p_acc; p0 += 16) {
            int pblk = min(16, p_acc - p0);
            if (int(sg) < pblk) {
                int t = p0 + int(sg);
                const device float* qt = pqkv + ulong(t) * ulong(conv_dim);
                float4 kv = reinterpret_cast<const device float4*>(qt + ulong(q_dim) + ulong(hk) * 128ul)[lane];
                float inv_k = rsqrt(simd_sum(dot(kv, kv)) + aeps);
                sm_k[sg][lane] = kv * inv_k;
                if (lane == 0u) {
                    float a_in = pa_u[ulong(t) * ulong(p.n_v_heads) + ulong(hv)] + dt_b;
                    float sp = (a_in > 20.0f) ? a_in : log(1.0f + exp(a_in));
                    sm_sc[sg][0] = exp(sa * sp);
                    sm_sc[sg][1] = 1.0f / (1.0f + exp(-pb_u[ulong(t) * ulong(p.n_v_heads) + ulong(hv)]));
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            for (int j = 0; j < pblk; ++j) {
                const device float* qt = pqkv + ulong(p0 + j) * ulong(conv_dim);
                float4 kv = sm_k[j][lane];
                float decay = sm_sc[j][0], bv = sm_sc[j][1];
                const device float* vh = qt + ulong(q_dim * 2) + ulong(hv) * 128ul + ulong(row0);
                float4 vh0 = reinterpret_cast<const device float4*>(vh)[0];
                float4 vh1 = reinterpret_cast<const device float4*>(vh)[1];
                float v_arr[8] = {vh0.x, vh0.y, vh0.z, vh0.w, vh1.x, vh1.y, vh1.z, vh1.w};
                #pragma unroll
                for (int i = 0; i < 8; ++i) {
                    sr[i] *= decay;
                    float km = simd_sum(dot(sr[i], kv));
                    float di = (v_arr[i] - km) * bv;
                    sr[i] = fma(kv, float4(di), sr[i]);
                }
            }
            if (p0 + 16 < p_acc) threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        if ((p.state_f16 & 1) != 0) {
            for (int i = 0; i < 8; ++i) mtl_gdn_store4_f16(ssm_state, h_off + ulong(row0 + i) * 128ul, lane, sr[i]);
        } else {
            for (int i = 0; i < 8; ++i) reinterpret_cast<device float4*>(ssm_state + h_off + ulong(row0 + i) * 128ul)[lane] = sr[i];
        }
    }
    int off = p.off[u];
    const device float* qkv_u = qkv_conv + ulong(off) * ulong(conv_dim);
    const device float* z_u = z + ulong(off) * ulong(v_dim);
    const device float* a_u = alpha + ulong(off) * ulong(p.n_v_heads);
    const device float* b_u = beta + ulong(off) * ulong(p.n_v_heads);
    device float* out_u = out + ulong(off) * ulong(v_dim);
    device half* out_uh = reinterpret_cast<device half*>(out) + ulong(off) * ulong(v_dim);
    for (int t0 = 0; t0 < ku; t0 += 16) {
        int tblk = min(16, ku - t0);
        if (p_acc > 0 || t0 > 0) threadgroup_barrier(mem_flags::mem_threadgroup);
        if (int(sg) < tblk) {
            int t = t0 + int(sg);
            const device float* qt = qkv_u + ulong(t) * ulong(conv_dim);
            float4 qv = reinterpret_cast<const device float4*>(qt + ulong(hk) * 128ul)[lane];
            float inv_q = rsqrt(simd_sum(dot(qv, qv)) + aeps) * 0.08838834764831845f;
            sm_q[sg][lane] = qv * inv_q;
            float4 kv = reinterpret_cast<const device float4*>(qt + ulong(q_dim) + ulong(hk) * 128ul)[lane];
            float inv_k = rsqrt(simd_sum(dot(kv, kv)) + aeps);
            sm_k[sg][lane] = kv * inv_k;
            if (lane == 0u) {
                float a_in = a_u[ulong(t) * ulong(p.n_v_heads) + ulong(hv)] + dt_b;
                float sp = (a_in > 20.0f) ? a_in : log(1.0f + exp(a_in));
                sm_sc[sg][0] = exp(sa * sp);
                sm_sc[sg][1] = 1.0f / (1.0f + exp(-b_u[ulong(t) * ulong(p.n_v_heads) + ulong(hv)]));
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (int j = 0; j < tblk; ++j) {
            const device float* qt = qkv_u + ulong(t0 + j) * ulong(conv_dim);
            float4 qv = sm_q[j][lane], kv = sm_k[j][lane];
            float decay = sm_sc[j][0], bv = sm_sc[j][1];
            const device float* vh = qt + ulong(q_dim * 2) + ulong(hv) * 128ul + ulong(row0);
            float4 vh0 = reinterpret_cast<const device float4*>(vh)[0];
            float4 vh1 = reinterpret_cast<const device float4*>(vh)[1];
            float v_arr[8] = {vh0.x, vh0.y, vh0.z, vh0.w, vh1.x, vh1.y, vh1.z, vh1.w};
            float yv[8];
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                sr[i] *= decay;
                float km = simd_sum(dot(sr[i], kv));
                float di = (v_arr[i] - km) * bv;
                sr[i] = fma(kv, float4(di), sr[i]);
                yv[i] = simd_sum(dot(sr[i], qv));
            }
            if (lane == 0u) {
                reinterpret_cast<threadgroup float4*>(sm_y[j] + row0)[0] = float4(yv[0], yv[1], yv[2], yv[3]);
                reinterpret_cast<threadgroup float4*>(sm_y[j] + row0)[1] = float4(yv[4], yv[5], yv[6], yv[7]);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (int(sg) < tblk) {
            ulong base = (ulong(t0 + int(sg)) * ulong(p.n_v_heads) + ulong(hv)) * 128ul;
            float4 yo = reinterpret_cast<threadgroup float4*>(sm_y[sg])[lane];
            float inv = rsqrt(simd_sum(dot(yo, yo)) * (1.0f / 128.0f) + aeps);
            float4 zv = reinterpret_cast<const device float4*>(z_u + base)[lane];
            float4 gv = use_sig ? (float4(1.0f) / (float4(1.0f) + exp(-zv))) : (zv / (float4(1.0f) + exp(-zv)));
            float4 res = yo * inv * wv_norm * gv;
            if ((p.state_f16 & 2) != 0) {
                reinterpret_cast<device half4*>(out_uh + base)[lane] = half4(res);
            } else {
                reinterpret_cast<device float4*>(out_u + base)[lane] = res;
            }
        }
    }
    if (p.has_prev < 0) {
        if ((p.state_f16 & 1) != 0) {
            for (int i = 0; i < 8; ++i) mtl_gdn_store4_f16(ssm_state, h_off + ulong(row0 + i) * 128ul, lane, sr[i]);
        } else {
            for (int i = 0; i < 8; ++i) reinterpret_cast<device float4*>(ssm_state + h_off + ulong(row0 + i) * 128ul)[lane] = sr[i];
        }
    }
}

kernel void mtl_llm_gdn_recur_chain_multi8_roll_128_k4(
    const device float* prev_qkv_conv [[buffer(0)]],
    const device float* prev_alpha [[buffer(1)]],
    const device float* prev_beta [[buffer(2)]],
    const device int* d_prev_offs [[buffer(3)]],
    const device int* d_prev_accs [[buffer(4)]],
    const device float* qkv_conv [[buffer(5)]],
    const device float* z [[buffer(6)]],
    const device float* alpha [[buffer(7)]],
    const device float* beta [[buffer(8)]],
    const device float* ssm_a [[buffer(9)]],
    const device float* ssm_dt [[buffer(10)]],
    const device float* ssm_norm [[buffer(11)]],
    device float* out [[buffer(12)]],
    device float* s0 [[buffer(13)]],
    device float* s1 [[buffer(14)]],
    device float* s2 [[buffer(15)]],
    device float* s3 [[buffer(16)]],
    device float* s4 [[buffer(17)]],
    device float* s5 [[buffer(18)]],
    device float* s6 [[buffer(19)]],
    device float* s7 [[buffer(20)]],
    constant MtlGdnMulti8Params& p [[buffer(21)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    int hv = int(tgid.x);
    int u = int(tgid.y);
    if (hv >= p.n_v_heads || u >= p.nb) return;
    int ku = p.len[u];
    if (ku <= 0 || ku > 4) return;
    device float* ss_arr[8] = {s0, s1, s2, s3, s4, s5, s6, s7};
    device float* ssm_state = ss_arr[u];
    uint sg = tid >> 5;
    uint lane = tid & 31u;
    int nk = (p.n_k_heads < 0) ? -p.n_k_heads : p.n_k_heads;
    int hk = (p.n_k_heads < 0) ? (hv / (p.n_v_heads / nk)) : (hv % nk);
    int q_dim = nk * 128;
    int v_dim = p.n_v_heads * 128;
    int conv_dim = q_dim * 2 + v_dim;
    float aeps = fabs(p.eps);
    float sa = ssm_a[hv];
    float dt_b = ssm_dt[hv];
    int use_sig = (p.eps < 0.0f) ? 1 : 0;
    ulong h_off = ulong(hv) * 16384ul;

    threadgroup float4 sm_pk[4][32];
    threadgroup float4 sm_q[4][32];
    threadgroup float4 sm_k[4][32];
    threadgroup float sm_y[4][128];
    threadgroup float sm_psc[4][2];
    threadgroup float sm_sc[4][2];

    int p_acc = (p.has_prev > 0) ? d_prev_accs[p.u_base + u] : 0;
    int p_off = (p_acc > 0) ? d_prev_offs[p.u_base + u] : 0;
    const device float* pqkv = prev_qkv_conv + ulong(p_off) * ulong(conv_dim);
    const device float* pa_u = prev_alpha + ulong(p_off) * ulong(p.n_v_heads);
    const device float* pb_u = prev_beta + ulong(p_off) * ulong(p.n_v_heads);
    int p_rem = p_acc;
    int p_base = 0;
    if (p_rem > 4) {
        while (p_rem > 4) {
            if (int(sg) < 4) {
                int t = p_base + int(sg);
                const device float* qt = pqkv + ulong(t) * ulong(conv_dim);
                float4 kv = reinterpret_cast<const device float4*>(qt + ulong(q_dim) + ulong(hk) * 128ul)[lane];
                float inv_k = rsqrt(simd_sum(dot(kv, kv)) + aeps);
                sm_pk[sg][lane] = kv * inv_k;
                if (lane == 0u) {
                    float a_in = pa_u[ulong(t) * ulong(p.n_v_heads) + ulong(hv)] + dt_b;
                    float sp = (a_in > 20.0f) ? a_in : log(1.0f + exp(a_in));
                    sm_psc[sg][0] = exp(sa * sp);
                    sm_psc[sg][1] = 1.0f / (1.0f + exp(-pb_u[ulong(t) * ulong(p.n_v_heads) + ulong(hv)]));
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            for (int pass = 0; pass < 4; ++pass) {
                int row0 = pass * 32 + int(sg) * 4;
                float4 sr[4];
                if ((p.state_f16 & 1) != 0) {
                    #pragma unroll
                    for (int i = 0; i < 4; ++i) sr[i] = mtl_gdn_load4_f16(ssm_state, h_off + ulong(row0 + i) * 128ul, lane);
                } else {
                    #pragma unroll
                    for (int i = 0; i < 4; ++i) sr[i] = reinterpret_cast<const device float4*>(ssm_state + h_off + ulong(row0 + i) * 128ul)[lane];
                }
                for (int j = 0; j < 4; ++j) {
                    const device float* qt = pqkv + ulong(p_base + j) * ulong(conv_dim);
                    float4 kv = sm_pk[j][lane];
                    float decay = sm_psc[j][0], bv = sm_psc[j][1];
                    float4 vh = *reinterpret_cast<const device float4*>(qt + ulong(q_dim * 2) + ulong(hv) * 128ul + ulong(row0));
                    float va[4] = {vh.x, vh.y, vh.z, vh.w};
                    #pragma unroll
                    for (int i = 0; i < 4; ++i) {
                        sr[i] *= decay;
                        float km = simd_sum(dot(sr[i], kv));
                        sr[i] = fma(kv, float4((va[i] - km) * bv), sr[i]);
                    }
                }
                if ((p.state_f16 & 1) != 0) {
                    #pragma unroll
                    for (int i = 0; i < 4; ++i) mtl_gdn_store4_f16(ssm_state, h_off + ulong(row0 + i) * 128ul, lane, sr[i]);
                } else {
                    #pragma unroll
                    for (int i = 0; i < 4; ++i) reinterpret_cast<device float4*>(ssm_state + h_off + ulong(row0 + i) * 128ul)[lane] = sr[i];
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            p_base += 4;
            p_rem -= 4;
        }
    }

    int off = p.off[u];
    const device float* qkv_u = qkv_conv + ulong(off) * ulong(conv_dim);
    const device float* z_u = z + ulong(off) * ulong(v_dim);
    const device float* a_u = alpha + ulong(off) * ulong(p.n_v_heads);
    const device float* b_u = beta + ulong(off) * ulong(p.n_v_heads);
    device float* out_u = out + ulong(off) * ulong(v_dim);
    device half* out_uh = reinterpret_cast<device half*>(out) + ulong(off) * ulong(v_dim);

    if (int(sg) < p_rem) {
        int t = p_base + int(sg);
        const device float* qt = pqkv + ulong(t) * ulong(conv_dim);
        float4 kv = reinterpret_cast<const device float4*>(qt + ulong(q_dim) + ulong(hk) * 128ul)[lane];
        float inv_k = rsqrt(simd_sum(dot(kv, kv)) + aeps);
        sm_pk[sg][lane] = kv * inv_k;
        if (lane == 0u) {
            float a_in = pa_u[ulong(t) * ulong(p.n_v_heads) + ulong(hv)] + dt_b;
            float sp = (a_in > 20.0f) ? a_in : log(1.0f + exp(a_in));
            sm_psc[sg][0] = exp(sa * sp);
            sm_psc[sg][1] = 1.0f / (1.0f + exp(-pb_u[ulong(t) * ulong(p.n_v_heads) + ulong(hv)]));
        }
    } else if (sg >= 4u && int(sg - 4u) < ku) {
        int t = int(sg - 4u);
        const device float* qt = qkv_u + ulong(t) * ulong(conv_dim);
        float4 qv = reinterpret_cast<const device float4*>(qt + ulong(hk) * 128ul)[lane];
        float inv_q = rsqrt(simd_sum(dot(qv, qv)) + aeps) * 0.08838834764831845f;
        sm_q[t][lane] = qv * inv_q;
        float4 kv = reinterpret_cast<const device float4*>(qt + ulong(q_dim) + ulong(hk) * 128ul)[lane];
        float inv_k = rsqrt(simd_sum(dot(kv, kv)) + aeps);
        sm_k[t][lane] = kv * inv_k;
        if (lane == 0u) {
            float a_in = a_u[ulong(t) * ulong(p.n_v_heads) + ulong(hv)] + dt_b;
            float sp = (a_in > 20.0f) ? a_in : log(1.0f + exp(a_in));
            sm_sc[t][0] = exp(sa * sp);
            sm_sc[t][1] = 1.0f / (1.0f + exp(-b_u[ulong(t) * ulong(p.n_v_heads) + ulong(hv)]));
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (int pass = 0; pass < 4; ++pass) {
        int row0 = pass * 32 + int(sg) * 4;
        float4 sr0, sr1, sr2, sr3;
        if ((p.state_f16 & 1) != 0) {
            sr0 = mtl_gdn_load4_f16(ssm_state, h_off + ulong(row0 + 0) * 128ul, lane);
            sr1 = mtl_gdn_load4_f16(ssm_state, h_off + ulong(row0 + 1) * 128ul, lane);
            sr2 = mtl_gdn_load4_f16(ssm_state, h_off + ulong(row0 + 2) * 128ul, lane);
            sr3 = mtl_gdn_load4_f16(ssm_state, h_off + ulong(row0 + 3) * 128ul, lane);
        } else {
            sr0 = reinterpret_cast<const device float4*>(ssm_state + h_off + ulong(row0 + 0) * 128ul)[lane];
            sr1 = reinterpret_cast<const device float4*>(ssm_state + h_off + ulong(row0 + 1) * 128ul)[lane];
            sr2 = reinterpret_cast<const device float4*>(ssm_state + h_off + ulong(row0 + 2) * 128ul)[lane];
            sr3 = reinterpret_cast<const device float4*>(ssm_state + h_off + ulong(row0 + 3) * 128ul)[lane];
        }
        if (p_rem > 0) {
            for (int j = 0; j < p_rem; ++j) {
                const device float* qt = pqkv + ulong(p_base + j) * ulong(conv_dim);
                float4 kv = sm_pk[j][lane];
                float decay = sm_psc[j][0], bv = sm_psc[j][1];
                float4 vh = *reinterpret_cast<const device float4*>(qt + ulong(q_dim * 2) + ulong(hv) * 128ul + ulong(row0));
                float km0 = simd_sum(dot(sr0, kv));
                float km1 = simd_sum(dot(sr1, kv));
                float km2 = simd_sum(dot(sr2, kv));
                float km3 = simd_sum(dot(sr3, kv));
                sr0 = fma(kv, float4(fma(-decay, km0, vh.x) * bv), sr0 * decay);
                sr1 = fma(kv, float4(fma(-decay, km1, vh.y) * bv), sr1 * decay);
                sr2 = fma(kv, float4(fma(-decay, km2, vh.z) * bv), sr2 * decay);
                sr3 = fma(kv, float4(fma(-decay, km3, vh.w) * bv), sr3 * decay);
            }
            if ((p.state_f16 & 1) != 0) {
                mtl_gdn_store4_f16(ssm_state, h_off + ulong(row0 + 0) * 128ul, lane, sr0);
                mtl_gdn_store4_f16(ssm_state, h_off + ulong(row0 + 1) * 128ul, lane, sr1);
                mtl_gdn_store4_f16(ssm_state, h_off + ulong(row0 + 2) * 128ul, lane, sr2);
                mtl_gdn_store4_f16(ssm_state, h_off + ulong(row0 + 3) * 128ul, lane, sr3);
            } else {
                reinterpret_cast<device float4*>(ssm_state + h_off + ulong(row0 + 0) * 128ul)[lane] = sr0;
                reinterpret_cast<device float4*>(ssm_state + h_off + ulong(row0 + 1) * 128ul)[lane] = sr1;
                reinterpret_cast<device float4*>(ssm_state + h_off + ulong(row0 + 2) * 128ul)[lane] = sr2;
                reinterpret_cast<device float4*>(ssm_state + h_off + ulong(row0 + 3) * 128ul)[lane] = sr3;
            }
        }
        for (int j = 0; j < ku; ++j) {
            const device float* qt = qkv_u + ulong(j) * ulong(conv_dim);
            float4 qv = sm_q[j][lane], kv = sm_k[j][lane];
            float decay = sm_sc[j][0], bv = sm_sc[j][1];
            float4 vh = *reinterpret_cast<const device float4*>(qt + ulong(q_dim * 2) + ulong(hv) * 128ul + ulong(row0));
            sr0 *= decay; sr1 *= decay; sr2 *= decay; sr3 *= decay;
            float km0 = simd_sum(dot(sr0, kv));
            float km1 = simd_sum(dot(sr1, kv));
            float km2 = simd_sum(dot(sr2, kv));
            float km3 = simd_sum(dot(sr3, kv));
            sr0 = fma(kv, float4((vh.x - km0) * bv), sr0);
            sr1 = fma(kv, float4((vh.y - km1) * bv), sr1);
            sr2 = fma(kv, float4((vh.z - km2) * bv), sr2);
            sr3 = fma(kv, float4((vh.w - km3) * bv), sr3);
            float y0 = simd_sum(dot(sr0, qv));
            float y1 = simd_sum(dot(sr1, qv));
            float y2 = simd_sum(dot(sr2, qv));
            float y3 = simd_sum(dot(sr3, qv));
            if (lane == 0u) {
                *reinterpret_cast<threadgroup float4*>(sm_y[j] + row0) = float4(y0, y1, y2, y3);
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (int(sg) < ku) {
        ulong base = (ulong(sg) * ulong(p.n_v_heads) + ulong(hv)) * 128ul;
        float4 yo = reinterpret_cast<threadgroup float4*>(sm_y[sg])[lane];
        float inv = rsqrt(simd_sum(dot(yo, yo)) * (1.0f / 128.0f) + aeps);
        float4 zv = reinterpret_cast<const device float4*>(z_u + base)[lane];
        float4 wv_norm = reinterpret_cast<const device float4*>(ssm_norm)[lane];
        float4 gv = use_sig ? (float4(1.0f) / (float4(1.0f) + exp(-zv))) : (zv / (float4(1.0f) + exp(-zv)));
        float4 res = yo * inv * wv_norm * gv;
        if ((p.state_f16 & 2) != 0) {
            reinterpret_cast<device half4*>(out_uh + base)[lane] = half4(res);
        } else {
            reinterpret_cast<device float4*>(out_u + base)[lane] = res;
        }
    }
}

struct MtlGdnAllParams {
    device float* ptrs[256];
    ushort off[256];
    ushort len[256];
    int n_users;
    int conv_dim;
    int d_conv;
    int n_k_heads;
    int n_v_heads;
    int has_prev;
    int state_f16;
    float eps;
};

kernel void mtl_llm_gdn_conv_silu_chain_all_roll(
    const device float* prev_qkv_raw [[buffer(0)]],
    const device int* d_prev_offs [[buffer(1)]],
    const device int* d_prev_accs [[buffer(2)]],
    const device float* qkv_raw [[buffer(3)]],
    const device float* conv_w [[buffer(4)]],
    device float* qkv_out [[buffer(5)]],
    constant MtlGdnAllParams& p [[buffer(6)]],
    uint2 gid [[thread_position_in_grid]]
) {
    int c = int(gid.x);
    int u = int(gid.y);
    if (c >= p.conv_dim || u >= p.n_users) return;
    int ku = int(p.len[u]);
    if (ku <= 0) return;
    device float* cs = p.ptrs[u];
    int hist = p.d_conv - 1;
    float h0 = (p.has_prev != -2 && hist >= 1) ? cs[ulong(c)] : 0.0f;
    float h1 = (p.has_prev != -2 && hist >= 2) ? cs[ulong(p.conv_dim) + ulong(c)] : 0.0f;
    float h2 = (p.has_prev != -2 && hist >= 3) ? cs[ulong(p.conv_dim) * 2ul + ulong(c)] : 0.0f;
    int p_acc = (p.has_prev > 0) ? d_prev_accs[u] : 0;
    if (p_acc > 0) {
        const device float* pqr = prev_qkv_raw + ulong(d_prev_offs[u]) * ulong(p.conv_dim);
        for (int t = 0; t < p_acc; ++t) {
            float x = pqr[ulong(t) * ulong(p.conv_dim) + ulong(c)];
            h0 = h1; h1 = h2; h2 = x;
        }
        if (hist >= 1) cs[ulong(c)] = h0;
        if (hist >= 2) cs[ulong(p.conv_dim) + ulong(c)] = h1;
        if (hist >= 3) cs[ulong(p.conv_dim) * 2ul + ulong(c)] = h2;
    }
    const device float* qr = qkv_raw + ulong(p.off[u]) * ulong(p.conv_dim);
    device float* qo = qkv_out + ulong(p.off[u]) * ulong(p.conv_dim);
    const device float* wc = conv_w + ulong(c) * ulong(p.d_conv);
    float w0 = wc[0];
    float w1 = (p.d_conv > 1) ? wc[1] : 0.0f;
    float w2 = (p.d_conv > 2) ? wc[2] : 0.0f;
    float w3 = (p.d_conv > 3) ? wc[3] : 0.0f;
    for (int t = 0; t < ku; ++t) {
        float x = qr[ulong(t) * ulong(p.conv_dim) + ulong(c)];
        float acc = (p.d_conv == 4) ? fma(h0, w0, fma(h1, w1, fma(h2, w2, x * w3))) : (x * w0);
        qo[ulong(t) * ulong(p.conv_dim) + ulong(c)] = acc / (1.0f + exp(-acc));
        h0 = h1; h1 = h2; h2 = x;
    }
    if (p.has_prev < 0) {
        if (hist >= 1) cs[ulong(c)] = h0;
        if (hist >= 2) cs[ulong(p.conv_dim) + ulong(c)] = h1;
        if (hist >= 3) cs[ulong(p.conv_dim) * 2ul + ulong(c)] = h2;
    }
}

kernel void mtl_llm_gdn_recur_chain_all_roll_128_k4(
    const device float* prev_qkv_conv [[buffer(0)]],
    const device float* prev_alpha [[buffer(1)]],
    const device float* prev_beta [[buffer(2)]],
    const device int* d_prev_offs [[buffer(3)]],
    const device int* d_prev_accs [[buffer(4)]],
    const device float* qkv_conv [[buffer(5)]],
    const device float* z [[buffer(6)]],
    const device float* alpha [[buffer(7)]],
    const device float* beta [[buffer(8)]],
    const device float* ssm_a [[buffer(9)]],
    const device float* ssm_dt [[buffer(10)]],
    const device float* ssm_norm [[buffer(11)]],
    device float* out [[buffer(12)]],
    constant MtlGdnAllParams& p [[buffer(13)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    int hv = int(tgid.x);
    int u = int(tgid.y);
    if (hv >= p.n_v_heads || u >= p.n_users) return;
    int ku = int(p.len[u]);
    if (ku <= 0 || ku > 4) return;
    device float* ssm_state = p.ptrs[u];
    uint sg = tid >> 5;
    uint lane = tid & 31u;
    int nk = (p.n_k_heads < 0) ? -p.n_k_heads : p.n_k_heads;
    int hk = (p.n_k_heads < 0) ? (hv / (p.n_v_heads / nk)) : (hv % nk);
    int q_dim = nk * 128;
    int v_dim = p.n_v_heads * 128;
    int conv_dim = q_dim * 2 + v_dim;
    float aeps = fabs(p.eps);
    float sa = ssm_a[hv];
    float dt_b = ssm_dt[hv];
    int use_sig = (p.eps < 0.0f) ? 1 : 0;
    ulong h_off = ulong(hv) * 16384ul;

    threadgroup float4 sm_pk[4][32];
    threadgroup float4 sm_q[4][32];
    threadgroup float4 sm_k[4][32];
    threadgroup float sm_y[4][128];
    threadgroup float sm_psc[4][2];
    threadgroup float sm_sc[4][2];

    int p_acc = (p.has_prev > 0) ? d_prev_accs[u] : 0;
    int p_off = (p_acc > 0) ? d_prev_offs[u] : 0;
    const device float* pqkv = prev_qkv_conv + ulong(p_off) * ulong(conv_dim);
    const device float* pa_u = prev_alpha + ulong(p_off) * ulong(p.n_v_heads);
    const device float* pb_u = prev_beta + ulong(p_off) * ulong(p.n_v_heads);
    int p_rem = p_acc;
    int p_base = 0;
    if (p_rem > 4) {
        while (p_rem > 4) {
            if (int(sg) < 4) {
                int t = p_base + int(sg);
                const device float* qt = pqkv + ulong(t) * ulong(conv_dim);
                float4 kv = reinterpret_cast<const device float4*>(qt + ulong(q_dim) + ulong(hk) * 128ul)[lane];
                float inv_k = rsqrt(simd_sum(dot(kv, kv)) + aeps);
                sm_pk[sg][lane] = kv * inv_k;
                if (lane == 0u) {
                    float a_in = pa_u[ulong(t) * ulong(p.n_v_heads) + ulong(hv)] + dt_b;
                    float sp = (a_in > 20.0f) ? a_in : log(1.0f + exp(a_in));
                    sm_psc[sg][0] = exp(sa * sp);
                    sm_psc[sg][1] = 1.0f / (1.0f + exp(-pb_u[ulong(t) * ulong(p.n_v_heads) + ulong(hv)]));
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            for (int pass = 0; pass < 4; ++pass) {
                int row0 = pass * 32 + int(sg) * 4;
                float4 sr[4];
                if (p.state_f16 != 0) {
                    #pragma unroll
                    for (int i = 0; i < 4; ++i) sr[i] = mtl_gdn_load4_f16(ssm_state, h_off + ulong(row0 + i) * 128ul, lane);
                } else {
                    #pragma unroll
                    for (int i = 0; i < 4; ++i) sr[i] = reinterpret_cast<const device float4*>(ssm_state + h_off + ulong(row0 + i) * 128ul)[lane];
                }
                for (int j = 0; j < 4; ++j) {
                    const device float* qt = pqkv + ulong(p_base + j) * ulong(conv_dim);
                    float4 kv = sm_pk[j][lane];
                    float decay = sm_psc[j][0], bv = sm_psc[j][1];
                    float4 vh = *reinterpret_cast<const device float4*>(qt + ulong(q_dim * 2) + ulong(hv) * 128ul + ulong(row0));
                    float va[4] = {vh.x, vh.y, vh.z, vh.w};
                    #pragma unroll
                    for (int i = 0; i < 4; ++i) {
                        sr[i] *= decay;
                        float km = simd_sum(dot(sr[i], kv));
                        sr[i] = fma(kv, float4((va[i] - km) * bv), sr[i]);
                    }
                }
                if (p.state_f16 != 0) {
                    #pragma unroll
                    for (int i = 0; i < 4; ++i) mtl_gdn_store4_f16(ssm_state, h_off + ulong(row0 + i) * 128ul, lane, sr[i]);
                } else {
                    #pragma unroll
                    for (int i = 0; i < 4; ++i) reinterpret_cast<device float4*>(ssm_state + h_off + ulong(row0 + i) * 128ul)[lane] = sr[i];
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            p_base += 4;
            p_rem -= 4;
        }
    }

    int off = int(p.off[u]);
    const device float* qkv_u = qkv_conv + ulong(off) * ulong(conv_dim);
    const device float* z_u = z + ulong(off) * ulong(v_dim);
    const device float* a_u = alpha + ulong(off) * ulong(p.n_v_heads);
    const device float* b_u = beta + ulong(off) * ulong(p.n_v_heads);
    device float* out_u = out + ulong(off) * ulong(v_dim);

    if (int(sg) < p_rem) {
        int t = p_base + int(sg);
        const device float* qt = pqkv + ulong(t) * ulong(conv_dim);
        float4 kv = reinterpret_cast<const device float4*>(qt + ulong(q_dim) + ulong(hk) * 128ul)[lane];
        float inv_k = rsqrt(simd_sum(dot(kv, kv)) + aeps);
        sm_pk[sg][lane] = kv * inv_k;
        if (lane == 0u) {
            float a_in = pa_u[ulong(t) * ulong(p.n_v_heads) + ulong(hv)] + dt_b;
            float sp = (a_in > 20.0f) ? a_in : log(1.0f + exp(a_in));
            sm_psc[sg][0] = exp(sa * sp);
            sm_psc[sg][1] = 1.0f / (1.0f + exp(-pb_u[ulong(t) * ulong(p.n_v_heads) + ulong(hv)]));
        }
    } else if (sg >= 4u && int(sg - 4u) < ku) {
        int t = int(sg - 4u);
        const device float* qt = qkv_u + ulong(t) * ulong(conv_dim);
        float4 qv = reinterpret_cast<const device float4*>(qt + ulong(hk) * 128ul)[lane];
        float inv_q = rsqrt(simd_sum(dot(qv, qv)) + aeps) * 0.08838834764831845f;
        sm_q[t][lane] = qv * inv_q;
        float4 kv = reinterpret_cast<const device float4*>(qt + ulong(q_dim) + ulong(hk) * 128ul)[lane];
        float inv_k = rsqrt(simd_sum(dot(kv, kv)) + aeps);
        sm_k[t][lane] = kv * inv_k;
        if (lane == 0u) {
            float a_in = a_u[ulong(t) * ulong(p.n_v_heads) + ulong(hv)] + dt_b;
            float sp = (a_in > 20.0f) ? a_in : log(1.0f + exp(a_in));
            sm_sc[t][0] = exp(sa * sp);
            sm_sc[t][1] = 1.0f / (1.0f + exp(-b_u[ulong(t) * ulong(p.n_v_heads) + ulong(hv)]));
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (int pass = 0; pass < 4; ++pass) {
        int row0 = pass * 32 + int(sg) * 4;
        float4 sr0, sr1, sr2, sr3;
        if ((p.state_f16 & 1) != 0) {
            sr0 = mtl_gdn_load4_f16(ssm_state, h_off + ulong(row0 + 0) * 128ul, lane);
            sr1 = mtl_gdn_load4_f16(ssm_state, h_off + ulong(row0 + 1) * 128ul, lane);
            sr2 = mtl_gdn_load4_f16(ssm_state, h_off + ulong(row0 + 2) * 128ul, lane);
            sr3 = mtl_gdn_load4_f16(ssm_state, h_off + ulong(row0 + 3) * 128ul, lane);
        } else {
            sr0 = reinterpret_cast<const device float4*>(ssm_state + h_off + ulong(row0 + 0) * 128ul)[lane];
            sr1 = reinterpret_cast<const device float4*>(ssm_state + h_off + ulong(row0 + 1) * 128ul)[lane];
            sr2 = reinterpret_cast<const device float4*>(ssm_state + h_off + ulong(row0 + 2) * 128ul)[lane];
            sr3 = reinterpret_cast<const device float4*>(ssm_state + h_off + ulong(row0 + 3) * 128ul)[lane];
        }
        if (p_rem > 0) {
            for (int j = 0; j < p_rem; ++j) {
                const device float* qt = pqkv + ulong(p_base + j) * ulong(conv_dim);
                float4 kv = sm_pk[j][lane];
                float decay = sm_psc[j][0], bv = sm_psc[j][1];
                float4 vh = *reinterpret_cast<const device float4*>(qt + ulong(q_dim * 2) + ulong(hv) * 128ul + ulong(row0));
                float km0 = simd_sum(dot(sr0, kv));
                float km1 = simd_sum(dot(sr1, kv));
                float km2 = simd_sum(dot(sr2, kv));
                float km3 = simd_sum(dot(sr3, kv));
                sr0 = fma(kv, float4(fma(-decay, km0, vh.x) * bv), sr0 * decay);
                sr1 = fma(kv, float4(fma(-decay, km1, vh.y) * bv), sr1 * decay);
                sr2 = fma(kv, float4(fma(-decay, km2, vh.z) * bv), sr2 * decay);
                sr3 = fma(kv, float4(fma(-decay, km3, vh.w) * bv), sr3 * decay);
            }
            if ((p.state_f16 & 1) != 0) {
                mtl_gdn_store4_f16(ssm_state, h_off + ulong(row0 + 0) * 128ul, lane, sr0);
                mtl_gdn_store4_f16(ssm_state, h_off + ulong(row0 + 1) * 128ul, lane, sr1);
                mtl_gdn_store4_f16(ssm_state, h_off + ulong(row0 + 2) * 128ul, lane, sr2);
                mtl_gdn_store4_f16(ssm_state, h_off + ulong(row0 + 3) * 128ul, lane, sr3);
            } else {
                reinterpret_cast<device float4*>(ssm_state + h_off + ulong(row0 + 0) * 128ul)[lane] = sr0;
                reinterpret_cast<device float4*>(ssm_state + h_off + ulong(row0 + 1) * 128ul)[lane] = sr1;
                reinterpret_cast<device float4*>(ssm_state + h_off + ulong(row0 + 2) * 128ul)[lane] = sr2;
                reinterpret_cast<device float4*>(ssm_state + h_off + ulong(row0 + 3) * 128ul)[lane] = sr3;
            }
        }
        for (int j = 0; j < ku; ++j) {
            const device float* qt = qkv_u + ulong(j) * ulong(conv_dim);
            float4 qv = sm_q[j][lane], kv = sm_k[j][lane];
            float decay = sm_sc[j][0], bv = sm_sc[j][1];
            float4 vh = *reinterpret_cast<const device float4*>(qt + ulong(q_dim * 2) + ulong(hv) * 128ul + ulong(row0));
            sr0 *= decay; sr1 *= decay; sr2 *= decay; sr3 *= decay;
            float km0 = simd_sum(dot(sr0, kv));
            float km1 = simd_sum(dot(sr1, kv));
            float km2 = simd_sum(dot(sr2, kv));
            float km3 = simd_sum(dot(sr3, kv));
            sr0 = fma(kv, float4((vh.x - km0) * bv), sr0);
            sr1 = fma(kv, float4((vh.y - km1) * bv), sr1);
            sr2 = fma(kv, float4((vh.z - km2) * bv), sr2);
            sr3 = fma(kv, float4((vh.w - km3) * bv), sr3);
            float y0 = simd_sum(dot(sr0, qv));
            float y1 = simd_sum(dot(sr1, qv));
            float y2 = simd_sum(dot(sr2, qv));
            float y3 = simd_sum(dot(sr3, qv));
            if (lane == 0u) {
                *reinterpret_cast<threadgroup float4*>(sm_y[j] + row0) = float4(y0, y1, y2, y3);
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (int(sg) < ku) {
        ulong base = (ulong(sg) * ulong(p.n_v_heads) + ulong(hv)) * 128ul;
        float4 yo = reinterpret_cast<threadgroup float4*>(sm_y[sg])[lane];
        float inv = rsqrt(simd_sum(dot(yo, yo)) * (1.0f / 128.0f) + aeps);
        float4 zv = reinterpret_cast<const device float4*>(z_u + base)[lane];
        float4 wv_norm = reinterpret_cast<const device float4*>(ssm_norm)[lane];
        float4 gv = use_sig ? (float4(1.0f) / (float4(1.0f) + exp(-zv))) : (zv / (float4(1.0f) + exp(-zv)));
        reinterpret_cast<device float4*>(out_u + base)[lane] = yo * inv * wv_norm * gv;
    }
}

kernel void mtl_llm_gdn_recur_chain_all_roll_128_k8(
    const device float* prev_qkv_conv [[buffer(0)]],
    const device float* prev_alpha [[buffer(1)]],
    const device float* prev_beta [[buffer(2)]],
    const device int* d_prev_offs [[buffer(3)]],
    const device int* d_prev_accs [[buffer(4)]],
    const device float* qkv_conv [[buffer(5)]],
    const device float* z [[buffer(6)]],
    const device float* alpha [[buffer(7)]],
    const device float* beta [[buffer(8)]],
    const device float* ssm_a [[buffer(9)]],
    const device float* ssm_dt [[buffer(10)]],
    const device float* ssm_norm [[buffer(11)]],
    device float* out [[buffer(12)]],
    constant MtlGdnAllParams& p [[buffer(13)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    int hv = int(tgid.x);
    int u = int(tgid.y);
    if (hv >= p.n_v_heads || u >= p.n_users) return;
    int ku = int(p.len[u]);
    if (ku <= 0 || ku > 8) return;
    device float* ssm_state = p.ptrs[u];
    uint sg = tid >> 5;
    uint lane = tid & 31u;
    int nk = (p.n_k_heads < 0) ? -p.n_k_heads : p.n_k_heads;
    int hk = (p.n_k_heads < 0) ? (hv / (p.n_v_heads / nk)) : (hv % nk);
    int q_dim = nk * 128;
    int v_dim = p.n_v_heads * 128;
    int conv_dim = q_dim * 2 + v_dim;
    float aeps = fabs(p.eps);
    float sa = ssm_a[hv];
    float dt_b = ssm_dt[hv];
    int use_sig = (p.eps < 0.0f) ? 1 : 0;
    ulong h_off = ulong(hv) * 16384ul;

    threadgroup float4 sm_pk[8][32];
    threadgroup float4 sm_q[8][32];
    threadgroup float4 sm_k[8][32];
    threadgroup float sm_y[8][128];
    threadgroup float sm_psc[8][2];
    threadgroup float sm_sc[8][2];

    int p_acc = (p.has_prev > 0) ? d_prev_accs[u] : 0;
    int p_off = (p_acc > 0) ? d_prev_offs[u] : 0;
    const device float* pqkv = prev_qkv_conv + ulong(p_off) * ulong(conv_dim);
    const device float* pa_u = prev_alpha + ulong(p_off) * ulong(p.n_v_heads);
    const device float* pb_u = prev_beta + ulong(p_off) * ulong(p.n_v_heads);
    int p_rem = p_acc;
    int p_base = 0;
    while (p_rem > 8) {
        int t = p_base + int(sg);
        const device float* qt = pqkv + ulong(t) * ulong(conv_dim);
        float4 kv = reinterpret_cast<const device float4*>(qt + ulong(q_dim) + ulong(hk) * 128ul)[lane];
        float inv_k = rsqrt(simd_sum(dot(kv, kv)) + aeps);
        sm_pk[sg][lane] = kv * inv_k;
        if (lane == 0u) {
            float a_in = pa_u[ulong(t) * ulong(p.n_v_heads) + ulong(hv)] + dt_b;
            float sp = (a_in > 20.0f) ? a_in : log(1.0f + exp(a_in));
            sm_psc[sg][0] = exp(sa * sp);
            sm_psc[sg][1] = 1.0f / (1.0f + exp(-pb_u[ulong(t) * ulong(p.n_v_heads) + ulong(hv)]));
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (int pass = 0; pass < 4; ++pass) {
            int row0 = pass * 32 + int(sg) * 4;
            float4 sr0, sr1, sr2, sr3;
            if (p.state_f16 != 0) {
                sr0 = mtl_gdn_load4_f16(ssm_state, h_off + ulong(row0 + 0) * 128ul, lane);
                sr1 = mtl_gdn_load4_f16(ssm_state, h_off + ulong(row0 + 1) * 128ul, lane);
                sr2 = mtl_gdn_load4_f16(ssm_state, h_off + ulong(row0 + 2) * 128ul, lane);
                sr3 = mtl_gdn_load4_f16(ssm_state, h_off + ulong(row0 + 3) * 128ul, lane);
            } else {
                sr0 = reinterpret_cast<const device float4*>(ssm_state + h_off + ulong(row0 + 0) * 128ul)[lane];
                sr1 = reinterpret_cast<const device float4*>(ssm_state + h_off + ulong(row0 + 1) * 128ul)[lane];
                sr2 = reinterpret_cast<const device float4*>(ssm_state + h_off + ulong(row0 + 2) * 128ul)[lane];
                sr3 = reinterpret_cast<const device float4*>(ssm_state + h_off + ulong(row0 + 3) * 128ul)[lane];
            }
            for (int j = 0; j < 8; ++j) {
                const device float* qt2 = pqkv + ulong(p_base + j) * ulong(conv_dim);
                float4 kv2 = sm_pk[j][lane];
                float decay = sm_psc[j][0], bv = sm_psc[j][1];
                float4 vh = *reinterpret_cast<const device float4*>(qt2 + ulong(q_dim * 2) + ulong(hv) * 128ul + ulong(row0));
                float km0 = simd_sum(dot(sr0, kv2));
                float km1 = simd_sum(dot(sr1, kv2));
                float km2 = simd_sum(dot(sr2, kv2));
                float km3 = simd_sum(dot(sr3, kv2));
                sr0 = fma(kv2, float4(fma(-decay, km0, vh.x) * bv), sr0 * decay);
                sr1 = fma(kv2, float4(fma(-decay, km1, vh.y) * bv), sr1 * decay);
                sr2 = fma(kv2, float4(fma(-decay, km2, vh.z) * bv), sr2 * decay);
                sr3 = fma(kv2, float4(fma(-decay, km3, vh.w) * bv), sr3 * decay);
            }
            if (p.state_f16 != 0) {
                mtl_gdn_store4_f16(ssm_state, h_off + ulong(row0 + 0) * 128ul, lane, sr0);
                mtl_gdn_store4_f16(ssm_state, h_off + ulong(row0 + 1) * 128ul, lane, sr1);
                mtl_gdn_store4_f16(ssm_state, h_off + ulong(row0 + 2) * 128ul, lane, sr2);
                mtl_gdn_store4_f16(ssm_state, h_off + ulong(row0 + 3) * 128ul, lane, sr3);
            } else {
                reinterpret_cast<device float4*>(ssm_state + h_off + ulong(row0 + 0) * 128ul)[lane] = sr0;
                reinterpret_cast<device float4*>(ssm_state + h_off + ulong(row0 + 1) * 128ul)[lane] = sr1;
                reinterpret_cast<device float4*>(ssm_state + h_off + ulong(row0 + 2) * 128ul)[lane] = sr2;
                reinterpret_cast<device float4*>(ssm_state + h_off + ulong(row0 + 3) * 128ul)[lane] = sr3;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        p_base += 8;
        p_rem -= 8;
    }

    int off = int(p.off[u]);
    const device float* qkv_u = qkv_conv + ulong(off) * ulong(conv_dim);
    const device float* z_u = z + ulong(off) * ulong(v_dim);
    const device float* a_u = alpha + ulong(off) * ulong(p.n_v_heads);
    const device float* b_u = beta + ulong(off) * ulong(p.n_v_heads);
    device float* out_u = out + ulong(off) * ulong(v_dim);

    if (int(sg) < p_rem) {
        int t = p_base + int(sg);
        const device float* qt = pqkv + ulong(t) * ulong(conv_dim);
        float4 kv = reinterpret_cast<const device float4*>(qt + ulong(q_dim) + ulong(hk) * 128ul)[lane];
        float inv_k = rsqrt(simd_sum(dot(kv, kv)) + aeps);
        sm_pk[sg][lane] = kv * inv_k;
        if (lane == 0u) {
            float a_in = pa_u[ulong(t) * ulong(p.n_v_heads) + ulong(hv)] + dt_b;
            float sp = (a_in > 20.0f) ? a_in : log(1.0f + exp(a_in));
            sm_psc[sg][0] = exp(sa * sp);
            sm_psc[sg][1] = 1.0f / (1.0f + exp(-pb_u[ulong(t) * ulong(p.n_v_heads) + ulong(hv)]));
        }
    }
    if (int(sg) < ku) {
        int t = int(sg);
        const device float* qt = qkv_u + ulong(t) * ulong(conv_dim);
        float4 qv = reinterpret_cast<const device float4*>(qt + ulong(hk) * 128ul)[lane];
        float inv_q = rsqrt(simd_sum(dot(qv, qv)) + aeps) * 0.08838834764831845f;
        sm_q[t][lane] = qv * inv_q;
        float4 kv = reinterpret_cast<const device float4*>(qt + ulong(q_dim) + ulong(hk) * 128ul)[lane];
        float inv_k = rsqrt(simd_sum(dot(kv, kv)) + aeps);
        sm_k[t][lane] = kv * inv_k;
        if (lane == 0u) {
            float a_in = a_u[ulong(t) * ulong(p.n_v_heads) + ulong(hv)] + dt_b;
            float sp = (a_in > 20.0f) ? a_in : log(1.0f + exp(a_in));
            sm_sc[t][0] = exp(sa * sp);
            sm_sc[t][1] = 1.0f / (1.0f + exp(-b_u[ulong(t) * ulong(p.n_v_heads) + ulong(hv)]));
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (int pass = 0; pass < 4; ++pass) {
        int row0 = pass * 32 + int(sg) * 4;
        float4 sr0, sr1, sr2, sr3;
        if ((p.state_f16 & 1) != 0) {
            sr0 = mtl_gdn_load4_f16(ssm_state, h_off + ulong(row0 + 0) * 128ul, lane);
            sr1 = mtl_gdn_load4_f16(ssm_state, h_off + ulong(row0 + 1) * 128ul, lane);
            sr2 = mtl_gdn_load4_f16(ssm_state, h_off + ulong(row0 + 2) * 128ul, lane);
            sr3 = mtl_gdn_load4_f16(ssm_state, h_off + ulong(row0 + 3) * 128ul, lane);
        } else {
            sr0 = reinterpret_cast<const device float4*>(ssm_state + h_off + ulong(row0 + 0) * 128ul)[lane];
            sr1 = reinterpret_cast<const device float4*>(ssm_state + h_off + ulong(row0 + 1) * 128ul)[lane];
            sr2 = reinterpret_cast<const device float4*>(ssm_state + h_off + ulong(row0 + 2) * 128ul)[lane];
            sr3 = reinterpret_cast<const device float4*>(ssm_state + h_off + ulong(row0 + 3) * 128ul)[lane];
        }
        if (p_rem > 0) {
            for (int j = 0; j < p_rem; ++j) {
                const device float* qt = pqkv + ulong(p_base + j) * ulong(conv_dim);
                float4 kv = sm_pk[j][lane];
                float decay = sm_psc[j][0], bv = sm_psc[j][1];
                float4 vh = *reinterpret_cast<const device float4*>(qt + ulong(q_dim * 2) + ulong(hv) * 128ul + ulong(row0));
                float km0 = simd_sum(dot(sr0, kv));
                float km1 = simd_sum(dot(sr1, kv));
                float km2 = simd_sum(dot(sr2, kv));
                float km3 = simd_sum(dot(sr3, kv));
                sr0 = fma(kv, float4(fma(-decay, km0, vh.x) * bv), sr0 * decay);
                sr1 = fma(kv, float4(fma(-decay, km1, vh.y) * bv), sr1 * decay);
                sr2 = fma(kv, float4(fma(-decay, km2, vh.z) * bv), sr2 * decay);
                sr3 = fma(kv, float4(fma(-decay, km3, vh.w) * bv), sr3 * decay);
            }
            if ((p.state_f16 & 1) != 0) {
                mtl_gdn_store4_f16(ssm_state, h_off + ulong(row0 + 0) * 128ul, lane, sr0);
                mtl_gdn_store4_f16(ssm_state, h_off + ulong(row0 + 1) * 128ul, lane, sr1);
                mtl_gdn_store4_f16(ssm_state, h_off + ulong(row0 + 2) * 128ul, lane, sr2);
                mtl_gdn_store4_f16(ssm_state, h_off + ulong(row0 + 3) * 128ul, lane, sr3);
            } else {
                reinterpret_cast<device float4*>(ssm_state + h_off + ulong(row0 + 0) * 128ul)[lane] = sr0;
                reinterpret_cast<device float4*>(ssm_state + h_off + ulong(row0 + 1) * 128ul)[lane] = sr1;
                reinterpret_cast<device float4*>(ssm_state + h_off + ulong(row0 + 2) * 128ul)[lane] = sr2;
                reinterpret_cast<device float4*>(ssm_state + h_off + ulong(row0 + 3) * 128ul)[lane] = sr3;
            }
        }
        for (int j = 0; j < ku; ++j) {
            const device float* qt = qkv_u + ulong(j) * ulong(conv_dim);
            float4 qv = sm_q[j][lane], kv = sm_k[j][lane];
            float decay = sm_sc[j][0], bv = sm_sc[j][1];
            float4 vh = *reinterpret_cast<const device float4*>(qt + ulong(q_dim * 2) + ulong(hv) * 128ul + ulong(row0));
            sr0 *= decay; sr1 *= decay; sr2 *= decay; sr3 *= decay;
            float km0 = simd_sum(dot(sr0, kv));
            float km1 = simd_sum(dot(sr1, kv));
            float km2 = simd_sum(dot(sr2, kv));
            float km3 = simd_sum(dot(sr3, kv));
            sr0 = fma(kv, float4((vh.x - km0) * bv), sr0);
            sr1 = fma(kv, float4((vh.y - km1) * bv), sr1);
            sr2 = fma(kv, float4((vh.z - km2) * bv), sr2);
            sr3 = fma(kv, float4((vh.w - km3) * bv), sr3);
            float y0 = simd_sum(dot(sr0, qv));
            float y1 = simd_sum(dot(sr1, qv));
            float y2 = simd_sum(dot(sr2, qv));
            float y3 = simd_sum(dot(sr3, qv));
            if (lane == 0u) {
                *reinterpret_cast<threadgroup float4*>(sm_y[j] + row0) = float4(y0, y1, y2, y3);
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (int(sg) < ku) {
        ulong base = (ulong(sg) * ulong(p.n_v_heads) + ulong(hv)) * 128ul;
        float4 yo = reinterpret_cast<threadgroup float4*>(sm_y[sg])[lane];
        float inv = rsqrt(simd_sum(dot(yo, yo)) * (1.0f / 128.0f) + aeps);
        float4 zv = reinterpret_cast<const device float4*>(z_u + base)[lane];
        float4 wv_norm = reinterpret_cast<const device float4*>(ssm_norm)[lane];
        float4 gv = use_sig ? (float4(1.0f) / (float4(1.0f) + exp(-zv))) : (zv / (float4(1.0f) + exp(-zv)));
        reinterpret_cast<device float4*>(out_u + base)[lane] = yo * inv * wv_norm * gv;
    }
}

kernel void mtl_llm_gdn_recur_chain_all_roll_128(
    const device float* prev_qkv_conv [[buffer(0)]],
    const device float* prev_alpha [[buffer(1)]],
    const device float* prev_beta [[buffer(2)]],
    const device int* d_prev_offs [[buffer(3)]],
    const device int* d_prev_accs [[buffer(4)]],
    const device float* qkv_conv [[buffer(5)]],
    const device float* z [[buffer(6)]],
    const device float* alpha [[buffer(7)]],
    const device float* beta [[buffer(8)]],
    const device float* ssm_a [[buffer(9)]],
    const device float* ssm_dt [[buffer(10)]],
    const device float* ssm_norm [[buffer(11)]],
    device float* out [[buffer(12)]],
    constant MtlGdnAllParams& p [[buffer(13)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    int hv = int(tgid.x);
    int u = int(tgid.y);
    if (hv >= p.n_v_heads || u >= p.n_users) return;
    int ku = int(p.len[u]);
    if (ku <= 0) return;
    device float* ssm_state = p.ptrs[u];
    uint sg = tid >> 5;
    uint lane = tid & 31u;
    int row0 = int(sg) * 8;
    int nk = (p.n_k_heads < 0) ? -p.n_k_heads : p.n_k_heads;
    int hk = (p.n_k_heads < 0) ? (hv / (p.n_v_heads / nk)) : (hv % nk);
    int q_dim = nk * 128;
    int v_dim = p.n_v_heads * 128;
    int conv_dim = q_dim * 2 + v_dim;
    float aeps = fabs(p.eps);
    float sa = ssm_a[hv];
    float dt_b = ssm_dt[hv];
    int use_sig = (p.eps < 0.0f) ? 1 : 0;
    ulong h_off = ulong(hv) * 16384ul;
    threadgroup float4 sm_q[16][32];
    threadgroup float4 sm_k[16][32];
    threadgroup float sm_y[16][128];
    threadgroup float sm_sc[16][2];
    float4 wv_norm = reinterpret_cast<const device float4*>(ssm_norm)[lane];
    float4 sr[8];
    if (p.has_prev == -2) {
        for (int i = 0; i < 8; ++i) sr[i] = float4(0.0f);
    } else if (p.state_f16 != 0) {
        for (int i = 0; i < 8; ++i) sr[i] = mtl_gdn_load4_f16(ssm_state, h_off + ulong(row0 + i) * 128ul, lane);
    } else {
        for (int i = 0; i < 8; ++i) sr[i] = reinterpret_cast<const device float4*>(ssm_state + h_off + ulong(row0 + i) * 128ul)[lane];
    }
    int p_acc = (p.has_prev > 0) ? d_prev_accs[u] : 0;
    if (p_acc > 0) {
        int p_off = d_prev_offs[u];
        const device float* pqkv = prev_qkv_conv + ulong(p_off) * ulong(conv_dim);
        const device float* pa_u = prev_alpha + ulong(p_off) * ulong(p.n_v_heads);
        const device float* pb_u = prev_beta + ulong(p_off) * ulong(p.n_v_heads);
        for (int p0 = 0; p0 < p_acc; p0 += 16) {
            int pblk = min(16, p_acc - p0);
            if (int(sg) < pblk) {
                int t = p0 + int(sg);
                const device float* qt = pqkv + ulong(t) * ulong(conv_dim);
                float4 kv = reinterpret_cast<const device float4*>(qt + ulong(q_dim) + ulong(hk) * 128ul)[lane];
                float inv_k = rsqrt(simd_sum(dot(kv, kv)) + aeps);
                sm_k[sg][lane] = kv * inv_k;
                if (lane == 0u) {
                    float a_in = pa_u[ulong(t) * ulong(p.n_v_heads) + ulong(hv)] + dt_b;
                    float sp = (a_in > 20.0f) ? a_in : log(1.0f + exp(a_in));
                    sm_sc[sg][0] = exp(sa * sp);
                    sm_sc[sg][1] = 1.0f / (1.0f + exp(-pb_u[ulong(t) * ulong(p.n_v_heads) + ulong(hv)]));
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            for (int j = 0; j < pblk; ++j) {
                const device float* qt = pqkv + ulong(p0 + j) * ulong(conv_dim);
                float4 kv = sm_k[j][lane];
                float decay = sm_sc[j][0], bv = sm_sc[j][1];
                const device float* vh = qt + ulong(q_dim * 2) + ulong(hv) * 128ul + ulong(row0);
                float4 vh0 = reinterpret_cast<const device float4*>(vh)[0];
                float4 vh1 = reinterpret_cast<const device float4*>(vh)[1];
                float v_arr[8] = {vh0.x, vh0.y, vh0.z, vh0.w, vh1.x, vh1.y, vh1.z, vh1.w};
                #pragma unroll
                for (int i = 0; i < 8; ++i) {
                    sr[i] *= decay;
                    float km = simd_sum(dot(sr[i], kv));
                    sr[i] = fma(kv, float4((v_arr[i] - km) * bv), sr[i]);
                }
            }
            if (p0 + 16 < p_acc) threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        if (p.state_f16 != 0) {
            for (int i = 0; i < 8; ++i) mtl_gdn_store4_f16(ssm_state, h_off + ulong(row0 + i) * 128ul, lane, sr[i]);
        } else {
            for (int i = 0; i < 8; ++i) reinterpret_cast<device float4*>(ssm_state + h_off + ulong(row0 + i) * 128ul)[lane] = sr[i];
        }
    }
    int off = int(p.off[u]);
    const device float* qkv_u = qkv_conv + ulong(off) * ulong(conv_dim);
    const device float* z_u = z + ulong(off) * ulong(v_dim);
    const device float* a_u = alpha + ulong(off) * ulong(p.n_v_heads);
    const device float* b_u = beta + ulong(off) * ulong(p.n_v_heads);
    device float* out_u = out + ulong(off) * ulong(v_dim);
    for (int t0 = 0; t0 < ku; t0 += 16) {
        int tblk = min(16, ku - t0);
        if (p_acc > 0 || t0 > 0) threadgroup_barrier(mem_flags::mem_threadgroup);
        if (int(sg) < tblk) {
            int t = t0 + int(sg);
            const device float* qt = qkv_u + ulong(t) * ulong(conv_dim);
            float4 qv = reinterpret_cast<const device float4*>(qt + ulong(hk) * 128ul)[lane];
            float inv_q = rsqrt(simd_sum(dot(qv, qv)) + aeps) * 0.08838834764831845f;
            sm_q[sg][lane] = qv * inv_q;
            float4 kv = reinterpret_cast<const device float4*>(qt + ulong(q_dim) + ulong(hk) * 128ul)[lane];
            float inv_k = rsqrt(simd_sum(dot(kv, kv)) + aeps);
            sm_k[sg][lane] = kv * inv_k;
            if (lane == 0u) {
                float a_in = a_u[ulong(t) * ulong(p.n_v_heads) + ulong(hv)] + dt_b;
                float sp = (a_in > 20.0f) ? a_in : log(1.0f + exp(a_in));
                sm_sc[sg][0] = exp(sa * sp);
                sm_sc[sg][1] = 1.0f / (1.0f + exp(-b_u[ulong(t) * ulong(p.n_v_heads) + ulong(hv)]));
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (int j = 0; j < tblk; ++j) {
            const device float* qt = qkv_u + ulong(t0 + j) * ulong(conv_dim);
            float4 qv = sm_q[j][lane], kv = sm_k[j][lane];
            float decay = sm_sc[j][0], bv = sm_sc[j][1];
            const device float* vh = qt + ulong(q_dim * 2) + ulong(hv) * 128ul + ulong(row0);
            float4 vh0 = reinterpret_cast<const device float4*>(vh)[0];
            float4 vh1 = reinterpret_cast<const device float4*>(vh)[1];
            float v_arr[8] = {vh0.x, vh0.y, vh0.z, vh0.w, vh1.x, vh1.y, vh1.z, vh1.w};
            float yv[8];
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                sr[i] *= decay;
                float km = simd_sum(dot(sr[i], kv));
                sr[i] = fma(kv, float4((v_arr[i] - km) * bv), sr[i]);
                yv[i] = simd_sum(dot(sr[i], qv));
            }
            if (lane == 0u) {
                reinterpret_cast<threadgroup float4*>(sm_y[j] + row0)[0] = float4(yv[0], yv[1], yv[2], yv[3]);
                reinterpret_cast<threadgroup float4*>(sm_y[j] + row0)[1] = float4(yv[4], yv[5], yv[6], yv[7]);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (int(sg) < tblk) {
            ulong base = (ulong(t0 + int(sg)) * ulong(p.n_v_heads) + ulong(hv)) * 128ul;
            float4 yo = reinterpret_cast<threadgroup float4*>(sm_y[sg])[lane];
            float inv = rsqrt(simd_sum(dot(yo, yo)) * (1.0f / 128.0f) + aeps);
            float4 zv = reinterpret_cast<const device float4*>(z_u + base)[lane];
            float4 gv = use_sig ? (float4(1.0f) / (float4(1.0f) + exp(-zv))) : (zv / (float4(1.0f) + exp(-zv)));
            reinterpret_cast<device float4*>(out_u + base)[lane] = yo * inv * wv_norm * gv;
        }
    }
    if (p.has_prev < 0) {
        if (p.state_f16 != 0) {
            for (int i = 0; i < 8; ++i) mtl_gdn_store4_f16(ssm_state, h_off + ulong(row0 + i) * 128ul, lane, sr[i]);
        } else {
            for (int i = 0; i < 8; ++i) reinterpret_cast<device float4*>(ssm_state + h_off + ulong(row0 + i) * 128ul)[lane] = sr[i];
        }
    }
}

kernel void mtl_llm_gdn_commit_conv_multi8(
    const device float* qkv_raw [[buffer(0)]],
    device float* c0 [[buffer(1)]],
    device float* c1 [[buffer(2)]],
    device float* c2 [[buffer(3)]],
    device float* c3 [[buffer(4)]],
    device float* c4 [[buffer(5)]],
    device float* c5 [[buffer(6)]],
    device float* c6 [[buffer(7)]],
    device float* c7 [[buffer(8)]],
    constant MtlGdnMulti8Params& p [[buffer(9)]],
    uint2 gid [[thread_position_in_grid]]
) {
    int c = int(gid.x);
    int u = int(gid.y);
    if (c >= p.conv_dim || u >= p.nb) return;
    int acc = p.len[u];
    if (acc <= 0) return;
    device float* cs_arr[8] = {c0, c1, c2, c3, c4, c5, c6, c7};
    device float* cs = cs_arr[u];
    int hist = p.d_conv - 1;
    float h0 = (p.has_prev != -2 && hist >= 1) ? cs[ulong(c)] : 0.0f;
    float h1 = (p.has_prev != -2 && hist >= 2) ? cs[ulong(p.conv_dim) + ulong(c)] : 0.0f;
    float h2 = (p.has_prev != -2 && hist >= 3) ? cs[ulong(p.conv_dim) * 2ul + ulong(c)] : 0.0f;
    const device float* qr = qkv_raw + ulong(p.off[u]) * ulong(p.conv_dim);
    for (int t = 0; t < acc; ++t) {
        float x = qr[ulong(t) * ulong(p.conv_dim) + ulong(c)];
        h0 = h1; h1 = h2; h2 = x;
    }
    if (hist >= 1) cs[ulong(c)] = h0;
    if (hist >= 2) cs[ulong(p.conv_dim) + ulong(c)] = h1;
    if (hist >= 3) cs[ulong(p.conv_dim) * 2ul + ulong(c)] = h2;
}

kernel void mtl_llm_gdn_commit_ssm_multi8_128(
    const device float* qkv_conv [[buffer(0)]],
    const device float* alpha [[buffer(1)]],
    const device float* beta [[buffer(2)]],
    const device float* ssm_a [[buffer(3)]],
    const device float* ssm_dt [[buffer(4)]],
    device float* s0 [[buffer(5)]],
    device float* s1 [[buffer(6)]],
    device float* s2 [[buffer(7)]],
    device float* s3 [[buffer(8)]],
    device float* s4 [[buffer(9)]],
    device float* s5 [[buffer(10)]],
    device float* s6 [[buffer(11)]],
    device float* s7 [[buffer(12)]],
    constant MtlGdnMulti8Params& p [[buffer(13)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    int hv = int(tgid.x);
    int u = int(tgid.y);
    if (hv >= p.n_v_heads || u >= p.nb) return;
    int acc = p.len[u];
    if (acc <= 0) return;
    device float* ss_arr[8] = {s0, s1, s2, s3, s4, s5, s6, s7};
    device float* ssm_state = ss_arr[u];
    uint sg = tid >> 5;
    uint lane = tid & 31u;
    int row0 = int(sg) * 8;
    int nk = (p.n_k_heads < 0) ? -p.n_k_heads : p.n_k_heads;
    int hk = (p.n_k_heads < 0) ? (hv / (p.n_v_heads / nk)) : (hv % nk);
    int q_dim = nk * 128;
    int v_dim = p.n_v_heads * 128;
    int conv_dim = q_dim * 2 + v_dim;
    float aeps = fabs(p.eps);
    float sa = ssm_a[hv];
    float dt_b = ssm_dt[hv];
    ulong h_off = ulong(hv) * 16384ul;
    threadgroup float4 sm_k[32];
    threadgroup float sm_sc[2];
    float4 sr[8];
    if (p.has_prev == -2) {
        for (int i = 0; i < 8; ++i) sr[i] = float4(0.0f);
    } else if (p.state_f16 != 0) {
        for (int i = 0; i < 8; ++i) sr[i] = mtl_gdn_load4_f16(ssm_state, h_off + ulong(row0 + i) * 128ul, lane);
    } else {
        for (int i = 0; i < 8; ++i) sr[i] = reinterpret_cast<const device float4*>(ssm_state + h_off + ulong(row0 + i) * 128ul)[lane];
    }
    int off = p.off[u];
    const device float* pqkv = qkv_conv + ulong(off) * ulong(conv_dim);
    const device float* pa_u = alpha + ulong(off) * ulong(p.n_v_heads);
    const device float* pb_u = beta + ulong(off) * ulong(p.n_v_heads);
    for (int t = 0; t < acc; ++t) {
        const device float* qt = pqkv + ulong(t) * ulong(conv_dim);
        if (sg == 0u) {
            float4 kv = reinterpret_cast<const device float4*>(qt + ulong(q_dim) + ulong(hk) * 128ul)[lane];
            float inv_k = rsqrt(simd_sum(dot(kv, kv)) + aeps);
            sm_k[lane] = kv * inv_k;
            if (lane == 0u) {
                float a_in = pa_u[ulong(t) * ulong(p.n_v_heads) + ulong(hv)] + dt_b;
                float sp = (a_in > 20.0f) ? a_in : log(1.0f + exp(a_in));
                sm_sc[0] = exp(sa * sp);
                sm_sc[1] = 1.0f / (1.0f + exp(-pb_u[ulong(t) * ulong(p.n_v_heads) + ulong(hv)]));
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float4 kv = sm_k[lane];
        float decay = sm_sc[0], bv = sm_sc[1];
        const device float* vh = qt + ulong(q_dim * 2) + ulong(hv) * 128ul + ulong(row0);
        float4 vh0 = reinterpret_cast<const device float4*>(vh)[0];
        float4 vh1 = reinterpret_cast<const device float4*>(vh)[1];
        float v_arr[8] = {vh0.x, vh0.y, vh0.z, vh0.w, vh1.x, vh1.y, vh1.z, vh1.w};
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            sr[i] *= decay;
            float km = simd_sum(dot(sr[i], kv));
            float di = (v_arr[i] - km) * bv;
            sr[i] = fma(kv, float4(di), sr[i]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (p.state_f16 != 0) {
        for (int i = 0; i < 8; ++i) mtl_gdn_store4_f16(ssm_state, h_off + ulong(row0 + i) * 128ul, lane, sr[i]);
    } else {
        for (int i = 0; i < 8; ++i) reinterpret_cast<device float4*>(ssm_state + h_off + ulong(row0 + i) * 128ul)[lane] = sr[i];
    }
}

kernel void mtl_llm_gdn_commit_conv_all256(
    const device float* qkv_raw [[buffer(0)]],
    constant MtlGdnAllParams& p [[buffer(1)]],
    uint2 gid [[thread_position_in_grid]]
) {
    int c = int(gid.x);
    int u = int(gid.y);
    if (c >= p.conv_dim || u >= p.n_users) return;
    int acc = int(p.len[u]);
    if (acc <= 0) return;
    device float* cs = p.ptrs[u];
    int hist = p.d_conv - 1;
    float h0 = (hist >= 1) ? cs[ulong(c)] : 0.0f;
    float h1 = (hist >= 2) ? cs[ulong(p.conv_dim) + ulong(c)] : 0.0f;
    float h2 = (hist >= 3) ? cs[ulong(p.conv_dim) * 2ul + ulong(c)] : 0.0f;
    const device float* qr = qkv_raw + ulong(p.off[u]) * ulong(p.conv_dim);
    for (int t = 0; t < acc; ++t) {
        float x = qr[ulong(t) * ulong(p.conv_dim) + ulong(c)];
        h0 = h1; h1 = h2; h2 = x;
    }
    if (hist >= 1) cs[ulong(c)] = h0;
    if (hist >= 2) cs[ulong(p.conv_dim) + ulong(c)] = h1;
    if (hist >= 3) cs[ulong(p.conv_dim) * 2ul + ulong(c)] = h2;
}

kernel void mtl_llm_gdn_commit_ssm_all256_128(
    const device float* qkv_conv [[buffer(0)]],
    const device float* alpha [[buffer(1)]],
    const device float* beta [[buffer(2)]],
    const device float* ssm_a [[buffer(3)]],
    const device float* ssm_dt [[buffer(4)]],
    constant MtlGdnAllParams& p [[buffer(5)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    int hv = int(tgid.x);
    int u = int(tgid.y);
    if (hv >= p.n_v_heads || u >= p.n_users) return;
    int acc = int(p.len[u]);
    if (acc <= 0) return;
    device float* ssm_state = p.ptrs[u];
    uint sg = tid >> 5;
    uint lane = tid & 31u;
    int row0 = int(sg) * 8;
    int nk = (p.n_k_heads < 0) ? -p.n_k_heads : p.n_k_heads;
    int hk = (p.n_k_heads < 0) ? (hv / (p.n_v_heads / nk)) : (hv % nk);
    int q_dim = nk * 128;
    int v_dim = p.n_v_heads * 128;
    int conv_dim = q_dim * 2 + v_dim;
    float aeps = fabs(p.eps);
    float sa = ssm_a[hv];
    float dt_b = ssm_dt[hv];
    ulong h_off = ulong(hv) * 16384ul;
    threadgroup float4 sm_k[32];
    threadgroup float sm_sc[2];
    float4 sr[8];
    if (p.state_f16 != 0) {
        for (int i = 0; i < 8; ++i) sr[i] = mtl_gdn_load4_f16(ssm_state, h_off + ulong(row0 + i) * 128ul, lane);
    } else {
        for (int i = 0; i < 8; ++i) sr[i] = reinterpret_cast<const device float4*>(ssm_state + h_off + ulong(row0 + i) * 128ul)[lane];
    }
    int off = int(p.off[u]);
    const device float* pqkv = qkv_conv + ulong(off) * ulong(conv_dim);
    const device float* pa_u = alpha + ulong(off) * ulong(p.n_v_heads);
    const device float* pb_u = beta + ulong(off) * ulong(p.n_v_heads);
    for (int t = 0; t < acc; ++t) {
        const device float* qt = pqkv + ulong(t) * ulong(conv_dim);
        if (sg == 0u) {
            float4 kv = reinterpret_cast<const device float4*>(qt + ulong(q_dim) + ulong(hk) * 128ul)[lane];
            float inv_k = rsqrt(simd_sum(dot(kv, kv)) + aeps);
            sm_k[lane] = kv * inv_k;
            if (lane == 0u) {
                float a_in = pa_u[ulong(t) * ulong(p.n_v_heads) + ulong(hv)] + dt_b;
                float sp = (a_in > 20.0f) ? a_in : log(1.0f + exp(a_in));
                sm_sc[0] = exp(sa * sp);
                sm_sc[1] = 1.0f / (1.0f + exp(-pb_u[ulong(t) * ulong(p.n_v_heads) + ulong(hv)]));
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float4 kv = sm_k[lane];
        float decay = sm_sc[0], bv = sm_sc[1];
        const device float* vh = qt + ulong(q_dim * 2) + ulong(hv) * 128ul + ulong(row0);
        float4 vh0 = reinterpret_cast<const device float4*>(vh)[0];
        float4 vh1 = reinterpret_cast<const device float4*>(vh)[1];
        float v_arr[8] = {vh0.x, vh0.y, vh0.z, vh0.w, vh1.x, vh1.y, vh1.z, vh1.w};
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            sr[i] *= decay;
            float km = simd_sum(dot(sr[i], kv));
            float di = (v_arr[i] - km) * bv;
            sr[i] = fma(kv, float4(di), sr[i]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (p.state_f16 != 0) {
        for (int i = 0; i < 8; ++i) mtl_gdn_store4_f16(ssm_state, h_off + ulong(row0 + i) * 128ul, lane, sr[i]);
    } else {
        for (int i = 0; i < 8; ++i) reinterpret_cast<device float4*>(ssm_state + h_off + ulong(row0 + i) * 128ul)[lane] = sr[i];
    }
}

struct MtlEpMaskParams {
    int total_pairs;
    int exp_start;
    int exp_count;
};

kernel void mtl_moe_ep_mask(
    device int* d_itop [[buffer(0)]],
    device float* d_wtop [[buffer(1)]],
    constant MtlEpMaskParams& p [[buffer(2)]],
    uint gid [[thread_position_in_grid]])
{
    int i = int(gid);
    if (i >= p.total_pairs) return;
    int e = d_itop[i];
    if (e >= p.exp_start && e < p.exp_start + p.exp_count) {
        d_itop[i] = e - p.exp_start;
    } else {
        d_itop[i] = -1;
        d_wtop[i] = 0.0f;
    }
}

struct MtlPleCommitOneParams {
    int off;
    int n_acc;
    int hc_dim;
    int hist;
};

kernel void mtl_ple_conv_commit_one(
    const device float* gv_normed [[buffer(0)]],
    const device int* d_path [[buffer(1)]],
    device float* cs [[buffer(2)]],
    constant MtlPleCommitOneParams& p [[buffer(3)]],
    uint gid [[thread_position_in_grid]])
{
    int c = int(gid);
    if (c >= p.hc_dim || p.n_acc <= 0) return;
    const device float* gv = gv_normed + ulong(p.off) * ulong(p.hc_dim);
    float ns[16];
    for (int h = 0; h < p.hist; ++h) {
        int pos = p.n_acc + h - p.hist;
        ns[h] = (pos >= 0) ? gv[ulong(d_path[pos]) * ulong(p.hc_dim) + ulong(c)]
                           : cs[ulong(p.hist + pos) * ulong(p.hc_dim) + ulong(c)];
    }
    for (int h = 0; h < p.hist; ++h) {
        cs[ulong(h) * ulong(p.hc_dim) + ulong(c)] = ns[h];
    }
}

struct MtlPleTreeOneParams {
    int off;
    int len;
    int hc_dim;
    int kern;
    int dil;
};

kernel void mtl_ple_conv_add_tree_one(
    const device float* gv [[buffer(0)]],
    const device float* gv_normed [[buffer(1)]],
    const device float* conv_w [[buffer(2)]],
    const device float* cs [[buffer(3)]],
    const device int* d_parent [[buffer(4)]],
    device float* streams [[buffer(5)]],
    constant MtlPleTreeOneParams& p [[buffer(6)]],
    uint2 gid [[thread_position_in_grid]])
{
    int c = int(gid.x);
    int t = int(gid.y);
    if (c >= p.hc_dim || t >= p.len) return;
    int hist = (p.kern - 1) * p.dil;
    int taps[8];
    int cur = t;
    taps[p.kern - 1] = cur;
    for (int step = 1; step <= hist; ++step) {
        cur = (cur >= 0) ? d_parent[cur] : (cur - 1);
        if ((step % p.dil) == 0) taps[p.kern - 1 - (step / p.dil)] = cur;
    }
    const device float* cw = conv_w + ulong(c) * ulong(p.kern);
    ulong off_e = ulong(p.off) * ulong(p.hc_dim);
    float acc = 0.0f;
    for (int k = 0; k < p.kern; ++k) {
        int nid = taps[k];
        float v = (nid >= 0) ? gv_normed[off_e + ulong(nid) * ulong(p.hc_dim) + ulong(c)]
                             : ((hist + nid >= 0 && hist + nid < hist) ? cs[ulong(hist + nid) * ulong(p.hc_dim) + ulong(c)] : 0.0f);
        acc = fma(v, cw[k], acc);
    }
    ulong idx = off_e + ulong(t) * ulong(p.hc_dim) + ulong(c);
    streams[idx] += gv[idx] + acc / (1.0f + exp(-acc));
}

struct MtlQsaPrepKOneParams {
    int off;
    int len;
    int idx_dim;
    int kpool;
    int rope_dim;
    int max_ctx;
    float rope_theta;
    float eps;
    int neox;
    float norm_offset;
    int has_norm_w;
};

kernel void mtl_qsa_prep_k_one(
    const device float* k_raw_in [[buffer(0)]],
    const device float* k_norm_w [[buffer(1)]],
    device half* k_raw [[buffer(2)]],
    device char* kp_q [[buffer(3)]],
    const device int* d_pos [[buffer(4)]],
    const device int* d_kv_pos [[buffer(5)]],
    constant MtlQsaPrepKOneParams& p [[buffer(6)]],
    uint lane [[thread_position_in_threadgroup]])
{
    int pool_cap = (p.max_ctx + p.kpool - 1) / p.kpool + 16;
    device float* kp_s = reinterpret_cast<device float*>(kp_q + ulong(pool_cap) * ulong(p.idx_dim));
    threadgroup float sm_v[128];
    float log_th = log(p.rope_theta);
    float inv_kp = 1.0f / float(p.kpool);
    for (int lt = 0; lt < p.len; ++lt) {
        int t = p.off + lt;
        int kv_pos = d_kv_pos[t];
        if (kv_pos < 0 || kv_pos >= p.max_ctx) continue;
        const device float* kin = k_raw_in + ulong(t) * ulong(p.idx_dim);
        device half* kdst = k_raw + ulong(kv_pos & 16383) * ulong(p.idx_dim);
        for (int d = int(lane); d < p.idx_dim; d += 32) kdst[d] = half(kin[d]);
        if (((kv_pos + 1) % p.kpool) == 0) {
            threadgroup_barrier(mem_flags::mem_threadgroup);
            int blk = kv_pos / p.kpool;
            int base_kv = blk * p.kpool;
            int p0 = max(0, d_pos[t] - (p.kpool - 1));
            float sq = 0.0f;
            for (int d = int(lane); d < p.idx_dim; d += 32) {
                float acc = kin[d];
                for (int m = 0; m < p.kpool - 1; ++m) {
                    acc += float(k_raw[ulong((base_kv + m) & 16383) * ulong(p.idx_dim) + ulong(d)]);
                }
                float v = acc * inv_kp;
                sm_v[d] = v;
                sq = fma(v, v, sq);
            }
            sq = simd_sum(sq);
            if (p.has_norm_w != 0) {
                float inv = rsqrt(sq / float(p.idx_dim) + p.eps);
                for (int d = int(lane); d < p.idx_dim; d += 32) sm_v[d] = sm_v[d] * inv * (k_norm_w[d] + p.norm_offset);
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
            int half_r = p.rope_dim >> 1;
            int half_dh = p.idx_dim >> 1;
            float inv_d = -2.0f / float(p.neox == 2 ? p.idx_dim : p.rope_dim);
            for (int i = int(lane); i < half_r; i += 32) {
                float ang = float(p0) * exp(log_th * (float(i) * inv_d));
                float s_v = sin(ang), c_v = cos(ang);
                int i0 = (p.neox == 2) ? i : (p.neox ? i : (2 * i));
                int i1 = (p.neox == 2) ? (i + half_dh) : (p.neox ? (i + half_r) : (2 * i + 1));
                float x0 = sm_v[i0], x1 = sm_v[i1];
                sm_v[i0] = x0 * c_v - x1 * s_v;
                sm_v[i1] = x0 * s_v + x1 * c_v;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            float am = 0.0f;
            for (int d = int(lane); d < p.idx_dim; d += 32) am = max(am, abs(sm_v[d]));
            am = simd_max(am);
            float so = (am > 1e-12f) ? (am / 127.0f) : 0.0f;
            float is = (am > 1e-12f) ? (127.0f / am) : 0.0f;
            device char* dq = kp_q + ulong(blk) * ulong(p.idx_dim);
            for (int d = int(lane); d < p.idx_dim; d += 32) {
                int qv = int(rint(sm_v[d] * is));
                dq[d] = char(clamp(qv, -127, 127));
            }
            if (lane == 0u) kp_s[blk] = so;
        }
    }
}

struct MtlPleCommitMulti8Params {
    int off[8];
    int n_acc[8];
    int nb;
    int hc_dim;
    int hist;
};

kernel void mtl_ple_conv_commit_multi8(
    const device float* gv_normed [[buffer(0)]],
    const device int* d_path [[buffer(1)]],
    device float* cs0 [[buffer(2)]],
    device float* cs1 [[buffer(3)]],
    device float* cs2 [[buffer(4)]],
    device float* cs3 [[buffer(5)]],
    device float* cs4 [[buffer(6)]],
    device float* cs5 [[buffer(7)]],
    device float* cs6 [[buffer(8)]],
    device float* cs7 [[buffer(9)]],
    constant MtlPleCommitMulti8Params& p [[buffer(10)]],
    uint2 gid [[thread_position_in_grid]])
{
    int c = int(gid.x);
    int u = int(gid.y);
    if (c >= p.hc_dim || u >= p.nb) return;
    int n_acc = p.n_acc[u];
    if (n_acc <= 0) return;
    device float* cs = (u == 0) ? cs0 : (u == 1) ? cs1 : (u == 2) ? cs2 : (u == 3) ? cs3 : (u == 4) ? cs4 : (u == 5) ? cs5 : (u == 6) ? cs6 : cs7;
    const device float* gv = gv_normed + ulong(p.off[u]) * ulong(p.hc_dim);
    float ns[16];
    for (int h = 0; h < p.hist; ++h) {
        int pos = n_acc + h - p.hist;
        ns[h] = (pos >= 0) ? gv[ulong(d_path[pos]) * ulong(p.hc_dim) + ulong(c)]
                           : cs[ulong(p.hist + pos) * ulong(p.hc_dim) + ulong(c)];
    }
    for (int h = 0; h < p.hist; ++h) {
        cs[ulong(h) * ulong(p.hc_dim) + ulong(c)] = ns[h];
    }
}

struct MtlPleTreeMulti8Params {
    int off[8];
    int len[8];
    int nb;
    int hc_dim;
    int kern;
    int dil;
};

kernel void mtl_ple_conv_add_tree_multi8(
    const device float* gv [[buffer(0)]],
    const device float* gv_normed [[buffer(1)]],
    const device float* conv_w [[buffer(2)]],
    const device int* d_parent [[buffer(3)]],
    device float* streams [[buffer(4)]],
    const device float* cs0 [[buffer(5)]],
    const device float* cs1 [[buffer(6)]],
    const device float* cs2 [[buffer(7)]],
    const device float* cs3 [[buffer(8)]],
    const device float* cs4 [[buffer(9)]],
    const device float* cs5 [[buffer(10)]],
    const device float* cs6 [[buffer(11)]],
    const device float* cs7 [[buffer(12)]],
    constant MtlPleTreeMulti8Params& p [[buffer(13)]],
    uint3 gid [[thread_position_in_grid]])
{
    int c = int(gid.x);
    int t = int(gid.y);
    int u = int(gid.z);
    if (c >= p.hc_dim || u >= p.nb || t >= p.len[u]) return;
    const device float* cs = (u == 0) ? cs0 : (u == 1) ? cs1 : (u == 2) ? cs2 : (u == 3) ? cs3 : (u == 4) ? cs4 : (u == 5) ? cs5 : (u == 6) ? cs6 : cs7;
    int hist = (p.kern - 1) * p.dil;
    int taps[8];
    int cur = t;
    taps[p.kern - 1] = cur;
    for (int step = 1; step <= hist; ++step) {
        cur = (cur >= 0) ? d_parent[cur] : (cur - 1);
        if ((step % p.dil) == 0) taps[p.kern - 1 - (step / p.dil)] = cur;
    }
    const device float* cw = conv_w + ulong(c) * ulong(p.kern);
    ulong off_e = ulong(p.off[u]) * ulong(p.hc_dim);
    float acc = 0.0f;
    for (int k = 0; k < p.kern; ++k) {
        int nid = taps[k];
        float v = (nid >= 0) ? gv_normed[off_e + ulong(nid) * ulong(p.hc_dim) + ulong(c)]
                             : ((hist + nid >= 0 && hist + nid < hist) ? cs[ulong(hist + nid) * ulong(p.hc_dim) + ulong(c)] : 0.0f);
        acc = fma(v, cw[k], acc);
    }
    ulong idx = off_e + ulong(t) * ulong(p.hc_dim) + ulong(c);
    streams[idx] += gv[idx] + acc / (1.0f + exp(-acc));
}

struct MtlQsaPrepKMulti8Params {
    int off[8];
    int len[8];
    int nb;
    int idx_dim;
    int kpool;
    int rope_dim;
    int max_ctx;
    float rope_theta;
    float eps;
    int neox;
    float norm_offset;
    int has_norm_w;
};

kernel void mtl_qsa_prep_k_multi8(
    const device float* k_raw_in [[buffer(0)]],
    const device float* k_norm_w [[buffer(1)]],
    const device int* d_pos [[buffer(2)]],
    const device int* d_kv_pos [[buffer(3)]],
    device half* kr0 [[buffer(4)]],
    device half* kr1 [[buffer(5)]],
    device half* kr2 [[buffer(6)]],
    device half* kr3 [[buffer(7)]],
    device half* kr4 [[buffer(8)]],
    device half* kr5 [[buffer(9)]],
    device half* kr6 [[buffer(10)]],
    device half* kr7 [[buffer(11)]],
    device char* kp0 [[buffer(12)]],
    device char* kp1 [[buffer(13)]],
    device char* kp2 [[buffer(14)]],
    device char* kp3 [[buffer(15)]],
    device char* kp4 [[buffer(16)]],
    device char* kp5 [[buffer(17)]],
    device char* kp6 [[buffer(18)]],
    device char* kp7 [[buffer(19)]],
    constant MtlQsaPrepKMulti8Params& p [[buffer(20)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_threadgroup]])
{
    int u = int(tgid);
    if (u >= p.nb || p.len[u] <= 0) return;
    device half* k_raw = (u == 0) ? kr0 : (u == 1) ? kr1 : (u == 2) ? kr2 : (u == 3) ? kr3 : (u == 4) ? kr4 : (u == 5) ? kr5 : (u == 6) ? kr6 : kr7;
    device char* kp_q = (u == 0) ? kp0 : (u == 1) ? kp1 : (u == 2) ? kp2 : (u == 3) ? kp3 : (u == 4) ? kp4 : (u == 5) ? kp5 : (u == 6) ? kp6 : kp7;
    int pool_cap = (p.max_ctx + p.kpool - 1) / p.kpool + 16;
    device float* kp_s = reinterpret_cast<device float*>(kp_q + ulong(pool_cap) * ulong(p.idx_dim));
    threadgroup float sm_v[128];
    float log_th = log(p.rope_theta);
    float inv_kp = 1.0f / float(p.kpool);
    int u_off = p.off[u];
    int u_len = p.len[u];
    for (int lt = 0; lt < u_len; ++lt) {
        int t = u_off + lt;
        int kv_pos = d_kv_pos[t];
        if (kv_pos < 0 || kv_pos >= p.max_ctx) continue;
        const device float4* kin4 = reinterpret_cast<const device float4*>(k_raw_in + ulong(t) * ulong(p.idx_dim));
        device half4* kdst4 = reinterpret_cast<device half4*>(k_raw + ulong(kv_pos & 16383) * ulong(p.idx_dim));
        kdst4[lane] = half4(kin4[lane]);
        if (((kv_pos + 1) % p.kpool) == 0) {
            simdgroup_barrier(mem_flags::mem_device);
            int blk = kv_pos / p.kpool;
            int base_kv = blk * p.kpool;
            int p0 = max(0, d_pos[t] - (p.kpool - 1));
            float4 acc = kin4[lane];
            for (int m = 0; m < p.kpool - 1; ++m) {
                const device half4* km4 = reinterpret_cast<const device half4*>(k_raw + ulong((base_kv + m) & 16383) * ulong(p.idx_dim));
                acc += float4(km4[lane]);
            }
            float4 v = acc * inv_kp;
            float sq = simd_sum(dot(v, v));
            if (p.has_norm_w != 0) {
                float inv = rsqrt(sq / float(p.idx_dim) + p.eps);
                const device float4* kw4 = reinterpret_cast<const device float4*>(k_norm_w);
                v = v * inv * (kw4[lane] + float4(p.norm_offset));
            }
            reinterpret_cast<threadgroup float4*>(sm_v)[lane] = v;
            simdgroup_barrier(mem_flags::mem_threadgroup);
            int half_r = p.rope_dim >> 1;
            int half_dh = p.idx_dim >> 1;
            float inv_d = -2.0f / float(p.neox == 2 ? p.idx_dim : p.rope_dim);
            for (int i = int(lane); i < half_r; i += 32) {
                float ang = float(p0) * exp(log_th * (float(i) * inv_d));
                float s_v = sin(ang), c_v = cos(ang);
                int i0 = (p.neox == 2) ? i : (p.neox ? i : (2 * i));
                int i1 = (p.neox == 2) ? (i + half_dh) : (p.neox ? (i + half_r) : (2 * i + 1));
                float x0 = sm_v[i0], x1 = sm_v[i1];
                sm_v[i0] = x0 * c_v - x1 * s_v;
                sm_v[i1] = x0 * s_v + x1 * c_v;
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);
            float4 vr = reinterpret_cast<threadgroup float4*>(sm_v)[lane];
            float am = max(max(abs(vr.x), abs(vr.y)), max(abs(vr.z), abs(vr.w)));
            am = simd_max(am);
            float so = (am > 1e-12f) ? (am / 127.0f) : 0.0f;
            float is = (am > 1e-12f) ? (127.0f / am) : 0.0f;
            device char* dq = kp_q + ulong(blk) * ulong(p.idx_dim) + ulong(lane) * 4ul;
            dq[0] = char(clamp(int(rint(vr.x * is)), -127, 127));
            dq[1] = char(clamp(int(rint(vr.y * is)), -127, 127));
            dq[2] = char(clamp(int(rint(vr.z * is)), -127, 127));
            dq[3] = char(clamp(int(rint(vr.w * is)), -127, 127));
            if (lane == 0u) kp_s[blk] = so;
        }
    }
}

struct MtlGqaTreeMulti8Params {
    int off[8];
    int len[8];
    int pos0[8];
    int nb;
    int n_head;
    int n_head_kv;
    int dh;
    int swa_window;
    float softcap;
    int has_anc;
    int use_dpos;
};

kernel void mtl_llm_gqa_tree_dpos_multi8(
    const device float* q [[buffer(0)]],
    const device ulong* d_tree_anc [[buffer(1)]],
    device float* out [[buffer(2)]],
    const device int* d_kv_pos [[buffer(3)]],
    const device half* kc0 [[buffer(4)]],
    const device half* kc1 [[buffer(5)]],
    const device half* kc2 [[buffer(6)]],
    const device half* kc3 [[buffer(7)]],
    const device half* kc4 [[buffer(8)]],
    const device half* kc5 [[buffer(9)]],
    const device half* kc6 [[buffer(10)]],
    const device half* kc7 [[buffer(11)]],
    const device half* vc0 [[buffer(12)]],
    const device half* vc1 [[buffer(13)]],
    const device half* vc2 [[buffer(14)]],
    const device half* vc3 [[buffer(15)]],
    const device half* vc4 [[buffer(16)]],
    const device half* vc5 [[buffer(17)]],
    const device half* vc6 [[buffer(18)]],
    const device half* vc7 [[buffer(19)]],
    constant MtlGqaTreeMulti8Params& p [[buffer(20)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    int kh = int(tgid.x);
    int u = int(tgid.z);
    if (kh >= p.n_head_kv || u >= p.nb) return;
    int u_off = p.off[u];
    int b_cnt = p.len[u];
    if (b_cnt <= 0) return;
    int pos0 = (p.use_dpos != 0) ? d_kv_pos[u_off] : p.pos0[u];
    const device half* kc = (u == 0) ? kc0 : (u == 1) ? kc1 : (u == 2) ? kc2 : (u == 3) ? kc3 : (u == 4) ? kc4 : (u == 5) ? kc5 : (u == 6) ? kc6 : kc7;
    const device half* vc = (u == 0) ? vc0 : (u == 1) ? vc1 : (u == 2) ? vc2 : (u == 3) ? vc3 : (u == 4) ? vc4 : (u == 5) ? vc5 : (u == 6) ? vc6 : vc7;

    int gqa = p.n_head / p.n_head_kv;
    int total_q = gqa * b_cnt;
    int wid = int(tid >> 5);
    int lane = int(tid & 31u);
    int qi0 = int(tgid.y) * 16 + wid;
    int qi1 = qi0 + 8;
    bool act0 = (qi0 < total_q);
    bool act1 = (qi1 < total_q);
    int t0 = act0 ? (qi0 / gqa) : 0;
    int h0 = act0 ? (kh * gqa + (qi0 % gqa)) : 0;
    int t1 = act1 ? (qi1 / gqa) : 0;
    int h1 = act1 ? (kh * gqa + (qi1 % gqa)) : 0;
    int end = pos0 + b_cnt;
    int start = (p.swa_window > 0 && end > p.swa_window) ? (end - p.swa_window) : 0;
    const float LOG2E = 1.4426950408889634f;
    float scale = rsqrt(float(p.dh)) * (p.softcap > 0.0f ? 1.0f : LOG2E);
    ulong anc0 = (act0 && p.has_anc != 0) ? d_tree_anc[t0] : ~0ul;
    ulong anc1 = (act1 && p.has_anc != 0) ? d_tree_anc[t1] : ~0ul;

    threadgroup half sm_k[8 * 256];
    threadgroup half sm_v[8 * 256];

    if ((p.dh & 127) == 0 && (p.dh == 128 || p.dh == 256)) {
        int n4 = p.dh >> 7;
        float4 q0[2], q1[2], o0[2], o1[2];
        for (int i = 0; i < 2; ++i) {
            q0[i] = float4(0.0f); q1[i] = float4(0.0f);
            o0[i] = float4(0.0f); o1[i] = float4(0.0f);
        }
        if (act0) {
            const device float4* qh0 = reinterpret_cast<const device float4*>(q + (ulong(u_off + t0) * ulong(p.n_head) + ulong(h0)) * ulong(p.dh));
            for (int i = 0; i < n4; ++i) q0[i] = qh0[i * 32 + lane] * scale;
        }
        if (act1) {
            const device float4* qh1 = reinterpret_cast<const device float4*>(q + (ulong(u_off + t1) * ulong(p.n_head) + ulong(h1)) * ulong(p.dh));
            for (int i = 0; i < n4; ++i) q1[i] = qh1[i * 32 + lane] * scale;
        }
        float m0 = -1e30f, l0 = 0.0f;
        float m1 = -1e30f, l1 = 0.0f;
        for (int s0 = start; s0 < end; s0 += 8) {
            int s_load = s0 + wid;
            if (s_load < end) {
                ulong off_kv = (ulong(s_load) * ulong(p.n_head_kv) + ulong(kh)) * ulong(p.dh);
                const device half4* ks4 = reinterpret_cast<const device half4*>(kc + off_kv);
                const device half4* vs4 = reinterpret_cast<const device half4*>(vc + off_kv);
                threadgroup half4* dk4 = reinterpret_cast<threadgroup half4*>(sm_k + wid * 256);
                threadgroup half4* dv4 = reinterpret_cast<threadgroup half4*>(sm_v + wid * 256);
                for (int i = 0; i < n4; ++i) {
                    dk4[i * 32 + lane] = ks4[i * 32 + lane];
                    dv4[i * 32 + lane] = vs4[i * 32 + lane];
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (act0 || act1) {
                int tile_n = min(8, end - s0);
                for (int k = 0; k < tile_n; ++k) {
                    int s = s0 + k;
                    const threadgroup half4* kp4 = reinterpret_cast<const threadgroup half4*>(sm_k + k * 256);
                    const threadgroup half4* vp4 = reinterpret_cast<const threadgroup half4*>(sm_v + k * 256);
                    float4 kv0 = float4(kp4[lane]);
                    float4 kv1 = (n4 > 1) ? float4(kp4[32 + lane]) : float4(0.0f);
                    float4 vv0 = float4(vp4[lane]);
                    float4 vv1 = (n4 > 1) ? float4(vp4[32 + lane]) : float4(0.0f);
                    bool ok0 = act0 && ((p.use_dpos == 2) ? (s <= pos0 + t0) : (s < pos0 || (((anc0 >> uint(s - pos0)) & 1ul) != 0ul)));
                    bool ok1 = act1 && ((p.use_dpos == 2) ? (s <= pos0 + t1) : (s < pos0 || (((anc1 >> uint(s - pos0)) & 1ul) != 0ul)));
                    if (ok0) {
                        float d0 = dot(q0[0], kv0);
                        if (n4 > 1) d0 += dot(q0[1], kv1);
                        d0 = simd_sum(d0);
                        if (p.softcap > 0.0f) d0 = p.softcap * tanh(d0 / p.softcap) * LOG2E;
                        if (d0 > m0) {
                            float eo = exp2(m0 - d0);
                            l0 = fma(l0, eo, 1.0f);
                            m0 = d0;
                            o0[0] = fma(o0[0], float4(eo), vv0);
                            if (n4 > 1) o0[1] = fma(o0[1], float4(eo), vv1);
                        } else {
                            float ec = exp2(d0 - m0);
                            l0 += ec;
                            o0[0] = fma(float4(ec), vv0, o0[0]);
                            if (n4 > 1) o0[1] = fma(float4(ec), vv1, o0[1]);
                        }
                    }
                    if (ok1) {
                        float d1 = dot(q1[0], kv0);
                        if (n4 > 1) d1 += dot(q1[1], kv1);
                        d1 = simd_sum(d1);
                        if (p.softcap > 0.0f) d1 = p.softcap * tanh(d1 / p.softcap) * LOG2E;
                        if (d1 > m1) {
                            float eo = exp2(m1 - d1);
                            l1 = fma(l1, eo, 1.0f);
                            m1 = d1;
                            o1[0] = fma(o1[0], float4(eo), vv0);
                            if (n4 > 1) o1[1] = fma(o1[1], float4(eo), vv1);
                        } else {
                            float ec = exp2(d1 - m1);
                            l1 += ec;
                            o1[0] = fma(float4(ec), vv0, o1[0]);
                            if (n4 > 1) o1[1] = fma(float4(ec), vv1, o1[1]);
                        }
                    }
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        if (act0) {
            float inv0 = (l0 > 0.0f) ? (1.0f / l0) : 0.0f;
            device float4* oh0 = reinterpret_cast<device float4*>(out + (ulong(u_off + t0) * ulong(p.n_head) + ulong(h0)) * ulong(p.dh));
            for (int i = 0; i < n4; ++i) oh0[i * 32 + lane] = o0[i] * inv0;
        }
        if (act1) {
            float inv1 = (l1 > 0.0f) ? (1.0f / l1) : 0.0f;
            device float4* oh1 = reinterpret_cast<device float4*>(out + (ulong(u_off + t1) * ulong(p.n_head) + ulong(h1)) * ulong(p.dh));
            for (int i = 0; i < n4; ++i) oh1[i * 32 + lane] = o1[i] * inv1;
        }
        return;
    }

    int d_per_lane = (p.dh + 31) >> 5;
    float q_reg0[8], o_reg0[8], q_reg1[8], o_reg1[8];
    for (int i = 0; i < d_per_lane; ++i) {
        int d = lane + i * 32;
        q_reg0[i] = (act0 && d < p.dh) ? (q[(ulong(u_off + t0) * ulong(p.n_head) + ulong(h0)) * ulong(p.dh) + ulong(d)] * scale) : 0.0f;
        o_reg0[i] = 0.0f;
        q_reg1[i] = (act1 && d < p.dh) ? (q[(ulong(u_off + t1) * ulong(p.n_head) + ulong(h1)) * ulong(p.dh) + ulong(d)] * scale) : 0.0f;
        o_reg1[i] = 0.0f;
    }
    float m0 = -1e30f, l0 = 0.0f, m1 = -1e30f, l1 = 0.0f;
    for (int s0 = start; s0 < end; s0 += 8) {
        int s_load = s0 + wid;
        if (s_load < end) {
            ulong off_kv = (ulong(s_load) * ulong(p.n_head_kv) + ulong(kh)) * ulong(p.dh);
            for (int d = lane; d < p.dh; d += 32) {
                sm_k[wid * 256 + d] = kc[off_kv + ulong(d)];
                sm_v[wid * 256 + d] = vc[off_kv + ulong(d)];
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (act0 || act1) {
            int tile_n = min(8, end - s0);
            for (int k = 0; k < tile_n; ++k) {
                int s = s0 + k;
                const threadgroup half* kp = sm_k + k * 256;
                const threadgroup half* vp = sm_v + k * 256;
                if (act0 && (s < pos0 || (((anc0 >> uint(s - pos0)) & 1ul) != 0ul))) {
                    float d0 = 0.0f;
                    for (int i = 0; i < d_per_lane; ++i) { int d = lane + i * 32; if (d < p.dh) d0 = fma(q_reg0[i], float(kp[d]), d0); }
                    d0 = simd_sum(d0);
                    if (p.softcap > 0.0f) d0 = p.softcap * tanh(d0 / p.softcap) * LOG2E;
                    if (d0 > m0) { float eo = exp2(m0 - d0); l0 = fma(l0, eo, 1.0f); m0 = d0; for (int i = 0; i < d_per_lane; ++i) { int d = lane + i * 32; o_reg0[i] = fma(o_reg0[i], eo, (d < p.dh) ? float(vp[d]) : 0.0f); } }
                    else { float ec = exp2(d0 - m0); l0 += ec; for (int i = 0; i < d_per_lane; ++i) { int d = lane + i * 32; o_reg0[i] = fma(ec, (d < p.dh) ? float(vp[d]) : 0.0f, o_reg0[i]); } }
                }
                if (act1 && (s < pos0 || (((anc1 >> uint(s - pos0)) & 1ul) != 0ul))) {
                    float d1 = 0.0f;
                    for (int i = 0; i < d_per_lane; ++i) { int d = lane + i * 32; if (d < p.dh) d1 = fma(q_reg1[i], float(kp[d]), d1); }
                    d1 = simd_sum(d1);
                    if (p.softcap > 0.0f) d1 = p.softcap * tanh(d1 / p.softcap) * LOG2E;
                    if (d1 > m1) { float eo = exp2(m1 - d1); l1 = fma(l1, eo, 1.0f); m1 = d1; for (int i = 0; i < d_per_lane; ++i) { int d = lane + i * 32; o_reg1[i] = fma(o_reg1[i], eo, (d < p.dh) ? float(vp[d]) : 0.0f); } }
                    else { float ec = exp2(d1 - m1); l1 += ec; for (int i = 0; i < d_per_lane; ++i) { int d = lane + i * 32; o_reg1[i] = fma(ec, (d < p.dh) ? float(vp[d]) : 0.0f, o_reg1[i]); } }
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (act0) {
        float inv0 = (l0 > 0.0f) ? (1.0f / l0) : 0.0f;
        device float* oh0 = out + (ulong(u_off + t0) * ulong(p.n_head) + ulong(h0)) * ulong(p.dh);
        for (int i = 0; i < d_per_lane; ++i) { int d = lane + i * 32; if (d < p.dh) oh0[d] = o_reg0[i] * inv0; }
    }
    if (act1) {
        float inv1 = (l1 > 0.0f) ? (1.0f / l1) : 0.0f;
        device float* oh1 = out + (ulong(u_off + t1) * ulong(p.n_head) + ulong(h1)) * ulong(p.dh);
        for (int i = 0; i < d_per_lane; ++i) { int d = lane + i * 32; if (d < p.dh) oh1[d] = o_reg1[i] * inv1; }
    }
}

struct MtlGqaAll128Params {
    const device half* kc[128];
    const device half* vc[128];
    int pos0[128];
    ushort off[128];
    ushort len[128];
    int nb;
    int n_head;
    int n_head_kv;
    int dh;
    int swa_window;
    float softcap;
    int has_anc;
    int use_dpos;
};

kernel void mtl_llm_gqa_tree_dpos_all128(
    const device float* q [[buffer(0)]],
    const device ulong* d_tree_anc [[buffer(1)]],
    device float* out [[buffer(2)]],
    const device int* d_kv_pos [[buffer(3)]],
    constant MtlGqaAll128Params& p [[buffer(4)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    int kh = int(tgid.x);
    int u = int(tgid.z);
    if (kh >= p.n_head_kv || u >= p.nb) return;
    int u_off = int(p.off[u]);
    int b_cnt = int(p.len[u]);
    if (b_cnt <= 0) return;
    int pos0 = (p.use_dpos == 1) ? d_kv_pos[u_off] : p.pos0[u];
    const device half* kc = p.kc[u];
    const device half* vc = p.vc[u];

    int gqa = p.n_head / p.n_head_kv;
    int total_q = gqa * b_cnt;
    int wid = int(tid >> 5);
    int lane = int(tid & 31u);
    int qi0 = int(tgid.y) * 16 + wid;
    int qi1 = qi0 + 8;
    bool act0 = (qi0 < total_q);
    bool act1 = (qi1 < total_q);
    int t0 = act0 ? (qi0 / gqa) : 0;
    int h0 = act0 ? (kh * gqa + (qi0 % gqa)) : 0;
    int t1 = act1 ? (qi1 / gqa) : 0;
    int h1 = act1 ? (kh * gqa + (qi1 % gqa)) : 0;
    int tg_max_t = min(b_cnt - 1, (int(tgid.y) * 16 + 15) / gqa);
    int end = (p.use_dpos == 2) ? (pos0 + tg_max_t + 1) : (pos0 + b_cnt);
    int start = (p.swa_window > 0 && end > p.swa_window) ? (end - p.swa_window) : 0;
    const float LOG2E = 1.4426950408889634f;
    float scale = rsqrt(float(p.dh)) * (p.softcap > 0.0f ? 1.0f : LOG2E);
    ulong anc0 = (act0 && p.has_anc != 0) ? d_tree_anc[t0] : ~0ul;
    ulong anc1 = (act1 && p.has_anc != 0) ? d_tree_anc[t1] : ~0ul;

    threadgroup half sm_k[8 * 256];
    threadgroup half sm_v[8 * 256];

    if ((p.dh & 127) == 0 && (p.dh == 128 || p.dh == 256)) {
        int n4 = p.dh >> 7;
        float4 q0[2], q1[2], o0[2], o1[2];
        for (int i = 0; i < 2; ++i) {
            q0[i] = float4(0.0f); q1[i] = float4(0.0f);
            o0[i] = float4(0.0f); o1[i] = float4(0.0f);
        }
        if (act0) {
            const device float4* qh0 = reinterpret_cast<const device float4*>(q + (ulong(u_off + t0) * ulong(p.n_head) + ulong(h0)) * ulong(p.dh));
            for (int i = 0; i < n4; ++i) q0[i] = qh0[i * 32 + lane] * scale;
        }
        if (act1) {
            const device float4* qh1 = reinterpret_cast<const device float4*>(q + (ulong(u_off + t1) * ulong(p.n_head) + ulong(h1)) * ulong(p.dh));
            for (int i = 0; i < n4; ++i) q1[i] = qh1[i * 32 + lane] * scale;
        }
        float m0 = -1e30f, l0 = 0.0f;
        float m1 = -1e30f, l1 = 0.0f;
        for (int s0 = start; s0 < end; s0 += 8) {
            int s_load = s0 + wid;
            if (s_load < end) {
                ulong off_kv = (ulong(s_load) * ulong(p.n_head_kv) + ulong(kh)) * ulong(p.dh);
                const device half4* ks4 = reinterpret_cast<const device half4*>(kc + off_kv);
                const device half4* vs4 = reinterpret_cast<const device half4*>(vc + off_kv);
                threadgroup half4* dk4 = reinterpret_cast<threadgroup half4*>(sm_k + wid * 256);
                threadgroup half4* dv4 = reinterpret_cast<threadgroup half4*>(sm_v + wid * 256);
                for (int i = 0; i < n4; ++i) {
                    dk4[i * 32 + lane] = ks4[i * 32 + lane];
                    dv4[i * 32 + lane] = vs4[i * 32 + lane];
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (act0 || act1) {
                int tile_n = min(8, end - s0);
                for (int k = 0; k < tile_n; ++k) {
                    int s = s0 + k;
                    const threadgroup half4* kp4 = reinterpret_cast<const threadgroup half4*>(sm_k + k * 256);
                    const threadgroup half4* vp4 = reinterpret_cast<const threadgroup half4*>(sm_v + k * 256);
                    float4 kv0 = float4(kp4[lane]);
                    float4 kv1 = (n4 > 1) ? float4(kp4[32 + lane]) : float4(0.0f);
                    float4 vv0 = float4(vp4[lane]);
                    float4 vv1 = (n4 > 1) ? float4(vp4[32 + lane]) : float4(0.0f);
                    bool ok0 = act0 && ((p.use_dpos == 2) ? (s <= pos0 + t0) : (s < pos0 || (((anc0 >> uint(s - pos0)) & 1ul) != 0ul)));
                    bool ok1 = act1 && ((p.use_dpos == 2) ? (s <= pos0 + t1) : (s < pos0 || (((anc1 >> uint(s - pos0)) & 1ul) != 0ul)));
                    if (ok0) {
                        float d0 = dot(q0[0], kv0);
                        if (n4 > 1) d0 += dot(q0[1], kv1);
                        d0 = simd_sum(d0);
                        if (p.softcap > 0.0f) d0 = p.softcap * tanh(d0 / p.softcap) * LOG2E;
                        if (d0 > m0) {
                            float eo = exp2(m0 - d0);
                            l0 = fma(l0, eo, 1.0f);
                            m0 = d0;
                            o0[0] = fma(o0[0], float4(eo), vv0);
                            if (n4 > 1) o0[1] = fma(o0[1], float4(eo), vv1);
                        } else {
                            float ec = exp2(d0 - m0);
                            l0 += ec;
                            o0[0] = fma(float4(ec), vv0, o0[0]);
                            if (n4 > 1) o0[1] = fma(float4(ec), vv1, o0[1]);
                        }
                    }
                    if (ok1) {
                        float d1 = dot(q1[0], kv0);
                        if (n4 > 1) d1 += dot(q1[1], kv1);
                        d1 = simd_sum(d1);
                        if (p.softcap > 0.0f) d1 = p.softcap * tanh(d1 / p.softcap) * LOG2E;
                        if (d1 > m1) {
                            float eo = exp2(m1 - d1);
                            l1 = fma(l1, eo, 1.0f);
                            m1 = d1;
                            o1[0] = fma(o1[0], float4(eo), vv0);
                            if (n4 > 1) o1[1] = fma(o1[1], float4(eo), vv1);
                        } else {
                            float ec = exp2(d1 - m1);
                            l1 += ec;
                            o1[0] = fma(float4(ec), vv0, o1[0]);
                            if (n4 > 1) o1[1] = fma(float4(ec), vv1, o1[1]);
                        }
                    }
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        if (act0) {
            float inv0 = (l0 > 0.0f) ? (1.0f / l0) : 0.0f;
            device float4* oh0 = reinterpret_cast<device float4*>(out + (ulong(u_off + t0) * ulong(p.n_head) + ulong(h0)) * ulong(p.dh));
            for (int i = 0; i < n4; ++i) oh0[i * 32 + lane] = o0[i] * inv0;
        }
        if (act1) {
            float inv1 = (l1 > 0.0f) ? (1.0f / l1) : 0.0f;
            device float4* oh1 = reinterpret_cast<device float4*>(out + (ulong(u_off + t1) * ulong(p.n_head) + ulong(h1)) * ulong(p.dh));
            for (int i = 0; i < n4; ++i) oh1[i * 32 + lane] = o1[i] * inv1;
        }
        return;
    }

    int d_per_lane = (p.dh + 31) >> 5;
    float q_reg0[8], o_reg0[8], q_reg1[8], o_reg1[8];
    for (int i = 0; i < d_per_lane; ++i) {
        int d = lane + i * 32;
        q_reg0[i] = (act0 && d < p.dh) ? q[(ulong(u_off + t0) * ulong(p.n_head) + ulong(h0)) * ulong(p.dh) + ulong(d)] * scale : 0.0f;
        q_reg1[i] = (act1 && d < p.dh) ? q[(ulong(u_off + t1) * ulong(p.n_head) + ulong(h1)) * ulong(p.dh) + ulong(d)] * scale : 0.0f;
        o_reg0[i] = 0.0f;
        o_reg1[i] = 0.0f;
    }
    float m0 = -1e30f, l0 = 0.0f;
    float m1 = -1e30f, l1 = 0.0f;
    for (int s0 = start; s0 < end; s0 += 8) {
        int s_load = s0 + wid;
        if (s_load < end) {
            ulong off_kv = (ulong(s_load) * ulong(p.n_head_kv) + ulong(kh)) * ulong(p.dh);
            for (int d = lane; d < p.dh; d += 32) {
                sm_k[wid * 256 + d] = kc[off_kv + ulong(d)];
                sm_v[wid * 256 + d] = vc[off_kv + ulong(d)];
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (act0 || act1) {
            int tile_n = min(8, end - s0);
            for (int k = 0; k < tile_n; ++k) {
                int s = s0 + k;
                const threadgroup half* kp = sm_k + k * 256;
                const threadgroup half* vp = sm_v + k * 256;
                if (act0 && (s < pos0 || (((anc0 >> uint(s - pos0)) & 1ul) != 0ul))) {
                    float d0 = 0.0f;
                    for (int i = 0; i < d_per_lane; ++i) { int d = lane + i * 32; if (d < p.dh) d0 = fma(q_reg0[i], float(kp[d]), d0); }
                    d0 = simd_sum(d0);
                    if (p.softcap > 0.0f) d0 = p.softcap * tanh(d0 / p.softcap) * LOG2E;
                    if (d0 > m0) { float eo = exp2(m0 - d0); l0 = fma(l0, eo, 1.0f); m0 = d0; for (int i = 0; i < d_per_lane; ++i) { int d = lane + i * 32; o_reg0[i] = fma(o_reg0[i], eo, (d < p.dh) ? float(vp[d]) : 0.0f); } }
                    else { float ec = exp2(d0 - m0); l0 += ec; for (int i = 0; i < d_per_lane; ++i) { int d = lane + i * 32; o_reg0[i] = fma(ec, (d < p.dh) ? float(vp[d]) : 0.0f, o_reg0[i]); } }
                }
                if (act1 && (s < pos0 || (((anc1 >> uint(s - pos0)) & 1ul) != 0ul))) {
                    float d1 = 0.0f;
                    for (int i = 0; i < d_per_lane; ++i) { int d = lane + i * 32; if (d < p.dh) d1 = fma(q_reg1[i], float(kp[d]), d1); }
                    d1 = simd_sum(d1);
                    if (p.softcap > 0.0f) d1 = p.softcap * tanh(d1 / p.softcap) * LOG2E;
                    if (d1 > m1) { float eo = exp2(m1 - d1); l1 = fma(l1, eo, 1.0f); m1 = d1; for (int i = 0; i < d_per_lane; ++i) { int d = lane + i * 32; o_reg1[i] = fma(o_reg1[i], eo, (d < p.dh) ? float(vp[d]) : 0.0f); } }
                    else { float ec = exp2(d1 - m1); l1 += ec; for (int i = 0; i < d_per_lane; ++i) { int d = lane + i * 32; o_reg1[i] = fma(ec, (d < p.dh) ? float(vp[d]) : 0.0f, o_reg1[i]); } }
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (act0) {
        float inv0 = (l0 > 0.0f) ? (1.0f / l0) : 0.0f;
        device float* oh0 = out + (ulong(u_off + t0) * ulong(p.n_head) + ulong(h0)) * ulong(p.dh);
        for (int i = 0; i < d_per_lane; ++i) { int d = lane + i * 32; if (d < p.dh) oh0[d] = o_reg0[i] * inv0; }
    }
    if (act1) {
        float inv1 = (l1 > 0.0f) ? (1.0f / l1) : 0.0f;
        device float* oh1 = out + (ulong(u_off + t1) * ulong(p.n_head) + ulong(h1)) * ulong(p.dh);
        for (int i = 0; i < d_per_lane; ++i) { int d = lane + i * 32; if (d < p.dh) oh1[d] = o_reg1[i] * inv1; }
    }
}

struct MtlKvAll128Params {
    device half* kc[128];
    device half* vc[128];
    int cap[128];
    ushort off[128];
    ushort len[128];
    int nb;
    int n_head;
    int n_head_kv;
    int dh;
    int rope_dim;
    float rope_theta;
    float eps;
    int neox;
    float norm_offset;
    int store_kv;
    int has_q_norm;
    int has_k_norm;
};

kernel void mtl_llm_qk_norm_rope_kv_all128(
    device float* q [[buffer(0)]],
    device float* k [[buffer(1)]],
    const device float* v [[buffer(2)]],
    const device float* q_norm_w [[buffer(3)]],
    const device float* k_norm_w [[buffer(4)]],
    const device int* d_pos [[buffer(5)]],
    const device int* d_kv_pos [[buffer(6)]],
    constant MtlKvAll128Params& p [[buffer(7)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_threadgroup]]
) {
    int h = int(tgid.x);
    int lt = int(tgid.y);
    int u = int(tgid.z);
    if (u >= p.nb || lt >= int(p.len[u])) return;
    int t = int(p.off[u]) + lt;
    int pos = d_pos[t];
    int kv_pos = d_kv_pos[t];
    int max_ctx = p.cap[u];
    int half_r = p.rope_dim >> 1;
    threadgroup float sm_v[256];
    if (h < p.n_head) {
        device float* qh = q + (ulong(t) * ulong(p.n_head) + ulong(h)) * ulong(p.dh);
        float sq = 0.0f;
        for (int d = int(lane); d < p.dh; d += 32) {
            float val = qh[d];
            sm_v[d] = val;
            sq = fma(val, val, sq);
        }
        sq = simd_sum(sq);
        if (p.has_q_norm != 0) {
            float inv = rsqrt(sq / float(p.dh) + p.eps);
            for (int d = int(lane); d < p.dh; d += 32) sm_v[d] = sm_v[d] * inv * (q_norm_w[d] + p.norm_offset);
            simdgroup_barrier(mem_flags::mem_threadgroup);
        }
        if (p.neox == 2) {
            int half_dh = p.dh >> 1;
            for (int d = int(lane); d < p.dh; d += 32) qh[d] = sm_v[d];
            for (int i = int(lane); i < half_r; i += 32) {
                float ang = float(pos) * pow(p.rope_theta, -2.0f * float(i) / float(p.dh));
                float c = cos(ang), s = sin(ang);
                float x0 = sm_v[i], x1 = sm_v[i + half_dh];
                qh[i] = x0 * c - x1 * s;
                qh[i + half_dh] = x0 * s + x1 * c;
            }
        } else {
            for (int i = int(lane); i < half_r; i += 32) {
                float ang = float(pos) * pow(p.rope_theta, -2.0f * float(i) / float(p.rope_dim));
                float c = cos(ang), s = sin(ang);
                int i0 = p.neox ? i : (2 * i);
                int i1 = p.neox ? (i + half_r) : (2 * i + 1);
                float x0 = sm_v[i0], x1 = sm_v[i1];
                qh[i0] = x0 * c - x1 * s;
                qh[i1] = x0 * s + x1 * c;
            }
            for (int d = p.rope_dim + int(lane); d < p.dh; d += 32) qh[d] = sm_v[d];
        }
    } else {
        int kh_idx = h - p.n_head;
        if (kh_idx >= p.n_head_kv) return;
        device float* kh = k + (ulong(t) * ulong(p.n_head_kv) + ulong(kh_idx)) * ulong(p.dh);
        const device float* vh = v + (ulong(t) * ulong(p.n_head_kv) + ulong(kh_idx)) * ulong(p.dh);
        float sq = 0.0f;
        for (int d = int(lane); d < p.dh; d += 32) {
            float val = kh[d];
            sm_v[d] = val;
            sq = fma(val, val, sq);
        }
        sq = simd_sum(sq);
        if (p.has_k_norm != 0) {
            float inv = rsqrt(sq / float(p.dh) + p.eps);
            for (int d = int(lane); d < p.dh; d += 32) sm_v[d] = sm_v[d] * inv * (k_norm_w[d] + p.norm_offset);
            simdgroup_barrier(mem_flags::mem_threadgroup);
        }
        if (p.neox == 2) {
            int half_dh = p.dh >> 1;
            for (int d = int(lane); d < p.dh; d += 32) kh[d] = sm_v[d];
            for (int i = int(lane); i < half_r; i += 32) {
                float ang = float(pos) * pow(p.rope_theta, -2.0f * float(i) / float(p.dh));
                float c = cos(ang), s = sin(ang);
                float x0 = sm_v[i], x1 = sm_v[i + half_dh];
                float r0 = x0 * c - x1 * s, r1 = x0 * s + x1 * c;
                kh[i] = r0; kh[i + half_dh] = r1;
                sm_v[i] = r0; sm_v[i + half_dh] = r1;
            }
        } else {
            for (int i = int(lane); i < half_r; i += 32) {
                float ang = float(pos) * pow(p.rope_theta, -2.0f * float(i) / float(p.rope_dim));
                float c = cos(ang), s = sin(ang);
                int i0 = p.neox ? i : (2 * i);
                int i1 = p.neox ? (i + half_r) : (2 * i + 1);
                float x0 = sm_v[i0], x1 = sm_v[i1];
                float r0 = x0 * c - x1 * s, r1 = x0 * s + x1 * c;
                kh[i0] = r0; kh[i1] = r1;
                sm_v[i0] = r0; sm_v[i1] = r1;
            }
            for (int d = p.rope_dim + int(lane); d < p.dh; d += 32) kh[d] = sm_v[d];
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
        if (p.store_kv != 0 && kv_pos >= 0 && kv_pos < max_ctx) {
            device half* kc = p.kc[u];
            device half* vc = p.vc[u];
            ulong off = (ulong(kv_pos) * ulong(p.n_head_kv) + ulong(kh_idx)) * ulong(p.dh);
            for (int d = int(lane); d < p.dh; d += 32) {
                kc[off + ulong(d)] = half(sm_v[d]);
                vc[off + ulong(d)] = half(vh[d]);
            }
        }
    }
}

struct MtlQsaPrepKAll128Params {
    device half* kr[128];
    device char* kp[128];
    ushort off[128];
    ushort len[128];
    int nb;
    int idx_dim;
    int kpool;
    int rope_dim;
    int max_ctx;
    float rope_theta;
    float eps;
    int neox;
    float norm_offset;
    int has_norm_w;
};

kernel void mtl_qsa_prep_k_all128(
    const device float* k_raw_in [[buffer(0)]],
    const device float* k_norm_w [[buffer(1)]],
    const device int* d_pos [[buffer(2)]],
    const device int* d_kv_pos [[buffer(3)]],
    constant MtlQsaPrepKAll128Params& p [[buffer(4)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_threadgroup]])
{
    int u = int(tgid);
    if (u >= p.nb || p.len[u] == 0u) return;
    device half* k_raw = p.kr[u];
    device char* kp_q = p.kp[u];
    int pool_cap = (p.max_ctx + p.kpool - 1) / p.kpool + 16;
    device float* kp_s = reinterpret_cast<device float*>(kp_q + ulong(pool_cap) * ulong(p.idx_dim));
    threadgroup float sm_v[128];
    float log_th = log(p.rope_theta);
    float inv_kp = 1.0f / float(p.kpool);
    int u_off = int(p.off[u]);
    int u_len = int(p.len[u]);
    for (int lt = 0; lt < u_len; ++lt) {
        int t = u_off + lt;
        int kv_pos = d_kv_pos[t];
        if (kv_pos < 0 || kv_pos >= p.max_ctx) continue;
        const device float4* kin4 = reinterpret_cast<const device float4*>(k_raw_in + ulong(t) * ulong(p.idx_dim));
        device half4* kdst4 = reinterpret_cast<device half4*>(k_raw + ulong(kv_pos & 16383) * ulong(p.idx_dim));
        kdst4[lane] = half4(kin4[lane]);
        if (((kv_pos + 1) % p.kpool) == 0) {
            simdgroup_barrier(mem_flags::mem_device);
            int blk = kv_pos / p.kpool;
            int base_kv = blk * p.kpool;
            int p0 = max(0, d_pos[t] - (p.kpool - 1));
            float4 acc = kin4[lane];
            for (int m = 0; m < p.kpool - 1; ++m) {
                const device half4* km4 = reinterpret_cast<const device half4*>(k_raw + ulong((base_kv + m) & 16383) * ulong(p.idx_dim));
                acc += float4(km4[lane]);
            }
            float4 v = acc * inv_kp;
            float sq = simd_sum(dot(v, v));
            if (p.has_norm_w != 0) {
                float inv = rsqrt(sq / float(p.idx_dim) + p.eps);
                const device float4* kw4 = reinterpret_cast<const device float4*>(k_norm_w);
                v = v * inv * (kw4[lane] + float4(p.norm_offset));
            }
            reinterpret_cast<threadgroup float4*>(sm_v)[lane] = v;
            simdgroup_barrier(mem_flags::mem_threadgroup);
            int half_r = p.rope_dim >> 1;
            int half_dh = p.idx_dim >> 1;
            float inv_d = -2.0f / float(p.neox == 2 ? p.idx_dim : p.rope_dim);
            for (int i = int(lane); i < half_r; i += 32) {
                float ang = float(p0) * exp(log_th * (float(i) * inv_d));
                float s_v = sin(ang), c_v = cos(ang);
                int i0 = (p.neox == 2) ? i : (p.neox ? i : (2 * i));
                int i1 = (p.neox == 2) ? (i + half_dh) : (p.neox ? (i + half_r) : (2 * i + 1));
                float x0 = sm_v[i0], x1 = sm_v[i1];
                sm_v[i0] = x0 * c_v - x1 * s_v;
                sm_v[i1] = x0 * s_v + x1 * c_v;
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);
            float4 vr = reinterpret_cast<threadgroup float4*>(sm_v)[lane];
            float am = max(max(abs(vr.x), abs(vr.y)), max(abs(vr.z), abs(vr.w)));
            am = simd_max(am);
            float so = (am > 1e-12f) ? (am / 127.0f) : 0.0f;
            float is = (am > 1e-12f) ? (127.0f / am) : 0.0f;
            device char* dq = kp_q + ulong(blk) * ulong(p.idx_dim) + ulong(lane) * 4ul;
            dq[0] = char(clamp(int(rint(vr.x * is)), -127, 127));
            dq[1] = char(clamp(int(rint(vr.y * is)), -127, 127));
            dq[2] = char(clamp(int(rint(vr.z * is)), -127, 127));
            dq[3] = char(clamp(int(rint(vr.w * is)), -127, 127));
            if (lane == 0u) kp_s[blk] = so;
        }
    }
}

struct MtlPleCommitAll256Params {
    device float* cp[256];
    ushort off[256];
    ushort n_acc[256];
    int nb;
    int hc_dim;
    int hist;
    int pad;
};

kernel void mtl_ple_conv_commit_all256(
    const device float* gv_normed [[buffer(0)]],
    const device int* d_path [[buffer(1)]],
    constant MtlPleCommitAll256Params& p [[buffer(2)]],
    uint2 gid [[thread_position_in_grid]])
{
    int c = int(gid.x);
    int u = int(gid.y);
    if (c >= p.hc_dim || u >= p.nb) return;
    int n_acc = int(p.n_acc[u]);
    if (n_acc <= 0) return;
    device float* cs = p.cp[u];
    const device float* gv = gv_normed + ulong(p.off[u]) * ulong(p.hc_dim);
    float ns[16];
    for (int h = 0; h < p.hist; ++h) {
        int pos = n_acc + h - p.hist;
        ns[h] = (pos >= 0) ? gv[ulong(d_path[pos]) * ulong(p.hc_dim) + ulong(c)]
                           : cs[ulong(p.hist + pos) * ulong(p.hc_dim) + ulong(c)];
    }
    for (int h = 0; h < p.hist; ++h) {
        cs[ulong(h) * ulong(p.hc_dim) + ulong(c)] = ns[h];
    }
}

struct MtlPleTreeAll256Params {
    const device float* cp[256];
    ushort off[256];
    ushort len[256];
    int nb;
    int hc_dim;
    int kern;
    int dil;
};

kernel void mtl_ple_conv_add_tree_all256(
    const device float* gv [[buffer(0)]],
    const device float* gv_normed [[buffer(1)]],
    const device float* conv_w [[buffer(2)]],
    const device int* d_parent [[buffer(3)]],
    device float* streams [[buffer(4)]],
    constant MtlPleTreeAll256Params& p [[buffer(5)]],
    uint3 gid [[thread_position_in_grid]])
{
    int c = int(gid.x);
    int t = int(gid.y);
    int u = int(gid.z);
    if (c >= p.hc_dim || u >= p.nb || t >= int(p.len[u])) return;
    const device float* cs = p.cp[u];
    int hist = (p.kern - 1) * p.dil;
    int taps[8];
    int cur = t;
    taps[p.kern - 1] = cur;
    for (int step = 1; step <= hist; ++step) {
        cur = (cur >= 0) ? d_parent[cur] : (cur - 1);
        if ((step % p.dil) == 0) taps[p.kern - 1 - (step / p.dil)] = cur;
    }
    const device float* cw = conv_w + ulong(c) * ulong(p.kern);
    ulong off_e = ulong(p.off[u]) * ulong(p.hc_dim);
    float acc = 0.0f;
    for (int k = 0; k < p.kern; ++k) {
        int nid = taps[k];
        float v = (nid >= 0) ? gv_normed[off_e + ulong(nid) * ulong(p.hc_dim) + ulong(c)]
                             : ((hist + nid >= 0 && hist + nid < hist) ? cs[ulong(hist + nid) * ulong(p.hc_dim) + ulong(c)] : 0.0f);
        acc = fma(v, cw[k], acc);
    }
    ulong idx = off_e + ulong(t) * ulong(p.hc_dim) + ulong(c);
    streams[idx] += gv[idx] + acc / (1.0f + exp(-acc));
}
