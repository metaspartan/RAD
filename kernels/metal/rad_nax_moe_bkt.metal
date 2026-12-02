struct MoeSlotConvTreeF16Params {
    int n_embd;
    int n_used;
    int B;
    int has_snap;
    int has_block_dst;
};

kernel void mtl_moe_slot_reduce_conv_res_tree_f16(
    const device half* slots [[buffer(0)]],
    const device float* conv_w [[buffer(1)]],
    const device float* hist [[buffer(2)]],
    device float* snap [[buffer(3)]],
    const device float* add_src [[buffer(4)]],
    device float* block_dst [[buffer(5)]],
    device float* out [[buffer(6)]],
    const device int* tree_parent [[buffer(7)]],
    constant MoeSlotConvTreeF16Params& p [[buffer(8)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    uint wid = tid >> 5;
    uint lane = tid & 31u;
    int c = int(tgid) * 32 + int(lane);
    threadgroup int sm_par[32];
    threadgroup float sm_rx[32][32];
    if (int(tid) < p.B) sm_par[tid] = tree_parent[tid];
    ulong e = ulong(p.n_embd);
    int b = p.B;
    int nu = p.n_used;
    if (c < p.n_embd) {
        for (int t = int(wid); t < b; t += 2) {
            const device half* sp = slots + ulong(t) * ulong(nu) * e + ulong(c);
            float s = 0.0f;
            if (nu == 8) {
                s = ((float(sp[0]) + float(sp[e])) + (float(sp[2ul * e]) + float(sp[3ul * e]))) +
                    ((float(sp[4ul * e]) + float(sp[5ul * e])) + (float(sp[6ul * e]) + float(sp[7ul * e])));
            } else {
                for (int u = 0; u < nu; ++u) s += float(sp[ulong(u) * e]);
            }
            sm_rx[t][lane] = s;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (c >= p.n_embd) return;
    const device float* wc = conv_w + ulong(c) * 4ul;
    float w0 = wc[0], w1 = wc[1], w2 = wc[2], w3 = wc[3];
    const device float* hc = hist + ulong(c) * 3ul;
    float hc0 = hc[0], hc1 = hc[1], hc2 = hc[2];
    float inv_s5 = rsqrt(5.0f);
    for (int t = int(wid); t < b; t += 2) {
        int p1 = sm_par[t];
        int p2 = (p1 >= 0) ? sm_par[p1] : -1;
        int p3 = (p2 >= 0) ? sm_par[p2] : -1;
        float x = sm_rx[t][lane];
        float h2 = (p1 >= 0) ? sm_rx[p1][lane] : hc2;
        float h1 = (p2 >= 0) ? sm_rx[p2][lane] : ((p1 >= 0) ? hc2 : hc1);
        float h0 = (p3 >= 0) ? sm_rx[p3][lane] : ((p2 >= 0) ? hc2 : ((p1 >= 0) ? hc1 : hc0));
        ulong off = ulong(t) * e + ulong(c);
        float co = (x + w0 * h0 + w1 * h1 + w2 * h2 + w3 * x) * inv_s5;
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
}
