#include "rad_ops_common.cuh"
#include "rad_sudot4_common.cuh"
#include <stdlib.h>

extern "C" int rad_mix_batch(hipStream_t s, const float* blocks, int n_blocks, int max_B, const float* cur, const float* query, const float* w0, const float* w1, const float* w2, float* out, int n_embd, int n_queries, int B, float eps);

extern "C" __global__ void qkvrg_gemv_k(const uint8_t* __restrict__ wq,
                                        const uint8_t* __restrict__ wk,
                                        const uint8_t* __restrict__ wv,
                                        const uint8_t* __restrict__ wrel,
                                        const uint8_t* __restrict__ wgate,
                                        const uint16_t* __restrict__ wsink,
                                        const uint16_t* __restrict__ wkdyn,
                                        const uint16_t* __restrict__ wvdyn,
                                        const float* __restrict__ inp0,
                                        const float* __restrict__ inp1,
                                        const float* __restrict__ inp2,
                                        float* __restrict__ q_out,
                                        float* __restrict__ k_out,
                                        float* __restrict__ v_out,
                                        float* __restrict__ r_out,
                                        float* __restrict__ gate_out,
                                        float* __restrict__ sink_out,
                                        float* __restrict__ kdyn_out,
                                        float* __restrict__ vdyn_out,
                                        int k_dim, int q_dim, int kv_dim,
                                        int r_dim, int n_head, int dyn_dim) {
    int warp = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int g_row = blockIdx.x * 8 + warp;
    int nblk = k_dim >> 5;
    size_t rb = (size_t)nblk * 34;

    if (g_row < q_dim) {
        float v = dot_q8_0_row32(wq + (size_t)g_row * rb, inp0, nblk, lane);
        if (lane == 0) q_out[g_row] = v;
        return;
    }
    g_row -= q_dim;
    if (g_row < kv_dim) {
        float v = dot_q8_0_row32(wk + (size_t)g_row * rb, inp1, nblk, lane);
        if (lane == 0) k_out[g_row] = v;
        return;
    }
    g_row -= kv_dim;
    if (g_row < kv_dim) {
        float v = dot_q8_0_row32(wv + (size_t)g_row * rb, inp2, nblk, lane);
        if (lane == 0) v_out[g_row] = v;
        return;
    }
    g_row -= kv_dim;
    if (g_row < r_dim) {
        float v = dot_q8_0_row32(wrel + (size_t)g_row * rb, inp0, nblk, lane);
        if (lane == 0) r_out[g_row] = v;
        return;
    }
    g_row -= r_dim;
    if (g_row < q_dim) {
        float v = dot_q8_0_row32(wgate + (size_t)g_row * rb, inp0, nblk, lane);
        if (lane == 0) gate_out[g_row] = v;
        return;
    }
    g_row -= q_dim;
    if (g_row < n_head) {
        const uint16_t* wr = wsink + (size_t)g_row * k_dim;
        float acc = 0.0f;
        for (int j = lane; j < k_dim; j += 32) acc = fmaf(bf16_to_fp32(wr[j]), inp0[j], acc);
        acc = warp_sum32(acc);
        if (lane == 0) sink_out[g_row] = acc;
        return;
    }
    g_row -= n_head;
    if (dyn_dim > 0) {
        if (g_row < dyn_dim) {
            const uint16_t* wr = wkdyn + (size_t)g_row * k_dim;
            float acc = 0.0f;
            for (int j = lane; j < k_dim; j += 32) acc = fmaf(bf16_to_fp32(wr[j]), inp1[j], acc);
            acc = warp_sum32(acc);
            if (lane == 0) kdyn_out[g_row] = acc;
            return;
        }
        g_row -= dyn_dim;
        if (g_row < dyn_dim) {
            const uint16_t* wr = wvdyn + (size_t)g_row * k_dim;
            float acc = 0.0f;
            for (int j = lane; j < k_dim; j += 32) acc = fmaf(bf16_to_fp32(wr[j]), inp2[j], acc);
            acc = warp_sum32(acc);
            if (lane == 0) vdyn_out[g_row] = acc;
            return;
        }
    }
}

extern "C" __global__ void kv_conv_qkvr_store_k(float* __restrict__ Q,
                                                const float* __restrict__ K_raw,
                                                const float* __restrict__ V_raw,
                                                float* __restrict__ R,
                                                const float* __restrict__ k_conv_w,
                                                const float* __restrict__ v_conv_w,
                                                const float* __restrict__ k_dyn,
                                                const float* __restrict__ v_dyn,
                                                float* __restrict__ k_hist,
                                                float* __restrict__ v_hist,
                                                const float* __restrict__ q_clip,
                                                const float* __restrict__ rel_clip,
                                                __half* __restrict__ k_cache,
                                                __half* __restrict__ v_cache,
                                                const int* __restrict__ d_pos,
                                                int is_swa, int n_head, int n_head_kv,
                                                int dh, int d_rel, int max_ctx,
                                                float qk_thresh, float rel_thresh,
                                                float log_floor, float log_alpha) {
    int h = blockIdx.x;
    int lane = threadIdx.x;
    int pos = *d_pos;
    float tau = 1.0f;
    if (!is_swa) {
        float ratio = ((float)pos + 1.0f) / log_floor;
        if (ratio < 1.0f) ratio = 1.0f;
        tau = 1.0f + log_alpha * logf(ratio);
    }

    if (h < n_head) {
        float* qh = Q + (size_t)h * dh;
        const float* qch = q_clip + (size_t)h * dh;
        float ss = 0.0f;
        float q0 = qh[lane] * qch[lane];
        float q1 = qh[lane + 32] * qch[lane + 32];
        float q2 = qh[lane + 64] * qch[lane + 64];
        float q3 = qh[lane + 96] * qch[lane + 96];
        ss = q0 * q0 + q1 * q1 + q2 * q2 + q3 * q3;
        ss = warp_sum32(ss);
        float factor = fminf(1.0f, qk_thresh / (sqrtf(__shfl(ss, 0, 32)) + 1e-6f)) * tau;
        qh[lane] = q0 * factor;
        qh[lane + 32] = q1 * factor;
        qh[lane + 64] = q2 * factor;
        qh[lane + 96] = q3 * factor;

        float* rh = R + (size_t)h * d_rel;
        const float* rch = rel_clip + (size_t)h * d_rel;
        float rv = (lane < d_rel) ? (rh[lane] * rch[lane]) : 0.0f;
        float rss = warp_sum32(rv * rv);
        float rfactor = fminf(1.0f, rel_thresh / (sqrtf(__shfl(rss, 0, 32)) + 1e-6f)) * tau;
        if (lane < d_rel) rh[lane] = rv * rfactor;
    } else if (h < n_head + n_head_kv) {
        int kh_idx = h - n_head;
        int slot = is_swa ? (pos % max_ctx) : pos;
        float sc = k_dyn ? rsqrtf(9.0f) : rsqrtf(5.0f);
        float kd0 = 0.0f, kd1 = 0.0f, kd2 = 0.0f, kd3 = 0.0f;
        float vd0 = 0.0f, vd1 = 0.0f, vd2 = 0.0f, vd3 = 0.0f;
        if (k_dyn) {
            const float* dk = k_dyn + (size_t)kh_idx * 4;
            const float* dv = v_dyn + (size_t)kh_idx * 4;
            kd0 = dk[0]; kd1 = dk[1]; kd2 = dk[2]; kd3 = dk[3];
            vd0 = dv[0]; vd1 = dv[1]; vd2 = dv[2]; vd3 = dv[3];
        }
        float kv_v[4];
        float vv_v[4];
        float kss = 0.0f, vss = 0.0f;
#pragma unroll
        for (int p = 0; p < 4; ++p) {
            int d = lane + p * 32;
            int c = kh_idx * dh + d;
            float* khc = k_hist + (size_t)c * 3;
            float kh0 = khc[0], kh1 = khc[1], kh2 = khc[2];
            float kx = K_raw[c];
            const float* kwc = k_conv_w + (size_t)c * 4;
            float kacc = kwc[0] * kh0 + kwc[1] * kh1 + kwc[2] * kh2 + kwc[3] * kx;
            if (k_dyn) kacc += kd0 * kx + kd1 * kh2 + kd2 * kh1 + kd3 * kh0;
            khc[0] = kh1; khc[1] = kh2; khc[2] = kx;
            float kout = (kx + kacc) * sc;
            kv_v[p] = kout;
            kss += kout * kout;

            float* vhc = v_hist + (size_t)c * 3;
            float vh0 = vhc[0], vh1 = vhc[1], vh2 = vhc[2];
            float vx = V_raw[c];
            const float* vwc = v_conv_w + (size_t)c * 4;
            float vacc = vwc[0] * vh0 + vwc[1] * vh1 + vwc[2] * vh2 + vwc[3] * vx;
            if (v_dyn) vacc += vd0 * vx + vd1 * vh2 + vd2 * vh1 + vd3 * vh0;
            vhc[0] = vh1; vhc[1] = vh2; vhc[2] = vx;
            float vout = (vx + vacc) * sc;
            vv_v[p] = vout;
            vss += vout * vout;
        }
        kss = warp_sum32(kss);
        vss = warp_sum32(vss);
        float kfac = fminf(1.0f, qk_thresh / (sqrtf(__shfl(kss, 0, 32)) + 1e-6f));
        float vinv = rsqrtf(__shfl(vss, 0, 32) / (float)dh + 1e-6f);
        __half* kc_slot = k_cache + ((size_t)kh_idx * max_ctx + slot) * dh;
        __half* vc_slot = v_cache + ((size_t)kh_idx * max_ctx + slot) * dh;
#pragma unroll
        for (int p = 0; p < 4; ++p) {
            int d = lane + p * 32;
            kc_slot[d] = __float2half(kv_v[p] * kfac);
            vc_slot[d] = __float2half(vv_v[p] * vinv);
        }
    }
}

extern "C" __global__ void inkling_attn_decode_gated_k(const float* __restrict__ Q,
                                                       const float* __restrict__ R,
                                                       const float* __restrict__ sinks,
                                                       const float* __restrict__ rel_bias,
                                                       const __half* __restrict__ k_cache,
                                                       const __half* __restrict__ v_cache,
                                                       const float* __restrict__ gate,
                                                       const int* __restrict__ d_pos,
                                                       float* __restrict__ out,
                                                       int n_head, int n_head_kv,
                                                       int dh, int d_rel,
                                                       int rel_extent, int swa_window,
                                                       int is_swa, int max_ctx) {
    int h = blockIdx.x;
    if (h >= n_head) return;
    int kv_h = h / (n_head / n_head_kv);
    int wid = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int nw = blockDim.x >> 5;

    __shared__ float qs[128];
    __shared__ float rs[16];
    float q_scale = rsqrtf((float)dh);
    for (int d = threadIdx.x; d < dh; d += blockDim.x) {
        qs[d] = Q[(size_t)h * dh + d] * q_scale;
    }
    if (threadIdx.x < d_rel) {
        rs[threadIdx.x] = R[(size_t)h * d_rel + threadIdx.x];
    }
    __syncthreads();

    int pos = *d_pos;
    int t_start = is_swa ? max(0, pos - swa_window + 1) : 0;
    int t_end = pos + 1;
    float sink_h = sinks[h];

    const __half* kc_h = k_cache + (size_t)kv_h * max_ctx * dh;
    const __half* vc_h = v_cache + (size_t)kv_h * max_ctx * dh;

    float m = (wid == 0) ? 0.0f : -1e30f;
    float l = (wid == 0) ? 1.0f : 0.0f;
    float o0 = 0.0f, o1 = 0.0f, o2 = 0.0f, o3 = 0.0f;
    int d0 = lane;
    int d1 = lane + 32;
    int d2 = lane + 64;
    int d3 = lane + 96;

    for (int t = t_start + wid; t < t_end; t += nw) {
        int kv_slot = is_swa ? (t % max_ctx) : t;
        const __half* kt = kc_h + (size_t)kv_slot * dh;
        float dot = qs[d0] * __half2float(kt[d0])
                  + qs[d1] * __half2float(kt[d1])
                  + qs[d2] * __half2float(kt[d2])
                  + qs[d3] * __half2float(kt[d3]);
        dot = warp_sum32(dot);
        float score = __shfl(dot, 0, 32);

        int dist = pos - t;
        float rbias = 0.0f;
        if (dist < rel_extent) {
            const float* rb = rel_bias + (size_t)dist * d_rel;
            float rp = (lane < d_rel) ? (rb[lane] * rs[lane]) : 0.0f;
            rp = warp_sum32(rp);
            rbias = __shfl(rp, 0, 32);
        }
        score += rbias - sink_h;

        float m_new = fmaxf(m, score);
        float alpha = expf(m - m_new);
        float p = expf(score - m_new);
        l = l * alpha + p;
        m = m_new;

        const __half* vt = vc_h + (size_t)kv_slot * dh;
        o0 = o0 * alpha + p * __half2float(vt[d0]);
        o1 = o1 * alpha + p * __half2float(vt[d1]);
        o2 = o2 * alpha + p * __half2float(vt[d2]);
        o3 = o3 * alpha + p * __half2float(vt[d3]);
    }

    __shared__ float sm_m[8];
    __shared__ float sm_l[8];
    __shared__ float sm_o[8][128];
    if (lane == 0) {
        sm_m[wid] = m;
        sm_l[wid] = l;
    }
    sm_o[wid][d0] = o0;
    sm_o[wid][d1] = o1;
    sm_o[wid][d2] = o2;
    sm_o[wid][d3] = o3;
    __syncthreads();

    if (wid == 0) {
        float gm = sm_m[0];
        for (int w = 1; w < nw; ++w) gm = fmaxf(gm, sm_m[w]);
        float gl = 0.0f;
        float go0 = 0.0f, go1 = 0.0f, go2 = 0.0f, go3 = 0.0f;
        for (int w = 0; w < nw; ++w) {
            float sc = expf(sm_m[w] - gm);
            gl += sm_l[w] * sc;
            go0 += sm_o[w][d0] * sc;
            go1 += sm_o[w][d1] * sc;
            go2 += sm_o[w][d2] * sc;
            go3 += sm_o[w][d3] * sc;
        }
        float inv_l = 1.0f / gl;
        float* oh = out + (size_t)h * dh;
        const float* gh = gate + (size_t)h * dh;
        oh[d0] = (go0 * inv_l) / (1.0f + expf(-gh[d0]));
        oh[d1] = (go1 * inv_l) / (1.0f + expf(-gh[d1]));
        oh[d2] = (go2 * inv_l) / (1.0f + expf(-gh[d2]));
        oh[d3] = (go3 * inv_l) / (1.0f + expf(-gh[d3]));
    }
}

extern "C" __global__ void wo_conv_res_k(const uint8_t* __restrict__ wo,
                                         const float* __restrict__ x,
                                         const float* __restrict__ conv_w,
                                         float* __restrict__ hist,
                                         const float* __restrict__ add_src,
                                         float* __restrict__ block_dst,
                                         float* __restrict__ out,
                                         int n_embd, int q_dim) {
    int warp = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int row = blockIdx.x * 8 + warp;
    if (row >= n_embd) return;
    int nblk = q_dim >> 5;
    float o = dot_q8_0_row32(wo + (size_t)row * ((size_t)nblk * 34), x, nblk, lane);
    if (lane == 0) {
        float* hc = hist + (size_t)row * 3;
        float h0 = hc[0], h1 = hc[1], h2 = hc[2];
        const float* wc = conv_w + (size_t)row * 4;
        float acc = wc[0] * h0 + wc[1] * h1 + wc[2] * h2 + wc[3] * o;
        hc[0] = h1; hc[1] = h2; hc[2] = o;
        float conv_out = (o + acc) * rsqrtf(5.0f);
        if (block_dst) {
            block_dst[row] = add_src[row];
            out[row] = conv_out;
        } else {
            out[row] = add_src[row] + conv_out;
        }
    }
}

extern "C" __global__ void moe_router_gemv_k(const float* __restrict__ w_router,
                                             const float* __restrict__ x,
                                             const float* __restrict__ bias,
                                             float* __restrict__ wtop,
                                             int* __restrict__ itop,
                                             int n_expert, int k_dim, int n_used,
                                             float route_scale) {
    __shared__ float probs[256];
    __shared__ float sel[256];
    int wid = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int nw = blockDim.x >> 5;
    for (int e = wid; e < n_expert; e += nw) {
        const float* wr = w_router + (size_t)e * k_dim;
        float acc = 0.0f;
        for (int j = lane; j < k_dim; j += 32) {
            acc = fmaf(wr[j], x[j], acc);
        }
        acc = warp_sum32(acc);
        if (lane == 0) {
            float p = 1.0f / (1.0f + expf(-acc));
            probs[e] = p;
            sel[e] = bias ? (p + bias[e]) : p;
        }
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        float wsum = 0.0f;
        for (int t = 0; t < n_used; ++t) {
            float best = -1e30f;
            int bi = 0;
            for (int i = 0; i < n_expert; ++i) {
                if (sel[i] > best) {
                    best = sel[i];
                    bi = i;
                }
            }
            sel[bi] = -1e30f;
            itop[t] = bi;
            wtop[t] = probs[bi];
            wsum += probs[bi];
        }
        float inv = route_scale / (wsum + 1e-20f);
        for (int t = 0; t < n_used; ++t) {
            wtop[t] *= inv;
        }
    }
}

extern "C" __global__ void moe_down_conv_add_nvfp4_k(const uint8_t* __restrict__ W,
                                                     const float* __restrict__ scales,
                                                     const float* __restrict__ act_in,
                                                     const int* __restrict__ itop,
                                                     const float* __restrict__ wtop,
                                                     const float* __restrict__ conv_w,
                                                     float* __restrict__ hist,
                                                     const float* __restrict__ ffn_inp,
                                                     float* __restrict__ cur_out,
                                                     int n_embd, int n_ff, int n_used) {
    int grp = threadIdx.x >> 3;
    int lane8 = threadIdx.x & 7;
    int row = blockIdx.x * 16 + grp;
    if (row >= n_embd) return;
    int nblk = n_ff >> 6;
    size_t row_bytes = (size_t)nblk * 36;
    size_t exp_bytes = (size_t)n_embd * row_bytes;
    float total = 0.0f;
    for (int slot = 0; slot < n_used; ++slot) {
        int exp_id = itop[slot];
        float w = wtop[slot] * (scales ? scales[exp_id] : 1.0f);
        const uint8_t* wrow = W + (size_t)exp_id * exp_bytes + (size_t)row * row_bytes;
        float v = dot_nvfp4_row8(wrow, act_in + (size_t)slot * n_ff, nblk, lane8);
        total = fmaf(v, w, total);
    }
    if (lane8 == 0) {
        float* hc = hist + (size_t)row * 3;
        float h0 = hc[0], h1 = hc[1], h2 = hc[2];
        const float* wc = conv_w + (size_t)row * 4;
        float acc = wc[0] * h0 + wc[1] * h1 + wc[2] * h2 + wc[3] * total;
        hc[0] = h1; hc[1] = h2; hc[2] = total;
        cur_out[row] = ffn_inp[row] + (total + acc) * rsqrtf(5.0f);
    }
}

extern "C" __global__ void moe_down_conv_add_q8_0_k(const uint8_t* __restrict__ W,
                                                    const float* __restrict__ scales,
                                                    const float* __restrict__ act_in,
                                                    const int* __restrict__ itop,
                                                    const float* __restrict__ wtop,
                                                    const float* __restrict__ conv_w,
                                                    float* __restrict__ hist,
                                                    const float* __restrict__ ffn_inp,
                                                    float* __restrict__ cur_out,
                                                    int n_embd, int n_ff, int n_used) {
    int warp = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int row = blockIdx.x * 8 + warp;
    if (row >= n_embd) return;
    int nblk = n_ff >> 5;
    size_t row_bytes = (size_t)nblk * 34;
    size_t exp_bytes = (size_t)n_embd * row_bytes;
    float total = 0.0f;
    for (int slot = 0; slot < n_used; ++slot) {
        int exp_id = itop[slot];
        float w = wtop[slot] * (scales ? scales[exp_id] : 1.0f);
        const uint8_t* wrow = W + (size_t)exp_id * exp_bytes + (size_t)row * row_bytes;
        float v = dot_q8_0_row32(wrow, act_in + (size_t)slot * n_ff, nblk, lane);
        total = fmaf(v, w, total);
    }
    if (lane == 0) {
        float* hc = hist + (size_t)row * 3;
        float h0 = hc[0], h1 = hc[1], h2 = hc[2];
        const float* wc = conv_w + (size_t)row * 4;
        float acc = wc[0] * h0 + wc[1] * h1 + wc[2] * h2 + wc[3] * total;
        hc[0] = h1; hc[1] = h2; hc[2] = total;
        cur_out[row] = ffn_inp[row] + (total + acc) * rsqrtf(5.0f);
    }
}

extern "C" int rad_qkvrg_gemv(hipStream_t s,
                              const uint8_t* wq, const uint8_t* wk, const uint8_t* wv,
                              const uint8_t* wrel, const uint8_t* wgate, const uint16_t* wsink,
                              const uint16_t* wkdyn, const uint16_t* wvdyn,
                              const float* inp0, const float* inp1, const float* inp2,
                              float* q_out, float* k_out, float* v_out,
                              float* r_out, float* gate_out, float* sink_out,
                              float* kdyn_out, float* vdyn_out,
                              int k_dim, int q_dim, int kv_dim, int r_dim, int n_head, int dyn_dim) {
    int total = q_dim + kv_dim + kv_dim + r_dim + q_dim + n_head + 2 * dyn_dim;
    qkvrg_gemv_k<<<dim3((total + 7) / 8), dim3(256), 0, s>>>(
        wq, wk, wv, wrel, wgate, wsink, wkdyn, wvdyn,
        inp0, inp1, inp2, q_out, k_out, v_out, r_out, gate_out, sink_out, kdyn_out, vdyn_out,
        k_dim, q_dim, kv_dim, r_dim, n_head, dyn_dim);
    return 0;
}

extern "C" int rad_kv_conv_qkvr_store(hipStream_t s,
                                      float* Q, const float* K_raw, const float* V_raw, float* R,
                                      const float* k_conv_w, const float* v_conv_w,
                                      const float* k_dyn, const float* v_dyn,
                                      float* k_hist, float* v_hist,
                                      const float* q_clip, const float* rel_clip,
                                      __half* k_cache, __half* v_cache,
                                      const int* d_pos, int is_swa, int n_head, int n_head_kv,
                                      int dh, int d_rel, int max_ctx,
                                      float qk_thresh, float rel_thresh, float log_floor, float log_alpha) {
    kv_conv_qkvr_store_k<<<dim3(n_head + n_head_kv), dim3(32), 0, s>>>(
        Q, K_raw, V_raw, R, k_conv_w, v_conv_w, k_dyn, v_dyn, k_hist, v_hist,
        q_clip, rel_clip, k_cache, v_cache, d_pos, is_swa, n_head, n_head_kv,
        dh, d_rel, max_ctx, qk_thresh, rel_thresh, log_floor, log_alpha);
    return 0;
}

extern "C" int rad_attn_decode_gated(hipStream_t s,
                                     const float* Q, const float* R, const float* sinks, const float* rel_bias,
                                     const __half* k_cache, const __half* v_cache, const float* gate,
                                     const int* d_pos, float* out,
                                     int n_head, int n_head_kv, int dh, int d_rel,
                                     int rel_extent, int swa_window, int is_swa, int max_ctx) {
    inkling_attn_decode_gated_k<<<dim3(n_head), dim3(256), 0, s>>>(
        Q, R, sinks, rel_bias, k_cache, v_cache, gate, d_pos, out,
        n_head, n_head_kv, dh, d_rel, rel_extent, swa_window, is_swa, max_ctx);
    return 0;
}

extern "C" int rad_wo_conv_res(hipStream_t s,
                               const uint8_t* wo, const float* x, const float* conv_w,
                               float* hist, const float* add_src, float* block_dst, float* out,
                               int n_embd, int q_dim) {
    wo_conv_res_k<<<dim3((n_embd + 7) / 8), dim3(256), 0, s>>>(
        wo, x, conv_w, hist, add_src, block_dst, out, n_embd, q_dim);
    return 0;
}

extern "C" int rad_moe_router_fused(hipStream_t s,
                                    const float* w_router, const float* x, const float* bias,
                                    float* wtop, int* itop,
                                    int n_expert, int k_dim, int n_used, float route_scale) {
    moe_router_gemv_k<<<dim3(1), dim3(256), 0, s>>>(
        w_router, x, bias, wtop, itop, n_expert, k_dim, n_used, route_scale);
    return 0;
}

extern "C" int rad_moe_down_conv_add_nvfp4(hipStream_t s,
                                           const uint8_t* W, const float* scales, const float* act_in,
                                           const int* itop, const float* wtop,
                                           const float* conv_w, float* hist,
                                           const float* ffn_inp, float* cur_out,
                                           int n_embd, int n_ff, int n_used) {
    moe_down_conv_add_nvfp4_k<<<dim3((n_embd + 15) / 16), dim3(128), 0, s>>>(
        W, scales, act_in, itop, wtop, conv_w, hist, ffn_inp, cur_out, n_embd, n_ff, n_used);
    return 0;
}

extern "C" __global__ void mix_rmsnorm_k(const float* __restrict__ blocks,
                                         int n_blocks,
                                         const float* __restrict__ cur,
                                         const float* __restrict__ query,
                                         const float* __restrict__ w0,
                                         const float* __restrict__ w1,
                                         const float* __restrict__ w2,
                                         float* __restrict__ out,
                                         int n_embd, float eps) {
    int q = blockIdx.x;
    const float* qv = query + (size_t)q * n_embd;
    float* ov = out + (size_t)q * n_embd;
    const float* nw = (q == 0) ? w0 : ((q == 1) ? w1 : w2);
    int n_states = n_blocks + 1;
    __shared__ float red[8];
    __shared__ float invs[16];
    __shared__ float scores[16];
    int wid = threadIdx.x >> 5;
    int nw_w = blockDim.x >> 5;
    float inv_sqrt_d = rsqrtf((float)n_embd);

    for (int s = 0; s < n_states; ++s) {
        const float* sv = (s < n_blocks) ? (blocks + (size_t)s * n_embd) : cur;
        float ss = 0.0f;
        float dot = 0.0f;
        for (int j = threadIdx.x; j < n_embd; j += blockDim.x) {
            float v = sv[j];
            ss += v * v;
            dot += v * qv[j];
        }
        ss = warp_sum32(ss);
        if ((threadIdx.x & 31) == 0) red[wid] = ss;
        __syncthreads();
        if (threadIdx.x == 0) {
            float t = 0.0f;
            for (int i = 0; i < nw_w; ++i) t += red[i];
            invs[s] = rsqrtf(t / (float)n_embd + 1e-6f);
        }
        __syncthreads();
        dot = warp_sum32(dot);
        if ((threadIdx.x & 31) == 0) red[wid] = dot;
        __syncthreads();
        if (threadIdx.x == 0) {
            float t = 0.0f;
            for (int i = 0; i < nw_w; ++i) t += red[i];
            scores[s] = t * invs[s] * inv_sqrt_d;
        }
        __syncthreads();
    }

    if (threadIdx.x == 0) {
        float mx = scores[0];
        for (int s = 1; s < n_states; ++s) mx = fmaxf(mx, scores[s]);
        float sum = 0.0f;
        for (int s = 0; s < n_states; ++s) {
            scores[s] = expf(scores[s] - mx);
            sum += scores[s];
        }
        float inv_sum = 1.0f / sum;
        for (int s = 0; s < n_states; ++s) {
            scores[s] *= inv_sum * invs[s];
        }
    }
    __syncthreads();

    float out_ss = 0.0f;
    for (int j = threadIdx.x; j < n_embd; j += blockDim.x) {
        float acc = 0.0f;
        for (int s = 0; s < n_blocks; ++s) {
            acc += scores[s] * blocks[(size_t)s * n_embd + j];
        }
        acc += scores[n_blocks] * cur[j];
        ov[j] = acc;
        out_ss += acc * acc;
    }
    out_ss = warp_sum32(out_ss);
    if ((threadIdx.x & 31) == 0) red[wid] = out_ss;
    __syncthreads();
    __shared__ float inv_out;
    if (threadIdx.x == 0) {
        float t = 0.0f;
        for (int i = 0; i < nw_w; ++i) t += red[i];
        inv_out = rsqrtf(t / (float)n_embd + eps);
    }
    __syncthreads();
    float io = inv_out;
    for (int j = threadIdx.x; j < n_embd; j += blockDim.x) {
        ov[j] = ov[j] * io * nw[j];
    }
}

extern "C" __global__ void loop_ctrl_down_batch_k(const float* __restrict__ cur0,
                                                  const float* __restrict__ cur1,
                                                  const float* __restrict__ cur2,
                                                  const float* __restrict__ msgs,
                                                  const float* __restrict__ wd0,
                                                  const float* __restrict__ wd1,
                                                  const float* __restrict__ wd2,
                                                  float* __restrict__ h_out,
                                                  int n_embd, int rank) {
    int r = blockIdx.x;
    int c = blockIdx.y;
    if (r >= rank) return;
    const float* cur = (c == 0) ? cur0 : ((c == 1) ? cur1 : cur2);
    const float* msg = msgs + (size_t)c * n_embd;
    const float* wd = (c == 0) ? wd0 : ((c == 1) ? wd1 : wd2);
    const float* wr = wd + (size_t)r * (2 * n_embd);
    __shared__ float red_sc[8];
    __shared__ float red_sm[8];
    __shared__ float red_ac[8];
    __shared__ float red_am[8];
    int tid = threadIdx.x;
    int wid = tid >> 5;
    int lane = tid & 31;
    int e4 = n_embd >> 2;
    const float4* c4 = reinterpret_cast<const float4*>(cur);
    const float4* m4 = reinterpret_cast<const float4*>(msg);
    const float4* wc4 = reinterpret_cast<const float4*>(wr);
    const float4* wm4 = reinterpret_cast<const float4*>(wr + n_embd);

    float sc = 0.0f, sm = 0.0f, ac = 0.0f, am = 0.0f;
    for (int j = tid; j < e4; j += 256) {
        float4 vc = c4[j];
        float4 vm = m4[j];
        float4 wcv = wc4[j];
        float4 wmv = wm4[j];
        sc = fmaf(vc.x, vc.x, fmaf(vc.y, vc.y, fmaf(vc.z, vc.z, fmaf(vc.w, vc.w, sc))));
        sm = fmaf(vm.x, vm.x, fmaf(vm.y, vm.y, fmaf(vm.z, vm.z, fmaf(vm.w, vm.w, sm))));
        ac = fmaf(wcv.x, vc.x, fmaf(wcv.y, vc.y, fmaf(wcv.z, vc.z, fmaf(wcv.w, vc.w, ac))));
        am = fmaf(wmv.x, vm.x, fmaf(wmv.y, vm.y, fmaf(wmv.z, vm.z, fmaf(wmv.w, vm.w, am))));
    }
    sc = warp_sum32(sc);
    sm = warp_sum32(sm);
    ac = warp_sum32(ac);
    am = warp_sum32(am);
    if (lane == 0) {
        red_sc[wid] = sc;
        red_sm[wid] = sm;
        red_ac[wid] = ac;
        red_am[wid] = am;
    }
    __syncthreads();
    if (tid == 0) {
        float tsc = 0.0f, tsm = 0.0f, tac = 0.0f, tam = 0.0f;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            tsc += red_sc[i];
            tsm += red_sm[i];
            tac += red_ac[i];
            tam += red_am[i];
        }
        float rc = rsqrtf(tsc / (float)n_embd + 1e-6f);
        float rm = rsqrtf(tsm / (float)n_embd + 1e-6f);
        h_out[(size_t)c * rank + r] = tac * rc + tam * rm;
    }
}

extern "C" __global__ void loop_ctrl_up_norm_batch_k(const float* __restrict__ cur0,
                                                     const float* __restrict__ cur1,
                                                     const float* __restrict__ cur2,
                                                     const float* __restrict__ msgs,
                                                     const float* __restrict__ h_in,
                                                     const float* __restrict__ wg0,
                                                     const float* __restrict__ wg1,
                                                     const float* __restrict__ wg2,
                                                     const float* __restrict__ wf0,
                                                     const float* __restrict__ wf1,
                                                     const float* __restrict__ wf2,
                                                     const float* __restrict__ nw0,
                                                     const float* __restrict__ nw1,
                                                     const float* __restrict__ nw2,
                                                     float* __restrict__ out0,
                                                     float* __restrict__ out1,
                                                     float* __restrict__ out2,
                                                     int n_embd, int rank, float eps) {
    int c = blockIdx.x;
    const float* cur = (c == 0) ? cur0 : ((c == 1) ? cur1 : cur2);
    const float* msg = msgs + (size_t)c * n_embd;
    const float* h = h_in + (size_t)c * rank;
    const float* wg = (c == 0) ? wg0 : ((c == 1) ? wg1 : wg2);
    const float* wf = (c == 0) ? wf0 : ((c == 1) ? wf1 : wf2);
    const float* nw = (c == 0) ? nw0 : ((c == 1) ? nw1 : nw2);
    float* out = (c == 0) ? out0 : ((c == 1) ? out1 : out2);

    __shared__ float hs[128];
    __shared__ float red[8];
    if (threadIdx.x < rank) hs[threadIdx.x] = h[threadIdx.x];
    __syncthreads();

    float ss = 0.0f;
    for (int i = threadIdx.x; i < n_embd; i += blockDim.x) {
        const float* wgi = wg + (size_t)i * rank;
        const float* wfi = wf + (size_t)i * rank;
        float g = 0.0f, f = 0.0f;
        for (int r = 0; r < rank; ++r) {
            float hr = hs[r];
            g = fmaf(wgi[r], hr, g);
            f = fmaf(wfi[r], hr, f);
        }
        float cv = cur[i];
        float v = cv - tanhf(f) * cv + tanhf(g) * msg[i];
        out[i] = v;
        ss += v * v;
    }
    ss = warp_sum32(ss);
    int wid = threadIdx.x >> 5;
    int nwarps = blockDim.x >> 5;
    if ((threadIdx.x & 31) == 0) red[wid] = ss;
    __syncthreads();
    __shared__ float inv;
    if (threadIdx.x == 0) {
        float t = 0.0f;
        for (int i = 0; i < nwarps; ++i) t += red[i];
        inv = rsqrtf(t / (float)n_embd + eps);
    }
    __syncthreads();
    float io = inv;
    for (int i = threadIdx.x; i < n_embd; i += blockDim.x) {
        out[i] = out[i] * io * nw[i];
    }
}

extern "C" __global__ void loop_ctrl_up_fast_k(const float* __restrict__ cur0,
                                               const float* __restrict__ cur1,
                                               const float* __restrict__ cur2,
                                               const float* __restrict__ msgs,
                                               const float* __restrict__ h_in,
                                               const float* __restrict__ wg0,
                                               const float* __restrict__ wg1,
                                               const float* __restrict__ wg2,
                                               const float* __restrict__ wf0,
                                               const float* __restrict__ wf1,
                                               const float* __restrict__ wf2,
                                               float* __restrict__ out0,
                                               float* __restrict__ out1,
                                               float* __restrict__ out2,
                                               int n_embd, int rank) {
    int warp = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int i = blockIdx.x * 8 + warp;
    int c = blockIdx.y;
    if (i >= n_embd) return;
    const float* cur = (c == 0) ? cur0 : ((c == 1) ? cur1 : cur2);
    const float* msg = msgs + (size_t)c * n_embd;
    const float* h = h_in + (size_t)c * rank;
    const float* wg = (c == 0) ? wg0 : ((c == 1) ? wg1 : wg2);
    const float* wf = (c == 0) ? wf0 : ((c == 1) ? wf1 : wf2);
    float* out = (c == 0) ? out0 : ((c == 1) ? out1 : out2);
    const float2* wgi = reinterpret_cast<const float2*>(wg + (size_t)i * rank);
    const float2* wfi = reinterpret_cast<const float2*>(wf + (size_t)i * rank);
    const float2* h2 = reinterpret_cast<const float2*>(h);
    int r2 = rank >> 1;
    float g = 0.0f, f = 0.0f;
    for (int r = lane; r < r2; r += 32) {
        float2 hr = h2[r];
        float2 gv = wgi[r];
        float2 fv = wfi[r];
        g = fmaf(gv.x, hr.x, fmaf(gv.y, hr.y, g));
        f = fmaf(fv.x, hr.x, fmaf(fv.y, hr.y, f));
    }
    g = warp_sum32(g);
    f = warp_sum32(f);
    if (lane == 0) {
        float cv = cur[i];
        out[i] = cv - tanhf(f) * cv + tanhf(g) * msg[i];
    }
}

extern "C" __global__ void rmsnorm_multi_inplace_k(float* __restrict__ out0,
                                                   float* __restrict__ out1,
                                                   float* __restrict__ out2,
                                                   const float* __restrict__ nw0,
                                                   const float* __restrict__ nw1,
                                                   const float* __restrict__ nw2,
                                                   int n_embd, float eps) {
    int c = blockIdx.x;
    float* out = (c == 0) ? out0 : ((c == 1) ? out1 : out2);
    const float* nw = (c == 0) ? nw0 : ((c == 1) ? nw1 : nw2);
    __shared__ float red[8];
    int tid = threadIdx.x;
    int wid = tid >> 5;
    int lane = tid & 31;
    int e4 = n_embd >> 2;
    float4* o4 = reinterpret_cast<float4*>(out);
    const float4* w4 = reinterpret_cast<const float4*>(nw);
    float4 reg[3];
    float ss = 0.0f;
#pragma unroll
    for (int p = 0; p < 3; ++p) {
        int j = tid + p * 256;
        if (j < e4) {
            float4 v = o4[j];
            reg[p] = v;
            ss = fmaf(v.x, v.x, fmaf(v.y, v.y, fmaf(v.z, v.z, fmaf(v.w, v.w, ss))));
        }
    }
    ss = warp_sum32(ss);
    if (lane == 0) red[wid] = ss;
    __syncthreads();
    __shared__ float inv;
    if (tid == 0) {
        float t = 0.0f;
#pragma unroll
        for (int i = 0; i < 8; ++i) t += red[i];
        inv = rsqrtf(t / (float)n_embd + eps);
    }
    __syncthreads();
    float io = inv;
#pragma unroll
    for (int p = 0; p < 3; ++p) {
        int j = tid + p * 256;
        if (j < e4) {
            float4 v = reg[p];
            float4 w = w4[j];
            o4[j] = make_float4(v.x * io * w.x, v.y * io * w.y, v.z * io * w.z, v.w * io * w.w);
        }
    }
}

extern "C" int rad_mix_rmsnorm(hipStream_t s, const float* blocks, int n_blocks, const float* cur, const float* query, const float* w0, const float* w1, const float* w2, float* out, int n_embd, int n_queries, float eps) {
    return rad_mix_batch(s, blocks, n_blocks, 1, cur, query, w0, w1, w2, out, n_embd, n_queries, 1, eps);
}

extern "C" int rad_loop_ctrl_3_norm(hipStream_t s, const float* cur0, const float* cur1, const float* cur2, const float* msgs, const float* wd0, const float* wd1, const float* wd2, const float* wg0, const float* wg1, const float* wg2, const float* wf0, const float* wf1, const float* wf2, const float* nw0, const float* nw1, const float* nw2, float* h_buf, float* out0, float* out1, float* out2, int n_embd, int rank, float eps) {
    loop_ctrl_down_batch_k<<<dim3(rank, 3), dim3(256), 0, s>>>(cur0, cur1, cur2, msgs, wd0, wd1, wd2, h_buf, n_embd, rank);
    loop_ctrl_up_fast_k<<<dim3((n_embd + 7) / 8, 3), dim3(256), 0, s>>>(cur0, cur1, cur2, msgs, h_buf, wg0, wg1, wg2, wf0, wf1, wf2, out0, out1, out2, n_embd, rank);
    rmsnorm_multi_inplace_k<<<dim3(3), dim3(256), 0, s>>>(out0, out1, out2, nw0, nw1, nw2, n_embd, eps);
    return 0;
}

extern "C" int rad_loop_ctrl_1_norm(hipStream_t s, const float* cur, const float* msg, const float* wd, const float* wg, const float* wf, const float* nw, float* h_buf, float* out, int n_embd, int rank, float eps) {
    loop_ctrl_down_batch_k<<<dim3(rank, 1), dim3(256), 0, s>>>(cur, cur, cur, msg, wd, wd, wd, h_buf, n_embd, rank);
    loop_ctrl_up_fast_k<<<dim3((n_embd + 7) / 8, 1), dim3(256), 0, s>>>(cur, cur, cur, msg, h_buf, wg, wg, wg, wf, wf, wf, out, out, out, n_embd, rank);
    rmsnorm_multi_inplace_k<<<dim3(1), dim3(256), 0, s>>>(out, out, out, nw, nw, nw, n_embd, eps);
    return 0;
}

extern "C" int rad_moe_down_conv_add_q8_0(hipStream_t s,
                                          const uint8_t* W, const float* scales, const float* act_in,
                                          const int* itop, const float* wtop,
                                          const float* conv_w, float* hist,
                                          const float* ffn_inp, float* cur_out,
                                          int n_embd, int n_ff, int n_used) {
    moe_down_conv_add_q8_0_k<<<dim3((n_embd + 7) / 8), dim3(256), 0, s>>>(
        W, scales, act_in, itop, wtop, conv_w, hist, ffn_inp, cur_out, n_embd, n_ff, n_used);
    return 0;
}

extern "C" int rad_rocm_kv_ring_mask(const void* ptr);

extern "C" __global__ void rocm_gqa_decode_dpos_k(
    const float* __restrict__ Q,
    const __half* __restrict__ K_cache,
    const __half* __restrict__ V_cache,
    const int* __restrict__ d_pos,
    float* __restrict__ O,
    int n_head, int n_head_kv, int dh, int max_ctx, int swa_window, float softcap, int ring_mask)
{
    int h = blockIdx.x;
    if (h >= n_head) return;
    int seq_len = d_pos[0] + 1;
    if (seq_len < 1) seq_len = 1;
    if (ring_mask == 0 && seq_len > max_ctx) seq_len = max_ctx;
    int kv_h = (h * n_head_kv) / n_head;
    int tid = threadIdx.x;
    int wid = tid >> 5;
    int lane = tid & 31;
    float scale = rsqrtf((float)dh);
    int k_start = (swa_window > 0 && seq_len > swa_window) ? (seq_len - swa_window) : 0;
    const float* qh = Q + (size_t)h * dh;
    __shared__ float sm_m[8];
    __shared__ float sm_l[8];
    __shared__ float sm_o[8 * 256];
    if (dh == 256) {
        const float4* q4 = reinterpret_cast<const float4*>(qh + lane * 8);
        float4 qa = q4[0], qb = q4[1];
        float qr0 = qa.x * scale, qr1 = qa.y * scale, qr2 = qa.z * scale, qr3 = qa.w * scale;
        float qr4 = qb.x * scale, qr5 = qb.y * scale, qr6 = qb.z * scale, qr7 = qb.w * scale;
        float m_w = -1e30f;
        float l_w = 0.0f;
        float a0 = 0.f, a1 = 0.f, a2 = 0.f, a3 = 0.f, a4 = 0.f, a5 = 0.f, a6 = 0.f, a7 = 0.f;
        for (int pos = k_start + wid; pos < seq_len; pos += 8) {
            int slot = ring_mask ? (pos & ring_mask) : pos;
            size_t off = ((size_t)slot * n_head_kv + kv_h) * 256u + (size_t)lane * 8u;
            uint4 kv = *reinterpret_cast<const uint4*>(K_cache + off);
            const __half2* kh2 = reinterpret_cast<const __half2*>(&kv);
            float2 k0 = __half22float2(kh2[0]);
            float2 k1 = __half22float2(kh2[1]);
            float2 k2 = __half22float2(kh2[2]);
            float2 k3 = __half22float2(kh2[3]);
            float dot = fmaf(qr0, k0.x, fmaf(qr1, k0.y, fmaf(qr2, k1.x, fmaf(qr3, k1.y,
                        fmaf(qr4, k2.x, fmaf(qr5, k2.y, fmaf(qr6, k3.x, qr7 * k3.y)))))));
#pragma unroll
            for (int sft = 16; sft > 0; sft >>= 1) dot += __shfl_xor(dot, sft, 32);
            if (softcap > 0.0f) dot = softcap * tanhf(dot / softcap);
            float d2 = dot * 1.4426950408889634f;
            uint4 vv = *reinterpret_cast<const uint4*>(V_cache + off);
            const __half2* vh2 = reinterpret_cast<const __half2*>(&vv);
            float2 v0 = __half22float2(vh2[0]);
            float2 v1 = __half22float2(vh2[1]);
            float2 v2 = __half22float2(vh2[2]);
            float2 v3 = __half22float2(vh2[3]);
            if (d2 > m_w) {
                float eo = exp2f(m_w - d2);
                l_w = fmaf(l_w, eo, 1.0f);
                m_w = d2;
                a0 = fmaf(a0, eo, v0.x); a1 = fmaf(a1, eo, v0.y);
                a2 = fmaf(a2, eo, v1.x); a3 = fmaf(a3, eo, v1.y);
                a4 = fmaf(a4, eo, v2.x); a5 = fmaf(a5, eo, v2.y);
                a6 = fmaf(a6, eo, v3.x); a7 = fmaf(a7, eo, v3.y);
            } else {
                float ec = exp2f(d2 - m_w);
                l_w += ec;
                a0 = fmaf(ec, v0.x, a0); a1 = fmaf(ec, v0.y, a1);
                a2 = fmaf(ec, v1.x, a2); a3 = fmaf(ec, v1.y, a3);
                a4 = fmaf(ec, v2.x, a4); a5 = fmaf(ec, v2.y, a5);
                a6 = fmaf(ec, v3.x, a6); a7 = fmaf(ec, v3.y, a7);
            }
        }
        if (lane == 0) { sm_m[wid] = m_w; sm_l[wid] = l_w; }
        float* ow = sm_o + wid * 256 + lane * 8;
        ow[0] = a0; ow[1] = a1; ow[2] = a2; ow[3] = a3;
        ow[4] = a4; ow[5] = a5; ow[6] = a6; ow[7] = a7;
        __syncthreads();
        float mg = sm_m[0];
#pragma unroll
        for (int w = 1; w < 8; ++w) mg = fmaxf(mg, sm_m[w]);
        float denom = 0.0f;
        float o = 0.0f;
#pragma unroll
        for (int w = 0; w < 8; ++w) {
            float wt = exp2f(sm_m[w] - mg);
            denom = fmaf(sm_l[w], wt, denom);
            o = fmaf(sm_o[w * 256 + tid], wt, o);
        }
        float inv = (denom > 0.0f) ? (1.0f / denom) : 0.0f;
        O[(size_t)h * 256u + tid] = o * inv;
        return;
    }
    __shared__ float sq[256];
    for (int d = tid; d < dh; d += 256) sq[d] = qh[d] * scale;
    __syncthreads();
    float m_w = -1e30f;
    float l_w = 0.0f;
    float acc[8];
    int d_per_lane = (dh + 31) >> 5;
    for (int i = 0; i < d_per_lane; ++i) acc[i] = 0.0f;
    for (int pos = k_start + wid; pos < seq_len; pos += 8) {
        int slot = ring_mask ? (pos & ring_mask) : pos;
        size_t off = ((size_t)slot * n_head_kv + kv_h) * dh;
        const __half* kp = K_cache + off;
        const __half* vp = V_cache + off;
        float dot = 0.0f;
        for (int i = 0; i < d_per_lane; ++i) {
            int d = lane + i * 32;
            if (d < dh) dot = fmaf(sq[d], __half2float(kp[d]), dot);
        }
        for (int sft = 16; sft > 0; sft >>= 1) dot += __shfl_xor(dot, sft, 32);
        if (softcap > 0.0f) dot = softcap * tanhf(dot / softcap);
        float d2 = dot * 1.4426950408889634f;
        if (d2 > m_w) {
            float eo = exp2f(m_w - d2);
            l_w = fmaf(l_w, eo, 1.0f);
            m_w = d2;
            for (int i = 0; i < d_per_lane; ++i) {
                int d = lane + i * 32;
                float vv = (d < dh) ? __half2float(vp[d]) : 0.0f;
                acc[i] = fmaf(acc[i], eo, vv);
            }
        } else {
            float ec = exp2f(d2 - m_w);
            l_w += ec;
            for (int i = 0; i < d_per_lane; ++i) {
                int d = lane + i * 32;
                float vv = (d < dh) ? __half2float(vp[d]) : 0.0f;
                acc[i] = fmaf(ec, vv, acc[i]);
            }
        }
    }
    if (lane == 0) { sm_m[wid] = m_w; sm_l[wid] = l_w; }
    for (int i = 0; i < d_per_lane; ++i) {
        int d = lane + i * 32;
        if (d < dh) sm_o[wid * 256 + d] = acc[i];
    }
    __syncthreads();
    if (tid < dh) {
        float mg = sm_m[0];
#pragma unroll
        for (int w = 1; w < 8; ++w) mg = fmaxf(mg, sm_m[w]);
        float denom = 0.0f;
        float o = 0.0f;
#pragma unroll
        for (int w = 0; w < 8; ++w) {
            float wt = exp2f(sm_m[w] - mg);
            denom = fmaf(sm_l[w], wt, denom);
            o = fmaf(sm_o[w * 256 + tid], wt, o);
        }
        float inv = (denom > 0.0f) ? (1.0f / denom) : 0.0f;
        O[(size_t)h * dh + tid] = o * inv;
    }
}

extern "C" __global__ void rad_llm_ple_conv_add_tile_k(
    const float* __restrict__ gv, const float* __restrict__ gv_normed, const float* __restrict__ conv_w,
    const float* __restrict__ conv_state, float* __restrict__ streams, int hc_dim, int kern, int dil, int b_cnt)
{
    int c = blockIdx.x * blockDim.x + threadIdx.x;
    int t0 = blockIdx.y * 16;
    if (c >= hc_dim || t0 >= b_cnt) return;
    int hist = (kern - 1) * dil;
    float w[8];
    const float* cw = conv_w + (size_t)c * (size_t)kern;
    for (int k = 0; k < kern; ++k) w[k] = cw[k];
    int tend = (t0 + 16 < b_cnt) ? (t0 + 16) : b_cnt;
    for (int t = t0; t < tend; ++t) {
        float acc = 0.0f;
        for (int k = 0; k < kern; ++k) {
            int st = t - (kern - 1 - k) * dil;
            float v = (st >= 0) ? gv_normed[(size_t)st * hc_dim + c] : conv_state[(size_t)(hist + st) * hc_dim + c];
            acc = fmaf(v, w[k], acc);
        }
        size_t idx = (size_t)t * hc_dim + c;
        streams[idx] += gv[idx] + acc / (1.0f + __expf(-acc));
    }
}

extern "C" __global__ void rad_llm_ple_conv_state_k(
    const float* __restrict__ gv_normed, float* __restrict__ conv_state, int hc_dim, int hist, int b_cnt)
{
    int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= hc_dim) return;
    float ns[16];
    for (int h = 0; h < hist; ++h) {
        int pos = b_cnt + h - hist;
        ns[h] = (pos >= 0) ? gv_normed[(size_t)pos * hc_dim + c] : conv_state[(size_t)(hist + pos) * hc_dim + c];
    }
    for (int h = 0; h < hist; ++h) conv_state[(size_t)h * hc_dim + c] = ns[h];
}

extern "C" void rad_rocm_ple_conv_add_fast(hipStream_t s, const float* gv, const float* gv_normed, const float* conv_w, float* conv_state, float* streams, int hc_dim, int kern, int dil, int b) {
    int hist = (kern - 1) * dil;
    rad_llm_ple_conv_add_tile_k<<<dim3((hc_dim + 255) / 256, (b + 15) / 16), dim3(256), 0, s>>>(gv, gv_normed, conv_w, conv_state, streams, hc_dim, kern, dil, b);
    if (hist > 0) rad_llm_ple_conv_state_k<<<dim3((hc_dim + 255) / 256), dim3(256), 0, s>>>(gv_normed, conv_state, hc_dim, hist, b);
}

extern "C" int rad_llm_prepack_q2_0(hipStream_t s, const uint8_t* w, int n, int k) {
    (void)s; (void)w; (void)n; (void)k;
    return 0;
}

static float* g_dpos_sk_m = nullptr;
static float* g_dpos_sk_l = nullptr;
static float* g_dpos_sk_o = nullptr;
static size_t g_dpos_sk_cap_ml = 0;
static size_t g_dpos_sk_cap_o = 0;

static bool rocm_ensure_dpos_splitk(hipStream_t s, size_t need_ml, size_t need_o) {
    if (g_dpos_sk_cap_ml >= need_ml && g_dpos_sk_cap_o >= need_o && g_dpos_sk_m && g_dpos_sk_l && g_dpos_sk_o) return true;
    hipStreamCaptureStatus cap_st = hipStreamCaptureStatusNone;
    if (hipStreamIsCapturing(s, &cap_st) == hipSuccess && cap_st != hipStreamCaptureStatusNone) return false;
    if (need_ml > g_dpos_sk_cap_ml) {
        if (g_dpos_sk_m) (void)hipFree(g_dpos_sk_m);
        if (g_dpos_sk_l) (void)hipFree(g_dpos_sk_l);
        size_t alloc_ml = need_ml < 4096u ? 4096u : need_ml;
        if (hipMalloc(&g_dpos_sk_m, alloc_ml * sizeof(float)) != hipSuccess) { g_dpos_sk_m = nullptr; g_dpos_sk_cap_ml = 0; return false; }
        if (hipMalloc(&g_dpos_sk_l, alloc_ml * sizeof(float)) != hipSuccess) { g_dpos_sk_l = nullptr; g_dpos_sk_cap_ml = 0; return false; }
        g_dpos_sk_cap_ml = alloc_ml;
    }
    if (need_o > g_dpos_sk_cap_o) {
        if (g_dpos_sk_o) (void)hipFree(g_dpos_sk_o);
        size_t alloc_o = need_o < (4096u * 256u) ? (4096u * 256u) : need_o;
        if (hipMalloc(&g_dpos_sk_o, alloc_o * sizeof(float)) != hipSuccess) { g_dpos_sk_o = nullptr; g_dpos_sk_cap_o = 0; return false; }
        g_dpos_sk_cap_o = alloc_o;
    }
    return true;
}

extern "C" void rad_rocm_prealloc_dpos_splitk(hipStream_t s) {
    (void)rocm_ensure_dpos_splitk(s, 4096u, 4096u * 256u);
}

__global__ void rocm_gqa_decode_dpos_splitk_dh256_k(
    const float* __restrict__ Q, const __half* __restrict__ K_cache, const __half* __restrict__ V_cache,
    const int* __restrict__ d_pos, int seq_len_arg,
    float* __restrict__ sk_m, float* __restrict__ sk_l, float* __restrict__ sk_o,
    int n_head, int n_head_kv, int max_ctx, int swa_window, float softcap, int n_splits)
{
    int kv_h = blockIdx.x;
    int sp = blockIdx.y;
    int wid = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int gqa = n_head / n_head_kv;
    if (kv_h >= n_head_kv || sp >= n_splits || wid >= gqa) return;
    int h = kv_h * gqa + wid;
    int seq_len = d_pos ? (d_pos[0] + 1) : seq_len_arg;
    if (seq_len < 1) seq_len = 1;
    if (seq_len > max_ctx) seq_len = max_ctx;
    int k_start = (swa_window > 0 && seq_len > swa_window) ? (seq_len - swa_window) : 0;
    int span = seq_len - k_start;
    int chunk = (span + n_splits - 1) / n_splits;
    int p0 = k_start + sp * chunk;
    int p1 = p0 + chunk;
    if (p1 > seq_len) p1 = seq_len;
    size_t sidx = (size_t)h * (size_t)n_splits + (size_t)sp;
    if (p0 >= p1) {
        if (lane == 0) { sk_m[sidx] = -1e30f; sk_l[sidx] = 0.0f; }
        return;
    }
    const float scale = 0.0625f;
    const float4* q4 = reinterpret_cast<const float4*>(Q + (size_t)h * 256u + lane * 8);
    float4 qa = q4[0], qb = q4[1];
    float qr0 = qa.x * scale, qr1 = qa.y * scale, qr2 = qa.z * scale, qr3 = qa.w * scale;
    float qr4 = qb.x * scale, qr5 = qb.y * scale, qr6 = qb.z * scale, qr7 = qb.w * scale;
    float m_w = -1e30f, l_w = 0.0f;
    float a0 = 0.f, a1 = 0.f, a2 = 0.f, a3 = 0.f, a4 = 0.f, a5 = 0.f, a6 = 0.f, a7 = 0.f;
    for (int pos = p0; pos < p1; ++pos) {
        size_t off = ((size_t)pos * n_head_kv + kv_h) * 256u + (size_t)lane * 8u;
        uint4 kv = *reinterpret_cast<const uint4*>(K_cache + off);
        const __half2* kh2 = reinterpret_cast<const __half2*>(&kv);
        float2 k0 = __half22float2(kh2[0]), k1 = __half22float2(kh2[1]);
        float2 k2 = __half22float2(kh2[2]), k3 = __half22float2(kh2[3]);
        float dot = fmaf(qr0, k0.x, fmaf(qr1, k0.y, fmaf(qr2, k1.x, fmaf(qr3, k1.y,
                    fmaf(qr4, k2.x, fmaf(qr5, k2.y, fmaf(qr6, k3.x, qr7 * k3.y)))))));
#pragma unroll
        for (int sft = 16; sft > 0; sft >>= 1) dot += __shfl_xor(dot, sft, 32);
        if (softcap > 0.0f) dot = softcap * tanhf(dot / softcap);
        float d2 = dot * 1.4426950408889634f;
        if (d2 < m_w - 26.0f) continue;
        uint4 vv = *reinterpret_cast<const uint4*>(V_cache + off);
        const __half2* vh2 = reinterpret_cast<const __half2*>(&vv);
        float2 v0 = __half22float2(vh2[0]), v1 = __half22float2(vh2[1]);
        float2 v2 = __half22float2(vh2[2]), v3 = __half22float2(vh2[3]);
        if (d2 > m_w) {
            float eo = exp2f(m_w - d2);
            l_w = fmaf(l_w, eo, 1.0f);
            m_w = d2;
            a0 = fmaf(a0, eo, v0.x); a1 = fmaf(a1, eo, v0.y);
            a2 = fmaf(a2, eo, v1.x); a3 = fmaf(a3, eo, v1.y);
            a4 = fmaf(a4, eo, v2.x); a5 = fmaf(a5, eo, v2.y);
            a6 = fmaf(a6, eo, v3.x); a7 = fmaf(a7, eo, v3.y);
        } else {
            float ec = exp2f(d2 - m_w);
            l_w += ec;
            a0 = fmaf(ec, v0.x, a0); a1 = fmaf(ec, v0.y, a1);
            a2 = fmaf(ec, v1.x, a2); a3 = fmaf(ec, v1.y, a3);
            a4 = fmaf(ec, v2.x, a4); a5 = fmaf(ec, v2.y, a5);
            a6 = fmaf(ec, v3.x, a6); a7 = fmaf(ec, v3.y, a7);
        }
    }
    if (lane == 0) { sk_m[sidx] = m_w; sk_l[sidx] = l_w; }
    float4* op = reinterpret_cast<float4*>(sk_o + sidx * 256u + lane * 8);
    op[0] = make_float4(a0, a1, a2, a3);
    op[1] = make_float4(a4, a5, a6, a7);
}

__global__ void rocm_gqa_decode_dpos_splitk_reduce_k(
    const float* __restrict__ sk_m, const float* __restrict__ sk_l, const float* __restrict__ sk_o,
    float* __restrict__ O, int n_head, int n_splits)
{
    int h = blockIdx.x;
    int tid = threadIdx.x;
    if (h >= n_head || tid >= 256) return;
    __shared__ float sm_w[128];
    __shared__ float sm_inv;
    size_t base = (size_t)h * (size_t)n_splits;
    if (tid == 0) {
        float mg = -1e30f;
        for (int sp = 0; sp < n_splits; ++sp) {
            float ms = sk_m[base + sp];
            if (ms > mg) mg = ms;
        }
        float lsum = 0.0f;
        for (int sp = 0; sp < n_splits; ++sp) {
            float ls = sk_l[base + sp];
            float w = (ls > 0.0f) ? exp2f(sk_m[base + sp] - mg) : 0.0f;
            sm_w[sp] = w;
            lsum += ls * w;
        }
        sm_inv = (lsum > 0.0f) ? (1.0f / lsum) : 0.0f;
    }
    __syncthreads();
    float acc = 0.0f;
    for (int sp = 0; sp < n_splits; ++sp) {
        float w = sm_w[sp];
        if (w > 0.0f) acc = fmaf(w, sk_o[(base + sp) * 256u + tid], acc);
    }
    O[(size_t)h * 256u + tid] = acc * sm_inv;
}

extern "C" int rad_rocm_gqa_decode_fp16_fast_dh256(
    hipStream_t s, const float* q, const __half* kc, const __half* vc,
    const int* d_pos, int seq_len_arg,
    float* sk_m, float* sk_l, float* sk_o, float* out,
    int n_head, int n_head_kv, int max_ctx, int swa_window, float softcap, int n_splits
);

extern "C" int rad_rocm_gqa_decode_splitk_dh256(hipStream_t s, const float* q, const uint16_t* kc, const uint16_t* vc, float* out, int seq_len, int n_head, int n_head_kv, int max_ctx, int swa_window, float softcap) {
    int gqa = (n_head_kv > 0) ? (n_head / n_head_kv) : 99;
    int eff = (swa_window > 0 && seq_len > swa_window) ? swa_window : seq_len;
    if (gqa < 1 || gqa > 16 || eff < 256) return 1;
    int n_splits = (eff >= 32768) ? 256 : ((eff >= 8192) ? 128 : ((eff >= 2048) ? 64 : 16));
    size_t need_ml = (size_t)n_head * (size_t)n_splits;
    if (!rocm_ensure_dpos_splitk(s, need_ml, need_ml * 256u)) return 1;
    return rad_rocm_gqa_decode_fp16_fast_dh256(
        s, q, reinterpret_cast<const __half*>(kc), reinterpret_cast<const __half*>(vc),
        nullptr, seq_len, g_dpos_sk_m, g_dpos_sk_l, g_dpos_sk_o, out,
        n_head, n_head_kv, max_ctx, swa_window, softcap, n_splits);
}

extern "C" void rad_rocm_invalidate_xi8(const void* xq);

extern "C" int rad_llm_gqa_decode_dpos(hipStream_t s, const float* q, const uint16_t* kc, const uint16_t* vc, float* out, const int* d_pos, int n_head, int n_head_kv, int dh, int max_ctx, int swa_window, float softcap) {
    rad_rocm_invalidate_xi8(out);
    int ring_mask = rad_rocm_kv_ring_mask(kc);
    int gqa = (n_head_kv > 0) ? (n_head / n_head_kv) : 99;
    int eff_max = (swa_window > 0 && max_ctx > swa_window) ? swa_window : max_ctx;
    if (dh == 256 && gqa >= 1 && gqa <= 16 && eff_max >= 256) {
        int n_splits = (eff_max >= 32768) ? 256 : ((eff_max >= 8192) ? 128 : ((eff_max >= 2048) ? 64 : 16));
        size_t need_ml = (size_t)n_head * (size_t)n_splits;
        if (rocm_ensure_dpos_splitk(s, need_ml, need_ml * 256u)) {
            return rad_rocm_gqa_decode_fp16_fast_dh256(
                s, q, reinterpret_cast<const __half*>(kc), reinterpret_cast<const __half*>(vc),
                d_pos, 0, g_dpos_sk_m, g_dpos_sk_l, g_dpos_sk_o, out,
                n_head, n_head_kv, max_ctx, swa_window, softcap, n_splits);
        }
    }
    rocm_gqa_decode_dpos_k<<<dim3(n_head), dim3(256), 0, s>>>(
        q, reinterpret_cast<const __half*>(kc), reinterpret_cast<const __half*>(vc),
        d_pos, out, n_head, n_head_kv, dh, max_ctx, swa_window, softcap, ring_mask);
    return 0;
}

static __device__ __forceinline__ size_t fsd_q4_soa_row_bytes(int nblk) {
    return (size_t)nblk * 16u + (((size_t)nblk * 2u + 15u) & ~15u);
}

static __device__ __forceinline__ float fsd_dot_q4_soa_q8_1(uint4 q4, float dw, const q8_1_blk& xb) {
    int32_t s0 = 0, s1 = 0;
    s0 = rad_sudot4(false, (int32_t)(q4.x & 0x0F0F0F0Fu), true, xb.q[0], s0, false);
    s1 = rad_sudot4(false, (int32_t)(q4.y & 0x0F0F0F0Fu), true, xb.q[1], s1, false);
    s0 = rad_sudot4(false, (int32_t)(q4.z & 0x0F0F0F0Fu), true, xb.q[2], s0, false);
    s1 = rad_sudot4(false, (int32_t)(q4.w & 0x0F0F0F0Fu), true, xb.q[3], s1, false);
    s0 = rad_sudot4(false, (int32_t)((q4.x >> 4) & 0x0F0F0F0Fu), true, xb.q[4], s0, false);
    s1 = rad_sudot4(false, (int32_t)((q4.y >> 4) & 0x0F0F0F0Fu), true, xb.q[5], s1, false);
    s0 = rad_sudot4(false, (int32_t)((q4.z >> 4) & 0x0F0F0F0Fu), true, xb.q[6], s0, false);
    s1 = rad_sudot4(false, (int32_t)((q4.w >> 4) & 0x0F0F0F0Fu), true, xb.q[7], s1, false);
    return dw * xb.d * (float)((s0 + s1) - 8 * xb.s);
}

static __device__ __forceinline__ void fsd_store_q8_1_warp(q8_1_blk* dst, float v, int lane) {
    float amax = fabsf(v);
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) amax = fmaxf(amax, __shfl_xor(amax, off, 32));
    float d = amax * (1.0f / 127.0f);
    float inv = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
    int qi = max(-127, min(127, __float2int_rn(v * inv)));
    int32_t qsum = s_warp_sum32_i(qi);
    int q1 = __shfl_down(qi, 1, 32);
    int q2 = __shfl_down(qi, 2, 32);
    int q3 = __shfl_down(qi, 3, 32);
    int32_t p4 = pack4_i8((int8_t)qi, (int8_t)q1, (int8_t)q2, (int8_t)q3);
    int32_t qword = __shfl(p4, (lane - 2) << 2, 32);
    if (lane < 10) {
        int32_t w = (lane == 0) ? __float_as_int(d) : ((lane == 1) ? qsum : qword);
        reinterpret_cast<int32_t*>(dst)[lane] = w;
    }
}

__global__ void rad_llm_gemv_f32_pair_k(
    const float* __restrict__ wa, const float* __restrict__ wb,
    const float* __restrict__ x, float* __restrict__ ya, float* __restrict__ yb,
    int n_a, int n_b, int k, int b_cnt)
{
    int wid = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int g_row = blockIdx.x * 8 + wid;
    int t = blockIdx.y;
    if (t >= b_cnt || g_row >= n_a + n_b) return;
    bool is_b = (g_row >= n_a);
    int row = is_b ? (g_row - n_a) : g_row;
    const float4* wr = reinterpret_cast<const float4*>((is_b ? wb : wa) + (size_t)row * k);
    const float4* xr = reinterpret_cast<const float4*>(x + (size_t)t * k);
    int k4 = k >> 2;
    float acc = 0.0f;
    for (int i = lane; i < k4; i += 32) {
        float4 wv = wr[i], xv = xr[i];
        acc = fmaf(wv.x, xv.x, fmaf(wv.y, xv.y, fmaf(wv.z, xv.z, fmaf(wv.w, xv.w, acc))));
    }
    acc = warp_sum32(acc);
    if (lane == 0) {
        if (is_b) yb[(size_t)t * n_b + row] = acc;
        else ya[(size_t)t * n_a + row] = acc;
    }
}

template <int NT>
__global__ void rad_llm_gu_act_q4_nt_k(
    const uint8_t* __restrict__ wg, const uint8_t* __restrict__ wu,
    const q8_1_blk* __restrict__ xq, q8_1_blk* __restrict__ act_q8,
    int n_ff, int k_dim, int act_kind)
{
    int n_tile = blockIdx.x;
    int row_base = n_tile * 32;
    if (row_base >= n_ff) return;
    int tid = threadIdx.x, wid = tid >> 5, lane = tid & 31;
    int nblk = k_dim >> 5;
    int ff_nblk = n_ff >> 5;
    size_t rbytes = fsd_q4_soa_row_bytes(nblk);
    int r0 = min(row_base + wid * 2, n_ff - 1);
    int r1 = min(row_base + wid * 2 + 1, n_ff - 1);
    const uint4* gq0 = reinterpret_cast<const uint4*>(wg + (size_t)r0 * rbytes);
    const __half* gd0 = reinterpret_cast<const __half*>(wg + (size_t)r0 * rbytes + (size_t)nblk * 16u);
    const uint4* uq0 = reinterpret_cast<const uint4*>(wu + (size_t)r0 * rbytes);
    const __half* ud0 = reinterpret_cast<const __half*>(wu + (size_t)r0 * rbytes + (size_t)nblk * 16u);
    const uint4* gq1 = reinterpret_cast<const uint4*>(wg + (size_t)r1 * rbytes);
    const __half* gd1 = reinterpret_cast<const __half*>(wg + (size_t)r1 * rbytes + (size_t)nblk * 16u);
    const uint4* uq1 = reinterpret_cast<const uint4*>(wu + (size_t)r1 * rbytes);
    const __half* ud1 = reinterpret_cast<const __half*>(wu + (size_t)r1 * rbytes + (size_t)nblk * 16u);
    __shared__ q8_1_blk smx[2][NT][32];
    float ag0[NT], ag1[NT], au0[NT], au1[NT];
#pragma unroll
    for (int m = 0; m < NT; ++m) { ag0[m]=0; ag1[m]=0; au0[m]=0; au1[m]=0; }
    uint4 g0 = make_uint4(0u, 0u, 0u, 0u), u0 = make_uint4(0u, 0u, 0u, 0u);
    uint4 g1 = make_uint4(0u, 0u, 0u, 0u), u1 = make_uint4(0u, 0u, 0u, 0u);
    __half hg0 = __float2half(0.0f), hu0 = __float2half(0.0f), hg1 = __float2half(0.0f), hu1 = __float2half(0.0f);
    if (nblk > 0) {
        if (lane < nblk) {
            g0 = gq0[lane]; u0 = uq0[lane]; g1 = gq1[lane]; u1 = uq1[lane];
            hg0 = gd0[lane]; hu0 = ud0[lane]; hg1 = gd1[lane]; hu1 = ud1[lane];
            if (wid < NT) smx[0][wid][lane] = xq[(size_t)wid * nblk + lane];
        }
        __syncthreads();
    }
    for (int b0 = 0, step = 0; b0 < nblk; b0 += 32, ++step) {
        int cur = step & 1, nxt = cur ^ 1;
        int bi = b0 + lane;
        int nb0 = b0 + 32;
        uint4 ng0 = make_uint4(0u, 0u, 0u, 0u), nu0 = make_uint4(0u, 0u, 0u, 0u);
        uint4 ng1 = make_uint4(0u, 0u, 0u, 0u), nu1 = make_uint4(0u, 0u, 0u, 0u);
        __half nhg0 = __float2half(0.0f), nhu0 = __float2half(0.0f), nhg1 = __float2half(0.0f), nhu1 = __float2half(0.0f);
        if (nb0 < nblk) {
            int nbi = nb0 + lane;
            if (nbi < nblk) {
                ng0 = gq0[nbi]; nu0 = uq0[nbi]; ng1 = gq1[nbi]; nu1 = uq1[nbi];
                nhg0 = gd0[nbi]; nhu0 = ud0[nbi]; nhg1 = gd1[nbi]; nhu1 = ud1[nbi];
                if (wid < NT) smx[nxt][wid][lane] = xq[(size_t)wid * nblk + nbi];
            }
        }
        if (bi < nblk) {
            float d_g0 = __half2float(hg0), d_u0 = __half2float(hu0);
            float d_g1 = __half2float(hg1), d_u1 = __half2float(hu1);
            int32_t g0_0 = (int32_t)(g0.x & 0x0F0F0F0Fu), g0_1 = (int32_t)(g0.y & 0x0F0F0F0Fu), g0_2 = (int32_t)(g0.z & 0x0F0F0F0Fu), g0_3 = (int32_t)(g0.w & 0x0F0F0F0Fu);
            int32_t g0_4 = (int32_t)((g0.x >> 4) & 0x0F0F0F0Fu), g0_5 = (int32_t)((g0.y >> 4) & 0x0F0F0F0Fu), g0_6 = (int32_t)((g0.z >> 4) & 0x0F0F0F0Fu), g0_7 = (int32_t)((g0.w >> 4) & 0x0F0F0F0Fu);
            int32_t u0_0 = (int32_t)(u0.x & 0x0F0F0F0Fu), u0_1 = (int32_t)(u0.y & 0x0F0F0F0Fu), u0_2 = (int32_t)(u0.z & 0x0F0F0F0Fu), u0_3 = (int32_t)(u0.w & 0x0F0F0F0Fu);
            int32_t u0_4 = (int32_t)((u0.x >> 4) & 0x0F0F0F0Fu), u0_5 = (int32_t)((u0.y >> 4) & 0x0F0F0F0Fu), u0_6 = (int32_t)((u0.z >> 4) & 0x0F0F0F0Fu), u0_7 = (int32_t)((u0.w >> 4) & 0x0F0F0F0Fu);
            int32_t g1_0 = (int32_t)(g1.x & 0x0F0F0F0Fu), g1_1 = (int32_t)(g1.y & 0x0F0F0F0Fu), g1_2 = (int32_t)(g1.z & 0x0F0F0F0Fu), g1_3 = (int32_t)(g1.w & 0x0F0F0F0Fu);
            int32_t g1_4 = (int32_t)((g1.x >> 4) & 0x0F0F0F0Fu), g1_5 = (int32_t)((g1.y >> 4) & 0x0F0F0F0Fu), g1_6 = (int32_t)((g1.z >> 4) & 0x0F0F0F0Fu), g1_7 = (int32_t)((g1.w >> 4) & 0x0F0F0F0Fu);
            int32_t u1_0 = (int32_t)(u1.x & 0x0F0F0F0Fu), u1_1 = (int32_t)(u1.y & 0x0F0F0F0Fu), u1_2 = (int32_t)(u1.z & 0x0F0F0F0Fu), u1_3 = (int32_t)(u1.w & 0x0F0F0F0Fu);
            int32_t u1_4 = (int32_t)((u1.x >> 4) & 0x0F0F0F0Fu), u1_5 = (int32_t)((u1.y >> 4) & 0x0F0F0F0Fu), u1_6 = (int32_t)((u1.z >> 4) & 0x0F0F0F0Fu), u1_7 = (int32_t)((u1.w >> 4) & 0x0F0F0F0Fu);
#pragma unroll
            for (int m = 0; m < NT; ++m) {
                q8_1_blk xb = smx[cur][m][lane];
                int32_t sg0 = 0, su0 = 0, sg1 = 0, su1 = 0;
                sg0 = rad_sudot4(false, g0_0, true, xb.q[0], sg0, false); su0 = rad_sudot4(false, u0_0, true, xb.q[0], su0, false);
                sg1 = rad_sudot4(false, g1_0, true, xb.q[0], sg1, false); su1 = rad_sudot4(false, u1_0, true, xb.q[0], su1, false);
                sg0 = rad_sudot4(false, g0_1, true, xb.q[1], sg0, false); su0 = rad_sudot4(false, u0_1, true, xb.q[1], su0, false);
                sg1 = rad_sudot4(false, g1_1, true, xb.q[1], sg1, false); su1 = rad_sudot4(false, u1_1, true, xb.q[1], su1, false);
                sg0 = rad_sudot4(false, g0_2, true, xb.q[2], sg0, false); su0 = rad_sudot4(false, u0_2, true, xb.q[2], su0, false);
                sg1 = rad_sudot4(false, g1_2, true, xb.q[2], sg1, false); su1 = rad_sudot4(false, u1_2, true, xb.q[2], su1, false);
                sg0 = rad_sudot4(false, g0_3, true, xb.q[3], sg0, false); su0 = rad_sudot4(false, u0_3, true, xb.q[3], su0, false);
                sg1 = rad_sudot4(false, g1_3, true, xb.q[3], sg1, false); su1 = rad_sudot4(false, u1_3, true, xb.q[3], su1, false);
                sg0 = rad_sudot4(false, g0_4, true, xb.q[4], sg0, false); su0 = rad_sudot4(false, u0_4, true, xb.q[4], su0, false);
                sg1 = rad_sudot4(false, g1_4, true, xb.q[4], sg1, false); su1 = rad_sudot4(false, u1_4, true, xb.q[4], su1, false);
                sg0 = rad_sudot4(false, g0_5, true, xb.q[5], sg0, false); su0 = rad_sudot4(false, u0_5, true, xb.q[5], su0, false);
                sg1 = rad_sudot4(false, g1_5, true, xb.q[5], sg1, false); su1 = rad_sudot4(false, u1_5, true, xb.q[5], su1, false);
                sg0 = rad_sudot4(false, g0_6, true, xb.q[6], sg0, false); su0 = rad_sudot4(false, u0_6, true, xb.q[6], su0, false);
                sg1 = rad_sudot4(false, g1_6, true, xb.q[6], sg1, false); su1 = rad_sudot4(false, u1_6, true, xb.q[6], su1, false);
                sg0 = rad_sudot4(false, g0_7, true, xb.q[7], sg0, false); su0 = rad_sudot4(false, u0_7, true, xb.q[7], su0, false);
                sg1 = rad_sudot4(false, g1_7, true, xb.q[7], sg1, false); su1 = rad_sudot4(false, u1_7, true, xb.q[7], su1, false);
                float x8 = (float)(8 * xb.s);
                ag0[m] = fmaf(d_g0 * xb.d, (float)sg0 - x8, ag0[m]);
                au0[m] = fmaf(d_u0 * xb.d, (float)su0 - x8, au0[m]);
                ag1[m] = fmaf(d_g1 * xb.d, (float)sg1 - x8, ag1[m]);
                au1[m] = fmaf(d_u1 * xb.d, (float)su1 - x8, au1[m]);
            }
        }
        g0 = ng0; u0 = nu0; g1 = ng1; u1 = nu1;
        hg0 = nhg0; hu0 = nhu0; hg1 = nhg1; hu1 = nhu1;
        if (nb0 < nblk) __syncthreads();
    }
    __shared__ float sm_g[NT][32];
    __shared__ float sm_u[NT][32];
#pragma unroll
    for (int m = 0; m < NT; ++m) {
        float vg0 = warp_sum32(ag0[m]), vu0 = warp_sum32(au0[m]);
        float vg1 = warp_sum32(ag1[m]), vu1 = warp_sum32(au1[m]);
        if (lane == 0) {
            sm_g[m][wid * 2 + 0] = vg0; sm_u[m][wid * 2 + 0] = vu0;
            sm_g[m][wid * 2 + 1] = vg1; sm_u[m][wid * 2 + 1] = vu1;
        }
    }
    __syncthreads();
    if (wid < NT) {
        float g = sm_g[wid][lane], u = sm_u[wid][lane];
        float yv;
        if (act_kind == 3) {
            float gc = fminf(g, 10.0f);
            float uc = fminf(fmaxf(u, -10.0f), 10.0f);
            yv = (gc / (1.0f + __expf(-gc))) * uc;
        } else if (act_kind == 1) {
            yv = 0.5f * g * (1.0f + tanhf(0.7978845608f * (g + 0.044715f * g * g * g))) * u;
        } else {
            yv = (g / (1.0f + __expf(-g))) * u;
        }
        float y = (row_base + lane < n_ff) ? yv : 0.0f;
        fsd_store_q8_1_warp(act_q8 + (size_t)wid * ff_nblk + n_tile, y, lane);
    }
}

template <int NT>
__global__ void rad_llm_pair_q4_nt_k(
    const uint8_t* __restrict__ wa, const uint8_t* __restrict__ wb,
    const q8_1_blk* __restrict__ xq, float* __restrict__ ya, float* __restrict__ yb,
    int n_a, int n_b, int k_dim)
{
    int tiles_a = (n_a + 31) >> 5;
    bool is_b = (blockIdx.x >= tiles_a);
    int n_lim = is_b ? n_b : n_a;
    int row_base = (is_b ? (blockIdx.x - tiles_a) : blockIdx.x) * 32;
    if (row_base >= n_lim) return;
    const uint8_t* W = is_b ? wb : wa;
    float* Y = is_b ? yb : ya;
    int tid = threadIdx.x, wid = tid >> 5, lane = tid & 31;
    int nblk = k_dim >> 5;
    size_t rbytes = fsd_q4_soa_row_bytes(nblk);
    const uint4* wq[4]; const __half* wd[4];
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        int r = min(row_base + wid * 4 + j, n_lim - 1);
        const uint8_t* rp = W + (size_t)r * rbytes;
        wq[j] = reinterpret_cast<const uint4*>(rp);
        wd[j] = reinterpret_cast<const __half*>(rp + (size_t)nblk * 16u);
    }
    float a0[NT], a1[NT], a2[NT], a3[NT];
#pragma unroll
    for (int m = 0; m < NT; ++m) { a0[m]=0; a1[m]=0; a2[m]=0; a3[m]=0; }
    if constexpr (NT == 1) {
        for (int bi = lane; bi < nblk; bi += 32) {
            q8_1_blk xb = xq[bi];
            a0[0] += fsd_dot_q4_soa_q8_1(wq[0][bi], __half2float(wd[0][bi]), xb);
            a1[0] += fsd_dot_q4_soa_q8_1(wq[1][bi], __half2float(wd[1][bi]), xb);
            a2[0] += fsd_dot_q4_soa_q8_1(wq[2][bi], __half2float(wd[2][bi]), xb);
            a3[0] += fsd_dot_q4_soa_q8_1(wq[3][bi], __half2float(wd[3][bi]), xb);
        }
    } else {
        __shared__ q8_1_blk smx[NT][32];
        for (int b0 = 0; b0 < nblk; b0 += 32) {
            int bi = b0 + lane;
            for (int m = wid; m < NT; m += 8) {
                if (bi < nblk) smx[m][lane] = xq[(size_t)m * nblk + bi];
            }
            __syncthreads();
            if (bi < nblk) {
                uint4 q0 = wq[0][bi], q1 = wq[1][bi], q2 = wq[2][bi], q3 = wq[3][bi];
                float d0 = __half2float(wd[0][bi]), d1 = __half2float(wd[1][bi]), d2 = __half2float(wd[2][bi]), d3 = __half2float(wd[3][bi]);
#pragma unroll
                for (int m = 0; m < NT; ++m) {
                    q8_1_blk xb = smx[m][lane];
                    a0[m] += fsd_dot_q4_soa_q8_1(q0, d0, xb);
                    a1[m] += fsd_dot_q4_soa_q8_1(q1, d1, xb);
                    a2[m] += fsd_dot_q4_soa_q8_1(q2, d2, xb);
                    a3[m] += fsd_dot_q4_soa_q8_1(q3, d3, xb);
                }
            }
            __syncthreads();
        }
    }
#pragma unroll
    for (int m = 0; m < NT; ++m) {
        float v0 = warp_sum32(a0[m]), v1 = warp_sum32(a1[m]), v2 = warp_sum32(a2[m]), v3 = warp_sum32(a3[m]);
        if (lane == 0) {
            int r0 = row_base + wid * 4;
            size_t yb_off = (size_t)m * n_lim + r0;
            if (r0 + 0 < n_lim) Y[yb_off + 0] = v0;
            if (r0 + 1 < n_lim) Y[yb_off + 1] = v1;
            if (r0 + 2 < n_lim) Y[yb_off + 2] = v2;
            if (r0 + 3 < n_lim) Y[yb_off + 3] = v3;
        }
    }
}

template <int NT>
__global__ void rad_llm_qkv_q4_nt_k(
    const uint8_t* __restrict__ wq, const uint8_t* __restrict__ wk, const uint8_t* __restrict__ wv,
    const q8_1_blk* __restrict__ xq, float* __restrict__ yq, float* __restrict__ yk, float* __restrict__ yv,
    int n_q, int n_kv, int k_dim)
{
    int tq = (n_q + 31) >> 5;
    int tk = (n_kv + 31) >> 5;
    const uint8_t* W;
    float* Y;
    int n_lim, row_base;
    if (blockIdx.x < tq) { W = wq; Y = yq; n_lim = n_q; row_base = blockIdx.x * 32; }
    else if (blockIdx.x < tq + tk) { W = wk; Y = yk; n_lim = n_kv; row_base = (blockIdx.x - tq) * 32; }
    else { W = wv; Y = yv; n_lim = n_kv; row_base = (blockIdx.x - tq - tk) * 32; }
    if (row_base >= n_lim) return;
    int tid = threadIdx.x, wid = tid >> 5, lane = tid & 31;
    int nblk = k_dim >> 5;
    size_t rbytes = fsd_q4_soa_row_bytes(nblk);
    const uint4* wqp[4]; const __half* wdp[4];
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        int r = min(row_base + wid * 4 + j, n_lim - 1);
        const uint8_t* rp = W + (size_t)r * rbytes;
        wqp[j] = reinterpret_cast<const uint4*>(rp);
        wdp[j] = reinterpret_cast<const __half*>(rp + (size_t)nblk * 16u);
    }
    __shared__ q8_1_blk smx[NT][32];
    float a0[NT], a1[NT], a2[NT], a3[NT];
#pragma unroll
    for (int m = 0; m < NT; ++m) { a0[m]=0; a1[m]=0; a2[m]=0; a3[m]=0; }
    for (int b0 = 0; b0 < nblk; b0 += 32) {
        int bi = b0 + lane;
        for (int m = wid; m < NT; m += 8) {
            if (bi < nblk) smx[m][lane] = xq[(size_t)m * nblk + bi];
        }
        __syncthreads();
        if (bi < nblk) {
            uint4 q0 = wqp[0][bi], q1 = wqp[1][bi], q2 = wqp[2][bi], q3 = wqp[3][bi];
            float d0 = __half2float(wdp[0][bi]), d1 = __half2float(wdp[1][bi]), d2 = __half2float(wdp[2][bi]), d3 = __half2float(wdp[3][bi]);
#pragma unroll
            for (int m = 0; m < NT; ++m) {
                q8_1_blk xb = smx[m][lane];
                a0[m] += fsd_dot_q4_soa_q8_1(q0, d0, xb);
                a1[m] += fsd_dot_q4_soa_q8_1(q1, d1, xb);
                a2[m] += fsd_dot_q4_soa_q8_1(q2, d2, xb);
                a3[m] += fsd_dot_q4_soa_q8_1(q3, d3, xb);
            }
        }
        __syncthreads();
    }
#pragma unroll
    for (int m = 0; m < NT; ++m) {
        float v0 = warp_sum32(a0[m]), v1 = warp_sum32(a1[m]), v2 = warp_sum32(a2[m]), v3 = warp_sum32(a3[m]);
        if (lane == 0) {
            int r0 = row_base + wid * 4;
            size_t yb_off = (size_t)m * n_lim + r0;
            if (r0 + 0 < n_lim) Y[yb_off + 0] = v0;
            if (r0 + 1 < n_lim) Y[yb_off + 1] = v1;
            if (r0 + 2 < n_lim) Y[yb_off + 2] = v2;
            if (r0 + 3 < n_lim) Y[yb_off + 3] = v3;
        }
    }
}

template <int NT>
__global__ void rad_llm_qkvg_q4_nt_k(
    const uint8_t* __restrict__ wq, const uint8_t* __restrict__ wk, const uint8_t* __restrict__ wv, const uint8_t* __restrict__ wg,
    const q8_1_blk* __restrict__ xq, float* __restrict__ yq, float* __restrict__ yk, float* __restrict__ yv, float* __restrict__ yg,
    int n_q, int n_kv, int n_g, int k_dim)
{
    int tq = (n_q + 31) >> 5;
    int tk = (n_kv + 31) >> 5;
    const uint8_t* W;
    float* Y;
    int n_lim, row_base;
    if (blockIdx.x < tq) { W = wq; Y = yq; n_lim = n_q; row_base = blockIdx.x * 32; }
    else if (blockIdx.x < tq + tk) { W = wk; Y = yk; n_lim = n_kv; row_base = (blockIdx.x - tq) * 32; }
    else if (blockIdx.x < tq + 2 * tk) { W = wv; Y = yv; n_lim = n_kv; row_base = (blockIdx.x - tq - tk) * 32; }
    else { W = wg; Y = yg; n_lim = n_g; row_base = (blockIdx.x - tq - 2 * tk) * 32; }
    if (row_base >= n_lim) return;
    int tid = threadIdx.x, wid = tid >> 5, lane = tid & 31;
    int nblk = k_dim >> 5;
    size_t rbytes = fsd_q4_soa_row_bytes(nblk);
    const uint4* wqp[4]; const __half* wdp[4];
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        int r = min(row_base + wid * 4 + j, n_lim - 1);
        const uint8_t* rp = W + (size_t)r * rbytes;
        wqp[j] = reinterpret_cast<const uint4*>(rp);
        wdp[j] = reinterpret_cast<const __half*>(rp + (size_t)nblk * 16u);
    }
    __shared__ q8_1_blk smx[NT][32];
    float a0[NT], a1[NT], a2[NT], a3[NT];
#pragma unroll
    for (int m = 0; m < NT; ++m) { a0[m]=0; a1[m]=0; a2[m]=0; a3[m]=0; }
    for (int b0 = 0; b0 < nblk; b0 += 32) {
        int bi = b0 + lane;
        for (int m = wid; m < NT; m += 8) {
            if (bi < nblk) smx[m][lane] = xq[(size_t)m * nblk + bi];
        }
        __syncthreads();
        if (bi < nblk) {
            uint4 q0 = wqp[0][bi], q1 = wqp[1][bi], q2 = wqp[2][bi], q3 = wqp[3][bi];
            float d0 = __half2float(wdp[0][bi]), d1 = __half2float(wdp[1][bi]), d2 = __half2float(wdp[2][bi]), d3 = __half2float(wdp[3][bi]);
#pragma unroll
            for (int m = 0; m < NT; ++m) {
                q8_1_blk xb = smx[m][lane];
                a0[m] += fsd_dot_q4_soa_q8_1(q0, d0, xb);
                a1[m] += fsd_dot_q4_soa_q8_1(q1, d1, xb);
                a2[m] += fsd_dot_q4_soa_q8_1(q2, d2, xb);
                a3[m] += fsd_dot_q4_soa_q8_1(q3, d3, xb);
            }
        }
        __syncthreads();
    }
#pragma unroll
    for (int m = 0; m < NT; ++m) {
        float v0 = warp_sum32(a0[m]), v1 = warp_sum32(a1[m]), v2 = warp_sum32(a2[m]), v3 = warp_sum32(a3[m]);
        if (lane == 0) {
            int r0 = row_base + wid * 4;
            size_t yb_off = (size_t)m * n_lim + r0;
            if (r0 + 0 < n_lim) Y[yb_off + 0] = v0;
            if (r0 + 1 < n_lim) Y[yb_off + 1] = v1;
            if (r0 + 2 < n_lim) Y[yb_off + 2] = v2;
            if (r0 + 3 < n_lim) Y[yb_off + 3] = v3;
        }
    }
}

static __device__ __forceinline__ size_t fsd_q6_soa_row_bytes(int nblk) {
    return (size_t)nblk * 24u + (((size_t)nblk * 2u + 15u) & ~15u);
}

static __device__ __forceinline__ float fsd_dot_q6_soa_q8_1(uint4 qlo, uint2 qhi, float dw, const q8_1_blk& xb) {
    int32_t s0 = 0, s1 = 0;
    uint32_t u0 = (qlo.x & 0x0F0F0F0Fu) | ((qhi.x & 0x03030303u) << 4);
    uint32_t u1 = (qlo.y & 0x0F0F0F0Fu) | ((qhi.x & 0x0C0C0C0Cu) << 2);
    uint32_t u2 = (qlo.z & 0x0F0F0F0Fu) | (qhi.x & 0x30303030u);
    uint32_t u3 = (qlo.w & 0x0F0F0F0Fu) | ((qhi.x & 0xC0C0C0C0u) >> 2);
    uint32_t u4 = ((qlo.x >> 4) & 0x0F0F0F0Fu) | ((qhi.y & 0x03030303u) << 4);
    uint32_t u5 = ((qlo.y >> 4) & 0x0F0F0F0Fu) | ((qhi.y & 0x0C0C0C0Cu) << 2);
    uint32_t u6 = ((qlo.z >> 4) & 0x0F0F0F0Fu) | (qhi.y & 0x30303030u);
    uint32_t u7 = ((qlo.w >> 4) & 0x0F0F0F0Fu) | ((qhi.y & 0xC0C0C0C0u) >> 2);
    s0 = rad_sudot4(false, (int32_t)u0, true, xb.q[0], s0, false);
    s1 = rad_sudot4(false, (int32_t)u1, true, xb.q[1], s1, false);
    s0 = rad_sudot4(false, (int32_t)u2, true, xb.q[2], s0, false);
    s1 = rad_sudot4(false, (int32_t)u3, true, xb.q[3], s1, false);
    s0 = rad_sudot4(false, (int32_t)u4, true, xb.q[4], s0, false);
    s1 = rad_sudot4(false, (int32_t)u5, true, xb.q[5], s1, false);
    s0 = rad_sudot4(false, (int32_t)u6, true, xb.q[6], s0, false);
    s1 = rad_sudot4(false, (int32_t)u7, true, xb.q[7], s1, false);
    return dw * xb.d * (float)((s0 + s1) - 32 * xb.s);
}

__global__ void rad_q8_0_to_q6_soa_k(const uint8_t* __restrict__ src, uint8_t* __restrict__ dst, int n, int nblk) {
    int row = blockIdx.x;
    if (row >= n) return;
    size_t src_rb = (size_t)nblk * 34u;
    size_t dst_rb = fsd_q6_soa_row_bytes(nblk);
    const uint8_t* sr = src + (size_t)row * src_rb;
    uint8_t* dr = dst + (size_t)row * dst_rb;
    uint4* dlo = reinterpret_cast<uint4*>(dr);
    uint2* dhi = reinterpret_cast<uint2*>(dr + (size_t)nblk * 16u);
    __half* dd = reinterpret_cast<__half*>(dr + (size_t)nblk * 24u);
    for (int bi = threadIdx.x; bi < nblk; bi += blockDim.x) {
        const uint8_t* bp = sr + (size_t)bi * 34u;
        uint16_t dh_bits;
        memcpy(&dh_bits, bp, 2);
        float d8 = __half2float(*reinterpret_cast<const __half*>(&dh_bits));
        int8_t q8[32];
        memcpy(q8, bp + 2, 32);
        int amax = 0;
#pragma unroll
        for (int i = 0; i < 32; ++i) {
            int a = q8[i] < 0 ? -(int)q8[i] : (int)q8[i];
            if (a > amax) amax = a;
        }
        float d6 = (amax > 0) ? (d8 * (float)amax / 31.0f) : 0.0f;
        float inv = (amax > 0) ? (31.0f / (float)amax) : 0.0f;
        uint8_t u[32];
#pragma unroll
        for (int i = 0; i < 32; ++i) {
            int v = __float2int_rn((float)q8[i] * inv);
            if (v < -32) v = -32;
            if (v > 31) v = 31;
            u[i] = (uint8_t)(v + 32);
        }
        uint32_t lx[4] = {0, 0, 0, 0};
        uint32_t hx = 0, hy = 0;
#pragma unroll
        for (int g = 0; g < 4; ++g) {
            uint32_t w = 0;
#pragma unroll
            for (int c = 0; c < 4; ++c) {
                uint8_t a = u[g * 4 + c];
                uint8_t b = u[16 + g * 4 + c];
                w |= ((uint32_t)((a & 0xFu) | ((b & 0xFu) << 4))) << (c * 8);
                hx |= ((uint32_t)((a >> 4) & 3u)) << (c * 8 + g * 2);
                hy |= ((uint32_t)((b >> 4) & 3u)) << (c * 8 + g * 2);
            }
            lx[g] = w;
        }
        dlo[bi] = make_uint4(lx[0], lx[1], lx[2], lx[3]);
        dhi[bi] = make_uint2(hx, hy);
        dd[bi] = __float2half(d6);
    }
}

template <int NT>
__global__ void gemm_q6_0_soa_sudot4_nt_k(
    const uint8_t* __restrict__ W, const q8_1_blk* __restrict__ Xq, float* __restrict__ Y, int n, int k)
{
    int row_base = blockIdx.x * 32;
    if (row_base >= n) return;
    int tid = threadIdx.x, wid = tid >> 5, lane = tid & 31;
    int nblk = k >> 5;
    size_t rbytes = fsd_q6_soa_row_bytes(nblk);
    const uint4* wlo[4];
    const uint2* whi[4];
    const __half* wd[4];
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        int r = min(row_base + wid * 4 + j, n - 1);
        const uint8_t* rp = W + (size_t)r * rbytes;
        wlo[j] = reinterpret_cast<const uint4*>(rp);
        whi[j] = reinterpret_cast<const uint2*>(rp + (size_t)nblk * 16u);
        wd[j] = reinterpret_cast<const __half*>(rp + (size_t)nblk * 24u);
    }
    float a0[NT], a1[NT], a2[NT], a3[NT];
#pragma unroll
    for (int m = 0; m < NT; ++m) { a0[m]=0; a1[m]=0; a2[m]=0; a3[m]=0; }
    if constexpr (NT == 1) {
        for (int bi = lane; bi < nblk; bi += 32) {
            q8_1_blk xb = Xq[bi];
            a0[0] += fsd_dot_q6_soa_q8_1(wlo[0][bi], whi[0][bi], __half2float(wd[0][bi]), xb);
            a1[0] += fsd_dot_q6_soa_q8_1(wlo[1][bi], whi[1][bi], __half2float(wd[1][bi]), xb);
            a2[0] += fsd_dot_q6_soa_q8_1(wlo[2][bi], whi[2][bi], __half2float(wd[2][bi]), xb);
            a3[0] += fsd_dot_q6_soa_q8_1(wlo[3][bi], whi[3][bi], __half2float(wd[3][bi]), xb);
        }
    } else {
        __shared__ q8_1_blk smx[NT][32];
        for (int b0 = 0; b0 < nblk; b0 += 32) {
            int bi = b0 + lane;
            for (int m = wid; m < NT; m += 8) {
                if (bi < nblk) smx[m][lane] = Xq[(size_t)m * nblk + bi];
            }
            __syncthreads();
            if (bi < nblk) {
                uint4 l0 = wlo[0][bi], l1 = wlo[1][bi], l2 = wlo[2][bi], l3 = wlo[3][bi];
                uint2 h0 = whi[0][bi], h1 = whi[1][bi], h2 = whi[2][bi], h3 = whi[3][bi];
                float d0 = __half2float(wd[0][bi]), d1 = __half2float(wd[1][bi]), d2 = __half2float(wd[2][bi]), d3 = __half2float(wd[3][bi]);
#pragma unroll
                for (int m = 0; m < NT; ++m) {
                    q8_1_blk xb = smx[m][lane];
                    a0[m] += fsd_dot_q6_soa_q8_1(l0, h0, d0, xb);
                    a1[m] += fsd_dot_q6_soa_q8_1(l1, h1, d1, xb);
                    a2[m] += fsd_dot_q6_soa_q8_1(l2, h2, d2, xb);
                    a3[m] += fsd_dot_q6_soa_q8_1(l3, h3, d3, xb);
                }
            }
            __syncthreads();
        }
    }
#pragma unroll
    for (int m = 0; m < NT; ++m) {
        float v0 = warp_sum32(a0[m]), v1 = warp_sum32(a1[m]), v2 = warp_sum32(a2[m]), v3 = warp_sum32(a3[m]);
        if (lane == 0) {
            int r0 = row_base + wid * 4;
            size_t yb = (size_t)m * n + r0;
            if (r0 + 0 < n) Y[yb + 0] = v0;
            if (r0 + 1 < n) Y[yb + 1] = v1;
            if (r0 + 2 < n) Y[yb + 2] = v2;
            if (r0 + 3 < n) Y[yb + 3] = v3;
        }
    }
}

struct RocmQ6CacheEntry {
    const uint8_t* src;
    uint8_t* q6;
    int n;
    int k;
};
static RocmQ6CacheEntry g_rocm_q6_cache[8] = {};
static int g_rocm_q6_count = 0;

static const uint8_t* rocm_get_q6_lm_head(hipStream_t s, const uint8_t* src, int n, int k) {
    for (int i = 0; i < g_rocm_q6_count; ++i) {
        if (g_rocm_q6_cache[i].src == src && g_rocm_q6_cache[i].n == n && g_rocm_q6_cache[i].k == k) {
            return g_rocm_q6_cache[i].q6;
        }
    }
    int nblk = k >> 5;
    size_t rb = (size_t)nblk * 24u + (((size_t)nblk * 2u + 15u) & ~15u);
    size_t bytes = (size_t)n * rb;
    uint8_t* dst = nullptr;
    if (hipMalloc(&dst, bytes) != hipSuccess || !dst) return nullptr;
    int tpb = (nblk < 256) ? ((nblk + 31) & ~31) : 256;
    if (tpb < 32) tpb = 32;
    rad_q8_0_to_q6_soa_k<<<dim3(n), dim3(tpb), 0, s>>>(src, dst, n, nblk);
    if (g_rocm_q6_count < 8) {
        g_rocm_q6_cache[g_rocm_q6_count++] = {src, dst, n, k};
    } else {
        (void)hipFree(g_rocm_q6_cache[0].q6);
        g_rocm_q6_cache[0] = {src, dst, n, k};
    }
    return dst;
}

extern "C" int rad_rocm_try_gemm_q6_lm_head(hipStream_t s, const uint8_t* W, const void* Xq, float* Y, int n, int k, int B) {
    static int enabled = -1;
    if (enabled < 0) {
        const char* ev = getenv("RAD_Q6_LM_HEAD");
        enabled = (ev && ev[0] == '0') ? 0 : 1;
    }
    if (!enabled || n < 65536 || (k & 31) != 0 || B < 1 || B > 16) return 0;
    const uint8_t* w6 = rocm_get_q6_lm_head(s, W, n, k);
    if (!w6) return 0;
    dim3 g((n + 31) / 32, 1), th(256);
    const q8_1_blk* xqb = reinterpret_cast<const q8_1_blk*>(Xq);
    switch (B) {
        case 1: gemm_q6_0_soa_sudot4_nt_k<1><<<g, th, 0, s>>>(w6, xqb, Y, n, k); return 1;
        case 2: gemm_q6_0_soa_sudot4_nt_k<2><<<g, th, 0, s>>>(w6, xqb, Y, n, k); return 1;
        case 3: gemm_q6_0_soa_sudot4_nt_k<3><<<g, th, 0, s>>>(w6, xqb, Y, n, k); return 1;
        case 4: gemm_q6_0_soa_sudot4_nt_k<4><<<g, th, 0, s>>>(w6, xqb, Y, n, k); return 1;
        case 5: gemm_q6_0_soa_sudot4_nt_k<5><<<g, th, 0, s>>>(w6, xqb, Y, n, k); return 1;
        case 6: gemm_q6_0_soa_sudot4_nt_k<6><<<g, th, 0, s>>>(w6, xqb, Y, n, k); return 1;
        case 7: gemm_q6_0_soa_sudot4_nt_k<7><<<g, th, 0, s>>>(w6, xqb, Y, n, k); return 1;
        case 8: gemm_q6_0_soa_sudot4_nt_k<8><<<g, th, 0, s>>>(w6, xqb, Y, n, k); return 1;
        case 15: gemm_q6_0_soa_sudot4_nt_k<15><<<g, th, 0, s>>>(w6, xqb, Y, n, k); return 1;
        case 16: gemm_q6_0_soa_sudot4_nt_k<16><<<g, th, 0, s>>>(w6, xqb, Y, n, k); return 1;
        default: return 0;
    }
}

template <int NB>
__global__ void rad_llm_gemv_f32_pair_batched_k(
    const float* __restrict__ wa, const float* __restrict__ wb,
    const float* __restrict__ x, float* __restrict__ ya, float* __restrict__ yb,
    int n_a, int n_b, int k)
{
    int wid = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int g_row = blockIdx.x * 4 + wid;
    if (g_row >= n_a + n_b) return;
    bool is_b = (g_row >= n_a);
    int row = is_b ? (g_row - n_a) : g_row;
    const float4* wr = reinterpret_cast<const float4*>((is_b ? wb : wa) + (size_t)row * k);
    int k4 = k >> 2;
    float acc[NB];
#pragma unroll
    for (int t = 0; t < NB; ++t) acc[t] = 0.0f;
    for (int i = lane; i < k4; i += 32) {
        float4 wv = wr[i];
#pragma unroll
        for (int t = 0; t < NB; ++t) {
            float4 xv = reinterpret_cast<const float4*>(x + (size_t)t * k)[i];
            acc[t] = fmaf(wv.x, xv.x, fmaf(wv.y, xv.y, fmaf(wv.z, xv.z, fmaf(wv.w, xv.w, acc[t]))));
        }
    }
#pragma unroll
    for (int t = 0; t < NB; ++t) {
        float v = warp_sum32(acc[t]);
        if (lane == 0) {
            if (is_b) yb[(size_t)t * n_b + row] = v;
            else ya[(size_t)t * n_a + row] = v;
        }
    }
}

extern "C" int rad_llm_gemv_f16_pair_b1(hipStream_t s, const float* wa, const float* wb, const float* x, float* ya, float* yb, int n_a, int n_b, int k) {
    if ((k & 3) != 0) return 1;
    rad_llm_gemv_f32_pair_batched_k<1><<<dim3((n_a + n_b + 3) / 4, 1), dim3(128), 0, s>>>(wa, wb, x, ya, yb, n_a, n_b, k);
    return 0;
}

extern "C" int rad_rocm_try_gemm_f32_w16_pair(hipStream_t s, const float* wa, const float* wb, const float* X, float* ya, float* yb, int n_a, int n_b, int k, int B);
extern "C" int rad_rocm_try_gemm_f32_w16_pair_wmma(hipStream_t s, const float* wa, const float* wb, const float* X, float* ya, float* yb, int n_a, int n_b, int k, int B);

extern "C" int rad_llm_gemv_f16_pair_b4(hipStream_t s, const float* wa, const float* wb, const float* x, float* ya, float* yb, int n_a, int n_b, int k, int b) {
    if (b >= 128 && rad_rocm_try_gemm_f32_w16_pair_wmma(s, wa, wb, x, ya, yb, n_a, n_b, k, b)) return 0;
    if (rad_rocm_try_gemm_f32_w16_pair(s, wa, wb, x, ya, yb, n_a, n_b, k, b)) return 0;
    if ((k & 3) != 0 || b < 1 || b > 16) return 1;
    dim3 g((n_a + n_b + 3) / 4, 1), bk(128);
    switch (b) {
        case 1: rad_llm_gemv_f32_pair_batched_k<1><<<g, bk, 0, s>>>(wa, wb, x, ya, yb, n_a, n_b, k); return 0;
        case 2: rad_llm_gemv_f32_pair_batched_k<2><<<g, bk, 0, s>>>(wa, wb, x, ya, yb, n_a, n_b, k); return 0;
        case 3: rad_llm_gemv_f32_pair_batched_k<3><<<g, bk, 0, s>>>(wa, wb, x, ya, yb, n_a, n_b, k); return 0;
        case 4: rad_llm_gemv_f32_pair_batched_k<4><<<g, bk, 0, s>>>(wa, wb, x, ya, yb, n_a, n_b, k); return 0;
        case 5: rad_llm_gemv_f32_pair_batched_k<5><<<g, bk, 0, s>>>(wa, wb, x, ya, yb, n_a, n_b, k); return 0;
        case 6: rad_llm_gemv_f32_pair_batched_k<6><<<g, bk, 0, s>>>(wa, wb, x, ya, yb, n_a, n_b, k); return 0;
        case 7: rad_llm_gemv_f32_pair_batched_k<7><<<g, bk, 0, s>>>(wa, wb, x, ya, yb, n_a, n_b, k); return 0;
        case 8: rad_llm_gemv_f32_pair_batched_k<8><<<g, bk, 0, s>>>(wa, wb, x, ya, yb, n_a, n_b, k); return 0;
        default: break;
    }
    rad_llm_gemv_f32_pair_k<<<dim3((n_a + n_b + 7) / 8, b), dim3(256), 0, s>>>(wa, wb, x, ya, yb, n_a, n_b, k, b);
    return 0;
}

extern "C" int rad_dflash2_qkv_q8_rocm(hipStream_t s, const uint8_t* wq, const uint8_t* wk, const uint8_t* wv, const void* xq, float* q, float* k, float* v, int n_q, int n_kv, int k_dim, int b);
extern "C" int rad_dflash2_pair_q8_rocm(hipStream_t s, const uint8_t* wa, const uint8_t* wb, const void* xq, float* ya, float* yb, int n_a, int n_b, int k_dim, int b);
extern "C" int rad_dflash2_gu_act_q8_rocm(hipStream_t s, const uint8_t* w_gate, const uint8_t* w_up, const void* xq, void* act_q8, int n_ff, int k_dim, int b, int act_kind);
extern "C" int rad_rocm_pair_q4_wmma_b16_32(hipStream_t s, const uint8_t* wa, const uint8_t* wb, const void* Xq, float* ya, float* yb, int n_a, int n_b, int k, int B);
extern "C" int rad_rocm_qkv_q4_wmma_b16_32(hipStream_t s, const uint8_t* wq, const uint8_t* wk, const uint8_t* wv, const void* Xq, float* yq, float* yk, float* yv, int n_q, int n_kv, int k, int B);
extern "C" int rad_rocm_qkvg_q4_wmma_b16_32(hipStream_t s, const uint8_t* wq, const uint8_t* wk, const uint8_t* wv, const uint8_t* wg, const void* Xq, float* yq, float* yk, float* yv, float* yg, int n_q, int n_kv, int n_g, int k, int B);
extern "C" int rad_rocm_gu_act_q4_wmma_b16_32(hipStream_t s, const uint8_t* wg, const uint8_t* wu, const void* Xq, void* act_q8, int n_ff, int k, int B, int act_kind);

static inline int fsd_wmma_min_b() {
    static int v = -1;
    if (v < 0) {
        const char* ev = getenv("RAD_WMMA_MIN_B");
        v = (ev && ev[0]) ? atoi(ev) : 9;
    }
    return v;
}

extern "C" int rad_rocm_gu_act_q4_f32_fp8(hipStream_t s, const uint8_t* wg, const uint8_t* wu, const float* x_f32, float* act_out, int n_ff, int k, int B, int act_kind);
extern "C" int rad_rocm_gu_act_q4_q8_fp8_b64(hipStream_t s, const uint8_t* wg, const uint8_t* wu, const void* xq, void* act_q8, int n_ff, int k, int B, int act_kind);

extern "C" int rad_llm_gu_act_q4_b4(hipStream_t s, const uint8_t* w_gate, const uint8_t* w_up, const void* xq, void* act_q8, int n_ff, int k_dim, int b, int act_kind) {
    if ((act_kind & 0x100) != 0) {
        return rad_rocm_gu_act_q4_f32_fp8(s, w_gate, w_up, reinterpret_cast<const float*>(xq), reinterpret_cast<float*>(act_q8), n_ff, k_dim, b, act_kind & 0x2FF);
    }
    rad_rocm_invalidate_xi8(act_q8);
    if (k_dim < 0) return rad_dflash2_gu_act_q8_rocm(s, w_gate, w_up, xq, act_q8, n_ff, -k_dim, b, act_kind);
    if (k_dim <= 0 || (n_ff & 31) != 0 || (k_dim & 31) != 0) return 1;
    if (b >= 33 && b <= 64 && (n_ff & 63) == 0 && (k_dim & 63) == 0 && rad_rocm_gu_act_q4_q8_fp8_b64(s, w_gate, w_up, xq, act_q8, n_ff, k_dim, b, act_kind) == 0) {
        return 0;
    }
    if (b >= fsd_wmma_min_b() && b <= 128) {
        return rad_rocm_gu_act_q4_wmma_b16_32(s, w_gate, w_up, xq, act_q8, n_ff, k_dim, b, act_kind);
    }
    dim3 g((n_ff + 31) / 32, 1), th(512);
    const q8_1_blk* xqb = reinterpret_cast<const q8_1_blk*>(xq);
    q8_1_blk* oqb = reinterpret_cast<q8_1_blk*>(act_q8);
    switch (b) {
        case 2: rad_llm_gu_act_q4_nt_k<2><<<g, th, 0, s>>>(w_gate, w_up, xqb, oqb, n_ff, k_dim, act_kind); return 0;
        case 3: rad_llm_gu_act_q4_nt_k<3><<<g, th, 0, s>>>(w_gate, w_up, xqb, oqb, n_ff, k_dim, act_kind); return 0;
        case 4: rad_llm_gu_act_q4_nt_k<4><<<g, th, 0, s>>>(w_gate, w_up, xqb, oqb, n_ff, k_dim, act_kind); return 0;
        case 5: rad_llm_gu_act_q4_nt_k<5><<<g, th, 0, s>>>(w_gate, w_up, xqb, oqb, n_ff, k_dim, act_kind); return 0;
        case 6: rad_llm_gu_act_q4_nt_k<6><<<g, th, 0, s>>>(w_gate, w_up, xqb, oqb, n_ff, k_dim, act_kind); return 0;
        case 7: rad_llm_gu_act_q4_nt_k<7><<<g, th, 0, s>>>(w_gate, w_up, xqb, oqb, n_ff, k_dim, act_kind); return 0;
        case 8: rad_llm_gu_act_q4_nt_k<8><<<g, th, 0, s>>>(w_gate, w_up, xqb, oqb, n_ff, k_dim, act_kind); return 0;
        default: return 1;
    }
}

template <int NT>
__global__ void rad_llm_pair_q4_lv_nt_k(
    const uint8_t* __restrict__ wa, const uint8_t* __restrict__ wb,
    const q8_1_blk* __restrict__ xq, float* __restrict__ ya, float* __restrict__ yb,
    int n_a, int n_b, int k_dim)
{
    int tiles_a = (n_a + 15) >> 4;
    bool is_b = (blockIdx.x >= tiles_a);
    int n_lim = is_b ? n_b : n_a;
    int row_base = (is_b ? (blockIdx.x - tiles_a) : blockIdx.x) * 16;
    if (row_base >= n_lim) return;
    const uint8_t* W = is_b ? wb : wa;
    float* Y = is_b ? yb : ya;
    int tid = threadIdx.x, wid = tid >> 5, lane = tid & 31;
    int nblk = k_dim >> 5;
    size_t rbytes = fsd_q4_soa_row_bytes(nblk);
    int r0 = row_base + wid * 2;
    int r1 = r0 + 1;
    const uint8_t* rp0 = W + (size_t)min(r0, n_lim - 1) * rbytes;
    const uint8_t* rp1 = W + (size_t)min(r1, n_lim - 1) * rbytes;
    const uint4* wq0 = reinterpret_cast<const uint4*>(rp0);
    const __half* wd0 = reinterpret_cast<const __half*>(rp0 + (size_t)nblk * 16u);
    const uint4* wq1 = reinterpret_cast<const uint4*>(rp1);
    const __half* wd1 = reinterpret_cast<const __half*>(rp1 + (size_t)nblk * 16u);
    float a0[NT], a1[NT];
#pragma unroll
    for (int m = 0; m < NT; ++m) { a0[m] = 0.0f; a1[m] = 0.0f; }
    __shared__ q8_1_blk smx[2][NT][32];
    uint4 q0 = make_uint4(0u, 0u, 0u, 0u), q1 = make_uint4(0u, 0u, 0u, 0u);
    __half hd0 = __float2half(0.0f), hd1 = __float2half(0.0f);
    if (nblk > 0) {
        if (lane < nblk) {
            q0 = wq0[lane]; q1 = wq1[lane];
            hd0 = wd0[lane]; hd1 = wd1[lane];
            for (int m = wid; m < NT; m += 8) smx[0][m][lane] = xq[(size_t)m * nblk + lane];
        }
        __syncthreads();
    }
    for (int b0 = 0, step = 0; b0 < nblk; b0 += 32, ++step) {
        int cur = step & 1, nxt = cur ^ 1;
        int bi = b0 + lane;
        int nb0 = b0 + 32;
        uint4 nq0 = make_uint4(0u, 0u, 0u, 0u), nq1 = make_uint4(0u, 0u, 0u, 0u);
        __half nhd0 = __float2half(0.0f), nhd1 = __float2half(0.0f);
        if (nb0 < nblk) {
            int nbi = nb0 + lane;
            if (nbi < nblk) {
                nq0 = wq0[nbi]; nq1 = wq1[nbi];
                nhd0 = wd0[nbi]; nhd1 = wd1[nbi];
                for (int m = wid; m < NT; m += 8) smx[nxt][m][lane] = xq[(size_t)m * nblk + nbi];
            }
        }
        if (bi < nblk) {
            float d0 = __half2float(hd0), d1 = __half2float(hd1);
            int32_t a0_0 = (int32_t)(q0.x & 0x0F0F0F0Fu), a0_1 = (int32_t)(q0.y & 0x0F0F0F0Fu);
            int32_t a0_2 = (int32_t)(q0.z & 0x0F0F0F0Fu), a0_3 = (int32_t)(q0.w & 0x0F0F0F0Fu);
            int32_t a0_4 = (int32_t)((q0.x >> 4) & 0x0F0F0F0Fu), a0_5 = (int32_t)((q0.y >> 4) & 0x0F0F0F0Fu);
            int32_t a0_6 = (int32_t)((q0.z >> 4) & 0x0F0F0F0Fu), a0_7 = (int32_t)((q0.w >> 4) & 0x0F0F0F0Fu);
            int32_t a1_0 = (int32_t)(q1.x & 0x0F0F0F0Fu), a1_1 = (int32_t)(q1.y & 0x0F0F0F0Fu);
            int32_t a1_2 = (int32_t)(q1.z & 0x0F0F0F0Fu), a1_3 = (int32_t)(q1.w & 0x0F0F0F0Fu);
            int32_t a1_4 = (int32_t)((q1.x >> 4) & 0x0F0F0F0Fu), a1_5 = (int32_t)((q1.y >> 4) & 0x0F0F0F0Fu);
            int32_t a1_6 = (int32_t)((q1.z >> 4) & 0x0F0F0F0Fu), a1_7 = (int32_t)((q1.w >> 4) & 0x0F0F0F0Fu);
#pragma unroll
            for (int m = 0; m < NT; ++m) {
                q8_1_blk xb = smx[cur][m][lane];
                int32_t s0 = 0, s1 = 0;
                s0 = rad_sudot4(false, a0_0, true, xb.q[0], s0, false);
                s1 = rad_sudot4(false, a1_0, true, xb.q[0], s1, false);
                s0 = rad_sudot4(false, a0_1, true, xb.q[1], s0, false);
                s1 = rad_sudot4(false, a1_1, true, xb.q[1], s1, false);
                s0 = rad_sudot4(false, a0_2, true, xb.q[2], s0, false);
                s1 = rad_sudot4(false, a1_2, true, xb.q[2], s1, false);
                s0 = rad_sudot4(false, a0_3, true, xb.q[3], s0, false);
                s1 = rad_sudot4(false, a1_3, true, xb.q[3], s1, false);
                s0 = rad_sudot4(false, a0_4, true, xb.q[4], s0, false);
                s1 = rad_sudot4(false, a1_4, true, xb.q[4], s1, false);
                s0 = rad_sudot4(false, a0_5, true, xb.q[5], s0, false);
                s1 = rad_sudot4(false, a1_5, true, xb.q[5], s1, false);
                s0 = rad_sudot4(false, a0_6, true, xb.q[6], s0, false);
                s1 = rad_sudot4(false, a1_6, true, xb.q[6], s1, false);
                s0 = rad_sudot4(false, a0_7, true, xb.q[7], s0, false);
                s1 = rad_sudot4(false, a1_7, true, xb.q[7], s1, false);
                float x8 = (float)(8 * xb.s);
                a0[m] = fmaf(d0 * xb.d, (float)s0 - x8, a0[m]);
                a1[m] = fmaf(d1 * xb.d, (float)s1 - x8, a1[m]);
            }
        }
        q0 = nq0; q1 = nq1;
        hd0 = nhd0; hd1 = nhd1;
        if (nb0 < nblk) __syncthreads();
    }
#pragma unroll
    for (int m = 0; m < NT; ++m) {
        float v0 = warp_sum32(a0[m]);
        float v1 = warp_sum32(a1[m]);
        if (lane == 0) {
            size_t yb_off = (size_t)m * n_lim;
            if (r0 < n_lim) Y[yb_off + r0] = v0;
            if (r1 < n_lim) Y[yb_off + r1] = v1;
        }
    }
}

extern "C" int rad_llm_pair_q4_b14(hipStream_t s, const uint8_t* wa, const uint8_t* wb, const void* xq, float* ya, float* yb, int n_a, int n_b, int k, int b) {
    rad_rocm_invalidate_xi8(ya);
    rad_rocm_invalidate_xi8(yb);
    if (k < 0) return rad_dflash2_pair_q8_rocm(s, wa, wb, xq, ya, yb, n_a, n_b, -k, b);
    if (k <= 0 || (k & 31) != 0) return 1;
    if (b >= fsd_wmma_min_b() && b <= 128) {
        return rad_rocm_pair_q4_wmma_b16_32(s, wa, wb, xq, ya, yb, n_a, n_b, k, b);
    }
    dim3 g((n_a + 31) / 32 + (n_b + 31) / 32, 1), th(256);
    dim3 glv((n_a + 15) / 16 + (n_b + 15) / 16, 1);
    const q8_1_blk* xqb = reinterpret_cast<const q8_1_blk*>(xq);
    switch (b) {
        case 1: rad_llm_pair_q4_nt_k<1><<<g, th, 0, s>>>(wa, wb, xqb, ya, yb, n_a, n_b, k); return 0;
        case 2: rad_llm_pair_q4_nt_k<2><<<g, th, 0, s>>>(wa, wb, xqb, ya, yb, n_a, n_b, k); return 0;
        case 3: rad_llm_pair_q4_nt_k<3><<<g, th, 0, s>>>(wa, wb, xqb, ya, yb, n_a, n_b, k); return 0;
        case 4: rad_llm_pair_q4_nt_k<4><<<g, th, 0, s>>>(wa, wb, xqb, ya, yb, n_a, n_b, k); return 0;
        case 5: rad_llm_pair_q4_nt_k<5><<<g, th, 0, s>>>(wa, wb, xqb, ya, yb, n_a, n_b, k); return 0;
        case 6: rad_llm_pair_q4_lv_nt_k<6><<<glv, th, 0, s>>>(wa, wb, xqb, ya, yb, n_a, n_b, k); return 0;
        case 7: rad_llm_pair_q4_lv_nt_k<7><<<glv, th, 0, s>>>(wa, wb, xqb, ya, yb, n_a, n_b, k); return 0;
        case 8: rad_llm_pair_q4_lv_nt_k<8><<<glv, th, 0, s>>>(wa, wb, xqb, ya, yb, n_a, n_b, k); return 0;
        default: return 1;
    }
}

template <int NT>
__global__ void rad_llm_qkv_q4_lv_nt_k(
    const uint8_t* __restrict__ wq, const uint8_t* __restrict__ wk, const uint8_t* __restrict__ wv,
    const q8_1_blk* __restrict__ xq, float* __restrict__ yq, float* __restrict__ yk, float* __restrict__ yv,
    int n_q, int n_kv, int k_dim)
{
    int tq = (n_q + 15) >> 4;
    int tk = (n_kv + 15) >> 4;
    const uint8_t* W;
    float* Y;
    int n_lim, row_base;
    if (blockIdx.x < tq) { W = wq; Y = yq; n_lim = n_q; row_base = blockIdx.x * 16; }
    else if (blockIdx.x < tq + tk) { W = wk; Y = yk; n_lim = n_kv; row_base = (blockIdx.x - tq) * 16; }
    else { W = wv; Y = yv; n_lim = n_kv; row_base = (blockIdx.x - tq - tk) * 16; }
    if (row_base >= n_lim) return;
    int tid = threadIdx.x, wid = tid >> 5, lane = tid & 31;
    int nblk = k_dim >> 5;
    size_t rbytes = fsd_q4_soa_row_bytes(nblk);
    int r0 = row_base + wid * 2;
    int r1 = r0 + 1;
    const uint8_t* rp0 = W + (size_t)min(r0, n_lim - 1) * rbytes;
    const uint8_t* rp1 = W + (size_t)min(r1, n_lim - 1) * rbytes;
    const uint4* wq0 = reinterpret_cast<const uint4*>(rp0);
    const __half* wd0 = reinterpret_cast<const __half*>(rp0 + (size_t)nblk * 16u);
    const uint4* wq1 = reinterpret_cast<const uint4*>(rp1);
    const __half* wd1 = reinterpret_cast<const __half*>(rp1 + (size_t)nblk * 16u);
    float a0[NT], a1[NT];
#pragma unroll
    for (int m = 0; m < NT; ++m) { a0[m] = 0.0f; a1[m] = 0.0f; }
    __shared__ q8_1_blk smx[2][NT][32];
    uint4 q0 = make_uint4(0u, 0u, 0u, 0u), q1 = make_uint4(0u, 0u, 0u, 0u);
    __half hd0 = __float2half(0.0f), hd1 = __float2half(0.0f);
    if (nblk > 0) {
        if (lane < nblk) {
            q0 = wq0[lane]; q1 = wq1[lane];
            hd0 = wd0[lane]; hd1 = wd1[lane];
            for (int m = wid; m < NT; m += 8) smx[0][m][lane] = xq[(size_t)m * nblk + lane];
        }
        __syncthreads();
    }
    for (int b0 = 0, step = 0; b0 < nblk; b0 += 32, ++step) {
        int cur = step & 1, nxt = cur ^ 1;
        int bi = b0 + lane;
        int nb0 = b0 + 32;
        uint4 nq0 = make_uint4(0u, 0u, 0u, 0u), nq1 = make_uint4(0u, 0u, 0u, 0u);
        __half nhd0 = __float2half(0.0f), nhd1 = __float2half(0.0f);
        if (nb0 < nblk) {
            int nbi = nb0 + lane;
            if (nbi < nblk) {
                nq0 = wq0[nbi]; nq1 = wq1[nbi];
                nhd0 = wd0[nbi]; nhd1 = wd1[nbi];
                for (int m = wid; m < NT; m += 8) smx[nxt][m][lane] = xq[(size_t)m * nblk + nbi];
            }
        }
        if (bi < nblk) {
            float d0 = __half2float(hd0), d1 = __half2float(hd1);
            int32_t a0_0 = (int32_t)(q0.x & 0x0F0F0F0Fu), a0_1 = (int32_t)(q0.y & 0x0F0F0F0Fu);
            int32_t a0_2 = (int32_t)(q0.z & 0x0F0F0F0Fu), a0_3 = (int32_t)(q0.w & 0x0F0F0F0Fu);
            int32_t a0_4 = (int32_t)((q0.x >> 4) & 0x0F0F0F0Fu), a0_5 = (int32_t)((q0.y >> 4) & 0x0F0F0F0Fu);
            int32_t a0_6 = (int32_t)((q0.z >> 4) & 0x0F0F0F0Fu), a0_7 = (int32_t)((q0.w >> 4) & 0x0F0F0F0Fu);
            int32_t a1_0 = (int32_t)(q1.x & 0x0F0F0F0Fu), a1_1 = (int32_t)(q1.y & 0x0F0F0F0Fu);
            int32_t a1_2 = (int32_t)(q1.z & 0x0F0F0F0Fu), a1_3 = (int32_t)(q1.w & 0x0F0F0F0Fu);
            int32_t a1_4 = (int32_t)((q1.x >> 4) & 0x0F0F0F0Fu), a1_5 = (int32_t)((q1.y >> 4) & 0x0F0F0F0Fu);
            int32_t a1_6 = (int32_t)((q1.z >> 4) & 0x0F0F0F0Fu), a1_7 = (int32_t)((q1.w >> 4) & 0x0F0F0F0Fu);
#pragma unroll
            for (int m = 0; m < NT; ++m) {
                q8_1_blk xb = smx[cur][m][lane];
                int32_t s0 = 0, s1 = 0;
                s0 = rad_sudot4(false, a0_0, true, xb.q[0], s0, false);
                s1 = rad_sudot4(false, a1_0, true, xb.q[0], s1, false);
                s0 = rad_sudot4(false, a0_1, true, xb.q[1], s0, false);
                s1 = rad_sudot4(false, a1_1, true, xb.q[1], s1, false);
                s0 = rad_sudot4(false, a0_2, true, xb.q[2], s0, false);
                s1 = rad_sudot4(false, a1_2, true, xb.q[2], s1, false);
                s0 = rad_sudot4(false, a0_3, true, xb.q[3], s0, false);
                s1 = rad_sudot4(false, a1_3, true, xb.q[3], s1, false);
                s0 = rad_sudot4(false, a0_4, true, xb.q[4], s0, false);
                s1 = rad_sudot4(false, a1_4, true, xb.q[4], s1, false);
                s0 = rad_sudot4(false, a0_5, true, xb.q[5], s0, false);
                s1 = rad_sudot4(false, a1_5, true, xb.q[5], s1, false);
                s0 = rad_sudot4(false, a0_6, true, xb.q[6], s0, false);
                s1 = rad_sudot4(false, a1_6, true, xb.q[6], s1, false);
                s0 = rad_sudot4(false, a0_7, true, xb.q[7], s0, false);
                s1 = rad_sudot4(false, a1_7, true, xb.q[7], s1, false);
                float x8 = (float)(8 * xb.s);
                a0[m] = fmaf(d0 * xb.d, (float)s0 - x8, a0[m]);
                a1[m] = fmaf(d1 * xb.d, (float)s1 - x8, a1[m]);
            }
        }
        q0 = nq0; q1 = nq1;
        hd0 = nhd0; hd1 = nhd1;
        if (nb0 < nblk) __syncthreads();
    }
#pragma unroll
    for (int m = 0; m < NT; ++m) {
        float v0 = warp_sum32(a0[m]);
        float v1 = warp_sum32(a1[m]);
        if (lane == 0) {
            size_t yb_off = (size_t)m * n_lim;
            if (r0 < n_lim) Y[yb_off + r0] = v0;
            if (r1 < n_lim) Y[yb_off + r1] = v1;
        }
    }
}

extern "C" int rad_llm_qkv_q4_b4(hipStream_t s, const uint8_t* wq, const uint8_t* wk, const uint8_t* wv, const void* xq, float* q, float* k, float* v, int n_q, int n_kv, int k_dim, int b) {
    rad_rocm_invalidate_xi8(q);
    rad_rocm_invalidate_xi8(k);
    rad_rocm_invalidate_xi8(v);
    if (k_dim < 0) return rad_dflash2_qkv_q8_rocm(s, wq, wk, wv, xq, q, k, v, n_q, n_kv, -k_dim, b);
    if (k_dim <= 0 || (k_dim & 31) != 0) return 1;
    if (b >= fsd_wmma_min_b() && b <= 128) {
        return rad_rocm_qkv_q4_wmma_b16_32(s, wq, wk, wv, xq, q, k, v, n_q, n_kv, k_dim, b);
    }
    dim3 g((n_q + 31) / 32 + 2 * ((n_kv + 31) / 32), 1), th(256);
    dim3 glv((n_q + 15) / 16 + 2 * ((n_kv + 15) / 16), 1);
    const q8_1_blk* xqb = reinterpret_cast<const q8_1_blk*>(xq);
    switch (b) {
        case 2: rad_llm_qkv_q4_nt_k<2><<<g, th, 0, s>>>(wq, wk, wv, xqb, q, k, v, n_q, n_kv, k_dim); return 0;
        case 3: rad_llm_qkv_q4_nt_k<3><<<g, th, 0, s>>>(wq, wk, wv, xqb, q, k, v, n_q, n_kv, k_dim); return 0;
        case 4: rad_llm_qkv_q4_nt_k<4><<<g, th, 0, s>>>(wq, wk, wv, xqb, q, k, v, n_q, n_kv, k_dim); return 0;
        case 5: rad_llm_qkv_q4_nt_k<5><<<g, th, 0, s>>>(wq, wk, wv, xqb, q, k, v, n_q, n_kv, k_dim); return 0;
        case 6: rad_llm_qkv_q4_lv_nt_k<6><<<glv, th, 0, s>>>(wq, wk, wv, xqb, q, k, v, n_q, n_kv, k_dim); return 0;
        case 7: rad_llm_qkv_q4_lv_nt_k<7><<<glv, th, 0, s>>>(wq, wk, wv, xqb, q, k, v, n_q, n_kv, k_dim); return 0;
        case 8: rad_llm_qkv_q4_lv_nt_k<8><<<glv, th, 0, s>>>(wq, wk, wv, xqb, q, k, v, n_q, n_kv, k_dim); return 0;
        default: return 1;
    }
}

template <int NT>
__global__ void rad_llm_qkvg_q4_lv_nt_k(
    const uint8_t* __restrict__ wq, const uint8_t* __restrict__ wk, const uint8_t* __restrict__ wv, const uint8_t* __restrict__ wg,
    const q8_1_blk* __restrict__ xq, float* __restrict__ yq, float* __restrict__ yk, float* __restrict__ yv, float* __restrict__ yg,
    int n_q, int n_kv, int n_g, int k_dim)
{
    int tq = (n_q + 15) >> 4;
    int tk = (n_kv + 15) >> 4;
    const uint8_t* W;
    float* Y;
    int n_lim, row_base;
    if (blockIdx.x < tq) { W = wq; Y = yq; n_lim = n_q; row_base = blockIdx.x * 16; }
    else if (blockIdx.x < tq + tk) { W = wk; Y = yk; n_lim = n_kv; row_base = (blockIdx.x - tq) * 16; }
    else if (blockIdx.x < tq + 2 * tk) { W = wv; Y = yv; n_lim = n_kv; row_base = (blockIdx.x - tq - tk) * 16; }
    else { W = wg; Y = yg; n_lim = n_g; row_base = (blockIdx.x - tq - 2 * tk) * 16; }
    if (row_base >= n_lim) return;
    int tid = threadIdx.x, wid = tid >> 5, lane = tid & 31;
    int nblk = k_dim >> 5;
    size_t rbytes = fsd_q4_soa_row_bytes(nblk);
    int r0 = row_base + wid * 2;
    int r1 = r0 + 1;
    const uint8_t* rp0 = W + (size_t)min(r0, n_lim - 1) * rbytes;
    const uint8_t* rp1 = W + (size_t)min(r1, n_lim - 1) * rbytes;
    const uint4* wq0 = reinterpret_cast<const uint4*>(rp0);
    const __half* wd0 = reinterpret_cast<const __half*>(rp0 + (size_t)nblk * 16u);
    const uint4* wq1 = reinterpret_cast<const uint4*>(rp1);
    const __half* wd1 = reinterpret_cast<const __half*>(rp1 + (size_t)nblk * 16u);
    float a0[NT], a1[NT];
#pragma unroll
    for (int m = 0; m < NT; ++m) { a0[m] = 0.0f; a1[m] = 0.0f; }
    __shared__ q8_1_blk smx[2][NT][32];
    uint4 q0 = make_uint4(0u, 0u, 0u, 0u), q1 = make_uint4(0u, 0u, 0u, 0u);
    __half hd0 = __float2half(0.0f), hd1 = __float2half(0.0f);
    if (nblk > 0) {
        if (lane < nblk) {
            q0 = wq0[lane]; q1 = wq1[lane];
            hd0 = wd0[lane]; hd1 = wd1[lane];
            for (int m = wid; m < NT; m += 8) smx[0][m][lane] = xq[(size_t)m * nblk + lane];
        }
        __syncthreads();
    }
    for (int b0 = 0, step = 0; b0 < nblk; b0 += 32, ++step) {
        int cur = step & 1, nxt = cur ^ 1;
        int bi = b0 + lane;
        int nb0 = b0 + 32;
        uint4 nq0 = make_uint4(0u, 0u, 0u, 0u), nq1 = make_uint4(0u, 0u, 0u, 0u);
        __half nhd0 = __float2half(0.0f), nhd1 = __float2half(0.0f);
        if (nb0 < nblk) {
            int nbi = nb0 + lane;
            if (nbi < nblk) {
                nq0 = wq0[nbi]; nq1 = wq1[nbi];
                nhd0 = wd0[nbi]; nhd1 = wd1[nbi];
                for (int m = wid; m < NT; m += 8) smx[nxt][m][lane] = xq[(size_t)m * nblk + nbi];
            }
        }
        if (bi < nblk) {
            float d0 = __half2float(hd0), d1 = __half2float(hd1);
            int32_t a0_0 = (int32_t)(q0.x & 0x0F0F0F0Fu), a0_1 = (int32_t)(q0.y & 0x0F0F0F0Fu);
            int32_t a0_2 = (int32_t)(q0.z & 0x0F0F0F0Fu), a0_3 = (int32_t)(q0.w & 0x0F0F0F0Fu);
            int32_t a0_4 = (int32_t)((q0.x >> 4) & 0x0F0F0F0Fu), a0_5 = (int32_t)((q0.y >> 4) & 0x0F0F0F0Fu);
            int32_t a0_6 = (int32_t)((q0.z >> 4) & 0x0F0F0F0Fu), a0_7 = (int32_t)((q0.w >> 4) & 0x0F0F0F0Fu);
            int32_t a1_0 = (int32_t)(q1.x & 0x0F0F0F0Fu), a1_1 = (int32_t)(q1.y & 0x0F0F0F0Fu);
            int32_t a1_2 = (int32_t)(q1.z & 0x0F0F0F0Fu), a1_3 = (int32_t)(q1.w & 0x0F0F0F0Fu);
            int32_t a1_4 = (int32_t)((q1.x >> 4) & 0x0F0F0F0Fu), a1_5 = (int32_t)((q1.y >> 4) & 0x0F0F0F0Fu);
            int32_t a1_6 = (int32_t)((q1.z >> 4) & 0x0F0F0F0Fu), a1_7 = (int32_t)((q1.w >> 4) & 0x0F0F0F0Fu);
#pragma unroll
            for (int m = 0; m < NT; ++m) {
                q8_1_blk xb = smx[cur][m][lane];
                int32_t s0 = 0, s1 = 0;
                s0 = rad_sudot4(false, a0_0, true, xb.q[0], s0, false);
                s1 = rad_sudot4(false, a1_0, true, xb.q[0], s1, false);
                s0 = rad_sudot4(false, a0_1, true, xb.q[1], s0, false);
                s1 = rad_sudot4(false, a1_1, true, xb.q[1], s1, false);
                s0 = rad_sudot4(false, a0_2, true, xb.q[2], s0, false);
                s1 = rad_sudot4(false, a1_2, true, xb.q[2], s1, false);
                s0 = rad_sudot4(false, a0_3, true, xb.q[3], s0, false);
                s1 = rad_sudot4(false, a1_3, true, xb.q[3], s1, false);
                s0 = rad_sudot4(false, a0_4, true, xb.q[4], s0, false);
                s1 = rad_sudot4(false, a1_4, true, xb.q[4], s1, false);
                s0 = rad_sudot4(false, a0_5, true, xb.q[5], s0, false);
                s1 = rad_sudot4(false, a1_5, true, xb.q[5], s1, false);
                s0 = rad_sudot4(false, a0_6, true, xb.q[6], s0, false);
                s1 = rad_sudot4(false, a1_6, true, xb.q[6], s1, false);
                s0 = rad_sudot4(false, a0_7, true, xb.q[7], s0, false);
                s1 = rad_sudot4(false, a1_7, true, xb.q[7], s1, false);
                float x8 = (float)(8 * xb.s);
                a0[m] = fmaf(d0 * xb.d, (float)s0 - x8, a0[m]);
                a1[m] = fmaf(d1 * xb.d, (float)s1 - x8, a1[m]);
            }
        }
        q0 = nq0; q1 = nq1;
        hd0 = nhd0; hd1 = nhd1;
        if (nb0 < nblk) __syncthreads();
    }
#pragma unroll
    for (int m = 0; m < NT; ++m) {
        float v0 = warp_sum32(a0[m]);
        float v1 = warp_sum32(a1[m]);
        if (lane == 0) {
            size_t yb_off = (size_t)m * n_lim;
            if (r0 < n_lim) Y[yb_off + r0] = v0;
            if (r1 < n_lim) Y[yb_off + r1] = v1;
        }
    }
}

extern "C" int rad_llm_qkvg_q4_b4(hipStream_t s, const uint8_t* wq, const uint8_t* wk, const uint8_t* wv, const uint8_t* wg, const void* xq, float* q, float* k, float* v, float* g_out, int n_q, int n_kv, int n_g, int k_dim, int b) {
    rad_rocm_invalidate_xi8(q);
    rad_rocm_invalidate_xi8(k);
    rad_rocm_invalidate_xi8(v);
    rad_rocm_invalidate_xi8(g_out);
    if (k_dim <= 0 || (k_dim & 31) != 0) return 1;
    if (b >= fsd_wmma_min_b() && b <= 64) {
        return rad_rocm_qkvg_q4_wmma_b16_32(s, wq, wk, wv, wg, xq, q, k, v, g_out, n_q, n_kv, n_g, k_dim, b);
    }
    dim3 g((n_q + 31) / 32 + 2 * ((n_kv + 31) / 32) + (n_g + 31) / 32, 1), th(256);
    dim3 glv((n_q + 15) / 16 + 2 * ((n_kv + 15) / 16) + (n_g + 15) / 16, 1);
    const q8_1_blk* xqb = reinterpret_cast<const q8_1_blk*>(xq);
    switch (b) {
        case 2: rad_llm_qkvg_q4_nt_k<2><<<g, th, 0, s>>>(wq, wk, wv, wg, xqb, q, k, v, g_out, n_q, n_kv, n_g, k_dim); return 0;
        case 3: rad_llm_qkvg_q4_nt_k<3><<<g, th, 0, s>>>(wq, wk, wv, wg, xqb, q, k, v, g_out, n_q, n_kv, n_g, k_dim); return 0;
        case 4: rad_llm_qkvg_q4_nt_k<4><<<g, th, 0, s>>>(wq, wk, wv, wg, xqb, q, k, v, g_out, n_q, n_kv, n_g, k_dim); return 0;
        case 5: rad_llm_qkvg_q4_nt_k<5><<<g, th, 0, s>>>(wq, wk, wv, wg, xqb, q, k, v, g_out, n_q, n_kv, n_g, k_dim); return 0;
        case 6: rad_llm_qkvg_q4_lv_nt_k<6><<<glv, th, 0, s>>>(wq, wk, wv, wg, xqb, q, k, v, g_out, n_q, n_kv, n_g, k_dim); return 0;
        case 7: rad_llm_qkvg_q4_lv_nt_k<7><<<glv, th, 0, s>>>(wq, wk, wv, wg, xqb, q, k, v, g_out, n_q, n_kv, n_g, k_dim); return 0;
        case 8: rad_llm_qkvg_q4_lv_nt_k<8><<<glv, th, 0, s>>>(wq, wk, wv, wg, xqb, q, k, v, g_out, n_q, n_kv, n_g, k_dim); return 0;
        default: return 1;
    }
}
