#import "rad_metal_rt.h"
#include <stdint.h>
#include <stddef.h>
#include <unordered_map>

extern "C" int hipMalloc(void** ptr, size_t size);
extern "C" int hipStreamSynchronize(hipStream_t s);

struct GemmParamsExt { int n; int k; int B; float scale; };
struct RadVaeIm2ColParams { int cin; int hin; int win; int hout; int wout; int kh; int kw; int stride; int pad; int y0; int strip_h; int k_raw; int k_pad; };
struct RadVaePackWParams { int cout; int k_raw; int k_pad; };
struct RadVaeHwcChwParams { int cout; int hout; int wout; int y0; int strip_h; int has_bias; };

static std::unordered_map<const void*, void*> g_vae_wf16_cache;
static void* g_vae_im2col_buf = nullptr;
static size_t g_vae_im2col_cap = 0;
static void* g_vae_y_buf = nullptr;
static size_t g_vae_y_cap = 0;

static void* grow_vae_buf(void*& ptr, size_t& cap, size_t need) {
    if (need > cap) {
        hipMalloc(&ptr, need);
        cap = need;
    }
    return ptr;
}

static void* get_cached_vae_wf16(const float* w, int cout, int k_raw, int k_pad) {
    auto it = g_vae_wf16_cache.find(w);
    if (it != g_vae_wf16_cache.end()) return it->second;
    void* wh = nullptr;
    hipMalloc(&wh, (size_t)cout * (size_t)k_pad * 2u);
    const void* bufs[2] = {w, wh};
    RadVaePackWParams pp{cout, k_raw, k_pad};
    rad_mtl_dispatch(nullptr, "mtl_rad_vae_pack_w_f16", (uint32_t)((k_pad + 15) / 16), (uint32_t)((cout + 15) / 16), 1, 16, 16, 1, bufs, 2, &pp, sizeof(pp));
    hipStreamSynchronize(nullptr);
    g_vae_wf16_cache[w] = wh;
    return wh;
}

struct RadLlmEmbedParams { int n_embd; int B; int fmt; float scale; };
struct RadLlmRmsParams { int n; int B; float eps; float offset; };
struct RadLlmBiasParams { int n; int B; };
struct RadLlmQkRopeParams {
    int B; int n_head; int n_head_kv; int dh; int rope_dim; int max_ctx;
    float rope_theta; float eps; int neox; float norm_offset;
    int has_qn; int has_kn; int store_kv;
};
struct RadLlmGqaDecParams {
    int seq_len; int n_head; int n_head_kv; int dh; int max_ctx; int swa_window; float softcap;
};
struct RadLlmGqaPreParams {
    int pos0; int B; int n_head; int n_head_kv; int dh; int max_ctx; int swa_window; float softcap; int use_mask;
};
struct RadLlmActParams { int n; int B; int act_kind; int write_q8; };

struct RadFluxModParams { int dim; int seq_len; float eps; int mode; };
struct RadFluxGateParams { int dim; int seq_len; };
struct RadFluxRopeParams { int seq_len; int n_head; int dh; float eps; };
struct RadFluxAttnParams { int seq_len; int n_head; int dh; };
struct RadFluxSwiParams { int inner_dim; int seq_len; int write_q8; };
struct RadFluxEulerParams { int n; float dt; };
struct RadVaeGnParams { int c; int h; int w; int groups; float eps; int do_silu; };
struct RadVaeConvParams { int cin; int cout; int hin; int win; int hout; int wout; int kh; int kw; int stride; int pad; int has_bias; };
struct RadVaeUpParams { int c; int h; int w; };
struct RadVaeMidAttnParams { int c; int hw; };
struct RadVaePatchParams { int c_lat; int lh; int lw; float eps; };

static inline uint32_t cdiv(int a, int b) { return (uint32_t)((a + b - 1) / b); }

extern "C" {

void rad_mtl_set_xf16_from_f32(hipStream_t s, const float* x, const void* xq, int k, int b);

int rad_llm_embed_lookup(hipStream_t s, const uint8_t* embd, const int* d_toks, float* out, int n_embd, int b, int fmt, float scale) {
    const void* bufs[3] = {embd, d_toks, out};
    RadLlmEmbedParams p{n_embd, b, fmt, scale};
    rad_mtl_dispatch(s, "mtl_rad_llm_embed_lookup", (uint32_t)b, 1, 1, 256, 1, 1, bufs, 3, &p, sizeof(p));
    return 0;
}

int rad_llm_rmsnorm(hipStream_t s, const float* x, const float* w, float* y, int n, int b, float eps, float weight_offset) {
    const void* bufs[3] = {x, w, y};
    RadLlmRmsParams p{n, b, eps, weight_offset};
    rad_mtl_dispatch(s, "mtl_rad_llm_rmsnorm", (uint32_t)b, 1, 1, 256, 1, 1, bufs, 3, &p, sizeof(p));
    return 0;
}

int rad_llm_add_bias(hipStream_t s, float* y, const float* bias, int n, int b) {
    const void* bufs[2] = {y, bias};
    RadLlmBiasParams p{n, b};
    rad_mtl_dispatch(s, "mtl_rad_llm_add_bias", cdiv(n, 256), (uint32_t)b, 1, 256, 1, 1, bufs, 2, &p, sizeof(p));
    return 0;
}

int rad_llm_res_add_batch(hipStream_t s, float* x, const float* delta, int n, int b) {
    const void* bufs[2] = {x, delta};
    RadLlmBiasParams p{n, b};
    rad_mtl_dispatch(s, "mtl_rad_llm_res_add_batch", cdiv(n, 256), (uint32_t)b, 1, 256, 1, 1, bufs, 2, &p, sizeof(p));
    return 0;
}

int rad_llm_qk_norm_rope_kv(
    hipStream_t s, float* q, float* k, const float* v,
    const float* q_norm_w, const float* k_norm_w,
    uint16_t* kc, uint16_t* vc, const int* d_pos, const int* d_kv_pos,
    int b, int n_head, int n_head_kv, int dh, int rope_dim, int max_ctx,
    float rope_theta, float eps, int neox, float norm_offset, int store_kv)
{
    const void* bufs[9] = {q, k, v, q_norm_w ? q_norm_w : q, k_norm_w ? k_norm_w : k, kc, vc, d_pos, d_kv_pos};
    RadLlmQkRopeParams p{
        b, n_head, n_head_kv, dh, rope_dim, max_ctx,
        rope_theta, eps, neox, norm_offset,
        q_norm_w != nullptr ? 1 : 0, k_norm_w != nullptr ? 1 : 0, store_kv
    };
    rad_mtl_dispatch(s, "mtl_rad_llm_qk_norm_rope_kv", (uint32_t)(n_head + n_head_kv), (uint32_t)b, 1, 32, 1, 1, bufs, 9, &p, sizeof(p));
    return 0;
}

int rad_llm_gqa_decode(hipStream_t s, const float* q, const uint16_t* kc, const uint16_t* vc, float* out, int seq_len, int n_head, int n_head_kv, int dh, int max_ctx, int swa_window, float softcap) {
    const void* bufs[4] = {q, kc, vc, out};
    RadLlmGqaDecParams p{seq_len, n_head, n_head_kv, dh, max_ctx, swa_window, softcap};
    rad_mtl_dispatch(s, "mtl_rad_llm_gqa_decode", (uint32_t)n_head, 1, 1, 128, 1, 1, bufs, 4, &p, sizeof(p));
    return 0;
}

int rad_llm_gqa_prefill(hipStream_t s, const float* q, const uint16_t* kc, const uint16_t* vc, const int* d_attn_mask, float* out, int pos0, int b, int n_head, int n_head_kv, int dh, int max_ctx, int swa_window, float softcap, int use_mask) {
    const void* bufs[5] = {q, kc, vc, d_attn_mask ? (const void*)d_attn_mask : (const void*)q, out};
    RadLlmGqaPreParams p{pos0, b, n_head, n_head_kv, dh, max_ctx, swa_window, softcap, use_mask};
    rad_mtl_dispatch(s, "mtl_rad_llm_gqa_prefill", (uint32_t)n_head, cdiv(b, 4), 1, 128, 1, 1, bufs, 5, &p, sizeof(p));
    return 0;
}

int rad_llm_act_mul_q8(hipStream_t s, const float* gate, const float* up, float* out_f32, void* out_q8, int n, int b, int act_kind, int write_q8) {
    const void* bufs[4] = {gate, up, out_f32, out_q8 ? out_q8 : out_f32};
    RadLlmActParams p{n, b, act_kind, write_q8};
    int nblk = n >> 5;
    rad_mtl_dispatch(s, "mtl_rad_llm_act_mul_q8", cdiv(nblk, 4), (uint32_t)b, 1, 128, 1, 1, bufs, 4, &p, sizeof(p));
    if (write_q8 != 0) {
        rad_mtl_set_xf16_from_f32(s, out_f32, out_q8, n, b);
    }
    return 0;
}

int rad_flux_adaln_mod(hipStream_t s, const float* x, const float* mod_vec, float* y, int dim, int seq_len, float eps, int mode) {
    const void* bufs[3] = {x, mod_vec, y};
    RadFluxModParams p{dim, seq_len, eps, mode};
    rad_mtl_dispatch(s, "mtl_rad_flux_adaln_mod", (uint32_t)seq_len, 1, 1, 256, 1, 1, bufs, 3, &p, sizeof(p));
    return 0;
}

int rad_flux_gated_res_add(hipStream_t s, float* x, const float* a, const float* b_in, const float* gate, int dim, int seq_len) {
    const void* bufs[4] = {x, a, b_in, gate};
    RadFluxGateParams p{dim, seq_len};
    rad_mtl_dispatch(s, "mtl_rad_flux_gated_res_add", cdiv(dim, 256), (uint32_t)seq_len, 1, 256, 1, 1, bufs, 4, &p, sizeof(p));
    return 0;
}

int rad_flux_qk_norm_rope(hipStream_t s, float* q, float* k, const float* norm_q, const float* norm_k, const float* cos_tbl, const float* sin_tbl, int seq_len, int n_head, int dh, float eps) {
    const void* bufs[6] = {q, k, norm_q, norm_k, cos_tbl, sin_tbl};
    RadFluxRopeParams p{seq_len, n_head, dh, eps};
    rad_mtl_dispatch(s, "mtl_rad_flux_qk_norm_rope", (uint32_t)n_head, (uint32_t)seq_len, 1, 32, 1, 1, bufs, 6, &p, sizeof(p));
    return 0;
}

int rad_flux_bidir_attn(hipStream_t s, const float* q, const float* k, const float* v, float* out, int seq_len, int n_head, int dh) {
    const void* bufs[4] = {q, k, v, out};
    RadFluxAttnParams p{seq_len, n_head, dh};
    if (rad_mtl_has_nax() && dh == 128) {
        rad_mtl_dispatch(s, "mtl_nax_flux_bidir_attn", (uint32_t)n_head, cdiv(seq_len, 32), 1, 128, 1, 1, bufs, 4, &p, sizeof(p));
        return 0;
    }
    rad_mtl_dispatch(s, "mtl_rad_flux_bidir_attn", (uint32_t)n_head, cdiv(seq_len, 16), 1, 128, 1, 1, bufs, 4, &p, sizeof(p));
    return 0;
}

int rad_flux_swiglu_split(hipStream_t s, const float* x, float* out_f32, void* out_q8, int inner_dim, int seq_len, int write_q8) {
    const void* bufs[3] = {x, out_f32, out_q8 ? out_q8 : out_f32};
    RadFluxSwiParams p{inner_dim, seq_len, write_q8};
    int nblk = inner_dim >> 5;
    rad_mtl_dispatch(s, "mtl_rad_flux_swiglu_split", cdiv(nblk, 4), (uint32_t)seq_len, 1, 128, 1, 1, bufs, 3, &p, sizeof(p));
    if (write_q8 != 0) {
        rad_mtl_set_xf16_from_f32(s, out_f32, out_q8, inner_dim, seq_len);
    }
    return 0;
}

int rad_flux_silu(hipStream_t s, const float* x, float* y, int n) {
    const void* bufs[2] = {x, y};
    RadFluxEulerParams p{n, 0.0f};
    rad_mtl_dispatch(s, "mtl_rad_flux_silu", cdiv(n, 256), 1, 1, 256, 1, 1, bufs, 2, &p, sizeof(p));
    return 0;
}

int rad_flux_euler_step(hipStream_t s, float* latents, const float* vel, float dt, int n) {
    const void* bufs[2] = {latents, vel};
    RadFluxEulerParams p{n, dt};
    rad_mtl_dispatch(s, "mtl_rad_flux_euler_step", cdiv(n, 256), 1, 1, 256, 1, 1, bufs, 2, &p, sizeof(p));
    return 0;
}

int rad_vae_groupnorm_silu(hipStream_t s, const float* x, const float* w, const float* b, float* y, int c, int h, int w_sp, int groups, float eps, int do_silu) {
    const void* bufs[4] = {x, w, b, y};
    RadVaeGnParams p{c, h, w_sp, groups, eps, do_silu};
    rad_mtl_dispatch(s, "mtl_rad_vae_groupnorm_silu", (uint32_t)groups, 1, 1, 256, 1, 1, bufs, 4, &p, sizeof(p));
    return 0;
}

int rad_vae_conv2d(hipStream_t s, const float* x, const float* weight, const float* bias, float* y, int cin, int cout, int hin, int win, int hout, int wout, int kh, int kw, int stride, int pad) {
    if (rad_mtl_has_nax() && cout >= 32 && (cout & 31) == 0 && (hout * wout) >= 32) {
        int k_raw = cin * kh * kw;
        int k_pad = (k_raw + 63) & ~63;
        void* wh = get_cached_vae_wf16(weight, cout, k_raw, k_pad);
        int max_rows = 32768 / (wout > 0 ? wout : 1);
        if (max_rows < 1) max_rows = 1;
        if (max_rows > hout) max_rows = hout;
        size_t max_pix = (size_t)max_rows * (size_t)wout;
        void* xh = grow_vae_buf(g_vae_im2col_buf, g_vae_im2col_cap, max_pix * (size_t)k_pad * 2u);
        void* y_hwc = grow_vae_buf(g_vae_y_buf, g_vae_y_cap, max_pix * (size_t)cout * 4u);
        for (int y0 = 0; y0 < hout; y0 += max_rows) {
            int sh = hout - y0;
            if (sh > max_rows) sh = max_rows;
            int spix = sh * wout;
            const void* ibufs[2] = {x, xh};
            RadVaeIm2ColParams ip{cin, hin, win, hout, wout, kh, kw, stride, pad, y0, sh, k_raw, k_pad};
            rad_mtl_dispatch(s, "mtl_rad_vae_im2col_f16", cdiv(k_pad, 16), cdiv(spix, 16), 1, 16, 16, 1, ibufs, 2, &ip, sizeof(ip));
            const void* gbufs[3] = {wh, xh, y_hwc};
            GemmParamsExt gp{cout, k_pad, spix, 1.0f};
            if (cout <= 32) {
                rad_mtl_dispatch(s, "mtl_nax_gemm_f16_pf32", cdiv(cout, 32), cdiv(spix, 32), 1, 64, 1, 1, gbufs, 3, &gp, sizeof(gp));
            } else {
                rad_mtl_dispatch(s, "mtl_nax_gemm_f16_pf64", cdiv(cout, 64), cdiv(spix, 64), 1, 128, 1, 1, gbufs, 3, &gp, sizeof(gp));
            }
            const void* obufs[3] = {y_hwc, bias ? bias : y_hwc, y};
            RadVaeHwcChwParams op{cout, hout, wout, y0, sh, bias != nullptr ? 1 : 0};
            rad_mtl_dispatch(s, "mtl_rad_vae_hwc_to_chw_bias", cdiv(cout, 16), cdiv(spix, 16), 1, 16, 16, 1, obufs, 3, &op, sizeof(op));
        }
        return 0;
    }
    const void* bufs[4] = {x, weight, bias ? bias : weight, y};
    RadVaeConvParams p{cin, cout, hin, win, hout, wout, kh, kw, stride, pad, bias != nullptr ? 1 : 0};
    rad_mtl_dispatch(s, "mtl_rad_vae_conv2d", cdiv(wout, 16), cdiv(hout, 16), (uint32_t)cout, 16, 16, 1, bufs, 4, &p, sizeof(p));
    return 0;
}

int rad_vae_upsample2x(hipStream_t s, const float* x, float* y, int c, int h, int w) {
    const void* bufs[2] = {x, y};
    RadVaeUpParams p{c, h, w};
    rad_mtl_dispatch(s, "mtl_rad_vae_upsample2x", cdiv(w * 2, 16), cdiv(h * 2, 16), (uint32_t)c, 16, 16, 1, bufs, 2, &p, sizeof(p));
    return 0;
}

int rad_vae_mid_attn(hipStream_t s, const float* q, const float* k, const float* v, float* out, int c, int hw) {
    const void* bufs[4] = {q, k, v, out};
    RadVaeMidAttnParams p{c, hw};
    rad_mtl_dispatch(s, "mtl_rad_vae_mid_attn", (uint32_t)hw, 1, 1, 256, 1, 1, bufs, 4, &p, sizeof(p));
    return 0;
}

int rad_vae_bn_unpatchify(hipStream_t s, const float* latents_seq, const float* bn_mean, const float* bn_var, float* out, int c_lat, int lh, int lw, float eps) {
    const void* bufs[4] = {latents_seq, bn_mean, bn_var, out};
    RadVaePatchParams p{c_lat, lh, lw, eps};
    rad_mtl_dispatch(s, "mtl_rad_vae_bn_unpatchify", cdiv(lw * 2, 16), cdiv(lh * 2, 16), (uint32_t)c_lat, 16, 16, 1, bufs, 4, &p, sizeof(p));
    return 0;
}

int rad_vae_patchify_bn(hipStream_t s, const float* latents, const float* bn_mean, const float* bn_var, float* out_seq, int c_lat, int lh, int lw, float eps) {
    const void* bufs[4] = {latents, bn_mean, bn_var, out_seq};
    RadVaePatchParams p{c_lat, lh, lw, eps};
    rad_mtl_dispatch(s, "mtl_rad_vae_patchify_bn", cdiv(lw * 2, 16), cdiv(lh * 2, 16), (uint32_t)c_lat, 16, 16, 1, bufs, 4, &p, sizeof(p));
    return 0;
}

}
