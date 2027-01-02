#import "rad_metal_rt.h"
#import "rad_ane.h"
#include <stdint.h>
#include <stddef.h>
#include <stdlib.h>
#include <string.h>
#include <unordered_map>

extern "C" int hipMalloc(void** ptr, size_t size);
extern "C" int hipFree(void* ptr);
extern "C" int hipMemcpy(void* dst, const void* src, size_t size, int kind);
extern "C" int hipStreamSynchronize(hipStream_t s);
extern "C" int hipMemGetInfo(size_t* free_b, size_t* total_b);

struct GemmParamsExt { int n; int k; int B; float scale; };
struct RadVaeIm2ColParams { int cin; int hin; int win; int hout; int wout; int kh; int kw; int stride; int pad; int y0; int strip_h; int k_raw; int k_pad; };
struct RadVaePackWParams { int cout; int k_raw; int k_pad; };
struct RadVaeHwcChwParams { int cout; int hout; int wout; int y0; int strip_h; int has_bias; };
struct RadFluxQkvH16Params { int seq_len; int seq_pad; int n_head; int dh; };
struct RadFluxRopeSage2Params { int seq_len; int seq_pad; int n_head; int dh; float eps; };
struct RadFluxModI8Params { int dim; int seq_len; int row_off; float eps; };
struct RadFluxVColChunkParams { int seq_len; int n_head; int chunks; };
struct RadVaeGnStatsParams { int c; int hw; int groups; int chunks; };
struct RadVaeGnApplyParams { int c; int hw; int groups; float eps; int do_silu; };
struct RadVaeChwHwcF16Params { int c; int hw; int hw_pad; };

struct RadVaePixAmaxParams { int cin; int hin; int win; };
struct RadVaeGemmChwParams { int cout; int k_pad; int spix; int hout; int wout; int y0; int has_bias; };
struct VaeWI8Entry { void* wi8; void* sw; };
extern "C" void rad_mtl_set_flux_f16_tag(const void* ptr);
extern "C" int rad_mtl_peek_flux_f16_tag(const void* ptr);
extern "C" int rad_mtl_consume_flux_f16_tag(const void* ptr);
extern "C" int rad_mtl_flux_f16_out_disabled();

static std::unordered_map<const void*, void*> g_vae_wf16_cache;
static std::unordered_map<const void*, VaeWI8Entry> g_vae_wi8_cache;
static void* g_vae_im2col_buf = nullptr;
static size_t g_vae_im2col_cap = 0;
static void* g_vae_amax_buf = nullptr;
static size_t g_vae_amax_cap = 0;
static const void* g_vae_amax_tag = nullptr;
static int g_vae_amax_c = 0;
static int g_vae_amax_hw = 0;
static void* g_vae_sx_buf = nullptr;
static size_t g_vae_sx_cap = 0;
static void* g_vae_invsx_buf = nullptr;
static size_t g_vae_invsx_cap = 0;
static void* g_vae_y_buf = nullptr;
static size_t g_vae_y_cap = 0;
static void* g_flux_qkv_h16 = nullptr;
static size_t g_flux_qkv_h16_cap = 0;
static void* g_flux_vcol_part = nullptr;
static size_t g_flux_vcol_part_cap = 0;
static const void* g_flux_sage2_qk_tag = nullptr;
static int g_flux_sage2_seq = 0;
static int g_flux_sage2_heads = 0;
static void* g_vae_gn_partial = nullptr;
static size_t g_vae_gn_partial_cap = 0;
static void* g_vae_gn_stats = nullptr;
static size_t g_vae_gn_stats_cap = 0;
static const float* g_adaln_base = nullptr;
static int g_adaln_dim = 0;
static int g_adaln_rows = 0;
static const float* g_adaln_f32_base = nullptr;
static int g_adaln_f32_dim = 0;
static int g_adaln_f32_rows = 0;
static void* g_adaln_xi8 = nullptr;
static size_t g_adaln_xi8_cap = 0;
static void* g_adaln_sx = nullptr;
static size_t g_adaln_sx_cap = 0;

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
    int cout_pad = (cout + 31) & ~31;
    void* wh = nullptr;
    hipMalloc(&wh, (size_t)cout_pad * (size_t)k_pad * 2u);
    if (cout_pad > cout) {
        memset((uint8_t*)wh + (size_t)cout * (size_t)k_pad * 2u, 0, (size_t)(cout_pad - cout) * (size_t)k_pad * 2u);
    }
    const void* bufs[2] = {w, wh};
    RadVaePackWParams pp{cout, k_raw, k_pad};
    rad_mtl_dispatch_cache(nullptr, "mtl_rad_vae_pack_w_f16", (uint32_t)((k_pad + 15) / 16), (uint32_t)((cout + 15) / 16), 1, 16, 16, 1, bufs, 2, &pp, sizeof(pp));
    hipStreamSynchronize(nullptr);
    g_vae_wf16_cache[w] = wh;
    return wh;
}

static VaeWI8Entry get_cached_vae_wi8(const float* w, int cout, int k_raw, int k_pad) {
    auto it = g_vae_wi8_cache.find(w);
    if (it != g_vae_wi8_cache.end()) return it->second;
    size_t c_pad = (size_t)((cout + 127) & ~127);
    void* wi8 = nullptr;
    void* sw = nullptr;
    hipMalloc(&wi8, c_pad * (size_t)k_pad);
    hipMalloc(&sw, c_pad * 4u);
    const void* bufs[3] = {w, wi8, sw};
    RadVaePackWParams pp{cout, k_raw, k_pad};
    rad_mtl_dispatch_cache(nullptr, "mtl_rad_vae_pack_w_i8", (uint32_t)cout, 1, 1, 256, 1, 1, bufs, 3, &pp, sizeof(pp));
    hipStreamSynchronize(nullptr);
    VaeWI8Entry ent{wi8, sw};
    g_vae_wi8_cache[w] = ent;
    return ent;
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
struct RadFluxGateParams { int dim; int seq_len; int has_b; int use_tanh; };
struct RadFluxRopeParams { int seq_len; int n_head; int dh; float eps; };
struct RadFluxAttnParams { int q_len; int kv_len; int n_head; int dh; int is_causal; };
struct RadFluxVecOpParams { int n; int op; };
struct RadVaeRmsParams { int c; int hw; int do_silu; };
struct RadVaeDupUpParams { int c_in; int c_out; int h; int w; int factor_t; };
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
void* rad_mtl_alloc_xf16_slot(const void* xq, size_t need);
int rad_mtl_has_tp_q4(void);
int rad_mtl_is_tp_q4(const void* w);
void rad_mtl_invalidate_xf16(const void* xq);
void rad_mtl_set_flux_i8(int v);
void rad_mtl_set_flux_f16_tag(const void* ptr);
int rad_mtl_get_flux_i8(void);
int rad_mtl_alloc_xf16_i8_slot(const void* xq, int k, int b, void** out_xi8, void** out_sx);

int rad_llm_embed_lookup(hipStream_t s, const uint8_t* embd, const int* d_toks, float* out, int n_embd, int b, int fmt, float scale) {
    rad_mtl_set_flux_i8(-1);
    rad_mtl_set_flux_f16_tag(nullptr);
    g_adaln_base = nullptr;
    g_adaln_rows = 0;
    g_adaln_f32_base = nullptr;
    g_adaln_f32_rows = 0;
    const void* bufs[3] = {embd, d_toks, out};
    RadLlmEmbedParams p{n_embd, b, fmt, scale};
    rad_mtl_dispatch(s, "mtl_rad_llm_embed_lookup", (uint32_t)b, 1, 1, 256, 1, 1, bufs, 3, &p, sizeof(p));
    return 0;
}

extern "C" int rad_mtl_try_claim_expect_f16(const void* dst);
extern "C" void rad_mtl_mark_f16_out(const void* ptr);
extern "C" void rad_mtl_clear_f16_out(const void* ptr);
extern "C" int rad_mtl_consume_f16_out(const void* ptr);
extern "C" void rad_mtl_invalidate_f32_slot(const float* x);
extern "C" int rad_mtl_alloc_pre_i8(const float* f32_tag, int k, int b, void** out_xi8, void** out_sx);
extern "C" int rad_mtl_alloc_xf16_i8_slot(const void* xq, int k, int b, void** out_xi8, void** out_sx);
extern "C" void rad_mtl_flush_pending_moe_slots(hipStream_t s, const float* maybe_dst);

int rad_llm_rmsnorm(hipStream_t s, const float* x, const float* w, float* y, int n, int b, float eps, float weight_offset) {
    rad_mtl_invalidate_f32_slot(y);
    const void* bufs[3] = {x, w, y};
    RadLlmRmsParams p{n, b, eps, weight_offset};
    rad_mtl_dispatch(s, "mtl_rad_llm_rmsnorm", (uint32_t)b, 1, 1, 256, 1, 1, bufs, 3, &p, sizeof(p));
    return 0;
}

int rad_llm_add_bias(hipStream_t s, float* y, const float* bias, int n, int b) {
    const void* bufs[2] = {y, bias};
    RadLlmBiasParams p{n, b};
    const char* kn = rad_mtl_peek_flux_f16_tag(y) ? "mtl_rad_llm_add_bias_f16" : "mtl_rad_llm_add_bias";
    rad_mtl_dispatch(s, kn, cdiv(n, 256), (uint32_t)b, 1, 256, 1, 1, bufs, 2, &p, sizeof(p));
    return 0;
}

int rad_llm_res_add_batch(hipStream_t s, float* x, const float* delta, int n, int b) {
    rad_mtl_flush_pending_moe_slots(s, delta);
    const void* bufs[2] = {x, delta};
    RadLlmBiasParams p{n, b};
    rad_mtl_dispatch(s, "mtl_rad_llm_res_add_batch", cdiv(n, 256), (uint32_t)b, 1, 256, 1, 1, bufs, 2, &p, sizeof(p));
    return 0;
}

struct RadLlmScaleAddParams { int n; int B; float scale; };

int rad_llm_scale_add(hipStream_t s, float* dst, const float* src, float scale, int n, int b) {
    const void* bufs[2] = {dst, src};
    RadLlmScaleAddParams p{n, b, scale};
    rad_mtl_dispatch(s, "mtl_rad_llm_scale_add", cdiv(n, 256), (uint32_t)b, 1, 256, 1, 1, bufs, 2, &p, sizeof(p));
    return 0;
}

struct RadLlmLowBitParams { int n; int k; int B; };

struct Q8I8Entry { void* wi8; void* sw; size_t bytes; };
static std::unordered_map<const void*, Q8I8Entry> g_q8_to_i8_cache;
static size_t g_q8_to_i8_bytes = 0, g_q8_tmp_wi8_cap = 0, g_q8_tmp_sw_cap = 0;
static void *g_q8_tmp_wi8 = nullptr, *g_q8_tmp_sw = nullptr;
static size_t q8_i8_cache_cap() {
    static size_t c = 0; if (!c) { size_t fb = 0, tb = 0; hipMemGetInfo(&fb, &tb); c = (tb >= (90ULL << 30)) ? (48ULL << 30) : (tb >= (44ULL << 30) ? (16ULL << 30) : (4ULL << 30)); } return c;
}
struct Q8GemmParams { int n; int k; int B; float scale; };
int rad_mtl_q8_tp_i8_prefill(hipStream_t s, const void* wtp, void* xi8, void* sx, float* y, int n, int k, int b) {
    Q8GemmParams p{n, k, b, 1.0f};
    void *wi8 = nullptr, *sw = nullptr;
    auto it = g_q8_to_i8_cache.find(wtp);
    if (it != g_q8_to_i8_cache.end()) {
        wi8 = it->second.wi8;
        sw = it->second.sw;
    } else {
        size_t n_pad = (size_t)((n + 127) & ~127);
        size_t wi8_bytes = n_pad * (size_t)k;
        size_t sw_bytes = n_pad * 4u;
        bool cached = false;
        size_t q8_fb = 0, q8_tb = 0;
        hipMemGetInfo(&q8_fb, &q8_tb);
        if (g_q8_to_i8_bytes + wi8_bytes + sw_bytes <= q8_i8_cache_cap() && q8_fb > wi8_bytes + sw_bytes + (12ULL << 30)) {
            if (hipMalloc(&wi8, wi8_bytes) == 0 && hipMalloc(&sw, sw_bytes) == 0) {
                Q8GemmParams qp{n, k, 1, 1.0f};
                const void* qwbufs[3] = {wtp, wi8, sw};
                rad_mtl_dispatch_cache(s, "mtl_nax_q8_0_tp_dequant_i8", cdiv(n, 32), 1, 1, 128, 1, 1, qwbufs, 3, &qp, sizeof(qp));
                g_q8_to_i8_cache.emplace(wtp, Q8I8Entry{wi8, sw, wi8_bytes + sw_bytes});
                g_q8_to_i8_bytes += wi8_bytes + sw_bytes;
                cached = true;
            } else {
                if (wi8) hipFree(wi8);
                if (sw) hipFree(sw);
                wi8 = nullptr;
                sw = nullptr;
            }
        }
        if (!cached) {
            if (wi8_bytes > g_q8_tmp_wi8_cap) {
                hipMalloc(&g_q8_tmp_wi8, wi8_bytes);
                g_q8_tmp_wi8_cap = wi8_bytes;
            }
            if (sw_bytes > g_q8_tmp_sw_cap) {
                hipMalloc(&g_q8_tmp_sw, sw_bytes);
                g_q8_tmp_sw_cap = sw_bytes;
            }
            wi8 = g_q8_tmp_wi8;
            sw = g_q8_tmp_sw;
            const void* qwbufs[3] = {wtp, wi8, sw};
            rad_mtl_dispatch(s, "mtl_nax_q8_0_tp_dequant_i8", cdiv(n, 32), 1, 1, 128, 1, 1, qwbufs, 3, &p, sizeof(p));
        }
    }
    bool want_f16_out = (rad_mtl_try_claim_expect_f16(y) != 0);
    rad_mtl_clear_f16_out(y);
    const void* ibufs[5] = {wi8, xi8, y, sw, sx};
    if (want_f16_out && (n & 127) == 0 && n >= 512 && n <= 1024 && b >= 512 && b <= 768) {
        rad_mtl_dispatch(s, "mtl_nax_gemm_i8_64x128_4sg_dyn_f16", cdiv(n, 128), cdiv(b, 64), 1, 128, 1, 1, ibufs, 5, &p, sizeof(p));
        rad_mtl_mark_f16_out(y);
    } else if (want_f16_out && (n & 255) == 0 && n >= 512 && b >= 512) {
        uint32_t gx = (n >= 4096) ? cdiv(n, 256) : cdiv(b, 64);
        uint32_t gy = (n >= 4096) ? cdiv(b, 64) : cdiv(n, 256);
        rad_mtl_dispatch(s, "mtl_nax_gemm_i8_64x256_8sg_dyn_f16", gx, gy, 1, 256, 1, 1, ibufs, 5, &p, sizeof(p));
        rad_mtl_mark_f16_out(y);
    } else if (!rad_mtl_flux_f16_out_disabled() && rad_mtl_get_flux_i8() > 0 && n >= 16384 && b >= 256 && (n & 127) == 0 && (k & 127) == 0) {
        rad_mtl_set_flux_f16_tag(y);
        if (b >= 2048) rad_mtl_dispatch(s, "mtl_nax_gemm_i8_128x128_8sg_dyn_f16", 16, cdiv((int)(cdiv(n, 128) * cdiv(b, 128)), 16), 1, 256, 1, 1, ibufs, 5, &p, sizeof(p));
        else rad_mtl_dispatch(s, "mtl_nax_gemm_i8_64x128_4sg_dyn_f16", cdiv(n, 128), cdiv(b, 64), 1, 128, 1, 1, ibufs, 5, &p, sizeof(p));
    } else if ((n & 127) == 0 && b >= 256) {
        uint32_t gx = (n >= 4096) ? cdiv(n, 128) : cdiv(b, 64);
        uint32_t gy = (n >= 4096) ? cdiv(b, 64) : cdiv(n, 128);
        rad_mtl_dispatch(s, "mtl_nax_gemm_i8_64x128_4sg_dyn", gx, gy, 1, 128, 1, 1, ibufs, 5, &p, sizeof(p));
    } else {
        uint32_t gx = cdiv(n, 64);
        uint32_t gy = cdiv(b, 128);
        uint32_t tot_tiles = gx * gy;
        rad_mtl_dispatch(s, "mtl_nax_gemm_i8_128x64", 16, cdiv((int)tot_tiles, 16), 1, 128, 1, 1, ibufs, 5, &p, sizeof(p));
    }
    return 0;
}

struct TreeCompactParamsExt { int pos0; int max_ctx; int n_head_kv; int dh; int is_swa; int is_q8kv; int n_acc; };

int rad_tree_compact_kv_slot(hipStream_t s, void* kc, void* vc, uint16_t* ks, uint16_t* vs, const int* d_path, int pos0, int max_ctx, int n_head_kv, int dh, int is_swa, int is_q8kv, int n_acc) {
    if (rad_mtl_stream_idle(s)) {
        size_t elem_b = is_q8kv ? 1u : 2u;
        size_t row_b = (size_t)dh * elem_b;
        uint8_t* k8 = reinterpret_cast<uint8_t*>(kc);
        uint8_t* v8 = reinterpret_cast<uint8_t*>(vc);
        for (int h = 0; h < n_head_kv; ++h) {
            size_t hbase = (size_t)h * (size_t)max_ctx;
            for (int step = 1; step < n_acc; ++step) {
                int src_idx = d_path[step];
                if (src_idx == step) continue;
                int s_slot = is_swa ? ((pos0 + src_idx) % max_ctx) : (pos0 + src_idx);
                int d_slot = is_swa ? ((pos0 + step) % max_ctx) : (pos0 + step);
                size_t sidx = hbase + (size_t)s_slot;
                size_t didx = hbase + (size_t)d_slot;
                memcpy(k8 + didx * row_b, k8 + sidx * row_b, row_b);
                memcpy(v8 + didx * row_b, v8 + sidx * row_b, row_b);
                if (is_q8kv) {
                    ks[didx] = ks[sidx];
                    vs[didx] = vs[sidx];
                }
            }
        }
        return 0;
    }
    const void* bufs[5] = {kc, vc, ks, vs, d_path};
    TreeCompactParamsExt p{pos0, max_ctx, n_head_kv, dh, is_swa, is_q8kv, n_acc};
    rad_mtl_dispatch(s, "mtl_tree_compact_kv_slot", (uint32_t)n_head_kv, 1, 1, (uint32_t)dh, 1, 1, bufs, 5, &p, sizeof(p));
    return 0;
}

static void* g_lowbit_wh = nullptr;
static size_t g_lowbit_wh_cap = 0;
static void* g_lowbit_xh = nullptr;
static size_t g_lowbit_xh_cap = 0;
static void* g_lowbit_xi8 = nullptr;
static size_t g_lowbit_xi8_cap = 0;
static void* g_lowbit_sx = nullptr;
static size_t g_lowbit_sx_cap = 0;
static void* g_lowbit_wi8 = nullptr;
static size_t g_lowbit_wi8_cap = 0;
static const void* g_xi8_cache_src = nullptr;
static int g_xi8_cache_b = 0;
static int g_xi8_cache_k = 0;
static uint64_t g_xi8_cache_gen = 0;
static const void* g_xh_cache_src = nullptr;
static int g_xh_cache_b = 0;
static int g_xh_cache_k = 0;
static uint64_t g_xh_cache_gen = 0;

struct LowBitCastParams { uint64_t n; };
struct Q2SoaEntry { void* wsoa; void* wt4; void* wi8; void* di8; void* sw; };

static std::unordered_map<const uint8_t*, Q2SoaEntry> g_q2_soa;
static size_t g_q2_wi8_cached_bytes = 0;

static bool q2_wi8_cache_allowed(size_t need) {
    static int env_on = (getenv("RAD_Q2_WI8_CACHE") == nullptr || strcmp(getenv("RAD_Q2_WI8_CACHE"), "0") != 0) ? 1 : 0;
    if (!env_on || !rad_mtl_has_nax()) return false;
    size_t free_b = 0, tot_b = 0;
    if (hipMemGetInfo(&free_b, &tot_b) != 0) return false;
    if (tot_b < (60ULL << 30)) return false;
    return (g_q2_wi8_cached_bytes + need) <= (tot_b / 3ULL);
}

static Q2SoaEntry get_or_pack_q2_soa_entry(hipStream_t s, const uint8_t* w, int n, int k, bool need_wi8 = false) {
    auto it = g_q2_soa.find(w);
    if (it != g_q2_soa.end()) {
        Q2SoaEntry& ent = it->second;
        if (need_wi8 && ent.wi8 == nullptr && rad_mtl_has_nax() && (k & 127) == 0) {
            int n_pad = (n + 127) & ~127;
            size_t wi8_bytes = (size_t)n_pad * (size_t)k;
            if (wi8_bytes <= 160000000ULL && q2_wi8_cache_allowed(wi8_bytes)) {
                void* wi8 = nullptr;
                void* sw = ent.sw;
                bool alloc_sw = (sw == nullptr);
                if (hipMalloc(&wi8, wi8_bytes) == 0 && (!alloc_sw || hipMalloc(&sw, (size_t)n * 4u) == 0)) {
                    RadLlmLowBitParams p{n, k, 1};
                    const void* ibufs[3] = {w, wi8, sw};
                    rad_mtl_dispatch_cache(s, "mtl_q2_0_to_wi8", (uint32_t)n_pad, 1, 1, 128, 1, 1, ibufs, 3, &p, sizeof(p));
                    g_q2_wi8_cached_bytes += wi8_bytes;
                    ent.wi8 = wi8;
                    ent.sw = sw;
                } else {
                    if (wi8) hipFree(wi8);
                    if (alloc_sw && sw) hipFree(sw);
                }
            }
        }
        return ent;
    }
    int nblk = k >> 6;
    RadLlmLowBitParams p{n, k, 1};
    void* wt4 = nullptr;
    void* wi8 = nullptr;
    void* wsoa = nullptr;
    void* di8 = nullptr;
    void* sw = nullptr;
    if (rad_mtl_has_nax()) {
        size_t t4_bytes = (size_t)n * (size_t)nblk * 16u;
        if (hipMalloc(&wt4, t4_bytes) == 0 && wt4 != nullptr) {
            const void* bufs[2] = {w, wt4};
            uint64_t tot_blk = (uint64_t)n * (uint64_t)nblk;
            rad_mtl_dispatch_cache(s, "mtl_q2_0_to_t4", (uint32_t)((tot_blk + 255u) / 256u), 1, 1, 256, 1, 1, bufs, 2, &p, sizeof(p));
        }
        if (need_wi8 && (k & 127) == 0) {
            int n_pad = (n + 127) & ~127;
            size_t wi8_bytes = (size_t)n_pad * (size_t)k;
            if (wi8_bytes <= 160000000ULL && q2_wi8_cache_allowed(wi8_bytes)) {
                if (hipMalloc(&wi8, wi8_bytes) == 0 && hipMalloc(&sw, (size_t)n * 4u) == 0) {
                    const void* ibufs[3] = {w, wi8, sw};
                    rad_mtl_dispatch_cache(s, "mtl_q2_0_to_wi8", (uint32_t)n_pad, 1, 1, 128, 1, 1, ibufs, 3, &p, sizeof(p));
                    g_q2_wi8_cached_bytes += wi8_bytes;
                } else {
                    if (wi8) hipFree(wi8);
                    if (sw) hipFree(sw);
                    wi8 = nullptr;
                    sw = nullptr;
                }
            }
        }
    }
    if (!rad_mtl_has_nax() || (need_wi8 && wi8 == nullptr)) {
        size_t rbytes = ((size_t)nblk * 18u + 15u) & ~15u;
        size_t total = (size_t)n * rbytes;
        if (hipMalloc(&wsoa, total) == 0 && wsoa != nullptr) {
            const void* bufs[2] = {w, wsoa};
            rad_mtl_dispatch_cache(s, "mtl_q2_0_to_q2_soa", cdiv(nblk, 16), cdiv(n, 16), 1, 16, 16, 1, bufs, 2, &p, sizeof(p));
            if (rad_mtl_has_nax() && (k & 127) == 0) {
                if (hipMalloc(&di8, (size_t)n * (size_t)nblk) == 0 && hipMalloc(&sw, (size_t)n * 4u) == 0) {
                    const void* sbufs[3] = {wsoa, di8, sw};
                    rad_mtl_dispatch_cache(s, "mtl_q2_soa_build_i8_scales", (uint32_t)n, 1, 1, 128, 1, 1, sbufs, 3, &p, sizeof(p));
                } else {
                    if (di8) hipFree(di8);
                    if (sw) hipFree(sw);
                    di8 = nullptr;
                    sw = nullptr;
                }
            }
        }
    }
    Q2SoaEntry ent{wsoa, wt4, wi8, di8, sw};
    g_q2_soa[w] = ent;
    return ent;
}

static void* get_or_pack_q2_soa(hipStream_t s, const uint8_t* w, int n, int k) {
    Q2SoaEntry e = get_or_pack_q2_soa_entry(s, w, n, k);
    return e.wt4 ? e.wt4 : e.wsoa;
}

static int dispatch_lowbit_f16(hipStream_t s, const char* deq_k, const uint8_t* w, const float* x, float* y, int n, int k, int b) {
    size_t wh_need = (size_t)n * (size_t)k * 2u;
    size_t xh_need = (size_t)(b + 64) * (size_t)k * 2u;
    if (wh_need > g_lowbit_wh_cap) {
        if (g_lowbit_wh) {
            hipStreamSynchronize(s);
            hipFree(g_lowbit_wh);
        }
        hipMalloc(&g_lowbit_wh, wh_need);
        g_lowbit_wh_cap = wh_need;
    }
    if (xh_need > g_lowbit_xh_cap) {
        if (g_lowbit_xh) {
            hipStreamSynchronize(s);
            hipFree(g_lowbit_xh);
        }
        hipMalloc(&g_lowbit_xh, xh_need);
        g_lowbit_xh_cap = xh_need;
    }
    RadLlmLowBitParams lp{n, k, b};
    const void* dbufs[2] = {w, g_lowbit_wh};
    rad_mtl_dispatch(s, deq_k, (uint32_t)n, 1, 1, 128, 1, 1, dbufs, 2, &lp, sizeof(lp));
    uint64_t nx = (uint64_t)b * (uint64_t)k;
    LowBitCastParams cpx{nx};
    const void* xbufs[2] = {x, g_lowbit_xh};
    const void* mbufs[3] = {g_lowbit_wh, g_lowbit_xh, y};
    Q8GemmParams gp{n, k, b, 1.0f};
    if (rad_mtl_has_nax()) {
        rad_mtl_dispatch(s, "mtl_nax_f32_to_f16", (uint32_t)((nx + 1023u) / 1024u), 1, 1, 256, 1, 1, xbufs, 2, &cpx, sizeof(cpx));
        if (b <= 16) {
            rad_mtl_dispatch(s, "mtl_nax_gemm_f16_b16", cdiv(n, 32), 1, 1, 64, 1, 1, mbufs, 3, &gp, sizeof(gp));
        } else if (b >= 128) {
            uint32_t tot_tiles = cdiv(n, 64) * cdiv(b, 128);
            rad_mtl_dispatch(s, "mtl_nax_gemm_f16_pf128x64", 16, cdiv((int)tot_tiles, 16), 1, 128, 1, 1, mbufs, 3, &gp, sizeof(gp));
        } else {
            uint32_t tot_tiles = cdiv(n, 64) * cdiv(b, 64);
            rad_mtl_dispatch(s, "mtl_nax_gemm_f16_pf64_w", 16, cdiv((int)tot_tiles, 16), 1, 128, 1, 1, mbufs, 3, &gp, sizeof(gp));
        }
    } else {
        rad_mtl_dispatch(s, "mtl_rad_f32_to_f16", (uint32_t)((nx + 1023u) / 1024u), 1, 1, 256, 1, 1, xbufs, 2, &cpx, sizeof(cpx));
        rad_mtl_dispatch(s, "mtl_gemm_f16_simd32x64", cdiv(n, 64), cdiv(b, 32), 1, 128, 1, 1, mbufs, 3, &gp, sizeof(gp));
    }
    return 0;
}

int rad_llm_gemm_q1_0(hipStream_t s, const uint8_t* w, const float* x, float* y, int n, int k, int b) {
    if (b >= (rad_mtl_has_nax() ? 4 : 16) && (k & 127) == 0 && (n & 63) == 0 && (size_t)n * (size_t)k <= 160000000ULL) return dispatch_lowbit_f16(s, "mtl_rad_llm_q1_0_dequant_f16", w, x, y, n, k, b);
    const void* bufs[3] = {w, x, y};
    RadLlmLowBitParams p{n, k, b};
    if (b >= 2) rad_mtl_dispatch(s, "mtl_rad_llm_gemm_q1_0_multi", cdiv(n, 4), cdiv(b, 8), 1, 128, 1, 1, bufs, 3, &p, sizeof(p));
    else rad_mtl_dispatch(s, "mtl_rad_llm_gemm_q1_0", cdiv(n, 4), (uint32_t)b, 1, 128, 1, 1, bufs, 3, &p, sizeof(p));
    return 0;
}

int rad_llm_gemm_q2_0(hipStream_t s, const uint8_t* w, const float* x, float* y, int n, int k, int b) {
    if ((k & 63) == 0) {
        bool want_wi8 = (b >= 64);
        Q2SoaEntry ent = get_or_pack_q2_soa_entry(s, w, n, k, want_wi8);
        if (rad_mtl_has_nax() && b >= 64 && (k & 127) == 0 && ent.wi8 != nullptr && ent.sw != nullptr) {
            int m_pad = (b + 127) & ~127;
            size_t xi8_need = (size_t)m_pad * (size_t)k;
            size_t sx_need = (size_t)m_pad * 4u;
            if (xi8_need > g_lowbit_xi8_cap) {
                if (g_lowbit_xi8) { hipStreamSynchronize(s); hipFree(g_lowbit_xi8); }
                hipMalloc(&g_lowbit_xi8, xi8_need);
                g_lowbit_xi8_cap = xi8_need;
                g_xi8_cache_src = nullptr;
            }
            if (sx_need > g_lowbit_sx_cap) {
                if (g_lowbit_sx) { hipStreamSynchronize(s); hipFree(g_lowbit_sx); }
                hipMalloc(&g_lowbit_sx, sx_need);
                g_lowbit_sx_cap = sx_need;
                g_xi8_cache_src = nullptr;
            }
            Q8GemmParams gp{n, k, b, 1.0f};
            if (!(x == g_xi8_cache_src && b == g_xi8_cache_b && k == g_xi8_cache_k && rad_mtl_get_gen() == g_xi8_cache_gen)) {
                const void* qbufs[3] = {x, g_lowbit_xi8, g_lowbit_sx};
                rad_mtl_dispatch(s, "mtl_nax_f32_to_i8_row", (uint32_t)b, 1, 1, 256, 1, 1, qbufs, 3, &gp, sizeof(gp));
            }
            const void* ibufs[5] = {ent.wi8, g_lowbit_xi8, y, ent.sw, g_lowbit_sx};
            uint32_t tot_tiles = cdiv(n, 128) * cdiv(b, 128);
            rad_mtl_dispatch(s, "mtl_nax_gemm_i8_128x128_8sg_k128", 16, cdiv((int)tot_tiles, 16), 1, 256, 1, 1, ibufs, 5, &gp, sizeof(gp));
            g_xi8_cache_src = x;
            g_xi8_cache_b = b;
            g_xi8_cache_k = k;
            g_xi8_cache_gen = rad_mtl_get_gen();
            return 0;
        }
        if (b < 64 && ent.wt4 != nullptr) {
            if (b == 1) {
                const void* bufs[3] = {ent.wt4, x, y};
                RadLlmLowBitParams p{n, k, b};
                rad_mtl_dispatch(s, "mtl_gemv_q2_t4_b1_2r", cdiv(n, 16), 1, 1, 128, 1, 1, bufs, 3, &p, sizeof(p));
            } else {
                size_t xh_need = (size_t)b * (size_t)k * 2u;
                if (xh_need > g_lowbit_xh_cap) {
                    if (g_lowbit_xh) { hipStreamSynchronize(s); hipFree(g_lowbit_xh); }
                    hipMalloc(&g_lowbit_xh, xh_need);
                    g_lowbit_xh_cap = xh_need;
                    g_xh_cache_src = nullptr;
                }
                uint64_t nx = (uint64_t)b * (uint64_t)k;
                LowBitCastParams cpx{nx};
                const void* xbufs[2] = {x, g_lowbit_xh};
                bool xh_hit = (x == g_xh_cache_src && b == g_xh_cache_b && k == g_xh_cache_k && rad_mtl_get_gen() == g_xh_cache_gen);
                if (!xh_hit) {
                    rad_mtl_dispatch(s, rad_mtl_has_nax() ? "mtl_nax_f32_to_f16" : "mtl_rad_f32_to_f16", (uint32_t)((nx + 1023u) / 1024u), 1, 1, 256, 1, 1, xbufs, 2, &cpx, sizeof(cpx));
                }
                const void* mbufs[3] = {ent.wt4, g_lowbit_xh, y};
                if (rad_mtl_has_nax() && b >= 17) {
                    Q8GemmParams gp{n, k, b, 1.0f};
                    rad_mtl_dispatch(s, "mtl_nax_gemm_q2_t4_f16_b32", cdiv(n, 64), cdiv(b, 32), 1, 128, 1, 1, mbufs, 3, &gp, sizeof(gp));
                } else if (rad_mtl_has_nax() && b >= 5) {
                    Q8GemmParams gp{n, k, b, 1.0f};
                    rad_mtl_dispatch(s, "mtl_nax_gemm_q2_t4_f16_b16", cdiv(n, 32), cdiv(b, 16), 1, 128, 1, 1, mbufs, 3, &gp, sizeof(gp));
                } else if (b <= 4) {
                    RadLlmLowBitParams p{n, k, b};
                    rad_mtl_dispatch(s, "mtl_gemm_q2_t4_b4_f16", cdiv(n, 8), 1, 1, 128, 1, 1, mbufs, 3, &p, sizeof(p));
                } else if (b <= 8) {
                    RadLlmLowBitParams p{n, k, b};
                    rad_mtl_dispatch(s, "mtl_gemm_q2_t4_b8_f16", cdiv(n, 8), 1, 1, 128, 1, 1, mbufs, 3, &p, sizeof(p));
                } else {
                    RadLlmLowBitParams p{n, k, b};
                    rad_mtl_dispatch(s, "mtl_gemm_q2_t4_b16_f16", cdiv(n, 8), cdiv(b, 16), 1, 128, 1, 1, mbufs, 3, &p, sizeof(p));
                }
                g_xh_cache_src = x;
                g_xh_cache_b = b;
                g_xh_cache_k = k;
                g_xh_cache_gen = rad_mtl_get_gen();
            }
            return 0;
        }
        void* wsoa = ent.wsoa;
        if (wsoa != nullptr) {
            if (rad_mtl_has_nax() && b >= 64 && (k & 127) == 0 && ent.di8 != nullptr && ent.sw != nullptr) {
                int m_pad = (b + 127) & ~127;
                size_t xi8_need = (size_t)m_pad * (size_t)k;
                size_t sx_need = (size_t)m_pad * 4u;
                if (xi8_need > g_lowbit_xi8_cap) {
                    if (g_lowbit_xi8) { hipStreamSynchronize(s); hipFree(g_lowbit_xi8); }
                    hipMalloc(&g_lowbit_xi8, xi8_need);
                    g_lowbit_xi8_cap = xi8_need;
                    g_xi8_cache_src = nullptr;
                }
                if (sx_need > g_lowbit_sx_cap) {
                    if (g_lowbit_sx) { hipStreamSynchronize(s); hipFree(g_lowbit_sx); }
                    hipMalloc(&g_lowbit_sx, sx_need);
                    g_lowbit_sx_cap = sx_need;
                    g_xi8_cache_src = nullptr;
                }
                Q8GemmParams gp{n, k, b, 1.0f};
                if (!(x == g_xi8_cache_src && b == g_xi8_cache_b && k == g_xi8_cache_k && rad_mtl_get_gen() == g_xi8_cache_gen)) {
                    const void* qbufs[3] = {x, g_lowbit_xi8, g_lowbit_sx};
                    rad_mtl_dispatch(s, "mtl_nax_f32_to_i8_row", (uint32_t)b, 1, 1, 256, 1, 1, qbufs, 3, &gp, sizeof(gp));
                }
                int n_pad = (n + 127) & ~127;
                size_t wi8_need = (size_t)n_pad * (size_t)k;
                if (b >= 128 && wi8_need <= 160000000ULL) {
                    if (wi8_need > g_lowbit_wi8_cap) {
                        if (g_lowbit_wi8) { hipStreamSynchronize(s); hipFree(g_lowbit_wi8); }
                        hipMalloc(&g_lowbit_wi8, wi8_need);
                        g_lowbit_wi8_cap = wi8_need;
                    }
                    RadLlmLowBitParams dp{n, k, 1};
                    const void* dbufs[3] = {wsoa, ent.di8, g_lowbit_wi8};
                    rad_mtl_dispatch(s, "mtl_q2_tp_dequant_i8", cdiv(k >> 6, 16), cdiv(n_pad, 16), 1, 16, 16, 1, dbufs, 3, &dp, sizeof(dp));
                    const void* ibufs[5] = {g_lowbit_wi8, g_lowbit_xi8, y, ent.sw, g_lowbit_sx};
                    uint32_t tot_tiles = cdiv(n, 128) * cdiv(b, 128);
                    rad_mtl_dispatch(s, "mtl_nax_gemm_i8_128x128_8sg_k128", 16, cdiv((int)tot_tiles, 16), 1, 256, 1, 1, ibufs, 5, &gp, sizeof(gp));
                    g_xi8_cache_src = x;
                    g_xi8_cache_b = b;
                    g_xi8_cache_k = k;
                    g_xi8_cache_gen = rad_mtl_get_gen();
                    return 0;
                }
                const void* mbufs[6] = {wsoa, ent.di8, g_lowbit_xi8, y, ent.sw, g_lowbit_sx};
                if (b >= 128) {
                    uint32_t tot_tiles = cdiv(n, 128) * cdiv(b, 128);
                    rad_mtl_dispatch(s, "mtl_nax_gemm_q2_soa_i8_pf128x128", 16, cdiv((int)tot_tiles, 16), 1, 256, 1, 1, mbufs, 6, &gp, sizeof(gp));
                } else {
                    uint32_t tot_tiles = cdiv(n, 128) * cdiv(b, 64);
                    rad_mtl_dispatch(s, "mtl_nax_gemm_q2_soa_i8_pf64x128", 16, cdiv((int)tot_tiles, 16), 1, 128, 1, 1, mbufs, 6, &gp, sizeof(gp));
                }
                g_xi8_cache_src = x;
                g_xi8_cache_b = b;
                g_xi8_cache_k = k;
                g_xi8_cache_gen = rad_mtl_get_gen();
                return 0;
            }
            if (b >= (rad_mtl_has_nax() ? 2 : 6)) {
                size_t xh_need = (size_t)b * (size_t)k * 2u;
                if (xh_need > g_lowbit_xh_cap) {
                    if (g_lowbit_xh) {
                        hipStreamSynchronize(s);
                        hipFree(g_lowbit_xh);
                    }
                    hipMalloc(&g_lowbit_xh, xh_need);
                    g_lowbit_xh_cap = xh_need;
                    g_xh_cache_src = nullptr;
                }
                uint64_t nx = (uint64_t)b * (uint64_t)k;
                LowBitCastParams cpx{nx};
                const void* xbufs[2] = {x, g_lowbit_xh};
                const void* mbufs[3] = {wsoa, g_lowbit_xh, y};
                bool xh_hit = (x == g_xh_cache_src && b == g_xh_cache_b && k == g_xh_cache_k && rad_mtl_get_gen() == g_xh_cache_gen);
                if (rad_mtl_has_nax()) {
                    if (!xh_hit) {
                        rad_mtl_dispatch(s, "mtl_nax_f32_to_f16", (uint32_t)((nx + 1023u) / 1024u), 1, 1, 256, 1, 1, xbufs, 2, &cpx, sizeof(cpx));
                    }
                    Q8GemmParams gp{n, k, b, 1.0f};
                    if (b <= 16) {
                        rad_mtl_dispatch(s, "mtl_nax_gemm_q2_soa_b16", cdiv(n, 64), 1, 1, 128, 1, 1, mbufs, 3, &gp, sizeof(gp));
                    } else if (b >= 128) {
                        uint32_t tot_tiles = cdiv(n, 64) * cdiv(b, 128);
                        rad_mtl_dispatch(s, "mtl_nax_gemm_q2_soa_pf128x64", 16, cdiv((int)tot_tiles, 16), 1, 128, 1, 1, mbufs, 3, &gp, sizeof(gp));
                    } else {
                        uint32_t tot_tiles = cdiv(n, 64) * cdiv(b, 64);
                        rad_mtl_dispatch(s, "mtl_nax_gemm_q2_soa_pf64x64", 16, cdiv((int)tot_tiles, 16), 1, 128, 1, 1, mbufs, 3, &gp, sizeof(gp));
                    }
                } else {
                    if (!xh_hit) {
                        rad_mtl_dispatch(s, "mtl_rad_f32_to_f16", (uint32_t)((nx + 1023u) / 1024u), 1, 1, 256, 1, 1, xbufs, 2, &cpx, sizeof(cpx));
                    }
                    RadLlmLowBitParams p{n, k, b};
                    if (b > 32) {
                        uint32_t tot_tiles = cdiv(n, 64) * cdiv(b, 64);
                        rad_mtl_dispatch(s, "mtl_gemm_q2_soa_simd64x64_k32", 8, cdiv((int)tot_tiles, 8), 1, 128, 1, 1, mbufs, 3, &p, sizeof(p));
                    } else {
                        rad_mtl_dispatch(s, "mtl_gemm_q2_soa_simd32x64", cdiv(n, 64), cdiv(b, 32), 1, 128, 1, 1, mbufs, 3, &p, sizeof(p));
                    }
                }
                g_xh_cache_src = x;
                g_xh_cache_b = b;
                g_xh_cache_k = k;
                g_xh_cache_gen = rad_mtl_get_gen();
                return 0;
            }
            const void* bufs[3] = {wsoa, x, y};
            RadLlmLowBitParams p{n, k, b};
            rad_mtl_dispatch(s, "mtl_gemv_q2_soa_b1", cdiv(n, 16), (uint32_t)b, 1, 128, 1, 1, bufs, 3, &p, sizeof(p));
            return 0;
        }
    }
    const void* bufs[3] = {w, x, y};
    RadLlmLowBitParams p{n, k, b};
    rad_mtl_dispatch(s, "mtl_rad_llm_gemm_q2_0", cdiv(n, 8), (uint32_t)b, 1, 128, 1, 1, bufs, 3, &p, sizeof(p));
    return 0;
}

struct RadLlmShortConvParamsExt { int d_dim; int l_cache; int B; int write_q8; };
struct RadLlmHeadGateParamsExt { int n_head; int dh; int B; int write_q8; };
struct RadLlmPostResRmsParamsExt { int n; int B; float eps; float offset; int has_delta; int has_post; int write_q8; };
struct RadLlmGuActParamsExt { int n_ff; int k_dim; int act_kind; };
struct RadLlmQkvB1ParamsExt { int n_q; int n_kv; int k_dim; };
struct RadLlmGqaSplitParamsExt { int seq_len; int n_head; int n_head_kv; int dh; int swa_window; int n_splits; float softcap; };
struct RadNaxGemvSplitParamsExt { int n; int k; int n_splits; };

static void* g_gqa_split_part = nullptr;
static size_t g_gqa_split_part_cap = 0;
static void* g_gemv_split_part = nullptr;
static size_t g_gemv_split_part_cap = 0;

int rad_mtl_nax_gemv_q4_tp_b1(hipStream_t s, const uint8_t* w, const void* xq, float* y, int n, int k) {
    int nblk = k >> 5;
    if ((n & 3) == 0 && n >= 256 && n <= 1024 && nblk >= 192) {
        int n_splits = (n <= 320) ? 5 : 4;
        size_t need = (size_t)n_splits * (size_t)n * 4u;
        void* part = grow_vae_buf(g_gemv_split_part, g_gemv_split_part_cap, need);
        RadNaxGemvSplitParamsExt sp{n, k, n_splits};
        const void* b1[3] = {w, xq, part};
        rad_mtl_dispatch(s, "mtl_nax_gemv_q4_0_tp_b1_split", cdiv(n, 32), (uint32_t)n_splits, 1, 128, 1, 1, b1, 3, &sp, sizeof(sp));
        const void* b2[2] = {part, y};
        rad_mtl_dispatch(s, "mtl_nax_gemv_split_reduce", cdiv(n >> 2, 256), 1, 1, 256, 1, 1, b2, 2, &sp, sizeof(sp));
        return 0;
    }
    const void* bufs[3] = {w, xq, y};
    GemmParamsExt gp{n, k, 1, 1.0f};
    if (n <= 6144 && nblk >= 64) {
        rad_mtl_dispatch(s, "mtl_nax_gemv_q4_0_tp_b1_8sg", cdiv(n, 32), 1, 1, 256, 1, 1, bufs, 3, &gp, sizeof(gp));
        return 0;
    }
    rad_mtl_dispatch(s, "mtl_nax_gemv_q4_0_tp_b1", cdiv(n, 64), 1, 1, 128, 1, 1, bufs, 3, &gp, sizeof(gp));
    return 0;
}

static std::unordered_map<const void*, void*> g_q8_to_soa_cache;

int rad_mtl_q8_soa_dispatch(hipStream_t s, const uint8_t* w, const void* xq, float* y, int n, int k, int b) {
    if ((k & 31) != 0 || n < 512) return 0;
    void* wsoa = nullptr;
    auto it = g_q8_to_soa_cache.find(w);
    if (it != g_q8_to_soa_cache.end()) {
        wsoa = it->second;
    } else {
        int nblk = k >> 5;
        size_t rbytes = (size_t)nblk * 32u + (((size_t)nblk * 2u + 15u) & ~15u);
        size_t bytes = (size_t)n * rbytes;
        if (hipMalloc(&wsoa, bytes) != 0) return 0;
        GemmParamsExt cp{n, k, 1, 1.0f};
        const void* cbufs[2] = {w, wsoa};
        uint64_t tot = (uint64_t)n * (uint64_t)nblk;
        rad_mtl_dispatch_cache(nullptr, "mtl_q8_0_to_q8_soa", (uint32_t)((tot + 255u) / 256u), 1, 1, 256, 1, 1, cbufs, 2, &cp, sizeof(cp));
        hipStreamSynchronize(nullptr);
        g_q8_to_soa_cache.emplace(w, wsoa);
    }
    GemmParamsExt gp{n, k, b, 1.0f};
    const void* bufs[3] = {wsoa, xq, y};
    if (b == 1) {
        rad_mtl_dispatch(s, "mtl_gemv_q8_soa_b1", cdiv(n, 32), 1, 1, 128, 1, 1, bufs, 3, &gp, sizeof(gp));
    } else {
        rad_mtl_dispatch(s, "mtl_gemm_q8_soa_b8_fast", cdiv(n, 16), cdiv(b, 8), 1, 128, 1, 1, bufs, 3, &gp, sizeof(gp));
    }
    return 1;
}

int rad_mtl_q8_soa_b1_dispatch(hipStream_t s, const uint8_t* w, const void* xq, float* y, int n, int k) {
    return rad_mtl_q8_soa_dispatch(s, w, xq, y, n, k, 1);
}

static std::unordered_map<const void*, void*> g_nonnax_wf16_cache;
static size_t g_nonnax_wf16_bytes = 0;
static void *g_nonnax_wh_tmp = nullptr, *g_nonnax_xh_buf = nullptr;
static size_t g_nonnax_wh_tmp_cap = 0, g_nonnax_xh_cap = 0;
static const void* g_nonnax_xh_tag = nullptr;
static int g_nonnax_xh_k = 0, g_nonnax_xh_b = 0;
static uint64_t g_nonnax_xh_gen = 0;

int rad_mtl_nonnax_f16_gemm(hipStream_t s, const uint8_t* w, const void* xq, float* y, int n, int k, int b, int is_q8) {
    if (b < 64 || (k & 31) != 0 || (n & 31) != 0) return 0;
    uint64_t entry_gen = rad_mtl_get_gen();
    void* wh = nullptr;
    auto it = g_nonnax_wf16_cache.find(w);
    if (it != g_nonnax_wf16_cache.end()) {
        wh = it->second;
    } else {
        size_t w_bytes = (size_t)n * (size_t)k * 2u;
        size_t free_b = 0, tot_b = 0;
        hipMemGetInfo(&free_b, &tot_b);
        size_t cap = (tot_b >= (48ULL << 30)) ? (32ULL << 30) : ((tot_b >= (24ULL << 30)) ? (12ULL << 30) : (4ULL << 30));
        if (g_nonnax_wf16_bytes + w_bytes <= cap && hipMalloc(&wh, w_bytes) == 0) {
            GemmParamsExt dp{n, k, 1, 1.0f};
            const void* dbufs[2] = {w, wh};
            rad_mtl_dispatch_cache(s, is_q8 ? "mtl_q8_0_to_f16" : "mtl_q4_0_soa_to_f16", (uint32_t)n, 1, 1, 128, 1, 1, dbufs, 2, &dp, sizeof(dp));
            g_nonnax_wf16_cache.emplace(w, wh);
            g_nonnax_wf16_bytes += w_bytes;
        } else {
            wh = grow_vae_buf(g_nonnax_wh_tmp, g_nonnax_wh_tmp_cap, w_bytes);
            if (!wh) return 0;
            GemmParamsExt dp{n, k, 1, 1.0f};
            const void* dbufs[2] = {w, wh};
            rad_mtl_dispatch(s, is_q8 ? "mtl_q8_0_to_f16" : "mtl_q4_0_soa_to_f16", (uint32_t)n, 1, 1, 128, 1, 1, dbufs, 2, &dp, sizeof(dp));
        }
    }
    size_t xh_bytes = (size_t)b * (size_t)k * 2u;
    void* xh = grow_vae_buf(g_nonnax_xh_buf, g_nonnax_xh_cap, xh_bytes);
    if (!(g_nonnax_xh_tag == xq && g_nonnax_xh_k == k && g_nonnax_xh_b == b && g_nonnax_xh_gen == entry_gen)) {
        GemmParamsExt xp{n, k, b, 1.0f};
        const void* xbufs[2] = {xq, xh};
        rad_mtl_dispatch(s, "mtl_q8_1_to_f16_row", (uint32_t)b, 1, 1, 128, 1, 1, xbufs, 2, &xp, sizeof(xp));
    }
    if (!rad_mtl_mps_f16_gemm(s, wh, xh, y, n, k, b)) {
        GemmParamsExt gp{n, k, b, 1.0f};
        const void* gbufs[3] = {wh, xh, y};
        rad_mtl_dispatch(s, "mtl_gemm_f16_simd64x64", cdiv(n, 64), cdiv(b, 64), 1, 128, 1, 1, gbufs, 3, &gp, sizeof(gp));
    }
    g_nonnax_xh_tag = xq;
    g_nonnax_xh_k = k;
    g_nonnax_xh_b = b;
    g_nonnax_xh_gen = rad_mtl_get_gen();
    return 1;
}

int rad_mtl_ane_q4_linear_try(hipStream_t s, const uint8_t* w, const void* xq, const float* xf32, float* y, int n, int k, int b) {
    if (xf32 && b >= 256 && (k & 31) == 0) {
        int b_ane = rad_ane_linear_split(n, k, b);
        if (b_ane > 0 && b_ane <= b) {
            hipStreamSynchronize(s);
            int b_gpu = b - b_ane;
            if (b_gpu > 0) {
                int nblk = k >> 5;
                const uint8_t* xq_gpu = reinterpret_cast<const uint8_t*>(xq) + (size_t)b_ane * (size_t)nblk * 40u;
                float* y_gpu = y + (size_t)b_ane * (size_t)n;
                if (!rad_mtl_nonnax_f16_gemm(s, w, xq_gpu, y_gpu, n, k, b_gpu, 0)) {
                    GemmParamsExt gp{n, k, b_gpu, 1.0f};
                    const void* gbufs[3] = {w, xq_gpu, y_gpu};
                    if (b_gpu >= 32) {
                        rad_mtl_dispatch(s, "mtl_gemm_q4_0_simdgroup_32x64", cdiv(n, 64), cdiv(b_gpu, 32), 1, 128, 1, 1, gbufs, 3, &gp, sizeof(gp));
                    } else if (b_gpu >= 17) {
                        rad_mtl_dispatch(s, "mtl_gemm_q4_0_simdgroup", cdiv(n, 32), cdiv(b_gpu, 32), 1, 128, 1, 1, gbufs, 3, &gp, sizeof(gp));
                    } else if (b_gpu >= 9) {
                        rad_mtl_dispatch(s, "mtl_gemm_q4_0_b16_sg", cdiv(n, 32), cdiv(b_gpu, 16), 1, 128, 1, 1, gbufs, 3, &gp, sizeof(gp));
                    } else {
                        rad_mtl_dispatch(s, "mtl_gemm_q4_0_b8_sg", cdiv(n, 16), cdiv(b_gpu, 8), 1, 128, 1, 1, gbufs, 3, &gp, sizeof(gp));
                    }
                }
                rad_mtl_flush_async(s);
            }
            if (rad_ane_gemm_q4_i8(s, w, xf32, y, n, k, b_ane, 0)) {
                return 1;
            }
            if (b_gpu > 0) {
                GemmParamsExt gp{n, k, b_ane, 1.0f};
                const void* gbufs[3] = {w, xq, y};
                if (!rad_mtl_nonnax_f16_gemm(s, w, xq, y, n, k, b_ane, 0)) {
                    rad_mtl_dispatch(s, "mtl_gemm_q4_0_simdgroup_32x64", cdiv(n, 64), cdiv(b_ane, 32), 1, 128, 1, 1, gbufs, 3, &gp, sizeof(gp));
                }
                return 1;
            }
        }
    }
    return rad_mtl_nonnax_f16_gemm(s, w, xq, y, n, k, b, 0);
}

int rad_llm_lfm_shortconv(hipStream_t s, const float* bcx, const float* conv_w, float* state, float* out, void* out_q8, int d_dim, int l_cache, int b, int write_q8) {
    if (write_q8 != 0 && b == 1 && out_q8 != nullptr) {
        rad_mtl_invalidate_xf16(out_q8);
    }
    RadLlmShortConvParamsExt p{d_dim, l_cache, b, (write_q8 != 0 && b == 1 && out_q8 != nullptr) ? 1 : 0};
    if (b >= 16 && l_cache <= 16) {
        const void* pbufs[4] = {bcx, conv_w, state, out};
        rad_mtl_dispatch(s, "mtl_rad_llm_lfm_shortconv_par", cdiv(d_dim, 64), cdiv(b, 16), 1, 64, 4, 1, pbufs, 4, &p, sizeof(p));
        const void* sbufs[2] = {bcx, state};
        rad_mtl_dispatch(s, "mtl_rad_llm_lfm_shortconv_state", cdiv(d_dim, 256), 1, 1, 256, 1, 1, sbufs, 2, &p, sizeof(p));
        return 0;
    }
    const void* bufs[5] = {bcx, conv_w, state, out, out_q8 ? out_q8 : (void*)out};
    rad_mtl_dispatch(s, "mtl_rad_llm_lfm_shortconv", cdiv(d_dim, 256), 1, 1, 256, 1, 1, bufs, 5, &p, sizeof(p));
    return 0;
}

int rad_llm_head_gate_mul(hipStream_t s, float* attn_out, const float* gate_logits, void* out_q8, int n_head, int dh, int b, int write_q8) {
    if (write_q8 != 0 && b == 1 && out_q8 != nullptr) {
        rad_mtl_invalidate_xf16(out_q8);
    }
    const void* bufs[3] = {attn_out, gate_logits, out_q8 ? out_q8 : (void*)attn_out};
    RadLlmHeadGateParamsExt p{n_head, dh, b, (write_q8 != 0 && b == 1 && out_q8 != nullptr) ? 1 : 0};
    uint32_t tot = (uint32_t)((size_t)b * (size_t)n_head * (size_t)dh);
    rad_mtl_dispatch(s, "mtl_rad_llm_head_gate_mul", (tot + 255u) / 256u, 1, 1, 256, 1, 1, bufs, 3, &p, sizeof(p));
    return 0;
}

extern "C" int rad_nax_rmsnorm_to_i8_try(hipStream_t s, const float* x, const float* w, void* q8_out, int n, int b, float eps, float offset);
extern "C" int rad_quantize_q8_1(hipStream_t s, const float* x, void* y, int k, int b);
extern "C" void* rad_mtl_alloc_xf16_for_f32(const void* xq, const float* x, int k, int b);
extern "C" int rad_mtl_prefill_i8_enabled(void);
extern "C" int rad_mtl_alloc_xf16_i8_slot_f32(const void* xq, const float* x, int k, int b, void** out_xi8, void** out_sx);
extern "C" int rad_mtl_alloc_pre_f16(const float* f32_tag, int k, int b, void** out_xh);

int rad_llm_post_res_rmsnorm_q8(hipStream_t s, float* cur, const float* delta, const float* post_w, const float* norm_w, float* norm_out, void* q8_out, int n, int b, float eps, float weight_offset, int write_q8) {
    rad_mtl_flush_pending_moe_slots(s, delta);
    int want_q8 = (write_q8 & 1) != 0 ? 1 : 0;
    int post_mode = (post_w != nullptr) ? (((write_q8 & 2) != 0) ? 2 : 1) : 0;
    if (want_q8 != 0 && delta == nullptr && q8_out != nullptr && rad_nax_rmsnorm_to_i8_try(s, cur, norm_w, q8_out, n, b, eps, weight_offset)) {
        return 0;
    }
    if (want_q8 != 0 && q8_out != nullptr && b >= 128 && (n & 63) == 0 && n <= 8192 && rad_mtl_has_nax() && rad_mtl_has_tp_q4() && rad_mtl_prefill_i8_enabled()) {
        void* xi8 = nullptr;
        void* sx = nullptr;
        if (rad_mtl_alloc_xf16_i8_slot_f32(q8_out, norm_out, n, b, &xi8, &sx)) {
            const void* ibufs[7] = {cur, delta ? delta : cur, post_w ? post_w : norm_w, norm_w, norm_out, xi8, sx};
            RadLlmPostResRmsParamsExt p{n, b, eps, weight_offset, delta != nullptr ? 1 : 0, post_mode, 3};
            rad_mtl_dispatch(s, "mtl_rad_llm_post_res_rmsnorm_i8", (uint32_t)b, 1, 1, 256, 1, 1, ibufs, 7, &p, sizeof(p));
            return 0;
        }
    }
    int do_q8 = 0;
    void* dst_q = q8_out ? q8_out : (void*)norm_out;
    if (want_q8 != 0 && q8_out != nullptr && (n & 31) == 0 && n <= 8192) {
        if (b == 1) {
            do_q8 = 1;
            rad_mtl_invalidate_xf16(q8_out);
        } else if (b >= 2 && b < 128 && rad_mtl_has_nax() && rad_mtl_has_tp_q4()) {
            void* xh = rad_mtl_alloc_xf16_for_f32(q8_out, norm_out, n, b);
            if (xh != nullptr) {
                dst_q = xh;
                do_q8 = 2;
            }
        }
    }
    const void* bufs[6] = {cur, delta ? delta : cur, post_w ? post_w : norm_w, norm_w, norm_out, dst_q};
    RadLlmPostResRmsParamsExt p{n, b, eps, weight_offset, delta != nullptr ? 1 : 0, post_mode, do_q8};
    rad_mtl_dispatch(s, "mtl_rad_llm_post_res_rmsnorm_q8", (uint32_t)b, 1, 1, 256, 1, 1, bufs, 6, &p, sizeof(p));
    if (want_q8 != 0 && do_q8 == 0 && q8_out != nullptr && (n & 31) == 0) {
        rad_quantize_q8_1(s, norm_out, q8_out, n, b);
    }
    return 0;
}

int rad_llm_gu_act_q8_b1(hipStream_t s, const uint8_t* w_gate, const uint8_t* w_up, const void* xq, void* out_q8, int n_ff, int k_dim, int act_kind) {
    rad_mtl_invalidate_xf16(out_q8);
    const void* bufs[4] = {w_gate, w_up, xq, out_q8};
    RadLlmGuActParamsExt p{n_ff, k_dim, act_kind};
    bool use_tp = (rad_mtl_has_nax() && rad_mtl_is_tp_q4(w_gate) && rad_mtl_is_tp_q4(w_up));
    rad_mtl_dispatch(s, use_tp ? "mtl_nax_gu_act_q8_q4_tp_b1" : "mtl_rad_llm_gu_act_q8_q4_b1", cdiv(n_ff, 32), 1, 1, use_tp ? 256u : 128u, 1, 1, bufs, 4, &p, sizeof(p));
    return 0;
}

extern int rad_gemm_q4_0_sudot4(hipStream_t s, const uint8_t* W, const void* Xq, float* Y, int n, int k, int B);

int rad_llm_qkvg_q4_b1(hipStream_t s, const uint8_t* wq, const uint8_t* wk, const uint8_t* wv, const uint8_t* wg, const void* xq, float* q_out, float* k_out, float* v_out, float* g_out, int n_q, int n_kv, int n_g, int k_dim) {
    if (!rad_mtl_has_nax() || !rad_mtl_is_tp_q4(wq) || !rad_mtl_is_tp_q4(wk) || !rad_mtl_is_tp_q4(wv) || !rad_mtl_is_tp_q4(wg) || (k_dim & 31) != 0) {
        return 1;
    }
    struct { int n_q; int n_kv; int n_g; int k_dim; } p{n_q, n_kv, n_g, k_dim};
    const void* bufs[9] = {wq, wk, wv, wg, xq, q_out, k_out, v_out, g_out};
    uint32_t total_tiles = cdiv(n_q, 32) + 2u * cdiv(n_kv, 32) + cdiv(n_g, 32);
    rad_mtl_dispatch(s, "mtl_nax_qkvg_q4_tp_b1", total_tiles, 1, 1, 128, 1, 1, bufs, 9, &p, sizeof(p));
    return 0;
}

int rad_llm_qkv_b1(hipStream_t s, const uint8_t* wq, const uint8_t* wk, const uint8_t* wv, const void* xq, float* q_out, float* k_out, float* v_out, int n_q, int n_kv, int k_dim) {
    bool tp_q = rad_mtl_has_nax() && rad_mtl_is_tp_q4(wq);
    bool tp_k = rad_mtl_has_nax() && rad_mtl_is_tp_q4(wk);
    bool tp_v = rad_mtl_has_nax() && rad_mtl_is_tp_q4(wv);
    if (tp_q != tp_k || tp_q != tp_v) {
        rad_gemm_q4_0_sudot4(s, wq, xq, q_out, n_q, k_dim, 1);
        rad_gemm_q4_0_sudot4(s, wk, xq, k_out, n_kv, k_dim, 1);
        rad_gemm_q4_0_sudot4(s, wv, xq, v_out, n_kv, k_dim, 1);
        return 0;
    }
    const void* bufs[7] = {wq, wk, wv, xq, q_out, k_out, v_out};
    RadLlmQkvB1ParamsExt p{n_q, n_kv, k_dim};
    uint32_t total_tiles = cdiv(n_q, 32) + 2u * cdiv(n_kv, 32);
    const char* kname = tp_q ? "mtl_nax_qkv_q4_tp_b1" : "mtl_rad_llm_qkv_q4_b1";
    rad_mtl_dispatch(s, kname, total_tiles, 1, 1, 128, 1, 1, bufs, 7, &p, sizeof(p));
    return 0;
}

int rad_llm_gu_act_q2_0_b1(hipStream_t s, const uint8_t* w_gate, const uint8_t* w_up, const float* x, float* out, int n_ff, int k_dim, int act_kind) {
    if ((k_dim & 63) == 0) {
        Q2SoaEntry eg = get_or_pack_q2_soa_entry(s, w_gate, n_ff, k_dim);
        Q2SoaEntry eu = get_or_pack_q2_soa_entry(s, w_up, n_ff, k_dim);
        if (eg.wt4 != nullptr && eu.wt4 != nullptr) {
            const void* bufs[4] = {eg.wt4, eu.wt4, x, out};
            RadLlmGuActParamsExt p{n_ff, k_dim, act_kind};
            rad_mtl_dispatch(s, "mtl_gu_act_q2_t4_b1", cdiv(n_ff, 8), 1, 1, 128, 1, 1, bufs, 4, &p, sizeof(p));
            return 0;
        }
        if (eg.wsoa != nullptr && eu.wsoa != nullptr) {
            const void* bufs[4] = {eg.wsoa, eu.wsoa, x, out};
            RadLlmGuActParamsExt p{n_ff, k_dim, act_kind};
            rad_mtl_dispatch(s, "mtl_gu_act_q2_soa_b1", cdiv(n_ff, 8), 1, 1, 128, 1, 1, bufs, 4, &p, sizeof(p));
            return 0;
        }
    }
    const void* bufs[4] = {w_gate, w_up, x, out};
    RadLlmGuActParamsExt p{n_ff, k_dim, act_kind};
    rad_mtl_dispatch(s, "mtl_rad_llm_gu_act_q2_0_b1", cdiv(n_ff, 8), 1, 1, 128, 1, 1, bufs, 4, &p, sizeof(p));
    return 0;
}

int rad_llm_qkv_q2_0_b1(hipStream_t s, const uint8_t* wq, const uint8_t* wk, const uint8_t* wv, const float* x, float* q_out, float* k_out, float* v_out, int n_q, int n_kv, int k_dim) {
    if ((k_dim & 63) == 0) {
        Q2SoaEntry eq = get_or_pack_q2_soa_entry(s, wq, n_q, k_dim);
        Q2SoaEntry ek = get_or_pack_q2_soa_entry(s, wk, n_kv, k_dim);
        Q2SoaEntry ev = wv ? get_or_pack_q2_soa_entry(s, wv, n_kv, k_dim) : eq;
        if (eq.wt4 != nullptr && ek.wt4 != nullptr && ev.wt4 != nullptr) {
            const void* bufs[7] = {eq.wt4, ek.wt4, ev.wt4, x, q_out, k_out, v_out ? (void*)v_out : (void*)k_out};
            RadLlmQkvB1ParamsExt p{n_q, wv ? n_kv : -n_kv, k_dim};
            uint32_t total_tiles = cdiv(n_q, 16) + (wv ? 2u : 1u) * cdiv(n_kv, 16);
            rad_mtl_dispatch(s, "mtl_qkv_q2_t4_b1", total_tiles, 1, 1, 128, 1, 1, bufs, 7, &p, sizeof(p));
            return 0;
        }
        if (eq.wsoa != nullptr && ek.wsoa != nullptr && ev.wsoa != nullptr) {
            const void* bufs[7] = {eq.wsoa, ek.wsoa, ev.wsoa, x, q_out, k_out, v_out ? (void*)v_out : (void*)k_out};
            RadLlmQkvB1ParamsExt p{n_q, wv ? n_kv : -n_kv, k_dim};
            uint32_t total_tiles = cdiv(n_q, 16) + (wv ? 2u : 1u) * cdiv(n_kv, 16);
            rad_mtl_dispatch(s, "mtl_qkv_q2_soa_b1", total_tiles, 1, 1, 128, 1, 1, bufs, 7, &p, sizeof(p));
            return 0;
        }
    }
    const void* bufs[7] = {wq, wk, wv ? wv : wk, x, q_out, k_out, v_out ? v_out : k_out};
    RadLlmQkvB1ParamsExt p{n_q, n_kv, k_dim};
    uint32_t total_tiles = cdiv(n_q, 8) + (wv ? 2u : 1u) * cdiv(n_kv, 8);
    rad_mtl_dispatch(s, "mtl_rad_llm_qkv_q2_0_b1", total_tiles, 1, 1, 128, 1, 1, bufs, 7, &p, sizeof(p));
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
    int eff_len = (swa_window > 0 && seq_len > swa_window) ? swa_window : seq_len;
    if (dh == 128 && eff_len >= 192) {
        int n_splits = (eff_len >= 512) ? 16 : ((eff_len >= 192) ? 8 : 4);
        size_t need = (size_t)n_head * (size_t)n_splits * 132u * 4u;
        void* part = grow_vae_buf(g_gqa_split_part, g_gqa_split_part_cap, need);
        RadLlmGqaSplitParamsExt sp{seq_len, n_head, n_head_kv, dh, swa_window, n_splits, softcap};
        const void* b1[4] = {q, kc, vc, part};
        rad_mtl_dispatch(s, "mtl_rad_llm_gqa_decode_split_p1", (uint32_t)n_head, (uint32_t)n_splits, 1, 128, 1, 1, b1, 4, &sp, sizeof(sp));
        const void* b2[2] = {part, out};
        rad_mtl_dispatch(s, "mtl_rad_llm_gqa_decode_split_p2", (uint32_t)n_head, 1, 1, 32, 1, 1, b2, 2, &sp, sizeof(sp));
        return 0;
    }
    if (dh == 256 && eff_len >= 16) {
        int n_splits = (eff_len >= 512) ? 16 : ((eff_len >= 128) ? 8 : ((eff_len >= 48) ? 4 : 1));
        size_t need = (size_t)n_head * (size_t)n_splits * 260u * 4u;
        void* part = grow_vae_buf(g_gqa_split_part, g_gqa_split_part_cap, need);
        RadLlmGqaSplitParamsExt sp{seq_len, n_head, n_head_kv, dh, swa_window, n_splits, softcap};
        const void* b1[4] = {q, kc, vc, part};
        rad_mtl_dispatch(s, "mtl_rad_llm_gqa_decode_d256_split_p1", (uint32_t)n_head, (uint32_t)n_splits, 1, 128, 1, 1, b1, 4, &sp, sizeof(sp));
        const void* b2[2] = {part, out};
        rad_mtl_dispatch(s, "mtl_rad_llm_gqa_decode_d256_split_p2", (uint32_t)n_head, 1, 1, 32, 1, 1, b2, 2, &sp, sizeof(sp));
        return 0;
    }
    const void* bufs[4] = {q, kc, vc, out};
    RadLlmGqaDecParams p{seq_len, n_head, n_head_kv, dh, max_ctx, swa_window, softcap};
    rad_mtl_dispatch(s, "mtl_rad_llm_gqa_decode", (uint32_t)n_head, 1, 1, 128, 1, 1, bufs, 4, &p, sizeof(p));
    return 0;
}

int rad_llm_gqa_prefill(hipStream_t s, const float* q, const uint16_t* kc, const uint16_t* vc, const int* d_attn_mask, float* out, int pos0, int b, int n_head, int n_head_kv, int dh, int max_ctx, int swa_window, float softcap, int use_mask) {
    const void* bufs[5] = {q, kc, vc, d_attn_mask ? (const void*)d_attn_mask : (const void*)q, out};
    RadLlmGqaPreParams p{pos0, b, n_head, n_head_kv, dh, max_ctx, swa_window, softcap, use_mask};
    if (rad_mtl_has_nax() && dh == 128 && b >= 16) {
        rad_mtl_dispatch(s, "mtl_nax_llm_gqa_prefill", (uint32_t)n_head, cdiv(b, 32), 1, 128, 1, 1, bufs, 5, &p, sizeof(p));
        return 0;
    }
    if (rad_mtl_has_nax() && dh == 256 && b >= 16) {
        rad_mtl_dispatch(s, "mtl_nax_llm_gqa_prefill_d256", (uint32_t)n_head, cdiv(b, 32), 1, 128, 1, 1, bufs, 5, &p, sizeof(p));
        return 0;
    }
    if (!rad_mtl_has_nax() && dh == 128 && b >= 16) {
        rad_mtl_dispatch(s, "mtl_rad_llm_gqa_prefill_simd16", (uint32_t)n_head, cdiv(b, 16), 1, 128, 1, 1, bufs, 5, &p, sizeof(p));
        return 0;
    }
    if (dh == 256 && b >= 16) {
        rad_mtl_dispatch(s, "mtl_rad_llm_gqa_prefill_simd16_d256", (uint32_t)n_head, cdiv(b, 16), 1, 128, 1, 1, bufs, 5, &p, sizeof(p));
        return 0;
    }
    rad_mtl_dispatch(s, "mtl_rad_llm_gqa_prefill", (uint32_t)n_head, cdiv(b, 4), 1, 128, 1, 1, bufs, 5, &p, sizeof(p));
    return 0;
}

struct RadLlmActF16Params { int n; int B; int act_kind; };

int rad_llm_act_mul_q8(hipStream_t s, const float* gate, const float* up, float* out_f32, void* out_q8, int n, int b, int act_kind, int write_q8) {
    int g_f16 = rad_mtl_consume_f16_out(gate);
    int u_f16 = rad_mtl_consume_f16_out(up);
    if ((write_q8 == 1 || write_q8 == 2) && rad_mtl_has_nax() && rad_mtl_prefill_i8_enabled() && b >= 512 && (n & 127) == 0 && n <= 32768 && rad_mtl_has_tp_q4()) {
        void* xi8 = nullptr;
        void* sx = nullptr;
        if (rad_mtl_alloc_xf16_i8_slot(out_q8, n, b, &xi8, &sx)) {
            RadLlmActF16Params fp{n, b, act_kind};
            const void* fbufs[4] = {gate, up, xi8, sx};
            const char* kname = (n <= 4096)
                ? ((g_f16 && u_f16) ? "mtl_rad_llm_act_mul_i8_f16" : "mtl_rad_llm_act_mul_i8")
                : ((g_f16 && u_f16) ? "mtl_rad_llm_act_mul_i8_f16_large" : "mtl_rad_llm_act_mul_i8_large");
            rad_mtl_dispatch(s, kname, (uint32_t)b, 1, 1, 256, 1, 1, fbufs, 4, &fp, sizeof(fp));
            return 0;
        }
    }
    if (write_q8 == 0 && rad_mtl_has_nax() && rad_mtl_prefill_i8_enabled() && b >= 512 && (n & 127) == 0 && n <= 32768 && rad_mtl_has_tp_q4()) {
        void* xi8 = nullptr;
        void* sx = nullptr;
        if (rad_mtl_alloc_pre_i8(out_f32, n, b, &xi8, &sx)) {
            RadLlmActF16Params fp{n, b, act_kind};
            const void* fbufs[4] = {gate, up, xi8, sx};
            const char* kname = (n <= 4096)
                ? ((g_f16 && u_f16) ? "mtl_rad_llm_act_mul_i8_f16" : "mtl_rad_llm_act_mul_i8")
                : ((g_f16 && u_f16) ? "mtl_rad_llm_act_mul_i8_f16_large" : "mtl_rad_llm_act_mul_i8_large");
            rad_mtl_dispatch(s, kname, (uint32_t)b, 1, 1, 256, 1, 1, fbufs, 4, &fp, sizeof(fp));
            return 0;
        }
    }
    if (write_q8 == 2 && rad_mtl_has_nax() && b >= 2 && (n & 31) == 0 && rad_mtl_has_tp_q4()) {
        void* xh = rad_mtl_alloc_xf16_slot(out_q8, (size_t)(b + 64) * (size_t)n * 2u);
        RadLlmActF16Params fp{n, b, act_kind};
        const void* fbufs[3] = {gate, up, xh};
        rad_mtl_dispatch(s, "mtl_rad_llm_act_mul_f16", cdiv(n >> 2, 16), cdiv(b, 16), 1, 16, 16, 1, fbufs, 3, &fp, sizeof(fp));
        return 0;
    }
    if (write_q8 == 0 && (n & 3) == 0) {
        const void* fbufs[3] = {gate, up, out_f32};
        RadLlmActParams p{n, b, act_kind, 0};
        uint64_t tot4 = ((uint64_t)b * (uint64_t)n) >> 2;
        rad_mtl_dispatch(s, "mtl_rad_llm_act_mul_f32", (uint32_t)((tot4 + 255u) / 256u), 1, 1, 256, 1, 1, fbufs, 3, &p, sizeof(p));
        return 0;
    }
    const void* bufs[4] = {gate, up, out_f32, out_q8 ? out_q8 : out_f32};
    RadLlmActParams p{n, b, act_kind, write_q8};
    int nblk = n >> 5;
    rad_mtl_dispatch(s, "mtl_rad_llm_act_mul_q8", cdiv(nblk, 4), (uint32_t)b, 1, 128, 1, 1, bufs, 4, &p, sizeof(p));
    if (write_q8 != 0) {
        rad_mtl_set_xf16_from_f32(s, out_f32, out_q8, n, b);
    }
    return 0;
}

int rad_mtl_try_consume_adaln_i8(const float* x, int k, int b, void** out_xi8, void** out_sx) {
    g_adaln_f32_base = nullptr;
    g_adaln_f32_rows = 0;
    if (g_adaln_base != nullptr && x == g_adaln_base && k == g_adaln_dim && b == g_adaln_rows && g_adaln_xi8 != nullptr && g_adaln_sx != nullptr) {
        *out_xi8 = g_adaln_xi8;
        *out_sx = g_adaln_sx;
        g_adaln_base = nullptr;
        g_adaln_rows = 0;
        return 1;
    }
    g_adaln_base = nullptr;
    g_adaln_rows = 0;
    return 0;
}

static inline int flux_i8_pref(int seq_len) {
    static int env_v = -2;
    if (env_v == -2) {
        const char* e = getenv("RAD_FLUX_I8");
        env_v = (e == nullptr) ? 1 : ((strcmp(e, "0") == 0) ? 0 : 1);
    }
    if (env_v <= 0) return 0;
    return (rad_mtl_has_nax() && seq_len >= 256) ? 1 : 0;
}

static inline int flux_sage2_pref(int seq_len) {
    static int env_v = -2;
    if (env_v == -2) {
        const char* e = getenv("RAD_FLUX_SAGE2");
        env_v = (e == nullptr) ? 1 : ((strcmp(e, "0") == 0) ? 0 : 1);
    }
    if (env_v <= 0) return 0;
    return (rad_mtl_has_nax() && seq_len >= 256) ? 1 : 0;
}

int rad_flux_adaln_mod(hipStream_t s, const float* x, const float* mod_vec, float* y, int dim, int seq_len, float eps, int mode) {
    bool is_cont = (g_adaln_base != nullptr && y == g_adaln_base + (size_t)g_adaln_rows * (size_t)dim && dim == g_adaln_dim && g_adaln_rows >= 128);
    bool is_f32_cont = (!is_cont && g_adaln_f32_base != nullptr && y == g_adaln_f32_base + (size_t)g_adaln_f32_rows * (size_t)dim && dim == g_adaln_f32_dim && g_adaln_f32_rows > 0);
    int eff_seq = is_cont ? (g_adaln_rows + seq_len) : (is_f32_cont ? (g_adaln_f32_rows + seq_len) : seq_len);
    int use_i8 = (mode == 1) ? 0 : flux_i8_pref(eff_seq);
    rad_mtl_set_flux_i8(use_i8);
    if ((mode == 0 || mode == 2 || mode == 3) && rad_mtl_has_nax() && use_i8 && !rad_mtl_flux_f16_out_disabled() && rad_mtl_has_tp_q4() && (dim & 63) == 0 && (seq_len >= 128 || is_cont)) {
        int row_off = 0;
        const float* promote_src = nullptr;
        int promote_rows = 0;
        if (is_cont) {
            row_off = g_adaln_rows;
            g_adaln_rows += seq_len;
        } else if (is_f32_cont) {
            promote_src = g_adaln_f32_base;
            promote_rows = g_adaln_f32_rows;
            g_adaln_base = g_adaln_f32_base;
            g_adaln_dim = dim;
            row_off = promote_rows;
            g_adaln_rows = promote_rows + seq_len;
        } else {
            g_adaln_base = y;
            g_adaln_dim = dim;
            row_off = 0;
            g_adaln_rows = seq_len;
        }
        g_adaln_f32_base = nullptr;
        g_adaln_f32_rows = 0;
        size_t need_rows = (size_t)((row_off + seq_len + 127) & ~127);
        size_t need_i8 = need_rows * (size_t)dim;
        size_t need_sx = need_rows * 4u;
        if (need_i8 > g_adaln_xi8_cap || need_sx > g_adaln_sx_cap) {
            size_t alloc_rows = (size_t)(((row_off + seq_len + 4096) + 127) & ~127);
            if (alloc_rows < 8192u) alloc_rows = 8192u;
            void* new_i8 = nullptr;
            void* new_sx = nullptr;
            hipMalloc(&new_i8, alloc_rows * (size_t)dim);
            hipMalloc(&new_sx, alloc_rows * 4u);
            if (is_cont && row_off > 0 && g_adaln_xi8 != nullptr && g_adaln_sx != nullptr) {
                hipStreamSynchronize(s);
                memcpy(new_i8, g_adaln_xi8, (size_t)row_off * (size_t)dim);
                memcpy(new_sx, g_adaln_sx, (size_t)row_off * 4u);
            }
            if (g_adaln_xi8) hipFree(g_adaln_xi8);
            if (g_adaln_sx) hipFree(g_adaln_sx);
            g_adaln_xi8 = new_i8;
            g_adaln_xi8_cap = alloc_rows * (size_t)dim;
            g_adaln_sx = new_sx;
            g_adaln_sx_cap = alloc_rows * 4u;
        }
        if (promote_src != nullptr && promote_rows > 0) {
            GemmParamsExt qp{0, dim, promote_rows, 1.0f};
            const void* qbufs[3] = {promote_src, g_adaln_xi8, g_adaln_sx};
            rad_mtl_dispatch(s, "mtl_nax_f32_to_i8_row", (uint32_t)promote_rows, 1, 1, 256, 1, 1, qbufs, 3, &qp, sizeof(qp));
        }
        const void* ibufs[4] = {x, mod_vec, g_adaln_xi8, g_adaln_sx};
        RadFluxModI8Params ip{dim, seq_len, row_off, mode == 3 ? 0.0f : (mode == 2 ? -eps : eps)};
        rad_mtl_dispatch(s, "mtl_rad_flux_adaln_mod_to_i8", (uint32_t)seq_len, 1, 1, 256, 1, 1, ibufs, 4, &ip, sizeof(ip));
        return 0;
    }
    g_adaln_base = nullptr;
    g_adaln_rows = 0;
    if (mode == 0 || mode == 3) {
        if (is_f32_cont) { g_adaln_f32_rows += seq_len; } else { g_adaln_f32_base = y; g_adaln_f32_dim = dim; g_adaln_f32_rows = seq_len; }
    } else {
        g_adaln_f32_base = nullptr;
        g_adaln_f32_rows = 0;
    }
    const void* bufs[3] = {x, mod_vec, y};
    RadFluxModParams p{dim, seq_len, eps, mode};
    rad_mtl_dispatch(s, "mtl_rad_flux_adaln_mod", (uint32_t)seq_len, 1, 1, 256, 1, 1, bufs, 3, &p, sizeof(p));
    return 0;
}

int rad_flux_gated_res_add(hipStream_t s, float* x, const float* a, const float* b_in, const float* gate, int dim, int seq_len) {
    int use_tanh = (dim < 0) ? 1 : 0;
    int d = use_tanh ? -dim : dim;
    const void* bufs[4] = {x, a, b_in != nullptr ? b_in : a, gate};
    RadFluxGateParams p{d, seq_len, b_in != nullptr ? 1 : 0, use_tanh};
    rad_mtl_dispatch(s, "mtl_rad_flux_gated_res_add", cdiv(d >> 2, 256), (uint32_t)seq_len, 1, 256, 1, 1, bufs, 4, &p, sizeof(p));
    return 0;
}

extern "C" int rad_nax_flux_qkv_packed_qk_norm_rope(hipStream_t s, const float* qkv, const float* norm_q, const float* norm_k, const float* cos_tbl, const float* sin_tbl, int seq_len, int n_head, int dh, float eps);
extern "C" int rad_nax_flux_qkv_packed_bidir_attn(hipStream_t s, const float* qkv, float* out, int seq_len, int n_head, int dh);
int rad_flux_qk_norm_rope(hipStream_t s, float* q, float* k, const float* norm_q, const float* norm_k, const float* cos_tbl, const float* sin_tbl, int seq_len, int n_head, int dh, float eps) {
    if (norm_q == nullptr) {
        g_flux_sage2_qk_tag = nullptr;
        const void* bufs[6] = {q, k != nullptr ? k : q, q, k != nullptr ? k : q, cos_tbl, sin_tbl};
        RadFluxRopeParams p{seq_len, n_head, dh, eps};
        rad_mtl_dispatch(s, "mtl_rad_flux_qk_norm_rope", (uint32_t)n_head, (uint32_t)seq_len, 1, 32, 1, 1, bufs, 6, &p, sizeof(p));
        return 0;
    }
    if (k == nullptr && rad_mtl_has_nax() && (dh == 128 || dh == 64)) return rad_nax_flux_qkv_packed_qk_norm_rope(s, q, norm_q, norm_k, cos_tbl, sin_tbl, seq_len, n_head, dh, eps);
    int use_sage2 = flux_sage2_pref(seq_len);
    bool force_inplace = (eps < 0.0f);
    if (force_inplace) eps = -eps;
    if (!force_inplace && rad_mtl_has_nax() && (dh == 128 || dh == 64) && use_sage2) {
        int seq_pad = (seq_len + 127) & ~127;
        size_t i8_bytes = (((size_t)n_head * (size_t)seq_pad * 128u) + 255u) & ~255u;
        size_t sc_bytes = (((size_t)n_head * (size_t)seq_pad * 4u) + 255u) & ~255u;
        size_t sv_bytes = (((size_t)n_head * 128u * 4u) + 255u) & ~255u;
        uint8_t* base = reinterpret_cast<uint8_t*>(grow_vae_buf(g_flux_qkv_h16, g_flux_qkv_h16_cap, i8_bytes * 3u + sc_bytes * 2u + sv_bytes * 2u));
        void* qi8 = base;
        void* ki8 = base + i8_bytes;
        void* sq = base + i8_bytes * 3u;
        void* sk = base + i8_bytes * 3u + sc_bytes;
        const void* bufs[10] = {q, k, norm_q, norm_k, cos_tbl, sin_tbl, qi8, ki8, sq, sk};
        RadFluxRopeSage2Params rp{seq_len, seq_pad, n_head, dh, eps};
        rad_mtl_dispatch(s, "mtl_rad_flux_qk_norm_rope_to_sage2", (uint32_t)n_head, (uint32_t)seq_pad, 1, 32, 1, 1, bufs, 10, &rp, sizeof(rp));
        g_flux_sage2_qk_tag = q;
        g_flux_sage2_seq = seq_len;
        g_flux_sage2_heads = n_head;
        return 0;
    }
    g_flux_sage2_qk_tag = nullptr;
    const void* bufs[6] = {q, k, norm_q, norm_k, cos_tbl, sin_tbl};
    RadFluxRopeParams p{seq_len, n_head, dh, eps};
    rad_mtl_dispatch(s, "mtl_rad_flux_qk_norm_rope", (uint32_t)n_head, (uint32_t)seq_len, 1, 32, 1, 1, bufs, 6, &p, sizeof(p));
    return 0;
}

int rad_flux_bidir_attn(hipStream_t s, const float* q, const float* k, const float* v, float* out, int seq_len, int n_head, int dh) {
    int use_i8_flux = flux_i8_pref(seq_len);
    rad_mtl_set_flux_i8(use_i8_flux);
    int use_sage2 = flux_sage2_pref(seq_len);
    if (k == nullptr && v == nullptr && rad_mtl_has_nax() && (dh == 128 || dh == 64)) return rad_nax_flux_qkv_packed_bidir_attn(s, q, out, seq_len, n_head, dh);
    if (rad_mtl_has_nax() && (dh == 128 || dh == 64)) {
        if (!use_sage2 && (dh == 128 || dh == 64)) {
            g_flux_sage2_qk_tag = nullptr;
            struct { int seq_len; int n_head; int dh; } ap{seq_len, n_head, dh};
            const void* abufs[4] = {q, k, v, out};
            rad_mtl_dispatch(s, dh == 64 ? "mtl_nax_flux_bidir_attn_d64" : "mtl_nax_flux_bidir_attn", (uint32_t)n_head, cdiv(seq_len, 32), 1, 128, 1, 1, abufs, 4, &ap, sizeof(ap));
            return 0;
        }
        int seq_pad = (seq_len + 127) & ~127;
        size_t i8_bytes = (((size_t)n_head * (size_t)seq_pad * 128u) + 255u) & ~255u;
        size_t sc_bytes = (((size_t)n_head * (size_t)seq_pad * 4u) + 255u) & ~255u;
        RadFluxQkvH16Params hp{seq_len, seq_pad, n_head, dh};
        if (use_sage2) {
            bool qk_ready = ((dh == 128 || dh == 64) && g_flux_sage2_qk_tag == q && g_flux_sage2_seq == seq_len && g_flux_sage2_heads == n_head);
            g_flux_sage2_qk_tag = nullptr;
            size_t sv_bytes = (((size_t)n_head * 128u * 4u) + 255u) & ~255u;
            uint8_t* base = reinterpret_cast<uint8_t*>(grow_vae_buf(g_flux_qkv_h16, g_flux_qkv_h16_cap, i8_bytes * 3u + sc_bytes * 2u + sv_bytes * 2u));
            void* qi8 = base;
            void* ki8 = base + i8_bytes;
            void* vi8 = base + i8_bytes * 2u;
            void* sq = base + i8_bytes * 3u;
            void* sk = base + i8_bytes * 3u + sc_bytes;
            void* sv = base + i8_bytes * 3u + sc_bytes * 2u;
            void* inv_sv = base + i8_bytes * 3u + sc_bytes * 2u + sv_bytes;
            if (dh == 128 && seq_len >= 1024) {
                int chunks = 8;
                void* part = grow_vae_buf(g_flux_vcol_part, g_flux_vcol_part_cap, (size_t)n_head * (size_t)chunks * 128u * 4u);
                RadFluxVColChunkParams vcp{seq_len, n_head, chunks};
                const void* p1bufs[2] = {v, part};
                rad_mtl_dispatch(s, "mtl_rad_flux_v_col_scale_p1", (uint32_t)n_head, (uint32_t)chunks, 1, 256, 1, 1, p1bufs, 2, &vcp, sizeof(vcp));
                const void* p2bufs[3] = {part, sv, inv_sv};
                rad_mtl_dispatch(s, "mtl_rad_flux_v_col_scale_p2", (uint32_t)n_head, 1, 1, 32, 1, 1, p2bufs, 3, &vcp, sizeof(vcp));
            } else {
                const void* vbufs[3] = {v, sv, inv_sv};
                rad_mtl_dispatch(s, "mtl_rad_flux_v_col_scale", (uint32_t)n_head, 2, 1, 256, 1, 1, vbufs, 3, &hp, sizeof(hp));
            }
            if (qk_ready) {
                const void* cbufs[3] = {v, vi8, inv_sv};
                rad_mtl_dispatch(s, "mtl_rad_flux_v_to_sage2", (uint32_t)seq_pad, (uint32_t)n_head, 1, 32, 1, 1, cbufs, 3, &hp, sizeof(hp));
            } else {
                const void* cbufs[9] = {q, k, v, qi8, ki8, vi8, sq, sk, inv_sv};
                rad_mtl_dispatch(s, "mtl_rad_flux_qkv_to_sage2", (uint32_t)seq_pad, (uint32_t)n_head, 3, 32, 1, 1, cbufs, 9, &hp, sizeof(hp));
            }
            const void* abufs[7] = {qi8, ki8, vi8, sq, sk, sv, out};
            rad_mtl_dispatch(s, "mtl_nax_flux_bidir_attn_sage2", (uint32_t)n_head, cdiv(seq_len, 32), 1, 128, 1, 1, abufs, 7, &hp, sizeof(hp));
            return 0;
        }
        g_flux_sage2_qk_tag = nullptr;
        size_t vh_bytes = (((size_t)n_head * (size_t)seq_pad * 128u * 2u) + 255u) & ~255u;
        uint8_t* base = reinterpret_cast<uint8_t*>(grow_vae_buf(g_flux_qkv_h16, g_flux_qkv_h16_cap, i8_bytes * 2u + vh_bytes + sc_bytes * 2u));
        void* qi8 = base;
        void* ki8 = base + i8_bytes;
        void* vh = base + i8_bytes * 2u;
        void* sq = base + i8_bytes * 2u + vh_bytes;
        void* sk = base + i8_bytes * 2u + vh_bytes + sc_bytes;
        const void* cbufs[8] = {q, k, v, qi8, ki8, vh, sq, sk};
        rad_mtl_dispatch(s, "mtl_rad_flux_qkv_to_sage", (uint32_t)seq_pad, (uint32_t)n_head, 3, 32, 1, 1, cbufs, 8, &hp, sizeof(hp));
        const void* abufs[6] = {qi8, ki8, vh, sq, sk, out};
        rad_mtl_dispatch(s, "mtl_nax_flux_bidir_attn_sage", (uint32_t)n_head, cdiv(seq_len, 32), 1, 128, 1, 1, abufs, 6, &hp, sizeof(hp));
        return 0;
    }
    if (!rad_mtl_has_nax() && dh == 128 && seq_len >= 64) {
        int seq_pad = (seq_len + 31) & ~31;
        size_t one_bytes = (((size_t)n_head * (size_t)seq_pad * 128u * 2u) + 255u) & ~255u;
        uint8_t* base = reinterpret_cast<uint8_t*>(grow_vae_buf(g_flux_qkv_h16, g_flux_qkv_h16_cap, one_bytes * 3u));
        void* qh = base;
        void* kh = base + one_bytes;
        void* vh = base + one_bytes * 2u;
        RadFluxQkvH16Params tp{seq_len, seq_pad, n_head, 128};
        const void* tbufs[6] = {q, k, v, qh, kh, vh};
        rad_mtl_dispatch(s, "mtl_rad_flux_qkv_to_h16", cdiv(32, 16), cdiv(seq_pad, 16), (uint32_t)(n_head * 3), 16, 16, 1, tbufs, 6, &tp, sizeof(tp));
        struct RadFluxAttnH16Params { int q_len; int kv_len; int q_pad; int kv_pad; int n_head; int dh; int is_causal; };
        RadFluxAttnH16Params ap{seq_len, seq_len, seq_pad, seq_pad, n_head, 128, 0};
        const void* abufs[4] = {qh, kh, vh, out};
        rad_mtl_dispatch(s, "mtl_rad_flux_bidir_attn_h16_32x32", (uint32_t)n_head, cdiv(seq_len, 64), 1, 256, 1, 1, abufs, 4, &ap, sizeof(ap));
        return 0;
    }
    if (rad_mtl_has_nax() && dh == 256) {
        g_flux_sage2_qk_tag = nullptr;
        struct { int seq_len; int n_head; int dh; } ap{seq_len, n_head, dh};
        const void* abufs[4] = {q, k, v, out};
        rad_mtl_dispatch(s, "mtl_nax_flux_bidir_attn_d256", (uint32_t)n_head, cdiv(seq_len, 32), 1, 128, 1, 1, abufs, 4, &ap, sizeof(ap));
        return 0;
    }
    if (dh > 128) {
        g_flux_sage2_qk_tag = nullptr;
        const void* bufs[4] = {q, k, v, out};
        RadFluxAttnParams p{seq_len, seq_len, n_head, dh, 0};
        rad_mtl_dispatch(s, "mtl_rad_flux_bidir_attn_scalar", (uint32_t)n_head, (uint32_t)seq_len, 1, 128, 1, 1, bufs, 4, &p, sizeof(p));
        return 0;
    }
    const void* bufs[4] = {q, k, v, out};
    RadFluxAttnParams p{seq_len, seq_len, n_head, dh, 0};
    rad_mtl_dispatch(s, "mtl_rad_flux_bidir_attn", (uint32_t)n_head, cdiv(seq_len, 16), 1, 128, 1, 1, bufs, 4, &p, sizeof(p));
    return 0;
}

extern "C" int rad_nax_flux_cross_attn_sage2_dispatch(hipStream_t s, const float* q, const float* k, const float* v, float* out, int q_len, int kv_len, int n_head, int dh, int is_causal);

int rad_flux_cross_attn(hipStream_t s, const float* q, const float* k, const float* v, float* out, int q_len, int kv_len, int n_head, int dh, int is_causal) {
    int use_i8_flux = flux_i8_pref(q_len > kv_len ? q_len : kv_len);
    rad_mtl_set_flux_i8(use_i8_flux);
    g_flux_sage2_qk_tag = nullptr;
    return rad_nax_flux_cross_attn_sage2_dispatch(s, q, k, v, out, q_len, kv_len, n_head, dh, is_causal);
}

int rad_flux_vec_op(hipStream_t s, const float* a, const float* b, float* y, int n, int op) {
    const void* bufs[3] = {a, b != nullptr ? b : a, y};
    RadFluxVecOpParams p{n, op};
    rad_mtl_dispatch(s, "mtl_rad_flux_vec_op", cdiv(n, 256), 1, 1, 256, 1, 1, bufs, 3, &p, sizeof(p));
    return 0;
}

int rad_vae_rmsnorm_silu(hipStream_t s, const float* x, const float* gamma, float* y, int c, int h, int w_sp, int do_silu) {
    int hw = h * w_sp;
    int n_thr = ((hw & 3) == 0) ? (hw >> 2) : hw;
    const void* bufs[3] = {x, gamma, y};
    RadVaeRmsParams p{c, hw, do_silu};
    rad_mtl_dispatch(s, "mtl_rad_vae_rmsnorm_silu", cdiv(n_thr, 256), 1, 1, 256, 1, 1, bufs, 3, &p, sizeof(p));
    return 0;
}

int rad_vae_dup_up2x_add(hipStream_t s, const float* x, float* y, int c_in, int c_out, int h, int w_sp, int factor_t) {
    const void* bufs[2] = {x, y};
    RadVaeDupUpParams p{c_in, c_out, h, w_sp, factor_t};
    rad_mtl_dispatch(s, "mtl_rad_vae_dup_up2x_add", cdiv(w_sp * 2, 16), cdiv(h * 2, 16), (uint32_t)c_out, 16, 16, 1, bufs, 2, &p, sizeof(p));
    return 0;
}

int rad_flux_swiglu_split(hipStream_t s, const float* x, float* out_f32, void* out_q8, int inner_dim, int seq_len, int write_q8) {
    int is_f16_in = rad_mtl_consume_flux_f16_tag(x);
    int no_f16 = rad_mtl_flux_f16_out_disabled();
    if (!no_f16 && write_q8 != 0 && rad_mtl_has_nax() && rad_mtl_get_flux_i8() > 0 && seq_len >= 128 && (inner_dim & 63) == 0 && rad_mtl_has_tp_q4()) {
        void* xi8 = nullptr;
        void* sx = nullptr;
        if (rad_mtl_alloc_xf16_i8_slot(out_q8, inner_dim, seq_len, &xi8, &sx)) {
            GemmParamsExt gp{0, inner_dim, seq_len, 1.0f};
            const void* ibufs[3] = {x, xi8, sx};
            rad_mtl_dispatch(s, is_f16_in ? "mtl_rad_flux_swiglu_f16_to_i8" : "mtl_rad_flux_swiglu_to_i8", (uint32_t)seq_len, 1, 1, 256, 1, 1, ibufs, 3, &gp, sizeof(gp));
            return 0;
        }
    }
    if (!no_f16 && write_q8 != 0 && rad_mtl_has_nax() && seq_len >= 2 && (inner_dim & 31) == 0 && rad_mtl_has_tp_q4()) {
        void* xh = rad_mtl_alloc_xf16_slot(out_q8, (size_t)(seq_len + 64) * (size_t)inner_dim * 2u);
        RadFluxSwiParams p{inner_dim, seq_len, write_q8};
        const void* fbufs[2] = {x, xh};
        rad_mtl_dispatch(s, "mtl_rad_flux_swiglu_f16", cdiv(inner_dim >> 2, 16), cdiv(seq_len, 16), 1, 16, 16, 1, fbufs, 2, &p, sizeof(p));
        return 0;
    }
    if (!no_f16 && write_q8 != 0 && !rad_mtl_has_nax() && seq_len >= 64 && (inner_dim & 31) == 0) {
        rad_mtl_invalidate_xf16(out_q8);
        void* xh = grow_vae_buf(g_nonnax_xh_buf, g_nonnax_xh_cap, (size_t)seq_len * (size_t)inner_dim * 2u);
        if (xh) {
            RadFluxSwiParams p{inner_dim, seq_len, write_q8};
            const void* fbufs[2] = {x, xh};
            rad_mtl_dispatch(s, "mtl_rad_flux_swiglu_f16", cdiv(inner_dim >> 2, 16), cdiv(seq_len, 16), 1, 16, 16, 1, fbufs, 2, &p, sizeof(p));
            g_nonnax_xh_tag = out_q8; g_nonnax_xh_k = inner_dim; g_nonnax_xh_b = seq_len; g_nonnax_xh_gen = rad_mtl_get_gen();
            return 0;
        }
    }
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
    int hw = h * w_sp;
    if ((hw & 3) == 0 && groups > 0 && (c % groups) == 0 && hw >= 256) {
        int chunks = 16;
        void* partial = grow_vae_buf(g_vae_gn_partial, g_vae_gn_partial_cap, (size_t)groups * (size_t)chunks * 8u);
        void* stats = grow_vae_buf(g_vae_gn_stats, g_vae_gn_stats_cap, (size_t)groups * 8u);
        RadVaeGnStatsParams sp{c, hw, groups, chunks};
        const void* b1[2] = {x, partial};
        rad_mtl_dispatch(s, "mtl_rad_vae_gn_stats_p1", (uint32_t)chunks, (uint32_t)groups, 1, 256, 1, 1, b1, 2, &sp, sizeof(sp));
        const void* b2[2] = {partial, stats};
        rad_mtl_dispatch(s, "mtl_rad_vae_gn_stats_reduce", (uint32_t)groups, 1, 1, 32, 1, 1, b2, 2, &sp, sizeof(sp));
        RadVaeGnApplyParams ap{c, hw, groups, eps, do_silu};
        if (rad_mtl_has_nax() && c <= 512) {
            void* amax_hw = grow_vae_buf(g_vae_amax_buf, g_vae_amax_cap, (size_t)hw * 4u);
            const void* b3[6] = {x, w, b, stats, y, amax_hw};
            rad_mtl_dispatch(s, "mtl_rad_vae_gn_apply_amax", cdiv(hw >> 2, 256), 1, 1, 256, 1, 1, b3, 6, &ap, sizeof(ap));
            g_vae_amax_tag = y;
            g_vae_amax_c = c;
            g_vae_amax_hw = hw;
            return 0;
        }
        g_vae_amax_tag = nullptr;
        const void* b3[5] = {x, w, b, stats, y};
        rad_mtl_dispatch(s, "mtl_rad_vae_gn_apply_p2", cdiv(hw >> 2, 16), cdiv(c, 16), 1, 16, 16, 1, b3, 5, &ap, sizeof(ap));
        return 0;
    }
    g_vae_amax_tag = nullptr;
    const void* bufs[4] = {x, w, b, y};
    RadVaeGnParams p{c, h, w_sp, groups, eps, do_silu};
    rad_mtl_dispatch(s, "mtl_rad_vae_groupnorm_silu", (uint32_t)groups, 1, 1, 256, 1, 1, bufs, 4, &p, sizeof(p));
    return 0;
}

static int rad_vae_conv2d_impl(hipStream_t s, const float* x, const float* weight, const float* bias, float* y, int cin, int cout, int hin, int win, int hout, int wout, int kh, int kw, int stride, int pad, int force_i8) {
    static int use_ane_vae = ((getenv("RAD_ANE_VAE") != nullptr && strcmp(getenv("RAD_ANE_VAE"), "1") == 0) || (getenv("RAD_VAE_ANE") != nullptr && strcmp(getenv("RAD_VAE_ANE"), "1") == 0)) ? 1 : 0;
    if (use_ane_vae && rad_ane_conv2d_f32(s, x, weight, bias, y, cin, cout, hin, win, hout, wout, kh, kw, stride, pad)) {
        return 0;
    }
    static int vae_use_i8 = (getenv("RAD_VAE_I8") != nullptr && strcmp(getenv("RAD_VAE_I8"), "1") == 0) ? 1 : 0;
    if (rad_mtl_has_nax() && (vae_use_i8 || force_i8) && cout >= 64 && (cout & 31) == 0 && (hout * wout) >= 128) {
        int k_raw = cin * kh * kw;
        int k_pad = (k_raw + 63) & ~63;
        VaeWI8Entry we = get_cached_vae_wi8(weight, cout, k_raw, k_pad);
        int in_hw = hin * win;
        void* amax_hw = grow_vae_buf(g_vae_amax_buf, g_vae_amax_cap, (size_t)in_hw * 4u);
        bool amax_hit = (g_vae_amax_tag == x && g_vae_amax_c == cin && g_vae_amax_hw == in_hw);
        if (!amax_hit) {
            RadVaePixAmaxParams ap{cin, hin, win};
            const void* abufs[2] = {x, amax_hw};
            int amax_n = ((in_hw & 3) == 0) ? (in_hw >> 2) : in_hw;
            rad_mtl_dispatch(s, "mtl_rad_vae_pix_amax", cdiv(amax_n, 256), 1, 1, 256, 1, 1, abufs, 2, &ap, sizeof(ap));
        }
        if (g_vae_amax_tag == y) g_vae_amax_tag = nullptr;
        int max_rows = 65536 / (wout > 0 ? wout : 1);
        if (max_rows < 1) max_rows = 1;
        if (max_rows > hout) max_rows = hout;
        size_t max_pix = (size_t)((max_rows * wout + 127) & ~127);
        void* xi8 = grow_vae_buf(g_vae_im2col_buf, g_vae_im2col_cap, max_pix * (size_t)k_pad);
        void* sx = grow_vae_buf(g_vae_sx_buf, g_vae_sx_cap, max_pix * 4u);
        void* inv_sx = grow_vae_buf(g_vae_invsx_buf, g_vae_invsx_cap, max_pix * 4u);
        for (int y0 = 0; y0 < hout; y0 += max_rows) {
            int sh = hout - y0;
            if (sh > max_rows) sh = max_rows;
            int spix = sh * wout;
            RadVaeIm2ColParams ip{cin, hin, win, hout, wout, kh, kw, stride, pad, y0, sh, k_raw, k_pad};
            const void* sbufs[3] = {amax_hw, sx, inv_sx};
            rad_mtl_dispatch(s, "mtl_rad_vae_strip_sx", cdiv(spix, 256), 1, 1, 256, 1, 1, sbufs, 3, &ip, sizeof(ip));
            const void* ibufs[3] = {x, inv_sx, xi8};
            if (kh == 3 && kw == 3 && stride == 1 && pad == 1) {
                rad_mtl_dispatch(s, "mtl_rad_vae_im2col_i8_3x3", cdiv(wout, 16), cdiv(sh, 4), cdiv(cin, 8), 16, 8, 1, ibufs, 3, &ip, sizeof(ip));
            } else {
                rad_mtl_dispatch(s, "mtl_rad_vae_im2col_i8", cdiv(spix, 16), cdiv(k_pad, 16), 1, 16, 16, 1, ibufs, 3, &ip, sizeof(ip));
            }
            const void* gbufs[6] = {we.wi8, xi8, we.sw, sx, bias ? bias : sx, y};
            RadVaeGemmChwParams gp{cout, k_pad, spix, hout, wout, y0, bias != nullptr ? 1 : 0};
            if (cout >= 128 && (cout & 127) == 0 && spix >= 256) {
                uint32_t gx = cdiv(cout, 128);
                uint32_t gy = cdiv(spix, 128);
                uint32_t tot_tiles = gx * gy;
                const char* gk = ((k_pad & 127) == 0 && k_pad >= 1024) ? "mtl_nax_gemm_i8_128x128_8sg_k128_vae_chw_coal" : "mtl_nax_gemm_i8_128x128_8sg_vae_chw_coal";
                rad_mtl_dispatch(s, gk, 16, cdiv((int)tot_tiles, 16), 1, 256, 1, 1, gbufs, 6, &gp, sizeof(gp));
            } else {
                uint32_t gx = cdiv(cout, 64);
                uint32_t gy = cdiv(spix, 128);
                uint32_t tot_tiles = gx * gy;
                rad_mtl_dispatch(s, "mtl_nax_gemm_i8_128x64_vae_chw", 16, cdiv((int)tot_tiles, 16), 1, 128, 1, 1, gbufs, 6, &gp, sizeof(gp));
            }
        }
        return 0;
    }
    if (rad_mtl_has_nax() && cout >= 1 && (hout * wout) >= 32) {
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
            rad_mtl_dispatch(s, "mtl_rad_vae_im2col_f16_coal", cdiv(spix, 16), cdiv(k_pad, 16), 1, 16, 16, 1, ibufs, 2, &ip, sizeof(ip));
            const void* gbufs[3] = {wh, xh, y_hwc};
            GemmParamsExt gp{cout, k_pad, spix, 1.0f};
            if (cout <= 32) {
                rad_mtl_dispatch(s, "mtl_nax_gemm_f16_pf32", cdiv(cout, 32), cdiv(spix, 32), 1, 64, 1, 1, gbufs, 3, &gp, sizeof(gp));
            } else {
                rad_mtl_dispatch(s, "mtl_nax_gemm_f16_pf64", cdiv(cout, 64), cdiv(spix, 64), 1, 128, 1, 1, gbufs, 3, &gp, sizeof(gp));
            }
            const void* obufs[3] = {y_hwc, bias ? bias : y_hwc, y};
            RadVaeHwcChwParams op{cout, hout, wout, y0, sh, bias != nullptr ? 1 : 0};
            rad_mtl_dispatch(s, "mtl_rad_vae_hwc_to_chw_bias_coal", cdiv(cout, 16), cdiv(spix, 16), 1, 16, 16, 1, obufs, 3, &op, sizeof(op));
        }
        return 0;
    }
    if (!rad_mtl_has_nax() && cout >= 1 && (hout * wout) >= 32) {
        int k_raw = cin * kh * kw;
        int k_pad = (k_raw + 31) & ~31;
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
            if (kh == 3 && kw == 3 && stride == 1 && pad == 1) {
                rad_mtl_dispatch(s, "mtl_rad_vae_im2col_3x3_f16", cdiv(wout, 16), (uint32_t)sh, cdiv(cin, 16), 16, 16, 1, ibufs, 2, &ip, sizeof(ip));
            } else {
                rad_mtl_dispatch(s, "mtl_rad_vae_im2col_f16", cdiv(spix, 16), cdiv(k_pad, 16), 1, 16, 16, 1, ibufs, 2, &ip, sizeof(ip));
            }
            const void* gbufs[3] = {wh, xh, y_hwc};
            GemmParamsExt gp{cout, k_pad, spix, 1.0f};
            if (!(spix >= 64 && rad_mtl_mps_f16_gemm(s, wh, xh, reinterpret_cast<float*>(y_hwc), cout, k_pad, spix))) {
                if (spix >= 64) {
                    rad_mtl_dispatch(s, "mtl_gemm_f16_simd64x64", cdiv(cout, 64), cdiv(spix, 64), 1, 128, 1, 1, gbufs, 3, &gp, sizeof(gp));
                } else {
                    rad_mtl_dispatch(s, "mtl_gemm_f16_simd32x64", cdiv(cout, 64), cdiv(spix, 32), 1, 128, 1, 1, gbufs, 3, &gp, sizeof(gp));
                }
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

int rad_vae_conv2d(hipStream_t s, const float* x, const float* weight, const float* bias, float* y, int cin, int cout, int hin, int win, int hout, int wout, int kh, int kw, int stride, int pad) {
    return rad_vae_conv2d_impl(s, x, weight, bias, y, cin, cout, hin, win, hout, wout, kh, kw, stride, pad, 0);
}

int rad_vae_upsample2x(hipStream_t s, const float* x, float* y, int c, int h, int w) {
    if (g_vae_amax_tag == y) g_vae_amax_tag = nullptr;
    const void* bufs[2] = {x, y};
    RadVaeUpParams p{c, h, w};
    rad_mtl_dispatch(s, "mtl_rad_vae_upsample2x", cdiv(w * 2, 16), cdiv(h * 2, 16), (uint32_t)c, 16, 16, 1, bufs, 2, &p, sizeof(p));
    return 0;
}

int rad_vae_mid_attn(hipStream_t s, const float* q, const float* k, const float* v, float* out, int c, int hw) {
    g_flux_sage2_qk_tag = nullptr;
    if (g_vae_amax_tag == out) g_vae_amax_tag = nullptr;
    if (rad_mtl_has_nax() && (c & 127) == 0 && hw >= 32) {
        int hw_pad = (hw + 127) & ~127;
        size_t one_bytes = (size_t)hw_pad * (size_t)c * 2u;
        uint8_t* base = reinterpret_cast<uint8_t*>(grow_vae_buf(g_flux_qkv_h16, g_flux_qkv_h16_cap, one_bytes * 3u));
        void* qh = base;
        void* kh = base + one_bytes;
        void* vh = base + one_bytes * 2u;
        RadVaeChwHwcF16Params tp{c, hw, hw_pad};
        const void* tbufs[6] = {q, k, v, qh, kh, vh};
        rad_mtl_dispatch(s, "mtl_rad_vae_chw_to_hwc_f16", cdiv(hw_pad, 16), cdiv(c, 16), 3, 16, 16, 1, tbufs, 6, &tp, sizeof(tp));
        const void* abufs[4] = {qh, kh, vh, out};
        if (c == 512) {
            rad_mtl_dispatch(s, "mtl_nax_vae_mid_attn_f16_512", 1, cdiv(hw, 32), 1, 128, 1, 1, abufs, 4, &tp, sizeof(tp));
        } else {
            rad_mtl_dispatch(s, "mtl_nax_vae_mid_attn_f16", cdiv(c, 128), cdiv(hw, 32), 1, 128, 1, 1, abufs, 4, &tp, sizeof(tp));
        }
        return 0;
    }
    static int no_mps_mid = (getenv("RAD_NO_MPS_GEMM") != nullptr && strcmp(getenv("RAD_NO_MPS_GEMM"), "1") == 0) ? 1 : 0;
    if (!no_mps_mid && !rad_mtl_has_nax() && (c & 63) == 0 && hw >= 256 && (hw & 7) == 0) {
        size_t one_bytes = (size_t)hw * (size_t)c * 2u;
        int chunk = (hw >= 4096) ? 1024 : hw;
        size_t scores_bytes = (size_t)chunk * (size_t)hw * 4u;
        size_t probs_bytes = (size_t)chunk * (size_t)hw * 2u;
        size_t out_chunk_bytes = (size_t)chunk * (size_t)c * 4u;
        uint8_t* base = reinterpret_cast<uint8_t*>(grow_vae_buf(g_flux_qkv_h16, g_flux_qkv_h16_cap, one_bytes * 3u + scores_bytes + probs_bytes + out_chunk_bytes + 1024u));
        uint8_t* qh = base;
        uint8_t* kh = base + one_bytes;
        uint8_t* vh = base + one_bytes * 2u;
        float* scores = reinterpret_cast<float*>(base + ((one_bytes * 3u + 255u) & ~255u));
        uint8_t* probs = reinterpret_cast<uint8_t*>(scores) + ((scores_bytes + 255u) & ~255u);
        float* out_hwc = reinterpret_cast<float*>(probs + ((probs_bytes + 255u) & ~255u));
        RadVaeChwHwcF16Params tp{c, hw, hw};
        const void* tbufs[6] = {q, k, v, qh, kh, vh};
        rad_mtl_dispatch(s, "mtl_rad_vae_chw_to_hwc_f16", cdiv(hw, 16), cdiv(c, 16), 2, 16, 16, 1, tbufs, 6, &tp, sizeof(tp));
        int n_chw = c * hw;
        const void* vbufs[2] = {v, vh};
        rad_mtl_dispatch(s, "mtl_rad_vae_f32_to_f16_flat", cdiv(n_chw >> 2, 256), 1, 1, 256, 1, 1, vbufs, 2, &n_chw, sizeof(n_chw));
        float scale = 1.0f / sqrtf((float)c);
        for (int q0 = 0; q0 < hw; q0 += chunk) {
            int ch = (hw - q0 < chunk) ? (hw - q0) : chunk;
            const void* qh_ptr = qh + (size_t)q0 * (size_t)c * 2u;
            if (!rad_mtl_mps_f16_gemm(s, kh, qh_ptr, scores, hw, c, ch)) break;
            struct { int hw; int rows; float scale; } sp{hw, ch, scale};
            const void* sbufs[2] = {scores, probs};
            rad_mtl_dispatch(s, "mtl_rad_vae_softmax_rows_to_f16", (uint32_t)ch, 1, 1, 256, 1, 1, sbufs, 2, &sp, sizeof(sp));
            if (!rad_mtl_mps_f16_gemm(s, vh, probs, out_hwc, c, hw, ch)) break;
            RadVaeHwcChwParams op{c, hw, 1, q0, ch, 0};
            const void* obufs[3] = {out_hwc, out_hwc, out};
            rad_mtl_dispatch(s, "mtl_rad_vae_hwc_to_chw_bias", cdiv(c, 16), cdiv(ch, 16), 1, 16, 16, 1, obufs, 3, &op, sizeof(op));
        }
        return 0;
    }
    if (!rad_mtl_has_nax() && (c & 127) == 0 && hw >= 32) {
        int hw_pad = (hw + 31) & ~31;
        size_t one_bytes = (size_t)hw_pad * (size_t)c * 2u;
        uint8_t* base = reinterpret_cast<uint8_t*>(grow_vae_buf(g_flux_qkv_h16, g_flux_qkv_h16_cap, one_bytes * 3u));
        void* qh = base;
        void* kh = base + one_bytes;
        void* vh = base + one_bytes * 2u;
        RadVaeChwHwcF16Params tp{c, hw, hw_pad};
        const void* tbufs[6] = {q, k, v, qh, kh, vh};
        rad_mtl_dispatch(s, "mtl_rad_vae_chw_to_hwc_f16", cdiv(hw_pad, 16), cdiv(c, 16), 3, 16, 16, 1, tbufs, 6, &tp, sizeof(tp));
        const void* abufs[4] = {qh, kh, vh, out};
        rad_mtl_dispatch(s, "mtl_rad_vae_mid_attn_simd", cdiv(c, 128), cdiv(hw, 16), 1, 128, 1, 1, abufs, 4, &tp, sizeof(tp));
        return 0;
    }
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

struct RadLlmFwhtParamsExt { int dim; int B; int block_size; int inverse; int perm_hd; int perm_nk; int perm_rep; int has_signs; };
struct RadLlmQGateParamsExt { int n_head; int dh; int B; };
struct RadLlmElemGateParamsExt { int n; int B; };
struct RadLlmGdnConvParamsExt { int conv_dim; int d_conv; int B; };
struct RadLlmGdnRecurParamsExt { int n_k_heads; int n_v_heads; int head_dim; int B; float eps; };

int rad_llm_fwht(hipStream_t s, const float* x, const float* signs, float* y, int dim, int b, int block_size, int inverse, int perm_hd, int perm_nk, int perm_rep) {
    const void* bufs[3] = {x, signs, y};
    RadLlmFwhtParamsExt p{dim, b, block_size, inverse, perm_hd, perm_nk, perm_rep, signs != nullptr ? 1 : 0};
    rad_mtl_dispatch(s, "mtl_rad_llm_fwht", (uint32_t)(dim / block_size), (uint32_t)b, 1, 256, 1, 1, bufs, 3, &p, sizeof(p));
    return 0;
}

int rad_llm_q_gate_split(hipStream_t s, const float* q_full, float* q_out, float* gate_out, int n_head, int dh, int b) {
    int is_f16 = rad_mtl_consume_f16_out(q_full);
    const void* bufs[3] = {q_full, q_out, gate_out};
    RadLlmQGateParamsExt p{n_head, dh, b};
    rad_mtl_dispatch(s, is_f16 ? "mtl_rad_llm_q_gate_split_f16" : "mtl_rad_llm_q_gate_split", cdiv(n_head * dh, 256), (uint32_t)b, 1, 256, 1, 1, bufs, 3, &p, sizeof(p));
    return 0;
}

int rad_llm_elem_gate_mul_q8(hipStream_t s, const float* attn_in, const float* gate, void* out_q8, int n, int b) {
    if (!out_q8 || (n & 31) != 0) return 1;
    RadLlmElemGateParamsExt p{n, b};
    if (b == 1) {
        rad_mtl_invalidate_xf16(out_q8);
        const void* bufs[3] = {attn_in, gate, out_q8};
        rad_mtl_dispatch(s, "mtl_rad_llm_elem_gate_mul_q8_b1", cdiv(n >> 5, 4), 1, 1, 128, 1, 1, bufs, 3, &p, sizeof(p));
        return 0;
    }
    if (rad_mtl_has_nax() && rad_mtl_prefill_i8_enabled() && b >= 512 && (n & 127) == 0 && n <= 4096 && rad_mtl_has_tp_q4()) {
        void* xi8 = nullptr;
        void* sx = nullptr;
        if (rad_mtl_alloc_xf16_i8_slot(out_q8, n, b, &xi8, &sx)) {
            const void* ibufs[4] = {attn_in, gate, xi8, sx};
            rad_mtl_dispatch(s, "mtl_rad_llm_elem_gate_mul_i8", (uint32_t)b, 1, 1, 256, 1, 1, ibufs, 4, &p, sizeof(p));
            return 0;
        }
    }
    if (rad_mtl_has_nax() && b >= 2 && b < 512 && rad_mtl_has_tp_q4()) {
        void* xh = rad_mtl_alloc_xf16_for_f32(out_q8, nullptr, n, b);
        if (xh != nullptr) {
            const void* fbufs[3] = {attn_in, gate, xh};
            rad_mtl_dispatch(s, "mtl_rad_llm_elem_gate_mul_f16", cdiv(n >> 2, 16), cdiv(b, 16), 1, 16, 16, 1, fbufs, 3, &p, sizeof(p));
            return 0;
        }
    }
    return 1;
}

int rad_llm_elem_gate_mul(hipStream_t s, float* attn_out, const float* gate, int n, int b) {
    if (rad_mtl_has_nax() && rad_mtl_prefill_i8_enabled() && b >= 512 && (n & 127) == 0 && n <= 4096 && rad_mtl_has_tp_q4()) {
        void* xi8 = nullptr;
        void* sx = nullptr;
        if (rad_mtl_alloc_pre_i8(attn_out, n, b, &xi8, &sx)) {
            const void* ibufs[4] = {attn_out, gate, xi8, sx};
            RadLlmElemGateParamsExt p{n, b};
            rad_mtl_dispatch(s, "mtl_rad_llm_elem_gate_mul_i8", (uint32_t)b, 1, 1, 256, 1, 1, ibufs, 4, &p, sizeof(p));
            return 0;
        }
    }
    const void* bufs[2] = {attn_out, gate};
    RadLlmElemGateParamsExt p{n, b};
    rad_mtl_dispatch(s, "mtl_rad_llm_elem_gate_mul", cdiv(n, 256), (uint32_t)b, 1, 256, 1, 1, bufs, 2, &p, sizeof(p));
    return 0;
}

struct PendingGdnConvExt {
    int valid;
    const float* qkv_raw;
    const float* conv_w;
    float* conv_state;
    float* qkv_out;
    int conv_dim;
    int d_conv;
    int b;
    int is_f16;
    int init_zero;
};

static PendingGdnConvExt g_pending_gdn_conv = {};

static void flush_pending_gdn_conv(hipStream_t s) {
    if (!g_pending_gdn_conv.valid) return;
    PendingGdnConvExt c = g_pending_gdn_conv;
    g_pending_gdn_conv.valid = 0;
    RadLlmGdnConvParamsExt p{c.conv_dim, c.d_conv, c.b};
    const void* b1[4] = {c.qkv_raw, c.conv_w, c.conv_state, c.qkv_out};
    rad_mtl_dispatch(s, c.is_f16 ? "mtl_rad_llm_gdn_conv_silu_d4_tile16_f16" : "mtl_rad_llm_gdn_conv_silu_d4_tile16", cdiv(c.conv_dim, 256), cdiv(c.b, 16), 1, 256, 1, 1, b1, 4, &p, sizeof(p));
    const void* b2[2] = {c.qkv_raw, c.conv_state};
    rad_mtl_dispatch(s, c.is_f16 ? "mtl_rad_llm_gdn_conv_state_upd_f16" : "mtl_rad_llm_gdn_conv_state_upd", cdiv(c.conv_dim, 256), 1, 1, 256, 1, 1, b2, 2, &p, sizeof(p));
}

int rad_llm_gdn_conv_silu(hipStream_t s, const float* qkv, const float* conv_w, float* conv_state, float* qkv_out, int conv_dim, int d_conv, int b) {
    flush_pending_gdn_conv(s);
    int init_zero = (d_conv == -4) ? 1 : 0;
    int eff_d_conv = init_zero ? 4 : d_conv;
    int is_f16 = rad_mtl_consume_f16_out(qkv);
    static int fused_pf = -1;
    if (fused_pf < 0) {
        const char* ev = getenv("RAD_GDN_FUSED_PREFILL");
        fused_pf = (ev && ev[0] == '0') ? 0 : 1;
    }
    if (fused_pf && rad_mtl_has_nax() && eff_d_conv == 4 && b >= 32 && (conv_dim & 127) == 0) {
        g_pending_gdn_conv = {1, qkv, conv_w, conv_state, qkv_out, conv_dim, eff_d_conv, b, is_f16, init_zero};
        return 0;
    }
    RadLlmGdnConvParamsExt p{conv_dim, eff_d_conv, b};
    const void* b1[4] = {qkv, conv_w, conv_state, qkv_out};
    if (b == 1) {
        rad_mtl_dispatch(s, "mtl_rad_llm_gdn_conv_silu_b1", cdiv(conv_dim, 256), 1, 1, 256, 1, 1, b1, 4, &p, sizeof(p));
        return 0;
    }
    if (eff_d_conv == 4 && b >= 32) {
        rad_mtl_dispatch(s, is_f16 ? "mtl_rad_llm_gdn_conv_silu_d4_tile16_f16" : "mtl_rad_llm_gdn_conv_silu_d4_tile16", cdiv(conv_dim, 256), cdiv(b, 16), 1, 256, 1, 1, b1, 4, &p, sizeof(p));
    } else {
        rad_mtl_dispatch(s, "mtl_rad_llm_gdn_conv_silu", cdiv(conv_dim, 256), (uint32_t)b, 1, 256, 1, 1, b1, 4, &p, sizeof(p));
    }
    const void* b2[2] = {qkv, conv_state};
    rad_mtl_dispatch(s, is_f16 ? "mtl_rad_llm_gdn_conv_state_upd_f16" : "mtl_rad_llm_gdn_conv_state_upd", cdiv(conv_dim, 256), 1, 1, 256, 1, 1, b2, 2, &p, sizeof(p));
    return 0;
}

static void* g_gdn_wy_buf = nullptr;
static size_t g_gdn_wy_cap = 0;

extern int rad_mtl_try_gdn_chunk32(hipStream_t s, const float* qkv_conv, const float* alpha, const float* beta, const float* ssm_a, const float* ssm_dt, float* ssm_state, float* out, int n_k_heads, int n_v_heads, int head_dim, int b, float eps);
extern int rad_mtl_try_gdn_chunk32_ex(hipStream_t s, const float* qkv_conv, const float* qkv_raw, const float* conv_w, float* conv_state, int qkv_is_f16, int init_zero, int want_out_f16, const float* alpha, const float* beta, const float* ssm_a, const float* ssm_dt, float* ssm_state, float* out, int n_k_heads, int n_v_heads, int head_dim, int b, float eps);

static inline int mtl_gdn_state_f16() {
    static int v = -1;
    if (v < 0) {
        const char* ev = getenv("RAD_GDN_STATE_F16");
        v = (ev && ev[0] == '0') ? 0 : 1;
    }
    return v;
}

int rad_llm_gdn_recur_norm_gate(hipStream_t s, const float* qkv_conv, const float* z, const float* alpha, const float* beta, const float* ssm_a, const float* ssm_dt, const float* ssm_norm, float* ssm_state, float* out, int n_k_heads, int n_v_heads, int head_dim, int b, float eps) {
    int hd_arg = (head_dim == 128 && mtl_gdn_state_f16()) ? -128 : head_dim;
    if (b == 1 && head_dim == 128) {
        flush_pending_gdn_conv(s);
        RadLlmGdnRecurParamsExt pf{n_k_heads, n_v_heads, hd_arg, 1, eps};
        const void* bf[9] = {qkv_conv, z, alpha, beta, ssm_a, ssm_dt, ssm_norm, ssm_state, out};
        rad_mtl_dispatch(s, "mtl_llm_gdn_recur_norm_gate_b1_128", (uint32_t)n_v_heads, 1, 1, 512, 1, 1, bf, 9, &pf, sizeof(pf));
        return 0;
    }
    int nk = (n_k_heads < 0) ? -n_k_heads : n_k_heads;
    RadLlmGdnRecurParamsExt pr_qk{nk, n_v_heads, head_dim, b, fabsf(eps)};
    RadLlmGdnRecurParamsExt pr{n_k_heads, n_v_heads, hd_arg, b, fabsf(eps)};
    RadLlmGdnRecurParamsExt p{nk, n_v_heads, head_dim, b, eps};
    int want_pre_i8 = (rad_mtl_has_nax() && rad_mtl_prefill_i8_enabled() && b >= 128 && n_v_heads == 32 && head_dim == 128 && rad_mtl_has_tp_q4()) ? 1 : 0;
    void* xi8 = nullptr;
    void* sx = nullptr;
    int pre_i8_ok = want_pre_i8 ? rad_mtl_alloc_pre_i8(out, 4096, b, &xi8, &sx) : 0;
    int out_is_f16 = 0;
    int chunk_rc = 0;
    if (g_pending_gdn_conv.valid && g_pending_gdn_conv.qkv_out == qkv_conv && g_pending_gdn_conv.b == b && head_dim == 128 && g_pending_gdn_conv.conv_dim == (nk * 2 + n_v_heads) * 128) {
        PendingGdnConvExt pc = g_pending_gdn_conv;
        g_pending_gdn_conv.valid = 0;
        chunk_rc = rad_mtl_try_gdn_chunk32_ex(s, qkv_conv, pc.qkv_raw, pc.conv_w, pc.conv_state, pc.is_f16, pc.init_zero, pre_i8_ok, alpha, beta, ssm_a, ssm_dt, ssm_state, out, n_k_heads, n_v_heads, head_dim, b, eps);
        if (chunk_rc > 0) {
            if ((chunk_rc & 4) == 0) {
                RadLlmGdnConvParamsExt cp{pc.conv_dim, pc.d_conv, pc.b};
                const void* b_upd[2] = {pc.qkv_raw, pc.conv_state};
                rad_mtl_dispatch(s, pc.is_f16 ? "mtl_rad_llm_gdn_conv_state_upd_f16" : "mtl_rad_llm_gdn_conv_state_upd", cdiv(pc.conv_dim, 256), 1, 1, 256, 1, 1, b_upd, 2, &cp, sizeof(cp));
            }
            if ((chunk_rc & 2) != 0) out_is_f16 = 1;
        } else {
            g_pending_gdn_conv = pc;
            flush_pending_gdn_conv(s);
        }
    } else {
        flush_pending_gdn_conv(s);
        chunk_rc = rad_mtl_try_gdn_chunk32_ex(s, qkv_conv, nullptr, nullptr, nullptr, 0, 0, pre_i8_ok, alpha, beta, ssm_a, ssm_dt, ssm_state, out, n_k_heads, n_v_heads, head_dim, b, eps);
        if ((chunk_rc & 2) != 0) out_is_f16 = 1;
    }
    if (chunk_rc > 0) {
    } else if (b >= 16 && head_dim == 128) {
        size_t need = (size_t)b * (size_t)n_v_heads * 8u;
        void* dec_bv = grow_vae_buf(g_gdn_wy_buf, g_gdn_wy_cap, need);
        const void* bqk[1] = {qkv_conv};
        rad_mtl_dispatch(s, "mtl_rad_llm_gdn_prep_qk", (uint32_t)b, (uint32_t)nk, 1, 32, 1, 1, bqk, 1, &pr_qk, sizeof(pr_qk));
        const void* bab[5] = {alpha, beta, ssm_a, ssm_dt, dec_bv};
        uint32_t tot_ab = (uint32_t)((size_t)b * (size_t)n_v_heads);
        rad_mtl_dispatch(s, "mtl_rad_llm_gdn_prep_ab", (tot_ab + 255u) / 256u, 1, 1, 256, 1, 1, bab, 5, &pr, sizeof(pr));
        const void* br[4] = {qkv_conv, dec_bv, ssm_state, out};
        rad_mtl_dispatch(s, "mtl_rad_llm_gdn_recur_fast", 4, (uint32_t)n_v_heads, 1, 128, 1, 1, br, 4, &pr, sizeof(pr));
    } else {
        const void* b1[7] = {qkv_conv, alpha, beta, ssm_a, ssm_dt, ssm_state, out};
        rad_mtl_dispatch(s, "mtl_rad_llm_gdn_recur", cdiv(head_dim, 32), (uint32_t)n_v_heads, 1, 128, 1, 1, b1, 7, &pr, sizeof(pr));
    }
    int z_f16 = rad_mtl_consume_f16_out(z);
    if (pre_i8_ok) {
        const void* bi[5] = {out, z, ssm_norm, xi8, sx};
        const char* kname = out_is_f16
            ? (z_f16 ? "mtl_rad_llm_gdn_norm_gate_i8_ozf16" : "mtl_rad_llm_gdn_norm_gate_i8_of16")
            : (z_f16 ? "mtl_rad_llm_gdn_norm_gate_i8_zf16" : "mtl_rad_llm_gdn_norm_gate_i8");
        rad_mtl_dispatch(s, kname, (uint32_t)b, 1, 1, 256, 1, 1, bi, 5, &p, sizeof(p));
        return 0;
    }
    if (rad_mtl_has_nax() && b >= 17 && b < 512 && head_dim == 128 && !out_is_f16 && !z_f16 && rad_mtl_has_tp_q4()) {
        void* out_xh = nullptr;
        if (rad_mtl_alloc_pre_f16(out, n_v_heads * head_dim, b, &out_xh)) {
            const void* b2h[4] = {out, z, ssm_norm, out_xh};
            rad_mtl_dispatch(s, "mtl_rad_llm_gdn_norm_gate_to_f16", (uint32_t)n_v_heads, (uint32_t)b, 1, 32, 1, 1, b2h, 4, &p, sizeof(p));
            return 0;
        }
    }
    const void* b2[3] = {out, z, ssm_norm};
    rad_mtl_dispatch(s, "mtl_rad_llm_gdn_norm_gate", (uint32_t)n_v_heads, (uint32_t)b, 1, 32, 1, 1, b2, 3, &p, sizeof(p));
    return 0;
}

struct RadLlmActFwhtParamsExt { int n; int B; int act_kind; int has_signs; };

struct RadLlmGdnNormFwhtParamsExt { int n_k_heads; int n_v_heads; int B; int rep; int has_signs; float eps; };
struct RadLlmElemGateFwhtParamsExt { int n; int B; int has_signs; };

int rad_llm_gdn_recur_norm_gate_fwht(hipStream_t s, const float* qkv_conv, const float* z, const float* alpha, const float* beta, const float* ssm_a, const float* ssm_dt, const float* ssm_norm, float* ssm_state, float* out, const float* signs, float* rot_out, int n_k_heads, int n_v_heads, int head_dim, int b, int rep, float eps) {
    flush_pending_gdn_conv(s);
    RadLlmGdnRecurParamsExt p{n_k_heads, n_v_heads, head_dim, b, eps};
    if (rad_mtl_try_gdn_chunk32(s, qkv_conv, alpha, beta, ssm_a, ssm_dt, ssm_state, out, n_k_heads, n_v_heads, head_dim, b, eps)) {
    } else if (b >= 16 && head_dim == 128) {
        size_t need = (size_t)b * (size_t)n_v_heads * 8u;
        void* dec_bv = grow_vae_buf(g_gdn_wy_buf, g_gdn_wy_cap, need);
        const void* bqk[1] = {qkv_conv};
        rad_mtl_dispatch(s, "mtl_rad_llm_gdn_prep_qk", (uint32_t)b, (uint32_t)n_k_heads, 1, 32, 1, 1, bqk, 1, &p, sizeof(p));
        const void* bab[5] = {alpha, beta, ssm_a, ssm_dt, dec_bv};
        uint32_t tot_ab = (uint32_t)((size_t)b * (size_t)n_v_heads);
        rad_mtl_dispatch(s, "mtl_rad_llm_gdn_prep_ab", (tot_ab + 255u) / 256u, 1, 1, 256, 1, 1, bab, 5, &p, sizeof(p));
        const void* br[4] = {qkv_conv, dec_bv, ssm_state, out};
        rad_mtl_dispatch(s, "mtl_rad_llm_gdn_recur_fast", 4, (uint32_t)n_v_heads, 1, 128, 1, 1, br, 4, &p, sizeof(p));
    } else {
        const void* b1[7] = {qkv_conv, alpha, beta, ssm_a, ssm_dt, ssm_state, out};
        rad_mtl_dispatch(s, "mtl_rad_llm_gdn_recur", cdiv(head_dim, 32), (uint32_t)n_v_heads, 1, 128, 1, 1, b1, 7, &p, sizeof(p));
    }
    const void* b2[5] = {out, z, ssm_norm, signs ? signs : ssm_norm, rot_out};
    RadLlmGdnNormFwhtParamsExt fp{n_k_heads, n_v_heads, b, rep, signs != nullptr ? 1 : 0, eps};
    rad_mtl_dispatch(s, "mtl_rad_llm_gdn_norm_gate_fwht", (uint32_t)(n_v_heads >> 3), (uint32_t)b, 1, 256, 1, 1, b2, 5, &fp, sizeof(fp));
    return 0;
}

int rad_llm_elem_gate_mul_fwht(hipStream_t s, const float* attn_in, const float* gate, const float* signs, float* rot_out, int n, int b) {
    const void* bufs[4] = {attn_in, gate, signs ? signs : gate, rot_out};
    RadLlmElemGateFwhtParamsExt p{n, b, signs != nullptr ? 1 : 0};
    rad_mtl_dispatch(s, "mtl_rad_llm_elem_gate_mul_fwht", (uint32_t)(n >> 10), (uint32_t)b, 1, 256, 1, 1, bufs, 4, &p, sizeof(p));
    return 0;
}

int rad_llm_act_mul_fwht(hipStream_t s, const float* gate, const float* up, const float* signs, float* rot_out, int n, int b, int act_kind) {
    const void* bufs[4] = {gate, up, signs ? signs : gate, rot_out};
    RadLlmActFwhtParamsExt p{n, b, act_kind, signs != nullptr ? 1 : 0};
    rad_mtl_dispatch(s, "mtl_rad_llm_act_mul_fwht", (uint32_t)(n >> 10), (uint32_t)b, 1, 256, 1, 1, bufs, 4, &p, sizeof(p));
    return 0;
}

struct RadLlmPostResFwhtParamsExt {
    int n; int B; float eps; float offset; int has_delta; int has_post; int has_signs; int write_norm;
};

int rad_llm_post_res_rmsnorm_fwht(
    hipStream_t s, float* cur, const float* delta, const float* post_w, const float* norm_w,
    const float* signs, float* norm_out, float* rot_out, int n, int b, float eps, float weight_offset, int write_norm)
{
    const void* bufs[7] = {
        cur, delta ? delta : cur, post_w ? post_w : norm_w, norm_w,
        signs ? signs : norm_w, norm_out, rot_out
    };
    RadLlmPostResFwhtParamsExt p{
        n, b, eps, weight_offset, delta != nullptr ? 1 : 0, post_w != nullptr ? 1 : 0,
        signs != nullptr ? 1 : 0, write_norm
    };
    rad_mtl_dispatch(s, "mtl_rad_llm_post_res_rmsnorm_fwht", (uint32_t)b, 1, 1, 256, 1, 1, bufs, 7, &p, sizeof(p));
    return 0;
}

struct RadLlmF16PairParamsExt { int n_a; int n_b; int k; };

static void* get_cached_pair_wf16(hipStream_t s, const float* w, size_t elems) {
    auto it = g_vae_wf16_cache.find(w);
    if (it != g_vae_wf16_cache.end()) return it->second;
    void* wh = nullptr;
    if (hipMalloc(&wh, elems * 2u) != 0) return nullptr;
    LowBitCastParams cp{(uint64_t)elems};
    const void* bx[2] = {w, wh};
    rad_mtl_dispatch_cache(s, rad_mtl_has_nax() ? "mtl_nax_f32_to_f16" : "mtl_rad_f32_to_f16", (uint32_t)((elems + 1023u) / 1024u), 1, 1, 256, 1, 1, bx, 2, &cp, sizeof(cp));
    g_vae_wf16_cache.emplace(w, wh);
    return wh;
}

int rad_llm_gemv_f16_pair_b1(hipStream_t s, const float* wa, const float* wb, const float* x, float* ya, float* yb, int n_a, int n_b, int k) {
    void* wha = get_cached_pair_wf16(s, wa, (size_t)n_a * (size_t)k);
    void* whb = get_cached_pair_wf16(s, wb, (size_t)n_b * (size_t)k);
    if (!wha || !whb) return 1;
    const void* bufs[5] = {wha, whb, x, ya, yb};
    RadLlmF16PairParamsExt p{n_a, n_b, k};
    rad_mtl_dispatch(s, "mtl_gemv_f16_pair_b1", (uint32_t)(n_a + n_b), 1, 1, 128, 1, 1, bufs, 5, &p, sizeof(p));
    return 0;
}

extern void rad_bridge_cache_clear();
extern void rad_bridge_prepack_q8(const uint8_t* w, int n, int k);

int rad_llm_prepack_q2_0(hipStream_t s, const uint8_t* w, int n, int k) {
    if (n < 0) {
        rad_bridge_prepack_q8(w, -n, k);
        return 0;
    }
    if ((k & 63) == 0) {
        (void)get_or_pack_q2_soa_entry(s, w, n, k, false);
    }
    return 0;
}

int rad_llm_gqa_decode_dpos(hipStream_t s, const float* q, const uint16_t* kc, const uint16_t* vc, float* out, const int* d_pos, int n_head, int n_head_kv, int dh, int max_ctx, int swa_window, float softcap) {
    int pos = 0;
    hipStreamSynchronize(s);
    hipMemcpy(&pos, d_pos, sizeof(int), 2);
    return rad_llm_gqa_decode(s, q, kc, vc, out, pos + 1, n_head, n_head_kv, dh, max_ctx, swa_window, softcap);
}

struct MoeW8Entry { void* wi8; void* sw; size_t bytes; };
static std::unordered_map<const void*, MoeW8Entry> g_moe_w8_cache;
static size_t g_moe_w8_bytes = 0;
static int g_moe_w8_enabled = -1;
static void *g_moe_xtok_i8_buf = nullptr, *g_moe_sxtok_buf = nullptr, *g_moe_xi8_buf = nullptr, *g_moe_sx_buf = nullptr;
static size_t g_moe_xtok_i8_cap = 0, g_moe_sxtok_cap = 0, g_moe_xi8_cap = 0, g_moe_sx_cap = 0;
static void *g_moe_ai8_buf = nullptr, *g_moe_sa_buf = nullptr, *g_moe_tiles_buf = nullptr, *g_moe_ind_buf = nullptr;
static size_t g_moe_ai8_cap = 0, g_moe_sa_cap = 0, g_moe_tiles_cap = 0, g_moe_ind_cap = 0;

struct MoeGuParamsExt { int n_ff; int k; int n_used; int B; int has_scales; int to_q8; int fmt; float beta; float lb; };
struct MoeDnParamsExt { int n_embd; int n_ff; int n_used; int B; int has_scales; int has_conv; int fmt; int use_slots; };
struct NaxMoeGatherParamsExt { int n_routes; int k; };
struct MoeDequantGuParamsExt { int n_experts; int n_ff; int k; int pad; };
struct MoeTileBuildParamsExt { int n_experts; int bm; int n_blocks; int pad; };

static int moe_w8_enabled() {
    if (g_moe_w8_enabled < 0) {
        const char* e = getenv("RAD_MOE_PREFILL_I8");
        if (e) {
            g_moe_w8_enabled = (strcmp(e, "0") == 0) ? 0 : 1;
        } else {
            size_t free_b = 0, tot_b = 0;
            hipMemGetInfo(&free_b, &tot_b);
            g_moe_w8_enabled = (rad_mtl_has_nax() && tot_b >= (60ULL << 30)) ? 1 : 0;
        }
    }
    return g_moe_w8_enabled;
}

static bool get_cached_moe_w8(hipStream_t s, const uint8_t* w, int n_experts, int rows_per_exp, int k, bool is_gu, void*& out_wi8, void*& out_sw) {
    auto it = g_moe_w8_cache.find(w);
    if (it != g_moe_w8_cache.end()) {
        out_wi8 = it->second.wi8;
        out_sw = it->second.sw;
        return true;
    }
    int total_rows = n_experts * rows_per_exp;
    size_t w_bytes = (size_t)total_rows * (size_t)k;
    size_t s_bytes = (size_t)total_rows * 4u;
    size_t need = w_bytes + s_bytes;
    size_t free_b = 0, tot_b = 0;
    hipMemGetInfo(&free_b, &tot_b);
    size_t cap = (tot_b > (24ULL << 30)) ? (tot_b - (24ULL << 30)) : (36ULL << 30);
    if (cap > (44ULL << 30)) cap = (44ULL << 30);
    if (g_moe_w8_bytes + need > cap) return false;
    void* wi8 = nullptr;
    void* sw = nullptr;
    if (hipMalloc(&wi8, w_bytes) != 0) return false;
    if (hipMalloc(&sw, s_bytes) != 0) {
        hipFree(wi8);
        return false;
    }
    const void* dbufs[3] = {w, wi8, sw};
    if (is_gu) {
        MoeDequantGuParamsExt dp{n_experts, rows_per_exp >> 1, k, 0};
        rad_mtl_dispatch_cache(s, "mtl_nax_q4_0_tp_dequant_gu_i8", cdiv(total_rows, 32), 1, 1, 128, 1, 1, dbufs, 3, &dp, sizeof(dp));
    } else {
        GemmParamsExt gp{total_rows, k, 0, 1.0f};
        rad_mtl_dispatch_cache(s, "mtl_nax_q4_0_tp_dequant_i8", cdiv(total_rows, 32), 1, 1, 128, 1, 1, dbufs, 3, &gp, sizeof(gp));
    }
    g_moe_w8_cache[w] = MoeW8Entry{wi8, sw, need};
    g_moe_w8_bytes += need;
    out_wi8 = wi8;
    out_sw = sw;
    return true;
}

extern "C" int rad_mtl_get_xf16_i8_slot(const void* xq, void** out_xi8, void** out_sx);

int rad_mtl_try_moe_gu_w8a8(hipStream_t s, const uint8_t* w, const float* scales, const void* xq, const float* xf32, void* xh, const int* exp_counts, const int* exp_offsets, const int* tok_sorted, void* act_sorted, int n_ff, int k, int n_used, float beta, float lb, int b) {
    if (!moe_w8_enabled() || b < 256 || (k & 127) != 0 || (n_ff & 63) != 0) return 0;
    void* wi8 = nullptr;
    void* sw = nullptr;
    if (!get_cached_moe_w8(s, w, 128, 2 * n_ff, k, true, wi8, sw)) return 0;
    int n_routes = b * n_used;
    size_t n_pad = (size_t)((n_routes + 255) & ~127);
    void* xi8 = grow_vae_buf(g_moe_xi8_buf, g_moe_xi8_cap, n_pad * (size_t)k);
    void* sx = grow_vae_buf(g_moe_sx_buf, g_moe_sx_cap, n_pad * 4u);
    void* tiles = grow_vae_buf(g_moe_tiles_buf, g_moe_tiles_cap, (size_t)(n_routes / 32 + 128) * 16u);
    void* ind = grow_vae_buf(g_moe_ind_buf, g_moe_ind_cap, 64u);
    void* xtok = nullptr;
    void* sxtok = nullptr;
    if (!rad_mtl_get_xf16_i8_slot(xq, &xtok, &sxtok)) {
        xtok = grow_vae_buf(g_moe_xtok_i8_buf, g_moe_xtok_i8_cap, (size_t)b * (size_t)k);
        sxtok = grow_vae_buf(g_moe_sxtok_buf, g_moe_sxtok_cap, (size_t)b * 4u);
        GemmParamsExt qp{0, k, b, 1.0f};
        if (xf32 != nullptr) {
            const void* qbufs[3] = {xf32, xtok, sxtok};
            rad_mtl_dispatch(s, "mtl_nax_f32_to_i8_row", (uint32_t)b, 1, 1, 256, 1, 1, qbufs, 3, &qp, sizeof(qp));
        } else {
            const void* qbufs[3] = {xh, xtok, sxtok};
            rad_mtl_dispatch(s, "mtl_nax_f16_to_i8_row", (uint32_t)b, 1, 1, 256, 1, 1, qbufs, 3, &qp, sizeof(qp));
        }
    }
    NaxMoeGatherParamsExt gp{n_routes, k};
    const void* gbufs[5] = {xtok, sxtok, tok_sorted, xi8, sx};
    rad_mtl_dispatch(s, "mtl_nax_moe_gather_i8_copy", (uint32_t)n_routes, 1, 1, 128, 1, 1, gbufs, 5, &gp, sizeof(gp));
    MoeTileBuildParamsExt tp{128, 32, n_ff >> 6, 0};
    const void* tbufs[4] = {exp_counts, exp_offsets, tiles, ind};
    rad_mtl_dispatch(s, "mtl_nax_moe_build_tiles", 1, 1, 1, 1, 1, 1, tbufs, 4, &tp, sizeof(tp));
    MoeGuParamsExt p{n_ff, k, n_used, b, scales != nullptr ? 1 : 0, 1, 0, beta, lb};
    const void* fbufs[7] = {wi8, sw, scales ? scales : (const float*)sw, xi8, sx, tiles, act_sorted};
    rad_mtl_dispatch_indirect(s, "mtl_nax_moe_gu_w8a8_32x128", ind, 0, 64, 1, 1, fbufs, 7, &p, sizeof(p));
    return 1;
}

int rad_mtl_try_moe_dn_w8a8(hipStream_t s, const uint8_t* w, const void* act_f16, const int* exp_counts, const int* exp_offsets, const int* tok_sorted, const int* slot_sorted, const float* wt_sorted, float* y_slots, int n_embd, int n_ff, int n_used, int b) {
    if (!moe_w8_enabled() || b < 256 || (n_ff & 127) != 0 || (n_embd & 127) != 0) return 0;
    void* wi8 = nullptr;
    void* sw = nullptr;
    if (!get_cached_moe_w8(s, w, 128, n_embd, n_ff, false, wi8, sw)) return 0;
    int n_routes = b * n_used;
    size_t n_pad = (size_t)((n_routes + 255) & ~127);
    void* ai8 = grow_vae_buf(g_moe_ai8_buf, g_moe_ai8_cap, n_pad * (size_t)n_ff);
    void* sa = grow_vae_buf(g_moe_sa_buf, g_moe_sa_cap, n_pad * 4u);
    int bm = (b >= 1024) ? 64 : 32;
    void* tiles = grow_vae_buf(g_moe_tiles_buf, g_moe_tiles_cap, (size_t)(n_routes / bm + 128) * 16u);
    void* ind = grow_vae_buf(g_moe_ind_buf, g_moe_ind_cap, 64u);
    GemmParamsExt qp{0, n_ff, n_routes, 1.0f};
    const void* qbufs[3] = {act_f16, ai8, sa};
    rad_mtl_dispatch(s, "mtl_nax_f16_to_i8_row", (uint32_t)n_routes, 1, 1, 256, 1, 1, qbufs, 3, &qp, sizeof(qp));
    MoeTileBuildParamsExt tp{128, bm, n_embd >> 7, 0};
    const void* tbufs[4] = {exp_counts, exp_offsets, tiles, ind};
    rad_mtl_dispatch(s, "mtl_nax_moe_build_tiles", 1, 1, 1, 1, 1, 1, tbufs, 4, &tp, sizeof(tp));
    MoeDnParamsExt p{n_embd, n_ff, n_used, b, 0, 0, 0, 2};
    const void* fbufs[9] = {wi8, sw, ai8, sa, tiles, tok_sorted, slot_sorted, wt_sorted, y_slots};
    if (bm == 64) {
        rad_mtl_dispatch_indirect(s, "mtl_nax_moe_dn_w8a8_64x128", ind, 0, 128, 1, 1, fbufs, 9, &p, sizeof(p));
    } else {
        rad_mtl_dispatch_indirect(s, "mtl_nax_moe_dn_w8a8_32x128", ind, 0, 64, 1, 1, fbufs, 9, &p, sizeof(p));
    }
    return 1;
}

static void* g_moe_dn_sp2_buf = nullptr;
static size_t g_moe_dn_sp2_cap = 0;

int rad_mtl_moe_dn_b1_tp_sp2(hipStream_t s, const uint8_t* w, const float* scales, const void* act_in, const int* itop, const float* wtop, const float* conv_w, float* hist, const float* ffn_inp, float* out, int n_embd, int n_ff, int n_used, int has_conv) {
    void* part = grow_vae_buf(g_moe_dn_sp2_buf, g_moe_dn_sp2_cap, (size_t)n_embd * 8u);
    MoeDnParamsExt p{n_embd, n_ff, n_used, 1, scales != nullptr ? 1 : 0, has_conv, 0, 0};
    const void* b1[6] = {w, scales, act_in, itop, wtop, part};
    rad_mtl_dispatch(s, "mtl_nax_moe_dn_b1_tp_sp2", cdiv(n_embd, 32), 2, 1, 128, 1, 1, b1, 6, &p, sizeof(p));
    const void* b2[5] = {part, conv_w, hist, ffn_inp, out};
    rad_mtl_dispatch(s, "mtl_nax_moe_dn_b1_sp2_red", cdiv(n_embd, 256), 1, 1, 256, 1, 1, b2, 5, &p, sizeof(p));
    return 0;
}

extern "C" void rad_mtl_q2u_lm_clear();
extern "C" void rad_bridge_evict_ptr(const void* ptr);
extern "C" void rad_mtl_vis_evict_ptr(const void* ptr);
extern "C" void rad_mtl_vis_cache_clear();

void rad_mtl_evict_ptr_caches(const void* ptr) {
    static thread_local bool in_evict = false;
    if (!ptr || in_evict) return;
    in_evict = true;
    rad_bridge_evict_ptr(ptr);
    rad_mtl_vis_evict_ptr(ptr);
    if (g_vae_amax_tag == ptr) g_vae_amax_tag = nullptr;
    if (g_nonnax_xh_tag == ptr) g_nonnax_xh_tag = nullptr;
    auto it_vw = g_vae_wf16_cache.find(ptr);
    if (it_vw != g_vae_wf16_cache.end()) {
        void* p = it_vw->second;
        g_vae_wf16_cache.erase(it_vw);
        if (p) hipFree(p);
    }
    auto it_vi = g_vae_wi8_cache.find(ptr);
    if (it_vi != g_vae_wi8_cache.end()) {
        VaeWI8Entry e = it_vi->second;
        g_vae_wi8_cache.erase(it_vi);
        if (e.wi8) hipFree(e.wi8);
        if (e.sw) hipFree(e.sw);
    }
    auto it_q8i = g_q8_to_i8_cache.find(ptr);
    if (it_q8i != g_q8_to_i8_cache.end()) {
        Q8I8Entry e = it_q8i->second;
        g_q8_to_i8_cache.erase(it_q8i);
        if (g_q8_to_i8_bytes >= e.bytes) g_q8_to_i8_bytes -= e.bytes; else g_q8_to_i8_bytes = 0;
        if (e.wi8) hipFree(e.wi8);
        if (e.sw) hipFree(e.sw);
    }
    auto it_q8s = g_q8_to_soa_cache.find(ptr);
    if (it_q8s != g_q8_to_soa_cache.end()) {
        void* p = it_q8s->second;
        g_q8_to_soa_cache.erase(it_q8s);
        if (p) hipFree(p);
    }
    auto it_nw = g_nonnax_wf16_cache.find(ptr);
    if (it_nw != g_nonnax_wf16_cache.end()) {
        void* p = it_nw->second;
        g_nonnax_wf16_cache.erase(it_nw);
        if (p) hipFree(p);
    }
    auto it_mw = g_moe_w8_cache.find(ptr);
    if (it_mw != g_moe_w8_cache.end()) {
        MoeW8Entry e = it_mw->second;
        g_moe_w8_cache.erase(it_mw);
        if (e.wi8) hipFree(e.wi8);
        if (e.sw) hipFree(e.sw);
    }
    auto it_q2 = g_q2_soa.find(reinterpret_cast<const uint8_t*>(ptr));
    if (it_q2 != g_q2_soa.end()) {
        Q2SoaEntry e = it_q2->second;
        g_q2_soa.erase(it_q2);
        if (e.wsoa) hipFree(e.wsoa);
        if (e.wt4) hipFree(e.wt4);
        if (e.wi8) hipFree(e.wi8);
        if (e.di8) hipFree(e.di8);
        if (e.sw) hipFree(e.sw);
    }
    in_evict = false;
}

int rad_cache_clear() {
    rad_bridge_cache_clear();
    rad_mtl_q2u_lm_clear();
    rad_mtl_vis_cache_clear();
    for (auto& kv : g_moe_w8_cache) { if (kv.second.wi8) hipFree(kv.second.wi8); if (kv.second.sw) hipFree(kv.second.sw); }
    g_moe_w8_cache.clear(); g_moe_w8_bytes = 0;
    for (auto& kv : g_vae_wf16_cache) if (kv.second) hipFree(kv.second);
    g_vae_wf16_cache.clear();
    for (auto& kv : g_vae_wi8_cache) { if (kv.second.wi8) hipFree(kv.second.wi8); if (kv.second.sw) hipFree(kv.second.sw); }
    g_vae_wi8_cache.clear();
    for (auto& kv : g_q8_to_i8_cache) { if (kv.second.wi8) hipFree(kv.second.wi8); if (kv.second.sw) hipFree(kv.second.sw); }
    g_q8_to_i8_cache.clear();
    for (auto& kv : g_q2_soa) { if (kv.second.wsoa) hipFree(kv.second.wsoa); if (kv.second.wt4) hipFree(kv.second.wt4); if (kv.second.wi8) hipFree(kv.second.wi8); if (kv.second.di8) hipFree(kv.second.di8); if (kv.second.sw) hipFree(kv.second.sw); }
    g_q2_soa.clear(); g_q2_wi8_cached_bytes = 0;
    for (auto& kv : g_q8_to_soa_cache) if (kv.second) hipFree(kv.second);
    g_q8_to_soa_cache.clear();
    for (auto& kv : g_nonnax_wf16_cache) if (kv.second) hipFree(kv.second);
    g_nonnax_wf16_cache.clear(); g_nonnax_wf16_bytes = 0; g_nonnax_xh_tag = nullptr;
    return 0;
}
int rad_attn_uni_ex(hipStream_t s, const float* q, const float* r, const float* sinks, const float* rel_bias, const void* kc, const void* vc, const uint16_t* ks, const uint16_t* vs, const float* gate, const int* d_pos0, const int* d_seq_ids, void* out_buf, int n_head, int n_head_kv, int dh, int d_rel, int rel_extent, int swa_window, int is_swa, int max_ctx, int b, int is_q8kv, int out_q8, int is_multi);
int rad_attn_multi_gated_flash_q8(hipStream_t s, const float* q, const float* r, const float* sinks, const float* rel_bias, const uint16_t* kc_pool, const uint16_t* vc_pool, const float* gate, const int* d_seq_ids, const int* d_positions, void* out_q8, int n_head, int n_head_kv, int dh, int d_rel, int rel_extent, int swa_window, int is_swa, int max_ctx, int n_users, int k_len) {
    return rad_attn_uni_ex(s, q, r, sinks, rel_bias, kc_pool, vc_pool, nullptr, nullptr, gate, d_positions, d_seq_ids, out_q8, n_head, n_head_kv, dh, d_rel, rel_extent, swa_window, is_swa, max_ctx, n_users * k_len, 0, 1, k_len);
}

struct RadAceSnakeParams { int c; int hw; };
struct RadAcePhaseUpParams { int cout; int t; int f; int t_up; int f_up; int st; int sf; };
struct RadAceKvRepParams { int seq; int n_heads; int n_kv_heads; int head_dim; };
struct RadAceRevParams { int seq; int dim; };

int rad_ace_snake_beta_2d(hipStream_t s, const float* x, const float* alpha, const float* inv_beta, float* y, int c, int hw) {
    if (g_vae_amax_tag == y) g_vae_amax_tag = nullptr;
    size_t tot = (size_t)c * (size_t)hw;
    if (tot > 0) {
        const void* bufs[4] = {x, alpha, inv_beta, y};
        RadAceSnakeParams p{c, hw};
        rad_mtl_dispatch(s, "mtl_rad_ace_snake_beta_2d", (uint32_t)((tot + 255u) / 256u), 1, 1, 256, 1, 1, bufs, 4, &p, sizeof(p));
    }
    return 0;
}

int rad_ace_phase_upsample_add(hipStream_t s, const float* h_up, const float* sc, const float* bias, float* out, int cout, int t, int f, int t_up, int f_up, int st, int sf) {
    if (g_vae_amax_tag == out) g_vae_amax_tag = nullptr;
    size_t tot = (size_t)cout * (size_t)(t * st) * (size_t)(f * sf);
    if (tot > 0) {
        const void* bufs[4] = {h_up, sc, bias, out};
        RadAcePhaseUpParams p{cout, t, f, t_up, f_up, st, sf};
        rad_mtl_dispatch(s, "mtl_rad_ace_phase_upsample_add", (uint32_t)((tot + 255u) / 256u), 1, 1, 256, 1, 1, bufs, 4, &p, sizeof(p));
    }
    return 0;
}

int rad_ace_kv_repeat(hipStream_t s, const float* src, float* dst, int seq, int n_heads, int n_kv_heads, int head_dim) {
    size_t tot = (size_t)seq * (size_t)n_heads * (size_t)head_dim;
    if (tot > 0) {
        const void* bufs[2] = {src, dst};
        RadAceKvRepParams p{seq, n_heads, n_kv_heads, head_dim};
        rad_mtl_dispatch(s, "mtl_rad_ace_kv_repeat", (uint32_t)((tot + 255u) / 256u), 1, 1, 256, 1, 1, bufs, 2, &p, sizeof(p));
    }
    return 0;
}

int rad_ace_reverse_rows(hipStream_t s, const float* src, float* dst, int seq, int dim) {
    size_t tot = (size_t)seq * (size_t)dim;
    if (tot > 0) {
        const void* bufs[2] = {src, dst};
        RadAceRevParams p{seq, dim};
        rad_mtl_dispatch(s, "mtl_rad_ace_reverse_rows", (uint32_t)((tot + 255u) / 256u), 1, 1, 256, 1, 1, bufs, 2, &p, sizeof(p));
    }
    return 0;
}

struct RadAceOrthoParams { int rows; int h; int max_init_rows; float ortho_eps; int use_ortho; int use_init_state; };
struct RadAceRefinerParams { int audio_start; int audio_len; int seq; int q_stride; int n_heads; int head_dim; int n_keys; float scale; int reverse; };
struct RadAceConvSmallParams { int cin; int cout; int hin; int win; int kh; int kw; int pad; int has_bias; };
struct RadAceBnTransParams { int t_frames; int c_2d; int f_dim; };

int rad_ace_orthoinj(hipStream_t s, float* x, float* write, const float* init_state, const float* scale, const float* decay, const int* d_pos, int rows, int h, int max_init_rows, float ortho_eps, int use_ortho, int use_init_state) {
    if (rows > 0 && h > 0) {
        const void* bufs[6] = {x, write, init_state ? init_state : x, scale ? scale : decay, decay, d_pos};
        RadAceOrthoParams p{rows, h, max_init_rows, ortho_eps, use_ortho, use_init_state};
        rad_mtl_dispatch(s, "mtl_rad_ace_orthoinj", (uint32_t)rows, 1, 1, 256, 1, 1, bufs, 6, &p, sizeof(p));
    }
    return 0;
}

int rad_ace_refiner_sdpa_add(hipStream_t s, float* dst_proj, const float* q_buf, const float* rf_key, const float* rf_val, int audio_start, int audio_len, int seq, int q_stride, int n_heads, int head_dim, int n_keys, float scale, int reverse) {
    if (audio_len > 0 && n_heads > 0 && n_keys > 0) {
        const void* bufs[4] = {dst_proj, q_buf, rf_key, rf_val};
        RadAceRefinerParams p{audio_start, audio_len, seq, q_stride, n_heads, head_dim, n_keys, scale, reverse};
        rad_mtl_dispatch(s, "mtl_rad_ace_refiner_sdpa_add", (uint32_t)n_heads, (uint32_t)audio_len, 1, 256, 1, 1, bufs, 4, &p, sizeof(p));
    }
    return 0;
}

int rad_ace_conv2d_small_cout(hipStream_t s, const float* x, const float* weight, const float* bias, float* y, int cin, int cout, int hin, int win, int kh, int kw, int pad) {
    if (g_vae_amax_tag == y) g_vae_amax_tag = nullptr;
    if (cout > 0 && cout <= 8 && hin > 0 && win > 0 && kh <= 7 && kw <= 7) {
        const void* bufs[4] = {x, weight, bias ? bias : weight, y};
        RadAceConvSmallParams p{cin, cout, hin, win, kh, kw, pad, bias != nullptr ? 1 : 0};
        rad_mtl_dispatch(s, "mtl_rad_ace_conv2d_small_cout", (uint32_t)((win + 15) / 16), (uint32_t)((hin + 15) / 16), 1, 16, 16, 1, bufs, 4, &p, sizeof(p));
        return 0;
    }
    return rad_vae_conv2d(s, x, weight, bias, y, cin, cout, hin, win, hin, win, kh, kw, 1, pad);
}

int rad_ace_conv2d(hipStream_t s, const float* x, const float* weight, const float* bias, float* y, int cin, int cout, int hin, int win, int hout, int wout, int kh, int kw, int stride, int pad) {
    static int ace_use_i8 = (getenv("RAD_ACE_W8A8") != nullptr && strcmp(getenv("RAD_ACE_W8A8"), "1") == 0) ? 1 : 0;
    return rad_vae_conv2d_impl(s, x, weight, bias, y, cin, cout, hin, win, hout, wout, kh, kw, stride, pad, ace_use_i8);
}

int rad_ace_bn_add_transpose(hipStream_t s, const float* h2, const float* sc, float* out, int t_frames, int c_2d, int f_dim) {
    if (g_vae_amax_tag == out) g_vae_amax_tag = nullptr;
    size_t tot = (size_t)t_frames * (size_t)c_2d * (size_t)f_dim;
    if (tot > 0) {
        const void* bufs[3] = {h2, sc, out};
        RadAceBnTransParams p{t_frames, c_2d, f_dim};
        rad_mtl_dispatch(s, "mtl_rad_ace_bn_add_transpose", (uint32_t)((tot + 255u) / 256u), 1, 1, 256, 1, 1, bufs, 3, &p, sizeof(p));
    }
    return 0;
}

struct AudioTCParamsHost { int t; int c; int p0; int p1; };
struct AudioIm2ColParamsHost { int t; int c_in; int k; int dilation; };
struct AudioRopeParamsHost { int t; int n_head; int dh; float theta; };
struct AudioSwaParamsHost { int t; int n_head; int dh; int window; };
struct AudioConvOutParamsHost { int t; int c; int k; float bias; };
struct AudioHaruConvParamsHost { int c_in; int t_in; int c_out; int t_out; int k; int stride; };

int rad_mtl_audio_snake_beta(hipStream_t s, const float* x, const float* a, const float* ib, float* y, int t, int c) {
    size_t tot = (size_t)t * (size_t)c;
    if (tot > 0) {
        const void* bufs[4] = {x, a, ib, y};
        AudioTCParamsHost p{t, c, 0, 0};
        rad_mtl_dispatch(s, "mtl_audio_snake_beta", (uint32_t)((tot + 255u) / 256u), 1, 1, 256, 1, 1, bufs, 4, &p, sizeof(p));
    }
    return 0;
}

int rad_mtl_audio_causal_im2col(hipStream_t s, const float* x, float* col, int t, int c_in, int k, int dilation) {
    size_t tot = (size_t)t * (size_t)k * (size_t)c_in;
    if (tot > 0) {
        const void* bufs[2] = {x, col};
        AudioIm2ColParamsHost p{t, c_in, k, dilation};
        rad_mtl_dispatch(s, "mtl_audio_causal_im2col", (uint32_t)((tot + 255u) / 256u), 1, 1, 256, 1, 1, bufs, 2, &p, sizeof(p));
    }
    return 0;
}

int rad_mtl_audio_bias_add(hipStream_t s, float* x, const float* bias, int t, int c, int act_mode) {
    size_t tot = (size_t)t * (size_t)c;
    if (tot > 0) {
        const void* bufs[2] = {x, bias ? bias : x};
        AudioTCParamsHost p{t, c, bias != nullptr ? 1 : 0, act_mode};
        rad_mtl_dispatch(s, "mtl_audio_bias_add", (uint32_t)((tot + 255u) / 256u), 1, 1, 256, 1, 1, bufs, 2, &p, sizeof(p));
    }
    return 0;
}

int rad_mtl_audio_res_scale_add(hipStream_t s, float* dst, const float* src, const float* scale, int t, int c) {
    size_t tot = (size_t)t * (size_t)c;
    if (tot > 0) {
        const void* bufs[3] = {dst, src, scale ? scale : src};
        AudioTCParamsHost p{t, c, scale != nullptr ? 1 : 0, 0};
        rad_mtl_dispatch(s, "mtl_audio_res_scale_add", (uint32_t)((tot + 255u) / 256u), 1, 1, 256, 1, 1, bufs, 3, &p, sizeof(p));
    }
    return 0;
}

int rad_mtl_audio_swiglu(hipStream_t s, const float* gu, float* act, int t, int d) {
    size_t tot = (size_t)t * (size_t)d;
    if (tot > 0) {
        const void* bufs[2] = {gu, act};
        AudioTCParamsHost p{t, d, 0, 0};
        rad_mtl_dispatch(s, "mtl_audio_swiglu", (uint32_t)((tot + 255u) / 256u), 1, 1, 256, 1, 1, bufs, 2, &p, sizeof(p));
    }
    return 0;
}

int rad_mtl_audio_qkv_rope_split(hipStream_t s, const float* qkv, float* q, float* k, float* v, int t, int n_head, int dh, float theta) {
    size_t tot = (size_t)t * (size_t)n_head * (size_t)(dh >> 1);
    if (tot > 0) {
        const void* bufs[4] = {qkv, q, k, v};
        AudioRopeParamsHost p{t, n_head, dh, theta};
        rad_mtl_dispatch(s, "mtl_audio_qkv_rope_split", (uint32_t)((tot + 255u) / 256u), 1, 1, 256, 1, 1, bufs, 4, &p, sizeof(p));
    }
    return 0;
}

int rad_mtl_audio_causal_swa_attn(hipStream_t s, const float* q, const float* k, const float* v, float* out, int t, int n_head, int dh, int window) {
    if (t > 0 && n_head > 0 && dh > 0 && dh <= 256) {
        uint32_t tpg = (uint32_t)(((dh + 31) / 32) * 32);
        const void* bufs[4] = {q, k, v, out};
        AudioSwaParamsHost p{t, n_head, dh, window};
        rad_mtl_dispatch(s, "mtl_audio_causal_swa_attn", (uint32_t)n_head, (uint32_t)t, 1, tpg, 1, 1, bufs, 4, &p, sizeof(p));
    }
    return 0;
}

int rad_mtl_audio_causal_dw_conv1d(hipStream_t s, const float* x, const float* w_kc, const float* b, float* out, int t, int c, int k) {
    size_t tot = (size_t)t * (size_t)c;
    if (tot > 0) {
        const void* bufs[4] = {x, w_kc, b, out};
        AudioTCParamsHost p{t, c, k, 0};
        rad_mtl_dispatch(s, "mtl_audio_causal_dw_conv1d", (uint32_t)((tot + 255u) / 256u), 1, 1, 256, 1, 1, bufs, 4, &p, sizeof(p));
    }
    return 0;
}

int rad_mtl_audio_up_overlap_add(hipStream_t s, const float* ya, const float* yb, float* out, int t_in, int rc) {
    size_t tot = (size_t)t_in * (size_t)rc;
    if (tot > 0) {
        const void* bufs[3] = {ya, yb, out};
        AudioTCParamsHost p{t_in, rc, 0, 0};
        rad_mtl_dispatch(s, "mtl_audio_up_overlap_add", (uint32_t)((tot + 255u) / 256u), 1, 1, 256, 1, 1, bufs, 3, &p, sizeof(p));
    }
    return 0;
}

int rad_mtl_audio_conv_out_tanh(hipStream_t s, const float* x, const float* w_ck, float bias, float* wav, int t, int c, int k) {
    if (t > 0) {
        const void* bufs[3] = {x, w_ck, wav};
        AudioConvOutParamsHost p{t, c, k, bias};
        rad_mtl_dispatch(s, "mtl_audio_conv_out_tanh", (uint32_t)((t + 255) / 256), 1, 1, 256, 1, 1, bufs, 3, &p, sizeof(p));
    }
    return 0;
}

int rad_mtl_audio_haru_conv1d_ct(hipStream_t s, const float* x, const float* w, const float* b, float* out, int c_in, int t_in, int c_out, int k, int stride) {
    int t_out = (t_in + stride - 1) / stride;
    size_t tot = (size_t)c_out * (size_t)t_out;
    if (tot > 0) {
        const void* bufs[4] = {x, w, b, out};
        AudioHaruConvParamsHost p{c_in, t_in, c_out, t_out, k, stride};
        rad_mtl_dispatch(s, "mtl_audio_haru_conv1d_ct", (uint32_t)((tot + 255u) / 256u), 1, 1, 256, 1, 1, bufs, 4, &p, sizeof(p));
    }
    return 0;
}

int rad_mtl_audio_haru_conv_tr1d_ct(hipStream_t s, const float* x, const float* w, const float* b, float* out, int c_in, int t_in, int c_out, int k, int stride) {
    int t_out = t_in * stride;
    size_t tot = (size_t)c_out * (size_t)t_out;
    if (tot > 0) {
        const void* bufs[4] = {x, w, b, out};
        AudioHaruConvParamsHost p{c_in, t_in, c_out, t_out, k, stride};
        rad_mtl_dispatch(s, "mtl_audio_haru_conv_tr1d_ct", (uint32_t)((tot + 255u) / 256u), 1, 1, 256, 1, 1, bufs, 4, &p, sizeof(p));
    }
    return 0;
}

int rad_mtl_audio_haru_convnext_dw_ct(hipStream_t s, const float* x, float* inv_rms, const float* norm_w, const float* conv_w, const float* conv_b, const float* gamma, float* out, int c, int len, int k) {
    if (c > 0 && len > 0) {
        const void* rbufs[2] = {x, inv_rms};
        AudioTCParamsHost rp{len, c, 0, 0};
        rad_mtl_dispatch(s, "mtl_audio_haru_inv_rms_ct", (uint32_t)len, 1, 1, 256, 1, 1, rbufs, 2, &rp, sizeof(rp));
        size_t tot = (size_t)c * (size_t)len;
        const void* dbufs[7] = {x, inv_rms, norm_w, conv_w, conv_b, gamma, out};
        AudioTCParamsHost dp{len, c, k, 0};
        rad_mtl_dispatch(s, "mtl_audio_haru_convnext_dw_ct", (uint32_t)((tot + 255u) / 256u), 1, 1, 256, 1, 1, dbufs, 7, &dp, sizeof(dp));
    }
    return 0;
}

int rad_mtl_audio_haru_ct_rmsnorm_to_tc(hipStream_t s, const float* x_ct, const float* norm_w, float* out_tc, int c, int len) {
    if (c > 0 && len > 0) {
        const void* bufs[3] = {x_ct, norm_w, out_tc};
        AudioTCParamsHost p{len, c, 0, 0};
        rad_mtl_dispatch(s, "mtl_audio_haru_ct_rmsnorm_to_tc", (uint32_t)len, 1, 1, 256, 1, 1, bufs, 3, &p, sizeof(p));
    }
    return 0;
}

int rad_mtl_audio_haru_tc_scale_add_to_ct(hipStream_t s, float* x_ct, const float* h_tc, const float* gamma, int c, int len) {
    size_t tot = (size_t)c * (size_t)len;
    if (tot > 0) {
        const void* bufs[3] = {x_ct, h_tc, gamma};
        AudioTCParamsHost p{len, c, 0, 0};
        rad_mtl_dispatch(s, "mtl_audio_haru_tc_scale_add_to_ct", (uint32_t)((tot + 255u) / 256u), 1, 1, 256, 1, 1, bufs, 3, &p, sizeof(p));
    }
    return 0;
}

int rad_mtl_audio_haru_ct_to_tc(hipStream_t s, const float* x_ct, float* out_tc, int c, int len) {
    size_t tot = (size_t)c * (size_t)len;
    if (tot > 0) {
        const void* bufs[2] = {x_ct, out_tc};
        AudioTCParamsHost p{len, c, 0, 0};
        rad_mtl_dispatch(s, "mtl_audio_haru_ct_to_tc", (uint32_t)((tot + 255u) / 256u), 1, 1, 256, 1, 1, bufs, 2, &p, sizeof(p));
    }
    return 0;
}

int rad_mtl_audio_haru_up_col_to_ct(hipStream_t s, const float* cols, const float* b, float* out_ct, int t_in, int c_out, int k, int stride) {
    int t_out = t_in * stride;
    size_t tot = (size_t)c_out * (size_t)t_out;
    if (tot > 0) {
        const void* bufs[3] = {cols, b, out_ct};
        AudioHaruConvParamsHost p{0, t_in, c_out, t_out, k, stride};
        rad_mtl_dispatch(s, "mtl_audio_haru_up_col_to_ct", (uint32_t)((tot + 255u) / 256u), 1, 1, 256, 1, 1, bufs, 3, &p, sizeof(p));
    }
    return 0;
}
}
