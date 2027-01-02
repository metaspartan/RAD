#import "rad_metal_rt.h"
#import "rad_ane.h"
#include <stdint.h>
#include <stddef.h>
#include <stdlib.h>
#include <string.h>
#include <unordered_map>
#include <unordered_set>

struct ConvQ4Params { uint64_t n_rows; int nblk; };
struct Bf16F32Params { uint64_t n; };
struct QuantQ8Params { int k; int B; };
struct EmbedParams { int n_embd; int has_norm; int B; };
struct RmsNormParams { int n; int B; int has_w; float eps; };
struct MixBatchParams { int n_blocks; int max_B; int n_embd; int n_queries; int has_w0; int has_w1; int has_w2; float eps; };
struct LoopCtrlParams { int n_embd; int rank; int max_B; int B; int has_nw; float eps; };
struct ShortConvParams { int n_channels; int n_heads_dyn; int has_dyn; };
struct ShortConvResBatchParams { int n_embd; int B; int has_snap; int has_block_dst; int clear_raw; };
struct ShortConvResMultiParams { int n_embd; int n_users; int K; int has_snap; int has_block_dst; int clear_raw; };
struct VecNParams { int n; };
struct SoftcapParams { float cap; int vocab_padded; int n_unpadded; int B; };
struct GemmParams { int n; int k; int B; float scale; };
struct QkvrgParams { int k; int q_dim; int kv_dim; int r_dim; int n_head; int dyn_dim; int B; int is_q4; };
struct WoConvResParams { int n_embd; int q_dim; int B; int is_q4; int has_snap; int has_block_dst; };
struct QkvrPostParams { int is_swa; int n_head; int n_head_kv; int dh; int d_rel; float qk_thresh; float rel_thresh; float log_floor; float log_alpha; };
struct KvStoreF16Params { int max_ctx; int n_head_kv; int dh; int is_swa; };
struct KvConvStoreParams {
    int B; int n_users; int K_len; int is_swa; int n_head; int n_head_kv; int dh; int d_rel;
    int max_ctx; int has_dyn; int has_snap; int is_q8kv; int is_multi;
    float qk_thresh; float rel_thresh; float log_floor; float log_alpha;
};
struct AttnUniParams {
    int n_head; int n_head_kv; int dh; int d_rel; int rel_extent; int swa_window;
    int is_swa; int max_ctx; int B; int has_gate; int is_q8kv; int out_q8; int is_multi;
};
struct AttnSplitKParams {
    int n_head; int n_head_kv; int dh; int d_rel; int rel_extent; int swa_window;
    int is_swa; int max_ctx; int B; int has_gate; int is_q8kv; int out_q8; int n_splits;
};
struct NaxAttnSplitKParams {
    int n_head; int n_head_kv; int dh; int d_rel; int rel_extent; int swa_window;
    int is_swa; int max_ctx; int B; int has_gate; int is_q8kv; int out_q8; int n_splits;
    int is_tree;
};
struct MoeRouterParams { int n_expert; int k_dim; int n_used; int B; int has_bias; int has_scales; float route_scale; };
struct MoeGuParams { int n_ff; int k; int n_used; int B; int has_scales; int to_q8; int fmt; float beta; float lb; };
struct MoeDnParams { int n_embd; int n_ff; int n_used; int B; int has_scales; int has_conv; int fmt; int use_slots; };
struct MoeSlotRedParams { int n_embd; int n_used; int B; int add_mode; };
struct MoeSlotConvTreeParams { int n_embd; int n_used; int B; int has_snap; int has_block_dst; };
struct NaxF16CastParams { uint64_t n; };
struct NaxMoeGatherF16Params { int n_routes; int k; };
struct NaxLoopNormF16Params { int n_embd; int max_B; int B; };
struct TreeCompactParams { int pos0; int max_ctx; int n_head_kv; int dh; int is_swa; int is_q8kv; int n_acc; };

static inline uint32_t cdiv(int a, int b) { return (uint32_t)((a + b - 1) / b); }

extern "C" int hipMalloc(void** ptr, size_t size);
extern "C" int hipFree(void* ptr);
extern "C" int hipStreamSynchronize(hipStream_t s);

static void* g_loop_h3 = nullptr;
static void* g_moe_slots = nullptr;
static size_t g_moe_slots_cap = 0;
static void* g_moe_itop = nullptr;
static void* g_moe_wtop = nullptr;

struct Xf16Slot {
    const void* xq; void* xh; const float* src_f32; size_t cap;
    void* xh_alt; size_t cap_alt;
    void* xi8; size_t xi8_cap; void* sx; size_t sx_cap;
    void* ext_xi8; void* ext_sx; int i8_valid;
    void* ext_xh;
    int xh_valid; int src_k; int src_b;
};
extern "C" int rad_mtl_try_consume_adaln_i8(const float* x, int k, int b, void** out_xi8, void** out_sx);
extern "C" int rad_mtl_q8_tp_i8_prefill(hipStream_t s, const void* wtp, void* xi8, void* sx, float* y, int n, int k, int b);
extern "C" int rad_mtl_q8_soa_dispatch(hipStream_t s, const uint8_t* w, const void* xq, float* y, int n, int k, int b); extern "C" int rad_mtl_nonnax_f16_gemm(hipStream_t s, const uint8_t* w, const void* xq, float* y, int n, int k, int b, int is_q8);
extern "C" int rad_mtl_ane_q4_linear_try(hipStream_t s, const uint8_t* w, const void* xq, const float* xf32, float* y, int n, int k, int b);
extern "C" int rad_mtl_nax_gemv_q4_tp_b1(hipStream_t s, const uint8_t* w, const void* xq, float* y, int n, int k);
extern "C" int rad_mtl_nax_gemv_q4_tp_b4(hipStream_t s, const uint8_t* w, const void* xh, float* y, int n, int k, int b);
extern "C" void rad_mtl_prepack_q6_lm_head(const uint8_t* w, int n, int k);
extern "C" int rad_mtl_try_q6_lm_head(hipStream_t s, const uint8_t* w, const void* xq, void* xh, float* y, int n, int k, int b);
extern "C" int rad_mtl_try_moe_gu_w8a8(hipStream_t s, const uint8_t* w, const float* scales, const void* xq, const float* xf32, void* xh, const int* exp_counts, const int* exp_offsets, const int* tok_sorted, void* act_sorted, int n_ff, int k, int n_used, float beta, float lb, int b);
extern "C" int rad_mtl_try_moe_dn_w8a8(hipStream_t s, const uint8_t* w, const void* act_f16, const int* exp_counts, const int* exp_offsets, const int* tok_sorted, const int* slot_sorted, const float* wt_sorted, float* y_slots, int n_embd, int n_ff, int n_used, int b);
extern "C" int rad_mtl_moe_dn_b1_tp_sp2(hipStream_t s, const uint8_t* w, const float* scales, const void* act_in, const int* itop, const float* wtop, const float* conv_w, float* hist, const float* ffn_inp, float* out, int n_embd, int n_ff, int n_used, int has_conv);
static Xf16Slot g_xf16_slots[16] = {};
static int g_xf16_next = 0;
static void* g_tmp_xh = nullptr;
static size_t g_tmp_xh_cap = 0;
static void* g_tmp_wh = nullptr;
static size_t g_tmp_wh_cap = 0;
static void* g_tmp_sw = nullptr;
static size_t g_tmp_sw_cap = 0;
static int g_flux_i8_mode = -1;
static const void* g_flux_f16_tag = nullptr;
static int g_flux_f16_out_disable = 0;
static int g_prefill_i8_mode = -1;
struct Q4I8Entry { void* wi8; void* sw; size_t bytes; };
static std::unordered_map<const void*, Q4I8Entry> g_q4_to_i8_cache;
static size_t g_q4_to_i8_bytes = 0;
static size_t q4_i8_cache_cap() {
    size_t t = (size_t)[[NSProcessInfo processInfo] physicalMemory];
    return (t >= (96ULL << 30)) ? (48ULL << 30) : ((t >= (48ULL << 30)) ? (20ULL << 30) : (10ULL << 30));
}
static int prefill_i8_enabled() {
    if (g_prefill_i8_mode < 0) {
        const char* e = getenv("RAD_PREFILL_I8");
        g_prefill_i8_mode = (e && strcmp(e, "0") == 0) ? 0 : 1;
    }
    return g_prefill_i8_mode;
}
static bool get_cached_q4_i8(hipStream_t s, const uint8_t* w, int n, int k, void*& out_wi8, void*& out_sw) {
    auto it = g_q4_to_i8_cache.find(w);
    if (it != g_q4_to_i8_cache.end()) {
        out_wi8 = it->second.wi8;
        out_sw = it->second.sw;
        return true;
    }
    size_t n_pad = (size_t)((n + 127) & ~127);
    size_t wi8_bytes = n_pad * (size_t)k;
    size_t sw_bytes = n_pad * 4u;
    if (g_q4_to_i8_bytes + wi8_bytes + sw_bytes <= q4_i8_cache_cap()) {
        void* wi8 = nullptr;
        void* sw = nullptr;
        if (hipMalloc(&wi8, wi8_bytes) == 0 && hipMalloc(&sw, sw_bytes) == 0) {
            GemmParams qp{n, k, 1, 1.0f};
            const void* qwbufs[3] = {w, wi8, sw};
            rad_mtl_dispatch_cache(s, "mtl_nax_q4_0_tp_dequant_i8", cdiv(n, 32), 1, 1, 128, 1, 1, qwbufs, 3, &qp, sizeof(qp));
            g_q4_to_i8_cache.emplace(w, Q4I8Entry{wi8, sw, wi8_bytes + sw_bytes});
            g_q4_to_i8_bytes += wi8_bytes + sw_bytes;
            out_wi8 = wi8;
            out_sw = sw;
            return true;
        }
        if (wi8) hipFree(wi8);
        if (sw) hipFree(sw);
    }
    return false;
}
static void* g_router_part = nullptr;
static size_t g_router_part_cap = 0;
static const void* g_router_part_tag = nullptr;
static int g_router_part_ns = 0;
static void* g_attn_q_h16 = nullptr;
static size_t g_attn_q_h16_cap = 0;
static const void* g_attn_q_h16_tag = nullptr;
static void* g_loop_xh = nullptr;
static size_t g_loop_xh_cap = 0;
static void* g_loop_part = nullptr;
static size_t g_loop_part_cap = 0;
static void* g_moe_x_f16 = nullptr;
static size_t g_moe_x_f16_cap = 0;
static void* g_moe_act_f16 = nullptr;
static size_t g_moe_act_f16_cap = 0;
static const void* g_moe_act_f16_tag = nullptr;
static std::unordered_set<const void*> g_tp_q4;
static std::unordered_set<const void*> g_tp_nvfp4;
static std::unordered_map<const void*, void*> g_f32_to_f16_cache;
static std::unordered_map<const void*, void*> g_bf16_to_f16_cache;
static std::unordered_map<const void*, void*> g_q8_to_tp_cache;
static void* get_cached_q8_tp(const uint8_t* w, int n, int k) {
    auto it = g_q8_to_tp_cache.find(w);
    if (it != g_q8_to_tp_cache.end()) return it->second;
    int nblk = k >> 5;
    size_t n_tiles = (size_t)(n >> 5);
    size_t bytes = n_tiles * (size_t)nblk * 1088u;
    void* dst = nullptr;
    hipMalloc(&dst, bytes);
    ConvQ4Params p{(uint64_t)n, nblk};
    uint64_t tot = (uint64_t)n * (uint64_t)nblk;
    const void* bufs[2] = {w, dst};
    rad_mtl_dispatch_cache(nullptr, "mtl_nax_q8_0_pack_tp", (uint32_t)((tot + 255u) / 256u), 1, 1, 256, 1, 1, bufs, 2, &p, sizeof(p));
    hipStreamSynchronize(nullptr);
    g_q8_to_tp_cache[w] = dst;
    return dst;
}
extern "C" void rad_bridge_prepack_q8(const uint8_t* w, int n, int k) {
    if (rad_mtl_has_nax() && (n & 31) == 0 && (k & 31) == 0 && n >= 32) {
        if (n >= 100000) rad_mtl_prepack_q6_lm_head(w, n, k);
        else (void)get_cached_q8_tp(w, n, k);
    }
}
static void* get_cached_w_f16(const float* w, size_t n_elems) {
    auto it = g_f32_to_f16_cache.find(w);
    if (it != g_f32_to_f16_cache.end()) return it->second;
    void* wh = nullptr; hipMalloc(&wh, n_elems * 2u);
    NaxF16CastParams cpw{(uint64_t)n_elems}; const void* bw[2] = {w, wh};
    rad_mtl_dispatch_cache(nullptr, rad_mtl_has_nax() ? "mtl_nax_f32_to_f16" : "mtl_rad_f32_to_f16", (uint32_t)((n_elems + 1023u) / 1024u), 1, 1, 256, 1, 1, bw, 2, &cpw, sizeof(cpw));
    hipStreamSynchronize(nullptr); g_f32_to_f16_cache[w] = wh; return wh;
}
static void* get_cached_bf16_w_f16(const uint16_t* w, size_t n_elems) {
    auto it = g_bf16_to_f16_cache.find(w);
    if (it != g_bf16_to_f16_cache.end()) return it->second;
    void* wh = nullptr; hipMalloc(&wh, n_elems * 2u);
    NaxF16CastParams cpw{(uint64_t)n_elems}; const void* bw[2] = {w, wh};
    rad_mtl_dispatch_cache(nullptr, "mtl_nax_bf16_to_f16", (uint32_t)((n_elems + 1023u) / 1024u), 1, 1, 256, 1, 1, bw, 2, &cpw, sizeof(cpw));
    hipStreamSynchronize(nullptr); g_bf16_to_f16_cache[w] = wh; return wh;
}
extern "C" void* rad_mtl_cached_w_f16(const float* w, size_t n_elems) { return get_cached_w_f16(w, n_elems); }
extern "C" void* rad_mtl_cached_bf16_w_f16(const uint16_t* w, size_t n_elems) { return get_cached_bf16_w_f16(w, n_elems); }
static void *g_attn_sk_m = nullptr, *g_attn_sk_l = nullptr, *g_attn_sk_o = nullptr;
static size_t g_attn_sk_cap = 0;

static void ensure_attn_splitk(int b, int n_head, int n_splits) {
    size_t n = (size_t)b * (size_t)n_head * (size_t)n_splits;
    if (n > g_attn_sk_cap) {
        size_t alloc = n < (32ULL * 32ULL * 32ULL) ? (32ULL * 32ULL * 32ULL) : n;
        hipMalloc(&g_attn_sk_m, alloc * 4u); hipMalloc(&g_attn_sk_l, alloc * 4u); hipMalloc(&g_attn_sk_o, alloc * 128u * 4u);
        g_attn_sk_cap = alloc;
    }
}

static void* grow_buf_min(void*& ptr, size_t& cap, size_t need, size_t floor_bytes) {
    if (need > cap) {
        size_t alloc = need < floor_bytes ? floor_bytes : need;
        hipMalloc(&ptr, alloc);
        cap = alloc;
    }
    return ptr;
}
static void* grow_buf(void*& ptr, size_t& cap, size_t need) {
    return grow_buf_min(ptr, cap, need, 0);
}
static const float* g_hc_saved_norm_f32 = nullptr;
static void* g_hc_saved_norm_h = nullptr;

extern "C" void rad_mtl_save_hc_norm_h(const float* f32_ptr, void* h_ptr) {
    g_hc_saved_norm_f32 = f32_ptr;
    g_hc_saved_norm_h = h_ptr;
}

static void* alloc_xf16_slot(const void* xq, size_t need) {
    constexpr size_t kXf16Floor = 1728ULL * 8192ULL * 2ULL;
    for (int i = 0; i < 16; ++i) {
        if (g_xf16_slots[i].xq == xq) {
            g_xf16_slots[i].src_f32 = nullptr; g_xf16_slots[i].ext_xi8 = nullptr; g_xf16_slots[i].ext_sx = nullptr; g_xf16_slots[i].ext_xh = nullptr; g_xf16_slots[i].i8_valid = 0; g_xf16_slots[i].xh_valid = 0; g_xf16_slots[i].src_k = 0; g_xf16_slots[i].src_b = 0;
            void* ret = grow_buf_min(g_xf16_slots[i].xh, g_xf16_slots[i].cap, need, kXf16Floor);
            if (need > 64u && ret == g_hc_saved_norm_h) { g_hc_saved_norm_f32 = nullptr; g_hc_saved_norm_h = nullptr; }
            return ret;
        }
    }
    int idx = g_xf16_next;
    g_xf16_next = (g_xf16_next + 1) & 15;
    g_xf16_slots[idx].xq = xq; g_xf16_slots[idx].src_f32 = nullptr; g_xf16_slots[idx].ext_xi8 = nullptr; g_xf16_slots[idx].ext_sx = nullptr; g_xf16_slots[idx].ext_xh = nullptr; g_xf16_slots[idx].i8_valid = 0; g_xf16_slots[idx].xh_valid = 0; g_xf16_slots[idx].src_k = 0; g_xf16_slots[idx].src_b = 0;
    void* ret = grow_buf_min(g_xf16_slots[idx].xh, g_xf16_slots[idx].cap, need, kXf16Floor);
    if (need > 64u && ret == g_hc_saved_norm_h) { g_hc_saved_norm_f32 = nullptr; g_hc_saved_norm_h = nullptr; }
    return ret;
}
static Xf16Slot* find_xf16_slot_entry(const void* xq) {
    for (int i = 0; i < 16; ++i) {
        if (g_xf16_slots[i].xq == xq && g_xf16_slots[i].xh) return &g_xf16_slots[i];
    }
    return nullptr;
}
extern "C" void rad_mtl_set_flux_i8(int v) { g_flux_i8_mode = v; }
extern "C" int rad_mtl_get_flux_i8(void) { return g_flux_i8_mode; }
extern "C" void rad_mtl_set_flux_f16_tag(const void* ptr) { g_flux_f16_tag = ptr; }
extern "C" void rad_mtl_set_flux_f16_out_disable(int v) { g_flux_f16_out_disable = v; }
extern "C" int rad_mtl_flux_f16_out_disabled() { return g_flux_f16_out_disable; }
extern "C" int rad_mtl_peek_flux_f16_tag(const void* ptr) {
    return (g_flux_f16_tag != nullptr && g_flux_f16_tag == ptr) ? 1 : 0;
}
static const void* g_expect_f16_bufs[8] = {};
static const void* g_active_f16_bufs[16] = {};

extern "C" void rad_mtl_expect_f16_out(const void* dst) {
    if (!dst) {
        for (int i = 0; i < 8; ++i) g_expect_f16_bufs[i] = nullptr;
        return;
    }
    for (int i = 0; i < 8; ++i) {
        if (g_expect_f16_bufs[i] == dst) return;
    }
    for (int i = 0; i < 8; ++i) {
        if (g_expect_f16_bufs[i] == nullptr) { g_expect_f16_bufs[i] = dst; return; }
    }
    g_expect_f16_bufs[0] = dst;
}
extern "C" int rad_mtl_try_claim_expect_f16(const void* dst) {
    if (!dst) return 0;
    for (int i = 0; i < 8; ++i) {
        if (g_expect_f16_bufs[i] == dst) {
            g_expect_f16_bufs[i] = nullptr;
            return 1;
        }
    }
    return 0;
}
extern "C" void rad_mtl_mark_f16_out(const void* ptr) {
    if (!ptr) return;
    for (int i = 0; i < 16; ++i) {
        if (g_active_f16_bufs[i] == ptr) return;
    }
    for (int i = 0; i < 16; ++i) {
        if (g_active_f16_bufs[i] == nullptr) { g_active_f16_bufs[i] = ptr; return; }
    }
    g_active_f16_bufs[0] = ptr;
}
extern "C" void rad_mtl_clear_f16_out(const void* ptr) {
    if (!ptr) return;
    for (int i = 0; i < 16; ++i) {
        if (g_active_f16_bufs[i] == ptr) g_active_f16_bufs[i] = nullptr;
    }
}
extern "C" int rad_mtl_consume_f16_out(const void* ptr) {
    if (!ptr) return 0;
    for (int i = 0; i < 16; ++i) {
        if (g_active_f16_bufs[i] == ptr) {
            g_active_f16_bufs[i] = nullptr;
            return 1;
        }
    }
    return 0;
}
extern "C" int rad_mtl_peek_f16_out(const void* ptr) {
    if (!ptr) return 0;
    for (int i = 0; i < 16; ++i) {
        if (g_active_f16_bufs[i] == ptr) return 1;
    }
    return 0;
}
extern "C" int rad_mtl_consume_flux_f16_tag(const void* ptr) {
    if (g_flux_f16_tag != nullptr && g_flux_f16_tag == ptr) { g_flux_f16_tag = nullptr; return 1; }
    return 0;
}
extern "C" int rad_mtl_prefill_i8_enabled(void) { return prefill_i8_enabled(); }
extern "C" int rad_mtl_alloc_xf16_i8_slot(const void* xq, int k, int b, void** out_xi8, void** out_sx) {
    alloc_xf16_slot(xq, 64u);
    Xf16Slot* slot = find_xf16_slot_entry(xq);
    if (!slot) return 0;
    size_t m_pad = (size_t)((b + 127) & ~127);
    void* xi8 = grow_buf(slot->xi8, slot->xi8_cap, m_pad * (size_t)k);
    void* sx = grow_buf(slot->sx, slot->sx_cap, m_pad * 4u);
    slot->i8_valid = 1;
    *out_xi8 = xi8; *out_sx = sx;
    return 1;
}
extern "C" int rad_mtl_alloc_xf16_i8_slot_f32(const void* xq, const float* x, int k, int b, void** out_xi8, void** out_sx) {
    if (!rad_mtl_alloc_xf16_i8_slot(xq, k, b, out_xi8, out_sx)) return 0;
    Xf16Slot* slot = find_xf16_slot_entry(xq);
    if (slot) { slot->src_f32 = x; slot->src_k = k; slot->src_b = b; }
    return 1;
}
static const void* g_pre_i8_f32_tag = nullptr;
static void* g_pre_i8_buf = nullptr;
static size_t g_pre_i8_cap = 0;
static void* g_pre_sx_buf = nullptr;
static size_t g_pre_sx_cap = 0;
static int g_pre_i8_k = 0;
static int g_pre_i8_b = 0;
static const void* g_pre_f16_f32_tag = nullptr;
static void* g_pre_f16_buf = nullptr;
static size_t g_pre_f16_cap = 0;
static int g_pre_f16_k = 0;
static int g_pre_f16_b = 0;

extern "C" int rad_mtl_alloc_pre_f16(const float* f32_tag, int k, int b, void** out_xh) {
    if (!rad_mtl_has_nax() || !f32_tag || b < 2 || (k & 31) != 0) return 0;
    size_t need = (size_t)(b + 64) * (size_t)k * 2u;
    void* xh = grow_buf(g_pre_f16_buf, g_pre_f16_cap, need);
    if (!xh) return 0;
    g_pre_f16_f32_tag = f32_tag;
    g_pre_f16_k = k;
    g_pre_f16_b = b;
    *out_xh = xh;
    return 1;
}

extern "C" int rad_mtl_alloc_pre_i8(const float* f32_tag, int k, int b, void** out_xi8, void** out_sx) {
    if (!rad_mtl_has_nax() || !f32_tag || b < 2 || (k & 63) != 0) return 0;
    size_t m_pad = (size_t)((b + 127) & ~127);
    void* xi8 = grow_buf(g_pre_i8_buf, g_pre_i8_cap, m_pad * (size_t)k);
    void* sx = grow_buf(g_pre_sx_buf, g_pre_sx_cap, m_pad * 4u);
    if (!xi8 || !sx) return 0;
    g_pre_i8_f32_tag = f32_tag;
    g_pre_i8_k = k;
    g_pre_i8_b = b;
    *out_xi8 = xi8;
    *out_sx = sx;
    return 1;
}
extern "C" int rad_mtl_ensure_xf16_i8_slot(hipStream_t s, const void* xq, int k, int b, void** out_xi8, void** out_sx) {
    Xf16Slot* slot = find_xf16_slot_entry(xq);
    if (!slot) return 0;
    if (slot->i8_valid) {
        *out_xi8 = slot->ext_xi8 ? slot->ext_xi8 : slot->xi8;
        *out_sx = slot->ext_sx ? slot->ext_sx : slot->sx;
        return (*out_xi8 && *out_sx) ? 1 : 0;
    }
    void* cur_xh = slot->ext_xh ? slot->ext_xh : slot->xh;
    if (!cur_xh && !slot->src_f32) return 0;
    size_t m_pad = (size_t)((b + 127) & ~127);
    void* xi8 = grow_buf(slot->xi8, slot->xi8_cap, m_pad * (size_t)k);
    void* sx = grow_buf(slot->sx, slot->sx_cap, m_pad * 4u);
    if (!xi8 || !sx) return 0;
    GemmParams qp{0, k, b, 1.0f};
    if (cur_xh && slot->xh_valid) {
        const void* qbufs[3] = {cur_xh, xi8, sx};
        rad_mtl_dispatch(s, "mtl_nax_f16_to_i8_row", (uint32_t)b, 1, 1, 256, 1, 1, qbufs, 3, &qp, sizeof(qp));
    } else if (slot->src_f32) {
        const void* qbufs[3] = {slot->src_f32, xi8, sx};
        rad_mtl_dispatch(s, "mtl_nax_f32_to_i8_row", (uint32_t)b, 1, 1, 256, 1, 1, qbufs, 3, &qp, sizeof(qp));
    } else {
        return 0;
    }
    slot->ext_xi8 = nullptr;
    slot->ext_sx = nullptr;
    slot->i8_valid = 1;
    *out_xi8 = xi8;
    *out_sx = sx;
    return 1;
}
extern "C" int rad_mtl_get_xf16_i8_slot(const void* xq, void** out_xi8, void** out_sx) {
    Xf16Slot* slot = find_xf16_slot_entry(xq);
    if (!slot || !slot->i8_valid) return 0;
    *out_xi8 = slot->ext_xi8 ? slot->ext_xi8 : slot->xi8;
    *out_sx = slot->ext_sx ? slot->ext_sx : slot->sx;
    return (*out_xi8 && *out_sx) ? 1 : 0;
}
static void set_xf32_slot(const void* xq, const float* x) {
    for (int i = 0; i < 16; ++i) { if (g_xf16_slots[i].xq == xq) { g_xf16_slots[i].src_f32 = x; return; } }
    int idx = g_xf16_next; g_xf16_next = (g_xf16_next + 1) & 15;
    g_xf16_slots[idx].xq = xq; g_xf16_slots[idx].src_f32 = x;
}
static const float* find_xf32_slot(const void* xq) {
    for (int i = 0; i < 16; ++i) { if (g_xf16_slots[i].xq == xq && g_xf16_slots[i].src_f32) return g_xf16_slots[i].src_f32; }
    return nullptr;
}
static void* find_xf16_slot(const void* xq) {
    for (int i = 0; i < 16; ++i) { if (g_xf16_slots[i].xq == xq && (g_xf16_slots[i].ext_xh || g_xf16_slots[i].xh)) return g_xf16_slots[i].ext_xh ? g_xf16_slots[i].ext_xh : g_xf16_slots[i].xh; }
    return nullptr;
}
extern "C" void* rad_mtl_alloc_xf16_slot(const void* xq, size_t need) {
    void* xh = alloc_xf16_slot(xq, need);
    Xf16Slot* slot = find_xf16_slot_entry(xq);
    if (slot != nullptr && xh != nullptr) slot->xh_valid = 1;
    return xh;
}
extern "C" void* rad_mtl_find_xf16_slot(const void* xq) { return find_xf16_slot(xq); }
static void* find_xf16_for_f32_exact(const float* x, int k, int b) {
    if (!x) return nullptr;
    for (int i = 0; i < 16; ++i) {
        void* h = g_xf16_slots[i].ext_xh ? g_xf16_slots[i].ext_xh : g_xf16_slots[i].xh;
        if (g_xf16_slots[i].src_f32 == x && h != nullptr && g_xf16_slots[i].xh_valid != 0 && g_xf16_slots[i].src_k == k && g_xf16_slots[i].src_b == b) {
            return h;
        }
    }
    return nullptr;
}
extern "C" void rad_mtl_invalidate_f32_slot(const float* x) {
    if (!x) return;
    if (g_hc_saved_norm_f32 == x) { g_hc_saved_norm_f32 = nullptr; g_hc_saved_norm_h = nullptr; }
    for (int i = 0; i < 16; ++i) {
        if (g_xf16_slots[i].src_f32 == x) {
            g_xf16_slots[i].src_f32 = nullptr;
            g_xf16_slots[i].ext_xh = nullptr;
            g_xf16_slots[i].xh_valid = 0;
        }
    }
}
extern "C" void* rad_mtl_find_xf16_by_f32(const float* x) {
    if (!x) return nullptr;
    for (int i = 0; i < 16; ++i) {
        void* h = g_xf16_slots[i].ext_xh ? g_xf16_slots[i].ext_xh : g_xf16_slots[i].xh;
        if (g_xf16_slots[i].src_f32 == x && h != nullptr && g_xf16_slots[i].xh_valid != 0) {
            return h;
        }
    }
    if (g_hc_saved_norm_f32 == x && g_hc_saved_norm_h != nullptr) return g_hc_saved_norm_h;
    return nullptr;
}
extern "C" int rad_mtl_is_tp_q4(const void* w) { return g_tp_q4.count(w) > 0 ? 1 : 0; }
extern "C" int rad_mtl_q8_direct_i8_prefill(hipStream_t s, const uint8_t* w, void* xi8, void* sx, float* y, int n, int k, int b);
extern "C" int rad_mtl_has_q8_direct_i8(void);
extern "C" void rad_mtl_clear_q8_direct_i8(void);
extern "C" int rad_mtl_has_tp_q4(void) {
    return (!g_tp_q4.empty() || !g_q8_to_tp_cache.empty() || rad_mtl_has_q8_direct_i8()) ? 1 : 0;
}
extern "C" void rad_mtl_invalidate_xf16(const void* xq) {
    for (int i = 0; i < 16; ++i) {
        if (g_xf16_slots[i].xq == xq) {
            g_xf16_slots[i].xq = nullptr;
            g_xf16_slots[i].src_f32 = nullptr;
            g_xf16_slots[i].ext_xh = nullptr;
            g_xf16_slots[i].xh_valid = 0;
            g_xf16_slots[i].src_k = 0;
            g_xf16_slots[i].src_b = 0;
        }
    }
}
extern "C" void* rad_mtl_alloc_xf16_for_f32(const void* xq, const float* x, int k, int b) {
    if (!rad_mtl_has_nax() || xq == nullptr || b < 2 || (k & 31) != 0) return nullptr;
    void* xh = alloc_xf16_slot(xq, (size_t)(b + 64) * (size_t)k * 2u);
    if (x != nullptr) set_xf32_slot(xq, x);
    Xf16Slot* slot = find_xf16_slot_entry(xq);
    if (slot != nullptr) { slot->xh_valid = 1; slot->src_k = k; slot->src_b = b; }
    return xh;
}
extern "C" void* rad_mtl_swap_xf16_for_f32(const void* xq, const float* expected_prev_f32, const float* new_f32, int k, int b, void** out_prev_xh) {
    *out_prev_xh = nullptr;
    if (!rad_mtl_has_nax() || xq == nullptr || b < 2 || (k & 31) != 0) return nullptr;
    Xf16Slot* slot = find_xf16_slot_entry(xq);
    if (slot != nullptr && slot->xh != nullptr && slot->src_f32 == expected_prev_f32 && !slot->i8_valid) {
        *out_prev_xh = slot->xh;
        size_t need = (size_t)(b + 64) * (size_t)k * 2u;
        constexpr size_t kXf16Floor = 1728ULL * 8192ULL * 2ULL;
        void* next_h = grow_buf_min(slot->xh_alt, slot->cap_alt, need, kXf16Floor);
        if (next_h != nullptr) {
            void* tmp_p = slot->xh; size_t tmp_c = slot->cap;
            slot->xh = slot->xh_alt; slot->cap = slot->cap_alt;
            slot->xh_alt = tmp_p; slot->cap_alt = tmp_c;
            slot->src_f32 = new_f32;
            slot->ext_xi8 = nullptr; slot->ext_sx = nullptr; slot->i8_valid = 0;
            slot->xh_valid = 1; slot->src_k = k; slot->src_b = b;
            return slot->xh;
        }
    }
    *out_prev_xh = nullptr;
    return rad_mtl_alloc_xf16_for_f32(xq, new_f32, k, b);
}
extern "C" void rad_mtl_set_xf16_from_f32(hipStream_t s, const float* x, const void* xq, int k, int b) {
    if (rad_mtl_has_nax() && x != nullptr && b >= 2 && (k & 31) == 0) {
        size_t n = (size_t)b * (size_t)k;
        void* xh = alloc_xf16_slot(xq, (size_t)(b + 64) * (size_t)k * 2u);
        set_xf32_slot(xq, x);
        Xf16Slot* slot = find_xf16_slot_entry(xq);
        if (slot != nullptr) { slot->xh_valid = 1; slot->src_k = k; slot->src_b = b; }
        NaxF16CastParams cp{(uint64_t)n};
        const void* cbufs[2] = {x, xh};
        rad_mtl_dispatch(s, "mtl_nax_f32_to_f16", (uint32_t)((n + 1023u) / 1024u), 1, 1, 256, 1, 1, cbufs, 2, &cp, sizeof(cp));
    } else {
        rad_mtl_invalidate_xf16(xq);
    }
}
extern "C" void* rad_mtl_ensure_xf16_for_xq(hipStream_t s, const void* xq, int k, int b) {
    if (!rad_mtl_has_nax() || b < 2 || (k & 31) != 0) return nullptr;
    Xf16Slot* slot = find_xf16_slot_entry(xq);
    if (slot != nullptr && slot->xh_valid != 0) {
        void* h = slot->ext_xh ? slot->ext_xh : slot->xh;
        if (h != nullptr) return h;
    }
    if (slot != nullptr) {
        constexpr size_t kXf16Floor = 1728ULL * 8192ULL * 2ULL;
        size_t need = (size_t)(b + 64) * (size_t)k * 2u;
        if (slot->src_f32 != nullptr) {
            void* xh = grow_buf_min(slot->xh, slot->cap, need, kXf16Floor);
            if (xh != nullptr) {
                if (xh == g_hc_saved_norm_h) { g_hc_saved_norm_f32 = nullptr; g_hc_saved_norm_h = nullptr; }
                size_t n = (size_t)b * (size_t)k;
                NaxF16CastParams cp{(uint64_t)n};
                const void* cbufs[2] = {slot->src_f32, xh};
                rad_mtl_dispatch(s, "mtl_nax_f32_to_f16", (uint32_t)((n + 1023u) / 1024u), 1, 1, 256, 1, 1, cbufs, 2, &cp, sizeof(cp));
                slot->ext_xh = nullptr;
                slot->xh_valid = 1;
                slot->src_k = k;
                slot->src_b = b;
                return xh;
            }
        }
        if (slot->i8_valid != 0) {
            void* xi8 = slot->ext_xi8 ? slot->ext_xi8 : slot->xi8;
            void* sx = slot->ext_sx ? slot->ext_sx : slot->sx;
            if (xi8 != nullptr && sx != nullptr) {
                void* xh = grow_buf_min(slot->xh, slot->cap, need, kXf16Floor);
                if (xh != nullptr) {
                    if (xh == g_hc_saved_norm_h) { g_hc_saved_norm_f32 = nullptr; g_hc_saved_norm_h = nullptr; }
                    GemmParams qp{0, k, b, 1.0f};
                    const void* dbufs[3] = {xi8, sx, xh};
                    rad_mtl_dispatch(s, "mtl_nax_i8_row_to_f16", (uint32_t)b, 1, 1, 256, 1, 1, dbufs, 3, &qp, sizeof(qp));
                    slot->ext_xh = nullptr;
                    slot->xh_valid = 1;
                    slot->src_k = k;
                    slot->src_b = b;
                    return xh;
                }
            }
        }
        return nullptr;
    }
    const float* xf32 = find_xf32_slot(xq);
    if (xf32 == nullptr) return nullptr;
    rad_mtl_set_xf16_from_f32(s, xf32, xq, k, b);
    return find_xf16_slot(xq);
}
extern "C" void rad_mtl_ensure_q8_for_xq(hipStream_t s, const void* xq, int k, int b) {
    if (!rad_mtl_has_nax() || b < 2 || (k & 31) != 0) return;
    const float* xf32 = find_xf32_slot(xq);
    if (xf32 == nullptr) return;
    const void* bufs[2] = {xf32, xq};
    QuantQ8Params p{k, b};
    rad_mtl_dispatch(s, "mtl_quantize_q8_1", cdiv(k >> 5, 4), (uint32_t)b, 1, 128, 1, 1, bufs, 2, &p, sizeof(p));
}
static void invalidate_xf16_slot(const void* xq) { rad_mtl_invalidate_xf16(xq); }

static float* get_loop_h3() {
    if (!g_loop_h3) hipMalloc(&g_loop_h3, 3ULL * 4096ULL * 128ULL * 4ULL);
    return reinterpret_cast<float*>(g_loop_h3);
}
static float* get_moe_slots(size_t need_bytes) {
    constexpr size_t kSlotsFloor = 4096ULL * 8ULL * 2304ULL * 4ULL;
    return reinterpret_cast<float*>(grow_buf_min(g_moe_slots, g_moe_slots_cap, need_bytes, kSlotsFloor));
}
static int* get_moe_itop() {
    if (!g_moe_itop) hipMalloc(&g_moe_itop, 4096ULL * 16ULL * 4ULL);
    return reinterpret_cast<int*>(g_moe_itop);
}
static float* get_moe_wtop() {
    if (!g_moe_wtop) hipMalloc(&g_moe_wtop, 4096ULL * 16ULL * 4ULL);
    return reinterpret_cast<float*>(g_moe_wtop);
}

static void ensure_slot_i8(hipStream_t s, Xf16Slot* slot, void* xh, int k, int b, void*& xi8_p, void*& sx_p) {
    if (!slot->i8_valid) {
        size_t m_pad = (size_t)((b + 127) & ~127);
        void* xi8 = grow_buf(slot->xi8, slot->xi8_cap, m_pad * (size_t)k);
        void* sx = grow_buf(slot->sx, slot->sx_cap, m_pad * 4u);
        GemmParams qp{0, k, b, 1.0f};
        if (xh != nullptr && slot->xh_valid) {
            const void* qxbufs[3] = {xh, xi8, sx};
            rad_mtl_dispatch(s, "mtl_nax_f16_to_i8_row", (uint32_t)b, 1, 1, 256, 1, 1, qxbufs, 3, &qp, sizeof(qp));
        } else if (slot->src_f32 != nullptr) {
            const void* qxbufs[3] = {slot->src_f32, xi8, sx};
            rad_mtl_dispatch(s, "mtl_nax_f32_to_i8_row", (uint32_t)b, 1, 1, 256, 1, 1, qxbufs, 3, &qp, sizeof(qp));
        } else {
            const void* qxbufs[3] = {xh, xi8, sx};
            rad_mtl_dispatch(s, "mtl_nax_f16_to_i8_row", (uint32_t)b, 1, 1, 256, 1, 1, qxbufs, 3, &qp, sizeof(qp));
        }
        slot->i8_valid = 1;
    }
    xi8_p = slot->ext_xi8 ? slot->ext_xi8 : slot->xi8;
    sx_p = slot->ext_sx ? slot->ext_sx : slot->sx;
}

extern "C" {

int rad_q8_0_to_q4_0(hipStream_t s, const uint8_t* src, uint8_t* dst, size_t n_rows, int nblk) {
    const void* bufs[2] = {src, dst};
    ConvQ4Params p{(uint64_t)n_rows, nblk};
    uint64_t tot = (uint64_t)n_rows * (uint64_t)nblk;
    if (rad_mtl_has_nax() && (n_rows & 31u) == 0u && n_rows >= 32u) {
        g_tp_q4.insert(dst);
        rad_mtl_dispatch(s, "mtl_nax_q8_0_to_q4_0_tp", (uint32_t)((tot + 255) / 256), 1, 1, 256, 1, 1, bufs, 2, &p, sizeof(p));
        return 0;
    }
    rad_mtl_dispatch(s, "mtl_q8_0_to_q4_0", (uint32_t)((tot + 255) / 256), 1, 1, 256, 1, 1, bufs, 2, &p, sizeof(p));
    return 0;
}

static bool use_native_nvfp4() {
    static int v = -1;
    if (v < 0) {
        const char* e = getenv("RAD_MTL_NATIVE_NVFP4");
        v = (e && e[0] == '1') ? 1 : 0;
    }
    return v == 1;
}

int rad_nvfp4_to_q4_0(hipStream_t s, const uint8_t* src, uint8_t* dst, size_t n_rows, int nblk_nv) {
    const void* bufs[2] = {src, dst};
    ConvQ4Params p{(uint64_t)n_rows, nblk_nv};
    uint64_t tot = (uint64_t)n_rows * (uint64_t)nblk_nv;
    if (rad_mtl_has_nax() && (n_rows & 31u) == 0u && n_rows >= 131072u) {
        if (use_native_nvfp4()) {
            g_tp_nvfp4.insert(dst);
            rad_mtl_dispatch(s, "mtl_nax_nvfp4_pack_tp", (uint32_t)((tot + 255) / 256), 1, 1, 256, 1, 1, bufs, 2, &p, sizeof(p));
        } else {
            g_tp_q4.insert(dst);
            rad_mtl_dispatch(s, "mtl_nax_nvfp4_to_q4_0_tp", (uint32_t)((tot + 255) / 256), 1, 1, 256, 1, 1, bufs, 2, &p, sizeof(p));
        }
        return 0;
    }
    rad_mtl_dispatch(s, "mtl_nvfp4_to_q4_0", (uint32_t)((tot + 255) / 256), 1, 1, 256, 1, 1, bufs, 2, &p, sizeof(p));
    return 0;
}

int rad_bf16_to_q4_0(hipStream_t s, const uint16_t* src, uint8_t* dst, size_t n_rows, int nblk) {
    const void* bufs[2] = {src, dst};
    ConvQ4Params p{(uint64_t)n_rows, nblk};
    uint64_t tot = (uint64_t)n_rows * (uint64_t)nblk;
    if (rad_mtl_has_nax() && (n_rows & 31u) == 0u && n_rows >= 32u) {
        g_tp_q4.insert(dst);
        rad_mtl_dispatch(s, "mtl_nax_bf16_to_q4_0_tp", (uint32_t)((tot + 255) / 256), 1, 1, 256, 1, 1, bufs, 2, &p, sizeof(p));
        return 0;
    }
    rad_mtl_dispatch(s, "mtl_bf16_to_q4_0", (uint32_t)((tot + 255) / 256), 1, 1, 256, 1, 1, bufs, 2, &p, sizeof(p));
    return 0;
}

int rad_bf16_to_q8_0(hipStream_t s, const uint16_t* src, uint8_t* dst, size_t n_rows, int nblk) {
    const void* bufs[2] = {src, dst};
    ConvQ4Params p{(uint64_t)n_rows, nblk};
    uint64_t tot = (uint64_t)n_rows * (uint64_t)nblk;
    rad_mtl_dispatch(s, "mtl_bf16_to_q8_0", (uint32_t)((tot + 255) / 256), 1, 1, 256, 1, 1, bufs, 2, &p, sizeof(p));
    return 0;
}

int rad_bf16_to_q8_soa(hipStream_t s, const uint16_t* src, uint8_t* dst, size_t n_rows, int nblk) {
    const void* bufs[2] = {src, dst};
    ConvQ4Params p{(uint64_t)n_rows, nblk};
    uint64_t tot = (uint64_t)n_rows * (uint64_t)nblk;
    rad_mtl_dispatch(s, "mtl_bf16_to_q8_soa", (uint32_t)((tot + 255) / 256), 1, 1, 256, 1, 1, bufs, 2, &p, sizeof(p));
    return 0;
}
int rad_bf16_to_f32(hipStream_t s, const uint16_t* src, float* dst, size_t n) {
    const void* bufs[2] = {src, dst};
    Bf16F32Params p{(uint64_t)n};
    rad_mtl_dispatch(s, "mtl_bf16_to_f32", (uint32_t)((n + 255) / 256), 1, 1, 256, 1, 1, bufs, 2, &p, sizeof(p));
    return 0;
}
int rad_quantize_q8_1(hipStream_t s, const float* x, void* y, int k, int b) {
    if ((g_flux_i8_mode > 0 || (g_flux_i8_mode < 0 && prefill_i8_enabled() && b >= 128 && (k & 127) == 0)) && rad_mtl_has_nax() && b >= 128 && (k & 63) == 0 && rad_mtl_has_tp_q4()) {
        void* pre_f16 = (g_pre_f16_f32_tag != nullptr && g_pre_f16_f32_tag == x && g_pre_f16_k == k && g_pre_f16_b == b && g_pre_f16_buf != nullptr) ? g_pre_f16_buf : nullptr;
        g_pre_f16_f32_tag = nullptr;
        void* exi8 = nullptr;
        void* esx = nullptr;
        if (g_pre_i8_f32_tag != nullptr && g_pre_i8_f32_tag == x && g_pre_i8_k == k && g_pre_i8_b == b && g_pre_i8_buf && g_pre_sx_buf) {
            g_pre_i8_f32_tag = nullptr;
            alloc_xf16_slot(y, 64u);
            Xf16Slot* slot = find_xf16_slot_entry(y);
            if (slot != nullptr) { slot->ext_xi8 = g_pre_i8_buf; slot->ext_sx = g_pre_sx_buf; slot->i8_valid = 1; return 0; }
        }
        g_pre_i8_f32_tag = nullptr;
        if (g_flux_i8_mode > 0 && rad_mtl_try_consume_adaln_i8(x, k, b, &exi8, &esx)) {
            alloc_xf16_slot(y, 64u);
            Xf16Slot* slot = find_xf16_slot_entry(y);
            if (slot != nullptr) { slot->ext_xi8 = exi8; slot->ext_sx = esx; slot->i8_valid = 1; return 0; }
        }
        void* xi8 = nullptr;
        void* sx = nullptr;
        if (rad_mtl_alloc_xf16_i8_slot(y, k, b, &xi8, &sx)) {
            if (pre_f16 != nullptr) {
                Xf16Slot* slot = find_xf16_slot_entry(y);
                if (slot != nullptr) {
                    slot->ext_xh = pre_f16;
                    slot->xh_valid = 1;
                    slot->src_k = k;
                    slot->src_b = b;
                }
                GemmParams qp{0, k, b, 1.0f};
                const void* qbufs[3] = {pre_f16, xi8, sx};
                rad_mtl_dispatch(s, "mtl_nax_f16_to_i8_row", (uint32_t)b, 1, 1, 256, 1, 1, qbufs, 3, &qp, sizeof(qp));
                return 0;
            }
            set_xf32_slot(y, x);
            GemmParams qp{0, k, b, 1.0f};
            const void* qbufs[3] = {x, xi8, sx};
            rad_mtl_dispatch(s, "mtl_nax_f32_to_i8_row", (uint32_t)b, 1, 1, 256, 1, 1, qbufs, 3, &qp, sizeof(qp));
            return 0;
        }
    }
    g_pre_i8_f32_tag = nullptr;
    if (rad_mtl_has_nax() && b >= 2 && (k & 31) == 0) {
        if (g_pre_f16_f32_tag != nullptr && g_pre_f16_f32_tag == x && g_pre_f16_k == k && g_pre_f16_b == b && g_pre_f16_buf != nullptr) {
            g_pre_f16_f32_tag = nullptr;
            alloc_xf16_slot(y, 64u);
            set_xf32_slot(y, x);
            Xf16Slot* slot = find_xf16_slot_entry(y);
            if (slot != nullptr) {
                slot->ext_xh = g_pre_f16_buf;
                slot->xh_valid = 1;
                slot->src_k = k;
                slot->src_b = b;
            }
            if (!g_tp_q4.empty() || !g_q8_to_tp_cache.empty()) return 0;
        }
        g_pre_f16_f32_tag = nullptr;
        size_t n = (size_t)b * (size_t)k;
        void* xh = alloc_xf16_slot(y, (size_t)(b + 64) * (size_t)k * 2u);
        set_xf32_slot(y, x);
        Xf16Slot* slot = find_xf16_slot_entry(y);
        if (slot != nullptr) { slot->xh_valid = 1; slot->src_k = k; slot->src_b = b; }
        NaxF16CastParams cp{(uint64_t)n};
        const void* cbufs[2] = {x, xh};
        rad_mtl_dispatch(s, "mtl_nax_f32_to_f16", (uint32_t)((n + 1023u) / 1024u), 1, 1, 256, 1, 1, cbufs, 2, &cp, sizeof(cp));
        if (!g_tp_q4.empty() || !g_q8_to_tp_cache.empty()) return 0;
    } else {
        if (!rad_mtl_has_nax() && b >= 256) set_xf32_slot(y, x); else invalidate_xf16_slot(y);
    }
    const void* bufs[2] = {x, y};
    QuantQ8Params p{k, b};
    int nblk = k >> 5;
    rad_mtl_dispatch(s, "mtl_quantize_q8_1", cdiv(nblk, 4), (uint32_t)b, 1, 128, 1, 1, bufs, 2, &p, sizeof(p));
    return 0;
}
int rad_quantize_q8_1_x3(hipStream_t s, const float* x0, const float* x1, const float* x2, void* y0, void* y1, void* y2, int k, int b) {
    if (prefill_i8_enabled() && rad_mtl_has_nax() && b >= 512 && (k & 127) == 0 && (!g_tp_q4.empty() || !g_q8_to_tp_cache.empty())) {
        rad_quantize_q8_1(s, x0, y0, k, b); rad_quantize_q8_1(s, x1, y1, k, b); return rad_quantize_q8_1(s, x2, y2, k, b);
    }
    if (rad_mtl_has_nax() && b >= 2 && (k & 31) == 0) {
        size_t n = (size_t)b * (size_t)k;
        size_t pad = (size_t)(b + 64) * (size_t)k * 2u;
        void* h0 = alloc_xf16_slot(y0, pad);
        void* h1 = alloc_xf16_slot(y1, pad);
        void* h2 = alloc_xf16_slot(y2, pad);
        set_xf32_slot(y0, x0); set_xf32_slot(y1, x1); set_xf32_slot(y2, x2);
        if (Xf16Slot* s0 = find_xf16_slot_entry(y0)) { s0->xh_valid = 1; s0->src_k = k; s0->src_b = b; }
        if (Xf16Slot* s1 = find_xf16_slot_entry(y1)) { s1->xh_valid = 1; s1->src_k = k; s1->src_b = b; }
        if (Xf16Slot* s2 = find_xf16_slot_entry(y2)) { s2->xh_valid = 1; s2->src_k = k; s2->src_b = b; }
        NaxF16CastParams cp{(uint64_t)n};
        const void* cbufs[6] = {x0, x1, x2, h0, h1, h2};
        rad_mtl_dispatch(s, "mtl_nax_f32_to_f16_x3", (uint32_t)((n + 1023u) / 1024u), 1, 3, 256, 1, 1, cbufs, 6, &cp, sizeof(cp));
        if (!g_tp_q4.empty() || !g_q8_to_tp_cache.empty()) return 0;
    } else if (!rad_mtl_has_nax() && b >= 256) {
        set_xf32_slot(y0, x0); set_xf32_slot(y1, x1); set_xf32_slot(y2, x2);
    } else {
        invalidate_xf16_slot(y0); invalidate_xf16_slot(y1); invalidate_xf16_slot(y2);
    }
    const void* bufs[6] = {x0, x1, x2, y0, y1, y2};
    QuantQ8Params p{k, b};
    int nblk = k >> 5;
    rad_mtl_dispatch(s, "mtl_quantize_q8_1_x3", cdiv(nblk, 4), (uint32_t)b, 3, 128, 1, 1, bufs, 6, &p, sizeof(p));
    return 0;
}
int rad_gemm_f32(hipStream_t s, const float* w, const float* x, float* y, int n, int k, int b);
int rad_gemv_f32(hipStream_t s, const float* w, const float* x, float* y, int n, int k) {
    return rad_gemm_f32(s, w, x, y, n, k, 1);
}
int rad_gemm_f32(hipStream_t s, const float* w, const float* x, float* y, int n, int k, int b) {
    const void* bufs[3] = {w, x, y};
    GemmParams p{n, k, b, 1.0f};
    if (b == 1 && (k & 3) == 0 && n <= 128 && k >= 2048) {
        void* wh = get_cached_w_f16(w, (size_t)n * (size_t)k);
        const void* hbufs[3] = {wh, x, y};
        rad_mtl_dispatch(s, "mtl_gemv_f16_b1_1row", (uint32_t)n, 1, 1, 128, 1, 1, hbufs, 3, &p, sizeof(p));
        return 0;
    }
    if (b == 1 && (k & 3) == 0 && n <= 16384) {
        void* wh = get_cached_w_f16(w, (size_t)n * (size_t)k);
        const void* hbufs[3] = {wh, x, y};
        rad_mtl_dispatch(s, "mtl_gemv_f16_b1", cdiv(n, 4), 1, 1, 128, 1, 1, hbufs, 3, &p, sizeof(p));
        return 0;
    }
    if (b >= 2 && b <= 8 && (k & 3) == 0 && n <= 256 && k >= 1024) {
        void* wh = get_cached_w_f16(w, (size_t)n * (size_t)k);
        void* xh = find_xf16_for_f32_exact(x, k, b);
        GemmParams rp{n, k, b, xh ? 2.0f : 1.0f};
        const void* hbufs[3] = {wh, xh ? xh : (const void*)x, y};
        rad_mtl_dispatch(s, "mtl_nax_router_b8_f16", cdiv(n, 8), 1, 1, 256, 1, 1, hbufs, 3, &rp, sizeof(rp));
        return 0;
    }
    if (b >= 2 && b <= 64 && rad_mtl_has_nax() && (k & 63) == 0 && (n & 31) == 0 && (b <= 16 || (n <= 256 && k >= 1024))) {
        size_t nw = (size_t)n * (size_t)k;
        void* wh = get_cached_w_f16(w, nw);
        if (n <= 256 && k >= 1024) {
            int nblk64 = k >> 6;
            int ns = (nblk64 % 6 == 0) ? 6 : ((nblk64 >= 8) ? 8 : 4);
            void* part = grow_buf_min(g_router_part, g_router_part_cap, (size_t)ns * (size_t)b * (size_t)n * 4u, 9ULL * 64ULL * 256ULL * 4ULL);
            const void* mbufs[3] = {wh, x, part};
            rad_mtl_dispatch(s, "mtl_nax_router_nax_b16_k", cdiv(n, 32), (uint32_t)ns, cdiv(b, 16), 128, 1, 1, mbufs, 3, &p, sizeof(p));
            g_router_part_tag = nullptr;
            GemmParams rp{n, ns, b, 1.0f};
            const void* rbufs[2] = {part, y};
            rad_mtl_dispatch(s, "mtl_nax_router_reduce", cdiv(n, 32), (uint32_t)b, 1, 32, 1, 1, rbufs, 2, &rp, sizeof(rp));
            return 0;
        }
        g_router_part_tag = nullptr;
        const void* mbufs[3] = {wh, x, y};
        rad_mtl_dispatch(s, "mtl_nax_router_nax_b16", cdiv(n, 32), 1, 1, 128, 1, 1, mbufs, 3, &p, sizeof(p));
        return 0;
    }
    if (b >= 17 && rad_mtl_has_nax() && (k & 63) == 0) {
        size_t nx = (size_t)b * (size_t)k;
        size_t nw = (size_t)n * (size_t)k;
        void* xh = find_xf16_for_f32_exact(x, k, b);
        if (!xh) {
            xh = grow_buf(g_tmp_xh, g_tmp_xh_cap, (size_t)(b + 64) * (size_t)k * 2u);
            NaxF16CastParams cpx{(uint64_t)nx};
            const void* bx[2] = {x, xh};
            rad_mtl_dispatch(s, "mtl_nax_f32_to_f16", (uint32_t)((nx + 1023u) / 1024u), 1, 1, 256, 1, 1, bx, 2, &cpx, sizeof(cpx));
        }
        void* wh = get_cached_w_f16(w, nw);
        const void* mbufs[3] = {wh, xh, y};
        if (n <= 32 || (n <= 256 && b <= 512)) {
            rad_mtl_dispatch(s, "mtl_nax_gemm_f16_pf32", cdiv(n, 32), cdiv(b, 32), 1, 64, 1, 1, mbufs, 3, &p, sizeof(p));
        } else {
            rad_mtl_dispatch(s, "mtl_nax_gemm_f16_pf64", cdiv(n, 64), cdiv(b, 64), 1, 128, 1, 1, mbufs, 3, &p, sizeof(p));
        }
        return 0;
    }
    if (b >= 32 && (k & 3) == 0 && n >= 16) {
        rad_mtl_dispatch(s, "mtl_gemm_f32_sg32x64", cdiv(n, 64), cdiv(b, 32), 1, 128, 1, 1, bufs, 3, &p, sizeof(p));
        return 0;
    }
    if (b >= 2 && b <= 16 && n <= 256 && k >= 1024 && (k & 3) == 0) {
        void* wh = get_cached_w_f16(w, (size_t)n * (size_t)k);
        const void* hbufs[3] = {wh, x, y};
        rad_mtl_dispatch(s, "mtl_gemm_f16_b16_1row", (uint32_t)n, cdiv(b, 8), 1, 128, 1, 1, hbufs, 3, &p, sizeof(p));
        return 0;
    }
    rad_mtl_dispatch(s, "mtl_gemm_f32", cdiv(n, 4), cdiv(b, 8), 1, 128, 1, 1, bufs, 3, &p, sizeof(p));
    return 0;
}
int rad_gemv_bf16(hipStream_t s, const uint16_t* w, const float* x, float* y, int n, int k) {
    const void* bufs[3] = {w, x, y};
    GemmParams p{n, k, 1, 1.0f};
    rad_mtl_dispatch(s, "mtl_gemm_bf16", cdiv(n, 4), 1, 1, 128, 1, 1, bufs, 3, &p, sizeof(p));
    return 0;
}
int rad_gemm_bf16(hipStream_t s, const uint16_t* w, const float* x, float* y, int n, int k, int b) {
    const void* bufs[3] = {w, x, y};
    GemmParams p{n, k, b, 1.0f};
    if (b >= 17 && rad_mtl_has_nax() && (k & 63) == 0) {
        size_t nx = (size_t)b * (size_t)k;
        size_t nw = (size_t)n * (size_t)k;
        void* xh = find_xf16_for_f32_exact(x, k, b);
        if (!xh) {
            xh = grow_buf(g_tmp_xh, g_tmp_xh_cap, (size_t)(b + 64) * (size_t)k * 2u);
            NaxF16CastParams cpx{(uint64_t)nx};
            const void* bx[2] = {x, xh};
            rad_mtl_dispatch(s, "mtl_nax_f32_to_f16", (uint32_t)((nx + 1023u) / 1024u), 1, 1, 256, 1, 1, bx, 2, &cpx, sizeof(cpx));
        }
        void* wh = get_cached_bf16_w_f16(w, nw);
        const void* mbufs[3] = {wh, xh, y};
        if (n <= 32 || (n <= 256 && b <= 512)) {
            rad_mtl_dispatch(s, "mtl_nax_gemm_f16_pf32", cdiv(n, 32), cdiv(b, 32), 1, 64, 1, 1, mbufs, 3, &p, sizeof(p));
        } else {
            rad_mtl_dispatch(s, "mtl_nax_gemm_f16_pf64", cdiv(n, 64), cdiv(b, 64), 1, 128, 1, 1, mbufs, 3, &p, sizeof(p));
        }
        return 0;
    }
    if (b >= 2 && b <= 8 && (k & 3) == 0 && n <= 256 && k >= 1024) {
        void* wh = get_cached_bf16_w_f16(w, (size_t)n * (size_t)k);
        void* xh = find_xf16_for_f32_exact(x, k, b);
        GemmParams rp{n, k, b, xh ? 2.0f : 1.0f};
        const void* hbufs[3] = {wh, xh ? xh : (const void*)x, y};
        rad_mtl_dispatch(s, "mtl_nax_router_b8_f16", cdiv(n, 8), 1, 1, 256, 1, 1, hbufs, 3, &rp, sizeof(rp));
        return 0;
    }
    if (b >= 1 && b <= 16 && rad_mtl_has_nax() && (k & 63) == 0 && (n & 31) == 0) {
        size_t nw = (size_t)n * (size_t)k;
        void* wh = get_cached_bf16_w_f16(w, nw);
        if (n <= 1024 && k >= 1024) {
            int nblk64 = k >> 6;
            int ns = (n <= 256) ? ((nblk64 % 6 == 0) ? 6 : 4) : ((n <= 640) ? 4 : 2);
            void* part = grow_buf_min(g_router_part, g_router_part_cap, (size_t)ns * (size_t)b * (size_t)n * 4u, 9ULL * 16ULL * 1024ULL * 4ULL);
            const void* mbufs[3] = {wh, x, part};
            rad_mtl_dispatch(s, "mtl_nax_router_nax_b16_k", cdiv(n, 32), (uint32_t)ns, 1, 128, 1, 1, mbufs, 3, &p, sizeof(p));
            GemmParams rp{n, ns, b, 1.0f};
            const void* rbufs[2] = {part, y};
            rad_mtl_dispatch(s, "mtl_nax_router_reduce", cdiv(n, 32), (uint32_t)b, 1, 32, 1, 1, rbufs, 2, &rp, sizeof(rp));
            return 0;
        }
        const void* mbufs[3] = {wh, x, y};
        rad_mtl_dispatch(s, "mtl_nax_router_nax_b16", cdiv(n, 32), 1, 1, 128, 1, 1, mbufs, 3, &p, sizeof(p));
        return 0;
    }
    if (b >= 32 && (k & 3) == 0 && n >= 64) {
        rad_mtl_dispatch(s, "mtl_gemm_bf16_sg32x64", cdiv(n, 64), cdiv(b, 32), 1, 128, 1, 1, bufs, 3, &p, sizeof(p));
        return 0;
    }
    rad_mtl_dispatch(s, "mtl_gemm_bf16", cdiv(n, 4), cdiv(b, 8), 1, 128, 1, 1, bufs, 3, &p, sizeof(p));
    return 0;
}
int rad_gemv_q8_0(hipStream_t s, const uint8_t* w, const float* x, float* y, int n, int k) {
    const void* bufs[3] = {w, x, y};
    GemmParams p{n, k, 1, 1.0f};
    rad_mtl_dispatch(s, "mtl_gemm_q8_0", cdiv(n, 4), 1, 1, 128, 1, 1, bufs, 3, &p, sizeof(p));
    return 0;
}
int rad_gemm_q8_0(hipStream_t s, const uint8_t* w, const float* x, float* y, int n, int k, int b) {
    const void* bufs[3] = {w, x, y};
    GemmParams p{n, k, b, 1.0f};
    rad_mtl_dispatch(s, "mtl_gemm_q8_0", cdiv(n, 4), cdiv(b, 8), 1, 128, 1, 1, bufs, 3, &p, sizeof(p));
    return 0;
}
int rad_gemv_nvfp4(hipStream_t s, const uint8_t* w, const float* x, float* y, int n, int k, float scale) {
    const void* bufs[3] = {w, x, y};
    GemmParams p{n, k, 1, scale};
    rad_mtl_dispatch(s, "mtl_gemv_nvfp4", cdiv(n, 4), 1, 1, 128, 1, 1, bufs, 3, &p, sizeof(p));
    return 0;
}
int rad_gemm_q4_0_sudot4(hipStream_t s, const uint8_t* w, const void* xq, float* y, int n, int k, int b) {
    bool want_f16_out = (rad_mtl_try_claim_expect_f16(y) != 0);
    rad_mtl_clear_f16_out(y);
    const void* bufs[3] = {w, xq, y};
    GemmParams p{n, k, b, 1.0f};
    if (g_tp_q4.count(w) > 0 && rad_mtl_has_nax() && (k & 31) == 0) {
        if (b == 1) {
            return rad_mtl_nax_gemv_q4_tp_b1(s, w, xq, y, n, k);
        }
        Xf16Slot* slot = find_xf16_slot_entry(xq);
        if (slot != nullptr) {
            bool want_i8 = ((g_flux_i8_mode > 0 && b >= 64) || (g_flux_i8_mode < 0 && prefill_i8_enabled() && (b >= 512 || (b >= 128 && n <= 32768 && ((n >= 1024 && k >= 1024) || slot->i8_valid != 0))))) && (k & 63) == 0 && ((n & 63) == 0 || (g_flux_i8_mode <= 0 && b >= 512 && n >= 128 && (n & 3) == 0));
            void* xh = slot->xh_valid ? (slot->ext_xh ? slot->ext_xh : slot->xh) : nullptr;
            if (!want_i8 && xh == nullptr) {
                xh = rad_mtl_ensure_xf16_for_xq(s, xq, k, b);
            }
            if (want_i8 || xh != nullptr) {
                const void* fbufs[3] = {w, xh, y};
                if (b <= 4) {
                    return rad_mtl_nax_gemv_q4_tp_b4(s, w, xh, y, n, k, b);
                } else if (b <= 16) rad_mtl_dispatch(s, "mtl_nax_gemm_q4_0_tp_f16_b16", cdiv(n, 32), 1, 1, 128, 1, 1, fbufs, 3, &p, sizeof(p));
                else if (b <= 96 && !want_i8) { rad_mtl_dispatch(s, "mtl_nax_gemm_q4_0_tp_f16_b32", cdiv(n, 64), cdiv(b, 32), 1, 128, 1, 1, fbufs, 3, &p, sizeof(p));
                } else if (want_i8) {
                    if (slot != nullptr) {
                        void* xi8_p = nullptr;
                        void* sx_p = nullptr;
                        ensure_slot_i8(s, slot, xh, k, b, xi8_p, sx_p);
                        void* wi8 = nullptr;
                        void* sw = nullptr;
                        if (!get_cached_q4_i8(s, w, n, k, wi8, sw)) {
                            if (!want_f16_out && g_flux_i8_mode <= 0) {
                                const void* obufs[4] = {w, xi8_p, y, sx_p};
                                rad_mtl_dispatch(s, "mtl_nax_gemm_q4_0_tp_i8_pf", 16, cdiv((int)(cdiv(n, 64) * cdiv(b, 64)), 16), 1, 128, 1, 1, obufs, 4, &p, sizeof(p));
                                return 0;
                            }
                            rad_mtl_force_barrier(s);
                            size_t n_pad = (size_t)((n + 127) & ~127);
                            wi8 = grow_buf(g_tmp_wh, g_tmp_wh_cap, n_pad * (size_t)k);
                            sw = grow_buf(g_tmp_sw, g_tmp_sw_cap, n_pad * 4u);
                            const void* qwbufs[3] = {w, wi8, sw};
                            rad_mtl_dispatch(s, "mtl_nax_q4_0_tp_dequant_i8", cdiv(n, 32), 1, 1, 128, 1, 1, qwbufs, 3, &p, sizeof(p));
                        }
                        const void* ibufs[5] = {wi8, xi8_p, y, sw, sx_p};
                        static int env_g128 = -1;
                        if (env_g128 < 0) {
                            const char* e = getenv("RAD_GEMM_128");
                            env_g128 = (e && e[0] == '0') ? 0 : 1;
                        }
                        static int env_w8 = -1;
                        if (env_w8 < 0) {
                            const char* e = getenv("RAD_GEMM_W8");
                            env_w8 = (e && e[0] == '0') ? 0 : 1;
                        }
                        if (want_f16_out && (n & 63) == 0 && n <= 512 && b <= 768) {
                            rad_mtl_dispatch(s, "mtl_nax_gemm_i8_32x64_2sg_dyn_f16", cdiv(n, 64), cdiv(b, 32), 1, 64, 1, 1, ibufs, 5, &p, sizeof(p));
                            rad_mtl_mark_f16_out(y);
                        } else if (want_f16_out && (n & 127) == 0 && n <= 2048 && b <= 768) {
                            rad_mtl_dispatch(s, "mtl_nax_gemm_i8_32x128_4sg_dyn_f16", cdiv(n, 128), cdiv(b, 32), 1, 128, 1, 1, ibufs, 5, &p, sizeof(p));
                            rad_mtl_mark_f16_out(y);
                        } else if (want_f16_out && env_g128 && (n & 127) == 0 && n >= 2048 && ((b >= 1024 && k <= 4096) || (b >= 512 && k <= 2048)) && (n <= 32768 || g_flux_i8_mode > 0)) {
                            rad_mtl_dispatch(s, "mtl_nax_gemm_i8_128x128_8sg_nt_f16", 16, cdiv((int)(cdiv(n, 128) * cdiv(b, 128)), 16), 1, 256, 1, 1, ibufs, 5, &p, sizeof(p));
                            rad_mtl_mark_f16_out(y);
                        } else if (want_f16_out && (n & 127) == 0 && n <= 8192 && b <= 768) {
                            rad_mtl_dispatch(s, env_w8 ? "mtl_nax_gemm_i8_64x128_4sg_w8_f16" : "mtl_nax_gemm_i8_64x128_4sg_dyn_f16", cdiv(n, 128), cdiv(b, 64), 1, 128, 1, 1, ibufs, 5, &p, sizeof(p));
                            rad_mtl_mark_f16_out(y);
                        } else if (want_f16_out && (n & 255) == 0 && n >= 512 && b >= 512 && (n <= 32768 || g_flux_i8_mode > 0)) {
                            uint32_t gx = (n >= 4096) ? cdiv(n, 256) : cdiv(b, 64), gy = (n >= 4096) ? cdiv(b, 64) : cdiv(n, 256);
                            rad_mtl_dispatch(s, "mtl_nax_gemm_i8_64x256_8sg_dyn_f16", gx, gy, 1, 256, 1, 1, ibufs, 5, &p, sizeof(p));
                            rad_mtl_mark_f16_out(y);
                        } else if (!g_flux_f16_out_disable && g_flux_i8_mode > 0 && n >= 16384 && b >= 256 && (n & 127) == 0 && (k & 127) == 0) {
                            g_flux_f16_tag = y;
                            if (b >= 2048) rad_mtl_dispatch(s, "mtl_nax_gemm_i8_128x128_8sg_dyn_f16", 16, cdiv((int)(cdiv(n, 128) * cdiv(b, 128)), 16), 1, 256, 1, 1, ibufs, 5, &p, sizeof(p));
                            else rad_mtl_dispatch(s, "mtl_nax_gemm_i8_64x128_4sg_dyn_f16", cdiv(n, 128), cdiv(b, 64), 1, 128, 1, 1, ibufs, 5, &p, sizeof(p));
                        } else if (!g_flux_f16_out_disable && g_flux_i8_mode > 0 && n >= 16384 && b >= 256 && (k & 127) == 0) {
                            g_flux_f16_tag = y;
                            rad_mtl_dispatch(s, "mtl_nax_gemm_i8_128x64_f16", 16, cdiv((int)(cdiv(n, 64) * cdiv(b, 128)), 16), 1, 128, 1, 1, ibufs, 5, &p, sizeof(p));
                        } else if ((n & 63) == 0 && n <= 512 && b >= 128 && b <= 768) {
                            rad_mtl_dispatch(s, "mtl_nax_gemm_i8_32x64_2sg_dyn", cdiv(n, 64), cdiv(b, 32), 1, 64, 1, 1, ibufs, 5, &p, sizeof(p));
                        } else if ((n & 127) == 0 && n <= 2048 && b >= 128 && b <= 768) {
                            rad_mtl_dispatch(s, "mtl_nax_gemm_i8_32x128_4sg_dyn", cdiv(n, 128), cdiv(b, 32), 1, 128, 1, 1, ibufs, 5, &p, sizeof(p));
                        } else if (env_g128 && (n & 127) == 0 && n >= 2048 && b >= 1024 && k <= 4096 && (n <= 32768 || g_flux_i8_mode > 0)) {
                            rad_mtl_dispatch(s, "mtl_nax_gemm_i8_128x128_8sg_nt", 16, cdiv((int)(cdiv(n, 128) * cdiv(b, 128)), 16), 1, 256, 1, 1, ibufs, 5, &p, sizeof(p));
                        } else if ((n & 127) == 0 && b >= 128 && (n <= 32768 || g_flux_i8_mode > 0)) {
                            uint32_t gx = (n >= 4096) ? cdiv(n, 128) : cdiv(b, 64), gy = (n >= 4096) ? cdiv(b, 64) : cdiv(n, 128);
                            rad_mtl_dispatch(s, "mtl_nax_gemm_i8_64x128_4sg_dyn", gx, gy, 1, 128, 1, 1, ibufs, 5, &p, sizeof(p));
                        } else {
                            rad_mtl_dispatch(s, "mtl_nax_gemm_i8_128x64", 16, cdiv((int)(cdiv(n, 64) * cdiv(b, 128)), 16), 1, 128, 1, 1, ibufs, 5, &p, sizeof(p));
                        }
                        return 0;
                    }
                } else if (b >= 256 && n <= 32768 && (k & 63) == 0 && (n & 63) == 0) {
                    rad_mtl_force_barrier(s);
                    void* wh = grow_buf(g_tmp_wh, g_tmp_wh_cap, (size_t)n * (size_t)k * 2u);
                    const void* dbufs[2] = {w, wh};
                    rad_mtl_dispatch(s, "mtl_nax_q4_0_tp_dequant_f16", cdiv(n, 32), cdiv(k >> 5, 4), 1, 128, 1, 1, dbufs, 2, &p, sizeof(p));
                    const void* hbufs[3] = {wh, xh, y};
                    if (b >= 512) rad_mtl_dispatch(s, "mtl_nax_gemm_f16_pf128x64", 16, cdiv((int)(cdiv(n, 64) * cdiv(b, 128)), 16), 1, 128, 1, 1, hbufs, 3, &p, sizeof(p));
                    else rad_mtl_dispatch(s, "mtl_nax_gemm_f16_pf64_w", 16, cdiv((int)(cdiv(n, 64) * cdiv(b, 64)), 16), 1, 128, 1, 1, hbufs, 3, &p, sizeof(p));
                } else {
                    rad_mtl_dispatch(s, "mtl_nax_gemm_q4_0_tp_f16_pf", 16, cdiv((int)(cdiv(n, 64) * cdiv(b, 64)), 16), 1, 128, 1, 1, fbufs, 3, &p, sizeof(p));
                }
                return 0;
            }
        }
    }
    if (b >= 2 && rad_mtl_has_nax() && (!g_tp_q4.empty() || !g_q8_to_tp_cache.empty()) && find_xf16_slot_entry(xq) != nullptr) {
        const float* xf32 = find_xf32_slot(xq);
        if (xf32 != nullptr && (k & 31) == 0) {
            const void* qbufs[2] = {xf32, xq};
            QuantQ8Params qp{k, b};
            rad_mtl_dispatch(s, "mtl_quantize_q8_1", cdiv(k >> 5, 4), (uint32_t)b, 1, 128, 1, 1, qbufs, 2, &qp, sizeof(qp));
        }
    }
    if (b == 1 && (k >> 5) <= 72) {
        rad_mtl_dispatch(s, "mtl_gemv_q4_0_b1", cdiv(n, 32), 1, 1, 128, 1, 1, bufs, 3, &p, sizeof(p));
    } else if (b == 1 && !rad_mtl_has_nax() && n <= 512 && (k >> 5) >= 128) {
        int n_splits = (n <= 320) ? 4 : 2;
        void* part = grow_buf(g_tmp_sw, g_tmp_sw_cap, (size_t)n_splits * (size_t)n * 4u);
        struct { int n; int k; int n_splits; int pad; } sp{n, k, n_splits, 0};
        const void* b1[3] = {w, xq, part};
        rad_mtl_dispatch(s, "mtl_gemv_q4_0_b1_splitk", cdiv(n, 32), (uint32_t)n_splits, 1, 128, 1, 1, b1, 3, &sp, sizeof(sp));
        const void* b2[2] = {part, y};
        rad_mtl_dispatch(s, "mtl_gemv_q4_0_b1_splitk_reduce", cdiv(n, 128), 1, 1, 128, 1, 1, b2, 2, &sp, sizeof(sp));
    } else if (b == 1) {
        rad_mtl_dispatch(s, "mtl_gemv_q4_0_b1_anyk", cdiv(n, 32), 1, 1, 128, 1, 1, bufs, 3, &p, sizeof(p));
    } else if (b >= 32 && rad_mtl_has_nax() && (k & 31) == 0) {
        void* xh = rad_mtl_ensure_xf16_for_xq(s, xq, k, b);
        if (xh != nullptr) {
            const void* fbufs[3] = {w, xh, y};
            uint32_t gx = cdiv(n, 64);
            uint32_t gy = cdiv(b, 64);
            uint32_t tot_tiles = gx * gy;
            rad_mtl_dispatch(s, "mtl_nax_gemm_q4_0_f16", 16, cdiv((int)tot_tiles, 16), 1, 128, 1, 1, fbufs, 3, &p, sizeof(p));
        } else {
            uint32_t gx = cdiv(n, 64);
            uint32_t gy = cdiv(b, 32);
            uint32_t tot_tiles = gx * gy;
            rad_mtl_dispatch(s, "mtl_nax_gemm_q4_0_i8", 16, cdiv((int)tot_tiles, 16), 1, 64, 1, 1, bufs, 3, &p, sizeof(p));
        }
    } else if (b >= 17 && rad_mtl_has_nax() && (k & 31) == 0) {
        uint32_t gx = cdiv(n, 64);
        uint32_t gy = cdiv(b, 32);
        uint32_t tot_tiles = gx * gy;
        rad_mtl_dispatch(s, "mtl_nax_gemm_q4_0_i8", 16, cdiv((int)tot_tiles, 16), 1, 64, 1, 1, bufs, 3, &p, sizeof(p));
    } else if (b >= 2 && b <= 16 && rad_mtl_has_nax() && (k & 31) == 0) {
        rad_mtl_dispatch(s, "mtl_nax_gemm_q4_0_i8_b16", cdiv(n, 32), cdiv(b, 16), 1, 64, 1, 1, bufs, 3, &p, sizeof(p));
    } else if (b >= 32) {
        if (b >= 64 && !rad_mtl_has_nax() && rad_mtl_ane_q4_linear_try(s, w, xq, find_xf32_slot(xq), y, n, k, b)) return 0;
        rad_mtl_dispatch(s, "mtl_gemm_q4_0_simdgroup_32x64", cdiv(n, 64), cdiv(b, 32), 1, 128, 1, 1, bufs, 3, &p, sizeof(p));
    } else if (b >= 17) {
        rad_mtl_dispatch(s, "mtl_gemm_q4_0_simdgroup", cdiv(n, 32), cdiv(b, 32), 1, 128, 1, 1, bufs, 3, &p, sizeof(p));
    } else if (b >= 9) {
        rad_mtl_dispatch(s, "mtl_gemm_q4_0_b16_sg", cdiv(n, 32), cdiv(b, 16), 1, 128, 1, 1, bufs, 3, &p, sizeof(p));
    } else if (b >= 2) {
        rad_mtl_dispatch(s, "mtl_gemm_q4_0_b8_sg", cdiv(n, 16), cdiv(b, 8), 1, 128, 1, 1, bufs, 3, &p, sizeof(p));
    } else {
        rad_mtl_dispatch(s, "mtl_gemm_q4_0_sudot4", cdiv(n, 16), cdiv(b, 8), 1, 128, 1, 1, bufs, 3, &p, sizeof(p));
    }
    return 0;
}
int rad_gemm_q4_0_wmma(hipStream_t s, const uint8_t* w, const void* xq, float* y, int n, int k, int b) {
    return rad_gemm_q4_0_sudot4(s, w, xq, y, n, k, b);
}
int rad_gemm_q8_0_sudot4(hipStream_t s, const uint8_t* w, const void* xq, float* y, int n, int k, int b) {
    GemmParams p{n, k, b, 1.0f};
    if (rad_mtl_has_nax() && (n & 31) == 0 && (k & 31) == 0 && n >= 32) {
        Xf16Slot* slot = (b >= 2) ? find_xf16_slot_entry(xq) : nullptr;
        void* xh = (slot != nullptr && slot->xh_valid != 0) ? (slot->ext_xh ? slot->ext_xh : slot->xh) : nullptr;
        if (n >= 100000) {
            if (b >= 2 && xh == nullptr && slot != nullptr) xh = rad_mtl_ensure_xf16_for_xq(s, xq, k, b);
            if (rad_mtl_try_q6_lm_head(s, w, xq, xh, y, n, k, b)) return 0;
        }
        bool want_i8 = slot != nullptr && ((g_flux_i8_mode > 0 && b >= 64) || (g_flux_i8_mode < 0 && prefill_i8_enabled() && (b >= 256 || (b >= 128 && slot->i8_valid != 0)))) && (k & 63) == 0 && (n & 63) == 0;
        if (want_i8) {
            void *xi8_p = nullptr, *sx_p = nullptr;
            ensure_slot_i8(s, slot, xh, k, b, xi8_p, sx_p);
            return rad_mtl_q8_direct_i8_prefill(s, w, xi8_p, sx_p, y, n, k, b);
        }
        void* wtp = get_cached_q8_tp(w, n, k);
        if (b == 1) {
            const void* tbufs[3] = {wtp, xq, y};
            rad_mtl_dispatch(s, "mtl_nax_gemv_q8_0_tp_b1", cdiv(n, 32), 1, 1, 128, 1, 1, tbufs, 3, &p, sizeof(p));
            return 0;
        }
        if (slot != nullptr && xh == nullptr) {
            xh = rad_mtl_ensure_xf16_for_xq(s, xq, k, b);
        }
        if (xh != nullptr) {
            const void* fbufs[3] = {wtp, xh, y};
            if (b <= 4) {
                rad_mtl_dispatch(s, "mtl_nax_gemv_q8_0_tp_b4", cdiv(n, 32), 1, 1, 128, 1, 1, fbufs, 3, &p, sizeof(p));
            } else if (b <= 16) {
                rad_mtl_dispatch(s, "mtl_nax_gemm_q8_0_tp_f16_b16", cdiv(n, 64), 1, 1, 128, 1, 1, fbufs, 3, &p, sizeof(p));
            } else if (b <= 32) {
                rad_mtl_dispatch(s, "mtl_nax_gemm_q8_0_tp_f16_b32", cdiv(n, 128), 1, 1, 128, 1, 1, fbufs, 3, &p, sizeof(p));
            } else {
                rad_mtl_dispatch(s, "mtl_nax_gemm_q8_0_tp_f16_pf", 16, cdiv((int)(cdiv(n, 64) * cdiv(b, 64)), 16), 1, 128, 1, 1, fbufs, 3, &p, sizeof(p));
            }
            return 0;
        }
    }
    if (!rad_mtl_has_nax() && ((b < 64 && rad_mtl_q8_soa_dispatch(s, w, xq, y, n, k, b)) || (b >= 64 && rad_mtl_nonnax_f16_gemm(s, w, xq, y, n, k, b, 1)))) return 0;
    const void* bufs[3] = {w, xq, y};
    rad_mtl_dispatch(s, "mtl_gemm_q8_0_sudot4", cdiv(n, 4), cdiv(b, 8), 1, 128, 1, 1, bufs, 3, &p, sizeof(p));
    return 0;
}
int rad_gemm_q8_soa_sudot4(hipStream_t s, const uint8_t* w, const void* xq, float* y, int n, int k, int b) {
    const void* bufs[3] = {w, xq, y};
    GemmParams p{n, k, b, 1.0f};
    if (b == 1) rad_mtl_dispatch(s, "mtl_gemv_q8_soa_b1", cdiv(n, 32), 1, 1, 128, 1, 1, bufs, 3, &p, sizeof(p));
    else if (b < 64) rad_mtl_dispatch(s, "mtl_gemm_q8_soa_b8_fast", cdiv(n, 16), cdiv(b, 8), 1, 128, 1, 1, bufs, 3, &p, sizeof(p));
    else rad_mtl_dispatch(s, "mtl_gemm_q8_soa_sudot4", cdiv(n, 4), cdiv(b, 8), 1, 128, 1, 1, bufs, 3, &p, sizeof(p));
    return 0;
}
int rad_embed_q8_0_norm(hipStream_t s, const uint8_t* tok_embd, const float* tok_norm, const int* d_tok, float* out, int n_embd) {
    const void* bufs[4] = {tok_embd, tok_norm, d_tok, out};
    EmbedParams p{n_embd, tok_norm != nullptr ? 1 : 0, 1};
    rad_mtl_dispatch(s, "mtl_embed_q8_0_norm_batch", 1, 1, 1, 256, 1, 1, bufs, 4, &p, sizeof(p));
    return 0;
}
int rad_embed_q8_0_norm_batch(hipStream_t s, const uint8_t* tok_embd, const float* tok_norm, const int* d_toks, float* out, int n_embd, int b) {
    g_flux_i8_mode = -1;
    const void* bufs[4] = {tok_embd, tok_norm, d_toks, out};
    EmbedParams p{n_embd, tok_norm != nullptr ? 1 : 0, b};
    rad_mtl_dispatch(s, "mtl_embed_q8_0_norm_batch", (uint32_t)b, 1, 1, 256, 1, 1, bufs, 4, &p, sizeof(p));
    return 0;
}
int rad_rmsnorm(hipStream_t s, const float* x, const float* w, float* y, int n, float eps) {
    const void* bufs[3] = {x, w, y};
    RmsNormParams p{n, 1, w != nullptr ? 1 : 0, eps};
    rad_mtl_dispatch(s, "mtl_rmsnorm_batch", 1, 1, 1, 256, 1, 1, bufs, 3, &p, sizeof(p));
    return 0;
}
int rad_rmsnorm_batch(hipStream_t s, const float* x, const float* w, float* y, int n, int b, float eps) {
    const void* bufs[3] = {x, w, y};
    RmsNormParams p{n, b, w != nullptr ? 1 : 0, eps};
    rad_mtl_dispatch(s, "mtl_rmsnorm_batch", (uint32_t)b, 1, 1, 256, 1, 1, bufs, 3, &p, sizeof(p));
    return 0;
}
int rad_mix_batch(hipStream_t s, const float* blocks, int n_blocks, int max_b, const float* cur, const float* query, const float* w0, const float* w1, const float* w2, float* out, int n_embd, int n_queries, int b, float eps);
int rad_attn_res_mix(hipStream_t s, const float* blocks, int n_blocks, const float* cur, const float* query, float* out, int n_embd, int n_queries) {
    return rad_mix_batch(s, blocks, n_blocks, 1, cur, query, nullptr, nullptr, nullptr, out, n_embd, n_queries, 1, 1e-6f);
}
int rad_mix_rmsnorm(hipStream_t s, const float* blocks, int n_blocks, const float* cur, const float* query, const float* w0, const float* w1, const float* w2, float* out, int n_embd, int n_queries, float eps) {
    return rad_mix_batch(s, blocks, n_blocks, 1, cur, query, w0, w1, w2, out, n_embd, n_queries, 1, eps);
}
int rad_mix_batch(hipStream_t s, const float* blocks, int n_blocks, int max_b, const float* cur, const float* query, const float* w0, const float* w1, const float* w2, float* out, int n_embd, int n_queries, int b, float eps) {
    const void* bufs[7] = {blocks, cur, query, w0, w1, w2, out};
    MixBatchParams p{n_blocks, max_b, n_embd, n_queries, w0 != nullptr, w1 != nullptr, w2 != nullptr, eps};
    if (n_queries == 1 && n_embd == 2304) {
        rad_mtl_dispatch(s, "mtl_mix_batch_1_576", 1, (uint32_t)b, 1, 576, 1, 1, bufs, 7, &p, sizeof(p));
        return 0;
    }
    if (n_queries == 3 && n_embd <= 3072 && (n_embd & 3) == 0) {
        rad_mtl_dispatch(s, "mtl_mix_batch_3", 1, (uint32_t)b, 1, 256, 1, 1, bufs, 7, &p, sizeof(p));
        return 0;
    }
    if (n_queries == 4 && w0 == nullptr && w1 == nullptr && w2 == nullptr && n_embd <= 3072 && (n_embd & 3) == 0) {
        rad_mtl_dispatch(s, "mtl_mix_batch_4", 1, (uint32_t)b, 1, 256, 1, 1, bufs, 7, &p, sizeof(p));
        return 0;
    }
    rad_mtl_dispatch(s, "mtl_mix_batch", (uint32_t)n_queries, (uint32_t)b, 1, 256, 1, 1, bufs, 7, &p, sizeof(p));
    return 0;
}
static void launch_loop_ctrl_down_nax_f16(hipStream_t s, const float* cur, const float* msg, const float* wd, float* h_buf, int n_embd, int rank, int max_b, int b) {
    int k2 = 2 * n_embd;
    size_t nx = (size_t)b * (size_t)k2;
    size_t nw = (size_t)rank * (size_t)k2;
    void* xh = grow_buf(g_tmp_xh, g_tmp_xh_cap, nx * 2u);
    NaxLoopNormF16Params np{n_embd, max_b, b};
    const void* nb[3] = {cur, msg, xh};
    rad_mtl_dispatch(s, "mtl_nax_loop_ctrl_norm_f16", (uint32_t)b, 1, 1, 256, 1, 1, nb, 3, &np, sizeof(np));
    void* wh = get_cached_w_f16(wd, nw);
    GemmParams gp{rank, k2, b, 1.0f};
    const void* mb[3] = {wh, xh, h_buf};
    if (rank <= 32 || (rank <= 128 && b <= 512)) {
        rad_mtl_dispatch(s, "mtl_nax_gemm_f16_pf32", cdiv(rank, 32), cdiv(b, 32), 1, 64, 1, 1, mb, 3, &gp, sizeof(gp));
    } else {
        rad_mtl_dispatch(s, "mtl_nax_gemm_f16_pf64", cdiv(rank, 64), cdiv(b, 64), 1, 128, 1, 1, mb, 3, &gp, sizeof(gp));
    }
}
static void launch_loop_ctrl_one(hipStream_t s, const float* cur, const float* msg, const float* wd, const float* wg, const float* wf, const float* nw, float* h_buf, float* out, int n_embd, int rank, int max_b, int b, float eps) {
    const void* b1[4] = {cur, msg, wd, h_buf};
    LoopCtrlParams p{n_embd, rank, max_b, b, nw != nullptr ? 1 : 0, eps};
    bool nax_down_up = (b >= 2 && b <= 64 && rad_mtl_has_nax() && rank == 64 && (n_embd & 63) == 0);
    if (!nax_down_up && b >= 32 && rad_mtl_has_nax() && (n_embd & 31) == 0) {
        launch_loop_ctrl_down_nax_f16(s, cur, msg, wd, h_buf, n_embd, rank, max_b, b);
    } else if (nax_down_up) {
        size_t xh_need = (size_t)(b + 16) * (size_t)(2 * n_embd) * 2u;
        void* xh = grow_buf_min(g_loop_xh, g_loop_xh_cap, xh_need, 3ULL * 32ULL * 4608ULL * 2ULL);
        void* hp = grow_buf_min(g_loop_part, g_loop_part_cap, 8u * (size_t)b * (size_t)rank * 4u, 12ULL * 16ULL * 64ULL * 4ULL);
        const void* nb[3] = {cur, msg, xh};
        rad_mtl_dispatch(s, "mtl_nax_loop_ctrl_norm1_f16", (uint32_t)b, 1, 1, 256, 1, 1, nb, 3, &p, sizeof(p));
        void* wdh = get_cached_w_f16(wd, (size_t)rank * (size_t)(2 * n_embd));
        const void* db[3] = {xh, wdh, hp};
        rad_mtl_dispatch(s, "mtl_nax_loop_ctrl_down_1_nax", cdiv(rank, 32), 8, cdiv(b, 16), 128, 1, 1, db, 3, &p, sizeof(p));
        size_t nwu = (size_t)n_embd * (size_t)rank;
        void* wgh = get_cached_w_f16(wg, nwu);
        void* wfh = get_cached_w_f16(wf, nwu);
        const void* fb2[6] = {cur, msg, hp, wgh, wfh, out};
        rad_mtl_dispatch(s, "mtl_nax_loop_ctrl_up_1_nax", cdiv(n_embd, 64), cdiv(b, 16), 1, 128, 1, 1, fb2, 6, &p, sizeof(p));
        if (nw != nullptr) {
            rad_rmsnorm_batch(s, out, nw, out, n_embd, b, eps);
        }
        return;
    } else if (b >= 32 && (n_embd & 31) == 0) {
        rad_mtl_dispatch(s, "mtl_loop_ctrl_down_sg32x64", cdiv(rank, 64), cdiv(b, 32), 1, 128, 1, 1, b1, 4, &p, sizeof(p));
    } else if (b >= 32 && (n_embd & 3) == 0) {
        rad_mtl_dispatch(s, "mtl_loop_ctrl_down_batch", cdiv(b, 4), 1, 1, 256, 1, 1, b1, 4, &p, sizeof(p));
    } else if (b == 1 && rad_mtl_has_nax() && (n_embd & 3) == 0) {
        const void* fb1[4] = {cur, msg, get_cached_w_f16(wd, (size_t)rank * (size_t)(2 * n_embd)), h_buf};
        rad_mtl_dispatch(s, "mtl_nax_loop_ctrl_down_1_f16", (uint32_t)rank, 1, 1, 128, 1, 1, fb1, 4, &p, sizeof(p));
    } else {
        rad_mtl_dispatch(s, "mtl_loop_ctrl_down", (uint32_t)rank, (uint32_t)b, 1, 64, 1, 1, b1, 4, &p, sizeof(p));
    }
    if (b >= 32 && rad_mtl_has_nax() && rank == 64 && (n_embd & 63) == 0) {
        size_t nwu = (size_t)n_embd * (size_t)rank;
        void* wgh = get_cached_w_f16(wg, nwu);
        void* wfh = get_cached_w_f16(wf, nwu);
        const void* fb2[6] = {cur, msg, h_buf, wgh, wfh, out};
        rad_mtl_dispatch(s, "mtl_nax_loop_ctrl_up_1_pf", cdiv(n_embd, 64), cdiv(b, 64), 1, 128, 1, 1, fb2, 6, &p, sizeof(p));
    } else if (b >= 1 && rad_mtl_has_nax() && (rank & 3) == 0 && rank <= 128) {
        size_t nwu = (size_t)n_embd * (size_t)rank;
        void* wgh = get_cached_w_f16(wg, nwu);
        void* wfh = get_cached_w_f16(wf, nwu);
        const void* fb2[6] = {cur, msg, h_buf, wgh, wfh, out};
        rad_mtl_dispatch(s, "mtl_nax_loop_ctrl_up_1_f16", cdiv(n_embd, 64), cdiv(b, 8), 1, 64, 1, 1, fb2, 6, &p, sizeof(p));
    } else if (b >= 4) {
        const void* b2[6] = {cur, msg, h_buf, wg, wf, out};
        rad_mtl_dispatch(s, "mtl_loop_ctrl_up_fast_b4", cdiv(n_embd, 128), cdiv(b, 4), 1, 128, 1, 1, b2, 6, &p, sizeof(p));
    } else {
        const void* b2[6] = {cur, msg, h_buf, wg, wf, out};
        rad_mtl_dispatch(s, "mtl_loop_ctrl_up_fast", cdiv(n_embd, 128), (uint32_t)b, 1, 128, 1, 1, b2, 6, &p, sizeof(p));
    }
    if (nw != nullptr) {
        rad_rmsnorm_batch(s, out, nw, out, n_embd, b, eps);
    }
}
static void launch_loop_ctrl_three(hipStream_t s, const float* cur0, const float* cur1, const float* cur2, const float* msgs, const float* wd0, const float* wd1, const float* wd2, const float* wg0, const float* wg1, const float* wg2, const float* wf0, const float* wf1, const float* wf2, const float* nw0, const float* nw1, const float* nw2, float* out0, float* out1, float* out2, int n_embd, int rank, int max_b, int b, float eps) {
    float* h3 = get_loop_h3();
    LoopCtrlParams p{n_embd, rank, max_b, b, 1, eps};
    const void* b1[8] = {cur0, cur1, cur2, msgs, wd0, wd1, wd2, h3};
    bool nax_down_up = (b >= 2 && b <= 64 && rad_mtl_has_nax() && rank == 64 && (n_embd & 63) == 0);
    if (!nax_down_up && b >= 32 && rad_mtl_has_nax() && rank == 64 && (n_embd & 63) == 0) {
        void* xh = grow_buf(g_loop_xh, g_loop_xh_cap, 3u * (size_t)(b + 16) * (size_t)(2 * n_embd) * 2u);
        const void* nb[5] = {cur0, cur1, cur2, msgs, xh};
        rad_mtl_dispatch(s, "mtl_nax_loop_ctrl_norm3_f16", (uint32_t)b, 3, 1, 256, 1, 1, nb, 5, &p, sizeof(p));
        size_t nwd = (size_t)rank * (size_t)(2 * n_embd);
        const void* db[5] = {xh, get_cached_w_f16(wd0, nwd), get_cached_w_f16(wd1, nwd), get_cached_w_f16(wd2, nwd), h3};
        rad_mtl_dispatch(s, "mtl_nax_loop_ctrl_down_3_pf", cdiv(rank, 32), cdiv(b, 64), 3, 128, 1, 1, db, 5, &p, sizeof(p));
    } else if (nax_down_up) {
        void* xh = grow_buf_min(g_loop_xh, g_loop_xh_cap, 3u * (size_t)(b + 16) * (size_t)(2 * n_embd) * 2u, 3ULL * 32ULL * 4608ULL * 2ULL);
        void* hp = grow_buf_min(g_loop_part, g_loop_part_cap, 12u * (size_t)b * (size_t)rank * 4u, 12ULL * 16ULL * 64ULL * 4ULL);
        const void* nb[5] = {cur0, cur1, cur2, msgs, xh};
        rad_mtl_dispatch(s, "mtl_nax_loop_ctrl_norm3_f16", (uint32_t)b, 3, 1, 256, 1, 1, nb, 5, &p, sizeof(p));
        size_t nwd = (size_t)rank * (size_t)(2 * n_embd);
        const void* db[5] = {xh, get_cached_w_f16(wd0, nwd), get_cached_w_f16(wd1, nwd), get_cached_w_f16(wd2, nwd), hp};
        rad_mtl_dispatch(s, "mtl_nax_loop_ctrl_down_3_nax", cdiv(rank, 32), 4, 3u * cdiv(b, 16), 128, 1, 1, db, 5, &p, sizeof(p));
        size_t nw = (size_t)n_embd * (size_t)rank;
        const void* fb2[14] = {cur0, cur1, cur2, msgs, hp, get_cached_w_f16(wg0, nw), get_cached_w_f16(wg1, nw), get_cached_w_f16(wg2, nw), get_cached_w_f16(wf0, nw), get_cached_w_f16(wf1, nw), get_cached_w_f16(wf2, nw), out0, out1, out2};
        rad_mtl_dispatch(s, "mtl_nax_loop_ctrl_up_3_nax", cdiv(n_embd, 64), cdiv(b, 16), 3, 128, 1, 1, fb2, 14, &p, sizeof(p));
        RmsNormParams np{n_embd, b, 1, eps};
        const void* b3[6] = {out0, out1, out2, nw0, nw1, nw2};
        rad_mtl_dispatch(s, "mtl_rmsnorm_batch_3", (uint32_t)b, 3, 1, 256, 1, 1, b3, 6, &np, sizeof(np));
        return;
    } else if (b >= 32 && (n_embd & 31) == 0) {
        rad_mtl_dispatch(s, "mtl_loop_ctrl_down_3_sg32x64", cdiv(rank, 64), cdiv(b, 32), 3, 128, 1, 1, b1, 8, &p, sizeof(p));
    } else if (b >= 32 && (n_embd & 3) == 0) {
        rad_mtl_dispatch(s, "mtl_loop_ctrl_down_3_batch", cdiv(b, 4), 3, 1, 256, 1, 1, b1, 8, &p, sizeof(p));
    } else if (b >= 1 && rad_mtl_has_nax() && (n_embd & 3) == 0 && n_embd <= 3072) {
        size_t nwd = (size_t)rank * (size_t)(2 * n_embd);
        const void* fb1[8] = {cur0, cur1, cur2, msgs, get_cached_w_f16(wd0, nwd), get_cached_w_f16(wd1, nwd), get_cached_w_f16(wd2, nwd), h3};
        if (b == 1) rad_mtl_dispatch(s, "mtl_nax_loop_ctrl_down_3_f16_b1", (uint32_t)rank, 1, 3, 128, 1, 1, fb1, 8, &p, sizeof(p));
        else rad_mtl_dispatch(s, "mtl_nax_loop_ctrl_down_3_f16", cdiv(rank, 8), cdiv(b, 4), 3, 256, 1, 1, fb1, 8, &p, sizeof(p));
    } else if (b >= 4 && (n_embd & 3) == 0 && n_embd <= 3072) {
        rad_mtl_dispatch(s, "mtl_loop_ctrl_down_3_b16", cdiv(rank, 8), cdiv(b, 2), 3, 256, 1, 1, b1, 8, &p, sizeof(p));
    } else {
        rad_mtl_dispatch(s, "mtl_loop_ctrl_down_3", (uint32_t)rank, (uint32_t)b, 3, 64, 1, 1, b1, 8, &p, sizeof(p));
    }
    if (b >= 32 && rad_mtl_has_nax() && rank == 64 && (n_embd & 63) == 0) {
        size_t nw = (size_t)n_embd * (size_t)rank;
        const void* fb2[14] = {cur0, cur1, cur2, msgs, h3, get_cached_w_f16(wg0, nw), get_cached_w_f16(wg1, nw), get_cached_w_f16(wg2, nw), get_cached_w_f16(wf0, nw), get_cached_w_f16(wf1, nw), get_cached_w_f16(wf2, nw), out0, out1, out2};
        rad_mtl_dispatch(s, "mtl_nax_loop_ctrl_up_3_pf", cdiv(n_embd, 64), cdiv(b, 64), 3, 128, 1, 1, fb2, 14, &p, sizeof(p));
    } else if (b >= 1 && rad_mtl_has_nax() && (rank & 3) == 0 && rank <= 128) {
        size_t nw = (size_t)n_embd * (size_t)rank;
        const void* fb2[14] = {cur0, cur1, cur2, msgs, h3, get_cached_w_f16(wg0, nw), get_cached_w_f16(wg1, nw), get_cached_w_f16(wg2, nw), get_cached_w_f16(wf0, nw), get_cached_w_f16(wf1, nw), get_cached_w_f16(wf2, nw), out0, out1, out2};
        rad_mtl_dispatch(s, "mtl_nax_loop_ctrl_up_3_f16", cdiv(n_embd, 64), cdiv(b, 8), 3, 64, 1, 1, fb2, 14, &p, sizeof(p));
    } else if (b >= 4) {
        const void* b2[14] = {cur0, cur1, cur2, msgs, h3, wg0, wg1, wg2, wf0, wf1, wf2, out0, out1, out2};
        rad_mtl_dispatch(s, "mtl_loop_ctrl_up_3_b4", cdiv(n_embd, 128), cdiv(b, 4), 3, 128, 1, 1, b2, 14, &p, sizeof(p));
    } else {
        const void* b2[14] = {cur0, cur1, cur2, msgs, h3, wg0, wg1, wg2, wf0, wf1, wf2, out0, out1, out2};
        rad_mtl_dispatch(s, "mtl_loop_ctrl_up_3", cdiv(n_embd, 128), (uint32_t)b, 3, 128, 1, 1, b2, 14, &p, sizeof(p));
    }
    RmsNormParams np{n_embd, b, 1, eps};
    const void* b3[6] = {out0, out1, out2, nw0, nw1, nw2};
    rad_mtl_dispatch(s, "mtl_rmsnorm_batch_3", (uint32_t)b, 3, 1, 256, 1, 1, b3, 6, &np, sizeof(np));
}
int rad_loop_ctrl(hipStream_t s, const float* cur, const float* msg, const float* w_down, const float* w_gain, const float* w_forget, float* h_buf, float* out, int n_embd, int rank) {
    launch_loop_ctrl_one(s, cur, msg, w_down, w_gain, w_forget, nullptr, h_buf, out, n_embd, rank, 1, 1, 1e-6f);
    return 0;
}
int rad_loop_ctrl_1_norm(hipStream_t s, const float* cur, const float* msg, const float* wd, const float* wg, const float* wf, const float* nw, float* h_buf, float* out, int n_embd, int rank, float eps) {
    launch_loop_ctrl_one(s, cur, msg, wd, wg, wf, nw, h_buf, out, n_embd, rank, 1, 1, eps);
    return 0;
}
int rad_loop_ctrl_1_norm_batch(hipStream_t s, const float* cur, const float* msg, const float* wd, const float* wg, const float* wf, const float* nw, float* h_buf, float* out, int n_embd, int rank, int max_b, int b, float eps) {
    launch_loop_ctrl_one(s, cur, msg, wd, wg, wf, nw, h_buf, out, n_embd, rank, max_b, b, eps);
    return 0;
}
int rad_loop_ctrl_3_norm(hipStream_t s, const float* cur0, const float* cur1, const float* cur2, const float* msgs, const float* wd0, const float* wd1, const float* wd2, const float* wg0, const float* wg1, const float* wg2, const float* wf0, const float* wf1, const float* wf2, const float* nw0, const float* nw1, const float* nw2, float* h_buf, float* out0, float* out1, float* out2, int n_embd, int rank, float eps) {
    (void)h_buf;
    launch_loop_ctrl_three(s, cur0, cur1, cur2, msgs, wd0, wd1, wd2, wg0, wg1, wg2, wf0, wf1, wf2, nw0, nw1, nw2, out0, out1, out2, n_embd, rank, 1, 1, eps);
    return 0;
}
int rad_loop_ctrl_3_norm_batch(hipStream_t s, const float* cur0, const float* cur1, const float* cur2, const float* msgs, const float* wd0, const float* wd1, const float* wd2, const float* wg0, const float* wg1, const float* wg2, const float* wf0, const float* wf1, const float* wf2, const float* nw0, const float* nw1, const float* nw2, float* h_buf, float* out0, float* out1, float* out2, int n_embd, int rank, int max_b, int b, float eps) {
    (void)h_buf;
    launch_loop_ctrl_three(s, cur0, cur1, cur2, msgs, wd0, wd1, wd2, wg0, wg1, wg2, wf0, wf1, wf2, nw0, nw1, nw2, out0, out1, out2, n_embd, rank, max_b, b, eps);
    return 0;
}
int rad_shortconv(hipStream_t s, const float* cur, const float* weight, const float* dynamic, float* hist, float* out, int n_channels, int n_heads_dyn) {
    const void* bufs[5] = {cur, weight, dynamic, hist, out};
    ShortConvParams p{n_channels, n_heads_dyn, dynamic != nullptr ? 1 : 0};
    rad_mtl_dispatch(s, "mtl_shortconv", cdiv(n_channels, 256), 1, 1, 256, 1, 1, bufs, 5, &p, sizeof(p));
    return 0;
}
static void dispatch_shortconv_res(hipStream_t s, float* raw, const float* conv_w, float* hist, float* snap, const float* add_src, float* block_dst, float* out, int n_embd, int b, int clear_raw) {
    ShortConvResBatchParams p{n_embd, b, snap != nullptr ? 1 : 0, block_dst != nullptr ? 1 : 0, clear_raw};
    if (b >= 16) {
        const void* bufs[7] = {raw, conv_w, hist, snap, add_src, block_dst, out};
        rad_mtl_dispatch(s, "mtl_shortconv_res_par", cdiv(n_embd, 256), (uint32_t)b, 1, 256, 1, 1, bufs, 7, &p, sizeof(p));
        const void* hbufs[2] = {raw, hist};
        rad_mtl_dispatch(s, "mtl_shortconv_hist_update", cdiv(n_embd, 256), 1, 1, 256, 1, 1, hbufs, 2, &p, sizeof(p));
        if (clear_raw) {
            rad_mtl_blit_zero(s, raw, (size_t)b * (size_t)n_embd * 4u);
        }
        return;
    }
    const void* bufs[7] = {raw, conv_w, hist, snap, add_src, block_dst, out};
    rad_mtl_dispatch(s, "mtl_shortconv_res_batch_snap", cdiv(n_embd, 256), 1, 1, 256, 1, 1, bufs, 7, &p, sizeof(p));
}
int rad_shortconv_res_batch(hipStream_t s, const float* raw, const float* conv_w, float* hist, const float* add_src, float* block_dst, float* out, int n_embd, int b) {
    dispatch_shortconv_res(s, const_cast<float*>(raw), conv_w, hist, nullptr, add_src, block_dst, out, n_embd, b, 0);
    return 0;
}
int rad_shortconv_res_batch_snap(hipStream_t s, const float* raw, const float* conv_w, float* hist, float* snap, const float* add_src, float* block_dst, float* out, int n_embd, int b) {
    dispatch_shortconv_res(s, const_cast<float*>(raw), conv_w, hist, snap, add_src, block_dst, out, n_embd, b, 0);
    return 0;
}
int rad_shortconv_res_batch_snap_clear(hipStream_t s, float* raw, const float* conv_w, float* hist, float* snap, const float* add_src, float* block_dst, float* out, int n_embd, int b) {
    dispatch_shortconv_res(s, raw, conv_w, hist, snap, add_src, block_dst, out, n_embd, b, 1);
    return 0;
}
int rad_shortconv_res_multi(hipStream_t s, const float* raw, const float* conv_w, float* hist_pool, const float* add_src, float* block_dst, float* out, const int* d_seq_ids, int n_embd, int b) {
    const void* bufs[8] = {raw, conv_w, hist_pool, nullptr, add_src, block_dst, out, d_seq_ids};
    ShortConvResMultiParams p{n_embd, b, 1, 0, block_dst != nullptr ? 1 : 0, 0};
    rad_mtl_dispatch(s, "mtl_shortconv_res_multi_snap", cdiv(n_embd, 256), (uint32_t)b, 1, 256, 1, 1, bufs, 8, &p, sizeof(p));
    return 0;
}
int rad_shortconv_res_multi_clear(hipStream_t s, float* raw, const float* conv_w, float* hist_pool, const float* add_src, float* block_dst, float* out, const int* d_seq_ids, int n_embd, int b) {
    const void* bufs[8] = {raw, conv_w, hist_pool, nullptr, add_src, block_dst, out, d_seq_ids};
    ShortConvResMultiParams p{n_embd, b, 1, 0, block_dst != nullptr ? 1 : 0, 1};
    rad_mtl_dispatch(s, "mtl_shortconv_res_multi_snap", cdiv(n_embd, 256), (uint32_t)b, 1, 256, 1, 1, bufs, 8, &p, sizeof(p));
    return 0;
}
int rad_shortconv_res_multi_snap(hipStream_t s, const float* raw, const float* conv_w, float* hist_pool, float* snap_pool, const float* add_src, float* block_dst, float* out, const int* d_seq_ids, int n_embd, int n_users, int k_len) {
    const void* bufs[8] = {raw, conv_w, hist_pool, snap_pool, add_src, block_dst, out, d_seq_ids};
    ShortConvResMultiParams p{n_embd, n_users, k_len, snap_pool != nullptr ? 1 : 0, block_dst != nullptr ? 1 : 0, 0};
    rad_mtl_dispatch(s, "mtl_shortconv_res_multi_snap", cdiv(n_embd, 256), (uint32_t)n_users, 1, 256, 1, 1, bufs, 8, &p, sizeof(p));
    return 0;
}
int rad_shortconv_res_multi_snap_clear(hipStream_t s, float* raw, const float* conv_w, float* hist_pool, float* snap_pool, const float* add_src, float* block_dst, float* out, const int* d_seq_ids, int n_embd, int n_users, int k_len) {
    const void* bufs[8] = {raw, conv_w, hist_pool, snap_pool, add_src, block_dst, out, d_seq_ids};
    ShortConvResMultiParams p{n_embd, n_users, k_len, snap_pool != nullptr ? 1 : 0, block_dst != nullptr ? 1 : 0, 1};
    rad_mtl_dispatch(s, "mtl_shortconv_res_multi_snap", cdiv(n_embd, 256), (uint32_t)n_users, 1, 256, 1, 1, bufs, 8, &p, sizeof(p));
    return 0;
}
int rad_qkvrg_gemm_sudot4(hipStream_t s, const uint8_t* wq, const uint8_t* wk, const uint8_t* wv, const uint8_t* wr, const uint8_t* wg, const uint16_t* wsink, const uint16_t* wkdyn, const uint16_t* wvdyn, const void* xq0, const void* xq1, const void* xq2, const float* x0, const float* x1, const float* x2, float* q, float* k, float* v, float* r, float* g, float* sinks, float* kdyn, float* vdyn, int k_dim, int q_dim, int kv_dim, int r_dim, int n_head, int dyn_dim, int b, int is_q4) {
    bool can_fused_q4_b64 = is_q4 && b >= 2 && b <= 128 && rad_mtl_has_nax() && (k_dim & 31) == 0 && (q_dim & 31) == 0 && (kv_dim & 31) == 0 && (r_dim & 31) == 0 && g_tp_q4.count(wq) > 0 && g_tp_q4.count(wk) > 0 && g_tp_q4.count(wv) > 0 && g_tp_q4.count(wr) > 0 && g_tp_q4.count(wg) > 0 && find_xf16_slot(xq0) != nullptr && find_xf16_slot(xq1) != nullptr && find_xf16_slot(xq2) != nullptr;
    bool can_fused_q8_b64 = !is_q4 && b >= 2 && b <= 128 && rad_mtl_has_nax() && (k_dim & 31) == 0 && (q_dim & 31) == 0 && (kv_dim & 31) == 0 && (r_dim & 31) == 0 && find_xf16_slot(xq0) != nullptr && find_xf16_slot(xq1) != nullptr && find_xf16_slot(xq2) != nullptr;
    if (!can_fused_q4_b64 && !can_fused_q8_b64 && b > 16 && (is_q4 || (rad_mtl_has_nax() && (k_dim & 31) == 0 && (q_dim & 31) == 0 && (kv_dim & 31) == 0 && (r_dim & 31) == 0 && r_dim >= 384))) {
        if (is_q4) {
            rad_gemm_q4_0_sudot4(s, wq, xq0, q, q_dim, k_dim, b);
            rad_gemm_q4_0_sudot4(s, wk, xq1, k, kv_dim, k_dim, b);
            rad_gemm_q4_0_sudot4(s, wv, xq2, v, kv_dim, k_dim, b);
            rad_gemm_q4_0_sudot4(s, wr, xq0, r, r_dim, k_dim, b);
            rad_gemm_q4_0_sudot4(s, wg, xq0, g, q_dim, k_dim, b);
        } else {
            rad_gemm_q8_0_sudot4(s, wq, xq0, q, q_dim, k_dim, b);
            rad_gemm_q8_0_sudot4(s, wk, xq1, k, kv_dim, k_dim, b);
            rad_gemm_q8_0_sudot4(s, wv, xq2, v, kv_dim, k_dim, b);
            rad_gemm_q8_0_sudot4(s, wr, xq0, r, r_dim, k_dim, b);
            rad_gemm_q8_0_sudot4(s, wg, xq0, g, q_dim, k_dim, b);
        }
        rad_gemm_bf16(s, wsink, x0, sinks, n_head, k_dim, b);
        if (dyn_dim > 0) {
            rad_gemm_bf16(s, wkdyn, x1, kdyn, dyn_dim, k_dim, b);
            rad_gemm_bf16(s, wvdyn, x2, vdyn, dyn_dim, k_dim, b);
        }
        return 0;
    }
    const void* bufs[22] = {wq, wk, wv, wr, wg, wsink, wkdyn, wvdyn, xq0, xq1, xq2, x0, x1, x2, q, k, v, r, g, sinks, kdyn, vdyn};
    QkvrgParams p{k_dim, q_dim, kv_dim, r_dim, n_head, dyn_dim, b, is_q4};
    int o5 = q_dim + 2 * kv_dim + r_dim + q_dim;
    int tail_tot = n_head + 2 * dyn_dim;
    int tot = o5 + tail_tot;
    bool aligned32 = ((q_dim & 31) == 0 && (kv_dim & 31) == 0 && (r_dim & 31) == 0);
    bool all_tp = is_q4 && aligned32 && rad_mtl_has_nax() && (k_dim & 31) == 0
        && g_tp_q4.count(wq) > 0 && g_tp_q4.count(wk) > 0 && g_tp_q4.count(wv) > 0
        && g_tp_q4.count(wr) > 0 && g_tp_q4.count(wg) > 0;
    if (all_tp && b == 1) {
        const void* qbufs[22] = {wq, wk, wv, wr, wg, xq0, xq1, xq2, q, k, v, r, g, wsink, wkdyn, wvdyn, x0, x1, x2, sinks, kdyn, vdyn};
        rad_mtl_dispatch(s, "mtl_nax_qkvrg_q4_tp_b1", cdiv(o5, 32) + cdiv(tail_tot, 4), 1, 1, 128, 1, 1, qbufs, 22, &p, sizeof(p));
        return 0;
    }
    if (all_tp && b >= 2 && b <= 128) {
        void* xh0 = find_xf16_slot(xq0);
        void* xh1 = find_xf16_slot(xq1);
        void* xh2 = find_xf16_slot(xq2);
        if (xh0 && xh1 && xh2) {
            const void* fbufs[22] = {wq, wk, wv, wr, wg, xh0, xh1, xh2, q, k, v, r, g, wsink, wkdyn, wvdyn, x0, x1, x2, sinks, kdyn, vdyn};
            if (b <= 16) rad_mtl_dispatch(s, "mtl_nax_qkvrg_q4_tp_f16_b16", cdiv(o5, 32) + (uint32_t)tail_tot, 1, 1, 128, 1, 1, fbufs, 22, &p, sizeof(p));
            else if (b <= 32) rad_mtl_dispatch(s, "mtl_nax_qkvrg_q4_tp_f16_b32", cdiv(o5, 32) + (uint32_t)tail_tot, 1, 1, 128, 1, 1, fbufs, 22, &p, sizeof(p));
            else rad_mtl_dispatch(s, "mtl_nax_qkvrg_q4_tp_f16_b16", cdiv(o5, 32) + (uint32_t)tail_tot, cdiv(b, 16), 1, 128, 1, 1, fbufs, 22, &p, sizeof(p));
            return 0;
        }
    }
    if (!is_q4 && aligned32 && rad_mtl_has_nax() && (k_dim & 31) == 0) {
        void* wqt = get_cached_q8_tp(wq, q_dim, k_dim);
        void* wkt = get_cached_q8_tp(wk, kv_dim, k_dim);
        void* wvt = get_cached_q8_tp(wv, kv_dim, k_dim);
        void* wrt = get_cached_q8_tp(wr, r_dim, k_dim);
        void* wgt = get_cached_q8_tp(wg, q_dim, k_dim);
        if (b == 1) {
            const void* qbufs[13] = {wqt, wkt, wvt, wrt, wgt, xq0, xq1, xq2, q, k, v, r, g};
            rad_mtl_dispatch(s, "mtl_nax_qkvrg_q8_tp_b1", cdiv(o5, 32), 1, 1, 128, 1, 1, qbufs, 13, &p, sizeof(p));
            const void* tbufs[9] = {wsink, wkdyn, wvdyn, x0, x1, x2, sinks, kdyn, vdyn};
            rad_mtl_dispatch(s, "mtl_qkvrg_bf16_tail", cdiv(tail_tot, 4), 1, 1, 128, 1, 1, tbufs, 9, &p, sizeof(p));
            return 0;
        }
        if (b >= 2 && b <= 128) {
            void* xh0 = find_xf16_slot(xq0);
            void* xh1 = find_xf16_slot(xq1);
            void* xh2 = find_xf16_slot(xq2);
            if (xh0 && xh1 && xh2) {
                const void* fbufs[22] = {wqt, wkt, wvt, wrt, wgt, xh0, xh1, xh2, q, k, v, r, g, wsink, wkdyn, wvdyn, x0, x1, x2, sinks, kdyn, vdyn};
                rad_mtl_dispatch(s, "mtl_nax_qkvrg_q8_tp_f16_b16", cdiv(o5, 32) + (uint32_t)tail_tot, cdiv(b, 16), 1, 128, 1, 1, fbufs, 22, &p, sizeof(p));
                return 0;
            }
        }
    }
    if (is_q4 && b == 1 && (k_dim >> 5) <= 72 && aligned32) {
        rad_mtl_dispatch(s, "mtl_qkvrg_gemv_q4_b1", cdiv(o5, 32), 1, 1, 128, 1, 1, bufs, 22, &p, sizeof(p));
        const void* tbufs[9] = {wsink, wkdyn, wvdyn, x0, x1, x2, sinks, kdyn, vdyn};
        rad_mtl_dispatch(s, "mtl_qkvrg_bf16_tail", cdiv(tail_tot, 4), 1, 1, 128, 1, 1, tbufs, 9, &p, sizeof(p));
    } else if (is_q4 && b >= 3 && aligned32 && rad_mtl_has_nax() && (k_dim & 31) == 0) {
        rad_mtl_dispatch(s, "mtl_nax_qkvrg_q4_i8", cdiv(o5, 32), cdiv(b, 16), 1, 64, 1, 1, bufs, 22, &p, sizeof(p));
        const void* tbufs[9] = {wsink, wkdyn, wvdyn, x0, x1, x2, sinks, kdyn, vdyn};
        if (b <= 16) {
            rad_mtl_dispatch(s, "mtl_qkvrg_bf16_tail_b16", (uint32_t)tail_tot, cdiv(b, 8), 1, 128, 1, 1, tbufs, 9, &p, sizeof(p));
        } else {
            rad_mtl_dispatch(s, "mtl_qkvrg_bf16_tail", cdiv(tail_tot, 4), cdiv(b, 8), 1, 128, 1, 1, tbufs, 9, &p, sizeof(p));
        }
    } else if (is_q4 && b >= 9 && b <= 16 && aligned32) {
        rad_mtl_dispatch(s, "mtl_qkvrg_gemm_q4_b16_sg", cdiv(o5, 32), cdiv(b, 16), 1, 128, 1, 1, bufs, 22, &p, sizeof(p));
        const void* tbufs[9] = {wsink, wkdyn, wvdyn, x0, x1, x2, sinks, kdyn, vdyn};
        if ((k_dim & 3) == 0) {
            rad_mtl_dispatch(s, "mtl_qkvrg_bf16_tail_b16", (uint32_t)tail_tot, cdiv(b, 8), 1, 128, 1, 1, tbufs, 9, &p, sizeof(p));
        } else {
            rad_mtl_dispatch(s, "mtl_qkvrg_bf16_tail", cdiv(tail_tot, 4), cdiv(b, 8), 1, 128, 1, 1, tbufs, 9, &p, sizeof(p));
        }
    } else if (is_q4 && b >= 2 && aligned32) {
        rad_mtl_dispatch(s, "mtl_qkvrg_gemm_q4_b8_sg", cdiv(o5, 32), cdiv(b, 8), 1, 128, 1, 1, bufs, 22, &p, sizeof(p));
        const void* tbufs[9] = {wsink, wkdyn, wvdyn, x0, x1, x2, sinks, kdyn, vdyn};
        if (b <= 16 && (k_dim & 3) == 0) {
            rad_mtl_dispatch(s, "mtl_qkvrg_bf16_tail_b16", (uint32_t)tail_tot, cdiv(b, 8), 1, 128, 1, 1, tbufs, 9, &p, sizeof(p));
        } else {
            rad_mtl_dispatch(s, "mtl_qkvrg_bf16_tail", cdiv(tail_tot, 4), cdiv(b, 8), 1, 128, 1, 1, tbufs, 9, &p, sizeof(p));
        }
    } else {
        rad_mtl_dispatch(s, "mtl_qkvrg_gemm_sudot4", cdiv(tot, 16), cdiv(b, 8), 1, 128, 1, 1, bufs, 22, &p, sizeof(p));
    }
    return 0;
}
int rad_qkvrg_gemm_q4_wmma(hipStream_t s, const uint8_t* wq, const uint8_t* wk, const uint8_t* wv, const uint8_t* wr, const uint8_t* wg, const uint16_t* wsink, const uint16_t* wkdyn, const uint16_t* wvdyn, const void* xq0, const void* xq1, const void* xq2, const float* x0, const float* x1, const float* x2, float* q, float* k, float* v, float* r, float* g, float* sinks, float* kdyn, float* vdyn, int k_dim, int q_dim, int kv_dim, int r_dim, int n_head, int dyn_dim, int b) {
    return rad_qkvrg_gemm_sudot4(s, wq, wk, wv, wr, wg, wsink, wkdyn, wvdyn, xq0, xq1, xq2, x0, x1, x2, q, k, v, r, g, sinks, kdyn, vdyn, k_dim, q_dim, kv_dim, r_dim, n_head, dyn_dim, b, 1);
}
int rad_qkvrg_gemv(hipStream_t s, const uint8_t* wq, const uint8_t* wk, const uint8_t* wv, const uint8_t* wrel, const uint8_t* wgate, const uint16_t* wsink, const uint16_t* wkdyn, const uint16_t* wvdyn, const float* inp0, const float* inp1, const float* inp2, float* q_out, float* k_out, float* v_out, float* r_out, float* gate_out, float* sink_out, float* kdyn_out, float* vdyn_out, int k_dim, int q_dim, int kv_dim, int r_dim, int n_head, int dyn_dim) {
    rad_gemv_q8_0(s, wq, inp0, q_out, q_dim, k_dim);
    rad_gemv_q8_0(s, wk, inp1, k_out, kv_dim, k_dim);
    rad_gemv_q8_0(s, wv, inp2, v_out, kv_dim, k_dim);
    rad_gemv_q8_0(s, wrel, inp0, r_out, r_dim, k_dim);
    rad_gemv_q8_0(s, wgate, inp0, gate_out, q_dim, k_dim);
    rad_gemv_bf16(s, wsink, inp0, sink_out, n_head, k_dim);
    if (dyn_dim > 0) {
        rad_gemv_bf16(s, wkdyn, inp1, kdyn_out, dyn_dim, k_dim);
        rad_gemv_bf16(s, wvdyn, inp2, vdyn_out, dyn_dim, k_dim);
    }
    return 0;
}
int rad_qkvrg_gemm(hipStream_t s, const uint8_t* wq, const uint8_t* wk, const uint8_t* wv, const uint8_t* wrel, const uint8_t* wgate, const uint16_t* wsink, const uint16_t* wkdyn, const uint16_t* wvdyn, const float* inp0, const float* inp1, const float* inp2, float* q_out, float* k_out, float* v_out, float* r_out, float* gate_out, float* sink_out, float* kdyn_out, float* vdyn_out, int k_dim, int q_dim, int kv_dim, int r_dim, int n_head, int dyn_dim, int b) {
    rad_gemm_q8_0(s, wq, inp0, q_out, q_dim, k_dim, b);
    rad_gemm_q8_0(s, wk, inp1, k_out, kv_dim, k_dim, b);
    rad_gemm_q8_0(s, wv, inp2, v_out, kv_dim, k_dim, b);
    rad_gemm_q8_0(s, wrel, inp0, r_out, r_dim, k_dim, b);
    rad_gemm_q8_0(s, wgate, inp0, gate_out, q_dim, k_dim, b);
    rad_gemm_bf16(s, wsink, inp0, sink_out, n_head, k_dim, b);
    if (dyn_dim > 0) {
        rad_gemm_bf16(s, wkdyn, inp1, kdyn_out, dyn_dim, k_dim, b);
        rad_gemm_bf16(s, wvdyn, inp2, vdyn_out, dyn_dim, k_dim, b);
    }
    return 0;
}
int rad_wo_conv_res_q4_batch_snap(hipStream_t s, const uint8_t* w, const void* xq, const float* conv_w, float* hist, float* snap, const float* add_src, float* block_dst, float* out, int n_embd, int q_dim, int b) {
    const void* bufs[8] = {w, xq, conv_w, hist, snap, add_src, block_dst, out};
    WoConvResParams p{n_embd, q_dim, b, 1, snap != nullptr ? 1 : 0, block_dst != nullptr ? 1 : 0};
    if (g_tp_q4.count(w) > 0 && rad_mtl_has_nax() && (q_dim & 31) == 0) {
        if (b == 1) {
            rad_mtl_dispatch(s, "mtl_nax_wo_conv_res_q4_tp_b1", cdiv(n_embd, 32), 1, 1, 256, 1, 1, bufs, 8, &p, sizeof(p));
            return 0;
        }
        void* xh = find_xf16_slot(xq);
        if (xh != nullptr && b <= 16) {
            const void* fbufs[8] = {w, xh, conv_w, hist, snap, add_src, block_dst, out};
            rad_mtl_dispatch(s, "mtl_nax_wo_conv_res_q4_tp_f16_b16", cdiv(n_embd, 32), 1, 1, 128, 1, 1, fbufs, 8, &p, sizeof(p));
            return 0;
        }
    }
    if (b == 1 && (q_dim >> 5) <= 96) {
        rad_mtl_dispatch(s, "mtl_wo_conv_res_q4_b1", cdiv(n_embd, 32), 1, 1, 128, 1, 1, bufs, 8, &p, sizeof(p));
    } else if (b >= 3 && b <= 16 && rad_mtl_has_nax() && (q_dim & 31) == 0) {
        rad_mtl_dispatch(s, "mtl_nax_wo_conv_res_q4_i8", cdiv(n_embd, 32), 1, 1, 64, 1, 1, bufs, 8, &p, sizeof(p));
    } else if (b >= 2 && b <= 8) {
        rad_mtl_dispatch(s, "mtl_wo_conv_res_q4_b8_sg", cdiv(n_embd, 32), 1, 1, 128, 1, 1, bufs, 8, &p, sizeof(p));
    } else {
        rad_mtl_dispatch(s, "mtl_wo_conv_res_q4_batch_snap", cdiv(n_embd, 16), 1, 1, 128, 1, 1, bufs, 8, &p, sizeof(p));
    }
    return 0;
}
int rad_wo_conv_res_q4_0_sudot4(hipStream_t s, const uint8_t* w, const void* xq, const float* conv_w, float* hist, const float* add_src, float* block_dst, float* out, int n_embd, int q_dim) {
    return rad_wo_conv_res_q4_batch_snap(s, w, xq, conv_w, hist, nullptr, add_src, block_dst, out, n_embd, q_dim, 1);
}
int rad_wo_conv_res(hipStream_t s, const uint8_t* wo, const float* x, const float* conv_w, float* hist, const float* add_src, float* block_dst, float* out, int n_embd, int q_dim) {
    void* tmp = rad_mtl_scratch_arg((size_t)n_embd * 4);
    rad_gemv_q8_0(s, wo, x, (float*)tmp, n_embd, q_dim);
    return rad_shortconv_res_batch(s, (const float*)tmp, conv_w, hist, add_src, block_dst, out, n_embd, 1);
}
int rad_qkvr_post(hipStream_t s, float* q, float* k, float* v, float* r, const float* q_clip, const float* rel_clip, const int* d_pos, int is_swa, int n_head, int n_head_kv, int dh, int d_rel, float qk_thresh, float rel_thresh, float log_floor, float log_alpha) {
    const void* bufs[7] = {q, k, v, r, q_clip, rel_clip, d_pos};
    QkvrPostParams p{is_swa, n_head, n_head_kv, dh, d_rel, qk_thresh, rel_thresh, log_floor, log_alpha};
    rad_mtl_dispatch(s, "mtl_qkvr_post", (uint32_t)(n_head + n_head_kv), 1, 1, 32, 1, 1, bufs, 7, &p, sizeof(p));
    return 0;
}
int rad_kv_store_f16(hipStream_t s, const float* k, const float* v, uint16_t* kc, uint16_t* vc, const int* d_pos, int max_ctx, int n_head_kv, int dh, int is_swa) {
    const void* bufs[5] = {k, v, kc, vc, d_pos};
    KvStoreF16Params p{max_ctx, n_head_kv, dh, is_swa};
    rad_mtl_dispatch(s, "mtl_kv_store_f16", cdiv(n_head_kv * dh, 256), 1, 1, 256, 1, 1, bufs, 5, &p, sizeof(p));
    return 0;
}
static int dispatch_kv_conv_uni(
    hipStream_t s, float* q, const float* k_raw, const float* v_raw, float* r,
    const float* k_conv_w, const float* v_conv_w, const float* k_dyn, const float* v_dyn,
    float* k_hist, float* v_hist, float* k_snap, float* v_snap,
    const float* q_clip, const float* rel_clip,
    void* kc, void* vc, uint16_t* ks, uint16_t* vs,
    const int* d_pos0, const int* d_seq_ids,
    int B, int n_users, int K_len, int is_swa, int n_head, int n_head_kv,
    int dh, int d_rel, int max_ctx, int is_q8kv, int is_multi,
    float qk_thresh, float rel_thresh, float log_floor, float log_alpha
) {
    const void* bufs[20] = {q, k_raw, v_raw, r, k_conv_w, v_conv_w, k_dyn, v_dyn, k_hist, v_hist, k_snap, v_snap, q_clip, rel_clip, kc, vc, ks, vs, d_pos0, d_seq_ids};
    KvConvStoreParams p{B, n_users, K_len, is_swa, n_head, n_head_kv, dh, d_rel, max_ctx, k_dyn != nullptr, k_snap != nullptr, is_q8kv, is_multi, qk_thresh, rel_thresh, log_floor, log_alpha};
    if (!is_multi && B >= 16 && dh == 128) {
        uint32_t grid = (uint32_t)((n_head + n_head_kv) * B);
        rad_mtl_dispatch(s, "mtl_kv_conv_qkvr_store_par", grid, 1, 1, 32, 1, 1, bufs, 20, &p, sizeof(p));
        const void* hbufs[4] = {k_raw, v_raw, k_hist, v_hist};
        rad_mtl_dispatch(s, "mtl_kv_conv_hist_update", (uint32_t)n_head_kv, 1, 1, 32, 1, 1, hbufs, 4, &p, sizeof(p));
        return 0;
    }
    uint32_t grid = (uint32_t)(n_head * B + (is_multi ? n_users * n_head_kv : n_head_kv));
    rad_mtl_dispatch(s, "mtl_kv_conv_qkvr_store_uni", grid, 1, 1, 32, 1, 1, bufs, 20, &p, sizeof(p));
    return 0;
}
int rad_kv_conv_qkvr_store(hipStream_t s, float* q, const float* k_raw, const float* v_raw, float* r, const float* k_conv_w, const float* v_conv_w, const float* k_dyn, const float* v_dyn, float* k_hist, float* v_hist, const float* q_clip, const float* rel_clip, uint16_t* kc, uint16_t* vc, const int* d_pos, int is_swa, int n_head, int n_head_kv, int dh, int d_rel, int max_ctx, float qk_thresh, float rel_thresh, float log_floor, float log_alpha) {
    return dispatch_kv_conv_uni(s, q, k_raw, v_raw, r, k_conv_w, v_conv_w, k_dyn, v_dyn, k_hist, v_hist, nullptr, nullptr, q_clip, rel_clip, kc, vc, nullptr, nullptr, d_pos, nullptr, 1, 1, 1, is_swa, n_head, n_head_kv, dh, d_rel, max_ctx, 0, 0, qk_thresh, rel_thresh, log_floor, log_alpha);
}
int rad_kv_conv_qkvr_store_batch(hipStream_t s, float* q, const float* k_raw, const float* v_raw, float* r, const float* k_conv_w, const float* v_conv_w, const float* k_dyn, const float* v_dyn, float* k_hist, float* v_hist, const float* q_clip, const float* rel_clip, uint16_t* kc, uint16_t* vc, const int* d_pos0, int b, int is_swa, int n_head, int n_head_kv, int dh, int d_rel, int max_ctx, float qk_thresh, float rel_thresh, float log_floor, float log_alpha) {
    return dispatch_kv_conv_uni(s, q, k_raw, v_raw, r, k_conv_w, v_conv_w, k_dyn, v_dyn, k_hist, v_hist, nullptr, nullptr, q_clip, rel_clip, kc, vc, nullptr, nullptr, d_pos0, nullptr, b, 1, b, is_swa, n_head, n_head_kv, dh, d_rel, max_ctx, 0, 0, qk_thresh, rel_thresh, log_floor, log_alpha);
}
int rad_kv_conv_qkvr_store_batch_snap(hipStream_t s, float* q, const float* k_raw, const float* v_raw, float* r, const float* k_conv_w, const float* v_conv_w, const float* k_dyn, const float* v_dyn, float* k_hist, float* v_hist, float* k_snap, float* v_snap, const float* q_clip, const float* rel_clip, uint16_t* kc, uint16_t* vc, const int* d_pos0, int b, int is_swa, int n_head, int n_head_kv, int dh, int d_rel, int max_ctx, float qk_thresh, float rel_thresh, float log_floor, float log_alpha) {
    return dispatch_kv_conv_uni(s, q, k_raw, v_raw, r, k_conv_w, v_conv_w, k_dyn, v_dyn, k_hist, v_hist, k_snap, v_snap, q_clip, rel_clip, kc, vc, nullptr, nullptr, d_pos0, nullptr, b, 1, b, is_swa, n_head, n_head_kv, dh, d_rel, max_ctx, 0, 0, qk_thresh, rel_thresh, log_floor, log_alpha);
}
int rad_kv_conv_qkvr_store_multi(hipStream_t s, float* q, const float* k_raw, const float* v_raw, float* r, const float* k_conv_w, const float* v_conv_w, const float* k_dyn, const float* v_dyn, float* k_hist_pool, float* v_hist_pool, const float* q_clip, const float* rel_clip, uint16_t* kc_pool, uint16_t* vc_pool, const int* d_seq_ids, const int* d_positions, int b, int is_swa, int n_head, int n_head_kv, int dh, int d_rel, int max_ctx, float qk_thresh, float rel_thresh, float log_floor, float log_alpha) {
    return dispatch_kv_conv_uni(s, q, k_raw, v_raw, r, k_conv_w, v_conv_w, k_dyn, v_dyn, k_hist_pool, v_hist_pool, nullptr, nullptr, q_clip, rel_clip, kc_pool, vc_pool, nullptr, nullptr, d_positions, d_seq_ids, b, b, 1, is_swa, n_head, n_head_kv, dh, d_rel, max_ctx, 0, 1, qk_thresh, rel_thresh, log_floor, log_alpha);
}
int rad_kv_conv_qkvr_store_multi_snap(hipStream_t s, float* q, const float* k_raw, const float* v_raw, float* r, const float* k_conv_w, const float* v_conv_w, const float* k_dyn, const float* v_dyn, float* k_hist_pool, float* v_hist_pool, float* k_snap_pool, float* v_snap_pool, const float* q_clip, const float* rel_clip, uint16_t* kc_pool, uint16_t* vc_pool, const int* d_seq_ids, const int* d_positions, int n_users, int k_len, int is_swa, int n_head, int n_head_kv, int dh, int d_rel, int max_ctx, float qk_thresh, float rel_thresh, float log_floor, float log_alpha) {
    return dispatch_kv_conv_uni(s, q, k_raw, v_raw, r, k_conv_w, v_conv_w, k_dyn, v_dyn, k_hist_pool, v_hist_pool, k_snap_pool, v_snap_pool, q_clip, rel_clip, kc_pool, vc_pool, nullptr, nullptr, d_positions, d_seq_ids, n_users * k_len, n_users, k_len, is_swa, n_head, n_head_kv, dh, d_rel, max_ctx, 0, 1, qk_thresh, rel_thresh, log_floor, log_alpha);
}
int rad_kv_conv_qkvr_store_b1_q8kv(hipStream_t s, float* q, const float* k_raw, const float* v_raw, float* r, const float* k_conv_w, const float* v_conv_w, const float* k_dyn, const float* v_dyn, float* k_hist, float* v_hist, const float* q_clip, const float* rel_clip, int8_t* kc, int8_t* vc, uint16_t* ks, uint16_t* vs, const int* d_pos, int n_head, int n_head_kv, int dh, int d_rel, int max_ctx, float qk_thresh, float rel_thresh, float log_floor, float log_alpha) {
    return dispatch_kv_conv_uni(s, q, k_raw, v_raw, r, k_conv_w, v_conv_w, k_dyn, v_dyn, k_hist, v_hist, nullptr, nullptr, q_clip, rel_clip, kc, vc, ks, vs, d_pos, nullptr, 1, 1, 1, 0, n_head, n_head_kv, dh, d_rel, max_ctx, 1, 0, qk_thresh, rel_thresh, log_floor, log_alpha);
}
int rad_kv_conv_qkvr_store_batch_snap_q8kv(hipStream_t s, float* q, const float* k_raw, const float* v_raw, float* r, const float* k_conv_w, const float* v_conv_w, const float* k_dyn, const float* v_dyn, float* k_hist, float* v_hist, float* k_snap, float* v_snap, const float* q_clip, const float* rel_clip, int8_t* kc, int8_t* vc, uint16_t* ks, uint16_t* vs, const int* d_pos0, int b, int n_head, int n_head_kv, int dh, int d_rel, int max_ctx, float qk_thresh, float rel_thresh, float log_floor, float log_alpha) {
    return dispatch_kv_conv_uni(s, q, k_raw, v_raw, r, k_conv_w, v_conv_w, k_dyn, v_dyn, k_hist, v_hist, k_snap, v_snap, q_clip, rel_clip, kc, vc, ks, vs, d_pos0, nullptr, b, 1, b, 0, n_head, n_head_kv, dh, d_rel, max_ctx, 1, 0, qk_thresh, rel_thresh, log_floor, log_alpha);
}
int rad_kv_conv_qkvr_store_multi_q8kv(hipStream_t s, float* q, const float* k_raw, const float* v_raw, float* r, const float* k_conv_w, const float* v_conv_w, const float* k_dyn, const float* v_dyn, float* k_hist_pool, float* v_hist_pool, const float* q_clip, const float* rel_clip, int8_t* kc_pool, int8_t* vc_pool, uint16_t* ks_pool, uint16_t* vs_pool, const int* d_seq_ids, const int* d_positions, int b, int n_head, int n_head_kv, int dh, int d_rel, int max_ctx, float qk_thresh, float rel_thresh, float log_floor, float log_alpha) {
    return dispatch_kv_conv_uni(s, q, k_raw, v_raw, r, k_conv_w, v_conv_w, k_dyn, v_dyn, k_hist_pool, v_hist_pool, nullptr, nullptr, q_clip, rel_clip, kc_pool, vc_pool, ks_pool, vs_pool, d_positions, d_seq_ids, b, b, 1, 0, n_head, n_head_kv, dh, d_rel, max_ctx, 1, 1, qk_thresh, rel_thresh, log_floor, log_alpha);
}
int rad_kv_conv_qkvr_store_multi_snap_q8kv(hipStream_t s, float* q, const float* k_raw, const float* v_raw, float* r, const float* k_conv_w, const float* v_conv_w, const float* k_dyn, const float* v_dyn, float* k_hist_pool, float* v_hist_pool, float* k_snap_pool, float* v_snap_pool, const float* q_clip, const float* rel_clip, int8_t* kc_pool, int8_t* vc_pool, uint16_t* ks_pool, uint16_t* vs_pool, const int* d_seq_ids, const int* d_positions, int n_users, int k_len, int n_head, int n_head_kv, int dh, int d_rel, int max_ctx, float qk_thresh, float rel_thresh, float log_floor, float log_alpha) {
    return dispatch_kv_conv_uni(s, q, k_raw, v_raw, r, k_conv_w, v_conv_w, k_dyn, v_dyn, k_hist_pool, v_hist_pool, k_snap_pool, v_snap_pool, q_clip, rel_clip, kc_pool, vc_pool, ks_pool, vs_pool, d_positions, d_seq_ids, n_users * k_len, n_users, k_len, 0, n_head, n_head_kv, dh, d_rel, max_ctx, 1, 1, qk_thresh, rel_thresh, log_floor, log_alpha);
}
static int dispatch_attn_uni(
    hipStream_t s, const float* q, const float* r, const float* sinks, const float* rel_bias,
    const void* kc, const void* vc, const uint16_t* ks, const uint16_t* vs,
    const float* gate, const int* d_pos0, const int* d_seq_ids, void* out_buf,
    int n_head, int n_head_kv, int dh, int d_rel, int rel_extent, int swa_window,
    int is_swa, int max_ctx, int B, int is_q8kv, int out_q8, int is_multi
) {
    const void* bufs[12] = {q, r, sinks, rel_bias, kc, vc, ks, vs, gate, d_pos0, d_seq_ids, out_buf};
    AttnUniParams p{n_head, n_head_kv, dh, d_rel, rel_extent, swa_window, is_swa, max_ctx, B, gate != nullptr ? 1 : 0, is_q8kv, out_q8, is_multi};
    if (((!is_multi && B >= 32) || is_multi >= 4) && dh == 128 && rad_mtl_has_nax()) {
        int k_len = (is_multi > 0) ? is_multi : B;
        uint32_t nu = (is_multi > 0) ? (uint32_t)(B / k_len) : 1u;
        const char* akn = (is_q8kv != 0 && (is_multi >= 4 || B >= 32)) ? "mtl_nax_attn_prefill_q8_64" : "mtl_nax_attn_prefill_32x64";
        if (out_q8 == 1) {
            void* xh = rad_mtl_alloc_xf16_slot(out_buf, (size_t)(B + 64) * (size_t)(n_head * dh) * 2u);
            const void* fbufs[12] = {q, r, sinks, rel_bias, kc, vc, ks, vs, gate, d_pos0, d_seq_ids, xh};
            AttnUniParams fp = p;
            fp.out_q8 = 2;
            rad_mtl_dispatch(s, akn, (uint32_t)n_head, cdiv(k_len, 32), nu, 128, 1, 1, fbufs, 12, &fp, sizeof(fp));
        } else {
            rad_mtl_dispatch(s, akn, (uint32_t)n_head, cdiv(k_len, 32), nu, 128, 1, 1, bufs, 12, &p, sizeof(p));
        }
        return 0;
    }
    if (!is_multi && B == 1 && dh == 128) {
        bool gqa3 = (n_head == 3 * n_head_kv);
        int n_splits = gqa3 ? (is_swa ? 8 : 16) : (is_swa ? 4 : 8);
        ensure_attn_splitk(1, n_head, n_splits);
        AttnSplitKParams sp{n_head, n_head_kv, dh, d_rel, rel_extent, swa_window, is_swa, max_ctx, 1, gate != nullptr ? 1 : 0, is_q8kv, out_q8, n_splits};
        const void* s1[12] = {q, r, sinks, rel_bias, kc, vc, ks, vs, d_pos0, g_attn_sk_m, g_attn_sk_l, g_attn_sk_o};
        rad_mtl_dispatch(s, gqa3 ? "mtl_attn_b1_gqa3_splitk" : "mtl_attn_b1_splitk", (uint32_t)(gqa3 ? n_head_kv : n_head), 1, (uint32_t)n_splits, 128, 1, 1, s1, 12, &sp, sizeof(sp));
        const void* s2[5] = {g_attn_sk_m, g_attn_sk_l, g_attn_sk_o, gate, out_buf};
        rad_mtl_dispatch(s, "mtl_attn_splitk_reduce", (uint32_t)n_head, 1, 1, 32, 1, 1, s2, 5, &sp, sizeof(sp));
        return 0;
    }
    bool use_f16_out = (out_q8 == 1 && rad_mtl_has_nax() && dh == 128 && B >= 2 && (!g_tp_q4.empty() || !g_q8_to_tp_cache.empty()));
    if (!is_multi && B >= 4 && B <= 16 && dh == 128) {
        int n_splits = rad_mtl_has_nax() ? (is_swa ? 9 : ((3 * B > 32) ? 10 : 20)) : (is_swa ? 8 : 16);
        ensure_attn_splitk(B, n_head, n_splits);
        void* dst_buf = out_buf;
        int eff_out_q8 = out_q8;
        if (use_f16_out) {
            dst_buf = rad_mtl_alloc_xf16_slot(out_buf, (size_t)(B + 64) * (size_t)(n_head * dh) * 2u);
            eff_out_q8 = 2;
        } else if (out_q8 == 1) {
            invalidate_xf16_slot(out_buf);
        }
        AttnSplitKParams sp{n_head, n_head_kv, dh, d_rel, rel_extent, swa_window, is_swa, max_ctx, B, gate != nullptr ? 1 : 0, is_q8kv, eff_out_q8, n_splits};
        if (rad_mtl_has_nax() && n_head == 3 * n_head_kv && d_rel == 16) {
            NaxAttnSplitKParams nsp{n_head, n_head_kv, dh, d_rel, rel_extent, swa_window, is_swa, max_ctx, B, gate != nullptr ? 1 : 0, is_q8kv, eff_out_q8, n_splits, 0};
            const void* ns1[14] = {q, r, sinks, rel_bias, kc, vc, ks, vs, d_pos0, nullptr, nullptr, g_attn_sk_m, g_attn_sk_l, g_attn_sk_o};
            rad_mtl_dispatch(s, "mtl_nax_attn_tree_splitk", (uint32_t)n_head_kv, cdiv(3 * B, 32), (uint32_t)n_splits, 128, 1, 1, ns1, 14, &nsp, sizeof(nsp));
        } else {
            const void* s1[12] = {q, r, sinks, rel_bias, kc, vc, ks, vs, d_pos0, g_attn_sk_m, g_attn_sk_l, g_attn_sk_o};
            rad_mtl_dispatch(s, "mtl_attn_prefill4_splitk", (uint32_t)n_head, cdiv(B, 4), (uint32_t)n_splits, 128, 1, 1, s1, 12, &sp, sizeof(sp));
        }
        const void* s2[5] = {g_attn_sk_m, g_attn_sk_l, g_attn_sk_o, gate, dst_buf};
        rad_mtl_dispatch(s, "mtl_attn_splitk_reduce", (uint32_t)n_head, (uint32_t)B, 1, 32, 1, 1, s2, 5, &sp, sizeof(sp));
        return 0;
    }
    if (use_f16_out) {
        void* xh = rad_mtl_alloc_xf16_slot(out_buf, (size_t)(B + 64) * (size_t)(n_head * dh) * 2u);
        const void* fbufs[12] = {q, r, sinks, rel_bias, kc, vc, ks, vs, gate, d_pos0, d_seq_ids, xh};
        AttnUniParams fp = p;
        fp.out_q8 = 2;
        if (!is_multi && B >= 4) {
            rad_mtl_dispatch(s, "mtl_attn_prefill4", (uint32_t)n_head, cdiv(B, 4), 1, 128, 1, 1, fbufs, 12, &fp, sizeof(fp));
        } else if (is_multi && n_head == 3 * n_head_kv) {
            rad_mtl_dispatch(s, "mtl_attn_multi_gqa3", (uint32_t)n_head_kv, (uint32_t)B, 1, 128, 1, 1, fbufs, 12, &fp, sizeof(fp));
        } else {
            uint32_t tgs = (B <= 8) ? 256 : 128;
            rad_mtl_dispatch(s, "mtl_attn_uni", (uint32_t)n_head, (uint32_t)B, 1, tgs, 1, 1, fbufs, 12, &fp, sizeof(fp));
        }
        return 0;
    }
    if (out_q8 == 1) invalidate_xf16_slot(out_buf);
    if (!is_multi && B >= 16 && dh == 128 && d_rel <= 16) {
        rad_mtl_dispatch(s, "mtl_attn_prefill_simd16", (uint32_t)n_head, cdiv(B, 16), 1, 128, 1, 1, bufs, 12, &p, sizeof(p));
        return 0;
    }
    if (!is_multi && B >= 4 && dh == 128) {
        rad_mtl_dispatch(s, "mtl_attn_prefill4", (uint32_t)n_head, cdiv(B, 4), 1, 128, 1, 1, bufs, 12, &p, sizeof(p));
        return 0;
    }
    if (is_multi && n_head == 3 * n_head_kv && dh == 128) {
        rad_mtl_dispatch(s, "mtl_attn_multi_gqa3", (uint32_t)n_head_kv, (uint32_t)B, 1, 128, 1, 1, bufs, 12, &p, sizeof(p));
        return 0;
    }
    uint32_t tgs = (B <= 8) ? 256 : 128;
    rad_mtl_dispatch(s, "mtl_attn_uni", (uint32_t)n_head, (uint32_t)B, 1, tgs, 1, 1, bufs, 12, &p, sizeof(p));
    return 0;
}
int rad_attn_decode(hipStream_t s, const float* q, const float* r, const float* sinks, const float* rel_bias, const uint16_t* kc, const uint16_t* vc, const int* d_pos, float* out, int n_head, int n_head_kv, int dh, int d_rel, int rel_extent, int swa_window, int is_swa, int max_ctx) {
    return dispatch_attn_uni(s, q, r, sinks, rel_bias, kc, vc, nullptr, nullptr, nullptr, d_pos, nullptr, out, n_head, n_head_kv, dh, d_rel, rel_extent, swa_window, is_swa, max_ctx, 1, 0, 0, 0);
}
int rad_attn_decode_gated(hipStream_t s, const float* q, const float* r, const float* sinks, const float* rel_bias, const uint16_t* kc, const uint16_t* vc, const float* gate, const int* d_pos, float* out, int n_head, int n_head_kv, int dh, int d_rel, int rel_extent, int swa_window, int is_swa, int max_ctx) {
    return dispatch_attn_uni(s, q, r, sinks, rel_bias, kc, vc, nullptr, nullptr, gate, d_pos, nullptr, out, n_head, n_head_kv, dh, d_rel, rel_extent, swa_window, is_swa, max_ctx, 1, 0, 0, 0);
}
int rad_attn_decode_gated_q8(hipStream_t s, const float* q, const float* r, const float* sinks, const float* rel_bias, const uint16_t* kc, const uint16_t* vc, const float* gate, const int* d_pos, void* out_q8, int n_head, int n_head_kv, int dh, int d_rel, int rel_extent, int swa_window, int is_swa, int max_ctx) {
    return dispatch_attn_uni(s, q, r, sinks, rel_bias, kc, vc, nullptr, nullptr, gate, d_pos, nullptr, out_q8, n_head, n_head_kv, dh, d_rel, rel_extent, swa_window, is_swa, max_ctx, 1, 0, 1, 0);
}
int rad_attn_decode_gated_q8_q8kv(hipStream_t s, const float* q, const float* r, const float* sinks, const float* rel_bias, const int8_t* kc, const int8_t* vc, const uint16_t* ks, const uint16_t* vs, const float* gate, const int* d_pos, void* out_q8, int n_head, int n_head_kv, int dh, int d_rel, int rel_extent, int max_ctx) {
    return dispatch_attn_uni(s, q, r, sinks, rel_bias, kc, vc, ks, vs, gate, d_pos, nullptr, out_q8, n_head, n_head_kv, dh, d_rel, rel_extent, max_ctx, 0, max_ctx, 1, 1, 1, 0);
}
int rad_attn_batch_gated(hipStream_t s, const float* q, const float* r, const float* sinks, const float* rel_bias, const uint16_t* kc, const uint16_t* vc, const float* gate, const int* d_pos0, float* out, int n_head, int n_head_kv, int dh, int d_rel, int rel_extent, int swa_window, int is_swa, int max_ctx, int b) {
    return dispatch_attn_uni(s, q, r, sinks, rel_bias, kc, vc, nullptr, nullptr, gate, d_pos0, nullptr, out, n_head, n_head_kv, dh, d_rel, rel_extent, swa_window, is_swa, max_ctx, b, 0, 0, 0);
}
int rad_attn_batch_gated_flash(hipStream_t s, const float* q, const float* r, const float* sinks, const float* rel_bias, const uint16_t* kc, const uint16_t* vc, const float* gate, const int* d_pos0, float* out, int n_head, int n_head_kv, int dh, int d_rel, int rel_extent, int swa_window, int is_swa, int max_ctx, int b) {
    return dispatch_attn_uni(s, q, r, sinks, rel_bias, kc, vc, nullptr, nullptr, gate, d_pos0, nullptr, out, n_head, n_head_kv, dh, d_rel, rel_extent, swa_window, is_swa, max_ctx, b, 0, 0, 0);
}
int rad_attn_batch_gated_q8(hipStream_t s, const float* q, const float* r, const float* sinks, const float* rel_bias, const uint16_t* kc, const uint16_t* vc, const float* gate, const int* d_pos0, void* out_q8, int n_head, int n_head_kv, int dh, int d_rel, int rel_extent, int swa_window, int is_swa, int max_ctx, int b) {
    return dispatch_attn_uni(s, q, r, sinks, rel_bias, kc, vc, nullptr, nullptr, gate, d_pos0, nullptr, out_q8, n_head, n_head_kv, dh, d_rel, rel_extent, swa_window, is_swa, max_ctx, b, 0, 1, 0);
}
int rad_attn_b8_flash_q8_q8kv(hipStream_t s, const float* q, const float* r, const float* sinks, const float* rel_bias, const int8_t* kc, const int8_t* vc, const uint16_t* ks, const uint16_t* vs, const float* gate, const int* d_pos0, void* out_q8, int n_head, int n_head_kv, int dh, int d_rel, int rel_extent, int max_ctx, int b) {
    return dispatch_attn_uni(s, q, r, sinks, rel_bias, kc, vc, ks, vs, gate, d_pos0, nullptr, out_q8, n_head, n_head_kv, dh, d_rel, rel_extent, max_ctx, 0, max_ctx, b, 1, 1, 0);
}
int rad_attn_batch_gated_flash_q8kv(hipStream_t s, const float* q, const float* r, const float* sinks, const float* rel_bias, const int8_t* kc, const int8_t* vc, const uint16_t* ks, const uint16_t* vs, const float* gate, const int* d_pos0, float* out, int n_head, int n_head_kv, int dh, int d_rel, int rel_extent, int max_ctx, int b) {
    return dispatch_attn_uni(s, q, r, sinks, rel_bias, kc, vc, ks, vs, gate, d_pos0, nullptr, out, n_head, n_head_kv, dh, d_rel, rel_extent, max_ctx, 0, max_ctx, b, 1, 0, 0);
}
int rad_attn_multi_gated(hipStream_t s, const float* q, const float* r, const float* sinks, const float* rel_bias, const uint16_t* kc_pool, const uint16_t* vc_pool, const float* gate, const int* d_seq_ids, const int* d_positions, float* out, int n_head, int n_head_kv, int dh, int d_rel, int rel_extent, int swa_window, int is_swa, int max_ctx, int b) {
    return dispatch_attn_uni(s, q, r, sinks, rel_bias, kc_pool, vc_pool, nullptr, nullptr, gate, d_positions, d_seq_ids, out, n_head, n_head_kv, dh, d_rel, rel_extent, swa_window, is_swa, max_ctx, b, 0, 0, 1);
}
int rad_attn_multi_gated_q8(hipStream_t s, const float* q, const float* r, const float* sinks, const float* rel_bias, const uint16_t* kc_pool, const uint16_t* vc_pool, const float* gate, const int* d_seq_ids, const int* d_positions, void* out_q8, int n_head, int n_head_kv, int dh, int d_rel, int rel_extent, int swa_window, int is_swa, int max_ctx, int b) {
    return dispatch_attn_uni(s, q, r, sinks, rel_bias, kc_pool, vc_pool, nullptr, nullptr, gate, d_positions, d_seq_ids, out_q8, n_head, n_head_kv, dh, d_rel, rel_extent, swa_window, is_swa, max_ctx, b, 0, 1, 1);
}
int rad_attn_multi_gated_flash(hipStream_t s, const float* q, const float* r, const float* sinks, const float* rel_bias, const uint16_t* kc_pool, const uint16_t* vc_pool, const float* gate, const int* d_seq_ids, const int* d_positions, float* out, int n_head, int n_head_kv, int dh, int d_rel, int rel_extent, int swa_window, int is_swa, int max_ctx, int n_users, int k_len) {
    return dispatch_attn_uni(s, q, r, sinks, rel_bias, kc_pool, vc_pool, nullptr, nullptr, gate, d_positions, d_seq_ids, out, n_head, n_head_kv, dh, d_rel, rel_extent, swa_window, is_swa, max_ctx, n_users * k_len, 0, 0, k_len);
}
int rad_attn_multi_b8_flash_q8_q8kv(hipStream_t s, const float* q, const float* r, const float* sinks, const float* rel_bias, const int8_t* kc_pool, const int8_t* vc_pool, const uint16_t* ks_pool, const uint16_t* vs_pool, const float* gate, const int* d_seq_ids, const int* d_positions, void* out_q8, int n_head, int n_head_kv, int dh, int d_rel, int rel_extent, int max_ctx, int n_users, int k_len) {
    return dispatch_attn_uni(s, q, r, sinks, rel_bias, kc_pool, vc_pool, ks_pool, vs_pool, gate, d_positions, d_seq_ids, out_q8, n_head, n_head_kv, dh, d_rel, rel_extent, max_ctx, 0, max_ctx, n_users * k_len, 1, 1, k_len);
}
int rad_attn_multi_gated_flash_q8kv(hipStream_t s, const float* q, const float* r, const float* sinks, const float* rel_bias, const int8_t* kc_pool, const int8_t* vc_pool, const uint16_t* ks_pool, const uint16_t* vs_pool, const float* gate, const int* d_seq_ids, const int* d_positions, float* out, int n_head, int n_head_kv, int dh, int d_rel, int rel_extent, int max_ctx, int n_users, int k_len) {
    return dispatch_attn_uni(s, q, r, sinks, rel_bias, kc_pool, vc_pool, ks_pool, vs_pool, gate, d_positions, d_seq_ids, out, n_head, n_head_kv, dh, d_rel, rel_extent, max_ctx, 0, max_ctx, n_users * k_len, 1, 0, k_len);
}
int rad_attn_multi_gated_q8_q8kv(hipStream_t s, const float* q, const float* r, const float* sinks, const float* rel_bias, const int8_t* kc_pool, const int8_t* vc_pool, const uint16_t* ks_pool, const uint16_t* vs_pool, const float* gate, const int* d_seq_ids, const int* d_positions, void* out_q8, int n_head, int n_head_kv, int dh, int d_rel, int rel_extent, int max_ctx, int b) {
    return dispatch_attn_uni(s, q, r, sinks, rel_bias, kc_pool, vc_pool, ks_pool, vs_pool, gate, d_positions, d_seq_ids, out_q8, n_head, n_head_kv, dh, d_rel, rel_extent, max_ctx, 0, max_ctx, b, 1, 1, 1);
}
int rad_attn_gate_mul(hipStream_t s, const float* attn_out, const float* gate, float* out, int n) {
    const void* bufs[3] = {attn_out, gate, out};
    VecNParams p{n};
    rad_mtl_dispatch(s, "mtl_attn_gate_mul", cdiv(n, 256), 1, 1, 256, 1, 1, bufs, 3, &p, sizeof(p));
    return 0;
}
int rad_moe_router(hipStream_t s, const float* logits, const float* bias, float* wtop, int* itop, int n_expert, int k, float route_scale) {
    const void* bufs[4] = {logits, bias, wtop, itop};
    MoeRouterParams p{n_expert, 0, k, 1, bias != nullptr, 0, route_scale};
    rad_mtl_dispatch(s, "mtl_moe_router_batch", 1, 1, 1, 32, 1, 1, bufs, 4, &p, sizeof(p));
    return 0;
}
int rad_moe_router_fused(hipStream_t s, const float* w_router, const float* x, const float* bias, float* wtop, int* itop, int n_expert, int k_dim, int n_used, float route_scale) {
    const void* bufs[5] = {w_router, x, bias, wtop, itop};
    MoeRouterParams p{n_expert, k_dim, n_used, 1, bias != nullptr, 0, route_scale};
    rad_mtl_dispatch(s, "mtl_moe_router_fused", 1, 1, 1, 256, 1, 1, bufs, 5, &p, sizeof(p));
    return 0;
}
int rad_moe_router_batch(hipStream_t s, const float* logits, const float* bias, float* wtop, int* itop, int n_expert, int k, float route_scale, int b) {
    const void* bufs[4] = {logits, bias, wtop, itop};
    MoeRouterParams p{n_expert, 0, k, b, bias != nullptr, 0, route_scale};
    rad_mtl_dispatch(s, "mtl_moe_router_batch", (uint32_t)b, 1, 1, 32, 1, 1, bufs, 4, &p, sizeof(p));
    return 0;
}
int rad_moe_build_groups(hipStream_t s, const int* itop, const float* wtop, const float* scales, int* exp_counts, int* exp_offsets, int* tok_sorted, int* slot_sorted, float* wt_sorted, int n_used, int b) {
    const void* bufs[8] = {itop, wtop, scales, exp_counts, exp_offsets, tok_sorted, slot_sorted, wt_sorted};
    MoeRouterParams p{128, 0, n_used, b, 0, scales != nullptr, 1.0f};
    rad_mtl_dispatch(s, "mtl_moe_build_groups", 1, 1, 1, 128, 1, 1, bufs, 8, &p, sizeof(p));
    return 0;
}
int rad_moe_router_and_groups(hipStream_t s, const float* logits, const float* bias, const float* scales, int* exp_counts, int* exp_offsets, int* tok_sorted, int* slot_sorted, float* wt_sorted, float route_scale, int b) {
    int part_ns = 0;
    const float* lsrc = logits;
    if (b <= 128 && g_router_part_tag == logits && g_router_part != nullptr && g_router_part_ns > 0) {
        lsrc = reinterpret_cast<const float*>(g_router_part);
        part_ns = g_router_part_ns;
    }
    g_router_part_tag = nullptr;
    if (b <= 128) {
        const void* bufs[8] = {lsrc, bias, scales, exp_counts, exp_offsets, tok_sorted, slot_sorted, wt_sorted};
        MoeRouterParams p{128, part_ns, 8, b, bias != nullptr, scales != nullptr, route_scale};
        uint32_t rtgs = (b > 16) ? 1024u : ((b > 8) ? 512u : 256u);
        rad_mtl_dispatch(s, "mtl_moe_router_and_groups", 1, 1, 1, rtgs, 1, 1, bufs, 8, &p, sizeof(p));
    } else {
        int* itop = get_moe_itop();
        float* wtop = get_moe_wtop();
        rad_moe_router_batch(s, logits, bias, wtop, itop, 128, 8, route_scale, b);
        rad_moe_build_groups(s, itop, wtop, scales, exp_counts, exp_offsets, tok_sorted, slot_sorted, wt_sorted, 8, b);
    }
    return 0;
}
int rad_b1_router_and_q8(hipStream_t s, const float* logits, const float* bias, float* wtop, int* itop, const float* x_in, void* xq_out, float route_scale, int k) {
    struct B1RouterQ8Params { int n_expert; int n_used; int has_bias; int k; float route_scale; };
    B1RouterQ8Params p{128, 8, bias != nullptr ? 1 : 0, k, route_scale};
    const void* bufs[6] = {logits, bias, wtop, itop, x_in, xq_out};
    rad_mtl_dispatch(s, "mtl_b1_router_and_q8", cdiv(k, 32) + 1u, 1, 1, 32, 1, 1, bufs, 6, &p, sizeof(p));
    return 0;
}
int rad_moe_router_groups_and_q8(hipStream_t s, const float* logits, const float* bias, const float* scales, int* exp_counts, int* exp_offsets, int* tok_sorted, int* slot_sorted, float* wt_sorted, const float* x_in, void* xq_out, float route_scale, int k, int b) {
    rad_moe_router_and_groups(s, logits, bias, scales, exp_counts, exp_offsets, tok_sorted, slot_sorted, wt_sorted, route_scale, b);
    if (rad_mtl_has_nax() && b >= 2 && (k & 31) == 0 && (!g_tp_q4.empty() || !g_tp_nvfp4.empty())) {
        set_xf32_slot(xq_out, x_in);
    } else {
        rad_quantize_q8_1(s, x_in, xq_out, k, b);
    }
    return 0;
}
static int dispatch_moe_gu_b1(hipStream_t s, const uint8_t* w, const float* scales, const void* x_in, const int* itop, void* out_buf, int n_ff, int k, int n_used, int to_q8, int fmt, float beta, float lb) {
    const void* bufs[5] = {w, scales, x_in, itop, out_buf};
    MoeGuParams p{n_ff, k, n_used, 1, scales != nullptr, to_q8, fmt, beta, lb};
    const char* kname = (fmt == 0 && g_tp_nvfp4.count(w) > 0) ? "mtl_nax_moe_gu_b1_nvfp4_tp" : ((fmt == 0 && g_tp_q4.count(w) > 0) ? "mtl_nax_moe_gu_b1_tp" : "mtl_moe_gu_b1");
    uint32_t tgs = (fmt == 0 && g_tp_nvfp4.count(w) == 0 && g_tp_q4.count(w) > 0) ? 128u : 256u;
    rad_mtl_dispatch(s, kname, cdiv(n_ff, 32), (uint32_t)n_used, 1, tgs, 1, 1, bufs, 5, &p, sizeof(p));
    return 0;
}
int rad_moe_gu_q4_0_b1_to_q8(hipStream_t s, const uint8_t* w, const float* scales, const void* xq, const int* itop, void* act_q, int n_ff, int k, int n_used, float beta, float lb) { return dispatch_moe_gu_b1(s, w, scales, xq, itop, act_q, n_ff, k, n_used, 1, 0, beta, lb); }
int rad_moe_gu_q4_0_b1_sudot4(hipStream_t s, const uint8_t* w, const float* scales, const void* xq, const int* itop, float* act_out, int n_ff, int k, int n_used, float beta, float lb) { return dispatch_moe_gu_b1(s, w, scales, xq, itop, act_out, n_ff, k, n_used, 0, 0, beta, lb); }
int rad_moe_gu_nvfp4_b1_sudot4(hipStream_t s, const uint8_t* w, const float* scales, const void* xq, const int* itop, float* act_out, int n_ff, int k, int n_used, float beta, float lb) { return dispatch_moe_gu_b1(s, w, scales, xq, itop, act_out, n_ff, k, n_used, 0, 1, beta, lb); }
int rad_moe_gate_up_situ_nvfp4(hipStream_t s, const uint8_t* w, const float* scales, const float* x, const int* itop, float* act_out, int n_ff, int k, float beta, float lb) { return dispatch_moe_gu_b1(s, w, scales, x, itop, act_out, n_ff, k, 8, 0, 2, beta, lb); }
int rad_moe_gate_up_situ_q8_0(hipStream_t s, const uint8_t* w, const float* scales, const float* x, const int* itop, float* act_out, int n_ff, int k, float beta, float lb) { return dispatch_moe_gu_b1(s, w, scales, x, itop, act_out, n_ff, k, 8, 0, 3, beta, lb); }
static int dispatch_moe_gu_grouped(hipStream_t s, const uint8_t* w, const float* scales, const void* xq, const int* exp_counts, const int* exp_offsets, const int* tok_sorted, const int* slot_sorted, void* out_buf, int n_ff, int k, int n_used, int to_q8, int fmt, float beta, float lb, int b) {
    const void* bufs[8] = {w, scales, xq, exp_counts, exp_offsets, tok_sorted, slot_sorted, out_buf};
    MoeGuParams p{n_ff, k, n_used, b, scales != nullptr, to_q8, fmt, beta, lb};
    uint32_t ny = (uint32_t)((b * n_used < 128) ? (b * n_used) : 128);
    g_moe_act_f16_tag = nullptr;
    if (fmt == 0 && rad_mtl_has_nax() && (k & 31) == 0) {
        bool is_nvfp4 = (g_tp_nvfp4.count(w) > 0);
        bool is_tp = (g_tp_q4.count(w) > 0) || is_nvfp4;
        bool want_f16 = ((b >= 32 || (is_tp && b >= 2)) && to_q8 == 1);
        const float* xf32 = want_f16 ? find_xf32_slot(xq) : nullptr;
        void* xh = (want_f16 && xf32 == nullptr) ? find_xf16_slot(xq) : nullptr;
        if (xf32 != nullptr || xh != nullptr) {
            int n_routes = b * n_used;
            size_t x_bytes = (size_t)(n_routes + 128) * (size_t)k * 2u;
            size_t a_bytes = (size_t)(n_routes + 128) * (size_t)n_ff * 2u;
            void* x_sorted = grow_buf_min(g_moe_x_f16, g_moe_x_f16_cap, x_bytes, 13440ULL * 2304ULL * 2ULL);
            void* act_sorted = grow_buf_min(g_moe_act_f16, g_moe_act_f16_cap, a_bytes, 13440ULL * 1024ULL * 2ULL);
            if (is_tp && !is_nvfp4 && b >= 256 && rad_mtl_try_moe_gu_w8a8(s, w, scales, xq, xf32, xh, exp_counts, exp_offsets, tok_sorted, act_sorted, n_ff, k, n_used, beta, lb, b)) { g_moe_act_f16_tag = out_buf; return 0; }
            NaxMoeGatherF16Params gp{n_routes, k};
            if (xf32 != nullptr) {
                const void* gbufs[3] = {xf32, tok_sorted, x_sorted};
                rad_mtl_dispatch(s, "mtl_nax_moe_gather_f32_to_f16", (uint32_t)n_routes, 1, 1, 128, 1, 1, gbufs, 3, &gp, sizeof(gp));
            } else {
                const void* gbufs[3] = {xh, tok_sorted, x_sorted};
                rad_mtl_dispatch(s, "mtl_nax_moe_gather_f16", (uint32_t)n_routes, 1, 1, 128, 1, 1, gbufs, 3, &gp, sizeof(gp));
            }
            const void* fbufs[6] = {w, scales, x_sorted, exp_counts, exp_offsets, act_sorted};
            if (is_tp && b <= 128) {
                uint32_t nz = cdiv(b, 16);
                if (nz > 4u) nz = 4u;
                const char* kn = is_nvfp4 ? "mtl_nax_moe_gu_grouped_nvfp4_tp" : "mtl_nax_moe_gu_grouped_tp_f16_fast";
                uint32_t gtgs = is_nvfp4 ? 64u : 128u;
                rad_mtl_dispatch(s, kn, cdiv(n_ff, 32), ny, nz, gtgs, 1, 1, fbufs, 6, &p, sizeof(p));
            } else if (is_tp) {
                uint32_t nz = (b >= 2048) ? 16u : ((b >= 1024) ? 8u : ((b >= 512) ? 4u : ((b >= 128) ? 2u : 1u)));
                if (is_nvfp4) {
                    rad_mtl_dispatch(s, "mtl_nax_moe_gu_prefill_nvfp4_tp", cdiv(n_ff, 32), ny, nz, 64, 1, 1, fbufs, 6, &p, sizeof(p));
                } else {
                    rad_mtl_dispatch(s, "mtl_nax_moe_gu_prefill_tp", cdiv(n_ff, 64), ny, nz, 128, 1, 1, fbufs, 6, &p, sizeof(p));
                }
            } else {
                uint32_t nz = cdiv(b, 32);
                if (nz > 4u) nz = 4u;
                rad_mtl_dispatch(s, "mtl_nax_moe_gu_prefill_f16", cdiv(n_ff, 64), ny, nz, 128, 1, 1, fbufs, 6, &p, sizeof(p));
            }
            g_moe_act_f16_tag = out_buf;
            return 0;
        }
        if (is_tp) {
            uint32_t nz = cdiv(b, 16);
            rad_mtl_dispatch(s, "mtl_nax_moe_gu_grouped_tp", cdiv(n_ff, 32), ny, nz, 64, 1, 1, bufs, 8, &p, sizeof(p));
        } else if (b >= 64) {
            uint32_t nz = cdiv(b, 32);
            if (nz > 8u) nz = 8u;
            rad_mtl_dispatch(s, "mtl_nax_moe_gu_prefill_i8", cdiv(n_ff, 32), ny, nz, 64, 1, 1, bufs, 8, &p, sizeof(p));
        } else {
            uint32_t nz = cdiv(b, 16);
            rad_mtl_dispatch(s, "mtl_nax_moe_gu_grouped_i8", cdiv(n_ff, 32), ny, nz, 64, 1, 1, bufs, 8, &p, sizeof(p));
        }
        return 0;
    }
    if (fmt == 0 && b >= 32) {
        uint32_t nz_m32 = (b >= 2048) ? 8u : ((b >= 512) ? 4u : ((b >= 128) ? 2u : 1u));
        rad_mtl_dispatch(s, "mtl_moe_gu_prefill_m32", cdiv(n_ff, 32), ny, nz_m32, 128, 1, 1, bufs, 8, &p, sizeof(p));
        return 0;
    }
    uint32_t nz = cdiv(b, 8);
    rad_mtl_dispatch(s, "mtl_moe_gu_grouped", cdiv(n_ff, 32), ny, nz, 128, 1, 1, bufs, 8, &p, sizeof(p));
    return 0;
}
int rad_moe_gu_q4_0_sudot4_to_q8(hipStream_t s, const uint8_t* w, const float* scales, const void* xq, const int* exp_counts, const int* exp_offsets, const int* tok_sorted, const int* slot_sorted, void* act_q, int n_ff, int k, int n_used, float beta, float lb, int b) {
    return dispatch_moe_gu_grouped(s, w, scales, xq, exp_counts, exp_offsets, tok_sorted, slot_sorted, act_q, n_ff, k, n_used, 1, 0, beta, lb, b);
}
int rad_moe_gu_q4_0_wmma_to_q8(hipStream_t s, const uint8_t* w, const float* scales, const void* xq, const int* exp_counts, const int* exp_offsets, const int* tok_sorted, const int* slot_sorted, void* act_q, int n_ff, int k, int n_used, float beta, float lb, int b) {
    return dispatch_moe_gu_grouped(s, w, scales, xq, exp_counts, exp_offsets, tok_sorted, slot_sorted, act_q, n_ff, k, n_used, 1, 0, beta, lb, b);
}
int rad_moe_gu_q4_0_sudot4(hipStream_t s, const uint8_t* w, const float* scales, const void* xq, const int* exp_counts, const int* exp_offsets, const int* tok_sorted, const int* slot_sorted, float* act_out, int n_ff, int k, int n_used, float beta, float lb, int b) {
    return dispatch_moe_gu_grouped(s, w, scales, xq, exp_counts, exp_offsets, tok_sorted, slot_sorted, act_out, n_ff, k, n_used, 0, 0, beta, lb, b);
}
int rad_moe_gu_q4_0_wmma(hipStream_t s, const uint8_t* w, const float* scales, const void* xq, const int* exp_counts, const int* exp_offsets, const int* tok_sorted, const int* slot_sorted, float* act_out, int n_ff, int k, int n_used, float beta, float lb, int b) {
    return dispatch_moe_gu_grouped(s, w, scales, xq, exp_counts, exp_offsets, tok_sorted, slot_sorted, act_out, n_ff, k, n_used, 0, 0, beta, lb, b);
}
int rad_moe_gu_nvfp4_sudot4(hipStream_t s, const uint8_t* w, const float* scales, const void* xq, const int* exp_counts, const int* exp_offsets, const int* tok_sorted, const int* slot_sorted, float* act_out, int n_ff, int k, int n_used, float beta, float lb) {
    return dispatch_moe_gu_grouped(s, w, scales, xq, exp_counts, exp_offsets, tok_sorted, slot_sorted, act_out, n_ff, k, n_used, 0, 1, beta, lb, 64);
}
int rad_moe_gu_nvfp4_batch(hipStream_t s, const uint8_t* w, const float* scales, const float* x, const int* itop, float* act_out, int n_ff, int k, int n_used, float beta, float lb, int b) {
    for (int t = 0; t < b; ++t) {
        dispatch_moe_gu_b1(s, w, scales, x + (size_t)t * k, itop + (size_t)t * n_used, act_out + (size_t)t * n_used * n_ff, n_ff, k, n_used, 0, 2, beta, lb);
    }
    return 0;
}
int rad_moe_gu_q8_0_batch(hipStream_t s, const uint8_t* w, const float* scales, const float* x, const int* itop, float* act_out, int n_ff, int k, int n_used, float beta, float lb, int b) {
    for (int t = 0; t < b; ++t) {
        dispatch_moe_gu_b1(s, w, scales, x + (size_t)t * k, itop + (size_t)t * n_used, act_out + (size_t)t * n_used * n_ff, n_ff, k, n_used, 0, 3, beta, lb);
    }
    return 0;
}
static int dispatch_moe_dn_b1(hipStream_t s, const uint8_t* w, const float* scales, const void* act_in, const int* itop, const float* wtop, const float* conv_w, float* hist, const float* ffn_inp, float* out, int n_embd, int n_ff, int n_used, int has_conv, int fmt) {
    const void* bufs[9] = {w, scales, act_in, itop, wtop, conv_w, hist, ffn_inp, out};
    MoeDnParams p{n_embd, n_ff, n_used, 1, scales != nullptr, has_conv, fmt, 0};
    const char* kname = "mtl_moe_dn_b1";
    uint32_t tgs = 128u;
    if (fmt == 0 && g_tp_nvfp4.count(w) > 0) kname = "mtl_nax_moe_dn_b1_nvfp4_tp";
    else if (fmt == 0 && g_tp_q4.count(w) > 0) {
        if (n_used == 8 && (n_embd & 31) == 0) return rad_mtl_moe_dn_b1_tp_sp2(s, w, scales, act_in, itop, wtop, conv_w, hist, ffn_inp, out, n_embd, n_ff, n_used, has_conv);
        kname = "mtl_nax_moe_dn_b1_tp"; tgs = 256u;
    }
    rad_mtl_dispatch(s, kname, cdiv(n_embd, 32), 1, 1, tgs, 1, 1, bufs, 9, &p, sizeof(p));
    return 0;
}
int rad_moe_dn_conv_add_q4_0_b1_sudot4(hipStream_t s, const uint8_t* w, const float* scales, const void* act_q, const int* itop, const float* wtop, const float* conv_w, float* hist, const float* ffn_inp, float* cur, int n_embd, int n_ff, int n_used) {
    return dispatch_moe_dn_b1(s, w, scales, act_q, itop, wtop, conv_w, hist, ffn_inp, cur, n_embd, n_ff, n_used, 1, 0);
}
int rad_moe_dn_conv_add_nvfp4_b1_sudot4(hipStream_t s, const uint8_t* w, const float* scales, const void* act_q, const int* itop, const float* wtop, const float* conv_w, float* hist, const float* ffn_inp, float* cur, int n_embd, int n_ff, int n_used) {
    return dispatch_moe_dn_b1(s, w, scales, act_q, itop, wtop, conv_w, hist, ffn_inp, cur, n_embd, n_ff, n_used, 1, 1);
}
int rad_moe_down_conv_add_nvfp4(hipStream_t s, const uint8_t* w, const float* scales, const float* act_in, const int* itop, const float* wtop, const float* conv_w, float* hist, const float* ffn_inp, float* cur_out, int n_embd, int n_ff, int n_used) {
    return dispatch_moe_dn_b1(s, w, scales, act_in, itop, wtop, conv_w, hist, ffn_inp, cur_out, n_embd, n_ff, n_used, 1, 2);
}
int rad_moe_down_conv_add_q8_0(hipStream_t s, const uint8_t* w, const float* scales, const float* act_in, const int* itop, const float* wtop, const float* conv_w, float* hist, const float* ffn_inp, float* cur_out, int n_embd, int n_ff, int n_used) {
    return dispatch_moe_dn_b1(s, w, scales, act_in, itop, wtop, conv_w, hist, ffn_inp, cur_out, n_embd, n_ff, n_used, 1, 3);
}
int rad_moe_down_nvfp4(hipStream_t s, const uint8_t* w, const float* scales, const float* act_in, const int* itop, const float* wtop, float* y_out, int n_embd, int n_ff, int n_used) {
    return dispatch_moe_dn_b1(s, w, scales, act_in, itop, wtop, nullptr, nullptr, nullptr, y_out, n_embd, n_ff, n_used, 0, 2);
}
int rad_moe_down_q8_0(hipStream_t s, const uint8_t* w, const float* scales, const float* act_in, const int* itop, const float* wtop, float* y_out, int n_embd, int n_ff, int n_used) {
    return dispatch_moe_dn_b1(s, w, scales, act_in, itop, wtop, nullptr, nullptr, nullptr, y_out, n_embd, n_ff, n_used, 0, 3);
}
static int dispatch_moe_dn_grouped(hipStream_t s, const uint8_t* w, const void* act_q, const int* exp_counts, const int* exp_offsets, const int* tok_sorted, const int* slot_sorted, const float* wt_sorted, float* y_out, int n_embd, int n_ff, int n_used, int b, int zero_first, int fmt) {
    uint32_t ny = (uint32_t)((b * n_used < 128) ? (b * n_used) : 128);
    bool use_nax = (fmt == 0 && rad_mtl_has_nax() && (n_ff & 31) == 0);
    bool is_nvfp4 = (use_nax && g_tp_nvfp4.count(w) > 0);
    bool is_tp = (use_nax && g_tp_q4.count(w) > 0) || is_nvfp4;
    bool use_nax_f16 = (use_nax && (b >= 32 || (is_tp && b >= 2)) && g_moe_act_f16_tag == act_q && g_moe_act_f16 != nullptr);
    g_moe_act_f16_tag = nullptr;
    bool use_nax_pf = (use_nax && b >= 64);
    bool use_nax_f16_grp = (use_nax_f16 && is_tp && b <= 128);
    bool use_m32_non_nax = (!use_nax && fmt == 0 && b >= 32);
    uint32_t nz_m32 = (b >= 2048) ? 8u : ((b >= 512) ? 4u : ((b >= 128) ? 2u : 1u));
    uint32_t nz = use_nax_f16_grp ? (cdiv(b, 16) > 4u ? 4u : cdiv(b, 16)) : (use_nax_f16 ? ((b >= 2048) ? 16u : ((b >= 1024) ? 8u : ((b >= 512) ? 4u : ((b >= 128) ? 2u : 1u)))) : (is_tp ? cdiv(b, 16) : (use_nax_pf ? (cdiv(b, 32) > 8u ? 8u : cdiv(b, 32)) : (use_nax ? cdiv(b, 16) : (use_m32_non_nax ? nz_m32 : cdiv(b, 8))))));
    const char* kname;
    if (use_nax_f16_grp) kname = is_nvfp4 ? "mtl_nax_moe_dn_grouped_nvfp4_tp" : "mtl_nax_moe_dn_grouped_tp_f16_fast";
    else if (use_nax_f16 && is_tp) kname = is_nvfp4 ? "mtl_nax_moe_dn_prefill_nvfp4_tp" : "mtl_nax_moe_dn_prefill_tp";
    else if (use_nax_f16) kname = "mtl_nax_moe_dn_prefill_f16";
    else if (is_tp) kname = "mtl_nax_moe_dn_grouped_tp";
    else if (use_nax_pf) kname = "mtl_nax_moe_dn_prefill_i8";
    else if (use_nax) kname = "mtl_nax_moe_dn_grouped_i8";
    else if (use_m32_non_nax) kname = "mtl_moe_dn_prefill_m32";
    else kname = "mtl_moe_dn_grouped";
    uint32_t gx = (use_nax_f16 && !use_nax_f16_grp) ? (is_nvfp4 ? cdiv(n_embd, 32) : (is_tp ? cdiv(n_embd, 128) : cdiv(n_embd, 64))) : (use_m32_non_nax ? cdiv(n_embd, 64) : cdiv(n_embd, 32));
    const void* act_src = use_nax_f16 ? g_moe_act_f16 : act_q;
    uint32_t tgs = (use_nax_f16 && !is_nvfp4) ? 128 : (use_nax ? 64 : 128);
    if (b <= 4096 && n_used <= 8 && n_embd <= 4096 && (n_embd & 3) == 0) {
        bool f16_slots = (use_nax_f16 && !is_nvfp4) || use_m32_non_nax;
        size_t need = (size_t)b * (size_t)n_used * (size_t)n_embd * (f16_slots ? 2u : 4u);
        float* slots = get_moe_slots(need);
        const void* bufs[8] = {w, act_src, exp_counts, exp_offsets, tok_sorted, slot_sorted, wt_sorted, slots};
        MoeDnParams p{n_embd, n_ff, n_used, b, 0, 0, fmt, f16_slots ? 2 : 1};
        if (!(use_nax_f16 && is_tp && !is_nvfp4 && b >= 256 && f16_slots && rad_mtl_try_moe_dn_w8a8(s, w, act_src, exp_counts, exp_offsets, tok_sorted, slot_sorted, wt_sorted, slots, n_embd, n_ff, n_used, b))) rad_mtl_dispatch(s, kname, gx, ny, nz, tgs, 1, 1, bufs, 8, &p, sizeof(p));
        const void* rbufs[2] = {slots, y_out};
        MoeSlotRedParams rp{n_embd, n_used, b, zero_first ? 0 : 1};
        rad_mtl_dispatch(s, f16_slots ? "mtl_moe_slot_reduce_f16" : "mtl_moe_slot_reduce", cdiv(n_embd >> 2, 128), (uint32_t)b, 1, 128, 1, 1, rbufs, 2, &rp, sizeof(rp));
        return 0;
    }
    if (zero_first) {
        const void* zbuf[1] = {y_out};
        VecNParams zp{b * n_embd};
        rad_mtl_dispatch(s, "mtl_zero_f32", cdiv(b * n_embd, 256), 1, 1, 256, 1, 1, zbuf, 1, &zp, sizeof(zp));
    }
    const void* bufs[8] = {w, act_src, exp_counts, exp_offsets, tok_sorted, slot_sorted, wt_sorted, y_out};
    MoeDnParams p{n_embd, n_ff, n_used, b, 0, 0, fmt, 0};
    rad_mtl_dispatch(s, kname, gx, ny, nz, tgs, 1, 1, bufs, 8, &p, sizeof(p));
    return 0;
}
int rad_moe_dn_q4_0_sudot4(hipStream_t s, const uint8_t* w, const void* act_q, const int* exp_counts, const int* exp_offsets, const int* tok_sorted, const int* slot_sorted, const float* wt_sorted, float* y_out, int n_embd, int n_ff, int n_used, int b) {
    return dispatch_moe_dn_grouped(s, w, act_q, exp_counts, exp_offsets, tok_sorted, slot_sorted, wt_sorted, y_out, n_embd, n_ff, n_used, b, 1, 0);
}
int rad_moe_dn_q4_0_sudot4_nozero(hipStream_t s, const uint8_t* w, const void* act_q, const int* exp_counts, const int* exp_offsets, const int* tok_sorted, const int* slot_sorted, const float* wt_sorted, float* y_out, int n_embd, int n_ff, int n_used, int b) {
    return dispatch_moe_dn_grouped(s, w, act_q, exp_counts, exp_offsets, tok_sorted, slot_sorted, wt_sorted, y_out, n_embd, n_ff, n_used, b, 0, 0);
}
int rad_moe_dn_q4_0_wmma(hipStream_t s, const uint8_t* w, const void* act_q, const int* exp_counts, const int* exp_offsets, const int* tok_sorted, const int* slot_sorted, const float* wt_sorted, float* moe_slots, float* y_out, int n_embd, int n_ff, int n_used, int b) {
    (void)moe_slots;
    return dispatch_moe_dn_grouped(s, w, act_q, exp_counts, exp_offsets, tok_sorted, slot_sorted, wt_sorted, y_out, n_embd, n_ff, n_used, b, 1, 0);
}
int rad_moe_dn_nvfp4_sudot4(hipStream_t s, const uint8_t* w, const void* act_q, const int* exp_counts, const int* exp_offsets, const int* tok_sorted, const int* slot_sorted, const float* wt_sorted, float* y_out, int n_embd, int n_ff, int n_used, int b) {
    return dispatch_moe_dn_grouped(s, w, act_q, exp_counts, exp_offsets, tok_sorted, slot_sorted, wt_sorted, y_out, n_embd, n_ff, n_used, b, 1, 1);
}
int rad_moe_dn_nvfp4_batch(hipStream_t s, const uint8_t* w, const float* scales, const float* act_in, const int* itop, const float* wtop, float* y_out, int n_embd, int n_ff, int n_used, int b) {
    for (int t = 0; t < b; ++t) {
        dispatch_moe_dn_b1(s, w, scales, act_in + (size_t)t * n_used * n_ff, itop + (size_t)t * n_used, wtop + (size_t)t * n_used, nullptr, nullptr, nullptr, y_out + (size_t)t * n_embd, n_embd, n_ff, n_used, 0, 2);
    }
    return 0;
}
int rad_moe_dn_q8_0_batch(hipStream_t s, const uint8_t* w, const float* scales, const float* act_in, const int* itop, const float* wtop, float* y_out, int n_embd, int n_ff, int n_used, int b) {
    for (int t = 0; t < b; ++t) {
        dispatch_moe_dn_b1(s, w, scales, act_in + (size_t)t * n_used * n_ff, itop + (size_t)t * n_used, wtop + (size_t)t * n_used, nullptr, nullptr, nullptr, y_out + (size_t)t * n_embd, n_embd, n_ff, n_used, 0, 3);
    }
    return 0;
}
extern "C" void rad_mtl_inv_vis_x(const void* dst);

int rad_vec_add(hipStream_t s, const float* a, const float* b, float* y, int n) {
    rad_mtl_inv_vis_x(y);
    const void* bufs[3] = {a, b, y};
    VecNParams p{n};
    rad_mtl_dispatch(s, "mtl_vec_add", cdiv(n, 1024), 1, 1, 256, 1, 1, bufs, 3, &p, sizeof(p));
    return 0;
}
int rad_copy_f32(hipStream_t s, const float* src, float* dst, int n) {
    rad_mtl_inv_vis_x(dst);
    const void* bufs[2] = {src, dst};
    VecNParams p{n};
    rad_mtl_dispatch(s, "mtl_copy_f32", cdiv(n, 1024), 1, 1, 256, 1, 1, bufs, 2, &p, sizeof(p));
    return 0;
}
int rad_zero_f32(hipStream_t s, float* ptr, int n) {
    rad_mtl_inv_vis_x(ptr);
    const void* bufs[1] = {ptr};
    VecNParams p{n};
    rad_mtl_dispatch(s, "mtl_zero_f32", cdiv(n, 1024), 1, 1, 256, 1, 1, bufs, 1, &p, sizeof(p));
    return 0;
}
int rad_softcap_argmax(hipStream_t s, float* logits, float cap, int n_unpadded, int* out_tok) {
    const void* bufs[2] = {logits, out_tok};
    SoftcapParams p{cap, n_unpadded, n_unpadded, 1};
    rad_mtl_dispatch(s, "mtl_softcap_argmax_batch", 1, 1, 1, 256, 1, 1, bufs, 2, &p, sizeof(p));
    return 0;
}
int rad_softcap_argmax_batch(hipStream_t s, float* logits, float cap, int vocab_padded, int n_unpadded, int* out_toks, int b) {
    const void* bufs[2] = {logits, out_toks};
    SoftcapParams p{cap, vocab_padded, n_unpadded, b};
    rad_mtl_dispatch(s, "mtl_softcap_argmax_batch", (uint32_t)b, 1, 1, 256, 1, 1, bufs, 2, &p, sizeof(p));
    return 0;
}
int rad_logits_topk64_batch(hipStream_t s, const float* logits, int vocab_padded, int n_unpadded, float* out_vals, int* out_ids, int b) {
    const void* bufs[3] = {logits, out_vals, out_ids};
    SoftcapParams p{0.0f, vocab_padded, n_unpadded, b};
    rad_mtl_dispatch(s, "mtl_logits_topk64_batch", (uint32_t)b, 1, 1, 256, 1, 1, bufs, 3, &p, sizeof(p));
    return 0;
}
int rad_rewind_single_all_slots(hipStream_t s, const uint64_t* slot_ptrs, int su, int idx, int n_slots, int kv_n, int e_n) {
    if (idx < 0) return -1;
    bool idle = rad_mtl_stream_idle(s) != 0;
    size_t kv_b = (size_t)kv_n * 4u, e_b = (size_t)e_n * 4u;
    for (int sl = 0; sl < n_slots; ++sl) {
        const uint64_t* sp = slot_ptrs + (size_t)sl * 8;
        if (idle) {
            memcpy((float*)sp[1] + (size_t)su * kv_n, (const float*)sp[0] + (size_t)idx * kv_n, kv_b);
            memcpy((float*)sp[3] + (size_t)su * kv_n, (const float*)sp[2] + (size_t)idx * kv_n, kv_b);
            memcpy((float*)sp[5] + (size_t)su * e_n, (const float*)sp[4] + (size_t)idx * e_n, e_b);
            memcpy((float*)sp[7] + (size_t)su * e_n, (const float*)sp[6] + (size_t)idx * e_n, e_b);
        } else {
            rad_mtl_blit_copy(s, (float*)sp[1] + (size_t)su * kv_n, (const float*)sp[0] + (size_t)idx * kv_n, kv_b);
            rad_mtl_blit_copy(s, (float*)sp[3] + (size_t)su * kv_n, (const float*)sp[2] + (size_t)idx * kv_n, kv_b);
            rad_mtl_blit_copy(s, (float*)sp[5] + (size_t)su * e_n, (const float*)sp[4] + (size_t)idx * e_n, e_b);
            rad_mtl_blit_copy(s, (float*)sp[7] + (size_t)su * e_n, (const float*)sp[6] + (size_t)idx * e_n, e_b);
        }
    }
    return 0;
}
int rad_rewind_multi_all_slots(hipStream_t s, const uint64_t* slot_ptrs, const int* d_rw_u, const int* d_rw_seq, const int* d_rw_idx, int n_slots, int n_rw, int kv_n, int e_n, int k_stride) {
    bool idle = rad_mtl_stream_idle(s) != 0;
    size_t kv_b = (size_t)kv_n * 4u, e_b = (size_t)e_n * 4u;
    for (int r = 0; r < n_rw; ++r) {
        int u = d_rw_u[r], su = d_rw_seq[r], idx = d_rw_idx[r];
        for (int sl = 0; sl < n_slots; ++sl) {
            const uint64_t* sp = slot_ptrs + (size_t)sl * 8;
            size_t skv = (size_t)(u * k_stride + idx) * kv_n, dkv = (size_t)su * kv_n, se = (size_t)(u * k_stride + idx) * e_n, de = (size_t)su * e_n;
            if (idle) { memcpy((float*)sp[1] + dkv, (const float*)sp[0] + skv, kv_b); memcpy((float*)sp[3] + dkv, (const float*)sp[2] + skv, kv_b); memcpy((float*)sp[5] + de, (const float*)sp[4] + se, e_b); memcpy((float*)sp[7] + de, (const float*)sp[6] + se, e_b); }
            else { rad_mtl_blit_copy(s, (float*)sp[1] + dkv, (const float*)sp[0] + skv, kv_b); rad_mtl_blit_copy(s, (float*)sp[3] + dkv, (const float*)sp[2] + skv, kv_b); rad_mtl_blit_copy(s, (float*)sp[5] + de, (const float*)sp[4] + se, e_b); rad_mtl_blit_copy(s, (float*)sp[7] + de, (const float*)sp[6] + se, e_b); }
        }
    }
    return 0;
}
int rad_shortconv_res_tree(hipStream_t s, const float* raw, const float* conv_w, const float* hist, float* snap, const float* add_src, float* block_dst, float* out, const int* tree_parent, int n_embd, int b) {
    const void* bufs[8] = {raw, conv_w, hist, snap, add_src, block_dst, out, tree_parent};
    ShortConvResBatchParams p{n_embd, b, snap != nullptr ? 1 : 0, block_dst != nullptr ? 1 : 0, 0};
    rad_mtl_dispatch(s, "mtl_shortconv_res_tree", cdiv(n_embd, 256), (uint32_t)b, 1, 256, 1, 1, bufs, 8, &p, sizeof(p));
    return 0;
}
int rad_moe_dn_conv_res_q4_tree(hipStream_t s, const uint8_t* w, const void* act_q, const int* exp_counts, const int* exp_offsets, const int* tok_sorted, const int* slot_sorted, const float* wt_sorted, float* moe_raw, const float* conv_w, const float* hist, float* snap, const float* add_src, float* block_dst, float* out, const int* tree_parent, int n_embd, int n_ff, int n_used, int b) {
    if (b >= 1 && b <= 32 && n_used <= 8 && n_embd <= 4096 && (n_embd & 3) == 0) {
        uint32_t ny = (uint32_t)((b * n_used < 128) ? (b * n_used) : 128);
        bool use_nax = (rad_mtl_has_nax() && (n_ff & 31) == 0);
        bool is_nvfp4 = (use_nax && g_tp_nvfp4.count(w) > 0);
        bool is_tp = (use_nax && g_tp_q4.count(w) > 0) || is_nvfp4;
        bool use_nax_f16 = (use_nax && is_tp && b >= 2 && g_moe_act_f16_tag == act_q && g_moe_act_f16 != nullptr);
        if (b > 16 && !(use_nax_f16 && !is_nvfp4)) goto fallback_tree;
        g_moe_act_f16_tag = nullptr;
        uint32_t nz = use_nax ? cdiv(b, 16) : cdiv(b, 8);
        const char* kname;
        if (use_nax_f16) kname = is_nvfp4 ? "mtl_nax_moe_dn_grouped_nvfp4_tp" : "mtl_nax_moe_dn_grouped_tp_f16_fast";
        else if (is_tp) kname = "mtl_nax_moe_dn_grouped_tp";
        else if (use_nax) kname = "mtl_nax_moe_dn_grouped_i8";
        else kname = "mtl_moe_dn_grouped";
        const void* act_src = use_nax_f16 ? g_moe_act_f16 : act_q;
        uint32_t tgs = (use_nax_f16 && !is_nvfp4) ? 128 : (use_nax ? 64 : 128);
        bool f16_slots = (use_nax_f16 && !is_nvfp4);
        size_t need = (size_t)b * (size_t)n_used * (size_t)n_embd * (f16_slots ? 2u : 4u);
        float* slots = get_moe_slots(need);
        const void* bufs[8] = {w, act_src, exp_counts, exp_offsets, tok_sorted, slot_sorted, wt_sorted, slots};
        MoeDnParams p{n_embd, n_ff, n_used, b, 0, 0, 0, f16_slots ? 2 : 1};
        rad_mtl_dispatch(s, kname, cdiv(n_embd, 32), ny, nz, tgs, 1, 1, bufs, 8, &p, sizeof(p));
        const void* cbufs[8] = {slots, conv_w, hist, snap, add_src, block_dst, out, tree_parent};
        MoeSlotConvTreeParams cp{n_embd, n_used, b, snap != nullptr ? 1 : 0, block_dst != nullptr ? 1 : 0};
        rad_mtl_dispatch(s, f16_slots ? "mtl_moe_slot_reduce_conv_res_tree_f16" : "mtl_moe_slot_reduce_conv_res_tree", cdiv(n_embd, 32), 1, 1, 64, 1, 1, cbufs, 8, &cp, sizeof(cp));
        return 0;
    }
fallback_tree:
    rad_moe_dn_q4_0_sudot4(s, w, act_q, exp_counts, exp_offsets, tok_sorted, slot_sorted, wt_sorted, moe_raw, n_embd, n_ff, n_used, b);
    return rad_shortconv_res_tree(s, moe_raw, conv_w, hist, snap, add_src, block_dst, out, tree_parent, n_embd, b);
}
int rad_wo_conv_res_q4_tree(hipStream_t s, const uint8_t* w, const void* xq, float* o_raw, const float* conv_w, const float* hist, float* snap, const float* add_src, float* block_dst, float* out, const int* tree_parent, int n_embd, int q_dim, int b) {
    if (g_tp_q4.count(w) > 0 && rad_mtl_has_nax() && (q_dim & 31) == 0 && b >= 2 && b <= 32) {
        void* xh = find_xf16_slot(xq);
        if (xh != nullptr) {
            const void* fbufs[9] = {w, xh, conv_w, hist, snap, add_src, block_dst, out, tree_parent};
            WoConvResParams p{n_embd, q_dim, b, 1, snap != nullptr ? 1 : 0, block_dst != nullptr ? 1 : 0};
            rad_mtl_dispatch(s, b <= 16 ? "mtl_nax_wo_conv_res_q4_tp_f16_tree" : "mtl_nax_wo_conv_res_q4_tp_f16_tree_32", cdiv(n_embd, 32), 1, 1, 128, 1, 1, fbufs, 9, &p, sizeof(p));
            return 0;
        }
    }
    rad_gemm_q4_0_sudot4(s, w, xq, o_raw, n_embd, q_dim, b);
    return rad_shortconv_res_tree(s, o_raw, conv_w, hist, snap, add_src, block_dst, out, tree_parent, n_embd, b);
}
int rad_wo_conv_res_q8_tree(hipStream_t s, const uint8_t* w, const void* xq, float* o_raw, const float* conv_w, const float* hist, float* snap, const float* add_src, float* block_dst, float* out, const int* tree_parent, int n_embd, int q_dim, int b) {
    if (rad_mtl_has_nax() && (n_embd & 31) == 0 && (q_dim & 31) == 0 && b >= 2 && b <= 32) {
        void* xh = find_xf16_slot(xq);
        if (xh != nullptr) {
            void* wtp = get_cached_q8_tp(w, n_embd, q_dim);
            const void* fbufs[9] = {wtp, xh, conv_w, hist, snap, add_src, block_dst, out, tree_parent};
            WoConvResParams p{n_embd, q_dim, b, 0, snap != nullptr ? 1 : 0, block_dst != nullptr ? 1 : 0};
            rad_mtl_dispatch(s, b <= 16 ? "mtl_nax_wo_conv_res_q8_tp_f16_tree" : "mtl_nax_wo_conv_res_q8_tp_f16_tree_32", cdiv(n_embd, 32), 1, 1, 128, 1, 1, fbufs, 9, &p, sizeof(p));
            return 0;
        }
    }
    rad_gemm_q8_0_sudot4(s, w, xq, o_raw, n_embd, q_dim, b);
    return rad_shortconv_res_tree(s, o_raw, conv_w, hist, snap, add_src, block_dst, out, tree_parent, n_embd, b);
}
int rad_kv_conv_qkvr_store_tree(hipStream_t s, float* q, const float* k_raw, const float* v_raw, float* r, const float* k_conv_w, const float* v_conv_w, const float* k_dyn, const float* v_dyn, const float* k_hist, const float* v_hist, float* k_snap, float* v_snap, const float* q_clip, const float* rel_clip, void* kc, void* vc, uint16_t* ks, uint16_t* vs, const int* d_pos0, const int* tree_parent, const int* tree_depth, int b, int is_swa, int is_q8kv, int n_head, int n_head_kv, int dh, int d_rel, int max_ctx, float qk_thresh, float rel_thresh, float log_floor, float log_alpha) {
    KvConvStoreParams p{b, 1, b, is_swa, n_head, n_head_kv, dh, d_rel, max_ctx, k_dyn != nullptr, k_snap != nullptr, is_q8kv, 0, qk_thresh, rel_thresh, log_floor, log_alpha};
    uint32_t grid = (uint32_t)((n_head + n_head_kv) * b);
    if (rad_mtl_has_nax() && dh == 128 && n_head == 3 * n_head_kv && d_rel == 16 && b >= 2 && b <= 32) {
        size_t need = ((size_t)n_head_kv * 96u + 16u) * 128u * 2u;
        void* qh = grow_buf_min(g_attn_q_h16, g_attn_q_h16_cap, need, (16u * 96u + 16u) * 128u * 2u);
        g_attn_q_h16_tag = q;
        const void* bufs[22] = {q, k_raw, v_raw, r, k_conv_w, v_conv_w, k_dyn, v_dyn, k_hist, v_hist, k_snap, v_snap, q_clip, rel_clip, kc, vc, ks, vs, d_pos0, tree_parent, tree_depth, qh};
        rad_mtl_dispatch(s, "mtl_nax_kv_conv_qkvr_store_tree_h16", grid, 1, 1, 32, 1, 1, bufs, 22, &p, sizeof(p));
        return 0;
    }
    g_attn_q_h16_tag = nullptr;
    const void* bufs[21] = {q, k_raw, v_raw, r, k_conv_w, v_conv_w, k_dyn, v_dyn, k_hist, v_hist, k_snap, v_snap, q_clip, rel_clip, kc, vc, ks, vs, d_pos0, tree_parent, tree_depth};
    rad_mtl_dispatch(s, "mtl_kv_conv_qkvr_store_tree", grid, 1, 1, 32, 1, 1, bufs, 21, &p, sizeof(p));
    return 0;
}
int rad_attn_tree(hipStream_t s, const float* q, const float* r, const float* sinks, const float* rel_bias, const void* kc, const void* vc, const uint16_t* ks, const uint16_t* vs, const float* gate, const int* d_pos0, const int* tree_depth, const uint32_t* tree_anc, void* out_buf, int n_head, int n_head_kv, int dh, int d_rel, int rel_extent, int swa_window, int is_swa, int is_q8kv, int out_q8, int max_ctx, int b) {
    static int use_swa_direct = (getenv("RAD_SWA_DIRECT") != nullptr && strcmp(getenv("RAD_SWA_DIRECT"), "1") == 0) ? 1 : 0;
    if (use_swa_direct && dh == 128 && b >= 2 && b <= 16 && is_swa != 0 && rad_mtl_has_nax() && n_head == 3 * n_head_kv && d_rel == 16 && g_attn_q_h16_tag == q && g_attn_q_h16 != nullptr && (out_q8 == 0 || !g_tp_q4.empty() || !g_q8_to_tp_cache.empty())) {
        g_attn_q_h16_tag = nullptr;
        void* dst_buf = out_buf;
        int eff_out_q8 = out_q8;
        if (out_q8 == 1 && (!g_tp_q4.empty() || !g_q8_to_tp_cache.empty())) {
            dst_buf = rad_mtl_alloc_xf16_slot(out_buf, (size_t)(b + 64) * (size_t)(n_head * dh) * 2u);
            eff_out_q8 = 2;
        } else if (out_q8) {
            invalidate_xf16_slot(out_buf);
        }
        NaxAttnSplitKParams nsp{n_head, n_head_kv, dh, d_rel, rel_extent, swa_window, is_swa, max_ctx, b, gate != nullptr ? 1 : 0, is_q8kv, eff_out_q8, 1, 1};
        const void* dbufs[13] = {g_attn_q_h16, r, sinks, rel_bias, kc, vc, ks, vs, gate, d_pos0, tree_depth, tree_anc, dst_buf};
        rad_mtl_dispatch(s, "mtl_nax_attn_tree_direct_h16_16x64", (uint32_t)n_head, 1, 1, 64, 1, 1, dbufs, 13, &nsp, sizeof(nsp));
        return 0;
    }
    if (dh == 128 && b >= 2 && b <= 32) {
        int n_splits = rad_mtl_has_nax() ? (is_swa ? ((3 * b > 32) ? 5 : 10) : ((3 * b > 32) ? 10 : 20)) : (is_swa ? 8 : 16);
        ensure_attn_splitk(b, n_head, n_splits);
        void* dst_buf = out_buf;
        int eff_out_q8 = out_q8;
        if (out_q8 == 1 && rad_mtl_has_nax() && (!g_tp_q4.empty() || !g_q8_to_tp_cache.empty())) {
            dst_buf = rad_mtl_alloc_xf16_slot(out_buf, (size_t)(b + 64) * (size_t)(n_head * dh) * 2u);
            eff_out_q8 = 2;
        } else if (out_q8) {
            invalidate_xf16_slot(out_buf);
        }
        AttnSplitKParams sp{n_head, n_head_kv, dh, d_rel, rel_extent, swa_window, is_swa, max_ctx, b, gate != nullptr ? 1 : 0, is_q8kv, eff_out_q8, n_splits};
        if (rad_mtl_has_nax() && n_head == 3 * n_head_kv && d_rel == 16) {
            NaxAttnSplitKParams nsp{n_head, n_head_kv, dh, d_rel, rel_extent, swa_window, is_swa, max_ctx, b, gate != nullptr ? 1 : 0, is_q8kv, eff_out_q8, n_splits, 1};
            if (g_attn_q_h16_tag == q && g_attn_q_h16 != nullptr) {
                g_attn_q_h16_tag = nullptr;
                const void* sh1[14] = {g_attn_q_h16, r, sinks, rel_bias, kc, vc, ks, vs, d_pos0, tree_depth, tree_anc, g_attn_sk_m, g_attn_sk_l, g_attn_sk_o};
                rad_mtl_dispatch(s, "mtl_nax_attn_tree_splitk_h16_32x64", (uint32_t)n_head_kv, cdiv(3 * b, 32), (uint32_t)n_splits, 128, 1, 1, sh1, 14, &nsp, sizeof(nsp));
            } else {
                const void* s1[14] = {q, r, sinks, rel_bias, kc, vc, ks, vs, d_pos0, tree_depth, tree_anc, g_attn_sk_m, g_attn_sk_l, g_attn_sk_o};
                rad_mtl_dispatch(s, "mtl_nax_attn_tree_splitk", (uint32_t)n_head_kv, cdiv(3 * b, 32), (uint32_t)n_splits, 128, 1, 1, s1, 14, &nsp, sizeof(nsp));
            }
        } else {
            const void* s1[14] = {q, r, sinks, rel_bias, kc, vc, ks, vs, d_pos0, tree_depth, tree_anc, g_attn_sk_m, g_attn_sk_l, g_attn_sk_o};
            rad_mtl_dispatch(s, "mtl_attn_tree_splitk", (uint32_t)n_head * cdiv(b, 4), 1, (uint32_t)n_splits, 128, 1, 1, s1, 14, &sp, sizeof(sp));
        }
        const void* s2[5] = {g_attn_sk_m, g_attn_sk_l, g_attn_sk_o, gate, dst_buf};
        rad_mtl_dispatch(s, "mtl_attn_splitk_reduce", (uint32_t)n_head, (uint32_t)b, 1, 32, 1, 1, s2, 5, &sp, sizeof(sp));
        return 0;
    }
    if (out_q8 == 1 && rad_mtl_has_nax() && dh == 128 && b >= 2 && (!g_tp_q4.empty() || !g_q8_to_tp_cache.empty())) {
        void* xh = rad_mtl_alloc_xf16_slot(out_buf, (size_t)(b + 64) * (size_t)(n_head * dh) * 2u);
        const void* fbufs[13] = {q, r, sinks, rel_bias, kc, vc, ks, vs, gate, d_pos0, tree_depth, tree_anc, xh};
        AttnUniParams p{n_head, n_head_kv, dh, d_rel, rel_extent, swa_window, is_swa, max_ctx, b, gate != nullptr ? 1 : 0, is_q8kv, 2, 0};
        rad_mtl_dispatch(s, "mtl_attn_tree", (uint32_t)n_head, cdiv(b, 4), 1, 128, 1, 1, fbufs, 13, &p, sizeof(p));
        return 0;
    }
    if (out_q8) invalidate_xf16_slot(out_buf);
    const void* bufs[13] = {q, r, sinks, rel_bias, kc, vc, ks, vs, gate, d_pos0, tree_depth, tree_anc, out_buf};
    AttnUniParams p{n_head, n_head_kv, dh, d_rel, rel_extent, swa_window, is_swa, max_ctx, b, gate != nullptr ? 1 : 0, is_q8kv, out_q8, 0};
    rad_mtl_dispatch(s, "mtl_attn_tree", (uint32_t)n_head, cdiv(b, 4), 1, 128, 1, 1, bufs, 13, &p, sizeof(p));
    return 0;
}
int rad_kv_conv_qkvr_store_ex(hipStream_t s, float* q, const float* k_raw, const float* v_raw, float* r, const float* k_conv_w, const float* v_conv_w, const float* k_dyn, const float* v_dyn, float* k_hist, float* v_hist, float* k_snap, float* v_snap, const float* q_clip, const float* rel_clip, void* kc, void* vc, uint16_t* ks, uint16_t* vs, const int* d_pos0, const int* d_seq_ids, int b, int n_users, int k_len, int is_swa, int n_head, int n_head_kv, int dh, int d_rel, int max_ctx, int is_q8kv, int is_multi, float qk_thresh, float rel_thresh, float log_floor, float log_alpha) {
    return dispatch_kv_conv_uni(s, q, k_raw, v_raw, r, k_conv_w, v_conv_w, k_dyn, v_dyn, k_hist, v_hist, k_snap, v_snap, q_clip, rel_clip, kc, vc, ks, vs, d_pos0, d_seq_ids, b, n_users, k_len, is_swa, n_head, n_head_kv, dh, d_rel, max_ctx, is_q8kv, is_multi, qk_thresh, rel_thresh, log_floor, log_alpha);
}
int rad_attn_uni_ex(hipStream_t s, const float* q, const float* r, const float* sinks, const float* rel_bias, const void* kc, const void* vc, const uint16_t* ks, const uint16_t* vs, const float* gate, const int* d_pos0, const int* d_seq_ids, void* out_buf, int n_head, int n_head_kv, int dh, int d_rel, int rel_extent, int swa_window, int is_swa, int max_ctx, int b, int is_q8kv, int out_q8, int is_multi) {
    return dispatch_attn_uni(s, q, r, sinks, rel_bias, kc, vc, ks, vs, gate, d_pos0, d_seq_ids, out_buf, n_head, n_head_kv, dh, d_rel, rel_extent, swa_window, is_swa, max_ctx, b, is_q8kv, out_q8, is_multi);
}
static std::mutex g_bridge_evict_mtx;
void rad_bridge_evict_ptr(const void* ptr) {
    if (!ptr) return;
    std::vector<void*> to_free;
    {
        std::lock_guard<std::mutex> lk(g_bridge_evict_mtx);
        auto it_q4 = g_q4_to_i8_cache.find(ptr);
        if (it_q4 != g_q4_to_i8_cache.end()) {
            Q4I8Entry e = it_q4->second;
            g_q4_to_i8_cache.erase(it_q4);
            if (g_q4_to_i8_bytes >= e.bytes) g_q4_to_i8_bytes -= e.bytes; else g_q4_to_i8_bytes = 0;
            if (e.wi8) to_free.push_back(e.wi8);
            if (e.sw) to_free.push_back(e.sw);
        }
        auto it_f32 = g_f32_to_f16_cache.find(ptr);
        if (it_f32 != g_f32_to_f16_cache.end()) {
            void* p = it_f32->second;
            g_f32_to_f16_cache.erase(it_f32);
            if (p) to_free.push_back(p);
        }
        auto it_bf16 = g_bf16_to_f16_cache.find(ptr);
        if (it_bf16 != g_bf16_to_f16_cache.end()) {
            void* p = it_bf16->second;
            g_bf16_to_f16_cache.erase(it_bf16);
            if (p) to_free.push_back(p);
        }
        auto it_q8 = g_q8_to_tp_cache.find(ptr);
        if (it_q8 != g_q8_to_tp_cache.end()) {
            void* p = it_q8->second;
            g_q8_to_tp_cache.erase(it_q8);
            if (p) to_free.push_back(p);
        }
        g_tp_q4.erase(ptr);
        g_tp_nvfp4.erase(ptr);
        for (int i = 0; i < 16; ++i) {
            if (g_xf16_slots[i].xq == ptr || g_xf16_slots[i].src_f32 == ptr) {
                g_xf16_slots[i].xq = nullptr;
                g_xf16_slots[i].src_f32 = nullptr;
                g_xf16_slots[i].i8_valid = 0;
            }
        }
        if (g_flux_f16_tag == ptr) g_flux_f16_tag = nullptr;
        if (g_router_part_tag == ptr) g_router_part_tag = nullptr;
        if (g_attn_q_h16_tag == ptr) g_attn_q_h16_tag = nullptr;
        if (g_moe_act_f16_tag == ptr) g_moe_act_f16_tag = nullptr;
    }
    for (void* p : to_free) hipFree(p);
}
void rad_bridge_cache_clear() {
    hipStreamSynchronize(nullptr);
    std::vector<void*> to_free;
    {
        std::lock_guard<std::mutex> lk(g_bridge_evict_mtx);
        for (auto& kv : g_q4_to_i8_cache) {
            if (kv.second.wi8) to_free.push_back(kv.second.wi8);
            if (kv.second.sw) to_free.push_back(kv.second.sw);
        }
        g_q4_to_i8_cache.clear();
        g_q4_to_i8_bytes = 0;
        g_tp_q4.clear();
        g_tp_nvfp4.clear();
        for (auto& kv : g_f32_to_f16_cache) if (kv.second) to_free.push_back(kv.second);
        g_f32_to_f16_cache.clear();
        for (auto& kv : g_bf16_to_f16_cache) if (kv.second) to_free.push_back(kv.second);
        g_bf16_to_f16_cache.clear();
        for (auto& kv : g_q8_to_tp_cache) if (kv.second) to_free.push_back(kv.second);
        g_q8_to_tp_cache.clear();
    }
    rad_mtl_clear_q8_direct_i8();
    for (void* p : to_free) hipFree(p);
}

static void* g_sh_act_i8 = nullptr;
static size_t g_sh_act_i8_cap = 0;
static void* g_sh_act_sx = nullptr;
static size_t g_sh_act_sx_cap = 0;

int rad_mtl_shared_mlp_i8(
    hipStream_t s,
    const uint8_t* w_gate,
    const uint8_t* w_up,
    const uint8_t* w_down,
    const void* xq,
    float* sh_out,
    int n_embd,
    int n_ff,
    int b
) {
    if (!rad_mtl_has_nax() || !prefill_i8_enabled() || b < 256 || n_ff != 512 || (n_embd & 127) != 0) return 1;
    if (g_tp_q4.count(w_gate) == 0 || g_tp_q4.count(w_up) == 0 || g_tp_q4.count(w_down) == 0) return 1;
    Xf16Slot* slot = find_xf16_slot_entry(xq);
    void* xh = (slot != nullptr && slot->xh_valid != 0) ? (slot->ext_xh ? slot->ext_xh : slot->xh) : nullptr;
    if (!slot || (!slot->i8_valid && !xh && !slot->src_f32)) return 1;
    void* xi8 = nullptr;
    void* sx = nullptr;
    ensure_slot_i8(s, slot, xh, n_embd, b, xi8, sx);
    if (!xi8 || !sx) return 1;
    void* wg_i8 = nullptr; void* swg = nullptr;
    void* wu_i8 = nullptr; void* swu = nullptr;
    void* wd_i8 = nullptr; void* swd = nullptr;
    if (!get_cached_q4_i8(s, w_gate, n_ff, n_embd, wg_i8, swg)) return 1;
    if (!get_cached_q4_i8(s, w_up, n_ff, n_embd, wu_i8, swu)) return 1;
    if (!get_cached_q4_i8(s, w_down, n_embd, n_ff, wd_i8, swd)) return 1;
    size_t b_pad = (size_t)((b + 127) & ~127);
    void* ai8 = grow_buf(g_sh_act_i8, g_sh_act_i8_cap, b_pad * (size_t)n_ff);
    void* asx = grow_buf(g_sh_act_sx, g_sh_act_sx_cap, b_pad * 4u);
    if (!ai8 || !asx) return 1;
    GemmParams p_gu{n_ff, n_embd, b, 1.0f};
    const void* gubufs[8] = {wg_i8, swg, wu_i8, swu, xi8, sx, ai8, asx};
    static int sh_gu_bm32 = -1;
    if (sh_gu_bm32 < 0) {
        const char* e = getenv("RAD_SH_GU_BM32");
        sh_gu_bm32 = (e && e[0] == '0') ? 0 : 1;
    }
    if (sh_gu_bm32 && b >= 1024) {
        rad_mtl_dispatch(s, "mtl_nax_sh_gu_silu_i8_32x512", cdiv(b, 32), 1, 1, 256, 1, 1, gubufs, 8, &p_gu, sizeof(p_gu));
    } else {
        rad_mtl_dispatch(s, "mtl_nax_sh_gu_silu_i8_16x512", cdiv(b, 16), 1, 1, 256, 1, 1, gubufs, 8, &p_gu, sizeof(p_gu));
    }
    rad_mtl_clear_f16_out(sh_out);
    GemmParams p_dn{n_embd, n_ff, b, 1.0f};
    const void* dnbufs[5] = {wd_i8, ai8, sh_out, swd, asx};
    static int sh_dn_f16 = -1;
    if (sh_dn_f16 < 0) {
        const char* e = getenv("RAD_SH_DN_F16");
        sh_dn_f16 = (e && e[0] == '0') ? 0 : 1;
    }
    if (sh_dn_f16 && (n_embd & 127) == 0) {
        if (b <= 768) {
            rad_mtl_dispatch(s, "mtl_nax_gemm_i8_32x128_4sg_dyn_f16", cdiv(n_embd, 128), cdiv(b, 32), 1, 128, 1, 1, dnbufs, 5, &p_dn, sizeof(p_dn));
        } else {
            rad_mtl_dispatch(s, "mtl_nax_gemm_i8_128x128_8sg_nt_f16", 16, cdiv((int)(cdiv(n_embd, 128) * cdiv(b, 128)), 16), 1, 256, 1, 1, dnbufs, 5, &p_dn, sizeof(p_dn));
        }
        rad_mtl_mark_f16_out(sh_out);
    } else {
        if (b <= 768) {
            rad_mtl_dispatch(s, "mtl_nax_gemm_i8_32x128_4sg_dyn", cdiv(n_embd, 128), cdiv(b, 32), 1, 128, 1, 1, dnbufs, 5, &p_dn, sizeof(p_dn));
        } else {
            rad_mtl_dispatch(s, "mtl_nax_gemm_i8_128x128_8sg_nt", 16, cdiv((int)(cdiv(n_embd, 128) * cdiv(b, 128)), 16), 1, 256, 1, 1, dnbufs, 5, &p_dn, sizeof(p_dn));
        }
    }
    return 0;
}

extern "C" int rad_mtl_try_gu_act_w8a8(
    hipStream_t s,
    const uint8_t* w_gate,
    const uint8_t* w_up,
    const void* xq,
    void* act_q8,
    int n_ff,
    int k_dim,
    int b,
    int act_kind
) {
    static int env_gu_w8 = -1;
    if (env_gu_w8 < 0) {
        const char* e = getenv("RAD_DENSE_GU_W8");
        env_gu_w8 = (e && e[0] == '0') ? 0 : 1;
    }
    if (!env_gu_w8 || !rad_mtl_has_nax() || !prefill_i8_enabled() || b < 128 || b > 384 || (n_ff & 127) != 0 || (k_dim & 63) != 0 || act_kind == 2 || act_kind == 4) return 1;
    if (g_tp_q4.count(w_gate) == 0 || g_tp_q4.count(w_up) == 0) return 1;
    Xf16Slot* slot = find_xf16_slot_entry(xq);
    if (!slot || (!slot->i8_valid && !slot->xh && !slot->ext_xh && !slot->src_f32)) return 1;
    void* xi8 = nullptr;
    void* sx = nullptr;
    if (!rad_mtl_ensure_xf16_i8_slot(s, xq, k_dim, b, &xi8, &sx)) return 1;
    void* wg_i8 = nullptr; void* swg = nullptr;
    void* wu_i8 = nullptr; void* swu = nullptr;
    if (!get_cached_q4_i8(s, w_gate, n_ff, k_dim, wg_i8, swg)) return 1;
    if (!get_cached_q4_i8(s, w_up, n_ff, k_dim, wu_i8, swu)) return 1;
    void* ah = rad_mtl_alloc_xf16_for_f32(act_q8, nullptr, n_ff, b);
    if (!ah) return 1;
    struct { int n_ff; int k_dim; int B; int act_kind; } gp{n_ff, k_dim, b, act_kind};
    const void* gbufs[7] = {wg_i8, swg, wu_i8, swu, xi8, sx, ah};
    if (b >= 384 && (n_ff & 63) == 0) {
        uint32_t tot = cdiv(n_ff, 64) * cdiv(b, 128);
        rad_mtl_dispatch(s, "mtl_nax_gu_act_w8a8_128x64_8sg_f16", 16, cdiv((int)tot, 16), 1, 256, 1, 1, gbufs, 7, &gp, sizeof(gp));
    } else {
        uint32_t tot = cdiv(n_ff, 128) * cdiv(b, 64);
        rad_mtl_dispatch(s, "mtl_nax_gu_act_w8a8_64x128_8sg_f16", 16, cdiv((int)tot, 16), 1, 256, 1, 1, gbufs, 7, &gp, sizeof(gp));
    }
    void* ai8 = nullptr;
    void* asx = nullptr;
    rad_mtl_ensure_xf16_i8_slot(s, act_q8, n_ff, b, &ai8, &asx);
    return 0;
}
}
