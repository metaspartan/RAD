#include "rad_metal_rt.h"
#include <mach/mach.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <unordered_map>
#include <vector>
extern "C" int rad_mtl_is_tp_q4(const void* w);
extern "C" void rad_mtl_invalidate_xf16(const void* xq);
extern "C" void rad_mtl_set_xf16_from_f32(hipStream_t s, const float* x, const void* xq, int k, int b);
extern "C" void* rad_mtl_alloc_xf16_for_f32(const void* xq, const float* x, int k, int b);
extern "C" void* rad_mtl_swap_xf16_for_f32(const void* xq, const float* expected_prev_f32, const float* new_f32, int k, int b, void** out_prev_xh);
extern "C" void* rad_mtl_ensure_xf16_for_xq(hipStream_t s, const void* xq, int k, int b);
extern "C" void* rad_mtl_find_xf16_by_f32(const float* x);
extern "C" int rad_mtl_get_xf16_i8_slot(const void* xq, void** out_xi8, void** out_sx);
extern "C" int rad_mtl_try_claim_expect_f16(const void* dst);
extern "C" void rad_mtl_save_hc_norm_h(const float* f32_ptr, void* h_ptr);
extern "C" void rad_mtl_ensure_q8_for_xq(hipStream_t s, const void* xq, int k, int b);
extern "C" void* rad_mtl_cached_w_f16(const float* w, size_t n_elems);
extern "C" int rad_zero_f32(hipStream_t s, float* y, int n);
extern "C" int hipMalloc(void** ptr, size_t size);
extern "C" int hipFree(void* ptr);
extern "C" int hipMemGetInfo(size_t* free_b, size_t* total_b);
extern "C" int hipStreamSynchronize(hipStream_t s);

struct HcBasicParamsHost {
    int n_embd;
    int hc_mult;
    int b_cnt;
    int has_w;
    float eps;
};

struct MoeRouteParamsHost {
    int n_exp;
    int topk;
    int b_cnt;
    int use_sigmoid;
    int norm_topk;
    float scale;
    int has_bias;
};

struct MoeGuParamsHost {
    int n_ff;
    int k_dim;
    int topk;
    int b_cnt;
    int act_kind;
};

struct MoeDnParamsHost {
    int n_embd;
    int n_ff;
    int topk;
    int b_cnt;
};

struct FluxAdalnQ8ParamsHost {
    int dim;
    int seq_len;
    float eps;
    int mode;
    int write_q8;
};

struct MtpPreFcParamsHost {
    int n_embd;
    int b_cnt;
    float eps;
    float offset;
};

struct SituMulParamsHost {
    int n;
    float beta;
};

struct SampleTopkParamsHost {
    int vocab;
    int b_cnt;
    float temp;
    int top_k;
    float top_p;
    float min_p;
    uint64_t seed;
};

struct MoeGroupParamsHost {
    int n_exp;
    int total_pairs;
};

struct MoeGuGroupedParamsHost {
    int n_ff;
    int k_dim;
    int topk;
    int act_kind;
};

struct MoeDnGroupedParamsHost {
    int n_embd;
    int n_ff;
    int topk;
};

static inline uint32_t qm_cdiv(int a, int b) {
    return (uint32_t)((a + b - 1) / b);
}

extern "C" int rad_mtl_ensure_xf16_i8_slot(hipStream_t s, const void* xq, int k, int b, void** out_xi8, void** out_sx);
extern "C" int rad_mtl_consume_f16_out(const void* ptr);
extern "C" void rad_mtl_clear_f16_out(const void* ptr);

static const void* g_hc_in_i8_tag = nullptr;
static int g_hc_in_i8_b = 0;
static int g_hc_in_i8_k = 0;
static const float* g_hc_norm_i8_ptr = nullptr;
static int g_hc_norm_i8_b = 0;
static const void* g_hc_low_i8_tag = nullptr;
static int g_hc_low_i8_b = 0;

extern "C" {

int rad_llm_hc_init(hipStream_t s, const float* x_in, float* streams, int n_embd, int hc_mult, int b) {
    const void* bufs[2] = {x_in, streams};
    HcBasicParamsHost p{n_embd, hc_mult, b, 0, 0.0f};
    rad_mtl_dispatch(s, "mtl_llm_hc_init", qm_cdiv(n_embd, 256), (uint32_t)b, 1, 256, 1, 1, bufs, 2, &p, sizeof(p));
    return 0;
}

int rad_llm_hc_group_rmsnorm(hipStream_t s, const float* streams, const float* w_norm, float* norm_buf, int n_embd, int hc_mult, int b, float eps) {
    const void* bufs[3] = {streams, w_norm, norm_buf};
    HcBasicParamsHost p{n_embd, hc_mult, b, 1, eps};
    rad_mtl_dispatch(s, "mtl_llm_hc_group_rmsnorm", (uint32_t)hc_mult, (uint32_t)b, 1, 256, 1, 1, bufs, 3, &p, sizeof(p));
    return 0;
}

int rad_llm_hc_scale_silu(hipStream_t s, float* x, float scale, int n) {
    const void* bufs[1] = {x};
    HcBasicParamsHost p{n, 1, 1, 0, scale};
    rad_mtl_dispatch(s, "mtl_llm_hc_scale_silu", qm_cdiv(n, 256), 1, 1, 256, 1, 1, bufs, 1, &p, sizeof(p));
    return 0;
}

int rad_llm_hc_mean_collapse(hipStream_t s, const float* src, const float* gate, float* dst, int n_embd, int hc_mult, int b) {
    const void* bufs[3] = {src, gate ? gate : src, dst};
    HcBasicParamsHost p{n_embd, hc_mult, b, gate != nullptr ? 1 : 0, 0.0f};
    rad_mtl_dispatch(s, "mtl_llm_hc_mean_collapse", qm_cdiv(n_embd, 256), (uint32_t)b, 1, 256, 1, 1, bufs, 3, &p, sizeof(p));
    return 0;
}

struct HcFusedParamsHost {
    int n_embd;
    int hc_mult;
    int b_cnt;
    int flag;
    int write_q8;
    float eps;
};

int rad_llm_hc_group_rmsnorm_q8(hipStream_t s, const float* streams, const float* w_norm, float* norm_buf, void* q8_out, int n_embd, int hc_mult, int b, float eps, int write_q8) {
    g_hc_in_i8_tag = nullptr;
    g_hc_norm_i8_ptr = nullptr;
    int do_q8 = 0;
    void* dst_q = q8_out ? q8_out : (void*)norm_buf;
    if (write_q8 != 0 && q8_out != nullptr && (n_embd & 31) == 0) {
        if (b >= 2 && rad_mtl_has_nax()) {
            void* xh = rad_mtl_alloc_xf16_for_f32(q8_out, norm_buf, n_embd * hc_mult, b);
            if (xh != nullptr) { dst_q = xh; do_q8 = 2; }
        } else {
            do_q8 = 1;
        }
    }
    const void* bufs[4] = {streams, w_norm, norm_buf, dst_q};
    HcFusedParamsHost p{n_embd, hc_mult, b, 1, do_q8, eps};
    rad_mtl_dispatch(s, "mtl_llm_hc_group_rmsnorm_q8", (uint32_t)hc_mult, (uint32_t)b, 1, 256, 1, 1, bufs, 4, &p, sizeof(p));
    return 0;
}

int rad_llm_hc_scale_silu_inject_q8(hipStream_t s, const float* low_in, float* low_out, float* inject_g, void* q8_out, int low_stride, int low_rank, int hc_mult, int b, int write_q8) {
    int do_q8 = 0;
    void* dst_q = q8_out ? q8_out : (void*)low_out;
    if (write_q8 != 0 && q8_out != nullptr && (low_rank & 31) == 0) {
        if (b >= 2 && rad_mtl_has_nax()) {
            void* xh = rad_mtl_alloc_xf16_for_f32(q8_out, low_out, low_rank, b);
            if (xh != nullptr) { dst_q = xh; do_q8 = 2; }
        } else {
            do_q8 = 1;
        }
    }
    const void* bufs[4] = {low_in, low_out, inject_g ? (void*)inject_g : (void*)low_out, dst_q};
    HcFusedParamsHost p{low_rank, hc_mult, b, low_stride, do_q8, inject_g != nullptr ? 1.0f : 0.0f};
    rad_mtl_dispatch(s, "mtl_llm_hc_scale_silu_inject_q8", (uint32_t)b, 1, 1, 256, 1, 1, bufs, 4, &p, sizeof(p));
    return 0;
}

int rad_llm_hc_mean_collapse_q8(hipStream_t s, const float* src, const float* gate, float* dst, void* q8_out, int n_embd, int hc_mult, int b, int write_q8) {
    int do_q8 = 0;
    void* dst_q = q8_out ? q8_out : (void*)dst;
    if (write_q8 != 0 && q8_out != nullptr && (n_embd & 31) == 0) {
        if (b >= 2 && rad_mtl_has_nax()) {
            void* xh = rad_mtl_alloc_xf16_for_f32(q8_out, dst, n_embd, b);
            if (xh != nullptr) { dst_q = xh; do_q8 = 2; }
        } else {
            do_q8 = 1;
        }
    }
    const void* bufs[4] = {src, gate ? gate : src, dst, dst_q};
    HcFusedParamsHost p{n_embd, hc_mult, b, gate != nullptr ? 1 : 0, do_q8, 0.0f};
    if ((n_embd & 3) == 0 && do_q8 != 1) {
        rad_mtl_dispatch(s, "mtl_llm_hc_mean_collapse_q8_v4", qm_cdiv(n_embd >> 2, 256), (uint32_t)b, 1, 256, 1, 1, bufs, 4, &p, sizeof(p));
    } else {
        rad_mtl_dispatch(s, "mtl_llm_hc_mean_collapse_q8", qm_cdiv(n_embd, 256), (uint32_t)b, 1, 256, 1, 1, bufs, 4, &p, sizeof(p));
    }
    return 0;
}

int rad_llm_hc_inject_scalars(hipStream_t s, float* streams, const float* delta, const float* inject_g, int n_embd, int hc_mult, int b) {
    const void* bufs[3] = {streams, delta, inject_g};
    HcBasicParamsHost p{n_embd, hc_mult, b, 1, 0.0f};
    rad_mtl_dispatch(s, "mtl_llm_hc_inject_scalars", qm_cdiv(n_embd, 256), (uint32_t)b, 1, 256, 1, 1, bufs, 3, &p, sizeof(p));
    return 0;
}

int rad_llm_gdn_conv_silu(hipStream_t s, const float* qkv, const float* conv_w, float* conv_state, float* qkv_out, int conv_dim, int d_conv, int b);
int rad_llm_gdn_recur_norm_gate(hipStream_t s, const float* qkv_conv, const float* z, const float* alpha, const float* beta, const float* ssm_a, const float* ssm_dt, const float* ssm_norm, float* ssm_state, float* out, int n_k_heads, int n_v_heads, int head_dim, int b, float eps);

struct GdnConvMultiParamsHost { int conv_dim; int d_conv; int B; };
struct GdnRecurMultiParamsHost { int n_k_heads; int n_v_heads; int head_dim; int B; float eps; };
struct MtlGdnArAllHost {
    uint64_t ptrs[256];
    int conv_dim;
    int d_conv;
    int n_k_heads;
    int n_v_heads;
    int head_dim;
    int b_cnt;
    float eps;
    int pad;
};

int rad_llm_gdn_conv_silu_multi(hipStream_t s, const float* qkv, const float* conv_w, float* const* conv_ptrs, float* qkv_out, int conv_dim, int d_conv, int b) {
    if (b <= 1) {
        if (b == 1) rad_llm_gdn_conv_silu(s, qkv, conv_w, conv_ptrs[0], qkv_out, conv_dim, d_conv, 1);
        return 0;
    }
    if (b <= 256) {
        MtlGdnArAllHost p{};
        rad_mtl_fill_gpu_addrs((const void* const*)conv_ptrs, p.ptrs, b);
        p.conv_dim = conv_dim;
        p.d_conv = d_conv;
        p.b_cnt = b;
        const void* bufs[3] = {qkv, conv_w, qkv_out};
        rad_mtl_dispatch_res(
            s, "mtl_rad_llm_gdn_conv_silu_all",
            qm_cdiv(conv_dim, 256), (uint32_t)b, 1,
            256, 1, 1,
            bufs, 3, &p, sizeof(p),
            (const void* const*)conv_ptrs, b, 1
        );
        return 0;
    }
    for (int off = 0; off < b; off += 8) {
        int nb = (b - off > 8) ? 8 : (b - off);
        const void* bufs[11] = {
            qkv + (size_t)off * conv_dim, conv_w, qkv_out + (size_t)off * conv_dim,
            conv_ptrs[off + 0],
            conv_ptrs[off + (nb > 1 ? 1 : 0)],
            conv_ptrs[off + (nb > 2 ? 2 : 0)],
            conv_ptrs[off + (nb > 3 ? 3 : 0)],
            conv_ptrs[off + (nb > 4 ? 4 : 0)],
            conv_ptrs[off + (nb > 5 ? 5 : 0)],
            conv_ptrs[off + (nb > 6 ? 6 : 0)],
            conv_ptrs[off + (nb > 7 ? 7 : 0)],
        };
        GdnConvMultiParamsHost p{conv_dim, d_conv, nb};
        rad_mtl_dispatch(s, "mtl_rad_llm_gdn_conv_silu_multi8", qm_cdiv(conv_dim, 256), (uint32_t)nb, 1, 256, 1, 1, bufs, 11, &p, sizeof(p));
    }
    return 0;
}

static inline int qm_mtl_gdn_state_f16() {
    static int v = -1;
    if (v < 0) {
        const char* ev = getenv("RAD_GDN_STATE_F16");
        v = (ev && ev[0] == '0') ? 0 : 1;
    }
    return v;
}

int rad_llm_gdn_recur_norm_gate_multi(hipStream_t s, const float* qkv_conv, const float* z, const float* alpha, const float* beta, const float* ssm_a, const float* ssm_dt, const float* ssm_norm, float* const* ssm_ptrs, float* out, int n_k_heads, int n_v_heads, int head_dim, int b, float eps) {
    int nk = (n_k_heads < 0) ? -n_k_heads : n_k_heads;
    int conv_dim = nk * head_dim * 2 + n_v_heads * head_dim;
    int v_dim = n_v_heads * head_dim;
    if (b <= 1 || head_dim != 128) {
        for (int u = 0; u < b; ++u) {
            rad_llm_gdn_recur_norm_gate(s, qkv_conv + (size_t)u * conv_dim, z + (size_t)u * v_dim, alpha + (size_t)u * n_v_heads, beta + (size_t)u * n_v_heads, ssm_a, ssm_dt, ssm_norm, ssm_ptrs[u], out + (size_t)u * v_dim, n_k_heads, n_v_heads, head_dim, 1, eps);
        }
        return 0;
    }
    int hd_arg = qm_mtl_gdn_state_f16() ? -128 : 128;
    if (b <= 256) {
        MtlGdnArAllHost p{};
        rad_mtl_fill_gpu_addrs((const void* const*)ssm_ptrs, p.ptrs, b);
        p.n_k_heads = n_k_heads;
        p.n_v_heads = n_v_heads;
        p.head_dim = hd_arg;
        p.b_cnt = b;
        p.eps = eps;
        const void* bufs[8] = {qkv_conv, z, alpha, beta, ssm_a, ssm_dt, ssm_norm, out};
        rad_mtl_dispatch_res(
            s, "mtl_llm_gdn_recur_norm_gate_all_128",
            (uint32_t)n_v_heads, (uint32_t)b, 1,
            256, 1, 1,
            bufs, 8, &p, sizeof(p),
            (const void* const*)ssm_ptrs, b, 1
        );
        return 0;
    }
    for (int off = 0; off < b; off += 8) {
        int nb = (b - off > 8) ? 8 : (b - off);
        const void* bufs[16] = {
            qkv_conv + (size_t)off * conv_dim,
            z + (size_t)off * v_dim,
            alpha + (size_t)off * n_v_heads,
            beta + (size_t)off * n_v_heads,
            ssm_a,
            ssm_dt,
            ssm_norm,
            out + (size_t)off * v_dim,
            ssm_ptrs[off + 0],
            ssm_ptrs[off + (nb > 1 ? 1 : 0)],
            ssm_ptrs[off + (nb > 2 ? 2 : 0)],
            ssm_ptrs[off + (nb > 3 ? 3 : 0)],
            ssm_ptrs[off + (nb > 4 ? 4 : 0)],
            ssm_ptrs[off + (nb > 5 ? 5 : 0)],
            ssm_ptrs[off + (nb > 6 ? 6 : 0)],
            ssm_ptrs[off + (nb > 7 ? 7 : 0)],
        };
        GdnRecurMultiParamsHost p{n_k_heads, n_v_heads, hd_arg, nb, eps};
        rad_mtl_dispatch(s, "mtl_llm_gdn_recur_norm_gate_multi8_128", (uint32_t)n_v_heads, (uint32_t)nb, 1, 256, 1, 1, bufs, 16, &p, sizeof(p));
    }
    return 0;
}

int rad_llm_hc_inject(hipStream_t s, float* streams, const float* norm_buf, const float* delta, const float* inject_w, int n_embd, int hc_mult, int b) {
    const void* bufs[4] = {streams, norm_buf, delta, inject_w ? inject_w : norm_buf};
    HcBasicParamsHost p{n_embd, hc_mult, b, inject_w != nullptr ? 1 : 0, 0.0f};
    rad_mtl_dispatch(s, "mtl_llm_hc_inject", (uint32_t)b, 1, 1, 256, 1, 1, bufs, 4, &p, sizeof(p));
    return 0;
}

int rad_llm_shared_gate(hipStream_t s, const float* norm_buf, const float* gate_w, float* proj_out, int n_embd, int b) {
    const void* bufs[3] = {norm_buf, gate_w, proj_out};
    HcBasicParamsHost p{n_embd, 1, b, 1, 0.0f};
    rad_mtl_dispatch(s, "mtl_llm_shared_gate", (uint32_t)b, 1, 1, 256, 1, 1, bufs, 3, &p, sizeof(p));
    return 0;
}

int rad_llm_moe_route_topk(hipStream_t s, const float* logits, const float* bias, int* d_itop, float* d_wtop, int n_exp, int topk, int b, int use_sigmoid, int norm_topk, float scale) {
    const void* bufs[4] = {logits, bias ? bias : logits, d_itop, d_wtop};
    MoeRouteParamsHost p{n_exp, topk, b, use_sigmoid, norm_topk, scale, bias != nullptr ? 1 : 0};
    if (b >= 16 && n_exp <= 256 && topk <= 16 && use_sigmoid == 0 && bias == nullptr && norm_topk != 0) {
        rad_mtl_dispatch(s, "mtl_llm_moe_route_topk_sg8", qm_cdiv(b, 8), 1, 1, 256, 1, 1, bufs, 4, &p, sizeof(p));
    } else if (n_exp <= 512 && topk <= 16) {
        rad_mtl_dispatch(s, "mtl_llm_moe_route_topk_sg", (uint32_t)b, 1, 1, 32, 1, 1, bufs, 4, &p, sizeof(p));
    } else {
        rad_mtl_dispatch(s, "mtl_llm_moe_route_topk", (uint32_t)b, 1, 1, 256, 1, 1, bufs, 4, &p, sizeof(p));
    }
    return 0;
}

struct MoeRouteGroupParamsHost { int n_exp; int topk; int b_cnt; float scale; };

extern "C" int rad_llm_moe_route_and_group(
    hipStream_t s, const float* logits,
    int* d_itop, float* d_wtop,
    int* d_act_exps, int* d_exp_offsets, int* d_exp_pairs, int* d_n_act,
    int n_exp, int topk, int b, float scale
) {
    if (b < 1 || b > 128 || n_exp < 1 || n_exp > 256 || topk < 1 || topk > 8) return 1;
    const void* bufs[7] = {logits, d_itop, d_wtop, d_act_exps, d_exp_offsets, d_exp_pairs, d_n_act};
    MoeRouteGroupParamsHost p{n_exp, topk, b, scale};
    rad_mtl_dispatch(s, "mtl_llm_moe_route_and_group_256", 1, 1, 1, 256, 1, 1, bufs, 7, &p, sizeof(p));
    return 0;
}

struct NaxMoeGuParamsHost { int n_ff; int k_dim; int topk; int b_cnt; int act_kind; int x_is_f16; };
struct NaxMoeGuGrpParamsHost { int n_ff; int k_dim; int topk; int act_kind; int x_is_f16; };

int rad_llm_moe_gu_act_q4_0(hipStream_t s, const uint8_t* w_gate_exps, const uint8_t* w_up_exps, const void* xq, const int* d_itop, void* act_q8, int n_ff, int k_dim, int topk, int b, int act_kind) {
    if (rad_mtl_has_nax() && rad_mtl_is_tp_q4(w_gate_exps) && rad_mtl_is_tp_q4(w_up_exps) && (n_ff & 31) == 0 && (k_dim & 255) == 0) {
        void* xh = (b >= 2) ? rad_mtl_ensure_xf16_for_xq(s, xq, k_dim, b) : nullptr;
        const void* bufs[5] = {w_gate_exps, w_up_exps, xh ? xh : xq, d_itop, act_q8};
        NaxMoeGuParamsHost np{n_ff, k_dim, topk, b, act_kind, xh != nullptr ? 1 : 0};
        rad_mtl_dispatch(s, "mtl_nax_llm_moe_gu_act_q4_tp", qm_cdiv(n_ff, 32), (uint32_t)(b * topk), 1, 128, 1, 1, bufs, 5, &np, sizeof(np));
        return 0;
    }
    rad_mtl_ensure_q8_for_xq(s, xq, k_dim, b);
    const void* bufs[5] = {w_gate_exps, w_up_exps, xq, d_itop, act_q8};
    MoeGuParamsHost p{n_ff, k_dim, topk, b, act_kind};
    rad_mtl_dispatch(s, "mtl_llm_moe_gu_act_q4_0", qm_cdiv(n_ff, 32), (uint32_t)(b * topk), 1, 256, 1, 1, bufs, 5, &p, sizeof(p));
    return 0;
}

int rad_llm_moe_dn_q4_0(hipStream_t s, const uint8_t* w_down_exps, const void* act_q8, const int* d_itop, const float* d_wtop, float* out_f32, int n_embd, int n_ff, int topk, int b) {
    const void* bufs[5] = {w_down_exps, act_q8, d_itop, d_wtop, out_f32};
    MoeDnParamsHost p{n_embd, n_ff, topk, b};
    if (rad_mtl_has_nax() && rad_mtl_is_tp_q4(w_down_exps) && (n_embd & 31) == 0 && (n_ff & 255) == 0) {
        uint32_t tgs = (topk >= 8) ? 256u : 128u;
        rad_mtl_dispatch(s, "mtl_nax_llm_moe_dn_q4_tp", qm_cdiv(n_embd, 32), (uint32_t)b, 1, tgs, 1, 1, bufs, 5, &p, sizeof(p));
        return 0;
    }
    int rows_per_blk = ((n_ff >> 5) <= 16) ? 16 : 8;
    rad_mtl_dispatch(s, "mtl_llm_moe_dn_q4_0", qm_cdiv(n_embd, rows_per_blk), (uint32_t)b, 1, 256, 1, 1, bufs, 5, &p, sizeof(p));
    return 0;
}

extern "C" void rad_mtl_set_flux_i8(int v);

int rad_flux_adaln_mod_q8(hipStream_t s, const float* x, const float* mod_vec, float* y, void* q8_out, int dim, int seq_len, float eps, int mode, int write_q8) {
    static int env_i8 = -2;
    if (env_i8 == -2) {
        const char* e = getenv("RAD_FLUX_I8");
        env_i8 = (e == nullptr) ? -1 : ((strcmp(e, "0") == 0) ? 0 : 1);
    }
    int use_i8 = (env_i8 >= 0) ? env_i8 : ((rad_mtl_has_nax() && seq_len >= 256) ? 1 : 0);
    rad_mtl_set_flux_i8(use_i8);
    const void* bufs[4] = {x, mod_vec, y, q8_out ? q8_out : (void*)y};
    FluxAdalnQ8ParamsHost p{dim, seq_len, eps, mode, write_q8};
    rad_mtl_dispatch(s, "mtl_flux_adaln_mod_q8", (uint32_t)seq_len, 1, 1, 256, 1, 1, bufs, 4, &p, sizeof(p));
    if (write_q8 != 0 && q8_out != nullptr && rad_mtl_has_nax()) {
        rad_mtl_set_xf16_from_f32(s, y, q8_out, dim, seq_len);
    }
    return 0;
}

int rad_llm_mtp_pre_fc(hipStream_t s, const float* emb, const float* hid, const float* w_emb, const float* w_hid, float* out_concat, int n_embd, int b, float eps, float offset) {
    const void* bufs[5] = {emb, hid, w_emb, w_hid, out_concat};
    MtpPreFcParamsHost p{n_embd, b, eps, offset};
    rad_mtl_dispatch(s, "mtl_llm_mtp_pre_fc", 2, (uint32_t)b, 1, 256, 1, 1, bufs, 5, &p, sizeof(p));
    return 0;
}

int rad_llm_situ_mul(hipStream_t s, const float* gate, const float* up, float* out, int n, float beta) {
    const void* bufs[3] = {gate, up, out};
    SituMulParamsHost p{n, beta};
    rad_mtl_dispatch(s, "mtl_llm_situ_mul", qm_cdiv(n, 256), 1, 1, 256, 1, 1, bufs, 3, &p, sizeof(p));
    return 0;
}

static void* g_argmax_v = nullptr;
static size_t g_argmax_v_cap = 0;
static void* g_argmax_i = nullptr;
static size_t g_argmax_i_cap = 0;

static inline int qm_mask_reserved_enabled() {
    static int v = -1;
    if (v < 0) {
        const char* ev = getenv("RAD_QWEN4_RESERVED_MASK");
        v = (ev && ev[0] == '0') ? 0 : 1;
    }
    return v;
}

struct ArgmaxPartHost {
    int vocab;
    int eff_vocab;
    int b_cnt;
    int n_parts;
    int chunk;
};

int rad_llm_sample_topk_topp(hipStream_t s, const float* logits, int* d_out_tok, int vocab, int b, float temp, int top_k, float top_p, float min_p, uint64_t seed) {
    if (temp <= 1e-5f && vocab >= 32768 && b >= 1) {
        int eff_vocab = (vocab == 248320 && qm_mask_reserved_enabled()) ? 248077 : vocab;
        int n_parts = 31;
        int chunk = (eff_vocab + n_parts - 1) / n_parts;
        size_t need = (size_t)b * (size_t)n_parts * 4u;
        if (need > g_argmax_v_cap) {
            if (g_argmax_v) hipFree(g_argmax_v);
            if (g_argmax_i) hipFree(g_argmax_i);
            size_t alloc = need < 4096u ? 4096u : need;
            hipMalloc(&g_argmax_v, alloc);
            hipMalloc(&g_argmax_i, alloc);
            g_argmax_v_cap = alloc;
            g_argmax_i_cap = alloc;
        }
        if (g_argmax_v && g_argmax_i) {
            ArgmaxPartHost ap{vocab, eff_vocab, b, n_parts, chunk};
            const void* b1[3] = {logits, g_argmax_v, g_argmax_i};
            rad_mtl_dispatch(s, "mtl_llm_argmax_part", (uint32_t)n_parts, (uint32_t)b, 1, 256, 1, 1, b1, 3, &ap, sizeof(ap));
            const void* b2[3] = {g_argmax_v, g_argmax_i, d_out_tok};
            rad_mtl_dispatch(s, "mtl_llm_argmax_final", (uint32_t)b, 1, 1, 32, 1, 1, b2, 3, &ap, sizeof(ap));
            return 0;
        }
    }
    const void* bufs[2] = {logits, d_out_tok};
    SampleTopkParamsHost p{vocab, b, temp, top_k, top_p, min_p, seed};
    rad_mtl_dispatch(s, "mtl_llm_sample_topk_topp", (uint32_t)b, 1, 1, 256, 1, 1, bufs, 2, &p, sizeof(p));
    return 0;
}

int rad_llm_moe_group_experts(hipStream_t s, const int* d_itop, int* d_act_exps, int* d_exp_offsets, int* d_exp_pairs, int* d_n_act, int n_exp, int total_pairs) {
    const void* bufs[5] = {d_itop, d_act_exps, d_exp_offsets, d_exp_pairs, d_n_act};
    MoeGroupParamsHost p{n_exp, total_pairs};
    if (n_exp <= 256 && total_pairs >= 2048) {
        rad_mtl_dispatch(s, "mtl_llm_moe_group_experts_1024", 1, 1, 1, 1024, 1, 1, bufs, 5, &p, sizeof(p));
    } else {
        rad_mtl_dispatch(s, "mtl_llm_moe_group_experts", 1, 1, 1, 256, 1, 1, bufs, 5, &p, sizeof(p));
    }
    return 0;
}

struct Q4hcW8Entry {
    void* wi8;
    void* sw;
    size_t bytes;
};

struct Q4hcGemmDeqHost { int n; int k; int B; float scale; };
struct Q4hcMoeGatherI8Host { int total_pairs; int k_dim; int topk; int pad; };
struct Q4hcMoeTileBuildHost { int bm; int n_blocks; };
struct Q4hcMoeGuW8Host { int n_ff; int k_dim; int total_pairs; int act_kind; };
struct Q4hcMoeDnW8Host { int n_embd; int n_ff; int total_pairs; int pad; };

static std::unordered_map<const uint8_t*, Q4hcW8Entry> g_q4hc_w8_cache;
static size_t g_q4hc_w8_bytes = 0;
static int g_q4hc_w8_en = -1;
static void* g_q4hc_w8_tmp_wi8[2] = {nullptr, nullptr};
static size_t g_q4hc_w8_tmp_wi8_cap[2] = {0, 0};
static void* g_q4hc_w8_tmp_sw[2] = {nullptr, nullptr};
static size_t g_q4hc_w8_tmp_sw_cap[2] = {0, 0};
static void* g_q4hc_w8_xtok = nullptr;
static size_t g_q4hc_w8_xtok_cap = 0;
static void* g_q4hc_w8_sxtok = nullptr;
static size_t g_q4hc_w8_sxtok_cap = 0;
static void* g_q4hc_w8_xi8 = nullptr;
static size_t g_q4hc_w8_xi8_cap = 0;
static void* g_q4hc_w8_sx = nullptr;
static size_t g_q4hc_w8_sx_cap = 0;
static void* g_q4hc_w8_act_f16 = nullptr;
static size_t g_q4hc_w8_act_f16_cap = 0;
static void* g_q4hc_w8_ai8 = nullptr;
static size_t g_q4hc_w8_ai8_cap = 0;
static void* g_q4hc_w8_sa = nullptr;
static size_t g_q4hc_w8_sa_cap = 0;
static void* g_q4hc_w8_tiles = nullptr;
static size_t g_q4hc_w8_tiles_cap = 0;
static void* g_q4hc_w8_ind = nullptr;
static size_t g_q4hc_w8_ind_cap = 0;
static const void* g_q4hc_w8_act_tag = nullptr;
static int g_q4hc_w8_act_pairs = 0;
static int g_q4hc_w8_act_nff = 0;

static void* q4hc_grow_buf(void*& ptr, size_t& cap, size_t need) {
    if (need <= cap && ptr) return ptr;
    if (ptr) hipFree(ptr);
    ptr = nullptr;
    cap = 0;
    size_t alloc = (need < 65536u) ? 65536u : need;
    if (hipMalloc(&ptr, alloc) != 0 || !ptr) {
        ptr = nullptr;
        cap = 0;
        return nullptr;
    }
    cap = alloc;
    return ptr;
}

static int q4hc_moe_w8_enabled() {
    if (g_q4hc_w8_en < 0) {
        const char* e = getenv("RAD_MOE_PREFILL_I8");
        if (e) {
            g_q4hc_w8_en = (strcmp(e, "0") == 0) ? 0 : 1;
        } else {
            size_t free_b = 0, tot_b = 0;
            hipMemGetInfo(&free_b, &tot_b);
            g_q4hc_w8_en = (rad_mtl_has_nax() && tot_b >= (60ULL << 30)) ? 1 : 0;
        }
    }
    return g_q4hc_w8_en;
}

static size_t q4hc_os_avail_ram() {
    vm_size_t ps = 0;
    host_page_size(mach_host_self(), &ps);
    vm_statistics64_data_t vm{};
    mach_msg_type_number_t cnt = HOST_VM_INFO64_COUNT;
    if (host_statistics64(mach_host_self(), HOST_VM_INFO64, reinterpret_cast<host_info64_t>(&vm), &cnt) == KERN_SUCCESS) {
        size_t avail = ((size_t)vm.free_count + (size_t)vm.inactive_count + (size_t)vm.speculative_count + (size_t)vm.purgeable_count) * (size_t)ps;
        return avail;
    }
    return 0;
}

static int q4hc_moe_w8_min_b() {
    static int mb = -1;
    if (mb < 0) {
        const char* e = getenv("RAD_MOE_PREFILL_I8_B");
        if (e && atoi(e) > 0) {
            mb = atoi(e);
        } else {
            mb = 999999;
        }
    }
    return mb;
}

static std::unordered_map<const void*, Q4hcW8Entry> g_hc_w8_cache;
static size_t g_hc_w8_bytes = 0;
static void* g_hc_xi8 = nullptr;
static size_t g_hc_xi8_cap = 0;
static void* g_hc_sx = nullptr;
static size_t g_hc_sx_cap = 0;
static void* g_hc_low_xi8 = nullptr;
static size_t g_hc_low_xi8_cap = 0;
static void* g_hc_low_sx = nullptr;
static size_t g_hc_low_sx_cap = 0;
static void* g_f16_pair_xh = nullptr;
static size_t g_f16_pair_xh_cap = 0;
static bool g_hc_up_used_h = false;
static void* g_hc_streams_h = nullptr;
static size_t g_hc_streams_h_cap = 0;
static const float* g_hc_streams_f16_ptr = nullptr;

static bool q4hc_get_hc_w8(hipStream_t s, const uint8_t* w, int n_rows, int k, void*& out_wi8, void*& out_sw) {
    auto it = g_hc_w8_cache.find(w);
    if (it != g_hc_w8_cache.end()) {
        out_wi8 = it->second.wi8;
        out_sw = it->second.sw;
        return true;
    }
    size_t n_pad = (size_t)((n_rows + 127) & ~127);
    size_t w_bytes = n_pad * (size_t)k;
    size_t s_bytes = n_pad * 4u;
    size_t need = w_bytes + s_bytes;
    if (g_hc_w8_bytes + need > (2ULL << 30)) return false;
    void* wi8 = nullptr;
    void* sw = nullptr;
    if (hipMalloc(&wi8, w_bytes) != 0 || !wi8) return false;
    if (hipMalloc(&sw, s_bytes) != 0 || !sw) { hipFree(wi8); return false; }
    const void* dbufs[3] = {w, wi8, sw};
    Q4hcGemmDeqHost gp{n_rows, k, 0, 1.0f};
    rad_mtl_dispatch_cache(s, "mtl_nax_q4_0_tp_dequant_i8", qm_cdiv(n_rows, 32), 1, 1, 128, 1, 1, dbufs, 3, &gp, sizeof(gp));
    g_hc_w8_cache[w] = Q4hcW8Entry{wi8, sw, need};
    g_hc_w8_bytes += need;
    out_wi8 = wi8;
    out_sw = sw;
    return true;
}

static int q4hc_moe_sorted_q4_enabled() {
    static int v = -1;
    if (v < 0) {
        const char* e = getenv("RAD_MOE_SORTED_Q4");
        v = (e && e[0] == '0') ? 0 : 1;
    }
    return v;
}

static int q4hc_moe_ahead_enabled() {
    static int v = -1;
    if (v < 0) {
        const char* e = getenv("RAD_MOE_AHEAD");
        v = (e && e[0] == '0') ? 0 : 1;
    }
    return v;
}

static int q4hc_moe_ahead_i8_enabled() {
    static int v = -1;
    if (v < 0) {
        const char* e = getenv("RAD_MOE_AHEAD_I8");
        v = (e && e[0] == '1') ? 1 : 0;
    }
    return v;
}

static int q4hc_moe_ahead_bm(int b_tok) {
    static int ov = -1;
    if (ov < 0) {
        const char* e = getenv("RAD_MOE_AHEAD_BM");
        ov = (e && atoi(e) > 0) ? atoi(e) : 0;
    }
    if (ov == 32 || ov == 64) return ov;
    return (b_tok >= 1024) ? 64 : 32;
}

static int q4hc_moe_ahead_dn_bn() {
    static int v = -1;
    if (v < 0) {
        const char* e = getenv("RAD_MOE_AHEAD_DN_BN");
        v = (e && atoi(e) == 128) ? 128 : 64;
    }
    return v;
}

struct Q4hcMoeAheadGuHost { int n_ff; int k_dim; int topk; int act_kind; int total_pairs; int pad0; int pad1; int pad2; };
struct Q4hcMoeAheadDnHost { int n_embd; int n_ff; int total_pairs; int pad0; };
static int g_q4hc_f16_act_bm = 32;
static int g_q4hc_f16_act_max_tiles = 0;

static bool q4hc_get_moe_w8(hipStream_t s, const uint8_t* w, int total_rows, int k, int scratch_slot, void*& out_wi8, void*& out_sw) {
    auto it = g_q4hc_w8_cache.find(w);
    if (it != g_q4hc_w8_cache.end()) {
        out_wi8 = it->second.wi8;
        out_sw = it->second.sw;
        return true;
    }
    size_t w_bytes = (size_t)total_rows * (size_t)k;
    size_t s_bytes = (size_t)total_rows * 4u;
    size_t need = w_bytes + s_bytes;
    size_t free_b = 0, tot_b = 0;
    hipMemGetInfo(&free_b, &tot_b);
    size_t os_avail = q4hc_os_avail_ram();
    if (os_avail > 0 && os_avail < free_b) free_b = os_avail;
    static int env_force_w8 = -1;
    if (env_force_w8 < 0) {
        const char* e = getenv("RAD_MOE_PREFILL_I8");
        env_force_w8 = (e && e[0] == '1') ? 1 : 0;
    }
    size_t cap = (tot_b > (24ULL << 30)) ? (tot_b - (24ULL << 30)) : (36ULL << 30);
    size_t max_cap = (tot_b >= (96ULL << 30)) ? (56ULL << 30) : (48ULL << 30);
    if (cap > max_cap) cap = max_cap;
    size_t min_free = env_force_w8 ? (16ULL << 30) : ((tot_b >= (96ULL << 30) && g_q4hc_w8_bytes == 0) ? (44ULL << 30) : (18ULL << 30));
    if (g_q4hc_w8_bytes + need <= cap && free_b > need + min_free) {
        void* wi8 = nullptr;
        void* sw = nullptr;
        if (hipMalloc(&wi8, w_bytes) == 0 && wi8) {
            if (hipMalloc(&sw, s_bytes) == 0 && sw) {
                const void* dbufs[3] = {w, wi8, sw};
                Q4hcGemmDeqHost gp{total_rows, k, 0, 1.0f};
                rad_mtl_dispatch_cache(s, "mtl_nax_q4_0_tp_dequant_i8", qm_cdiv(total_rows, 32), 1, 1, 128, 1, 1, dbufs, 3, &gp, sizeof(gp));
                g_q4hc_w8_cache[w] = Q4hcW8Entry{wi8, sw, need};
                g_q4hc_w8_bytes += need;
                out_wi8 = wi8;
                out_sw = sw;
                return true;
            }
            hipFree(wi8);
        }
    }
    (void)scratch_slot;
    return false;
}

static void* g_q4hc_moe_x_sorted = nullptr;
static size_t g_q4hc_moe_x_sorted_cap = 0;
static void* g_q4hc_moe_act_f16 = nullptr;
static size_t g_q4hc_moe_act_f16_cap = 0;
static const void* g_q4hc_f16_act_tag = nullptr;
static int g_q4hc_f16_act_pairs = 0;
static int g_q4hc_f16_act_mode = 0;

struct MoeGatherXHost { int total_pairs; int k_dim; int topk; int x_is_f16; };

int rad_llm_moe_gu_act_grouped_q4_0(hipStream_t s, const uint8_t* w_gate_exps, const uint8_t* w_up_exps, const void* xq, const int* d_act_exps, const int* d_exp_offsets, const int* d_exp_pairs, const int* d_n_act, void* act_q8, int n_ff, int k_dim, int topk, int n_exp, int total_pairs, int act_kind) {
    int gy = (n_exp < total_pairs) ? n_exp : total_pairs;
    g_q4hc_w8_act_tag = nullptr;
    g_q4hc_f16_act_tag = nullptr;
    if (rad_mtl_has_nax() && rad_mtl_is_tp_q4(w_gate_exps) && rad_mtl_is_tp_q4(w_up_exps) && (n_ff & 31) == 0 && (k_dim & 255) == 0) {
        int b_tok = (topk > 0) ? (total_pairs / topk) : total_pairs;
        void* pre_xtok = nullptr;
        void* pre_sxtok = nullptr;
        bool has_pre_i8 = rad_mtl_get_xf16_i8_slot(xq, &pre_xtok, &pre_sxtok) != 0;
        void* xh = has_pre_i8 ? nullptr : rad_mtl_ensure_xf16_for_xq(s, xq, k_dim, b_tok);
        if (q4hc_moe_w8_enabled() && b_tok >= q4hc_moe_w8_min_b() && (n_ff & 63) == 0 && (k_dim & 127) == 0 && (has_pre_i8 || xh != nullptr)) {
            void* wgi8 = nullptr; void* swg = nullptr;
            void* wui8 = nullptr; void* swu = nullptr;
            if (q4hc_get_moe_w8(s, w_gate_exps, n_exp * n_ff, k_dim, 0, wgi8, swg) &&
                q4hc_get_moe_w8(s, w_up_exps, n_exp * n_ff, k_dim, 1, wui8, swu)) {
                size_t n_pad = (size_t)((total_pairs + 255) & ~127);
                void* xi8 = q4hc_grow_buf(g_q4hc_w8_xi8, g_q4hc_w8_xi8_cap, n_pad * (size_t)k_dim);
                void* sx = q4hc_grow_buf(g_q4hc_w8_sx, g_q4hc_w8_sx_cap, n_pad * 4u);
                void* act_f16 = q4hc_grow_buf(g_q4hc_w8_act_f16, g_q4hc_w8_act_f16_cap, n_pad * (size_t)n_ff * 2u);
                void* tiles = q4hc_grow_buf(g_q4hc_w8_tiles, g_q4hc_w8_tiles_cap, (size_t)(total_pairs / 16 + n_exp + 16) * 16u);
                void* ind = q4hc_grow_buf(g_q4hc_w8_ind, g_q4hc_w8_ind_cap, 64u);
                if (xi8 && sx && act_f16 && tiles && ind) {
                    void* xtok = pre_xtok;
                    void* sxtok = pre_sxtok;
                    if (!has_pre_i8) {
                        if (!rad_mtl_ensure_xf16_i8_slot(s, xq, k_dim, b_tok, &xtok, &sxtok)) {
                            xtok = q4hc_grow_buf(g_q4hc_w8_xtok, g_q4hc_w8_xtok_cap, (size_t)b_tok * (size_t)k_dim);
                            sxtok = q4hc_grow_buf(g_q4hc_w8_sxtok, g_q4hc_w8_sxtok_cap, (size_t)b_tok * 4u);
                            Q4hcGemmDeqHost qp{0, k_dim, b_tok, 1.0f};
                            const void* qbufs[3] = {xh, xtok, sxtok};
                            rad_mtl_dispatch(s, "mtl_nax_f16_to_i8_row", (uint32_t)b_tok, 1, 1, 256, 1, 1, qbufs, 3, &qp, sizeof(qp));
                        }
                    }
                    Q4hcMoeGatherI8Host gip{total_pairs, k_dim, topk, 0};
                    const void* gbufs[5] = {xtok, sxtok, d_exp_pairs, xi8, sx};
                    rad_mtl_dispatch(s, "mtl_nax_q4hc_moe_gather_i8", (uint32_t)total_pairs, 1, 1, 128, 1, 1, gbufs, 5, &gip, sizeof(gip));
                    int bm = (b_tok >= 2048) ? 64 : ((b_tok >= 512) ? 32 : 16);
                    bool use_bn256 = (bm == 64 && (n_ff & 255) == 0);
                    bool use_bn128 = ((n_ff & 127) == 0);
                    int n_tiles_col = use_bn256 ? (n_ff >> 8) : (use_bn128 ? (n_ff >> 7) : (n_ff >> 6));
                    int dn_n_tiles_col = (bm == 64 && (k_dim & 255) == 0) ? (k_dim >> 8) : (k_dim >> 7);
                    Q4hcMoeTileBuildHost tbp{bm, (n_exp <= 256) ? (n_tiles_col | (dn_n_tiles_col << 16)) : n_tiles_col};
                    const void* tbufs[5] = {d_n_act, d_act_exps, d_exp_offsets, tiles, ind};
                    if (n_exp <= 256) {
                        rad_mtl_dispatch(s, "mtl_nax_q4hc_moe_build_tiles_par", 1, 1, 1, 256, 1, 1, tbufs, 5, &tbp, sizeof(tbp));
                    } else {
                        rad_mtl_dispatch(s, "mtl_nax_q4hc_moe_build_tiles", 1, 1, 1, 1, 1, 1, tbufs, 5, &tbp, sizeof(tbp));
                    }
                    Q4hcMoeGuW8Host gup{n_ff, k_dim, total_pairs, act_kind};
                    const void* fbufs[8] = {wgi8, swg, wui8, swu, xi8, sx, tiles, act_f16};
                    if (use_bn256) {
                        rad_mtl_dispatch_indirect(s, "mtl_nax_q4hc_moe_gu_w8a8_64x256", ind, 0, 256, 1, 1, fbufs, 8, &gup, sizeof(gup));
                    } else if (use_bn128 && bm == 64) {
                        rad_mtl_dispatch_indirect(s, "mtl_nax_q4hc_moe_gu_w8a8_64x128", ind, 0, 256, 1, 1, fbufs, 8, &gup, sizeof(gup));
                    } else if (use_bn128 && bm == 32) {
                        rad_mtl_dispatch_indirect(s, "mtl_nax_q4hc_moe_gu_w8a8_32x128", ind, 0, 128, 1, 1, fbufs, 8, &gup, sizeof(gup));
                    } else if (use_bn128) {
                        rad_mtl_dispatch_indirect(s, "mtl_nax_q4hc_moe_gu_w8a8_16x128", ind, 0, 128, 1, 1, fbufs, 8, &gup, sizeof(gup));
                    } else if (bm == 64) {
                        rad_mtl_dispatch_indirect(s, "mtl_nax_q4hc_moe_gu_w8a8_64x64", ind, 0, 128, 1, 1, fbufs, 8, &gup, sizeof(gup));
                    } else if (bm == 32) {
                        rad_mtl_dispatch_indirect(s, "mtl_nax_q4hc_moe_gu_w8a8_32x64", ind, 0, 64, 1, 1, fbufs, 8, &gup, sizeof(gup));
                    } else {
                        rad_mtl_dispatch_indirect(s, "mtl_nax_q4hc_moe_gu_w8a8_16x64", ind, 0, 32, 1, 1, fbufs, 8, &gup, sizeof(gup));
                    }
                    g_q4hc_w8_act_tag = act_q8;
                    g_q4hc_w8_act_pairs = total_pairs;
                    g_q4hc_w8_act_nff = n_ff;
                    return 0;
                }
            }
        }
        if (!xh) xh = rad_mtl_ensure_xf16_for_xq(s, xq, k_dim, b_tok);
        NaxMoeGuGrpParamsHost np{n_ff, k_dim, topk, act_kind, xh != nullptr ? 1 : 0};
        if (b_tok >= 17 && (n_ff & 63) == 0) {
            void* af16 = q4hc_grow_buf(g_q4hc_moe_act_f16, g_q4hc_moe_act_f16_cap, ((size_t)total_pairs + 64u) * (size_t)n_ff * 2u);
            if (q4hc_moe_ahead_enabled() && af16 && (has_pre_i8 || xh != nullptr)) {
                int bm = q4hc_moe_ahead_bm(b_tok);
                int a_lim = (total_pairs < n_exp) ? total_pairs : n_exp;
                int max_tiles = a_lim + (total_pairs - a_lim) / bm;
                if (max_tiles < 1) max_tiles = 1;
                void* tiles = q4hc_grow_buf(g_q4hc_w8_tiles, g_q4hc_w8_tiles_cap, (size_t)(max_tiles + 16) * 16u);
                void* ind = q4hc_grow_buf(g_q4hc_w8_ind, g_q4hc_w8_ind_cap, 64u);
                if (tiles && ind) {
                    Q4hcMoeTileBuildHost tbp{bm, n_ff >> 6};
                    const void* tbufs[5] = {d_n_act, d_act_exps, d_exp_offsets, tiles, ind};
                    if (n_exp <= 256) {
                        rad_mtl_dispatch(s, "mtl_nax_q4hc_moe_build_tiles_par", 1, 1, 1, 256, 1, 1, tbufs, 5, &tbp, sizeof(tbp));
                    } else {
                        rad_mtl_dispatch(s, "mtl_nax_q4hc_moe_build_tiles", 1, 1, 1, 1, 1, 1, tbufs, 5, &tbp, sizeof(tbp));
                    }
                    if (q4hc_moe_ahead_i8_enabled() && b_tok >= 64) {
                        void* xtok = pre_xtok;
                        void* sxtok = pre_sxtok;
                        if (!has_pre_i8) {
                            if (!rad_mtl_ensure_xf16_i8_slot(s, xq, k_dim, b_tok, &xtok, &sxtok)) {
                                xtok = q4hc_grow_buf(g_q4hc_w8_xtok, g_q4hc_w8_xtok_cap, (size_t)b_tok * (size_t)k_dim);
                                sxtok = q4hc_grow_buf(g_q4hc_w8_sxtok, g_q4hc_w8_sxtok_cap, (size_t)b_tok * 4u);
                                Q4hcGemmDeqHost qp{0, k_dim, b_tok, 1.0f};
                                const void* qbufs[3] = {xh, xtok, sxtok};
                                rad_mtl_dispatch(s, "mtl_nax_f16_to_i8_row", (uint32_t)b_tok, 1, 1, 256, 1, 1, qbufs, 3, &qp, sizeof(qp));
                            }
                        }
                        if (xtok && sxtok) {
                            Q4hcMoeAheadGuHost ap{n_ff, k_dim, topk, act_kind, total_pairs, 0, 0, 0};
                            const void* fbufs[8] = {w_gate_exps, w_up_exps, xtok, sxtok, d_exp_pairs, tiles, ind, af16};
                            rad_mtl_dispatch(s, "mtl_nax_llm_moe_gu_act_ahead_q4_i8", qm_cdiv(n_ff, 64), (uint32_t)max_tiles, 1, 128, 1, 1, fbufs, 8, &ap, sizeof(ap));
                            g_q4hc_f16_act_tag = act_q8;
                            g_q4hc_f16_act_pairs = total_pairs;
                            g_q4hc_f16_act_mode = 4;
                            g_q4hc_f16_act_bm = bm;
                            g_q4hc_f16_act_max_tiles = max_tiles;
                            return 0;
                        }
                    }
                    if (!xh) xh = rad_mtl_ensure_xf16_for_xq(s, xq, k_dim, b_tok);
                    if (xh != nullptr) {
                        Q4hcMoeAheadGuHost ap{n_ff, k_dim, topk, act_kind, total_pairs, 0, 0, 0};
                        const void* fbufs[7] = {w_gate_exps, w_up_exps, xh, d_exp_pairs, tiles, ind, af16};
                        rad_mtl_dispatch(s, "mtl_nax_llm_moe_gu_act_ahead_q4_tp", qm_cdiv(n_ff, 64), (uint32_t)max_tiles, 1, 128, 1, 1, fbufs, 7, &ap, sizeof(ap));
                        g_q4hc_f16_act_tag = act_q8;
                        g_q4hc_f16_act_pairs = total_pairs;
                        g_q4hc_f16_act_mode = 3;
                        g_q4hc_f16_act_bm = bm;
                        g_q4hc_f16_act_max_tiles = max_tiles;
                        return 0;
                    }
                }
            }
            if (q4hc_moe_sorted_q4_enabled() && af16) {
                size_t pad_p = (size_t)total_pairs + 64u;
                void* xs = q4hc_grow_buf(g_q4hc_moe_x_sorted, g_q4hc_moe_x_sorted_cap, pad_p * (size_t)k_dim * 2u);
                if (xs) {
                    MoeGatherXHost gp{total_pairs, k_dim, topk, xh != nullptr ? 1 : 0};
                    const void* gbufs[3] = {xh ? xh : xq, d_exp_pairs, xs};
                    rad_mtl_dispatch(s, "mtl_moe_gather_x_f16", (uint32_t)total_pairs, 1, 1, 128, 1, 1, gbufs, 3, &gp, sizeof(gp));
                    NaxMoeGuGrpParamsHost sp{n_ff, k_dim, topk, act_kind, total_pairs};
                    const void* fbufs[7] = {w_gate_exps, w_up_exps, xs, d_act_exps, d_exp_offsets, d_n_act, af16};
                    rad_mtl_dispatch(s, "mtl_nax_llm_moe_gu_act_sorted_n64_q4_tp", qm_cdiv(n_ff, 64), (uint32_t)gy, 1, 128, 1, 1, fbufs, 7, &sp, sizeof(sp));
                    g_q4hc_f16_act_tag = act_q8;
                    g_q4hc_f16_act_pairs = total_pairs;
                    g_q4hc_f16_act_mode = 2;
                    return 0;
                }
            }
            if (af16) {
                const void* fbufs[8] = {w_gate_exps, w_up_exps, xh ? xh : xq, d_act_exps, d_exp_offsets, d_exp_pairs, d_n_act, af16};
                if ((n_ff & 127) == 0 && (k_dim & 255) == 0) {
                    rad_mtl_dispatch(s, "mtl_nax_llm_moe_gu_act_prefill_n128_f16_q4_tp", qm_cdiv(n_ff, 128), (uint32_t)gy, 1, 256, 1, 1, fbufs, 8, &np, sizeof(np));
                } else {
                    rad_mtl_dispatch(s, "mtl_nax_llm_moe_gu_act_prefill_n64_f16_q4_tp", qm_cdiv(n_ff, 64), (uint32_t)gy, 1, 128, 1, 1, fbufs, 8, &np, sizeof(np));
                }
                g_q4hc_f16_act_tag = act_q8;
                g_q4hc_f16_act_pairs = total_pairs;
                g_q4hc_f16_act_mode = 1;
                return 0;
            }
            const void* bufs[8] = {w_gate_exps, w_up_exps, xh ? xh : xq, d_act_exps, d_exp_offsets, d_exp_pairs, d_n_act, act_q8};
            rad_mtl_dispatch(s, "mtl_nax_llm_moe_gu_act_prefill_n64_q4_tp", qm_cdiv(n_ff, 64), (uint32_t)gy, 1, 128, 1, 1, bufs, 8, &np, sizeof(np));
            return 0;
        }
        const void* bufs[8] = {w_gate_exps, w_up_exps, xh ? xh : xq, d_act_exps, d_exp_offsets, d_exp_pairs, d_n_act, act_q8};
        const char* kname = (b_tok <= 16) ? "mtl_nax_llm_moe_gu_act_grp4_q4_tp" : "mtl_nax_llm_moe_gu_act_grouped_q4_tp";
        rad_mtl_dispatch(s, kname, qm_cdiv(n_ff, 32), (uint32_t)gy, 1, 128, 1, 1, bufs, 8, &np, sizeof(np));
        return 0;
    }
    int b_tok = (topk > 0) ? (total_pairs / topk) : total_pairs;
    rad_mtl_ensure_q8_for_xq(s, xq, k_dim, b_tok);
    const void* bufs[8] = {w_gate_exps, w_up_exps, xq, d_act_exps, d_exp_offsets, d_exp_pairs, d_n_act, act_q8};
    MoeGuGroupedParamsHost p{n_ff, k_dim, topk, act_kind};
    if (b_tok >= 3 && (n_ff & 31) == 0 && (k_dim & 31) == 0) {
        rad_mtl_dispatch(s, "mtl_llm_moe_gu_act_grouped_sg_q4_0", qm_cdiv(n_ff, 32), (uint32_t)gy, 1, 128, 1, 1, bufs, 8, &p, sizeof(p));
    } else {
        rad_mtl_dispatch(s, "mtl_llm_moe_gu_act_grouped_q4_0", qm_cdiv(n_ff, 32), (uint32_t)gy, 1, 256, 1, 1, bufs, 8, &p, sizeof(p));
    }
    return 0;
}

static void* g_q4hc_moe_slots = nullptr;
static size_t g_q4hc_moe_slots_cap = 0;
static float* g_q4hc_pending_slots_dst = nullptr;
static int g_q4hc_pending_slots_embd = 0;
static int g_q4hc_pending_slots_topk = 0;
static int g_q4hc_pending_slots_b = 0;
static const float* g_q4hc_defer_reduce_dst = nullptr;

extern "C" void rad_llm_moe_defer_reduce(const float* out_f32, int enable) {
    g_q4hc_defer_reduce_dst = (enable != 0) ? out_f32 : nullptr;
}

struct MoeSlotRedHost { int n_embd; int n_used; int B; int add_mode; };

extern "C" void rad_mtl_flush_pending_moe_slots(hipStream_t s, const float* maybe_dst) {
    if (!g_q4hc_pending_slots_dst) return;
    if (maybe_dst != nullptr && maybe_dst != g_q4hc_pending_slots_dst) return;
    float* dst = g_q4hc_pending_slots_dst;
    int ne = g_q4hc_pending_slots_embd;
    int tk = g_q4hc_pending_slots_topk;
    int bt = g_q4hc_pending_slots_b;
    g_q4hc_pending_slots_dst = nullptr;
    const void* rbufs[2] = {g_q4hc_moe_slots, dst};
    MoeSlotRedHost rp{ne, tk, bt, 0};
    if ((ne & 7) == 0) {
        rad_mtl_dispatch(s, "mtl_moe_slot_reduce_f16_v8", qm_cdiv(ne >> 3, 128), (uint32_t)bt, 1, 128, 1, 1, rbufs, 2, &rp, sizeof(rp));
    } else {
        rad_mtl_dispatch(s, "mtl_moe_slot_reduce_f16", qm_cdiv(ne >> 2, 128), (uint32_t)bt, 1, 128, 1, 1, rbufs, 2, &rp, sizeof(rp));
    }
}

int rad_llm_moe_dn_grouped_q4_0(hipStream_t s, const uint8_t* w_down_exps, const void* act_q8, const float* d_wtop, const int* d_act_exps, const int* d_exp_offsets, const int* d_exp_pairs, const int* d_n_act, float* out_f32, int n_embd, int n_ff, int topk, int n_exp, int total_pairs) {
    g_q4hc_pending_slots_dst = nullptr;
    MoeDnGroupedParamsHost p{n_embd, n_ff, topk};
    int gy = (n_exp < total_pairs) ? n_exp : total_pairs;
    int b_tok = (topk > 0) ? (total_pairs / topk) : total_pairs;
    size_t need = (size_t)total_pairs * (size_t)n_embd * 2u;
    if (need > g_q4hc_moe_slots_cap) {
        if (g_q4hc_moe_slots) hipFree(g_q4hc_moe_slots);
        size_t alloc = need < (1024ULL * 1024ULL) ? (1024ULL * 1024ULL) : need;
        hipMalloc(&g_q4hc_moe_slots, alloc);
        g_q4hc_moe_slots_cap = alloc;
    }
    const void* bufs[8] = {w_down_exps, act_q8, d_wtop, d_act_exps, d_exp_offsets, d_exp_pairs, d_n_act, g_q4hc_moe_slots};
    if (g_q4hc_w8_act_tag == act_q8 && g_q4hc_w8_act_pairs == total_pairs && g_q4hc_w8_act_nff == n_ff &&
        rad_mtl_has_nax() && rad_mtl_is_tp_q4(w_down_exps) && (n_ff & 127) == 0 && (n_embd & 127) == 0) {
        g_q4hc_w8_act_tag = nullptr;
        void* wdi8 = nullptr; void* swd = nullptr;
        if (q4hc_get_moe_w8(s, w_down_exps, n_exp * n_embd, n_ff, 0, wdi8, swd)) {
            size_t n_pad = (size_t)((total_pairs + 255) & ~127);
            int bm = (b_tok >= 2048) ? 64 : ((b_tok >= 768) ? 32 : 16);
            void* ai8 = q4hc_grow_buf(g_q4hc_w8_ai8, g_q4hc_w8_ai8_cap, n_pad * (size_t)n_ff);
            void* sa = q4hc_grow_buf(g_q4hc_w8_sa, g_q4hc_w8_sa_cap, n_pad * 4u);
            void* tiles = q4hc_grow_buf(g_q4hc_w8_tiles, g_q4hc_w8_tiles_cap, (size_t)(total_pairs / bm + n_exp + 16) * 16u);
            void* ind = q4hc_grow_buf(g_q4hc_w8_ind, g_q4hc_w8_ind_cap, 64u);
            if (ai8 && sa && tiles && ind) {
                Q4hcGemmDeqHost qp{0, n_ff, total_pairs, 1.0f};
                const void* qbufs[3] = {g_q4hc_w8_act_f16, ai8, sa};
                rad_mtl_dispatch(s, "mtl_nax_f16_to_i8_row", (uint32_t)total_pairs, 1, 1, 256, 1, 1, qbufs, 3, &qp, sizeof(qp));
                bool dn_bn256 = (bm == 64 && (n_embd & 255) == 0);
                size_t dn_ind_off = 0u;
                if (n_exp <= 256) {
                    dn_ind_off = 16u;
                } else {
                    Q4hcMoeTileBuildHost tbp{bm, dn_bn256 ? (n_embd >> 8) : (n_embd >> 7)};
                    const void* tbufs[5] = {d_n_act, d_act_exps, d_exp_offsets, tiles, ind};
                    rad_mtl_dispatch(s, "mtl_nax_q4hc_moe_build_tiles", 1, 1, 1, 1, 1, 1, tbufs, 5, &tbp, sizeof(tbp));
                }
                Q4hcMoeDnW8Host dnp{n_embd, n_ff, total_pairs, 0};
                const void* fbufs[8] = {wdi8, swd, ai8, sa, d_wtop, d_exp_pairs, tiles, g_q4hc_moe_slots};
                if (dn_bn256) {
                    rad_mtl_dispatch_indirect(s, "mtl_nax_q4hc_moe_dn_w8a8_64x256", ind, dn_ind_off, 256, 1, 1, fbufs, 8, &dnp, sizeof(dnp));
                } else if (bm == 64) {
                    rad_mtl_dispatch_indirect(s, "mtl_nax_q4hc_moe_dn_w8a8_64x128", ind, dn_ind_off, 128, 1, 1, fbufs, 8, &dnp, sizeof(dnp));
                } else if (bm == 32) {
                    rad_mtl_dispatch_indirect(s, "mtl_nax_q4hc_moe_dn_w8a8_32x128_4sg", ind, dn_ind_off, 128, 1, 1, fbufs, 8, &dnp, sizeof(dnp));
                } else {
                    rad_mtl_dispatch_indirect(s, "mtl_nax_q4hc_moe_dn_w8a8_16x128_4sg", ind, dn_ind_off, 128, 1, 1, fbufs, 8, &dnp, sizeof(dnp));
                }
                if (g_hc_streams_f16_ptr != nullptr && g_hc_streams_h != nullptr && b_tok >= 512 && topk == 8 && (n_embd & 3) == 0 && (n_embd >> 2) <= 512) {
                    g_q4hc_pending_slots_dst = out_f32;
                    g_q4hc_pending_slots_embd = n_embd;
                    g_q4hc_pending_slots_topk = topk;
                    g_q4hc_pending_slots_b = b_tok;
                    return 0;
                }
                const void* rbufs[2] = {g_q4hc_moe_slots, out_f32};
                MoeSlotRedHost rp{n_embd, topk, b_tok, 0};
                if ((n_embd & 7) == 0) {
                    rad_mtl_dispatch(s, "mtl_moe_slot_reduce_f16_v8", qm_cdiv(n_embd >> 3, 128), (uint32_t)b_tok, 1, 128, 1, 1, rbufs, 2, &rp, sizeof(rp));
                } else {
                    rad_mtl_dispatch(s, "mtl_moe_slot_reduce_f16", qm_cdiv(n_embd >> 2, 128), (uint32_t)b_tok, 1, 128, 1, 1, rbufs, 2, &rp, sizeof(rp));
                }
                return 0;
            }
        }
    }
    if (g_q4hc_f16_act_tag == act_q8 && g_q4hc_f16_act_pairs == total_pairs &&
        rad_mtl_has_nax() && rad_mtl_is_tp_q4(w_down_exps) && (n_embd & 127) == 0 && (n_ff & 255) == 0) {
        int fmode = g_q4hc_f16_act_mode;
        g_q4hc_f16_act_tag = nullptr;
        g_q4hc_f16_act_mode = 0;
        if (fmode == 4 && g_q4hc_w8_tiles && g_q4hc_w8_ind && g_q4hc_f16_act_max_tiles > 0) {
            size_t n_pad = (size_t)((total_pairs + 255) & ~127);
            void* ai8 = q4hc_grow_buf(g_q4hc_w8_ai8, g_q4hc_w8_ai8_cap, n_pad * (size_t)n_ff);
            void* sa = q4hc_grow_buf(g_q4hc_w8_sa, g_q4hc_w8_sa_cap, n_pad * 4u);
            if (ai8 && sa) {
                Q4hcGemmDeqHost qp{0, n_ff, total_pairs, 1.0f};
                const void* qbufs[3] = {g_q4hc_moe_act_f16, ai8, sa};
                rad_mtl_dispatch(s, "mtl_nax_f16_to_i8_row", (uint32_t)total_pairs, 1, 1, 256, 1, 1, qbufs, 3, &qp, sizeof(qp));
                Q4hcMoeAheadDnHost dp{n_embd, n_ff, total_pairs, 0};
                const void* fbufs[8] = {w_down_exps, ai8, sa, d_wtop, d_exp_pairs, g_q4hc_w8_tiles, g_q4hc_w8_ind, g_q4hc_moe_slots};
                if (q4hc_moe_ahead_dn_bn() == 64 || (n_embd & 127) != 0) {
                    rad_mtl_dispatch(s, "mtl_nax_llm_moe_dn_ahead_n64_q4_i8", qm_cdiv(n_embd, 64), (uint32_t)g_q4hc_f16_act_max_tiles, 1, 64, 1, 1, fbufs, 8, &dp, sizeof(dp));
                } else {
                    rad_mtl_dispatch(s, "mtl_nax_llm_moe_dn_ahead_n128_q4_i8", qm_cdiv(n_embd, 128), (uint32_t)g_q4hc_f16_act_max_tiles, 1, 128, 1, 1, fbufs, 8, &dp, sizeof(dp));
                }
            } else {
                Q4hcMoeAheadDnHost dp{n_embd, n_ff, total_pairs, 0};
                const void* fbufs[7] = {w_down_exps, g_q4hc_moe_act_f16, d_wtop, d_exp_pairs, g_q4hc_w8_tiles, g_q4hc_w8_ind, g_q4hc_moe_slots};
                if (q4hc_moe_ahead_dn_bn() == 64 || (n_embd & 127) != 0) {
                    rad_mtl_dispatch(s, "mtl_nax_llm_moe_dn_ahead_n64_q4_tp", qm_cdiv(n_embd, 64), (uint32_t)g_q4hc_f16_act_max_tiles, 1, 64, 1, 1, fbufs, 7, &dp, sizeof(dp));
                } else {
                    rad_mtl_dispatch(s, "mtl_nax_llm_moe_dn_ahead_n128_q4_tp", qm_cdiv(n_embd, 128), (uint32_t)g_q4hc_f16_act_max_tiles, 1, 128, 1, 1, fbufs, 7, &dp, sizeof(dp));
                }
            }
        } else if (fmode == 3 && g_q4hc_w8_tiles && g_q4hc_w8_ind && g_q4hc_f16_act_max_tiles > 0) {
            Q4hcMoeAheadDnHost dp{n_embd, n_ff, total_pairs, 0};
            const void* fbufs[7] = {w_down_exps, g_q4hc_moe_act_f16, d_wtop, d_exp_pairs, g_q4hc_w8_tiles, g_q4hc_w8_ind, g_q4hc_moe_slots};
            if (q4hc_moe_ahead_dn_bn() == 64 || (n_embd & 127) != 0) {
                rad_mtl_dispatch(s, "mtl_nax_llm_moe_dn_ahead_n64_q4_tp", qm_cdiv(n_embd, 64), (uint32_t)g_q4hc_f16_act_max_tiles, 1, 64, 1, 1, fbufs, 7, &dp, sizeof(dp));
            } else {
                rad_mtl_dispatch(s, "mtl_nax_llm_moe_dn_ahead_n128_q4_tp", qm_cdiv(n_embd, 128), (uint32_t)g_q4hc_f16_act_max_tiles, 1, 128, 1, 1, fbufs, 7, &dp, sizeof(dp));
            }
        } else if (fmode == 2) {
            MoeDnGroupedParamsHost sp{n_embd, n_ff, total_pairs};
            const void* fbufs[8] = {w_down_exps, g_q4hc_moe_act_f16, d_wtop, d_act_exps, d_exp_offsets, d_exp_pairs, d_n_act, g_q4hc_moe_slots};
            rad_mtl_dispatch(s, "mtl_nax_llm_moe_dn_sorted_n128_q4_tp", qm_cdiv(n_embd, 128), (uint32_t)gy, 1, 128, 1, 1, fbufs, 8, &sp, sizeof(sp));
        } else {
            const void* fbufs[8] = {w_down_exps, g_q4hc_moe_act_f16, d_wtop, d_act_exps, d_exp_offsets, d_exp_pairs, d_n_act, g_q4hc_moe_slots};
            if ((n_embd & 255) == 0 && (n_ff & 255) == 0) {
                rad_mtl_dispatch(s, "mtl_nax_llm_moe_dn_prefill_n256_f16_q4_tp", qm_cdiv(n_embd, 256), (uint32_t)gy, 1, 256, 1, 1, fbufs, 8, &p, sizeof(p));
            } else {
                rad_mtl_dispatch(s, "mtl_nax_llm_moe_dn_prefill_n128_f16_q4_tp", qm_cdiv(n_embd, 128), (uint32_t)gy, 1, 128, 1, 1, fbufs, 8, &p, sizeof(p));
            }
        }
    } else if (rad_mtl_has_nax() && rad_mtl_is_tp_q4(w_down_exps) && (n_embd & 31) == 0 && (n_ff & 255) == 0) {
        if (b_tok >= 128 && (n_embd & 127) == 0) {
            rad_mtl_dispatch(s, "mtl_nax_llm_moe_dn_prefill_n128_q4_tp", qm_cdiv(n_embd, 128), (uint32_t)gy, 1, 128, 1, 1, bufs, 8, &p, sizeof(p));
        } else {
            const char* kname = (b_tok <= 16) ? "mtl_nax_llm_moe_dn_grp8_q4_tp" : "mtl_nax_llm_moe_dn_grouped_q4_tp";
            rad_mtl_dispatch(s, kname, qm_cdiv(n_embd, 32), (uint32_t)gy, 1, 128, 1, 1, bufs, 8, &p, sizeof(p));
        }
    } else if (b_tok >= 3 && (n_embd & 31) == 0 && (n_ff & 31) == 0) {
        rad_mtl_dispatch(s, "mtl_llm_moe_dn_grouped_sg_slots_q4_0", qm_cdiv(n_embd, 64), (uint32_t)gy, 1, 128, 1, 1, bufs, 8, &p, sizeof(p));
    } else {
        int rows_per_blk = ((n_ff >> 5) <= 16) ? 16 : 8;
        rad_mtl_dispatch(s, "mtl_llm_moe_dn_grouped_slots_q4_0", qm_cdiv(n_embd, rows_per_blk), (uint32_t)gy, 1, 256, 1, 1, bufs, 8, &p, sizeof(p));
    }
    if ((((g_hc_streams_f16_ptr != nullptr && g_hc_streams_h != nullptr && b_tok >= 256) ||
          (g_q4hc_defer_reduce_dst == out_f32 && b_tok >= 2 && rad_mtl_has_nax())) &&
         topk == 8 && (n_embd & 3) == 0 && (n_embd >> 2) <= 512)) {
        g_q4hc_pending_slots_dst = out_f32;
        g_q4hc_pending_slots_embd = n_embd;
        g_q4hc_pending_slots_topk = topk;
        g_q4hc_pending_slots_b = b_tok;
        return 0;
    }
    const void* rbufs[2] = {g_q4hc_moe_slots, out_f32};
    MoeSlotRedHost rp{n_embd, topk, b_tok, 0};
    if ((n_embd & 7) == 0) {
        rad_mtl_dispatch(s, "mtl_moe_slot_reduce_f16_v8", qm_cdiv(n_embd >> 3, 128), (uint32_t)b_tok, 1, 128, 1, 1, rbufs, 2, &rp, sizeof(rp));
    } else {
        rad_mtl_dispatch(s, "mtl_moe_slot_reduce_f16", qm_cdiv(n_embd >> 2, 128), (uint32_t)b_tok, 1, 128, 1, 1, rbufs, 2, &rp, sizeof(rp));
    }
    return 0;
}

struct PleIq4ParamsHost {
    int nblk;
    int b_cnt;
};

int rad_llm_ple_dequant_iq4nl_q8(hipStream_t s, const uint8_t* raw, void* q8_out, int dim, int b) {
    if (!raw || !q8_out || dim <= 0 || (dim & 31) != 0 || b <= 0) return 1;
    rad_mtl_invalidate_xf16(q8_out);
    int nblk = dim >> 5;
    const void* bufs[2] = {raw, q8_out};
    PleIq4ParamsHost p{nblk, b};
    rad_mtl_dispatch(s, "mtl_llm_ple_dequant_iq4nl_q8", (uint32_t)nblk, (uint32_t)b, 1, 32, 1, 1, bufs, 2, &p, sizeof(p));
    return 0;
}

struct PleConvParamsHost {
    int hc_dim;
    int kern;
    int dil;
    int b_cnt;
};

int rad_llm_ple_gate_val(hipStream_t s, const float* key_normed, const float* q_normed, const float* val, float* gv_out, int n_embd, int hc_mult, int b) {
    const void* bufs[4] = {key_normed, q_normed, val, gv_out};
    HcBasicParamsHost p{n_embd, hc_mult, b, 0, 0.0f};
    rad_mtl_dispatch(s, "mtl_llm_ple_gate_val", (uint32_t)hc_mult, (uint32_t)b, 1, 256, 1, 1, bufs, 4, &p, sizeof(p));
    return 0;
}

int rad_llm_ple_conv_add(hipStream_t s, const float* gv, const float* gv_normed, const float* conv_w, float* conv_state, float* streams, int hc_dim, int kern, int dil, int b) {
    PleConvParamsHost p{hc_dim, kern, dil, b};
    if (b >= 16) {
        const void* bufs[5] = {gv, gv_normed, conv_w, conv_state, streams};
        rad_mtl_dispatch(s, "mtl_llm_ple_conv_add_par", qm_cdiv(hc_dim, 256), qm_cdiv(b, 8), 1, 256, 1, 1, bufs, 5, &p, sizeof(p));
        const void* sbufs[2] = {gv_normed, conv_state};
        rad_mtl_dispatch(s, "mtl_llm_ple_conv_state_upd", qm_cdiv(hc_dim, 256), 1, 1, 256, 1, 1, sbufs, 2, &p, sizeof(p));
        return 0;
    }
    const void* bufs[5] = {gv, gv_normed, conv_w, conv_state, streams};
    rad_mtl_dispatch(s, "mtl_llm_ple_conv_add", qm_cdiv(hc_dim, 256), 1, 1, 256, 1, 1, bufs, 5, &p, sizeof(p));
    return 0;
}

int rad_llm_ple_conv_add_tree(hipStream_t s, const float* gv, const float* gv_normed, const float* conv_w, const float* conv_state, const int* d_parent, float* streams, int hc_dim, int kern, int dil, int b) {
    const void* bufs[6] = {gv, gv_normed, conv_w, conv_state, d_parent, streams};
    PleConvParamsHost p{hc_dim, kern, dil, b};
    rad_mtl_dispatch(s, "mtl_llm_ple_conv_add_tree", qm_cdiv(hc_dim, 256), (uint32_t)b, 1, 256, 1, 1, bufs, 6, &p, sizeof(p));
    return 0;
}

int rad_llm_ple_conv_commit(hipStream_t s, const float* gv_normed, const int* d_path, float* conv_state, int hc_dim, int hist, int n_acc) {
    const void* bufs[3] = {gv_normed, d_path, conv_state};
    PleConvParamsHost p{hc_dim, hist, 1, n_acc};
    rad_mtl_dispatch(s, "mtl_llm_ple_conv_commit", qm_cdiv(hc_dim, 256), 1, 1, 256, 1, 1, bufs, 3, &p, sizeof(p));
    return 0;
}

struct NaxGemvB4SplitHost { int n; int k; int B; int n_splits; };
struct NaxGuActB4Host { int n_ff; int k; int B; int act_kind; };
struct GemmB4Host { int n; int k; int B; float scale; };
struct F16PairB4Host { int n_a; int n_b; int k; int B; };

static void* g_b4_split_part = nullptr;
static size_t g_b4_split_cap = 0;

int rad_mtl_nax_gemv_q4_tp_b4(hipStream_t s, const uint8_t* w, const void* xh, float* y, int n, int k, int b) {
    int nblk = k >> 5;
    if ((n & 3) == 0 && n <= 512 && nblk >= 128) {
        int n_splits = (n <= 320) ? 5 : 4;
        size_t need = (size_t)n_splits * (size_t)b * (size_t)n * 4u;
        if (need > g_b4_split_cap) {
            if (g_b4_split_part) hipFree(g_b4_split_part);
            size_t alloc = need < (64ULL * 1024ULL) ? (64ULL * 1024ULL) : need;
            hipMalloc(&g_b4_split_part, alloc);
            g_b4_split_cap = alloc;
        }
        NaxGemvB4SplitHost sp{n, k, b, n_splits};
        const void* b1[3] = {w, xh, g_b4_split_part};
        rad_mtl_dispatch(s, "mtl_nax_gemv_q4_0_tp_b4_split", qm_cdiv(n, 32), (uint32_t)n_splits, 1, 128, 1, 1, b1, 3, &sp, sizeof(sp));
        const void* b2[2] = {g_b4_split_part, y};
        rad_mtl_dispatch(s, "mtl_nax_gemv_b4_split_reduce", qm_cdiv(n >> 2, 256), (uint32_t)b, 1, 256, 1, 1, b2, 2, &sp, sizeof(sp));
        return 0;
    }
    const void* fbufs[3] = {w, xh, y};
    GemmB4Host p{n, k, b, 1.0f};
    if (n <= 6144 && nblk >= 16) {
        rad_mtl_dispatch(s, "mtl_nax_gemv_q4_0_tp_b4_8sg", qm_cdiv(n, 32), 1, 1, 256, 1, 1, fbufs, 3, &p, sizeof(p));
    } else {
        rad_mtl_dispatch(s, "mtl_nax_gemv_q4_0_tp_b4", qm_cdiv(n, 64), 1, 1, 128, 1, 1, fbufs, 3, &p, sizeof(p));
    }
    return 0;
}

extern "C" int rad_mtl_try_gu_act_w8a8(hipStream_t s, const uint8_t* w_gate, const uint8_t* w_up, const void* xq, void* act_q8, int n_ff, int k_dim, int b, int act_kind);

int rad_llm_gu_act_q4_b4(hipStream_t s, const uint8_t* w_gate, const uint8_t* w_up, const void* xq, void* act_q8, int n_ff, int k_dim, int b, int act_kind) {
    if (!rad_mtl_has_nax() || k_dim <= 0 || b < 2 || b > 16384 || !rad_mtl_is_tp_q4(w_gate) || !rad_mtl_is_tp_q4(w_up) || (n_ff & 31) != 0 || (k_dim & 31) != 0) {
        return 1;
    }
    if (b >= 128) {
        if (rad_mtl_try_gu_act_w8a8(s, w_gate, w_up, xq, act_q8, n_ff, k_dim, b, act_kind) == 0) {
            return 0;
        }
        if (b > 256) return 1;
    }
    void* xh = rad_mtl_ensure_xf16_for_xq(s, xq, k_dim, b);
    if (!xh) return 1;
    void* ah = rad_mtl_alloc_xf16_for_f32(act_q8, nullptr, n_ff, b);
    if (!ah) return 1;
    const void* bufs[4] = {w_gate, w_up, xh, ah};
    NaxGuActB4Host p{n_ff, k_dim, b, act_kind};
    if (b <= 4) {
        rad_mtl_dispatch(s, "mtl_nax_gu_act_q4_tp_b4", qm_cdiv(n_ff, 16), 1, 1, 256, 1, 1, bufs, 4, &p, sizeof(p));
    } else if (b <= 16) {
        rad_mtl_dispatch(s, "mtl_nax_gu_act_q4_tp_b16", qm_cdiv(n_ff, 32), 1, 1, 128, 1, 1, bufs, 4, &p, sizeof(p));
    } else {
        rad_mtl_dispatch(s, "mtl_nax_gu_act_q4_tp_b64", qm_cdiv(n_ff, 32), qm_cdiv(b, 32), 1, 128, 1, 1, bufs, 4, &p, sizeof(p));
    }
    return 0;
}

int rad_llm_gemv_f16_pair_b4(hipStream_t s, const float* wa, const float* wb, const float* x, float* ya, float* yb, int n_a, int n_b, int k, int b) {
    if (b < 2 || b > 16384 || (k & 3) != 0) return 1;
    void* wha = rad_mtl_cached_w_f16(wa, (size_t)n_a * (size_t)k);
    void* whb = rad_mtl_cached_w_f16(wb, (size_t)n_b * (size_t)k);
    if (!wha || !whb) return 1;
    F16PairB4Host p{n_a, n_b, k, b};
    if (b >= 32 && rad_mtl_has_nax() && (n_a & 31) == 0 && (n_b & 31) == 0 && (k & 31) == 0) {
        void* xh = rad_mtl_find_xf16_by_f32(x);
        if (!xh) {
            size_t need = (size_t)(b + 64) * (size_t)k * 2u;
            xh = q4hc_grow_buf(g_f16_pair_xh, g_f16_pair_xh_cap, need);
            if (xh) {
                uint64_t n_el = (uint64_t)b * (uint64_t)k;
                const void* cbufs[2] = {x, xh};
                rad_mtl_dispatch(s, "mtl_nax_f32_to_f16", (uint32_t)((n_el + 1023u) / 1024u), 1, 1, 256, 1, 1, cbufs, 2, &n_el, sizeof(n_el));
            }
        }
        if (xh) {
            const void* nbufs[5] = {wha, whb, xh, ya, yb};
            rad_mtl_dispatch(s, "mtl_nax_gemm_f16_pair_b64", qm_cdiv(n_a, 32) + qm_cdiv(n_b, 32), qm_cdiv(b, 32), 1, 64, 1, 1, nbufs, 5, &p, sizeof(p));
            return 0;
        }
    }
    const void* bufs[5] = {wha, whb, x, ya, yb};
    if (b <= 16) {
        const char* kname = (b <= 4) ? "mtl_gemv_f16_pair_b4" : "mtl_gemv_f16_pair_b16";
        rad_mtl_dispatch(s, kname, (uint32_t)(n_a + n_b), 1, 1, 128, 1, 1, bufs, 5, &p, sizeof(p));
    } else if (rad_mtl_has_nax()) {
        rad_mtl_dispatch(s, "mtl_gemm_f16_pair_b64", (uint32_t)(n_a + n_b), qm_cdiv(b, 16), 1, 128, 1, 1, bufs, 5, &p, sizeof(p));
    } else {
        return 1;
    }
    return 0;
}

int rad_llm_shared_gate_res_hc_inject(hipStream_t s, const float* norm_buf, const float* gate_w, const float* sh_out, const float* moe_accum, float* streams, const float* inject_g, int n_embd, int hc_mult, int b) {
    int sh_f16 = rad_mtl_consume_f16_out(sh_out);
    rad_mtl_flush_pending_moe_slots(s, moe_accum);
    if ((n_embd & 3) != 0 || hc_mult > 4) return 1;
    const void* bufs[6] = {norm_buf, gate_w, sh_out, moe_accum, streams, inject_g};
    HcBasicParamsHost p{n_embd, hc_mult, b, 1 | (sh_f16 ? 2 : 0), 0.0f};
    rad_mtl_dispatch(s, "mtl_llm_shared_gate_res_hc_inject", (uint32_t)b, 1, 1, 256, 1, 1, bufs, 6, &p, sizeof(p));
    return 0;
}

int rad_llm_hc_inject_group_rmsnorm_q8(hipStream_t s, float* streams, const float* delta, const float* inject_g, const float* w_norm, float* norm_buf, void* q8_out, int n_embd, int hc_mult, int b, float eps, int write_q8) {
    int delta_f16 = rad_mtl_consume_f16_out(delta);
    g_hc_in_i8_tag = nullptr;
    g_hc_norm_i8_ptr = nullptr;
    int do_q8 = 0;
    void* dst_q = q8_out ? q8_out : (void*)norm_buf;
    if (write_q8 != 0 && q8_out != nullptr && (n_embd & 31) == 0) {
        if (b >= 2 && rad_mtl_has_nax()) {
            void* xh = rad_mtl_alloc_xf16_for_f32(q8_out, norm_buf, n_embd * hc_mult, b);
            if (xh != nullptr) {
                dst_q = xh;
                do_q8 = (g_hc_up_used_h && hc_mult == 4 && b >= 17 && b <= 16384) ? 3 : 2;
            }
        } else {
            do_q8 = 1;
        }
    }
    const void* bufs[6] = {streams, delta, inject_g, w_norm, norm_buf, dst_q};
    HcFusedParamsHost p{n_embd, hc_mult, b, delta_f16 ? 2 : 1, do_q8, eps};
    if (hc_mult == 4 && b >= 2 && (n_embd & 3) == 0 && (b >= 64 || (n_embd >> 2) <= 512) && do_q8 != 1) {
        if (streams == g_hc_streams_f16_ptr && g_hc_streams_h != nullptr) {
            void* xi8 = dst_q;
            void* sx = dst_q;
            if (do_q8 == 3 && b >= 256 && b <= 16384 && (n_embd >> 2) <= 512) {
                int k_dim = n_embd * hc_mult;
                size_t b_pad = (size_t)((b + 127) & ~63);
                void* p_xi8 = q4hc_grow_buf(g_hc_xi8, g_hc_xi8_cap, b_pad * (size_t)k_dim);
                void* p_sx = q4hc_grow_buf(g_hc_sx, g_hc_sx_cap, b_pad * 4u);
                if (p_xi8 && p_sx) {
                    xi8 = p_xi8;
                    sx = p_sx;
                    p.write_q8 = 4;
                    g_hc_in_i8_tag = q8_out;
                    g_hc_in_i8_b = b;
                    g_hc_in_i8_k = k_dim;
                    g_hc_norm_i8_ptr = norm_buf;
                    g_hc_norm_i8_b = b;
                }
            }
            const void* sbufs[8] = {g_hc_streams_h, delta, inject_g, w_norm, norm_buf, dst_q, xi8, sx};
            rad_mtl_dispatch(s, "mtl_llm_hc4_inject_group_rmsnorm_q8_sh", (uint32_t)b, 1, 1, 256, 1, 1, sbufs, 8, &p, sizeof(p));
        } else {
            rad_mtl_dispatch(s, "mtl_llm_hc4_inject_group_rmsnorm_q8", (uint32_t)b, 1, 1, 256, 1, 1, bufs, 6, &p, sizeof(p));
        }
    } else {
        rad_mtl_dispatch(s, "mtl_llm_hc_inject_group_rmsnorm_q8", (uint32_t)hc_mult, (uint32_t)b, 1, 256, 1, 1, bufs, 6, &p, sizeof(p));
    }
    return 0;
}

struct NaxHcUpCollapseHost { int n_embd; int low_rank; int hc_mult; int b_cnt; int write_q8; };
struct NaxPairQ4Host { int n_a; int n_b; int k; int B; };
struct NaxQkvB4Host { int n_q; int n_kv; int k; int B; };
struct NaxHcDownSiluHost { int n_out; int low_rank; int k_dim; int hc_mult; int b_cnt; int fused_inject; };
struct NaxHcDownSplitHost { int n_out; int low_rank; int k_dim; int hc_mult; int b_cnt; int fused_inject; int n_splits; };

int rad_llm_shared_gate_res_hc_inject_group_rmsnorm_q8(hipStream_t s, const float* norm_in, const float* gate_w, const float* sh_out, const float* moe_accum, float* streams, const float* inject_g, const float* w_next, float* next_norm_buf, void* q8_out, int n_embd, int hc_mult, int b, float eps, int write_q8) {
    int sh_f16 = rad_mtl_consume_f16_out(sh_out);
    void* norm_h_pre = rad_mtl_find_xf16_by_f32(norm_in);
    g_hc_in_i8_tag = nullptr;
    g_hc_norm_i8_ptr = nullptr;
    if ((n_embd & 3) != 0 || hc_mult > 4) return 1;
    int do_q8 = 0;
    void* dst_q = q8_out ? q8_out : (void*)next_norm_buf;
    if (write_q8 != 0 && q8_out != nullptr && (n_embd & 31) == 0) {
        if (b >= 2 && rad_mtl_has_nax()) {
            void* xh = rad_mtl_alloc_xf16_for_f32(q8_out, next_norm_buf, n_embd * hc_mult, b);
            if (xh != nullptr) {
                dst_q = xh;
                do_q8 = (g_hc_up_used_h && hc_mult == 4 && b >= 17 && b <= 16384) ? 3 : 2;
            }
        } else {
            do_q8 = 1;
        }
    }
    const void* bufs[9] = {norm_in, gate_w, sh_out, moe_accum, streams, inject_g, w_next, next_norm_buf, dst_q};
    int flg = 1 | (sh_f16 ? 2 : 0);
    HcFusedParamsHost p{n_embd, hc_mult, b, flg, do_q8, eps};
    if (hc_mult == 4 && b >= 2 && (b >= 64 || (n_embd >> 2) <= 512) && do_q8 != 1) {
        if (streams == g_hc_streams_f16_ptr && g_hc_streams_h != nullptr) {
            void* xi8 = dst_q;
            void* sx = dst_q;
            if (do_q8 == 3 && b >= 256 && b <= 16384 && (n_embd >> 2) <= 512) {
                int k_dim = n_embd * hc_mult;
                size_t b_pad = (size_t)((b + 127) & ~63);
                void* p_xi8 = q4hc_grow_buf(g_hc_xi8, g_hc_xi8_cap, b_pad * (size_t)k_dim);
                void* p_sx = q4hc_grow_buf(g_hc_sx, g_hc_sx_cap, b_pad * 4u);
                if (p_xi8 && p_sx) {
                    xi8 = p_xi8;
                    sx = p_sx;
                    p.write_q8 = 4;
                    g_hc_in_i8_tag = q8_out;
                    g_hc_in_i8_b = b;
                    g_hc_in_i8_k = k_dim;
                    g_hc_norm_i8_ptr = next_norm_buf;
                    g_hc_norm_i8_b = b;
                }
            }
            void* norm_h = (norm_h_pre != nullptr && (p.write_q8 == 4 || norm_h_pre != dst_q)) ? norm_h_pre : nullptr;
            const void* norm_arg = norm_h ? norm_h : (const void*)norm_in;
            if (norm_h) p.flag |= 4;
            if (g_q4hc_pending_slots_dst == moe_accum && g_q4hc_pending_slots_embd == n_embd && g_q4hc_pending_slots_topk == 8 && g_q4hc_pending_slots_b == b && (n_embd >> 2) <= 512) {
                g_q4hc_pending_slots_dst = nullptr;
                const void* sbufs[11] = {norm_arg, gate_w, sh_out, g_q4hc_moe_slots, g_hc_streams_h, inject_g, w_next, next_norm_buf, dst_q, xi8, sx};
                static int slots_v2 = -1;
                if (slots_v2 < 0) {
                    const char* e = getenv("RAD_HC_SLOTS_V2");
                    slots_v2 = (e && e[0] == '0') ? 0 : 1;
                }
                if (slots_v2 && p.write_q8 == 4 && (n_embd >> 2) <= 512) {
                    rad_mtl_dispatch(s, "mtl_llm_shared_gate_res_hc4_slots8_inject_group_rmsnorm_i8_v2", (uint32_t)b, 1, 1, 256, 1, 1, sbufs, 11, &p, sizeof(p));
                } else {
                    rad_mtl_dispatch(s, "mtl_llm_shared_gate_res_hc4_slots8_inject_group_rmsnorm_q8_sh", (uint32_t)b, 1, 1, 256, 1, 1, sbufs, 11, &p, sizeof(p));
                }
            } else {
                rad_mtl_flush_pending_moe_slots(s, moe_accum);
                const void* sbufs[11] = {norm_arg, gate_w, sh_out, moe_accum, g_hc_streams_h, inject_g, w_next, next_norm_buf, dst_q, xi8, sx};
                rad_mtl_dispatch(s, "mtl_llm_shared_gate_res_hc4_inject_group_rmsnorm_q8_sh", (uint32_t)b, 1, 1, 256, 1, 1, sbufs, 11, &p, sizeof(p));
            }
        } else if (g_q4hc_pending_slots_dst == moe_accum && g_q4hc_pending_slots_embd == n_embd && g_q4hc_pending_slots_topk == 8 && g_q4hc_pending_slots_b == b && (n_embd >> 2) <= 512) {
            g_q4hc_pending_slots_dst = nullptr;
            const void* sbufs[9] = {norm_in, gate_w, sh_out, g_q4hc_moe_slots, streams, inject_g, w_next, next_norm_buf, dst_q};
            rad_mtl_dispatch(s, "mtl_llm_shared_gate_res_hc4_slots8_inject_group_rmsnorm_q8", (uint32_t)b, 1, 1, 256, 1, 1, sbufs, 9, &p, sizeof(p));
        } else {
            rad_mtl_flush_pending_moe_slots(s, moe_accum);
            rad_mtl_dispatch(s, "mtl_llm_shared_gate_res_hc4_inject_group_rmsnorm_q8", (uint32_t)b, 1, 1, 256, 1, 1, bufs, 9, &p, sizeof(p));
        }
    } else {
        rad_mtl_flush_pending_moe_slots(s, moe_accum);
        rad_mtl_dispatch(s, "mtl_llm_shared_gate_res_hc_inject_group_rmsnorm_q8", (uint32_t)hc_mult, (uint32_t)b, 1, 256, 1, 1, bufs, 9, &p, sizeof(p));
    }
    return 0;
}

int rad_llm_hc_streams_bf16(hipStream_t s, float* streams, int n_elems, int enable) {
    if (enable == 0) {
        if (streams != nullptr && streams == g_hc_streams_f16_ptr && g_hc_streams_h != nullptr && n_elems > 0) {
            uint64_t n = (uint64_t)n_elems;
            const void* cbufs[2] = {g_hc_streams_h, streams};
            rad_mtl_dispatch(s, "mtl_nax_f16_to_f32", (uint32_t)((n + 1023u) / 1024u), 1, 1, 256, 1, 1, cbufs, 2, &n, sizeof(n));
        }
        g_hc_streams_f16_ptr = nullptr;
        return 0;
    }
    if (!rad_mtl_has_nax() || streams == nullptr || n_elems <= 0) return 1;
    size_t need = (size_t)n_elems * 2u;
    void* sh = q4hc_grow_buf(g_hc_streams_h, g_hc_streams_h_cap, need);
    if (!sh) return 1;
    uint64_t n = (uint64_t)n_elems;
    const void* cbufs[2] = {streams, sh};
    rad_mtl_dispatch(s, "mtl_nax_f32_to_f16", (uint32_t)((n + 1023u) / 1024u), 1, 1, 256, 1, 1, cbufs, 2, &n, sizeof(n));
    g_hc_streams_f16_ptr = streams;
    return 0;
}

static void* g_hc_deal_part = nullptr;
static size_t g_hc_deal_part_cap = 0;
static void* g_hc_deal_ig = nullptr;
static size_t g_hc_deal_ig_cap = 0;
struct NaxHcDownDealHost { int n_out; int low_rank; int k_dim; int hc_mult; int b_cnt; int fused_inject; int split_k; int k_chunk; };

static int q4hc_hc_down_deal_enabled() {
    static int v = -1;
    if (v < 0) {
        const char* e = getenv("RAD_HC_DOWN_DEAL");
        v = (e && e[0] == '0') ? 0 : 1;
    }
    return v;
}

int rad_llm_hc_down_silu_inject_q4(hipStream_t s, const uint8_t* w_down, const void* xq, void* q8_out, float* inject_g, int n_out, int low_rank, int k_dim, int hc_mult, int b, int fused_inject) {
    bool hit_i8 = (g_hc_in_i8_tag == xq && g_hc_in_i8_b == b && g_hc_in_i8_k == k_dim && g_hc_xi8 && g_hc_sx);
    g_hc_in_i8_tag = nullptr;
    g_hc_low_i8_tag = nullptr;
    if (!rad_mtl_has_nax() || !rad_mtl_is_tp_q4(w_down) || b < 1 || b > 16384 || hc_mult < 1 || hc_mult > 4 || (low_rank & 31) != 0 || (k_dim & 31) != 0 || !q8_out) {
        return 1;
    }
    NaxHcDownSiluHost p{n_out, low_rank, k_dim, hc_mult, b, fused_inject};
    void* ig = inject_g ? (void*)inject_g : q8_out;
    if (b == 1) {
        const void* bufs[4] = {w_down, xq, q8_out, ig};
        rad_mtl_dispatch(s, "mtl_nax_hc_down_silu_inject_q4_tp_b1", qm_cdiv(n_out, 32), 1, 1, 512, 1, 1, bufs, 4, &p, sizeof(p));
        return 0;
    }
    if (b >= 256 && (k_dim & 127) == 0 && low_rank == 256 && n_out >= 256 && n_out <= 288) {
        void* wi8 = nullptr; void* sw = nullptr;
        if (q4hc_get_hc_w8(s, w_down, n_out, k_dim, wi8, sw)) {
            void* xi8 = nullptr;
            void* sx = nullptr;
            if (hit_i8) {
                xi8 = g_hc_xi8;
                sx = g_hc_sx;
            } else {
                void* xh = rad_mtl_ensure_xf16_for_xq(s, xq, k_dim, b);
                if (xh) {
                    size_t b_pad = (size_t)((b + 127) & ~63);
                    xi8 = q4hc_grow_buf(g_hc_xi8, g_hc_xi8_cap, b_pad * (size_t)k_dim);
                    sx = q4hc_grow_buf(g_hc_sx, g_hc_sx_cap, b_pad * 4u);
                    if (xi8 && sx) {
                        Q4hcGemmDeqHost qp{0, k_dim, b, 1.0f};
                        const void* qbufs[3] = {xh, xi8, sx};
                        rad_mtl_dispatch(s, "mtl_nax_f16_to_i8_row", (uint32_t)b, 1, 1, 256, 1, 1, qbufs, 3, &qp, sizeof(qp));
                    }
                }
            }
            if (xi8 && sx) {
                size_t b_pad = (size_t)((b + 127) & ~63);
                void* lxi8 = q4hc_grow_buf(g_hc_low_xi8, g_hc_low_xi8_cap, b_pad * (size_t)low_rank);
                void* lsx = q4hc_grow_buf(g_hc_low_sx, g_hc_low_sx_cap, b_pad * 4u);
                if (lxi8 && lsx) {
                    if (q4hc_hc_down_deal_enabled() && (k_dim & 2047) == 0 && k_dim >= 4096) {
                        static int env_deal_sk = -1;
                        if (env_deal_sk < 0) {
                            const char* e = getenv("RAD_HC_DEAL_SK");
                            env_deal_sk = e ? atoi(e) : 0;
                        }
                        int split_k = (env_deal_sk > 0) ? env_deal_sk : ((b <= 1024 && k_dim >= 8192) ? 4 : 1);
                        int k_chunk = k_dim / split_k;
                        if ((k_chunk & 2047) == 0) {
                            void* pdown = q4hc_grow_buf(g_hc_deal_part, g_hc_deal_part_cap, (size_t)split_k * b_pad * 256u * 4u);
                            void* pig = q4hc_grow_buf(g_hc_deal_ig, g_hc_deal_ig_cap, (size_t)split_k * b_pad * 4u * 4u);
                            if (pdown && pig) {
                                int n_m = (b + 63) >> 6;
                                uint32_t gx = (uint32_t)(n_m * 4 + (fused_inject ? n_m : 0));
                                NaxHcDownDealHost dp{n_out, low_rank, k_dim, hc_mult, b, fused_inject, split_k, k_chunk};
                                const void* d1[4] = {wi8, xi8, pdown, pig};
                                rad_mtl_dispatch(s, "mtl_nax_hc_down_w8a8_deal_64x64", gx, (uint32_t)split_k, 1, 128, 1, 1, d1, 4, &dp, sizeof(dp));
                                const void* d2[7] = {pdown, pig, sw, sx, lxi8, lsx, ig};
                                rad_mtl_dispatch(s, "mtl_nax_hc_down_deal_silu_i8_reduce", qm_cdiv(b, 4), 1, 1, 128, 1, 1, d2, 7, &dp, sizeof(dp));
                                g_hc_low_i8_tag = q8_out;
                                g_hc_low_i8_b = b;
                                return 0;
                            }
                        }
                    }
                    NaxHcDownSplitHost sp{n_out, low_rank, k_dim, hc_mult, b, fused_inject, 1};
                    const void* wbufs[7] = {wi8, sw, xi8, sx, lxi8, lsx, ig};
                    if (b <= 1024) {
                        rad_mtl_dispatch(s, "mtl_nax_hc_down_w8a8_16x256_i8", 1, qm_cdiv(b, 16), 1, 128, 1, 1, wbufs, 7, &sp, sizeof(sp));
                    } else {
                        rad_mtl_dispatch(s, "mtl_nax_hc_down_w8a8_64x256_i8", 1, qm_cdiv(b, 64), 1, 256, 1, 1, wbufs, 7, &sp, sizeof(sp));
                    }
                    g_hc_low_i8_tag = q8_out;
                    g_hc_low_i8_b = b;
                    return 0;
                }
            }
        }
    }
    void* xh = rad_mtl_ensure_xf16_for_xq(s, xq, k_dim, b);
    if (!xh) return 1;
    void* oh = rad_mtl_alloc_xf16_for_f32(q8_out, nullptr, low_rank, b);
    if (!oh) return 1;
    const void* bufs[4] = {w_down, xh, oh, ig};
    if (b <= 16) {
        rad_mtl_dispatch(s, "mtl_nax_hc_down_silu_inject_q4_tp_b4", qm_cdiv(n_out, 8), qm_cdiv(b, 4), 1, 256, 1, 1, bufs, 4, &p, sizeof(p));
    } else if (b >= 256 && (k_dim & 127) == 0) {
        void* wi8 = nullptr; void* sw = nullptr;
        if (q4hc_get_hc_w8(s, w_down, n_out, k_dim, wi8, sw)) {
            void* xi8 = nullptr;
            void* sx = nullptr;
            if (hit_i8) {
                xi8 = g_hc_xi8;
                sx = g_hc_sx;
            } else {
                size_t b_pad = (size_t)((b + 127) & ~63);
                xi8 = q4hc_grow_buf(g_hc_xi8, g_hc_xi8_cap, b_pad * (size_t)k_dim);
                sx = q4hc_grow_buf(g_hc_sx, g_hc_sx_cap, b_pad * 4u);
                if (xi8 && sx) {
                    Q4hcGemmDeqHost qp{0, k_dim, b, 1.0f};
                    const void* qbufs[3] = {xh, xi8, sx};
                    rad_mtl_dispatch(s, "mtl_nax_f16_to_i8_row", (uint32_t)b, 1, 1, 256, 1, 1, qbufs, 3, &qp, sizeof(qp));
                }
            }
            if (xi8 && sx) {
                NaxHcDownSplitHost sp{n_out, low_rank, k_dim, hc_mult, b, fused_inject, 1};
                const void* wbufs[6] = {wi8, sw, xi8, sx, oh, ig};
                rad_mtl_dispatch(s, "mtl_nax_hc_down_w8a8_64x64", qm_cdiv(n_out, 64), qm_cdiv(b, 64), 1, 128, 1, 1, wbufs, 6, &sp, sizeof(sp));
                return 0;
            }
        }
        NaxHcDownSplitHost sp{n_out, low_rank, k_dim, hc_mult, b, fused_inject, 1};
        rad_mtl_dispatch(s, "mtl_nax_hc_down_b64_bm64", qm_cdiv(n_out, 32), qm_cdiv(b, 64), 1, 128, 1, 1, bufs, 4, &sp, sizeof(sp));
    } else if (b >= 128) {
        NaxHcDownSplitHost sp{n_out, low_rank, k_dim, hc_mult, b, fused_inject, 1};
        rad_mtl_dispatch(s, "mtl_nax_hc_down_b64_bm64", qm_cdiv(n_out, 32), qm_cdiv(b, 64), 1, 128, 1, 1, bufs, 4, &sp, sizeof(sp));
    } else {
        int n_splits = (n_out <= 320 && (k_dim >> 5) >= 128) ? 8 : 4;
        size_t need = (size_t)n_splits * (size_t)b * (size_t)n_out * 4u;
        if (need > g_b4_split_cap) {
            if (g_b4_split_part) hipFree(g_b4_split_part);
            size_t alloc = need < (128ULL * 1024ULL) ? (128ULL * 1024ULL) : need;
            hipMalloc(&g_b4_split_part, alloc);
            g_b4_split_cap = alloc;
        }
        NaxHcDownSplitHost sp{n_out, low_rank, k_dim, hc_mult, b, fused_inject, n_splits};
        const void* b1[3] = {w_down, xh, g_b4_split_part};
        if (b <= 16) {
            rad_mtl_dispatch(s, "mtl_nax_hc_down_b16_split", qm_cdiv(n_out, 32), (uint32_t)n_splits, 1, 128, 1, 1, b1, 3, &sp, sizeof(sp));
        } else {
            rad_mtl_dispatch(s, "mtl_nax_hc_down_b64_split", qm_cdiv(n_out, 32), (uint32_t)n_splits, qm_cdiv(b, 32), 128, 1, 1, b1, 3, &sp, sizeof(sp));
        }
        const void* b2[3] = {g_b4_split_part, oh, ig};
        rad_mtl_dispatch(s, "mtl_nax_hc_down_b16_split_silu", qm_cdiv(n_out, 32), (uint32_t)b, 1, 32, 1, 1, b2, 3, &sp, sizeof(sp));
    }
    return 0;
}

int rad_llm_hc_up_collapse_q4(hipStream_t s, const uint8_t* w_up, const void* xq, const float* norm_buf, float* dst, void* q8_out, int n_embd, int low_rank, int hc_mult, int b, int write_q8) {
    if (!rad_mtl_has_nax() || !rad_mtl_is_tp_q4(w_up) || b < 1 || b > 16384 || hc_mult < 1 || hc_mult > 4 || (n_embd & 31) != 0 || (low_rank & 31) != 0) {
        return 1;
    }
    if (b == 1) {
        int do_q8 = (write_q8 != 0 && q8_out != nullptr) ? 1 : 0;
        const void* bufs[5] = {w_up, xq, norm_buf, dst, q8_out ? q8_out : (void*)dst};
        NaxHcUpCollapseHost p{n_embd, low_rank, hc_mult, 1, do_q8};
        rad_mtl_dispatch(s, "mtl_nax_hc_up_collapse_q4_tp_b1", qm_cdiv(n_embd, 32), 1, 1, 128, 1, 1, bufs, 5, &p, sizeof(p));
        return 0;
    }
    bool hit_low_i8 = (g_hc_low_i8_tag == xq && g_hc_low_i8_b == b && g_hc_low_xi8 && g_hc_low_sx);
    g_hc_low_i8_tag = nullptr;
    void* xh = hit_low_i8 ? nullptr : rad_mtl_ensure_xf16_for_xq(s, xq, low_rank, b);
    if (!hit_low_i8 && !xh) return 1;
    int skip_dst_f32 = rad_mtl_try_claim_expect_f16(dst);
    int do_q8 = 0;
    void* dst_h = (void*)dst;
    void* norm_h = nullptr;
    if (write_q8 != 0 && q8_out != nullptr) {
        void* oh = rad_mtl_swap_xf16_for_f32(q8_out, norm_buf, dst, n_embd, b, &norm_h);
        if (oh != nullptr) { dst_h = oh; do_q8 = 2; }
    }
    NaxHcUpCollapseHost p{n_embd, low_rank, hc_mult, b, do_q8};
    bool has_norm_i8 = (g_hc_norm_i8_ptr == norm_buf && g_hc_norm_i8_b == b && g_hc_xi8 && g_hc_sx);
    if (b >= 17 && (norm_h != nullptr || has_norm_i8)) {
        g_hc_up_used_h = true;
        if (b >= 256 && (n_embd & 63) == 0 && (low_rank & 63) == 0) {
            void* wi8 = nullptr; void* sw = nullptr;
            if (q4hc_get_hc_w8(s, w_up, hc_mult * n_embd, low_rank, wi8, sw)) {
                void* xi8 = nullptr;
                void* sx = nullptr;
                if (hit_low_i8) {
                    xi8 = g_hc_low_xi8;
                    sx = g_hc_low_sx;
                } else {
                    size_t b_pad = (size_t)((b + 127) & ~63);
                    xi8 = q4hc_grow_buf(g_hc_low_xi8, g_hc_low_xi8_cap, b_pad * (size_t)low_rank);
                    sx = q4hc_grow_buf(g_hc_low_sx, g_hc_low_sx_cap, b_pad * 4u);
                    if (xi8 && sx) {
                        Q4hcGemmDeqHost qp{0, low_rank, b, 1.0f};
                        const void* qbufs[3] = {xh, xi8, sx};
                        rad_mtl_dispatch(s, "mtl_nax_f16_to_i8_row", (uint32_t)b, 1, 1, 256, 1, 1, qbufs, 3, &qp, sizeof(qp));
                    }
                }
                if (xi8 && sx) {
                    if (has_norm_i8) {
                        g_hc_norm_i8_ptr = nullptr;
                        if (skip_dst_f32 && do_q8 == 2 && b >= 256) p.write_q8 = 3;
                        if (do_q8 == 2) rad_mtl_save_hc_norm_h(dst, dst_h);
                        const void* wbufs[8] = {wi8, sw, xi8, sx, g_hc_xi8, g_hc_sx, dst, dst_h};
                        if ((n_embd & 127) == 0 && low_rank == 256) {
                            rad_mtl_dispatch(s, "mtl_nax_hc_up_collapse_w8a8_i8_32x128_v2", qm_cdiv(n_embd, 128), qm_cdiv(b, 32), 1, 128, 1, 1, wbufs, 8, &p, sizeof(p));
                        } else {
                            rad_mtl_dispatch(s, "mtl_nax_hc_up_collapse_w8a8_i8_64x64", qm_cdiv(n_embd, 64), qm_cdiv(b, 64), 1, 128, 1, 1, wbufs, 8, &p, sizeof(p));
                        }
                        return 0;
                    }
                    g_hc_norm_i8_ptr = nullptr;
                    if (norm_h != nullptr) {
                        const void* wbufs[7] = {wi8, sw, xi8, sx, norm_h, dst, dst_h};
                        rad_mtl_dispatch(s, "mtl_nax_hc_up_collapse_w8a8_64x64", qm_cdiv(n_embd, 64), qm_cdiv(b, 64), 1, 128, 1, 1, wbufs, 7, &p, sizeof(p));
                        return 0;
                    }
                }
            }
        }
        g_hc_norm_i8_ptr = nullptr;
        if (!xh) xh = rad_mtl_ensure_xf16_for_xq(s, xq, low_rank, b);
        if (xh && norm_h != nullptr) {
            const void* hbufs[5] = {w_up, xh, norm_h, dst, dst_h};
            rad_mtl_dispatch(s, "mtl_nax_hc_up_collapse_q4_tp_b64_h", qm_cdiv(n_embd, 32), qm_cdiv(b, 64), 1, 128, 1, 1, hbufs, 5, &p, sizeof(p));
            return 0;
        }
    }
    if (!xh) xh = rad_mtl_ensure_xf16_for_xq(s, xq, low_rank, b);
    if (!xh) return 1;
    const void* bufs[5] = {w_up, xh, norm_buf, dst, dst_h};
    if (b <= 16) {
        rad_mtl_dispatch(s, "mtl_nax_hc_up_collapse_q4_tp_b4", qm_cdiv(n_embd, 32), qm_cdiv(b, 4), 1, 256, 1, 1, bufs, 5, &p, sizeof(p));
    } else {
        rad_mtl_dispatch(s, "mtl_nax_hc_up_collapse_q4_tp_b64", qm_cdiv(n_embd, 32), qm_cdiv(b, 32), 1, 128, 1, 1, bufs, 5, &p, sizeof(p));
    }
    return 0;
}

extern "C" void rad_mtl_expect_f16_out(const void* ptr);

extern "C" int rad_mtl_hc_ring_prefill(
    hipStream_t s,
    int mode,
    const float* norm_in,
    const float* gate_w,
    const float* delta_or_sh,
    const float* moe_accum,
    float* streams,
    float* inject_g,
    const float* w_norm,
    const uint8_t* w_down,
    int down_is_q8,
    int down_n_out,
    int low_rank,
    const uint8_t* w_up,
    int up_is_q8,
    float* norm_buf,
    void* mix_buf,
    float* dst,
    void* q8_out,
    int n_embd,
    int hc_mult,
    int b,
    float eps,
    int skip_f32_dst
) {
    if (!rad_mtl_has_nax() || down_is_q8 != 0 || up_is_q8 != 0 || b < 17 || b > 16384 || hc_mult != 4 || n_embd != 2048 || !norm_buf || !mix_buf || !q8_out) {
        return 1;
    }
    if (!rad_mtl_is_tp_q4(w_down) || !rad_mtl_is_tp_q4(w_up)) {
        return 1;
    }
    if (b >= 17) g_hc_up_used_h = true;
    int rc = 0;
    if (mode == 0) {
        rc = rad_llm_hc_inject_group_rmsnorm_q8(s, streams, delta_or_sh, inject_g, w_norm, norm_buf, q8_out, n_embd, hc_mult, b, eps, 1);
    } else {
        rc = rad_llm_shared_gate_res_hc_inject_group_rmsnorm_q8(s, norm_in, gate_w, delta_or_sh, moe_accum, streams, inject_g, w_norm, norm_buf, q8_out, n_embd, hc_mult, b, eps, 1);
    }
    if (rc != 0) return 1;
    rc = rad_llm_hc_down_silu_inject_q4(s, w_down, q8_out, mix_buf, inject_g, down_n_out, low_rank, hc_mult * n_embd, hc_mult, b, 1);
    if (rc != 0) return 1;
    if (skip_f32_dst != 0) rad_mtl_expect_f16_out(dst);
    rc = rad_llm_hc_up_collapse_q4(s, w_up, mix_buf, norm_buf, dst, q8_out, n_embd, low_rank, hc_mult, b, 1);
    return rc;
}

int rad_llm_pair_q4_b14(hipStream_t s, const uint8_t* wa, const uint8_t* wb, const void* xq, float* ya, float* yb, int n_a, int n_b, int k, int b) {
    if (k <= 0 || b < 1 || b > 256 || (k & 31) != 0) return 1;
    if (!rad_mtl_has_nax()) {
        if (b != 1) return 1;
        NaxPairQ4Host p{n_a, n_b, k, 1};
        uint32_t gx = qm_cdiv(n_a, 32) + qm_cdiv(n_b, 32);
        const void* bufs[5] = {wa, wb, xq, ya, yb};
        rad_mtl_dispatch(s, "mtl_sg_pair_q4_b1", gx, 1, 1, 128, 1, 1, bufs, 5, &p, sizeof(p));
        return 0;
    }
    if (!rad_mtl_is_tp_q4(wa) || !rad_mtl_is_tp_q4(wb)) return 1;
    NaxPairQ4Host p{n_a, n_b, k, b};
    if (b == 1) {
        uint32_t gx = qm_cdiv(n_a, 64) + qm_cdiv(n_b, 64);
        const void* bufs[5] = {wa, wb, xq, ya, yb};
        rad_mtl_dispatch(s, "mtl_nax_pair_q4_tp_b1", gx, 1, 1, 128, 1, 1, bufs, 5, &p, sizeof(p));
        return 0;
    }
    void* xh = rad_mtl_ensure_xf16_for_xq(s, xq, k, b);
    if (!xh) return 1;
    uint32_t gx = qm_cdiv(n_a, 32) + qm_cdiv(n_b, 32);
    const void* bufs[5] = {wa, wb, xh, ya, yb};
    if (b <= 4) {
        rad_mtl_dispatch(s, "mtl_nax_pair_q4_tp_b4", gx, 1, 1, 256, 1, 1, bufs, 5, &p, sizeof(p));
    } else if (b <= 16) {
        rad_mtl_dispatch(s, "mtl_nax_pair_q4_tp_b16", gx, 1, 1, 128, 1, 1, bufs, 5, &p, sizeof(p));
    } else {
        rad_mtl_dispatch(s, "mtl_nax_pair_q4_tp_b64", gx, qm_cdiv(b, 32), 1, 128, 1, 1, bufs, 5, &p, sizeof(p));
    }
    return 0;
}

extern "C" int rad_mtl_gdn_in4_q4_f16(
    hipStream_t s,
    const uint8_t* wqkv,
    const uint8_t* wz,
    const float* walpha,
    const float* wbeta,
    const void* xq,
    const float* x_f32,
    float* yqkv,
    float* yz,
    float* yalpha,
    float* ybeta,
    int n_qkv,
    int n_z,
    int n_alpha,
    int n_beta,
    int k,
    int b
) {
    if (!rad_mtl_has_nax() || k <= 0 || b < 1 || b > 64 || (k & 31) != 0) return 1;
    if (!rad_mtl_is_tp_q4(wqkv) || !rad_mtl_is_tp_q4(wz)) return 1;
    if ((n_alpha & 31) != 0 || (n_beta & 31) != 0) return 1;
    void* wha = rad_mtl_cached_w_f16(walpha, (size_t)n_alpha * (size_t)k);
    void* whb = rad_mtl_cached_w_f16(wbeta, (size_t)n_beta * (size_t)k);
    if (!wha || !whb) return 1;
    rad_mtl_clear_f16_out(yqkv);
    rad_mtl_clear_f16_out(yz);
    struct { int n_qkv; int n_z; int n_a; int n_b; int k; int B; } p{n_qkv, n_z, n_alpha, n_beta, k, b};
    if (b == 1) {
        if (!x_f32) return 1;
        uint32_t gx = qm_cdiv(n_qkv, 64) + qm_cdiv(n_z, 64) + qm_cdiv(n_alpha, 8) + qm_cdiv(n_beta, 8);
        const void* bufs[10] = {wqkv, wz, wha, whb, xq, x_f32, yqkv, yz, yalpha, ybeta};
        rad_mtl_dispatch(s, "mtl_nax_gdn_in4_q4_f16_b1", gx, 1, 1, 128, 1, 1, bufs, 10, &p, sizeof(p));
        return 0;
    }
    void* xh = rad_mtl_ensure_xf16_for_xq(s, xq, k, b);
    if (!xh) return 1;
    if (b <= 4) {
        if (!x_f32) return 1;
        uint32_t gx = qm_cdiv(n_qkv, 32) + qm_cdiv(n_z, 32) + qm_cdiv(n_alpha, 8) + qm_cdiv(n_beta, 8);
        const void* bufs[10] = {wqkv, wz, wha, whb, xh, x_f32, yqkv, yz, yalpha, ybeta};
        rad_mtl_dispatch(s, "mtl_nax_gdn_in4_q4_f16_b4", gx, 1, 1, 256, 1, 1, bufs, 10, &p, sizeof(p));
        return 0;
    }
    uint32_t gx = qm_cdiv(n_qkv, 32) + qm_cdiv(n_z, 32) + qm_cdiv(n_alpha, 32) + qm_cdiv(n_beta, 32);
    const void* bufs[9] = {wqkv, wz, wha, whb, xh, yqkv, yz, yalpha, ybeta};
    if (b <= 16) {
        rad_mtl_dispatch(s, "mtl_nax_gdn_in4_q4_f16_b16", gx, 1, 1, 128, 1, 1, bufs, 9, &p, sizeof(p));
    } else {
        rad_mtl_dispatch(s, "mtl_nax_gdn_in4_q4_f16_b64", gx, qm_cdiv(b, 32), 1, 128, 1, 1, bufs, 9, &p, sizeof(p));
    }
    return 0;
}

int rad_llm_qkvg_q4_b4(hipStream_t s, const uint8_t* wq, const uint8_t* wk, const uint8_t* wv, const uint8_t* wg, const void* xq, float* q, float* k, float* v, float* g, int n_q, int n_kv, int n_g, int k_dim, int b) {
    if (!rad_mtl_has_nax() || k_dim <= 0 || b < 2 || b > 256 || !rad_mtl_is_tp_q4(wq) || !rad_mtl_is_tp_q4(wk) || !rad_mtl_is_tp_q4(wv) || !rad_mtl_is_tp_q4(wg) || (k_dim & 31) != 0) return 1;
    void* xh = rad_mtl_ensure_xf16_for_xq(s, xq, k_dim, b);
    if (!xh) return 1;
    uint32_t gx = qm_cdiv(n_q, 32) + 2u * qm_cdiv(n_kv, 32) + qm_cdiv(n_g, 32);
    struct { int n_q; int n_kv; int n_g; int k_dim; int b; } p{n_q, n_kv, n_g, k_dim, b};
    const void* bufs[9] = {wq, wk, wv, wg, xh, q, k, v, g};
    if (b <= 16) {
        rad_mtl_dispatch(s, "mtl_nax_qkvg_q4_tp_b16", gx, 1, 1, 128, 1, 1, bufs, 9, &p, sizeof(p));
    } else {
        rad_mtl_dispatch(s, "mtl_nax_qkvg_q4_tp_b64", gx, qm_cdiv(b, 32), 1, 128, 1, 1, bufs, 9, &p, sizeof(p));
    }
    return 0;
}

int rad_llm_qkv_q4_b4(hipStream_t s, const uint8_t* wq, const uint8_t* wk, const uint8_t* wv, const void* xq, float* q, float* k, float* v, int n_q, int n_kv, int k_dim, int b) {
    if (!rad_mtl_has_nax() || k_dim <= 0 || b < 2 || b > 256 || !rad_mtl_is_tp_q4(wq) || !rad_mtl_is_tp_q4(wk) || !rad_mtl_is_tp_q4(wv) || (k_dim & 31) != 0) return 1;
    void* xh = rad_mtl_ensure_xf16_for_xq(s, xq, k_dim, b);
    if (!xh) return 1;
    uint32_t gx = qm_cdiv(n_q, 32) + 2u * qm_cdiv(n_kv, 32);
    NaxQkvB4Host p{n_q, n_kv, k_dim, b};
    const void* bufs[7] = {wq, wk, wv, xh, q, k, v};
    if (b <= 4) {
        rad_mtl_dispatch(s, "mtl_nax_qkv_q4_tp_b4", gx, 1, 1, 256, 1, 1, bufs, 7, &p, sizeof(p));
    } else if (b <= 16) {
        rad_mtl_dispatch(s, "mtl_nax_qkv_q4_tp_b16", gx, 1, 1, 128, 1, 1, bufs, 7, &p, sizeof(p));
    } else {
        rad_mtl_dispatch(s, "mtl_nax_qkv_q4_tp_b64", gx, qm_cdiv(b, 32), 1, 128, 1, 1, bufs, 7, &p, sizeof(p));
    }
    return 0;
}

struct ConvQ6TpHost { uint64_t n_rows; int nblk; };
static const uint8_t* g_q6_lm_keys[8] = {};
static void* g_q6_lm_vals[8] = {};
static int g_q6_lm_cnt = 0;

static bool q6_lm_head_enabled() {
    static int en = -1;
    if (en < 0) {
        const char* e = getenv("RAD_Q6_LM_HEAD");
        en = (e && e[0] == '0') ? 0 : 1;
    }
    return en != 0;
}

static void* get_cached_q6_lm_tp(const uint8_t* w, int n, int k) {
    for (int i = 0; i < g_q6_lm_cnt; ++i) {
        if (g_q6_lm_keys[i] == w) return g_q6_lm_vals[i];
    }
    if (g_q6_lm_cnt >= 8) return nullptr;
    int nblk = k >> 5;
    size_t n_tiles = (size_t)(n >> 5);
    size_t bytes = n_tiles * (size_t)nblk * 832u;
    void* dst = nullptr;
    if (hipMalloc(&dst, bytes) != 0 || !dst) return nullptr;
    ConvQ6TpHost p{(uint64_t)n, nblk};
    uint64_t tot = (uint64_t)n * (uint64_t)nblk;
    const void* bufs[2] = {w, dst};
    rad_mtl_dispatch(nullptr, "mtl_nax_q8_0_pack_q6_tp", (uint32_t)((tot + 255u) / 256u), 1, 1, 256, 1, 1, bufs, 2, &p, sizeof(p));
    hipStreamSynchronize(nullptr);
    g_q6_lm_keys[g_q6_lm_cnt] = w;
    g_q6_lm_vals[g_q6_lm_cnt] = dst;
    ++g_q6_lm_cnt;
    return dst;
}

void rad_mtl_prepack_q6_lm_head(const uint8_t* w, int n, int k) {
    if (q6_lm_head_enabled() && rad_mtl_has_nax() && n >= 100000 && (n & 31) == 0 && (k & 31) == 0) {
        (void)get_cached_q6_lm_tp(w, n, k);
    }
}

int rad_mtl_try_q6_lm_head(hipStream_t s, const uint8_t* w, const void* xq, void* xh, float* y, int n, int k, int b) {
    if (!q6_lm_head_enabled() || !rad_mtl_has_nax() || n < 100000 || (n & 31) != 0 || (k & 31) != 0 || b > 16) return 0;
    void* wtp = get_cached_q6_lm_tp(w, n, k);
    if (!wtp) return 0;
    GemmB4Host p{n, k, b, 1.0f};
    if (b == 1) {
        const void* bufs[3] = {wtp, xq, y};
        rad_mtl_dispatch(s, "mtl_nax_gemv_q6_0_tp_b1", qm_cdiv(n, 32), 1, 1, 128, 1, 1, bufs, 3, &p, sizeof(p));
        return 1;
    }
    if (!xh) return 0;
    const void* fbufs[3] = {wtp, xh, y};
    if (b <= 4) {
        rad_mtl_dispatch(s, "mtl_nax_gemv_q6_0_tp_b4", qm_cdiv(n, 32), 1, 1, 128, 1, 1, fbufs, 3, &p, sizeof(p));
        return 1;
    }
    rad_mtl_dispatch(s, "mtl_nax_gemm_q6_0_tp_f16_b16", qm_cdiv(n, 64), 1, 1, 128, 1, 1, fbufs, 3, &p, sizeof(p));
    return 1;
}

struct NaxGdnChunkHost {
    int n_k_heads;
    int n_v_heads;
    int b_cnt;
    int n_chunks;
    float eps;
};

struct NaxGdnSingleConvHost {
    int n_k_heads;
    int n_v_heads;
    int b_cnt;
    int n_chunks;
    float eps;
    int init_zero;
};

struct NaxGdnSingleR64Host {
    int n_k_heads;
    int n_v_heads;
    int b_cnt;
    int n_chunks;
    float eps;
    int write_state;
    int init_zero;
    int out_f16;
};

static void* g_nax_gdn_chunk_buf = nullptr;
static size_t g_nax_gdn_chunk_cap = 0;

int rad_mtl_try_gdn_chunk32_ex(
    hipStream_t s,
    const float* qkv_conv,
    const float* qkv_raw,
    const float* conv_w,
    float* conv_state,
    int qkv_is_f16,
    int init_zero,
    int want_out_f16,
    const float* alpha,
    const float* beta,
    const float* ssm_a,
    const float* ssm_dt,
    float* ssm_state,
    float* out,
    int n_k_heads,
    int n_v_heads,
    int head_dim,
    int b,
    float eps
) {
    static int enabled = -1;
    if (enabled < 0) {
        const char* ev = getenv("RAD_GDN_CHUNK");
        enabled = (ev && ev[0] == '0') ? 0 : 1;
    }
    if (!enabled || head_dim != 128) return 0;
    bool use_nax = (rad_mtl_has_nax() != 0);
    if (use_nax ? (b < 32) : (b < 128)) return 0;
    int n_chunks = (b + 31) >> 5;
    size_t nhc = (size_t)n_v_heads * (size_t)n_chunks;
    size_t sz_mat = ((nhc * 4096u * 2u) + 255u) & ~255u;
    size_t sz_m = ((nhc * 1024u * 2u) + 255u) & ~255u;
    size_t sz_dec = ((nhc * 4u) + 255u) & ~255u;
    size_t need = sz_mat * 4u + sz_m + sz_dec;
    if (need > g_nax_gdn_chunk_cap) {
        if (g_nax_gdn_chunk_buf) {
            rad_mtl_sync(s);
            hipFree(g_nax_gdn_chunk_buf);
        }
        if (hipMalloc(&g_nax_gdn_chunk_buf, need) != 0 || !g_nax_gdn_chunk_buf) {
            g_nax_gdn_chunk_buf = nullptr;
            g_nax_gdn_chunk_cap = 0;
            return 0;
        }
        g_nax_gdn_chunk_cap = need;
    }
    uint8_t* base = reinterpret_cast<uint8_t*>(g_nax_gdn_chunk_buf);
    void* w_buf = base;
    void* u_buf = base + sz_mat;
    void* q_buf = base + sz_mat * 2u;
    void* k_buf = base + sz_mat * 3u;
    void* m_buf = base + sz_mat * 4u;
    void* dec_buf = base + sz_mat * 4u + sz_m;
    float aeps = eps < 0.0f ? -eps : eps;
    int fused_conv_upd = 0;
    if (use_nax && qkv_raw != nullptr && conv_w != nullptr && conv_state != nullptr) {
        NaxGdnSingleConvHost pc{n_k_heads, n_v_heads, b, n_chunks, aeps, init_zero ? 1 : 0};
        const void* b1[13] = {qkv_raw, conv_w, conv_state, alpha, beta, ssm_a, ssm_dt, w_buf, u_buf, q_buf, k_buf, m_buf, dec_buf};
        rad_mtl_dispatch(s, qkv_is_f16 ? "mtl_nax_gdn_chunk32_prep_conv_single_f16" : "mtl_nax_gdn_chunk32_prep_conv_single_f32", (uint32_t)n_chunks, (uint32_t)n_v_heads, 1, 128, 1, 1, b1, 13, &pc, sizeof(pc));
        if (init_zero != 0) fused_conv_upd = 1;
    } else {
        NaxGdnChunkHost p{n_k_heads, n_v_heads, b, n_chunks, aeps};
        const void* b1[11] = {qkv_conv, alpha, beta, ssm_a, ssm_dt, w_buf, u_buf, q_buf, k_buf, m_buf, dec_buf};
        rad_mtl_dispatch(s, use_nax ? "mtl_nax_gdn_chunk32_prep" : "mtl_sg_gdn_chunk32_prep", (uint32_t)n_chunks, (uint32_t)n_v_heads, 1, 128, 1, 1, b1, 11, &p, sizeof(p));
    }
    if (use_nax) {
        static int use_r64 = -1;
        if (use_r64 < 0) {
            const char* ev = getenv("RAD_GDN_PREFILL_R64");
            use_r64 = (ev && ev[0] == '0') ? 0 : 1;
        }
        const void* b2[8] = {w_buf, u_buf, q_buf, k_buf, m_buf, dec_buf, ssm_state, out};
        if (use_r64) {
            NaxGdnSingleR64Host ps{n_k_heads, qm_mtl_gdn_state_f16() ? -n_v_heads : n_v_heads, b, n_chunks, aeps, 1, init_zero ? 1 : 0, want_out_f16 ? 1 : 0};
            rad_mtl_dispatch(s, "mtl_nax_gdn_chunk32_state_r32_fast", 4, (uint32_t)n_v_heads, 1, 256, 1, 1, b2, 8, &ps, sizeof(ps));
            return 1 | (want_out_f16 ? 2 : 0) | (fused_conv_upd ? 4 : 0);
        }
        NaxGdnChunkHost ps{n_k_heads, qm_mtl_gdn_state_f16() ? -n_v_heads : n_v_heads, b, n_chunks, aeps};
        rad_mtl_dispatch(s, "mtl_nax_gdn_chunk32_state_r32", 4, (uint32_t)n_v_heads, 1, 256, 1, 1, b2, 8, &ps, sizeof(ps));
        return 1 | (fused_conv_upd ? 4 : 0);
    } else {
        NaxGdnChunkHost ps{n_k_heads, qm_mtl_gdn_state_f16() ? -n_v_heads : n_v_heads, b, n_chunks, aeps};
        const void* b2[8] = {w_buf, u_buf, q_buf, k_buf, m_buf, dec_buf, ssm_state, out};
        rad_mtl_dispatch(s, "mtl_sg_gdn_chunk32_state", 8, (uint32_t)n_v_heads, 1, 128, 1, 1, b2, 8, &ps, sizeof(ps));
        return 1;
    }
}

int rad_mtl_try_gdn_chunk32(
    hipStream_t s,
    const float* qkv_conv,
    const float* alpha,
    const float* beta,
    const float* ssm_a,
    const float* ssm_dt,
    float* ssm_state,
    float* out,
    int n_k_heads,
    int n_v_heads,
    int head_dim,
    int b,
    float eps
) {
    return rad_mtl_try_gdn_chunk32_ex(
        s, qkv_conv, nullptr, nullptr, nullptr, 0, 0, 0,
        alpha, beta, ssm_a, ssm_dt, ssm_state, out,
        n_k_heads, n_v_heads, head_dim, b, eps
    );
}

int rad_llm_moe_nvfp4_supported() { return 0; }
int rad_llm_moe_gu_act_nvfp4(hipStream_t, const uint8_t*, const uint8_t*, const float*, const float*, const float*, const int*, void*, int, int, int, int, int) { return 1; }
int rad_llm_moe_dn_nvfp4(hipStream_t, const uint8_t*, const float*, const void*, const int*, const float*, float*, int, int, int, int) { return 1; }
int rad_llm_moe_gu_act_grouped_nvfp4(hipStream_t, const uint8_t*, const uint8_t*, const float*, const float*, const float*, const int*, const int*, const int*, const int*, void*, int, int, int, int, int, int) { return 1; }
int rad_llm_moe_dn_grouped_nvfp4(hipStream_t, const uint8_t*, const float*, const void*, const float*, const int*, const int*, const int*, const int*, float*, int, int, int, int, int) { return 1; }
int rad_llm_moe_iq_supported() { return 0; }
int rad_llm_moe_iq_init_tables(const uint64_t*, const uint64_t*, const uint64_t*, const uint32_t*, const uint32_t*, const uint16_t*, const uint8_t*, const int8_t*) { return 1; }
int rad_llm_moe_gu_act_iq(void*, const uint8_t*, const uint8_t*, const float*, const int*, void*, int, int, int, int, int, int, int) { return 1; }
int rad_llm_moe_dn_iq(void*, const uint8_t*, const void*, const int*, const float*, float*, int, int, int, int, int) { return 1; }
int rad_llm_moe_gu_act_grouped_iq(void*, const uint8_t*, const uint8_t*, const float*, const int*, const int*, const int*, const int*, void*, int, int, int, int, int, int, int, int) { return 1; }
int rad_llm_moe_dn_grouped_iq(void*, const uint8_t*, const void*, const float*, const int*, const int*, const int*, const int*, float*, int, int, int, int, int, int) { return 1; }
int rad_llm_exl3_i8_supported() { return 0; }
int rad_llm_gemm_exl3_i8(void*, const uint8_t*, const float*, float*, int, int, int, int) { return 1; }
int rad_llm_moe_exl3_i8_gu_act_grouped(void*, const uint8_t*, const uint8_t*, const float*, const int*, const int*, const int*, const int*, void*, int, int, int, int, int, int, int, int) { return 1; }
int rad_llm_moe_exl3_i8_dn_grouped(void*, const uint8_t*, const void*, const float*, const int*, const int*, const int*, const int*, float*, int, int, int, int, int, int) { return 1; }
int rad_llm_moe_exl3_i8_fused_grouped(void*, const uint8_t*, const uint8_t*, const uint8_t*, const float*, const float*, const int*, const int*, const int*, const int*, float*, int, int, int, int, int, int, int, int, int) { return 1; }
int rad_llm_shexp_exl3_i8(void*, const uint8_t*, const uint8_t*, const uint8_t*, const float*, float*, int, int, int, int, int, int, int) { return 1; }

struct Dsv41MhcPreHost {
    int d;
    int has_prev_pre;
    int has_next_pre;
    float rms_eps;
    float hc_eps;
};

struct Dsv41MhcMixHost {
    int d;
    int sinkhorn_iters;
    float hc_eps;
};

struct Dsv41EngramHost {
    int d;
    float rms_eps;
};

struct Dsv41KvPrepHost {
    int n_head;
    int head_dim;
    int rope_dim;
    int start_pos;
    int ring;
    int c_start;
    float rope_theta;
    int yarn_orig;
    float yarn_factor;
    float rms_eps;
};

struct Dsv41MqaHost {
    int n_head;
    int head_dim;
    int rope_dim;
    int start_pos;
    int raw_ring;
    int swa_win;
    int comp_ratio;
    int has_comp;
    int has_sinks;
    float rope_theta;
    int yarn_orig;
    float yarn_factor;
    float scale;
};

int rad_llm_dsv41_mhc_pre_mix(
    hipStream_t s, const float* streams, float* h_coeff, const float* hc_base, const float* hc_scale,
    const float* prev_pre, const float* norm_w, float* next_pre, float* norm_out,
    int d, int b, float rms_eps, float hc_eps
) {
    Dsv41MhcPreHost p{d, prev_pre ? 1 : 0, next_pre ? 1 : 0, rms_eps, hc_eps};
    const void* bufs[8] = {
        streams, h_coeff, hc_base, hc_scale,
        prev_pre ? prev_pre : hc_base, norm_w,
        next_pre ? next_pre : h_coeff, norm_out
    };
    rad_mtl_dispatch(s, "mtl_dsv41_mhc_pre_mix", (uint32_t)b, 1, 1, 256, 1, 1, bufs, 8, &p, sizeof(p));
    return 0;
}

int rad_llm_dsv41_mhc_sinkhorn_mix(
    hipStream_t s, float* streams, float* branch_io, const float* h_coeff,
    int d, int b, int sinkhorn_iters, float hc_eps
) {
    Dsv41MhcMixHost p{d, sinkhorn_iters, hc_eps};
    const void* bufs[3] = {streams, branch_io, h_coeff ? h_coeff : branch_io};
    rad_mtl_dispatch(s, "mtl_dsv41_mhc_sinkhorn_mix", (uint32_t)((d + 255) / 256), (uint32_t)b, 1, 256, 1, 1, bufs, 3, &p, sizeof(p));
    return 0;
}

int rad_llm_dsv41_engram_gate(
    hipStream_t s, float* streams, const float* kv, const float* gate_w,
    int d, int b, float rms_eps
) {
    Dsv41EngramHost p{d, rms_eps};
    const void* bufs[3] = {streams, kv, gate_w};
    rad_mtl_dispatch(s, "mtl_dsv41_engram_gate", 4, (uint32_t)b, 1, 256, 1, 1, bufs, 3, &p, sizeof(p));
    return 0;
}

int rad_llm_dsv41_kv_prep(
    hipStream_t s, float* q, const float* kv_in, const float* kv_norm_w, uint16_t* k_local_f16,
    const float* comp_kv_in, const float* comp_gate_in, uint16_t* comp_raw_kv_f16, uint16_t* comp_raw_gate_f16,
    const float* comp_norm_w, uint16_t* comp_kv_f16,
    int n_head, int head_dim, int rope_dim, int start_pos, int b, int raw_ring, int comp_ratio,
    float rope_theta, int yarn_orig, float yarn_factor, float rms_eps
) {
    if (q && rope_dim > 0) {
        Dsv41KvPrepHost pq{n_head, head_dim, rope_dim, start_pos, raw_ring, 0, rope_theta, yarn_orig, yarn_factor, rms_eps};
        const void* bufs[1] = {q};
        uint32_t nt = (uint32_t)((rope_dim >> 1) > 32 ? (rope_dim >> 1) : 32);
        rad_mtl_dispatch(s, "mtl_dsv41_q_rope", (uint32_t)n_head, (uint32_t)b, 1, nt, 1, 1, bufs, 1, &pq, sizeof(pq));
    }
    if (kv_in && kv_norm_w && k_local_f16) {
        Dsv41KvPrepHost pk{n_head, head_dim, rope_dim, start_pos, raw_ring, 0, rope_theta, yarn_orig, yarn_factor, rms_eps};
        const void* bufs[3] = {kv_in, kv_norm_w, k_local_f16};
        rad_mtl_dispatch(s, "mtl_dsv41_kv_norm_rope_store", (uint32_t)b, 1, 1, 256, 1, 1, bufs, 3, &pk, sizeof(pk));
    }
    if (comp_kv_in && comp_norm_w && comp_kv_f16 && comp_ratio > 0) {
        if (comp_ratio == 1) {
            Dsv41KvPrepHost pc{n_head, head_dim, rope_dim, start_pos, 0, 0, rope_theta, yarn_orig, yarn_factor, rms_eps};
            const void* bufs[3] = {comp_kv_in, comp_norm_w, comp_kv_f16};
            rad_mtl_dispatch(s, "mtl_dsv41_kv_norm_rope_store", (uint32_t)b, 1, 1, 256, 1, 1, bufs, 3, &pc, sizeof(pc));
        } else if (comp_gate_in && comp_raw_kv_f16 && comp_raw_gate_f16) {
            Dsv41KvPrepHost ps{n_head, head_dim, rope_dim, start_pos, raw_ring, 0, rope_theta, yarn_orig, yarn_factor, rms_eps};
            const void* sb[4] = {comp_kv_in, comp_gate_in, comp_raw_kv_f16, comp_raw_gate_f16};
            rad_mtl_dispatch(s, "mtl_dsv41_raw_scatter", (uint32_t)b, 1, 1, 256, 1, 1, sb, 4, &ps, sizeof(ps));
            int cs = start_pos / 2;
            int ce = (start_pos + b) / 2;
            int np = ce - cs;
            if (np > 0) {
                Dsv41KvPrepHost pp{n_head, head_dim, rope_dim, start_pos, raw_ring, cs, rope_theta, yarn_orig, yarn_factor, rms_eps};
                const void* pb[4] = {comp_raw_kv_f16, comp_raw_gate_f16, comp_norm_w, comp_kv_f16};
                rad_mtl_dispatch(s, "mtl_dsv41_csa2_pair", (uint32_t)np, 1, 1, 256, 1, 1, pb, 4, &pp, sizeof(pp));
            }
        }
    }
    return 0;
}

int rad_llm_dsv41_mqa_attn(
    hipStream_t s, const float* q, const uint16_t* k_local_f16, const uint16_t* comp_kv_f16,
    const float* sinks, float* out,
    int n_head, int head_dim, int rope_dim, int start_pos, int b, int raw_ring, int swa_win, int comp_ratio,
    float rope_theta, int yarn_orig, float yarn_factor, float scale
) {
    Dsv41MqaHost p{
        n_head, head_dim, rope_dim, start_pos, raw_ring, swa_win, comp_ratio,
        comp_kv_f16 ? 1 : 0, sinks ? 1 : 0, rope_theta, yarn_orig, yarn_factor, scale
    };
    const void* bufs[5] = {
        q, k_local_f16,
        comp_kv_f16 ? comp_kv_f16 : k_local_f16,
        sinks ? sinks : q,
        out
    };
    rad_mtl_dispatch(s, "mtl_dsv41_mqa_attn", (uint32_t)n_head, (uint32_t)b, 1, 256, 1, 1, bufs, 5, &p, sizeof(p));
    return 0;
}

struct PleMixHost {
    int n_embd;
    int hc_mult;
    int b_cnt;
    int kern;
    int dil;
    float eps;
    int fuse_conv;
};

int rad_llm_ple_mix(
    hipStream_t s,
    const float* d_key,
    float* streams,
    const float* d_val,
    const float* norm_key,
    const float* norm_query,
    const float* norm_conv,
    const float* conv_w,
    float* conv_state,
    float* d_gv,
    float* d_gv_norm,
    int n_embd,
    int hc_mult,
    int b,
    int kern,
    int dil,
    float eps,
    int fuse_conv
) {
    if (!d_key || !streams || !d_val || !norm_key || !norm_query || !norm_conv || !d_gv || !d_gv_norm) return 1;
    if (n_embd <= 0 || hc_mult <= 0 || b <= 0 || kern <= 0 || kern > 8) return 1;
    if (fuse_conv != 0 && (b != 1 || !conv_w || !conv_state)) return 1;
    const void* bufs[10] = {
        d_key,
        streams,
        d_val,
        norm_key,
        norm_query,
        norm_conv,
        conv_w ? (const void*)conv_w : (const void*)norm_conv,
        conv_state ? (const void*)conv_state : (const void*)d_gv,
        d_gv,
        d_gv_norm
    };
    PleMixHost p{n_embd, hc_mult, b, kern, dil, eps, fuse_conv};
    rad_mtl_dispatch(s, "mtl_llm_ple_mix", (uint32_t)hc_mult, (uint32_t)b, 1, 256, 1, 1, bufs, 10, &p, sizeof(p));
    return 0;
}

struct MtpAnchorHost {
    int n_embd;
    int hc_mult;
    float strength;
};

int rad_llm_mtp_anchor_residual(
    hipStream_t s,
    const float* last_target,
    const float* target_mix,
    const float* head_mix,
    float* out_res,
    int n_embd,
    int hc_mult,
    float strength
) {
    if (!last_target || !target_mix || !head_mix || !out_res || n_embd <= 0 || hc_mult <= 0) return 1;
    const void* bufs[4] = {last_target, target_mix, head_mix, out_res};
    MtpAnchorHost p{n_embd, hc_mult, strength};
    rad_mtl_dispatch(s, "mtl_llm_mtp_anchor_residual", qm_cdiv(n_embd, 256), 1, 1, 256, 1, 1, bufs, 4, &p, sizeof(p));
    return 0;
}

static void* g_hc_fold_streams_tmp = nullptr;
static size_t g_hc_fold_streams_tmp_cap = 0;
static void* g_hc_fold_ig_tmp = nullptr;
static size_t g_hc_fold_ig_tmp_cap = 0;
static void* g_hc_fold_low_tmp = nullptr;
static size_t g_hc_fold_low_tmp_cap = 0;

struct NaxHcFoldDownHost {
    int mode;
    int n_embd;
    int low_rank;
    int down_n_out;
    int hc_mult;
    int b_cnt;
    float eps;
    int out_is_q8;
};

static int rad_mtl_hc_fold_impl(
    hipStream_t s,
    int mode,
    const float* x_norm,
    const float* gate_w,
    const float* delta_or_sh,
    const float* moe_accum,
    float* streams,
    float* inject_g,
    const float* norm_w,
    const uint8_t* w_down,
    const uint8_t* w_up,
    float* norm_buf,
    void* low_q,
    float* out,
    void* xq_out,
    int n_embd,
    int low_rank,
    int down_n_out,
    int hc_mult,
    int b,
    float eps,
    int write_q8
) {
    if (!rad_mtl_has_nax() || !rad_mtl_is_tp_q4(w_down) || !rad_mtl_is_tp_q4(w_up)) return 1;
    if (b < 2 || b > 4 || hc_mult != 4 || n_embd != 2048 || (low_rank & 31) != 0 || down_n_out < low_rank + hc_mult) return 1;
    if (streams == g_hc_streams_f16_ptr) return 1;
    if (mode != 0) {
        if (!x_norm || !gate_w || !moe_accum) return 1;
        if (rad_mtl_consume_f16_out(delta_or_sh) != 0) return 1;
        rad_mtl_flush_pending_moe_slots(s, moe_accum);
    }
    g_hc_in_i8_tag = nullptr;
    g_hc_norm_i8_ptr = nullptr;
    g_hc_low_i8_tag = nullptr;
    size_t s_need = (size_t)b * (size_t)hc_mult * (size_t)n_embd * 4u;
    size_t ig_need = (size_t)b * (size_t)hc_mult * 4u;
    void* s_tmp = q4hc_grow_buf(g_hc_fold_streams_tmp, g_hc_fold_streams_tmp_cap, s_need);
    void* ig_tmp = q4hc_grow_buf(g_hc_fold_ig_tmp, g_hc_fold_ig_tmp_cap, ig_need);
    if (!s_tmp || !ig_tmp) return 1;

    void* low_dst = (b == 1)
        ? q4hc_grow_buf(g_hc_fold_low_tmp, g_hc_fold_low_tmp_cap, (size_t)low_rank * 2u)
        : rad_mtl_alloc_xf16_for_f32(low_q, nullptr, low_rank, b);
    if (!low_dst) return 1;
    const void* b1[12] = {
        streams,
        delta_or_sh,
        inject_g,
        norm_w,
        w_down,
        x_norm ? (const void*)x_norm : (const void*)delta_or_sh,
        gate_w ? (const void*)gate_w : (const void*)norm_w,
        moe_accum ? (const void*)moe_accum : (const void*)delta_or_sh,
        s_tmp,
        norm_buf,
        low_dst,
        ig_tmp
    };
    NaxHcFoldDownHost dp{mode, n_embd, low_rank, down_n_out, hc_mult, b, eps, 0};
    rad_mtl_dispatch(s, "mtl_nax_hc_fold_down_q4_tp_b14", qm_cdiv(down_n_out, 8), (uint32_t)b, 1, 256, 1, 1, b1, 12, &dp, sizeof(dp));

    if (b == 1) {
        int do_q8 = (write_q8 != 0 && xq_out != nullptr) ? 1 : 0;
        const void* b2[9] = {w_up, low_dst, norm_buf, out, xq_out ? xq_out : (void*)out, s_tmp, streams, ig_tmp, inject_g};
        NaxHcUpCollapseHost up{n_embd, low_rank, hc_mult, 1, do_q8};
        rad_mtl_dispatch(s, "mtl_nax_hc_up_collapse_q4_tp_b1_fold", qm_cdiv(n_embd, 32), 1, 1, 128, 1, 1, b2, 9, &up, sizeof(up));
        return 0;
    }
    int do_q8 = 0;
    void* dst_h = (void*)out;
    if (write_q8 != 0 && xq_out != nullptr) {
        void* oh = rad_mtl_alloc_xf16_for_f32(xq_out, out, n_embd, b);
        if (oh != nullptr) {
            dst_h = oh;
            do_q8 = 2;
        }
    }
    const void* b2[9] = {w_up, low_dst, norm_buf, out, dst_h, s_tmp, streams, ig_tmp, inject_g};
    NaxHcUpCollapseHost up{n_embd, low_rank, hc_mult, b, do_q8};
    rad_mtl_dispatch(s, "mtl_nax_hc_up_collapse_q4_tp_b4_fold", qm_cdiv(n_embd, 32), 1, 1, 256, 1, 1, b2, 9, &up, sizeof(up));
    return 0;
}

int rad_mtl_hc_fold_post_attn_q4_b14(
    hipStream_t s,
    float* streams,
    const float* delta,
    float* inject_g,
    const float* norm_w,
    const uint8_t* w_down,
    const uint8_t* w_up,
    float* norm_buf,
    void* low_q,
    float* out,
    void* xq_out,
    int n_embd,
    int low_rank,
    int down_n_out,
    int hc_mult,
    int b,
    float eps,
    int write_q8
) {
    return rad_mtl_hc_fold_impl(s, 0, nullptr, nullptr, delta, nullptr, streams, inject_g, norm_w, w_down, w_up, norm_buf, low_q, out, xq_out, n_embd, low_rank, down_n_out, hc_mult, b, eps, write_q8);
}

int rad_mtl_hc_fold_shared_moe_next_q4_b14(
    hipStream_t s,
    const float* x_norm,
    const float* gate_w,
    const float* sh_out,
    const float* moe_accum,
    float* streams,
    float* inject_g,
    const float* norm_w,
    const uint8_t* w_down,
    const uint8_t* w_up,
    float* norm_buf,
    void* low_q,
    float* out,
    void* xq_out,
    int n_embd,
    int low_rank,
    int down_n_out,
    int hc_mult,
    int b,
    float eps,
    int write_q8
) {
    return rad_mtl_hc_fold_impl(s, 1, x_norm, gate_w, sh_out, moe_accum, streams, inject_g, norm_w, w_down, w_up, norm_buf, low_q, out, xq_out, n_embd, low_rank, down_n_out, hc_mult, b, eps, write_q8);
}

struct NaxMoeGrpShHost {
    int n_ff;
    int k_dim;
    int topk;
    int act_kind;
    int x_is_f16;
    int max_grps;
    int b_cnt;
};

struct NaxMoeDnGrpShHost {
    int n_embd;
    int n_ff;
    int topk;
    int max_grps;
    int b_cnt;
};

int rad_mtl_moe_gu_act_b1_sh_q4_0(
    hipStream_t s,
    const uint8_t* w_gate_exps,
    const uint8_t* w_up_exps,
    const void* xq,
    const int* d_itop,
    void* act_q8,
    int n_ff,
    int n_embd,
    int topk,
    int act_kind,
    const uint8_t* sh_w_gate,
    const uint8_t* sh_w_up,
    void* sh_act_q8
) {
    if (!rad_mtl_has_nax() || !rad_mtl_is_tp_q4(w_gate_exps) || !rad_mtl_is_tp_q4(w_up_exps) ||
        !rad_mtl_is_tp_q4(sh_w_gate) || !rad_mtl_is_tp_q4(sh_w_up) || (n_ff & 31) != 0 || (n_embd & 31) != 0) {
        return 1;
    }
    NaxMoeGuParamsHost np{n_ff, n_embd, topk, 1, act_kind, 0};
    const void* bufs[8] = {w_gate_exps, w_up_exps, xq, d_itop, act_q8, sh_w_gate, sh_w_up, sh_act_q8};
    rad_mtl_dispatch(s, "mtl_nax_llm_moe_gu_act_b1_sh_q4_tp", qm_cdiv(n_ff, 32), (uint32_t)(topk + 1), 1, 128, 1, 1, bufs, 8, &np, sizeof(np));
    return 0;
}

int rad_mtl_moe_dn_b1_sh_q4_0(
    hipStream_t s,
    const uint8_t* w_down_exps,
    const void* act_q8,
    const int* d_itop,
    const float* d_wtop,
    float* out_f32,
    int n_embd,
    int n_ff,
    int topk,
    const uint8_t* sh_w_down,
    const void* sh_act_q8,
    float* sh_out_f32
) {
    if (!rad_mtl_has_nax() || !rad_mtl_is_tp_q4(w_down_exps) || !rad_mtl_is_tp_q4(sh_w_down) ||
        (n_embd & 31) != 0 || (n_ff & 31) != 0) {
        return 1;
    }
    MoeDnParamsHost np{n_embd, n_ff, topk, 1};
    const void* bufs[8] = {w_down_exps, act_q8, d_itop, d_wtop, out_f32, sh_w_down, sh_act_q8, sh_out_f32};
    uint32_t nt = (topk >= 8) ? 256u : 128u;
    rad_mtl_dispatch(s, "mtl_nax_llm_moe_dn_b1_sh_q4_tp", qm_cdiv(n_embd, 32), 2, 1, nt, 1, 1, bufs, 8, &np, sizeof(np));
    return 0;
}

int rad_mtl_moe_gu_act_grouped_sh_q4_0(
    hipStream_t s,
    const uint8_t* w_gate_exps,
    const uint8_t* w_up_exps,
    const void* xq,
    const int* d_act_exps,
    const int* d_exp_offsets,
    const int* d_exp_pairs,
    const int* d_n_act,
    void* act_q8,
    int n_ff,
    int n_embd,
    int topk,
    int n_exp,
    int total_pairs,
    int act_kind,
    const uint8_t* sh_w_gate,
    const uint8_t* sh_w_up,
    void* sh_act_q8,
    int b
) {
    if (!rad_mtl_has_nax() || b < 2 || b > 48 ||
        !rad_mtl_is_tp_q4(w_gate_exps) || !rad_mtl_is_tp_q4(w_up_exps) ||
        !rad_mtl_is_tp_q4(sh_w_gate) || !rad_mtl_is_tp_q4(sh_w_up) ||
        (n_ff & 31) != 0 || (n_embd & 255) != 0) {
        return 1;
    }
    g_q4hc_w8_act_tag = nullptr;
    g_q4hc_f16_act_tag = nullptr;
    int gy = (n_exp < total_pairs) ? n_exp : total_pairs;
    void* xh = rad_mtl_ensure_xf16_for_xq(s, xq, n_embd, b);
    NaxMoeGrpShHost np{n_ff, n_embd, topk, act_kind, xh != nullptr ? 1 : 0, gy, b};
    const void* bufs[11] = {w_gate_exps, w_up_exps, xh ? xh : xq, d_act_exps, d_exp_offsets, d_exp_pairs, d_n_act, act_q8, sh_w_gate, sh_w_up, sh_act_q8};
    rad_mtl_dispatch(s, "mtl_nax_llm_moe_gu_act_grp8_sh_q4_tp", qm_cdiv(n_ff, 32), (uint32_t)(gy + 1), 1, 128, 1, 1, bufs, 11, &np, sizeof(np));
    return 0;
}

int rad_mtl_moe_dn_grouped_sh_q4_0(
    hipStream_t s,
    const uint8_t* w_down_exps,
    const void* act_q8,
    const float* d_wtop,
    const int* d_act_exps,
    const int* d_exp_offsets,
    const int* d_exp_pairs,
    const int* d_n_act,
    float* out_f32,
    int n_embd,
    int n_ff,
    int topk,
    int n_exp,
    int total_pairs,
    const uint8_t* sh_w_down,
    const void* sh_act_q8,
    float* sh_out_f32,
    int b
) {
    if (!rad_mtl_has_nax() || b < 2 || b > 48 ||
        !rad_mtl_is_tp_q4(w_down_exps) || !rad_mtl_is_tp_q4(sh_w_down) ||
        (n_embd & 31) != 0 || (n_ff & 31) != 0) {
        return 1;
    }
    g_q4hc_pending_slots_dst = nullptr;
    int gy = (n_exp < total_pairs) ? n_exp : total_pairs;
    size_t need = (size_t)total_pairs * (size_t)n_embd * 2u;
    if (need > g_q4hc_moe_slots_cap) {
        if (g_q4hc_moe_slots) hipFree(g_q4hc_moe_slots);
        size_t alloc = need < (1024ULL * 1024ULL) ? (1024ULL * 1024ULL) : need;
        hipMalloc(&g_q4hc_moe_slots, alloc);
        g_q4hc_moe_slots_cap = alloc;
    }
    NaxMoeDnGrpShHost np{n_embd, n_ff, topk, gy, b};
    const void* bufs[11] = {w_down_exps, act_q8, d_wtop, d_act_exps, d_exp_offsets, d_exp_pairs, d_n_act, g_q4hc_moe_slots, sh_w_down, sh_act_q8, sh_out_f32};
    rad_mtl_dispatch(s, "mtl_nax_llm_moe_dn_grp8_sh_q4_tp", qm_cdiv(n_embd, 32), (uint32_t)(gy + 1), 1, 128, 1, 1, bufs, 11, &np, sizeof(np));
    if (g_q4hc_defer_reduce_dst == out_f32 && topk == 8 && (n_embd & 3) == 0 && (n_embd >> 2) <= 512) {
        g_q4hc_pending_slots_dst = out_f32;
        g_q4hc_pending_slots_embd = n_embd;
        g_q4hc_pending_slots_topk = topk;
        g_q4hc_pending_slots_b = b;
        return 0;
    }
    const void* rbufs[2] = {g_q4hc_moe_slots, out_f32};
    MoeSlotRedHost rp{n_embd, topk, b, 0};
    if ((n_embd & 7) == 0) {
        rad_mtl_dispatch(s, "mtl_moe_slot_reduce_f16_v8", qm_cdiv(n_embd >> 3, 128), (uint32_t)b, 1, 128, 1, 1, rbufs, 2, &rp, sizeof(rp));
    } else {
        rad_mtl_dispatch(s, "mtl_moe_slot_reduce_f16", qm_cdiv(n_embd >> 2, 128), (uint32_t)b, 1, 128, 1, 1, rbufs, 2, &rp, sizeof(rp));
    }
    return 0;
}

extern "C" int rad_mtl_gdn_conv_recur_norm_gate_q8_b1(
    hipStream_t s,
    const float* qkv_raw,
    const float* conv_w,
    float* conv_state,
    const float* z,
    const float* alpha,
    const float* beta,
    const float* ssm_a,
    const float* ssm_dt,
    const float* ssm_norm,
    float* ssm_state,
    float* out,
    void* q8_out,
    int n_k_heads,
    int n_v_heads,
    int head_dim,
    float eps
) {
    static int env_gdn_b1 = -1;
    if (env_gdn_b1 < 0) {
        const char* e = getenv("RAD_GDN_FUSED_B1");
        env_gdn_b1 = (e && e[0] == '0') ? 0 : 1;
    }
    if (!env_gdn_b1 || head_dim != 128 || n_v_heads <= 0 || !q8_out) return 1;
    int nk = (n_k_heads < 0) ? -n_k_heads : n_k_heads;
    if (nk <= 0 || (n_v_heads % nk) != 0) return 1;
    static int state_f16 = -1;
    if (state_f16 < 0) {
        const char* e = getenv("RAD_GDN_STATE_F16");
        state_f16 = (e && e[0] == '0') ? 0 : 1;
    }
    rad_mtl_clear_f16_out(qkv_raw);
    rad_mtl_clear_f16_out(z);
    struct { int n_k_heads; int n_v_heads; int head_dim; int B; float eps; } p{
        n_k_heads, n_v_heads, state_f16 ? -128 : 128, 1, eps
    };
    const void* bufs[12] = {qkv_raw, conv_w, conv_state, z, alpha, beta, ssm_a, ssm_dt, ssm_norm, ssm_state, out, q8_out};
    rad_mtl_dispatch(s, "mtl_llm_gdn_conv_recur_norm_gate_q8_b1_128", (uint32_t)nk, 1, 1, 512, 1, 1, bufs, 12, &p, sizeof(p));
    return 0;
}

extern "C" int rad_mtl_qwen4_l0_pack_f16(
    hipStream_t s,
    const float* qkv,
    const float* z,
    const float* alpha,
    const float* beta,
    const float* ig,
    void* table,
    int n_qkv,
    int n_z,
    int n_a,
    int n_b,
    int hc_mult,
    int row_off,
    int b
) {
    if (!qkv || !z || !alpha || !beta || !ig || !table || b <= 0) return 1;
    int stride = n_qkv + n_z + n_a + n_b + hc_mult;
    struct { int n_qkv; int n_z; int n_a; int n_b; int hc_mult; int stride; int row_off; int b_cnt; } p{n_qkv, n_z, n_a, n_b, hc_mult, stride, row_off, b};
    const void* bufs[6] = {qkv, z, alpha, beta, ig, table};
    rad_mtl_dispatch(s, "mtl_qwen4_l0_pack_f16", qm_cdiv(stride, 256), (uint32_t)b, 1, 256, 1, 1, bufs, 6, &p, sizeof(p));
    return 0;
}

extern "C" int rad_mtl_qwen4_l0_gather_f16(
    hipStream_t s,
    const void* table,
    const int* d_toks,
    float* qkv,
    float* z,
    float* alpha,
    float* beta,
    float* ig,
    int n_qkv,
    int n_z,
    int n_a,
    int n_b,
    int hc_mult,
    int b
) {
    if (!table || !d_toks || !qkv || !z || !alpha || !beta || !ig || b <= 0) return 1;
    rad_mtl_clear_f16_out(qkv);
    rad_mtl_clear_f16_out(z);
    int stride = n_qkv + n_z + n_a + n_b + hc_mult;
    struct { int n_qkv; int n_z; int n_a; int n_b; int hc_mult; int stride; int row_off; int b_cnt; } p{n_qkv, n_z, n_a, n_b, hc_mult, stride, 0, b};
    const void* bufs[7] = {table, d_toks, qkv, z, alpha, beta, ig};
    rad_mtl_dispatch(s, "mtl_qwen4_l0_gather_f16", qm_cdiv(stride, 256), (uint32_t)b, 1, 256, 1, 1, bufs, 7, &p, sizeof(p));
    return 0;
}

struct PleMlxShardHost {
    uint64_t row_start;
    uint64_t row_count;
    uint64_t w_gpu_addr;
    uint64_t s_gpu_addr;
    uint64_t b_gpu_addr;
    uint32_t w_row_bytes;
    uint32_t s_row_bytes;
    uint32_t b_row_bytes;
    uint32_t s_dtype;
    uint32_t bits;
    uint32_t group_size;
    float fp8_scale;
    uint32_t pad0;
};

struct PleGatherHost {
    int b_cnt;
    int ngram_size;
    int heads_per_ngram;
    int n_heads;
    int head_dim;
    int eos_token_id;
    int n_shards;
    int ggml_type;
    uint64_t table_rows;
    uint64_t row_bytes;
    uint64_t table_off;
};

int rad_mtl_ple_fill_mlx_descs(
    const void* const* w_ptrs,
    const void* const* s_ptrs,
    const void* const* b_ptrs,
    PleMlxShardHost* descs,
    int n_shards
) {
    if (!w_ptrs || !s_ptrs || !b_ptrs || !descs || n_shards <= 0) return -1;
    std::vector<uint64_t> w_addrs((size_t)n_shards, 0u);
    std::vector<uint64_t> s_addrs((size_t)n_shards, 0u);
    std::vector<uint64_t> b_addrs((size_t)n_shards, 0u);
    rad_mtl_fill_gpu_addrs(w_ptrs, w_addrs.data(), n_shards);
    rad_mtl_fill_gpu_addrs(s_ptrs, s_addrs.data(), n_shards);
    rad_mtl_fill_gpu_addrs(b_ptrs, b_addrs.data(), n_shards);
    for (int i = 0; i < n_shards; ++i) {
        if (w_addrs[(size_t)i] == 0u) return -1;
        descs[i].w_gpu_addr = w_addrs[(size_t)i];
        descs[i].s_gpu_addr = s_addrs[(size_t)i];
        descs[i].b_gpu_addr = b_addrs[(size_t)i];
    }
    return 0;
}

int rad_mtl_ple_ngram_gather_mlx(
    hipStream_t s,
    const int* d_tokens,
    const int* d_prev,
    const uint64_t* d_mult,
    const uint64_t* d_voc,
    const uint64_t* d_offs,
    const void* d_shards,
    float* d_dst,
    const void* const* mmap_ptrs,
    int n_mmaps,
    int b,
    int ngram_size,
    int heads_per_ngram,
    int n_heads,
    int head_dim,
    int eos_token_id,
    int n_shards
) {
    if (!d_tokens || !d_prev || !d_mult || !d_voc || !d_offs || !d_shards || !d_dst || b <= 0 || n_heads <= 0 || head_dim <= 0 || n_shards <= 0) {
        return 1;
    }
    PleGatherHost p{b, ngram_size, heads_per_ngram, n_heads, head_dim, eos_token_id, n_shards, 0, 0u, 0u, 0u};
    const void* bufs[7] = {d_tokens, d_prev, d_mult, d_voc, d_offs, d_shards, d_dst};
    rad_mtl_dispatch_res(s, "mtl_ple_ngram_gather_dequant_mlx", (uint32_t)n_heads, (uint32_t)b, 1, 128, 1, 1, bufs, 7, &p, sizeof(p), mmap_ptrs, n_mmaps, 2);
    return 0;
}

int rad_mtl_ple_ngram_gather_gguf(
    hipStream_t s,
    const int* d_tokens,
    const int* d_prev,
    const uint64_t* d_mult,
    const uint64_t* d_voc,
    const uint64_t* d_offs,
    const void* mmap_ptr,
    float* d_dst,
    int b,
    int ngram_size,
    int heads_per_ngram,
    int n_heads,
    int head_dim,
    int eos_token_id,
    int ggml_type,
    uint64_t table_rows,
    uint64_t row_bytes,
    uint64_t table_off
) {
    if (!d_tokens || !d_prev || !d_mult || !d_voc || !d_offs || !mmap_ptr || !d_dst || b <= 0 || n_heads <= 0 || head_dim <= 0) {
        return 1;
    }
    PleGatherHost p{b, ngram_size, heads_per_ngram, n_heads, head_dim, eos_token_id, 0, ggml_type, table_rows, row_bytes, table_off};
    const void* bufs[7] = {d_tokens, d_prev, d_mult, d_voc, d_offs, mmap_ptr, d_dst};
    rad_mtl_dispatch(s, "mtl_ple_ngram_gather_dequant_gguf", (uint32_t)n_heads, (uint32_t)b, 1, 128, 1, 1, bufs, 7, &p, sizeof(p));
    return 0;
}

}
