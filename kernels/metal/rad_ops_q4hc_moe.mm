#include "rad_metal_rt.h"
#include <stdint.h>
extern "C" int rad_mtl_is_tp_q4(const void* w);
extern "C" void rad_mtl_set_xf16_from_f32(hipStream_t s, const float* x, const void* xq, int k, int b);
extern "C" void* rad_mtl_ensure_xf16_for_xq(hipStream_t s, const void* xq, int k, int b);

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
    if (n_exp <= 512 && topk <= 16) {
        rad_mtl_dispatch(s, "mtl_llm_moe_route_topk_sg", (uint32_t)b, 1, 1, 32, 1, 1, bufs, 4, &p, sizeof(p));
    } else {
        rad_mtl_dispatch(s, "mtl_llm_moe_route_topk", (uint32_t)b, 1, 1, 256, 1, 1, bufs, 4, &p, sizeof(p));
    }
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

int rad_flux_adaln_mod_q8(hipStream_t s, const float* x, const float* mod_vec, float* y, void* q8_out, int dim, int seq_len, float eps, int mode, int write_q8) {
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

int rad_llm_sample_topk_topp(hipStream_t s, const float* logits, int* d_out_tok, int vocab, int b, float temp, int top_k, float top_p, float min_p, uint64_t seed) {
    const void* bufs[2] = {logits, d_out_tok};
    SampleTopkParamsHost p{vocab, b, temp, top_k, top_p, min_p, seed};
    rad_mtl_dispatch(s, "mtl_llm_sample_topk_topp", (uint32_t)b, 1, 1, 256, 1, 1, bufs, 2, &p, sizeof(p));
    return 0;
}

int rad_llm_moe_group_experts(hipStream_t s, const int* d_itop, int* d_act_exps, int* d_exp_offsets, int* d_exp_pairs, int* d_n_act, int n_exp, int total_pairs) {
    const void* bufs[5] = {d_itop, d_act_exps, d_exp_offsets, d_exp_pairs, d_n_act};
    MoeGroupParamsHost p{n_exp, total_pairs};
    rad_mtl_dispatch(s, "mtl_llm_moe_group_experts", 1, 1, 1, 256, 1, 1, bufs, 5, &p, sizeof(p));
    return 0;
}

int rad_llm_moe_gu_act_grouped_q4_0(hipStream_t s, const uint8_t* w_gate_exps, const uint8_t* w_up_exps, const void* xq, const int* d_act_exps, const int* d_exp_offsets, const int* d_exp_pairs, const int* d_n_act, void* act_q8, int n_ff, int k_dim, int topk, int n_exp, int total_pairs, int act_kind) {
    int gy = (n_exp < total_pairs) ? n_exp : total_pairs;
    if (rad_mtl_has_nax() && rad_mtl_is_tp_q4(w_gate_exps) && rad_mtl_is_tp_q4(w_up_exps) && (n_ff & 31) == 0 && (k_dim & 255) == 0) {
        int b_tok = (topk > 0) ? (total_pairs / topk) : total_pairs;
        void* xh = rad_mtl_ensure_xf16_for_xq(s, xq, k_dim, b_tok);
        const void* bufs[8] = {w_gate_exps, w_up_exps, xh ? xh : xq, d_act_exps, d_exp_offsets, d_exp_pairs, d_n_act, act_q8};
        NaxMoeGuGrpParamsHost np{n_ff, k_dim, topk, act_kind, xh != nullptr ? 1 : 0};
        rad_mtl_dispatch(s, "mtl_nax_llm_moe_gu_act_grouped_q4_tp", qm_cdiv(n_ff, 32), (uint32_t)gy, 1, 128, 1, 1, bufs, 8, &np, sizeof(np));
        return 0;
    }
    const void* bufs[8] = {w_gate_exps, w_up_exps, xq, d_act_exps, d_exp_offsets, d_exp_pairs, d_n_act, act_q8};
    MoeGuGroupedParamsHost p{n_ff, k_dim, topk, act_kind};
    rad_mtl_dispatch(s, "mtl_llm_moe_gu_act_grouped_q4_0", qm_cdiv(n_ff, 32), (uint32_t)gy, 1, 256, 1, 1, bufs, 8, &p, sizeof(p));
    return 0;
}

int rad_llm_moe_dn_grouped_q4_0(hipStream_t s, const uint8_t* w_down_exps, const void* act_q8, const float* d_wtop, const int* d_act_exps, const int* d_exp_offsets, const int* d_exp_pairs, const int* d_n_act, float* out_f32, int n_embd, int n_ff, int topk, int n_exp, int total_pairs) {
    const void* bufs[8] = {w_down_exps, act_q8, d_wtop, d_act_exps, d_exp_offsets, d_exp_pairs, d_n_act, out_f32};
    MoeDnGroupedParamsHost p{n_embd, n_ff, topk};
    int gy = (n_exp < total_pairs) ? n_exp : total_pairs;
    if (rad_mtl_has_nax() && rad_mtl_is_tp_q4(w_down_exps) && (n_embd & 31) == 0 && (n_ff & 255) == 0) {
        rad_mtl_dispatch(s, "mtl_nax_llm_moe_dn_grouped_q4_tp", qm_cdiv(n_embd, 32), (uint32_t)gy, 1, 128, 1, 1, bufs, 8, &p, sizeof(p));
        return 0;
    }
    int rows_per_blk = ((n_ff >> 5) <= 16) ? 16 : 8;
    rad_mtl_dispatch(s, "mtl_llm_moe_dn_grouped_q4_0", qm_cdiv(n_embd, rows_per_blk), (uint32_t)gy, 1, 256, 1, 1, bufs, 8, &p, sizeof(p));
    return 0;
}

}
