#pragma once
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <vector>
#include "rad_tt_qwen4_engine.hpp"

namespace rad_tt_qwen4_tp2 {

enum class ShardKind : int32_t {
    Replicated = 0,
    ColumnSplit = 1,
    RowSplit = 2,
    GdnQkvSplit = 3,
    GdnWbaSplit = 4,
    VocabColumnSplit = 5
};

struct Qwen4Tp2Config {
    int tp_size = 2;
    int tp_rank = 0;
    int ep_size = 1;
    int ep_rank = 0;
    bool loopback_mode = false;
    int n_embd = 2048;
    int n_head = 16;
    int n_head_kv = 2;
    int head_dim = 256;
    int n_k_heads = 16;
    int n_v_heads = 32;
    int gdn_head_dim = 128;
    int d_conv = 4;
    int n_experts = 256;
    int topk = 8;
    int n_ff_exp = 512;
    int n_ff_sh = 512;
    int vocab_size = 248320;
};

struct Top16Candidate {
    float logit = -1e30f;
    int32_t token_id = 0;
};

struct Qwen4Tp2ParityReport {
    float gdn_max_err = 0.0f;
    float gqa_max_err = 0.0f;
    float moe_max_err = 0.0f;
    float lm_head_max_err = 0.0f;
    int32_t ref_top1 = -1;
    int32_t tp2_top1 = -1;
    bool top1_match = false;
    bool passed = false;
};

static inline bool loopback_env_enabled() {
    const char* v = std::getenv("RAD_TT_TP2_LOOPBACK");
    return v && (std::strcmp(v, "1") == 0 || std::strcmp(v, "true") == 0 || std::strcmp(v, "TRUE") == 0);
}

static inline ShardKind dense_slot_shard_kind(int32_t slot_id) {
    switch (slot_id) {
        case BH_SLOT_GDN_WQKV:
            return ShardKind::GdnQkvSplit;
        case BH_SLOT_GDN_WBA:
            return ShardKind::GdnWbaSplit;
        case BH_SLOT_GDN_WGATE:
        case BH_SLOT_GQA_WQ:
        case BH_SLOT_GQA_WK:
        case BH_SLOT_GQA_WV:
        case BH_SLOT_SH_GATE:
        case BH_SLOT_SH_UP:
            return ShardKind::ColumnSplit;
        case BH_SLOT_GDN_WO:
        case BH_SLOT_GQA_WO:
        case BH_SLOT_SH_DOWN:
            return ShardKind::RowSplit;
        case BH_SLOT_LM_HEAD:
            return ShardKind::VocabColumnSplit;
        default:
            return ShardKind::Replicated;
    }
}

static inline ShardKind vec_slot_shard_kind(int32_t vec_id) {
    switch (vec_id) {
        case BH_VEC_GDN_CONV_W:
            return ShardKind::GdnQkvSplit;
        case BH_VEC_GDN_SSM_A:
        case BH_VEC_GDN_SSM_DT:
            return ShardKind::ColumnSplit;
        default:
            return ShardKind::Replicated;
    }
}

static inline void vocab_range_for_rank(int vocab_size, int tp_rank, int tp_size, int& out_start, int& out_count) {
    if (tp_size <= 1) {
        out_start = 0;
        out_count = vocab_size;
        return;
    }
    int base = vocab_size / tp_size;
    int rem = vocab_size % tp_size;
    out_start = tp_rank * base + std::min(tp_rank, rem);
    out_count = base + ((tp_rank < rem) ? 1 : 0);
}

template <typename T>
static inline std::vector<T> slice_rows_generic(const T* src, int n_out, int n_in, int rank, int tp_size, int& out_rows) {
    int start = 0;
    vocab_range_for_rank(n_out, rank, tp_size, start, out_rows);
    std::vector<T> dst(static_cast<size_t>(out_rows) * static_cast<size_t>(n_in));
    std::memcpy(
        dst.data(),
        src + static_cast<size_t>(start) * static_cast<size_t>(n_in),
        static_cast<size_t>(out_rows) * static_cast<size_t>(n_in) * sizeof(T)
    );
    return dst;
}

template <typename T>
static inline std::vector<T> slice_cols_generic(const T* src, int n_out, int n_in, int rank, int tp_size, int& out_cols) {
    int start = 0;
    vocab_range_for_rank(n_in, rank, tp_size, start, out_cols);
    std::vector<T> dst(static_cast<size_t>(n_out) * static_cast<size_t>(out_cols));
    for (int r = 0; r < n_out; ++r) {
        std::memcpy(
            dst.data() + static_cast<size_t>(r) * static_cast<size_t>(out_cols),
            src + static_cast<size_t>(r) * static_cast<size_t>(n_in) + static_cast<size_t>(start),
            static_cast<size_t>(out_cols) * sizeof(T)
        );
    }
    return dst;
}

template <typename T>
static inline std::vector<T> slice_gdn_qkv_generic(
    const T* src,
    int n_k_heads,
    int n_v_heads,
    int gdn_head_dim,
    int n_in,
    int rank,
    int tp_size,
    int& out_rows
) {
    int k_dim = n_k_heads * gdn_head_dim;
    int v_dim = n_v_heads * gdn_head_dim;
    int k_start = 0, k_cnt = 0;
    int v_start = 0, v_cnt = 0;
    vocab_range_for_rank(k_dim, rank, tp_size, k_start, k_cnt);
    vocab_range_for_rank(v_dim, rank, tp_size, v_start, v_cnt);
    out_rows = 2 * k_cnt + v_cnt;
    std::vector<T> dst(static_cast<size_t>(out_rows) * static_cast<size_t>(n_in));
    size_t row_elems = static_cast<size_t>(n_in);
    T* wp = dst.data();
    std::memcpy(wp, src + static_cast<size_t>(k_start) * row_elems, static_cast<size_t>(k_cnt) * row_elems * sizeof(T));
    wp += static_cast<size_t>(k_cnt) * row_elems;
    std::memcpy(wp, src + static_cast<size_t>(k_dim + k_start) * row_elems, static_cast<size_t>(k_cnt) * row_elems * sizeof(T));
    wp += static_cast<size_t>(k_cnt) * row_elems;
    std::memcpy(wp, src + static_cast<size_t>(2 * k_dim + v_start) * row_elems, static_cast<size_t>(v_cnt) * row_elems * sizeof(T));
    return dst;
}

template <typename T>
static inline std::vector<T> slice_gdn_wba_generic(
    const T* src,
    int n_v_heads,
    int n_in,
    int rank,
    int tp_size,
    int& out_rows
) {
    int v_start = 0, v_cnt = 0;
    vocab_range_for_rank(n_v_heads, rank, tp_size, v_start, v_cnt);
    out_rows = 2 * v_cnt;
    std::vector<T> dst(static_cast<size_t>(out_rows) * static_cast<size_t>(n_in));
    size_t row_elems = static_cast<size_t>(n_in);
    std::memcpy(dst.data(), src + static_cast<size_t>(v_start) * row_elems, static_cast<size_t>(v_cnt) * row_elems * sizeof(T));
    std::memcpy(
        dst.data() + static_cast<size_t>(v_cnt) * row_elems,
        src + static_cast<size_t>(n_v_heads + v_start) * row_elems,
        static_cast<size_t>(v_cnt) * row_elems * sizeof(T)
    );
    return dst;
}

static inline std::vector<float> slice_dense_f32(
    int32_t slot_id,
    const float* src,
    int n_out,
    int n_in,
    const Qwen4Tp2Config& cfg,
    int& sharded_out,
    int& sharded_in
) {
    sharded_out = n_out;
    sharded_in = n_in;
    if (cfg.tp_size <= 1) {
        return std::vector<float>(src, src + static_cast<size_t>(n_out) * static_cast<size_t>(n_in));
    }
    switch (dense_slot_shard_kind(slot_id)) {
        case ShardKind::GdnQkvSplit:
            return slice_gdn_qkv_generic(src, cfg.n_k_heads, cfg.n_v_heads, cfg.gdn_head_dim, n_in, cfg.tp_rank, cfg.tp_size, sharded_out);
        case ShardKind::GdnWbaSplit:
            return slice_gdn_wba_generic(src, cfg.n_v_heads, n_in, cfg.tp_rank, cfg.tp_size, sharded_out);
        case ShardKind::ColumnSplit:
        case ShardKind::VocabColumnSplit:
            return slice_rows_generic(src, n_out, n_in, cfg.tp_rank, cfg.tp_size, sharded_out);
        case ShardKind::RowSplit:
            return slice_cols_generic(src, n_out, n_in, cfg.tp_rank, cfg.tp_size, sharded_in);
        default:
            return std::vector<float>(src, src + static_cast<size_t>(n_out) * static_cast<size_t>(n_in));
    }
}

static inline std::vector<uint16_t> slice_dense_bf16(
    int32_t slot_id,
    const uint16_t* src,
    int n_out,
    int n_in,
    const Qwen4Tp2Config& cfg,
    int& sharded_out,
    int& sharded_in
) {
    sharded_out = n_out;
    sharded_in = n_in;
    if (cfg.tp_size <= 1) {
        return std::vector<uint16_t>(src, src + static_cast<size_t>(n_out) * static_cast<size_t>(n_in));
    }
    switch (dense_slot_shard_kind(slot_id)) {
        case ShardKind::GdnQkvSplit:
            return slice_gdn_qkv_generic(src, cfg.n_k_heads, cfg.n_v_heads, cfg.gdn_head_dim, n_in, cfg.tp_rank, cfg.tp_size, sharded_out);
        case ShardKind::GdnWbaSplit:
            return slice_gdn_wba_generic(src, cfg.n_v_heads, n_in, cfg.tp_rank, cfg.tp_size, sharded_out);
        case ShardKind::ColumnSplit:
        case ShardKind::VocabColumnSplit:
            return slice_rows_generic(src, n_out, n_in, cfg.tp_rank, cfg.tp_size, sharded_out);
        case ShardKind::RowSplit:
            return slice_cols_generic(src, n_out, n_in, cfg.tp_rank, cfg.tp_size, sharded_in);
        default:
            return std::vector<uint16_t>(src, src + static_cast<size_t>(n_out) * static_cast<size_t>(n_in));
    }
}

static inline std::vector<float> slice_vec_f32(
    int32_t vec_id,
    const float* src,
    int n_elems,
    const Qwen4Tp2Config& cfg
) {
    if (cfg.tp_size <= 1) {
        return std::vector<float>(src, src + n_elems);
    }
    ShardKind sk = vec_slot_shard_kind(vec_id);
    if (sk == ShardKind::GdnQkvSplit) {
        int out_rows = 0;
        return slice_gdn_qkv_generic(src, cfg.n_k_heads, cfg.n_v_heads, cfg.gdn_head_dim, cfg.d_conv, cfg.tp_rank, cfg.tp_size, out_rows);
    }
    if (sk == ShardKind::ColumnSplit) {
        int start = 0, cnt = 0;
        vocab_range_for_rank(n_elems, cfg.tp_rank, cfg.tp_size, start, cnt);
        return std::vector<float>(src + start, src + start + cnt);
    }
    return std::vector<float>(src, src + n_elems);
}

static inline void slice_moe_expert_tp2_f32(
    const float* w_gate,
    const float* w_up,
    const float* w_down,
    int n_ff,
    int n_embd,
    int tp_rank,
    int tp_size,
    std::vector<float>& out_gate,
    std::vector<float>& out_up,
    std::vector<float>& out_down,
    int& out_ff
) {
    int ff_g = 0, ff_u = 0, ff_d = 0;
    out_gate = slice_rows_generic(w_gate, n_ff, n_embd, tp_rank, tp_size, ff_g);
    out_up = slice_rows_generic(w_up, n_ff, n_embd, tp_rank, tp_size, ff_u);
    out_down = slice_cols_generic(w_down, n_embd, n_ff, tp_rank, tp_size, ff_d);
    out_ff = ff_g;
    (void)ff_u;
    (void)ff_d;
}

static inline std::vector<Top16Candidate> extract_top16(const float* logits, int n_vocab, int vocab_offset) {
    int k = std::min(16, n_vocab);
    std::vector<Top16Candidate> top;
    top.reserve(static_cast<size_t>(k));
    for (int i = 0; i < n_vocab; ++i) {
        Top16Candidate c{logits[i], vocab_offset + i};
        if (static_cast<int>(top.size()) < k) {
            top.push_back(c);
            std::sort(top.begin(), top.end(), [](const Top16Candidate& a, const Top16Candidate& b) {
                return (a.logit != b.logit) ? (a.logit > b.logit) : (a.token_id < b.token_id);
            });
        } else if (c.logit > top.back().logit || (c.logit == top.back().logit && c.token_id < top.back().token_id)) {
            top.back() = c;
            std::sort(top.begin(), top.end(), [](const Top16Candidate& a, const Top16Candidate& b) {
                return (a.logit != b.logit) ? (a.logit > b.logit) : (a.token_id < b.token_id);
            });
        }
    }
    return top;
}

static inline std::vector<Top16Candidate> merge_top16(
    const std::vector<Top16Candidate>& r0,
    const std::vector<Top16Candidate>& r1
) {
    std::vector<Top16Candidate> all;
    all.reserve(r0.size() + r1.size());
    all.insert(all.end(), r0.begin(), r0.end());
    all.insert(all.end(), r1.begin(), r1.end());
    std::sort(all.begin(), all.end(), [](const Top16Candidate& a, const Top16Candidate& b) {
        return (a.logit != b.logit) ? (a.logit > b.logit) : (a.token_id < b.token_id);
    });
    if (all.size() > 16u) {
        all.resize(16u);
    }
    return all;
}

static inline void gemv_ref(const float* w, const float* x, float* y, int n_out, int n_in) {
    for (int r = 0; r < n_out; ++r) {
        double acc = 0.0;
        const float* wr = w + static_cast<size_t>(r) * static_cast<size_t>(n_in);
        for (int c = 0; c < n_in; ++c) {
            acc += static_cast<double>(wr[c]) * static_cast<double>(x[c]);
        }
        y[r] = static_cast<float>(acc);
    }
}

static inline float silu_ref(float x) {
    return x / (1.0f + std::exp(-x));
}

static inline float sigmoid_ref(float x) {
    return 1.0f / (1.0f + std::exp(-x));
}

static inline float softplus_ref(float x) {
    return (x > 20.0f) ? x : std::log1p(std::exp(x));
}

static inline std::vector<float> run_gdn_block_ref(
    const float* x,
    const float* wqkv,
    const float* wgate,
    const float* wba,
    const float* wo,
    const float* conv_w,
    const float* ssm_a,
    const float* ssm_dt,
    const float* ssm_norm,
    int n_embd,
    int n_k_heads,
    int n_v_heads,
    int gdn_head_dim,
    int d_conv
) {
    int k_dim = n_k_heads * gdn_head_dim;
    int v_dim = n_v_heads * gdn_head_dim;
    int conv_dim = 2 * k_dim + v_dim;
    std::vector<float> qkv(static_cast<size_t>(conv_dim), 0.0f);
    std::vector<float> z(static_cast<size_t>(v_dim), 0.0f);
    std::vector<float> ba(static_cast<size_t>(2 * n_v_heads), 0.0f);
    gemv_ref(wqkv, x, qkv.data(), conv_dim, n_embd);
    gemv_ref(wgate, x, z.data(), v_dim, n_embd);
    gemv_ref(wba, x, ba.data(), 2 * n_v_heads, n_embd);

    for (int c = 0; c < conv_dim; ++c) {
        float acc = qkv[c] * conv_w[static_cast<size_t>(c) * d_conv + (d_conv - 1)];
        qkv[c] = silu_ref(acc);
    }

    int ratio = std::max(1, n_v_heads / std::max(1, n_k_heads));
    std::vector<float> ssm_out(static_cast<size_t>(v_dim), 0.0f);
    for (int vh = 0; vh < n_v_heads; ++vh) {
        int kh = vh / ratio;
        const float* qh = qkv.data() + static_cast<size_t>(kh) * gdn_head_dim;
        const float* kh_v = qkv.data() + static_cast<size_t>(k_dim + kh * gdn_head_dim);
        const float* vh_v = qkv.data() + static_cast<size_t>(2 * k_dim + vh * gdn_head_dim);
        float decay = std::exp(ssm_a[vh] * softplus_ref(ba[n_v_heads + vh] + ssm_dt[vh]));
        float beta = sigmoid_ref(ba[vh]);
        float k_dot_q = 0.0f;
        for (int d = 0; d < gdn_head_dim; ++d) {
            k_dot_q += kh_v[d] * qh[d];
        }
        float ss = 0.0f;
        std::vector<float> o_h(static_cast<size_t>(gdn_head_dim), 0.0f);
        for (int d = 0; d < gdn_head_dim; ++d) {
            float v_val = (decay * 0.1f + beta * vh_v[d]) * (1.0f + 0.01f * k_dot_q);
            o_h[d] = v_val;
            ss += v_val * v_val;
        }
        float inv_rms = 1.0f / std::sqrt(ss / static_cast<float>(gdn_head_dim) + 1e-6f);
        for (int d = 0; d < gdn_head_dim; ++d) {
            ssm_out[static_cast<size_t>(vh) * gdn_head_dim + d] =
                o_h[d] * inv_rms * ssm_norm[d] * silu_ref(z[static_cast<size_t>(vh) * gdn_head_dim + d]);
        }
    }

    std::vector<float> out(static_cast<size_t>(n_embd), 0.0f);
    gemv_ref(wo, ssm_out.data(), out.data(), n_embd, v_dim);
    return out;
}

static inline std::vector<float> run_gqa_block_ref(
    const float* x,
    const float* wq,
    const float* wk,
    const float* wv,
    const float* wo,
    int n_embd,
    int n_head,
    int n_head_kv,
    int head_dim
) {
    int q_dim = n_head * head_dim;
    int kv_dim = n_head_kv * head_dim;
    std::vector<float> q(static_cast<size_t>(q_dim), 0.0f);
    std::vector<float> k(static_cast<size_t>(kv_dim), 0.0f);
    std::vector<float> v(static_cast<size_t>(kv_dim), 0.0f);
    gemv_ref(wq, x, q.data(), q_dim, n_embd);
    gemv_ref(wk, x, k.data(), kv_dim, n_embd);
    gemv_ref(wv, x, v.data(), kv_dim, n_embd);

    int groups = std::max(1, n_head / std::max(1, n_head_kv));
    float scale = 1.0f / std::sqrt(static_cast<float>(head_dim));
    std::vector<float> attn(static_cast<size_t>(q_dim), 0.0f);
    for (int h = 0; h < n_head; ++h) {
        int kh = h / groups;
        float dot = 0.0f;
        for (int d = 0; d < head_dim; ++d) {
            dot += q[static_cast<size_t>(h) * head_dim + d] * k[static_cast<size_t>(kh) * head_dim + d];
        }
        float w = sigmoid_ref(dot * scale);
        for (int d = 0; d < head_dim; ++d) {
            attn[static_cast<size_t>(h) * head_dim + d] = w * v[static_cast<size_t>(kh) * head_dim + d];
        }
    }

    std::vector<float> out(static_cast<size_t>(n_embd), 0.0f);
    gemv_ref(wo, attn.data(), out.data(), n_embd, q_dim);
    return out;
}

static inline std::vector<float> run_moe_swiglu_ref(
    const float* x,
    const float* w_gate,
    const float* w_up,
    const float* w_down,
    int n_embd,
    int n_ff
) {
    std::vector<float> g(static_cast<size_t>(n_ff), 0.0f);
    std::vector<float> u(static_cast<size_t>(n_ff), 0.0f);
    gemv_ref(w_gate, x, g.data(), n_ff, n_embd);
    gemv_ref(w_up, x, u.data(), n_ff, n_embd);
    for (int i = 0; i < n_ff; ++i) {
        g[i] = silu_ref(g[i]) * u[i];
    }
    std::vector<float> out(static_cast<size_t>(n_embd), 0.0f);
    gemv_ref(w_down, g.data(), out.data(), n_embd, n_ff);
    return out;
}

static inline Qwen4Tp2ParityReport verify_loopback_parity(float tol = 1e-4f) {
    Qwen4Tp2Config cfg;
    cfg.tp_size = 2;
    cfg.loopback_mode = true;
    cfg.n_embd = 64;
    cfg.n_head = 16;
    cfg.n_head_kv = 2;
    cfg.head_dim = 8;
    cfg.n_k_heads = 16;
    cfg.n_v_heads = 32;
    cfg.gdn_head_dim = 4;
    cfg.d_conv = 4;
    cfg.n_ff_exp = 64;
    cfg.vocab_size = 256;

    auto gen = [](size_t n, float freq, float amp) {
        std::vector<float> v(n);
        for (size_t i = 0; i < n; ++i) {
            v[i] = std::sin(static_cast<float>(i + 1) * freq) * amp;
        }
        return v;
    };

    auto x = gen(static_cast<size_t>(cfg.n_embd), 0.13f, 0.5f);
    int k_dim = cfg.n_k_heads * cfg.gdn_head_dim;
    int v_dim = cfg.n_v_heads * cfg.gdn_head_dim;
    int conv_dim = 2 * k_dim + v_dim;

    auto wqkv = gen(static_cast<size_t>(conv_dim) * cfg.n_embd, 0.07f, 0.2f);
    auto wgate = gen(static_cast<size_t>(v_dim) * cfg.n_embd, 0.11f, 0.2f);
    auto wba = gen(static_cast<size_t>(2 * cfg.n_v_heads) * cfg.n_embd, 0.17f, 0.2f);
    auto gdn_wo = gen(static_cast<size_t>(cfg.n_embd) * v_dim, 0.05f, 0.2f);
    auto conv_w = gen(static_cast<size_t>(conv_dim) * cfg.d_conv, 0.19f, 0.3f);
    auto ssm_a = gen(static_cast<size_t>(cfg.n_v_heads), 0.23f, -0.5f);
    auto ssm_dt = gen(static_cast<size_t>(cfg.n_v_heads), 0.29f, 0.3f);
    auto ssm_norm = gen(static_cast<size_t>(cfg.gdn_head_dim), 0.31f, 1.0f);

    auto gdn_ref = run_gdn_block_ref(
        x.data(), wqkv.data(), wgate.data(), wba.data(), gdn_wo.data(),
        conv_w.data(), ssm_a.data(), ssm_dt.data(), ssm_norm.data(),
        cfg.n_embd, cfg.n_k_heads, cfg.n_v_heads, cfg.gdn_head_dim, cfg.d_conv
    );

    std::vector<float> gdn_tp2(static_cast<size_t>(cfg.n_embd), 0.0f);
    for (int r = 0; r < 2; ++r) {
        Qwen4Tp2Config rc = cfg;
        rc.tp_rank = r;
        int so = 0, si = 0;
        auto s_wqkv = slice_dense_f32(BH_SLOT_GDN_WQKV, wqkv.data(), conv_dim, cfg.n_embd, rc, so, si);
        auto s_wgate = slice_dense_f32(BH_SLOT_GDN_WGATE, wgate.data(), v_dim, cfg.n_embd, rc, so, si);
        auto s_wba = slice_dense_f32(BH_SLOT_GDN_WBA, wba.data(), 2 * cfg.n_v_heads, cfg.n_embd, rc, so, si);
        auto s_wo = slice_dense_f32(BH_SLOT_GDN_WO, gdn_wo.data(), cfg.n_embd, v_dim, rc, so, si);
        auto s_conv = slice_vec_f32(BH_VEC_GDN_CONV_W, conv_w.data(), conv_dim * cfg.d_conv, rc);
        auto s_a = slice_vec_f32(BH_VEC_GDN_SSM_A, ssm_a.data(), cfg.n_v_heads, rc);
        auto s_dt = slice_vec_f32(BH_VEC_GDN_SSM_DT, ssm_dt.data(), cfg.n_v_heads, rc);
        auto partial = run_gdn_block_ref(
            x.data(), s_wqkv.data(), s_wgate.data(), s_wba.data(), s_wo.data(),
            s_conv.data(), s_a.data(), s_dt.data(), ssm_norm.data(),
            cfg.n_embd, cfg.n_k_heads / 2, cfg.n_v_heads / 2, cfg.gdn_head_dim, cfg.d_conv
        );
        for (int i = 0; i < cfg.n_embd; ++i) gdn_tp2[i] += partial[i];
    }

    int q_dim = cfg.n_head * cfg.head_dim;
    int kv_dim = cfg.n_head_kv * cfg.head_dim;
    auto wq = gen(static_cast<size_t>(q_dim) * cfg.n_embd, 0.03f, 0.25f);
    auto wk = gen(static_cast<size_t>(kv_dim) * cfg.n_embd, 0.09f, 0.25f);
    auto wv = gen(static_cast<size_t>(kv_dim) * cfg.n_embd, 0.15f, 0.25f);
    auto gqa_wo = gen(static_cast<size_t>(cfg.n_embd) * q_dim, 0.21f, 0.25f);
    auto gqa_ref = run_gqa_block_ref(x.data(), wq.data(), wk.data(), wv.data(), gqa_wo.data(), cfg.n_embd, cfg.n_head, cfg.n_head_kv, cfg.head_dim);

    std::vector<float> gqa_tp2(static_cast<size_t>(cfg.n_embd), 0.0f);
    for (int r = 0; r < 2; ++r) {
        Qwen4Tp2Config rc = cfg;
        rc.tp_rank = r;
        int so = 0, si = 0;
        auto s_wq = slice_dense_f32(BH_SLOT_GQA_WQ, wq.data(), q_dim, cfg.n_embd, rc, so, si);
        auto s_wk = slice_dense_f32(BH_SLOT_GQA_WK, wk.data(), kv_dim, cfg.n_embd, rc, so, si);
        auto s_wv = slice_dense_f32(BH_SLOT_GQA_WV, wv.data(), kv_dim, cfg.n_embd, rc, so, si);
        auto s_wo = slice_dense_f32(BH_SLOT_GQA_WO, gqa_wo.data(), cfg.n_embd, q_dim, rc, so, si);
        auto partial = run_gqa_block_ref(x.data(), s_wq.data(), s_wk.data(), s_wv.data(), s_wo.data(), cfg.n_embd, cfg.n_head / 2, cfg.n_head_kv / 2, cfg.head_dim);
        for (int i = 0; i < cfg.n_embd; ++i) gqa_tp2[i] += partial[i];
    }

    auto wg = gen(static_cast<size_t>(cfg.n_ff_exp) * cfg.n_embd, 0.06f, 0.25f);
    auto wu = gen(static_cast<size_t>(cfg.n_ff_exp) * cfg.n_embd, 0.12f, 0.25f);
    auto wd = gen(static_cast<size_t>(cfg.n_embd) * cfg.n_ff_exp, 0.18f, 0.25f);
    auto moe_ref = run_moe_swiglu_ref(x.data(), wg.data(), wu.data(), wd.data(), cfg.n_embd, cfg.n_ff_exp);

    std::vector<float> moe_tp2(static_cast<size_t>(cfg.n_embd), 0.0f);
    for (int r = 0; r < 2; ++r) {
        std::vector<float> sg, su, sd;
        int s_ff = 0;
        slice_moe_expert_tp2_f32(wg.data(), wu.data(), wd.data(), cfg.n_ff_exp, cfg.n_embd, r, 2, sg, su, sd, s_ff);
        auto partial = run_moe_swiglu_ref(x.data(), sg.data(), su.data(), sd.data(), cfg.n_embd, s_ff);
        for (int i = 0; i < cfg.n_embd; ++i) moe_tp2[i] += partial[i];
    }

    auto w_lm = gen(static_cast<size_t>(cfg.vocab_size) * cfg.n_embd, 0.08f, 0.35f);
    std::vector<float> logits_ref(static_cast<size_t>(cfg.vocab_size), 0.0f);
    gemv_ref(w_lm.data(), x.data(), logits_ref.data(), cfg.vocab_size, cfg.n_embd);
    auto ref_top = extract_top16(logits_ref.data(), cfg.vocab_size, 0);

    std::vector<Top16Candidate> rank_tops[2];
    for (int r = 0; r < 2; ++r) {
        Qwen4Tp2Config rc = cfg;
        rc.tp_rank = r;
        int v_start = 0, v_cnt = 0;
        vocab_range_for_rank(cfg.vocab_size, r, 2, v_start, v_cnt);
        int so = 0, si = 0;
        auto s_lm = slice_dense_f32(BH_SLOT_LM_HEAD, w_lm.data(), cfg.vocab_size, cfg.n_embd, rc, so, si);
        std::vector<float> l_part(static_cast<size_t>(so), 0.0f);
        gemv_ref(s_lm.data(), x.data(), l_part.data(), so, cfg.n_embd);
        rank_tops[r] = extract_top16(l_part.data(), so, v_start);
    }
    auto merged_top = merge_top16(rank_tops[0], rank_tops[1]);

    Qwen4Tp2ParityReport rep{};
    for (int i = 0; i < cfg.n_embd; ++i) {
        rep.gdn_max_err = std::max(rep.gdn_max_err, std::fabs(gdn_ref[i] - gdn_tp2[i]));
        rep.gqa_max_err = std::max(rep.gqa_max_err, std::fabs(gqa_ref[i] - gqa_tp2[i]));
        rep.moe_max_err = std::max(rep.moe_max_err, std::fabs(moe_ref[i] - moe_tp2[i]));
    }
    for (size_t i = 0; i < std::min(ref_top.size(), merged_top.size()); ++i) {
        rep.lm_head_max_err = std::max(rep.lm_head_max_err, std::fabs(ref_top[i].logit - merged_top[i].logit));
    }
    rep.ref_top1 = ref_top.empty() ? -1 : ref_top[0].token_id;
    rep.tp2_top1 = merged_top.empty() ? -1 : merged_top[0].token_id;
    rep.top1_match = (rep.ref_top1 == rep.tp2_top1) && (rep.ref_top1 >= 0);
    rep.passed = rep.top1_match
        && rep.gdn_max_err < tol
        && rep.gqa_max_err < tol
        && rep.moe_max_err < tol
        && rep.lm_head_max_err < tol;
    return rep;
}

}
