#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <functional>
#include <numeric>
#include <vector>

#if defined(_WIN32)
#define RAD_API __declspec(dllexport)
#else
#define RAD_API __attribute__((visibility("default")))
#endif

namespace rad_cpu {
struct Q8_1Blk {
    uint16_t d_f16;
    int16_t qsum;
    int8_t qs[32];
};
static_assert(sizeof(Q8_1Blk) == 36, "Q8_1Blk size mismatch");
void parallel_for(int total, const std::function<void(int, int)>& fn);
float dot_q4_soa_q8_1(const uint8_t* w_row, const Q8_1Blk* x_row, int nblk);
void quantize_row_q8_1(const float* x, Q8_1Blk* out, int k);

static inline float f16_to_f32(uint16_t h) {
    uint32_t sign = ((uint32_t)(h >> 15)) << 31;
    uint32_t exp = (h >> 10) & 0x1fu;
    uint32_t frac = h & 0x3ffu;
    uint32_t bits;
    if (exp == 0) {
        if (frac == 0) bits = sign;
        else {
            int e = -14;
            while ((frac & 0x400u) == 0) { frac <<= 1; --e; }
            frac &= 0x3ffu;
            bits = sign | ((uint32_t)(e + 127) << 23) | (frac << 13);
        }
    } else if (exp == 31) bits = sign | 0x7f800000u | (frac << 13);
    else bits = sign | ((exp + 112u) << 23) | (frac << 13);
    float f;
    std::memcpy(&f, &bits, 4);
    return f;
}

static inline uint16_t f32_to_f16(float x) {
    uint32_t bits;
    std::memcpy(&bits, &x, 4);
    uint16_t sign = (uint16_t)((bits >> 16) & 0x8000u);
    int exp = (int)((bits >> 23) & 0xffu) - 127;
    uint32_t frac = bits & 0x007fffffu;
    if (exp > 15) return (uint16_t)(sign | 0x7c00u);
    if (exp < -24) return sign;
    if (exp < -14) {
        uint32_t shift = (uint32_t)(-14 - exp);
        return (uint16_t)(sign | (uint16_t)((frac | 0x00800000u) >> (shift + 13)));
    }
    return (uint16_t)(sign | (uint16_t)(((exp + 15) << 10) + ((frac + 0x1000u) >> 13)));
}

static inline float bf16_to_f32(uint16_t b) {
    uint32_t bits = ((uint32_t)b) << 16;
    float f;
    std::memcpy(&f, &bits, 4);
    return f;
}

static inline size_t q4_soa_row_bytes(int nblk) {
    return (size_t)nblk * 16u + (((size_t)nblk * 2u + 15u) & ~15u);
}

static inline float silu_f(float x) { return x / (1.0f + std::exp(-x)); }
static inline float gelu_f(float x) {
    return 0.5f * x * (1.0f + std::tanh(0.7978845608f * (x + 0.044715f * x * x * x)));
}
static inline float softplus_f(float x) {
    return x > 20.0f ? x : std::log1pf(std::exp(x));
}
static inline float sigmoid_f(float x) { return 1.0f / (1.0f + std::exp(-x)); }

static void rmsnorm_row(const float* x, const float* w, float* y, int n, float eps, float offset) {
    double ss = 0.0;
    for (int i = 0; i < n; ++i) ss += (double)x[i] * (double)x[i];
    float inv = 1.0f / std::sqrt((float)(ss / (double)n) + eps);
    if (w) {
        for (int i = 0; i < n; ++i) y[i] = x[i] * inv * (w[i] + offset);
    } else {
        for (int i = 0; i < n; ++i) y[i] = x[i] * inv;
    }
}

static void rope_head(float* vec, int pos, int rope_dim, float theta, int neox) {
    int half = rope_dim / 2;
    if (neox) {
        for (int i = 0; i < half; ++i) {
            float freq = (float)pos * std::pow(theta, -2.0f * (float)i / (float)rope_dim);
            float c = std::cos(freq), s = std::sin(freq);
            float x0 = vec[i], x1 = vec[i + half];
            vec[i] = x0 * c - x1 * s;
            vec[i + half] = x0 * s + x1 * c;
        }
    } else {
        for (int i = 0; i < half; ++i) {
            float freq = (float)pos * std::pow(theta, -2.0f * (float)i / (float)rope_dim);
            float c = std::cos(freq), s = std::sin(freq);
            float x0 = vec[2 * i], x1 = vec[2 * i + 1];
            vec[2 * i] = x0 * c - x1 * s;
            vec[2 * i + 1] = x0 * s + x1 * c;
        }
    }
}

}

extern "C" {

int rad_quantize_q8_1(void*, const float*, void*, int, int);
int rad_gemm_q4_0_sudot4(void*, const uint8_t*, const void*, float*, int, int, int);
int rad_gemm_q8_0_sudot4(void*, const uint8_t*, const void*, float*, int, int, int);
int rad_gemm_f32(void*, const float*, const float*, float*, int, int, int);

RAD_API int rad_llm_embed_lookup(void*, const uint8_t* embd, const int* d_toks, float* out, int n_embd, int b, int fmt, float scale) {
    for (int t = 0; t < b; ++t) {
        int tok = d_toks[t];
        float* dst = out + (size_t)t * (size_t)n_embd;
        if (fmt == 8) {
            int nblk = n_embd >> 5;
            const uint8_t* row = embd + (size_t)tok * (size_t)nblk * 34u;
            for (int bi = 0; bi < nblk; ++bi) {
                const uint8_t* blk = row + (size_t)bi * 34u;
                float d = rad_cpu::f16_to_f32((uint16_t)blk[0] | ((uint16_t)blk[1] << 8)) * scale;
                for (int j = 0; j < 32; ++j) dst[bi * 32 + j] = d * (float)((int8_t)blk[2 + j]);
            }
        } else if (fmt == 41) {
            int nblk = n_embd >> 7;
            const uint8_t* row = embd + (size_t)tok * (size_t)nblk * 18u;
            for (int bi = 0; bi < nblk; ++bi) {
                const uint8_t* blk = row + (size_t)bi * 18u;
                float d = rad_cpu::f16_to_f32((uint16_t)blk[0] | ((uint16_t)blk[1] << 8)) * scale;
                for (int j = 0; j < 128; ++j) dst[bi * 128 + j] = (((blk[2 + (j >> 3)] >> (j & 7)) & 1u) ? d : -d);
            }
        } else if (fmt == 42) {
            int nblk = n_embd >> 6;
            const uint8_t* row = embd + (size_t)tok * (size_t)nblk * 18u;
            for (int bi = 0; bi < nblk; ++bi) {
                const uint8_t* blk = row + (size_t)bi * 18u;
                float d = rad_cpu::f16_to_f32((uint16_t)blk[0] | ((uint16_t)blk[1] << 8)) * scale;
                for (int j = 0; j < 64; ++j) {
                    int q = (int)((blk[2 + (j >> 2)] >> ((j & 3) * 2)) & 3u) - 1;
                    dst[bi * 64 + j] = d * (float)q;
                }
            }
        } else if (fmt == 30) {
            const uint16_t* row = reinterpret_cast<const uint16_t*>(embd) + (size_t)tok * (size_t)n_embd;
            for (int i = 0; i < n_embd; ++i) dst[i] = rad_cpu::bf16_to_f32(row[i]) * scale;
        } else {
            const float* row = reinterpret_cast<const float*>(embd) + (size_t)tok * (size_t)n_embd;
            for (int i = 0; i < n_embd; ++i) dst[i] = row[i] * scale;
        }
    }
    return 0;
}

RAD_API int rad_llm_rmsnorm(void*, const float* x, const float* w, float* y, int n, int b, float eps, float offset) {
    rad_cpu::parallel_for(b, [&](int t0, int t1) {
        for (int t = t0; t < t1; ++t) {
            rad_cpu::rmsnorm_row(x + (size_t)t * n, w, y + (size_t)t * n, n, eps, offset);
        }
    });
    return 0;
}

RAD_API int rad_llm_add_bias(void*, float* y, const float* bias, int n, int b) {
    for (int t = 0; t < b; ++t) {
        float* yt = y + (size_t)t * n;
        for (int i = 0; i < n; ++i) yt[i] += bias[i];
    }
    return 0;
}

RAD_API int rad_llm_res_add_batch(void*, float* x, const float* delta, int n, int b) {
    size_t tot = (size_t)n * (size_t)b;
    for (size_t i = 0; i < tot; ++i) x[i] += delta[i];
    return 0;
}

RAD_API int rad_llm_scale_add(void*, float* dst, const float* src, float scale, int n, int b) {
    size_t tot = (size_t)n * (size_t)b;
    for (size_t i = 0; i < tot; ++i) dst[i] += src[i] * scale;
    return 0;
}

RAD_API int rad_llm_post_res_rmsnorm_q8(void* s, float* cur, const float* delta, const float* post_w, const float* norm_w, float* norm_out, void* q8_out, int n, int b, float eps, float offset, int write_q8) {
    int want_q8 = (write_q8 & 1) != 0 ? 1 : 0;
    float peps = ((write_q8 & 2) != 0) ? 1e-8f : eps;
    std::vector<float> tmp((size_t)n);
    std::vector<float> out_scratch(norm_out ? 0 : (size_t)n * (size_t)b);
    float* out_base = norm_out ? norm_out : out_scratch.data();
    for (int t = 0; t < b; ++t) {
        float* c = cur + (size_t)t * n;
        if (delta) {
            const float* d = delta + (size_t)t * n;
            if (post_w) {
                rad_cpu::rmsnorm_row(d, post_w, tmp.data(), n, peps, offset);
                for (int i = 0; i < n; ++i) c[i] += tmp[i];
            } else {
                for (int i = 0; i < n; ++i) c[i] += d[i];
            }
        }
        rad_cpu::rmsnorm_row(c, norm_w, out_base + (size_t)t * n, n, eps, offset);
    }
    if (want_q8 && q8_out) rad_quantize_q8_1(s, out_base, q8_out, n, b);
    return 0;
}

RAD_API int rad_llm_act_mul_q8(void* s, const float* gate, const float* up, float* out_f32, void* out_q8, int n, int b, int act_kind, int write_q8) {
    size_t tot = (size_t)n * (size_t)b;
    for (size_t i = 0; i < tot; ++i) {
        float g = gate[i];
        float u = up[i];
        if (act_kind == 3) {
            float gc = std::min(g, 10.0f);
            float uc = std::max(-10.0f, std::min(u, 10.0f));
            out_f32[i] = rad_cpu::silu_f(gc) * uc;
        } else {
            float a = (act_kind == 1) ? rad_cpu::gelu_f(g) : rad_cpu::silu_f(g);
            out_f32[i] = a * u;
        }
    }
    if (write_q8 && out_q8) rad_quantize_q8_1(s, out_f32, out_q8, n, b);
    return 0;
}

RAD_API int rad_llm_qk_norm_rope_kv(void*, float* q, float* k, const float* v, const float* q_norm_w, const float* k_norm_w, uint16_t* kc, uint16_t* vc, const int* d_pos, const int* d_kv_pos, int b, int n_head, int n_head_kv, int dh, int rope_dim, int max_ctx, float rope_theta, float eps, int neox, float norm_offset, int store_kv) {
    for (int t = 0; t < b; ++t) {
        int pos = d_pos[t];
        int kvp = d_kv_pos ? d_kv_pos[t] : pos;
        for (int h = 0; h < n_head; ++h) {
            float* qh = q + ((size_t)t * n_head + h) * dh;
            if (q_norm_w) rad_cpu::rmsnorm_row(qh, q_norm_w, qh, dh, eps, norm_offset);
            if (rope_dim > 0) rad_cpu::rope_head(qh, pos, rope_dim, rope_theta, neox);
        }
        for (int h = 0; h < n_head_kv; ++h) {
            float* kh = k + ((size_t)t * n_head_kv + h) * dh;
            if (k_norm_w) rad_cpu::rmsnorm_row(kh, k_norm_w, kh, dh, eps, norm_offset);
            if (rope_dim > 0) rad_cpu::rope_head(kh, pos, rope_dim, rope_theta, neox);
            if (store_kv && kc && vc && kvp >= 0 && kvp < max_ctx) {
                const float* vh = v + ((size_t)t * n_head_kv + h) * dh;
                uint16_t* kdst = kc + ((size_t)h * max_ctx + kvp) * dh;
                uint16_t* vdst = vc + ((size_t)h * max_ctx + kvp) * dh;
                for (int d = 0; d < dh; ++d) {
                    kdst[d] = rad_cpu::f32_to_f16(kh[d]);
                    vdst[d] = rad_cpu::f32_to_f16(vh[d]);
                }
            }
        }
    }
    return 0;
}

static void gqa_token_f16(const float* q_t, const uint16_t* kc, const uint16_t* vc, float* out_t, int p_start, int p_end, int n_head, int n_head_kv, int dh, int max_ctx, float softcap) {
    int group = n_head / n_head_kv;
    float scale = 1.0f / std::sqrt((float)dh);
    int len = p_end - p_start;
    if (len <= 0) {
        std::memset(out_t, 0, (size_t)n_head * dh * sizeof(float));
        return;
    }
    rad_cpu::parallel_for(n_head, [&](int h0, int h1) {
        std::vector<float> scores((size_t)len);
        for (int h = h0; h < h1; ++h) {
            int kv_h = h / group;
            const float* qh = q_t + (size_t)h * dh;
            float* oh = out_t + (size_t)h * dh;
            float max_s = -1e30f;
            for (int i = 0; i < len; ++i) {
                const uint16_t* kp = kc + ((size_t)kv_h * max_ctx + (p_start + i)) * dh;
                float s = 0.0f;
                for (int d = 0; d < dh; ++d) s += qh[d] * rad_cpu::f16_to_f32(kp[d]);
                s *= scale;
                if (softcap > 0.0f) s = softcap * std::tanh(s / softcap);
                scores[i] = s;
                if (s > max_s) max_s = s;
            }
            float sum_e = 0.0f;
            for (int i = 0; i < len; ++i) {
                scores[i] = std::exp(scores[i] - max_s);
                sum_e += scores[i];
            }
            float inv = sum_e > 0.0f ? (1.0f / sum_e) : 0.0f;
            std::memset(oh, 0, (size_t)dh * sizeof(float));
            for (int i = 0; i < len; ++i) {
                float w = scores[i] * inv;
                const uint16_t* vp = vc + ((size_t)kv_h * max_ctx + (p_start + i)) * dh;
                for (int d = 0; d < dh; ++d) oh[d] += w * rad_cpu::f16_to_f32(vp[d]);
            }
        }
    });
}

RAD_API int rad_llm_gqa_decode(void*, const float* q, const uint16_t* kc, const uint16_t* vc, float* out, int seq_len, int n_head, int n_head_kv, int dh, int max_ctx, int swa_window, float softcap) {
    int p_start = (swa_window > 0 && seq_len > swa_window) ? (seq_len - swa_window) : 0;
    gqa_token_f16(q, kc, vc, out, p_start, seq_len, n_head, n_head_kv, dh, max_ctx, softcap);
    return 0;
}

RAD_API int rad_llm_gqa_decode_dpos(void* s, const float* q, const uint16_t* kc, const uint16_t* vc, float* out, const int* d_pos, int n_head, int n_head_kv, int dh, int max_ctx, int swa_window, float softcap) {
    return rad_llm_gqa_decode(s, q, kc, vc, out, d_pos[0] + 1, n_head, n_head_kv, dh, max_ctx, swa_window, softcap);
}

RAD_API int rad_llm_gqa_prefill(void*, const float* q, const uint16_t* kc, const uint16_t* vc, const int*, float* out, int pos0, int b, int n_head, int n_head_kv, int dh, int max_ctx, int swa_window, float softcap, int) {
    for (int t = 0; t < b; ++t) {
        int seq_len = pos0 + t + 1;
        int p_start = (swa_window > 0 && seq_len > swa_window) ? (seq_len - swa_window) : 0;
        gqa_token_f16(q + (size_t)t * n_head * dh, kc, vc, out + (size_t)t * n_head * dh, p_start, seq_len, n_head, n_head_kv, dh, max_ctx, softcap);
    }
    return 0;
}

RAD_API int rad_llm_qkv_b1(void* s, const uint8_t* wq, const uint8_t* wk, const uint8_t* wv, const void* xq, float* q, float* k, float* v, int n_q, int n_kv, int k_dim) {
    rad_gemm_q4_0_sudot4(s, wq, xq, q, n_q, k_dim, 1);
    rad_gemm_q4_0_sudot4(s, wk, xq, k, n_kv, k_dim, 1);
    rad_gemm_q4_0_sudot4(s, wv, xq, v, n_kv, k_dim, 1);
    return 0;
}

RAD_API int rad_llm_qkv_q4_b4(void* s, const uint8_t* wq, const uint8_t* wk, const uint8_t* wv, const void* xq, float* q, float* k, float* v, int n_q, int n_kv, int k_dim, int b) {
    rad_gemm_q4_0_sudot4(s, wq, xq, q, n_q, k_dim, b);
    rad_gemm_q4_0_sudot4(s, wk, xq, k, n_kv, k_dim, b);
    rad_gemm_q4_0_sudot4(s, wv, xq, v, n_kv, k_dim, b);
    return 0;
}

RAD_API int rad_llm_pair_q4_b14(void* s, const uint8_t* wa, const uint8_t* wb, const void* xq, float* ya, float* yb, int n_a, int n_b, int k, int b) {
    rad_gemm_q4_0_sudot4(s, wa, xq, ya, n_a, k, b);
    rad_gemm_q4_0_sudot4(s, wb, xq, yb, n_b, k, b);
    return 0;
}

RAD_API int rad_llm_gu_act_q4_b4(void* s, const uint8_t* w_gate, const uint8_t* w_up, const void* xq, void* act_q8, int n_ff, int k_dim, int b, int act_kind) {
    std::vector<float> g((size_t)b * n_ff), u((size_t)b * n_ff), a((size_t)b * n_ff);
    rad_gemm_q4_0_sudot4(s, w_gate, xq, g.data(), n_ff, k_dim, b);
    rad_gemm_q4_0_sudot4(s, w_up, xq, u.data(), n_ff, k_dim, b);
    return rad_llm_act_mul_q8(s, g.data(), u.data(), a.data(), act_q8, n_ff, b, act_kind, 1);
}

RAD_API int rad_llm_gemv_f16_pair_b1(void* s, const float* wa, const float* wb, const float* x, float* ya, float* yb, int n_a, int n_b, int k) {
    rad_gemm_f32(s, wa, x, ya, n_a, k, 1);
    rad_gemm_f32(s, wb, x, yb, n_b, k, 1);
    return 0;
}

RAD_API int rad_llm_gemv_f16_pair_b4(void* s, const float* wa, const float* wb, const float* x, float* ya, float* yb, int n_a, int n_b, int k, int b) {
    rad_gemm_f32(s, wa, x, ya, n_a, k, b);
    rad_gemm_f32(s, wb, x, yb, n_b, k, b);
    return 0;
}

RAD_API int rad_llm_gdn_conv_silu(void*, const float* qkv, const float* conv_w, float* conv_state, float* qkv_out, int conv_dim, int d_conv, int b) {
    int hist = d_conv - 1;
    std::vector<float> tmp(hist > 0 ? hist : 1);
    rad_cpu::parallel_for(conv_dim, [&](int c0, int c1) {
        std::vector<float> local_tmp(hist > 0 ? hist : 1);
        for (int c = c0; c < c1; ++c) {
            const float* wc = conv_w + (size_t)c * d_conv;
            for (int t = 0; t < b; ++t) {
                float acc = 0.0f;
                for (int tap = 0; tap < d_conv; ++tap) {
                    int st = t - hist + tap;
                    float v = (st < 0)
                        ? conv_state[(size_t)(st + hist) * conv_dim + c]
                        : qkv[(size_t)st * conv_dim + c];
                    acc += v * wc[tap];
                }
                qkv_out[(size_t)t * conv_dim + c] = rad_cpu::silu_f(acc);
            }
            for (int tap = 0; tap < hist; ++tap) {
                int st = b - hist + tap;
                local_tmp[tap] = (st < 0)
                    ? conv_state[(size_t)(st + hist) * conv_dim + c]
                    : qkv[(size_t)st * conv_dim + c];
            }
            for (int tap = 0; tap < hist; ++tap) {
                conv_state[(size_t)tap * conv_dim + c] = local_tmp[tap];
            }
        }
    });
    return 0;
}

RAD_API int rad_llm_gdn_recur_norm_gate(void*, const float* qkv_conv, const float* z, const float* alpha, const float* beta, const float* ssm_a, const float* ssm_dt, const float* ssm_norm, float* ssm_state, float* out, int n_k_heads, int n_v_heads, int head_dim, int b, float eps) {
    bool v_grouped = n_k_heads < 0;
    if (n_k_heads < 0) n_k_heads = -n_k_heads;
    if (n_v_heads < 0) n_v_heads = -n_v_heads;
    int k_dim = n_k_heads * head_dim;
    int v_dim = n_v_heads * head_dim;
    int qkv_dim = k_dim * 2 + v_dim;
    int rep = n_v_heads / std::max(n_k_heads, 1);
    float q_scale = 1.0f / std::sqrt((float)head_dim);
    const char* f16_env = std::getenv("RAD_GDN_STATE_F16");
    bool state_f16 = (head_dim == 128) && (!f16_env || std::strcmp(f16_env, "0") != 0);
    uint16_t* ssm_f16 = reinterpret_cast<uint16_t*>(ssm_state);
    float abs_eps = std::fabs(eps);
    rad_cpu::parallel_for(n_v_heads, [&](int h0, int h1) {
        std::vector<float> qn(head_dim), kn(head_dim), yv(head_dim);
        std::vector<float> S_local((size_t)head_dim * head_dim);
        for (int vh = h0; vh < h1; ++vh) {
            int kh = v_grouped ? (vh / rep) : (vh % std::max(n_k_heads, 1));
            float* S = S_local.data();
            if (state_f16) {
                const uint16_t* src16 = ssm_f16 + (size_t)vh * head_dim * head_dim;
                for (size_t idx = 0; idx < (size_t)head_dim * head_dim; ++idx) S[idx] = rad_cpu::f16_to_f32(src16[idx]);
            } else {
                std::memcpy(S, ssm_state + (size_t)vh * head_dim * head_dim, (size_t)head_dim * head_dim * sizeof(float));
            }
            for (int t = 0; t < b; ++t) {
                const float* row = qkv_conv + (size_t)t * qkv_dim;
                const float* qh = row + (size_t)kh * head_dim;
                const float* khp = row + k_dim + (size_t)kh * head_dim;
                const float* vhp = row + k_dim * 2 + (size_t)vh * head_dim;
                const float* zh = z + (size_t)t * v_dim + (size_t)vh * head_dim;
                float a_val = alpha[(size_t)t * n_v_heads + vh];
                float b_val = beta[(size_t)t * n_v_heads + vh];
                double qss = 0.0, kss = 0.0;
                for (int d = 0; d < head_dim; ++d) {
                    qss += (double)qh[d] * qh[d];
                    kss += (double)khp[d] * khp[d];
                }
                float qinv = q_scale / std::sqrt((float)qss + 1e-6f);
                float kinv = 1.0f / std::sqrt((float)kss + 1e-6f);
                for (int d = 0; d < head_dim; ++d) {
                    qn[d] = qh[d] * qinv;
                    kn[d] = khp[d] * kinv;
                }
                float g = std::exp(ssm_a[vh] * rad_cpu::softplus_f(a_val + ssm_dt[vh]));
                float bet = rad_cpu::sigmoid_f(b_val);
                for (int i = 0; i < head_dim; ++i) {
                    float* Sr = S + (size_t)i * head_dim;
                    float pred = 0.0f;
                    for (int j = 0; j < head_dim; ++j) {
                        Sr[j] *= g;
                        pred += Sr[j] * kn[j];
                    }
                    float delta = bet * (vhp[i] - pred);
                    float y = 0.0f;
                    for (int j = 0; j < head_dim; ++j) {
                        Sr[j] += delta * kn[j];
                        y += Sr[j] * qn[j];
                    }
                    yv[i] = y;
                }
                float* oh = out + (size_t)t * v_dim + (size_t)vh * head_dim;
                rad_cpu::rmsnorm_row(yv.data(), ssm_norm, oh, head_dim, abs_eps, 0.0f);
                if (eps < 0.0f) {
                    for (int d = 0; d < head_dim; ++d) oh[d] *= rad_cpu::sigmoid_f(zh[d]);
                } else {
                    for (int d = 0; d < head_dim; ++d) oh[d] *= rad_cpu::silu_f(zh[d]);
                }
            }
            if (state_f16) {
                uint16_t* dst16 = ssm_f16 + (size_t)vh * head_dim * head_dim;
                for (size_t idx = 0; idx < (size_t)head_dim * head_dim; ++idx) dst16[idx] = rad_cpu::f32_to_f16(S[idx]);
            } else {
                std::memcpy(ssm_state + (size_t)vh * head_dim * head_dim, S, (size_t)head_dim * head_dim * sizeof(float));
            }
        }
    });
    return 0;
}

RAD_API int rad_llm_hc_init(void*, const float* x_in, float* streams, int n_embd, int hc_mult, int b) {
    for (int t = 0; t < b; ++t) {
        const float* x = x_in + (size_t)t * n_embd;
        for (int m = 0; m < hc_mult; ++m) {
            std::memcpy(streams + ((size_t)t * hc_mult + m) * n_embd, x, (size_t)n_embd * sizeof(float));
        }
    }
    return 0;
}

RAD_API int rad_llm_hc_group_rmsnorm(void*, const float* streams, const float* w_norm, float* norm_buf, int n_embd, int hc_mult, int b, float eps) {
    int hc_dim = n_embd * hc_mult;
    for (int t = 0; t < b; ++t) {
        for (int m = 0; m < hc_mult; ++m) {
            const float* sr = streams + ((size_t)t * hc_mult + m) * n_embd;
            const float* wr = w_norm + (size_t)m * n_embd;
            float* nr = norm_buf + (size_t)t * hc_dim + (size_t)m * n_embd;
            rad_cpu::rmsnorm_row(sr, wr, nr, n_embd, eps, 0.0f);
        }
    }
    return 0;
}

RAD_API int rad_llm_hc_group_rmsnorm_q8(void* s, const float* streams, const float* w_norm, float* norm_buf, void* q8_out, int n_embd, int hc_mult, int b, float eps, int write_q8) {
    rad_llm_hc_group_rmsnorm(s, streams, w_norm, norm_buf, n_embd, hc_mult, b, eps);
    if (write_q8 && q8_out) rad_quantize_q8_1(s, norm_buf, q8_out, n_embd * hc_mult, b);
    return 0;
}

RAD_API int rad_llm_hc_scale_silu(void*, float* x, float scale, int n) {
    for (int i = 0; i < n; ++i) x[i] = rad_cpu::silu_f(x[i] * scale);
    return 0;
}

RAD_API int rad_llm_hc_scale_silu_inject_q8(void* s, const float* low_in, float* low_out, float* inject_g, void* q8_out, int low_stride, int low_rank, int hc_mult, int b, int write_q8) {
    float inv_hc = 1.0f / (float)hc_mult;
    for (int t = 0; t < b; ++t) {
        const float* li = low_in + (size_t)t * low_stride;
        float* lo = low_out + (size_t)t * low_rank;
        for (int i = 0; i < low_rank; ++i) lo[i] = rad_cpu::silu_f(li[i] * inv_hc);
        if (inject_g) {
            float* ig = inject_g + (size_t)t * hc_mult;
            for (int m = 0; m < hc_mult; ++m) ig[m] = 2.0f * rad_cpu::sigmoid_f(li[low_rank + m] * inv_hc);
        }
    }
    if (write_q8 && q8_out) rad_quantize_q8_1(s, low_out, q8_out, low_rank, b);
    return 0;
}

RAD_API int rad_llm_hc_mean_collapse(void*, const float* src, const float* gate, float* dst, int n_embd, int hc_mult, int b) {
    float inv_m = 1.0f / (float)hc_mult;
    int hc_dim = n_embd * hc_mult;
    for (int t = 0; t < b; ++t) {
        const float* st = src + (size_t)t * hc_dim;
        const float* gt = gate ? (gate + (size_t)t * hc_dim) : nullptr;
        float* dt = dst + (size_t)t * n_embd;
        for (int i = 0; i < n_embd; ++i) {
            float acc = 0.0f;
            for (int m = 0; m < hc_mult; ++m) {
                float v = st[m * n_embd + i];
                if (gt) v *= rad_cpu::sigmoid_f(gt[m * n_embd + i]);
                acc += v;
            }
            dt[i] = acc * inv_m;
        }
    }
    return 0;
}

RAD_API int rad_llm_hc_mean_collapse_q8(void* s, const float* src, const float* gate, float* dst, void* q8_out, int n_embd, int hc_mult, int b, int write_q8) {
    rad_llm_hc_mean_collapse(s, src, gate, dst, n_embd, hc_mult, b);
    if (write_q8 && q8_out) rad_quantize_q8_1(s, dst, q8_out, n_embd, b);
    return 0;
}

RAD_API int rad_llm_hc_inject_scalars(void*, float* streams, const float* delta, const float* inject_g, int n_embd, int hc_mult, int b) {
    for (int t = 0; t < b; ++t) {
        const float* dt = delta + (size_t)t * n_embd;
        const float* ig = inject_g + (size_t)t * hc_mult;
        for (int m = 0; m < hc_mult; ++m) {
            float g = ig[m];
            float* sr = streams + ((size_t)t * hc_mult + m) * n_embd;
            for (int i = 0; i < n_embd; ++i) sr[i] += g * dt[i];
        }
    }
    return 0;
}

RAD_API int rad_llm_hc_inject(void* s, float* streams, const float* norm_buf, const float* delta, const float* inject_w, int n_embd, int hc_mult, int b) {
    std::vector<float> ig((size_t)b * hc_mult, 1.0f);
    if (inject_w) {
        rad_gemm_f32(s, inject_w, norm_buf, ig.data(), hc_mult, n_embd * hc_mult, b);
        float inv_hc = 1.0f / (float)hc_mult;
        for (float& v : ig) v = 2.0f * rad_cpu::sigmoid_f(v * inv_hc);
    }
    return rad_llm_hc_inject_scalars(s, streams, delta, ig.data(), n_embd, hc_mult, b);
}

RAD_API int rad_llm_hc_inject_group_rmsnorm_q8(void* s, float* streams, const float* delta, const float* inject_g, const float* w_norm, float* norm_buf, void* q8_out, int n_embd, int hc_mult, int b, float eps, int write_q8) {
    rad_llm_hc_inject_scalars(s, streams, delta, inject_g, n_embd, hc_mult, b);
    return rad_llm_hc_group_rmsnorm_q8(s, streams, w_norm, norm_buf, q8_out, n_embd, hc_mult, b, eps, write_q8);
}

RAD_API int rad_llm_shared_gate(void*, const float* norm_buf, const float* gate_w, float* proj_out, int n_embd, int b) {
    for (int t = 0; t < b; ++t) {
        const float* nt = norm_buf + (size_t)t * n_embd;
        float dot = 0.0f;
        for (int i = 0; i < n_embd; ++i) dot += nt[i] * gate_w[i];
        float g = rad_cpu::sigmoid_f(dot);
        float* po = proj_out + (size_t)t * n_embd;
        for (int i = 0; i < n_embd; ++i) po[i] *= g;
    }
    return 0;
}

RAD_API int rad_llm_shared_gate_res_hc_inject(void* s, const float* norm_buf, const float* gate_w, const float* sh_out, const float* moe_accum, float* streams, const float* inject_g, int n_embd, int hc_mult, int b) {
    std::vector<float> delta((size_t)b * n_embd);
    for (int t = 0; t < b; ++t) {
        const float* nt = norm_buf + (size_t)t * n_embd;
        float dot = 0.0f;
        if (gate_w) {
            for (int i = 0; i < n_embd; ++i) dot += nt[i] * gate_w[i];
        }
        float g = gate_w ? rad_cpu::sigmoid_f(dot) : 1.0f;
        for (int i = 0; i < n_embd; ++i) {
            delta[(size_t)t * n_embd + i] = moe_accum[(size_t)t * n_embd + i] + g * sh_out[(size_t)t * n_embd + i];
        }
    }
    return rad_llm_hc_inject_scalars(s, streams, delta.data(), inject_g, n_embd, hc_mult, b);
}

RAD_API int rad_llm_shared_gate_res_hc_inject_group_rmsnorm_q8(void* s, const float* norm_in, const float* gate_w, const float* sh_out, const float* moe_accum, float* streams, const float* inject_g, const float* w_next, float* next_norm_buf, void* q8_out, int n_embd, int hc_mult, int b, float eps, int write_q8) {
    rad_llm_shared_gate_res_hc_inject(s, norm_in, gate_w, sh_out, moe_accum, streams, inject_g, n_embd, hc_mult, b);
    return rad_llm_hc_group_rmsnorm_q8(s, streams, w_next, next_norm_buf, q8_out, n_embd, hc_mult, b, eps, write_q8);
}

RAD_API int rad_llm_hc_down_silu_inject_q4(void* s, const uint8_t* w_down, const void* xq, void* q8_out, float* inject_g, int n_out, int low_rank, int k_dim, int hc_mult, int b, int fused_inject) {
    bool is_q8 = hc_mult < 0;
    int hm = is_q8 ? -hc_mult : hc_mult;
    std::vector<float> low_raw((size_t)b * n_out);
    if (is_q8) {
        rad_gemm_q8_0_sudot4(s, w_down, xq, low_raw.data(), n_out, k_dim, b);
    } else {
        rad_gemm_q4_0_sudot4(s, w_down, xq, low_raw.data(), n_out, k_dim, b);
    }
    std::vector<float> low_act((size_t)b * low_rank);
    return rad_llm_hc_scale_silu_inject_q8(s, low_raw.data(), low_act.data(), fused_inject ? inject_g : nullptr, q8_out, n_out, low_rank, hm, b, 1);
}

RAD_API int rad_llm_hc_up_collapse_q4(void* s, const uint8_t* w_up, const void* xq, const float* norm_buf, float* dst, void* q8_out, int n_embd, int low_rank, int hc_mult, int b, int write_q8) {
    int hc_dim = n_embd * hc_mult;
    std::vector<float> mix((size_t)b * hc_dim);
    rad_gemm_q4_0_sudot4(s, w_up, xq, mix.data(), hc_dim, low_rank, b);
    return rad_llm_hc_mean_collapse_q8(s, norm_buf, mix.data(), dst, q8_out, n_embd, hc_mult, b, write_q8);
}

RAD_API int rad_llm_hc_streams_bf16(void*, float*, int, int) { return 1; }

RAD_API int rad_llm_moe_route_topk(void*, const float* logits, const float* bias, int* d_itop, float* d_wtop, int n_exp, int topk, int b, int use_sigmoid, int norm_topk, float scale) {
    std::vector<float> probs(n_exp);
    std::vector<int> idx(n_exp);
    for (int t = 0; t < b; ++t) {
        const float* lt = logits + (size_t)t * n_exp;
        if (use_sigmoid == 2) {
            for (int e = 0; e < n_exp; ++e) {
                float v = lt[e];
                float sp = (v > 20.0f) ? v : std::log1p(std::exp(v));
                probs[e] = std::sqrt(std::max(sp, 0.0f));
            }
        } else if (use_sigmoid) {
            for (int e = 0; e < n_exp; ++e) probs[e] = rad_cpu::sigmoid_f(lt[e]);
        } else {
            float mx = lt[0];
            for (int e = 1; e < n_exp; ++e) if (lt[e] > mx) mx = lt[e];
            float se = 0.0f;
            for (int e = 0; e < n_exp; ++e) { probs[e] = std::exp(lt[e] - mx); se += probs[e]; }
            float inv = se > 0.0f ? (1.0f / se) : 0.0f;
            for (int e = 0; e < n_exp; ++e) probs[e] *= inv;
        }
        std::iota(idx.begin(), idx.end(), 0);
        std::partial_sort(idx.begin(), idx.begin() + topk, idx.end(), [&](int a, int c) {
            float va = probs[a] + (bias ? bias[a] : 0.0f);
            float vc = probs[c] + (bias ? bias[c] : 0.0f);
            return va > vc;
        });
        float wsum = 0.0f;
        for (int k = 0; k < topk; ++k) {
            d_itop[t * topk + k] = idx[k];
            d_wtop[t * topk + k] = probs[idx[k]];
            wsum += probs[idx[k]];
        }
        if (norm_topk && wsum > 0.0f) {
            for (int k = 0; k < topk; ++k) d_wtop[t * topk + k] = (d_wtop[t * topk + k] / wsum) * scale;
        } else if (scale != 1.0f) {
            for (int k = 0; k < topk; ++k) d_wtop[t * topk + k] *= scale;
        }
    }
    return 0;
}

RAD_API int rad_llm_moe_nvfp4_supported() { return 0; }
RAD_API int rad_llm_moe_route_and_group(
    void* s, const float* logits,
    int* d_itop, float* d_wtop,
    int* d_act_exps, int* d_exp_offsets, int* d_exp_pairs, int* d_n_act,
    int n_exp, int topk, int b, float scale)
{
    if (b < 1 || n_exp < 1 || topk < 1) return 1;
    int rc = rad_llm_moe_route_topk(s, logits, nullptr, d_itop, d_wtop, n_exp, topk, b, 0, 1, scale);
    if (rc != 0) return rc;
    std::vector<int> cnt((size_t)n_exp, 0);
    int total_pairs = b * topk;
    for (int i = 0; i < total_pairs; ++i) {
        int e = d_itop[i];
        if (e >= 0 && e < n_exp) cnt[e] += 1;
    }
    int n_act = 0;
    int off = 0;
    std::vector<int> pos((size_t)n_exp, 0);
    for (int e = 0; e < n_exp; ++e) {
        if (cnt[e] > 0) {
            d_act_exps[n_act] = e;
            d_exp_offsets[n_act] = off;
            pos[e] = off;
            off += cnt[e];
            n_act += 1;
        }
    }
    d_exp_offsets[n_act] = off;
    d_n_act[0] = n_act;
    for (int i = 0; i < total_pairs; ++i) {
        int e = d_itop[i];
        if (e >= 0 && e < n_exp) {
            d_exp_pairs[pos[e]++] = i;
        }
    }
    return 0;
}
RAD_API int rad_llm_moe_iq_supported() { return 0; }
RAD_API int rad_llm_moe_iq_init_tables(const uint64_t*, const uint64_t*, const uint64_t*, const uint32_t*, const uint32_t*, const uint16_t*, const uint8_t*, const int8_t*) { return 1; }
RAD_API int rad_llm_moe_gu_act_iq(void*, const uint8_t*, const uint8_t*, const float*, const int*, void*, int, int, int, int, int, int, int) { return 1; }
RAD_API int rad_llm_moe_dn_iq(void*, const uint8_t*, const void*, const int*, const float*, float*, int, int, int, int, int) { return 1; }
RAD_API int rad_llm_moe_gu_act_grouped_iq(void*, const uint8_t*, const uint8_t*, const float*, const int*, const int*, const int*, const int*, void*, int, int, int, int, int, int, int, int) { return 1; }
RAD_API int rad_llm_moe_dn_grouped_iq(void*, const uint8_t*, const void*, const float*, const int*, const int*, const int*, const int*, float*, int, int, int, int, int, int) { return 1; }
namespace {

inline int8_t cpu_exl3_i8_decode_state(uint32_t s) {
    uint32_t x = (s & 0xFFFFu) * 0x00DCD12Du;
    uint32_t sum = (x & 0xFFu) + ((x >> 8) & 0xFFu) + ((x >> 16) & 0xFFu) + ((x >> 24) & 0xFFu) + 515u;
    return (int8_t)((sum >> 2) & 0xFFu);
}

inline void cpu_fwht128(float* v) {
    for (int len = 1; len < 128; len <<= 1) {
        for (int i = 0; i < 128; i += (len << 1)) {
            for (int j = 0; j < len; ++j) {
                float a = v[i + j];
                float b = v[i + j + len];
                v[i + j] = a + b;
                v[i + j + len] = a - b;
            }
        }
    }
    const float inv = 1.0f / 11.313708498984761f;
    for (int i = 0; i < 128; ++i) v[i] *= inv;
}

inline void cpu_exl3_i8_decode_tile_16x16(const uint32_t* tw, int bits, float out16x16[256]) {
    const float step = 4.0f * 887.0f / 131072.0f;
    uint32_t nbits = 256u * (uint32_t)bits;
    uint32_t nwords = 8u * (uint32_t)bits;
    for (uint32_t t = 0; t < 256u; ++t) {
        uint32_t p0 = ((t + 1u) * (uint32_t)bits + nbits - 16u) % nbits;
        uint32_t wi = p0 >> 5;
        uint32_t wi1 = (wi + 1u >= nwords) ? 0u : (wi + 1u);
        uint32_t bit = p0 & 31u;
        uint32_t hi = tw[wi];
        uint32_t lo = tw[wi1];
        uint32_t st = (bit <= 16u) ? ((hi >> (16u - bit)) & 0xFFFFu)
                                   : (((hi << (bit - 16u)) | (lo >> (48u - bit))) & 0xFFFFu);
        out16x16[t] = (float)cpu_exl3_i8_decode_state(st) * step;
    }
}

inline void cpu_exl3_i8_gemm_one(const uint8_t* w_packed, const float* x_f32, float* y_f32, int n_out, int k_dim, int b_cnt, int bits) {
    int k_tiles = k_dim >> 4;
    int n_tiles = n_out >> 4;
    size_t tile_words = (size_t)bits * 8u;
    size_t tr_bytes = (size_t)k_tiles * (size_t)n_tiles * (size_t)bits * 32u;
    const uint16_t* suh = reinterpret_cast<const uint16_t*>(w_packed + tr_bytes);
    const uint16_t* svh = suh + k_dim;
    const uint32_t* trellis = reinterpret_cast<const uint32_t*>(w_packed);

    std::vector<float> x_rot((size_t)b_cnt * k_dim);
    for (int t = 0; t < b_cnt; ++t) {
        const float* xr = x_f32 + (size_t)t * k_dim;
        float* xo = x_rot.data() + (size_t)t * k_dim;
        for (int k0 = 0; k0 < k_dim; k0 += 128) {
            for (int j = 0; j < 128; ++j) xo[k0 + j] = xr[k0 + j] * rad_cpu::f16_to_f32(suh[k0 + j]);
            cpu_fwht128(xo + k0);
        }
    }

    int n_nb = n_out >> 7;
    rad_cpu::parallel_for(n_nb, [&](int nb0, int nb1) {
        float tile[256];
        std::vector<float> z_blk((size_t)b_cnt * 128u);
        for (int nb = nb0; nb < nb1; ++nb) {
            std::fill(z_blk.begin(), z_blk.end(), 0.0f);
            for (int kt = 0; kt < k_tiles; ++kt) {
                for (int nt_loc = 0; nt_loc < 8; ++nt_loc) {
                    int nt = nb * 8 + nt_loc;
                    const uint32_t* tw = trellis + ((size_t)kt * n_tiles + nt) * tile_words;
                    cpu_exl3_i8_decode_tile_16x16(tw, bits, tile);
                    for (int t = 0; t < b_cnt; ++t) {
                        const float* xp = x_rot.data() + (size_t)t * k_dim + (size_t)kt * 16;
                        float* zp = z_blk.data() + (size_t)t * 128 + nt_loc * 16;
                        for (int r = 0; r < 16; ++r) {
                            float acc = zp[r];
                            for (int c = 0; c < 16; ++c) acc += xp[c] * tile[c * 16 + r];
                            zp[r] = acc;
                        }
                    }
                }
            }
            for (int t = 0; t < b_cnt; ++t) {
                float* zp = z_blk.data() + (size_t)t * 128;
                cpu_fwht128(zp);
                float* yp = y_f32 + (size_t)t * n_out + (size_t)nb * 128;
                for (int j = 0; j < 128; ++j) yp[j] = zp[j] * rad_cpu::f16_to_f32(svh[nb * 128 + j]);
            }
        }
    });
}

inline size_t cpu_exl3_i8_mat_bytes(int n_out, int k_dim, int bits) {
    size_t tr = (size_t)(k_dim >> 4) * (size_t)(n_out >> 4) * (size_t)bits * 32u;
    size_t raw = tr + ((size_t)k_dim + (size_t)n_out) * 2u;
    return (raw + 15u) & ~15u;
}

inline float cpu_exl3_act(float g, float u, int act_kind) {
    if (act_kind == 1) {
        float c = 0.7978845608028654f * (g + 0.044715f * g * g * g);
        return (0.5f * g * (1.0f + std::tanh(std::min(std::max(c, -15.0f), 15.0f)))) * u;
    }
    if (act_kind == 2) return rad_cpu::silu_f(g) * (1.0f + u);
    return rad_cpu::silu_f(g) * u;
}

}

RAD_API int rad_llm_exl3_i8_supported() { return 1; }

RAD_API int rad_llm_gemm_exl3_i8(void*, const uint8_t* w_packed, const float* x_f32, float* y_f32, int n_out, int k_dim, int b_cnt, int bits) {
    if (!w_packed || !x_f32 || !y_f32 || b_cnt <= 0 || (n_out & 127) != 0 || (k_dim & 127) != 0 || bits < 2 || bits > 8) return 1;
    cpu_exl3_i8_gemm_one(w_packed, x_f32, y_f32, n_out, k_dim, b_cnt, bits);
    return 0;
}

RAD_API int rad_llm_moe_exl3_i8_gu_act_grouped(
    void*, const uint8_t* w_gate_exps, const uint8_t* w_up_exps,
    const float* x_f32, const int* d_act_exps, const int* d_exp_offsets,
    const int* d_exp_pairs, const int* d_n_act, void* act_f16,
    int n_ff, int k_dim, int topk, int, int total_pairs,
    int bits_g, int bits_u, int act_kind)
{
    if (!w_gate_exps || !w_up_exps || !x_f32 || !act_f16 || total_pairs <= 0 || (n_ff & 127) != 0 || (k_dim & 127) != 0) return 1;
    int n_act = d_n_act[0];
    size_t sg = cpu_exl3_i8_mat_bytes(n_ff, k_dim, bits_g);
    size_t su = cpu_exl3_i8_mat_bytes(n_ff, k_dim, bits_u);
    uint16_t* out16 = reinterpret_cast<uint16_t*>(act_f16);
    for (int ai = 0; ai < n_act; ++ai) {
        int e = d_act_exps[ai];
        int p0 = d_exp_offsets[ai];
        int p1 = d_exp_offsets[ai + 1];
        int cnt = p1 - p0;
        if (cnt <= 0) continue;
        std::vector<float> xb((size_t)cnt * k_dim);
        for (int j = 0; j < cnt; ++j) {
            int tok = d_exp_pairs[p0 + j] / topk;
            std::memcpy(xb.data() + (size_t)j * k_dim, x_f32 + (size_t)tok * k_dim, (size_t)k_dim * sizeof(float));
        }
        std::vector<float> g((size_t)cnt * n_ff), u((size_t)cnt * n_ff);
        cpu_exl3_i8_gemm_one(w_gate_exps + (size_t)e * sg, xb.data(), g.data(), n_ff, k_dim, cnt, bits_g);
        cpu_exl3_i8_gemm_one(w_up_exps + (size_t)e * su, xb.data(), u.data(), n_ff, k_dim, cnt, bits_u);
        for (int j = 0; j < cnt; ++j) {
            int pair = d_exp_pairs[p0 + j];
            uint16_t* dst = out16 + (size_t)pair * n_ff;
            for (int c = 0; c < n_ff; ++c) {
                dst[c] = rad_cpu::f32_to_f16(cpu_exl3_act(g[(size_t)j * n_ff + c], u[(size_t)j * n_ff + c], act_kind));
            }
        }
    }
    return 0;
}

RAD_API int rad_llm_moe_exl3_i8_dn_grouped(
    void*, const uint8_t* w_down_exps, const void* act_f16,
    const float* d_wtop, const int* d_act_exps, const int* d_exp_offsets,
    const int* d_exp_pairs, const int* d_n_act, float* out_f32,
    int n_embd, int n_ff, int topk, int, int total_pairs, int bits_d)
{
    if (!w_down_exps || !act_f16 || !out_f32 || total_pairs <= 0 || topk <= 0 || (n_embd & 127) != 0 || (n_ff & 127) != 0) return 1;
    int b_cnt = total_pairs / topk;
    std::memset(out_f32, 0, (size_t)b_cnt * n_embd * sizeof(float));
    int n_act = d_n_act[0];
    size_t sd = cpu_exl3_i8_mat_bytes(n_embd, n_ff, bits_d);
    const uint16_t* in16 = reinterpret_cast<const uint16_t*>(act_f16);
    for (int ai = 0; ai < n_act; ++ai) {
        int e = d_act_exps[ai];
        int p0 = d_exp_offsets[ai];
        int p1 = d_exp_offsets[ai + 1];
        int cnt = p1 - p0;
        if (cnt <= 0) continue;
        std::vector<float> xb((size_t)cnt * n_ff);
        for (int j = 0; j < cnt; ++j) {
            int pair = d_exp_pairs[p0 + j];
            const uint16_t* sp = in16 + (size_t)pair * n_ff;
            for (int c = 0; c < n_ff; ++c) xb[(size_t)j * n_ff + c] = rad_cpu::f16_to_f32(sp[c]);
        }
        std::vector<float> yb((size_t)cnt * n_embd);
        cpu_exl3_i8_gemm_one(w_down_exps + (size_t)e * sd, xb.data(), yb.data(), n_embd, n_ff, cnt, bits_d);
        for (int j = 0; j < cnt; ++j) {
            int pair = d_exp_pairs[p0 + j];
            int tok = pair / topk;
            float wt = d_wtop[pair];
            float* dst = out_f32 + (size_t)tok * n_embd;
            const float* src = yb.data() + (size_t)j * n_embd;
            for (int c = 0; c < n_embd; ++c) dst[c] += wt * src[c];
        }
    }
    return 0;
}

RAD_API int rad_llm_moe_exl3_i8_fused_grouped(
    void* s, const uint8_t* w_gate_exps, const uint8_t* w_up_exps, const uint8_t* w_down_exps,
    const float* x_f32, const float* d_wtop, const int* d_act_exps, const int* d_exp_offsets,
    const int* d_exp_pairs, const int* d_n_act, float* out_f32,
    int n_embd, int n_ff, int topk, int n_exp, int total_pairs,
    int bits_g, int bits_u, int bits_d, int act_kind)
{
    std::vector<uint16_t> act_f16((size_t)total_pairs * n_ff);
    int rc = rad_llm_moe_exl3_i8_gu_act_grouped(
        s, w_gate_exps, w_up_exps, x_f32, d_act_exps, d_exp_offsets, d_exp_pairs, d_n_act,
        act_f16.data(), n_ff, n_embd, topk, n_exp, total_pairs, bits_g, bits_u, act_kind);
    if (rc != 0) return rc;
    return rad_llm_moe_exl3_i8_dn_grouped(
        s, w_down_exps, act_f16.data(), d_wtop, d_act_exps, d_exp_offsets, d_exp_pairs, d_n_act,
        out_f32, n_embd, n_ff, topk, n_exp, total_pairs, bits_d);
}

RAD_API int rad_llm_shexp_exl3_i8(
    void*, const uint8_t* w_gate, const uint8_t* w_up, const uint8_t* w_down,
    const float* x_f32, float* out_f32, int n_embd, int n_ff, int b_cnt,
    int bits_g, int bits_u, int bits_d, int act_kind)
{
    if (!w_gate || !w_up || !w_down || !x_f32 || !out_f32 || b_cnt <= 0 || (n_embd & 127) != 0 || (n_ff & 127) != 0) return 1;
    std::vector<float> g((size_t)b_cnt * n_ff), u((size_t)b_cnt * n_ff), act((size_t)b_cnt * n_ff);
    cpu_exl3_i8_gemm_one(w_gate, x_f32, g.data(), n_ff, n_embd, b_cnt, bits_g);
    cpu_exl3_i8_gemm_one(w_up, x_f32, u.data(), n_ff, n_embd, b_cnt, bits_u);
    for (size_t i = 0; i < act.size(); ++i) act[i] = cpu_exl3_act(g[i], u[i], act_kind);
    cpu_exl3_i8_gemm_one(w_down, act.data(), out_f32, n_embd, n_ff, b_cnt, bits_d);
    return 0;
}

RAD_API int rad_llm_moe_gu_act_q4_0(void*, const uint8_t* w_gate_exps, const uint8_t* w_up_exps, const void* xq, const int* d_itop, void* act_q8, int n_ff, int k_dim, int topk, int b, int act_kind) {
    int nblk_in = k_dim >> 5;
    int nblk_ff = n_ff >> 5;
    size_t rbytes = rad_cpu::q4_soa_row_bytes(nblk_in);
    size_t ebytes = (size_t)n_ff * rbytes;
    const auto* xqp = reinterpret_cast<const rad_cpu::Q8_1Blk*>(xq);
    auto* outp = reinterpret_cast<rad_cpu::Q8_1Blk*>(act_q8);
    int total_pairs = b * topk;
    rad_cpu::parallel_for(total_pairs, [&](int p0, int p1) {
        std::vector<float> act(n_ff);
        for (int p = p0; p < p1; ++p) {
            int t = p / topk;
            int e = d_itop[p];
            const uint8_t* wg = w_gate_exps + (size_t)e * ebytes;
            const uint8_t* wu = w_up_exps + (size_t)e * ebytes;
            const rad_cpu::Q8_1Blk* xt = xqp + (size_t)t * nblk_in;
            for (int r = 0; r < n_ff; ++r) {
                float gv = rad_cpu::dot_q4_soa_q8_1(wg + (size_t)r * rbytes, xt, nblk_in);
                float uv = rad_cpu::dot_q4_soa_q8_1(wu + (size_t)r * rbytes, xt, nblk_in);
                if (act_kind == 3) {
                    float gc = std::min(gv, 10.0f);
                    float uc = std::max(-10.0f, std::min(uv, 10.0f));
                    act[r] = rad_cpu::silu_f(gc) * uc;
                } else {
                    act[r] = ((act_kind == 1) ? rad_cpu::gelu_f(gv) : rad_cpu::silu_f(gv)) * uv;
                }
            }
            rad_cpu::quantize_row_q8_1(act.data(), outp + (size_t)p * nblk_ff, n_ff);
        }
    });
    return 0;
}

RAD_API int rad_llm_moe_dn_q4_0(void*, const uint8_t* w_down_exps, const void* act_q8, const int* d_itop, const float* d_wtop, float* out_f32, int n_embd, int n_ff, int topk, int b) {
    int nblk_ff = n_ff >> 5;
    size_t rbytes = rad_cpu::q4_soa_row_bytes(nblk_ff);
    size_t ebytes = (size_t)n_embd * rbytes;
    const auto* aq = reinterpret_cast<const rad_cpu::Q8_1Blk*>(act_q8);
    rad_cpu::parallel_for(n_embd, [&](int r0, int r1) {
        for (int t = 0; t < b; ++t) {
            float* ot = out_f32 + (size_t)t * n_embd;
            for (int r = r0; r < r1; ++r) {
                float acc = 0.0f;
                for (int k = 0; k < topk; ++k) {
                    int p = t * topk + k;
                    int e = d_itop[p];
                    const uint8_t* wd = w_down_exps + (size_t)e * ebytes + (size_t)r * rbytes;
                    acc += d_wtop[p] * rad_cpu::dot_q4_soa_q8_1(wd, aq + (size_t)p * nblk_ff, nblk_ff);
                }
                ot[r] = acc;
            }
        }
    });
    return 0;
}

RAD_API int rad_llm_moe_group_experts(void*, const int* d_itop, int* d_act_exps, int* d_exp_offsets, int* d_exp_pairs, int* d_n_act, int n_exp, int total_pairs) {
    std::vector<int> counts(n_exp, 0);
    for (int p = 0; p < total_pairs; ++p) {
        int e = d_itop[p];
        if (e >= 0 && e < n_exp) ++counts[e];
    }
    int n_act = 0;
    std::vector<int> e_to_slot(n_exp, -1);
    d_exp_offsets[0] = 0;
    for (int e = 0; e < n_exp; ++e) {
        if (counts[e] > 0) {
            e_to_slot[e] = n_act;
            d_act_exps[n_act] = e;
            d_exp_offsets[n_act + 1] = d_exp_offsets[n_act] + counts[e];
            ++n_act;
        }
    }
    std::vector<int> cur(n_act);
    for (int a = 0; a < n_act; ++a) cur[a] = d_exp_offsets[a];
    for (int p = 0; p < total_pairs; ++p) {
        int e = d_itop[p];
        if (e >= 0 && e < n_exp && e_to_slot[e] >= 0) {
            d_exp_pairs[cur[e_to_slot[e]]++] = p;
        }
    }
    *d_n_act = n_act;
    return 0;
}

RAD_API int rad_llm_moe_gu_act_grouped_q4_0(void*, const uint8_t* w_gate_exps, const uint8_t* w_up_exps, const void* xq, const int* d_act_exps, const int* d_exp_offsets, const int* d_exp_pairs, const int* d_n_act, void* act_q8, int n_ff, int k_dim, int topk, int, int, int act_kind) {
    int n_act = *d_n_act;
    int nblk_in = k_dim >> 5;
    int nblk_ff = n_ff >> 5;
    size_t rbytes = rad_cpu::q4_soa_row_bytes(nblk_in);
    size_t ebytes = (size_t)n_ff * rbytes;
    const auto* xqp = reinterpret_cast<const rad_cpu::Q8_1Blk*>(xq);
    auto* outp = reinterpret_cast<rad_cpu::Q8_1Blk*>(act_q8);
    rad_cpu::parallel_for(n_act, [&](int a0, int a1) {
        std::vector<float> act(n_ff);
        for (int a = a0; a < a1; ++a) {
            int e = d_act_exps[a];
            const uint8_t* wg = w_gate_exps + (size_t)e * ebytes;
            const uint8_t* wu = w_up_exps + (size_t)e * ebytes;
            for (int oi = d_exp_offsets[a]; oi < d_exp_offsets[a + 1]; ++oi) {
                int p = d_exp_pairs[oi];
                int t = p / topk;
                const rad_cpu::Q8_1Blk* xt = xqp + (size_t)t * nblk_in;
                for (int r = 0; r < n_ff; ++r) {
                    float gv = rad_cpu::dot_q4_soa_q8_1(wg + (size_t)r * rbytes, xt, nblk_in);
                    float uv = rad_cpu::dot_q4_soa_q8_1(wu + (size_t)r * rbytes, xt, nblk_in);
                    if (act_kind == 3) {
                    float gc = std::min(gv, 10.0f);
                    float uc = std::max(-10.0f, std::min(uv, 10.0f));
                    act[r] = rad_cpu::silu_f(gc) * uc;
                } else {
                    act[r] = ((act_kind == 1) ? rad_cpu::gelu_f(gv) : rad_cpu::silu_f(gv)) * uv;
                }
                }
                rad_cpu::quantize_row_q8_1(act.data(), outp + (size_t)p * nblk_ff, n_ff);
            }
        }
    });
    return 0;
}

RAD_API int rad_llm_moe_dn_grouped_q4_0(void*, const uint8_t* w_down_exps, const void* act_q8, const float* d_wtop, const int* d_act_exps, const int* d_exp_offsets, const int* d_exp_pairs, const int* d_n_act, float* out_f32, int n_embd, int n_ff, int topk, int, int total_pairs) {
    int b = total_pairs / std::max(topk, 1);
    std::memset(out_f32, 0, (size_t)b * n_embd * sizeof(float));
    int n_act = *d_n_act;
    int nblk_ff = n_ff >> 5;
    size_t rbytes = rad_cpu::q4_soa_row_bytes(nblk_ff);
    size_t ebytes = (size_t)n_embd * rbytes;
    const auto* aq = reinterpret_cast<const rad_cpu::Q8_1Blk*>(act_q8);
    for (int a = 0; a < n_act; ++a) {
        int e = d_act_exps[a];
        const uint8_t* wd = w_down_exps + (size_t)e * ebytes;
        for (int oi = d_exp_offsets[a]; oi < d_exp_offsets[a + 1]; ++oi) {
            int p = d_exp_pairs[oi];
            int t = p / topk;
            float wt = d_wtop[p];
            float* ot = out_f32 + (size_t)t * n_embd;
            const rad_cpu::Q8_1Blk* ap = aq + (size_t)p * nblk_ff;
            rad_cpu::parallel_for(n_embd, [&](int r0, int r1) {
                for (int r = r0; r < r1; ++r) {
                    ot[r] += wt * rad_cpu::dot_q4_soa_q8_1(wd + (size_t)r * rbytes, ap, nblk_ff);
                }
            });
        }
    }
    return 0;
}

RAD_API int rad_llm_ple_dequant_iq4nl_q8(void*, const uint8_t* raw, void* q8_out, int dim, int b) {
    if (!raw || !q8_out || dim <= 0 || (dim & 31) != 0 || b <= 0) return 1;
    static const int8_t iq4nl_lut[16] = {
        -127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113
    };
    int nblk = dim >> 5;
    rad_cpu::Q8_1Blk* out = reinterpret_cast<rad_cpu::Q8_1Blk*>(q8_out);
    std::vector<float> row(dim);
    for (int t = 0; t < b; ++t) {
        for (int bi = 0; bi < nblk; ++bi) {
            const uint8_t* bp = raw + ((size_t)t * (size_t)nblk + (size_t)bi) * 18u;
            uint16_t dh = (uint16_t)bp[0] | ((uint16_t)bp[1] << 8);
            float d = rad_cpu::f16_to_f32(dh);
            for (int j = 0; j < 16; ++j) {
                uint8_t byte = bp[2 + j];
                row[(bi << 5) + j] = d * (float)iq4nl_lut[byte & 0x0fu];
                row[(bi << 5) + j + 16] = d * (float)iq4nl_lut[byte >> 4];
            }
        }
        rad_cpu::quantize_row_q8_1(row.data(), out + (size_t)t * (size_t)nblk, dim);
    }
    return 0;
}

RAD_API int rad_dflash2_conv_packed(void*, const float* hidden, const float* dynamic, const float* base_kernel, const int* d_is_anchor, float* out, int n_embd, int group_size, int side, int b) {
    int n_groups = n_embd / group_size;
    const float* base_s = base_kernel + (size_t)(side * 2 * n_embd);
    for (int bt = 0; bt < b; ++bt) {
        int not_anchor = (d_is_anchor[bt] == 0);
        const float* dyn_t = dynamic + (size_t)bt * (size_t)(4 * n_groups) + (size_t)(side * 2 * n_groups);
        const float* h0 = hidden + (size_t)bt * n_embd;
        const float* h1 = not_anchor ? (hidden + (size_t)(bt - 1) * n_embd) : nullptr;
        float* dst = out + (size_t)bt * n_embd;
        for (int c = 0; c < n_embd; ++c) {
            int g = c / group_size;
            float w0 = base_s[c] + dyn_t[g];
            float w1 = base_s[n_embd + c] + dyn_t[n_groups + g];
            dst[c] = w0 * h0[c] + (h1 ? w1 * h1[c] : 0.0f);
        }
    }
    return 0;
}

RAD_API int rad_dflash2_conv_packed_q8(void*, const float* hidden, const float* dynamic, const float* base_kernel, const int* d_is_anchor, void* out_q8, int n_embd, int group_size, int side, int b) {
    if ((n_embd & 31) != 0 || b <= 0) return 1;
    int nblk = n_embd >> 5;
    int n_groups = n_embd / group_size;
    const float* base_s = base_kernel + (size_t)(side * 2 * n_embd);
    rad_cpu::Q8_1Blk* out = reinterpret_cast<rad_cpu::Q8_1Blk*>(out_q8);
    std::vector<float> tmp(n_embd);
    for (int bt = 0; bt < b; ++bt) {
        int not_anchor = (d_is_anchor[bt] == 0);
        const float* dyn_t = dynamic + (size_t)bt * (size_t)(4 * n_groups) + (size_t)(side * 2 * n_groups);
        const float* h0 = hidden + (size_t)bt * n_embd;
        const float* h1 = not_anchor ? (hidden + (size_t)(bt - 1) * n_embd) : nullptr;
        for (int c = 0; c < n_embd; ++c) {
            int g = c / group_size;
            float w0 = base_s[c] + dyn_t[g];
            float w1 = base_s[n_embd + c] + dyn_t[n_groups + g];
            tmp[c] = w0 * h0[c] + (h1 ? w1 * h1[c] : 0.0f);
        }
        rad_cpu::quantize_row_q8_1(tmp.data(), out + (size_t)bt * nblk, n_embd);
    }
    return 0;
}

RAD_API int rad_dflash2_conv_add_packed(void*, const float* hidden, const float* dynamic, const float* base_kernel, const int* d_is_anchor, float* x_inout, int n_embd, int group_size, int side, int b) {
    int n_groups = n_embd / group_size;
    const float* base_s = base_kernel + (size_t)(side * 2 * n_embd);
    for (int bt = 0; bt < b; ++bt) {
        int not_anchor = (d_is_anchor[bt] == 0);
        const float* dyn_t = dynamic + (size_t)bt * (size_t)(4 * n_groups) + (size_t)(side * 2 * n_groups);
        const float* h0 = hidden + (size_t)bt * n_embd;
        const float* h1 = not_anchor ? (hidden + (size_t)(bt - 1) * n_embd) : nullptr;
        float* dst = x_inout + (size_t)bt * n_embd;
        for (int c = 0; c < n_embd; ++c) {
            int g = c / group_size;
            float w0 = base_s[c] + dyn_t[g];
            float w1 = base_s[n_embd + c] + dyn_t[n_groups + g];
            dst[c] += w0 * h0[c] + (h1 ? w1 * h1[c] : 0.0f);
        }
    }
    return 0;
}

RAD_API int rad_dflash2_gather_pred_f32(void*, const float* src, float* dst, const int* d_idx, int n_embd, int n_pred) {
    for (int row = 0; row < n_pred; ++row) {
        std::memcpy(dst + (size_t)row * n_embd, src + (size_t)d_idx[row] * n_embd, (size_t)n_embd * sizeof(float));
    }
    return 0;
}

RAD_API int rad_dflash2_select_path_packed(void*, const int* cand_ids, const float* cand_vals, const float* h_proj, const uint16_t* pred_cb, const uint16_t* succ_cb, const int* d_u_off, const int* d_u_len, const int* d_p_off, int* d_draft_toks, int n_users, int rank, float softcap) {
    std::vector<float> cond(rank);
    for (int u = 0; u < n_users; ++u) {
        int uoff = d_u_off[u];
        int k_len = d_u_len[u];
        int poff = d_p_off[u];
        if (k_len <= 1) continue;
        int* out_toks = d_draft_toks + uoff;
        const int* cids = cand_ids + poff * 16;
        const float* cvals = cand_vals + poff * 16;
        const float* hp_base = h_proj + (size_t)poff * rank;
        int prev_tok = out_toks[0];
        for (int slot = 1; slot < k_len; ++slot) {
            const float* hp = hp_base + (size_t)(slot - 1) * rank;
            const uint16_t* pb = pred_cb + (size_t)prev_tok * rank;
            for (int r = 0; r < rank; ++r) cond[r] = rad_cpu::bf16_to_f32(pb[r]) * hp[r];
            float bv = -1e30f;
            int bi = 0;
            for (int k = 0; k < 16; ++k) {
                int cid = cids[(slot - 1) * 16 + k];
                const uint16_t* sb = succ_cb + (size_t)cid * rank;
                float dot = 0.0f;
                for (int r = 0; r < rank; ++r) dot += rad_cpu::bf16_to_f32(sb[r]) * cond[r];
                float sc = cvals[(slot - 1) * 16 + k] + dot;
                if (softcap > 0.0f) sc = softcap * std::tanh(sc / softcap);
                if (sc > bv) {
                    bv = sc;
                    bi = k;
                }
            }
            int chosen = cids[(slot - 1) * 16 + bi];
            out_toks[slot] = chosen;
            prev_tok = chosen;
        }
    }
    return 0;
}

RAD_API int rad_llm_ple_gate_val(void*, const float* key_normed, const float* q_normed, const float* val, float* gv_out, int n_embd, int hc_mult, int b) {
    int hc_dim = n_embd * hc_mult;
    float inv_sqrt_d = 1.0f / std::sqrt((float)n_embd);
    for (int t = 0; t < b; ++t) {
        const float* kn = key_normed + (size_t)t * hc_dim;
        const float* qn = q_normed + (size_t)t * hc_dim;
        const float* vt = val + (size_t)t * n_embd;
        float* go = gv_out + (size_t)t * hc_dim;
        for (int m = 0; m < hc_mult; ++m) {
            float dot = 0.0f;
            for (int i = 0; i < n_embd; ++i) dot += kn[m * n_embd + i] * qn[m * n_embd + i];
            dot *= inv_sqrt_d;
            float mag = std::sqrt(std::max(std::fabs(dot), 1e-6f));
            float sgn = (dot > 0.0f) ? 1.0f : ((dot < 0.0f) ? -1.0f : 0.0f);
            float g = rad_cpu::sigmoid_f(sgn * mag);
            for (int i = 0; i < n_embd; ++i) go[m * n_embd + i] = g * vt[i];
        }
    }
    return 0;
}

RAD_API int rad_llm_ple_conv_add(void*, const float* gv, const float* gv_normed, const float* conv_w, float* conv_state, float* streams, int hc_dim, int kern, int dil, int b) {
    int hist = (kern - 1) * dil;
    std::vector<float> ns(hist > 0 ? hist : 1);
    for (int c = 0; c < hc_dim; ++c) {
        const float* wc = conv_w + (size_t)c * kern;
        for (int t = 0; t < b; ++t) {
            float acc = 0.0f;
            for (int k = 0; k < kern; ++k) {
                int lag = (kern - 1 - k) * dil;
                int st = t - lag;
                float v = (st >= 0) ? gv_normed[(size_t)st * hc_dim + c]
                                    : conv_state[(size_t)(hist + st) * hc_dim + c];
                acc += v * wc[k];
            }
            float co = rad_cpu::silu_f(acc);
            size_t idx = (size_t)t * hc_dim + c;
            streams[idx] += gv[idx] + co;
        }
        for (int h = 0; h < hist; ++h) {
            int pos = b + h - hist;
            ns[h] = (pos >= 0) ? gv_normed[(size_t)pos * hc_dim + c]
                               : conv_state[(size_t)(hist + pos) * hc_dim + c];
        }
        for (int h = 0; h < hist; ++h) {
            conv_state[(size_t)h * hc_dim + c] = ns[h];
        }
    }
    return 0;
}

RAD_API int rad_llm_qsa_prep(void*, const float* q_idx, const float* k_raw_in, const float* q_norm_w, const float* k_norm_w, uint16_t* k_raw_cache, uint16_t* k_pool_cache, uint16_t* q_idx_f16, const int* d_pos, const int* d_kv_pos, int b, int n_idx_h, int idx_dim, int kpool, int rope_dim, int max_ctx, float rope_theta, float eps, int neox, float norm_offset) {
    for (int t = 0; t < b; ++t) {
        int pos = d_pos[t];
        int kvp = d_kv_pos ? d_kv_pos[t] : pos;
        for (int h = 0; h < n_idx_h; ++h) {
            std::vector<float> qv(idx_dim);
            std::memcpy(qv.data(), q_idx + ((size_t)t * n_idx_h + h) * idx_dim, (size_t)idx_dim * sizeof(float));
            if (q_norm_w) rad_cpu::rmsnorm_row(qv.data(), q_norm_w, qv.data(), idx_dim, eps, norm_offset);
            if (rope_dim > 0) rad_cpu::rope_head(qv.data(), pos, rope_dim, rope_theta, neox);
            uint16_t* qdst = q_idx_f16 + ((size_t)t * n_idx_h + h) * idx_dim;
            for (int d = 0; d < idx_dim; ++d) qdst[d] = rad_cpu::f32_to_f16(qv[d]);
        }
        if (k_raw_in && kvp >= 0 && kvp < max_ctx) {
            std::vector<float> kv(idx_dim);
            std::memcpy(kv.data(), k_raw_in + (size_t)t * idx_dim, (size_t)idx_dim * sizeof(float));
            if (k_norm_w) rad_cpu::rmsnorm_row(kv.data(), k_norm_w, kv.data(), idx_dim, eps, norm_offset);
            if (rope_dim > 0) rad_cpu::rope_head(kv.data(), pos, rope_dim, rope_theta, neox);
            int ring_pos = kvp & 16383;
            uint16_t* krd = k_raw_cache + (size_t)ring_pos * idx_dim;
            for (int d = 0; d < idx_dim; ++d) krd[d] = rad_cpu::f32_to_f16(kv[d]);
            int blk = kvp / kpool;
            int off = kvp % kpool;
            uint16_t* kpd = k_pool_cache + (size_t)blk * idx_dim;
            if (off == 0) {
                for (int d = 0; d < idx_dim; ++d) kpd[d] = krd[d];
            } else {
                float inv = 1.0f / (float)(off + 1);
                float prev_w = (float)off * inv;
                for (int d = 0; d < idx_dim; ++d) {
                    float m = rad_cpu::f16_to_f32(kpd[d]) * prev_w + kv[d] * inv;
                    kpd[d] = rad_cpu::f32_to_f16(m);
                }
            }
        }
    }
    return 0;
}

RAD_API int rad_llm_qsa_select_top(void*, const uint16_t* q_idx_f16, const uint16_t* k_pool_cache, const int* d_pos0, int pos0_imm, int b, int n_idx_h, int idx_dim, int kpool, int top_k_blocks, int, int, int* out_top_blocks, int* out_n_sel) {
    int pos0 = d_pos0 ? d_pos0[0] : pos0_imm;
    for (int t = 0; t < b; ++t) {
        int cur_pos = pos0 + t;
        int n_pools = (cur_pos / kpool) + 1;
        int take = std::min(n_pools, top_k_blocks);
        out_n_sel[t] = take;
        int* dst = out_top_blocks + (size_t)t * top_k_blocks;
        if (n_pools <= top_k_blocks) {
            for (int p = 0; p < n_pools; ++p) dst[p] = p;
            continue;
        }
        std::vector<std::pair<float, int>> sc(n_pools);
        for (int p = 0; p < n_pools; ++p) {
            const uint16_t* kp = k_pool_cache + (size_t)p * idx_dim;
            float tot = 0.0f;
            for (int h = 0; h < n_idx_h; ++h) {
                const uint16_t* qh = q_idx_f16 + ((size_t)t * n_idx_h + h) * idx_dim;
                float dot = 0.0f;
                for (int d = 0; d < idx_dim; ++d) dot += rad_cpu::f16_to_f32(qh[d]) * rad_cpu::f16_to_f32(kp[d]);
                if (dot > 0.0f) tot += dot;
            }
            sc[p] = {tot, p};
        }
        std::partial_sort(sc.begin(), sc.begin() + take, sc.end(), [](const auto& a, const auto& c) { return a.first > c.first; });
        for (int i = 0; i < take; ++i) dst[i] = sc[i].second;
        std::sort(dst, dst + take);
    }
    return 0;
}

RAD_API int rad_llm_gqa_qsa_f16(void*, const float* q, const uint16_t* kc, const uint16_t* vc, const uint64_t*, const int* top_blocks, const int* n_sel, float* out, const int* d_pos0, int pos0_imm, int b, int n_head, int n_head_kv, int dh, int max_ctx, int kpool, int top_k_blocks, float softcap, int) {
    int pos0 = d_pos0 ? d_pos0[0] : pos0_imm;
    int group = n_head / n_head_kv;
    float scale = 1.0f / std::sqrt((float)dh);
    for (int t = 0; t < b; ++t) {
        int cur_pos = pos0 + t;
        int ns = n_sel[t];
        const int* blks = top_blocks + (size_t)t * top_k_blocks;
        std::vector<int> kv_pos;
        kv_pos.reserve((size_t)ns * kpool);
        for (int bi = 0; bi < ns; ++bi) {
            int p0 = blks[bi] * kpool;
            int p1 = std::min(cur_pos + 1, p0 + kpool);
            for (int p = p0; p < p1; ++p) kv_pos.push_back(p);
        }
        int len = (int)kv_pos.size();
        const float* qt = q + (size_t)t * n_head * dh;
        float* ot = out + (size_t)t * n_head * dh;
        rad_cpu::parallel_for(n_head, [&](int h0, int h1) {
            std::vector<float> scores((size_t)len);
            for (int h = h0; h < h1; ++h) {
                int kv_h = h / group;
                const float* qh = qt + (size_t)h * dh;
                float* oh = ot + (size_t)h * dh;
                float mx = -1e30f;
                for (int i = 0; i < len; ++i) {
                    const uint16_t* kp = kc + ((size_t)kv_h * max_ctx + kv_pos[i]) * dh;
                    float s = 0.0f;
                    for (int d = 0; d < dh; ++d) s += qh[d] * rad_cpu::f16_to_f32(kp[d]);
                    s *= scale;
                    if (softcap > 0.0f) s = softcap * std::tanh(s / softcap);
                    scores[i] = s;
                    if (s > mx) mx = s;
                }
                float se = 0.0f;
                for (int i = 0; i < len; ++i) { scores[i] = std::exp(scores[i] - mx); se += scores[i]; }
                float inv = se > 0.0f ? (1.0f / se) : 0.0f;
                std::memset(oh, 0, (size_t)dh * sizeof(float));
                for (int i = 0; i < len; ++i) {
                    float w = scores[i] * inv;
                    const uint16_t* vp = vc + ((size_t)kv_h * max_ctx + kv_pos[i]) * dh;
                    for (int d = 0; d < dh; ++d) oh[d] += w * rad_cpu::f16_to_f32(vp[d]);
                }
            }
        });
    }
    return 0;
}

RAD_API int rad_llm_sample_topk_topp(void*, const float* logits, int* d_out_tok, int vocab, int b, float temp, int top_k, float top_p, float min_p, uint64_t seed) {
    for (int t = 0; t < b; ++t) {
        const float* lt = logits + (size_t)t * vocab;
        if (temp <= 1e-6f) {
            int best = 0;
            float bv = lt[0];
            for (int i = 1; i < vocab; ++i) {
                if (lt[i] > bv) { bv = lt[i]; best = i; }
            }
            d_out_tok[t] = best;
            continue;
        }
        int k = (top_k > 0 && top_k < vocab) ? top_k : vocab;
        std::vector<int> idx(vocab);
        std::iota(idx.begin(), idx.end(), 0);
        std::partial_sort(idx.begin(), idx.begin() + k, idx.end(), [&](int a, int c) { return lt[a] > lt[c]; });
        float mx = lt[idx[0]];
        std::vector<float> p(k);
        float sum = 0.0f;
        for (int i = 0; i < k; ++i) { p[i] = std::exp((lt[idx[i]] - mx) / temp); sum += p[i]; }
        if (sum <= 0.0f) { d_out_tok[t] = idx[0]; continue; }
        for (int i = 0; i < k; ++i) p[i] /= sum;
        float cut = min_p > 0.0f ? (p[0] * min_p) : 0.0f;
        float cum = 0.0f;
        int keep = 0;
        for (int i = 0; i < k; ++i) {
            if (i > 0 && (p[i] < cut || (top_p > 0.0f && cum >= top_p))) break;
            cum += p[i];
            keep = i + 1;
        }
        uint64_t x = seed ^ ((uint64_t)t * 0x9e3779b97f4a7c15ull) ^ 0xbf58476d1ce4e5b9ull;
        x ^= x >> 30; x *= 0xbf58476d1ce4e5b9ull;
        x ^= x >> 27; x *= 0x94d049bb133111ebull;
        x ^= x >> 31;
        float r = ((float)(x >> 40) / (float)(1u << 24)) * cum;
        float acc = 0.0f;
        int chosen = idx[0];
        for (int i = 0; i < keep; ++i) {
            acc += p[i];
            if (acc >= r) { chosen = idx[i]; break; }
        }
        d_out_tok[t] = chosen;
    }
    return 0;
}

RAD_API int rad_llm_fwht(void*, const float* x, const float* signs, float* y, int dim, int b, int block_size, int inverse, int, int, int) {
    float scale = 1.0f / std::sqrt((float)block_size);
    for (int t = 0; t < b; ++t) {
        const float* xt = x + (size_t)t * dim;
        float* yt = y + (size_t)t * dim;
        for (int i = 0; i < dim; ++i) yt[i] = (!inverse && signs) ? (xt[i] * signs[i]) : xt[i];
        for (int base = 0; base < dim; base += block_size) {
            for (int h = 1; h < block_size; h <<= 1) {
                for (int i = base; i < base + block_size; i += h * 2) {
                    for (int j = i; j < i + h; ++j) {
                        float u = yt[j], v = yt[j + h];
                        yt[j] = u + v;
                        yt[j + h] = u - v;
                    }
                }
            }
            for (int i = base; i < base + block_size; ++i) yt[i] *= scale;
        }
        if (inverse && signs) {
            for (int i = 0; i < dim; ++i) yt[i] *= signs[i];
        }
    }
    return 0;
}

RAD_API int rad_llm_lfm_shortconv(void* s, const float* bcx, const float* conv_w, float* state, float* out, void* out_q8, int d_dim, int l_cache, int b, int write_q8) {
    int hist = l_cache - 1;
    for (int t = 0; t < b; ++t) {
        const float* row = bcx + (size_t)t * d_dim * 3;
        const float* B = row;
        const float* C = row + d_dim;
        const float* X = row + d_dim * 2;
        float* ot = out + (size_t)t * d_dim;
        for (int c = 0; c < d_dim; ++c) {
            float bx = B[c] * X[c];
            float* st = state + (size_t)c * hist;
            const float* wc = conv_w + (size_t)c * l_cache;
            float acc = bx * wc[hist];
            for (int k = 0; k < hist; ++k) acc += st[k] * wc[k];
            for (int k = 0; k + 1 < hist; ++k) st[k] = st[k + 1];
            if (hist > 0) st[hist - 1] = bx;
            ot[c] = acc * C[c];
        }
    }
    if (write_q8 && out_q8) rad_quantize_q8_1(s, out, out_q8, d_dim, b);
    return 0;
}

RAD_API int rad_llm_cap_pack_f32(void*, const float* src, float* dst, int n_embd, int n_cap, int ci, int skip, int keep) {
    if (!src || !dst || n_embd <= 0 || n_cap <= 0 || ci < 0 || ci >= n_cap || keep <= 0) return 1;
    for (int t = 0; t < keep; ++t) {
        std::memcpy(
            dst + ((size_t)t * (size_t)n_cap + (size_t)ci) * (size_t)n_embd,
            src + (size_t)(skip + t) * (size_t)n_embd,
            (size_t)n_embd * sizeof(float));
    }
    return 0;
}

RAD_API int rad_llm_cap_gather_f32(void*, const float* src, float* dst, const int* path_host, int cap_b, int n_embd, int n_cap, int n_tok) {
    if (!src || !dst || !path_host || n_embd <= 0 || n_cap <= 0 || n_tok <= 0) return 1;
    for (int i = 0; i < n_tok; ++i) {
        int t = path_host[i];
        if (t < 0 || t >= cap_b) continue;
        for (int ci = 0; ci < n_cap; ++ci) {
            std::memcpy(
                dst + ((size_t)i * (size_t)n_cap + (size_t)ci) * (size_t)n_embd,
                src + ((size_t)ci * (size_t)cap_b + (size_t)t) * (size_t)n_embd,
                (size_t)n_embd * sizeof(float));
        }
    }
    return 0;
}

RAD_API int rad_vit_attn_f32(void*, const float* q, const float* k, const float* v, float* o, int seq_len, int n_head, int dh) {
    if (!q || !k || !v || !o || seq_len <= 0 || n_head <= 0 || dh <= 0) return 1;
    int dim = n_head * dh;
    int half_dim = dh >> 1;
    int gs = (int)std::lrintf(std::sqrt((float)std::max(seq_len - 1, 0)));
    float scale = 1.0f / std::sqrt((float)dh);
    auto apply_rope = [&](const float* src, std::vector<float>& dst, int tok) {
        for (int d = 0; d < half_dim; ++d) {
            float cc = 1.0f, sc = 0.0f, cr = 1.0f, sr = 0.0f;
            if (tok > 0 && gs > 0) {
                int p_idx = tok - 1;
                int row = (p_idx / gs) + 1;
                int col = (p_idx % gs) + 1;
                int pair = d >> 1;
                float inv_f = std::pow(10000.0f, -(float)(2 * pair) / (float)half_dim);
                cc = std::cos((float)col * inv_f);
                sc = std::sin((float)col * inv_f);
                cr = std::cos((float)row * inv_f);
                sr = std::sin((float)row * inv_f);
            }
            float sgn = (d & 1) ? 1.0f : -1.0f;
            int pd = d ^ 1;
            dst[d] = src[d] * cc + sgn * src[pd] * sc;
            dst[d + half_dim] = src[d + half_dim] * cr + sgn * src[pd + half_dim] * sr;
        }
    };
    rad_cpu::parallel_for(n_head, [&](int h0, int h1) {
        std::vector<float> k_rot((size_t)seq_len * (size_t)dh);
        std::vector<float> q_rot((size_t)dh);
        std::vector<float> tmp((size_t)dh);
        for (int h = h0; h < h1; ++h) {
            for (int tk = 0; tk < seq_len; ++tk) {
                apply_rope(k + (size_t)tk * dim + h * dh, tmp, tk);
                std::memcpy(k_rot.data() + (size_t)tk * dh, tmp.data(), (size_t)dh * sizeof(float));
            }
            for (int tq = 0; tq < seq_len; ++tq) {
                apply_rope(q + (size_t)tq * dim + h * dh, q_rot, tq);
                for (int d = 0; d < dh; ++d) q_rot[d] *= scale;
                float m = -1e30f;
                float l = 0.0f;
                std::fill(tmp.begin(), tmp.end(), 0.0f);
                for (int tk = 0; tk < seq_len; ++tk) {
                    const float* kp = k_rot.data() + (size_t)tk * dh;
                    const float* vp = v + (size_t)tk * dim + h * dh;
                    float dot = 0.0f;
                    for (int d = 0; d < dh; ++d) dot += q_rot[d] * kp[d];
                    float m_new = std::max(m, dot);
                    float alpha = std::exp(m - m_new);
                    float p = std::exp(dot - m_new);
                    for (int d = 0; d < dh; ++d) tmp[d] = tmp[d] * alpha + p * vp[d];
                    l = l * alpha + p;
                    m = m_new;
                }
                float inv_l = (l > 0.0f) ? (1.0f / l) : 0.0f;
                float* op = o + (size_t)tq * dim + h * dh;
                for (int d = 0; d < dh; ++d) op[d] = tmp[d] * inv_l;
            }
        }
    });
    return 0;
}

RAD_API int rad_vit_merge_2x2(void*, const float* x, float* y, int grid_h, int grid_w, int c) {
    if (!x || !y || grid_h <= 0 || grid_w <= 0 || c <= 0) return 1;
    int out_h = grid_h / 2;
    int out_w = grid_w / 2;
    for (int oh = 0; oh < out_h; ++oh) {
        for (int ow = 0; ow < out_w; ++ow) {
            int out_idx = oh * out_w + ow;
            float* yp = y + (size_t)out_idx * (size_t)(4 * c);
            for (int dy = 0; dy < 2; ++dy) {
                for (int dx = 0; dx < 2; ++dx) {
                    int in_idx = (oh * 2 + dy) * grid_w + (ow * 2 + dx);
                    std::memcpy(yp + (size_t)(dy * 2 + dx) * c, x + (size_t)in_idx * c, (size_t)c * sizeof(float));
                }
            }
        }
    }
    return 0;
}

RAD_API int rad_3d_gelu(void*, const float* x, float* y, int n, int approx) {
    if (!x || !y || n <= 0) return 0;
    for (int i = 0; i < n; ++i) {
        float v = x[i];
        if (approx != 0) {
            float c = 0.7978845608028654f * (v + 0.044715f * v * v * v);
            c = std::min(std::max(c, -15.0f), 15.0f);
            y[i] = 0.5f * v * (1.0f + std::tanh(c));
        } else {
            y[i] = 0.5f * v * (1.0f + std::erff(v * 0.7071067811865475f));
        }
    }
    return 0;
}

RAD_API int rad_3d_layernorm_adaln(void*, const float* x, const float* gamma, const float* beta, const float* shift, const float* scale, float* y, int n_tokens, int dim, float eps, int per_token_mod) {
    if (!x || !y || n_tokens <= 0 || dim <= 0) return 0;
    rad_cpu::parallel_for(n_tokens, [&](int r0, int r1) {
        for (int row = r0; row < r1; ++row) {
            const float* xr = x + (size_t)row * dim;
            float* yr = y + (size_t)row * dim;
            float sum = 0.0f;
            for (int i = 0; i < dim; ++i) sum += xr[i];
            float mean = sum / (float)dim;
            float sq = 0.0f;
            for (int i = 0; i < dim; ++i) { float d = xr[i] - mean; sq += d * d; }
            float inv = 1.0f / std::sqrt(sq / (float)dim + eps);
            size_t mod_off = (per_token_mod == 2) ? ((size_t)row * 6 * dim) : (per_token_mod ? ((size_t)row * dim) : 0);
            for (int i = 0; i < dim; ++i) {
                float v = (xr[i] - mean) * inv;
                if (gamma) v *= gamma[i];
                if (beta) v += beta[i];
                if (shift && scale) v = v * (1.0f + scale[mod_off + i]) + shift[mod_off + i];
                yr[i] = v;
            }
        }
    });
    return 0;
}

RAD_API int rad_3d_qk_rmsnorm_rope3d(void*, float* q, float* k, const float* q_gamma, const float* k_gamma, const int* coords, int n_tokens, int n_heads, int dh, float eps, float rope_base, int order_norm_first, int per_head_gamma) {
    if (!q || n_tokens <= 0 || n_heads <= 0 || dh <= 0) return 0;
    int fdim = (dh / 2) / 3;
    int passes = k ? 2 : 1;
    rad_cpu::parallel_for(n_tokens, [&](int t0, int t1) {
        for (int tok = t0; tok < t1; ++tok) {
            float cx = coords ? (float)coords[tok * 3 + 0] : 0.0f;
            float cy = coords ? (float)coords[tok * 3 + 1] : 0.0f;
            float cz = coords ? (float)coords[tok * 3 + 2] : 0.0f;
            for (int h = 0; h < n_heads; ++h) {
                size_t base = ((size_t)tok * n_heads + h) * dh;
                for (int pass = 0; pass < passes; ++pass) {
                    float* ptr = (pass == 0) ? (q + base) : (k + base);
                    const float* gptr = (pass == 0) ? q_gamma : k_gamma;
                    size_t goff = per_head_gamma ? (size_t)h * dh : 0;
                    auto do_rope = [&]() {
                        if (!coords || fdim <= 0) return;
                        for (int m = 0; m < 3 * fdim; ++m) {
                            int axis = m / fdim;
                            int fi = m - axis * fdim;
                            float coord = (axis == 0) ? cx : ((axis == 1) ? cy : cz);
                            float ang = coord / std::pow(rope_base, (float)fi / (float)fdim);
                            float c = std::cos(ang), s = std::sin(ang);
                            float v0 = ptr[2 * m], v1 = ptr[2 * m + 1];
                            ptr[2 * m] = v0 * c - v1 * s;
                            ptr[2 * m + 1] = v0 * s + v1 * c;
                        }
                    };
                    if (!order_norm_first) do_rope();
                    if (gptr) {
                        float ss = 0.0f;
                        for (int i = 0; i < dh; ++i) ss += ptr[i] * ptr[i];
                        float inv = 1.0f / std::sqrt(ss / (float)dh + eps);
                        for (int i = 0; i < dh; ++i) ptr[i] = ptr[i] * inv * gptr[goff + i];
                    }
                    if (order_norm_first) do_rope();
                }
            }
        }
    });
    return 0;
}

RAD_API int rad_3d_rope2d(void*, float* q, float* k, const float* cos_tbl, const float* sin_tbl, int n_tokens, int n_prefix, int n_heads, int dh) {
    if (!q || !k || !cos_tbl || !sin_tbl || n_tokens <= n_prefix) return 0;
    int half_d = dh >> 1;
    for (int tok = n_prefix; tok < n_tokens; ++tok) {
        int pt = tok - n_prefix;
        for (int h = 0; h < n_heads; ++h) {
            size_t base = ((size_t)tok * n_heads + h) * dh;
            for (int m = 0; m < half_d; ++m) {
                float c = cos_tbl[(size_t)pt * dh + m];
                float s = sin_tbl[(size_t)pt * dh + m];
                float q0 = q[base + m], q1 = q[base + m + half_d];
                q[base + m] = q0 * c - q1 * s;
                q[base + m + half_d] = q1 * c + q0 * s;
                float k0 = k[base + m], k1 = k[base + m + half_d];
                k[base + m] = k0 * c - k1 * s;
                k[base + m + half_d] = k1 * c + k0 * s;
            }
        }
    }
    return 0;
}

RAD_API int rad_3d_sparse_gather(void*, const float* x, const int* nbr_idx, float* out, int n_vox, int c_in, int k_tap) {
    if (!x || !nbr_idx || !out || n_vox <= 0 || c_in <= 0) return 0;
    for (int n = 0; n < n_vox; ++n) {
        int src = nbr_idx[(size_t)n * 27 + k_tap];
        float* dst = out + (size_t)n * c_in;
        if (src >= 0) std::memcpy(dst, x + (size_t)src * c_in, (size_t)c_in * sizeof(float));
        else std::memset(dst, 0, (size_t)c_in * sizeof(float));
    }
    return 0;
}

RAD_API int rad_3d_sparse_conv3d(void*, const float* x, const float* w, const float* bias, const int* nbr_idx, float* y, int n_vox, int c_in, int c_out) {
    if (!x || !w || !nbr_idx || !y || n_vox <= 0 || c_in <= 0 || c_out <= 0) return 0;
    rad_cpu::parallel_for(n_vox, [&](int n0, int n1) {
        for (int n = n0; n < n1; ++n) {
            const int* nbr = nbr_idx + (size_t)n * 27;
            for (int co = 0; co < c_out; ++co) {
                float acc = bias ? bias[co] : 0.0f;
                size_t w_co = (size_t)co * 27 * c_in;
                for (int k = 0; k < 27; ++k) {
                    int src = nbr[k];
                    if (src < 0) continue;
                    const float* xp = x + (size_t)src * c_in;
                    const float* wp = w + w_co + (size_t)k * c_in;
                    for (int ci = 0; ci < c_in; ++ci) acc += xp[ci] * wp[ci];
                }
                y[(size_t)n * c_out + co] = acc;
            }
        }
    });
    return 0;
}

RAD_API int rad_3d_varlen_attn(void*, const float* q, const float* k, const float* v, float* out, const int* fwd_idx, const int*, const int* cu_seqlens, int n_windows, int n_tokens, int n_heads, int dh, int head_offset, int head_count) {
    if (!q || !k || !v || !out || !fwd_idx || !cu_seqlens || n_windows <= 0 || n_tokens <= 0) return 0;
    float scale = 1.0f / std::sqrt((float)dh);
    rad_cpu::parallel_for(n_windows, [&](int w0, int w1) {
        std::vector<float> acc((size_t)dh);
        for (int wi = w0; wi < w1; ++wi) {
            int s0 = cu_seqlens[wi];
            int s1 = cu_seqlens[wi + 1];
            for (int lh = 0; lh < head_count; ++lh) {
                int h = head_offset + lh;
                for (int qi = s0; qi < s1; ++qi) {
                    int q_tok = fwd_idx[qi];
                    const float* qp = q + ((size_t)q_tok * n_heads + h) * dh;
                    float m = -1e30f, l = 0.0f;
                    std::fill(acc.begin(), acc.end(), 0.0f);
                    for (int ki = s0; ki < s1; ++ki) {
                        int k_tok = fwd_idx[ki];
                        size_t kv_off = ((size_t)k_tok * n_heads + h) * dh;
                        const float* kp = k + kv_off;
                        const float* vp = v + kv_off;
                        float dot = 0.0f;
                        for (int d = 0; d < dh; ++d) dot += qp[d] * kp[d];
                        float sc = dot * scale;
                        float m_new = std::max(m, sc);
                        float alpha = std::exp(m - m_new);
                        float beta = std::exp(sc - m_new);
                        l = l * alpha + beta;
                        for (int d = 0; d < dh; ++d) acc[d] = acc[d] * alpha + beta * vp[d];
                        m = m_new;
                    }
                    float inv_l = 1.0f / std::max(l, 1e-12f);
                    float* op = out + ((size_t)q_tok * n_heads + h) * dh;
                    for (int d = 0; d < dh; ++d) op[d] = acc[d] * inv_l;
                }
            }
        }
    });
    return 0;
}

RAD_API int rad_3d_conv3d_dense(void*, const float* x, const float* w, const float* bias, float* y, int c_in, int c_out, int d, int h, int w_sp) {
    if (!x || !w || !y || c_in <= 0 || c_out <= 0 || d <= 0 || h <= 0 || w_sp <= 0) return 0;
    size_t hw = (size_t)h * w_sp;
    size_t dhw = (size_t)d * hw;
    rad_cpu::parallel_for(c_out, [&](int co0, int co1) {
        for (int co = co0; co < co1; ++co) {
            size_t w_co = (size_t)co * c_in * 27;
            float b = bias ? bias[co] : 0.0f;
            for (int dx = 0; dx < d; ++dx) {
                for (int hy = 0; hy < h; ++hy) {
                    for (int wz = 0; wz < w_sp; ++wz) {
                        float acc = b;
                        for (int ci = 0; ci < c_in; ++ci) {
                            size_t xc = (size_t)ci * dhw;
                            size_t wc = w_co + (size_t)ci * 27;
                            for (int kd = 0; kd < 3; ++kd) {
                                int ix = dx + kd - 1;
                                if (ix < 0 || ix >= d) continue;
                                for (int kh = 0; kh < 3; ++kh) {
                                    int iy = hy + kh - 1;
                                    if (iy < 0 || iy >= h) continue;
                                    size_t xr = xc + (size_t)ix * hw + (size_t)iy * w_sp;
                                    size_t wr = wc + (size_t)(kd * 9 + kh * 3);
                                    if (wz > 0) acc += x[xr + wz - 1] * w[wr + 0];
                                    acc += x[xr + wz] * w[wr + 1];
                                    if (wz + 1 < w_sp) acc += x[xr + wz + 1] * w[wr + 2];
                                }
                            }
                        }
                        y[(size_t)co * dhw + (size_t)dx * hw + (size_t)hy * w_sp + wz] = acc;
                    }
                }
            }
        }
    });
    return 0;
}

RAD_API int rad_3d_channel_ln_silu(void*, const float* x, const float* gamma, const float* beta, float* y, int c, int spatial, float eps, int do_silu) {
    if (!x || !y || c <= 0 || spatial <= 0) return 0;
    rad_cpu::parallel_for(spatial, [&](int p0, int p1) {
        for (int pos = p0; pos < p1; ++pos) {
            float sum = 0.0f;
            for (int ci = 0; ci < c; ++ci) sum += x[(size_t)ci * spatial + pos];
            float mean = sum / (float)c;
            float sq = 0.0f;
            for (int ci = 0; ci < c; ++ci) { float d = x[(size_t)ci * spatial + pos] - mean; sq += d * d; }
            float inv = 1.0f / std::sqrt(sq / (float)c + eps);
            for (int ci = 0; ci < c; ++ci) {
                float v = (x[(size_t)ci * spatial + pos] - mean) * inv;
                if (gamma) v *= gamma[ci];
                if (beta) v += beta[ci];
                if (do_silu) v = v / (1.0f + std::exp(-v));
                y[(size_t)ci * spatial + pos] = v;
            }
        }
    });
    return 0;
}

RAD_API int rad_3d_pixel_shuffle3d(void*, const float* x, float* y, int c_out, int d, int h, int w_sp) {
    if (!x || !y || c_out <= 0 || d <= 0 || h <= 0 || w_sp <= 0) return 0;
    int d2 = d * 2, h2 = h * 2, w2 = w_sp * 2;
    size_t in_sp = (size_t)d * h * w_sp;
    size_t out_sp = (size_t)d2 * h2 * w2;
    for (int co = 0; co < c_out; ++co) {
        for (int od = 0; od < d2; ++od) {
            for (int oh = 0; oh < h2; ++oh) {
                for (int ow = 0; ow < w2; ++ow) {
                    int sub = ((od & 1) << 2) | ((oh & 1) << 1) | (ow & 1);
                    int ci = co * 8 + sub;
                    size_t in_idx = (size_t)ci * in_sp + (size_t)(((od >> 1) * h + (oh >> 1)) * w_sp + (ow >> 1));
                    size_t out_idx = (size_t)co * out_sp + (size_t)((od * h2 + oh) * w2 + ow);
                    y[out_idx] = x[in_idx];
                }
            }
        }
    }
    return 0;
}

RAD_API int rad_3d_strided_gated_add(void*, float* h, const float* u, const float* gate_buf, int n_rows, int dim, int gate_stride, int gate_offset) {
    if (!h || !u || !gate_buf || n_rows <= 0 || dim <= 0) return 0;
    for (int row = 0; row < n_rows; ++row) {
        float* hr = h + (size_t)row * dim;
        const float* ur = u + (size_t)row * dim;
        const float* gr = gate_buf + (size_t)row * gate_stride + gate_offset;
        for (int c = 0; c < dim; ++c) hr[c] += gr[c] * ur[c];
    }
    return 0;
}
RAD_API int rad_llm_gqa_tree_dpos_multi(void*, const float*, const uint16_t* const*, const uint16_t* const*, const int*, const int*, const int*, const uint64_t*, float*, const int*, int, int, int, int, int, int, float, int) { return 1; }
RAD_API int rad_llm_qk_norm_rope_kv_multi(void*, float*, float*, const float*, const float*, const float*, uint16_t* const*, uint16_t* const*, const int*, const int*, const int*, const int*, const int*, int, int, int, int, int, int, float, float, int, float, int) { return 1; }
RAD_API int rad_llm_gdn_recur_chain_multi_roll(void*, const float*, const float*, const float*, const float*, const int*, const int*, const float*, const float*, float*, const float*, const float*, const float*, const float*, const float*, const float*, float* const*, float* const*, const int*, const int*, float*, int, int, int, int, int, int, float) { return 1; }
RAD_API int rad_llm_gdn_recur_tree_roll(void*, const float*, const float*, const float*, const float*, const int*, const int*, const float*, const float*, float*, const float*, const float*, const float*, const float*, const float*, const float*, float*, float*, float*, const int*, float*, int, int, int, int, int, int, float) { return 1; }
RAD_API int rad_llm_q2u_subset_pack(void*, const uint8_t*, int, int, const int*, int, int) { return -1; }
RAD_API int rad_llm_lm_head_screen_sample(void*, const uint8_t*, int, const void*, const float*, int, int, int, int, int, float, float, int, float, float, uint64_t, int*, float*) { return -1; }

RAD_API int rad_rmsnorm(void*, const float* x, const float* w, float* y, int n, float eps) {
    rad_cpu::rmsnorm_row(x, w, y, n, eps, 0.0f);
    return 0;
}

RAD_API int rad_rmsnorm_batch(void*, const float* x, const float* w, float* y, int n, int b, float eps) {
    for (int t = 0; t < b; ++t) rad_cpu::rmsnorm_row(x + (size_t)t * n, w, y + (size_t)t * n, n, eps, 0.0f);
    return 0;
}

RAD_API int rad_vec_add(void*, const float* a, const float* b, float* y, int n) {
    for (int i = 0; i < n; ++i) y[i] = a[i] + b[i];
    return 0;
}

RAD_API int rad_copy_f32(void*, const float* src, float* dst, int n) {
    std::memcpy(dst, src, (size_t)n * sizeof(float));
    return 0;
}

RAD_API int rad_zero_f32(void*, float* ptr, int n) {
    std::memset(ptr, 0, (size_t)n * sizeof(float));
    return 0;
}

RAD_API int rad_layernorm_f32(void*, const float* x, const float* w, const float* bias, float* y, int n, int rows, float eps) {
    for (int r = 0; r < rows; ++r) {
        const float* xr = x + (size_t)r * n;
        float* yr = y + (size_t)r * n;
        float mu = 0.0f;
        for (int i = 0; i < n; ++i) mu += xr[i];
        mu /= (float)n;
        float var = 0.0f;
        for (int i = 0; i < n; ++i) { float d = xr[i] - mu; var += d * d; }
        float inv = 1.0f / std::sqrt(var / (float)n + eps);
        for (int i = 0; i < n; ++i) {
            float v = (xr[i] - mu) * inv;
            if (w) v *= w[i];
            if (bias) v += bias[i];
            yr[i] = v;
        }
    }
    return 0;
}

RAD_API int rad_gelu_f32(void*, float* x, size_t n) {
    const float k = 0.7978845608028654f;
    for (size_t i = 0; i < n; ++i) {
        float v = x[i];
        x[i] = 0.5f * v * (1.0f + std::tanh(k * (v + 0.044715f * v * v * v)));
    }
    return 0;
}

RAD_API int rad_ls_res_add_f32(void*, float* x, const float* delta, const float* ls_w, int n, int rows) {
    for (int r = 0; r < rows; ++r) {
        float* xr = x + (size_t)r * n;
        const float* dr = delta + (size_t)r * n;
        for (int i = 0; i < n; ++i) xr[i] += dr[i] * ls_w[i];
    }
    return 0;
}

RAD_API int rad_llm_head_gate_mul(void* s, float* attn_out, const float* gate_logits, void* out_q8, int n_head, int dh, int b, int write_q8) {
    if ((write_q8 == 2 || write_q8 == 3) && out_q8) {
        size_t tot = (size_t)b * (size_t)n_head * (size_t)dh;
        for (size_t i = 0; i < tot; ++i) attn_out[i] *= rad_cpu::sigmoid_f(gate_logits[i]);
        rad_quantize_q8_1(s, attn_out, out_q8, n_head * dh, b);
        return 0;
    }
    for (int t = 0; t < b; ++t) {
        for (int h = 0; h < n_head; ++h) {
            float g = rad_cpu::sigmoid_f(gate_logits[(size_t)t * n_head + h]);
            float* dst = attn_out + ((size_t)t * n_head + h) * dh;
            for (int d = 0; d < dh; ++d) dst[d] *= g;
        }
    }
    if (write_q8 && out_q8) rad_quantize_q8_1(s, attn_out, out_q8, n_head * dh, b);
    return 0;
}

RAD_API int rad_llm_q_gate_split(void*, const float* q_full, float* q_out, float* gate_out, int n_head, int dh, int b) {
    for (int t = 0; t < b; ++t) {
        for (int h = 0; h < n_head; ++h) {
            const float* src = q_full + ((size_t)t * n_head + h) * (size_t)(2 * dh);
            std::memcpy(q_out + ((size_t)t * n_head + h) * dh, src, (size_t)dh * sizeof(float));
            if (gate_out) std::memcpy(gate_out + ((size_t)t * n_head + h) * dh, src + dh, (size_t)dh * sizeof(float));
        }
    }
    return 0;
}

RAD_API int rad_llm_elem_gate_mul(void*, float* attn_out, const float* gate, int n, int b) {
    if (n < 0) return 1;
    size_t tot = (size_t)n * (size_t)b;
    for (size_t i = 0; i < tot; ++i) attn_out[i] *= rad_cpu::sigmoid_f(gate[i]);
    return 0;
}

RAD_API int rad_cache_clear() { return 0; }

RAD_API int rad_llm_topk64_rows(void*, const float* logits, float* out_vals, int* out_ids, int vocab_size, int n_rows) {
    int k = std::min(64, vocab_size);
    rad_cpu::parallel_for(n_rows, [&](int r0, int r1) {
        float bv[64];
        int bi[64];
        for (int r = r0; r < r1; ++r) {
            const float* row = logits + (size_t)r * vocab_size;
            for (int i = 0; i < 64; ++i) { bv[i] = -1e30f; bi[i] = 0; }
            for (int i = 0; i < vocab_size; ++i) {
                float v = row[i];
                if (v > bv[k - 1]) {
                    int pos = k - 1;
                    while (pos > 0 && v > bv[pos - 1]) {
                        bv[pos] = bv[pos - 1];
                        bi[pos] = bi[pos - 1];
                        --pos;
                    }
                    bv[pos] = v;
                    bi[pos] = i;
                }
            }
            for (int i = 0; i < 64; ++i) {
                out_vals[(size_t)r * 64 + i] = bv[i];
                out_ids[(size_t)r * 64 + i] = bi[i];
            }
        }
    });
    return 0;
}

RAD_API int rad_llm_silu(void*, float* x, int n) {
    for (int i = 0; i < n; ++i) x[i] = rad_cpu::silu_f(x[i]);
    return 0;
}

RAD_API int rad_llm_situ_mul(void*, const float* gate, const float* up, float* out, int n, float beta) {
    for (int i = 0; i < n; ++i) {
        float g = gate[i];
        out[i] = (g * rad_cpu::sigmoid_f(beta * g)) * up[i];
    }
    return 0;
}

RAD_API int rad_llm_mtp_pre_fc(void*, const float* emb, const float* hid, const float* w_emb, const float* w_hid, float* out_concat, int n_embd, int b, float eps, float offset) {
    for (int t = 0; t < b; ++t) {
        float* dst = out_concat + (size_t)t * (size_t)(2 * n_embd);
        rad_cpu::rmsnorm_row(emb + (size_t)t * n_embd, w_emb, dst, n_embd, eps, offset);
        rad_cpu::rmsnorm_row(hid + (size_t)t * n_embd, w_hid, dst + n_embd, n_embd, eps, offset);
    }
    return 0;
}

RAD_API int rad_llm_ple_conv_commit(void*, const float* gv_normed, const int* d_path, float* conv_state, int hc_dim, int hist, int n_acc) {
    if (hist <= 0 || n_acc <= 0) return 0;
    std::vector<float> ns((size_t)hist);
    for (int c = 0; c < hc_dim; ++c) {
        for (int h = 0; h < hist; ++h) {
            int pos = n_acc + h - hist;
            ns[h] = (pos >= 0) ? gv_normed[(size_t)d_path[pos] * hc_dim + c]
                               : conv_state[(size_t)(hist + pos) * hc_dim + c];
        }
        for (int h = 0; h < hist; ++h) {
            conv_state[(size_t)h * hc_dim + c] = ns[h];
        }
    }
    return 0;
}

RAD_API int rad_llm_gdn_conv_silu_multi(void* s, const float* qkv, const float* conv_w, float* const* conv_ptrs, float* qkv_out, int conv_dim, int d_conv, int b) {
    for (int t = 0; t < b; ++t) {
        rad_llm_gdn_conv_silu(s, qkv + (size_t)t * conv_dim, conv_w, conv_ptrs[t], qkv_out + (size_t)t * conv_dim, conv_dim, d_conv, 1);
    }
    return 0;
}

RAD_API int rad_llm_gdn_recur_norm_gate_multi(void* s, const float* qkv_conv, const float* z, const float* alpha, const float* beta, const float* ssm_a, const float* ssm_dt, const float* ssm_norm, float* const* ssm_ptrs, float* out, int n_k_heads, int n_v_heads, int head_dim, int b, float eps) {
    int qkv_dim = (2 * n_k_heads + n_v_heads) * head_dim;
    int v_dim = n_v_heads * head_dim;
    for (int t = 0; t < b; ++t) {
        rad_llm_gdn_recur_norm_gate(s, qkv_conv + (size_t)t * qkv_dim, z + (size_t)t * v_dim, alpha + (size_t)t * n_v_heads, beta + (size_t)t * n_v_heads, ssm_a, ssm_dt, ssm_norm, ssm_ptrs[t], out + (size_t)t * v_dim, n_k_heads, n_v_heads, head_dim, 1, eps);
    }
    return 0;
}

RAD_API int rad_llm_kv_store_f16_multi(void*, const float* k_in, const float* v_in, uint16_t* const* k_ptrs, uint16_t* const* v_ptrs, const int* d_kv_pos, int b, int n_head_kv, int dh, int max_ctx) {
    int kv_dim = n_head_kv * dh;
    for (int t = 0; t < b; ++t) {
        int pos = d_kv_pos[t];
        if (pos < 0 || pos >= max_ctx) continue;
        const float* kt = k_in + (size_t)t * kv_dim;
        const float* vt = v_in + (size_t)t * kv_dim;
        for (int h = 0; h < n_head_kv; ++h) {
            uint16_t* kd = k_ptrs[t] + ((size_t)h * max_ctx + pos) * dh;
            uint16_t* vd = v_ptrs[t] + ((size_t)h * max_ctx + pos) * dh;
            for (int d = 0; d < dh; ++d) {
                kd[d] = rad_cpu::f32_to_f16(kt[(size_t)h * dh + d]);
                vd[d] = rad_cpu::f32_to_f16(vt[(size_t)h * dh + d]);
            }
        }
    }
    return 0;
}

RAD_API int rad_llm_gqa_decode_f16_multi(void* s, const float* q, const uint16_t* const* k_ptrs, const uint16_t* const* v_ptrs, float* out, const int* d_kv_pos, int b, int n_head, int n_head_kv, int dh, int max_ctx, int swa_window, float softcap) {
    int q_dim = n_head * dh;
    for (int t = 0; t < b; ++t) {
        rad_llm_gqa_decode(s, q + (size_t)t * q_dim, k_ptrs[t], v_ptrs[t], out + (size_t)t * q_dim, d_kv_pos[t] + 1, n_head, n_head_kv, dh, max_ctx, swa_window, softcap);
    }
    return 0;
}

RAD_API int rad_llm_gu_act_q8_b1(void* s, const uint8_t* w_gate, const uint8_t* w_up, const void* xq, void* out_q8, int n_ff, int k_dim, int act_kind) {
    std::vector<float> g((size_t)n_ff);
    std::vector<float> u((size_t)n_ff);
    rad_gemm_q4_0_sudot4(s, w_gate, xq, g.data(), n_ff, k_dim, 1);
    rad_gemm_q4_0_sudot4(s, w_up, xq, u.data(), n_ff, k_dim, 1);
    std::vector<float> act((size_t)n_ff);
    for (int i = 0; i < n_ff; ++i) {
        if (act_kind == 3) {
            float gc = std::min(g[i], 10.0f);
            float uc = std::max(-10.0f, std::min(u[i], 10.0f));
            act[i] = rad_cpu::silu_f(gc) * uc;
        } else {
            float a = (act_kind == 1) ? rad_cpu::gelu_f(g[i]) : rad_cpu::silu_f(g[i]);
            act[i] = a * u[i];
        }
    }
    rad_quantize_q8_1(s, act.data(), out_q8, n_ff, 1);
    return 0;
}

RAD_API int rad_softcap_argmax(void*, float* logits, float cap, int n_unpadded, int* out_tok) {
    int best = 0;
    float bv = -1e30f;
    for (int i = 0; i < n_unpadded; ++i) {
        float v = logits[i];
        if (cap > 0.0f) {
            v = cap * std::tanh(v / cap);
            logits[i] = v;
        }
        if (v > bv) {
            bv = v;
            best = i;
        }
    }
    if (out_tok) *out_tok = best;
    return 0;
}

RAD_API int rad_softcap_argmax_batch(void* s, float* logits, float cap, int vocab_padded, int n_unpadded, int* out_toks, int b) {
    for (int t = 0; t < b; ++t) {
        rad_softcap_argmax(s, logits + (size_t)t * (size_t)vocab_padded, cap, n_unpadded, out_toks ? (out_toks + t) : nullptr);
    }
    return 0;
}

RAD_API int rad_logits_topk64_batch(void*, const float* logits, int vocab_padded, int n_unpadded, float* out_vals, int* out_ids, int b) {
    int k = std::min(64, n_unpadded);
    rad_cpu::parallel_for(b, [&](int t0, int t1) {
        float bv[64];
        int bi[64];
        for (int t = t0; t < t1; ++t) {
            const float* row = logits + (size_t)t * (size_t)vocab_padded;
            for (int i = 0; i < 64; ++i) { bv[i] = -1e30f; bi[i] = 0; }
            for (int i = 0; i < n_unpadded; ++i) {
                float v = row[i];
                if (v > bv[k - 1]) {
                    int pos = k - 1;
                    while (pos > 0 && v > bv[pos - 1]) {
                        bv[pos] = bv[pos - 1];
                        bi[pos] = bi[pos - 1];
                        --pos;
                    }
                    bv[pos] = v;
                    bi[pos] = i;
                }
            }
            for (int i = 0; i < 64; ++i) {
                out_vals[(size_t)t * 64 + i] = bv[i];
                out_ids[(size_t)t * 64 + i] = bi[i];
            }
        }
    });
    return 0;
}

RAD_API int rad_llm_bf16_suppress(int) { return 0; }
RAD_API void rad_llm_nvfp4_allow_w(const void*) {}
RAD_API void rad_llm_nvfp3_allow_w(const void*) {}
RAD_API int rad_llm_hc_ring_prefill(void*, int, const float*, const float*, const float*, const float*, float*, float*, const float*, const uint8_t*, int, int, int, const uint8_t*, int, float*, void*, int, int, int, float, int) { return 1; }
RAD_API void rad_llm_qsa_kmx_invalidate(const void*) {}
RAD_API int rad_llm_ple_conv_commit_multi(
    void*, const float* gv_normed, const int* d_path,
    float* const* conv_ptrs, const int* offs, const int* accs,
    int hc_dim, int hist, int n_users)
{
    if (n_users <= 0 || n_users > 16 || hist <= 0 || hist > 16 || hc_dim <= 0) return 1;
    std::vector<float> ns((size_t)hist);
    for (int u = 0; u < n_users; ++u) {
        int n_acc = accs[u];
        if (n_acc <= 0) continue;
        const float* gv = gv_normed + (size_t)offs[u] * (size_t)hc_dim;
        float* cs = conv_ptrs[u];
        for (int c = 0; c < hc_dim; ++c) {
            for (int h = 0; h < hist; ++h) {
                int pos = n_acc + h - hist;
                ns[h] = (pos >= 0) ? gv[(size_t)d_path[pos] * (size_t)hc_dim + c]
                                   : cs[(size_t)(hist + pos) * (size_t)hc_dim + c];
            }
            for (int h = 0; h < hist; ++h) {
                cs[(size_t)h * (size_t)hc_dim + c] = ns[h];
            }
        }
    }
    return 0;
}

RAD_API int rad_llm_ple_conv_add_tree_multi(
    void*, const float* gv, const float* gv_normed, const float* conv_w,
    const float* const* conv_ptrs, const int* offs, const int* lens, const int* d_parent,
    float* streams, int hc_dim, int kern, int dil, int n_users, int max_ku)
{
    int nu = n_users < 0 ? -n_users : n_users;
    if (nu < 1 || nu > 16 || max_ku <= 0 || kern <= 0 || kern > 8 || hc_dim <= 0) return 1;
    int hist = (kern - 1) * dil;
    int taps[8];
    for (int u = 0; u < nu; ++u) {
        const float* cs = conv_ptrs[u];
        size_t off_e = (size_t)offs[u] * (size_t)hc_dim;
        int lu = lens[u];
        for (int t = 0; t < lu; ++t) {
            int cur = t;
            taps[kern - 1] = cur;
            for (int step = 1; step <= hist; ++step) {
                cur = (cur >= 0) ? d_parent[cur] : (cur - 1);
                if ((step % dil) == 0) taps[kern - 1 - (step / dil)] = cur;
            }
            for (int c = 0; c < hc_dim; ++c) {
                const float* cw = conv_w + (size_t)c * (size_t)kern;
                float acc = 0.0f;
                for (int k = 0; k < kern; ++k) {
                    int nid = taps[k];
                    float v = (nid >= 0) ? gv_normed[off_e + (size_t)nid * (size_t)hc_dim + c]
                                         : ((hist + nid >= 0 && hist + nid < hist) ? cs[(size_t)(hist + nid) * (size_t)hc_dim + c] : 0.0f);
                    acc += v * cw[k];
                }
                size_t idx = off_e + (size_t)t * (size_t)hc_dim + c;
                streams[idx] += gv[idx] + acc / (1.0f + std::exp(-acc));
            }
        }
    }
    return 0;
}

RAD_API int rad_llm_qsa_prep_k_multi(
    void*, const float* k_raw_in, const float* k_norm_w,
    uint16_t* const* kr_ptrs, uint16_t* const* kp_ptrs, const int* offs, const int* lens,
    const int* d_pos, const int* d_kv_pos, int n_users, int idx_dim, int kpool,
    int rope_dim, int max_ctx, float rope_theta, float eps, int neox, float norm_offset)
{
    int nu = n_users < 0 ? -n_users : n_users;
    if (nu < 1 || nu > 16 || idx_dim != 128 || kpool < 2 || kpool > 16) return 1;
    int pool_cap = (max_ctx + kpool - 1) / kpool + 16;
    float log_th = std::log(rope_theta);
    float inv_kp = 1.0f / (float)kpool;
    float sm_v[128];
    for (int u = 0; u < nu; ++u) {
        uint16_t* k_raw = kr_ptrs[u];
        int8_t* kp_q = reinterpret_cast<int8_t*>(kp_ptrs[u]);
        float* kp_s = reinterpret_cast<float*>(kp_q + (size_t)pool_cap * (size_t)idx_dim);
        int ku = lens[u], off = offs[u];
        for (int lt = 0; lt < ku; ++lt) {
            int t = off + lt, kv_pos = d_kv_pos[t];
            if (kv_pos < 0 || kv_pos >= max_ctx) continue;
            const float* kin = k_raw_in + (size_t)t * (size_t)idx_dim;
            uint16_t* kdst = k_raw + (size_t)(kv_pos & 16383) * (size_t)idx_dim;
            for (int d = 0; d < idx_dim; ++d) kdst[d] = rad_cpu::f32_to_f16(kin[d]);
            if (((kv_pos + 1) % kpool) == 0) {
                int blk = kv_pos / kpool, base_kv = blk * kpool;
                int p0 = std::max(0, d_pos[t] - (kpool - 1));
                float sq = 0.0f;
                for (int d = 0; d < idx_dim; ++d) {
                    float acc = kin[d];
                    for (int m = 0; m < kpool - 1; ++m) acc += rad_cpu::f16_to_f32(k_raw[(size_t)((base_kv + m) & 16383) * (size_t)idx_dim + d]);
                    float v = acc * inv_kp;
                    sm_v[d] = v;
                    sq += v * v;
                }
                if (k_norm_w != nullptr) {
                    float inv = 1.0f / std::sqrt(sq / (float)idx_dim + eps);
                    for (int d = 0; d < idx_dim; ++d) sm_v[d] = sm_v[d] * inv * (k_norm_w[d] + norm_offset);
                }
                int half_r = rope_dim >> 1, half_dh = idx_dim >> 1;
                float inv_d = -2.0f / (float)(neox == 2 ? idx_dim : rope_dim);
                for (int i = 0; i < half_r; ++i) {
                    float ang = (float)p0 * std::exp(log_th * ((float)i * inv_d));
                    float s_v = std::sin(ang), c_v = std::cos(ang);
                    int i0 = (neox == 2) ? i : (neox ? i : (2 * i));
                    int i1 = (neox == 2) ? (i + half_dh) : (neox ? (i + half_r) : (2 * i + 1));
                    float x0 = sm_v[i0], x1 = sm_v[i1];
                    sm_v[i0] = x0 * c_v - x1 * s_v;
                    sm_v[i1] = x0 * s_v + x1 * c_v;
                }
                float am = 0.0f;
                for (int d = 0; d < idx_dim; ++d) am = std::max(am, std::fabs(sm_v[d]));
                float so = (am > 1e-12f) ? (am / 127.0f) : 0.0f;
                float is = (am > 1e-12f) ? (127.0f / am) : 0.0f;
                int8_t* dq = kp_q + (size_t)blk * (size_t)idx_dim;
                for (int d = 0; d < idx_dim; ++d) {
                    int qv = (int)std::lrintf(sm_v[d] * is);
                    dq[d] = (int8_t)(qv > 127 ? 127 : (qv < -127 ? -127 : qv));
                }
                kp_s[blk] = so;
            }
        }
    }
    return 0;
}

RAD_API int rad_llm_multi_dev_ptrs_supported() { return 1; }
RAD_API int rad_llm_gemm_q4_f32_try(void*, const uint8_t*, const float*, float*, int, int, int) { return 1; }
RAD_API int rad_llm_gemm_q8_f32_try(void*, const uint8_t*, const float*, float*, int, int, int) { return 1; }
RAD_API int rad_llm_tq_store_kv_multi_dev(void*, const float*, const float*, uint32_t* const*, uint32_t* const*, const int*, const int*, const int*, int, int, int, int, int) { return 1; }
RAD_API int rad_llm_gqa_batch_tq_dpos_multi(void*, const float*, const uint32_t* const*, const uint32_t* const*, const int*, const int*, const int*, const uint64_t*, float*, const int*, int, int, int, int, int, int, float, int, int) { return 1; }
RAD_API int rad_llm_qsa_prep_k_multi_caps(void*, const float*, const float*, uint16_t* const*, uint16_t* const*, const int*, const int*, const uint64_t*, const int*, const int*, int, int, int, int, float, float, int, float) { return 1; }
RAD_API int rad_llm_moe_ep_mask(void*, int* d_itop, float* d_wtop, int total_pairs, int exp_start, int exp_count) {
    for (int i = 0; i < total_pairs; ++i) { int e = d_itop[i]; if (e >= exp_start && e < exp_start + exp_count) d_itop[i] = e - exp_start; else { d_itop[i] = -1; d_wtop[i] = 0.0f; } }
    return 0;
}

static inline float cpu_dsv41_yarn_angle(int pos, int ri, int rope_dim, float theta, int orig_len, float factor) {
    float freq = std::exp2(-((float)(2 * ri) / (float)rope_dim) * std::log2(theta));
    if (orig_len > 0 && factor > 1.0f) {
        float orig_ctx = (float)orig_len;
        float inv_2logt = 0.5f / std::log(theta);
        float low = std::max(std::floor((float)rope_dim * std::log(orig_ctx / (32.0f * 6.2831853f)) * inv_2logt), 0.0f);
        float high = std::min(std::ceil((float)rope_dim * std::log(orig_ctx / 6.2831853f) * inv_2logt), (float)(rope_dim - 1));
        float ramp = std::min(std::max(((float)ri - low) / std::max(high - low, 0.001f), 0.0f), 1.0f);
        freq = (freq / factor) * ramp + freq * (1.0f - ramp);
    }
    return (float)pos * freq;
}

RAD_API int rad_llm_dsv41_mhc_pre_mix(
    void*, const float* streams, float* h_coeff, const float* hc_base, const float* hc_scale,
    const float* prev_pre, const float* norm_w, float* next_pre, float* norm_out,
    int d, int b, float rms_eps, float hc_eps
) {
    int d4 = d * 4;
    for (int mr = 0; mr < b; ++mr) {
        const float* sr = streams + (size_t)mr * d4;
        double ss4 = 0.0;
        for (int i = 0; i < d4; ++i) ss4 += (double)sr[i] * (double)sr[i];
        float rsq4 = 1.0f / std::sqrt((float)(ss4 / (double)d4) + rms_eps);
        for (int c = 0; c < 24; ++c) {
            int sc_idx = (c < 4) ? 0 : ((c < 8) ? 1 : 2);
            float val = (h_coeff[(size_t)mr * 24 + c] * rsq4) * hc_scale[sc_idx] + hc_base[c];
            h_coeff[(size_t)mr * 24 + c] = val;
            if (c < 4 && next_pre) {
                next_pre[(size_t)mr * 4 + c] = 1.0f / (1.0f + std::exp(-val)) + hc_eps;
            }
        }
        float p[4];
        for (int r = 0; r < 4; ++r) p[r] = prev_pre ? prev_pre[(size_t)mr * 4 + r] : ((r == 0) ? 1.0f : 0.0f);
        float* yo = norm_out + (size_t)mr * d;
        double ss = 0.0;
        for (int i = 0; i < d; ++i) {
            float v = p[0] * sr[i] + p[1] * sr[d + i] + p[2] * sr[2 * d + i] + p[3] * sr[3 * d + i];
            yo[i] = v;
            ss += (double)v * (double)v;
        }
        float inv = 1.0f / std::sqrt((float)(ss / (double)d) + rms_eps);
        for (int i = 0; i < d; ++i) yo[i] = yo[i] * inv * norm_w[i];
    }
    return 0;
}

RAD_API int rad_llm_dsv41_mhc_sinkhorn_mix(
    void*, float* streams, float* branch_io, const float* h_coeff,
    int d, int b, int sinkhorn_iters, float hc_eps
) {
    for (int mr = 0; mr < b; ++mr) {
        float* sr = streams + (size_t)mr * 4 * d;
        if (sinkhorn_iters < 0) {
            const float* src = branch_io + (size_t)mr * d;
            for (int r = 0; r < 4; ++r) std::memcpy(sr + (size_t)r * d, src, (size_t)d * sizeof(float));
            continue;
        }
        if (sinkhorn_iters == 0) {
            float* dst = branch_io + (size_t)mr * d;
            for (int i = 0; i < d; ++i) dst[i] = 0.25f * (sr[i] + sr[d + i] + sr[2 * d + i] + sr[3 * d + i]);
            continue;
        }
        const float* hc = h_coeff + (size_t)mr * 24;
        float sp[4];
        for (int k = 0; k < 4; ++k) sp[k] = 2.0f / (1.0f + std::exp(-hc[4 + k]));
        float m[4][4];
        for (int r = 0; r < 4; ++r) {
            float rmax = hc[8 + r * 4];
            for (int c = 1; c < 4; ++c) rmax = std::max(rmax, hc[8 + r * 4 + c]);
            float rs = 0.0f;
            for (int c = 0; c < 4; ++c) { m[r][c] = std::exp(hc[8 + r * 4 + c] - rmax); rs += m[r][c]; }
            float inv = 1.0f / rs;
            for (int c = 0; c < 4; ++c) m[r][c] = m[r][c] * inv + hc_eps;
        }
        for (int c = 0; c < 4; ++c) {
            float inv = 1.0f / (m[0][c] + m[1][c] + m[2][c] + m[3][c] + hc_eps);
            for (int r = 0; r < 4; ++r) m[r][c] *= inv;
        }
        for (int it = 1; it < sinkhorn_iters; ++it) {
            for (int r = 0; r < 4; ++r) {
                float inv = 1.0f / (m[r][0] + m[r][1] + m[r][2] + m[r][3] + hc_eps);
                for (int c = 0; c < 4; ++c) m[r][c] *= inv;
            }
            for (int c = 0; c < 4; ++c) {
                float inv = 1.0f / (m[0][c] + m[1][c] + m[2][c] + m[3][c] + hc_eps);
                for (int r = 0; r < 4; ++r) m[r][c] *= inv;
            }
        }
        const float* br = branch_io + (size_t)mr * d;
        for (int i = 0; i < d; ++i) {
            float x0 = sr[i], x1 = sr[d + i], x2 = sr[2 * d + i], x3 = sr[3 * d + i];
            float bv = br[i];
            for (int r = 0; r < 4; ++r) {
                sr[r * d + i] = m[0][r] * x0 + m[1][r] * x1 + m[2][r] * x2 + m[3][r] * x3 + sp[r] * bv;
            }
        }
    }
    return 0;
}

RAD_API int rad_llm_dsv41_engram_gate(
    void*, float* streams, const float* kv, const float* gate_w,
    int d, int b, float rms_eps
) {
    for (int mr = 0; mr < b; ++mr) {
        const float* vr = kv + ((size_t)mr * 5 + 4) * d;
        for (int r = 0; r < 4; ++r) {
            float* sr = streams + ((size_t)mr * 4 + r) * d;
            const float* kr = kv + ((size_t)mr * 5 + r) * d;
            const float* gw = gate_w + (size_t)r * d;
            double qss = 0.0, kss = 0.0;
            for (int i = 0; i < d; ++i) {
                qss += (double)sr[i] * (double)sr[i];
                kss += (double)kr[i] * (double)kr[i];
            }
            float qinv = 1.0f / std::sqrt((float)(qss / (double)d) + rms_eps);
            float kinv = 1.0f / std::sqrt((float)(kss / (double)d) + rms_eps);
            double dot = 0.0;
            for (int i = 0; i < d; ++i) dot += (double)(sr[i] * qinv) * (double)(kr[i] * kinv) * (double)gw[i];
            float sc = (float)dot / std::sqrt((float)d);
            float sc_s = std::copysign(std::sqrt(std::max(std::fabs(sc), 1e-6f)), sc);
            float gate = 1.0f / (1.0f + std::exp(-sc_s));
            for (int i = 0; i < d; ++i) sr[i] += gate * vr[i];
        }
    }
    return 0;
}

RAD_API int rad_llm_dsv41_kv_prep(
    void*, float* q, const float* kv_in, const float* kv_norm_w, uint16_t* k_local_f16,
    const float* comp_kv_in, const float* comp_gate_in, uint16_t* comp_raw_kv_f16, uint16_t* comp_raw_gate_f16,
    const float* comp_norm_w, uint16_t* comp_kv_f16,
    int n_head, int head_dim, int rope_dim, int start_pos, int b, int raw_ring, int comp_ratio,
    float rope_theta, int yarn_orig, float yarn_factor, float rms_eps
) {
    int half_r = rope_dim >> 1;
    int roff = head_dim - rope_dim;
    if (q && rope_dim > 0) {
        for (int mr = 0; mr < b; ++mr) {
            for (int h = 0; h < n_head; ++h) {
                float* qh = q + ((size_t)mr * n_head + h) * head_dim + roff;
                for (int ri = 0; ri < half_r; ++ri) {
                    float ang = cpu_dsv41_yarn_angle(start_pos + mr, ri, rope_dim, rope_theta, yarn_orig, yarn_factor);
                    float sn = std::sin(ang), cs = std::cos(ang);
                    float x0 = qh[2 * ri], x1 = qh[2 * ri + 1];
                    qh[2 * ri] = x0 * cs - x1 * sn;
                    qh[2 * ri + 1] = x0 * sn + x1 * cs;
                }
            }
        }
    }
    std::vector<float> tmp((size_t)head_dim);
    auto norm_rope_store = [&](const float* src, const float* nw, uint16_t* dst_base, int rope_pos, int dst_idx) {
        double ss = 0.0;
        for (int i = 0; i < head_dim; ++i) ss += (double)src[i] * (double)src[i];
        float inv = 1.0f / std::sqrt((float)(ss / (double)head_dim) + rms_eps);
        for (int i = 0; i < head_dim; ++i) tmp[i] = src[i] * inv * nw[i];
        for (int ri = 0; ri < half_r; ++ri) {
            float ang = cpu_dsv41_yarn_angle(rope_pos, ri, rope_dim, rope_theta, yarn_orig, yarn_factor);
            float sn = std::sin(ang), cs = std::cos(ang);
            float x0 = tmp[roff + 2 * ri], x1 = tmp[roff + 2 * ri + 1];
            tmp[roff + 2 * ri] = x0 * cs - x1 * sn;
            tmp[roff + 2 * ri + 1] = x0 * sn + x1 * cs;
        }
        uint16_t* dst = dst_base + (size_t)dst_idx * head_dim;
        for (int i = 0; i < head_dim; ++i) dst[i] = rad_cpu::f32_to_f16(tmp[i]);
    };
    if (kv_in && kv_norm_w && k_local_f16) {
        for (int mr = 0; mr < b; ++mr) {
            int pos = start_pos + mr;
            norm_rope_store(kv_in + (size_t)mr * head_dim, kv_norm_w, k_local_f16, pos, raw_ring > 0 ? (pos % raw_ring) : pos);
        }
    }
    if (comp_kv_in && comp_norm_w && comp_kv_f16 && comp_ratio > 0) {
        if (comp_ratio == 1) {
            for (int mr = 0; mr < b; ++mr) {
                int pos = start_pos + mr;
                norm_rope_store(comp_kv_in + (size_t)mr * head_dim, comp_norm_w, comp_kv_f16, pos, pos);
            }
        } else if (comp_gate_in && comp_raw_kv_f16 && comp_raw_gate_f16) {
            for (int mr = 0; mr < b; ++mr) {
                int p = (start_pos + mr) % raw_ring;
                const float* rk = comp_kv_in + (size_t)mr * head_dim;
                const float* rg = comp_gate_in + (size_t)mr * head_dim;
                uint16_t* dk = comp_raw_kv_f16 + (size_t)p * head_dim;
                uint16_t* dg = comp_raw_gate_f16 + (size_t)p * head_dim;
                for (int i = 0; i < head_dim; ++i) {
                    dk[i] = rad_cpu::f32_to_f16(rk[i]);
                    dg[i] = rad_cpu::f32_to_f16(rg[i]);
                }
            }
            int cs = start_pos / 2;
            int ce = (start_pos + b) / 2;
            std::vector<float> blended((size_t)head_dim);
            for (int c = cs; c < ce; ++c) {
                int r0 = (2 * c) % raw_ring;
                int r1 = (2 * c + 1) % raw_ring;
                const uint16_t* k0 = comp_raw_kv_f16 + (size_t)r0 * head_dim;
                const uint16_t* k1 = comp_raw_kv_f16 + (size_t)r1 * head_dim;
                const uint16_t* g0 = comp_raw_gate_f16 + (size_t)r0 * head_dim;
                const uint16_t* g1 = comp_raw_gate_f16 + (size_t)r1 * head_dim;
                for (int i = 0; i < head_dim; ++i) {
                    float sc0 = rad_cpu::f16_to_f32(g0[i]);
                    float sc1 = rad_cpu::f16_to_f32(g1[i]);
                    float mx = std::max(sc0, sc1);
                    float e0 = std::exp(sc0 - mx);
                    float e1 = std::exp(sc1 - mx);
                    float w0 = e0 / (e0 + e1);
                    blended[i] = w0 * rad_cpu::f16_to_f32(k0[i]) + (1.0f - w0) * rad_cpu::f16_to_f32(k1[i]);
                }
                norm_rope_store(blended.data(), comp_norm_w, comp_kv_f16, 2 * c, c);
            }
        }
    }
    return 0;
}

RAD_API int rad_llm_dsv41_mqa_attn(
    void*, const float* q, const uint16_t* k_local_f16, const uint16_t* comp_kv_f16,
    const float* sinks, float* out,
    int n_head, int head_dim, int rope_dim, int start_pos, int b, int raw_ring, int swa_win, int comp_ratio,
    float rope_theta, int yarn_orig, float yarn_factor, float scale
) {
    int roff = head_dim - rope_dim;
    int half_r = rope_dim >> 1;
    rad_cpu::parallel_for(b * n_head, [&](int j0, int j1) {
        std::vector<float> acc((size_t)head_dim);
        for (int job = j0; job < j1; ++job) {
            int mr = job / n_head;
            int h = job % n_head;
            int seq_len = start_pos + mr + 1;
            int p_start = (swa_win > 0 && seq_len > swa_win) ? (seq_len - swa_win) : 0;
            const float* qh = q + ((size_t)mr * n_head + h) * head_dim;
            std::fill(acc.begin(), acc.end(), 0.0f);
            float m_max = sinks ? sinks[h] : -1e30f;
            float l_sum = sinks ? 1.0f : 0.0f;
            for (int p = p_start; p < seq_len; ++p) {
                const uint16_t* kp = k_local_f16 + (size_t)(p % raw_ring) * head_dim;
                float dot = 0.0f;
                for (int i = 0; i < head_dim; ++i) dot += qh[i] * rad_cpu::f16_to_f32(kp[i]);
                dot *= scale;
                float nm = std::max(m_max, dot);
                float alpha = std::exp(m_max - nm);
                float beta = std::exp(dot - nm);
                l_sum = l_sum * alpha + beta;
                m_max = nm;
                for (int i = 0; i < head_dim; ++i) acc[i] = acc[i] * alpha + beta * rad_cpu::f16_to_f32(kp[i]);
            }
            if (comp_kv_f16 && comp_ratio > 0) {
                int n_comp = seq_len / comp_ratio;
                for (int c = 0; c < n_comp; ++c) {
                    const uint16_t* kp = comp_kv_f16 + (size_t)c * head_dim;
                    float dot = 0.0f;
                    for (int i = 0; i < head_dim; ++i) dot += qh[i] * rad_cpu::f16_to_f32(kp[i]);
                    dot *= scale;
                    float nm = std::max(m_max, dot);
                    float alpha = std::exp(m_max - nm);
                    float beta = std::exp(dot - nm);
                    l_sum = l_sum * alpha + beta;
                    m_max = nm;
                    for (int i = 0; i < head_dim; ++i) acc[i] = acc[i] * alpha + beta * rad_cpu::f16_to_f32(kp[i]);
                }
            }
            float inv = 1.0f / std::max(l_sum, 1e-20f);
            float* oh = out + ((size_t)mr * n_head + h) * head_dim;
            for (int i = 0; i < head_dim; ++i) oh[i] = acc[i] * inv;
            for (int ri = 0; ri < half_r; ++ri) {
                float ang = cpu_dsv41_yarn_angle(start_pos + mr, ri, rope_dim, rope_theta, yarn_orig, yarn_factor);
                float sn = -std::sin(ang), cs = std::cos(ang);
                float ox = oh[roff + 2 * ri], oy = oh[roff + 2 * ri + 1];
                oh[roff + 2 * ri] = ox * cs - oy * sn;
                oh[roff + 2 * ri + 1] = ox * sn + oy * cs;
            }
        }
    });
    return 0;
}

extern "C" void rad_llm_precompute_shared_gate(void*, const float*, const float*, int, int) {}
extern "C" void rad_llm_moe_defer_reduce(const float*, int) {}
extern "C" int rad_llm_moe_gu_act_grouped_sh_q4_0(void*, const uint8_t*, const uint8_t*, const void*, const int*, const int*, const int*, const int*, void*, int, int, int, int, int, int, const uint8_t*, const uint8_t*, void*, int) { return 1; }
extern "C" int rad_llm_moe_dn_grouped_sh_q4_0(void*, const uint8_t*, const void*, const float*, const int*, const int*, const int*, const int*, float*, int, int, int, int, int, const uint8_t*, const void*, float*, int) { return 1; }
extern "C" int rad_llm_lm_head_screen_sample_multi(void*, const uint8_t*, int, const void*, int, int, float, const int*, const float*, const int*, const float*, const float*, const uint64_t*, int, int*) { return 1; }

static inline float ds_cpu_tq_sign(int d, uint32_t seed) {
    uint32_t h = (uint32_t)d * 0x9e3779b1u ^ seed;
    h ^= h >> 16;
    h *= 0x85ebca6bu;
    h ^= h >> 13;
    return (h & 1u) ? 1.0f : -1.0f;
}

static inline void ds_cpu_fwht(float* v, int dh) {
    for (int len = 1; len < dh; len <<= 1) {
        for (int i = 0; i < dh; i += (len << 1)) {
            for (int j = 0; j < len; ++j) {
                float a = v[i + j];
                float b = v[i + j + len];
                v[i + j] = a + b;
                v[i + j + len] = a - b;
            }
        }
    }
    float inv = 1.0f / std::sqrt((float)dh);
    for (int i = 0; i < dh; ++i) v[i] *= inv;
}

RAD_API int rad_dstreamer_attn_f16(
    void*,
    const float* q,
    const float* k_blk,
    const float* v_blk,
    const uint16_t* k_cache,
    const uint16_t* v_cache,
    float* out,
    int kv_len,
    int blk_len,
    int n_head,
    int n_head_kv,
    int dh,
    int max_ctx,
    int attn_window
) {
    if (blk_len <= 0 || n_head <= 0 || n_head_kv <= 0 || dh <= 0) return 0;
    int group = std::max(1, n_head / n_head_kv);
    float scale = 1.0f / std::sqrt((float)dh);
    bool causal_blk = (attn_window < 0);
    int eff_win = causal_blk ? -(attn_window + 1) : attn_window;
    int lo = (eff_win > 0 && kv_len > eff_win) ? (kv_len - eff_win) : 0;
    int total_work = blk_len * n_head;
    rad_cpu::parallel_for(total_work, [&](int w0, int w1) {
        std::vector<float> acc((size_t)dh);
        for (int w = w0; w < w1; ++w) {
            int t = w / n_head;
            int h = w % n_head;
            int kh = h / group;
            const float* qh = q + ((size_t)t * n_head + h) * dh;
            std::fill(acc.begin(), acc.end(), 0.0f);
            float m = -1e30f;
            float l = 0.0f;
            if (k_cache && v_cache && kv_len > lo) {
                for (int pos = lo; pos < kv_len; ++pos) {
                    int slot = (max_ctx > 0) ? (pos % max_ctx) : pos;
                    const uint16_t* kp = k_cache + ((size_t)slot * n_head_kv + kh) * dh;
                    const uint16_t* vp = v_cache + ((size_t)slot * n_head_kv + kh) * dh;
                    float dot = 0.0f;
                    for (int d = 0; d < dh; ++d) dot += qh[d] * rad_cpu::f16_to_f32(kp[d]);
                    dot *= scale;
                    float nm = std::max(m, dot);
                    float a = (m > -1e29f) ? std::exp(m - nm) : 0.0f;
                    float b = std::exp(dot - nm);
                    l = l * a + b;
                    m = nm;
                    for (int d = 0; d < dh; ++d) acc[d] = acc[d] * a + b * rad_cpu::f16_to_f32(vp[d]);
                }
            }
            int j_end = causal_blk ? (t + 1) : blk_len;
            for (int j = 0; j < j_end; ++j) {
                const float* kp = k_blk + ((size_t)j * n_head_kv + kh) * dh;
                const float* vp = v_blk + ((size_t)j * n_head_kv + kh) * dh;
                float dot = 0.0f;
                for (int d = 0; d < dh; ++d) dot += qh[d] * kp[d];
                dot *= scale;
                float nm = std::max(m, dot);
                float a = (m > -1e29f) ? std::exp(m - nm) : 0.0f;
                float b = std::exp(dot - nm);
                l = l * a + b;
                m = nm;
                for (int d = 0; d < dh; ++d) acc[d] = acc[d] * a + b * vp[d];
            }
            float inv = (l > 0.0f) ? (1.0f / l) : 0.0f;
            float* oh = out + ((size_t)t * n_head + h) * dh;
            for (int d = 0; d < dh; ++d) oh[d] = acc[d] * inv;
        }
    });
    return 0;
}

RAD_API int rad_dstreamer_attn_tq(
    void*,
    const float* q,
    const float* k_blk,
    const float* v_blk,
    const uint32_t* k_tq,
    const uint32_t* v_tq,
    float* out,
    int kv_len,
    int blk_len,
    int n_head,
    int n_head_kv,
    int dh,
    int,
    int attn_window,
    int tq_bits
) {
    if (blk_len <= 0 || n_head <= 0 || n_head_kv <= 0 || dh <= 0) return 0;
    static const float TQ3_C[8] = {
        -2.15194f, -1.34391f, -0.75601f, -0.24509f,
         0.24509f,  0.75601f,  1.34391f,  2.15194f
    };
    static const float TQ4_C[16] = {
        -2.73259f, -2.06902f, -1.61805f, -1.25615f,
        -0.94234f, -0.65676f, -0.38805f, -0.12840f,
         0.12840f,  0.38805f,  0.65676f,  0.94234f,
         1.25615f,  1.61805f,  2.06902f,  2.73259f
    };
    int group = std::max(1, n_head / n_head_kv);
    float scale = 1.0f / std::sqrt((float)dh);
    bool causal_blk = (attn_window < 0);
    int eff_win = causal_blk ? -(attn_window + 1) : attn_window;
    int lo = (eff_win > 0 && kv_len > eff_win) ? (kv_len - eff_win) : 0;
    int dl = dh >> 5;
    int kw = 1 + dl * (tq_bits + 1);
    int vw = 1 + dl * tq_bits;
    int total_work = blk_len * n_head;
    rad_cpu::parallel_for(total_work, [&](int w0, int w1) {
        std::vector<float> q1((size_t)dh), q2((size_t)dh), o_tq((size_t)dh), o_blk((size_t)dh);
        for (int w = w0; w < w1; ++w) {
            int t = w / n_head;
            int h = w % n_head;
            int kh = h / group;
            const float* qh = q + ((size_t)t * n_head + h) * dh;
            std::fill(o_tq.begin(), o_tq.end(), 0.0f);
            float m_tq = -1e30f;
            float l_tq = 0.0f;
            if (k_tq && v_tq && kv_len > lo && (tq_bits == 3 || tq_bits == 4)) {
                for (int d = 0; d < dh; ++d) q1[d] = qh[d] * scale * ds_cpu_tq_sign(d, 0x51a7c3d9u);
                ds_cpu_fwht(q1.data(), dh);
                for (int d = 0; d < dh; ++d) q2[d] = q1[d] * ds_cpu_tq_sign(d, 0xa3f19b27u);
                ds_cpu_fwht(q2.data(), dh);
                for (int pos = lo; pos < kv_len; ++pos) {
                    const uint32_t* kp = k_tq + ((size_t)pos * n_head_kv + kh) * kw;
                    const uint32_t* vp = v_tq + ((size_t)pos * n_head_kv + kh) * vw;
                    uint16_t sk_h = (uint16_t)(kp[0] & 0xFFFFu);
                    uint16_t sr_h = (uint16_t)((kp[0] >> 16) & 0xFFFFu);
                    float sk = rad_cpu::f16_to_f32(sk_h);
                    float sr = rad_cpu::f16_to_f32(sr_h);
                    float dm = 0.0f;
                    float dr = 0.0f;
                    for (int lane = 0; lane < 32; ++lane) {
                        uint32_t lmask = 1u << lane;
                        for (int i = 0; i < dl; ++i) {
                            int d = lane * dl + i;
                            int b0 = 1 + i * tq_bits;
                            int q_idx = ((kp[b0] & lmask) ? 1 : 0)
                                      | ((kp[b0 + 1] & lmask) ? 2 : 0)
                                      | ((kp[b0 + 2] & lmask) ? 4 : 0);
                            if (tq_bits == 4) q_idx |= ((kp[b0 + 3] & lmask) ? 8 : 0);
                            float cv = (tq_bits == 3) ? TQ3_C[q_idx] : TQ4_C[q_idx];
                            dm += q1[d] * cv;
                            uint32_t qs = kp[1 + dl * tq_bits + i];
                            dr += (qs & lmask) ? q2[d] : -q2[d];
                        }
                    }
                    float dot = sk * dm + sr * dr;
                    float nm = std::max(m_tq, dot);
                    float a = (m_tq > -1e29f) ? std::exp(m_tq - nm) : 0.0f;
                    float b = std::exp(dot - nm);
                    l_tq = l_tq * a + b;
                    m_tq = nm;
                    float sv = rad_cpu::f16_to_f32((uint16_t)(vp[0] & 0xFFFFu));
                    float bsv = b * sv;
                    for (int lane = 0; lane < 32; ++lane) {
                        uint32_t lmask = 1u << lane;
                        for (int i = 0; i < dl; ++i) {
                            int d = lane * dl + i;
                            int b0 = 1 + i * tq_bits;
                            int v_idx = ((vp[b0] & lmask) ? 1 : 0)
                                      | ((vp[b0 + 1] & lmask) ? 2 : 0)
                                      | ((vp[b0 + 2] & lmask) ? 4 : 0);
                            if (tq_bits == 4) v_idx |= ((vp[b0 + 3] & lmask) ? 8 : 0);
                            float cv = (tq_bits == 3) ? TQ3_C[v_idx] : TQ4_C[v_idx];
                            o_tq[d] = o_tq[d] * a + bsv * cv;
                        }
                    }
                }
                if (l_tq > 0.0f) {
                    ds_cpu_fwht(o_tq.data(), dh);
                    for (int d = 0; d < dh; ++d) o_tq[d] *= ds_cpu_tq_sign(d, 0x51a7c3d9u);
                }
            }
            std::fill(o_blk.begin(), o_blk.end(), 0.0f);
            float m_blk = -1e30f;
            float l_blk = 0.0f;
            int j_end = causal_blk ? (t + 1) : blk_len;
            for (int j = 0; j < j_end; ++j) {
                const float* kp = k_blk + ((size_t)j * n_head_kv + kh) * dh;
                const float* vp = v_blk + ((size_t)j * n_head_kv + kh) * dh;
                float dot = 0.0f;
                for (int d = 0; d < dh; ++d) dot += qh[d] * kp[d];
                dot *= scale;
                float nm = std::max(m_blk, dot);
                float a = (m_blk > -1e29f) ? std::exp(m_blk - nm) : 0.0f;
                float b = std::exp(dot - nm);
                l_blk = l_blk * a + b;
                m_blk = nm;
                for (int d = 0; d < dh; ++d) o_blk[d] = o_blk[d] * a + b * vp[d];
            }
            float m = std::max(m_tq, m_blk);
            float w_tq = (l_tq > 0.0f) ? std::exp(m_tq - m) : 0.0f;
            float w_blk = (l_blk > 0.0f) ? std::exp(m_blk - m) : 0.0f;
            float denom = l_tq * w_tq + l_blk * w_blk;
            float inv = (denom > 0.0f) ? (1.0f / denom) : 0.0f;
            float* oh = out + ((size_t)t * n_head + h) * dh;
            for (int d = 0; d < dh; ++d) oh[d] = (o_tq[d] * w_tq + o_blk[d] * w_blk) * inv;
        }
    });
    return 0;
}

RAD_API int rad_dstreamer_gru_step(
    void*,
    const float* ih,
    const float* hh,
    const float* b_ih,
    const float* b_hh,
    const float* g_in,
    float* g_out,
    int batch,
    int gru_hidden
) {
    if (batch <= 0 || gru_hidden <= 0) return 0;
    int g3 = 3 * gru_hidden;
    for (int t = 0; t < batch; ++t) {
        const float* iht = ih + (size_t)t * g3;
        const float* hht = hh + (size_t)t * g3;
        const float* gin = g_in + (size_t)t * gru_hidden;
        float* gout = g_out + (size_t)t * gru_hidden;
        for (int j = 0; j < gru_hidden; ++j) {
            float ir = iht[j] + (b_ih ? b_ih[j] : 0.0f);
            float iz = iht[gru_hidden + j] + (b_ih ? b_ih[gru_hidden + j] : 0.0f);
            float in_v = iht[2 * gru_hidden + j] + (b_ih ? b_ih[2 * gru_hidden + j] : 0.0f);
            float hr = hht[j] + (b_hh ? b_hh[j] : 0.0f);
            float hz = hht[gru_hidden + j] + (b_hh ? b_hh[gru_hidden + j] : 0.0f);
            float hn = hht[2 * gru_hidden + j] + (b_hh ? b_hh[2 * gru_hidden + j] : 0.0f);
            float r = 1.0f / (1.0f + std::exp(-(ir + hr)));
            float z = 1.0f / (1.0f + std::exp(-(iz + hz)));
            float n = std::tanh(in_v + r * hn);
            gout[j] = (1.0f - z) * n + z * gin[j];
        }
    }
    return 0;
}

RAD_API int rad_dstreamer_swiglu_split(
    void*,
    const float* gate_up,
    float* out,
    int batch,
    int mlp_rank
) {
    if (batch <= 0 || mlp_rank <= 0) return 0;
    int r2 = 2 * mlp_rank;
    for (int t = 0; t < batch; ++t) {
        const float* src = gate_up + (size_t)t * r2;
        float* dst = out + (size_t)t * mlp_rank;
        for (int j = 0; j < mlp_rank; ++j) {
            float g = src[j];
            float u = src[mlp_rank + j];
            dst[j] = (g / (1.0f + std::exp(-g))) * u;
        }
    }
    return 0;
}

RAD_API int rad_dstreamer_concat_f32(
    void*,
    const float* a,
    const float* b,
    float* out,
    int batch,
    int dim_a,
    int dim_b
) {
    if (batch <= 0 || (dim_a <= 0 && dim_b <= 0)) return 0;
    int dim_out = dim_a + dim_b;
    for (int t = 0; t < batch; ++t) {
        float* dst = out + (size_t)t * dim_out;
        if (dim_a > 0) std::memcpy(dst, a + (size_t)t * dim_a, (size_t)dim_a * sizeof(float));
        if (dim_b > 0) std::memcpy(dst + dim_a, b + (size_t)t * dim_b, (size_t)dim_b * sizeof(float));
    }
    return 0;
}

RAD_API int rad_dstreamer_attn_f16_dpos(
    void* s,
    const float* q,
    const float* k_blk,
    const float* v_blk,
    const uint16_t* k_cache,
    const uint16_t* v_cache,
    float* out,
    const int* d_kv_len,
    int blk_len,
    int n_head,
    int n_head_kv,
    int dh,
    int max_ctx,
    int attn_window
) {
    int kv_len = d_kv_len ? d_kv_len[0] : 0;
    return rad_dstreamer_attn_f16(s, q, k_blk, v_blk, k_cache, v_cache, out, kv_len, blk_len, n_head, n_head_kv, dh, max_ctx, attn_window);
}

RAD_API int rad_dstreamer_swiglu_q8(
    void*,
    const float* gate_up,
    float* out_f32,
    void* out_q8,
    int batch,
    int mlp_rank
) {
    if (batch <= 0 || mlp_rank <= 0 || (mlp_rank & 31) != 0) return -1;
    int nblk = mlp_rank >> 5;
    int r2 = 2 * mlp_rank;
    rad_cpu::Q8_1Blk* q8 = reinterpret_cast<rad_cpu::Q8_1Blk*>(out_q8);
    for (int t = 0; t < batch; ++t) {
        const float* src = gate_up + (size_t)t * r2;
        for (int bi = 0; bi < nblk; ++bi) {
            float vals[32];
            float amax = 0.0f;
            for (int k = 0; k < 32; ++k) {
                int j = bi * 32 + k;
                float g = src[j];
                float u = src[mlp_rank + j];
                float v = (g / (1.0f + std::exp(-g))) * u;
                vals[k] = v;
                if (out_f32) out_f32[(size_t)t * mlp_rank + j] = v;
                float av = std::fabs(v);
                if (av > amax) amax = av;
            }
            if (q8) {
                float d = amax / 127.0f;
                float inv = (d > 0.0f) ? (127.0f / amax) : 0.0f;
                rad_cpu::Q8_1Blk& dst = q8[(size_t)t * nblk + bi];
                dst.d_f16 = rad_cpu::f32_to_f16(d);
                int32_t qsum = 0;
                for (int k = 0; k < 32; ++k) {
                    int qi = (int)std::lrintf(vals[k] * inv);
                    if (qi < -127) qi = -127;
                    if (qi > 127) qi = 127;
                    dst.qs[k] = (int8_t)qi;
                    qsum += qi;
                }
                dst.qsum = (int16_t)qsum;
            }
        }
    }
    return 0;
}

RAD_API int rad_dstreamer_gru_step_split(
    void*,
    const float* ih_slot,
    const float* ih_emb,
    const float* hh,
    const float* b_ih,
    const float* b_hh,
    const float* g_in,
    float* g_out,
    int batch,
    int gru_hidden,
    int has_hh
) {
    if (batch <= 0 || gru_hidden <= 0) return 0;
    int g3 = 3 * gru_hidden;
    for (int t = 0; t < batch; ++t) {
        const float* is0 = ih_slot + (size_t)t * g3;
        const float* ie0 = ih_emb + (size_t)t * g3;
        const float* hht = (has_hh && hh) ? (hh + (size_t)t * g3) : nullptr;
        const float* gin = (has_hh && g_in) ? (g_in + (size_t)t * gru_hidden) : nullptr;
        float* gout = g_out + (size_t)t * gru_hidden;
        for (int j = 0; j < gru_hidden; ++j) {
            float ir = is0[j] + ie0[j] + (b_ih ? b_ih[j] : 0.0f);
            float iz = is0[gru_hidden + j] + ie0[gru_hidden + j] + (b_ih ? b_ih[gru_hidden + j] : 0.0f);
            float in_v = is0[2 * gru_hidden + j] + ie0[2 * gru_hidden + j] + (b_ih ? b_ih[2 * gru_hidden + j] : 0.0f);
            float hr = (b_hh ? b_hh[j] : 0.0f) + (hht ? hht[j] : 0.0f);
            float hz = (b_hh ? b_hh[gru_hidden + j] : 0.0f) + (hht ? hht[gru_hidden + j] : 0.0f);
            float hn = (b_hh ? b_hh[2 * gru_hidden + j] : 0.0f) + (hht ? hht[2 * gru_hidden + j] : 0.0f);
            float gi = gin ? gin[j] : 0.0f;
            float r = 1.0f / (1.0f + std::exp(-(ir + hr)));
            float z = 1.0f / (1.0f + std::exp(-(iz + hz)));
            float n = std::tanh(in_v + r * hn);
            gout[j] = (1.0f - z) * n + z * gi;
        }
    }
    return 0;
}

RAD_API int rad_dstreamer_shortlist_extract(
    void*,
    const float* logits,
    int* out_ids,
    int vocab,
    int n_rows,
    int n_cand
) {
    if (vocab <= 0 || n_rows <= 0 || n_cand <= 0) return 0;
    int nt = (n_cand + 1) / 2;
    if (nt > 256) nt = 256;
    if (nt < 1) nt = 1;
    int kpt = (n_cand + nt - 1) / nt;
    if (kpt > 4) kpt = 4;
    for (int r = 0; r < n_rows; ++r) {
        const float* lr = logits + (size_t)r * (size_t)vocab;
        int* dst = out_ids + (size_t)r * (size_t)n_cand;
        for (int lane = 0; lane < nt; ++lane) {
            float bv[4] = {-1e30f, -1e30f, -1e30f, -1e30f};
            int bi[4] = {0, 0, 0, 0};
            for (int v = lane; v < vocab; v += nt) {
                float x = lr[v];
                if (x > bv[kpt - 1]) {
                    int pos = kpt - 1;
                    while (pos > 0 && x > bv[pos - 1]) {
                        bv[pos] = bv[pos - 1];
                        bi[pos] = bi[pos - 1];
                        pos -= 1;
                    }
                    bv[pos] = x;
                    bi[pos] = v;
                }
            }
            int base = lane * kpt;
            for (int k = 0; k < kpt; ++k) {
                if (base + k < n_cand) dst[base + k] = bi[k];
            }
        }
    }
    return 0;
}

RAD_API int rad_dstreamer_shortlist_lm_head(
    void*,
    const uint8_t* w_q4,
    const uint16_t* w_bf16,
    int is_q4,
    const float* x_f32,
    const void* x_q8,
    const int* cand_ids,
    int* out_top_ids,
    float* out_top_vals,
    int batch,
    int n_cand,
    int k_dim,
    float softcap
) {
    if (batch <= 0 || k_dim <= 0) return 0;
    if (is_q4 == 3) {
        for (int b = 0; b < batch; ++b) {
            const float* lr = x_f32 + (size_t)b * (size_t)k_dim;
            float g0 = -1e30f, g1 = -1e30f;
            int gi0 = 0, gi1 = 0;
            for (int v = 0; v < k_dim; ++v) {
                float val = lr[v];
                if (val > g0) {
                    g1 = g0; gi1 = gi0;
                    g0 = val; gi0 = v;
                } else if (val > g1) {
                    g1 = val; gi1 = v;
                }
            }
            out_top_ids[b * 2 + 0] = gi0;
            out_top_ids[b * 2 + 1] = gi1;
            out_top_vals[b * 2 + 0] = g0;
            out_top_vals[b * 2 + 1] = g1;
        }
        return 0;
    }
    if (n_cand <= 0) return 0;
    int nblk = k_dim >> 5;
    size_t rbytes = (size_t)nblk * 16u + (((size_t)nblk * 2u + 15u) & ~15u);
    struct CpuQ8_1 { float d; int32_t s; int8_t q[32]; };
    const CpuQ8_1* xq = reinterpret_cast<const CpuQ8_1*>(x_q8);
    for (int b = 0; b < batch; ++b) {
        const int* cids = cand_ids + (size_t)b * (size_t)n_cand;
        const float* xbf = x_f32 + (size_t)b * (size_t)k_dim;
        const CpuQ8_1* xbq = xq + (size_t)b * (size_t)nblk;
        float g0 = -1e30f, g1 = -1e30f;
        int gi0 = 0, gi1 = 0;
        for (int c = 0; c < n_cand; ++c) {
            int vid = cids[c];
            float acc = 0.0f;
            if (is_q4) {
                const uint8_t* wrow = w_q4 + (size_t)vid * rbytes;
                const uint16_t* wd = reinterpret_cast<const uint16_t*>(wrow + (size_t)nblk * 16u);
                for (int bi = 0; bi < nblk; ++bi) {
                    const uint8_t* qs = wrow + (size_t)bi * 16u;
                    const CpuQ8_1& xb = xbq[bi];
                    int32_t si = 0;
                    for (int j = 0; j < 16; ++j) {
                        uint8_t byte = qs[j];
                        si += (int32_t)(byte & 0x0F) * (int32_t)xb.q[j];
                        si += (int32_t)(byte >> 4) * (int32_t)xb.q[j + 16];
                    }
                    acc += rad_cpu::f16_to_f32(wd[bi]) * xb.d * (float)(si - 8 * xb.s);
                }
            } else {
                const uint16_t* wrow = w_bf16 + (size_t)vid * (size_t)k_dim;
                for (int d = 0; d < k_dim; ++d) {
                    uint32_t bits = (uint32_t)wrow[d] << 16;
                    float wv;
                    std::memcpy(&wv, &bits, 4);
                    acc += wv * xbf[d];
                }
            }
            if (softcap > 0.0f) acc = softcap * std::tanh(acc / softcap);
            if (acc > g0) {
                if (vid != gi0) { g1 = g0; gi1 = gi0; }
                g0 = acc; gi0 = vid;
            } else if (acc > g1 && vid != gi0) {
                g1 = acc; gi1 = vid;
            }
        }
        out_top_ids[b * 2 + 0] = gi0;
        out_top_ids[b * 2 + 1] = gi1;
        out_top_vals[b * 2 + 0] = g0;
        out_top_vals[b * 2 + 1] = g1;
    }
    return 0;
}

static void cpu_janght_fwht_inplace(float* v, int k, int blk) {
    float inv = 1.0f / std::sqrt((float)blk);
    for (int base = 0; base + blk <= k; base += blk) {
        for (int len = 1; len < blk; len <<= 1) {
            for (int i = 0; i < blk; i += (len << 1)) {
                for (int j = 0; j < len; ++j) {
                    float a = v[base + i + j];
                    float b = v[base + i + j + len];
                    v[base + i + j] = a + b;
                    v[base + i + j + len] = a - b;
                }
            }
        }
        for (int i = 0; i < blk; ++i) v[base + i] *= inv;
    }
}

static inline uint32_t cpu_jangt_words_for_k(int k, int bits_x2) {
    uint32_t t_last = (uint32_t)(k / 2) - 1u;
    uint32_t b2 = (uint32_t)bits_x2;
    uint32_t off = t_last * b2 - ((b2 & 1u) ? (t_last & 1u) : 0u);
    return ((off + 12u + 31u) / 32u) + 1u;
}

int rad_jangt_gemm_f32(
    void*,
    const uint32_t* jt_packed,
    const float* jt_scale,
    const float* jt_su,
    const float* jt_cs,
    const int32_t* jt_ocol,
    const uint16_t* jt_wout,
    const float* x,
    float* y,
    int n,
    int k,
    int b,
    int bits_x2,
    int n_out
) {
    if (n <= 0 || k <= 0 || b <= 0 || bits_x2 < 2 || bits_x2 > 6) return -1;
    static const uint32_t kMult[5] = {590428815u, 2124823417u, 636231159u, 636231159u, 668265263u};
    static const uint32_t kMu0[5] = {975997952u, 3104522240u, 3137594880u, 3137594880u, 3089367040u};
    static const uint32_t kMu1[5] = {973625856u, 972209152u, 3158043328u, 3158043328u, 983143936u};
    static const uint32_t kIsd0[5] = {1066498029u, 1066498020u, 1066498050u, 1066498050u, 1066498020u};
    static const uint32_t kIsd1[5] = {1066470590u, 1066437080u, 1066506414u, 1066506414u, 1066489146u};
    int ridx = bits_x2 - 2;
    uint32_t mult = kMult[ridx];
    float mu0, mu1, isd0, isd1;
    std::memcpy(&mu0, &kMu0[ridx], 4);
    std::memcpy(&mu1, &kMu1[ridx], 4);
    std::memcpy(&isd0, &kIsd0[ridx], 4);
    std::memcpy(&isd1, &kIsd1[ridx], 4);
    uint32_t words = cpu_jangt_words_for_k(k, bits_x2);
    std::vector<float> x_rot((size_t)b * (size_t)k);
    for (int m = 0; m < b; ++m) {
        const float* xm = x + (size_t)m * k;
        float* xr = x_rot.data() + (size_t)m * k;
        for (int c = 0; c < k; ++c) {
            float mult_c = (jt_su ? jt_su[c] : 1.0f) * (jt_cs ? jt_cs[c] : 1.0f);
            xr[c] = xm[c] * mult_c;
        }
        if (jt_ocol && n_out > 0) {
            for (int oj = 0; oj < n_out; ++oj) {
                int col = jt_ocol[oj];
                if (col >= 0 && col < k) xr[col] = 0.0f;
            }
        }
        cpu_janght_fwht_inplace(xr, k, 128);
    }
    int n_steps = k / 2;
    uint32_t b2 = (uint32_t)bits_x2;
    rad_cpu::parallel_for(n, [&](int r0, int r1) {
        for (int row = r0; row < r1; ++row) {
            const uint32_t* wp = jt_packed + (size_t)row * words;
            float sc = jt_scale[row];
            for (int m = 0; m < b; ++m) {
                const float* xr = x_rot.data() + (size_t)m * k;
                const float* xm = x + (size_t)m * k;
                float acc = 0.0f;
                for (int t = 0; t < n_steps; ++t) {
                    uint32_t bit = (uint32_t)t * b2 - ((b2 & 1u) ? ((uint32_t)t & 1u) : 0u);
                    uint32_t wi = bit >> 5;
                    uint32_t sh = bit & 31u;
                    uint32_t st = wp[wi] >> sh;
                    if (sh + 12u > 32u && wi + 1u < words) st |= wp[wi + 1u] << (32u - sh);
                    st &= 4095u;
                    uint32_t pat = ((st * mult) & 0x8fff8fffu) | 0x30003000u;
                    float w0 = (rad_cpu::f16_to_f32((uint16_t)(pat & 0xffffu)) - mu0) * isd0;
                    float w1 = (rad_cpu::f16_to_f32((uint16_t)(pat >> 16)) - mu1) * isd1;
                    acc += xr[2 * t] * w0 + xr[2 * t + 1] * w1;
                }
                float val = acc * sc;
                if (jt_ocol && jt_wout && n_out > 0) {
                    const uint16_t* wo = jt_wout + (size_t)row * n_out;
                    for (int oj = 0; oj < n_out; ++oj) {
                        int col = jt_ocol[oj];
                        if (col >= 0 && col < k) val += xm[col] * rad_cpu::f16_to_f32(wo[oj]);
                    }
                }
                y[(size_t)m * n + row] = val;
            }
        }
    });
    return 0;
}

int rad_jangh_gemm_f32(
    void*,
    const uint32_t* tq2_packed,
    const uint16_t* tq2_scales,
    const float* x,
    float* y,
    int n,
    int k,
    int b,
    int bits
) {
    if (n <= 0 || k <= 0 || b <= 0 || bits < 2 || bits > 4) return -1;
    static const double kAlpha[5] = {0.0, 0.0, 0.8929999999999999, 0.47124999999999995, 0.2405};
    static const double kBeta[5] = {0.0, 0.0, 0.05065, 0.011599999999999997, 0.002100000000000002};
    float levels[16];
    int nl = 1 << bits;
    double half = 0.5 * (double)(nl - 1);
    for (int q = 0; q < nl; ++q) {
        double u = (double)q - half;
        levels[q] = (float)(u * (kAlpha[bits] + kBeta[bits] * u * u));
    }
    int words = (k * bits) / 32;
    uint32_t mask = (1u << bits) - 1u;
    std::vector<float> x_rot((size_t)b * (size_t)k);
    for (int m = 0; m < b; ++m) {
        std::memcpy(x_rot.data() + (size_t)m * k, x + (size_t)m * k, (size_t)k * sizeof(float));
        cpu_janght_fwht_inplace(x_rot.data() + (size_t)m * k, k, 32);
    }
    rad_cpu::parallel_for(n, [&](int r0, int r1) {
        for (int row = r0; row < r1; ++row) {
            const uint32_t* wp = tq2_packed + (size_t)row * words;
            float sc = rad_cpu::f16_to_f32(tq2_scales[row]);
            for (int m = 0; m < b; ++m) {
                const float* xr = x_rot.data() + (size_t)m * k;
                float acc = 0.0f;
                for (int c = 0; c < k; ++c) {
                    uint32_t bit = (uint32_t)(c * bits);
                    uint32_t wi = bit >> 5;
                    uint32_t sh = bit & 31u;
                    uint32_t q = wp[wi] >> sh;
                    if (sh + (uint32_t)bits > 32u && (int)wi + 1 < words) q |= wp[wi + 1u] << (32u - sh);
                    acc += xr[c] * levels[q & mask];
                }
                y[(size_t)m * n + row] = acc * sc;
            }
        }
    });
    return 0;
}

int rad_affine_g64_gemm_f32(
    void*,
    const uint32_t* weight,
    const uint16_t* scales_bf16,
    const uint16_t* biases_bf16,
    const float* x,
    float* y,
    int n,
    int k,
    int b,
    int bits
) {
    if (n <= 0 || k <= 0 || b <= 0 || (bits != 6 && bits != 8)) return -1;
    int groups = k / 64;
    int row_words = (k * bits) / 32;
    uint32_t mask = (1u << bits) - 1u;
    rad_cpu::parallel_for(n, [&](int r0, int r1) {
        for (int row = r0; row < r1; ++row) {
            const uint32_t* wr = weight + (size_t)row * row_words;
            const uint16_t* scr = scales_bf16 + (size_t)row * groups;
            const uint16_t* bir = biases_bf16 + (size_t)row * groups;
            for (int m = 0; m < b; ++m) {
                const float* xm = x + (size_t)m * k;
                float acc = 0.0f;
                for (int g = 0; g < groups; ++g) {
                    uint32_t su = ((uint32_t)scr[g]) << 16;
                    uint32_t bu = ((uint32_t)bir[g]) << 16;
                    float s, bi;
                    std::memcpy(&s, &su, 4);
                    std::memcpy(&bi, &bu, 4);
                    for (int i = 0; i < 64; ++i) {
                        int c = g * 64 + i;
                        uint32_t bit = (uint32_t)(c * bits);
                        uint32_t wi = bit >> 5;
                        uint32_t sh = bit & 31u;
                        uint32_t q = wr[wi] >> sh;
                        if (sh + (uint32_t)bits > 32u && (int)wi + 1 < row_words) q |= wr[wi + 1u] << (32u - sh);
                        float wv = (float)(q & mask) * s + bi;
                        acc += xm[c] * wv;
                    }
                }
                y[(size_t)m * n + row] = acc;
            }
        }
    });
    return 0;
}

RAD_API int rad_llm_gqa_tree(
    void*, const float* q, const uint16_t* kc, const uint16_t* vc,
    const uint64_t* d_tree_anc, float* out, int pos0, int b,
    int n_head, int n_head_kv, int dh_arg, int max_ctx, int swa_window, float softcap
) {
    if (!q || !kc || !vc || !out || b <= 0 || n_head <= 0 || n_head_kv <= 0) return 1;
    bool out_q8 = (dh_arg < 0);
    int dh = out_q8 ? -dh_arg : dh_arg;
    if (dh <= 0) return 1;
    int gqa = n_head / n_head_kv;
    if (gqa <= 0) gqa = 1;
    float scale = 1.0f / std::sqrt((float)dh);
    int total_k = pos0 + b;
    int k_start = (swa_window > 0 && total_k > swa_window) ? (total_k - swa_window) : 0;
    std::vector<float> tmp_out;
    float* dst_f32 = out;
    if (out_q8) {
        tmp_out.resize((size_t)b * n_head * dh);
        dst_f32 = tmp_out.data();
    }
    rad_cpu::parallel_for(b * n_head, [&](int i0, int i1) {
        std::vector<float> scores((size_t)std::max(1, total_k - k_start));
        for (int idx = i0; idx < i1; ++idx) {
            int t = idx / n_head;
            int h = idx % n_head;
            int kh = h / gqa;
            const float* qh = q + ((size_t)t * n_head + h) * dh;
            float* oh = dst_f32 + ((size_t)t * n_head + h) * dh;
            uint64_t anc = d_tree_anc ? d_tree_anc[t] : ((t >= 63) ? ~0ULL : ((1ULL << (t + 1)) - 1ULL));
            float mx = -1e30f;
            int n_sc = total_k - k_start;
            for (int si = 0; si < n_sc; ++si) {
                int s = k_start + si;
                if (s >= pos0) {
                    int j = s - pos0;
                    if (j >= 64 || (((anc >> (uint32_t)j) & 1ULL) == 0ULL)) {
                        scores[si] = -1e30f;
                        continue;
                    }
                }
                int slot = (max_ctx > 0) ? (s % max_ctx) : s;
                const uint16_t* kp = kc + ((size_t)kh * max_ctx + slot) * dh;
                float dot = 0.0f;
                for (int d = 0; d < dh; ++d) dot += qh[d] * rad_cpu::f16_to_f32(kp[d]);
                dot *= scale;
                if (softcap > 0.0f) dot = softcap * std::tanh(dot / softcap);
                scores[si] = dot;
                if (dot > mx) mx = dot;
            }
            for (int d = 0; d < dh; ++d) oh[d] = 0.0f;
            float lsum = 0.0f;
            if (mx > -1e29f) {
                for (int si = 0; si < n_sc; ++si) {
                    float sc = scores[si];
                    if (sc <= -1e29f) continue;
                    float w = std::exp(sc - mx);
                    lsum += w;
                    int s = k_start + si;
                    int slot = (max_ctx > 0) ? (s % max_ctx) : s;
                    const uint16_t* vp = vc + ((size_t)kh * max_ctx + slot) * dh;
                    for (int d = 0; d < dh; ++d) oh[d] += w * rad_cpu::f16_to_f32(vp[d]);
                }
            }
            float inv = (lsum > 0.0f) ? (1.0f / lsum) : 0.0f;
            for (int d = 0; d < dh; ++d) oh[d] *= inv;
        }
    });
    if (out_q8) {
        int q_dim = n_head * dh;
        if ((q_dim & 31) != 0) return 1;
        int nblk = q_dim >> 5;
        rad_cpu::Q8_1Blk* qdst = reinterpret_cast<rad_cpu::Q8_1Blk*>(out);
        for (int t = 0; t < b; ++t) {
            rad_cpu::quantize_row_q8_1(dst_f32 + (size_t)t * q_dim, qdst + (size_t)t * nblk, q_dim);
        }
    }
    return 0;
}

RAD_API int rad_llm_gqa_tree_dpos(
    void* s, const float* q, const uint16_t* kc, const uint16_t* vc,
    const uint64_t* d_tree_anc, float* out, const int* d_pos0, int b,
    int n_head, int n_head_kv, int dh, int max_ctx, int swa_window, float softcap
) {
    if (!d_pos0) return 1;
    return rad_llm_gqa_tree(s, q, kc, vc, d_tree_anc, out, d_pos0[0], b, n_head, n_head_kv, dh, max_ctx, swa_window, softcap);
}

RAD_API int rad_llm_kv_compact_tree(
    void*, uint16_t* kc, uint16_t* vc, const int* d_path,
    int pos0, int max_ctx, int n_head_kv, int dh, int n_acc
) {
    if (!kc || !vc || !d_path || n_acc <= 1) return 0;
    size_t row_bytes = (size_t)dh * sizeof(uint16_t);
    for (int step = 1; step < n_acc; ++step) {
        int src = d_path[step];
        if (src == step) continue;
        int sslot = (max_ctx > 0) ? ((pos0 + src) % max_ctx) : (pos0 + src);
        int dslot = (max_ctx > 0) ? ((pos0 + step) % max_ctx) : (pos0 + step);
        for (int h = 0; h < n_head_kv; ++h) {
            std::memcpy(kc + ((size_t)h * max_ctx + dslot) * dh, kc + ((size_t)h * max_ctx + sslot) * dh, row_bytes);
            std::memcpy(vc + ((size_t)h * max_ctx + dslot) * dh, vc + ((size_t)h * max_ctx + sslot) * dh, row_bytes);
        }
    }
    return 0;
}

RAD_API int rad_llm_gdn_conv_silu_tree(
    void*, const float* qkv, const float* conv_w, const float* conv_state,
    const int* d_tree_parent, float* qkv_out, int conv_dim, int d_conv, int b
) {
    if (!qkv || !conv_w || !conv_state || !d_tree_parent || !qkv_out || b <= 0) return 1;
    int hist = d_conv - 1;
    rad_cpu::parallel_for(b, [&](int t0, int t1) {
        int nodes[16];
        for (int t = t0; t < t1; ++t) {
            int cur = t;
            for (int back = 0; back < d_conv; ++back) {
                nodes[d_conv - 1 - back] = cur;
                cur = (cur >= 0) ? d_tree_parent[cur] : (cur - 1);
            }
            float* dst = qkv_out + (size_t)t * conv_dim;
            for (int c = 0; c < conv_dim; ++c) {
                const float* cw = conv_w + (size_t)c * d_conv;
                float acc = 0.0f;
                for (int tap = 0; tap < d_conv; ++tap) {
                    int nid = nodes[tap];
                    float v = 0.0f;
                    if (nid >= 0) {
                        v = qkv[(size_t)nid * conv_dim + c];
                    } else {
                        int hs = hist + nid;
                        if (hs >= 0 && hs < hist) v = conv_state[(size_t)hs * conv_dim + c];
                    }
                    acc += v * cw[tap];
                }
                dst[c] = rad_cpu::silu_f(acc);
            }
        }
    });
    return 0;
}

RAD_API int rad_llm_gdn_recur_tree(
    void*, const float* qkv_conv, const float* z, const float* alpha, const float* beta,
    const float* ssm_a, const float* ssm_dt, const float* ssm_norm,
    const float* ssm_state, float* tree_ssm, const int* d_tree_parent,
    float* out, int n_k_heads, int n_v_heads, int head_dim, int b, float eps
) {
    if (!qkv_conv || !z || !alpha || !beta || !ssm_a || !ssm_dt || !ssm_norm || !ssm_state || !d_tree_parent || !out || b <= 0 || head_dim <= 0) return 1;
    const char* f16_env = std::getenv("RAD_GDN_STATE_F16");
    bool state_f16 = (head_dim == 128) && (!f16_env || f16_env[0] != '0');
    int nk = n_k_heads < 0 ? -n_k_heads : n_k_heads;
    int q_dim = nk * head_dim;
    int v_dim = n_v_heads * head_dim;
    int conv_dim = q_dim * 2 + v_dim;
    float q_scale = 1.0f / std::sqrt((float)head_dim);
    bool use_sig = (eps < 0.0f);
    float aeps = std::fabs(eps);
    size_t h_elems = (size_t)head_dim * head_dim;
    size_t layer_elems = (size_t)n_v_heads * h_elems;
    uint64_t need_store = 0ULL;
    for (int j = 1; j < b; ++j) {
        int p = d_tree_parent[j];
        if (p >= 0 && j != p + 1) need_store |= (1ULL << (uint32_t)p);
    }
    rad_cpu::parallel_for(n_v_heads, [&](int hv0, int hv1) {
        std::vector<float> S(h_elems);
        std::vector<float> qn(head_dim), kn(head_dim), yv(head_dim);
        for (int hv = hv0; hv < hv1; ++hv) {
            int hk = (n_k_heads < 0) ? (hv / (n_v_heads / nk)) : (hv % nk);
            float sa = ssm_a[hv];
            float dt_b = ssm_dt[hv];
            size_t h_off = (size_t)hv * h_elems;
            int last_t = -2;
            for (int t = 0; t < b; ++t) {
                int par = d_tree_parent[t];
                if (par != last_t) {
                    if (state_f16) {
                        const uint16_t* src16 = (par < 0)
                            ? (reinterpret_cast<const uint16_t*>(ssm_state) + h_off)
                            : (reinterpret_cast<const uint16_t*>(tree_ssm) + (size_t)par * layer_elems + h_off);
                        for (size_t i = 0; i < h_elems; ++i) S[i] = rad_cpu::f16_to_f32(src16[i]);
                    } else {
                        const float* srcf = (par < 0)
                            ? (ssm_state + h_off)
                            : (tree_ssm + (size_t)par * layer_elems + h_off);
                        std::memcpy(S.data(), srcf, h_elems * sizeof(float));
                    }
                }
                const float* qt = qkv_conv + (size_t)t * conv_dim;
                const float* qh = qt + (size_t)hk * head_dim;
                const float* kh = qt + (size_t)q_dim + (size_t)hk * head_dim;
                const float* vh = qt + (size_t)(q_dim * 2) + (size_t)hv * head_dim;
                float qq = 0.0f, kk = 0.0f;
                for (int d = 0; d < head_dim; ++d) { qq += qh[d] * qh[d]; kk += kh[d] * kh[d]; }
                float iq = (1.0f / std::sqrt(qq + aeps)) * q_scale;
                float ik = 1.0f / std::sqrt(kk + aeps);
                for (int d = 0; d < head_dim; ++d) { qn[d] = qh[d] * iq; kn[d] = kh[d] * ik; }
                float a_in = alpha[(size_t)t * n_v_heads + hv] + dt_b;
                float sp = (a_in > 20.0f) ? a_in : std::log1p(std::exp(a_in));
                float decay = std::exp(sa * sp);
                float bv = rad_cpu::sigmoid_f(beta[(size_t)t * n_v_heads + hv]);
                float y_ss = 0.0f;
                for (int r = 0; r < head_dim; ++r) {
                    float* sr = S.data() + (size_t)r * head_dim;
                    float km = 0.0f;
                    for (int c = 0; c < head_dim; ++c) {
                        sr[c] *= decay;
                        km += sr[c] * kn[c];
                    }
                    float delta = (vh[r] - km) * bv;
                    float yr = 0.0f;
                    for (int c = 0; c < head_dim; ++c) {
                        sr[c] += kn[c] * delta;
                        yr += sr[c] * qn[c];
                    }
                    yv[r] = yr;
                    y_ss += yr * yr;
                }
                float inv_y = 1.0f / std::sqrt(y_ss / (float)head_dim + aeps);
                const float* zh = z + ((size_t)t * n_v_heads + hv) * head_dim;
                float* oh = out + ((size_t)t * n_v_heads + hv) * head_dim;
                for (int r = 0; r < head_dim; ++r) {
                    float gv = use_sig ? rad_cpu::sigmoid_f(zh[r]) : rad_cpu::silu_f(zh[r]);
                    oh[r] = yv[r] * inv_y * ssm_norm[r] * gv;
                }
                if (tree_ssm && (((need_store >> (uint32_t)t) & 1ULL) != 0ULL)) {
                    if (state_f16) {
                        uint16_t* dst16 = reinterpret_cast<uint16_t*>(tree_ssm) + (size_t)t * layer_elems + h_off;
                        for (size_t i = 0; i < h_elems; ++i) dst16[i] = rad_cpu::f32_to_f16(S[i]);
                    } else {
                        std::memcpy(tree_ssm + (size_t)t * layer_elems + h_off, S.data(), h_elems * sizeof(float));
                    }
                }
                last_t = t;
            }
        }
    });
    return 0;
}

RAD_API int rad_llm_gdn_commit_path(
    void*, const float* qkv_raw, const float* qkv_conv, const float* alpha, const float* beta,
    const float* ssm_a, const float* ssm_dt, const int* d_path,
    float* conv_state, float* ssm_state,
    int conv_dim, int d_conv, int n_k_heads, int n_v_heads, int head_dim, int n_acc, float eps
) {
    if (!qkv_raw || !qkv_conv || !alpha || !beta || !ssm_a || !ssm_dt || !d_path || !conv_state || !ssm_state || n_acc <= 0) return 1;
    int hist = d_conv - 1;
    std::vector<float> ctmp((size_t)hist * conv_dim);
    for (int tap = 0; tap < hist; ++tap) {
        int idx = n_acc - hist + tap;
        const float* src = (idx < 0)
            ? (conv_state + (size_t)(idx + hist) * conv_dim)
            : (qkv_raw + (size_t)d_path[idx] * conv_dim);
        std::memcpy(ctmp.data() + (size_t)tap * conv_dim, src, (size_t)conv_dim * sizeof(float));
    }
    std::memcpy(conv_state, ctmp.data(), (size_t)hist * conv_dim * sizeof(float));
    const char* f16_env = std::getenv("RAD_GDN_STATE_F16");
    bool state_f16 = (head_dim == 128) && (!f16_env || f16_env[0] != '0');
    int nk = n_k_heads < 0 ? -n_k_heads : n_k_heads;
    int q_dim = nk * head_dim;
    int v_dim = n_v_heads * head_dim;
    int cdim = q_dim * 2 + v_dim;
    float aeps = std::fabs(eps);
    size_t h_elems = (size_t)head_dim * head_dim;
    rad_cpu::parallel_for(n_v_heads, [&](int hv0, int hv1) {
        std::vector<float> S(h_elems);
        std::vector<float> kn(head_dim);
        for (int hv = hv0; hv < hv1; ++hv) {
            int hk = (n_k_heads < 0) ? (hv / (n_v_heads / nk)) : (hv % nk);
            float sa = ssm_a[hv];
            float dt_b = ssm_dt[hv];
            size_t h_off = (size_t)hv * h_elems;
            if (state_f16) {
                const uint16_t* src16 = reinterpret_cast<const uint16_t*>(ssm_state) + h_off;
                for (size_t i = 0; i < h_elems; ++i) S[i] = rad_cpu::f16_to_f32(src16[i]);
            } else {
                std::memcpy(S.data(), ssm_state + h_off, h_elems * sizeof(float));
            }
            for (int k = 0; k < n_acc; ++k) {
                int t = d_path[k];
                const float* qt = qkv_conv + (size_t)t * cdim;
                const float* kh = qt + (size_t)q_dim + (size_t)hk * head_dim;
                const float* vh = qt + (size_t)(q_dim * 2) + (size_t)hv * head_dim;
                float kk = 0.0f;
                for (int d = 0; d < head_dim; ++d) kk += kh[d] * kh[d];
                float ik = 1.0f / std::sqrt(kk + aeps);
                for (int d = 0; d < head_dim; ++d) kn[d] = kh[d] * ik;
                float a_in = alpha[(size_t)t * n_v_heads + hv] + dt_b;
                float sp = (a_in > 20.0f) ? a_in : std::log1p(std::exp(a_in));
                float decay = std::exp(sa * sp);
                float bv = rad_cpu::sigmoid_f(beta[(size_t)t * n_v_heads + hv]);
                for (int r = 0; r < head_dim; ++r) {
                    float* sr = S.data() + (size_t)r * head_dim;
                    float km = 0.0f;
                    for (int c = 0; c < head_dim; ++c) {
                        sr[c] *= decay;
                        km += sr[c] * kn[c];
                    }
                    float delta = (vh[r] - km) * bv;
                    for (int c = 0; c < head_dim; ++c) sr[c] += kn[c] * delta;
                }
            }
            if (state_f16) {
                uint16_t* dst16 = reinterpret_cast<uint16_t*>(ssm_state) + h_off;
                for (size_t i = 0; i < h_elems; ++i) dst16[i] = rad_cpu::f32_to_f16(S[i]);
            } else {
                std::memcpy(ssm_state + h_off, S.data(), h_elems * sizeof(float));
            }
        }
    });
    return 0;
}

RAD_API int rad_llm_ple_conv_add_tree(
    void*, const float* gv, const float* gv_normed, const float* conv_w,
    const float* conv_state, const int* d_parent, float* streams,
    int hc_dim, int kern, int dil, int b
) {
    if (!gv || !gv_normed || !conv_w || !conv_state || !d_parent || !streams || b <= 0) return 1;
    int hist = (kern - 1) * dil;
    rad_cpu::parallel_for(b, [&](int t0, int t1) {
        int taps[16];
        for (int t = t0; t < t1; ++t) {
            int cur = t;
            taps[kern - 1] = cur;
            for (int step = 1; step <= hist; ++step) {
                cur = (cur >= 0) ? d_parent[cur] : (cur - 1);
                if ((step % dil) == 0) taps[kern - 1 - (step / dil)] = cur;
            }
            size_t row_off = (size_t)t * hc_dim;
            for (int c = 0; c < hc_dim; ++c) {
                const float* cw = conv_w + (size_t)c * kern;
                float acc = 0.0f;
                for (int k = 0; k < kern; ++k) {
                    int nid = taps[k];
                    float v = 0.0f;
                    if (nid >= 0) v = gv_normed[(size_t)nid * hc_dim + c];
                    else {
                        int hs = hist + nid;
                        if (hs >= 0 && hs < hist) v = conv_state[(size_t)hs * hc_dim + c];
                    }
                    acc += v * cw[k];
                }
                streams[row_off + c] += gv[row_off + c] + rad_cpu::silu_f(acc);
            }
        }
    });
    return 0;
}

RAD_API int rad_dflash2_conv(
    void*, const float* hidden, const float* dynamic, const float* base_kernel,
    float* out, int n_embd, int block_size, int group_size, int side, int b_total
) {
    if (!hidden || !dynamic || !base_kernel || !out || b_total <= 0 || block_size <= 0 || group_size <= 0) return 1;
    int n_groups = n_embd / group_size;
    const float* base_s = base_kernel + (size_t)(side * 2 * n_embd);
    for (int bt = 0; bt < b_total; ++bt) {
        int slot = bt % block_size;
        const float* dyn_t = dynamic + (size_t)bt * (size_t)(4 * n_groups) + (size_t)(side * 2 * n_groups);
        const float* h0 = hidden + (size_t)bt * n_embd;
        const float* h1 = (slot > 0) ? (hidden + (size_t)(bt - 1) * n_embd) : nullptr;
        float* dst = out + (size_t)bt * n_embd;
        for (int c = 0; c < n_embd; ++c) {
            int g = c / group_size;
            float w0 = base_s[c] + dyn_t[g];
            float w1 = base_s[n_embd + c] + dyn_t[n_groups + g];
            dst[c] = w0 * h0[c] + (h1 ? w1 * h1[c] : 0.0f);
        }
    }
    return 0;
}

RAD_API int rad_dflash2_conv_add(
    void*, const float* hidden, const float* dynamic, const float* base_kernel,
    float* x_inout, int n_embd, int block_size, int group_size, int side, int b_total
) {
    if (!hidden || !dynamic || !base_kernel || !x_inout || b_total <= 0 || block_size <= 0 || group_size <= 0) return 1;
    int n_groups = n_embd / group_size;
    const float* base_s = base_kernel + (size_t)(side * 2 * n_embd);
    for (int bt = 0; bt < b_total; ++bt) {
        int slot = bt % block_size;
        const float* dyn_t = dynamic + (size_t)bt * (size_t)(4 * n_groups) + (size_t)(side * 2 * n_groups);
        const float* h0 = hidden + (size_t)bt * n_embd;
        const float* h1 = (slot > 0) ? (hidden + (size_t)(bt - 1) * n_embd) : nullptr;
        float* dst = x_inout + (size_t)bt * n_embd;
        for (int c = 0; c < n_embd; ++c) {
            int g = c / group_size;
            float w0 = base_s[c] + dyn_t[g];
            float w1 = base_s[n_embd + c] + dyn_t[n_groups + g];
            dst[c] += w0 * h0[c] + (h1 ? w1 * h1[c] : 0.0f);
        }
    }
    return 0;
}

RAD_API int rad_dflash2_conv_q8(
    void*, const float* hidden, const float* dynamic, const float* base_kernel,
    void* out_q8, int n_embd, int block_size, int group_size, int side, int b_total
) {
    if (!hidden || !dynamic || !base_kernel || !out_q8 || (n_embd & 31) != 0 || b_total <= 0) return 1;
    int nblk = n_embd >> 5;
    int n_groups = n_embd / group_size;
    const float* base_s = base_kernel + (size_t)(side * 2 * n_embd);
    rad_cpu::Q8_1Blk* out = reinterpret_cast<rad_cpu::Q8_1Blk*>(out_q8);
    std::vector<float> tmp(n_embd);
    for (int bt = 0; bt < b_total; ++bt) {
        int slot = bt % block_size;
        const float* dyn_t = dynamic + (size_t)bt * (size_t)(4 * n_groups) + (size_t)(side * 2 * n_groups);
        const float* h0 = hidden + (size_t)bt * n_embd;
        const float* h1 = (slot > 0) ? (hidden + (size_t)(bt - 1) * n_embd) : nullptr;
        for (int c = 0; c < n_embd; ++c) {
            int g = c / group_size;
            float w0 = base_s[c] + dyn_t[g];
            float w1 = base_s[n_embd + c] + dyn_t[n_groups + g];
            tmp[c] = w0 * h0[c] + (h1 ? w1 * h1[c] : 0.0f);
        }
        rad_cpu::quantize_row_q8_1(tmp.data(), out + (size_t)bt * nblk, n_embd);
    }
    return 0;
}

RAD_API int rad_dflash2_rmsnorm_q8(
    void*, const float* x, const float* w, float* y_f32, void* y_q8, int n_embd, int n_tokens, float eps
) {
    if (!x || !w || n_embd <= 0 || n_tokens <= 0) return 1;
    int nblk = n_embd >> 5;
    rad_cpu::Q8_1Blk* qdst = reinterpret_cast<rad_cpu::Q8_1Blk*>(y_q8);
    std::vector<float> tmp(n_embd);
    for (int t = 0; t < n_tokens; ++t) {
        const float* xr = x + (size_t)t * n_embd;
        float ss = 0.0f;
        for (int i = 0; i < n_embd; ++i) ss += xr[i] * xr[i];
        float inv = 1.0f / std::sqrt(ss / (float)n_embd + eps);
        float* yf = y_f32 ? (y_f32 + (size_t)t * n_embd) : tmp.data();
        for (int i = 0; i < n_embd; ++i) yf[i] = xr[i] * inv * w[i];
        if (qdst && (n_embd & 31) == 0) {
            rad_cpu::quantize_row_q8_1(yf, qdst + (size_t)t * nblk, n_embd);
        }
    }
    return 0;
}

RAD_API int rad_dflash2_topk16(
    void*, const float* logits, int* cand_ids, float* cand_vals,
    int vocab_padded, int vocab_unpadded, int n_rows
) {
    if (!logits || !cand_ids || !cand_vals || n_rows <= 0 || vocab_unpadded <= 0) return 1;
    rad_cpu::parallel_for(n_rows, [&](int r0, int r1) {
        for (int row = r0; row < r1; ++row) {
            const float* rp = logits + (size_t)row * vocab_padded;
            float bv[16];
            int bi[16];
            for (int k = 0; k < 16; ++k) { bv[k] = -1e30f; bi[k] = 0; }
            for (int i = 0; i < vocab_unpadded; ++i) {
                float v = rp[i];
                if (v > bv[15]) {
                    int pos = 15;
                    while (pos > 0 && v > bv[pos - 1]) {
                        bv[pos] = bv[pos - 1];
                        bi[pos] = bi[pos - 1];
                        --pos;
                    }
                    bv[pos] = v;
                    bi[pos] = i;
                }
            }
            for (int k = 0; k < 16; ++k) {
                cand_ids[row * 16 + k] = bi[k];
                cand_vals[row * 16 + k] = bv[k];
            }
        }
    });
    return 0;
}

RAD_API int rad_dflash2_select_path(
    void*, const int* cand_ids, const float* cand_vals, const float* h_proj,
    const uint16_t* pred_cb, const uint16_t* succ_cb, int* d_draft_toks, int* d_best_b,
    int n_users, int K_len, int rank, float softcap, float evict_alpha
) {
    if (!cand_ids || !cand_vals || !h_proj || !pred_cb || !succ_cb || !d_draft_toks || n_users <= 0 || K_len <= 1) return 1;
    std::vector<float> cond(rank);
    float scores[16];
    for (int u = 0; u < n_users; ++u) {
        int* out_toks = d_draft_toks + u * K_len;
        const int* cids = cand_ids + u * (K_len - 1) * 16;
        const float* cvals = cand_vals + u * (K_len - 1) * 16;
        const float* hp_base = h_proj + (size_t)u * (K_len - 1) * rank;
        int prev_tok = out_toks[0];
        float p_cum = 1.0f, e_emit = 1.0f, e2 = 1.0f, e3 = 1.0f, e4 = 1.0f, e6 = 1.0f;
        for (int slot = 1; slot < K_len; ++slot) {
            const float* hp = hp_base + (size_t)(slot - 1) * rank;
            const uint16_t* pb = pred_cb + (size_t)prev_tok * rank;
            for (int r = 0; r < rank; ++r) cond[r] = rad_cpu::bf16_to_f32(pb[r]) * hp[r];
            float bv = -1e30f;
            int bi = 0;
            for (int k = 0; k < 16; ++k) {
                int cid = cids[(slot - 1) * 16 + k];
                const uint16_t* sb = succ_cb + (size_t)cid * rank;
                float dot = 0.0f;
                for (int r = 0; r < rank; ++r) dot += rad_cpu::bf16_to_f32(sb[r]) * cond[r];
                float sc = cvals[(slot - 1) * 16 + k] + dot;
                if (softcap > 0.0f) sc = softcap * std::tanh(sc / softcap);
                scores[k] = sc;
                if (sc > bv) { bv = sc; bi = k; }
            }
            int chosen = cids[(slot - 1) * 16 + bi];
            out_toks[slot] = chosen;
            prev_tok = chosen;
            if (d_best_b && evict_alpha > 0.0f) {
                float se = 0.0f;
                for (int k = 0; k < 16; ++k) se += std::exp(scores[k] - bv);
                float eff_a = (evict_alpha > 1.0f) ? (evict_alpha - 1.0f) : evict_alpha;
                float p_slot = std::min(1.0f, (1.0f / std::max(se, 1.0f)) * eff_a);
                p_cum *= p_slot;
                e_emit += p_cum;
                if (slot == 1) e2 = e_emit;
                if (slot == 2) e3 = e_emit;
                if (slot == 3) e4 = e_emit;
                if (slot == 5) e6 = e_emit;
            }
        }
        if (d_best_b) {
            int best_b = K_len;
            if (evict_alpha > 0.0f && K_len == 8) {
                float r2 = e2 / 12.6f, r3 = e3 / 14.0f, r4 = e4 / 15.2f, r6 = e6 / 18.0f, r8 = e_emit / 20.4f;
                float br = r2; best_b = 2;
                if (r3 > br) { br = r3; best_b = 3; }
                if (r4 > br) { br = r4; best_b = 4; }
                if (r6 > br) { br = r6; best_b = 6; }
                if (r8 > br) { best_b = 8; }
            }
            d_best_b[u] = best_b;
        }
    }
    return 0;
}

RAD_API int rad_dflash2_select_tree(
    void*, const int* cand_ids, const float* cand_vals, const float* h_proj,
    const uint16_t* pred_cb, const uint16_t* succ_cb,
    int* d_tree_toks, int* d_tree_parent, int* d_tree_depth, uint32_t* d_tree_anc,
    int* d_best_b, int K_len, int tree_b, int rank, float softcap, float evict_alpha
) {
    if (!cand_ids || !cand_vals || !h_proj || !pred_cb || !succ_cb || !d_tree_toks || tree_b <= 0 || tree_b > 32) return 1;
    std::vector<float> cond(rank);
    float scores[16];
    int node_tok[32], node_par[32], node_dep[32];
    uint32_t node_anc[32];
    float node_lp[32];
    float pool_lp[32][16];
    int pool_tok[32][16];
    for (int i = 0; i < 32; ++i) {
        for (int k = 0; k < 16; ++k) { pool_lp[i][k] = -1e30f; pool_tok[i][k] = 0; }
    }
    node_tok[0] = d_tree_toks[0];
    node_par[0] = -1;
    node_dep[0] = 0;
    node_anc[0] = 1u;
    node_lp[0] = 0.0f;
    for (int step = 0; step < tree_b; ++step) {
        if (step > 0) {
            float best_lp = -1e30f;
            int best_u = 0, best_c = 0;
            for (int u = 0; u < step; ++u) {
                if (node_dep[u] >= K_len - 1) continue;
                for (int k = 0; k < 16; ++k) {
                    if (pool_lp[u][k] > best_lp) {
                        best_lp = pool_lp[u][k];
                        best_u = u;
                        best_c = k;
                    }
                }
            }
            pool_lp[best_u][best_c] = -1e30f;
            node_tok[step] = pool_tok[best_u][best_c];
            node_par[step] = best_u;
            node_dep[step] = node_dep[best_u] + 1;
            node_anc[step] = node_anc[best_u] | (1u << (uint32_t)step);
            node_lp[step] = best_lp;
        }
        if (step == tree_b - 1) break;
        int dep = node_dep[step];
        if (dep < K_len - 1) {
            int slot = dep + 1;
            int pt = node_tok[step];
            const float* hp = h_proj + (size_t)(slot - 1) * rank;
            const uint16_t* pb = pred_cb + (size_t)pt * rank;
            for (int r = 0; r < rank; ++r) cond[r] = rad_cpu::bf16_to_f32(pb[r]) * hp[r];
            float mx = -1e30f;
            for (int k = 0; k < 16; ++k) {
                int cid = cand_ids[(slot - 1) * 16 + k];
                const uint16_t* sb = succ_cb + (size_t)cid * rank;
                float dot = 0.0f;
                for (int r = 0; r < rank; ++r) dot += rad_cpu::bf16_to_f32(sb[r]) * cond[r];
                float sc = cand_vals[(slot - 1) * 16 + k] + dot;
                if (softcap > 0.0f) sc = softcap * std::tanh(sc / softcap);
                scores[k] = sc;
                if (sc > mx) mx = sc;
            }
            float se = 0.0f;
            for (int k = 0; k < 16; ++k) se += std::exp(scores[k] - mx);
            float lse = mx + std::log(std::max(se, 1e-30f));
            for (int k = 0; k < 16; ++k) {
                pool_lp[step][k] = node_lp[step] + (scores[k] - lse);
                pool_tok[step][k] = cand_ids[(slot - 1) * 16 + k];
            }
        }
    }
    for (int i = 0; i < tree_b; ++i) {
        d_tree_toks[i] = node_tok[i];
        d_tree_parent[i] = node_par[i];
        d_tree_depth[i] = node_dep[i];
        d_tree_anc[i] = node_anc[i];
    }
    if (d_best_b) {
        *d_best_b = tree_b;
    }
    return 0;
}

RAD_API int rad_gather_dspark_feats_tree(
    void*, const float* bsc_feats, float* dst, const int* d_path,
    int max_batch, int n_embd, int n_tok
) {
    if (!bsc_feats || !dst || !d_path || n_tok <= 0 || max_batch <= 0 || n_embd <= 0) return 1;
    for (int t = 0; t < n_tok; ++t) {
        int src_i = d_path[t];
        if (src_i < 0 || src_i >= max_batch) src_i = 0;
        for (int f = 0; f < 4; ++f) {
            std::memcpy(
                dst + ((size_t)t * 4 + f) * n_embd,
                bsc_feats + ((size_t)f * max_batch + src_i) * n_embd,
                (size_t)n_embd * sizeof(float)
            );
        }
    }
    return 0;
}
}
