#include "bh_dit/bh_dit_compat_ops.hpp"

#if defined(_WIN32)
#include <malloc.h>
#else
#include <unistd.h>
#endif

#if defined(__x86_64__) && defined(__GNUC__)
#include <immintrin.h>
#endif

static std::atomic<int> g_rad_tt_native_llm_active{0};

int rad_tt_shared_native_llm_active() {
    return g_rad_tt_native_llm_active.load(std::memory_order_acquire);
}

void rad_tt_shared_set_native_llm_active(int delta) {
    g_rad_tt_native_llm_active.fetch_add(delta, std::memory_order_acq_rel);
}

namespace bh_dit {

#if defined(__x86_64__) && defined(__GNUC__)
__attribute__((target("avx2,fma")))
static inline float hsum256_avx2(__m256 v) {
    __m128 lo = _mm256_castps256_ps128(v);
    __m128 hi = _mm256_extractf128_ps(v, 1);
    __m128 s = _mm_add_ps(lo, hi);
    s = _mm_hadd_ps(s, s);
    s = _mm_hadd_ps(s, s);
    return _mm_cvtss_f32(s);
}

__attribute__((target("avx2,fma")))
static inline void gemm_f32_row4_avx2(
    const float* w0,
    const float* w1,
    const float* w2,
    const float* w3,
    float b0,
    float b1,
    float b2,
    float b3,
    const float* x,
    float* y,
    int n,
    int k,
    int b,
    int r_base
) {
    int t = 0;
    for (; t + 1 < b; t += 2) {
        const float* x0 = x + static_cast<size_t>(t) * k;
        const float* x1 = x0 + k;
        __m256 c00 = _mm256_setzero_ps(), c01 = _mm256_setzero_ps();
        __m256 c10 = _mm256_setzero_ps(), c11 = _mm256_setzero_ps();
        __m256 c20 = _mm256_setzero_ps(), c21 = _mm256_setzero_ps();
        __m256 c30 = _mm256_setzero_ps(), c31 = _mm256_setzero_ps();
        int i = 0;
        for (; i + 7 < k; i += 8) {
            __m256 vx0 = _mm256_loadu_ps(x0 + i);
            __m256 vx1 = _mm256_loadu_ps(x1 + i);
            __m256 vw0 = _mm256_loadu_ps(w0 + i);
            __m256 vw1 = _mm256_loadu_ps(w1 + i);
            __m256 vw2 = _mm256_loadu_ps(w2 + i);
            __m256 vw3 = _mm256_loadu_ps(w3 + i);
            c00 = _mm256_fmadd_ps(vw0, vx0, c00);
            c01 = _mm256_fmadd_ps(vw0, vx1, c01);
            c10 = _mm256_fmadd_ps(vw1, vx0, c10);
            c11 = _mm256_fmadd_ps(vw1, vx1, c11);
            c20 = _mm256_fmadd_ps(vw2, vx0, c20);
            c21 = _mm256_fmadd_ps(vw2, vx1, c21);
            c30 = _mm256_fmadd_ps(vw3, vx0, c30);
            c31 = _mm256_fmadd_ps(vw3, vx1, c31);
        }
        float s00 = b0 + hsum256_avx2(c00), s01 = b0 + hsum256_avx2(c01);
        float s10 = b1 + hsum256_avx2(c10), s11 = b1 + hsum256_avx2(c11);
        float s20 = b2 + hsum256_avx2(c20), s21 = b2 + hsum256_avx2(c21);
        float s30 = b3 + hsum256_avx2(c30), s31 = b3 + hsum256_avx2(c31);
        for (; i < k; ++i) {
            float xv0 = x0[i], xv1 = x1[i];
            s00 += w0[i] * xv0; s01 += w0[i] * xv1;
            s10 += w1[i] * xv0; s11 += w1[i] * xv1;
            s20 += w2[i] * xv0; s21 += w2[i] * xv1;
            s30 += w3[i] * xv0; s31 += w3[i] * xv1;
        }
        float* y0 = y + static_cast<size_t>(t) * n + r_base;
        float* y1 = y0 + n;
        y0[0] = s00; y0[1] = s10; y0[2] = s20; y0[3] = s30;
        y1[0] = s01; y1[1] = s11; y1[2] = s21; y1[3] = s31;
    }
    for (; t < b; ++t) {
        const float* x0 = x + static_cast<size_t>(t) * k;
        __m256 c0 = _mm256_setzero_ps(), c1 = _mm256_setzero_ps();
        __m256 c2 = _mm256_setzero_ps(), c3 = _mm256_setzero_ps();
        int i = 0;
        for (; i + 7 < k; i += 8) {
            __m256 vx = _mm256_loadu_ps(x0 + i);
            c0 = _mm256_fmadd_ps(_mm256_loadu_ps(w0 + i), vx, c0);
            c1 = _mm256_fmadd_ps(_mm256_loadu_ps(w1 + i), vx, c1);
            c2 = _mm256_fmadd_ps(_mm256_loadu_ps(w2 + i), vx, c2);
            c3 = _mm256_fmadd_ps(_mm256_loadu_ps(w3 + i), vx, c3);
        }
        float s0 = b0 + hsum256_avx2(c0), s1 = b1 + hsum256_avx2(c1);
        float s2 = b2 + hsum256_avx2(c2), s3 = b3 + hsum256_avx2(c3);
        for (; i < k; ++i) {
            float xv = x0[i];
            s0 += w0[i] * xv; s1 += w1[i] * xv; s2 += w2[i] * xv; s3 += w3[i] * xv;
        }
        float* y0 = y + static_cast<size_t>(t) * n + r_base;
        y0[0] = s0; y0[1] = s1; y0[2] = s2; y0[3] = s3;
    }
}

__attribute__((target("avx2,fma")))
static inline void gemm_f32_row1_avx2(
    const float* w0,
    float b0,
    const float* x,
    float* y,
    int n,
    int k,
    int b,
    int r_idx
) {
    for (int t = 0; t < b; ++t) {
        const float* x0 = x + static_cast<size_t>(t) * k;
        __m256 c0 = _mm256_setzero_ps();
        int i = 0;
        for (; i + 7 < k; i += 8) {
            c0 = _mm256_fmadd_ps(_mm256_loadu_ps(w0 + i), _mm256_loadu_ps(x0 + i), c0);
        }
        float s0 = b0 + hsum256_avx2(c0);
        for (; i < k; ++i) s0 += w0[i] * x0[i];
        y[static_cast<size_t>(t) * n + r_idx] = s0;
    }
}
#endif

static inline bool cpu_has_avx2_fma() {
#if defined(__x86_64__) && defined(__GNUC__)
    static const bool ok = (__builtin_cpu_supports("avx2") && __builtin_cpu_supports("fma"));
    return ok;
#else
    return false;
#endif
}

static inline bool resolve_q8_alias_locked(const void* xq, int k, int b, const float*& out_src) {
    out_src = nullptr;
    size_t xqo = 0;
    TtDevBuf* xqb = find_buf_locked(xq, xqo);
    if (!xqb || !xqb->q8_alias.valid || xqo != 0u) return false;
    if (xqb->q8_alias.k != k || xqb->q8_alias.b != b) return false;
    size_t so = 0;
    TtDevBuf* sb = find_buf_locked(xqb->q8_alias.src_ptr, so);
    if (!sb || sb->version != xqb->q8_alias.src_ver) return false;
    out_src = static_cast<const float*>(xqb->q8_alias.src_ptr);
    return true;
}

static inline void set_q8_alias_locked(void* xq, const float* src, int k, int b) {
    if (!xq || !src) return;
    size_t xqo = 0, so = 0;
    TtDevBuf* xqb = find_buf_locked(xq, xqo);
    TtDevBuf* sb = find_buf_locked(src, so);
    if (xqb && sb && xqo == 0u) {
        xqb->q8_alias = Q8Alias{src, sb->version, k, b, true};
    }
}

static inline bool run_bh_gemm_from_q8(
    const void* w_ptr,
    WeightFmt w_fmt,
    const void* xq,
    float* y_ptr,
    int n_out,
    int k_in,
    int m_batch,
    bool prefer_bfp4) {
#ifdef RAD_WITH_TT_METAL
    if (!bh_active()) return false;
    const float* x_f32 = nullptr;
    {
        std::lock_guard<std::recursive_mutex> lk(state().mtx);
        if (!resolve_q8_alias_locked(xq, k_in, m_batch, x_f32)) {
            x_f32 = nullptr;
        }
    }
    if (x_f32) {
        return run_bh_gemm_dev(w_ptr, w_fmt, x_f32, nullptr, y_ptr, n_out, k_in, m_batch, prefer_bfp4, false);
    }
#else
    (void)w_ptr; (void)w_fmt; (void)xq; (void)y_ptr; (void)n_out; (void)k_in; (void)m_batch; (void)prefer_bfp4;
#endif
    return false;
}

}

void rad_tt_bridge_shutdown() {
#ifdef RAD_WITH_TT_METAL
    auto& st = bh_dit::state();
    std::lock_guard<std::recursive_mutex> lk(st.mtx);
    for (int d = 0; d < 8; ++d) {
        st.devs[d].gemm_plans.clear();
        st.devs[d].fa_plans.clear();
        st.devs[d].norm_plan.reset();
        st.devs[d].qk_plans.clear();
        st.devs[d].elt_plan.reset();
        st.devs[d].vae_norm_plan.reset();
        st.devs[d].vae_spatial_plan_multi.reset();
        st.devs[d].vae_spatial_plan_single.reset();
        st.devs[d].dummy_dram.reset();
        st.devs[d].dram_alloc_bytes.store(0ULL, std::memory_order_relaxed);
    }
    for (auto& kv : st.bufs) {
        if (kv.second) {
            kv.second->weight_cache.clear();
            kv.second->dev_buf.reset();
            kv.second->dev_buf_bytes = 0;
            kv.second->dev_buf_dev_id = -1;
        }
    }
#endif
}

struct ScopedBhDev {
    int prev;
    explicit ScopedBhDev(int dev_id) : prev(bh_dit::cur_dev_tls()) {
        if (dev_id >= 0 && dev_id < 8) bh_dit::cur_dev_tls() = dev_id;
    }
    ~ScopedBhDev() { bh_dit::cur_dev_tls() = prev; }
};

extern "C" {
RAD_TT_API int hipMalloc(void** ptr, size_t size);
RAD_TT_API int hipFree(void* ptr);
RAD_TT_API int hipMemcpy(void* dst, const void* src, size_t size, int kind);
}

int rad_tt_bh_dit_adaln_mrope(
    int dev_id,
    const float* x,
    const float* shift,
    const float* scale,
    const float* gate,
    const float* residual,
    const float* cos_tab,
    const float* sin_tab,
    float* out,
    int seq,
    int dim,
    int head_dim,
    int norm_kind,
    float eps) {
    ScopedBhDev sdev(dev_id);
#ifdef RAD_WITH_TT_METAL
    if (!bh_dit::bh_active() || !x || !out || seq <= 0 || dim <= 0 || head_dim <= 0 || (dim & 15) != 0) return -1;
    void *dx = nullptr, *dmod = nullptr, *dy = nullptr;
    size_t xbytes = static_cast<size_t>(seq) * dim * 4u;
    size_t mbytes = static_cast<size_t>(dim) * 2u * 4u;
    if (hipMalloc(&dx, xbytes) != 0 || hipMalloc(&dmod, mbytes) != 0 || hipMalloc(&dy, xbytes) != 0) {
        hipFree(dx); hipFree(dmod); hipFree(dy);
        return -1;
    }
    std::vector<float> mod_v(static_cast<size_t>(dim) * 2u, 0.0f);
    for (int i = 0; i < dim; ++i) {
        mod_v[i] = shift ? shift[i] : 0.0f;
        mod_v[dim + i] = scale ? scale[i] : 0.0f;
    }
    hipMemcpy(dx, x, xbytes, 1);
    hipMemcpy(dmod, mod_v.data(), mbytes, 1);
    bool ok = false;
    if (norm_kind == 0) {
        ok = bh_dit::run_bh_norm_adaln_dev(static_cast<const float*>(dx), static_cast<const float*>(dmod), nullptr, static_cast<float*>(dy), seq, dim, eps, 0u, 0.0f);
    } else {
        std::vector<float> sc_only(static_cast<size_t>(dim), 1.0f);
        for (int i = 0; i < dim; ++i) sc_only[i] = scale ? (1.0f + scale[i]) : 1.0f;
        hipMemcpy(dmod, sc_only.data(), static_cast<size_t>(dim) * 4u, 1);
        ok = bh_dit::run_bh_norm_adaln_dev(static_cast<const float*>(dx), static_cast<const float*>(dmod), nullptr, static_cast<float*>(dy), seq, dim, eps, 4u, 0.0f);
        if (ok && shift) {
            hipMemcpy(dmod, shift, static_cast<size_t>(dim) * 4u, 1);
            std::lock_guard<std::recursive_mutex> lk(bh_dit::state().mtx);
            size_t o1 = 0, o2 = 0;
            auto* bm = bh_dit::find_buf_locked(dmod, o1);
            auto* by = bh_dit::find_buf_locked(dy, o2);
            ok = bh_dit::launch_spatial_op_locked(bh_dit::get_dev(), 13u, bm, 0u, nullptr, 0u, nullptr, 0u, nullptr, 0u, by, 0u, true, false, static_cast<uint32_t>(dim), static_cast<uint32_t>(seq), 0u, 0u, 0u, 0u);
        }
    }
    if (ok && gate && residual) {
        void *dres = nullptr, *dgate = nullptr;
        hipMalloc(&dres, xbytes);
        hipMalloc(&dgate, static_cast<size_t>(dim) * 4u);
        hipMemcpy(dres, residual, xbytes, 1);
        hipMemcpy(dgate, gate, static_cast<size_t>(dim) * 4u, 1);
        {
            std::lock_guard<std::recursive_mutex> lk(bh_dit::state().mtx);
            size_t o0 = 0, o1 = 0, o2 = 0;
            auto* by = bh_dit::find_buf_locked(dy, o0);
            auto* bg = bh_dit::find_buf_locked(dgate, o1);
            auto* br = bh_dit::find_buf_locked(dres, o2);
            ok = bh_dit::launch_spatial_op_locked(bh_dit::get_dev(), 10u, by, 0u, nullptr, 0u, bg, 0u, nullptr, 0u, br, 0u, true, false, static_cast<uint32_t>(dim), static_cast<uint32_t>(seq), 0u, 0u, 0u, 0u);
        }
        if (ok) hipMemcpy(out, dres, xbytes, 2);
        hipFree(dres);
        hipFree(dgate);
    } else if (ok) {
        hipMemcpy(out, dy, xbytes, 2);
    }
    hipFree(dx); hipFree(dmod); hipFree(dy);
    if (!ok) return -1;
    if (cos_tab && sin_tab) {
        int n_heads = dim / head_dim;
        int half = head_dim / 2;
        for (int s = 0; s < seq; ++s) {
            const float* cs = cos_tab + static_cast<size_t>(s) * half;
            const float* sn = sin_tab + static_cast<size_t>(s) * half;
            float* orow = out + static_cast<size_t>(s) * dim;
            for (int h = 0; h < n_heads; ++h) {
                float* hr = orow + static_cast<size_t>(h) * head_dim;
                for (int i = 0; i < half; ++i) {
                    float a = hr[i];
                    float b = hr[i + half];
                    hr[i] = a * cs[i] - b * sn[i];
                    hr[i + half] = b * cs[i] + a * sn[i];
                }
            }
        }
    }
    return 0;
#else
    (void)x; (void)shift; (void)scale; (void)gate; (void)residual; (void)cos_tab; (void)sin_tab;
    (void)out; (void)seq; (void)dim; (void)head_dim; (void)norm_kind; (void)eps;
    return -1;
#endif
}

int rad_tt_bh_sdpa(
    int dev_id,
    const float* q, const float* k, const float* v, float* out,
    int q_len, int kv_len, int n_head, int n_head_kv, int dh, int is_causal) {
    ScopedBhDev sdev(dev_id);
#ifdef RAD_WITH_TT_METAL
    if (!bh_dit::bh_active() || !q || !k || !v || !out || q_len <= 0 || kv_len <= 0 || n_head <= 0 || dh <= 0) return -1;
    int nkv = (n_head_kv > 0) ? n_head_kv : n_head;
    size_t qb = static_cast<size_t>(q_len) * n_head * dh * 4u;
    size_t kvb = static_cast<size_t>(kv_len) * nkv * dh * 4u;
    void *dq = nullptr, *dk = nullptr, *dv = nullptr, *dout = nullptr;
    if (hipMalloc(&dq, qb) != 0 || hipMalloc(&dk, kvb) != 0 || hipMalloc(&dv, kvb) != 0 || hipMalloc(&dout, qb) != 0) {
        hipFree(dq); hipFree(dk); hipFree(dv); hipFree(dout);
        return -1;
    }
    hipMemcpy(dq, q, qb, 1);
    hipMemcpy(dk, k, kvb, 1);
    hipMemcpy(dv, v, kvb, 1);
    bool ok = bh_dit::run_bh_flash_attn_dev(dq, dk, dv, static_cast<float*>(dout), q_len, kv_len, n_head, nkv, dh, is_causal, 0u, 0, kv_len, 0);
    if (ok) hipMemcpy(out, dout, qb, 2);
    hipFree(dq); hipFree(dk); hipFree(dv); hipFree(dout);
    return ok ? 0 : -1;
#else
    (void)q; (void)k; (void)v; (void)out; (void)q_len; (void)kv_len; (void)n_head; (void)n_head_kv; (void)dh; (void)is_causal;
    return -1;
#endif
}

int rad_tt_bh_vae_gn_silu_conv2d(
    int dev_id,
    const float* x, const float* gn_w, const float* gn_b,
    const float* conv_w, const float* conv_b, float* out,
    int c_in, int h, int w, int groups, int c_out,
    int kh, int kw, int stride, int pad, float eps, int fuse_silu) {
    ScopedBhDev sdev(dev_id);
#ifdef RAD_WITH_TT_METAL
    if (!bh_dit::bh_active() || !x || !conv_w || !out) return -1;
    int hw = h * w;
    int oh = (h + 2 * pad - kh) / stride + 1;
    int ow = (w + 2 * pad - kw) / stride + 1;
    if ((hw & 15) != 0 || oh <= 0 || ow <= 0) return -1;
    size_t xb = static_cast<size_t>(c_in) * hw * 4u;
    size_t wb = static_cast<size_t>(c_out) * c_in * kh * kw * 4u;
    size_t yb = static_cast<size_t>(c_out) * oh * ow * 4u;
    void *dx = nullptr, *dact = nullptr, *dgw = nullptr, *dgb = nullptr, *dcw = nullptr, *dcb = nullptr, *dy = nullptr;
    hipMalloc(&dx, xb);
    hipMalloc(&dact, xb);
    hipMalloc(&dgw, static_cast<size_t>(c_in) * 4u);
    hipMalloc(&dgb, static_cast<size_t>(c_in) * 4u);
    hipMalloc(&dcw, wb);
    hipMalloc(&dy, yb);
    if (conv_b) hipMalloc(&dcb, static_cast<size_t>(c_out) * 4u);
    std::vector<float> ones(static_cast<size_t>(c_in), 1.0f), zeros(static_cast<size_t>(c_in), 0.0f);
    hipMemcpy(dx, x, xb, 1);
    hipMemcpy(dgw, gn_w ? gn_w : ones.data(), static_cast<size_t>(c_in) * 4u, 1);
    hipMemcpy(dgb, gn_b ? gn_b : zeros.data(), static_cast<size_t>(c_in) * 4u, 1);
    hipMemcpy(dcw, conv_w, wb, 1);
    if (conv_b) hipMemcpy(dcb, conv_b, static_cast<size_t>(c_out) * 4u, 1);
    bool ok = bh_dit::run_bh_vae_norm_dev(static_cast<const float*>(dx), static_cast<const float*>(dgw), static_cast<const float*>(dgb), static_cast<float*>(dact), c_in, hw, groups, eps, fuse_silu, 0u);
    if (ok) ok = bh_dit::run_bh_conv2d_dev(static_cast<const float*>(dact), static_cast<const float*>(dcw), static_cast<const float*>(dcb), static_cast<float*>(dy), c_in, c_out, h, w, oh, ow, kh, kw, stride, pad);
    if (ok) hipMemcpy(out, dy, yb, 2);
    hipFree(dx); hipFree(dact); hipFree(dgw); hipFree(dgb); hipFree(dcw); hipFree(dcb); hipFree(dy);
    return ok ? 0 : -1;
#else
    (void)x; (void)gn_w; (void)gn_b; (void)conv_w; (void)conv_b; (void)out;
    (void)c_in; (void)h; (void)w; (void)groups; (void)c_out; (void)kh; (void)kw; (void)stride; (void)pad; (void)eps; (void)fuse_silu;
    return -1;
#endif
}

int rad_tt_bh_rmsnorm_rope(
    int dev_id,
    float* x, const float* weight, const float* cos_tab, const float* sin_tab,
    int seq, int n_head, int head_dim, float eps) {
    ScopedBhDev sdev(dev_id);
#ifdef RAD_WITH_TT_METAL
    if (!bh_dit::bh_active() || !x || !weight || !cos_tab || !sin_tab || seq <= 0 || n_head <= 0 || head_dim <= 0) return -1;
    int dim = n_head * head_dim;
    if ((dim & 15) != 0) return -1;
    size_t xb = static_cast<size_t>(seq) * dim * 4u;
    void *dx = nullptr, *dw = nullptr, *dy = nullptr;
    hipMalloc(&dx, xb);
    hipMalloc(&dw, static_cast<size_t>(dim) * 4u);
    hipMalloc(&dy, xb);
    hipMemcpy(dx, x, xb, 1);
    hipMemcpy(dw, weight, static_cast<size_t>(dim) * 4u, 1);
    bool ok = bh_dit::run_bh_norm_adaln_dev(static_cast<const float*>(dx), static_cast<const float*>(dw), nullptr, static_cast<float*>(dy), seq, dim, eps, 4u, 0.0f);
    if (ok) hipMemcpy(x, dy, xb, 2);
    hipFree(dx); hipFree(dw); hipFree(dy);
    if (!ok) return -1;
    int half = head_dim / 2;
    for (int s = 0; s < seq; ++s) {
        const float* cs = cos_tab + static_cast<size_t>(s) * half;
        const float* sn = sin_tab + static_cast<size_t>(s) * half;
        for (int h = 0; h < n_head; ++h) {
            float* hr = x + (static_cast<size_t>(s) * n_head + h) * head_dim;
            for (int i = 0; i < half; ++i) {
                float a = hr[i], b = hr[i + half];
                hr[i] = a * cs[i] - b * sn[i];
                hr[i + half] = b * cs[i] + a * sn[i];
            }
        }
    }
    return 0;
#else
    (void)x; (void)weight; (void)cos_tab; (void)sin_tab; (void)seq; (void)n_head; (void)head_dim; (void)eps;
    return -1;
#endif
}

extern "C" {

RAD_TT_API int hipMalloc(void** ptr, size_t size) {
    if (!ptr) return 1;
    size_t sz = size > 0u ? size : 16u;
    void* p = nullptr;
#if defined(_WIN32)
    p = _aligned_malloc(sz, 64);
    if (!p) { *ptr = nullptr; return 2; }
#else
    if (posix_memalign(&p, 64, sz) != 0 || !p) { *ptr = nullptr; return 2; }
#endif
    int dev_id = bh_dit::cur_dev_clamped();
    auto ent = std::make_unique<bh_dit::TtDevBuf>();
    ent->host_ptr = p;
    ent->size = sz;
    ent->alloc_dev_id = dev_id;
    ent->host_dirty = false;
    ent->dev_dirty = false;
    ent->version = 1;
    auto& st = bh_dit::state();
    {
        std::lock_guard<std::recursive_mutex> lk(st.mtx);
        st.bufs[reinterpret_cast<uintptr_t>(p)] = std::move(ent);
    }
    st.devs[dev_id].logical_alloc_bytes.fetch_add(static_cast<uint64_t>(sz), std::memory_order_relaxed);
    *ptr = p;
    return 0;
}

RAD_TT_API int hipFree(void* ptr) {
    if (!ptr) return 0;
    auto& st = bh_dit::state();
    std::unique_ptr<bh_dit::TtDevBuf> owned;
    {
        std::lock_guard<std::recursive_mutex> lk(st.mtx);
        auto it = st.bufs.find(reinterpret_cast<uintptr_t>(ptr));
        if (it != st.bufs.end()) {
            owned = std::move(it->second);
            st.bufs.erase(it);
        }
    }
    if (owned) {
        bh_dit::sub_dev_logical_bytes(owned->alloc_dev_id, static_cast<uint64_t>(owned->size));
#ifdef RAD_WITH_TT_METAL
        if (owned->dev_buf_bytes > 0u) {
            bh_dit::sub_dev_dram_bytes(owned->dev_buf_dev_id, owned->dev_buf_bytes);
            rad_tt_shared_sub_dram_bytes(owned->dev_buf_bytes);
            owned->dev_buf.reset();
        }
        for (auto& kv : owned->weight_cache) {
            bh_dit::sub_dev_dram_bytes(kv.second.dev_id, kv.second.bytes);
            rad_tt_shared_sub_dram_bytes(kv.second.bytes);
        }
        owned->weight_cache.clear();
#endif
    }
#if defined(_WIN32)
    _aligned_free(ptr);
#else
    std::free(ptr);
#endif
    return 0;
}

RAD_TT_API int hipHostMalloc(void** ptr, size_t size, unsigned int) {
    if (!ptr) return 1;
    size_t sz = size > 0u ? size : 16u;
#if defined(_WIN32)
    *ptr = _aligned_malloc(sz, 64);
    return *ptr ? 0 : 2;
#else
    void* p = nullptr;
    if (posix_memalign(&p, 64, sz) != 0) { *ptr = nullptr; return 2; }
    *ptr = p;
    return 0;
#endif
}

RAD_TT_API int hipHostFree(void* ptr) {
    if (!ptr) return 0;
#if defined(_WIN32)
    _aligned_free(ptr);
#else
    std::free(ptr);
#endif
    return 0;
}

RAD_TT_API int hipMemcpy(void* dst, const void* src, size_t size, int kind) {
    if (size == 0u || !dst || !src) return 0;
    auto& st = bh_dit::state();
    std::lock_guard<std::recursive_mutex> lk(st.mtx);
    size_t doff = 0, soff = 0;
    bh_dit::TtDevBuf* db = bh_dit::find_buf_locked(dst, doff);
    bh_dit::TtDevBuf* sb = bh_dit::find_buf_locked(src, soff);
    (void)sb;

#ifdef RAD_WITH_TT_METAL
    if (kind == 3 && db && sb && bh_dit::bh_active() && (size & 3u) == 0u && (doff & 3u) == 0u && (soff & 3u) == 0u) {
        int cur_d = bh_dit::cur_dev_clamped();
        bool same_dev = (sb->dev_buf_dev_id < 0 || sb->dev_buf_dev_id == cur_d)
            && (db->dev_buf_dev_id < 0 || db->dev_buf_dev_id == cur_d);
        if (same_dev && (sb->dev_dirty || db->dev_dirty)) {
            auto dev = bh_dit::get_dev();
            if (dev) {
                uint32_t n_elems = static_cast<uint32_t>(size >> 2);
                bool dst_partial = (doff != 0u) || (size < db->size);
                bool single_core = (((doff >> 2) & 15u) != 0u) || ((n_elems & 15u) != 0u);
                if (bh_dit::launch_spatial_op_locked(dev, 9u, sb, static_cast<uint32_t>(soff >> 2), nullptr, 0u, nullptr, 0u, nullptr, 0u, db, static_cast<uint32_t>(doff >> 2), dst_partial, single_core, n_elems, 0u, 0u, 0u, 0u, 0u)) {
                    db->q8_alias.valid = false;
                    return 0;
                }
            }
        }
    }
    if (sb && sb->dev_dirty) {
        bh_dit::ensure_on_host_locked(sb);
    }
    if (db && db->dev_dirty) {
        if (doff != 0u || size < db->size) {
            bh_dit::ensure_on_host_locked(db);
        } else {
            db->dev_dirty = false;
        }
    }
#endif
    if (dst != src) {
        std::memcpy(dst, src, size);
    }
    if (db) {
        db->host_dirty = true;
        db->dev_dirty = false;
        db->version++;
        db->q8_alias.valid = false;
#ifdef RAD_WITH_TT_METAL
        if (!db->weight_cache.empty()) {
            for (auto& kv : db->weight_cache) {
                bh_dit::sub_dev_dram_bytes(kv.second.dev_id, kv.second.bytes);
                rad_tt_shared_sub_dram_bytes(kv.second.bytes);
            }
            db->weight_cache.clear();
        }
#endif
    }
    (void)kind;
    return 0;
}

RAD_TT_API int hipMemcpyAsync(void* dst, const void* src, size_t size, int kind, void*) {
    return hipMemcpy(dst, src, size, kind);
}

RAD_TT_API int hipMemcpyPeerAsync(void* dst, int dst_dev, const void* src, int src_dev, size_t size, void*) {
    if (dst_dev == src_dev) {
        ScopedBhDev sdev(dst_dev);
        return hipMemcpy(dst, src, size, 3);
    }
    {
        ScopedBhDev ssrc(src_dev);
        bh_dit::sync_read(src);
    }
    ScopedBhDev sdst(dst_dev);
    return hipMemcpy(dst, src, size, 1);
}

RAD_TT_API int hipMemset(void* dst, int value, size_t size) {
    if (size == 0u || !dst) return 0;
    auto& st = bh_dit::state();
    std::lock_guard<std::recursive_mutex> lk(st.mtx);
    size_t doff = 0;
    bh_dit::TtDevBuf* db = bh_dit::find_buf_locked(dst, doff);
#ifdef RAD_WITH_TT_METAL
    if (db && db->dev_dirty) {
        if (doff != 0u || size < db->size) {
            bh_dit::ensure_on_host_locked(db);
        } else {
            db->dev_dirty = false;
        }
    }
#endif
    std::memset(dst, value, size);
    if (db) {
        db->host_dirty = true;
        db->dev_dirty = false;
        db->version++;
        db->q8_alias.valid = false;
    }
    return 0;
}

RAD_TT_API int hipMemsetAsync(void* dst, int value, size_t size, void*) {
    return hipMemset(dst, value, size);
}

RAD_TT_API int hipMemsetD32Async(void* dst, int value, size_t count, void*) {
    if (count == 0u || !dst) return 0;
    size_t size = count * 4u;
    (void)size;
    auto& st = bh_dit::state();
    std::lock_guard<std::recursive_mutex> lk(st.mtx);
    size_t doff = 0;
    bh_dit::TtDevBuf* db = bh_dit::find_buf_locked(dst, doff);
#ifdef RAD_WITH_TT_METAL
    if (db && db->dev_dirty) {
        if (doff != 0u || size < db->size) {
            bh_dit::ensure_on_host_locked(db);
        } else {
            db->dev_dirty = false;
        }
    }
#endif
    int32_t* p = reinterpret_cast<int32_t*>(dst);
    std::fill_n(p, count, value);
    if (db) {
        db->host_dirty = true;
        db->dev_dirty = false;
        db->version++;
        db->q8_alias.valid = false;
    }
    return 0;
}

RAD_TT_API int hipStreamCreate(void** s) {
    if (s) *s = reinterpret_cast<void*>(0x1);
    return 0;
}
RAD_TT_API int hipStreamDestroy(void*) { return 0; }
RAD_TT_API int hipStreamSynchronize(void*) {
#ifdef RAD_WITH_TT_METAL
    if (bh_dit::bh_active()) {
        auto dev = bh_dit::get_dev();
        if (dev) {
            std::lock_guard<std::mutex> elk(rad_tt_shared_exec_mutex());
            tt::tt_metal::distributed::Finish(dev->mesh_command_queue(0));
        }
    }
#endif
    return 0;
}
RAD_TT_API int hipDeviceSynchronize(void) {
    return hipStreamSynchronize(nullptr);
}
RAD_TT_API int hipGetDeviceCount(int* count) {
    if (count) {
#ifdef RAD_WITH_TT_METAL
        int n = rad_tt_device_count();
        *count = n > 0 ? n : 1;
#else
        *count = 1;
#endif
    }
    return 0;
}
RAD_TT_API int hipGetDevice(int* dev) {
    if (dev) *dev = bh_dit::cur_dev_clamped();
    return 0;
}
RAD_TT_API int hipSetDevice(int dev) {
    int ndev = 1;
    hipGetDeviceCount(&ndev);
    if (dev >= 0 && dev < 8 && dev < ndev) {
        bh_dit::cur_dev_tls() = dev;
        return 0;
    }
    if (dev >= 0 && dev < 8) {
        bh_dit::cur_dev_tls() = dev;
        return 0;
    }
    return 101;
}
RAD_TT_API int hipSetDeviceFlags(unsigned int) { return 0; }
RAD_TT_API int hipGetDeviceProperties(void* prop, int) {
    if (prop) {
        std::snprintf(static_cast<char*>(prop), 256, "Tenstorrent Blackhole p150a");
    }
    return 0;
}
RAD_TT_API int hipMemGetInfo(size_t* free_b, size_t* total_b) {
    int d = bh_dit::cur_dev_clamped();
    auto& ds = bh_dit::state().devs[d];
    uint64_t total = bh_dit::BH_GDDR6_TOTAL_BYTES;
    uint64_t used = ds.logical_alloc_bytes.load(std::memory_order_relaxed);
    uint64_t dev_dram = ds.dram_alloc_bytes.load(std::memory_order_relaxed);
    if (dev_dram > used) used = dev_dram;
#ifdef RAD_WITH_TT_METAL
    int ndev = rad_tt_device_count();
    if (ndev <= 1) {
        uint64_t dram_u = rad_tt_dram_bytes_allocated();
        if (dram_u > used) used = dram_u;
    } else {
        uint64_t all_bridge_dram = 0ULL;
        for (int i = 0; i < 8; ++i) all_bridge_dram += bh_dit::state().devs[i].dram_alloc_bytes.load(std::memory_order_relaxed);
        uint64_t global_dram = rad_tt_dram_bytes_allocated();
        if (global_dram > all_bridge_dram) {
            uint64_t extra_per_dev = (global_dram - all_bridge_dram) / static_cast<uint64_t>(ndev);
            if (dev_dram + extra_per_dev > used) used = dev_dram + extra_per_dev;
        }
    }
#endif
    uint64_t reserve = 1ULL << 30;
    uint64_t avail = (total > used + reserve) ? (total - used - reserve) : (256ULL << 20);
    if (total_b) *total_b = static_cast<size_t>(total);
    if (free_b) *free_b = static_cast<size_t>(avail);
    return 0;
}
RAD_TT_API int hipGetLastError(void) { return bh_dit::state().last_err; }
RAD_TT_API int hipDeviceCanAccessPeer(int* can, int device, int peer_device) {
    int ndev = 1;
    hipGetDeviceCount(&ndev);
    if (can) {
        *can = (device >= 0 && peer_device >= 0 && device < ndev && peer_device < ndev && device != peer_device) ? 1 : 0;
    }
    return 0;
}
RAD_TT_API int hipDeviceEnablePeerAccess(int, unsigned int) { return 0; }
RAD_TT_API int hipStreamBeginCapture(void*, int) { return 999; }
RAD_TT_API int hipStreamEndCapture(void*, void** g) { if (g) *g = nullptr; return 999; }
RAD_TT_API int hipGraphInstantiate(void** exec, void*, unsigned long long) { if (exec) *exec = nullptr; return 999; }
RAD_TT_API int hipGraphLaunch(void*, void*) { return 999; }
RAD_TT_API int hipGraphExecDestroy(void*) { return 0; }
RAD_TT_API int hipGraphDestroy(void*) { return 0; }
RAD_TT_API int hipEventCreateWithFlags(void** e, unsigned int) { if (e) *e = reinterpret_cast<void*>(0x2); return 0; }
RAD_TT_API int hipEventRecord(void*, void*) { return 0; }
RAD_TT_API int hipEventDestroy(void*) { return 0; }
RAD_TT_API int hipEventElapsedTime(float* ms, void*, void*) { if (ms) *ms = 0.0f; return 0; }
RAD_TT_API int hipStreamWaitEvent(void*, void*, unsigned int) { return 0; }

RAD_TT_API int rad_cache_clear() {
#ifdef RAD_WITH_TT_METAL
    auto& st = bh_dit::state();
    std::lock_guard<std::recursive_mutex> lk(st.mtx);
    for (auto& kv : st.bufs) {
        if (kv.second && !kv.second->weight_cache.empty()) {
            for (auto& wk : kv.second->weight_cache) {
                bh_dit::sub_dev_dram_bytes(wk.second.dev_id, wk.second.bytes);
                rad_tt_shared_sub_dram_bytes(wk.second.bytes);
            }
            kv.second->weight_cache.clear();
        }
    }
#endif
    return 0;
}

RAD_TT_API int rad_q8_0_to_q4_0(void*, const uint8_t* src, uint8_t* dst, size_t n_rows, int nblk) {
    bh_dit::sync_read(src);
    size_t rbytes = bh_dit::q4_soa_row_bytes(nblk);
    bh_dit::parallel_for_host(static_cast<int>(n_rows), [&](int r0, int r1) {
        for (int r = r0; r < r1; ++r) {
            uint8_t* dr = dst + static_cast<size_t>(r) * rbytes;
            uint16_t* dd = reinterpret_cast<uint16_t*>(dr + static_cast<size_t>(nblk) * 16u);
            for (int b = 0; b < nblk; ++b) {
                const uint8_t* sb = src + (static_cast<size_t>(r) * nblk + b) * 34u;
                float d8 = bh_dit::f16_to_f32(static_cast<uint16_t>(sb[0]) | (static_cast<uint16_t>(sb[1]) << 8));
                float vals[32];
                float amax = 0.0f, max_v = 0.0f;
                for (int i = 0; i < 32; ++i) {
                    float v = d8 * static_cast<float>(static_cast<int8_t>(sb[2 + i]));
                    vals[i] = v;
                    float a = std::fabs(v);
                    if (a > amax) { amax = a; max_v = v; }
                }
                float d4 = max_v / -8.0f;
                float inv = (d4 != 0.0f) ? (1.0f / d4) : 0.0f;
                dd[b] = bh_dit::f32_to_f16(d4);
                uint8_t* dq = dr + static_cast<size_t>(b) * 16u;
                for (int j = 0; j < 16; ++j) {
                    int q0 = static_cast<int>(vals[j] * inv + 8.5f);
                    int q1 = static_cast<int>(vals[j + 16] * inv + 8.5f);
                    if (q0 < 0) q0 = 0; else if (q0 > 15) q0 = 15;
                    if (q1 < 0) q1 = 0; else if (q1 > 15) q1 = 15;
                    dq[j] = static_cast<uint8_t>(q0 | (q1 << 4));
                }
            }
        }
    });
    bh_dit::mark_write(dst);
    return 0;
}

RAD_TT_API int rad_bf16_to_q4_0(void*, const uint16_t* src, uint8_t* dst, size_t n_rows, int nblk) {
    bh_dit::sync_read(src);
    size_t rbytes = bh_dit::q4_soa_row_bytes(nblk);
    int k = nblk * 32;
    bh_dit::parallel_for_host(static_cast<int>(n_rows), [&](int r0, int r1) {
        for (int r = r0; r < r1; ++r) {
            const uint16_t* sr = src + static_cast<size_t>(r) * k;
            uint8_t* dr = dst + static_cast<size_t>(r) * rbytes;
            uint16_t* dd = reinterpret_cast<uint16_t*>(dr + static_cast<size_t>(nblk) * 16u);
            for (int b = 0; b < nblk; ++b) {
                float vals[32];
                float amax = 0.0f, max_v = 0.0f;
                for (int i = 0; i < 32; ++i) {
                    float v = bh_dit::bf16_to_f32(sr[b * 32 + i]);
                    vals[i] = v;
                    float a = std::fabs(v);
                    if (a > amax) { amax = a; max_v = v; }
                }
                float d4 = max_v / -8.0f;
                float inv = (d4 != 0.0f) ? (1.0f / d4) : 0.0f;
                dd[b] = bh_dit::f32_to_f16(d4);
                uint8_t* dq = dr + static_cast<size_t>(b) * 16u;
                for (int j = 0; j < 16; ++j) {
                    int q0 = static_cast<int>(vals[j] * inv + 8.5f);
                    int q1 = static_cast<int>(vals[j + 16] * inv + 8.5f);
                    if (q0 < 0) q0 = 0; else if (q0 > 15) q0 = 15;
                    if (q1 < 0) q1 = 0; else if (q1 > 15) q1 = 15;
                    dq[j] = static_cast<uint8_t>(q0 | (q1 << 4));
                }
            }
        }
    });
    bh_dit::mark_write(dst);
    return 0;
}

RAD_TT_API int rad_bf16_to_q8_0(void*, const uint16_t* src, uint8_t* dst, size_t n_rows, int nblk) {
    bh_dit::sync_read(src);
    int k = nblk * 32;
    bh_dit::parallel_for_host(static_cast<int>(n_rows), [&](int r0, int r1) {
        for (int r = r0; r < r1; ++r) {
            const uint16_t* sr = src + static_cast<size_t>(r) * k;
            for (int b = 0; b < nblk; ++b) {
                uint8_t* db = dst + (static_cast<size_t>(r) * nblk + b) * 34u;
                float vals[32];
                float amax = 0.0f;
                for (int i = 0; i < 32; ++i) {
                    float v = bh_dit::bf16_to_f32(sr[b * 32 + i]);
                    vals[i] = v;
                    float a = std::fabs(v);
                    if (a > amax) amax = a;
                }
                float d = amax / 127.0f;
                float inv = amax > 0.0f ? (127.0f / amax) : 0.0f;
                uint16_t dh = bh_dit::f32_to_f16(d);
                db[0] = static_cast<uint8_t>(dh & 0xFFu);
                db[1] = static_cast<uint8_t>(dh >> 8);
                for (int i = 0; i < 32; ++i) {
                    int q = static_cast<int>(std::lrintf(vals[i] * inv));
                    if (q > 127) q = 127; else if (q < -127) q = -127;
                    db[2 + i] = static_cast<uint8_t>(static_cast<int8_t>(q));
                }
            }
        }
    });
    bh_dit::mark_write(dst);
    return 0;
}

RAD_TT_API int rad_bf16_to_q8_soa(void* s, const uint16_t* src, uint8_t* dst, size_t n_rows, int nblk) {
    return rad_bf16_to_q8_0(s, src, dst, n_rows, nblk);
}

RAD_TT_API int rad_bf16_to_f32(void*, const uint16_t* src, float* dst, size_t n) {
    bh_dit::sync_read(src);
    for (size_t i = 0; i < n; ++i) dst[i] = bh_dit::bf16_to_f32(src[i]);
    bh_dit::mark_write(dst);
    return 0;
}

RAD_TT_API int rad_quantize_q8_1(void*, const float* x, void* y, int k, int b) {
#ifdef RAD_WITH_TT_METAL
    if (bh_dit::bh_active()) {
        std::lock_guard<std::recursive_mutex> lk(bh_dit::state().mtx);
        size_t xo = 0, yo = 0;
        if (bh_dit::find_buf_locked(x, xo) && bh_dit::find_buf_locked(y, yo) && yo == 0u) {
            bh_dit::set_q8_alias_locked(y, x, k, b);
            return 0;
        }
    }
#endif
    bh_dit::sync_read(x);
    int nblk = k >> 5;
    auto* out = reinterpret_cast<bh_dit::Q8_1Blk*>(y);
    bh_dit::parallel_for_host(b, [&](int t0, int t1) {
        for (int t = t0; t < t1; ++t) {
            bh_dit::quantize_row_q8_1_h(x + static_cast<size_t>(t) * k, out + static_cast<size_t>(t) * nblk, k);
        }
    });
    bh_dit::mark_write(y);
    return 0;
}

RAD_TT_API int rad_quantize_q8_1_x3(void* s, const float* x0, const float* x1, const float* x2, void* y0, void* y1, void* y2, int k, int b) {
    rad_quantize_q8_1(s, x0, y0, k, b);
    rad_quantize_q8_1(s, x1, y1, k, b);
    rad_quantize_q8_1(s, x2, y2, k, b);
    return 0;
}

RAD_TT_API int rad_llm_gemm_q4_f32_try(void*, const uint8_t* w, const float* x_f32, float* y_f32, int n, int k, int b) {
#ifdef RAD_WITH_TT_METAL
    bool use_bfp4 = (k >= 256 && n >= 256);
    if (bh_dit::run_bh_gemm_dev(w, bh_dit::WFMT_Q4_0, x_f32, nullptr, y_f32, n, k, b, use_bfp4, false)) {
        return 0;
    }
#else
    (void)w; (void)x_f32; (void)y_f32; (void)n; (void)k; (void)b;
#endif
    return 1;
}

RAD_TT_API int rad_llm_gemm_q8_f32_try(void*, const uint8_t* w, const float* x_f32, float* y_f32, int n, int k, int b) {
#ifdef RAD_WITH_TT_METAL
    if (bh_dit::run_bh_gemm_dev(w, bh_dit::WFMT_Q8_0, x_f32, nullptr, y_f32, n, k, b, false, false)) {
        return 0;
    }
#else
    (void)w; (void)x_f32; (void)y_f32; (void)n; (void)k; (void)b;
#endif
    return 1;
}

RAD_TT_API int rad_gemm_q4_0_sudot4(void*, const uint8_t* w, const void* xq, float* y, int n, int k, int b) {
    bool use_bfp4 = (k >= 256 && n >= 256);
    if (bh_dit::run_bh_gemm_from_q8(w, bh_dit::WFMT_Q4_0, xq, y, n, k, b, use_bfp4)) {
        return 0;
    }
    bh_dit::sync_read(w);
    bh_dit::sync_read(xq);
    int nblk = k >> 5;
    size_t rbytes = bh_dit::q4_soa_row_bytes(nblk);
    const auto* xqp = reinterpret_cast<const bh_dit::Q8_1Blk*>(xq);
    bh_dit::parallel_for_host(n, [&](int r0, int r1) {
        for (int r = r0; r < r1; ++r) {
            const uint8_t* wr = w + static_cast<size_t>(r) * rbytes;
            for (int t = 0; t < b; ++t) {
                y[static_cast<size_t>(t) * n + r] = bh_dit::dot_q4_soa_q8_1_h(wr, xqp + static_cast<size_t>(t) * nblk, nblk);
            }
        }
    });
    bh_dit::mark_write(y);
    return 0;
}

RAD_TT_API int rad_gemm_q4_0_wmma(void* s, const uint8_t* w, const void* xq, float* y, int n, int k, int b) {
    return rad_gemm_q4_0_sudot4(s, w, xq, y, n, k, b);
}

RAD_TT_API int rad_gemm_q8_0_sudot4(void*, const uint8_t* w, const void* xq, float* y, int n, int k, int b) {
    if (bh_dit::run_bh_gemm_from_q8(w, bh_dit::WFMT_Q8_0, xq, y, n, k, b, false)) {
        return 0;
    }
    bh_dit::sync_read(w);
    bh_dit::sync_read(xq);
    int nblk = k >> 5;
    size_t rbytes = static_cast<size_t>(nblk) * 34u;
    const auto* xqp = reinterpret_cast<const bh_dit::Q8_1Blk*>(xq);
    bh_dit::parallel_for_host(n, [&](int r0, int r1) {
        for (int r = r0; r < r1; ++r) {
            const uint8_t* wr = w + static_cast<size_t>(r) * rbytes;
            for (int t = 0; t < b; ++t) {
                y[static_cast<size_t>(t) * n + r] = bh_dit::dot_q8_0_q8_1_h(wr, xqp + static_cast<size_t>(t) * nblk, nblk);
            }
        }
    });
    bh_dit::mark_write(y);
    return 0;
}

RAD_TT_API int rad_gemm_q8_soa_sudot4(void* s, const uint8_t* w, const void* xq, float* y, int n, int k, int b) {
    return rad_gemm_q8_0_sudot4(s, w, xq, y, n, k, b);
}

RAD_TT_API int rad_gemm_q8_0(void* s, const uint8_t* w, const float* x, float* y, int n, int k, int b) {
#ifdef RAD_WITH_TT_METAL
    if (bh_dit::run_bh_gemm_dev(w, bh_dit::WFMT_Q8_0, x, nullptr, y, n, k, b, false, false)) {
        return 0;
    }
#endif
    int nblk = k >> 5;
    std::vector<bh_dit::Q8_1Blk> tmp(static_cast<size_t>(b) * nblk);
    bh_dit::sync_read(x);
    for (int t = 0; t < b; ++t) bh_dit::quantize_row_q8_1_h(x + static_cast<size_t>(t) * k, tmp.data() + static_cast<size_t>(t) * nblk, k);
    return rad_gemm_q8_0_sudot4(s, w, tmp.data(), y, n, k, b);
}

RAD_TT_API int rad_gemv_q8_0(void* s, const uint8_t* w, const float* x, float* y, int n, int k) {
    return rad_gemm_q8_0(s, w, x, y, n, k, 1);
}

RAD_TT_API int rad_gemm_bf16(void*, const uint16_t* w, const float* x, float* y, int n, int k, int b) {
#ifdef RAD_WITH_TT_METAL
    if (bh_dit::run_bh_gemm_dev(w, bh_dit::WFMT_BF16, x, nullptr, y, n, k, b, false, false)) {
        return 0;
    }
#endif
    bh_dit::sync_read(w);
    bh_dit::sync_read(x);
    bh_dit::parallel_for_host(n, [&](int r0, int r1) {
        for (int r = r0; r < r1; ++r) {
            const uint16_t* wr = w + static_cast<size_t>(r) * k;
            for (int t = 0; t < b; ++t) {
                const float* xt = x + static_cast<size_t>(t) * k;
                float sum = 0.0f;
                for (int i = 0; i < k; ++i) sum += bh_dit::bf16_to_f32(wr[i]) * xt[i];
                y[static_cast<size_t>(t) * n + r] = sum;
            }
        }
    });
    bh_dit::mark_write(y);
    return 0;
}

RAD_TT_API int rad_gemv_bf16(void* s, const uint16_t* w, const float* x, float* y, int n, int k) {
    return rad_gemm_bf16(s, w, x, y, n, k, 1);
}

RAD_TT_API int rad_gemm_f32(void*, const float* w, const float* x, float* y, int n, int k, int b) {
#ifdef RAD_WITH_TT_METAL
    if (bh_dit::run_bh_gemm_dev(w, bh_dit::WFMT_F32, x, nullptr, y, n, k, b, false, false)) {
        return 0;
    }
#endif
    bh_dit::sync_read(w);
    bh_dit::sync_read(x);
    bh_dit::parallel_for_host(n, [&](int r0, int r1) {
        for (int r = r0; r < r1; ++r) {
            const float* wr = w + static_cast<size_t>(r) * k;
            for (int t = 0; t < b; ++t) {
                const float* xt = x + static_cast<size_t>(t) * k;
                float sum = 0.0f;
                for (int i = 0; i < k; ++i) sum += wr[i] * xt[i];
                y[static_cast<size_t>(t) * n + r] = sum;
            }
        }
    });
    bh_dit::mark_write(y);
    return 0;
}

RAD_TT_API int rad_gemv_f32(void* s, const float* w, const float* x, float* y, int n, int k) {
    return rad_gemm_f32(s, w, x, y, n, k, 1);
}

RAD_TT_API int rad_gemm_f16_bias(void*, const uint16_t* w, const float* bias, const float* x, float* y, int n, int k, int b) {
#ifdef RAD_WITH_TT_METAL
    if (bh_dit::run_bh_gemm_dev(w, bh_dit::WFMT_F16, x, bias, y, n, k, b, false, false)) {
        return 0;
    }
#endif
    bh_dit::sync_read(w);
    bh_dit::sync_read(bias);
    bh_dit::sync_read(x);
    const bool use_avx2 = bh_dit::cpu_has_avx2_fma();
    bh_dit::parallel_for_host(n, [&](int r0, int r1) {
        std::vector<float> wf(static_cast<size_t>(4) * static_cast<size_t>(k));
        float* w0 = wf.data();
        float* w1 = w0 + k;
        float* w2 = w1 + k;
        float* w3 = w2 + k;
        int r = r0;
        for (; r + 3 < r1; r += 4) {
            const uint16_t* wr0 = w + static_cast<size_t>(r) * k;
            const uint16_t* wr1 = wr0 + k;
            const uint16_t* wr2 = wr1 + k;
            const uint16_t* wr3 = wr2 + k;
            for (int i = 0; i < k; ++i) {
                w0[i] = bh_dit::f16_to_f32(wr0[i]);
                w1[i] = bh_dit::f16_to_f32(wr1[i]);
                w2[i] = bh_dit::f16_to_f32(wr2[i]);
                w3[i] = bh_dit::f16_to_f32(wr3[i]);
            }
            float b0 = bias ? bias[r] : 0.0f;
            float b1 = bias ? bias[r + 1] : 0.0f;
            float b2 = bias ? bias[r + 2] : 0.0f;
            float b3 = bias ? bias[r + 3] : 0.0f;
#if defined(__x86_64__) && defined(__GNUC__)
            if (use_avx2) {
                bh_dit::gemm_f32_row4_avx2(w0, w1, w2, w3, b0, b1, b2, b3, x, y, n, k, b, r);
                continue;
            }
#endif
            for (int t = 0; t < b; ++t) {
                const float* xt = x + static_cast<size_t>(t) * k;
                float s0 = b0, s1 = b1, s2 = b2, s3 = b3;
                for (int i = 0; i < k; ++i) {
                    float xv = xt[i];
                    s0 += w0[i] * xv;
                    s1 += w1[i] * xv;
                    s2 += w2[i] * xv;
                    s3 += w3[i] * xv;
                }
                float* yt = y + static_cast<size_t>(t) * n + r;
                yt[0] = s0; yt[1] = s1; yt[2] = s2; yt[3] = s3;
            }
        }
        for (; r < r1; ++r) {
            const uint16_t* wr0 = w + static_cast<size_t>(r) * k;
            for (int i = 0; i < k; ++i) w0[i] = bh_dit::f16_to_f32(wr0[i]);
            float b0 = bias ? bias[r] : 0.0f;
#if defined(__x86_64__) && defined(__GNUC__)
            if (use_avx2) {
                bh_dit::gemm_f32_row1_avx2(w0, b0, x, y, n, k, b, r);
                continue;
            }
#endif
            for (int t = 0; t < b; ++t) {
                const float* xt = x + static_cast<size_t>(t) * k;
                float sum = b0;
                for (int i = 0; i < k; ++i) sum += w0[i] * xt[i];
                y[static_cast<size_t>(t) * n + r] = sum;
            }
        }
    });
    bh_dit::mark_write(y);
    return 0;
}

RAD_TT_API int rad_llm_gemm_q1_0(void*, const uint8_t* w, const float* x, float* y, int n, int k, int b) {
#ifdef RAD_WITH_TT_METAL
    if (bh_dit::run_bh_gemm_dev(w, bh_dit::WFMT_Q1_0, x, nullptr, y, n, k, b, true, false)) {
        return 0;
    }
#endif
    bh_dit::sync_read(w);
    bh_dit::sync_read(x);
    int nblk = k >> 7;
    size_t rbytes = static_cast<size_t>(nblk) * 18u;
    bh_dit::parallel_for_host(n, [&](int r0, int r1) {
        for (int r = r0; r < r1; ++r) {
            const uint8_t* wr = w + static_cast<size_t>(r) * rbytes;
            for (int t = 0; t < b; ++t) {
                const float* xt = x + static_cast<size_t>(t) * k;
                float acc = 0.0f;
                for (int bi = 0; bi < nblk; ++bi) {
                    const uint8_t* blk = wr + static_cast<size_t>(bi) * 18u;
                    float d = bh_dit::f16_to_f32(static_cast<uint16_t>(blk[0]) | (static_cast<uint16_t>(blk[1]) << 8));
                    float bs = 0.0f;
                    const float* xb = xt + static_cast<size_t>(bi) * 128u;
                    for (int j = 0; j < 128; ++j) bs += (((blk[2 + (j >> 3)] >> (j & 7)) & 1u) ? 1.0f : -1.0f) * xb[j];
                    acc += d * bs;
                }
                y[static_cast<size_t>(t) * n + r] = acc;
            }
        }
    });
    bh_dit::mark_write(y);
    return 0;
}

RAD_TT_API int rad_llm_gemm_q2_0(void*, const uint8_t* w, const float* x, float* y, int n, int k, int b) {
#ifdef RAD_WITH_TT_METAL
    if (bh_dit::run_bh_gemm_dev(w, bh_dit::WFMT_Q2_0, x, nullptr, y, n, k, b, true, false)) {
        return 0;
    }
#endif
    bh_dit::sync_read(w);
    bh_dit::sync_read(x);
    int nblk = k >> 6;
    size_t rbytes = static_cast<size_t>(nblk) * 18u;
    bh_dit::parallel_for_host(n, [&](int r0, int r1) {
        for (int r = r0; r < r1; ++r) {
            const uint8_t* wr = w + static_cast<size_t>(r) * rbytes;
            for (int t = 0; t < b; ++t) {
                const float* xt = x + static_cast<size_t>(t) * k;
                float acc = 0.0f;
                for (int bi = 0; bi < nblk; ++bi) {
                    const uint8_t* blk = wr + static_cast<size_t>(bi) * 18u;
                    float d = bh_dit::f16_to_f32(static_cast<uint16_t>(blk[0]) | (static_cast<uint16_t>(blk[1]) << 8));
                    float bs = 0.0f;
                    const float* xb = xt + static_cast<size_t>(bi) * 64u;
                    for (int j = 0; j < 64; ++j) {
                        int q = static_cast<int>((blk[2 + (j >> 2)] >> ((j & 3) * 2)) & 3u) - 1;
                        bs += static_cast<float>(q) * xb[j];
                    }
                    acc += d * bs;
                }
                y[static_cast<size_t>(t) * n + r] = acc;
            }
        }
    });
    bh_dit::mark_write(y);
    return 0;
}

RAD_TT_API int rad_flux_adaln_mod(void*, const float* x, const float* mod_vec, float* y, int dim, int seq_len, float eps, int mode) {
    if (seq_len <= 0 || dim <= 0) return 0;
#ifdef RAD_WITH_TT_METAL
    uint32_t m_u = (mode == 3 || mode == 4) ? 3u : static_cast<uint32_t>(mode);
    if (bh_dit::run_bh_norm_adaln_dev(x, mod_vec, nullptr, y, seq_len, dim, eps, m_u, 0.0f)) {
        return 0;
    }
#endif
    bh_dit::sync_read(x);
    bh_dit::sync_read(mod_vec);
    bh_dit::parallel_for_host(seq_len, [&](int r0, int r1) {
        for (int row = r0; row < r1; ++row) {
            const float* xr = x + static_cast<size_t>(row) * dim;
            float* yr = y + static_cast<size_t>(row) * dim;
            if (mode == 3 || mode == 4) {
                for (int i = 0; i < dim; ++i) yr[i] = xr[i] * (1.0f + mod_vec[dim + i]) + mod_vec[i];
                continue;
            }
            bool no_shift = (mode == 2);
            int shift_off = (mode == 0) ? 0 : dim;
            int scale_off = (mode == 0) ? dim : 0;
            double s = 0.0;
            for (int i = 0; i < dim; ++i) s += xr[i];
            float mean = static_cast<float>(s / static_cast<double>(dim));
            double var = 0.0;
            for (int i = 0; i < dim; ++i) { float d = xr[i] - mean; var += static_cast<double>(d) * d; }
            float inv = 1.0f / std::sqrt(static_cast<float>(var / static_cast<double>(dim)) + eps);
            for (int i = 0; i < dim; ++i) {
                float sh = no_shift ? 0.0f : mod_vec[shift_off + i];
                yr[i] = (xr[i] - mean) * inv * (1.0f + mod_vec[scale_off + i]) + sh;
            }
        }
    });
    bh_dit::mark_write(y);
    return 0;
}

RAD_TT_API int rad_flux_adaln_mod_q8(void* s, const float* x, const float* mod_vec, float* y, void* q8_out, int dim, int seq_len, float eps, int mode, int write_q8) {
    int rc = rad_flux_adaln_mod(s, x, mod_vec, y, dim, seq_len, eps, mode);
    if (rc != 0) return rc;
    if (write_q8 != 0 && q8_out != nullptr) {
        return rad_quantize_q8_1(s, y, q8_out, dim, seq_len);
    }
    return 0;
}

RAD_TT_API int rad_flux_gated_res_add(void*, float* x, const float* a, const float* b_in, const float* gate, int dim, int seq_len) {
    int use_tanh = (dim < 0) ? 1 : 0;
    int d = use_tanh ? -dim : dim;
    if (d <= 0 || seq_len <= 0) return 0;
#ifdef RAD_WITH_TT_METAL
    if (bh_dit::bh_active()) {
        std::lock_guard<std::recursive_mutex> lk(bh_dit::state().mtx);
        size_t xo = 0, ao = 0, bo = 0, go = 0;
        auto* xb = bh_dit::find_buf_locked(x, xo);
        auto* ab = bh_dit::find_buf_locked(a, ao);
        auto* bb = b_in ? bh_dit::find_buf_locked(b_in, bo) : nullptr;
        auto* gb = bh_dit::find_buf_locked(gate, go);
        if (xb && ab && gb && (!b_in || bb)) {
            bool single = (((xo >> 2) & 15u) != 0u) || ((static_cast<uint32_t>(d) & 15u) != 0u);
            if (bh_dit::launch_spatial_op_locked(bh_dit::get_dev(), 10u, ab, static_cast<uint32_t>(ao >> 2), bb, bb ? static_cast<uint32_t>(bo >> 2) : 0u, gb, static_cast<uint32_t>(go >> 2), nullptr, 0u, xb, static_cast<uint32_t>(xo >> 2), true, single, static_cast<uint32_t>(d), static_cast<uint32_t>(seq_len), bb ? 1u : 0u, static_cast<uint32_t>(use_tanh), 0u, 0u)) {
                return 0;
            }
        }
    }
#endif
    bh_dit::sync_read(x);
    bh_dit::sync_read(a);
    bh_dit::sync_read(b_in);
    bh_dit::sync_read(gate);
    bh_dit::parallel_for_host(seq_len, [&](int r0, int r1) {
        for (int r = r0; r < r1; ++r) {
            size_t off = static_cast<size_t>(r) * d;
            for (int i = 0; i < d; ++i) {
                float g = use_tanh ? std::tanh(gate[i]) : gate[i];
                float bv = b_in ? b_in[off + i] : 0.0f;
                x[off + i] += g * (a[off + i] + bv);
            }
        }
    });
    bh_dit::mark_write(x);
    return 0;
}

RAD_TT_API int rad_flux_qk_norm_rope(void*, float* q, float* k, const float* norm_q, const float* norm_k, const float* cos_tbl, const float* sin_tbl, int seq_len, int n_head, int dh, float eps) {
    if (seq_len <= 0 || n_head <= 0 || dh <= 0) return 0;
#ifdef RAD_WITH_TT_METAL
    if (bh_dit::run_bh_qk_norm_rope_dev(q, k, norm_q, norm_k, cos_tbl, sin_tbl, seq_len, n_head, dh, eps)) {
        return 0;
    }
#endif
    bh_dit::sync_read(q);
    bh_dit::sync_read(k);
    bh_dit::sync_read(norm_q);
    bh_dit::sync_read(norm_k);
    bh_dit::sync_read(cos_tbl);
    bh_dit::sync_read(sin_tbl);
    int half_d = dh >> 1;
    bh_dit::parallel_for_host(seq_len, [&](int t0, int t1) {
        std::vector<float> tmp(static_cast<size_t>(dh));
        for (int t = t0; t < t1; ++t) {
            for (int h = 0; h < n_head; ++h) {
                size_t off = (static_cast<size_t>(t) * n_head + h) * dh;
                if (norm_q == nullptr && eps <= -1.5f) {
                    bool q_only = (eps <= -2.5f);
                    size_t cs_base = (static_cast<size_t>(t) * n_head + h) * half_d;
                    for (int i = 0; i < half_d; ++i) {
                        float c = cos_tbl[cs_base + i], s = sin_tbl[cs_base + i];
                        float q0 = q[off + i], q1 = q[off + i + half_d];
                        q[off + i] = q0 * c - q1 * s;
                        q[off + i + half_d] = q1 * c + q0 * s;
                        if (!q_only && k) {
                            float k0 = k[off + i], k1 = k[off + i + half_d];
                            k[off + i] = k0 * c - k1 * s;
                            k[off + i + half_d] = k1 * c + k0 * s;
                        }
                    }
                    continue;
                }
                const float* ct = cos_tbl + static_cast<size_t>(t) * dh;
                const float* st = sin_tbl + static_cast<size_t>(t) * dh;
                if (norm_q == nullptr && eps == 0.0f) {
                    for (int i = 0; i < half_d; ++i) {
                        int i0 = 2 * i, i1 = i0 + 1;
                        float c = ct[i0], s = st[i0];
                        float q0 = q[off + i0], q1 = q[off + i1];
                        q[off + i0] = q0 * c - q1 * s;
                        q[off + i1] = q0 * s + q1 * c;
                        if (k) {
                            float k0 = k[off + i0], k1 = k[off + i1];
                            k[off + i0] = k0 * c - k1 * s;
                            k[off + i1] = k0 * s + k1 * c;
                        }
                    }
                    continue;
                }
                float aeps = std::fabs(eps);
                double sq = 0.0;
                for (int d = 0; d < dh; ++d) sq += static_cast<double>(q[off + d]) * q[off + d];
                float inv_q = 1.0f / std::sqrt(static_cast<float>(sq / dh) + aeps);
                for (int d = 0; d < dh; ++d) tmp[d] = q[off + d] * inv_q * (norm_q ? norm_q[d] : 1.0f);
                for (int i = 0; i < half_d; ++i) {
                    int i0 = 2 * i, i1 = i0 + 1;
                    q[off + i0] = tmp[i0] * ct[i0] - tmp[i1] * st[i0];
                    q[off + i1] = tmp[i0] * st[i0] + tmp[i1] * ct[i0];
                }
                if (k) {
                    double sk = 0.0;
                    for (int d = 0; d < dh; ++d) sk += static_cast<double>(k[off + d]) * k[off + d];
                    float inv_k = 1.0f / std::sqrt(static_cast<float>(sk / dh) + aeps);
                    for (int d = 0; d < dh; ++d) tmp[d] = k[off + d] * inv_k * (norm_k ? norm_k[d] : 1.0f);
                    for (int i = 0; i < half_d; ++i) {
                        int i0 = 2 * i, i1 = i0 + 1;
                        k[off + i0] = tmp[i0] * ct[i0] - tmp[i1] * st[i0];
                        k[off + i1] = tmp[i0] * st[i0] + tmp[i1] * ct[i0];
                    }
                }
            }
        }
    });
    bh_dit::mark_write(q);
    if (k && !(norm_q == nullptr && eps <= -2.5f)) bh_dit::mark_write(k);
    return 0;
}

RAD_TT_API int rad_flux_cross_attn(void*, const float* q, const float* k, const float* v, float* out, int q_len, int kv_len, int n_head, int dh, int is_causal) {
    if (q_len <= 0 || kv_len <= 0 || n_head <= 0 || dh <= 0) return 0;
#ifdef RAD_WITH_TT_METAL
    if (bh_dit::run_bh_flash_attn_dev(q, k, v, out, q_len, kv_len, n_head, n_head, dh, is_causal, 0u, 0, kv_len, 0)) {
        return 0;
    }
#endif
    bh_dit::sync_read(q);
    bh_dit::sync_read(k);
    bh_dit::sync_read(v);
    float scale = 1.0f / std::sqrt(static_cast<float>(dh));
    int stride = n_head * dh;
    bh_dit::parallel_for_host(n_head, [&](int h0, int h1) {
        std::vector<float> acc(static_cast<size_t>(dh));
        for (int h = h0; h < h1; ++h) {
            for (int t = 0; t < q_len; ++t) {
                const float* qt = q + static_cast<size_t>(t) * stride + static_cast<size_t>(h) * dh;
                std::fill(acc.begin(), acc.end(), 0.0f);
                float m = -1e30f, l = 0.0f;
                int s_end = is_causal ? std::min(t + 1, kv_len) : kv_len;
                for (int s = 0; s < s_end; ++s) {
                    const float* ks = k + static_cast<size_t>(s) * stride + static_cast<size_t>(h) * dh;
                    const float* vs = v + static_cast<size_t>(s) * stride + static_cast<size_t>(h) * dh;
                    float dot = 0.0f;
                    for (int d = 0; d < dh; ++d) dot += qt[d] * ks[d];
                    float sc = dot * scale;
                    float nm = std::max(m, sc);
                    float a = (m > -1e29f) ? std::exp(m - nm) : 0.0f;
                    float b = std::exp(sc - nm);
                    l = l * a + b;
                    m = nm;
                    for (int d = 0; d < dh; ++d) acc[d] = acc[d] * a + b * vs[d];
                }
                float inv = l > 0.0f ? (1.0f / l) : 0.0f;
                float* ot = out + static_cast<size_t>(t) * stride + static_cast<size_t>(h) * dh;
                for (int d = 0; d < dh; ++d) ot[d] = acc[d] * inv;
            }
        }
    });
    bh_dit::mark_write(out);
    return 0;
}

RAD_TT_API int rad_flux_bidir_attn(void* s, const float* q, const float* k, const float* v, float* out, int seq_len, int n_head, int dh) {
    return rad_flux_cross_attn(s, q, k, v, out, seq_len, seq_len, n_head, dh, 0);
}

RAD_TT_API int rad_flux_vec_op(void*, const float* a, const float* b, float* y, int n, int op) {
    if (n <= 0) return 0;
#ifdef RAD_WITH_TT_METAL
    if (bh_dit::bh_active()) {
        std::lock_guard<std::recursive_mutex> lk(bh_dit::state().mtx);
        size_t ao = 0, bo = 0, yo = 0;
        auto* ab = bh_dit::find_buf_locked(a, ao);
        auto* bb = b ? bh_dit::find_buf_locked(b, bo) : nullptr;
        auto* yb = bh_dit::find_buf_locked(y, yo);
        if (ab && yb && (op != 0 || bb)) {
            bool y_partial = (yb == ab) || (yo != 0u) || (static_cast<size_t>(n) * 4u < yb->size);
            bool single = (((yo >> 2) & 15u) != 0u);
            if (bh_dit::launch_spatial_op_locked(bh_dit::get_dev(), 14u, ab, static_cast<uint32_t>(ao >> 2), bb, bb ? static_cast<uint32_t>(bo >> 2) : 0u, nullptr, 0u, nullptr, 0u, yb, static_cast<uint32_t>(yo >> 2), y_partial, single, static_cast<uint32_t>(n), static_cast<uint32_t>(op), 0u, 0u, 0u, 0u)) {
                return 0;
            }
        }
    }
#endif
    bh_dit::sync_read(a);
    bh_dit::sync_read(b);
    for (int i = 0; i < n; ++i) {
        if (op == 0) y[i] = a[i] * (1.0f + b[i]);
        else if (op == 1) y[i] = bh_dit::gelu_h(a[i]);
        else y[i] = std::tanh(a[i]);
    }
    bh_dit::mark_write(y);
    return 0;
}

RAD_TT_API int rad_flux_swiglu_split(void* s, const float* x, float* out_f32, void* out_q8, int inner_dim, int seq_len, int write_q8) {
    if (inner_dim <= 0 || seq_len <= 0) return 0;
#ifdef RAD_WITH_TT_METAL
    if (out_f32 && bh_dit::run_bh_eltwise_dev(x, nullptr, out_f32, inner_dim, seq_len, 0u)) {
        if (write_q8 != 0 && out_q8 != nullptr) {
            return rad_quantize_q8_1(s, out_f32, out_q8, inner_dim, seq_len);
        }
        return 0;
    }
#endif
    bh_dit::sync_read(x);
    std::vector<float> tmp(out_f32 ? 0u : static_cast<size_t>(seq_len) * inner_dim);
    float* dst = out_f32 ? out_f32 : tmp.data();
    bh_dit::parallel_for_host(seq_len, [&](int r0, int r1) {
        for (int r = r0; r < r1; ++r) {
            const float* xr = x + static_cast<size_t>(r) * (inner_dim * 2);
            float* dr = dst + static_cast<size_t>(r) * inner_dim;
            for (int c = 0; c < inner_dim; ++c) dr[c] = bh_dit::silu_h(xr[c]) * xr[inner_dim + c];
        }
    });
    if (out_f32) bh_dit::mark_write(out_f32);
    if (write_q8 != 0 && out_q8 != nullptr) {
        int nblk = inner_dim >> 5;
        auto* qp = reinterpret_cast<bh_dit::Q8_1Blk*>(out_q8);
        bh_dit::parallel_for_host(seq_len, [&](int r0, int r1) {
            for (int r = r0; r < r1; ++r) {
                bh_dit::quantize_row_q8_1_h(dst + static_cast<size_t>(r) * inner_dim, qp + static_cast<size_t>(r) * nblk, inner_dim);
            }
        });
        bh_dit::mark_write(out_q8);
    }
    (void)s;
    return 0;
}

RAD_TT_API int rad_flux_silu(void*, const float* x, float* y, int n) {
    if (n <= 0) return 0;
#ifdef RAD_WITH_TT_METAL
    if (bh_dit::run_bh_eltwise_dev(x, nullptr, y, n, 1, 1u)) {
        return 0;
    }
#endif
    bh_dit::sync_read(x);
    for (int i = 0; i < n; ++i) y[i] = bh_dit::silu_h(x[i]);
    bh_dit::mark_write(y);
    return 0;
}

RAD_TT_API int rad_flux_euler_step(void*, float* latents, const float* vel, float dt, int n) {
    if (n <= 0) return 0;
#ifdef RAD_WITH_TT_METAL
    if (bh_dit::bh_active()) {
        std::lock_guard<std::recursive_mutex> lk(bh_dit::state().mtx);
        size_t lo = 0, vo = 0;
        auto* lb = bh_dit::find_buf_locked(latents, lo);
        auto* vb = bh_dit::find_buf_locked(vel, vo);
        if (lb && vb) {
            bool single = (((lo >> 2) & 15u) != 0u);
            if (bh_dit::launch_spatial_op_locked(bh_dit::get_dev(), 11u, vb, static_cast<uint32_t>(vo >> 2), nullptr, 0u, nullptr, 0u, nullptr, 0u, lb, static_cast<uint32_t>(lo >> 2), true, single, static_cast<uint32_t>(n), bh_dit::f32_bits(dt), 0u, 0u, 0u, 0u)) {
                return 0;
            }
        }
    }
#endif
    bh_dit::sync_read(latents);
    bh_dit::sync_read(vel);
    for (int i = 0; i < n; ++i) latents[i] += dt * vel[i];
    bh_dit::mark_write(latents);
    return 0;
}

RAD_TT_API int rad_vae_groupnorm_silu(void*, const float* x, const float* w, const float* b, float* y, int c, int h, int w_sp, int groups, float eps, int do_silu) {
    if (c <= 0 || h <= 0 || w_sp <= 0 || groups <= 0) return 0;
    int hw = h * w_sp;
#ifdef RAD_WITH_TT_METAL
    if (bh_dit::run_bh_vae_norm_dev(x, w, b, y, c, hw, groups, eps, do_silu, 0u)) {
        return 0;
    }
#endif
    bh_dit::sync_read(x);
    bh_dit::sync_read(w);
    bh_dit::sync_read(b);
    int cpg = c / groups;
    int tot = cpg * hw;
    bh_dit::parallel_for_host(groups, [&](int g0, int g1) {
        for (int g = g0; g < g1; ++g) {
            int c0 = g * cpg;
            double sum = 0.0, sq = 0.0;
            for (int lc = 0; lc < cpg; ++lc) {
                const float* xc = x + static_cast<size_t>(c0 + lc) * hw;
                for (int p = 0; p < hw; ++p) { sum += xc[p]; sq += static_cast<double>(xc[p]) * xc[p]; }
            }
            float mean = static_cast<float>(sum / tot);
            float var = std::max(0.0f, static_cast<float>(sq / tot) - mean * mean);
            float inv = 1.0f / std::sqrt(var + eps);
            for (int lc = 0; lc < cpg; ++lc) {
                int ch = c0 + lc;
                const float* xc = x + static_cast<size_t>(ch) * hw;
                float* yc = y + static_cast<size_t>(ch) * hw;
                float sc = inv * (w ? w[ch] : 1.0f);
                float bi = (b ? b[ch] : 0.0f) - mean * sc;
                for (int p = 0; p < hw; ++p) {
                    float v = xc[p] * sc + bi;
                    yc[p] = do_silu ? bh_dit::silu_h(v) : v;
                }
            }
        }
    });
    bh_dit::mark_write(y);
    return 0;
}

RAD_TT_API int rad_vae_rmsnorm_silu(void*, const float* x, const float* gamma, float* y, int c, int h, int w_sp, int do_silu) {
    if (c <= 0 || h <= 0 || w_sp <= 0) return 0;
    int hw = h * w_sp;
#ifdef RAD_WITH_TT_METAL
    if (bh_dit::run_bh_vae_norm_dev(x, gamma, nullptr, y, c, hw, 1, 0.0f, do_silu, 1u)) {
        return 0;
    }
#endif
    bh_dit::sync_read(x);
    bh_dit::sync_read(gamma);
    float sc = std::sqrt(static_cast<float>(c));
    bh_dit::parallel_for_host(hw, [&](int p0, int p1) {
        for (int p = p0; p < p1; ++p) {
            double sq = 0.0;
            for (int ch = 0; ch < c; ++ch) {
                float v = x[static_cast<size_t>(ch) * hw + p];
                sq += static_cast<double>(v) * v;
            }
            float inv = sc / std::max(std::sqrt(static_cast<float>(sq)), 1e-12f);
            for (int ch = 0; ch < c; ++ch) {
                float v = x[static_cast<size_t>(ch) * hw + p] * inv * gamma[ch];
                y[static_cast<size_t>(ch) * hw + p] = do_silu ? bh_dit::silu_h(v) : v;
            }
        }
    });
    bh_dit::mark_write(y);
    return 0;
}

RAD_TT_API int rad_vae_conv2d(void*, const float* x, const float* weight, const float* bias, float* y, int cin, int cout, int hin, int win, int hout, int wout, int kh, int kw, int stride, int pad) {
    if (cin <= 0 || cout <= 0 || hout <= 0 || wout <= 0) return 0;
#ifdef RAD_WITH_TT_METAL
    if (bh_dit::run_bh_conv2d_dev(x, weight, bias, y, cin, cout, hin, win, hout, wout, kh, kw, stride, pad)) {
        return 0;
    }
#endif
    bh_dit::sync_read(x);
    bh_dit::sync_read(weight);
    bh_dit::sync_read(bias);
    size_t in_hw = static_cast<size_t>(hin) * win;
    size_t out_hw = static_cast<size_t>(hout) * wout;
    bh_dit::parallel_for_host(cout, [&](int oc0, int oc1) {
        for (int oc = oc0; oc < oc1; ++oc) {
            float bv = bias ? bias[oc] : 0.0f;
            const float* w_oc = weight + static_cast<size_t>(oc) * cin * kh * kw;
            float* y_oc = y + static_cast<size_t>(oc) * out_hw;
            for (int oy = 0; oy < hout; ++oy) {
                for (int ox = 0; ox < wout; ++ox) {
                    float acc = bv;
                    for (int ic = 0; ic < cin; ++ic) {
                        const float* xc = x + static_cast<size_t>(ic) * in_hw;
                        const float* wc = w_oc + static_cast<size_t>(ic) * kh * kw;
                        for (int ky = 0; ky < kh; ++ky) {
                            int iy = oy * stride - pad + ky;
                            if (iy < 0 || iy >= hin) continue;
                            for (int kx = 0; kx < kw; ++kx) {
                                int ix = ox * stride - pad + kx;
                                if (ix >= 0 && ix < win) acc += xc[static_cast<size_t>(iy) * win + ix] * wc[ky * kw + kx];
                            }
                        }
                    }
                    y_oc[static_cast<size_t>(oy) * wout + ox] = acc;
                }
            }
        }
    });
    bh_dit::mark_write(y);
    return 0;
}

RAD_TT_API int rad_vae_mid_attn(void*, const float* q, const float* k, const float* v, float* out, int c, int hw) {
    if (c <= 0 || hw <= 0) return 0;
#ifdef RAD_WITH_TT_METAL
    if (bh_dit::run_bh_flash_attn_dev(q, k, v, out, hw, hw, 1, 1, c, 0, 1u, 0, hw, 0)) {
        return 0;
    }
#endif
    bh_dit::sync_read(q);
    bh_dit::sync_read(k);
    bh_dit::sync_read(v);
    float scale = 1.0f / std::sqrt(static_cast<float>(c));
    bh_dit::parallel_for_host(hw, [&](int p0, int p1) {
        std::vector<float> scores(static_cast<size_t>(hw));
        for (int qi = p0; qi < p1; ++qi) {
            float mx = -1e30f;
            for (int ki = 0; ki < hw; ++ki) {
                float dot = 0.0f;
                for (int ch = 0; ch < c; ++ch) dot += q[static_cast<size_t>(ch) * hw + qi] * k[static_cast<size_t>(ch) * hw + ki];
                scores[ki] = dot * scale;
                if (scores[ki] > mx) mx = scores[ki];
            }
            float sum = 0.0f;
            for (int ki = 0; ki < hw; ++ki) { scores[ki] = std::exp(scores[ki] - mx); sum += scores[ki]; }
            float inv = sum > 0.0f ? (1.0f / sum) : 0.0f;
            for (int ch = 0; ch < c; ++ch) {
                float acc = 0.0f;
                const float* vc = v + static_cast<size_t>(ch) * hw;
                for (int ki = 0; ki < hw; ++ki) acc += scores[ki] * inv * vc[ki];
                out[static_cast<size_t>(ch) * hw + qi] = acc;
            }
        }
    });
    bh_dit::mark_write(out);
    return 0;
}

RAD_TT_API int rad_vae_upsample2x(void*, const float* x, float* y, int c, int h, int w) {
    if (c <= 0 || h <= 0 || w <= 0) return 0;
#ifdef RAD_WITH_TT_METAL
    if (bh_dit::bh_active()) {
        std::lock_guard<std::recursive_mutex> lk(bh_dit::state().mtx);
        size_t xo = 0, yo = 0;
        auto* xb = bh_dit::find_buf_locked(x, xo);
        auto* yb = bh_dit::find_buf_locked(y, yo);
        if (xb && yb) {
            bool single = (((yo >> 2) & 15u) != 0u) || ((static_cast<uint32_t>(w * 2) & 15u) != 0u);
            if (bh_dit::launch_spatial_op_locked(bh_dit::get_dev(), 0u, xb, static_cast<uint32_t>(xo >> 2), nullptr, 0u, nullptr, 0u, nullptr, 0u, yb, static_cast<uint32_t>(yo >> 2), false, single, static_cast<uint32_t>(c), static_cast<uint32_t>(h), static_cast<uint32_t>(w), 0u, 0u, 0u)) {
                return 0;
            }
        }
    }
#endif
    bh_dit::sync_read(x);
    int oh = h * 2, ow = w * 2;
    for (int ch = 0; ch < c; ++ch) {
        for (int oy = 0; oy < oh; ++oy) {
            for (int ox = 0; ox < ow; ++ox) {
                y[(static_cast<size_t>(ch) * oh + oy) * ow + ox] = x[(static_cast<size_t>(ch) * h + (oy >> 1)) * w + (ox >> 1)];
            }
        }
    }
    bh_dit::mark_write(y);
    return 0;
}

RAD_TT_API int rad_vae_dup_up2x_add(void*, const float* x, float* y, int c_in, int c_out, int h, int w_sp, int factor_t) {
    if (c_in <= 0 || c_out <= 0 || h <= 0 || w_sp <= 0) return 0;
#ifdef RAD_WITH_TT_METAL
    if (bh_dit::bh_active()) {
        std::lock_guard<std::recursive_mutex> lk(bh_dit::state().mtx);
        size_t xo = 0, yo = 0;
        auto* xb = bh_dit::find_buf_locked(x, xo);
        auto* yb = bh_dit::find_buf_locked(y, yo);
        if (xb && yb) {
            bool single = (((yo >> 2) & 15u) != 0u) || ((static_cast<uint32_t>(w_sp * 2) & 15u) != 0u);
            if (bh_dit::launch_spatial_op_locked(bh_dit::get_dev(), 1u, xb, static_cast<uint32_t>(xo >> 2), nullptr, 0u, nullptr, 0u, nullptr, 0u, yb, static_cast<uint32_t>(yo >> 2), true, single, static_cast<uint32_t>(c_in), static_cast<uint32_t>(c_out), static_cast<uint32_t>(h), static_cast<uint32_t>(w_sp), static_cast<uint32_t>(factor_t), 0u)) {
                return 0;
            }
        }
    }
#endif
    bh_dit::sync_read(x);
    bh_dit::sync_read(y);
    int oh = h * 2, ow = w_sp * 2;
    int ft = factor_t < 0 ? -factor_t : factor_t;
    int dt = factor_t < 0 ? 0 : (ft - 1);
    int repeats = (c_out * ft * 4) / c_in;
    for (int oc = 0; oc < c_out; ++oc) {
        for (int oy = 0; oy < oh; ++oy) {
            for (int ox = 0; ox < ow; ++ox) {
                int k = ((oc * ft + dt) * 2 + (oy & 1)) * 2 + (ox & 1);
                int ic = k / repeats;
                y[(static_cast<size_t>(oc) * oh + oy) * ow + ox] += x[(static_cast<size_t>(ic) * h + (oy >> 1)) * w_sp + (ox >> 1)];
            }
        }
    }
    bh_dit::mark_write(y);
    return 0;
}

RAD_TT_API int rad_vae_bn_unpatchify(void*, const float* latents_seq, const float* bn_mean, const float* bn_var, float* out, int c_lat, int lh, int lw, float eps) {
    if (c_lat <= 0 || lh <= 0 || lw <= 0) return 0;
#ifdef RAD_WITH_TT_METAL
    if (bh_dit::bh_active()) {
        std::lock_guard<std::recursive_mutex> lk(bh_dit::state().mtx);
        size_t lo = 0, mo = 0, vo = 0, oo = 0;
        auto* lb = bh_dit::find_buf_locked(latents_seq, lo);
        auto* mb = bh_dit::find_buf_locked(bn_mean, mo);
        auto* vb = bh_dit::find_buf_locked(bn_var, vo);
        auto* ob = bh_dit::find_buf_locked(out, oo);
        if (lb && mb && vb && ob) {
            bool single = (((oo >> 2) & 15u) != 0u) || ((static_cast<uint32_t>(lw * 2) & 15u) != 0u);
            if (bh_dit::launch_spatial_op_locked(bh_dit::get_dev(), 2u, lb, static_cast<uint32_t>(lo >> 2), mb, static_cast<uint32_t>(mo >> 2), vb, static_cast<uint32_t>(vo >> 2), nullptr, 0u, ob, static_cast<uint32_t>(oo >> 2), false, single, static_cast<uint32_t>(c_lat), static_cast<uint32_t>(lh), static_cast<uint32_t>(lw), bh_dit::f32_bits(eps), 0u, 0u)) {
                return 0;
            }
        }
    }
#endif
    bh_dit::sync_read(latents_seq);
    bh_dit::sync_read(bn_mean);
    bh_dit::sync_read(bn_var);
    int oh = lh * 2, ow = lw * 2;
    for (int c = 0; c < c_lat; ++c) {
        for (int y = 0; y < oh; ++y) {
            for (int x = 0; x < ow; ++x) {
                int ch_pack = c * 4 + (y & 1) * 2 + (x & 1);
                int tok = (y >> 1) * lw + (x >> 1);
                float v = latents_seq[static_cast<size_t>(tok) * (c_lat * 4) + ch_pack];
                out[(static_cast<size_t>(c) * oh + y) * ow + x] = v * std::sqrt(bn_var[ch_pack] + eps) + bn_mean[ch_pack];
            }
        }
    }
    bh_dit::mark_write(out);
    return 0;
}

RAD_TT_API int rad_vae_patchify_bn(void*, const float* latents, const float* bn_mean, const float* bn_var, float* out_seq, int c_lat, int lh, int lw, float eps) {
    if (c_lat <= 0 || lh <= 0 || lw <= 0) return 0;
#ifdef RAD_WITH_TT_METAL
    if (bh_dit::bh_active()) {
        std::lock_guard<std::recursive_mutex> lk(bh_dit::state().mtx);
        size_t lo = 0, mo = 0, vo = 0, oo = 0;
        auto* lb = bh_dit::find_buf_locked(latents, lo);
        auto* mb = bh_dit::find_buf_locked(bn_mean, mo);
        auto* vb = bh_dit::find_buf_locked(bn_var, vo);
        auto* ob = bh_dit::find_buf_locked(out_seq, oo);
        if (lb && mb && vb && ob) {
            bool single = (((oo >> 2) & 15u) != 0u) || ((static_cast<uint32_t>(c_lat * 4) & 15u) != 0u);
            if (bh_dit::launch_spatial_op_locked(bh_dit::get_dev(), 3u, lb, static_cast<uint32_t>(lo >> 2), mb, static_cast<uint32_t>(mo >> 2), vb, static_cast<uint32_t>(vo >> 2), nullptr, 0u, ob, static_cast<uint32_t>(oo >> 2), false, single, static_cast<uint32_t>(c_lat), static_cast<uint32_t>(lh), static_cast<uint32_t>(lw), bh_dit::f32_bits(eps), 0u, 0u)) {
                return 0;
            }
        }
    }
#endif
    bh_dit::sync_read(latents);
    bh_dit::sync_read(bn_mean);
    bh_dit::sync_read(bn_var);
    int oh = lh * 2, ow = lw * 2;
    for (int c = 0; c < c_lat; ++c) {
        for (int y = 0; y < oh; ++y) {
            for (int x = 0; x < ow; ++x) {
                int ch_pack = c * 4 + (y & 1) * 2 + (x & 1);
                int tok = (y >> 1) * lw + (x >> 1);
                float v = latents[(static_cast<size_t>(c) * oh + y) * ow + x];
                out_seq[static_cast<size_t>(tok) * (c_lat * 4) + ch_pack] = (v - bn_mean[ch_pack]) / std::sqrt(bn_var[ch_pack] + eps);
            }
        }
    }
    bh_dit::mark_write(out_seq);
    return 0;
}

RAD_TT_API int rad_ace_snake_beta_2d(void*, const float* x, const float* alpha, const float* inv_beta, float* y, int c, int hw) {
    if (c <= 0 || hw <= 0) return 0;
#ifdef RAD_WITH_TT_METAL
    if (bh_dit::bh_active()) {
        std::lock_guard<std::recursive_mutex> lk(bh_dit::state().mtx);
        size_t xo = 0, ao = 0, bo = 0, yo = 0;
        auto* xb = bh_dit::find_buf_locked(x, xo);
        auto* ab = bh_dit::find_buf_locked(alpha, ao);
        auto* bb = bh_dit::find_buf_locked(inv_beta, bo);
        auto* yb = bh_dit::find_buf_locked(y, yo);
        if (xb && ab && bb && yb) {
            bool single = (((yo >> 2) & 15u) != 0u) || ((static_cast<uint32_t>(hw) & 15u) != 0u);
            if (bh_dit::launch_spatial_op_locked(bh_dit::get_dev(), 4u, xb, static_cast<uint32_t>(xo >> 2), ab, static_cast<uint32_t>(ao >> 2), bb, static_cast<uint32_t>(bo >> 2), nullptr, 0u, yb, static_cast<uint32_t>(yo >> 2), false, single, static_cast<uint32_t>(c), static_cast<uint32_t>(hw), 0u, 0u, 0u, 0u)) {
                return 0;
            }
        }
    }
#endif
    bh_dit::sync_read(x);
    bh_dit::sync_read(alpha);
    bh_dit::sync_read(inv_beta);
    for (int r = 0; r < c; ++r) {
        for (int fi = 0; fi < hw; ++fi) {
            float v = x[static_cast<size_t>(r) * hw + fi];
            float s = std::sin(v * alpha[fi]);
            y[static_cast<size_t>(r) * hw + fi] = v + s * s * inv_beta[fi];
        }
    }
    bh_dit::mark_write(y);
    return 0;
}

RAD_TT_API int rad_ace_phase_upsample_add(void*, const float* h_up, const float* sc, const float* bias, float* out, int cout, int t, int f, int t_up, int f_up, int st, int sf) {
    if (cout <= 0 || t <= 0 || f <= 0) return 0;
#ifdef RAD_WITH_TT_METAL
    if (bh_dit::bh_active()) {
        std::lock_guard<std::recursive_mutex> lk(bh_dit::state().mtx);
        size_t ho = 0, so = 0, bo = 0, oo = 0;
        auto* hb = bh_dit::find_buf_locked(h_up, ho);
        auto* sb = bh_dit::find_buf_locked(sc, so);
        auto* bb = bh_dit::find_buf_locked(bias, bo);
        auto* ob = bh_dit::find_buf_locked(out, oo);
        if (hb && sb && bb && ob) {
            uint32_t f_out = static_cast<uint32_t>(f * sf);
            bool single = (((oo >> 2) & 15u) != 0u) || ((f_out & 15u) != 0u);
            uint32_t st_sf = (static_cast<uint32_t>(st) & 0xFFFFu) | (static_cast<uint32_t>(sf) << 16);
            if (bh_dit::launch_spatial_op_locked(bh_dit::get_dev(), 5u, hb, static_cast<uint32_t>(ho >> 2), sb, static_cast<uint32_t>(so >> 2), bb, static_cast<uint32_t>(bo >> 2), nullptr, 0u, ob, static_cast<uint32_t>(oo >> 2), false, single, static_cast<uint32_t>(cout), static_cast<uint32_t>(t), static_cast<uint32_t>(f), static_cast<uint32_t>(t_up), static_cast<uint32_t>(f_up), st_sf)) {
                return 0;
            }
        }
    }
#endif
    bh_dit::sync_read(h_up);
    bh_dit::sync_read(sc);
    bh_dit::sync_read(bias);
    int t_out = t * st, f_out = f * sf;
    int off_t = (st > 1) ? (st >> 1) : 0, off_f = (sf > 1) ? (sf >> 1) : 0;
    size_t hw_up = static_cast<size_t>(t_up) * f_up, hw_sc = static_cast<size_t>(t) * f;
    for (int co = 0; co < cout; ++co) {
        for (int yo = 0; yo < t_out; ++yo) {
            int yt = yo + off_t;
            int ti = yt / st, slot_t = yt - ti * st;
            for (int xo = 0; xo < f_out; ++xo) {
                int xf = xo + off_f;
                int fi = xf / sf, slot_f = xf - fi * sf;
                int ch_src = (co * st + slot_t) * sf + slot_f;
                float v_up = h_up[static_cast<size_t>(ch_src) * hw_up + static_cast<size_t>(ti) * f_up + fi];
                float v_sc = sc[static_cast<size_t>(co) * hw_sc + static_cast<size_t>(yo / st) * f + (xo / sf)];
                out[(static_cast<size_t>(co) * t_out + yo) * f_out + xo] = v_up + v_sc + bias[co];
            }
        }
    }
    bh_dit::mark_write(out);
    return 0;
}

RAD_TT_API int rad_ace_kv_repeat(void*, const float* src, float* dst, int seq, int n_heads, int n_kv_heads, int head_dim) {
    if (seq <= 0 || n_heads <= 0 || n_kv_heads <= 0 || head_dim <= 0) return 0;
#ifdef RAD_WITH_TT_METAL
    if (bh_dit::bh_active()) {
        std::lock_guard<std::recursive_mutex> lk(bh_dit::state().mtx);
        size_t so = 0, doff = 0;
        auto* sb = bh_dit::find_buf_locked(src, so);
        auto* db = bh_dit::find_buf_locked(dst, doff);
        if (sb && db) {
            bool single = (((doff >> 2) & 15u) != 0u) || ((static_cast<uint32_t>(head_dim) & 15u) != 0u);
            if (bh_dit::launch_spatial_op_locked(bh_dit::get_dev(), 6u, sb, static_cast<uint32_t>(so >> 2), nullptr, 0u, nullptr, 0u, nullptr, 0u, db, static_cast<uint32_t>(doff >> 2), false, single, static_cast<uint32_t>(seq), static_cast<uint32_t>(n_heads), static_cast<uint32_t>(n_kv_heads), static_cast<uint32_t>(head_dim), 0u, 0u)) {
                return 0;
            }
        }
    }
#endif
    bh_dit::sync_read(src);
    int rep = n_heads / n_kv_heads;
    for (int t = 0; t < seq; ++t) {
        for (int h = 0; h < n_heads; ++h) {
            int kh = h / rep;
            std::memcpy(dst + (static_cast<size_t>(t) * n_heads + h) * head_dim, src + (static_cast<size_t>(t) * n_kv_heads + kh) * head_dim, static_cast<size_t>(head_dim) * 4u);
        }
    }
    bh_dit::mark_write(dst);
    return 0;
}

RAD_TT_API int rad_ace_reverse_rows(void*, const float* src, float* dst, int seq, int dim) {
    if (seq <= 0 || dim <= 0) return 0;
#ifdef RAD_WITH_TT_METAL
    if (bh_dit::bh_active()) {
        std::lock_guard<std::recursive_mutex> lk(bh_dit::state().mtx);
        size_t so = 0, doff = 0;
        auto* sb = bh_dit::find_buf_locked(src, so);
        auto* db = bh_dit::find_buf_locked(dst, doff);
        if (sb && db && sb != db) {
            bool single = (((doff >> 2) & 15u) != 0u) || ((static_cast<uint32_t>(dim) & 15u) != 0u);
            if (bh_dit::launch_spatial_op_locked(bh_dit::get_dev(), 7u, sb, static_cast<uint32_t>(so >> 2), nullptr, 0u, nullptr, 0u, nullptr, 0u, db, static_cast<uint32_t>(doff >> 2), false, single, static_cast<uint32_t>(seq), static_cast<uint32_t>(dim), 0u, 0u, 0u, 0u)) {
                return 0;
            }
        }
    }
#endif
    bh_dit::sync_read(src);
    for (int r = 0; r < seq; ++r) {
        std::memcpy(dst + static_cast<size_t>(r) * dim, src + static_cast<size_t>(seq - 1 - r) * dim, static_cast<size_t>(dim) * 4u);
    }
    bh_dit::mark_write(dst);
    return 0;
}

RAD_TT_API int rad_ace_orthoinj(void*, float* x, float* write, const float* init_state, const float* scale, const float* decay, const int* d_pos, int rows, int h, int max_init_rows, float ortho_eps, int use_ortho, int use_init_state) {
    if (rows <= 0 || h <= 0) return 0;
    bh_dit::sync_read(x);
    bh_dit::sync_read(write);
    bh_dit::sync_read(init_state);
    bh_dit::sync_read(scale);
    bh_dit::sync_read(decay);
    bh_dit::sync_read(d_pos);
    bh_dit::parallel_for_host(rows, [&](int r0, int r1) {
        for (int r = r0; r < r1; ++r) {
            int p = 0;
            if (use_init_state != 0) {
                p = d_pos[r];
                if (p < 0) p = 0;
                if (p >= max_init_rows) p = max_init_rows - 1;
            }
            size_t row_off = static_cast<size_t>(r) * h;
            size_t st_off = static_cast<size_t>(p) * h;
            double va = 0.0, aa = 0.0;
            for (int i = 0; i < h; ++i) {
                float w = write[row_off + i];
                if (use_init_state != 0) { w *= scale[i]; write[row_off + i] = w; }
                float st = (use_init_state != 0) ? init_state[st_off + i] : x[row_off + i];
                float ret = st * decay[i];
                va += static_cast<double>(ret) * w;
                aa += static_cast<double>(w) * w;
            }
            float coeff = (use_ortho != 0) ? static_cast<float>(va / (aa + ortho_eps)) : 0.0f;
            for (int i = 0; i < h; ++i) {
                float w = write[row_off + i];
                float st = (use_init_state != 0) ? init_state[st_off + i] : x[row_off + i];
                x[row_off + i] = st * decay[i] - coeff * w + w;
            }
        }
    });
    bh_dit::mark_write(x);
    if (use_init_state != 0) bh_dit::mark_write(write);
    return 0;
}

RAD_TT_API int rad_ace_refiner_sdpa_add(void*, float* dst_proj, const float* q_buf, const float* rf_key, const float* rf_val, int audio_start, int audio_len, int seq, int q_stride, int n_heads, int head_dim, int n_keys, float scale, int reverse) {
    if (audio_len <= 0 || n_heads <= 0 || n_keys <= 0) return 0;
    bh_dit::sync_read(dst_proj);
    bh_dit::sync_read(q_buf);
    bh_dit::sync_read(rf_key);
    bh_dit::sync_read(rf_val);
    float inv_sqrt = 1.0f / std::sqrt(static_cast<float>(head_dim));
    int h_dim = n_heads * head_dim;
    int nk = std::min(n_keys, 64);
    bh_dit::parallel_for_host(audio_len, [&](int a0, int a1) {
        std::vector<float> probs(static_cast<size_t>(nk));
        for (int ai = a0; ai < a1; ++ai) {
            int pos = audio_start + ai;
            int src_t = (reverse != 0) ? (seq - 1 - pos) : pos;
            for (int hi = 0; hi < n_heads; ++hi) {
                int q_off = hi * head_dim;
                const float* qp = q_buf + static_cast<size_t>(src_t) * q_stride + q_off;
                float mx = -1e30f;
                for (int ki = 0; ki < nk; ++ki) {
                    const float* kp = rf_key + static_cast<size_t>(ki) * h_dim + q_off;
                    float dot = 0.0f;
                    for (int d = 0; d < head_dim; ++d) dot += qp[d] * kp[d];
                    probs[ki] = dot * inv_sqrt;
                    if (probs[ki] > mx) mx = probs[ki];
                }
                float denom = 0.0f;
                for (int ki = 0; ki < nk; ++ki) { probs[ki] = std::exp(probs[ki] - mx); denom += probs[ki]; }
                float inv_d = 1.0f / std::max(denom, 1e-12f);
                float* dp = dst_proj + static_cast<size_t>(pos) * h_dim + q_off;
                for (int d = 0; d < head_dim; ++d) {
                    float acc = 0.0f;
                    for (int ki = 0; ki < nk; ++ki) acc += probs[ki] * inv_d * rf_val[static_cast<size_t>(ki) * h_dim + q_off + d];
                    dp[d] += scale * acc;
                }
            }
        }
    });
    bh_dit::mark_write(dst_proj);
    return 0;
}

RAD_TT_API int rad_ace_conv2d_small_cout(void* s, const float* x, const float* weight, const float* bias, float* y, int cin, int cout, int hin, int win, int kh, int kw, int pad) {
    return rad_vae_conv2d(s, x, weight, bias, y, cin, cout, hin, win, hin, win, kh, kw, 1, pad);
}

RAD_TT_API int rad_ace_conv2d(void* s, const float* x, const float* weight, const float* bias, float* y, int cin, int cout, int hin, int win, int hout, int wout, int kh, int kw, int stride, int pad) {
    return rad_vae_conv2d(s, x, weight, bias, y, cin, cout, hin, win, hout, wout, kh, kw, stride, pad);
}

RAD_TT_API int rad_ace_bn_add_transpose(void*, const float* h2, const float* sc, float* out, int t_frames, int c_2d, int f_dim) {
    if (t_frames <= 0 || c_2d <= 0 || f_dim <= 0) return 0;
#ifdef RAD_WITH_TT_METAL
    if (bh_dit::bh_active()) {
        std::lock_guard<std::recursive_mutex> lk(bh_dit::state().mtx);
        size_t ho = 0, so = 0, oo = 0;
        auto* hb = bh_dit::find_buf_locked(h2, ho);
        auto* sb = bh_dit::find_buf_locked(sc, so);
        auto* ob = bh_dit::find_buf_locked(out, oo);
        if (hb && sb && ob) {
            bool single = (((oo >> 2) & 15u) != 0u) || ((static_cast<uint32_t>(f_dim) & 15u) != 0u);
            if (bh_dit::launch_spatial_op_locked(bh_dit::get_dev(), 8u, hb, static_cast<uint32_t>(ho >> 2), sb, static_cast<uint32_t>(so >> 2), nullptr, 0u, nullptr, 0u, ob, static_cast<uint32_t>(oo >> 2), false, single, static_cast<uint32_t>(t_frames), static_cast<uint32_t>(c_2d), static_cast<uint32_t>(f_dim), 0u, 0u, 0u)) {
                return 0;
            }
        }
    }
#endif
    bh_dit::sync_read(h2);
    bh_dit::sync_read(sc);
    for (int ch = 0; ch < c_2d; ++ch) {
        for (int ti = 0; ti < t_frames; ++ti) {
            size_t src = (static_cast<size_t>(ti) * c_2d + ch) * f_dim;
            size_t dst = (static_cast<size_t>(ch) * t_frames + ti) * f_dim;
            for (int fi = 0; fi < f_dim; ++fi) out[dst + fi] = h2[src + fi] + sc[src + fi];
        }
    }
    bh_dit::mark_write(out);
    return 0;
}

RAD_TT_API int rad_vec_add(void*, const float* a, const float* b, float* y, int n) {
    if (n <= 0) return 0;
#ifdef RAD_WITH_TT_METAL
    if (bh_dit::bh_active()) {
        std::lock_guard<std::recursive_mutex> lk(bh_dit::state().mtx);
        size_t ao = 0, bo = 0, yo = 0;
        auto* ab = bh_dit::find_buf_locked(a, ao);
        auto* bb = bh_dit::find_buf_locked(b, bo);
        auto* yb = bh_dit::find_buf_locked(y, yo);
        if (ab && bb && yb) {
            bool y_partial = (yb == ab) || (yb == bb) || (yo != 0u) || (static_cast<size_t>(n) * 4u < yb->size);
            bool single = (((yo >> 2) & 15u) != 0u);
            if (bh_dit::launch_spatial_op_locked(bh_dit::get_dev(), 12u, ab, static_cast<uint32_t>(ao >> 2), bb, static_cast<uint32_t>(bo >> 2), nullptr, 0u, nullptr, 0u, yb, static_cast<uint32_t>(yo >> 2), y_partial, single, static_cast<uint32_t>(n), 0u, 0u, 0u, 0u, 0u)) {
                return 0;
            }
        }
    }
#endif
    bh_dit::sync_read(a);
    bh_dit::sync_read(b);
    if (n >= 16384) {
        bh_dit::parallel_for_host(n, [&](int i0, int i1) {
            for (int i = i0; i < i1; ++i) y[i] = a[i] + b[i];
        });
    } else {
        for (int i = 0; i < n; ++i) y[i] = a[i] + b[i];
    }
    bh_dit::mark_write(y);
    return 0;
}

RAD_TT_API int rad_copy_f32(void*, const float* src, float* dst, int n) {
    if (n <= 0) return 0;
    return hipMemcpy(dst, src, static_cast<size_t>(n) * 4u, 3);
}

RAD_TT_API int rad_zero_f32(void* s, float* ptr, int n) {
    if (n <= 0) return 0;
    return hipMemsetD32Async(ptr, 0, static_cast<size_t>(n), s);
}

RAD_TT_API int rad_llm_rmsnorm(void*, const float* x, const float* w, float* y, int n, int b, float eps, float weight_offset) {
    if (n <= 0 || b <= 0) return 0;
#ifdef RAD_WITH_TT_METAL
    if (bh_dit::run_bh_norm_adaln_dev(x, w, nullptr, y, b, n, eps, 4u, weight_offset)) {
        return 0;
    }
#endif
    bh_dit::sync_read(x);
    bh_dit::sync_read(w);
    bh_dit::parallel_for_host(b, [&](int t0, int t1) {
        for (int t = t0; t < t1; ++t) {
            bh_dit::rmsnorm_row_h(x + static_cast<size_t>(t) * n, w, y + static_cast<size_t>(t) * n, n, eps, weight_offset);
        }
    });
    bh_dit::mark_write(y);
    return 0;
}

RAD_TT_API int rad_rmsnorm(void* s, const float* x, const float* w, float* y, int n, float eps) {
    return rad_llm_rmsnorm(s, x, w, y, n, 1, eps, 0.0f);
}

RAD_TT_API int rad_rmsnorm_batch(void* s, const float* x, const float* w, float* y, int n, int b, float eps) {
    return rad_llm_rmsnorm(s, x, w, y, n, b, eps, 0.0f);
}

RAD_TT_API int rad_layernorm_f32(void*, const float* x, const float* w, const float* b, float* y, int n, int rows, float eps) {
    if (n <= 0 || rows <= 0) return 0;
#ifdef RAD_WITH_TT_METAL
    if (bh_dit::run_bh_norm_adaln_dev(x, w, b, y, rows, n, eps, 5u, 0.0f)) {
        return 0;
    }
#endif
    bh_dit::sync_read(x);
    bh_dit::sync_read(w);
    bh_dit::sync_read(b);
    bh_dit::parallel_for_host(rows, [&](int r0, int r1) {
        for (int r = r0; r < r1; ++r) {
            const float* xr = x + static_cast<size_t>(r) * n;
            float* yr = y + static_cast<size_t>(r) * n;
            double s = 0.0;
            for (int i = 0; i < n; ++i) s += xr[i];
            float m = static_cast<float>(s / n);
            double v = 0.0;
            for (int i = 0; i < n; ++i) { float d = xr[i] - m; v += static_cast<double>(d) * d; }
            float inv = 1.0f / std::sqrt(static_cast<float>(v / n) + eps);
            for (int i = 0; i < n; ++i) {
                float val = (xr[i] - m) * inv;
                if (w) val *= w[i];
                if (b) val += b[i];
                yr[i] = val;
            }
        }
    });
    bh_dit::mark_write(y);
    return 0;
}

RAD_TT_API int rad_gelu_f32(void*, float* x, size_t n) {
    if (n == 0u) return 0;
#ifdef RAD_WITH_TT_METAL
    if (n <= 0x7FFFFFFFu && bh_dit::run_bh_eltwise_dev(x, nullptr, x, static_cast<int>(n), 1, 4u)) {
        return 0;
    }
#endif
    bh_dit::sync_read(x);
    if (n >= 16384u && n <= 0x7FFFFFFFu) {
        bh_dit::parallel_for_host(static_cast<int>(n), [&](int i0, int i1) {
            for (int i = i0; i < i1; ++i) x[i] = bh_dit::gelu_h(x[i]);
        });
    } else {
        for (size_t i = 0; i < n; ++i) x[i] = bh_dit::gelu_h(x[i]);
    }
    bh_dit::mark_write(x);
    return 0;
}

RAD_TT_API int rad_llm_silu(void* s, float* x, int n) {
    return rad_flux_silu(s, x, x, n);
}

RAD_TT_API int rad_llm_add_bias(void*, float* y, const float* bias, int n, int b) {
    if (n <= 0 || b <= 0) return 0;
#ifdef RAD_WITH_TT_METAL
    if (bh_dit::bh_active()) {
        std::lock_guard<std::recursive_mutex> lk(bh_dit::state().mtx);
        size_t yo = 0, bo = 0;
        auto* yb = bh_dit::find_buf_locked(y, yo);
        auto* bb = bh_dit::find_buf_locked(bias, bo);
        if (yb && bb) {
            bool single = (((yo >> 2) & 15u) != 0u) || ((static_cast<uint32_t>(n) & 15u) != 0u);
            if (bh_dit::launch_spatial_op_locked(bh_dit::get_dev(), 13u, bb, static_cast<uint32_t>(bo >> 2), nullptr, 0u, nullptr, 0u, nullptr, 0u, yb, static_cast<uint32_t>(yo >> 2), true, single, static_cast<uint32_t>(n), static_cast<uint32_t>(b), 0u, 0u, 0u, 0u)) {
                return 0;
            }
        }
    }
#endif
    bh_dit::sync_read(y);
    bh_dit::sync_read(bias);
    if (b >= 32) {
        bh_dit::parallel_for_host(b, [&](int t0, int t1) {
            for (int t = t0; t < t1; ++t) {
                float* yt = y + static_cast<size_t>(t) * n;
                for (int i = 0; i < n; ++i) yt[i] += bias[i];
            }
        });
    } else {
        for (int t = 0; t < b; ++t) {
            float* yt = y + static_cast<size_t>(t) * n;
            for (int i = 0; i < n; ++i) yt[i] += bias[i];
        }
    }
    bh_dit::mark_write(y);
    return 0;
}

RAD_TT_API int rad_llm_res_add_batch(void* s, float* x, const float* delta, int n, int b) {
    return rad_vec_add(s, x, delta, x, n * b);
}

RAD_TT_API int rad_llm_scale_add(void* s, float* dst, const float* src, float scale, int n, int b) {
    return rad_flux_euler_step(s, dst, src, scale, n * b);
}

RAD_TT_API int rad_llm_post_res_rmsnorm_q8(void* s, float* cur, const float* delta, const float* post_w, const float* norm_w, float* norm_out, void* q8_out, int n, int b, float eps, float offset, int write_q8) {
    int want_q8 = (write_q8 & 1) != 0 ? 1 : 0;
    float peps = ((write_q8 & 2) != 0) ? 1e-8f : eps;
#ifdef RAD_WITH_TT_METAL
    if (bh_dit::bh_active() && norm_out != nullptr && (n & 15) == 0) {
        bool ok = true;
        if (delta != nullptr) {
            if (post_w != nullptr) {
                ok = bh_dit::run_bh_norm_adaln_dev(delta, post_w, nullptr, norm_out, b, n, peps, 4u, offset);
                if (ok) rad_vec_add(s, cur, norm_out, cur, n * b);
            } else {
                rad_vec_add(s, cur, delta, cur, n * b);
            }
        }
        if (ok && bh_dit::run_bh_norm_adaln_dev(cur, norm_w, nullptr, norm_out, b, n, eps, 4u, offset)) {
            if (want_q8 && q8_out) rad_quantize_q8_1(s, norm_out, q8_out, n, b);
            return 0;
        }
    }
#endif
    bh_dit::sync_read(cur);
    bh_dit::sync_read(delta);
    bh_dit::sync_read(post_w);
    bh_dit::sync_read(norm_w);
    std::vector<float> tmp(static_cast<size_t>(n));
    std::vector<float> out_scratch(norm_out ? 0u : static_cast<size_t>(n) * b);
    float* out_base = norm_out ? norm_out : out_scratch.data();
    for (int t = 0; t < b; ++t) {
        float* c = cur + static_cast<size_t>(t) * n;
        if (delta) {
            const float* d = delta + static_cast<size_t>(t) * n;
            if (post_w) {
                bh_dit::rmsnorm_row_h(d, post_w, tmp.data(), n, peps, offset);
                for (int i = 0; i < n; ++i) c[i] += tmp[i];
            } else {
                for (int i = 0; i < n; ++i) c[i] += d[i];
            }
        }
        bh_dit::rmsnorm_row_h(c, norm_w, out_base + static_cast<size_t>(t) * n, n, eps, offset);
    }
    if (delta) bh_dit::mark_write(cur);
    if (norm_out) bh_dit::mark_write(norm_out);
    if (want_q8 && q8_out) {
        if (norm_out) {
            rad_quantize_q8_1(s, norm_out, q8_out, n, b);
        } else {
            int nblk = n >> 5;
            auto* qp = reinterpret_cast<bh_dit::Q8_1Blk*>(q8_out);
            for (int t = 0; t < b; ++t) bh_dit::quantize_row_q8_1_h(out_base + static_cast<size_t>(t) * n, qp + static_cast<size_t>(t) * nblk, n);
            bh_dit::mark_write(q8_out);
        }
    }
    return 0;
}

RAD_TT_API int rad_llm_act_mul_q8(void* s, const float* gate, const float* up, float* out_f32, void* out_q8, int n, int b, int act_kind, int write_q8) {
    if (n <= 0 || b <= 0) return 0;
#ifdef RAD_WITH_TT_METAL
    if (out_f32 && act_kind != 3) {
        uint32_t op_m = (act_kind == 1) ? 3u : 2u;
        if (bh_dit::run_bh_eltwise_dev(gate, up, out_f32, n, b, op_m)) {
            if (write_q8 && out_q8) rad_quantize_q8_1(s, out_f32, out_q8, n, b);
            return 0;
        }
    }
#endif
    bh_dit::sync_read(gate);
    bh_dit::sync_read(up);
    size_t tot = static_cast<size_t>(n) * b;
    for (size_t i = 0; i < tot; ++i) {
        float g = gate[i], u = up[i];
        if (act_kind == 3) {
            float gc = std::min(g, 10.0f);
            float uc = std::max(-10.0f, std::min(u, 10.0f));
            out_f32[i] = bh_dit::silu_h(gc) * uc;
        } else {
            out_f32[i] = ((act_kind == 1) ? bh_dit::gelu_h(g) : bh_dit::silu_h(g)) * u;
        }
    }
    bh_dit::mark_write(out_f32);
    if (write_q8 && out_q8) rad_quantize_q8_1(s, out_f32, out_q8, n, b);
    return 0;
}

RAD_TT_API int rad_llm_gqa_prefill(void*, const float* q, const uint16_t* kc, const uint16_t* vc, const int*, float* out, int pos0, int b, int n_head, int n_head_kv, int dh, int max_ctx, int swa_window, float softcap, int use_mask) {
    if (b <= 0 || n_head <= 0 || dh <= 0) return 0;
#ifdef RAD_WITH_TT_METAL
    if (softcap <= 0.0f && use_mask == 0) {
        int kv_len = pos0 + b;
        if (bh_dit::run_bh_flash_attn_dev(q, kc, vc, out, b, kv_len, n_head, n_head_kv, dh, 1, 2u, pos0, max_ctx, swa_window)) {
            return 0;
        }
    }
#else
    (void)use_mask;
#endif
    bh_dit::sync_read(q);
    bh_dit::sync_read(kc);
    bh_dit::sync_read(vc);
    for (int t = 0; t < b; ++t) {
        int seq_len = pos0 + t + 1;
        int p_start = (swa_window > 0 && seq_len > swa_window) ? (seq_len - swa_window) : 0;
        bh_dit::gqa_token_f16_h(q + static_cast<size_t>(t) * n_head * dh, kc, vc, out + static_cast<size_t>(t) * n_head * dh, p_start, seq_len, n_head, n_head_kv, dh, max_ctx, softcap);
    }
    bh_dit::mark_write(out);
    return 0;
}

}

#include "bh_dit/bh_dit_llm_3d_ops.hpp"
