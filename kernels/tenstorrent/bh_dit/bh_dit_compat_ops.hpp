#pragma once

#include "bh_dit_host_ops.hpp"

#ifdef _WIN32
#define RAD_TT_API __declspec(dllexport)
#else
#define RAD_TT_API __attribute__((visibility("default")))
#endif

namespace bh_dit {

struct Q8_1Blk {
    uint16_t d_f16;
    int16_t qsum;
    int8_t qs[32];
};

static inline float silu_h(float x) { return x / (1.0f + std::exp(-x)); }
static inline float sigmoid_h(float x) { return 1.0f / (1.0f + std::exp(-x)); }
static inline float gelu_h(float x) {
    return 0.5f * x * (1.0f + std::tanh(0.7978845608f * (x + 0.044715f * x * x * x)));
}
static inline float softplus_h(float x) { return x > 20.0f ? x : std::log1p(std::exp(x)); }

static inline void parallel_for_host(int total, const std::function<void(int, int)>& fn) {
    if (total <= 0) return;
    unsigned hw = std::thread::hardware_concurrency();
    int nt = hw > 0u ? static_cast<int>(hw) : 4;
    if (nt > 16) nt = 16;
    if (nt <= 1 || total < 8) {
        fn(0, total);
        return;
    }
    int active = std::min(nt, total);
    int chunk = (total + active - 1) / active;
    std::vector<std::thread> ths;
    ths.reserve(static_cast<size_t>(active - 1));
    for (int t = 1; t < active; ++t) {
        int s = t * chunk;
        int e = std::min(total, s + chunk);
        if (s < e) ths.emplace_back([&, s, e]() { fn(s, e); });
    }
    fn(0, std::min(total, chunk));
    for (auto& th : ths) th.join();
}

static inline void sync_read(const void* p) {
#ifdef RAD_WITH_TT_METAL
    if (p) sync_ptr_to_host(p);
#else
    (void)p;
#endif
}

static inline void mark_write(void* p) {
#ifdef RAD_WITH_TT_METAL
    if (p) mark_ptr_host_written(p);
#else
    (void)p;
#endif
}

static inline void quantize_row_q8_1_h(const float* x, Q8_1Blk* out, int k) {
    int nblk = k >> 5;
    for (int b = 0; b < nblk; ++b) {
        const float* xb = x + static_cast<size_t>(b) * 32u;
        float amax = 0.0f;
        for (int j = 0; j < 32; ++j) {
            float a = std::fabs(xb[j]);
            if (a > amax) amax = a;
        }
        float d = amax / 127.0f;
        float inv = amax > 0.0f ? (127.0f / amax) : 0.0f;
        int32_t qsum = 0;
        for (int j = 0; j < 32; ++j) {
            int qi = static_cast<int>(std::lrintf(xb[j] * inv));
            if (qi > 127) qi = 127;
            if (qi < -127) qi = -127;
            out[b].qs[j] = static_cast<int8_t>(qi);
            qsum += qi;
        }
        out[b].d_f16 = f32_to_f16(d);
        out[b].qsum = static_cast<int16_t>(qsum);
    }
}

static inline void dequant_q8_1_to_f32(const Q8_1Blk* xq, float* dst, int k, int b) {
    int nblk = k >> 5;
    for (int t = 0; t < b; ++t) {
        for (int bi = 0; bi < nblk; ++bi) {
            const Q8_1Blk& blk = xq[static_cast<size_t>(t) * nblk + bi];
            float d = f16_to_f32(blk.d_f16);
            float* out = dst + static_cast<size_t>(t) * k + static_cast<size_t>(bi) * 32u;
            for (int j = 0; j < 32; ++j) out[j] = d * static_cast<float>(blk.qs[j]);
        }
    }
}

static inline float dot_q4_soa_q8_1_h(const uint8_t* w_row, const Q8_1Blk* x_row, int nblk) {
    const uint16_t* scales = reinterpret_cast<const uint16_t*>(w_row + static_cast<size_t>(nblk) * 16u);
    float acc = 0.0f;
    for (int b = 0; b < nblk; ++b) {
        const uint8_t* wq = w_row + static_cast<size_t>(b) * 16u;
        const int8_t* xq = x_row[b].qs;
        int32_t isum = 0;
        for (int j = 0; j < 16; ++j) {
            isum += static_cast<int32_t>(wq[j] & 0x0Fu) * static_cast<int32_t>(xq[j]);
            isum += static_cast<int32_t>(wq[j] >> 4) * static_cast<int32_t>(xq[j + 16]);
        }
        isum -= 8 * static_cast<int32_t>(x_row[b].qsum);
        acc += f16_to_f32(scales[b]) * f16_to_f32(x_row[b].d_f16) * static_cast<float>(isum);
    }
    return acc;
}

static inline float dot_q8_0_q8_1_h(const uint8_t* w_row, const Q8_1Blk* x_row, int nblk) {
    float acc = 0.0f;
    for (int b = 0; b < nblk; ++b) {
        const uint8_t* wb = w_row + static_cast<size_t>(b) * 34u;
        uint16_t dh = static_cast<uint16_t>(wb[0]) | (static_cast<uint16_t>(wb[1]) << 8);
        const int8_t* wq = reinterpret_cast<const int8_t*>(wb + 2);
        const int8_t* xq = x_row[b].qs;
        int32_t isum = 0;
        for (int j = 0; j < 32; ++j) isum += static_cast<int32_t>(wq[j]) * static_cast<int32_t>(xq[j]);
        acc += f16_to_f32(dh) * f16_to_f32(x_row[b].d_f16) * static_cast<float>(isum);
    }
    return acc;
}

static inline void rmsnorm_row_h(const float* x, const float* w, float* y, int n, float eps, float offset) {
    double ss = 0.0;
    for (int i = 0; i < n; ++i) ss += static_cast<double>(x[i]) * static_cast<double>(x[i]);
    float inv = 1.0f / std::sqrt(static_cast<float>(ss / static_cast<double>(n)) + eps);
    if (w) {
        for (int i = 0; i < n; ++i) y[i] = x[i] * inv * (w[i] + offset);
    } else {
        for (int i = 0; i < n; ++i) y[i] = x[i] * inv;
    }
}

static inline void rope_head_h(float* vec, int pos, int rope_dim, float theta, int neox) {
    int half = rope_dim / 2;
    if (neox) {
        for (int i = 0; i < half; ++i) {
            float freq = static_cast<float>(pos) * std::pow(theta, -2.0f * static_cast<float>(i) / static_cast<float>(rope_dim));
            float c = std::cos(freq), s = std::sin(freq);
            float x0 = vec[i], x1 = vec[i + half];
            vec[i] = x0 * c - x1 * s;
            vec[i + half] = x0 * s + x1 * c;
        }
    } else {
        for (int i = 0; i < half; ++i) {
            float freq = static_cast<float>(pos) * std::pow(theta, -2.0f * static_cast<float>(i) / static_cast<float>(rope_dim));
            float c = std::cos(freq), s = std::sin(freq);
            float x0 = vec[2 * i], x1 = vec[2 * i + 1];
            vec[2 * i] = x0 * c - x1 * s;
            vec[2 * i + 1] = x0 * s + x1 * c;
        }
    }
}

static inline void gqa_token_f16_h(
    const float* q_t, const uint16_t* kc, const uint16_t* vc, float* out_t,
    int p_start, int p_end, int n_head, int n_head_kv, int dh, int max_ctx, float softcap) {
    int group = std::max(1, n_head / std::max(1, n_head_kv));
    float scale = 1.0f / std::sqrt(static_cast<float>(dh));
    int len = p_end - p_start;
    if (len <= 0) {
        std::memset(out_t, 0, static_cast<size_t>(n_head) * dh * sizeof(float));
        return;
    }
    parallel_for_host(n_head, [&](int h0, int h1) {
        std::vector<float> scores(static_cast<size_t>(len));
        for (int h = h0; h < h1; ++h) {
            int kv_h = h / group;
            const float* qh = q_t + static_cast<size_t>(h) * dh;
            float* oh = out_t + static_cast<size_t>(h) * dh;
            float max_s = -1e30f;
            for (int i = 0; i < len; ++i) {
                const uint16_t* kp = kc + (static_cast<size_t>(kv_h) * max_ctx + (p_start + i)) * dh;
                float s = 0.0f;
                for (int d = 0; d < dh; ++d) s += qh[d] * f16_to_f32(kp[d]);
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
            std::memset(oh, 0, static_cast<size_t>(dh) * sizeof(float));
            for (int i = 0; i < len; ++i) {
                float w = scores[i] * inv;
                const uint16_t* vp = vc + (static_cast<size_t>(kv_h) * max_ctx + (p_start + i)) * dh;
                for (int d = 0; d < dh; ++d) oh[d] += w * f16_to_f32(vp[d]);
            }
        }
    });
}

}
