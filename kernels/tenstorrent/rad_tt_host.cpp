#include <cmath>
#include <cstdint>
#include <cstring>
#include <vector>
#include <algorithm>
#include <dirent.h>

#ifdef RAD_WITH_TT_METAL
#include <tt-metalium/host_api.hpp>
#include <tt-metalium/device.hpp>
#include <tt-metalium/bfloat16.hpp>
#endif

static inline uint16_t f32_to_bf16(float v) {
    uint32_t bits;
    std::memcpy(&bits, &v, 4);
    uint32_t lsb = (bits >> 16) & 1u;
    bits += 0x7FFFu + lsb;
    return static_cast<uint16_t>(bits >> 16);
}

static inline float bf16_to_f32(uint16_t b) {
    uint32_t bits = static_cast<uint32_t>(b) << 16;
    float v;
    std::memcpy(&v, &bits, 4);
    return v;
}

static inline float decode_bfp8_elem(uint8_t exp_u8, uint8_t mag_u8) {
    if (exp_u8 == 0 && (mag_u8 & 0x7Fu) == 0) return 0.0f;
    float sign = (mag_u8 & 0x80u) ? -1.0f : 1.0f;
    float mant = static_cast<float>(mag_u8 & 0x7Fu) / 128.0f;
    int exp_i = static_cast<int>(exp_u8) - 127;
    return sign * std::ldexp(mant, exp_i);
}

extern "C" {

int rad_tt_device_count() {
#ifdef RAD_WITH_TT_METAL
    return static_cast<int>(tt::tt_metal::GetNumAvailableDevices());
#else
    int count = 0;
    DIR* d = opendir("/dev/tenstorrent");
    if (!d) return 0;
    struct dirent* ent;
    while ((ent = readdir(d)) != nullptr) {
        if (ent->d_name[0] >= '0' && ent->d_name[0] <= '9') {
            ++count;
        }
    }
    closedir(d);
    return count;
#endif
}

int rad_tt_has_metalium() {
#ifdef RAD_WITH_TT_METAL
    return 1;
#else
    return 0;
#endif
}

int rad_tt_matmul_bfp8(
    const float* a,
    const uint8_t* b_bfp8_tiles,
    float* c,
    int m,
    int k,
    int n,
    int fuse_silu
) {
    if (!a || !b_bfp8_tiles || !c || m <= 0 || k <= 0 || n <= 0) return -1;
    int kt = (k + 31) / 32;
    int nt = (n + 31) / 32;
    std::vector<float> b_dense(static_cast<size_t>(k) * static_cast<size_t>(n), 0.0f);
    for (int tk = 0; tk < kt; ++tk) {
        for (int tn = 0; tn < nt; ++tn) {
            const uint8_t* tile = b_bfp8_tiles + (static_cast<size_t>(tk) * nt + tn) * 1088u;
            const uint8_t* exps = tile;
            const uint8_t* mats = tile + 64;
            for (int f = 0; f < 4; ++f) {
                int fr = (f / 2) * 16;
                int fc = (f % 2) * 16;
                for (int r = 0; r < 16; ++r) {
                    uint8_t e = exps[f * 16 + r];
                    int gr = tk * 32 + fr + r;
                    if (gr >= k) continue;
                    for (int col = 0; col < 16; ++col) {
                        int gc = tn * 32 + fc + col;
                        if (gc >= n) continue;
                        uint8_t q = mats[f * 256 + r * 16 + col];
                        b_dense[static_cast<size_t>(gr) * n + gc] = decode_bfp8_elem(e, q);
                    }
                }
            }
        }
    }
    for (int i = 0; i < m; ++i) {
        for (int j = 0; j < n; ++j) {
            float acc = 0.0f;
            for (int p = 0; p < k; ++p) {
                acc += bf16_to_f32(f32_to_bf16(a[static_cast<size_t>(i) * k + p])) *
                       b_dense[static_cast<size_t>(p) * n + j];
            }
            if (fuse_silu) {
                acc = acc / (1.0f + std::exp(-acc));
            }
            c[static_cast<size_t>(i) * n + j] = acc;
        }
    }
    return 0;
}

int rad_tt_rmsnorm_rope(
    float* x,
    const float* weight,
    const float* cos_tab,
    const float* sin_tab,
    int seq,
    int dim,
    int head_dim,
    float eps
) {
    if (!x || !weight || seq <= 0 || dim <= 0 || head_dim <= 0) return -1;
    int n_heads = dim / head_dim;
    int half = head_dim / 2;
    for (int s = 0; s < seq; ++s) {
        float* row = x + static_cast<size_t>(s) * dim;
        float ss = 0.0f;
        for (int i = 0; i < dim; ++i) ss += row[i] * row[i];
        float inv = 1.0f / std::sqrt(ss / static_cast<float>(dim) + eps);
        for (int i = 0; i < dim; ++i) row[i] = row[i] * inv * weight[i];
        if (cos_tab && sin_tab) {
            const float* cs = cos_tab + static_cast<size_t>(s) * half;
            const float* sn = sin_tab + static_cast<size_t>(s) * half;
            for (int h = 0; h < n_heads; ++h) {
                float* hr = row + h * head_dim;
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
}

int rad_tt_p300x2_allreduce_f32(float* chip0, float* chip1, int count) {
    if (!chip0 || !chip1 || count <= 0) return -1;
    for (int i = 0; i < count; ++i) {
        float s = chip0[i] + chip1[i];
        chip0[i] = s;
        chip1[i] = s;
    }
    return 0;
}

}
