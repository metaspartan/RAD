#include <cstdint>
#include "api/dataflow/dataflow_api.h"
#include "../bh_qwen4_layout.hpp"

struct BhCtrlHeaderLocal {
    uint32_t m_tokens;
    uint32_t pos0;
    uint32_t kv_len;
    uint32_t is_tree;
    uint32_t n_acc_prev;
    uint32_t ssm_in_slot;
    uint32_t ssm_out_slot;
    uint32_t ctrl_flags;
    int32_t tok_ids[4096];
    int32_t pos_ids[4096];
    int32_t parent[32];
    uint64_t anc_mask[32];
    int32_t prev_path[32];
    uint32_t tail_pad[8];
};

static constexpr uint32_t BH_SSM_RING_SLOTS_L = 33u;

static_assert(sizeof(BhCtrlHeaderLocal) == 33344u, "ctrl size mismatch");

static inline uint32_t tile_elem_off(uint32_t r, uint32_t c) {
    uint32_t face = ((r >> 4) << 1) | (c >> 4);
    return (face << 8) + ((r & 15u) << 4) + (c & 15u);
}

static inline void l1_fence_u32(uint32_t addr) {
    const uint32_t v = *reinterpret_cast<const volatile uint32_t*>(addr);
    asm volatile("addi zero, %0, 0" :: "r"(v) : "memory");
}

static inline void zero_tile8(uint32_t l1_addr) {
    uint32_t* p = reinterpret_cast<uint32_t*>(l1_addr);
    for (uint32_t i = 0u; i < 128u; ++i) {
        p[i] = 0u;
    }
}

static inline void fill_tile8_row(uint32_t l1_addr, uint32_t r, uint16_t val) {
    uint32_t v32 = (static_cast<uint32_t>(val) << 16) | val;
    uint32_t* d0 = reinterpret_cast<uint32_t*>(l1_addr) + (r << 3);
    uint32_t* d1 = d0 + 64u;
    for (uint32_t c = 0u; c < 8u; ++c) {
        d0[c] = v32;
        d1[c] = v32;
    }
}

static inline void fill_row_bcast_tile32_from_64(uint32_t src_64, uint32_t dst_2048) {
    const uint32_t* s0 = reinterpret_cast<const uint32_t*>(src_64);
    const uint32_t* s1 = s0 + 8u;
    uint32_t* d = reinterpret_cast<uint32_t*>(dst_2048);
#pragma GCC unroll 8
    for (uint32_t c = 0u; c < 8u; ++c) {
        uint32_t v0 = s0[c];
        uint32_t v1 = s1[c];
        d[c] = v0;
        d[128u + c] = v1;
        d[256u + c] = v0;
        d[384u + c] = v1;
    }
}

static inline void broadcast_row0_64_to_tile8_rows(uint32_t src_64, uint32_t dst_512, uint32_t r_cnt, bool zero_tail) {
    const uint32_t* s0 = reinterpret_cast<const uint32_t*>(src_64);
    const uint32_t* s1 = s0 + 8u;
    uint32_t* d0_base = reinterpret_cast<uint32_t*>(dst_512);
    uint32_t* d1_base = d0_base + 64u;
    for (uint32_t r = 0u; r < r_cnt; ++r) {
        uint32_t* d0 = d0_base + (r << 3);
        uint32_t* d1 = d1_base + (r << 3);
#pragma GCC unroll 8
        for (uint32_t c = 0u; c < 8u; ++c) {
            d0[c] = s0[c];
            d1[c] = s1[c];
        }
    }
    if (zero_tail) {
        for (uint32_t r = r_cnt; r < 8u; ++r) {
            uint32_t* d0 = d0_base + (r << 3);
            uint32_t* d1 = d1_base + (r << 3);
#pragma GCC unroll 8
            for (uint32_t c = 0u; c < 8u; ++c) {
                d0[c] = 0u;
                d1[c] = 0u;
            }
        }
    }
}

static inline void broadcast_row0_128_to_tile8(uint32_t src_128, uint32_t dst_512) {
    const uint32_t* s0 = reinterpret_cast<const uint32_t*>(src_128);
    const uint32_t* s1 = reinterpret_cast<const uint32_t*>(src_128 + 64u);
    uint32_t* d0_base = reinterpret_cast<uint32_t*>(dst_512);
    uint32_t* d1_base = d0_base + 64u;
    for (uint32_t r = 0u; r < 8u; ++r) {
        uint32_t* d0 = d0_base + (r << 3);
        uint32_t* d1 = d1_base + (r << 3);
        for (uint32_t c = 0u; c < 8u; ++c) {
            d0[c] = s0[c];
            d1[c] = s1[c];
        }
    }
}

static inline void copy_tile8_row_to_tile8(uint32_t src_512, uint32_t sr, uint32_t dst_512, uint32_t dr) {
    const uint32_t* s0 = reinterpret_cast<const uint32_t*>(src_512) + (sr << 3);
    const uint32_t* s1 = s0 + 64u;
    uint32_t* d0 = reinterpret_cast<uint32_t*>(dst_512) + (dr << 3);
    uint32_t* d1 = d0 + 64u;
    for (uint32_t c = 0u; c < 8u; ++c) {
        d0[c] = s0[c];
        d1[c] = s1[c];
    }
}

static inline void copy_tile16_row_to_tile8(uint32_t src_1024, uint32_t sr, uint32_t dst_512, uint32_t dr) {
    const uint32_t* s0 = reinterpret_cast<const uint32_t*>(src_1024) + (sr << 3);
    const uint32_t* s1 = s0 + 128u;
    uint32_t* d0 = reinterpret_cast<uint32_t*>(dst_512) + (dr << 3);
    uint32_t* d1 = d0 + 64u;
    for (uint32_t c = 0u; c < 8u; ++c) {
        d0[c] = s0[c];
        d1[c] = s1[c];
    }
}

static inline void copy_tile16_row_to_cs256(uint32_t src_1024, uint32_t sr, uint32_t dst_256, uint32_t dr) {
    const uint32_t* s0 = reinterpret_cast<const uint32_t*>(src_1024) + (sr << 3);
    const uint32_t* s1 = s0 + 128u;
    uint32_t* d0 = reinterpret_cast<uint32_t*>(dst_256) + (dr << 3);
    uint32_t* d1 = d0 + 32u;
    for (uint32_t c = 0u; c < 8u; ++c) {
        d0[c] = s0[c];
        d1[c] = s1[c];
    }
}

static inline void copy_tile32_row_to_tile8(uint32_t src_2048, uint32_t sr, uint32_t dst_512, uint32_t dr) {
    const uint32_t sf = (sr >> 4) << 1;
    const uint32_t sr16 = sr & 15u;
    const uint32_t* s0 = reinterpret_cast<const uint32_t*>(src_2048) + (sf << 7) + (sr16 << 3);
    const uint32_t* s1 = reinterpret_cast<const uint32_t*>(src_2048) + ((sf + 1u) << 7) + (sr16 << 3);
    uint32_t* d0 = reinterpret_cast<uint32_t*>(dst_512) + (dr << 3);
    uint32_t* d1 = d0 + 64u;
    for (uint32_t c = 0u; c < 8u; ++c) {
        d0[c] = s0[c];
        d1[c] = s1[c];
    }
}

static inline void copy_tile32_row_to_cs256(uint32_t src_2048, uint32_t sr, uint32_t dst_256, uint32_t dr) {
    const uint32_t sf = (sr >> 4) << 1;
    const uint32_t sr16 = sr & 15u;
    const uint32_t* s0 = reinterpret_cast<const uint32_t*>(src_2048) + (sf << 7) + (sr16 << 3);
    const uint32_t* s1 = reinterpret_cast<const uint32_t*>(src_2048) + ((sf + 1u) << 7) + (sr16 << 3);
    uint32_t* d0 = reinterpret_cast<uint32_t*>(dst_256) + (dr << 3);
    uint32_t* d1 = d0 + 32u;
    for (uint32_t c = 0u; c < 8u; ++c) {
        d0[c] = s0[c];
        d1[c] = s1[c];
    }
}

static inline void copy_cs256_row_to_tile8(uint32_t src_256, uint32_t sr, uint32_t dst_512, uint32_t dr) {
    const uint32_t* s0 = reinterpret_cast<const uint32_t*>(src_256) + (sr << 3);
    const uint32_t* s1 = s0 + 32u;
    uint32_t* d0 = reinterpret_cast<uint32_t*>(dst_512) + (dr << 3);
    uint32_t* d1 = d0 + 64u;
    for (uint32_t c = 0u; c < 8u; ++c) {
        d0[c] = s0[c];
        d1[c] = s1[c];
    }
}

static inline void copy_cs256_row_to_cs256(uint32_t src_256, uint32_t sr, uint32_t dst_256, uint32_t dr) {
    const uint32_t* s0 = reinterpret_cast<const uint32_t*>(src_256) + (sr << 3);
    const uint32_t* s1 = s0 + 32u;
    uint32_t* d0 = reinterpret_cast<uint32_t*>(dst_256) + (dr << 3);
    uint32_t* d1 = d0 + 32u;
    for (uint32_t c = 0u; c < 8u; ++c) {
        d0[c] = s0[c];
        d1[c] = s1[c];
    }
}

static inline void copy_tile8_row_to_cs256(uint32_t src_512, uint32_t sr, uint32_t dst_256, uint32_t dr) {
    const uint32_t* s0 = reinterpret_cast<const uint32_t*>(src_512) + (sr << 3);
    const uint32_t* s1 = s0 + 64u;
    uint32_t* d0 = reinterpret_cast<uint32_t*>(dst_256) + (dr << 3);
    uint32_t* d1 = d0 + 32u;
    for (uint32_t c = 0u; c < 8u; ++c) {
        d0[c] = s0[c];
        d1[c] = s1[c];
    }
}

static inline void zero_cs256_row(uint32_t dst_256, uint32_t dr) {
    uint32_t* d0 = reinterpret_cast<uint32_t*>(dst_256) + (dr << 3);
    uint32_t* d1 = d0 + 32u;
    for (uint32_t c = 0u; c < 8u; ++c) {
        d0[c] = 0u;
        d1[c] = 0u;
    }
}

static inline void zero_tile8_row(uint32_t dst_512, uint32_t dr) {
    uint32_t* d0 = reinterpret_cast<uint32_t*>(dst_512) + (dr << 3);
    uint32_t* d1 = d0 + 64u;
    for (uint32_t c = 0u; c < 8u; ++c) {
        d0[c] = 0u;
        d1[c] = 0u;
    }
}

static inline void copy_tile8_row_to_tile32_row0(uint32_t src_512, uint32_t sr, uint32_t dst_2048) {
    const uint32_t* s0 = reinterpret_cast<const uint32_t*>(src_512) + (sr << 3);
    const uint32_t* s1 = s0 + 64u;
    uint32_t* d0 = reinterpret_cast<uint32_t*>(dst_2048);
    uint32_t* d1 = d0 + 128u;
    for (uint32_t c = 0u; c < 8u; ++c) {
        d0[c] = s0[c];
        d1[c] = s1[c];
    }
}

static inline void scatter_tile8_row_to_tile32_col0(uint32_t src_512, uint32_t sr, uint32_t dst_2048) {
    const uint16_t* s0 = reinterpret_cast<const uint16_t*>(src_512 + (sr << 5));
    const uint16_t* s1 = reinterpret_cast<const uint16_t*>(src_512 + 256u + (sr << 5));
    uint16_t* d0 = reinterpret_cast<uint16_t*>(dst_2048);
    uint16_t* d2 = reinterpret_cast<uint16_t*>(dst_2048 + 1024u);
    for (uint32_t i = 0u; i < 16u; ++i) {
        d0[i << 4] = s0[i];
        d2[i << 4] = s1[i];
    }
}

static inline float bf16_to_f32(uint16_t b) {
    uint32_t u = static_cast<uint32_t>(b) << 16;
    float f;
    __builtin_memcpy(&f, &u, 4);
    return f;
}

static inline uint16_t f32_to_bf16(float f) {
    uint32_t u;
    __builtin_memcpy(&u, &f, 4);
    uint32_t lsb = (u >> 16) & 1u;
    u += 0x7FFFu + lsb;
    return static_cast<uint16_t>(u >> 16);
}

static inline float fast_exp_f32(float x) {
    if (x < -87.0f) {
        return 0.0f;
    }
    if (x > 88.0f) {
        x = 88.0f;
    }
    float z = x * 1.4426950408889634f;
    int32_t n = static_cast<int32_t>(z);
    if (z < 0.0f && static_cast<float>(n) != z) {
        --n;
    }
    float f = x - static_cast<float>(n) * 0.6931471805599453f;
    float p = 1.0f + f * (1.0f + f * (0.5f + f * (0.16666667f + f * (0.041666668f + f * 0.008333334f))));
    uint32_t su = static_cast<uint32_t>(n + 127) << 23;
    float sc;
    __builtin_memcpy(&sc, &su, 4);
    return p * sc;
}

static inline float fast_log_f32(float x) {
    if (x <= 0.0f) {
        return -87.0f;
    }
    uint32_t u;
    __builtin_memcpy(&u, &x, 4);
    int32_t e = static_cast<int32_t>((u >> 23) & 0xFFu) - 127;
    uint32_t mu = (u & 0x007FFFFFu) | 0x3F800000u;
    float m;
    __builtin_memcpy(&m, &mu, 4);
    if (m > 1.41421356f) {
        m *= 0.5f;
        ++e;
    }
    float t = (m - 1.0f) / (m + 1.0f);
    float t2 = t * t;
    float lnm = 2.0f * t * (1.0f + t2 * (0.33333333f + t2 * (0.2f + t2 * 0.14285714f)));
    return lnm + static_cast<float>(e) * 0.6931471805599453f;
}

static inline float fast_softplus_f32(float x) {
    if (x > 20.0f) {
        return x;
    }
    if (x < -20.0f) {
        return fast_exp_f32(x);
    }
    return fast_log_f32(1.0f + fast_exp_f32(x));
}

static inline float fast_sigmoid_f32(float x) {
    return 1.0f / (1.0f + fast_exp_f32(-x));
}

static inline void fill_tile_bf16(uint32_t l1_addr, uint16_t val) {
    uint32_t v32 = (static_cast<uint32_t>(val) << 16) | val;
    uint32_t* p = reinterpret_cast<uint32_t*>(l1_addr);
    for (uint32_t i = 0; i < 512u; ++i) {
        p[i] = v32;
    }
}

static inline void zero_tile(uint32_t l1_addr) {
    uint32_t* p = reinterpret_cast<uint32_t*>(l1_addr);
    for (uint32_t i = 0; i < 512u; ++i) {
        p[i] = 0u;
    }
}

static inline void zero_tile_bytes(uint32_t l1_addr, uint32_t n_bytes) {
    uint32_t* p = reinterpret_cast<uint32_t*>(l1_addr);
    const uint32_t n_u32 = n_bytes >> 2;
    for (uint32_t i = 0u; i < n_u32; ++i) {
        p[i] = 0u;
    }
}

static inline void copy_tile_row(const uint16_t* src, uint32_t src_r, uint16_t* dst, uint32_t dst_r) {
    uint32_t sf = (src_r >> 4) << 1;
    uint32_t df = (dst_r >> 4) << 1;
    uint32_t sr = src_r & 15u;
    uint32_t dr = dst_r & 15u;
    const uint32_t* s0 = reinterpret_cast<const uint32_t*>(src + (sf << 8) + (sr << 4));
    const uint32_t* s1 = reinterpret_cast<const uint32_t*>(src + ((sf + 1u) << 8) + (sr << 4));
    uint32_t* d0 = reinterpret_cast<uint32_t*>(dst + (df << 8) + (dr << 4));
    uint32_t* d1 = reinterpret_cast<uint32_t*>(dst + ((df + 1u) << 8) + (dr << 4));
    for (uint32_t c = 0; c < 8u; ++c) {
        d0[c] = s0[c];
        d1[c] = s1[c];
    }
}

static inline void copy_bfp8_row_to_bf16_row(const uint8_t* s8, uint32_t sr, uint16_t* dst, uint32_t dr) {
    uint32_t sf0 = (sr >> 4) << 1;
    uint32_t sr16 = sr & 15u;
    uint32_t df0 = (dr >> 4) << 1;
    uint32_t dr16 = dr & 15u;
    for (uint32_t fh = 0u; fh < 2u; ++fh) {
        uint32_t exp = s8[((sf0 + fh) << 4) + sr16];
        const uint8_t* mp = s8 + 64u + ((sf0 + fh) << 8) + (sr16 << 4);
        uint16_t* dp = dst + ((df0 + fh) << 8) + (dr16 << 4);
        for (uint32_t c = 0u; c < 16u; ++c) {
            uint32_t m = mp[c];
            uint32_t mag = m & 0x7Fu;
            if (mag == 0u || exp == 0u) {
                dp[c] = 0u;
            } else {
                uint32_t lz = 0u;
                uint32_t v = mag;
                while ((v & 0x40u) == 0u) {
                    v <<= 1;
                    ++lz;
                }
                if (exp <= lz) {
                    dp[c] = 0u;
                } else {
                    uint32_t s = (m & 0x80u) << 8;
                    uint32_t e = (exp - lz) << 7;
                    uint32_t mant = (v << 1) & 0x7Fu;
                    dp[c] = static_cast<uint16_t>(s | e | mant);
                }
            }
        }
    }
}

static inline void zero_tile_row(uint16_t* dst, uint32_t dst_r) {
    uint32_t df = (dst_r >> 4) << 1;
    uint32_t dr = dst_r & 15u;
    uint32_t* d0 = reinterpret_cast<uint32_t*>(dst + (df << 8) + (dr << 4));
    uint32_t* d1 = reinterpret_cast<uint32_t*>(dst + ((df + 1u) << 8) + (dr << 4));
    for (uint32_t c = 0; c < 8u; ++c) {
        d0[c] = 0u;
        d1[c] = 0u;
    }
}

static inline void zero_tile_rows_from(uint32_t tile_addr, uint32_t start_row) {
    if (start_row >= 32u) {
        return;
    }
    uint32_t* base = reinterpret_cast<uint32_t*>(tile_addr);
    if (start_row <= 16u) {
        uint32_t n = (16u - start_row) << 3;
        uint32_t off = start_row << 3;
        uint32_t* d0 = base + off;
        uint32_t* d1 = base + 128u + off;
        for (uint32_t i = 0u; i < n; ++i) {
            d0[i] = 0u;
            d1[i] = 0u;
        }
        for (uint32_t i = 256u; i < 512u; ++i) {
            base[i] = 0u;
        }
    } else {
        uint32_t r0 = start_row - 16u;
        uint32_t n = (16u - r0) << 3;
        uint32_t off = r0 << 3;
        uint32_t* d2 = base + 256u + off;
        uint32_t* d3 = base + 384u + off;
        for (uint32_t i = 0u; i < n; ++i) {
            d2[i] = 0u;
            d3[i] = 0u;
        }
    }
}

static inline void pack_row_to_row0(const uint16_t* src, uint32_t src_r, uint16_t* dst) {
    zero_tile(reinterpret_cast<uint32_t>(dst));
    copy_tile_row(src, src_r, dst, 0u);
}

static inline void pack_row_to_col0(const uint16_t* src, uint32_t src_r, uint16_t* dst) {
    zero_tile(reinterpret_cast<uint32_t>(dst));
    for (uint32_t c = 0; c < 32u; ++c) {
        dst[tile_elem_off(c, 0u)] = src[tile_elem_off(src_r, c)];
    }
}

static inline void copy_row0_to_col0(const uint16_t* src, uint16_t* dst) {
    zero_tile(reinterpret_cast<uint32_t>(dst));
    for (uint32_t c = 0; c < 32u; ++c) {
        dst[tile_elem_off(c, 0u)] = src[tile_elem_off(0u, c)];
    }
}

static inline void copy_col0_to_row(const uint16_t* src, uint16_t* dst, uint32_t dst_r) {
    for (uint32_t c = 0; c < 32u; ++c) {
        dst[tile_elem_off(dst_r, c)] = src[tile_elem_off(c, 0u)];
    }
}

static inline void copy_col0_to_row0(const uint16_t* src, uint16_t* dst) {
    zero_tile(reinterpret_cast<uint32_t>(dst));
    for (uint32_t r = 0; r < 32u; ++r) {
        dst[tile_elem_off(0u, r)] = src[tile_elem_off(r, 0u)];
    }
}

static inline void push_wy_static_masks(tt::CBIndex cb_masks, uint32_t n_masks = 8u) {
    cb_reserve_back(cb_masks, n_masks);
    uint32_t base = get_write_ptr(cb_masks);
    for (uint32_t m = 0u; m < n_masks; ++m) {
        zero_tile(base + (m << 11));
    }
    uint16_t* id_t = reinterpret_cast<uint16_t*>(base);
    for (uint32_t i = 0u; i < 32u; ++i) {
        id_t[tile_elem_off(i, i)] = 0x3F80u;
    }
    const uint32_t szs[5] = {1u, 2u, 4u, 8u, 16u};
    for (uint32_t k = 0u; k < 5u; ++k) {
        uint32_t sz = szs[k];
        uint16_t* mt = reinterpret_cast<uint16_t*>(base + ((k + 1u) << 11));
        for (uint32_t b0 = 0u; b0 < 32u; b0 += 2u * sz) {
            for (uint32_t r = b0 + sz; r < b0 + 2u * sz; ++r) {
                for (uint32_t c = b0; c < b0 + sz; ++c) {
                    mt[tile_elem_off(r, c)] = 0x3F80u;
                }
            }
        }
    }
    uint16_t* tril = reinterpret_cast<uint16_t*>(base + (6u << 11));
    uint16_t* stril = reinterpret_cast<uint16_t*>(base + (7u << 11));
    for (uint32_t r = 0u; r < 32u; ++r) {
        tril[tile_elem_off(r, r)] = 0x3F80u;
        for (uint32_t c = 0u; c < r; ++c) {
            uint32_t off = tile_elem_off(r, c);
            tril[off] = 0x3F80u;
            stril[off] = 0x3F80u;
        }
    }
    if (n_masks >= 10u) {
        uint16_t* last_row = reinterpret_cast<uint16_t*>(base + (8u << 11));
        uint16_t* col0_bc = reinterpret_cast<uint16_t*>(base + (9u << 11));
        for (uint32_t i = 0u; i < 32u; ++i) {
            last_row[tile_elem_off(i, 31u)] = 0x3F80u;
            col0_bc[tile_elem_off(0u, i)] = 0x3F80u;
        }
    }
    cb_push_back(cb_masks, n_masks);
}

static inline void fill_row_bf16(uint16_t* tile, uint32_t r, uint16_t val) {
    uint32_t v32 = (static_cast<uint32_t>(val) << 16) | val;
    uint32_t df = (r >> 4) << 1;
    uint32_t dr = r & 15u;
    uint32_t* d0 = reinterpret_cast<uint32_t*>(tile + (df << 8) + (dr << 4));
    uint32_t* d1 = reinterpret_cast<uint32_t*>(tile + ((df + 1u) << 8) + (dr << 4));
    for (uint32_t c = 0u; c < 8u; ++c) {
        d0[c] = v32;
        d1[c] = v32;
    }
}

static inline void build_wy_chunk_scalars(
    const float* g_log,
    const float* bet,
    uint32_t valid_rows,
    uint32_t l_scal,
    uint32_t l_gam
) {
    float G[32];
    float acc = 0.0f;
    for (uint32_t i = 0u; i < 32u; ++i) {
        acc += g_log[i];
        G[i] = acc;
    }
    float G_last = G[31];
    float eg_last = fast_exp_f32(G_last);
    uint16_t eg_last_bf16 = f32_to_bf16(eg_last);
    uint16_t g_last_bf16 = f32_to_bf16(G_last);

    for (uint32_t k = 0u; k < 4u; ++k) {
        zero_tile(l_scal + (k << 11));
    }
    uint16_t* t_bet = reinterpret_cast<uint16_t*>(l_scal + (0u << 11));
    uint16_t* t_eg = reinterpret_cast<uint16_t*>(l_scal + (1u << 11));
    uint16_t* t_beg = reinterpret_cast<uint16_t*>(l_scal + (2u << 11));
    uint16_t* t_egdec = reinterpret_cast<uint16_t*>(l_scal + (3u << 11));
    uint16_t* g_col = reinterpret_cast<uint16_t*>(l_gam);
    for (uint32_t i = 0u; i < 32u; ++i) {
        uint32_t off = tile_elem_off(i, 0u);
        if (i < valid_rows) {
            float eg = fast_exp_f32(G[i]);
            float b = bet[i];
            t_bet[off] = f32_to_bf16(b);
            t_eg[off] = f32_to_bf16(eg);
            t_beg[off] = f32_to_bf16(b * eg);
            t_egdec[off] = f32_to_bf16(fast_exp_f32(G_last - G[i]));
            fill_row_bf16(g_col, i, f32_to_bf16(G[i]));
        } else {
            t_bet[off] = 0x0000u;
            t_eg[off] = eg_last_bf16;
            t_beg[off] = 0x0000u;
            t_egdec[off] = 0x3F80u;
            fill_row_bf16(g_col, i, g_last_bf16);
        }
    }
    fill_tile_bf16(l_scal + (4u << 11), eg_last_bf16);
}

static inline uint32_t gdn_lut_byte(const uint32_t* lut, uint32_t idx) {
    return (lut[idx >> 2] >> ((idx & 3u) << 3)) & 0xFFu;
}

template <uint32_t STAGE, uint32_t TREE_MODE>
static inline void run_gdn_reader() {
    if constexpr (STAGE == 0u) {
        constexpr uint32_t conv_tiles = 256u;
        constexpr auto s_ctrl_args = TensorAccessorArgs<(STAGE - 0u) + 2u>();
        constexpr auto s_raw_args = TensorAccessorArgs<s_ctrl_args.next_compile_time_args_offset()>();
        constexpr auto s_cw_args = TensorAccessorArgs<s_raw_args.next_compile_time_args_offset()>();
        constexpr auto s_cs_args = TensorAccessorArgs<s_cw_args.next_compile_time_args_offset()>();

        uint32_t ctrl_addr = get_arg_val<uint32_t>(0);
        uint32_t raw_addr = get_arg_val<uint32_t>(1);
        uint32_t cw_addr = get_arg_val<uint32_t>(2);
        uint32_t cs_addr = get_arg_val<uint32_t>(3);
        uint32_t start_td = get_arg_val<uint32_t>(4);
        uint32_t num_td = get_arg_val<uint32_t>(5);
        uint32_t mt_rt = get_arg_val<uint32_t>(6);
        uint32_t cs_tile_off = get_arg_val<uint32_t>(7);
        uint32_t raw_tile_off = get_arg_val<uint32_t>(8);

        const auto s_ctrl = TensorAccessor(s_ctrl_args, ctrl_addr);
        const auto s_raw = TensorAccessor(s_raw_args, raw_addr);
        const auto s_cw = TensorAccessor(s_cw_args, cw_addr);
        const auto s_cs = TensorAccessor(s_cs_args, cs_addr);

        constexpr tt::CBIndex cb_tap = tt::CBIndex::c_0;
        constexpr tt::CBIndex cb_cw = tt::CBIndex::c_1;
        constexpr tt::CBIndex cb_ctrl = tt::CBIndex::c_2;
        constexpr tt::CBIndex cb_state = tt::CBIndex::c_3;
        constexpr tt::CBIndex cb_prev = tt::CBIndex::c_4;
        constexpr tt::CBIndex cb_cur = tt::CBIndex::c_5;
        constexpr tt::CBIndex cb_state_out = tt::CBIndex::c_6;
        constexpr tt::CBIndex cb_shift = tt::CBIndex::c_7;
        constexpr tt::CBIndex cb_mtbl = tt::CBIndex::c_8;

        uint32_t l1_ctrl = get_write_ptr(cb_ctrl);
        uint32_t l1_state = get_write_ptr(cb_state);
        uint32_t l1_prev = get_write_ptr(cb_prev);
        uint32_t l1_cur = get_write_ptr(cb_cur);
        uint32_t l1_state_out = get_write_ptr(cb_state_out);

        if constexpr (TREE_MODE == 1u || TREE_MODE == 2u) {
            noc_async_read(s_ctrl.get_noc_addr(0u), l1_ctrl, 64u);
        } else {
            uint64_t ctrl_noc0 = s_ctrl.get_noc_addr(0u);
            noc_async_read(ctrl_noc0, l1_ctrl, 64u);
            noc_async_read(ctrl_noc0 + 16384u, l1_ctrl + 16384u, 64u);
            noc_async_read(ctrl_noc0 + 32768u, l1_ctrl + 32768u, 192u);
            noc_async_read(ctrl_noc0 + 33280u, l1_ctrl + 33280u, 64u);
        }
        noc_async_read_barrier();
        invalidate_l1_cache();
        const BhCtrlHeaderLocal* hdr = reinterpret_cast<const BhCtrlHeaderLocal*>(l1_ctrl);
        uint32_t m_tokens = hdr->m_tokens;
        uint32_t pos0 = hdr->pos0;
        uint32_t is_tree = (TREE_MODE == 2u) ? 0u : hdr->is_tree;
        uint32_t is_multi_seq = (TREE_MODE == 0u && mt_rt == 1u && (hdr->ctrl_flags & BH_CTRL_FLAG_MULTI_SEQ) != 0u) ? 1u : 0u;
        uint32_t save_cs = (TREE_MODE == 2u) ? 0u : (is_tree == 0u ? 1u : 0u);
        uint32_t max_tok = mt_rt << 5;
        if (m_tokens > max_tok) {
            m_tokens = max_tok;
        }
        if (is_tree && m_tokens > 32u) {
            m_tokens = 32u;
        }
        if (is_multi_seq != 0u) {
            if (m_tokens == 0u) {
                m_tokens = 1u;
            }
            if (m_tokens > 8u) {
                m_tokens = 8u;
            }
        }

        if constexpr (TREE_MODE == 1u) {
            cb_reserve_back(cb_shift, 7);
            uint32_t l_sh = get_write_ptr(cb_shift);
            for (uint32_t m = 0u; m < 7u; ++m) {
                zero_tile(l_sh + (m << 11));
            }
            uint16_t* s0 = reinterpret_cast<uint16_t*>(l_sh + (0u << 11));
            uint16_t* s1 = reinterpret_cast<uint16_t*>(l_sh + (1u << 11));
            uint16_t* s2 = reinterpret_cast<uint16_t*>(l_sh + (2u << 11));
            uint16_t* t0 = reinterpret_cast<uint16_t*>(l_sh + (3u << 11));
            uint16_t* t1 = reinterpret_cast<uint16_t*>(l_sh + (4u << 11));
            uint16_t* t2 = reinterpret_cast<uint16_t*>(l_sh + (5u << 11));
            uint16_t* id = reinterpret_cast<uint16_t*>(l_sh + (6u << 11));
            for (uint32_t r = 0u; r < 32u; ++r) {
                id[tile_elem_off(r, r)] = 0x3F80u;
                if (r >= 3u) s0[tile_elem_off(r, r - 3u)] = 0x3F80u;
                if (r >= 2u) s1[tile_elem_off(r, r - 2u)] = 0x3F80u;
                if (r >= 1u) s2[tile_elem_off(r, r - 1u)] = 0x3F80u;
            }
            t0[tile_elem_off(0u, 29u)] = 0x3F80u;
            t0[tile_elem_off(1u, 30u)] = 0x3F80u;
            t0[tile_elem_off(2u, 31u)] = 0x3F80u;
            t1[tile_elem_off(0u, 30u)] = 0x3F80u;
            t1[tile_elem_off(1u, 31u)] = 0x3F80u;
            t2[tile_elem_off(0u, 31u)] = 0x3F80u;
            cb_push_back(cb_shift, 7);

            const uint32_t raw_tb = get_tile_size(cb_tap);
            const bool raw_bfp8 = (raw_tb == 1088u);
            uint32_t end_td = start_td + num_td;
            uint32_t ring_pos = 0u;
            for (uint32_t td = start_td; td < end_td; ++td) {
                if (pos0 != 0u) {
                    noc_async_read_page(cs_tile_off + td, s_cs, l1_state);
                } else {
                    zero_tile(l1_state);
                }
                cb_reserve_back(cb_cw, 4);
                uint32_t l_cw = get_write_ptr(cb_cw);
                for (uint32_t tap = 0u; tap < 4u; ++tap) {
                    noc_async_read_page(tap * conv_tiles + td, s_cw, l_cw + (tap << 11));
                }
                noc_async_read_barrier();
                cb_push_back(cb_cw, 4);

                cb_reserve_back(cb_prev, 1);
                uint32_t l_p0 = get_write_ptr(cb_prev);
                zero_tile(l_p0);
                const uint16_t* sp = reinterpret_cast<const uint16_t*>(l1_state);
                uint16_t* p0 = reinterpret_cast<uint16_t*>(l_p0);
                copy_tile_row(sp, 0u, p0, 29u);
                copy_tile_row(sp, 1u, p0, 30u);
                copy_tile_row(sp, 2u, p0, 31u);
                cb_push_back(cb_prev, 1);

                zero_tile(l1_state_out);
                uint16_t* so = reinterpret_cast<uint16_t*>(l1_state_out);
                uint32_t tm = 0u;
                while (tm < mt_rt) {
                    uint32_t rem = mt_rt - tm;
                    uint32_t contig = 8u - ring_pos;
                    uint32_t cur_n = (rem < 4u) ? rem : 4u;
                    if (cur_n > contig) {
                        cur_n = contig;
                    }
                    cb_reserve_back(cb_tap, cur_n);
                    uint32_t l_dst = get_write_ptr(cb_tap);
                    for (uint32_t i = 0u; i < cur_n; ++i) {
                        noc_async_read_page(raw_tile_off + (tm + i) * conv_tiles + td, s_raw, l_dst + i * raw_tb);
                    }
                    noc_async_read_barrier();
                    for (uint32_t tap = 0u; tap < 3u; ++tap) {
                        int32_t st = static_cast<int32_t>(m_tokens) - 3 + static_cast<int32_t>(tap);
                        if (st < 0) {
                            if (tm == 0u) {
                                copy_tile_row(sp, static_cast<uint32_t>(st + 3), so, tap);
                            }
                        } else {
                            uint32_t stm = static_cast<uint32_t>(st) >> 5;
                            if (stm >= tm && stm < tm + cur_n) {
                                uint32_t src_addr = l_dst + (stm - tm) * raw_tb;
                                if (raw_bfp8) {
                                    invalidate_l1_cache();
                                    copy_bfp8_row_to_bf16_row(reinterpret_cast<const uint8_t*>(src_addr), static_cast<uint32_t>(st) & 31u, so, tap);
                                } else {
                                    copy_tile_row(reinterpret_cast<const uint16_t*>(src_addr), static_cast<uint32_t>(st) & 31u, so, tap);
                                }
                            }
                        }
                    }
                    cb_push_back(cb_tap, cur_n);
                    ring_pos = (ring_pos + cur_n) & 7u;
                    tm += cur_n;
                }
                const uint32_t f_so = *reinterpret_cast<const volatile uint32_t*>(l1_state_out + 2044u);
                asm volatile("addi zero, %0, 0" :: "r"(f_so) : "memory");
                noc_async_write_page(cs_tile_off + td, s_cs, l1_state_out);
                noc_async_write_barrier();
            }
            return;
        }

        uint32_t end_td = start_td + num_td;
        if constexpr (TREE_MODE == 0u) {
            if (is_multi_seq != 0u) {
                constexpr auto s_mtbl_args = TensorAccessorArgs<(TREE_MODE - 0u) + s_cs_args.next_compile_time_args_offset()>();
                uint32_t mtbl_addr = get_arg_val<uint32_t>(9);
                const auto s_mtbl = TensorAccessor(s_mtbl_args, mtbl_addr);
                uint32_t l1_mtbl = get_write_ptr(cb_mtbl);
                noc_async_read_page(0u, s_mtbl, l1_mtbl);
                noc_async_read_barrier();
                invalidate_l1_cache();
                const BhMultiSeqTable* tbl = reinterpret_cast<const BhMultiSeqTable*>(l1_mtbl);
                uint32_t seq_conv_addr[16];
                for (uint32_t s = 0u; s < 16u; ++s) {
                    seq_conv_addr[s] = tbl->gdn_conv_addr[s];
                }
                uint32_t row_seq[8];
                int32_t row_pos[8];
                bool all_distinct = true;
                for (uint32_t r = 0u; r < m_tokens; ++r) {
                    row_seq[r] = hdr->tail_pad[r] & 15u;
                    row_pos[r] = hdr->pos_ids[r];
                    for (uint32_t p = 0u; p < r; ++p) {
                        if (row_seq[p] == row_seq[r]) {
                            all_distinct = false;
                        }
                    }
                }
                if (all_distinct) {
                    uint32_t in_st_base = l1_ctrl;
                    uint32_t out_st_base = l1_ctrl + (8u << 11);
                    for (uint32_t r = 0u; r < m_tokens; ++r) {
                        zero_tile(out_st_base + (r << 11));
                    }
                    for (uint32_t td = start_td; td < end_td; ++td) {
                        cb_reserve_back(cb_cw, 4);
                        uint32_t l_cw = get_write_ptr(cb_cw);
                        for (uint32_t tap = 0u; tap < 4u; ++tap) {
                            noc_async_read_page(tap * conv_tiles + td, s_cw, l_cw + (tap << 11));
                        }
                        noc_async_read_page(raw_tile_off + td, s_raw, l1_cur);
                        for (uint32_t r = 0u; r < m_tokens; ++r) {
                            if (row_pos[r] > 0) {
                                const auto s_cs_r = TensorAccessor(s_cs_args, seq_conv_addr[row_seq[r]], 2048u);
                                noc_async_read_page(cs_tile_off + td, s_cs_r, in_st_base + (r << 11));
                            }
                        }
                        noc_async_read_barrier();
                        invalidate_l1_cache();
                        cb_push_back(cb_cw, 4);

                        if (td > start_td) {
                            noc_async_writes_flushed();
                        }

                        cb_reserve_back(cb_tap, 4);
                        uint32_t l_tap = get_write_ptr(cb_tap);
                        if ((td - start_td) < 2u && m_tokens < 32u) {
                            for (uint32_t tap = 0u; tap < 4u; ++tap) {
                                zero_tile_rows_from(l_tap + (tap << 11), m_tokens);
                            }
                        }
                        const uint16_t* cp = reinterpret_cast<const uint16_t*>(l1_cur);
                        uint16_t* dp0 = reinterpret_cast<uint16_t*>(l_tap);
                        uint16_t* dp1 = reinterpret_cast<uint16_t*>(l_tap + (1u << 11));
                        uint16_t* dp2 = reinterpret_cast<uint16_t*>(l_tap + (2u << 11));
                        uint16_t* dp3 = reinterpret_cast<uint16_t*>(l_tap + (3u << 11));

                        for (uint32_t r = 0u; r < m_tokens; ++r) {
                            uint16_t* so = reinterpret_cast<uint16_t*>(out_st_base + (r << 11));
                            if (row_pos[r] > 0) {
                                const uint16_t* sp = reinterpret_cast<const uint16_t*>(in_st_base + (r << 11));
                                copy_tile_row(sp, 0u, dp0, r);
                                copy_tile_row(sp, 1u, dp1, r);
                                copy_tile_row(sp, 2u, dp2, r);
                                copy_tile_row(cp, r, dp3, r);
                                copy_tile_row(sp, 1u, so, 0u);
                                copy_tile_row(sp, 2u, so, 1u);
                                copy_tile_row(cp, r, so, 2u);
                            } else {
                                zero_tile_row(dp0, r);
                                zero_tile_row(dp1, r);
                                zero_tile_row(dp2, r);
                                copy_tile_row(cp, r, dp3, r);
                                zero_tile_row(so, 0u);
                                zero_tile_row(so, 1u);
                                copy_tile_row(cp, r, so, 2u);
                            }
                        }
                        const uint32_t f_tap = *reinterpret_cast<const volatile uint32_t*>(l_tap + (3u << 11) + 2044u);
                        asm volatile("addi zero, %0, 0" :: "r"(f_tap) : "memory");
                        cb_push_back(cb_tap, 4);

                        const uint32_t f_so = *reinterpret_cast<const volatile uint32_t*>(out_st_base + ((m_tokens - 1u) << 11) + 2044u);
                        asm volatile("addi zero, %0, 0" :: "r"(f_so) : "memory");
                        for (uint32_t r = 0u; r < m_tokens; ++r) {
                            const auto s_cs_r = TensorAccessor(s_cs_args, seq_conv_addr[row_seq[r]], 2048u);
                            noc_async_write_page(cs_tile_off + td, s_cs_r, out_st_base + (r << 11));
                        }
                    }
                    noc_async_write_barrier();
                    return;
                }
                zero_tile(l1_state_out);
                uint32_t l1_st[2] = {l1_state, l1_prev};
                for (uint32_t td = start_td; td < end_td; ++td) {
                    cb_reserve_back(cb_cw, 4);
                    uint32_t l_cw = get_write_ptr(cb_cw);
                    for (uint32_t tap = 0u; tap < 4u; ++tap) {
                        noc_async_read_page(tap * conv_tiles + td, s_cw, l_cw + (tap << 11));
                    }
                    noc_async_read_page(raw_tile_off + td, s_raw, l1_cur);
                    if (row_pos[0] > 0) {
                        const auto s_cs0 = TensorAccessor(s_cs_args, seq_conv_addr[row_seq[0]], 2048u);
                        noc_async_read_page(cs_tile_off + td, s_cs0, l1_st[0]);
                    }
                    noc_async_read_barrier();
                    invalidate_l1_cache();
                    cb_push_back(cb_cw, 4);

                    cb_reserve_back(cb_tap, 4);
                    uint32_t l_tap = get_write_ptr(cb_tap);
                    if ((td - start_td) < 2u && m_tokens < 32u) {
                        for (uint32_t tap = 0u; tap < 4u; ++tap) {
                            zero_tile_rows_from(l_tap + (tap << 11), m_tokens);
                        }
                    }
                    const uint16_t* cp = reinterpret_cast<const uint16_t*>(l1_cur);
                    uint16_t* dp0 = reinterpret_cast<uint16_t*>(l_tap);
                    uint16_t* dp1 = reinterpret_cast<uint16_t*>(l_tap + (1u << 11));
                    uint16_t* dp2 = reinterpret_cast<uint16_t*>(l_tap + (2u << 11));
                    uint16_t* dp3 = reinterpret_cast<uint16_t*>(l_tap + (3u << 11));
                    uint16_t* so = reinterpret_cast<uint16_t*>(l1_state_out);

                    for (uint32_t r = 0u; r < m_tokens; ++r) {
                        uint32_t next_r = r + 1u;
                        bool prefetched = false;
                        if (next_r < m_tokens && row_pos[next_r] > 0 && row_seq[next_r] != row_seq[r]) {
                            const auto s_cs_n = TensorAccessor(s_cs_args, seq_conv_addr[row_seq[next_r]], 2048u);
                            noc_async_read_page(cs_tile_off + td, s_cs_n, l1_st[next_r & 1u]);
                            prefetched = true;
                        }
                        if (row_pos[r] > 0) {
                            const uint16_t* sp = reinterpret_cast<const uint16_t*>(l1_st[r & 1u]);
                            copy_tile_row(sp, 0u, dp0, r);
                            copy_tile_row(sp, 1u, dp1, r);
                            copy_tile_row(sp, 2u, dp2, r);
                            copy_tile_row(cp, r, dp3, r);
                            copy_tile_row(sp, 1u, so, 0u);
                            copy_tile_row(sp, 2u, so, 1u);
                            copy_tile_row(cp, r, so, 2u);
                        } else {
                            zero_tile_row(dp0, r);
                            zero_tile_row(dp1, r);
                            zero_tile_row(dp2, r);
                            copy_tile_row(cp, r, dp3, r);
                            zero_tile_row(so, 0u);
                            zero_tile_row(so, 1u);
                            copy_tile_row(cp, r, so, 2u);
                        }
                        const uint32_t f_so = *reinterpret_cast<const volatile uint32_t*>(l1_state_out + 2044u);
                        asm volatile("addi zero, %0, 0" :: "r"(f_so) : "memory");
                        const auto s_cs_r = TensorAccessor(s_cs_args, seq_conv_addr[row_seq[r]], 2048u);
                        noc_async_write_page(cs_tile_off + td, s_cs_r, l1_state_out);
                        noc_async_writes_flushed();
                        if (next_r < m_tokens && row_pos[next_r] > 0) {
                            if (!prefetched) {
                                noc_async_write_barrier();
                                const auto s_cs_n = TensorAccessor(s_cs_args, seq_conv_addr[row_seq[next_r]], 2048u);
                                noc_async_read_page(cs_tile_off + td, s_cs_n, l1_st[next_r & 1u]);
                            }
                            noc_async_read_barrier();
                            invalidate_l1_cache();
                        }
                    }
                    const uint32_t f_tap = *reinterpret_cast<const volatile uint32_t*>(l_tap + (3u << 11) + 2044u);
                    asm volatile("addi zero, %0, 0" :: "r"(f_tap) : "memory");
                    cb_push_back(cb_tap, 4);
                }
                noc_async_write_barrier();
                return;
            }
        }

        int32_t tree_tab[32][4];
        if (is_tree != 0u) {
            for (uint32_t r = 0u; r < m_tokens; ++r) {
                int32_t cur_nid = static_cast<int32_t>(r);
                for (uint32_t back = 0u; back < 4u; ++back) {
                    tree_tab[r][3u - back] = cur_nid;
                    cur_nid = (cur_nid >= 0) ? hdr->parent[cur_nid] : (cur_nid - 1);
                }
            }
        }
        if (save_cs != 0u) {
            zero_tile(l1_state_out);
        }

        if (mt_rt == 1u && num_td > 0u) {
            uint32_t st_buf[2] = {l1_state, (save_cs == 0u) ? l1_state_out : l1_state};
            uint32_t cur_buf[2] = {l1_cur, l1_prev};
            if (pos0 != 0u) {
                noc_async_read_page(cs_tile_off + start_td, s_cs, st_buf[0]);
            } else {
                zero_tile(st_buf[0]);
                l1_fence_u32(st_buf[0] + 2044u);
                if (save_cs == 0u) {
                    zero_tile(st_buf[1]);
                    l1_fence_u32(st_buf[1] + 2044u);
                }
            }
            noc_async_read_page(raw_tile_off + start_td, s_raw, cur_buf[0]);

            for (uint32_t td = start_td; td < end_td; ++td) {
                uint32_t idx = td - start_td;
                uint32_t cur_i = idx & 1u;
                uint32_t nxt_i = cur_i ^ 1u;
                cb_reserve_back(cb_cw, 4);
                uint32_t l_cw = get_write_ptr(cb_cw);
                for (uint32_t tap = 0u; tap < 4u; ++tap) {
                    noc_async_read_page(tap * conv_tiles + td, s_cw, l_cw + (tap << 11));
                }
                if (save_cs != 0u && idx > 0u && pos0 != 0u) {
                    noc_async_read_page(cs_tile_off + td, s_cs, st_buf[0]);
                }
                noc_async_read_barrier();
                invalidate_l1_cache();
                cb_push_back(cb_cw, 4);

                if (td + 1u < end_td) {
                    if (save_cs == 0u && pos0 != 0u) {
                        noc_async_read_page(cs_tile_off + td + 1u, s_cs, st_buf[nxt_i]);
                    }
                    noc_async_read_page(raw_tile_off + td + 1u, s_raw, cur_buf[nxt_i]);
                }

                const uint16_t* sp = reinterpret_cast<const uint16_t*>(st_buf[(save_cs == 0u) ? cur_i : 0u]);
                const uint16_t* cp = reinterpret_cast<const uint16_t*>(cur_buf[cur_i]);
                cb_reserve_back(cb_tap, 4);
                uint32_t l_tap = get_write_ptr(cb_tap);
                if (!is_tree && m_tokens == 32u) {
                    const uint32_t* c32 = reinterpret_cast<const uint32_t*>(cp);
                    uint32_t* d3 = reinterpret_cast<uint32_t*>(l_tap + (3u << 11));
                    for (uint32_t i = 0u; i < 512u; ++i) {
                        d3[i] = c32[i];
                    }
                    uint16_t* dp0 = reinterpret_cast<uint16_t*>(l_tap);
                    uint16_t* dp1 = reinterpret_cast<uint16_t*>(l_tap + (1u << 11));
                    uint16_t* dp2 = reinterpret_cast<uint16_t*>(l_tap + (2u << 11));
                    copy_tile_row(sp, 0u, dp0, 0u);
                    copy_tile_row(sp, 1u, dp0, 1u);
                    copy_tile_row(sp, 2u, dp0, 2u);
                    copy_tile_row(sp, 1u, dp1, 0u);
                    copy_tile_row(sp, 2u, dp1, 1u);
                    copy_tile_row(cp, 0u, dp1, 2u);
                    copy_tile_row(sp, 2u, dp2, 0u);
                    copy_tile_row(cp, 0u, dp2, 1u);
                    copy_tile_row(cp, 1u, dp2, 2u);
                    for (uint32_t r = 3u; r < 32u; ++r) {
                        copy_tile_row(cp, r - 3u, dp0, r);
                        copy_tile_row(cp, r - 2u, dp1, r);
                        copy_tile_row(cp, r - 1u, dp2, r);
                    }
                } else {
                    if (idx < 2u && m_tokens < 32u) {
                        for (uint32_t tap = 0u; tap < 4u; ++tap) {
                            zero_tile_rows_from(l_tap + (tap << 11), m_tokens);
                        }
                    }
                    if (is_tree != 0u) {
                        for (uint32_t r = 0u; r < m_tokens; ++r) {
                            for (uint32_t tap = 0u; tap < 4u; ++tap) {
                                uint16_t* dp = reinterpret_cast<uint16_t*>(l_tap + (tap << 11));
                                int32_t nid = tree_tab[r][tap];
                                if (nid >= 0) {
                                    copy_tile_row(cp, static_cast<uint32_t>(nid), dp, r);
                                } else {
                                    int32_t hs = 3 + nid;
                                    if (hs >= 0 && hs < 3) {
                                        copy_tile_row(sp, static_cast<uint32_t>(hs), dp, r);
                                    } else {
                                        zero_tile_row(dp, r);
                                    }
                                }
                            }
                        }
                    } else {
                        for (uint32_t r = 0u; r < m_tokens; ++r) {
                            for (uint32_t tap = 0u; tap < 4u; ++tap) {
                                uint16_t* dp = reinterpret_cast<uint16_t*>(l_tap + (tap << 11));
                                int32_t st = static_cast<int32_t>(r) - 3 + static_cast<int32_t>(tap);
                                if (st < 0) {
                                    copy_tile_row(sp, static_cast<uint32_t>(st + 3), dp, r);
                                } else {
                                    copy_tile_row(cp, static_cast<uint32_t>(st), dp, r);
                                }
                            }
                        }
                    }
                }
                const uint32_t f_tap2 = *reinterpret_cast<const volatile uint32_t*>(l_tap + (2u << 11) + 2044u);
                const uint32_t f_tap3 = *reinterpret_cast<const volatile uint32_t*>(l_tap + (3u << 11) + 2044u);
                asm volatile("addi zero, %0, 0" :: "r"(f_tap2 ^ f_tap3) : "memory");
                cb_push_back(cb_tap, 4);

                if (save_cs != 0u) {
                    uint16_t* so = reinterpret_cast<uint16_t*>(l1_state_out);
                    for (uint32_t tap = 0u; tap < 3u; ++tap) {
                        int32_t st = static_cast<int32_t>(m_tokens) - 3 + static_cast<int32_t>(tap);
                        if (st < 0) {
                            copy_tile_row(sp, static_cast<uint32_t>(st + 3), so, tap);
                        } else {
                            copy_tile_row(cp, static_cast<uint32_t>(st), so, tap);
                        }
                    }
                    const uint32_t f_so = *reinterpret_cast<const volatile uint32_t*>(l1_state_out + 2044u);
                    asm volatile("addi zero, %0, 0" :: "r"(f_so) : "memory");
                    noc_async_write_page(cs_tile_off + td, s_cs, l1_state_out);
                    noc_async_writes_flushed();
                }
            }
            noc_async_write_barrier();
            return;
        }

        for (uint32_t td = start_td; td < end_td; ++td) {
            if (pos0 != 0u) {
                noc_async_read_page(cs_tile_off + td, s_cs, l1_state);
            } else {
                zero_tile(l1_state);
            }
            cb_reserve_back(cb_cw, 4);
            uint32_t l_cw = get_write_ptr(cb_cw);
            for (uint32_t tap = 0u; tap < 4u; ++tap) {
                noc_async_read_page(tap * conv_tiles + td, s_cw, l_cw + (tap << 11));
            }
            for (uint32_t tm = 0u; tm < mt_rt; ++tm) {
                noc_async_read_page(raw_tile_off + tm * conv_tiles + td, s_raw, l1_cur + (tm << 11));
            }
            noc_async_read_barrier();
            cb_push_back(cb_cw, 4);

            const uint16_t* sp = reinterpret_cast<const uint16_t*>(l1_state);
            for (uint32_t tm = 0u; tm < mt_rt; ++tm) {
                const uint16_t* cp = reinterpret_cast<const uint16_t*>(l1_cur + (tm << 11));
                const uint16_t* pp = (tm > 0u) ? reinterpret_cast<const uint16_t*>(l1_cur + ((tm - 1u) << 11)) : sp;
                cb_reserve_back(cb_tap, 4);
                uint32_t l_tap = get_write_ptr(cb_tap);
                if (!is_tree && ((tm + 1u) << 5) <= m_tokens) {
                    const uint32_t* c32 = reinterpret_cast<const uint32_t*>(cp);
                    uint32_t* d3 = reinterpret_cast<uint32_t*>(l_tap + (3u << 11));
                    for (uint32_t i = 0u; i < 512u; ++i) {
                        d3[i] = c32[i];
                    }
                    uint16_t* dp0 = reinterpret_cast<uint16_t*>(l_tap);
                    uint16_t* dp1 = reinterpret_cast<uint16_t*>(l_tap + (1u << 11));
                    uint16_t* dp2 = reinterpret_cast<uint16_t*>(l_tap + (2u << 11));
                    uint32_t pr0 = (tm == 0u) ? 0u : 29u;
                    uint32_t pr1 = (tm == 0u) ? 1u : 30u;
                    uint32_t pr2 = (tm == 0u) ? 2u : 31u;
                    copy_tile_row(pp, pr0, dp0, 0u);
                    copy_tile_row(pp, pr1, dp0, 1u);
                    copy_tile_row(pp, pr2, dp0, 2u);
                    copy_tile_row(pp, pr1, dp1, 0u);
                    copy_tile_row(pp, pr2, dp1, 1u);
                    copy_tile_row(cp, 0u, dp1, 2u);
                    copy_tile_row(pp, pr2, dp2, 0u);
                    copy_tile_row(cp, 0u, dp2, 1u);
                    copy_tile_row(cp, 1u, dp2, 2u);
                    for (uint32_t r = 3u; r < 32u; ++r) {
                        copy_tile_row(cp, r - 3u, dp0, r);
                        copy_tile_row(cp, r - 2u, dp1, r);
                        copy_tile_row(cp, r - 1u, dp2, r);
                    }
                } else {
                    for (uint32_t r = 0u; r < 32u; ++r) {
                        uint32_t t = (tm << 5) + r;
                        if (t >= m_tokens) {
                            for (uint32_t tap = 0u; tap < 4u; ++tap) {
                                zero_tile_row(reinterpret_cast<uint16_t*>(l_tap + (tap << 11)), r);
                            }
                            continue;
                        }
                        if (is_tree) {
                            for (uint32_t tap = 0u; tap < 4u; ++tap) {
                                uint16_t* dp = reinterpret_cast<uint16_t*>(l_tap + (tap << 11));
                                int32_t nid = tree_tab[t][tap];
                                if (nid >= 0) {
                                    copy_tile_row(cp, static_cast<uint32_t>(nid), dp, r);
                                } else {
                                    int32_t hs = 3 + nid;
                                    if (hs >= 0 && hs < 3) {
                                        copy_tile_row(sp, static_cast<uint32_t>(hs), dp, r);
                                    } else {
                                        zero_tile_row(dp, r);
                                    }
                                }
                            }
                        } else {
                            for (uint32_t tap = 0u; tap < 4u; ++tap) {
                                uint16_t* dp = reinterpret_cast<uint16_t*>(l_tap + (tap << 11));
                                int32_t st = static_cast<int32_t>(t) - 3 + static_cast<int32_t>(tap);
                                if (st < 0) {
                                    copy_tile_row(sp, static_cast<uint32_t>(st + 3), dp, r);
                                } else if (static_cast<uint32_t>(st) < (tm << 5)) {
                                    copy_tile_row(pp, static_cast<uint32_t>(st) & 31u, dp, r);
                                } else {
                                    copy_tile_row(cp, static_cast<uint32_t>(st) & 31u, dp, r);
                                }
                            }
                        }
                    }
                }
                const uint32_t f_tap2 = *reinterpret_cast<const volatile uint32_t*>(l_tap + (2u << 11) + 2044u);
                const uint32_t f_tap3 = *reinterpret_cast<const volatile uint32_t*>(l_tap + (3u << 11) + 2044u);
                asm volatile("addi zero, %0, 0" :: "r"(f_tap2 ^ f_tap3) : "memory");
                cb_push_back(cb_tap, 4);

                if (save_cs != 0u && tm + 1u == mt_rt) {
                    uint16_t* so = reinterpret_cast<uint16_t*>(l1_state_out);
                    for (uint32_t tap = 0u; tap < 3u; ++tap) {
                        int32_t st = static_cast<int32_t>(m_tokens) - 3 + static_cast<int32_t>(tap);
                        if (st < 0) {
                            copy_tile_row(sp, static_cast<uint32_t>(st + 3), so, tap);
                        } else if (static_cast<uint32_t>(st) < (tm << 5)) {
                            copy_tile_row(pp, static_cast<uint32_t>(st) & 31u, so, tap);
                        } else {
                            copy_tile_row(cp, static_cast<uint32_t>(st) & 31u, so, tap);
                        }
                    }
                    const uint32_t f_so = *reinterpret_cast<const volatile uint32_t*>(l1_state_out + 2044u);
                    asm volatile("addi zero, %0, 0" :: "r"(f_so) : "memory");
                    noc_async_write_page(cs_tile_off + td, s_cs, l1_state_out);
                    noc_async_writes_flushed();
                }
            }
        }
        noc_async_write_barrier();
    } else if constexpr (STAGE == 1u) {
        constexpr auto s_ctrl_args = TensorAccessorArgs<(STAGE - 1u) + (TREE_MODE - TREE_MODE) + 2u>();
        constexpr auto s_qkv_args = TensorAccessorArgs<s_ctrl_args.next_compile_time_args_offset()>();
        constexpr auto s_z_args = TensorAccessorArgs<s_qkv_args.next_compile_time_args_offset()>();
        constexpr auto s_a_args = TensorAccessorArgs<s_z_args.next_compile_time_args_offset()>();
        constexpr auto s_b_args = TensorAccessorArgs<s_a_args.next_compile_time_args_offset()>();
        constexpr auto s_sa_args = TensorAccessorArgs<s_b_args.next_compile_time_args_offset()>();
        constexpr auto s_sdt_args = TensorAccessorArgs<s_sa_args.next_compile_time_args_offset()>();
        constexpr auto s_sn_args = TensorAccessorArgs<s_sdt_args.next_compile_time_args_offset()>();
        constexpr auto s_ss_args = TensorAccessorArgs<s_sn_args.next_compile_time_args_offset()>();
        constexpr auto s_ts_args = TensorAccessorArgs<s_ss_args.next_compile_time_args_offset()>();

        {
            if constexpr (TREE_MODE == 4u) {
                constexpr uint32_t GDN_PACK_PAGE_BYTES = 3456u;
                constexpr auto s_mtbl_args = TensorAccessorArgs<(TREE_MODE - 4u) + s_ts_args.next_compile_time_args_offset()>();
                constexpr auto s_pack_args = TensorAccessorArgs<s_mtbl_args.next_compile_time_args_offset()>();
                constexpr auto s_cs_args = TensorAccessorArgs<s_pack_args.next_compile_time_args_offset()>();
                constexpr uint32_t PAIR_MODE = get_compile_time_arg_val(s_cs_args.next_compile_time_args_offset());
                uint32_t n_lanes = get_common_arg_val<uint32_t>(16);
                if (n_lanes == 0u) {
                    n_lanes = 1u;
                }
                const uint32_t gx = get_common_arg_val<uint32_t>(18);
                const uint32_t lx = get_absolute_logical_x();
                const uint32_t ly = get_absolute_logical_y();
                const uint32_t ci = ly * gx + lx;
                if (ci >= (n_lanes << 5)) {
                    return;
                }
                const uint32_t lane = ci >> 5;
                const uint32_t vh = ci & 31u;
                const uint32_t kh = vh & 15u;
                const uint32_t h_base = vh * 16u;

                const uint32_t ctrl_addr = get_common_arg_val<uint32_t>(0);
                const uint32_t qkv_addr = get_common_arg_val<uint32_t>(1);
                const uint32_t z_addr = get_common_arg_val<uint32_t>(2);
                const uint32_t a_addr = get_common_arg_val<uint32_t>(3);
                const uint32_t b_addr = get_common_arg_val<uint32_t>(4);
                const uint32_t mtbl_addr = get_common_arg_val<uint32_t>(8);
                const uint32_t pack_addr = get_common_arg_val<uint32_t>(9);
                const uint32_t m_tokens_rt = get_common_arg_val<uint32_t>(10);
                const uint32_t sync_l1_addr = get_common_arg_val<uint32_t>(11);
                const uint32_t ssm_tile_off = get_common_arg_val<uint32_t>(12);
                const uint32_t a_tile_off = get_common_arg_val<uint32_t>(13);
                const uint32_t cs_tile_off = get_common_arg_val<uint32_t>(14);
                const uint32_t raw_tile_off = get_common_arg_val<uint32_t>(15);
                const uint32_t sem_conv_id = get_common_arg_val<uint32_t>(17);
                uint32_t px_lut[4];
                uint32_t py_lut[4];
                for (uint32_t i = 0u; i < 4u; ++i) {
                    px_lut[i] = get_common_arg_val<uint32_t>(19u + i);
                    py_lut[i] = get_common_arg_val<uint32_t>(23u + i);
                }
                const uint32_t partner_ci = (lane << 5) + (vh ^ 16u);
                const uint32_t partner_x = gdn_lut_byte(px_lut, partner_ci % gx);
                const uint32_t partner_y = gdn_lut_byte(py_lut, partner_ci / gx);
                const uint32_t gdn_gi = ssm_tile_off >> 9;

                const auto s_ctrl = TensorAccessor(s_ctrl_args, ctrl_addr);
                const auto s_qkv = TensorAccessor(s_qkv_args, qkv_addr);
                const auto s_z = TensorAccessor(s_z_args, z_addr);
                const auto s_a = TensorAccessor(s_a_args, a_addr);
                const auto s_b = TensorAccessor(s_b_args, b_addr);
                const auto s_mtbl = TensorAccessor(s_mtbl_args, mtbl_addr);
                const auto s_pack = TensorAccessor(s_pack_args, pack_addr, GDN_PACK_PAGE_BYTES);

                constexpr tt::CBIndex cb_s_lo = tt::CBIndex::c_0;
                constexpr tt::CBIndex cb_k_32 = tt::CBIndex::c_2;
                constexpr tt::CBIndex cb_vnew_t = tt::CBIndex::c_3;
                constexpr tt::CBIndex cb_conv_tap = tt::CBIndex::c_4;
                constexpr tt::CBIndex cb_eg_32 = tt::CBIndex::c_5;
                constexpr tt::CBIndex cb_sn_8 = tt::CBIndex::c_6;
                constexpr tt::CBIndex cb_ones_32 = tt::CBIndex::c_7;
                constexpr tt::CBIndex cb_invd_32 = tt::CBIndex::c_8;
                constexpr tt::CBIndex cb_conv_w = tt::CBIndex::c_9;
                constexpr tt::CBIndex cb_z_8 = tt::CBIndex::c_10;
                constexpr tt::CBIndex cb_ctrl = tt::CBIndex::c_11;
                constexpr tt::CBIndex cb_scal_8 = tt::CBIndex::c_12;
                constexpr tt::CBIndex cb_rd_scr = tt::CBIndex::c_13;
                constexpr tt::CBIndex cb_k_to_rd = tt::CBIndex::c_17;
                constexpr tt::CBIndex cb_vnew_to_rd = tt::CBIndex::c_18;
                constexpr tt::CBIndex cb_row_mask = tt::CBIndex::c_30;

                const uint32_t l1_ctrl = get_write_ptr(cb_ctrl);
                const uint32_t scr = get_write_ptr(cb_rd_scr);
                const uint32_t l1_mtbl = scr;
                const uint32_t l1_pack = scr + 4096u;
                const uint32_t l1_a = scr + 7552u;
                const uint32_t l1_b = (PAIR_MODE == 2u) ? (scr + 9600u) : ((PAIR_MODE == 1u) ? (scr + 8064u) : (scr + 7808u));
                const uint32_t l1_z_raw = (PAIR_MODE == 2u) ? (scr + 11648u) : ((PAIR_MODE == 1u) ? (scr + 8576u) : (scr + 8064u));
                const uint32_t l1_raw = (PAIR_MODE == 2u) ? (scr + 19840u) : ((PAIR_MODE == 1u) ? (scr + 12672u) : (scr + 10112u));
                const uint32_t l1_cs_in = (PAIR_MODE == 2u) ? (scr + 44416u) : ((PAIR_MODE == 1u) ? (scr + 24960u) : (scr + 16256u));

                const uint32_t ab_face_off = (vh >= 16u) ? 512u : 0u;
                const uint64_t ctrl_noc0 = s_ctrl.get_noc_addr(0u);
                noc_async_read_one_packet(ctrl_noc0, l1_ctrl, 64u);
                if constexpr (PAIR_MODE == 2u) {
                    noc_async_read_one_packet(ctrl_noc0 + 16384u, l1_ctrl + 64u, 192u);
                    noc_async_read_one_packet(ctrl_noc0 + 32768u, l1_ctrl + 256u, 128u);
                    noc_async_read_one_packet(ctrl_noc0 + 33280u, l1_ctrl + 384u, 64u);
                    noc_async_read_one_packet(s_mtbl.get_noc_addr(0u), l1_mtbl, 576u);
                } else if constexpr (PAIR_MODE == 1u) {
                    noc_async_read_one_packet(ctrl_noc0 + 16384u, l1_ctrl + 64u, 128u);
                    noc_async_read_one_packet(ctrl_noc0 + 33280u, l1_ctrl + 192u, 64u);
                    noc_async_read_one_packet(s_mtbl.get_noc_addr(0u), l1_mtbl, 320u);
                } else {
                    noc_async_read_one_packet(ctrl_noc0 + 16384u, l1_ctrl + 64u, 64u);
                    noc_async_read_one_packet(ctrl_noc0 + 33280u, l1_ctrl + 128u, 64u);
                    noc_async_read_one_packet(s_mtbl.get_noc_addr(0u), l1_mtbl, 128u);
                }
                noc_async_read_one_packet(s_pack.get_noc_addr((gdn_gi << 5) + vh), l1_pack, GDN_PACK_PAGE_BYTES);
                noc_async_read_barrier();
                invalidate_l1_cache();

                const BhCtrlHeaderLocal* hdr = reinterpret_cast<const BhCtrlHeaderLocal*>(l1_ctrl);
                uint32_t m_valid = hdr->m_tokens;
                if (m_valid > m_tokens_rt) {
                    m_valid = m_tokens_rt;
                }
                uint32_t n_units_v = 1u;
                if constexpr (PAIR_MODE == 2u) {
                    if (m_valid == 0u) {
                        m_valid = 1u;
                    }
                    if (m_valid > 32u) {
                        m_valid = 32u;
                    }
                    n_units_v = hdr->pos0;
                    if (n_units_v == 0u) {
                        n_units_v = 1u;
                    }
                    if (n_units_v > 16u) {
                        n_units_v = 16u;
                    }
                } else if constexpr (PAIR_MODE == 1u) {
                    if (m_valid < 2u) {
                        m_valid = 2u;
                    }
                    if (m_valid > 16u) {
                        m_valid = 16u;
                    }
                    m_valid &= ~1u;
                    n_units_v = m_valid >> 1;
                } else {
                    if (m_valid == 0u) {
                        m_valid = 1u;
                    }
                    if (m_valid > 8u) {
                        m_valid = 8u;
                    }
                    n_units_v = m_valid;
                }
                const uint32_t n_units = n_units_v;
                const uint32_t base = n_units / n_lanes;
                const uint32_t rem = n_units % n_lanes;
                const uint32_t u_start = lane * base + ((lane < rem) ? lane : rem);
                const uint32_t u_cnt = base + ((lane < rem) ? 1u : 0u);

                const int32_t* pos_p = reinterpret_cast<const int32_t*>(l1_ctrl + 96u);
                const int32_t* par_p = reinterpret_cast<const int32_t*>(l1_ctrl + 288u);
                const uint32_t* seq_p = reinterpret_cast<const uint32_t*>(l1_ctrl + ((PAIR_MODE == 2u) ? 416u : ((PAIR_MODE == 1u) ? 224u : 160u)));
                const BhMultiSeqTable* tbl = reinterpret_cast<const BhMultiSeqTable*>(l1_mtbl);

                uint32_t my_off[8];
                uint32_t my_k[8];
                uint32_t k_pack = 0u;
                for (uint32_t li = 0u; li < u_cnt; ++li) {
                    const uint32_t ui = u_start + li;
                    if constexpr (PAIR_MODE == 2u) {
                        uint32_t pk = static_cast<uint32_t>(par_p[ui]);
                        my_off[li] = (pk >> 8) & 0xFFu;
                        uint32_t ku = pk & 0xFFu;
                        if (ku == 0u) {
                            ku = 1u;
                        }
                        if (ku > 4u) {
                            ku = 4u;
                        }
                        my_k[li] = ku;
                        k_pack |= (ku << (li << 2));
                    } else if constexpr (PAIR_MODE == 1u) {
                        my_off[li] = ui << 1;
                        my_k[li] = 2u;
                    } else {
                        my_off[li] = ui;
                        my_k[li] = 1u;
                    }
                }
                const uint32_t r_start = (PAIR_MODE == 1u) ? (u_start << 1) : u_start;
                const uint32_t r_cnt = (PAIR_MODE == 1u) ? (u_cnt << 1) : u_cnt;

                volatile uint32_t* sp = reinterpret_cast<volatile uint32_t*>(sync_l1_addr);
                sp[1] = k_pack;
                sp[16] = 0u;
                sp[32] = 0u;
                sp[48] = 0u;
                { const uint32_t _f = sp[48]; asm volatile("addi zero, %0, 0" :: "r"(_f) : "memory"); }
                asm volatile("fence rw, rw" ::: "memory");
                sp[0] = 0x80000000u | u_cnt;
                { const uint32_t _f = sp[0]; asm volatile("addi zero, %0, 0" :: "r"(_f) : "memory"); }
                do {
                    invalidate_l1_cache();
                    asm volatile("fence" ::: "memory");
                } while (sp[16] == 0u || sp[32] == 0u || sp[48] == 0u);
                asm volatile("fence rw, rw" ::: "memory");
                sp[0] = 0u;
                sp[1] = 0u;
                sp[16] = 0u;
                sp[32] = 0u;
                sp[48] = 0u;
                { const uint32_t _f = sp[48]; asm volatile("addi zero, %0, 0" :: "r"(_f) : "memory"); }

                if (u_cnt == 0u) {
                    return;
                }

                const uint32_t s_base = ssm_tile_off + h_base;
                const uint32_t l1_cs_out = l1_cs_in + u_cnt * 3072u;
                const uint32_t l1_cs_out_d = l1_cs_out + u_cnt * 3072u;
                int32_t my_pos[8];
                uint32_t my_ssm_in[8];
                uint32_t my_conv_slot[8][4];
                for (uint32_t li = 0u; li < u_cnt; ++li) {
                    const uint32_t ui = u_start + li;
                    uint32_t seq = (ui < 8u) ? (seq_p[ui] & 15u) : 0u;
                    if constexpr (PAIR_MODE == 2u) {
                        uint32_t pk_s = static_cast<uint32_t>(par_p[ui]);
                        if ((pk_s >> 16) != 0u || ui >= 8u) {
                            seq = (pk_s >> 16) & 15u;
                        }
                    }
                    my_pos[li] = pos_p[my_off[li]];
                    my_ssm_in[li] = tbl->gdn_ssm_addr[seq];
                    my_conv_slot[li][0] = tbl->gdn_conv_addr[seq];
                    if constexpr (PAIR_MODE == 2u) {
                        my_conv_slot[li][1] = tbl->pad[seq];
                        my_conv_slot[li][2] = tbl->pad[32u + seq];
                        my_conv_slot[li][3] = tbl->pad[64u + seq];
                    } else if constexpr (PAIR_MODE == 1u) {
                        my_conv_slot[li][1] = tbl->pad[seq];
                        my_conv_slot[li][2] = 0u;
                        my_conv_slot[li][3] = 0u;
                    } else {
                        my_conv_slot[li][1] = 0u;
                        my_conv_slot[li][2] = 0u;
                        my_conv_slot[li][3] = 0u;
                    }
                }

                uint32_t tds[12];
                for (uint32_t d = 0u; d < 4u; ++d) {
                    tds[d] = kh * 4u + d;
                    tds[4u + d] = 64u + kh * 4u + d;
                    tds[8u + d] = 128u + vh * 4u + d;
                }

                const uint32_t s_tb = get_tile_size(cb_s_lo);
                const uint32_t bank_rot = (vh + lane * 3u) & 7u;
                cb_reserve_back(cb_s_lo, 8u);
                uint32_t l_slo0 = get_write_ptr(cb_s_lo);
                if (my_pos[0] > 0) {
                    while (!noc_cmd_buf_ready(noc_index, read_cmd_buf)) {
                    }
                    noc_async_read_set_trid(1u);
                    const auto s_ss0 = TensorAccessor(s_ss_args, my_ssm_in[0], s_tb);
                    for (uint32_t j = 0u; j < 8u; ++j) {
                        uint32_t jj = (j + bank_rot) & 7u;
                        noc_async_read_one_packet(s_ss0.get_noc_addr(s_base + jj), l_slo0 + jj * s_tb, s_tb);
                    }
                }

                while (!noc_cmd_buf_ready(noc_index, read_cmd_buf)) {
                }
                noc_async_read_set_trid(2u);
                if constexpr (PAIR_MODE == 2u) {
                    noc_async_read_one_packet(s_a.get_noc_addr(a_tile_off), l1_a, 2048u);
                    noc_async_read_one_packet(s_b.get_noc_addr(0u), l1_b, 2048u);
                    for (uint32_t d = 0u; d < 4u; ++d) {
                        noc_async_read_one_packet(s_z.get_noc_addr(vh * 4u + d), l1_z_raw + (d << 11), 2048u);
                    }
                    for (uint32_t ci = 0u; ci < 12u; ++ci) {
                        noc_async_read_one_packet(s_qkv.get_noc_addr(raw_tile_off + tds[ci]), l1_raw + (ci << 11), 2048u);
                    }
                } else if constexpr (PAIR_MODE == 1u) {
                    noc_async_read_one_packet(s_a.get_noc_addr(a_tile_off) + ab_face_off, l1_a, 512u);
                    noc_async_read_one_packet(s_b.get_noc_addr(0u) + ab_face_off, l1_b, 512u);
                    for (uint32_t d = 0u; d < 4u; ++d) {
                        noc_async_read_one_packet(s_z.get_noc_addr(vh * 4u + d), l1_z_raw + (d << 10), 1024u);
                    }
                    for (uint32_t ci = 0u; ci < 12u; ++ci) {
                        noc_async_read_one_packet(s_qkv.get_noc_addr(raw_tile_off + tds[ci]), l1_raw + (ci << 10), 1024u);
                    }
                } else {
                    noc_async_read_one_packet(s_a.get_noc_addr(a_tile_off) + ab_face_off, l1_a, 256u);
                    noc_async_read_one_packet(s_b.get_noc_addr(0u) + ab_face_off, l1_b, 256u);
                    for (uint32_t d = 0u; d < 4u; ++d) {
                        uint64_t z_noc = s_z.get_noc_addr(vh * 4u + d);
                        noc_async_read_one_packet(z_noc, l1_z_raw + (d << 9), 256u);
                        noc_async_read_one_packet(z_noc + 512u, l1_z_raw + (d << 9) + 256u, 256u);
                    }
                    for (uint32_t ci = 0u; ci < 12u; ++ci) {
                        uint64_t raw_noc = s_qkv.get_noc_addr(raw_tile_off + tds[ci]);
                        noc_async_read_one_packet(raw_noc, l1_raw + (ci << 9), 256u);
                        noc_async_read_one_packet(raw_noc + 512u, l1_raw + (ci << 9) + 256u, 256u);
                    }
                }
                for (uint32_t li = 0u; li < u_cnt; ++li) {
                    if (my_pos[li] > 0) {
                        const auto s_cs_r = TensorAccessor(s_cs_args, my_conv_slot[li][0], 2048u);
                        uint32_t cs_base_li = l1_cs_in + li * 3072u;
                        for (uint32_t ci = 0u; ci < 12u; ++ci) {
                            uint64_t cs_noc = s_cs_r.get_noc_addr(cs_tile_off + tds[ci]);
                            uint32_t dst_c = cs_base_li + (ci << 8);
                            noc_async_read_one_packet(cs_noc, dst_c, 128u);
                            noc_async_read_one_packet(cs_noc + 512u, dst_c + 128u, 128u);
                        }
                    }
                }

                cb_reserve_back(cb_ones_32, 1u);
                fill_tile_bf16(get_write_ptr(cb_ones_32), 0x3F80u);
                l1_fence_u32(get_write_ptr(cb_ones_32) + 2044u);
                cb_push_back(cb_ones_32, 1u);

                if constexpr (PAIR_MODE == 2u) {
                    while (!noc_cmd_buf_ready(noc_index, read_cmd_buf) ||
                           !ncrisc_noc_read_with_transaction_id_flushed(noc_index, 2u)) {
                    }
                    invalidate_l1_cache();

                    if (vh >= 16u) {
                        uint32_t sem_conv_addr = get_semaphore(sem_conv_id);
                        noc_semaphore_inc(get_noc_addr(partner_x, partner_y, sem_conv_addr), 1u);
                    }

                    uint32_t l_k32_base = get_write_ptr(cb_k_32);
                    uint32_t l_vt_base = get_write_ptr(cb_vnew_t);
                    for (uint32_t j = 0u; j < 8u; ++j) {
                        zero_tile_rows_from(l_k32_base + (j << 11), 1u);
                        zero_tile(l_vt_base + (j << 11));
                    }
                    l1_fence_u32(l_k32_base + (8u << 11) - 4u);
                    l1_fence_u32(l_vt_base + (8u << 11) - 4u);

                    cb_reserve_back(cb_invd_32, 1u);
                    fill_tile_bf16(get_write_ptr(cb_invd_32), 0x3C00u);
                    l1_fence_u32(get_write_ptr(cb_invd_32) + 2044u);
                    cb_push_back(cb_invd_32, 1u);

                    cb_reserve_back(cb_sn_8, 4u);
                    uint32_t l_sn8 = get_write_ptr(cb_sn_8);
                    for (uint32_t d = 0u; d < 4u; ++d) {
                        broadcast_row0_64_to_tile8_rows(l1_pack + 64u + (d << 6), l_sn8 + (d << 9), 8u, false);
                    }
                    l1_fence_u32(l_sn8 + (4u << 9) - 4u);
                    cb_push_back(cb_sn_8, 4u);

                    float ssm_a_vh;
                    float ssm_dt_vh;
                    __builtin_memcpy(&ssm_a_vh, reinterpret_cast<const uint32_t*>(l1_pack), 4);
                    __builtin_memcpy(&ssm_dt_vh, reinterpret_cast<const uint32_t*>(l1_pack + 4u), 4);
                    const uint16_t* ap = reinterpret_cast<const uint16_t*>(l1_a);
                    const uint16_t* bp = reinterpret_cast<const uint16_t*>(l1_b);

                    bool slo0_pushed = false;
                    uint32_t u_pos = 0u;
                    while (u_pos < u_cnt) {
                        uint32_t mb_u0 = u_pos;
                        uint32_t mb_r = 0u;
                        while (u_pos < u_cnt && mb_r + my_k[u_pos] <= 8u) {
                            mb_r += my_k[u_pos];
                            ++u_pos;
                        }
                        uint32_t mb_u1 = u_pos;

                        for (uint32_t pair = 0u; pair < 6u; ++pair) {
                            cb_reserve_back(cb_conv_w, 8u);
                            uint32_t l_cw_dst = get_write_ptr(cb_conv_w);
                            for (uint32_t sub_c = 0u; sub_c < 2u; ++sub_c) {
                                uint32_t ci = (pair << 1) + sub_c;
                                uint32_t cw_src_base = l1_pack + 320u + (ci << 8);
                                uint32_t cw_dst_base = l_cw_dst + (sub_c << 11);
                                for (uint32_t tap = 0u; tap < 4u; ++tap) {
                                    broadcast_row0_64_to_tile8_rows(cw_src_base + (tap << 6), cw_dst_base + (tap << 9), mb_r, true);
                                }
                            }
                            l1_fence_u32(l_cw_dst + (8u << 9) - 4u);
                            cb_push_back(cb_conv_w, 8u);

                            cb_reserve_back(cb_conv_tap, 8u);
                            uint32_t l_tap_base = get_write_ptr(cb_conv_tap);
                            for (uint32_t tap = 0u; tap < 8u; ++tap) {
                                zero_tile8(l_tap_base + (tap << 9));
                            }
                            for (uint32_t sub_c = 0u; sub_c < 2u; ++sub_c) {
                                uint32_t ci = (pair << 1) + sub_c;
                                uint32_t l_tap = l_tap_base + (sub_c << 11);
                                uint32_t raw_ci = l1_raw + (ci << 11);
                                uint32_t loc_base = 0u;
                                for (uint32_t li = mb_u0; li < mb_u1; ++li) {
                                    uint32_t ku = my_k[li];
                                    uint32_t r0 = my_off[li];
                                    bool has_hist = (my_pos[li] > 0);
                                    uint32_t csi = l1_cs_in + li * 3072u + (ci << 8);
                                    for (uint32_t st = 0u; st < ku; ++st) {
                                        uint32_t loc = loc_base + st;
                                        uint32_t cso = l1_cs_out + ((li << 2) + st) * 3072u + (ci << 8);
                                        for (uint32_t tp = 0u; tp < 4u; ++tp) {
                                            int32_t hidx = static_cast<int32_t>(st + tp);
                                            if (hidx < 3) {
                                                if (has_hist) {
                                                    copy_cs256_row_to_tile8(csi, static_cast<uint32_t>(hidx), l_tap + (tp << 9), loc);
                                                } else {
                                                    zero_tile8_row(l_tap + (tp << 9), loc);
                                                }
                                            } else {
                                                copy_tile32_row_to_tile8(raw_ci, r0 + static_cast<uint32_t>(hidx - 3), l_tap + (tp << 9), loc);
                                            }
                                        }
                                        for (uint32_t tp = 0u; tp < 3u; ++tp) {
                                            int32_t hidx = static_cast<int32_t>(st + 1u + tp);
                                            if (hidx < 3) {
                                                if (has_hist) {
                                                    copy_cs256_row_to_cs256(csi, static_cast<uint32_t>(hidx), cso, tp);
                                                } else {
                                                    zero_cs256_row(cso, tp);
                                                }
                                            } else {
                                                copy_tile32_row_to_cs256(raw_ci, r0 + static_cast<uint32_t>(hidx - 3), cso, tp);
                                            }
                                        }
                                        zero_cs256_row(cso, 3u);
                                    }
                                    loc_base += ku;
                                }
                            }
                            l1_fence_u32(l_tap_base + (8u << 9) - 4u);
                            cb_push_back(cb_conv_tap, 8u);
                        }

                        uint16_t b_bf_arr[8];
                        uint16_t eg_bf_arr[8];
                        uint16_t beg_bf_arr[8];
                        uint32_t mb_rows[8];
                        uint32_t loc_fill = 0u;
                        for (uint32_t li = mb_u0; li < mb_u1; ++li) {
                            for (uint32_t st = 0u; st < my_k[li]; ++st) {
                                uint32_t r = my_off[li] + st;
                                mb_rows[loc_fill] = r;
                                uint32_t off = tile_elem_off(r, vh);
                                float a_v = bf16_to_f32(ap[off]);
                                float b_raw = bf16_to_f32(bp[off]);
                                float g_v = ssm_a_vh * fast_softplus_f32(a_v + ssm_dt_vh);
                                float b_v = fast_sigmoid_f32(b_raw);
                                float eg_v = fast_exp_f32(g_v);
                                b_bf_arr[loc_fill] = f32_to_bf16(b_v);
                                eg_bf_arr[loc_fill] = f32_to_bf16(eg_v);
                                beg_bf_arr[loc_fill] = f32_to_bf16(b_v * eg_v);
                                ++loc_fill;
                            }
                        }

                        cb_reserve_back(cb_scal_8, 3u);
                        uint32_t l_sc8 = get_write_ptr(cb_scal_8);
                        for (uint32_t k = 0u; k < 3u; ++k) {
                            zero_tile8(l_sc8 + (k << 9));
                        }
                        for (uint32_t loc = 0u; loc < mb_r; ++loc) {
                            fill_tile8_row(l_sc8, loc, b_bf_arr[loc]);
                            fill_tile8_row(l_sc8 + 512u, loc, eg_bf_arr[loc]);
                            fill_tile8_row(l_sc8 + 1024u, loc, beg_bf_arr[loc]);
                        }
                        l1_fence_u32(l_sc8 + 1532u);
                        cb_push_back(cb_scal_8, 3u);

                        cb_reserve_back(cb_row_mask, mb_r);
                        uint32_t l_rm = get_write_ptr(cb_row_mask);
                        for (uint32_t loc = 0u; loc < mb_r; ++loc) {
                            uint32_t t_rm = l_rm + (loc << 9);
                            zero_tile8(t_rm);
                            fill_tile8_row(t_rm, loc, 0x3F80u);
                        }
                        l1_fence_u32(l_rm + (mb_r << 9) - 4u);
                        cb_push_back(cb_row_mask, mb_r);

                        if (!slo0_pushed) {
                            if (my_pos[0] > 0) {
                                while (!noc_cmd_buf_ready(noc_index, read_cmd_buf) ||
                                       !ncrisc_noc_read_with_transaction_id_flushed(noc_index, 1u)) {
                                }
                            } else {
                                for (uint32_t j = 0u; j < 8u; ++j) {
                                    zero_tile_bytes(l_slo0 + j * s_tb, s_tb);
                                }
                                l1_fence_u32(l_slo0 + 8u * s_tb - 4u);
                            }
                            cb_push_back(cb_s_lo, 8u);
                            if (u_cnt > 1u) {
                                cb_reserve_back(cb_s_lo, 8u);
                                uint32_t l_slo1 = get_write_ptr(cb_s_lo);
                                if (my_pos[1] > 0) {
                                    while (!noc_cmd_buf_ready(noc_index, read_cmd_buf)) {
                                    }
                                    noc_async_read_set_trid(1u);
                                    const auto s_ss1 = TensorAccessor(s_ss_args, my_ssm_in[1], s_tb);
                                    for (uint32_t j = 0u; j < 8u; ++j) {
                                        noc_async_read_one_packet(s_ss1.get_noc_addr(s_base + j), l_slo1 + j * s_tb, s_tb);
                                    }
                                }
                            }
                            slo0_pushed = true;
                        }

                        cb_reserve_back(cb_z_8, 4u);
                        uint32_t l_z8 = get_write_ptr(cb_z_8);
                        for (uint32_t d = 0u; d < 4u; ++d) {
                            uint32_t zd = l_z8 + (d << 9);
                            zero_tile8(zd);
                            for (uint32_t zl = 0u; zl < mb_r; ++zl) {
                                copy_tile32_row_to_tile8(l1_z_raw + (d << 11), mb_rows[zl], zd, zl);
                            }
                        }
                        l1_fence_u32(l_z8 + (4u << 9) - 4u);
                        cb_push_back(cb_z_8, 4u);

                        cb_wait_front(cb_k_to_rd, 4u);
                        invalidate_l1_cache();
                        const uint32_t l_k8 = get_read_ptr(cb_k_to_rd);

                        uint32_t loc = 0u;
                        for (uint32_t li = mb_u0; li < mb_u1; ++li) {
                            uint32_t ku = my_k[li];
                            for (uint32_t st = 0u; st < ku; ++st, ++loc) {
                                cb_reserve_back(cb_k_32, 4u);
                                uint32_t l_k32 = get_write_ptr(cb_k_32);
                                for (uint32_t d = 0u; d < 4u; ++d) {
                                    copy_tile8_row_to_tile32_row0(l_k8 + (d << 9), loc, l_k32 + (d << 11));
                                }
                                l1_fence_u32(l_k32 + (3u << 11) + 540u);
                                cb_push_back(cb_k_32, 4u);

                                cb_reserve_back(cb_eg_32, 1u);
                                uint32_t l_eg32 = get_write_ptr(cb_eg_32);
                                fill_tile_bf16(l_eg32, eg_bf_arr[loc]);
                                l1_fence_u32(l_eg32 + 2044u);
                                cb_push_back(cb_eg_32, 1u);

                                cb_wait_front(cb_vnew_to_rd, 4u);
                                invalidate_l1_cache();
                                const uint32_t l_v8 = get_read_ptr(cb_vnew_to_rd);
                                cb_reserve_back(cb_vnew_t, 4u);
                                uint32_t l_vt = get_write_ptr(cb_vnew_t);
                                for (uint32_t d = 0u; d < 4u; ++d) {
                                    scatter_tile8_row_to_tile32_col0(l_v8 + (d << 9), loc, l_vt + (d << 11));
                                }
                                l1_fence_u32(l_vt + (3u << 11) + 1504u);
                                cb_pop_front(cb_vnew_to_rd, 4u);
                                cb_push_back(cb_vnew_t, 4u);

                                if (st + 1u == ku && li + 1u < u_cnt) {
                                    uint32_t l_slo_n = get_write_ptr(cb_s_lo);
                                    if (my_pos[li + 1u] > 0) {
                                        while (!noc_cmd_buf_ready(noc_index, read_cmd_buf) ||
                                               !ncrisc_noc_read_with_transaction_id_flushed(noc_index, 1u)) {
                                        }
                                    } else {
                                        for (uint32_t j = 0u; j < 8u; ++j) {
                                            zero_tile_bytes(l_slo_n + j * s_tb, s_tb);
                                        }
                                        l1_fence_u32(l_slo_n + 8u * s_tb - 4u);
                                    }
                                    cb_push_back(cb_s_lo, 8u);
                                    if (li + 2u < u_cnt) {
                                        cb_reserve_back(cb_s_lo, 8u);
                                        uint32_t l_slo_n2 = get_write_ptr(cb_s_lo);
                                        if (my_pos[li + 2u] > 0) {
                                            while (!noc_cmd_buf_ready(noc_index, read_cmd_buf)) {
                                            }
                                            noc_async_read_set_trid(1u);
                                            const auto s_ss_n2 = TensorAccessor(s_ss_args, my_ssm_in[li + 2u], s_tb);
                                            for (uint32_t j = 0u; j < 8u; ++j) {
                                                noc_async_read_one_packet(s_ss_n2.get_noc_addr(s_base + j), l_slo_n2 + j * s_tb, s_tb);
                                            }
                                        }
                                    }
                                }
                            }
                        }
                        cb_pop_front(cb_k_to_rd, 4u);
                    }

                    l1_fence_u32(l1_cs_out + (u_cnt << 2) * 3072u - 4u);
                    for (uint32_t li = 0u; li < u_cnt; ++li) {
                        for (uint32_t st = 0u; st < my_k[li]; ++st) {
                            const auto s_cs_st = TensorAccessor(s_cs_args, my_conv_slot[li][st], 2048u);
                            uint32_t cs_base_st = l1_cs_out + ((li << 2) + st) * 3072u;
                            for (uint32_t ci = 8u; ci < 12u; ++ci) {
                                uint64_t cs_noc = s_cs_st.get_noc_addr(cs_tile_off + tds[ci]);
                                uint32_t src_c = cs_base_st + (ci << 8);
                                noc_async_write_one_packet(src_c, cs_noc, 128u);
                                noc_async_write_one_packet(src_c + 128u, cs_noc + 512u, 128u);
                            }
                        }
                    }

                    noc_async_read_barrier();
                    while (!noc_cmd_buf_ready(noc_index, read_cmd_buf)) {
                    }
                    noc_async_read_set_trid(0u);

                    if (vh < 16u) {
                        volatile tt_l1_ptr uint32_t* sem_conv_ptr = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(sem_conv_id));
                        noc_semaphore_wait(sem_conv_ptr, 1u);
                        noc_semaphore_set(sem_conv_ptr, 0u);
                        for (uint32_t li = 0u; li < u_cnt; ++li) {
                            for (uint32_t st = 0u; st < my_k[li]; ++st) {
                                const auto s_cs_st = TensorAccessor(s_cs_args, my_conv_slot[li][st], 2048u);
                                uint32_t cs_base_st = l1_cs_out + ((li << 2) + st) * 3072u;
                                for (uint32_t ci = 0u; ci < 8u; ++ci) {
                                    uint64_t cs_noc = s_cs_st.get_noc_addr(cs_tile_off + tds[ci]);
                                    uint32_t src_c = cs_base_st + (ci << 8);
                                    noc_async_write_one_packet(src_c, cs_noc, 128u);
                                    noc_async_write_one_packet(src_c + 128u, cs_noc + 512u, 128u);
                                }
                            }
                        }
                    }
                    noc_async_write_barrier();
                    noc_async_atomic_barrier();
                    return;
                }

                cb_reserve_back(cb_conv_w, 8u);
                {
                    uint32_t l_cw_dst = get_write_ptr(cb_conv_w);
                    for (uint32_t sub = 0u; sub < 2u; ++sub) {
                        uint32_t cw_src_base = l1_pack + 320u + (sub << 8);
                        uint32_t cw_dst_base = l_cw_dst + (sub << 11);
                        for (uint32_t tap = 0u; tap < 4u; ++tap) {
                            broadcast_row0_64_to_tile8_rows(cw_src_base + (tap << 6), cw_dst_base + (tap << 9), r_cnt, true);
                        }
                    }
                    l1_fence_u32(l_cw_dst + (8u << 9) - 4u);
                }
                cb_push_back(cb_conv_w, 8u);

                {
                    uint32_t l_k32_base = get_write_ptr(cb_k_32);
                    uint32_t l_vt_base = get_write_ptr(cb_vnew_t);
                    const uint32_t z_cnt = (r_cnt >= 2u) ? 8u : 4u;
                    for (uint32_t j = 0u; j < z_cnt; ++j) {
                        zero_tile_rows_from(l_k32_base + (j << 11), 1u);
                        zero_tile(l_vt_base + (j << 11));
                    }
                    l1_fence_u32(l_k32_base + (z_cnt << 11) - 4u);
                    l1_fence_u32(l_vt_base + (z_cnt << 11) - 4u);
                }

                cb_reserve_back(cb_invd_32, 1u);
                fill_tile_bf16(get_write_ptr(cb_invd_32), 0x3C00u);
                l1_fence_u32(get_write_ptr(cb_invd_32) + 2044u);
                cb_push_back(cb_invd_32, 1u);

                cb_reserve_back(cb_sn_8, 4u);
                {
                    uint32_t l_sn8 = get_write_ptr(cb_sn_8);
                    for (uint32_t d = 0u; d < 4u; ++d) {
                        broadcast_row0_64_to_tile8_rows(l1_pack + 64u + (d << 6), l_sn8 + (d << 9), r_cnt, true);
                    }
                    l1_fence_u32(l_sn8 + (4u << 9) - 4u);
                }
                cb_push_back(cb_sn_8, 4u);

                while (!noc_cmd_buf_ready(noc_index, read_cmd_buf) ||
                       !ncrisc_noc_read_with_transaction_id_flushed(noc_index, 2u)) {
                }
                invalidate_l1_cache();

                if (vh >= 16u) {
                    uint32_t sem_conv_addr = get_semaphore(sem_conv_id);
                    noc_semaphore_inc(get_noc_addr(partner_x, partner_y, sem_conv_addr), 1u);
                }

                for (uint32_t pair = 0u; pair < 6u; ++pair) {
                    if (pair > 0u) {
                        cb_reserve_back(cb_conv_w, 8u);
                        uint32_t l_cw_dst = get_write_ptr(cb_conv_w);
                        for (uint32_t sub = 0u; sub < 2u; ++sub) {
                            uint32_t ci = (pair << 1) + sub;
                            uint32_t cw_src_base = l1_pack + 320u + (ci << 8);
                            uint32_t cw_dst_base = l_cw_dst + (sub << 11);
                            for (uint32_t tap = 0u; tap < 4u; ++tap) {
                                broadcast_row0_64_to_tile8_rows(cw_src_base + (tap << 6), cw_dst_base + (tap << 9), r_cnt, false);
                            }
                        }
                        l1_fence_u32(l_cw_dst + (8u << 9) - 4u);
                        cb_push_back(cb_conv_w, 8u);
                    }

                    cb_reserve_back(cb_conv_tap, 8u);
                    uint32_t l_tap_base = get_write_ptr(cb_conv_tap);
                    if (pair == 0u) {
                        for (uint32_t tap = 0u; tap < 8u; ++tap) {
                            zero_tile8(l_tap_base + (tap << 9));
                        }
                    }
                    for (uint32_t sub = 0u; sub < 2u; ++sub) {
                        uint32_t ci = (pair << 1) + sub;
                        uint32_t l_tap = l_tap_base + (sub << 11);
                        if constexpr (PAIR_MODE == 1u) {
                            uint32_t raw_ci = l1_raw + (ci << 10);
                            for (uint32_t li = 0u; li < u_cnt; ++li) {
                                uint32_t loc0 = li << 1;
                                uint32_t loc1 = loc0 + 1u;
                                uint32_t r0 = r_start + loc0;
                                uint32_t r1 = r0 + 1u;
                                uint32_t cso_a = l1_cs_out + li * 3072u + (ci << 8);
                                uint32_t cso_d = l1_cs_out_d + li * 3072u + (ci << 8);
                                if (my_pos[li] > 0) {
                                    uint32_t csi = l1_cs_in + li * 3072u + (ci << 8);
                                    copy_cs256_row_to_tile8(csi, 0u, l_tap, loc0);
                                    copy_cs256_row_to_tile8(csi, 1u, l_tap + 512u, loc0);
                                    copy_cs256_row_to_tile8(csi, 2u, l_tap + 1024u, loc0);
                                    copy_tile16_row_to_tile8(raw_ci, r0, l_tap + 1536u, loc0);
                                    copy_cs256_row_to_cs256(csi, 1u, cso_a, 0u);
                                    copy_cs256_row_to_cs256(csi, 2u, cso_a, 1u);
                                    copy_tile16_row_to_cs256(raw_ci, r0, cso_a, 2u);
                                    zero_cs256_row(cso_a, 3u);

                                    copy_cs256_row_to_tile8(csi, 1u, l_tap, loc1);
                                    copy_cs256_row_to_tile8(csi, 2u, l_tap + 512u, loc1);
                                    copy_tile16_row_to_tile8(raw_ci, r0, l_tap + 1024u, loc1);
                                    copy_tile16_row_to_tile8(raw_ci, r1, l_tap + 1536u, loc1);
                                    copy_cs256_row_to_cs256(csi, 2u, cso_d, 0u);
                                    copy_tile16_row_to_cs256(raw_ci, r0, cso_d, 1u);
                                    copy_tile16_row_to_cs256(raw_ci, r1, cso_d, 2u);
                                    zero_cs256_row(cso_d, 3u);
                                } else {
                                    zero_tile8_row(l_tap, loc0);
                                    zero_tile8_row(l_tap + 512u, loc0);
                                    zero_tile8_row(l_tap + 1024u, loc0);
                                    copy_tile16_row_to_tile8(raw_ci, r0, l_tap + 1536u, loc0);
                                    zero_cs256_row(cso_a, 0u);
                                    zero_cs256_row(cso_a, 1u);
                                    copy_tile16_row_to_cs256(raw_ci, r0, cso_a, 2u);
                                    zero_cs256_row(cso_a, 3u);

                                    zero_tile8_row(l_tap, loc1);
                                    zero_tile8_row(l_tap + 512u, loc1);
                                    copy_tile16_row_to_tile8(raw_ci, r0, l_tap + 1024u, loc1);
                                    copy_tile16_row_to_tile8(raw_ci, r1, l_tap + 1536u, loc1);
                                    zero_cs256_row(cso_d, 0u);
                                    copy_tile16_row_to_cs256(raw_ci, r0, cso_d, 1u);
                                    copy_tile16_row_to_cs256(raw_ci, r1, cso_d, 2u);
                                    zero_cs256_row(cso_d, 3u);
                                }
                            }
                        } else {
                            uint32_t raw_ci = l1_raw + (ci << 9);
                            for (uint32_t li = 0u; li < u_cnt; ++li) {
                                uint32_t r = r_start + li;
                                uint32_t cso = l1_cs_out + li * 3072u + (ci << 8);
                                if (my_pos[li] > 0) {
                                    uint32_t csi = l1_cs_in + li * 3072u + (ci << 8);
                                    copy_cs256_row_to_tile8(csi, 0u, l_tap, li);
                                    copy_cs256_row_to_tile8(csi, 1u, l_tap + 512u, li);
                                    copy_cs256_row_to_tile8(csi, 2u, l_tap + 1024u, li);
                                    copy_tile8_row_to_tile8(raw_ci, r, l_tap + 1536u, li);
                                    copy_cs256_row_to_cs256(csi, 1u, cso, 0u);
                                    copy_cs256_row_to_cs256(csi, 2u, cso, 1u);
                                    copy_tile8_row_to_cs256(raw_ci, r, cso, 2u);
                                    zero_cs256_row(cso, 3u);
                                } else {
                                    zero_tile8_row(l_tap, li);
                                    zero_tile8_row(l_tap + 512u, li);
                                    zero_tile8_row(l_tap + 1024u, li);
                                    copy_tile8_row_to_tile8(raw_ci, r, l_tap + 1536u, li);
                                    zero_cs256_row(cso, 0u);
                                    zero_cs256_row(cso, 1u);
                                    copy_tile8_row_to_cs256(raw_ci, r, cso, 2u);
                                    zero_cs256_row(cso, 3u);
                                }
                            }
                        }
                    }
                    l1_fence_u32(l_tap_base + (8u << 9) - 4u);
                    cb_push_back(cb_conv_tap, 8u);
                }

                uint16_t b_bf_arr[8];
                uint16_t eg_bf_arr[8];
                uint16_t beg_bf_arr[8];
                float ssm_a_vh;
                float ssm_dt_vh;
                __builtin_memcpy(&ssm_a_vh, reinterpret_cast<const uint32_t*>(l1_pack), 4);
                __builtin_memcpy(&ssm_dt_vh, reinterpret_cast<const uint32_t*>(l1_pack + 4u), 4);
                const uint16_t* ap = reinterpret_cast<const uint16_t*>(l1_a);
                const uint16_t* bp = reinterpret_cast<const uint16_t*>(l1_b);
                uint32_t col_in_face = vh & 15u;
                for (uint32_t loc = 0u; loc < r_cnt; ++loc) {
                    uint32_t r = r_start + loc;
                    uint32_t off = (r << 4) + col_in_face;
                    float a_v = bf16_to_f32(ap[off]);
                    float b_raw = bf16_to_f32(bp[off]);
                    float g_v = ssm_a_vh * fast_softplus_f32(a_v + ssm_dt_vh);
                    float b_v = fast_sigmoid_f32(b_raw);
                    float eg_v = fast_exp_f32(g_v);
                    b_bf_arr[loc] = f32_to_bf16(b_v);
                    eg_bf_arr[loc] = f32_to_bf16(eg_v);
                    beg_bf_arr[loc] = f32_to_bf16(b_v * eg_v);
                }

                cb_reserve_back(cb_scal_8, 3u);
                uint32_t l_sc8 = get_write_ptr(cb_scal_8);
                for (uint32_t k = 0u; k < 3u; ++k) {
                    zero_tile8(l_sc8 + (k << 9));
                }
                for (uint32_t loc = 0u; loc < r_cnt; ++loc) {
                    fill_tile8_row(l_sc8, loc, b_bf_arr[loc]);
                    fill_tile8_row(l_sc8 + 512u, loc, eg_bf_arr[loc]);
                    fill_tile8_row(l_sc8 + 1024u, loc, beg_bf_arr[loc]);
                }
                l1_fence_u32(l_sc8 + 1532u);
                cb_push_back(cb_scal_8, 3u);

                cb_reserve_back(cb_row_mask, r_cnt);
                uint32_t l_rm = get_write_ptr(cb_row_mask);
                for (uint32_t loc = 0u; loc < r_cnt; ++loc) {
                    uint32_t t_rm = l_rm + (loc << 9);
                    zero_tile8(t_rm);
                    fill_tile8_row(t_rm, loc, 0x3F80u);
                }
                l1_fence_u32(l_rm + (r_cnt << 9) - 4u);
                cb_push_back(cb_row_mask, r_cnt);

                if (my_pos[0] > 0) {
                    while (!noc_cmd_buf_ready(noc_index, read_cmd_buf) ||
                           !ncrisc_noc_read_with_transaction_id_flushed(noc_index, 1u)) {
                    }
                } else {
                    for (uint32_t j = 0u; j < 8u; ++j) {
                        zero_tile_bytes(l_slo0 + j * s_tb, s_tb);
                    }
                    l1_fence_u32(l_slo0 + 8u * s_tb - 4u);
                }
                cb_push_back(cb_s_lo, 8u);

                if (u_cnt > 1u) {
                    cb_reserve_back(cb_s_lo, 8u);
                    uint32_t l_slo1 = get_write_ptr(cb_s_lo);
                    if (my_pos[1] > 0) {
                        while (!noc_cmd_buf_ready(noc_index, read_cmd_buf)) {
                        }
                        noc_async_read_set_trid(1u);
                        const auto s_ss1 = TensorAccessor(s_ss_args, my_ssm_in[1], s_tb);
                        for (uint32_t j = 0u; j < 8u; ++j) {
                            uint32_t jj = (j + bank_rot) & 7u;
                            noc_async_read_one_packet(s_ss1.get_noc_addr(s_base + jj), l_slo1 + jj * s_tb, s_tb);
                        }
                    }
                }

                uint32_t eg_pushed = 0u;
                const uint32_t eg_pre = (r_cnt >= 2u) ? 2u : r_cnt;
                for (uint32_t e = 0u; e < eg_pre; ++e) {
                    cb_reserve_back(cb_eg_32, 1u);
                    uint32_t l_eg32 = get_write_ptr(cb_eg_32);
                    fill_tile_bf16(l_eg32, eg_bf_arr[e]);
                    l1_fence_u32(l_eg32 + 2044u);
                    cb_push_back(cb_eg_32, 1u);
                    ++eg_pushed;
                }

                cb_reserve_back(cb_z_8, 4u);
                uint32_t l_z8 = get_write_ptr(cb_z_8);
                for (uint32_t d = 0u; d < 4u; ++d) {
                    uint32_t zd = l_z8 + (d << 9);
                    zero_tile8(zd);
                    for (uint32_t zl = 0u; zl < r_cnt; ++zl) {
                        if constexpr (PAIR_MODE != 0u) {
                            copy_tile16_row_to_tile8(l1_z_raw + (d << 10), r_start + zl, zd, zl);
                        } else {
                            copy_tile8_row_to_tile8(l1_z_raw + (d << 9), r_start + zl, zd, zl);
                        }
                    }
                }
                l1_fence_u32(l_z8 + (4u << 9) - 4u);
                cb_push_back(cb_z_8, 4u);

                l1_fence_u32(((PAIR_MODE != 0u) ? l1_cs_out_d : l1_cs_out) + u_cnt * 3072u - 4u);
                for (uint32_t li = 0u; li < u_cnt; ++li) {
                    const auto s_cs_a = TensorAccessor(s_cs_args, my_conv_slot[li][0], 2048u);
                    uint32_t cs_base_a = l1_cs_out + li * 3072u;
                    for (uint32_t ci = 8u; ci < 12u; ++ci) {
                        uint64_t cs_noc = s_cs_a.get_noc_addr(cs_tile_off + tds[ci]);
                        uint32_t src_c = cs_base_a + (ci << 8);
                        noc_async_write_one_packet(src_c, cs_noc, 128u);
                        noc_async_write_one_packet(src_c + 128u, cs_noc + 512u, 128u);
                    }
                    if constexpr (PAIR_MODE == 1u) {
                        const auto s_cs_d = TensorAccessor(s_cs_args, my_conv_slot[li][1], 2048u);
                        uint32_t cs_base_d = l1_cs_out_d + li * 3072u;
                        for (uint32_t ci = 8u; ci < 12u; ++ci) {
                            uint64_t cs_noc = s_cs_d.get_noc_addr(cs_tile_off + tds[ci]);
                            uint32_t src_c = cs_base_d + (ci << 8);
                            noc_async_write_one_packet(src_c, cs_noc, 128u);
                            noc_async_write_one_packet(src_c + 128u, cs_noc + 512u, 128u);
                        }
                    }
                }
                bool conv_lo_sent = (vh >= 16u);
                volatile tt_l1_ptr uint32_t* sem_conv_ptr = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(sem_conv_id));
                if (!conv_lo_sent) {
                    invalidate_l1_cache();
                    if (*sem_conv_ptr >= 1u) {
                        noc_semaphore_set(sem_conv_ptr, 0u);
                        for (uint32_t li = 0u; li < u_cnt; ++li) {
                            const auto s_cs_a = TensorAccessor(s_cs_args, my_conv_slot[li][0], 2048u);
                            uint32_t cs_base_a = l1_cs_out + li * 3072u;
                            for (uint32_t ci = 0u; ci < 8u; ++ci) {
                                uint64_t cs_noc = s_cs_a.get_noc_addr(cs_tile_off + tds[ci]);
                                uint32_t src_c = cs_base_a + (ci << 8);
                                noc_async_write_one_packet(src_c, cs_noc, 128u);
                                noc_async_write_one_packet(src_c + 128u, cs_noc + 512u, 128u);
                            }
                            if constexpr (PAIR_MODE == 1u) {
                                const auto s_cs_d = TensorAccessor(s_cs_args, my_conv_slot[li][1], 2048u);
                                uint32_t cs_base_d = l1_cs_out_d + li * 3072u;
                                for (uint32_t ci = 0u; ci < 8u; ++ci) {
                                    uint64_t cs_noc = s_cs_d.get_noc_addr(cs_tile_off + tds[ci]);
                                    uint32_t src_c = cs_base_d + (ci << 8);
                                    noc_async_write_one_packet(src_c, cs_noc, 128u);
                                    noc_async_write_one_packet(src_c + 128u, cs_noc + 512u, 128u);
                                }
                            }
                        }
                        conv_lo_sent = true;
                    }
                }

                cb_wait_front(cb_k_to_rd, 4u);
                invalidate_l1_cache();
                const uint32_t l_k8 = get_read_ptr(cb_k_to_rd);

                constexpr uint32_t n_sub_steps = (PAIR_MODE != 0u) ? 2u : 1u;
                for (uint32_t li = 0u; li < u_cnt; ++li) {
                    for (uint32_t sub = 0u; sub < n_sub_steps; ++sub) {
                        const uint32_t loc = (PAIR_MODE != 0u) ? ((li << 1) + sub) : li;
                        cb_reserve_back(cb_k_32, 4u);
                        uint32_t l_k32 = get_write_ptr(cb_k_32);
                        for (uint32_t d = 0u; d < 4u; ++d) {
                            copy_tile8_row_to_tile32_row0(l_k8 + (d << 9), loc, l_k32 + (d << 11));
                        }
                        l1_fence_u32(l_k32 + (3u << 11) + 540u);
                        cb_push_back(cb_k_32, 4u);

                        if (eg_pushed <= loc) {
                            cb_reserve_back(cb_eg_32, 1u);
                            uint32_t l_eg32 = get_write_ptr(cb_eg_32);
                            fill_tile_bf16(l_eg32, eg_bf_arr[loc]);
                            l1_fence_u32(l_eg32 + 2044u);
                            cb_push_back(cb_eg_32, 1u);
                            ++eg_pushed;
                        }

                        cb_wait_front(cb_vnew_to_rd, 4u);
                        invalidate_l1_cache();
                        const uint32_t l_v8 = get_read_ptr(cb_vnew_to_rd);
                        cb_reserve_back(cb_vnew_t, 4u);
                        uint32_t l_vt = get_write_ptr(cb_vnew_t);
                        for (uint32_t d = 0u; d < 4u; ++d) {
                            scatter_tile8_row_to_tile32_col0(l_v8 + (d << 9), loc, l_vt + (d << 11));
                        }
                        l1_fence_u32(l_vt + (3u << 11) + 1504u);
                        cb_pop_front(cb_vnew_to_rd, 4u);
                        cb_push_back(cb_vnew_t, 4u);

                        if (sub + 1u == n_sub_steps && li + 1u < u_cnt) {
                            uint32_t l_slo_n = get_write_ptr(cb_s_lo);
                            if (my_pos[li + 1u] > 0) {
                                while (!noc_cmd_buf_ready(noc_index, read_cmd_buf) ||
                                       !ncrisc_noc_read_with_transaction_id_flushed(noc_index, 1u)) {
                                }
                            } else {
                                for (uint32_t j = 0u; j < 8u; ++j) {
                                    zero_tile_bytes(l_slo_n + j * s_tb, s_tb);
                                }
                                l1_fence_u32(l_slo_n + 8u * s_tb - 4u);
                            }
                            cb_push_back(cb_s_lo, 8u);
                            if (li + 2u < u_cnt) {
                                cb_reserve_back(cb_s_lo, 8u);
                                uint32_t l_slo_n2 = get_write_ptr(cb_s_lo);
                                if (my_pos[li + 2u] > 0) {
                                    while (!noc_cmd_buf_ready(noc_index, read_cmd_buf)) {
                                    }
                                    noc_async_read_set_trid(1u);
                                    const auto s_ss_n2 = TensorAccessor(s_ss_args, my_ssm_in[li + 2u], s_tb);
                                    for (uint32_t j = 0u; j < 8u; ++j) {
                                        uint32_t jj = (j + bank_rot) & 7u;
                                        noc_async_read_one_packet(s_ss_n2.get_noc_addr(s_base + jj), l_slo_n2 + jj * s_tb, s_tb);
                                    }
                                }
                            }
                        }
                    }
                }
                cb_pop_front(cb_k_to_rd, 4u);

                if (!conv_lo_sent) {
                    noc_semaphore_wait(sem_conv_ptr, 1u);
                    noc_semaphore_set(sem_conv_ptr, 0u);
                    for (uint32_t li = 0u; li < u_cnt; ++li) {
                        const auto s_cs_a = TensorAccessor(s_cs_args, my_conv_slot[li][0], 2048u);
                        uint32_t cs_base_a = l1_cs_out + li * 3072u;
                        for (uint32_t ci = 0u; ci < 8u; ++ci) {
                            uint64_t cs_noc = s_cs_a.get_noc_addr(cs_tile_off + tds[ci]);
                            uint32_t src_c = cs_base_a + (ci << 8);
                            noc_async_write_one_packet(src_c, cs_noc, 128u);
                            noc_async_write_one_packet(src_c + 128u, cs_noc + 512u, 128u);
                        }
                        if constexpr (PAIR_MODE == 1u) {
                            const auto s_cs_d = TensorAccessor(s_cs_args, my_conv_slot[li][1], 2048u);
                            uint32_t cs_base_d = l1_cs_out_d + li * 3072u;
                            for (uint32_t ci = 0u; ci < 8u; ++ci) {
                                uint64_t cs_noc = s_cs_d.get_noc_addr(cs_tile_off + tds[ci]);
                                uint32_t src_c = cs_base_d + (ci << 8);
                                noc_async_write_one_packet(src_c, cs_noc, 128u);
                                noc_async_write_one_packet(src_c + 128u, cs_noc + 512u, 128u);
                            }
                        }
                    }
                }

                noc_async_read_barrier();
                while (!noc_cmd_buf_ready(noc_index, read_cmd_buf)) {
                }
                noc_async_read_set_trid(0u);

                noc_async_write_barrier();
                noc_async_atomic_barrier();
                return;
            } else if constexpr (TREE_MODE == 3u) {
                constexpr uint32_t GDN_PACK_PAGE_BYTES = 3456u;
                constexpr auto s_pack_args = TensorAccessorArgs<(TREE_MODE - 3u) + s_ts_args.next_compile_time_args_offset()>();
                constexpr auto s_cs_args = TensorAccessorArgs<s_pack_args.next_compile_time_args_offset()>();
                const uint32_t lx = get_absolute_logical_x();
                const uint32_t ly = get_absolute_logical_y();
                const uint32_t vh = (ly << 3) + lx;
                const uint32_t kh = vh & 15u;
                const uint32_t h_base = vh * 16u;

                const uint32_t ctrl_addr = get_common_arg_val<uint32_t>(0);
                const uint32_t qkv_addr = get_common_arg_val<uint32_t>(1);
                const uint32_t z_addr = get_common_arg_val<uint32_t>(2);
                const uint32_t a_addr = get_common_arg_val<uint32_t>(3);
                const uint32_t b_addr = get_common_arg_val<uint32_t>(4);
                const uint32_t sn_addr = get_common_arg_val<uint32_t>(5);
                const uint32_t ss_addr = get_common_arg_val<uint32_t>(6);
                const uint32_t ts_addr = get_common_arg_val<uint32_t>(7);
                const uint32_t pack_addr = get_common_arg_val<uint32_t>(8);
                const uint32_t cs_addr = get_common_arg_val<uint32_t>(9);
                const uint32_t m_tokens_rt = get_common_arg_val<uint32_t>(10);
                const uint32_t sync_l1_addr = get_common_arg_val<uint32_t>(11);
                const uint32_t ssm_tile_off = get_common_arg_val<uint32_t>(12);
                const uint32_t a_tile_off = get_common_arg_val<uint32_t>(13);
                const uint32_t cs_tile_off = get_common_arg_val<uint32_t>(14);
                const uint32_t raw_tile_off = get_common_arg_val<uint32_t>(15);
                const uint32_t gdn_gi = ssm_tile_off >> 9;
                const uint32_t s_base = ssm_tile_off + h_base;

                const auto s_ctrl = TensorAccessor(s_ctrl_args, ctrl_addr);
                const auto s_qkv = TensorAccessor(s_qkv_args, qkv_addr);
                const auto s_z = TensorAccessor(s_z_args, z_addr);
                const auto s_a = TensorAccessor(s_a_args, a_addr);
                const auto s_b = TensorAccessor(s_b_args, b_addr);
                const auto s_sn = TensorAccessor(s_sn_args, sn_addr);
                const auto s_ss = TensorAccessor(s_ss_args, ss_addr);
                const auto s_ts = TensorAccessor(s_ts_args, ts_addr);
                const auto s_pack = TensorAccessor(s_pack_args, pack_addr, GDN_PACK_PAGE_BYTES);
                const auto s_cs = TensorAccessor(s_cs_args, cs_addr);

                constexpr tt::CBIndex cb_s_lo = tt::CBIndex::c_0;
                constexpr tt::CBIndex cb_ab_raw = tt::CBIndex::c_2;
                constexpr tt::CBIndex cb_raw = tt::CBIndex::c_4;
                constexpr tt::CBIndex cb_sn = tt::CBIndex::c_6;
                constexpr tt::CBIndex cb_ones = tt::CBIndex::c_7;
                constexpr tt::CBIndex cb_inv_d = tt::CBIndex::c_8;
                constexpr tt::CBIndex cb_conv_w = tt::CBIndex::c_9;
                constexpr tt::CBIndex cb_anc = tt::CBIndex::c_10;
                constexpr tt::CBIndex cb_ctrl = tt::CBIndex::c_11;
                constexpr tt::CBIndex cb_masks = tt::CBIndex::c_12;
                constexpr tt::CBIndex cb_rd_scr = tt::CBIndex::c_13;
                constexpr tt::CBIndex cb_cs = tt::CBIndex::c_14;
                constexpr tt::CBIndex cb_z_in = tt::CBIndex::c_23;
                constexpr tt::CBIndex cb_shift = tt::CBIndex::c_25;

                const uint32_t l1_ctrl = get_write_ptr(cb_ctrl);
                const uint32_t scr = get_write_ptr(cb_rd_scr);
                const uint32_t l1_pack = scr;
                const uint32_t l1_a = scr + 3456u;
                const uint32_t l1_b = scr + 3712u;

                const uint64_t ctrl_noc0 = s_ctrl.get_noc_addr(0u);
                noc_async_read_one_packet(ctrl_noc0, l1_ctrl, 64u);
                noc_async_read_one_packet(ctrl_noc0 + 32768u, l1_ctrl + 64u, 512u);
                noc_async_read_one_packet(s_pack.get_noc_addr((gdn_gi << 5) + vh), l1_pack, GDN_PACK_PAGE_BYTES);
                noc_async_read_barrier();
                invalidate_l1_cache();

                const BhCtrlHeaderLocal* hdr = reinterpret_cast<const BhCtrlHeaderLocal*>(l1_ctrl);
                uint32_t m_valid = hdr->m_tokens;
                if (m_valid > m_tokens_rt) {
                    m_valid = m_tokens_rt;
                }
                if (m_valid == 0u) {
                    m_valid = 1u;
                }
                if (m_valid > 8u) {
                    m_valid = 8u;
                }
                const uint32_t pos0 = hdr->pos0;
                const uint32_t pos0_nz = (pos0 != 0u) ? 1u : 0u;

                volatile uint32_t* sp = reinterpret_cast<volatile uint32_t*>(sync_l1_addr);
                sp[16] = 0u;
                sp[32] = 0u;
                sp[48] = 0u;
                { const uint32_t _f = sp[48]; asm volatile("addi zero, %0, 0" :: "r"(_f) : "memory"); }
                asm volatile("fence rw, rw" ::: "memory");
                sp[0] = 0x80000000u | (pos0_nz << 8) | m_valid;
                { const uint32_t _f = sp[0]; asm volatile("addi zero, %0, 0" :: "r"(_f) : "memory"); }
                do {
                    invalidate_l1_cache();
                    asm volatile("fence" ::: "memory");
                } while (sp[16] == 0u || sp[32] == 0u || sp[48] == 0u);
                asm volatile("fence rw, rw" ::: "memory");
                sp[0] = 0u;
                sp[16] = 0u;
                sp[32] = 0u;
                sp[48] = 0u;
                { const uint32_t _f = sp[48]; asm volatile("addi zero, %0, 0" :: "r"(_f) : "memory"); }

                uint32_t tds[12];
                for (uint32_t d = 0u; d < 4u; ++d) {
                    tds[d] = kh * 4u + d;
                    tds[4u + d] = 64u + kh * 4u + d;
                    tds[8u + d] = 128u + vh * 4u + d;
                }

                const uint32_t s_tb = get_tile_size(cb_s_lo);
                cb_reserve_back(cb_s_lo, 8u);
                const uint32_t l_slo = get_write_ptr(cb_s_lo);
                if (pos0_nz != 0u) {
                    while (!noc_cmd_buf_ready(noc_index, read_cmd_buf)) {
                    }
                    noc_async_read_set_trid(1u);
                    const uint32_t bank_rot3 = vh & 7u;
                    for (uint32_t j = 0u; j < 8u; ++j) {
                        uint32_t jj = (j + bank_rot3) & 7u;
                        noc_async_read_one_packet(s_ss.get_noc_addr(s_base + jj), l_slo + jj * s_tb, s_tb);
                    }
                }

                cb_reserve_back(cb_sn, 4u);
                cb_reserve_back(cb_masks, 5u);
                cb_reserve_back(cb_z_in, 4u);
                cb_reserve_back(cb_raw, 12u);
                const uint32_t l_sn = get_write_ptr(cb_sn);
                const uint32_t l_mk = get_write_ptr(cb_masks);
                const uint32_t l_z = get_write_ptr(cb_z_in);
                const uint32_t l_raw = get_write_ptr(cb_raw);
                uint32_t l_cs = 0u;
                if (pos0_nz != 0u) {
                    cb_reserve_back(cb_cs, 12u);
                    l_cs = get_write_ptr(cb_cs);
                }

                const uint32_t ab_face_off = (vh >= 16u) ? 512u : 0u;
                while (!noc_cmd_buf_ready(noc_index, read_cmd_buf)) {
                }
                noc_async_read_set_trid(2u);
                noc_async_read_one_packet(s_a.get_noc_addr(a_tile_off) + ab_face_off, l1_a, 256u);
                noc_async_read_one_packet(s_b.get_noc_addr(0u) + ab_face_off, l1_b, 256u);
                for (uint32_t d = 0u; d < 4u; ++d) {
                    noc_async_read_one_packet(s_sn.get_noc_addr(d), l_sn + (d << 11), 2048u);
                    noc_async_read_one_packet(s_z.get_noc_addr(vh * 4u + d), l_z + (d << 11), 2048u);
                }
                noc_async_read_one_packet(s_ts.get_noc_addr(0u), l_mk, 2048u);
                noc_async_read_one_packet(s_ts.get_noc_addr(1u), l_mk + (1u << 11), 2048u);
                noc_async_read_one_packet(s_ts.get_noc_addr(2u), l_mk + (2u << 11), 2048u);
                noc_async_read_one_packet(s_ts.get_noc_addr(3u), l_mk + (3u << 11), 2048u);
                noc_async_read_one_packet(s_ts.get_noc_addr(9u), l_mk + (4u << 11), 2048u);
                for (uint32_t ci = 0u; ci < 12u; ++ci) {
                    noc_async_read_one_packet(s_qkv.get_noc_addr(raw_tile_off + tds[ci]), l_raw + (ci << 11), 2048u);
                    if (pos0_nz != 0u) {
                        noc_async_read_one_packet(s_cs.get_noc_addr(cs_tile_off + tds[ci]), l_cs + (ci << 11), 2048u);
                    }
                }

                cb_reserve_back(cb_ones, 1u);
                fill_tile_bf16(get_write_ptr(cb_ones), 0x3F80u);
                l1_fence_u32(get_write_ptr(cb_ones) + 2044u);
                cb_push_back(cb_ones, 1u);

                cb_reserve_back(cb_inv_d, 1u);
                fill_tile_bf16(get_write_ptr(cb_inv_d), 0x3C00u);
                l1_fence_u32(get_write_ptr(cb_inv_d) + 2044u);
                cb_push_back(cb_inv_d, 1u);

                const uint32_t n_shift = (pos0_nz != 0u) ? 6u : 3u;
                cb_reserve_back(cb_shift, n_shift);
                const uint32_t l_sh = get_write_ptr(cb_shift);
                for (uint32_t t = 0u; t < n_shift; ++t) {
                    zero_tile(l_sh + (t << 11));
                }
                const int32_t* par_arr = reinterpret_cast<const int32_t*>(l1_ctrl + 96u);
                for (uint32_t r = 0u; r < m_valid; ++r) {
                    int32_t cur_nid = par_arr[r];
                    for (uint32_t back = 1u; back < 4u; ++back) {
                        uint32_t tap = 3u - back;
                        if (cur_nid >= 0) {
                            reinterpret_cast<uint16_t*>(l_sh + (tap << 11))[(r << 4) + static_cast<uint32_t>(cur_nid)] = 0x3F80u;
                        } else if (pos0_nz != 0u) {
                            int32_t hs = 3 + cur_nid;
                            if (hs >= 0 && hs < 3) {
                                reinterpret_cast<uint16_t*>(l_sh + ((3u + tap) << 11))[(r << 4) + static_cast<uint32_t>(hs)] = 0x3F80u;
                            }
                        }
                        cur_nid = (cur_nid >= 0) ? par_arr[cur_nid] : (cur_nid - 1);
                    }
                }
                l1_fence_u32(l_sh + (n_shift << 11) - 4u);
                cb_push_back(cb_shift, n_shift);

                cb_reserve_back(cb_conv_w, 16u);
                const uint32_t l_cw0 = get_write_ptr(cb_conv_w);
                for (uint32_t ci = 0u; ci < 4u; ++ci) {
                    uint32_t cw_src = l1_pack + 320u + (ci << 8);
                    for (uint32_t tap = 0u; tap < 4u; ++tap) {
                        fill_row_bcast_tile32_from_64(cw_src + (tap << 6), l_cw0 + (((ci << 2) + tap) << 11));
                    }
                }
                l1_fence_u32(l_cw0 + (15u << 11) + 1564u);
                cb_push_back(cb_conv_w, 16u);

                while (!noc_cmd_buf_ready(noc_index, read_cmd_buf) ||
                       !ncrisc_noc_read_with_transaction_id_flushed(noc_index, 2u)) {
                }
                invalidate_l1_cache();
                cb_push_back(cb_sn, 4u);
                cb_push_back(cb_masks, 5u);
                cb_push_back(cb_z_in, 4u);
                cb_push_back(cb_raw, 12u);
                if (pos0_nz != 0u) {
                    cb_push_back(cb_cs, 12u);
                }

                for (uint32_t g = 1u; g < 3u; ++g) {
                    cb_reserve_back(cb_conv_w, 16u);
                    const uint32_t l_cwg = get_write_ptr(cb_conv_w);
                    for (uint32_t d = 0u; d < 4u; ++d) {
                        uint32_t ci = (g << 2) + d;
                        uint32_t cw_src = l1_pack + 320u + (ci << 8);
                        for (uint32_t tap = 0u; tap < 4u; ++tap) {
                            fill_row_bcast_tile32_from_64(cw_src + (tap << 6), l_cwg + (((d << 2) + tap) << 11));
                        }
                    }
                    l1_fence_u32(l_cwg + (15u << 11) + 1564u);
                    cb_push_back(cb_conv_w, 16u);
                }

                const uint64_t* anc_arr = reinterpret_cast<const uint64_t*>(l1_ctrl + 224u);
                cb_reserve_back(cb_anc, 2u);
                const uint32_t l_anc = get_write_ptr(cb_anc);
                zero_tile(l_anc);
                zero_tile(l_anc + 2048u);
                uint16_t* a_tril = reinterpret_cast<uint16_t*>(l_anc);
                uint16_t* a_stril = reinterpret_cast<uint16_t*>(l_anc + 2048u);
                for (uint32_t i = 0u; i < m_valid; ++i) {
                    uint64_t am = anc_arr[i];
                    a_tril[(i << 4) + i] = 0x3F80u;
                    for (uint32_t j = 0u; j < i; ++j) {
                        if ((am >> j) & 1ULL) {
                            uint32_t off = (i << 4) + j;
                            a_tril[off] = 0x3F80u;
                            a_stril[off] = 0x3F80u;
                        }
                    }
                }
                l1_fence_u32(l_anc + 4092u);
                cb_push_back(cb_anc, 2u);

                uint32_t sa_u32 = *reinterpret_cast<const uint32_t*>(l1_pack);
                uint32_t sdt_u32 = *reinterpret_cast<const uint32_t*>(l1_pack + 4u);
                uint16_t ssm_a_bf = static_cast<uint16_t>((sa_u32 + 0x7FFFu + ((sa_u32 >> 16) & 1u)) >> 16);
                uint16_t ssm_dt_bf = static_cast<uint16_t>((sdt_u32 + 0x7FFFu + ((sdt_u32 >> 16) & 1u)) >> 16);

                cb_reserve_back(cb_ab_raw, 4u);
                const uint32_t l_abr = get_write_ptr(cb_ab_raw);
                zero_tile(l_abr);
                fill_tile_bf16(l_abr + (1u << 11), 0xC1A0u);
                zero_tile(l_abr + (2u << 11));
                zero_tile(l_abr + (3u << 11));
                const uint16_t* ap = reinterpret_cast<const uint16_t*>(l1_a);
                const uint16_t* bp = reinterpret_cast<const uint16_t*>(l1_b);
                uint16_t* dst_a = reinterpret_cast<uint16_t*>(l_abr);
                uint16_t* dst_b = reinterpret_cast<uint16_t*>(l_abr + (1u << 11));
                uint16_t* dst_sa = reinterpret_cast<uint16_t*>(l_abr + (2u << 11));
                uint16_t* dst_sdt = reinterpret_cast<uint16_t*>(l_abr + (3u << 11));
                const uint32_t col_in_face = vh & 15u;
                for (uint32_t r = 0u; r < m_valid; ++r) {
                    uint32_t src_off = (r << 4) + col_in_face;
                    uint32_t dst_off = r << 4;
                    dst_a[dst_off] = ap[src_off];
                    dst_b[dst_off] = bp[src_off];
                    dst_sa[dst_off] = ssm_a_bf;
                    dst_sdt[dst_off] = ssm_dt_bf;
                }
                l1_fence_u32(l_abr + (4u << 11) - 4u);
                cb_push_back(cb_ab_raw, 4u);

                if (pos0_nz != 0u) {
                    while (!noc_cmd_buf_ready(noc_index, read_cmd_buf) ||
                           !ncrisc_noc_read_with_transaction_id_flushed(noc_index, 1u)) {
                    }
                } else {
                    for (uint32_t j = 0u; j < 8u; ++j) {
                        zero_tile_bytes(l_slo + j * s_tb, s_tb);
                    }
                    l1_fence_u32(l_slo + 8u * s_tb - 4u);
                }
                cb_push_back(cb_s_lo, 8u);

                noc_async_read_barrier();
                while (!noc_cmd_buf_ready(noc_index, read_cmd_buf)) {
                }
                noc_async_read_set_trid(0u);
                return;
            } else {
            uint32_t ctrl_addr = get_arg_val<uint32_t>(0);
            uint32_t qkv_addr = get_arg_val<uint32_t>(1);
            uint32_t z_addr = get_arg_val<uint32_t>(2);
            uint32_t a_addr = get_arg_val<uint32_t>(3);
            uint32_t b_addr = get_arg_val<uint32_t>(4);
            uint32_t sa_addr = get_arg_val<uint32_t>(5);
            uint32_t sdt_addr = get_arg_val<uint32_t>(6);
            uint32_t sn_addr = get_arg_val<uint32_t>(7);
            uint32_t ss_addr = get_arg_val<uint32_t>(8);
            uint32_t ts_addr = get_arg_val<uint32_t>(9);
            uint32_t vh = get_arg_val<uint32_t>(10);
            uint32_t m_tokens_rt = get_arg_val<uint32_t>(11);
            uint32_t sync_l1_addr = get_arg_val<uint32_t>(12);
            uint32_t ssm_tile_off = get_arg_val<uint32_t>(13);
            uint32_t a_tile_off = get_arg_val<uint32_t>(14);
            uint32_t ts_tile_off = get_arg_val<uint32_t>(15);

            const auto s_ctrl = TensorAccessor(s_ctrl_args, ctrl_addr);
            const auto s_qkv = TensorAccessor(s_qkv_args, qkv_addr);
            const auto s_z = TensorAccessor(s_z_args, z_addr);
            const auto s_a = TensorAccessor(s_a_args, a_addr);
            const auto s_b = TensorAccessor(s_b_args, b_addr);
            const auto s_sa = TensorAccessor(s_sa_args, sa_addr);
            const auto s_sdt = TensorAccessor(s_sdt_args, sdt_addr);
            const auto s_sn = TensorAccessor(s_sn_args, sn_addr);
            const auto s_ss = TensorAccessor(s_ss_args, ss_addr);
            const auto s_ts = TensorAccessor(s_ts_args, ts_addr);

            uint32_t kh = vh & 15u;
            uint32_t h_base = vh * 16u;

            constexpr tt::CBIndex cb_s_in = tt::CBIndex::c_0;
            constexpr tt::CBIndex cb_qk_raw = tt::CBIndex::c_1;
            constexpr tt::CBIndex cb_ab_raw = tt::CBIndex::c_2;
            constexpr tt::CBIndex cb_vz_raw = tt::CBIndex::c_3;
            constexpr tt::CBIndex cb_scal = tt::CBIndex::c_5;
            constexpr tt::CBIndex cb_sn = tt::CBIndex::c_6;
            constexpr tt::CBIndex cb_ones = tt::CBIndex::c_7;
            constexpr tt::CBIndex cb_inv_d = tt::CBIndex::c_8;
            constexpr tt::CBIndex cb_masks = tt::CBIndex::c_9;
            constexpr tt::CBIndex cb_gam = tt::CBIndex::c_10;
            constexpr tt::CBIndex cb_ctrl = tt::CBIndex::c_11;
            constexpr tt::CBIndex cb_cache = tt::CBIndex::c_12;
            constexpr tt::CBIndex cb_s_ping = tt::CBIndex::c_24;
            constexpr tt::CBIndex cb_s_pong = tt::CBIndex::c_25;
            constexpr tt::CBIndex cb_gam_ready = tt::CBIndex::c_31;
            (void)cb_s_pong;
            (void)cb_scal;

            uint32_t l1_ctrl = get_write_ptr(cb_ctrl);
            uint32_t l1_cache = get_write_ptr(cb_cache);
            uint32_t l1_a_blk = l1_cache;
            uint32_t l1_b_blk = l1_cache + (1u << 11);

            uint64_t ctrl_noc0 = s_ctrl.get_noc_addr(0u);
            noc_async_read(ctrl_noc0, l1_ctrl, 64u);
            if constexpr (TREE_MODE == 1u || TREE_MODE == 3u) {
                noc_async_read(ctrl_noc0 + 32768u, l1_ctrl + 64u, 512u);
            }
            if constexpr (TREE_MODE == 1u || TREE_MODE == 2u || TREE_MODE == 3u) {
                noc_async_read_page(0u, s_sa, l1_a_blk);
                noc_async_read_page(0u, s_sdt, l1_b_blk);
            }
            noc_async_read_barrier();
            invalidate_l1_cache();
            const BhCtrlHeaderLocal* hdr = reinterpret_cast<const BhCtrlHeaderLocal*>(l1_ctrl);
            uint32_t m_valid = hdr->m_tokens;
            uint32_t s_base = ssm_tile_off + h_base;
            if (m_valid > m_tokens_rt) {
                m_valid = m_tokens_rt;
            }
            (void)sync_l1_addr;
            (void)cb_gam_ready;
            uint32_t pos0 = hdr->pos0;
            uint16_t ssm_a_bf = 0u;
            uint16_t ssm_dt_bf = 0u;
            if constexpr (TREE_MODE == 1u || TREE_MODE == 2u || TREE_MODE == 3u) {
                ssm_a_bf = reinterpret_cast<const uint16_t*>(l1_a_blk)[tile_elem_off(0u, vh)];
                ssm_dt_bf = reinterpret_cast<const uint16_t*>(l1_b_blk)[tile_elem_off(0u, vh)];
            }

            uint32_t tm_cnt = (m_tokens_rt + 31u) >> 5;
            cb_reserve_back(cb_sn, 4);
            cb_reserve_back(cb_masks, 10);
            uint32_t l_sn = get_write_ptr(cb_sn);
            uint32_t l_mk = get_write_ptr(cb_masks);
            for (uint32_t d = 0u; d < 4u; ++d) {
                noc_async_read_page(d, s_sn, l_sn + (d << 11));
            }
            for (uint32_t m = 0u; m < 10u; ++m) {
                noc_async_read_page(m, s_ts, l_mk + (m << 11));
            }
            if constexpr (TREE_MODE == 1u) {
                if (tm_cnt > 0u) {
                    cb_reserve_back(cb_qk_raw, 8);
                    uint32_t lq0 = get_write_ptr(cb_qk_raw);
                    uint32_t lk0 = lq0 + (4u << 11);
                    noc_async_read_page(a_tile_off, s_a, l1_a_blk);
                    noc_async_read_page(0u, s_b, l1_b_blk);
                    for (uint32_t d = 0u; d < 4u; ++d) {
                        noc_async_read_page(kh * 4u + d, s_qkv, lq0 + (d << 11));
                        noc_async_read_page(64u + kh * 4u + d, s_qkv, lk0 + (d << 11));
                    }
                }
            }

            cb_reserve_back(cb_ones, 1);
            uint32_t l_ones = get_write_ptr(cb_ones);
            fill_tile_bf16(l_ones, 0x3F80u);
            const uint32_t f_on = *reinterpret_cast<const volatile uint32_t*>(l_ones + 2044u);
            asm volatile("addi zero, %0, 0" :: "r"(f_on) : "memory");
            cb_push_back(cb_ones, 1);
            cb_reserve_back(cb_inv_d, 1);
            uint32_t l_invd = get_write_ptr(cb_inv_d);
            fill_tile_bf16(l_invd, 0x3C00u);
            const uint32_t f_id = *reinterpret_cast<const volatile uint32_t*>(l_invd + 2044u);
            asm volatile("addi zero, %0, 0" :: "r"(f_id) : "memory");
            cb_push_back(cb_inv_d, 1);

            noc_async_read_barrier();
            cb_push_back(cb_sn, 4);
            cb_push_back(cb_masks, 10);
            if constexpr (TREE_MODE == 1u) {
                if (tm_cnt > 0u) {
                    cb_push_back(cb_qk_raw, 8);
                }
            }

            const uint32_t s_tb = get_tile_size((TREE_MODE == 1u) ? cb_s_ping : cb_s_in);
            if constexpr (TREE_MODE == 3u) {
                cb_reserve_back(cb_s_ping, 16);
                uint32_t l_si = get_write_ptr(cb_s_ping);
                if (pos0 != 0u) {
                    for (uint32_t j = 0u; j < 16u; ++j) {
                        noc_async_read_page(s_base + j, s_ss, l_si + j * s_tb);
                    }
                    noc_async_read_barrier();
                } else {
                    for (uint32_t j = 0u; j < 16u; ++j) {
                        zero_tile_bytes(l_si + j * s_tb, s_tb);
                    }
                    l1_fence_u32(l_si + 16u * s_tb - 4u);
                }
                cb_push_back(cb_s_ping, 16);
            } else if constexpr (TREE_MODE != 1u) {
                for (uint32_t b0 = 0u; b0 < 16u; b0 += 4u) {
                    cb_reserve_back(cb_s_in, 4);
                    uint32_t l_si = get_write_ptr(cb_s_in);
                    if (pos0 != 0u) {
                        for (uint32_t j = 0u; j < 4u; ++j) {
                            noc_async_read_page(s_base + b0 + j, s_ss, l_si + j * s_tb);
                        }
                        noc_async_read_barrier();
                    } else {
                        for (uint32_t j = 0u; j < 4u; ++j) {
                            zero_tile_bytes(l_si + j * s_tb, s_tb);
                        }
                        l1_fence_u32(l_si + 4u * s_tb - 4u);
                    }
                    cb_push_back(cb_s_in, 4);
                }
            }

            for (uint32_t tm = 0u; tm < tm_cnt; ++tm) {
                uint32_t t_start = tm << 5;
                uint32_t qkv_base = tm * 256u;
                uint32_t z_base = tm * 128u;

                if constexpr (TREE_MODE == 3u) {
                    constexpr auto s_cw_args = TensorAccessorArgs<(TREE_MODE - 3u) + s_ts_args.next_compile_time_args_offset()>();
                    constexpr auto s_cs_args = TensorAccessorArgs<s_cw_args.next_compile_time_args_offset()>();
                    uint32_t cw_addr = get_arg_val<uint32_t>(16);
                    uint32_t cs_addr = get_arg_val<uint32_t>(17);
                    uint32_t cs_tile_off = get_arg_val<uint32_t>(18);
                    uint32_t raw_tile_off = get_arg_val<uint32_t>(19);
                    const auto s_cw = TensorAccessor(s_cw_args, cw_addr);
                    const auto s_cs = TensorAccessor(s_cs_args, cs_addr);
                    constexpr tt::CBIndex cb_conv_tap = tt::CBIndex::c_4;
                    constexpr tt::CBIndex cb_conv_cw = tt::CBIndex::c_13;
                    constexpr tt::CBIndex cb_conv_scr = tt::CBIndex::c_14;
                    constexpr tt::CBIndex cb_z_in = tt::CBIndex::c_23;
                    uint32_t l1_cs_base = get_write_ptr(cb_conv_scr);
                    uint32_t l1_raw_base = l1_cs_base + (12u << 11);

                    cb_reserve_back(cb_z_in, 4);
                    uint32_t lz = get_write_ptr(cb_z_in);
                    cb_reserve_back(cb_conv_cw, 48);
                    uint32_t l_cw_base = get_write_ptr(cb_conv_cw);
                    noc_async_read_page(a_tile_off + tm, s_a, l1_a_blk);
                    noc_async_read_page(tm, s_b, l1_b_blk);
                    for (uint32_t d = 0u; d < 4u; ++d) {
                        noc_async_read_page(z_base + vh * 4u + d, s_z, lz + (d << 11));
                    }
                    const int32_t* par_arr = reinterpret_cast<const int32_t*>(l1_ctrl + 96u);
                    uint32_t tds[12];
                    for (uint32_t d = 0u; d < 4u; ++d) {
                        tds[d] = kh * 4u + d;
                        tds[4u + d] = 64u + kh * 4u + d;
                        tds[8u + d] = 128u + vh * 4u + d;
                    }
                    for (uint32_t ci = 0u; ci < 12u; ++ci) {
                        uint32_t td = tds[ci];
                        if (pos0 != 0u) {
                            noc_async_read_page(cs_tile_off + td, s_cs, l1_cs_base + (ci << 11));
                        }
                        noc_async_read_page(raw_tile_off + td, s_qkv, l1_raw_base + (ci << 11));
                        uint32_t l_cw = l_cw_base + (ci << 13);
                        for (uint32_t tap = 0u; tap < 4u; ++tap) {
                            noc_async_read_page(tap * 256u + td, s_cw, l_cw + (tap << 11));
                        }
                    }
                    int32_t tab[32][4];
                    for (uint32_t r = 0u; r < m_valid; ++r) {
                        int32_t cur_nid = static_cast<int32_t>(r);
                        for (uint32_t back = 0u; back < 4u; ++back) {
                            tab[r][3u - back] = cur_nid;
                            cur_nid = (cur_nid >= 0) ? par_arr[cur_nid] : (cur_nid - 1);
                        }
                    }
                    noc_async_read_barrier();
                    cb_push_back(cb_z_in, 4);
                    cb_push_back(cb_conv_cw, 48);

                    for (uint32_t ci = 0u; ci < 12u; ++ci) {
                        const uint16_t* sp = reinterpret_cast<const uint16_t*>(l1_cs_base + (ci << 11));
                        const uint16_t* cp = reinterpret_cast<const uint16_t*>(l1_raw_base + (ci << 11));
                        cb_reserve_back(cb_conv_tap, 4);
                        uint32_t l_tap = get_write_ptr(cb_conv_tap);
                        if (ci < 2u) {
                            for (uint32_t tap = 0u; tap < 4u; ++tap) {
                                zero_tile(l_tap + (tap << 11));
                            }
                        }
                        for (uint32_t r = 0u; r < m_valid; ++r) {
                            for (uint32_t tap = 0u; tap < 4u; ++tap) {
                                uint16_t* dp = reinterpret_cast<uint16_t*>(l_tap + (tap << 11));
                                int32_t nid = tab[r][tap];
                                if (nid >= 0) {
                                    copy_tile_row(cp, static_cast<uint32_t>(nid), dp, r);
                                } else {
                                    int32_t hs = 3 + nid;
                                    if (pos0 != 0u && hs >= 0 && hs < 3) {
                                        copy_tile_row(sp, static_cast<uint32_t>(hs), dp, r);
                                    } else {
                                        zero_tile_row(dp, r);
                                    }
                                }
                            }
                        }
                        const uint32_t f_tp = *reinterpret_cast<const volatile uint32_t*>(l_tap + (3u << 11) + 2044u);
                        asm volatile("addi zero, %0, 0" :: "r"(f_tp) : "memory");
                        cb_push_back(cb_conv_tap, 4);
                    }
                } else if constexpr (TREE_MODE == 1u) {
                    if (tm > 0u) {
                        cb_reserve_back(cb_qk_raw, 8);
                        uint32_t lq = get_write_ptr(cb_qk_raw);
                        uint32_t lk = lq + (4u << 11);
                        noc_async_read_page(a_tile_off + tm, s_a, l1_a_blk);
                        noc_async_read_page(tm, s_b, l1_b_blk);
                        for (uint32_t d = 0u; d < 4u; ++d) {
                            noc_async_read_page(qkv_base + kh * 4u + d, s_qkv, lq + (d << 11));
                            noc_async_read_page(qkv_base + 64u + kh * 4u + d, s_qkv, lk + (d << 11));
                        }
                        noc_async_read_barrier();
                        cb_push_back(cb_qk_raw, 8);
                    }
                    if (tm == 0u) {
                        cb_reserve_back(cb_s_ping, 16);
                        uint32_t l_si = get_write_ptr(cb_s_ping);
                        if (pos0 != 0u) {
                            for (uint32_t j = 0u; j < 16u; ++j) {
                                noc_async_read_page(s_base + j, s_ss, l_si + j * s_tb);
                            }
                        }
                    }
                    cb_reserve_back(cb_vz_raw, 8);
                    uint32_t lv = get_write_ptr(cb_vz_raw);
                    uint32_t lz = lv + (4u << 11);
                    for (uint32_t d = 0u; d < 4u; ++d) {
                        noc_async_read_page(qkv_base + 128u + vh * 4u + d, s_qkv, lv + (d << 11));
                        noc_async_read_page(z_base + vh * 4u + d, s_z, lz + (d << 11));
                    }
                } else {
                    cb_reserve_back(cb_qk_raw, 8);
                    cb_reserve_back(cb_vz_raw, 8);
                    uint32_t lq = get_write_ptr(cb_qk_raw);
                    uint32_t lk = lq + (4u << 11);
                    uint32_t lv = get_write_ptr(cb_vz_raw);
                    uint32_t lz = lv + (4u << 11);
                    noc_async_read_page(a_tile_off + tm, s_a, l1_a_blk);
                    noc_async_read_page(tm, s_b, l1_b_blk);
                    for (uint32_t d = 0u; d < 4u; ++d) {
                        noc_async_read_page(qkv_base + kh * 4u + d, s_qkv, lq + (d << 11));
                        noc_async_read_page(qkv_base + 64u + kh * 4u + d, s_qkv, lk + (d << 11));
                        noc_async_read_page(qkv_base + 128u + vh * 4u + d, s_qkv, lv + (d << 11));
                        noc_async_read_page(z_base + vh * 4u + d, s_z, lz + (d << 11));
                    }
                    noc_async_read_barrier();
                    cb_push_back(cb_qk_raw, 8);
                    cb_push_back(cb_vz_raw, 8);
                }

                uint32_t valid_rows = (m_valid > t_start) ? ((m_valid - t_start > 32u) ? 32u : (m_valid - t_start)) : 0u;
                if constexpr (TREE_MODE == 1u || TREE_MODE == 2u || TREE_MODE == 3u) {
                    invalidate_l1_cache();
                    cb_reserve_back(cb_ab_raw, 4);
                    uint32_t l_abr = get_write_ptr(cb_ab_raw);
                    zero_tile(l_abr);
                    fill_tile_bf16(l_abr + (1u << 11), 0xC1A0u);
                    zero_tile(l_abr + (2u << 11));
                    zero_tile(l_abr + (3u << 11));
                    const uint16_t* ap = reinterpret_cast<const uint16_t*>(l1_a_blk);
                    const uint16_t* bp = reinterpret_cast<const uint16_t*>(l1_b_blk);
                    uint16_t* dst_a = reinterpret_cast<uint16_t*>(l_abr);
                    uint16_t* dst_b = reinterpret_cast<uint16_t*>(l_abr + (1u << 11));
                    uint16_t* dst_sa = reinterpret_cast<uint16_t*>(l_abr + (2u << 11));
                    uint16_t* dst_sdt = reinterpret_cast<uint16_t*>(l_abr + (3u << 11));
                    for (uint32_t r = 0u; r < valid_rows; ++r) {
                        uint32_t src_off = tile_elem_off(r, vh);
                        uint32_t dst_off = tile_elem_off(r, 0u);
                        dst_a[dst_off] = ap[src_off];
                        dst_b[dst_off] = bp[src_off];
                        dst_sa[dst_off] = ssm_a_bf;
                        dst_sdt[dst_off] = ssm_dt_bf;
                    }
                    const uint32_t f_ab = *reinterpret_cast<const volatile uint32_t*>(l_abr + (3u << 11) + 2044u);
                    asm volatile("addi zero, %0, 0" :: "r"(f_ab) : "memory");
                    cb_push_back(cb_ab_raw, 4);

                    if constexpr (TREE_MODE == 1u || TREE_MODE == 3u) {
                        const uint64_t* anc_arr = reinterpret_cast<const uint64_t*>(l1_ctrl + 224u);
                        cb_reserve_back(cb_gam, 2);
                        uint32_t l_gm = get_write_ptr(cb_gam);
                        zero_tile(l_gm);
                        zero_tile(l_gm + 2048u);
                        uint16_t* a_tril = reinterpret_cast<uint16_t*>(l_gm);
                        uint16_t* a_stril = reinterpret_cast<uint16_t*>(l_gm + 2048u);
                        for (uint32_t i = 0u; i < valid_rows; ++i) {
                            uint64_t am = anc_arr[i];
                            a_tril[tile_elem_off(i, i)] = 0x3F80u;
                            for (uint32_t j = 0u; j < i; ++j) {
                                if ((am >> j) & 1ULL) {
                                    uint32_t off = tile_elem_off(i, j);
                                    a_tril[off] = 0x3F80u;
                                    a_stril[off] = 0x3F80u;
                                }
                            }
                        }
                        const uint32_t f_gm = *reinterpret_cast<const volatile uint32_t*>(l_gm + 4092u);
                        asm volatile("addi zero, %0, 0" :: "r"(f_gm) : "memory");
                        cb_push_back(cb_gam, 2);
                    }
                    if constexpr (TREE_MODE == 1u) {
                        if (tm == 0u && pos0 == 0u) {
                            uint32_t l_si = get_write_ptr(cb_s_ping);
                            for (uint32_t j = 0u; j < 16u; ++j) {
                                zero_tile_bytes(l_si + j * s_tb, s_tb);
                            }
                            l1_fence_u32(l_si + 16u * s_tb - 4u);
                        }
                        noc_async_read_barrier();
                        if (tm == 0u) {
                            cb_push_back(cb_s_ping, 16);
                        }
                        cb_push_back(cb_vz_raw, 8);
                    }
                } else {
                    invalidate_l1_cache();
                    cb_reserve_back(cb_ab_raw, 2);
                    uint32_t l_abr = get_write_ptr(cb_ab_raw);
                    zero_tile(l_abr);
                    zero_tile(l_abr + 2048u);
                    const uint16_t* ap = reinterpret_cast<const uint16_t*>(l1_a_blk);
                    const uint16_t* bp = reinterpret_cast<const uint16_t*>(l1_b_blk);
                    uint16_t* dst_g = reinterpret_cast<uint16_t*>(l_abr);
                    uint16_t* dst_b = reinterpret_cast<uint16_t*>(l_abr + 2048u);
                    for (uint32_t r = 0u; r < valid_rows; ++r) {
                        uint32_t src_off = tile_elem_off(r, vh);
                        uint32_t dst_off = tile_elem_off(r, 0u);
                        dst_g[dst_off] = ap[src_off];
                        dst_b[dst_off] = bp[src_off];
                    }
                    const uint32_t f_ab0 = *reinterpret_cast<const volatile uint32_t*>(l_abr + 4092u);
                    asm volatile("addi zero, %0, 0" :: "r"(f_ab0) : "memory");
                    cb_push_back(cb_ab_raw, 2);
                }
            }
            return;
            }
        }
    } else if constexpr (STAGE == 2u) {
        constexpr uint32_t conv_tiles = 256u;
        constexpr auto s_ctrl_args = TensorAccessorArgs<(STAGE - 2u) + 1u>();
        constexpr auto s_raw_args = TensorAccessorArgs<s_ctrl_args.next_compile_time_args_offset()>();
        constexpr auto s_qkv_args = TensorAccessorArgs<s_raw_args.next_compile_time_args_offset()>();
        constexpr auto s_a_args = TensorAccessorArgs<s_qkv_args.next_compile_time_args_offset()>();
        constexpr auto s_b_args = TensorAccessorArgs<s_a_args.next_compile_time_args_offset()>();
        constexpr auto s_sa_args = TensorAccessorArgs<s_b_args.next_compile_time_args_offset()>();
        constexpr auto s_sdt_args = TensorAccessorArgs<s_sa_args.next_compile_time_args_offset()>();
        constexpr auto s_cs_args = TensorAccessorArgs<s_sdt_args.next_compile_time_args_offset()>();
        constexpr auto s_ss_args = TensorAccessorArgs<s_cs_args.next_compile_time_args_offset()>();

        uint32_t ctrl_addr = get_arg_val<uint32_t>(0);
        uint32_t raw_addr = get_arg_val<uint32_t>(1);
        uint32_t qkv_addr = get_arg_val<uint32_t>(2);
        uint32_t a_addr = get_arg_val<uint32_t>(3);
        uint32_t b_addr = get_arg_val<uint32_t>(4);
        uint32_t sa_addr = get_arg_val<uint32_t>(5);
        uint32_t sdt_addr = get_arg_val<uint32_t>(6);
        uint32_t cs_addr = get_arg_val<uint32_t>(7);
        uint32_t ss_addr = get_arg_val<uint32_t>(8);
        uint32_t vh = get_arg_val<uint32_t>(9);
        uint32_t start_td = get_arg_val<uint32_t>(10);
        uint32_t num_td = get_arg_val<uint32_t>(11);
        uint32_t cs_tile_off = get_arg_val<uint32_t>(13);
        uint32_t raw_tile_off = get_arg_val<uint32_t>(14);
        uint32_t ssm_tile_off = get_arg_val<uint32_t>(15);
        uint32_t a_tile_off = get_arg_val<uint32_t>(16);

        const auto s_ctrl = TensorAccessor(s_ctrl_args, ctrl_addr);
        const auto s_raw = TensorAccessor(s_raw_args, raw_addr);
        const auto s_qkv = TensorAccessor(s_qkv_args, qkv_addr);
        const auto s_a = TensorAccessor(s_a_args, a_addr);
        const auto s_b = TensorAccessor(s_b_args, b_addr);
        const auto s_sa = TensorAccessor(s_sa_args, sa_addr);
        const auto s_sdt = TensorAccessor(s_sdt_args, sdt_addr);
        const auto s_cs = TensorAccessor(s_cs_args, cs_addr);
        const auto s_ss = TensorAccessor(s_ss_args, ss_addr);

        uint32_t kh = vh & 15u;
        uint32_t h_base = vh * 16u;

        constexpr tt::CBIndex cb_s_in = tt::CBIndex::c_0;
        constexpr tt::CBIndex cb_k_raw = tt::CBIndex::c_2;
        constexpr tt::CBIndex cb_v_raw = tt::CBIndex::c_3;
        constexpr tt::CBIndex cb_scal = tt::CBIndex::c_5;
        constexpr tt::CBIndex cb_ones = tt::CBIndex::c_7;
        constexpr tt::CBIndex cb_masks = tt::CBIndex::c_9;
        constexpr tt::CBIndex cb_gam = tt::CBIndex::c_10;
        constexpr tt::CBIndex cb_ctrl = tt::CBIndex::c_11;
        constexpr tt::CBIndex cb_cache = tt::CBIndex::c_12;

        uint32_t l1_ctrl = get_write_ptr(cb_ctrl);
        uint32_t l1_cache = get_write_ptr(cb_cache);
        uint32_t l1_a_blk = l1_cache;
        uint32_t l1_b_blk = l1_cache + (1u << 11);
        uint32_t l1_tmp4 = l1_cache + (2u << 11);
        uint32_t l1_cs_old = l1_tmp4;
        uint32_t l1_raw_tile = l1_tmp4 + (1u << 11);
        uint32_t l1_cs_new = l1_tmp4 + (2u << 11);

        noc_async_read_page(0, s_ctrl, l1_ctrl);
        noc_async_read_page(0, s_sa, l1_tmp4);
        noc_async_read_page(0, s_sdt, l1_tmp4 + 2048u);
        noc_async_read_page(a_tile_off, s_a, l1_a_blk);
        noc_async_read_page(0, s_b, l1_b_blk);
        noc_async_read_barrier();

        float ssm_a_vh = bf16_to_f32(reinterpret_cast<const uint16_t*>(l1_tmp4)[tile_elem_off(0u, vh)]);
        float ssm_dt_vh = bf16_to_f32(reinterpret_cast<const uint16_t*>(l1_tmp4 + 2048u)[tile_elem_off(0u, vh)]);

        const BhCtrlHeaderLocal* hdr = reinterpret_cast<const BhCtrlHeaderLocal*>(l1_ctrl);
        uint32_t n_acc = hdr->n_acc_prev;
        uint32_t pos0 = hdr->pos0;
        uint32_t s_base_c = ssm_tile_off + h_base;
        if (n_acc > 32u) {
            n_acc = 32u;
        }

        if (n_acc > 0u) {
            uint32_t end_td = start_td + num_td;
            for (uint32_t td = start_td; td < end_td && td < conv_tiles; ++td) {
                if (pos0 != 0u) {
                    noc_async_read_page(cs_tile_off + td, s_cs, l1_cs_old);
                } else {
                    zero_tile(l1_cs_old);
                }
                noc_async_read_page(raw_tile_off + td, s_raw, l1_raw_tile);
                noc_async_read_barrier();
                zero_tile(l1_cs_new);
                const uint16_t* sp = reinterpret_cast<const uint16_t*>(l1_cs_old);
                const uint16_t* rp = reinterpret_cast<const uint16_t*>(l1_raw_tile);
                uint16_t* dp = reinterpret_cast<uint16_t*>(l1_cs_new);
                for (uint32_t tap = 0; tap < 3u; ++tap) {
                    int32_t idx = static_cast<int32_t>(n_acc) - 3 + static_cast<int32_t>(tap);
                    if (idx < 0) {
                        copy_tile_row(sp, static_cast<uint32_t>(idx + 3), dp, tap);
                    } else {
                        copy_tile_row(rp, static_cast<uint32_t>(hdr->prev_path[idx]) & 31u, dp, tap);
                    }
                }
                noc_async_write_page(cs_tile_off + td, s_cs, l1_cs_new);
                noc_async_write_barrier();
            }
        }

        cb_reserve_back(cb_ones, 1);
        fill_tile_bf16(get_write_ptr(cb_ones), 0x3F80u);
        cb_push_back(cb_ones, 1);
        push_wy_static_masks(cb_masks);

        for (uint32_t b0 = 0u; b0 < 16u; b0 += 4u) {
            cb_reserve_back(cb_s_in, 4);
            uint32_t l_si = get_write_ptr(cb_s_in);
            if (pos0 != 0u) {
                for (uint32_t j = 0u; j < 4u; ++j) {
                    noc_async_read_page(s_base_c + b0 + j, s_ss, l_si + (j << 11));
                }
                noc_async_read_barrier();
            } else {
                for (uint32_t j = 0u; j < 4u; ++j) {
                    zero_tile(l_si + (j << 11));
                }
            }
            cb_push_back(cb_s_in, 4);
        }

        bool is_identity_path = true;
        for (uint32_t s = 0u; s < n_acc; ++s) {
            if (static_cast<uint32_t>(hdr->prev_path[s]) != s) {
                is_identity_path = false;
                break;
            }
        }

        cb_reserve_back(cb_k_raw, 4);
        cb_reserve_back(cb_v_raw, 4);
        uint32_t lk = get_write_ptr(cb_k_raw);
        uint32_t lv = get_write_ptr(cb_v_raw);
        if (is_identity_path) {
            for (uint32_t d = 0u; d < 4u; ++d) {
                noc_async_read_page(64u + kh * 4u + d, s_qkv, lk + (d << 11));
                noc_async_read_page(128u + vh * 4u + d, s_qkv, lv + (d << 11));
            }
            noc_async_read_barrier();
        } else {
            for (uint32_t d = 0u; d < 4u; ++d) {
                noc_async_read_page(64u + kh * 4u + d, s_qkv, l1_tmp4 + (d << 11));
            }
            noc_async_read_barrier();
            for (uint32_t d = 0u; d < 4u; ++d) {
                zero_tile(lk + (d << 11));
                const uint16_t* src = reinterpret_cast<const uint16_t*>(l1_tmp4 + (d << 11));
                uint16_t* dst = reinterpret_cast<uint16_t*>(lk + (d << 11));
                for (uint32_t s = 0u; s < n_acc; ++s) {
                    copy_tile_row(src, static_cast<uint32_t>(hdr->prev_path[s]) & 31u, dst, s);
                }
            }
            for (uint32_t d = 0u; d < 4u; ++d) {
                noc_async_read_page(128u + vh * 4u + d, s_qkv, l1_tmp4 + (d << 11));
            }
            noc_async_read_barrier();
            for (uint32_t d = 0u; d < 4u; ++d) {
                zero_tile(lv + (d << 11));
                const uint16_t* src = reinterpret_cast<const uint16_t*>(l1_tmp4 + (d << 11));
                uint16_t* dst = reinterpret_cast<uint16_t*>(lv + (d << 11));
                for (uint32_t s = 0u; s < n_acc; ++s) {
                    copy_tile_row(src, static_cast<uint32_t>(hdr->prev_path[s]) & 31u, dst, s);
                }
            }
        }
        cb_push_back(cb_k_raw, 4);
        cb_push_back(cb_v_raw, 4);

        float g_log[32];
        float bet[32];
        const uint16_t* ap = reinterpret_cast<const uint16_t*>(l1_a_blk);
        const uint16_t* bp = reinterpret_cast<const uint16_t*>(l1_b_blk);
        for (uint32_t s = 0u; s < 32u; ++s) {
            if (s < n_acc) {
                uint32_t t = static_cast<uint32_t>(hdr->prev_path[s]) & 31u;
                float a_val = bf16_to_f32(ap[tile_elem_off(t, vh)]);
                float b_val = bf16_to_f32(bp[tile_elem_off(t, vh)]);
                g_log[s] = ssm_a_vh * fast_softplus_f32(a_val + ssm_dt_vh);
                bet[s] = fast_sigmoid_f32(b_val);
            } else {
                g_log[s] = 0.0f;
                bet[s] = 0.0f;
            }
        }
        cb_reserve_back(cb_scal, 5);
        cb_reserve_back(cb_gam, 1);
        build_wy_chunk_scalars(g_log, bet, n_acc, get_write_ptr(cb_scal), get_write_ptr(cb_gam));
        cb_push_back(cb_scal, 5);
        cb_push_back(cb_gam, 1);
    } else if constexpr (STAGE == 3u) {
        constexpr auto s_a_args = TensorAccessorArgs<(STAGE - 3u) + 1u>();
        constexpr auto s_b_args = TensorAccessorArgs<s_a_args.next_compile_time_args_offset()>();
        constexpr auto s_sa_args = TensorAccessorArgs<s_b_args.next_compile_time_args_offset()>();
        constexpr auto s_sdt_args = TensorAccessorArgs<s_sa_args.next_compile_time_args_offset()>();
        uint32_t a_addr = get_arg_val<uint32_t>(0);
        uint32_t b_addr = get_arg_val<uint32_t>(1);
        uint32_t sa_addr = get_arg_val<uint32_t>(2);
        uint32_t sdt_addr = get_arg_val<uint32_t>(3);
        uint32_t tm_start = get_arg_val<uint32_t>(4);
        uint32_t tm_cnt = get_arg_val<uint32_t>(5);
        const auto s_a = TensorAccessor(s_a_args, a_addr);
        const auto s_b = TensorAccessor(s_b_args, b_addr);
        const auto s_sa = TensorAccessor(s_sa_args, sa_addr);
        const auto s_sdt = TensorAccessor(s_sdt_args, sdt_addr);
        constexpr tt::CBIndex cb_a = tt::CBIndex::c_0;
        constexpr tt::CBIndex cb_b = tt::CBIndex::c_1;
        constexpr tt::CBIndex cb_sa = tt::CBIndex::c_2;
        constexpr tt::CBIndex cb_sdt = tt::CBIndex::c_3;
        cb_reserve_back(cb_sa, 1);
        cb_reserve_back(cb_sdt, 1);
        noc_async_read_page(0u, s_sa, get_write_ptr(cb_sa));
        noc_async_read_page(0u, s_sdt, get_write_ptr(cb_sdt));
        noc_async_read_barrier();
        cb_push_back(cb_sa, 1);
        cb_push_back(cb_sdt, 1);
        for (uint32_t i = 0u; i < tm_cnt; ++i) {
            uint32_t tm = tm_start + i;
            cb_reserve_back(cb_a, 1);
            cb_reserve_back(cb_b, 1);
            noc_async_read_page(tm, s_a, get_write_ptr(cb_a));
            noc_async_read_page(tm, s_b, get_write_ptr(cb_b));
            noc_async_read_barrier();
            cb_push_back(cb_a, 1);
            cb_push_back(cb_b, 1);
        }
    } else if constexpr (STAGE == 4u) {
        constexpr auto s_ctrl_args = TensorAccessorArgs<(STAGE - 4u) + 1u>();
        constexpr auto s_raw_args = TensorAccessorArgs<s_ctrl_args.next_compile_time_args_offset()>();
        constexpr auto s_cs_args = TensorAccessorArgs<s_raw_args.next_compile_time_args_offset()>();

        uint32_t ctrl_addr = get_arg_val<uint32_t>(0);
        uint32_t raw_addr = get_arg_val<uint32_t>(1);
        uint32_t cs_addr = get_arg_val<uint32_t>(2);
        uint32_t start_tile = get_arg_val<uint32_t>(3);
        uint32_t num_tiles = get_arg_val<uint32_t>(4);

        const auto s_ctrl = TensorAccessor(s_ctrl_args, ctrl_addr);
        const auto s_raw = TensorAccessor(s_raw_args, raw_addr);
        const auto s_cs = TensorAccessor(s_cs_args, cs_addr);

        uint32_t l1_ctrl = get_write_ptr(tt::CBIndex::c_0);
        uint32_t l1_cs_old = get_write_ptr(tt::CBIndex::c_1);
        uint32_t l1_raw = get_write_ptr(tt::CBIndex::c_2);
        uint32_t l1_cs_new = get_write_ptr(tt::CBIndex::c_3);

        uint64_t ctrl_noc0 = s_ctrl.get_noc_addr(0u);
        noc_async_read(ctrl_noc0, l1_ctrl, 64u);
        noc_async_read(ctrl_noc0 + 33152u, l1_ctrl + 33152u, 160u);
        noc_async_read_barrier();
        invalidate_l1_cache();
        const BhCtrlHeaderLocal* hdr = reinterpret_cast<const BhCtrlHeaderLocal*>(l1_ctrl);
        uint32_t n_acc = hdr->n_acc_prev;
        if (n_acc == 0u) {
            return;
        }
        if (n_acc > 32u) {
            n_acc = 32u;
        }
        uint32_t pos0 = hdr->pos0;
        uint32_t end_tile = start_tile + num_tiles;
        constexpr uint32_t kB = 8u;
        for (uint32_t t0 = start_tile; t0 < end_tile; t0 += kB) {
            uint32_t cur = end_tile - t0;
            if (cur > kB) {
                cur = kB;
            }
            for (uint32_t i = 0u; i < cur; ++i) {
                if (pos0 != 0u && n_acc < 3u) {
                    noc_async_read_page(t0 + i, s_cs, l1_cs_old + (i << 11));
                }
                noc_async_read_page(t0 + i, s_raw, l1_raw + (i << 11));
            }
            noc_async_read_barrier();
            for (uint32_t i = 0u; i < cur; ++i) {
                uint32_t dst_addr = l1_cs_new + (i << 11);
                zero_tile(dst_addr);
                const uint16_t* sp = reinterpret_cast<const uint16_t*>(l1_cs_old + (i << 11));
                const uint16_t* rp = reinterpret_cast<const uint16_t*>(l1_raw + (i << 11));
                uint16_t* dp = reinterpret_cast<uint16_t*>(dst_addr);
                for (uint32_t tap = 0u; tap < 3u; ++tap) {
                    int32_t idx = static_cast<int32_t>(n_acc) - 3 + static_cast<int32_t>(tap);
                    if (idx < 0) {
                        if (pos0 != 0u) {
                            copy_tile_row(sp, static_cast<uint32_t>(idx + 3), dp, tap);
                        }
                    } else {
                        copy_tile_row(rp, static_cast<uint32_t>(hdr->prev_path[idx]) & 31u, dp, tap);
                    }
                }
                const uint32_t f_cs = *reinterpret_cast<const volatile uint32_t*>(dst_addr + 2044u);
                asm volatile("addi zero, %0, 0" :: "r"(f_cs) : "memory");
                noc_async_write_page(t0 + i, s_cs, dst_addr);
            }
            noc_async_writes_flushed();
        }
        noc_async_write_barrier();
    } else if constexpr (STAGE == 5u) {
        constexpr auto s_ctrl_args = TensorAccessorArgs<(STAGE - 5u) + 1u>();
        constexpr auto s_ss_args = TensorAccessorArgs<s_ctrl_args.next_compile_time_args_offset()>();
        constexpr auto s_uk_args = TensorAccessorArgs<s_ss_args.next_compile_time_args_offset()>();
        constexpr auto s_a_args = TensorAccessorArgs<s_uk_args.next_compile_time_args_offset()>();
        constexpr auto s_adt_args = TensorAccessorArgs<s_a_args.next_compile_time_args_offset()>();

        uint32_t ctrl_addr = get_arg_val<uint32_t>(0);
        uint32_t ss_addr = get_arg_val<uint32_t>(1);
        uint32_t uk_addr = get_arg_val<uint32_t>(2);
        uint32_t a_addr = get_arg_val<uint32_t>(3);
        uint32_t adt_addr = get_arg_val<uint32_t>(4);
        uint32_t start_head = get_arg_val<uint32_t>(5);
        uint32_t num_heads = get_arg_val<uint32_t>(6);

        const auto s_ctrl = TensorAccessor(s_ctrl_args, ctrl_addr);
        const auto s_ss = TensorAccessor(s_ss_args, ss_addr);
        const auto s_uk = TensorAccessor(s_uk_args, uk_addr);
        const auto s_a = TensorAccessor(s_a_args, a_addr);
        const auto s_adt = TensorAccessor(s_adt_args, adt_addr);

        constexpr tt::CBIndex cb_s_in = tt::CBIndex::c_0;
        constexpr tt::CBIndex cb_k_n = tt::CBIndex::c_2;
        constexpr tt::CBIndex cb_vnew = tt::CBIndex::c_3;
        constexpr tt::CBIndex cb_scal = tt::CBIndex::c_5;
        constexpr tt::CBIndex cb_ctrl = tt::CBIndex::c_11;
        constexpr tt::CBIndex cb_a_blk = tt::CBIndex::c_12;
        constexpr tt::CBIndex cb_adt = tt::CBIndex::c_13;

        uint32_t l1_ctrl = get_write_ptr(cb_ctrl);
        uint32_t l1_a = get_write_ptr(cb_a_blk);
        uint32_t l1_adt = get_write_ptr(cb_adt);

        uint64_t ctrl_noc0 = s_ctrl.get_noc_addr(0u);
        noc_async_read(ctrl_noc0, l1_ctrl, 64u);
        noc_async_read(ctrl_noc0 + 33152u, l1_ctrl + 64u, 160u);
        noc_async_read_page(0u, s_adt, l1_adt);
        noc_async_read_barrier();
        invalidate_l1_cache();

        const BhCtrlHeaderLocal* hdr = reinterpret_cast<const BhCtrlHeaderLocal*>(l1_ctrl);
        const int32_t* prev_path = reinterpret_cast<const int32_t*>(l1_ctrl + 96u);
        uint32_t n_acc = hdr->n_acc_prev;
        if (n_acc > 32u) {
            n_acc = 32u;
        }
        uint32_t pos0 = hdr->pos0;
        const float* adt_p = reinterpret_cast<const float*>(l1_adt);
        uint32_t path_mask = 0u;
        for (uint32_t s = 0u; s < n_acc; ++s) {
            path_mask |= (1u << (static_cast<uint32_t>(prev_path[s]) & 31u));
        }

        uint32_t cached_gi = 0xFFFFFFFFu;
        uint32_t end_head = start_head + num_heads;
        for (uint32_t hid = start_head; hid < end_head; ++hid) {
            uint32_t gi = hid >> 5;
            uint32_t vh = hid & 31u;
            if (gi != cached_gi) {
                cached_gi = gi;
                noc_async_read_page(gi, s_a, l1_a);
                noc_async_read_barrier();
            }

            float ssm_a_vh = adt_p[gi * 64u + vh];
            float ssm_dt_vh = adt_p[gi * 64u + 32u + vh];
            const uint16_t* ap = reinterpret_cast<const uint16_t*>(l1_a);
            float G[32];
            float acc = 0.0f;
            for (uint32_t s = 0u; s < n_acc; ++s) {
                uint32_t node = static_cast<uint32_t>(prev_path[s]) & 31u;
                float a_val = bf16_to_f32(ap[tile_elem_off(node, vh)]);
                acc += ssm_a_vh * fast_softplus_f32(a_val + ssm_dt_vh);
                G[s] = acc;
            }
            float G_last = (n_acc > 0u) ? G[n_acc - 1u] : 0.0f;
            uint16_t eg_last_bf16 = f32_to_bf16(fast_exp_f32(G_last));

            cb_reserve_back(cb_scal, 5);
            uint32_t l_scal = get_write_ptr(cb_scal);
            zero_tile(l_scal + (3u << 11));
            uint16_t* t_egdec = reinterpret_cast<uint16_t*>(l_scal + (3u << 11));
            for (uint32_t s = 0u; s < n_acc; ++s) {
                uint32_t node = static_cast<uint32_t>(prev_path[s]) & 31u;
                t_egdec[tile_elem_off(node, 0u)] = f32_to_bf16(fast_exp_f32(G_last - G[s]));
            }
            fill_tile_bf16(l_scal + (4u << 11), eg_last_bf16);
            const uint32_t f_sc = *reinterpret_cast<const volatile uint32_t*>(l_scal + (4u << 11) + 2044u);
            asm volatile("addi zero, %0, 0" :: "r"(f_sc) : "memory");
            cb_push_back(cb_scal, 5);

            uint32_t uk_base = gi * 256u + vh * 8u;
            uint32_t s_base = gi * 512u + vh * 16u;
            const uint32_t s_tb = get_tile_size(cb_s_in);
            cb_reserve_back(cb_k_n, 4);
            cb_reserve_back(cb_vnew, 4);
            cb_reserve_back(cb_s_in, 16);
            uint32_t lk = get_write_ptr(cb_k_n);
            uint32_t lv = get_write_ptr(cb_vnew);
            uint32_t ls = get_write_ptr(cb_s_in);
            for (uint32_t d = 0u; d < 4u; ++d) {
                noc_async_read_page(uk_base + d, s_uk, lk + (d << 11));
                noc_async_read_page(uk_base + 4u + d, s_uk, lv + (d << 11));
            }
            if (pos0 != 0u) {
                for (uint32_t i = 0u; i < 16u; ++i) {
                    noc_async_read_page(s_base + i, s_ss, ls + i * s_tb);
                }
            }
            noc_async_read_barrier();
            if (pos0 == 0u) {
                for (uint32_t i = 0u; i < 16u; ++i) {
                    zero_tile_bytes(ls + i * s_tb, s_tb);
                }
                l1_fence_u32(ls + 16u * s_tb - 4u);
            }
            for (uint32_t d = 0u; d < 4u; ++d) {
                uint16_t* vp = reinterpret_cast<uint16_t*>(lv + (d << 11));
                for (uint32_t r = 0u; r < 32u; ++r) {
                    if (((path_mask >> r) & 1u) == 0u) {
                        zero_tile_row(vp, r);
                    }
                }
            }
            const uint32_t f_lv = *reinterpret_cast<const volatile uint32_t*>(lv + (3u << 11) + 2044u);
            asm volatile("addi zero, %0, 0" :: "r"(f_lv) : "memory");
            cb_push_back(cb_k_n, 4);
            cb_push_back(cb_vnew, 4);
            cb_push_back(cb_s_in, 16);
        }
    } else if constexpr (STAGE == 6u) {
        constexpr auto s_ctrl_args = TensorAccessorArgs<(STAGE - 6u) + 1u>();
        constexpr auto s_ts_args = TensorAccessorArgs<s_ctrl_args.next_compile_time_args_offset()>();
        constexpr auto s_ss_args = TensorAccessorArgs<s_ts_args.next_compile_time_args_offset()>();

        uint32_t ctrl_addr = get_arg_val<uint32_t>(0);
        uint32_t ts_addr = get_arg_val<uint32_t>(1);
        uint32_t ss_addr = get_arg_val<uint32_t>(2);
        uint32_t start_head = get_arg_val<uint32_t>(3);
        uint32_t num_heads = get_arg_val<uint32_t>(4);

        const auto s_ctrl = TensorAccessor(s_ctrl_args, ctrl_addr);
        const auto s_ts = TensorAccessor(s_ts_args, ts_addr);
        const auto s_ss = TensorAccessor(s_ss_args, ss_addr);

        uint32_t l1_ctrl = get_write_ptr(tt::CBIndex::c_0);
        uint32_t l1_buf = get_write_ptr(tt::CBIndex::c_1);

        uint64_t ctrl_noc0 = s_ctrl.get_noc_addr(0u);
        noc_async_read(ctrl_noc0, l1_ctrl, 64u);
        noc_async_read(ctrl_noc0 + 33152u, l1_ctrl + 33152u, 160u);
        noc_async_read_barrier();
        invalidate_l1_cache();
        const BhCtrlHeaderLocal* hdr = reinterpret_cast<const BhCtrlHeaderLocal*>(l1_ctrl);
        uint32_t n_acc = hdr->n_acc_prev;
        if (n_acc == 0u) {
            return;
        }
        if (n_acc > 32u) {
            n_acc = 32u;
        }
        uint32_t last_node = static_cast<uint32_t>(hdr->prev_path[n_acc - 1u]) & 31u;
        uint32_t end_head = start_head + num_heads;
        for (uint32_t hid = start_head; hid < end_head; ++hid) {
            uint32_t gi = hid >> 5;
            uint32_t vh = hid & 31u;
            uint32_t src_base = ((gi * 32u + last_node) * 32u + vh) * 16u;
            uint32_t dst_base = (gi * 32u + vh) * 16u;
            for (uint32_t b0 = 0u; b0 < 16u; b0 += 8u) {
                for (uint32_t j = 0u; j < 8u; ++j) {
                    noc_async_read_page(src_base + b0 + j, s_ts, l1_buf + (j << 11));
                }
                noc_async_read_barrier();
                for (uint32_t j = 0u; j < 8u; ++j) {
                    noc_async_write_page(dst_base + b0 + j, s_ss, l1_buf + (j << 11));
                }
                noc_async_writes_flushed();
            }
        }
        noc_async_write_barrier();
    } else if constexpr (STAGE == 7u) {
        constexpr auto s_ctrl_args = TensorAccessorArgs<(STAGE - 7u) + 1u>();
        constexpr auto s_qkv_args = TensorAccessorArgs<s_ctrl_args.next_compile_time_args_offset()>();
        constexpr auto s_a_args = TensorAccessorArgs<s_qkv_args.next_compile_time_args_offset()>();
        constexpr auto s_b_args = TensorAccessorArgs<s_a_args.next_compile_time_args_offset()>();
        constexpr auto s_mk_args = TensorAccessorArgs<s_b_args.next_compile_time_args_offset()>();

        uint32_t ctrl_addr = get_arg_val<uint32_t>(0);
        uint32_t qkv_addr = get_arg_val<uint32_t>(1);
        uint32_t a_addr = get_arg_val<uint32_t>(2);
        uint32_t b_addr = get_arg_val<uint32_t>(3);
        uint32_t mk_addr = get_arg_val<uint32_t>(4);
        uint32_t vh = get_arg_val<uint32_t>(5);
        uint32_t m_tokens_rt = get_arg_val<uint32_t>(6);
        uint32_t phase = get_arg_val<uint32_t>(7);

        const auto s_ctrl = TensorAccessor(s_ctrl_args, ctrl_addr);
        const auto s_qkv = TensorAccessor(s_qkv_args, qkv_addr);
        const auto s_a = TensorAccessor(s_a_args, a_addr);
        const auto s_b = TensorAccessor(s_b_args, b_addr);
        const auto s_mk = TensorAccessor(s_mk_args, mk_addr);

        constexpr tt::CBIndex cb_qk_raw = tt::CBIndex::c_1;
        constexpr tt::CBIndex cb_ab_raw = tt::CBIndex::c_2;
        constexpr tt::CBIndex cb_v_raw = tt::CBIndex::c_3;
        constexpr tt::CBIndex cb_ones = tt::CBIndex::c_7;
        constexpr tt::CBIndex cb_masks = tt::CBIndex::c_9;
        constexpr tt::CBIndex cb_ctrl = tt::CBIndex::c_11;
        constexpr tt::CBIndex cb_cache = tt::CBIndex::c_12;

        uint32_t l1_ctrl = get_write_ptr(cb_ctrl);
        uint32_t l1_cache = get_write_ptr(cb_cache);
        uint32_t l1_a_blk = l1_cache;
        uint32_t l1_b_blk = l1_cache + (1u << 11);

        noc_async_read(s_ctrl.get_noc_addr(0u), l1_ctrl, 64u);
        cb_reserve_back(cb_masks, 10);
        uint32_t l_mk = get_write_ptr(cb_masks);
        for (uint32_t m = 0u; m < 10u; ++m) {
            noc_async_read_page(m, s_mk, l_mk + (m << 11));
        }
        cb_reserve_back(cb_ones, 1);
        uint32_t l_ones = get_write_ptr(cb_ones);
        fill_tile_bf16(l_ones, 0x3F80u);
        const uint32_t f_on = *reinterpret_cast<const volatile uint32_t*>(l_ones + 2044u);
        asm volatile("addi zero, %0, 0" :: "r"(f_on) : "memory");
        cb_push_back(cb_ones, 1);
        noc_async_read_barrier();
        cb_push_back(cb_masks, 10);
        invalidate_l1_cache();

        const BhCtrlHeaderLocal* hdr = reinterpret_cast<const BhCtrlHeaderLocal*>(l1_ctrl);
        uint32_t m_valid = hdr->m_tokens;
        if (m_valid > m_tokens_rt) {
            m_valid = m_tokens_rt;
        }
        const uint32_t qkv_tb = get_tile_size(cb_qk_raw);
        uint32_t kh = vh & 15u;
        uint32_t tm_cnt = (m_tokens_rt + 31u) >> 5;
        for (uint32_t tm = phase; tm < tm_cnt; tm += 2u) {
            uint32_t t_start = tm << 5;
            uint32_t qkv_base = tm * 256u;
            cb_reserve_back(cb_qk_raw, 8);
            cb_reserve_back(cb_v_raw, 4);
            uint32_t lq = get_write_ptr(cb_qk_raw);
            uint32_t lk = lq + 4u * qkv_tb;
            uint32_t lv = get_write_ptr(cb_v_raw);
            noc_async_read_page(tm, s_a, l1_a_blk);
            noc_async_read_page(tm, s_b, l1_b_blk);
            for (uint32_t d = 0u; d < 4u; ++d) {
                noc_async_read_page(qkv_base + kh * 4u + d, s_qkv, lq + d * qkv_tb);
                noc_async_read_page(qkv_base + 64u + kh * 4u + d, s_qkv, lk + d * qkv_tb);
                noc_async_read_page(qkv_base + 128u + vh * 4u + d, s_qkv, lv + d * qkv_tb);
            }
            noc_async_read_barrier();
            cb_push_back(cb_qk_raw, 8);
            cb_push_back(cb_v_raw, 4);

            uint32_t valid_rows = (m_valid > t_start) ? ((m_valid - t_start > 32u) ? 32u : (m_valid - t_start)) : 0u;
            cb_reserve_back(cb_ab_raw, 2);
            uint32_t l_abr = get_write_ptr(cb_ab_raw);
            zero_tile(l_abr);
            zero_tile(l_abr + 2048u);
            const uint16_t* ap = reinterpret_cast<const uint16_t*>(l1_a_blk);
            const uint16_t* bp = reinterpret_cast<const uint16_t*>(l1_b_blk);
            uint16_t* dst_g = reinterpret_cast<uint16_t*>(l_abr);
            uint16_t* dst_b = reinterpret_cast<uint16_t*>(l_abr + 2048u);
            for (uint32_t r = 0u; r < valid_rows; ++r) {
                uint32_t src_off = tile_elem_off(r, vh);
                uint32_t dst_off = tile_elem_off(r, 0u);
                dst_g[dst_off] = ap[src_off];
                dst_b[dst_off] = bp[src_off];
            }
            const uint32_t f_ab = *reinterpret_cast<const volatile uint32_t*>(l_abr + 4092u);
            asm volatile("addi zero, %0, 0" :: "r"(f_ab) : "memory");
            cb_push_back(cb_ab_raw, 2);
        }
    } else if constexpr (STAGE == 8u) {
        constexpr auto s_ctrl_args = TensorAccessorArgs<(STAGE - 8u) + 1u>();
        constexpr auto s_z_args = TensorAccessorArgs<s_ctrl_args.next_compile_time_args_offset()>();
        constexpr auto s_sn_args = TensorAccessorArgs<s_z_args.next_compile_time_args_offset()>();
        constexpr auto s_ss_args = TensorAccessorArgs<s_sn_args.next_compile_time_args_offset()>();

        uint32_t ctrl_addr = get_arg_val<uint32_t>(0);
        uint32_t z_addr = get_arg_val<uint32_t>(1);
        uint32_t sn_addr = get_arg_val<uint32_t>(2);
        uint32_t ss_addr = get_arg_val<uint32_t>(3);
        uint32_t vh = get_arg_val<uint32_t>(4);
        uint32_t m_tokens_rt = get_arg_val<uint32_t>(5);
        uint32_t ssm_tile_off = get_arg_val<uint32_t>(6);
        uint32_t m0_x = get_arg_val<uint32_t>(7);
        uint32_t m0_y = get_arg_val<uint32_t>(8);
        uint32_t m1_x = get_arg_val<uint32_t>(9);
        uint32_t m1_y = get_arg_val<uint32_t>(10);
        uint32_t sync_l1_addr = get_arg_val<uint32_t>(11);
        uint32_t rdy_sem_id = get_arg_val<uint32_t>(12);
        uint32_t arr0_sem_id = get_arg_val<uint32_t>(13);
        uint32_t arr1_sem_id = get_arg_val<uint32_t>(14);

        const auto s_ctrl = TensorAccessor(s_ctrl_args, ctrl_addr);
        const auto s_z = TensorAccessor(s_z_args, z_addr);
        const auto s_sn = TensorAccessor(s_sn_args, sn_addr);
        const auto s_ss = TensorAccessor(s_ss_args, ss_addr);

        constexpr tt::CBIndex cb_s_in = tt::CBIndex::c_0;
        constexpr tt::CBIndex cb_pkt_0 = tt::CBIndex::c_1;
        constexpr tt::CBIndex cb_pkt_1 = tt::CBIndex::c_2;
        constexpr tt::CBIndex cb_z_raw = tt::CBIndex::c_3;
        constexpr tt::CBIndex cb_sn = tt::CBIndex::c_6;
        constexpr tt::CBIndex cb_inv_d = tt::CBIndex::c_8;
        constexpr tt::CBIndex cb_ctrl = tt::CBIndex::c_11;

        uint32_t l1_ctrl = get_write_ptr(cb_ctrl);
        noc_async_read(s_ctrl.get_noc_addr(0u), l1_ctrl, 64u);
        cb_reserve_back(cb_sn, 4);
        uint32_t l_sn = get_write_ptr(cb_sn);
        for (uint32_t d = 0u; d < 4u; ++d) {
            noc_async_read_page(d, s_sn, l_sn + (d << 11));
        }
        cb_reserve_back(cb_inv_d, 1);
        uint32_t l_invd = get_write_ptr(cb_inv_d);
        fill_tile_bf16(l_invd, 0x3C00u);
        const uint32_t f_id = *reinterpret_cast<const volatile uint32_t*>(l_invd + 2044u);
        asm volatile("addi zero, %0, 0" :: "r"(f_id) : "memory");
        cb_push_back(cb_inv_d, 1);
        noc_async_read_barrier();
        cb_push_back(cb_sn, 4);
        invalidate_l1_cache();

        const BhCtrlHeaderLocal* hdr = reinterpret_cast<const BhCtrlHeaderLocal*>(l1_ctrl);
        uint32_t pos0 = hdr->pos0;
        uint32_t tm_cnt = (m_tokens_rt + 31u) >> 5;
        uint32_t n_even = (tm_cnt + 1u) >> 1;
        uint32_t n_odd = tm_cnt >> 1;
        uint32_t init0 = (n_even >= 2u) ? 2u : n_even;
        uint32_t init1 = (n_odd >= 2u) ? 2u : n_odd;

        uint32_t rdy_sem_addr = get_semaphore(rdy_sem_id);
        uint32_t arr0_sem_addr = get_semaphore(arr0_sem_id);
        uint32_t arr1_sem_addr = get_semaphore(arr1_sem_id);
        volatile tt_l1_ptr uint32_t* arr0_ptr = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(arr0_sem_addr);
        volatile tt_l1_ptr uint32_t* arr1_ptr = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(arr1_sem_addr);
        uint64_t m0_rdy_noc = get_noc_addr(m0_x, m0_y, rdy_sem_addr);
        uint64_t m1_rdy_noc = get_noc_addr(m1_x, m1_y, rdy_sem_addr);

        uint32_t* msg = reinterpret_cast<uint32_t*>(l1_ctrl);
        msg[0] = get_write_ptr(cb_pkt_0);
        msg[4] = get_write_ptr(cb_pkt_1);
        const uint32_t f_m = *reinterpret_cast<const volatile uint32_t*>(l1_ctrl + 16u);
        asm volatile("addi zero, %0, 0" :: "r"(f_m) : "memory");
        if (init0 > 0u) {
            noc_async_write(l1_ctrl, get_noc_addr(m0_x, m0_y, sync_l1_addr + 512u), 4u);
        }
        if (init1 > 0u) {
            noc_async_write(l1_ctrl + 16u, get_noc_addr(m1_x, m1_y, sync_l1_addr + 512u), 4u);
        }
        noc_async_write_barrier();
        if (init0 > 0u) {
            noc_semaphore_inc(m0_rdy_noc, init0);
        }
        if (init1 > 0u) {
            noc_semaphore_inc(m1_rdy_noc, init1);
        }
        noc_async_atomic_barrier();

        const uint32_t s_tb = get_tile_size(cb_s_in);
        uint32_t s_base = ssm_tile_off + vh * 16u;
        for (uint32_t b0 = 0u; b0 < 16u; b0 += 4u) {
            cb_reserve_back(cb_s_in, 4);
            uint32_t l_si = get_write_ptr(cb_s_in);
            if (pos0 != 0u) {
                for (uint32_t j = 0u; j < 4u; ++j) {
                    noc_async_read_page(s_base + b0 + j, s_ss, l_si + j * s_tb);
                }
                noc_async_read_barrier();
            } else {
                for (uint32_t j = 0u; j < 4u; ++j) {
                    zero_tile_bytes(l_si + j * s_tb, s_tb);
                }
                l1_fence_u32(l_si + 4u * s_tb - 4u);
            }
            cb_push_back(cb_s_in, 4);
        }

        const uint32_t z_tb = get_tile_size(cb_z_raw);
        for (uint32_t tm = 0u; tm < tm_cnt; ++tm) {
            uint32_t z_base = tm * 128u + vh * 4u;
            cb_reserve_back(cb_z_raw, 4);
            uint32_t lz = get_write_ptr(cb_z_raw);
            for (uint32_t d = 0u; d < 4u; ++d) {
                noc_async_read_page(z_base + d, s_z, lz + d * z_tb);
            }
            uint32_t is_odd = tm & 1u;
            uint32_t idx = tm >> 1;
            tt::CBIndex cb_pkt = is_odd ? cb_pkt_1 : cb_pkt_0;
            cb_reserve_back(cb_pkt, 18u);
            if (idx >= 2u) {
                noc_semaphore_inc(is_odd ? m1_rdy_noc : m0_rdy_noc, 1u);
                noc_async_atomic_barrier();
            }
            noc_semaphore_wait_min(is_odd ? arr1_ptr : arr0_ptr, idx + 1u);
            cb_push_back(cb_pkt, 18u);
            noc_async_read_barrier();
            cb_push_back(cb_z_raw, 4);
        }
        noc_semaphore_set(arr0_ptr, 0u);
        { const uint32_t _sf = *(arr0_ptr); asm volatile("addi zero, %0, 0" :: "r"(_sf) : "memory"); }
        noc_semaphore_set(arr1_ptr, 0u);
        { const uint32_t _sf = *(arr1_ptr); asm volatile("addi zero, %0, 0" :: "r"(_sf) : "memory"); }
        noc_async_write_barrier();
        noc_async_atomic_barrier();
    }
}

template <uint32_t COND, uint32_t IDX>
static constexpr uint32_t opt_ct_arg() {
    if constexpr (COND != 0u) {
        return get_compile_time_arg_val((COND - COND) + IDX);
    } else {
        return 0u;
    }
}

void kernel_main() {
    constexpr uint32_t stage = get_compile_time_arg_val(0);
    constexpr uint32_t tree_mode = opt_ct_arg<((stage == 0u || stage == 1u) ? 1u : 0u), 1u>();
    run_gdn_reader<stage, tree_mode>();
}
