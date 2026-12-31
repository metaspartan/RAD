#pragma once
#include <cstdint>
#include "api/dataflow/dataflow_api.h"

static inline uint32_t bh_tile_off(uint32_t r, uint32_t c) {
    uint32_t face = ((r >> 4) << 1) | (c >> 4);
    return (face << 8) + ((r & 15u) << 4) + (c & 15u);
}

static inline uint16_t bh_f32_to_bf16(float f) {
    uint32_t u;
    __builtin_memcpy(&u, &f, 4);
    uint32_t lsb = (u >> 16) & 1u;
    u += 0x7FFFu + lsb;
    return static_cast<uint16_t>(u >> 16);
}

static inline uint16_t bh_u32_to_bf16(uint32_t u) {
    uint32_t lsb = (u >> 16) & 1u;
    u += 0x7FFFu + lsb;
    return static_cast<uint16_t>(u >> 16);
}

static inline float bh_bf16_to_f32(uint16_t b) {
    uint32_t u = static_cast<uint32_t>(b) << 16;
    float f;
    __builtin_memcpy(&f, &u, 4);
    return f;
}

static inline uint32_t bh_bf16_to_u32(uint16_t b) {
    return static_cast<uint32_t>(b) << 16;
}

static inline float bh_u32_as_f32(uint32_t u) {
    float f;
    __builtin_memcpy(&f, &u, 4);
    return f;
}

static inline uint32_t bh_f32_as_u32(float f) {
    uint32_t u;
    __builtin_memcpy(&u, &f, 4);
    return u;
}

static inline void bh_zero_l1_u32(uint32_t l1_addr, uint32_t n_words) {
    uint32_t* p = reinterpret_cast<uint32_t*>(l1_addr);
    for (uint32_t i = 0u; i < n_words; ++i) {
        p[i] = 0u;
    }
}

static inline void bh_fill_tile_bf16(uint32_t l1_addr, uint16_t val) {
    uint32_t v32 = (static_cast<uint32_t>(val) << 16) | val;
    uint32_t* p = reinterpret_cast<uint32_t*>(l1_addr);
    for (uint32_t i = 0u; i < 512u; ++i) {
        p[i] = v32;
    }
}

static inline float bh_fast_exp(float x) {
    if (x < -87.0f) return 0.0f;
    if (x > 88.0f) x = 88.0f;
    float z = x * 1.4426950408889634f;
    int32_t n = static_cast<int32_t>(z);
    if (z < 0.0f && static_cast<float>(n) != z) --n;
    float f = x - static_cast<float>(n) * 0.6931471805599453f;
    float p = 1.0f + f * (1.0f + f * (0.5f + f * (0.16666667f + f * (0.041666668f + f * 0.008333334f))));
    uint32_t su = static_cast<uint32_t>(n + 127) << 23;
    return p * bh_u32_as_f32(su);
}

static inline float bh_fast_silu(float x) {
    return x / (1.0f + bh_fast_exp(-x));
}

static inline float bh_fast_tanh(float x) {
    if (x > 10.0f) return 1.0f;
    if (x < -10.0f) return -1.0f;
    float e2 = bh_fast_exp(2.0f * x);
    return (e2 - 1.0f) / (e2 + 1.0f);
}

static inline float bh_fast_gelu(float x) {
    float u = 0.7978845608f * (x + 0.044715f * x * x * x);
    return 0.5f * x * (1.0f + bh_fast_tanh(u));
}

static inline float bh_fast_sqrt(float x) {
    if (x <= 0.0f) return 0.0f;
    uint32_t u = bh_f32_as_u32(x);
    u = 0x1FBD1DF5u + (u >> 1);
    float y = bh_u32_as_f32(u);
    y = 0.5f * (y + x / y);
    y = 0.5f * (y + x / y);
    y = 0.5f * (y + x / y);
    return y;
}

static inline float bh_fast_rsqrt(float x) {
    if (x <= 0.0f) return 0.0f;
    return 1.0f / bh_fast_sqrt(x);
}

static inline float bh_fast_sin(float x) {
    constexpr float INV_TWO_PI = 0.15915494309189535f;
    constexpr float TWO_PI = 6.283185307179586f;
    constexpr float PI = 3.141592653589793f;
    constexpr float HALF_PI = 1.5707963267948966f;
    int32_t k = static_cast<int32_t>(x * INV_TWO_PI + (x >= 0.0f ? 0.5f : -0.5f));
    x -= static_cast<float>(k) * TWO_PI;
    if (x > HALF_PI) x = PI - x;
    else if (x < -HALF_PI) x = -PI - x;
    float x2 = x * x;
    return x * (1.0f + x2 * (-0.16666667f + x2 * (0.008333334f + x2 * (-0.0001984127f + x2 * 2.7557319e-6f))));
}

struct BhPageCache {
    uint32_t l1_addr;
    uint32_t cached_page;
};

template <typename Acc>
static inline void bh_read_f32_cached(
    const Acc& acc,
    uint32_t elem_start,
    uint32_t count,
    uint32_t* dst_u32,
    BhPageCache& pc) {
    uint32_t cur = elem_start;
    uint32_t rem = count;
    uint32_t out_i = 0u;
    const uint32_t* page_ptr = reinterpret_cast<const uint32_t*>(pc.l1_addr);
    while (rem > 0u) {
        uint32_t page = cur >> 9;
        uint32_t off = cur & 511u;
        uint32_t take = 512u - off;
        if (take > rem) take = rem;
        if (page != pc.cached_page) {
            noc_async_read_page(page, acc, pc.l1_addr);
            noc_async_read_barrier();
            pc.cached_page = page;
        }
        for (uint32_t i = 0u; i < take; ++i) {
            dst_u32[out_i + i] = page_ptr[off + i];
        }
        cur += take;
        out_i += take;
        rem -= take;
    }
}

template <typename Acc>
static inline float bh_read_f32_elem(
    const Acc& acc,
    uint32_t elem_idx,
    BhPageCache& pc) {
    uint32_t page = elem_idx >> 9;
    uint32_t off = elem_idx & 511u;
    if (page != pc.cached_page) {
        noc_async_read_page(page, acc, pc.l1_addr);
        noc_async_read_barrier();
        pc.cached_page = page;
    }
    const uint32_t* page_ptr = reinterpret_cast<const uint32_t*>(pc.l1_addr);
    return bh_u32_as_f32(page_ptr[off]);
}

template <typename Acc>
static inline void bh_write_f32_span(
    const Acc& acc,
    uint32_t elem_start,
    uint32_t count,
    const uint32_t* src_u32,
    uint32_t stage_l1) {
    uint32_t cur = elem_start;
    uint32_t rem = count;
    uint32_t in_i = 0u;
    uint32_t* stg = reinterpret_cast<uint32_t*>(stage_l1);
    while (rem > 0u) {
        uint32_t page = cur >> 9;
        uint32_t off = cur & 511u;
        uint32_t take = 512u - off;
        if (take > rem) take = rem;
        if ((off & 15u) == 0u && (take & 15u) == 0u) {
            for (uint32_t i = 0u; i < take; ++i) {
                stg[i] = src_u32[in_i + i];
            }
            noc_async_write(stage_l1, acc.get_noc_addr(page, off << 2), take << 2);
            noc_async_write_barrier();
        } else {
            noc_async_read_page(page, acc, stage_l1);
            noc_async_read_barrier();
            for (uint32_t i = 0u; i < take; ++i) {
                stg[off + i] = src_u32[in_i + i];
            }
            noc_async_write_page(page, acc, stage_l1);
            noc_async_write_barrier();
        }
        cur += take;
        in_i += take;
        rem -= take;
    }
}
