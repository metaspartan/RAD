#include <cstdint>
#include "api/dataflow/dataflow_api.h"

namespace {

constexpr uint32_t CB_RAW = tt::CBIndex::c_0;
constexpr uint32_t CB_PREV = tt::CBIndex::c_1;
constexpr uint32_t CB_PREV_CS = tt::CBIndex::c_2;
constexpr uint32_t CB_SHIFT = tt::CBIndex::c_6;
constexpr uint32_t CB_ONES = tt::CBIndex::c_7;
constexpr uint32_t CB_CTRL = tt::CBIndex::c_11;
constexpr uint32_t CB_Z_IN = tt::CBIndex::c_12;
constexpr uint32_t CB_SN = tt::CBIndex::c_13;

FORCE_INLINE uint32_t tile_elem_off(uint32_t r, uint32_t c) {
    uint32_t face = ((r >> 4) << 1) | (c >> 4);
    return (face << 8) + ((r & 15u) << 4) + (c & 15u);
}

FORCE_INLINE void zero_tile(uint32_t l1_addr) {
    uint32_t* p = reinterpret_cast<uint32_t*>(l1_addr);
    for (uint32_t i = 0u; i < 512u; ++i) {
        p[i] = 0u;
    }
}

FORCE_INLINE void fill_tile_bf16(uint32_t l1_addr, uint16_t val) {
    uint32_t v32 = (static_cast<uint32_t>(val) << 16) | val;
    uint32_t* p = reinterpret_cast<uint32_t*>(l1_addr);
    for (uint32_t i = 0u; i < 512u; ++i) {
        p[i] = v32;
    }
}

FORCE_INLINE void zero_tile_row(uint16_t* dst, uint32_t dst_r) {
    uint32_t df = (dst_r >> 4) << 1;
    uint32_t dr = dst_r & 15u;
    uint32_t* d0 = reinterpret_cast<uint32_t*>(dst + (df << 8) + (dr << 4));
    uint32_t* d1 = reinterpret_cast<uint32_t*>(dst + ((df + 1u) << 8) + (dr << 4));
    for (uint32_t c = 0u; c < 8u; ++c) {
        d0[c] = 0u;
        d1[c] = 0u;
    }
}

FORCE_INLINE void copy_tile_row(const uint16_t* src, uint32_t src_r, uint16_t* dst, uint32_t dst_r) {
    uint32_t sf = (src_r >> 4) << 1;
    uint32_t df = (dst_r >> 4) << 1;
    uint32_t sr = src_r & 15u;
    uint32_t dr = dst_r & 15u;
    const uint32_t* s0 = reinterpret_cast<const uint32_t*>(src + (sf << 8) + (sr << 4));
    const uint32_t* s1 = reinterpret_cast<const uint32_t*>(src + ((sf + 1u) << 8) + (sr << 4));
    uint32_t* d0 = reinterpret_cast<uint32_t*>(dst + (df << 8) + (dr << 4));
    uint32_t* d1 = reinterpret_cast<uint32_t*>(dst + ((df + 1u) << 8) + (dr << 4));
    for (uint32_t c = 0u; c < 8u; ++c) {
        d0[c] = s0[c];
        d1[c] = s1[c];
    }
}

FORCE_INLINE uint32_t bfp8_byte_to_bf16_fast(
    uint32_t m,
    uint32_t exp,
    const uint8_t* lz_lut,
    const uint8_t* mant_lut
) {
    uint32_t mag = m & 0x7Fu;
    if (mag == 0u) {
        return 0u;
    }
    return ((m & 0x80u) << 8) | ((exp - lz_lut[mag]) << 7) | mant_lut[mag];
}

FORCE_INLINE void copy_bfp8_row_lut(
    const uint8_t* s8,
    uint32_t sr,
    uint16_t* dst,
    uint32_t dr,
    const uint8_t* lz_lut,
    const uint8_t* mant_lut
) {
    uint32_t sf0 = (sr >> 4) << 1;
    uint32_t sr16 = sr & 15u;
    uint32_t df0 = (dr >> 4) << 1;
    uint32_t dr16 = dr & 15u;
    for (uint32_t fh = 0u; fh < 2u; ++fh) {
        uint32_t exp = s8[((sf0 + fh) << 4) + sr16];
        const uint8_t* mp = s8 + 64u + ((sf0 + fh) << 8) + (sr16 << 4);
        uint16_t* dp = dst + ((df0 + fh) << 8) + (dr16 << 4);
        uint32_t* d32 = reinterpret_cast<uint32_t*>(dp);
        if (exp == 0u) {
            for (uint32_t c = 0u; c < 8u; ++c) {
                d32[c] = 0u;
            }
            continue;
        }
        if (exp >= 7u) {
            const uint32_t* mp32 = reinterpret_cast<const uint32_t*>(mp);
            for (uint32_t c = 0u; c < 4u; ++c) {
                uint32_t w = mp32[c];
                uint32_t b0 = bfp8_byte_to_bf16_fast(w & 0xFFu, exp, lz_lut, mant_lut);
                uint32_t b1 = bfp8_byte_to_bf16_fast((w >> 8) & 0xFFu, exp, lz_lut, mant_lut);
                uint32_t b2 = bfp8_byte_to_bf16_fast((w >> 16) & 0xFFu, exp, lz_lut, mant_lut);
                uint32_t b3 = bfp8_byte_to_bf16_fast(w >> 24, exp, lz_lut, mant_lut);
                d32[c << 1] = b0 | (b1 << 16);
                d32[(c << 1) + 1u] = b2 | (b3 << 16);
            }
            continue;
        }
        for (uint32_t c = 0u; c < 16u; ++c) {
            uint32_t m = mp[c];
            uint32_t mag = m & 0x7Fu;
            uint32_t lz = lz_lut[mag];
            if (mag == 0u || exp <= lz) {
                dp[c] = 0u;
            } else {
                dp[c] = static_cast<uint16_t>(((m & 0x80u) << 8) | ((exp - lz) << 7) | mant_lut[mag]);
            }
        }
    }
}

FORCE_INLINE void l1_fence_word(uint32_t addr) {
    const uint32_t v = *reinterpret_cast<const volatile uint32_t*>(addr);
    asm volatile("addi zero, %0, 0" :: "r"(v) : "memory");
}

}

void kernel_main() {
    constexpr uint32_t raw_bfp8 = get_compile_time_arg_val(0);
    constexpr auto s_ctrl_args = TensorAccessorArgs<1>();
    constexpr auto s_raw_args = TensorAccessorArgs<s_ctrl_args.next_compile_time_args_offset()>();
    constexpr auto s_cs_args = TensorAccessorArgs<s_raw_args.next_compile_time_args_offset()>();
    constexpr auto s_z_args = TensorAccessorArgs<s_cs_args.next_compile_time_args_offset()>();
    constexpr auto s_sn_args = TensorAccessorArgs<s_z_args.next_compile_time_args_offset()>();

    const uint32_t ctrl_addr = get_arg_val<uint32_t>(0);
    const uint32_t raw_addr = get_arg_val<uint32_t>(1);
    const uint32_t cs_addr = get_arg_val<uint32_t>(2);
    const uint32_t z_addr = get_arg_val<uint32_t>(3);
    const uint32_t sn_addr = get_arg_val<uint32_t>(4);
    const uint32_t me = get_arg_val<uint32_t>(5);
    const uint32_t n_makers = get_arg_val<uint32_t>(6);
    const uint32_t mt = get_arg_val<uint32_t>(7);
    const uint32_t cs_tile_off = get_arg_val<uint32_t>(8);

    constexpr uint32_t raw_tb = (raw_bfp8 != 0u) ? 1088u : 2048u;
    const uint32_t z_tb = get_tile_size(CB_Z_IN);
    const auto s_ctrl = TensorAccessor(s_ctrl_args, ctrl_addr);
    const auto s_raw = TensorAccessor(s_raw_args, raw_addr, raw_tb);
    const auto s_cs = TensorAccessor(s_cs_args, cs_addr, 2048u);
    const auto s_z = TensorAccessor(s_z_args, z_addr, z_tb);
    const auto s_sn = TensorAccessor(s_sn_args, sn_addr, 2048u);

    const uint32_t l1_ctrl = get_write_ptr(CB_CTRL);
    noc_async_read(s_ctrl.get_noc_addr(0u), l1_ctrl, 64u);

    cb_reserve_back(CB_SN, 4u);
    const uint32_t l_sn = get_write_ptr(CB_SN);
    for (uint32_t d = 0u; d < 4u; ++d) {
        noc_async_read_page(d, s_sn, l_sn + (d << 11));
    }

    uint8_t lz_lut[128];
    uint8_t mant_lut[128];
    lz_lut[0] = 8u;
    mant_lut[0] = 0u;
    for (uint32_t mag = 1u; mag < 128u; ++mag) {
        uint32_t lz = 0u;
        uint32_t v = mag;
        while ((v & 0x40u) == 0u) {
            v <<= 1;
            ++lz;
        }
        lz_lut[mag] = static_cast<uint8_t>(lz);
        mant_lut[mag] = static_cast<uint8_t>((v << 1) & 0x7Fu);
    }

    const uint32_t pcs_base = get_write_ptr(CB_PREV_CS);
    for (uint32_t t = 0u; t < 8u; ++t) {
        zero_tile(pcs_base + (t << 11));
    }
    l1_fence_word(pcs_base + (7u << 11) + 2044u);

    cb_reserve_back(CB_ONES, 1u);
    const uint32_t l_ones = get_write_ptr(CB_ONES);
    fill_tile_bf16(l_ones, 0x3F80u);
    l1_fence_word(l_ones + 2044u);
    cb_push_back(CB_ONES, 1u);

    cb_reserve_back(CB_SHIFT, 10u);
    const uint32_t l_sh = get_write_ptr(CB_SHIFT);
    for (uint32_t m = 0u; m < 10u; ++m) {
        zero_tile(l_sh + (m << 11));
    }
    uint16_t* id = reinterpret_cast<uint16_t*>(l_sh + (0u << 11));
    uint16_t* tril = reinterpret_cast<uint16_t*>(l_sh + (1u << 11));
    uint16_t* stril = reinterpret_cast<uint16_t*>(l_sh + (2u << 11));
    uint16_t* t2 = reinterpret_cast<uint16_t*>(l_sh + (3u << 11));
    uint16_t* col0_ones = reinterpret_cast<uint16_t*>(l_sh + (4u << 11));
    uint16_t* row0_ones = reinterpret_cast<uint16_t*>(l_sh + (5u << 11));
    uint16_t* row1_ones = reinterpret_cast<uint16_t*>(l_sh + (6u << 11));
    uint16_t* sel_col0 = reinterpret_cast<uint16_t*>(l_sh + (7u << 11));
    uint16_t* sel_col1 = reinterpret_cast<uint16_t*>(l_sh + (8u << 11));
    for (uint32_t r = 0u; r < 32u; ++r) {
        id[tile_elem_off(r, r)] = 0x3F80u;
        tril[tile_elem_off(r, r)] = 0x3F80u;
        col0_ones[tile_elem_off(r, 0u)] = 0x3F80u;
        row0_ones[tile_elem_off(0u, r)] = 0x3F80u;
        row1_ones[tile_elem_off(1u, r)] = 0x3F80u;
        for (uint32_t c = 0u; c < r; ++c) {
            uint32_t off = tile_elem_off(r, c);
            tril[off] = 0x3F80u;
            stril[off] = 0x3F80u;
        }
    }
    t2[tile_elem_off(0u, 31u)] = 0x3F80u;
    sel_col0[tile_elem_off(0u, 0u)] = 0x3F80u;
    sel_col1[tile_elem_off(1u, 0u)] = 0x3F80u;
    l1_fence_word(l_sh + (9u << 11) + 2044u);
    cb_push_back(CB_SHIFT, 10u);

    noc_async_read_barrier();
    invalidate_l1_cache();
    cb_push_back(CB_SN, 4u);

    const uint32_t pos0 = reinterpret_cast<const volatile uint32_t*>(l1_ctrl)[1];
    const uint32_t l_prev_stage = get_write_ptr(CB_PREV);

    const uint32_t total_pieces = mt << 4;
    for (uint32_t i = me; i < total_pieces; i += n_makers) {
        const uint32_t tm = i >> 4;
        const uint32_t kh = i & 15u;
        const uint32_t vh0 = kh;
        const uint32_t vh1 = kh + 16u;
        const uint32_t base_cur = tm << 8;

        cb_reserve_back(CB_RAW, 16u);
        const uint32_t l_raw = get_write_ptr(CB_RAW);
        for (uint32_t d = 0u; d < 4u; ++d) {
            noc_async_read_page(base_cur + (kh << 2) + d, s_raw, l_raw + d * raw_tb);
            noc_async_read_page(base_cur + 64u + (kh << 2) + d, s_raw, l_raw + (4u + d) * raw_tb);
            noc_async_read_page(base_cur + 128u + (vh0 << 2) + d, s_raw, l_raw + (8u + d) * raw_tb);
            noc_async_read_page(base_cur + 128u + (vh1 << 2) + d, s_raw, l_raw + (12u + d) * raw_tb);
        }

        if (tm > 0u) {
            const uint32_t base_prev = (tm - 1u) << 8;
            for (uint32_t d = 0u; d < 4u; ++d) {
                noc_async_read_page(base_prev + (kh << 2) + d, s_raw, l_prev_stage + d * raw_tb);
                noc_async_read_page(base_prev + 64u + (kh << 2) + d, s_raw, l_prev_stage + (4u + d) * raw_tb);
                noc_async_read_page(base_prev + 128u + (vh0 << 2) + d, s_raw, l_prev_stage + (8u + d) * raw_tb);
                noc_async_read_page(base_prev + 128u + (vh1 << 2) + d, s_raw, l_prev_stage + (12u + d) * raw_tb);
            }
            noc_async_read_barrier();
            invalidate_l1_cache();
            cb_push_back(CB_RAW, 16u);

            for (uint32_t half_blk = 0u; half_blk < 2u; ++half_blk) {
                cb_reserve_back(CB_PREV_CS, 4u);
                const uint32_t l_pcs = get_write_ptr(CB_PREV_CS);
                for (uint32_t p = 0u; p < 4u; ++p) {
                    uint16_t* dst = reinterpret_cast<uint16_t*>(l_pcs + (p << 11));
                    uint32_t t0_idx = (half_blk << 3) + (p << 1);
                    for (uint32_t sub = 0u; sub < 2u; ++sub) {
                        uint32_t src_addr = l_prev_stage + (t0_idx + sub) * raw_tb;
                        uint32_t dr_base = (sub << 2) + 1u;
                        for (uint32_t r = 0u; r < 3u; ++r) {
                            if constexpr (raw_bfp8 != 0u) {
                                copy_bfp8_row_lut(reinterpret_cast<const uint8_t*>(src_addr), 29u + r, dst, dr_base + r, lz_lut, mant_lut);
                            } else {
                                copy_tile_row(reinterpret_cast<const uint16_t*>(src_addr), 29u + r, dst, dr_base + r);
                            }
                        }
                    }
                }
                l1_fence_word(l_pcs + (3u << 11) + 764u);
                cb_push_back(CB_PREV_CS, 4u);
            }
        } else if (pos0 != 0u) {
            for (uint32_t d = 0u; d < 4u; ++d) {
                noc_async_read_page(cs_tile_off + (kh << 2) + d, s_cs, l_prev_stage + (d << 11));
                noc_async_read_page(cs_tile_off + 64u + (kh << 2) + d, s_cs, l_prev_stage + ((4u + d) << 11));
                noc_async_read_page(cs_tile_off + 128u + (vh0 << 2) + d, s_cs, l_prev_stage + ((8u + d) << 11));
                noc_async_read_page(cs_tile_off + 128u + (vh1 << 2) + d, s_cs, l_prev_stage + ((12u + d) << 11));
            }
            noc_async_read_barrier();
            invalidate_l1_cache();
            cb_push_back(CB_RAW, 16u);

            for (uint32_t half_blk = 0u; half_blk < 2u; ++half_blk) {
                cb_reserve_back(CB_PREV_CS, 4u);
                const uint32_t l_pcs = get_write_ptr(CB_PREV_CS);
                for (uint32_t p = 0u; p < 4u; ++p) {
                    uint16_t* dst = reinterpret_cast<uint16_t*>(l_pcs + (p << 11));
                    uint32_t t0_idx = (half_blk << 3) + (p << 1);
                    for (uint32_t sub = 0u; sub < 2u; ++sub) {
                        const uint16_t* src = reinterpret_cast<const uint16_t*>(l_prev_stage + ((t0_idx + sub) << 11));
                        uint32_t dr_base = (sub << 2) + 1u;
                        for (uint32_t r = 0u; r < 3u; ++r) {
                            copy_tile_row(src, r, dst, dr_base + r);
                        }
                    }
                }
                l1_fence_word(l_pcs + (3u << 11) + 764u);
                cb_push_back(CB_PREV_CS, 4u);
            }
        } else {
            noc_async_read_barrier();
            cb_push_back(CB_RAW, 16u);
            for (uint32_t half_blk = 0u; half_blk < 2u; ++half_blk) {
                cb_reserve_back(CB_PREV_CS, 4u);
                const uint32_t l_pcs = get_write_ptr(CB_PREV_CS);
                for (uint32_t p = 0u; p < 4u; ++p) {
                    uint16_t* dst = reinterpret_cast<uint16_t*>(l_pcs + (p << 11));
                    for (uint32_t r = 1u; r < 4u; ++r) {
                        zero_tile_row(dst, r);
                        zero_tile_row(dst, 4u + r);
                    }
                }
                l1_fence_word(l_pcs + (3u << 11) + 764u);
                cb_push_back(CB_PREV_CS, 4u);
            }
        }

        cb_reserve_back(CB_Z_IN, 8u);
        const uint32_t l_z = get_write_ptr(CB_Z_IN);
        const uint32_t z_row_base = tm << 7;
        for (uint32_t d = 0u; d < 4u; ++d) {
            noc_async_read_page(z_row_base + (vh0 << 2) + d, s_z, l_z + d * z_tb);
            noc_async_read_page(z_row_base + (vh1 << 2) + d, s_z, l_z + (4u + d) * z_tb);
        }
        noc_async_read_barrier();
        cb_push_back(CB_Z_IN, 8u);
    }
}
