#include <cstdint>
#include "api/dataflow/dataflow_api.h"

namespace {

constexpr uint32_t CB_Z = tt::CBIndex::c_3;
constexpr uint32_t CB_CTRL_WR = tt::CBIndex::c_12;
constexpr uint32_t CB_CS_TMP = tt::CBIndex::c_13;
constexpr uint32_t CB_OUT = tt::CBIndex::c_17;
constexpr uint32_t CB_S_WR = tt::CBIndex::c_19;

FORCE_INLINE void zero_tile_bf16(uint32_t l1_addr) {
    uint32_t* p = reinterpret_cast<uint32_t*>(l1_addr);
    for (uint32_t i = 0u; i < 512u; ++i) {
        p[i] = 0u;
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

FORCE_INLINE void copy_bfp8_row_to_bf16_row(const uint8_t* s8, uint32_t sr, uint16_t* dst, uint32_t dr) {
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

FORCE_INLINE void l1_fence_word(uint32_t addr) {
    const uint32_t v = *reinterpret_cast<const volatile uint32_t*>(addr);
    asm volatile("addi zero, %0, 0" :: "r"(v) : "memory");
}

}

void kernel_main() {
    constexpr uint32_t raw_bfp8 = get_compile_time_arg_val(0);
    constexpr auto s_ctrl_args = TensorAccessorArgs<1>();
    constexpr auto s_raw_args = TensorAccessorArgs<s_ctrl_args.next_compile_time_args_offset()>();
    constexpr auto s_z_args = TensorAccessorArgs<s_raw_args.next_compile_time_args_offset()>();
    constexpr auto s_cs_args = TensorAccessorArgs<s_z_args.next_compile_time_args_offset()>();
    constexpr auto s_ss_args = TensorAccessorArgs<s_cs_args.next_compile_time_args_offset()>();
    constexpr auto s_out_args = TensorAccessorArgs<s_ss_args.next_compile_time_args_offset()>();

    const uint32_t ctrl_addr = get_arg_val<uint32_t>(0);
    const uint32_t raw_addr = get_arg_val<uint32_t>(1);
    const uint32_t z_addr = get_arg_val<uint32_t>(2);
    const uint32_t cs_addr = get_arg_val<uint32_t>(3);
    const uint32_t ss_addr = get_arg_val<uint32_t>(4);
    const uint32_t out_addr = get_arg_val<uint32_t>(5);
    const uint32_t vh = get_arg_val<uint32_t>(6);
    const uint32_t mt = get_arg_val<uint32_t>(7);
    const uint32_t cs_tile_off = get_arg_val<uint32_t>(8);
    const uint32_t ssm_tile_off = get_arg_val<uint32_t>(9);

    constexpr uint32_t raw_tb = (raw_bfp8 != 0u) ? 1088u : 2048u;
    const uint32_t z_tb = get_tile_size(CB_Z);
    const uint32_t out_tb = get_tile_size(CB_OUT);

    const auto s_ctrl = TensorAccessor(s_ctrl_args, ctrl_addr);
    const auto s_raw = TensorAccessor(s_raw_args, raw_addr, raw_tb);
    const auto s_z = TensorAccessor(s_z_args, z_addr, z_tb);
    const auto s_cs = TensorAccessor(s_cs_args, cs_addr, 2048u);
    const auto s_ss = TensorAccessor(s_ss_args, ss_addr, 2048u);
    const auto s_out = TensorAccessor(s_out_args, out_addr, out_tb);

    const uint32_t l_ctrl = get_write_ptr(CB_CTRL_WR);
    noc_async_read(s_ctrl.get_noc_addr(0u), l_ctrl, 64u);

    if (mt > 0u) {
        cb_reserve_back(CB_Z, 4u);
        const uint32_t l_z0 = get_write_ptr(CB_Z);
        for (uint32_t d = 0u; d < 4u; ++d) {
            noc_async_read_page((vh << 2) + d, s_z, l_z0 + d * z_tb);
        }
    }
    noc_async_read_barrier();
    invalidate_l1_cache();
    if (mt > 0u) {
        cb_push_back(CB_Z, 4u);
    }

    uint32_t m_valid = reinterpret_cast<const volatile uint32_t*>(l_ctrl)[0];
    const uint32_t pos0 = reinterpret_cast<const volatile uint32_t*>(l_ctrl)[1];
    const uint32_t max_tok = mt << 5;
    if (m_valid > max_tok) {
        m_valid = max_tok;
    }

    uint32_t tds[8];
    if (vh < 16u) {
        for (uint32_t d = 0u; d < 4u; ++d) {
            tds[d] = (vh << 2) + d;
            tds[4u + d] = 128u + (vh << 2) + d;
        }
    } else {
        for (uint32_t d = 0u; d < 4u; ++d) {
            tds[d] = 64u + ((vh - 16u) << 2) + d;
            tds[4u + d] = 128u + (vh << 2) + d;
        }
    }

    const uint32_t cs_base = get_write_ptr(CB_CS_TMP);
    const uint32_t stage0 = cs_base + (8u << 11);
    const uint32_t stage1 = cs_base + (9u << 11);

    if (m_valid > 0u) {
        const uint32_t last_tm = (m_valid - 1u) >> 5;
        const uint32_t last_r = (m_valid - 1u) & 31u;
        for (uint32_t idx = 0u; idx < 8u; ++idx) {
            const uint32_t td = tds[idx];
            const uint32_t dst_addr = cs_base + (idx << 11);
            zero_tile_bf16(dst_addr);
            noc_async_read_page((last_tm << 8) + td, s_raw, stage0);
            if (last_r < 2u) {
                if (last_tm > 0u) {
                    noc_async_read_page(((last_tm - 1u) << 8) + td, s_raw, stage1);
                } else if (pos0 != 0u) {
                    noc_async_read_page(cs_tile_off + td, s_cs, stage1);
                }
            }
            noc_async_read_barrier();
            invalidate_l1_cache();

            uint16_t* dst_p = reinterpret_cast<uint16_t*>(dst_addr);
            for (uint32_t tap = 0u; tap < 3u; ++tap) {
                int32_t st = static_cast<int32_t>(m_valid) - 3 + static_cast<int32_t>(tap);
                if (st < 0) {
                    if (pos0 != 0u) {
                        copy_tile_row(reinterpret_cast<const uint16_t*>(stage1), static_cast<uint32_t>(st + 3), dst_p, tap);
                    }
                } else {
                    uint32_t stm = static_cast<uint32_t>(st) >> 5;
                    uint32_t sr = static_cast<uint32_t>(st) & 31u;
                    uint32_t src_addr = (stm == last_tm) ? stage0 : stage1;
                    if constexpr (raw_bfp8 != 0u) {
                        copy_bfp8_row_to_bf16_row(reinterpret_cast<const uint8_t*>(src_addr), sr, dst_p, tap);
                    } else {
                        copy_tile_row(reinterpret_cast<const uint16_t*>(src_addr), sr, dst_p, tap);
                    }
                }
            }
            l1_fence_word(dst_addr + 2044u);
        }
    }

    for (uint32_t tm = 0u; tm < mt; ++tm) {
        if (tm + 1u < mt) {
            cb_reserve_back(CB_Z, 4u);
            const uint32_t l_zn = get_write_ptr(CB_Z);
            const uint32_t z_base = ((tm + 1u) << 7) + (vh << 2);
            for (uint32_t d = 0u; d < 4u; ++d) {
                noc_async_read_page(z_base + d, s_z, l_zn + d * z_tb);
            }
        }
        const uint32_t out_base = (tm << 7) + (vh << 2);
        cb_wait_front(CB_OUT, 4u);
        const uint32_t l_out = get_read_ptr(CB_OUT);
        for (uint32_t d = 0u; d < 4u; ++d) {
            noc_async_write_page(out_base + d, s_out, l_out + d * out_tb);
        }
        noc_async_writes_flushed();
        cb_pop_front(CB_OUT, 4u);
        if (tm + 1u < mt) {
            noc_async_read_barrier();
            cb_push_back(CB_Z, 4u);
        }
    }

    if (mt > 0u) {
        const uint32_t s_base = ssm_tile_off + (vh << 4);
        for (uint32_t b0 = 0u; b0 < 16u; b0 += 4u) {
            cb_wait_front(CB_S_WR, 4u);
            const uint32_t l_sw = get_read_ptr(CB_S_WR);
            for (uint32_t j = 0u; j < 4u; ++j) {
                noc_async_write_page(s_base + b0 + j, s_ss, l_sw + (j << 11));
            }
            noc_async_writes_flushed();
            cb_pop_front(CB_S_WR, 4u);
        }
    }

    if (m_valid > 0u) {
        for (uint32_t idx = 0u; idx < 8u; ++idx) {
            noc_async_write_page(cs_tile_off + tds[idx], s_cs, cs_base + (idx << 11));
        }
        noc_async_writes_flushed();
    }
    noc_async_write_barrier();
}
