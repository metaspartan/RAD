#include <cstdint>
#include "api/dataflow/dataflow_api.h"

namespace {

constexpr uint32_t STREAMS = 4u;
constexpr uint32_t RANK = 8u;
constexpr uint32_t PARTS = 64u;

constexpr uint32_t CB_H = tt::CBIndex::c_0;
constexpr uint32_t CB_Y = tt::CBIndex::c_1;
constexpr uint32_t CB_TAKE = tt::CBIndex::c_2;
constexpr uint32_t CB_REDUCE_IN = tt::CBIndex::c_7;
constexpr uint32_t CB_FACTORS = tt::CBIndex::c_8;
constexpr uint32_t CB_Z0 = tt::CBIndex::c_9;
constexpr uint32_t CB_RL = tt::CBIndex::c_10;
constexpr uint32_t CB_DOWN1 = tt::CBIndex::c_11;
constexpr uint32_t CB_UP1 = tt::CBIndex::c_12;
constexpr uint32_t CB_SQUARES = tt::CBIndex::c_18;
constexpr uint32_t CB_PARTS0 = tt::CBIndex::c_19;
constexpr uint32_t CB_INVERSE = tt::CBIndex::c_20;
constexpr uint32_t CB_MIXED = tt::CBIndex::c_21;
constexpr uint32_t CB_TAKEN = tt::CBIndex::c_23;
constexpr uint32_t CB_Z1 = tt::CBIndex::c_24;
constexpr uint32_t CB_TAKE_ROOT = tt::CBIndex::c_25;
constexpr uint32_t CB_Y_SCR = tt::CBIndex::c_27;

template <uint32_t READS, uint32_t TAKES, uint32_t SUM_ROW8>
FORCE_INLINE void decode_hc_role(uint32_t& role, uint32_t& id) {
    const uint32_t lx = get_absolute_logical_x();
    const uint32_t ly = get_absolute_logical_y();
    if (lx < 8u && ly < 8u) {
        role = 0u;
        id = (ly << 3) + lx;
        return;
    }
    if constexpr (READS != 0u) {
        constexpr uint32_t sums = RANK + ((TAKES != 0u) ? 1u : 0u);
        if (lx == 8u && ly == 0u) {
            role = 1u;
            id = 0u;
            return;
        }
        if constexpr (SUM_ROW8 != 0u) {
            if (ly == 8u && lx < sums) {
                role = 2u;
                id = lx;
                return;
            }
        } else {
            if (lx == 8u && ly >= 1u && ly <= 7u) {
                role = 2u;
                id = ly - 1u;
                return;
            }
            if (lx == 9u && ly < (sums - 7u)) {
                role = 2u;
                id = 7u + ly;
                return;
            }
        }
    }
    role = 3u;
    id = 0u;
}

FORCE_INLINE void l1_fence(uint32_t addr) {
    const uint32_t v = *reinterpret_cast<const volatile uint32_t*>(addr);
    asm volatile("addi zero, %0, 0" :: "r"(v) : "memory");
}

FORCE_INLINE uint32_t wall_clock() {
    return *reinterpret_cast<volatile tt_reg_ptr uint32_t*>(RISCV_DEBUG_REG_WALL_CLOCK_L);
}

FORCE_INLINE void set_read_vc(uint32_t vc) {
    while (!noc_cmd_buf_ready(noc_index, read_cmd_buf)) {
    }
    NOC_CMD_BUF_WRITE_REG(
        noc_index,
        read_cmd_buf,
        NOC_CTRL,
        NOC_CMD_CPY | NOC_CMD_RD | NOC_CMD_RESP_MARKED | NOC_CMD_VC_STATIC | NOC_CMD_STATIC_VC(vc)
    );
}

FORCE_INLINE void set_read_trid_safe(uint32_t trid) {
    while (!noc_cmd_buf_ready(noc_index, read_cmd_buf)) {
    }
    noc_async_read_set_trid(trid);
}

FORCE_INLINE bool trid_done(uint32_t trid) {
    return noc_cmd_buf_ready(noc_index, read_cmd_buf) &&
           ncrisc_noc_read_with_transaction_id_flushed(noc_index, trid);
}

FORCE_INLINE uint64_t core_noc_addr(uint32_t xy, uint32_t l1_addr) {
    return get_noc_addr(xy >> 8, xy & 0xFFu, l1_addr);
}

FORCE_INLINE uint64_t rect_mcast_addr(uint32_t xy0, uint32_t xy1, uint32_t l1_addr) {
    const uint32_t x0 = xy0 >> 8;
    const uint32_t y0 = xy0 & 0xFFu;
    const uint32_t x1 = xy1 >> 8;
    const uint32_t y1 = xy1 & 0xFFu;
    return (noc_index == 0u) ? get_noc_multicast_addr(x0, y0, x1, y1, l1_addr)
                             : get_noc_multicast_addr(x1, y1, x0, y0, l1_addr);
}

FORCE_INLINE void bh_mcast_write(uint32_t src, uint64_t dst, uint32_t bytes, uint32_t dests) {
    ncrisc_noc_fast_write_any_len<noc_mode>(
        noc_index,
        write_cmd_buf,
        src,
        dst,
        bytes,
        NOC_MULTICAST_WRITE_VC,
        true,
        false,
        dests,
        false
    );
}

template <uint32_t TALL>
FORCE_INLINE void read_bf16_32_to_tall(uint64_t src_noc, uint32_t dst) {
    if constexpr (TALL == 32u) {
        noc_async_read_one_packet(src_noc, dst, 2048u);
    } else if constexpr (TALL == 16u) {
        noc_async_read_one_packet(src_noc, dst, 1024u);
    } else {
        noc_async_read_one_packet(src_noc, dst, 256u);
        noc_async_read_one_packet(src_noc + 512u, dst + 256u, 256u);
    }
}

FORCE_INLINE uint16_t bfp8_elem_to_bf16(uint8_t exp_val, uint8_t m_val) {
    const uint32_t mag = m_val & 0x7Fu;
    if (mag == 0u || exp_val == 0u) {
        return 0u;
    }
    const uint32_t lz = static_cast<uint32_t>(__builtin_clz(mag)) - 25u;
    const int32_t exp_out = static_cast<int32_t>(exp_val) - static_cast<int32_t>(lz);
    if (exp_out <= 0) {
        return 0u;
    }
    const uint32_t frac = (mag << (lz + 1u)) & 0x7Fu;
    const uint32_t sign = (static_cast<uint32_t>(m_val) & 0x80u) << 8;
    return static_cast<uint16_t>(sign | (static_cast<uint32_t>(exp_out) << 7) | frac);
}

template <uint32_t TALL>
static inline void unpack_bfp8_32_to_bf16_tall(uint32_t src_1088, uint32_t dst) {
    constexpr uint32_t N_FACES = (TALL == 32u) ? 4u : 2u;
    constexpr uint32_t ROWS_PER_FACE = (TALL == 32u) ? 16u : TALL;
    constexpr uint32_t FACE_U16_SHIFT = (TALL == 8u) ? 7u : 8u;
    constexpr uint32_t DST_BYTES = TALL * 64u;
    const uint8_t* s = reinterpret_cast<const uint8_t*>(src_1088);
    uint16_t* d = reinterpret_cast<uint16_t*>(dst);
    for (uint32_t f = 0u; f < N_FACES; ++f) {
        const uint8_t* exp_p = s + (f << 4);
        const uint8_t* man_p = s + 64u + (f << 8);
        uint16_t* d_face = d + (f << FACE_U16_SHIFT);
        for (uint32_t r = 0u; r < ROWS_PER_FACE; ++r) {
            const uint8_t ev = exp_p[r];
            const uint8_t* mr = man_p + (r << 4);
            uint16_t* dr = d_face + (r << 4);
            for (uint32_t c = 0u; c < 16u; ++c) {
                dr[c] = bfp8_elem_to_bf16(ev, mr[c]);
            }
        }
    }
    l1_fence(dst + DST_BYTES - 4u);
}

}

void kernel_main() {
    constexpr uint32_t update_mode = get_compile_time_arg_val(0);
    constexpr uint32_t ys = get_compile_time_arg_val(1);
    constexpr uint32_t reads = get_compile_time_arg_val(2);
    constexpr uint32_t takes = get_compile_time_arg_val(3);
    constexpr uint32_t has_sh_gated = get_compile_time_arg_val(4);
    constexpr uint32_t y_is_bfp8 = get_compile_time_arg_val(5);
    constexpr uint32_t import_bf16 = get_compile_time_arg_val(6);
    constexpr uint32_t use_l1_take0 = get_compile_time_arg_val(7);
    constexpr uint32_t down_tb = get_compile_time_arg_val(8);
    constexpr uint32_t up_tb = get_compile_time_arg_val(9);
    constexpr uint32_t pace1 = get_compile_time_arg_val(10);
    constexpr uint32_t pace2 = get_compile_time_arg_val(11);
    constexpr uint32_t pace3 = get_compile_time_arg_val(12);
    constexpr uint32_t write_take_dram = get_compile_time_arg_val(13);
    constexpr uint32_t sum_row8 = get_compile_time_arg_val(14);
    constexpr uint32_t tall = get_compile_time_arg_val(15);
    static_assert(tall == 8u || tall == 16u || tall == 32u);

    constexpr uint32_t BF16_SHIFT = (tall == 32u) ? 11u : ((tall == 16u) ? 10u : 9u);
    constexpr uint32_t FP32_SHIFT = (tall == 32u) ? 12u : ((tall == 16u) ? 11u : 10u);
    constexpr uint32_t BF16_TB = 1u << BF16_SHIFT;
    constexpr uint32_t FP32_TB = 1u << FP32_SHIFT;
    constexpr uint32_t STATE_STREAMS_BYTES = STREAMS * FP32_TB;
    constexpr uint32_t STATE_TAKE_BYTES = FP32_TB;
    constexpr uint32_t STATE_TAKE_L1_BYTES = (tall == 32u) ? FP32_TB : (FP32_TB >> 1);
    constexpr uint32_t SQ_SHIFT = FP32_SHIFT - 2u;
    constexpr uint32_t SQ_BYTES = FP32_TB >> 2;
    constexpr uint32_t FAC_DATA_BYTES = FP32_TB >> 1;
    constexpr uint32_t FAC_MCAST_BYTES = FAC_DATA_BYTES + 64u;
    constexpr uint32_t Z_HALF_BYTES = 4u * BF16_TB;
    constexpr uint32_t Z_MCAST_BYTES = Z_HALF_BYTES + 64u;

    uint32_t role = 3u;
    uint32_t id = 0u;
    decode_hc_role<reads, takes, sum_row8>(role, id);
    if (role == 3u) {
        return;
    }

    constexpr bool adds = (update_mode == 1u);
    constexpr bool begins = (update_mode == 2u);
    constexpr uint32_t take_cnt = (has_sh_gated != 0u) ? (ys - 1u) : ys;

    constexpr auto s_h_args = TensorAccessorArgs<16>();
    constexpr auto s_y0_args = TensorAccessorArgs<s_h_args.next_compile_time_args_offset()>();
    constexpr auto s_y1_args = TensorAccessorArgs<s_y0_args.next_compile_time_args_offset()>();
    constexpr auto s_y2_args = TensorAccessorArgs<s_y1_args.next_compile_time_args_offset()>();
    constexpr auto s_take0_args = TensorAccessorArgs<s_y2_args.next_compile_time_args_offset()>();
    constexpr auto s_take1_args = TensorAccessorArgs<s_take0_args.next_compile_time_args_offset()>();
    constexpr auto s_rl_args = TensorAccessorArgs<s_take1_args.next_compile_time_args_offset()>();
    constexpr auto s_down_args = TensorAccessorArgs<s_rl_args.next_compile_time_args_offset()>();
    constexpr auto s_take_out_args = TensorAccessorArgs<s_down_args.next_compile_time_args_offset()>();

    const uint32_t state_l1_addr = get_common_arg_val<uint32_t>(0);
    const uint32_t st_imp_addr = get_common_arg_val<uint32_t>(1);
    const uint32_t y0_addr = get_common_arg_val<uint32_t>(2);
    const uint32_t y1_addr = get_common_arg_val<uint32_t>(3);
    const uint32_t y2_addr = get_common_arg_val<uint32_t>(4);
    const uint32_t take0_addr = get_common_arg_val<uint32_t>(5);
    const uint32_t take1_addr = get_common_arg_val<uint32_t>(6);
    const uint32_t rl_addr = get_common_arg_val<uint32_t>(7);
    const uint32_t down_addr = get_common_arg_val<uint32_t>(8);
    const uint32_t up_addr = get_common_arg_val<uint32_t>(9);
    const uint32_t take_out_addr = get_common_arg_val<uint32_t>(10);

    const uint32_t sem_sq_addr = get_semaphore(get_common_arg_val<uint32_t>(11));
    const uint32_t sem_pt_addr = get_semaphore(get_common_arg_val<uint32_t>(12));
    const uint32_t sem_z0_root_addr = get_semaphore(get_common_arg_val<uint32_t>(13));
    const uint32_t sem_z1_root_addr = get_semaphore(get_common_arg_val<uint32_t>(14));
    const uint32_t sem_tk_root_addr = get_semaphore(get_common_arg_val<uint32_t>(15));

    const uint32_t root_xy = get_common_arg_val<uint32_t>(16);
    uint32_t sum_xy_lo[4];
    for (uint32_t q = 0u; q < 4u; ++q) {
        sum_xy_lo[q] = get_common_arg_val<uint32_t>(17u + q);
    }
    const uint32_t mcast_xy0 = get_common_arg_val<uint32_t>(21);
    const uint32_t mcast_xy1 = get_common_arg_val<uint32_t>(22);

    if (role == 0u) {
        const uint32_t td = id;
        const uint32_t start_clk = wall_clock();
        constexpr uint32_t y_page_bytes = (y_is_bfp8 != 0u) ? 1088u : 2048u;
        const auto s_h = TensorAccessor(s_h_args, st_imp_addr, 2048u);
        const auto s_y0 = TensorAccessor(s_y0_args, y0_addr, y_page_bytes);
        const auto s_y1 = TensorAccessor(s_y1_args, y1_addr, y_page_bytes);
        const auto s_y2 = TensorAccessor(s_y2_args, y2_addr, y_page_bytes);
        const auto s_take0 = TensorAccessor(s_take0_args, take0_addr, 4096u);
        const auto s_take1 = TensorAccessor(s_take1_args, take1_addr, 4096u);
        const auto s_rl = TensorAccessor(s_rl_args, rl_addr, 2048u);

        const uint32_t fac_l1 = (reads != 0u) ? get_write_ptr(CB_FACTORS) : 0u;
        const uint32_t z0_l1 = (reads != 0u) ? get_write_ptr(CB_Z0) : 0u;
        const uint32_t z1_l1 = (reads != 0u) ? get_write_ptr(CB_Z1) : 0u;
        volatile tt_l1_ptr uint32_t* fac_st = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(fac_l1 + FAC_DATA_BYTES);
        volatile tt_l1_ptr uint32_t* z0_st = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(z0_l1 + Z_HALF_BYTES);
        volatile tt_l1_ptr uint32_t* z1_st = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(z1_l1 + Z_HALF_BYTES);
        (void)fac_st;
        (void)z0_st;
        (void)z1_st;
        if constexpr (reads != 0u) {
            fac_st[0] = 0u;
            fac_st[4] = 0u;
            fac_st[8] = 0u;
            fac_st[12] = 0u;
            z0_st[0] = 0u;
            z0_st[4] = 0u;
            z0_st[8] = 0u;
            z0_st[12] = 0u;
            z1_st[0] = 0u;
            z1_st[4] = 0u;
            z1_st[8] = 0u;
            z1_st[12] = 0u;
            l1_fence(fac_l1 + FAC_DATA_BYTES + 48u);
            l1_fence(z0_l1 + Z_HALF_BYTES + 48u);
            l1_fence(z1_l1 + Z_HALF_BYTES + 48u);
        }

        constexpr bool overlap_init = (reads != 0u && y_is_bfp8 == 0u);
        if constexpr (overlap_init) {
            set_read_trid_safe(7u);
        }

        if constexpr (!begins) {
            cb_reserve_back(CB_H, STREAMS);
            const uint32_t l_h = get_write_ptr(CB_H);
            if constexpr (import_bf16 != 0u) {
                for (uint32_t s = 0u; s < STREAMS; ++s) {
                    read_bf16_32_to_tall<tall>(s_h.get_noc_addr(s * PARTS + td), l_h + (s << BF16_SHIFT));
                }
            } else {
                noc_async_read(get_noc_addr(state_l1_addr), l_h, STATE_STREAMS_BYTES);
            }
        }
        if constexpr (adds) {
            cb_reserve_back(CB_TAKE, take_cnt);
            const uint32_t l_tk = get_write_ptr(CB_TAKE);
            if constexpr (use_l1_take0 != 0u) {
                noc_async_read_one_packet(get_noc_addr(state_l1_addr + STATE_STREAMS_BYTES), l_tk, STATE_TAKE_L1_BYTES);
            } else {
                noc_async_read_one_packet(s_take0.get_noc_addr(0u), l_tk, STATE_TAKE_BYTES);
            }
            if constexpr (take_cnt >= 2u) {
                noc_async_read_one_packet(s_take1.get_noc_addr(0u), l_tk + STATE_TAKE_BYTES, STATE_TAKE_BYTES);
            }
        }
        if constexpr (has_sh_gated != 0u) {
            cb_reserve_back(CB_RL, 1u);
            read_bf16_32_to_tall<tall>(s_rl.get_noc_addr(8u), get_write_ptr(CB_RL));
        }
        if constexpr (ys != 0u && y_is_bfp8 == 0u) {
            cb_reserve_back(CB_Y, ys);
            const uint32_t l_y = get_write_ptr(CB_Y);
            read_bf16_32_to_tall<tall>(s_y0.get_noc_addr(td), l_y);
            if constexpr (ys >= 2u) {
                read_bf16_32_to_tall<tall>(s_y1.get_noc_addr(td), l_y + BF16_TB);
            }
            if constexpr (ys >= 3u) {
                read_bf16_32_to_tall<tall>(s_y2.get_noc_addr(td), l_y + (BF16_TB << 1));
            }
        }

        if constexpr (!overlap_init) {
            noc_async_read_barrier();
            if constexpr (ys != 0u && y_is_bfp8 != 0u) {
                cb_reserve_back(CB_Y, ys);
                const uint32_t l_y = get_write_ptr(CB_Y);
                const uint32_t l_scr = get_write_ptr(CB_Y_SCR);
                noc_async_read_one_packet(s_y0.get_noc_addr(td), l_scr, 1088u);
                noc_async_read_barrier();
                invalidate_l1_cache();
                unpack_bfp8_32_to_bf16_tall<tall>(l_scr, l_y);
                if constexpr (ys >= 2u) {
                    noc_async_read_one_packet(s_y1.get_noc_addr(td), l_scr, 1088u);
                    noc_async_read_barrier();
                    invalidate_l1_cache();
                    unpack_bfp8_32_to_bf16_tall<tall>(l_scr, l_y + BF16_TB);
                }
                if constexpr (ys >= 3u) {
                    noc_async_read_one_packet(s_y2.get_noc_addr(td), l_scr, 1088u);
                    noc_async_read_barrier();
                    invalidate_l1_cache();
                    unpack_bfp8_32_to_bf16_tall<tall>(l_scr, l_y + (BF16_TB << 1));
                }
            }
            if constexpr (!begins) {
                cb_push_back(CB_H, STREAMS);
            }
            if constexpr (ys != 0u) {
                cb_push_back(CB_Y, ys);
            }
            if constexpr (adds) {
                cb_push_back(CB_TAKE, take_cnt);
            }
            if constexpr (has_sh_gated != 0u) {
                cb_push_back(CB_RL, 1u);
            }
        }

        if constexpr (reads == 0u) {
            return;
        }

        constexpr uint32_t dn_page = 8u * down_tb;
        constexpr uint32_t up_chunk = 8u * up_tb;
        const auto s_down = TensorAccessor(s_down_args, down_addr, dn_page);
        const uint32_t up_bank = td >> 3;
        const uint32_t up_boff = (td & 7u) * 32u * up_tb;
        const uint32_t w_vc = ((td % 3u) == 0u) ? 0u : (((td % 3u) == 1u) ? 2u : 3u);
        const bool flip_dn = ((td & 2u) != 0u);

        cb_reserve_back(CB_DOWN1, 16u);
        cb_reserve_back(CB_UP1, 16u);
        const uint32_t l_dn1 = get_write_ptr(CB_DOWN1);
        const uint32_t l_up1 = get_write_ptr(CB_UP1);

        uint32_t w_asked = 0u;
        uint32_t done_mask = 0u;
        uint32_t dn_pushed = 0u;
        uint32_t up_pushed = 0u;
        bool vc_restored = false;
        const uint32_t w_due[4] = {0u, pace1, pace2, pace3};

        auto w_issue = [&](uint32_t idx) {
            set_read_trid_safe(1u + idx);
            if (idx == 0u) {
                const uint32_t s_idx = flip_dn ? 3u : 2u;
                const uint32_t dst = flip_dn ? (l_dn1 + dn_page) : l_dn1;
                noc_async_read_one_packet(s_down.get_noc_addr(td * STREAMS + s_idx), dst, dn_page);
            } else if (idx == 1u) {
                const uint32_t s_idx = flip_dn ? 2u : 3u;
                const uint32_t dst = flip_dn ? l_dn1 : (l_dn1 + dn_page);
                noc_async_read_one_packet(s_down.get_noc_addr(td * STREAMS + s_idx), dst, dn_page);
            } else if (idx == 2u) {
                noc_async_read_one_packet(
                    get_noc_addr_from_bank_id<true>(up_bank, up_addr + up_boff + 2u * up_chunk),
                    l_up1,
                    up_chunk
                );
            } else {
                noc_async_read_one_packet(
                    get_noc_addr_from_bank_id<true>(up_bank, up_addr + up_boff + 3u * up_chunk),
                    l_up1 + up_chunk,
                    up_chunk
                );
            }
            ++w_asked;
            if (w_asked == 4u && !vc_restored) {
                set_read_vc(1u);
                set_read_trid_safe(0u);
                vc_restored = true;
            }
        };

        auto w_poll = [&]() {
            while (w_asked < 4u && noc_cmd_buf_ready(noc_index, read_cmd_buf)) {
                const uint32_t elapsed = wall_clock() - start_clk;
                if (elapsed < w_due[w_asked]) {
                    break;
                }
                w_issue(w_asked);
            }
            if (done_mask != 0xFu && noc_cmd_buf_ready(noc_index, read_cmd_buf)) {
                for (uint32_t k = 0u; k < w_asked; ++k) {
                    const uint32_t bit = 1u << k;
                    if ((done_mask & bit) == 0u &&
                        ncrisc_noc_read_with_transaction_id_flushed(noc_index, 1u + k)) {
                        done_mask |= bit;
                    }
                }
                if (flip_dn) {
                    if (dn_pushed == 0u && (done_mask & 3u) == 3u) {
                        cb_push_back(CB_DOWN1, 16u);
                        dn_pushed = 2u;
                    }
                } else {
                    if (dn_pushed == 0u && (done_mask & 1u) != 0u) {
                        cb_push_back(CB_DOWN1, 8u);
                        dn_pushed = 1u;
                    }
                    if (dn_pushed == 1u && (done_mask & 2u) != 0u) {
                        cb_push_back(CB_DOWN1, 8u);
                        dn_pushed = 2u;
                    }
                }
                if (up_pushed == 0u && (done_mask & 4u) != 0u) {
                    cb_push_back(CB_UP1, 8u);
                    up_pushed = 1u;
                }
                if (up_pushed == 1u && (done_mask & 8u) != 0u) {
                    cb_push_back(CB_UP1, 8u);
                    up_pushed = 2u;
                }
            }
        };

        set_read_vc(w_vc);
        w_issue(0u);

        if constexpr (overlap_init) {
            while (!trid_done(7u)) {
                w_poll();
            }
            if constexpr (!begins) {
                cb_push_back(CB_H, STREAMS);
            }
            if constexpr (ys != 0u) {
                cb_push_back(CB_Y, ys);
            }
            if constexpr (adds) {
                cb_push_back(CB_TAKE, take_cnt);
            }
            if constexpr (has_sh_gated != 0u) {
                cb_push_back(CB_RL, 1u);
            }
        }

        const uint32_t red_base_l1 = get_write_ptr(CB_REDUCE_IN);
        const uint32_t sq_dst_l1 = red_base_l1 + (td << SQ_SHIFT);
        const uint32_t red_dst_l1 = red_base_l1 + (td << FP32_SHIFT);

        while (!cb_pages_available_at_front(CB_SQUARES, 1u)) {
            w_poll();
        }
        noc_async_write_one_packet(get_read_ptr(CB_SQUARES), core_noc_addr(root_xy, sq_dst_l1), SQ_BYTES);
        while (!ncrisc_noc_nonposted_writes_flushed(noc_index)) {
            w_poll();
        }
        noc_semaphore_inc(core_noc_addr(root_xy, sem_sq_addr), 1u);
        cb_pop_front(CB_SQUARES, 1u);

        while (true) {
            invalidate_l1_cache();
            if ((fac_st[0] & fac_st[4] & fac_st[8] & fac_st[12]) != 0u) {
                break;
            }
            w_poll();
        }
        cb_reserve_back(CB_FACTORS, 1u);
        cb_push_back(CB_FACTORS, 1u);
        w_poll();

        while (!cb_pages_available_at_front(CB_PARTS0, 4u)) {
            w_poll();
        }
        const uint32_t l_p0 = get_read_ptr(CB_PARTS0);
        for (uint32_t i = 0u; i < 4u; ++i) {
            const uint32_t q = (i + td) & 3u;
            noc_async_write_one_packet(l_p0 + (q << FP32_SHIFT), core_noc_addr(sum_xy_lo[q], red_dst_l1), FP32_TB);
        }
        while (!ncrisc_noc_nonposted_writes_flushed(noc_index)) {
            w_poll();
        }
        for (uint32_t i = 0u; i < 4u; ++i) {
            const uint32_t q = (i + td) & 3u;
            noc_semaphore_inc(core_noc_addr(sum_xy_lo[q], sem_pt_addr), 1u);
        }
        cb_pop_front(CB_PARTS0, 4u);
        w_poll();

        while (true) {
            invalidate_l1_cache();
            if ((z0_st[0] & z0_st[4] & z0_st[8] & z0_st[12]) != 0u) {
                break;
            }
            w_poll();
        }
        cb_reserve_back(CB_Z0, 5u);
        cb_push_back(CB_Z0, 5u);
        w_poll();

        while (true) {
            invalidate_l1_cache();
            if ((z1_st[0] & z1_st[4] & z1_st[8] & z1_st[12]) != 0u) {
                break;
            }
            w_poll();
        }
        cb_reserve_back(CB_Z1, 5u);
        cb_push_back(CB_Z1, 5u);

        while (done_mask != 0xFu) {
            w_poll();
        }
        if (!vc_restored) {
            set_read_vc(1u);
            set_read_trid_safe(0u);
        }
        noc_async_read_barrier();
        noc_async_write_barrier();
        noc_async_atomic_barrier();
        return;
    }

    if constexpr (reads == 0u) {
        return;
    }

    if (role == 1u) {
        const uint32_t z0_l1 = get_write_ptr(CB_Z0);
        const uint32_t z1_l1 = get_write_ptr(CB_Z1);
        volatile tt_l1_ptr uint32_t* z0_st = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(z0_l1 + Z_HALF_BYTES);
        volatile tt_l1_ptr uint32_t* z1_st = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(z1_l1 + Z_HALF_BYTES);
        z0_st[0] = 1u;
        z0_st[4] = 1u;
        z0_st[8] = 1u;
        z0_st[12] = 1u;
        z1_st[0] = 1u;
        z1_st[4] = 1u;
        z1_st[8] = 1u;
        z1_st[12] = 1u;
        l1_fence(z0_l1 + Z_HALF_BYTES + 48u);
        l1_fence(z1_l1 + Z_HALF_BYTES + 48u);

        volatile tt_l1_ptr uint32_t* sem_sq_ptr = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(sem_sq_addr);
        noc_semaphore_wait(sem_sq_ptr, PARTS);
        *sem_sq_ptr = 0u;
        l1_fence(sem_sq_addr);
        cb_reserve_back(CB_REDUCE_IN, PARTS);
        cb_push_back(CB_REDUCE_IN, PARTS);

        cb_wait_front(CB_INVERSE, 1u);
        const uint32_t inv_l1 = get_read_ptr(CB_INVERSE);
        volatile tt_l1_ptr uint32_t* inv_st = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(inv_l1 + FAC_DATA_BYTES);
        inv_st[0] = 1u;
        inv_st[4] = 1u;
        inv_st[8] = 1u;
        inv_st[12] = 1u;
        l1_fence(inv_l1 + FAC_DATA_BYTES + 48u);
        const uint32_t fac_dst_l1 = get_write_ptr(CB_FACTORS);
        bh_mcast_write(inv_l1, rect_mcast_addr(mcast_xy0, mcast_xy1, fac_dst_l1), FAC_MCAST_BYTES, PARTS);

        volatile tt_l1_ptr uint32_t* sem_z0_r = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(sem_z0_root_addr);
        volatile tt_l1_ptr uint32_t* sem_z1_r = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(sem_z1_root_addr);
        volatile tt_l1_ptr uint32_t* sem_tk_r = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(sem_tk_root_addr);
        const uint32_t tk_l1 = (takes != 0u) ? get_write_ptr(CB_TAKE_ROOT) : 0u;

        bool sent_z0 = false;
        bool sent_z1 = false;
        bool sent_tk = (takes == 0u);
        while (!sent_z0 || !sent_z1 || !sent_tk) {
            invalidate_l1_cache();
            if (!sent_z0 && *sem_z0_r >= 4u) {
                *sem_z0_r = 0u;
                l1_fence(sem_z0_root_addr);
                bh_mcast_write(z0_l1, rect_mcast_addr(mcast_xy0, mcast_xy1, z0_l1), Z_MCAST_BYTES, PARTS);
                sent_z0 = true;
            }
            if (!sent_z1 && *sem_z1_r >= 4u) {
                *sem_z1_r = 0u;
                l1_fence(sem_z1_root_addr);
                bh_mcast_write(z1_l1, rect_mcast_addr(mcast_xy0, mcast_xy1, z1_l1), Z_MCAST_BYTES, PARTS);
                sent_z1 = true;
            }
            if constexpr (takes != 0u) {
                if (!sent_tk && *sem_tk_r >= 1u) {
                    *sem_tk_r = 0u;
                    l1_fence(sem_tk_root_addr);
                    bh_mcast_write(
                        tk_l1,
                        rect_mcast_addr(mcast_xy0, mcast_xy1, state_l1_addr + STATE_STREAMS_BYTES),
                        STATE_TAKE_L1_BYTES,
                        PARTS
                    );
                    sent_tk = true;
                }
            }
        }
        noc_async_write_barrier();
        noc_async_atomic_barrier();
        cb_pop_front(CB_INVERSE, 1u);
        return;
    }

    volatile tt_l1_ptr uint32_t* sem_pt_ptr = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(sem_pt_addr);
    noc_semaphore_wait(sem_pt_ptr, PARTS);
    *sem_pt_ptr = 0u;
    l1_fence(sem_pt_addr);
    cb_reserve_back(CB_REDUCE_IN, PARTS);
    cb_push_back(CB_REDUCE_IN, PARTS);

    if (id < RANK) {
        cb_wait_front(CB_MIXED, 1u);
        const uint32_t z_dst_l1 = (id < 4u)
            ? (get_write_ptr(CB_Z0) + (id << BF16_SHIFT))
            : (get_write_ptr(CB_Z1) + ((id - 4u) << BF16_SHIFT));
        noc_async_write_one_packet(get_read_ptr(CB_MIXED), core_noc_addr(root_xy, z_dst_l1), BF16_TB);
        noc_async_write_barrier();
        const uint32_t z_sem = (id < 4u) ? sem_z0_root_addr : sem_z1_root_addr;
        noc_semaphore_inc(core_noc_addr(root_xy, z_sem), 1u);
        noc_async_atomic_barrier();
        cb_pop_front(CB_MIXED, 1u);
    } else if constexpr (takes != 0u) {
        cb_wait_front(CB_TAKEN, 1u);
        const uint32_t l_tk_out = get_read_ptr(CB_TAKEN);
        noc_async_write_one_packet(l_tk_out, core_noc_addr(root_xy, get_write_ptr(CB_TAKE_ROOT)), STATE_TAKE_L1_BYTES);
        if constexpr (write_take_dram != 0u) {
            const auto s_take_out = TensorAccessor(s_take_out_args, take_out_addr, 4096u);
            noc_async_write_one_packet(l_tk_out, s_take_out.get_noc_addr(0u), STATE_TAKE_BYTES);
        }
        noc_async_write_barrier();
        noc_semaphore_inc(core_noc_addr(root_xy, sem_tk_root_addr), 1u);
        noc_async_atomic_barrier();
        cb_pop_front(CB_TAKEN, 1u);
    }
}
