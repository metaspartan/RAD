#include <cstdint>
#include "api/dataflow/dataflow_api.h"

namespace {

constexpr uint32_t STREAMS = 4u;
constexpr uint32_t RANK = 8u;
constexpr uint32_t PARTS = 64u;

constexpr uint32_t CB_DOWN0 = tt::CBIndex::c_3;
constexpr uint32_t CB_INJECT = tt::CBIndex::c_4;
constexpr uint32_t CB_UP0 = tt::CBIndex::c_5;
constexpr uint32_t CB_SCALE = tt::CBIndex::c_6;
constexpr uint32_t CB_REDUCE_IN = tt::CBIndex::c_7;
constexpr uint32_t CB_PARTS1 = tt::CBIndex::c_13;
constexpr uint32_t CB_SCRATCH = tt::CBIndex::c_15;
constexpr uint32_t CB_NEW = tt::CBIndex::c_16;
constexpr uint32_t CB_X = tt::CBIndex::c_22;
constexpr uint32_t CB_EXPORT = tt::CBIndex::c_26;
constexpr uint32_t CB_INJ_PART = tt::CBIndex::c_28;
constexpr uint32_t CB_FRESH = tt::CBIndex::c_29;
constexpr uint32_t CB_SAVED = tt::CBIndex::c_30;

FORCE_INLINE void l1_fence_w(uint32_t addr) {
    const uint32_t v = *reinterpret_cast<const volatile uint32_t*>(addr);
    asm volatile("addi zero, %0, 0" :: "r"(v) : "memory");
}

FORCE_INLINE uint32_t wall_clock_w() {
    return *reinterpret_cast<volatile tt_reg_ptr uint32_t*>(RISCV_DEBUG_REG_WALL_CLOCK_L);
}

FORCE_INLINE void set_read_vc_w(uint32_t vc) {
    while (!noc_cmd_buf_ready(noc_index, read_cmd_buf)) {
    }
    NOC_CMD_BUF_WRITE_REG(
        noc_index,
        read_cmd_buf,
        NOC_CTRL,
        NOC_CMD_CPY | NOC_CMD_RD | NOC_CMD_RESP_MARKED | NOC_CMD_VC_STATIC | NOC_CMD_STATIC_VC(vc)
    );
}

FORCE_INLINE void set_read_trid_safe_w(uint32_t trid) {
    while (!noc_cmd_buf_ready(noc_index, read_cmd_buf)) {
    }
    noc_async_read_set_trid(trid);
}

FORCE_INLINE uint64_t core_noc_addr_w(uint32_t xy, uint32_t l1_addr) {
    return get_noc_addr(xy >> 8, xy & 0xFFu, l1_addr);
}

template <uint32_t TALL>
FORCE_INLINE void write_bf16_tall_to_32_direct_w(uint32_t src, uint64_t dst_noc) {
    if constexpr (TALL == 32u) {
        noc_async_write_one_packet(src, dst_noc, 2048u);
    } else if constexpr (TALL == 16u) {
        noc_async_write_one_packet(src, dst_noc, 1024u);
    } else {
        noc_async_write_one_packet(src, dst_noc, 256u);
        noc_async_write_one_packet(src + 256u, dst_noc + 512u, 256u);
    }
}

template <uint32_t TALL>
FORCE_INLINE void expand_bf16_tall_to_32_prezero(uint32_t src, uint32_t dst_2048) {
    const uint32_t* s = reinterpret_cast<const uint32_t*>(src);
    uint32_t* d = reinterpret_cast<uint32_t*>(dst_2048);
    if constexpr (TALL == 32u) {
        for (uint32_t i = 0u; i < 512u; ++i) {
            d[i] = s[i];
        }
        l1_fence_w(dst_2048 + 2044u);
    } else if constexpr (TALL == 16u) {
        for (uint32_t i = 0u; i < 256u; ++i) {
            d[i] = s[i];
        }
        l1_fence_w(dst_2048 + 1020u);
    } else {
        for (uint32_t i = 0u; i < 64u; ++i) {
            d[i] = s[i];
            d[128u + i] = s[64u + i];
        }
        l1_fence_w(dst_2048 + 764u);
    }
}

}

void kernel_main() {
    constexpr uint32_t stores_l1 = get_compile_time_arg_val(0);
    constexpr uint32_t export_bf16 = get_compile_time_arg_val(1);
    constexpr uint32_t reads = get_compile_time_arg_val(2);
    constexpr uint32_t takes = get_compile_time_arg_val(3);
    constexpr uint32_t has_tap = get_compile_time_arg_val(4);
    constexpr uint32_t down_tb = get_compile_time_arg_val(5);
    constexpr uint32_t up_tb = get_compile_time_arg_val(6);
    constexpr uint32_t pace1 = get_compile_time_arg_val(7);
    constexpr uint32_t pace2 = get_compile_time_arg_val(8);
    constexpr uint32_t pace3 = get_compile_time_arg_val(9);
    constexpr uint32_t sum_row8 = get_compile_time_arg_val(10);
    constexpr uint32_t tall = get_compile_time_arg_val(11);
    static_assert(tall == 8u || tall == 16u || tall == 32u);
    (void)sum_row8;

    constexpr uint32_t BF16_SHIFT = (tall == 32u) ? 11u : ((tall == 16u) ? 10u : 9u);
    constexpr uint32_t FP32_SHIFT = (tall == 32u) ? 12u : ((tall == 16u) ? 11u : 10u);
    constexpr uint32_t FP32_TB = 1u << FP32_SHIFT;
    constexpr uint32_t STATE_STREAMS_BYTES = STREAMS * FP32_TB;
    constexpr uint32_t INJ_SHIFT = (tall == 32u) ? FP32_SHIFT : (FP32_SHIFT - 1u);
    constexpr uint32_t INJ_BYTES = (tall == 32u) ? FP32_TB : (FP32_TB >> 1);

    const uint32_t lx = get_absolute_logical_x();
    const uint32_t ly = get_absolute_logical_y();
    if (lx >= 8u || ly >= 8u) {
        return;
    }
    const uint32_t td = (ly << 3) + lx;

    constexpr auto s_down_args = TensorAccessorArgs<12>();
    constexpr auto s_inj_args = TensorAccessorArgs<s_down_args.next_compile_time_args_offset()>();
    constexpr auto s_scale_args = TensorAccessorArgs<s_inj_args.next_compile_time_args_offset()>();
    constexpr auto s_st_exp_args = TensorAccessorArgs<s_scale_args.next_compile_time_args_offset()>();
    constexpr auto s_x_args = TensorAccessorArgs<s_st_exp_args.next_compile_time_args_offset()>();
    constexpr auto s_tap_args = TensorAccessorArgs<s_x_args.next_compile_time_args_offset()>();

    const uint32_t state_l1_addr = get_common_arg_val<uint32_t>(0);
    const uint32_t down_addr = get_common_arg_val<uint32_t>(1);
    const uint32_t inj_addr = get_common_arg_val<uint32_t>(2);
    const uint32_t up_addr = get_common_arg_val<uint32_t>(3);
    const uint32_t scale_addr = get_common_arg_val<uint32_t>(4);
    const uint32_t st_exp_addr = get_common_arg_val<uint32_t>(5);
    const uint32_t x_out_addr = get_common_arg_val<uint32_t>(6);
    const uint32_t tap_out_addr = get_common_arg_val<uint32_t>(7);
    const uint32_t tap_tile_off = get_common_arg_val<uint32_t>(8);

    const uint32_t scr_base = (export_bf16 != 0u) ? get_write_ptr(CB_SCRATCH) : 0u;
    (void)scr_base;

    if constexpr (reads == 0u) {
        if constexpr (export_bf16 != 0u) {
            uint32_t* scr32 = reinterpret_cast<uint32_t*>(scr_base);
            constexpr uint32_t scr_words = STREAMS * 512u;
            for (uint32_t i = 0u; i < scr_words; ++i) {
                scr32[i] = 0u;
            }
            l1_fence_w(scr_base + (scr_words << 2) - 4u);
        }
        cb_wait_front(CB_NEW, STREAMS);
        if constexpr (stores_l1 != 0u) {
            noc_async_write(get_read_ptr(CB_NEW), get_noc_addr(state_l1_addr), STATE_STREAMS_BYTES);
        }
        if constexpr (export_bf16 != 0u) {
            const auto s_st_exp = TensorAccessor(s_st_exp_args, st_exp_addr, 2048u);
            cb_wait_front(CB_EXPORT, STREAMS);
            invalidate_l1_cache();
            const uint32_t l_exp = get_read_ptr(CB_EXPORT);
            for (uint32_t s = 0u; s < STREAMS; ++s) {
                const uint32_t dst_32 = scr_base + (s << 11);
                expand_bf16_tall_to_32_prezero<tall>(l_exp + (s << BF16_SHIFT), dst_32);
                noc_async_write_one_packet(dst_32, s_st_exp.get_noc_addr(s * PARTS + td), 2048u);
            }
        }
        noc_async_write_barrier();
        if constexpr (export_bf16 != 0u) {
            cb_pop_front(CB_EXPORT, STREAMS);
        }
        cb_pop_front(CB_NEW, STREAMS);
        return;
    }

    const uint32_t start_clk = wall_clock_w();
    constexpr uint32_t dn_page = 8u * down_tb;
    constexpr uint32_t up_chunk = 8u * up_tb;
    constexpr uint32_t n_w_steps = (takes != 0u) ? 6u : 5u;
    constexpr uint32_t all_done_mask = (1u << n_w_steps) - 1u;

    const auto s_down = TensorAccessor(s_down_args, down_addr, dn_page);
    const auto s_inj = TensorAccessor(s_inj_args, inj_addr, 4u * down_tb);
    const auto s_scale = TensorAccessor(s_scale_args, scale_addr, 512u);
    const uint32_t up_bank = td >> 3;
    const uint32_t up_boff = (td & 7u) * 32u * up_tb;
    const uint32_t w_vc = ((td % 3u) == 0u) ? 0u : (((td % 3u) == 1u) ? 2u : 3u);
    const bool flip_dn = ((td & 2u) != 0u);

    cb_reserve_back(CB_DOWN0, 16u);
    cb_reserve_back(CB_UP0, 16u);
    cb_reserve_back(CB_SCALE, 1u);
    if constexpr (takes != 0u) {
        cb_reserve_back(CB_INJECT, STREAMS);
    }
    const uint32_t l_dn0 = get_write_ptr(CB_DOWN0);
    const uint32_t l_up0 = get_write_ptr(CB_UP0);
    const uint32_t l_sc = get_write_ptr(CB_SCALE);
    const uint32_t l_inj = (takes != 0u) ? get_write_ptr(CB_INJECT) : 0u;
    (void)l_inj;

    uint32_t w_due[6];
    if constexpr (takes != 0u) {
        w_due[0] = 0u;
        w_due[1] = 0u;
        w_due[2] = pace1;
        w_due[3] = pace1;
        w_due[4] = pace2;
        w_due[5] = pace3;
    } else {
        w_due[0] = 0u;
        w_due[1] = 0u;
        w_due[2] = pace1;
        w_due[3] = pace2;
        w_due[4] = pace3;
        w_due[5] = 0u;
    }

    uint32_t w_asked = 0u;
    uint32_t done_mask = 0u;
    uint32_t dn_pushed = 0u;
    uint32_t up_pushed = 0u;
    bool inj_pushed = (takes == 0u);
    (void)inj_pushed;
    bool sc_pushed = false;
    bool vc_restored = false;

    auto w_issue = [&](uint32_t idx) {
        set_read_trid_safe_w(1u + idx);
        if (idx == 0u) {
            const uint32_t s_idx = flip_dn ? 1u : 0u;
            const uint32_t dst = flip_dn ? (l_dn0 + dn_page) : l_dn0;
            noc_async_read_one_packet(s_down.get_noc_addr(td * STREAMS + s_idx), dst, dn_page);
        } else if (idx == 1u) {
            const uint32_t sc_dst = (tall == 32u) ? (l_sc + 1024u) : l_sc;
            noc_async_read_one_packet(s_scale.get_noc_addr(td), sc_dst, 512u);
        } else if (idx == 2u) {
            const uint32_t s_idx = flip_dn ? 0u : 1u;
            const uint32_t dst = flip_dn ? l_dn0 : (l_dn0 + dn_page);
            noc_async_read_one_packet(s_down.get_noc_addr(td * STREAMS + s_idx), dst, dn_page);
        } else if constexpr (takes != 0u) {
            if (idx == 3u) {
                noc_async_read_one_packet(s_inj.get_noc_addr(td), l_inj, 4u * down_tb);
            } else if (idx == 4u) {
                noc_async_read_one_packet(
                    get_noc_addr_from_bank_id<true>(up_bank, up_addr + up_boff),
                    l_up0,
                    up_chunk
                );
            } else {
                noc_async_read_one_packet(
                    get_noc_addr_from_bank_id<true>(up_bank, up_addr + up_boff + up_chunk),
                    l_up0 + up_chunk,
                    up_chunk
                );
            }
        } else {
            if (idx == 3u) {
                noc_async_read_one_packet(
                    get_noc_addr_from_bank_id<true>(up_bank, up_addr + up_boff),
                    l_up0,
                    up_chunk
                );
            } else {
                noc_async_read_one_packet(
                    get_noc_addr_from_bank_id<true>(up_bank, up_addr + up_boff + up_chunk),
                    l_up0 + up_chunk,
                    up_chunk
                );
            }
        }
        ++w_asked;
        if (w_asked == n_w_steps && !vc_restored) {
            set_read_vc_w(1u);
            set_read_trid_safe_w(0u);
            vc_restored = true;
        }
    };

    auto w_poll = [&]() {
        while (w_asked < n_w_steps && noc_cmd_buf_ready(noc_index, read_cmd_buf)) {
            const uint32_t elapsed = wall_clock_w() - start_clk;
            if (elapsed < w_due[w_asked]) {
                break;
            }
            w_issue(w_asked);
        }
        if (done_mask != all_done_mask && noc_cmd_buf_ready(noc_index, read_cmd_buf)) {
            for (uint32_t k = 0u; k < w_asked; ++k) {
                const uint32_t bit = 1u << k;
                if ((done_mask & bit) == 0u &&
                    ncrisc_noc_read_with_transaction_id_flushed(noc_index, 1u + k)) {
                    done_mask |= bit;
                }
            }
            if (flip_dn) {
                if (dn_pushed == 0u && (done_mask & 5u) == 5u) {
                    cb_push_back(CB_DOWN0, 16u);
                    dn_pushed = 2u;
                }
            } else {
                if (dn_pushed == 0u && (done_mask & 1u) != 0u) {
                    cb_push_back(CB_DOWN0, 8u);
                    dn_pushed = 1u;
                }
                if (dn_pushed == 1u && (done_mask & 4u) != 0u) {
                    cb_push_back(CB_DOWN0, 8u);
                    dn_pushed = 2u;
                }
            }
            if (!sc_pushed && (done_mask & 2u) != 0u) {
                if constexpr (tall == 32u) {
                    invalidate_l1_cache();
                    const uint32_t* s32 = reinterpret_cast<const uint32_t*>(l_sc + 1024u);
                    uint32_t* d32 = reinterpret_cast<uint32_t*>(l_sc);
                    for (uint32_t i = 0u; i < 64u; ++i) {
                        d32[i] = s32[i];
                        d32[64u + i] = 0u;
                        d32[128u + i] = s32[64u + i];
                        d32[192u + i] = 0u;
                    }
                    for (uint32_t i = 256u; i < 512u; ++i) {
                        d32[i] = 0u;
                    }
                    l1_fence_w(l_sc + 2044u);
                }
                cb_push_back(CB_SCALE, 1u);
                sc_pushed = true;
            }
            if constexpr (takes != 0u) {
                if (!inj_pushed && (done_mask & 8u) != 0u) {
                    cb_push_back(CB_INJECT, STREAMS);
                    inj_pushed = true;
                }
                if (up_pushed == 0u && (done_mask & 16u) != 0u) {
                    cb_push_back(CB_UP0, 8u);
                    up_pushed = 1u;
                }
                if (up_pushed == 1u && (done_mask & 32u) != 0u) {
                    cb_push_back(CB_UP0, 8u);
                    up_pushed = 2u;
                }
            } else {
                if (up_pushed == 0u && (done_mask & 8u) != 0u) {
                    cb_push_back(CB_UP0, 8u);
                    up_pushed = 1u;
                }
                if (up_pushed == 1u && (done_mask & 16u) != 0u) {
                    cb_push_back(CB_UP0, 8u);
                    up_pushed = 2u;
                }
            }
        }
    };

    set_read_vc_w(w_vc);
    w_issue(0u);
    w_issue(1u);

    if constexpr (export_bf16 != 0u) {
        uint32_t* scr32 = reinterpret_cast<uint32_t*>(scr_base);
        constexpr uint32_t scr_words = STREAMS * 512u;
        for (uint32_t i = 0u; i < scr_words; ++i) {
            scr32[i] = 0u;
        }
        l1_fence_w(scr_base + (scr_words << 2) - 4u);
    }

    const uint32_t sem_pt_addr = get_semaphore(get_common_arg_val<uint32_t>(9));
    uint32_t sum_xy_hi[5];
    for (uint32_t q = 0u; q < 5u; ++q) {
        sum_xy_hi[q] = get_common_arg_val<uint32_t>(10u + q);
    }

    const uint32_t red_base_l1 = get_write_ptr(CB_REDUCE_IN);
    const uint32_t red_dst_l1 = red_base_l1 + (td << FP32_SHIFT);
    const uint32_t inj_dst_l1 = red_base_l1 + (td << INJ_SHIFT);
    (void)inj_dst_l1;

    bool l1_saved = (stores_l1 == 0u);
    bool l1_inflight = false;
    bool exp_done = (export_bf16 == 0u);
    bool parts1_done = false;
    bool parts1_inflight = false;
    bool inj_part_done = (takes == 0u);
    bool inj_part_inflight = false;
    bool x_done = false;

    const auto s_x_out = TensorAccessor(s_x_args, x_out_addr, 2048u);
    const auto s_tap_out = TensorAccessor(s_tap_args, tap_out_addr, 2048u);
    const auto s_st_exp = TensorAccessor(s_st_exp_args, st_exp_addr, 2048u);

    while (done_mask != all_done_mask || !l1_saved || !exp_done || !parts1_done || !inj_part_done || !x_done) {
        w_poll();

        if constexpr (stores_l1 != 0u) {
            if (!l1_saved && !l1_inflight && !parts1_inflight && !inj_part_inflight && cb_pages_available_at_front(CB_FRESH, 1u)) {
                noc_async_write(get_read_ptr(CB_NEW), get_noc_addr(state_l1_addr), STATE_STREAMS_BYTES);
                l1_inflight = true;
            }
            if (l1_inflight && ncrisc_noc_nonposted_writes_flushed(noc_index)) {
                cb_pop_front(CB_FRESH, 1u);
                cb_reserve_back(CB_SAVED, 1u);
                cb_push_back(CB_SAVED, 1u);
                l1_inflight = false;
                l1_saved = true;
            }
        }

        if constexpr (export_bf16 != 0u) {
            if (!exp_done && !l1_inflight && !parts1_inflight && !inj_part_inflight && cb_pages_available_at_front(CB_EXPORT, STREAMS)) {
                invalidate_l1_cache();
                const uint32_t l_exp = get_read_ptr(CB_EXPORT);
                for (uint32_t s = 0u; s < STREAMS; ++s) {
                    const uint32_t dst_32 = scr_base + (s << 11);
                    expand_bf16_tall_to_32_prezero<tall>(l_exp + (s << BF16_SHIFT), dst_32);
                    noc_async_write_one_packet(dst_32, s_st_exp.get_noc_addr(s * PARTS + td), 2048u);
                }
                noc_async_writes_flushed();
                cb_pop_front(CB_EXPORT, STREAMS);
                exp_done = true;
            }
        }

        if (!parts1_done && !parts1_inflight && !l1_inflight && !inj_part_inflight && cb_pages_available_at_front(CB_PARTS1, 4u)) {
            const uint32_t l_p1 = get_read_ptr(CB_PARTS1);
            for (uint32_t i = 0u; i < 4u; ++i) {
                const uint32_t q = (i + td) & 3u;
                noc_async_write_one_packet(l_p1 + (q << FP32_SHIFT), core_noc_addr_w(sum_xy_hi[q], red_dst_l1), FP32_TB);
            }
            parts1_inflight = true;
        }
        if (parts1_inflight && ncrisc_noc_nonposted_writes_flushed(noc_index)) {
            for (uint32_t i = 0u; i < 4u; ++i) {
                const uint32_t q = (i + td) & 3u;
                noc_semaphore_inc(core_noc_addr_w(sum_xy_hi[q], sem_pt_addr), 1u);
            }
            cb_pop_front(CB_PARTS1, 4u);
            parts1_inflight = false;
            parts1_done = true;
        }

        if constexpr (takes != 0u) {
            if (!inj_part_done && !inj_part_inflight && !l1_inflight && !parts1_inflight && cb_pages_available_at_front(CB_INJ_PART, 1u)) {
                noc_async_write_one_packet(get_read_ptr(CB_INJ_PART), core_noc_addr_w(sum_xy_hi[4u], inj_dst_l1), INJ_BYTES);
                inj_part_inflight = true;
            }
            if (inj_part_inflight && ncrisc_noc_nonposted_writes_flushed(noc_index)) {
                noc_semaphore_inc(core_noc_addr_w(sum_xy_hi[4u], sem_pt_addr), 1u);
                cb_pop_front(CB_INJ_PART, 1u);
                inj_part_inflight = false;
                inj_part_done = true;
            }
        }

        if (!x_done && !parts1_inflight && !inj_part_inflight && cb_pages_available_at_front(CB_X, 1u)) {
            const uint32_t l_x = get_read_ptr(CB_X);
            write_bf16_tall_to_32_direct_w<tall>(l_x, s_x_out.get_noc_addr(td));
            if constexpr (has_tap != 0u) {
                write_bf16_tall_to_32_direct_w<tall>(l_x, s_tap_out.get_noc_addr(tap_tile_off + td));
            }
            noc_async_writes_flushed();
            cb_pop_front(CB_X, 1u);
            x_done = true;
        }
    }

    if (!vc_restored) {
        set_read_vc_w(1u);
        set_read_trid_safe_w(0u);
    }
    noc_async_read_barrier();
    noc_async_write_barrier();
    noc_async_atomic_barrier();
}
