#include <cstdint>
#include "api/dataflow/dataflow_api.h"

namespace {

FORCE_INLINE void l1_fence_dw_w(uint32_t addr) {
    const uint32_t v = *reinterpret_cast<const volatile uint32_t*>(addr);
    asm volatile("addi zero, %0, 0" :: "r"(v) : "memory");
}

template <uint32_t TALL>
FORCE_INLINE void zero_scratch_slots_dw(uint32_t scr_base, uint32_t n_slots) {
    if constexpr (TALL == 32u) {
        return;
    }
    for (uint32_t s = 0u; s < n_slots; ++s) {
        uint32_t* p = reinterpret_cast<uint32_t*>(scr_base + (s << 11));
        if constexpr (TALL == 16u) {
            for (uint32_t i = 256u; i < 512u; ++i) {
                p[i] = 0u;
            }
        } else {
            for (uint32_t i = 64u; i < 128u; ++i) {
                p[i] = 0u;
            }
            for (uint32_t i = 192u; i < 512u; ++i) {
                p[i] = 0u;
            }
        }
    }
    l1_fence_dw_w(scr_base + (n_slots << 11) - 4u);
}

template <uint32_t TALL>
FORCE_INLINE void expand_bf16_tall_to_32_prezero_dw(uint32_t src, uint32_t dst_2048) {
    const uint32_t* s = reinterpret_cast<const uint32_t*>(src);
    uint32_t* d = reinterpret_cast<uint32_t*>(dst_2048);
    if constexpr (TALL == 32u) {
        for (uint32_t i = 0u; i < 512u; ++i) {
            d[i] = s[i];
        }
        l1_fence_dw_w(dst_2048 + 2044u);
    } else if constexpr (TALL == 16u) {
        for (uint32_t i = 0u; i < 256u; ++i) {
            d[i] = s[i];
        }
        l1_fence_dw_w(dst_2048 + 1020u);
    } else {
        for (uint32_t i = 0u; i < 64u; ++i) {
            d[i] = s[i];
            d[128u + i] = s[64u + i];
        }
        l1_fence_dw_w(dst_2048 + 764u);
    }
}

template <uint32_t TALL>
FORCE_INLINE void write_bf16_tall_to_32_direct_dw(uint32_t src, uint64_t dst_noc) {
    if constexpr (TALL == 32u) {
        noc_async_write_one_packet(src, dst_noc, 2048u);
    } else if constexpr (TALL == 16u) {
        noc_async_write_one_packet(src, dst_noc, 1024u);
    } else {
        noc_async_write_one_packet(src, dst_noc, 256u);
        noc_async_write_one_packet(src + 256u, dst_noc + 512u, 256u);
    }
}

FORCE_INLINE void issue_dram_read_dw_w(uint64_t src_noc, uint32_t dst, uint32_t bytes) {
    if (bytes <= NOC_MAX_BURST_SIZE) {
        noc_async_read_one_packet(src_noc, dst, bytes);
    } else {
        noc_async_read(src_noc, dst, bytes);
    }
}

template <uint32_t MODE, uint32_t ZERO_PAD, uint32_t TALL, typename Acc0, typename Acc1, typename Acc2>
FORCE_INLINE void write_one_tile_dw(
    const Acc0& acc0,
    const Acc1& acc1,
    const Acc2& acc2,
    uint32_t g_idx,
    uint32_t c0_tile_off,
    uint32_t cut1,
    uint32_t cut2,
    uint32_t wba_a_tile_off,
    uint32_t src_tile,
    uint32_t dst_32) {
    if constexpr (ZERO_PAD != 0u) {
        expand_bf16_tall_to_32_prezero_dw<TALL>(src_tile, dst_32);
        if constexpr (MODE == 5u) {
            if (g_idx < cut1) {
                noc_async_write_page(c0_tile_off + g_idx, acc0, dst_32);
            } else if (g_idx < cut2) {
                noc_async_write_page(g_idx - cut1, acc1, dst_32);
            } else {
                noc_async_write_page(g_idx - cut2, acc2, dst_32);
            }
        } else if constexpr (MODE == 3u) {
            if (g_idx == 0u) {
                noc_async_write_page(0u, acc0, dst_32);
            } else {
                noc_async_write_page(wba_a_tile_off, acc1, dst_32);
            }
        } else {
            noc_async_write_page(c0_tile_off + g_idx, acc0, dst_32);
        }
    } else {
        uint64_t dst_noc = 0ULL;
        if constexpr (MODE == 5u) {
            if (g_idx < cut1) {
                dst_noc = acc0.get_noc_addr(c0_tile_off + g_idx);
            } else if (g_idx < cut2) {
                dst_noc = acc1.get_noc_addr(g_idx - cut1);
            } else {
                dst_noc = acc2.get_noc_addr(g_idx - cut2);
            }
        } else if constexpr (MODE == 3u) {
            if (g_idx == 0u) {
                dst_noc = acc0.get_noc_addr(0u);
            } else {
                dst_noc = acc1.get_noc_addr(wba_a_tile_off);
            }
        } else {
            dst_noc = acc0.get_noc_addr(c0_tile_off + g_idx);
        }
        write_bf16_tall_to_32_direct_dw<TALL>(src_tile, dst_noc);
    }
}

template <uint32_t MODE, uint32_t CB_W_SLOTS, uint32_t ZERO_PAD, uint32_t TALL, typename Acc0, typename Acc1, typename Acc2>
static inline void run_writer_core_dw(
    const Acc0& acc0,
    const Acc1& acc1,
    const Acc2& acc2,
    uint32_t b_addr,
    uint32_t bank_id,
    uint32_t local_t,
    uint32_t kt,
    uint32_t start_n,
    uint32_t n_tiles,
    uint32_t sub_w,
    uint32_t block_k,
    uint32_t c0_tile_off,
    uint32_t cut1,
    uint32_t cut2,
    uint32_t wba_a_tile_off) {
    static_assert(CB_W_SLOTS >= 2u && CB_W_SLOTS <= 8u && ((CB_W_SLOTS & (CB_W_SLOTS - 1u)) == 0u));
    static_assert(TALL == 8u || TALL == 16u || TALL == 32u);
    constexpr uint32_t SLOT_MASK = CB_W_SLOTS - 1u;
    constexpr uint32_t X_TB = (TALL == 32u) ? 2048u : ((TALL == 16u) ? 1024u : 512u);

    if (n_tiles == 0u || kt == 0u) {
        return;
    }

    constexpr tt::CBIndex cb_w1 = tt::CBIndex::c_2;
    constexpr tt::CBIndex cb_scr = tt::CBIndex::c_15;
    constexpr tt::CBIndex cb_out = tt::CBIndex::c_16;

    const uint32_t b_tile_bytes = get_tile_size(cb_w1);
    const uint32_t b_bank_off = local_t * kt * b_tile_bytes;
    const uint32_t slot_tiles = block_k * sub_w;
    const uint32_t slot_bytes = slot_tiles * b_tile_bytes;
    const uint32_t w_base = get_write_ptr(cb_w1);
    const uint32_t k_step = block_k << 1;
    const uint32_t out_total = (n_tiles + sub_w - 1u) / sub_w;

    uint32_t pre_ni = 0u;
    uint32_t pre_k0 = block_k;
    uint32_t pre_blk_boff = b_bank_off;
    uint32_t pre_blk_idx = 0u;
    uint32_t started = 0u;
    uint32_t handed = 0u;
    uint32_t slot = 0u;
    uint32_t out_drained = 0u;

    if (block_k < kt) {
        while (started < CB_W_SLOTS && pre_ni < n_tiles) {
            uint32_t cur_w = (pre_ni + sub_w <= n_tiles) ? sub_w : (n_tiles - pre_ni);
            uint32_t row_bytes = cur_w * b_tile_bytes;
            uint32_t cur_k = (pre_k0 + block_k <= kt) ? block_k : (kt - pre_k0);
            while (!noc_cmd_buf_ready(noc_index, read_cmd_buf)) {
            }
            uint32_t dst = w_base + slot * slot_bytes;
            uint32_t bytes = cur_k * row_bytes;
            uint64_t b_noc = get_noc_addr_from_bank_id<true>(bank_id, b_addr + pre_blk_boff + pre_k0 * row_bytes);
            noc_async_read_set_trid(1u + (started & SLOT_MASK));
            issue_dram_read_dw_w(b_noc, dst, bytes);
            slot = (slot + 1u) & SLOT_MASK;
            ++started;
            if (pre_k0 + k_step < kt) {
                pre_k0 += k_step;
            } else {
                pre_blk_boff += kt * row_bytes;
                pre_ni += sub_w;
                ++pre_blk_idx;
                pre_k0 = block_k;
            }
        }
    }

    uint32_t scr_base = 0u;
    if constexpr (ZERO_PAD != 0u) {
        scr_base = get_write_ptr(cb_scr);
        zero_scratch_slots_dw<TALL>(scr_base, sub_w);
    }

    auto drain_one_out = [&]() {
        uint32_t b_ni = out_drained * sub_w;
        uint32_t b_cur_w = (b_ni + sub_w <= n_tiles) ? sub_w : (n_tiles - b_ni);
        if constexpr (ZERO_PAD != 0u) {
            if (out_drained > 0u) {
                noc_async_writes_flushed();
            }
            invalidate_l1_cache();
            uint32_t l1_read = get_read_ptr(cb_out);
            for (uint32_t wi = 0u; wi < b_cur_w; ++wi) {
                uint32_t dst_32 = scr_base + (wi << 11);
                expand_bf16_tall_to_32_prezero_dw<TALL>(l1_read, dst_32);
                l1_read += X_TB;
            }
            cb_pop_front(cb_out, sub_w);
            for (uint32_t wi = 0u; wi < b_cur_w; ++wi) {
                uint32_t g_idx = start_n + b_ni + wi;
                uint32_t dst_32 = scr_base + (wi << 11);
                if constexpr (MODE == 5u) {
                    if (g_idx < cut1) {
                        noc_async_write_page(c0_tile_off + g_idx, acc0, dst_32);
                    } else if (g_idx < cut2) {
                        noc_async_write_page(g_idx - cut1, acc1, dst_32);
                    } else {
                        noc_async_write_page(g_idx - cut2, acc2, dst_32);
                    }
                } else if constexpr (MODE == 3u) {
                    if (g_idx == 0u) {
                        noc_async_write_page(0u, acc0, dst_32);
                    } else {
                        noc_async_write_page(wba_a_tile_off, acc1, dst_32);
                    }
                } else {
                    noc_async_write_page(c0_tile_off + g_idx, acc0, dst_32);
                }
            }
        } else {
            uint32_t l1_read = get_read_ptr(cb_out);
            for (uint32_t wi = 0u; wi < b_cur_w; ++wi) {
                uint32_t g_idx = start_n + b_ni + wi;
                write_one_tile_dw<MODE, 0u, TALL>(
                    acc0, acc1, acc2, g_idx, c0_tile_off, cut1, cut2, wba_a_tile_off, l1_read, 0u);
                l1_read += X_TB;
            }
            noc_async_writes_flushed();
            cb_pop_front(cb_out, sub_w);
        }
        ++out_drained;
    };

    uint32_t blk_boff = pre_blk_boff;
    uint32_t blk_idx = pre_blk_idx;
    for (uint32_t ni = pre_ni; ni < n_tiles; ni += sub_w, ++blk_idx) {
        while (blk_idx >= out_drained + 2u) {
            if (handed < started && noc_cmd_buf_ready(noc_index, read_cmd_buf) &&
                ncrisc_noc_read_with_transaction_id_flushed(noc_index, 1u + (handed & SLOT_MASK))) {
                cb_push_back(cb_w1, slot_tiles);
                ++handed;
            }
            if (out_drained < out_total && cb_pages_available_at_front(cb_out, sub_w)) {
                drain_one_out();
            }
        }
        uint32_t cur_w = (ni + sub_w <= n_tiles) ? sub_w : (n_tiles - ni);
        uint32_t row_bytes = cur_w * b_tile_bytes;
        uint32_t k_init = (ni == pre_ni) ? pre_k0 : block_k;
        for (uint32_t k0 = k_init; k0 < kt; k0 += k_step) {
            uint32_t cur_k = (k0 + block_k <= kt) ? block_k : (kt - k0);
            while ((started - handed) >= CB_W_SLOTS ||
                   !cb_pages_reservable_at_back(cb_w1, (started - handed + 1u) * slot_tiles)) {
                if (handed < started && noc_cmd_buf_ready(noc_index, read_cmd_buf) &&
                    ncrisc_noc_read_with_transaction_id_flushed(noc_index, 1u + (handed & SLOT_MASK))) {
                    cb_push_back(cb_w1, slot_tiles);
                    ++handed;
                }
                if (out_drained < out_total && cb_pages_available_at_front(cb_out, sub_w)) {
                    drain_one_out();
                }
            }
            while (!noc_cmd_buf_ready(noc_index, read_cmd_buf)) {
            }
            uint32_t dst = w_base + slot * slot_bytes;
            uint32_t bytes = cur_k * row_bytes;
            uint64_t b_noc = get_noc_addr_from_bank_id<true>(bank_id, b_addr + blk_boff + k0 * row_bytes);
            noc_async_read_set_trid(1u + (started & SLOT_MASK));
            issue_dram_read_dw_w(b_noc, dst, bytes);
            slot = (slot + 1u) & SLOT_MASK;
            ++started;
        }
        blk_boff += kt * row_bytes;
    }

    while (handed < started || out_drained < out_total) {
        if (handed < started && noc_cmd_buf_ready(noc_index, read_cmd_buf) &&
            ncrisc_noc_read_with_transaction_id_flushed(noc_index, 1u + (handed & SLOT_MASK))) {
            cb_push_back(cb_w1, slot_tiles);
            ++handed;
        }
        if (out_drained < out_total && cb_pages_available_at_front(cb_out, sub_w)) {
            drain_one_out();
        }
    }

    noc_async_read_barrier();
    while (!noc_cmd_buf_ready(noc_index, read_cmd_buf)) {
    }
    noc_async_read_set_trid(0u);
    noc_async_write_barrier();
    noc_async_atomic_barrier();
}

template <uint32_t MODE, uint32_t CB_W_SLOTS, uint32_t ZERO_PAD, uint32_t TALL>
static inline void dispatch_writer_dense_dec_wide() {
    uint32_t b_addr = get_common_arg_val<uint32_t>(0);
    uint32_t kt = get_common_arg_val<uint32_t>(1);
    uint32_t sub_w = get_common_arg_val<uint32_t>(2);
    uint32_t block_k = get_common_arg_val<uint32_t>(3);
    uint32_t geom_pk = get_common_arg_val<uint32_t>(4);
    uint32_t c0_addr = get_common_arg_val<uint32_t>(5);
    uint32_t c0_tile_off = get_common_arg_val<uint32_t>(6);

    uint32_t origin_x = geom_pk & 0xFFu;
    uint32_t origin_y = (geom_pk >> 8) & 0xFFu;
    uint32_t rect_w = (geom_pk >> 16) & 0xFFu;
    uint32_t core_idx = (get_absolute_logical_y() - origin_y) * rect_w + (get_absolute_logical_x() - origin_x);

    constexpr uint32_t W_TABLE_OFF = (MODE == 5u) ? 11u : ((MODE == 3u) ? 8u : 7u);
    uint32_t pk = get_common_arg_val<uint32_t>(W_TABLE_OFF + core_idx);
    uint32_t bank_id = pk & 0x7u;
    uint32_t start_n = (pk >> 3) & 0x3FFu;
    uint32_t n_tiles = (pk >> 13) & 0x3Fu;
    uint32_t local_t = pk >> 19;

    if (n_tiles == 0u || kt == 0u) {
        return;
    }

    constexpr auto c0_args = TensorAccessorArgs<(MODE - MODE) + 4u>();
    const auto acc0 = TensorAccessor(c0_args, c0_addr, 2048u);

    if constexpr (MODE == 5u) {
        constexpr auto c1_args = TensorAccessorArgs<(MODE - 5u) + c0_args.next_compile_time_args_offset()>();
        constexpr auto c2_args = TensorAccessorArgs<(MODE - 5u) + c1_args.next_compile_time_args_offset()>();
        uint32_t c1_addr = get_common_arg_val<uint32_t>(7);
        uint32_t c2_addr = get_common_arg_val<uint32_t>(8);
        uint32_t cut1 = get_common_arg_val<uint32_t>(9);
        uint32_t cut2 = get_common_arg_val<uint32_t>(10);
        const auto acc1 = TensorAccessor(c1_args, c1_addr, 2048u);
        const auto acc2 = TensorAccessor(c2_args, c2_addr, 2048u);
        run_writer_core_dw<5u, CB_W_SLOTS, ZERO_PAD, TALL>(
            acc0, acc1, acc2, b_addr, bank_id, local_t, kt, start_n, n_tiles, sub_w, block_k, c0_tile_off, cut1, cut2, 0u);
    } else if constexpr (MODE == 3u) {
        constexpr auto a_args = TensorAccessorArgs<(MODE - 3u) + c0_args.next_compile_time_args_offset()>();
        uint32_t wba_a_addr = c0_tile_off;
        uint32_t wba_a_tile_off = get_common_arg_val<uint32_t>(7);
        const auto acc1 = TensorAccessor(a_args, wba_a_addr, 2048u);
        uint32_t dummy = 0u;
        run_writer_core_dw<3u, CB_W_SLOTS, ZERO_PAD, TALL>(
            acc0, acc1, dummy, b_addr, bank_id, local_t, kt, start_n, n_tiles, sub_w, block_k, 0u, 0u, 0u, wba_a_tile_off);
    } else {
        uint32_t dummy = 0u;
        run_writer_core_dw<0u, CB_W_SLOTS, ZERO_PAD, TALL>(
            acc0, dummy, dummy, b_addr, bank_id, local_t, kt, start_n, n_tiles, sub_w, block_k, c0_tile_off, 0u, 0u, 0u);
    }
}

}

void kernel_main() {
    constexpr uint32_t mode = get_compile_time_arg_val(0);
    constexpr uint32_t cb_w_slots = get_compile_time_arg_val(1);
    constexpr uint32_t zero_pad = get_compile_time_arg_val(2);
    constexpr uint32_t tall = get_compile_time_arg_val(3);
    dispatch_writer_dense_dec_wide<mode, cb_w_slots, zero_pad, tall>();
}
