#include <cstdint>
#include "api/dataflow/dataflow_api.h"

namespace {

FORCE_INLINE void l1_fence_dml_w(uint32_t addr) {
    const uint32_t v = *reinterpret_cast<const volatile uint32_t*>(addr);
    asm volatile("addi zero, %0, 0" :: "r"(v) : "memory");
}

FORCE_INLINE void zero_scratch_slots_dml(uint32_t scr_base, uint32_t n_slots) {
    uint32_t* p = reinterpret_cast<uint32_t*>(scr_base);
    uint32_t n_words = n_slots << 9;
    for (uint32_t i = 0u; i < n_words; ++i) {
        p[i] = 0u;
    }
    l1_fence_dml_w(scr_base + (n_words << 2) - 4u);
}

template <uint32_t TALL>
FORCE_INLINE void expand_bf16_tall_to_32_prezero_dml(uint32_t src, uint32_t dst_2048) {
    const uint32_t* s = reinterpret_cast<const uint32_t*>(src);
    uint32_t* d = reinterpret_cast<uint32_t*>(dst_2048);
    if constexpr (TALL == 32u) {
        for (uint32_t i = 0u; i < 512u; ++i) {
            d[i] = s[i];
        }
        l1_fence_dml_w(dst_2048 + 2044u);
    } else if constexpr (TALL == 16u) {
        for (uint32_t i = 0u; i < 256u; ++i) {
            d[i] = s[i];
        }
        l1_fence_dml_w(dst_2048 + 1020u);
    } else {
        for (uint32_t i = 0u; i < 64u; ++i) {
            d[i] = s[i];
            d[128u + i] = s[64u + i];
        }
        l1_fence_dml_w(dst_2048 + 764u);
    }
}

template <uint32_t TALL>
FORCE_INLINE void write_bf16_tall_to_32_direct_dml(uint32_t src, uint64_t dst_noc) {
    if constexpr (TALL == 32u) {
        noc_async_write_one_packet(src, dst_noc, 2048u);
    } else if constexpr (TALL == 16u) {
        noc_async_write_one_packet(src, dst_noc, 1024u);
    } else {
        noc_async_write_one_packet(src, dst_noc, 256u);
        noc_async_write_one_packet(src + 256u, dst_noc + 512u, 256u);
    }
}

template <uint32_t MODE, uint32_t ZERO_PAD, uint32_t TALL, typename Acc0, typename Acc1, typename Acc2>
FORCE_INLINE void write_one_tile_dml(
    const Acc0& acc0,
    const Acc1& acc1,
    const Acc2& acc2,
    uint32_t g_idx,
    uint32_t c0_tile_off,
    uint32_t cut1,
    uint32_t cut2,
    uint32_t src,
    uint32_t dst_32) {
    if constexpr (ZERO_PAD != 0u) {
        expand_bf16_tall_to_32_prezero_dml<TALL>(src, dst_32);
        if constexpr (MODE == 5u) {
            if (g_idx < cut1) {
                noc_async_write_page(c0_tile_off + g_idx, acc0, dst_32);
            } else if (g_idx < cut2) {
                noc_async_write_page(g_idx - cut1, acc1, dst_32);
            } else {
                noc_async_write_page(g_idx - cut2, acc2, dst_32);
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
        } else {
            dst_noc = acc0.get_noc_addr(c0_tile_off + g_idx);
        }
        write_bf16_tall_to_32_direct_dml<TALL>(src, dst_noc);
    }
}

template <uint32_t MODE, uint32_t CB_W_SLOTS, uint32_t ZERO_PAD, uint32_t TALL, typename BAcc, typename Acc0, typename Acc1, typename Acc2>
static inline void run_writer_core_dml(
    const BAcc& b_acc,
    const Acc0& acc0,
    const Acc1& acc1,
    const Acc2& acc2,
    uint32_t kt,
    uint32_t start_n,
    uint32_t n_tiles,
    uint32_t sub_w,
    uint32_t block_k,
    uint32_t nt_total,
    uint32_t c0_tile_off,
    uint32_t cut1,
    uint32_t cut2) {
    static_assert(CB_W_SLOTS >= 2u && CB_W_SLOTS <= 8u && ((CB_W_SLOTS & (CB_W_SLOTS - 1u)) == 0u));
    static_assert(TALL == 8u || TALL == 16u || TALL == 32u);
    constexpr uint32_t SLOT_MASK = CB_W_SLOTS - 1u;
    constexpr uint32_t OUT_TILE_BYTES = (TALL == 32u) ? 2048u : ((TALL == 16u) ? 1024u : 512u);

    if (n_tiles == 0u || kt == 0u) {
        return;
    }

    constexpr tt::CBIndex cb_w1 = tt::CBIndex::c_2;
    constexpr tt::CBIndex cb_scr = tt::CBIndex::c_15;
    constexpr tt::CBIndex cb_out = tt::CBIndex::c_16;

    uint32_t scr_base = 0u;
    if constexpr (ZERO_PAD != 0u) {
        scr_base = get_write_ptr(cb_scr);
        zero_scratch_slots_dml(scr_base, sub_w);
    }

    const uint32_t b_tile_bytes = get_tile_size(cb_w1);
    const uint32_t slot_tiles = block_k * sub_w;
    const uint32_t slot_bytes = slot_tiles * b_tile_bytes;
    const uint32_t w_base = get_write_ptr(cb_w1);
    const uint32_t k_step = block_k << 1;
    const uint32_t out_total = (n_tiles + sub_w - 1u) / sub_w;

    uint32_t started = 0u;
    uint32_t handed = 0u;
    uint32_t slot = 0u;
    uint32_t out_drained = 0u;

    auto drain_one_out = [&]() {
        if constexpr (ZERO_PAD != 0u) {
            invalidate_l1_cache();
        }
        uint32_t l1_read = get_read_ptr(cb_out);
        uint32_t b_ni = out_drained * sub_w;
        uint32_t b_cur_w = (b_ni + sub_w <= n_tiles) ? sub_w : (n_tiles - b_ni);
        for (uint32_t wi = 0u; wi < b_cur_w; ++wi) {
            uint32_t g_idx = start_n + b_ni + wi;
            uint32_t dst_32 = scr_base + (wi << 11);
            write_one_tile_dml<MODE, ZERO_PAD, TALL>(
                acc0, acc1, acc2, g_idx, c0_tile_off, cut1, cut2, l1_read, dst_32);
            l1_read += OUT_TILE_BYTES;
        }
        noc_async_writes_flushed();
        cb_pop_front(cb_out, sub_w);
        ++out_drained;
    };

    uint32_t blk_idx = 0u;
    for (uint32_t ni = 0u; ni < n_tiles; ni += sub_w, ++blk_idx) {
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
        uint32_t n_base = start_n + ni;
        for (uint32_t k0 = block_k; k0 < kt; k0 += k_step) {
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
            noc_async_read_set_trid(1u + (started & SLOT_MASK));
            for (uint32_t ki = 0u; ki < cur_k; ++ki) {
                uint32_t row = (k0 + ki) * nt_total + n_base;
                for (uint32_t wi = 0u; wi < cur_w; ++wi) {
                    noc_async_read_one_packet(b_acc.get_noc_addr(row + wi), dst, b_tile_bytes);
                    dst += b_tile_bytes;
                }
            }
            slot = (slot + 1u) & SLOT_MASK;
            ++started;
        }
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
static inline void dispatch_writer_ds_mm_l1() {
    uint32_t b_addr = get_arg_val<uint32_t>(0);
    uint32_t kt = get_arg_val<uint32_t>(1);
    uint32_t start_n = get_arg_val<uint32_t>(2);
    uint32_t n_tiles = get_arg_val<uint32_t>(3);
    uint32_t sub_w = get_arg_val<uint32_t>(4);
    uint32_t block_k = get_arg_val<uint32_t>(5);
    uint32_t nt_total = get_arg_val<uint32_t>(6);
    uint32_t c0_addr = get_arg_val<uint32_t>(7);
    uint32_t c0_tile_off = get_arg_val<uint32_t>(8);

    const uint32_t b_tile_bytes = get_tile_size(tt::CBIndex::c_2);
    constexpr auto b_args = TensorAccessorArgs<(MODE - MODE) + 4u>();
    constexpr auto c0_args = TensorAccessorArgs<b_args.next_compile_time_args_offset()>();
    const auto b_acc = TensorAccessor(b_args, b_addr, b_tile_bytes);
    const auto acc0 = TensorAccessor(c0_args, c0_addr, 2048u);

    if constexpr (MODE == 5u) {
        constexpr auto c1_args = TensorAccessorArgs<(MODE - 5u) + c0_args.next_compile_time_args_offset()>();
        constexpr auto c2_args = TensorAccessorArgs<(MODE - 5u) + c1_args.next_compile_time_args_offset()>();
        uint32_t c1_addr = get_arg_val<uint32_t>(9);
        uint32_t c2_addr = get_arg_val<uint32_t>(10);
        uint32_t cut1 = get_arg_val<uint32_t>(11);
        uint32_t cut2 = get_arg_val<uint32_t>(12);
        const auto acc1 = TensorAccessor(c1_args, c1_addr, 2048u);
        const auto acc2 = TensorAccessor(c2_args, c2_addr, 2048u);
        run_writer_core_dml<5u, CB_W_SLOTS, ZERO_PAD, TALL>(
            b_acc, acc0, acc1, acc2, kt, start_n, n_tiles, sub_w, block_k, nt_total, c0_tile_off, cut1, cut2);
    } else {
        uint32_t dummy = 0u;
        run_writer_core_dml<0u, CB_W_SLOTS, ZERO_PAD, TALL>(
            b_acc, acc0, dummy, dummy, kt, start_n, n_tiles, sub_w, block_k, nt_total, c0_tile_off, 0u, 0u);
    }
}

}

void kernel_main() {
    constexpr uint32_t mode = get_compile_time_arg_val(0);
    constexpr uint32_t cb_w_slots = get_compile_time_arg_val(1);
    constexpr uint32_t zero_pad = get_compile_time_arg_val(2);
    constexpr uint32_t tall = get_compile_time_arg_val(3);
    dispatch_writer_ds_mm_l1<mode, cb_w_slots, zero_pad, tall>();
}
