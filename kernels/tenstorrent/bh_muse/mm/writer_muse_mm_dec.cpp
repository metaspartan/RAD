#include <cstdint>
#include "api/dataflow/dataflow_api.h"

namespace {

template <uint32_t TALL>
FORCE_INLINE void write_bf16_tall_direct(uint32_t src, uint64_t dst_noc) {
    if constexpr (TALL == 32u) {
        noc_async_write_one_packet(src, dst_noc, 2048u);
    } else if constexpr (TALL == 16u) {
        noc_async_write_one_packet(src, dst_noc, 1024u);
    } else {
        noc_async_write_one_packet(src, dst_noc, 256u);
        noc_async_write_one_packet(src + 256u, dst_noc + 512u, 256u);
    }
}

FORCE_INLINE void issue_dram_read_mdec_w(uint64_t src_noc, uint32_t dst, uint32_t bytes) {
    if (bytes <= 8192u) {
        noc_async_read_one_packet(src_noc, dst, bytes);
    } else {
        noc_async_read(src_noc, dst, bytes);
    }
}

template <uint32_t ACT_MODE, uint32_t CB_W_SLOTS, uint32_t TALL, typename Acc0, typename Acc1, typename Acc2, typename Acc3>
static inline void run_writer_muse_mm_dec_core(
    const Acc0& acc0,
    const Acc1& acc1,
    const Acc2& acc2,
    const Acc3& acc3,
    uint32_t b_addr,
    uint32_t bank_id,
    uint32_t local_t,
    uint32_t kt,
    uint32_t start_n,
    uint32_t n_tiles,
    uint32_t sub_w,
    uint32_t block_k,
    uint32_t cut1,
    uint32_t cut2,
    uint32_t cut3
) {
    static_assert(CB_W_SLOTS >= 2u && CB_W_SLOTS <= 8u && ((CB_W_SLOTS & (CB_W_SLOTS - 1u)) == 0u));
    static_assert(TALL == 8u || TALL == 16u || TALL == 32u);
    constexpr uint32_t SLOT_MASK = CB_W_SLOTS - 1u;
    constexpr uint32_t X_TB = (TALL == 32u) ? 2048u : ((TALL == 16u) ? 1024u : 512u);

    if (n_tiles == 0u || kt == 0u) {
        return;
    }

    constexpr tt::CBIndex cb_w1 = tt::CBIndex::c_2;
    constexpr tt::CBIndex cb_out = tt::CBIndex::c_16;

    const uint32_t b_tile_bytes = get_tile_size(cb_w1);
    const uint32_t b_bank_off = local_t * kt * b_tile_bytes;
    const uint32_t slot_tiles = block_k * sub_w;
    const uint32_t slot_bytes = slot_tiles * b_tile_bytes;
    const uint32_t w_base = get_write_ptr(cb_w1);
    const uint32_t k_step = block_k << 1;
    const uint32_t out_chunk = (ACT_MODE == 2u) ? 2u : sub_w;
    const uint32_t out_total = (n_tiles + sub_w - 1u) / sub_w;

    uint32_t started = 0u;
    uint32_t handed = 0u;
    uint32_t slot = 0u;
    uint32_t out_drained = 0u;

    auto drain_one_out = [&]() {
        uint32_t b_ni = out_drained * sub_w;
        uint32_t b_cur_w = (ACT_MODE == 2u) ? 2u : ((b_ni + sub_w <= n_tiles) ? sub_w : (n_tiles - b_ni));
        uint32_t out_base = (ACT_MODE == 2u) ? ((start_n + b_ni) >> 1) : (start_n + b_ni);
        uint32_t l1_read = get_read_ptr(cb_out);
        for (uint32_t wi = 0u; wi < b_cur_w; ++wi) {
            uint32_t g_idx = out_base + wi;
            uint64_t dst_noc = 0ULL;
            if constexpr (ACT_MODE == 1u) {
                if (g_idx < cut1) {
                    dst_noc = acc0.get_noc_addr(g_idx);
                } else if (g_idx < cut2) {
                    dst_noc = acc1.get_noc_addr(g_idx - cut1);
                } else if (g_idx < cut3) {
                    dst_noc = acc2.get_noc_addr(g_idx - cut2);
                } else {
                    dst_noc = acc3.get_noc_addr(g_idx - cut3);
                }
            } else {
                dst_noc = acc0.get_noc_addr(g_idx);
            }
            write_bf16_tall_direct<TALL>(l1_read, dst_noc);
            l1_read += X_TB;
        }
        noc_async_writes_flushed();
        cb_pop_front(cb_out, out_chunk);
        ++out_drained;
    };

    uint32_t blk_boff = b_bank_off;
    uint32_t blk_idx = 0u;
    for (uint32_t ni = 0u; ni < n_tiles; ni += sub_w, ++blk_idx) {
        while (blk_idx >= out_drained + 2u) {
            if (handed < started && noc_cmd_buf_ready(noc_index, read_cmd_buf) &&
                ncrisc_noc_read_with_transaction_id_flushed(noc_index, 1u + (handed % 12u))) {
                cb_push_back(cb_w1, slot_tiles);
                ++handed;
            }
            if (out_drained < out_total && cb_pages_available_at_front(cb_out, out_chunk)) {
                drain_one_out();
            }
        }
        uint32_t cur_w = (ni + sub_w <= n_tiles) ? sub_w : (n_tiles - ni);
        uint32_t row_bytes = cur_w * b_tile_bytes;
        for (uint32_t k0 = block_k; k0 < kt; k0 += k_step) {
            uint32_t cur_k = (k0 + block_k <= kt) ? block_k : (kt - k0);
            while ((started - handed) >= CB_W_SLOTS ||
                   !cb_pages_reservable_at_back(cb_w1, (started - handed + 1u) * slot_tiles)) {
                if (handed < started && noc_cmd_buf_ready(noc_index, read_cmd_buf) &&
                    ncrisc_noc_read_with_transaction_id_flushed(noc_index, 1u + (handed % 12u))) {
                    cb_push_back(cb_w1, slot_tiles);
                    ++handed;
                }
                if (out_drained < out_total && cb_pages_available_at_front(cb_out, out_chunk)) {
                    drain_one_out();
                }
            }
            while (!noc_cmd_buf_ready(noc_index, read_cmd_buf)) {
            }
            uint32_t dst = w_base + slot * slot_bytes;
            uint64_t b_noc = get_noc_addr_from_bank_id<true>(bank_id, b_addr + blk_boff + k0 * row_bytes);
            noc_async_read_set_trid(1u + (started % 12u));
            issue_dram_read_mdec_w(b_noc, dst, cur_k * row_bytes);
            slot = (slot + 1u) & SLOT_MASK;
            ++started;
        }
        blk_boff += kt * row_bytes;
    }

    while (handed < started || out_drained < out_total) {
        if (handed < started && noc_cmd_buf_ready(noc_index, read_cmd_buf) &&
            ncrisc_noc_read_with_transaction_id_flushed(noc_index, 1u + (handed % 12u))) {
            cb_push_back(cb_w1, slot_tiles);
            ++handed;
        }
        if (out_drained < out_total && cb_pages_available_at_front(cb_out, out_chunk)) {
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

template <uint32_t ACT_MODE, uint32_t CB_W_SLOTS, uint32_t TALL>
static inline void dispatch_writer_muse_mm_dec() {
    const uint32_t b_addr = get_common_arg_val<uint32_t>(0);
    const uint32_t kt = get_common_arg_val<uint32_t>(1);
    const uint32_t sub_w = get_common_arg_val<uint32_t>(2);
    const uint32_t block_k = get_common_arg_val<uint32_t>(3);
    const uint32_t geom_pk = get_common_arg_val<uint32_t>(4);
    const uint32_t c0_addr = get_common_arg_val<uint32_t>(5);

    const uint32_t origin_x = geom_pk & 0xFFu;
    const uint32_t origin_y = (geom_pk >> 8) & 0xFFu;
    const uint32_t rect_w = (geom_pk >> 16) & 0xFFu;
    const uint32_t core_idx = (get_absolute_logical_y() - origin_y) * rect_w + (get_absolute_logical_x() - origin_x);

    constexpr uint32_t W_TABLE_OFF = (ACT_MODE == 1u) ? 16u : 10u;
    const uint32_t pk = get_common_arg_val<uint32_t>(W_TABLE_OFF + core_idx);
    const uint32_t bank_id = pk & 0x7u;
    const uint32_t n_tiles = (pk >> 3) & 0x3FFu;
    const uint32_t local_t = pk >> 13;

    if (n_tiles == 0u || kt == 0u) {
        return;
    }

    const uint32_t b_start_off = (ACT_MODE == 1u) ? 12u : 6u;
    const uint32_t b_start_pk = get_common_arg_val<uint32_t>(b_start_off + (bank_id >> 1));
    const uint32_t bank_start_n = (b_start_pk >> ((bank_id & 1u) << 4)) & 0xFFFFu;
    const uint32_t start_n = bank_start_n + local_t;

    constexpr auto c0_args = TensorAccessorArgs<(ACT_MODE - ACT_MODE) + 3u>();
    const auto acc0 = TensorAccessor(c0_args, c0_addr, 2048u);

    if constexpr (ACT_MODE == 1u) {
        constexpr auto c1_args = TensorAccessorArgs<c0_args.next_compile_time_args_offset()>();
        constexpr auto c2_args = TensorAccessorArgs<c1_args.next_compile_time_args_offset()>();
        constexpr auto c3_args = TensorAccessorArgs<c2_args.next_compile_time_args_offset()>();
        const uint32_t c1_addr = get_common_arg_val<uint32_t>(6);
        const uint32_t c2_addr = get_common_arg_val<uint32_t>(7);
        const uint32_t c3_addr = get_common_arg_val<uint32_t>(8);
        const uint32_t cut1 = get_common_arg_val<uint32_t>(9);
        const uint32_t cut2 = get_common_arg_val<uint32_t>(10);
        const uint32_t cut3 = get_common_arg_val<uint32_t>(11);
        const auto acc1 = TensorAccessor(c1_args, c1_addr, 2048u);
        const auto acc2 = TensorAccessor(c2_args, c2_addr, 2048u);
        const auto acc3 = TensorAccessor(c3_args, c3_addr, 2048u);
        run_writer_muse_mm_dec_core<1u, CB_W_SLOTS, TALL>(
            acc0, acc1, acc2, acc3, b_addr, bank_id, local_t, kt, start_n, n_tiles, sub_w, block_k, cut1, cut2, cut3);
    } else {
        uint32_t dummy = 0u;
        run_writer_muse_mm_dec_core<ACT_MODE, CB_W_SLOTS, TALL>(
            acc0, dummy, dummy, dummy, b_addr, bank_id, local_t, kt, start_n, n_tiles, sub_w, block_k, 0u, 0u, 0u);
    }
}

}

void kernel_main() {
    constexpr uint32_t act_mode = get_compile_time_arg_val(0);
    constexpr uint32_t cb_w_slots = get_compile_time_arg_val(1);
    constexpr uint32_t tall = get_compile_time_arg_val(2);
    dispatch_writer_muse_mm_dec<act_mode, cb_w_slots, tall>();
}
