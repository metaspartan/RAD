#include <cstdint>
#include "api/dataflow/dataflow_api.h"

namespace {

template <uint32_t MODE, typename Acc0, typename Acc1, typename Acc2>
FORCE_INLINE void drain_one_out_block(
    const Acc0& acc0,
    const Acc1& acc1,
    const Acc2& acc2,
    uint32_t start_n,
    uint32_t out_ni,
    uint32_t n_tiles,
    uint32_t sub_w,
    uint32_t c0_tile_off,
    uint32_t cut1,
    uint32_t cut2,
    uint32_t a_tile_off) {
    constexpr tt::CBIndex cb_out = tt::CBIndex::c_16;
    uint32_t out_cur_w = (out_ni + sub_w <= n_tiles) ? sub_w : (n_tiles - out_ni);
    uint32_t l1_read = get_read_ptr(cb_out);
    for (uint32_t wi = 0u; wi < out_cur_w; ++wi) {
        uint32_t g_idx = start_n + out_ni + wi;
        if constexpr (MODE == 5u) {
            if (g_idx < cut1) {
                noc_async_write_page(c0_tile_off + g_idx, acc0, l1_read);
            } else if (g_idx < cut2) {
                noc_async_write_page(g_idx - cut1, acc1, l1_read);
            } else {
                noc_async_write_page(g_idx - cut2, acc2, l1_read);
            }
        } else if constexpr (MODE == 3u) {
            if (g_idx == 0u) {
                noc_async_write_page(0u, acc0, l1_read);
            } else {
                noc_async_write_page(a_tile_off, acc1, l1_read);
            }
        } else {
            noc_async_write_page(c0_tile_off + g_idx, acc0, l1_read);
        }
        l1_read += 2048u;
    }
    noc_async_writes_flushed();
    cb_pop_front(cb_out, sub_w);
}

template <uint32_t MODE, typename Acc0, typename Acc1, typename Acc2>
static inline void run_mm_bank_dual_writer(
    const Acc0& acc0,
    const Acc1& acc1,
    const Acc2& acc2,
    uint32_t b_addr,
    uint32_t bank_id,
    uint32_t b_bank_off,
    uint32_t kt,
    uint32_t start_n,
    uint32_t n_tiles,
    uint32_t sub_w,
    uint32_t block_k,
    uint32_t c0_tile_off,
    uint32_t cut1,
    uint32_t cut2,
    uint32_t a_tile_off) {
    constexpr tt::CBIndex cb_w1 = tt::CBIndex::c_3;
    constexpr tt::CBIndex cb_out = tt::CBIndex::c_16;

    if (n_tiles == 0u || kt == 0u) {
        return;
    }

    const uint32_t b_tile_bytes = get_tile_size(cb_w1);
    const uint32_t half_slot_tiles = (block_k >> 1) * sub_w;
    uint32_t boff = b_bank_off;
    bool prev_pending = false;
    uint32_t out_ni = 0u;

    auto try_drain_out = [&]() {
        while (out_ni < n_tiles && cb_pages_available_at_front(cb_out, sub_w)) {
            drain_one_out_block<MODE>(acc0, acc1, acc2, start_n, out_ni, n_tiles, sub_w, c0_tile_off, cut1, cut2, a_tile_off);
            out_ni += sub_w;
        }
    };

    for (uint32_t ni = 0u; ni < n_tiles; ni += sub_w) {
        uint32_t cur_w = (ni + sub_w <= n_tiles) ? sub_w : (n_tiles - ni);
        for (uint32_t k0 = 0u; k0 < kt; k0 += block_k) {
            uint32_t cur_k = (k0 + block_k <= kt) ? block_k : (kt - k0);
            uint32_t half_k = cur_k >> 1;
            uint32_t half_bytes = half_k * cur_w * b_tile_bytes;
            if (prev_pending) {
                noc_async_read_barrier();
                cb_push_back(cb_w1, half_slot_tiles);
            }
            while (!cb_pages_reservable_at_back(cb_w1, half_slot_tiles)) {
                try_drain_out();
            }
            cb_reserve_back(cb_w1, half_slot_tiles);
            uint32_t l1_b = get_write_ptr(cb_w1);
            uint64_t b_noc = get_noc_addr_from_bank_id<true>(bank_id, b_addr + boff + half_bytes);
            noc_async_read(b_noc, l1_b, half_bytes);
            boff += (half_bytes << 1);
            prev_pending = true;
            try_drain_out();
        }
    }

    if (prev_pending) {
        noc_async_read_barrier();
        cb_push_back(cb_w1, half_slot_tiles);
    }

    while (out_ni < n_tiles) {
        cb_wait_front(cb_out, sub_w);
        drain_one_out_block<MODE>(acc0, acc1, acc2, start_n, out_ni, n_tiles, sub_w, c0_tile_off, cut1, cut2, a_tile_off);
        out_ni += sub_w;
    }

    noc_async_read_barrier();
    noc_async_write_barrier();
}

template <uint32_t MODE>
static FORCE_INLINE void dispatch_mm_bank_dual_writer() {
    uint32_t b_addr = get_arg_val<uint32_t>(0);
    uint32_t bank_id = get_arg_val<uint32_t>(1);
    uint32_t b_bank_off = get_arg_val<uint32_t>(2);
    uint32_t kt = get_arg_val<uint32_t>(3);
    uint32_t start_n = get_arg_val<uint32_t>(4);
    uint32_t n_tiles = get_arg_val<uint32_t>(5);
    uint32_t sub_w = get_arg_val<uint32_t>(6);
    uint32_t block_k = get_arg_val<uint32_t>(7);
    uint32_t c0_addr = get_arg_val<uint32_t>(8);
    uint32_t c0_tile_off = get_arg_val<uint32_t>(9);

    constexpr auto c0_args = TensorAccessorArgs<(MODE - MODE) + 1u>();
    const auto acc0 = TensorAccessor(c0_args, c0_addr, 2048u);

    if constexpr (MODE == 5u) {
        constexpr auto c1_args = TensorAccessorArgs<(MODE - 5u) + c0_args.next_compile_time_args_offset()>();
        constexpr auto c2_args = TensorAccessorArgs<(MODE - 5u) + c1_args.next_compile_time_args_offset()>();
        uint32_t c1_addr = get_arg_val<uint32_t>(10);
        uint32_t c2_addr = get_arg_val<uint32_t>(11);
        uint32_t cut1 = get_arg_val<uint32_t>(12);
        uint32_t cut2 = get_arg_val<uint32_t>(13);
        const auto acc1 = TensorAccessor(c1_args, c1_addr, 2048u);
        const auto acc2 = TensorAccessor(c2_args, c2_addr, 2048u);
        run_mm_bank_dual_writer<5u>(
            acc0, acc1, acc2, b_addr, bank_id, b_bank_off, kt, start_n, n_tiles, sub_w, block_k, c0_tile_off, cut1, cut2, 0u);
    } else if constexpr (MODE == 3u) {
        constexpr auto a_args = TensorAccessorArgs<(MODE - 3u) + c0_args.next_compile_time_args_offset()>();
        uint32_t a_addr = c0_tile_off;
        uint32_t a_tile_off = get_arg_val<uint32_t>(10);
        const auto acc1 = TensorAccessor(a_args, a_addr, 2048u);
        uint32_t dummy = 0u;
        run_mm_bank_dual_writer<3u>(
            acc0, acc1, dummy, b_addr, bank_id, b_bank_off, kt, start_n, n_tiles, sub_w, block_k, 0u, 0u, 0u, a_tile_off);
    } else {
        uint32_t dummy = 0u;
        run_mm_bank_dual_writer<0u>(
            acc0, dummy, dummy, b_addr, bank_id, b_bank_off, kt, start_n, n_tiles, sub_w, block_k, c0_tile_off, 0u, 0u, 0u);
    }
}

}

void kernel_main() {
    constexpr uint32_t mode = get_compile_time_arg_val(0);
    dispatch_mm_bank_dual_writer<mode>();
}
