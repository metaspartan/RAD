#include <cstdint>
#include "api/dataflow/dataflow_api.h"

namespace {

constexpr uint32_t WS_CHANNEL = 3u;

struct TakenTracker {
    uint32_t cb;
    uint32_t tiles;
    uint32_t times;
    uint16_t seen;

    TakenTracker(uint32_t cb_idx, uint32_t step_tiles)
        : cb(cb_idx),
          tiles(step_tiles),
          times(0u),
          seen(static_cast<uint16_t>(*get_cb_tiles_acked_ptr(cb_idx))) {}

    FORCE_INLINE uint32_t now() {
        const uint16_t cur = static_cast<uint16_t>(*get_cb_tiles_acked_ptr(cb));
        while (static_cast<uint16_t>(cur - seen) >= tiles) {
            seen = static_cast<uint16_t>(seen + tiles);
            ++times;
        }
        return times;
    }
};

}

void kernel_main() {
    constexpr uint32_t kt = get_compile_time_arg_val(0);
    constexpr uint32_t block = get_compile_time_arg_val(1);
    constexpr uint32_t rows = get_compile_time_arg_val(2);
    constexpr uint32_t columns = get_compile_time_arg_val(3);
    constexpr uint32_t turns = get_compile_time_arg_val(4);
    constexpr uint32_t passes = get_compile_time_arg_val(5);
    constexpr uint32_t slots = get_compile_time_arg_val(6);
    constexpr uint32_t mt = get_compile_time_arg_val(7);
    constexpr uint32_t nt = get_compile_time_arg_val(8);
    constexpr uint32_t is_split3 = get_compile_time_arg_val(9);
    constexpr uint32_t dual_y = get_compile_time_arg_val(10);
    constexpr uint32_t c_tb = get_compile_time_arg_val(11);

    constexpr uint32_t blocks = kt / block;
    constexpr uint32_t piece = rows * block;
    constexpr uint32_t pieces = passes * turns * blocks;
    constexpr uint32_t out_tiles = rows * columns;
    constexpr uint32_t all_out = passes * turns;
    constexpr tt::CBIndex cb_x = tt::CBIndex::c_0;
    constexpr tt::CBIndex cb_y = tt::CBIndex::c_16;

    if (pieces == 0u || mt == 0u) {
        return;
    }

    const uint32_t worker_id = get_arg_val<uint32_t>(0);
    const uint32_t group_id = get_arg_val<uint32_t>(1);
    const uint32_t root_x = get_arg_val<uint32_t>(2);
    const uint32_t root_y = get_arg_val<uint32_t>(3);
    const uint32_t sem_there_id = get_arg_val<uint32_t>(4);
    const uint32_t do_y = get_arg_val<uint32_t>(5);
    const uint32_t c0_addr = get_arg_val<uint32_t>(6);
    const uint32_t c1_addr = get_arg_val<uint32_t>(7);
    const uint32_t c2_addr = get_arg_val<uint32_t>(8);
    const uint32_t cut1 = get_arg_val<uint32_t>(9);
    const uint32_t cut2 = get_arg_val<uint32_t>(10);

    uint64_t root_free_noc[8];
    for (uint32_t s = 0u; s < slots; ++s) {
        const uint32_t sem_addr = get_semaphore(get_arg_val<uint32_t>(11u + s));
        root_free_noc[s] = get_noc_addr(root_x, root_y, sem_addr);
    }

    const uint32_t there_addr = get_semaphore(sem_there_id);
    volatile tt_l1_ptr uint32_t* there_ptr = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(there_addr);

    const uint32_t nt0 = (is_split3 != 0u) ? cut1 : nt;
    const uint32_t nt1 = (is_split3 != 0u) ? ((cut2 == 0xFFFFFFFFu) ? (nt - cut1) : (cut2 - cut1)) : nt;
    const uint32_t nt2 = (is_split3 != 0u) ? ((cut2 == 0xFFFFFFFFu) ? 0u : (nt - cut2)) : 0u;
    const uint32_t row_base = group_id * turns * rows;

    TakenTracker taken(cb_x, piece);
    uint32_t came = 0u;
    uint32_t free_cnt = 0u;
    uint32_t y_gone = (dual_y != 0u && do_y != 0u) ? 0u : all_out;

    while (free_cnt < pieces || y_gone < all_out) {
        if constexpr (dual_y != 0u) {
            if (y_gone < all_out && cb_pages_available_at_front(cb_y, out_tiles)) {
                const uint32_t pass = y_gone / turns;
                const uint32_t turn = y_gone % turns;
                const uint32_t row0 = row_base + turn * rows;
                const uint32_t col0 = (worker_id * passes + pass) * columns;
                uint32_t from = get_read_ptr(cb_y);
                for (uint32_t r = 0u; r < rows; ++r) {
                    const uint32_t row = row0 + r;
                    for (uint32_t c = 0u; c < columns; ++c, from += c_tb) {
                        const uint32_t col = col0 + c;
                        if (row < mt && col < nt) {
                            if constexpr (is_split3 != 0u) {
                                uint32_t tile = 0u;
                                uint32_t dst_base = c0_addr;
                                if (col < cut1) {
                                    tile = row * nt0 + col;
                                    dst_base = c0_addr;
                                } else if (col < cut2) {
                                    tile = row * nt1 + (col - cut1);
                                    dst_base = c1_addr;
                                } else {
                                    tile = row * nt2 + (col - cut2);
                                    dst_base = c2_addr;
                                }
                                const uint64_t dst = get_noc_addr_from_bank_id<true>(tile & 7u, dst_base + (tile >> 3) * c_tb);
                                noc_async_write_one_packet(from, dst, c_tb, noc_index, WS_CHANNEL);
                            } else {
                                const uint32_t tile = row * nt + col;
                                const uint64_t dst = get_noc_addr_from_bank_id<true>(tile & 7u, c0_addr + (tile >> 3) * c_tb);
                                noc_async_write_one_packet(from, dst, c_tb, noc_index, WS_CHANNEL);
                            }
                        }
                    }
                }
                noc_async_writes_flushed();
                cb_pop_front(cb_y, out_tiles);
                ++y_gone;
            }
        }

        invalidate_l1_cache();
        const uint32_t target = *there_ptr;
        while (static_cast<int32_t>(target - came) > 0) {
            cb_push_back(cb_x, piece);
            ++came;
        }
        const uint32_t now = taken.now();
        while (free_cnt < now) {
            noc_semaphore_inc(root_free_noc[free_cnt % slots], 1u);
            ++free_cnt;
        }
    }

    if constexpr (dual_y != 0u) {
        if (do_y != 0u) {
            noc_async_write_barrier();
        }
    }
    noc_async_atomic_barrier();
}
