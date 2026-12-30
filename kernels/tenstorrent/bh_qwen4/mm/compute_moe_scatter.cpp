#include <cstdint>
#include "api/compute/compute_kernel_api.h"
#include "api/compute/tile_move_copy.h"
#include "api/compute/eltwise_binary.h"
#include "api/compute/eltwise_binary_sfpu.h"
#include "api/compute/compute_kernel_hw_startup.h"

void kernel_main() {
    uint32_t ci_cnt = get_arg_val<uint32_t>(0);
    uint32_t tm_cnt = get_arg_val<uint32_t>(1);
    uint32_t has_shared = get_arg_val<uint32_t>(2);
    uint32_t chunk_mt = get_arg_val<uint32_t>(3);

    if (ci_cnt == 0u || tm_cnt == 0u) {
        return;
    }
    if (chunk_mt == 0u) {
        chunk_mt = 1u;
    }

    const uint32_t n_slots = (has_shared != 0u) ? 9u : 8u;

    constexpr tt::CBIndex cb_in0 = tt::CBIndex::c_0;
    constexpr tt::CBIndex cb_out = tt::CBIndex::c_16;
    constexpr tt::CBIndex cb_acc = tt::CBIndex::c_24;

    compute_kernel_hw_startup(cb_in0, cb_in0, cb_out);
    for (uint32_t ci_off = 0u; ci_off < ci_cnt; ++ci_off) {
        for (uint32_t tm0 = 0u; tm0 < tm_cnt; tm0 += chunk_mt) {
            uint32_t cur_mt = (tm0 + chunk_mt <= tm_cnt) ? chunk_mt : (tm_cnt - tm0);
            for (uint32_t tm_l = 0u; tm_l < cur_mt; ++tm_l) {
                cb_wait_front(cb_in0, n_slots);
                add_init(cb_in0, cb_in0);
                tile_regs_acquire();
                add_tiles(cb_in0, cb_in0, 0u, 1u, 0u);
                add_tiles(cb_in0, cb_in0, 2u, 3u, 1u);
                add_tiles(cb_in0, cb_in0, 4u, 5u, 2u);
                add_tiles(cb_in0, cb_in0, 6u, 7u, 3u);
                add_binary_tile_init();
                add_binary_tile(0u, 2u, 0u);
                add_binary_tile(1u, 3u, 1u);
                add_binary_tile(0u, 1u, 0u);
                tile_regs_commit();
                tile_regs_wait();
                if (n_slots == 8u) {
                    cb_reserve_back(cb_out, 1u);
                    pack_tile(0u, cb_out);
                    cb_push_back(cb_out, 1u);
                    tile_regs_release();
                    cb_pop_front(cb_in0, 8u);
                } else {
                    cb_reserve_back(cb_acc, 1u);
                    pack_tile(0u, cb_acc);
                    cb_push_back(cb_acc, 1u);
                    tile_regs_release();

                    cb_wait_front(cb_acc, 1u);
                    add_init(cb_acc, cb_in0);
                    tile_regs_acquire();
                    add_tiles(cb_acc, cb_in0, 0u, 8u, 0u);
                    tile_regs_commit();
                    tile_regs_wait();
                    cb_pop_front(cb_acc, 1u);
                    cb_pop_front(cb_in0, 9u);
                    cb_reserve_back(cb_out, 1u);
                    pack_tile(0u, cb_out);
                    cb_push_back(cb_out, 1u);
                    tile_regs_release();
                }
            }
            for (uint32_t tm_l = cur_mt; tm_l < chunk_mt; ++tm_l) {
                cb_wait_front(cb_in0, n_slots);
                cb_pop_front(cb_in0, n_slots);
            }
        }
    }
}
