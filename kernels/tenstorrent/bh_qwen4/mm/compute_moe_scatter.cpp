#include <cstdint>
#include "api/compute/compute_kernel_api.h"
#include "api/compute/tile_move_copy.h"
#include "api/compute/eltwise_binary.h"
#include "api/compute/eltwise_binary_sfpu.h"
#include "api/compute/bcast.h"
#include "api/compute/pack.h"
#include "api/compute/compute_kernel_hw_startup.h"

void kernel_main() {
    constexpr uint32_t do_weight = get_compile_time_arg_val(0);
    uint32_t ci_cnt = get_arg_val<uint32_t>(0);
    uint32_t tm_cnt = get_arg_val<uint32_t>(1);
    uint32_t has_shared = get_arg_val<uint32_t>(2);

    constexpr tt::CBIndex cb_in0 = tt::CBIndex::c_0;
    constexpr tt::CBIndex cb_wt = tt::CBIndex::c_1;
    constexpr tt::CBIndex cb_out = tt::CBIndex::c_16;
    constexpr tt::CBIndex cb_res = tt::CBIndex::c_24;

    if (ci_cnt == 0u || tm_cnt == 0u) {
        return;
    }

    const uint32_t total_tm = ci_cnt * tm_cnt;
    const uint32_t n_slots = (has_shared != 0u) ? 9u : 8u;
    if constexpr (do_weight == 0u) {
        compute_kernel_hw_startup(cb_in0, cb_in0, cb_out);
        if (n_slots == 8u) {
            add_init(cb_in0, cb_in0);
        }
        for (uint32_t tm = 0u; tm < total_tm; ++tm) {
            cb_wait_front(cb_in0, n_slots);
            if (n_slots != 8u) {
                add_init(cb_in0, cb_in0);
            }
            tile_regs_acquire();
            add_tiles(cb_in0, cb_in0, 0u, 1u, 0u);
            add_tiles(cb_in0, cb_in0, 2u, 3u, 1u);
            add_tiles(cb_in0, cb_in0, 4u, 5u, 2u);
            add_tiles(cb_in0, cb_in0, 6u, 7u, 3u);
            add_binary_tile_init();
            add_binary_tile(0u, 1u, 0u);
            add_binary_tile(2u, 3u, 2u);
            add_binary_tile(0u, 2u, 0u);
            tile_regs_commit();
            tile_regs_wait();
            if (n_slots == 8u) {
                cb_reserve_back(cb_out, 1u);
                pack_tile(0u, cb_out);
                cb_push_back(cb_out, 1u);
                tile_regs_release();
                cb_pop_front(cb_in0, 8u);
            } else {
                pack_reconfig_data_format(cb_res);
                cb_reserve_back(cb_res, 1u);
                pack_tile(0u, cb_res);
                cb_push_back(cb_res, 1u);
                tile_regs_release();

                cb_wait_front(cb_res, 1u);
                reconfig_data_format<SrcOrder::Regular>(cb_res, cb_in0);
                add_init(cb_res, cb_in0);
                tile_regs_acquire();
                add_tiles(cb_res, cb_in0, 0u, 8u, 0u);
                tile_regs_commit();
                tile_regs_wait();
                cb_pop_front(cb_res, 1u);
                cb_pop_front(cb_in0, 9u);
                pack_reconfig_data_format(cb_out);
                cb_reserve_back(cb_out, 1u);
                pack_tile(0u, cb_out);
                cb_push_back(cb_out, 1u);
                tile_regs_release();
                reconfig_data_format<SrcOrder::Regular>(cb_in0, cb_in0);
            }
        }
        return;
    }

    compute_kernel_hw_startup(cb_in0, cb_wt, cb_out);
    for (uint32_t tm = 0u; tm < total_tm; ++tm) {
        cb_wait_front(cb_in0, n_slots);
        cb_wait_front(cb_wt, n_slots);
        mul_bcast_cols_init(cb_in0, cb_wt);
        tile_regs_acquire();
        for (uint32_t s = 0u; s < 4u; ++s) {
            mul_tiles_bcast_cols(cb_in0, cb_wt, s, s, s);
        }
        add_binary_tile_init();
        add_binary_tile(0u, 1u, 0u);
        add_binary_tile(2u, 3u, 2u);
        add_binary_tile(0u, 2u, 0u);
        tile_regs_commit();
        tile_regs_wait();
        cb_reserve_back(cb_res, 1u);
        pack_tile(0u, cb_res);
        cb_push_back(cb_res, 1u);
        tile_regs_release();

        mul_bcast_cols_init(cb_in0, cb_wt);
        tile_regs_acquire();
        for (uint32_t s = 0u; s < 4u; ++s) {
            mul_tiles_bcast_cols(cb_in0, cb_wt, 4u + s, 4u + s, s);
        }
        add_binary_tile_init();
        add_binary_tile(0u, 1u, 0u);
        add_binary_tile(2u, 3u, 2u);
        add_binary_tile(0u, 2u, 0u);
        tile_regs_commit();
        tile_regs_wait();
        cb_reserve_back(cb_res, 1u);
        pack_tile(0u, cb_res);
        cb_push_back(cb_res, 1u);
        tile_regs_release();

        cb_wait_front(cb_res, 2u);
        add_init(cb_res, cb_res);
        tile_regs_acquire();
        add_tiles(cb_res, cb_res, 0u, 1u, 0u);
        tile_regs_commit();
        tile_regs_wait();
        cb_pop_front(cb_res, 2u);
        if (n_slots == 8u) {
            cb_reserve_back(cb_out, 1u);
            pack_tile(0u, cb_out);
            cb_push_back(cb_out, 1u);
            tile_regs_release();
            cb_pop_front(cb_in0, 8u);
            cb_pop_front(cb_wt, 8u);
        } else {
            cb_reserve_back(cb_res, 1u);
            pack_tile(0u, cb_res);
            cb_push_back(cb_res, 1u);
            tile_regs_release();

            cb_wait_front(cb_res, 1u);
            add_init(cb_res, cb_in0);
            tile_regs_acquire();
            add_tiles(cb_res, cb_in0, 0u, 8u, 0u);
            tile_regs_commit();
            tile_regs_wait();
            cb_pop_front(cb_res, 1u);
            cb_pop_front(cb_in0, 9u);
            cb_pop_front(cb_wt, 9u);
            cb_reserve_back(cb_out, 1u);
            pack_tile(0u, cb_out);
            cb_push_back(cb_out, 1u);
            tile_regs_release();
        }
    }
}
