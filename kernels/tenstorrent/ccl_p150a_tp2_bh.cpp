#include <cstdint>
#include "compute_kernel_api/eltwise_binary.h"
#include "compute_kernel_api/tile_move_copy.h"

namespace NAMESPACE {
void MAIN {
    constexpr uint32_t ccl_op = get_compile_time_arg_val(0);
    uint32_t num_tiles = get_arg_val<uint32_t>(0);

    constexpr uint32_t cb_local = tt::CBIndex::c_0;
    constexpr uint32_t cb_remote = tt::CBIndex::c_1;
    constexpr uint32_t cb_out = tt::CBIndex::c_16;

    binary_op_init_common(cb_local, cb_remote, cb_out);

    if constexpr (ccl_op == 0 || ccl_op == 1 || ccl_op == 4) {
        add_tiles_init(cb_local, cb_remote);
        for (uint32_t t = 0; t < num_tiles; ++t) {
            cb_wait_front(cb_local, 1);
            cb_wait_front(cb_remote, 1);
            tile_regs_acquire();
            add_tiles(cb_local, cb_remote, 0, 0, 0);
            tile_regs_commit();
            tile_regs_wait();
            cb_reserve_back(cb_out, 1);
            pack_tile(0, cb_out);
            cb_push_back(cb_out, 1);
            tile_regs_release();
            cb_pop_front(cb_local, 1);
            cb_pop_front(cb_remote, 1);
        }
    } else {
        for (uint32_t t = 0; t < num_tiles; ++t) {
            cb_wait_front(cb_remote, 1);
            copy_tile_init(cb_remote);
            tile_regs_acquire();
            copy_tile(cb_remote, 0, 0);
            tile_regs_commit();
            tile_regs_wait();
            cb_reserve_back(cb_out, 1);
            pack_tile(0, cb_out);
            cb_push_back(cb_out, 1);
            tile_regs_release();
            cb_pop_front(cb_remote, 1);
        }
    }
}
}
