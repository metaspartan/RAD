#include <cstdint>
#include "api/compute/compute_kernel_api.h"
#include "api/compute/tile_move_copy.h"
#include "api/compute/eltwise_binary.h"
#include "api/compute/eltwise_unary/activations.h"
#include "api/compute/compute_kernel_hw_startup.h"

void kernel_main() {
    uint32_t num_tiles = get_arg_val<uint32_t>(0);

    constexpr tt::CBIndex cb_g = tt::CBIndex::c_0;
    constexpr tt::CBIndex cb_u = tt::CBIndex::c_1;
    constexpr tt::CBIndex cb_out = tt::CBIndex::c_16;
    constexpr tt::CBIndex cb_tmp = tt::CBIndex::c_24;

    compute_kernel_hw_startup<SrcOrder::Reverse>(cb_g, cb_u, cb_out);
    for (uint32_t i = 0; i < num_tiles; ++i) {
        cb_wait_front(cb_g, 1);
        copy_init(cb_g);
        tile_regs_acquire();
        copy_tile(cb_g, 0, 0);
        silu_tile_init();
        silu_tile(0);
        tile_regs_commit();
        tile_regs_wait();
        cb_pop_front(cb_g, 1);
        cb_reserve_back(cb_tmp, 1);
        pack_tile(0, cb_tmp);
        cb_push_back(cb_tmp, 1);
        tile_regs_release();

        cb_wait_front(cb_tmp, 1);
        cb_wait_front(cb_u, 1);
        mul_init(cb_tmp, cb_u);
        tile_regs_acquire();
        mul_tiles(cb_tmp, cb_u, 0, 0, 0);
        tile_regs_commit();
        tile_regs_wait();
        cb_pop_front(cb_tmp, 1);
        cb_pop_front(cb_u, 1);
        cb_reserve_back(cb_out, 1);
        pack_tile(0, cb_out);
        cb_push_back(cb_out, 1);
        tile_regs_release();
    }
}
