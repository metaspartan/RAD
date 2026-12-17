#include <cstdint>
#include "compute_kernel_api/tile_move_copy.h"
#include "compute_kernel_api/matmul.h"

namespace NAMESPACE {
void MAIN {
    uint32_t n_tiles = get_arg_val<uint32_t>(0);
    constexpr uint32_t cb_packed = tt::CBIndex::c_0;
    constexpr uint32_t cb_hadamard = tt::CBIndex::c_1;
    constexpr uint32_t cb_bf16 = tt::CBIndex::c_16;

    mm_init(cb_packed, cb_hadamard, cb_bf16);
    cb_wait_front(cb_hadamard, 1);

    for (uint32_t t = 0; t < n_tiles; ++t) {
        cb_wait_front(cb_packed, 1);
        tile_regs_acquire();
        matmul_tiles(cb_packed, cb_hadamard, 0, 0, 0, false);
        tile_regs_commit();
        tile_regs_wait();
        cb_reserve_back(cb_bf16, 1);
        pack_tile(0, cb_bf16);
        cb_push_back(cb_bf16, 1);
        tile_regs_release();
        cb_pop_front(cb_packed, 1);
    }
}
}
