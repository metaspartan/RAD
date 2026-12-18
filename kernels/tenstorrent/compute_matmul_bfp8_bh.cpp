#include <cstdint>
#include "compute_kernel_api/matmul.h"
#include "compute_kernel_api/eltwise_unary/sfpu_split_includes.h"
#include "compute_kernel_api/tile_move_copy.h"

namespace NAMESPACE {
void MAIN {
    uint32_t mt = get_compile_time_arg_val(0);
    uint32_t kt = get_compile_time_arg_val(1);
    uint32_t nt = get_compile_time_arg_val(2);
    uint32_t fuse_silu = get_compile_time_arg_val(3);
    uint32_t num_m = get_arg_val<uint32_t>(0);
    uint32_t num_n = get_arg_val<uint32_t>(1);

    constexpr uint32_t cb_in0 = tt::CBIndex::c_0;
    constexpr uint32_t cb_in1 = tt::CBIndex::c_1;
    constexpr uint32_t cb_out = tt::CBIndex::c_16;

    mm_init(cb_in0, cb_in1, cb_out);
    if (fuse_silu) {
        silu_tile_init();
    }

    for (uint32_t m = 0; m < num_m; ++m) {
        for (uint32_t n = 0; n < num_n; ++n) {
            tile_regs_acquire();
            for (uint32_t k = 0; k < kt; ++k) {
                cb_wait_front(cb_in0, 1);
                cb_wait_front(cb_in1, 1);
                matmul_tiles(cb_in0, cb_in1, 0, 0, 0, false);
                cb_pop_front(cb_in0, 1);
                cb_pop_front(cb_in1, 1);
            }
            if (fuse_silu) {
                silu_tile(0);
            }
            tile_regs_commit();
            tile_regs_wait();
            cb_reserve_back(cb_out, 1);
            pack_tile(0, cb_out);
            cb_push_back(cb_out, 1);
            tile_regs_release();
        }
    }
}
}
