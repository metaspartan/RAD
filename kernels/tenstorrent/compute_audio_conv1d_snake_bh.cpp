#include <cstdint>
#include "compute_kernel_api/eltwise_binary.h"
#include "compute_kernel_api/eltwise_unary/sfpu_split_includes.h"
#include "compute_kernel_api/eltwise_unary/trigonometry.h"
#include "compute_kernel_api/matmul.h"
#include "compute_kernel_api/tile_move_copy.h"

namespace NAMESPACE {
void MAIN {
    constexpr uint32_t op_mode = get_compile_time_arg_val(0);
    constexpr uint32_t use_snake_beta = get_compile_time_arg_val(1);
    constexpr uint32_t fuse_activation = get_compile_time_arg_val(2);

    uint32_t n_tiles = get_arg_val<uint32_t>(0);
    uint32_t kt = get_arg_val<uint32_t>(1);

    constexpr uint32_t cb_x = tt::CBIndex::c_0;
    constexpr uint32_t cb_w = tt::CBIndex::c_1;
    constexpr uint32_t cb_bias = tt::CBIndex::c_2;
    constexpr uint32_t cb_alpha = tt::CBIndex::c_3;
    constexpr uint32_t cb_inv_beta = tt::CBIndex::c_4;
    constexpr uint32_t cb_t0 = tt::CBIndex::c_24;
    constexpr uint32_t cb_t1 = tt::CBIndex::c_25;
    constexpr uint32_t cb_t2 = tt::CBIndex::c_26;
    constexpr uint32_t cb_out = tt::CBIndex::c_16;

    if constexpr (op_mode == 0) {
        binary_op_init_common(cb_x, cb_alpha, cb_out);
        for (uint32_t t = 0; t < n_tiles; ++t) {
            cb_wait_front(cb_x, 1);
            cb_wait_front(cb_alpha, 1);
            cb_wait_front(cb_inv_beta, 1);

            mul_tiles_init(cb_x, cb_alpha);
            tile_regs_acquire();
            mul_tiles(cb_x, cb_alpha, 0, 0, 0);
            sin_tile_init();
            sin_tile(0);
            tile_regs_commit();
            tile_regs_wait();
            cb_reserve_back(cb_t0, 1);
            pack_tile(0, cb_t0);
            cb_push_back(cb_t0, 1);
            tile_regs_release();

            cb_wait_front(cb_t0, 1);
            mul_tiles_init(cb_t0, cb_t0);
            tile_regs_acquire();
            mul_tiles(cb_t0, cb_t0, 0, 0, 0);
            tile_regs_commit();
            tile_regs_wait();
            cb_reserve_back(cb_t1, 1);
            pack_tile(0, cb_t1);
            cb_push_back(cb_t1, 1);
            tile_regs_release();
            cb_pop_front(cb_t0, 1);

            cb_wait_front(cb_t1, 1);
            mul_tiles_init(cb_t1, cb_inv_beta);
            tile_regs_acquire();
            mul_tiles(cb_t1, cb_inv_beta, 0, 0, 0);
            tile_regs_commit();
            tile_regs_wait();
            cb_reserve_back(cb_t2, 1);
            pack_tile(0, cb_t2);
            cb_push_back(cb_t2, 1);
            tile_regs_release();
            cb_pop_front(cb_t1, 1);

            cb_wait_front(cb_t2, 1);
            add_tiles_init(cb_x, cb_t2);
            tile_regs_acquire();
            add_tiles(cb_x, cb_t2, 0, 0, 0);
            tile_regs_commit();
            tile_regs_wait();
            cb_reserve_back(cb_out, 1);
            pack_tile(0, cb_out);
            cb_push_back(cb_out, 1);
            tile_regs_release();

            cb_pop_front(cb_t2, 1);
            cb_pop_front(cb_x, 1);
            cb_pop_front(cb_alpha, 1);
            cb_pop_front(cb_inv_beta, 1);
        }
    } else {
        (void)use_snake_beta;
        mm_init(cb_x, cb_w, cb_out);
        for (uint32_t t = 0; t < n_tiles; ++t) {
            mm_init_short(cb_x, cb_w, false);
            tile_regs_acquire();
            for (uint32_t k = 0; k < kt; ++k) {
                cb_wait_front(cb_x, 1);
                cb_wait_front(cb_w, 1);
                matmul_tiles(cb_x, cb_w, 0, 0, 0, false);
                cb_pop_front(cb_x, 1);
                cb_pop_front(cb_w, 1);
            }
            tile_regs_commit();
            tile_regs_wait();
            cb_reserve_back(cb_t0, 1);
            pack_tile(0, cb_t0);
            cb_push_back(cb_t0, 1);
            tile_regs_release();

            cb_wait_front(cb_t0, 1);
            cb_wait_front(cb_bias, 1);
            add_tiles_init(cb_t0, cb_bias);
            tile_regs_acquire();
            add_tiles(cb_t0, cb_bias, 0, 0, 0);
            tile_regs_commit();
            tile_regs_wait();
            cb_pop_front(cb_t0, 1);
            cb_pop_front(cb_bias, 1);

            if constexpr (fuse_activation != 0) {
                cb_reserve_back(cb_t0, 1);
                pack_tile(0, cb_t0);
                cb_push_back(cb_t0, 1);
                tile_regs_release();

                cb_wait_front(cb_t0, 1);
                cb_wait_front(cb_alpha, 1);
                cb_wait_front(cb_inv_beta, 1);

                mul_tiles_init(cb_t0, cb_alpha);
                tile_regs_acquire();
                mul_tiles(cb_t0, cb_alpha, 0, 0, 0);
                sin_tile_init();
                sin_tile(0);
                tile_regs_commit();
                tile_regs_wait();
                cb_reserve_back(cb_t1, 1);
                pack_tile(0, cb_t1);
                cb_push_back(cb_t1, 1);
                tile_regs_release();

                cb_wait_front(cb_t1, 1);
                mul_tiles_init(cb_t1, cb_t1);
                tile_regs_acquire();
                mul_tiles(cb_t1, cb_t1, 0, 0, 0);
                tile_regs_commit();
                tile_regs_wait();
                cb_reserve_back(cb_t2, 1);
                pack_tile(0, cb_t2);
                cb_push_back(cb_t2, 1);
                tile_regs_release();
                cb_pop_front(cb_t1, 1);

                cb_wait_front(cb_t2, 1);
                mul_tiles_init(cb_t2, cb_inv_beta);
                tile_regs_acquire();
                mul_tiles(cb_t2, cb_inv_beta, 0, 0, 0);
                tile_regs_commit();
                tile_regs_wait();
                cb_reserve_back(cb_t1, 1);
                pack_tile(0, cb_t1);
                cb_push_back(cb_t1, 1);
                tile_regs_release();
                cb_pop_front(cb_t2, 1);

                cb_wait_front(cb_t1, 1);
                add_tiles_init(cb_t0, cb_t1);
                tile_regs_acquire();
                add_tiles(cb_t0, cb_t1, 0, 0, 0);
                tile_regs_commit();
                tile_regs_wait();
                cb_reserve_back(cb_out, 1);
                pack_tile(0, cb_out);
                cb_push_back(cb_out, 1);
                tile_regs_release();
                cb_pop_front(cb_t0, 1);
                cb_pop_front(cb_t1, 1);
                cb_pop_front(cb_alpha, 1);
                cb_pop_front(cb_inv_beta, 1);
            } else {
                cb_reserve_back(cb_out, 1);
                pack_tile(0, cb_out);
                cb_push_back(cb_out, 1);
                tile_regs_release();
            }
        }
    }
}
}
