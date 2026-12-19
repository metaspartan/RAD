#include <cstdint>
#include "compute_kernel_api/bcast.h"
#include "compute_kernel_api/eltwise_binary.h"
#include "compute_kernel_api/eltwise_unary/rsqrt.h"
#include "compute_kernel_api/reduce.h"
#include "compute_kernel_api/tile_move_copy.h"

namespace NAMESPACE {
void MAIN {
    uint32_t apply_rope = get_compile_time_arg_val(0);
    uint32_t n_tiles = get_arg_val<uint32_t>(0);
    constexpr uint32_t cb_x = tt::CBIndex::c_0;
    constexpr uint32_t cb_w = tt::CBIndex::c_1;
    constexpr uint32_t cb_scaler = tt::CBIndex::c_2;
    constexpr uint32_t cb_eps = tt::CBIndex::c_3;
    constexpr uint32_t cb_cos = tt::CBIndex::c_4;
    constexpr uint32_t cb_sin = tt::CBIndex::c_5;
    constexpr uint32_t cb_x_rot = tt::CBIndex::c_6;
    constexpr uint32_t cb_sq = tt::CBIndex::c_24;
    constexpr uint32_t cb_mean = tt::CBIndex::c_25;
    constexpr uint32_t cb_inv = tt::CBIndex::c_26;
    constexpr uint32_t cb_norm = tt::CBIndex::c_27;
    constexpr uint32_t cb_t0 = tt::CBIndex::c_28;
    constexpr uint32_t cb_t1 = tt::CBIndex::c_29;
    constexpr uint32_t cb_out = tt::CBIndex::c_16;

    binary_op_init_common(cb_x, cb_w, cb_out);
    cb_wait_front(cb_scaler, 1);
    cb_wait_front(cb_eps, 1);

    for (uint32_t t = 0; t < n_tiles; ++t) {
        cb_wait_front(cb_x, 1);
        mul_tiles_init(cb_x, cb_x);
        tile_regs_acquire();
        mul_tiles(cb_x, cb_x, 0, 0, 0);
        tile_regs_commit();
        tile_regs_wait();
        cb_reserve_back(cb_sq, 1);
        pack_tile(0, cb_sq);
        cb_push_back(cb_sq, 1);
        tile_regs_release();

        cb_wait_front(cb_sq, 1);
        reduce_init<PoolType::SUM, ReduceDim::REDUCE_ROW>(cb_sq, cb_scaler, cb_mean);
        tile_regs_acquire();
        reduce_tile<PoolType::SUM, ReduceDim::REDUCE_ROW>(cb_sq, cb_scaler, 0, 0, 0);
        tile_regs_commit();
        tile_regs_wait();
        cb_reserve_back(cb_mean, 1);
        pack_tile(0, cb_mean);
        cb_push_back(cb_mean, 1);
        tile_regs_release();
        cb_pop_front(cb_sq, 1);

        cb_wait_front(cb_mean, 1);
        add_tiles_init(cb_mean, cb_eps);
        tile_regs_acquire();
        add_tiles(cb_mean, cb_eps, 0, 0, 0);
        rsqrt_tile_init();
        rsqrt_tile(0);
        tile_regs_commit();
        tile_regs_wait();
        cb_reserve_back(cb_inv, 1);
        pack_tile(0, cb_inv);
        cb_push_back(cb_inv, 1);
        tile_regs_release();
        cb_pop_front(cb_mean, 1);

        cb_wait_front(cb_inv, 1);
        mul_bcast_cols_init_short(cb_x, cb_inv);
        tile_regs_acquire();
        mul_tiles_bcast_cols(cb_x, cb_inv, 0, 0, 0);
        tile_regs_commit();
        tile_regs_wait();
        cb_reserve_back(cb_norm, 1);
        pack_tile(0, cb_norm);
        cb_push_back(cb_norm, 1);
        tile_regs_release();
        cb_pop_front(cb_inv, 1);
        cb_pop_front(cb_x, 1);

        cb_wait_front(cb_norm, 1);
        cb_wait_front(cb_w, 1);
        mul_tiles_init(cb_norm, cb_w);
        tile_regs_acquire();
        mul_tiles(cb_norm, cb_w, 0, 0, 0);
        tile_regs_commit();
        tile_regs_wait();
        if (!apply_rope) {
            cb_reserve_back(cb_out, 1);
            pack_tile(0, cb_out);
            cb_push_back(cb_out, 1);
            tile_regs_release();
            cb_pop_front(cb_norm, 1);
            cb_pop_front(cb_w, 1);
        } else {
            cb_reserve_back(cb_t0, 1);
            pack_tile(0, cb_t0);
            cb_push_back(cb_t0, 1);
            tile_regs_release();
            cb_pop_front(cb_norm, 1);
            cb_pop_front(cb_w, 1);

            cb_wait_front(cb_t0, 1);
            cb_wait_front(cb_cos, 1);
            mul_tiles_init(cb_t0, cb_cos);
            tile_regs_acquire();
            mul_tiles(cb_t0, cb_cos, 0, 0, 0);
            tile_regs_commit();
            tile_regs_wait();
            cb_reserve_back(cb_t1, 1);
            pack_tile(0, cb_t1);
            cb_push_back(cb_t1, 1);
            tile_regs_release();
            cb_pop_front(cb_t0, 1);
            cb_pop_front(cb_cos, 1);

            cb_wait_front(cb_x_rot, 1);
            cb_wait_front(cb_sin, 1);
            mul_tiles_init(cb_x_rot, cb_sin);
            tile_regs_acquire();
            mul_tiles(cb_x_rot, cb_sin, 0, 0, 0);
            tile_regs_commit();
            tile_regs_wait();
            cb_reserve_back(cb_t0, 1);
            pack_tile(0, cb_t0);
            cb_push_back(cb_t0, 1);
            tile_regs_release();
            cb_pop_front(cb_x_rot, 1);
            cb_pop_front(cb_sin, 1);

            cb_wait_front(cb_t1, 1);
            cb_wait_front(cb_t0, 1);
            add_tiles_init(cb_t1, cb_t0);
            tile_regs_acquire();
            add_tiles(cb_t1, cb_t0, 0, 0, 0);
            tile_regs_commit();
            tile_regs_wait();
            cb_reserve_back(cb_out, 1);
            pack_tile(0, cb_out);
            cb_push_back(cb_out, 1);
            tile_regs_release();
            cb_pop_front(cb_t1, 1);
            cb_pop_front(cb_t0, 1);
        }
    }
}
}
