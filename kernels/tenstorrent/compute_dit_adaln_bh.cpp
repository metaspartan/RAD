#include <cstdint>
#include "compute_kernel_api/bcast.h"
#include "compute_kernel_api/eltwise_binary.h"
#include "compute_kernel_api/eltwise_unary/rsqrt.h"
#include "compute_kernel_api/reduce.h"
#include "compute_kernel_api/tile_move_copy.h"

namespace NAMESPACE {
void MAIN {
    constexpr uint32_t norm_kind = get_compile_time_arg_val(0);
    constexpr uint32_t apply_gate_res = get_compile_time_arg_val(1);
    constexpr uint32_t apply_mrope = get_compile_time_arg_val(2);

    uint32_t n_tiles = get_arg_val<uint32_t>(0);

    constexpr uint32_t cb_x = tt::CBIndex::c_0;
    constexpr uint32_t cb_shift = tt::CBIndex::c_1;
    constexpr uint32_t cb_scale = tt::CBIndex::c_2;
    constexpr uint32_t cb_gate = tt::CBIndex::c_3;
    constexpr uint32_t cb_residual = tt::CBIndex::c_4;
    constexpr uint32_t cb_scaler = tt::CBIndex::c_5;
    constexpr uint32_t cb_eps = tt::CBIndex::c_6;
    constexpr uint32_t cb_ones = tt::CBIndex::c_7;
    constexpr uint32_t cb_cos = tt::CBIndex::c_8;
    constexpr uint32_t cb_sin = tt::CBIndex::c_9;
    constexpr uint32_t cb_x_rot = tt::CBIndex::c_10;
    constexpr uint32_t cb_mean = tt::CBIndex::c_24;
    constexpr uint32_t cb_centered = tt::CBIndex::c_25;
    constexpr uint32_t cb_var = tt::CBIndex::c_26;
    constexpr uint32_t cb_inv = tt::CBIndex::c_27;
    constexpr uint32_t cb_norm = tt::CBIndex::c_28;
    constexpr uint32_t cb_tmp = tt::CBIndex::c_29;
    constexpr uint32_t cb_mod = tt::CBIndex::c_30;
    constexpr uint32_t cb_out = tt::CBIndex::c_16;

    binary_op_init_common(cb_x, cb_scale, cb_out);
    cb_wait_front(cb_scaler, 1);
    cb_wait_front(cb_eps, 1);
    cb_wait_front(cb_ones, 1);

    for (uint32_t t = 0; t < n_tiles; ++t) {
        cb_wait_front(cb_x, 1);
        cb_wait_front(cb_shift, 1);
        cb_wait_front(cb_scale, 1);

        if constexpr (norm_kind == 0) {
            reduce_init<PoolType::SUM, ReduceDim::REDUCE_ROW>(cb_x, cb_scaler, cb_mean);
            tile_regs_acquire();
            reduce_tile<PoolType::SUM, ReduceDim::REDUCE_ROW>(cb_x, cb_scaler, 0, 0, 0);
            tile_regs_commit();
            tile_regs_wait();
            cb_reserve_back(cb_mean, 1);
            pack_tile(0, cb_mean);
            cb_push_back(cb_mean, 1);
            tile_regs_release();

            cb_wait_front(cb_mean, 1);
            sub_bcast_cols_init_short(cb_x, cb_mean);
            tile_regs_acquire();
            sub_tiles_bcast_cols(cb_x, cb_mean, 0, 0, 0);
            tile_regs_commit();
            tile_regs_wait();
            cb_reserve_back(cb_centered, 1);
            pack_tile(0, cb_centered);
            cb_push_back(cb_centered, 1);
            tile_regs_release();
            cb_pop_front(cb_mean, 1);
            cb_pop_front(cb_x, 1);
        } else {
            copy_tile_init(cb_x);
            tile_regs_acquire();
            copy_tile(cb_x, 0, 0);
            tile_regs_commit();
            tile_regs_wait();
            cb_reserve_back(cb_centered, 1);
            pack_tile(0, cb_centered);
            cb_push_back(cb_centered, 1);
            tile_regs_release();
            cb_pop_front(cb_x, 1);
        }

        cb_wait_front(cb_centered, 1);
        mul_tiles_init(cb_centered, cb_centered);
        tile_regs_acquire();
        mul_tiles(cb_centered, cb_centered, 0, 0, 0);
        tile_regs_commit();
        tile_regs_wait();
        cb_reserve_back(cb_tmp, 1);
        pack_tile(0, cb_tmp);
        cb_push_back(cb_tmp, 1);
        tile_regs_release();

        cb_wait_front(cb_tmp, 1);
        reduce_init<PoolType::SUM, ReduceDim::REDUCE_ROW>(cb_tmp, cb_scaler, cb_var);
        tile_regs_acquire();
        reduce_tile<PoolType::SUM, ReduceDim::REDUCE_ROW>(cb_tmp, cb_scaler, 0, 0, 0);
        tile_regs_commit();
        tile_regs_wait();
        cb_reserve_back(cb_var, 1);
        pack_tile(0, cb_var);
        cb_push_back(cb_var, 1);
        tile_regs_release();
        cb_pop_front(cb_tmp, 1);

        cb_wait_front(cb_var, 1);
        add_tiles_init(cb_var, cb_eps);
        tile_regs_acquire();
        add_tiles(cb_var, cb_eps, 0, 0, 0);
        rsqrt_tile_init();
        rsqrt_tile(0);
        tile_regs_commit();
        tile_regs_wait();
        cb_reserve_back(cb_inv, 1);
        pack_tile(0, cb_inv);
        cb_push_back(cb_inv, 1);
        tile_regs_release();
        cb_pop_front(cb_var, 1);

        cb_wait_front(cb_inv, 1);
        mul_bcast_cols_init_short(cb_centered, cb_inv);
        tile_regs_acquire();
        mul_tiles_bcast_cols(cb_centered, cb_inv, 0, 0, 0);
        tile_regs_commit();
        tile_regs_wait();
        cb_reserve_back(cb_norm, 1);
        pack_tile(0, cb_norm);
        cb_push_back(cb_norm, 1);
        tile_regs_release();
        cb_pop_front(cb_centered, 1);
        cb_pop_front(cb_inv, 1);

        add_tiles_init(cb_ones, cb_scale);
        tile_regs_acquire();
        add_tiles(cb_ones, cb_scale, 0, 0, 0);
        tile_regs_commit();
        tile_regs_wait();
        cb_reserve_back(cb_tmp, 1);
        pack_tile(0, cb_tmp);
        cb_push_back(cb_tmp, 1);
        tile_regs_release();
        cb_pop_front(cb_scale, 1);

        cb_wait_front(cb_norm, 1);
        cb_wait_front(cb_tmp, 1);
        mul_tiles_init(cb_norm, cb_tmp);
        tile_regs_acquire();
        mul_tiles(cb_norm, cb_tmp, 0, 0, 0);
        tile_regs_commit();
        tile_regs_wait();
        cb_reserve_back(cb_mod, 1);
        pack_tile(0, cb_mod);
        cb_push_back(cb_mod, 1);
        tile_regs_release();
        cb_pop_front(cb_norm, 1);
        cb_pop_front(cb_tmp, 1);

        cb_wait_front(cb_mod, 1);
        add_tiles_init(cb_mod, cb_shift);
        tile_regs_acquire();
        add_tiles(cb_mod, cb_shift, 0, 0, 0);
        tile_regs_commit();
        tile_regs_wait();
        cb_reserve_back(cb_tmp, 1);
        pack_tile(0, cb_tmp);
        cb_push_back(cb_tmp, 1);
        tile_regs_release();
        cb_pop_front(cb_mod, 1);
        cb_pop_front(cb_shift, 1);

        if constexpr (apply_gate_res != 0) {
            cb_wait_front(cb_tmp, 1);
            cb_wait_front(cb_gate, 1);
            cb_wait_front(cb_residual, 1);
            mul_tiles_init(cb_tmp, cb_gate);
            tile_regs_acquire();
            mul_tiles(cb_tmp, cb_gate, 0, 0, 0);
            tile_regs_commit();
            tile_regs_wait();
            cb_reserve_back(cb_mod, 1);
            pack_tile(0, cb_mod);
            cb_push_back(cb_mod, 1);
            tile_regs_release();
            cb_pop_front(cb_tmp, 1);
            cb_pop_front(cb_gate, 1);

            cb_wait_front(cb_mod, 1);
            add_tiles_init(cb_residual, cb_mod);
            tile_regs_acquire();
            add_tiles(cb_residual, cb_mod, 0, 0, 0);
            tile_regs_commit();
            tile_regs_wait();
            cb_reserve_back(cb_tmp, 1);
            pack_tile(0, cb_tmp);
            cb_push_back(cb_tmp, 1);
            tile_regs_release();
            cb_pop_front(cb_mod, 1);
            cb_pop_front(cb_residual, 1);
        }

        if constexpr (apply_mrope != 0) {
            cb_wait_front(cb_tmp, 1);
            cb_wait_front(cb_cos, 1);
            cb_wait_front(cb_sin, 1);
            cb_wait_front(cb_x_rot, 1);

            mul_tiles_init(cb_tmp, cb_cos);
            tile_regs_acquire();
            mul_tiles(cb_tmp, cb_cos, 0, 0, 0);
            tile_regs_commit();
            tile_regs_wait();
            cb_reserve_back(cb_mod, 1);
            pack_tile(0, cb_mod);
            cb_push_back(cb_mod, 1);
            tile_regs_release();
            cb_pop_front(cb_tmp, 1);
            cb_pop_front(cb_cos, 1);

            mul_tiles_init(cb_x_rot, cb_sin);
            tile_regs_acquire();
            mul_tiles(cb_x_rot, cb_sin, 0, 0, 0);
            tile_regs_commit();
            tile_regs_wait();
            cb_reserve_back(cb_tmp, 1);
            pack_tile(0, cb_tmp);
            cb_push_back(cb_tmp, 1);
            tile_regs_release();
            cb_pop_front(cb_x_rot, 1);
            cb_pop_front(cb_sin, 1);

            cb_wait_front(cb_mod, 1);
            cb_wait_front(cb_tmp, 1);
            add_tiles_init(cb_mod, cb_tmp);
            tile_regs_acquire();
            add_tiles(cb_mod, cb_tmp, 0, 0, 0);
            tile_regs_commit();
            tile_regs_wait();
            cb_reserve_back(cb_out, 1);
            pack_tile(0, cb_out);
            cb_push_back(cb_out, 1);
            tile_regs_release();
            cb_pop_front(cb_mod, 1);
            cb_pop_front(cb_tmp, 1);
        } else {
            cb_wait_front(cb_tmp, 1);
            copy_tile_init(cb_tmp);
            tile_regs_acquire();
            copy_tile(cb_tmp, 0, 0);
            tile_regs_commit();
            tile_regs_wait();
            cb_reserve_back(cb_out, 1);
            pack_tile(0, cb_out);
            cb_push_back(cb_out, 1);
            tile_regs_release();
            cb_pop_front(cb_tmp, 1);
        }
    }
}
}
