#include <cstdint>
#include "compute_kernel_api/bcast.h"
#include "compute_kernel_api/eltwise_binary.h"
#include "compute_kernel_api/eltwise_unary/rsqrt.h"
#include "compute_kernel_api/eltwise_unary/sfpu_split_includes.h"
#include "compute_kernel_api/matmul.h"
#include "compute_kernel_api/reduce.h"
#include "compute_kernel_api/tile_move_copy.h"

namespace NAMESPACE {
void MAIN {
    constexpr uint32_t stage = get_compile_time_arg_val(0);
    constexpr uint32_t fuse_silu = get_compile_time_arg_val(1);
    constexpr uint32_t has_bias = get_compile_time_arg_val(2);

    uint32_t n_out_tiles = get_arg_val<uint32_t>(0);
    uint32_t kt_im2col = get_arg_val<uint32_t>(1);

    constexpr uint32_t cb_in0 = tt::CBIndex::c_0;
    constexpr uint32_t cb_in1 = tt::CBIndex::c_1;
    constexpr uint32_t cb_bias = tt::CBIndex::c_2;
    constexpr uint32_t cb_scaler = tt::CBIndex::c_3;
    constexpr uint32_t cb_eps = tt::CBIndex::c_4;
    constexpr uint32_t cb_gamma = tt::CBIndex::c_5;
    constexpr uint32_t cb_beta = tt::CBIndex::c_6;
    constexpr uint32_t cb_mean = tt::CBIndex::c_24;
    constexpr uint32_t cb_centered = tt::CBIndex::c_25;
    constexpr uint32_t cb_var = tt::CBIndex::c_26;
    constexpr uint32_t cb_inv = tt::CBIndex::c_27;
    constexpr uint32_t cb_tmp = tt::CBIndex::c_28;
    constexpr uint32_t cb_out = tt::CBIndex::c_16;

    if constexpr (stage == 0) {
        binary_op_init_common(cb_in0, cb_gamma, cb_out);
        cb_wait_front(cb_scaler, 1);
        cb_wait_front(cb_eps, 1);
        for (uint32_t t = 0; t < n_out_tiles; ++t) {
            cb_wait_front(cb_in0, 1);
            cb_wait_front(cb_gamma, 1);
            cb_wait_front(cb_beta, 1);

            reduce_init<PoolType::SUM, ReduceDim::REDUCE_ROW>(cb_in0, cb_scaler, cb_mean);
            tile_regs_acquire();
            reduce_tile<PoolType::SUM, ReduceDim::REDUCE_ROW>(cb_in0, cb_scaler, 0, 0, 0);
            tile_regs_commit();
            tile_regs_wait();
            cb_reserve_back(cb_mean, 1);
            pack_tile(0, cb_mean);
            cb_push_back(cb_mean, 1);
            tile_regs_release();

            cb_wait_front(cb_mean, 1);
            sub_bcast_cols_init_short(cb_in0, cb_mean);
            tile_regs_acquire();
            sub_tiles_bcast_cols(cb_in0, cb_mean, 0, 0, 0);
            tile_regs_commit();
            tile_regs_wait();
            cb_reserve_back(cb_centered, 1);
            pack_tile(0, cb_centered);
            cb_push_back(cb_centered, 1);
            tile_regs_release();
            cb_pop_front(cb_mean, 1);
            cb_pop_front(cb_in0, 1);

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
            cb_reserve_back(cb_tmp, 1);
            pack_tile(0, cb_tmp);
            cb_push_back(cb_tmp, 1);
            tile_regs_release();
            cb_pop_front(cb_centered, 1);
            cb_pop_front(cb_inv, 1);

            cb_wait_front(cb_tmp, 1);
            mul_tiles_init(cb_tmp, cb_gamma);
            tile_regs_acquire();
            mul_tiles(cb_tmp, cb_gamma, 0, 0, 0);
            tile_regs_commit();
            tile_regs_wait();
            cb_reserve_back(cb_mean, 1);
            pack_tile(0, cb_mean);
            cb_push_back(cb_mean, 1);
            tile_regs_release();
            cb_pop_front(cb_tmp, 1);
            cb_pop_front(cb_gamma, 1);

            cb_wait_front(cb_mean, 1);
            add_tiles_init(cb_mean, cb_beta);
            tile_regs_acquire();
            add_tiles(cb_mean, cb_beta, 0, 0, 0);
            if constexpr (fuse_silu != 0) {
                silu_tile_init();
                silu_tile(0);
            }
            tile_regs_commit();
            tile_regs_wait();
            cb_reserve_back(cb_out, 1);
            pack_tile(0, cb_out);
            cb_push_back(cb_out, 1);
            tile_regs_release();
            cb_pop_front(cb_mean, 1);
            cb_pop_front(cb_beta, 1);
        }
    } else if constexpr (stage == 1) {
        mm_init(cb_in0, cb_in1, cb_out);
        for (uint32_t t = 0; t < n_out_tiles; ++t) {
            mm_init_short(cb_in0, cb_in1, false);
            tile_regs_acquire();
            for (uint32_t k = 0; k < kt_im2col; ++k) {
                cb_wait_front(cb_in0, 1);
                cb_wait_front(cb_in1, 1);
                matmul_tiles(cb_in0, cb_in1, 0, 0, 0, false);
                cb_pop_front(cb_in0, 1);
                cb_pop_front(cb_in1, 1);
            }
            tile_regs_commit();
            tile_regs_wait();
            if constexpr (has_bias != 0) {
                cb_reserve_back(cb_tmp, 1);
                pack_tile(0, cb_tmp);
                cb_push_back(cb_tmp, 1);
                tile_regs_release();

                cb_wait_front(cb_tmp, 1);
                cb_wait_front(cb_bias, 1);
                add_tiles_init(cb_tmp, cb_bias);
                tile_regs_acquire();
                add_tiles(cb_tmp, cb_bias, 0, 0, 0);
                if constexpr (fuse_silu != 0) {
                    silu_tile_init();
                    silu_tile(0);
                }
                tile_regs_commit();
                tile_regs_wait();
                cb_reserve_back(cb_out, 1);
                pack_tile(0, cb_out);
                cb_push_back(cb_out, 1);
                tile_regs_release();
                cb_pop_front(cb_tmp, 1);
                cb_pop_front(cb_bias, 1);
            } else {
                cb_reserve_back(cb_out, 1);
                pack_tile(0, cb_out);
                cb_push_back(cb_out, 1);
                tile_regs_release();
            }
        }
    } else {
        binary_op_init_common(cb_in0, cb_in1, cb_out);
        for (uint32_t t = 0; t < n_out_tiles; ++t) {
            cb_wait_front(cb_in0, 1);
            cb_wait_front(cb_in1, 1);
            mul_tiles_init(cb_in0, cb_in1);
            tile_regs_acquire();
            mul_tiles(cb_in0, cb_in1, 0, 0, 0);
            tile_regs_commit();
            tile_regs_wait();
            cb_reserve_back(cb_out, 1);
            pack_tile(0, cb_out);
            cb_push_back(cb_out, 1);
            tile_regs_release();
            cb_pop_front(cb_in0, 1);
            cb_pop_front(cb_in1, 1);
        }
    }
}
}
