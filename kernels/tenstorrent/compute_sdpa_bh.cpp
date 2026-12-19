#include <cstdint>
#include "compute_kernel_api/bcast.h"
#include "compute_kernel_api/eltwise_binary.h"
#include "compute_kernel_api/eltwise_unary/exp.h"
#include "compute_kernel_api/eltwise_unary/recip.h"
#include "compute_kernel_api/matmul.h"
#include "compute_kernel_api/reduce.h"
#include "compute_kernel_api/tile_move_copy.h"

namespace NAMESPACE {
void MAIN {
    uint32_t q_tiles = get_compile_time_arg_val(0);
    uint32_t k_tiles = get_compile_time_arg_val(1);
    uint32_t d_tiles = get_compile_time_arg_val(2);
    uint32_t causal = get_compile_time_arg_val(3);

    constexpr uint32_t cb_q = tt::CBIndex::c_0;
    constexpr uint32_t cb_k = tt::CBIndex::c_1;
    constexpr uint32_t cb_v = tt::CBIndex::c_2;
    constexpr uint32_t cb_scale = tt::CBIndex::c_3;
    constexpr uint32_t cb_ones = tt::CBIndex::c_4;
    constexpr uint32_t cb_mask = tt::CBIndex::c_5;
    constexpr uint32_t cb_qk = tt::CBIndex::c_24;
    constexpr uint32_t cb_max = tt::CBIndex::c_25;
    constexpr uint32_t cb_p = tt::CBIndex::c_26;
    constexpr uint32_t cb_sum = tt::CBIndex::c_27;
    constexpr uint32_t cb_norm = tt::CBIndex::c_28;
    constexpr uint32_t cb_out = tt::CBIndex::c_16;

    mm_init(cb_q, cb_k, cb_qk);
    cb_wait_front(cb_scale, 1);
    cb_wait_front(cb_ones, 1);
    if (causal) {
        cb_wait_front(cb_mask, 1);
    }

    for (uint32_t qt = 0; qt < q_tiles; ++qt) {
        cb_wait_front(cb_q, d_tiles);
        uint32_t active_k = causal ? ((qt + 1 < k_tiles) ? (qt + 1) : k_tiles) : k_tiles;

        for (uint32_t kt = 0; kt < active_k; ++kt) {
            cb_wait_front(cb_k, d_tiles);
            mm_init_short(cb_q, cb_k, true);
            tile_regs_acquire();
            for (uint32_t dt = 0; dt < d_tiles; ++dt) {
                matmul_tiles(cb_q, cb_k, dt, dt, 0, true);
            }
            tile_regs_commit();
            tile_regs_wait();
            cb_reserve_back(cb_qk, 1);
            pack_tile(0, cb_qk);
            cb_push_back(cb_qk, 1);
            tile_regs_release();
            cb_pop_front(cb_k, d_tiles);

            cb_wait_front(cb_qk, 1);
            mul_tiles_init(cb_qk, cb_scale);
            tile_regs_acquire();
            mul_tiles(cb_qk, cb_scale, 0, 0, 0);
            tile_regs_commit();
            tile_regs_wait();
            cb_reserve_back(cb_p, 1);
            pack_tile(0, cb_p);
            cb_push_back(cb_p, 1);
            tile_regs_release();
            cb_pop_front(cb_qk, 1);

            if (causal && kt == qt) {
                cb_wait_front(cb_p, 1);
                add_tiles_init(cb_p, cb_mask);
                tile_regs_acquire();
                add_tiles(cb_p, cb_mask, 0, 0, 0);
                tile_regs_commit();
                tile_regs_wait();
                cb_reserve_back(cb_qk, 1);
                pack_tile(0, cb_qk);
                cb_push_back(cb_qk, 1);
                tile_regs_release();
                cb_pop_front(cb_p, 1);
            } else {
                cb_wait_front(cb_p, 1);
                copy_tile_init(cb_p);
                tile_regs_acquire();
                copy_tile(cb_p, 0, 0);
                tile_regs_commit();
                tile_regs_wait();
                cb_reserve_back(cb_qk, 1);
                pack_tile(0, cb_qk);
                cb_push_back(cb_qk, 1);
                tile_regs_release();
                cb_pop_front(cb_p, 1);
            }
        }

        cb_wait_front(cb_qk, active_k);
        reduce_init<PoolType::MAX, ReduceDim::REDUCE_ROW>(cb_qk, cb_ones, cb_max);
        tile_regs_acquire();
        for (uint32_t kt = 0; kt < active_k; ++kt) {
            reduce_tile<PoolType::MAX, ReduceDim::REDUCE_ROW>(cb_qk, cb_ones, kt, 0, 0);
        }
        tile_regs_commit();
        tile_regs_wait();
        cb_reserve_back(cb_max, 1);
        pack_tile(0, cb_max);
        cb_push_back(cb_max, 1);
        tile_regs_release();

        cb_wait_front(cb_max, 1);
        for (uint32_t kt = 0; kt < active_k; ++kt) {
            sub_bcast_cols_init_short(cb_qk, cb_max);
            tile_regs_acquire();
            sub_tiles_bcast_cols(cb_qk, cb_max, kt, 0, 0);
            exp_tile_init();
            exp_tile(0);
            tile_regs_commit();
            tile_regs_wait();
            cb_reserve_back(cb_p, 1);
            pack_tile(0, cb_p);
            cb_push_back(cb_p, 1);
            tile_regs_release();
        }
        cb_pop_front(cb_qk, active_k);
        cb_pop_front(cb_max, 1);

        cb_wait_front(cb_p, active_k);
        reduce_init<PoolType::SUM, ReduceDim::REDUCE_ROW>(cb_p, cb_ones, cb_sum);
        tile_regs_acquire();
        for (uint32_t kt = 0; kt < active_k; ++kt) {
            reduce_tile<PoolType::SUM, ReduceDim::REDUCE_ROW>(cb_p, cb_ones, kt, 0, 0);
        }
        recip_tile_init();
        recip_tile(0);
        tile_regs_commit();
        tile_regs_wait();
        cb_reserve_back(cb_sum, 1);
        pack_tile(0, cb_sum);
        cb_push_back(cb_sum, 1);
        tile_regs_release();

        cb_wait_front(cb_sum, 1);
        for (uint32_t kt = 0; kt < active_k; ++kt) {
            mul_bcast_cols_init_short(cb_p, cb_sum);
            tile_regs_acquire();
            mul_tiles_bcast_cols(cb_p, cb_sum, kt, 0, 0);
            tile_regs_commit();
            tile_regs_wait();
            cb_reserve_back(cb_norm, 1);
            pack_tile(0, cb_norm);
            cb_push_back(cb_norm, 1);
            tile_regs_release();
        }
        cb_pop_front(cb_p, active_k);
        cb_pop_front(cb_sum, 1);

        cb_wait_front(cb_norm, active_k);
        for (uint32_t dt = 0; dt < d_tiles; ++dt) {
            mm_init_short(cb_norm, cb_v, false);
            tile_regs_acquire();
            for (uint32_t kt = 0; kt < active_k; ++kt) {
                cb_wait_front(cb_v, 1);
                matmul_tiles(cb_norm, cb_v, kt, 0, 0, false);
                cb_pop_front(cb_v, 1);
            }
            tile_regs_commit();
            tile_regs_wait();
            cb_reserve_back(cb_out, 1);
            pack_tile(0, cb_out);
            cb_push_back(cb_out, 1);
            tile_regs_release();
        }
        cb_pop_front(cb_norm, active_k);
        cb_pop_front(cb_q, d_tiles);
    }
}
}
