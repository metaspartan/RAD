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
    constexpr uint32_t d_tiles = get_compile_time_arg_val(0);
    constexpr uint32_t causal_block = get_compile_time_arg_val(1);
    constexpr uint32_t tq_mode = get_compile_time_arg_val(2);
    constexpr uint32_t tap_ring_tiles = get_compile_time_arg_val(3);

    uint32_t q_blk_tiles = get_arg_val<uint32_t>(0);
    uint32_t kv_cache_tiles = get_arg_val<uint32_t>(1);
    uint32_t blk_kv_tiles = get_arg_val<uint32_t>(2);
    uint32_t ring_active_tiles = get_arg_val<uint32_t>(3);

    constexpr uint32_t cb_q = tt::CBIndex::c_0;
    constexpr uint32_t cb_k_cache = tt::CBIndex::c_1;
    constexpr uint32_t cb_v_cache = tt::CBIndex::c_2;
    constexpr uint32_t cb_k_blk = tt::CBIndex::c_3;
    constexpr uint32_t cb_v_blk = tt::CBIndex::c_4;
    constexpr uint32_t cb_scale = tt::CBIndex::c_5;
    constexpr uint32_t cb_ones = tt::CBIndex::c_6;
    constexpr uint32_t cb_causal_mask = tt::CBIndex::c_7;
    constexpr uint32_t cb_fwht_mat = tt::CBIndex::c_8;
    constexpr uint32_t cb_tq_sign = tt::CBIndex::c_9;
    constexpr uint32_t cb_q_rot = tt::CBIndex::c_23;
    constexpr uint32_t cb_scores = tt::CBIndex::c_24;
    constexpr uint32_t cb_max = tt::CBIndex::c_25;
    constexpr uint32_t cb_exp = tt::CBIndex::c_26;
    constexpr uint32_t cb_inv_sum = tt::CBIndex::c_27;
    constexpr uint32_t cb_probs = tt::CBIndex::c_28;
    constexpr uint32_t cb_tmp = tt::CBIndex::c_29;
    constexpr uint32_t cb_out = tt::CBIndex::c_16;

    const uint32_t eff_cache_tiles = (ring_active_tiles > 0 && ring_active_tiles <= tap_ring_tiles)
        ? ring_active_tiles
        : kv_cache_tiles;

    mm_init(cb_q, cb_k_cache, cb_scores);
    cb_wait_front(cb_scale, 1);
    cb_wait_front(cb_ones, 1);
    if constexpr (causal_block != 0) {
        cb_wait_front(cb_causal_mask, 1);
    }
    if constexpr (tq_mode != 0) {
        cb_wait_front(cb_fwht_mat, 1);
        cb_wait_front(cb_tq_sign, 1);
    }

    for (uint32_t qt = 0; qt < q_blk_tiles; ++qt) {
        cb_wait_front(cb_q, d_tiles);

        uint32_t q_src_cb = cb_q;
        if constexpr (tq_mode != 0) {
            for (uint32_t dt = 0; dt < d_tiles; ++dt) {
                mul_tiles_init(cb_q, cb_tq_sign);
                tile_regs_acquire();
                mul_tiles(cb_q, cb_tq_sign, dt, 0, 0);
                tile_regs_commit();
                tile_regs_wait();
                cb_reserve_back(cb_tmp, 1);
                pack_tile(0, cb_tmp);
                cb_push_back(cb_tmp, 1);
                tile_regs_release();

                cb_wait_front(cb_tmp, 1);
                mm_init_short(cb_tmp, cb_fwht_mat, false);
                tile_regs_acquire();
                matmul_tiles(cb_tmp, cb_fwht_mat, 0, 0, 0, false);
                tile_regs_commit();
                tile_regs_wait();
                cb_reserve_back(cb_q_rot, 1);
                pack_tile(0, cb_q_rot);
                cb_push_back(cb_q_rot, 1);
                tile_regs_release();
                cb_pop_front(cb_tmp, 1);
            }
            cb_wait_front(cb_q_rot, d_tiles);
            q_src_cb = cb_q_rot;
        }

        uint32_t total_score_tiles = 0;
        for (uint32_t kt = 0; kt < eff_cache_tiles; ++kt) {
            cb_wait_front(cb_k_cache, d_tiles);
            mm_init_short(q_src_cb, cb_k_cache, true);
            tile_regs_acquire();
            for (uint32_t dt = 0; dt < d_tiles; ++dt) {
                matmul_tiles(q_src_cb, cb_k_cache, dt, dt, 0, true);
            }
            tile_regs_commit();
            tile_regs_wait();
            cb_reserve_back(cb_tmp, 1);
            pack_tile(0, cb_tmp);
            cb_push_back(cb_tmp, 1);
            tile_regs_release();
            cb_pop_front(cb_k_cache, d_tiles);

            cb_wait_front(cb_tmp, 1);
            mul_tiles_init(cb_tmp, cb_scale);
            tile_regs_acquire();
            mul_tiles(cb_tmp, cb_scale, 0, 0, 0);
            tile_regs_commit();
            tile_regs_wait();
            cb_reserve_back(cb_scores, 1);
            pack_tile(0, cb_scores);
            cb_push_back(cb_scores, 1);
            tile_regs_release();
            cb_pop_front(cb_tmp, 1);
            ++total_score_tiles;
        }

        uint32_t active_blk_k = (causal_block != 0)
            ? ((qt + 1 < blk_kv_tiles) ? (qt + 1) : blk_kv_tiles)
            : blk_kv_tiles;

        for (uint32_t bk = 0; bk < active_blk_k; ++bk) {
            cb_wait_front(cb_k_blk, d_tiles);
            mm_init_short(cb_q, cb_k_blk, true);
            tile_regs_acquire();
            for (uint32_t dt = 0; dt < d_tiles; ++dt) {
                matmul_tiles(cb_q, cb_k_blk, dt, dt, 0, true);
            }
            tile_regs_commit();
            tile_regs_wait();
            cb_reserve_back(cb_tmp, 1);
            pack_tile(0, cb_tmp);
            cb_push_back(cb_tmp, 1);
            tile_regs_release();
            cb_pop_front(cb_k_blk, d_tiles);

            cb_wait_front(cb_tmp, 1);
            mul_tiles_init(cb_tmp, cb_scale);
            tile_regs_acquire();
            mul_tiles(cb_tmp, cb_scale, 0, 0, 0);
            tile_regs_commit();
            tile_regs_wait();
            cb_reserve_back(cb_exp, 1);
            pack_tile(0, cb_exp);
            cb_push_back(cb_exp, 1);
            tile_regs_release();
            cb_pop_front(cb_tmp, 1);

            if (causal_block != 0 && bk == qt) {
                cb_wait_front(cb_exp, 1);
                add_tiles_init(cb_exp, cb_causal_mask);
                tile_regs_acquire();
                add_tiles(cb_exp, cb_causal_mask, 0, 0, 0);
                tile_regs_commit();
                tile_regs_wait();
                cb_reserve_back(cb_scores, 1);
                pack_tile(0, cb_scores);
                cb_push_back(cb_scores, 1);
                tile_regs_release();
                cb_pop_front(cb_exp, 1);
            } else {
                cb_wait_front(cb_exp, 1);
                copy_tile_init(cb_exp);
                tile_regs_acquire();
                copy_tile(cb_exp, 0, 0);
                tile_regs_commit();
                tile_regs_wait();
                cb_reserve_back(cb_scores, 1);
                pack_tile(0, cb_scores);
                cb_push_back(cb_scores, 1);
                tile_regs_release();
                cb_pop_front(cb_exp, 1);
            }
            ++total_score_tiles;
        }

        cb_wait_front(cb_scores, total_score_tiles);
        reduce_init<PoolType::MAX, ReduceDim::REDUCE_ROW>(cb_scores, cb_ones, cb_max);
        tile_regs_acquire();
        for (uint32_t st = 0; st < total_score_tiles; ++st) {
            reduce_tile<PoolType::MAX, ReduceDim::REDUCE_ROW>(cb_scores, cb_ones, st, 0, 0);
        }
        tile_regs_commit();
        tile_regs_wait();
        cb_reserve_back(cb_max, 1);
        pack_tile(0, cb_max);
        cb_push_back(cb_max, 1);
        tile_regs_release();

        cb_wait_front(cb_max, 1);
        for (uint32_t st = 0; st < total_score_tiles; ++st) {
            sub_bcast_cols_init_short(cb_scores, cb_max);
            tile_regs_acquire();
            sub_tiles_bcast_cols(cb_scores, cb_max, st, 0, 0);
            exp_tile_init();
            exp_tile(0);
            tile_regs_commit();
            tile_regs_wait();
            cb_reserve_back(cb_exp, 1);
            pack_tile(0, cb_exp);
            cb_push_back(cb_exp, 1);
            tile_regs_release();
        }
        cb_pop_front(cb_scores, total_score_tiles);
        cb_pop_front(cb_max, 1);

        cb_wait_front(cb_exp, total_score_tiles);
        reduce_init<PoolType::SUM, ReduceDim::REDUCE_ROW>(cb_exp, cb_ones, cb_inv_sum);
        tile_regs_acquire();
        for (uint32_t st = 0; st < total_score_tiles; ++st) {
            reduce_tile<PoolType::SUM, ReduceDim::REDUCE_ROW>(cb_exp, cb_ones, st, 0, 0);
        }
        recip_tile_init();
        recip_tile(0);
        tile_regs_commit();
        tile_regs_wait();
        cb_reserve_back(cb_inv_sum, 1);
        pack_tile(0, cb_inv_sum);
        cb_push_back(cb_inv_sum, 1);
        tile_regs_release();

        cb_wait_front(cb_inv_sum, 1);
        for (uint32_t st = 0; st < total_score_tiles; ++st) {
            mul_bcast_cols_init_short(cb_exp, cb_inv_sum);
            tile_regs_acquire();
            mul_tiles_bcast_cols(cb_exp, cb_inv_sum, st, 0, 0);
            tile_regs_commit();
            tile_regs_wait();
            cb_reserve_back(cb_probs, 1);
            pack_tile(0, cb_probs);
            cb_push_back(cb_probs, 1);
            tile_regs_release();
        }
        cb_pop_front(cb_exp, total_score_tiles);
        cb_pop_front(cb_inv_sum, 1);

        cb_wait_front(cb_probs, total_score_tiles);
        for (uint32_t dt = 0; dt < d_tiles; ++dt) {
            mm_init_short(cb_probs, cb_v_cache, false);
            tile_regs_acquire();
            for (uint32_t kt = 0; kt < eff_cache_tiles; ++kt) {
                cb_wait_front(cb_v_cache, 1);
                matmul_tiles(cb_probs, cb_v_cache, kt, 0, 0, false);
                cb_pop_front(cb_v_cache, 1);
            }
            for (uint32_t bk = 0; bk < active_blk_k; ++bk) {
                cb_wait_front(cb_v_blk, 1);
                matmul_tiles(cb_probs, cb_v_blk, eff_cache_tiles + bk, 0, 0, false);
                cb_pop_front(cb_v_blk, 1);
            }
            tile_regs_commit();
            tile_regs_wait();
            cb_reserve_back(cb_out, 1);
            pack_tile(0, cb_out);
            cb_push_back(cb_out, 1);
            tile_regs_release();
        }
        cb_pop_front(cb_probs, total_score_tiles);
        if constexpr (tq_mode != 0) {
            cb_pop_front(cb_q_rot, d_tiles);
        }
        cb_pop_front(cb_q, d_tiles);
    }
}
}
