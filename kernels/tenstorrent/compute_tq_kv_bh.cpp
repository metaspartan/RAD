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
    constexpr uint32_t op_mode = get_compile_time_arg_val(0);
    constexpr uint32_t d_tiles = get_compile_time_arg_val(1);
    constexpr uint32_t tq_bits = get_compile_time_arg_val(2);
    constexpr uint32_t use_tree_mask = get_compile_time_arg_val(3);

    uint32_t num_pages = get_arg_val<uint32_t>(0);
    uint32_t q_tiles = get_arg_val<uint32_t>(1);

    constexpr uint32_t cb_in0 = tt::CBIndex::c_0;
    constexpr uint32_t cb_fwht = tt::CBIndex::c_1;
    constexpr uint32_t cb_sign0 = tt::CBIndex::c_2;
    constexpr uint32_t cb_sign1 = tt::CBIndex::c_3;
    constexpr uint32_t cb_scale = tt::CBIndex::c_4;
    constexpr uint32_t cb_ones = tt::CBIndex::c_5;
    constexpr uint32_t cb_k_page = tt::CBIndex::c_6;
    constexpr uint32_t cb_v_page = tt::CBIndex::c_7;
    constexpr uint32_t cb_tree_mask = tt::CBIndex::c_8;
    constexpr uint32_t cb_rot0 = tt::CBIndex::c_24;
    constexpr uint32_t cb_rot1 = tt::CBIndex::c_25;
    constexpr uint32_t cb_scores = tt::CBIndex::c_26;
    constexpr uint32_t cb_max = tt::CBIndex::c_27;
    constexpr uint32_t cb_exp = tt::CBIndex::c_28;
    constexpr uint32_t cb_sum = tt::CBIndex::c_29;
    constexpr uint32_t cb_probs = tt::CBIndex::c_30;
    constexpr uint32_t cb_tmp = tt::CBIndex::c_31;
    constexpr uint32_t cb_out = tt::CBIndex::c_16;
    constexpr uint32_t cb_out_res = tt::CBIndex::c_17;

    mm_init(cb_in0, cb_fwht, cb_rot0);
    cb_wait_front(cb_fwht, 1);
    cb_wait_front(cb_sign0, 1);
    cb_wait_front(cb_scale, 1);
    cb_wait_front(cb_ones, 1);

    if constexpr (op_mode == 0) {
        cb_wait_front(cb_sign1, 1);
        for (uint32_t p = 0; p < num_pages; ++p) {
            for (uint32_t dt = 0; dt < d_tiles; ++dt) {
                cb_wait_front(cb_in0, 1);
                mul_tiles_init(cb_in0, cb_sign0);
                tile_regs_acquire();
                mul_tiles(cb_in0, cb_sign0, 0, 0, 0);
                tile_regs_commit();
                tile_regs_wait();
                cb_reserve_back(cb_tmp, 1);
                pack_tile(0, cb_tmp);
                cb_push_back(cb_tmp, 1);
                tile_regs_release();
                cb_pop_front(cb_in0, 1);

                cb_wait_front(cb_tmp, 1);
                mm_init_short(cb_tmp, cb_fwht, false);
                tile_regs_acquire();
                matmul_tiles(cb_tmp, cb_fwht, 0, 0, 0, false);
                tile_regs_commit();
                tile_regs_wait();
                cb_reserve_back(cb_out, 1);
                pack_tile(0, cb_out);
                cb_push_back(cb_out, 1);
                tile_regs_release();

                mul_tiles_init(cb_tmp, cb_sign1);
                tile_regs_acquire();
                mul_tiles(cb_tmp, cb_sign1, 0, 0, 0);
                tile_regs_commit();
                tile_regs_wait();
                cb_reserve_back(cb_rot1, 1);
                pack_tile(0, cb_rot1);
                cb_push_back(cb_rot1, 1);
                tile_regs_release();
                cb_pop_front(cb_tmp, 1);

                cb_wait_front(cb_rot1, 1);
                mm_init_short(cb_rot1, cb_fwht, false);
                tile_regs_acquire();
                matmul_tiles(cb_rot1, cb_fwht, 0, 0, 0, false);
                tile_regs_commit();
                tile_regs_wait();
                cb_reserve_back(cb_out_res, 1);
                pack_tile(0, cb_out_res);
                cb_push_back(cb_out_res, 1);
                tile_regs_release();
                cb_pop_front(cb_rot1, 1);
            }
        }
    } else if constexpr (op_mode == 1) {
        for (uint32_t p = 0; p < num_pages; ++p) {
            for (uint32_t dt = 0; dt < d_tiles; ++dt) {
                cb_wait_front(cb_in0, 1);
                mm_init_short(cb_in0, cb_fwht, false);
                tile_regs_acquire();
                matmul_tiles(cb_in0, cb_fwht, 0, 0, 0, false);
                tile_regs_commit();
                tile_regs_wait();
                cb_reserve_back(cb_tmp, 1);
                pack_tile(0, cb_tmp);
                cb_push_back(cb_tmp, 1);
                tile_regs_release();
                cb_pop_front(cb_in0, 1);

                cb_wait_front(cb_tmp, 1);
                mul_tiles_init(cb_tmp, cb_sign0);
                tile_regs_acquire();
                mul_tiles(cb_tmp, cb_sign0, 0, 0, 0);
                tile_regs_commit();
                tile_regs_wait();
                cb_reserve_back(cb_out, 1);
                pack_tile(0, cb_out);
                cb_push_back(cb_out, 1);
                tile_regs_release();
                cb_pop_front(cb_tmp, 1);
            }
        }
    } else {
        if constexpr (use_tree_mask != 0) {
            cb_wait_front(cb_tree_mask, 1);
        }
        const uint32_t active_bits = (tq_bits == 4) ? 4u : 3u;
        (void)active_bits;
        for (uint32_t qt = 0; qt < q_tiles; ++qt) {
            cb_wait_front(cb_in0, d_tiles);
            for (uint32_t dt = 0; dt < d_tiles; ++dt) {
                mul_tiles_init(cb_in0, cb_sign0);
                tile_regs_acquire();
                mul_tiles(cb_in0, cb_sign0, dt, 0, 0);
                tile_regs_commit();
                tile_regs_wait();
                cb_reserve_back(cb_tmp, 1);
                pack_tile(0, cb_tmp);
                cb_push_back(cb_tmp, 1);
                tile_regs_release();

                cb_wait_front(cb_tmp, 1);
                mm_init_short(cb_tmp, cb_fwht, false);
                tile_regs_acquire();
                matmul_tiles(cb_tmp, cb_fwht, 0, 0, 0, false);
                tile_regs_commit();
                tile_regs_wait();
                cb_reserve_back(cb_rot0, 1);
                pack_tile(0, cb_rot0);
                cb_push_back(cb_rot0, 1);
                tile_regs_release();
                cb_pop_front(cb_tmp, 1);
            }

            cb_wait_front(cb_rot0, d_tiles);
            for (uint32_t pg = 0; pg < num_pages; ++pg) {
                cb_wait_front(cb_k_page, d_tiles);
                mm_init_short(cb_rot0, cb_k_page, true);
                tile_regs_acquire();
                for (uint32_t dt = 0; dt < d_tiles; ++dt) {
                    matmul_tiles(cb_rot0, cb_k_page, dt, dt, 0, true);
                }
                tile_regs_commit();
                tile_regs_wait();
                cb_reserve_back(cb_tmp, 1);
                pack_tile(0, cb_tmp);
                cb_push_back(cb_tmp, 1);
                tile_regs_release();
                cb_pop_front(cb_k_page, d_tiles);

                cb_wait_front(cb_tmp, 1);
                mul_tiles_init(cb_tmp, cb_scale);
                tile_regs_acquire();
                mul_tiles(cb_tmp, cb_scale, 0, 0, 0);
                tile_regs_commit();
                tile_regs_wait();
                cb_pop_front(cb_tmp, 1);
                if constexpr (use_tree_mask != 0) {
                    cb_reserve_back(cb_exp, 1);
                    pack_tile(0, cb_exp);
                    cb_push_back(cb_exp, 1);
                    tile_regs_release();

                    cb_wait_front(cb_exp, 1);
                    add_tiles_init(cb_exp, cb_tree_mask);
                    tile_regs_acquire();
                    add_tiles(cb_exp, cb_tree_mask, 0, 0, 0);
                    tile_regs_commit();
                    tile_regs_wait();
                    cb_reserve_back(cb_scores, 1);
                    pack_tile(0, cb_scores);
                    cb_push_back(cb_scores, 1);
                    tile_regs_release();
                    cb_pop_front(cb_exp, 1);
                } else {
                    cb_reserve_back(cb_scores, 1);
                    pack_tile(0, cb_scores);
                    cb_push_back(cb_scores, 1);
                    tile_regs_release();
                }
            }

            cb_wait_front(cb_scores, num_pages);
            reduce_init<PoolType::MAX, ReduceDim::REDUCE_ROW>(cb_scores, cb_ones, cb_max);
            tile_regs_acquire();
            for (uint32_t pg = 0; pg < num_pages; ++pg) {
                reduce_tile<PoolType::MAX, ReduceDim::REDUCE_ROW>(cb_scores, cb_ones, pg, 0, 0);
            }
            tile_regs_commit();
            tile_regs_wait();
            cb_reserve_back(cb_max, 1);
            pack_tile(0, cb_max);
            cb_push_back(cb_max, 1);
            tile_regs_release();

            cb_wait_front(cb_max, 1);
            for (uint32_t pg = 0; pg < num_pages; ++pg) {
                sub_bcast_cols_init_short(cb_scores, cb_max);
                tile_regs_acquire();
                sub_tiles_bcast_cols(cb_scores, cb_max, pg, 0, 0);
                exp_tile_init();
                exp_tile(0);
                tile_regs_commit();
                tile_regs_wait();
                cb_reserve_back(cb_exp, 1);
                pack_tile(0, cb_exp);
                cb_push_back(cb_exp, 1);
                tile_regs_release();
            }
            cb_pop_front(cb_scores, num_pages);
            cb_pop_front(cb_max, 1);

            cb_wait_front(cb_exp, num_pages);
            reduce_init<PoolType::SUM, ReduceDim::REDUCE_ROW>(cb_exp, cb_ones, cb_sum);
            tile_regs_acquire();
            for (uint32_t pg = 0; pg < num_pages; ++pg) {
                reduce_tile<PoolType::SUM, ReduceDim::REDUCE_ROW>(cb_exp, cb_ones, pg, 0, 0);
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
            for (uint32_t pg = 0; pg < num_pages; ++pg) {
                mul_bcast_cols_init_short(cb_exp, cb_sum);
                tile_regs_acquire();
                mul_tiles_bcast_cols(cb_exp, cb_sum, pg, 0, 0);
                tile_regs_commit();
                tile_regs_wait();
                cb_reserve_back(cb_probs, 1);
                pack_tile(0, cb_probs);
                cb_push_back(cb_probs, 1);
                tile_regs_release();
            }
            cb_pop_front(cb_exp, num_pages);
            cb_pop_front(cb_sum, 1);

            cb_wait_front(cb_probs, num_pages);
            for (uint32_t dt = 0; dt < d_tiles; ++dt) {
                mm_init_short(cb_probs, cb_v_page, false);
                tile_regs_acquire();
                for (uint32_t pg = 0; pg < num_pages; ++pg) {
                    cb_wait_front(cb_v_page, 1);
                    matmul_tiles(cb_probs, cb_v_page, pg, 0, 0, false);
                    cb_pop_front(cb_v_page, 1);
                }
                tile_regs_commit();
                tile_regs_wait();
                cb_reserve_back(cb_tmp, 1);
                pack_tile(0, cb_tmp);
                cb_push_back(cb_tmp, 1);
                tile_regs_release();

                cb_wait_front(cb_tmp, 1);
                mm_init_short(cb_tmp, cb_fwht, false);
                tile_regs_acquire();
                matmul_tiles(cb_tmp, cb_fwht, 0, 0, 0, false);
                tile_regs_commit();
                tile_regs_wait();
                cb_reserve_back(cb_rot1, 1);
                pack_tile(0, cb_rot1);
                cb_push_back(cb_rot1, 1);
                tile_regs_release();
                cb_pop_front(cb_tmp, 1);

                cb_wait_front(cb_rot1, 1);
                mul_tiles_init(cb_rot1, cb_sign0);
                tile_regs_acquire();
                mul_tiles(cb_rot1, cb_sign0, 0, 0, 0);
                tile_regs_commit();
                tile_regs_wait();
                cb_reserve_back(cb_out, 1);
                pack_tile(0, cb_out);
                cb_push_back(cb_out, 1);
                tile_regs_release();
                cb_pop_front(cb_rot1, 1);
            }
            cb_pop_front(cb_probs, num_pages);
            cb_pop_front(cb_rot0, d_tiles);
            cb_pop_front(cb_in0, d_tiles);
        }
    }
}
}
