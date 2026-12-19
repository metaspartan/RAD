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
    constexpr uint32_t stage = get_compile_time_arg_val(0);
    constexpr uint32_t d_tiles = get_compile_time_arg_val(1);
    constexpr uint32_t pool_mode = get_compile_time_arg_val(2);

    uint32_t seq_tiles = get_arg_val<uint32_t>(0);
    uint32_t out_class_tiles = get_arg_val<uint32_t>(1);

    constexpr uint32_t cb_q = tt::CBIndex::c_0;
    constexpr uint32_t cb_k = tt::CBIndex::c_1;
    constexpr uint32_t cb_v = tt::CBIndex::c_2;
    constexpr uint32_t cb_scale = tt::CBIndex::c_3;
    constexpr uint32_t cb_ones = tt::CBIndex::c_4;
    constexpr uint32_t cb_pad_mask = tt::CBIndex::c_5;
    constexpr uint32_t cb_pool_w = tt::CBIndex::c_6;
    constexpr uint32_t cb_cls_w = tt::CBIndex::c_7;
    constexpr uint32_t cb_cls_b = tt::CBIndex::c_8;
    constexpr uint32_t cb_scores = tt::CBIndex::c_24;
    constexpr uint32_t cb_max = tt::CBIndex::c_25;
    constexpr uint32_t cb_exp = tt::CBIndex::c_26;
    constexpr uint32_t cb_sum = tt::CBIndex::c_27;
    constexpr uint32_t cb_probs = tt::CBIndex::c_28;
    constexpr uint32_t cb_tmp = tt::CBIndex::c_29;
    constexpr uint32_t cb_out = tt::CBIndex::c_16;

    if constexpr (stage == 0) {
        mm_init(cb_q, cb_k, cb_scores);
        cb_wait_front(cb_scale, 1);
        cb_wait_front(cb_ones, 1);
        for (uint32_t qt = 0; qt < seq_tiles; ++qt) {
            cb_wait_front(cb_q, d_tiles);
            for (uint32_t kt = 0; kt < seq_tiles; ++kt) {
                cb_wait_front(cb_k, d_tiles);
                mm_init_short(cb_q, cb_k, true);
                tile_regs_acquire();
                for (uint32_t dt = 0; dt < d_tiles; ++dt) {
                    matmul_tiles(cb_q, cb_k, dt, dt, 0, true);
                }
                tile_regs_commit();
                tile_regs_wait();
                cb_reserve_back(cb_tmp, 1);
                pack_tile(0, cb_tmp);
                cb_push_back(cb_tmp, 1);
                tile_regs_release();
                cb_pop_front(cb_k, d_tiles);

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

                cb_wait_front(cb_exp, 1);
                cb_wait_front(cb_pad_mask, 1);
                add_tiles_init(cb_exp, cb_pad_mask);
                tile_regs_acquire();
                add_tiles(cb_exp, cb_pad_mask, 0, 0, 0);
                tile_regs_commit();
                tile_regs_wait();
                cb_reserve_back(cb_scores, 1);
                pack_tile(0, cb_scores);
                cb_push_back(cb_scores, 1);
                tile_regs_release();
                cb_pop_front(cb_exp, 1);
                cb_pop_front(cb_pad_mask, 1);
            }

            cb_wait_front(cb_scores, seq_tiles);
            reduce_init<PoolType::MAX, ReduceDim::REDUCE_ROW>(cb_scores, cb_ones, cb_max);
            tile_regs_acquire();
            for (uint32_t kt = 0; kt < seq_tiles; ++kt) {
                reduce_tile<PoolType::MAX, ReduceDim::REDUCE_ROW>(cb_scores, cb_ones, kt, 0, 0);
            }
            tile_regs_commit();
            tile_regs_wait();
            cb_reserve_back(cb_max, 1);
            pack_tile(0, cb_max);
            cb_push_back(cb_max, 1);
            tile_regs_release();

            cb_wait_front(cb_max, 1);
            for (uint32_t kt = 0; kt < seq_tiles; ++kt) {
                sub_bcast_cols_init_short(cb_scores, cb_max);
                tile_regs_acquire();
                sub_tiles_bcast_cols(cb_scores, cb_max, kt, 0, 0);
                exp_tile_init();
                exp_tile(0);
                tile_regs_commit();
                tile_regs_wait();
                cb_reserve_back(cb_exp, 1);
                pack_tile(0, cb_exp);
                cb_push_back(cb_exp, 1);
                tile_regs_release();
            }
            cb_pop_front(cb_scores, seq_tiles);
            cb_pop_front(cb_max, 1);

            cb_wait_front(cb_exp, seq_tiles);
            reduce_init<PoolType::SUM, ReduceDim::REDUCE_ROW>(cb_exp, cb_ones, cb_sum);
            tile_regs_acquire();
            for (uint32_t kt = 0; kt < seq_tiles; ++kt) {
                reduce_tile<PoolType::SUM, ReduceDim::REDUCE_ROW>(cb_exp, cb_ones, kt, 0, 0);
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
            for (uint32_t kt = 0; kt < seq_tiles; ++kt) {
                mul_bcast_cols_init_short(cb_exp, cb_sum);
                tile_regs_acquire();
                mul_tiles_bcast_cols(cb_exp, cb_sum, kt, 0, 0);
                tile_regs_commit();
                tile_regs_wait();
                cb_reserve_back(cb_probs, 1);
                pack_tile(0, cb_probs);
                cb_push_back(cb_probs, 1);
                tile_regs_release();
            }
            cb_pop_front(cb_exp, seq_tiles);
            cb_pop_front(cb_sum, 1);

            cb_wait_front(cb_probs, seq_tiles);
            for (uint32_t dt = 0; dt < d_tiles; ++dt) {
                mm_init_short(cb_probs, cb_v, false);
                tile_regs_acquire();
                for (uint32_t kt = 0; kt < seq_tiles; ++kt) {
                    cb_wait_front(cb_v, 1);
                    matmul_tiles(cb_probs, cb_v, kt, 0, 0, false);
                    cb_pop_front(cb_v, 1);
                }
                tile_regs_commit();
                tile_regs_wait();
                cb_reserve_back(cb_out, 1);
                pack_tile(0, cb_out);
                cb_push_back(cb_out, 1);
                tile_regs_release();
            }
            cb_pop_front(cb_probs, seq_tiles);
            cb_pop_front(cb_q, d_tiles);
        }
    } else if constexpr (stage == 1) {
        (void)pool_mode;
        mm_init(cb_pool_w, cb_q, cb_tmp);
        cb_wait_front(cb_pool_w, seq_tiles);
        for (uint32_t dt = 0; dt < d_tiles; ++dt) {
            mm_init_short(cb_pool_w, cb_q, false);
            tile_regs_acquire();
            for (uint32_t st = 0; st < seq_tiles; ++st) {
                cb_wait_front(cb_q, 1);
                matmul_tiles(cb_pool_w, cb_q, st, 0, 0, false);
                cb_pop_front(cb_q, 1);
            }
            tile_regs_commit();
            tile_regs_wait();
            cb_reserve_back(cb_tmp, 1);
            pack_tile(0, cb_tmp);
            cb_push_back(cb_tmp, 1);
            tile_regs_release();
        }
        cb_pop_front(cb_pool_w, seq_tiles);

        cb_wait_front(cb_tmp, d_tiles);
        for (uint32_t ct = 0; ct < out_class_tiles; ++ct) {
            mm_init_short(cb_tmp, cb_cls_w, true);
            tile_regs_acquire();
            for (uint32_t dt = 0; dt < d_tiles; ++dt) {
                cb_wait_front(cb_cls_w, 1);
                matmul_tiles(cb_tmp, cb_cls_w, dt, 0, 0, true);
                cb_pop_front(cb_cls_w, 1);
            }
            tile_regs_commit();
            tile_regs_wait();
            cb_reserve_back(cb_scores, 1);
            pack_tile(0, cb_scores);
            cb_push_back(cb_scores, 1);
            tile_regs_release();

            cb_wait_front(cb_scores, 1);
            cb_wait_front(cb_cls_b, 1);
            add_tiles_init(cb_scores, cb_cls_b);
            tile_regs_acquire();
            add_tiles(cb_scores, cb_cls_b, 0, 0, 0);
            tile_regs_commit();
            tile_regs_wait();
            cb_reserve_back(cb_out, 1);
            pack_tile(0, cb_out);
            cb_push_back(cb_out, 1);
            tile_regs_release();
            cb_pop_front(cb_scores, 1);
            cb_pop_front(cb_cls_b, 1);
        }
        cb_pop_front(cb_tmp, d_tiles);
    }
}
}
