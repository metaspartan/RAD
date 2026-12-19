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
    constexpr uint32_t apply_3d_rope = get_compile_time_arg_val(1);
    constexpr uint32_t ring_shards = get_compile_time_arg_val(2);

    uint32_t q_tiles = get_arg_val<uint32_t>(0);
    uint32_t kv_local_tiles = get_arg_val<uint32_t>(1);
    uint32_t kv_remote_tiles = get_arg_val<uint32_t>(2);

    constexpr uint32_t cb_q = tt::CBIndex::c_0;
    constexpr uint32_t cb_k_local = tt::CBIndex::c_1;
    constexpr uint32_t cb_v_local = tt::CBIndex::c_2;
    constexpr uint32_t cb_k_remote = tt::CBIndex::c_3;
    constexpr uint32_t cb_v_remote = tt::CBIndex::c_4;
    constexpr uint32_t cb_scale = tt::CBIndex::c_5;
    constexpr uint32_t cb_ones = tt::CBIndex::c_6;
    constexpr uint32_t cb_cos3d = tt::CBIndex::c_7;
    constexpr uint32_t cb_sin3d = tt::CBIndex::c_8;
    constexpr uint32_t cb_q_rot_src = tt::CBIndex::c_9;
    constexpr uint32_t cb_q_rope = tt::CBIndex::c_23;
    constexpr uint32_t cb_scores = tt::CBIndex::c_24;
    constexpr uint32_t cb_max = tt::CBIndex::c_25;
    constexpr uint32_t cb_exp = tt::CBIndex::c_26;
    constexpr uint32_t cb_sum = tt::CBIndex::c_27;
    constexpr uint32_t cb_probs = tt::CBIndex::c_28;
    constexpr uint32_t cb_tmp = tt::CBIndex::c_29;
    constexpr uint32_t cb_tmp2 = tt::CBIndex::c_30;
    constexpr uint32_t cb_out = tt::CBIndex::c_16;

    const uint32_t total_kv_tiles = kv_local_tiles + ((ring_shards > 1) ? kv_remote_tiles : 0u);

    mm_init(cb_q, cb_k_local, cb_scores);
    cb_wait_front(cb_scale, 1);
    cb_wait_front(cb_ones, 1);

    for (uint32_t qt = 0; qt < q_tiles; ++qt) {
        cb_wait_front(cb_q, d_tiles);
        uint32_t q_cb_eff = cb_q;

        if constexpr (apply_3d_rope != 0) {
            cb_wait_front(cb_cos3d, d_tiles);
            cb_wait_front(cb_sin3d, d_tiles);
            cb_wait_front(cb_q_rot_src, d_tiles);
            for (uint32_t dt = 0; dt < d_tiles; ++dt) {
                mul_tiles_init(cb_q, cb_cos3d);
                tile_regs_acquire();
                mul_tiles(cb_q, cb_cos3d, dt, dt, 0);
                tile_regs_commit();
                tile_regs_wait();
                cb_reserve_back(cb_tmp, 1);
                pack_tile(0, cb_tmp);
                cb_push_back(cb_tmp, 1);
                tile_regs_release();

                mul_tiles_init(cb_q_rot_src, cb_sin3d);
                tile_regs_acquire();
                mul_tiles(cb_q_rot_src, cb_sin3d, dt, dt, 0);
                tile_regs_commit();
                tile_regs_wait();
                cb_reserve_back(cb_tmp2, 1);
                pack_tile(0, cb_tmp2);
                cb_push_back(cb_tmp2, 1);
                tile_regs_release();

                cb_wait_front(cb_tmp, 1);
                cb_wait_front(cb_tmp2, 1);
                add_tiles_init(cb_tmp, cb_tmp2);
                tile_regs_acquire();
                add_tiles(cb_tmp, cb_tmp2, 0, 0, 0);
                tile_regs_commit();
                tile_regs_wait();
                cb_reserve_back(cb_q_rope, 1);
                pack_tile(0, cb_q_rope);
                cb_push_back(cb_q_rope, 1);
                tile_regs_release();
                cb_pop_front(cb_tmp, 1);
                cb_pop_front(cb_tmp2, 1);
            }
            cb_pop_front(cb_cos3d, d_tiles);
            cb_pop_front(cb_sin3d, d_tiles);
            cb_pop_front(cb_q_rot_src, d_tiles);
            cb_wait_front(cb_q_rope, d_tiles);
            q_cb_eff = cb_q_rope;
        }

        for (uint32_t kt = 0; kt < kv_local_tiles; ++kt) {
            cb_wait_front(cb_k_local, d_tiles);
            mm_init_short(q_cb_eff, cb_k_local, true);
            tile_regs_acquire();
            for (uint32_t dt = 0; dt < d_tiles; ++dt) {
                matmul_tiles(q_cb_eff, cb_k_local, dt, dt, 0, true);
            }
            tile_regs_commit();
            tile_regs_wait();
            cb_reserve_back(cb_tmp, 1);
            pack_tile(0, cb_tmp);
            cb_push_back(cb_tmp, 1);
            tile_regs_release();
            cb_pop_front(cb_k_local, d_tiles);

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
        }

        if constexpr (ring_shards > 1) {
            for (uint32_t kt = 0; kt < kv_remote_tiles; ++kt) {
                cb_wait_front(cb_k_remote, d_tiles);
                mm_init_short(q_cb_eff, cb_k_remote, true);
                tile_regs_acquire();
                for (uint32_t dt = 0; dt < d_tiles; ++dt) {
                    matmul_tiles(q_cb_eff, cb_k_remote, dt, dt, 0, true);
                }
                tile_regs_commit();
                tile_regs_wait();
                cb_reserve_back(cb_tmp, 1);
                pack_tile(0, cb_tmp);
                cb_push_back(cb_tmp, 1);
                tile_regs_release();
                cb_pop_front(cb_k_remote, d_tiles);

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
            }
        }

        cb_wait_front(cb_scores, total_kv_tiles);
        reduce_init<PoolType::MAX, ReduceDim::REDUCE_ROW>(cb_scores, cb_ones, cb_max);
        tile_regs_acquire();
        for (uint32_t kt = 0; kt < total_kv_tiles; ++kt) {
            reduce_tile<PoolType::MAX, ReduceDim::REDUCE_ROW>(cb_scores, cb_ones, kt, 0, 0);
        }
        tile_regs_commit();
        tile_regs_wait();
        cb_reserve_back(cb_max, 1);
        pack_tile(0, cb_max);
        cb_push_back(cb_max, 1);
        tile_regs_release();

        cb_wait_front(cb_max, 1);
        for (uint32_t kt = 0; kt < total_kv_tiles; ++kt) {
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
        cb_pop_front(cb_scores, total_kv_tiles);
        cb_pop_front(cb_max, 1);

        cb_wait_front(cb_exp, total_kv_tiles);
        reduce_init<PoolType::SUM, ReduceDim::REDUCE_ROW>(cb_exp, cb_ones, cb_sum);
        tile_regs_acquire();
        for (uint32_t kt = 0; kt < total_kv_tiles; ++kt) {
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
        for (uint32_t kt = 0; kt < total_kv_tiles; ++kt) {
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
        cb_pop_front(cb_exp, total_kv_tiles);
        cb_pop_front(cb_sum, 1);

        cb_wait_front(cb_probs, total_kv_tiles);
        for (uint32_t dt = 0; dt < d_tiles; ++dt) {
            mm_init_short(cb_probs, cb_v_local, false);
            tile_regs_acquire();
            for (uint32_t kt = 0; kt < kv_local_tiles; ++kt) {
                cb_wait_front(cb_v_local, 1);
                matmul_tiles(cb_probs, cb_v_local, kt, 0, 0, false);
                cb_pop_front(cb_v_local, 1);
            }
            if constexpr (ring_shards > 1) {
                for (uint32_t kt = 0; kt < kv_remote_tiles; ++kt) {
                    cb_wait_front(cb_v_remote, 1);
                    matmul_tiles(cb_probs, cb_v_remote, kv_local_tiles + kt, 0, 0, false);
                    cb_pop_front(cb_v_remote, 1);
                }
            }
            tile_regs_commit();
            tile_regs_wait();
            cb_reserve_back(cb_out, 1);
            pack_tile(0, cb_out);
            cb_push_back(cb_out, 1);
            tile_regs_release();
        }
        cb_pop_front(cb_probs, total_kv_tiles);
        if constexpr (apply_3d_rope != 0) {
            cb_pop_front(cb_q_rope, d_tiles);
        }
        cb_pop_front(cb_q, d_tiles);
    }
}
}
