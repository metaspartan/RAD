#include <cstdint>
#include "compute_kernel_api/bcast.h"
#include "compute_kernel_api/eltwise_binary.h"
#include "compute_kernel_api/eltwise_unary/exp.h"
#include "compute_kernel_api/eltwise_unary/rsqrt.h"
#include "compute_kernel_api/eltwise_unary/sfpu_split_includes.h"
#include "compute_kernel_api/matmul.h"
#include "compute_kernel_api/reduce.h"
#include "compute_kernel_api/tile_move_copy.h"

namespace NAMESPACE {
void MAIN {
    constexpr uint32_t d_tiles = get_compile_time_arg_val(0);
    constexpr uint32_t d_conv = get_compile_time_arg_val(1);

    uint32_t n_heads = get_arg_val<uint32_t>(0);
    uint32_t seq_steps = get_arg_val<uint32_t>(1);

    constexpr uint32_t cb_qkv_hist = tt::CBIndex::c_0;
    constexpr uint32_t cb_conv_w = tt::CBIndex::c_1;
    constexpr uint32_t cb_state_in = tt::CBIndex::c_2;
    constexpr uint32_t cb_gate_g = tt::CBIndex::c_3;
    constexpr uint32_t cb_beta = tt::CBIndex::c_4;
    constexpr uint32_t cb_z = tt::CBIndex::c_5;
    constexpr uint32_t cb_ssm_norm = tt::CBIndex::c_6;
    constexpr uint32_t cb_eps = tt::CBIndex::c_7;
    constexpr uint32_t cb_scaler = tt::CBIndex::c_8;
    constexpr uint32_t cb_q_scale = tt::CBIndex::c_9;
    constexpr uint32_t cb_q_norm = tt::CBIndex::c_24;
    constexpr uint32_t cb_k_norm = tt::CBIndex::c_25;
    constexpr uint32_t cb_v_act = tt::CBIndex::c_26;
    constexpr uint32_t cb_s_decayed = tt::CBIndex::c_27;
    constexpr uint32_t cb_pred = tt::CBIndex::c_28;
    constexpr uint32_t cb_delta = tt::CBIndex::c_29;
    constexpr uint32_t cb_y_raw = tt::CBIndex::c_30;
    constexpr uint32_t cb_tmp = tt::CBIndex::c_31;
    constexpr uint32_t cb_state_out = tt::CBIndex::c_17;
    constexpr uint32_t cb_out = tt::CBIndex::c_16;

    binary_op_init_common(cb_qkv_hist, cb_conv_w, cb_out);
    cb_wait_front(cb_eps, 1);
    cb_wait_front(cb_scaler, 1);
    cb_wait_front(cb_q_scale, 1);

    for (uint32_t step = 0; step < seq_steps; ++step) {
        for (uint32_t h = 0; h < n_heads; ++h) {
            for (uint32_t kind = 0; kind < 3; ++kind) {
                uint32_t dst_cb = (kind == 0) ? cb_q_norm : ((kind == 1) ? cb_k_norm : cb_v_act);
                for (uint32_t dt = 0; dt < d_tiles; ++dt) {
                    cb_wait_front(cb_qkv_hist, d_conv);
                    cb_wait_front(cb_conv_w, d_conv);
                    mul_tiles_init(cb_qkv_hist, cb_conv_w);
                    tile_regs_acquire();
                    mul_tiles(cb_qkv_hist, cb_conv_w, 0, 0, 0);
                    tile_regs_commit();
                    tile_regs_wait();
                    cb_reserve_back(cb_tmp, 1);
                    pack_tile(0, cb_tmp);
                    cb_push_back(cb_tmp, 1);
                    tile_regs_release();

                    for (uint32_t c = 1; c < d_conv; ++c) {
                        mul_tiles_init(cb_qkv_hist, cb_conv_w);
                        tile_regs_acquire();
                        mul_tiles(cb_qkv_hist, cb_conv_w, c, c, 0);
                        tile_regs_commit();
                        tile_regs_wait();
                        cb_reserve_back(cb_pred, 1);
                        pack_tile(0, cb_pred);
                        cb_push_back(cb_pred, 1);
                        tile_regs_release();

                        cb_wait_front(cb_tmp, 1);
                        cb_wait_front(cb_pred, 1);
                        add_tiles_init(cb_tmp, cb_pred);
                        tile_regs_acquire();
                        add_tiles(cb_tmp, cb_pred, 0, 0, 0);
                        if (c + 1 == d_conv) {
                            silu_tile_init();
                            silu_tile(0);
                        }
                        tile_regs_commit();
                        tile_regs_wait();
                        cb_pop_front(cb_tmp, 1);
                        cb_pop_front(cb_pred, 1);
                        if (c + 1 == d_conv) {
                            cb_reserve_back(dst_cb, 1);
                            pack_tile(0, dst_cb);
                            cb_push_back(dst_cb, 1);
                        } else {
                            cb_reserve_back(cb_tmp, 1);
                            pack_tile(0, cb_tmp);
                            cb_push_back(cb_tmp, 1);
                        }
                        tile_regs_release();
                    }
                    cb_pop_front(cb_qkv_hist, d_conv);
                    cb_pop_front(cb_conv_w, d_conv);
                }
            }

            cb_wait_front(cb_q_norm, d_tiles);
            cb_wait_front(cb_k_norm, d_tiles);
            cb_wait_front(cb_v_act, d_tiles);
            cb_wait_front(cb_gate_g, 1);
            cb_wait_front(cb_beta, 1);

            for (uint32_t ri = 0; ri < d_tiles; ++ri) {
                for (uint32_t cj = 0; cj < d_tiles; ++cj) {
                    cb_wait_front(cb_state_in, 1);
                    mul_tiles_init(cb_state_in, cb_gate_g);
                    tile_regs_acquire();
                    mul_tiles(cb_state_in, cb_gate_g, 0, 0, 0);
                    tile_regs_commit();
                    tile_regs_wait();
                    cb_reserve_back(cb_s_decayed, 1);
                    pack_tile(0, cb_s_decayed);
                    cb_push_back(cb_s_decayed, 1);
                    tile_regs_release();
                    cb_pop_front(cb_state_in, 1);
                }
            }

            cb_wait_front(cb_s_decayed, d_tiles * d_tiles);
            for (uint32_t ri = 0; ri < d_tiles; ++ri) {
                mm_init_short(cb_s_decayed, cb_k_norm, false);
                tile_regs_acquire();
                for (uint32_t cj = 0; cj < d_tiles; ++cj) {
                    matmul_tiles(cb_s_decayed, cb_k_norm, ri * d_tiles + cj, cj, 0, false);
                }
                tile_regs_commit();
                tile_regs_wait();
                cb_reserve_back(cb_pred, 1);
                pack_tile(0, cb_pred);
                cb_push_back(cb_pred, 1);
                tile_regs_release();

                cb_wait_front(cb_pred, 1);
                sub_tiles_init(cb_v_act, cb_pred);
                tile_regs_acquire();
                sub_tiles(cb_v_act, cb_pred, ri, 0, 0);
                tile_regs_commit();
                tile_regs_wait();
                cb_reserve_back(cb_tmp, 1);
                pack_tile(0, cb_tmp);
                cb_push_back(cb_tmp, 1);
                tile_regs_release();
                cb_pop_front(cb_pred, 1);

                cb_wait_front(cb_tmp, 1);
                mul_tiles_init(cb_tmp, cb_beta);
                tile_regs_acquire();
                mul_tiles(cb_tmp, cb_beta, 0, 0, 0);
                tile_regs_commit();
                tile_regs_wait();
                cb_reserve_back(cb_delta, 1);
                pack_tile(0, cb_delta);
                cb_push_back(cb_delta, 1);
                tile_regs_release();
                cb_pop_front(cb_tmp, 1);
            }

            cb_wait_front(cb_delta, d_tiles);
            for (uint32_t ri = 0; ri < d_tiles; ++ri) {
                for (uint32_t cj = 0; cj < d_tiles; ++cj) {
                    mm_init_short(cb_delta, cb_k_norm, true);
                    tile_regs_acquire();
                    matmul_tiles(cb_delta, cb_k_norm, ri, cj, 0, true);
                    tile_regs_commit();
                    tile_regs_wait();
                    cb_reserve_back(cb_tmp, 1);
                    pack_tile(0, cb_tmp);
                    cb_push_back(cb_tmp, 1);
                    tile_regs_release();

                    cb_wait_front(cb_tmp, 1);
                    add_tiles_init(cb_s_decayed, cb_tmp);
                    tile_regs_acquire();
                    add_tiles(cb_s_decayed, cb_tmp, ri * d_tiles + cj, 0, 0);
                    tile_regs_commit();
                    tile_regs_wait();
                    cb_reserve_back(cb_state_out, 1);
                    pack_tile(0, cb_state_out);
                    cb_push_back(cb_state_out, 1);
                    tile_regs_release();
                    cb_pop_front(cb_tmp, 1);
                }
            }
            cb_pop_front(cb_s_decayed, d_tiles * d_tiles);
            cb_pop_front(cb_delta, d_tiles);

            cb_wait_front(cb_state_out, d_tiles * d_tiles);
            for (uint32_t ri = 0; ri < d_tiles; ++ri) {
                mm_init_short(cb_state_out, cb_q_norm, false);
                tile_regs_acquire();
                for (uint32_t cj = 0; cj < d_tiles; ++cj) {
                    matmul_tiles(cb_state_out, cb_q_norm, ri * d_tiles + cj, cj, 0, false);
                }
                tile_regs_commit();
                tile_regs_wait();
                cb_reserve_back(cb_y_raw, 1);
                pack_tile(0, cb_y_raw);
                cb_push_back(cb_y_raw, 1);
                tile_regs_release();
            }

            cb_wait_front(cb_y_raw, d_tiles);
            for (uint32_t ri = 0; ri < d_tiles; ++ri) {
                mul_tiles_init(cb_y_raw, cb_y_raw);
                tile_regs_acquire();
                mul_tiles(cb_y_raw, cb_y_raw, ri, ri, 0);
                tile_regs_commit();
                tile_regs_wait();
                cb_reserve_back(cb_tmp, 1);
                pack_tile(0, cb_tmp);
                cb_push_back(cb_tmp, 1);
                tile_regs_release();
            }
            cb_wait_front(cb_tmp, d_tiles);
            reduce_init<PoolType::SUM, ReduceDim::REDUCE_ROW>(cb_tmp, cb_scaler, cb_pred);
            tile_regs_acquire();
            for (uint32_t ri = 0; ri < d_tiles; ++ri) {
                reduce_tile<PoolType::SUM, ReduceDim::REDUCE_ROW>(cb_tmp, cb_scaler, ri, 0, 0);
            }
            tile_regs_commit();
            tile_regs_wait();
            cb_reserve_back(cb_pred, 1);
            pack_tile(0, cb_pred);
            cb_push_back(cb_pred, 1);
            tile_regs_release();
            cb_pop_front(cb_tmp, d_tiles);

            cb_wait_front(cb_pred, 1);
            add_tiles_init(cb_pred, cb_eps);
            tile_regs_acquire();
            add_tiles(cb_pred, cb_eps, 0, 0, 0);
            rsqrt_tile_init();
            rsqrt_tile(0);
            tile_regs_commit();
            tile_regs_wait();
            cb_reserve_back(cb_tmp, 1);
            pack_tile(0, cb_tmp);
            cb_push_back(cb_tmp, 1);
            tile_regs_release();
            cb_pop_front(cb_pred, 1);

            cb_wait_front(cb_tmp, 1);
            for (uint32_t ri = 0; ri < d_tiles; ++ri) {
                cb_wait_front(cb_ssm_norm, 1);
                cb_wait_front(cb_z, 1);

                mul_bcast_cols_init_short(cb_y_raw, cb_tmp);
                tile_regs_acquire();
                mul_tiles_bcast_cols(cb_y_raw, cb_tmp, ri, 0, 0);
                tile_regs_commit();
                tile_regs_wait();
                cb_reserve_back(cb_pred, 1);
                pack_tile(0, cb_pred);
                cb_push_back(cb_pred, 1);
                tile_regs_release();

                cb_wait_front(cb_pred, 1);
                mul_tiles_init(cb_pred, cb_ssm_norm);
                tile_regs_acquire();
                mul_tiles(cb_pred, cb_ssm_norm, 0, 0, 0);
                tile_regs_commit();
                tile_regs_wait();
                cb_reserve_back(cb_delta, 1);
                pack_tile(0, cb_delta);
                cb_push_back(cb_delta, 1);
                tile_regs_release();
                cb_pop_front(cb_pred, 1);
                cb_pop_front(cb_ssm_norm, 1);

                copy_tile_init(cb_z);
                tile_regs_acquire();
                copy_tile(cb_z, 0, 0);
                silu_tile_init();
                silu_tile(0);
                tile_regs_commit();
                tile_regs_wait();
                cb_reserve_back(cb_pred, 1);
                pack_tile(0, cb_pred);
                cb_push_back(cb_pred, 1);
                tile_regs_release();
                cb_pop_front(cb_z, 1);

                cb_wait_front(cb_delta, 1);
                cb_wait_front(cb_pred, 1);
                mul_tiles_init(cb_delta, cb_pred);
                tile_regs_acquire();
                mul_tiles(cb_delta, cb_pred, 0, 0, 0);
                tile_regs_commit();
                tile_regs_wait();
                cb_reserve_back(cb_out, 1);
                pack_tile(0, cb_out);
                cb_push_back(cb_out, 1);
                tile_regs_release();
                cb_pop_front(cb_delta, 1);
                cb_pop_front(cb_pred, 1);
            }
            cb_pop_front(cb_tmp, 1);
            cb_pop_front(cb_y_raw, d_tiles);
            cb_pop_front(cb_q_norm, d_tiles);
            cb_pop_front(cb_k_norm, d_tiles);
            cb_pop_front(cb_v_act, d_tiles);
            cb_pop_front(cb_gate_g, 1);
            cb_pop_front(cb_beta, 1);
        }
    }
}
}
