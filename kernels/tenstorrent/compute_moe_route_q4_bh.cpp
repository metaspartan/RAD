#include <cstdint>
#include "compute_kernel_api/bcast.h"
#include "compute_kernel_api/eltwise_binary.h"
#include "compute_kernel_api/eltwise_unary/exp.h"
#include "compute_kernel_api/eltwise_unary/recip.h"
#include "compute_kernel_api/eltwise_unary/sfpu_split_includes.h"
#include "compute_kernel_api/matmul.h"
#include "compute_kernel_api/reduce.h"
#include "compute_kernel_api/tile_move_copy.h"

namespace NAMESPACE {
void MAIN {
    constexpr uint32_t stage = get_compile_time_arg_val(0);
    constexpr uint32_t use_sigmoid = get_compile_time_arg_val(1);
    constexpr uint32_t weight_fmt = get_compile_time_arg_val(2);

    uint32_t num_tokens_tiles = get_arg_val<uint32_t>(0);
    uint32_t kt = get_arg_val<uint32_t>(1);
    uint32_t ff_tiles = get_arg_val<uint32_t>(2);
    uint32_t active_experts = get_arg_val<uint32_t>(3);

    constexpr uint32_t cb_x = tt::CBIndex::c_0;
    constexpr uint32_t cb_w_gate = tt::CBIndex::c_1;
    constexpr uint32_t cb_w_up = tt::CBIndex::c_2;
    constexpr uint32_t cb_w_down = tt::CBIndex::c_3;
    constexpr uint32_t cb_r_weight = tt::CBIndex::c_4;
    constexpr uint32_t cb_ones = tt::CBIndex::c_5;
    constexpr uint32_t cb_scale_q4 = tt::CBIndex::c_6;
    constexpr uint32_t cb_gate = tt::CBIndex::c_24;
    constexpr uint32_t cb_up = tt::CBIndex::c_25;
    constexpr uint32_t cb_act = tt::CBIndex::c_26;
    constexpr uint32_t cb_acc = tt::CBIndex::c_27;
    constexpr uint32_t cb_tmp = tt::CBIndex::c_28;
    constexpr uint32_t cb_out = tt::CBIndex::c_16;

    if constexpr (stage == 0) {
        binary_op_init_common(cb_x, cb_ones, cb_out);
        cb_wait_front(cb_ones, 1);
        for (uint32_t t = 0; t < num_tokens_tiles; ++t) {
            cb_wait_front(cb_x, kt);
            if constexpr (use_sigmoid != 0) {
                for (uint32_t e = 0; e < kt; ++e) {
                    copy_tile_init(cb_x);
                    tile_regs_acquire();
                    copy_tile(cb_x, e, 0);
                    sigmoid_tile_init();
                    sigmoid_tile(0);
                    tile_regs_commit();
                    tile_regs_wait();
                    cb_reserve_back(cb_out, 1);
                    pack_tile(0, cb_out);
                    cb_push_back(cb_out, 1);
                    tile_regs_release();
                }
            } else {
                reduce_init<PoolType::MAX, ReduceDim::REDUCE_ROW>(cb_x, cb_ones, cb_tmp);
                tile_regs_acquire();
                for (uint32_t e = 0; e < kt; ++e) {
                    reduce_tile<PoolType::MAX, ReduceDim::REDUCE_ROW>(cb_x, cb_ones, e, 0, 0);
                }
                tile_regs_commit();
                tile_regs_wait();
                cb_reserve_back(cb_tmp, 1);
                pack_tile(0, cb_tmp);
                cb_push_back(cb_tmp, 1);
                tile_regs_release();

                cb_wait_front(cb_tmp, 1);
                for (uint32_t e = 0; e < kt; ++e) {
                    sub_bcast_cols_init_short(cb_x, cb_tmp);
                    tile_regs_acquire();
                    sub_tiles_bcast_cols(cb_x, cb_tmp, e, 0, 0);
                    exp_tile_init();
                    exp_tile(0);
                    tile_regs_commit();
                    tile_regs_wait();
                    cb_reserve_back(cb_gate, 1);
                    pack_tile(0, cb_gate);
                    cb_push_back(cb_gate, 1);
                    tile_regs_release();
                }
                cb_pop_front(cb_tmp, 1);

                cb_wait_front(cb_gate, kt);
                reduce_init<PoolType::SUM, ReduceDim::REDUCE_ROW>(cb_gate, cb_ones, cb_tmp);
                tile_regs_acquire();
                for (uint32_t e = 0; e < kt; ++e) {
                    reduce_tile<PoolType::SUM, ReduceDim::REDUCE_ROW>(cb_gate, cb_ones, e, 0, 0);
                }
                recip_tile_init();
                recip_tile(0);
                tile_regs_commit();
                tile_regs_wait();
                cb_reserve_back(cb_tmp, 1);
                pack_tile(0, cb_tmp);
                cb_push_back(cb_tmp, 1);
                tile_regs_release();

                cb_wait_front(cb_tmp, 1);
                for (uint32_t e = 0; e < kt; ++e) {
                    mul_bcast_cols_init_short(cb_gate, cb_tmp);
                    tile_regs_acquire();
                    mul_tiles_bcast_cols(cb_gate, cb_tmp, e, 0, 0);
                    tile_regs_commit();
                    tile_regs_wait();
                    cb_reserve_back(cb_out, 1);
                    pack_tile(0, cb_out);
                    cb_push_back(cb_out, 1);
                    tile_regs_release();
                }
                cb_pop_front(cb_gate, kt);
                cb_pop_front(cb_tmp, 1);
            }
            cb_pop_front(cb_x, kt);
        }
    } else {
        mm_init(cb_x, cb_w_gate, cb_gate);
        for (uint32_t t = 0; t < num_tokens_tiles; ++t) {
            cb_wait_front(cb_x, kt);
            for (uint32_t ex = 0; ex < active_experts; ++ex) {
                cb_wait_front(cb_r_weight, 1);
                for (uint32_t ft = 0; ft < ff_tiles; ++ft) {
                    mm_init_short(cb_x, cb_w_gate, false);
                    tile_regs_acquire();
                    for (uint32_t k = 0; k < kt; ++k) {
                        cb_wait_front(cb_w_gate, 1);
                        matmul_tiles(cb_x, cb_w_gate, k, 0, 0, false);
                        cb_pop_front(cb_w_gate, 1);
                    }
                    silu_tile_init();
                    silu_tile(0);
                    tile_regs_commit();
                    tile_regs_wait();
                    cb_reserve_back(cb_gate, 1);
                    pack_tile(0, cb_gate);
                    cb_push_back(cb_gate, 1);
                    tile_regs_release();

                    mm_init_short(cb_x, cb_w_up, false);
                    tile_regs_acquire();
                    for (uint32_t k = 0; k < kt; ++k) {
                        cb_wait_front(cb_w_up, 1);
                        matmul_tiles(cb_x, cb_w_up, k, 0, 0, false);
                        cb_pop_front(cb_w_up, 1);
                    }
                    tile_regs_commit();
                    tile_regs_wait();
                    cb_reserve_back(cb_up, 1);
                    pack_tile(0, cb_up);
                    cb_push_back(cb_up, 1);
                    tile_regs_release();

                    cb_wait_front(cb_gate, 1);
                    cb_wait_front(cb_up, 1);
                    mul_tiles_init(cb_gate, cb_up);
                    tile_regs_acquire();
                    mul_tiles(cb_gate, cb_up, 0, 0, 0);
                    if constexpr (weight_fmt == 2) {
                        cb_wait_front(cb_scale_q4, 1);
                        tile_regs_commit();
                        tile_regs_wait();
                        cb_reserve_back(cb_tmp, 1);
                        pack_tile(0, cb_tmp);
                        cb_push_back(cb_tmp, 1);
                        tile_regs_release();

                        cb_wait_front(cb_tmp, 1);
                        mul_tiles_init(cb_tmp, cb_scale_q4);
                        tile_regs_acquire();
                        mul_tiles(cb_tmp, cb_scale_q4, 0, 0, 0);
                        tile_regs_commit();
                        tile_regs_wait();
                        cb_reserve_back(cb_act, 1);
                        pack_tile(0, cb_act);
                        cb_push_back(cb_act, 1);
                        tile_regs_release();
                        cb_pop_front(cb_tmp, 1);
                        cb_pop_front(cb_scale_q4, 1);
                    } else {
                        tile_regs_commit();
                        tile_regs_wait();
                        cb_reserve_back(cb_act, 1);
                        pack_tile(0, cb_act);
                        cb_push_back(cb_act, 1);
                        tile_regs_release();
                    }
                    cb_pop_front(cb_gate, 1);
                    cb_pop_front(cb_up, 1);
                }

                cb_wait_front(cb_act, ff_tiles);
                for (uint32_t ok = 0; ok < kt; ++ok) {
                    mm_init_short(cb_act, cb_w_down, false);
                    tile_regs_acquire();
                    for (uint32_t ft = 0; ft < ff_tiles; ++ft) {
                        cb_wait_front(cb_w_down, 1);
                        matmul_tiles(cb_act, cb_w_down, ft, 0, 0, false);
                        cb_pop_front(cb_w_down, 1);
                    }
                    tile_regs_commit();
                    tile_regs_wait();
                    cb_reserve_back(cb_tmp, 1);
                    pack_tile(0, cb_tmp);
                    cb_push_back(cb_tmp, 1);
                    tile_regs_release();

                    cb_wait_front(cb_tmp, 1);
                    mul_tiles_init(cb_tmp, cb_r_weight);
                    tile_regs_acquire();
                    mul_tiles(cb_tmp, cb_r_weight, 0, 0, 0);
                    tile_regs_commit();
                    tile_regs_wait();
                    cb_pop_front(cb_tmp, 1);
                    if (ex == 0) {
                        cb_reserve_back(cb_acc, 1);
                        pack_tile(0, cb_acc);
                        cb_push_back(cb_acc, 1);
                        tile_regs_release();
                    } else {
                        cb_reserve_back(cb_tmp, 1);
                        pack_tile(0, cb_tmp);
                        cb_push_back(cb_tmp, 1);
                        tile_regs_release();

                        cb_wait_front(cb_acc, 1);
                        cb_wait_front(cb_tmp, 1);
                        add_tiles_init(cb_acc, cb_tmp);
                        tile_regs_acquire();
                        add_tiles(cb_acc, cb_tmp, 0, 0, 0);
                        tile_regs_commit();
                        tile_regs_wait();
                        cb_pop_front(cb_acc, 1);
                        cb_pop_front(cb_tmp, 1);
                        if (ex + 1 == active_experts) {
                            cb_reserve_back(cb_out, 1);
                            pack_tile(0, cb_out);
                            cb_push_back(cb_out, 1);
                        } else {
                            cb_reserve_back(cb_acc, 1);
                            pack_tile(0, cb_acc);
                            cb_push_back(cb_acc, 1);
                        }
                        tile_regs_release();
                    }
                }
                cb_pop_front(cb_act, ff_tiles);
                cb_pop_front(cb_r_weight, 1);
            }
            if (active_experts == 1) {
                cb_wait_front(cb_acc, kt);
                for (uint32_t ok = 0; ok < kt; ++ok) {
                    copy_tile_init(cb_acc);
                    tile_regs_acquire();
                    copy_tile(cb_acc, ok, 0);
                    tile_regs_commit();
                    tile_regs_wait();
                    cb_reserve_back(cb_out, 1);
                    pack_tile(0, cb_out);
                    cb_push_back(cb_out, 1);
                    tile_regs_release();
                }
                cb_pop_front(cb_acc, kt);
            }
            cb_pop_front(cb_x, kt);
        }
    }
}
}
