#include <cstdint>
#include "compute_kernel_api/eltwise_binary.h"
#include "compute_kernel_api/eltwise_unary/sfpu_split_includes.h"
#include "compute_kernel_api/matmul.h"
#include "compute_kernel_api/tile_move_copy.h"

namespace NAMESPACE {
void MAIN {
    constexpr uint32_t op_mode = get_compile_time_arg_val(0);
    constexpr uint32_t has_hh = get_compile_time_arg_val(1);
    constexpr uint32_t apply_softcap = get_compile_time_arg_val(2);

    uint32_t n_tiles = get_arg_val<uint32_t>(0);
    uint32_t kt = get_arg_val<uint32_t>(1);

    constexpr uint32_t cb_in0 = tt::CBIndex::c_0;
    constexpr uint32_t cb_in1 = tt::CBIndex::c_1;
    constexpr uint32_t cb_in2 = tt::CBIndex::c_2;
    constexpr uint32_t cb_in3 = tt::CBIndex::c_3;
    constexpr uint32_t cb_in4 = tt::CBIndex::c_4;
    constexpr uint32_t cb_in5 = tt::CBIndex::c_5;
    constexpr uint32_t cb_ones = tt::CBIndex::c_6;
    constexpr uint32_t cb_sc_inv = tt::CBIndex::c_7;
    constexpr uint32_t cb_sc_val = tt::CBIndex::c_8;
    constexpr uint32_t cb_t0 = tt::CBIndex::c_24;
    constexpr uint32_t cb_t1 = tt::CBIndex::c_25;
    constexpr uint32_t cb_t2 = tt::CBIndex::c_26;
    constexpr uint32_t cb_t3 = tt::CBIndex::c_27;
    constexpr uint32_t cb_t4 = tt::CBIndex::c_28;
    constexpr uint32_t cb_out = tt::CBIndex::c_16;

    if constexpr (op_mode == 0) {
        binary_op_init_common(cb_in0, cb_in1, cb_out);
        for (uint32_t t = 0; t < n_tiles; ++t) {
            cb_wait_front(cb_in0, 1);
            copy_tile_init(cb_in0);
            tile_regs_acquire();
            copy_tile(cb_in0, 0, 0);
            silu_tile_init();
            silu_tile(0);
            tile_regs_commit();
            tile_regs_wait();
            cb_reserve_back(cb_t0, 1);
            pack_tile(0, cb_t0);
            cb_push_back(cb_t0, 1);
            tile_regs_release();
            cb_pop_front(cb_in0, 1);

            cb_wait_front(cb_t0, 1);
            cb_wait_front(cb_in1, 1);
            mul_tiles_init(cb_t0, cb_in1);
            tile_regs_acquire();
            mul_tiles(cb_t0, cb_in1, 0, 0, 0);
            tile_regs_commit();
            tile_regs_wait();
            cb_reserve_back(cb_out, 1);
            pack_tile(0, cb_out);
            cb_push_back(cb_out, 1);
            tile_regs_release();
            cb_pop_front(cb_t0, 1);
            cb_pop_front(cb_in1, 1);
        }
    } else if constexpr (op_mode == 1) {
        binary_op_init_common(cb_in0, cb_in1, cb_out);
        cb_wait_front(cb_ones, 1);
        for (uint32_t t = 0; t < n_tiles; ++t) {
            cb_wait_front(cb_in0, 3);
            cb_wait_front(cb_in1, 3);
            cb_wait_front(cb_in3, 3);
            cb_wait_front(cb_in4, 3);
            if constexpr (has_hh != 0) {
                cb_wait_front(cb_in2, 3);
                cb_wait_front(cb_in5, 1);
            }

            add_tiles_init(cb_in0, cb_in1);
            tile_regs_acquire();
            add_tiles(cb_in0, cb_in1, 0, 0, 0);
            tile_regs_commit();
            tile_regs_wait();
            cb_reserve_back(cb_t0, 1);
            pack_tile(0, cb_t0);
            cb_push_back(cb_t0, 1);
            tile_regs_release();

            cb_wait_front(cb_t0, 1);
            add_tiles_init(cb_t0, cb_in3);
            tile_regs_acquire();
            add_tiles(cb_t0, cb_in3, 0, 0, 0);
            tile_regs_commit();
            tile_regs_wait();
            cb_reserve_back(cb_t1, 1);
            pack_tile(0, cb_t1);
            cb_push_back(cb_t1, 1);
            tile_regs_release();
            cb_pop_front(cb_t0, 1);

            cb_wait_front(cb_t1, 1);
            add_tiles_init(cb_t1, cb_in4);
            tile_regs_acquire();
            add_tiles(cb_t1, cb_in4, 0, 0, 0);
            if constexpr (has_hh == 0) {
                sigmoid_tile_init();
                sigmoid_tile(0);
            }
            tile_regs_commit();
            tile_regs_wait();
            cb_reserve_back(cb_t0, 1);
            pack_tile(0, cb_t0);
            cb_push_back(cb_t0, 1);
            tile_regs_release();
            cb_pop_front(cb_t1, 1);

            if constexpr (has_hh != 0) {
                cb_wait_front(cb_t0, 1);
                add_tiles_init(cb_t0, cb_in2);
                tile_regs_acquire();
                add_tiles(cb_t0, cb_in2, 0, 0, 0);
                sigmoid_tile_init();
                sigmoid_tile(0);
                tile_regs_commit();
                tile_regs_wait();
                cb_reserve_back(cb_t1, 1);
                pack_tile(0, cb_t1);
                cb_push_back(cb_t1, 1);
                tile_regs_release();
                cb_pop_front(cb_t0, 1);
            } else {
                cb_wait_front(cb_t0, 1);
                copy_tile_init(cb_t0);
                tile_regs_acquire();
                copy_tile(cb_t0, 0, 0);
                tile_regs_commit();
                tile_regs_wait();
                cb_reserve_back(cb_t1, 1);
                pack_tile(0, cb_t1);
                cb_push_back(cb_t1, 1);
                tile_regs_release();
                cb_pop_front(cb_t0, 1);
            }

            add_tiles_init(cb_in0, cb_in1);
            tile_regs_acquire();
            add_tiles(cb_in0, cb_in1, 1, 1, 0);
            tile_regs_commit();
            tile_regs_wait();
            cb_reserve_back(cb_t0, 1);
            pack_tile(0, cb_t0);
            cb_push_back(cb_t0, 1);
            tile_regs_release();

            cb_wait_front(cb_t0, 1);
            add_tiles_init(cb_t0, cb_in3);
            tile_regs_acquire();
            add_tiles(cb_t0, cb_in3, 0, 1, 0);
            tile_regs_commit();
            tile_regs_wait();
            cb_reserve_back(cb_t2, 1);
            pack_tile(0, cb_t2);
            cb_push_back(cb_t2, 1);
            tile_regs_release();
            cb_pop_front(cb_t0, 1);

            cb_wait_front(cb_t2, 1);
            add_tiles_init(cb_t2, cb_in4);
            tile_regs_acquire();
            add_tiles(cb_t2, cb_in4, 0, 1, 0);
            if constexpr (has_hh == 0) {
                sigmoid_tile_init();
                sigmoid_tile(0);
            }
            tile_regs_commit();
            tile_regs_wait();
            cb_reserve_back(cb_t0, 1);
            pack_tile(0, cb_t0);
            cb_push_back(cb_t0, 1);
            tile_regs_release();
            cb_pop_front(cb_t2, 1);

            if constexpr (has_hh != 0) {
                cb_wait_front(cb_t0, 1);
                add_tiles_init(cb_t0, cb_in2);
                tile_regs_acquire();
                add_tiles(cb_t0, cb_in2, 0, 1, 0);
                sigmoid_tile_init();
                sigmoid_tile(0);
                tile_regs_commit();
                tile_regs_wait();
                cb_reserve_back(cb_t2, 1);
                pack_tile(0, cb_t2);
                cb_push_back(cb_t2, 1);
                tile_regs_release();
                cb_pop_front(cb_t0, 1);
            } else {
                cb_wait_front(cb_t0, 1);
                copy_tile_init(cb_t0);
                tile_regs_acquire();
                copy_tile(cb_t0, 0, 0);
                tile_regs_commit();
                tile_regs_wait();
                cb_reserve_back(cb_t2, 1);
                pack_tile(0, cb_t2);
                cb_push_back(cb_t2, 1);
                tile_regs_release();
                cb_pop_front(cb_t0, 1);
            }

            add_tiles_init(cb_in0, cb_in1);
            tile_regs_acquire();
            add_tiles(cb_in0, cb_in1, 2, 2, 0);
            tile_regs_commit();
            tile_regs_wait();
            cb_reserve_back(cb_t0, 1);
            pack_tile(0, cb_t0);
            cb_push_back(cb_t0, 1);
            tile_regs_release();

            cb_wait_front(cb_t0, 1);
            add_tiles_init(cb_t0, cb_in3);
            tile_regs_acquire();
            add_tiles(cb_t0, cb_in3, 0, 2, 0);
            tile_regs_commit();
            tile_regs_wait();
            cb_reserve_back(cb_t3, 1);
            pack_tile(0, cb_t3);
            cb_push_back(cb_t3, 1);
            tile_regs_release();
            cb_pop_front(cb_t0, 1);

            if constexpr (has_hh != 0) {
                add_tiles_init(cb_in4, cb_in2);
                tile_regs_acquire();
                add_tiles(cb_in4, cb_in2, 2, 2, 0);
                tile_regs_commit();
                tile_regs_wait();
                cb_reserve_back(cb_t0, 1);
                pack_tile(0, cb_t0);
                cb_push_back(cb_t0, 1);
                tile_regs_release();

                cb_wait_front(cb_t1, 1);
                cb_wait_front(cb_t0, 1);
                mul_tiles_init(cb_t1, cb_t0);
                tile_regs_acquire();
                mul_tiles(cb_t1, cb_t0, 0, 0, 0);
                tile_regs_commit();
                tile_regs_wait();
                cb_reserve_back(cb_t4, 1);
                pack_tile(0, cb_t4);
                cb_push_back(cb_t4, 1);
                tile_regs_release();
                cb_pop_front(cb_t0, 1);
            } else {
                cb_wait_front(cb_t1, 1);
                mul_tiles_init(cb_t1, cb_in4);
                tile_regs_acquire();
                mul_tiles(cb_t1, cb_in4, 0, 2, 0);
                tile_regs_commit();
                tile_regs_wait();
                cb_reserve_back(cb_t4, 1);
                pack_tile(0, cb_t4);
                cb_push_back(cb_t4, 1);
                tile_regs_release();
            }
            cb_pop_front(cb_t1, 1);

            cb_wait_front(cb_t3, 1);
            cb_wait_front(cb_t4, 1);
            add_tiles_init(cb_t3, cb_t4);
            tile_regs_acquire();
            add_tiles(cb_t3, cb_t4, 0, 0, 0);
            tanh_tile_init();
            tanh_tile(0);
            tile_regs_commit();
            tile_regs_wait();
            cb_reserve_back(cb_t0, 1);
            pack_tile(0, cb_t0);
            cb_push_back(cb_t0, 1);
            tile_regs_release();
            cb_pop_front(cb_t3, 1);
            cb_pop_front(cb_t4, 1);

            cb_wait_front(cb_t2, 1);
            sub_tiles_init(cb_ones, cb_t2);
            tile_regs_acquire();
            sub_tiles(cb_ones, cb_t2, 0, 0, 0);
            tile_regs_commit();
            tile_regs_wait();
            cb_reserve_back(cb_t3, 1);
            pack_tile(0, cb_t3);
            cb_push_back(cb_t3, 1);
            tile_regs_release();

            cb_wait_front(cb_t3, 1);
            cb_wait_front(cb_t0, 1);
            mul_tiles_init(cb_t3, cb_t0);
            tile_regs_acquire();
            mul_tiles(cb_t3, cb_t0, 0, 0, 0);
            tile_regs_commit();
            tile_regs_wait();
            cb_reserve_back(cb_t4, 1);
            pack_tile(0, cb_t4);
            cb_push_back(cb_t4, 1);
            tile_regs_release();
            cb_pop_front(cb_t3, 1);
            cb_pop_front(cb_t0, 1);

            if constexpr (has_hh != 0) {
                mul_tiles_init(cb_t2, cb_in5);
                tile_regs_acquire();
                mul_tiles(cb_t2, cb_in5, 0, 0, 0);
                tile_regs_commit();
                tile_regs_wait();
                cb_reserve_back(cb_t0, 1);
                pack_tile(0, cb_t0);
                cb_push_back(cb_t0, 1);
                tile_regs_release();

                cb_wait_front(cb_t4, 1);
                cb_wait_front(cb_t0, 1);
                add_tiles_init(cb_t4, cb_t0);
                tile_regs_acquire();
                add_tiles(cb_t4, cb_t0, 0, 0, 0);
                tile_regs_commit();
                tile_regs_wait();
                cb_reserve_back(cb_out, 1);
                pack_tile(0, cb_out);
                cb_push_back(cb_out, 1);
                tile_regs_release();
                cb_pop_front(cb_t4, 1);
                cb_pop_front(cb_t0, 1);
                cb_pop_front(cb_in2, 3);
                cb_pop_front(cb_in5, 1);
            } else {
                cb_wait_front(cb_t4, 1);
                copy_tile_init(cb_t4);
                tile_regs_acquire();
                copy_tile(cb_t4, 0, 0);
                tile_regs_commit();
                tile_regs_wait();
                cb_reserve_back(cb_out, 1);
                pack_tile(0, cb_out);
                cb_push_back(cb_out, 1);
                tile_regs_release();
                cb_pop_front(cb_t4, 1);
            }
            cb_pop_front(cb_t2, 1);
            cb_pop_front(cb_in0, 3);
            cb_pop_front(cb_in1, 3);
            cb_pop_front(cb_in3, 3);
            cb_pop_front(cb_in4, 3);
        }
    } else if constexpr (op_mode == 2) {
        binary_op_init_common(cb_in0, cb_in1, cb_out);
        for (uint32_t t = 0; t < n_tiles; ++t) {
            cb_wait_front(cb_in0, 1);
            cb_wait_front(cb_in1, 1);
            cb_wait_front(cb_in2, 1);
            mul_tiles_init(cb_in0, cb_in1);
            tile_regs_acquire();
            mul_tiles(cb_in0, cb_in1, 0, 0, 0);
            tile_regs_commit();
            tile_regs_wait();
            cb_reserve_back(cb_t0, 1);
            pack_tile(0, cb_t0);
            cb_push_back(cb_t0, 1);
            tile_regs_release();
            cb_pop_front(cb_in0, 1);
            cb_pop_front(cb_in1, 1);

            cb_wait_front(cb_t0, 1);
            mul_tiles_init(cb_t0, cb_in2);
            tile_regs_acquire();
            mul_tiles(cb_t0, cb_in2, 0, 0, 0);
            tile_regs_commit();
            tile_regs_wait();
            cb_reserve_back(cb_out, 1);
            pack_tile(0, cb_out);
            cb_push_back(cb_out, 1);
            tile_regs_release();
            cb_pop_front(cb_t0, 1);
            cb_pop_front(cb_in2, 1);
        }
    } else {
        mm_init(cb_in0, cb_in1, cb_out);
        if constexpr (apply_softcap != 0) {
            cb_wait_front(cb_sc_inv, 1);
            cb_wait_front(cb_sc_val, 1);
        }
        for (uint32_t t = 0; t < n_tiles; ++t) {
            mm_init_short(cb_in0, cb_in1, true);
            tile_regs_acquire();
            for (uint32_t k = 0; k < kt; ++k) {
                cb_wait_front(cb_in0, 1);
                cb_wait_front(cb_in1, 1);
                matmul_tiles(cb_in0, cb_in1, 0, 0, 0, true);
                cb_pop_front(cb_in0, 1);
                cb_pop_front(cb_in1, 1);
            }
            tile_regs_commit();
            tile_regs_wait();
            if constexpr (apply_softcap != 0) {
                cb_reserve_back(cb_t0, 1);
                pack_tile(0, cb_t0);
                cb_push_back(cb_t0, 1);
                tile_regs_release();

                cb_wait_front(cb_t0, 1);
                mul_tiles_init(cb_t0, cb_sc_inv);
                tile_regs_acquire();
                mul_tiles(cb_t0, cb_sc_inv, 0, 0, 0);
                tanh_tile_init();
                tanh_tile(0);
                tile_regs_commit();
                tile_regs_wait();
                cb_reserve_back(cb_t1, 1);
                pack_tile(0, cb_t1);
                cb_push_back(cb_t1, 1);
                tile_regs_release();
                cb_pop_front(cb_t0, 1);

                cb_wait_front(cb_t1, 1);
                mul_tiles_init(cb_t1, cb_sc_val);
                tile_regs_acquire();
                mul_tiles(cb_t1, cb_sc_val, 0, 0, 0);
                tile_regs_commit();
                tile_regs_wait();
                cb_reserve_back(cb_out, 1);
                pack_tile(0, cb_out);
                cb_push_back(cb_out, 1);
                tile_regs_release();
                cb_pop_front(cb_t1, 1);
            } else {
                cb_reserve_back(cb_out, 1);
                pack_tile(0, cb_out);
                cb_push_back(cb_out, 1);
                tile_regs_release();
            }
        }
    }
}
}
