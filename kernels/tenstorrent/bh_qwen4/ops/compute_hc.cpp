#include <cstdint>
#include "api/compute/compute_kernel_api.h"
#include "api/compute/tile_move_copy.h"
#include "api/compute/matmul.h"
#include "api/compute/eltwise_binary.h"
#include "api/compute/eltwise_binary_sfpu.h"
#include "api/compute/bcast.h"
#include "api/compute/reduce.h"
#include "api/compute/eltwise_unary/sqrt.h"
#include "api/compute/eltwise_unary/rsqrt.h"
#include "api/compute/eltwise_unary/recip.h"
#include "api/compute/eltwise_unary/exp.h"
#include "api/compute/eltwise_unary/activations.h"
#include "api/compute/eltwise_unary/binop_with_scalar.h"
#include "api/compute/pack.h"
#include "api/compute/compute_kernel_hw_startup.h"

template <uint32_t COND, uint32_t IDX>
static constexpr uint32_t opt_ct_arg() {
    if constexpr (COND != 0u) {
        return get_compile_time_arg_val((COND - COND) + IDX);
    } else {
        return 0u;
    }
}

template <uint32_t OP_MODE, uint32_t PLE_MODE>
static inline void run_hc_compute() {
    if constexpr (OP_MODE == 0u) {
        constexpr uint32_t n_tiles = get_compile_time_arg_val((OP_MODE - 0u) + 2u);
        constexpr uint32_t rms_eps_bits = get_compile_time_arg_val((OP_MODE - 0u) + 3u);
        uint32_t num_work = get_arg_val<uint32_t>(0);

        constexpr tt::CBIndex cb_x = tt::CBIndex::c_0;
        constexpr tt::CBIndex cb_w = tt::CBIndex::c_1;
        constexpr tt::CBIndex cb_scaler = tt::CBIndex::c_2;
        constexpr tt::CBIndex cb_out = tt::CBIndex::c_16;
        constexpr tt::CBIndex cb_acc = tt::CBIndex::c_24;
        constexpr tt::CBIndex cb_inv = tt::CBIndex::c_25;
        constexpr tt::CBIndex cb_tmp = tt::CBIndex::c_26;

        compute_kernel_hw_startup<SrcOrder::Regular>(cb_x, cb_w, cb_tmp);
        cb_wait_front(cb_scaler, 1);

        for (uint32_t w = 0; w < num_work; ++w) {
            cb_wait_front(cb_x, n_tiles);
            for (uint32_t ti = 0u; ti < n_tiles; ti += 4u) {
                uint32_t cur = (ti + 4u <= n_tiles) ? 4u : (n_tiles - ti);
                mul_init(cb_x, cb_x);
                tile_regs_acquire();
                for (uint32_t j = 0u; j < cur; ++j) {
                    mul_tiles(cb_x, cb_x, ti + j, ti + j, j);
                }
                if (cur > 1u) {
                    add_binary_tile_init();
                    if (cur == 4u) {
                        add_binary_tile(0u, 1u, 0u);
                        add_binary_tile(2u, 3u, 2u);
                        add_binary_tile(0u, 2u, 0u);
                    } else if (cur == 3u) {
                        add_binary_tile(0u, 1u, 0u);
                        add_binary_tile(0u, 2u, 0u);
                    } else {
                        add_binary_tile(0u, 1u, 0u);
                    }
                }
                tile_regs_commit();
                tile_regs_wait();
                if (ti == 0u) {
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
                    add_init(cb_acc, cb_tmp);
                    tile_regs_acquire();
                    add_tiles(cb_acc, cb_tmp, 0, 0, 0);
                    tile_regs_commit();
                    tile_regs_wait();
                    cb_pop_front(cb_acc, 1);
                    cb_pop_front(cb_tmp, 1);
                    cb_reserve_back(cb_acc, 1);
                    pack_tile(0, cb_acc);
                    cb_push_back(cb_acc, 1);
                    tile_regs_release();
                }
            }

            cb_wait_front(cb_acc, 1);
            reduce_init<PoolType::SUM, ReduceDim::REDUCE_ROW>(cb_acc, cb_scaler, cb_inv);
            tile_regs_acquire();
            reduce_tile<PoolType::SUM, ReduceDim::REDUCE_ROW>(cb_acc, cb_scaler, 0, 0, 0);
            binop_with_scalar_tile_init();
            add_unary_tile(0, rms_eps_bits);
            rsqrt_tile_init();
            rsqrt_tile(0);
            tile_regs_commit();
            tile_regs_wait();
            cb_pop_front(cb_acc, 1);
            cb_reserve_back(cb_inv, 1);
            pack_tile(0, cb_inv);
            cb_push_back(cb_inv, 1);
            tile_regs_release();
            reduce_uninit();

            cb_wait_front(cb_inv, 1);
            for (uint32_t ti = 0u; ti < n_tiles; ti += 8u) {
                uint32_t cur = (ti + 8u <= n_tiles) ? 8u : (n_tiles - ti);
                mul_bcast_cols_init(cb_x, cb_inv);
                tile_regs_acquire();
                for (uint32_t j = 0u; j < cur; ++j) {
                    mul_tiles_bcast_cols(cb_x, cb_inv, ti + j, 0, j);
                }
                tile_regs_commit();
                tile_regs_wait();
                cb_reserve_back(cb_tmp, cur);
                for (uint32_t j = 0u; j < cur; ++j) {
                    pack_tile(j, cb_tmp);
                }
                cb_push_back(cb_tmp, cur);
                tile_regs_release();

                cb_wait_front(cb_tmp, cur);
                cb_wait_front(cb_w, cur);
                mul_init(cb_tmp, cb_w);
                tile_regs_acquire();
                for (uint32_t j = 0u; j < cur; ++j) {
                    mul_tiles(cb_tmp, cb_w, j, j, j);
                }
                tile_regs_commit();
                tile_regs_wait();
                cb_pop_front(cb_tmp, cur);
                cb_pop_front(cb_w, cur);
                pack_reconfig_data_format(cb_out);
                cb_reserve_back(cb_out, cur);
                for (uint32_t j = 0u; j < cur; ++j) {
                    pack_tile(j, cb_out);
                }
                cb_push_back(cb_out, cur);
                pack_reconfig_data_format(cb_tmp);
                tile_regs_release();
            }
            cb_pop_front(cb_inv, 1);
            cb_pop_front(cb_x, n_tiles);
        }
    } else if constexpr (OP_MODE == 1u) {
        uint32_t num_tm = get_arg_val<uint32_t>(0);
        constexpr tt::CBIndex cb_in = tt::CBIndex::c_0;
        constexpr tt::CBIndex cb_out = tt::CBIndex::c_16;
        compute_kernel_hw_startup<SrcOrder::Reverse>(cb_in, cb_in, cb_out);
        for (uint32_t tm = 0; tm < num_tm; ++tm) {
            for (uint32_t ti = 0; ti < 9u; ++ti) {
                cb_wait_front(cb_in, 1);
                copy_init(cb_in);
                tile_regs_acquire();
                copy_tile(cb_in, 0, 0);
                binop_with_scalar_tile_init();
                mul_unary_tile(0, 0x3E800000u);
                if (ti < 8u) {
                    silu_tile_init();
                    silu_tile(0);
                } else {
                    sigmoid_tile_init();
                    sigmoid_tile(0);
                    binop_with_scalar_tile_init();
                    mul_unary_tile(0, 0x40000000u);
                }
                tile_regs_commit();
                tile_regs_wait();
                cb_pop_front(cb_in, 1);
                cb_reserve_back(cb_out, 1);
                pack_tile(0, cb_out);
                cb_push_back(cb_out, 1);
                tile_regs_release();
            }
        }
    } else if constexpr (OP_MODE == 2u) {
        constexpr uint32_t n_streams = get_compile_time_arg_val((OP_MODE - 2u) + 1u);
        constexpr uint32_t inv_m_bits = get_compile_time_arg_val((OP_MODE - 2u) + 3u);
        uint32_t num_work = get_arg_val<uint32_t>(0);

        constexpr tt::CBIndex cb_norm = tt::CBIndex::c_0;
        constexpr tt::CBIndex cb_mix = tt::CBIndex::c_1;
        constexpr tt::CBIndex cb_out = tt::CBIndex::c_16;
        constexpr tt::CBIndex cb_tmp = tt::CBIndex::c_24;
        constexpr tt::CBIndex cb_acc = tt::CBIndex::c_25;

        compute_kernel_hw_startup<SrcOrder::Reverse>(cb_norm, cb_mix, cb_out);
        for (uint32_t w = 0; w < num_work; ++w) {
            for (uint32_t r = 0; r < n_streams; ++r) {
                cb_wait_front(cb_norm, 1);
                cb_wait_front(cb_mix, 1);
                copy_init(cb_mix);
                tile_regs_acquire();
                copy_tile(cb_mix, 0, 0);
                sigmoid_tile_init();
                sigmoid_tile(0);
                tile_regs_commit();
                tile_regs_wait();
                cb_pop_front(cb_mix, 1);
                cb_reserve_back(cb_tmp, 1);
                pack_tile(0, cb_tmp);
                cb_push_back(cb_tmp, 1);
                tile_regs_release();

                cb_wait_front(cb_tmp, 1);
                mul_init(cb_norm, cb_tmp);
                tile_regs_acquire();
                mul_tiles(cb_norm, cb_tmp, 0, 0, 0);
                if (n_streams == 1u) {
                    binop_with_scalar_tile_init();
                    mul_unary_tile(0, inv_m_bits);
                }
                tile_regs_commit();
                tile_regs_wait();
                cb_pop_front(cb_norm, 1);
                cb_pop_front(cb_tmp, 1);
                if (n_streams == 1u) {
                    cb_reserve_back(cb_out, 1);
                    pack_tile(0, cb_out);
                    cb_push_back(cb_out, 1);
                    tile_regs_release();
                } else if (r == 0u) {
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
                    add_init(cb_acc, cb_tmp);
                    tile_regs_acquire();
                    add_tiles(cb_acc, cb_tmp, 0, 0, 0);
                    if (r + 1u == n_streams) {
                        binop_with_scalar_tile_init();
                        mul_unary_tile(0, inv_m_bits);
                    }
                    tile_regs_commit();
                    tile_regs_wait();
                    cb_pop_front(cb_acc, 1);
                    cb_pop_front(cb_tmp, 1);
                    if (r + 1u == n_streams) {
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
        }
    } else if constexpr (OP_MODE == 3u) {
        constexpr uint32_t n_streams = get_compile_time_arg_val((OP_MODE - 3u) + 1u);
        uint32_t num_work = get_arg_val<uint32_t>(0);

        constexpr tt::CBIndex cb_st = tt::CBIndex::c_0;
        constexpr tt::CBIndex cb_dt = tt::CBIndex::c_1;
        constexpr tt::CBIndex cb_gc = tt::CBIndex::c_2;
        constexpr tt::CBIndex cb_out = tt::CBIndex::c_16;
        constexpr tt::CBIndex cb_tmp = tt::CBIndex::c_24;

        compute_kernel_hw_startup<SrcOrder::Regular>(cb_dt, cb_gc, cb_out);
        for (uint32_t w = 0; w < num_work; ++w) {
            cb_wait_front(cb_dt, 1);
            cb_wait_front(cb_gc, n_streams);
            reconfig_data_format<SrcOrder::Regular>(cb_dt, cb_gc);
            mul_bcast_cols_init(cb_dt, cb_gc);
            tile_regs_acquire();
            for (uint32_t r = 0u; r < n_streams; ++r) {
                mul_tiles_bcast_cols(cb_dt, cb_gc, 0, r, r);
            }
            tile_regs_commit();
            tile_regs_wait();
            cb_pop_front(cb_dt, 1);
            cb_pop_front(cb_gc, n_streams);
            cb_reserve_back(cb_tmp, n_streams);
            for (uint32_t r = 0u; r < n_streams; ++r) {
                pack_tile(r, cb_tmp);
            }
            cb_push_back(cb_tmp, n_streams);
            tile_regs_release();

            cb_wait_front(cb_st, n_streams);
            cb_wait_front(cb_tmp, n_streams);
            reconfig_data_format<SrcOrder::Regular>(cb_st, cb_tmp);
            add_init(cb_st, cb_tmp);
            tile_regs_acquire();
            for (uint32_t r = 0u; r < n_streams; ++r) {
                add_tiles(cb_st, cb_tmp, r, r, r);
            }
            tile_regs_commit();
            tile_regs_wait();
            cb_pop_front(cb_st, n_streams);
            cb_pop_front(cb_tmp, n_streams);
            cb_reserve_back(cb_out, n_streams);
            for (uint32_t r = 0u; r < n_streams; ++r) {
                pack_tile(r, cb_out);
            }
            cb_push_back(cb_out, n_streams);
            tile_regs_release();
        }
    } else if constexpr (OP_MODE == 4u) {
        constexpr uint32_t n_streams = get_compile_time_arg_val((OP_MODE - 4u) + 1u);
        uint32_t num_tm = get_arg_val<uint32_t>(0);

        constexpr tt::CBIndex cb_gsig_in = tt::CBIndex::c_0;
        constexpr tt::CBIndex cb_moe = tt::CBIndex::c_3;
        constexpr tt::CBIndex cb_sh = tt::CBIndex::c_4;
        constexpr tt::CBIndex cb_gc = tt::CBIndex::c_5;
        constexpr tt::CBIndex cb_st = tt::CBIndex::c_6;
        constexpr tt::CBIndex cb_out = tt::CBIndex::c_16;
        constexpr tt::CBIndex cb_gsig = tt::CBIndex::c_25;
        constexpr tt::CBIndex cb_tmp = tt::CBIndex::c_26;
        constexpr tt::CBIndex cb_delta = tt::CBIndex::c_27;

        compute_kernel_hw_startup<SrcOrder::Reverse>(cb_moe, cb_sh, cb_out);

        for (uint32_t tm = 0u; tm < num_tm; ++tm) {
            cb_wait_front(cb_gsig_in, 1);
            copy_init(cb_gsig_in);
            tile_regs_acquire();
            copy_tile(cb_gsig_in, 0, 0);
            sigmoid_tile_init();
            sigmoid_tile(0);
            tile_regs_commit();
            tile_regs_wait();
            cb_pop_front(cb_gsig_in, 1);
            cb_reserve_back(cb_gsig, 1);
            pack_tile(0, cb_gsig);
            cb_push_back(cb_gsig, 1);
            tile_regs_release();

            cb_wait_front(cb_gsig, 1);
            cb_wait_front(cb_sh, 1);
            mul_bcast_cols_init(cb_sh, cb_gsig);
            tile_regs_acquire();
            mul_tiles_bcast_cols(cb_sh, cb_gsig, 0, 0, 0);
            tile_regs_commit();
            tile_regs_wait();
            cb_pop_front(cb_sh, 1);
            cb_pop_front(cb_gsig, 1);
            cb_reserve_back(cb_tmp, 1);
            pack_tile(0, cb_tmp);
            cb_push_back(cb_tmp, 1);
            tile_regs_release();

            cb_wait_front(cb_moe, 1);
            cb_wait_front(cb_tmp, 1);
            add_init(cb_moe, cb_tmp);
            tile_regs_acquire();
            add_tiles(cb_moe, cb_tmp, 0, 0, 0);
            tile_regs_commit();
            tile_regs_wait();
            cb_pop_front(cb_moe, 1);
            cb_pop_front(cb_tmp, 1);
            cb_reserve_back(cb_delta, 1);
            pack_tile(0, cb_delta);
            cb_push_back(cb_delta, 1);
            tile_regs_release();

            cb_wait_front(cb_delta, 1);
            cb_wait_front(cb_gc, n_streams);
            mul_bcast_cols_init(cb_delta, cb_gc);
            tile_regs_acquire();
            for (uint32_t r = 0u; r < n_streams; ++r) {
                mul_tiles_bcast_cols(cb_delta, cb_gc, 0, r, r);
            }
            tile_regs_commit();
            tile_regs_wait();
            cb_pop_front(cb_delta, 1);
            cb_pop_front(cb_gc, n_streams);
            cb_reserve_back(cb_tmp, n_streams);
            for (uint32_t r = 0u; r < n_streams; ++r) {
                pack_tile(r, cb_tmp);
            }
            cb_push_back(cb_tmp, n_streams);
            tile_regs_release();

            cb_wait_front(cb_st, n_streams);
            cb_wait_front(cb_tmp, n_streams);
            add_init(cb_st, cb_tmp);
            tile_regs_acquire();
            for (uint32_t r = 0u; r < n_streams; ++r) {
                add_tiles(cb_st, cb_tmp, r, r, r);
            }
            tile_regs_commit();
            tile_regs_wait();
            cb_pop_front(cb_st, n_streams);
            cb_pop_front(cb_tmp, n_streams);
            cb_reserve_back(cb_out, n_streams);
            for (uint32_t r = 0u; r < n_streams; ++r) {
                pack_tile(r, cb_out);
            }
            cb_push_back(cb_out, n_streams);
            tile_regs_release();
        }
    } else if constexpr (OP_MODE == 5u) {
        if constexpr (PLE_MODE == 0u) {
            constexpr uint32_t n_tiles = get_compile_time_arg_val((OP_MODE - 5u) + (PLE_MODE - 0u) + 3u);
            uint32_t num_work = get_arg_val<uint32_t>(0);

            constexpr tt::CBIndex cb_k = tt::CBIndex::c_0;
            constexpr tt::CBIndex cb_q = tt::CBIndex::c_1;
            constexpr tt::CBIndex cb_ones = tt::CBIndex::c_2;
            constexpr tt::CBIndex cb_g = tt::CBIndex::c_3;
            constexpr tt::CBIndex cb_v = tt::CBIndex::c_4;
            constexpr tt::CBIndex cb_out = tt::CBIndex::c_16;
            constexpr tt::CBIndex cb_dot_fb = tt::CBIndex::c_17;
            constexpr tt::CBIndex cb_acc = tt::CBIndex::c_24;
            constexpr tt::CBIndex cb_tmp = tt::CBIndex::c_25;
            constexpr tt::CBIndex cb_red = tt::CBIndex::c_26;

            compute_kernel_hw_startup<SrcOrder::Reverse>(cb_k, cb_q, cb_out);
            cb_wait_front(cb_ones, 1);

            for (uint32_t w = 0; w < num_work; ++w) {
                for (uint32_t ti = 0; ti < n_tiles; ++ti) {
                    cb_wait_front(cb_k, 1);
                    cb_wait_front(cb_q, 1);
                    mul_init(cb_k, cb_q);
                    tile_regs_acquire();
                    mul_tiles(cb_k, cb_q, 0, 0, 0);
                    tile_regs_commit();
                    tile_regs_wait();
                    cb_pop_front(cb_k, 1);
                    cb_pop_front(cb_q, 1);
                    cb_reserve_back(cb_tmp, 1);
                    pack_tile(0, cb_tmp);
                    cb_push_back(cb_tmp, 1);
                    tile_regs_release();

                    cb_wait_front(cb_tmp, 1);
                    reduce_init<PoolType::SUM, ReduceDim::REDUCE_ROW>(cb_tmp, cb_ones, cb_red);
                    tile_regs_acquire();
                    reduce_tile<PoolType::SUM, ReduceDim::REDUCE_ROW>(cb_tmp, cb_ones, 0, 0, 0);
                    tile_regs_commit();
                    tile_regs_wait();
                    if (ti == 0u) {
                        cb_reserve_back(cb_acc, 1);
                        pack_tile(0, cb_acc);
                        cb_push_back(cb_acc, 1);
                    } else {
                        cb_reserve_back(cb_red, 1);
                        pack_tile(0, cb_red);
                        cb_push_back(cb_red, 1);
                    }
                    tile_regs_release();
                    reduce_uninit();
                    cb_pop_front(cb_tmp, 1);

                    if (ti > 0u) {
                        cb_wait_front(cb_acc, 1);
                        cb_wait_front(cb_red, 1);
                        add_init(cb_acc, cb_red);
                        tile_regs_acquire();
                        add_tiles(cb_acc, cb_red, 0, 0, 0);
                        tile_regs_commit();
                        tile_regs_wait();
                        cb_pop_front(cb_acc, 1);
                        cb_pop_front(cb_red, 1);
                        cb_reserve_back(cb_acc, 1);
                        pack_tile(0, cb_acc);
                        cb_push_back(cb_acc, 1);
                        tile_regs_release();
                    }
                }
                cb_wait_front(cb_acc, 1);
                copy_init(cb_acc);
                tile_regs_acquire();
                copy_tile(cb_acc, 0, 0);
                tile_regs_commit();
                tile_regs_wait();
                cb_pop_front(cb_acc, 1);
                cb_reserve_back(cb_dot_fb, 1);
                pack_tile(0, cb_dot_fb);
                cb_push_back(cb_dot_fb, 1);
                tile_regs_release();

                cb_wait_front(cb_g, 1);
                for (uint32_t ti = 0; ti < n_tiles; ++ti) {
                    cb_wait_front(cb_v, 1);
                    mul_bcast_cols_init(cb_v, cb_g);
                    tile_regs_acquire();
                    mul_tiles_bcast_cols(cb_v, cb_g, 0, 0, 0);
                    tile_regs_commit();
                    tile_regs_wait();
                    cb_pop_front(cb_v, 1);
                    cb_reserve_back(cb_out, 1);
                    pack_tile(0, cb_out);
                    cb_push_back(cb_out, 1);
                    tile_regs_release();
                }
                cb_pop_front(cb_g, 1);
            }
        } else if constexpr (PLE_MODE == 1u || PLE_MODE == 3u) {
            uint32_t num_td = get_arg_val<uint32_t>(0);
            uint32_t mt_rt = get_arg_val<uint32_t>(1);

            constexpr tt::CBIndex cb_tap = tt::CBIndex::c_0;
            constexpr tt::CBIndex cb_cw = tt::CBIndex::c_1;
            constexpr tt::CBIndex cb_gv = tt::CBIndex::c_2;
            constexpr tt::CBIndex cb_st = tt::CBIndex::c_3;
            constexpr tt::CBIndex cb_shift = tt::CBIndex::c_6;
            constexpr tt::CBIndex cb_prev0 = tt::CBIndex::c_7;
            constexpr tt::CBIndex cb_out = tt::CBIndex::c_16;
            constexpr tt::CBIndex cb_acc = tt::CBIndex::c_24;
            constexpr tt::CBIndex cb_tmp = tt::CBIndex::c_25;
            constexpr tt::CBIndex cb_prev_self = tt::CBIndex::c_26;

            if constexpr (PLE_MODE == 3u) {
                compute_kernel_hw_startup<SrcOrder::Reverse>(cb_shift, cb_tap, cb_out);
                cb_wait_front(cb_shift, 7);
                for (uint32_t ti = 0; ti < num_td; ++ti) {
                    cb_wait_front(cb_cw, 4);
                    for (uint32_t tm = 0; tm < mt_rt; ++tm) {
                        tt::CBIndex p_cb = (tm == 0u) ? cb_prev0 : cb_prev_self;
                        cb_wait_front(p_cb, 1);
                        cb_wait_front(cb_tap, 1);
                        matmul_init(cb_shift, cb_tap);
                        tile_regs_acquire();
                        matmul_tiles(cb_shift, cb_tap, 0, 0, 0);
                        matmul_tiles(cb_shift, p_cb, 3, 0, 0);
                        matmul_tiles(cb_shift, cb_tap, 1, 0, 1);
                        matmul_tiles(cb_shift, p_cb, 4, 0, 1);
                        matmul_tiles(cb_shift, cb_tap, 2, 0, 2);
                        matmul_tiles(cb_shift, p_cb, 5, 0, 2);
                        matmul_tiles(cb_shift, cb_tap, 6, 0, 3);
                        tile_regs_commit();
                        tile_regs_wait();
                        cb_pop_front(p_cb, 1);
                        cb_pop_front(cb_tap, 1);
                        cb_reserve_back(cb_tmp, 4);
                        for (uint32_t tap = 0u; tap < 4u; ++tap) {
                            pack_tile(tap, cb_tmp);
                        }
                        cb_push_back(cb_tmp, 4);
                        if (tm + 1u < mt_rt) {
                            cb_reserve_back(cb_prev_self, 1);
                            pack_tile(3u, cb_prev_self);
                            cb_push_back(cb_prev_self, 1);
                        }
                        tile_regs_release();

                        cb_wait_front(cb_tmp, 4);
                        mul_init(cb_tmp, cb_cw);
                        tile_regs_acquire();
                        for (uint32_t tap = 0u; tap < 4u; ++tap) {
                            mul_tiles(cb_tmp, cb_cw, tap, tap, tap);
                        }
                        add_binary_tile_init();
                        add_binary_tile(0u, 2u, 0u);
                        add_binary_tile(1u, 3u, 1u);
                        add_binary_tile(0u, 1u, 0u);
                        silu_tile_init();
                        silu_tile(0u);
                        tile_regs_commit();
                        tile_regs_wait();
                        cb_pop_front(cb_tmp, 4);
                        cb_reserve_back(cb_acc, 1);
                        pack_tile(0u, cb_acc);
                        cb_push_back(cb_acc, 1);
                        tile_regs_release();

                        cb_wait_front(cb_acc, 1);
                        cb_wait_front(cb_gv, 1);
                        add_init(cb_acc, cb_gv);
                        tile_regs_acquire();
                        add_tiles(cb_acc, cb_gv, 0, 0, 0);
                        tile_regs_commit();
                        tile_regs_wait();
                        cb_pop_front(cb_acc, 1);
                        cb_pop_front(cb_gv, 1);
                        cb_reserve_back(cb_tmp, 1);
                        pack_tile(0, cb_tmp);
                        cb_push_back(cb_tmp, 1);
                        tile_regs_release();

                        cb_wait_front(cb_tmp, 1);
                        cb_wait_front(cb_st, 1);
                        add_init(cb_st, cb_tmp);
                        tile_regs_acquire();
                        add_tiles(cb_st, cb_tmp, 0, 0, 0);
                        tile_regs_commit();
                        tile_regs_wait();
                        cb_pop_front(cb_st, 1);
                        cb_pop_front(cb_tmp, 1);
                        cb_reserve_back(cb_out, 1);
                        pack_tile(0, cb_out);
                        cb_push_back(cb_out, 1);
                        tile_regs_release();
                    }
                    cb_pop_front(cb_cw, 4);
                }
                cb_pop_front(cb_shift, 7);
                return;
            }

            compute_kernel_hw_startup<SrcOrder::Reverse>(cb_tap, cb_cw, cb_out);
            for (uint32_t ti = 0; ti < num_td; ++ti) {
                cb_wait_front(cb_cw, 4);
                for (uint32_t tm = 0; tm < mt_rt; ++tm) {
                    cb_wait_front(cb_tap, 4);
                    mul_init(cb_tap, cb_cw);
                    tile_regs_acquire();
                    for (uint32_t tap = 0u; tap < 4u; ++tap) {
                        mul_tiles(cb_tap, cb_cw, tap, tap, tap);
                    }
                    add_binary_tile_init();
                    add_binary_tile(0u, 2u, 0u);
                    add_binary_tile(1u, 3u, 1u);
                    add_binary_tile(0u, 1u, 0u);
                    silu_tile_init();
                    silu_tile(0u);
                    tile_regs_commit();
                    tile_regs_wait();
                    cb_pop_front(cb_tap, 4);
                    cb_reserve_back(cb_acc, 1);
                    pack_tile(0u, cb_acc);
                    cb_push_back(cb_acc, 1);
                    tile_regs_release();

                    cb_wait_front(cb_acc, 1);
                    cb_wait_front(cb_gv, 1);
                    add_init(cb_acc, cb_gv);
                    tile_regs_acquire();
                    add_tiles(cb_acc, cb_gv, 0, 0, 0);
                    tile_regs_commit();
                    tile_regs_wait();
                    cb_pop_front(cb_acc, 1);
                    cb_pop_front(cb_gv, 1);
                    cb_reserve_back(cb_tmp, 1);
                    pack_tile(0, cb_tmp);
                    cb_push_back(cb_tmp, 1);
                    tile_regs_release();

                    cb_wait_front(cb_tmp, 1);
                    cb_wait_front(cb_st, 1);
                    add_init(cb_st, cb_tmp);
                    tile_regs_acquire();
                    add_tiles(cb_st, cb_tmp, 0, 0, 0);
                    tile_regs_commit();
                    tile_regs_wait();
                    cb_pop_front(cb_st, 1);
                    cb_pop_front(cb_tmp, 1);
                    cb_reserve_back(cb_out, 1);
                    pack_tile(0, cb_out);
                    cb_push_back(cb_out, 1);
                    tile_regs_release();
                }
                cb_pop_front(cb_cw, 4);
            }
        }
    } else if constexpr (OP_MODE == 7u || OP_MODE == 8u) {
        constexpr uint32_t n_tiles = get_compile_time_arg_val((OP_MODE - OP_MODE) + 2u);
        constexpr uint32_t rms_eps_bits = get_compile_time_arg_val((OP_MODE - OP_MODE) + 3u);
        uint32_t num_work = get_arg_val<uint32_t>(0);

        constexpr tt::CBIndex cb_st = tt::CBIndex::c_0;
        constexpr tt::CBIndex cb_in1 = tt::CBIndex::c_1;
        constexpr tt::CBIndex cb_gc = tt::CBIndex::c_2;
        constexpr tt::CBIndex cb_w = tt::CBIndex::c_3;
        constexpr tt::CBIndex cb_scaler = tt::CBIndex::c_4;
        constexpr tt::CBIndex cb_gsig_in = tt::CBIndex::c_6;
        constexpr tt::CBIndex cb_sh = tt::CBIndex::c_7;
        constexpr tt::CBIndex cb_st_out = tt::CBIndex::c_16;
        constexpr tt::CBIndex cb_norm_out = tt::CBIndex::c_17;
        constexpr tt::CBIndex cb_acc = tt::CBIndex::c_24;
        constexpr tt::CBIndex cb_inv = tt::CBIndex::c_25;
        constexpr tt::CBIndex cb_tmp = tt::CBIndex::c_26;
        constexpr tt::CBIndex cb_y = tt::CBIndex::c_27;
        constexpr tt::CBIndex cb_gsig = tt::CBIndex::c_28;
        constexpr tt::CBIndex cb_part = tt::CBIndex::c_29;

        compute_kernel_hw_startup<SrcOrder::Regular>(cb_st, cb_gc, cb_st_out);
        cb_wait_front(cb_scaler, 1);
        cb_wait_front(cb_w, n_tiles);

        for (uint32_t wi = 0u; wi < num_work; ++wi) {
        cb_wait_front(cb_gc, 1);

        if constexpr (OP_MODE == 8u) {
            cb_wait_front(cb_gsig_in, 1);
            reconfig_data_format<SrcOrder::Regular>(cb_gsig_in, cb_gsig_in);
            copy_init(cb_gsig_in);
            tile_regs_acquire();
            copy_tile(cb_gsig_in, 0u, 0u);
            sigmoid_tile_init();
            sigmoid_tile(0u);
            tile_regs_commit();
            tile_regs_wait();
            cb_pop_front(cb_gsig_in, 1);
            cb_reserve_back(cb_gsig, 1);
            pack_tile(0u, cb_gsig);
            cb_push_back(cb_gsig, 1);
            tile_regs_release();
            cb_wait_front(cb_gsig, 1);
        }

        cb_reserve_back(cb_acc, 1);
        for (uint32_t ti = 0u; ti < n_tiles; ti += 8u) {
            uint32_t cur = (ti + 8u <= n_tiles) ? 8u : (n_tiles - ti);
            cb_wait_front(cb_st, cur);
            cb_wait_front(cb_in1, cur);
            if constexpr (OP_MODE == 8u) {
                cb_wait_front(cb_sh, cur);
                reconfig_data_format<SrcOrder::Regular>(cb_sh, cb_gsig);
                mul_bcast_cols_init(cb_sh, cb_gsig);
                tile_regs_acquire();
                for (uint32_t j = 0u; j < cur; ++j) {
                    mul_tiles_bcast_cols(cb_sh, cb_gsig, j, 0u, j);
                }
                tile_regs_commit();
                tile_regs_wait();
                cb_pop_front(cb_sh, cur);
                cb_reserve_back(cb_tmp, cur);
                for (uint32_t j = 0u; j < cur; ++j) {
                    pack_tile(j, cb_tmp);
                }
                cb_push_back(cb_tmp, cur);
                tile_regs_release();

                cb_wait_front(cb_tmp, cur);
                reconfig_data_format<SrcOrder::Regular>(cb_in1, cb_tmp);
                add_init(cb_in1, cb_tmp);
                tile_regs_acquire();
                for (uint32_t j = 0u; j < cur; ++j) {
                    add_tiles(cb_in1, cb_tmp, j, j, j);
                }
                tile_regs_commit();
                tile_regs_wait();
                cb_pop_front(cb_in1, cur);
                cb_pop_front(cb_tmp, cur);
                cb_reserve_back(cb_tmp, cur);
                for (uint32_t j = 0u; j < cur; ++j) {
                    pack_tile(j, cb_tmp);
                }
                cb_push_back(cb_tmp, cur);
                tile_regs_release();

                cb_wait_front(cb_tmp, cur);
                reconfig_data_format<SrcOrder::Regular>(cb_tmp, cb_gc);
                mul_bcast_cols_init(cb_tmp, cb_gc);
                tile_regs_acquire();
                for (uint32_t j = 0u; j < cur; ++j) {
                    mul_tiles_bcast_cols(cb_tmp, cb_gc, j, 0u, j);
                }
                tile_regs_commit();
                tile_regs_wait();
                cb_pop_front(cb_tmp, cur);
                cb_reserve_back(cb_tmp, cur);
                for (uint32_t j = 0u; j < cur; ++j) {
                    pack_tile(j, cb_tmp);
                }
                cb_push_back(cb_tmp, cur);
                tile_regs_release();
            } else {
                reconfig_data_format<SrcOrder::Regular>(cb_in1, cb_gc);
                mul_bcast_cols_init(cb_in1, cb_gc);
                tile_regs_acquire();
                for (uint32_t j = 0u; j < cur; ++j) {
                    mul_tiles_bcast_cols(cb_in1, cb_gc, j, 0u, j);
                }
                tile_regs_commit();
                tile_regs_wait();
                cb_pop_front(cb_in1, cur);
                cb_reserve_back(cb_tmp, cur);
                for (uint32_t j = 0u; j < cur; ++j) {
                    pack_tile(j, cb_tmp);
                }
                cb_push_back(cb_tmp, cur);
                tile_regs_release();
            }

            cb_wait_front(cb_tmp, cur);
            reconfig_data_format<SrcOrder::Regular>(cb_st, cb_tmp);
            add_init(cb_st, cb_tmp);
            tile_regs_acquire();
            for (uint32_t j = 0u; j < cur; ++j) {
                add_tiles(cb_st, cb_tmp, j, j, j);
            }
            tile_regs_commit();
            tile_regs_wait();
            cb_pop_front(cb_st, cur);
            cb_pop_front(cb_tmp, cur);
            cb_reserve_back(cb_st_out, cur);
            cb_reserve_back(cb_y, cur);
            for (uint32_t j = 0u; j < cur; ++j) {
                pack_tile(j, cb_st_out);
                pack_tile(j, cb_y);
            }
            cb_push_back(cb_st_out, cur);
            cb_push_back(cb_y, cur);
            tile_regs_release();

            cb_wait_front(cb_y, ti + cur);
            for (uint32_t sub = 0u; sub < cur; sub += 4u) {
                uint32_t sc = (sub + 4u <= cur) ? 4u : (cur - sub);
                mul_init(cb_y, cb_y);
                tile_regs_acquire();
                for (uint32_t j = 0u; j < sc; ++j) {
                    mul_tiles(cb_y, cb_y, ti + sub + j, ti + sub + j, j);
                }
                if (sc > 1u) {
                    add_binary_tile_init();
                    if (sc == 4u) {
                        add_binary_tile(0u, 1u, 0u);
                        add_binary_tile(2u, 3u, 2u);
                        add_binary_tile(0u, 2u, 0u);
                    } else {
                        for (uint32_t j = 1u; j < sc; ++j) {
                            add_binary_tile(0u, j, 0u);
                        }
                    }
                }
                tile_regs_commit();
                tile_regs_wait();
                bool acc_en = !(ti == 0u && sub == 0u);
                if (acc_en) {
                    pack_reconfig_l1_acc(1);
                }
                pack_tile<true>(0u, cb_acc, 0u);
                if (acc_en) {
                    pack_reconfig_l1_acc(0);
                }
                tile_regs_release();
            }
        }
        cb_push_back(cb_acc, 1);
        cb_pop_front(cb_gc, 1);
        if constexpr (OP_MODE == 8u) {
            cb_pop_front(cb_gsig, 1);
        }

        cb_wait_front(cb_acc, 1);
        reduce_init<PoolType::SUM, ReduceDim::REDUCE_ROW>(cb_acc, cb_scaler, cb_inv);
        tile_regs_acquire();
        reduce_tile<PoolType::SUM, ReduceDim::REDUCE_ROW>(cb_acc, cb_scaler, 0u, 0u, 0u);
        binop_with_scalar_tile_init();
        add_unary_tile(0u, rms_eps_bits);
        rsqrt_tile_init();
        rsqrt_tile(0u);
        tile_regs_commit();
        tile_regs_wait();
        cb_pop_front(cb_acc, 1);
        cb_reserve_back(cb_inv, 1);
        pack_tile(0u, cb_inv);
        cb_push_back(cb_inv, 1);
        tile_regs_release();
        reduce_uninit();

        cb_wait_front(cb_inv, 1);
        for (uint32_t ti = 0u; ti < n_tiles; ti += 8u) {
            uint32_t cur = (ti + 8u <= n_tiles) ? 8u : (n_tiles - ti);
            mul_bcast_cols_init(cb_y, cb_inv);
            tile_regs_acquire();
            for (uint32_t j = 0u; j < cur; ++j) {
                mul_tiles_bcast_cols(cb_y, cb_inv, ti + j, 0u, j);
            }
            tile_regs_commit();
            tile_regs_wait();
            cb_reserve_back(cb_tmp, cur);
            for (uint32_t j = 0u; j < cur; ++j) {
                pack_tile(j, cb_tmp);
            }
            cb_push_back(cb_tmp, cur);
            tile_regs_release();

            cb_wait_front(cb_tmp, cur);
            mul_init(cb_tmp, cb_w);
            tile_regs_acquire();
            for (uint32_t j = 0u; j < cur; ++j) {
                mul_tiles(cb_tmp, cb_w, j, ti + j, j);
            }
            tile_regs_commit();
            tile_regs_wait();
            cb_pop_front(cb_tmp, cur);
            pack_reconfig_data_format(cb_norm_out);
            cb_reserve_back(cb_norm_out, cur);
            for (uint32_t j = 0u; j < cur; ++j) {
                pack_tile(j, cb_norm_out);
            }
            cb_push_back(cb_norm_out, cur);
            pack_reconfig_data_format(cb_st_out);
            tile_regs_release();
        }
        cb_pop_front(cb_inv, 1);
        cb_pop_front(cb_y, n_tiles);
        }
        cb_pop_front(cb_w, n_tiles);
        cb_pop_front(cb_scaler, 1);
    } else if constexpr (OP_MODE == 9u) {
        constexpr uint32_t rms_eps_bits = get_compile_time_arg_val((OP_MODE - 9u) + 2u);
        uint32_t is_root = get_arg_val<uint32_t>(0);

        constexpr tt::CBIndex cb_x = tt::CBIndex::c_0;
        constexpr tt::CBIndex cb_w = tt::CBIndex::c_1;
        constexpr tt::CBIndex cb_scaler = tt::CBIndex::c_2;
        constexpr tt::CBIndex cb_delta = tt::CBIndex::c_3;
        constexpr tt::CBIndex cb_sh = tt::CBIndex::c_4;
        constexpr tt::CBIndex cb_gc = tt::CBIndex::c_5;
        constexpr tt::CBIndex cb_gsig_in = tt::CBIndex::c_6;
        constexpr tt::CBIndex cb_red = tt::CBIndex::c_8;
        constexpr tt::CBIndex cb_inv_in = tt::CBIndex::c_9;
        constexpr tt::CBIndex cb_norm_out = tt::CBIndex::c_16;
        constexpr tt::CBIndex cb_part_out = tt::CBIndex::c_17;
        constexpr tt::CBIndex cb_inv_out = tt::CBIndex::c_18;
        constexpr tt::CBIndex cb_st_out = tt::CBIndex::c_19;
        constexpr tt::CBIndex cb_x_ready = tt::CBIndex::c_24;
        constexpr tt::CBIndex cb_tmp8 = tt::CBIndex::c_25;
        constexpr tt::CBIndex cb_p0 = tt::CBIndex::c_26;
        constexpr tt::CBIndex cb_gsig = tt::CBIndex::c_27;

        compute_kernel_hw_startup<SrcOrder::Reverse>(cb_x, cb_w, cb_norm_out);
        cb_wait_front(cb_scaler, 1);

        constexpr tt::CBIndex cb_src_x = (PLE_MODE == 0u) ? cb_x : cb_x_ready;

        if constexpr (PLE_MODE == 1u) {
            cb_wait_front(cb_gc, 1);
            cb_wait_front(cb_delta, 8);
            mul_bcast_cols_init(cb_delta, cb_gc);
            tile_regs_acquire();
            for (uint32_t j = 0u; j < 8u; ++j) {
                mul_tiles_bcast_cols(cb_delta, cb_gc, j, 0u, j);
            }
            tile_regs_commit();
            tile_regs_wait();
            cb_pop_front(cb_delta, 8);
            cb_pop_front(cb_gc, 1);
            cb_reserve_back(cb_tmp8, 8);
            for (uint32_t j = 0u; j < 8u; ++j) {
                pack_tile(j, cb_tmp8);
            }
            cb_push_back(cb_tmp8, 8);
            tile_regs_release();

            cb_wait_front(cb_x, 8);
            cb_wait_front(cb_tmp8, 8);
            add_init(cb_x, cb_tmp8);
            tile_regs_acquire();
            for (uint32_t j = 0u; j < 8u; ++j) {
                add_tiles(cb_x, cb_tmp8, j, j, j);
            }
            tile_regs_commit();
            tile_regs_wait();
            cb_pop_front(cb_x, 8);
            cb_pop_front(cb_tmp8, 8);
            cb_reserve_back(cb_x_ready, 8);
            cb_reserve_back(cb_st_out, 8);
            for (uint32_t j = 0u; j < 8u; ++j) {
                pack_tile(j, cb_x_ready);
                pack_tile(j, cb_st_out);
            }
            cb_push_back(cb_x_ready, 8);
            cb_push_back(cb_st_out, 8);
            tile_regs_release();
        } else if constexpr (PLE_MODE == 2u) {
            cb_wait_front(cb_gsig_in, 1);
            copy_init(cb_gsig_in);
            tile_regs_acquire();
            copy_tile(cb_gsig_in, 0u, 0u);
            sigmoid_tile_init();
            sigmoid_tile(0u);
            tile_regs_commit();
            tile_regs_wait();
            cb_pop_front(cb_gsig_in, 1);
            cb_reserve_back(cb_gsig, 1);
            pack_tile(0u, cb_gsig);
            cb_push_back(cb_gsig, 1);
            tile_regs_release();

            cb_wait_front(cb_gsig, 1);
            cb_wait_front(cb_sh, 8);
            mul_bcast_cols_init(cb_sh, cb_gsig);
            tile_regs_acquire();
            for (uint32_t j = 0u; j < 8u; ++j) {
                mul_tiles_bcast_cols(cb_sh, cb_gsig, j, 0u, j);
            }
            tile_regs_commit();
            tile_regs_wait();
            cb_pop_front(cb_sh, 8);
            cb_pop_front(cb_gsig, 1);
            cb_reserve_back(cb_tmp8, 8);
            for (uint32_t j = 0u; j < 8u; ++j) {
                pack_tile(j, cb_tmp8);
            }
            cb_push_back(cb_tmp8, 8);
            tile_regs_release();

            cb_wait_front(cb_delta, 8);
            cb_wait_front(cb_tmp8, 8);
            add_init(cb_delta, cb_tmp8);
            tile_regs_acquire();
            for (uint32_t j = 0u; j < 8u; ++j) {
                add_tiles(cb_delta, cb_tmp8, j, j, j);
            }
            tile_regs_commit();
            tile_regs_wait();
            cb_pop_front(cb_delta, 8);
            cb_pop_front(cb_tmp8, 8);
            cb_reserve_back(cb_x_ready, 8);
            for (uint32_t j = 0u; j < 8u; ++j) {
                pack_tile(j, cb_x_ready);
            }
            cb_push_back(cb_x_ready, 8);
            tile_regs_release();

            cb_wait_front(cb_x_ready, 8);
            cb_wait_front(cb_gc, 1);
            mul_bcast_cols_init(cb_x_ready, cb_gc);
            tile_regs_acquire();
            for (uint32_t j = 0u; j < 8u; ++j) {
                mul_tiles_bcast_cols(cb_x_ready, cb_gc, j, 0u, j);
            }
            tile_regs_commit();
            tile_regs_wait();
            cb_pop_front(cb_x_ready, 8);
            cb_pop_front(cb_gc, 1);
            cb_reserve_back(cb_tmp8, 8);
            for (uint32_t j = 0u; j < 8u; ++j) {
                pack_tile(j, cb_tmp8);
            }
            cb_push_back(cb_tmp8, 8);
            tile_regs_release();

            cb_wait_front(cb_x, 8);
            cb_wait_front(cb_tmp8, 8);
            add_init(cb_x, cb_tmp8);
            tile_regs_acquire();
            for (uint32_t j = 0u; j < 8u; ++j) {
                add_tiles(cb_x, cb_tmp8, j, j, j);
            }
            tile_regs_commit();
            tile_regs_wait();
            cb_pop_front(cb_x, 8);
            cb_pop_front(cb_tmp8, 8);
            cb_reserve_back(cb_x_ready, 8);
            cb_reserve_back(cb_st_out, 8);
            for (uint32_t j = 0u; j < 8u; ++j) {
                pack_tile(j, cb_x_ready);
                pack_tile(j, cb_st_out);
            }
            cb_push_back(cb_x_ready, 8);
            cb_push_back(cb_st_out, 8);
            tile_regs_release();
        }

        cb_wait_front(cb_src_x, 8);
        mul_init(cb_src_x, cb_src_x);
        tile_regs_acquire();
        mul_tiles(cb_src_x, cb_src_x, 0u, 0u, 0u);
        mul_tiles(cb_src_x, cb_src_x, 1u, 1u, 1u);
        mul_tiles(cb_src_x, cb_src_x, 2u, 2u, 2u);
        mul_tiles(cb_src_x, cb_src_x, 3u, 3u, 3u);
        add_binary_tile_init();
        add_binary_tile(0u, 1u, 0u);
        add_binary_tile(2u, 3u, 2u);
        add_binary_tile(0u, 2u, 0u);
        tile_regs_commit();
        tile_regs_wait();
        cb_reserve_back(cb_p0, 1);
        pack_tile(0u, cb_p0);
        cb_push_back(cb_p0, 1);
        tile_regs_release();

        tile_regs_acquire();
        mul_tiles(cb_src_x, cb_src_x, 4u, 4u, 0u);
        mul_tiles(cb_src_x, cb_src_x, 5u, 5u, 1u);
        mul_tiles(cb_src_x, cb_src_x, 6u, 6u, 2u);
        mul_tiles(cb_src_x, cb_src_x, 7u, 7u, 3u);
        add_binary_tile_init();
        add_binary_tile(0u, 1u, 0u);
        add_binary_tile(2u, 3u, 2u);
        add_binary_tile(0u, 2u, 0u);
        tile_regs_commit();
        tile_regs_wait();
        cb_reserve_back(cb_p0, 1);
        pack_tile(0u, cb_p0);
        cb_push_back(cb_p0, 1);
        tile_regs_release();

        cb_wait_front(cb_p0, 2);
        add_init(cb_p0, cb_p0);
        tile_regs_acquire();
        add_tiles(cb_p0, cb_p0, 0u, 1u, 0u);
        tile_regs_commit();
        tile_regs_wait();
        cb_pop_front(cb_p0, 2);
        cb_reserve_back(cb_part_out, 1);
        pack_tile(0u, cb_part_out);
        cb_push_back(cb_part_out, 1);
        tile_regs_release();

        if (is_root != 0u) {
            cb_wait_front(cb_red, 8);
            add_init(cb_red, cb_red);
            tile_regs_acquire();
            add_tiles(cb_red, cb_red, 0u, 4u, 0u);
            add_tiles(cb_red, cb_red, 1u, 5u, 1u);
            add_tiles(cb_red, cb_red, 2u, 6u, 2u);
            add_tiles(cb_red, cb_red, 3u, 7u, 3u);
            add_binary_tile_init();
            add_binary_tile(0u, 1u, 0u);
            add_binary_tile(2u, 3u, 2u);
            add_binary_tile(0u, 2u, 0u);
            tile_regs_commit();
            tile_regs_wait();
            cb_pop_front(cb_red, 8);
            cb_reserve_back(cb_p0, 1);
            pack_tile(0u, cb_p0);
            cb_push_back(cb_p0, 1);
            tile_regs_release();

            cb_wait_front(cb_p0, 1);
            reduce_init<PoolType::SUM, ReduceDim::REDUCE_ROW>(cb_p0, cb_scaler, cb_inv_out);
            tile_regs_acquire();
            reduce_tile<PoolType::SUM, ReduceDim::REDUCE_ROW>(cb_p0, cb_scaler, 0u, 0u, 0u);
            binop_with_scalar_tile_init();
            add_unary_tile(0u, rms_eps_bits);
            sqrt_tile_init();
            sqrt_tile(0u);
            recip_tile_init();
            recip_tile(0u);
            tile_regs_commit();
            tile_regs_wait();
            cb_pop_front(cb_p0, 1);
            cb_reserve_back(cb_inv_out, 1);
            pack_tile(0u, cb_inv_out);
            cb_push_back(cb_inv_out, 1);
            tile_regs_release();
            reduce_uninit();
        }

        cb_wait_front(cb_inv_in, 1);
        mul_bcast_cols_init(cb_src_x, cb_inv_in);
        tile_regs_acquire();
        for (uint32_t j = 0u; j < 8u; ++j) {
            mul_tiles_bcast_cols(cb_src_x, cb_inv_in, j, 0u, j);
        }
        tile_regs_commit();
        tile_regs_wait();
        cb_pop_front(cb_inv_in, 1);
        cb_pop_front(cb_src_x, 8);
        cb_reserve_back(cb_tmp8, 8);
        for (uint32_t j = 0u; j < 8u; ++j) {
            pack_tile(j, cb_tmp8);
        }
        cb_push_back(cb_tmp8, 8);
        tile_regs_release();

        cb_wait_front(cb_tmp8, 8);
        cb_wait_front(cb_w, 8);
        mul_init(cb_tmp8, cb_w);
        tile_regs_acquire();
        for (uint32_t j = 0u; j < 8u; ++j) {
            mul_tiles(cb_tmp8, cb_w, j, j, j);
        }
        tile_regs_commit();
        tile_regs_wait();
        cb_pop_front(cb_tmp8, 8);
        cb_pop_front(cb_w, 8);
        cb_reserve_back(cb_norm_out, 8);
        for (uint32_t j = 0u; j < 8u; ++j) {
            pack_tile(j, cb_norm_out);
        }
        cb_push_back(cb_norm_out, 8);
        tile_regs_release();
        cb_pop_front(cb_scaler, 1);
    }
}

void kernel_main() {
    constexpr uint32_t op_mode = get_compile_time_arg_val(0);
    constexpr uint32_t ple_mode = opt_ct_arg<((op_mode == 5u || op_mode == 9u) ? 1u : 0u), 1u>();
    run_hc_compute<op_mode, ple_mode>();
}
