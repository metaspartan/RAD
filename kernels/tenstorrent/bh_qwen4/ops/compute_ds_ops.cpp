#include <cstdint>
#include "api/compute/compute_kernel_api.h"
#include "api/compute/tile_move_copy.h"
#include "api/compute/matmul.h"
#include "api/compute/eltwise_binary.h"
#include "api/compute/eltwise_binary_sfpu.h"
#include "api/compute/bcast.h"
#include "api/compute/reduce.h"
#include "api/compute/binary_max_min.h"
#include "api/compute/eltwise_unary/sqrt.h"
#include "api/compute/eltwise_unary/recip.h"
#include "api/compute/eltwise_unary/exp.h"
#include "api/compute/eltwise_unary/binop_with_scalar.h"
#include "api/compute/compute_kernel_hw_startup.h"

static inline void flash_step_ds(
    tt::CBIndex cb_q,
    tt::CBIndex cb_k,
    tt::CBIndex cb_v,
    tt::CBIndex cb_ones,
    tt::CBIndex cb_mask,
    tt::CBIndex cb_sc,
    tt::CBIndex cb_mp,
    tt::CBIndex cb_mn,
    tt::CBIndex cb_o,
    tt::CBIndex cb_l,
    tt::CBIndex cb_alpha,
    tt::CBIndex cb_p,
    tt::CBIndex cb_tmp,
    tt::CBIndex cb_acc,
    uint32_t d_tiles,
    uint32_t& first_blk) {
    cb_wait_front(cb_k, d_tiles);
    matmul_init(cb_q, cb_k, 1);
    tile_regs_acquire();
    for (uint32_t d = 0; d < d_tiles; ++d) {
        matmul_tiles(cb_q, cb_k, d, d, 0);
    }
    binop_with_scalar_tile_init();
    mul_unary_tile(0, 0x3DB504F3u);
    tile_regs_commit();
    tile_regs_wait();
    cb_reserve_back(cb_sc, 1);
    pack_tile(0, cb_sc);
    cb_push_back(cb_sc, 1);
    tile_regs_release();
    cb_pop_front(cb_k, d_tiles);

    cb_wait_front(cb_sc, 1);
    cb_wait_front(cb_mask, 1);
    add_init(cb_sc, cb_mask);
    tile_regs_acquire();
    add_tiles(cb_sc, cb_mask, 0, 0, 0);
    tile_regs_commit();
    tile_regs_wait();
    cb_pop_front(cb_sc, 1);
    cb_pop_front(cb_mask, 1);
    cb_reserve_back(cb_sc, 1);
    pack_tile(0, cb_sc);
    cb_push_back(cb_sc, 1);
    tile_regs_release();

    cb_wait_front(cb_sc, 1);
    reduce_init<PoolType::MAX, ReduceDim::REDUCE_ROW>(cb_sc, cb_ones, cb_tmp);
    tile_regs_acquire();
    reduce_tile<PoolType::MAX, ReduceDim::REDUCE_ROW>(cb_sc, cb_ones, 0, 0, 0);
    tile_regs_commit();
    tile_regs_wait();
    if (first_blk) {
        cb_reserve_back(cb_mn, 1);
        pack_tile(0, cb_mn);
        cb_push_back(cb_mn, 1);
        cb_reserve_back(cb_mp, 1);
        pack_tile(0, cb_mp);
        cb_push_back(cb_mp, 1);
    } else {
        cb_reserve_back(cb_tmp, 1);
        pack_tile(0, cb_tmp);
        cb_push_back(cb_tmp, 1);
    }
    tile_regs_release();
    reduce_uninit();

    if (!first_blk) {
        cb_wait_front(cb_mp, 1);
        cb_wait_front(cb_tmp, 1);
        copy_init(cb_mp);
        tile_regs_acquire();
        copy_tile(cb_mp, 0, 0);
        copy_tile(cb_tmp, 0, 1);
        binary_max_tile_init();
        binary_max_tile(0, 1, 2);
        tile_regs_commit();
        tile_regs_wait();
        cb_pop_front(cb_tmp, 1);
        cb_reserve_back(cb_mn, 1);
        pack_tile(2, cb_mn);
        cb_push_back(cb_mn, 1);
        tile_regs_release();

        cb_wait_front(cb_mn, 1);
        sub_init(cb_mp, cb_mn);
        tile_regs_acquire();
        sub_tiles(cb_mp, cb_mn, 0, 0, 0);
        exp_tile_init();
        exp_tile(0);
        tile_regs_commit();
        tile_regs_wait();
        cb_pop_front(cb_mp, 1);
        cb_reserve_back(cb_alpha, 1);
        pack_tile(0, cb_alpha);
        cb_push_back(cb_alpha, 1);
        tile_regs_release();

        copy_init(cb_mn);
        tile_regs_acquire();
        copy_tile(cb_mn, 0, 0);
        tile_regs_commit();
        tile_regs_wait();
        cb_reserve_back(cb_mp, 1);
        pack_tile(0, cb_mp);
        cb_push_back(cb_mp, 1);
        tile_regs_release();
    }

    cb_wait_front(cb_mn, 1);
    sub_bcast_cols_init(cb_sc, cb_mn);
    tile_regs_acquire();
    sub_tiles_bcast_cols(cb_sc, cb_mn, 0, 0, 0);
    exp_tile_init();
    exp_tile(0);
    tile_regs_commit();
    tile_regs_wait();
    cb_pop_front(cb_sc, 1);
    cb_pop_front(cb_mn, 1);
    cb_reserve_back(cb_p, 1);
    pack_tile(0, cb_p);
    cb_push_back(cb_p, 1);
    tile_regs_release();

    cb_wait_front(cb_p, 1);
    reduce_init<PoolType::SUM, ReduceDim::REDUCE_ROW>(cb_p, cb_ones, cb_acc);
    tile_regs_acquire();
    reduce_tile<PoolType::SUM, ReduceDim::REDUCE_ROW>(cb_p, cb_ones, 0, 0, 0);
    tile_regs_commit();
    tile_regs_wait();
    cb_reserve_back(cb_acc, 1);
    pack_tile(0, cb_acc);
    cb_push_back(cb_acc, 1);
    tile_regs_release();
    reduce_uninit();

    if (first_blk) {
        cb_wait_front(cb_acc, 1);
        copy_init(cb_acc);
        tile_regs_acquire();
        copy_tile(cb_acc, 0, 0);
        tile_regs_commit();
        tile_regs_wait();
        cb_pop_front(cb_acc, 1);
        cb_reserve_back(cb_l, 1);
        pack_tile(0, cb_l);
        cb_push_back(cb_l, 1);
        tile_regs_release();
    } else {
        cb_wait_front(cb_l, 1);
        cb_wait_front(cb_alpha, 1);
        mul_init(cb_l, cb_alpha);
        tile_regs_acquire();
        mul_tiles(cb_l, cb_alpha, 0, 0, 0);
        tile_regs_commit();
        tile_regs_wait();
        cb_pop_front(cb_l, 1);
        cb_reserve_back(cb_tmp, 1);
        pack_tile(0, cb_tmp);
        cb_push_back(cb_tmp, 1);
        tile_regs_release();

        cb_wait_front(cb_tmp, 1);
        cb_wait_front(cb_acc, 1);
        add_init(cb_tmp, cb_acc);
        tile_regs_acquire();
        add_tiles(cb_tmp, cb_acc, 0, 0, 0);
        tile_regs_commit();
        tile_regs_wait();
        cb_pop_front(cb_tmp, 1);
        cb_pop_front(cb_acc, 1);
        cb_reserve_back(cb_l, 1);
        pack_tile(0, cb_l);
        cb_push_back(cb_l, 1);
        tile_regs_release();
    }

    cb_wait_front(cb_v, d_tiles);
    if (first_blk) {
        matmul_init(cb_p, cb_v, 0);
        tile_regs_acquire();
        for (uint32_t d = 0; d < d_tiles; ++d) {
            matmul_tiles(cb_p, cb_v, 0, d, d);
        }
        tile_regs_commit();
        tile_regs_wait();
        cb_reserve_back(cb_o, d_tiles);
        for (uint32_t d = 0; d < d_tiles; ++d) {
            pack_tile(d, cb_o);
        }
        cb_push_back(cb_o, d_tiles);
        tile_regs_release();
    } else {
        cb_wait_front(cb_o, d_tiles);
        mul_bcast_cols_init(cb_o, cb_alpha);
        tile_regs_acquire();
        for (uint32_t d = 0; d < d_tiles; ++d) {
            mul_tiles_bcast_cols(cb_o, cb_alpha, d, 0, d);
        }
        tile_regs_commit();
        tile_regs_wait();
        cb_pop_front(cb_o, d_tiles);
        cb_pop_front(cb_alpha, 1);
        cb_reserve_back(cb_acc, d_tiles);
        for (uint32_t d = 0; d < d_tiles; ++d) {
            pack_tile(d, cb_acc);
        }
        cb_push_back(cb_acc, d_tiles);
        tile_regs_release();

        matmul_init(cb_p, cb_v, 0);
        tile_regs_acquire();
        for (uint32_t d = 0; d < d_tiles; ++d) {
            matmul_tiles(cb_p, cb_v, 0, d, d);
        }
        tile_regs_commit();
        tile_regs_wait();
        cb_reserve_back(cb_tmp, d_tiles);
        for (uint32_t d = 0; d < d_tiles; ++d) {
            pack_tile(d, cb_tmp);
        }
        cb_push_back(cb_tmp, d_tiles);
        tile_regs_release();

        cb_wait_front(cb_acc, d_tiles);
        cb_wait_front(cb_tmp, d_tiles);
        add_init(cb_acc, cb_tmp);
        tile_regs_acquire();
        for (uint32_t d = 0; d < d_tiles; ++d) {
            add_tiles(cb_acc, cb_tmp, d, d, d);
        }
        tile_regs_commit();
        tile_regs_wait();
        cb_pop_front(cb_acc, d_tiles);
        cb_pop_front(cb_tmp, d_tiles);
        cb_reserve_back(cb_o, d_tiles);
        for (uint32_t d = 0; d < d_tiles; ++d) {
            pack_tile(d, cb_o);
        }
        cb_push_back(cb_o, d_tiles);
        tile_regs_release();
    }
    cb_pop_front(cb_p, 1);
    cb_pop_front(cb_v, d_tiles);
    first_blk = 0u;
}

template <uint32_t DS_MODE>
static inline void run_ds_compute() {
    if constexpr (DS_MODE == 0u) {
        constexpr uint32_t add_mode = get_compile_time_arg_val((DS_MODE - 0u) + 1u);
        uint32_t num_work = get_arg_val<uint32_t>(0);

        constexpr tt::CBIndex cb_h0 = tt::CBIndex::c_0;
        constexpr tt::CBIndex cb_h1 = tt::CBIndex::c_1;
        constexpr tt::CBIndex cb_b0 = tt::CBIndex::c_2;
        constexpr tt::CBIndex cb_b1 = tt::CBIndex::c_3;
        constexpr tt::CBIndex cb_d0 = tt::CBIndex::c_4;
        constexpr tt::CBIndex cb_d1 = tt::CBIndex::c_5;
        constexpr tt::CBIndex cb_xin = tt::CBIndex::c_6;
        constexpr tt::CBIndex cb_out = tt::CBIndex::c_16;
        constexpr tt::CBIndex cb_w0 = tt::CBIndex::c_24;
        constexpr tt::CBIndex cb_w1 = tt::CBIndex::c_25;
        constexpr tt::CBIndex cb_t0 = tt::CBIndex::c_26;
        constexpr tt::CBIndex cb_t1 = tt::CBIndex::c_27;

        compute_kernel_hw_startup<SrcOrder::Reverse>(cb_b0, cb_d0, cb_out);
        for (uint32_t w = 0; w < num_work; ++w) {
            cb_wait_front(cb_h0, 1);
            cb_wait_front(cb_h1, 1);
            cb_wait_front(cb_b0, 1);
            cb_wait_front(cb_b1, 1);
            cb_wait_front(cb_d0, 1);
            cb_wait_front(cb_d1, 1);

            add_init(cb_b0, cb_d0);
            tile_regs_acquire();
            add_tiles(cb_b0, cb_d0, 0, 0, 0);
            tile_regs_commit();
            tile_regs_wait();
            cb_pop_front(cb_b0, 1);
            cb_pop_front(cb_d0, 1);
            cb_reserve_back(cb_w0, 1);
            pack_tile(0, cb_w0);
            cb_push_back(cb_w0, 1);
            tile_regs_release();

            add_init(cb_b1, cb_d1);
            tile_regs_acquire();
            add_tiles(cb_b1, cb_d1, 0, 0, 0);
            tile_regs_commit();
            tile_regs_wait();
            cb_pop_front(cb_b1, 1);
            cb_pop_front(cb_d1, 1);
            cb_reserve_back(cb_w1, 1);
            pack_tile(0, cb_w1);
            cb_push_back(cb_w1, 1);
            tile_regs_release();

            cb_wait_front(cb_w0, 1);
            mul_init(cb_w0, cb_h0);
            tile_regs_acquire();
            mul_tiles(cb_w0, cb_h0, 0, 0, 0);
            tile_regs_commit();
            tile_regs_wait();
            cb_pop_front(cb_w0, 1);
            cb_pop_front(cb_h0, 1);
            cb_reserve_back(cb_t0, 1);
            pack_tile(0, cb_t0);
            cb_push_back(cb_t0, 1);
            tile_regs_release();

            cb_wait_front(cb_w1, 1);
            mul_init(cb_w1, cb_h1);
            tile_regs_acquire();
            mul_tiles(cb_w1, cb_h1, 0, 0, 0);
            tile_regs_commit();
            tile_regs_wait();
            cb_pop_front(cb_w1, 1);
            cb_pop_front(cb_h1, 1);
            cb_reserve_back(cb_t1, 1);
            pack_tile(0, cb_t1);
            cb_push_back(cb_t1, 1);
            tile_regs_release();

            cb_wait_front(cb_t0, 1);
            cb_wait_front(cb_t1, 1);
            add_init(cb_t0, cb_t1);
            tile_regs_acquire();
            add_tiles(cb_t0, cb_t1, 0, 0, 0);
            tile_regs_commit();
            tile_regs_wait();
            cb_pop_front(cb_t0, 1);
            cb_pop_front(cb_t1, 1);
            if constexpr (add_mode != 0u) {
                cb_reserve_back(cb_t0, 1);
                pack_tile(0, cb_t0);
                cb_push_back(cb_t0, 1);
                tile_regs_release();

                cb_wait_front(cb_xin, 1);
                cb_wait_front(cb_t0, 1);
                add_init(cb_xin, cb_t0);
                tile_regs_acquire();
                add_tiles(cb_xin, cb_t0, 0, 0, 0);
                tile_regs_commit();
                tile_regs_wait();
                cb_pop_front(cb_xin, 1);
                cb_pop_front(cb_t0, 1);
                cb_reserve_back(cb_out, 1);
                pack_tile(0, cb_out);
                cb_push_back(cb_out, 1);
                tile_regs_release();
            } else {
                cb_reserve_back(cb_out, 1);
                pack_tile(0, cb_out);
                cb_push_back(cb_out, 1);
                tile_regs_release();
            }
        }
    } else if constexpr (DS_MODE == 1u) {
        constexpr uint32_t d_tiles = get_compile_time_arg_val((DS_MODE - 1u) + 1u);
        uint32_t n_ring_blks = get_arg_val<uint32_t>(0);
        uint32_t sync_l1_addr = get_arg_val<uint32_t>(1);
        if (sync_l1_addr != 0u) {
            volatile uint32_t* sp = reinterpret_cast<volatile uint32_t*>(sync_l1_addr);
            uint32_t v;
            do {
                asm volatile("fence" ::: "memory");
                v = sp[0];
            } while (v == 0u);
            asm volatile("fence" ::: "memory");
            n_ring_blks = v - 1u;
#if defined(TRISC_UNPACK)
            sp[16] = 1u;
            { const uint32_t f = sp[16]; asm volatile("addi zero, %0, 0" :: "r"(f) : "memory"); }
#elif defined(TRISC_MATH)
            sp[32] = 1u;
            { const uint32_t f = sp[32]; asm volatile("addi zero, %0, 0" :: "r"(f) : "memory"); }
#elif defined(TRISC_PACK)
            sp[48] = 1u;
            { const uint32_t f = sp[48]; asm volatile("addi zero, %0, 0" :: "r"(f) : "memory"); }
#endif
        }

        constexpr tt::CBIndex cb_q = tt::CBIndex::c_0;
        constexpr tt::CBIndex cb_k = tt::CBIndex::c_1;
        constexpr tt::CBIndex cb_v = tt::CBIndex::c_2;
        constexpr tt::CBIndex cb_ones = tt::CBIndex::c_3;
        constexpr tt::CBIndex cb_sc_m = tt::CBIndex::c_4;
        constexpr tt::CBIndex cb_mp = tt::CBIndex::c_5;
        constexpr tt::CBIndex cb_mn = tt::CBIndex::c_6;
        constexpr tt::CBIndex cb_out = tt::CBIndex::c_16;
        constexpr tt::CBIndex cb_sc_fb = tt::CBIndex::c_17;
        constexpr tt::CBIndex cb_o = tt::CBIndex::c_24;
        constexpr tt::CBIndex cb_l = tt::CBIndex::c_25;
        constexpr tt::CBIndex cb_alpha = tt::CBIndex::c_26;
        constexpr tt::CBIndex cb_p = tt::CBIndex::c_27;
        constexpr tt::CBIndex cb_tmp = tt::CBIndex::c_28;
        constexpr tt::CBIndex cb_acc = tt::CBIndex::c_29;

        compute_kernel_hw_startup<SrcOrder::Reverse>(cb_q, cb_k, cb_out);
        matmul_init(cb_q, cb_k);
        cb_wait_front(cb_ones, 1);
        cb_wait_front(cb_q, d_tiles);

        uint32_t first_blk = 1u;
        for (uint32_t blk = 0; blk < n_ring_blks; ++blk) {
            flash_step_ds(cb_q, cb_k, cb_v, cb_ones, cb_sc_m, cb_sc_fb, cb_mp, cb_mn, cb_o, cb_l, cb_alpha, cb_p, cb_tmp, cb_acc, d_tiles, first_blk);
        }
        flash_step_ds(cb_q, cb_k, cb_v, cb_ones, cb_sc_m, cb_sc_fb, cb_mp, cb_mn, cb_o, cb_l, cb_alpha, cb_p, cb_tmp, cb_acc, d_tiles, first_blk);
        cb_wait_front(cb_mp, 1);
        cb_pop_front(cb_mp, 1);

        cb_wait_front(cb_l, 1);
        copy_init(cb_l);
        tile_regs_acquire();
        copy_tile(cb_l, 0, 0);
        recip_tile_init();
        recip_tile(0);
        tile_regs_commit();
        tile_regs_wait();
        cb_pop_front(cb_l, 1);
        cb_reserve_back(cb_l, 1);
        pack_tile(0, cb_l);
        cb_push_back(cb_l, 1);
        tile_regs_release();

        cb_wait_front(cb_l, 1);
        cb_wait_front(cb_o, d_tiles);
        mul_bcast_cols_init(cb_o, cb_l);
        for (uint32_t d = 0; d < d_tiles; ++d) {
            tile_regs_acquire();
            mul_tiles_bcast_cols(cb_o, cb_l, d, 0, 0);
            tile_regs_commit();
            tile_regs_wait();
            cb_reserve_back(cb_out, 1);
            pack_tile(0, cb_out);
            cb_push_back(cb_out, 1);
            tile_regs_release();
        }
        cb_pop_front(cb_o, d_tiles);
        cb_pop_front(cb_l, 1);
        cb_pop_front(cb_q, d_tiles);
    } else if constexpr (DS_MODE == 3u) {
        constexpr tt::CBIndex cb_x = tt::CBIndex::c_0;
        constexpr tt::CBIndex cb_cs_raw = tt::CBIndex::c_1;
        constexpr tt::CBIndex cb_cs = tt::CBIndex::c_6;
        constexpr tt::CBIndex cb_out = tt::CBIndex::c_16;
        constexpr tt::CBIndex cb_t0 = tt::CBIndex::c_24;
        constexpr tt::CBIndex cb_t1 = tt::CBIndex::c_25;

        compute_kernel_hw_startup<SrcOrder::Reverse>(cb_x, cb_cs_raw, cb_out);
        cb_wait_front(cb_x, 4);
        cb_wait_front(cb_cs_raw, 8);

        mul_init(cb_cs_raw, cb_cs_raw);
        for (uint32_t p = 0u; p < 2u; ++p) {
            uint32_t off = p << 1;
            tile_regs_acquire();
            mul_tiles(cb_cs_raw, cb_cs_raw, off + 0u, 4u + off + 0u, 0u);
            mul_tiles(cb_cs_raw, cb_cs_raw, off + 1u, 4u + off + 1u, 1u);
            mul_tiles(cb_cs_raw, cb_cs_raw, off + 1u, 4u + off + 0u, 2u);
            mul_tiles(cb_cs_raw, cb_cs_raw, off + 0u, 4u + off + 1u, 3u);
            sub_binary_tile_init();
            sub_binary_tile(0u, 1u, 0u);
            add_binary_tile_init();
            add_binary_tile(2u, 3u, 2u);
            tile_regs_commit();
            tile_regs_wait();
            cb_reserve_back(cb_cs, 2);
            pack_tile(0u, cb_cs);
            pack_tile(2u, cb_cs);
            cb_push_back(cb_cs, 2);
            tile_regs_release();
        }
        cb_pop_front(cb_cs_raw, 8);
        cb_wait_front(cb_cs, 4);

        auto emit_rot = [&](uint32_t xa, uint32_t ca, uint32_t xb, uint32_t sb, bool is_sub) {
            mul_init(cb_x, cb_cs);
            tile_regs_acquire();
            mul_tiles(cb_x, cb_cs, xa, ca, 0);
            mul_tiles(cb_x, cb_cs, xb, sb, 1);
            tile_regs_commit();
            tile_regs_wait();
            cb_reserve_back(cb_t0, 1);
            cb_reserve_back(cb_t1, 1);
            pack_tile(0, cb_t0);
            pack_tile(1, cb_t1);
            cb_push_back(cb_t0, 1);
            cb_push_back(cb_t1, 1);
            tile_regs_release();

            cb_wait_front(cb_t0, 1);
            cb_wait_front(cb_t1, 1);
            if (is_sub) {
                sub_init(cb_t0, cb_t1);
                tile_regs_acquire();
                sub_tiles(cb_t0, cb_t1, 0, 0, 0);
            } else {
                add_init(cb_t0, cb_t1);
                tile_regs_acquire();
                add_tiles(cb_t0, cb_t1, 0, 0, 0);
            }
            tile_regs_commit();
            tile_regs_wait();
            cb_pop_front(cb_t0, 1);
            cb_pop_front(cb_t1, 1);
            cb_reserve_back(cb_out, 1);
            pack_tile(0, cb_out);
            cb_push_back(cb_out, 1);
            tile_regs_release();
        };

        emit_rot(0u, 0u, 2u, 1u, true);
        emit_rot(1u, 2u, 3u, 3u, true);
        emit_rot(2u, 0u, 0u, 1u, false);
        emit_rot(3u, 2u, 1u, 3u, false);

        cb_pop_front(cb_x, 4);
        cb_pop_front(cb_cs, 4);
    } else if constexpr (DS_MODE == 7u) {
        constexpr uint32_t rms_eps_bits = get_compile_time_arg_val((DS_MODE - 7u) + 1u);
        constexpr tt::CBIndex cb_x = tt::CBIndex::c_0;
        constexpr tt::CBIndex cb_cs_raw = tt::CBIndex::c_1;
        constexpr tt::CBIndex cb_w = tt::CBIndex::c_4;
        constexpr tt::CBIndex cb_scaler = tt::CBIndex::c_5;
        constexpr tt::CBIndex cb_cs = tt::CBIndex::c_6;
        constexpr tt::CBIndex cb_out = tt::CBIndex::c_16;
        constexpr tt::CBIndex cb_t0 = tt::CBIndex::c_24;
        constexpr tt::CBIndex cb_t1 = tt::CBIndex::c_25;
        constexpr tt::CBIndex cb_normed = tt::CBIndex::c_26;

        compute_kernel_hw_startup<SrcOrder::Reverse>(cb_x, cb_w, cb_out);
        cb_wait_front(cb_scaler, 1);
        cb_wait_front(cb_x, 4);

        mul_init(cb_x, cb_x);
        tile_regs_acquire();
        for (uint32_t d = 0u; d < 4u; ++d) {
            mul_tiles(cb_x, cb_x, d, d, d);
        }
        add_binary_tile_init();
        add_binary_tile(0u, 2u, 0u);
        add_binary_tile(1u, 3u, 1u);
        add_binary_tile(0u, 1u, 0u);
        tile_regs_commit();
        tile_regs_wait();
        cb_reserve_back(cb_t0, 1);
        pack_tile(0u, cb_t0);
        cb_push_back(cb_t0, 1);
        tile_regs_release();

        cb_wait_front(cb_t0, 1);
        reduce_init<PoolType::SUM, ReduceDim::REDUCE_ROW>(cb_t0, cb_scaler, cb_t1);
        tile_regs_acquire();
        reduce_tile<PoolType::SUM, ReduceDim::REDUCE_ROW>(cb_t0, cb_scaler, 0u, 0u, 0u);
        binop_with_scalar_tile_init();
        add_unary_tile(0u, rms_eps_bits);
        sqrt_tile_init();
        sqrt_tile(0u);
        recip_tile_init();
        recip_tile(0u);
        tile_regs_commit();
        tile_regs_wait();
        cb_pop_front(cb_t0, 1);
        cb_reserve_back(cb_t1, 1);
        pack_tile(0u, cb_t1);
        cb_push_back(cb_t1, 1);
        tile_regs_release();
        reduce_uninit();

        cb_wait_front(cb_t1, 1);
        mul_bcast_cols_init(cb_x, cb_t1);
        tile_regs_acquire();
        for (uint32_t d = 0u; d < 4u; ++d) {
            mul_tiles_bcast_cols(cb_x, cb_t1, d, 0u, d);
        }
        tile_regs_commit();
        tile_regs_wait();
        cb_pop_front(cb_x, 4);
        cb_pop_front(cb_t1, 1);
        cb_reserve_back(cb_normed, 4);
        for (uint32_t d = 0u; d < 4u; ++d) {
            pack_tile(d, cb_normed);
        }
        cb_push_back(cb_normed, 4);
        tile_regs_release();

        cb_wait_front(cb_normed, 4);
        cb_wait_front(cb_w, 4);
        mul_init(cb_normed, cb_w);
        tile_regs_acquire();
        for (uint32_t d = 0u; d < 4u; ++d) {
            mul_tiles(cb_normed, cb_w, d, d, d);
        }
        tile_regs_commit();
        tile_regs_wait();
        cb_pop_front(cb_normed, 4);
        cb_pop_front(cb_w, 4);
        cb_reserve_back(cb_normed, 4);
        for (uint32_t d = 0u; d < 4u; ++d) {
            pack_tile(d, cb_normed);
        }
        cb_push_back(cb_normed, 4);
        tile_regs_release();

        cb_wait_front(cb_normed, 4);
        cb_wait_front(cb_cs_raw, 8);
        mul_init(cb_cs_raw, cb_cs_raw);
        for (uint32_t p = 0u; p < 2u; ++p) {
            uint32_t off = p << 1;
            tile_regs_acquire();
            mul_tiles(cb_cs_raw, cb_cs_raw, off + 0u, 4u + off + 0u, 0u);
            mul_tiles(cb_cs_raw, cb_cs_raw, off + 1u, 4u + off + 1u, 1u);
            mul_tiles(cb_cs_raw, cb_cs_raw, off + 1u, 4u + off + 0u, 2u);
            mul_tiles(cb_cs_raw, cb_cs_raw, off + 0u, 4u + off + 1u, 3u);
            sub_binary_tile_init();
            sub_binary_tile(0u, 1u, 0u);
            add_binary_tile_init();
            add_binary_tile(2u, 3u, 2u);
            tile_regs_commit();
            tile_regs_wait();
            cb_reserve_back(cb_cs, 2);
            pack_tile(0u, cb_cs);
            pack_tile(2u, cb_cs);
            cb_push_back(cb_cs, 2);
            tile_regs_release();
        }
        cb_pop_front(cb_cs_raw, 8);
        cb_wait_front(cb_cs, 4);
        mul_init(cb_normed, cb_cs);
        tile_regs_acquire();
        mul_tiles(cb_normed, cb_cs, 0u, 0u, 0u);
        mul_tiles(cb_normed, cb_cs, 2u, 1u, 1u);
        mul_tiles(cb_normed, cb_cs, 1u, 2u, 2u);
        mul_tiles(cb_normed, cb_cs, 3u, 3u, 3u);
        sub_binary_tile_init();
        sub_binary_tile(0u, 1u, 0u);
        sub_binary_tile(2u, 3u, 2u);
        tile_regs_commit();
        tile_regs_wait();
        cb_reserve_back(cb_out, 2);
        pack_tile(0u, cb_out);
        pack_tile(2u, cb_out);
        cb_push_back(cb_out, 2);
        tile_regs_release();

        mul_init(cb_normed, cb_cs);
        tile_regs_acquire();
        mul_tiles(cb_normed, cb_cs, 2u, 0u, 0u);
        mul_tiles(cb_normed, cb_cs, 0u, 1u, 1u);
        mul_tiles(cb_normed, cb_cs, 3u, 2u, 2u);
        mul_tiles(cb_normed, cb_cs, 1u, 3u, 3u);
        add_binary_tile_init();
        add_binary_tile(0u, 1u, 0u);
        add_binary_tile(2u, 3u, 2u);
        tile_regs_commit();
        tile_regs_wait();
        cb_reserve_back(cb_out, 2);
        pack_tile(0u, cb_out);
        pack_tile(2u, cb_out);
        cb_push_back(cb_out, 2);
        tile_regs_release();

        cb_pop_front(cb_normed, 4);
        cb_pop_front(cb_cs, 4);
        cb_pop_front(cb_scaler, 1);
    }
}

void kernel_main() {
    constexpr uint32_t ds_mode = get_compile_time_arg_val(0);
    run_ds_compute<ds_mode>();
}
