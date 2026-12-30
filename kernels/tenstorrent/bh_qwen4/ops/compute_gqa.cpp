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
#include "api/compute/eltwise_unary/activations.h"
#include "api/compute/eltwise_unary/binop_with_scalar.h"
#include "api/compute/compute_kernel_hw_startup.h"

static inline void rmsnorm_rope_8(
    tt::CBIndex cb_x,
    tt::CBIndex cb_w,
    tt::CBIndex cb_cs,
    tt::CBIndex cb_inv,
    tt::CBIndex cb_tmp,
    tt::CBIndex cb_acc,
    tt::CBIndex cb_norm,
    tt::CBIndex cb_dst) {
    cb_wait_front(cb_x, 8);
    cb_wait_front(cb_w, 8);
    cb_wait_front(cb_cs, 2);

    mul_init(cb_x, cb_x);
    tile_regs_acquire();
    for (uint32_t d = 0u; d < 8u; ++d) {
        mul_tiles(cb_x, cb_x, d, d, d);
    }
    tile_regs_commit();
    tile_regs_wait();
    cb_reserve_back(cb_norm, 8);
    for (uint32_t d = 0u; d < 8u; ++d) {
        pack_tile(d, cb_norm);
    }
    cb_push_back(cb_norm, 8);
    tile_regs_release();

    cb_wait_front(cb_norm, 8);
    add_init(cb_norm, cb_norm);
    tile_regs_acquire();
    for (uint32_t d = 0u; d < 4u; ++d) {
        add_tiles(cb_norm, cb_norm, d, d + 4u, d);
    }
    tile_regs_commit();
    tile_regs_wait();
    cb_pop_front(cb_norm, 8);
    cb_reserve_back(cb_norm, 4);
    for (uint32_t d = 0u; d < 4u; ++d) {
        pack_tile(d, cb_norm);
    }
    cb_push_back(cb_norm, 4);
    tile_regs_release();

    cb_wait_front(cb_norm, 4);
    tile_regs_acquire();
    add_tiles(cb_norm, cb_norm, 0, 2, 0);
    add_tiles(cb_norm, cb_norm, 1, 3, 1);
    tile_regs_commit();
    tile_regs_wait();
    cb_pop_front(cb_norm, 4);
    cb_reserve_back(cb_norm, 2);
    pack_tile(0, cb_norm);
    pack_tile(1, cb_norm);
    cb_push_back(cb_norm, 2);
    tile_regs_release();

    cb_wait_front(cb_norm, 2);
    tile_regs_acquire();
    add_tiles(cb_norm, cb_norm, 0, 1, 0);
    tile_regs_commit();
    tile_regs_wait();
    cb_pop_front(cb_norm, 2);
    cb_reserve_back(cb_tmp, 1);
    pack_tile(0, cb_tmp);
    cb_push_back(cb_tmp, 1);
    tile_regs_release();

    cb_wait_front(cb_tmp, 1);
    reduce_init<PoolType::SUM, ReduceDim::REDUCE_ROW>(cb_tmp, cb_inv, cb_acc);
    tile_regs_acquire();
    reduce_tile<PoolType::SUM, ReduceDim::REDUCE_ROW>(cb_tmp, cb_inv, 0, 0, 0);
    binop_with_scalar_tile_init();
    add_unary_tile(0, 0x358637BDu);
    sqrt_tile_init();
    sqrt_tile(0);
    recip_tile_init();
    recip_tile(0);
    tile_regs_commit();
    tile_regs_wait();
    cb_pop_front(cb_tmp, 1);
    cb_reserve_back(cb_acc, 1);
    pack_tile(0, cb_acc);
    cb_push_back(cb_acc, 1);
    tile_regs_release();
    reduce_uninit();

    cb_wait_front(cb_acc, 1);
    mul_bcast_cols_init(cb_x, cb_acc);
    tile_regs_acquire();
    for (uint32_t d = 0u; d < 8u; ++d) {
        mul_tiles_bcast_cols(cb_x, cb_acc, d, 0, d);
    }
    tile_regs_commit();
    tile_regs_wait();
    cb_pop_front(cb_acc, 1);
    cb_pop_front(cb_x, 8);
    cb_reserve_back(cb_norm, 8);
    for (uint32_t d = 0u; d < 8u; ++d) {
        pack_tile(d, cb_norm);
    }
    cb_push_back(cb_norm, 8);
    tile_regs_release();

    cb_wait_front(cb_norm, 8);
    mul_init(cb_norm, cb_w);
    tile_regs_acquire();
    for (uint32_t d = 0u; d < 8u; ++d) {
        mul_tiles(cb_norm, cb_w, d, d, d);
    }
    tile_regs_commit();
    tile_regs_wait();
    cb_pop_front(cb_norm, 8);
    cb_pop_front(cb_w, 8);
    cb_reserve_back(cb_norm, 8);
    for (uint32_t d = 0u; d < 8u; ++d) {
        pack_tile(d, cb_norm);
    }
    cb_push_back(cb_norm, 8);
    tile_regs_release();

    cb_wait_front(cb_norm, 8);
    mul_init(cb_norm, cb_cs);
    tile_regs_acquire();
    mul_tiles(cb_norm, cb_cs, 0, 0, 0);
    mul_tiles(cb_norm, cb_cs, 1, 1, 1);
    tile_regs_commit();
    tile_regs_wait();
    cb_reserve_back(cb_tmp, 1);
    pack_tile(0, cb_tmp);
    cb_push_back(cb_tmp, 1);
    cb_reserve_back(cb_acc, 1);
    pack_tile(1, cb_acc);
    cb_push_back(cb_acc, 1);
    cb_reserve_back(cb_dst, 8);
    tile_regs_release();

    cb_wait_front(cb_tmp, 1);
    cb_wait_front(cb_acc, 1);
    sub_init(cb_tmp, cb_acc);
    tile_regs_acquire();
    sub_tiles(cb_tmp, cb_acc, 0, 0, 0);
    tile_regs_commit();
    tile_regs_wait();
    cb_pop_front(cb_tmp, 1);
    cb_pop_front(cb_acc, 1);
    pack_tile(0, cb_dst);
    tile_regs_release();

    mul_init(cb_norm, cb_cs);
    tile_regs_acquire();
    mul_tiles(cb_norm, cb_cs, 0, 1, 0);
    mul_tiles(cb_norm, cb_cs, 1, 0, 1);
    tile_regs_commit();
    tile_regs_wait();
    cb_reserve_back(cb_tmp, 1);
    pack_tile(0, cb_tmp);
    cb_push_back(cb_tmp, 1);
    cb_reserve_back(cb_acc, 1);
    pack_tile(1, cb_acc);
    cb_push_back(cb_acc, 1);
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
    pack_tile(0, cb_dst);
    tile_regs_release();

    copy_init(cb_norm);
    tile_regs_acquire();
    for (uint32_t d = 2u; d < 8u; ++d) {
        copy_tile(cb_norm, d, d - 2u);
    }
    tile_regs_commit();
    tile_regs_wait();
    for (uint32_t d = 0u; d < 6u; ++d) {
        pack_tile(d, cb_dst);
    }
    cb_push_back(cb_dst, 8);
    tile_regs_release();

    cb_pop_front(cb_norm, 8);
    cb_pop_front(cb_cs, 2);
}

static inline void flash_step_8(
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
    tt::CBIndex cb_tmp8,
    uint32_t has_mask,
    uint32_t& first_blk) {
    cb_wait_front(cb_k, 8);
    matmul_init(cb_q, cb_k, 1);
    tile_regs_acquire();
    for (uint32_t d = 0u; d < 8u; ++d) {
        matmul_tiles(cb_q, cb_k, d, d, 0);
    }
    binop_with_scalar_tile_init();
    mul_unary_tile(0, 0x3D800000u);
    tile_regs_commit();
    tile_regs_wait();
    cb_reserve_back(cb_sc, 1);
    pack_tile(0, cb_sc);
    cb_push_back(cb_sc, 1);
    tile_regs_release();
    cb_pop_front(cb_k, 8);

    if (has_mask != 0u) {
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
    }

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
    if (first_blk) {
        cb_reserve_back(cb_l, 1);
        pack_tile(0, cb_l);
        cb_push_back(cb_l, 1);
    } else {
        cb_reserve_back(cb_acc, 1);
        pack_tile(0, cb_acc);
        cb_push_back(cb_acc, 1);
    }
    tile_regs_release();
    reduce_uninit();

    if (!first_blk) {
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

    cb_wait_front(cb_v, 8);
    if (first_blk) {
        matmul_init(cb_p, cb_v, 0);
        tile_regs_acquire();
        for (uint32_t d = 0u; d < 8u; ++d) {
            matmul_tiles(cb_p, cb_v, 0, d, d);
        }
        tile_regs_commit();
        tile_regs_wait();
        cb_reserve_back(cb_o, 8);
        for (uint32_t d = 0u; d < 8u; ++d) {
            pack_tile(d, cb_o);
        }
        cb_push_back(cb_o, 8);
        tile_regs_release();
    } else {
        cb_wait_front(cb_o, 8);
        mul_bcast_cols_init(cb_o, cb_alpha);
        tile_regs_acquire();
        for (uint32_t d = 0u; d < 8u; ++d) {
            mul_tiles_bcast_cols(cb_o, cb_alpha, d, 0, d);
        }
        tile_regs_commit();
        tile_regs_wait();
        cb_pop_front(cb_o, 8);
        cb_pop_front(cb_alpha, 1);
        cb_reserve_back(cb_tmp8, 8);
        for (uint32_t d = 0u; d < 8u; ++d) {
            pack_tile(d, cb_tmp8);
        }
        cb_push_back(cb_tmp8, 8);
        tile_regs_release();

        matmul_init(cb_p, cb_v, 0);
        tile_regs_acquire();
        for (uint32_t d = 0u; d < 8u; ++d) {
            matmul_tiles(cb_p, cb_v, 0, d, d);
        }
        tile_regs_commit();
        tile_regs_wait();
        cb_reserve_back(cb_o, 8);
        for (uint32_t d = 0u; d < 8u; ++d) {
            pack_tile(d, cb_o);
        }
        cb_push_back(cb_o, 8);
        tile_regs_release();

        cb_wait_front(cb_tmp8, 8);
        cb_wait_front(cb_o, 8);
        add_init(cb_tmp8, cb_o);
        tile_regs_acquire();
        for (uint32_t d = 0u; d < 8u; ++d) {
            add_tiles(cb_tmp8, cb_o, d, d, d);
        }
        tile_regs_commit();
        tile_regs_wait();
        cb_pop_front(cb_tmp8, 8);
        cb_pop_front(cb_o, 8);
        cb_reserve_back(cb_o, 8);
        for (uint32_t d = 0u; d < 8u; ++d) {
            pack_tile(d, cb_o);
        }
        cb_push_back(cb_o, 8);
        tile_regs_release();
    }
    cb_pop_front(cb_p, 1);
    cb_pop_front(cb_v, 8);
    first_blk = 0u;
}

static inline void flash_step_8_x4(
    tt::CBIndex cb_q,
    tt::CBIndex cb_k,
    tt::CBIndex cb_v,
    tt::CBIndex cb_ones,
    tt::CBIndex cb_sc,
    tt::CBIndex cb_mp,
    tt::CBIndex cb_mn,
    tt::CBIndex cb_o,
    tt::CBIndex cb_l,
    tt::CBIndex cb_alpha,
    tt::CBIndex cb_p,
    tt::CBIndex cb_tmp,
    tt::CBIndex cb_acc,
    tt::CBIndex cb_tmp8,
    uint32_t& first_blk) {
    matmul_init(cb_q, cb_k, 1);
    tile_regs_acquire();
    for (uint32_t j = 0u; j < 4u; ++j) {
        cb_wait_front(cb_k, 8);
        for (uint32_t d = 0u; d < 8u; ++d) {
            matmul_tiles(cb_q, cb_k, d, d, j);
        }
        cb_pop_front(cb_k, 8);
    }
    binop_with_scalar_tile_init();
    for (uint32_t j = 0u; j < 4u; ++j) {
        mul_unary_tile(j, 0x3D800000u);
    }
    tile_regs_commit();
    tile_regs_wait();
    cb_reserve_back(cb_sc, 4);
    for (uint32_t j = 0u; j < 4u; ++j) {
        pack_tile(j, cb_sc);
    }
    cb_push_back(cb_sc, 4);
    tile_regs_release();

    cb_wait_front(cb_sc, 4);
    reduce_init<PoolType::MAX, ReduceDim::REDUCE_ROW>(cb_sc, cb_ones, cb_tmp);
    tile_regs_acquire();
    for (uint32_t j = 0u; j < 4u; ++j) {
        reduce_tile<PoolType::MAX, ReduceDim::REDUCE_ROW>(cb_sc, cb_ones, j, 0, j);
    }
    binary_max_tile_init();
    binary_max_tile(0, 1, 4);
    binary_max_tile(2, 3, 5);
    binary_max_tile(4, 5, 6);
    tile_regs_commit();
    tile_regs_wait();
    if (first_blk) {
        cb_reserve_back(cb_mn, 1);
        pack_tile(6, cb_mn);
        cb_push_back(cb_mn, 1);
        cb_reserve_back(cb_mp, 1);
        pack_tile(6, cb_mp);
        cb_push_back(cb_mp, 1);
    } else {
        cb_reserve_back(cb_tmp, 1);
        pack_tile(6, cb_tmp);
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
    for (uint32_t j = 0u; j < 4u; ++j) {
        sub_tiles_bcast_cols(cb_sc, cb_mn, j, 0, j);
    }
    exp_tile_init();
    for (uint32_t j = 0u; j < 4u; ++j) {
        exp_tile(j);
    }
    tile_regs_commit();
    tile_regs_wait();
    cb_pop_front(cb_sc, 4);
    cb_pop_front(cb_mn, 1);
    cb_reserve_back(cb_p, 4);
    for (uint32_t j = 0u; j < 4u; ++j) {
        pack_tile(j, cb_p);
    }
    cb_push_back(cb_p, 4);
    tile_regs_release();

    cb_wait_front(cb_p, 4);
    add_init(cb_p, cb_p);
    tile_regs_acquire();
    add_tiles(cb_p, cb_p, 0, 1, 0);
    add_tiles(cb_p, cb_p, 2, 3, 1);
    add_binary_tile_init();
    add_binary_tile(0, 1, 2);
    tile_regs_commit();
    tile_regs_wait();
    cb_reserve_back(cb_tmp, 1);
    pack_tile(2, cb_tmp);
    cb_push_back(cb_tmp, 1);
    tile_regs_release();

    cb_wait_front(cb_tmp, 1);
    reduce_init<PoolType::SUM, ReduceDim::REDUCE_ROW>(cb_tmp, cb_ones, cb_acc);
    tile_regs_acquire();
    reduce_tile<PoolType::SUM, ReduceDim::REDUCE_ROW>(cb_tmp, cb_ones, 0, 0, 0);
    tile_regs_commit();
    tile_regs_wait();
    cb_pop_front(cb_tmp, 1);
    if (first_blk) {
        cb_reserve_back(cb_l, 1);
        pack_tile(0, cb_l);
        cb_push_back(cb_l, 1);
    } else {
        cb_reserve_back(cb_acc, 1);
        pack_tile(0, cb_acc);
        cb_push_back(cb_acc, 1);
    }
    tile_regs_release();
    reduce_uninit();

    if (!first_blk) {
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

    if (first_blk) {
        matmul_init(cb_p, cb_v, 0);
        tile_regs_acquire();
        for (uint32_t j = 0u; j < 4u; ++j) {
            cb_wait_front(cb_v, 8);
            for (uint32_t d = 0u; d < 8u; ++d) {
                matmul_tiles(cb_p, cb_v, j, d, d);
            }
            cb_pop_front(cb_v, 8);
        }
        tile_regs_commit();
        tile_regs_wait();
        cb_reserve_back(cb_o, 8);
        for (uint32_t d = 0u; d < 8u; ++d) {
            pack_tile(d, cb_o);
        }
        cb_push_back(cb_o, 8);
        tile_regs_release();
    } else {
        cb_wait_front(cb_o, 8);
        mul_bcast_cols_init(cb_o, cb_alpha);
        tile_regs_acquire();
        for (uint32_t d = 0u; d < 8u; ++d) {
            mul_tiles_bcast_cols(cb_o, cb_alpha, d, 0, d);
        }
        tile_regs_commit();
        tile_regs_wait();
        cb_pop_front(cb_o, 8);
        cb_pop_front(cb_alpha, 1);
        cb_reserve_back(cb_tmp8, 8);
        for (uint32_t d = 0u; d < 8u; ++d) {
            pack_tile(d, cb_tmp8);
        }
        cb_push_back(cb_tmp8, 8);
        tile_regs_release();

        matmul_init(cb_p, cb_v, 0);
        tile_regs_acquire();
        for (uint32_t j = 0u; j < 4u; ++j) {
            cb_wait_front(cb_v, 8);
            for (uint32_t d = 0u; d < 8u; ++d) {
                matmul_tiles(cb_p, cb_v, j, d, d);
            }
            cb_pop_front(cb_v, 8);
        }
        tile_regs_commit();
        tile_regs_wait();
        cb_reserve_back(cb_o, 8);
        for (uint32_t d = 0u; d < 8u; ++d) {
            pack_tile(d, cb_o);
        }
        cb_push_back(cb_o, 8);
        tile_regs_release();

        cb_wait_front(cb_tmp8, 8);
        cb_wait_front(cb_o, 8);
        add_init(cb_tmp8, cb_o);
        tile_regs_acquire();
        for (uint32_t d = 0u; d < 8u; ++d) {
            add_tiles(cb_tmp8, cb_o, d, d, d);
        }
        tile_regs_commit();
        tile_regs_wait();
        cb_pop_front(cb_tmp8, 8);
        cb_pop_front(cb_o, 8);
        cb_reserve_back(cb_o, 8);
        for (uint32_t d = 0u; d < 8u; ++d) {
            pack_tile(d, cb_o);
        }
        cb_push_back(cb_o, 8);
        tile_regs_release();
    }
    cb_pop_front(cb_p, 4);
    first_blk = 0u;
}

static inline void finalize_o_gate_8(
    tt::CBIndex cb_o,
    tt::CBIndex cb_l,
    tt::CBIndex cb_gate,
    tt::CBIndex cb_tmp8,
    tt::CBIndex cb_out) {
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
    cb_wait_front(cb_o, 8);
    mul_bcast_cols_init(cb_o, cb_l);
    tile_regs_acquire();
    for (uint32_t d = 0u; d < 8u; ++d) {
        mul_tiles_bcast_cols(cb_o, cb_l, d, 0, d);
    }
    tile_regs_commit();
    tile_regs_wait();
    cb_pop_front(cb_o, 8);
    cb_pop_front(cb_l, 1);
    cb_reserve_back(cb_tmp8, 8);
    for (uint32_t d = 0u; d < 8u; ++d) {
        pack_tile(d, cb_tmp8);
    }
    cb_push_back(cb_tmp8, 8);
    tile_regs_release();

    cb_wait_front(cb_gate, 8);
    copy_init(cb_gate);
    tile_regs_acquire();
    for (uint32_t d = 0u; d < 8u; ++d) {
        copy_tile(cb_gate, d, d);
    }
    sigmoid_tile_init();
    for (uint32_t d = 0u; d < 8u; ++d) {
        sigmoid_tile(d);
    }
    tile_regs_commit();
    tile_regs_wait();
    cb_pop_front(cb_gate, 8);
    cb_reserve_back(cb_o, 8);
    for (uint32_t d = 0u; d < 8u; ++d) {
        pack_tile(d, cb_o);
    }
    cb_push_back(cb_o, 8);
    tile_regs_release();

    cb_wait_front(cb_tmp8, 8);
    cb_wait_front(cb_o, 8);
    mul_init(cb_tmp8, cb_o);
    tile_regs_acquire();
    for (uint32_t d = 0u; d < 8u; ++d) {
        mul_tiles(cb_tmp8, cb_o, d, d, d);
    }
    tile_regs_commit();
    tile_regs_wait();
    cb_pop_front(cb_tmp8, 8);
    cb_pop_front(cb_o, 8);
    cb_reserve_back(cb_out, 8);
    for (uint32_t d = 0u; d < 8u; ++d) {
        pack_tile(d, cb_out);
    }
    cb_push_back(cb_out, 8);
    tile_regs_release();
}

void kernel_main() {
    constexpr uint32_t mode = get_compile_time_arg_val(0);
    if constexpr (mode == 1u) {
        return;
    } else if constexpr (mode == 2u) {
        uint32_t mt_rt = get_arg_val<uint32_t>(0);
        constexpr tt::CBIndex cb_x = tt::CBIndex::c_0;
        constexpr tt::CBIndex cb_w = tt::CBIndex::c_1;
        constexpr tt::CBIndex cb_cs = tt::CBIndex::c_2;
        constexpr tt::CBIndex cb_inv = tt::CBIndex::c_3;
        constexpr tt::CBIndex cb_out = tt::CBIndex::c_16;
        constexpr tt::CBIndex cb_tmp = tt::CBIndex::c_29;
        constexpr tt::CBIndex cb_acc = tt::CBIndex::c_30;
        constexpr tt::CBIndex cb_norm = tt::CBIndex::c_31;

        compute_kernel_hw_startup<SrcOrder::Reverse>(cb_x, cb_w, cb_out);
        cb_wait_front(cb_inv, 1);
        for (uint32_t tm = 0u; tm < mt_rt; ++tm) {
            rmsnorm_rope_8(cb_x, cb_w, cb_cs, cb_inv, cb_tmp, cb_acc, cb_norm, cb_out);
        }
        return;
    } else if constexpr (mode == 0u || mode == 3u) {
        uint32_t tm_start = 0u;
        uint32_t tm_cnt = 0u;
        uint32_t mt_rt_arg = 0u;
        uint32_t sync_l1_addr = 0u;
        if constexpr (mode == 0u) {
            tm_start = 0u;
            tm_cnt = get_arg_val<uint32_t>(0);
            sync_l1_addr = get_arg_val<uint32_t>(2);
        } else {
            tm_start = get_arg_val<uint32_t>(0);
            tm_cnt = get_arg_val<uint32_t>(1);
            mt_rt_arg = get_arg_val<uint32_t>(2);
            sync_l1_addr = get_arg_val<uint32_t>(3);
        }

        volatile uint32_t* sp = reinterpret_cast<volatile uint32_t*>(sync_l1_addr);
        uint32_t v;
        while ((v = sp[0]) == 0u) {
            asm volatile("fence" ::: "memory");
        }
        uint32_t packed = v & 0x7FFFFFFFu;
        uint32_t has_part_past = packed & 1u;
        uint32_t n_past_blks = packed >> 1;
        uint32_t n_full_past = n_past_blks - has_part_past;
#if defined(TRISC_UNPACK)
        sp[16] = 1u;
#elif defined(TRISC_MATH)
        sp[32] = 1u;
#elif defined(TRISC_PACK)
        sp[48] = 1u;
#endif

        constexpr tt::CBIndex cb_x = tt::CBIndex::c_0;
        constexpr tt::CBIndex cb_w = tt::CBIndex::c_1;
        constexpr tt::CBIndex cb_cs = tt::CBIndex::c_2;
        constexpr tt::CBIndex cb_inv = tt::CBIndex::c_3;
        constexpr tt::CBIndex cb_ones = tt::CBIndex::c_4;
        constexpr tt::CBIndex cb_k_blk = tt::CBIndex::c_5;
        constexpr tt::CBIndex cb_v_blk = tt::CBIndex::c_6;
        constexpr tt::CBIndex cb_mask = tt::CBIndex::c_7;
        constexpr tt::CBIndex cb_mp = tt::CBIndex::c_8;
        constexpr tt::CBIndex cb_mn = tt::CBIndex::c_9;
        constexpr tt::CBIndex cb_out = tt::CBIndex::c_16;
        constexpr tt::CBIndex cb_sc = tt::CBIndex::c_17;
        constexpr tt::CBIndex cb_kr_fb = tt::CBIndex::c_18;
        constexpr tt::CBIndex cb_q = tt::CBIndex::c_24;
        constexpr tt::CBIndex cb_o = tt::CBIndex::c_25;
        constexpr tt::CBIndex cb_l = tt::CBIndex::c_26;
        constexpr tt::CBIndex cb_alpha = tt::CBIndex::c_27;
        constexpr tt::CBIndex cb_p = tt::CBIndex::c_28;
        constexpr tt::CBIndex cb_tmp = tt::CBIndex::c_29;
        constexpr tt::CBIndex cb_acc = tt::CBIndex::c_30;
        constexpr tt::CBIndex cb_tmp8 = tt::CBIndex::c_31;

        compute_kernel_hw_startup<SrcOrder::Reverse>(cb_q, cb_k_blk, cb_out);
        cb_wait_front(cb_inv, 1);
        cb_wait_front(cb_ones, 1);

        if constexpr (mode == 0u) {
            uint32_t tm_end = tm_start + tm_cnt;
            for (uint32_t tm = tm_start; tm < tm_end; ++tm) {
                rmsnorm_rope_8(cb_x, cb_w, cb_cs, cb_inv, cb_tmp, cb_acc, cb_tmp8, cb_q);
                cb_wait_front(cb_q, 8);
                uint32_t first_blk = 1u;
                for (uint32_t blk = 0u; blk < n_past_blks; ++blk) {
                    uint32_t hm = (has_part_past != 0u && blk == n_full_past) ? 1u : 0u;
                    flash_step_8(cb_q, cb_k_blk, cb_v_blk, cb_ones, cb_mask, cb_sc, cb_mp, cb_mn, cb_o, cb_l, cb_alpha, cb_p, cb_tmp, cb_acc, cb_tmp8, hm, first_blk);
                }
                for (uint32_t tm_k = 0u; tm_k <= tm; ++tm_k) {
                    rmsnorm_rope_8(cb_x, cb_w, cb_cs, cb_inv, cb_tmp, cb_acc, cb_tmp8, cb_kr_fb);
                    uint32_t hm = (tm_k == tm) ? 1u : 0u;
                    flash_step_8(cb_q, cb_k_blk, cb_v_blk, cb_ones, cb_mask, cb_sc, cb_mp, cb_mn, cb_o, cb_l, cb_alpha, cb_p, cb_tmp, cb_acc, cb_tmp8, hm, first_blk);
                }
                cb_wait_front(cb_mp, 1);
                cb_pop_front(cb_mp, 1);
                cb_pop_front(cb_q, 8);
                finalize_o_gate_8(cb_o, cb_l, cb_x, cb_tmp8, cb_out);
            }
        } else {
            uint32_t grp_id = tm_start;
            uint32_t n_grp = tm_cnt;
            uint32_t past_b4 = n_full_past & ~3u;
            for (uint32_t row = 0u; row * n_grp < mt_rt_arg; ++row) {
                uint32_t tm = ((row & 1u) == 0u) ? (row * n_grp + grp_id) : (row * n_grp + (n_grp - 1u - grp_id));
                if (tm >= mt_rt_arg) {
                    continue;
                }
                rmsnorm_rope_8(cb_x, cb_w, cb_cs, cb_inv, cb_tmp, cb_acc, cb_tmp8, cb_q);
                cb_wait_front(cb_q, 8);
                uint32_t first_blk = 1u;
                for (uint32_t blk = 0u; blk < past_b4; blk += 4u) {
                    flash_step_8_x4(cb_q, cb_k_blk, cb_v_blk, cb_ones, cb_sc, cb_mp, cb_mn, cb_o, cb_l, cb_alpha, cb_p, cb_tmp, cb_acc, cb_tmp8, first_blk);
                }
                for (uint32_t blk = past_b4; blk < n_past_blks; ++blk) {
                    uint32_t hm = (has_part_past != 0u && blk == n_full_past) ? 1u : 0u;
                    flash_step_8(cb_q, cb_k_blk, cb_v_blk, cb_ones, cb_mask, cb_sc, cb_mp, cb_mn, cb_o, cb_l, cb_alpha, cb_p, cb_tmp, cb_acc, cb_tmp8, hm, first_blk);
                }
                uint32_t cur_b4 = tm & ~3u;
                for (uint32_t tm_k = 0u; tm_k < cur_b4; tm_k += 4u) {
                    flash_step_8_x4(cb_q, cb_k_blk, cb_v_blk, cb_ones, cb_sc, cb_mp, cb_mn, cb_o, cb_l, cb_alpha, cb_p, cb_tmp, cb_acc, cb_tmp8, first_blk);
                }
                for (uint32_t tm_k = cur_b4; tm_k <= tm; ++tm_k) {
                    uint32_t hm = (tm_k == tm) ? 1u : 0u;
                    flash_step_8(cb_q, cb_k_blk, cb_v_blk, cb_ones, cb_mask, cb_sc, cb_mp, cb_mn, cb_o, cb_l, cb_alpha, cb_p, cb_tmp, cb_acc, cb_tmp8, hm, first_blk);
                }
                cb_wait_front(cb_mp, 1);
                cb_pop_front(cb_mp, 1);
                cb_pop_front(cb_q, 8);
                finalize_o_gate_8(cb_o, cb_l, cb_x, cb_tmp8, cb_out);
            }
        }
    }
}
