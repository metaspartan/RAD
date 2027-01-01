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
#include "api/compute/eltwise_unary/rsqrt.h"
#include "api/compute/eltwise_unary/recip.h"
#include "api/compute/eltwise_unary/exp.h"
#include "api/compute/eltwise_unary/activations.h"
#include "api/compute/eltwise_unary/binop_with_scalar.h"
#include "api/compute/pack.h"
#include "api/compute/compute_kernel_hw_startup.h"

static __attribute__((noinline)) void reconfig_rev(tt::CBIndex cb0, tt::CBIndex cb1) {
    reconfig_data_format<SrcOrder::Reverse>(cb0, cb1);
}

static __attribute__((noinline)) void reconfig_reg(tt::CBIndex cb0, tt::CBIndex cb1) {
    reconfig_data_format<SrcOrder::Regular>(cb0, cb1);
}

static __attribute__((noinline)) void mul_bcast_rows_inplace(tt::CBIndex cb_a, tt::CBIndex cb_b, uint32_t n) {
    for (uint32_t j = 0u; j < n; ++j) {
        cb_wait_front(cb_a, 1);
        cb_wait_front(cb_b, 1);
        mul_bcast_rows_init(cb_a, cb_b);
        tile_regs_acquire();
        mul_tiles_bcast_rows(cb_a, cb_b, 0, 0, 0);
        tile_regs_commit();
        tile_regs_wait();
        cb_pop_front(cb_a, 1);
        cb_pop_front(cb_b, 1);
        cb_reserve_back(cb_a, 1);
        pack_tile(0, cb_a);
        cb_push_back(cb_a, 1);
        tile_regs_release();
    }
}

static __attribute__((noinline)) void update_max_alpha(
    tt::CBIndex cb_mp,
    tt::CBIndex cb_tmp,
    tt::CBIndex cb_mn,
    tt::CBIndex cb_alpha
) {
    cb_wait_front(cb_mp, 1);
    cb_wait_front(cb_tmp, 1);
    copy_init(cb_mp);
    tile_regs_acquire();
    copy_tile(cb_mp, 0, 0);
    copy_tile(cb_tmp, 0, 1);
    binary_max_tile_init();
    binary_max_tile(0, 1, 2);
    sub_binary_tile_init();
    sub_binary_tile(0, 2, 0);
    exp_tile_init();
    exp_tile(0);
    tile_regs_commit();
    tile_regs_wait();
    cb_pop_front(cb_mp, 1);
    cb_pop_front(cb_tmp, 1);
    cb_reserve_back(cb_mn, 1);
    cb_reserve_back(cb_mp, 1);
    cb_reserve_back(cb_alpha, 1);
    pack_tile(2, cb_mn);
    pack_tile(2, cb_mp);
    pack_tile(0, cb_alpha);
    cb_push_back(cb_mn, 1);
    cb_push_back(cb_mp, 1);
    cb_push_back(cb_alpha, 1);
    tile_regs_release();
}

static __attribute__((noinline)) void update_l_acc(
    tt::CBIndex cb_l,
    tt::CBIndex cb_alpha,
    tt::CBIndex cb_acc,
    tt::CBIndex cb_tmp
) {
    (void)cb_tmp;
    cb_wait_front(cb_l, 1);
    cb_wait_front(cb_alpha, 1);
    cb_wait_front(cb_acc, 1);
    mul_init(cb_l, cb_alpha);
    tile_regs_acquire();
    mul_tiles(cb_l, cb_alpha, 0, 0, 0);
    copy_init(cb_acc);
    copy_tile(cb_acc, 0, 1);
    add_binary_tile_init();
    add_binary_tile(0, 1, 0);
    tile_regs_commit();
    tile_regs_wait();
    cb_pop_front(cb_l, 1);
    cb_pop_front(cb_acc, 1);
    cb_reserve_back(cb_l, 1);
    pack_tile(0, cb_l);
    cb_push_back(cb_l, 1);
    tile_regs_release();
}

static __attribute__((noinline)) void rescale_o_8(
    tt::CBIndex cb_o,
    tt::CBIndex cb_alpha,
    tt::CBIndex cb_tmp8
) {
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
}

static __attribute__((noinline)) void add_o_8(
    tt::CBIndex cb_a,
    tt::CBIndex cb_b
) {
    cb_wait_front(cb_a, 8);
    cb_wait_front(cb_b, 8);
    add_init(cb_a, cb_b);
    tile_regs_acquire();
    for (uint32_t d = 0u; d < 8u; ++d) {
        add_tiles(cb_a, cb_b, d, d, d);
    }
    tile_regs_commit();
    tile_regs_wait();
    cb_pop_front(cb_a, 8);
    cb_pop_front(cb_b, 8);
    cb_reserve_back(cb_b, 8);
    for (uint32_t d = 0u; d < 8u; ++d) {
        pack_tile(d, cb_b);
    }
    cb_push_back(cb_b, 8);
    tile_regs_release();
}

static __attribute__((noinline)) void sq_sum_8_to_1(
    tt::CBIndex cb_x,
    tt::CBIndex cb_norm,
    tt::CBIndex cb_tmp
) {
    (void)cb_norm;
    mul_init(cb_x, cb_x);
    tile_regs_acquire();
    for (uint32_t d = 0u; d < 8u; ++d) {
        mul_tiles(cb_x, cb_x, d, d, d);
    }
    add_binary_tile_init();
    for (uint32_t d = 0u; d < 4u; ++d) {
        add_binary_tile(d, d + 4u, d);
    }
    add_binary_tile(0u, 2u, 0u);
    add_binary_tile(1u, 3u, 1u);
    add_binary_tile(0u, 1u, 0u);
    tile_regs_commit();
    tile_regs_wait();
    cb_reserve_back(cb_tmp, 1);
    pack_tile(0, cb_tmp);
    cb_push_back(cb_tmp, 1);
    tile_regs_release();
}

static __attribute__((noinline)) void combine_rope_2(
    tt::CBIndex cb_cs_raw,
    tt::CBIndex cb_cs_out
) {
    cb_wait_front(cb_cs_raw, 4);
    mul_init(cb_cs_raw, cb_cs_raw);
    tile_regs_acquire();
    mul_tiles(cb_cs_raw, cb_cs_raw, 0u, 2u, 0u);
    mul_tiles(cb_cs_raw, cb_cs_raw, 1u, 3u, 1u);
    mul_tiles(cb_cs_raw, cb_cs_raw, 1u, 2u, 2u);
    mul_tiles(cb_cs_raw, cb_cs_raw, 0u, 3u, 3u);
    sub_binary_tile_init();
    sub_binary_tile(0u, 1u, 0u);
    add_binary_tile_init();
    add_binary_tile(2u, 3u, 2u);
    tile_regs_commit();
    tile_regs_wait();
    cb_reserve_back(cb_cs_out, 2);
    pack_tile(0u, cb_cs_out);
    pack_tile(2u, cb_cs_out);
    cb_push_back(cb_cs_out, 2);
    tile_regs_release();
    cb_pop_front(cb_cs_raw, 4);
}

static __attribute__((noinline)) void rmsnorm_rope_8(
    tt::CBIndex cb_x,
    tt::CBIndex cb_w,
    tt::CBIndex cb_cs_raw,
    tt::CBIndex cb_cs_comb,
    tt::CBIndex cb_inv,
    tt::CBIndex cb_tmp,
    tt::CBIndex cb_acc,
    tt::CBIndex cb_norm,
    tt::CBIndex cb_dst
) {
    combine_rope_2(cb_cs_raw, cb_cs_comb);

    cb_wait_front(cb_x, 8);
    cb_wait_front(cb_w, 8);
    cb_wait_front(cb_cs_comb, 2);

    sq_sum_8_to_1(cb_x, cb_norm, cb_tmp);

    cb_wait_front(cb_tmp, 1);
    reduce_init<PoolType::SUM, ReduceDim::REDUCE_ROW>(cb_tmp, cb_inv, cb_acc);
    tile_regs_acquire();
    reduce_tile<PoolType::SUM, ReduceDim::REDUCE_ROW>(cb_tmp, cb_inv, 0, 0, 0);
    binop_with_scalar_tile_init();
    add_unary_tile(0, 0x358637BDu);
    rsqrt_tile_init();
    rsqrt_tile(0);
    tile_regs_commit();
    tile_regs_wait();
    cb_pop_front(cb_tmp, 1);
    cb_reserve_back(cb_acc, 1);
    pack_tile(0, cb_acc);
    cb_push_back(cb_acc, 1);
    tile_regs_release();
    reduce_uninit();

    cb_wait_front(cb_acc, 1);
    rescale_o_8(cb_x, cb_acc, cb_norm);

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
    cb_reserve_back(cb_norm, 2);
    pack_tile(0, cb_norm);
    pack_tile(1, cb_norm);
    cb_push_back(cb_norm, 2);
    cb_reserve_back(cb_dst, 8);
    for (uint32_t d = 2u; d < 8u; ++d) {
        pack_tile<true>(d, cb_dst, d);
    }
    tile_regs_release();

    cb_wait_front(cb_norm, 2);
    mul_init(cb_norm, cb_cs_comb);
    tile_regs_acquire();
    mul_tiles(cb_norm, cb_cs_comb, 0, 0, 0);
    mul_tiles(cb_norm, cb_cs_comb, 1, 1, 1);
    mul_tiles(cb_norm, cb_cs_comb, 0, 1, 2);
    mul_tiles(cb_norm, cb_cs_comb, 1, 0, 3);
    sub_binary_tile_init();
    sub_binary_tile(0, 1, 0);
    add_binary_tile_init();
    add_binary_tile(2, 3, 2);
    tile_regs_commit();
    tile_regs_wait();
    pack_tile<true>(0, cb_dst, 0);
    pack_tile<true>(2, cb_dst, 1);
    cb_push_back(cb_dst, 8);
    tile_regs_release();

    cb_pop_front(cb_norm, 2);
    cb_reserve_back(cb_norm, 6);
    cb_push_back(cb_norm, 6);
    cb_wait_front(cb_norm, 6);
    cb_pop_front(cb_norm, 6);
    cb_pop_front(cb_cs_comb, 2);
}

static __attribute__((noinline)) void fwht_rotate_8(
    tt::CBIndex cb_in,
    tt::CBIndex cb_fwht,
    uint32_t h_tile_idx,
    tt::CBIndex cb_dst,
    bool pack_bfp4,
    tt::CBIndex cb_bf16_ref
) {
    cb_wait_front(cb_in, 8);
    matmul_init(cb_in, cb_fwht, 0);
    tile_regs_acquire();
    for (uint32_t d = 0u; d < 8u; ++d) {
        matmul_tiles(cb_in, cb_fwht, d, h_tile_idx, d);
    }
    tile_regs_commit();
    tile_regs_wait();
    if (pack_bfp4) {
        pack_reconfig_data_format(cb_dst);
    }
    cb_reserve_back(cb_dst, 8);
    for (uint32_t d = 0u; d < 8u; ++d) {
        pack_tile(d, cb_dst);
    }
    cb_push_back(cb_dst, 8);
    if (pack_bfp4) {
        pack_reconfig_data_format(cb_bf16_ref);
    }
    tile_regs_release();
    cb_pop_front(cb_in, 8);
}

static __attribute__((noinline)) void tq3_norm_8(
    tt::CBIndex cb_in,
    tt::CBIndex cb_inv,
    tt::CBIndex cb_tmp,
    tt::CBIndex cb_acc,
    tt::CBIndex cb_norm,
    tt::CBIndex cb_out_norm,
    tt::CBIndex cb_out_sigma
) {
    cb_wait_front(cb_in, 8);
    sq_sum_8_to_1(cb_in, cb_norm, cb_tmp);

    cb_wait_front(cb_tmp, 1);
    reduce_init<PoolType::SUM, ReduceDim::REDUCE_ROW>(cb_tmp, cb_inv, cb_acc);
    tile_regs_acquire();
    reduce_tile<PoolType::SUM, ReduceDim::REDUCE_ROW>(cb_tmp, cb_inv, 0, 0, 0);
    binop_with_scalar_tile_init();
    add_unary_tile(0, 0x358637BDu);
    sqrt_tile_init();
    sqrt_tile(0);
    tile_regs_commit();
    tile_regs_wait();
    cb_pop_front(cb_tmp, 1);
    cb_reserve_back(cb_out_sigma, 1);
    pack_tile(0, cb_out_sigma);
    cb_push_back(cb_out_sigma, 1);
    cb_reserve_back(cb_acc, 1);
    pack_tile(0, cb_acc);
    cb_push_back(cb_acc, 1);
    tile_regs_release();
    reduce_uninit();

    cb_wait_front(cb_acc, 1);
    copy_init(cb_acc);
    tile_regs_acquire();
    copy_tile(cb_acc, 0, 0);
    recip_tile_init();
    recip_tile(0);
    tile_regs_commit();
    tile_regs_wait();
    cb_pop_front(cb_acc, 1);
    cb_reserve_back(cb_acc, 1);
    pack_tile(0, cb_acc);
    cb_push_back(cb_acc, 1);
    tile_regs_release();

    cb_wait_front(cb_acc, 1);
    rescale_o_8(cb_in, cb_acc, cb_out_norm);
}

static __attribute__((noinline)) void reduce_p_sum_step(
    tt::CBIndex cb_src,
    tt::CBIndex cb_ones,
    tt::CBIndex cb_l,
    tt::CBIndex cb_alpha,
    tt::CBIndex cb_acc,
    tt::CBIndex cb_tmp,
    uint32_t first_blk,
    uint32_t pop_src
) {
    cb_wait_front(cb_src, 1);
    reduce_init<PoolType::SUM, ReduceDim::REDUCE_ROW>(cb_src, cb_ones, cb_acc);
    tile_regs_acquire();
    reduce_tile<PoolType::SUM, ReduceDim::REDUCE_ROW>(cb_src, cb_ones, 0, 0, 0);
    tile_regs_commit();
    tile_regs_wait();
    if (pop_src != 0u) {
        cb_pop_front(cb_src, 1);
    }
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
        update_l_acc(cb_l, cb_alpha, cb_acc, cb_tmp);
    }
}

template <uint32_t KV_MODE>
static __attribute__((noinline)) void flash_step_8(
    tt::CBIndex cb_q,
    tt::CBIndex cb_k,
    tt::CBIndex cb_v,
    tt::CBIndex cb_k_sc,
    tt::CBIndex cb_v_sc,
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
    uint32_t& first_blk
) {
    cb_wait_front(cb_k, 8);
    if constexpr (KV_MODE == 4u) {
        reconfig_rev(cb_q, cb_k);
    }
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
    if constexpr (KV_MODE == 4u) {
        reconfig_reg(cb_sc, cb_sc);
    }

    if constexpr (KV_MODE == 3u) {
        mul_bcast_rows_inplace(cb_sc, cb_k_sc, 1u);
    }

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
        update_max_alpha(cb_mp, cb_tmp, cb_mn, cb_alpha);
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

    reduce_p_sum_step(cb_p, cb_ones, cb_l, cb_alpha, cb_acc, cb_tmp, first_blk, 0u);

    if constexpr (KV_MODE == 3u) {
        mul_bcast_rows_inplace(cb_p, cb_v_sc, 1u);
        cb_wait_front(cb_p, 1);
    }

    (void)cb_tmp8;
    if (!first_blk) {
        cb_wait_front(cb_o, 8);
        mul_bcast_cols_init(cb_o, cb_alpha);
        tile_regs_acquire();
        for (uint32_t d = 0u; d < 8u; ++d) {
            mul_tiles_bcast_cols(cb_o, cb_alpha, d, 0, d);
        }
        cb_pop_front(cb_o, 8);
        cb_pop_front(cb_alpha, 1);
    } else {
        tile_regs_acquire();
    }

    cb_wait_front(cb_v, 8);
    if constexpr (KV_MODE == 4u) {
        reconfig_rev(cb_p, cb_v);
    }
    matmul_init(cb_p, cb_v, 0);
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
    if constexpr (KV_MODE == 4u) {
        reconfig_reg(cb_o, cb_o);
    }

    cb_pop_front(cb_p, 1);
    cb_pop_front(cb_v, 8);
    first_blk = 0u;
}

template <uint32_t KV_MODE>
static __attribute__((noinline)) void flash_step_8_x4(
    tt::CBIndex cb_q,
    tt::CBIndex cb_k,
    tt::CBIndex cb_v,
    tt::CBIndex cb_k_sc,
    tt::CBIndex cb_v_sc,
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
    uint32_t& first_blk
) {
    cb_wait_front(cb_k, 32);
    if constexpr (KV_MODE == 4u) {
        reconfig_rev(cb_q, cb_k);
    }
    matmul_init(cb_q, cb_k, 1);
    tile_regs_acquire();
    for (uint32_t j = 0u; j < 4u; ++j) {
        uint32_t kb = j << 3;
        for (uint32_t d = 0u; d < 8u; ++d) {
            matmul_tiles(cb_q, cb_k, d, kb + d, j);
        }
    }
    binop_with_scalar_tile_init();
    for (uint32_t j = 0u; j < 4u; ++j) {
        mul_unary_tile(j, 0x3D800000u);
    }
    tile_regs_commit();
    tile_regs_wait();
    cb_pop_front(cb_k, 32);
    cb_reserve_back(cb_sc, 4);
    for (uint32_t j = 0u; j < 4u; ++j) {
        pack_tile(j, cb_sc);
    }
    cb_push_back(cb_sc, 4);
    tile_regs_release();
    if constexpr (KV_MODE == 4u) {
        reconfig_reg(cb_sc, cb_sc);
    }

    if constexpr (KV_MODE == 3u) {
        mul_bcast_rows_inplace(cb_sc, cb_k_sc, 4u);
    }

    cb_wait_front(cb_sc, 4);
    reduce_init<PoolType::MAX, ReduceDim::REDUCE_ROW>(cb_sc, cb_ones, cb_tmp);
    tile_regs_acquire();
    for (uint32_t j = 0u; j < 4u; ++j) {
        reduce_tile<PoolType::MAX, ReduceDim::REDUCE_ROW>(cb_sc, cb_ones, j, 0, j);
    }
    binary_max_tile_init();
    binary_max_tile(0, 1, 0);
    binary_max_tile(2, 3, 2);
    binary_max_tile(0, 2, 0);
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
        update_max_alpha(cb_mp, cb_tmp, cb_mn, cb_alpha);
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

    reduce_p_sum_step(cb_tmp, cb_ones, cb_l, cb_alpha, cb_acc, cb_tmp, first_blk, 1u);

    (void)cb_tmp8;
    if constexpr (KV_MODE == 3u) {
        mul_bcast_rows_inplace(cb_p, cb_v_sc, 4u);
        cb_wait_front(cb_p, 4);
    }

    if (!first_blk) {
        cb_wait_front(cb_o, 8);
        mul_bcast_cols_init(cb_o, cb_alpha);
        tile_regs_acquire();
        for (uint32_t d = 0u; d < 8u; ++d) {
            mul_tiles_bcast_cols(cb_o, cb_alpha, d, 0, d);
        }
        cb_pop_front(cb_o, 8);
        cb_pop_front(cb_alpha, 1);
    } else {
        tile_regs_acquire();
    }

    cb_wait_front(cb_v, 32);
    if constexpr (KV_MODE == 4u) {
        reconfig_rev(cb_p, cb_v);
    }
    matmul_block_init(cb_p, cb_v, false, 8u, 1u, 4u);
    for (uint32_t j = 0u; j < 4u; ++j) {
        matmul_block(cb_p, cb_v, j, j << 3, 0u, false, 8u, 1u, 4u);
    }
    tile_regs_commit();
    tile_regs_wait();
    cb_pop_front(cb_v, 32);
    cb_reserve_back(cb_o, 8);
    for (uint32_t d = 0u; d < 8u; ++d) {
        pack_tile(d, cb_o);
    }
    cb_push_back(cb_o, 8);
    tile_regs_release();
    if constexpr (KV_MODE == 4u) {
        reconfig_reg(cb_o, cb_o);
    }

    cb_pop_front(cb_p, 4);
    first_blk = 0u;
}

template <uint32_t KV_MODE>
static __attribute__((noinline)) void finalize_o_gate_8(
    tt::CBIndex cb_o,
    tt::CBIndex cb_l,
    tt::CBIndex cb_gate,
    tt::CBIndex cb_fwht,
    tt::CBIndex cb_tmp8,
    tt::CBIndex cb_out
) {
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
    rescale_o_8(cb_o, cb_l, cb_tmp8);

    tt::CBIndex cb_val_src = cb_tmp8;
    tt::CBIndex cb_sig_dst = cb_o;
    if constexpr (KV_MODE != 0u) {
        fwht_rotate_8(cb_tmp8, cb_fwht, 1u, cb_o, false, cb_o);
        cb_val_src = cb_o;
        cb_sig_dst = cb_tmp8;
    }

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
    cb_reserve_back(cb_sig_dst, 8);
    for (uint32_t d = 0u; d < 8u; ++d) {
        pack_tile(d, cb_sig_dst);
    }
    cb_push_back(cb_sig_dst, 8);
    tile_regs_release();

    cb_wait_front(cb_val_src, 8);
    cb_wait_front(cb_sig_dst, 8);
    mul_init(cb_val_src, cb_sig_dst);
    tile_regs_acquire();
    for (uint32_t d = 0u; d < 8u; ++d) {
        mul_tiles(cb_val_src, cb_sig_dst, d, d, d);
    }
    tile_regs_commit();
    tile_regs_wait();
    cb_pop_front(cb_val_src, 8);
    cb_pop_front(cb_sig_dst, 8);
    pack_reconfig_data_format(cb_out);
    cb_reserve_back(cb_out, 8);
    for (uint32_t d = 0u; d < 8u; ++d) {
        pack_tile(d, cb_out);
    }
    cb_push_back(cb_out, 8);
    pack_reconfig_data_format(cb_o);
    tile_regs_release();
}

template <uint32_t COND, uint32_t IDX>
static constexpr uint32_t opt_gqa_c_ct_arg() {
    if constexpr (COND != 0u) {
        return get_compile_time_arg_val((COND - COND) + IDX);
    } else {
        return 0u;
    }
}

void kernel_main() {
    constexpr uint32_t mode = get_compile_time_arg_val(0);
    constexpr uint32_t is_kv_sender = opt_gqa_c_ct_arg<((mode == 0u || mode == 4u) ? 1u : 0u), 1u>();
    constexpr uint32_t kv_raw = opt_gqa_c_ct_arg<((mode == 0u || mode == 4u) ? 1u : 0u), 2u>()
        + opt_gqa_c_ct_arg<((mode == 2u || mode == 3u || mode == 5u) ? 1u : 0u), 1u>();
    constexpr uint32_t kv_mode = kv_raw & 15u;
    constexpr uint32_t use_qsa = (kv_raw >> 4) & 1u;
    constexpr uint32_t is_split0 = opt_gqa_c_ct_arg<(mode == 4u ? 1u : 0u), 3u>();

    if constexpr (mode == 1u) {
        return;
    } else if constexpr (mode == 2u) {
        uint32_t mt_rt = get_arg_val<uint32_t>(0);
        constexpr tt::CBIndex cb_x = tt::CBIndex::c_0;
        constexpr tt::CBIndex cb_w = tt::CBIndex::c_1;
        constexpr tt::CBIndex cb_cs = tt::CBIndex::c_2;
        constexpr tt::CBIndex cb_inv = tt::CBIndex::c_3;
        constexpr tt::CBIndex cb_vin = tt::CBIndex::c_4;
        constexpr tt::CBIndex cb_fwht = tt::CBIndex::c_15;
        constexpr tt::CBIndex cb_k_out = tt::CBIndex::c_16;
        constexpr tt::CBIndex cb_v_out = tt::CBIndex::c_17;
        constexpr tt::CBIndex cb_sc_out = tt::CBIndex::c_18;
        constexpr tt::CBIndex cb_cs_comb = tt::CBIndex::c_19;
        constexpr tt::CBIndex cb_rot = tt::CBIndex::c_24;
        constexpr tt::CBIndex cb_tmp = tt::CBIndex::c_29;
        constexpr tt::CBIndex cb_acc = tt::CBIndex::c_30;
        constexpr tt::CBIndex cb_norm = tt::CBIndex::c_31;

        compute_kernel_hw_startup<SrcOrder::Reverse>(cb_x, cb_w, cb_norm);
        cb_wait_front(cb_inv, 1);
        if constexpr (kv_mode != 0u) {
            cb_wait_front(cb_fwht, 2);
        }
        for (uint32_t tm = 0u; tm < mt_rt; ++tm) {
            if constexpr (kv_mode == 0u) {
                rmsnorm_rope_8(cb_x, cb_w, cb_cs, cb_cs_comb, cb_inv, cb_tmp, cb_acc, cb_norm, cb_k_out);
            } else if constexpr (kv_mode == 4u) {
                rmsnorm_rope_8(cb_x, cb_w, cb_cs, cb_cs_comb, cb_inv, cb_tmp, cb_acc, cb_norm, cb_rot);
                fwht_rotate_8(cb_rot, cb_fwht, 0u, cb_k_out, true, cb_norm);
                fwht_rotate_8(cb_vin, cb_fwht, 0u, cb_v_out, true, cb_norm);
            } else {
                rmsnorm_rope_8(cb_x, cb_w, cb_cs, cb_cs_comb, cb_inv, cb_tmp, cb_acc, cb_norm, cb_rot);
                fwht_rotate_8(cb_rot, cb_fwht, 0u, cb_rot, false, cb_norm);
                tq3_norm_8(cb_rot, cb_inv, cb_tmp, cb_acc, cb_norm, cb_k_out, cb_sc_out);
                fwht_rotate_8(cb_vin, cb_fwht, 0u, cb_rot, false, cb_norm);
                tq3_norm_8(cb_rot, cb_inv, cb_tmp, cb_acc, cb_norm, cb_v_out, cb_sc_out);
            }
        }
        if constexpr (kv_mode != 0u) {
            cb_pop_front(cb_fwht, 2);
        }
        return;
    } else if constexpr (mode == 5u) {
        uint32_t n_splits = get_arg_val<uint32_t>(0);
        constexpr tt::CBIndex cb_m_in = tt::CBIndex::c_0;
        constexpr tt::CBIndex cb_l_in = tt::CBIndex::c_1;
        constexpr tt::CBIndex cb_o_in = tt::CBIndex::c_2;
        constexpr tt::CBIndex cb_gate = tt::CBIndex::c_3;
        constexpr tt::CBIndex cb_mn = tt::CBIndex::c_9;
        constexpr tt::CBIndex cb_fwht = tt::CBIndex::c_15;
        constexpr tt::CBIndex cb_out = tt::CBIndex::c_16;
        constexpr tt::CBIndex cb_o_acc = tt::CBIndex::c_25;
        constexpr tt::CBIndex cb_l_acc = tt::CBIndex::c_26;
        constexpr tt::CBIndex cb_alpha = tt::CBIndex::c_27;
        constexpr tt::CBIndex cb_tmp = tt::CBIndex::c_29;
        constexpr tt::CBIndex cb_tmp8 = tt::CBIndex::c_31;

        compute_kernel_hw_startup<SrcOrder::Reverse>(cb_m_in, cb_l_in, cb_out);
        if constexpr (kv_mode != 0u) {
            cb_wait_front(cb_fwht, 2);
        }
        cb_wait_front(cb_m_in, n_splits);
        copy_init(cb_m_in);
        tile_regs_acquire();
        uint32_t first_n = (n_splits < 4u) ? n_splits : 4u;
        for (uint32_t s = 0u; s < first_n; ++s) {
            copy_tile(cb_m_in, s, s);
        }
        if (first_n >= 2u) {
            binary_max_tile_init();
            binary_max_tile(0u, 1u, 0u);
            if (first_n == 4u) {
                binary_max_tile(2u, 3u, 2u);
                binary_max_tile(0u, 2u, 0u);
            } else if (first_n == 3u) {
                binary_max_tile(0u, 2u, 0u);
            }
        }
        tile_regs_commit();
        tile_regs_wait();
        cb_reserve_back(cb_mn, 1);
        pack_tile(0u, cb_mn);
        cb_push_back(cb_mn, 1);
        tile_regs_release();

        for (uint32_t s = 4u; s < n_splits; ++s) {
            cb_wait_front(cb_mn, 1);
            copy_init(cb_mn);
            tile_regs_acquire();
            copy_tile(cb_mn, 0u, 0u);
            copy_tile(cb_m_in, s, 1u);
            binary_max_tile_init();
            binary_max_tile(0u, 1u, 2u);
            tile_regs_commit();
            tile_regs_wait();
            cb_pop_front(cb_mn, 1);
            cb_reserve_back(cb_mn, 1);
            pack_tile(2u, cb_mn);
            cb_push_back(cb_mn, 1);
            tile_regs_release();
        }

        cb_wait_front(cb_mn, 1);
        for (uint32_t s = 0u; s < n_splits; ++s) {
            sub_init(cb_m_in, cb_mn);
            tile_regs_acquire();
            sub_tiles(cb_m_in, cb_mn, s, 0u, 0u);
            exp_tile_init();
            exp_tile(0u);
            tile_regs_commit();
            tile_regs_wait();
            cb_reserve_back(cb_alpha, 1);
            pack_tile(0u, cb_alpha);
            cb_push_back(cb_alpha, 1);
            tile_regs_release();

            cb_wait_front(cb_alpha, 1);
            cb_wait_front(cb_l_in, 1);
            mul_init(cb_l_in, cb_alpha);
            tile_regs_acquire();
            mul_tiles(cb_l_in, cb_alpha, 0u, 0u, 0u);
            tile_regs_commit();
            tile_regs_wait();
            cb_pop_front(cb_l_in, 1);
            if (s == 0u) {
                cb_reserve_back(cb_l_acc, 1);
                pack_tile(0u, cb_l_acc);
                cb_push_back(cb_l_acc, 1);
                tile_regs_release();
            } else {
                cb_reserve_back(cb_tmp, 1);
                pack_tile(0u, cb_tmp);
                cb_push_back(cb_tmp, 1);
                tile_regs_release();

                cb_wait_front(cb_l_acc, 1);
                cb_wait_front(cb_tmp, 1);
                add_init(cb_l_acc, cb_tmp);
                tile_regs_acquire();
                add_tiles(cb_l_acc, cb_tmp, 0u, 0u, 0u);
                tile_regs_commit();
                tile_regs_wait();
                cb_pop_front(cb_l_acc, 1);
                cb_pop_front(cb_tmp, 1);
                cb_reserve_back(cb_l_acc, 1);
                pack_tile(0u, cb_l_acc);
                cb_push_back(cb_l_acc, 1);
                tile_regs_release();
            }

            if (s == 0u) {
                rescale_o_8(cb_o_in, cb_alpha, cb_o_acc);
            } else {
                rescale_o_8(cb_o_in, cb_alpha, cb_tmp8);
                add_o_8(cb_tmp8, cb_o_acc);
            }
        }
        cb_pop_front(cb_m_in, n_splits);
        cb_pop_front(cb_mn, 1);
        finalize_o_gate_8<kv_mode>(cb_o_acc, cb_l_acc, cb_gate, cb_fwht, cb_tmp8, cb_out);
        if constexpr (kv_mode != 0u) {
            cb_pop_front(cb_fwht, 2);
        }
        return;
    } else if constexpr (mode == 0u || mode == 3u || mode == 4u) {
        uint32_t tm_start = 0u;
        uint32_t tm_cnt = 0u;
        uint32_t mt_rt_arg = 0u;
        uint32_t sync_l1_addr = 0u;
        if constexpr (mode == 0u || mode == 4u) {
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
        do {
            asm volatile("fence" ::: "memory");
            v = sp[0];
        } while (v == 0u);
        asm volatile("fence" ::: "memory");
        uint32_t packed = v & 0x7FFFFFFFu;
        uint32_t has_part_past = packed & 1u;
        uint32_t n_past_blks = packed >> 1;
        uint32_t n_full_past = n_past_blks - has_part_past;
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
        constexpr tt::CBIndex cb_cs_comb = tt::CBIndex::c_14;
        constexpr tt::CBIndex cb_fwht = tt::CBIndex::c_15;
        constexpr tt::CBIndex cb_out = tt::CBIndex::c_16;
        constexpr tt::CBIndex cb_sc = tt::CBIndex::c_17;
        constexpr tt::CBIndex cb_kr_fb = tt::CBIndex::c_18;
        constexpr tt::CBIndex cb_vr_fb = tt::CBIndex::c_19;
        constexpr tt::CBIndex cb_sc4 = tt::CBIndex::c_18;
        constexpr tt::CBIndex cb_p4 = tt::CBIndex::c_19;
        constexpr tt::CBIndex cb_k_1 = tt::CBIndex::c_20;
        constexpr tt::CBIndex cb_v_1 = tt::CBIndex::c_21;
        constexpr tt::CBIndex cb_k_sc = (mode == 3u) ? tt::CBIndex::c_22 : tt::CBIndex::c_20;
        constexpr tt::CBIndex cb_v_sc = (mode == 3u) ? tt::CBIndex::c_23 : tt::CBIndex::c_21;
        constexpr tt::CBIndex cb_sc_fb = tt::CBIndex::c_22;
        constexpr tt::CBIndex cb_rot = tt::CBIndex::c_23;
        constexpr tt::CBIndex cb_q = tt::CBIndex::c_24;
        constexpr tt::CBIndex cb_o = tt::CBIndex::c_25;
        constexpr tt::CBIndex cb_l = tt::CBIndex::c_26;
        constexpr tt::CBIndex cb_alpha = tt::CBIndex::c_27;
        constexpr tt::CBIndex cb_p = tt::CBIndex::c_28;
        constexpr tt::CBIndex cb_tmp = tt::CBIndex::c_29;
        constexpr tt::CBIndex cb_acc = tt::CBIndex::c_30;
        constexpr tt::CBIndex cb_tmp8 = tt::CBIndex::c_31;

        compute_kernel_hw_startup<SrcOrder::Reverse>(cb_q, cb_q, cb_o);
        cb_wait_front(cb_inv, 1);
        cb_wait_front(cb_ones, 1);
        if constexpr (kv_mode != 0u) {
            cb_wait_front(cb_fwht, 2);
        }

        if constexpr (mode == 0u || mode == 4u) {
            uint32_t tm_end = tm_start + tm_cnt;
            for (uint32_t tm = tm_start; tm < tm_end; ++tm) {
                rmsnorm_rope_8(cb_x, cb_w, cb_cs, cb_cs_comb, cb_inv, cb_tmp, cb_acc, cb_tmp8, cb_q);
                if constexpr (kv_mode != 0u) {
                    fwht_rotate_8(cb_q, cb_fwht, 0u, cb_q, false, cb_o);
                }
                cb_wait_front(cb_q, 8);
                uint32_t first_blk = 1u;
                uint32_t past_b4 = (mode == 4u) ? (n_full_past & ~3u) : 0u;
                for (uint32_t blk = 0u; blk < past_b4; blk += 4u) {
                    flash_step_8_x4<kv_mode>(cb_q, cb_k_blk, cb_v_blk, cb_k_sc, cb_v_sc, cb_ones, cb_sc, cb_mp, cb_mn, cb_o, cb_l, cb_alpha, cb_p, cb_tmp, cb_acc, cb_tmp8, first_blk);
                }
                for (uint32_t blk = past_b4; blk < n_past_blks; ++blk) {
                    uint32_t hm = (has_part_past != 0u && blk == n_full_past) ? 1u : 0u;
                    flash_step_8<kv_mode>(cb_q, cb_k_blk, cb_v_blk, cb_k_sc, cb_v_sc, cb_ones, cb_mask, cb_sc, cb_mp, cb_mn, cb_o, cb_l, cb_alpha, cb_p, cb_tmp, cb_acc, cb_tmp8, hm, first_blk);
                }
                if constexpr (mode == 0u || is_split0 != 0u) {
                    for (uint32_t tm_k = 0u; tm_k <= tm; ++tm_k) {
                        if constexpr (is_kv_sender != 0u) {
                            if constexpr (kv_mode == 0u) {
                                rmsnorm_rope_8(cb_x, cb_w, cb_cs, cb_cs_comb, cb_inv, cb_tmp, cb_acc, cb_tmp8, cb_kr_fb);
                            } else if constexpr (kv_mode == 4u) {
                                rmsnorm_rope_8(cb_x, cb_w, cb_cs, cb_cs_comb, cb_inv, cb_tmp, cb_acc, cb_tmp8, cb_rot);
                                fwht_rotate_8(cb_rot, cb_fwht, 0u, cb_kr_fb, true, cb_o);
                            } else {
                                rmsnorm_rope_8(cb_x, cb_w, cb_cs, cb_cs_comb, cb_inv, cb_tmp, cb_acc, cb_tmp8, cb_rot);
                                fwht_rotate_8(cb_rot, cb_fwht, 0u, cb_rot, false, cb_o);
                                tq3_norm_8(cb_rot, cb_inv, cb_tmp, cb_acc, cb_tmp8, cb_kr_fb, cb_sc_fb);
                            }
                            if constexpr (kv_mode == 4u) {
                                fwht_rotate_8(cb_x, cb_fwht, 0u, cb_vr_fb, true, cb_o);
                            } else if constexpr (kv_mode == 3u) {
                                fwht_rotate_8(cb_x, cb_fwht, 0u, cb_rot, false, cb_o);
                                tq3_norm_8(cb_rot, cb_inv, cb_tmp, cb_acc, cb_tmp8, cb_vr_fb, cb_sc_fb);
                            }
                        }
                        uint32_t hm = (tm_k == tm) ? 1u : 0u;
                        flash_step_8<kv_mode>(cb_q, cb_k_blk, cb_v_blk, cb_k_sc, cb_v_sc, cb_ones, cb_mask, cb_sc, cb_mp, cb_mn, cb_o, cb_l, cb_alpha, cb_p, cb_tmp, cb_acc, cb_tmp8, hm, first_blk);
                    }
                }
                cb_pop_front(cb_q, 8);
                if constexpr (mode == 0u) {
                    cb_wait_front(cb_mp, 1);
                    cb_pop_front(cb_mp, 1);
                    finalize_o_gate_8<kv_mode>(cb_o, cb_l, cb_x, cb_fwht, cb_tmp8, cb_out);
                } else {
                    if (first_blk) {
                        copy_init(cb_ones);
                        tile_regs_acquire();
                        copy_tile(cb_ones, 0u, 0u);
                        copy_tile(cb_ones, 0u, 1u);
                        binop_with_scalar_tile_init();
                        mul_unary_tile(0u, 0x00000000u);
                        mul_unary_tile(1u, 0xC61C4000u);
                        tile_regs_commit();
                        tile_regs_wait();
                        cb_reserve_back(cb_out, 10);
                        for (uint32_t d = 0u; d < 8u; ++d) {
                            pack_tile(0u, cb_out);
                        }
                        pack_tile(1u, cb_out);
                        pack_tile(0u, cb_out);
                        cb_push_back(cb_out, 10);
                        tile_regs_release();
                    } else {
                        cb_wait_front(cb_o, 8);
                        cb_wait_front(cb_mp, 1);
                        cb_wait_front(cb_l, 1);
                        cb_reserve_back(cb_out, 10);
                        copy_init(cb_o);
                        tile_regs_acquire();
                        for (uint32_t d = 0u; d < 8u; ++d) {
                            copy_tile(cb_o, d, d);
                        }
                        tile_regs_commit();
                        tile_regs_wait();
                        for (uint32_t d = 0u; d < 8u; ++d) {
                            pack_tile(d, cb_out);
                        }
                        tile_regs_release();
                        cb_pop_front(cb_o, 8);

                        copy_init(cb_mp);
                        tile_regs_acquire();
                        copy_tile(cb_mp, 0u, 0u);
                        copy_tile(cb_l, 0u, 1u);
                        tile_regs_commit();
                        tile_regs_wait();
                        pack_tile(0u, cb_out);
                        pack_tile(1u, cb_out);
                        cb_push_back(cb_out, 10);
                        tile_regs_release();
                        cb_pop_front(cb_mp, 1);
                        cb_pop_front(cb_l, 1);
                    }
                }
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
                rmsnorm_rope_8(cb_x, cb_w, cb_cs, cb_cs_comb, cb_inv, cb_tmp, cb_acc, cb_tmp8, cb_q);
                if constexpr (kv_mode != 0u) {
                    fwht_rotate_8(cb_q, cb_fwht, 0u, cb_q, false, cb_o);
                }
                cb_wait_front(cb_q, 8);
                uint32_t first_blk = 1u;
                uint32_t n_sel = 0u;
                if constexpr (use_qsa != 0u) {
                    uint32_t sv;
                    do {
                        asm volatile("fence" ::: "memory");
                        sv = sp[0];
                    } while (sv == 0u);
                    asm volatile("fence" ::: "memory");
                    n_sel = sv & 0x7FFFFFFFu;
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
                if (n_sel > 0u) {
                    for (uint32_t si = 0u; si < n_sel; si += 4u) {
                        flash_step_8_x4<kv_mode>(cb_q, cb_k_blk, cb_v_blk, cb_k_sc, cb_v_sc, cb_ones, cb_sc4, cb_mp, cb_mn, cb_o, cb_l, cb_alpha, cb_p4, cb_tmp, cb_acc, cb_tmp8, first_blk);
                    }
                    if (has_part_past != 0u) {
                        flash_step_8<kv_mode>(cb_q, cb_k_1, cb_v_1, cb_k_sc, cb_v_sc, cb_ones, cb_mask, cb_sc, cb_mp, cb_mn, cb_o, cb_l, cb_alpha, cb_p, cb_tmp, cb_acc, cb_tmp8, 1u, first_blk);
                    }
                    flash_step_8<kv_mode>(cb_q, cb_k_1, cb_v_1, cb_k_sc, cb_v_sc, cb_ones, cb_mask, cb_sc, cb_mp, cb_mn, cb_o, cb_l, cb_alpha, cb_p, cb_tmp, cb_acc, cb_tmp8, 1u, first_blk);
                } else {
                    for (uint32_t blk = 0u; blk < past_b4; blk += 4u) {
                        flash_step_8_x4<kv_mode>(cb_q, cb_k_blk, cb_v_blk, cb_k_sc, cb_v_sc, cb_ones, cb_sc4, cb_mp, cb_mn, cb_o, cb_l, cb_alpha, cb_p4, cb_tmp, cb_acc, cb_tmp8, first_blk);
                    }
                    for (uint32_t blk = past_b4; blk < n_past_blks; ++blk) {
                        uint32_t hm = (has_part_past != 0u && blk == n_full_past) ? 1u : 0u;
                        flash_step_8<kv_mode>(cb_q, cb_k_1, cb_v_1, cb_k_sc, cb_v_sc, cb_ones, cb_mask, cb_sc, cb_mp, cb_mn, cb_o, cb_l, cb_alpha, cb_p, cb_tmp, cb_acc, cb_tmp8, hm, first_blk);
                    }
                    uint32_t cur_b4 = tm & ~3u;
                    for (uint32_t tm_k = 0u; tm_k < cur_b4; tm_k += 4u) {
                        flash_step_8_x4<kv_mode>(cb_q, cb_k_blk, cb_v_blk, cb_k_sc, cb_v_sc, cb_ones, cb_sc4, cb_mp, cb_mn, cb_o, cb_l, cb_alpha, cb_p4, cb_tmp, cb_acc, cb_tmp8, first_blk);
                    }
                    for (uint32_t tm_k = cur_b4; tm_k <= tm; ++tm_k) {
                        uint32_t hm = (tm_k == tm) ? 1u : 0u;
                        flash_step_8<kv_mode>(cb_q, cb_k_1, cb_v_1, cb_k_sc, cb_v_sc, cb_ones, cb_mask, cb_sc, cb_mp, cb_mn, cb_o, cb_l, cb_alpha, cb_p, cb_tmp, cb_acc, cb_tmp8, hm, first_blk);
                    }
                }
                cb_wait_front(cb_mp, 1);
                cb_pop_front(cb_mp, 1);
                cb_pop_front(cb_q, 8);
                finalize_o_gate_8<kv_mode>(cb_o, cb_l, cb_x, cb_fwht, cb_tmp8, cb_out);
            }
        }
        if constexpr (kv_mode != 0u) {
            cb_pop_front(cb_fwht, 2);
        }
    }
}
