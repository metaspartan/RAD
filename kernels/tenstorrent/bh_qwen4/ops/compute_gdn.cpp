#include <cstdint>
#include "api/compute/common.h"
#include "api/compute/compute_kernel_api.h"
#include "api/compute/tile_move_copy.h"
#include "api/compute/matmul.h"
#include "api/compute/transpose.h"
#include "api/compute/eltwise_binary.h"
#include "api/compute/eltwise_binary_sfpu.h"
#include "api/compute/bcast.h"
#include "api/compute/reduce.h"
#include "api/compute/eltwise_unary/sqrt.h"
#include "api/compute/eltwise_unary/rsqrt.h"
#include "api/compute/eltwise_unary/recip.h"
#include "api/compute/eltwise_unary/exp.h"
#include "api/compute/eltwise_unary/softplus.h"
#include "api/compute/eltwise_unary/activations.h"
#include "api/compute/eltwise_unary/binop_with_scalar.h"
#include "api/compute/pack.h"
#include "api/compute/reconfig_data_format.h"
#include "api/compute/triangle_solve.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "../bh_replay_mm.hpp"

static __attribute__((noinline)) void conv4_group_8x32(
    tt::CBIndex cb_tap,
    tt::CBIndex cb_cw,
    tt::CBIndex cb_dst
) {
    reconfig_full_operand(cb_tap, cb_cw);
    mul_init(cb_tap, cb_cw);
    for (uint32_t p = 0u; p < 2u; ++p) {
        cb_wait_front(cb_tap, 8u);
        cb_wait_front(cb_cw, 8u);
        tile_regs_acquire();
        for (uint32_t tap = 0u; tap < 4u; ++tap) {
            mul_tiles(cb_tap, cb_cw, tap, tap, tap);
            mul_tiles(cb_tap, cb_cw, 4u + tap, 4u + tap, 4u + tap);
        }
        add_binary_tile_init();
        add_binary_tile(0u, 2u, 0u);
        add_binary_tile(1u, 3u, 1u);
        add_binary_tile(0u, 1u, 0u);
        add_binary_tile(4u, 6u, 4u);
        add_binary_tile(5u, 7u, 5u);
        add_binary_tile(4u, 5u, 4u);
        silu_tile_init();
        silu_tile(0u);
        silu_tile(4u);
        tile_regs_commit();
        tile_regs_wait();
        cb_pop_front(cb_tap, 8u);
        cb_pop_front(cb_cw, 8u);
        cb_reserve_back(cb_dst, 2u);
        pack_tile(0u, cb_dst);
        pack_tile(4u, cb_dst);
        cb_push_back(cb_dst, 2u);
        tile_regs_release();
    }
}

static __attribute__((noinline)) void l2_norm_8x32_mseq(
    tt::CBIndex cb_in,
    tt::CBIndex cb_ones_32,
    tt::CBIndex cb_tmp2,
    tt::CBIndex cb_out_a,
    tt::CBIndex cb_out_b,
    bool has_b,
    uint32_t scale_bits
) {
    cb_wait_front(cb_in, 4u);
    reconfig_full_operand(cb_in, cb_in);
    mul_init(cb_in, cb_in);
    tile_regs_acquire();
    for (uint32_t d = 0u; d < 4u; ++d) {
        mul_tiles(cb_in, cb_in, d, d, d);
    }
    add_binary_tile_init();
    add_binary_tile(0u, 2u, 0u);
    add_binary_tile(1u, 3u, 1u);
    add_binary_tile(0u, 1u, 0u);
    tile_regs_commit();
    tile_regs_wait();
    cb_reserve_back(cb_tmp2, 1u);
    pack_tile(0u, cb_tmp2);
    cb_push_back(cb_tmp2, 1u);
    tile_regs_release();

    cb_wait_front(cb_tmp2, 1u);
    reconfig_full_operand(cb_ones_32, cb_tmp2);
    matmul_init(cb_tmp2, cb_ones_32, 0u);
    tile_regs_acquire();
    matmul_tiles(cb_tmp2, cb_ones_32, 0u, 0u, 0u);
    binop_with_scalar_tile_init();
    add_unary_tile(0u, 0x358637BDu);
    rsqrt_tile_init();
    rsqrt_tile(0u);
    if (scale_bits != 0x3F800000u) {
        binop_with_scalar_tile_init();
        mul_unary_tile(0u, scale_bits);
    }
    tile_regs_commit();
    tile_regs_wait();
    cb_pop_front(cb_tmp2, 1u);
    cb_reserve_back(cb_tmp2, 1u);
    pack_tile(0u, cb_tmp2);
    cb_push_back(cb_tmp2, 1u);
    tile_regs_release();

    cb_wait_front(cb_tmp2, 1u);
    reconfig_full_operand(cb_in, cb_tmp2);
    mul_init(cb_in, cb_tmp2);
    tile_regs_acquire();
    for (uint32_t d = 0u; d < 4u; ++d) {
        mul_tiles(cb_in, cb_tmp2, d, 0u, d);
    }
    tile_regs_commit();
    tile_regs_wait();
    cb_reserve_back(cb_out_a, 4u);
    for (uint32_t d = 0u; d < 4u; ++d) {
        pack_tile(d, cb_out_a);
    }
    cb_push_back(cb_out_a, 4u);
    if (has_b) {
        cb_reserve_back(cb_out_b, 4u);
        for (uint32_t d = 0u; d < 4u; ++d) {
            pack_tile(d, cb_out_b);
        }
        cb_push_back(cb_out_b, 4u);
    }
    tile_regs_release();
    cb_pop_front(cb_tmp2, 1u);
    cb_pop_front(cb_in, 4u);
}

static __attribute__((noinline)) void l2_norm_4_row(
    tt::CBIndex cb_in,
    tt::CBIndex cb_ones,
    tt::CBIndex cb_tmp,
    tt::CBIndex cb_acc,
    tt::CBIndex cb_mat4,
    tt::CBIndex cb_out_a,
    tt::CBIndex cb_out_b,
    uint32_t has_out_b,
    uint32_t scale_bits) {
    cb_wait_front(cb_in, 4);
    reconfig_data_format<SrcOrder::Regular>(cb_in, cb_in);
    mul_init(cb_in, cb_in);
    tile_regs_acquire();
    for (uint32_t d = 0u; d < 4u; ++d) {
        mul_tiles(cb_in, cb_in, d, d, d);
    }
    add_binary_tile_init();
    add_binary_tile(0u, 2u, 0u);
    add_binary_tile(1u, 3u, 1u);
    add_binary_tile(0u, 1u, 0u);
    tile_regs_commit();
    tile_regs_wait();
    cb_reserve_back(cb_tmp, 1);
    pack_tile(0, cb_tmp);
    cb_push_back(cb_tmp, 1);
    tile_regs_release();

    cb_wait_front(cb_tmp, 1);
    reconfig_data_format<SrcOrder::Regular>(cb_tmp, cb_ones);
    reduce_init<PoolType::SUM, ReduceDim::REDUCE_ROW>(cb_tmp, cb_ones, cb_acc);
    tile_regs_acquire();
    reduce_tile<PoolType::SUM, ReduceDim::REDUCE_ROW>(cb_tmp, cb_ones, 0, 0, 0);
    binop_with_scalar_tile_init();
    add_unary_tile(0, 0x358637BDu);
    rsqrt_tile_init();
    rsqrt_tile(0);
    if (scale_bits != 0x3F800000u) {
        binop_with_scalar_tile_init();
        mul_unary_tile(0, scale_bits);
    }
    tile_regs_commit();
    tile_regs_wait();
    cb_pop_front(cb_tmp, 1);
    cb_reserve_back(cb_acc, 1);
    pack_tile(0, cb_acc);
    cb_push_back(cb_acc, 1);
    tile_regs_release();
    reduce_uninit();

    cb_wait_front(cb_acc, 1);
    reconfig_data_format<SrcOrder::Regular>(cb_in, cb_acc);
    mul_bcast_cols_init(cb_in, cb_acc);
    tile_regs_acquire();
    for (uint32_t d = 0; d < 4u; ++d) {
        mul_tiles_bcast_cols(cb_in, cb_acc, d, 0, d);
    }
    tile_regs_commit();
    tile_regs_wait();
    cb_reserve_back(cb_out_a, 4);
    for (uint32_t d = 0; d < 4u; ++d) {
        pack_tile(d, cb_out_a);
    }
    cb_push_back(cb_out_a, 4);
    if (has_out_b) {
        cb_reserve_back(cb_out_b, 4);
        for (uint32_t d = 0; d < 4u; ++d) {
            pack_tile(d, cb_out_b);
        }
        cb_push_back(cb_out_b, 4);
    }
    tile_regs_release();
    cb_pop_front(cb_acc, 1);
    cb_pop_front(cb_in, 4);
    reconfig_data_format<SrcOrder::Regular>(cb_ones, cb_ones);
}

template <bool INLINE_AB>
static __attribute__((noinline)) void wy_build_scalars_sfpu(
    tt::CBIndex cb_ab_raw,
    tt::CBIndex cb_masks,
    tt::CBIndex cb_scal,
    tt::CBIndex cb_gam,
    tt::CBIndex cb_t_tmp,
    tt::CBIndex cb_t_upd,
    tt::CBIndex cb_m
) {
    if constexpr (INLINE_AB) {
        cb_wait_front(cb_ab_raw, 4);

        copy_init(cb_ab_raw);
        tile_regs_acquire();
        copy_tile(cb_ab_raw, 1, 0);
        sigmoid_tile_init();
        sigmoid_tile(0);
        tile_regs_commit();
        tile_regs_wait();
        cb_reserve_back(cb_scal, 1);
        pack_tile(0, cb_scal);
        cb_push_back(cb_scal, 1);
        cb_reserve_back(cb_m, 1);
        pack_tile(0, cb_m);
        cb_push_back(cb_m, 1);
        tile_regs_release();

        add_init(cb_ab_raw, cb_ab_raw);
        tile_regs_acquire();
        add_tiles(cb_ab_raw, cb_ab_raw, 0, 3, 0);
        softplus_tile_init();
        softplus_tile(0, 0x3F800000u, 0x3F800000u, 0x41A00000u);
        tile_regs_commit();
        tile_regs_wait();
        cb_reserve_back(cb_t_tmp, 1);
        pack_tile(0, cb_t_tmp);
        cb_push_back(cb_t_tmp, 1);
        tile_regs_release();

        cb_wait_front(cb_t_tmp, 1);
        mul_init(cb_t_tmp, cb_ab_raw);
        tile_regs_acquire();
        mul_tiles(cb_t_tmp, cb_ab_raw, 0, 2, 0);
        tile_regs_commit();
        tile_regs_wait();
        cb_pop_front(cb_t_tmp, 1);
        cb_pop_front(cb_ab_raw, 4);
        cb_reserve_back(cb_t_upd, 1);
        pack_tile(0, cb_t_upd);
        cb_push_back(cb_t_upd, 1);
        tile_regs_release();

        cb_wait_front(cb_t_upd, 1);
        matmul_init(cb_masks, cb_t_upd, 0);
        tile_regs_acquire();
        matmul_tiles(cb_masks, cb_t_upd, 6, 0, 0);
        tile_regs_commit();
        tile_regs_wait();
        cb_pop_front(cb_t_upd, 1);
        cb_reserve_back(cb_t_tmp, 1);
        pack_tile(0, cb_t_tmp);
        cb_push_back(cb_t_tmp, 1);
        tile_regs_release();
    } else {
        cb_wait_front(cb_ab_raw, 2);

        copy_init(cb_ab_raw);
        tile_regs_acquire();
        copy_tile(cb_ab_raw, 1, 0);
        tile_regs_commit();
        tile_regs_wait();
        cb_reserve_back(cb_scal, 1);
        pack_tile(0, cb_scal);
        cb_push_back(cb_scal, 1);
        cb_reserve_back(cb_m, 1);
        pack_tile(0, cb_m);
        cb_push_back(cb_m, 1);
        tile_regs_release();

        matmul_init(cb_masks, cb_ab_raw, 0);
        tile_regs_acquire();
        matmul_tiles(cb_masks, cb_ab_raw, 6, 0, 0);
        tile_regs_commit();
        tile_regs_wait();
        cb_pop_front(cb_ab_raw, 2);
        cb_reserve_back(cb_t_tmp, 1);
        pack_tile(0, cb_t_tmp);
        cb_push_back(cb_t_tmp, 1);
        tile_regs_release();
    }

    cb_wait_front(cb_t_tmp, 1);
    copy_init(cb_t_tmp);
    tile_regs_acquire();
    copy_tile(cb_t_tmp, 0, 0);
    exp_tile_init();
    exp_tile(0);
    tile_regs_commit();
    tile_regs_wait();
    cb_reserve_back(cb_scal, 1);
    pack_tile(0, cb_scal);
    cb_push_back(cb_scal, 1);
    cb_reserve_back(cb_t_upd, 1);
    pack_tile(0, cb_t_upd);
    cb_push_back(cb_t_upd, 1);
    tile_regs_release();

    cb_wait_front(cb_m, 1);
    cb_wait_front(cb_t_upd, 1);
    mul_init(cb_m, cb_t_upd);
    tile_regs_acquire();
    mul_tiles(cb_m, cb_t_upd, 0, 0, 0);
    tile_regs_commit();
    tile_regs_wait();
    cb_pop_front(cb_m, 1);
    cb_pop_front(cb_t_upd, 1);
    cb_reserve_back(cb_scal, 1);
    pack_tile(0, cb_scal);
    cb_push_back(cb_scal, 1);
    tile_regs_release();

    matmul_init(cb_masks, cb_t_tmp, 0);
    tile_regs_acquire();
    matmul_tiles(cb_masks, cb_t_tmp, 8, 0, 0);
    tile_regs_commit();
    tile_regs_wait();
    cb_reserve_back(cb_t_upd, 1);
    pack_tile(0, cb_t_upd);
    cb_push_back(cb_t_upd, 1);
    tile_regs_release();

    cb_wait_front(cb_t_upd, 1);
    sub_init(cb_t_upd, cb_t_tmp);
    tile_regs_acquire();
    sub_tiles(cb_t_upd, cb_t_tmp, 0, 0, 0);
    exp_tile_init();
    exp_tile(0);
    tile_regs_commit();
    tile_regs_wait();
    cb_reserve_back(cb_scal, 1);
    pack_tile(0, cb_scal);
    cb_push_back(cb_scal, 1);
    tile_regs_release();

    matmul_init(cb_t_upd, cb_masks, 0);
    tile_regs_acquire();
    matmul_tiles(cb_t_upd, cb_masks, 0, 9, 0);
    exp_tile_init();
    exp_tile(0);
    tile_regs_commit();
    tile_regs_wait();
    cb_pop_front(cb_t_upd, 1);
    cb_reserve_back(cb_scal, 1);
    pack_tile(0, cb_scal);
    cb_push_back(cb_scal, 1);
    tile_regs_release();

    matmul_init(cb_t_tmp, cb_masks, 0);
    tile_regs_acquire();
    matmul_tiles(cb_t_tmp, cb_masks, 0, 9, 0);
    tile_regs_commit();
    tile_regs_wait();
    cb_pop_front(cb_t_tmp, 1);
    cb_reserve_back(cb_gam, 1);
    pack_tile(0, cb_gam);
    cb_push_back(cb_gam, 1);
    tile_regs_release();
}

static __attribute__((noinline)) void wy_build_gamma_sfpu(
    tt::CBIndex cb_g_in,
    tt::CBIndex cb_scal,
    tt::CBIndex cb_masks,
    tt::CBIndex cb_gam_out,
    tt::CBIndex cb_t_tmp,
    tt::CBIndex cb_t_upd
) {
    cb_wait_front(cb_g_in, 1);
    transpose_init(cb_g_in);
    tile_regs_acquire();
    transpose_tile(cb_g_in, 0, 0);
    tile_regs_commit();
    tile_regs_wait();
    cb_reserve_back(cb_t_tmp, 1);
    pack_tile(0, cb_t_tmp);
    cb_push_back(cb_t_tmp, 1);
    tile_regs_release();

    cb_wait_front(cb_t_tmp, 1);
    sub_init(cb_g_in, cb_t_tmp);
    tile_regs_acquire();
    sub_tiles(cb_g_in, cb_t_tmp, 0, 0, 0);
    tile_regs_commit();
    tile_regs_wait();
    cb_pop_front(cb_g_in, 1);
    cb_pop_front(cb_t_tmp, 1);
    cb_reserve_back(cb_t_upd, 1);
    pack_tile(0, cb_t_upd);
    cb_push_back(cb_t_upd, 1);
    tile_regs_release();

    cb_wait_front(cb_t_upd, 1);
    mul_init(cb_t_upd, cb_masks);
    tile_regs_acquire();
    mul_tiles(cb_t_upd, cb_masks, 0, 6, 0);
    exp_tile_init();
    exp_tile(0);
    tile_regs_commit();
    tile_regs_wait();
    cb_pop_front(cb_t_upd, 1);
    cb_reserve_back(cb_t_tmp, 1);
    pack_tile(0, cb_t_tmp);
    cb_push_back(cb_t_tmp, 1);
    tile_regs_release();

    cb_wait_front(cb_t_tmp, 1);
    mul_init(cb_t_tmp, cb_masks);
    tile_regs_acquire();
    mul_tiles(cb_t_tmp, cb_masks, 0, 6, 0);
    mul_tiles(cb_t_tmp, cb_masks, 0, 7, 1);
    tile_regs_commit();
    tile_regs_wait();
    cb_pop_front(cb_t_tmp, 1);
    cb_reserve_back(cb_gam_out, 1);
    pack_tile(0, cb_gam_out);
    cb_push_back(cb_gam_out, 1);
    cb_reserve_back(cb_t_upd, 1);
    pack_tile(1, cb_t_upd);
    cb_push_back(cb_t_upd, 1);
    tile_regs_release();

    cb_wait_front(cb_t_upd, 1);
    mul_bcast_cols_init(cb_t_upd, cb_scal);
    tile_regs_acquire();
    mul_tiles_bcast_cols(cb_t_upd, cb_scal, 0, 0, 0);
    tile_regs_commit();
    tile_regs_wait();
    cb_pop_front(cb_t_upd, 1);
    cb_reserve_back(cb_gam_out, 1);
    pack_tile(0, cb_gam_out);
    cb_push_back(cb_gam_out, 1);
    tile_regs_release();
}

template <uint32_t ROW0_MASK_IDX = 9u>
static __attribute__((noinline)) void wy_build_tree_scalars_and_gamma_sfpu(
    tt::CBIndex cb_ab_raw,
    tt::CBIndex cb_anc,
    tt::CBIndex cb_masks,
    tt::CBIndex cb_scal,
    tt::CBIndex cb_gam_ready,
    tt::CBIndex cb_t_tmp,
    tt::CBIndex cb_t_upd,
    tt::CBIndex cb_m
) {
    cb_wait_front(cb_ab_raw, 4);
    cb_wait_front(cb_anc, 2);

    add_init(cb_ab_raw, cb_ab_raw);
    tile_regs_acquire();
    add_tiles(cb_ab_raw, cb_ab_raw, 0, 3, 0);
    softplus_tile_init();
    softplus_tile(0, 0x3F800000u, 0x3F800000u, 0x41A00000u);
    copy_init(cb_ab_raw);
    copy_tile(cb_ab_raw, 2, 1);
    mul_binary_tile_init();
    mul_binary_tile(0, 1, 0);
    copy_init(cb_ab_raw);
    copy_tile(cb_ab_raw, 1, 1);
    sigmoid_tile_init();
    sigmoid_tile(1);
    tile_regs_commit();
    tile_regs_wait();
    cb_pop_front(cb_ab_raw, 4);
    cb_reserve_back(cb_scal, 1);
    pack_tile(1, cb_scal);
    cb_push_back(cb_scal, 1);
    cb_reserve_back(cb_m, 1);
    pack_tile(1, cb_m);
    cb_push_back(cb_m, 1);
    cb_reserve_back(cb_t_upd, 1);
    pack_tile(0, cb_t_upd);
    cb_push_back(cb_t_upd, 1);
    tile_regs_release();

    cb_wait_front(cb_t_upd, 1);
    cb_wait_front(cb_m, 1);
    matmul_init(cb_anc, cb_t_upd, 0);
    tile_regs_acquire();
    matmul_tiles(cb_anc, cb_t_upd, 0, 0, 0);
    matmul_tiles(cb_anc, cb_t_upd, 0, 0, 1);
    exp_tile_init();
    exp_tile(1);
    copy_init(cb_m);
    copy_tile(cb_m, 0, 2);
    mul_binary_tile_init();
    mul_binary_tile(1, 2, 2);
    tile_regs_commit();
    tile_regs_wait();
    cb_pop_front(cb_t_upd, 1);
    cb_pop_front(cb_m, 1);
    cb_reserve_back(cb_t_tmp, 1);
    pack_tile(0, cb_t_tmp);
    cb_push_back(cb_t_tmp, 1);
    cb_reserve_back(cb_scal, 2);
    pack_tile(1, cb_scal);
    pack_tile(2, cb_scal);
    cb_push_back(cb_scal, 2);
    tile_regs_release();

    cb_wait_front(cb_t_tmp, 1);
    matmul_init(cb_t_tmp, cb_masks, 0);
    tile_regs_acquire();
    matmul_tiles(cb_t_tmp, cb_masks, 0, ROW0_MASK_IDX, 0);
    tile_regs_commit();
    tile_regs_wait();
    cb_pop_front(cb_t_tmp, 1);
    cb_reserve_back(cb_t_upd, 1);
    pack_tile(0, cb_t_upd);
    cb_push_back(cb_t_upd, 1);
    tile_regs_release();

    cb_wait_front(cb_t_upd, 1);
    transpose_init(cb_t_upd);
    tile_regs_acquire();
    transpose_tile(cb_t_upd, 0, 0);
    tile_regs_commit();
    tile_regs_wait();
    cb_reserve_back(cb_t_tmp, 1);
    pack_tile(0, cb_t_tmp);
    cb_push_back(cb_t_tmp, 1);
    tile_regs_release();

    cb_wait_front(cb_t_tmp, 1);
    sub_init(cb_t_upd, cb_t_tmp);
    tile_regs_acquire();
    sub_tiles(cb_t_upd, cb_t_tmp, 0, 0, 0);
    copy_init(cb_anc);
    copy_tile(cb_anc, 0, 1);
    copy_tile(cb_anc, 1, 2);
    mul_binary_tile_init();
    mul_binary_tile(0, 1, 0);
    exp_tile_init();
    exp_tile(0);
    mul_binary_tile_init();
    mul_binary_tile(0, 2, 2);
    mul_binary_tile(0, 1, 0);
    tile_regs_commit();
    tile_regs_wait();
    cb_pop_front(cb_t_upd, 1);
    cb_pop_front(cb_t_tmp, 1);
    cb_pop_front(cb_anc, 2);
    cb_reserve_back(cb_gam_ready, 1);
    pack_tile(0, cb_gam_ready);
    cb_push_back(cb_gam_ready, 1);
    cb_reserve_back(cb_t_upd, 1);
    pack_tile(2, cb_t_upd);
    cb_push_back(cb_t_upd, 1);
    tile_regs_release();

    cb_wait_front(cb_t_upd, 1);
    cb_wait_front(cb_scal, 3);
    mul_bcast_cols_init(cb_t_upd, cb_scal);
    tile_regs_acquire();
    mul_tiles_bcast_cols(cb_t_upd, cb_scal, 0, 0, 0);
    tile_regs_commit();
    tile_regs_wait();
    cb_pop_front(cb_t_upd, 1);
    cb_reserve_back(cb_gam_ready, 1);
    pack_tile(0, cb_gam_ready);
    cb_push_back(cb_gam_ready, 1);
    tile_regs_release();
}

static __attribute__((noinline)) void wy_build_T_and_Vnew(
    tt::CBIndex cb_k_n,
    tt::CBIndex cb_v_raw,
    tt::CBIndex cb_scal,
    tt::CBIndex cb_masks,
    tt::CBIndex cb_gam,
    tt::CBIndex s_cur,
    tt::CBIndex cb_w,
    tt::CBIndex cb_vnew,
    tt::CBIndex cb_mat4,
    tt::CBIndex cb_m,
    tt::CBIndex cb_t_cur,
    tt::CBIndex cb_t_tmp,
    tt::CBIndex cb_t_upd,
    uint32_t chunk_m = 32u
) {
    matmul_init(cb_k_n, cb_k_n, 1);
    tile_regs_acquire();
    for (uint32_t d = 0u; d < 4u; ++d) {
        matmul_tiles(cb_k_n, cb_k_n, d, d, 0);
    }
    tile_regs_commit();
    tile_regs_wait();
    cb_reserve_back(cb_t_tmp, 1);
    pack_tile(0, cb_t_tmp);
    cb_push_back(cb_t_tmp, 1);
    tile_regs_release();

    cb_wait_front(cb_t_tmp, 1);
    mul_init(cb_t_tmp, cb_gam);
    tile_regs_acquire();
    mul_tiles(cb_t_tmp, cb_gam, 0, 1, 0);
    tile_regs_commit();
    tile_regs_wait();
    cb_pop_front(cb_t_tmp, 1);
    cb_reserve_back(cb_m, 1);
    pack_tile(0, cb_m);
    cb_push_back(cb_m, 1);
    tile_regs_release();

    cb_wait_front(cb_m, 1);
    mul_init(cb_m, cb_masks);
    tile_regs_acquire();
    mul_tiles(cb_m, cb_masks, 0, 1, 0);
    tile_regs_commit();
    tile_regs_wait();
    cb_reserve_back(cb_t_tmp, 1);
    pack_tile(0, cb_t_tmp);
    cb_push_back(cb_t_tmp, 1);
    tile_regs_release();

    cb_wait_front(cb_t_tmp, 1);
    sub_init(cb_masks, cb_t_tmp);
    tile_regs_acquire();
    sub_tiles(cb_masks, cb_t_tmp, 0, 0, 0);
    tile_regs_commit();
    tile_regs_wait();
    cb_pop_front(cb_t_tmp, 1);
    cb_reserve_back(cb_t_cur, 1);
    pack_tile(0, cb_t_cur);
    cb_push_back(cb_t_cur, 1);
    tile_regs_release();

    uint32_t max_lvl = (chunk_m <= 2u) ? 0u : ((chunk_m <= 4u) ? 1u : ((chunk_m <= 8u) ? 2u : ((chunk_m <= 16u) ? 3u : 4u)));
    for (uint32_t lvl = 0u; lvl < max_lvl; ++lvl) {
        mul_init(cb_m, cb_masks);
        tile_regs_acquire();
        mul_tiles(cb_m, cb_masks, 0, 2u + lvl, 0);
        tile_regs_commit();
        tile_regs_wait();
        cb_reserve_back(cb_t_tmp, 1);
        pack_tile(0, cb_t_tmp);
        cb_push_back(cb_t_tmp, 1);
        tile_regs_release();

        cb_wait_front(cb_t_cur, 1);
        cb_wait_front(cb_t_tmp, 1);
        matmul_init(cb_t_cur, cb_t_tmp, 0);
        tile_regs_acquire();
        matmul_tiles(cb_t_cur, cb_t_tmp, 0, 0, 0);
        tile_regs_commit();
        tile_regs_wait();
        cb_pop_front(cb_t_tmp, 1);
        cb_reserve_back(cb_t_upd, 1);
        pack_tile(0, cb_t_upd);
        cb_push_back(cb_t_upd, 1);
        tile_regs_release();

        cb_wait_front(cb_t_upd, 1);
        matmul_init(cb_t_upd, cb_t_cur, 0);
        tile_regs_acquire();
        matmul_tiles(cb_t_upd, cb_t_cur, 0, 0, 0);
        tile_regs_commit();
        tile_regs_wait();
        cb_pop_front(cb_t_upd, 1);
        cb_reserve_back(cb_t_tmp, 1);
        pack_tile(0, cb_t_tmp);
        cb_push_back(cb_t_tmp, 1);
        tile_regs_release();

        cb_wait_front(cb_t_tmp, 1);
        sub_init(cb_t_cur, cb_t_tmp);
        tile_regs_acquire();
        sub_tiles(cb_t_cur, cb_t_tmp, 0, 0, 0);
        tile_regs_commit();
        tile_regs_wait();
        cb_pop_front(cb_t_cur, 1);
        cb_pop_front(cb_t_tmp, 1);
        cb_reserve_back(cb_t_cur, 1);
        pack_tile(0, cb_t_cur);
        cb_push_back(cb_t_cur, 1);
        tile_regs_release();
    }
    cb_pop_front(cb_m, 1);

    mul_bcast_cols_init(cb_k_n, cb_scal);
    tile_regs_acquire();
    for (uint32_t d = 0u; d < 4u; ++d) {
        mul_tiles_bcast_cols(cb_k_n, cb_scal, d, 2, d);
    }
    tile_regs_commit();
    tile_regs_wait();
    cb_reserve_back(cb_mat4, 4);
    for (uint32_t d = 0u; d < 4u; ++d) {
        pack_tile(d, cb_mat4);
    }
    cb_push_back(cb_mat4, 4);
    tile_regs_release();

    cb_wait_front(cb_t_cur, 1);
    cb_wait_front(cb_mat4, 4);
    matmul_block_init(cb_t_cur, cb_mat4, false, 4u, 1u, 1u);
    tile_regs_acquire();
    matmul_block(cb_t_cur, cb_mat4, 0u, 0u, 0u, false, 4u, 1u, 1u);
    tile_regs_commit();
    tile_regs_wait();
    cb_pop_front(cb_mat4, 4);
    cb_reserve_back(cb_w, 4);
    for (uint32_t d = 0u; d < 4u; ++d) {
        pack_tile(d, cb_w);
    }
    cb_push_back(cb_w, 4);
    tile_regs_release();

    cb_wait_front(cb_v_raw, 4);
    mul_bcast_cols_init(cb_v_raw, cb_scal);
    tile_regs_acquire();
    for (uint32_t d = 0u; d < 4u; ++d) {
        mul_tiles_bcast_cols(cb_v_raw, cb_scal, d, 0, d);
    }
    tile_regs_commit();
    tile_regs_wait();
    cb_pop_front(cb_v_raw, 4);
    cb_reserve_back(cb_mat4, 4);
    for (uint32_t d = 0u; d < 4u; ++d) {
        pack_tile(d, cb_mat4);
    }
    cb_push_back(cb_mat4, 4);
    tile_regs_release();

    cb_wait_front(cb_mat4, 4);
    matmul_block_init(cb_t_cur, cb_mat4, false, 4u, 1u, 1u);
    tile_regs_acquire();
    matmul_block(cb_t_cur, cb_mat4, 0u, 0u, 0u, false, 4u, 1u, 1u);
    tile_regs_commit();
    tile_regs_wait();
    cb_pop_front(cb_mat4, 4);
    cb_pop_front(cb_t_cur, 1);
    cb_reserve_back(cb_vnew, 4);
    for (uint32_t d = 0u; d < 4u; ++d) {
        pack_tile(d, cb_vnew);
    }
    cb_push_back(cb_vnew, 4);
    tile_regs_release();

    cb_wait_front(cb_w, 4);
    reconfig_full_operand(s_cur, cb_w);
    matmul_init(cb_w, s_cur, 1);
    tile_regs_acquire();
    for (uint32_t ri = 0u; ri < 4u; ++ri) {
        for (uint32_t cj = 0u; cj < 4u; ++cj) {
            matmul_tiles(cb_w, s_cur, cj, ri * 4u + cj, ri);
        }
    }
    tile_regs_commit();
    tile_regs_wait();
    cb_pop_front(cb_w, 4);
    cb_reserve_back(cb_mat4, 4);
    for (uint32_t ri = 0u; ri < 4u; ++ri) {
        pack_tile(ri, cb_mat4);
    }
    cb_push_back(cb_mat4, 4);
    tile_regs_release();

    cb_wait_front(cb_vnew, 4);
    cb_wait_front(cb_mat4, 4);
    reconfig_full_operand(cb_vnew, cb_mat4);
    sub_init(cb_vnew, cb_mat4);
    tile_regs_acquire();
    for (uint32_t d = 0u; d < 4u; ++d) {
        sub_tiles(cb_vnew, cb_mat4, d, d, d);
    }
    tile_regs_commit();
    tile_regs_wait();
    cb_pop_front(cb_vnew, 4);
    cb_pop_front(cb_mat4, 4);
    cb_reserve_back(cb_vnew, 4);
    for (uint32_t d = 0u; d < 4u; ++d) {
        pack_tile(d, cb_vnew);
    }
    cb_push_back(cb_vnew, 4);
    tile_regs_release();
}

static __attribute__((noinline)) void wy_update_state(
    tt::CBIndex cb_k_n,
    tt::CBIndex cb_vnew,
    tt::CBIndex cb_scal,
    tt::CBIndex s_cur,
    tt::CBIndex cb_row_tmp,
    tt::CBIndex s_next,
    tt::CBIndex cb_w,
    tt::CBIndex cb_mat4,
    tt::CBIndex cb_scratch = tt::CBIndex::c_27
) {
    reconfig_full_operand(cb_k_n, cb_scal);
    pack_reconfig_data_format(cb_mat4);
    mul_bcast_cols_init(cb_k_n, cb_scal);
    tile_regs_acquire();
    for (uint32_t d = 0u; d < 4u; ++d) {
        mul_tiles_bcast_cols(cb_k_n, cb_scal, d, 3, d);
    }
    tile_regs_commit();
    tile_regs_wait();
    cb_reserve_back(cb_mat4, 4);
    for (uint32_t d = 0u; d < 4u; ++d) {
        pack_tile(d, cb_mat4);
    }
    cb_push_back(cb_mat4, 4);
    tile_regs_release();

    reconfig_full_operand_srca(cb_vnew);
    pack_reconfig_data_format(cb_w);
    transpose_init(cb_vnew);
    tile_regs_acquire();
    for (uint32_t d = 0u; d < 4u; ++d) {
        transpose_tile(cb_vnew, d, d);
    }
    tile_regs_commit();
    tile_regs_wait();
    cb_pop_front(cb_vnew, 4);
    cb_reserve_back(cb_w, 4);
    for (uint32_t d = 0u; d < 4u; ++d) {
        pack_tile(d, cb_w);
    }
    cb_push_back(cb_w, 4);
    tile_regs_release();

    cb_wait_front(cb_w, 4);
    cb_wait_front(cb_mat4, 4);
    pack_reconfig_data_format(s_next);
    for (uint32_t ri0 = 0u; ri0 < 4u; ri0 += 2u) {
        reconfig_full_operand(s_cur, cb_scal);
        mul_init(s_cur, cb_scal);
        tile_regs_acquire();
        for (uint32_t dr = 0u; dr < 2u; ++dr) {
            uint32_t ri = ri0 + dr;
            for (uint32_t cj = 0u; cj < 4u; ++cj) {
                mul_tiles(s_cur, cb_scal, ri * 4u + cj, 4, dr * 4u + cj);
            }
        }
        reconfig_full_operand(cb_mat4, cb_w);
        matmul_block_init(cb_w, cb_mat4, false, 4u, 2u, 1u);
        matmul_block(cb_w, cb_mat4, ri0, 0u, 0u, false, 4u, 2u, 1u);
        tile_regs_commit();
        tile_regs_wait();
        cb_reserve_back(s_next, 8);
        for (uint32_t k = 0u; k < 8u; ++k) {
            pack_tile(k, s_next);
        }
        cb_push_back(s_next, 8);
        tile_regs_release();
    }
    pack_reconfig_data_format(cb_mat4);
    reconfig_full_operand(cb_k_n, cb_scal);
    cb_pop_front(cb_w, 4);
    cb_pop_front(cb_mat4, 4);
}

template <uint32_t COND, uint32_t IDX>
static constexpr uint32_t opt_ct_arg() {
    if constexpr (COND != 0u) {
        return get_compile_time_arg_val((COND - COND) + IDX);
    } else {
        return 0u;
    }
}

template <uint32_t STAGE, uint32_t TREE_MODE, uint32_t PAIR_MODE>
static inline void run_gdn_compute() {
    if constexpr (STAGE == 0u) {
        uint32_t num_td = get_arg_val<uint32_t>(0);
        uint32_t mt_rt = get_arg_val<uint32_t>(1);

        constexpr tt::CBIndex cb_tap = tt::CBIndex::c_0;
        constexpr tt::CBIndex cb_cw = tt::CBIndex::c_1;
        constexpr tt::CBIndex cb_prev = tt::CBIndex::c_4;
        constexpr tt::CBIndex cb_shift = tt::CBIndex::c_7;
        constexpr tt::CBIndex cb_out = tt::CBIndex::c_16;
        constexpr tt::CBIndex cb_acc = tt::CBIndex::c_24;
        constexpr tt::CBIndex cb_tmp = tt::CBIndex::c_25;

        if constexpr (TREE_MODE == 1u) {
            constexpr tt::CBIndex cb_sum2 = tt::CBIndex::c_26;
            compute_kernel_hw_startup<SrcOrder::Reverse>(cb_shift, cb_tap, cb_tmp);
            cb_wait_front(cb_shift, 7);
            for (uint32_t ti = 0; ti < num_td; ++ti) {
                cb_wait_front(cb_cw, 4);
                for (uint32_t tm = 0; tm < mt_rt; ++tm) {
                    tt::CBIndex p_cb = (tm == 0u) ? cb_prev : cb_acc;
                    cb_wait_front(p_cb, 1);
                    cb_wait_front(cb_tap, 1);
                    reconfig_data_format<SrcOrder::Reverse>(cb_shift, cb_tap);
                    matmul_init(cb_shift, cb_tap);
                    tile_regs_acquire();
                    matmul_tiles(cb_shift, cb_tap, 0, 0, 0);
                    matmul_tiles(cb_shift, cb_tap, 1, 0, 1);
                    matmul_tiles(cb_shift, cb_tap, 2, 0, 2);
                    matmul_tiles(cb_shift, cb_tap, 6, 0, 3);
                    tile_regs_commit();
                    tile_regs_wait();
                    cb_pop_front(cb_tap, 1);
                    cb_reserve_back(cb_tmp, 4);
                    for (uint32_t tap = 0u; tap < 4u; ++tap) {
                        pack_tile(tap, cb_tmp);
                    }
                    cb_push_back(cb_tmp, 4);
                    if (tm + 1u < mt_rt) {
                        cb_reserve_back(cb_acc, 1);
                        pack_tile(3u, cb_acc);
                        cb_push_back(cb_acc, 1);
                    }
                    tile_regs_release();

                    reconfig_data_format<SrcOrder::Reverse>(cb_shift, p_cb);
                    matmul_init(cb_shift, p_cb);
                    tile_regs_acquire();
                    matmul_tiles(cb_shift, p_cb, 3, 0, 0);
                    matmul_tiles(cb_shift, p_cb, 4, 0, 1);
                    matmul_tiles(cb_shift, p_cb, 5, 0, 2);
                    tile_regs_commit();
                    tile_regs_wait();
                    cb_pop_front(p_cb, 1);
                    cb_reserve_back(cb_tmp, 4);
                    pack_tile(0u, cb_tmp);
                    pack_tile(1u, cb_tmp);
                    pack_tile(2u, cb_tmp);
                    pack_tile(0u, cb_tmp);
                    cb_push_back(cb_tmp, 4);
                    tile_regs_release();

                    cb_wait_front(cb_tmp, 8);
                    reconfig_data_format<SrcOrder::Regular>(cb_tmp, cb_cw);
                    mul_init(cb_tmp, cb_cw);
                    tile_regs_acquire();
                    for (uint32_t tap = 0u; tap < 4u; ++tap) {
                        mul_tiles(cb_tmp, cb_cw, tap, tap, tap);
                    }
                    add_binary_tile_init();
                    add_binary_tile(0u, 2u, 0u);
                    add_binary_tile(1u, 3u, 1u);
                    add_binary_tile(0u, 1u, 0u);
                    tile_regs_commit();
                    tile_regs_wait();
                    cb_reserve_back(cb_sum2, 1);
                    pack_tile(0u, cb_sum2);
                    cb_push_back(cb_sum2, 1);
                    tile_regs_release();

                    mul_init(cb_tmp, cb_cw);
                    tile_regs_acquire();
                    mul_tiles(cb_tmp, cb_cw, 4u, 0u, 0u);
                    mul_tiles(cb_tmp, cb_cw, 5u, 1u, 1u);
                    mul_tiles(cb_tmp, cb_cw, 6u, 2u, 2u);
                    add_binary_tile_init();
                    add_binary_tile(0u, 1u, 0u);
                    add_binary_tile(0u, 2u, 0u);
                    tile_regs_commit();
                    tile_regs_wait();
                    cb_pop_front(cb_tmp, 8);
                    cb_reserve_back(cb_sum2, 1);
                    pack_tile(0u, cb_sum2);
                    cb_push_back(cb_sum2, 1);
                    tile_regs_release();

                    cb_wait_front(cb_sum2, 2);
                    reconfig_data_format<SrcOrder::Regular>(cb_sum2, cb_sum2);
                    add_init(cb_sum2, cb_sum2);
                    tile_regs_acquire();
                    add_tiles(cb_sum2, cb_sum2, 0u, 1u, 0u);
                    silu_tile_init();
                    silu_tile(0u);
                    tile_regs_commit();
                    tile_regs_wait();
                    cb_pop_front(cb_sum2, 2);
                    pack_reconfig_data_format(cb_out);
                    cb_reserve_back(cb_out, 1);
                    pack_tile(0u, cb_out);
                    cb_push_back(cb_out, 1);
                    pack_reconfig_data_format(cb_tmp);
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
                cb_reserve_back(cb_out, 1);
                pack_tile(0u, cb_out);
                cb_push_back(cb_out, 1);
                tile_regs_release();
            }
            cb_pop_front(cb_cw, 4);
        }
    } else if constexpr (STAGE == 1u) {
        constexpr uint32_t tree_mode = TREE_MODE;
        uint32_t m_tokens_rt = 0u;

        {
            constexpr tt::CBIndex cb_s_in = tt::CBIndex::c_0;
            constexpr tt::CBIndex cb_qk_raw = tt::CBIndex::c_1;
            constexpr tt::CBIndex cb_ab_raw = tt::CBIndex::c_2;
            constexpr tt::CBIndex cb_vz_raw = tt::CBIndex::c_3;
            constexpr tt::CBIndex cb_scal = tt::CBIndex::c_5;
            constexpr tt::CBIndex cb_sn = tt::CBIndex::c_6;
            constexpr tt::CBIndex cb_ones = tt::CBIndex::c_7;
            constexpr tt::CBIndex cb_inv_d = tt::CBIndex::c_8;
            constexpr tt::CBIndex cb_masks = tt::CBIndex::c_9;
            constexpr tt::CBIndex cb_gam = tt::CBIndex::c_10;
            constexpr tt::CBIndex cb_out = tt::CBIndex::c_16;
            constexpr tt::CBIndex cb_t_upd = tt::CBIndex::c_17;
            constexpr tt::CBIndex cb_t_cur = tt::CBIndex::c_18;
            constexpr tt::CBIndex cb_t_tmp = tt::CBIndex::c_19;
            constexpr tt::CBIndex cb_s_wr = tt::CBIndex::c_20;
            constexpr tt::CBIndex cb_q_n = tt::CBIndex::c_21;
            constexpr tt::CBIndex cb_k_n = tt::CBIndex::c_22;
            constexpr tt::CBIndex cb_s_ping = tt::CBIndex::c_24;
            constexpr tt::CBIndex cb_s_pong = tt::CBIndex::c_25;
            constexpr tt::CBIndex cb_w = tt::CBIndex::c_26;
            constexpr tt::CBIndex cb_vnew = tt::CBIndex::c_27;
            constexpr tt::CBIndex cb_y = tt::CBIndex::c_28;
            constexpr tt::CBIndex cb_mat4 = tt::CBIndex::c_29;
            constexpr tt::CBIndex cb_m = tt::CBIndex::c_30;
            constexpr tt::CBIndex cb_gam_ready = tt::CBIndex::c_31;

            if constexpr (tree_mode == 4u) {
                const uint32_t sync_l1_addr = get_common_arg_val<uint32_t>(0);
                const uint32_t gx = get_common_arg_val<uint32_t>(1);
                uint32_t n_lanes = get_common_arg_val<uint32_t>(2);
                if (n_lanes == 0u) {
                    n_lanes = 1u;
                }
                const uint32_t ci = get_absolute_logical_y() * gx + get_absolute_logical_x();
                if (ci >= (n_lanes << 5)) {
                    return;
                }
                volatile uint32_t* sp = reinterpret_cast<volatile uint32_t*>(sync_l1_addr);
                uint32_t v;
                do {
                    asm volatile("fence" ::: "memory");
                    v = sp[0];
                } while (v == 0u);
                asm volatile("fence" ::: "memory");
                uint32_t u_cnt = v & 0x7FFFFFFFu;
                uint32_t k_pack = sp[1];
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
                if (u_cnt == 0u) {
                    return;
                }
                uint32_t my_k[8];
                for (uint32_t li = 0u; li < u_cnt; ++li) {
                    if constexpr (PAIR_MODE == 2u) {
                        uint32_t ku = (k_pack >> (li << 2)) & 0xFu;
                        my_k[li] = (ku == 0u) ? 1u : ((ku > 4u) ? 4u : ku);
                    } else if constexpr (PAIR_MODE == 1u) {
                        my_k[li] = 2u;
                    } else {
                        my_k[li] = 1u;
                    }
                }

                constexpr tt::CBIndex cb_s_lo = tt::CBIndex::c_0;
                constexpr tt::CBIndex cb_s_hi = tt::CBIndex::c_1;
                constexpr tt::CBIndex cb_k_32 = tt::CBIndex::c_2;
                constexpr tt::CBIndex cb_vnew_t = tt::CBIndex::c_3;
                constexpr tt::CBIndex cb_conv_tap = tt::CBIndex::c_4;
                constexpr tt::CBIndex cb_eg_32 = tt::CBIndex::c_5;
                constexpr tt::CBIndex cb_sn_8 = tt::CBIndex::c_6;
                constexpr tt::CBIndex cb_ones_32 = tt::CBIndex::c_7;
                constexpr tt::CBIndex cb_invd_32 = tt::CBIndex::c_8;
                constexpr tt::CBIndex cb_conv_w = tt::CBIndex::c_9;
                constexpr tt::CBIndex cb_z_8 = tt::CBIndex::c_10;
                constexpr tt::CBIndex cb_scal_8 = tt::CBIndex::c_12;
                constexpr tt::CBIndex cb_out_8 = tt::CBIndex::c_16;
                constexpr tt::CBIndex cb_k_to_rd = tt::CBIndex::c_17;
                constexpr tt::CBIndex cb_vnew_to_rd = tt::CBIndex::c_18;
                constexpr tt::CBIndex cb_tmp2_8 = tt::CBIndex::c_19;
                constexpr tt::CBIndex cb_s_wr_m = tt::CBIndex::c_20;
                constexpr tt::CBIndex cb_qn_8 = tt::CBIndex::c_21;
                constexpr tt::CBIndex cb_kn_8 = tt::CBIndex::c_22;
                constexpr tt::CBIndex cb_vraw_8 = tt::CBIndex::c_24;
                constexpr tt::CBIndex cb_qk_dot = tt::CBIndex::c_25;
                constexpr tt::CBIndex cb_ps_8 = tt::CBIndex::c_26;
                constexpr tt::CBIndex cb_os_8 = tt::CBIndex::c_27;
                constexpr tt::CBIndex cb_y_acc = tt::CBIndex::c_28;
                constexpr tt::CBIndex cb_tmp4_8 = tt::CBIndex::c_29;
                constexpr tt::CBIndex cb_row_mask = tt::CBIndex::c_30;
                constexpr tt::CBIndex cb_s_mid = tt::CBIndex::c_31;

                compute_kernel_hw_startup<SrcOrder::Regular>(cb_conv_tap, cb_conv_w, cb_qn_8);
                cb_wait_front(cb_ones_32, 1u);

                uint32_t u_pos = 0u;
                while (u_pos < u_cnt) {
                    uint32_t mb_u0 = u_pos;
                    uint32_t mb_r = 0u;
                    if constexpr (PAIR_MODE == 2u) {
                        while (u_pos < u_cnt && mb_r + my_k[u_pos] <= 8u) {
                            mb_r += my_k[u_pos];
                            ++u_pos;
                        }
                    } else {
                        u_pos = u_cnt;
                        mb_r = (PAIR_MODE == 1u) ? (u_cnt << 1) : u_cnt;
                    }
                    uint32_t mb_u1 = u_pos;

                    conv4_group_8x32(cb_conv_tap, cb_conv_w, cb_tmp4_8);
                    l2_norm_8x32_mseq(cb_tmp4_8, cb_ones_32, cb_tmp2_8, cb_qn_8, cb_k_to_rd, false, 0x3DB504F3u);

                    conv4_group_8x32(cb_conv_tap, cb_conv_w, cb_tmp4_8);
                    l2_norm_8x32_mseq(cb_tmp4_8, cb_ones_32, cb_tmp2_8, cb_kn_8, cb_k_to_rd, true, 0x3F800000u);

                    conv4_group_8x32(cb_conv_tap, cb_conv_w, cb_vraw_8);

                    cb_wait_front(cb_qn_8, 4u);
                    cb_wait_front(cb_kn_8, 4u);
                    cb_wait_front(cb_vraw_8, 4u);

                    reconfig_full_operand(cb_qn_8, cb_kn_8);
                    mul_init(cb_qn_8, cb_kn_8);
                    tile_regs_acquire();
                    for (uint32_t d = 0u; d < 4u; ++d) {
                        mul_tiles(cb_qn_8, cb_kn_8, d, d, d);
                    }
                    add_binary_tile_init();
                    add_binary_tile(0u, 2u, 0u);
                    add_binary_tile(1u, 3u, 1u);
                    add_binary_tile(0u, 1u, 0u);
                    tile_regs_commit();
                    tile_regs_wait();
                    cb_reserve_back(cb_tmp2_8, 1u);
                    pack_tile(0u, cb_tmp2_8);
                    cb_push_back(cb_tmp2_8, 1u);
                    tile_regs_release();

                    cb_wait_front(cb_tmp2_8, 1u);
                    reconfig_full_operand(cb_ones_32, cb_tmp2_8);
                    matmul_init(cb_tmp2_8, cb_ones_32, 0u);
                    tile_regs_acquire();
                    matmul_tiles(cb_tmp2_8, cb_ones_32, 0u, 0u, 0u);
                    tile_regs_commit();
                    tile_regs_wait();
                    cb_pop_front(cb_tmp2_8, 1u);
                    cb_reserve_back(cb_qk_dot, 1u);
                    pack_tile(0u, cb_qk_dot);
                    cb_push_back(cb_qk_dot, 1u);
                    tile_regs_release();
                    cb_wait_front(cb_qk_dot, 1u);
                    cb_wait_front(cb_scal_8, 3u);
                    cb_wait_front(cb_row_mask, mb_r);

                    uint32_t loc = 0u;
                    for (uint32_t li = mb_u0; li < mb_u1; ++li) {
                        const uint32_t n_sub_steps = my_k[li];
                        for (uint32_t sub = 0u; sub < n_sub_steps; ++sub, ++loc) {
                            const bool use_mid = (PAIR_MODE != 0u) && (sub != 0u);
                            const bool save_mid = (PAIR_MODE != 0u) && (sub + 1u < n_sub_steps);
                            const tt::CBIndex cur_lo_cb = use_mid ? cb_s_mid : cb_s_lo;
                            const tt::CBIndex cur_hi_cb = use_mid ? cb_s_mid : cb_s_hi;
                            const uint32_t hi_off = use_mid ? 8u : 0u;

                            if (use_mid) {
                                cb_wait_front(cb_s_mid, 16u);
                            } else {
                                cb_wait_front(cb_s_lo, 8u);
                                cb_wait_front(cb_s_hi, 8u);
                            }
                            reconfig_full_operand(cur_lo_cb, cb_kn_8);
                            matmul_init(cb_kn_8, cur_lo_cb, 1u);
                            tile_regs_acquire();
                            for (uint32_t ri = 0u; ri < 2u; ++ri) {
                                for (uint32_t cj = 0u; cj < 4u; ++cj) {
                                    matmul_tiles(cb_kn_8, cur_lo_cb, cj, ri * 4u + cj, ri);
                                }
                            }
                            for (uint32_t ri = 0u; ri < 2u; ++ri) {
                                for (uint32_t cj = 0u; cj < 4u; ++cj) {
                                    matmul_tiles(cb_kn_8, cur_hi_cb, cj, hi_off + ri * 4u + cj, 2u + ri);
                                }
                            }
                            for (uint32_t ri = 0u; ri < 2u; ++ri) {
                                for (uint32_t cj = 0u; cj < 4u; ++cj) {
                                    matmul_tiles(cb_qn_8, cur_lo_cb, cj, ri * 4u + cj, 4u + ri);
                                }
                            }
                            for (uint32_t ri = 0u; ri < 2u; ++ri) {
                                for (uint32_t cj = 0u; cj < 4u; ++cj) {
                                    matmul_tiles(cb_qn_8, cur_hi_cb, cj, hi_off + ri * 4u + cj, 6u + ri);
                                }
                            }
                            tile_regs_commit();
                            tile_regs_wait();
                            cb_reserve_back(cb_ps_8, 4u);
                            cb_reserve_back(cb_os_8, 4u);
                            for (uint32_t d = 0u; d < 4u; ++d) {
                                pack_tile(d, cb_ps_8);
                                pack_tile(4u + d, cb_os_8);
                            }
                            cb_push_back(cb_ps_8, 4u);
                            cb_push_back(cb_os_8, 4u);
                            tile_regs_release();

                            cb_wait_front(cb_ps_8, 4u);
                            reconfig_full_operand(cb_vraw_8, cb_scal_8);
                            mul_init(cb_vraw_8, cb_scal_8);
                            tile_regs_acquire();
                            for (uint32_t d = 0u; d < 4u; ++d) {
                                mul_tiles(cb_vraw_8, cb_scal_8, d, 0u, d);
                            }
                            mul_init(cb_ps_8, cb_scal_8);
                            for (uint32_t d = 0u; d < 4u; ++d) {
                                mul_tiles(cb_ps_8, cb_scal_8, d, 2u, 4u + d);
                            }
                            sub_binary_tile_init();
                            for (uint32_t d = 0u; d < 4u; ++d) {
                                sub_binary_tile(d, 4u + d, d);
                            }
                            tile_regs_commit();
                            tile_regs_wait();
                            cb_pop_front(cb_ps_8, 4u);
                            cb_reserve_back(cb_tmp4_8, 4u);
                            cb_reserve_back(cb_vnew_to_rd, 4u);
                            for (uint32_t d = 0u; d < 4u; ++d) {
                                pack_tile(d, cb_tmp4_8);
                                pack_tile(d, cb_vnew_to_rd);
                            }
                            cb_push_back(cb_tmp4_8, 4u);
                            cb_push_back(cb_vnew_to_rd, 4u);
                            tile_regs_release();

                            cb_wait_front(cb_os_8, 4u);
                            cb_wait_front(cb_tmp4_8, 4u);
                            if (mb_r > 1u && loc > 0u) {
                                cb_wait_front(cb_y_acc, 4u);
                            }
                            mul_init(cb_os_8, cb_scal_8);
                            tile_regs_acquire();
                            for (uint32_t d = 0u; d < 4u; ++d) {
                                mul_tiles(cb_os_8, cb_scal_8, d, 1u, d);
                            }
                            mul_init(cb_tmp4_8, cb_qk_dot);
                            for (uint32_t d = 0u; d < 4u; ++d) {
                                mul_tiles(cb_tmp4_8, cb_qk_dot, d, 0u, 4u + d);
                            }
                            add_binary_tile_init();
                            for (uint32_t d = 0u; d < 4u; ++d) {
                                add_binary_tile(d, 4u + d, d);
                            }
                            if (mb_r > 1u) {
                                copy_init(cb_row_mask);
                                copy_tile(cb_row_mask, loc, 4u);
                                mul_binary_tile_init();
                                for (uint32_t d = 0u; d < 4u; ++d) {
                                    mul_binary_tile(d, 4u, d);
                                }
                                if (loc > 0u) {
                                    copy_init(cb_y_acc);
                                    for (uint32_t d = 0u; d < 4u; ++d) {
                                        copy_tile(cb_y_acc, d, 4u + d);
                                    }
                                    add_binary_tile_init();
                                    for (uint32_t d = 0u; d < 4u; ++d) {
                                        add_binary_tile(d, 4u + d, d);
                                    }
                                }
                            }
                            tile_regs_commit();
                            tile_regs_wait();
                            cb_pop_front(cb_os_8, 4u);
                            cb_pop_front(cb_tmp4_8, 4u);
                            if (mb_r > 1u && loc > 0u) {
                                cb_pop_front(cb_y_acc, 4u);
                            }
                            cb_reserve_back(cb_y_acc, 4u);
                            for (uint32_t d = 0u; d < 4u; ++d) {
                                pack_tile(d, cb_y_acc);
                            }
                            cb_push_back(cb_y_acc, 4u);
                            tile_regs_release();

                            cb_wait_front(cb_vnew_t, 4u);
                            cb_wait_front(cb_k_32, 4u);
                            cb_wait_front(cb_eg_32, 1u);
                            reconfig_full_operand(cur_lo_cb, cb_eg_32);
                            pack_reconfig_data_format(cb_s_wr_m);
                            pack_init(cb_s_wr_m);

                            mul_init(cur_lo_cb, cb_eg_32);
                            tile_regs_acquire();
                            for (uint32_t k = 0u; k < 8u; ++k) {
                                mul_tiles(cur_lo_cb, cb_eg_32, k, 0u, k);
                            }
                            reconfig_full_operand(cb_k_32, cb_vnew_t);
                            matmul_block_init(cb_vnew_t, cb_k_32, false, 4u, 2u, 1u);
                            matmul_block(cb_vnew_t, cb_k_32, 0u, 0u, 0u, false, 4u, 2u, 1u);
                            tile_regs_commit();
                            tile_regs_wait();
                            if (!use_mid) {
                                cb_pop_front(cb_s_lo, 8u);
                            }
                            cb_reserve_back(cb_s_wr_m, 8u);
                            if constexpr (PAIR_MODE != 0u) {
                                if (save_mid) {
                                    cb_reserve_back(cb_s_mid, 8u);
                                }
                            }
                            for (uint32_t k = 0u; k < 8u; ++k) {
                                pack_tile(k, cb_s_wr_m);
                                if constexpr (PAIR_MODE != 0u) {
                                    if (save_mid) {
                                        pack_tile(k, cb_s_mid);
                                    }
                                }
                            }
                            cb_push_back(cb_s_wr_m, 8u);
                            if constexpr (PAIR_MODE != 0u) {
                                if (save_mid) {
                                    cb_push_back(cb_s_mid, 8u);
                                }
                            }
                            tile_regs_release();

                            reconfig_full_operand(cur_hi_cb, cb_eg_32);
                            mul_init(cur_hi_cb, cb_eg_32);
                            tile_regs_acquire();
                            for (uint32_t k = 0u; k < 8u; ++k) {
                                mul_tiles(cur_hi_cb, cb_eg_32, hi_off + k, 0u, k);
                            }
                            reconfig_full_operand(cb_k_32, cb_vnew_t);
                            matmul_block_init(cb_vnew_t, cb_k_32, false, 4u, 2u, 1u);
                            matmul_block(cb_vnew_t, cb_k_32, 2u, 0u, 0u, false, 4u, 2u, 1u);
                            tile_regs_commit();
                            tile_regs_wait();
                            if (use_mid) {
                                cb_pop_front(cb_s_mid, 16u);
                            } else {
                                cb_pop_front(cb_s_hi, 8u);
                            }
                            cb_pop_front(cb_vnew_t, 4u);
                            cb_pop_front(cb_k_32, 4u);
                            cb_pop_front(cb_eg_32, 1u);
                            cb_reserve_back(cb_s_wr_m, 8u);
                            if constexpr (PAIR_MODE != 0u) {
                                if (save_mid) {
                                    cb_reserve_back(cb_s_mid, 8u);
                                }
                            }
                            for (uint32_t k = 0u; k < 8u; ++k) {
                                pack_tile(k, cb_s_wr_m);
                                if constexpr (PAIR_MODE != 0u) {
                                    if (save_mid) {
                                        pack_tile(k, cb_s_mid);
                                    }
                                }
                            }
                            cb_push_back(cb_s_wr_m, 8u);
                            if constexpr (PAIR_MODE != 0u) {
                                if (save_mid) {
                                    cb_push_back(cb_s_mid, 8u);
                                }
                            }
                            tile_regs_release();

                            pack_reconfig_data_format(cb_y_acc);
                            pack_init(cb_y_acc);
                        }
                    }

                    cb_pop_front(cb_qn_8, 4u);
                    cb_pop_front(cb_kn_8, 4u);
                    cb_pop_front(cb_vraw_8, 4u);
                    cb_pop_front(cb_qk_dot, 1u);
                    cb_pop_front(cb_scal_8, 3u);
                    cb_pop_front(cb_row_mask, mb_r);

                    cb_wait_front(cb_y_acc, 4u);
                    reconfig_full_operand(cb_y_acc, cb_y_acc);
                    mul_init(cb_y_acc, cb_y_acc);
                    tile_regs_acquire();
                    for (uint32_t d = 0u; d < 4u; ++d) {
                        mul_tiles(cb_y_acc, cb_y_acc, d, d, d);
                    }
                    add_binary_tile_init();
                    add_binary_tile(0u, 2u, 0u);
                    add_binary_tile(1u, 3u, 1u);
                    add_binary_tile(0u, 1u, 0u);
                    tile_regs_commit();
                    tile_regs_wait();
                    cb_reserve_back(cb_tmp2_8, 1u);
                    pack_tile(0u, cb_tmp2_8);
                    cb_push_back(cb_tmp2_8, 1u);
                    tile_regs_release();

                    cb_wait_front(cb_tmp2_8, 1u);
                    cb_wait_front(cb_invd_32, 1u);
                    reconfig_full_operand(cb_invd_32, cb_tmp2_8);
                    matmul_init(cb_tmp2_8, cb_invd_32, 0u);
                    tile_regs_acquire();
                    matmul_tiles(cb_tmp2_8, cb_invd_32, 0u, 0u, 0u);
                    binop_with_scalar_tile_init();
                    add_unary_tile(0u, 0x358637BDu);
                    rsqrt_tile_init();
                    rsqrt_tile(0u);
                    tile_regs_commit();
                    tile_regs_wait();
                    cb_pop_front(cb_tmp2_8, 1u);
                    cb_reserve_back(cb_tmp2_8, 1u);
                    pack_tile(0u, cb_tmp2_8);
                    cb_push_back(cb_tmp2_8, 1u);
                    tile_regs_release();

                    cb_wait_front(cb_tmp2_8, 1u);
                    cb_wait_front(cb_sn_8, 4u);
                    reconfig_full_operand(cb_y_acc, cb_tmp2_8);
                    mul_init(cb_y_acc, cb_tmp2_8);
                    tile_regs_acquire();
                    for (uint32_t d = 0u; d < 4u; ++d) {
                        mul_tiles(cb_y_acc, cb_tmp2_8, d, 0u, d);
                    }
                    copy_init(cb_sn_8);
                    for (uint32_t d = 0u; d < 4u; ++d) {
                        copy_tile(cb_sn_8, d, 4u + d);
                    }
                    mul_binary_tile_init();
                    for (uint32_t d = 0u; d < 4u; ++d) {
                        mul_binary_tile(d, 4u + d, d);
                    }
                    tile_regs_commit();
                    tile_regs_wait();
                    cb_pop_front(cb_tmp2_8, 1u);
                    cb_pop_front(cb_y_acc, 4u);
                    cb_reserve_back(cb_tmp4_8, 4u);
                    for (uint32_t d = 0u; d < 4u; ++d) {
                        pack_tile(d, cb_tmp4_8);
                    }
                    cb_push_back(cb_tmp4_8, 4u);
                    tile_regs_release();

                    cb_wait_front(cb_z_8, 4u);
                    cb_wait_front(cb_tmp4_8, 4u);
                    reconfig_full_operand_srca(cb_z_8);
                    copy_init(cb_z_8);
                    tile_regs_acquire();
                    for (uint32_t d = 0u; d < 4u; ++d) {
                        copy_tile(cb_z_8, d, d);
                    }
                    sigmoid_tile_init();
                    for (uint32_t d = 0u; d < 4u; ++d) {
                        sigmoid_tile(d);
                    }
                    copy_init(cb_tmp4_8);
                    for (uint32_t d = 0u; d < 4u; ++d) {
                        copy_tile(cb_tmp4_8, d, 4u + d);
                    }
                    mul_binary_tile_init();
                    for (uint32_t d = 0u; d < 4u; ++d) {
                        mul_binary_tile(d, 4u + d, d);
                    }
                    tile_regs_commit();
                    tile_regs_wait();
                    cb_pop_front(cb_z_8, 4u);
                    cb_pop_front(cb_tmp4_8, 4u);
                    cb_reserve_back(cb_out_8, 4u);
                    for (uint32_t d = 0u; d < 4u; ++d) {
                        pack_tile(d, cb_out_8);
                    }
                    cb_push_back(cb_out_8, 4u);
                    tile_regs_release();
                }

                cb_pop_front(cb_ones_32, 1u);
                cb_pop_front(cb_invd_32, 1u);
                cb_pop_front(cb_sn_8, 4u);
                return;
            } else if constexpr (tree_mode == 3u) {
                const uint32_t sync_l1_addr = get_common_arg_val<uint32_t>(0);
                volatile uint32_t* sp = reinterpret_cast<volatile uint32_t*>(sync_l1_addr);
                uint32_t v;
                do {
                    asm volatile("fence" ::: "memory");
                    v = sp[0];
                } while (v == 0u);
                asm volatile("fence" ::: "memory");
                const uint32_t m_valid = v & 0xFFu;
                const uint32_t pos0_nz = (v >> 8) & 1u;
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

                constexpr tt::CBIndex cb_s_lo = tt::CBIndex::c_0;
                constexpr tt::CBIndex cb_s_hi = tt::CBIndex::c_1;
                constexpr tt::CBIndex cb_ab_raw3 = tt::CBIndex::c_2;
                constexpr tt::CBIndex cb_vraw3 = tt::CBIndex::c_3;
                constexpr tt::CBIndex cb_raw3 = tt::CBIndex::c_4;
                constexpr tt::CBIndex cb_scal3 = tt::CBIndex::c_5;
                constexpr tt::CBIndex cb_sn3 = tt::CBIndex::c_6;
                constexpr tt::CBIndex cb_ones3 = tt::CBIndex::c_7;
                constexpr tt::CBIndex cb_invd3 = tt::CBIndex::c_8;
                constexpr tt::CBIndex cb_conv_w3 = tt::CBIndex::c_9;
                constexpr tt::CBIndex cb_anc3 = tt::CBIndex::c_10;
                constexpr tt::CBIndex cb_masks3 = tt::CBIndex::c_12;
                constexpr tt::CBIndex cb_cs3 = tt::CBIndex::c_14;
                constexpr tt::CBIndex cb_out3 = tt::CBIndex::c_16;
                constexpr tt::CBIndex cb_t_upd3 = tt::CBIndex::c_17;
                constexpr tt::CBIndex cb_t_cur3 = tt::CBIndex::c_18;
                constexpr tt::CBIndex cb_t_tmp3 = tt::CBIndex::c_19;
                constexpr tt::CBIndex cb_s_wr3 = tt::CBIndex::c_20;
                constexpr tt::CBIndex cb_qn3 = tt::CBIndex::c_21;
                constexpr tt::CBIndex cb_kn3 = tt::CBIndex::c_22;
                constexpr tt::CBIndex cb_z_in3 = tt::CBIndex::c_23;
                constexpr tt::CBIndex cb_qk_raw3 = tt::CBIndex::c_24;
                constexpr tt::CBIndex cb_shift3 = tt::CBIndex::c_25;
                constexpr tt::CBIndex cb_w3 = tt::CBIndex::c_26;
                constexpr tt::CBIndex cb_vnew3 = tt::CBIndex::c_27;
                constexpr tt::CBIndex cb_y3 = tt::CBIndex::c_28;
                constexpr tt::CBIndex cb_mat43 = tt::CBIndex::c_29;
                constexpr tt::CBIndex cb_m3 = tt::CBIndex::c_30;
                constexpr tt::CBIndex cb_gam_ready3 = tt::CBIndex::c_31;

                compute_kernel_hw_startup<SrcOrder::Reverse>(cb_shift3, cb_raw3, cb_qk_raw3);
                const uint32_t n_shift = (pos0_nz != 0u) ? 6u : 3u;
                cb_wait_front(cb_ones3, 1u);
                cb_wait_front(cb_invd3, 1u);
                cb_wait_front(cb_shift3, n_shift);
                cb_wait_front(cb_raw3, 12u);
                if (pos0_nz != 0u) {
                    cb_wait_front(cb_cs3, 12u);
                }

                const tt::CBIndex tap_cbs[3] = {cb_w3, cb_vnew3, cb_mat43};
                for (uint32_t g = 0u; g < 3u; ++g) {
                    cb_wait_front(cb_conv_w3, 16u);
                    matmul_init(cb_shift3, cb_raw3, 0u);
                    for (uint32_t tap = 0u; tap < 3u; ++tap) {
                        tile_regs_acquire();
                        for (uint32_t d = 0u; d < 4u; ++d) {
                            matmul_tiles(cb_shift3, cb_raw3, tap, (g << 2) + d, d);
                        }
                        if (pos0_nz != 0u) {
                            for (uint32_t d = 0u; d < 4u; ++d) {
                                matmul_tiles(cb_shift3, cb_cs3, 3u + tap, (g << 2) + d, d);
                            }
                        }
                        tile_regs_commit();
                        tile_regs_wait();
                        cb_reserve_back(tap_cbs[tap], 4u);
                        for (uint32_t d = 0u; d < 4u; ++d) {
                            pack_tile(d, tap_cbs[tap]);
                        }
                        cb_push_back(tap_cbs[tap], 4u);
                        tile_regs_release();
                    }

                    cb_wait_front(cb_w3, 4u);
                    cb_wait_front(cb_vnew3, 4u);
                    cb_wait_front(cb_mat43, 4u);
                    const tt::CBIndex dst_cb = (g < 2u) ? cb_qk_raw3 : cb_vraw3;
                    mul_bcast_rows_init(cb_w3, cb_conv_w3);
                    for (uint32_t p = 0u; p < 2u; ++p) {
                        const uint32_t d0 = p << 1;
                        const uint32_t d1 = d0 + 1u;
                        tile_regs_acquire();
                        mul_tiles_bcast_rows(cb_w3, cb_conv_w3, d0, (d0 << 2) + 0u, 0u);
                        mul_tiles_bcast_rows(cb_vnew3, cb_conv_w3, d0, (d0 << 2) + 1u, 1u);
                        mul_tiles_bcast_rows(cb_mat43, cb_conv_w3, d0, (d0 << 2) + 2u, 2u);
                        mul_tiles_bcast_rows(cb_raw3, cb_conv_w3, (g << 2) + d0, (d0 << 2) + 3u, 3u);
                        mul_tiles_bcast_rows(cb_w3, cb_conv_w3, d1, (d1 << 2) + 0u, 4u);
                        mul_tiles_bcast_rows(cb_vnew3, cb_conv_w3, d1, (d1 << 2) + 1u, 5u);
                        mul_tiles_bcast_rows(cb_mat43, cb_conv_w3, d1, (d1 << 2) + 2u, 6u);
                        mul_tiles_bcast_rows(cb_raw3, cb_conv_w3, (g << 2) + d1, (d1 << 2) + 3u, 7u);
                        add_binary_tile_init();
                        add_binary_tile(0u, 2u, 0u);
                        add_binary_tile(1u, 3u, 1u);
                        add_binary_tile(0u, 1u, 0u);
                        add_binary_tile(4u, 6u, 4u);
                        add_binary_tile(5u, 7u, 5u);
                        add_binary_tile(4u, 5u, 4u);
                        silu_tile_init();
                        silu_tile(0u);
                        silu_tile(4u);
                        tile_regs_commit();
                        tile_regs_wait();
                        cb_reserve_back(dst_cb, 2u);
                        pack_tile(0u, dst_cb);
                        pack_tile(4u, dst_cb);
                        cb_push_back(dst_cb, 2u);
                        tile_regs_release();
                    }
                    cb_pop_front(cb_conv_w3, 16u);
                    cb_pop_front(cb_w3, 4u);
                    cb_pop_front(cb_vnew3, 4u);
                    cb_pop_front(cb_mat43, 4u);

                    if (g == 0u) {
                        l2_norm_4_row(cb_qk_raw3, cb_ones3, cb_t_tmp3, cb_t_upd3, cb_mat43, cb_qn3, cb_qn3, 0u, 0x3DB504F3u);
                    } else if (g == 1u) {
                        l2_norm_4_row(cb_qk_raw3, cb_ones3, cb_t_tmp3, cb_t_upd3, cb_mat43, cb_kn3, cb_s_wr3, 1u, 0x3F800000u);
                    }
                }
                cb_pop_front(cb_shift3, n_shift);
                cb_pop_front(cb_raw3, 12u);
                if (pos0_nz != 0u) {
                    cb_pop_front(cb_cs3, 12u);
                }

                cb_wait_front(cb_sn3, 4u);
                cb_wait_front(cb_masks3, 5u);
                wy_build_tree_scalars_and_gamma_sfpu<4u>(
                    cb_ab_raw3, cb_anc3, cb_masks3, cb_scal3, cb_gam_ready3, cb_t_tmp3, cb_t_upd3, cb_m3);

                cb_wait_front(cb_kn3, 4u);
                cb_wait_front(cb_gam_ready3, 2u);
                matmul_init(cb_kn3, cb_kn3, 1u);
                tile_regs_acquire();
                for (uint32_t d = 0u; d < 4u; ++d) {
                    matmul_tiles(cb_kn3, cb_kn3, d, d, 0u);
                }
                tile_regs_commit();
                tile_regs_wait();
                cb_reserve_back(cb_t_tmp3, 1u);
                pack_tile(0u, cb_t_tmp3);
                cb_push_back(cb_t_tmp3, 1u);
                tile_regs_release();

                cb_wait_front(cb_t_tmp3, 1u);
                mul_init(cb_t_tmp3, cb_gam_ready3);
                tile_regs_acquire();
                mul_tiles(cb_t_tmp3, cb_gam_ready3, 0u, 1u, 0u);
                tile_regs_commit();
                tile_regs_wait();
                cb_pop_front(cb_t_tmp3, 1u);
                cb_reserve_back(cb_m3, 1u);
                pack_tile(0u, cb_m3);
                cb_push_back(cb_m3, 1u);
                tile_regs_release();

                cb_wait_front(cb_m3, 1u);
                mul_init(cb_m3, cb_masks3);
                tile_regs_acquire();
                mul_tiles(cb_m3, cb_masks3, 0u, 1u, 0u);
                tile_regs_commit();
                tile_regs_wait();
                cb_reserve_back(cb_t_tmp3, 1u);
                pack_tile(0u, cb_t_tmp3);
                cb_push_back(cb_t_tmp3, 1u);
                tile_regs_release();

                cb_wait_front(cb_t_tmp3, 1u);
                sub_init(cb_masks3, cb_t_tmp3);
                tile_regs_acquire();
                sub_tiles(cb_masks3, cb_t_tmp3, 0u, 0u, 0u);
                tile_regs_commit();
                tile_regs_wait();
                cb_pop_front(cb_t_tmp3, 1u);
                cb_reserve_back(cb_t_cur3, 1u);
                pack_tile(0u, cb_t_cur3);
                cb_push_back(cb_t_cur3, 1u);
                tile_regs_release();

                const uint32_t max_lvl = (m_valid <= 2u) ? 0u : ((m_valid <= 4u) ? 1u : 2u);
                for (uint32_t lvl = 0u; lvl < max_lvl; ++lvl) {
                    mul_init(cb_m3, cb_masks3);
                    tile_regs_acquire();
                    mul_tiles(cb_m3, cb_masks3, 0u, 2u + lvl, 0u);
                    tile_regs_commit();
                    tile_regs_wait();
                    cb_reserve_back(cb_t_tmp3, 1u);
                    pack_tile(0u, cb_t_tmp3);
                    cb_push_back(cb_t_tmp3, 1u);
                    tile_regs_release();

                    cb_wait_front(cb_t_cur3, 1u);
                    cb_wait_front(cb_t_tmp3, 1u);
                    matmul_init(cb_t_cur3, cb_t_tmp3, 0u);
                    tile_regs_acquire();
                    matmul_tiles(cb_t_cur3, cb_t_tmp3, 0u, 0u, 0u);
                    tile_regs_commit();
                    tile_regs_wait();
                    cb_pop_front(cb_t_tmp3, 1u);
                    cb_reserve_back(cb_t_upd3, 1u);
                    pack_tile(0u, cb_t_upd3);
                    cb_push_back(cb_t_upd3, 1u);
                    tile_regs_release();

                    cb_wait_front(cb_t_upd3, 1u);
                    matmul_init(cb_t_upd3, cb_t_cur3, 0u);
                    tile_regs_acquire();
                    matmul_tiles(cb_t_upd3, cb_t_cur3, 0u, 0u, 0u);
                    tile_regs_commit();
                    tile_regs_wait();
                    cb_pop_front(cb_t_upd3, 1u);
                    cb_reserve_back(cb_t_tmp3, 1u);
                    pack_tile(0u, cb_t_tmp3);
                    cb_push_back(cb_t_tmp3, 1u);
                    tile_regs_release();

                    cb_wait_front(cb_t_tmp3, 1u);
                    sub_init(cb_t_cur3, cb_t_tmp3);
                    tile_regs_acquire();
                    sub_tiles(cb_t_cur3, cb_t_tmp3, 0u, 0u, 0u);
                    tile_regs_commit();
                    tile_regs_wait();
                    cb_pop_front(cb_t_cur3, 1u);
                    cb_pop_front(cb_t_tmp3, 1u);
                    cb_reserve_back(cb_t_cur3, 1u);
                    pack_tile(0u, cb_t_cur3);
                    cb_push_back(cb_t_cur3, 1u);
                    tile_regs_release();
                }
                cb_pop_front(cb_m3, 1u);

                mul_bcast_cols_init(cb_kn3, cb_scal3);
                tile_regs_acquire();
                for (uint32_t d = 0u; d < 4u; ++d) {
                    mul_tiles_bcast_cols(cb_kn3, cb_scal3, d, 2u, d);
                }
                tile_regs_commit();
                tile_regs_wait();
                cb_reserve_back(cb_mat43, 4u);
                for (uint32_t d = 0u; d < 4u; ++d) {
                    pack_tile(d, cb_mat43);
                }
                cb_push_back(cb_mat43, 4u);
                tile_regs_release();

                cb_wait_front(cb_t_cur3, 1u);
                cb_wait_front(cb_mat43, 4u);
                matmul_block_init(cb_t_cur3, cb_mat43, false, 4u, 1u, 1u);
                tile_regs_acquire();
                matmul_block(cb_t_cur3, cb_mat43, 0u, 0u, 0u, false, 4u, 1u, 1u);
                tile_regs_commit();
                tile_regs_wait();
                cb_pop_front(cb_mat43, 4u);
                cb_reserve_back(cb_w3, 4u);
                for (uint32_t d = 0u; d < 4u; ++d) {
                    pack_tile(d, cb_w3);
                }
                cb_push_back(cb_w3, 4u);
                tile_regs_release();

                cb_wait_front(cb_vraw3, 4u);
                mul_bcast_cols_init(cb_vraw3, cb_scal3);
                tile_regs_acquire();
                for (uint32_t d = 0u; d < 4u; ++d) {
                    mul_tiles_bcast_cols(cb_vraw3, cb_scal3, d, 0u, d);
                }
                tile_regs_commit();
                tile_regs_wait();
                cb_pop_front(cb_vraw3, 4u);
                cb_reserve_back(cb_mat43, 4u);
                for (uint32_t d = 0u; d < 4u; ++d) {
                    pack_tile(d, cb_mat43);
                }
                cb_push_back(cb_mat43, 4u);
                tile_regs_release();

                cb_wait_front(cb_mat43, 4u);
                matmul_block_init(cb_t_cur3, cb_mat43, false, 4u, 1u, 1u);
                tile_regs_acquire();
                matmul_block(cb_t_cur3, cb_mat43, 0u, 0u, 0u, false, 4u, 1u, 1u);
                tile_regs_commit();
                tile_regs_wait();
                cb_pop_front(cb_mat43, 4u);
                cb_pop_front(cb_t_cur3, 1u);
                cb_reserve_back(cb_vnew3, 4u);
                for (uint32_t d = 0u; d < 4u; ++d) {
                    pack_tile(d, cb_vnew3);
                }
                cb_push_back(cb_vnew3, 4u);
                tile_regs_release();

                cb_wait_front(cb_qn3, 4u);
                mul_bcast_cols_init(cb_qn3, cb_scal3);
                tile_regs_acquire();
                for (uint32_t d = 0u; d < 4u; ++d) {
                    mul_tiles_bcast_cols(cb_qn3, cb_scal3, d, 1u, d);
                }
                tile_regs_commit();
                tile_regs_wait();
                cb_pop_front(cb_scal3, 3u);
                cb_reserve_back(cb_mat43, 4u);
                for (uint32_t d = 0u; d < 4u; ++d) {
                    pack_tile(d, cb_mat43);
                }
                cb_push_back(cb_mat43, 4u);
                tile_regs_release();

                cb_wait_front(cb_w3, 4u);
                cb_wait_front(cb_mat43, 4u);
                cb_wait_front(cb_s_lo, 8u);
                cb_wait_front(cb_s_hi, 8u);
                reconfig_full_operand(cb_s_lo, cb_w3);
                matmul_init(cb_w3, cb_s_lo, 1u);
                tile_regs_acquire();
                for (uint32_t ri = 0u; ri < 2u; ++ri) {
                    for (uint32_t cj = 0u; cj < 4u; ++cj) {
                        matmul_tiles(cb_w3, cb_s_lo, cj, ri * 4u + cj, ri);
                    }
                }
                for (uint32_t ri = 0u; ri < 2u; ++ri) {
                    for (uint32_t cj = 0u; cj < 4u; ++cj) {
                        matmul_tiles(cb_w3, cb_s_hi, cj, ri * 4u + cj, 2u + ri);
                    }
                }
                for (uint32_t ri = 0u; ri < 2u; ++ri) {
                    for (uint32_t cj = 0u; cj < 4u; ++cj) {
                        matmul_tiles(cb_mat43, cb_s_lo, cj, ri * 4u + cj, 4u + ri);
                    }
                }
                for (uint32_t ri = 0u; ri < 2u; ++ri) {
                    for (uint32_t cj = 0u; cj < 4u; ++cj) {
                        matmul_tiles(cb_mat43, cb_s_hi, cj, ri * 4u + cj, 6u + ri);
                    }
                }
                tile_regs_commit();
                tile_regs_wait();
                cb_pop_front(cb_s_lo, 8u);
                cb_pop_front(cb_s_hi, 8u);
                cb_pop_front(cb_w3, 4u);
                cb_pop_front(cb_mat43, 4u);
                cb_reserve_back(cb_mat43, 4u);
                cb_reserve_back(cb_w3, 4u);
                for (uint32_t d = 0u; d < 4u; ++d) {
                    pack_tile(d, cb_mat43);
                    pack_tile(4u + d, cb_w3);
                }
                cb_push_back(cb_mat43, 4u);
                cb_push_back(cb_w3, 4u);
                tile_regs_release();

                cb_wait_front(cb_vnew3, 4u);
                cb_wait_front(cb_mat43, 4u);
                reconfig_full_operand(cb_vnew3, cb_mat43);
                sub_init(cb_vnew3, cb_mat43);
                tile_regs_acquire();
                for (uint32_t d = 0u; d < 4u; ++d) {
                    sub_tiles(cb_vnew3, cb_mat43, d, d, d);
                }
                tile_regs_commit();
                tile_regs_wait();
                cb_pop_front(cb_vnew3, 4u);
                cb_pop_front(cb_mat43, 4u);
                cb_reserve_back(cb_vnew3, 4u);
                cb_reserve_back(cb_s_wr3, 4u);
                for (uint32_t d = 0u; d < 4u; ++d) {
                    pack_tile(d, cb_vnew3);
                    pack_tile(d, cb_s_wr3);
                }
                cb_push_back(cb_vnew3, 4u);
                cb_push_back(cb_s_wr3, 4u);
                tile_regs_release();

                matmul_init(cb_qn3, cb_kn3, 1u);
                tile_regs_acquire();
                for (uint32_t d = 0u; d < 4u; ++d) {
                    matmul_tiles(cb_qn3, cb_kn3, d, d, 0u);
                }
                tile_regs_commit();
                tile_regs_wait();
                cb_pop_front(cb_qn3, 4u);
                cb_pop_front(cb_kn3, 4u);
                cb_reserve_back(cb_t_tmp3, 1u);
                pack_tile(0u, cb_t_tmp3);
                cb_push_back(cb_t_tmp3, 1u);
                tile_regs_release();

                cb_wait_front(cb_t_tmp3, 1u);
                mul_init(cb_t_tmp3, cb_gam_ready3);
                tile_regs_acquire();
                mul_tiles(cb_t_tmp3, cb_gam_ready3, 0u, 0u, 0u);
                tile_regs_commit();
                tile_regs_wait();
                cb_pop_front(cb_t_tmp3, 1u);
                cb_pop_front(cb_gam_ready3, 2u);
                cb_reserve_back(cb_m3, 1u);
                pack_tile(0u, cb_m3);
                cb_push_back(cb_m3, 1u);
                tile_regs_release();

                cb_wait_front(cb_w3, 4u);
                cb_wait_front(cb_m3, 1u);
                cb_wait_front(cb_vnew3, 4u);
                copy_init(cb_w3);
                tile_regs_acquire();
                for (uint32_t d = 0u; d < 4u; ++d) {
                    copy_tile(cb_w3, d, d);
                }
                matmul_block_init(cb_m3, cb_vnew3, false, 4u, 1u, 1u);
                matmul_block(cb_m3, cb_vnew3, 0u, 0u, 0u, false, 4u, 1u, 1u);
                tile_regs_commit();
                tile_regs_wait();
                cb_pop_front(cb_w3, 4u);
                cb_pop_front(cb_m3, 1u);
                cb_pop_front(cb_vnew3, 4u);
                cb_reserve_back(cb_y3, 4u);
                for (uint32_t d = 0u; d < 4u; ++d) {
                    pack_tile(d, cb_y3);
                }
                cb_push_back(cb_y3, 4u);
                tile_regs_release();

                cb_wait_front(cb_y3, 4u);
                mul_init(cb_y3, cb_y3);
                tile_regs_acquire();
                for (uint32_t d = 0u; d < 4u; ++d) {
                    mul_tiles(cb_y3, cb_y3, d, d, d);
                }
                add_binary_tile_init();
                add_binary_tile(0u, 2u, 0u);
                add_binary_tile(1u, 3u, 1u);
                add_binary_tile(0u, 1u, 0u);
                tile_regs_commit();
                tile_regs_wait();
                cb_reserve_back(cb_t_tmp3, 1u);
                pack_tile(0u, cb_t_tmp3);
                cb_push_back(cb_t_tmp3, 1u);
                tile_regs_release();

                cb_wait_front(cb_t_tmp3, 1u);
                matmul_init(cb_t_tmp3, cb_invd3, 0u);
                tile_regs_acquire();
                matmul_tiles(cb_t_tmp3, cb_invd3, 0u, 0u, 0u);
                binop_with_scalar_tile_init();
                add_unary_tile(0u, 0x358637BDu);
                rsqrt_tile_init();
                rsqrt_tile(0u);
                tile_regs_commit();
                tile_regs_wait();
                cb_pop_front(cb_t_tmp3, 1u);
                cb_reserve_back(cb_t_upd3, 1u);
                pack_tile(0u, cb_t_upd3);
                cb_push_back(cb_t_upd3, 1u);
                tile_regs_release();

                cb_wait_front(cb_t_upd3, 1u);
                mul_init(cb_y3, cb_t_upd3);
                tile_regs_acquire();
                for (uint32_t d = 0u; d < 4u; ++d) {
                    mul_tiles(cb_y3, cb_t_upd3, d, 0u, d);
                }
                copy_init(cb_sn3);
                for (uint32_t d = 0u; d < 4u; ++d) {
                    copy_tile(cb_sn3, d, 4u + d);
                }
                mul_binary_tile_init();
                for (uint32_t d = 0u; d < 4u; ++d) {
                    mul_binary_tile(d, 4u + d, d);
                }
                tile_regs_commit();
                tile_regs_wait();
                cb_pop_front(cb_t_upd3, 1u);
                cb_pop_front(cb_y3, 4u);
                cb_reserve_back(cb_w3, 4u);
                for (uint32_t d = 0u; d < 4u; ++d) {
                    pack_tile(d, cb_w3);
                }
                cb_push_back(cb_w3, 4u);
                tile_regs_release();

                cb_wait_front(cb_z_in3, 4u);
                cb_wait_front(cb_w3, 4u);
                copy_init(cb_z_in3);
                tile_regs_acquire();
                for (uint32_t d = 0u; d < 4u; ++d) {
                    copy_tile(cb_z_in3, d, d);
                }
                sigmoid_tile_init();
                for (uint32_t d = 0u; d < 4u; ++d) {
                    sigmoid_tile(d);
                }
                copy_init(cb_w3);
                for (uint32_t d = 0u; d < 4u; ++d) {
                    copy_tile(cb_w3, d, 4u + d);
                }
                mul_binary_tile_init();
                for (uint32_t d = 0u; d < 4u; ++d) {
                    mul_binary_tile(d, 4u + d, d);
                }
                tile_regs_commit();
                tile_regs_wait();
                cb_pop_front(cb_z_in3, 4u);
                cb_pop_front(cb_w3, 4u);
                cb_reserve_back(cb_out3, 4u);
                for (uint32_t d = 0u; d < 4u; ++d) {
                    pack_tile(d, cb_out3);
                }
                cb_push_back(cb_out3, 4u);
                tile_regs_release();

                cb_pop_front(cb_ones3, 1u);
                cb_pop_front(cb_invd3, 1u);
                cb_pop_front(cb_sn3, 4u);
                cb_pop_front(cb_masks3, 5u);
                return;
            }
            m_tokens_rt = get_arg_val<uint32_t>(0);
                uint32_t sync_l1_addr = get_arg_val<uint32_t>(1);
            (void)sync_l1_addr;

            compute_kernel_hw_startup<SrcOrder::Reverse>(cb_s_in, cb_k_n, cb_out);
            cb_wait_front(cb_ones, 1);
            cb_wait_front(cb_inv_d, 1);
            cb_wait_front(cb_sn, 4);
            cb_wait_front(cb_masks, 10);

            if constexpr (tree_mode != 1u && tree_mode != 3u) {
                reconfig_full_operand_srca(cb_s_in);
                copy_init(cb_s_in);
                for (uint32_t b0 = 0u; b0 < 16u; b0 += 4u) {
                    cb_wait_front(cb_s_in, 4);
                    tile_regs_acquire();
                    for (uint32_t j = 0u; j < 4u; ++j) {
                        copy_tile(cb_s_in, j, j);
                    }
                    tile_regs_commit();
                    tile_regs_wait();
                    cb_pop_front(cb_s_in, 4);
                    cb_reserve_back(cb_s_ping, 4);
                    for (uint32_t j = 0u; j < 4u; ++j) {
                        pack_tile(j, cb_s_ping);
                    }
                    cb_push_back(cb_s_ping, 4);
                    tile_regs_release();
                }
            }
            reconfig_full_operand(cb_qk_raw, cb_qk_raw);

            uint32_t tm_cnt = (m_tokens_rt + 31u) >> 5;
            for (uint32_t tm = 0u; tm < tm_cnt; ++tm) {
                tt::CBIndex s_cur = (tm & 1u) ? cb_s_pong : cb_s_ping;
                tt::CBIndex s_next = (tm & 1u) ? cb_s_ping : cb_s_pong;

                if constexpr (tree_mode == 3u) {
                    constexpr tt::CBIndex cb_conv_tap = tt::CBIndex::c_4;
                    constexpr tt::CBIndex cb_conv_cw = tt::CBIndex::c_13;
                    for (uint32_t g = 0u; g < 3u; ++g) {
                        tt::CBIndex dst_cb = (g < 2u) ? cb_qk_raw : cb_vz_raw;
                        for (uint32_t d = 0u; d < 4u; ++d) {
                            cb_wait_front(cb_conv_tap, 4);
                            cb_wait_front(cb_conv_cw, 4);
                            mul_init(cb_conv_tap, cb_conv_cw);
                            tile_regs_acquire();
                            for (uint32_t tap = 0u; tap < 4u; ++tap) {
                                mul_tiles(cb_conv_tap, cb_conv_cw, tap, tap, tap);
                            }
                            add_binary_tile_init();
                            add_binary_tile(0u, 2u, 0u);
                            add_binary_tile(1u, 3u, 1u);
                            add_binary_tile(0u, 1u, 0u);
                            silu_tile_init();
                            silu_tile(0u);
                            tile_regs_commit();
                            tile_regs_wait();
                            cb_pop_front(cb_conv_tap, 4);
                            cb_pop_front(cb_conv_cw, 4);
                            cb_reserve_back(dst_cb, 1);
                            pack_tile(0u, dst_cb);
                            cb_push_back(dst_cb, 1);
                            tile_regs_release();
                        }
                    }
                }

                l2_norm_4_row(cb_qk_raw, cb_ones, cb_t_tmp, cb_t_upd, cb_mat4, cb_q_n, cb_q_n, 0u, 0x3DB504F3u);
                if constexpr (tree_mode == 1u || tree_mode == 3u) {
                    l2_norm_4_row(cb_qk_raw, cb_ones, cb_t_tmp, cb_t_upd, cb_mat4, cb_k_n, cb_k_n, 0u, 0x3F800000u);
                    wy_build_tree_scalars_and_gamma_sfpu(cb_ab_raw, cb_gam, cb_masks, cb_scal, cb_gam_ready, cb_t_tmp, cb_t_upd, cb_m);
                    cb_wait_front(cb_q_n, 4);
                    cb_wait_front(cb_k_n, 4);
                    cb_wait_front(cb_gam_ready, 2);
                } else {
                    wy_build_scalars_sfpu<(tree_mode == 2u)>(cb_ab_raw, cb_masks, cb_scal, cb_gam, cb_t_tmp, cb_t_upd, cb_m);
                    l2_norm_4_row(cb_qk_raw, cb_ones, cb_t_tmp, cb_t_upd, cb_mat4, cb_k_n, cb_k_n, 0u, 0x3F800000u);
                    cb_wait_front(cb_q_n, 4);
                    cb_wait_front(cb_k_n, 4);
                    cb_wait_front(cb_scal, 5);
                    wy_build_gamma_sfpu(cb_gam, cb_scal, cb_masks, cb_gam_ready, cb_t_tmp, cb_t_upd);
                    cb_wait_front(cb_gam_ready, 2);
                }

                cb_wait_front(s_cur, 16);
                uint32_t chunk_m = (tm + 1u < tm_cnt) ? 32u : (m_tokens_rt - (tm << 5));
                wy_build_T_and_Vnew(
                    cb_k_n, cb_vz_raw, cb_scal, cb_masks, cb_gam_ready, s_cur,
                    cb_w, cb_vnew, cb_mat4, cb_m, cb_t_cur, cb_t_tmp, cb_t_upd, chunk_m);

                mul_bcast_cols_init(cb_q_n, cb_scal);
                tile_regs_acquire();
                for (uint32_t d = 0u; d < 4u; ++d) {
                    mul_tiles_bcast_cols(cb_q_n, cb_scal, d, 1, d);
                }
                tile_regs_commit();
                tile_regs_wait();
                cb_reserve_back(cb_mat4, 4);
                for (uint32_t d = 0u; d < 4u; ++d) {
                    pack_tile(d, cb_mat4);
                }
                cb_push_back(cb_mat4, 4);
                tile_regs_release();

                cb_wait_front(cb_mat4, 4);
                reconfig_full_operand(s_cur, cb_mat4);
                matmul_init(cb_mat4, s_cur, 1);
                tile_regs_acquire();
                for (uint32_t ri = 0u; ri < 4u; ++ri) {
                    for (uint32_t cj = 0u; cj < 4u; ++cj) {
                        matmul_tiles(cb_mat4, s_cur, cj, ri * 4u + cj, ri);
                    }
                }
                tile_regs_commit();
                tile_regs_wait();
                cb_pop_front(cb_mat4, 4);
                cb_reserve_back(cb_w, 4);
                for (uint32_t ri = 0u; ri < 4u; ++ri) {
                    pack_tile(ri, cb_w);
                }
                cb_push_back(cb_w, 4);
                tile_regs_release();

                reconfig_full_operand(cb_k_n, cb_q_n);
                matmul_init(cb_q_n, cb_k_n, 1);
                tile_regs_acquire();
                for (uint32_t d = 0u; d < 4u; ++d) {
                    matmul_tiles(cb_q_n, cb_k_n, d, d, 0);
                }
                tile_regs_commit();
                tile_regs_wait();
                cb_pop_front(cb_q_n, 4);
                cb_reserve_back(cb_t_tmp, 1);
                pack_tile(0, cb_t_tmp);
                cb_push_back(cb_t_tmp, 1);
                tile_regs_release();

                cb_wait_front(cb_t_tmp, 1);
                mul_init(cb_t_tmp, cb_gam_ready);
                tile_regs_acquire();
                mul_tiles(cb_t_tmp, cb_gam_ready, 0, 0, 0);
                tile_regs_commit();
                tile_regs_wait();
                cb_pop_front(cb_t_tmp, 1);
                cb_pop_front(cb_gam_ready, 2);
                cb_reserve_back(cb_m, 1);
                pack_tile(0, cb_m);
                cb_push_back(cb_m, 1);
                tile_regs_release();

                cb_wait_front(cb_w, 4);
                cb_wait_front(cb_m, 1);
                cb_wait_front(cb_vnew, 4);
                copy_init(cb_w);
                tile_regs_acquire();
                for (uint32_t d = 0u; d < 4u; ++d) {
                    copy_tile(cb_w, d, d);
                }
                matmul_block_init(cb_m, cb_vnew, false, 4u, 1u, 1u);
                matmul_block(cb_m, cb_vnew, 0u, 0u, 0u, false, 4u, 1u, 1u);
                tile_regs_commit();
                tile_regs_wait();
                cb_pop_front(cb_w, 4);
                cb_pop_front(cb_m, 1);
                cb_reserve_back(cb_y, 4);
                for (uint32_t d = 0u; d < 4u; ++d) {
                    pack_tile(d, cb_y);
                }
                cb_push_back(cb_y, 4);
                tile_regs_release();

                if constexpr (tree_mode == 0u) {
                    wy_update_state(cb_k_n, cb_vnew, cb_scal, s_cur, cb_q_n, s_next, cb_w, cb_mat4);
                } else {
                    if constexpr (tree_mode == 1u || tree_mode == 2u || tree_mode == 3u) {
                        copy_init(cb_k_n);
                        tile_regs_acquire();
                        for (uint32_t d = 0u; d < 4u; ++d) {
                            copy_tile(cb_k_n, d, d);
                        }
                        tile_regs_commit();
                        tile_regs_wait();
                        cb_reserve_back(cb_s_wr, 4);
                        for (uint32_t d = 0u; d < 4u; ++d) {
                            pack_tile(d, cb_s_wr);
                        }
                        cb_push_back(cb_s_wr, 4);
                        tile_regs_release();

                        copy_init(cb_vnew);
                        tile_regs_acquire();
                        for (uint32_t d = 0u; d < 4u; ++d) {
                            copy_tile(cb_vnew, d, d);
                        }
                        tile_regs_commit();
                        tile_regs_wait();
                        cb_reserve_back(cb_s_wr, 4);
                        for (uint32_t d = 0u; d < 4u; ++d) {
                            pack_tile(d, cb_s_wr);
                        }
                        cb_push_back(cb_s_wr, 4);
                        tile_regs_release();
                    }
                    cb_pop_front(cb_vnew, 4);
                }
                cb_pop_front(cb_k_n, 4);
                cb_pop_front(cb_scal, (tree_mode == 1u || tree_mode == 3u) ? 3u : 5u);
                cb_pop_front(s_cur, 16);

                cb_wait_front(cb_y, 4);
                mul_init(cb_y, cb_y);
                tile_regs_acquire();
                for (uint32_t d = 0u; d < 4u; ++d) {
                    mul_tiles(cb_y, cb_y, d, d, d);
                }
                add_binary_tile_init();
                add_binary_tile(0u, 2u, 0u);
                add_binary_tile(1u, 3u, 1u);
                add_binary_tile(0u, 1u, 0u);
                tile_regs_commit();
                tile_regs_wait();
                cb_reserve_back(cb_t_tmp, 1);
                pack_tile(0, cb_t_tmp);
                cb_push_back(cb_t_tmp, 1);
                tile_regs_release();

                cb_wait_front(cb_t_tmp, 1);
                reduce_init<PoolType::SUM, ReduceDim::REDUCE_ROW>(cb_t_tmp, cb_inv_d, cb_t_upd);
                tile_regs_acquire();
                reduce_tile<PoolType::SUM, ReduceDim::REDUCE_ROW>(cb_t_tmp, cb_inv_d, 0, 0, 0);
                binop_with_scalar_tile_init();
                add_unary_tile(0, 0x358637BDu);
                rsqrt_tile_init();
                rsqrt_tile(0);
                tile_regs_commit();
                tile_regs_wait();
                cb_pop_front(cb_t_tmp, 1);
                cb_reserve_back(cb_t_upd, 1);
                pack_tile(0, cb_t_upd);
                cb_push_back(cb_t_upd, 1);
                tile_regs_release();
                reduce_uninit();

                cb_wait_front(cb_t_upd, 1);
                mul_bcast_cols_init(cb_y, cb_t_upd);
                tile_regs_acquire();
                for (uint32_t d = 0u; d < 4u; ++d) {
                    mul_tiles_bcast_cols(cb_y, cb_t_upd, d, 0, d);
                }
                copy_init(cb_sn);
                for (uint32_t d = 0u; d < 4u; ++d) {
                    copy_tile(cb_sn, d, 4u + d);
                }
                mul_binary_tile_init();
                for (uint32_t d = 0u; d < 4u; ++d) {
                    mul_binary_tile(d, 4u + d, d);
                }
                tile_regs_commit();
                tile_regs_wait();
                cb_pop_front(cb_t_upd, 1);
                cb_pop_front(cb_y, 4);
                cb_reserve_back(cb_w, 4);
                for (uint32_t d = 0u; d < 4u; ++d) {
                    pack_tile(d, cb_w);
                }
                cb_push_back(cb_w, 4);
                tile_regs_release();

                constexpr tt::CBIndex cb_z_src = (tree_mode == 3u) ? tt::CBIndex::c_23 : cb_vz_raw;
                cb_wait_front(cb_z_src, 4);
                cb_wait_front(cb_w, 4);
                copy_init(cb_z_src);
                tile_regs_acquire();
                for (uint32_t d = 0u; d < 4u; ++d) {
                    copy_tile(cb_z_src, d, d);
                }
                sigmoid_tile_init();
                for (uint32_t d = 0u; d < 4u; ++d) {
                    sigmoid_tile(d);
                }
                copy_init(cb_w);
                for (uint32_t d = 0u; d < 4u; ++d) {
                    copy_tile(cb_w, d, 4u + d);
                }
                mul_binary_tile_init();
                for (uint32_t d = 0u; d < 4u; ++d) {
                    mul_binary_tile(d, 4u + d, d);
                }
                tile_regs_commit();
                tile_regs_wait();
                cb_pop_front(cb_z_src, 4);
                cb_pop_front(cb_w, 4);
                cb_reserve_back(cb_out, 4);
                for (uint32_t d = 0u; d < 4u; ++d) {
                    pack_tile(d, cb_out);
                }
                cb_push_back(cb_out, 4);
                tile_regs_release();
            }

            if constexpr (tree_mode == 0u) {
                if (tm_cnt > 0u) {
                    tt::CBIndex s_final = (tm_cnt & 1u) ? cb_s_pong : cb_s_ping;
                    cb_wait_front(s_final, 16);
                    reconfig_full_operand_srca(s_final);
                    pack_reconfig_data_format(cb_s_wr);
                    copy_init(s_final);
                    for (uint32_t b0 = 0u; b0 < 16u; b0 += 4u) {
                        tile_regs_acquire();
                        for (uint32_t j = 0u; j < 4u; ++j) {
                            copy_tile(s_final, b0 + j, j);
                        }
                        tile_regs_commit();
                        tile_regs_wait();
                        cb_reserve_back(cb_s_wr, 4);
                        for (uint32_t j = 0u; j < 4u; ++j) {
                            pack_tile(j, cb_s_wr);
                        }
                        cb_push_back(cb_s_wr, 4);
                        tile_regs_release();
                    }
                    cb_pop_front(s_final, 16);
                }
            }
            cb_pop_front(cb_sn, 4);
            cb_pop_front(cb_masks, 10);
            return;
        }

        constexpr tt::CBIndex cb_s_in = tt::CBIndex::c_0;
        constexpr tt::CBIndex cb_qk_row = tt::CBIndex::c_1;
        constexpr tt::CBIndex cb_v_col = tt::CBIndex::c_3;
        constexpr tt::CBIndex cb_z_row = tt::CBIndex::c_4;
        constexpr tt::CBIndex cb_gb = tt::CBIndex::c_5;
        constexpr tt::CBIndex cb_sn = tt::CBIndex::c_6;
        constexpr tt::CBIndex cb_ones = tt::CBIndex::c_7;
        constexpr tt::CBIndex cb_inv_d = tt::CBIndex::c_8;
        constexpr tt::CBIndex cb_q_col = tt::CBIndex::c_9;
        constexpr tt::CBIndex cb_k_col = tt::CBIndex::c_10;
        constexpr tt::CBIndex cb_out = tt::CBIndex::c_16;
        constexpr tt::CBIndex cb_fb = tt::CBIndex::c_17;
        constexpr tt::CBIndex cb_s_wr = tt::CBIndex::c_20;
        constexpr tt::CBIndex cb_s_tmp = tt::CBIndex::c_23;
        constexpr tt::CBIndex cb_s_ping = tt::CBIndex::c_24;
        constexpr tt::CBIndex cb_pred = tt::CBIndex::c_26;
        constexpr tt::CBIndex cb_delta = tt::CBIndex::c_29;
        constexpr tt::CBIndex cb_tmp = tt::CBIndex::c_30;
        constexpr tt::CBIndex cb_k_norm = tt::CBIndex::c_31;

        compute_kernel_hw_startup<SrcOrder::Reverse>(cb_s_in, cb_k_col, cb_out);
        cb_wait_front(cb_ones, 1);
        cb_wait_front(cb_inv_d, 1);
        cb_wait_front(cb_sn, 4);

        for (uint32_t t = 0; t < m_tokens_rt; ++t) {
            l2_norm_4_row(cb_qk_row, cb_ones, cb_tmp, cb_pred, cb_delta, cb_fb, cb_k_norm, 0u, 0x3DB504F3u);
            l2_norm_4_row(cb_qk_row, cb_ones, cb_tmp, cb_pred, cb_delta, cb_fb, cb_k_norm, 1u, 0x3F800000u);

            cb_wait_front(cb_gb, 2);
            mul_init(cb_s_in, cb_gb);
            for (uint32_t i = 0; i < 16u; ++i) {
                cb_wait_front(cb_s_in, 1);
                tile_regs_acquire();
                mul_tiles(cb_s_in, cb_gb, 0, 0, 0);
                tile_regs_commit();
                tile_regs_wait();
                cb_pop_front(cb_s_in, 1);
                cb_reserve_back(cb_s_tmp, 1);
                pack_tile(0, cb_s_tmp);
                cb_push_back(cb_s_tmp, 1);
                tile_regs_release();
            }

            cb_wait_front(cb_s_tmp, 16);
            cb_wait_front(cb_k_col, 4);
            matmul_init(cb_s_tmp, cb_k_col);
            tile_regs_acquire();
            for (uint32_t ri = 0u; ri < 4u; ++ri) {
                for (uint32_t cj = 0u; cj < 4u; ++cj) {
                    matmul_tiles(cb_s_tmp, cb_k_col, ri * 4u + cj, cj, ri);
                }
            }
            tile_regs_commit();
            tile_regs_wait();
            cb_reserve_back(cb_pred, 4);
            for (uint32_t ri = 0u; ri < 4u; ++ri) {
                pack_tile(ri, cb_pred);
            }
            cb_push_back(cb_pred, 4);
            tile_regs_release();
            cb_pop_front(cb_k_col, 4);

            cb_wait_front(cb_v_col, 4);
            cb_wait_front(cb_pred, 4);
            sub_init(cb_v_col, cb_pred);
            tile_regs_acquire();
            for (uint32_t ri = 0u; ri < 4u; ++ri) {
                sub_tiles(cb_v_col, cb_pred, ri, ri, ri);
            }
            tile_regs_commit();
            tile_regs_wait();
            cb_pop_front(cb_v_col, 4);
            cb_pop_front(cb_pred, 4);
            cb_reserve_back(cb_pred, 4);
            for (uint32_t ri = 0u; ri < 4u; ++ri) {
                pack_tile(ri, cb_pred);
            }
            cb_push_back(cb_pred, 4);
            tile_regs_release();

            cb_wait_front(cb_pred, 4);
            mul_init(cb_pred, cb_gb);
            tile_regs_acquire();
            for (uint32_t ri = 0u; ri < 4u; ++ri) {
                mul_tiles(cb_pred, cb_gb, ri, 1, ri);
            }
            tile_regs_commit();
            tile_regs_wait();
            cb_pop_front(cb_pred, 4);
            cb_pop_front(cb_gb, 2);
            cb_reserve_back(cb_delta, 4);
            for (uint32_t ri = 0u; ri < 4u; ++ri) {
                pack_tile(ri, cb_delta);
            }
            cb_push_back(cb_delta, 4);
            tile_regs_release();

            cb_wait_front(cb_delta, 4);
            cb_wait_front(cb_k_norm, 4);
            for (uint32_t ri = 0u; ri < 4u; ++ri) {
                matmul_init(cb_delta, cb_k_norm);
                tile_regs_acquire();
                for (uint32_t cj = 0u; cj < 4u; ++cj) {
                    matmul_tiles(cb_delta, cb_k_norm, ri, cj, cj);
                }
                tile_regs_commit();
                tile_regs_wait();
                cb_reserve_back(cb_pred, 4);
                for (uint32_t cj = 0u; cj < 4u; ++cj) {
                    pack_tile(cj, cb_pred);
                }
                cb_push_back(cb_pred, 4);
                tile_regs_release();

                cb_wait_front(cb_pred, 4);
                add_init(cb_s_tmp, cb_pred);
                tile_regs_acquire();
                for (uint32_t cj = 0u; cj < 4u; ++cj) {
                    add_tiles(cb_s_tmp, cb_pred, ri * 4u + cj, cj, cj);
                }
                tile_regs_commit();
                tile_regs_wait();
                cb_pop_front(cb_pred, 4);
                cb_reserve_back(cb_s_ping, 4);
                for (uint32_t cj = 0u; cj < 4u; ++cj) {
                    pack_tile(cj, cb_s_ping);
                }
                cb_push_back(cb_s_ping, 4);
                tile_regs_release();
            }
            cb_pop_front(cb_s_tmp, 16);
            cb_pop_front(cb_delta, 4);
            cb_pop_front(cb_k_norm, 4);

            cb_wait_front(cb_s_ping, 16);
            cb_wait_front(cb_q_col, 4);
            matmul_init(cb_s_ping, cb_q_col);
            tile_regs_acquire();
            for (uint32_t ri = 0u; ri < 4u; ++ri) {
                for (uint32_t cj = 0u; cj < 4u; ++cj) {
                    matmul_tiles(cb_s_ping, cb_q_col, ri * 4u + cj, cj, ri);
                }
            }
            tile_regs_commit();
            tile_regs_wait();
            cb_reserve_back(cb_fb, 4);
            for (uint32_t ri = 0u; ri < 4u; ++ri) {
                pack_tile(ri, cb_fb);
            }
            cb_push_back(cb_fb, 4);
            tile_regs_release();
            cb_pop_front(cb_q_col, 4);

            copy_init(cb_s_ping);
            for (uint32_t i = 0; i < 16u; ++i) {
                tile_regs_acquire();
                copy_tile(cb_s_ping, i, 0);
                tile_regs_commit();
                tile_regs_wait();
                cb_reserve_back(cb_s_wr, 1);
                pack_tile(0, cb_s_wr);
                cb_push_back(cb_s_wr, 1);
                tile_regs_release();
            }
            cb_pop_front(cb_s_ping, 16);

            cb_wait_front(cb_qk_row, 4);
            for (uint32_t d = 0; d < 4u; ++d) {
                mul_init(cb_qk_row, cb_qk_row);
                tile_regs_acquire();
                mul_tiles(cb_qk_row, cb_qk_row, d, d, 0);
                tile_regs_commit();
                tile_regs_wait();
                cb_reserve_back(cb_tmp, 1);
                pack_tile(0, cb_tmp);
                cb_push_back(cb_tmp, 1);
                tile_regs_release();

                cb_wait_front(cb_tmp, 1);
                reduce_init<PoolType::SUM, ReduceDim::REDUCE_ROW>(cb_tmp, cb_inv_d, cb_pred);
                tile_regs_acquire();
                reduce_tile<PoolType::SUM, ReduceDim::REDUCE_ROW>(cb_tmp, cb_inv_d, 0, 0, 0);
                tile_regs_commit();
                tile_regs_wait();
                if (d == 0u) {
                    cb_reserve_back(cb_pred, 1);
                    pack_tile(0, cb_pred);
                    cb_push_back(cb_pred, 1);
                    tile_regs_release();
                    reduce_uninit();
                    cb_pop_front(cb_tmp, 1);
                } else {
                    cb_reserve_back(cb_tmp, 1);
                    pack_tile(0, cb_tmp);
                    cb_push_back(cb_tmp, 1);
                    tile_regs_release();
                    reduce_uninit();
                    cb_pop_front(cb_tmp, 1);

                    cb_wait_front(cb_pred, 1);
                    cb_wait_front(cb_tmp, 1);
                    add_init(cb_pred, cb_tmp);
                    tile_regs_acquire();
                    add_tiles(cb_pred, cb_tmp, 0, 0, 0);
                    tile_regs_commit();
                    tile_regs_wait();
                    cb_pop_front(cb_pred, 1);
                    cb_pop_front(cb_tmp, 1);
                    cb_reserve_back(cb_pred, 1);
                    pack_tile(0, cb_pred);
                    cb_push_back(cb_pred, 1);
                    tile_regs_release();
                }
            }

            cb_wait_front(cb_pred, 1);
            copy_init(cb_pred);
            tile_regs_acquire();
            copy_tile(cb_pred, 0, 0);
            binop_with_scalar_tile_init();
            add_unary_tile(0, 0x358637BDu);
            rsqrt_tile_init();
            rsqrt_tile(0);
            tile_regs_commit();
            tile_regs_wait();
            cb_pop_front(cb_pred, 1);
            cb_reserve_back(cb_pred, 1);
            pack_tile(0, cb_pred);
            cb_push_back(cb_pred, 1);
            tile_regs_release();

            cb_wait_front(cb_pred, 1);
            cb_wait_front(cb_z_row, 4);
            for (uint32_t d = 0; d < 4u; ++d) {
                mul_bcast_cols_init(cb_qk_row, cb_pred);
                tile_regs_acquire();
                mul_tiles_bcast_cols(cb_qk_row, cb_pred, d, 0, 0);
                tile_regs_commit();
                tile_regs_wait();
                cb_reserve_back(cb_tmp, 1);
                pack_tile(0, cb_tmp);
                cb_push_back(cb_tmp, 1);
                tile_regs_release();

                cb_wait_front(cb_tmp, 1);
                mul_init(cb_tmp, cb_sn);
                tile_regs_acquire();
                mul_tiles(cb_tmp, cb_sn, 0, d, 0);
                tile_regs_commit();
                tile_regs_wait();
                cb_pop_front(cb_tmp, 1);
                cb_reserve_back(cb_delta, 1);
                pack_tile(0, cb_delta);
                cb_push_back(cb_delta, 1);
                tile_regs_release();

                copy_init(cb_z_row);
                tile_regs_acquire();
                copy_tile(cb_z_row, d, 0);
                sigmoid_tile_init();
                sigmoid_tile(0);
                tile_regs_commit();
                tile_regs_wait();
                cb_reserve_back(cb_tmp, 1);
                pack_tile(0, cb_tmp);
                cb_push_back(cb_tmp, 1);
                tile_regs_release();

                cb_wait_front(cb_delta, 1);
                cb_wait_front(cb_tmp, 1);
                mul_init(cb_delta, cb_tmp);
                tile_regs_acquire();
                mul_tiles(cb_delta, cb_tmp, 0, 0, 0);
                tile_regs_commit();
                tile_regs_wait();
                cb_pop_front(cb_delta, 1);
                cb_pop_front(cb_tmp, 1);
                cb_reserve_back(cb_out, 1);
                pack_tile(0, cb_out);
                cb_push_back(cb_out, 1);
                tile_regs_release();
            }
            cb_pop_front(cb_pred, 1);
            cb_pop_front(cb_qk_row, 4);
            cb_pop_front(cb_z_row, 4);
        }
        cb_pop_front(cb_sn, 4);
    } else if constexpr (STAGE == 2u) {
        constexpr tt::CBIndex cb_s_in = tt::CBIndex::c_0;
        constexpr tt::CBIndex cb_k_raw = tt::CBIndex::c_2;
        constexpr tt::CBIndex cb_v_raw = tt::CBIndex::c_3;
        constexpr tt::CBIndex cb_scal = tt::CBIndex::c_5;
        constexpr tt::CBIndex cb_ones = tt::CBIndex::c_7;
        constexpr tt::CBIndex cb_masks = tt::CBIndex::c_9;
        constexpr tt::CBIndex cb_gam = tt::CBIndex::c_10;
        constexpr tt::CBIndex cb_s_wr = tt::CBIndex::c_16;
        constexpr tt::CBIndex cb_t_upd = tt::CBIndex::c_17;
        constexpr tt::CBIndex cb_t_cur = tt::CBIndex::c_18;
        constexpr tt::CBIndex cb_t_tmp = tt::CBIndex::c_19;
        constexpr tt::CBIndex cb_row_tmp = tt::CBIndex::c_21;
        constexpr tt::CBIndex cb_k_n = tt::CBIndex::c_22;
        constexpr tt::CBIndex cb_s_ping = tt::CBIndex::c_24;
        constexpr tt::CBIndex cb_w = tt::CBIndex::c_26;
        constexpr tt::CBIndex cb_vnew = tt::CBIndex::c_27;
        constexpr tt::CBIndex cb_mat4 = tt::CBIndex::c_29;
        constexpr tt::CBIndex cb_m = tt::CBIndex::c_30;
        constexpr tt::CBIndex cb_gam_ready = tt::CBIndex::c_31;

        compute_kernel_hw_startup<SrcOrder::Reverse>(cb_s_in, cb_k_n, cb_s_wr);
        cb_wait_front(cb_ones, 1);
        cb_wait_front(cb_masks, 8);

        copy_init(cb_s_in);
        for (uint32_t b0 = 0u; b0 < 16u; b0 += 4u) {
            cb_wait_front(cb_s_in, 4);
            tile_regs_acquire();
            for (uint32_t j = 0u; j < 4u; ++j) {
                copy_tile(cb_s_in, j, j);
            }
            tile_regs_commit();
            tile_regs_wait();
            cb_pop_front(cb_s_in, 4);
            cb_reserve_back(cb_s_ping, 4);
            for (uint32_t j = 0u; j < 4u; ++j) {
                pack_tile(j, cb_s_ping);
            }
            cb_push_back(cb_s_ping, 4);
            tile_regs_release();
        }
        cb_wait_front(cb_s_ping, 16);

        l2_norm_4_row(cb_k_raw, cb_ones, cb_t_tmp, cb_t_upd, cb_mat4, cb_k_n, cb_k_n, 0u, 0x3F800000u);

        cb_wait_front(cb_k_n, 4);
        cb_wait_front(cb_scal, 5);

        wy_build_gamma_sfpu(cb_gam, cb_scal, cb_masks, cb_gam_ready, cb_t_tmp, cb_t_upd);
        cb_wait_front(cb_gam_ready, 2);

        wy_build_T_and_Vnew(
            cb_k_n, cb_v_raw, cb_scal, cb_masks, cb_gam_ready, cb_s_ping,
            cb_w, cb_vnew, cb_mat4, cb_m, cb_t_cur, cb_t_tmp, cb_t_upd);
        cb_pop_front(cb_gam_ready, 2);

        cb_wait_front(cb_vnew, 4);
        wy_update_state(cb_k_n, cb_vnew, cb_scal, cb_s_ping, cb_row_tmp, cb_s_wr, cb_w, cb_mat4);
        cb_pop_front(cb_k_n, 4);
        cb_pop_front(cb_scal, 5);
        cb_pop_front(cb_s_ping, 16);
        cb_pop_front(cb_masks, 8);
    } else if constexpr (STAGE == 3u) {
        uint32_t tm_cnt = get_arg_val<uint32_t>(0);
        constexpr tt::CBIndex cb_a = tt::CBIndex::c_0;
        constexpr tt::CBIndex cb_b = tt::CBIndex::c_1;
        constexpr tt::CBIndex cb_sa = tt::CBIndex::c_2;
        constexpr tt::CBIndex cb_sdt = tt::CBIndex::c_3;
        constexpr tt::CBIndex cb_out_g = tt::CBIndex::c_16;
        constexpr tt::CBIndex cb_out_b = tt::CBIndex::c_17;
        constexpr tt::CBIndex cb_tmp = tt::CBIndex::c_24;
        compute_kernel_hw_startup<SrcOrder::Reverse>(cb_a, cb_sdt, cb_out_g);
        cb_wait_front(cb_sa, 1);
        cb_wait_front(cb_sdt, 1);
        for (uint32_t i = 0u; i < tm_cnt; ++i) {
            cb_wait_front(cb_a, 1);
            add_init(cb_a, cb_sdt);
            tile_regs_acquire();
            add_tiles(cb_a, cb_sdt, 0, 0, 0);
            softplus_tile_init();
            softplus_tile(0, 0x3F800000u, 0x3F800000u, 0x41A00000u);
            tile_regs_commit();
            tile_regs_wait();
            cb_pop_front(cb_a, 1);
            cb_reserve_back(cb_tmp, 1);
            pack_tile(0, cb_tmp);
            cb_push_back(cb_tmp, 1);
            tile_regs_release();

            cb_wait_front(cb_tmp, 1);
            mul_init(cb_tmp, cb_sa);
            tile_regs_acquire();
            mul_tiles(cb_tmp, cb_sa, 0, 0, 0);
            tile_regs_commit();
            tile_regs_wait();
            cb_pop_front(cb_tmp, 1);
            cb_reserve_back(cb_out_g, 1);
            pack_tile(0, cb_out_g);
            cb_push_back(cb_out_g, 1);
            tile_regs_release();

            cb_wait_front(cb_b, 1);
            copy_init(cb_b);
            tile_regs_acquire();
            copy_tile(cb_b, 0, 0);
            sigmoid_tile_init();
            sigmoid_tile(0);
            tile_regs_commit();
            tile_regs_wait();
            cb_pop_front(cb_b, 1);
            cb_reserve_back(cb_out_b, 1);
            pack_tile(0, cb_out_b);
            cb_push_back(cb_out_b, 1);
            tile_regs_release();
        }
        cb_pop_front(cb_sa, 1);
        cb_pop_front(cb_sdt, 1);
    } else if constexpr (STAGE == 5u) {
        uint32_t num_heads = get_arg_val<uint32_t>(0);
        constexpr tt::CBIndex cb_s_in = tt::CBIndex::c_0;
        constexpr tt::CBIndex cb_k_n = tt::CBIndex::c_2;
        constexpr tt::CBIndex cb_vnew = tt::CBIndex::c_3;
        constexpr tt::CBIndex cb_scal = tt::CBIndex::c_5;
        constexpr tt::CBIndex cb_s_wr = tt::CBIndex::c_16;
        constexpr tt::CBIndex cb_row_tmp = tt::CBIndex::c_21;
        constexpr tt::CBIndex cb_w = tt::CBIndex::c_26;
        constexpr tt::CBIndex cb_scratch = tt::CBIndex::c_27;
        constexpr tt::CBIndex cb_mat4 = tt::CBIndex::c_29;

        compute_kernel_hw_startup<SrcOrder::Reverse>(cb_s_in, cb_k_n, cb_s_wr);
        for (uint32_t hi = 0u; hi < num_heads; ++hi) {
            cb_wait_front(cb_scal, 5);
            cb_wait_front(cb_k_n, 4);
            cb_wait_front(cb_vnew, 4);
            cb_wait_front(cb_s_in, 16);
            wy_update_state(cb_k_n, cb_vnew, cb_scal, cb_s_in, cb_row_tmp, cb_s_wr, cb_w, cb_mat4, cb_scratch);
            cb_pop_front(cb_k_n, 4);
            cb_pop_front(cb_scal, 5);
            cb_pop_front(cb_s_in, 16);
        }
    } else if constexpr (STAGE == 7u) {
        uint32_t m_tokens_rt = get_arg_val<uint32_t>(0);
        uint32_t phase = get_arg_val<uint32_t>(1);

        constexpr tt::CBIndex cb_qk_raw = tt::CBIndex::c_1;
        constexpr tt::CBIndex cb_ab_raw = tt::CBIndex::c_2;
        constexpr tt::CBIndex cb_v_raw = tt::CBIndex::c_3;
        constexpr tt::CBIndex cb_scal = tt::CBIndex::c_5;
        constexpr tt::CBIndex cb_ones = tt::CBIndex::c_7;
        constexpr tt::CBIndex cb_masks = tt::CBIndex::c_9;
        constexpr tt::CBIndex cb_gam = tt::CBIndex::c_10;
        constexpr tt::CBIndex cb_pkt_out = tt::CBIndex::c_16;
        constexpr tt::CBIndex cb_t_upd = tt::CBIndex::c_17;
        constexpr tt::CBIndex cb_t_cur = tt::CBIndex::c_18;
        constexpr tt::CBIndex cb_t_tmp = tt::CBIndex::c_19;
        constexpr tt::CBIndex cb_q_n = tt::CBIndex::c_21;
        constexpr tt::CBIndex cb_k_n = tt::CBIndex::c_22;
        constexpr tt::CBIndex cb_mat4 = tt::CBIndex::c_29;
        constexpr tt::CBIndex cb_m = tt::CBIndex::c_30;
        constexpr tt::CBIndex cb_gam_ready = tt::CBIndex::c_31;

        compute_kernel_hw_startup<SrcOrder::Reverse>(cb_masks, cb_k_n, cb_pkt_out);
        cb_wait_front(cb_ones, 1);
        cb_wait_front(cb_masks, 10);

        uint32_t tm_cnt = (m_tokens_rt + 31u) >> 5;
        for (uint32_t tm = phase; tm < tm_cnt; tm += 2u) {
            l2_norm_4_row(cb_qk_raw, cb_ones, cb_t_tmp, cb_t_upd, cb_mat4, cb_q_n, cb_q_n, 0u, 0x3DB504F3u);
            wy_build_scalars_sfpu<false>(cb_ab_raw, cb_masks, cb_scal, cb_gam, cb_t_tmp, cb_t_upd, cb_m);
            l2_norm_4_row(cb_qk_raw, cb_ones, cb_t_tmp, cb_t_upd, cb_mat4, cb_k_n, cb_k_n, 0u, 0x3F800000u);
            cb_wait_front(cb_q_n, 4);
            cb_wait_front(cb_k_n, 4);
            cb_wait_front(cb_scal, 5);
            wy_build_gamma_sfpu(cb_gam, cb_scal, cb_masks, cb_gam_ready, cb_t_tmp, cb_t_upd);
            cb_wait_front(cb_gam_ready, 2);

            matmul_init(cb_k_n, cb_k_n, 1);
            tile_regs_acquire();
            for (uint32_t d = 0u; d < 4u; ++d) {
                matmul_tiles(cb_k_n, cb_k_n, d, d, 0);
            }
            tile_regs_commit();
            tile_regs_wait();
            cb_reserve_back(cb_t_tmp, 1);
            pack_tile(0, cb_t_tmp);
            cb_push_back(cb_t_tmp, 1);
            tile_regs_release();

            cb_wait_front(cb_t_tmp, 1);
            mul_init(cb_t_tmp, cb_gam_ready);
            tile_regs_acquire();
            mul_tiles(cb_t_tmp, cb_gam_ready, 0, 1, 0);
            tile_regs_commit();
            tile_regs_wait();
            cb_pop_front(cb_t_tmp, 1);
            cb_reserve_back(cb_m, 1);
            pack_tile(0, cb_m);
            cb_push_back(cb_m, 1);
            tile_regs_release();

            cb_wait_front(cb_m, 1);
            copy_init(cb_masks);
            tile_regs_acquire();
            copy_tile(cb_masks, 0, 1);
            triangle_solve_tile_init();
            triangle_solve_tile<DataFormat::Float16_b, false, true, true>(cb_m, 0, 1, 0);
            tile_regs_commit();
            tile_regs_wait();
            cb_pop_front(cb_m, 1);
            cb_reserve_back(cb_t_cur, 1);
            pack_tile(0, cb_t_cur);
            cb_push_back(cb_t_cur, 1);
            tile_regs_release();

            cb_reserve_back(cb_pkt_out, 18);

            mul_bcast_cols_init(cb_k_n, cb_scal);
            tile_regs_acquire();
            for (uint32_t d = 0u; d < 4u; ++d) {
                mul_tiles_bcast_cols(cb_k_n, cb_scal, d, 2, d);
            }
            tile_regs_commit();
            tile_regs_wait();
            cb_reserve_back(cb_mat4, 4);
            for (uint32_t d = 0u; d < 4u; ++d) {
                pack_tile(d, cb_mat4);
            }
            cb_push_back(cb_mat4, 4);
            tile_regs_release();

            cb_wait_front(cb_t_cur, 1);
            cb_wait_front(cb_mat4, 4);
            matmul_block_init(cb_t_cur, cb_mat4, false, 4u, 1u, 1u);
            tile_regs_acquire();
            matmul_block(cb_t_cur, cb_mat4, 0u, 0u, 0u, false, 4u, 1u, 1u);
            tile_regs_commit();
            tile_regs_wait();
            cb_pop_front(cb_mat4, 4);
            for (uint32_t d = 0u; d < 4u; ++d) {
                pack_tile<true>(d, cb_pkt_out, d);
            }
            tile_regs_release();

            cb_wait_front(cb_v_raw, 4);
            reconfig_data_format<SrcOrder::Regular>(cb_v_raw, cb_scal);
            mul_bcast_cols_init(cb_v_raw, cb_scal);
            tile_regs_acquire();
            for (uint32_t d = 0u; d < 4u; ++d) {
                mul_tiles_bcast_cols(cb_v_raw, cb_scal, d, 0, d);
            }
            tile_regs_commit();
            tile_regs_wait();
            cb_pop_front(cb_v_raw, 4);
            cb_reserve_back(cb_mat4, 4);
            for (uint32_t d = 0u; d < 4u; ++d) {
                pack_tile(d, cb_mat4);
            }
            cb_push_back(cb_mat4, 4);
            tile_regs_release();
            reconfig_data_format<SrcOrder::Regular>(cb_ones, cb_ones);

            cb_wait_front(cb_mat4, 4);
            matmul_block_init(cb_t_cur, cb_mat4, false, 4u, 1u, 1u);
            tile_regs_acquire();
            matmul_block(cb_t_cur, cb_mat4, 0u, 0u, 0u, false, 4u, 1u, 1u);
            tile_regs_commit();
            tile_regs_wait();
            cb_pop_front(cb_mat4, 4);
            cb_pop_front(cb_t_cur, 1);
            for (uint32_t d = 0u; d < 4u; ++d) {
                pack_tile<true>(d, cb_pkt_out, 4u + d);
            }
            tile_regs_release();

            mul_bcast_cols_init(cb_q_n, cb_scal);
            tile_regs_acquire();
            for (uint32_t d = 0u; d < 4u; ++d) {
                mul_tiles_bcast_cols(cb_q_n, cb_scal, d, 1, d);
            }
            tile_regs_commit();
            tile_regs_wait();
            for (uint32_t d = 0u; d < 4u; ++d) {
                pack_tile<true>(d, cb_pkt_out, 8u + d);
            }
            tile_regs_release();

            matmul_init(cb_q_n, cb_k_n, 1);
            tile_regs_acquire();
            for (uint32_t d = 0u; d < 4u; ++d) {
                matmul_tiles(cb_q_n, cb_k_n, d, d, 0);
            }
            tile_regs_commit();
            tile_regs_wait();
            cb_pop_front(cb_q_n, 4);
            cb_reserve_back(cb_t_tmp, 1);
            pack_tile(0, cb_t_tmp);
            cb_push_back(cb_t_tmp, 1);
            tile_regs_release();

            cb_wait_front(cb_t_tmp, 1);
            mul_init(cb_t_tmp, cb_gam_ready);
            tile_regs_acquire();
            mul_tiles(cb_t_tmp, cb_gam_ready, 0, 0, 0);
            tile_regs_commit();
            tile_regs_wait();
            cb_pop_front(cb_t_tmp, 1);
            cb_pop_front(cb_gam_ready, 2);
            pack_tile<true>(0, cb_pkt_out, 12u);
            tile_regs_release();

            mul_bcast_cols_init(cb_k_n, cb_scal);
            tile_regs_acquire();
            for (uint32_t d = 0u; d < 4u; ++d) {
                mul_tiles_bcast_cols(cb_k_n, cb_scal, d, 3, d);
            }
            tile_regs_commit();
            tile_regs_wait();
            cb_pop_front(cb_k_n, 4);
            cb_reserve_back(cb_mat4, 4);
            for (uint32_t d = 0u; d < 4u; ++d) {
                pack_tile(d, cb_mat4);
            }
            cb_push_back(cb_mat4, 4);
            tile_regs_release();

            cb_wait_front(cb_mat4, 4);
            transpose_init(cb_mat4);
            tile_regs_acquire();
            for (uint32_t d = 0u; d < 4u; ++d) {
                transpose_tile(cb_mat4, d, d);
            }
            tile_regs_commit();
            tile_regs_wait();
            cb_pop_front(cb_mat4, 4);
            for (uint32_t d = 0u; d < 4u; ++d) {
                pack_tile<true>(d, cb_pkt_out, 13u + d);
            }
            tile_regs_release();

            copy_init(cb_scal);
            tile_regs_acquire();
            copy_tile(cb_scal, 4, 0);
            tile_regs_commit();
            tile_regs_wait();
            cb_pop_front(cb_scal, 5);
            pack_tile<true>(0, cb_pkt_out, 17u);
            tile_regs_release();

            cb_push_back(cb_pkt_out, 18);
        }
        cb_pop_front(cb_ones, 1);
        cb_pop_front(cb_masks, 10);
    } else if constexpr (STAGE == 8u) {
        uint32_t m_tokens_rt = get_arg_val<uint32_t>(0);

        constexpr tt::CBIndex cb_s_in = tt::CBIndex::c_0;
        constexpr tt::CBIndex cb_pkt_0 = tt::CBIndex::c_1;
        constexpr tt::CBIndex cb_pkt_1 = tt::CBIndex::c_2;
        constexpr tt::CBIndex cb_z_raw = tt::CBIndex::c_3;
        constexpr tt::CBIndex cb_sn = tt::CBIndex::c_6;
        constexpr tt::CBIndex cb_inv_d = tt::CBIndex::c_8;
        constexpr tt::CBIndex cb_out = tt::CBIndex::c_16;
        constexpr tt::CBIndex cb_t_upd = tt::CBIndex::c_17;
        constexpr tt::CBIndex cb_t_tmp = tt::CBIndex::c_19;
        constexpr tt::CBIndex cb_s_wr = tt::CBIndex::c_20;
        constexpr tt::CBIndex cb_s_ping = tt::CBIndex::c_24;
        constexpr tt::CBIndex cb_s_pong = tt::CBIndex::c_25;
        constexpr tt::CBIndex cb_w = tt::CBIndex::c_26;
        constexpr tt::CBIndex cb_vnew = tt::CBIndex::c_27;
        constexpr tt::CBIndex cb_y = tt::CBIndex::c_28;
        constexpr tt::CBIndex cb_mat4 = tt::CBIndex::c_29;

        compute_kernel_hw_startup<SrcOrder::Reverse>(cb_s_in, cb_pkt_0, cb_s_ping);
        cb_wait_front(cb_inv_d, 1);
        cb_wait_front(cb_sn, 4);

        cb_wait_front(cb_s_in, 16);
        transpose_init(cb_s_in);
        for (uint32_t cj = 0u; cj < 4u; ++cj) {
            tile_regs_acquire();
            for (uint32_t ri = 0u; ri < 4u; ++ri) {
                transpose_tile(cb_s_in, ri * 4u + cj, ri);
            }
            tile_regs_commit();
            tile_regs_wait();
            cb_reserve_back(cb_s_ping, 4);
            for (uint32_t ri = 0u; ri < 4u; ++ri) {
                pack_tile(ri, cb_s_ping);
            }
            cb_push_back(cb_s_ping, 4);
            tile_regs_release();
        }
        cb_pop_front(cb_s_in, 16);

        uint32_t tm_cnt = (m_tokens_rt + 31u) >> 5;
        for (uint32_t tm = 0u; tm < tm_cnt; ++tm) {
            tt::CBIndex s_cur = (tm & 1u) ? cb_s_pong : cb_s_ping;
            tt::CBIndex s_next = (tm & 1u) ? cb_s_ping : cb_s_pong;
            tt::CBIndex cb_pkt = (tm & 1u) ? cb_pkt_1 : cb_pkt_0;
            cb_wait_front(s_cur, 16);
            cb_wait_front(cb_pkt, 18);

            bh_replay_mm_init<false>(cb_pkt, s_cur, 4u, 4u);
            UNPACK((bh_rflow::init(cb_pkt, s_cur, 4u, 4u)));
            tile_regs_acquire();
            UNPACK((bh_rflow::row(cb_pkt, s_cur, 0u, 0u)));
            bh_replay_mm_math(0u, 4u, 4u);
            tile_regs_commit();
            tile_regs_wait();
            cb_reserve_back(cb_mat4, 4);
            for (uint32_t ri = 0u; ri < 4u; ++ri) {
                pack_tile(ri, cb_mat4);
            }
            cb_push_back(cb_mat4, 4);
            tile_regs_release();

            tile_regs_acquire();
            UNPACK((bh_rflow::row(cb_pkt, s_cur, 8u, 0u)));
            bh_replay_mm_math(0u, 4u, 4u);
            tile_regs_commit();
            tile_regs_wait();
            cb_reserve_back(cb_w, 4);
            for (uint32_t ri = 0u; ri < 4u; ++ri) {
                pack_tile(ri, cb_w);
            }
            cb_push_back(cb_w, 4);
            tile_regs_release();
            UNPACK((bh_rflow::reset()));

            cb_wait_front(cb_mat4, 4);
            sub_init(cb_pkt, cb_mat4);
            tile_regs_acquire();
            for (uint32_t d = 0u; d < 4u; ++d) {
                sub_tiles(cb_pkt, cb_mat4, 4u + d, d, d);
            }
            tile_regs_commit();
            tile_regs_wait();
            cb_pop_front(cb_mat4, 4);
            cb_reserve_back(cb_vnew, 4);
            for (uint32_t d = 0u; d < 4u; ++d) {
                pack_tile(d, cb_vnew);
            }
            cb_push_back(cb_vnew, 4);
            tile_regs_release();

            cb_wait_front(cb_vnew, 4);
            matmul_block_init(cb_pkt, cb_vnew, false, 4u, 1u, 1u);
            tile_regs_acquire();
            matmul_block(cb_pkt, cb_vnew, 12u, 0u, 0u, false, 4u, 1u, 1u);
            tile_regs_commit();
            tile_regs_wait();
            cb_reserve_back(cb_mat4, 4);
            for (uint32_t d = 0u; d < 4u; ++d) {
                pack_tile(d, cb_mat4);
            }
            cb_push_back(cb_mat4, 4);
            tile_regs_release();

            cb_wait_front(cb_w, 4);
            cb_wait_front(cb_mat4, 4);
            add_init(cb_w, cb_mat4);
            tile_regs_acquire();
            for (uint32_t d = 0u; d < 4u; ++d) {
                add_tiles(cb_w, cb_mat4, d, d, d);
            }
            tile_regs_commit();
            tile_regs_wait();
            cb_pop_front(cb_w, 4);
            cb_pop_front(cb_mat4, 4);
            cb_reserve_back(cb_y, 4);
            for (uint32_t d = 0u; d < 4u; ++d) {
                pack_tile(d, cb_y);
            }
            cb_push_back(cb_y, 4);
            tile_regs_release();

            for (uint32_t cj0 = 0u; cj0 < 4u; cj0 += 2u) {
                mul_init(s_cur, cb_pkt);
                tile_regs_acquire();
                for (uint32_t dc = 0u; dc < 2u; ++dc) {
                    uint32_t cj = cj0 + dc;
                    for (uint32_t ri = 0u; ri < 4u; ++ri) {
                        mul_tiles(s_cur, cb_pkt, cj * 4u + ri, 17u, dc * 4u + ri);
                    }
                }
                matmul_block_init(cb_pkt, cb_vnew, false, 4u, 2u, 1u);
                matmul_block(cb_pkt, cb_vnew, 13u + cj0, 0u, 0u, false, 4u, 2u, 1u);
                tile_regs_commit();
                tile_regs_wait();
                cb_reserve_back(s_next, 8);
                for (uint32_t k = 0u; k < 8u; ++k) {
                    pack_tile(k, s_next);
                }
                cb_push_back(s_next, 8);
                tile_regs_release();
            }
            cb_pop_front(cb_vnew, 4);
            cb_pop_front(cb_pkt, 18);
            cb_pop_front(s_cur, 16);

            cb_wait_front(cb_y, 4);
            mul_init(cb_y, cb_y);
            tile_regs_acquire();
            for (uint32_t d = 0u; d < 4u; ++d) {
                mul_tiles(cb_y, cb_y, d, d, d);
            }
            add_binary_tile_init();
            add_binary_tile(0u, 2u, 0u);
            add_binary_tile(1u, 3u, 1u);
            add_binary_tile(0u, 1u, 0u);
            tile_regs_commit();
            tile_regs_wait();
            cb_reserve_back(cb_t_tmp, 1);
            pack_tile(0, cb_t_tmp);
            cb_push_back(cb_t_tmp, 1);
            tile_regs_release();

            cb_wait_front(cb_t_tmp, 1);
            reduce_init<PoolType::SUM, ReduceDim::REDUCE_ROW>(cb_t_tmp, cb_inv_d, cb_t_upd);
            tile_regs_acquire();
            reduce_tile<PoolType::SUM, ReduceDim::REDUCE_ROW>(cb_t_tmp, cb_inv_d, 0, 0, 0);
            binop_with_scalar_tile_init();
            add_unary_tile(0, 0x358637BDu);
            rsqrt_tile_init();
            rsqrt_tile(0);
            tile_regs_commit();
            tile_regs_wait();
            cb_pop_front(cb_t_tmp, 1);
            cb_reserve_back(cb_t_upd, 1);
            pack_tile(0, cb_t_upd);
            cb_push_back(cb_t_upd, 1);
            tile_regs_release();
            reduce_uninit();

            cb_wait_front(cb_t_upd, 1);
            mul_bcast_cols_init(cb_y, cb_t_upd);
            tile_regs_acquire();
            for (uint32_t d = 0u; d < 4u; ++d) {
                mul_tiles_bcast_cols(cb_y, cb_t_upd, d, 0, d);
            }
            tile_regs_commit();
            tile_regs_wait();
            cb_pop_front(cb_t_upd, 1);
            cb_pop_front(cb_y, 4);
            cb_reserve_back(cb_mat4, 4);
            for (uint32_t d = 0u; d < 4u; ++d) {
                pack_tile(d, cb_mat4);
            }
            cb_push_back(cb_mat4, 4);
            tile_regs_release();

            cb_wait_front(cb_mat4, 4);
            mul_init(cb_mat4, cb_sn);
            tile_regs_acquire();
            for (uint32_t d = 0u; d < 4u; ++d) {
                mul_tiles(cb_mat4, cb_sn, d, d, d);
            }
            tile_regs_commit();
            tile_regs_wait();
            cb_pop_front(cb_mat4, 4);
            cb_reserve_back(cb_w, 4);
            for (uint32_t d = 0u; d < 4u; ++d) {
                pack_tile(d, cb_w);
            }
            cb_push_back(cb_w, 4);
            tile_regs_release();

            cb_wait_front(cb_z_raw, 4);
            reconfig_data_format<SrcOrder::Regular>(cb_z_raw, cb_z_raw);
            copy_init(cb_z_raw);
            tile_regs_acquire();
            for (uint32_t d = 0u; d < 4u; ++d) {
                copy_tile(cb_z_raw, d, d);
            }
            sigmoid_tile_init();
            for (uint32_t d = 0u; d < 4u; ++d) {
                sigmoid_tile(d);
            }
            tile_regs_commit();
            tile_regs_wait();
            cb_pop_front(cb_z_raw, 4);
            cb_reserve_back(cb_mat4, 4);
            for (uint32_t d = 0u; d < 4u; ++d) {
                pack_tile(d, cb_mat4);
            }
            cb_push_back(cb_mat4, 4);
            tile_regs_release();

            cb_wait_front(cb_w, 4);
            cb_wait_front(cb_mat4, 4);
            reconfig_data_format<SrcOrder::Regular>(cb_w, cb_mat4);
            mul_init(cb_w, cb_mat4);
            tile_regs_acquire();
            for (uint32_t d = 0u; d < 4u; ++d) {
                mul_tiles(cb_w, cb_mat4, d, d, d);
            }
            tile_regs_commit();
            tile_regs_wait();
            cb_pop_front(cb_w, 4);
            cb_pop_front(cb_mat4, 4);
            pack_reconfig_data_format(cb_out);
            cb_reserve_back(cb_out, 4);
            for (uint32_t d = 0u; d < 4u; ++d) {
                pack_tile(d, cb_out);
            }
            cb_push_back(cb_out, 4);
            pack_reconfig_data_format(cb_s_ping);
            tile_regs_release();
        }

        if (tm_cnt > 0u) {
            tt::CBIndex s_final = (tm_cnt & 1u) ? cb_s_pong : cb_s_ping;
            cb_wait_front(s_final, 16);
            transpose_init(s_final);
            for (uint32_t ri = 0u; ri < 4u; ++ri) {
                tile_regs_acquire();
                for (uint32_t cj = 0u; cj < 4u; ++cj) {
                    transpose_tile(s_final, cj * 4u + ri, cj);
                }
                tile_regs_commit();
                tile_regs_wait();
                cb_reserve_back(cb_s_wr, 4);
                for (uint32_t cj = 0u; cj < 4u; ++cj) {
                    pack_tile(cj, cb_s_wr);
                }
                cb_push_back(cb_s_wr, 4);
                tile_regs_release();
            }
            cb_pop_front(s_final, 16);
        }
        cb_pop_front(cb_inv_d, 1);
        cb_pop_front(cb_sn, 4);
    }
}

void kernel_main() {
    constexpr uint32_t stage = get_compile_time_arg_val(0);
    constexpr uint32_t tree_mode = opt_ct_arg<((stage == 0u || stage == 1u) ? 1u : 0u), 1u>();
    constexpr uint32_t pair_mode = opt_ct_arg<((stage == 1u && tree_mode == 4u) ? 1u : 0u), 2u>();
    run_gdn_compute<stage, tree_mode, pair_mode>();
}
