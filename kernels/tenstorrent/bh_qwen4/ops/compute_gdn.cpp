#include <cstdint>
#include "api/compute/compute_kernel_api.h"
#include "api/compute/tile_move_copy.h"
#include "api/compute/matmul.h"
#include "api/compute/transpose.h"
#include "api/compute/eltwise_binary.h"
#include "api/compute/eltwise_binary_sfpu.h"
#include "api/compute/bcast.h"
#include "api/compute/reduce.h"
#include "api/compute/eltwise_unary/sqrt.h"
#include "api/compute/eltwise_unary/recip.h"
#include "api/compute/eltwise_unary/exp.h"
#include "api/compute/eltwise_unary/softplus.h"
#include "api/compute/eltwise_unary/activations.h"
#include "api/compute/eltwise_unary/binop_with_scalar.h"
#include "api/compute/compute_kernel_hw_startup.h"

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
    reduce_init<PoolType::SUM, ReduceDim::REDUCE_ROW>(cb_tmp, cb_ones, cb_acc);
    tile_regs_acquire();
    reduce_tile<PoolType::SUM, ReduceDim::REDUCE_ROW>(cb_tmp, cb_ones, 0, 0, 0);
    binop_with_scalar_tile_init();
    add_unary_tile(0, 0x358637BDu);
    sqrt_tile_init();
    sqrt_tile(0);
    recip_tile_init();
    recip_tile(0);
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
    matmul_init(cb_anc, cb_t_upd, 0);
    tile_regs_acquire();
    matmul_tiles(cb_anc, cb_t_upd, 0, 0, 0);
    tile_regs_commit();
    tile_regs_wait();
    cb_pop_front(cb_t_upd, 1);
    cb_reserve_back(cb_t_tmp, 1);
    pack_tile(0, cb_t_tmp);
    cb_push_back(cb_t_tmp, 1);
    tile_regs_release();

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

    matmul_init(cb_t_tmp, cb_masks, 0);
    tile_regs_acquire();
    matmul_tiles(cb_t_tmp, cb_masks, 0, 9, 0);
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
    tile_regs_commit();
    tile_regs_wait();
    cb_pop_front(cb_t_upd, 1);
    cb_pop_front(cb_t_tmp, 1);
    cb_reserve_back(cb_m, 1);
    pack_tile(0, cb_m);
    cb_push_back(cb_m, 1);
    tile_regs_release();

    cb_wait_front(cb_m, 1);
    mul_init(cb_m, cb_anc);
    tile_regs_acquire();
    mul_tiles(cb_m, cb_anc, 0, 0, 0);
    exp_tile_init();
    exp_tile(0);
    tile_regs_commit();
    tile_regs_wait();
    cb_pop_front(cb_m, 1);
    cb_reserve_back(cb_t_tmp, 1);
    pack_tile(0, cb_t_tmp);
    cb_push_back(cb_t_tmp, 1);
    tile_regs_release();

    cb_wait_front(cb_t_tmp, 1);
    mul_init(cb_t_tmp, cb_anc);
    tile_regs_acquire();
    mul_tiles(cb_t_tmp, cb_anc, 0, 0, 0);
    mul_tiles(cb_t_tmp, cb_anc, 0, 1, 1);
    tile_regs_commit();
    tile_regs_wait();
    cb_pop_front(cb_t_tmp, 1);
    cb_pop_front(cb_anc, 2);
    cb_reserve_back(cb_gam_ready, 1);
    pack_tile(0, cb_gam_ready);
    cb_push_back(cb_gam_ready, 1);
    cb_reserve_back(cb_t_upd, 1);
    pack_tile(1, cb_t_upd);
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
    tt::CBIndex cb_t_upd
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

    for (uint32_t lvl = 0u; lvl < 4u; ++lvl) {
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
    for (uint32_t ri0 = 0u; ri0 < 4u; ri0 += 2u) {
        mul_init(s_cur, cb_scal);
        tile_regs_acquire();
        for (uint32_t dr = 0u; dr < 2u; ++dr) {
            uint32_t ri = ri0 + dr;
            for (uint32_t cj = 0u; cj < 4u; ++cj) {
                mul_tiles(s_cur, cb_scal, ri * 4u + cj, 4, dr * 4u + cj);
            }
        }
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

template <uint32_t STAGE, uint32_t TREE_MODE>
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
            compute_kernel_hw_startup<SrcOrder::Reverse>(cb_shift, cb_tap, cb_out);
            cb_wait_front(cb_shift, 7);
            for (uint32_t ti = 0; ti < num_td; ++ti) {
                cb_wait_front(cb_cw, 4);
                for (uint32_t tm = 0; tm < mt_rt; ++tm) {
                    tt::CBIndex p_cb = (tm == 0u) ? cb_prev : cb_acc;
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
                        cb_reserve_back(cb_acc, 1);
                        pack_tile(3u, cb_acc);
                        cb_push_back(cb_acc, 1);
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
                    cb_reserve_back(cb_out, 1);
                    pack_tile(0u, cb_out);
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
                cb_reserve_back(cb_out, 1);
                pack_tile(0u, cb_out);
                cb_push_back(cb_out, 1);
                tile_regs_release();
            }
            cb_pop_front(cb_cw, 4);
        }
    } else if constexpr (STAGE == 1u) {
        constexpr uint32_t tree_mode = TREE_MODE;
        uint32_t m_tokens_rt = get_arg_val<uint32_t>(0);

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

            compute_kernel_hw_startup<SrcOrder::Reverse>(cb_s_in, cb_k_n, cb_out);
            cb_wait_front(cb_ones, 1);
            cb_wait_front(cb_inv_d, 1);
            cb_wait_front(cb_sn, 4);
            cb_wait_front(cb_masks, 10);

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

            uint32_t tm_cnt = (m_tokens_rt + 31u) >> 5;
            for (uint32_t tm = 0u; tm < tm_cnt; ++tm) {
                tt::CBIndex s_cur = (tm & 1u) ? cb_s_pong : cb_s_ping;
                tt::CBIndex s_next = (tm & 1u) ? cb_s_ping : cb_s_pong;
                cb_wait_front(s_cur, 16);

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
                    wy_build_tree_scalars_and_gamma_sfpu(cb_ab_raw, cb_gam, cb_masks, cb_scal, cb_gam_ready, cb_t_tmp, cb_t_upd, cb_m);
                    l2_norm_4_row(cb_qk_raw, cb_ones, cb_t_tmp, cb_t_upd, cb_mat4, cb_k_n, cb_k_n, 0u, 0x3F800000u);
                    cb_wait_front(cb_q_n, 4);
                    cb_wait_front(cb_k_n, 4);
                    cb_wait_front(cb_scal, 3);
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

                wy_build_T_and_Vnew(
                    cb_k_n, cb_vz_raw, cb_scal, cb_masks, cb_gam_ready, s_cur,
                    cb_w, cb_vnew, cb_mat4, cb_m, cb_t_cur, cb_t_tmp, cb_t_upd);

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

                cb_wait_front(cb_m, 1);
                cb_wait_front(cb_vnew, 4);
                matmul_block_init(cb_m, cb_vnew, false, 4u, 1u, 1u);
                tile_regs_acquire();
                matmul_block(cb_m, cb_vnew, 0u, 0u, 0u, false, 4u, 1u, 1u);
                tile_regs_commit();
                tile_regs_wait();
                cb_pop_front(cb_m, 1);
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
                sqrt_tile_init();
                sqrt_tile(0);
                recip_tile_init();
                recip_tile(0);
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

                constexpr tt::CBIndex cb_z_src = (tree_mode == 3u) ? tt::CBIndex::c_23 : cb_vz_raw;
                cb_wait_front(cb_z_src, 4);
                copy_init(cb_z_src);
                tile_regs_acquire();
                for (uint32_t d = 0u; d < 4u; ++d) {
                    copy_tile(cb_z_src, d, d);
                }
                sigmoid_tile_init();
                for (uint32_t d = 0u; d < 4u; ++d) {
                    sigmoid_tile(d);
                }
                tile_regs_commit();
                tile_regs_wait();
                cb_pop_front(cb_z_src, 4);
                cb_reserve_back(cb_mat4, 4);
                for (uint32_t d = 0u; d < 4u; ++d) {
                    pack_tile(d, cb_mat4);
                }
                cb_push_back(cb_mat4, 4);
                tile_regs_release();

                cb_wait_front(cb_w, 4);
                cb_wait_front(cb_mat4, 4);
                mul_init(cb_w, cb_mat4);
                tile_regs_acquire();
                for (uint32_t d = 0u; d < 4u; ++d) {
                    mul_tiles(cb_w, cb_mat4, d, d, d);
                }
                tile_regs_commit();
                tile_regs_wait();
                cb_pop_front(cb_w, 4);
                cb_pop_front(cb_mat4, 4);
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
            cb_pop_front(cb_masks, 8);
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
            sqrt_tile_init();
            sqrt_tile(0);
            recip_tile_init();
            recip_tile(0);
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

            for (uint32_t lvl = 0u; lvl < 4u; ++lvl) {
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

        compute_kernel_hw_startup<SrcOrder::Reverse>(cb_s_in, cb_pkt_0, cb_out);
        cb_wait_front(cb_inv_d, 1);
        cb_wait_front(cb_sn, 4);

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

        uint32_t tm_cnt = (m_tokens_rt + 31u) >> 5;
        for (uint32_t tm = 0u; tm < tm_cnt; ++tm) {
            tt::CBIndex s_cur = (tm & 1u) ? cb_s_pong : cb_s_ping;
            tt::CBIndex s_next = (tm & 1u) ? cb_s_ping : cb_s_pong;
            tt::CBIndex cb_pkt = (tm & 1u) ? cb_pkt_1 : cb_pkt_0;
            cb_wait_front(s_cur, 16);
            cb_wait_front(cb_pkt, 18);

            matmul_init(cb_pkt, s_cur, 1);
            tile_regs_acquire();
            for (uint32_t ri = 0u; ri < 4u; ++ri) {
                for (uint32_t cj = 0u; cj < 4u; ++cj) {
                    matmul_tiles(cb_pkt, s_cur, cj, ri * 4u + cj, ri);
                }
            }
            tile_regs_commit();
            tile_regs_wait();
            cb_reserve_back(cb_mat4, 4);
            for (uint32_t ri = 0u; ri < 4u; ++ri) {
                pack_tile(ri, cb_mat4);
            }
            cb_push_back(cb_mat4, 4);
            tile_regs_release();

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

            matmul_init(cb_pkt, s_cur, 1);
            tile_regs_acquire();
            for (uint32_t ri = 0u; ri < 4u; ++ri) {
                for (uint32_t cj = 0u; cj < 4u; ++cj) {
                    matmul_tiles(cb_pkt, s_cur, 8u + cj, ri * 4u + cj, ri);
                }
            }
            tile_regs_commit();
            tile_regs_wait();
            cb_reserve_back(cb_w, 4);
            for (uint32_t ri = 0u; ri < 4u; ++ri) {
                pack_tile(ri, cb_w);
            }
            cb_push_back(cb_w, 4);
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
            for (uint32_t ri0 = 0u; ri0 < 4u; ri0 += 2u) {
                mul_init(s_cur, cb_pkt);
                tile_regs_acquire();
                for (uint32_t dr = 0u; dr < 2u; ++dr) {
                    uint32_t ri = ri0 + dr;
                    for (uint32_t cj = 0u; cj < 4u; ++cj) {
                        mul_tiles(s_cur, cb_pkt, ri * 4u + cj, 17u, dr * 4u + cj);
                    }
                }
                matmul_block_init(cb_w, cb_pkt, false, 4u, 2u, 1u);
                matmul_block(cb_w, cb_pkt, ri0, 13u, 0u, false, 4u, 2u, 1u);
                tile_regs_commit();
                tile_regs_wait();
                cb_reserve_back(s_next, 8);
                for (uint32_t k = 0u; k < 8u; ++k) {
                    pack_tile(k, s_next);
                }
                cb_push_back(s_next, 8);
                tile_regs_release();
            }
            cb_pop_front(cb_w, 4);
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
            sqrt_tile_init();
            sqrt_tile(0);
            recip_tile_init();
            recip_tile(0);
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
            mul_init(cb_w, cb_mat4);
            tile_regs_acquire();
            for (uint32_t d = 0u; d < 4u; ++d) {
                mul_tiles(cb_w, cb_mat4, d, d, d);
            }
            tile_regs_commit();
            tile_regs_wait();
            cb_pop_front(cb_w, 4);
            cb_pop_front(cb_mat4, 4);
            cb_reserve_back(cb_out, 4);
            for (uint32_t d = 0u; d < 4u; ++d) {
                pack_tile(d, cb_out);
            }
            cb_push_back(cb_out, 4);
            tile_regs_release();
        }

        if (tm_cnt > 0u) {
            tt::CBIndex s_final = (tm_cnt & 1u) ? cb_s_pong : cb_s_ping;
            cb_wait_front(s_final, 16);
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
        cb_pop_front(cb_inv_d, 1);
        cb_pop_front(cb_sn, 4);
    }
}

void kernel_main() {
    constexpr uint32_t stage = get_compile_time_arg_val(0);
    constexpr uint32_t tree_mode = opt_ct_arg<((stage == 0u || stage == 1u) ? 1u : 0u), 1u>();
    run_gdn_compute<stage, tree_mode>();
}
