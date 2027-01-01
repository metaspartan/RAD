#include <cstdint>
#include "api/compute/compute_kernel_api.h"
#include "api/compute/tile_move_copy.h"
#include "api/compute/matmul.h"
#include "api/compute/eltwise_binary.h"
#include "api/compute/eltwise_binary_sfpu.h"
#include "api/compute/bcast.h"
#include "api/compute/reduce.h"
#include "api/compute/eltwise_unary/sqrt.h"
#include "api/compute/eltwise_unary/recip.h"
#include "api/compute/eltwise_unary/activations.h"
#include "api/compute/eltwise_unary/binop_with_scalar.h"
#include "api/compute/pack.h"
#include "api/compute/reconfig_data_format.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "../bh_replay_mm.hpp"

#ifdef TRISC_MATH
sfpi_inline sfpi::vFloat bh_v_max(sfpi::vFloat a, sfpi::vFloat b) {
    v_if (b > a) {
        a = b;
    }
    v_endif;
    return a;
}

sfpi_inline sfpi::vFloat bh_sum_across8(sfpi::vFloat x) {
    sfpi::vFloat y = x;
#pragma GCC unroll 4
    for (uint32_t i = 0u; i < 4u; ++i) {
        y = sfpi::subvec_shflror1(y);
    }
    x += y;
    y = sfpi::subvec_shflror1(x);
    y = sfpi::subvec_shflror1(y);
    x += y;
    return x + sfpi::subvec_shflror1(x);
}

sfpi_inline sfpi::vFloat bh_max_across8(sfpi::vFloat x) {
    sfpi::vFloat y = x;
#pragma GCC unroll 4
    for (uint32_t i = 0u; i < 4u; ++i) {
        y = sfpi::subvec_shflror1(y);
    }
    x = bh_v_max(x, y);
    y = sfpi::subvec_shflror1(x);
    y = sfpi::subvec_shflror1(y);
    x = bh_v_max(x, y);
    return bh_v_max(x, sfpi::subvec_shflror1(x));
}

sfpi_inline sfpi::vFloat bh_fast_exp_neg(sfpi::vFloat x) {
    sfpi::vFloat z = x * 1.442695041f;
    v_if (z < -125.0f) {
        z = -125.0f;
    }
    v_endif;
    v_if (z > 0.0f) {
        z = 0.0f;
    }
    v_endif;
    const sfpi::vFloat z_shift = z + 127.0f;
    const sfpi::vFloat zp = z_shift + 12582912.0f;
    const sfpi::vFloat e_round = zp - 12582912.0f;
    sfpi::vInt e_int = sfpi::as<sfpi::vInt>(zp) - sfpi::vInt(0x4B400000);
    const sfpi::vFloat f = z_shift - e_round;
    sfpi::vFloat p = ((f * 0.055023193359375f + 0.2421875f) * f + 0.693359375f) * f + 1.0f;
    v_if (p < 1.0f) {
        p = p + p;
        e_int = e_int - 1;
    }
    v_endif;
    sfpi::vFloat res = sfpi::setexp(p, e_int);
    v_if (x < -86.0f) {
        res = 0.0f;
    }
    v_endif;
    return res;
}

static inline void bh_sfpu_prep() {
    ckernel::addr_mod_t{.srca = {.incr = 0}, .srcb = {.incr = 0}, .dest = {.incr = 0}}.set(ckernel::ADDR_MOD_3);
    ckernel::addr_mod_t{.srca = {.incr = 0}, .srcb = {.incr = 0}, .dest = {.incr = 0}}.set(ckernel::ADDR_MOD_7);
}

static inline void bh_scale_tiles_bf16(uint32_t tile0, uint32_t n_tiles, float scale) {
    bh_sfpu_prep();
    for (uint32_t t = 0u; t < n_tiles; ++t) {
        _llk_math_eltwise_sfpu_start_(tile0 + t);
        const sfpi::vFloat sc = scale;
        for (uint32_t i = 0u; i < 16u; ++i) {
            sfpi::dst_reg[0u] = sfpi::dst_reg[0u] * sc;
            sfpi::dst_reg[1u] = sfpi::dst_reg[1u] * sc;
            sfpi::dst_reg += 2;
        }
        TTI_STALLWAIT(p_stall::STALL_MATH, p_stall::WAIT_SFPU);
        _llk_math_eltwise_sfpu_done_();
    }
}

static inline void bh_flash_softmax_x4_bf16(uint32_t first_blk) {
    bh_sfpu_prep();
    _llk_math_eltwise_sfpu_start_(0);
    TTI_SFPLOADI(0, sfpi::SFPLOADI_MOD0_FLOATB, 0xbf80);
    TTI_SFPCONFIG(0, 11, 0);
    for (uint32_t g = 0u; g < 8u; ++g) {
        sfpi::vFloat rmax = sfpi::dst_reg[0u];
        rmax = bh_v_max(rmax, sfpi::dst_reg[1u]);
        rmax = bh_v_max(rmax, sfpi::dst_reg[8u]);
        rmax = bh_v_max(rmax, sfpi::dst_reg[9u]);
#pragma GCC unroll 3
        for (uint32_t t = 1u; t < 4u; ++t) {
            const uint32_t tb = t << 5;
            rmax = bh_v_max(rmax, sfpi::dst_reg[tb + 0u]);
            rmax = bh_v_max(rmax, sfpi::dst_reg[tb + 1u]);
            rmax = bh_v_max(rmax, sfpi::dst_reg[tb + 8u]);
            rmax = bh_v_max(rmax, sfpi::dst_reg[tb + 9u]);
        }
        rmax = bh_max_across8(rmax);

        sfpi::vFloat m_new = rmax;
        if (!first_blk) {
            sfpi::vFloat m_prev = sfpi::dst_reg[128u];
            m_new = bh_v_max(m_prev, rmax);
            sfpi::vFloat alpha = bh_fast_exp_neg(m_prev - m_new);
            sfpi::dst_reg[192u] = alpha;
        }
        sfpi::dst_reg[128u] = m_new;

        sfpi::vFloat rsum = 0.0f;
#pragma GCC unroll 4
        for (uint32_t t = 0u; t < 4u; ++t) {
            const uint32_t tb = t << 5;
            sfpi::vFloat p0 = bh_fast_exp_neg(sfpi::dst_reg[tb + 0u] - m_new);
            sfpi::dst_reg[tb + 0u] = p0;
            rsum += p0;
            sfpi::vFloat p1 = bh_fast_exp_neg(sfpi::dst_reg[tb + 1u] - m_new);
            sfpi::dst_reg[tb + 1u] = p1;
            rsum += p1;
            sfpi::vFloat p2 = bh_fast_exp_neg(sfpi::dst_reg[tb + 8u] - m_new);
            sfpi::dst_reg[tb + 8u] = p2;
            rsum += p2;
            sfpi::vFloat p3 = bh_fast_exp_neg(sfpi::dst_reg[tb + 9u] - m_new);
            sfpi::dst_reg[tb + 9u] = p3;
            rsum += p3;
        }
        rsum = bh_sum_across8(rsum);

        if (first_blk) {
            sfpi::dst_reg[160u] = rsum;
        } else {
            sfpi::vFloat l_prev = sfpi::dst_reg[160u];
            sfpi::vFloat alpha = sfpi::dst_reg[192u];
            sfpi::dst_reg[160u] = l_prev * alpha + rsum;
        }

        sfpi::dst_reg += 2;
        if (g == 3u) {
#pragma GCC unroll 4
            for (uint32_t i = 0u; i < 4u; ++i) {
                sfpi::dst_reg += 2;
            }
        }
    }
    TTI_STALLWAIT(p_stall::STALL_MATH, p_stall::WAIT_SFPU);
    _llk_math_eltwise_sfpu_done_();
}

static inline void bh_flash_softmax_x1_bf16(uint32_t first_blk) {
    bh_sfpu_prep();
    _llk_math_eltwise_sfpu_start_(0);
    TTI_SFPLOADI(0, sfpi::SFPLOADI_MOD0_FLOATB, 0xbf80);
    TTI_SFPCONFIG(0, 11, 0);
    for (uint32_t g = 0u; g < 8u; ++g) {
        sfpi::vFloat rmax = sfpi::dst_reg[0u];
        rmax = bh_v_max(rmax, sfpi::dst_reg[1u]);
        rmax = bh_v_max(rmax, sfpi::dst_reg[8u]);
        rmax = bh_v_max(rmax, sfpi::dst_reg[9u]);
        rmax = bh_max_across8(rmax);

        sfpi::vFloat m_new = rmax;
        if (!first_blk) {
            sfpi::vFloat m_prev = sfpi::dst_reg[32u];
            m_new = bh_v_max(m_prev, rmax);
            sfpi::vFloat alpha = bh_fast_exp_neg(m_prev - m_new);
            sfpi::dst_reg[96u] = alpha;
        }
        sfpi::dst_reg[32u] = m_new;

        sfpi::vFloat p0 = bh_fast_exp_neg(sfpi::dst_reg[0u] - m_new);
        sfpi::dst_reg[0u] = p0;
        sfpi::vFloat rsum = p0;
        sfpi::vFloat p1 = bh_fast_exp_neg(sfpi::dst_reg[1u] - m_new);
        sfpi::dst_reg[1u] = p1;
        rsum += p1;
        sfpi::vFloat p2 = bh_fast_exp_neg(sfpi::dst_reg[8u] - m_new);
        sfpi::dst_reg[8u] = p2;
        rsum += p2;
        sfpi::vFloat p3 = bh_fast_exp_neg(sfpi::dst_reg[9u] - m_new);
        sfpi::dst_reg[9u] = p3;
        rsum += p3;
        rsum = bh_sum_across8(rsum);

        if (first_blk) {
            sfpi::dst_reg[64u] = rsum;
        } else {
            sfpi::vFloat l_prev = sfpi::dst_reg[64u];
            sfpi::vFloat alpha = sfpi::dst_reg[96u];
            sfpi::dst_reg[64u] = l_prev * alpha + rsum;
        }

        sfpi::dst_reg += 2;
        if (g == 3u) {
#pragma GCC unroll 4
            for (uint32_t i = 0u; i < 4u; ++i) {
                sfpi::dst_reg += 2;
            }
        }
    }
    TTI_STALLWAIT(p_stall::STALL_MATH, p_stall::WAIT_SFPU);
    _llk_math_eltwise_sfpu_done_();
}
#endif

static __attribute__((noinline)) void reconfig_rev(tt::CBIndex cb0, tt::CBIndex cb1) {
    reconfig_data_format<SrcOrder::Reverse>(cb0, cb1);
}

static __attribute__((noinline)) void reconfig_reg(tt::CBIndex cb0, tt::CBIndex cb1) {
    reconfig_data_format<SrcOrder::Regular>(cb0, cb1);
}

static __attribute__((noinline)) void mul_bcast_rows_batch(tt::CBIndex cb_a, tt::CBIndex cb_b, uint32_t n) {
    cb_wait_front(cb_a, n);
    cb_wait_front(cb_b, n);
    mul_bcast_rows_init(cb_a, cb_b);
    tile_regs_acquire();
    for (uint32_t j = 0u; j < n; ++j) {
        mul_tiles_bcast_rows(cb_a, cb_b, j, j, j);
    }
    tile_regs_commit();
    tile_regs_wait();
    cb_pop_front(cb_a, n);
    cb_pop_front(cb_b, n);
    cb_reserve_back(cb_a, n);
    for (uint32_t j = 0u; j < n; ++j) {
        pack_tile(j, cb_a);
    }
    cb_push_back(cb_a, n);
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
    cb_reserve_back(cb_norm, 8);
    for (uint32_t d = 0u; d < 8u; ++d) {
        pack_tile(d, cb_norm);
    }
    cb_push_back(cb_norm, 8);
    tile_regs_release();

    cb_wait_front(cb_norm, 8);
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
    cb_reserve_back(cb_dst, 8);
    pack_tile(0, cb_dst);
    pack_tile(2, cb_dst);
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
    cb_pop_front(cb_cs_comb, 2);
}

static __attribute__((noinline)) void fwht_rotate_8(
    tt::CBIndex cb_in,
    tt::CBIndex cb_fwht,
    uint32_t h_tile_idx,
    tt::CBIndex cb_dst
) {
    cb_wait_front(cb_in, 8);
    matmul_init(cb_in, cb_fwht, 0);
    tile_regs_acquire();
    for (uint32_t d = 0u; d < 8u; ++d) {
        matmul_tiles(cb_in, cb_fwht, d, h_tile_idx, d);
    }
    tile_regs_commit();
    tile_regs_wait();
    cb_reserve_back(cb_dst, 8);
    for (uint32_t d = 0u; d < 8u; ++d) {
        pack_tile(d, cb_dst);
    }
    cb_push_back(cb_dst, 8);
    tile_regs_release();
    cb_pop_front(cb_in, 8);
}

template <uint32_t KV_MODE>
static __attribute__((noinline)) void flash_step_8(
    tt::CBIndex cb_q,
    tt::CBIndex cb_k,
    tt::CBIndex cb_v,
    tt::CBIndex cb_k_sc,
    tt::CBIndex cb_v_sc,
    tt::CBIndex cb_mask,
    tt::CBIndex cb_sc,
    tt::CBIndex cb_mp,
    tt::CBIndex cb_o,
    tt::CBIndex cb_l,
    tt::CBIndex cb_alpha,
    tt::CBIndex cb_p,
    tt::CBIndex cb_tmp8,
    uint32_t has_mask,
    uint32_t& first_blk
) {
    cb_wait_front(cb_k, 8);
    if constexpr (KV_MODE == 4u) {
        reconfig_rev(cb_q, cb_k);
    }
    UNPACK((llk_unpack_AB_matmul_init(cb_q, cb_k, 1u, 1u)));
    MATH((llk_math_matmul_init<MATH_FIDELITY, 0>(cb_q, cb_k, 1u, 1u)));
    tile_regs_acquire();
    UNPACK(({
        for (uint32_t d = 0u; d < 8u; ++d) {
            llk_unpack_AB_matmul(cb_q, cb_k, d, d, 1u, 1u, 1u);
        }
    }));
    MATH((llk_math_matmul<MATH_FIDELITY, 0>(0u, 1u, 1u, 8u)));
    MATH((bh_scale_tiles_bf16(0u, 1u, 0.0625f)));
    tile_regs_commit();
    tile_regs_wait();
    UNPACK((ckernel::unpacker::wait_for_idle()));
    cb_pop_front(cb_k, 8);
    cb_reserve_back(cb_sc, 1);
    pack_tile(0, cb_sc);
    cb_push_back(cb_sc, 1);
    tile_regs_release();
    if constexpr (KV_MODE == 4u) {
        reconfig_reg(cb_sc, cb_sc);
    }

    if constexpr (KV_MODE == 3u) {
        mul_bcast_rows_batch(cb_sc, cb_k_sc, 1u);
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
    if (!first_blk) {
        cb_wait_front(cb_mp, 1);
        cb_wait_front(cb_l, 1);
    }
    copy_init(cb_sc);
    tile_regs_acquire();
    copy_tile(cb_sc, 0, 0);
    if (!first_blk) {
        copy_tile(cb_mp, 0, 1);
        copy_tile(cb_l, 0, 2);
    }
    MATH((bh_flash_softmax_x1_bf16(first_blk)));
    tile_regs_commit();
    tile_regs_wait();
    cb_pop_front(cb_sc, 1);
    if (!first_blk) {
        cb_pop_front(cb_mp, 1);
        cb_pop_front(cb_l, 1);
    }
    cb_reserve_back(cb_p, 1);
    pack_tile(0, cb_p);
    cb_push_back(cb_p, 1);
    cb_reserve_back(cb_mp, 1);
    pack_tile(1, cb_mp);
    cb_push_back(cb_mp, 1);
    cb_reserve_back(cb_l, 1);
    pack_tile(2, cb_l);
    cb_push_back(cb_l, 1);
    if (!first_blk) {
        cb_reserve_back(cb_alpha, 1);
        pack_tile(3, cb_alpha);
        cb_push_back(cb_alpha, 1);
    }
    tile_regs_release();

    if constexpr (KV_MODE == 3u) {
        mul_bcast_rows_batch(cb_p, cb_v_sc, 1u);
    }

    cb_wait_front(cb_p, 1);
    cb_wait_front(cb_v, 8);
    if constexpr (KV_MODE == 4u) {
        if (!first_blk) {
            cb_wait_front(cb_alpha, 1);
            rescale_o_8(cb_o, cb_alpha, cb_tmp8);
        }
        reconfig_rev(cb_p, cb_v);
        bh_replay_mm_init<false>(cb_p, cb_v, 8u, 1u);
        UNPACK((bh_rflow::init(cb_p, cb_v, 8u, 1u)));
        tile_regs_acquire();
        UNPACK((bh_rflow::row(cb_p, cb_v, 0u, 0u)));
        bh_replay_mm_math(0u, 8u, 1u);
        tile_regs_commit();
        tile_regs_wait();
        UNPACK((bh_rflow::reset()));
        cb_pop_front(cb_p, 1);
        cb_pop_front(cb_v, 8);
        cb_reserve_back(cb_o, 8);
        for (uint32_t d = 0u; d < 8u; ++d) {
            pack_tile(d, cb_o);
        }
        cb_push_back(cb_o, 8);
        tile_regs_release();
        reconfig_reg(cb_o, cb_o);
        if (!first_blk) {
            add_o_8(cb_tmp8, cb_o);
        }
    } else {
        (void)cb_tmp8;
        if (!first_blk) {
            cb_wait_front(cb_o, 8);
            cb_wait_front(cb_alpha, 1);
            mul_bcast_cols_init(cb_o, cb_alpha);
            tile_regs_acquire();
            for (uint32_t d = 0u; d < 8u; ++d) {
                mul_tiles_bcast_cols(cb_o, cb_alpha, d, 0, d);
            }
            UNPACK((ckernel::unpacker::wait_for_idle()));
            cb_pop_front(cb_o, 8);
            cb_pop_front(cb_alpha, 1);
        } else {
            tile_regs_acquire();
        }
        bh_replay_mm_init<false>(cb_p, cb_v, 8u, 1u);
        UNPACK((bh_rflow::init(cb_p, cb_v, 8u, 1u)));
        UNPACK((bh_rflow::row(cb_p, cb_v, 0u, 0u)));
        bh_replay_mm_math(0u, 8u, 1u);
        tile_regs_commit();
        tile_regs_wait();
        UNPACK((bh_rflow::reset()));
        cb_pop_front(cb_p, 1);
        cb_pop_front(cb_v, 8);
        cb_reserve_back(cb_o, 8);
        for (uint32_t d = 0u; d < 8u; ++d) {
            pack_tile(d, cb_o);
        }
        cb_push_back(cb_o, 8);
        tile_regs_release();
    }

    first_blk = 0u;
}

template <uint32_t KV_MODE>
static __attribute__((noinline)) void flash_step_8_x4(
    tt::CBIndex cb_q,
    tt::CBIndex cb_k,
    tt::CBIndex cb_v,
    tt::CBIndex cb_k_sc,
    tt::CBIndex cb_v_sc,
    tt::CBIndex cb_sc,
    tt::CBIndex cb_mp,
    tt::CBIndex cb_o,
    tt::CBIndex cb_l,
    tt::CBIndex cb_alpha,
    tt::CBIndex cb_p,
    tt::CBIndex cb_tmp8,
    uint32_t& first_blk
) {
    cb_wait_front(cb_k, 32);
    if constexpr (KV_MODE == 4u) {
        reconfig_rev(cb_q, cb_k);
    }
    UNPACK((llk_unpack_AB_matmul_init(cb_q, cb_k, 1u, 1u)));
    MATH((llk_math_matmul_init<MATH_FIDELITY, 0>(cb_q, cb_k, 1u, 1u)));
    tile_regs_acquire();
    UNPACK(({
        for (uint32_t j = 0u; j < 4u; ++j) {
            const uint32_t kb = j << 3;
            for (uint32_t d = 0u; d < 8u; ++d) {
                llk_unpack_AB_matmul(cb_q, cb_k, d, kb + d, 1u, 1u, 1u);
            }
        }
    }));
    MATH(({
        for (uint32_t j = 0u; j < 4u; ++j) {
            llk_math_matmul<MATH_FIDELITY, 0>(j, 1u, 1u, 8u);
        }
    }));
    MATH((bh_scale_tiles_bf16(0u, 4u, 0.0625f)));
    tile_regs_commit();
    tile_regs_wait();
    UNPACK((ckernel::unpacker::wait_for_idle()));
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
        mul_bcast_rows_batch(cb_sc, cb_k_sc, 4u);
    }
    cb_wait_front(cb_sc, 4);
    if (!first_blk) {
        cb_wait_front(cb_mp, 1);
        cb_wait_front(cb_l, 1);
    }
    copy_init(cb_sc);
    tile_regs_acquire();
    for (uint32_t j = 0u; j < 4u; ++j) {
        copy_tile(cb_sc, j, j);
    }
    if (!first_blk) {
        copy_tile(cb_mp, 0, 4);
        copy_tile(cb_l, 0, 5);
    }
    MATH((bh_flash_softmax_x4_bf16(first_blk)));
    tile_regs_commit();
    tile_regs_wait();
    cb_pop_front(cb_sc, 4);
    if (!first_blk) {
        cb_pop_front(cb_mp, 1);
        cb_pop_front(cb_l, 1);
    }
    cb_reserve_back(cb_p, 4);
    for (uint32_t j = 0u; j < 4u; ++j) {
        pack_tile(j, cb_p);
    }
    cb_push_back(cb_p, 4);
    cb_reserve_back(cb_mp, 1);
    pack_tile(4, cb_mp);
    cb_push_back(cb_mp, 1);
    cb_reserve_back(cb_l, 1);
    pack_tile(5, cb_l);
    cb_push_back(cb_l, 1);
    if (!first_blk) {
        cb_reserve_back(cb_alpha, 1);
        pack_tile(6, cb_alpha);
        cb_push_back(cb_alpha, 1);
    }
    tile_regs_release();

    if constexpr (KV_MODE == 3u) {
        mul_bcast_rows_batch(cb_p, cb_v_sc, 4u);
    }

    cb_wait_front(cb_p, 4);
    cb_wait_front(cb_v, 32);
    if constexpr (KV_MODE == 4u) {
        if (!first_blk) {
            cb_wait_front(cb_alpha, 1);
            rescale_o_8(cb_o, cb_alpha, cb_tmp8);
        }
        reconfig_rev(cb_p, cb_v);
        bh_replay_mm_init<false>(cb_p, cb_v, 8u, 4u);
        UNPACK((bh_rflow::init(cb_p, cb_v, 8u, 4u)));
        tile_regs_acquire();
        UNPACK((bh_rflow::row(cb_p, cb_v, 0u, 0u)));
        bh_replay_mm_math(0u, 8u, 4u);
        tile_regs_commit();
        tile_regs_wait();
        UNPACK((bh_rflow::reset()));
        cb_pop_front(cb_v, 32);
        cb_pop_front(cb_p, 4);
        cb_reserve_back(cb_o, 8);
        for (uint32_t d = 0u; d < 8u; ++d) {
            pack_tile(d, cb_o);
        }
        cb_push_back(cb_o, 8);
        tile_regs_release();
        reconfig_reg(cb_o, cb_o);
        if (!first_blk) {
            add_o_8(cb_tmp8, cb_o);
        }
    } else {
        (void)cb_tmp8;
        if (!first_blk) {
            cb_wait_front(cb_o, 8);
            cb_wait_front(cb_alpha, 1);
            mul_bcast_cols_init(cb_o, cb_alpha);
            tile_regs_acquire();
            for (uint32_t d = 0u; d < 8u; ++d) {
                mul_tiles_bcast_cols(cb_o, cb_alpha, d, 0, d);
            }
            UNPACK((ckernel::unpacker::wait_for_idle()));
            cb_pop_front(cb_o, 8);
            cb_pop_front(cb_alpha, 1);
        } else {
            tile_regs_acquire();
        }
        bh_replay_mm_init<false>(cb_p, cb_v, 8u, 4u);
        UNPACK((bh_rflow::init(cb_p, cb_v, 8u, 4u)));
        UNPACK((bh_rflow::row(cb_p, cb_v, 0u, 0u)));
        bh_replay_mm_math(0u, 8u, 4u);
        tile_regs_commit();
        tile_regs_wait();
        UNPACK((bh_rflow::reset()));
        cb_pop_front(cb_v, 32);
        cb_pop_front(cb_p, 4);
        cb_reserve_back(cb_o, 8);
        for (uint32_t d = 0u; d < 8u; ++d) {
            pack_tile(d, cb_o);
        }
        cb_push_back(cb_o, 8);
        tile_regs_release();
    }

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

    if constexpr (KV_MODE != 0u) {
        fwht_rotate_8(cb_tmp8, cb_fwht, 1u, cb_o);
        cb_wait_front(cb_o, 8);
        copy_init(cb_o);
        tile_regs_acquire();
        for (uint32_t d = 0u; d < 8u; ++d) {
            copy_tile(cb_o, d, d);
        }
        tile_regs_commit();
        tile_regs_wait();
        cb_pop_front(cb_o, 8);
        cb_reserve_back(cb_tmp8, 8);
        for (uint32_t d = 0u; d < 8u; ++d) {
            pack_tile(d, cb_tmp8);
        }
        cb_push_back(cb_tmp8, 8);
        tile_regs_release();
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
    pack_reconfig_data_format(cb_out);
    cb_reserve_back(cb_out, 8);
    for (uint32_t d = 0u; d < 8u; ++d) {
        pack_tile(d, cb_out);
    }
    cb_push_back(cb_out, 8);
    pack_reconfig_data_format(cb_o);
    tile_regs_release();
}

void kernel_main() {
    constexpr uint32_t kv_raw = get_compile_time_arg_val(1);
    constexpr uint32_t kv_mode = kv_raw & 15u;
    constexpr uint32_t use_qsa = (kv_raw >> 4) & 1u;

    uint32_t grp_id = get_arg_val<uint32_t>(0);
    uint32_t n_grp = get_arg_val<uint32_t>(1);
    uint32_t mt_rt_arg = get_arg_val<uint32_t>(2);
    uint32_t sync_l1_addr = get_arg_val<uint32_t>(3);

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
    constexpr tt::CBIndex cb_cs_comb = tt::CBIndex::c_14;
    constexpr tt::CBIndex cb_fwht = tt::CBIndex::c_15;
    constexpr tt::CBIndex cb_out = tt::CBIndex::c_16;
    constexpr tt::CBIndex cb_sc = tt::CBIndex::c_17;
    constexpr tt::CBIndex cb_sc4 = tt::CBIndex::c_18;
    constexpr tt::CBIndex cb_p4 = tt::CBIndex::c_19;
    constexpr tt::CBIndex cb_k_1 = tt::CBIndex::c_20;
    constexpr tt::CBIndex cb_v_1 = tt::CBIndex::c_21;
    constexpr tt::CBIndex cb_k_sc = tt::CBIndex::c_22;
    constexpr tt::CBIndex cb_v_sc = tt::CBIndex::c_23;
    constexpr tt::CBIndex cb_q = tt::CBIndex::c_24;
    constexpr tt::CBIndex cb_o = tt::CBIndex::c_25;
    constexpr tt::CBIndex cb_l = tt::CBIndex::c_26;
    constexpr tt::CBIndex cb_alpha = tt::CBIndex::c_27;
    constexpr tt::CBIndex cb_p = tt::CBIndex::c_28;
    constexpr tt::CBIndex cb_tmp = tt::CBIndex::c_29;
    constexpr tt::CBIndex cb_acc = tt::CBIndex::c_30;
    constexpr tt::CBIndex cb_tmp8 = tt::CBIndex::c_31;

    compute_kernel_hw_startup<SrcOrder::Reverse>(cb_q, cb_q, cb_o);
    binop_with_scalar_tile_init();
    MATH((TTI_SFPCONFIG(0, 0xf, 1)));
    MATH((ckernel::addr_mod_t{.srca = {.incr = 0}, .srcb = {.incr = 0}, .dest = {.incr = 0}}.set(ckernel::ADDR_MOD_7)));
    cb_wait_front(cb_inv, 1);
    cb_wait_front(cb_ones, 1);
    if constexpr (kv_mode != 0u) {
        cb_wait_front(cb_fwht, 2);
    }

    uint32_t past_b4 = n_full_past & ~3u;
    for (uint32_t row = 0u; row * n_grp < mt_rt_arg; ++row) {
        uint32_t tm = ((row & 1u) == 0u) ? (row * n_grp + grp_id) : (row * n_grp + (n_grp - 1u - grp_id));
        if (tm >= mt_rt_arg) {
            continue;
        }
        rmsnorm_rope_8(cb_x, cb_w, cb_cs, cb_cs_comb, cb_inv, cb_tmp, cb_acc, cb_tmp8, cb_q);
        if constexpr (kv_mode != 0u) {
            fwht_rotate_8(cb_q, cb_fwht, 0u, cb_q);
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
                flash_step_8_x4<kv_mode>(cb_q, cb_k_blk, cb_v_blk, cb_k_sc, cb_v_sc, cb_sc4, cb_mp, cb_o, cb_l, cb_alpha, cb_p4, cb_tmp8, first_blk);
            }
            if (has_part_past != 0u) {
                flash_step_8<kv_mode>(cb_q, cb_k_1, cb_v_1, cb_k_sc, cb_v_sc, cb_mask, cb_sc, cb_mp, cb_o, cb_l, cb_alpha, cb_p, cb_tmp8, 1u, first_blk);
            }
            flash_step_8<kv_mode>(cb_q, cb_k_1, cb_v_1, cb_k_sc, cb_v_sc, cb_mask, cb_sc, cb_mp, cb_o, cb_l, cb_alpha, cb_p, cb_tmp8, 1u, first_blk);
        } else {
            for (uint32_t blk = 0u; blk < past_b4; blk += 4u) {
                flash_step_8_x4<kv_mode>(cb_q, cb_k_blk, cb_v_blk, cb_k_sc, cb_v_sc, cb_sc4, cb_mp, cb_o, cb_l, cb_alpha, cb_p4, cb_tmp8, first_blk);
            }
            for (uint32_t blk = past_b4; blk < n_past_blks; ++blk) {
                uint32_t hm = (has_part_past != 0u && blk == n_full_past) ? 1u : 0u;
                flash_step_8<kv_mode>(cb_q, cb_k_1, cb_v_1, cb_k_sc, cb_v_sc, cb_mask, cb_sc, cb_mp, cb_o, cb_l, cb_alpha, cb_p, cb_tmp8, hm, first_blk);
            }
            uint32_t cur_b4 = tm & ~3u;
            for (uint32_t tm_k = 0u; tm_k < cur_b4; tm_k += 4u) {
                flash_step_8_x4<kv_mode>(cb_q, cb_k_blk, cb_v_blk, cb_k_sc, cb_v_sc, cb_sc4, cb_mp, cb_o, cb_l, cb_alpha, cb_p4, cb_tmp8, first_blk);
            }
            for (uint32_t tm_k = cur_b4; tm_k <= tm; ++tm_k) {
                uint32_t hm = (tm_k == tm) ? 1u : 0u;
                flash_step_8<kv_mode>(cb_q, cb_k_1, cb_v_1, cb_k_sc, cb_v_sc, cb_mask, cb_sc, cb_mp, cb_o, cb_l, cb_alpha, cb_p, cb_tmp8, hm, first_blk);
            }
        }
        cb_wait_front(cb_mp, 1);
        cb_pop_front(cb_mp, 1);
        cb_pop_front(cb_q, 8);
        finalize_o_gate_8<kv_mode>(cb_o, cb_l, cb_x, cb_fwht, cb_tmp8, cb_out);
    }
    if constexpr (kv_mode != 0u) {
        cb_pop_front(cb_fwht, 2);
    }
}
