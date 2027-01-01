#include <cstdint>
#include "api/compute/common.h"
#include "api/compute/compute_kernel_api.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/reconfig_data_format.h"
#include "api/compute/tile_move_copy.h"
#include "api/compute/matmul.h"
#include "api/compute/eltwise_binary.h"
#include "api/compute/pack.h"

namespace {

#ifdef TRISC_MATH
sfpi_inline sfpi::vFloat dsa_v_max(sfpi::vFloat a, sfpi::vFloat b) {
    v_if (b > a) {
        a = b;
    }
    v_endif;
    return a;
}

sfpi_inline sfpi::vFloat dsa_sum_across8(sfpi::vFloat x) {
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

sfpi_inline sfpi::vFloat dsa_max_across8(sfpi::vFloat x) {
    sfpi::vFloat y = x;
#pragma GCC unroll 4
    for (uint32_t i = 0u; i < 4u; ++i) {
        y = sfpi::subvec_shflror1(y);
    }
    x = dsa_v_max(x, y);
    y = sfpi::subvec_shflror1(x);
    y = sfpi::subvec_shflror1(y);
    x = dsa_v_max(x, y);
    return dsa_v_max(x, sfpi::subvec_shflror1(x));
}

sfpi_inline sfpi::vFloat dsa_inverse_root(sfpi::vFloat x) {
    sfpi::vFloat y = sfpi::as<sfpi::vFloat>(sfpi::vInt(0x5f1110a0) - sfpi::as<sfpi::vInt>(sfpi::as<sfpi::vUInt>(x) >> 1));
    sfpi::vFloat c = x * y;
    c = c * -y;
    y = y * (2.2825186f + c * (2.2533049f + c));
    c = x * y;
    c = 1.0f - c * y;
    return y * (c * 0.5f) + y;
}

sfpi_inline sfpi::vFloat dsa_fast_exp_neg(sfpi::vFloat x) {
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

static inline void dsa_sfpu_begin() {
    ckernel::addr_mod_t{.srca = {.incr = 0}, .srcb = {.incr = 0}, .dest = {.incr = 0}}.set(ckernel::ADDR_MOD_3);
    ckernel::addr_mod_t{.srca = {.incr = 0}, .srcb = {.incr = 0}, .dest = {.incr = 0}}.set(ckernel::ADDR_MOD_7);
    TTI_SETRWC(p_setrwc::CLR_NONE, 0, 0, 0, 0, p_setrwc::SET_D);
    _llk_math_eltwise_sfpu_start_(0);
    TTI_SFPLOADI(0, sfpi::SFPLOADI_MOD0_FLOATB, 0xbf80);
    TTI_SFPCONFIG(0, 11, 0);
}

template <uint32_t EPS_BITS>
static inline void dsa_rmsnorm4_inv_8x32() {
    constexpr float eps = __builtin_bit_cast(float, EPS_BITS);
    dsa_sfpu_begin();
    for (uint32_t g = 0u; g < 2u; ++g) {
        sfpi::vFloat sum = 0.0f;
#pragma GCC unroll 4
        for (uint32_t t = 0u; t < 4u; ++t) {
            const uint32_t tb = t << 5;
            sum += sfpi::dst_reg[tb + 0u];
            sum += sfpi::dst_reg[tb + 1u];
            sum += sfpi::dst_reg[tb + 8u];
            sum += sfpi::dst_reg[tb + 9u];
        }
        const sfpi::vFloat inv = dsa_inverse_root(dsa_sum_across8(sum) * 0.0078125f + eps);
        sfpi::dst_reg[0u] = inv;
        sfpi::dst_reg[1u] = inv;
        sfpi::dst_reg[8u] = inv;
        sfpi::dst_reg[9u] = inv;
        sfpi::dst_reg += 2;
    }
    TTI_STALLWAIT(p_stall::STALL_MATH, p_stall::WAIT_SFPU);
    _llk_math_eltwise_sfpu_done_();
}

static inline void dsa_rope_pair_8x32() {
    dsa_sfpu_begin();
    for (uint32_t g = 0u; g < 2u; ++g) {
        const uint32_t off[4] = {0u, 1u, 8u, 9u};
#pragma GCC unroll 4
        for (uint32_t k = 0u; k < 4u; ++k) {
            const uint32_t o = off[k];
            sfpi::vFloat a0 = sfpi::dst_reg[o];
            sfpi::vFloat b0 = sfpi::dst_reg[32u + o];
            sfpi::dst_reg[o] = a0 - b0;
            sfpi::vFloat c0 = sfpi::dst_reg[64u + o];
            sfpi::vFloat d0 = sfpi::dst_reg[96u + o];
            sfpi::dst_reg[64u + o] = c0 + d0;
        }
        sfpi::dst_reg += 2;
    }
    TTI_STALLWAIT(p_stall::STALL_MATH, p_stall::WAIT_SFPU);
    _llk_math_eltwise_sfpu_done_();
}

static __attribute__((noinline)) void dsa_weigh_block_8x32(uint32_t n_blk, uint32_t mask_mode, uint32_t mask_val) {
    dsa_sfpu_begin();
    TTI_SFPCONFIG(0, 0xf, 1);
    for (uint32_t g = 0u; g < 2u; ++g) {
        for (uint32_t t = 0u; t < n_blk; ++t) {
            const uint32_t tb = t << 5;
            sfpi::vFloat x0 = sfpi::dst_reg[tb + 0u];
            sfpi::vFloat x1 = sfpi::dst_reg[tb + 1u];
            sfpi::vFloat x2 = sfpi::dst_reg[tb + 8u];
            sfpi::vFloat x3 = sfpi::dst_reg[tb + 9u];
            sfpi::dst_reg[tb + 0u] = x0 * 0.0883883476f;
            sfpi::dst_reg[tb + 1u] = x1 * 0.0883883476f;
            sfpi::dst_reg[tb + 8u] = x2 * 0.0883883476f;
            sfpi::dst_reg[tb + 9u] = x3 * 0.0883883476f;
            if (mask_mode == 1u) {
                const sfpi::vInt col2 = sfpi::vConstTileId & 14;
                const int32_t lim = static_cast<int32_t>(mask_val);
                v_if (col2 >= lim) {
                    sfpi::dst_reg[tb + 0u] = -1e10f;
                }
                v_endif;
                v_if (col2 + 1 >= lim) {
                    sfpi::dst_reg[tb + 1u] = -1e10f;
                }
                v_endif;
                v_if (col2 + 16 >= lim) {
                    sfpi::dst_reg[tb + 8u] = -1e10f;
                }
                v_endif;
                v_if (col2 + 17 >= lim) {
                    sfpi::dst_reg[tb + 9u] = -1e10f;
                }
                v_endif;
            } else if (mask_mode == 3u) {
                const sfpi::vInt col2 = sfpi::vConstTileId & 14;
                const sfpi::vInt row = (sfpi::vConstTileId >> 4) + static_cast<int32_t>(g << 2);
                const int32_t lim = static_cast<int32_t>(mask_val);
                sfpi::dst_reg[tb + 8u] = -1e10f;
                sfpi::dst_reg[tb + 9u] = -1e10f;
                v_if (col2 > row) {
                    sfpi::dst_reg[tb + 0u] = -1e10f;
                }
                v_endif;
                v_if (col2 >= lim) {
                    sfpi::dst_reg[tb + 0u] = -1e10f;
                }
                v_endif;
                v_if (col2 + 1 > row) {
                    sfpi::dst_reg[tb + 1u] = -1e10f;
                }
                v_endif;
                v_if (col2 + 1 >= lim) {
                    sfpi::dst_reg[tb + 1u] = -1e10f;
                }
                v_endif;
            }
        }
        sfpi::dst_reg[128u] = -1e10f;
        for (uint32_t t = 0u; t < n_blk; ++t) {
            const uint32_t tb = t << 5;
            sfpi::vFloat rm = sfpi::dst_reg[128u];
            sfpi::vFloat y0 = sfpi::dst_reg[tb + 0u];
            sfpi::vFloat y1 = sfpi::dst_reg[tb + 1u];
            sfpi::vFloat y2 = sfpi::dst_reg[tb + 8u];
            sfpi::vFloat y3 = sfpi::dst_reg[tb + 9u];
            rm = dsa_v_max(rm, y0);
            rm = dsa_v_max(rm, y1);
            rm = dsa_v_max(rm, y2);
            rm = dsa_v_max(rm, y3);
            sfpi::dst_reg[128u] = rm;
        }
        {
            sfpi::vFloat rm = dsa_v_max(dsa_max_across8(sfpi::dst_reg[128u]), sfpi::vFloat(-1e9f));
            sfpi::dst_reg[128u + 0u] = rm;
            sfpi::dst_reg[128u + 1u] = rm;
            sfpi::dst_reg[128u + 8u] = rm;
            sfpi::dst_reg[128u + 9u] = rm;
        }

        sfpi::dst_reg[160u] = 0.0f;
        for (uint32_t t = 0u; t < n_blk; ++t) {
            const uint32_t tb = t << 5;
            const sfpi::vFloat rm = sfpi::dst_reg[128u];
            sfpi::vFloat rs = sfpi::dst_reg[160u];
            sfpi::vFloat p0 = dsa_fast_exp_neg(sfpi::dst_reg[tb + 0u] - rm);
            sfpi::dst_reg[tb + 0u] = p0;
            rs += p0;
            sfpi::vFloat p1 = dsa_fast_exp_neg(sfpi::dst_reg[tb + 1u] - rm);
            sfpi::dst_reg[tb + 1u] = p1;
            rs += p1;
            sfpi::vFloat p2 = dsa_fast_exp_neg(sfpi::dst_reg[tb + 8u] - rm);
            sfpi::dst_reg[tb + 8u] = p2;
            rs += p2;
            sfpi::vFloat p3 = dsa_fast_exp_neg(sfpi::dst_reg[tb + 9u] - rm);
            sfpi::dst_reg[tb + 9u] = p3;
            rs += p3;
            sfpi::dst_reg[160u] = rs;
        }
        {
            sfpi::vFloat rs = dsa_sum_across8(sfpi::dst_reg[160u]);
            sfpi::dst_reg[160u + 0u] = rs;
            sfpi::dst_reg[160u + 1u] = rs;
            sfpi::dst_reg[160u + 8u] = rs;
            sfpi::dst_reg[160u + 9u] = rs;
        }
        sfpi::dst_reg += 2;
    }
    TTI_STALLWAIT(p_stall::STALL_MATH, p_stall::WAIT_SFPU);
    _llk_math_eltwise_sfpu_done_();
}

static __attribute__((noinline)) void dsa_merge_ml_8x32() {
    dsa_sfpu_begin();
    for (uint32_t g = 0u; g < 2u; ++g) {
        {
            const sfpi::vFloat mp = sfpi::dst_reg[0u];
            const sfpi::vFloat ml = sfpi::dst_reg[64u];
            sfpi::dst_reg[128u] = dsa_v_max(mp, ml);
        }
        {
            const sfpi::vFloat alpha = dsa_fast_exp_neg(sfpi::vFloat(sfpi::dst_reg[0u]) - sfpi::vFloat(sfpi::dst_reg[128u]));
            sfpi::dst_reg[160u] = alpha;
        }
        {
            const sfpi::vFloat beta = dsa_fast_exp_neg(sfpi::vFloat(sfpi::dst_reg[64u]) - sfpi::vFloat(sfpi::dst_reg[128u]));
            sfpi::dst_reg[192u] = beta;
        }
        {
            const sfpi::vFloat ln = sfpi::vFloat(sfpi::dst_reg[32u]) * sfpi::vFloat(sfpi::dst_reg[160u])
                + sfpi::vFloat(sfpi::dst_reg[96u]) * sfpi::vFloat(sfpi::dst_reg[192u]);
            sfpi::dst_reg[32u + 0u] = ln;
            sfpi::dst_reg[32u + 1u] = ln;
            sfpi::dst_reg[32u + 8u] = ln;
            sfpi::dst_reg[32u + 9u] = ln;
        }
        {
            const sfpi::vFloat mn = sfpi::dst_reg[128u];
            sfpi::dst_reg[0u] = mn;
            sfpi::dst_reg[1u] = mn;
            sfpi::dst_reg[8u] = mn;
            sfpi::dst_reg[9u] = mn;
        }
        {
            const sfpi::vFloat alpha = sfpi::dst_reg[160u];
            sfpi::dst_reg[64u + 0u] = alpha;
            sfpi::dst_reg[64u + 1u] = alpha;
            sfpi::dst_reg[64u + 8u] = alpha;
            sfpi::dst_reg[64u + 9u] = alpha;
        }
        {
            const sfpi::vFloat beta = sfpi::dst_reg[192u];
            sfpi::dst_reg[96u + 0u] = beta;
            sfpi::dst_reg[96u + 1u] = beta;
            sfpi::dst_reg[96u + 8u] = beta;
            sfpi::dst_reg[96u + 9u] = beta;
        }
        sfpi::dst_reg += 2;
    }
    TTI_STALLWAIT(p_stall::STALL_MATH, p_stall::WAIT_SFPU);
    _llk_math_eltwise_sfpu_done_();
}

static inline void dsa_add_pairs4_8x32() {
    dsa_sfpu_begin();
    for (uint32_t g = 0u; g < 2u; ++g) {
#pragma GCC unroll 4
        for (uint32_t t = 0u; t < 4u; ++t) {
            const uint32_t a = t << 5;
            const uint32_t b = (t + 4u) << 5;
            sfpi::vFloat a0 = sfpi::dst_reg[a + 0u];
            sfpi::vFloat b0 = sfpi::dst_reg[b + 0u];
            sfpi::dst_reg[a + 0u] = a0 + b0;
            sfpi::vFloat a1 = sfpi::dst_reg[a + 1u];
            sfpi::vFloat b1 = sfpi::dst_reg[b + 1u];
            sfpi::dst_reg[a + 1u] = a1 + b1;
            sfpi::vFloat a2 = sfpi::dst_reg[a + 8u];
            sfpi::vFloat b2 = sfpi::dst_reg[b + 8u];
            sfpi::dst_reg[a + 8u] = a2 + b2;
            sfpi::vFloat a3 = sfpi::dst_reg[a + 9u];
            sfpi::vFloat b3 = sfpi::dst_reg[b + 9u];
            sfpi::dst_reg[a + 9u] = a3 + b3;
        }
        sfpi::dst_reg += 2;
    }
    TTI_STALLWAIT(p_stall::STALL_MATH, p_stall::WAIT_SFPU);
    _llk_math_eltwise_sfpu_done_();
}

static inline void dsa_recip_bcast_8x32() {
    dsa_sfpu_begin();
    for (uint32_t g = 0u; g < 2u; ++g) {
        const sfpi::vFloat l_val = sfpi::dst_reg[0u];
        sfpi::vFloat inv_l = 0.0f;
        v_if (l_val > 1e-20f) {
            sfpi::vFloat r = sfpi::approx_recip(l_val);
            r = r * (2.0f - l_val * r);
            r = r * (2.0f - l_val * r);
            inv_l = r;
        }
        v_endif;
        sfpi::dst_reg[0u] = inv_l;
        sfpi::dst_reg[1u] = inv_l;
        sfpi::dst_reg[8u] = inv_l;
        sfpi::dst_reg[9u] = inv_l;
        sfpi::dst_reg += 2;
    }
    TTI_STALLWAIT(p_stall::STALL_MATH, p_stall::WAIT_SFPU);
    _llk_math_eltwise_sfpu_done_();
}
#endif

static __attribute__((noinline)) void combine_cs_8x32(
    tt::CBIndex cb_cs_raw,
    tt::CBIndex cb_cs_comb
) {
    cb_wait_front(cb_cs_raw, 8u);
    UNPACK((ckernel::unpacker::wait_for_idle()));
    reconfig_full_operand(cb_cs_raw, cb_cs_raw);
    cb_reserve_back(cb_cs_comb, 4u);
    for (uint32_t p = 0u; p < 2u; ++p) {
        uint32_t off = p << 1;
        mul_init(cb_cs_raw, cb_cs_raw);
        tile_regs_acquire();
        mul_tiles(cb_cs_raw, cb_cs_raw, off + 0u, 4u + off + 0u, 0u);
        mul_tiles(cb_cs_raw, cb_cs_raw, off + 1u, 4u + off + 1u, 1u);
        mul_tiles(cb_cs_raw, cb_cs_raw, off + 1u, 4u + off + 0u, 2u);
        mul_tiles(cb_cs_raw, cb_cs_raw, off + 0u, 4u + off + 1u, 3u);
        MATH((dsa_rope_pair_8x32()));
        tile_regs_commit();
        tile_regs_wait();
        pack_tile<true>(0u, cb_cs_comb, off + 0u);
        pack_tile<true>(2u, cb_cs_comb, off + 1u);
        tile_regs_release();
    }
    cb_push_back(cb_cs_comb, 4u);
    UNPACK((ckernel::unpacker::wait_for_idle()));
    cb_pop_front(cb_cs_raw, 8u);
}

template <uint32_t EPS_BITS>
static __attribute__((noinline)) void rmsnorm_rope_4_8x32(
    tt::CBIndex cb_x,
    tt::CBIndex cb_w,
    tt::CBIndex cb_cs_comb,
    tt::CBIndex cb_tmp4,
    tt::CBIndex cb_inv,
    tt::CBIndex cb_dst
) {
    cb_wait_front(cb_x, 4u);
    cb_wait_front(cb_w, 4u);

    UNPACK((ckernel::unpacker::wait_for_idle()));
    reconfig_full_operand(cb_x, cb_x);
    mul_init(cb_x, cb_x);
    tile_regs_acquire();
    for (uint32_t d = 0u; d < 4u; ++d) {
        mul_tiles(cb_x, cb_x, d, d, d);
    }
    MATH((dsa_rmsnorm4_inv_8x32<EPS_BITS>()));
    tile_regs_commit();
    tile_regs_wait();
    cb_reserve_back(cb_inv, 1u);
    pack_tile<true>(0u, cb_inv, 0u);
    cb_push_back(cb_inv, 1u);
    tile_regs_release();

    cb_wait_front(cb_inv, 1u);
    UNPACK((ckernel::unpacker::wait_for_idle()));
    reconfig_full_operand(cb_x, cb_inv);
    mul_init(cb_x, cb_inv);
    tile_regs_acquire();
    for (uint32_t d = 0u; d < 4u; ++d) {
        mul_tiles(cb_x, cb_inv, d, 0u, d);
    }
    tile_regs_commit();
    tile_regs_wait();
    UNPACK((ckernel::unpacker::wait_for_idle()));
    cb_pop_front(cb_x, 4u);
    cb_pop_front(cb_inv, 1u);
    cb_reserve_back(cb_tmp4, 4u);
    for (uint32_t d = 0u; d < 4u; ++d) {
        pack_tile<true>(d, cb_tmp4, d);
    }
    cb_push_back(cb_tmp4, 4u);
    tile_regs_release();

    cb_wait_front(cb_tmp4, 4u);
    UNPACK((ckernel::unpacker::wait_for_idle()));
    reconfig_full_operand(cb_tmp4, cb_w);
    mul_init(cb_tmp4, cb_w);
    tile_regs_acquire();
    for (uint32_t d = 0u; d < 4u; ++d) {
        mul_tiles(cb_tmp4, cb_w, d, d, d);
    }
    tile_regs_commit();
    tile_regs_wait();
    UNPACK((ckernel::unpacker::wait_for_idle()));
    cb_pop_front(cb_tmp4, 4u);
    cb_pop_front(cb_w, 4u);
    cb_reserve_back(cb_tmp4, 4u);
    for (uint32_t d = 0u; d < 4u; ++d) {
        pack_tile<true>(d, cb_tmp4, d);
    }
    cb_push_back(cb_tmp4, 4u);
    tile_regs_release();

    cb_wait_front(cb_tmp4, 4u);
    UNPACK((ckernel::unpacker::wait_for_idle()));
    reconfig_full_operand(cb_tmp4, cb_cs_comb);
    mul_init(cb_tmp4, cb_cs_comb);
    cb_reserve_back(cb_dst, 4u);

    tile_regs_acquire();
    mul_tiles(cb_tmp4, cb_cs_comb, 0u, 0u, 0u);
    mul_tiles(cb_tmp4, cb_cs_comb, 2u, 1u, 1u);
    mul_tiles(cb_tmp4, cb_cs_comb, 2u, 0u, 2u);
    mul_tiles(cb_tmp4, cb_cs_comb, 0u, 1u, 3u);
    MATH((dsa_rope_pair_8x32()));
    tile_regs_commit();
    tile_regs_wait();
    pack_tile<true>(0u, cb_dst, 0u);
    pack_tile<true>(2u, cb_dst, 2u);
    tile_regs_release();

    mul_init(cb_tmp4, cb_cs_comb);
    tile_regs_acquire();
    mul_tiles(cb_tmp4, cb_cs_comb, 1u, 2u, 0u);
    mul_tiles(cb_tmp4, cb_cs_comb, 3u, 3u, 1u);
    mul_tiles(cb_tmp4, cb_cs_comb, 3u, 2u, 2u);
    mul_tiles(cb_tmp4, cb_cs_comb, 1u, 3u, 3u);
    MATH((dsa_rope_pair_8x32()));
    tile_regs_commit();
    tile_regs_wait();
    pack_tile<true>(0u, cb_dst, 1u);
    pack_tile<true>(2u, cb_dst, 3u);
    tile_regs_release();

    cb_push_back(cb_dst, 4u);
    UNPACK((ckernel::unpacker::wait_for_idle()));
    cb_pop_front(cb_tmp4, 4u);
}

static __attribute__((noinline)) void flash_batch_ds_8x32(
    tt::CBIndex cb_q,
    tt::CBIndex cb_k_src,
    tt::CBIndex cb_v,
    tt::CBIndex cb_p,
    tt::CBIndex cb_o,
    tt::CBIndex cb_o_loc,
    tt::CBIndex cb_m,
    tt::CBIndex cb_l,
    tt::CBIndex cb_alpha,
    uint32_t n_blk,
    uint32_t mask_mode,
    uint32_t mask_val,
    uint32_t k_pop_tiles,
    uint32_t v_pop_tiles,
    uint32_t& first_blk
) {
    cb_wait_front(cb_k_src, k_pop_tiles);

    UNPACK((ckernel::unpacker::wait_for_idle()));
    reconfig_full_operand(cb_k_src, cb_q);
    matmul_init(cb_q, cb_k_src, 1u);
    tile_regs_acquire();
    for (uint32_t j = 0u; j < n_blk; ++j) {
        const uint32_t kb = j << 2;
        for (uint32_t d = 0u; d < 4u; ++d) {
            matmul_tiles(cb_q, cb_k_src, d, kb + d, j);
        }
    }
    MATH((dsa_weigh_block_8x32(n_blk, mask_mode, mask_val)));
    tile_regs_commit();
    tile_regs_wait();
    cb_reserve_back(cb_p, 4u);
    for (uint32_t j = 0u; j < n_blk; ++j) {
        pack_tile<true>(j, cb_p, j);
    }
    cb_push_back(cb_p, 4u);
    if (first_blk != 0u) {
        cb_reserve_back(cb_m, 1u);
        cb_reserve_back(cb_l, 1u);
        pack_tile<true>(4u, cb_m, 0u);
        pack_tile<true>(5u, cb_l, 0u);
        cb_push_back(cb_m, 1u);
        cb_push_back(cb_l, 1u);
    } else {
        cb_reserve_back(cb_alpha, 2u);
        pack_tile<true>(4u, cb_alpha, 0u);
        pack_tile<true>(5u, cb_alpha, 1u);
        cb_push_back(cb_alpha, 2u);
    }
    tile_regs_release();
    UNPACK((ckernel::unpacker::wait_for_idle()));
    cb_pop_front(cb_k_src, k_pop_tiles);

    if (first_blk == 0u) {
        cb_wait_front(cb_m, 1u);
        cb_wait_front(cb_l, 1u);
        cb_wait_front(cb_alpha, 2u);
        UNPACK((ckernel::unpacker::wait_for_idle()));
        reconfig_full_operand_srca(cb_m);
        copy_init(cb_m);
        tile_regs_acquire();
        copy_tile(cb_m, 0u, 0u);
        copy_tile(cb_l, 0u, 1u);
        copy_tile(cb_alpha, 0u, 2u);
        copy_tile(cb_alpha, 1u, 3u);
        MATH((dsa_merge_ml_8x32()));
        tile_regs_commit();
        tile_regs_wait();
        UNPACK((ckernel::unpacker::wait_for_idle()));
        cb_pop_front(cb_m, 1u);
        cb_pop_front(cb_l, 1u);
        cb_pop_front(cb_alpha, 2u);
        cb_reserve_back(cb_m, 1u);
        cb_reserve_back(cb_l, 1u);
        cb_reserve_back(cb_alpha, 2u);
        pack_tile<true>(0u, cb_m, 0u);
        pack_tile<true>(1u, cb_l, 0u);
        pack_tile<true>(2u, cb_alpha, 0u);
        pack_tile<true>(3u, cb_alpha, 1u);
        cb_push_back(cb_m, 1u);
        cb_push_back(cb_l, 1u);
        cb_push_back(cb_alpha, 2u);
        tile_regs_release();
    }

    cb_wait_front(cb_v, v_pop_tiles);
    cb_wait_front(cb_p, 4u);
    UNPACK((ckernel::unpacker::wait_for_idle()));
    reconfig_full_operand(cb_v, cb_p);
    matmul_init(cb_p, cb_v, 0u);
    tile_regs_acquire();
    for (uint32_t j = 0u; j < n_blk; ++j) {
        const uint32_t vb = j << 2;
        for (uint32_t d = 0u; d < 4u; ++d) {
            matmul_tiles(cb_p, cb_v, j, vb + d, d);
        }
    }
    tile_regs_commit();
    tile_regs_wait();
    UNPACK((ckernel::unpacker::wait_for_idle()));
    cb_pop_front(cb_p, 4u);
    cb_pop_front(cb_v, v_pop_tiles);
    if (first_blk != 0u) {
        cb_reserve_back(cb_o, 4u);
        for (uint32_t d = 0u; d < 4u; ++d) {
            pack_tile<true>(d, cb_o, d);
        }
        cb_push_back(cb_o, 4u);
        tile_regs_release();
    } else {
        cb_reserve_back(cb_o_loc, 4u);
        for (uint32_t d = 0u; d < 4u; ++d) {
            pack_tile<true>(d, cb_o_loc, d);
        }
        cb_push_back(cb_o_loc, 4u);
        tile_regs_release();

        cb_wait_front(cb_o, 4u);
        cb_wait_front(cb_o_loc, 4u);
        cb_wait_front(cb_alpha, 2u);
        UNPACK((ckernel::unpacker::wait_for_idle()));
        reconfig_full_operand(cb_o, cb_alpha);
        mul_init(cb_o, cb_alpha);
        tile_regs_acquire();
        for (uint32_t d = 0u; d < 4u; ++d) {
            mul_tiles(cb_o, cb_alpha, d, 0u, d);
            mul_tiles(cb_o_loc, cb_alpha, d, 1u, 4u + d);
        }
        MATH((dsa_add_pairs4_8x32()));
        tile_regs_commit();
        tile_regs_wait();
        UNPACK((ckernel::unpacker::wait_for_idle()));
        cb_pop_front(cb_o, 4u);
        cb_pop_front(cb_o_loc, 4u);
        cb_pop_front(cb_alpha, 2u);
        cb_reserve_back(cb_o, 4u);
        for (uint32_t d = 0u; d < 4u; ++d) {
            pack_tile<true>(d, cb_o, d);
        }
        cb_push_back(cb_o, 4u);
        tile_regs_release();
    }
    first_blk = 0u;
}

}

void kernel_main() {
    constexpr uint32_t has_norm_rope = get_compile_time_arg_val(0);
    constexpr uint32_t eps_bits = get_compile_time_arg_val(1);
    constexpr uint32_t causal = get_compile_time_arg_val(2);

    uint32_t split_id = get_arg_val<uint32_t>(0);
    uint32_t sync_l1_addr = get_arg_val<uint32_t>(1);

    volatile uint32_t* sp = reinterpret_cast<volatile uint32_t*>(sync_l1_addr);
    uint32_t v;
    do {
        asm volatile("fence" ::: "memory");
        v = sp[0];
    } while (v == 0u);
    asm volatile("fence" ::: "memory");
    uint32_t n_ring_blks = v - 1u;
    uint32_t ring_len = sp[1];
    uint32_t active_splits = sp[2];
    uint32_t k_len = sp[3];
    asm volatile("fence rw, rw" ::: "memory");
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

    if (split_id >= active_splits) {
        return;
    }

    constexpr tt::CBIndex cb_q_raw = tt::CBIndex::c_0;
    constexpr tt::CBIndex cb_k = tt::CBIndex::c_1;
    constexpr tt::CBIndex cb_v = tt::CBIndex::c_2;
    constexpr tt::CBIndex cb_qw = tt::CBIndex::c_3;
    constexpr tt::CBIndex cb_cs = tt::CBIndex::c_4;
    constexpr tt::CBIndex cb_k_raw = tt::CBIndex::c_5;
    constexpr tt::CBIndex cb_kw = tt::CBIndex::c_6;
    constexpr tt::CBIndex cb_kblk_32 = tt::CBIndex::c_8;
    constexpr tt::CBIndex cb_red_in = tt::CBIndex::c_9;
    constexpr tt::CBIndex cb_cs_comb = tt::CBIndex::c_10;
    constexpr tt::CBIndex cb_inv = tt::CBIndex::c_11;
    constexpr tt::CBIndex cb_out = tt::CBIndex::c_16;
    constexpr tt::CBIndex cb_part_out = tt::CBIndex::c_17;
    constexpr tt::CBIndex cb_kblk_8 = tt::CBIndex::c_18;
    constexpr tt::CBIndex cb_q = tt::CBIndex::c_24;
    constexpr tt::CBIndex cb_o = tt::CBIndex::c_25;
    constexpr tt::CBIndex cb_o_loc = tt::CBIndex::c_26;
    constexpr tt::CBIndex cb_p = tt::CBIndex::c_27;
    constexpr tt::CBIndex cb_m = tt::CBIndex::c_28;
    constexpr tt::CBIndex cb_l = tt::CBIndex::c_29;
    constexpr tt::CBIndex cb_alpha = tt::CBIndex::c_30;
    constexpr tt::CBIndex cb_tmp4 = tt::CBIndex::c_31;

    compute_kernel_hw_startup<SrcOrder::Reverse>(cb_q_raw, cb_k, cb_out);
    MATH((ckernel::llk_math_sfpu_init_once()));

    tt::CBIndex cb_q_use = cb_q_raw;
    if constexpr (has_norm_rope != 0u) {
        combine_cs_8x32(cb_cs, cb_cs_comb);
        cb_wait_front(cb_cs_comb, 4u);
        rmsnorm_rope_4_8x32<eps_bits>(cb_q_raw, cb_qw, cb_cs_comb, cb_tmp4, cb_inv, cb_q);
        if (split_id == 0u) {
            rmsnorm_rope_4_8x32<eps_bits>(cb_k_raw, cb_kw, cb_cs_comb, cb_tmp4, cb_inv, cb_kblk_8);
        }
        UNPACK((ckernel::unpacker::wait_for_idle()));
        cb_pop_front(cb_cs_comb, 4u);
        cb_q_use = cb_q;
    }
    cb_wait_front(cb_q_use, 4u);

    uint32_t base_b = n_ring_blks >> 2;
    uint32_t rem_b = n_ring_blks & 3u;
    uint32_t blk_cnt = base_b + ((split_id < rem_b) ? 1u : 0u);
    uint32_t blk_start = split_id * base_b + ((split_id < rem_b) ? split_id : rem_b);
    uint32_t blk_end = blk_start + blk_cnt;
    uint32_t tail_valid = ring_len & 31u;
    uint32_t full_end = (tail_valid != 0u && blk_end == n_ring_blks) ? (blk_end - 1u) : blk_end;

    uint32_t first_blk = 1u;
    uint32_t b = blk_start;
    while (b < full_end) {
        uint32_t cnt = full_end - b;
        if (cnt > 4u) {
            cnt = 4u;
        }
        flash_batch_ds_8x32(cb_q_use, cb_k, cb_v, cb_p, cb_o, cb_o_loc, cb_m, cb_l, cb_alpha, cnt, 0u, 0u, 16u, 16u, first_blk);
        b += cnt;
    }
    if (full_end < blk_end) {
        flash_batch_ds_8x32(cb_q_use, cb_k, cb_v, cb_p, cb_o, cb_o_loc, cb_m, cb_l, cb_alpha, 1u, 1u, tail_valid, 16u, 16u, first_blk);
    }

    if (split_id == 0u) {
        tt::CBIndex cb_kb_src = (has_norm_rope != 0u) ? cb_kblk_32 : cb_k;
        uint32_t kb_pop = (has_norm_rope != 0u) ? 4u : 16u;
        flash_batch_ds_8x32(cb_q_use, cb_kb_src, cb_v, cb_p, cb_o, cb_o_loc, cb_m, cb_l, cb_alpha, 1u, (causal != 0u) ? 3u : 1u, k_len, kb_pop, 16u, first_blk);
    }
    UNPACK((ckernel::unpacker::wait_for_idle()));
    cb_pop_front(cb_q_use, 4u);

    if (split_id != 0u) {
        cb_wait_front(cb_o, 4u);
        cb_wait_front(cb_m, 1u);
        cb_wait_front(cb_l, 1u);
        UNPACK((ckernel::unpacker::wait_for_idle()));
        reconfig_full_operand_srca(cb_o);
        copy_init(cb_o);
        tile_regs_acquire();
        for (uint32_t d = 0u; d < 4u; ++d) {
            copy_tile(cb_o, d, d);
        }
        copy_tile(cb_m, 0u, 4u);
        copy_tile(cb_l, 0u, 5u);
        tile_regs_commit();
        tile_regs_wait();
        UNPACK((ckernel::unpacker::wait_for_idle()));
        cb_pop_front(cb_o, 4u);
        cb_pop_front(cb_m, 1u);
        cb_pop_front(cb_l, 1u);
        cb_reserve_back(cb_part_out, 6u);
        for (uint32_t i = 0u; i < 6u; ++i) {
            pack_tile<true>(i, cb_part_out, i);
        }
        cb_push_back(cb_part_out, 6u);
        tile_regs_release();
        return;
    }

    if (active_splits > 1u) {
        uint32_t n_remote = active_splits - 1u;
        cb_wait_front(cb_red_in, 18u);
        for (uint32_t rs = 0u; rs < n_remote; ++rs) {
            uint32_t rbase = rs * 6u;
            cb_wait_front(cb_m, 1u);
            cb_wait_front(cb_l, 1u);
            UNPACK((ckernel::unpacker::wait_for_idle()));
            reconfig_full_operand_srca(cb_m);
            copy_init(cb_m);
            tile_regs_acquire();
            copy_tile(cb_m, 0u, 0u);
            copy_tile(cb_l, 0u, 1u);
            copy_tile(cb_red_in, rbase + 4u, 2u);
            copy_tile(cb_red_in, rbase + 5u, 3u);
            MATH((dsa_merge_ml_8x32()));
            tile_regs_commit();
            tile_regs_wait();
            UNPACK((ckernel::unpacker::wait_for_idle()));
            cb_pop_front(cb_m, 1u);
            cb_pop_front(cb_l, 1u);
            cb_reserve_back(cb_m, 1u);
            cb_reserve_back(cb_l, 1u);
            cb_reserve_back(cb_alpha, 2u);
            pack_tile<true>(0u, cb_m, 0u);
            pack_tile<true>(1u, cb_l, 0u);
            pack_tile<true>(2u, cb_alpha, 0u);
            pack_tile<true>(3u, cb_alpha, 1u);
            cb_push_back(cb_m, 1u);
            cb_push_back(cb_l, 1u);
            cb_push_back(cb_alpha, 2u);
            tile_regs_release();

            cb_wait_front(cb_o, 4u);
            cb_wait_front(cb_alpha, 2u);
            UNPACK((ckernel::unpacker::wait_for_idle()));
            reconfig_full_operand(cb_o, cb_alpha);
            mul_init(cb_o, cb_alpha);
            tile_regs_acquire();
            for (uint32_t d = 0u; d < 4u; ++d) {
                mul_tiles(cb_o, cb_alpha, d, 0u, d);
                mul_tiles(cb_red_in, cb_alpha, rbase + d, 1u, 4u + d);
            }
            MATH((dsa_add_pairs4_8x32()));
            tile_regs_commit();
            tile_regs_wait();
            UNPACK((ckernel::unpacker::wait_for_idle()));
            cb_pop_front(cb_o, 4u);
            cb_pop_front(cb_alpha, 2u);
            cb_reserve_back(cb_o, 4u);
            for (uint32_t d = 0u; d < 4u; ++d) {
                pack_tile<true>(d, cb_o, d);
            }
            cb_push_back(cb_o, 4u);
            tile_regs_release();
        }
        UNPACK((ckernel::unpacker::wait_for_idle()));
        cb_pop_front(cb_red_in, 18u);
    }

    cb_wait_front(cb_m, 1u);
    cb_pop_front(cb_m, 1u);
    cb_wait_front(cb_l, 1u);
    UNPACK((ckernel::unpacker::wait_for_idle()));
    reconfig_full_operand_srca(cb_l);
    copy_init(cb_l);
    tile_regs_acquire();
    copy_tile(cb_l, 0u, 0u);
    MATH((dsa_recip_bcast_8x32()));
    tile_regs_commit();
    tile_regs_wait();
    UNPACK((ckernel::unpacker::wait_for_idle()));
    cb_pop_front(cb_l, 1u);
    cb_reserve_back(cb_inv, 1u);
    pack_tile<true>(0u, cb_inv, 0u);
    cb_push_back(cb_inv, 1u);
    tile_regs_release();

    cb_wait_front(cb_o, 4u);
    cb_wait_front(cb_inv, 1u);
    UNPACK((ckernel::unpacker::wait_for_idle()));
    reconfig_full_operand(cb_o, cb_inv);
    mul_init(cb_o, cb_inv);
    tile_regs_acquire();
    for (uint32_t d = 0u; d < 4u; ++d) {
        mul_tiles(cb_o, cb_inv, d, 0u, d);
    }
    tile_regs_commit();
    tile_regs_wait();
    UNPACK((ckernel::unpacker::wait_for_idle()));
    cb_pop_front(cb_o, 4u);
    cb_pop_front(cb_inv, 1u);
    cb_reserve_back(cb_out, 4u);
    for (uint32_t d = 0u; d < 4u; ++d) {
        pack_tile<true>(d, cb_out, d);
    }
    cb_push_back(cb_out, 4u);
    tile_regs_release();
}
