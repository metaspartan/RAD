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
sfpi_inline sfpi::vFloat gdw_v_max(sfpi::vFloat a, sfpi::vFloat b) {
    v_if (b > a) {
        a = b;
    }
    v_endif;
    return a;
}

sfpi_inline sfpi::vFloat gdw_sum_across8(sfpi::vFloat x) {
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

sfpi_inline sfpi::vFloat gdw_max_across8(sfpi::vFloat x) {
    sfpi::vFloat y = x;
#pragma GCC unroll 4
    for (uint32_t i = 0u; i < 4u; ++i) {
        y = sfpi::subvec_shflror1(y);
    }
    x = gdw_v_max(x, y);
    y = sfpi::subvec_shflror1(x);
    y = sfpi::subvec_shflror1(y);
    x = gdw_v_max(x, y);
    return gdw_v_max(x, sfpi::subvec_shflror1(x));
}

sfpi_inline sfpi::vFloat gdw_inverse_root(sfpi::vFloat x) {
    sfpi::vFloat y = sfpi::as<sfpi::vFloat>(sfpi::vInt(0x5f1110a0) - sfpi::as<sfpi::vInt>(sfpi::as<sfpi::vUInt>(x) >> 1));
    sfpi::vFloat c = x * y;
    c = c * -y;
    y = y * (2.2825186f + c * (2.2533049f + c));
    c = x * y;
    c = 1.0f - c * y;
    return y * (c * 0.5f) + y;
}

sfpi_inline sfpi::vFloat gdw_fast_exp_neg(sfpi::vFloat x) {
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

static inline void gdw_sfpu_prep() {
    ckernel::addr_mod_t{.srca = {.incr = 0}, .srcb = {.incr = 0}, .dest = {.incr = 0}}.set(ckernel::ADDR_MOD_3);
    ckernel::addr_mod_t{.srca = {.incr = 0}, .srcb = {.incr = 0}, .dest = {.incr = 0}}.set(ckernel::ADDR_MOD_7);
}

static inline void gdw_rmsnorm_inv_8x32() {
    gdw_sfpu_prep();
    _llk_math_eltwise_sfpu_start_(0);
    for (uint32_t g = 0u; g < 2u; ++g) {
        sfpi::vFloat sum = 0.0f;
#pragma GCC unroll 8
        for (uint32_t t = 0u; t < 8u; ++t) {
            const uint32_t tb = t << 5;
            sum += sfpi::dst_reg[tb + 0u];
            sum += sfpi::dst_reg[tb + 1u];
            sum += sfpi::dst_reg[tb + 8u];
            sum += sfpi::dst_reg[tb + 9u];
        }
        const sfpi::vFloat inv = gdw_inverse_root(gdw_sum_across8(sum) * 0.00390625f + 1e-6f);
        sfpi::dst_reg[0u] = inv;
        sfpi::dst_reg[1u] = inv;
        sfpi::dst_reg[8u] = inv;
        sfpi::dst_reg[9u] = inv;
        sfpi::dst_reg += 2;
    }
    TTI_STALLWAIT(p_stall::STALL_MATH, p_stall::WAIT_SFPU);
    _llk_math_eltwise_sfpu_done_();
}

static inline void gdw_tq3_sigma_32x32() {
    gdw_sfpu_prep();
    _llk_math_eltwise_sfpu_start_(0);
    for (uint32_t g = 0u; g < 8u; ++g) {
        sfpi::vFloat sum = 0.0f;
#pragma GCC unroll 8
        for (uint32_t t = 0u; t < 8u; ++t) {
            const uint32_t tb = t << 5;
            sum += sfpi::dst_reg[tb + 0u];
            sum += sfpi::dst_reg[tb + 1u];
            sum += sfpi::dst_reg[tb + 8u];
            sum += sfpi::dst_reg[tb + 9u];
        }
        const sfpi::vFloat mean_eps = gdw_sum_across8(sum) * 0.00390625f + 1e-6f;
        const sfpi::vFloat inv = gdw_inverse_root(mean_eps);
        const sfpi::vFloat sig = mean_eps * inv;
        sfpi::dst_reg[0u] = sig;
        sfpi::dst_reg[1u] = sig;
        sfpi::dst_reg[8u] = sig;
        sfpi::dst_reg[9u] = sig;
        sfpi::dst_reg[32u + 0u] = inv;
        sfpi::dst_reg[32u + 1u] = inv;
        sfpi::dst_reg[32u + 8u] = inv;
        sfpi::dst_reg[32u + 9u] = inv;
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

static inline void gdw_rope_pair_8x32() {
    gdw_sfpu_prep();
    _llk_math_eltwise_sfpu_start_(0);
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

static inline void gdw_scale_only_8x32(uint32_t n_blk) {
    gdw_sfpu_prep();
    _llk_math_eltwise_sfpu_start_(0);
    for (uint32_t g = 0u; g < 2u; ++g) {
        for (uint32_t t = 0u; t < n_blk; ++t) {
            const uint32_t tb = t << 5;
            sfpi::vFloat x0 = sfpi::dst_reg[tb + 0u];
            sfpi::vFloat x1 = sfpi::dst_reg[tb + 1u];
            sfpi::vFloat x2 = sfpi::dst_reg[tb + 8u];
            sfpi::vFloat x3 = sfpi::dst_reg[tb + 9u];
            sfpi::dst_reg[tb + 0u] = x0 * 0.0625f;
            sfpi::dst_reg[tb + 1u] = x1 * 0.0625f;
            sfpi::dst_reg[tb + 8u] = x2 * 0.0625f;
            sfpi::dst_reg[tb + 9u] = x3 * 0.0625f;
        }
        sfpi::dst_reg += 2;
    }
    TTI_STALLWAIT(p_stall::STALL_MATH, p_stall::WAIT_SFPU);
    _llk_math_eltwise_sfpu_done_();
}

template <uint32_t PAIR_MODE>
static __attribute__((noinline)) void gdw_weigh_block_8x32(uint32_t n_blk, uint32_t apply_scale, uint32_t mask_mode, uint32_t mask_val) {
    gdw_sfpu_prep();
    _llk_math_eltwise_sfpu_start_(0);
    TTI_SFPCONFIG(0, 0xf, 1);
    for (uint32_t g = 0u; g < 2u; ++g) {
        for (uint32_t t = 0u; t < n_blk; ++t) {
            const uint32_t tb = t << 5;
            if (apply_scale != 0u) {
                sfpi::vFloat x0 = sfpi::dst_reg[tb + 0u];
                sfpi::vFloat x1 = sfpi::dst_reg[tb + 1u];
                sfpi::vFloat x2 = sfpi::dst_reg[tb + 8u];
                sfpi::vFloat x3 = sfpi::dst_reg[tb + 9u];
                sfpi::dst_reg[tb + 0u] = x0 * 0.0625f;
                sfpi::dst_reg[tb + 1u] = x1 * 0.0625f;
                sfpi::dst_reg[tb + 8u] = x2 * 0.0625f;
                sfpi::dst_reg[tb + 9u] = x3 * 0.0625f;
            }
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
            } else if (mask_mode == 2u) {
                const sfpi::vInt col2 = sfpi::vConstTileId & 14;
                if constexpr (PAIR_MODE == 2u) {
                    const int32_t lo = static_cast<int32_t>(mask_val >> 8);
                    const int32_t hi = static_cast<int32_t>(mask_val & 0xFFu);
                    v_if (col2 < lo || col2 > hi) {
                        sfpi::dst_reg[tb + 0u] = -1e10f;
                    }
                    v_endif;
                    v_if (col2 + 1 < lo || col2 + 1 > hi) {
                        sfpi::dst_reg[tb + 1u] = -1e10f;
                    }
                    v_endif;
                    v_if (col2 + 16 < lo || col2 + 16 > hi) {
                        sfpi::dst_reg[tb + 8u] = -1e10f;
                    }
                    v_endif;
                    v_if (col2 + 17 < lo || col2 + 17 > hi) {
                        sfpi::dst_reg[tb + 9u] = -1e10f;
                    }
                    v_endif;
                } else if constexpr (PAIR_MODE == 1u) {
                    sfpi::dst_reg[tb + 8u] = -1e10f;
                    sfpi::dst_reg[tb + 9u] = -1e10f;
                    const int32_t keep_c = static_cast<int32_t>(mask_val & 0xFEu);
                    v_if (col2 == keep_c) {
                    } v_else {
                        sfpi::dst_reg[tb + 0u] = -1e10f;
                        sfpi::dst_reg[tb + 1u] = -1e10f;
                    }
                    v_endif;
                    if ((mask_val & 1u) == 0u) {
                        sfpi::dst_reg[tb + 1u] = -1e10f;
                    }
                } else {
                    sfpi::dst_reg[tb + 8u] = -1e10f;
                    sfpi::dst_reg[tb + 9u] = -1e10f;
                    v_if (col2 >= 8) {
                        sfpi::dst_reg[tb + 0u] = -1e10f;
                        sfpi::dst_reg[tb + 1u] = -1e10f;
                    }
                    v_endif;
                    if ((mask_val & 0x01u) == 0u) { v_if (col2 == 0) { sfpi::dst_reg[tb + 0u] = -1e10f; } v_endif; }
                    if ((mask_val & 0x04u) == 0u) { v_if (col2 == 2) { sfpi::dst_reg[tb + 0u] = -1e10f; } v_endif; }
                    if ((mask_val & 0x10u) == 0u) { v_if (col2 == 4) { sfpi::dst_reg[tb + 0u] = -1e10f; } v_endif; }
                    if ((mask_val & 0x40u) == 0u) { v_if (col2 == 6) { sfpi::dst_reg[tb + 0u] = -1e10f; } v_endif; }
                    if ((mask_val & 0x02u) == 0u) { v_if (col2 == 0) { sfpi::dst_reg[tb + 1u] = -1e10f; } v_endif; }
                    if ((mask_val & 0x08u) == 0u) { v_if (col2 == 2) { sfpi::dst_reg[tb + 1u] = -1e10f; } v_endif; }
                    if ((mask_val & 0x20u) == 0u) { v_if (col2 == 4) { sfpi::dst_reg[tb + 1u] = -1e10f; } v_endif; }
                    if ((mask_val & 0x80u) == 0u) { v_if (col2 == 6) { sfpi::dst_reg[tb + 1u] = -1e10f; } v_endif; }
                }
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
            rm = gdw_v_max(rm, y0);
            rm = gdw_v_max(rm, y1);
            rm = gdw_v_max(rm, y2);
            rm = gdw_v_max(rm, y3);
            sfpi::dst_reg[128u] = rm;
        }
        {
            sfpi::vFloat rm = gdw_v_max(gdw_max_across8(sfpi::dst_reg[128u]), sfpi::vFloat(-1e9f));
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
            sfpi::vFloat p0 = gdw_fast_exp_neg(sfpi::dst_reg[tb + 0u] - rm);
            sfpi::dst_reg[tb + 0u] = p0;
            rs += p0;
            sfpi::vFloat p1 = gdw_fast_exp_neg(sfpi::dst_reg[tb + 1u] - rm);
            sfpi::dst_reg[tb + 1u] = p1;
            rs += p1;
            sfpi::vFloat p2 = gdw_fast_exp_neg(sfpi::dst_reg[tb + 8u] - rm);
            sfpi::dst_reg[tb + 8u] = p2;
            rs += p2;
            sfpi::vFloat p3 = gdw_fast_exp_neg(sfpi::dst_reg[tb + 9u] - rm);
            sfpi::dst_reg[tb + 9u] = p3;
            rs += p3;
            sfpi::dst_reg[160u] = rs;
        }
        {
            sfpi::vFloat rs = gdw_sum_across8(sfpi::dst_reg[160u]);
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

static __attribute__((noinline)) void gdw_merge_ml_8x32() {
    gdw_sfpu_prep();
    _llk_math_eltwise_sfpu_start_(0);
    for (uint32_t g = 0u; g < 2u; ++g) {
        {
            const sfpi::vFloat mp = sfpi::dst_reg[0u];
            const sfpi::vFloat ml = sfpi::dst_reg[64u];
            sfpi::dst_reg[128u] = gdw_v_max(mp, ml);
        }
        {
            const sfpi::vFloat alpha = gdw_fast_exp_neg(sfpi::vFloat(sfpi::dst_reg[0u]) - sfpi::vFloat(sfpi::dst_reg[128u]));
            sfpi::dst_reg[160u] = alpha;
        }
        {
            const sfpi::vFloat beta = gdw_fast_exp_neg(sfpi::vFloat(sfpi::dst_reg[64u]) - sfpi::vFloat(sfpi::dst_reg[128u]));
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

static inline void gdw_add_pairs4_8x32() {
    gdw_sfpu_prep();
    _llk_math_eltwise_sfpu_start_(0);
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

template <uint32_t K>
sfpi_inline void gdw_broadcast_red_w() {
    const sfpi::vInt col2 = sfpi::vConstTileId & 14;
    sfpi::vFloat sel = 0.0f;
    v_if (col2 == static_cast<int32_t>(K << 1)) {
        sel = sfpi::dst_reg[4u];
    }
    v_endif;
    const sfpi::vFloat wk = gdw_sum_across8(sel);
    constexpr uint32_t tb = K << 5;
    sfpi::dst_reg[tb + 0u] = wk;
    sfpi::dst_reg[tb + 1u] = wk;
    sfpi::dst_reg[tb + 8u] = wk;
    sfpi::dst_reg[tb + 9u] = wk;
}

static __attribute__((noinline)) void gdw_red_weights_8x32(uint32_t n_act) {
    gdw_sfpu_prep();
    _llk_math_eltwise_sfpu_start_(0);
    TTI_SFPCONFIG(0, 0xf, 1);
    for (uint32_t g = 0u; g < 2u; ++g) {
        if (n_act > 1u) {
            {
                const sfpi::vFloat mv = sfpi::dst_reg[0u];
                sfpi::dst_reg[12u] = gdw_max_across8(mv);
            }
            {
                const sfpi::vFloat d = sfpi::vFloat(sfpi::dst_reg[0u]) - sfpi::vFloat(sfpi::dst_reg[12u]);
                sfpi::dst_reg[12u] = gdw_fast_exp_neg(d);
            }
        } else {
            sfpi::dst_reg[12u] = 1.0f;
        }
        {
            const sfpi::vFloat l_sum = gdw_sum_across8(sfpi::vFloat(sfpi::dst_reg[12u]) * sfpi::vFloat(sfpi::dst_reg[8u]));
            sfpi::vFloat inv_l = 0.0f;
            v_if (l_sum > 1e-20f) {
                sfpi::vFloat r = sfpi::approx_recip(l_sum);
                r = r * (2.0f - l_sum * r);
                r = r * (2.0f - l_sum * r);
                inv_l = r;
            }
            v_endif;
            sfpi::dst_reg[4u] = sfpi::vFloat(sfpi::dst_reg[12u]) * inv_l;
        }
        if (n_act > 0u) { gdw_broadcast_red_w<0u>(); }
        if (n_act > 1u) { gdw_broadcast_red_w<1u>(); }
        if (n_act > 2u) { gdw_broadcast_red_w<2u>(); }
        if (n_act > 3u) { gdw_broadcast_red_w<3u>(); }
        if (n_act > 4u) { gdw_broadcast_red_w<4u>(); }
        if (n_act > 5u) { gdw_broadcast_red_w<5u>(); }
        if (n_act > 6u) { gdw_broadcast_red_w<6u>(); }
        if (n_act > 7u) { gdw_broadcast_red_w<7u>(); }
        sfpi::dst_reg += 2;
    }
    TTI_STALLWAIT(p_stall::STALL_MATH, p_stall::WAIT_SFPU);
    _llk_math_eltwise_sfpu_done_();
}

static __attribute__((noinline)) void gdw_sum_tiles_8x32(uint32_t cnt) {
    if (cnt <= 1u) {
        return;
    }
    gdw_sfpu_prep();
    _llk_math_eltwise_sfpu_start_(0);
    for (uint32_t g = 0u; g < 2u; ++g) {
        for (uint32_t t = 1u; t < cnt; ++t) {
            const uint32_t tb = t << 5;
            sfpi::vFloat s0 = sfpi::dst_reg[0u];
            sfpi::vFloat s1 = sfpi::dst_reg[1u];
            sfpi::vFloat s2 = sfpi::dst_reg[8u];
            sfpi::vFloat s3 = sfpi::dst_reg[9u];
            s0 += sfpi::dst_reg[tb + 0u];
            s1 += sfpi::dst_reg[tb + 1u];
            s2 += sfpi::dst_reg[tb + 8u];
            s3 += sfpi::dst_reg[tb + 9u];
            sfpi::dst_reg[0u] = s0;
            sfpi::dst_reg[1u] = s1;
            sfpi::dst_reg[8u] = s2;
            sfpi::dst_reg[9u] = s3;
        }
        sfpi::dst_reg += 2;
    }
    TTI_STALLWAIT(p_stall::STALL_MATH, p_stall::WAIT_SFPU);
    _llk_math_eltwise_sfpu_done_();
}

template <bool DO_GATE>
static __attribute__((noinline)) void gdw_invl_scale_dst0_8x32() {
    gdw_sfpu_prep();
    _llk_math_eltwise_sfpu_start_(0);
    const uint32_t off[4] = {0u, 1u, 8u, 9u};
    for (uint32_t g = 0u; g < 2u; ++g) {
        const sfpi::vFloat l_sum = gdw_sum_across8(sfpi::vFloat(sfpi::dst_reg[32u + 8u]));
        sfpi::vFloat inv_l = 0.0f;
        v_if (l_sum > 1e-20f) {
            sfpi::vFloat r = sfpi::approx_recip(l_sum);
            r = r * (2.0f - l_sum * r);
            r = r * (2.0f - l_sum * r);
            inv_l = r;
        }
        v_endif;
        if constexpr (DO_GATE) {
#pragma GCC unroll 4
            for (uint32_t k = 0u; k < 4u; ++k) {
                const uint32_t o = off[k];
                const sfpi::vFloat x = sfpi::dst_reg[64u + o];
                const sfpi::vFloat e = gdw_fast_exp_neg(-sfpi::abs(x));
                const sfpi::vFloat y = 1.0f + e;
                sfpi::vFloat r = 1.466f - 0.466f * y;
                r = r * (2.0f - y * r);
                r = r * (2.0f - y * r);
                r = r * (2.0f - y * r);
                sfpi::vFloat sig = r;
                v_if (x < 0.0f) {
                    sig = e * r;
                }
                v_endif;
                sfpi::dst_reg[o] = sfpi::vFloat(sfpi::dst_reg[o]) * inv_l * sig;
            }
        } else {
            sfpi::dst_reg[0u] = sfpi::vFloat(sfpi::dst_reg[0u]) * inv_l;
            sfpi::dst_reg[1u] = sfpi::vFloat(sfpi::dst_reg[1u]) * inv_l;
            sfpi::dst_reg[8u] = sfpi::vFloat(sfpi::dst_reg[8u]) * inv_l;
            sfpi::dst_reg[9u] = sfpi::vFloat(sfpi::dst_reg[9u]) * inv_l;
        }
        sfpi::dst_reg += 2;
    }
    TTI_STALLWAIT(p_stall::STALL_MATH, p_stall::WAIT_SFPU);
    _llk_math_eltwise_sfpu_done_();
}

static inline void gdw_sigmoid_mul_dst01_8x32() {
    gdw_sfpu_prep();
    _llk_math_eltwise_sfpu_start_(0);
    const uint32_t off[4] = {0u, 1u, 8u, 9u};
    for (uint32_t g = 0u; g < 2u; ++g) {
#pragma GCC unroll 4
        for (uint32_t k = 0u; k < 4u; ++k) {
            const uint32_t o = off[k];
            const sfpi::vFloat x = sfpi::dst_reg[32u + o];
            const sfpi::vFloat e = gdw_fast_exp_neg(-sfpi::abs(x));
            const sfpi::vFloat y = 1.0f + e;
            sfpi::vFloat r = 1.466f - 0.466f * y;
            r = r * (2.0f - y * r);
            r = r * (2.0f - y * r);
            r = r * (2.0f - y * r);
            sfpi::vFloat res = r;
            v_if (x < 0.0f) {
                res = e * r;
            }
            v_endif;
            const sfpi::vFloat ov = sfpi::dst_reg[o];
            sfpi::dst_reg[o] = ov * res;
        }
        sfpi::dst_reg += 2;
    }
    TTI_STALLWAIT(p_stall::STALL_MATH, p_stall::WAIT_SFPU);
    _llk_math_eltwise_sfpu_done_();
}
#endif

static __attribute__((noinline)) void rmsnorm_rope_8x32(
    tt::CBIndex cb_x,
    tt::CBIndex cb_w,
    tt::CBIndex cb_cs,
    tt::CBIndex cb_tmp8,
    tt::CBIndex cb_tmp_s,
    tt::CBIndex cb_dst
) {
    cb_wait_front(cb_x, 8u);
    cb_wait_front(cb_w, 8u);
    cb_wait_front(cb_cs, 4u);

    reconfig_full_operand(cb_cs, cb_cs);
    mul_init(cb_cs, cb_cs);
    tile_regs_acquire();
    mul_tiles(cb_cs, cb_cs, 0u, 2u, 0u);
    mul_tiles(cb_cs, cb_cs, 1u, 3u, 1u);
    mul_tiles(cb_cs, cb_cs, 1u, 2u, 2u);
    mul_tiles(cb_cs, cb_cs, 0u, 3u, 3u);
    MATH((gdw_rope_pair_8x32()));
    tile_regs_commit();
    tile_regs_wait();
    cb_reserve_back(cb_tmp_s, 2u);
    pack_tile(0u, cb_tmp_s);
    pack_tile(2u, cb_tmp_s);
    cb_push_back(cb_tmp_s, 2u);
    tile_regs_release();
    cb_pop_front(cb_cs, 4u);

    reconfig_full_operand(cb_x, cb_x);
    mul_init(cb_x, cb_x);
    tile_regs_acquire();
    for (uint32_t d = 0u; d < 8u; ++d) {
        mul_tiles(cb_x, cb_x, d, d, d);
    }
    MATH((gdw_rmsnorm_inv_8x32()));
    tile_regs_commit();
    tile_regs_wait();
    cb_reserve_back(cb_tmp_s, 1u);
    pack_tile(0u, cb_tmp_s);
    cb_push_back(cb_tmp_s, 1u);
    tile_regs_release();

    cb_wait_front(cb_tmp_s, 3u);
    reconfig_full_operand(cb_x, cb_tmp_s);
    mul_init(cb_x, cb_tmp_s);
    tile_regs_acquire();
    for (uint32_t d = 0u; d < 8u; ++d) {
        mul_tiles(cb_x, cb_tmp_s, d, 2u, d);
    }
    tile_regs_commit();
    tile_regs_wait();
    cb_pop_front(cb_x, 8u);
    cb_reserve_back(cb_tmp8, 8u);
    for (uint32_t d = 0u; d < 8u; ++d) {
        pack_tile(d, cb_tmp8);
    }
    cb_push_back(cb_tmp8, 8u);
    tile_regs_release();

    cb_wait_front(cb_tmp8, 8u);
    reconfig_full_operand(cb_tmp8, cb_w);
    mul_init(cb_tmp8, cb_w);
    tile_regs_acquire();
    for (uint32_t d = 0u; d < 8u; ++d) {
        mul_tiles(cb_tmp8, cb_w, d, d, d);
    }
    tile_regs_commit();
    tile_regs_wait();
    cb_pop_front(cb_tmp8, 8u);
    cb_pop_front(cb_w, 8u);
    cb_reserve_back(cb_tmp8, 8u);
    for (uint32_t d = 0u; d < 8u; ++d) {
        pack_tile(d, cb_tmp8);
    }
    cb_push_back(cb_tmp8, 8u);
    tile_regs_release();

    cb_wait_front(cb_tmp8, 8u);
    reconfig_full_operand(cb_tmp8, cb_tmp_s);
    mul_init(cb_tmp8, cb_tmp_s);
    tile_regs_acquire();
    mul_tiles(cb_tmp8, cb_tmp_s, 0u, 0u, 0u);
    mul_tiles(cb_tmp8, cb_tmp_s, 1u, 1u, 1u);
    mul_tiles(cb_tmp8, cb_tmp_s, 0u, 1u, 2u);
    mul_tiles(cb_tmp8, cb_tmp_s, 1u, 0u, 3u);
    MATH((gdw_rope_pair_8x32()));
    tile_regs_commit();
    tile_regs_wait();
    cb_reserve_back(cb_dst, 8u);
    pack_tile<true>(0u, cb_dst, 0u);
    pack_tile<true>(2u, cb_dst, 1u);
    tile_regs_release();

    reconfig_full_operand_srca(cb_tmp8);
    copy_init(cb_tmp8);
    tile_regs_acquire();
    for (uint32_t d = 2u; d < 8u; ++d) {
        copy_tile(cb_tmp8, d, d - 2u);
    }
    tile_regs_commit();
    tile_regs_wait();
    for (uint32_t d = 0u; d < 6u; ++d) {
        pack_tile<true>(d, cb_dst, 2u + d);
    }
    cb_push_back(cb_dst, 8u);
    tile_regs_release();

    cb_pop_front(cb_tmp8, 8u);
    cb_pop_front(cb_tmp_s, 3u);
}

static __attribute__((noinline)) void fwht_rotate_8x32(
    tt::CBIndex cb_in,
    tt::CBIndex cb_fwht,
    uint32_t h_idx,
    tt::CBIndex cb_dst
) {
    cb_wait_front(cb_in, 8u);
    reconfig_full_operand(cb_fwht, cb_in);
    matmul_init(cb_in, cb_fwht, 0u);
    tile_regs_acquire();
    for (uint32_t d = 0u; d < 8u; ++d) {
        matmul_tiles(cb_in, cb_fwht, d, h_idx, d);
    }
    tile_regs_commit();
    tile_regs_wait();
    cb_reserve_back(cb_dst, 8u);
    for (uint32_t d = 0u; d < 8u; ++d) {
        pack_tile(d, cb_dst);
    }
    cb_push_back(cb_dst, 8u);
    tile_regs_release();
    cb_pop_front(cb_in, 8u);
}

static __attribute__((noinline)) void fwht_kv_32x32_bfp4(
    tt::CBIndex cb_in,
    tt::CBIndex cb_fwht,
    tt::CBIndex cb_dst,
    tt::CBIndex cb_ref_8x32
) {
    cb_wait_front(cb_in, 8u);
    reconfig_full_operand(cb_fwht, cb_in);
    matmul_init(cb_in, cb_fwht, 0u);
    pack_reconfig_data_format(cb_dst);
    pack_init(cb_dst);
    tile_regs_acquire();
    for (uint32_t d = 0u; d < 8u; ++d) {
        matmul_tiles(cb_in, cb_fwht, d, 0u, d);
    }
    tile_regs_commit();
    tile_regs_wait();
    cb_reserve_back(cb_dst, 8u);
    for (uint32_t d = 0u; d < 8u; ++d) {
        pack_tile(d, cb_dst);
    }
    cb_push_back(cb_dst, 8u);
    tile_regs_release();
    cb_pop_front(cb_in, 8u);
    pack_reconfig_data_format(cb_ref_8x32);
    pack_init(cb_ref_8x32);
}

static __attribute__((noinline)) void fwht_kv_32x32_tq3(
    tt::CBIndex cb_in,
    tt::CBIndex cb_fwht,
    tt::CBIndex cb_dst,
    tt::CBIndex cb_sc_out,
    tt::CBIndex cb_ref_8x32
) {
    cb_wait_front(cb_in, 8u);
    reconfig_full_operand(cb_fwht, cb_in);
    matmul_init(cb_in, cb_fwht, 0u);
    pack_reconfig_data_format(cb_in);
    pack_init(cb_in);
    tile_regs_acquire();
    for (uint32_t d = 0u; d < 8u; ++d) {
        matmul_tiles(cb_in, cb_fwht, d, 0u, d);
    }
    tile_regs_commit();
    tile_regs_wait();
    cb_pop_front(cb_in, 8u);
    cb_reserve_back(cb_in, 8u);
    for (uint32_t d = 0u; d < 8u; ++d) {
        pack_tile(d, cb_in);
    }
    cb_push_back(cb_in, 8u);
    tile_regs_release();

    cb_wait_front(cb_in, 8u);
    reconfig_full_operand(cb_in, cb_in);
    mul_init(cb_in, cb_in);
    pack_reconfig_data_format(cb_sc_out);
    pack_init(cb_sc_out);
    tile_regs_acquire();
    for (uint32_t d = 0u; d < 8u; ++d) {
        mul_tiles(cb_in, cb_in, d, d, d);
    }
    MATH((gdw_tq3_sigma_32x32()));
    tile_regs_commit();
    tile_regs_wait();
    cb_reserve_back(cb_sc_out, 2u);
    pack_tile(0u, cb_sc_out);
    pack_tile(1u, cb_sc_out);
    cb_push_back(cb_sc_out, 2u);
    tile_regs_release();

    cb_wait_front(cb_sc_out, 2u);
    reconfig_full_operand(cb_in, cb_sc_out);
    mul_init(cb_in, cb_sc_out);
    pack_reconfig_data_format(cb_dst);
    pack_init(cb_dst);
    tile_regs_acquire();
    for (uint32_t d = 0u; d < 8u; ++d) {
        mul_tiles(cb_in, cb_sc_out, d, 1u, d);
    }
    tile_regs_commit();
    tile_regs_wait();
    cb_pop_front(cb_in, 8u);
    cb_reserve_back(cb_dst, 8u);
    for (uint32_t d = 0u; d < 8u; ++d) {
        pack_tile(d, cb_dst);
    }
    cb_push_back(cb_dst, 8u);
    tile_regs_release();

    pack_reconfig_data_format(cb_ref_8x32);
    pack_init(cb_ref_8x32);
}

template <uint32_t KV_MODE, uint32_t PAIR_MODE>
static __attribute__((noinline)) void flash_batch_8x32(
    tt::CBIndex cb_q,
    tt::CBIndex cb_k,
    tt::CBIndex cb_v,
    tt::CBIndex cb_k_sc,
    tt::CBIndex cb_v_sc,
    tt::CBIndex cb_p,
    tt::CBIndex cb_o,
    tt::CBIndex cb_m,
    tt::CBIndex cb_l,
    tt::CBIndex cb_alpha,
    tt::CBIndex cb_o_loc,
    uint32_t n_blk,
    uint32_t r_lo,
    uint32_t r_hi,
    uint32_t mask_mode,
    const uint32_t* row_masks,
    uint32_t rem_past,
    uint32_t first_blk
) {
    const uint32_t kv_tiles = n_blk << 3;
    cb_wait_front(cb_k, kv_tiles);
    if constexpr (KV_MODE == 3u) {
        cb_wait_front(cb_k_sc, n_blk);
    }

    for (uint32_t r = r_lo; r < r_hi; ++r) {
        const uint32_t q_base = r << 3;
        const uint32_t mval = (mask_mode == 1u)
            ? rem_past
            : ((mask_mode == 2u)
                ? ((PAIR_MODE == 2u)
                    ? ((KV_MODE == 3u) ? (r - r_lo) : ((r_lo << 8) | r))
                    : ((PAIR_MODE == 1u)
                        ? ((KV_MODE == 3u) ? (r & 1u) : r)
                        : row_masks[r]))
                : 0u);

        reconfig_full_operand(cb_k, cb_q);
        matmul_init(cb_q, cb_k, 1u);
        tile_regs_acquire();
        for (uint32_t j = 0u; j < n_blk; ++j) {
            const uint32_t kb = j << 3;
            for (uint32_t d = 0u; d < 8u; ++d) {
                matmul_tiles(cb_q, cb_k, q_base + d, kb + d, j);
            }
        }
        if constexpr (KV_MODE == 3u) {
            MATH((gdw_scale_only_8x32(n_blk)));
        } else {
            MATH((gdw_weigh_block_8x32<PAIR_MODE>(n_blk, 1u, mask_mode, mval)));
        }
        tile_regs_commit();
        tile_regs_wait();
        cb_reserve_back(cb_p, 4u);
        for (uint32_t j = 0u; j < n_blk; ++j) {
            pack_tile<true>(j, cb_p, j);
        }
        cb_push_back(cb_p, 4u);
        if constexpr (KV_MODE != 3u) {
            if (first_blk != 0u) {
                cb_reserve_back(cb_m, 1u);
                cb_reserve_back(cb_l, 1u);
                pack_tile(4u, cb_m);
                pack_tile(5u, cb_l);
                cb_push_back(cb_m, 1u);
                cb_push_back(cb_l, 1u);
            } else {
                cb_reserve_back(cb_alpha, 2u);
                pack_tile(4u, cb_alpha);
                pack_tile(5u, cb_alpha);
                cb_push_back(cb_alpha, 2u);
            }
        }
        tile_regs_release();

        if constexpr (KV_MODE == 3u) {
            cb_wait_front(cb_p, 4u);
            reconfig_full_operand(cb_p, cb_k_sc);
            mul_init(cb_p, cb_k_sc);
            tile_regs_acquire();
            for (uint32_t j = 0u; j < n_blk; ++j) {
                mul_tiles(cb_p, cb_k_sc, j, j, j);
            }
            MATH((gdw_weigh_block_8x32<PAIR_MODE>(n_blk, 0u, mask_mode, mval)));
            tile_regs_commit();
            tile_regs_wait();
            cb_pop_front(cb_p, 4u);
            cb_reserve_back(cb_p, 4u);
            for (uint32_t j = 0u; j < n_blk; ++j) {
                pack_tile<true>(j, cb_p, j);
            }
            cb_push_back(cb_p, 4u);
            if (first_blk != 0u) {
                cb_reserve_back(cb_m, 1u);
                cb_reserve_back(cb_l, 1u);
                pack_tile(4u, cb_m);
                pack_tile(5u, cb_l);
                cb_push_back(cb_m, 1u);
                cb_push_back(cb_l, 1u);
            } else {
                cb_reserve_back(cb_alpha, 2u);
                pack_tile(4u, cb_alpha);
                pack_tile(5u, cb_alpha);
                cb_push_back(cb_alpha, 2u);
            }
            tile_regs_release();

            if (r == r_lo) {
                cb_wait_front(cb_v, kv_tiles);
                cb_wait_front(cb_v_sc, n_blk);
            }

            cb_wait_front(cb_p, 4u);
            reconfig_full_operand(cb_p, cb_v_sc);
            mul_init(cb_p, cb_v_sc);
            tile_regs_acquire();
            for (uint32_t j = 0u; j < n_blk; ++j) {
                mul_tiles(cb_p, cb_v_sc, j, j, j);
            }
            tile_regs_commit();
            tile_regs_wait();
            cb_pop_front(cb_p, 4u);
            cb_reserve_back(cb_p, 4u);
            for (uint32_t j = 0u; j < n_blk; ++j) {
                pack_tile<true>(j, cb_p, j);
            }
            cb_push_back(cb_p, 4u);
            tile_regs_release();
        } else if (r == r_lo) {
            cb_wait_front(cb_v, kv_tiles);
        }

        if (first_blk == 0u) {
            cb_wait_front(cb_m, 1u);
            cb_wait_front(cb_l, 1u);
            cb_wait_front(cb_alpha, 2u);
            reconfig_full_operand_srca(cb_m);
            copy_init(cb_m);
            tile_regs_acquire();
            copy_tile(cb_m, 0u, 0u);
            copy_tile(cb_l, 0u, 1u);
            copy_tile(cb_alpha, 0u, 2u);
            copy_tile(cb_alpha, 1u, 3u);
            MATH((gdw_merge_ml_8x32()));
            tile_regs_commit();
            tile_regs_wait();
            cb_pop_front(cb_m, 1u);
            cb_pop_front(cb_l, 1u);
            cb_pop_front(cb_alpha, 2u);
            cb_reserve_back(cb_m, 1u);
            cb_reserve_back(cb_l, 1u);
            cb_reserve_back(cb_alpha, 2u);
            pack_tile(0u, cb_m);
            pack_tile(1u, cb_l);
            pack_tile(2u, cb_alpha);
            pack_tile(3u, cb_alpha);
            cb_push_back(cb_m, 1u);
            cb_push_back(cb_l, 1u);
            cb_push_back(cb_alpha, 2u);
            tile_regs_release();
        }

        cb_wait_front(cb_p, 4u);
        reconfig_full_operand(cb_v, cb_p);
        matmul_init(cb_p, cb_v, 0u);
        tile_regs_acquire();
        for (uint32_t j = 0u; j < n_blk; ++j) {
            const uint32_t vb = j << 3;
            for (uint32_t d = 0u; d < 8u; ++d) {
                matmul_tiles(cb_p, cb_v, j, vb + d, d);
            }
        }
        tile_regs_commit();
        tile_regs_wait();
        cb_pop_front(cb_p, 4u);
        if (first_blk != 0u) {
            cb_reserve_back(cb_o, 8u);
            for (uint32_t d = 0u; d < 8u; ++d) {
                pack_tile(d, cb_o);
            }
            cb_push_back(cb_o, 8u);
            tile_regs_release();
        } else {
            cb_reserve_back(cb_o_loc, 8u);
            for (uint32_t d = 0u; d < 8u; ++d) {
                pack_tile(d, cb_o_loc);
            }
            cb_push_back(cb_o_loc, 8u);
            tile_regs_release();

            cb_wait_front(cb_o, 8u);
            cb_wait_front(cb_o_loc, 8u);
            cb_wait_front(cb_alpha, 2u);
            reconfig_full_operand(cb_o, cb_alpha);
            mul_init(cb_o, cb_alpha);
            cb_reserve_back(cb_o, 8u);
            for (uint32_t half = 0u; half < 2u; ++half) {
                const uint32_t base = half << 2;
                tile_regs_acquire();
                for (uint32_t d = 0u; d < 4u; ++d) {
                    mul_tiles(cb_o, cb_alpha, base + d, 0u, d);
                    mul_tiles(cb_o_loc, cb_alpha, base + d, 1u, 4u + d);
                }
                MATH((gdw_add_pairs4_8x32()));
                tile_regs_commit();
                tile_regs_wait();
                for (uint32_t d = 0u; d < 4u; ++d) {
                    pack_tile<true>(d, cb_o, base + d);
                }
                tile_regs_release();
            }
            cb_pop_front(cb_o, 8u);
            cb_pop_front(cb_o_loc, 8u);
            cb_pop_front(cb_alpha, 2u);
            cb_push_back(cb_o, 8u);
        }
    }

    cb_pop_front(cb_k, kv_tiles);
    cb_pop_front(cb_v, kv_tiles);
    if constexpr (KV_MODE == 3u) {
        cb_pop_front(cb_k_sc, n_blk);
        cb_pop_front(cb_v_sc, n_blk);
    }
}

static __attribute__((noinline)) void emit_partial_to_writer(
    tt::CBIndex cb_o,
    tt::CBIndex cb_m,
    tt::CBIndex cb_l,
    tt::CBIndex cb_out_o,
    tt::CBIndex cb_out_ml
) {
    cb_wait_front(cb_o, 8u);
    cb_wait_front(cb_m, 1u);
    cb_wait_front(cb_l, 1u);

    reconfig_full_operand_srca(cb_o);
    copy_init(cb_o);
    tile_regs_acquire();
    for (uint32_t d = 0u; d < 8u; ++d) {
        copy_tile(cb_o, d, d);
    }
    tile_regs_commit();
    tile_regs_wait();
    cb_pop_front(cb_o, 8u);
    cb_reserve_back(cb_out_o, 8u);
    for (uint32_t d = 0u; d < 8u; ++d) {
        pack_tile(d, cb_out_o);
    }
    cb_push_back(cb_out_o, 8u);
    tile_regs_release();

    reconfig_full_operand_srca(cb_m);
    copy_init(cb_m);
    tile_regs_acquire();
    copy_tile(cb_m, 0u, 0u);
    copy_tile(cb_l, 0u, 1u);
    tile_regs_commit();
    tile_regs_wait();
    cb_pop_front(cb_m, 1u);
    cb_pop_front(cb_l, 1u);
    cb_reserve_back(cb_out_ml, 2u);
    pack_tile(0u, cb_out_ml);
    pack_tile(1u, cb_out_ml);
    cb_push_back(cb_out_ml, 2u);
    tile_regs_release();
}

}

void kernel_main() {
    constexpr uint32_t KV_MODE = get_compile_time_arg_val(0);
    constexpr uint32_t S_HALF = get_compile_time_arg_val(1);
    constexpr uint32_t PAIR_MODE = get_compile_time_arg_val(3);
    (void)S_HALF;

    const uint32_t sync_l1_addr = get_common_arg_val<uint32_t>(0);
    const uint32_t gx = get_common_arg_val<uint32_t>(1);
    const uint32_t half_y = get_common_arg_val<uint32_t>(2);
    const uint32_t lx = get_absolute_logical_x();
    const uint32_t ly = get_absolute_logical_y();
    const uint32_t kh = ly / half_y;
    if (kh >= 2u) {
        return;
    }
    const uint32_t s = (ly - kh * half_y) * gx + lx;

    volatile uint32_t* sp = reinterpret_cast<volatile uint32_t*>(sync_l1_addr);
    uint32_t v;
    do {
        asm volatile("fence" ::: "memory");
        v = sp[0];
    } while (v == 0u);
    asm volatile("fence" ::: "memory");
    const uint32_t m_tokens = sp[1];
    const uint32_t is_multi_seq = (PAIR_MODE != 0u) ? 1u : sp[2];
    const uint32_t n_units = (PAIR_MODE == 2u) ? sp[2] : ((PAIR_MODE == 1u) ? (m_tokens >> 1) : m_tokens);
    const uint32_t my_any_work = sp[4];
    const uint32_t my_blks = sp[5];
    const uint32_t my_rem = sp[6];
    const uint32_t sp7 = sp[7];
    const uint32_t single_n_act = sp7;
    const uint32_t my_r = sp7 >> 16;
    const uint32_t my_sub = sp7 & 0xFFFFu;
    uint32_t row_masks[8];
    uint32_t row_n_act[16];
    uint32_t unit_off[16];
    uint32_t unit_k[16];
    uint32_t row_unit[32];
    if constexpr (PAIR_MODE == 0u) {
        for (uint32_t r = 0u; r < m_tokens; ++r) {
            row_masks[r] = sp[8u + r];
        }
    } else if constexpr (PAIR_MODE == 2u) {
        for (uint32_t u = 0u; u < n_units; ++u) {
            uint32_t pk = (u < 8u) ? sp[8u + u] : sp[33u + (u - 8u)];
            unit_off[u] = (pk >> 8) & 0xFFu;
            unit_k[u] = pk & 0xFFu;
            for (uint32_t st = 0u; st < unit_k[u]; ++st) {
                uint32_t rr = unit_off[u] + st;
                if (rr < 32u) {
                    row_unit[rr] = u;
                }
            }
        }
    } else {
        for (uint32_t u = 0u; u < n_units; ++u) {
            unit_off[u] = u << 1;
            unit_k[u] = 2u;
        }
    }
    if (is_multi_seq != 0u) {
        for (uint32_t r = 0u; r < n_units; ++r) {
            row_n_act[r] = (r < 8u) ? sp[20u + r] : sp[49u + (r - 8u)];
        }
    }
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

    constexpr tt::CBIndex cb_q = tt::CBIndex::c_0;
    constexpr tt::CBIndex cb_k_blk = tt::CBIndex::c_1;
    constexpr tt::CBIndex cb_v_blk = tt::CBIndex::c_2;
    constexpr tt::CBIndex cb_prep_x = tt::CBIndex::c_3;
    constexpr tt::CBIndex cb_prep_w = tt::CBIndex::c_4;
    constexpr tt::CBIndex cb_cs = tt::CBIndex::c_5;
    constexpr tt::CBIndex cb_fwht = tt::CBIndex::c_6;
    constexpr tt::CBIndex cb_k_sc = tt::CBIndex::c_7;
    constexpr tt::CBIndex cb_v_sc = tt::CBIndex::c_8;
    constexpr tt::CBIndex cb_prep_32 = tt::CBIndex::c_9;
    constexpr tt::CBIndex cb_gate = tt::CBIndex::c_15;
    constexpr tt::CBIndex cb_out_o = tt::CBIndex::c_18;
    constexpr tt::CBIndex cb_out_ml = tt::CBIndex::c_19;
    constexpr tt::CBIndex cb_prep_out = tt::CBIndex::c_20;
    constexpr tt::CBIndex cb_kv_out = tt::CBIndex::c_21;
    constexpr tt::CBIndex cb_sc_out = tt::CBIndex::c_22;
    constexpr tt::CBIndex cb_red_o = tt::CBIndex::c_23;
    constexpr tt::CBIndex cb_p = tt::CBIndex::c_24;
    constexpr tt::CBIndex cb_o = tt::CBIndex::c_25;
    constexpr tt::CBIndex cb_m = tt::CBIndex::c_26;
    constexpr tt::CBIndex cb_l = tt::CBIndex::c_27;
    constexpr tt::CBIndex cb_alpha = tt::CBIndex::c_28;
    constexpr tt::CBIndex cb_o_loc = tt::CBIndex::c_29;
    constexpr tt::CBIndex cb_tmp_8 = tt::CBIndex::c_30;
    constexpr tt::CBIndex cb_red_w = tt::CBIndex::c_31;

    compute_kernel_hw_startup<SrcOrder::Reverse>(cb_q, cb_k_blk, cb_p);

    if constexpr (KV_MODE != 0u) {
        if (s < 10u) {
            cb_wait_front(cb_fwht, 2u);
        }
    }

    const uint32_t n_prep_chunks = (PAIR_MODE != 0u) ? ((m_tokens + 7u) >> 3) : 1u;
    if (s < 8u) {
        for (uint32_t ck = 0u; ck < n_prep_chunks; ++ck) {
            if constexpr (KV_MODE == 0u) {
                rmsnorm_rope_8x32(cb_prep_x, cb_prep_w, cb_cs, cb_o_loc, cb_tmp_8, cb_prep_out);
            } else {
                rmsnorm_rope_8x32(cb_prep_x, cb_prep_w, cb_cs, cb_o, cb_tmp_8, cb_o_loc);
                fwht_rotate_8x32(cb_o_loc, cb_fwht, 0u, cb_prep_out);
            }
        }
    } else if (s == 8u) {
        for (uint32_t ck = 0u; ck < n_prep_chunks; ++ck) {
            rmsnorm_rope_8x32(cb_prep_x, cb_prep_w, cb_cs, cb_o_loc, cb_tmp_8, cb_prep_out);
        }
        if constexpr (KV_MODE == 4u) {
            fwht_kv_32x32_bfp4(cb_prep_32, cb_fwht, cb_kv_out, cb_p);
        } else if constexpr (KV_MODE == 3u) {
            fwht_kv_32x32_tq3(cb_prep_32, cb_fwht, cb_kv_out, cb_sc_out, cb_p);
        }
    } else if (s == 9u) {
        if constexpr (KV_MODE == 4u) {
            fwht_kv_32x32_bfp4(cb_prep_32, cb_fwht, cb_kv_out, cb_p);
        } else if constexpr (KV_MODE == 3u) {
            fwht_kv_32x32_tq3(cb_prep_32, cb_fwht, cb_kv_out, cb_sc_out, cb_p);
        }
    }

    cb_wait_front(cb_q, m_tokens << 3);

    constexpr uint32_t kv_batch_cap = (KV_MODE == 4u) ? 4u : 2u;
    constexpr uint32_t kv_cb_blks = (KV_MODE == 4u) ? 8u : 4u;
    uint32_t cb_kv_used = 0u;
    if (my_any_work != 0u) {
        if constexpr (PAIR_MODE == 0u) {
            if (is_multi_seq == 0u) {
                uint32_t first_blk = 1u;
                if (s == 0u) {
                    if (my_rem != 0u) {
                        flash_batch_8x32<KV_MODE, PAIR_MODE>(cb_q, cb_k_blk, cb_v_blk, cb_k_sc, cb_v_sc, cb_p, cb_o, cb_m, cb_l, cb_alpha, cb_o_loc, 1u, 0u, m_tokens, 1u, row_masks, my_rem, first_blk);
                        cb_kv_used = (cb_kv_used + 1u) & (kv_cb_blks - 1u);
                        first_blk = 0u;
                    }
                    flash_batch_8x32<KV_MODE, PAIR_MODE>(cb_q, cb_k_blk, cb_v_blk, cb_k_sc, cb_v_sc, cb_p, cb_o, cb_m, cb_l, cb_alpha, cb_o_loc, 1u, 0u, m_tokens, 2u, row_masks, 0u, first_blk);
                    cb_kv_used = (cb_kv_used + 1u) & (kv_cb_blks - 1u);
                    first_blk = 0u;
                }
                uint32_t rem_b = my_blks;
                while (rem_b > 0u) {
                    uint32_t cur = (rem_b > kv_batch_cap) ? kv_batch_cap : rem_b;
                    uint32_t rem_wrap = kv_cb_blks - cb_kv_used;
                    if (cur > rem_wrap) {
                        cur = rem_wrap;
                    }
                    flash_batch_8x32<KV_MODE, PAIR_MODE>(cb_q, cb_k_blk, cb_v_blk, cb_k_sc, cb_v_sc, cb_p, cb_o, cb_m, cb_l, cb_alpha, cb_o_loc, cur, 0u, m_tokens, 0u, row_masks, 0u, first_blk);
                    cb_kv_used = (cb_kv_used + cur) & (kv_cb_blks - 1u);
                    first_blk = 0u;
                    rem_b -= cur;
                }
                for (uint32_t r = 0u; r < m_tokens; ++r) {
                    emit_partial_to_writer(cb_o, cb_m, cb_l, cb_out_o, cb_out_ml);
                }
            }
        }
        if (is_multi_seq != 0u) {
            const uint32_t r_lo = (PAIR_MODE == 2u) ? unit_off[my_r] : ((PAIR_MODE == 1u) ? (my_r << 1) : my_r);
            const uint32_t r_hi = r_lo + ((PAIR_MODE == 2u) ? unit_k[my_r] : ((PAIR_MODE == 1u) ? 2u : 1u));
            uint32_t first_blk = 1u;
            if (my_sub == 0u) {
                if (my_rem != 0u) {
                    flash_batch_8x32<KV_MODE, PAIR_MODE>(cb_q, cb_k_blk, cb_v_blk, cb_k_sc, cb_v_sc, cb_p, cb_o, cb_m, cb_l, cb_alpha, cb_o_loc, 1u, r_lo, r_hi, 1u, row_masks, my_rem, first_blk);
                    cb_kv_used = (cb_kv_used + 1u) & (kv_cb_blks - 1u);
                    first_blk = 0u;
                }
                flash_batch_8x32<KV_MODE, PAIR_MODE>(cb_q, cb_k_blk, cb_v_blk, cb_k_sc, cb_v_sc, cb_p, cb_o, cb_m, cb_l, cb_alpha, cb_o_loc, 1u, r_lo, r_hi, 2u, row_masks, 0u, first_blk);
                cb_kv_used = (cb_kv_used + 1u) & (kv_cb_blks - 1u);
                first_blk = 0u;
            }
            uint32_t rem_b = my_blks;
            while (rem_b > 0u) {
                uint32_t cur = (rem_b > kv_batch_cap) ? kv_batch_cap : rem_b;
                uint32_t rem_wrap = kv_cb_blks - cb_kv_used;
                if (cur > rem_wrap) {
                    cur = rem_wrap;
                }
                flash_batch_8x32<KV_MODE, PAIR_MODE>(cb_q, cb_k_blk, cb_v_blk, cb_k_sc, cb_v_sc, cb_p, cb_o, cb_m, cb_l, cb_alpha, cb_o_loc, cur, r_lo, r_hi, 0u, row_masks, 0u, first_blk);
                cb_kv_used = (cb_kv_used + cur) & (kv_cb_blks - 1u);
                first_blk = 0u;
                rem_b -= cur;
            }
            for (uint32_t r = r_lo; r < r_hi; ++r) {
                emit_partial_to_writer(cb_o, cb_m, cb_l, cb_out_o, cb_out_ml);
            }
        }
    }

    cb_pop_front(cb_q, m_tokens << 3);

    if (s < 8u) {
        uint32_t max_n_act = (is_multi_seq == 0u) ? single_n_act : 1u;
        if (is_multi_seq != 0u) {
            for (uint32_t r = 0u; r < n_units; ++r) {
                if (row_n_act[r] > max_n_act) {
                    max_n_act = row_n_act[r];
                }
            }
        }
        const uint32_t red_stride = (max_n_act <= 1u) ? 1u : ((max_n_act <= 2u) ? 2u : ((max_n_act <= 4u) ? 4u : 8u));
        cb_wait_front(cb_gate, m_tokens);
        for (uint32_t r = 0u; r < m_tokens; ++r) {
            const uint32_t n_act = (is_multi_seq == 0u) ? single_n_act : row_n_act[(PAIR_MODE == 2u) ? row_unit[r] : ((PAIR_MODE == 1u) ? (r >> 1) : r)];
            if (n_act == 1u) {
                cb_wait_front(cb_red_o, red_stride);
                cb_wait_front(cb_red_w, 1u);
                if constexpr (KV_MODE == 0u) {
                    reconfig_full_operand_srca(cb_red_o);
                    copy_init(cb_red_o);
                    tile_regs_acquire();
                    copy_tile(cb_red_o, 0u, 0u);
                    copy_tile(cb_red_w, 0u, 1u);
                    copy_tile(cb_gate, r, 2u);
                    MATH((gdw_invl_scale_dst0_8x32<true>()));
                    tile_regs_commit();
                    tile_regs_wait();
                    cb_pop_front(cb_red_o, red_stride);
                    cb_pop_front(cb_red_w, 1u);
                    cb_reserve_back(cb_out_o, 1u);
                    pack_tile(0u, cb_out_o);
                    cb_push_back(cb_out_o, 1u);
                    tile_regs_release();
                    continue;
                } else {
                    reconfig_full_operand_srca(cb_red_o);
                    copy_init(cb_red_o);
                    tile_regs_acquire();
                    copy_tile(cb_red_o, 0u, 0u);
                    copy_tile(cb_red_w, 0u, 1u);
                    MATH((gdw_invl_scale_dst0_8x32<false>()));
                    tile_regs_commit();
                    tile_regs_wait();
                    cb_pop_front(cb_red_o, red_stride);
                    cb_pop_front(cb_red_w, 1u);
                    cb_reserve_back(cb_tmp_8, 1u);
                    pack_tile(0u, cb_tmp_8);
                    cb_push_back(cb_tmp_8, 1u);
                    tile_regs_release();
                }
            } else {
                cb_wait_front(cb_red_w, 1u);
                reconfig_full_operand_srca(cb_red_w);
                copy_init(cb_red_w);
                tile_regs_acquire();
                copy_tile(cb_red_w, 0u, 0u);
                MATH((gdw_red_weights_8x32(n_act)));
                tile_regs_commit();
                tile_regs_wait();
                cb_pop_front(cb_red_w, 1u);
                cb_reserve_back(cb_o_loc, red_stride);
                for (uint32_t j = 0u; j < n_act; ++j) {
                    pack_tile<true>(j, cb_o_loc, j);
                }
                cb_push_back(cb_o_loc, red_stride);
                tile_regs_release();

                cb_wait_front(cb_red_o, red_stride);
                cb_wait_front(cb_o_loc, red_stride);
                reconfig_full_operand(cb_red_o, cb_o_loc);
                mul_init(cb_red_o, cb_o_loc);
                tile_regs_acquire();
                for (uint32_t j = 0u; j < n_act; ++j) {
                    mul_tiles(cb_red_o, cb_o_loc, j, j, j);
                }
                MATH((gdw_sum_tiles_8x32(n_act)));
                tile_regs_commit();
                tile_regs_wait();
                cb_pop_front(cb_red_o, red_stride);
                cb_pop_front(cb_o_loc, red_stride);
                cb_reserve_back(cb_tmp_8, 1u);
                pack_tile(0u, cb_tmp_8);
                cb_push_back(cb_tmp_8, 1u);
                tile_regs_release();
            }

            cb_wait_front(cb_tmp_8, 1u);
            if constexpr (KV_MODE != 0u) {
                reconfig_full_operand(cb_fwht, cb_tmp_8);
                matmul_init(cb_tmp_8, cb_fwht, 0u);
                tile_regs_acquire();
                matmul_tiles(cb_tmp_8, cb_fwht, 0u, 1u, 0u);
                UNPACK((ckernel::unpacker::wait_for_idle()));
                reconfig_full_operand_srca(cb_gate);
                copy_init(cb_gate);
                copy_tile(cb_gate, r, 1u);
            } else {
                reconfig_full_operand_srca(cb_tmp_8);
                copy_init(cb_tmp_8);
                tile_regs_acquire();
                copy_tile(cb_tmp_8, 0u, 0u);
                copy_tile(cb_gate, r, 1u);
            }
            MATH((gdw_sigmoid_mul_dst01_8x32()));
            tile_regs_commit();
            tile_regs_wait();
            cb_pop_front(cb_tmp_8, 1u);
            cb_reserve_back(cb_out_o, 1u);
            pack_tile(0u, cb_out_o);
            cb_push_back(cb_out_o, 1u);
            tile_regs_release();
        }
        cb_pop_front(cb_gate, m_tokens);
    }

    if constexpr (KV_MODE != 0u) {
        if (s < 10u) {
            cb_pop_front(cb_fwht, 2u);
        }
    }
}
