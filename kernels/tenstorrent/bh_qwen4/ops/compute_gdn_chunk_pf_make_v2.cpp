#include <cstdint>
#include "api/compute/compute_kernel_api.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/common.h"
#include "api/compute/reconfig_data_format.h"
#include "api/compute/tile_move_copy.h"
#include "api/compute/matmul.h"
#include "api/compute/transpose.h"
#include "api/compute/eltwise_binary.h"
#include "api/compute/bcast.h"
#include "api/compute/eltwise_unary/rsqrt.h"
#include "api/compute/pack.h"
#include "api/compute/triangle_solve.h"

namespace {

constexpr tt::CBIndex CB_RAW = tt::CBIndex::c_0;
constexpr tt::CBIndex CB_PREV_CS = tt::CBIndex::c_2;
constexpr tt::CBIndex CB_CW_ROW0 = tt::CBIndex::c_3;
constexpr tt::CBIndex CB_SCR4 = tt::CBIndex::c_4;
constexpr tt::CBIndex CB_SCAL = tt::CBIndex::c_5;
constexpr tt::CBIndex CB_SHIFT = tt::CBIndex::c_6;
constexpr tt::CBIndex CB_ONES = tt::CBIndex::c_7;
constexpr tt::CBIndex CB_GAM_IN = tt::CBIndex::c_10;
constexpr tt::CBIndex CB_Z_IN = tt::CBIndex::c_12;
constexpr tt::CBIndex CB_SN = tt::CBIndex::c_13;
constexpr tt::CBIndex CB_PKT = tt::CBIndex::c_16;
constexpr tt::CBIndex CB_TAP4 = tt::CBIndex::c_17;
constexpr tt::CBIndex CB_Q_N = tt::CBIndex::c_19;
constexpr tt::CBIndex CB_K_N = tt::CBIndex::c_20;
constexpr tt::CBIndex CB_V_N = tt::CBIndex::c_21;
constexpr tt::CBIndex CB_MAT4 = tt::CBIndex::c_22;
constexpr tt::CBIndex CB_TMP4 = tt::CBIndex::c_23;
constexpr tt::CBIndex CB_QK_KK = tt::CBIndex::c_24;
constexpr tt::CBIndex CB_HL = tt::CBIndex::c_25;
constexpr tt::CBIndex CB_T_CUR = tt::CBIndex::c_26;
constexpr tt::CBIndex CB_T_TMP = tt::CBIndex::c_27;
constexpr tt::CBIndex CB_T_UPD = tt::CBIndex::c_28;
constexpr tt::CBIndex CB_GAM_READY = tt::CBIndex::c_29;

constexpr uint32_t PKT_M = 0u;
constexpr uint32_t PKT_N = 4u;
constexpr uint32_t PKT_WT = 8u;
constexpr uint32_t PKT_Z = 12u;
constexpr uint32_t PKT_Y = 16u;
constexpr uint32_t PKT_G = 20u;
constexpr uint32_t PKT_TILES = 24u;

#ifdef TRISC_MATH
constexpr uint32_t SFP_F32 = sfpi::SFPLOAD_MOD0_FMT_FP32;
constexpr uint32_t SFP_ZERO = p_sfpu::LCONST_0;
constexpr uint32_t SFP_ONE = p_sfpu::LCONST_1;

constexpr uint32_t sfp_at(uint32_t right, uint32_t g, uint32_t odd) {
    return 16u * (g >> 2) + 8u * right + 2u * (g & 3u) + odd;
}
constexpr uint32_t sfp_at(uint32_t g, uint32_t k) {
    return sfp_at(k >> 1, g, k & 1u);
}
constexpr uint32_t sfp_row(uint32_t i) {
    return i << 1;
}

sfpi_inline sfpi::vFloat f32_load(uint32_t tile, uint32_t i) {
    return sfpi::dst_reg[(tile << 5) + i].mode<sfpi::DataLayout::F32>();
}

sfpi_inline void f32_store(uint32_t tile, uint32_t i, sfpi::vFloat x) {
    sfpi::dst_reg[(tile << 5) + i].mode<sfpi::DataLayout::F32>() = x;
}

sfpi_inline sfpi::vFloat vec_across(sfpi::vFloat x) {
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

sfpi_inline sfpi::vFloat vec_inverse_root(sfpi::vFloat x) {
    sfpi::vFloat y = sfpi::as<sfpi::vFloat>(sfpi::vInt(0x5f1110a0) - sfpi::as<sfpi::vInt>(sfpi::as<sfpi::vUInt>(x) >> 1));
    sfpi::vFloat c = x * y;
    c = c * -y;
    y = y * (2.2825186f + c * (2.2533049f + c));
    c = x * y;
    c = 1.0f - c * y;
    return y * (c * 0.5f) + y;
}

sfpi_inline sfpi::vFloat fast_exp_neg(sfpi::vFloat x) {
    sfpi::vFloat z = x * 1.442695041f;
    v_if (z < -125.0f) {
        z = -125.0f;
    }
    v_endif;
    v_if (z > 0.0f) {
        z = 0.0f;
    }
    v_endif;
    const sfpi::vFloat zp = z + 12582912.0f;
    const sfpi::vFloat z_round = zp - 12582912.0f;
    const sfpi::vInt n = sfpi::as<sfpi::vInt>(zp) - sfpi::vInt(0x4B400000);
    const sfpi::vFloat f = z - z_round;
    const sfpi::vFloat p = ((f * 0.055023193359375f + 0.2421875f) * f + 0.693359375f) * f + 1.0f;
    return sfpi::as<sfpi::vFloat>(sfpi::as<sfpi::vInt>(p) + (n << 23));
}

template <uint32_t IDX, uint32_t BITS>
inline void sfp_set_const() {
    TTI_SFPLOADI(0, sfpi::SFPLOADI_MOD0_FLOATA, BITS);
    TTI_SFPCONFIG(0, IDX, 0);
}

inline void sfp_restore_const() {
    TTI_SFPLOADI(0, sfpi::SFPLOADI_MOD0_FLOATB, 0xbf80);
    TTI_SFPCONFIG(0, 11, 0);
}

inline void sfp_prep_addr_mods() {
    ckernel::addr_mod_t{.srca = {.incr = 0}, .srcb = {.incr = 0}, .dest = {.incr = 0}}.set(ckernel::ADDR_MOD_3);
    ckernel::addr_mod_t{.srca = {.incr = 0}, .srcb = {.incr = 0}, .dest = {.incr = 0}}.set(ckernel::ADDR_MOD_7);
}

inline void fast_sigmoid2_4_q4() {
    sfp_prep_addr_mods();
    _llk_math_eltwise_sfpu_start_(0);
    sfp_set_const<11, 0x264b>();
    sfp_set_const<12, 0x3293>();
    sfp_set_const<13, 0x3ace>();
    sfp_set_const<14, 0x37a0>();
    TTI_SFPLOADI(6, sfpi::SFPLOADI_MOD0_FLOATA, 0x1b37);
    TTI_SFPLOADI(7, sfpi::SFPLOADI_MOD0_FLOATB, 0x4000);
    TTI_REPLAY(0, 29, 1, 1);
    TTI_SFPLOAD(0, SFP_F32, ckernel::ADDR_MOD_7, 0);
    TTI_SFPLOAD(1, SFP_F32, ckernel::ADDR_MOD_7, 2);
    TTI_SFPABS(0, 0, 0, 1);
    TTI_SFPABS(0, 1, 1, 1);
    TTI_SFPMAD(6, 1, 11, 3, 0);
    TTI_SFPMAD(6, 0, 11, 2, 0);
    TTI_SFPMAD(3, 1, 12, 3, 0);
    TTI_SFPMAD(2, 0, 12, 2, 0);
    TTI_SFPMAD(3, 1, 13, 3, 0);
    TTI_SFPMAD(2, 0, 13, 2, 0);
    TTI_SFPMUL(3, 3, SFP_ZERO, 3, 0);
    TTI_SFPMUL(2, 2, SFP_ZERO, 2, 0);
    TTI_SFPMAD(3, 3, 14, 3, 0);
    TTI_SFPMAD(2, 2, 14, 2, 0);
    TTI_SFPARECIP(0, 3, 5, 0);
    TTI_SFPARECIP(0, 2, 4, 0);
    TTI_SFPMAD(3, 5, 7, 3, 1);
    TTI_SFPMAD(2, 4, 7, 2, 1);
    TTI_SFPMAD(3, 5, SFP_ONE, 5, 1);
    TTI_SFPMAD(2, 4, SFP_ONE, 4, 1);
    TTI_SFPLOAD(2, SFP_F32, ckernel::ADDR_MOD_7, 0);
    TTI_SFPLOAD(3, SFP_F32, ckernel::ADDR_MOD_7, 2);
    TTI_SFPSETSGN(0, 4, 2, 0);
    TTI_SFPSETSGN(0, 5, 3, 0);
    TTI_SFPMAD(SFP_ONE, 2, SFP_ONE, 2, 0);
    TTI_SFPMAD(SFP_ONE, 3, SFP_ONE, 3, 0);
    TTI_SFPSTORE(2, SFP_F32, ckernel::ADDR_MOD_7, 0);
    TTI_SFPSTORE(3, SFP_F32, ckernel::ADDR_MOD_7, 2);
    sfpi::dst_reg += 2;
    for (uint32_t i = 1u; i < 64u; ++i) {
        TTI_REPLAY(0, 29, 0, 0);
    }
    TTI_STALLWAIT(p_stall::STALL_MATH, p_stall::WAIT_SFPU);
    sfp_restore_const();
    _llk_math_eltwise_sfpu_done_();
}

template <bool HALF>
inline void fast_silu_q4(uint32_t tiles) {
    sfp_prep_addr_mods();
    _llk_math_eltwise_sfpu_start_(0);
    sfp_set_const<11, 0x264b>();
    sfp_set_const<12, 0x3293>();
    sfp_set_const<13, 0x3ace>();
    sfp_set_const<14, 0x37a0>();
    TTI_SFPLOADI(6, sfpi::SFPLOADI_MOD0_FLOATA, 0x1b37);
    TTI_SFPLOADI(7, sfpi::SFPLOADI_MOD0_FLOATB, 0x4000);
    constexpr uint32_t length = HALF ? 30u : 27u;
    TTI_REPLAY(0, length, 1, 1);
    TTI_SFPLOAD(0, SFP_F32, ckernel::ADDR_MOD_7, sfp_row(0u));
    TTI_SFPLOAD(1, SFP_F32, ckernel::ADDR_MOD_7, sfp_row(1u));
    TTI_SFPABS(0, 0, 0, 1);
    TTI_SFPABS(0, 1, 1, 1);
    TTI_SFPMAD(6, 1, 11, 3, 0);
    TTI_SFPMAD(6, 0, 11, 2, 0);
    TTI_SFPMAD(3, 1, 12, 3, 0);
    TTI_SFPMAD(2, 0, 12, 2, 0);
    TTI_SFPMAD(3, 1, 13, 3, 0);
    TTI_SFPMAD(2, 0, 13, 2, 0);
    TTI_SFPMUL(3, 3, SFP_ZERO, 3, 0);
    TTI_SFPMUL(2, 2, SFP_ZERO, 2, 0);
    TTI_SFPMAD(3, 3, 14, 3, 0);
    TTI_SFPMAD(2, 2, 14, 2, 0);
    TTI_SFPARECIP(0, 3, 5, 0);
    TTI_SFPARECIP(0, 2, 4, 0);
    TTI_SFPMAD(3, 5, 7, 3, 1);
    TTI_SFPMAD(2, 4, 7, 2, 1);
    TTI_SFPMAD(3, 5, SFP_ONE, 5, 1);
    TTI_SFPMAD(2, 4, SFP_ONE, 4, 1);
    TTI_SFPLOAD(2, SFP_F32, ckernel::ADDR_MOD_7, sfp_row(0u));
    TTI_SFPLOAD(3, SFP_F32, ckernel::ADDR_MOD_7, sfp_row(1u));
    TTI_SFPMAD(0, 4, 2, 2, 0);
    TTI_SFPMAD(1, 5, 3, 3, 0);
    if constexpr (HALF) {
        TTI_SFPLOADI(0, sfpi::SFPLOADI_MOD0_FLOATB, 0x3F00);
        TTI_SFPMUL(2, 0, SFP_ZERO, 2, 0);
        TTI_SFPMUL(3, 0, SFP_ZERO, 3, 0);
    }
    TTI_SFPSTORE(2, SFP_F32, ckernel::ADDR_MOD_7, sfp_row(0u));
    TTI_SFPSTORE(3, SFP_F32, ckernel::ADDR_MOD_7, sfp_row(1u));
    sfpi::dst_reg += 2;
    for (uint32_t i = 1u; i < 16u * tiles; ++i) {
        TTI_REPLAY(0, length, 0, 0);
    }
    TTI_STALLWAIT(p_stall::STALL_MATH, p_stall::WAIT_SFPU);
    sfp_restore_const();
    _llk_math_eltwise_sfpu_done_();
}

inline void sfp_set_taps(uint32_t from) {
    TT_SFPLOAD(0, SFP_F32, ckernel::ADDR_MOD_7, from);
    TTI_SFPMOV(0, 0, 1, 0);
    TTI_SFPMOV(0, 0, 2, 0);
    TTI_SFPMOV(0, 0, 3, 0);
    TTI_SFPTRANSP(0, 0, 0, 0);
    TTI_SFPCONFIG(0, 12, 0);
    TTI_SFPMOV(0, 1, 0, 0);
    TTI_SFPCONFIG(0, 13, 0);
    TTI_SFPMOV(0, 2, 0, 0);
    TTI_SFPCONFIG(0, 14, 0);
    TTI_SFPMOV(0, 3, 0, 0);
    TTI_SFPCONFIG(0, 11, 0);
}

template <uint32_t G, uint32_t K>
inline void sfp_filter(uint32_t above) {
    if constexpr (G != 0u) {
        TTI_SFPLOAD(4, SFP_F32, ckernel::ADDR_MOD_7, sfp_row(sfp_at(G - 1u, K)));
    } else {
        TT_SFPLOAD(4, SFP_F32, ckernel::ADDR_MOD_7, above);
    }
    TTI_SFPLOAD(0, SFP_F32, ckernel::ADDR_MOD_7, sfp_row(sfp_at(G, K)));
    TTI_SFPLOAD(1, SFP_F32, ckernel::ADDR_MOD_7, sfp_row(sfp_at(G + 1u, K)));
    TTI_SFPLOAD(2, SFP_F32, ckernel::ADDR_MOD_7, sfp_row(sfp_at(G + 2u, K)));
    TTI_SFPLOAD(3, SFP_F32, ckernel::ADDR_MOD_7, sfp_row(sfp_at(G + 3u, K)));
    TTI_SFPMOV(0, 0, 5, 0);
    TTI_SFPMOV(0, 1, 6, 0);
    TTI_SFPMOV(0, 2, 7, 0);
    TTI_SFPTRANSP(0, 0, 0, 0);
    TTI_SFPMUL(3, 11, SFP_ZERO, 3, 0);
    TTI_SFPMAD(2, 14, 3, 3, 0);
    TTI_SFPMUL(2, 11, SFP_ZERO, 2, 0);
    TTI_SFPMAD(1, 13, 3, 3, 0);
    TTI_SFPMAD(1, 14, 2, 2, 0);
    TTI_SFPMUL(1, 11, SFP_ZERO, 1, 0);
    TTI_SFPMAD(0, 12, 3, 3, 0);
    TTI_SFPMAD(0, 13, 2, 2, 0);
    TTI_SFPMAD(0, 14, 1, 1, 0);
    TTI_SFPMUL(0, 11, SFP_ZERO, 0, 0);
    TTI_SFPMAD(7, 12, 2, 2, 0);
    TTI_SFPMAD(7, 13, 1, 1, 0);
    TTI_SFPMAD(7, 14, 0, 0, 0);
    TTI_SFPMAD(6, 12, 1, 1, 0);
    TTI_SFPMAD(6, 13, 0, 0, 0);
    TTI_SFPMAD(5, 12, 0, 0, 0);
    TTI_SFPTRANSP(0, 0, 0, 0);
    TTI_SFPSTORE(0, SFP_F32, ckernel::ADDR_MOD_7, sfp_row(sfp_at(G, K)));
    TTI_SFPSTORE(1, SFP_F32, ckernel::ADDR_MOD_7, sfp_row(sfp_at(G + 1u, K)));
    TTI_SFPSTORE(2, SFP_F32, ckernel::ADDR_MOD_7, sfp_row(sfp_at(G + 2u, K)));
    TTI_SFPSTORE(3, SFP_F32, ckernel::ADDR_MOD_7, sfp_row(sfp_at(G + 3u, K)));
}

template <uint32_t K>
inline void sfp_filter_cols(uint32_t taps, uint32_t above) {
    sfp_set_taps(sfp_row(taps + sfp_at(0u, K)));
    sfp_filter<4u, K>(0u);
    sfp_filter<0u, K>(sfp_row(above + sfp_at(0u, K)));
}

inline void fast_convolve_2() {
    sfp_prep_addr_mods();
    for (uint32_t t = 0u; t < 2u; ++t) {
        _llk_math_eltwise_sfpu_start_(t);
        const uint32_t taps = 32u * (2u - t) + sfp_at(t, 0u);
        const uint32_t above = taps + 32u;
        sfp_filter_cols<0u>(taps, above);
        sfp_filter_cols<1u>(taps, above);
        sfp_filter_cols<2u>(taps, above);
        sfp_filter_cols<3u>(taps, above);
    }
    TTI_STALLWAIT(p_stall::STALL_MATH, p_stall::WAIT_SFPU);
    sfp_restore_const();
    _llk_math_eltwise_sfpu_done_();
}

inline void fast_unit_length_4(uint32_t scale_bits) {
    sfp_prep_addr_mods();
    const sfpi::vFloat sc = __builtin_bit_cast(float, scale_bits);
    _llk_math_eltwise_sfpu_start_(0);
    for (uint32_t g = 0u; g < 8u; ++g) {
        sfpi::vFloat sum0 = 0.0f;
        sfpi::vFloat sum1 = 0.0f;
#pragma GCC unroll 4
        for (uint32_t t = 0u; t < 4u; ++t) {
            const sfpi::vFloat x0 = f32_load(t, 0u);
            const sfpi::vFloat x1 = f32_load(t, 1u);
            sum0 = x0 * x0 + sum0;
            sum1 = x1 * x1 + sum1;
            const sfpi::vFloat x2 = f32_load(t, 8u);
            const sfpi::vFloat x3 = f32_load(t, 9u);
            sum0 = x2 * x2 + sum0;
            sum1 = x3 * x3 + sum1;
        }
        const sfpi::vFloat inv = vec_inverse_root(vec_across(sum0 + sum1) + 4e-6f) * sc;
#pragma GCC unroll 4
        for (uint32_t t = 0u; t < 4u; ++t) {
            const sfpi::vFloat y0 = f32_load(t, 0u);
            const sfpi::vFloat y1 = f32_load(t, 1u);
            const sfpi::vFloat y2 = f32_load(t, 8u);
            const sfpi::vFloat y3 = f32_load(t, 9u);
            f32_store(t, 0u, y0 * inv);
            f32_store(t, 1u, y1 * inv);
            f32_store(t, 8u, y2 * inv);
            f32_store(t, 9u, y3 * inv);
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

inline void fast_rates_col01() {
    sfp_prep_addr_mods();
    _llk_math_eltwise_sfpu_start_(0);
    for (uint32_t g = 0u; g < 8u; ++g) {
        for (uint32_t odd = 0u; odd < 2u; ++odd) {
            const uint32_t idx = sfp_at(0u, g, odd);
            const sfpi::vFloat x = f32_load(0u, idx) + f32_load(3u, idx);
            sfpi::vFloat ax = x;
            v_if (ax < 0.0f) {
                ax = -ax;
            }
            v_endif;
            const sfpi::vFloat u = fast_exp_neg(-ax);
            sfpi::vFloat sp = u * -0.00853924826f + 0.0440897867f;
            sp = sp * u - 0.107681952f;
            sp = sp * u + 0.177452594f;
            sp = sp * u - 0.244954705f;
            sp = sp * u + 0.332754821f;
            sp = sp * u - 0.499974042f;
            sp = sp * u + 0.999999821f;
            sp = sp * u;
            v_if (x > 0.0f) {
                sp += x;
            }
            v_endif;
            const sfpi::vFloat g_val = sp * f32_load(2u, idx);

            const sfpi::vFloat b = f32_load(1u, idx);
            sfpi::vFloat ab = b;
            v_if (ab < 0.0f) {
                ab = -ab;
            }
            v_endif;
            const sfpi::vFloat eb = fast_exp_neg(-ab);
            const sfpi::vFloat denom = 1.0f + eb;
            sfpi::vFloat inv_d = sfpi::as<sfpi::vFloat>(sfpi::vInt(0x7EF311C3) - sfpi::as<sfpi::vInt>(denom));
            inv_d = inv_d * (2.0f - denom * inv_d);
            inv_d = inv_d * (2.0f - denom * inv_d);
            sfpi::vFloat beta = inv_d;
            v_if (b < 0.0f) {
                beta = eb * inv_d;
            }
            v_endif;

            f32_store(0u, idx, beta);
            f32_store(1u, idx, g_val);
        }
    }
    TTI_STALLWAIT(p_stall::STALL_MATH, p_stall::WAIT_SFPU);
    _llk_math_eltwise_sfpu_done_();
}

static __attribute__((noinline)) void fast_rates_post_one_col(uint32_t odd) {
    const uint32_t row31_idx = sfp_at(0u, 7u, odd);
    TT_SFPLOAD(0, SFP_F32, ckernel::ADDR_MOD_7, sfp_row(row31_idx));
    TTI_SFPMOV(0, 0, 1, 0);
    TTI_SFPMOV(0, 0, 2, 0);
    TTI_SFPMOV(0, 0, 3, 0);
    TTI_SFPTRANSP(0, 0, 0, 0);
    const sfpi::vFloat g31 = sfpi::l_reg[sfpi::LRegs::LReg3];
    for (uint32_t g = 0u; g < 8u; ++g) {
        const uint32_t idx = sfp_at(0u, g, odd);
        const sfpi::vFloat gv = f32_load(0u, idx);
        const sfpi::vFloat bv = f32_load(1u, idx);
        const sfpi::vFloat eg = fast_exp_neg(gv);
        f32_store(1u, idx, eg);
        f32_store(2u, idx, -(bv * eg));
        f32_store(3u, idx, fast_exp_neg(g31 - gv));
    }
}

inline void fast_rates_post_col01() {
    sfp_prep_addr_mods();
    _llk_math_eltwise_sfpu_start_(0);
    fast_rates_post_one_col(0u);
    fast_rates_post_one_col(1u);
    TTI_STALLWAIT(p_stall::STALL_MATH, p_stall::WAIT_SFPU);
    _llk_math_eltwise_sfpu_done_();
}

inline void fast_gamma_pair_with_beta() {
    sfp_prep_addr_mods();
    _llk_math_eltwise_sfpu_start_(0);
    for (uint32_t g = 0u; g < 8u; ++g) {
        sfpi::vFloat b0 = f32_load(2u, sfp_at(0u, g, 0u));
        v_if ((sfpi::vConstTileId & 14) != 0) {
            b0 = 0.0f;
        }
        v_endif;
        const sfpi::vFloat beta = vec_across(b0);
#pragma GCC unroll 4
        for (uint32_t k = 0u; k < 4u; ++k) {
            const uint32_t idx = sfp_at(g, k);
            if ((g >> 2) < (k >> 1)) {
                f32_store(0u, idx, 0.0f);
                f32_store(1u, idx, 0.0f);
            } else if ((g >> 2) > (k >> 1)) {
                const sfpi::vFloat e = fast_exp_neg(f32_load(0u, idx));
                f32_store(0u, idx, e);
                f32_store(1u, idx, e * beta);
            } else {
                const sfpi::vInt ahead = (sfpi::vConstTileId & 14) - (sfpi::vConstTileId >> 4) + (static_cast<int>(k & 1u) - static_cast<int>((g & 3u) << 2));
                sfpi::vFloat x = f32_load(0u, idx);
                v_if (ahead > 0) {
                    x = 0.0f;
                }
                v_endif;
                const sfpi::vFloat e = fast_exp_neg(x);
                sfpi::vFloat e_tril = e;
                v_if (ahead > 0) {
                    e_tril = 0.0f;
                }
                v_endif;
                sfpi::vFloat e_stril = e * beta;
                v_if (ahead >= 0) {
                    e_stril = 0.0f;
                }
                v_endif;
                f32_store(0u, idx, e_tril);
                f32_store(1u, idx, e_stril);
            }
        }
    }
    TTI_STALLWAIT(p_stall::STALL_MATH, p_stall::WAIT_SFPU);
    _llk_math_eltwise_sfpu_done_();
}
#endif

static inline void copy_raw_4(uint32_t raw_off, tt::CBIndex cb_dst) {
    tile_regs_acquire();
    for (uint32_t d = 0u; d < 4u; ++d) {
        copy_tile(CB_RAW, raw_off + d, d);
    }
    tile_regs_commit();
    tile_regs_wait();
    cb_reserve_back(cb_dst, 4u);
    for (uint32_t d = 0u; d < 4u; ++d) {
        pack_tile<true>(d, cb_dst, d);
    }
    cb_push_back(cb_dst, 4u);
    tile_regs_release();
}

template <bool HALF>
static __attribute__((noinline)) void conv_silu_bf16(
    tt::CBIndex cb_in,
    uint32_t pair_off,
    tt::CBIndex cb_out
) {
    cb_wait_front(cb_in, 4u);
    cb_reserve_back(cb_out, 4u);
    for (uint32_t h = 0u; h < 2u; ++h) {
        copy_init(cb_in);
        tile_regs_acquire();
        copy_tile(cb_in, (h << 1) + 0u, 0u);
        copy_tile(cb_in, (h << 1) + 1u, 1u);
        copy_tile(CB_CW_ROW0, pair_off + h, 2u);
        copy_tile(CB_PREV_CS, pair_off + h, 3u);
        MATH((fast_convolve_2()));
        MATH((fast_silu_q4<HALF>(2u)));
        tile_regs_commit();
        tile_regs_wait();
        pack_tile<true>(0u, cb_out, (h << 1) + 0u);
        pack_tile<true>(1u, cb_out, (h << 1) + 1u);
        tile_regs_release();
    }
    cb_pop_front(cb_in, 4u);
    cb_push_back(cb_out, 4u);
}

static __attribute__((noinline)) void l2_norm_4_row_no_reconfig(
    tt::CBIndex cb_in,
    tt::CBIndex cb_out,
    uint32_t scale_bits
) {
    cb_wait_front(cb_in, 4u);
    copy_init(cb_in);
    tile_regs_acquire();
    for (uint32_t d = 0u; d < 4u; ++d) {
        copy_tile(cb_in, d, d);
    }
    MATH((fast_unit_length_4(scale_bits)));
    tile_regs_commit();
    tile_regs_wait();
    cb_pop_front(cb_in, 4u);
    cb_reserve_back(cb_out, 4u);
    for (uint32_t d = 0u; d < 4u; ++d) {
        pack_tile<true>(d, cb_out, d);
    }
    cb_push_back(cb_out, 4u);
    tile_regs_release();
}

static __attribute__((noinline)) void build_both_rates_sfpu_fast() {
    cb_wait_front(CB_SCAL, 4u);
    cb_reserve_back(CB_TAP4, 4u);

    reconfig_data_format_srca(CB_SCAL);
    copy_init(CB_SCAL);
    tile_regs_acquire();
    for (uint32_t d = 0u; d < 4u; ++d) {
        copy_tile(CB_SCAL, d, d);
    }
    MATH((fast_rates_col01()));
    tile_regs_commit();
    tile_regs_wait();
    cb_pop_front(CB_SCAL, 4u);
    pack_reconfig_data_format(CB_TAP4);
    pack_tile<true>(0u, CB_TAP4, 0u);
    cb_reserve_back(CB_T_TMP, 1u);
    pack_tile<true>(0u, CB_T_TMP, 0u);
    cb_push_back(CB_T_TMP, 1u);
    cb_reserve_back(CB_T_UPD, 1u);
    pack_tile<true>(1u, CB_T_UPD, 0u);
    cb_push_back(CB_T_UPD, 1u);
    tile_regs_release();

    cb_wait_front(CB_T_UPD, 1u);
    cb_wait_front(CB_T_TMP, 1u);
    reconfig_data_format<SrcOrder::Reverse>(CB_SHIFT, CB_T_UPD);
    matmul_init(CB_SHIFT, CB_T_UPD, 0u);
    tile_regs_acquire();
    matmul_tiles(CB_SHIFT, CB_T_UPD, 1u, 0u, 0u);
    matmul_tiles(CB_SHIFT, CB_T_TMP, 0u, 0u, 1u);
    MATH((fast_rates_post_col01()));
    tile_regs_commit();
    tile_regs_wait();
    cb_pop_front(CB_T_UPD, 1u);
    cb_pop_front(CB_T_TMP, 1u);
    cb_reserve_back(CB_T_UPD, 1u);
    pack_tile<true>(0u, CB_T_UPD, 0u);
    cb_push_back(CB_T_UPD, 1u);
    pack_tile<true>(1u, CB_TAP4, 1u);
    pack_tile<true>(2u, CB_TAP4, 2u);
    pack_tile<true>(3u, CB_TAP4, 3u);
    cb_push_back(CB_TAP4, 4u);
    tile_regs_release();

    cb_wait_front(CB_T_UPD, 1u);
    matmul_init(CB_SHIFT, CB_T_UPD, 0u);
    tile_regs_acquire();
    matmul_tiles(CB_SHIFT, CB_T_UPD, 3u, 0u, 0u);
    tile_regs_commit();
    tile_regs_wait();
    cb_reserve_back(CB_GAM_IN, 1u);
    pack_tile<true>(0u, CB_GAM_IN, 0u);
    cb_push_back(CB_GAM_IN, 1u);
    tile_regs_release();
}

static __attribute__((noinline)) void make_head_packet_fast(uint32_t f_idx) {
    if (f_idx == 1u) {
        reconfig_data_format<SrcOrder::Reverse>(CB_TAP4, CB_SHIFT);
        matmul_init(CB_TAP4, CB_SHIFT, 0u);
        tile_regs_acquire();
        for (uint32_t d = 0u; d < 4u; ++d) {
            matmul_tiles(CB_TAP4, CB_SHIFT, d, 8u, d);
        }
        tile_regs_commit();
        tile_regs_wait();
        cb_pop_front(CB_TAP4, 4u);
        pack_reconfig_data_format(CB_TAP4);
        cb_reserve_back(CB_TAP4, 4u);
        for (uint32_t d = 0u; d < 4u; ++d) {
            pack_tile<true>(d, CB_TAP4, d);
        }
        cb_push_back(CB_TAP4, 4u);
        tile_regs_release();
        cb_wait_front(CB_TAP4, 4u);
    }

    reconfig_data_format<SrcOrder::Reverse>(CB_T_UPD, CB_SHIFT);
    matmul_init(CB_T_UPD, CB_SHIFT, 0u);
    tile_regs_acquire();
    matmul_tiles(CB_T_UPD, CB_SHIFT, 0u, 5u + f_idx, 0u);
    tile_regs_commit();
    tile_regs_wait();
    if (f_idx == 1u) {
        cb_pop_front(CB_T_UPD, 1u);
    }
    pack_reconfig_data_format(CB_GAM_READY);
    cb_reserve_back(CB_GAM_READY, 2u);
    pack_tile<true>(0u, CB_GAM_READY, 0u);
    cb_reserve_back(CB_T_TMP, 1u);
    pack_tile<true>(0u, CB_T_TMP, 0u);
    cb_push_back(CB_T_TMP, 1u);
    tile_regs_release();

    cb_wait_front(CB_T_TMP, 1u);
    reconfig_data_format_srca(CB_T_TMP);
    transpose_init(CB_T_TMP);
    tile_regs_acquire();
    transpose_tile(CB_T_TMP, 0u, 0u);
    tile_regs_commit();
    tile_regs_wait();
    cb_pop_front(CB_T_TMP, 1u);
    pack_tile<true>(0u, CB_GAM_READY, 1u);
    cb_push_back(CB_GAM_READY, 2u);
    tile_regs_release();

    cb_wait_front(CB_GAM_READY, 2u);
    reconfig_data_format<SrcOrder::Regular>(CB_GAM_READY, CB_GAM_READY);
    sub_init(CB_GAM_READY, CB_GAM_READY);
    tile_regs_acquire();
    sub_tiles(CB_GAM_READY, CB_GAM_READY, 0u, 1u, 0u);
    UNPACK((ckernel::unpacker::wait_for_idle()));
    copy_init(CB_TAP4);
    copy_tile(CB_TAP4, 0u, 2u);
    MATH((fast_gamma_pair_with_beta()));
    tile_regs_commit();
    tile_regs_wait();
    cb_pop_front(CB_GAM_READY, 2u);
    cb_reserve_back(CB_GAM_READY, 2u);
    pack_tile<true>(0u, CB_GAM_READY, 0u);
    pack_tile<true>(1u, CB_GAM_READY, 1u);
    cb_push_back(CB_GAM_READY, 2u);
    tile_regs_release();

    cb_wait_front(CB_GAM_READY, 2u);
    reconfig_data_format<SrcOrder::Regular>(CB_QK_KK, CB_GAM_READY);
    mul_init(CB_QK_KK, CB_GAM_READY);
    tile_regs_acquire();
    mul_tiles(CB_QK_KK, CB_GAM_READY, 1u, 1u, 0u);
    mul_tiles(CB_QK_KK, CB_GAM_READY, 0u, 0u, 1u);
    tile_regs_commit();
    tile_regs_wait();
    cb_pop_front(CB_GAM_READY, 2u);
    pack_reconfig_data_format(CB_HL);
    cb_reserve_back(CB_HL, 2u);
    pack_tile<true>(0u, CB_HL, 0u);
    pack_tile<true>(1u, CB_HL, 1u);
    cb_push_back(CB_HL, 2u);
    tile_regs_release();

    cb_wait_front(CB_HL, 2u);
    reconfig_data_format<SrcOrder::Regular>(CB_SHIFT, CB_HL);
    copy_init(CB_SHIFT);
    tile_regs_acquire();
    copy_tile(CB_SHIFT, 0u, 1u);
    triangle_solve_tile_init();
    triangle_solve_tile<DataFormat::Float16_b, false, true, true>(CB_HL, 0u, 1u, 0u);
    tile_regs_commit();
    tile_regs_wait();
    cb_reserve_back(CB_T_CUR, 1u);
    pack_tile<true>(0u, CB_T_CUR, 0u);
    cb_push_back(CB_T_CUR, 1u);
    tile_regs_release();

    reconfig_data_format<SrcOrder::Regular>(CB_K_N, CB_TAP4);
    mul_bcast_cols_init(CB_K_N, CB_TAP4);

    tile_regs_acquire();
    for (uint32_t d = 0u; d < 4u; ++d) {
        mul_tiles_bcast_cols(CB_K_N, CB_TAP4, d, 2u, d);
    }
    tile_regs_commit();
    tile_regs_wait();
    cb_reserve_back(CB_TMP4, 4u);
    for (uint32_t d = 0u; d < 4u; ++d) {
        pack_tile<true>(d, CB_TMP4, d);
    }
    cb_push_back(CB_TMP4, 4u);
    tile_regs_release();

    cb_wait_front(CB_V_N, 4u);
    tile_regs_acquire();
    for (uint32_t d = 0u; d < 4u; ++d) {
        mul_tiles_bcast_cols(CB_V_N, CB_TAP4, d, 0u, d);
    }
    tile_regs_commit();
    tile_regs_wait();
    cb_pop_front(CB_V_N, 4u);
    cb_reserve_back(CB_MAT4, 4u);
    for (uint32_t d = 0u; d < 4u; ++d) {
        pack_tile<true>(d, CB_MAT4, d);
    }
    cb_push_back(CB_MAT4, 4u);
    tile_regs_release();

    tile_regs_acquire();
    for (uint32_t d = 0u; d < 4u; ++d) {
        mul_tiles_bcast_cols(CB_Q_N, CB_TAP4, d, 1u, d);
    }
    tile_regs_commit();
    tile_regs_wait();
    cb_reserve_back(CB_V_N, 4u);
    for (uint32_t d = 0u; d < 4u; ++d) {
        pack_tile<true>(d, CB_V_N, d);
    }
    cb_push_back(CB_V_N, 4u);
    tile_regs_release();

    tile_regs_acquire();
    for (uint32_t d = 0u; d < 4u; ++d) {
        mul_tiles_bcast_cols(CB_K_N, CB_TAP4, d, 3u, d);
    }
    tile_regs_commit();
    tile_regs_wait();
    if (f_idx == 1u) {
        cb_pop_front(CB_TAP4, 4u);
    }
    cb_reserve_back(CB_SCR4, 4u);
    for (uint32_t d = 0u; d < 4u; ++d) {
        pack_tile<true>(d, CB_SCR4, d);
    }
    cb_push_back(CB_SCR4, 4u);
    tile_regs_release();

    cb_reserve_back(CB_PKT, PKT_TILES);
    cb_wait_front(CB_T_CUR, 1u);
    cb_wait_front(CB_TMP4, 4u);
    reconfig_data_format<SrcOrder::Reverse>(CB_T_CUR, CB_TMP4);
    matmul_block_init(CB_T_CUR, CB_TMP4, false, 4u, 1u, 1u);

    tile_regs_acquire();
    matmul_block(CB_T_CUR, CB_TMP4, 0u, 0u, 0u, false, 4u, 1u, 1u);
    tile_regs_commit();
    tile_regs_wait();
    UNPACK((ckernel::unpacker::wait_for_idle()));
    cb_pop_front(CB_TMP4, 4u);
    for (uint32_t d = 0u; d < 4u; ++d) {
        pack_tile<true>(d, CB_PKT, PKT_M + d);
    }
    cb_reserve_back(CB_TMP4, 4u);
    for (uint32_t d = 0u; d < 4u; ++d) {
        pack_tile<true>(d, CB_TMP4, d);
    }
    cb_push_back(CB_TMP4, 4u);
    tile_regs_release();

    cb_wait_front(CB_MAT4, 4u);
    tile_regs_acquire();
    matmul_block(CB_T_CUR, CB_MAT4, 0u, 0u, 0u, false, 4u, 1u, 1u);
    tile_regs_commit();
    tile_regs_wait();
    UNPACK((ckernel::unpacker::wait_for_idle()));
    cb_pop_front(CB_MAT4, 4u);
    cb_pop_front(CB_T_CUR, 1u);
    for (uint32_t d = 0u; d < 4u; ++d) {
        pack_tile<true>(d, CB_PKT, PKT_Z + d);
    }
    cb_reserve_back(CB_MAT4, 4u);
    for (uint32_t d = 0u; d < 4u; ++d) {
        pack_tile<true>(d, CB_MAT4, d);
    }
    cb_push_back(CB_MAT4, 4u);
    tile_regs_release();

    cb_wait_front(CB_V_N, 4u);
    cb_wait_front(CB_TMP4, 4u);
    copy_init(CB_V_N);
    tile_regs_acquire();
    for (uint32_t d = 0u; d < 4u; ++d) {
        copy_tile(CB_V_N, d, d);
    }
    UNPACK((ckernel::unpacker::wait_for_idle()));
    matmul_block_init(CB_HL, CB_TMP4, false, 4u, 1u, 1u);
    matmul_block(CB_HL, CB_TMP4, 1u, 0u, 0u, false, 4u, 1u, 1u);
    tile_regs_commit();
    tile_regs_wait();
    cb_pop_front(CB_V_N, 4u);
    cb_pop_front(CB_TMP4, 4u);
    for (uint32_t d = 0u; d < 4u; ++d) {
        pack_tile<true>(d, CB_PKT, PKT_N + d);
    }
    tile_regs_release();

    cb_wait_front(CB_MAT4, 4u);
    tile_regs_acquire();
    matmul_block(CB_HL, CB_MAT4, 1u, 0u, 0u, false, 4u, 1u, 1u);
    tile_regs_commit();
    tile_regs_wait();
    cb_pop_front(CB_MAT4, 4u);
    cb_pop_front(CB_HL, 2u);
    for (uint32_t d = 0u; d < 4u; ++d) {
        pack_tile<true>(d, CB_PKT, PKT_Y + d);
    }
    tile_regs_release();

    cb_wait_front(CB_SCR4, 4u);
    transpose_init(CB_SCR4);
    tile_regs_acquire();
    for (uint32_t d = 0u; d < 4u; ++d) {
        transpose_tile(CB_SCR4, d, d);
    }
    tile_regs_commit();
    tile_regs_wait();
    cb_pop_front(CB_SCR4, 4u);
    for (uint32_t d = 0u; d < 4u; ++d) {
        pack_tile<true>(d, CB_PKT, PKT_WT + d);
    }
    tile_regs_release();

    cb_wait_front(CB_Z_IN, 4u);
    reconfig_data_format_srca(CB_Z_IN);
    copy_init(CB_Z_IN);
    pack_reconfig_data_format(CB_SCR4);
    tile_regs_acquire();
    for (uint32_t d = 0u; d < 4u; ++d) {
        copy_tile(CB_Z_IN, d, d);
    }
    MATH((fast_sigmoid2_4_q4()));
    tile_regs_commit();
    tile_regs_wait();
    cb_pop_front(CB_Z_IN, 4u);
    cb_reserve_back(CB_SCR4, 4u);
    for (uint32_t d = 0u; d < 4u; ++d) {
        pack_tile<true>(d, CB_SCR4, d);
    }
    cb_push_back(CB_SCR4, 4u);
    tile_regs_release();

    cb_wait_front(CB_SCR4, 4u);
    reconfig_data_format<SrcOrder::Regular>(CB_SCR4, CB_SN);
    mul_init(CB_SCR4, CB_SN);
    pack_reconfig_data_format(CB_PKT);
    tile_regs_acquire();
    for (uint32_t d = 0u; d < 4u; ++d) {
        mul_tiles(CB_SCR4, CB_SN, d, d, d);
    }
    tile_regs_commit();
    tile_regs_wait();
    cb_pop_front(CB_SCR4, 4u);
    for (uint32_t d = 0u; d < 4u; ++d) {
        pack_tile<true>(d, CB_PKT, PKT_G + d);
    }
    tile_regs_release();

    cb_push_back(CB_PKT, PKT_TILES);
}

}

void kernel_main() {
    const uint32_t me = get_arg_val<uint32_t>(0);
    const uint32_t n_makers = get_arg_val<uint32_t>(1);
    const uint32_t mt = get_arg_val<uint32_t>(2);

    compute_kernel_hw_startup<SrcOrder::Reverse>(CB_SHIFT, CB_RAW, CB_PKT);
    rsqrt_tile_init();
    MATH((ckernel::addr_mod_t{.srca = {.incr = 0}, .srcb = {.incr = 0}, .dest = {.incr = 0}}.set(ckernel::ADDR_MOD_7)));
    cb_wait_front(CB_ONES, 1u);
    cb_wait_front(CB_SHIFT, 10u);
    cb_wait_front(CB_SN, 4u);

    const uint32_t total_pieces = mt << 4;
    for (uint32_t i = me; i < total_pieces; i += n_makers) {
        cb_wait_front(CB_RAW, 16u);
        reconfig_data_format_srca(CB_RAW);
        copy_init(CB_RAW);
        pack_reconfig_data_format(CB_Q_N);
        copy_raw_4(0u, CB_Q_N);
        copy_raw_4(4u, CB_K_N);
        copy_raw_4(8u, CB_TMP4);

        cb_wait_front(CB_CW_ROW0, 4u);
        cb_wait_front(CB_PREV_CS, 4u);

        reconfig_data_format_srca(CB_Q_N);
        copy_init(CB_Q_N);
        conv_silu_bf16<false>(CB_Q_N, 0u, CB_MAT4);
        l2_norm_4_row_no_reconfig(CB_MAT4, CB_Q_N, 0x3DB504F3u);

        conv_silu_bf16<false>(CB_K_N, 2u, CB_MAT4);
        l2_norm_4_row_no_reconfig(CB_MAT4, CB_K_N, 0x3F800000u);

        cb_pop_front(CB_CW_ROW0, 4u);
        cb_pop_front(CB_PREV_CS, 4u);

        cb_wait_front(CB_Q_N, 4u);
        cb_wait_front(CB_K_N, 4u);

        reconfig_data_format<SrcOrder::Reverse>(CB_Q_N, CB_K_N);
        UNPACK((llk_unpack_AB_matmul_init(CB_Q_N, CB_K_N, 1u, 1u)));
        MATH((llk_math_matmul_init<MATH_FIDELITY, 0>(CB_Q_N, CB_K_N, 1u, 1u)));
        tile_regs_acquire();
        UNPACK(({
            for (uint32_t d = 0u; d < 4u; ++d) {
                llk_unpack_AB_matmul(CB_Q_N, CB_K_N, d, d, 1u, 1u, 1u);
            }
            for (uint32_t d = 0u; d < 4u; ++d) {
                llk_unpack_AB_matmul(CB_K_N, CB_K_N, d, d, 1u, 1u, 1u);
            }
        }));
        MATH(({
            llk_math_matmul<MATH_FIDELITY, 0>(0u, 1u, 1u, 4u);
            llk_math_matmul<MATH_FIDELITY, 0>(1u, 1u, 1u, 4u);
        }));
        tile_regs_commit();
        tile_regs_wait();
        UNPACK((ckernel::unpacker::wait_for_idle()));
        cb_reserve_back(CB_QK_KK, 2u);
        pack_tile<true>(0u, CB_QK_KK, 0u);
        pack_tile<true>(1u, CB_QK_KK, 1u);
        cb_push_back(CB_QK_KK, 2u);
        tile_regs_release();

        cb_wait_front(CB_QK_KK, 2u);
        build_both_rates_sfpu_fast();
        cb_wait_front(CB_TAP4, 4u);

        cb_wait_front(CB_CW_ROW0, 4u);
        cb_wait_front(CB_PREV_CS, 4u);

        reconfig_data_format_srca(CB_TMP4);
        copy_init(CB_TMP4);
        pack_reconfig_data_format(CB_V_N);
        conv_silu_bf16<true>(CB_TMP4, 0u, CB_V_N);
        make_head_packet_fast(0u);

        reconfig_data_format_srca(CB_RAW);
        copy_init(CB_RAW);
        copy_raw_4(12u, CB_TMP4);
        reconfig_data_format_srca(CB_TMP4);
        copy_init(CB_TMP4);
        conv_silu_bf16<true>(CB_TMP4, 2u, CB_V_N);
        make_head_packet_fast(1u);

        cb_pop_front(CB_CW_ROW0, 4u);
        cb_pop_front(CB_PREV_CS, 4u);
        cb_pop_front(CB_QK_KK, 2u);
        cb_pop_front(CB_Q_N, 4u);
        cb_pop_front(CB_K_N, 4u);
        cb_pop_front(CB_RAW, 16u);
    }

    cb_pop_front(CB_SN, 4u);
    cb_pop_front(CB_SHIFT, 10u);
    cb_pop_front(CB_ONES, 1u);
}
