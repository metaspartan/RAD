#include <cstdint>
#include "api/compute/compute_kernel_api.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/common.h"
#include "api/compute/reconfig_data_format.h"
#include "api/compute/tile_move_copy.h"
#include "api/compute/matmul.h"
#include "api/compute/eltwise_binary.h"
#include "api/compute/bcast.h"
#include "api/compute/pack.h"
#include "api/compute/eltwise_unary/exp.h"
#include "internal/tt-1xx/cache.h"
#include "../bh_replay_mm.hpp"

namespace {

constexpr tt::CBIndex CB_X = tt::CBIndex::c_0;
constexpr tt::CBIndex CB_W = tt::CBIndex::c_1;
constexpr tt::CBIndex CB_CS = tt::CBIndex::c_2;
constexpr tt::CBIndex CB_GATE = tt::CBIndex::c_3;
constexpr tt::CBIndex CB_ONES = tt::CBIndex::c_4;
constexpr tt::CBIndex CB_K_BLK = tt::CBIndex::c_5;
constexpr tt::CBIndex CB_V_BLK = tt::CBIndex::c_6;
constexpr tt::CBIndex CB_K_SC = tt::CBIndex::c_7;
constexpr tt::CBIndex CB_V_SC = tt::CBIndex::c_8;
constexpr tt::CBIndex CB_CS_COMB = tt::CBIndex::c_9;
constexpr tt::CBIndex CB_FWHT = tt::CBIndex::c_15;
constexpr tt::CBIndex CB_OUT = tt::CBIndex::c_16;
constexpr tt::CBIndex CB_SC4 = tt::CBIndex::c_17;
constexpr tt::CBIndex CB_P4 = tt::CBIndex::c_18;
constexpr tt::CBIndex CB_INV_RMS = tt::CBIndex::c_20;
constexpr tt::CBIndex CB_ROPE2 = tt::CBIndex::c_21;
constexpr tt::CBIndex CB_Q = tt::CBIndex::c_24;
constexpr tt::CBIndex CB_O = tt::CBIndex::c_25;
constexpr tt::CBIndex CB_L = tt::CBIndex::c_26;
constexpr tt::CBIndex CB_ACC = tt::CBIndex::c_29;
constexpr tt::CBIndex CB_TMP8 = tt::CBIndex::c_31;

constexpr uint32_t MASK_NONE = 0u;
constexpr uint32_t MASK_DIAG = 1u;
constexpr uint32_t MASK_PARTIAL = 2u;

#ifdef TRISC_PACK
namespace gqa_fp {
constexpr float u_coef = -2.97f;
constexpr float v_coef = 6.226f;
constexpr float log2e_div16 = 0.0901684400555602f;

#ifndef DISABLE_SFPLOADMACRO
template <uint32_t k>
inline __attribute__((always_inline)) void period() {
    constexpr uint32_t a = (k + 3u) & 3u;
    constexpr uint32_t b = (k + 2u) & 3u;
    TTI_SFPLOADMACRO(k & 3u, 0, ckernel::ADDR_MOD_7, 4);
    TTI_SFPSETEXP(127, a, p_sfpu::LREG4, 1);
    TTI_SFPADD(p_sfpu::LCONST_1, p_sfpu::LREG4, p_sfpu::LREG14, 5u + (a & 1u), 0);
    TTI_SFPMUL(b, 5u + (b & 1u), p_sfpu::LCONST_0, b, 0);
    TTI_SFPMAD(5u + (a & 1u), p_sfpu::LREG4, 11, 5u + (a & 1u), 0);
    TTI_SFPSTORE(b, 0, ckernel::ADDR_MOD_6, 0);
}
#endif

inline void start(float shift_val) {
    llk_math_sfpu_init_once();
    _llk_math_eltwise_sfpu_done_();
    ckernel::addr_mod_t{.srca = {.incr = 0}, .srcb = {.incr = 0}, .dest = {.incr = 0}}.set(ckernel::ADDR_MOD_3);
    ckernel::addr_mod_t{.srca = {.incr = 0}, .srcb = {.incr = 0}, .dest = {.incr = 2}}.set(ckernel::ADDR_MOD_6);
    ckernel::addr_mod_t{.srca = {.incr = 0}, .srcb = {.incr = 0}, .dest = {.incr = 0}}.set(ckernel::ADDR_MOD_7);
#ifndef DISABLE_SFPLOADMACRO
    TTI_SFPMAD(p_sfpu::LREG12, 0, p_sfpu::LREG13, 13, 0);
    TTI_SFP_STOCH_RND(0, 0, 0, 0, 14, sfpi::SFPSTOCHRND_MOD1_FP32_TO_UINT16);
    TTI_SFPSHFT(15, 0, 15, 1);
    TTI_SFPLOADI(0, sfpi::SFPLOADI_MOD0_LOWER, (0b10000101u << 8) | 0b10101111u);
    TTI_SFPLOADI(0, sfpi::SFPLOADI_MOD0_UPPER, (0b00000000u << 8) | 0b00010110u);
    TTI_SFPCONFIG(0, 4, 0);
    TTI_SFPCONFIG(0xf00, 8, 1);
#endif
    sfpi::vConstFloatPrgm0 = 256.0f * log2e_div16;
    sfpi::vConstFloatPrgm1 = 32500.818f + 256.0f * shift_val;
    sfpi::vConstFloatPrgm2 = u_coef;
    constexpr uint32_t v_bits = __builtin_bit_cast(uint32_t, v_coef);
    ckernel::sfpu::_sfpu_load_config32_(11, v_bits >> 16, v_bits & 0xffffu);
#ifndef DISABLE_SFPLOADMACRO
    load_replay_buf(0, 24, [] {
        period<2>();
        period<3>();
        period<4>();
        period<5>();
    });
#endif
}

inline void end() {
    ckernel::sfpu::_sfpu_load_config32_(11, 0xbf80, 0);
    TTI_STALLWAIT(p_stall::STALL_PACK, p_stall::WAIT_SFPU);
}

inline void raise_fine(uint32_t first, uint32_t vectors) {
    _llk_math_eltwise_sfpu_start_(first);
#ifdef DISABLE_SFPLOADMACRO
    for (uint32_t i = 0u; i < vectors; ++i) {
        TTI_SFPLOAD(p_sfpu::LREG0, 0, ckernel::ADDR_MOD_7, 0);
        TTI_SFPMAD(p_sfpu::LREG12, p_sfpu::LREG0, p_sfpu::LREG13, p_sfpu::LREG0, 0);
        TTI_SFPNOP;
        TTI_SFP_STOCH_RND(0, 0, 0, p_sfpu::LREG0, p_sfpu::LREG0, sfpi::SFPSTOCHRND_MOD1_FP32_TO_UINT16);
        TTI_SFPSHFT(15, 0, p_sfpu::LREG0, 1);
        TTI_SFPSETEXP(127, p_sfpu::LREG0, p_sfpu::LREG4, 1);
        TTI_SFPADD(p_sfpu::LCONST_1, p_sfpu::LREG4, p_sfpu::LREG14, p_sfpu::LREG5, 0);
        TTI_SFPNOP;
        TTI_SFPMAD(p_sfpu::LREG5, p_sfpu::LREG4, 11, p_sfpu::LREG5, 0);
        TTI_SFPNOP;
        TTI_SFPMUL(p_sfpu::LREG0, p_sfpu::LREG5, p_sfpu::LCONST_0, p_sfpu::LREG0, 0);
        TTI_SFPNOP;
        TTI_SFPSTORE(p_sfpu::LREG0, 0, ckernel::ADDR_MOD_6, 0);
    }
#else
    TTI_SFPLOADMACRO(0, 0, ckernel::ADDR_MOD_7, 0);
#pragma GCC unroll 5
    for (uint32_t i = 0u; i < 5u; ++i) {
        TTI_SFPNOP;
    }
    TTI_SFPLOADMACRO(1, 0, ckernel::ADDR_MOD_7, 2);
    TTI_SFPSETEXP(127, p_sfpu::LREG0, p_sfpu::LREG4, 1);
    TTI_SFPADD(p_sfpu::LCONST_1, p_sfpu::LREG4, p_sfpu::LREG14, p_sfpu::LREG5, 0);
    TTI_SFPNOP;
    TTI_SFPMAD(p_sfpu::LREG5, p_sfpu::LREG4, 11, p_sfpu::LREG5, 0);
    TTI_SFPNOP;
    for (uint32_t i = 4u; i < vectors; i += 4u) {
        TTI_REPLAY(0, 24, 0, 0);
    }
    TTI_REPLAY(0, 12, 0, 0);
    TTI_SFPNOP;
    TTI_SFPSETEXP(127, p_sfpu::LREG3, p_sfpu::LREG4, 1);
    TTI_SFPADD(p_sfpu::LCONST_1, p_sfpu::LREG4, p_sfpu::LREG14, p_sfpu::LREG6, 0);
    TTI_SFPMUL(p_sfpu::LREG2, p_sfpu::LREG5, p_sfpu::LCONST_0, p_sfpu::LREG2, 0);
    TTI_SFPMAD(p_sfpu::LREG6, p_sfpu::LREG4, 11, p_sfpu::LREG6, 0);
    TTI_SFPSTORE(p_sfpu::LREG2, 0, ckernel::ADDR_MOD_6, 0);
    TTI_SFPNOP;
    TTI_SFPMUL(p_sfpu::LREG3, p_sfpu::LREG6, p_sfpu::LCONST_0, p_sfpu::LREG3, 0);
    TTI_SFPNOP;
    TTI_SFPSTORE(p_sfpu::LREG3, 0, ckernel::ADDR_MOD_6, 0);
#endif
    _llk_math_eltwise_sfpu_done_();
}

inline void cut_diag(uint32_t t, float shift_val) {
    ckernel::sfpu::_sfpu_load_config32_(11, 0xbf80, 0);
    ckernel::addr_mod_t{.srca = {.incr = 0}, .srcb = {.incr = 0}, .dest = {.incr = 0}}.set(ckernel::ADDR_MOD_3);
    ckernel::addr_mod_t{.srca = {.incr = 0}, .srcb = {.incr = 0}, .dest = {.incr = 0}}.set(ckernel::ADDR_MOD_7);
    _llk_math_eltwise_sfpu_start_(t);
    TTI_SFPCONFIG(0, 0xf, 1);
    const sfpi::vInt ahead = (sfpi::vConstTileId & 14) - sfpi::as<sfpi::vInt>(sfpi::as<sfpi::vUInt>(sfpi::vConstTileId) >> 4);
#pragma GCC unroll 1
    for (uint32_t i = 0u; i < 8u; ++i) {
        int32_t thr = static_cast<int32_t>((i >> 1) << 2) - static_cast<int32_t>(i & 1u);
        v_if (ahead > thr) {
            sfpi::dst_reg[i].mode<sfpi::DataLayout::F32>() = 0.0f;
        }
        v_endif;
    }
#pragma GCC unroll 1
    for (uint32_t i = 8u; i < 16u; ++i) {
        sfpi::dst_reg[i].mode<sfpi::DataLayout::F32>() = 0.0f;
    }
#pragma GCC unroll 1
    for (uint32_t i = 24u; i < 32u; ++i) {
        uint32_t li = i - 24u;
        int32_t thr = static_cast<int32_t>((li >> 1) << 2) - static_cast<int32_t>(li & 1u);
        v_if (ahead > thr) {
            sfpi::dst_reg[i].mode<sfpi::DataLayout::F32>() = 0.0f;
        }
        v_endif;
    }
    _llk_math_eltwise_sfpu_done_();
    start(shift_val);
}

inline void cut_cols(uint32_t t, uint32_t valid_cols, float shift_val) {
    ckernel::sfpu::_sfpu_load_config32_(11, 0xbf80, 0);
    ckernel::addr_mod_t{.srca = {.incr = 0}, .srcb = {.incr = 0}, .dest = {.incr = 0}}.set(ckernel::ADDR_MOD_3);
    ckernel::addr_mod_t{.srca = {.incr = 0}, .srcb = {.incr = 0}, .dest = {.incr = 0}}.set(ckernel::ADDR_MOD_7);
    _llk_math_eltwise_sfpu_start_(t);
    TTI_SFPCONFIG(0, 0xf, 1);
    const sfpi::vInt col2 = sfpi::vConstTileId & 14;
#pragma GCC unroll 1
    for (uint32_t i = 0u; i < 32u; ++i) {
        int32_t cb = static_cast<int32_t>((((i >> 3) & 1u) << 4) + (i & 1u));
        int32_t thr = static_cast<int32_t>(valid_cols) - cb;
        if (thr <= 0) {
            sfpi::dst_reg[i].mode<sfpi::DataLayout::F32>() = 0.0f;
        } else if (thr <= 14) {
            v_if (col2 >= thr) {
                sfpi::dst_reg[i].mode<sfpi::DataLayout::F32>() = 0.0f;
            }
            v_endif;
        }
    }
    _llk_math_eltwise_sfpu_done_();
    start(shift_val);
}
}
#endif

#ifdef TRISC_UNPACK
inline void prod_turned(bool yes) {
    TTI_STALLWAIT(p_stall::STALL_CFG, p_stall::UNPACK0);
    cfg_reg_rmw_tensix<THCON_SEC0_REG2_Haloize_mode_RMW>(yes);
}
#endif

#ifdef TRISC_MATH
constexpr uint32_t SFP_F32 = sfpi::SFPLOAD_MOD0_FMT_FP32;
constexpr uint32_t SFP_ZERO = p_sfpu::LCONST_0;
constexpr uint32_t SFP_ONE = p_sfpu::LCONST_1;

inline void prod_turned(bool yes) {
    if (yes) {
        ckernel::addr_mod_t{.srca = {.incr = 32}, .srcb = {.cr = 1}, .dest = {.incr = 8}}.set(ckernel::ADDR_MOD_1);
        ckernel::addr_mod_t{.srca = {.incr = 16, .cr = 1}, .srcb = {.incr = 48, .cr = 1}, .dest = {.cr = 1}}.set(ckernel::ADDR_MOD_4);
    } else {
        ckernel::addr_mod_t{.srca = {.incr = 16}, .srcb = {.cr = 1}, .dest = {.incr = 8}}.set(ckernel::ADDR_MOD_1);
        ckernel::addr_mod_t{.srca = {.incr = 32, .cr = 1}, .srcb = {.incr = 48, .cr = 1}, .dest = {.cr = 1}}.set(ckernel::ADDR_MOD_4);
    }
}

inline __attribute__((always_inline)) void prod_multiply(uint32_t steps, uint32_t wide) {
    constexpr uint32_t recorded = 15u;
    ckernel::math::set_dst_write_addr<ckernel::DstTileShape::Tile32x32, ckernel::UnpackDestination::SrcRegs>(0u);
    for (uint32_t k = 0u; k < steps; ++k) {
#pragma GCC unroll 4
        for (uint32_t t = 0u; t < wide; ++t) {
            TTI_REPLAY(ckernel::math::replay_buf_offset, recorded, 0, 0);
            TTI_MVMUL(p_setrwc::CLR_NONE, 0, ckernel::ADDR_MOD_5, 0);
            TTI_REPLAY(ckernel::math::replay_buf_offset, recorded, 0, 0);
            if (t + 1u < wide) {
                TTI_MVMUL(p_setrwc::CLR_A, 0, ckernel::ADDR_MOD_6, 0);
            } else {
                TTI_MVMUL(p_setrwc::CLR_AB, 0, ckernel::ADDR_MOD_3, 0);
            }
        }
    }
}

inline void sfp_prep_math() {
    ckernel::addr_mod_t{.srca = {.incr = 0}, .srcb = {.incr = 0}, .dest = {.incr = 0}}.set(ckernel::ADDR_MOD_3);
    ckernel::addr_mod_t{.srca = {.incr = 0}, .srcb = {.incr = 0}, .dest = {.incr = 0}}.set(ckernel::ADDR_MOD_7);
}

sfpi_inline sfpi::vFloat m_f32_load(uint32_t tile, uint32_t i) {
    return sfpi::dst_reg[(tile << 5) + i].mode<sfpi::DataLayout::F32>();
}

sfpi_inline void m_f32_store(uint32_t tile, uint32_t i, sfpi::vFloat x) {
    sfpi::dst_reg[(tile << 5) + i].mode<sfpi::DataLayout::F32>() = x;
}

sfpi_inline sfpi::vFloat m_across(sfpi::vFloat x) {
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

sfpi_inline sfpi::vFloat m_inverse_root(sfpi::vFloat x) {
    sfpi::vFloat y = sfpi::as<sfpi::vFloat>(sfpi::vInt(0x5f1110a0) - sfpi::as<sfpi::vInt>(sfpi::as<sfpi::vUInt>(x) >> 1));
    sfpi::vFloat c = x * y;
    c = c * -y;
    y = y * (2.2825186f + c * (2.2533049f + c));
    c = x * y;
    c = 1.0f - c * y;
    return y * (c * 0.5f) + y;
}

template <uint32_t IDX, uint32_t BITS>
inline void m_set_const() {
    TTI_SFPLOADI(0, sfpi::SFPLOADI_MOD0_FLOATA, BITS);
    TTI_SFPCONFIG(0, IDX, 0);
}

inline void m_restore_const() {
    TTI_SFPLOADI(0, sfpi::SFPLOADI_MOD0_FLOATB, 0xbf80);
    TTI_SFPCONFIG(0, 11, 0);
}

__attribute__((noinline)) void sfp_sub01_add23() {
    sfp_prep_math();
    _llk_math_eltwise_sfpu_start_(0);
    for (uint32_t i = 0u; i < 16u; ++i) {
        const sfpi::vFloat a0 = m_f32_load(0u, 0u);
        const sfpi::vFloat b0 = m_f32_load(1u, 0u);
        const sfpi::vFloat c0 = m_f32_load(2u, 0u);
        const sfpi::vFloat d0 = m_f32_load(3u, 0u);
        m_f32_store(0u, 0u, a0 - b0);
        m_f32_store(2u, 0u, c0 + d0);
        const sfpi::vFloat a1 = m_f32_load(0u, 1u);
        const sfpi::vFloat b1 = m_f32_load(1u, 1u);
        const sfpi::vFloat c1 = m_f32_load(2u, 1u);
        const sfpi::vFloat d1 = m_f32_load(3u, 1u);
        m_f32_store(0u, 1u, a1 - b1);
        m_f32_store(2u, 1u, c1 + d1);
        sfpi::dst_reg += 2;
    }
    TTI_STALLWAIT(p_stall::STALL_MATH, p_stall::WAIT_SFPU);
    _llk_math_eltwise_sfpu_done_();
}

__attribute__((noinline)) void sfp_sq_sum_4() {
    sfp_prep_math();
    _llk_math_eltwise_sfpu_start_(0);
    for (uint32_t g = 0u; g < 8u; ++g) {
        sfpi::vFloat s0 = 0.0f;
        sfpi::vFloat s1 = 0.0f;
#pragma GCC unroll 4
        for (uint32_t t = 0u; t < 4u; ++t) {
            const sfpi::vFloat x0 = m_f32_load(t, 0u);
            const sfpi::vFloat x1 = m_f32_load(t, 1u);
            s0 = x0 * x0 + s0;
            s1 = x1 * x1 + s1;
            const sfpi::vFloat x2 = m_f32_load(t, 8u);
            const sfpi::vFloat x3 = m_f32_load(t, 9u);
            s0 = x2 * x2 + s0;
            s1 = x3 * x3 + s1;
        }
        const sfpi::vFloat tot = m_across(s0 + s1);
        m_f32_store(0u, 0u, tot);
        m_f32_store(0u, 1u, tot);
        m_f32_store(0u, 8u, tot);
        m_f32_store(0u, 9u, tot);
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

__attribute__((noinline)) void sfp_inv_rms_256() {
    sfp_prep_math();
    _llk_math_eltwise_sfpu_start_(0);
    for (uint32_t g = 0u; g < 8u; ++g) {
        const sfpi::vFloat inv = m_inverse_root(m_f32_load(0u, 0u) * 0.00390625f + 1e-6f);
        m_f32_store(0u, 0u, inv);
        m_f32_store(0u, 1u, inv);
        m_f32_store(0u, 8u, inv);
        m_f32_store(0u, 9u, inv);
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

__attribute__((noinline)) void sfp_div_by_l_2(uint32_t valid_rows) {
    sfp_prep_math();
    _llk_math_eltwise_sfpu_start_(0);
    TTI_SFPCONFIG(0, 0xf, 1);
    int32_t rows = static_cast<int32_t>(valid_rows);
    for (uint32_t g = 0u; g < 8u; ++g) {
        const sfpi::vFloat sum = m_f32_load(2u, 0u);
        sfpi::vFloat inv = sfpi::approx_recip(sum);
#pragma GCC unroll 2
        for (uint32_t it = 0u; it < 2u; ++it) {
            inv = inv * (2.0f - sum * inv);
        }
        m_f32_store(0u, 0u, m_f32_load(0u, 0u) * inv);
        m_f32_store(0u, 1u, m_f32_load(0u, 1u) * inv);
        m_f32_store(0u, 8u, m_f32_load(0u, 8u) * inv);
        m_f32_store(0u, 9u, m_f32_load(0u, 9u) * inv);
        m_f32_store(1u, 0u, m_f32_load(1u, 0u) * inv);
        m_f32_store(1u, 1u, m_f32_load(1u, 1u) * inv);
        m_f32_store(1u, 8u, m_f32_load(1u, 8u) * inv);
        m_f32_store(1u, 9u, m_f32_load(1u, 9u) * inv);
        if (rows <= 0) {
            m_f32_store(0u, 0u, 0.0f);
            m_f32_store(0u, 1u, 0.0f);
            m_f32_store(0u, 8u, 0.0f);
            m_f32_store(0u, 9u, 0.0f);
            m_f32_store(1u, 0u, 0.0f);
            m_f32_store(1u, 1u, 0.0f);
            m_f32_store(1u, 8u, 0.0f);
            m_f32_store(1u, 9u, 0.0f);
        } else if (rows < 4) {
            v_if (sfpi::vConstTileId >= (rows << 4)) {
                m_f32_store(0u, 0u, 0.0f);
                m_f32_store(0u, 1u, 0.0f);
                m_f32_store(0u, 8u, 0.0f);
                m_f32_store(0u, 9u, 0.0f);
                m_f32_store(1u, 0u, 0.0f);
                m_f32_store(1u, 1u, 0.0f);
                m_f32_store(1u, 8u, 0.0f);
                m_f32_store(1u, 9u, 0.0f);
            }
            v_endif;
        }
        rows -= 4;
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

__attribute__((noinline)) void sfp_sigmoid2_dst23() {
    sfp_prep_math();
    _llk_math_eltwise_sfpu_start_(2);
    m_set_const<11, 0xa88bu>();
    m_set_const<12, 0x300du>();
    m_set_const<13, 0xa974u>();
    m_set_const<14, 0x3505u>();
    TTI_SFPLOADI(6, sfpi::SFPLOADI_MOD0_FLOATA, 0x37d4u);
    TTI_SFPLOADI(7, sfpi::SFPLOADI_MOD0_FLOATB, 0x4000u);
    constexpr uint32_t length = 32u;
    TTI_REPLAY(0, length, 1, 1);
    TTI_SFPLOAD(0, SFP_F32, ckernel::ADDR_MOD_7, 0);
    TTI_SFPLOAD(1, SFP_F32, ckernel::ADDR_MOD_7, 2);
    TTI_SFPABS(0, 0, 0, 1);
    TTI_SFPABS(0, 1, 1, 1);
    TTI_SFPLOADI(2, sfpi::SFPLOADI_MOD0_FLOATA, 0x1ea9u);
    TTI_SFPMAD(2, 1, 11, 3, 0);
    TTI_SFPMAD(2, 0, 11, 2, 0);
    TTI_SFPMAD(3, 1, 12, 3, 0);
    TTI_SFPMAD(2, 0, 12, 2, 0);
    TTI_SFPMAD(3, 1, 13, 3, 0);
    TTI_SFPMAD(2, 0, 13, 2, 0);
    TTI_SFPMAD(3, 1, 14, 3, 0);
    TTI_SFPMAD(2, 0, 14, 2, 0);
    TTI_SFPMAD(3, 1, 6, 3, 0);
    TTI_SFPMAD(2, 0, 6, 2, 0);
    TTI_SFPMAD(3, 1, SFP_ONE, 3, 0);
    TTI_SFPMAD(2, 0, SFP_ONE, 2, 0);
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
    for (uint32_t i = 1u; i < 32u; ++i) {
        TTI_REPLAY(0, length, 0, 0);
    }
    TTI_STALLWAIT(p_stall::STALL_MATH, p_stall::WAIT_SFPU);
    m_restore_const();
    _llk_math_eltwise_sfpu_done_();
}

__attribute__((noinline)) void sfp_gate_mul_2() {
    sfp_sigmoid2_dst23();
    sfp_prep_math();
    _llk_math_eltwise_sfpu_start_(0);
    for (uint32_t i = 0u; i < 16u; ++i) {
        m_f32_store(0u, 0u, m_f32_load(0u, 0u) * (m_f32_load(2u, 0u) * 0.5f));
        m_f32_store(0u, 1u, m_f32_load(0u, 1u) * (m_f32_load(2u, 1u) * 0.5f));
        m_f32_store(1u, 0u, m_f32_load(1u, 0u) * (m_f32_load(3u, 0u) * 0.5f));
        m_f32_store(1u, 1u, m_f32_load(1u, 1u) * (m_f32_load(3u, 1u) * 0.5f));
        sfpi::dst_reg += 2;
    }
    TTI_STALLWAIT(p_stall::STALL_MATH, p_stall::WAIT_SFPU);
    _llk_math_eltwise_sfpu_done_();
}
#endif

template <uint32_t KV_MODE>
inline void prod_begin(uint32_t left, uint32_t right) {
    matmul_block_init<true>(left, right, 1u, 4u, 1u, 4u);
    MATH((matmul_row_mop_set_next_tile_addrmod(4u, 1u)));
    if constexpr (KV_MODE == 4u) {
        MATH((bh_bfp_second_phase<true>()));
    }
}

static inline uint32_t sync_recv_compute(volatile uint32_t* sp, uint32_t& want) {
    ++want;
    const uint32_t tag = 0x80000000u | want;
    do {
        ckernel::invalidate_data_cache();
        asm volatile("fence" ::: "memory");
    } while (sp[0] != tag);
    asm volatile("fence" ::: "memory");
    ckernel::invalidate_data_cache();
    uint32_t payload = sp[1];
    return payload;
}

static inline void sync_ack_compute(volatile uint32_t* sp, uint32_t want) {
#if defined(TRISC_UNPACK)
    sp[16] = want;
    { const uint32_t f = sp[16]; asm volatile("addi zero, %0, 0" :: "r"(f) : "memory"); }
#elif defined(TRISC_MATH)
    sp[32] = want;
    { const uint32_t f = sp[32]; asm volatile("addi zero, %0, 0" :: "r"(f) : "memory"); }
#elif defined(TRISC_PACK)
    sp[48] = want;
    { const uint32_t f = sp[48]; asm volatile("addi zero, %0, 0" :: "r"(f) : "memory"); }
#endif
}

static __attribute__((noinline)) void combine_rope_2() {
    cb_wait_front(CB_CS, 4u);
    reconfig_data_format<SrcOrder::Regular>(CB_CS, CB_CS);
    mul_init(CB_CS, CB_CS);
    pack_reconfig_l1_acc(0);
    pack_reconfig_data_format(CB_CS_COMB);
    tile_regs_acquire();
    mul_tiles(CB_CS, CB_CS, 0u, 2u, 0u);
    mul_tiles(CB_CS, CB_CS, 1u, 3u, 1u);
    mul_tiles(CB_CS, CB_CS, 1u, 2u, 2u);
    mul_tiles(CB_CS, CB_CS, 0u, 3u, 3u);
    MATH((sfp_sub01_add23()));
    tile_regs_commit();
    tile_regs_wait();
    cb_reserve_back(CB_CS_COMB, 2u);
    pack_tile<true>(0u, CB_CS_COMB, 0u);
    pack_tile<true>(2u, CB_CS_COMB, 1u);
    cb_push_back(CB_CS_COMB, 2u);
    tile_regs_release();
    cb_pop_front(CB_CS, 4u);
}

template <uint32_t KV_MODE>
static __attribute__((noinline)) void prepare_q_head(uint32_t q_off) {
    cb_wait_front(CB_X, 8u);

    reconfig_data_format_srca(CB_X);
    copy_init(CB_X);
    pack_reconfig_data_format(CB_ACC);
    pack_reconfig_l1_acc(0);
    cb_reserve_back(CB_ACC, 1u);

    tile_regs_acquire();
    for (uint32_t d = 0u; d < 4u; ++d) {
        copy_tile(CB_X, d, d);
    }
    MATH((sfp_sq_sum_4()));
    tile_regs_commit();
    tile_regs_wait();
    pack_tile<true>(0u, CB_ACC, 0u);
    tile_regs_release();

    tile_regs_acquire();
    for (uint32_t d = 0u; d < 4u; ++d) {
        copy_tile(CB_X, 4u + d, d);
    }
    MATH((sfp_sq_sum_4()));
    tile_regs_commit();
    tile_regs_wait();
    pack_reconfig_l1_acc(1);
    pack_tile<true>(0u, CB_ACC, 0u);
    pack_reconfig_l1_acc(0);
    cb_push_back(CB_ACC, 1u);
    tile_regs_release();

    cb_wait_front(CB_ACC, 1u);
    reconfig_data_format_srca(CB_ACC);
    copy_init(CB_ACC);
    pack_reconfig_data_format(CB_INV_RMS);
    tile_regs_acquire();
    copy_tile(CB_ACC, 0u, 0u);
    MATH((sfp_inv_rms_256()));
    tile_regs_commit();
    tile_regs_wait();
    cb_pop_front(CB_ACC, 1u);
    cb_reserve_back(CB_INV_RMS, 1u);
    pack_tile<true>(0u, CB_INV_RMS, 0u);
    cb_push_back(CB_INV_RMS, 1u);
    tile_regs_release();

    reconfig_data_format<SrcOrder::Regular>(CB_X, CB_W);
    mul_init(CB_X, CB_W);
    pack_reconfig_data_format(CB_TMP8);
    cb_reserve_back(CB_TMP8, 8u);
    for (uint32_t h2 = 0u; h2 < 8u; h2 += 4u) {
        tile_regs_acquire();
        for (uint32_t d = 0u; d < 4u; ++d) {
            mul_tiles(CB_X, CB_W, h2 + d, h2 + d, d);
        }
        tile_regs_commit();
        tile_regs_wait();
        for (uint32_t d = 0u; d < 4u; ++d) {
            pack_tile<true>(d, CB_TMP8, h2 + d);
        }
        tile_regs_release();
    }
    cb_push_back(CB_TMP8, 8u);
    UNPACK((ckernel::unpacker::wait_for_idle()));
    cb_pop_front(CB_X, 8u);

    cb_wait_front(CB_TMP8, 8u);
    cb_wait_front(CB_INV_RMS, 1u);
    reconfig_data_format<SrcOrder::Regular>(CB_TMP8, CB_INV_RMS);
    mul_init(CB_TMP8, CB_INV_RMS);
    cb_reserve_back(CB_TMP8, 8u);
    for (uint32_t h2 = 0u; h2 < 8u; h2 += 4u) {
        tile_regs_acquire();
        for (uint32_t d = 0u; d < 4u; ++d) {
            mul_tiles(CB_TMP8, CB_INV_RMS, h2 + d, 0u, d);
        }
        tile_regs_commit();
        tile_regs_wait();
        for (uint32_t d = 0u; d < 4u; ++d) {
            pack_tile<true>(d, CB_TMP8, h2 + d);
        }
        tile_regs_release();
    }
    UNPACK((ckernel::unpacker::wait_for_idle()));
    cb_pop_front(CB_TMP8, 8u);
    cb_push_back(CB_TMP8, 8u);
    cb_pop_front(CB_INV_RMS, 1u);

    cb_wait_front(CB_TMP8, 8u);
    reconfig_data_format<SrcOrder::Regular>(CB_TMP8, CB_CS_COMB);
    mul_init(CB_TMP8, CB_CS_COMB);
    tile_regs_acquire();
    mul_tiles(CB_TMP8, CB_CS_COMB, 0u, 0u, 0u);
    mul_tiles(CB_TMP8, CB_CS_COMB, 1u, 1u, 1u);
    mul_tiles(CB_TMP8, CB_CS_COMB, 0u, 1u, 2u);
    mul_tiles(CB_TMP8, CB_CS_COMB, 1u, 0u, 3u);
    MATH((sfp_sub01_add23()));
    tile_regs_commit();
    tile_regs_wait();

    if constexpr (KV_MODE == 0u) {
        pack_reconfig_data_format(CB_Q);
        pack_tile<true>(0u, CB_Q, q_off + 0u);
        pack_tile<true>(2u, CB_Q, q_off + 1u);
        tile_regs_release();

        reconfig_data_format_srca(CB_TMP8);
        copy_init(CB_TMP8);
        tile_regs_acquire();
        for (uint32_t d = 0u; d < 4u; ++d) {
            copy_tile(CB_TMP8, 2u + d, d);
        }
        tile_regs_commit();
        tile_regs_wait();
        for (uint32_t d = 0u; d < 4u; ++d) {
            pack_tile<true>(d, CB_Q, q_off + 2u + d);
        }
        tile_regs_release();

        tile_regs_acquire();
        copy_tile(CB_TMP8, 6u, 0u);
        copy_tile(CB_TMP8, 7u, 1u);
        tile_regs_commit();
        tile_regs_wait();
        pack_tile<true>(0u, CB_Q, q_off + 6u);
        pack_tile<true>(1u, CB_Q, q_off + 7u);
        tile_regs_release();
        cb_pop_front(CB_TMP8, 8u);
    } else {
        pack_reconfig_data_format(CB_ROPE2);
        cb_reserve_back(CB_ROPE2, 2u);
        pack_tile<true>(0u, CB_ROPE2, 0u);
        pack_tile<true>(2u, CB_ROPE2, 1u);
        cb_push_back(CB_ROPE2, 2u);
        tile_regs_release();

        cb_wait_front(CB_ROPE2, 2u);
        reconfig_data_format<SrcOrder::Reverse>(CB_TMP8, CB_FWHT);
        matmul_init(CB_TMP8, CB_FWHT, 0u);
        pack_reconfig_data_format(CB_Q);

        tile_regs_acquire();
        matmul_tiles(CB_ROPE2, CB_FWHT, 0u, 0u, 0u);
        matmul_tiles(CB_ROPE2, CB_FWHT, 1u, 0u, 1u);
        matmul_tiles(CB_TMP8, CB_FWHT, 2u, 0u, 2u);
        matmul_tiles(CB_TMP8, CB_FWHT, 3u, 0u, 3u);
        tile_regs_commit();
        tile_regs_wait();
        for (uint32_t d = 0u; d < 4u; ++d) {
            pack_tile<true>(d, CB_Q, q_off + d);
        }
        tile_regs_release();

        tile_regs_acquire();
        for (uint32_t d = 0u; d < 4u; ++d) {
            matmul_tiles(CB_TMP8, CB_FWHT, 4u + d, 0u, d);
        }
        tile_regs_commit();
        tile_regs_wait();
        for (uint32_t d = 0u; d < 4u; ++d) {
            pack_tile<true>(d, CB_Q, q_off + 4u + d);
        }
        tile_regs_release();

        cb_pop_front(CB_ROPE2, 2u);
        cb_pop_front(CB_TMP8, 8u);
    }
}

struct BatchLook {
    uint32_t n;
    uint32_t u;
    uint32_t mask_kind;
    uint32_t mask_param;
    bool first;
};

template <uint32_t KV_MODE>
static inline void score_fast(const BatchLook& lk, float shift_val) {
    UNPACK((prod_turned(true)));
    MATH((prod_turned(true)));
    cb_reserve_back(CB_P4, 4u);
    tile_regs_acquire();
    UNPACK(({
        const uint32_t q_off = lk.u << 3;
        for (uint32_t d = 0u; d < 8u; ++d) {
            llk_unpack_AB_matmul(CB_Q, CB_K_BLK, q_off + d, d << 2, lk.n, 1u, 1u);
        }
    }));
    MATH((prod_multiply(8u, lk.n)));
    tile_regs_commit();
    tile_regs_wait();
    PACK((gqa_fp::raise_fine(0u, lk.n << 5)));
    if (lk.mask_kind == MASK_DIAG) {
        PACK((gqa_fp::cut_diag(lk.n - 1u, shift_val)));
    } else if (lk.mask_kind == MASK_PARTIAL) {
        PACK((gqa_fp::cut_cols(0u, lk.mask_param, shift_val)));
    }
    PACK((TTI_STALLWAIT(p_stall::STALL_PACK, p_stall::WAIT_SFPU)));
    pack_reconfig_l1_acc(0);
    pack_reconfig_data_format(CB_P4);
    for (uint32_t j = 0u; j < lk.n; ++j) {
        pack_tile<true>(j, CB_P4, j);
    }
    tile_regs_release();
    cb_push_back(CB_P4, 4u);
}

template <uint32_t HANDS>
static inline void add_up_fast(const BatchLook& lk) {
    const bool last = (lk.u + 1u == HANDS);
    cb_wait_front(CB_P4, 4u);
    cb_wait_front(CB_V_BLK, 32u);
    UNPACK((prod_turned(false)));
    MATH((prod_turned(false)));
    for (uint32_t t = 0u; t <= 8u; t += 4u) {
        const uint32_t wide = (t < 8u) ? 4u : 1u;
        tile_regs_acquire();
        UNPACK(({
            for (uint32_t c = 0u; c < lk.n; ++c) {
                if (t < 8u) {
                    llk_unpack_AB_matmul(CB_P4, CB_V_BLK, c, (c << 3) + t, 4u, 1u, 1u);
                } else {
                    llk_unpack_AB_matmul(CB_P4, CB_ONES, c, 0u, 1u, 1u, 1u);
                }
            }
        }));
        MATH((prod_multiply(lk.n, wide)));
        tile_regs_commit();
        tile_regs_wait();
        if (t == 0u) {
            pack_reconfig_data_format(CB_O);
            pack_reconfig_l1_acc(lk.first ? 0 : 1);
        }
        if (t < 8u) {
            const uint32_t o_base = (lk.u << 3) + t;
            for (uint32_t d = 0u; d < 4u; ++d) {
                pack_tile<true>(d, CB_O, o_base + d);
            }
        } else {
            pack_tile<true>(0u, CB_L, lk.u);
        }
        tile_regs_release();
    }
    UNPACK((ckernel::unpacker::wait_for_idle()));
    cb_pop_front(CB_P4, 4u);
    if (last) {
        cb_pop_front(CB_V_BLK, 32u);
    }
}

template <uint32_t HANDS>
static __attribute__((noinline)) void run_batch_tq3(
    uint32_t n,
    uint32_t mask_kind,
    uint32_t mask_param,
    bool first,
    float shift_val
) {
    cb_wait_front(CB_K_BLK, 32u);
    cb_wait_front(CB_K_SC, 4u);
    cb_wait_front(CB_V_BLK, 32u);
    cb_wait_front(CB_V_SC, 4u);
    for (uint32_t u = 0u; u < HANDS; ++u) {
        reconfig_data_format<SrcOrder::Reverse>(CB_Q, CB_K_BLK);
        prod_begin<3u>(CB_Q, CB_K_BLK);
        UNPACK((prod_turned(true)));
        MATH((prod_turned(true)));
        cb_reserve_back(CB_SC4, 4u);
        tile_regs_acquire();
        UNPACK(({
            const uint32_t q_off = u << 3;
            for (uint32_t d = 0u; d < 8u; ++d) {
                llk_unpack_AB_matmul(CB_Q, CB_K_BLK, q_off + d, d << 2, n, 1u, 1u);
            }
        }));
        MATH((prod_multiply(8u, n)));
        tile_regs_commit();
        tile_regs_wait();
        pack_reconfig_l1_acc(0);
        pack_reconfig_data_format(CB_SC4);
        for (uint32_t j = 0u; j < n; ++j) {
            pack_tile<true>(j, CB_SC4, j);
        }
        tile_regs_release();
        cb_push_back(CB_SC4, 4u);

        cb_wait_front(CB_SC4, 4u);
        reconfig_data_format<SrcOrder::Regular>(CB_SC4, CB_K_SC);
        mul_bcast_rows_init(CB_SC4, CB_K_SC);
        cb_reserve_back(CB_P4, 4u);
        tile_regs_acquire();
        for (uint32_t j = 0u; j < n; ++j) {
            mul_tiles_bcast_rows(CB_SC4, CB_K_SC, j, j, j);
        }
        tile_regs_commit();
        tile_regs_wait();
        PACK((gqa_fp::raise_fine(0u, n << 5)));
        if (mask_kind == MASK_DIAG) {
            PACK((gqa_fp::cut_diag(n - 1u, shift_val)));
        } else if (mask_kind == MASK_PARTIAL) {
            PACK((gqa_fp::cut_cols(0u, mask_param, shift_val)));
        }
        PACK((TTI_STALLWAIT(p_stall::STALL_PACK, p_stall::WAIT_SFPU)));
        pack_reconfig_l1_acc(0);
        pack_reconfig_data_format(CB_P4);
        for (uint32_t j = 0u; j < n; ++j) {
            pack_tile<true>(j, CB_P4, j);
        }
        tile_regs_release();
        cb_pop_front(CB_SC4, 4u);
        cb_push_back(CB_P4, 4u);

        cb_wait_front(CB_P4, 4u);
        reconfig_data_format<SrcOrder::Reverse>(CB_P4, CB_ONES);
        prod_begin<3u>(CB_P4, CB_ONES);
        UNPACK((prod_turned(false)));
        MATH((prod_turned(false)));
        tile_regs_acquire();
        UNPACK(({
            for (uint32_t c = 0u; c < n; ++c) {
                llk_unpack_AB_matmul(CB_P4, CB_ONES, c, 0u, 1u, 1u, 1u);
            }
        }));
        MATH((prod_multiply(n, 1u)));
        tile_regs_commit();
        tile_regs_wait();
        pack_reconfig_data_format(CB_L);
        pack_reconfig_l1_acc(first ? 0 : 1);
        pack_tile<true>(0u, CB_L, u);
        tile_regs_release();

        reconfig_data_format<SrcOrder::Regular>(CB_P4, CB_V_SC);
        mul_bcast_rows_init(CB_P4, CB_V_SC);
        cb_reserve_back(CB_SC4, 4u);
        tile_regs_acquire();
        for (uint32_t j = 0u; j < n; ++j) {
            mul_tiles_bcast_rows(CB_P4, CB_V_SC, j, j, j);
        }
        tile_regs_commit();
        tile_regs_wait();
        pack_reconfig_l1_acc(0);
        pack_reconfig_data_format(CB_SC4);
        for (uint32_t j = 0u; j < n; ++j) {
            pack_tile<true>(j, CB_SC4, j);
        }
        tile_regs_release();
        cb_pop_front(CB_P4, 4u);
        cb_push_back(CB_SC4, 4u);

        cb_wait_front(CB_SC4, 4u);
        reconfig_data_format<SrcOrder::Reverse>(CB_SC4, CB_V_BLK);
        prod_begin<3u>(CB_SC4, CB_V_BLK);
        UNPACK((prod_turned(false)));
        MATH((prod_turned(false)));
        for (uint32_t t = 0u; t < 8u; t += 4u) {
            tile_regs_acquire();
            UNPACK(({
                for (uint32_t c = 0u; c < n; ++c) {
                    llk_unpack_AB_matmul(CB_SC4, CB_V_BLK, c, (c << 3) + t, 4u, 1u, 1u);
                }
            }));
            MATH((prod_multiply(n, 4u)));
            tile_regs_commit();
            tile_regs_wait();
            if (t == 0u) {
                pack_reconfig_data_format(CB_O);
                pack_reconfig_l1_acc(first ? 0 : 1);
            }
            const uint32_t o_base = (u << 3) + t;
            for (uint32_t d = 0u; d < 4u; ++d) {
                pack_tile<true>(d, CB_O, o_base + d);
            }
            tile_regs_release();
        }
        UNPACK((ckernel::unpacker::wait_for_idle()));
        cb_pop_front(CB_SC4, 4u);
    }
    UNPACK((ckernel::unpacker::wait_for_idle()));
    cb_pop_front(CB_K_BLK, 32u);
    cb_pop_front(CB_K_SC, 4u);
    cb_pop_front(CB_V_BLK, 32u);
    cb_pop_front(CB_V_SC, 4u);
}

template <uint32_t KV_MODE, uint32_t HANDS>
static __attribute__((noinline)) void finalize_all_heads(uint32_t valid_rows) {
    cb_wait_front(CB_O, HANDS * 8u);
    cb_wait_front(CB_L, HANDS);
    pack_reconfig_l1_acc(0);
    for (uint32_t u = 0u; u < HANDS; ++u) {
        const uint32_t o_off = u << 3;
        reconfig_data_format_srca(CB_O);
        copy_init(CB_O);
        pack_reconfig_data_format(CB_TMP8);
        cb_reserve_back(CB_TMP8, 8u);
        for (uint32_t t = 0u; t < 8u; t += 2u) {
            tile_regs_acquire();
            copy_tile(CB_O, o_off + t, 0u);
            copy_tile(CB_O, o_off + t + 1u, 1u);
            copy_tile(CB_L, u, 2u);
            MATH((sfp_div_by_l_2(valid_rows)));
            tile_regs_commit();
            tile_regs_wait();
            pack_tile<true>(0u, CB_TMP8, t);
            pack_tile<true>(1u, CB_TMP8, t + 1u);
            tile_regs_release();
        }
        cb_push_back(CB_TMP8, 8u);

        if constexpr (KV_MODE != 0u) {
            cb_wait_front(CB_TMP8, 8u);
            reconfig_data_format<SrcOrder::Reverse>(CB_TMP8, CB_FWHT);
            matmul_init(CB_TMP8, CB_FWHT, 0u);
            pack_reconfig_data_format(CB_TMP8);
            cb_reserve_back(CB_TMP8, 8u);
            for (uint32_t h2 = 0u; h2 < 8u; h2 += 4u) {
                tile_regs_acquire();
                for (uint32_t d = 0u; d < 4u; ++d) {
                    matmul_tiles(CB_TMP8, CB_FWHT, h2 + d, 1u, d);
                }
                tile_regs_commit();
                tile_regs_wait();
                for (uint32_t d = 0u; d < 4u; ++d) {
                    pack_tile<true>(d, CB_TMP8, h2 + d);
                }
                tile_regs_release();
            }
            UNPACK((ckernel::unpacker::wait_for_idle()));
            cb_pop_front(CB_TMP8, 8u);
            cb_push_back(CB_TMP8, 8u);
        }

        cb_wait_front(CB_TMP8, 8u);
        cb_wait_front(CB_GATE, 8u);
        reconfig_data_format_srca(CB_GATE);
        copy_init(CB_GATE);
        pack_reconfig_data_format(CB_OUT);
        cb_reserve_back(CB_OUT, 8u);
        for (uint32_t t = 0u; t < 8u; t += 2u) {
            tile_regs_acquire();
            copy_tile(CB_TMP8, t, 0u);
            copy_tile(CB_TMP8, t + 1u, 1u);
            copy_tile(CB_GATE, t, 2u);
            copy_tile(CB_GATE, t + 1u, 3u);
            MATH((sfp_gate_mul_2()));
            tile_regs_commit();
            tile_regs_wait();
            pack_tile<true>(0u, CB_OUT, t);
            pack_tile<true>(1u, CB_OUT, t + 1u);
            tile_regs_release();
        }
        cb_push_back(CB_OUT, 8u);
        UNPACK((ckernel::unpacker::wait_for_idle()));
        cb_pop_front(CB_TMP8, 8u);
        cb_pop_front(CB_GATE, 8u);
    }
    cb_pop_front(CB_O, HANDS * 8u);
    cb_pop_front(CB_L, HANDS);
}

}

void kernel_main() {
    constexpr uint32_t kvm_qsa = get_compile_time_arg_val(0);
    constexpr uint32_t shift_bits = get_compile_time_arg_val(1);
    constexpr uint32_t HANDS = get_compile_time_arg_val(2);
    constexpr uint32_t KV_MODE = kvm_qsa & 15u;
    constexpr uint32_t USE_QSA = (kvm_qsa >> 4) & 1u;
    constexpr float shift_val = __builtin_bit_cast(float, shift_bits);

    uint32_t mt_rt = get_arg_val<uint32_t>(0);
    uint32_t sync_l1_addr = get_arg_val<uint32_t>(1);
    uint32_t n_jobs = get_arg_val<uint32_t>(2);

    if (n_jobs == 0u) {
        return;
    }

    volatile uint32_t* sp = reinterpret_cast<volatile uint32_t*>(sync_l1_addr);
    uint32_t want = 0u;
    uint32_t packed = sync_recv_compute(sp, want);
    uint32_t m_tokens = sp[2];
    sync_ack_compute(sp, want);

    if (m_tokens > (mt_rt << 5)) {
        m_tokens = mt_rt << 5;
    }
    uint32_t has_part_past = packed & 1u;
    uint32_t rem_past = (packed >> 1) & 31u;
    uint32_t n_full_past = packed >> 6;
    uint32_t past_b4 = n_full_past & ~3u;

    compute_kernel_hw_startup<SrcOrder::Reverse>(CB_Q, CB_K_BLK, CB_O);
    cb_wait_front(CB_ONES, 1u);
    cb_wait_front(CB_W, 8u);
    if constexpr (KV_MODE != 0u) {
        cb_wait_front(CB_FWHT, 2u);
    }

    for (uint32_t ji = 0u; ji < n_jobs; ++ji) {
        uint32_t job = get_arg_val<uint32_t>(3u + ji);
        uint32_t tm = job & 0xFFFFu;
        uint32_t base_t = tm << 5;
        uint32_t rows_in_tm = (m_tokens > base_t) ? (m_tokens - base_t) : 0u;
        if (rows_in_tm > 32u) {
            rows_in_tm = 32u;
        }

        combine_rope_2();
        cb_wait_front(CB_CS_COMB, 2u);
        cb_reserve_back(CB_Q, HANDS * 8u);
        for (uint32_t u = 0u; u < HANDS; ++u) {
            prepare_q_head<KV_MODE>(u << 3);
        }
        cb_push_back(CB_Q, HANDS * 8u);
        cb_pop_front(CB_CS_COMB, 2u);

        cb_wait_front(CB_Q, HANDS * 8u);

        uint32_t n_sel = 0u;
        if constexpr (USE_QSA != 0u) {
            n_sel = sync_recv_compute(sp, want);
            sync_ack_compute(sp, want);
        }

        cb_reserve_back(CB_O, HANDS * 8u);
        cb_reserve_back(CB_L, HANDS);

        PACK((gqa_fp::start(shift_val)));

        if constexpr (KV_MODE == 3u) {
            bool first_batch = true;
            auto do_tq3 = [&](uint32_t n, uint32_t mk, uint32_t mp) {
                run_batch_tq3<HANDS>(n, mk, mp, first_batch, shift_val);
                first_batch = false;
            };
            if (n_sel > 0u) {
                for (uint32_t si = 0u; si < n_sel; si += 4u) {
                    do_tq3(4u, MASK_NONE, 0u);
                }
                if (has_part_past != 0u) {
                    do_tq3(1u, MASK_PARTIAL, rem_past);
                }
                do_tq3(1u, MASK_DIAG, rows_in_tm);
            } else {
                for (uint32_t blk = 0u; blk < past_b4; blk += 4u) {
                    do_tq3(4u, MASK_NONE, 0u);
                }
                if (n_full_past > past_b4) {
                    do_tq3(n_full_past - past_b4, MASK_NONE, 0u);
                }
                if (has_part_past != 0u) {
                    do_tq3(1u, MASK_PARTIAL, rem_past);
                }
                uint32_t cur_b4 = tm & ~3u;
                for (uint32_t tm_k = 0u; tm_k < cur_b4; tm_k += 4u) {
                    do_tq3(4u, MASK_NONE, 0u);
                }
                do_tq3((tm - cur_b4) + 1u, MASK_DIAG, rows_in_tm);
            }
        } else {
            reconfig_data_format<SrcOrder::Reverse>(CB_Q, CB_K_BLK);
            prod_begin<KV_MODE>(CB_Q, CB_K_BLK);
            BatchLook before{};
            bool open = false;
            bool first_batch = true;

            auto do_batch = [&](uint32_t n, uint32_t mk, uint32_t mp) {
                cb_wait_front(CB_K_BLK, 32u);
                BatchLook lk{n, 0u, mk, mp, first_batch};
                for (; lk.u < HANDS; ++lk.u) {
                    score_fast<KV_MODE>(lk, shift_val);
                    if (open) {
                        add_up_fast<HANDS>(before);
                    }
                    before = lk;
                    open = true;
                }
                UNPACK((ckernel::unpacker::wait_for_idle()));
                cb_pop_front(CB_K_BLK, 32u);
                first_batch = false;
            };

            if (n_sel > 0u) {
                for (uint32_t si = 0u; si < n_sel; si += 4u) {
                    do_batch(4u, MASK_NONE, 0u);
                }
                if (has_part_past != 0u) {
                    do_batch(1u, MASK_PARTIAL, rem_past);
                }
                do_batch(1u, MASK_DIAG, rows_in_tm);
            } else {
                for (uint32_t blk = 0u; blk < past_b4; blk += 4u) {
                    do_batch(4u, MASK_NONE, 0u);
                }
                if (n_full_past > past_b4) {
                    do_batch(n_full_past - past_b4, MASK_NONE, 0u);
                }
                if (has_part_past != 0u) {
                    do_batch(1u, MASK_PARTIAL, rem_past);
                }
                uint32_t cur_b4 = tm & ~3u;
                for (uint32_t tm_k = 0u; tm_k < cur_b4; tm_k += 4u) {
                    do_batch(4u, MASK_NONE, 0u);
                }
                do_batch((tm - cur_b4) + 1u, MASK_DIAG, rows_in_tm);
            }
            if (open) {
                add_up_fast<HANDS>(before);
            }
        }

        pack_reconfig_l1_acc(0);
        PACK((gqa_fp::end()));
        cb_push_back(CB_O, HANDS * 8u);
        cb_push_back(CB_L, HANDS);
        cb_pop_front(CB_Q, HANDS * 8u);

        finalize_all_heads<KV_MODE, HANDS>(rows_in_tm);
    }

    cb_pop_front(CB_W, 8u);
    cb_pop_front(CB_ONES, 1u);
    if constexpr (KV_MODE != 0u) {
        cb_pop_front(CB_FWHT, 2u);
    }
}
