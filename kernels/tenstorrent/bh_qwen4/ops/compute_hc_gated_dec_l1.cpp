#include <cstdint>
#include "api/compute/compute_kernel_api.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/common.h"
#include "api/compute/reconfig_data_format.h"
#include "api/compute/tile_move_copy.h"
#include "api/compute/matmul.h"
#include "api/compute/eltwise_binary.h"
#include "api/compute/pack.h"

namespace {

constexpr uint32_t STREAMS = 4u;
constexpr uint32_t RANK = 8u;
constexpr uint32_t PARTS = 64u;

constexpr uint32_t CB_H = tt::CBIndex::c_0;
constexpr uint32_t CB_Y = tt::CBIndex::c_1;
constexpr uint32_t CB_TAKE = tt::CBIndex::c_2;
constexpr uint32_t CB_DOWN0 = tt::CBIndex::c_3;
constexpr uint32_t CB_INJECT = tt::CBIndex::c_4;
constexpr uint32_t CB_UP0 = tt::CBIndex::c_5;
constexpr uint32_t CB_SCALE = tt::CBIndex::c_6;
constexpr uint32_t CB_REDUCE_IN = tt::CBIndex::c_7;
constexpr uint32_t CB_FACTORS = tt::CBIndex::c_8;
constexpr uint32_t CB_Z0 = tt::CBIndex::c_9;
constexpr uint32_t CB_RL = tt::CBIndex::c_10;
constexpr uint32_t CB_DOWN1 = tt::CBIndex::c_11;
constexpr uint32_t CB_UP1 = tt::CBIndex::c_12;
constexpr uint32_t CB_PARTS1 = tt::CBIndex::c_13;
constexpr uint32_t CB_Y_F32 = tt::CBIndex::c_14;
constexpr uint32_t CB_NEW = tt::CBIndex::c_16;
constexpr uint32_t CB_NORMED = tt::CBIndex::c_17;
constexpr uint32_t CB_SQUARES = tt::CBIndex::c_18;
constexpr uint32_t CB_PARTS0 = tt::CBIndex::c_19;
constexpr uint32_t CB_INVERSE = tt::CBIndex::c_20;
constexpr uint32_t CB_MIXED = tt::CBIndex::c_21;
constexpr uint32_t CB_X = tt::CBIndex::c_22;
constexpr uint32_t CB_TAKEN = tt::CBIndex::c_23;
constexpr uint32_t CB_Z1 = tt::CBIndex::c_24;
constexpr uint32_t CB_EXPORT = tt::CBIndex::c_26;
constexpr uint32_t CB_INJ_PART = tt::CBIndex::c_28;
constexpr uint32_t CB_FRESH = tt::CBIndex::c_29;
constexpr uint32_t CB_SAVED = tt::CBIndex::c_30;

template <uint32_t READS, uint32_t TAKES, uint32_t SUM_ROW8>
inline void decode_hc_role_cp(uint32_t& role, uint32_t& id) {
    const uint32_t lx = get_absolute_logical_x();
    const uint32_t ly = get_absolute_logical_y();
    if (lx < 8u && ly < 8u) {
        role = 0u;
        id = (ly << 3) + lx;
        return;
    }
    if constexpr (READS != 0u) {
        constexpr uint32_t sums = RANK + ((TAKES != 0u) ? 1u : 0u);
        if (lx == 8u && ly == 0u) {
            role = 1u;
            id = 0u;
            return;
        }
        if constexpr (SUM_ROW8 != 0u) {
            if (ly == 8u && lx < sums) {
                role = 2u;
                id = lx;
                return;
            }
        } else {
            if (lx == 8u && ly >= 1u && ly <= 7u) {
                role = 2u;
                id = ly - 1u;
                return;
            }
            if (lx == 9u && ly < (sums - 7u)) {
                role = 2u;
                id = 7u + ly;
                return;
            }
        }
    }
    role = 3u;
    id = 0u;
}

#ifdef TRISC_MATH
inline void hc_sfpu_prep() {
    ckernel::addr_mod_t{.srca = {.incr = 0}, .srcb = {.incr = 0}, .dest = {.incr = 0}}.set(ckernel::ADDR_MOD_7);
    TTI_SETRWC(p_setrwc::CLR_NONE, 0, 0, 0, 0, p_setrwc::SET_D);
}

inline void hc_sfpu_restore_l11_and_tid() {
    TTI_SFPLOADI(0, sfpi::SFPLOADI_MOD0_FLOATB, 0xbf80);
    TTI_SFPCONFIG(0, 11, 0);
    TTI_SFPCONFIG(0, 0xf, 1);
}

sfpi_inline sfpi::vFloat hc_f32_load(uint32_t tile, uint32_t i) {
    return sfpi::dst_reg[(tile << 5) + i].mode<sfpi::DataLayout::F32>();
}

sfpi_inline void hc_f32_store(uint32_t tile, uint32_t i, sfpi::vFloat x) {
    sfpi::dst_reg[(tile << 5) + i].mode<sfpi::DataLayout::F32>() = x;
}

sfpi_inline sfpi::vFloat hc_across(sfpi::vFloat x) {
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

sfpi_inline sfpi::vFloat hc_inverse_root(sfpi::vFloat x) {
    sfpi::vFloat y = sfpi::as<sfpi::vFloat>(sfpi::vInt(0x5f1110a0) - sfpi::as<sfpi::vInt>(sfpi::as<sfpi::vUInt>(x) >> 1));
    sfpi::vFloat c = x * y;
    c = c * -y;
    y = y * (2.2825186f + c * (2.2533049f + c));
    c = x * y;
    c = 1.0f - c * y;
    return y * (c * 0.5f) + y;
}

template <uint32_t S>
sfpi_inline sfpi::vFloat hc_of_stream(sfpi::vFloat x) {
    v_if ((sfpi::vConstTileId & 12) != (S << 2)) {
        x = 0.0f;
    }
    v_endif;
    sfpi::vFloat t = sfpi::subvec_shflror1(sfpi::subvec_shflror1(x));
    x += t;
    t = sfpi::subvec_shflror1(sfpi::subvec_shflror1(sfpi::subvec_shflror1(sfpi::subvec_shflror1(x))));
    return x + t;
}

sfpi_inline void hc_store_sq_packed_8(uint32_t g, sfpi::vFloat sq0, sfpi::vFloat sq1, sfpi::vFloat sq2, sfpi::vFloat sq3) {
    sfpi::vFloat p = sq0;
    v_if ((sfpi::vConstTileId & 12) == 4) {
        p = sq1;
    }
    v_endif;
    v_if ((sfpi::vConstTileId & 12) == 8) {
        p = sq2;
    }
    v_endif;
    v_if ((sfpi::vConstTileId & 12) == 12) {
        p = sq3;
    }
    v_endif;
    hc_f32_store(4u, g, p);
}

template <uint32_t IDX, uint32_t BITS>
inline void hc_set_const() {
    TTI_SFPLOADI(0, sfpi::SFPLOADI_MOD0_FLOATA, BITS);
    TTI_SFPCONFIG(0, IDX, 0);
}

template <uint32_t TALL, bool IS_SILU, uint32_t SCALE_BF16, uint32_t TILES>
__attribute__((noinline)) void hc_fast_activate(uint32_t first_tile = 0u) {
    constexpr uint32_t f32 = sfpi::SFPLOAD_MOD0_FMT_FP32;
    constexpr uint32_t zero = p_sfpu::LCONST_0;
    constexpr uint32_t unity = p_sfpu::LCONST_1;
    hc_sfpu_prep();
    _llk_math_eltwise_sfpu_start_(first_tile);
    hc_set_const<11, 0xa88b>();
    hc_set_const<12, 0x300d>();
    hc_set_const<13, 0xa974>();
    hc_set_const<14, 0x3505>();
    TTI_SFPLOADI(6, sfpi::SFPLOADI_MOD0_FLOATA, 0x37d4);
    TTI_SFPLOADI(7, sfpi::SFPLOADI_MOD0_FLOATB, 0x4000);
    TTI_REPLAY(0, 32, 1, 1);
    TTI_SFPLOAD(0, f32, ckernel::ADDR_MOD_7, 0);
    TTI_SFPLOAD(1, f32, ckernel::ADDR_MOD_7, 2);
    TTI_SFPABS(0, 0, 0, 1);
    TTI_SFPABS(0, 1, 1, 1);
    TTI_SFPLOADI(2, sfpi::SFPLOADI_MOD0_FLOATA, 0x1ea9);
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
    TTI_SFPMAD(3, 1, unity, 3, 0);
    TTI_SFPMAD(2, 0, unity, 2, 0);
    TTI_SFPARECIP(0, 3, 5, 0);
    TTI_SFPARECIP(0, 2, 4, 0);
    TTI_SFPMAD(3, 5, 7, 3, 1);
    TTI_SFPMAD(2, 4, 7, 2, 1);
    TTI_SFPMAD(3, 5, unity, 5, 1);
    TTI_SFPMAD(2, 4, unity, 4, 1);
    TTI_SFPLOAD(2, f32, ckernel::ADDR_MOD_7, 0);
    TTI_SFPLOAD(3, f32, ckernel::ADDR_MOD_7, 2);
    if constexpr (IS_SILU) {
        TTI_SFPMAD(0, 4, 2, 2, 0);
        TTI_SFPMAD(1, 5, 3, 3, 0);
        TTI_SFPLOADI(0, sfpi::SFPLOADI_MOD0_FLOATB, SCALE_BF16);
        TTI_SFPMAD(2, 0, zero, 2, 0);
        TTI_SFPMAD(3, 0, zero, 3, 0);
    } else {
        TTI_SFPSETSGN(0, 4, 2, 0);
        TTI_SFPSETSGN(0, 5, 3, 0);
        TTI_SFPLOADI(0, sfpi::SFPLOADI_MOD0_FLOATB, SCALE_BF16);
        TTI_SFPMAD(0, 2, 0, 2, 0);
        TTI_SFPMAD(0, 3, 0, 3, 0);
    }
    TTI_SFPSTORE(2, f32, ckernel::ADDR_MOD_7, 0);
    TTI_SFPSTORE(3, f32, ckernel::ADDR_MOD_7, 2);
    if constexpr (TALL == 32u) {
        for (uint32_t k = 0u; k < 15u; ++k) {
            TTI_INCRWC(0, 4, 0, 0);
            TTI_REPLAY(0, 32, 0, 0);
        }
    } else if constexpr (TALL == 16u) {
        for (uint32_t k = 0u; k < 7u; ++k) {
            TTI_INCRWC(0, 4, 0, 0);
            TTI_REPLAY(0, 32, 0, 0);
        }
    } else {
        TTI_INCRWC(0, 4, 0, 0);
        TTI_REPLAY(0, 32, 0, 0);
        TTI_INCRWC(0, 12, 0, 0);
        TTI_REPLAY(0, 32, 0, 0);
        TTI_INCRWC(0, 4, 0, 0);
        TTI_REPLAY(0, 32, 0, 0);
    }
    for (uint32_t t = 1u; t < TILES; ++t) {
        TTI_STALLWAIT(p_stall::STALL_MATH, p_stall::WAIT_SFPU);
        TTI_STALLWAIT(p_stall::STALL_CFG, p_stall::WAIT_SFPU);
        _llk_math_eltwise_sfpu_start_(first_tile + t);
        TTI_SETRWC(p_setrwc::CLR_NONE, 0, 0, 0, 0, p_setrwc::SET_D);
        TTI_REPLAY(0, 32, 0, 0);
        if constexpr (TALL == 32u) {
            for (uint32_t k = 0u; k < 15u; ++k) {
                TTI_INCRWC(0, 4, 0, 0);
                TTI_REPLAY(0, 32, 0, 0);
            }
        } else if constexpr (TALL == 16u) {
            for (uint32_t k = 0u; k < 7u; ++k) {
                TTI_INCRWC(0, 4, 0, 0);
                TTI_REPLAY(0, 32, 0, 0);
            }
        } else {
            TTI_INCRWC(0, 4, 0, 0);
            TTI_REPLAY(0, 32, 0, 0);
            TTI_INCRWC(0, 12, 0, 0);
            TTI_REPLAY(0, 32, 0, 0);
            TTI_INCRWC(0, 4, 0, 0);
            TTI_REPLAY(0, 32, 0, 0);
        }
    }
    TTI_STALLWAIT(p_stall::STALL_MATH, p_stall::WAIT_SFPU);
    TTI_SETRWC(p_setrwc::CLR_NONE, 0, 0, 0, 0, p_setrwc::SET_D);
    hc_sfpu_restore_l11_and_tid();
    _llk_math_eltwise_sfpu_done_();
}

template <uint32_t S>
FORCE_INLINE void hc_add_gated_pair() {
    constexpr uint32_t f32 = sfpi::SFPLOAD_MOD0_FMT_FP32;
    constexpr uint32_t zero = p_sfpu::LCONST_0;
    constexpr uint32_t unity = p_sfpu::LCONST_1;
    constexpr uint32_t u0 = (4u + S) * 64u;
    constexpr uint32_t u1 = u0 + 2u;
    constexpr uint32_t m0 = S * 64u;
    constexpr uint32_t m1 = m0 + 2u;
    constexpr uint32_t acc6 = (S != 0u) ? 6u : zero;
    constexpr uint32_t acc7 = (S != 0u) ? 7u : zero;
    TTI_SFPLOAD(0, f32, ckernel::ADDR_MOD_7, u0);
    TTI_SFPLOAD(1, f32, ckernel::ADDR_MOD_7, u1);
    TTI_SFPABS(0, 0, 0, 1);
    TTI_SFPABS(0, 1, 1, 1);
    TTI_SFPLOADI(2, sfpi::SFPLOADI_MOD0_FLOATA, 0x1ea9);
    TTI_SFPMAD(2, 1, 11, 3, 0);
    TTI_SFPMAD(2, 0, 11, 2, 0);
    TTI_SFPMAD(3, 1, 12, 3, 0);
    TTI_SFPMAD(2, 0, 12, 2, 0);
    TTI_SFPMAD(3, 1, 13, 3, 0);
    TTI_SFPMAD(2, 0, 13, 2, 0);
    TTI_SFPMAD(3, 1, 14, 3, 0);
    TTI_SFPMAD(2, 0, 14, 2, 0);
    TTI_SFPLOADI(4, sfpi::SFPLOADI_MOD0_FLOATA, 0x37d4);
    TTI_SFPMAD(3, 1, 4, 3, 0);
    TTI_SFPMAD(2, 0, 4, 2, 0);
    TTI_SFPMAD(3, 1, unity, 3, 0);
    TTI_SFPMAD(2, 0, unity, 2, 0);
    TTI_SFPARECIP(0, 3, 5, 0);
    TTI_SFPARECIP(0, 2, 4, 0);
    TTI_SFPLOADI(0, sfpi::SFPLOADI_MOD0_FLOATB, 0x4000);
    TTI_SFPMAD(3, 5, 0, 3, 1);
    TTI_SFPMAD(2, 4, 0, 2, 1);
    TTI_SFPMAD(3, 5, unity, 5, 1);
    TTI_SFPMAD(2, 4, unity, 4, 1);
    TTI_SFPLOAD(0, f32, ckernel::ADDR_MOD_7, u0);
    TTI_SFPLOAD(1, f32, ckernel::ADDR_MOD_7, u1);
    TTI_SFPSETSGN(0, 4, 0, 0);
    TTI_SFPSETSGN(0, 5, 1, 0);
    TTI_SFPLOAD(2, f32, ckernel::ADDR_MOD_7, m0);
    TTI_SFPLOAD(3, f32, ckernel::ADDR_MOD_7, m1);
    TTI_SFPMAD(0, 2, acc6, 6, 0);
    TTI_SFPMAD(1, 3, acc7, 7, 0);
    TTI_SFPMAD(unity, 2, 6, 6, 0);
    TTI_SFPMAD(unity, 3, 7, 7, 0);
}

template <uint32_t TALL, uint32_t SCALE_BF16>
__attribute__((noinline)) void hc_activate_dot4() {
    constexpr uint32_t f32 = sfpi::SFPLOAD_MOD0_FMT_FP32;
    constexpr uint32_t zero = p_sfpu::LCONST_0;
    constexpr uint32_t N_PAIRS = TALL >> 1;
    hc_sfpu_prep();
    _llk_math_eltwise_sfpu_start_(0);
    hc_set_const<11, 0xa88b>();
    hc_set_const<12, 0x300d>();
    hc_set_const<13, 0xa974>();
    hc_set_const<14, 0x3505>();
    for (uint32_t p = 0u; p < N_PAIRS; ++p) {
        hc_add_gated_pair<0u>();
        hc_add_gated_pair<1u>();
        hc_add_gated_pair<2u>();
        hc_add_gated_pair<3u>();
        TTI_SFPLOADI(0, sfpi::SFPLOADI_MOD0_FLOATB, SCALE_BF16);
        TTI_SFPMAD(6, 0, zero, 6, 0);
        TTI_SFPMAD(7, 0, zero, 7, 0);
        TTI_SFPSTORE(6, f32, ckernel::ADDR_MOD_7, 0);
        TTI_SFPSTORE(7, f32, ckernel::ADDR_MOD_7, 2);
        if constexpr (TALL == 32u || TALL == 16u) {
            if (p + 1u < N_PAIRS) {
                TTI_INCRWC(0, 4, 0, 0);
            }
        } else {
            if (p == 0u || p == 2u) {
                TTI_INCRWC(0, 4, 0, 0);
            } else if (p == 1u) {
                TTI_INCRWC(0, 12, 0, 0);
            }
        }
    }
    TTI_STALLWAIT(p_stall::STALL_MATH, p_stall::WAIT_SFPU);
    TTI_SETRWC(p_setrwc::CLR_NONE, 0, 0, 0, 0, p_setrwc::SET_D);
    hc_sfpu_restore_l11_and_tid();
    _llk_math_eltwise_sfpu_done_();
}

template <uint32_t TALL, uint32_t DST_Y0, uint32_t DST_Y1, uint32_t DST_G>
__attribute__((noinline)) void hc_bcast_col0_fma() {
    constexpr uint32_t GROUPS = TALL >> 2;
    hc_sfpu_prep();
    _llk_math_eltwise_sfpu_start_(0);
    hc_sfpu_restore_l11_and_tid();
    for (uint32_t g = 0u; g < GROUPS; ++g) {
        const uint32_t v = ((g & 4u) << 2) | ((g & 3u) << 1);
        sfpi::vFloat gv = hc_f32_load(DST_G, v);
        v_if ((sfpi::vConstTileId & 14) != 0) {
            gv = 0.0f;
        }
        v_endif;
        gv = hc_across(gv);
        hc_f32_store(DST_Y0, v, hc_f32_load(DST_Y0, v) + gv * hc_f32_load(DST_Y1, v));
        hc_f32_store(DST_Y0, v + 1u, hc_f32_load(DST_Y0, v + 1u) + gv * hc_f32_load(DST_Y1, v + 1u));
        hc_f32_store(DST_Y0, v + 8u, hc_f32_load(DST_Y0, v + 8u) + gv * hc_f32_load(DST_Y1, v + 8u));
        hc_f32_store(DST_Y0, v + 9u, hc_f32_load(DST_Y0, v + 9u) + gv * hc_f32_load(DST_Y1, v + 9u));
    }
    TTI_STALLWAIT(p_stall::STALL_MATH, p_stall::WAIT_SFPU);
    _llk_math_eltwise_sfpu_done_();
}

template <uint32_t TALL>
__attribute__((noinline)) void hc_squares_same_to_tile4() {
    constexpr uint32_t GROUPS = TALL >> 2;
    hc_sfpu_prep();
    _llk_math_eltwise_sfpu_start_(0);
    hc_sfpu_restore_l11_and_tid();
    for (uint32_t g = 0u; g < GROUPS; ++g) {
        const uint32_t v = ((g & 4u) << 2) | ((g & 3u) << 1);
        const sfpi::vFloat x0 = hc_f32_load(0u, v);
        const sfpi::vFloat x1 = hc_f32_load(0u, v + 1u);
        const sfpi::vFloat x2 = hc_f32_load(0u, v + 8u);
        const sfpi::vFloat x3 = hc_f32_load(0u, v + 9u);
        sfpi::vFloat sq = x0 * x0;
        sq += x1 * x1;
        sq += x2 * x2;
        sq += x3 * x3;
        hc_f32_store(4u, g, hc_across(sq));
    }
    TTI_STALLWAIT(p_stall::STALL_MATH, p_stall::WAIT_SFPU);
    _llk_math_eltwise_sfpu_done_();
}

template <uint32_t TALL>
__attribute__((noinline)) void hc_squares_4_to_tile4() {
    constexpr uint32_t GROUPS = TALL >> 2;
    hc_sfpu_prep();
    _llk_math_eltwise_sfpu_start_(0);
    hc_sfpu_restore_l11_and_tid();
    for (uint32_t g = 0u; g < GROUPS; ++g) {
        const uint32_t v = ((g & 4u) << 2) | ((g & 3u) << 1);
        auto sq_of = [&](uint32_t s) -> sfpi::vFloat {
            const sfpi::vFloat x0 = hc_f32_load(s, v);
            sfpi::vFloat sq = x0 * x0;
            const sfpi::vFloat x1 = hc_f32_load(s, v + 1u);
            sq += x1 * x1;
            const sfpi::vFloat x2 = hc_f32_load(s, v + 8u);
            sq += x2 * x2;
            const sfpi::vFloat x3 = hc_f32_load(s, v + 9u);
            sq += x3 * x3;
            return hc_across(sq);
        };
        hc_store_sq_packed_8(g, sq_of(0u), sq_of(1u), sq_of(2u), sq_of(3u));
    }
    TTI_STALLWAIT(p_stall::STALL_MATH, p_stall::WAIT_SFPU);
    _llk_math_eltwise_sfpu_done_();
}

template <uint32_t TALL, bool COMPUTE_SQ>
__attribute__((noinline)) void hc_add1_and_squares() {
    constexpr uint32_t GROUPS = TALL >> 2;
    hc_sfpu_prep();
    _llk_math_eltwise_sfpu_start_(0);
    hc_sfpu_restore_l11_and_tid();
    for (uint32_t g = 0u; g < GROUPS; ++g) {
        const uint32_t v = ((g & 4u) << 2) | ((g & 3u) << 1);
        const auto upd_one = [&](uint32_t s, sfpi::vFloat ts) {
            hc_f32_store(s, v, hc_f32_load(s, v) + ts * hc_f32_load(4u, v));
            hc_f32_store(s, v + 1u, hc_f32_load(s, v + 1u) + ts * hc_f32_load(4u, v + 1u));
            hc_f32_store(s, v + 8u, hc_f32_load(s, v + 8u) + ts * hc_f32_load(4u, v + 8u));
            hc_f32_store(s, v + 9u, hc_f32_load(s, v + 9u) + ts * hc_f32_load(4u, v + 9u));
        };
        upd_one(0u, hc_of_stream<0u>(hc_f32_load(5u, v)));
        upd_one(1u, hc_of_stream<1u>(hc_f32_load(5u, v)));
        upd_one(2u, hc_of_stream<2u>(hc_f32_load(5u, v)));
        upd_one(3u, hc_of_stream<3u>(hc_f32_load(5u, v)));
        if constexpr (COMPUTE_SQ) {
            auto sq_of = [&](uint32_t s) -> sfpi::vFloat {
                const sfpi::vFloat x0 = hc_f32_load(s, v);
                sfpi::vFloat sq = x0 * x0;
                const sfpi::vFloat x1 = hc_f32_load(s, v + 1u);
                sq += x1 * x1;
                const sfpi::vFloat x2 = hc_f32_load(s, v + 8u);
                sq += x2 * x2;
                const sfpi::vFloat x3 = hc_f32_load(s, v + 9u);
                sq += x3 * x3;
                return hc_across(sq);
            };
            hc_store_sq_packed_8(g, sq_of(0u), sq_of(1u), sq_of(2u), sq_of(3u));
        }
    }
    TTI_STALLWAIT(p_stall::STALL_MATH, p_stall::WAIT_SFPU);
    _llk_math_eltwise_sfpu_done_();
}

template <uint32_t TALL, bool COMPUTE_SQ>
__attribute__((noinline)) void hc_add2_and_squares() {
    constexpr uint32_t GROUPS = TALL >> 2;
    hc_sfpu_prep();
    _llk_math_eltwise_sfpu_start_(0);
    hc_sfpu_restore_l11_and_tid();
    for (uint32_t g = 0u; g < GROUPS; ++g) {
        const uint32_t v = ((g & 4u) << 2) | ((g & 3u) << 1);
        const auto upd_one = [&](uint32_t s, sfpi::vFloat tsa, sfpi::vFloat tsb) {
            hc_f32_store(s, v, hc_f32_load(s, v) + tsa * hc_f32_load(4u, v) + tsb * hc_f32_load(6u, v));
            hc_f32_store(s, v + 1u, hc_f32_load(s, v + 1u) + tsa * hc_f32_load(4u, v + 1u) + tsb * hc_f32_load(6u, v + 1u));
            hc_f32_store(s, v + 8u, hc_f32_load(s, v + 8u) + tsa * hc_f32_load(4u, v + 8u) + tsb * hc_f32_load(6u, v + 8u));
            hc_f32_store(s, v + 9u, hc_f32_load(s, v + 9u) + tsa * hc_f32_load(4u, v + 9u) + tsb * hc_f32_load(6u, v + 9u));
        };
        upd_one(0u, hc_of_stream<0u>(hc_f32_load(5u, v)), hc_of_stream<0u>(hc_f32_load(7u, v)));
        upd_one(1u, hc_of_stream<1u>(hc_f32_load(5u, v)), hc_of_stream<1u>(hc_f32_load(7u, v)));
        upd_one(2u, hc_of_stream<2u>(hc_f32_load(5u, v)), hc_of_stream<2u>(hc_f32_load(7u, v)));
        upd_one(3u, hc_of_stream<3u>(hc_f32_load(5u, v)), hc_of_stream<3u>(hc_f32_load(7u, v)));
        if constexpr (COMPUTE_SQ) {
            auto sq_of = [&](uint32_t s) -> sfpi::vFloat {
                const sfpi::vFloat x0 = hc_f32_load(s, v);
                sfpi::vFloat sq = x0 * x0;
                const sfpi::vFloat x1 = hc_f32_load(s, v + 1u);
                sq += x1 * x1;
                const sfpi::vFloat x2 = hc_f32_load(s, v + 8u);
                sq += x2 * x2;
                const sfpi::vFloat x3 = hc_f32_load(s, v + 9u);
                sq += x3 * x3;
                return hc_across(sq);
            };
            hc_store_sq_packed_8(g, sq_of(0u), sq_of(1u), sq_of(2u), sq_of(3u));
        }
    }
    TTI_STALLWAIT(p_stall::STALL_MATH, p_stall::WAIT_SFPU);
    _llk_math_eltwise_sfpu_done_();
}

template <uint32_t TALL>
__attribute__((noinline)) void hc_norm_4() {
    constexpr uint32_t GROUPS = TALL >> 2;
    hc_sfpu_prep();
    _llk_math_eltwise_sfpu_start_(0);
    hc_sfpu_restore_l11_and_tid();
    for (uint32_t g = 0u; g < GROUPS; ++g) {
        const uint32_t v = ((g & 4u) << 2) | ((g & 3u) << 1);
        const uint32_t fv = (TALL == 32u) ? ((g < 4u) ? (g << 1) : (8u + ((g - 4u) << 1))) : (g << 1);
        const auto mul_one = [&](uint32_t s, sfpi::vFloat fs) {
            hc_f32_store(s, v, hc_f32_load(s, v) * fs);
            hc_f32_store(s, v + 1u, hc_f32_load(s, v + 1u) * fs);
            hc_f32_store(s, v + 8u, hc_f32_load(s, v + 8u) * fs);
            hc_f32_store(s, v + 9u, hc_f32_load(s, v + 9u) * fs);
        };
        mul_one(0u, hc_of_stream<0u>(hc_f32_load(4u, fv)));
        mul_one(1u, hc_of_stream<1u>(hc_f32_load(4u, fv)));
        mul_one(2u, hc_of_stream<2u>(hc_f32_load(4u, fv)));
        mul_one(3u, hc_of_stream<3u>(hc_f32_load(4u, fv)));
    }
    TTI_STALLWAIT(p_stall::STALL_MATH, p_stall::WAIT_SFPU);
    _llk_math_eltwise_sfpu_done_();
}

template <uint32_t TALL>
__attribute__((noinline)) void hc_sum4_tiles_to_0() {
    constexpr uint32_t GROUPS = TALL >> 2;
    hc_sfpu_prep();
    _llk_math_eltwise_sfpu_start_(0);
    for (uint32_t g = 0u; g < GROUPS; ++g) {
        const uint32_t v = ((g & 4u) << 2) | ((g & 3u) << 1);
        const uint32_t idx[4] = {v, v + 1u, v + 8u, v + 9u};
        for (uint32_t k = 0u; k < 4u; ++k) {
            const uint32_t i = idx[k];
            const sfpi::vFloat s = (hc_f32_load(0u, i) + hc_f32_load(1u, i)) +
                                   (hc_f32_load(2u, i) + hc_f32_load(3u, i));
            hc_f32_store(0u, i, s);
        }
    }
    TTI_STALLWAIT(p_stall::STALL_MATH, p_stall::WAIT_SFPU);
    _llk_math_eltwise_sfpu_done_();
}

template <uint32_t TALL>
__attribute__((noinline)) void hc_sum4_fold_f1_to_f0() {
    constexpr uint32_t GROUPS = TALL >> 2;
    hc_sfpu_prep();
    _llk_math_eltwise_sfpu_start_(0);
    for (uint32_t g = 0u; g < GROUPS; ++g) {
        const uint32_t v = ((g & 4u) << 2) | ((g & 3u) << 1);
        for (uint32_t o = 0u; o < 2u; ++o) {
            const uint32_t i0 = v + o;
            const uint32_t i1 = i0 + 8u;
            sfpi::vFloat s = (hc_f32_load(0u, i0) + hc_f32_load(1u, i0)) +
                             (hc_f32_load(2u, i0) + hc_f32_load(3u, i0));
            s += (hc_f32_load(0u, i1) + hc_f32_load(1u, i1)) +
                 (hc_f32_load(2u, i1) + hc_f32_load(3u, i1));
            hc_f32_store(0u, i0, s);
            hc_f32_store(0u, i1, 0.0f);
        }
    }
    TTI_STALLWAIT(p_stall::STALL_MATH, p_stall::WAIT_SFPU);
    _llk_math_eltwise_sfpu_done_();
}

template <uint32_t TALL, uint32_t S>
FORCE_INLINE void hc_scale_one_stream() {
    constexpr uint32_t f32 = sfpi::SFPLOAD_MOD0_FMT_FP32;
    constexpr uint32_t zero = p_sfpu::LCONST_0;
    constexpr uint32_t LO_GROUPS = (TALL == 8u) ? 2u : 4u;
    constexpr uint32_t sb = S * 4u;
    constexpr uint32_t db = S * 64u;
    TTI_SETRWC(p_setrwc::CLR_NONE, 0, 0, 0, 0, p_setrwc::SET_D);
    TTI_SFPLOAD(0, f32, ckernel::ADDR_MOD_7, 256u + sb);
    TTI_SFPLOAD(1, f32, ckernel::ADDR_MOD_7, 258u + sb);
    TTI_SFPLOAD(2, f32, ckernel::ADDR_MOD_7, 272u + sb);
    TTI_SFPLOAD(3, f32, ckernel::ADDR_MOD_7, 274u + sb);
    for (uint32_t gr = 0u; gr < LO_GROUPS; ++gr) {
        TTI_SFPLOAD(4, f32, ckernel::ADDR_MOD_7, db);
        TTI_SFPLOAD(5, f32, ckernel::ADDR_MOD_7, db + 2u);
        TTI_SFPLOAD(6, f32, ckernel::ADDR_MOD_7, db + 16u);
        TTI_SFPLOAD(7, f32, ckernel::ADDR_MOD_7, db + 18u);
        TTI_SFPMAD(4, 0, zero, 4, 0);
        TTI_SFPMAD(5, 1, zero, 5, 0);
        TTI_SFPMAD(6, 2, zero, 6, 0);
        TTI_SFPMAD(7, 3, zero, 7, 0);
        TTI_SFPSTORE(4, f32, ckernel::ADDR_MOD_7, db);
        TTI_SFPSTORE(5, f32, ckernel::ADDR_MOD_7, db + 2u);
        TTI_SFPSTORE(6, f32, ckernel::ADDR_MOD_7, db + 16u);
        TTI_SFPSTORE(7, f32, ckernel::ADDR_MOD_7, db + 18u);
        if (gr + 1u < LO_GROUPS) {
            TTI_INCRWC(0, 4, 0, 0);
        }
    }
    if constexpr (TALL == 32u) {
        TTI_SETRWC(p_setrwc::CLR_NONE, 0, 0, 0, 0, p_setrwc::SET_D);
        for (uint32_t gr = 0u; gr < 4u; ++gr) {
            TTI_SFPLOAD(4, f32, ckernel::ADDR_MOD_7, db + 32u);
            TTI_SFPLOAD(5, f32, ckernel::ADDR_MOD_7, db + 34u);
            TTI_SFPLOAD(6, f32, ckernel::ADDR_MOD_7, db + 48u);
            TTI_SFPLOAD(7, f32, ckernel::ADDR_MOD_7, db + 50u);
            TTI_SFPMAD(4, 0, zero, 4, 0);
            TTI_SFPMAD(5, 1, zero, 5, 0);
            TTI_SFPMAD(6, 2, zero, 6, 0);
            TTI_SFPMAD(7, 3, zero, 7, 0);
            TTI_SFPSTORE(4, f32, ckernel::ADDR_MOD_7, db + 32u);
            TTI_SFPSTORE(5, f32, ckernel::ADDR_MOD_7, db + 34u);
            TTI_SFPSTORE(6, f32, ckernel::ADDR_MOD_7, db + 48u);
            TTI_SFPSTORE(7, f32, ckernel::ADDR_MOD_7, db + 50u);
            if (gr + 1u < 4u) {
                TTI_INCRWC(0, 4, 0, 0);
            }
        }
    }
}

template <uint32_t TALL>
__attribute__((noinline)) void hc_scale_normed_and_zero4() {
    constexpr uint32_t f32 = sfpi::SFPLOAD_MOD0_FMT_FP32;
    constexpr uint32_t zero = p_sfpu::LCONST_0;
    constexpr uint32_t LO_GROUPS = (TALL == 8u) ? 2u : 4u;
    hc_sfpu_prep();
    _llk_math_eltwise_sfpu_start_(0);
    TTI_SFPLOAD(0, f32, ckernel::ADDR_MOD_7, 256u);
    TTI_SFPLOAD(1, f32, ckernel::ADDR_MOD_7, 256u);
    TTI_SFPLOAD(2, f32, ckernel::ADDR_MOD_7, 256u);
    TTI_SFPLOAD(3, f32, ckernel::ADDR_MOD_7, 256u);
    TTI_SFPLOAD(4, f32, ckernel::ADDR_MOD_7, 258u);
    TTI_SFPLOAD(5, f32, ckernel::ADDR_MOD_7, 258u);
    TTI_SFPLOAD(6, f32, ckernel::ADDR_MOD_7, 258u);
    TTI_SFPLOAD(7, f32, ckernel::ADDR_MOD_7, 258u);
    TTI_SFPTRANSP(0, 0, 0, 0);
    TTI_SFPSTORE(0, f32, ckernel::ADDR_MOD_7, 256u);
    TTI_SFPSTORE(1, f32, ckernel::ADDR_MOD_7, 260u);
    TTI_SFPSTORE(2, f32, ckernel::ADDR_MOD_7, 264u);
    TTI_SFPSTORE(3, f32, ckernel::ADDR_MOD_7, 268u);
    TTI_SFPSTORE(4, f32, ckernel::ADDR_MOD_7, 258u);
    TTI_SFPSTORE(5, f32, ckernel::ADDR_MOD_7, 262u);
    TTI_SFPSTORE(6, f32, ckernel::ADDR_MOD_7, 266u);
    TTI_SFPSTORE(7, f32, ckernel::ADDR_MOD_7, 270u);
    TTI_SFPLOAD(0, f32, ckernel::ADDR_MOD_7, 272u);
    TTI_SFPLOAD(1, f32, ckernel::ADDR_MOD_7, 272u);
    TTI_SFPLOAD(2, f32, ckernel::ADDR_MOD_7, 272u);
    TTI_SFPLOAD(3, f32, ckernel::ADDR_MOD_7, 272u);
    TTI_SFPLOAD(4, f32, ckernel::ADDR_MOD_7, 274u);
    TTI_SFPLOAD(5, f32, ckernel::ADDR_MOD_7, 274u);
    TTI_SFPLOAD(6, f32, ckernel::ADDR_MOD_7, 274u);
    TTI_SFPLOAD(7, f32, ckernel::ADDR_MOD_7, 274u);
    TTI_SFPTRANSP(0, 0, 0, 0);
    TTI_SFPSTORE(0, f32, ckernel::ADDR_MOD_7, 272u);
    TTI_SFPSTORE(1, f32, ckernel::ADDR_MOD_7, 276u);
    TTI_SFPSTORE(2, f32, ckernel::ADDR_MOD_7, 280u);
    TTI_SFPSTORE(3, f32, ckernel::ADDR_MOD_7, 284u);
    TTI_SFPSTORE(4, f32, ckernel::ADDR_MOD_7, 274u);
    TTI_SFPSTORE(5, f32, ckernel::ADDR_MOD_7, 278u);
    TTI_SFPSTORE(6, f32, ckernel::ADDR_MOD_7, 282u);
    TTI_SFPSTORE(7, f32, ckernel::ADDR_MOD_7, 286u);
    hc_scale_one_stream<TALL, 0u>();
    hc_scale_one_stream<TALL, 1u>();
    hc_scale_one_stream<TALL, 2u>();
    hc_scale_one_stream<TALL, 3u>();
    TTI_SETRWC(p_setrwc::CLR_NONE, 0, 0, 0, 0, p_setrwc::SET_D);
    for (uint32_t gr = 0u; gr < LO_GROUPS; ++gr) {
        TTI_SFPSTORE(zero, f32, ckernel::ADDR_MOD_7, 256u);
        TTI_SFPSTORE(zero, f32, ckernel::ADDR_MOD_7, 258u);
        TTI_SFPSTORE(zero, f32, ckernel::ADDR_MOD_7, 272u);
        TTI_SFPSTORE(zero, f32, ckernel::ADDR_MOD_7, 274u);
        TTI_SFPSTORE(zero, f32, ckernel::ADDR_MOD_7, 320u);
        TTI_SFPSTORE(zero, f32, ckernel::ADDR_MOD_7, 322u);
        TTI_SFPSTORE(zero, f32, ckernel::ADDR_MOD_7, 336u);
        TTI_SFPSTORE(zero, f32, ckernel::ADDR_MOD_7, 338u);
        TTI_SFPSTORE(zero, f32, ckernel::ADDR_MOD_7, 384u);
        TTI_SFPSTORE(zero, f32, ckernel::ADDR_MOD_7, 386u);
        TTI_SFPSTORE(zero, f32, ckernel::ADDR_MOD_7, 400u);
        TTI_SFPSTORE(zero, f32, ckernel::ADDR_MOD_7, 402u);
        TTI_SFPSTORE(zero, f32, ckernel::ADDR_MOD_7, 448u);
        TTI_SFPSTORE(zero, f32, ckernel::ADDR_MOD_7, 450u);
        TTI_SFPSTORE(zero, f32, ckernel::ADDR_MOD_7, 464u);
        TTI_SFPSTORE(zero, f32, ckernel::ADDR_MOD_7, 466u);
        if (gr + 1u < LO_GROUPS) {
            TTI_INCRWC(0, 4, 0, 0);
        }
    }
    if constexpr (TALL == 32u) {
        TTI_SETRWC(p_setrwc::CLR_NONE, 0, 0, 0, 0, p_setrwc::SET_D);
        for (uint32_t gr = 0u; gr < 4u; ++gr) {
            TTI_SFPSTORE(zero, f32, ckernel::ADDR_MOD_7, 288u);
            TTI_SFPSTORE(zero, f32, ckernel::ADDR_MOD_7, 290u);
            TTI_SFPSTORE(zero, f32, ckernel::ADDR_MOD_7, 304u);
            TTI_SFPSTORE(zero, f32, ckernel::ADDR_MOD_7, 306u);
            TTI_SFPSTORE(zero, f32, ckernel::ADDR_MOD_7, 352u);
            TTI_SFPSTORE(zero, f32, ckernel::ADDR_MOD_7, 354u);
            TTI_SFPSTORE(zero, f32, ckernel::ADDR_MOD_7, 368u);
            TTI_SFPSTORE(zero, f32, ckernel::ADDR_MOD_7, 370u);
            TTI_SFPSTORE(zero, f32, ckernel::ADDR_MOD_7, 416u);
            TTI_SFPSTORE(zero, f32, ckernel::ADDR_MOD_7, 418u);
            TTI_SFPSTORE(zero, f32, ckernel::ADDR_MOD_7, 432u);
            TTI_SFPSTORE(zero, f32, ckernel::ADDR_MOD_7, 434u);
            TTI_SFPSTORE(zero, f32, ckernel::ADDR_MOD_7, 480u);
            TTI_SFPSTORE(zero, f32, ckernel::ADDR_MOD_7, 482u);
            TTI_SFPSTORE(zero, f32, ckernel::ADDR_MOD_7, 496u);
            TTI_SFPSTORE(zero, f32, ckernel::ADDR_MOD_7, 498u);
            if (gr + 1u < 4u) {
                TTI_INCRWC(0, 4, 0, 0);
            }
        }
    }
    TTI_STALLWAIT(p_stall::STALL_MATH, p_stall::WAIT_SFPU);
    TTI_SETRWC(p_setrwc::CLR_NONE, 0, 0, 0, 0, p_setrwc::SET_D);
    _llk_math_eltwise_sfpu_done_();
}

template <uint32_t TALL, uint32_t INV_D_BITS, uint32_t EPS_BITS>
__attribute__((noinline)) void hc_invert_rms_packed() {
    constexpr float inv_d = __builtin_bit_cast(float, INV_D_BITS);
    constexpr float eps = __builtin_bit_cast(float, EPS_BITS);
    constexpr uint32_t GROUPS = TALL >> 2;
    hc_sfpu_prep();
    _llk_math_eltwise_sfpu_start_(0);
    hc_sfpu_restore_l11_and_tid();
    for (uint32_t g = 0u; g < GROUPS; ++g) {
        const uint32_t v0 = g;
        const uint32_t v1 = (TALL == 32u) ? (g + 8u) : (g + GROUPS);
        const uint32_t v2 = (TALL == 32u) ? (g + 16u) : (g + 8u);
        const uint32_t v3 = (TALL == 32u) ? (g + 24u) : (g + 8u + GROUPS);
        sfpi::vFloat sum = (hc_f32_load(0u, v0) + hc_f32_load(1u, v0)) + (hc_f32_load(2u, v0) + hc_f32_load(3u, v0));
        sum += (hc_f32_load(0u, v1) + hc_f32_load(1u, v1)) + (hc_f32_load(2u, v1) + hc_f32_load(3u, v1));
        sum += (hc_f32_load(0u, v2) + hc_f32_load(1u, v2)) + (hc_f32_load(2u, v2) + hc_f32_load(3u, v2));
        sum += (hc_f32_load(0u, v3) + hc_f32_load(1u, v3)) + (hc_f32_load(2u, v3) + hc_f32_load(3u, v3));
        const sfpi::vFloat inv = hc_inverse_root(sum * inv_d + eps);
        if constexpr (TALL == 32u) {
            const uint32_t d = (g < 4u) ? (g << 1) : (8u + ((g - 4u) << 1));
            hc_f32_store(4u, d, inv);
            hc_f32_store(4u, d + 1u, inv);
        } else {
            const uint32_t d = g << 1;
            hc_f32_store(4u, d, inv);
            hc_f32_store(4u, d + 1u, inv);
            hc_f32_store(4u, d + 8u, 0.0f);
            hc_f32_store(4u, d + 9u, 0.0f);
        }
    }
    TTI_STALLWAIT(p_stall::STALL_MATH, p_stall::WAIT_SFPU);
    _llk_math_eltwise_sfpu_done_();
}
#endif

inline void copy_from(uint32_t cb) {
    reconfig_full_operand_srca(cb);
    copy_init(cb);
}

template <
    uint32_t UPDATE_MODE,
    uint32_t YS,
    uint32_t STORES_L1,
    uint32_t EXPORT_BF16,
    uint32_t READS,
    uint32_t TAKES,
    uint32_t HAS_SH_GATED,
    uint32_t EPS_BITS,
    uint32_t INV_D_BITS,
    uint32_t INV_M_BITS,
    uint32_t TALL
>
struct GatedDecL1Compute {
    static_assert(TALL == 8u || TALL == 16u || TALL == 32u);
    static constexpr bool ADDS = (UPDATE_MODE == 1u);
    static constexpr bool BEGINS = (UPDATE_MODE == 2u);
    static constexpr uint32_t TAKE_CNT = (HAS_SH_GATED != 0u) ? (YS - 1u) : YS;
    static constexpr uint32_t HALF_INV_M_BF16 = (((INV_M_BITS >> 23) - 1u) << 7) | ((INV_M_BITS >> 16) & 0x7Fu);

    inline void write_step() {
        if constexpr (ADDS) {
            if constexpr (HAS_SH_GATED == 0u) {
                cb_wait_front(CB_Y, YS);
                cb_wait_front(CB_H, STREAMS);
                cb_wait_front(CB_TAKE, TAKE_CNT);
                cb_reserve_back(CB_NEW, STREAMS);
                if constexpr (READS != 0u) {
                    cb_reserve_back(CB_SQUARES, 1u);
                }
                if constexpr (EXPORT_BF16 != 0u) {
                    cb_reserve_back(CB_EXPORT, STREAMS);
                }
                tile_regs_acquire();
                copy_from(CB_Y);
                copy_tile(CB_Y, 0u, 4u);
                if constexpr (YS >= 2u) {
                    copy_tile(CB_Y, 1u, 6u);
                }
                copy_from(CB_H);
                for (uint32_t s = 0u; s < STREAMS; ++s) {
                    copy_tile(CB_H, s, s);
                }
                copy_from(CB_TAKE);
                copy_tile(CB_TAKE, 0u, 5u);
                if constexpr (TAKE_CNT >= 2u) {
                    copy_tile(CB_TAKE, 1u, 7u);
                    MATH((hc_add2_and_squares<TALL, READS != 0u>()));
                } else {
                    MATH((hc_add1_and_squares<TALL, READS != 0u>()));
                }
                tile_regs_commit();
                tile_regs_wait();
                if constexpr (READS != 0u) {
                    pack_tile<true>(4u, CB_SQUARES, 0u);
                    cb_push_back(CB_SQUARES, 1u);
                }
                for (uint32_t s = 0u; s < STREAMS; ++s) {
                    pack_tile<true>(s, CB_NEW, s);
                }
                if constexpr (EXPORT_BF16 != 0u) {
                    pack_reconfig_data_format(CB_EXPORT);
                    for (uint32_t s = 0u; s < STREAMS; ++s) {
                        pack_tile<true>(s, CB_EXPORT, s);
                    }
                }
                tile_regs_release();
                cb_push_back(CB_NEW, STREAMS);
                if constexpr (STORES_L1 != 0u && READS != 0u) {
                    cb_reserve_back(CB_FRESH, 1u);
                    cb_push_back(CB_FRESH, 1u);
                }
                if constexpr (EXPORT_BF16 != 0u) {
                    cb_push_back(CB_EXPORT, STREAMS);
                }
                cb_pop_front(CB_Y, YS);
                cb_pop_front(CB_TAKE, TAKE_CNT);
                cb_pop_front(CB_H, STREAMS);
                return;
            }

            if constexpr (YS == 2u) {
                cb_wait_front(CB_Y, 2u);
                cb_wait_front(CB_RL, 1u);
                cb_wait_front(CB_H, STREAMS);
                cb_wait_front(CB_TAKE, 1u);
                cb_reserve_back(CB_NEW, STREAMS);
                if constexpr (READS != 0u) {
                    cb_reserve_back(CB_SQUARES, 1u);
                }
                if constexpr (EXPORT_BF16 != 0u) {
                    cb_reserve_back(CB_EXPORT, STREAMS);
                }
                tile_regs_acquire();
                copy_from(CB_Y);
                copy_tile(CB_Y, 0u, 4u);
                copy_tile(CB_Y, 1u, 6u);
                copy_from(CB_RL);
                copy_tile(CB_RL, 0u, 7u);
                copy_from(CB_H);
                for (uint32_t s = 0u; s < STREAMS; ++s) {
                    copy_tile(CB_H, s, s);
                }
                copy_from(CB_TAKE);
                copy_tile(CB_TAKE, 0u, 5u);
                MATH((hc_fast_activate<TALL, false, 0x3F00u, 1u>(7u)));
                MATH((hc_bcast_col0_fma<TALL, 4u, 6u, 7u>()));
                MATH((hc_add1_and_squares<TALL, READS != 0u>()));
                tile_regs_commit();
                tile_regs_wait();
                if constexpr (READS != 0u) {
                    pack_tile<true>(4u, CB_SQUARES, 0u);
                    cb_push_back(CB_SQUARES, 1u);
                }
                for (uint32_t s = 0u; s < STREAMS; ++s) {
                    pack_tile<true>(s, CB_NEW, s);
                }
                if constexpr (EXPORT_BF16 != 0u) {
                    pack_reconfig_data_format(CB_EXPORT);
                    for (uint32_t s = 0u; s < STREAMS; ++s) {
                        pack_tile<true>(s, CB_EXPORT, s);
                    }
                }
                tile_regs_release();
                cb_push_back(CB_NEW, STREAMS);
                if constexpr (STORES_L1 != 0u && READS != 0u) {
                    cb_reserve_back(CB_FRESH, 1u);
                    cb_push_back(CB_FRESH, 1u);
                }
                if constexpr (EXPORT_BF16 != 0u) {
                    cb_push_back(CB_EXPORT, STREAMS);
                }
                cb_pop_front(CB_Y, 2u);
                cb_pop_front(CB_RL, 1u);
                cb_pop_front(CB_TAKE, 1u);
                cb_pop_front(CB_H, STREAMS);
                return;
            }

            cb_wait_front(CB_Y, YS);
            cb_wait_front(CB_RL, 1u);
            cb_reserve_back(CB_Y_F32, TAKE_CNT);
            tile_regs_acquire();
            copy_from(CB_Y);
            copy_tile(CB_Y, 1u, 0u);
            copy_tile(CB_Y, 2u, 1u);
            copy_tile(CB_Y, 0u, 3u);
            copy_from(CB_RL);
            copy_tile(CB_RL, 0u, 2u);
            MATH((hc_fast_activate<TALL, false, 0x3F00u, 1u>(2u)));
            MATH((hc_bcast_col0_fma<TALL, 0u, 1u, 2u>()));
            tile_regs_commit();
            tile_regs_wait();
            pack_tile<true>(3u, CB_Y_F32, 0u);
            pack_tile<true>(0u, CB_Y_F32, 1u);
            tile_regs_release();
            cb_push_back(CB_Y_F32, TAKE_CNT);
            cb_pop_front(CB_Y, YS);
            cb_pop_front(CB_RL, 1u);

            cb_wait_front(CB_H, STREAMS);
            cb_wait_front(CB_TAKE, TAKE_CNT);
            cb_wait_front(CB_Y_F32, TAKE_CNT);
            cb_reserve_back(CB_NEW, STREAMS);
            if constexpr (READS != 0u) {
                cb_reserve_back(CB_SQUARES, 1u);
            }
            if constexpr (EXPORT_BF16 != 0u) {
                cb_reserve_back(CB_EXPORT, STREAMS);
            }
            tile_regs_acquire();
            copy_from(CB_H);
            for (uint32_t s = 0u; s < STREAMS; ++s) {
                copy_tile(CB_H, s, s);
            }
            copy_from(CB_Y_F32);
            copy_tile(CB_Y_F32, 0u, 4u);
            copy_tile(CB_Y_F32, 1u, 6u);
            copy_from(CB_TAKE);
            copy_tile(CB_TAKE, 0u, 5u);
            copy_tile(CB_TAKE, 1u, 7u);
            MATH((hc_add2_and_squares<TALL, READS != 0u>()));
            tile_regs_commit();
            tile_regs_wait();
            if constexpr (READS != 0u) {
                pack_tile<true>(4u, CB_SQUARES, 0u);
                cb_push_back(CB_SQUARES, 1u);
            }
            for (uint32_t s = 0u; s < STREAMS; ++s) {
                pack_tile<true>(s, CB_NEW, s);
            }
            if constexpr (EXPORT_BF16 != 0u) {
                pack_reconfig_data_format(CB_EXPORT);
                for (uint32_t s = 0u; s < STREAMS; ++s) {
                    pack_tile<true>(s, CB_EXPORT, s);
                }
            }
            tile_regs_release();
            cb_push_back(CB_NEW, STREAMS);
            if constexpr (STORES_L1 != 0u && READS != 0u) {
                cb_reserve_back(CB_FRESH, 1u);
                cb_push_back(CB_FRESH, 1u);
            }
            if constexpr (EXPORT_BF16 != 0u) {
                cb_push_back(CB_EXPORT, STREAMS);
            }
            cb_pop_front(CB_Y_F32, TAKE_CNT);
            cb_pop_front(CB_TAKE, TAKE_CNT);
            cb_pop_front(CB_H, STREAMS);
            return;
        }

        if constexpr (BEGINS) {
            cb_wait_front(CB_Y, 1u);
            cb_reserve_back(CB_NEW, STREAMS);
            if constexpr (READS != 0u) {
                cb_reserve_back(CB_SQUARES, 1u);
            }
            if constexpr (EXPORT_BF16 != 0u) {
                cb_reserve_back(CB_EXPORT, STREAMS);
            }
            tile_regs_acquire();
            copy_from(CB_Y);
            copy_tile(CB_Y, 0u, 0u);
            if constexpr (READS != 0u) {
                MATH((hc_squares_same_to_tile4<TALL>()));
            }
            tile_regs_commit();
            tile_regs_wait();
            if constexpr (READS != 0u) {
                pack_tile<true>(4u, CB_SQUARES, 0u);
                cb_push_back(CB_SQUARES, 1u);
            }
            for (uint32_t s = 0u; s < STREAMS; ++s) {
                pack_tile<true>(0u, CB_NEW, s);
            }
            if constexpr (EXPORT_BF16 != 0u) {
                pack_reconfig_data_format(CB_EXPORT);
                for (uint32_t s = 0u; s < STREAMS; ++s) {
                    pack_tile<true>(0u, CB_EXPORT, s);
                }
            }
            tile_regs_release();
            cb_push_back(CB_NEW, STREAMS);
            if constexpr (STORES_L1 != 0u && READS != 0u) {
                cb_reserve_back(CB_FRESH, 1u);
                cb_push_back(CB_FRESH, 1u);
            }
            if constexpr (EXPORT_BF16 != 0u) {
                cb_push_back(CB_EXPORT, STREAMS);
            }
            cb_pop_front(CB_Y, 1u);
            return;
        }

        cb_wait_front(CB_H, STREAMS);
        cb_reserve_back(CB_NEW, STREAMS);
        if constexpr (READS != 0u) {
            cb_reserve_back(CB_SQUARES, 1u);
        }
        if constexpr (EXPORT_BF16 != 0u) {
            cb_reserve_back(CB_EXPORT, STREAMS);
        }
        tile_regs_acquire();
        copy_from(CB_H);
        for (uint32_t s = 0u; s < STREAMS; ++s) {
            copy_tile(CB_H, s, s);
        }
        if constexpr (READS != 0u) {
            MATH((hc_squares_4_to_tile4<TALL>()));
        }
        tile_regs_commit();
        tile_regs_wait();
        if constexpr (READS != 0u) {
            pack_tile<true>(4u, CB_SQUARES, 0u);
            cb_push_back(CB_SQUARES, 1u);
        }
        for (uint32_t s = 0u; s < STREAMS; ++s) {
            pack_tile<true>(s, CB_NEW, s);
        }
        if constexpr (EXPORT_BF16 != 0u) {
            pack_reconfig_data_format(CB_EXPORT);
            for (uint32_t s = 0u; s < STREAMS; ++s) {
                pack_tile<true>(s, CB_EXPORT, s);
            }
        }
        tile_regs_release();
        cb_push_back(CB_NEW, STREAMS);
        if constexpr (STORES_L1 != 0u && READS != 0u) {
            cb_reserve_back(CB_FRESH, 1u);
            cb_push_back(CB_FRESH, 1u);
        }
        if constexpr (EXPORT_BF16 != 0u) {
            cb_push_back(CB_EXPORT, STREAMS);
        }
        cb_pop_front(CB_H, STREAMS);
    }

    inline void norm_step() {
        cb_wait_front(CB_NEW, STREAMS);
        cb_wait_front(CB_FACTORS, 1u);
        cb_reserve_back(CB_NORMED, STREAMS);
        tile_regs_acquire();
        copy_from(CB_NEW);
        for (uint32_t s = 0u; s < STREAMS; ++s) {
            copy_tile(CB_NEW, s, s);
        }
        copy_from(CB_FACTORS);
        copy_tile(CB_FACTORS, 0u, 4u);
        MATH((hc_norm_4<TALL>()));
        tile_regs_commit();
        tile_regs_wait();
        if constexpr (EXPORT_BF16 == 0u) {
            pack_reconfig_data_format(CB_NORMED);
        }
        for (uint32_t s = 0u; s < STREAMS; ++s) {
            pack_tile<true>(s, CB_NORMED, s);
        }
        tile_regs_release();
        cb_push_back(CB_NORMED, STREAMS);
        cb_pop_front(CB_FACTORS, 1u);
        if constexpr (STORES_L1 != 0u) {
            cb_wait_front(CB_SAVED, 1u);
            cb_pop_front(CB_SAVED, 1u);
        }
        cb_pop_front(CB_NEW, STREAMS);

        cb_wait_front(CB_NORMED, STREAMS);
        reconfig_full_operand(CB_DOWN0, CB_NORMED);
        matmul_block_init(CB_NORMED, CB_DOWN0, false, 4u, 1u, 1u);

        cb_reserve_back(CB_PARTS0, 4u);
        tile_regs_acquire();
        cb_wait_front(CB_DOWN0, 8u);
        matmul_block(CB_NORMED, CB_DOWN0, 0u, 0u, 0u, false, 4u, 1u, 1u);
        cb_wait_front(CB_DOWN1, 8u);
        matmul_block(CB_NORMED, CB_DOWN1, 2u, 0u, 0u, false, 4u, 1u, 1u);
        cb_wait_front(CB_DOWN0, 16u);
        matmul_block(CB_NORMED, CB_DOWN0, 1u, 8u, 0u, false, 4u, 1u, 1u);
        cb_wait_front(CB_DOWN1, 16u);
        matmul_block(CB_NORMED, CB_DOWN1, 3u, 8u, 0u, false, 4u, 1u, 1u);
        tile_regs_commit();
        tile_regs_wait();
        pack_reconfig_data_format(CB_PARTS0);
        for (uint32_t j = 0u; j < 4u; ++j) {
            pack_tile<true>(j, CB_PARTS0, j);
        }
        tile_regs_release();
        cb_push_back(CB_PARTS0, 4u);

        cb_reserve_back(CB_PARTS1, 4u);
        tile_regs_acquire();
        matmul_block(CB_NORMED, CB_DOWN0, 0u, 4u, 0u, false, 4u, 1u, 1u);
        matmul_block(CB_NORMED, CB_DOWN1, 2u, 4u, 0u, false, 4u, 1u, 1u);
        matmul_block(CB_NORMED, CB_DOWN0, 1u, 12u, 0u, false, 4u, 1u, 1u);
        matmul_block(CB_NORMED, CB_DOWN1, 3u, 12u, 0u, false, 4u, 1u, 1u);
        tile_regs_commit();
        tile_regs_wait();
        for (uint32_t j = 0u; j < 4u; ++j) {
            pack_tile<true>(j, CB_PARTS1, j);
        }
        tile_regs_release();
        cb_push_back(CB_PARTS1, 4u);

        cb_pop_front(CB_DOWN0, 16u);
        cb_pop_front(CB_DOWN1, 16u);

        if constexpr (TAKES != 0u) {
            cb_wait_front(CB_INJECT, STREAMS);
            cb_reserve_back(CB_INJ_PART, 1u);
            reconfig_full_operand(CB_INJECT, CB_NORMED);
            matmul_init(CB_NORMED, CB_INJECT, 0u);
            tile_regs_acquire();
            for (uint32_t s = 0u; s < STREAMS; ++s) {
                matmul_tiles(CB_NORMED, CB_INJECT, s, s, 0u);
            }
            tile_regs_commit();
            tile_regs_wait();
            pack_tile<true>(0u, CB_INJ_PART, 0u);
            tile_regs_release();
            cb_push_back(CB_INJ_PART, 1u);
            cb_pop_front(CB_INJECT, STREAMS);
        }
    }

    inline void read_step() {
        cb_wait_front(CB_SCALE, 1u);
        cb_reserve_back(CB_X, 1u);
        tile_regs_acquire();
        copy_from(CB_NORMED);
        for (uint32_t s = 0u; s < STREAMS; ++s) {
            copy_tile(CB_NORMED, s, s);
        }
        copy_from(CB_SCALE);
        copy_tile(CB_SCALE, 0u, 4u);
        MATH((hc_scale_normed_and_zero4<TALL>()));
        reconfig_full_operand(CB_UP0, CB_Z0);
        matmul_block_init(CB_Z0, CB_UP0, false, STREAMS, 1u, 1u);
        cb_wait_front(CB_Z0, 5u);
        cb_wait_front(CB_UP0, 8u);
        matmul_block(CB_Z0, CB_UP0, 0u, 0u, 4u, false, STREAMS, 1u, 1u);
        matmul_block(CB_Z0, CB_UP0, 1u, 4u, 4u, false, STREAMS, 1u, 1u);
        cb_wait_front(CB_UP0, 16u);
        matmul_block(CB_Z0, CB_UP0, 2u, 8u, 4u, false, STREAMS, 1u, 1u);
        matmul_block(CB_Z0, CB_UP0, 3u, 12u, 4u, false, STREAMS, 1u, 1u);
        cb_wait_front(CB_Z1, 5u);
        cb_wait_front(CB_UP1, 8u);
        matmul_block(CB_Z1, CB_UP1, 0u, 0u, 4u, false, STREAMS, 1u, 1u);
        matmul_block(CB_Z1, CB_UP1, 1u, 4u, 4u, false, STREAMS, 1u, 1u);
        cb_wait_front(CB_UP1, 16u);
        matmul_block(CB_Z1, CB_UP1, 2u, 8u, 4u, false, STREAMS, 1u, 1u);
        matmul_block(CB_Z1, CB_UP1, 3u, 12u, 4u, false, STREAMS, 1u, 1u);
        MATH((hc_activate_dot4<TALL, HALF_INV_M_BF16>()));
        tile_regs_commit();
        tile_regs_wait();
        pack_reconfig_data_format(CB_X);
        pack_tile<true>(0u, CB_X, 0u);
        tile_regs_release();
        cb_push_back(CB_X, 1u);
        cb_pop_front(CB_NORMED, STREAMS);
        cb_pop_front(CB_SCALE, 1u);
        cb_pop_front(CB_UP0, 16u);
        cb_pop_front(CB_UP1, 16u);
        cb_pop_front(CB_Z0, 5u);
        cb_pop_front(CB_Z1, 5u);
    }

    inline void run_root() {
        compute_kernel_hw_startup<SrcOrder::Regular>(CB_REDUCE_IN, CB_REDUCE_IN, CB_INVERSE);
        MATH((ckernel::llk_math_sfpu_init_once()));
        cb_wait_front(CB_REDUCE_IN, PARTS);
        cb_reserve_back(CB_INVERSE, 1u);
        reconfig_full_operand(CB_REDUCE_IN, CB_REDUCE_IN);
        add_init(CB_REDUCE_IN, CB_REDUCE_IN, true);
        tile_regs_acquire();
        for (uint32_t i = 0u; i < 16u; i += 2u) {
            add_tiles(CB_REDUCE_IN, CB_REDUCE_IN, i, i + 1u, (i >> 1) & 3u);
        }
        MATH((hc_invert_rms_packed<TALL, INV_D_BITS, EPS_BITS>()));
        tile_regs_commit();
        tile_regs_wait();
        pack_tile<true>(4u, CB_INVERSE, 0u);
        tile_regs_release();
        cb_push_back(CB_INVERSE, 1u);
        cb_pop_front(CB_REDUCE_IN, PARTS);
    }

    inline void run_sum(uint32_t sum_id) {
        const uint32_t dst_cb = (sum_id < RANK) ? CB_MIXED : CB_TAKEN;
        compute_kernel_hw_startup<SrcOrder::Regular>(CB_REDUCE_IN, CB_REDUCE_IN, dst_cb);
        MATH((ckernel::llk_math_sfpu_init_once()));
        cb_wait_front(CB_REDUCE_IN, PARTS);
        cb_reserve_back(dst_cb, 1u);
        reconfig_full_operand(CB_REDUCE_IN, CB_REDUCE_IN);
        add_init(CB_REDUCE_IN, CB_REDUCE_IN, true);
        tile_regs_acquire();
        if (sum_id < RANK) {
            for (uint32_t i = 0u; i < PARTS; i += 2u) {
                add_tiles(CB_REDUCE_IN, CB_REDUCE_IN, i, i + 1u, (i >> 1) & 3u);
            }
            MATH((hc_sum4_tiles_to_0<TALL>()));
            MATH((hc_fast_activate<TALL, true, 0x3F00u, 1u>(0u)));
        } else {
            if constexpr (TALL == 32u) {
                for (uint32_t i = 0u; i < PARTS; i += 2u) {
                    add_tiles(CB_REDUCE_IN, CB_REDUCE_IN, i, i + 1u, (i >> 1) & 3u);
                }
                MATH((hc_sum4_tiles_to_0<TALL>()));
            } else {
                for (uint32_t i = 0u; i < 32u; i += 2u) {
                    add_tiles(CB_REDUCE_IN, CB_REDUCE_IN, i, i + 1u, (i >> 1) & 3u);
                }
                MATH((hc_sum4_fold_f1_to_f0<TALL>()));
            }
            MATH((hc_fast_activate<TALL, false, 0x3F80u, 1u>(0u)));
        }
        tile_regs_commit();
        tile_regs_wait();
        pack_tile<true>(0u, dst_cb, 0u);
        tile_regs_release();
        cb_push_back(dst_cb, 1u);
        cb_pop_front(CB_REDUCE_IN, PARTS);
    }

    inline void run_line() {
        compute_kernel_hw_startup<SrcOrder::Regular>(CB_NEW, CB_NEW, CB_NEW);
        MATH((ckernel::llk_math_sfpu_init_once()));
        write_step();
        if constexpr (READS != 0u) {
            norm_step();
            read_step();
        }
    }
};

}

void kernel_main() {
    constexpr uint32_t update_mode = get_compile_time_arg_val(0);
    constexpr uint32_t ys = get_compile_time_arg_val(1);
    constexpr uint32_t stores_l1 = get_compile_time_arg_val(2);
    constexpr uint32_t export_bf16 = get_compile_time_arg_val(3);
    constexpr uint32_t reads = get_compile_time_arg_val(4);
    constexpr uint32_t takes = get_compile_time_arg_val(5);
    constexpr uint32_t has_sh_gated = get_compile_time_arg_val(6);
    constexpr uint32_t eps_bits = get_compile_time_arg_val(7);
    constexpr uint32_t inv_d_bits = get_compile_time_arg_val(8);
    constexpr uint32_t inv_m_bits = get_compile_time_arg_val(9);
    constexpr uint32_t sum_row8 = get_compile_time_arg_val(10);
    constexpr uint32_t tall = get_compile_time_arg_val(11);

    uint32_t role = 3u;
    uint32_t id = 0u;
    decode_hc_role_cp<reads, takes, sum_row8>(role, id);
    if (role == 3u) {
        return;
    }

    GatedDecL1Compute<
        update_mode, ys, stores_l1, export_bf16, reads, takes, has_sh_gated,
        eps_bits, inv_d_bits, inv_m_bits, tall
    > worker{};

    if (role == 0u) {
        worker.run_line();
    } else if constexpr (reads != 0u) {
        if (role == 1u) {
            worker.run_root();
        } else if (role == 2u) {
            worker.run_sum(id);
        }
    }
}
