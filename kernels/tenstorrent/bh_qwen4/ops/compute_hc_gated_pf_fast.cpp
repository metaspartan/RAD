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
#include "api/compute/eltwise_unary/binop_with_scalar.h"
#include "../bh_replay_mm.hpp"

namespace {

constexpr uint32_t STREAMS = 4u;
constexpr uint32_t PAGES = 256u;

constexpr uint32_t CB_H = tt::CBIndex::c_0;
constexpr uint32_t CB_Y = tt::CBIndex::c_1;
constexpr uint32_t CB_TAKE = tt::CBIndex::c_2;
constexpr uint32_t CB_DOWN = tt::CBIndex::c_3;
constexpr uint32_t CB_INJECT = tt::CBIndex::c_4;
constexpr uint32_t CB_UP = tt::CBIndex::c_5;
constexpr uint32_t CB_SCALE = tt::CBIndex::c_6;
constexpr uint32_t CB_SHARES = tt::CBIndex::c_7;
constexpr uint32_t CB_FACTORS = tt::CBIndex::c_8;
constexpr uint32_t CB_Z = tt::CBIndex::c_9;
constexpr uint32_t CB_SAVED = tt::CBIndex::c_10;
constexpr uint32_t CB_RL = tt::CBIndex::c_11;
constexpr uint32_t CB_GSIG = tt::CBIndex::c_12;
constexpr uint32_t CB_U = tt::CBIndex::c_13;
constexpr uint32_t CB_TAKE2 = tt::CBIndex::c_14;
constexpr uint32_t CB_COL_PACK = tt::CBIndex::c_15;
constexpr uint32_t CB_NEW = tt::CBIndex::c_16;
constexpr uint32_t CB_NORMED = tt::CBIndex::c_17;
constexpr uint32_t CB_SQUARES = tt::CBIndex::c_18;
constexpr uint32_t CB_PARTS = tt::CBIndex::c_19;
constexpr uint32_t CB_INVERSE = tt::CBIndex::c_20;
constexpr uint32_t CB_MIXED = tt::CBIndex::c_21;
constexpr uint32_t CB_X = tt::CBIndex::c_22;
constexpr uint32_t CB_TAKEN = tt::CBIndex::c_23;
constexpr uint32_t CB_FRESH = tt::CBIndex::c_24;
constexpr uint32_t CB_SQ4 = tt::CBIndex::c_25;
constexpr uint32_t CB_ACC4 = tt::CBIndex::c_27;

template <BroadcastType ACROSS>
ALWI void hc_mul_acc_init(uint32_t cb_a, uint32_t cb_b) {
    MATH((llk_math_eltwise_binary_init<EltwiseBinaryType::ELWMUL, ACROSS, MathFidelity::HiFi3>(cb_a, cb_b, true)));
    UNPACK((llk_unpack_AB_init<ACROSS>(cb_a, cb_b)));
}

template <BroadcastType ACROSS>
ALWI void hc_mul_acc(uint32_t cb_a, uint32_t cb_b, uint32_t i, uint32_t j, uint32_t dst_idx) {
    MATH((llk_math_eltwise_binary<EltwiseBinaryType::ELWMUL, ACROSS, DST_ACCUM_MODE, MathFidelity::HiFi3, EltwiseBinaryReuseDestType::NONE>(cb_a, cb_b, dst_idx, true)));
    UNPACK((llk_unpack_AB<ACROSS>(cb_a, cb_b, i, j)));
}

ALWI void hc_add_acc_init(uint32_t cb_a, uint32_t cb_b) {
    MATH((llk_math_eltwise_binary_init<EltwiseBinaryType::ELWADD, BroadcastType::NONE, MathFidelity::LoFi>(cb_a, cb_b, true)));
    UNPACK((llk_unpack_AB_init<BroadcastType::NONE>(cb_a, cb_b)));
}

ALWI void hc_add_acc(uint32_t cb_a, uint32_t cb_b, uint32_t i, uint32_t j, uint32_t dst_idx) {
    MATH((llk_math_eltwise_binary<EltwiseBinaryType::ELWADD, BroadcastType::NONE, DST_ACCUM_MODE, MathFidelity::LoFi, EltwiseBinaryReuseDestType::NONE>(cb_a, cb_b, dst_idx, true)));
    UNPACK((llk_unpack_AB<BroadcastType::NONE>(cb_a, cb_b, i, j)));
}

#ifdef TRISC_MATH
inline void hc_sfpu_prep() {
    ckernel::addr_mod_t{.srca = {.incr = 0}, .srcb = {.incr = 0}, .dest = {.incr = 0}}.set(ckernel::ADDR_MOD_3);
    ckernel::addr_mod_t{.srca = {.incr = 0}, .srcb = {.incr = 0}, .dest = {.incr = 0}}.set(ckernel::ADDR_MOD_7);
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

sfpi_inline sfpi::vFloat hc_row_sq_sum(uint32_t tile) {
    const sfpi::vFloat v0 = hc_f32_load(tile, 0u);
    const sfpi::vFloat v1 = hc_f32_load(tile, 1u);
    const sfpi::vFloat v2 = hc_f32_load(tile, 8u);
    const sfpi::vFloat v3 = hc_f32_load(tile, 9u);
    sfpi::vFloat s = v0 * v0;
    s += v1 * v1;
    s += v2 * v2;
    s += v3 * v3;
    return hc_across(s);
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

__attribute__((noinline)) void hc_gather_squares_same() {
    hc_sfpu_prep();
    _llk_math_eltwise_sfpu_start_(0);
    for (uint32_t g = 0u; g < 8u; ++g) {
        const sfpi::vFloat s = hc_across(hc_f32_load(0u, 0u) + hc_f32_load(0u, 1u) + hc_f32_load(0u, 8u) + hc_f32_load(0u, 9u));
        hc_f32_store(0u, 0u, s);
        hc_f32_store(0u, 1u, s);
        hc_f32_store(0u, 8u, s);
        hc_f32_store(0u, 9u, s);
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

__attribute__((noinline)) void hc_gather_squares_4() {
    hc_sfpu_prep();
    _llk_math_eltwise_sfpu_start_(0);
    for (uint32_t g = 0u; g < 8u; ++g) {
        const auto row_sum = [](uint32_t s) {
            return hc_across(hc_f32_load(s, 0u) + hc_f32_load(s, 1u) + hc_f32_load(s, 8u) + hc_f32_load(s, 9u));
        };
        const sfpi::vFloat a = row_sum(0u);
        const sfpi::vFloat b = row_sum(1u);
        const sfpi::vFloat c = row_sum(2u);
        const sfpi::vFloat d = row_sum(3u);
        hc_f32_store(0u, 0u, a);
        hc_f32_store(0u, 1u, b);
        hc_f32_store(0u, 8u, c);
        hc_f32_store(0u, 9u, d);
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

template <bool HIGH_HALF>
__attribute__((noinline)) void hc_square_and_gather_2() {
    hc_sfpu_prep();
    _llk_math_eltwise_sfpu_start_(0);
    for (uint32_t g = 0u; g < 8u; ++g) {
        const sfpi::vFloat a = hc_row_sq_sum(0u);
        const sfpi::vFloat b = hc_row_sq_sum(1u);
        if constexpr (!HIGH_HALF) {
            hc_f32_store(2u, 0u, a);
            hc_f32_store(2u, 1u, b);
            hc_f32_store(2u, 8u, 0.0f);
            hc_f32_store(2u, 9u, 0.0f);
        } else {
            hc_f32_store(2u, 0u, 0.0f);
            hc_f32_store(2u, 1u, 0.0f);
            hc_f32_store(2u, 8u, a);
            hc_f32_store(2u, 9u, b);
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

__attribute__((noinline)) void hc_add_half_tile1_to_tile0() {
    hc_sfpu_prep();
    _llk_math_eltwise_sfpu_start_(0);
    for (uint32_t i = 0u; i < 16u; ++i) {
        const sfpi::vFloat a0 = hc_f32_load(0u, 0u);
        const sfpi::vFloat a1 = hc_f32_load(0u, 1u);
        const sfpi::vFloat b0 = hc_f32_load(1u, 0u);
        const sfpi::vFloat b1 = hc_f32_load(1u, 1u);
        hc_f32_store(0u, 0u, b0 * 0.5f + a0);
        hc_f32_store(0u, 1u, b1 * 0.5f + a1);
        sfpi::dst_reg += 2;
    }
    TTI_STALLWAIT(p_stall::STALL_MATH, p_stall::WAIT_SFPU);
    _llk_math_eltwise_sfpu_done_();
}

template <uint32_t INV_D_BITS, uint32_t EPS_BITS, bool HAS_ODD>
__attribute__((noinline)) void hc_invert_rms() {
    constexpr float inv_d = __builtin_bit_cast(float, INV_D_BITS);
    constexpr float eps = __builtin_bit_cast(float, EPS_BITS);
    hc_sfpu_prep();
    _llk_math_eltwise_sfpu_start_(0);
    TTI_SFPLOADI(0, sfpi::SFPLOADI_MOD0_FLOATB, 0xbf80);
    TTI_SFPCONFIG(0, 11, 0);
    TTI_SFPCONFIG(0, 0xf, 1);
    for (uint32_t g = 0u; g < 8u; ++g) {
        sfpi::vFloat y = hc_f32_load(0u, 0u);
        if constexpr (HAS_ODD) {
            y += hc_f32_load(1u, 0u) * 0.5f;
        }
        sfpi::vFloat s1 = hc_f32_load(0u, 1u);
        if constexpr (HAS_ODD) {
            s1 += hc_f32_load(1u, 1u) * 0.5f;
        }
        v_if ((sfpi::vConstTileId & 14) == 4) {
            y = s1;
        }
        v_endif;
        sfpi::vFloat s2 = hc_f32_load(0u, 8u);
        if constexpr (HAS_ODD) {
            s2 += hc_f32_load(1u, 8u) * 0.5f;
        }
        v_if ((sfpi::vConstTileId & 14) == 8) {
            y = s2;
        }
        v_endif;
        sfpi::vFloat s3 = hc_f32_load(0u, 9u);
        if constexpr (HAS_ODD) {
            s3 += hc_f32_load(1u, 9u) * 0.5f;
        }
        v_if ((sfpi::vConstTileId & 14) == 12) {
            y = s3;
        }
        v_endif;
        hc_f32_store(0u, 0u, hc_inverse_root(y * inv_d + eps));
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

template <uint32_t IDX, uint32_t BITS>
inline void hc_set_const() {
    TTI_SFPLOADI(0, sfpi::SFPLOADI_MOD0_FLOATA, BITS);
    TTI_SFPCONFIG(0, IDX, 0);
}

template <bool IS_SILU, uint32_t SCALE_BF16, uint32_t TILES>
__attribute__((noinline)) void hc_fast_activate() {
    constexpr uint32_t f32 = sfpi::SFPLOAD_MOD0_FMT_FP32;
    constexpr uint32_t zero = p_sfpu::LCONST_0;
    constexpr uint32_t unity = p_sfpu::LCONST_1;
    hc_sfpu_prep();
    _llk_math_eltwise_sfpu_start_(0);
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
    sfpi::dst_reg += 2;
    for (uint32_t i = 1u; i < 16u * TILES; ++i) {
        TTI_REPLAY(0, 32, 0, 0);
        sfpi::dst_reg += 2;
    }
    TTI_STALLWAIT(p_stall::STALL_MATH, p_stall::WAIT_SFPU);
    TTI_SFPLOADI(0, sfpi::SFPLOADI_MOD0_FLOATB, 0xbf80);
    TTI_SFPCONFIG(0, 11, 0);
    _llk_math_eltwise_sfpu_done_();
}
#endif

template <
    uint32_t PARTS,
    uint32_t RANK,
    uint32_t TALL,
    uint32_t WIDE,
    uint32_t HIGH,
    uint32_t UPDATE_MODE,
    uint32_t YS,
    uint32_t STORES,
    uint32_t READS,
    uint32_t TAKES,
    uint32_t HAS_SH_GATED,
    uint32_t EPS_BITS,
    uint32_t INV_D_BITS,
    uint32_t INV_M_BITS
>
struct GatedComputeFast {
    static constexpr bool ADDS = (UPDATE_MODE == 1u);
    static constexpr bool BEGINS = (UPDATE_MODE == 2u);
    static constexpr bool WIDE_ODD = ((WIDE & 1u) != 0u);
    static constexpr uint32_t SUMS = RANK + TAKES;
    static constexpr uint32_t TAKE_CNT = (HAS_SH_GATED != 0u) ? (YS - 1u) : YS;
    static constexpr uint32_t HALF_INV_M_BF16 = (((INV_M_BITS >> 23) - 1u) << 7) | ((INV_M_BITS >> 16) & 0x7Fu);

    uint32_t places;
    uint32_t tiles_of_row;
    uint32_t mine;

    __attribute__((noinline)) void write_step() {
        if constexpr (ADDS) {
            cb_wait_front(CB_TAKE, TAKE_CNT * PAGES);
        }
        if constexpr (YS != 0u) {
            cb_wait_front(CB_Y, YS * places);
        }
        if constexpr (!BEGINS) {
            cb_wait_front(CB_H, tiles_of_row);
        }
        if constexpr (HAS_SH_GATED != 0u) {
            cb_wait_front(CB_RL, 1u);
            cb_reserve_back(CB_GSIG, 1u);
            reconfig_data_format_srca(CB_RL);
            copy_init(CB_RL);
            tile_regs_acquire();
            copy_tile(CB_RL, 0u, 0u);
            MATH((hc_fast_activate<false, 0x3F00u, 1u>()));
            tile_regs_commit();
            tile_regs_wait();
            pack_reconfig_data_format(CB_GSIG);
            pack_tile<true>(0u, CB_GSIG, 0u);
            tile_regs_release();
            cb_push_back(CB_GSIG, 1u);
            cb_pop_front(CB_RL, 1u);

            cb_wait_front(CB_GSIG, 1u);
            cb_reserve_back(CB_TAKE2, PAGES);
            reconfig_data_format<SrcOrder::Regular>(CB_TAKE, CB_GSIG);
            mul_bcast_cols_init(CB_TAKE, CB_GSIG);
            tile_regs_acquire();
            mul_tiles_bcast_cols(CB_TAKE, CB_GSIG, (TAKE_CNT - 1u) * PAGES, 0u, 0u);
            tile_regs_commit();
            tile_regs_wait();
            pack_reconfig_data_format(CB_TAKE2);
            pack_tile<true>(0u, CB_TAKE2, 0u);
            tile_regs_release();
            cb_push_back(CB_TAKE2, PAGES);
            cb_pop_front(CB_GSIG, 1u);
            cb_wait_front(CB_TAKE2, PAGES);
        }

        cb_reserve_back(CB_NEW, tiles_of_row);
        if constexpr (READS != 0u) {
            cb_reserve_back(CB_SQUARES, 1u);
        }

        if constexpr (BEGINS) {
            reconfig_data_format_srca(CB_Y);
            copy_init(CB_Y);
            for (uint32_t c = 0u; c < places; ++c) {
                tile_regs_acquire();
                copy_tile(CB_Y, c, 0u);
                tile_regs_commit();
                tile_regs_wait();
                if (c == 0u) {
                    pack_reconfig_data_format(CB_NEW);
                }
                for (uint32_t s = 0u; s < STREAMS; ++s) {
                    pack_tile<true>(0u, CB_NEW, c * STREAMS + s);
                }
                tile_regs_release();
            }
            if constexpr (READS != 0u) {
                reconfig_data_format<SrcOrder::Regular>(CB_Y, CB_Y);
                hc_mul_acc_init<BroadcastType::NONE>(CB_Y, CB_Y);
                tile_regs_acquire();
                for (uint32_t c = 0u; c < places; ++c) {
                    hc_mul_acc<BroadcastType::NONE>(CB_Y, CB_Y, c, c, 0u);
                }
                MATH((hc_gather_squares_same()));
                tile_regs_commit();
                tile_regs_wait();
                pack_reconfig_data_format(CB_SQUARES);
                pack_tile<true>(0u, CB_SQUARES, 0u);
                tile_regs_release();
            }
        } else if constexpr (!ADDS) {
            reconfig_data_format_srca(CB_H);
            copy_init(CB_H);
            for (uint32_t c = 0u; c < places; ++c) {
                tile_regs_acquire();
                for (uint32_t s = 0u; s < STREAMS; ++s) {
                    copy_tile(CB_H, c * STREAMS + s, s);
                }
                tile_regs_commit();
                tile_regs_wait();
                if (c == 0u) {
                    pack_reconfig_data_format(CB_NEW);
                }
                for (uint32_t s = 0u; s < STREAMS; ++s) {
                    pack_tile<true>(s, CB_NEW, c * STREAMS + s);
                }
                tile_regs_release();
            }
            if constexpr (READS != 0u) {
                reconfig_data_format<SrcOrder::Regular>(CB_H, CB_H);
                hc_mul_acc_init<BroadcastType::NONE>(CB_H, CB_H);
                tile_regs_acquire();
                for (uint32_t i = 0u; i < tiles_of_row; ++i) {
                    hc_mul_acc<BroadcastType::NONE>(CB_H, CB_H, i, i, i & 3u);
                }
                MATH((hc_gather_squares_4()));
                tile_regs_commit();
                tile_regs_wait();
                pack_reconfig_data_format(CB_SQUARES);
                pack_tile<true>(0u, CB_SQUARES, 0u);
                tile_regs_release();
            }
        } else {
            bool sq_acc = false;
            for (uint32_t c = 0u; c < places; ++c) {
                cb_reserve_back(CB_ACC4, STREAMS);
                reconfig_data_format<SrcOrder::Regular>(CB_Y, CB_TAKE);
                hc_mul_acc_init<BroadcastType::COL>(CB_Y, CB_TAKE);
                tile_regs_acquire();
                for (uint32_t s = 0u; s < STREAMS; ++s) {
                    hc_mul_acc<BroadcastType::COL>(CB_Y, CB_TAKE, c, s, s);
                }
                if constexpr (TAKE_CNT >= 2u) {
                    for (uint32_t s = 0u; s < STREAMS; ++s) {
                        hc_mul_acc<BroadcastType::COL>(CB_Y, CB_TAKE, places + c, PAGES + s, s);
                    }
                }
                if constexpr (HAS_SH_GATED != 0u) {
                    for (uint32_t s = 0u; s < STREAMS; ++s) {
                        hc_mul_acc<BroadcastType::COL>(CB_Y, CB_TAKE2, (YS - 1u) * places + c, s, s);
                    }
                }
                tile_regs_commit();
                tile_regs_wait();
                pack_reconfig_data_format(CB_ACC4);
                for (uint32_t s = 0u; s < STREAMS; ++s) {
                    pack_tile<true>(s, CB_ACC4, s);
                }
                tile_regs_release();
                cb_push_back(CB_ACC4, STREAMS);
                cb_wait_front(CB_ACC4, STREAMS);

                const uint32_t base = c * STREAMS;
                reconfig_data_format<SrcOrder::Regular>(CB_H, CB_ACC4);
                add_init(CB_H, CB_ACC4);
                if constexpr (READS != 0u) {
                    tile_regs_acquire();
                    add_tiles(CB_H, CB_ACC4, base + 0u, 0u, 0u);
                    add_tiles(CB_H, CB_ACC4, base + 1u, 1u, 1u);
                    MATH((hc_square_and_gather_2<false>()));
                    tile_regs_commit();
                    tile_regs_wait();
                    pack_reconfig_data_format(CB_NEW);
                    pack_tile<true>(0u, CB_NEW, base + 0u);
                    pack_tile<true>(1u, CB_NEW, base + 1u);
                    pack_reconfig_data_format(CB_SQUARES);
                    if (sq_acc) {
                        pack_reconfig_l1_acc(1);
                    }
                    pack_tile<true>(2u, CB_SQUARES, 0u);
                    if (sq_acc) {
                        pack_reconfig_l1_acc(0);
                    }
                    sq_acc = true;
                    tile_regs_release();

                    MATH((llk_math_eltwise_binary_init<EltwiseBinaryType::ELWADD, BroadcastType::NONE, MATH_FIDELITY>(CB_H, CB_ACC4, 0)));
                    tile_regs_acquire();
                    add_tiles(CB_H, CB_ACC4, base + 2u, 2u, 0u);
                    add_tiles(CB_H, CB_ACC4, base + 3u, 3u, 1u);
                    MATH((hc_square_and_gather_2<true>()));
                    tile_regs_commit();
                    tile_regs_wait();
                    pack_reconfig_data_format(CB_NEW);
                    pack_tile<true>(0u, CB_NEW, base + 2u);
                    pack_tile<true>(1u, CB_NEW, base + 3u);
                    pack_reconfig_data_format(CB_SQUARES);
                    pack_reconfig_l1_acc(1);
                    pack_tile<true>(2u, CB_SQUARES, 0u);
                    pack_reconfig_l1_acc(0);
                    tile_regs_release();
                } else {
                    tile_regs_acquire();
                    for (uint32_t s = 0u; s < STREAMS; ++s) {
                        add_tiles(CB_H, CB_ACC4, base + s, s, s);
                    }
                    tile_regs_commit();
                    tile_regs_wait();
                    pack_reconfig_data_format(CB_NEW);
                    for (uint32_t s = 0u; s < STREAMS; ++s) {
                        pack_tile<true>(s, CB_NEW, base + s);
                    }
                    tile_regs_release();
                }
                cb_pop_front(CB_ACC4, STREAMS);
            }
        }

        cb_push_back(CB_NEW, tiles_of_row);
        if constexpr (READS != 0u) {
            cb_push_back(CB_SQUARES, 1u);
        }
        if constexpr (STORES != 0u && READS != 0u) {
            cb_reserve_back(CB_FRESH, 1u);
            cb_push_back(CB_FRESH, 1u);
        }
        if constexpr (HAS_SH_GATED != 0u) {
            cb_pop_front(CB_TAKE2, PAGES);
        }
        if constexpr (YS != 0u) {
            cb_pop_front(CB_Y, YS * places);
        }
        if constexpr (ADDS) {
            cb_pop_front(CB_TAKE, TAKE_CNT * PAGES);
        }
        if constexpr (!BEGINS) {
            cb_pop_front(CB_H, tiles_of_row);
        }
    }

    __attribute__((noinline)) void add_squares() {
        cb_wait_front(CB_SHARES, WIDE);
        cb_reserve_back(CB_INVERSE, 1u);
        reconfig_data_format<SrcOrder::Regular>(CB_SHARES, CB_SHARES);
        hc_add_acc_init(CB_SHARES, CB_SHARES);
        tile_regs_acquire();
        for (uint32_t i = 0u; i + 1u < WIDE; i += 2u) {
            hc_add_acc(CB_SHARES, CB_SHARES, i, i + 1u, 0u);
        }
        if constexpr (WIDE_ODD) {
            hc_add_acc(CB_SHARES, CB_SHARES, WIDE - 1u, WIDE - 1u, 1u);
        }
        MATH((hc_invert_rms<INV_D_BITS, EPS_BITS, WIDE_ODD>()));
        tile_regs_commit();
        tile_regs_wait();
        pack_reconfig_data_format(CB_INVERSE);
        pack_tile<true>(0u, CB_INVERSE, 0u);
        tile_regs_release();
        cb_push_back(CB_INVERSE, 1u);
        cb_pop_front(CB_SHARES, WIDE);
    }

    __attribute__((noinline)) void add_parts() {
        cb_wait_front(CB_SHARES, WIDE);
        const uint32_t dst_cb = (mine <= RANK) ? CB_MIXED : CB_TAKEN;
        cb_reserve_back(dst_cb, 1u);
        reconfig_data_format<SrcOrder::Regular>(CB_SHARES, CB_SHARES);
        hc_add_acc_init(CB_SHARES, CB_SHARES);
        tile_regs_acquire();
        for (uint32_t i = 0u; i + 1u < WIDE; i += 2u) {
            hc_add_acc(CB_SHARES, CB_SHARES, i, i + 1u, 0u);
        }
        if constexpr (WIDE_ODD) {
            hc_add_acc(CB_SHARES, CB_SHARES, WIDE - 1u, WIDE - 1u, 1u);
            MATH((hc_add_half_tile1_to_tile0()));
        }
        if (mine <= RANK) {
            MATH((hc_fast_activate<true, 0x3F00u, 1u>()));
        } else {
            MATH((hc_fast_activate<false, 0x3F80u, 1u>()));
        }
        tile_regs_commit();
        tile_regs_wait();
        pack_reconfig_data_format(dst_cb);
        pack_tile<true>(0u, dst_cb, 0u);
        tile_regs_release();
        cb_push_back(dst_cb, 1u);
        cb_pop_front(CB_SHARES, WIDE);
    }

    __attribute__((noinline)) void norm_step() {
        cb_wait_front(CB_NEW, tiles_of_row);
        cb_wait_front(CB_FACTORS, PAGES);
        cb_reserve_back(CB_NORMED, tiles_of_row);
        reconfig_data_format<SrcOrder::Regular>(CB_NEW, CB_FACTORS);
        mul_bcast_cols_init(CB_NEW, CB_FACTORS);
        for (uint32_t c = 0u; c < places; ++c) {
            tile_regs_acquire();
            for (uint32_t s = 0u; s < STREAMS; ++s) {
                mul_tiles_bcast_cols(CB_NEW, CB_FACTORS, c * STREAMS + s, s, s);
            }
            tile_regs_commit();
            tile_regs_wait();
            if (c == 0u) {
                pack_reconfig_data_format(CB_NORMED);
            }
            for (uint32_t s = 0u; s < STREAMS; ++s) {
                pack_tile<true>(s, CB_NORMED, c * STREAMS + s);
            }
            tile_regs_release();
        }
        cb_push_back(CB_NORMED, tiles_of_row);
        cb_pop_front(CB_FACTORS, PAGES);
        if constexpr (STORES != 0u) {
            cb_wait_front(CB_SAVED, 1u);
            cb_pop_front(CB_SAVED, 1u);
        }
        cb_pop_front(CB_NEW, tiles_of_row);

        cb_wait_front(CB_NORMED, tiles_of_row);
        cb_wait_front(CB_DOWN, tiles_of_row * RANK);
        if constexpr (TAKES != 0u) {
            cb_wait_front(CB_INJECT, tiles_of_row);
        }
        cb_reserve_back(CB_PARTS, SUMS);

        reconfig_data_format<SrcOrder::Reverse>(CB_NORMED, CB_DOWN);
        UNPACK((llk_unpack_AB_matmul_init(CB_NORMED, CB_DOWN, 0u, 4u)));
        MATH((llk_math_matmul_init<MATH_FIDELITY, 0>(CB_NORMED, CB_DOWN, 0u, 4u)));
        for (uint32_t q = 0u; q < RANK; q += 4u) {
            tile_regs_acquire();
            UNPACK(({
                for (uint32_t k = 0u; k < tiles_of_row; ++k) {
                    llk_unpack_AB_matmul(CB_NORMED, CB_DOWN, k, k * RANK + q, 4u, 1u, 1u);
                }
            }));
            MATH((llk_math_matmul<MATH_FIDELITY, 0>(0u, 4u, 1u, tiles_of_row)));
            tile_regs_commit();
            tile_regs_wait();
            if (q == 0u) {
                pack_reconfig_data_format(CB_PARTS);
            }
            for (uint32_t j = 0u; j < 4u; ++j) {
                pack_tile<true>(j, CB_PARTS, q + j);
            }
            tile_regs_release();
        }

        if constexpr (TAKES != 0u) {
            reconfig_data_format<SrcOrder::Reverse>(CB_NORMED, CB_INJECT);
            bh_replay_mm_init<false>(CB_NORMED, CB_INJECT, 1u, tiles_of_row);
            UNPACK((bh_rflow::init(CB_NORMED, CB_INJECT, 1u, tiles_of_row)));
            tile_regs_acquire();
            UNPACK((bh_rflow::row(CB_NORMED, CB_INJECT, 0u, 0u)));
            bh_replay_mm_math(0u, 1u, tiles_of_row);
            tile_regs_commit();
            tile_regs_wait();
            pack_reconfig_data_format(CB_PARTS);
            pack_tile<true>(0u, CB_PARTS, RANK);
            tile_regs_release();
            UNPACK((bh_rflow::reset()));
        }
        cb_push_back(CB_PARTS, SUMS);
    }

    __attribute__((noinline)) void read_step() {
        cb_wait_front(CB_NORMED, tiles_of_row);
        cb_wait_front(CB_Z, RANK);
        cb_wait_front(CB_UP, tiles_of_row * RANK);
        cb_wait_front(CB_SCALE, tiles_of_row);
        cb_reserve_back(CB_X, places);

        for (uint32_t c = 0u; c < places; ++c) {
            cb_reserve_back(CB_SQ4, STREAMS);
            reconfig_data_format<SrcOrder::Regular>(CB_NORMED, CB_SCALE);
            mul_init(CB_NORMED, CB_SCALE);
            tile_regs_acquire();
            for (uint32_t s = 0u; s < STREAMS; ++s) {
                mul_tiles(CB_NORMED, CB_SCALE, c * STREAMS + s, c * STREAMS + s, s);
            }
            tile_regs_commit();
            tile_regs_wait();
            pack_reconfig_data_format(CB_SQ4);
            for (uint32_t s = 0u; s < STREAMS; ++s) {
                pack_tile<true>(s, CB_SQ4, s);
            }
            tile_regs_release();
            cb_push_back(CB_SQ4, STREAMS);

            cb_reserve_back(CB_U, STREAMS);
            reconfig_data_format<SrcOrder::Reverse>(CB_Z, CB_UP);
            UNPACK((llk_unpack_AB_matmul_init(CB_Z, CB_UP, 0u, STREAMS)));
            MATH((llk_math_matmul_init<MATH_FIDELITY, 0>(CB_Z, CB_UP, 0u, STREAMS)));
            tile_regs_acquire();
            UNPACK(({
                const uint32_t up_base = c * (RANK * STREAMS);
                for (uint32_t k = 0u; k < RANK; ++k) {
                    llk_unpack_AB_matmul(CB_Z, CB_UP, k, up_base + k * STREAMS, STREAMS, 1u, 1u);
                }
            }));
            MATH((llk_math_matmul<MATH_FIDELITY, 0>(0u, STREAMS, 1u, RANK)));
            MATH((hc_fast_activate<false, HALF_INV_M_BF16, STREAMS>()));
            tile_regs_commit();
            tile_regs_wait();
            pack_reconfig_data_format(CB_U);
            for (uint32_t s = 0u; s < STREAMS; ++s) {
                pack_tile<true>(s, CB_U, s);
            }
            tile_regs_release();
            cb_push_back(CB_U, STREAMS);

            cb_wait_front(CB_SQ4, STREAMS);
            cb_wait_front(CB_U, STREAMS);
            reconfig_data_format<SrcOrder::Regular>(CB_SQ4, CB_U);
            hc_mul_acc_init<BroadcastType::NONE>(CB_SQ4, CB_U);
            tile_regs_acquire();
            for (uint32_t s = 0u; s < STREAMS; ++s) {
                hc_mul_acc<BroadcastType::NONE>(CB_SQ4, CB_U, s, s, 0u);
            }
            tile_regs_commit();
            tile_regs_wait();
            pack_reconfig_data_format(CB_X);
            pack_tile<true>(0u, CB_X, c);
            tile_regs_release();
            cb_pop_front(CB_SQ4, STREAMS);
            cb_pop_front(CB_U, STREAMS);
        }

        cb_push_back(CB_X, places);
        cb_pop_front(CB_Z, RANK);
        cb_pop_front(CB_NORMED, tiles_of_row);
    }

    inline void run(uint32_t line, uint32_t column) {
        const uint32_t first = (column * PARTS) / WIDE;
        places = ((column + 1u) * PARTS) / WIDE - first;
        tiles_of_row = STREAMS * places;
        mine = column;
        const uint32_t start = (line * TALL) / HIGH;
        const uint32_t rows = ((line + 1u) * TALL) / HIGH - start;

        compute_kernel_hw_startup<SrcOrder::Regular>(CB_NEW, CB_NEW, CB_NEW);
        binop_with_scalar_tile_init();
        MATH((TTI_SFPCONFIG(0, 0xf, 1)));
        MATH((hc_sfpu_prep()));
        if constexpr (READS != 0u) {
            cb_wait_front(CB_COL_PACK, STREAMS);
        }

        for (uint32_t t = 0u; t < rows + 2u * READS; ++t) {
            if (t < rows) {
                write_step();
            }
            if constexpr (READS == 0u) {
                continue;
            }
            if (t >= 2u) {
                read_step();
            }
            const bool middle = (t >= 1u && t <= rows);
            if (middle) {
                norm_step();
            }
            if (t < rows && mine == 0u) {
                add_squares();
            }
            if (middle && mine >= 1u && mine <= SUMS) {
                add_parts();
            }
        }

        if constexpr (READS != 0u) {
            cb_pop_front(CB_COL_PACK, STREAMS);
            cb_pop_front(CB_DOWN, tiles_of_row * RANK);
            if constexpr (TAKES != 0u) {
                cb_pop_front(CB_INJECT, tiles_of_row);
            }
            cb_pop_front(CB_UP, tiles_of_row * RANK);
            cb_pop_front(CB_SCALE, tiles_of_row);
        }
    }
};

}

void kernel_main() {
    constexpr uint32_t parts = get_compile_time_arg_val(0);
    constexpr uint32_t rank = get_compile_time_arg_val(1);
    constexpr uint32_t tall = get_compile_time_arg_val(2);
    constexpr uint32_t wide = get_compile_time_arg_val(3);
    constexpr uint32_t high = get_compile_time_arg_val(4);
    constexpr uint32_t update_mode = get_compile_time_arg_val(5);
    constexpr uint32_t ys = get_compile_time_arg_val(6);
    constexpr uint32_t stores = get_compile_time_arg_val(7);
    constexpr uint32_t reads = get_compile_time_arg_val(8);
    constexpr uint32_t takes = get_compile_time_arg_val(9);
    constexpr uint32_t has_sh_gated = get_compile_time_arg_val(10);
    constexpr uint32_t eps_bits = get_compile_time_arg_val(11);
    constexpr uint32_t inv_d_bits = get_compile_time_arg_val(12);
    constexpr uint32_t inv_m_bits = get_compile_time_arg_val(13);

    const uint32_t line = get_arg_val<uint32_t>(0);
    const uint32_t column = get_arg_val<uint32_t>(1);

    GatedComputeFast<
        parts, rank, tall, wide, high,
        update_mode, ys, stores, reads, takes, has_sh_gated,
        eps_bits, inv_d_bits, inv_m_bits
    > worker{};
    worker.run(line, column);
}
