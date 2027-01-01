#include <cstdint>
#include "api/compute/compute_kernel_api.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/common.h"
#include "api/compute/reconfig_data_format.h"
#include "api/compute/tile_move_copy.h"
#include "api/compute/matmul.h"
#include "api/compute/eltwise_binary.h"
#include "api/compute/eltwise_binary_sfpu.h"
#include "api/compute/pack.h"
#include "api/compute/eltwise_unary/activations.h"
#include "api/compute/eltwise_unary/binop_with_scalar.h"

namespace {

constexpr uint32_t STREAMS = 4u;
constexpr uint32_t RANK = 8u;
constexpr uint32_t PARTS = 64u;
constexpr uint32_t PAGES8 = 64u;

constexpr uint32_t CB_H = tt::CBIndex::c_0;
constexpr uint32_t CB_Y = tt::CBIndex::c_1;
constexpr uint32_t CB_TAKE = tt::CBIndex::c_2;
constexpr uint32_t CB_DOWN = tt::CBIndex::c_3;
constexpr uint32_t CB_INJECT = tt::CBIndex::c_4;
constexpr uint32_t CB_UP = tt::CBIndex::c_5;
constexpr uint32_t CB_SCALE = tt::CBIndex::c_6;
constexpr uint32_t CB_REDUCE_IN = tt::CBIndex::c_7;
constexpr uint32_t CB_FACTORS = tt::CBIndex::c_8;
constexpr uint32_t CB_Z = tt::CBIndex::c_9;
constexpr uint32_t CB_RL = tt::CBIndex::c_10;
constexpr uint32_t CB_GSIG = tt::CBIndex::c_11;
constexpr uint32_t CB_TAKE2 = tt::CBIndex::c_12;
constexpr uint32_t CB_U = tt::CBIndex::c_13;
constexpr uint32_t CB_NEW = tt::CBIndex::c_16;
constexpr uint32_t CB_NORMED = tt::CBIndex::c_17;
constexpr uint32_t CB_SQUARES = tt::CBIndex::c_18;
constexpr uint32_t CB_PARTS = tt::CBIndex::c_19;
constexpr uint32_t CB_INVERSE = tt::CBIndex::c_20;
constexpr uint32_t CB_MIXED = tt::CBIndex::c_21;
constexpr uint32_t CB_X = tt::CBIndex::c_22;
constexpr uint32_t CB_TAKEN = tt::CBIndex::c_23;
constexpr uint32_t CB_SQ4 = tt::CBIndex::c_24;
constexpr uint32_t CB_INJ_PART = tt::CBIndex::c_28;
constexpr uint32_t CB_FRESH = tt::CBIndex::c_29;
constexpr uint32_t CB_SAVED = tt::CBIndex::c_30;

#ifdef TRISC_MATH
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

inline void hc_gather_squares_same_8() {
    _llk_math_eltwise_sfpu_start_(0);
    for (uint32_t g = 0u; g < 2u; ++g) {
        const uint32_t v = g << 1;
        const sfpi::vFloat a = hc_across(hc_f32_load(0u, v) + hc_f32_load(0u, v + 1u) + hc_f32_load(0u, v + 8u) + hc_f32_load(0u, v + 9u));
        hc_f32_store(0u, v, a);
        hc_f32_store(0u, v + 1u, a);
        hc_f32_store(0u, v + 8u, a);
        hc_f32_store(0u, v + 9u, a);
    }
    TTI_STALLWAIT(p_stall::STALL_MATH, p_stall::WAIT_SFPU);
    _llk_math_eltwise_sfpu_done_();
}

inline void hc_gather_squares_4_8() {
    _llk_math_eltwise_sfpu_start_(0);
    for (uint32_t g = 0u; g < 2u; ++g) {
        const uint32_t v = g << 1;
        const sfpi::vFloat a = hc_across(hc_f32_load(0u, v) + hc_f32_load(0u, v + 1u) + hc_f32_load(0u, v + 8u) + hc_f32_load(0u, v + 9u));
        const sfpi::vFloat b = hc_across(hc_f32_load(1u, v) + hc_f32_load(1u, v + 1u) + hc_f32_load(1u, v + 8u) + hc_f32_load(1u, v + 9u));
        const sfpi::vFloat c = hc_across(hc_f32_load(2u, v) + hc_f32_load(2u, v + 1u) + hc_f32_load(2u, v + 8u) + hc_f32_load(2u, v + 9u));
        const sfpi::vFloat d = hc_across(hc_f32_load(3u, v) + hc_f32_load(3u, v + 1u) + hc_f32_load(3u, v + 8u) + hc_f32_load(3u, v + 9u));
        hc_f32_store(0u, v, a);
        hc_f32_store(0u, v + 1u, b);
        hc_f32_store(0u, v + 8u, c);
        hc_f32_store(0u, v + 9u, d);
    }
    TTI_STALLWAIT(p_stall::STALL_MATH, p_stall::WAIT_SFPU);
    _llk_math_eltwise_sfpu_done_();
}

template <uint32_t INV_D_BITS, uint32_t EPS_BITS>
inline void hc_invert_rms_8() {
    constexpr float inv_d = __builtin_bit_cast(float, INV_D_BITS);
    constexpr float eps = __builtin_bit_cast(float, EPS_BITS);
    _llk_math_eltwise_sfpu_start_(0);
    TTI_SFPCONFIG(0, 0xf, 1);
    for (uint32_t g = 0u; g < 2u; ++g) {
        const uint32_t v = g << 1;
        sfpi::vFloat y = hc_f32_load(0u, v);
        const sfpi::vFloat s1 = hc_f32_load(0u, v + 1u);
        v_if ((sfpi::vConstTileId & 12) == 4) {
            y = s1;
        }
        v_endif;
        const sfpi::vFloat s2 = hc_f32_load(0u, v + 8u);
        v_if ((sfpi::vConstTileId & 12) == 8) {
            y = s2;
        }
        v_endif;
        const sfpi::vFloat s3 = hc_f32_load(0u, v + 9u);
        v_if ((sfpi::vConstTileId & 12) == 12) {
            y = s3;
        }
        v_endif;
        const sfpi::vFloat inv = hc_inverse_root(y * inv_d + eps);
        hc_f32_store(0u, v, inv);
        hc_f32_store(0u, v + 1u, inv);
        hc_f32_store(0u, v + 8u, 0.0f);
        hc_f32_store(0u, v + 9u, 0.0f);
    }
    TTI_STALLWAIT(p_stall::STALL_MATH, p_stall::WAIT_SFPU);
    _llk_math_eltwise_sfpu_done_();
}

inline void hc_expand_quad_to_4_8() {
    _llk_math_eltwise_sfpu_start_(0);
    TTI_SFPCONFIG(0, 0xf, 1);
    for (uint32_t g = 0u; g < 2u; ++g) {
        const uint32_t v = g << 1;
        const sfpi::vFloat q = hc_f32_load(0u, v);
        const sfpi::vFloat s0 = hc_of_stream<0u>(q);
        const sfpi::vFloat s1 = hc_of_stream<1u>(q);
        const sfpi::vFloat s2 = hc_of_stream<2u>(q);
        const sfpi::vFloat s3 = hc_of_stream<3u>(q);
        hc_f32_store(0u, v, s0);
        hc_f32_store(0u, v + 1u, s0);
        hc_f32_store(0u, v + 8u, s0);
        hc_f32_store(0u, v + 9u, s0);
        hc_f32_store(1u, v, s1);
        hc_f32_store(1u, v + 1u, s1);
        hc_f32_store(1u, v + 8u, s1);
        hc_f32_store(1u, v + 9u, s1);
        hc_f32_store(2u, v, s2);
        hc_f32_store(2u, v + 1u, s2);
        hc_f32_store(2u, v + 8u, s2);
        hc_f32_store(2u, v + 9u, s2);
        hc_f32_store(3u, v, s3);
        hc_f32_store(3u, v + 1u, s3);
        hc_f32_store(3u, v + 8u, s3);
        hc_f32_store(3u, v + 9u, s3);
    }
    TTI_STALLWAIT(p_stall::STALL_MATH, p_stall::WAIT_SFPU);
    _llk_math_eltwise_sfpu_done_();
}

inline void hc_bcast_col0_8() {
    _llk_math_eltwise_sfpu_start_(0);
    TTI_SFPCONFIG(0, 0xf, 1);
    for (uint32_t g = 0u; g < 2u; ++g) {
        const uint32_t v = g << 1;
        sfpi::vFloat x = hc_f32_load(0u, v);
        v_if ((sfpi::vConstTileId & 14) != 0) {
            x = 0.0f;
        }
        v_endif;
        x = hc_across(x);
        hc_f32_store(0u, v, x);
        hc_f32_store(0u, v + 1u, x);
        hc_f32_store(0u, v + 8u, x);
        hc_f32_store(0u, v + 9u, x);
    }
    TTI_STALLWAIT(p_stall::STALL_MATH, p_stall::WAIT_SFPU);
    _llk_math_eltwise_sfpu_done_();
}
#endif

template <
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
struct GatedDecCompute {
    static constexpr bool ADDS = (UPDATE_MODE == 1u);
    static constexpr bool BEGINS = (UPDATE_MODE == 2u);
    static constexpr uint32_t TAKE_CNT = (HAS_SH_GATED != 0u) ? (YS - 1u) : YS;

    inline void add_scaled_y_term(uint32_t cb_q, uint32_t q_idx, uint32_t y_idx, bool first_term) {
        cb_reserve_back(CB_U, STREAMS);
        reconfig_full_operand_srca(cb_q);
        copy_init(cb_q);
        tile_regs_acquire();
        copy_tile(cb_q, q_idx, 0u);
        MATH((hc_expand_quad_to_4_8()));
        tile_regs_commit();
        tile_regs_wait();
        pack_reconfig_data_format(CB_U);
        for (uint32_t s = 0u; s < STREAMS; ++s) {
            pack_tile<true>(s, CB_U, s);
        }
        tile_regs_release();
        cb_push_back(CB_U, STREAMS);
        cb_wait_front(CB_U, STREAMS);

        cb_reserve_back(CB_NORMED, STREAMS);
        reconfig_full_operand(CB_Y, CB_U);
        mul_init(CB_Y, CB_U);
        tile_regs_acquire();
        for (uint32_t s = 0u; s < STREAMS; ++s) {
            mul_tiles(CB_Y, CB_U, y_idx, s, s);
        }
        tile_regs_commit();
        tile_regs_wait();
        pack_reconfig_data_format(CB_NORMED);
        for (uint32_t s = 0u; s < STREAMS; ++s) {
            pack_tile<true>(s, CB_NORMED, s);
        }
        tile_regs_release();
        cb_push_back(CB_NORMED, STREAMS);
        cb_pop_front(CB_U, STREAMS);
        cb_wait_front(CB_NORMED, STREAMS);

        if (first_term) {
            cb_reserve_back(CB_SQ4, STREAMS);
            reconfig_full_operand(CB_H, CB_NORMED);
            add_init(CB_H, CB_NORMED);
            tile_regs_acquire();
            for (uint32_t s = 0u; s < STREAMS; ++s) {
                add_tiles(CB_H, CB_NORMED, s, s, s);
            }
            tile_regs_commit();
            tile_regs_wait();
            pack_reconfig_data_format(CB_SQ4);
            for (uint32_t s = 0u; s < STREAMS; ++s) {
                pack_tile<true>(s, CB_SQ4, s);
            }
            tile_regs_release();
            cb_push_back(CB_SQ4, STREAMS);
            cb_pop_front(CB_NORMED, STREAMS);
            cb_wait_front(CB_SQ4, STREAMS);
        } else {
            cb_reserve_back(CB_U, STREAMS);
            reconfig_full_operand(CB_SQ4, CB_NORMED);
            add_init(CB_SQ4, CB_NORMED);
            tile_regs_acquire();
            for (uint32_t s = 0u; s < STREAMS; ++s) {
                add_tiles(CB_SQ4, CB_NORMED, s, s, s);
            }
            tile_regs_commit();
            tile_regs_wait();
            pack_reconfig_data_format(CB_U);
            for (uint32_t s = 0u; s < STREAMS; ++s) {
                pack_tile<true>(s, CB_U, s);
            }
            tile_regs_release();
            cb_push_back(CB_U, STREAMS);
            cb_pop_front(CB_SQ4, STREAMS);
            cb_pop_front(CB_NORMED, STREAMS);
            cb_wait_front(CB_U, STREAMS);

            cb_reserve_back(CB_SQ4, STREAMS);
            reconfig_full_operand_srca(CB_U);
            copy_init(CB_U);
            tile_regs_acquire();
            for (uint32_t s = 0u; s < STREAMS; ++s) {
                copy_tile(CB_U, s, s);
            }
            tile_regs_commit();
            tile_regs_wait();
            pack_reconfig_data_format(CB_SQ4);
            for (uint32_t s = 0u; s < STREAMS; ++s) {
                pack_tile<true>(s, CB_SQ4, s);
            }
            tile_regs_release();
            cb_push_back(CB_SQ4, STREAMS);
            cb_pop_front(CB_U, STREAMS);
            cb_wait_front(CB_SQ4, STREAMS);
        }
    }

    inline void write_step() {
        if constexpr (READS == 0u) {
            cb_wait_front(CB_H, STREAMS);
            cb_reserve_back(CB_NEW, STREAMS);
            reconfig_full_operand_srca(CB_H);
            copy_init(CB_H);
            tile_regs_acquire();
            for (uint32_t s = 0u; s < STREAMS; ++s) {
                copy_tile(CB_H, s, s);
            }
            tile_regs_commit();
            tile_regs_wait();
            pack_reconfig_data_format(CB_NEW);
            for (uint32_t s = 0u; s < STREAMS; ++s) {
                pack_tile<true>(s, CB_NEW, s);
            }
            tile_regs_release();
            cb_push_back(CB_NEW, STREAMS);
            cb_pop_front(CB_H, STREAMS);
            return;
        }

        if constexpr (ADDS) {
            cb_wait_front(CB_TAKE, TAKE_CNT * PAGES8);
        }
        if constexpr (YS != 0u) {
            cb_wait_front(CB_Y, YS);
        }
        if constexpr (!BEGINS) {
            cb_wait_front(CB_H, STREAMS);
        }
        if constexpr (HAS_SH_GATED != 0u) {
            cb_wait_front(CB_RL, 1u);
            cb_reserve_back(CB_GSIG, 1u);
            reconfig_full_operand_srca(CB_RL);
            copy_init(CB_RL);
            tile_regs_acquire();
            copy_tile(CB_RL, 0u, 0u);
            sigmoid_tile_init();
            sigmoid_tile(0u);
            MATH((hc_bcast_col0_8()));
            tile_regs_commit();
            tile_regs_wait();
            pack_reconfig_data_format(CB_GSIG);
            pack_tile<true>(0u, CB_GSIG, 0u);
            tile_regs_release();
            cb_push_back(CB_GSIG, 1u);
            cb_pop_front(CB_RL, 1u);

            cb_wait_front(CB_GSIG, 1u);
            cb_reserve_back(CB_TAKE2, PAGES8);
            reconfig_full_operand(CB_TAKE, CB_GSIG);
            mul_init(CB_TAKE, CB_GSIG);
            tile_regs_acquire();
            mul_tiles(CB_TAKE, CB_GSIG, (TAKE_CNT - 1u) * PAGES8, 0u, 0u);
            tile_regs_commit();
            tile_regs_wait();
            pack_reconfig_data_format(CB_TAKE2);
            pack_tile<true>(0u, CB_TAKE2, 0u);
            tile_regs_release();
            cb_push_back(CB_TAKE2, PAGES8);
            cb_pop_front(CB_GSIG, 1u);
            cb_wait_front(CB_TAKE2, PAGES8);
        }

        cb_reserve_back(CB_NEW, STREAMS);
        cb_reserve_back(CB_SQUARES, 1u);

        if constexpr (BEGINS) {
            reconfig_full_operand_srca(CB_Y);
            copy_init(CB_Y);
            tile_regs_acquire();
            copy_tile(CB_Y, 0u, 0u);
            tile_regs_commit();
            tile_regs_wait();
            pack_reconfig_data_format(CB_NEW);
            for (uint32_t s = 0u; s < STREAMS; ++s) {
                pack_tile<true>(0u, CB_NEW, s);
            }
            tile_regs_release();

            reconfig_full_operand(CB_Y, CB_Y);
            mul_init(CB_Y, CB_Y);
            tile_regs_acquire();
            mul_tiles(CB_Y, CB_Y, 0u, 0u, 0u);
            MATH((hc_gather_squares_same_8()));
            tile_regs_commit();
            tile_regs_wait();
            pack_reconfig_data_format(CB_SQUARES);
            pack_tile<true>(0u, CB_SQUARES, 0u);
            tile_regs_release();
        } else if constexpr (!ADDS) {
            reconfig_full_operand_srca(CB_H);
            copy_init(CB_H);
            tile_regs_acquire();
            for (uint32_t s = 0u; s < STREAMS; ++s) {
                copy_tile(CB_H, s, s);
            }
            tile_regs_commit();
            tile_regs_wait();
            pack_reconfig_data_format(CB_NEW);
            for (uint32_t s = 0u; s < STREAMS; ++s) {
                pack_tile<true>(s, CB_NEW, s);
            }
            tile_regs_release();

            reconfig_full_operand(CB_H, CB_H);
            mul_init(CB_H, CB_H);
            tile_regs_acquire();
            for (uint32_t s = 0u; s < STREAMS; ++s) {
                mul_tiles(CB_H, CB_H, s, s, s);
            }
            MATH((hc_gather_squares_4_8()));
            tile_regs_commit();
            tile_regs_wait();
            pack_reconfig_data_format(CB_SQUARES);
            pack_tile<true>(0u, CB_SQUARES, 0u);
            tile_regs_release();
        } else {
            add_scaled_y_term(CB_TAKE, 0u, 0u, true);
            if constexpr (TAKE_CNT >= 2u) {
                add_scaled_y_term(CB_TAKE, PAGES8, 1u, false);
            }
            if constexpr (HAS_SH_GATED != 0u) {
                add_scaled_y_term(CB_TAKE2, 0u, YS - 1u, false);
            }

            reconfig_full_operand_srca(CB_SQ4);
            copy_init(CB_SQ4);
            tile_regs_acquire();
            for (uint32_t s = 0u; s < STREAMS; ++s) {
                copy_tile(CB_SQ4, s, s);
            }
            tile_regs_commit();
            tile_regs_wait();
            pack_reconfig_data_format(CB_NEW);
            for (uint32_t s = 0u; s < STREAMS; ++s) {
                pack_tile<true>(s, CB_NEW, s);
            }
            tile_regs_release();

            reconfig_full_operand(CB_SQ4, CB_SQ4);
            mul_init(CB_SQ4, CB_SQ4);
            tile_regs_acquire();
            for (uint32_t s = 0u; s < STREAMS; ++s) {
                mul_tiles(CB_SQ4, CB_SQ4, s, s, s);
            }
            MATH((hc_gather_squares_4_8()));
            tile_regs_commit();
            tile_regs_wait();
            pack_reconfig_data_format(CB_SQUARES);
            pack_tile<true>(0u, CB_SQUARES, 0u);
            tile_regs_release();

            cb_pop_front(CB_SQ4, STREAMS);
        }

        cb_push_back(CB_NEW, STREAMS);
        cb_push_back(CB_SQUARES, 1u);
        if constexpr (STORES != 0u) {
            cb_reserve_back(CB_FRESH, 1u);
            cb_push_back(CB_FRESH, 1u);
        }
        if constexpr (HAS_SH_GATED != 0u) {
            cb_pop_front(CB_TAKE2, PAGES8);
        }
        if constexpr (YS != 0u) {
            cb_pop_front(CB_Y, YS);
        }
        if constexpr (ADDS) {
            cb_pop_front(CB_TAKE, TAKE_CNT * PAGES8);
        }
        if constexpr (!BEGINS) {
            cb_pop_front(CB_H, STREAMS);
        }
    }

    inline void norm_step() {
        cb_wait_front(CB_NEW, STREAMS);
        cb_wait_front(CB_FACTORS, PAGES8);

        cb_reserve_back(CB_SQ4, STREAMS);
        reconfig_full_operand_srca(CB_FACTORS);
        copy_init(CB_FACTORS);
        tile_regs_acquire();
        copy_tile(CB_FACTORS, 0u, 0u);
        MATH((hc_expand_quad_to_4_8()));
        tile_regs_commit();
        tile_regs_wait();
        pack_reconfig_data_format(CB_SQ4);
        for (uint32_t s = 0u; s < STREAMS; ++s) {
            pack_tile<true>(s, CB_SQ4, s);
        }
        tile_regs_release();
        cb_push_back(CB_SQ4, STREAMS);
        cb_pop_front(CB_FACTORS, PAGES8);
        cb_wait_front(CB_SQ4, STREAMS);

        cb_reserve_back(CB_NORMED, STREAMS);
        reconfig_full_operand(CB_NEW, CB_SQ4);
        mul_init(CB_NEW, CB_SQ4);
        tile_regs_acquire();
        for (uint32_t s = 0u; s < STREAMS; ++s) {
            mul_tiles(CB_NEW, CB_SQ4, s, s, s);
        }
        tile_regs_commit();
        tile_regs_wait();
        pack_reconfig_data_format(CB_NORMED);
        for (uint32_t s = 0u; s < STREAMS; ++s) {
            pack_tile<true>(s, CB_NORMED, s);
        }
        tile_regs_release();
        cb_push_back(CB_NORMED, STREAMS);
        cb_pop_front(CB_SQ4, STREAMS);
        if constexpr (STORES != 0u) {
            cb_wait_front(CB_SAVED, 1u);
            cb_pop_front(CB_SAVED, 1u);
        }
        cb_pop_front(CB_NEW, STREAMS);

        cb_wait_front(CB_NORMED, STREAMS);
        cb_wait_front(CB_DOWN, STREAMS * RANK);

        reconfig_full_operand(CB_DOWN, CB_NORMED);
        matmul_block_init(CB_NORMED, CB_DOWN, false, 4u, 1u, 1u);
        for (uint32_t q0 = 0u; q0 < RANK; q0 += 4u) {
            cb_reserve_back(CB_PARTS, 4u);
            tile_regs_acquire();
            for (uint32_t s = 0u; s < STREAMS; ++s) {
                matmul_block(CB_NORMED, CB_DOWN, s, s * RANK + q0, 0u, false, 4u, 1u, 1u);
            }
            tile_regs_commit();
            tile_regs_wait();
            pack_reconfig_data_format(CB_PARTS);
            for (uint32_t j = 0u; j < 4u; ++j) {
                pack_tile<true>(j, CB_PARTS, j);
            }
            tile_regs_release();
            cb_push_back(CB_PARTS, 4u);
        }
        cb_pop_front(CB_DOWN, STREAMS * RANK);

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
            pack_reconfig_data_format(CB_INJ_PART);
            pack_tile<true>(0u, CB_INJ_PART, 0u);
            tile_regs_release();
            cb_push_back(CB_INJ_PART, 1u);
            cb_pop_front(CB_INJECT, STREAMS);
        }
    }

    inline void read_step() {
        cb_wait_front(CB_Z, RANK);
        cb_wait_front(CB_UP, STREAMS * RANK);
        cb_reserve_back(CB_U, STREAMS);
        reconfig_full_operand(CB_UP, CB_Z);
        matmul_block_init(CB_Z, CB_UP, false, STREAMS, 1u, 1u);
        tile_regs_acquire();
        for (uint32_t k = 0u; k < RANK; ++k) {
            matmul_block(CB_Z, CB_UP, k, k * STREAMS, 0u, false, STREAMS, 1u, 1u);
        }
        sigmoid_tile_init();
        for (uint32_t s = 0u; s < STREAMS; ++s) {
            sigmoid_tile(s);
        }
        tile_regs_commit();
        tile_regs_wait();
        pack_reconfig_data_format(CB_U);
        for (uint32_t s = 0u; s < STREAMS; ++s) {
            pack_tile<true>(s, CB_U, s);
        }
        tile_regs_release();
        cb_push_back(CB_U, STREAMS);
        cb_pop_front(CB_UP, STREAMS * RANK);
        cb_pop_front(CB_Z, RANK);

        cb_wait_front(CB_SCALE, STREAMS);
        cb_reserve_back(CB_SQ4, STREAMS);
        reconfig_full_operand(CB_NORMED, CB_SCALE);
        mul_init(CB_NORMED, CB_SCALE);
        tile_regs_acquire();
        for (uint32_t s = 0u; s < STREAMS; ++s) {
            mul_tiles(CB_NORMED, CB_SCALE, s, s, s);
        }
        tile_regs_commit();
        tile_regs_wait();
        pack_reconfig_data_format(CB_SQ4);
        for (uint32_t s = 0u; s < STREAMS; ++s) {
            pack_tile<true>(s, CB_SQ4, s);
        }
        tile_regs_release();
        cb_push_back(CB_SQ4, STREAMS);
        cb_pop_front(CB_NORMED, STREAMS);
        cb_pop_front(CB_SCALE, STREAMS);

        cb_wait_front(CB_SQ4, STREAMS);
        cb_wait_front(CB_U, STREAMS);
        cb_reserve_back(CB_X, 1u);
        reconfig_full_operand(CB_SQ4, CB_U);
        mul_init(CB_SQ4, CB_U);
        tile_regs_acquire();
        for (uint32_t s = 0u; s < STREAMS; ++s) {
            mul_tiles(CB_SQ4, CB_U, s, s, s);
        }
        add_binary_tile_init();
        add_binary_tile(0u, 1u, 0u);
        add_binary_tile(2u, 3u, 2u);
        add_binary_tile(0u, 2u, 0u);
        binop_with_scalar_tile_init();
        mul_unary_tile(0u, INV_M_BITS);
        tile_regs_commit();
        tile_regs_wait();
        pack_reconfig_data_format(CB_X);
        pack_tile<true>(0u, CB_X, 0u);
        tile_regs_release();
        cb_push_back(CB_X, 1u);
        cb_pop_front(CB_SQ4, STREAMS);
        cb_pop_front(CB_U, STREAMS);
    }

    inline void run_root() {
        compute_kernel_hw_startup<SrcOrder::Regular>(CB_REDUCE_IN, CB_REDUCE_IN, CB_INVERSE);
        MATH((TTI_SFPCONFIG(0, 0xf, 1)));
        cb_wait_front(CB_REDUCE_IN, PARTS);
        cb_reserve_back(CB_INVERSE, 1u);
        reconfig_full_operand(CB_REDUCE_IN, CB_REDUCE_IN);
        add_init(CB_REDUCE_IN, CB_REDUCE_IN, true);
        tile_regs_acquire();
        for (uint32_t i = 0u; i < PARTS; i += 2u) {
            add_tiles(CB_REDUCE_IN, CB_REDUCE_IN, i, i + 1u, 0u);
        }
        MATH((hc_invert_rms_8<INV_D_BITS, EPS_BITS>()));
        tile_regs_commit();
        tile_regs_wait();
        pack_reconfig_data_format(CB_INVERSE);
        pack_tile<true>(0u, CB_INVERSE, 0u);
        tile_regs_release();
        cb_push_back(CB_INVERSE, 1u);
        cb_pop_front(CB_REDUCE_IN, PARTS);
    }

    inline void run_sum(uint32_t sum_id) {
        const uint32_t dst_cb = (sum_id < RANK) ? CB_MIXED : CB_TAKEN;
        compute_kernel_hw_startup<SrcOrder::Regular>(CB_REDUCE_IN, CB_REDUCE_IN, dst_cb);
        cb_wait_front(CB_REDUCE_IN, PARTS);
        cb_reserve_back(dst_cb, 1u);
        reconfig_full_operand(CB_REDUCE_IN, CB_REDUCE_IN);
        add_init(CB_REDUCE_IN, CB_REDUCE_IN, true);
        tile_regs_acquire();
        for (uint32_t i = 0u; i < PARTS; i += 2u) {
            add_tiles(CB_REDUCE_IN, CB_REDUCE_IN, i, i + 1u, 0u);
        }
        if (sum_id < RANK) {
            silu_tile_init();
            silu_tile(0u);
        } else {
            sigmoid_tile_init();
            sigmoid_tile(0u);
            binop_with_scalar_tile_init();
            mul_unary_tile(0u, 0x40000000u);
        }
        tile_regs_commit();
        tile_regs_wait();
        pack_reconfig_data_format(dst_cb);
        pack_tile<true>(0u, dst_cb, 0u);
        tile_regs_release();
        cb_push_back(dst_cb, 1u);
        cb_pop_front(CB_REDUCE_IN, PARTS);
    }

    inline void run_line() {
        compute_kernel_hw_startup<SrcOrder::Regular>(CB_NEW, CB_NEW, CB_NEW);
        MATH((TTI_SFPCONFIG(0, 0xf, 1)));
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
    constexpr uint32_t stores = get_compile_time_arg_val(2);
    constexpr uint32_t reads = get_compile_time_arg_val(3);
    constexpr uint32_t takes = get_compile_time_arg_val(4);
    constexpr uint32_t has_sh_gated = get_compile_time_arg_val(5);
    constexpr uint32_t eps_bits = get_compile_time_arg_val(6);
    constexpr uint32_t inv_d_bits = get_compile_time_arg_val(7);
    constexpr uint32_t inv_m_bits = get_compile_time_arg_val(8);

    const uint32_t role = get_arg_val<uint32_t>(0);
    const uint32_t id = get_arg_val<uint32_t>(1);

    GatedDecCompute<
        update_mode, ys, stores, reads, takes, has_sh_gated,
        eps_bits, inv_d_bits, inv_m_bits
    > worker{};

    if (role == 0u) {
        worker.run_line();
    } else if constexpr (reads != 0u) {
        if (role == 1u) {
            worker.run_root();
        } else {
            worker.run_sum(id);
        }
    }
}
