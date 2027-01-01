#include <cstdint>
#include "api/compute/compute_kernel_api.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/common.h"
#include "api/compute/reconfig_data_format.h"
#include "api/compute/tile_move_copy.h"
#include "api/compute/matmul.h"
#include "api/compute/transpose.h"
#include "api/compute/eltwise_binary.h"
#include "api/compute/eltwise_unary/rsqrt.h"
#include "api/compute/pack.h"
#include "../bh_replay_mm.hpp"

namespace {

constexpr tt::CBIndex CB_S_IN = tt::CBIndex::c_0;
constexpr tt::CBIndex CB_Z = tt::CBIndex::c_3;
constexpr tt::CBIndex CB_SN = tt::CBIndex::c_6;
constexpr tt::CBIndex CB_INV_D = tt::CBIndex::c_8;
constexpr tt::CBIndex CB_PKT = tt::CBIndex::c_16;
constexpr tt::CBIndex CB_OUT = tt::CBIndex::c_17;
constexpr tt::CBIndex CB_S = tt::CBIndex::c_18;
constexpr tt::CBIndex CB_S_WR = tt::CBIndex::c_19;
constexpr tt::CBIndex CB_E = tt::CBIndex::c_20;
constexpr tt::CBIndex CB_O = tt::CBIndex::c_21;
constexpr tt::CBIndex CB_TMP = tt::CBIndex::c_22;
constexpr tt::CBIndex CB_TURN = tt::CBIndex::c_25;

constexpr uint32_t PKT_M = 0u;
constexpr uint32_t PKT_N = 4u;
constexpr uint32_t PKT_WT = 8u;
constexpr uint32_t PKT_Z = 12u;
constexpr uint32_t PKT_Y = 16u;
constexpr uint32_t PKT_TILES = 20u;

constexpr uint32_t TASK_INIT_LOAD = 1u;
constexpr uint32_t TASK_INIT_ZERO = 2u;
constexpr uint32_t TASK_BLOCK = 3u;
constexpr uint32_t TASK_FINAL = 4u;

constexpr uint32_t MODE_STAYS = 0u;
constexpr uint32_t MODE_TAKEN_UP = 1u;
constexpr uint32_t MODE_FORGOTTEN = 2u;

#ifdef TRISC_MATH
constexpr uint32_t SFP_F32 = sfpi::SFPLOAD_MOD0_FMT_FP32;
constexpr uint32_t SFP_ONE = p_sfpu::LCONST_1;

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

template <uint32_t IDX, uint32_t BITS>
inline void sfp_set_const() {
    TTI_SFPLOADI(0, sfpi::SFPLOADI_MOD0_FLOATA, BITS);
    TTI_SFPCONFIG(0, IDX, 0);
}

inline void sfp_restore_const() {
    TTI_SFPLOADI(0, sfpi::SFPLOADI_MOD0_FLOATB, 0xbf80);
    TTI_SFPCONFIG(0, 11, 0);
}

inline void fast_scale_4(uint32_t scale_bits) {
    const sfpi::vFloat s = __builtin_bit_cast(float, scale_bits);
    for (uint32_t t = 0u; t < 4u; ++t) {
        _llk_math_eltwise_sfpu_start_(t);
#pragma GCC unroll 8
        for (uint32_t i = 0u; i < 32u; ++i) {
            f32_store(0u, i, f32_load(0u, i) * s);
        }
    }
    TTI_STALLWAIT(p_stall::STALL_MATH, p_stall::WAIT_SFPU);
    _llk_math_eltwise_sfpu_done_();
}

inline void fast_rmsnorm_half_4() {
    _llk_math_eltwise_sfpu_start_(0);
    for (uint32_t g = 0u; g < 8u; ++g) {
        sfpi::vFloat sum = 0.0f;
#pragma GCC unroll 4
        for (uint32_t t = 0u; t < 4u; ++t) {
            const sfpi::vFloat x0 = f32_load(t, 0u);
            sum = x0 * x0 + sum;
            const sfpi::vFloat x1 = f32_load(t, 1u);
            sum = x1 * x1 + sum;
            const sfpi::vFloat x2 = f32_load(t, 8u);
            sum = x2 * x2 + sum;
            const sfpi::vFloat x3 = f32_load(t, 9u);
            sum = x3 * x3 + sum;
        }
        const sfpi::vFloat inv = vec_inverse_root(vec_across(sum) * 0.0078125f + 1e-6f) * 0.5f;
#pragma GCC unroll 4
        for (uint32_t t = 0u; t < 4u; ++t) {
            f32_store(t, 0u, f32_load(t, 0u) * inv);
            f32_store(t, 1u, f32_load(t, 1u) * inv);
            f32_store(t, 8u, f32_load(t, 8u) * inv);
            f32_store(t, 9u, f32_load(t, 9u) * inv);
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

inline void fast_sigmoid2_4() {
    _llk_math_eltwise_sfpu_start_(0);
    sfp_set_const<11, 0xa88b>();
    sfp_set_const<12, 0x300d>();
    sfp_set_const<13, 0xa974>();
    sfp_set_const<14, 0x3505>();
    TTI_SFPLOADI(6, sfpi::SFPLOADI_MOD0_FLOATA, 0x37d4);
    TTI_SFPLOADI(7, sfpi::SFPLOADI_MOD0_FLOATB, 0x4000);
    TTI_REPLAY(0, 32, 1, 1);
    TTI_SFPLOAD(0, SFP_F32, ckernel::ADDR_MOD_7, 0);
    TTI_SFPLOAD(1, SFP_F32, ckernel::ADDR_MOD_7, 2);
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
    for (uint32_t i = 1u; i < 64u; ++i) {
        TTI_REPLAY(0, 32, 0, 0);
    }
    TTI_STALLWAIT(p_stall::STALL_MATH, p_stall::WAIT_SFPU);
    sfp_restore_const();
    _llk_math_eltwise_sfpu_done_();
}
#endif

struct KeeperTask {
    uint32_t what;
    uint32_t p1;
    uint32_t p2;
    uint32_t mode;
};

static inline KeeperTask recv_task(uint32_t task_ring_base, uint32_t& task_seq) {
    const uint32_t want = task_seq + 1u;
    const uint32_t slot_addr = task_ring_base + ((task_seq & 7u) << 6);
    volatile uint32_t* slot = reinterpret_cast<volatile uint32_t*>(slot_addr);
    do {
        asm volatile("fence" ::: "memory");
    } while (slot[0] != want);
    asm volatile("fence" ::: "memory");
    KeeperTask t{slot[1], slot[2], slot[3], slot[4]};
#if defined(TRISC_UNPACK)
    slot[8] = want;
    { const uint32_t f = slot[8]; asm volatile("addi zero, %0, 0" :: "r"(f) : "memory"); }
#elif defined(TRISC_MATH)
    slot[9] = want;
    { const uint32_t f = slot[9]; asm volatile("addi zero, %0, 0" :: "r"(f) : "memory"); }
#elif defined(TRISC_PACK)
    slot[10] = want;
    { const uint32_t f = slot[10]; asm volatile("addi zero, %0, 0" :: "r"(f) : "memory"); }
#endif
    ++task_seq;
    return t;
}

static inline void settle_state() {
    cb_reserve_back(CB_TURN, 1u);
    cb_push_back(CB_TURN, 1u);
    cb_wait_front(CB_TURN, 1u);
    cb_pop_front(CB_TURN, 1u);
}

static __attribute__((noinline)) void scale_state_inplace(uint32_t scale_bits) {
    reconfig_data_format_srca(CB_S);
    copy_init(CB_S);
    pack_reconfig_data_format(CB_S);
    for (uint32_t k = 0u; k < 4u; ++k) {
        tile_regs_acquire();
        for (uint32_t v = 0u; v < 4u; ++v) {
            copy_tile(CB_S, (k << 2) + v, v);
        }
        MATH((fast_scale_4(scale_bits)));
        tile_regs_commit();
        tile_regs_wait();
        for (uint32_t v = 0u; v < 4u; ++v) {
            pack_tile<true>(v, CB_S, (k << 2) + v);
        }
        tile_regs_release();
    }
    settle_state();
}

static __attribute__((noinline)) void do_block(uint32_t exp_neg_a, uint32_t scale2, uint32_t mode) {
    cb_wait_front(CB_PKT, PKT_TILES);

    reconfig_data_format<SrcOrder::Reverse>(CB_PKT, CB_S);
    bh_replay_mm_init<false>(CB_PKT, CB_S, 4u, 4u);
    UNPACK((bh_rflow::init(CB_PKT, CB_S, 4u, 4u)));
    pack_reconfig_data_format(CB_TMP);

    tile_regs_acquire();
    UNPACK((bh_rflow::row(CB_PKT, CB_S, PKT_M, 0u)));
    bh_replay_mm_math(0u, 4u, 4u);
    if (exp_neg_a != 0x3F800000u) {
        MATH((fast_scale_4(exp_neg_a)));
    }
    tile_regs_commit();
    tile_regs_wait();
    cb_reserve_back(CB_TMP, 4u);
    for (uint32_t d = 0u; d < 4u; ++d) {
        pack_tile<true>(d, CB_TMP, d);
    }
    cb_push_back(CB_TMP, 4u);
    tile_regs_release();

    tile_regs_acquire();
    UNPACK((bh_rflow::row(CB_PKT, CB_S, PKT_N, 0u)));
    bh_replay_mm_math(0u, 4u, 4u);
    if (exp_neg_a != 0x3F800000u) {
        MATH((fast_scale_4(exp_neg_a)));
    }
    tile_regs_commit();
    tile_regs_wait();
    cb_reserve_back(CB_O, 4u);
    for (uint32_t d = 0u; d < 4u; ++d) {
        pack_tile<true>(d, CB_O, d);
    }
    cb_push_back(CB_O, 4u);
    tile_regs_release();
    UNPACK((bh_rflow::reset()));

    cb_wait_front(CB_TMP, 4u);
    reconfig_data_format<SrcOrder::Regular>(CB_PKT, CB_TMP);
    add_init(CB_PKT, CB_TMP);
    tile_regs_acquire();
    for (uint32_t d = 0u; d < 4u; ++d) {
        add_tiles(CB_PKT, CB_TMP, PKT_Z + d, d, d);
    }
    if (mode == MODE_STAYS && scale2 != 0x3F800000u) {
        MATH((fast_scale_4(scale2)));
    }
    tile_regs_commit();
    tile_regs_wait();
    cb_pop_front(CB_TMP, 4u);
    cb_reserve_back(CB_E, 4u);
    for (uint32_t d = 0u; d < 4u; ++d) {
        pack_tile<true>(d, CB_E, d);
    }
    cb_push_back(CB_E, 4u);
    tile_regs_release();

    cb_wait_front(CB_O, 4u);
    tile_regs_acquire();
    for (uint32_t d = 0u; d < 4u; ++d) {
        add_tiles(CB_PKT, CB_O, PKT_Y + d, d, d);
    }
    MATH((fast_rmsnorm_half_4()));
    tile_regs_commit();
    tile_regs_wait();
    cb_pop_front(CB_O, 4u);
    cb_reserve_back(CB_O, 4u);
    for (uint32_t d = 0u; d < 4u; ++d) {
        pack_tile<true>(d, CB_O, d);
    }
    cb_push_back(CB_O, 4u);
    tile_regs_release();

    if (mode == MODE_TAKEN_UP) {
        scale_state_inplace(scale2);
    }

    cb_wait_front(CB_E, 4u);
    reconfig_data_format<SrcOrder::Reverse>(CB_PKT, CB_E);
    bh_replay_mm_init<false>(CB_PKT, CB_E, 4u, 1u);
    UNPACK((bh_rflow::init(CB_PKT, CB_E, 4u, 1u)));
    if (mode != MODE_FORGOTTEN) {
        pack_reconfig_l1_acc(1);
    }
    for (uint32_t k = 0u; k < 4u; ++k) {
        tile_regs_acquire();
        UNPACK((bh_rflow::row(CB_PKT, CB_E, PKT_WT + k, 0u)));
        bh_replay_mm_math(0u, 4u, 1u);
        tile_regs_commit();
        tile_regs_wait();
        for (uint32_t v = 0u; v < 4u; ++v) {
            pack_tile<true>(v, CB_S, (k << 2) + v);
        }
        tile_regs_release();
    }
    UNPACK((bh_rflow::reset()));
    if (mode != MODE_FORGOTTEN) {
        pack_reconfig_l1_acc(0);
    }
    settle_state();
    cb_pop_front(CB_E, 4u);
    cb_pop_front(CB_PKT, PKT_TILES);

    cb_wait_front(CB_O, 4u);
    reconfig_data_format<SrcOrder::Regular>(CB_O, CB_SN);
    mul_init(CB_O, CB_SN);
    tile_regs_acquire();
    for (uint32_t d = 0u; d < 4u; ++d) {
        mul_tiles(CB_O, CB_SN, d, d, d);
    }
    tile_regs_commit();
    tile_regs_wait();
    cb_pop_front(CB_O, 4u);
    cb_reserve_back(CB_TMP, 4u);
    for (uint32_t d = 0u; d < 4u; ++d) {
        pack_tile<true>(d, CB_TMP, d);
    }
    cb_push_back(CB_TMP, 4u);
    tile_regs_release();

    cb_wait_front(CB_Z, 4u);
    reconfig_data_format_srca(CB_Z);
    copy_init(CB_Z);
    tile_regs_acquire();
    for (uint32_t d = 0u; d < 4u; ++d) {
        copy_tile(CB_Z, d, d);
    }
    MATH((fast_sigmoid2_4()));
    tile_regs_commit();
    tile_regs_wait();
    cb_pop_front(CB_Z, 4u);
    cb_reserve_back(CB_O, 4u);
    for (uint32_t d = 0u; d < 4u; ++d) {
        pack_tile<true>(d, CB_O, d);
    }
    cb_push_back(CB_O, 4u);
    tile_regs_release();

    cb_wait_front(CB_TMP, 4u);
    cb_wait_front(CB_O, 4u);
    reconfig_data_format<SrcOrder::Regular>(CB_TMP, CB_O);
    mul_init(CB_TMP, CB_O);
    tile_regs_acquire();
    for (uint32_t d = 0u; d < 4u; ++d) {
        mul_tiles(CB_TMP, CB_O, d, d, d);
    }
    tile_regs_commit();
    tile_regs_wait();
    cb_pop_front(CB_TMP, 4u);
    cb_pop_front(CB_O, 4u);
    pack_reconfig_data_format(CB_OUT);
    cb_reserve_back(CB_OUT, 4u);
    for (uint32_t d = 0u; d < 4u; ++d) {
        pack_tile<true>(d, CB_OUT, d);
    }
    cb_push_back(CB_OUT, 4u);
    tile_regs_release();
}

}

void kernel_main() {
    const uint32_t mt = get_arg_val<uint32_t>(0);
    const uint32_t sync_l1_addr = get_arg_val<uint32_t>(1);
    const uint32_t task_ring_base = sync_l1_addr + 512u;
    uint32_t task_seq = 0u;

    compute_kernel_hw_startup<SrcOrder::Reverse>(CB_PKT, CB_S, CB_E);
    rsqrt_tile_init();
    MATH((ckernel::addr_mod_t{.srca = {.incr = 0}, .srcb = {.incr = 0}, .dest = {.incr = 0}}.set(ckernel::ADDR_MOD_7)));
    cb_wait_front(CB_INV_D, 1u);
    cb_wait_front(CB_SN, 4u);

    const KeeperTask init_t = recv_task(task_ring_base, task_seq);
    cb_reserve_back(CB_S, 16u);
    pack_reconfig_data_format(CB_S);
    if (init_t.what == TASK_INIT_LOAD) {
        reconfig_data_format_srca(CB_S_IN);
        transpose_init(CB_S_IN);
        for (uint32_t cj = 0u; cj < 4u; ++cj) {
            cb_wait_front(CB_S_IN, 4u);
            tile_regs_acquire();
            for (uint32_t ri = 0u; ri < 4u; ++ri) {
                transpose_tile(CB_S_IN, ri, ri);
            }
            tile_regs_commit();
            tile_regs_wait();
            cb_pop_front(CB_S_IN, 4u);
            for (uint32_t ri = 0u; ri < 4u; ++ri) {
                pack_tile<true>(ri, CB_S, (cj << 2) + ri);
            }
            tile_regs_release();
        }
    } else {
        cb_wait_front(CB_S_IN, 4u);
        reconfig_data_format_srca(CB_S_IN);
        copy_init(CB_S_IN);
        for (uint32_t cj = 0u; cj < 4u; ++cj) {
            tile_regs_acquire();
            for (uint32_t ri = 0u; ri < 4u; ++ri) {
                copy_tile(CB_S_IN, ri, ri);
            }
            tile_regs_commit();
            tile_regs_wait();
            for (uint32_t ri = 0u; ri < 4u; ++ri) {
                pack_tile<true>(ri, CB_S, (cj << 2) + ri);
            }
            tile_regs_release();
        }
        cb_pop_front(CB_S_IN, 4u);
    }
    cb_push_back(CB_S, 16u);
    cb_wait_front(CB_S, 16u);

    for (;;) {
        const KeeperTask t = recv_task(task_ring_base, task_seq);
        if (t.what == TASK_BLOCK) {
            do_block(t.p1, t.p2, t.mode);
        } else {
            if (mt > 0u) {
                reconfig_data_format_srca(CB_S);
                transpose_init(CB_S);
                pack_reconfig_data_format(CB_S_WR);
                for (uint32_t ri = 0u; ri < 4u; ++ri) {
                    tile_regs_acquire();
                    for (uint32_t cj = 0u; cj < 4u; ++cj) {
                        transpose_tile(CB_S, (cj << 2) + ri, cj);
                    }
                    if (t.p1 != 0x3F800000u) {
                        MATH((fast_scale_4(t.p1)));
                    }
                    tile_regs_commit();
                    tile_regs_wait();
                    cb_reserve_back(CB_S_WR, 4u);
                    for (uint32_t cj = 0u; cj < 4u; ++cj) {
                        pack_tile<true>(cj, CB_S_WR, cj);
                    }
                    cb_push_back(CB_S_WR, 4u);
                    tile_regs_release();
                }
            }
            break;
        }
    }

    cb_pop_front(CB_S, 16u);
    cb_pop_front(CB_SN, 4u);
    cb_pop_front(CB_INV_D, 1u);
}
