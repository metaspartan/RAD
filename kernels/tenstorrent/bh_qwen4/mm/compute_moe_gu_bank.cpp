#include <cstdint>
#include "api/compute/compute_kernel_api.h"
#include "api/compute/tile_move_copy.h"
#include "api/compute/matmul.h"
#include "api/compute/bcast.h"
#include "api/compute/tilize.h"
#include "api/compute/pack.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/silu_glu.h"
#include "internal/tt-1xx/cache.h"
#include "../bh_replay_mm.hpp"

#ifdef TRISC_MATH
static inline void bh_scale_two_dst_rows_bf16(uint32_t tile_a, const uint16_t* wt16) {
    _llk_math_eltwise_sfpu_start_(tile_a);
    for (uint32_t g = 0u; g < 8u; ++g) {
        const uint32_t r0 = g << 2;
        ckernel::instrn_buffer[0] = TT_OP_SFPLOADI(0, sfpi::SFPLOADI_MOD0_FLOATB, wt16[r0 + 0u]);
        ckernel::instrn_buffer[0] = TT_OP_SFPLOADI(1, sfpi::SFPLOADI_MOD0_FLOATB, wt16[r0 + 1u]);
        ckernel::instrn_buffer[0] = TT_OP_SFPLOADI(2, sfpi::SFPLOADI_MOD0_FLOATB, wt16[r0 + 2u]);
        ckernel::instrn_buffer[0] = TT_OP_SFPLOADI(3, sfpi::SFPLOADI_MOD0_FLOATB, wt16[r0 + 3u]);
        TTI_SFPTRANSP(0, 0, 0, 0);
        sfpi::vFloat w = sfpi::l_reg[sfpi::LRegs::LReg0];
        const uint32_t base = ((g >> 2) << 4) + ((g & 3u) << 1);
        sfpi::vFloat a0 = sfpi::dst_reg[base + 0u];
        sfpi::vFloat a1 = sfpi::dst_reg[base + 1u];
        sfpi::dst_reg[base + 0u] = a0 * w;
        sfpi::dst_reg[base + 1u] = a1 * w;
        sfpi::vFloat a2 = sfpi::dst_reg[base + 8u];
        sfpi::vFloat a3 = sfpi::dst_reg[base + 9u];
        sfpi::dst_reg[base + 8u] = a2 * w;
        sfpi::dst_reg[base + 9u] = a3 * w;
        sfpi::vFloat b0 = sfpi::dst_reg[32u + base + 0u];
        sfpi::vFloat b1 = sfpi::dst_reg[32u + base + 1u];
        sfpi::dst_reg[32u + base + 0u] = b0 * w;
        sfpi::dst_reg[32u + base + 1u] = b1 * w;
        sfpi::vFloat b2 = sfpi::dst_reg[32u + base + 8u];
        sfpi::vFloat b3 = sfpi::dst_reg[32u + base + 9u];
        sfpi::dst_reg[32u + base + 8u] = b2 * w;
        sfpi::dst_reg[32u + base + 9u] = b3 * w;
    }
    _llk_math_eltwise_sfpu_done_();
}
#endif

void kernel_main() {
    uint32_t kt = get_arg_val<uint32_t>(0);
    uint32_t block_k = get_arg_val<uint32_t>(1);
    uint32_t sync_l1_addr = get_arg_val<uint32_t>(2);
    uint32_t single_tok = get_arg_val<uint32_t>(3);
    constexpr uint32_t preweight = get_compile_time_arg_val(0);

    volatile uint32_t* sp = reinterpret_cast<volatile uint32_t*>(sync_l1_addr);
    uint32_t v;
    do {
        asm volatile("fence" ::: "memory");
        v = sp[0];
    } while (v == 0u);
    asm volatile("fence" ::: "memory");
    uint32_t my_n_groups = v - 1u;
    uint32_t grp_cnts[192];
    uint32_t lim = (my_n_groups <= 192u) ? my_n_groups : 192u;
    for (uint32_t g = 0u; g < lim; ++g) {
        grp_cnts[g] = sp[64u + g];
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

    if (my_n_groups == 0u || kt == 0u) {
        return;
    }

    constexpr tt::CBIndex cb_in0 = tt::CBIndex::c_0;
    constexpr tt::CBIndex cb_in1 = (preweight >= 3u) ? tt::CBIndex::c_8 : tt::CBIndex::c_1;
    constexpr tt::CBIndex cb_wt = (preweight >= 3u) ? tt::CBIndex::c_1 : tt::CBIndex::c_3;
    constexpr tt::CBIndex cb_rm_a = tt::CBIndex::c_4;
    constexpr tt::CBIndex cb_til_out = tt::CBIndex::c_5;
    constexpr tt::CBIndex cb_out = tt::CBIndex::c_16;
    constexpr tt::CBIndex cb_raw = tt::CBIndex::c_24;
    constexpr tt::CBIndex cb_act = tt::CBIndex::c_25;

    if constexpr (preweight == 3u) {
        compute_kernel_hw_startup<SrcOrder::Reverse>(cb_in0, cb_in1, cb_til_out);
        const uint32_t full_b_tiles = kt * 4u;
        uint16_t wt16[32];
        for (uint32_t g = 0u; g < lim; ++g) {
            uint32_t bc = grp_cnts[g];
            cb_wait_front(cb_in1, full_b_tiles);
            for (uint32_t m = 0u; m < bc; ++m) {
                reconfig_data_format_srca(cb_rm_a);
                pack_reconfig_data_format(cb_til_out);
                tilize_init(cb_rm_a, 16u, cb_til_out);
                cb_wait_front(cb_rm_a, 16u);
                cb_reserve_back(cb_til_out, 16u);
                tilize_block(cb_rm_a, 16u, cb_til_out);
                cb_push_back(cb_til_out, 16u);
                cb_pop_front(cb_rm_a, 16u);
                tilize_uninit(cb_rm_a, cb_til_out);

                cb_wait_front(cb_wt, 1u);
                uint32_t wt_addr = get_tile_address(cb_wt, 0u);
                MATH({
                    invalidate_l1_cache();
                    const volatile uint16_t* wp = reinterpret_cast<const volatile uint16_t*>(wt_addr);
                    for (uint32_t r = 0u; r < 32u; ++r) {
                        wt16[r] = wp[r];
                    }
                    mailbox_write(ckernel::ThreadId::UnpackThreadId, 1u);
                });
                UNPACK({
                    (void)mailbox_read(ckernel::ThreadId::MathThreadId);
                });
                cb_pop_front(cb_wt, 1u);

                reconfig_data_format<SrcOrder::Reverse>(cb_in0, cb_in1);
                bh_replay_mm_init<false>(cb_in0, cb_in1, 4u, kt);
                UNPACK((bh_rflow::init(cb_in0, cb_in1, 4u, kt)));
                cb_wait_front(cb_in0, kt);
                tile_regs_acquire();
                UNPACK((bh_rflow::row(cb_in0, cb_in1, 0u, 0u)));
                bh_replay_mm_math(0u, 4u, kt);
                silu_glu_tile_init();
                silu_glu_tile(0u, 2u, 4u);
                silu_glu_tile(1u, 3u, 5u);
                MATH((bh_scale_two_dst_rows_bf16(4u, wt16)));
                tile_regs_commit();
                tile_regs_wait();
                pack_reconfig_data_format(cb_out);
                cb_reserve_back(cb_out, 2u);
                pack_tile(4u, cb_out);
                pack_tile(5u, cb_out);
                cb_push_back(cb_out, 2u);
                tile_regs_release();
                UNPACK((bh_rflow::reset()));
                cb_pop_front(cb_in0, kt);
            }
            cb_pop_front(cb_in1, full_b_tiles);
        }
        return;
    }

    if constexpr (preweight == 4u) {
        compute_kernel_hw_startup<SrcOrder::Reverse>(cb_in0, cb_in1, cb_out);
        bh_replay_mm_init<false>(cb_in0, cb_in1, 4u, kt);
        UNPACK((bh_rflow::init(cb_in0, cb_in1, 4u, kt)));
        const uint32_t full_b_tiles = kt * 4u;
        uint16_t wt16[32];
        for (uint32_t g = 0u; g < lim; ++g) {
            uint32_t bc = grp_cnts[g];
            cb_wait_front(cb_in1, full_b_tiles);
            for (uint32_t m = 0u; m < bc; ++m) {
                cb_wait_front(cb_wt, 1u);
                uint32_t wt_addr = get_tile_address(cb_wt, 0u);
                MATH({
                    invalidate_l1_cache();
                    const volatile uint16_t* wp = reinterpret_cast<const volatile uint16_t*>(wt_addr);
                    for (uint32_t r = 0u; r < 32u; ++r) {
                        wt16[r] = wp[r];
                    }
                    mailbox_write(ckernel::ThreadId::UnpackThreadId, 1u);
                });
                UNPACK({
                    (void)mailbox_read(ckernel::ThreadId::MathThreadId);
                });
                cb_pop_front(cb_wt, 1u);

                cb_wait_front(cb_in0, kt);
                tile_regs_acquire();
                UNPACK((bh_rflow::row(cb_in0, cb_in1, 0u, 0u)));
                bh_replay_mm_math(0u, 4u, kt);
                silu_glu_tile_init();
                silu_glu_tile(0u, 2u, 4u);
                silu_glu_tile(1u, 3u, 5u);
                MATH((bh_scale_two_dst_rows_bf16(4u, wt16)));
                tile_regs_commit();
                tile_regs_wait();
                cb_reserve_back(cb_out, 2u);
                pack_tile(4u, cb_out);
                pack_tile(5u, cb_out);
                cb_push_back(cb_out, 2u);
                tile_regs_release();
                cb_pop_front(cb_in0, kt);
            }
            cb_pop_front(cb_in1, full_b_tiles);
        }
        UNPACK((bh_rflow::reset()));
        return;
    }

    if constexpr (preweight == 2u) {
        compute_kernel_hw_startup<SrcOrder::Reverse>(cb_in0, cb_in1, cb_in0);
        const uint32_t full_b_tiles = kt * 4u;
        uint16_t wt16[32];
        for (uint32_t g = 0u; g < lim; ++g) {
            uint32_t bc = grp_cnts[g];
            cb_wait_front(cb_in1, full_b_tiles);
            for (uint32_t m = 0u; m < bc; ++m) {
                cb_wait_front(cb_wt, 1u);
                uint32_t wt_addr = get_tile_address(cb_wt, 0u);
                MATH({
                    invalidate_l1_cache();
                    const volatile uint16_t* wp = reinterpret_cast<const volatile uint16_t*>(wt_addr);
                    for (uint32_t r = 0u; r < 32u; ++r) {
                        wt16[r] = wp[r];
                    }
                    mailbox_write(ckernel::ThreadId::UnpackThreadId, 1u);
                });
                UNPACK({
                    (void)mailbox_read(ckernel::ThreadId::MathThreadId);
                });
                cb_pop_front(cb_wt, 1u);

                reconfig_data_format_srca(cb_rm_a);
                pack_reconfig_data_format(cb_in0);
                tilize_init(cb_rm_a, 16u, cb_in0);
                for (uint32_t kp = 0u; kp < 4u; ++kp) {
                    cb_wait_front(cb_rm_a, 16u);
                    cb_reserve_back(cb_in0, 16u);
                    tilize_block(cb_rm_a, 16u, cb_in0);
                    cb_push_back(cb_in0, 16u);
                    cb_pop_front(cb_rm_a, 16u);
                }
                tilize_uninit(cb_rm_a, cb_in0);
                reconfig_data_format<SrcOrder::Reverse>(cb_in0, cb_in1);
                bh_replay_mm_init<false>(cb_in0, cb_in1, 4u, kt);
                UNPACK((bh_rflow::init(cb_in0, cb_in1, 4u, kt)));
                cb_wait_front(cb_in0, kt);
                tile_regs_acquire();
                UNPACK((bh_rflow::row(cb_in0, cb_in1, 0u, 0u)));
                bh_replay_mm_math(0u, 4u, kt);
                silu_glu_tile_init();
                silu_glu_tile(0u, 2u, 4u);
                silu_glu_tile(1u, 3u, 5u);
                MATH((bh_scale_two_dst_rows_bf16(4u, wt16)));
                tile_regs_commit();
                tile_regs_wait();
                pack_reconfig_data_format(cb_out);
                cb_reserve_back(cb_out, 2u);
                pack_tile(4u, cb_out);
                pack_tile(5u, cb_out);
                cb_push_back(cb_out, 2u);
                tile_regs_release();
                UNPACK((bh_rflow::reset()));
                cb_pop_front(cb_in0, kt);
            }
            cb_pop_front(cb_in1, full_b_tiles);
        }
        return;
    }

    compute_kernel_hw_startup<SrcOrder::Reverse>(cb_in0, cb_in1, cb_out);

    if (single_tok != 0u) {
        matmul_block_init(cb_in0, cb_in1, false, 4u, 1u, kt);
        silu_glu_tile_init();
        cb_wait_front(cb_in0, kt);
        for (uint32_t i = 0u; i < lim; ++i) {
            tile_regs_acquire();
            for (uint32_t k0 = 0u; k0 < kt; k0 += block_k) {
                uint32_t cur_k = (k0 + block_k <= kt) ? block_k : (kt - k0);
                uint32_t b_cnt = cur_k * 4u;
                cb_wait_front(cb_in1, b_cnt);
                for (uint32_t ki = 0u; ki < cur_k; ++ki) {
                    matmul_block(cb_in0, cb_in1, k0 + ki, ki * 4u, 0u, false, 4u, 1u, kt);
                }
                cb_pop_front(cb_in1, b_cnt);
            }
            silu_glu_tile(0u, 2u, 4u);
            silu_glu_tile(1u, 3u, 5u);
            tile_regs_commit();
            tile_regs_wait();
            cb_reserve_back(cb_out, 2u);
            pack_tile(4u, cb_out);
            pack_tile(5u, cb_out);
            cb_push_back(cb_out, 2u);
            tile_regs_release();
        }
        cb_pop_front(cb_in0, kt);
    } else if constexpr (preweight != 0u) {
        const uint32_t full_b_tiles = kt * 4u;
        const uint32_t a_slot = block_k << 1;
        bool did_any = false;
        for (uint32_t g = 0u; g < lim; ++g) {
            uint32_t bc = grp_cnts[g];
            cb_wait_front(cb_in1, full_b_tiles);
            for (uint32_t m = 0u; m < bc; m += 2u) {
                uint32_t cur_m = (m + 2u <= bc) ? 2u : 1u;
                if (did_any) {
                    reconfig_data_format<SrcOrder::Reverse>(cb_in0, cb_in1);
                }
                did_any = true;
                matmul_block_init(cb_in0, cb_in1, false, 4u, cur_m, block_k);
                tile_regs_acquire();
                for (uint32_t k0 = 0u; k0 < kt; k0 += block_k) {
                    uint32_t cur_k = (k0 + block_k <= kt) ? block_k : (kt - k0);
                    cb_wait_front(cb_in0, a_slot);
                    for (uint32_t ki = 0u; ki < cur_k; ++ki) {
                        matmul_block(cb_in0, cb_in1, ki, (k0 + ki) * 4u, 0u, false, 4u, cur_m, block_k);
                    }
                    cb_pop_front(cb_in0, a_slot);
                }
                if (cur_m == 1u) {
                    silu_glu_tile_init();
                    silu_glu_tile(0u, 2u, 4u);
                    silu_glu_tile(1u, 3u, 5u);
                    tile_regs_commit();
                    tile_regs_wait();
                    cb_reserve_back(cb_act, 4u);
                    pack_tile(4u, cb_act);
                    pack_tile(5u, cb_act);
                    cb_push_back(cb_act, 4u);
                    tile_regs_release();
                    reconfig_data_format<SrcOrder::Regular>(cb_act, cb_wt);
                } else {
                    tile_regs_commit();
                    tile_regs_wait();
                    cb_reserve_back(cb_raw, 8u);
                    for (uint32_t di = 0u; di < 8u; ++di) {
                        pack_tile(di, cb_raw);
                    }
                    cb_push_back(cb_raw, 8u);
                    tile_regs_release();

                    cb_wait_front(cb_raw, 8u);
                    reconfig_data_format<SrcOrder::Regular>(cb_raw, cb_wt);
                    copy_init(cb_raw);
                    silu_glu_tile_init();
                    for (uint32_t mi = 0u; mi < 2u; ++mi) {
                        tile_regs_acquire();
                        uint32_t base = mi << 2;
                        for (uint32_t di = 0u; di < 4u; ++di) {
                            copy_tile(cb_raw, base + di, di);
                        }
                        silu_glu_tile(0u, 2u, 4u);
                        silu_glu_tile(1u, 3u, 5u);
                        tile_regs_commit();
                        tile_regs_wait();
                        cb_reserve_back(cb_act, 2u);
                        pack_tile(4u, cb_act);
                        pack_tile(5u, cb_act);
                        cb_push_back(cb_act, 2u);
                        tile_regs_release();
                    }
                    cb_pop_front(cb_raw, 8u);
                }

                cb_wait_front(cb_act, 4u);
                cb_wait_front(cb_wt, 2u);
                mul_bcast_cols_init(cb_act, cb_wt);
                tile_regs_acquire();
                for (uint32_t mi = 0u; mi < cur_m; ++mi) {
                    mul_tiles_bcast_cols(cb_act, cb_wt, (mi << 1) + 0u, mi, (mi << 1) + 0u);
                    mul_tiles_bcast_cols(cb_act, cb_wt, (mi << 1) + 1u, mi, (mi << 1) + 1u);
                }
                tile_regs_commit();
                tile_regs_wait();
                for (uint32_t mi = 0u; mi < cur_m; ++mi) {
                    cb_reserve_back(cb_out, 2u);
                    pack_tile((mi << 1) + 0u, cb_out);
                    pack_tile((mi << 1) + 1u, cb_out);
                    cb_push_back(cb_out, 2u);
                }
                tile_regs_release();
                cb_pop_front(cb_act, 4u);
                cb_pop_front(cb_wt, 2u);
            }
            cb_pop_front(cb_in1, full_b_tiles);
        }
    } else {
        matmul_block_init(cb_in0, cb_in1, false, 4u, 1u, kt);
        silu_glu_tile_init();
        const uint32_t full_b_tiles = kt * 4u;
        for (uint32_t g = 0u; g < lim; ++g) {
            uint32_t bc = grp_cnts[g];
            cb_wait_front(cb_in1, full_b_tiles);
            for (uint32_t m = 0u; m < bc; ++m) {
                tile_regs_acquire();
                for (uint32_t k0 = 0u; k0 < kt; k0 += block_k) {
                    uint32_t cur_k = (k0 + block_k <= kt) ? block_k : (kt - k0);
                    cb_wait_front(cb_in0, cur_k);
                    for (uint32_t ki = 0u; ki < cur_k; ++ki) {
                        matmul_block(cb_in0, cb_in1, ki, (k0 + ki) * 4u, 0u, false, 4u, 1u, cur_k);
                    }
                    cb_pop_front(cb_in0, cur_k);
                }
                silu_glu_tile(0u, 2u, 4u);
                silu_glu_tile(1u, 3u, 5u);
                tile_regs_commit();
                tile_regs_wait();
                cb_reserve_back(cb_out, 2u);
                pack_tile(4u, cb_out);
                pack_tile(5u, cb_out);
                cb_push_back(cb_out, 2u);
                tile_regs_release();
            }
            cb_pop_front(cb_in1, full_b_tiles);
        }
    }
}
