#include <cstdint>
#include "api/compute/common.h"
#include "api/compute/compute_kernel_api.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/reconfig_data_format.h"
#include "api/compute/tile_move_copy.h"
#include "api/compute/matmul.h"
#include "api/compute/eltwise_binary.h"
#include "api/compute/eltwise_binary_sfpu.h"
#include "api/compute/pack.h"
#include "api/compute/eltwise_unary/rsqrt.h"
#include "api/compute/eltwise_unary/activations.h"
#include "api/compute/eltwise_unary/binop_with_scalar.h"
#include "internal/tt-1xx/cache.h"

static inline uint32_t read_meta_word(tt::CBIndex cb_meta) {
    uint32_t w = 0u;
    cb_wait_front(cb_meta, 1u);
    const uint32_t meta_addr = get_tile_address(cb_meta, 0u);
    UNPACK(({
        ckernel::invalidate_data_cache();
        w = *reinterpret_cast<const volatile uint32_t*>(meta_addr);
        mailbox_write(ckernel::ThreadId::MathThreadId, w);
        mailbox_write(ckernel::ThreadId::PackThreadId, w);
    }));
    MATH((w = mailbox_read(ckernel::ThreadId::UnpackThreadId)));
    PACK((w = mailbox_read(ckernel::ThreadId::UnpackThreadId)));
    cb_pop_front(cb_meta, 1u);
    return w;
}

static inline void l2_norm_8x32(
    tt::CBIndex cb_in,
    tt::CBIndex cb_ones_32,
    tt::CBIndex cb_tmp2,
    tt::CBIndex cb_out_a,
    tt::CBIndex cb_out_b,
    tt::CBIndex cb_out_c,
    bool has_b,
    bool has_c,
    uint32_t scale_bits
) {
    cb_wait_front(cb_in, 4u);
    reconfig_full_operand(cb_in, cb_in);
    mul_init(cb_in, cb_in);
    tile_regs_acquire();
    for (uint32_t d = 0u; d < 4u; ++d) {
        mul_tiles(cb_in, cb_in, d, d, d);
    }
    add_binary_tile_init();
    add_binary_tile(0u, 2u, 0u);
    add_binary_tile(1u, 3u, 1u);
    add_binary_tile(0u, 1u, 0u);
    tile_regs_commit();
    tile_regs_wait();
    cb_reserve_back(cb_tmp2, 1u);
    pack_tile(0u, cb_tmp2);
    cb_push_back(cb_tmp2, 1u);
    tile_regs_release();

    cb_wait_front(cb_tmp2, 1u);
    reconfig_full_operand(cb_ones_32, cb_tmp2);
    matmul_init(cb_tmp2, cb_ones_32, 0u);
    tile_regs_acquire();
    matmul_tiles(cb_tmp2, cb_ones_32, 0u, 0u, 0u);
    binop_with_scalar_tile_init();
    add_unary_tile(0u, 0x358637BDu);
    rsqrt_tile_init();
    rsqrt_tile(0u);
    if (scale_bits != 0x3F800000u) {
        binop_with_scalar_tile_init();
        mul_unary_tile(0u, scale_bits);
    }
    tile_regs_commit();
    tile_regs_wait();
    cb_pop_front(cb_tmp2, 1u);
    cb_reserve_back(cb_tmp2, 1u);
    pack_tile(0u, cb_tmp2);
    cb_push_back(cb_tmp2, 1u);
    tile_regs_release();

    cb_wait_front(cb_tmp2, 1u);
    reconfig_full_operand(cb_in, cb_tmp2);
    mul_init(cb_in, cb_tmp2);
    tile_regs_acquire();
    for (uint32_t d = 0u; d < 4u; ++d) {
        mul_tiles(cb_in, cb_tmp2, d, 0u, d);
    }
    tile_regs_commit();
    tile_regs_wait();
    cb_reserve_back(cb_out_a, 4u);
    for (uint32_t d = 0u; d < 4u; ++d) {
        pack_tile(d, cb_out_a);
    }
    cb_push_back(cb_out_a, 4u);
    if (has_b) {
        cb_reserve_back(cb_out_b, 4u);
        for (uint32_t d = 0u; d < 4u; ++d) {
            pack_tile(d, cb_out_b);
        }
        cb_push_back(cb_out_b, 4u);
    }
    if (has_c) {
        cb_reserve_back(cb_out_c, 4u);
        for (uint32_t d = 0u; d < 4u; ++d) {
            pack_tile(d, cb_out_c);
        }
        cb_push_back(cb_out_c, 4u);
    }
    tile_regs_release();
    cb_pop_front(cb_tmp2, 1u);
    cb_pop_front(cb_in, 4u);
}

static inline void conv4_group(
    tt::CBIndex cb_tap,
    tt::CBIndex cb_cw,
    tt::CBIndex cb_dst
) {
    reconfig_full_operand(cb_tap, cb_cw);
    mul_init(cb_tap, cb_cw);
    for (uint32_t d = 0u; d < 4u; ++d) {
        cb_wait_front(cb_tap, 4u);
        cb_wait_front(cb_cw, 4u);
        tile_regs_acquire();
        for (uint32_t tap = 0u; tap < 4u; ++tap) {
            mul_tiles(cb_tap, cb_cw, tap, tap, tap);
        }
        add_binary_tile_init();
        add_binary_tile(0u, 2u, 0u);
        add_binary_tile(1u, 3u, 1u);
        add_binary_tile(0u, 1u, 0u);
        silu_tile_init();
        silu_tile(0u);
        tile_regs_commit();
        tile_regs_wait();
        cb_pop_front(cb_tap, 4u);
        cb_pop_front(cb_cw, 4u);
        cb_reserve_back(cb_dst, 1u);
        pack_tile(0u, cb_dst);
        cb_push_back(cb_dst, 1u);
        tile_regs_release();
    }
}

void kernel_main() {
    constexpr uint32_t MULTI_MODE = get_compile_time_arg_val(0);
    constexpr tt::CBIndex cb_s_lo = tt::CBIndex::c_0;
    constexpr tt::CBIndex cb_s_hi = tt::CBIndex::c_1;
    constexpr tt::CBIndex cb_k_win = tt::CBIndex::c_2;
    constexpr tt::CBIndex cb_e_win = tt::CBIndex::c_3;
    constexpr tt::CBIndex cb_conv_tap = tt::CBIndex::c_4;
    constexpr tt::CBIndex cb_conv_w = tt::CBIndex::c_5;
    constexpr tt::CBIndex cb_z_8 = tt::CBIndex::c_6;
    constexpr tt::CBIndex cb_sn_8 = tt::CBIndex::c_7;
    constexpr tt::CBIndex cb_scal_8 = tt::CBIndex::c_8;
    constexpr tt::CBIndex cb_gamma_8 = tt::CBIndex::c_9;
    constexpr tt::CBIndex cb_ones_32 = tt::CBIndex::c_10;
    constexpr tt::CBIndex cb_invd_32 = tt::CBIndex::c_11;
    constexpr tt::CBIndex cb_id_8 = tt::CBIndex::c_12;
    constexpr tt::CBIndex cb_k_32 = tt::CBIndex::c_13;
    constexpr tt::CBIndex cb_l_32 = tt::CBIndex::c_14;
    constexpr tt::CBIndex cb_rhs_e_32 = tt::CBIndex::c_15;
    constexpr tt::CBIndex cb_out = tt::CBIndex::c_16;
    constexpr tt::CBIndex cb_cand_k = tt::CBIndex::c_17;
    constexpr tt::CBIndex cb_cand_e = tt::CBIndex::c_18;
    constexpr tt::CBIndex cb_k_to_rd = tt::CBIndex::c_19;
    constexpr tt::CBIndex cb_l_to_rd = tt::CBIndex::c_20;
    constexpr tt::CBIndex cb_rhs_e_to_rd = tt::CBIndex::c_21;
    constexpr tt::CBIndex cb_meta = tt::CBIndex::c_22;
    constexpr tt::CBIndex cb_q_n = tt::CBIndex::c_24;
    constexpr tt::CBIndex cb_k_n = tt::CBIndex::c_25;
    constexpr tt::CBIndex cb_v_raw = tt::CBIndex::c_26;
    constexpr tt::CBIndex cb_ps = tt::CBIndex::c_27;
    constexpr tt::CBIndex cb_os = tt::CBIndex::c_28;
    constexpr tt::CBIndex cb_tmp4 = tt::CBIndex::c_29;
    constexpr tt::CBIndex cb_tmp2 = tt::CBIndex::c_30;

    compute_kernel_hw_startup<SrcOrder::Regular>(cb_conv_tap, cb_conv_w, cb_q_n);

    if constexpr (MULTI_MODE == 1u) {
        const uint32_t meta_word = read_meta_word(cb_meta);
        const uint32_t u_cnt = meta_word & 0xFu;
        if (u_cnt == 0u) {
            return;
        }
        cb_wait_front(cb_ones_32, 1u);
        cb_wait_front(cb_invd_32, 1u);
        cb_wait_front(cb_sn_8, 4u);
        cb_wait_front(cb_scal_8, 1u);

        conv4_group(cb_conv_tap, cb_conv_w, cb_tmp4);
        l2_norm_8x32(cb_tmp4, cb_ones_32, cb_tmp2, cb_q_n, cb_cand_k, cb_k_to_rd, false, false, 0x3DB504F3u);

        conv4_group(cb_conv_tap, cb_conv_w, cb_tmp4);
        l2_norm_8x32(cb_tmp4, cb_ones_32, cb_tmp2, cb_k_n, cb_cand_k, cb_k_to_rd, true, false, 0x3F800000u);

        conv4_group(cb_conv_tap, cb_conv_w, cb_v_raw);

        cb_wait_front(cb_q_n, 4u);
        cb_wait_front(cb_k_n, 4u);
        cb_wait_front(cb_v_raw, 4u);

        bool has_acc = false;
        for (uint32_t li = 0u; li < u_cnt; ++li) {
            const uint32_t has_s0_i = (meta_word >> (16u + li * 2u)) & 1u;
            const uint32_t has_win_i = (meta_word >> (17u + li * 2u)) & 1u;
            if (has_s0_i == 0u && has_win_i == 0u) {
                continue;
            }
            cb_wait_front(cb_gamma_8, 2u);
            if (has_s0_i != 0u) {
                cb_wait_front(cb_s_lo, 8u);
                reconfig_full_operand(cb_s_lo, cb_k_n);
                matmul_init(cb_k_n, cb_s_lo, 1u);
                tile_regs_acquire();
                for (uint32_t ri = 0u; ri < 2u; ++ri) {
                    for (uint32_t cj = 0u; cj < 4u; ++cj) {
                        matmul_tiles(cb_k_n, cb_s_lo, cj, ri * 4u + cj, ri);
                    }
                }
                for (uint32_t ri = 0u; ri < 2u; ++ri) {
                    for (uint32_t cj = 0u; cj < 4u; ++cj) {
                        matmul_tiles(cb_q_n, cb_s_lo, cj, ri * 4u + cj, 2u + ri);
                    }
                }
                tile_regs_commit();
                tile_regs_wait();
                cb_pop_front(cb_s_lo, 8u);
                cb_reserve_back(cb_tmp4, 2u);
                cb_reserve_back(cb_k_to_rd, 2u);
                pack_tile(0u, cb_tmp4);
                pack_tile(1u, cb_tmp4);
                pack_tile(2u, cb_k_to_rd);
                pack_tile(3u, cb_k_to_rd);
                cb_push_back(cb_tmp4, 2u);
                cb_push_back(cb_k_to_rd, 2u);
                tile_regs_release();

                cb_wait_front(cb_s_hi, 8u);
                reconfig_full_operand(cb_s_hi, cb_k_n);
                matmul_init(cb_k_n, cb_s_hi, 1u);
                tile_regs_acquire();
                for (uint32_t ri = 0u; ri < 2u; ++ri) {
                    for (uint32_t cj = 0u; cj < 4u; ++cj) {
                        matmul_tiles(cb_k_n, cb_s_hi, cj, ri * 4u + cj, ri);
                    }
                }
                for (uint32_t ri = 0u; ri < 2u; ++ri) {
                    for (uint32_t cj = 0u; cj < 4u; ++cj) {
                        matmul_tiles(cb_q_n, cb_s_hi, cj, ri * 4u + cj, 2u + ri);
                    }
                }
                tile_regs_commit();
                tile_regs_wait();
                cb_pop_front(cb_s_hi, 8u);
                cb_reserve_back(cb_tmp4, 2u);
                cb_reserve_back(cb_k_to_rd, 2u);
                pack_tile(0u, cb_tmp4);
                pack_tile(1u, cb_tmp4);
                pack_tile(2u, cb_k_to_rd);
                pack_tile(3u, cb_k_to_rd);
                cb_push_back(cb_tmp4, 2u);
                cb_push_back(cb_k_to_rd, 2u);
                tile_regs_release();

                cb_wait_front(cb_tmp4, 4u);
                reconfig_full_operand(cb_tmp4, cb_gamma_8);
                mul_init(cb_tmp4, cb_gamma_8);
                tile_regs_acquire();
                for (uint32_t d = 0u; d < 4u; ++d) {
                    mul_tiles(cb_tmp4, cb_gamma_8, d, 0u, d);
                }
                tile_regs_commit();
                tile_regs_wait();
                cb_pop_front(cb_tmp4, 4u);
                tt::CBIndex ps_dst = has_acc ? cb_rhs_e_to_rd : cb_ps;
                cb_reserve_back(ps_dst, 4u);
                for (uint32_t d = 0u; d < 4u; ++d) {
                    pack_tile(d, ps_dst);
                }
                cb_push_back(ps_dst, 4u);
                tile_regs_release();

                if (has_acc) {
                    cb_wait_front(cb_ps, 4u);
                    cb_wait_front(cb_rhs_e_to_rd, 4u);
                    reconfig_full_operand(cb_ps, cb_rhs_e_to_rd);
                    add_init(cb_ps, cb_rhs_e_to_rd);
                    tile_regs_acquire();
                    for (uint32_t d = 0u; d < 4u; ++d) {
                        add_tiles(cb_ps, cb_rhs_e_to_rd, d, d, d);
                    }
                    tile_regs_commit();
                    tile_regs_wait();
                    cb_pop_front(cb_ps, 4u);
                    cb_pop_front(cb_rhs_e_to_rd, 4u);
                    cb_reserve_back(cb_ps, 4u);
                    for (uint32_t d = 0u; d < 4u; ++d) {
                        pack_tile(d, cb_ps);
                    }
                    cb_push_back(cb_ps, 4u);
                    tile_regs_release();
                }

                cb_wait_front(cb_k_to_rd, 4u);
                reconfig_full_operand(cb_k_to_rd, cb_gamma_8);
                mul_init(cb_k_to_rd, cb_gamma_8);
                tile_regs_acquire();
                for (uint32_t d = 0u; d < 4u; ++d) {
                    mul_tiles(cb_k_to_rd, cb_gamma_8, d, 0u, d);
                }
                tile_regs_commit();
                tile_regs_wait();
                cb_pop_front(cb_k_to_rd, 4u);
                tt::CBIndex os_dst = has_acc ? cb_rhs_e_to_rd : cb_os;
                cb_reserve_back(os_dst, 4u);
                for (uint32_t d = 0u; d < 4u; ++d) {
                    pack_tile(d, os_dst);
                }
                cb_push_back(os_dst, 4u);
                tile_regs_release();

                if (has_acc) {
                    cb_wait_front(cb_os, 4u);
                    cb_wait_front(cb_rhs_e_to_rd, 4u);
                    reconfig_full_operand(cb_os, cb_rhs_e_to_rd);
                    add_init(cb_os, cb_rhs_e_to_rd);
                    tile_regs_acquire();
                    for (uint32_t d = 0u; d < 4u; ++d) {
                        add_tiles(cb_os, cb_rhs_e_to_rd, d, d, d);
                    }
                    tile_regs_commit();
                    tile_regs_wait();
                    cb_pop_front(cb_os, 4u);
                    cb_pop_front(cb_rhs_e_to_rd, 4u);
                    cb_reserve_back(cb_os, 4u);
                    for (uint32_t d = 0u; d < 4u; ++d) {
                        pack_tile(d, cb_os);
                    }
                    cb_push_back(cb_os, 4u);
                    tile_regs_release();
                }
                has_acc = true;
            }
            if (has_win_i != 0u) {
                cb_wait_front(cb_k_win, 4u);
                reconfig_full_operand(cb_k_win, cb_k_n);
                matmul_init(cb_k_n, cb_k_win, 1u);
                tile_regs_acquire();
                for (uint32_t d = 0u; d < 4u; ++d) {
                    matmul_tiles(cb_k_n, cb_k_win, d, d, 0u);
                }
                for (uint32_t d = 0u; d < 4u; ++d) {
                    matmul_tiles(cb_q_n, cb_k_win, d, d, 1u);
                }
                tile_regs_commit();
                tile_regs_wait();
                cb_pop_front(cb_k_win, 4u);
                cb_reserve_back(cb_tmp2, 2u);
                pack_tile(0u, cb_tmp2);
                pack_tile(1u, cb_tmp2);
                cb_push_back(cb_tmp2, 2u);
                tile_regs_release();

                cb_wait_front(cb_tmp2, 2u);
                reconfig_full_operand(cb_tmp2, cb_gamma_8);
                mul_init(cb_tmp2, cb_gamma_8);
                tile_regs_acquire();
                mul_tiles(cb_tmp2, cb_gamma_8, 0u, 1u, 0u);
                mul_tiles(cb_tmp2, cb_gamma_8, 1u, 1u, 1u);
                tile_regs_commit();
                tile_regs_wait();
                cb_pop_front(cb_tmp2, 2u);
                cb_reserve_back(cb_tmp2, 2u);
                pack_tile(0u, cb_tmp2);
                pack_tile(1u, cb_tmp2);
                cb_push_back(cb_tmp2, 2u);
                tile_regs_release();

                cb_wait_front(cb_tmp2, 2u);
                cb_wait_front(cb_e_win, 4u);
                reconfig_full_operand(cb_e_win, cb_tmp2);
                matmul_block_init(cb_tmp2, cb_e_win, false, 4u, 1u, 1u);
                tile_regs_acquire();
                matmul_block(cb_tmp2, cb_e_win, 0u, 0u, 0u, false, 4u, 1u, 1u);
                tile_regs_commit();
                tile_regs_wait();
                tt::CBIndex ps_dst = has_acc ? cb_tmp4 : cb_ps;
                cb_reserve_back(ps_dst, 4u);
                for (uint32_t d = 0u; d < 4u; ++d) {
                    pack_tile(d, ps_dst);
                }
                cb_push_back(ps_dst, 4u);
                tile_regs_release();

                tile_regs_acquire();
                matmul_block(cb_tmp2, cb_e_win, 1u, 0u, 0u, false, 4u, 1u, 1u);
                tile_regs_commit();
                tile_regs_wait();
                cb_pop_front(cb_tmp2, 2u);
                cb_pop_front(cb_e_win, 4u);
                tt::CBIndex os_dst = has_acc ? cb_k_to_rd : cb_os;
                cb_reserve_back(os_dst, 4u);
                for (uint32_t d = 0u; d < 4u; ++d) {
                    pack_tile(d, os_dst);
                }
                cb_push_back(os_dst, 4u);
                tile_regs_release();

                if (has_acc) {
                    cb_wait_front(cb_ps, 4u);
                    cb_wait_front(cb_tmp4, 4u);
                    reconfig_full_operand(cb_ps, cb_tmp4);
                    add_init(cb_ps, cb_tmp4);
                    tile_regs_acquire();
                    for (uint32_t d = 0u; d < 4u; ++d) {
                        add_tiles(cb_ps, cb_tmp4, d, d, d);
                    }
                    tile_regs_commit();
                    tile_regs_wait();
                    cb_pop_front(cb_ps, 4u);
                    cb_pop_front(cb_tmp4, 4u);
                    cb_reserve_back(cb_ps, 4u);
                    for (uint32_t d = 0u; d < 4u; ++d) {
                        pack_tile(d, cb_ps);
                    }
                    cb_push_back(cb_ps, 4u);
                    tile_regs_release();

                    cb_wait_front(cb_os, 4u);
                    cb_wait_front(cb_k_to_rd, 4u);
                    reconfig_full_operand(cb_os, cb_k_to_rd);
                    add_init(cb_os, cb_k_to_rd);
                    tile_regs_acquire();
                    for (uint32_t d = 0u; d < 4u; ++d) {
                        add_tiles(cb_os, cb_k_to_rd, d, d, d);
                    }
                    tile_regs_commit();
                    tile_regs_wait();
                    cb_pop_front(cb_os, 4u);
                    cb_pop_front(cb_k_to_rd, 4u);
                    cb_reserve_back(cb_os, 4u);
                    for (uint32_t d = 0u; d < 4u; ++d) {
                        pack_tile(d, cb_os);
                    }
                    cb_push_back(cb_os, 4u);
                    tile_regs_release();
                }
                has_acc = true;
            }
            cb_pop_front(cb_gamma_8, 2u);
        }

        tt::CBIndex cb_v_eff = cb_v_raw;
        if (has_acc) {
            cb_wait_front(cb_ps, 4u);
            reconfig_full_operand(cb_v_raw, cb_ps);
            sub_init(cb_v_raw, cb_ps);
            tile_regs_acquire();
            for (uint32_t d = 0u; d < 4u; ++d) {
                sub_tiles(cb_v_raw, cb_ps, d, d, d);
            }
            tile_regs_commit();
            tile_regs_wait();
            cb_pop_front(cb_v_raw, 4u);
            cb_pop_front(cb_ps, 4u);
            cb_reserve_back(cb_tmp4, 4u);
            for (uint32_t d = 0u; d < 4u; ++d) {
                pack_tile(d, cb_tmp4);
            }
            cb_push_back(cb_tmp4, 4u);
            tile_regs_release();
            cb_wait_front(cb_tmp4, 4u);
            cb_v_eff = cb_tmp4;
        }

        reconfig_full_operand(cb_v_eff, cb_scal_8);
        mul_init(cb_v_eff, cb_scal_8);
        tile_regs_acquire();
        for (uint32_t d = 0u; d < 4u; ++d) {
            mul_tiles(cb_v_eff, cb_scal_8, d, 0u, d);
        }
        tile_regs_commit();
        tile_regs_wait();
        cb_pop_front(cb_v_eff, 4u);
        cb_reserve_back(cb_cand_e, 4u);
        cb_reserve_back(cb_rhs_e_to_rd, 4u);
        for (uint32_t d = 0u; d < 4u; ++d) {
            pack_tile(d, cb_cand_e);
            pack_tile(d, cb_rhs_e_to_rd);
        }
        cb_push_back(cb_cand_e, 4u);
        cb_push_back(cb_rhs_e_to_rd, 4u);
        tile_regs_release();

        reconfig_full_operand(cb_q_n, cb_k_n);
        mul_init(cb_q_n, cb_k_n);
        tile_regs_acquire();
        for (uint32_t d = 0u; d < 4u; ++d) {
            mul_tiles(cb_q_n, cb_k_n, d, d, d);
        }
        add_binary_tile_init();
        add_binary_tile(0u, 2u, 0u);
        add_binary_tile(1u, 3u, 1u);
        add_binary_tile(0u, 1u, 0u);
        tile_regs_commit();
        tile_regs_wait();
        cb_pop_front(cb_q_n, 4u);
        cb_pop_front(cb_k_n, 4u);
        cb_reserve_back(cb_tmp2, 1u);
        pack_tile(0u, cb_tmp2);
        cb_push_back(cb_tmp2, 1u);
        tile_regs_release();

        cb_wait_front(cb_tmp2, 1u);
        reconfig_full_operand(cb_ones_32, cb_tmp2);
        matmul_init(cb_tmp2, cb_ones_32, 0u);
        tile_regs_acquire();
        matmul_tiles(cb_tmp2, cb_ones_32, 0u, 0u, 0u);
        tile_regs_commit();
        tile_regs_wait();
        cb_pop_front(cb_tmp2, 1u);
        cb_reserve_back(cb_tmp2, 1u);
        pack_tile(0u, cb_tmp2);
        cb_push_back(cb_tmp2, 1u);
        tile_regs_release();

        cb_wait_front(cb_rhs_e_to_rd, 4u);
        cb_wait_front(cb_tmp2, 1u);
        reconfig_full_operand(cb_rhs_e_to_rd, cb_tmp2);
        mul_init(cb_rhs_e_to_rd, cb_tmp2);
        tile_regs_acquire();
        for (uint32_t d = 0u; d < 4u; ++d) {
            mul_tiles(cb_rhs_e_to_rd, cb_tmp2, d, 0u, d);
        }
        tile_regs_commit();
        tile_regs_wait();
        cb_pop_front(cb_rhs_e_to_rd, 4u);
        cb_pop_front(cb_tmp2, 1u);
        cb_reserve_back(cb_tmp4, 4u);
        for (uint32_t d = 0u; d < 4u; ++d) {
            pack_tile(d, cb_tmp4);
        }
        cb_push_back(cb_tmp4, 4u);
        tile_regs_release();

        cb_wait_front(cb_tmp4, 4u);
        tt::CBIndex cb_y = cb_tmp4;
        if (has_acc) {
            cb_wait_front(cb_os, 4u);
            reconfig_full_operand(cb_os, cb_tmp4);
            add_init(cb_os, cb_tmp4);
            tile_regs_acquire();
            for (uint32_t d = 0u; d < 4u; ++d) {
                add_tiles(cb_os, cb_tmp4, d, d, d);
            }
            tile_regs_commit();
            tile_regs_wait();
            cb_pop_front(cb_os, 4u);
            cb_pop_front(cb_tmp4, 4u);
            cb_reserve_back(cb_ps, 4u);
            for (uint32_t d = 0u; d < 4u; ++d) {
                pack_tile(d, cb_ps);
            }
            cb_push_back(cb_ps, 4u);
            tile_regs_release();
            cb_wait_front(cb_ps, 4u);
            cb_y = cb_ps;
        }

        reconfig_full_operand(cb_y, cb_y);
        mul_init(cb_y, cb_y);
        tile_regs_acquire();
        for (uint32_t d = 0u; d < 4u; ++d) {
            mul_tiles(cb_y, cb_y, d, d, d);
        }
        add_binary_tile_init();
        add_binary_tile(0u, 2u, 0u);
        add_binary_tile(1u, 3u, 1u);
        add_binary_tile(0u, 1u, 0u);
        tile_regs_commit();
        tile_regs_wait();
        cb_reserve_back(cb_tmp2, 1u);
        pack_tile(0u, cb_tmp2);
        cb_push_back(cb_tmp2, 1u);
        tile_regs_release();

        cb_wait_front(cb_tmp2, 1u);
        reconfig_full_operand(cb_invd_32, cb_tmp2);
        matmul_init(cb_tmp2, cb_invd_32, 0u);
        tile_regs_acquire();
        matmul_tiles(cb_tmp2, cb_invd_32, 0u, 0u, 0u);
        binop_with_scalar_tile_init();
        add_unary_tile(0u, 0x358637BDu);
        rsqrt_tile_init();
        rsqrt_tile(0u);
        tile_regs_commit();
        tile_regs_wait();
        cb_pop_front(cb_tmp2, 1u);
        cb_reserve_back(cb_tmp2, 1u);
        pack_tile(0u, cb_tmp2);
        cb_push_back(cb_tmp2, 1u);
        tile_regs_release();

        cb_wait_front(cb_tmp2, 1u);
        reconfig_full_operand(cb_y, cb_tmp2);
        mul_init(cb_y, cb_tmp2);
        tile_regs_acquire();
        for (uint32_t d = 0u; d < 4u; ++d) {
            mul_tiles(cb_y, cb_tmp2, d, 0u, d);
        }
        tile_regs_commit();
        tile_regs_wait();
        cb_pop_front(cb_tmp2, 1u);
        cb_pop_front(cb_y, 4u);
        cb_reserve_back(cb_os, 4u);
        for (uint32_t d = 0u; d < 4u; ++d) {
            pack_tile(d, cb_os);
        }
        cb_push_back(cb_os, 4u);
        tile_regs_release();

        cb_wait_front(cb_os, 4u);
        reconfig_full_operand(cb_os, cb_sn_8);
        mul_init(cb_os, cb_sn_8);
        tile_regs_acquire();
        for (uint32_t d = 0u; d < 4u; ++d) {
            mul_tiles(cb_os, cb_sn_8, d, d, d);
        }
        tile_regs_commit();
        tile_regs_wait();
        cb_pop_front(cb_os, 4u);
        cb_reserve_back(cb_ps, 4u);
        for (uint32_t d = 0u; d < 4u; ++d) {
            pack_tile(d, cb_ps);
        }
        cb_push_back(cb_ps, 4u);
        tile_regs_release();

        cb_wait_front(cb_z_8, 4u);
        reconfig_full_operand_srca(cb_z_8);
        copy_init(cb_z_8);
        tile_regs_acquire();
        for (uint32_t d = 0u; d < 4u; ++d) {
            copy_tile(cb_z_8, d, d);
        }
        sigmoid_tile_init();
        for (uint32_t d = 0u; d < 4u; ++d) {
            sigmoid_tile(d);
        }
        tile_regs_commit();
        tile_regs_wait();
        cb_pop_front(cb_z_8, 4u);
        cb_reserve_back(cb_tmp4, 4u);
        for (uint32_t d = 0u; d < 4u; ++d) {
            pack_tile(d, cb_tmp4);
        }
        cb_push_back(cb_tmp4, 4u);
        tile_regs_release();

        cb_wait_front(cb_ps, 4u);
        cb_wait_front(cb_tmp4, 4u);
        reconfig_full_operand(cb_ps, cb_tmp4);
        mul_init(cb_ps, cb_tmp4);
        tile_regs_acquire();
        for (uint32_t d = 0u; d < 4u; ++d) {
            mul_tiles(cb_ps, cb_tmp4, d, d, d);
        }
        tile_regs_commit();
        tile_regs_wait();
        cb_pop_front(cb_ps, 4u);
        cb_pop_front(cb_tmp4, 4u);
        cb_reserve_back(cb_out, 4u);
        for (uint32_t d = 0u; d < 4u; ++d) {
            pack_tile(d, cb_out);
        }
        cb_push_back(cb_out, 4u);
        tile_regs_release();

        cb_pop_front(cb_ones_32, 1u);
        cb_pop_front(cb_invd_32, 1u);
        cb_pop_front(cb_sn_8, 4u);
        cb_pop_front(cb_scal_8, 1u);
        return;
    }

    const uint32_t meta_word = read_meta_word(cb_meta);
    const uint32_t m_valid = meta_word & 0xFu;
    const uint32_t win_len = (meta_word >> 4) & 0x3Fu;
    const uint32_t has_s0 = (meta_word >> 10) & 1u;
    const uint32_t max_depth = (meta_word >> 11) & 0xFu;

    cb_wait_front(cb_ones_32, 1u);
    cb_wait_front(cb_invd_32, 1u);
    cb_wait_front(cb_sn_8, 4u);
    cb_wait_front(cb_scal_8, 4u);

    conv4_group(cb_conv_tap, cb_conv_w, cb_tmp4);
    l2_norm_8x32(cb_tmp4, cb_ones_32, cb_tmp2, cb_q_n, cb_cand_k, cb_k_to_rd, false, false, 0x3DB504F3u);

    conv4_group(cb_conv_tap, cb_conv_w, cb_tmp4);
    l2_norm_8x32(cb_tmp4, cb_ones_32, cb_tmp2, cb_k_n, cb_cand_k, cb_k_to_rd, true, m_valid > 1u, 0x3F800000u);

    conv4_group(cb_conv_tap, cb_conv_w, cb_v_raw);

    cb_wait_front(cb_q_n, 4u);
    cb_wait_front(cb_k_n, 4u);
    cb_wait_front(cb_v_raw, 4u);

    tt::CBIndex cb_v_cur = cb_v_raw;
    tt::CBIndex cb_o_base = cb_v_raw;
    bool has_o_base = false;

    if (has_s0 != 0u) {
        cb_wait_front(cb_s_lo, 8u);
        reconfig_full_operand(cb_s_lo, cb_k_n);
        matmul_init(cb_k_n, cb_s_lo, 1u);
        tile_regs_acquire();
        for (uint32_t ri = 0u; ri < 2u; ++ri) {
            for (uint32_t cj = 0u; cj < 4u; ++cj) {
                matmul_tiles(cb_k_n, cb_s_lo, cj, ri * 4u + cj, ri);
            }
        }
        for (uint32_t ri = 0u; ri < 2u; ++ri) {
            for (uint32_t cj = 0u; cj < 4u; ++cj) {
                matmul_tiles(cb_q_n, cb_s_lo, cj, ri * 4u + cj, 2u + ri);
            }
        }
        tile_regs_commit();
        tile_regs_wait();
        cb_pop_front(cb_s_lo, 8u);
        cb_reserve_back(cb_ps, 2u);
        cb_reserve_back(cb_os, 2u);
        pack_tile(0u, cb_ps);
        pack_tile(1u, cb_ps);
        pack_tile(2u, cb_os);
        pack_tile(3u, cb_os);
        cb_push_back(cb_ps, 2u);
        cb_push_back(cb_os, 2u);
        tile_regs_release();

        cb_wait_front(cb_s_hi, 8u);
        reconfig_full_operand(cb_s_hi, cb_k_n);
        matmul_init(cb_k_n, cb_s_hi, 1u);
        tile_regs_acquire();
        for (uint32_t ri = 0u; ri < 2u; ++ri) {
            for (uint32_t cj = 0u; cj < 4u; ++cj) {
                matmul_tiles(cb_k_n, cb_s_hi, cj, ri * 4u + cj, ri);
            }
        }
        for (uint32_t ri = 0u; ri < 2u; ++ri) {
            for (uint32_t cj = 0u; cj < 4u; ++cj) {
                matmul_tiles(cb_q_n, cb_s_hi, cj, ri * 4u + cj, 2u + ri);
            }
        }
        tile_regs_commit();
        tile_regs_wait();
        cb_pop_front(cb_s_hi, 8u);
        cb_reserve_back(cb_ps, 2u);
        cb_reserve_back(cb_os, 2u);
        pack_tile(0u, cb_ps);
        pack_tile(1u, cb_ps);
        pack_tile(2u, cb_os);
        pack_tile(3u, cb_os);
        cb_push_back(cb_ps, 2u);
        cb_push_back(cb_os, 2u);
        tile_regs_release();

        cb_wait_front(cb_ps, 4u);
        reconfig_full_operand(cb_ps, cb_scal_8);
        mul_init(cb_ps, cb_scal_8);
        tile_regs_acquire();
        for (uint32_t d = 0u; d < 4u; ++d) {
            mul_tiles(cb_ps, cb_scal_8, d, 1u, d);
        }
        tile_regs_commit();
        tile_regs_wait();
        cb_pop_front(cb_ps, 4u);
        cb_reserve_back(cb_tmp4, 4u);
        for (uint32_t d = 0u; d < 4u; ++d) {
            pack_tile(d, cb_tmp4);
        }
        cb_push_back(cb_tmp4, 4u);
        tile_regs_release();

        cb_wait_front(cb_tmp4, 4u);
        sub_init(cb_v_raw, cb_tmp4);
        tile_regs_acquire();
        for (uint32_t d = 0u; d < 4u; ++d) {
            sub_tiles(cb_v_raw, cb_tmp4, d, d, d);
        }
        tile_regs_commit();
        tile_regs_wait();
        cb_pop_front(cb_v_raw, 4u);
        cb_pop_front(cb_tmp4, 4u);
        cb_reserve_back(cb_ps, 4u);
        for (uint32_t d = 0u; d < 4u; ++d) {
            pack_tile(d, cb_ps);
        }
        cb_push_back(cb_ps, 4u);
        tile_regs_release();

        cb_wait_front(cb_os, 4u);
        mul_init(cb_os, cb_scal_8);
        tile_regs_acquire();
        for (uint32_t d = 0u; d < 4u; ++d) {
            mul_tiles(cb_os, cb_scal_8, d, 1u, d);
        }
        tile_regs_commit();
        tile_regs_wait();
        cb_pop_front(cb_os, 4u);
        cb_reserve_back(cb_v_raw, 4u);
        for (uint32_t d = 0u; d < 4u; ++d) {
            pack_tile(d, cb_v_raw);
        }
        cb_push_back(cb_v_raw, 4u);
        tile_regs_release();

        cb_wait_front(cb_ps, 4u);
        cb_wait_front(cb_v_raw, 4u);
        cb_v_cur = cb_ps;
        cb_o_base = cb_v_raw;
        has_o_base = true;
    }

    if (win_len > 0u) {
        cb_wait_front(cb_k_win, 4u);
        reconfig_full_operand(cb_k_win, cb_k_n);
        matmul_init(cb_k_n, cb_k_win, 1u);
        tile_regs_acquire();
        for (uint32_t d = 0u; d < 4u; ++d) {
            matmul_tiles(cb_k_n, cb_k_win, d, d, 0u);
        }
        for (uint32_t d = 0u; d < 4u; ++d) {
            matmul_tiles(cb_q_n, cb_k_win, d, d, 1u);
        }
        tile_regs_commit();
        tile_regs_wait();
        cb_pop_front(cb_k_win, 4u);
        cb_reserve_back(cb_tmp2, 2u);
        pack_tile(0u, cb_tmp2);
        pack_tile(1u, cb_tmp2);
        cb_push_back(cb_tmp2, 2u);
        tile_regs_release();

        cb_wait_front(cb_tmp2, 2u);
        reconfig_full_operand(cb_tmp2, cb_scal_8);
        mul_init(cb_tmp2, cb_scal_8);
        tile_regs_acquire();
        mul_tiles(cb_tmp2, cb_scal_8, 0u, 3u, 0u);
        mul_tiles(cb_tmp2, cb_scal_8, 1u, 3u, 1u);
        tile_regs_commit();
        tile_regs_wait();
        cb_pop_front(cb_tmp2, 2u);
        cb_reserve_back(cb_tmp2, 2u);
        pack_tile(0u, cb_tmp2);
        pack_tile(1u, cb_tmp2);
        cb_push_back(cb_tmp2, 2u);
        tile_regs_release();

        cb_wait_front(cb_tmp2, 2u);
        cb_wait_front(cb_e_win, 4u);
        reconfig_full_operand(cb_e_win, cb_tmp2);
        matmul_block_init(cb_tmp2, cb_e_win, false, 4u, 1u, 1u);
        tile_regs_acquire();
        matmul_block(cb_tmp2, cb_e_win, 0u, 0u, 0u, false, 4u, 1u, 1u);
        tile_regs_commit();
        tile_regs_wait();
        cb_reserve_back(cb_tmp4, 4u);
        for (uint32_t d = 0u; d < 4u; ++d) {
            pack_tile(d, cb_tmp4);
        }
        cb_push_back(cb_tmp4, 4u);
        tile_regs_release();

        tile_regs_acquire();
        matmul_block(cb_tmp2, cb_e_win, 1u, 0u, 0u, false, 4u, 1u, 1u);
        tile_regs_commit();
        tile_regs_wait();
        cb_pop_front(cb_tmp2, 2u);
        cb_pop_front(cb_e_win, 4u);
        cb_reserve_back(cb_os, 4u);
        for (uint32_t d = 0u; d < 4u; ++d) {
            pack_tile(d, cb_os);
        }
        cb_push_back(cb_os, 4u);
        tile_regs_release();

        cb_wait_front(cb_tmp4, 4u);
        reconfig_full_operand(cb_v_cur, cb_tmp4);
        sub_init(cb_v_cur, cb_tmp4);
        tile_regs_acquire();
        for (uint32_t d = 0u; d < 4u; ++d) {
            sub_tiles(cb_v_cur, cb_tmp4, d, d, d);
        }
        tile_regs_commit();
        tile_regs_wait();
        cb_pop_front(cb_v_cur, 4u);
        cb_pop_front(cb_tmp4, 4u);
        cb_reserve_back(cb_ps, 4u);
        for (uint32_t d = 0u; d < 4u; ++d) {
            pack_tile(d, cb_ps);
        }
        cb_push_back(cb_ps, 4u);
        tile_regs_release();
        cb_wait_front(cb_ps, 4u);
        cb_v_cur = cb_ps;

        cb_wait_front(cb_os, 4u);
        if (has_o_base) {
            add_init(cb_o_base, cb_os);
            tile_regs_acquire();
            for (uint32_t d = 0u; d < 4u; ++d) {
                add_tiles(cb_o_base, cb_os, d, d, d);
            }
            tile_regs_commit();
            tile_regs_wait();
            cb_pop_front(cb_o_base, 4u);
            cb_pop_front(cb_os, 4u);
            cb_reserve_back(cb_o_base, 4u);
            for (uint32_t d = 0u; d < 4u; ++d) {
                pack_tile(d, cb_o_base);
            }
            cb_push_back(cb_o_base, 4u);
            tile_regs_release();
            cb_wait_front(cb_o_base, 4u);
        } else {
            cb_o_base = cb_os;
            has_o_base = true;
        }
    }

    reconfig_full_operand(cb_v_cur, cb_scal_8);
    mul_init(cb_v_cur, cb_scal_8);
    tile_regs_acquire();
    for (uint32_t d = 0u; d < 4u; ++d) {
        mul_tiles(cb_v_cur, cb_scal_8, d, 0u, d);
    }
    tile_regs_commit();
    tile_regs_wait();
    cb_pop_front(cb_v_cur, 4u);
    if (m_valid == 1u) {
        cb_reserve_back(cb_ps, 4u);
        cb_reserve_back(cb_cand_e, 4u);
        for (uint32_t d = 0u; d < 4u; ++d) {
            pack_tile(d, cb_ps);
            pack_tile(d, cb_cand_e);
        }
        cb_push_back(cb_ps, 4u);
        cb_push_back(cb_cand_e, 4u);
    } else if (max_depth == 0u) {
        cb_reserve_back(cb_cand_e, 4u);
        cb_reserve_back(cb_rhs_e_to_rd, 4u);
        for (uint32_t d = 0u; d < 4u; ++d) {
            pack_tile(d, cb_cand_e);
            pack_tile(d, cb_rhs_e_to_rd);
        }
        cb_push_back(cb_cand_e, 4u);
        cb_push_back(cb_rhs_e_to_rd, 4u);
    } else {
        cb_reserve_back(cb_rhs_e_to_rd, 4u);
        for (uint32_t d = 0u; d < 4u; ++d) {
            pack_tile(d, cb_rhs_e_to_rd);
        }
        cb_push_back(cb_rhs_e_to_rd, 4u);
    }
    tile_regs_release();

    if (m_valid == 1u) {
        reconfig_full_operand(cb_q_n, cb_k_n);
        mul_init(cb_q_n, cb_k_n);
        tile_regs_acquire();
        for (uint32_t d = 0u; d < 4u; ++d) {
            mul_tiles(cb_q_n, cb_k_n, d, d, d);
        }
        add_binary_tile_init();
        add_binary_tile(0u, 2u, 0u);
        add_binary_tile(1u, 3u, 1u);
        add_binary_tile(0u, 1u, 0u);
        tile_regs_commit();
        tile_regs_wait();
        cb_pop_front(cb_q_n, 4u);
        cb_pop_front(cb_k_n, 4u);
        cb_reserve_back(cb_tmp2, 1u);
        pack_tile(0u, cb_tmp2);
        cb_push_back(cb_tmp2, 1u);
        tile_regs_release();

        cb_wait_front(cb_tmp2, 1u);
        reconfig_full_operand(cb_ones_32, cb_tmp2);
        matmul_init(cb_tmp2, cb_ones_32, 0u);
        tile_regs_acquire();
        matmul_tiles(cb_tmp2, cb_ones_32, 0u, 0u, 0u);
        tile_regs_commit();
        tile_regs_wait();
        cb_pop_front(cb_tmp2, 1u);
        cb_reserve_back(cb_tmp2, 1u);
        pack_tile(0u, cb_tmp2);
        cb_push_back(cb_tmp2, 1u);
        tile_regs_release();

        cb_wait_front(cb_ps, 4u);
        cb_wait_front(cb_tmp2, 1u);
        reconfig_full_operand(cb_ps, cb_tmp2);
        mul_init(cb_ps, cb_tmp2);
        tile_regs_acquire();
        for (uint32_t d = 0u; d < 4u; ++d) {
            mul_tiles(cb_ps, cb_tmp2, d, 0u, d);
        }
        tile_regs_commit();
        tile_regs_wait();
        cb_pop_front(cb_ps, 4u);
        cb_pop_front(cb_tmp2, 1u);
        cb_reserve_back(cb_tmp4, 4u);
        for (uint32_t d = 0u; d < 4u; ++d) {
            pack_tile(d, cb_tmp4);
        }
        cb_push_back(cb_tmp4, 4u);
        tile_regs_release();
    } else {
        cb_wait_front(cb_k_32, 4u);
        cb_wait_front(cb_gamma_8, 2u);
        reconfig_full_operand(cb_k_32, cb_k_n);
        matmul_init(cb_k_n, cb_k_32, 1u);
        tile_regs_acquire();
        for (uint32_t d = 0u; d < 4u; ++d) {
            matmul_tiles(cb_k_n, cb_k_32, d, d, 0u);
        }
        for (uint32_t d = 0u; d < 4u; ++d) {
            matmul_tiles(cb_q_n, cb_k_32, d, d, 1u);
        }
        tile_regs_commit();
        tile_regs_wait();
        cb_pop_front(cb_q_n, 4u);
        cb_pop_front(cb_k_n, 4u);
        cb_pop_front(cb_k_32, 4u);
        cb_reserve_back(cb_tmp2, 2u);
        pack_tile(0u, cb_tmp2);
        pack_tile(1u, cb_tmp2);
        cb_push_back(cb_tmp2, 2u);
        tile_regs_release();

        cb_wait_front(cb_tmp2, 2u);
        reconfig_full_operand(cb_tmp2, cb_gamma_8);
        mul_init(cb_tmp2, cb_gamma_8);
        tile_regs_acquire();
        mul_tiles(cb_tmp2, cb_gamma_8, 0u, 1u, 0u);
        mul_tiles(cb_tmp2, cb_gamma_8, 1u, 0u, 1u);
        tile_regs_commit();
        tile_regs_wait();
        cb_pop_front(cb_tmp2, 2u);
        cb_pop_front(cb_gamma_8, 2u);
        cb_reserve_back(cb_q_n, 1u);
        pack_tile(1u, cb_q_n);
        cb_push_back(cb_q_n, 1u);
        if (max_depth > 0u) {
            cb_reserve_back(cb_l_to_rd, 1u);
            pack_tile(0u, cb_l_to_rd);
            cb_push_back(cb_l_to_rd, 1u);
        }
        tile_regs_release();

        if (max_depth > 0u) {
            cb_wait_front(cb_id_8, 1u);
            cb_wait_front(cb_l_32, 1u);
            reconfig_full_operand_srca(cb_id_8);
            copy_init(cb_id_8);
            tile_regs_acquire();
            copy_tile(cb_id_8, 0u, 0u);
            tile_regs_commit();
            tile_regs_wait();
            cb_reserve_back(cb_tmp2, 1u);
            pack_tile(0u, cb_tmp2);
            cb_push_back(cb_tmp2, 1u);
            tile_regs_release();

            for (uint32_t it = 0u; it < max_depth; ++it) {
                cb_wait_front(cb_tmp2, 1u);
                reconfig_full_operand(cb_l_32, cb_tmp2);
                matmul_init(cb_tmp2, cb_l_32, 0u);
                tile_regs_acquire();
                matmul_tiles(cb_tmp2, cb_l_32, 0u, 0u, 0u);
                tile_regs_commit();
                tile_regs_wait();
                cb_pop_front(cb_tmp2, 1u);
                cb_reserve_back(cb_tmp2, 1u);
                pack_tile(0u, cb_tmp2);
                cb_push_back(cb_tmp2, 1u);
                tile_regs_release();

                cb_wait_front(cb_tmp2, 1u);
                reconfig_full_operand(cb_id_8, cb_tmp2);
                sub_init(cb_id_8, cb_tmp2);
                tile_regs_acquire();
                sub_tiles(cb_id_8, cb_tmp2, 0u, 0u, 0u);
                tile_regs_commit();
                tile_regs_wait();
                cb_pop_front(cb_tmp2, 1u);
                cb_reserve_back(cb_tmp2, 1u);
                pack_tile(0u, cb_tmp2);
                cb_push_back(cb_tmp2, 1u);
                tile_regs_release();
            }
            cb_pop_front(cb_l_32, 1u);
            cb_pop_front(cb_id_8, 1u);

            cb_wait_front(cb_tmp2, 1u);
            cb_wait_front(cb_rhs_e_32, 4u);
            reconfig_full_operand(cb_rhs_e_32, cb_tmp2);
            matmul_block_init(cb_tmp2, cb_rhs_e_32, false, 4u, 1u, 1u);
            tile_regs_acquire();
            matmul_block(cb_tmp2, cb_rhs_e_32, 0u, 0u, 0u, false, 4u, 1u, 1u);
            tile_regs_commit();
            tile_regs_wait();
            cb_pop_front(cb_tmp2, 1u);
            cb_pop_front(cb_rhs_e_32, 4u);
            cb_reserve_back(cb_cand_e, 4u);
            cb_reserve_back(cb_rhs_e_to_rd, 4u);
            for (uint32_t d = 0u; d < 4u; ++d) {
                pack_tile(d, cb_cand_e);
                pack_tile(d, cb_rhs_e_to_rd);
            }
            cb_push_back(cb_cand_e, 4u);
            cb_push_back(cb_rhs_e_to_rd, 4u);
            tile_regs_release();
        }

        cb_wait_front(cb_q_n, 1u);
        cb_wait_front(cb_rhs_e_32, 4u);
        reconfig_full_operand(cb_rhs_e_32, cb_q_n);
        matmul_block_init(cb_q_n, cb_rhs_e_32, false, 4u, 1u, 1u);
        tile_regs_acquire();
        matmul_block(cb_q_n, cb_rhs_e_32, 0u, 0u, 0u, false, 4u, 1u, 1u);
        tile_regs_commit();
        tile_regs_wait();
        cb_pop_front(cb_q_n, 1u);
        cb_pop_front(cb_rhs_e_32, 4u);
        cb_reserve_back(cb_tmp4, 4u);
        for (uint32_t d = 0u; d < 4u; ++d) {
            pack_tile(d, cb_tmp4);
        }
        cb_push_back(cb_tmp4, 4u);
        tile_regs_release();
    }

    cb_wait_front(cb_tmp4, 4u);
    tt::CBIndex cb_y = cb_tmp4;
    if (has_o_base) {
        reconfig_full_operand(cb_o_base, cb_tmp4);
        add_init(cb_o_base, cb_tmp4);
        tile_regs_acquire();
        for (uint32_t d = 0u; d < 4u; ++d) {
            add_tiles(cb_o_base, cb_tmp4, d, d, d);
        }
        tile_regs_commit();
        tile_regs_wait();
        cb_pop_front(cb_o_base, 4u);
        cb_pop_front(cb_tmp4, 4u);
        cb_reserve_back(cb_ps, 4u);
        for (uint32_t d = 0u; d < 4u; ++d) {
            pack_tile(d, cb_ps);
        }
        cb_push_back(cb_ps, 4u);
        tile_regs_release();
        cb_wait_front(cb_ps, 4u);
        cb_y = cb_ps;
    }

    reconfig_full_operand(cb_y, cb_y);
    mul_init(cb_y, cb_y);
    tile_regs_acquire();
    for (uint32_t d = 0u; d < 4u; ++d) {
        mul_tiles(cb_y, cb_y, d, d, d);
    }
    add_binary_tile_init();
    add_binary_tile(0u, 2u, 0u);
    add_binary_tile(1u, 3u, 1u);
    add_binary_tile(0u, 1u, 0u);
    tile_regs_commit();
    tile_regs_wait();
    cb_reserve_back(cb_tmp2, 1u);
    pack_tile(0u, cb_tmp2);
    cb_push_back(cb_tmp2, 1u);
    tile_regs_release();

    cb_wait_front(cb_tmp2, 1u);
    reconfig_full_operand(cb_invd_32, cb_tmp2);
    matmul_init(cb_tmp2, cb_invd_32, 0u);
    tile_regs_acquire();
    matmul_tiles(cb_tmp2, cb_invd_32, 0u, 0u, 0u);
    binop_with_scalar_tile_init();
    add_unary_tile(0u, 0x358637BDu);
    rsqrt_tile_init();
    rsqrt_tile(0u);
    tile_regs_commit();
    tile_regs_wait();
    cb_pop_front(cb_tmp2, 1u);
    cb_reserve_back(cb_tmp2, 1u);
    pack_tile(0u, cb_tmp2);
    cb_push_back(cb_tmp2, 1u);
    tile_regs_release();

    cb_wait_front(cb_tmp2, 1u);
    reconfig_full_operand(cb_y, cb_tmp2);
    mul_init(cb_y, cb_tmp2);
    tile_regs_acquire();
    for (uint32_t d = 0u; d < 4u; ++d) {
        mul_tiles(cb_y, cb_tmp2, d, 0u, d);
    }
    tile_regs_commit();
    tile_regs_wait();
    cb_pop_front(cb_tmp2, 1u);
    cb_pop_front(cb_y, 4u);
    cb_reserve_back(cb_os, 4u);
    for (uint32_t d = 0u; d < 4u; ++d) {
        pack_tile(d, cb_os);
    }
    cb_push_back(cb_os, 4u);
    tile_regs_release();

    cb_wait_front(cb_os, 4u);
    reconfig_full_operand(cb_os, cb_sn_8);
    mul_init(cb_os, cb_sn_8);
    tile_regs_acquire();
    for (uint32_t d = 0u; d < 4u; ++d) {
        mul_tiles(cb_os, cb_sn_8, d, d, d);
    }
    tile_regs_commit();
    tile_regs_wait();
    cb_pop_front(cb_os, 4u);
    cb_reserve_back(cb_ps, 4u);
    for (uint32_t d = 0u; d < 4u; ++d) {
        pack_tile(d, cb_ps);
    }
    cb_push_back(cb_ps, 4u);
    tile_regs_release();

    cb_wait_front(cb_z_8, 4u);
    reconfig_full_operand_srca(cb_z_8);
    copy_init(cb_z_8);
    tile_regs_acquire();
    for (uint32_t d = 0u; d < 4u; ++d) {
        copy_tile(cb_z_8, d, d);
    }
    sigmoid_tile_init();
    for (uint32_t d = 0u; d < 4u; ++d) {
        sigmoid_tile(d);
    }
    tile_regs_commit();
    tile_regs_wait();
    cb_pop_front(cb_z_8, 4u);
    cb_reserve_back(cb_tmp4, 4u);
    for (uint32_t d = 0u; d < 4u; ++d) {
        pack_tile(d, cb_tmp4);
    }
    cb_push_back(cb_tmp4, 4u);
    tile_regs_release();

    cb_wait_front(cb_ps, 4u);
    cb_wait_front(cb_tmp4, 4u);
    reconfig_full_operand(cb_ps, cb_tmp4);
    mul_init(cb_ps, cb_tmp4);
    tile_regs_acquire();
    for (uint32_t d = 0u; d < 4u; ++d) {
        mul_tiles(cb_ps, cb_tmp4, d, d, d);
    }
    tile_regs_commit();
    tile_regs_wait();
    cb_pop_front(cb_ps, 4u);
    cb_pop_front(cb_tmp4, 4u);
    cb_reserve_back(cb_out, 4u);
    for (uint32_t d = 0u; d < 4u; ++d) {
        pack_tile(d, cb_out);
    }
    cb_push_back(cb_out, 4u);
    tile_regs_release();

    cb_pop_front(cb_ones_32, 1u);
    cb_pop_front(cb_invd_32, 1u);
    cb_pop_front(cb_sn_8, 4u);
    cb_pop_front(cb_scal_8, 4u);
}
