#include <cstdint>
#include "api/compute/compute_kernel_api.h"
#include "api/compute/tile_move_copy.h"
#include "api/compute/matmul.h"
#include "api/compute/eltwise_binary.h"
#include "api/compute/eltwise_binary_sfpu.h"
#include "api/compute/eltwise_unary/activations.h"
#include "api/compute/eltwise_unary/binop_with_scalar.h"
#include "api/compute/pack.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "../bh_replay_mm.hpp"

void kernel_main() {
    constexpr uint32_t inv_m_bits = get_compile_time_arg_val(0);
    constexpr uint32_t pf_mode = get_compile_time_arg_val(1);

    constexpr tt::CBIndex cb_in0 = tt::CBIndex::c_0;
    constexpr tt::CBIndex cb_in1 = tt::CBIndex::c_1;
    constexpr tt::CBIndex cb_norm = tt::CBIndex::c_2;
    constexpr tt::CBIndex cb_out = tt::CBIndex::c_16;
    constexpr tt::CBIndex cb_tmp4 = tt::CBIndex::c_24;

    if constexpr (pf_mode == 4u) {
        uint32_t n_td = get_arg_val<uint32_t>(0);
        uint32_t m_cnt = get_arg_val<uint32_t>(1);
        uint32_t norm_blk_m = get_arg_val<uint32_t>(2);
        if (n_td == 0u || m_cnt == 0u) {
            return;
        }
        const uint32_t a_blk_tiles = norm_blk_m << 3;
        const uint32_t norm_blk_tiles = norm_blk_m << 2;
        compute_kernel_hw_startup<SrcOrder::Reverse>(cb_in0, cb_in1, cb_tmp4);
        bool did_any = false;
        for (uint32_t m0 = 0u; m0 < m_cnt; m0 += norm_blk_m) {
            uint32_t cur_m = (m0 + norm_blk_m <= m_cnt) ? norm_blk_m : (m_cnt - m0);
            uint32_t n_tiles = cur_m << 2;
            cb_wait_front(cb_in0, a_blk_tiles);
            for (uint32_t ti = 0u; ti < n_td; ++ti) {
                cb_wait_front(cb_in1, 32u);
                if (did_any) {
                    reconfig_data_format<SrcOrder::Reverse>(cb_in0, cb_in1);
                }
                did_any = true;
                uint32_t mi = 0u;
                if (cur_m >= 2u) {
                    matmul_block_init(cb_in0, cb_in1, false, 4u, 2u, 8u);
                    for (; mi + 2u <= cur_m; mi += 2u) {
                        uint32_t a_off = mi << 3;
                        tile_regs_acquire();
                        for (uint32_t ki = 0u; ki < 8u; ++ki) {
                            matmul_block(cb_in0, cb_in1, a_off + ki, ki * 4u, 0u, false, 4u, 2u, 8u);
                        }
                        sigmoid_tile_init();
                        for (uint32_t s = 0u; s < 8u; ++s) {
                            sigmoid_tile(s);
                        }
                        tile_regs_commit();
                        tile_regs_wait();
                        cb_reserve_back(cb_tmp4, 8u);
                        for (uint32_t s = 0u; s < 8u; ++s) {
                            pack_tile(s, cb_tmp4);
                        }
                        cb_push_back(cb_tmp4, 8u);
                        tile_regs_release();
                    }
                }
                if (mi < cur_m) {
                    matmul_block_init(cb_in0, cb_in1, false, 4u, 1u, 8u);
                    uint32_t a_off = mi << 3;
                    tile_regs_acquire();
                    for (uint32_t ki = 0u; ki < 8u; ++ki) {
                        matmul_block(cb_in0, cb_in1, a_off + ki, ki * 4u, 0u, false, 4u, 1u, 8u);
                    }
                    sigmoid_tile_init();
                    for (uint32_t s = 0u; s < 4u; ++s) {
                        sigmoid_tile(s);
                    }
                    tile_regs_commit();
                    tile_regs_wait();
                    cb_reserve_back(cb_tmp4, 4u);
                    for (uint32_t s = 0u; s < 4u; ++s) {
                        pack_tile(s, cb_tmp4);
                    }
                    cb_push_back(cb_tmp4, 4u);
                    tile_regs_release();
                }
                if (cur_m < norm_blk_m) {
                    uint32_t pad_t = (norm_blk_m - cur_m) << 2;
                    cb_reserve_back(cb_tmp4, pad_t);
                    cb_push_back(cb_tmp4, pad_t);
                }
                cb_pop_front(cb_in1, 32u);

                cb_wait_front(cb_norm, norm_blk_tiles);
                cb_wait_front(cb_tmp4, norm_blk_tiles);
                reconfig_data_format<SrcOrder::Regular>(cb_norm, cb_tmp4);
                mul_init(cb_norm, cb_tmp4);
                for (uint32_t mj = 0u; mj < cur_m; ++mj) {
                    uint32_t t_base = mj << 2;
                    tile_regs_acquire();
                    for (uint32_t s = 0u; s < 4u; ++s) {
                        mul_tiles(cb_norm, cb_tmp4, t_base + s, t_base + s, s);
                    }
                    add_binary_tile_init();
                    add_binary_tile(0u, 1u, 0u);
                    add_binary_tile(2u, 3u, 2u);
                    add_binary_tile(0u, 2u, 0u);
                    binop_with_scalar_tile_init();
                    mul_unary_tile(0u, inv_m_bits);
                    tile_regs_commit();
                    tile_regs_wait();
                    cb_reserve_back(cb_out, 1u);
                    pack_tile(0u, cb_out);
                    cb_push_back(cb_out, 1u);
                    tile_regs_release();
                }
                cb_pop_front(cb_norm, norm_blk_tiles);
                cb_pop_front(cb_tmp4, norm_blk_tiles);
            }
            cb_pop_front(cb_in0, a_blk_tiles);
        }
        return;
    }

    if constexpr (pf_mode == 3u) {
        uint32_t role = get_arg_val<uint32_t>(0);
        uint32_t dn_kt = get_arg_val<uint32_t>(1);
        constexpr tt::CBIndex cb_da = tt::CBIndex::c_3;
        constexpr tt::CBIndex cb_db = tt::CBIndex::c_4;
        constexpr tt::CBIndex cb_dout = tt::CBIndex::c_5;

        compute_kernel_hw_startup<SrcOrder::Reverse>(cb_in0, cb_in1, cb_tmp4);

        if (role != 0u) {
            constexpr uint32_t bk = 16u;
            reconfig_data_format<SrcOrder::Reverse>(cb_da, cb_db);
            matmul_block_init(cb_da, cb_db, false, 1u, 1u, bk);
            tile_regs_acquire();
            for (uint32_t k0 = 0u; k0 < dn_kt; k0 += bk) {
                cb_wait_front(cb_da, bk);
                cb_wait_front(cb_db, bk);
                for (uint32_t ki = 0u; ki < bk; ++ki) {
                    matmul_block(cb_da, cb_db, ki, ki, 0u, false, 1u, 1u, bk);
                }
                cb_pop_front(cb_da, bk);
                cb_pop_front(cb_db, bk);
            }
            binop_with_scalar_tile_init();
            mul_unary_tile(0u, 0x3E800000u);
            if (role != 3u) {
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
            cb_reserve_back(cb_dout, 1u);
            pack_tile(0u, cb_dout);
            cb_push_back(cb_dout, 1u);
            tile_regs_release();
            reconfig_data_format<SrcOrder::Reverse>(cb_in0, cb_in1);
        }

        cb_wait_front(cb_in0, 8u);
        cb_wait_front(cb_in1, 32u);
        matmul_block_init(cb_in0, cb_in1, false, 4u, 1u, 8u);
        tile_regs_acquire();
        for (uint32_t ki = 0u; ki < 8u; ++ki) {
            matmul_block(cb_in0, cb_in1, ki, ki * 4u, 0u, false, 4u, 1u, 8u);
        }
        sigmoid_tile_init();
        for (uint32_t s = 0u; s < 4u; ++s) {
            sigmoid_tile(s);
        }
        tile_regs_commit();
        tile_regs_wait();
        cb_reserve_back(cb_tmp4, 4u);
        for (uint32_t s = 0u; s < 4u; ++s) {
            pack_tile(s, cb_tmp4);
        }
        cb_push_back(cb_tmp4, 4u);
        tile_regs_release();
        cb_pop_front(cb_in0, 8u);
        cb_pop_front(cb_in1, 32u);

        cb_wait_front(cb_norm, 4u);
        cb_wait_front(cb_tmp4, 4u);
        reconfig_data_format<SrcOrder::Regular>(cb_norm, cb_tmp4);
        mul_init(cb_norm, cb_tmp4);
        tile_regs_acquire();
        for (uint32_t s = 0u; s < 4u; ++s) {
            mul_tiles(cb_norm, cb_tmp4, s, s, s);
        }
        add_binary_tile_init();
        add_binary_tile(0u, 1u, 0u);
        add_binary_tile(2u, 3u, 2u);
        add_binary_tile(0u, 2u, 0u);
        binop_with_scalar_tile_init();
        mul_unary_tile(0u, inv_m_bits);
        tile_regs_commit();
        tile_regs_wait();
        cb_reserve_back(cb_out, 1u);
        pack_tile(0u, cb_out);
        cb_push_back(cb_out, 1u);
        tile_regs_release();
        cb_pop_front(cb_norm, 4u);
        cb_pop_front(cb_tmp4, 4u);
        return;
    }

    uint32_t n_td = get_arg_val<uint32_t>(0);
    if (n_td == 0u) {
        return;
    }

    if constexpr (pf_mode == 0u) {
        const uint32_t b_total_tiles = n_td * 32u;
        const uint32_t n_total_tiles = n_td * 4u;

        compute_kernel_hw_startup<SrcOrder::Reverse>(cb_in0, cb_in1, cb_tmp4);
        cb_wait_front(cb_in0, 8u);
        cb_wait_front(cb_in1, b_total_tiles);
        matmul_block_init(cb_in0, cb_in1, false, 4u, 1u, 8u);

        for (uint32_t ti = 0u; ti < n_td; ++ti) {
            uint32_t b_base = ti * 32u;
            tile_regs_acquire();
            for (uint32_t ki = 0u; ki < 8u; ++ki) {
                matmul_block(cb_in0, cb_in1, ki, b_base + ki * 4u, 0u, false, 4u, 1u, 8u);
            }
            sigmoid_tile_init();
            for (uint32_t s = 0u; s < 4u; ++s) {
                sigmoid_tile(s);
            }
            tile_regs_commit();
            tile_regs_wait();
            cb_reserve_back(cb_tmp4, 4u);
            for (uint32_t s = 0u; s < 4u; ++s) {
                pack_tile(s, cb_tmp4);
            }
            cb_push_back(cb_tmp4, 4u);
            tile_regs_release();
        }
        cb_pop_front(cb_in0, 8u);
        cb_pop_front(cb_in1, b_total_tiles);

        cb_wait_front(cb_norm, n_total_tiles);
        cb_wait_front(cb_tmp4, n_total_tiles);
        reconfig_data_format<SrcOrder::Regular>(cb_norm, cb_tmp4);
        mul_init(cb_norm, cb_tmp4);
        for (uint32_t ti = 0u; ti < n_td; ++ti) {
            uint32_t t_base = ti * 4u;
            tile_regs_acquire();
            for (uint32_t s = 0u; s < 4u; ++s) {
                mul_tiles(cb_norm, cb_tmp4, t_base + s, t_base + s, s);
            }
            add_binary_tile_init();
            add_binary_tile(0u, 1u, 0u);
            add_binary_tile(2u, 3u, 2u);
            add_binary_tile(0u, 2u, 0u);
            binop_with_scalar_tile_init();
            mul_unary_tile(0u, inv_m_bits);
            tile_regs_commit();
            tile_regs_wait();
            cb_reserve_back(cb_out, 1u);
            pack_tile(0u, cb_out);
            cb_push_back(cb_out, 1u);
            tile_regs_release();
        }
        cb_pop_front(cb_norm, n_total_tiles);
        cb_pop_front(cb_tmp4, n_total_tiles);
    } else {
        uint32_t mt = get_arg_val<uint32_t>(1);
        const uint32_t b_total_tiles = n_td * 32u;
        compute_kernel_hw_startup<SrcOrder::Reverse>(cb_in0, cb_in1, cb_tmp4);
        cb_wait_front(cb_in1, b_total_tiles);
        bool did_any = false;
        for (uint32_t tm0 = 0u; tm0 < mt; tm0 += 8u) {
            uint32_t cur_m = (tm0 + 8u <= mt) ? 8u : (mt - tm0);
            uint32_t a_tiles = cur_m << 3;
            uint32_t n_tiles = cur_m << 2;
            cb_wait_front(cb_in0, a_tiles);
            for (uint32_t ti = 0u; ti < n_td; ++ti) {
                uint32_t b_base = ti << 5;
                if (did_any) {
                    reconfig_data_format<SrcOrder::Reverse>(cb_in0, cb_in1);
                }
                did_any = true;
                bh_replay_mm_init(cb_in0, cb_in1, 4u, 8u);
                UNPACK((bh_rflow::init(cb_in0, cb_in1, 4u, 8u)));
                sigmoid_tile_init();
                uint32_t mi = 0u;
                for (; mi + 2u <= cur_m; mi += 2u) {
                    uint32_t a_off = mi << 3;
                    tile_regs_acquire();
                    UNPACK((bh_rflow::row(cb_in0, cb_in1, a_off, b_base)));
                    bh_replay_mm_math(0u, 4u, 8u);
                    UNPACK((bh_rflow::row(cb_in0, cb_in1, a_off + 8u, b_base)));
                    bh_replay_mm_math(4u, 4u, 8u);
                    for (uint32_t s = 0u; s < 8u; ++s) {
                        sigmoid_tile(s);
                    }
                    tile_regs_commit();
                    tile_regs_wait();
                    cb_reserve_back(cb_tmp4, 8u);
                    for (uint32_t s = 0u; s < 8u; ++s) {
                        pack_tile(s, cb_tmp4);
                    }
                    cb_push_back(cb_tmp4, 8u);
                    tile_regs_release();
                }
                if (mi < cur_m) {
                    uint32_t a_off = mi << 3;
                    tile_regs_acquire();
                    UNPACK((bh_rflow::row(cb_in0, cb_in1, a_off, b_base)));
                    bh_replay_mm_math(0u, 4u, 8u);
                    for (uint32_t s = 0u; s < 4u; ++s) {
                        sigmoid_tile(s);
                    }
                    tile_regs_commit();
                    tile_regs_wait();
                    cb_reserve_back(cb_tmp4, 4u);
                    for (uint32_t s = 0u; s < 4u; ++s) {
                        pack_tile(s, cb_tmp4);
                    }
                    cb_push_back(cb_tmp4, 4u);
                    tile_regs_release();
                }
                if (cur_m < 8u) {
                    uint32_t pad_t = (8u - cur_m) << 2;
                    cb_reserve_back(cb_tmp4, pad_t);
                    cb_push_back(cb_tmp4, pad_t);
                }

                UNPACK((bh_rflow::reset()));
                cb_wait_front(cb_norm, n_tiles);
                cb_wait_front(cb_tmp4, 32u);
                reconfig_data_format<SrcOrder::Regular>(cb_norm, cb_tmp4);
                mul_init(cb_norm, cb_tmp4);
                pack_reconfig_data_format(cb_out);
                for (uint32_t mj = 0u; mj < cur_m; ++mj) {
                    uint32_t t_base = mj << 2;
                    tile_regs_acquire();
                    for (uint32_t s = 0u; s < 4u; ++s) {
                        mul_tiles(cb_norm, cb_tmp4, t_base + s, t_base + s, s);
                    }
                    add_binary_tile_init();
                    add_binary_tile(0u, 1u, 0u);
                    add_binary_tile(2u, 3u, 2u);
                    add_binary_tile(0u, 2u, 0u);
                    binop_with_scalar_tile_init();
                    mul_unary_tile(0u, inv_m_bits);
                    tile_regs_commit();
                    tile_regs_wait();
                    cb_reserve_back(cb_out, 1u);
                    pack_tile(0u, cb_out);
                    cb_push_back(cb_out, 1u);
                    tile_regs_release();
                }
                pack_reconfig_data_format(cb_tmp4);
                cb_pop_front(cb_norm, n_tiles);
                cb_pop_front(cb_tmp4, 32u);
            }
            cb_pop_front(cb_in0, a_tiles);
        }
        cb_pop_front(cb_in1, b_total_tiles);
    }
}
