#include <cstdint>
#include "api/compute/compute_kernel_api.h"
#include "api/compute/tile_move_copy.h"
#include "api/compute/matmul.h"
#include "api/compute/eltwise_binary.h"
#include "api/compute/eltwise_binary_sfpu.h"
#include "api/compute/bcast.h"
#include "api/compute/reduce.h"
#include "api/compute/binary_max_min.h"
#include "api/compute/eltwise_unary/recip.h"
#include "api/compute/eltwise_unary/exp.h"
#include "api/compute/eltwise_unary/binop_with_scalar.h"
#include "api/compute/compute_kernel_hw_startup.h"

void kernel_main() {
    uint32_t core_id = get_arg_val<uint32_t>(0);
    uint32_t n_cores = get_arg_val<uint32_t>(1);

    uint32_t q_len = get_common_arg_val<uint32_t>(0);
    uint32_t kv_len = get_common_arg_val<uint32_t>(1);
    uint32_t n_head = get_common_arg_val<uint32_t>(2);
    uint32_t scale_bits = get_common_arg_val<uint32_t>(3);
    uint32_t is_causal = get_common_arg_val<uint32_t>(4);
    uint32_t pos0 = get_common_arg_val<uint32_t>(5);
    uint32_t swa_window = get_common_arg_val<uint32_t>(6);

    constexpr uint32_t DH_TILES = get_compile_time_arg_val(0);

    constexpr tt::CBIndex cb_q = tt::CBIndex::c_0;
    constexpr tt::CBIndex cb_k = tt::CBIndex::c_1;
    constexpr tt::CBIndex cb_v = tt::CBIndex::c_2;
    constexpr tt::CBIndex cb_ones = tt::CBIndex::c_3;
    constexpr tt::CBIndex cb_mask = tt::CBIndex::c_4;
    constexpr tt::CBIndex cb_out = tt::CBIndex::c_16;

    constexpr tt::CBIndex cb_sc = tt::CBIndex::c_24;
    constexpr tt::CBIndex cb_mp = tt::CBIndex::c_25;
    constexpr tt::CBIndex cb_mn = tt::CBIndex::c_26;
    constexpr tt::CBIndex cb_o = tt::CBIndex::c_27;
    constexpr tt::CBIndex cb_l = tt::CBIndex::c_28;
    constexpr tt::CBIndex cb_alpha = tt::CBIndex::c_29;
    constexpr tt::CBIndex cb_p = tt::CBIndex::c_30;
    constexpr tt::CBIndex cb_tmp = tt::CBIndex::c_31;
    constexpr tt::CBIndex cb_acc = tt::CBIndex::c_23;
    constexpr tt::CBIndex cb_tmpd = tt::CBIndex::c_22;

    if (q_len == 0u || kv_len == 0u || n_head == 0u) {
        return;
    }

    uint32_t n_q_tiles = (q_len + 31u) >> 5;
    uint32_t total_work = n_head * n_q_tiles;
    uint32_t base_w = total_work / n_cores;
    uint32_t rem_w = total_work % n_cores;
    uint32_t w_start = core_id * base_w + ((core_id < rem_w) ? core_id : rem_w);
    uint32_t w_cnt = base_w + ((core_id < rem_w) ? 1u : 0u);
    if (w_cnt == 0u) {
        return;
    }

    uint32_t n_kv_tiles = (kv_len + 31u) >> 5;

    compute_kernel_hw_startup<SrcOrder::Reverse>(cb_q, cb_k, cb_out);
    cb_wait_front(cb_ones, 1);

    for (uint32_t wi = 0u; wi < w_cnt; ++wi) {
        uint32_t wid = w_start + wi;
        uint32_t h = wid / n_q_tiles;
        uint32_t qt = wid - h * n_q_tiles;
        uint32_t q_row0 = qt << 5;
        uint32_t q_rows = (q_row0 + 32u <= q_len) ? 32u : (q_len - q_row0);

        cb_wait_front(cb_q, DH_TILES);

        uint32_t kb_start = 0u;
        uint32_t kb_end = n_kv_tiles;
        if (is_causal != 0u) {
            uint32_t max_qpos = pos0 + q_row0 + q_rows - 1u;
            uint32_t lim_tiles = (max_qpos + 32u) >> 5;
            if (lim_tiles < kb_end) kb_end = lim_tiles;
            if (swa_window > 0u && (pos0 + q_row0) > swa_window) {
                kb_start = (pos0 + q_row0 - swa_window) >> 5;
            }
        }

        uint32_t first_blk = 1u;
        for (uint32_t kb = kb_start; kb < kb_end; ++kb) {
            uint32_t k_row0 = kb << 5;
            uint32_t k_rows = (k_row0 + 32u <= kv_len) ? 32u : (kv_len - k_row0);
            uint32_t need_mask = (k_rows < 32u) ? 1u : 0u;
            if (is_causal != 0u) {
                if (k_row0 + 31u > pos0 + q_row0) need_mask = 1u;
                if (swa_window > 0u && (pos0 + q_row0 + 31u) >= swa_window && k_row0 < (pos0 + q_row0 + 31u - swa_window)) {
                    need_mask = 1u;
                }
            }

            cb_wait_front(cb_k, DH_TILES);
            matmul_init(cb_q, cb_k, 1);
            tile_regs_acquire();
            for (uint32_t d = 0u; d < DH_TILES; ++d) {
                matmul_tiles(cb_q, cb_k, d, d, 0);
            }
            binop_with_scalar_tile_init();
            mul_unary_tile(0, scale_bits);
            tile_regs_commit();
            tile_regs_wait();
            cb_reserve_back(cb_sc, 1);
            pack_tile(0, cb_sc);
            cb_push_back(cb_sc, 1);
            tile_regs_release();
            cb_pop_front(cb_k, DH_TILES);

            if (need_mask != 0u) {
                cb_wait_front(cb_sc, 1);
                cb_wait_front(cb_mask, 1);
                add_init(cb_sc, cb_mask);
                tile_regs_acquire();
                add_tiles(cb_sc, cb_mask, 0, 0, 0);
                tile_regs_commit();
                tile_regs_wait();
                cb_pop_front(cb_sc, 1);
                cb_pop_front(cb_mask, 1);
                cb_reserve_back(cb_sc, 1);
                pack_tile(0, cb_sc);
                cb_push_back(cb_sc, 1);
                tile_regs_release();
            }

            cb_wait_front(cb_sc, 1);
            reduce_init<PoolType::MAX, ReduceDim::REDUCE_ROW>(cb_sc, cb_ones, cb_tmp);
            tile_regs_acquire();
            reduce_tile<PoolType::MAX, ReduceDim::REDUCE_ROW>(cb_sc, cb_ones, 0, 0, 0);
            tile_regs_commit();
            tile_regs_wait();
            if (first_blk) {
                cb_reserve_back(cb_mn, 1);
                pack_tile(0, cb_mn);
                cb_push_back(cb_mn, 1);
                cb_reserve_back(cb_mp, 1);
                pack_tile(0, cb_mp);
                cb_push_back(cb_mp, 1);
            } else {
                cb_reserve_back(cb_tmp, 1);
                pack_tile(0, cb_tmp);
                cb_push_back(cb_tmp, 1);
            }
            tile_regs_release();
            reduce_uninit();

            if (!first_blk) {
                cb_wait_front(cb_mp, 1);
                cb_wait_front(cb_tmp, 1);
                copy_init(cb_mp);
                tile_regs_acquire();
                copy_tile(cb_mp, 0, 0);
                copy_tile(cb_tmp, 0, 1);
                binary_max_tile_init();
                binary_max_tile(0, 1, 2);
                tile_regs_commit();
                tile_regs_wait();
                cb_pop_front(cb_tmp, 1);
                cb_reserve_back(cb_mn, 1);
                pack_tile(2, cb_mn);
                cb_push_back(cb_mn, 1);
                tile_regs_release();

                cb_wait_front(cb_mn, 1);
                sub_init(cb_mp, cb_mn);
                tile_regs_acquire();
                sub_tiles(cb_mp, cb_mn, 0, 0, 0);
                exp_tile_init();
                exp_tile(0);
                tile_regs_commit();
                tile_regs_wait();
                cb_pop_front(cb_mp, 1);
                cb_reserve_back(cb_alpha, 1);
                pack_tile(0, cb_alpha);
                cb_push_back(cb_alpha, 1);
                tile_regs_release();

                copy_init(cb_mn);
                tile_regs_acquire();
                copy_tile(cb_mn, 0, 0);
                tile_regs_commit();
                tile_regs_wait();
                cb_reserve_back(cb_mp, 1);
                pack_tile(0, cb_mp);
                cb_push_back(cb_mp, 1);
                tile_regs_release();
            }

            cb_wait_front(cb_mn, 1);
            sub_bcast_cols_init(cb_sc, cb_mn);
            tile_regs_acquire();
            sub_tiles_bcast_cols(cb_sc, cb_mn, 0, 0, 0);
            exp_tile_init();
            exp_tile(0);
            tile_regs_commit();
            tile_regs_wait();
            cb_pop_front(cb_sc, 1);
            cb_pop_front(cb_mn, 1);
            cb_reserve_back(cb_p, 1);
            pack_tile(0, cb_p);
            cb_push_back(cb_p, 1);
            tile_regs_release();

            cb_wait_front(cb_p, 1);
            reduce_init<PoolType::SUM, ReduceDim::REDUCE_ROW>(cb_p, cb_ones, cb_acc);
            tile_regs_acquire();
            reduce_tile<PoolType::SUM, ReduceDim::REDUCE_ROW>(cb_p, cb_ones, 0, 0, 0);
            tile_regs_commit();
            tile_regs_wait();
            if (first_blk) {
                cb_reserve_back(cb_l, 1);
                pack_tile(0, cb_l);
                cb_push_back(cb_l, 1);
            } else {
                cb_reserve_back(cb_acc, 1);
                pack_tile(0, cb_acc);
                cb_push_back(cb_acc, 1);
            }
            tile_regs_release();
            reduce_uninit();

            if (!first_blk) {
                cb_wait_front(cb_l, 1);
                cb_wait_front(cb_alpha, 1);
                mul_init(cb_l, cb_alpha);
                tile_regs_acquire();
                mul_tiles(cb_l, cb_alpha, 0, 0, 0);
                tile_regs_commit();
                tile_regs_wait();
                cb_pop_front(cb_l, 1);
                cb_reserve_back(cb_tmp, 1);
                pack_tile(0, cb_tmp);
                cb_push_back(cb_tmp, 1);
                tile_regs_release();

                cb_wait_front(cb_tmp, 1);
                cb_wait_front(cb_acc, 1);
                add_init(cb_tmp, cb_acc);
                tile_regs_acquire();
                add_tiles(cb_tmp, cb_acc, 0, 0, 0);
                tile_regs_commit();
                tile_regs_wait();
                cb_pop_front(cb_tmp, 1);
                cb_pop_front(cb_acc, 1);
                cb_reserve_back(cb_l, 1);
                pack_tile(0, cb_l);
                cb_push_back(cb_l, 1);
                tile_regs_release();
            }

            cb_wait_front(cb_v, DH_TILES);
            if (first_blk) {
                matmul_init(cb_p, cb_v, 0);
                cb_reserve_back(cb_o, DH_TILES);
                for (uint32_t d0 = 0u; d0 < DH_TILES; d0 += 4u) {
                    uint32_t cur = (d0 + 4u <= DH_TILES) ? 4u : (DH_TILES - d0);
                    tile_regs_acquire();
                    for (uint32_t j = 0u; j < cur; ++j) {
                        matmul_tiles(cb_p, cb_v, 0, d0 + j, j);
                    }
                    tile_regs_commit();
                    tile_regs_wait();
                    for (uint32_t j = 0u; j < cur; ++j) {
                        pack_tile(j, cb_o);
                    }
                    tile_regs_release();
                }
                cb_push_back(cb_o, DH_TILES);
            } else {
                cb_wait_front(cb_o, DH_TILES);
                mul_bcast_cols_init(cb_o, cb_alpha);
                cb_reserve_back(cb_tmpd, DH_TILES);
                for (uint32_t d0 = 0u; d0 < DH_TILES; d0 += 4u) {
                    uint32_t cur = (d0 + 4u <= DH_TILES) ? 4u : (DH_TILES - d0);
                    tile_regs_acquire();
                    for (uint32_t j = 0u; j < cur; ++j) {
                        mul_tiles_bcast_cols(cb_o, cb_alpha, d0 + j, 0, j);
                    }
                    tile_regs_commit();
                    tile_regs_wait();
                    for (uint32_t j = 0u; j < cur; ++j) {
                        pack_tile(j, cb_tmpd);
                    }
                    tile_regs_release();
                }
                cb_pop_front(cb_o, DH_TILES);
                cb_pop_front(cb_alpha, 1);
                cb_push_back(cb_tmpd, DH_TILES);

                matmul_init(cb_p, cb_v, 0);
                cb_reserve_back(cb_o, DH_TILES);
                for (uint32_t d0 = 0u; d0 < DH_TILES; d0 += 4u) {
                    uint32_t cur = (d0 + 4u <= DH_TILES) ? 4u : (DH_TILES - d0);
                    tile_regs_acquire();
                    for (uint32_t j = 0u; j < cur; ++j) {
                        matmul_tiles(cb_p, cb_v, 0, d0 + j, j);
                    }
                    tile_regs_commit();
                    tile_regs_wait();
                    for (uint32_t j = 0u; j < cur; ++j) {
                        pack_tile(j, cb_o);
                    }
                    tile_regs_release();
                }
                cb_push_back(cb_o, DH_TILES);

                cb_wait_front(cb_tmpd, DH_TILES);
                cb_wait_front(cb_o, DH_TILES);
                add_init(cb_tmpd, cb_o);
                cb_reserve_back(cb_acc, DH_TILES);
                for (uint32_t d0 = 0u; d0 < DH_TILES; d0 += 4u) {
                    uint32_t cur = (d0 + 4u <= DH_TILES) ? 4u : (DH_TILES - d0);
                    tile_regs_acquire();
                    for (uint32_t j = 0u; j < cur; ++j) {
                        add_tiles(cb_tmpd, cb_o, d0 + j, d0 + j, j);
                    }
                    tile_regs_commit();
                    tile_regs_wait();
                    for (uint32_t j = 0u; j < cur; ++j) {
                        pack_tile(j, cb_acc);
                    }
                    tile_regs_release();
                }
                cb_pop_front(cb_tmpd, DH_TILES);
                cb_pop_front(cb_o, DH_TILES);
                cb_push_back(cb_acc, DH_TILES);

                cb_wait_front(cb_acc, DH_TILES);
                copy_init(cb_acc);
                cb_reserve_back(cb_o, DH_TILES);
                for (uint32_t d0 = 0u; d0 < DH_TILES; d0 += 4u) {
                    uint32_t cur = (d0 + 4u <= DH_TILES) ? 4u : (DH_TILES - d0);
                    tile_regs_acquire();
                    for (uint32_t j = 0u; j < cur; ++j) {
                        copy_tile(cb_acc, d0 + j, j);
                    }
                    tile_regs_commit();
                    tile_regs_wait();
                    for (uint32_t j = 0u; j < cur; ++j) {
                        pack_tile(j, cb_o);
                    }
                    tile_regs_release();
                }
                cb_pop_front(cb_acc, DH_TILES);
                cb_push_back(cb_o, DH_TILES);
            }
            cb_pop_front(cb_p, 1);
            cb_pop_front(cb_v, DH_TILES);
            first_blk = 0u;
        }

        cb_pop_front(cb_q, DH_TILES);
        cb_wait_front(cb_mp, 1);
        cb_pop_front(cb_mp, 1);

        cb_wait_front(cb_l, 1);
        copy_init(cb_l);
        tile_regs_acquire();
        copy_tile(cb_l, 0, 0);
        recip_tile_init();
        recip_tile(0);
        tile_regs_commit();
        tile_regs_wait();
        cb_pop_front(cb_l, 1);
        cb_reserve_back(cb_tmp, 1);
        pack_tile(0, cb_tmp);
        cb_push_back(cb_tmp, 1);
        tile_regs_release();

        cb_wait_front(cb_o, DH_TILES);
        cb_wait_front(cb_tmp, 1);
        mul_bcast_cols_init(cb_o, cb_tmp);
        cb_reserve_back(cb_out, DH_TILES);
        for (uint32_t d0 = 0u; d0 < DH_TILES; d0 += 4u) {
            uint32_t cur = (d0 + 4u <= DH_TILES) ? 4u : (DH_TILES - d0);
            tile_regs_acquire();
            for (uint32_t j = 0u; j < cur; ++j) {
                mul_tiles_bcast_cols(cb_o, cb_tmp, d0 + j, 0, j);
            }
            tile_regs_commit();
            tile_regs_wait();
            for (uint32_t j = 0u; j < cur; ++j) {
                pack_tile(j, cb_out);
            }
            tile_regs_release();
        }
        cb_pop_front(cb_o, DH_TILES);
        cb_pop_front(cb_tmp, 1);
        cb_push_back(cb_out, DH_TILES);
    }
    cb_pop_front(cb_ones, 1);
}
