#include <cstdint>
#include "api/compute/compute_kernel_api.h"
#include "api/compute/tile_move_copy.h"
#include "api/compute/eltwise_binary.h"
#include "api/compute/bcast.h"
#include "api/compute/reduce.h"
#include "api/compute/eltwise_unary/sqrt.h"
#include "api/compute/eltwise_unary/recip.h"
#include "api/compute/eltwise_unary/binop_with_scalar.h"
#include "api/compute/compute_kernel_hw_startup.h"

void kernel_main() {
    uint32_t core_id = get_arg_val<uint32_t>(0);
    uint32_t n_cores = get_arg_val<uint32_t>(1);

    uint32_t seq_len = get_common_arg_val<uint32_t>(0);
    uint32_t n_head = get_common_arg_val<uint32_t>(1);
    uint32_t do_norm = get_common_arg_val<uint32_t>(2);
    uint32_t do_k = get_common_arg_val<uint32_t>(3);
    uint32_t eps_bits = get_common_arg_val<uint32_t>(4);

    constexpr uint32_t DH_TILES = get_compile_time_arg_val(0);

    constexpr tt::CBIndex cb_in = tt::CBIndex::c_0;
    constexpr tt::CBIndex cb_w = tt::CBIndex::c_1;
    constexpr tt::CBIndex cb_inv = tt::CBIndex::c_2;
    constexpr tt::CBIndex cb_out = tt::CBIndex::c_16;

    constexpr tt::CBIndex cb_sq = tt::CBIndex::c_24;
    constexpr tt::CBIndex cb_sum = tt::CBIndex::c_25;
    constexpr tt::CBIndex cb_rstd = tt::CBIndex::c_26;
    constexpr tt::CBIndex cb_tmp = tt::CBIndex::c_27;

    if (seq_len == 0u || n_head == 0u) {
        return;
    }

    uint32_t mt = (seq_len + 31u) >> 5;
    uint32_t total_work = n_head * mt;
    uint32_t base_w = total_work / n_cores;
    uint32_t rem_w = total_work % n_cores;
    uint32_t w_cnt = base_w + ((core_id < rem_w) ? 1u : 0u);
    if (w_cnt == 0u) {
        return;
    }

    compute_kernel_hw_startup<SrcOrder::Reverse>(cb_in, cb_w, cb_out);
    cb_wait_front(cb_inv, 1);
    uint32_t passes = (do_k != 0u) ? 2u : 1u;

    for (uint32_t wi = 0u; wi < w_cnt; ++wi) {
        for (uint32_t pass = 0u; pass < passes; ++pass) {
            cb_wait_front(cb_in, DH_TILES);
            if (do_norm == 0u) {
                copy_init(cb_in);
                cb_reserve_back(cb_out, DH_TILES);
                for (uint32_t d0 = 0u; d0 < DH_TILES; d0 += 4u) {
                    uint32_t cur = (d0 + 4u <= DH_TILES) ? 4u : (DH_TILES - d0);
                    tile_regs_acquire();
                    for (uint32_t j = 0u; j < cur; ++j) {
                        copy_tile(cb_in, d0 + j, j);
                    }
                    tile_regs_commit();
                    tile_regs_wait();
                    for (uint32_t j = 0u; j < cur; ++j) {
                        pack_tile(j, cb_out);
                    }
                    tile_regs_release();
                }
                cb_pop_front(cb_in, DH_TILES);
                cb_push_back(cb_out, DH_TILES);
                continue;
            }

            cb_wait_front(cb_w, DH_TILES);
            mul_init(cb_in, cb_in);
            cb_reserve_back(cb_sq, DH_TILES);
            for (uint32_t d0 = 0u; d0 < DH_TILES; d0 += 4u) {
                uint32_t cur = (d0 + 4u <= DH_TILES) ? 4u : (DH_TILES - d0);
                tile_regs_acquire();
                for (uint32_t j = 0u; j < cur; ++j) {
                    mul_tiles(cb_in, cb_in, d0 + j, d0 + j, j);
                }
                tile_regs_commit();
                tile_regs_wait();
                for (uint32_t j = 0u; j < cur; ++j) {
                    pack_tile(j, cb_sq);
                }
                tile_regs_release();
            }
            cb_push_back(cb_sq, DH_TILES);

            cb_wait_front(cb_sq, DH_TILES);
            copy_init(cb_sq);
            tile_regs_acquire();
            copy_tile(cb_sq, 0, 0);
            tile_regs_commit();
            tile_regs_wait();
            cb_reserve_back(cb_sum, 1);
            pack_tile(0, cb_sum);
            cb_push_back(cb_sum, 1);
            tile_regs_release();

            for (uint32_t d = 1u; d < DH_TILES; ++d) {
                cb_wait_front(cb_sum, 1);
                add_init(cb_sum, cb_sq);
                tile_regs_acquire();
                add_tiles(cb_sum, cb_sq, 0, d, 0);
                tile_regs_commit();
                tile_regs_wait();
                cb_pop_front(cb_sum, 1);
                cb_reserve_back(cb_sum, 1);
                pack_tile(0, cb_sum);
                cb_push_back(cb_sum, 1);
                tile_regs_release();
            }
            cb_pop_front(cb_sq, DH_TILES);

            cb_wait_front(cb_sum, 1);
            reduce_init<PoolType::SUM, ReduceDim::REDUCE_ROW>(cb_sum, cb_inv, cb_rstd);
            tile_regs_acquire();
            reduce_tile<PoolType::SUM, ReduceDim::REDUCE_ROW>(cb_sum, cb_inv, 0, 0, 0);
            binop_with_scalar_tile_init();
            add_unary_tile(0, eps_bits);
            sqrt_tile_init();
            sqrt_tile(0);
            recip_tile_init();
            recip_tile(0);
            tile_regs_commit();
            tile_regs_wait();
            cb_pop_front(cb_sum, 1);
            cb_reserve_back(cb_rstd, 1);
            pack_tile(0, cb_rstd);
            cb_push_back(cb_rstd, 1);
            tile_regs_release();
            reduce_uninit();

            cb_wait_front(cb_rstd, 1);
            mul_bcast_cols_init(cb_in, cb_rstd);
            cb_reserve_back(cb_tmp, DH_TILES);
            for (uint32_t d0 = 0u; d0 < DH_TILES; d0 += 4u) {
                uint32_t cur = (d0 + 4u <= DH_TILES) ? 4u : (DH_TILES - d0);
                tile_regs_acquire();
                for (uint32_t j = 0u; j < cur; ++j) {
                    mul_tiles_bcast_cols(cb_in, cb_rstd, d0 + j, 0, j);
                }
                tile_regs_commit();
                tile_regs_wait();
                for (uint32_t j = 0u; j < cur; ++j) {
                    pack_tile(j, cb_tmp);
                }
                tile_regs_release();
            }
            cb_pop_front(cb_in, DH_TILES);
            cb_pop_front(cb_rstd, 1);
            cb_push_back(cb_tmp, DH_TILES);

            cb_wait_front(cb_tmp, DH_TILES);
            mul_init(cb_tmp, cb_w);
            cb_reserve_back(cb_out, DH_TILES);
            for (uint32_t d0 = 0u; d0 < DH_TILES; d0 += 4u) {
                uint32_t cur = (d0 + 4u <= DH_TILES) ? 4u : (DH_TILES - d0);
                tile_regs_acquire();
                for (uint32_t j = 0u; j < cur; ++j) {
                    mul_tiles(cb_tmp, cb_w, d0 + j, d0 + j, j);
                }
                tile_regs_commit();
                tile_regs_wait();
                for (uint32_t j = 0u; j < cur; ++j) {
                    pack_tile(j, cb_out);
                }
                tile_regs_release();
            }
            cb_pop_front(cb_tmp, DH_TILES);
            cb_pop_front(cb_w, DH_TILES);
            cb_push_back(cb_out, DH_TILES);
        }
    }
    cb_pop_front(cb_inv, 1);
}
