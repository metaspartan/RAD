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
    uint32_t dim = get_common_arg_val<uint32_t>(1);
    uint32_t mode = get_common_arg_val<uint32_t>(2);
    uint32_t eps_bits = get_common_arg_val<uint32_t>(3);

    constexpr tt::CBIndex cb_x = tt::CBIndex::c_0;
    constexpr tt::CBIndex cb_sc = tt::CBIndex::c_1;
    constexpr tt::CBIndex cb_sh = tt::CBIndex::c_2;
    constexpr tt::CBIndex cb_inv = tt::CBIndex::c_3;
    constexpr tt::CBIndex cb_mask = tt::CBIndex::c_4;
    constexpr tt::CBIndex cb_out = tt::CBIndex::c_16;

    constexpr tt::CBIndex cb_sum = tt::CBIndex::c_24;
    constexpr tt::CBIndex cb_mean = tt::CBIndex::c_25;
    constexpr tt::CBIndex cb_rstd = tt::CBIndex::c_26;
    constexpr tt::CBIndex cb_tmp = tt::CBIndex::c_27;
    constexpr tt::CBIndex cb_tmp2 = tt::CBIndex::c_28;

    if (seq_len == 0u || dim == 0u) {
        return;
    }

    uint32_t mt = (seq_len + 31u) >> 5;
    uint32_t nt = (dim + 31u) >> 5;
    uint32_t base_m = mt / n_cores;
    uint32_t rem_m = mt % n_cores;
    uint32_t m_cnt = base_m + ((core_id < rem_m) ? 1u : 0u);
    if (m_cnt == 0u) {
        return;
    }

    compute_kernel_hw_startup<SrcOrder::Reverse>(cb_x, cb_sc, cb_out);
    cb_wait_front(cb_inv, 1);
    cb_wait_front(cb_mask, 1);

    for (uint32_t mi = 0u; mi < m_cnt; ++mi) {
        if (mode == 3u) {
            for (uint32_t tn = 0u; tn < nt; ++tn) {
                cb_wait_front(cb_x, 1);
                cb_wait_front(cb_sc, 1);
                mul_init(cb_x, cb_sc);
                tile_regs_acquire();
                mul_tiles(cb_x, cb_sc, 0, 0, 0);
                tile_regs_commit();
                tile_regs_wait();
                cb_pop_front(cb_x, 1);
                cb_pop_front(cb_sc, 1);
                cb_reserve_back(cb_tmp, 1);
                pack_tile(0, cb_tmp);
                cb_push_back(cb_tmp, 1);
                tile_regs_release();

                cb_wait_front(cb_tmp, 1);
                cb_wait_front(cb_sh, 1);
                add_init(cb_tmp, cb_sh);
                tile_regs_acquire();
                add_tiles(cb_tmp, cb_sh, 0, 0, 0);
                tile_regs_commit();
                tile_regs_wait();
                cb_pop_front(cb_tmp, 1);
                cb_pop_front(cb_sh, 1);
                cb_reserve_back(cb_out, 1);
                pack_tile(0, cb_out);
                cb_push_back(cb_out, 1);
                tile_regs_release();
            }
            continue;
        }

        if (mode != 4u) {
            for (uint32_t tn = 0u; tn < nt; ++tn) {
                cb_wait_front(cb_x, 1);
                if (tn == 0u) {
                    copy_init(cb_x);
                    tile_regs_acquire();
                    copy_tile(cb_x, 0, 0);
                    tile_regs_commit();
                    tile_regs_wait();
                    cb_pop_front(cb_x, 1);
                    cb_reserve_back(cb_sum, 1);
                    pack_tile(0, cb_sum);
                    cb_push_back(cb_sum, 1);
                    tile_regs_release();
                } else {
                    cb_wait_front(cb_sum, 1);
                    add_init(cb_sum, cb_x);
                    tile_regs_acquire();
                    add_tiles(cb_sum, cb_x, 0, 0, 0);
                    tile_regs_commit();
                    tile_regs_wait();
                    cb_pop_front(cb_sum, 1);
                    cb_pop_front(cb_x, 1);
                    cb_reserve_back(cb_sum, 1);
                    pack_tile(0, cb_sum);
                    cb_push_back(cb_sum, 1);
                    tile_regs_release();
                }
            }
            cb_wait_front(cb_sum, 1);
            reduce_init<PoolType::SUM, ReduceDim::REDUCE_ROW>(cb_sum, cb_inv, cb_mean);
            tile_regs_acquire();
            reduce_tile<PoolType::SUM, ReduceDim::REDUCE_ROW>(cb_sum, cb_inv, 0, 0, 0);
            tile_regs_commit();
            tile_regs_wait();
            cb_pop_front(cb_sum, 1);
            cb_reserve_back(cb_mean, 1);
            pack_tile(0, cb_mean);
            cb_push_back(cb_mean, 1);
            tile_regs_release();
            reduce_uninit();
        }

        for (uint32_t tn = 0u; tn < nt; ++tn) {
            cb_wait_front(cb_x, 1);
            if (mode == 4u) {
                mul_init(cb_x, cb_x);
                tile_regs_acquire();
                mul_tiles(cb_x, cb_x, 0, 0, 0);
                tile_regs_commit();
                tile_regs_wait();
                cb_pop_front(cb_x, 1);
                cb_reserve_back(cb_tmp, 1);
                pack_tile(0, cb_tmp);
                cb_push_back(cb_tmp, 1);
                tile_regs_release();
            } else {
                cb_wait_front(cb_mean, 1);
                sub_bcast_cols_init(cb_x, cb_mean);
                tile_regs_acquire();
                sub_tiles_bcast_cols(cb_x, cb_mean, 0, 0, 0);
                tile_regs_commit();
                tile_regs_wait();
                cb_pop_front(cb_x, 1);
                cb_reserve_back(cb_tmp2, 1);
                pack_tile(0, cb_tmp2);
                cb_push_back(cb_tmp2, 1);
                tile_regs_release();

                if (tn + 1u == nt && (dim & 31u) != 0u) {
                    cb_wait_front(cb_tmp2, 1);
                    mul_init(cb_tmp2, cb_mask);
                    tile_regs_acquire();
                    mul_tiles(cb_tmp2, cb_mask, 0, 0, 0);
                    tile_regs_commit();
                    tile_regs_wait();
                    cb_pop_front(cb_tmp2, 1);
                    cb_reserve_back(cb_tmp2, 1);
                    pack_tile(0, cb_tmp2);
                    cb_push_back(cb_tmp2, 1);
                    tile_regs_release();
                }

                cb_wait_front(cb_tmp2, 1);
                mul_init(cb_tmp2, cb_tmp2);
                tile_regs_acquire();
                mul_tiles(cb_tmp2, cb_tmp2, 0, 0, 0);
                tile_regs_commit();
                tile_regs_wait();
                cb_pop_front(cb_tmp2, 1);
                cb_reserve_back(cb_tmp, 1);
                pack_tile(0, cb_tmp);
                cb_push_back(cb_tmp, 1);
                tile_regs_release();
            }

            cb_wait_front(cb_tmp, 1);
            if (tn == 0u) {
                copy_init(cb_tmp);
                tile_regs_acquire();
                copy_tile(cb_tmp, 0, 0);
                tile_regs_commit();
                tile_regs_wait();
                cb_pop_front(cb_tmp, 1);
                cb_reserve_back(cb_sum, 1);
                pack_tile(0, cb_sum);
                cb_push_back(cb_sum, 1);
                tile_regs_release();
            } else {
                cb_wait_front(cb_sum, 1);
                add_init(cb_sum, cb_tmp);
                tile_regs_acquire();
                add_tiles(cb_sum, cb_tmp, 0, 0, 0);
                tile_regs_commit();
                tile_regs_wait();
                cb_pop_front(cb_sum, 1);
                cb_pop_front(cb_tmp, 1);
                cb_reserve_back(cb_sum, 1);
                pack_tile(0, cb_sum);
                cb_push_back(cb_sum, 1);
                tile_regs_release();
            }
        }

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
        for (uint32_t tn = 0u; tn < nt; ++tn) {
            cb_wait_front(cb_x, 1);
            if (mode != 4u) {
                sub_bcast_cols_init(cb_x, cb_mean);
                tile_regs_acquire();
                sub_tiles_bcast_cols(cb_x, cb_mean, 0, 0, 0);
                tile_regs_commit();
                tile_regs_wait();
                cb_pop_front(cb_x, 1);
                cb_reserve_back(cb_tmp, 1);
                pack_tile(0, cb_tmp);
                cb_push_back(cb_tmp, 1);
                tile_regs_release();
            } else {
                copy_init(cb_x);
                tile_regs_acquire();
                copy_tile(cb_x, 0, 0);
                tile_regs_commit();
                tile_regs_wait();
                cb_pop_front(cb_x, 1);
                cb_reserve_back(cb_tmp, 1);
                pack_tile(0, cb_tmp);
                cb_push_back(cb_tmp, 1);
                tile_regs_release();
            }

            cb_wait_front(cb_tmp, 1);
            mul_bcast_cols_init(cb_tmp, cb_rstd);
            tile_regs_acquire();
            mul_tiles_bcast_cols(cb_tmp, cb_rstd, 0, 0, 0);
            tile_regs_commit();
            tile_regs_wait();
            cb_pop_front(cb_tmp, 1);
            cb_reserve_back(cb_tmp2, 1);
            pack_tile(0, cb_tmp2);
            cb_push_back(cb_tmp2, 1);
            tile_regs_release();

            cb_wait_front(cb_tmp2, 1);
            cb_wait_front(cb_sc, 1);
            mul_init(cb_tmp2, cb_sc);
            tile_regs_acquire();
            mul_tiles(cb_tmp2, cb_sc, 0, 0, 0);
            tile_regs_commit();
            tile_regs_wait();
            cb_pop_front(cb_tmp2, 1);
            cb_pop_front(cb_sc, 1);
            cb_reserve_back(cb_tmp, 1);
            pack_tile(0, cb_tmp);
            cb_push_back(cb_tmp, 1);
            tile_regs_release();

            cb_wait_front(cb_tmp, 1);
            cb_wait_front(cb_sh, 1);
            add_init(cb_tmp, cb_sh);
            tile_regs_acquire();
            add_tiles(cb_tmp, cb_sh, 0, 0, 0);
            tile_regs_commit();
            tile_regs_wait();
            cb_pop_front(cb_tmp, 1);
            cb_pop_front(cb_sh, 1);
            cb_reserve_back(cb_out, 1);
            pack_tile(0, cb_out);
            cb_push_back(cb_out, 1);
            tile_regs_release();
        }
        cb_pop_front(cb_rstd, 1);
        if (mode != 4u) {
            cb_pop_front(cb_mean, 1);
        }
    }
    cb_pop_front(cb_inv, 1);
    cb_pop_front(cb_mask, 1);
}
