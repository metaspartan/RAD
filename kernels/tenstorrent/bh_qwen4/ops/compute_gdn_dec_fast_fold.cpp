#include <cstdint>
#include "api/compute/common.h"
#include "api/compute/compute_kernel_api.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/reconfig_data_format.h"
#include "api/compute/matmul.h"
#include "api/compute/transpose.h"
#include "api/compute/eltwise_binary.h"
#include "api/compute/pack.h"
#include "internal/tt-1xx/cache.h"

static inline uint32_t read_fold_meta(tt::CBIndex cb_meta) {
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

void kernel_main() {
    uint32_t num_heads = get_arg_val<uint32_t>(0);
    if (num_heads == 0u) {
        return;
    }

    constexpr tt::CBIndex cb_s_in = tt::CBIndex::c_0;
    constexpr tt::CBIndex cb_k_win = tt::CBIndex::c_1;
    constexpr tt::CBIndex cb_e_win = tt::CBIndex::c_2;
    constexpr tt::CBIndex cb_scal = tt::CBIndex::c_3;
    constexpr tt::CBIndex cb_meta = tt::CBIndex::c_4;
    constexpr tt::CBIndex cb_s_out = tt::CBIndex::c_16;
    constexpr tt::CBIndex cb_k_sc = tt::CBIndex::c_24;
    constexpr tt::CBIndex cb_e_t = tt::CBIndex::c_25;

    compute_kernel_hw_startup<SrcOrder::Reverse>(cb_s_in, cb_k_win, cb_s_out);

    const uint32_t meta = read_fold_meta(cb_meta);
    const uint32_t win_len = meta & 0x3Fu;
    const uint32_t has_s0 = (meta >> 6) & 1u;
    if (win_len == 0u) {
        return;
    }

    for (uint32_t hi = 0u; hi < num_heads; ++hi) {
        cb_wait_front(cb_scal, 2u);
        cb_wait_front(cb_k_win, 4u);
        reconfig_full_operand(cb_k_win, cb_scal);
        pack_reconfig_data_format(cb_k_sc);
        mul_init(cb_k_win, cb_scal);
        tile_regs_acquire();
        for (uint32_t d = 0u; d < 4u; ++d) {
            mul_tiles(cb_k_win, cb_scal, d, 0u, d);
        }
        tile_regs_commit();
        tile_regs_wait();
        cb_pop_front(cb_k_win, 4u);
        cb_reserve_back(cb_k_sc, 4u);
        for (uint32_t d = 0u; d < 4u; ++d) {
            pack_tile(d, cb_k_sc);
        }
        cb_push_back(cb_k_sc, 4u);
        tile_regs_release();

        cb_wait_front(cb_e_win, 4u);
        reconfig_full_operand_srca(cb_e_win);
        transpose_init(cb_e_win);
        tile_regs_acquire();
        for (uint32_t d = 0u; d < 4u; ++d) {
            transpose_tile(cb_e_win, d, d);
        }
        tile_regs_commit();
        tile_regs_wait();
        cb_pop_front(cb_e_win, 4u);
        cb_reserve_back(cb_e_t, 4u);
        for (uint32_t d = 0u; d < 4u; ++d) {
            pack_tile(d, cb_e_t);
        }
        cb_push_back(cb_e_t, 4u);
        tile_regs_release();

        cb_wait_front(cb_k_sc, 4u);
        cb_wait_front(cb_e_t, 4u);
        if (has_s0 != 0u) {
            cb_wait_front(cb_s_in, 16u);
        }

        pack_reconfig_data_format(cb_s_out);
        for (uint32_t ri0 = 0u; ri0 < 4u; ri0 += 2u) {
            if (has_s0 != 0u) {
                reconfig_full_operand(cb_s_in, cb_scal);
                mul_init(cb_s_in, cb_scal);
            } else {
                reconfig_full_operand(cb_k_sc, cb_e_t);
                matmul_block_init(cb_e_t, cb_k_sc, false, 4u, 2u, 1u);
            }
            tile_regs_acquire();
            if (has_s0 != 0u) {
                for (uint32_t dr = 0u; dr < 2u; ++dr) {
                    uint32_t ri = ri0 + dr;
                    for (uint32_t cj = 0u; cj < 4u; ++cj) {
                        mul_tiles(cb_s_in, cb_scal, ri * 4u + cj, 1u, dr * 4u + cj);
                    }
                }
                reconfig_full_operand(cb_k_sc, cb_e_t);
                matmul_block_init(cb_e_t, cb_k_sc, false, 4u, 2u, 1u);
            }
            matmul_block(cb_e_t, cb_k_sc, ri0, 0u, 0u, false, 4u, 2u, 1u);
            tile_regs_commit();
            tile_regs_wait();
            cb_reserve_back(cb_s_out, 8u);
            for (uint32_t k = 0u; k < 8u; ++k) {
                pack_tile(k, cb_s_out);
            }
            cb_push_back(cb_s_out, 8u);
            tile_regs_release();
        }

        cb_pop_front(cb_k_sc, 4u);
        cb_pop_front(cb_e_t, 4u);
        cb_pop_front(cb_scal, 2u);
        if (has_s0 != 0u) {
            cb_pop_front(cb_s_in, 16u);
        }
    }
}
