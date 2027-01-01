#include <cstdint>
#include "api/compute/compute_kernel_api.h"
#include "api/compute/tile_move_copy.h"
#include "api/compute/matmul.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/silu_glu.h"
#include "../bh_replay_mm.hpp"

void kernel_main() {
    uint32_t kt = get_arg_val<uint32_t>(0);
    uint32_t block_k = get_arg_val<uint32_t>(1);
    uint32_t n_pairs = get_arg_val<uint32_t>(2);

    constexpr uint32_t pf_mode = get_compile_time_arg_val(0);

    if (kt == 0u || n_pairs == 0u) {
        return;
    }

    constexpr tt::CBIndex cb_in0 = tt::CBIndex::c_0;
    constexpr tt::CBIndex cb_in1 = tt::CBIndex::c_1;
    constexpr tt::CBIndex cb_out = tt::CBIndex::c_16;

    compute_kernel_hw_startup<SrcOrder::Reverse>(cb_in0, cb_in1, cb_out);
    silu_glu_tile_init();

    if constexpr (pf_mode != 0u) {
        uint32_t b_full = kt * 4u;
        uint32_t last_k = 0u;
        cb_wait_front(cb_in1, b_full);
        for (uint32_t m = 0u; m < n_pairs; ++m) {
            tile_regs_acquire();
            for (uint32_t k0 = 0u; k0 < kt; k0 += block_k) {
                uint32_t cur_k = (k0 + block_k <= kt) ? block_k : (kt - k0);
                if (cur_k != last_k) {
                    bh_replay_mm_init(cb_in0, cb_in1, 4u, cur_k);
                    UNPACK((bh_rflow::init(cb_in0, cb_in1, 4u, cur_k)));
                    last_k = cur_k;
                }
                cb_wait_front(cb_in0, cur_k);
                UNPACK((bh_rflow::row(cb_in0, cb_in1, 0u, k0 * 4u)));
                bh_replay_mm_math(0u, 4u, cur_k);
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
        cb_pop_front(cb_in1, b_full);
        return;
    }

    matmul_block_init(cb_in0, cb_in1, false, 4u, 1u, kt);
    cb_wait_front(cb_in0, kt);
    for (uint32_t pi = 0u; pi < n_pairs; ++pi) {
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
}
