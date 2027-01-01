#include <cstdint>
#include "api/compute/compute_kernel_api.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/common.h"
#include "api/compute/cb_api.h"
#include "api/compute/tile_move_copy.h"
#include "api/compute/matmul.h"
#include "api/compute/pack.h"

void kernel_main() {
    uint32_t kt = get_arg_val<uint32_t>(0);
    uint32_t n_tiles = get_arg_val<uint32_t>(1);
    uint32_t sub_w = get_arg_val<uint32_t>(2);
    uint32_t block_k = get_arg_val<uint32_t>(3);

    if (n_tiles == 0u || kt == 0u) {
        return;
    }

    constexpr tt::CBIndex cb_in0 = tt::CBIndex::c_0;
    constexpr tt::CBIndex cb_w0 = tt::CBIndex::c_1;
    constexpr tt::CBIndex cb_w1 = tt::CBIndex::c_3;
    constexpr tt::CBIndex cb_out = tt::CBIndex::c_16;

    compute_kernel_hw_startup<SrcOrder::Reverse>(cb_in0, cb_w0, cb_out);

    const uint32_t half_slot_tiles = (block_k >> 1) * sub_w;
    cb_wait_front(cb_in0, kt);

    uint32_t last_w = 0u;

    for (uint32_t ni = 0u; ni < n_tiles; ni += sub_w) {
        uint32_t cur_w = (ni + sub_w <= n_tiles) ? sub_w : (n_tiles - ni);
        if (cur_w != last_w) {
            UNPACK((llk_unpack_AB_matmul_init(cb_in0, cb_w0, 0u, cur_w)));
            MATH((llk_math_matmul_init<MATH_FIDELITY, 0>(cb_in0, cb_w0, 0u, cur_w)));
            last_w = cur_w;
        }
        tile_regs_acquire();
        for (uint32_t k0 = 0u; k0 < kt; k0 += block_k) {
            uint32_t cur_k = (k0 + block_k <= kt) ? block_k : (kt - k0);
            uint32_t half_k = cur_k >> 1;
            cb_wait_front(cb_w0, half_slot_tiles);
            cb_wait_front(cb_w1, half_slot_tiles);
            UNPACK(({
                for (uint32_t ki = 0u; ki < half_k; ++ki) {
                    llk_unpack_AB_matmul(cb_in0, cb_w0, k0 + ki, ki * cur_w, cur_w, 1u, 1u);
                }
                for (uint32_t ki = 0u; ki < half_k; ++ki) {
                    llk_unpack_AB_matmul(cb_in0, cb_w1, k0 + half_k + ki, ki * cur_w, cur_w, 1u, 1u);
                }
            }));
            MATH((llk_math_matmul<MATH_FIDELITY, 0>(0u, cur_w, 1u, cur_k)));
            UNPACK((ckernel::unpacker::wait_for_idle()));
            cb_pop_front(cb_w0, half_slot_tiles);
            cb_pop_front(cb_w1, half_slot_tiles);
        }
        tile_regs_commit();
        tile_regs_wait();
        cb_reserve_back(cb_out, sub_w);
        for (uint32_t wi = 0u; wi < cur_w; ++wi) {
            pack_tile<true>(wi, cb_out, wi);
        }
        cb_push_back(cb_out, sub_w);
        tile_regs_release();
    }

    UNPACK((ckernel::unpacker::wait_for_idle()));
    cb_pop_front(cb_in0, kt);
}
