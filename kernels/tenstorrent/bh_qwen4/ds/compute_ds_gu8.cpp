#include <cstdint>
#include "api/compute/compute_kernel_api.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/common.h"
#include "api/compute/cb_api.h"
#include "api/compute/matmul.h"
#include "api/compute/pack.h"
#include "api/compute/silu_glu.h"

void kernel_main() {
    constexpr uint32_t tall = get_compile_time_arg_val(0);
    static_assert(tall == 8u || tall == 16u || tall == 32u);
    (void)tall;

    uint32_t kt = get_arg_val<uint32_t>(0);
    uint32_t n_pairs = get_arg_val<uint32_t>(1);
    uint32_t block_k = get_arg_val<uint32_t>(2);

    if (n_pairs == 0u || kt == 0u) {
        return;
    }

    constexpr tt::CBIndex cb_in0 = tt::CBIndex::c_0;
    constexpr tt::CBIndex cb_w0 = tt::CBIndex::c_1;
    constexpr tt::CBIndex cb_w1 = tt::CBIndex::c_2;
    constexpr tt::CBIndex cb_out = tt::CBIndex::c_16;

    compute_kernel_hw_startup<SrcOrder::Reverse>(cb_in0, cb_w0, cb_out);

    const uint32_t slot_tiles = block_k << 2;
    cb_wait_front(cb_in0, kt);

    for (uint32_t pi = 0u; pi < n_pairs; ++pi) {
        UNPACK((llk_unpack_AB_matmul_init(cb_in0, cb_w0, 0u, 4u)));
        MATH((llk_math_matmul_init<MATH_FIDELITY, 0>(cb_in0, cb_w0, 0u, 4u)));
        tile_regs_acquire();
        uint32_t kc = 0u;
        for (uint32_t k0 = 0u; k0 < kt; k0 += block_k, ++kc) {
            uint32_t cur_k = (k0 + block_k <= kt) ? block_k : (kt - k0);
            tt::CBIndex wcb = ((kc & 1u) == 0u) ? cb_w0 : cb_w1;
            cb_wait_front(wcb, slot_tiles);
            UNPACK(({
                for (uint32_t ki = 0u; ki < cur_k; ++ki) {
                    llk_unpack_AB_matmul(cb_in0, wcb, k0 + ki, ki << 2, 4u, 1u, 1u);
                }
            }));
            MATH((llk_math_matmul<MATH_FIDELITY, 0>(0u, 4u, 1u, cur_k)));
            UNPACK((ckernel::unpacker::wait_for_idle()));
            cb_pop_front(wcb, slot_tiles);
        }
        silu_glu_tile_init();
        silu_glu_tile(0u, 2u, 4u);
        silu_glu_tile(1u, 3u, 5u);
        tile_regs_commit();
        cb_reserve_back(cb_out, 2u);
        tile_regs_wait();
        pack_tile<true>(4u, cb_out, 0u);
        pack_tile<true>(5u, cb_out, 1u);
        tile_regs_release();
        cb_push_back(cb_out, 2u);
    }

    UNPACK((ckernel::unpacker::wait_for_idle()));
    cb_pop_front(cb_in0, kt);
}
