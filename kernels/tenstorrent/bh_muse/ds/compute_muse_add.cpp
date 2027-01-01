#include <cstdint>
#include "api/compute/common.h"
#include "api/compute/compute_kernel_api.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/eltwise_binary.h"
#include "api/compute/pack.h"

void kernel_main() {
    const uint32_t n_tiles = get_arg_val<uint32_t>(0);
    if (n_tiles == 0u) {
        return;
    }

    constexpr tt::CBIndex cb_a = tt::CBIndex::c_0;
    constexpr tt::CBIndex cb_b = tt::CBIndex::c_1;
    constexpr tt::CBIndex cb_out = tt::CBIndex::c_16;

    compute_kernel_hw_startup<SrcOrder::Reverse>(cb_a, cb_b, cb_out);
    add_init(cb_a, cb_b);

    for (uint32_t i = 0u; i < n_tiles; ++i) {
        cb_wait_front(cb_a, 1u);
        cb_wait_front(cb_b, 1u);
        tile_regs_acquire();
        add_tiles(cb_a, cb_b, 0u, 0u, 0u);
        tile_regs_commit();
        tile_regs_wait();
        cb_reserve_back(cb_out, 1u);
        pack_tile(0u, cb_out);
        cb_push_back(cb_out, 1u);
        tile_regs_release();
        UNPACK((ckernel::unpacker::wait_for_idle()));
        cb_pop_front(cb_a, 1u);
        cb_pop_front(cb_b, 1u);
    }
}
