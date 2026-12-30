#include <cstdint>
#include "api/compute/compute_kernel_api.h"
#include "api/compute/tile_move_copy.h"
#include "api/compute/matmul.h"
#include "api/compute/eltwise_binary.h"
#include "api/compute/eltwise_unary/activations.h"
#include "api/compute/compute_kernel_hw_startup.h"

void kernel_main() {
    uint32_t kt = get_arg_val<uint32_t>(0);
    uint32_t block_k = get_arg_val<uint32_t>(1);

    if (kt == 0u) {
        return;
    }

    constexpr tt::CBIndex cb_in0 = tt::CBIndex::c_0;
    constexpr tt::CBIndex cb_in1 = tt::CBIndex::c_1;
    constexpr tt::CBIndex cb_out = tt::CBIndex::c_16;
    constexpr tt::CBIndex cb_g = tt::CBIndex::c_24;
    constexpr tt::CBIndex cb_u = tt::CBIndex::c_25;

    compute_kernel_hw_startup<SrcOrder::Reverse>(cb_in0, cb_in1, cb_g);
    matmul_init(cb_in0, cb_in1);

    cb_wait_front(cb_in0, kt);
    tile_regs_acquire();
    for (uint32_t k0 = 0u; k0 < kt; k0 += block_k) {
        uint32_t cur_k = (k0 + block_k <= kt) ? block_k : (kt - k0);
        uint32_t b_cnt = cur_k * 4u;
        cb_wait_front(cb_in1, b_cnt);
        for (uint32_t ki = 0u; ki < cur_k; ++ki) {
            uint32_t a_idx = k0 + ki;
            uint32_t b_row = ki * 4u;
            matmul_tiles(cb_in0, cb_in1, a_idx, b_row + 0u, 0u);
            matmul_tiles(cb_in0, cb_in1, a_idx, b_row + 1u, 1u);
            matmul_tiles(cb_in0, cb_in1, a_idx, b_row + 2u, 2u);
            matmul_tiles(cb_in0, cb_in1, a_idx, b_row + 3u, 3u);
        }
        cb_pop_front(cb_in1, b_cnt);
    }
    silu_tile_init();
    silu_tile(0u);
    silu_tile(1u);
    tile_regs_commit();
    tile_regs_wait();
    cb_reserve_back(cb_g, 2u);
    cb_reserve_back(cb_u, 2u);
    pack_tile(0u, cb_g);
    pack_tile(1u, cb_g);
    pack_tile(2u, cb_u);
    pack_tile(3u, cb_u);
    cb_push_back(cb_g, 2u);
    cb_push_back(cb_u, 2u);
    tile_regs_release();
    cb_pop_front(cb_in0, kt);

    cb_wait_front(cb_g, 2u);
    cb_wait_front(cb_u, 2u);
    reconfig_data_format<SrcOrder::Regular>(cb_g, cb_u);
    mul_init(cb_g, cb_u);
    tile_regs_acquire();
    mul_tiles(cb_g, cb_u, 0u, 0u, 0u);
    mul_tiles(cb_g, cb_u, 1u, 1u, 1u);
    tile_regs_commit();
    tile_regs_wait();
    cb_pop_front(cb_g, 2u);
    cb_pop_front(cb_u, 2u);
    cb_reserve_back(cb_out, 2u);
    pack_tile(0u, cb_out);
    pack_tile(1u, cb_out);
    cb_push_back(cb_out, 2u);
    tile_regs_release();
}
