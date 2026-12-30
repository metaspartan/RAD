#include <cstdint>
#include "api/compute/compute_kernel_api.h"
#include "api/compute/tile_move_copy.h"
#include "api/compute/matmul.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/eltwise_unary/sfpu_split_includes.h"
#include "api/compute/eltwise_unary/gelu.h"
#include "api/compute/eltwise_binary_sfpu.h"

void kernel_main() {
    uint32_t num_work = get_arg_val<uint32_t>(0);
    uint32_t kt = get_arg_val<uint32_t>(1);
    uint32_t block_k = get_arg_val<uint32_t>(2);

    constexpr uint32_t act_kind = get_compile_time_arg_val(0);

    constexpr tt::CBIndex cb_in0 = tt::CBIndex::c_0;
    constexpr tt::CBIndex cb_gate = tt::CBIndex::c_1;
    constexpr tt::CBIndex cb_up = tt::CBIndex::c_2;
    constexpr tt::CBIndex cb_out = tt::CBIndex::c_16;

    compute_kernel_hw_startup<SrcOrder::Reverse>(cb_in0, cb_gate, cb_out);
    matmul_init(cb_in0, cb_gate);

    for (uint32_t i = 0; i < num_work; ++i) {
        tile_regs_acquire();
        for (uint32_t k0 = 0; k0 < kt; k0 += block_k) {
            uint32_t cur_k = (k0 + block_k <= kt) ? block_k : (kt - k0);
            cb_wait_front(cb_in0, cur_k);
            cb_wait_front(cb_gate, cur_k);
            cb_wait_front(cb_up, cur_k);
            for (uint32_t ki = 0; ki < cur_k; ++ki) {
                matmul_tiles(cb_in0, cb_gate, ki, ki, 0);
                matmul_tiles(cb_in0, cb_up, ki, ki, 1);
            }
            cb_pop_front(cb_in0, cur_k);
            cb_pop_front(cb_gate, cur_k);
            cb_pop_front(cb_up, cur_k);
        }
        if (act_kind == 1) {
            gelu_tile_init();
            gelu_tile(0);
        } else {
            silu_tile_init();
            silu_tile(0);
        }
        mul_binary_tile_init();
        mul_binary_tile(0, 1, 0);
        tile_regs_commit();
        tile_regs_wait();
        cb_reserve_back(cb_out, 1);
        pack_tile(0, cb_out);
        cb_push_back(cb_out, 1);
        tile_regs_release();
    }
}
