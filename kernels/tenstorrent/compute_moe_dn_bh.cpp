#include <cstdint>
#include "api/compute/compute_kernel_api.h"
#include "api/compute/tile_move_copy.h"
#include "api/compute/matmul.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/eltwise_unary/binop_with_scalar.h"
#include "api/compute/eltwise_binary_sfpu.h"

void kernel_main() {
    uint32_t kt = get_arg_val<uint32_t>(0);
    uint32_t nt = get_arg_val<uint32_t>(1);
    uint32_t topk = get_arg_val<uint32_t>(2);
    uint32_t batch = get_arg_val<uint32_t>(3);
    uint32_t start_work = get_arg_val<uint32_t>(4);
    uint32_t num_work = get_arg_val<uint32_t>(5);
    uint32_t block_k = get_arg_val<uint32_t>(6);

    constexpr tt::CBIndex cb_in0 = tt::CBIndex::c_0;
    constexpr tt::CBIndex cb_in1 = tt::CBIndex::c_1;
    constexpr tt::CBIndex cb_out = tt::CBIndex::c_16;

    compute_kernel_hw_startup<SrcOrder::Reverse>(cb_in0, cb_in1, cb_out);
    matmul_init(cb_in0, cb_in1);

    uint32_t end_work = start_work + num_work;
    for (uint32_t wid = start_work; wid < end_work; ++wid) {
        uint32_t bi = wid / nt;
        if (bi >= batch) break;
        tile_regs_acquire();
        for (uint32_t s = 0; s < topk; ++s) {
            uint32_t w_bits = get_common_arg_val<uint32_t>(bi * topk + s);
            uint32_t dst_reg = (s == 0) ? 0u : 1u;
            if (s > 0) {
                binop_with_scalar_tile_init();
                mul_unary_tile(1, 0u);
            }
            for (uint32_t k0 = 0; k0 < kt; k0 += block_k) {
                uint32_t cur_k = (k0 + block_k <= kt) ? block_k : (kt - k0);
                cb_wait_front(cb_in0, cur_k);
                cb_wait_front(cb_in1, cur_k);
                for (uint32_t ki = 0; ki < cur_k; ++ki) {
                    matmul_tiles(cb_in0, cb_in1, ki, ki, dst_reg);
                }
                cb_pop_front(cb_in0, cur_k);
                cb_pop_front(cb_in1, cur_k);
            }
            binop_with_scalar_tile_init();
            mul_unary_tile(dst_reg, w_bits);
            if (s > 0) {
                add_binary_tile_init();
                add_binary_tile(0, 1, 0);
            }
        }
        tile_regs_commit();
        tile_regs_wait();
        cb_reserve_back(cb_out, 1);
        pack_tile(0, cb_out);
        cb_push_back(cb_out, 1);
        tile_regs_release();
    }
}
