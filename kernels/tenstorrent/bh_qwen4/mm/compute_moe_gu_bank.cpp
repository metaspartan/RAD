#include <cstdint>
#include "api/compute/compute_kernel_api.h"
#include "api/compute/tile_move_copy.h"
#include "api/compute/matmul.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/silu_glu.h"

void kernel_main() {
    uint32_t kt = get_arg_val<uint32_t>(0);
    uint32_t block_k = get_arg_val<uint32_t>(1);
    uint32_t sync_l1_addr = get_arg_val<uint32_t>(2);
    uint32_t single_tok = get_arg_val<uint32_t>(3);

    volatile uint32_t* sp = reinterpret_cast<volatile uint32_t*>(sync_l1_addr);
    uint32_t v;
    while ((v = sp[0]) == 0u) {
        asm volatile("fence" ::: "memory");
    }
    uint32_t my_n_groups = v - 1u;
    uint32_t grp_cnts[192];
    uint32_t lim = (my_n_groups <= 192u) ? my_n_groups : 192u;
    for (uint32_t g = 0u; g < lim; ++g) {
        grp_cnts[g] = sp[64u + g];
    }
#if defined(TRISC_UNPACK)
    sp[16] = 1u;
#elif defined(TRISC_MATH)
    sp[32] = 1u;
#elif defined(TRISC_PACK)
    sp[48] = 1u;
#endif

    if (my_n_groups == 0u || kt == 0u) {
        return;
    }

    constexpr tt::CBIndex cb_in0 = tt::CBIndex::c_0;
    constexpr tt::CBIndex cb_in1 = tt::CBIndex::c_1;
    constexpr tt::CBIndex cb_out = tt::CBIndex::c_16;

    compute_kernel_hw_startup<SrcOrder::Reverse>(cb_in0, cb_in1, cb_out);
    matmul_block_init(cb_in0, cb_in1, false, 4u, 1u, kt);
    silu_glu_tile_init();

    if (single_tok != 0u) {
        cb_wait_front(cb_in0, kt);
        for (uint32_t i = 0u; i < lim; ++i) {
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
    } else {
        const uint32_t full_b_tiles = kt * 4u;
        for (uint32_t g = 0u; g < lim; ++g) {
            uint32_t bc = grp_cnts[g];
            cb_wait_front(cb_in1, full_b_tiles);
            for (uint32_t m = 0u; m < bc; ++m) {
                tile_regs_acquire();
                for (uint32_t k0 = 0u; k0 < kt; k0 += block_k) {
                    uint32_t cur_k = (k0 + block_k <= kt) ? block_k : (kt - k0);
                    cb_wait_front(cb_in0, cur_k);
                    for (uint32_t ki = 0u; ki < cur_k; ++ki) {
                        matmul_block(cb_in0, cb_in1, ki, (k0 + ki) * 4u, 0u, false, 4u, 1u, cur_k);
                    }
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
            cb_pop_front(cb_in1, full_b_tiles);
        }
    }
}
