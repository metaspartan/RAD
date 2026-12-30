#include <cstdint>
#include "api/compute/compute_kernel_api.h"
#include "api/compute/tile_move_copy.h"
#include "api/compute/matmul.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/eltwise_binary.h"
#include "api/compute/eltwise_unary/activations.h"
#include "api/compute/eltwise_unary/binop_with_scalar.h"

void kernel_main() {
    uint32_t kt = get_arg_val<uint32_t>(0);
    uint32_t n_tiles = get_arg_val<uint32_t>(1);
    uint32_t sub_w = get_arg_val<uint32_t>(2);
    uint32_t block_k = get_arg_val<uint32_t>(3);

    constexpr uint32_t has_res = get_compile_time_arg_val(0);

    if (n_tiles == 0u || kt == 0u) {
        return;
    }

    uint32_t start_n = 0u;
    if constexpr (has_res == 2u) {
        start_n = get_arg_val<uint32_t>(4);
    }

    constexpr tt::CBIndex cb_in0 = tt::CBIndex::c_0;
    constexpr tt::CBIndex cb_in1 = tt::CBIndex::c_1;
    constexpr tt::CBIndex cb_res = tt::CBIndex::c_2;
    constexpr tt::CBIndex cb_out = tt::CBIndex::c_16;
    constexpr tt::CBIndex cb_tmp = tt::CBIndex::c_24;
    constexpr tt::CBIndex cb_mm_out = (has_res == 1u) ? cb_tmp : cb_out;

    compute_kernel_hw_startup<SrcOrder::Reverse>(cb_in0, cb_in1, cb_mm_out);

    const bool cache_a = (kt <= 128u) && (has_res != 1u || kt <= 64u);
    if (cache_a) {
        cb_wait_front(cb_in0, kt);
    }

    uint32_t a_stride = cache_a ? kt : block_k;
    uint32_t last_w = 0u;

    for (uint32_t ni = 0u; ni < n_tiles; ni += sub_w) {
        uint32_t cur_w = (ni + sub_w <= n_tiles) ? sub_w : (n_tiles - ni);
        if (cur_w != last_w) {
            matmul_block_init(cb_in0, cb_in1, false, cur_w, 1u, a_stride);
            last_w = cur_w;
        }
        tile_regs_acquire();
        for (uint32_t k0 = 0u; k0 < kt; k0 += block_k) {
            uint32_t cur_k = (k0 + block_k <= kt) ? block_k : (kt - k0);
            uint32_t b_cnt = cur_k * cur_w;
            if (!cache_a) {
                cb_wait_front(cb_in0, cur_k);
            }
            cb_wait_front(cb_in1, b_cnt);
            for (uint32_t ki = 0u; ki < cur_k; ++ki) {
                uint32_t a_idx = cache_a ? (k0 + ki) : ki;
                matmul_block(cb_in0, cb_in1, a_idx, ki * cur_w, 0u, false, cur_w, 1u, a_stride);
            }
            if (!cache_a) {
                cb_pop_front(cb_in0, cur_k);
            }
            cb_pop_front(cb_in1, b_cnt);
        }
        if constexpr (has_res == 2u) {
            for (uint32_t wi = 0u; wi < cur_w; ++wi) {
                binop_with_scalar_tile_init();
                mul_unary_tile(wi, 0x3E800000u);
                if (start_n + ni + wi < 8u) {
                    silu_tile_init();
                    silu_tile(wi);
                } else {
                    sigmoid_tile_init();
                    sigmoid_tile(wi);
                    binop_with_scalar_tile_init();
                    mul_unary_tile(wi, 0x40000000u);
                }
            }
        }
        tile_regs_commit();
        tile_regs_wait();
        cb_reserve_back(cb_mm_out, cur_w);
        for (uint32_t wi = 0u; wi < cur_w; ++wi) {
            pack_tile(wi, cb_mm_out);
        }
        cb_push_back(cb_mm_out, cur_w);
        tile_regs_release();

        if constexpr (has_res == 2u) {
            if (ni + cur_w < n_tiles) {
                last_w = 0u;
            }
        }

        if constexpr (has_res == 1u) {
            cb_wait_front(cb_tmp, cur_w);
            cb_wait_front(cb_res, cur_w);
            reconfig_data_format<SrcOrder::Regular>(cb_tmp, cb_res);
            add_init(cb_tmp, cb_res);
            tile_regs_acquire();
            for (uint32_t wi = 0u; wi < cur_w; ++wi) {
                add_tiles(cb_tmp, cb_res, wi, wi, wi);
            }
            tile_regs_commit();
            tile_regs_wait();
            cb_reserve_back(cb_out, cur_w);
            for (uint32_t wi = 0u; wi < cur_w; ++wi) {
                pack_tile(wi, cb_out);
            }
            cb_push_back(cb_out, cur_w);
            tile_regs_release();
            cb_pop_front(cb_tmp, cur_w);
            cb_pop_front(cb_res, cur_w);
            if (ni + cur_w < n_tiles) {
                reconfig_data_format<SrcOrder::Reverse>(cb_in0, cb_in1);
                last_w = 0u;
            }
        }
    }

    if (cache_a) {
        cb_pop_front(cb_in0, kt);
    }
}
