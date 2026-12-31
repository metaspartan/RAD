#include <cstdint>
#include "api/compute/compute_kernel_api.h"
#include "api/compute/tile_move_copy.h"
#include "api/compute/matmul.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/eltwise_unary/activations.h"
#include "api/compute/eltwise_unary/binop_with_scalar.h"

void kernel_main() {
    uint32_t m_count = get_arg_val<uint32_t>(0);
    uint32_t n_count = get_arg_val<uint32_t>(1);
    uint32_t n_iters = get_arg_val<uint32_t>(2);
    uint32_t kt = get_arg_val<uint32_t>(3);
    uint32_t mh = get_arg_val<uint32_t>(4);
    uint32_t sub_w = get_arg_val<uint32_t>(5);
    uint32_t block_k = get_arg_val<uint32_t>(6);

    constexpr uint32_t cache_flags = get_compile_time_arg_val(0);
    constexpr uint32_t cache_a = cache_flags & 1u;
    constexpr uint32_t cache_b = (cache_flags >> 1) & 1u;
    constexpr uint32_t hc_act_mode = get_compile_time_arg_val(1);

    uint32_t n_start = 0u;
    if constexpr (hc_act_mode != 0u) {
        n_start = get_arg_val<uint32_t>(7);
    }

    constexpr tt::CBIndex cb_in0 = tt::CBIndex::c_0;
    constexpr tt::CBIndex cb_in1 = tt::CBIndex::c_1;
    constexpr tt::CBIndex cb_out = tt::CBIndex::c_16;

    if (m_count == 0u || n_iters == 0u || kt == 0u) {
        return;
    }

    const uint32_t a_blk = mh * block_k;
    const uint32_t a_full = mh * kt;
    const uint32_t b_blk = block_k * sub_w;
    const uint32_t b_all = kt * n_count;
    const uint32_t c_blk = mh * sub_w;
    const uint32_t n_blocks = (n_count + sub_w - 1u) / sub_w;
    const uint32_t a_stride = (cache_a != 0u) ? kt : block_k;

    compute_kernel_hw_startup<SrcOrder::Reverse>(cb_in0, cb_in1, cb_out);
    uint32_t last_m = 0u;
    uint32_t last_w = 0u;

    if constexpr (cache_b != 0u) {
        if (b_all > 0u) {
            cb_wait_front(cb_in1, b_all);
        }
    }

    for (uint32_t m0 = 0u; m0 < m_count; m0 += mh) {
        uint32_t cur_m = (m0 + mh <= m_count) ? mh : (m_count - m0);
        if constexpr (cache_a != 0u) {
            cb_wait_front(cb_in0, a_full);
        }
        for (uint32_t nb = 0u; nb < n_iters; ++nb) {
            if (nb >= n_blocks) {
                if constexpr (cache_a == 0u) {
                    for (uint32_t k0 = 0u; k0 < kt; k0 += block_k) {
                        cb_wait_front(cb_in0, a_blk);
                        cb_pop_front(cb_in0, a_blk);
                    }
                }
                continue;
            }
            uint32_t n0 = nb * sub_w;
            uint32_t cur_w = (n0 + sub_w <= n_count) ? sub_w : (n_count - n0);
            uint32_t b_nb_base = nb * kt * sub_w;
            if (cur_m != last_m || cur_w != last_w) {
                matmul_block_init(cb_in0, cb_in1, false, cur_w, cur_m, a_stride);
                last_m = cur_m;
                last_w = cur_w;
            }
            tile_regs_acquire();
            for (uint32_t k0 = 0u; k0 < kt; k0 += block_k) {
                uint32_t cur_k = (k0 + block_k <= kt) ? block_k : (kt - k0);
                if constexpr (cache_a == 0u) {
                    cb_wait_front(cb_in0, a_blk);
                }
                if constexpr (cache_b == 0u) {
                    cb_wait_front(cb_in1, b_blk);
                }
                for (uint32_t ki = 0u; ki < cur_k; ++ki) {
                    uint32_t a_idx = (cache_a != 0u) ? (k0 + ki) : ki;
                    uint32_t b_idx = (cache_b != 0u) ? (b_nb_base + (k0 + ki) * cur_w) : (ki * cur_w);
                    matmul_block(cb_in0, cb_in1, a_idx, b_idx, 0u, false, cur_w, cur_m, a_stride);
                }
                if constexpr (cache_a == 0u) {
                    cb_pop_front(cb_in0, a_blk);
                }
                if constexpr (cache_b == 0u) {
                    cb_pop_front(cb_in1, b_blk);
                }
            }
            if constexpr (hc_act_mode != 0u) {
                uint32_t out_cnt = cur_m * cur_w;
                binop_with_scalar_tile_init();
                for (uint32_t di = 0u; di < out_cnt; ++di) {
                    mul_unary_tile(di, 0x3E800000u);
                }
                if (n_start + n0 < 8u) {
                    silu_tile_init();
                    for (uint32_t di = 0u; di < out_cnt; ++di) {
                        silu_tile(di);
                    }
                } else {
                    sigmoid_tile_init();
                    for (uint32_t di = 0u; di < out_cnt; ++di) {
                        sigmoid_tile(di);
                    }
                    binop_with_scalar_tile_init();
                    for (uint32_t di = 0u; di < out_cnt; ++di) {
                        mul_unary_tile(di, 0x40000000u);
                    }
                }
                last_w = 0u;
            }
            tile_regs_commit();
            tile_regs_wait();
            cb_reserve_back(cb_out, c_blk);
            uint32_t out_cnt = cur_m * cur_w;
            for (uint32_t di = 0u; di < out_cnt; ++di) {
                pack_tile(di, cb_out);
            }
            cb_push_back(cb_out, c_blk);
            tile_regs_release();
        }
        if constexpr (cache_a != 0u) {
            cb_pop_front(cb_in0, a_full);
        }
    }
    if constexpr (cache_b != 0u) {
        if (b_all > 0u) {
            cb_pop_front(cb_in1, b_all);
        }
    }
}
