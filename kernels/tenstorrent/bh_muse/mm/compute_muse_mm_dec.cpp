#include <cstdint>
#include "api/compute/compute_kernel_api.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/common.h"
#include "api/compute/cb_api.h"
#include "api/compute/matmul.h"
#include "api/compute/pack.h"
#include "api/compute/silu_glu.h"

void kernel_main() {
    constexpr uint32_t ACT_MODE = get_compile_time_arg_val(0);
    constexpr uint32_t CACHE_A = get_compile_time_arg_val(1);

    const uint32_t kt = get_common_arg_val<uint32_t>(0);
    const uint32_t sub_w = get_common_arg_val<uint32_t>(1);
    const uint32_t block_k = get_common_arg_val<uint32_t>(2);
    const uint32_t geom_pk = get_common_arg_val<uint32_t>(3);
    const uint32_t origin_x = geom_pk & 0xFFu;
    const uint32_t origin_y = (geom_pk >> 8) & 0xFFu;
    const uint32_t rect_w = (geom_pk >> 16) & 0xFFu;
    const uint32_t core_idx = (get_absolute_logical_y() - origin_y) * rect_w + (get_absolute_logical_x() - origin_x);
    const uint32_t nt_pk = get_common_arg_val<uint32_t>(4u + (core_idx >> 1));
    const uint32_t n_tiles = (nt_pk >> ((core_idx & 1u) << 4)) & 0xFFFFu;

    if (n_tiles == 0u || kt == 0u) {
        return;
    }

    constexpr tt::CBIndex cb_in0 = tt::CBIndex::c_0;
    constexpr tt::CBIndex cb_w0 = tt::CBIndex::c_1;
    constexpr tt::CBIndex cb_w1 = tt::CBIndex::c_2;
    constexpr tt::CBIndex cb_out = tt::CBIndex::c_16;

    compute_kernel_hw_startup<SrcOrder::Reverse>(cb_in0, cb_w0, cb_out);

    const uint32_t slot_tiles = block_k * sub_w;
    if constexpr (CACHE_A != 0u) {
        cb_wait_front(cb_in0, kt);
    }

    uint32_t last_w = 0u;
    for (uint32_t ni = 0u; ni < n_tiles; ni += sub_w) {
        uint32_t cur_w = (ni + sub_w <= n_tiles) ? sub_w : (n_tiles - ni);
        if (cur_w != last_w) {
            UNPACK((llk_unpack_AB_matmul_init(cb_in0, cb_w0, 0u, cur_w)));
            MATH((llk_math_matmul_init<MATH_FIDELITY, 0>(cb_in0, cb_w0, 0u, cur_w)));
            last_w = cur_w;
        }
        tile_regs_acquire();
        uint32_t kc = 0u;
        for (uint32_t k0 = 0u; k0 < kt; k0 += block_k, ++kc) {
            uint32_t cur_k = (k0 + block_k <= kt) ? block_k : (kt - k0);
            tt::CBIndex wcb = ((kc & 1u) == 0u) ? cb_w0 : cb_w1;
            if constexpr (CACHE_A == 0u) {
                cb_wait_front(cb_in0, block_k);
                cb_wait_front(wcb, slot_tiles);
                UNPACK(({
                    for (uint32_t ki = 0u; ki < cur_k; ++ki) {
                        llk_unpack_AB_matmul(cb_in0, wcb, ki, ki * cur_w, cur_w, 1u, 1u);
                    }
                }));
                MATH((llk_math_matmul<MATH_FIDELITY, 0>(0u, cur_w, 1u, cur_k)));
                UNPACK((ckernel::unpacker::wait_for_idle()));
                cb_pop_front(cb_in0, block_k);
                cb_pop_front(wcb, slot_tiles);
            } else {
                cb_wait_front(wcb, slot_tiles);
                UNPACK(({
                    for (uint32_t ki = 0u; ki < cur_k; ++ki) {
                        llk_unpack_AB_matmul(cb_in0, wcb, k0 + ki, ki * cur_w, cur_w, 1u, 1u);
                    }
                }));
                MATH((llk_math_matmul<MATH_FIDELITY, 0>(0u, cur_w, 1u, cur_k)));
                UNPACK((ckernel::unpacker::wait_for_idle()));
                cb_pop_front(wcb, slot_tiles);
            }
        }
        if constexpr (ACT_MODE == 2u) {
            silu_glu_tile_init();
            silu_glu_tile(0u, 2u, 4u);
            silu_glu_tile(1u, 3u, 5u);
            last_w = 0u;
            tile_regs_commit();
            cb_reserve_back(cb_out, 2u);
            tile_regs_wait();
            pack_tile<true>(4u, cb_out, 0u);
            pack_tile<true>(5u, cb_out, 1u);
            tile_regs_release();
            cb_push_back(cb_out, 2u);
        } else {
            tile_regs_commit();
            cb_reserve_back(cb_out, sub_w);
            tile_regs_wait();
            for (uint32_t wi = 0u; wi < cur_w; ++wi) {
                pack_tile<true>(wi, cb_out, wi);
            }
            tile_regs_release();
            cb_push_back(cb_out, sub_w);
        }
    }

    if constexpr (CACHE_A != 0u) {
        UNPACK((ckernel::unpacker::wait_for_idle()));
        cb_pop_front(cb_in0, kt);
    }
}
