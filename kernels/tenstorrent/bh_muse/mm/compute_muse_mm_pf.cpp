#include <cstdint>
#include "api/compute/compute_kernel_api.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/common.h"
#include "api/compute/cb_api.h"
#include "api/compute/matmul.h"
#include "api/compute/pack.h"
#include "api/compute/silu_glu.h"
#include "../../bh_qwen4/bh_replay_mm.hpp"

void kernel_main() {
    constexpr uint32_t ACT_MODE = get_compile_time_arg_val(0);
    constexpr uint32_t M_STEP = get_compile_time_arg_val(1);
    constexpr uint32_t N_GROUPS = get_compile_time_arg_val(2);

    const uint32_t mt_pk = get_common_arg_val<uint32_t>(0);
    const uint32_t mt_total = mt_pk & 0xFFFFu;
    const uint32_t m_split = mt_pk >> 16;
    const uint32_t kt = get_common_arg_val<uint32_t>(1);
    const uint32_t sub_w = get_common_arg_val<uint32_t>(2);
    const uint32_t block_k = get_common_arg_val<uint32_t>(3);
    const uint32_t geom_pk = get_common_arg_val<uint32_t>(4);
    const uint32_t origin_x = geom_pk & 0xFFu;
    const uint32_t origin_y = (geom_pk >> 8) & 0xFFu;
    const uint32_t rect_w = (geom_pk >> 16) & 0xFFu;
    const uint32_t half_h = geom_pk >> 24;
    const uint32_t ly = get_absolute_logical_y();
    const uint32_t grp_id = (N_GROUPS > 1u && (ly - origin_y) >= half_h) ? 1u : 0u;
    const uint32_t core_idx = ((ly - origin_y) - grp_id * half_h) * rect_w + (get_absolute_logical_x() - origin_x);
    const uint32_t m_cnt = (N_GROUPS > 1u) ? ((grp_id == 0u) ? m_split : (mt_total - m_split)) : mt_total;
    const uint32_t nt_pk = get_common_arg_val<uint32_t>(5u + (core_idx >> 1));
    const uint32_t n_tiles = (nt_pk >> ((core_idx & 1u) << 4)) & 0xFFFFu;

    if (n_tiles == 0u || kt == 0u || m_cnt == 0u) {
        return;
    }

    constexpr tt::CBIndex cb_in0 = tt::CBIndex::c_0;
    constexpr tt::CBIndex cb_w = tt::CBIndex::c_1;
    constexpr tt::CBIndex cb_out = tt::CBIndex::c_16;
    const uint32_t a_slot_tiles = M_STEP * block_k;
    const uint32_t w_slot_tiles = kt * sub_w;

    compute_kernel_hw_startup<SrcOrder::Reverse>(cb_in0, cb_w, cb_out);

    uint32_t last_w = 0u;
    uint32_t last_k = 0u;

    for (uint32_t ni = 0u; ni < n_tiles; ni += sub_w) {
        uint32_t cur_w = (ni + sub_w <= n_tiles) ? sub_w : (n_tiles - ni);
        cb_wait_front(cb_w, w_slot_tiles);

        for (uint32_t m0 = 0u; m0 < m_cnt; m0 += M_STEP) {
            uint32_t cur_m = (m0 + M_STEP <= m_cnt) ? M_STEP : (m_cnt - m0);
            tile_regs_acquire();
            for (uint32_t k0 = 0u; k0 < kt; k0 += block_k) {
                uint32_t cur_k = (k0 + block_k <= kt) ? block_k : (kt - k0);
                if (cur_w != last_w || cur_k != last_k) {
                    bh_replay_mm_init<false>(cb_in0, cb_w, cur_w, cur_k);
                    UNPACK((bh_rflow::init(cb_in0, cb_w, cur_w, cur_k)));
                    last_w = cur_w;
                    last_k = cur_k;
                }
                cb_wait_front(cb_in0, a_slot_tiles);
                for (uint32_t rm = 0u; rm < cur_m; ++rm) {
                    UNPACK((bh_rflow::row(cb_in0, cb_w, rm * cur_k, k0 * cur_w)));
                    bh_replay_mm_math(rm * cur_w, cur_w, cur_k);
                }
                UNPACK(do { while (semaphore_read(semaphore::UNPACK_SYNC)) {} } while (0));
                cb_pop_front(cb_in0, a_slot_tiles);
            }
            if constexpr (ACT_MODE == 2u) {
                const uint32_t out_slot = M_STEP * 2u;
                silu_glu_tile_init();
                silu_glu_tile(0u, 2u, 0u);
                silu_glu_tile(1u, 3u, 1u);
                if constexpr (M_STEP >= 2u) {
                    if (cur_m >= 2u) {
                        silu_glu_tile(4u, 6u, 4u);
                        silu_glu_tile(5u, 7u, 5u);
                    }
                }
                UNPACK((bh_rflow::reset()));
                last_w = 0u;
                last_k = 0u;
                tile_regs_commit();
                cb_reserve_back(cb_out, out_slot);
                tile_regs_wait();
                pack_tile(0u, cb_out);
                pack_tile(1u, cb_out);
                uint32_t packed = 2u;
                if constexpr (M_STEP >= 2u) {
                    if (cur_m >= 2u) {
                        pack_tile(4u, cb_out);
                        pack_tile(5u, cb_out);
                        packed = 4u;
                    }
                }
                for (uint32_t t = packed; t < out_slot; ++t) {
                    pack_tile(0u, cb_out);
                }
                tile_regs_release();
                cb_push_back(cb_out, out_slot);
            } else {
                const uint32_t out_slot = M_STEP * sub_w;
                const uint32_t cnt = cur_m * cur_w;
                tile_regs_commit();
                cb_reserve_back(cb_out, out_slot);
                tile_regs_wait();
                for (uint32_t t = 0u; t < cnt; ++t) {
                    pack_tile(t, cb_out);
                }
                for (uint32_t t = cnt; t < out_slot; ++t) {
                    pack_tile(0u, cb_out);
                }
                tile_regs_release();
                cb_push_back(cb_out, out_slot);
            }
        }
        UNPACK(do { while (semaphore_read(semaphore::UNPACK_SYNC)) {} } while (0));
        UNPACK((bh_rflow::reset()));
        last_w = 0u;
        last_k = 0u;
        cb_pop_front(cb_w, w_slot_tiles);
    }
}
