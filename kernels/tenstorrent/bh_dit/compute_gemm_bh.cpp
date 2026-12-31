#include <cstdint>
#include "api/compute/compute_kernel_api.h"
#include "api/compute/tile_move_copy.h"
#include "api/compute/matmul.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/eltwise_unary/sfpu_split_includes.h"

void kernel_main() {
    uint32_t cx = get_arg_val<uint32_t>(0);
    uint32_t cy = get_arg_val<uint32_t>(1);
    uint32_t gx = get_arg_val<uint32_t>(2);
    uint32_t gy = get_arg_val<uint32_t>(3);

    uint32_t m_rows = get_common_arg_val<uint32_t>(0);
    uint32_t k_cols = get_common_arg_val<uint32_t>(1);
    uint32_t n_cols = get_common_arg_val<uint32_t>(2);

    constexpr uint32_t mh = get_compile_time_arg_val(0);
    constexpr uint32_t sub_w = get_compile_time_arg_val(1);
    constexpr uint32_t block_k = get_compile_time_arg_val(2);
    constexpr uint32_t fuse_silu = get_compile_time_arg_val(3);

    constexpr tt::CBIndex cb_in0 = tt::CBIndex::c_0;
    constexpr tt::CBIndex cb_in1 = tt::CBIndex::c_1;
    constexpr tt::CBIndex cb_out = tt::CBIndex::c_16;

    if (m_rows == 0u || k_cols == 0u || n_cols == 0u) {
        return;
    }

    const uint32_t mt = (m_rows + 31u) >> 5;
    const uint32_t kt = (k_cols + 31u) >> 5;
    const uint32_t nt = (n_cols + 31u) >> 5;

    const uint32_t total_m_blks = (mt + mh - 1u) / mh;
    const uint32_t total_n_blks = (nt + sub_w - 1u) / sub_w;
    const uint32_t max_m_blks = (total_m_blks + gy - 1u) / gy;
    const uint32_t max_n_blks = (total_n_blks + gx - 1u) / gx;

    const uint32_t base_m = total_m_blks / gy;
    const uint32_t rem_m = total_m_blks % gy;
    const uint32_t m_blk_cnt = base_m + ((cy < rem_m) ? 1u : 0u);

    const uint32_t base_n = total_n_blks / gx;
    const uint32_t rem_n = total_n_blks % gx;
    const uint32_t n_blk_cnt = base_n + ((cx < rem_n) ? 1u : 0u);

    const uint32_t a_blk = mh * block_k;
    const uint32_t b_blk = block_k * sub_w;
    const uint32_t c_blk = mh * sub_w;

    compute_kernel_hw_startup<SrcOrder::Reverse>(cb_in0, cb_in1, cb_out);
    matmul_block_init(cb_in0, cb_in1, false, sub_w, mh, block_k);
    if constexpr (fuse_silu != 0u) {
        silu_tile_init();
    }

    for (uint32_t mi = 0u; mi < max_m_blks; ++mi) {
        bool active_m = (mi < m_blk_cnt);
        for (uint32_t ni = 0u; ni < max_n_blks; ++ni) {
            bool active_n = (ni < n_blk_cnt);
            if (!active_m || !active_n) {
                for (uint32_t k0 = 0u; k0 < kt; k0 += block_k) {
                    cb_wait_front(cb_in0, a_blk);
                    cb_wait_front(cb_in1, b_blk);
                    cb_pop_front(cb_in0, a_blk);
                    cb_pop_front(cb_in1, b_blk);
                }
                continue;
            }
            tile_regs_acquire();
            for (uint32_t k0 = 0u; k0 < kt; k0 += block_k) {
                uint32_t cur_k = (k0 + block_k <= kt) ? block_k : (kt - k0);
                cb_wait_front(cb_in0, a_blk);
                cb_wait_front(cb_in1, b_blk);
                for (uint32_t ki = 0u; ki < cur_k; ++ki) {
                    matmul_block(cb_in0, cb_in1, ki, ki * sub_w, 0u, false, sub_w, mh, block_k);
                }
                cb_pop_front(cb_in0, a_blk);
                cb_pop_front(cb_in1, b_blk);
            }
            if constexpr (fuse_silu != 0u) {
                for (uint32_t di = 0u; di < c_blk; ++di) {
                    silu_tile(di);
                }
                matmul_block_init(cb_in0, cb_in1, false, sub_w, mh, block_k);
            }
            tile_regs_commit();
            tile_regs_wait();
            cb_reserve_back(cb_out, c_blk);
            for (uint32_t di = 0u; di < c_blk; ++di) {
                pack_tile(di, cb_out);
            }
            cb_push_back(cb_out, c_blk);
            tile_regs_release();
        }
    }
}
