#include <cstdint>
#include "api/compute/compute_kernel_api.h"
#include "api/compute/matmul.h"
#include "api/compute/pack.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "../bh_replay_mm.hpp"

#ifdef TRISC_UNPACK
namespace pf_ws_rflow {

constexpr uint32_t w_base = THCON_SEC0_REG3_Base_address_ADDR32;
constexpr uint32_t x_base = THCON_SEC1_REG3_Base_address_ADDR32;
uint32_t next_x = 0u;
uint32_t last_w = 0u;
uint32_t step_x = 0u;
uint32_t step_w = 0u;
uint32_t cur_cols = 0u;
uint32_t cur_k = 0u;

inline void init(uint32_t cb_x, uint32_t cb_w, uint32_t columns, uint32_t k_steps) {
    ckernel::unpacker::wait_for_idle();
    step_x = get_local_cb_interface(cb_x).fifo_page_size;
    step_w = get_local_cb_interface(cb_w).fifo_page_size;
    cur_cols = columns;
    cur_k = k_steps;
    next_x = 0u;
    last_w = 0u;
    const uint32_t weights = k_steps * columns;
    volatile uint32_t* cfg = get_cfg_pointer();
    cfg[SCRATCH_SEC0_val_ADDR32] = step_w;
    cfg[SCRATCH_SEC1_val_ADDR32] = step_x;
    cfg[SCRATCH_SEC2_val_ADDR32] = (0u - weights) * step_w;
    load_replay_buf(0, 7, [] {
        TTI_UNPACR(1, 0, 0, 0, 0, 1, 1, p_unpacr::RAREFYB_DISABLE, 0, 0, 0, 0, 1);
        TTI_CFGSHIFTMASK(1, 3, 31, 0, 1, x_base);
        TTI_UNPACR(0, 0, 0, 0, 0, 1, 1, p_unpacr::RAREFYB_DISABLE, 0, 0, 0, 0, 1);
        TTI_CFGSHIFTMASK(1, 3, 31, 0, 0, w_base);
        TTI_NOP;
        TTI_CFGSHIFTMASK(1, 3, 31, 0, 2, w_base);
        TTI_NOP;
    });
    ckernel_template run(k_steps, columns, TT_OP_REPLAY(2, 3, 0, 0));
    run.set_start_op(TT_OP_REPLAY(0, 2, 0, 0));
    run.program();
}

inline void drain() {
    while (semaphore_read(semaphore::UNPACK_SYNC)) {}
}

inline void row(uint32_t cb_x, uint32_t cb_w, uint32_t x_idx, uint32_t w_idx) {
    const auto& ax = get_local_cb_interface(cb_x);
    const auto& aw = get_local_cb_interface(cb_w);
    const uint32_t xb = ax.fifo_rd_ptr + x_idx * step_x;
    const uint32_t from = xb - 1u - ((xb < ax.fifo_limit) ? 0u : ax.fifo_size);
    const uint32_t wb = aw.fifo_rd_ptr + w_idx * step_w;
    const uint32_t weights_from = wb - 1u - ((wb < aw.fifo_limit) ? 0u : aw.fifo_size);
    const uint32_t w_span = cur_k * cur_cols * step_w;
    if (from == next_x && weights_from == last_w) {
        TTI_CFGSHIFTMASK(1, 3, 31, 0, 2, w_base);
        TTI_NOP;
    } else if (from == next_x && weights_from == last_w + w_span) {
    } else {
        volatile uint32_t* cfg = get_cfg_pointer();
        while (semaphore_read(semaphore::UNPACK_SYNC)) {}
        cfg[w_base] = weights_from;
        cfg[x_base] = from;
        TTI_STALLWAIT(p_stall::STALL_UNPACK, p_stall::TRISC_CFG);
    }
    while (semaphore_read(semaphore::UNPACK_SYNC) > 1u) {}
    semaphore_post(semaphore::UNPACK_SYNC);
    ckernel_template::run();
    t6_semaphore_get(semaphore::UNPACK_SYNC);
    next_x = from + cur_k * step_x;
    last_w = weights_from;
}

}
#endif

void kernel_main() {
    constexpr uint32_t blocks = get_compile_time_arg_val(0);
    constexpr uint32_t block = get_compile_time_arg_val(1);
    constexpr uint32_t rows = get_compile_time_arg_val(2);
    constexpr uint32_t columns = get_compile_time_arg_val(3);
    constexpr uint32_t turns = get_compile_time_arg_val(4);
    constexpr uint32_t passes = get_compile_time_arg_val(5);

    constexpr uint32_t piece = rows * block;
    constexpr uint32_t weights = block * columns;
    constexpr uint32_t out_tiles = rows * columns;

    constexpr tt::CBIndex cb_x = tt::CBIndex::c_0;
    constexpr tt::CBIndex cb_w = tt::CBIndex::c_1;
    constexpr tt::CBIndex cb_y = tt::CBIndex::c_16;

    if (blocks == 0u || turns == 0u || passes == 0u) {
        return;
    }

    compute_kernel_hw_startup<SrcOrder::Reverse>(cb_x, cb_w, cb_y);
    bh_replay_mm_init<false>(cb_x, cb_w, columns, block);
    UNPACK((pf_ws_rflow::init(cb_x, cb_w, columns, block)));

    for (uint32_t pass = 0u; pass < passes; ++pass) {
        for (uint32_t turn = 0u; turn < turns; ++turn) {
            const bool last = (turn + 1u == turns);
            tile_regs_acquire();
            for (uint32_t b = 0u; b < blocks; ++b) {
                const uint32_t at = last ? 0u : (b * weights);
                cb_wait_front(cb_x, piece);
                cb_wait_front(cb_w, at + weights);
                for (uint32_t r = 0u; r < rows; ++r) {
                    UNPACK((pf_ws_rflow::row(cb_x, cb_w, r * block, at)));
                    bh_replay_mm_math(r * columns, columns, block);
                }
                UNPACK((pf_ws_rflow::drain()));
                cb_pop_front(cb_x, piece);
                if (last) {
                    cb_pop_front(cb_w, weights);
                }
            }
            tile_regs_commit();
            cb_reserve_back(cb_y, out_tiles);
            tile_regs_wait();
            for (uint32_t t = 0u; t < out_tiles; ++t) {
                pack_tile(t, cb_y);
            }
            tile_regs_release();
            cb_push_back(cb_y, out_tiles);
        }
    }
}
