#pragma once
#include <cstdint>
#include "api/compute/compute_kernel_api.h"
#include "api/compute/matmul.h"

#ifdef TRISC_MATH
template <bool row_mop = true>
inline void bh_bfp_second_phase() {
    ckernel::addr_mod_t {
        .srca = {.incr = 0, .clr = 1, .cr = 1},
        .srcb = {.incr = 0, .clr = 1, .cr = 1},
        .dest = {.incr = 0, .clr = !row_mop, .cr = 1},
        .fidelity = {.incr = 2, .clr = 0},
    }.set(ckernel::ADDR_MOD_5);
}
#endif

#ifdef TRISC_UNPACK
namespace bh_rflow {
constexpr uint32_t w_base = THCON_SEC0_REG3_Base_address_ADDR32;
constexpr uint32_t x_base = THCON_SEC1_REG3_Base_address_ADDR32;
uint32_t next_x = 0u;
uint32_t last_w = 0u;
uint32_t step_x = 0u;
uint32_t step_w = 0u;
uint32_t cur_cols = 0u;
uint32_t cur_k = 0u;

inline void reset() {
    ckernel::unpacker::wait_for_idle();
    next_x = 0u;
    last_w = 0u;
    cur_cols = 0u;
    cur_k = 0u;
}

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
    while (semaphore_read(semaphore::UNPACK_SYNC) > 3u) {}
    semaphore_post(semaphore::UNPACK_SYNC);
    ckernel_template::run();
    t6_semaphore_get(semaphore::UNPACK_SYNC);
    next_x = from + cur_k * step_x;
    last_w = weights_from;
}
}
#endif

template <bool skip_bfp_lo = false>
ALWI void bh_replay_mm_init(uint32_t cb_x, uint32_t cb_w, uint32_t columns, uint32_t k_steps) {
    matmul_block_init<true>(cb_x, cb_w, 0u, columns, 1u, k_steps);
    if constexpr (skip_bfp_lo) {
        MATH((bh_bfp_second_phase<true>()));
    }
}

ALWI void bh_replay_mm_math(uint32_t dst_index, uint32_t columns, uint32_t k_steps) {
    MATH((llk_math_matmul<MATH_FIDELITY, 0, true>(dst_index, columns, 1u, k_steps)));
}
