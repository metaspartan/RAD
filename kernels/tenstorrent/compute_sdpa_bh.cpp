#include <cstdint>
#include "compute_kernel_api/matmul.h"
#include "compute_kernel_api/eltwise_unary/exp.h"
#include "compute_kernel_api/eltwise_unary/recip.h"
#include "compute_kernel_api/reduce.h"
#include "compute_kernel_api/tile_move_copy.h"

namespace NAMESPACE {
void MAIN {
    uint32_t q_tiles = get_compile_time_arg_val(0);
    uint32_t k_tiles = get_compile_time_arg_val(1);
    uint32_t d_tiles = get_compile_time_arg_val(2);

    constexpr uint32_t cb_q = tt::CBIndex::c_0;
    constexpr uint32_t cb_k = tt::CBIndex::c_1;
    constexpr uint32_t cb_v = tt::CBIndex::c_2;
    constexpr uint32_t cb_scale = tt::CBIndex::c_3;
    constexpr uint32_t cb_qk = tt::CBIndex::c_24;
    constexpr uint32_t cb_p = tt::CBIndex::c_25;
    constexpr uint32_t cb_out = tt::CBIndex::c_16;

    mm_init(cb_q, cb_k, cb_qk);
    exp_tile_init();
    recip_tile_init();

    for (uint32_t qt = 0; qt < q_tiles; ++qt) {
        cb_wait_front(cb_q, d_tiles);
        for (uint32_t kt = 0; kt < k_tiles; ++kt) {
            cb_wait_front(cb_k, d_tiles);
            tile_regs_acquire();
            for (uint32_t dt = 0; dt < d_tiles; ++dt) {
                matmul_tiles(cb_q, cb_k, dt, dt, 0, true);
            }
            exp_tile(0);
            tile_regs_commit();
            tile_regs_wait();
            cb_reserve_back(cb_p, 1);
            pack_tile(0, cb_p);
            cb_push_back(cb_p, 1);
            tile_regs_release();
            cb_pop_front(cb_k, d_tiles);
        }
        for (uint32_t dt = 0; dt < d_tiles; ++dt) {
            tile_regs_acquire();
            for (uint32_t kt = 0; kt < k_tiles; ++kt) {
                cb_wait_front(cb_p, 1);
                cb_wait_front(cb_v, 1);
                matmul_tiles(cb_p, cb_v, 0, 0, 0, false);
                cb_pop_front(cb_p, 1);
                cb_pop_front(cb_v, 1);
            }
            tile_regs_commit();
            tile_regs_wait();
            cb_reserve_back(cb_out, 1);
            pack_tile(0, cb_out);
            cb_push_back(cb_out, 1);
            tile_regs_release();
        }
        cb_pop_front(cb_q, d_tiles);
    }
}
}
