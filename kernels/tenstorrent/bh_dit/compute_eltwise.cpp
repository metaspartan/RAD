#include <cstdint>
#include "api/compute/compute_kernel_api.h"
#include "api/compute/tile_move_copy.h"
#include "api/compute/eltwise_binary.h"
#include "api/compute/eltwise_unary/activations.h"
#include "api/compute/eltwise_unary/gelu.h"
#include "api/compute/compute_kernel_hw_startup.h"

void kernel_main() {
    uint32_t core_id = get_arg_val<uint32_t>(0);
    uint32_t n_cores = get_arg_val<uint32_t>(1);

    uint32_t inner_dim = get_common_arg_val<uint32_t>(0);
    uint32_t seq_len = get_common_arg_val<uint32_t>(1);
    uint32_t op_mode = get_common_arg_val<uint32_t>(2);

    constexpr tt::CBIndex cb_in0 = tt::CBIndex::c_0;
    constexpr tt::CBIndex cb_in1 = tt::CBIndex::c_1;
    constexpr tt::CBIndex cb_out = tt::CBIndex::c_16;
    constexpr tt::CBIndex cb_tmp = tt::CBIndex::c_24;

    if (inner_dim == 0u || seq_len == 0u) {
        return;
    }

    uint32_t total_tiles = 0u;
    if (op_mode == 0u) {
        uint32_t mt = (seq_len + 31u) >> 5;
        uint32_t nt = (inner_dim + 31u) >> 5;
        total_tiles = mt * nt;
    } else {
        total_tiles = (inner_dim * seq_len + 1023u) >> 10;
    }

    uint32_t base = total_tiles / n_cores;
    uint32_t rem = total_tiles % n_cores;
    uint32_t wn = base + ((core_id < rem) ? 1u : 0u);
    if (wn == 0u) {
        return;
    }

    compute_kernel_hw_startup<SrcOrder::Reverse>(cb_in0, cb_in1, cb_out);

    for (uint32_t i = 0u; i < wn; ++i) {
        if (op_mode == 0u || op_mode == 2u) {
            cb_wait_front(cb_in0, 1);
            copy_init(cb_in0);
            tile_regs_acquire();
            copy_tile(cb_in0, 0, 0);
            silu_tile_init();
            silu_tile(0);
            tile_regs_commit();
            tile_regs_wait();
            cb_pop_front(cb_in0, 1);
            cb_reserve_back(cb_tmp, 1);
            pack_tile(0, cb_tmp);
            cb_push_back(cb_tmp, 1);
            tile_regs_release();

            cb_wait_front(cb_tmp, 1);
            cb_wait_front(cb_in1, 1);
            mul_init(cb_tmp, cb_in1);
            tile_regs_acquire();
            mul_tiles(cb_tmp, cb_in1, 0, 0, 0);
            tile_regs_commit();
            tile_regs_wait();
            cb_pop_front(cb_tmp, 1);
            cb_pop_front(cb_in1, 1);
            cb_reserve_back(cb_out, 1);
            pack_tile(0, cb_out);
            cb_push_back(cb_out, 1);
            tile_regs_release();
        } else if (op_mode == 3u) {
            cb_wait_front(cb_in0, 1);
            copy_init(cb_in0);
            tile_regs_acquire();
            copy_tile(cb_in0, 0, 0);
            gelu_tile_init();
            gelu_tile(0);
            tile_regs_commit();
            tile_regs_wait();
            cb_pop_front(cb_in0, 1);
            cb_reserve_back(cb_tmp, 1);
            pack_tile(0, cb_tmp);
            cb_push_back(cb_tmp, 1);
            tile_regs_release();

            cb_wait_front(cb_tmp, 1);
            cb_wait_front(cb_in1, 1);
            mul_init(cb_tmp, cb_in1);
            tile_regs_acquire();
            mul_tiles(cb_tmp, cb_in1, 0, 0, 0);
            tile_regs_commit();
            tile_regs_wait();
            cb_pop_front(cb_tmp, 1);
            cb_pop_front(cb_in1, 1);
            cb_reserve_back(cb_out, 1);
            pack_tile(0, cb_out);
            cb_push_back(cb_out, 1);
            tile_regs_release();
        } else if (op_mode == 1u) {
            cb_wait_front(cb_in0, 1);
            copy_init(cb_in0);
            tile_regs_acquire();
            copy_tile(cb_in0, 0, 0);
            silu_tile_init();
            silu_tile(0);
            tile_regs_commit();
            tile_regs_wait();
            cb_pop_front(cb_in0, 1);
            cb_reserve_back(cb_out, 1);
            pack_tile(0, cb_out);
            cb_push_back(cb_out, 1);
            tile_regs_release();
        } else if (op_mode == 4u) {
            cb_wait_front(cb_in0, 1);
            copy_init(cb_in0);
            tile_regs_acquire();
            copy_tile(cb_in0, 0, 0);
            gelu_tile_init();
            gelu_tile(0);
            tile_regs_commit();
            tile_regs_wait();
            cb_pop_front(cb_in0, 1);
            cb_reserve_back(cb_out, 1);
            pack_tile(0, cb_out);
            cb_push_back(cb_out, 1);
            tile_regs_release();
        } else {
            cb_wait_front(cb_in0, 1);
            copy_init(cb_in0);
            tile_regs_acquire();
            copy_tile(cb_in0, 0, 0);
            tanh_tile_init();
            tanh_tile(0);
            tile_regs_commit();
            tile_regs_wait();
            cb_pop_front(cb_in0, 1);
            cb_reserve_back(cb_out, 1);
            pack_tile(0, cb_out);
            cb_push_back(cb_out, 1);
            tile_regs_release();
        }
    }
}
