#include <cstdint>
#include "api/dataflow/dataflow_api.h"

void kernel_main() {
    uint32_t a_addr = get_arg_val<uint32_t>(0);
    uint32_t b0_addr = get_arg_val<uint32_t>(1);
    uint32_t b1_addr = get_arg_val<uint32_t>(2);
    uint32_t kt = get_arg_val<uint32_t>(3);
    uint32_t nt = get_arg_val<uint32_t>(4);
    uint32_t topk = get_arg_val<uint32_t>(5);
    uint32_t start_tile = get_arg_val<uint32_t>(6);
    uint32_t num_tiles = get_arg_val<uint32_t>(7);
    uint32_t mode = get_arg_val<uint32_t>(8);

    constexpr uint32_t cb_in0 = tt::CBIndex::c_0;
    constexpr uint32_t cb_in1 = tt::CBIndex::c_1;

    constexpr auto a_args = TensorAccessorArgs<0>();
    const auto sa = TensorAccessor(a_args, a_addr);
    constexpr auto b0_args = TensorAccessorArgs<a_args.next_compile_time_args_offset()>();
    const auto sb0 = TensorAccessor(b0_args, b0_addr);
    constexpr auto b1_args = TensorAccessorArgs<b0_args.next_compile_time_args_offset()>();
    const auto sb1 = TensorAccessor(b1_args, b1_addr);

    uint32_t tiles_per_exp = kt * nt;
    uint32_t half_tiles = topk * nt;
    uint32_t end_tile = start_tile + num_tiles;

    for (uint32_t tile_id = start_tile; tile_id < end_tile; ++tile_id) {
        if (mode == 0) {
            bool is_up = tile_id >= half_tiles;
            uint32_t rem = is_up ? (tile_id - half_tiles) : tile_id;
            uint32_t slot = rem / nt;
            uint32_t n = rem % nt;
            uint32_t exp_id = get_arg_val<uint32_t>(9 + slot);
            uint32_t b_base = exp_id * tiles_per_exp;
            for (uint32_t k = 0; k < kt; ++k) {
                cb_reserve_back(cb_in0, 1);
                cb_reserve_back(cb_in1, 1);
                uint32_t l1_a = get_write_ptr(cb_in0);
                uint32_t l1_b = get_write_ptr(cb_in1);
                noc_async_read_page(k, sa, l1_a);
                if (is_up) {
                    noc_async_read_page(b_base + k * nt + n, sb1, l1_b);
                } else {
                    noc_async_read_page(b_base + k * nt + n, sb0, l1_b);
                }
                noc_async_read_barrier();
                cb_push_back(cb_in0, 1);
                cb_push_back(cb_in1, 1);
            }
        } else {
            uint32_t slot = tile_id / nt;
            uint32_t n = tile_id % nt;
            uint32_t exp_id = get_arg_val<uint32_t>(9 + slot);
            uint32_t a_base = slot * kt;
            uint32_t b_base = exp_id * tiles_per_exp;
            for (uint32_t k = 0; k < kt; ++k) {
                cb_reserve_back(cb_in0, 1);
                cb_reserve_back(cb_in1, 1);
                uint32_t l1_a = get_write_ptr(cb_in0);
                uint32_t l1_b = get_write_ptr(cb_in1);
                noc_async_read_page(a_base + k, sa, l1_a);
                noc_async_read_page(b_base + k * nt + n, sb0, l1_b);
                noc_async_read_barrier();
                cb_push_back(cb_in0, 1);
                cb_push_back(cb_in1, 1);
            }
        }
    }
}
