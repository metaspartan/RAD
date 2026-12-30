#include <cstdint>
#include "api/dataflow/dataflow_api.h"

void kernel_main() {
    uint32_t src0_addr = get_arg_val<uint32_t>(0);
    uint32_t src1_addr = get_arg_val<uint32_t>(1);
    uint32_t mt = get_arg_val<uint32_t>(2);
    uint32_t kt = get_arg_val<uint32_t>(3);
    uint32_t nt = get_arg_val<uint32_t>(4);
    uint32_t start_tile = get_arg_val<uint32_t>(5);
    uint32_t num_tiles = get_arg_val<uint32_t>(6);
    uint32_t b_tile_offset = get_arg_val<uint32_t>(7);
    uint32_t nt_stride = get_arg_val<uint32_t>(8);

    constexpr uint32_t cb_in0 = tt::CBIndex::c_0;
    constexpr uint32_t cb_in1 = tt::CBIndex::c_1;

    constexpr auto s0_args = TensorAccessorArgs<0>();
    const auto s0 = TensorAccessor(s0_args, src0_addr);
    constexpr auto s1_args = TensorAccessorArgs<s0_args.next_compile_time_args_offset()>();
    const auto s1 = TensorAccessor(s1_args, src1_addr);

    uint32_t end_tile = start_tile + num_tiles;
    for (uint32_t tile_id = start_tile; tile_id < end_tile; ++tile_id) {
        uint32_t m = tile_id / nt;
        uint32_t n = tile_id % nt;
        if (m >= mt) break;
        for (uint32_t k = 0; k < kt; ++k) {
            cb_reserve_back(cb_in0, 1);
            cb_reserve_back(cb_in1, 1);
            uint32_t l1_a = get_write_ptr(cb_in0);
            uint32_t l1_b = get_write_ptr(cb_in1);
            noc_async_read_page(m * kt + k, s0, l1_a);
            noc_async_read_page(b_tile_offset + k * nt_stride + n, s1, l1_b);
            noc_async_read_barrier();
            cb_push_back(cb_in0, 1);
            cb_push_back(cb_in1, 1);
        }
    }
}
