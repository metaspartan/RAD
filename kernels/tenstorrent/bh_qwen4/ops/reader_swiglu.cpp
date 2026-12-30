#include <cstdint>
#include "api/dataflow/dataflow_api.h"

void kernel_main() {
    uint32_t g_addr = get_arg_val<uint32_t>(0);
    uint32_t u_addr = get_arg_val<uint32_t>(1);
    uint32_t start_tile = get_arg_val<uint32_t>(2);
    uint32_t num_tiles = get_arg_val<uint32_t>(3);

    constexpr auto g_args = TensorAccessorArgs<0>();
    const auto g_acc = TensorAccessor(g_args, g_addr, 2048u);
    constexpr auto u_args = TensorAccessorArgs<g_args.next_compile_time_args_offset()>();
    const auto u_acc = TensorAccessor(u_args, u_addr, 2048u);

    constexpr tt::CBIndex cb_g = tt::CBIndex::c_0;
    constexpr tt::CBIndex cb_u = tt::CBIndex::c_1;

    uint32_t end_tile = start_tile + num_tiles;
    for (uint32_t i = start_tile; i < end_tile; ++i) {
        cb_reserve_back(cb_g, 1);
        cb_reserve_back(cb_u, 1);
        noc_async_read_page(i, g_acc, get_write_ptr(cb_g));
        noc_async_read_page(i, u_acc, get_write_ptr(cb_u));
        noc_async_read_barrier();
        cb_push_back(cb_g, 1);
        cb_push_back(cb_u, 1);
    }
}
