#include <cstdint>
#include "api/dataflow/dataflow_api.h"

void kernel_main() {
    constexpr auto s_a_args = TensorAccessorArgs<0>();
    constexpr auto s_b_args = TensorAccessorArgs<s_a_args.next_compile_time_args_offset()>();

    const uint32_t a_addr = get_arg_val<uint32_t>(0);
    const uint32_t b_addr = get_arg_val<uint32_t>(1);
    const uint32_t a_off = get_arg_val<uint32_t>(2);
    const uint32_t b_off = get_arg_val<uint32_t>(3);
    const uint32_t n_tiles = get_arg_val<uint32_t>(4);

    if (n_tiles == 0u) {
        return;
    }

    const auto s_a = TensorAccessor(s_a_args, a_addr);
    const auto s_b = TensorAccessor(s_b_args, b_addr);

    constexpr tt::CBIndex cb_a = tt::CBIndex::c_0;
    constexpr tt::CBIndex cb_b = tt::CBIndex::c_1;

    for (uint32_t i = 0u; i < n_tiles; ++i) {
        cb_reserve_back(cb_a, 1u);
        cb_reserve_back(cb_b, 1u);
        noc_async_read_page(a_off + i, s_a, get_write_ptr(cb_a));
        noc_async_read_page(b_off + i, s_b, get_write_ptr(cb_b));
        noc_async_read_barrier();
        cb_push_back(cb_a, 1u);
        cb_push_back(cb_b, 1u);
    }
}
