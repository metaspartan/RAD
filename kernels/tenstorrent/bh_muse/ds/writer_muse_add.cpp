#include <cstdint>
#include "api/dataflow/dataflow_api.h"

void kernel_main() {
    constexpr auto s_o_args = TensorAccessorArgs<0>();

    const uint32_t o_addr = get_arg_val<uint32_t>(0);
    const uint32_t o_off = get_arg_val<uint32_t>(1);
    const uint32_t n_tiles = get_arg_val<uint32_t>(2);

    if (n_tiles == 0u) {
        return;
    }

    const auto s_o = TensorAccessor(s_o_args, o_addr);
    constexpr tt::CBIndex cb_out = tt::CBIndex::c_16;

    for (uint32_t i = 0u; i < n_tiles; ++i) {
        cb_wait_front(cb_out, 1u);
        noc_async_write_page(o_off + i, s_o, get_read_ptr(cb_out));
        noc_async_writes_flushed();
        cb_pop_front(cb_out, 1u);
    }
    noc_async_write_barrier();
}
