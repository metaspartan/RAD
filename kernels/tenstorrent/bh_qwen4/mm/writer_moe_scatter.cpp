#include <cstdint>
#include "api/dataflow/dataflow_api.h"

void kernel_main() {
    uint32_t out_addr = get_arg_val<uint32_t>(0);
    uint32_t ci_start = get_arg_val<uint32_t>(1);
    uint32_t ci_cnt = get_arg_val<uint32_t>(2);
    uint32_t tm_start = get_arg_val<uint32_t>(3);
    uint32_t tm_cnt = get_arg_val<uint32_t>(4);

    constexpr auto o_args = TensorAccessorArgs<0>();
    const auto o_acc = TensorAccessor(o_args, out_addr, 2048u);

    constexpr tt::CBIndex cb_out = tt::CBIndex::c_16;

    uint32_t tm_end = tm_start + tm_cnt;
    for (uint32_t ci_off = 0u; ci_off < ci_cnt; ++ci_off) {
        uint32_t core_idx = ci_start + ci_off;
        for (uint32_t tm = tm_start; tm < tm_end; ++tm) {
            cb_wait_front(cb_out, 1u);
            noc_async_write_page(tm * 64u + core_idx, o_acc, get_read_ptr(cb_out));
            noc_async_writes_flushed();
            cb_pop_front(cb_out, 1u);
        }
    }
    noc_async_write_barrier();
}
