#include <cstdint>
#include "api/dataflow/dataflow_api.h"

void kernel_main() {
    uint32_t dst_addr = get_arg_val<uint32_t>(0);
    uint32_t num_work = get_arg_val<uint32_t>(1);
    uint32_t start_work = get_arg_val<uint32_t>(2);

    constexpr uint32_t cb_out = tt::CBIndex::c_16;
    constexpr uint32_t cb_c_rm = tt::CBIndex::c_17;

    constexpr auto s_args = TensorAccessorArgs<0>();
    const auto s = TensorAccessor(s_args, dst_addr);

    uint32_t l1_rm = get_write_ptr(cb_c_rm);
    uint32_t end_work = start_work + num_work;
    for (uint32_t wid = start_work; wid < end_work; ++wid) {
        cb_wait_front(cb_out, 1);
        const uint32_t* src32 = reinterpret_cast<const uint32_t*>(get_read_ptr(cb_out));
        uint32_t* dst32 = reinterpret_cast<uint32_t*>(l1_rm);
        for (uint32_t c = 0; c < 8; ++c) {
            dst32[c] = src32[c];
            dst32[8 + c] = src32[128 + c];
        }
        noc_async_write_page(wid, s, l1_rm);
        noc_async_write_barrier();
        cb_pop_front(cb_out, 1);
    }
}
