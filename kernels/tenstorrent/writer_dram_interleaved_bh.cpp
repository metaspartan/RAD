#include <cstdint>
#include "dataflow_api.h"

void kernel_main() {
    uint32_t dst_addr = get_arg_val<uint32_t>(0);
    uint32_t mt = get_arg_val<uint32_t>(1);
    uint32_t nt = get_arg_val<uint32_t>(2);
    uint32_t start_m = get_arg_val<uint32_t>(3);
    uint32_t num_m = get_arg_val<uint32_t>(4);
    uint32_t start_n = get_arg_val<uint32_t>(5);
    uint32_t num_n = get_arg_val<uint32_t>(6);

    constexpr uint32_t cb_out = tt::CBIndex::c_16;
    const uint32_t tile_bytes = get_tile_size(cb_out);
    const DataFormat df = get_dataformat(cb_out);

    const InterleavedAddrGenFast<true> dst = {
        .bank_base_address = dst_addr,
        .page_size = tile_bytes,
        .data_format = df
    };

    for (uint32_t m = start_m; m < start_m + num_m; ++m) {
        if (m >= mt) break;
        for (uint32_t n = start_n; n < start_n + num_n; ++n) {
            if (n >= nt) break;
            cb_wait_front(cb_out, 1);
            uint32_t l1_out = get_read_ptr(cb_out);
            noc_async_write_tile(m * nt + n, dst, l1_out);
            noc_async_write_barrier();
            cb_pop_front(cb_out, 1);
        }
    }
}
