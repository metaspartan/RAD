#include <cstdint>
#include "dataflow_api.h"

void kernel_main() {
    uint32_t src0_addr = get_arg_val<uint32_t>(0);
    uint32_t src1_addr = get_arg_val<uint32_t>(1);
    uint32_t mt = get_arg_val<uint32_t>(2);
    uint32_t kt = get_arg_val<uint32_t>(3);
    uint32_t nt = get_arg_val<uint32_t>(4);
    uint32_t start_m = get_arg_val<uint32_t>(5);
    uint32_t num_m = get_arg_val<uint32_t>(6);
    uint32_t start_n = get_arg_val<uint32_t>(7);
    uint32_t num_n = get_arg_val<uint32_t>(8);

    constexpr uint32_t cb_in0 = tt::CBIndex::c_0;
    constexpr uint32_t cb_in1 = tt::CBIndex::c_1;
    const uint32_t tile_bytes0 = get_tile_size(cb_in0);
    const uint32_t tile_bytes1 = get_tile_size(cb_in1);
    const DataFormat df0 = get_dataformat(cb_in0);
    const DataFormat df1 = get_dataformat(cb_in1);

    const InterleavedAddrGenFast<true> s0 = {
        .bank_base_address = src0_addr,
        .page_size = tile_bytes0,
        .data_format = df0
    };
    const InterleavedAddrGenFast<true> s1 = {
        .bank_base_address = src1_addr,
        .page_size = tile_bytes1,
        .data_format = df1
    };

    for (uint32_t m = start_m; m < start_m + num_m; ++m) {
        if (m >= mt) break;
        for (uint32_t n = start_n; n < start_n + num_n; ++n) {
            if (n >= nt) break;
            for (uint32_t k = 0; k < kt; ++k) {
                cb_reserve_back(cb_in0, 1);
                cb_reserve_back(cb_in1, 1);
                uint32_t l1_a = get_write_ptr(cb_in0);
                uint32_t l1_b = get_write_ptr(cb_in1);
                noc_async_read_tile(m * kt + k, s0, l1_a);
                noc_async_read_tile(k * nt + n, s1, l1_b);
                noc_async_read_barrier();
                cb_push_back(cb_in0, 1);
                cb_push_back(cb_in1, 1);
            }
        }
    }
}
