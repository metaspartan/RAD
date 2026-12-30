#include <cstdint>
#include "api/dataflow/dataflow_api.h"

void kernel_main() {
    uint32_t a_addr = get_arg_val<uint32_t>(0);
    uint32_t b_addr = get_arg_val<uint32_t>(1);
    uint32_t bank_id = get_arg_val<uint32_t>(2);
    uint32_t kt = get_arg_val<uint32_t>(3);
    uint32_t block_k = get_arg_val<uint32_t>(4);

    constexpr auto a_args = TensorAccessorArgs<0>();
    const auto a_acc = TensorAccessor(a_args, a_addr, 2048u);

    constexpr tt::CBIndex cb_in0 = tt::CBIndex::c_0;
    constexpr tt::CBIndex cb_in1 = tt::CBIndex::c_1;

    if (kt == 0u) {
        return;
    }

    const uint32_t b_tile_bytes = get_tile_size(cb_in1);
    cb_reserve_back(cb_in0, kt);
    uint32_t l1_a = get_write_ptr(cb_in0);
    for (uint32_t ki = 0u; ki < kt; ++ki) {
        noc_async_read_page(ki, a_acc, l1_a + (ki << 11));
    }
    noc_async_read_barrier();
    cb_push_back(cb_in0, kt);

    for (uint32_t k0 = 0u; k0 < kt; k0 += block_k) {
        uint32_t cur_k = (k0 + block_k <= kt) ? block_k : (kt - k0);
        uint32_t b_cnt = cur_k * 4u;
        uint32_t boff = k0 * 4u * b_tile_bytes;
        cb_reserve_back(cb_in1, b_cnt);
        uint32_t l1_b = get_write_ptr(cb_in1);
        noc_async_read(get_noc_addr_from_bank_id<true>(bank_id, b_addr + boff), l1_b, b_cnt * b_tile_bytes);
        noc_async_read_barrier();
        cb_push_back(cb_in1, b_cnt);
    }
}
