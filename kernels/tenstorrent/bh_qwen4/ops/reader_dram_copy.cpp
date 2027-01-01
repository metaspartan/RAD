#include <cstdint>
#include "api/dataflow/dataflow_api.h"

void kernel_main() {
    constexpr auto s_src_args = TensorAccessorArgs<0u>();
    constexpr auto s_dst_args = TensorAccessorArgs<s_src_args.next_compile_time_args_offset()>();

    uint32_t src_addr = get_arg_val<uint32_t>(0);
    uint32_t dst_addr = get_arg_val<uint32_t>(1);
    uint32_t src_page0 = get_arg_val<uint32_t>(2);
    uint32_t dst_page0 = get_arg_val<uint32_t>(3);
    uint32_t n_pages = get_arg_val<uint32_t>(4);
    uint32_t page_bytes = get_arg_val<uint32_t>(5);
    uint32_t half_pages = get_arg_val<uint32_t>(6);

    if (n_pages == 0u || page_bytes == 0u || half_pages == 0u) {
        return;
    }

    const auto s_src = TensorAccessor(s_src_args, src_addr, page_bytes);
    const auto s_dst = TensorAccessor(s_dst_args, dst_addr, page_bytes);

    const uint32_t base = get_write_ptr(tt::CBIndex::c_0);
    const uint32_t half_bytes = half_pages * page_bytes;

    uint32_t cur = 0u;
    uint32_t p = 0u;
    while (p < n_pages) {
        uint32_t cnt = n_pages - p;
        if (cnt > half_pages) {
            cnt = half_pages;
        }
        uint32_t l1_buf = base + cur * half_bytes;
        for (uint32_t i = 0u; i < cnt; ++i) {
            noc_async_read_page(src_page0 + p + i, s_src, l1_buf + i * page_bytes);
        }
        noc_async_read_barrier();
        for (uint32_t i = 0u; i < cnt; ++i) {
            noc_async_write_page(dst_page0 + p + i, s_dst, l1_buf + i * page_bytes);
        }
        noc_async_writes_flushed();
        p += cnt;
        cur ^= 1u;
    }
    noc_async_write_barrier();
}
