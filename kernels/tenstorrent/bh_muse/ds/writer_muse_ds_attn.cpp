#include <cstdint>
#include "api/dataflow/dataflow_api.h"

void kernel_main() {
    constexpr uint32_t MODE = get_compile_time_arg_val(0);
    constexpr auto s_out_args = TensorAccessorArgs<1>();

    const uint32_t out_addr = get_common_arg_val<uint32_t>(0);
    const uint32_t n_head = get_common_arg_val<uint32_t>(1);
    const uint32_t n_head_kv = get_common_arg_val<uint32_t>(2);
    const uint32_t mt_total = get_common_arg_val<uint32_t>(3);
    const uint32_t rect_w = get_common_arg_val<uint32_t>(4);
    const uint32_t n_workers = get_common_arg_val<uint32_t>(5);

    const uint32_t cid = get_absolute_logical_y() * rect_w + get_absolute_logical_x();
    const uint32_t total_jobs = (MODE == 0u) ? (mt_total * n_head_kv) : n_head;
    if (cid >= n_workers || cid >= total_jobs) {
        return;
    }

    const auto s_out = TensorAccessor(s_out_args, out_addr);
    constexpr tt::CBIndex cb_out = tt::CBIndex::c_16;

    if constexpr (MODE == 0u) {
        const uint32_t kv_nt = n_head_kv * 4u;
        for (uint32_t job = cid; job < total_jobs; job += n_workers) {
            const uint32_t tm = job / n_head_kv;
            const uint32_t kh = job % n_head_kv;
            const uint32_t out_base = tm * kv_nt + (kh << 2);
            cb_wait_front(cb_out, 4u);
            const uint32_t l_o = get_read_ptr(cb_out);
            for (uint32_t d = 0u; d < 4u; ++d) {
                noc_async_write_page(out_base + d, s_out, l_o + (d << 11));
            }
            noc_async_writes_flushed();
            cb_pop_front(cb_out, 4u);
        }
        noc_async_write_barrier();
        return;
    }

    cb_wait_front(cb_out, 4u);
    const uint32_t l_o = get_read_ptr(cb_out);
    const uint32_t out_base = cid << 2;
    for (uint32_t d = 0u; d < 4u; ++d) {
        noc_async_write_page(out_base + d, s_out, l_o + (d << 11));
    }
    noc_async_writes_flushed();
    cb_pop_front(cb_out, 4u);
    noc_async_write_barrier();
}
