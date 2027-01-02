#include <cstdint>
#include "api/dataflow/dataflow_api.h"
#include "../bh_muse_layout.hpp"

void kernel_main() {
    constexpr uint32_t OUT_TB = get_compile_time_arg_val(0);
    const uint32_t out_addr = get_common_arg_val<uint32_t>(0);
    const uint32_t mt_total = get_common_arg_val<uint32_t>(1);
    const uint32_t rect_w = get_common_arg_val<uint32_t>(2);
    const uint32_t n_workers = get_common_arg_val<uint32_t>(3);

    const uint32_t cid = get_absolute_logical_y() * rect_w + get_absolute_logical_x();
    const uint32_t total_jobs = mt_total * 4u;
    if (cid >= n_workers || cid >= total_jobs) {
        return;
    }

    uint64_t door[8];
    for (uint32_t b = 0u; b < 8u; ++b) {
        door[b] = get_noc_addr_from_bank_id<true>(b, 0u);
    }

    constexpr tt::CBIndex cb_out = tt::CBIndex::c_16;

    for (uint32_t job = cid; job < total_jobs; job += n_workers) {
        const uint32_t slot = job >> 2;
        const uint32_t sub = job & 3u;
        const uint32_t kh = sub >> 1;
        const uint32_t half = sub & 1u;
        const uint32_t tm = ((slot & 1u) != 0u) ? (mt_total - 1u - (slot >> 1)) : (slot >> 1);
        const uint32_t h0 = (kh << 4) + (half << 3);
        const uint32_t out_base = tm * 128u + (h0 << 2);

        cb_wait_front(cb_out, 32u);
        uint32_t l_o = get_read_ptr(cb_out);
        for (uint32_t t = 0u; t < 32u; ++t) {
            uint32_t page = out_base + t;
            noc_async_write_one_packet(l_o + t * OUT_TB, door[page & 7u] + out_addr + (page >> 3) * OUT_TB, OUT_TB, noc_index, 3u);
        }
        noc_async_writes_flushed();
        cb_pop_front(cb_out, 32u);
    }
    noc_async_write_barrier();
}
