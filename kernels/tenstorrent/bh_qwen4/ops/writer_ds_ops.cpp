#include <cstdint>
#include "api/dataflow/dataflow_api.h"

template <uint32_t DS_MODE>
static inline void run_ds_writer() {
    if constexpr (DS_MODE == 0u) {
        constexpr uint32_t n_tiles = get_compile_time_arg_val((DS_MODE - 0u) + 2u);
        constexpr auto s_out_args = TensorAccessorArgs<(DS_MODE - 0u) + 3u>();
        uint32_t out_addr = get_arg_val<uint32_t>(0);
        uint32_t start_work = get_arg_val<uint32_t>(1);
        uint32_t num_work = get_arg_val<uint32_t>(2);
        const auto s_out = TensorAccessor(s_out_args, out_addr);
        constexpr tt::CBIndex cb_out = tt::CBIndex::c_16;

        uint32_t end_work = start_work + num_work;
        for (uint32_t wid = start_work; wid < end_work; ++wid) {
            uint32_t tm = wid / n_tiles;
            uint32_t td = wid % n_tiles;
            cb_wait_front(cb_out, 1);
            noc_async_write_page(tm * n_tiles + td, s_out, get_read_ptr(cb_out));
            noc_async_writes_flushed();
            cb_pop_front(cb_out, 1);
        }
        noc_async_write_barrier();
    } else if constexpr (DS_MODE == 1u) {
        constexpr uint32_t d_tiles = get_compile_time_arg_val((DS_MODE - 1u) + 1u);
        constexpr auto s_out_args = TensorAccessorArgs<(DS_MODE - 1u) + 2u>();
        uint32_t out_addr = get_arg_val<uint32_t>(0);
        uint32_t h = get_arg_val<uint32_t>(1);
        const auto s_out = TensorAccessor(s_out_args, out_addr);
        constexpr tt::CBIndex cb_out = tt::CBIndex::c_16;

        uint32_t out_base = h * d_tiles;
        cb_wait_front(cb_out, d_tiles);
        uint32_t l_out = get_read_ptr(cb_out);
        for (uint32_t d = 0; d < d_tiles; ++d) {
            noc_async_write_page(out_base + d, s_out, l_out + (d << 11));
        }
        noc_async_write_barrier();
        cb_pop_front(cb_out, d_tiles);
    } else if constexpr (DS_MODE == 3u || DS_MODE == 7u) {
        constexpr auto s_out_args = TensorAccessorArgs<(DS_MODE - DS_MODE) + 1u>();
        uint32_t out_addr = get_arg_val<uint32_t>(0);
        uint32_t h = get_arg_val<uint32_t>(1);
        const auto s_out = TensorAccessor(s_out_args, out_addr);
        constexpr tt::CBIndex cb_out = tt::CBIndex::c_16;

        uint32_t out_base = h * 4u;
        cb_wait_front(cb_out, 4);
        uint32_t l_out = get_read_ptr(cb_out);
        for (uint32_t d = 0u; d < 4u; ++d) {
            noc_async_write_page(out_base + d, s_out, l_out + (d << 11));
        }
        noc_async_write_barrier();
        cb_pop_front(cb_out, 4);
    }
}

void kernel_main() {
    constexpr uint32_t ds_mode = get_compile_time_arg_val(0);
    run_ds_writer<ds_mode>();
}
