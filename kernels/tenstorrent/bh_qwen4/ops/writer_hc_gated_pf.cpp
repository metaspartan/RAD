#include <cstdint>
#include "api/dataflow/dataflow_api.h"

namespace {

constexpr uint32_t STREAMS = 4u;
constexpr uint32_t CB_SAVED = tt::CBIndex::c_10;
constexpr uint32_t CB_NEW = tt::CBIndex::c_16;
constexpr uint32_t CB_X = tt::CBIndex::c_22;
constexpr uint32_t CB_TAKEN = tt::CBIndex::c_23;
constexpr uint32_t CB_FRESH = tt::CBIndex::c_24;
constexpr uint32_t WR_VC = 3u;
constexpr uint32_t WR_MAX_INFLIGHT = 16u;

FORCE_INLINE void wait_wr_slot() {
    while (noc_nonposted_writes_acked[noc_index] - NOC_STATUS_READ_REG(noc_index, NIU_MST_WR_ACK_RECEIVED) >= WR_MAX_INFLIGHT) {
    }
}

}

void kernel_main() {
    constexpr uint32_t parts = get_compile_time_arg_val(0);
    constexpr uint32_t rank = get_compile_time_arg_val(1);
    constexpr uint32_t wide = get_compile_time_arg_val(2);
    constexpr uint32_t stores = get_compile_time_arg_val(3);
    constexpr uint32_t reads = get_compile_time_arg_val(4);
    constexpr uint32_t takes = get_compile_time_arg_val(5);
    constexpr uint32_t late = get_compile_time_arg_val(6);
    constexpr uint32_t sums = rank + takes;

    constexpr auto s_st_args = TensorAccessorArgs<7>();
    constexpr auto s_take_args = TensorAccessorArgs<s_st_args.next_compile_time_args_offset()>();
    constexpr auto s_x_args = TensorAccessorArgs<s_take_args.next_compile_time_args_offset()>();

    const uint32_t line = get_arg_val<uint32_t>(0);
    const uint32_t column = get_arg_val<uint32_t>(1);
    const uint32_t tall = get_arg_val<uint32_t>(2);
    const uint32_t high = get_arg_val<uint32_t>(3);
    const uint32_t st_out_addr = get_arg_val<uint32_t>(4);
    const uint32_t take_out_addr = get_arg_val<uint32_t>(5);
    const uint32_t x_out_addr = get_arg_val<uint32_t>(6);

    const uint32_t first = (column * parts) / wide;
    const uint32_t places = ((column + 1u) * parts) / wide - first;
    const uint32_t start = (line * tall) / high;
    const uint32_t rows = ((line + 1u) * tall) / high - start;

    const uint32_t x_tb = (reads != 0u) ? get_tile_size(CB_X) : 2048u;
    const auto s_st = TensorAccessor(s_st_args, st_out_addr, 2048u);
    const auto s_take = TensorAccessor(s_take_args, take_out_addr, 4096u);
    const auto s_x = TensorAccessor(s_x_args, x_out_addr, x_tb);

    const auto save_row = [&](uint32_t from, uint32_t row_idx) {
        const uint32_t row = start + row_idx;
        for (uint32_t s = 0u; s < STREAMS; ++s) {
            const uint32_t row_base = (row * STREAMS + s) * parts + first;
            for (uint32_t c = 0u; c < places; ++c) {
                wait_wr_slot();
                noc_async_write(from + 2048u * (STREAMS * c + s), s_st.get_noc_addr(row_base + c), 2048u, noc_index, WR_VC);
            }
        }
    };

    if constexpr (reads == 0u) {
        if constexpr (stores != 0u) {
            for (uint32_t t = 0u; t < rows; ++t) {
                cb_wait_front(CB_NEW, STREAMS * places);
                save_row(get_read_ptr(CB_NEW), t);
                noc_async_write_barrier();
                cb_pop_front(CB_NEW, STREAMS * places);
            }
        }
        return;
    }

    const uint32_t streams_at = get_read_ptr(CB_NEW);
    uint32_t saved = (stores != 0u) ? 0u : rows;
    uint32_t taken = (takes != 0u && column == sums) ? 0u : rows;
    uint32_t read_done = 0u;

    constexpr uint32_t F_STREAMS = 1u;
    constexpr uint32_t F_X = 2u;
    constexpr uint32_t F_TAKE = 4u;
    uint32_t leaving = 0u;

    while (read_done < rows || saved < rows || taken < rows || leaving != 0u) {
        if (leaving != 0u && ncrisc_noc_nonposted_writes_flushed(noc_index)) {
            if ((leaving & F_STREAMS) != 0u) {
                cb_reserve_back(CB_SAVED, 1u);
                cb_push_back(CB_SAVED, 1u);
            }
            if ((leaving & F_X) != 0u) {
                cb_pop_front(CB_X, places);
            }
            if ((leaving & F_TAKE) != 0u) {
                cb_pop_front(CB_TAKEN, 1u);
            }
            leaving = 0u;
        }
        if ((leaving & F_STREAMS) == 0u && saved < rows && cb_pages_available_at_front(CB_FRESH, 1u)) {
            save_row(streams_at + (saved % late) * 2048u * STREAMS * places, saved);
            cb_pop_front(CB_FRESH, 1u);
            leaving |= F_STREAMS;
            ++saved;
        }
        if ((leaving & F_X) == 0u && read_done < rows && cb_pages_available_at_front(CB_X, places)) {
            const uint32_t l_x = get_read_ptr(CB_X);
            const uint32_t base_x = (start + read_done) * parts + first;
            for (uint32_t c = 0u; c < places; ++c) {
                wait_wr_slot();
                noc_async_write(l_x + x_tb * c, s_x.get_noc_addr(base_x + c), x_tb, noc_index, WR_VC);
            }
            leaving |= F_X;
            ++read_done;
        }
        if ((leaving & F_TAKE) == 0u && taken < rows && cb_pages_available_at_front(CB_TAKEN, 1u)) {
            wait_wr_slot();
            noc_async_write(get_read_ptr(CB_TAKEN), s_take.get_noc_addr(start + taken), 4096u, noc_index, WR_VC);
            leaving |= F_TAKE;
            ++taken;
        }
    }

    noc_async_write_barrier();
}
