#include <cstdint>
#include "api/dataflow/dataflow_api.h"
#include "bh_dit_common.hpp"

void kernel_main() {
    uint32_t core_id = get_arg_val<uint32_t>(0);
    uint32_t n_cores = get_arg_val<uint32_t>(1);

    uint32_t out_addr = get_common_arg_val<uint32_t>(0);
    uint32_t out_elem_off = get_common_arg_val<uint32_t>(1);
    uint32_t q_len = get_common_arg_val<uint32_t>(2);
    uint32_t n_head = get_common_arg_val<uint32_t>(3);
    uint32_t dh = get_common_arg_val<uint32_t>(4);
    uint32_t layout_mode = get_common_arg_val<uint32_t>(5);

    constexpr uint32_t DH_TILES = get_compile_time_arg_val(0);
    constexpr auto o_args = TensorAccessorArgs<1>();
    const auto o_acc = TensorAccessor(o_args, out_addr, 2048u);

    constexpr tt::CBIndex cb_out = tt::CBIndex::c_16;
    constexpr tt::CBIndex cb_stg = tt::CBIndex::c_17;

    if (q_len == 0u || n_head == 0u || dh == 0u) {
        return;
    }

    uint32_t n_q_tiles = (q_len + 31u) >> 5;
    uint32_t total_work = n_head * n_q_tiles;
    uint32_t base_w = total_work / n_cores;
    uint32_t rem_w = total_work % n_cores;
    uint32_t w_start = core_id * base_w + ((core_id < rem_w) ? core_id : rem_w);
    uint32_t w_cnt = base_w + ((core_id < rem_w) ? 1u : 0u);
    if (w_cnt == 0u) {
        return;
    }

    uint32_t q_stride = n_head * dh;
    uint32_t stage_l1 = get_write_ptr(cb_stg);
    uint32_t row_out[32];

    for (uint32_t wi = 0u; wi < w_cnt; ++wi) {
        uint32_t wid = w_start + wi;
        uint32_t h = wid / n_q_tiles;
        uint32_t qt = wid - h * n_q_tiles;
        uint32_t q_row0 = qt << 5;
        uint32_t q_rows = (q_row0 + 32u <= q_len) ? 32u : (q_len - q_row0);

        cb_wait_front(cb_out, DH_TILES);
        uint32_t l1_o = get_read_ptr(cb_out);
        for (uint32_t dt = 0u; dt < DH_TILES; ++dt) {
            uint32_t d0 = dt << 5;
            if (d0 >= dh) continue;
            uint32_t d_lim = (d0 + 32u <= dh) ? 32u : (dh - d0);
            const uint16_t* tile16 = reinterpret_cast<const uint16_t*>(l1_o + (dt << 11));
            if (layout_mode == 1u) {
                for (uint32_t d = 0u; d < d_lim; ++d) {
                    for (uint32_t r = 0u; r < q_rows; ++r) {
                        row_out[r] = bh_bf16_to_u32(tile16[bh_tile_off(r, d)]);
                    }
                    bh_write_f32_span(o_acc, out_elem_off + (d0 + d) * q_len + q_row0, q_rows, row_out, stage_l1);
                }
            } else {
                for (uint32_t r = 0u; r < q_rows; ++r) {
                    for (uint32_t d = 0u; d < d_lim; ++d) {
                        row_out[d] = bh_bf16_to_u32(tile16[bh_tile_off(r, d)]);
                    }
                    uint32_t off = out_elem_off + (q_row0 + r) * q_stride + h * dh + d0;
                    bh_write_f32_span(o_acc, off, d_lim, row_out, stage_l1);
                }
            }
        }
        cb_pop_front(cb_out, DH_TILES);
    }
}
