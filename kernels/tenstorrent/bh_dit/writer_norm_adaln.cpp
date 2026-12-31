#include <cstdint>
#include "api/dataflow/dataflow_api.h"
#include "bh_dit_common.hpp"

void kernel_main() {
    uint32_t core_id = get_arg_val<uint32_t>(0);
    uint32_t n_cores = get_arg_val<uint32_t>(1);

    uint32_t y_addr = get_common_arg_val<uint32_t>(0);
    uint32_t y_elem_off = get_common_arg_val<uint32_t>(1);
    uint32_t seq_len = get_common_arg_val<uint32_t>(2);
    uint32_t dim = get_common_arg_val<uint32_t>(3);

    constexpr auto y_args = TensorAccessorArgs<0>();
    const auto y_acc = TensorAccessor(y_args, y_addr, 2048u);

    constexpr tt::CBIndex cb_out = tt::CBIndex::c_16;
    constexpr tt::CBIndex cb_stg = tt::CBIndex::c_17;

    if (seq_len == 0u || dim == 0u) {
        return;
    }

    uint32_t mt = (seq_len + 31u) >> 5;
    uint32_t nt = (dim + 31u) >> 5;
    uint32_t base_m = mt / n_cores;
    uint32_t rem_m = mt % n_cores;
    uint32_t m_start = core_id * base_m + ((core_id < rem_m) ? core_id : rem_m);
    uint32_t m_cnt = base_m + ((core_id < rem_m) ? 1u : 0u);
    if (m_cnt == 0u) {
        return;
    }

    uint32_t stage_l1 = get_write_ptr(cb_stg);
    uint32_t row_out[32];

    for (uint32_t mi = 0u; mi < m_cnt; ++mi) {
        uint32_t tm = m_start + mi;
        uint32_t r_base = tm << 5;
        uint32_t r_lim = (r_base + 32u <= seq_len) ? 32u : (seq_len - r_base);
        for (uint32_t tn = 0u; tn < nt; ++tn) {
            uint32_t c_base = tn << 5;
            uint32_t c_lim = (c_base + 32u <= dim) ? 32u : (dim - c_base);
            cb_wait_front(cb_out, 1);
            const uint16_t* tile16 = reinterpret_cast<const uint16_t*>(get_read_ptr(cb_out));
            for (uint32_t r = 0u; r < r_lim; ++r) {
                for (uint32_t c = 0u; c < c_lim; ++c) {
                    row_out[c] = bh_bf16_to_u32(tile16[bh_tile_off(r, c)]);
                }
                bh_write_f32_span(y_acc, y_elem_off + (r_base + r) * dim + c_base, c_lim, row_out, stage_l1);
            }
            cb_pop_front(cb_out, 1);
        }
    }
}
