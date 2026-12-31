#include <cstdint>
#include "api/dataflow/dataflow_api.h"
#include "bh_dit_common.hpp"

void kernel_main() {
    uint32_t core_id = get_arg_val<uint32_t>(0);
    uint32_t n_cores = get_arg_val<uint32_t>(1);

    uint32_t out_addr = get_common_arg_val<uint32_t>(0);
    uint32_t out_elem_off = get_common_arg_val<uint32_t>(1);
    uint32_t inner_dim = get_common_arg_val<uint32_t>(2);
    uint32_t seq_len = get_common_arg_val<uint32_t>(3);
    uint32_t op_mode = get_common_arg_val<uint32_t>(4);

    constexpr auto o_args = TensorAccessorArgs<0>();
    const auto o_acc = TensorAccessor(o_args, out_addr, 2048u);

    constexpr tt::CBIndex cb_out = tt::CBIndex::c_16;
    constexpr tt::CBIndex cb_stg = tt::CBIndex::c_17;

    if (inner_dim == 0u || seq_len == 0u) {
        return;
    }

    uint32_t stage_l1 = get_write_ptr(cb_stg);
    uint32_t row_out[32];

    if (op_mode == 0u) {
        uint32_t mt = (seq_len + 31u) >> 5;
        uint32_t nt = (inner_dim + 31u) >> 5;
        uint32_t total = mt * nt;
        uint32_t base = total / n_cores;
        uint32_t rem = total % n_cores;
        uint32_t w0 = core_id * base + ((core_id < rem) ? core_id : rem);
        uint32_t wn = base + ((core_id < rem) ? 1u : 0u);
        for (uint32_t wi = 0u; wi < wn; ++wi) {
            uint32_t wid = w0 + wi;
            uint32_t tm = wid / nt;
            uint32_t tn = wid - tm * nt;
            uint32_t r0 = tm << 5;
            uint32_t c0 = tn << 5;
            uint32_t r_lim = (r0 + 32u <= seq_len) ? 32u : (seq_len - r0);
            uint32_t c_lim = (c0 + 32u <= inner_dim) ? 32u : (inner_dim - c0);

            cb_wait_front(cb_out, 1);
            const uint16_t* tile16 = reinterpret_cast<const uint16_t*>(get_read_ptr(cb_out));
            for (uint32_t r = 0u; r < r_lim; ++r) {
                for (uint32_t c = 0u; c < c_lim; ++c) {
                    row_out[c] = bh_bf16_to_u32(tile16[bh_tile_off(r, c)]);
                }
                bh_write_f32_span(o_acc, out_elem_off + (r0 + r) * inner_dim + c0, c_lim, row_out, stage_l1);
            }
            cb_pop_front(cb_out, 1);
        }
    } else {
        uint32_t total_elems = inner_dim * seq_len;
        uint32_t n_tiles = (total_elems + 1023u) >> 10;
        uint32_t base = n_tiles / n_cores;
        uint32_t rem = n_tiles % n_cores;
        uint32_t t0 = core_id * base + ((core_id < rem) ? core_id : rem);
        uint32_t tn = base + ((core_id < rem) ? 1u : 0u);
        for (uint32_t ti = 0u; ti < tn; ++ti) {
            uint32_t e0 = (t0 + ti) << 10;
            uint32_t cnt = (e0 + 1024u <= total_elems) ? 1024u : (total_elems - e0);
            cb_wait_front(cb_out, 1);
            const uint16_t* p16 = reinterpret_cast<const uint16_t*>(get_read_ptr(cb_out));
            for (uint32_t off = 0u; off < cnt; off += 32u) {
                uint32_t take = (off + 32u <= cnt) ? 32u : (cnt - off);
                for (uint32_t j = 0u; j < take; ++j) {
                    row_out[j] = bh_bf16_to_u32(p16[off + j]);
                }
                bh_write_f32_span(o_acc, out_elem_off + e0 + off, take, row_out, stage_l1);
            }
            cb_pop_front(cb_out, 1);
        }
    }
}
