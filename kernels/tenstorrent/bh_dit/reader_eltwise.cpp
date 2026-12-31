#include <cstdint>
#include "api/dataflow/dataflow_api.h"
#include "bh_dit_common.hpp"

void kernel_main() {
    uint32_t core_id = get_arg_val<uint32_t>(0);
    uint32_t n_cores = get_arg_val<uint32_t>(1);

    uint32_t a_addr = get_common_arg_val<uint32_t>(0);
    uint32_t a_elem_off = get_common_arg_val<uint32_t>(1);
    uint32_t b_addr = get_common_arg_val<uint32_t>(2);
    uint32_t b_elem_off = get_common_arg_val<uint32_t>(3);
    uint32_t inner_dim = get_common_arg_val<uint32_t>(4);
    uint32_t seq_len = get_common_arg_val<uint32_t>(5);
    uint32_t op_mode = get_common_arg_val<uint32_t>(6);

    constexpr auto a_args = TensorAccessorArgs<0>();
    const auto a_acc = TensorAccessor(a_args, a_addr, 2048u);
    constexpr auto b_args = TensorAccessorArgs<a_args.next_compile_time_args_offset()>();
    const auto b_acc = TensorAccessor(b_args, b_addr, 2048u);

    constexpr tt::CBIndex cb_in0 = tt::CBIndex::c_0;
    constexpr tt::CBIndex cb_in1 = tt::CBIndex::c_1;
    constexpr tt::CBIndex cb_pg = tt::CBIndex::c_2;

    if (inner_dim == 0u || seq_len == 0u) {
        return;
    }

    BhPageCache pc_a{get_write_ptr(cb_pg), 0xFFFFFFFFu};
    BhPageCache pc_b{get_write_ptr(cb_pg) + 2048u, 0xFFFFFFFFu};
    uint32_t buf[32];

    if (op_mode == 0u) {
        uint32_t mt = (seq_len + 31u) >> 5;
        uint32_t nt = (inner_dim + 31u) >> 5;
        uint32_t total = mt * nt;
        uint32_t base = total / n_cores;
        uint32_t rem = total % n_cores;
        uint32_t w0 = core_id * base + ((core_id < rem) ? core_id : rem);
        uint32_t wn = base + ((core_id < rem) ? 1u : 0u);
        uint32_t stride2 = inner_dim * 2u;
        for (uint32_t wi = 0u; wi < wn; ++wi) {
            uint32_t wid = w0 + wi;
            uint32_t tm = wid / nt;
            uint32_t tn = wid - tm * nt;
            uint32_t r0 = tm << 5;
            uint32_t c0 = tn << 5;
            uint32_t r_lim = (r0 + 32u <= seq_len) ? 32u : (seq_len - r0);
            uint32_t c_lim = (c0 + 32u <= inner_dim) ? 32u : (inner_dim - c0);

            cb_reserve_back(cb_in0, 1);
            cb_reserve_back(cb_in1, 1);
            uint32_t l0 = get_write_ptr(cb_in0);
            uint32_t l1 = get_write_ptr(cb_in1);
            bh_zero_l1_u32(l0, 512u);
            bh_zero_l1_u32(l1, 512u);
            uint16_t* g16 = reinterpret_cast<uint16_t*>(l0);
            uint16_t* u16 = reinterpret_cast<uint16_t*>(l1);
            for (uint32_t r = 0u; r < r_lim; ++r) {
                uint32_t row_off = a_elem_off + (r0 + r) * stride2 + c0;
                bh_read_f32_cached(a_acc, row_off, c_lim, buf, pc_a);
                for (uint32_t c = 0u; c < c_lim; ++c) {
                    g16[bh_tile_off(r, c)] = bh_u32_to_bf16(buf[c]);
                }
                bh_read_f32_cached(a_acc, row_off + inner_dim, c_lim, buf, pc_a);
                for (uint32_t c = 0u; c < c_lim; ++c) {
                    u16[bh_tile_off(r, c)] = bh_u32_to_bf16(buf[c]);
                }
            }
            cb_push_back(cb_in0, 1);
            cb_push_back(cb_in1, 1);
        }
    } else {
        uint32_t total_elems = inner_dim * seq_len;
        uint32_t n_tiles = (total_elems + 1023u) >> 10;
        uint32_t base = n_tiles / n_cores;
        uint32_t rem = n_tiles % n_cores;
        uint32_t t0 = core_id * base + ((core_id < rem) ? core_id : rem);
        uint32_t tn = base + ((core_id < rem) ? 1u : 0u);
        bool binary = (op_mode == 2u || op_mode == 3u);
        for (uint32_t ti = 0u; ti < tn; ++ti) {
            uint32_t e0 = (t0 + ti) << 10;
            uint32_t cnt = (e0 + 1024u <= total_elems) ? 1024u : (total_elems - e0);
            cb_reserve_back(cb_in0, 1);
            uint16_t* p0 = reinterpret_cast<uint16_t*>(get_write_ptr(cb_in0));
            bh_zero_l1_u32(get_write_ptr(cb_in0), 512u);
            for (uint32_t off = 0u; off < cnt; off += 32u) {
                uint32_t take = (off + 32u <= cnt) ? 32u : (cnt - off);
                bh_read_f32_cached(a_acc, a_elem_off + e0 + off, take, buf, pc_a);
                for (uint32_t j = 0u; j < take; ++j) {
                    p0[off + j] = bh_u32_to_bf16(buf[j]);
                }
            }
            cb_push_back(cb_in0, 1);

            if (binary) {
                cb_reserve_back(cb_in1, 1);
                uint16_t* p1 = reinterpret_cast<uint16_t*>(get_write_ptr(cb_in1));
                bh_zero_l1_u32(get_write_ptr(cb_in1), 512u);
                for (uint32_t off = 0u; off < cnt; off += 32u) {
                    uint32_t take = (off + 32u <= cnt) ? 32u : (cnt - off);
                    bh_read_f32_cached(b_acc, b_elem_off + e0 + off, take, buf, pc_b);
                    for (uint32_t j = 0u; j < take; ++j) {
                        p1[off + j] = bh_u32_to_bf16(buf[j]);
                    }
                }
                cb_push_back(cb_in1, 1);
            }
        }
    }
}
