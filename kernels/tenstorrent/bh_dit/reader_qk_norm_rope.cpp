#include <cstdint>
#include "api/dataflow/dataflow_api.h"
#include "bh_dit_common.hpp"

void kernel_main() {
    uint32_t core_id = get_arg_val<uint32_t>(0);
    uint32_t n_cores = get_arg_val<uint32_t>(1);

    uint32_t q_addr = get_common_arg_val<uint32_t>(0);
    uint32_t q_elem_off = get_common_arg_val<uint32_t>(1);
    uint32_t k_addr = get_common_arg_val<uint32_t>(2);
    uint32_t k_elem_off = get_common_arg_val<uint32_t>(3);
    uint32_t nq_addr = get_common_arg_val<uint32_t>(4);
    uint32_t nq_elem_off = get_common_arg_val<uint32_t>(5);
    uint32_t nk_addr = get_common_arg_val<uint32_t>(6);
    uint32_t nk_elem_off = get_common_arg_val<uint32_t>(7);
    uint32_t seq_len = get_common_arg_val<uint32_t>(8);
    uint32_t n_head = get_common_arg_val<uint32_t>(9);
    uint32_t dh = get_common_arg_val<uint32_t>(10);
    uint32_t do_norm = get_common_arg_val<uint32_t>(11);
    uint32_t do_k = get_common_arg_val<uint32_t>(12);
    uint32_t has_nk = get_common_arg_val<uint32_t>(13);

    constexpr uint32_t DH_TILES = get_compile_time_arg_val(0);
    constexpr auto q_args = TensorAccessorArgs<1>();
    const auto q_acc = TensorAccessor(q_args, q_addr, 2048u);
    constexpr auto k_args = TensorAccessorArgs<q_args.next_compile_time_args_offset()>();
    const auto k_acc = TensorAccessor(k_args, k_addr, 2048u);
    constexpr auto nq_args = TensorAccessorArgs<k_args.next_compile_time_args_offset()>();
    const auto nq_acc = TensorAccessor(nq_args, nq_addr, 2048u);
    constexpr auto nk_args = TensorAccessorArgs<nq_args.next_compile_time_args_offset()>();
    const auto nk_acc = TensorAccessor(nk_args, nk_addr, 2048u);

    constexpr tt::CBIndex cb_in = tt::CBIndex::c_0;
    constexpr tt::CBIndex cb_w = tt::CBIndex::c_1;
    constexpr tt::CBIndex cb_inv = tt::CBIndex::c_2;
    constexpr tt::CBIndex cb_pg = tt::CBIndex::c_3;

    if (seq_len == 0u || n_head == 0u || dh == 0u) {
        return;
    }

    uint32_t mt = (seq_len + 31u) >> 5;
    uint32_t total_work = n_head * mt;
    uint32_t base_w = total_work / n_cores;
    uint32_t rem_w = total_work % n_cores;
    uint32_t w_start = core_id * base_w + ((core_id < rem_w) ? core_id : rem_w);
    uint32_t w_cnt = base_w + ((core_id < rem_w) ? 1u : 0u);
    if (w_cnt == 0u) {
        return;
    }

    cb_reserve_back(cb_inv, 1);
    bh_fill_tile_bf16(get_write_ptr(cb_inv), bh_f32_to_bf16(1.0f / static_cast<float>(dh)));
    cb_push_back(cb_inv, 1);

    BhPageCache pc_q{get_write_ptr(cb_pg), 0xFFFFFFFFu};
    BhPageCache pc_k{get_write_ptr(cb_pg) + 2048u, 0xFFFFFFFFu};
    BhPageCache pc_w{get_write_ptr(cb_pg) + 4096u, 0xFFFFFFFFu};
    uint32_t row_f32[32];
    uint32_t w_f32[32];

    uint32_t stride_tok = n_head * dh;
    uint32_t passes = (do_k != 0u) ? 2u : 1u;

    for (uint32_t wi = 0u; wi < w_cnt; ++wi) {
        uint32_t wid = w_start + wi;
        uint32_t h = wid / mt;
        uint32_t tm = wid - h * mt;
        uint32_t r0 = tm << 5;
        uint32_t r_lim = (r0 + 32u <= seq_len) ? 32u : (seq_len - r0);

        for (uint32_t pass = 0u; pass < passes; ++pass) {
            cb_reserve_back(cb_in, DH_TILES);
            uint32_t l1_in = get_write_ptr(cb_in);
            for (uint32_t dt = 0u; dt < DH_TILES; ++dt) {
                uint32_t tile_addr = l1_in + (dt << 11);
                bh_zero_l1_u32(tile_addr, 512u);
                uint32_t d0 = dt << 5;
                if (d0 >= dh) continue;
                uint32_t d_lim = (d0 + 32u <= dh) ? 32u : (dh - d0);
                uint16_t* dst16 = reinterpret_cast<uint16_t*>(tile_addr);
                for (uint32_t r = 0u; r < r_lim; ++r) {
                    uint32_t off = (pass == 0u ? q_elem_off : k_elem_off) + (r0 + r) * stride_tok + h * dh + d0;
                    if (pass == 0u) {
                        bh_read_f32_cached(q_acc, off, d_lim, row_f32, pc_q);
                    } else {
                        bh_read_f32_cached(k_acc, off, d_lim, row_f32, pc_k);
                    }
                    for (uint32_t d = 0u; d < d_lim; ++d) {
                        dst16[bh_tile_off(r, d)] = bh_u32_to_bf16(row_f32[d]);
                    }
                }
            }
            cb_push_back(cb_in, DH_TILES);

            if (do_norm != 0u) {
                cb_reserve_back(cb_w, DH_TILES);
                uint32_t l1_w = get_write_ptr(cb_w);
                for (uint32_t dt = 0u; dt < DH_TILES; ++dt) {
                    uint32_t tile_addr = l1_w + (dt << 11);
                    uint16_t* dst16 = reinterpret_cast<uint16_t*>(tile_addr);
                    uint32_t d0 = dt << 5;
                    uint32_t d_lim = (d0 < dh) ? ((d0 + 32u <= dh) ? 32u : (dh - d0)) : 0u;
                    for (uint32_t d = 0u; d < 32u; ++d) w_f32[d] = 0x3F800000u;
                    if (d_lim > 0u) {
                        if (pass == 0u) {
                            bh_read_f32_cached(nq_acc, nq_elem_off + d0, d_lim, w_f32, pc_w);
                        } else if (has_nk != 0u) {
                            bh_read_f32_cached(nk_acc, nk_elem_off + d0, d_lim, w_f32, pc_w);
                        }
                    }
                    for (uint32_t d = 0u; d < 32u; ++d) {
                        uint16_t wv = (d < d_lim) ? bh_u32_to_bf16(w_f32[d]) : 0u;
                        for (uint32_t r = 0u; r < 32u; ++r) {
                            dst16[bh_tile_off(r, d)] = wv;
                        }
                    }
                }
                cb_push_back(cb_w, DH_TILES);
            }
        }
    }
}
