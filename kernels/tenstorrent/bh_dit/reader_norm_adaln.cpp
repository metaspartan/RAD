#include <cstdint>
#include "api/dataflow/dataflow_api.h"
#include "bh_dit_common.hpp"

void kernel_main() {
    uint32_t core_id = get_arg_val<uint32_t>(0);
    uint32_t n_cores = get_arg_val<uint32_t>(1);

    uint32_t x_addr = get_common_arg_val<uint32_t>(0);
    uint32_t x_elem_off = get_common_arg_val<uint32_t>(1);
    uint32_t w_addr = get_common_arg_val<uint32_t>(2);
    uint32_t w_elem_off = get_common_arg_val<uint32_t>(3);
    uint32_t b_addr = get_common_arg_val<uint32_t>(4);
    uint32_t b_elem_off = get_common_arg_val<uint32_t>(5);
    uint32_t seq_len = get_common_arg_val<uint32_t>(6);
    uint32_t dim = get_common_arg_val<uint32_t>(7);
    uint32_t mode = get_common_arg_val<uint32_t>(8);
    uint32_t has_w = get_common_arg_val<uint32_t>(9);
    uint32_t has_b = get_common_arg_val<uint32_t>(10);
    uint32_t w_offset_bits = get_common_arg_val<uint32_t>(11);

    constexpr auto x_args = TensorAccessorArgs<0>();
    const auto x_acc = TensorAccessor(x_args, x_addr, 2048u);
    constexpr auto w_args = TensorAccessorArgs<x_args.next_compile_time_args_offset()>();
    const auto w_acc = TensorAccessor(w_args, w_addr, 2048u);
    constexpr auto b_args = TensorAccessorArgs<w_args.next_compile_time_args_offset()>();
    const auto b_acc = TensorAccessor(b_args, b_addr, 2048u);

    constexpr tt::CBIndex cb_x = tt::CBIndex::c_0;
    constexpr tt::CBIndex cb_sc = tt::CBIndex::c_1;
    constexpr tt::CBIndex cb_sh = tt::CBIndex::c_2;
    constexpr tt::CBIndex cb_inv = tt::CBIndex::c_3;
    constexpr tt::CBIndex cb_mask = tt::CBIndex::c_4;
    constexpr tt::CBIndex cb_pg = tt::CBIndex::c_5;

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

    float inv_d = 1.0f / static_cast<float>(dim);
    float w_offset = bh_u32_as_f32(w_offset_bits);

    cb_reserve_back(cb_inv, 1);
    bh_fill_tile_bf16(get_write_ptr(cb_inv), bh_f32_to_bf16(inv_d));
    cb_push_back(cb_inv, 1);

    cb_reserve_back(cb_mask, 1);
    uint16_t* mp = reinterpret_cast<uint16_t*>(get_write_ptr(cb_mask));
    uint32_t last_cols = dim - ((nt - 1u) << 5);
    for (uint32_t r = 0u; r < 32u; ++r) {
        for (uint32_t c = 0u; c < 32u; ++c) {
            mp[bh_tile_off(r, c)] = (c < last_cols) ? 0x3F80u : 0x0000u;
        }
    }
    cb_push_back(cb_mask, 1);

    BhPageCache pc_x{get_write_ptr(cb_pg), 0xFFFFFFFFu};
    BhPageCache pc_w{get_write_ptr(cb_pg) + 2048u, 0xFFFFFFFFu};
    BhPageCache pc_b{get_write_ptr(cb_pg) + 4096u, 0xFFFFFFFFu};
    uint32_t row_f32[32];
    uint32_t sc_f32[32];
    uint32_t sh_f32[32];

    for (uint32_t mi = 0u; mi < m_cnt; ++mi) {
        uint32_t tm = m_start + mi;
        uint32_t r_base = tm << 5;
        uint32_t r_lim = (r_base + 32u <= seq_len) ? 32u : (seq_len - r_base);

        uint32_t n_passes = (mode == 3u) ? 1u : ((mode == 4u) ? 2u : 3u);
        for (uint32_t pass = 0u; pass < n_passes; ++pass) {
            for (uint32_t tn = 0u; tn < nt; ++tn) {
                uint32_t c_base = tn << 5;
                uint32_t c_lim = (c_base + 32u <= dim) ? 32u : (dim - c_base);
                cb_reserve_back(cb_x, 1);
                uint32_t tile_addr = get_write_ptr(cb_x);
                bh_zero_l1_u32(tile_addr, 512u);
                uint16_t* dst16 = reinterpret_cast<uint16_t*>(tile_addr);
                for (uint32_t r = 0u; r < r_lim; ++r) {
                    bh_read_f32_cached(x_acc, x_elem_off + (r_base + r) * dim + c_base, c_lim, row_f32, pc_x);
                    for (uint32_t c = 0u; c < c_lim; ++c) {
                        dst16[bh_tile_off(r, c)] = bh_u32_to_bf16(row_f32[c]);
                    }
                }
                cb_push_back(cb_x, 1);

                if (pass + 1u == n_passes) {
                    cb_reserve_back(cb_sc, 1);
                    cb_reserve_back(cb_sh, 1);
                    uint16_t* sc16 = reinterpret_cast<uint16_t*>(get_write_ptr(cb_sc));
                    uint16_t* sh16 = reinterpret_cast<uint16_t*>(get_write_ptr(cb_sh));
                    for (uint32_t c = 0u; c < 32u; ++c) {
                        sc_f32[c] = 0x3F800000u;
                        sh_f32[c] = 0u;
                    }
                    if (mode == 0u || mode == 3u) {
                        bh_read_f32_cached(w_acc, w_elem_off + c_base, c_lim, sh_f32, pc_w);
                        bh_read_f32_cached(w_acc, w_elem_off + dim + c_base, c_lim, sc_f32, pc_w);
                        for (uint32_t c = 0u; c < c_lim; ++c) {
                            sc_f32[c] = bh_f32_as_u32(1.0f + bh_u32_as_f32(sc_f32[c]));
                        }
                    } else if (mode == 1u) {
                        bh_read_f32_cached(w_acc, w_elem_off + c_base, c_lim, sc_f32, pc_w);
                        bh_read_f32_cached(w_acc, w_elem_off + dim + c_base, c_lim, sh_f32, pc_w);
                        for (uint32_t c = 0u; c < c_lim; ++c) {
                            sc_f32[c] = bh_f32_as_u32(1.0f + bh_u32_as_f32(sc_f32[c]));
                        }
                    } else if (mode == 2u) {
                        bh_read_f32_cached(w_acc, w_elem_off + c_base, c_lim, sc_f32, pc_w);
                        for (uint32_t c = 0u; c < c_lim; ++c) {
                            sc_f32[c] = bh_f32_as_u32(1.0f + bh_u32_as_f32(sc_f32[c]));
                        }
                    } else if (mode == 4u) {
                        if (has_w != 0u) {
                            bh_read_f32_cached(w_acc, w_elem_off + c_base, c_lim, sc_f32, pc_w);
                            for (uint32_t c = 0u; c < c_lim; ++c) {
                                sc_f32[c] = bh_f32_as_u32(bh_u32_as_f32(sc_f32[c]) + w_offset);
                            }
                        }
                    } else if (mode == 5u) {
                        if (has_w != 0u) {
                            bh_read_f32_cached(w_acc, w_elem_off + c_base, c_lim, sc_f32, pc_w);
                        }
                        if (has_b != 0u) {
                            bh_read_f32_cached(b_acc, b_elem_off + c_base, c_lim, sh_f32, pc_b);
                        }
                    }
                    for (uint32_t c = 0u; c < 32u; ++c) {
                        uint16_t scv = (c < c_lim) ? bh_u32_to_bf16(sc_f32[c]) : 0u;
                        uint16_t shv = (c < c_lim) ? bh_u32_to_bf16(sh_f32[c]) : 0u;
                        for (uint32_t r = 0u; r < 32u; ++r) {
                            sc16[bh_tile_off(r, c)] = scv;
                            sh16[bh_tile_off(r, c)] = shv;
                        }
                    }
                    cb_push_back(cb_sc, 1);
                    cb_push_back(cb_sh, 1);
                }
            }
        }
    }
}
