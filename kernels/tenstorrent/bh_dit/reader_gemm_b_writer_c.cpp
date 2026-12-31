#include <cstdint>
#include "api/dataflow/dataflow_api.h"
#include "bh_dit_common.hpp"

void kernel_main() {
    uint32_t cx = get_arg_val<uint32_t>(0);
    uint32_t cy = get_arg_val<uint32_t>(1);
    uint32_t gx = get_arg_val<uint32_t>(2);
    uint32_t gy = get_arg_val<uint32_t>(3);
    uint32_t bmx0 = get_arg_val<uint32_t>(4);
    uint32_t bmy0 = get_arg_val<uint32_t>(5);
    uint32_t bmx1 = get_arg_val<uint32_t>(6);
    uint32_t bmy1 = get_arg_val<uint32_t>(7);
    uint32_t b_ndests = get_arg_val<uint32_t>(8);
    uint32_t b_sender_x = get_arg_val<uint32_t>(9);
    uint32_t b_sender_y = get_arg_val<uint32_t>(10);
    uint32_t b_sender_sem_id = get_arg_val<uint32_t>(11);
    uint32_t b_recv_sem_id = get_arg_val<uint32_t>(12);
    uint32_t b_valid_sem_id = get_arg_val<uint32_t>(13);

    uint32_t b_addr = get_common_arg_val<uint32_t>(0);
    uint32_t c_addr = get_common_arg_val<uint32_t>(1);
    uint32_t c_elem_off = get_common_arg_val<uint32_t>(2);
    uint32_t bias_addr = get_common_arg_val<uint32_t>(3);
    uint32_t bias_elem_off = get_common_arg_val<uint32_t>(4);
    uint32_t has_bias = get_common_arg_val<uint32_t>(5);
    uint32_t m_rows = get_common_arg_val<uint32_t>(6);
    uint32_t k_cols = get_common_arg_val<uint32_t>(7);
    uint32_t n_cols = get_common_arg_val<uint32_t>(8);
    uint32_t b_nt_stride = get_common_arg_val<uint32_t>(9);
    uint32_t out_chw = get_common_arg_val<uint32_t>(10);

    constexpr uint32_t is_b_sender = get_compile_time_arg_val(0);
    constexpr uint32_t mh = get_compile_time_arg_val(1);
    constexpr uint32_t sub_w = get_compile_time_arg_val(2);
    constexpr uint32_t block_k = get_compile_time_arg_val(3);
    constexpr uint32_t b_tile_bytes = get_compile_time_arg_val(4);
    constexpr auto b_args = TensorAccessorArgs<5>();
    const auto b_acc = TensorAccessor(b_args, b_addr, b_tile_bytes);
    constexpr auto c_args = TensorAccessorArgs<b_args.next_compile_time_args_offset()>();
    const auto c_acc = TensorAccessor(c_args, c_addr, 2048u);
    constexpr auto bias_args = TensorAccessorArgs<c_args.next_compile_time_args_offset()>();
    const auto bias_acc = TensorAccessor(bias_args, bias_addr, 2048u);

    constexpr tt::CBIndex cb_in1 = tt::CBIndex::c_1;
    constexpr tt::CBIndex cb_out = tt::CBIndex::c_16;
    constexpr tt::CBIndex cb_stg = tt::CBIndex::c_17;
    constexpr tt::CBIndex cb_bpg = tt::CBIndex::c_18;

    if (m_rows == 0u || k_cols == 0u || n_cols == 0u) {
        return;
    }

    const uint32_t mt = (m_rows + 31u) >> 5;
    const uint32_t kt = (k_cols + 31u) >> 5;
    const uint32_t nt = (n_cols + 31u) >> 5;
    const uint32_t nt_str = (b_nt_stride > 0u) ? b_nt_stride : nt;

    const uint32_t total_m_blks = (mt + mh - 1u) / mh;
    const uint32_t total_n_blks = (nt + sub_w - 1u) / sub_w;
    const uint32_t max_m_blks = (total_m_blks + gy - 1u) / gy;
    const uint32_t max_n_blks = (total_n_blks + gx - 1u) / gx;

    const uint32_t base_m = total_m_blks / gy;
    const uint32_t rem_m = total_m_blks % gy;
    const uint32_t m_blk_start = cy * base_m + ((cy < rem_m) ? cy : rem_m);
    const uint32_t m_blk_cnt = base_m + ((cy < rem_m) ? 1u : 0u);

    const uint32_t base_n = total_n_blks / gx;
    const uint32_t rem_n = total_n_blks % gx;
    const uint32_t n_blk_start = cx * base_n + ((cx < rem_n) ? cx : rem_n);
    const uint32_t n_blk_cnt = base_n + ((cx < rem_n) ? 1u : 0u);

    const uint32_t b_blk = block_k * sub_w;
    const uint32_t b_bytes = b_blk * b_tile_bytes;
    const uint32_t c_blk = mh * sub_w;

    const uint32_t b_sender_sem_addr = get_semaphore(b_sender_sem_id);
    const uint32_t b_recv_sem_addr = get_semaphore(b_recv_sem_id);
    const uint32_t b_valid_sem_addr = get_semaphore(b_valid_sem_id);
    volatile tt_l1_ptr uint32_t* b_sender_sem_ptr = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(b_sender_sem_addr);
    volatile tt_l1_ptr uint32_t* b_recv_sem_ptr = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(b_recv_sem_addr);
    const uint64_t b_sender_sem_noc = get_noc_addr(b_sender_x, b_sender_y, b_sender_sem_addr);
    const uint64_t b_recv_sem_mcast = get_noc_multicast_addr(bmx0, bmy0, bmx1, bmy1, b_recv_sem_addr);

    uint32_t stage_l1 = get_write_ptr(cb_stg);
    BhPageCache bias_pc{get_write_ptr(cb_bpg), 0xFFFFFFFFu};
    uint32_t row_out[32];
    float bias_blk[64];

    for (uint32_t mi = 0u; mi < max_m_blks; ++mi) {
        bool active_m = (mi < m_blk_cnt);
        uint32_t tm0 = (m_blk_start + mi) * mh;
        for (uint32_t ni = 0u; ni < max_n_blks; ++ni) {
            bool active_n = (ni < n_blk_cnt);
            uint32_t tn0 = (n_blk_start + ni) * sub_w;
            uint32_t cur_w = (tn0 + sub_w <= nt) ? sub_w : ((tn0 < nt) ? (nt - tn0) : 0u);
            for (uint32_t k0 = 0u; k0 < kt; k0 += block_k) {
                uint32_t cur_k = (k0 + block_k <= kt) ? block_k : (kt - k0);
                cb_reserve_back(cb_in1, b_blk);
                if constexpr (is_b_sender != 0u) {
                    uint32_t l1_b = get_write_ptr(cb_in1);
                    if (active_n) {
                        for (uint32_t ki = 0u; ki < block_k; ++ki) {
                            uint32_t b_row_off = (k0 + ki) * nt_str + tn0;
                            for (uint32_t wi = 0u; wi < sub_w; ++wi) {
                                uint32_t dst_t = l1_b + (ki * sub_w + wi) * b_tile_bytes;
                                if (ki < cur_k && wi < cur_w) {
                                    noc_async_read_page(b_row_off + wi, b_acc, dst_t);
                                } else {
                                    bh_zero_l1_u32(dst_t, b_tile_bytes >> 2);
                                }
                            }
                        }
                        noc_async_read_barrier();
                    }
                    if (b_ndests > 0u) {
                        noc_semaphore_wait(b_sender_sem_ptr, b_ndests);
                        noc_semaphore_set(b_sender_sem_ptr, 0u);
                        uint64_t b_dst_mcast = get_noc_multicast_addr(bmx0, bmy0, bmx1, bmy1, l1_b);
                        noc_async_write_multicast(l1_b, b_dst_mcast, b_bytes, b_ndests);
                        noc_semaphore_set_multicast(b_valid_sem_addr, b_recv_sem_mcast, b_ndests);
                        noc_async_writes_flushed();
                    }
                    cb_push_back(cb_in1, b_blk);
                } else {
                    noc_semaphore_set(b_recv_sem_ptr, 0u);
                    noc_semaphore_inc(b_sender_sem_noc, 1u);
                    noc_semaphore_wait(b_recv_sem_ptr, 1u);
                    cb_push_back(cb_in1, b_blk);
                }
            }
            if (active_m && active_n) {
                uint32_t c_col_base0 = tn0 << 5;
                uint32_t c_tot_cols = (c_col_base0 + (sub_w << 5) <= n_cols) ? (sub_w << 5) : (n_cols - c_col_base0);
                if (has_bias != 0u) {
                    uint32_t b_u32[64];
                    bh_read_f32_cached(bias_acc, bias_elem_off + c_col_base0, c_tot_cols, b_u32, bias_pc);
                    for (uint32_t j = 0u; j < c_tot_cols; ++j) {
                        bias_blk[j] = bh_u32_as_f32(b_u32[j]);
                    }
                }
                cb_wait_front(cb_out, c_blk);
                uint32_t l1_c = get_read_ptr(cb_out);
                if (out_chw == 0u) {
                    for (uint32_t hi = 0u; hi < mh; ++hi) {
                        uint32_t r_base = (tm0 + hi) << 5;
                        if (r_base >= m_rows) continue;
                        uint32_t r_lim = (r_base + 32u <= m_rows) ? 32u : (m_rows - r_base);
                        for (uint32_t wi = 0u; wi < cur_w; ++wi) {
                            uint32_t c_base = (tn0 + wi) << 5;
                            uint32_t c_lim = (c_base + 32u <= n_cols) ? 32u : (n_cols - c_base);
                            const uint16_t* tile16 = reinterpret_cast<const uint16_t*>(l1_c + (hi * sub_w + wi) * 2048u);
                            for (uint32_t r = 0u; r < r_lim; ++r) {
                                uint32_t face_r = (r >> 4) << 1;
                                uint32_t lr = r & 15u;
                                const uint16_t* f0 = tile16 + (face_r << 8) + (lr << 4);
                                const uint16_t* f1 = tile16 + ((face_r + 1u) << 8) + (lr << 4);
                                uint32_t c0 = (c_lim < 16u) ? c_lim : 16u;
                                for (uint32_t c = 0u; c < c0; ++c) {
                                    float v = bh_bf16_to_f32(f0[c]);
                                    if (has_bias != 0u) v += bias_blk[(wi << 5) + c];
                                    row_out[c] = bh_f32_as_u32(v);
                                }
                                for (uint32_t c = 16u; c < c_lim; ++c) {
                                    float v = bh_bf16_to_f32(f1[c - 16u]);
                                    if (has_bias != 0u) v += bias_blk[(wi << 5) + c];
                                    row_out[c] = bh_f32_as_u32(v);
                                }
                                uint32_t dst_off = c_elem_off + (r_base + r) * n_cols + c_base;
                                bh_write_f32_span(c_acc, dst_off, c_lim, row_out, stage_l1);
                            }
                        }
                    }
                } else {
                    for (uint32_t wi = 0u; wi < cur_w; ++wi) {
                        uint32_t oc_base = (tn0 + wi) << 5;
                        uint32_t oc_lim = (oc_base + 32u <= n_cols) ? 32u : (n_cols - oc_base);
                        for (uint32_t hi = 0u; hi < mh; ++hi) {
                            uint32_t p_base = (tm0 + hi) << 5;
                            if (p_base >= m_rows) continue;
                            uint32_t p_lim = (p_base + 32u <= m_rows) ? 32u : (m_rows - p_base);
                            const uint16_t* tile16 = reinterpret_cast<const uint16_t*>(l1_c + (hi * sub_w + wi) * 2048u);
                            for (uint32_t oc = 0u; oc < oc_lim; ++oc) {
                                float bv = (has_bias != 0u) ? bias_blk[(wi << 5) + oc] : 0.0f;
                                for (uint32_t p = 0u; p < p_lim; ++p) {
                                    float v = bh_bf16_to_f32(tile16[bh_tile_off(p, oc)]) + bv;
                                    row_out[p] = bh_f32_as_u32(v);
                                }
                                uint32_t dst_off = c_elem_off + (oc_base + oc) * m_rows + p_base;
                                bh_write_f32_span(c_acc, dst_off, p_lim, row_out, stage_l1);
                            }
                        }
                    }
                }
                cb_pop_front(cb_out, c_blk);
            }
        }
    }
}
