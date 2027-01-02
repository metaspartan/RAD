#include <cstdint>
#include "api/dataflow/dataflow_api.h"

struct BhCtrlHeaderDecFastW {
    uint32_t m_tokens;
    uint32_t pos0;
    uint32_t kv_len;
    uint32_t is_tree;
    uint32_t n_acc_prev;
    uint32_t ssm_in_slot;
    uint32_t ssm_out_slot;
    uint32_t ctrl_flags;
};

static inline void l1_fence_word_w(uint32_t addr) {
    const uint32_t v = *reinterpret_cast<const volatile uint32_t*>(addr);
    asm volatile("addi zero, %0, 0" :: "r"(v) : "memory");
}

static inline void zero_tile32_w(uint32_t l1_addr) {
    uint32_t* p = reinterpret_cast<uint32_t*>(l1_addr);
    for (uint32_t i = 0u; i < 512u; ++i) {
        p[i] = 0u;
    }
}

static inline void expand_tile8_to_tile32_w(uint32_t src_512, uint32_t dst_2048) {
    const uint32_t* s = reinterpret_cast<const uint32_t*>(src_512);
    uint32_t* d = reinterpret_cast<uint32_t*>(dst_2048);
    for (uint32_t i = 0u; i < 64u; ++i) {
        d[i] = s[i];
        d[128u + i] = s[64u + i];
    }
}

static inline uint32_t tile32_row_byte_off(uint32_t row, uint32_t half) {
    return ((((row >> 4) << 1) | half) << 9) + ((row & 15u) << 5);
}

struct BhMultiSeqTableDecFastW {
    uint32_t gdn_conv_addr[16];
    uint32_t gdn_ssm_addr[16];
    uint32_t ple_conv_addr[16];
    uint32_t alt_pad[96];
    uint32_t gdn_win_ke_addr[16];
    uint32_t gdn_win_g_addr[16];
};

static inline void zero_tile32_rows_from_w(uint32_t tile_addr, uint32_t start_row) {
    if (start_row >= 32u) {
        return;
    }
    uint32_t* base = reinterpret_cast<uint32_t*>(tile_addr);
    if (start_row <= 16u) {
        for (uint32_t r = start_row; r < 16u; ++r) {
            uint32_t* d0 = base + (r << 3);
            uint32_t* d1 = d0 + 128u;
            for (uint32_t c = 0u; c < 8u; ++c) {
                d0[c] = 0u;
                d1[c] = 0u;
            }
        }
        for (uint32_t i = 256u; i < 512u; ++i) {
            base[i] = 0u;
        }
    } else {
        for (uint32_t r = start_row - 16u; r < 16u; ++r) {
            uint32_t* d2 = base + 256u + (r << 3);
            uint32_t* d3 = d2 + 128u;
            for (uint32_t c = 0u; c < 8u; ++c) {
                d2[c] = 0u;
                d3[c] = 0u;
            }
        }
    }
}

void kernel_main() {
    constexpr uint32_t MULTI_MODE = get_compile_time_arg_val(0);
    constexpr auto s_ctrl_args = TensorAccessorArgs<1>();
    constexpr auto s_ss_args = TensorAccessorArgs<s_ctrl_args.next_compile_time_args_offset()>();
    constexpr auto s_out_args = TensorAccessorArgs<s_ss_args.next_compile_time_args_offset()>();
    constexpr auto s_cand_ke_args = TensorAccessorArgs<s_out_args.next_compile_time_args_offset()>();
    constexpr auto s_win_ke_args = TensorAccessorArgs<s_cand_ke_args.next_compile_time_args_offset()>();

    uint32_t ctrl_addr = get_common_arg_val<uint32_t>(0);
    uint32_t ss_addr = get_common_arg_val<uint32_t>(1);
    uint32_t out_addr = get_common_arg_val<uint32_t>(2);
    uint32_t cand_ke_addr = get_common_arg_val<uint32_t>(3);
    uint32_t win_ke_addr = get_common_arg_val<uint32_t>(4);
    uint32_t gdn_gi = get_common_arg_val<uint32_t>(5);

    constexpr tt::CBIndex cb_s_hi = tt::CBIndex::c_1;
    constexpr tt::CBIndex cb_e_win = tt::CBIndex::c_3;
    constexpr tt::CBIndex cb_out = tt::CBIndex::c_16;
    constexpr tt::CBIndex cb_cand_k = tt::CBIndex::c_17;
    constexpr tt::CBIndex cb_cand_e = tt::CBIndex::c_18;
    constexpr tt::CBIndex cb_wr_scr = tt::CBIndex::c_31;
    const uint32_t s_tb = get_tile_size(cb_s_hi);

    if constexpr (MULTI_MODE == 1u) {
        uint32_t grid_x = get_common_arg_val<uint32_t>(6);
        uint32_t n_lanes = get_common_arg_val<uint32_t>(7);
        uint32_t idx = get_absolute_logical_y() * grid_x + get_absolute_logical_x();
        uint32_t lane = idx >> 5;
        uint32_t vh = idx & 31u;
        if (lane >= n_lanes) {
            return;
        }

        const auto s_ctrl = TensorAccessor(s_ctrl_args, ctrl_addr);
        const auto s_out = TensorAccessor(s_out_args, out_addr);
        const auto s_mtbl = TensorAccessor(s_cand_ke_args, cand_ke_addr);

        const uint32_t scr = get_write_ptr(cb_wr_scr);
        const uint32_t l1_ctrl = scr;
        const uint32_t l1_par = scr + 64u;
        const uint32_t l1_prev = scr + 128u;
        const uint32_t l1_mtbl = scr + 192u;
        const uint32_t l1_zeros = scr + 960u;

        const uint64_t ctrl_noc0 = s_ctrl.get_noc_addr(0u);
        noc_async_read(ctrl_noc0, l1_ctrl, 64u);
        noc_async_read(ctrl_noc0 + 32800u, l1_par, 64u);
        noc_async_read(ctrl_noc0 + 33184u, l1_prev, 64u);
        noc_async_read(s_mtbl.get_noc_addr(0u), l1_mtbl, 704u);
        for (uint32_t i = 0u; i < 128u; ++i) {
            reinterpret_cast<uint32_t*>(l1_zeros)[i] = 0u;
        }
        noc_async_read_barrier();
        invalidate_l1_cache();

        const BhCtrlHeaderDecFastW* hdr = reinterpret_cast<const BhCtrlHeaderDecFastW*>(l1_ctrl);
        uint32_t m_valid = hdr->m_tokens;
        if (m_valid > 16u) {
            m_valid = 16u;
        }
        const uint32_t u_start = (m_valid * lane) / n_lanes;
        const uint32_t u_end = (m_valid * (lane + 1u)) / n_lanes;
        const uint32_t u_cnt = (u_end > u_start) ? (u_end - u_start) : 0u;
        if (u_cnt == 0u) {
            return;
        }

        const uint32_t* par_arr = reinterpret_cast<const uint32_t*>(l1_par);
        const uint32_t* prev_arr = reinterpret_cast<const uint32_t*>(l1_prev);
        const BhMultiSeqTableDecFastW* mtbl = reinterpret_cast<const BhMultiSeqTableDecFastW*>(l1_mtbl);

        uint32_t sids[8];
        uint32_t wlens[8];
        uint32_t hs0[8];
        for (uint32_t li = 0u; li < u_cnt; ++li) {
            uint32_t u = u_start + li;
            sids[li] = (par_arr[u] >> 16) & 0xFu;
            uint32_t wm = prev_arr[u];
            wlens[li] = wm & 0x3Fu;
            if (wlens[li] > 32u) {
                wlens[li] = 32u;
            }
            hs0[li] = (wm >> 6) & 1u;
        }

        const uint32_t s_base = gdn_gi * 512u + vh * 16u + 8u;
        const uint32_t ke_base = gdn_gi * 256u + vh * 8u;
        const uint32_t bank_rot = vh & 7u;
        for (uint32_t li = 0u; li < u_cnt; ++li) {
            uint32_t wlen_i = wlens[li];
            uint32_t hs0_i = hs0[li];
            if (hs0_i == 0u && wlen_i == 0u) {
                continue;
            }
            uint32_t sid = sids[li];
            uint32_t l_ew = 0u;
            if (hs0_i != 0u) {
                cb_reserve_back(cb_s_hi, 8u);
                const uint32_t l_shi = get_write_ptr(cb_s_hi);
                const auto s_ss_i = TensorAccessor(s_ss_args, mtbl->gdn_ssm_addr[sid], s_tb);
                for (uint32_t j = 0u; j < 8u; ++j) {
                    uint32_t jj = (j + bank_rot) & 7u;
                    noc_async_read_one_packet(s_ss_i.get_noc_addr(s_base + jj), l_shi + jj * s_tb, s_tb);
                }
            }
            if (wlen_i > 0u) {
                cb_reserve_back(cb_e_win, 4u);
                l_ew = get_write_ptr(cb_e_win);
                const auto s_wke_i = TensorAccessor(s_win_ke_args, mtbl->gdn_win_ke_addr[sid]);
                uint32_t rd_bytes = (wlen_i <= 16u) ? 1024u : 2048u;
                for (uint32_t d = 0u; d < 4u; ++d) {
                    noc_async_read_one_packet(s_wke_i.get_noc_addr(ke_base + 4u + d), l_ew + (d << 11), rd_bytes);
                }
            }
            noc_async_read_barrier();
            if (hs0_i != 0u) {
                cb_push_back(cb_s_hi, 8u);
            }
            if (wlen_i > 0u) {
                if (wlen_i < 32u) {
                    invalidate_l1_cache();
                    for (uint32_t d = 0u; d < 4u; ++d) {
                        zero_tile32_rows_from_w(l_ew + (d << 11), wlen_i);
                    }
                    l1_fence_word_w(l_ew + (3u << 11) + 2044u);
                }
                cb_push_back(cb_e_win, 4u);
            }
        }

        cb_wait_front(cb_cand_k, 4u);
        const uint32_t l_ck = get_read_ptr(cb_cand_k);
        for (uint32_t li = 0u; li < u_cnt; ++li) {
            uint32_t dst_r = wlens[li];
            if (dst_r < 32u) {
                const auto s_wke_i = TensorAccessor(s_win_ke_args, mtbl->gdn_win_ke_addr[sids[li]]);
                uint32_t off0 = tile32_row_byte_off(dst_r, 0u);
                uint32_t off1 = tile32_row_byte_off(dst_r, 1u);
                for (uint32_t d = 0u; d < 4u; ++d) {
                    uint64_t dst_noc = s_wke_i.get_noc_addr(ke_base + d);
                    uint32_t src_t = l_ck + (d << 9);
                    noc_async_write_one_packet(src_t + (li << 5), dst_noc + off0, 32u);
                    noc_async_write_one_packet(src_t + 256u + (li << 5), dst_noc + off1, 32u);
                }
            }
        }
        noc_async_writes_flushed();
        cb_pop_front(cb_cand_k, 4u);

        cb_wait_front(cb_cand_e, 4u);
        const uint32_t l_ce = get_read_ptr(cb_cand_e);
        for (uint32_t li = 0u; li < u_cnt; ++li) {
            uint32_t dst_r = wlens[li];
            if (dst_r < 32u) {
                const auto s_wke_i = TensorAccessor(s_win_ke_args, mtbl->gdn_win_ke_addr[sids[li]]);
                uint32_t off0 = tile32_row_byte_off(dst_r, 0u);
                uint32_t off1 = tile32_row_byte_off(dst_r, 1u);
                for (uint32_t d = 0u; d < 4u; ++d) {
                    uint64_t dst_noc = s_wke_i.get_noc_addr(ke_base + 4u + d);
                    uint32_t src_t = l_ce + (d << 9);
                    noc_async_write_one_packet(src_t + (li << 5), dst_noc + off0, 32u);
                    noc_async_write_one_packet(src_t + 256u + (li << 5), dst_noc + off1, 32u);
                }
            }
        }
        noc_async_writes_flushed();
        cb_pop_front(cb_cand_e, 4u);

        cb_wait_front(cb_out, 4u);
        const uint32_t l_o8 = get_read_ptr(cb_out);
        const uint32_t out_base = vh * 4u;
        const uint32_t pad_tall = (m_valid <= 8u) ? 8u : 16u;
        const uint32_t pad_rows = (lane + 1u == n_lanes && m_valid < pad_tall) ? (pad_tall - m_valid) : 0u;
        if (pad_rows > 0u) {
            l1_fence_word_w(l1_zeros + 508u);
        }
        for (uint32_t d = 0u; d < 4u; ++d) {
            uint64_t dst_noc = s_out.get_noc_addr(out_base + d);
            uint32_t src_t = l_o8 + (d << 9);
            noc_async_write_one_packet(src_t, dst_noc + (u_start << 5), u_cnt << 5);
            noc_async_write_one_packet(src_t + 256u, dst_noc + 512u + (u_start << 5), u_cnt << 5);
            if (pad_rows > 0u) {
                noc_async_write_one_packet(l1_zeros, dst_noc + (m_valid << 5), pad_rows << 5);
                noc_async_write_one_packet(l1_zeros, dst_noc + 512u + (m_valid << 5), pad_rows << 5);
            }
        }
        noc_async_write_barrier();
        cb_pop_front(cb_out, 4u);
        return;
    }

    uint32_t vh = get_absolute_logical_y() * 8u + get_absolute_logical_x();

    const auto s_ctrl = TensorAccessor(s_ctrl_args, ctrl_addr);
    const auto s_ss = TensorAccessor(s_ss_args, ss_addr, s_tb);
    const auto s_out = TensorAccessor(s_out_args, out_addr);
    const auto s_cand_ke = TensorAccessor(s_cand_ke_args, cand_ke_addr);
    const auto s_win_ke = TensorAccessor(s_win_ke_args, win_ke_addr);

    const uint32_t scr = get_write_ptr(cb_wr_scr);
    const uint32_t l1_ctrl = scr;
    const uint32_t l1_out_32 = scr + 64u;

    noc_async_read(s_ctrl.get_noc_addr(0u), l1_ctrl, 64u);
    noc_async_read_barrier();
    invalidate_l1_cache();

    const BhCtrlHeaderDecFastW* hdr = reinterpret_cast<const BhCtrlHeaderDecFastW*>(l1_ctrl);
    uint32_t m_valid = hdr->m_tokens;
    if (m_valid == 0u) {
        m_valid = 1u;
    }
    if (m_valid > 8u) {
        m_valid = 8u;
    }
    const uint32_t is_tree = hdr->is_tree;
    uint32_t win_len = hdr->ssm_in_slot;
    if (win_len > 32u) {
        win_len = 32u;
    }
    const uint32_t has_s0 = (hdr->ssm_out_slot != 0u) ? 1u : 0u;

    if (has_s0 != 0u) {
        cb_reserve_back(cb_s_hi, 8u);
        const uint32_t l_shi = get_write_ptr(cb_s_hi);
        const uint32_t s_base = gdn_gi * 512u + vh * 16u + 8u;
        const uint32_t bank_rot = vh & 7u;
        for (uint32_t j = 0u; j < 8u; ++j) {
            uint32_t jj = (j + bank_rot) & 7u;
            noc_async_read_one_packet(s_ss.get_noc_addr(s_base + jj), l_shi + jj * s_tb, s_tb);
        }
        for (uint32_t d = 0u; d < 4u; ++d) {
            zero_tile32_w(l1_out_32 + (d << 11));
        }
        noc_async_read_barrier();
        cb_push_back(cb_s_hi, 8u);
    } else {
        for (uint32_t d = 0u; d < 4u; ++d) {
            zero_tile32_w(l1_out_32 + (d << 11));
        }
    }

    const uint32_t ke_base = gdn_gi * 256u + vh * 8u;

    cb_wait_front(cb_cand_k, 4u);
    const uint32_t l_ck = get_read_ptr(cb_cand_k);
    if (is_tree != 0u) {
        for (uint32_t d = 0u; d < 4u; ++d) {
            noc_async_write_page(ke_base + d, s_cand_ke, l_ck + (d << 9));
        }
    } else {
        for (uint32_t d = 0u; d < 4u; ++d) {
            uint64_t dst_noc = s_win_ke.get_noc_addr(ke_base + d);
            uint32_t src_t = l_ck + (d << 9);
            for (uint32_t r = 0u; r < m_valid; ++r) {
                uint32_t dst_r = win_len + r;
                if (dst_r < 32u) {
                    noc_async_write(src_t + (r << 5), dst_noc + tile32_row_byte_off(dst_r, 0u), 32u);
                    noc_async_write(src_t + 256u + (r << 5), dst_noc + tile32_row_byte_off(dst_r, 1u), 32u);
                }
            }
        }
    }
    noc_async_writes_flushed();
    cb_pop_front(cb_cand_k, 4u);

    cb_wait_front(cb_cand_e, 4u);
    const uint32_t l_ce = get_read_ptr(cb_cand_e);
    if (is_tree != 0u) {
        for (uint32_t d = 0u; d < 4u; ++d) {
            noc_async_write_page(ke_base + 4u + d, s_cand_ke, l_ce + (d << 9));
        }
    } else {
        for (uint32_t d = 0u; d < 4u; ++d) {
            uint64_t dst_noc = s_win_ke.get_noc_addr(ke_base + 4u + d);
            uint32_t src_t = l_ce + (d << 9);
            for (uint32_t r = 0u; r < m_valid; ++r) {
                uint32_t dst_r = win_len + r;
                if (dst_r < 32u) {
                    noc_async_write(src_t + (r << 5), dst_noc + tile32_row_byte_off(dst_r, 0u), 32u);
                    noc_async_write(src_t + 256u + (r << 5), dst_noc + tile32_row_byte_off(dst_r, 1u), 32u);
                }
            }
        }
    }
    noc_async_writes_flushed();
    cb_pop_front(cb_cand_e, 4u);

    cb_wait_front(cb_out, 4u);
    invalidate_l1_cache();
    const uint32_t l_o8 = get_read_ptr(cb_out);
    for (uint32_t d = 0u; d < 4u; ++d) {
        expand_tile8_to_tile32_w(l_o8 + (d << 9), l1_out_32 + (d << 11));
    }
    l1_fence_word_w(l1_out_32 + (3u << 11) + 764u);
    const uint32_t out_base = vh * 4u;
    for (uint32_t d = 0u; d < 4u; ++d) {
        noc_async_write_page(out_base + d, s_out, l1_out_32 + (d << 11));
    }
    noc_async_write_barrier();
    cb_pop_front(cb_out, 4u);
}
