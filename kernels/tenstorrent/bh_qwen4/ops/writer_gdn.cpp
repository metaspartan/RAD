#include <cstdint>
#include "api/dataflow/dataflow_api.h"
#include "../bh_qwen4_layout.hpp"

struct BhCtrlHeaderLocal {
    uint32_t m_tokens;
    uint32_t pos0;
    uint32_t kv_len;
    uint32_t is_tree;
    uint32_t n_acc_prev;
    uint32_t ssm_in_slot;
    uint32_t ssm_out_slot;
    uint32_t ctrl_flags;
    int32_t tok_ids[4096];
    int32_t pos_ids[4096];
    int32_t parent[32];
    uint64_t anc_mask[32];
    int32_t prev_path[32];
    uint32_t tail_pad[8];
};

static constexpr uint32_t BH_SSM_RING_SLOTS_W = 33u;

static_assert(sizeof(BhCtrlHeaderLocal) == 33344u, "ctrl size mismatch");

static inline void copy_row0_to_row(const uint16_t* src, uint16_t* dst, uint32_t dst_r) {
    uint32_t df = (dst_r >> 4) << 1;
    uint32_t dr = dst_r & 15u;
    const uint32_t* s0 = reinterpret_cast<const uint32_t*>(src);
    const uint32_t* s1 = reinterpret_cast<const uint32_t*>(src + 256u);
    uint32_t* d0 = reinterpret_cast<uint32_t*>(dst + (df << 8) + (dr << 4));
    uint32_t* d1 = reinterpret_cast<uint32_t*>(dst + ((df + 1u) << 8) + (dr << 4));
    for (uint32_t c = 0; c < 8u; ++c) {
        d0[c] = s0[c];
        d1[c] = s1[c];
    }
}

static inline void zero_tile_rows_from(uint32_t tile_addr, uint32_t start_row) {
    if (start_row >= 32u) {
        return;
    }
    uint32_t* base = reinterpret_cast<uint32_t*>(tile_addr);
    if (start_row <= 16u) {
        uint32_t n = (16u - start_row) << 3;
        uint32_t off = start_row << 3;
        uint32_t* d0 = base + off;
        uint32_t* d1 = base + 128u + off;
        for (uint32_t i = 0u; i < n; ++i) {
            d0[i] = 0u;
            d1[i] = 0u;
        }
        for (uint32_t i = 256u; i < 512u; ++i) {
            base[i] = 0u;
        }
    } else {
        uint32_t r0 = start_row - 16u;
        uint32_t n = (16u - r0) << 3;
        uint32_t off = r0 << 3;
        uint32_t* d2 = base + 256u + off;
        uint32_t* d3 = base + 384u + off;
        for (uint32_t i = 0u; i < n; ++i) {
            d2[i] = 0u;
            d3[i] = 0u;
        }
    }
}

static inline void zero_tile32_wr(uint32_t tile_addr) {
    uint32_t* p = reinterpret_cast<uint32_t*>(tile_addr);
    for (uint32_t i = 0u; i < 512u; ++i) {
        p[i] = 0u;
    }
}

static inline void zero_tile_bytes_wr(uint32_t tile_addr, uint32_t n_bytes) {
    uint32_t* p = reinterpret_cast<uint32_t*>(tile_addr);
    const uint32_t n_u32 = n_bytes >> 2;
    for (uint32_t i = 0u; i < n_u32; ++i) {
        p[i] = 0u;
    }
}

static inline void copy_tile8_rows_to_tile32(uint32_t src_512, uint32_t dst_2048, uint32_t dst_r0, uint32_t n_rows) {
    const uint32_t* s0 = reinterpret_cast<const uint32_t*>(src_512);
    const uint32_t* s1 = s0 + 64u;
    uint32_t* d0 = reinterpret_cast<uint32_t*>(dst_2048) + (dst_r0 << 3);
    uint32_t* d1 = d0 + 128u;
    uint32_t n_u32 = n_rows << 3;
    for (uint32_t i = 0u; i < n_u32; ++i) {
        d0[i] = s0[i];
        d1[i] = s1[i];
    }
}

static inline void copy_tile8_row_to_tile32_wr(uint32_t src_512, uint32_t sr, uint32_t dst_2048, uint32_t dr) {
    const uint32_t* s0 = reinterpret_cast<const uint32_t*>(src_512) + (sr << 3);
    const uint32_t* s1 = s0 + 64u;
    const uint32_t df = (dr >> 4) << 1;
    const uint32_t dr16 = dr & 15u;
    uint32_t* d0 = reinterpret_cast<uint32_t*>(dst_2048) + (df << 7) + (dr16 << 3);
    uint32_t* d1 = reinterpret_cast<uint32_t*>(dst_2048) + ((df + 1u) << 7) + (dr16 << 3);
    for (uint32_t c = 0u; c < 8u; ++c) {
        d0[c] = s0[c];
        d1[c] = s1[c];
    }
}

static inline void copy_16_tiles_l1(uint32_t src_addr, uint32_t dst_addr) {
    const uint32_t* s = reinterpret_cast<const uint32_t*>(src_addr);
    uint32_t* d = reinterpret_cast<uint32_t*>(dst_addr);
    for (uint32_t i = 0; i < 8192u; ++i) {
        d[i] = s[i];
    }
}

static inline uint32_t gdn_lut_byte_wr(const uint32_t* lut, uint32_t idx) {
    return (lut[idx >> 2] >> ((idx & 3u) << 3)) & 0xFFu;
}

template <uint32_t STAGE, uint32_t TREE_MODE>
static inline void run_gdn_writer() {
    if constexpr (STAGE == 0u) {
        constexpr uint32_t conv_tiles = 256u;
        constexpr auto s_out_args = TensorAccessorArgs<(STAGE - 0u) + 1u>();
        uint32_t out_addr = get_arg_val<uint32_t>(0);
        uint32_t start_td = get_arg_val<uint32_t>(1);
        uint32_t num_td = get_arg_val<uint32_t>(2);
        uint32_t mt_rt = get_arg_val<uint32_t>(3);
        const auto s_out = TensorAccessor(s_out_args, out_addr);
        constexpr tt::CBIndex cb_out = tt::CBIndex::c_16;

        uint32_t end_td = start_td + num_td;
        for (uint32_t td = start_td; td < end_td; ++td) {
            for (uint32_t tm = 0; tm < mt_rt; ++tm) {
                cb_wait_front(cb_out, 1);
                noc_async_write_page(tm * conv_tiles + td, s_out, get_read_ptr(cb_out));
                noc_async_writes_flushed();
                cb_pop_front(cb_out, 1);
            }
        }
        noc_async_write_barrier();
    } else if constexpr (STAGE == 1u) {
        constexpr auto s_ctrl_args = TensorAccessorArgs<(STAGE - 1u) + (TREE_MODE - TREE_MODE) + 2u>();
        constexpr auto s_ss_args = TensorAccessorArgs<s_ctrl_args.next_compile_time_args_offset()>();
        constexpr auto s_ts_args = TensorAccessorArgs<s_ss_args.next_compile_time_args_offset()>();
        constexpr auto s_out_args = TensorAccessorArgs<s_ts_args.next_compile_time_args_offset()>();

        constexpr tt::CBIndex cb_s_prev = tt::CBIndex::c_13;
        constexpr tt::CBIndex cb_stage = tt::CBIndex::c_14;
        constexpr tt::CBIndex cb_ctrl_wr = tt::CBIndex::c_15;
        constexpr tt::CBIndex cb_out = tt::CBIndex::c_16;
        constexpr tt::CBIndex cb_ack = tt::CBIndex::c_19;
        constexpr tt::CBIndex cb_s_wr = tt::CBIndex::c_20;

            if constexpr (TREE_MODE == 4u) {
                constexpr tt::CBIndex cb_s_hi = tt::CBIndex::c_1;
                constexpr auto s_mtbl_args = TensorAccessorArgs<(TREE_MODE - 4u) + s_out_args.next_compile_time_args_offset()>();
                constexpr uint32_t PAIR_MODE = get_compile_time_arg_val(s_mtbl_args.next_compile_time_args_offset());
                uint32_t n_lanes = get_common_arg_val<uint32_t>(5);
                if (n_lanes == 0u) {
                    n_lanes = 1u;
                }
                const uint32_t gx = get_common_arg_val<uint32_t>(7);
                const uint32_t lx = get_absolute_logical_x();
                const uint32_t ly = get_absolute_logical_y();
                const uint32_t ci = ly * gx + lx;
                if (ci >= (n_lanes << 5)) {
                    return;
                }
                const uint32_t lane = ci >> 5;
                const uint32_t vh = ci & 31u;
                const uint32_t h_base = vh * 16u;

                const uint32_t ctrl_addr = get_common_arg_val<uint32_t>(0);
                const uint32_t out_addr = get_common_arg_val<uint32_t>(1);
                const uint32_t mtbl_addr = get_common_arg_val<uint32_t>(2);
                const uint32_t m_tokens_rt = get_common_arg_val<uint32_t>(3);
                const uint32_t ssm_tile_off = get_common_arg_val<uint32_t>(4);
                const uint32_t sem_done_id = get_common_arg_val<uint32_t>(6);
                uint32_t px_lut[4];
                uint32_t py_lut[4];
                for (uint32_t i = 0u; i < 4u; ++i) {
                    px_lut[i] = get_common_arg_val<uint32_t>(8u + i);
                    py_lut[i] = get_common_arg_val<uint32_t>(12u + i);
                }
                const uint32_t lane0_x = gdn_lut_byte_wr(px_lut, vh % gx);
                const uint32_t lane0_y = gdn_lut_byte_wr(py_lut, vh / gx);
                const uint32_t s_base = ssm_tile_off + h_base;

                const auto s_ctrl = TensorAccessor(s_ctrl_args, ctrl_addr);
                const auto s_out = TensorAccessor(s_out_args, out_addr);
                const auto s_mtbl = TensorAccessor(s_mtbl_args, mtbl_addr);
                uint32_t l1_ctrl = get_write_ptr(cb_ctrl_wr);
                uint64_t ctrl_noc0 = s_ctrl.get_noc_addr(0u);
                uint32_t l1_mtbl = get_write_ptr(tt::CBIndex::c_23);
                noc_async_read_one_packet(ctrl_noc0, l1_ctrl, 64u);
                if constexpr (PAIR_MODE == 2u) {
                    noc_async_read_one_packet(ctrl_noc0 + 16384u, l1_ctrl + 64u, 192u);
                    noc_async_read_one_packet(ctrl_noc0 + 32768u, l1_ctrl + 256u, 128u);
                    noc_async_read_one_packet(ctrl_noc0 + 33280u, l1_ctrl + 384u, 64u);
                    noc_async_read_one_packet(s_mtbl.get_noc_addr(0u), l1_mtbl, 576u);
                } else if constexpr (PAIR_MODE == 1u) {
                    noc_async_read_one_packet(ctrl_noc0 + 16384u, l1_ctrl + 64u, 128u);
                    noc_async_read_one_packet(ctrl_noc0 + 33280u, l1_ctrl + 192u, 64u);
                    noc_async_read_one_packet(s_mtbl.get_noc_addr(0u), l1_mtbl, 320u);
                } else {
                    noc_async_read_one_packet(ctrl_noc0 + 16384u, l1_ctrl + 64u, 64u);
                    noc_async_read_one_packet(ctrl_noc0 + 33280u, l1_ctrl + 128u, 64u);
                    noc_async_read_one_packet(s_mtbl.get_noc_addr(0u), l1_mtbl, 128u);
                }
                noc_async_read_barrier();
                invalidate_l1_cache();
                const BhCtrlHeaderLocal* hdr = reinterpret_cast<const BhCtrlHeaderLocal*>(l1_ctrl);
                uint32_t mv = hdr->m_tokens;
                if (mv > m_tokens_rt) {
                    mv = m_tokens_rt;
                }
                uint32_t n_units_v = 1u;
                if constexpr (PAIR_MODE == 2u) {
                    if (mv == 0u) {
                        mv = 1u;
                    }
                    if (mv > 32u) {
                        mv = 32u;
                    }
                    n_units_v = hdr->pos0;
                    if (n_units_v == 0u) {
                        n_units_v = 1u;
                    }
                    if (n_units_v > 16u) {
                        n_units_v = 16u;
                    }
                } else if constexpr (PAIR_MODE == 1u) {
                    if (mv < 2u) {
                        mv = 2u;
                    }
                    if (mv > 16u) {
                        mv = 16u;
                    }
                    mv &= ~1u;
                    n_units_v = mv >> 1;
                } else {
                    if (mv == 0u) {
                        mv = 1u;
                    }
                    if (mv > 8u) {
                        mv = 8u;
                    }
                    n_units_v = mv;
                }
                const uint32_t n_units = n_units_v;
                const uint32_t base = n_units / n_lanes;
                const uint32_t rem = n_units % n_lanes;
                const uint32_t u_start = lane * base + ((lane < rem) ? lane : rem);
                const uint32_t u_cnt = base + ((lane < rem) ? 1u : 0u);
                const uint32_t r_start = (PAIR_MODE == 1u) ? (u_start << 1) : u_start;
                const uint32_t r_cnt = (PAIR_MODE == 1u) ? (u_cnt << 1) : u_cnt;
                if (lane > 0u && u_cnt == 0u) {
                    return;
                }
                int32_t my_pos[8];
                uint32_t my_off[8];
                uint32_t my_k[8];
                uint32_t my_ssm[8][4];
                const int32_t* pos_p = reinterpret_cast<const int32_t*>(l1_ctrl + 96u);
                const int32_t* par_p = reinterpret_cast<const int32_t*>(l1_ctrl + 288u);
                const uint32_t* seq_p = reinterpret_cast<const uint32_t*>(l1_ctrl + ((PAIR_MODE == 2u) ? 416u : ((PAIR_MODE == 1u) ? 224u : 160u)));
                const BhMultiSeqTable* tbl = reinterpret_cast<const BhMultiSeqTable*>(l1_mtbl);
                for (uint32_t li = 0u; li < u_cnt; ++li) {
                    const uint32_t ui = u_start + li;
                    uint32_t seq = (ui < 8u) ? (seq_p[ui] & 15u) : 0u;
                    if constexpr (PAIR_MODE == 2u) {
                        uint32_t pk = static_cast<uint32_t>(par_p[ui]);
                        if ((pk >> 16) != 0u || ui >= 8u) {
                            seq = (pk >> 16) & 15u;
                        }
                        my_off[li] = (pk >> 8) & 0xFFu;
                        uint32_t ku = pk & 0xFFu;
                        if (ku == 0u) {
                            ku = 1u;
                        }
                        if (ku > 4u) {
                            ku = 4u;
                        }
                        my_k[li] = ku;
                        my_pos[li] = pos_p[my_off[li]];
                        my_ssm[li][0] = tbl->gdn_ssm_addr[seq];
                        my_ssm[li][1] = tbl->pad[16u + seq];
                        my_ssm[li][2] = tbl->pad[48u + seq];
                        my_ssm[li][3] = tbl->pad[80u + seq];
                    } else if constexpr (PAIR_MODE == 1u) {
                        my_off[li] = ui << 1;
                        my_k[li] = 2u;
                        my_pos[li] = pos_p[ui << 1];
                        my_ssm[li][0] = tbl->gdn_ssm_addr[seq];
                        my_ssm[li][1] = tbl->pad[16u + seq];
                        my_ssm[li][2] = 0u;
                        my_ssm[li][3] = 0u;
                    } else {
                        my_off[li] = ui;
                        my_k[li] = 1u;
                        my_pos[li] = pos_p[ui];
                        my_ssm[li][0] = tbl->gdn_ssm_addr[seq];
                        my_ssm[li][1] = 0u;
                        my_ssm[li][2] = 0u;
                        my_ssm[li][3] = 0u;
                    }
                }

                const uint32_t s_tb = get_tile_size(cb_s_hi);
                const uint32_t bank_rot = (vh + lane * 3u) & 7u;
                cb_reserve_back(cb_s_hi, 8u);
                uint32_t l_shi0 = get_write_ptr(cb_s_hi);
                if (my_pos[0] > 0) {
                    const auto s_ss0 = TensorAccessor(s_ss_args, my_ssm[0][0], s_tb);
                    for (uint32_t j = 0u; j < 8u; ++j) {
                        uint32_t jj = (j + bank_rot) & 7u;
                        noc_async_read_one_packet(s_ss0.get_noc_addr(s_base + 8u + jj), l_shi0 + jj * s_tb, s_tb);
                    }
                }
                uint32_t l1_st = get_write_ptr(cb_stage);
                if (lane == 0u) {
                    for (uint32_t d = 0u; d < 4u; ++d) {
                        zero_tile_rows_from(l1_st + (d << 11), mv);
                    }
                }
                if (my_pos[0] > 0) {
                    noc_async_read_barrier();
                } else {
                    for (uint32_t j = 0u; j < 8u; ++j) {
                        zero_tile_bytes_wr(l_shi0 + j * s_tb, s_tb);
                    }
                    const uint32_t f_z0 = *reinterpret_cast<const volatile uint32_t*>(l_shi0 + 8u * s_tb - 4u);
                    asm volatile("addi zero, %0, 0" :: "r"(f_z0) : "memory");
                }
                cb_push_back(cb_s_hi, 8u);

                if (u_cnt > 1u) {
                    cb_reserve_back(cb_s_hi, 8u);
                    uint32_t l_shi1 = get_write_ptr(cb_s_hi);
                    if (my_pos[1] > 0) {
                        const auto s_ss1 = TensorAccessor(s_ss_args, my_ssm[1][0], s_tb);
                        for (uint32_t j = 0u; j < 8u; ++j) {
                            uint32_t jj = (j + bank_rot) & 7u;
                            noc_async_read_one_packet(s_ss1.get_noc_addr(s_base + 8u + jj), l_shi1 + jj * s_tb, s_tb);
                        }
                    }
                }

                if constexpr (PAIR_MODE == 2u) {
                    bool wr_pending = false;
                    uint32_t u_pos = 0u;
                    while (u_pos < u_cnt) {
                        uint32_t mb_u0 = u_pos;
                        uint32_t mb_r = 0u;
                        while (u_pos < u_cnt && mb_r + my_k[u_pos] <= 8u) {
                            mb_r += my_k[u_pos];
                            ++u_pos;
                        }
                        uint32_t mb_u1 = u_pos;

                        for (uint32_t li = mb_u0; li < mb_u1; ++li) {
                            uint32_t ku = my_k[li];
                            for (uint32_t st = 0u; st < ku; ++st) {
                                const auto s_ss_st = TensorAccessor(s_ss_args, my_ssm[li][st], s_tb);
                                if (wr_pending) {
                                    cb_wait_front(cb_s_wr, 16u);
                                    noc_async_writes_flushed();
                                    cb_pop_front(cb_s_wr, 8u);
                                } else {
                                    cb_wait_front(cb_s_wr, 8u);
                                }
                                uint32_t l_sw0 = get_read_ptr(cb_s_wr);
                                for (uint32_t j = 0u; j < 8u; ++j) {
                                    uint32_t jj = (j + bank_rot) & 7u;
                                    noc_async_write_one_packet(l_sw0 + jj * s_tb, s_ss_st.get_noc_addr(s_base + jj), s_tb);
                                }
                                wr_pending = true;

                                if (st == 0u && li + 1u < u_cnt) {
                                    uint32_t l_shi_n = get_write_ptr(cb_s_hi);
                                    if (my_pos[li + 1u] > 0) {
                                        noc_async_read_barrier();
                                    } else {
                                        for (uint32_t j = 0u; j < 8u; ++j) {
                                            zero_tile_bytes_wr(l_shi_n + j * s_tb, s_tb);
                                        }
                                        const uint32_t f_zn = *reinterpret_cast<const volatile uint32_t*>(l_shi_n + 8u * s_tb - 4u);
                                        asm volatile("addi zero, %0, 0" :: "r"(f_zn) : "memory");
                                    }
                                    cb_push_back(cb_s_hi, 8u);
                                }

                                cb_wait_front(cb_s_wr, 16u);
                                noc_async_writes_flushed();
                                cb_pop_front(cb_s_wr, 8u);
                                uint32_t l_sw1 = get_read_ptr(cb_s_wr);
                                for (uint32_t j = 0u; j < 8u; ++j) {
                                    uint32_t jj = (j + bank_rot) & 7u;
                                    noc_async_write_one_packet(l_sw1 + jj * s_tb, s_ss_st.get_noc_addr(s_base + 8u + jj), s_tb);
                                }
                            }
                            if (li + 2u < u_cnt) {
                                cb_reserve_back(cb_s_hi, 8u);
                                uint32_t l_shi_n2 = get_write_ptr(cb_s_hi);
                                if (my_pos[li + 2u] > 0) {
                                    const auto s_ss_n2 = TensorAccessor(s_ss_args, my_ssm[li + 2u][0], s_tb);
                                    for (uint32_t j = 0u; j < 8u; ++j) {
                                        uint32_t jj = (j + bank_rot) & 7u;
                                        noc_async_read_one_packet(s_ss_n2.get_noc_addr(s_base + 8u + jj), l_shi_n2 + jj * s_tb, s_tb);
                                    }
                                }
                            }
                        }

                        cb_wait_front(cb_out, 4u);
                        if (wr_pending) {
                            noc_async_writes_flushed();
                            cb_pop_front(cb_s_wr, 8u);
                            wr_pending = false;
                        }
                        uint32_t l_o8 = get_read_ptr(cb_out);
                        if (lane > 0u) {
                            uint32_t loc = 0u;
                            for (uint32_t li = mb_u0; li < mb_u1; ++li) {
                                uint32_t ku = my_k[li];
                                uint32_t r0 = my_off[li];
                                for (uint32_t st = 0u; st < ku; ++st, ++loc) {
                                    uint32_t dst_r = r0 + st;
                                    uint32_t f_off = ((dst_r >> 4) << 10) + ((dst_r & 15u) << 5);
                                    for (uint32_t d = 0u; d < 4u; ++d) {
                                        uint32_t dst_off0 = (d << 11) + f_off;
                                        uint32_t dst_off1 = dst_off0 + 512u;
                                        noc_async_write_one_packet(l_o8 + (d << 9) + (loc << 5), get_noc_addr(lane0_x, lane0_y, l1_st + dst_off0), 32u);
                                        noc_async_write_one_packet(l_o8 + (d << 9) + 256u + (loc << 5), get_noc_addr(lane0_x, lane0_y, l1_st + dst_off1), 32u);
                                    }
                                }
                            }
                            noc_async_write_barrier();
                        } else {
                            invalidate_l1_cache();
                            uint32_t loc = 0u;
                            for (uint32_t li = mb_u0; li < mb_u1; ++li) {
                                uint32_t ku = my_k[li];
                                uint32_t r0 = my_off[li];
                                for (uint32_t st = 0u; st < ku; ++st, ++loc) {
                                    for (uint32_t d = 0u; d < 4u; ++d) {
                                        copy_tile8_row_to_tile32_wr(l_o8 + (d << 9), loc, l1_st + (d << 11), r0 + st);
                                    }
                                }
                            }
                        }
                        cb_pop_front(cb_out, 4u);
                    }
                    if (lane > 0u) {
                        uint32_t sem_done_addr = get_semaphore(sem_done_id);
                        noc_semaphore_inc(get_noc_addr(lane0_x, lane0_y, sem_done_addr), 1u);
                        noc_async_atomic_barrier();
                        return;
                    }
                    const uint32_t f_st = *reinterpret_cast<const volatile uint32_t*>(l1_st + (3u << 11) + 2044u);
                    asm volatile("addi zero, %0, 0" :: "r"(f_st) : "memory");
                    uint32_t expected_remote = (n_units > 1u) ? (((n_lanes - 1u) < (n_units - 1u)) ? (n_lanes - 1u) : (n_units - 1u)) : 0u;
                    if (expected_remote > 0u) {
                        volatile tt_l1_ptr uint32_t* sem_done_ptr = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(sem_done_id));
                        noc_semaphore_wait(sem_done_ptr, expected_remote);
                        noc_semaphore_set(sem_done_ptr, 0u);
                    }
                    uint32_t out_base = vh * 4u;
                    for (uint32_t d = 0u; d < 4u; ++d) {
                        noc_async_write_one_packet(l1_st + (d << 11), s_out.get_noc_addr(out_base + d), 2048u);
                    }
                    noc_async_write_barrier();
                    return;
                }

                bool wr_pending = false;
                for (uint32_t li = 0u; li < u_cnt; ++li) {
                    const auto s_ss_a = TensorAccessor(s_ss_args, my_ssm[li][0], s_tb);

                    if (wr_pending) {
                        cb_wait_front(cb_s_wr, 16u);
                        noc_async_writes_flushed();
                        cb_pop_front(cb_s_wr, 8u);
                    } else {
                        cb_wait_front(cb_s_wr, 8u);
                    }
                    uint32_t l_sw0 = get_read_ptr(cb_s_wr);
                    for (uint32_t j = 0u; j < 8u; ++j) {
                        uint32_t jj = (j + bank_rot) & 7u;
                        noc_async_write_one_packet(l_sw0 + jj * s_tb, s_ss_a.get_noc_addr(s_base + jj), s_tb);
                    }
                    wr_pending = true;

                    if (li + 1u < u_cnt) {
                        uint32_t l_shi_n = get_write_ptr(cb_s_hi);
                        if (my_pos[li + 1u] > 0) {
                            noc_async_read_barrier();
                        } else {
                            for (uint32_t j = 0u; j < 8u; ++j) {
                                zero_tile_bytes_wr(l_shi_n + j * s_tb, s_tb);
                            }
                            const uint32_t f_zn = *reinterpret_cast<const volatile uint32_t*>(l_shi_n + 8u * s_tb - 4u);
                            asm volatile("addi zero, %0, 0" :: "r"(f_zn) : "memory");
                        }
                        cb_push_back(cb_s_hi, 8u);
                    }

                    cb_wait_front(cb_s_wr, 16u);
                    noc_async_writes_flushed();
                    cb_pop_front(cb_s_wr, 8u);
                    uint32_t l_sw1 = get_read_ptr(cb_s_wr);
                    for (uint32_t j = 0u; j < 8u; ++j) {
                        uint32_t jj = (j + bank_rot) & 7u;
                        noc_async_write_one_packet(l_sw1 + jj * s_tb, s_ss_a.get_noc_addr(s_base + 8u + jj), s_tb);
                    }

                    if constexpr (PAIR_MODE == 1u) {
                        const auto s_ss_d = TensorAccessor(s_ss_args, my_ssm[li][1], s_tb);

                        cb_wait_front(cb_s_wr, 16u);
                        noc_async_writes_flushed();
                        cb_pop_front(cb_s_wr, 8u);
                        uint32_t l_sw2 = get_read_ptr(cb_s_wr);
                        for (uint32_t j = 0u; j < 8u; ++j) {
                            uint32_t jj = (j + bank_rot) & 7u;
                            noc_async_write_one_packet(l_sw2 + jj * s_tb, s_ss_d.get_noc_addr(s_base + jj), s_tb);
                        }

                        cb_wait_front(cb_s_wr, 16u);
                        noc_async_writes_flushed();
                        cb_pop_front(cb_s_wr, 8u);
                        uint32_t l_sw3 = get_read_ptr(cb_s_wr);
                        for (uint32_t j = 0u; j < 8u; ++j) {
                            uint32_t jj = (j + bank_rot) & 7u;
                            noc_async_write_one_packet(l_sw3 + jj * s_tb, s_ss_d.get_noc_addr(s_base + 8u + jj), s_tb);
                        }
                    }

                    if (li + 2u < u_cnt) {
                        cb_reserve_back(cb_s_hi, 8u);
                        uint32_t l_shi_n2 = get_write_ptr(cb_s_hi);
                        if (my_pos[li + 2u] > 0) {
                            const auto s_ss_n2 = TensorAccessor(s_ss_args, my_ssm[li + 2u][0], s_tb);
                            for (uint32_t j = 0u; j < 8u; ++j) {
                                uint32_t jj = (j + bank_rot) & 7u;
                                noc_async_read_one_packet(s_ss_n2.get_noc_addr(s_base + 8u + jj), l_shi_n2 + jj * s_tb, s_tb);
                            }
                        }
                    }
                }

                cb_wait_front(cb_out, 4u);
                if (wr_pending) {
                    noc_async_writes_flushed();
                    cb_pop_front(cb_s_wr, 8u);
                }
                uint32_t l_o8 = get_read_ptr(cb_out);
                if (lane > 0u) {
                    uint32_t row_off = r_start << 5;
                    uint32_t span_bytes = r_cnt << 5;
                    for (uint32_t d = 0u; d < 4u; ++d) {
                        uint32_t dst_off0 = (d << 11) + row_off;
                        uint32_t dst_off1 = dst_off0 + 512u;
                        noc_async_write_one_packet(l_o8 + (d << 9), get_noc_addr(lane0_x, lane0_y, l1_st + dst_off0), span_bytes);
                        noc_async_write_one_packet(l_o8 + (d << 9) + 256u, get_noc_addr(lane0_x, lane0_y, l1_st + dst_off1), span_bytes);
                    }
                    noc_async_write_barrier();
                    cb_pop_front(cb_out, 4u);
                    uint32_t sem_done_addr = get_semaphore(sem_done_id);
                    noc_semaphore_inc(get_noc_addr(lane0_x, lane0_y, sem_done_addr), 1u);
                    noc_async_atomic_barrier();
                    return;
                }
                invalidate_l1_cache();
                for (uint32_t d = 0u; d < 4u; ++d) {
                    copy_tile8_rows_to_tile32(l_o8 + (d << 9), l1_st + (d << 11), 0u, r_cnt);
                }
                cb_pop_front(cb_out, 4u);
                const uint32_t f_st = *reinterpret_cast<const volatile uint32_t*>(l1_st + (3u << 11) + 2044u);
                asm volatile("addi zero, %0, 0" :: "r"(f_st) : "memory");
                uint32_t expected_remote = (n_units > 1u) ? (((n_lanes - 1u) < (n_units - 1u)) ? (n_lanes - 1u) : (n_units - 1u)) : 0u;
                if (expected_remote > 0u) {
                    volatile tt_l1_ptr uint32_t* sem_done_ptr = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(sem_done_id));
                    noc_semaphore_wait(sem_done_ptr, expected_remote);
                    noc_semaphore_set(sem_done_ptr, 0u);
                }
                uint32_t out_base = vh * 4u;
                for (uint32_t d = 0u; d < 4u; ++d) {
                    noc_async_write_one_packet(l1_st + (d << 11), s_out.get_noc_addr(out_base + d), 2048u);
                }
                noc_async_write_barrier();
                return;
            } else if constexpr (TREE_MODE == 3u) {
                constexpr tt::CBIndex cb_s_hi = tt::CBIndex::c_1;
                const uint32_t lx = get_absolute_logical_x();
                const uint32_t ly = get_absolute_logical_y();
                const uint32_t vh = (ly << 3) + lx;
                const uint32_t h_base = vh * 16u;

                const uint32_t ctrl_addr = get_common_arg_val<uint32_t>(0);
                const uint32_t ss_addr = get_common_arg_val<uint32_t>(1);
                const uint32_t ts_addr = get_common_arg_val<uint32_t>(2);
                const uint32_t out_addr = get_common_arg_val<uint32_t>(3);
                const uint32_t ssm_tile_off = get_common_arg_val<uint32_t>(4);
                const uint32_t uk_tile_off = get_common_arg_val<uint32_t>(5);
                const uint32_t s_base = ssm_tile_off + h_base;
                const uint32_t uk_base = uk_tile_off + vh * 8u;
                const uint32_t out_base = vh * 4u;

                const auto s_ctrl = TensorAccessor(s_ctrl_args, ctrl_addr);
                const auto s_ss = TensorAccessor(s_ss_args, ss_addr);
                const auto s_ts = TensorAccessor(s_ts_args, ts_addr);
                const auto s_out = TensorAccessor(s_out_args, out_addr);

                const uint32_t l1_ctrl = get_write_ptr(cb_ctrl_wr);
                noc_async_read_one_packet(s_ctrl.get_noc_addr(0u), l1_ctrl, 64u);
                noc_async_read_barrier();
                invalidate_l1_cache();
                const uint32_t pos0 = reinterpret_cast<const BhCtrlHeaderLocal*>(l1_ctrl)->pos0;

                const uint32_t s_tb = get_tile_size(cb_s_hi);
                cb_reserve_back(cb_s_hi, 8u);
                const uint32_t l_shi = get_write_ptr(cb_s_hi);
                if (pos0 != 0u) {
                    const uint32_t bank_rot3 = vh & 7u;
                    for (uint32_t j = 0u; j < 8u; ++j) {
                        uint32_t jj = (j + bank_rot3) & 7u;
                        noc_async_read_one_packet(s_ss.get_noc_addr(s_base + 8u + jj), l_shi + jj * s_tb, s_tb);
                    }
                    noc_async_read_barrier();
                } else {
                    for (uint32_t j = 0u; j < 8u; ++j) {
                        zero_tile_bytes_wr(l_shi + j * s_tb, s_tb);
                    }
                    const uint32_t f_z = *reinterpret_cast<const volatile uint32_t*>(l_shi + 8u * s_tb - 4u);
                    asm volatile("addi zero, %0, 0" :: "r"(f_z) : "memory");
                }
                cb_push_back(cb_s_hi, 8u);

                cb_wait_front(cb_s_wr, 4u);
                const uint32_t l_uk0 = get_read_ptr(cb_s_wr);
                for (uint32_t d = 0u; d < 4u; ++d) {
                    noc_async_write_one_packet(l_uk0 + (d << 11), s_ts.get_noc_addr(uk_base + d), 2048u);
                }

                cb_wait_front(cb_s_wr, 8u);
                noc_async_writes_flushed();
                cb_pop_front(cb_s_wr, 4u);
                const uint32_t l_uk1 = get_read_ptr(cb_s_wr);
                for (uint32_t d = 0u; d < 4u; ++d) {
                    noc_async_write_one_packet(l_uk1 + (d << 11), s_ts.get_noc_addr(uk_base + 4u + d), 2048u);
                }

                cb_wait_front(cb_out, 4u);
                noc_async_writes_flushed();
                cb_pop_front(cb_s_wr, 4u);
                const uint32_t l_out = get_read_ptr(cb_out);
                for (uint32_t d = 0u; d < 4u; ++d) {
                    noc_async_write_one_packet(l_out + (d << 11), s_out.get_noc_addr(out_base + d), 2048u);
                }
                noc_async_write_barrier();
                cb_pop_front(cb_out, 4u);
                return;
            }
            uint32_t ctrl_addr = get_arg_val<uint32_t>(0);
                uint32_t ss_addr = get_arg_val<uint32_t>(1);
                uint32_t ts_addr = get_arg_val<uint32_t>(2);
                uint32_t out_addr = get_arg_val<uint32_t>(3);
                uint32_t vh = get_arg_val<uint32_t>(4);
                uint32_t m_tokens_rt = get_arg_val<uint32_t>(5);
                uint32_t ssm_tile_off = get_arg_val<uint32_t>(6);
                uint32_t uk_tile_off = get_arg_val<uint32_t>(7);
                uint32_t ts_tile_off = get_arg_val<uint32_t>(8);

                const auto s_ctrl = TensorAccessor(s_ctrl_args, ctrl_addr);
                const auto s_ss = TensorAccessor(s_ss_args, ss_addr);
                const auto s_ts = TensorAccessor(s_ts_args, ts_addr);
                const auto s_out = TensorAccessor(s_out_args, out_addr);

                uint32_t need_store = 0u;
                uint32_t m_valid = m_tokens_rt;
                uint32_t h_base = vh * 16u;
                uint32_t s_base = ssm_tile_off + h_base;

                uint32_t tm_cnt = (m_tokens_rt + 31u) >> 5;
                for (uint32_t tm = 0u; tm < tm_cnt; ++tm) {
                    if constexpr (TREE_MODE == 1u || TREE_MODE == 2u) {
                        uint32_t uk_base = uk_tile_off + vh * 8u;
                        cb_wait_front(cb_s_wr, 4);
                        uint32_t l_uk0 = get_read_ptr(cb_s_wr);
                        for (uint32_t d = 0u; d < 4u; ++d) {
                            noc_async_write_page(uk_base + d, s_ts, l_uk0 + (d << 11));
                        }
                        noc_async_writes_flushed();
                        cb_pop_front(cb_s_wr, 4);

                        cb_wait_front(cb_s_wr, 4);
                        uint32_t l_uk1 = get_read_ptr(cb_s_wr);
                        for (uint32_t d = 0u; d < 4u; ++d) {
                            noc_async_write_page(uk_base + 4u + d, s_ts, l_uk1 + (d << 11));
                        }
                        noc_async_writes_flushed();
                        cb_pop_front(cb_s_wr, 4);
                    }
                    uint32_t out_base = tm * 128u + vh * 4u;
                    cb_wait_front(cb_out, 4);
                    uint32_t l_out = get_read_ptr(cb_out);
                    for (uint32_t d = 0u; d < 4u; ++d) {
                        noc_async_write_page(out_base + d, s_out, l_out + (d << 11));
                    }
                    noc_async_writes_flushed();
                    cb_pop_front(cb_out, 4);
                }
                if constexpr (TREE_MODE == 0u) {
                    if (tm_cnt > 0u) {
                        const uint32_t s_tb = get_tile_size(cb_s_wr);
                        for (uint32_t b0 = 0u; b0 < 16u; b0 += 4u) {
                            cb_wait_front(cb_s_wr, 4);
                            uint32_t l_sw = get_read_ptr(cb_s_wr);
                            for (uint32_t j = 0u; j < 4u; ++j) {
                                noc_async_write_one_packet(l_sw + j * s_tb, s_ss.get_noc_addr(s_base + b0 + j), s_tb, noc_index, 3u);
                            }
                            noc_async_writes_flushed();
                            cb_pop_front(cb_s_wr, 4);
                        }
                    }
                }
                noc_async_write_barrier();
                return;

        if constexpr (TREE_MODE == 1u) {
            uint32_t l1_ctrl = get_write_ptr(cb_ctrl_wr);
            noc_async_read_page(0, s_ctrl, l1_ctrl);
            noc_async_read_barrier();
            invalidate_l1_cache();
            const BhCtrlHeaderLocal* hdr = reinterpret_cast<const BhCtrlHeaderLocal*>(l1_ctrl);
            m_valid = hdr->m_tokens;
            if (m_valid > m_tokens_rt) {
                m_valid = m_tokens_rt;
            }
            if (m_valid > 32u) {
                m_valid = 32u;
            }
            for (uint32_t j = 1u; j < m_valid; ++j) {
                int32_t p = hdr->parent[j];
                if (p >= 0 && static_cast<int32_t>(j) != p + 1) {
                    need_store |= (1u << static_cast<uint32_t>(p));
                }
            }
        }

        uint32_t l1_stage = get_write_ptr(cb_stage);

        for (uint32_t t = 0; t < m_tokens_rt; ++t) {
            uint32_t tm = t >> 5;
            uint32_t r = t & 31u;
            if (r == 0u) {
                uint32_t* st32 = reinterpret_cast<uint32_t*>(l1_stage);
                for (uint32_t i = 0; i < 2048u; ++i) {
                    st32[i] = 0u;
                }
            }
            if constexpr (TREE_MODE != 0u) {
                cb_reserve_back(cb_s_prev, 16);
                uint32_t l_sprev = get_write_ptr(cb_s_prev);
                uint32_t ts_base = ts_tile_off + (t * 32u + vh) * 16u;
                uint32_t do_store = (t < m_valid) ? 1u : 0u;
                for (uint32_t i = 0; i < 16u; ++i) {
                    cb_wait_front(cb_s_wr, 1);
                    uint32_t l_swr = get_read_ptr(cb_s_wr);
                    const uint32_t* s32 = reinterpret_cast<const uint32_t*>(l_swr);
                    uint32_t* d32 = reinterpret_cast<uint32_t*>(l_sprev + (i << 11));
                    for (uint32_t k = 0; k < 512u; ++k) {
                        d32[k] = s32[k];
                    }
                    cb_pop_front(cb_s_wr, 1);
                }
                const uint32_t fence_v = *reinterpret_cast<const volatile uint32_t*>(l_sprev + (15u << 11) + 2044u);
                asm volatile("addi zero, %0, 0" :: "r"(fence_v) : "memory");
                if (do_store) {
                    for (uint32_t i = 0; i < 16u; ++i) {
                        noc_async_write_page(ts_base + i, s_ts, l_sprev + (i << 11));
                    }
                    noc_async_write_barrier();
                }
                cb_push_back(cb_s_prev, 16);
                cb_reserve_back(cb_ack, 1);
                cb_push_back(cb_ack, 1);
            } else if (t + 1u == m_tokens_rt) {
                for (uint32_t i = 0; i < 16u; ++i) {
                    cb_wait_front(cb_s_wr, 1);
                    noc_async_write_page(h_base + i, s_ss, get_read_ptr(cb_s_wr));
                    noc_async_write_barrier();
                    cb_pop_front(cb_s_wr, 1);
                }
            }

            for (uint32_t d = 0; d < 4u; ++d) {
                cb_wait_front(cb_out, 1);
                copy_row0_to_row(
                    reinterpret_cast<const uint16_t*>(get_read_ptr(cb_out)),
                    reinterpret_cast<uint16_t*>(l1_stage + (d << 11)),
                    r);
                cb_pop_front(cb_out, 1);
            }

            if (r == 31u || t + 1u == m_tokens_rt) {
                uint32_t out_base = tm * 128u + vh * 4u;
                for (uint32_t d = 0; d < 4u; ++d) {
                    noc_async_write_page(out_base + d, s_out, l1_stage + (d << 11));
                }
                noc_async_write_barrier();
            }
        }
    } else if constexpr (STAGE == 2u) {
        constexpr auto s_ctrl_args = TensorAccessorArgs<(STAGE - 2u) + 1u>();
        constexpr auto s_ss_args = TensorAccessorArgs<s_ctrl_args.next_compile_time_args_offset()>();
        uint32_t ctrl_addr = get_arg_val<uint32_t>(0);
        uint32_t ss_addr = get_arg_val<uint32_t>(1);
        uint32_t vh = get_arg_val<uint32_t>(2);
        uint32_t ssm_tile_off = get_arg_val<uint32_t>(3);
        (void)ctrl_addr;
        const auto s_ss = TensorAccessor(s_ss_args, ss_addr);
        constexpr tt::CBIndex cb_s_wr = tt::CBIndex::c_16;

        const uint32_t s_tb = get_tile_size(cb_s_wr);
        uint32_t s_base = ssm_tile_off + vh * 16u;
        for (uint32_t b0 = 0u; b0 < 16u; b0 += 4u) {
            cb_wait_front(cb_s_wr, 4);
            uint32_t l_sw = get_read_ptr(cb_s_wr);
            for (uint32_t j = 0u; j < 4u; ++j) {
                noc_async_write_one_packet(l_sw + j * s_tb, s_ss.get_noc_addr(s_base + b0 + j), s_tb, noc_index, 3u);
            }
            noc_async_writes_flushed();
            cb_pop_front(cb_s_wr, 4);
        }
        noc_async_write_barrier();
    } else if constexpr (STAGE == 3u) {
        constexpr auto s_g_args = TensorAccessorArgs<(STAGE - 3u) + 1u>();
        constexpr auto s_b_args = TensorAccessorArgs<s_g_args.next_compile_time_args_offset()>();
        uint32_t g_addr = get_arg_val<uint32_t>(0);
        uint32_t b_addr = get_arg_val<uint32_t>(1);
        uint32_t tm_start = get_arg_val<uint32_t>(2);
        uint32_t tm_cnt = get_arg_val<uint32_t>(3);
        const auto s_g = TensorAccessor(s_g_args, g_addr);
        const auto s_b = TensorAccessor(s_b_args, b_addr);
        constexpr tt::CBIndex cb_out_g = tt::CBIndex::c_16;
        constexpr tt::CBIndex cb_out_b = tt::CBIndex::c_17;
        for (uint32_t i = 0u; i < tm_cnt; ++i) {
            uint32_t tm = tm_start + i;
            cb_wait_front(cb_out_g, 1);
            noc_async_write_page(tm, s_g, get_read_ptr(cb_out_g));
            cb_wait_front(cb_out_b, 1);
            noc_async_write_page(tm, s_b, get_read_ptr(cb_out_b));
            noc_async_writes_flushed();
            cb_pop_front(cb_out_g, 1);
            cb_pop_front(cb_out_b, 1);
        }
        noc_async_write_barrier();
    } else if constexpr (STAGE == 5u) {
        constexpr auto s_ss_args = TensorAccessorArgs<(STAGE - 5u) + 1u>();
        uint32_t ss_addr = get_arg_val<uint32_t>(0);
        uint32_t start_head = get_arg_val<uint32_t>(1);
        uint32_t num_heads = get_arg_val<uint32_t>(2);
        const auto s_ss = TensorAccessor(s_ss_args, ss_addr);
        constexpr tt::CBIndex cb_s_wr = tt::CBIndex::c_16;

        const uint32_t s_tb = get_tile_size(cb_s_wr);
        uint32_t end_head = start_head + num_heads;
        for (uint32_t hid = start_head; hid < end_head; ++hid) {
            uint32_t gi = hid >> 5;
            uint32_t vh = hid & 31u;
            uint32_t s_base = gi * 512u + vh * 16u;
            for (uint32_t b0 = 0u; b0 < 16u; b0 += 4u) {
                cb_wait_front(cb_s_wr, 4);
                uint32_t l_sw = get_read_ptr(cb_s_wr);
                for (uint32_t j = 0u; j < 4u; ++j) {
                    noc_async_write_one_packet(l_sw + j * s_tb, s_ss.get_noc_addr(s_base + b0 + j), s_tb, noc_index, 3u);
                }
                noc_async_writes_flushed();
                cb_pop_front(cb_s_wr, 4);
            }
        }
        noc_async_write_barrier();
    } else if constexpr (STAGE == 7u) {
        uint32_t keeper_x = get_arg_val<uint32_t>(0);
        uint32_t keeper_y = get_arg_val<uint32_t>(1);
        uint32_t sync_l1_addr = get_arg_val<uint32_t>(2);
        uint32_t m_tokens_rt = get_arg_val<uint32_t>(3);
        uint32_t phase = get_arg_val<uint32_t>(4);
        uint32_t rdy_sem_id = get_arg_val<uint32_t>(5);
        uint32_t arr_sem_id = get_arg_val<uint32_t>(6);

        constexpr tt::CBIndex cb_pkt_out = tt::CBIndex::c_16;
        uint32_t tm_cnt = (m_tokens_rt + 31u) >> 5;
        uint32_t n_mine = (phase == 0u) ? ((tm_cnt + 1u) >> 1) : (tm_cnt >> 1);
        if (n_mine == 0u) {
            return;
        }
        uint32_t rdy_sem_addr = get_semaphore(rdy_sem_id);
        uint32_t arr_sem_addr = get_semaphore(arr_sem_id);
        volatile tt_l1_ptr uint32_t* rdy_ptr = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(rdy_sem_addr);
        uint64_t keeper_arr_noc = get_noc_addr(keeper_x, keeper_y, arr_sem_addr);

        noc_semaphore_wait_min(rdy_ptr, 1u);
        invalidate_l1_cache();
        volatile uint32_t* msg_ptr = reinterpret_cast<volatile uint32_t*>(sync_l1_addr + 512u);
        uint32_t keeper_pkt_base = *msg_ptr;
        *msg_ptr = 0u;

        constexpr uint32_t pkt_bytes = 18u << 11;
        for (uint32_t sent = 0u; sent < n_mine; ++sent) {
            noc_semaphore_wait_min(rdy_ptr, sent + 1u);
            cb_wait_front(cb_pkt_out, 18u);
            uint32_t src = get_read_ptr(cb_pkt_out);
            uint32_t dst = keeper_pkt_base + ((sent & 1u) ? pkt_bytes : 0u);
            noc_async_write(src, get_noc_addr(keeper_x, keeper_y, dst), pkt_bytes);
            noc_async_write_barrier();
            noc_semaphore_inc(keeper_arr_noc, 1u);
            noc_async_atomic_barrier();
            cb_pop_front(cb_pkt_out, 18u);
        }
        noc_semaphore_set(rdy_ptr, 0u);
        { const uint32_t _sf = *(rdy_ptr); asm volatile("addi zero, %0, 0" :: "r"(_sf) : "memory"); }
        noc_async_write_barrier();
        noc_async_atomic_barrier();
    } else if constexpr (STAGE == 8u) {
        constexpr auto s_ss_args = TensorAccessorArgs<(STAGE - 8u) + 1u>();
        constexpr auto s_out_args = TensorAccessorArgs<s_ss_args.next_compile_time_args_offset()>();

        uint32_t ss_addr = get_arg_val<uint32_t>(0);
        uint32_t out_addr = get_arg_val<uint32_t>(1);
        uint32_t vh = get_arg_val<uint32_t>(2);
        uint32_t m_tokens_rt = get_arg_val<uint32_t>(3);
        uint32_t ssm_tile_off = get_arg_val<uint32_t>(4);

        const auto s_ss = TensorAccessor(s_ss_args, ss_addr);
        const auto s_out = TensorAccessor(s_out_args, out_addr);

        constexpr tt::CBIndex cb_out = tt::CBIndex::c_16;
        constexpr tt::CBIndex cb_s_wr = tt::CBIndex::c_20;
        const uint32_t out_tb = get_tile_size(cb_out);

        uint32_t tm_cnt = (m_tokens_rt + 31u) >> 5;
        for (uint32_t tm = 0u; tm < tm_cnt; ++tm) {
            uint32_t out_base = tm * 128u + vh * 4u;
            cb_wait_front(cb_out, 4);
            uint32_t l_out = get_read_ptr(cb_out);
            for (uint32_t d = 0u; d < 4u; ++d) {
                noc_async_write_page(out_base + d, s_out, l_out + d * out_tb);
            }
            noc_async_writes_flushed();
            cb_pop_front(cb_out, 4);
        }
        if (tm_cnt > 0u) {
            const uint32_t s_tb = get_tile_size(cb_s_wr);
            uint32_t s_base = ssm_tile_off + vh * 16u;
            for (uint32_t b0 = 0u; b0 < 16u; b0 += 4u) {
                cb_wait_front(cb_s_wr, 4);
                uint32_t l_sw = get_read_ptr(cb_s_wr);
                for (uint32_t j = 0u; j < 4u; ++j) {
                    noc_async_write_one_packet(l_sw + j * s_tb, s_ss.get_noc_addr(s_base + b0 + j), s_tb, noc_index, 3u);
                }
                noc_async_writes_flushed();
                cb_pop_front(cb_s_wr, 4);
            }
        }
        noc_async_write_barrier();
    }
}

template <uint32_t COND, uint32_t IDX>
static constexpr uint32_t opt_ct_arg() {
    if constexpr (COND != 0u) {
        return get_compile_time_arg_val((COND - COND) + IDX);
    } else {
        return 0u;
    }
}

void kernel_main() {
    constexpr uint32_t stage = get_compile_time_arg_val(0);
    constexpr uint32_t tree_mode = opt_ct_arg<(stage == 1u ? 1u : 0u), 1u>();
    run_gdn_writer<stage, tree_mode>();
}
