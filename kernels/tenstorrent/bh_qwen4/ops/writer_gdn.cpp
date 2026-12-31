#include <cstdint>
#include "api/dataflow/dataflow_api.h"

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

static inline void copy_16_tiles_l1(uint32_t src_addr, uint32_t dst_addr) {
    const uint32_t* s = reinterpret_cast<const uint32_t*>(src_addr);
    uint32_t* d = reinterpret_cast<uint32_t*>(dst_addr);
    for (uint32_t i = 0; i < 8192u; ++i) {
        d[i] = s[i];
    }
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
                noc_async_write_barrier();
                cb_pop_front(cb_out, 1);
            }
        }
    } else if constexpr (STAGE == 1u) {
        constexpr auto s_ctrl_args = TensorAccessorArgs<(STAGE - 1u) + (TREE_MODE - TREE_MODE) + 2u>();
        constexpr auto s_ss_args = TensorAccessorArgs<s_ctrl_args.next_compile_time_args_offset()>();
        constexpr auto s_ts_args = TensorAccessorArgs<s_ss_args.next_compile_time_args_offset()>();
        constexpr auto s_out_args = TensorAccessorArgs<s_ts_args.next_compile_time_args_offset()>();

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

        constexpr tt::CBIndex cb_s_prev = tt::CBIndex::c_13;
        constexpr tt::CBIndex cb_stage = tt::CBIndex::c_14;
        constexpr tt::CBIndex cb_ctrl_wr = tt::CBIndex::c_15;
        constexpr tt::CBIndex cb_out = tt::CBIndex::c_16;
        constexpr tt::CBIndex cb_ack = tt::CBIndex::c_19;
        constexpr tt::CBIndex cb_s_wr = tt::CBIndex::c_20;

        uint32_t need_store = 0u;
        uint32_t m_valid = m_tokens_rt;
        uint32_t h_base = vh * 16u;

        {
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
                    for (uint32_t b0 = 0u; b0 < 16u; b0 += 4u) {
                        cb_wait_front(cb_s_wr, 4);
                        uint32_t l_sw = get_read_ptr(cb_s_wr);
                        for (uint32_t j = 0u; j < 4u; ++j) {
                            noc_async_write_page(s_base + b0 + j, s_ss, l_sw + (j << 11));
                        }
                        noc_async_writes_flushed();
                        cb_pop_front(cb_s_wr, 4);
                    }
                }
            }
            noc_async_write_barrier();
            return;
        }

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

        uint32_t s_base = ssm_tile_off + vh * 16u;
        for (uint32_t b0 = 0u; b0 < 16u; b0 += 4u) {
            cb_wait_front(cb_s_wr, 4);
            uint32_t l_sw = get_read_ptr(cb_s_wr);
            for (uint32_t j = 0u; j < 4u; ++j) {
                noc_async_write_page(s_base + b0 + j, s_ss, l_sw + (j << 11));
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

        uint32_t end_head = start_head + num_heads;
        for (uint32_t hid = start_head; hid < end_head; ++hid) {
            uint32_t gi = hid >> 5;
            uint32_t vh = hid & 31u;
            uint32_t s_base = gi * 512u + vh * 16u;
            for (uint32_t b0 = 0u; b0 < 16u; b0 += 4u) {
                cb_wait_front(cb_s_wr, 4);
                uint32_t l_sw = get_read_ptr(cb_s_wr);
                for (uint32_t j = 0u; j < 4u; ++j) {
                    noc_async_write_page(s_base + b0 + j, s_ss, l_sw + (j << 11));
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

        uint32_t tm_cnt = (m_tokens_rt + 31u) >> 5;
        for (uint32_t tm = 0u; tm < tm_cnt; ++tm) {
            uint32_t out_base = tm * 128u + vh * 4u;
            cb_wait_front(cb_out, 4);
            uint32_t l_out = get_read_ptr(cb_out);
            for (uint32_t d = 0u; d < 4u; ++d) {
                noc_async_write_page(out_base + d, s_out, l_out + (d << 11));
            }
            noc_async_writes_flushed();
            cb_pop_front(cb_out, 4);
        }
        if (tm_cnt > 0u) {
            uint32_t s_base = ssm_tile_off + vh * 16u;
            for (uint32_t b0 = 0u; b0 < 16u; b0 += 4u) {
                cb_wait_front(cb_s_wr, 4);
                uint32_t l_sw = get_read_ptr(cb_s_wr);
                for (uint32_t j = 0u; j < 4u; ++j) {
                    noc_async_write_page(s_base + b0 + j, s_ss, l_sw + (j << 11));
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
