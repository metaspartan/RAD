#include <cstdint>
#include "api/dataflow/dataflow_api.h"

struct BhCtrlHeaderLocal {
    uint32_t m_tokens;
    uint32_t pos0;
    uint32_t kv_len;
    uint32_t is_tree;
    uint32_t n_acc_prev;
    uint32_t pad0;
    uint32_t pad1;
    uint32_t pad2;
    int32_t tok_ids[2048];
    int32_t pos_ids[2048];
    int32_t parent[32];
    uint64_t anc_mask[32];
    int32_t prev_path[32];
};

static_assert(sizeof(BhCtrlHeaderLocal) == 16928u, "ctrl size mismatch");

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

        uint32_t ctrl_addr = get_arg_val<uint32_t>(0);
        uint32_t ss_addr = get_arg_val<uint32_t>(1);
        uint32_t ts_addr = get_arg_val<uint32_t>(2);
        uint32_t out_addr = get_arg_val<uint32_t>(3);
        uint32_t vh = get_arg_val<uint32_t>(4);
        uint32_t m_tokens_rt = get_arg_val<uint32_t>(5);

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

        if constexpr (TREE_MODE != 1u) {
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
            noc_async_write_barrier();
            if constexpr (TREE_MODE == 0u) {
                if (tm_cnt > 0u) {
                    for (uint32_t b0 = 0u; b0 < 16u; b0 += 4u) {
                        cb_wait_front(cb_s_wr, 4);
                        uint32_t l_sw = get_read_ptr(cb_s_wr);
                        for (uint32_t j = 0u; j < 4u; ++j) {
                            noc_async_write_page(h_base + b0 + j, s_ss, l_sw + (j << 11));
                        }
                        noc_async_write_barrier();
                        cb_pop_front(cb_s_wr, 4);
                    }
                }
            }
            return;
        }

        if constexpr (TREE_MODE == 1u) {
            uint32_t l1_ctrl = get_write_ptr(cb_ctrl_wr);
            noc_async_read_page(0, s_ctrl, l1_ctrl);
            noc_async_read_barrier();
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
                uint32_t ts_base = (t * 32u + vh) * 16u;
                uint32_t do_store = (need_store >> t) & 1u;
                for (uint32_t i = 0; i < 16u; ++i) {
                    cb_wait_front(cb_s_wr, 1);
                    uint32_t l_swr = get_read_ptr(cb_s_wr);
                    const uint32_t* s32 = reinterpret_cast<const uint32_t*>(l_swr);
                    uint32_t* d32 = reinterpret_cast<uint32_t*>(l_sprev + (i << 11));
                    for (uint32_t k = 0; k < 512u; ++k) {
                        d32[k] = s32[k];
                    }
                    if (do_store) {
                        noc_async_write_page(ts_base + i, s_ts, l_swr);
                        noc_async_write_barrier();
                    }
                    cb_pop_front(cb_s_wr, 1);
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
        constexpr auto s_ss_args = TensorAccessorArgs<(STAGE - 2u) + 1u>();
        uint32_t ss_addr = get_arg_val<uint32_t>(0);
        uint32_t vh = get_arg_val<uint32_t>(1);
        const auto s_ss = TensorAccessor(s_ss_args, ss_addr);
        constexpr tt::CBIndex cb_s_wr = tt::CBIndex::c_16;

        uint32_t h_base = vh * 16u;
        for (uint32_t b0 = 0u; b0 < 16u; b0 += 4u) {
            cb_wait_front(cb_s_wr, 4);
            uint32_t l_sw = get_read_ptr(cb_s_wr);
            for (uint32_t j = 0u; j < 4u; ++j) {
                noc_async_write_page(h_base + b0 + j, s_ss, l_sw + (j << 11));
            }
            noc_async_write_barrier();
            cb_pop_front(cb_s_wr, 4);
        }
    } else if constexpr (STAGE == 3u) {
        constexpr auto s_g_args = TensorAccessorArgs<(STAGE - 3u) + 1u>();
        constexpr auto s_b_args = TensorAccessorArgs<s_g_args.next_compile_time_args_offset()>();
        uint32_t g_addr = get_arg_val<uint32_t>(0);
        uint32_t b_addr = get_arg_val<uint32_t>(1);
        uint32_t tm = get_arg_val<uint32_t>(2);
        const auto s_g = TensorAccessor(s_g_args, g_addr);
        const auto s_b = TensorAccessor(s_b_args, b_addr);
        constexpr tt::CBIndex cb_out_g = tt::CBIndex::c_16;
        constexpr tt::CBIndex cb_out_b = tt::CBIndex::c_17;
        cb_wait_front(cb_out_g, 1);
        noc_async_write_page(tm, s_g, get_read_ptr(cb_out_g));
        cb_wait_front(cb_out_b, 1);
        noc_async_write_page(tm, s_b, get_read_ptr(cb_out_b));
        noc_async_write_barrier();
        cb_pop_front(cb_out_g, 1);
        cb_pop_front(cb_out_b, 1);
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
