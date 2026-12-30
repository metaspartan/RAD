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

static inline uint32_t tile_elem_off(uint32_t r, uint32_t c) {
    uint32_t face = ((r >> 4) << 1) | (c >> 4);
    return (face << 8) + ((r & 15u) << 4) + (c & 15u);
}

static inline uint32_t face_row_byte_off(uint32_t r, uint32_t half) {
    return ((r >> 4) * 1024u) + (half * 512u) + ((r & 15u) * 32u);
}

static inline void fill_tile_bf16(uint32_t l1_addr, uint16_t val) {
    uint32_t v32 = (static_cast<uint32_t>(val) << 16) | val;
    uint32_t* p = reinterpret_cast<uint32_t*>(l1_addr);
    for (uint32_t i = 0; i < 512u; ++i) {
        p[i] = v32;
    }
}

static inline void zero_tile(uint32_t l1_addr) {
    uint32_t* p = reinterpret_cast<uint32_t*>(l1_addr);
    for (uint32_t i = 0; i < 512u; ++i) {
        p[i] = 0u;
    }
}

static inline void copy_tile_row(const uint16_t* src, uint32_t src_r, uint16_t* dst, uint32_t dst_r) {
    uint32_t sf = (src_r >> 4) << 1;
    uint32_t df = (dst_r >> 4) << 1;
    uint32_t sr = src_r & 15u;
    uint32_t dr = dst_r & 15u;
    const uint32_t* s0 = reinterpret_cast<const uint32_t*>(src + (sf << 8) + (sr << 4));
    const uint32_t* s1 = reinterpret_cast<const uint32_t*>(src + ((sf + 1u) << 8) + (sr << 4));
    uint32_t* d0 = reinterpret_cast<uint32_t*>(dst + (df << 8) + (dr << 4));
    uint32_t* d1 = reinterpret_cast<uint32_t*>(dst + ((df + 1u) << 8) + (dr << 4));
    for (uint32_t c = 0; c < 8u; ++c) {
        d0[c] = s0[c];
        d1[c] = s1[c];
    }
}

static inline void copy_8_tiles_l1(uint32_t src_addr, uint32_t dst_addr) {
    const uint32_t* s = reinterpret_cast<const uint32_t*>(src_addr);
    uint32_t* d = reinterpret_cast<uint32_t*>(dst_addr);
    for (uint32_t i = 0; i < 4096u; ++i) {
        d[i] = s[i];
    }
}

template <typename RopeAccessor>
static inline void fill_rope_tiles(
    const BhCtrlHeaderLocal* hdr,
    uint32_t tm,
    uint32_t rows,
    uint32_t l1_rope_cache,
    uint32_t& cached_pt,
    uint32_t l1_cos,
    uint32_t l1_sin,
    const RopeAccessor& s_rope) {
    uint32_t base_t = tm << 5;
    if (rows == 32u) {
        int32_t p0 = hdr->pos_ids[base_t];
        if (p0 >= 0 && (p0 & 31) == 0 && hdr->pos_ids[base_t + 31u] == p0 + 31) {
            uint32_t pt = static_cast<uint32_t>(p0) >> 5;
            noc_async_read_page(pt * 2u, s_rope, l1_cos);
            noc_async_read_page(pt * 2u + 1u, s_rope, l1_sin);
            noc_async_read_barrier();
            return;
        }
    }
    zero_tile(l1_cos);
    zero_tile(l1_sin);
    uint32_t l_rcos = l1_rope_cache;
    uint32_t l_rsin = l1_rope_cache + 2048u;
    for (uint32_t r = 0; r < rows; ++r) {
        int32_t pos = hdr->pos_ids[base_t + r];
        uint32_t upos = (pos < 0) ? 0u : static_cast<uint32_t>(pos);
        uint32_t pt = upos >> 5;
        uint32_t pr = upos & 31u;
        if (pt != cached_pt) {
            cached_pt = pt;
            noc_async_read_page(pt * 2u, s_rope, l_rcos);
            noc_async_read_page(pt * 2u + 1u, s_rope, l_rsin);
            noc_async_read_barrier();
        }
        copy_tile_row(reinterpret_cast<const uint16_t*>(l_rcos), pr, reinterpret_cast<uint16_t*>(l1_cos), r);
        copy_tile_row(reinterpret_cast<const uint16_t*>(l_rsin), pr, reinterpret_cast<uint16_t*>(l1_sin), r);
    }
}

template <typename CacheAccessor>
static inline void write_kv_row_to_cache(
    uint32_t l1_src_tile,
    uint32_t src_r,
    uint32_t dst_page,
    uint32_t dst_r,
    const CacheAccessor& s_cache) {
    uint32_t s_off0 = l1_src_tile + face_row_byte_off(src_r, 0u);
    uint32_t s_off1 = l1_src_tile + face_row_byte_off(src_r, 1u);
    uint32_t d_off0 = face_row_byte_off(dst_r, 0u);
    uint32_t d_off1 = face_row_byte_off(dst_r, 1u);
    noc_async_write(s_off0, s_cache.get_noc_addr(dst_page, d_off0), 32u);
    noc_async_write(s_off1, s_cache.get_noc_addr(dst_page, d_off1), 32u);
}

static inline void fill_partial_mask(uint16_t* dst, uint32_t valid_cols) {
    for (uint32_t r = 0u; r < 32u; ++r) {
        for (uint32_t c = 0u; c < 32u; ++c) {
            dst[tile_elem_off(r, c)] = (c < valid_cols) ? 0x0000u : 0xC61Cu;
        }
    }
}

static inline void fill_diag_mask(
    uint16_t* dst,
    uint32_t rows_in_tm,
    uint32_t is_tree,
    const BhCtrlHeaderLocal* hdr) {
    for (uint32_t r = 0u; r < 32u; ++r) {
        if (r >= rows_in_tm) {
            dst[tile_elem_off(r, 0u)] = 0x0000u;
            for (uint32_t c = 1u; c < 32u; ++c) {
                dst[tile_elem_off(r, c)] = 0xC61Cu;
            }
            continue;
        }
        uint64_t anc = (is_tree != 0u) ? hdr->anc_mask[r] : 0ULL;
        for (uint32_t c = 0u; c < 32u; ++c) {
            uint32_t valid = 0u;
            if (c < rows_in_tm) {
                if (is_tree != 0u) {
                    valid = (((anc >> c) & 1ULL) != 0ULL) ? 1u : 0u;
                } else {
                    valid = (c <= r) ? 1u : 0u;
                }
            }
            dst[tile_elem_off(r, c)] = valid ? 0x0000u : 0xC61Cu;
        }
    }
}

template <uint32_t COND, uint32_t IDX>
static constexpr uint32_t opt_gqa_ct_arg() {
    if constexpr (COND != 0u) {
        return get_compile_time_arg_val((COND - COND) + IDX);
    } else {
        return 0u;
    }
}

template <uint32_t MODE, uint32_t MCAST_ROLE>
static inline void run_gqa_reader() {
    if constexpr (MODE == 0u) {
        constexpr auto s_ctrl_args = TensorAccessorArgs<(MODE - 0u) + 1u>();
        constexpr auto s_qf_args = TensorAccessorArgs<s_ctrl_args.next_compile_time_args_offset()>();
        constexpr auto s_kr_args = TensorAccessorArgs<s_qf_args.next_compile_time_args_offset()>();
        constexpr auto s_vr_args = TensorAccessorArgs<s_kr_args.next_compile_time_args_offset()>();
        constexpr auto s_qn_args = TensorAccessorArgs<s_vr_args.next_compile_time_args_offset()>();
        constexpr auto s_kn_args = TensorAccessorArgs<s_qn_args.next_compile_time_args_offset()>();
        constexpr auto s_rope_args = TensorAccessorArgs<s_kn_args.next_compile_time_args_offset()>();
        constexpr auto s_kc_args = TensorAccessorArgs<s_rope_args.next_compile_time_args_offset()>();
        constexpr auto s_vc_args = TensorAccessorArgs<s_kc_args.next_compile_time_args_offset()>();

        uint32_t ctrl_addr = get_arg_val<uint32_t>(0);
        uint32_t qf_addr = get_arg_val<uint32_t>(1);
        uint32_t kr_addr = get_arg_val<uint32_t>(2);
        uint32_t vr_addr = get_arg_val<uint32_t>(3);
        uint32_t qn_addr = get_arg_val<uint32_t>(4);
        uint32_t kn_addr = get_arg_val<uint32_t>(5);
        uint32_t rope_addr = get_arg_val<uint32_t>(6);
        uint32_t kc_addr = get_arg_val<uint32_t>(7);
        uint32_t vc_addr = get_arg_val<uint32_t>(8);
        uint32_t h = get_arg_val<uint32_t>(9);
        uint32_t max_ctx = get_arg_val<uint32_t>(10);
        uint32_t mt_rt = get_arg_val<uint32_t>(11);
        uint32_t n_past_blks_rt = get_arg_val<uint32_t>(12);
        uint32_t sync_l1_addr = get_arg_val<uint32_t>(13);
        (void)n_past_blks_rt;

        const auto s_ctrl = TensorAccessor(s_ctrl_args, ctrl_addr);
        const auto s_qf = TensorAccessor(s_qf_args, qf_addr);
        const auto s_kr = TensorAccessor(s_kr_args, kr_addr);
        const auto s_vr = TensorAccessor(s_vr_args, vr_addr);
        const auto s_qn = TensorAccessor(s_qn_args, qn_addr);
        const auto s_kn = TensorAccessor(s_kn_args, kn_addr);
        const auto s_rope = TensorAccessor(s_rope_args, rope_addr);
        const auto s_kc = TensorAccessor(s_kc_args, kc_addr);
        const auto s_vc = TensorAccessor(s_vc_args, vc_addr);

        uint32_t kh = h >> 3;
        uint32_t is_kv_writer = (h == 0u || h == 8u) ? 1u : 0u;
        uint32_t max_ctx_tiles = max_ctx >> 5;

        constexpr tt::CBIndex cb_x = tt::CBIndex::c_0;
        constexpr tt::CBIndex cb_w = tt::CBIndex::c_1;
        constexpr tt::CBIndex cb_cs = tt::CBIndex::c_2;
        constexpr tt::CBIndex cb_inv = tt::CBIndex::c_3;
        constexpr tt::CBIndex cb_ones = tt::CBIndex::c_4;
        constexpr tt::CBIndex cb_k_blk = tt::CBIndex::c_5;
        constexpr tt::CBIndex cb_v_blk = tt::CBIndex::c_6;
        constexpr tt::CBIndex cb_mask = tt::CBIndex::c_7;
        constexpr tt::CBIndex cb_ctrl = tt::CBIndex::c_10;
        constexpr tt::CBIndex cb_rcache = tt::CBIndex::c_12;
        constexpr tt::CBIndex cb_kr_fb = tt::CBIndex::c_18;

        uint32_t l1_ctrl = get_write_ptr(cb_ctrl);
        uint32_t l1_rcache = get_write_ptr(cb_rcache);
        noc_async_read_page(0, s_ctrl, l1_ctrl);
        noc_async_read_barrier();
        const BhCtrlHeaderLocal* hdr = reinterpret_cast<const BhCtrlHeaderLocal*>(l1_ctrl);
        uint32_t m_tokens = hdr->m_tokens;
        uint32_t kv_len = hdr->kv_len;
        uint32_t is_tree = hdr->is_tree;
        if (m_tokens > (mt_rt << 5)) {
            m_tokens = mt_rt << 5;
        }
        uint32_t cached_pt = 0xFFFFFFFFu;
        uint32_t n_full_past = kv_len >> 5;
        uint32_t rem_past = kv_len & 31u;
        uint32_t has_part_past = (rem_past != 0u) ? 1u : 0u;
        uint32_t n_past_blks = n_full_past + has_part_past;

        volatile uint32_t* sp = reinterpret_cast<volatile uint32_t*>(sync_l1_addr);
        sp[16] = 0u;
        sp[32] = 0u;
        sp[48] = 0u;
        asm volatile("fence rw, rw" ::: "memory");
        sp[0] = 0x80000000u | (n_past_blks << 1) | has_part_past;
        while (sp[16] == 0u || sp[32] == 0u || sp[48] == 0u) {
            asm volatile("fence" ::: "memory");
        }
        asm volatile("fence rw, rw" ::: "memory");
        sp[0] = 0u;

        cb_reserve_back(cb_inv, 1);
        fill_tile_bf16(get_write_ptr(cb_inv), 0x3B80u);
        cb_push_back(cb_inv, 1);
        cb_reserve_back(cb_ones, 1);
        fill_tile_bf16(get_write_ptr(cb_ones), 0x3F80u);
        cb_push_back(cb_ones, 1);

        for (uint32_t tm = 0; tm < mt_rt; ++tm) {
            uint32_t base_t = tm << 5;
            uint32_t rows_in_tm = (m_tokens > base_t) ? (m_tokens - base_t) : 0u;
            if (rows_in_tm > 32u) {
                rows_in_tm = 32u;
            }

            cb_reserve_back(cb_x, 8);
            cb_reserve_back(cb_w, 8);
            uint32_t lx = get_write_ptr(cb_x);
            uint32_t lw = get_write_ptr(cb_w);
            uint32_t q_base = tm * 256u + h * 16u;
            for (uint32_t d = 0; d < 8u; ++d) {
                noc_async_read_page(q_base + d, s_qf, lx + (d << 11));
                noc_async_read_page(d, s_qn, lw + (d << 11));
            }
            noc_async_read_barrier();
            cb_push_back(cb_x, 8);
            cb_push_back(cb_w, 8);

            cb_reserve_back(cb_cs, 2);
            uint32_t l_cs = get_write_ptr(cb_cs);
            fill_rope_tiles(hdr, tm, rows_in_tm, l1_rcache, cached_pt, l_cs, l_cs + 2048u, s_rope);
            cb_push_back(cb_cs, 2);

            for (uint32_t blk = 0; blk < n_past_blks; ++blk) {
                uint32_t slot_blk = (max_ctx_tiles > 0u) ? (blk % max_ctx_tiles) : blk;
                uint32_t kv_base = (kh * max_ctx_tiles + slot_blk) * 8u;
                cb_reserve_back(cb_k_blk, 8);
                cb_reserve_back(cb_v_blk, 8);
                uint32_t lk = get_write_ptr(cb_k_blk);
                uint32_t lv = get_write_ptr(cb_v_blk);
                for (uint32_t d = 0; d < 8u; ++d) {
                    noc_async_read_page(kv_base + d, s_kc, lk + (d << 11));
                    noc_async_read_page(kv_base + d, s_vc, lv + (d << 11));
                }
                if (has_part_past != 0u && blk == n_full_past) {
                    cb_reserve_back(cb_mask, 1);
                    fill_partial_mask(reinterpret_cast<uint16_t*>(get_write_ptr(cb_mask)), rem_past);
                    cb_push_back(cb_mask, 1);
                }
                noc_async_read_barrier();
                cb_push_back(cb_k_blk, 8);
                cb_push_back(cb_v_blk, 8);
            }

            for (uint32_t tm_k = 0; tm_k <= tm; ++tm_k) {
                uint32_t kbase_t = tm_k << 5;
                uint32_t krows = (m_tokens > kbase_t) ? (m_tokens - kbase_t) : 0u;
                if (krows > 32u) {
                    krows = 32u;
                }
                uint32_t kv_in_base = tm_k * 16u + kh * 8u;
                cb_reserve_back(cb_x, 8);
                cb_reserve_back(cb_w, 8);
                uint32_t lx2 = get_write_ptr(cb_x);
                uint32_t lw2 = get_write_ptr(cb_w);
                for (uint32_t d = 0; d < 8u; ++d) {
                    noc_async_read_page(kv_in_base + d, s_kr, lx2 + (d << 11));
                    noc_async_read_page(d, s_kn, lw2 + (d << 11));
                }
                noc_async_read_barrier();
                cb_push_back(cb_x, 8);
                cb_push_back(cb_w, 8);

                cb_reserve_back(cb_cs, 2);
                uint32_t l_cs2 = get_write_ptr(cb_cs);
                fill_rope_tiles(hdr, tm_k, krows, l1_rcache, cached_pt, l_cs2, l_cs2 + 2048u, s_rope);
                cb_push_back(cb_cs, 2);

                cb_wait_front(cb_kr_fb, 8);
                cb_reserve_back(cb_k_blk, 8);
                cb_reserve_back(cb_v_blk, 8);
                uint32_t l_kfb = get_read_ptr(cb_kr_fb);
                uint32_t lk2 = get_write_ptr(cb_k_blk);
                uint32_t lv2 = get_write_ptr(cb_v_blk);
                copy_8_tiles_l1(l_kfb, lk2);
                for (uint32_t d = 0; d < 8u; ++d) {
                    noc_async_read_page(kv_in_base + d, s_vr, lv2 + (d << 11));
                }
                noc_async_read_barrier();
                if (is_kv_writer && tm_k == tm && krows > 0u) {
                    for (uint32_t r = 0; r < krows; ++r) {
                        uint32_t abs_s = kv_len + kbase_t + r;
                        uint32_t slot = (max_ctx > 0u) ? (abs_s % max_ctx) : abs_s;
                        uint32_t dst_blk = slot >> 5;
                        uint32_t dst_r = slot & 31u;
                        uint32_t dst_base = (kh * max_ctx_tiles + dst_blk) * 8u;
                        for (uint32_t d = 0; d < 8u; ++d) {
                            write_kv_row_to_cache(lk2 + (d << 11), r, dst_base + d, dst_r, s_kc);
                            write_kv_row_to_cache(lv2 + (d << 11), r, dst_base + d, dst_r, s_vc);
                        }
                    }
                    noc_async_write_barrier();
                }
                cb_pop_front(cb_kr_fb, 8);
                if (tm_k == tm) {
                    cb_reserve_back(cb_mask, 1);
                    fill_diag_mask(reinterpret_cast<uint16_t*>(get_write_ptr(cb_mask)), rows_in_tm, is_tree, hdr);
                    cb_push_back(cb_mask, 1);
                }
                cb_push_back(cb_k_blk, 8);
                cb_push_back(cb_v_blk, 8);
            }

            cb_reserve_back(cb_x, 8);
            uint32_t lg = get_write_ptr(cb_x);
            uint32_t g_base = tm * 256u + h * 16u + 8u;
            for (uint32_t d = 0; d < 8u; ++d) {
                noc_async_read_page(g_base + d, s_qf, lg + (d << 11));
            }
            noc_async_read_barrier();
            cb_push_back(cb_x, 8);
        }
    } else if constexpr (MODE == 1u) {
        constexpr auto s_ctrl_args = TensorAccessorArgs<(MODE - 1u) + 1u>();
        constexpr auto s_kc_args = TensorAccessorArgs<s_ctrl_args.next_compile_time_args_offset()>();
        constexpr auto s_vc_args = TensorAccessorArgs<s_kc_args.next_compile_time_args_offset()>();

        uint32_t ctrl_addr = get_arg_val<uint32_t>(0);
        uint32_t kc_addr = get_arg_val<uint32_t>(1);
        uint32_t vc_addr = get_arg_val<uint32_t>(2);
        uint32_t start_kh = get_arg_val<uint32_t>(3);
        uint32_t num_kh = get_arg_val<uint32_t>(4);
        uint32_t max_ctx = get_arg_val<uint32_t>(5);

        const auto s_ctrl = TensorAccessor(s_ctrl_args, ctrl_addr);
        const auto s_kc = TensorAccessor(s_kc_args, kc_addr);
        const auto s_vc = TensorAccessor(s_vc_args, vc_addr);
        uint32_t max_ctx_tiles = max_ctx >> 5;

        constexpr tt::CBIndex cb_ctrl = tt::CBIndex::c_0;
        constexpr tt::CBIndex cb_tmp_k = tt::CBIndex::c_1;
        constexpr tt::CBIndex cb_tmp_v = tt::CBIndex::c_2;

        uint32_t l1_ctrl = get_write_ptr(cb_ctrl);
        uint32_t l1_k = get_write_ptr(cb_tmp_k);
        uint32_t l1_v = get_write_ptr(cb_tmp_v);

        noc_async_read_page(0, s_ctrl, l1_ctrl);
        noc_async_read_barrier();
        const BhCtrlHeaderLocal* hdr = reinterpret_cast<const BhCtrlHeaderLocal*>(l1_ctrl);
        uint32_t n_acc = hdr->n_acc_prev;
        if (n_acc <= 1u) {
            return;
        }
        if (n_acc > 32u) {
            n_acc = 32u;
        }
        uint32_t pos0 = hdr->kv_len;
        uint32_t end_kh = start_kh + num_kh;
        for (uint32_t step = 1u; step < n_acc; ++step) {
            int32_t src_i = hdr->prev_path[step];
            if (src_i < 0 || static_cast<uint32_t>(src_i) == step) {
                continue;
            }
            uint32_t sslot = (max_ctx > 0u) ? ((pos0 + static_cast<uint32_t>(src_i)) % max_ctx) : (pos0 + static_cast<uint32_t>(src_i));
            uint32_t dslot = (max_ctx > 0u) ? ((pos0 + step) % max_ctx) : (pos0 + step);
            uint32_t s_blk = sslot >> 5;
            uint32_t s_r = sslot & 31u;
            uint32_t d_blk = dslot >> 5;
            uint32_t d_r = dslot & 31u;
            for (uint32_t kh = start_kh; kh < end_kh; ++kh) {
                uint32_t s_base = (kh * max_ctx_tiles + s_blk) * 8u;
                uint32_t d_base = (kh * max_ctx_tiles + d_blk) * 8u;
                for (uint32_t d = 0; d < 8u; ++d) {
                    noc_async_read_page(s_base + d, s_kc, l1_k);
                    noc_async_read_page(s_base + d, s_vc, l1_v);
                    noc_async_read_barrier();
                    write_kv_row_to_cache(l1_k, s_r, d_base + d, d_r, s_kc);
                    write_kv_row_to_cache(l1_v, s_r, d_base + d, d_r, s_vc);
                    noc_async_write_barrier();
                }
            }
        }
    } else if constexpr (MODE == 2u) {
        constexpr auto s_ctrl_args = TensorAccessorArgs<(MODE - 2u) + 1u>();
        constexpr auto s_kr_args = TensorAccessorArgs<s_ctrl_args.next_compile_time_args_offset()>();
        constexpr auto s_kn_args = TensorAccessorArgs<s_kr_args.next_compile_time_args_offset()>();
        constexpr auto s_rope_args = TensorAccessorArgs<s_kn_args.next_compile_time_args_offset()>();

        uint32_t ctrl_addr = get_arg_val<uint32_t>(0);
        uint32_t kr_addr = get_arg_val<uint32_t>(1);
        uint32_t kn_addr = get_arg_val<uint32_t>(2);
        uint32_t rope_addr = get_arg_val<uint32_t>(3);
        uint32_t kh = get_arg_val<uint32_t>(4);
        uint32_t tm_start = get_arg_val<uint32_t>(5);
        uint32_t tm_cnt = get_arg_val<uint32_t>(6);
        uint32_t mt_rt = get_arg_val<uint32_t>(7);

        const auto s_ctrl = TensorAccessor(s_ctrl_args, ctrl_addr);
        const auto s_kr = TensorAccessor(s_kr_args, kr_addr);
        const auto s_kn = TensorAccessor(s_kn_args, kn_addr);
        const auto s_rope = TensorAccessor(s_rope_args, rope_addr);

        constexpr tt::CBIndex cb_x = tt::CBIndex::c_0;
        constexpr tt::CBIndex cb_w = tt::CBIndex::c_1;
        constexpr tt::CBIndex cb_cs = tt::CBIndex::c_2;
        constexpr tt::CBIndex cb_inv = tt::CBIndex::c_3;
        constexpr tt::CBIndex cb_ctrl = tt::CBIndex::c_10;
        constexpr tt::CBIndex cb_rcache = tt::CBIndex::c_12;

        uint32_t l1_ctrl = get_write_ptr(cb_ctrl);
        uint32_t l1_rcache = get_write_ptr(cb_rcache);
        noc_async_read_page(0, s_ctrl, l1_ctrl);
        noc_async_read_barrier();
        const BhCtrlHeaderLocal* hdr = reinterpret_cast<const BhCtrlHeaderLocal*>(l1_ctrl);
        uint32_t m_tokens = hdr->m_tokens;
        if (m_tokens > (mt_rt << 5)) {
            m_tokens = mt_rt << 5;
        }
        uint32_t cached_pt = 0xFFFFFFFFu;

        cb_reserve_back(cb_inv, 1);
        fill_tile_bf16(get_write_ptr(cb_inv), 0x3B80u);
        cb_push_back(cb_inv, 1);

        uint32_t tm_end = tm_start + tm_cnt;
        for (uint32_t tm = tm_start; tm < tm_end; ++tm) {
            uint32_t base_t = tm << 5;
            uint32_t rows = (m_tokens > base_t) ? (m_tokens - base_t) : 0u;
            if (rows > 32u) {
                rows = 32u;
            }
            uint32_t kv_in_base = tm * 16u + kh * 8u;
            cb_reserve_back(cb_x, 8);
            cb_reserve_back(cb_w, 8);
            uint32_t lx = get_write_ptr(cb_x);
            uint32_t lw = get_write_ptr(cb_w);
            for (uint32_t d = 0; d < 8u; ++d) {
                noc_async_read_page(kv_in_base + d, s_kr, lx + (d << 11));
                noc_async_read_page(d, s_kn, lw + (d << 11));
            }
            noc_async_read_barrier();
            cb_push_back(cb_x, 8);
            cb_push_back(cb_w, 8);

            cb_reserve_back(cb_cs, 2);
            uint32_t l_cs = get_write_ptr(cb_cs);
            fill_rope_tiles(hdr, tm, rows, l1_rcache, cached_pt, l_cs, l_cs + 2048u, s_rope);
            cb_push_back(cb_cs, 2);
        }
    } else if constexpr (MODE == 3u) {
        constexpr auto s_ctrl_args = TensorAccessorArgs<(MODE - 3u) + 2u>();
        constexpr auto s_qf_args = TensorAccessorArgs<s_ctrl_args.next_compile_time_args_offset()>();
        constexpr auto s_krope_args = TensorAccessorArgs<s_qf_args.next_compile_time_args_offset()>();
        constexpr auto s_vr_args = TensorAccessorArgs<s_krope_args.next_compile_time_args_offset()>();
        constexpr auto s_qn_args = TensorAccessorArgs<s_vr_args.next_compile_time_args_offset()>();
        constexpr auto s_rope_args = TensorAccessorArgs<s_qn_args.next_compile_time_args_offset()>();
        constexpr auto s_kc_args = TensorAccessorArgs<s_rope_args.next_compile_time_args_offset()>();
        constexpr auto s_vc_args = TensorAccessorArgs<s_kc_args.next_compile_time_args_offset()>();

        uint32_t ctrl_addr = get_arg_val<uint32_t>(0);
        uint32_t qf_addr = get_arg_val<uint32_t>(1);
        uint32_t krope_addr = get_arg_val<uint32_t>(2);
        uint32_t vr_addr = get_arg_val<uint32_t>(3);
        uint32_t qn_addr = get_arg_val<uint32_t>(4);
        uint32_t rope_addr = get_arg_val<uint32_t>(5);
        uint32_t kc_addr = get_arg_val<uint32_t>(6);
        uint32_t vc_addr = get_arg_val<uint32_t>(7);
        uint32_t h = get_arg_val<uint32_t>(8);
        uint32_t max_ctx = get_arg_val<uint32_t>(9);
        uint32_t grp_id = get_arg_val<uint32_t>(10);
        uint32_t n_grp = get_arg_val<uint32_t>(11);
        uint32_t mt_rt = get_arg_val<uint32_t>(12);
        uint32_t sync_l1_addr = get_arg_val<uint32_t>(13);
        uint32_t mx0 = get_arg_val<uint32_t>(14);
        uint32_t my0 = get_arg_val<uint32_t>(15);
        uint32_t mx1 = get_arg_val<uint32_t>(16);
        uint32_t my1 = get_arg_val<uint32_t>(17);
        uint32_t n_dests = get_arg_val<uint32_t>(18);
        uint32_t sender_x = get_arg_val<uint32_t>(19);
        uint32_t sender_y = get_arg_val<uint32_t>(20);
        uint32_t sender_sem_id = get_arg_val<uint32_t>(21);
        uint32_t recv_sem_id = get_arg_val<uint32_t>(22);
        uint32_t valid_sem_id = get_arg_val<uint32_t>(23);

        const auto s_ctrl = TensorAccessor(s_ctrl_args, ctrl_addr);
        const auto s_qf = TensorAccessor(s_qf_args, qf_addr);
        const auto s_krope = TensorAccessor(s_krope_args, krope_addr);
        const auto s_vr = TensorAccessor(s_vr_args, vr_addr);
        const auto s_qn = TensorAccessor(s_qn_args, qn_addr);
        const auto s_rope = TensorAccessor(s_rope_args, rope_addr);
        const auto s_kc = TensorAccessor(s_kc_args, kc_addr);
        const auto s_vc = TensorAccessor(s_vc_args, vc_addr);

        uint32_t kh = h >> 3;
        uint32_t max_ctx_tiles = max_ctx >> 5;

        const uint32_t sender_sem_addr = get_semaphore(sender_sem_id);
        const uint32_t recv_sem_addr = get_semaphore(recv_sem_id);
        const uint32_t valid_sem_addr = get_semaphore(valid_sem_id);
        volatile tt_l1_ptr uint32_t* sender_sem_ptr = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(sender_sem_addr);
        volatile tt_l1_ptr uint32_t* recv_sem_ptr = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(recv_sem_addr);
        const uint64_t sender_sem_noc = get_noc_addr(sender_x, sender_y, sender_sem_addr);
        const uint64_t recv_sem_mcast = get_noc_multicast_addr(mx0, my0, mx1, my1, recv_sem_addr);

        auto load_kv_8 = [&](tt::CBIndex cb_dst, uint32_t page_base, const auto& acc) {
            cb_reserve_back(cb_dst, 8);
            uint32_t l_dst = get_write_ptr(cb_dst);
            if constexpr (MCAST_ROLE == 2u) {
                noc_semaphore_set(recv_sem_ptr, 0u);
                noc_semaphore_inc(sender_sem_noc, 1u);
                noc_semaphore_wait(recv_sem_ptr, 1u);
            } else {
                for (uint32_t d = 0u; d < 8u; ++d) {
                    noc_async_read_page(page_base + d, acc, l_dst + (d << 11));
                }
                noc_async_read_barrier();
                if constexpr (MCAST_ROLE == 1u) {
                    if (n_dests > 0u) {
                        noc_semaphore_wait(sender_sem_ptr, n_dests);
                        noc_semaphore_set(sender_sem_ptr, 0u);
                        noc_async_write_multicast(l_dst, get_noc_multicast_addr(mx0, my0, mx1, my1, l_dst), 16384u, n_dests);
                        noc_semaphore_set_multicast(valid_sem_addr, recv_sem_mcast, n_dests);
                        noc_async_writes_flushed();
                    }
                }
            }
            cb_push_back(cb_dst, 8);
        };

        constexpr tt::CBIndex cb_x = tt::CBIndex::c_0;
        constexpr tt::CBIndex cb_w = tt::CBIndex::c_1;
        constexpr tt::CBIndex cb_cs = tt::CBIndex::c_2;
        constexpr tt::CBIndex cb_inv = tt::CBIndex::c_3;
        constexpr tt::CBIndex cb_ones = tt::CBIndex::c_4;
        constexpr tt::CBIndex cb_k_blk = tt::CBIndex::c_5;
        constexpr tt::CBIndex cb_v_blk = tt::CBIndex::c_6;
        constexpr tt::CBIndex cb_mask = tt::CBIndex::c_7;
        constexpr tt::CBIndex cb_ctrl = tt::CBIndex::c_10;
        constexpr tt::CBIndex cb_rcache = tt::CBIndex::c_12;

        uint32_t l1_ctrl = get_write_ptr(cb_ctrl);
        uint32_t l1_rcache = get_write_ptr(cb_rcache);
        if constexpr (MCAST_ROLE == 2u) {
            noc_semaphore_set(recv_sem_ptr, 0u);
            noc_semaphore_inc(sender_sem_noc, 1u);
            noc_semaphore_wait(recv_sem_ptr, 1u);
        } else {
            noc_async_read_page(0, s_ctrl, l1_ctrl);
            noc_async_read_barrier();
            if constexpr (MCAST_ROLE == 1u) {
                if (n_dests > 0u) {
                    noc_semaphore_wait(sender_sem_ptr, n_dests);
                    noc_semaphore_set(sender_sem_ptr, 0u);
                    noc_async_write_multicast(l1_ctrl, get_noc_multicast_addr(mx0, my0, mx1, my1, l1_ctrl), static_cast<uint32_t>(sizeof(BhCtrlHeaderLocal)), n_dests);
                    noc_semaphore_set_multicast(valid_sem_addr, recv_sem_mcast, n_dests);
                    noc_async_writes_flushed();
                }
            }
        }
        const BhCtrlHeaderLocal* hdr = reinterpret_cast<const BhCtrlHeaderLocal*>(l1_ctrl);
        uint32_t m_tokens = hdr->m_tokens;
        uint32_t kv_len = hdr->kv_len;
        if (m_tokens > (mt_rt << 5)) {
            m_tokens = mt_rt << 5;
        }
        uint32_t cached_pt = 0xFFFFFFFFu;
        uint32_t n_full_past = kv_len >> 5;
        uint32_t rem_past = kv_len & 31u;
        uint32_t has_part_past = (rem_past != 0u) ? 1u : 0u;
        uint32_t n_past_blks = n_full_past + has_part_past;

        volatile uint32_t* sp = reinterpret_cast<volatile uint32_t*>(sync_l1_addr);
        sp[16] = 0u;
        sp[32] = 0u;
        sp[48] = 0u;
        asm volatile("fence rw, rw" ::: "memory");
        sp[0] = 0x80000000u | (n_past_blks << 1) | has_part_past;
        while (sp[16] == 0u || sp[32] == 0u || sp[48] == 0u) {
            asm volatile("fence" ::: "memory");
        }
        asm volatile("fence rw, rw" ::: "memory");
        sp[0] = 0u;

        cb_reserve_back(cb_inv, 1);
        fill_tile_bf16(get_write_ptr(cb_inv), 0x3B80u);
        cb_push_back(cb_inv, 1);
        cb_reserve_back(cb_ones, 1);
        fill_tile_bf16(get_write_ptr(cb_ones), 0x3F80u);
        cb_push_back(cb_ones, 1);

        for (uint32_t row = 0u; row * n_grp < mt_rt; ++row) {
            uint32_t tm = ((row & 1u) == 0u) ? (row * n_grp + grp_id) : (row * n_grp + (n_grp - 1u - grp_id));
            if (tm >= mt_rt) {
                continue;
            }
            uint32_t base_t = tm << 5;
            uint32_t rows_in_tm = (m_tokens > base_t) ? (m_tokens - base_t) : 0u;
            if (rows_in_tm > 32u) {
                rows_in_tm = 32u;
            }

            cb_reserve_back(cb_x, 8);
            cb_reserve_back(cb_w, 8);
            uint32_t lx = get_write_ptr(cb_x);
            uint32_t lw = get_write_ptr(cb_w);
            uint32_t q_base = tm * 256u + h * 16u;
            for (uint32_t d = 0; d < 8u; ++d) {
                noc_async_read_page(q_base + d, s_qf, lx + (d << 11));
                noc_async_read_page(d, s_qn, lw + (d << 11));
            }
            noc_async_read_barrier();
            cb_push_back(cb_x, 8);
            cb_push_back(cb_w, 8);

            cb_reserve_back(cb_cs, 2);
            uint32_t l_cs = get_write_ptr(cb_cs);
            fill_rope_tiles(hdr, tm, rows_in_tm, l1_rcache, cached_pt, l_cs, l_cs + 2048u, s_rope);
            cb_push_back(cb_cs, 2);

            uint32_t past_b4 = n_full_past & ~3u;
            for (uint32_t blk = 0; blk < past_b4; blk += 4u) {
                for (uint32_t j = 0u; j < 4u; ++j) {
                    uint32_t slot_blk = (max_ctx_tiles > 0u) ? ((blk + j) % max_ctx_tiles) : (blk + j);
                    load_kv_8(cb_k_blk, (kh * max_ctx_tiles + slot_blk) * 8u, s_kc);
                }
                for (uint32_t j = 0u; j < 4u; ++j) {
                    uint32_t slot_blk = (max_ctx_tiles > 0u) ? ((blk + j) % max_ctx_tiles) : (blk + j);
                    load_kv_8(cb_v_blk, (kh * max_ctx_tiles + slot_blk) * 8u, s_vc);
                }
            }
            for (uint32_t blk = past_b4; blk < n_past_blks; ++blk) {
                uint32_t slot_blk = (max_ctx_tiles > 0u) ? (blk % max_ctx_tiles) : blk;
                uint32_t kv_base = (kh * max_ctx_tiles + slot_blk) * 8u;
                load_kv_8(cb_k_blk, kv_base, s_kc);
                if (has_part_past != 0u && blk == n_full_past) {
                    cb_reserve_back(cb_mask, 1);
                    fill_partial_mask(reinterpret_cast<uint16_t*>(get_write_ptr(cb_mask)), rem_past);
                    cb_push_back(cb_mask, 1);
                }
                load_kv_8(cb_v_blk, kv_base, s_vc);
            }

            uint32_t cur_b4 = tm & ~3u;
            for (uint32_t tm_k = 0; tm_k < cur_b4; tm_k += 4u) {
                for (uint32_t j = 0u; j < 4u; ++j) {
                    load_kv_8(cb_k_blk, (tm_k + j) * 16u + kh * 8u, s_krope);
                }
                for (uint32_t j = 0u; j < 4u; ++j) {
                    load_kv_8(cb_v_blk, (tm_k + j) * 16u + kh * 8u, s_vr);
                }
            }
            for (uint32_t tm_k = cur_b4; tm_k <= tm; ++tm_k) {
                uint32_t kv_in_base = tm_k * 16u + kh * 8u;
                load_kv_8(cb_k_blk, kv_in_base, s_krope);
                if (tm_k == tm) {
                    cb_reserve_back(cb_mask, 1);
                    fill_diag_mask(reinterpret_cast<uint16_t*>(get_write_ptr(cb_mask)), rows_in_tm, 0u, hdr);
                    cb_push_back(cb_mask, 1);
                }
                load_kv_8(cb_v_blk, kv_in_base, s_vr);
            }

            cb_reserve_back(cb_x, 8);
            uint32_t lg = get_write_ptr(cb_x);
            uint32_t g_base = tm * 256u + h * 16u + 8u;
            for (uint32_t d = 0; d < 8u; ++d) {
                noc_async_read_page(g_base + d, s_qf, lg + (d << 11));
            }
            noc_async_read_barrier();
            cb_push_back(cb_x, 8);
        }
    }
}

void kernel_main() {
    constexpr uint32_t mode = get_compile_time_arg_val(0);
    constexpr uint32_t mcast_role = opt_gqa_ct_arg<(mode == 3u ? 1u : 0u), 1u>();
    run_gqa_reader<mode, mcast_role>();
}
