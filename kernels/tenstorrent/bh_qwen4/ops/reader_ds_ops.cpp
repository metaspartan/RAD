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

static inline int32_t bf16_sort_key(uint16_t u) {
    return (u & 0x8000u) ? -static_cast<int32_t>(u & 0x7FFFu) : static_cast<int32_t>(u);
}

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

static inline void zero_tile_row(uint16_t* dst, uint32_t dst_r) {
    uint32_t df = (dst_r >> 4) << 1;
    uint32_t dr = dst_r & 15u;
    uint32_t* d0 = reinterpret_cast<uint32_t*>(dst + (df << 8) + (dr << 4));
    uint32_t* d1 = reinterpret_cast<uint32_t*>(dst + ((df + 1u) << 8) + (dr << 4));
    for (uint32_t c = 0; c < 8u; ++c) {
        d0[c] = 0u;
        d1[c] = 0u;
    }
}

static inline void mask_and_update_max_ds(
    const uint16_t* raw_sc,
    uint16_t* dst_sc,
    uint16_t* m_prev_arr,
    uint16_t* m_prev_tile,
    uint16_t* m_new_tile,
    uint32_t k_len,
    uint32_t& first_blk,
    uint32_t is_ring,
    uint32_t blk_pos0,
    uint32_t ring_len,
    uint32_t causal) {
    zero_tile(reinterpret_cast<uint32_t>(m_prev_tile));
    zero_tile(reinterpret_cast<uint32_t>(m_new_tile));
    for (uint32_t r = 0; r < 32u; ++r) {
        if (r >= k_len) {
            for (uint32_t c = 0; c < 32u; ++c) {
                dst_sc[tile_elem_off(r, c)] = 0xC61Cu;
            }
            m_prev_tile[tile_elem_off(r, 0u)] = 0x0000u;
            m_new_tile[tile_elem_off(r, 0u)] = 0x0000u;
            continue;
        }
        uint16_t prev_m = first_blk ? 0xC61Cu : m_prev_arr[r];
        int32_t best_key = -0x7FFFFFFF;
        uint16_t best_u = prev_m;
        uint32_t any_valid = 0u;
        for (uint32_t c = 0; c < 32u; ++c) {
            uint32_t valid = 0u;
            if (is_ring) {
                valid = (blk_pos0 + c < ring_len) ? 1u : 0u;
            } else if (c < k_len) {
                valid = (!causal || c <= r) ? 1u : 0u;
            }
            uint32_t off = tile_elem_off(r, c);
            if (valid) {
                uint16_t v = raw_sc[off];
                dst_sc[off] = v;
                int32_t k = bf16_sort_key(v);
                if (!any_valid || k > best_key) {
                    best_key = k;
                    best_u = v;
                    any_valid = 1u;
                }
            } else {
                dst_sc[off] = 0xC61Cu;
            }
        }
        uint16_t new_m = prev_m;
        if (first_blk) {
            new_m = any_valid ? best_u : 0xC61Cu;
        } else if (any_valid && bf16_sort_key(best_u) > bf16_sort_key(prev_m)) {
            new_m = best_u;
        }
        m_prev_tile[tile_elem_off(r, 0u)] = prev_m;
        m_new_tile[tile_elem_off(r, 0u)] = new_m;
        m_prev_arr[r] = new_m;
    }
    first_blk = 0u;
}

template <uint32_t DS_MODE>
static inline void run_ds_reader() {
    if constexpr (DS_MODE == 0u) {
        constexpr uint32_t add_mode = get_compile_time_arg_val((DS_MODE - 0u) + 1u);
        constexpr uint32_t n_tiles = get_compile_time_arg_val((DS_MODE - 0u) + 2u);
        constexpr auto s_hid_args = TensorAccessorArgs<(DS_MODE - 0u) + 3u>();
        constexpr auto s_dyn_args = TensorAccessorArgs<s_hid_args.next_compile_time_args_offset()>();
        constexpr auto s_base_args = TensorAccessorArgs<s_dyn_args.next_compile_time_args_offset()>();
        constexpr auto s_x_args = TensorAccessorArgs<s_base_args.next_compile_time_args_offset()>();

        uint32_t hid_addr = get_arg_val<uint32_t>(0);
        uint32_t dyn_addr = get_arg_val<uint32_t>(1);
        uint32_t base_addr = get_arg_val<uint32_t>(2);
        uint32_t x_addr = get_arg_val<uint32_t>(3);
        uint32_t block_size = get_arg_val<uint32_t>(4);
        uint32_t group_size = get_arg_val<uint32_t>(5);
        uint32_t side = get_arg_val<uint32_t>(6);
        uint32_t start_work = get_arg_val<uint32_t>(7);
        uint32_t num_work = get_arg_val<uint32_t>(8);
        uint32_t b_total = get_arg_val<uint32_t>(9);

        const auto s_hid = TensorAccessor(s_hid_args, hid_addr);
        const auto s_dyn = TensorAccessor(s_dyn_args, dyn_addr);
        const auto s_base = TensorAccessor(s_base_args, base_addr);
        const auto s_x = TensorAccessor(s_x_args, x_addr);

        constexpr tt::CBIndex cb_h0 = tt::CBIndex::c_0;
        constexpr tt::CBIndex cb_h1 = tt::CBIndex::c_1;
        constexpr tt::CBIndex cb_b0 = tt::CBIndex::c_2;
        constexpr tt::CBIndex cb_b1 = tt::CBIndex::c_3;
        constexpr tt::CBIndex cb_d0 = tt::CBIndex::c_4;
        constexpr tt::CBIndex cb_d1 = tt::CBIndex::c_5;
        constexpr tt::CBIndex cb_xin = tt::CBIndex::c_6;
        constexpr tt::CBIndex cb_dcache = tt::CBIndex::c_7;
        constexpr tt::CBIndex cb_hprev = tt::CBIndex::c_8;

        uint32_t l1_dc0 = get_write_ptr(cb_dcache);
        uint32_t l1_dc1 = l1_dc0 + 2048u;
        uint32_t l1_hp = get_write_ptr(cb_hprev);
        uint32_t cached_pg0 = 0xFFFFFFFFu;
        uint32_t cached_pg1 = 0xFFFFFFFFu;

        uint32_t n_embd = n_tiles << 5;
        uint32_t n_groups = n_embd / group_size;
        uint32_t dyn_nt = (4u * n_groups + 31u) >> 5;
        uint32_t side_off = side * 2u * n_groups;
        uint32_t base_s0 = side * 2u * n_tiles;
        uint32_t base_s1 = (side * 2u + 1u) * n_tiles;
        bool uniform_group = (group_size >= 32u) && ((group_size & 31u) == 0u);

        uint32_t end_work = start_work + num_work;
        for (uint32_t wid = start_work; wid < end_work; ++wid) {
            uint32_t tm = wid / n_tiles;
            uint32_t td = wid % n_tiles;
            uint32_t h_page = tm * n_tiles + td;
            uint32_t base_bt = tm << 5;

            cb_reserve_back(cb_h0, 1);
            cb_reserve_back(cb_h1, 1);
            cb_reserve_back(cb_b0, 1);
            cb_reserve_back(cb_b1, 1);
            cb_reserve_back(cb_d0, 1);
            cb_reserve_back(cb_d1, 1);

            uint32_t l_h0 = get_write_ptr(cb_h0);
            uint32_t l_h1 = get_write_ptr(cb_h1);
            uint32_t l_d0 = get_write_ptr(cb_d0);
            uint32_t l_d1 = get_write_ptr(cb_d1);

            noc_async_read_page(h_page, s_hid, l_h0);
            noc_async_read_page(base_s0 + td, s_base, get_write_ptr(cb_b0));
            noc_async_read_page(base_s1 + td, s_base, get_write_ptr(cb_b1));
            if (tm > 0u) {
                noc_async_read_page((tm - 1u) * n_tiles + td, s_hid, l1_hp);
            }
            uint32_t g_uni = (td << 5) / group_size;
            uint32_t col0_uni = side_off + g_uni;
            uint32_t col1_uni = side_off + n_groups + g_uni;
            uint32_t pg0_uni = tm * dyn_nt + (col0_uni >> 5);
            uint32_t pg1_uni = tm * dyn_nt + (col1_uni >> 5);
            if (uniform_group) {
                if (pg0_uni != cached_pg0) {
                    cached_pg0 = pg0_uni;
                    noc_async_read_page(pg0_uni, s_dyn, l1_dc0);
                }
                if (pg1_uni != cached_pg1) {
                    cached_pg1 = pg1_uni;
                    noc_async_read_page(pg1_uni, s_dyn, l1_dc1);
                }
            }
            noc_async_read_barrier();

            uint16_t* h0p = reinterpret_cast<uint16_t*>(l_h0);
            uint16_t* h1p = reinterpret_cast<uint16_t*>(l_h1);
            uint16_t* hpp = reinterpret_cast<uint16_t*>(l1_hp);
            uint16_t* d0p = reinterpret_cast<uint16_t*>(l_d0);
            uint16_t* d1p = reinterpret_cast<uint16_t*>(l_d1);
            const uint16_t* dc0p = reinterpret_cast<const uint16_t*>(l1_dc0);
            const uint16_t* dc1p = reinterpret_cast<const uint16_t*>(l1_dc1);

            if (uniform_group) {
                uint32_t c0_in = col0_uni & 31u;
                uint32_t c1_in = col1_uni & 31u;
                for (uint32_t r = 0; r < 32u; ++r) {
                    uint32_t bt = base_bt + r;
                    uint32_t df = (r >> 4) << 1;
                    uint32_t dr = r & 15u;
                    uint32_t* d0_f0 = reinterpret_cast<uint32_t*>(d0p + (df << 8) + (dr << 4));
                    uint32_t* d0_f1 = reinterpret_cast<uint32_t*>(d0p + ((df + 1u) << 8) + (dr << 4));
                    uint32_t* d1_f0 = reinterpret_cast<uint32_t*>(d1p + (df << 8) + (dr << 4));
                    uint32_t* d1_f1 = reinterpret_cast<uint32_t*>(d1p + ((df + 1u) << 8) + (dr << 4));
                    if (bt >= b_total) {
                        zero_tile_row(h0p, r);
                        zero_tile_row(h1p, r);
                        for (uint32_t j = 0u; j < 8u; ++j) {
                            d0_f0[j] = 0u;
                            d0_f1[j] = 0u;
                            d1_f0[j] = 0u;
                            d1_f1[j] = 0u;
                        }
                        continue;
                    }
                    uint32_t slot = bt % block_size;
                    if (slot == 0u) {
                        zero_tile_row(h1p, r);
                    } else if (r > 0u) {
                        copy_tile_row(h0p, r - 1u, h1p, r);
                    } else {
                        copy_tile_row(hpp, 31u, h1p, 0u);
                    }
                    uint16_t v0 = dc0p[tile_elem_off(r, c0_in)];
                    uint16_t v1 = dc1p[tile_elem_off(r, c1_in)];
                    uint32_t v0_32 = (static_cast<uint32_t>(v0) << 16) | v0;
                    uint32_t v1_32 = (static_cast<uint32_t>(v1) << 16) | v1;
                    for (uint32_t j = 0u; j < 8u; ++j) {
                        d0_f0[j] = v0_32;
                        d0_f1[j] = v0_32;
                        d1_f0[j] = v1_32;
                        d1_f1[j] = v1_32;
                    }
                }
            } else {
                zero_tile(l_d0);
                zero_tile(l_d1);
                for (uint32_t r = 0; r < 32u; ++r) {
                    uint32_t bt = base_bt + r;
                    if (bt >= b_total) {
                        zero_tile_row(h0p, r);
                        zero_tile_row(h1p, r);
                        continue;
                    }
                    uint32_t slot = bt % block_size;
                    if (slot == 0u) {
                        zero_tile_row(h1p, r);
                    } else if (r > 0u) {
                        copy_tile_row(h0p, r - 1u, h1p, r);
                    } else {
                        copy_tile_row(hpp, 31u, h1p, 0u);
                    }
                    for (uint32_t c = 0; c < 32u; ++c) {
                        uint32_t g = ((td << 5) + c) / group_size;
                        uint32_t col0 = side_off + g;
                        uint32_t col1 = side_off + n_groups + g;
                        uint32_t pg0 = tm * dyn_nt + (col0 >> 5);
                        uint32_t pg1 = tm * dyn_nt + (col1 >> 5);
                        if (pg0 != cached_pg0) {
                            cached_pg0 = pg0;
                            noc_async_read_page(pg0, s_dyn, l1_dc0);
                            noc_async_read_barrier();
                        }
                        if (pg1 != cached_pg1) {
                            cached_pg1 = pg1;
                            noc_async_read_page(pg1, s_dyn, l1_dc1);
                            noc_async_read_barrier();
                        }
                        d0p[tile_elem_off(r, c)] = dc0p[tile_elem_off(r, col0 & 31u)];
                        d1p[tile_elem_off(r, c)] = dc1p[tile_elem_off(r, col1 & 31u)];
                    }
                }
            }

            cb_push_back(cb_h0, 1);
            cb_push_back(cb_h1, 1);
            cb_push_back(cb_b0, 1);
            cb_push_back(cb_b1, 1);
            cb_push_back(cb_d0, 1);
            cb_push_back(cb_d1, 1);

            if constexpr (add_mode != 0u) {
                cb_reserve_back(cb_xin, 1);
                noc_async_read_page(h_page, s_x, get_write_ptr(cb_xin));
                noc_async_read_barrier();
                cb_push_back(cb_xin, 1);
            }
        }
    } else if constexpr (DS_MODE == 1u) {
        constexpr uint32_t d_tiles = get_compile_time_arg_val((DS_MODE - 1u) + 1u);
        constexpr auto s_q_args = TensorAccessorArgs<(DS_MODE - 1u) + 2u>();
        constexpr auto s_kr_args = TensorAccessorArgs<s_q_args.next_compile_time_args_offset()>();
        constexpr auto s_vr_args = TensorAccessorArgs<s_kr_args.next_compile_time_args_offset()>();
        constexpr auto s_kb_args = TensorAccessorArgs<s_vr_args.next_compile_time_args_offset()>();
        constexpr auto s_vb_args = TensorAccessorArgs<s_kb_args.next_compile_time_args_offset()>();
        constexpr auto s_ctrl_args = TensorAccessorArgs<s_vb_args.next_compile_time_args_offset()>();

        uint32_t q_addr = get_arg_val<uint32_t>(0);
        uint32_t kr_addr = get_arg_val<uint32_t>(1);
        uint32_t vr_addr = get_arg_val<uint32_t>(2);
        uint32_t kb_addr = get_arg_val<uint32_t>(3);
        uint32_t vb_addr = get_arg_val<uint32_t>(4);
        uint32_t h = get_arg_val<uint32_t>(5);
        uint32_t ring_len = get_arg_val<uint32_t>(6);
        uint32_t ring_tiles = get_arg_val<uint32_t>(7);
        uint32_t k_len = get_arg_val<uint32_t>(8);
        uint32_t causal = get_arg_val<uint32_t>(9);
        uint32_t ctrl_addr = get_arg_val<uint32_t>(10);
        uint32_t sync_l1_addr = get_arg_val<uint32_t>(11);

        const auto s_q = TensorAccessor(s_q_args, q_addr);
        const auto s_kr = TensorAccessor(s_kr_args, kr_addr);
        const auto s_vr = TensorAccessor(s_vr_args, vr_addr);
        const auto s_kb = TensorAccessor(s_kb_args, kb_addr);
        const auto s_vb = TensorAccessor(s_vb_args, vb_addr);
        const auto s_ctrl = TensorAccessor(s_ctrl_args, ctrl_addr);

        uint32_t kh = h >> 3;
        uint32_t max_ring = ring_tiles << 5;
        uint32_t n_ring_blks = 0u;
        if (ring_len == 0xFFFFFFFFu) {
            constexpr tt::CBIndex cb_ctrl = tt::CBIndex::c_7;
            uint32_t l1_ctrl = get_write_ptr(cb_ctrl);
            noc_async_read_page(0u, s_ctrl, l1_ctrl);
            noc_async_read_barrier();
            const BhCtrlHeaderLocal* hdr = reinterpret_cast<const BhCtrlHeaderLocal*>(l1_ctrl);
            ring_len = hdr->kv_len;
            if (ring_len > max_ring) {
                ring_len = max_ring;
            }
            n_ring_blks = (ring_len + 31u) >> 5;
        } else {
            if (ring_len > max_ring) {
                ring_len = max_ring;
            }
            n_ring_blks = (ring_len + 31u) >> 5;
        }
        if (sync_l1_addr != 0u) {
            volatile uint32_t* sp = reinterpret_cast<volatile uint32_t*>(sync_l1_addr);
            sp[16] = 0u;
            sp[32] = 0u;
            sp[48] = 0u;
            asm volatile("fence rw, rw" ::: "memory");
            sp[0] = n_ring_blks + 1u;
            while (sp[16] == 0u || sp[32] == 0u || sp[48] == 0u) {
                asm volatile("fence" ::: "memory");
            }
            asm volatile("fence rw, rw" ::: "memory");
            sp[0] = 0u;
        }
        if (k_len > 32u) {
            k_len = 32u;
        }

        constexpr tt::CBIndex cb_q = tt::CBIndex::c_0;
        constexpr tt::CBIndex cb_k = tt::CBIndex::c_1;
        constexpr tt::CBIndex cb_v = tt::CBIndex::c_2;
        constexpr tt::CBIndex cb_ones = tt::CBIndex::c_3;
        constexpr tt::CBIndex cb_mask = tt::CBIndex::c_4;

        cb_reserve_back(cb_ones, 1);
        fill_tile_bf16(get_write_ptr(cb_ones), 0x3F80u);
        cb_push_back(cb_ones, 1);

        cb_reserve_back(cb_q, d_tiles);
        uint32_t lq = get_write_ptr(cb_q);
        uint32_t q_base = h * d_tiles;
        for (uint32_t d = 0; d < d_tiles; ++d) {
            noc_async_read_page(q_base + d, s_q, lq + (d << 11));
        }
        noc_async_read_barrier();
        cb_push_back(cb_q, d_tiles);

        for (uint32_t blk = 0; blk < n_ring_blks; ++blk) {
            uint32_t kv_base = (blk * 2u + kh) * d_tiles;
            cb_reserve_back(cb_k, d_tiles);
            cb_reserve_back(cb_v, d_tiles);
            cb_reserve_back(cb_mask, 1);
            uint32_t lk = get_write_ptr(cb_k);
            uint32_t lv = get_write_ptr(cb_v);
            for (uint32_t d = 0; d < d_tiles; ++d) {
                noc_async_read_page(kv_base + d, s_kr, lk + (d << 11));
                noc_async_read_page(kv_base + d, s_vr, lv + (d << 11));
            }
            uint32_t l_msk = get_write_ptr(cb_mask);
            uint32_t blk_pos0 = blk << 5;
            if (blk_pos0 + 32u <= ring_len) {
                zero_tile(l_msk);
            } else if (blk_pos0 >= ring_len) {
                fill_tile_bf16(l_msk, 0xC61Cu);
            } else {
                uint32_t valid_c = ring_len - blk_pos0;
                uint16_t* mp = reinterpret_cast<uint16_t*>(l_msk);
                for (uint32_t r = 0u; r < 32u; ++r) {
                    for (uint32_t c = 0u; c < 32u; ++c) {
                        mp[tile_elem_off(r, c)] = (c < valid_c) ? 0x0000u : 0xC61Cu;
                    }
                }
            }
            noc_async_read_barrier();
            cb_push_back(cb_k, d_tiles);
            cb_push_back(cb_v, d_tiles);
            cb_push_back(cb_mask, 1);
        }

        uint32_t b_base = kh * d_tiles;
        cb_reserve_back(cb_k, d_tiles);
        cb_reserve_back(cb_v, d_tiles);
        cb_reserve_back(cb_mask, 1);
        uint32_t lkb = get_write_ptr(cb_k);
        uint32_t lvb = get_write_ptr(cb_v);
        for (uint32_t d = 0; d < d_tiles; ++d) {
            noc_async_read_page(b_base + d, s_kb, lkb + (d << 11));
            noc_async_read_page(b_base + d, s_vb, lvb + (d << 11));
        }
        uint32_t l_msk = get_write_ptr(cb_mask);
        uint16_t* mp = reinterpret_cast<uint16_t*>(l_msk);
        for (uint32_t r = 0u; r < 32u; ++r) {
            for (uint32_t c = 0u; c < 32u; ++c) {
                uint32_t ok = (r < k_len && c < k_len && (!causal || c <= r)) ? 1u : 0u;
                mp[tile_elem_off(r, c)] = ok ? 0x0000u : 0xC61Cu;
            }
        }
        noc_async_read_barrier();
        cb_push_back(cb_k, d_tiles);
        cb_push_back(cb_v, d_tiles);
        cb_push_back(cb_mask, 1);
    } else if constexpr (DS_MODE == 2u) {
        constexpr auto s_ctrl_args = TensorAccessorArgs<(DS_MODE - 2u) + 1u>();
        constexpr auto s_src_args = TensorAccessorArgs<s_ctrl_args.next_compile_time_args_offset()>();
        constexpr auto s_dst_args = TensorAccessorArgs<s_src_args.next_compile_time_args_offset()>();

        uint32_t ctrl_addr = get_arg_val<uint32_t>(0);
        uint32_t src_addr = get_arg_val<uint32_t>(1);
        uint32_t dst_addr = get_arg_val<uint32_t>(2);
        uint32_t tap_idx = get_arg_val<uint32_t>(3);
        uint32_t n_taps = get_arg_val<uint32_t>(4);
        uint32_t n_tiles = get_arg_val<uint32_t>(5);
        uint32_t ring_tiles = get_arg_val<uint32_t>(6);
        uint32_t start_td = get_arg_val<uint32_t>(7);
        uint32_t num_td = get_arg_val<uint32_t>(8);
        uint32_t use_prev_path = get_arg_val<uint32_t>(9);
        uint32_t src_mt = get_arg_val<uint32_t>(10);

        const auto s_ctrl = TensorAccessor(s_ctrl_args, ctrl_addr);
        const auto s_src = TensorAccessor(s_src_args, src_addr);
        const auto s_dst = TensorAccessor(s_dst_args, dst_addr);

        constexpr tt::CBIndex cb_ctrl = tt::CBIndex::c_0;
        constexpr tt::CBIndex cb_tile = tt::CBIndex::c_1;

        uint32_t l1_ctrl = get_write_ptr(cb_ctrl);
        uint32_t l1_tile = get_write_ptr(cb_tile);

        noc_async_read_page(0, s_ctrl, l1_ctrl);
        noc_async_read_barrier();
        const BhCtrlHeaderLocal* hdr = reinterpret_cast<const BhCtrlHeaderLocal*>(l1_ctrl);
        uint32_t count = use_prev_path ? hdr->n_acc_prev : hdr->m_tokens;
        if (count == 0u) {
            return;
        }
        uint32_t ring_cap = ring_tiles << 5;
        uint32_t pos0 = hdr->kv_len;
        uint32_t t0 = (tap_idx == 0xFFFFFFFFu) ? 0u : tap_idx;
        uint32_t t1 = (tap_idx == 0xFFFFFFFFu) ? n_taps : (tap_idx + 1u);
        uint32_t src_tap_stride = src_mt * n_tiles;
        uint32_t dst_tap_stride = ring_tiles * n_tiles;
        uint32_t end_td = start_td + num_td;

        for (uint32_t ti = t0; ti < t1; ++ti) {
            uint32_t src_t_base = (tap_idx == 0xFFFFFFFFu) ? (ti * src_tap_stride) : 0u;
            uint32_t dst_t_base = ti * dst_tap_stride;
            for (uint32_t td = start_td; td < end_td && td < n_tiles; ++td) {
                uint32_t cached_stm = 0xFFFFFFFFu;
                for (uint32_t step = 0; step < count; ++step) {
                    uint32_t src_tok = use_prev_path ? (static_cast<uint32_t>(hdr->prev_path[step]) & 31u) : step;
                    uint32_t s_tm = src_tok >> 5;
                    uint32_t s_r = src_tok & 31u;
                    if (s_tm != cached_stm) {
                        cached_stm = s_tm;
                        noc_async_read_page(src_t_base + s_tm * n_tiles + td, s_src, l1_tile);
                        noc_async_read_barrier();
                    }
                    uint32_t abs_s = pos0 + step;
                    uint32_t slot = (ring_cap > 0u) ? (abs_s % ring_cap) : abs_s;
                    uint32_t d_blk = slot >> 5;
                    uint32_t d_r = slot & 31u;
                    uint32_t d_page = dst_t_base + d_blk * n_tiles + td;
                    uint32_t s_off0 = l1_tile + face_row_byte_off(s_r, 0u);
                    uint32_t s_off1 = l1_tile + face_row_byte_off(s_r, 1u);
                    noc_async_write(s_off0, s_dst.get_noc_addr(d_page, face_row_byte_off(d_r, 0u)), 32u);
                    noc_async_write(s_off1, s_dst.get_noc_addr(d_page, face_row_byte_off(d_r, 1u)), 32u);
                }
                noc_async_write_barrier();
            }
        }
    } else if constexpr (DS_MODE == 3u) {
        constexpr auto s_ctrl_args = TensorAccessorArgs<(DS_MODE - 3u) + 1u>();
        constexpr auto s_x_args = TensorAccessorArgs<s_ctrl_args.next_compile_time_args_offset()>();
        constexpr auto s_rope_args = TensorAccessorArgs<s_x_args.next_compile_time_args_offset()>();

        uint32_t ctrl_addr = get_arg_val<uint32_t>(0);
        uint32_t x_addr = get_arg_val<uint32_t>(1);
        uint32_t rope_addr = get_arg_val<uint32_t>(2);
        uint32_t h = get_arg_val<uint32_t>(3);
        uint32_t use_prev_path = get_arg_val<uint32_t>(4);
        uint32_t max_ctx = get_arg_val<uint32_t>(5);

        const auto s_ctrl = TensorAccessor(s_ctrl_args, ctrl_addr);
        const auto s_x = TensorAccessor(s_x_args, x_addr);
        const auto s_rope = TensorAccessor(s_rope_args, rope_addr);

        constexpr tt::CBIndex cb_x = tt::CBIndex::c_0;
        constexpr tt::CBIndex cb_cs = tt::CBIndex::c_1;
        constexpr tt::CBIndex cb_ctrl = tt::CBIndex::c_2;
        constexpr tt::CBIndex cb_rcache = tt::CBIndex::c_3;

        uint32_t l1_ctrl = get_write_ptr(cb_ctrl);
        uint32_t l1_rc = get_write_ptr(cb_rcache);
        noc_async_read_page(0u, s_ctrl, l1_ctrl);

        cb_reserve_back(cb_x, 4);
        uint32_t lx = get_write_ptr(cb_x);
        uint32_t x_base = h * 4u;
        for (uint32_t d = 0u; d < 4u; ++d) {
            noc_async_read_page(x_base + d, s_x, lx + (d << 11));
        }
        noc_async_read_barrier();
        cb_push_back(cb_x, 4);

        const BhCtrlHeaderLocal* hdr = reinterpret_cast<const BhCtrlHeaderLocal*>(l1_ctrl);
        uint32_t count = use_prev_path ? hdr->n_acc_prev : hdr->m_tokens;
        if (count > 32u) {
            count = 32u;
        }
        uint32_t pos0 = hdr->pos0;

        cb_reserve_back(cb_cs, 4);
        uint32_t lcs = get_write_ptr(cb_cs);
        fill_tile_bf16(lcs + 0u, 0x3F80u);
        zero_tile(lcs + 2048u);
        fill_tile_bf16(lcs + 4096u, 0x3F80u);
        zero_tile(lcs + 6144u);

        uint32_t cached_pt = 0xFFFFFFFFu;
        for (uint32_t step = 0u; step < count; ++step) {
            uint32_t dst_r = use_prev_path ? (static_cast<uint32_t>(hdr->prev_path[step]) & 31u) : step;
            uint32_t pos = pos0 + step;
            if (max_ctx > 0u && pos >= max_ctx) {
                pos = max_ctx - 1u;
            }
            uint32_t pt = pos >> 5;
            uint32_t pr = pos & 31u;
            if (pt != cached_pt) {
                cached_pt = pt;
                for (uint32_t j = 0u; j < 4u; ++j) {
                    noc_async_read_page(pt * 4u + j, s_rope, l1_rc + (j << 11));
                }
                noc_async_read_barrier();
            }
            for (uint32_t j = 0u; j < 4u; ++j) {
                copy_tile_row(
                    reinterpret_cast<const uint16_t*>(l1_rc + (j << 11)),
                    pr,
                    reinterpret_cast<uint16_t*>(lcs + (j << 11)),
                    dst_r);
            }
        }
        cb_push_back(cb_cs, 4);
    } else if constexpr (DS_MODE == 4u) {
        constexpr auto s_src_args = TensorAccessorArgs<(DS_MODE - 4u) + 1u>();
        constexpr auto s_dst_args = TensorAccessorArgs<s_src_args.next_compile_time_args_offset()>();
        uint32_t src_addr = get_arg_val<uint32_t>(0);
        uint32_t dst_addr = get_arg_val<uint32_t>(1);
        uint32_t start_td = get_arg_val<uint32_t>(2);
        uint32_t num_td = get_arg_val<uint32_t>(3);
        const auto s_src = TensorAccessor(s_src_args, src_addr);
        const auto s_dst = TensorAccessor(s_dst_args, dst_addr);
        uint32_t l1_tmp = get_write_ptr(tt::CBIndex::c_0);
        uint32_t end_td = start_td + num_td;
        for (uint32_t td = start_td; td < end_td; ++td) {
            noc_async_read_page(td, s_src, l1_tmp);
            noc_async_read_barrier();
            noc_async_write_page(td, s_dst, l1_tmp);
            noc_async_write_barrier();
        }
    } else if constexpr (DS_MODE == 5u) {
        constexpr auto s_ctrl_args = TensorAccessorArgs<(DS_MODE - 5u) + 1u>();
        constexpr auto s_src_args = TensorAccessorArgs<s_ctrl_args.next_compile_time_args_offset()>();
        constexpr auto s_dst_args = TensorAccessorArgs<s_src_args.next_compile_time_args_offset()>();
        uint32_t ctrl_addr = get_arg_val<uint32_t>(0);
        uint32_t src_addr = get_arg_val<uint32_t>(1);
        uint32_t dst_addr = get_arg_val<uint32_t>(2);
        uint32_t start_td = get_arg_val<uint32_t>(3);
        uint32_t num_td = get_arg_val<uint32_t>(4);
        uint32_t n_tiles = get_arg_val<uint32_t>(5);
        const auto s_ctrl = TensorAccessor(s_ctrl_args, ctrl_addr);
        const auto s_src = TensorAccessor(s_src_args, src_addr);
        const auto s_dst = TensorAccessor(s_dst_args, dst_addr);
        uint32_t l1_ctrl = get_write_ptr(tt::CBIndex::c_0);
        uint32_t l1_src = get_write_ptr(tt::CBIndex::c_1);
        uint32_t l1_dst = get_write_ptr(tt::CBIndex::c_2);
        noc_async_read_page(0u, s_ctrl, l1_ctrl);
        noc_async_read_barrier();
        const BhCtrlHeaderLocal* hdr = reinterpret_cast<const BhCtrlHeaderLocal*>(l1_ctrl);
        uint32_t last_idx = (hdr->m_tokens > 0u) ? (hdr->m_tokens - 1u) : 0u;
        uint32_t tm = last_idx >> 5;
        uint32_t lr = last_idx & 31u;
        zero_tile(l1_dst);
        uint32_t end_td = start_td + num_td;
        for (uint32_t td = start_td; td < end_td; ++td) {
            noc_async_read_page(tm * n_tiles + td, s_src, l1_src);
            noc_async_read_barrier();
            copy_tile_row(reinterpret_cast<const uint16_t*>(l1_src), lr, reinterpret_cast<uint16_t*>(l1_dst), 0u);
            noc_async_write_page(td, s_dst, l1_dst);
            noc_async_write_barrier();
        }
    } else if constexpr (DS_MODE == 6u) {
        constexpr auto s_ctrl_args = TensorAccessorArgs<(DS_MODE - 6u) + 1u>();
        constexpr auto s_ring_args = TensorAccessorArgs<s_ctrl_args.next_compile_time_args_offset()>();
        constexpr auto s_dst_args = TensorAccessorArgs<s_ring_args.next_compile_time_args_offset()>();
        uint32_t ctrl_addr = get_arg_val<uint32_t>(0);
        uint32_t ring_addr = get_arg_val<uint32_t>(1);
        uint32_t dst_addr = get_arg_val<uint32_t>(2);
        uint32_t tap_idx = get_arg_val<uint32_t>(3);
        uint32_t ring_tiles = get_arg_val<uint32_t>(4);
        uint32_t n_tiles = get_arg_val<uint32_t>(5);
        uint32_t start_td = get_arg_val<uint32_t>(6);
        uint32_t num_td = get_arg_val<uint32_t>(7);
        const auto s_ctrl = TensorAccessor(s_ctrl_args, ctrl_addr);
        const auto s_ring = TensorAccessor(s_ring_args, ring_addr);
        const auto s_dst = TensorAccessor(s_dst_args, dst_addr);
        uint32_t l1_ctrl = get_write_ptr(tt::CBIndex::c_0);
        uint32_t l1_tmp = get_write_ptr(tt::CBIndex::c_1);
        noc_async_read_page(0u, s_ctrl, l1_ctrl);
        noc_async_read_barrier();
        const BhCtrlHeaderLocal* hdr = reinterpret_cast<const BhCtrlHeaderLocal*>(l1_ctrl);
        uint32_t slot_blk = (hdr->pos0 >> 5) % ring_tiles;
        uint32_t base_page = (tap_idx * ring_tiles + slot_blk) * n_tiles;
        uint32_t end_td = start_td + num_td;
        for (uint32_t td = start_td; td < end_td; ++td) {
            noc_async_read_page(base_page + td, s_ring, l1_tmp);
            noc_async_read_barrier();
            noc_async_write_page(td, s_dst, l1_tmp);
            noc_async_write_barrier();
        }
    }
}

void kernel_main() {
    constexpr uint32_t ds_mode = get_compile_time_arg_val(0);
    run_ds_reader<ds_mode>();
}
