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

static inline float bf16_to_f32(uint16_t b) {
    uint32_t u = static_cast<uint32_t>(b) << 16;
    float f;
    __builtin_memcpy(&f, &u, 4);
    return f;
}

static inline uint16_t f32_to_bf16(float f) {
    uint32_t u;
    __builtin_memcpy(&u, &f, 4);
    uint32_t lsb = (u >> 16) & 1u;
    u += 0x7FFFu + lsb;
    return static_cast<uint16_t>(u >> 16);
}

static inline float fast_exp_f32(float x) {
    if (x < -87.0f) {
        return 0.0f;
    }
    if (x > 88.0f) {
        x = 88.0f;
    }
    float z = x * 1.4426950408889634f;
    int32_t n = static_cast<int32_t>(z);
    if (z < 0.0f && static_cast<float>(n) != z) {
        --n;
    }
    float f = x - static_cast<float>(n) * 0.6931471805599453f;
    float p = 1.0f + f * (1.0f + f * (0.5f + f * (0.16666667f + f * (0.041666668f + f * 0.008333334f))));
    uint32_t su = static_cast<uint32_t>(n + 127) << 23;
    float sc;
    __builtin_memcpy(&sc, &su, 4);
    return p * sc;
}

static inline float fast_log_f32(float x) {
    if (x <= 0.0f) {
        return -87.0f;
    }
    uint32_t u;
    __builtin_memcpy(&u, &x, 4);
    int32_t e = static_cast<int32_t>((u >> 23) & 0xFFu) - 127;
    uint32_t mu = (u & 0x007FFFFFu) | 0x3F800000u;
    float m;
    __builtin_memcpy(&m, &mu, 4);
    if (m > 1.41421356f) {
        m *= 0.5f;
        ++e;
    }
    float t = (m - 1.0f) / (m + 1.0f);
    float t2 = t * t;
    float lnm = 2.0f * t * (1.0f + t2 * (0.33333333f + t2 * (0.2f + t2 * 0.14285714f)));
    return lnm + static_cast<float>(e) * 0.6931471805599453f;
}

static inline float fast_softplus_f32(float x) {
    if (x > 20.0f) {
        return x;
    }
    if (x < -20.0f) {
        return fast_exp_f32(x);
    }
    return fast_log_f32(1.0f + fast_exp_f32(x));
}

static inline float fast_sigmoid_f32(float x) {
    return 1.0f / (1.0f + fast_exp_f32(-x));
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

static inline void pack_row_to_row0(const uint16_t* src, uint32_t src_r, uint16_t* dst) {
    zero_tile(reinterpret_cast<uint32_t>(dst));
    copy_tile_row(src, src_r, dst, 0u);
}

static inline void pack_row_to_col0(const uint16_t* src, uint32_t src_r, uint16_t* dst) {
    zero_tile(reinterpret_cast<uint32_t>(dst));
    for (uint32_t c = 0; c < 32u; ++c) {
        dst[tile_elem_off(c, 0u)] = src[tile_elem_off(src_r, c)];
    }
}

static inline void copy_row0_to_col0(const uint16_t* src, uint16_t* dst) {
    zero_tile(reinterpret_cast<uint32_t>(dst));
    for (uint32_t c = 0; c < 32u; ++c) {
        dst[tile_elem_off(c, 0u)] = src[tile_elem_off(0u, c)];
    }
}

static inline void copy_col0_to_row0(const uint16_t* src, uint16_t* dst) {
    zero_tile(reinterpret_cast<uint32_t>(dst));
    for (uint32_t r = 0; r < 32u; ++r) {
        dst[tile_elem_off(0u, r)] = src[tile_elem_off(r, 0u)];
    }
}

static inline void push_wy_static_masks(tt::CBIndex cb_masks, uint32_t n_masks = 8u) {
    cb_reserve_back(cb_masks, n_masks);
    uint32_t base = get_write_ptr(cb_masks);
    for (uint32_t m = 0u; m < n_masks; ++m) {
        zero_tile(base + (m << 11));
    }
    uint16_t* id_t = reinterpret_cast<uint16_t*>(base);
    for (uint32_t i = 0u; i < 32u; ++i) {
        id_t[tile_elem_off(i, i)] = 0x3F80u;
    }
    const uint32_t szs[5] = {1u, 2u, 4u, 8u, 16u};
    for (uint32_t k = 0u; k < 5u; ++k) {
        uint32_t sz = szs[k];
        uint16_t* mt = reinterpret_cast<uint16_t*>(base + ((k + 1u) << 11));
        for (uint32_t b0 = 0u; b0 < 32u; b0 += 2u * sz) {
            for (uint32_t r = b0 + sz; r < b0 + 2u * sz; ++r) {
                for (uint32_t c = b0; c < b0 + sz; ++c) {
                    mt[tile_elem_off(r, c)] = 0x3F80u;
                }
            }
        }
    }
    uint16_t* tril = reinterpret_cast<uint16_t*>(base + (6u << 11));
    uint16_t* stril = reinterpret_cast<uint16_t*>(base + (7u << 11));
    for (uint32_t r = 0u; r < 32u; ++r) {
        tril[tile_elem_off(r, r)] = 0x3F80u;
        for (uint32_t c = 0u; c < r; ++c) {
            uint32_t off = tile_elem_off(r, c);
            tril[off] = 0x3F80u;
            stril[off] = 0x3F80u;
        }
    }
    if (n_masks >= 10u) {
        uint16_t* last_row = reinterpret_cast<uint16_t*>(base + (8u << 11));
        uint16_t* col0_bc = reinterpret_cast<uint16_t*>(base + (9u << 11));
        for (uint32_t i = 0u; i < 32u; ++i) {
            last_row[tile_elem_off(i, 31u)] = 0x3F80u;
            col0_bc[tile_elem_off(0u, i)] = 0x3F80u;
        }
    }
    cb_push_back(cb_masks, n_masks);
}

static inline void fill_row_bf16(uint16_t* tile, uint32_t r, uint16_t val) {
    uint32_t v32 = (static_cast<uint32_t>(val) << 16) | val;
    uint32_t df = (r >> 4) << 1;
    uint32_t dr = r & 15u;
    uint32_t* d0 = reinterpret_cast<uint32_t*>(tile + (df << 8) + (dr << 4));
    uint32_t* d1 = reinterpret_cast<uint32_t*>(tile + ((df + 1u) << 8) + (dr << 4));
    for (uint32_t c = 0u; c < 8u; ++c) {
        d0[c] = v32;
        d1[c] = v32;
    }
}

static inline void build_wy_chunk_scalars(
    const float* g_log,
    const float* bet,
    uint32_t valid_rows,
    uint32_t l_scal,
    uint32_t l_gam
) {
    float G[32];
    float acc = 0.0f;
    for (uint32_t i = 0u; i < 32u; ++i) {
        acc += g_log[i];
        G[i] = acc;
    }
    float G_last = G[31];
    float eg_last = fast_exp_f32(G_last);
    uint16_t eg_last_bf16 = f32_to_bf16(eg_last);
    uint16_t g_last_bf16 = f32_to_bf16(G_last);

    for (uint32_t k = 0u; k < 4u; ++k) {
        zero_tile(l_scal + (k << 11));
    }
    uint16_t* t_bet = reinterpret_cast<uint16_t*>(l_scal + (0u << 11));
    uint16_t* t_eg = reinterpret_cast<uint16_t*>(l_scal + (1u << 11));
    uint16_t* t_beg = reinterpret_cast<uint16_t*>(l_scal + (2u << 11));
    uint16_t* t_egdec = reinterpret_cast<uint16_t*>(l_scal + (3u << 11));
    uint16_t* g_col = reinterpret_cast<uint16_t*>(l_gam);
    for (uint32_t i = 0u; i < 32u; ++i) {
        uint32_t off = tile_elem_off(i, 0u);
        if (i < valid_rows) {
            float eg = fast_exp_f32(G[i]);
            float b = bet[i];
            t_bet[off] = f32_to_bf16(b);
            t_eg[off] = f32_to_bf16(eg);
            t_beg[off] = f32_to_bf16(b * eg);
            t_egdec[off] = f32_to_bf16(fast_exp_f32(G_last - G[i]));
            fill_row_bf16(g_col, i, f32_to_bf16(G[i]));
        } else {
            t_bet[off] = 0x0000u;
            t_eg[off] = eg_last_bf16;
            t_beg[off] = 0x0000u;
            t_egdec[off] = 0x3F80u;
            fill_row_bf16(g_col, i, g_last_bf16);
        }
    }
    fill_tile_bf16(l_scal + (4u << 11), eg_last_bf16);
}

template <uint32_t STAGE, uint32_t TREE_MODE>
static inline void run_gdn_reader() {
    if constexpr (STAGE == 0u) {
        constexpr uint32_t conv_tiles = 256u;
        constexpr auto s_ctrl_args = TensorAccessorArgs<(STAGE - 0u) + 2u>();
        constexpr auto s_raw_args = TensorAccessorArgs<s_ctrl_args.next_compile_time_args_offset()>();
        constexpr auto s_cw_args = TensorAccessorArgs<s_raw_args.next_compile_time_args_offset()>();
        constexpr auto s_cs_args = TensorAccessorArgs<s_cw_args.next_compile_time_args_offset()>();

        uint32_t ctrl_addr = get_arg_val<uint32_t>(0);
        uint32_t raw_addr = get_arg_val<uint32_t>(1);
        uint32_t cw_addr = get_arg_val<uint32_t>(2);
        uint32_t cs_addr = get_arg_val<uint32_t>(3);
        uint32_t start_td = get_arg_val<uint32_t>(4);
        uint32_t num_td = get_arg_val<uint32_t>(5);
        uint32_t mt_rt = get_arg_val<uint32_t>(6);

        const auto s_ctrl = TensorAccessor(s_ctrl_args, ctrl_addr);
        const auto s_raw = TensorAccessor(s_raw_args, raw_addr);
        const auto s_cw = TensorAccessor(s_cw_args, cw_addr);
        const auto s_cs = TensorAccessor(s_cs_args, cs_addr);

        constexpr tt::CBIndex cb_tap = tt::CBIndex::c_0;
        constexpr tt::CBIndex cb_cw = tt::CBIndex::c_1;
        constexpr tt::CBIndex cb_ctrl = tt::CBIndex::c_2;
        constexpr tt::CBIndex cb_state = tt::CBIndex::c_3;
        constexpr tt::CBIndex cb_prev = tt::CBIndex::c_4;
        constexpr tt::CBIndex cb_cur = tt::CBIndex::c_5;
        constexpr tt::CBIndex cb_state_out = tt::CBIndex::c_6;
        constexpr tt::CBIndex cb_shift = tt::CBIndex::c_7;

        uint32_t l1_ctrl = get_write_ptr(cb_ctrl);
        uint32_t l1_state = get_write_ptr(cb_state);
        uint32_t l1_prev = get_write_ptr(cb_prev);
        uint32_t l1_cur = get_write_ptr(cb_cur);
        uint32_t l1_state_out = get_write_ptr(cb_state_out);

        if constexpr (TREE_MODE == 1u) {
            noc_async_read(s_ctrl.get_noc_addr(0u), l1_ctrl, 64u);
        } else {
            noc_async_read_page(0, s_ctrl, l1_ctrl);
        }
        noc_async_read_barrier();
        const BhCtrlHeaderLocal* hdr = reinterpret_cast<const BhCtrlHeaderLocal*>(l1_ctrl);
        uint32_t m_tokens = hdr->m_tokens;
        uint32_t is_tree = hdr->is_tree;
        uint32_t max_tok = mt_rt << 5;
        if (m_tokens > max_tok) {
            m_tokens = max_tok;
        }
        if (is_tree && m_tokens > 32u) {
            m_tokens = 32u;
        }

        if constexpr (TREE_MODE == 1u) {
            cb_reserve_back(cb_shift, 7);
            uint32_t l_sh = get_write_ptr(cb_shift);
            for (uint32_t m = 0u; m < 7u; ++m) {
                zero_tile(l_sh + (m << 11));
            }
            uint16_t* s0 = reinterpret_cast<uint16_t*>(l_sh + (0u << 11));
            uint16_t* s1 = reinterpret_cast<uint16_t*>(l_sh + (1u << 11));
            uint16_t* s2 = reinterpret_cast<uint16_t*>(l_sh + (2u << 11));
            uint16_t* t0 = reinterpret_cast<uint16_t*>(l_sh + (3u << 11));
            uint16_t* t1 = reinterpret_cast<uint16_t*>(l_sh + (4u << 11));
            uint16_t* t2 = reinterpret_cast<uint16_t*>(l_sh + (5u << 11));
            uint16_t* id = reinterpret_cast<uint16_t*>(l_sh + (6u << 11));
            for (uint32_t r = 0u; r < 32u; ++r) {
                id[tile_elem_off(r, r)] = 0x3F80u;
                if (r >= 3u) s0[tile_elem_off(r, r - 3u)] = 0x3F80u;
                if (r >= 2u) s1[tile_elem_off(r, r - 2u)] = 0x3F80u;
                if (r >= 1u) s2[tile_elem_off(r, r - 1u)] = 0x3F80u;
            }
            t0[tile_elem_off(0u, 29u)] = 0x3F80u;
            t0[tile_elem_off(1u, 30u)] = 0x3F80u;
            t0[tile_elem_off(2u, 31u)] = 0x3F80u;
            t1[tile_elem_off(0u, 30u)] = 0x3F80u;
            t1[tile_elem_off(1u, 31u)] = 0x3F80u;
            t2[tile_elem_off(0u, 31u)] = 0x3F80u;
            cb_push_back(cb_shift, 7);

            uint32_t end_td = start_td + num_td;
            uint32_t ring_pos = 0u;
            for (uint32_t td = start_td; td < end_td; ++td) {
                noc_async_read_page(td, s_cs, l1_state);
                cb_reserve_back(cb_cw, 4);
                uint32_t l_cw = get_write_ptr(cb_cw);
                for (uint32_t tap = 0u; tap < 4u; ++tap) {
                    noc_async_read_page(tap * conv_tiles + td, s_cw, l_cw + (tap << 11));
                }
                noc_async_read_barrier();
                cb_push_back(cb_cw, 4);

                cb_reserve_back(cb_prev, 1);
                uint32_t l_p0 = get_write_ptr(cb_prev);
                zero_tile(l_p0);
                const uint16_t* sp = reinterpret_cast<const uint16_t*>(l1_state);
                uint16_t* p0 = reinterpret_cast<uint16_t*>(l_p0);
                copy_tile_row(sp, 0u, p0, 29u);
                copy_tile_row(sp, 1u, p0, 30u);
                copy_tile_row(sp, 2u, p0, 31u);
                cb_push_back(cb_prev, 1);

                zero_tile(l1_state_out);
                uint16_t* so = reinterpret_cast<uint16_t*>(l1_state_out);
                uint32_t tm = 0u;
                while (tm < mt_rt) {
                    uint32_t rem = mt_rt - tm;
                    uint32_t contig = 8u - ring_pos;
                    uint32_t cur_n = (rem < 4u) ? rem : 4u;
                    if (cur_n > contig) {
                        cur_n = contig;
                    }
                    cb_reserve_back(cb_tap, cur_n);
                    uint32_t l_dst = get_write_ptr(cb_tap);
                    for (uint32_t i = 0u; i < cur_n; ++i) {
                        noc_async_read_page((tm + i) * conv_tiles + td, s_raw, l_dst + (i << 11));
                    }
                    noc_async_read_barrier();
                    for (uint32_t tap = 0u; tap < 3u; ++tap) {
                        int32_t st = static_cast<int32_t>(m_tokens) - 3 + static_cast<int32_t>(tap);
                        if (st < 0) {
                            if (tm == 0u) {
                                copy_tile_row(sp, static_cast<uint32_t>(st + 3), so, tap);
                            }
                        } else {
                            uint32_t stm = static_cast<uint32_t>(st) >> 5;
                            if (stm >= tm && stm < tm + cur_n) {
                                const uint16_t* src_t = reinterpret_cast<const uint16_t*>(l_dst + ((stm - tm) << 11));
                                copy_tile_row(src_t, static_cast<uint32_t>(st) & 31u, so, tap);
                            }
                        }
                    }
                    cb_push_back(cb_tap, cur_n);
                    ring_pos = (ring_pos + cur_n) & 7u;
                    tm += cur_n;
                }
                noc_async_write_page(td, s_cs, l1_state_out);
                noc_async_writes_flushed();
            }
            noc_async_write_barrier();
            return;
        }

        uint32_t end_td = start_td + num_td;
        for (uint32_t td = start_td; td < end_td; ++td) {
            noc_async_read_page(td, s_cs, l1_state);
            cb_reserve_back(cb_cw, 4);
            uint32_t l_cw = get_write_ptr(cb_cw);
            for (uint32_t tap = 0; tap < 4u; ++tap) {
                noc_async_read_page(tap * conv_tiles + td, s_cw, l_cw + (tap << 11));
            }
            for (uint32_t tm = 0u; tm < mt_rt; ++tm) {
                noc_async_read_page(tm * conv_tiles + td, s_raw, l1_cur + (tm << 11));
            }
            noc_async_read_barrier();
            cb_push_back(cb_cw, 4);

            const uint16_t* sp = reinterpret_cast<const uint16_t*>(l1_state);
            for (uint32_t tm = 0u; tm < mt_rt; ++tm) {
                const uint16_t* cp = reinterpret_cast<const uint16_t*>(l1_cur + (tm << 11));
                const uint16_t* pp = (tm > 0u) ? reinterpret_cast<const uint16_t*>(l1_cur + ((tm - 1u) << 11)) : sp;
                cb_reserve_back(cb_tap, 4);
                uint32_t l_tap = get_write_ptr(cb_tap);
                if (!is_tree && ((tm + 1u) << 5) <= m_tokens) {
                    const uint32_t* c32 = reinterpret_cast<const uint32_t*>(cp);
                    uint32_t* d3 = reinterpret_cast<uint32_t*>(l_tap + (3u << 11));
                    for (uint32_t i = 0u; i < 512u; ++i) {
                        d3[i] = c32[i];
                    }
                    uint16_t* dp0 = reinterpret_cast<uint16_t*>(l_tap);
                    uint16_t* dp1 = reinterpret_cast<uint16_t*>(l_tap + (1u << 11));
                    uint16_t* dp2 = reinterpret_cast<uint16_t*>(l_tap + (2u << 11));
                    uint32_t pr0 = (tm == 0u) ? 0u : 29u;
                    uint32_t pr1 = (tm == 0u) ? 1u : 30u;
                    uint32_t pr2 = (tm == 0u) ? 2u : 31u;
                    copy_tile_row(pp, pr0, dp0, 0u);
                    copy_tile_row(pp, pr1, dp0, 1u);
                    copy_tile_row(pp, pr2, dp0, 2u);
                    copy_tile_row(pp, pr1, dp1, 0u);
                    copy_tile_row(pp, pr2, dp1, 1u);
                    copy_tile_row(cp, 0u, dp1, 2u);
                    copy_tile_row(pp, pr2, dp2, 0u);
                    copy_tile_row(cp, 0u, dp2, 1u);
                    copy_tile_row(cp, 1u, dp2, 2u);
                    for (uint32_t r = 3u; r < 32u; ++r) {
                        copy_tile_row(cp, r - 3u, dp0, r);
                        copy_tile_row(cp, r - 2u, dp1, r);
                        copy_tile_row(cp, r - 1u, dp2, r);
                    }
                } else {
                    for (uint32_t r = 0u; r < 32u; ++r) {
                        uint32_t t = (tm << 5) + r;
                        if (t >= m_tokens) {
                            for (uint32_t tap = 0u; tap < 4u; ++tap) {
                                zero_tile_row(reinterpret_cast<uint16_t*>(l_tap + (tap << 11)), r);
                            }
                            continue;
                        }
                        if (is_tree) {
                            int32_t nodes[4];
                            int32_t cur_nid = static_cast<int32_t>(t);
                            for (uint32_t back = 0u; back < 4u; ++back) {
                                nodes[3u - back] = cur_nid;
                                cur_nid = (cur_nid >= 0) ? hdr->parent[cur_nid] : (cur_nid - 1);
                            }
                            for (uint32_t tap = 0u; tap < 4u; ++tap) {
                                uint16_t* dp = reinterpret_cast<uint16_t*>(l_tap + (tap << 11));
                                int32_t nid = nodes[tap];
                                if (nid >= 0) {
                                    copy_tile_row(cp, static_cast<uint32_t>(nid), dp, r);
                                } else {
                                    int32_t hs = 3 + nid;
                                    if (hs >= 0 && hs < 3) {
                                        copy_tile_row(sp, static_cast<uint32_t>(hs), dp, r);
                                    } else {
                                        zero_tile_row(dp, r);
                                    }
                                }
                            }
                        } else {
                            for (uint32_t tap = 0u; tap < 4u; ++tap) {
                                uint16_t* dp = reinterpret_cast<uint16_t*>(l_tap + (tap << 11));
                                int32_t st = static_cast<int32_t>(t) - 3 + static_cast<int32_t>(tap);
                                if (st < 0) {
                                    copy_tile_row(sp, static_cast<uint32_t>(st + 3), dp, r);
                                } else if (static_cast<uint32_t>(st) < (tm << 5)) {
                                    copy_tile_row(pp, static_cast<uint32_t>(st) & 31u, dp, r);
                                } else {
                                    copy_tile_row(cp, static_cast<uint32_t>(st) & 31u, dp, r);
                                }
                            }
                        }
                    }
                }
                cb_push_back(cb_tap, 4);

                if (!is_tree && tm + 1u == mt_rt) {
                    zero_tile(l1_state_out);
                    uint16_t* so = reinterpret_cast<uint16_t*>(l1_state_out);
                    for (uint32_t tap = 0u; tap < 3u; ++tap) {
                        int32_t st = static_cast<int32_t>(m_tokens) - 3 + static_cast<int32_t>(tap);
                        if (st < 0) {
                            copy_tile_row(sp, static_cast<uint32_t>(st + 3), so, tap);
                        } else if (static_cast<uint32_t>(st) < (tm << 5)) {
                            copy_tile_row(pp, static_cast<uint32_t>(st) & 31u, so, tap);
                        } else {
                            copy_tile_row(cp, static_cast<uint32_t>(st) & 31u, so, tap);
                        }
                    }
                    noc_async_write_page(td, s_cs, l1_state_out);
                    noc_async_write_barrier();
                }
            }
        }
    } else if constexpr (STAGE == 1u) {
        constexpr auto s_ctrl_args = TensorAccessorArgs<(STAGE - 1u) + (TREE_MODE - TREE_MODE) + 2u>();
        constexpr auto s_qkv_args = TensorAccessorArgs<s_ctrl_args.next_compile_time_args_offset()>();
        constexpr auto s_z_args = TensorAccessorArgs<s_qkv_args.next_compile_time_args_offset()>();
        constexpr auto s_a_args = TensorAccessorArgs<s_z_args.next_compile_time_args_offset()>();
        constexpr auto s_b_args = TensorAccessorArgs<s_a_args.next_compile_time_args_offset()>();
        constexpr auto s_sa_args = TensorAccessorArgs<s_b_args.next_compile_time_args_offset()>();
        constexpr auto s_sdt_args = TensorAccessorArgs<s_sa_args.next_compile_time_args_offset()>();
        constexpr auto s_sn_args = TensorAccessorArgs<s_sdt_args.next_compile_time_args_offset()>();
        constexpr auto s_ss_args = TensorAccessorArgs<s_sn_args.next_compile_time_args_offset()>();
        constexpr auto s_ts_args = TensorAccessorArgs<s_ss_args.next_compile_time_args_offset()>();

        uint32_t ctrl_addr = get_arg_val<uint32_t>(0);
        uint32_t qkv_addr = get_arg_val<uint32_t>(1);
        uint32_t z_addr = get_arg_val<uint32_t>(2);
        uint32_t a_addr = get_arg_val<uint32_t>(3);
        uint32_t b_addr = get_arg_val<uint32_t>(4);
        uint32_t sa_addr = get_arg_val<uint32_t>(5);
        uint32_t sdt_addr = get_arg_val<uint32_t>(6);
        uint32_t sn_addr = get_arg_val<uint32_t>(7);
        uint32_t ss_addr = get_arg_val<uint32_t>(8);
        uint32_t ts_addr = get_arg_val<uint32_t>(9);
        uint32_t vh = get_arg_val<uint32_t>(10);
        uint32_t m_tokens_rt = get_arg_val<uint32_t>(11);

        const auto s_ctrl = TensorAccessor(s_ctrl_args, ctrl_addr);
        const auto s_qkv = TensorAccessor(s_qkv_args, qkv_addr);
        const auto s_z = TensorAccessor(s_z_args, z_addr);
        const auto s_a = TensorAccessor(s_a_args, a_addr);
        const auto s_b = TensorAccessor(s_b_args, b_addr);
        const auto s_sa = TensorAccessor(s_sa_args, sa_addr);
        const auto s_sdt = TensorAccessor(s_sdt_args, sdt_addr);
        const auto s_sn = TensorAccessor(s_sn_args, sn_addr);
        const auto s_ss = TensorAccessor(s_ss_args, ss_addr);
        const auto s_ts = TensorAccessor(s_ts_args, ts_addr);

        uint32_t kh = vh & 15u;
        uint32_t h_base = vh * 16u;

        if constexpr (TREE_MODE != 1u) {
            constexpr tt::CBIndex cb_s_in = tt::CBIndex::c_0;
            constexpr tt::CBIndex cb_qk_raw = tt::CBIndex::c_1;
            constexpr tt::CBIndex cb_ab_raw = tt::CBIndex::c_2;
            constexpr tt::CBIndex cb_vz_raw = tt::CBIndex::c_3;
            constexpr tt::CBIndex cb_sn = tt::CBIndex::c_6;
            constexpr tt::CBIndex cb_ones = tt::CBIndex::c_7;
            constexpr tt::CBIndex cb_inv_d = tt::CBIndex::c_8;
            constexpr tt::CBIndex cb_masks = tt::CBIndex::c_9;
            constexpr tt::CBIndex cb_ctrl = tt::CBIndex::c_11;
            constexpr tt::CBIndex cb_cache = tt::CBIndex::c_12;

            uint32_t l1_ctrl = get_write_ptr(cb_ctrl);
            uint32_t l1_cache = get_write_ptr(cb_cache);
            uint32_t l1_a_blk = l1_cache;
            uint32_t l1_b_blk = l1_cache + (1u << 11);

            noc_async_read(s_ctrl.get_noc_addr(0u), l1_ctrl, 64u);
            noc_async_read_barrier();
            const BhCtrlHeaderLocal* hdr = reinterpret_cast<const BhCtrlHeaderLocal*>(l1_ctrl);
            uint32_t m_valid = hdr->m_tokens;
            if (m_valid > m_tokens_rt) {
                m_valid = m_tokens_rt;
            }

            cb_reserve_back(cb_ones, 1);
            fill_tile_bf16(get_write_ptr(cb_ones), 0x3F80u);
            cb_push_back(cb_ones, 1);
            cb_reserve_back(cb_inv_d, 1);
            fill_tile_bf16(get_write_ptr(cb_inv_d), 0x3C00u);
            cb_push_back(cb_inv_d, 1);

            cb_reserve_back(cb_sn, 4);
            uint32_t l_sn = get_write_ptr(cb_sn);
            for (uint32_t d = 0u; d < 4u; ++d) {
                noc_async_read_page(d, s_sn, l_sn + (d << 11));
            }
            noc_async_read_barrier();
            cb_push_back(cb_sn, 4);

            push_wy_static_masks(cb_masks, 10u);

            for (uint32_t b0 = 0u; b0 < 16u; b0 += 4u) {
                cb_reserve_back(cb_s_in, 4);
                uint32_t l_si = get_write_ptr(cb_s_in);
                for (uint32_t j = 0u; j < 4u; ++j) {
                    noc_async_read_page(h_base + b0 + j, s_ss, l_si + (j << 11));
                }
                noc_async_read_barrier();
                cb_push_back(cb_s_in, 4);
            }

            uint32_t tm_cnt = (m_tokens_rt + 31u) >> 5;
            for (uint32_t tm = 0u; tm < tm_cnt; ++tm) {
                uint32_t t_start = tm << 5;
                uint32_t qkv_base = tm * 256u;
                uint32_t z_base = tm * 128u;

                cb_reserve_back(cb_qk_raw, 4);
                uint32_t lq = get_write_ptr(cb_qk_raw);
                noc_async_read_page(tm, s_a, l1_a_blk);
                noc_async_read_page(tm, s_b, l1_b_blk);
                for (uint32_t d = 0u; d < 4u; ++d) {
                    noc_async_read_page(qkv_base + kh * 4u + d, s_qkv, lq + (d << 11));
                }
                noc_async_read_barrier();
                cb_push_back(cb_qk_raw, 4);

                cb_reserve_back(cb_vz_raw, 4);
                uint32_t lv = get_write_ptr(cb_vz_raw);
                for (uint32_t d = 0u; d < 4u; ++d) {
                    noc_async_read_page(qkv_base + 128u + vh * 4u + d, s_qkv, lv + (d << 11));
                }
                noc_async_read_barrier();
                cb_push_back(cb_vz_raw, 4);

                uint32_t valid_rows = (m_valid > t_start) ? ((m_valid - t_start > 32u) ? 32u : (m_valid - t_start)) : 0u;
                cb_reserve_back(cb_ab_raw, 2);
                uint32_t l_abr = get_write_ptr(cb_ab_raw);
                zero_tile(l_abr);
                zero_tile(l_abr + 2048u);
                const uint16_t* ap = reinterpret_cast<const uint16_t*>(l1_a_blk);
                const uint16_t* bp = reinterpret_cast<const uint16_t*>(l1_b_blk);
                uint16_t* dst_g = reinterpret_cast<uint16_t*>(l_abr);
                uint16_t* dst_b = reinterpret_cast<uint16_t*>(l_abr + 2048u);
                for (uint32_t r = 0u; r < valid_rows; ++r) {
                    uint32_t src_off = tile_elem_off(r, vh);
                    uint32_t dst_off = tile_elem_off(r, 0u);
                    dst_g[dst_off] = ap[src_off];
                    dst_b[dst_off] = bp[src_off];
                }
                cb_push_back(cb_ab_raw, 2);

                cb_reserve_back(cb_qk_raw, 4);
                uint32_t lk = get_write_ptr(cb_qk_raw);
                for (uint32_t d = 0u; d < 4u; ++d) {
                    noc_async_read_page(qkv_base + 64u + kh * 4u + d, s_qkv, lk + (d << 11));
                }
                noc_async_read_barrier();
                cb_push_back(cb_qk_raw, 4);

                cb_reserve_back(cb_vz_raw, 4);
                uint32_t lz = get_write_ptr(cb_vz_raw);
                for (uint32_t d = 0u; d < 4u; ++d) {
                    noc_async_read_page(z_base + vh * 4u + d, s_z, lz + (d << 11));
                }
                noc_async_read_barrier();
                cb_push_back(cb_vz_raw, 4);
            }
            return;
        }

        constexpr tt::CBIndex cb_s_in = tt::CBIndex::c_0;
        constexpr tt::CBIndex cb_qk_row = tt::CBIndex::c_1;
        constexpr tt::CBIndex cb_v_col = tt::CBIndex::c_3;
        constexpr tt::CBIndex cb_z_row = tt::CBIndex::c_4;
        constexpr tt::CBIndex cb_gb = tt::CBIndex::c_5;
        constexpr tt::CBIndex cb_sn = tt::CBIndex::c_6;
        constexpr tt::CBIndex cb_ones = tt::CBIndex::c_7;
        constexpr tt::CBIndex cb_inv_d = tt::CBIndex::c_8;
        constexpr tt::CBIndex cb_q_col = tt::CBIndex::c_9;
        constexpr tt::CBIndex cb_k_col = tt::CBIndex::c_10;
        constexpr tt::CBIndex cb_ctrl = tt::CBIndex::c_11;
        constexpr tt::CBIndex cb_cache = tt::CBIndex::c_12;
        constexpr tt::CBIndex cb_s_prev = tt::CBIndex::c_13;
        constexpr tt::CBIndex cb_fb = tt::CBIndex::c_17;
        constexpr tt::CBIndex cb_ack = tt::CBIndex::c_19;

        uint32_t l1_ctrl = get_write_ptr(cb_ctrl);
        uint32_t l1_cache = get_write_ptr(cb_cache);
        uint32_t l1_a_blk = l1_cache;
        uint32_t l1_b_blk = l1_cache + (1u << 11);
        uint32_t l1_tmp4 = l1_cache + (2u << 11);

        noc_async_read_page(0, s_ctrl, l1_ctrl);
        noc_async_read_page(0, s_sa, l1_tmp4);
        noc_async_read_page(0, s_sdt, l1_tmp4 + 2048u);
        noc_async_read_barrier();
        const BhCtrlHeaderLocal* hdr = reinterpret_cast<const BhCtrlHeaderLocal*>(l1_ctrl);
        uint32_t m_valid = hdr->m_tokens;
        if (m_valid > m_tokens_rt) {
            m_valid = m_tokens_rt;
        }
        float ssm_a_vh = bf16_to_f32(reinterpret_cast<const uint16_t*>(l1_tmp4)[tile_elem_off(0u, vh)]);
        float ssm_dt_vh = bf16_to_f32(reinterpret_cast<const uint16_t*>(l1_tmp4 + 2048u)[tile_elem_off(0u, vh)]);

        cb_reserve_back(cb_ones, 1);
        fill_tile_bf16(get_write_ptr(cb_ones), 0x3F80u);
        cb_push_back(cb_ones, 1);
        cb_reserve_back(cb_inv_d, 1);
        fill_tile_bf16(get_write_ptr(cb_inv_d), 0x3C00u);
        cb_push_back(cb_inv_d, 1);

        cb_reserve_back(cb_sn, 4);
        uint32_t l_sn = get_write_ptr(cb_sn);
        for (uint32_t d = 0; d < 4u; ++d) {
            noc_async_read_page(d, s_sn, l_sn + (d << 11));
        }
        noc_async_read_barrier();
        cb_push_back(cb_sn, 4);

        uint32_t cached_tm = 0xFFFFFFFFu;
        for (uint32_t t = 0; t < m_tokens_rt; ++t) {
            uint32_t tm = t >> 5;
            uint32_t r = t & 31u;
            uint32_t qkv_base = tm * 256u;
            uint32_t z_base = tm * 128u;
            if (tm != cached_tm) {
                cached_tm = tm;
                noc_async_read_page(tm, s_a, l1_a_blk);
                noc_async_read_page(tm, s_b, l1_b_blk);
                noc_async_read_barrier();
            }

            for (uint32_t d = 0; d < 4u; ++d) {
                noc_async_read_page(qkv_base + kh * 4u + d, s_qkv, l1_tmp4 + (d << 11));
            }
            noc_async_read_barrier();
            cb_reserve_back(cb_qk_row, 4);
            uint32_t l_qr = get_write_ptr(cb_qk_row);
            for (uint32_t d = 0; d < 4u; ++d) {
                pack_row_to_row0(
                    reinterpret_cast<const uint16_t*>(l1_tmp4 + (d << 11)),
                    r,
                    reinterpret_cast<uint16_t*>(l_qr + (d << 11)));
            }
            cb_push_back(cb_qk_row, 4);

            cb_wait_front(cb_fb, 4);
            cb_reserve_back(cb_q_col, 4);
            uint32_t l_qfb = get_read_ptr(cb_fb);
            uint32_t l_qc = get_write_ptr(cb_q_col);
            for (uint32_t d = 0; d < 4u; ++d) {
                copy_row0_to_col0(
                    reinterpret_cast<const uint16_t*>(l_qfb + (d << 11)),
                    reinterpret_cast<uint16_t*>(l_qc + (d << 11)));
            }
            cb_pop_front(cb_fb, 4);
            cb_push_back(cb_q_col, 4);

            for (uint32_t d = 0; d < 4u; ++d) {
                noc_async_read_page(qkv_base + 64u + kh * 4u + d, s_qkv, l1_tmp4 + (d << 11));
            }
            noc_async_read_barrier();
            cb_reserve_back(cb_qk_row, 4);
            uint32_t l_kr = get_write_ptr(cb_qk_row);
            for (uint32_t d = 0; d < 4u; ++d) {
                pack_row_to_row0(
                    reinterpret_cast<const uint16_t*>(l1_tmp4 + (d << 11)),
                    r,
                    reinterpret_cast<uint16_t*>(l_kr + (d << 11)));
            }
            cb_push_back(cb_qk_row, 4);

            cb_wait_front(cb_fb, 4);
            cb_reserve_back(cb_k_col, 4);
            uint32_t l_kfb = get_read_ptr(cb_fb);
            uint32_t l_kc = get_write_ptr(cb_k_col);
            for (uint32_t d = 0; d < 4u; ++d) {
                copy_row0_to_col0(
                    reinterpret_cast<const uint16_t*>(l_kfb + (d << 11)),
                    reinterpret_cast<uint16_t*>(l_kc + (d << 11)));
            }
            cb_pop_front(cb_fb, 4);
            cb_push_back(cb_k_col, 4);

            for (uint32_t d = 0; d < 4u; ++d) {
                noc_async_read_page(qkv_base + 128u + vh * 4u + d, s_qkv, l1_tmp4 + (d << 11));
            }
            noc_async_read_barrier();
            cb_reserve_back(cb_v_col, 4);
            uint32_t l_vc = get_write_ptr(cb_v_col);
            for (uint32_t d = 0; d < 4u; ++d) {
                pack_row_to_col0(
                    reinterpret_cast<const uint16_t*>(l1_tmp4 + (d << 11)),
                    r,
                    reinterpret_cast<uint16_t*>(l_vc + (d << 11)));
            }
            cb_push_back(cb_v_col, 4);

            for (uint32_t d = 0; d < 4u; ++d) {
                noc_async_read_page(z_base + vh * 4u + d, s_z, l1_tmp4 + (d << 11));
            }
            noc_async_read_barrier();
            cb_reserve_back(cb_z_row, 4);
            uint32_t l_zr = get_write_ptr(cb_z_row);
            for (uint32_t d = 0; d < 4u; ++d) {
                pack_row_to_row0(
                    reinterpret_cast<const uint16_t*>(l1_tmp4 + (d << 11)),
                    r,
                    reinterpret_cast<uint16_t*>(l_zr + (d << 11)));
            }
            cb_push_back(cb_z_row, 4);

            uint16_t g_bf16 = 0x3F80u;
            uint16_t bet_bf16 = 0x0000u;
            if (t < m_valid) {
                float a_val = bf16_to_f32(reinterpret_cast<const uint16_t*>(l1_a_blk)[tile_elem_off(r, vh)]);
                float b_val = bf16_to_f32(reinterpret_cast<const uint16_t*>(l1_b_blk)[tile_elem_off(r, vh)]);
                float g = fast_exp_f32(ssm_a_vh * fast_softplus_f32(a_val + ssm_dt_vh));
                float bet = fast_sigmoid_f32(b_val);
                g_bf16 = f32_to_bf16(g);
                bet_bf16 = f32_to_bf16(bet);
            }
            cb_reserve_back(cb_gb, 2);
            uint32_t l_gb = get_write_ptr(cb_gb);
            fill_tile_bf16(l_gb, g_bf16);
            fill_tile_bf16(l_gb + 2048u, bet_bf16);
            cb_push_back(cb_gb, 2);

            if (t > 0u) {
                cb_wait_front(cb_ack, 1);
                cb_pop_front(cb_ack, 1);
                cb_wait_front(cb_s_prev, 16);
            }
            int32_t par = (t < m_valid) ? hdr->parent[t] : static_cast<int32_t>(t) - 1;
            if (t == 0u || par < 0) {
                for (uint32_t i = 0; i < 16u; ++i) {
                    cb_reserve_back(cb_s_in, 1);
                    noc_async_read_page(h_base + i, s_ss, get_write_ptr(cb_s_in));
                    noc_async_read_barrier();
                    cb_push_back(cb_s_in, 1);
                }
            } else if (static_cast<uint32_t>(par) == t - 1u) {
                uint32_t l_sprev = get_read_ptr(cb_s_prev);
                for (uint32_t i = 0; i < 16u; ++i) {
                    cb_reserve_back(cb_s_in, 1);
                    const uint32_t* s32 = reinterpret_cast<const uint32_t*>(l_sprev + (i << 11));
                    uint32_t* d32 = reinterpret_cast<uint32_t*>(get_write_ptr(cb_s_in));
                    for (uint32_t k = 0; k < 512u; ++k) {
                        d32[k] = s32[k];
                    }
                    cb_push_back(cb_s_in, 1);
                }
            } else {
                uint32_t ts_base = (static_cast<uint32_t>(par) * 32u + vh) * 16u;
                for (uint32_t i = 0; i < 16u; ++i) {
                    cb_reserve_back(cb_s_in, 1);
                    noc_async_read_page(ts_base + i, s_ts, get_write_ptr(cb_s_in));
                    noc_async_read_barrier();
                    cb_push_back(cb_s_in, 1);
                }
            }
            if (t > 0u) {
                cb_pop_front(cb_s_prev, 16);
            }

            cb_wait_front(cb_fb, 4);
            cb_reserve_back(cb_qk_row, 4);
            uint32_t l_yfb = get_read_ptr(cb_fb);
            uint32_t l_yr = get_write_ptr(cb_qk_row);
            for (uint32_t d = 0; d < 4u; ++d) {
                copy_col0_to_row0(
                    reinterpret_cast<const uint16_t*>(l_yfb + (d << 11)),
                    reinterpret_cast<uint16_t*>(l_yr + (d << 11)));
            }
            cb_pop_front(cb_fb, 4);
            cb_push_back(cb_qk_row, 4);
        }

        if (m_tokens_rt > 0u) {
            cb_wait_front(cb_ack, 1);
            cb_pop_front(cb_ack, 1);
            cb_wait_front(cb_s_prev, 16);
            cb_pop_front(cb_s_prev, 16);
        }
    } else if constexpr (STAGE == 2u) {
        constexpr uint32_t conv_tiles = 256u;
        constexpr auto s_ctrl_args = TensorAccessorArgs<(STAGE - 2u) + 1u>();
        constexpr auto s_raw_args = TensorAccessorArgs<s_ctrl_args.next_compile_time_args_offset()>();
        constexpr auto s_qkv_args = TensorAccessorArgs<s_raw_args.next_compile_time_args_offset()>();
        constexpr auto s_a_args = TensorAccessorArgs<s_qkv_args.next_compile_time_args_offset()>();
        constexpr auto s_b_args = TensorAccessorArgs<s_a_args.next_compile_time_args_offset()>();
        constexpr auto s_sa_args = TensorAccessorArgs<s_b_args.next_compile_time_args_offset()>();
        constexpr auto s_sdt_args = TensorAccessorArgs<s_sa_args.next_compile_time_args_offset()>();
        constexpr auto s_cs_args = TensorAccessorArgs<s_sdt_args.next_compile_time_args_offset()>();
        constexpr auto s_ss_args = TensorAccessorArgs<s_cs_args.next_compile_time_args_offset()>();

        uint32_t ctrl_addr = get_arg_val<uint32_t>(0);
        uint32_t raw_addr = get_arg_val<uint32_t>(1);
        uint32_t qkv_addr = get_arg_val<uint32_t>(2);
        uint32_t a_addr = get_arg_val<uint32_t>(3);
        uint32_t b_addr = get_arg_val<uint32_t>(4);
        uint32_t sa_addr = get_arg_val<uint32_t>(5);
        uint32_t sdt_addr = get_arg_val<uint32_t>(6);
        uint32_t cs_addr = get_arg_val<uint32_t>(7);
        uint32_t ss_addr = get_arg_val<uint32_t>(8);
        uint32_t vh = get_arg_val<uint32_t>(9);
        uint32_t start_td = get_arg_val<uint32_t>(10);
        uint32_t num_td = get_arg_val<uint32_t>(11);

        const auto s_ctrl = TensorAccessor(s_ctrl_args, ctrl_addr);
        const auto s_raw = TensorAccessor(s_raw_args, raw_addr);
        const auto s_qkv = TensorAccessor(s_qkv_args, qkv_addr);
        const auto s_a = TensorAccessor(s_a_args, a_addr);
        const auto s_b = TensorAccessor(s_b_args, b_addr);
        const auto s_sa = TensorAccessor(s_sa_args, sa_addr);
        const auto s_sdt = TensorAccessor(s_sdt_args, sdt_addr);
        const auto s_cs = TensorAccessor(s_cs_args, cs_addr);
        const auto s_ss = TensorAccessor(s_ss_args, ss_addr);

        uint32_t kh = vh & 15u;
        uint32_t h_base = vh * 16u;

        constexpr tt::CBIndex cb_s_in = tt::CBIndex::c_0;
        constexpr tt::CBIndex cb_k_raw = tt::CBIndex::c_2;
        constexpr tt::CBIndex cb_v_raw = tt::CBIndex::c_3;
        constexpr tt::CBIndex cb_scal = tt::CBIndex::c_5;
        constexpr tt::CBIndex cb_ones = tt::CBIndex::c_7;
        constexpr tt::CBIndex cb_masks = tt::CBIndex::c_9;
        constexpr tt::CBIndex cb_gam = tt::CBIndex::c_10;
        constexpr tt::CBIndex cb_ctrl = tt::CBIndex::c_11;
        constexpr tt::CBIndex cb_cache = tt::CBIndex::c_12;

        uint32_t l1_ctrl = get_write_ptr(cb_ctrl);
        uint32_t l1_cache = get_write_ptr(cb_cache);
        uint32_t l1_a_blk = l1_cache;
        uint32_t l1_b_blk = l1_cache + (1u << 11);
        uint32_t l1_tmp4 = l1_cache + (2u << 11);
        uint32_t l1_cs_old = l1_tmp4;
        uint32_t l1_raw_tile = l1_tmp4 + (1u << 11);
        uint32_t l1_cs_new = l1_tmp4 + (2u << 11);

        noc_async_read_page(0, s_ctrl, l1_ctrl);
        noc_async_read_page(0, s_sa, l1_tmp4);
        noc_async_read_page(0, s_sdt, l1_tmp4 + 2048u);
        noc_async_read_page(0, s_a, l1_a_blk);
        noc_async_read_page(0, s_b, l1_b_blk);
        noc_async_read_barrier();

        float ssm_a_vh = bf16_to_f32(reinterpret_cast<const uint16_t*>(l1_tmp4)[tile_elem_off(0u, vh)]);
        float ssm_dt_vh = bf16_to_f32(reinterpret_cast<const uint16_t*>(l1_tmp4 + 2048u)[tile_elem_off(0u, vh)]);

        const BhCtrlHeaderLocal* hdr = reinterpret_cast<const BhCtrlHeaderLocal*>(l1_ctrl);
        uint32_t n_acc = hdr->n_acc_prev;
        if (n_acc > 32u) {
            n_acc = 32u;
        }

        if (n_acc > 0u) {
            uint32_t end_td = start_td + num_td;
            for (uint32_t td = start_td; td < end_td && td < conv_tiles; ++td) {
                noc_async_read_page(td, s_cs, l1_cs_old);
                noc_async_read_page(td, s_raw, l1_raw_tile);
                noc_async_read_barrier();
                zero_tile(l1_cs_new);
                const uint16_t* sp = reinterpret_cast<const uint16_t*>(l1_cs_old);
                const uint16_t* rp = reinterpret_cast<const uint16_t*>(l1_raw_tile);
                uint16_t* dp = reinterpret_cast<uint16_t*>(l1_cs_new);
                for (uint32_t tap = 0; tap < 3u; ++tap) {
                    int32_t idx = static_cast<int32_t>(n_acc) - 3 + static_cast<int32_t>(tap);
                    if (idx < 0) {
                        copy_tile_row(sp, static_cast<uint32_t>(idx + 3), dp, tap);
                    } else {
                        copy_tile_row(rp, static_cast<uint32_t>(hdr->prev_path[idx]) & 31u, dp, tap);
                    }
                }
                noc_async_write_page(td, s_cs, l1_cs_new);
                noc_async_write_barrier();
            }
        }

        cb_reserve_back(cb_ones, 1);
        fill_tile_bf16(get_write_ptr(cb_ones), 0x3F80u);
        cb_push_back(cb_ones, 1);
        push_wy_static_masks(cb_masks);

        for (uint32_t b0 = 0u; b0 < 16u; b0 += 4u) {
            cb_reserve_back(cb_s_in, 4);
            uint32_t l_si = get_write_ptr(cb_s_in);
            for (uint32_t j = 0u; j < 4u; ++j) {
                noc_async_read_page(h_base + b0 + j, s_ss, l_si + (j << 11));
            }
            noc_async_read_barrier();
            cb_push_back(cb_s_in, 4);
        }

        bool is_identity_path = true;
        for (uint32_t s = 0u; s < n_acc; ++s) {
            if (static_cast<uint32_t>(hdr->prev_path[s]) != s) {
                is_identity_path = false;
                break;
            }
        }

        cb_reserve_back(cb_k_raw, 4);
        cb_reserve_back(cb_v_raw, 4);
        uint32_t lk = get_write_ptr(cb_k_raw);
        uint32_t lv = get_write_ptr(cb_v_raw);
        if (is_identity_path) {
            for (uint32_t d = 0u; d < 4u; ++d) {
                noc_async_read_page(64u + kh * 4u + d, s_qkv, lk + (d << 11));
                noc_async_read_page(128u + vh * 4u + d, s_qkv, lv + (d << 11));
            }
            noc_async_read_barrier();
        } else {
            for (uint32_t d = 0u; d < 4u; ++d) {
                noc_async_read_page(64u + kh * 4u + d, s_qkv, l1_tmp4 + (d << 11));
            }
            noc_async_read_barrier();
            for (uint32_t d = 0u; d < 4u; ++d) {
                zero_tile(lk + (d << 11));
                const uint16_t* src = reinterpret_cast<const uint16_t*>(l1_tmp4 + (d << 11));
                uint16_t* dst = reinterpret_cast<uint16_t*>(lk + (d << 11));
                for (uint32_t s = 0u; s < n_acc; ++s) {
                    copy_tile_row(src, static_cast<uint32_t>(hdr->prev_path[s]) & 31u, dst, s);
                }
            }
            for (uint32_t d = 0u; d < 4u; ++d) {
                noc_async_read_page(128u + vh * 4u + d, s_qkv, l1_tmp4 + (d << 11));
            }
            noc_async_read_barrier();
            for (uint32_t d = 0u; d < 4u; ++d) {
                zero_tile(lv + (d << 11));
                const uint16_t* src = reinterpret_cast<const uint16_t*>(l1_tmp4 + (d << 11));
                uint16_t* dst = reinterpret_cast<uint16_t*>(lv + (d << 11));
                for (uint32_t s = 0u; s < n_acc; ++s) {
                    copy_tile_row(src, static_cast<uint32_t>(hdr->prev_path[s]) & 31u, dst, s);
                }
            }
        }
        cb_push_back(cb_k_raw, 4);
        cb_push_back(cb_v_raw, 4);

        float g_log[32];
        float bet[32];
        const uint16_t* ap = reinterpret_cast<const uint16_t*>(l1_a_blk);
        const uint16_t* bp = reinterpret_cast<const uint16_t*>(l1_b_blk);
        for (uint32_t s = 0u; s < 32u; ++s) {
            if (s < n_acc) {
                uint32_t t = static_cast<uint32_t>(hdr->prev_path[s]) & 31u;
                float a_val = bf16_to_f32(ap[tile_elem_off(t, vh)]);
                float b_val = bf16_to_f32(bp[tile_elem_off(t, vh)]);
                g_log[s] = ssm_a_vh * fast_softplus_f32(a_val + ssm_dt_vh);
                bet[s] = fast_sigmoid_f32(b_val);
            } else {
                g_log[s] = 0.0f;
                bet[s] = 0.0f;
            }
        }
        cb_reserve_back(cb_scal, 5);
        cb_reserve_back(cb_gam, 1);
        build_wy_chunk_scalars(g_log, bet, n_acc, get_write_ptr(cb_scal), get_write_ptr(cb_gam));
        cb_push_back(cb_scal, 5);
        cb_push_back(cb_gam, 1);
    } else if constexpr (STAGE == 3u) {
        constexpr auto s_a_args = TensorAccessorArgs<(STAGE - 3u) + 1u>();
        constexpr auto s_b_args = TensorAccessorArgs<s_a_args.next_compile_time_args_offset()>();
        constexpr auto s_sa_args = TensorAccessorArgs<s_b_args.next_compile_time_args_offset()>();
        constexpr auto s_sdt_args = TensorAccessorArgs<s_sa_args.next_compile_time_args_offset()>();
        uint32_t a_addr = get_arg_val<uint32_t>(0);
        uint32_t b_addr = get_arg_val<uint32_t>(1);
        uint32_t sa_addr = get_arg_val<uint32_t>(2);
        uint32_t sdt_addr = get_arg_val<uint32_t>(3);
        uint32_t tm = get_arg_val<uint32_t>(4);
        const auto s_a = TensorAccessor(s_a_args, a_addr);
        const auto s_b = TensorAccessor(s_b_args, b_addr);
        const auto s_sa = TensorAccessor(s_sa_args, sa_addr);
        const auto s_sdt = TensorAccessor(s_sdt_args, sdt_addr);
        constexpr tt::CBIndex cb_a = tt::CBIndex::c_0;
        constexpr tt::CBIndex cb_b = tt::CBIndex::c_1;
        constexpr tt::CBIndex cb_sa = tt::CBIndex::c_2;
        constexpr tt::CBIndex cb_sdt = tt::CBIndex::c_3;
        cb_reserve_back(cb_a, 1);
        cb_reserve_back(cb_b, 1);
        cb_reserve_back(cb_sa, 1);
        cb_reserve_back(cb_sdt, 1);
        noc_async_read_page(tm, s_a, get_write_ptr(cb_a));
        noc_async_read_page(tm, s_b, get_write_ptr(cb_b));
        noc_async_read_page(0u, s_sa, get_write_ptr(cb_sa));
        noc_async_read_page(0u, s_sdt, get_write_ptr(cb_sdt));
        noc_async_read_barrier();
        cb_push_back(cb_a, 1);
        cb_push_back(cb_b, 1);
        cb_push_back(cb_sa, 1);
        cb_push_back(cb_sdt, 1);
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
    constexpr uint32_t tree_mode = opt_ct_arg<((stage == 0u || stage == 1u) ? 1u : 0u), 1u>();
    run_gdn_reader<stage, tree_mode>();
}
