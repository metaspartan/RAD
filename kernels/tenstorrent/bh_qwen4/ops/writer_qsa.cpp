#include <cstdint>
#include "api/dataflow/dataflow_api.h"
#include "../bh_qwen4_layout.hpp"

static inline void qsa_w_fence(uint32_t addr) {
    const uint32_t v = *reinterpret_cast<const volatile uint32_t*>(addr);
    asm volatile("addi zero, %0, 0" :: "r"(v) : "memory");
}

static inline void qsa_copy_bfp8_row(const uint8_t* s8, uint32_t sr, uint8_t* d8, uint32_t dr) {
    uint32_t sf0 = (sr >> 4) << 1;
    uint32_t sr16 = sr & 15u;
    uint32_t df0 = (dr >> 4) << 1;
    uint32_t dr16 = dr & 15u;
    d8[(df0 << 4) + dr16] = s8[(sf0 << 4) + sr16];
    d8[((df0 + 1u) << 4) + dr16] = s8[((sf0 + 1u) << 4) + sr16];
    const uint32_t* s32 = reinterpret_cast<const uint32_t*>(s8);
    uint32_t* d32 = reinterpret_cast<uint32_t*>(d8);
    uint32_t s_off0 = 16u + (sf0 << 6) + (sr16 << 2);
    uint32_t s_off1 = s_off0 + 64u;
    uint32_t d_off0 = 16u + (df0 << 6) + (dr16 << 2);
    uint32_t d_off1 = d_off0 + 64u;
    d32[d_off0 + 0u] = s32[s_off0 + 0u];
    d32[d_off0 + 1u] = s32[s_off0 + 1u];
    d32[d_off0 + 2u] = s32[s_off0 + 2u];
    d32[d_off0 + 3u] = s32[s_off0 + 3u];
    d32[d_off1 + 0u] = s32[s_off1 + 0u];
    d32[d_off1 + 1u] = s32[s_off1 + 1u];
    d32[d_off1 + 2u] = s32[s_off1 + 2u];
    d32[d_off1 + 3u] = s32[s_off1 + 3u];
}

static inline uint64_t qsa_w_idx_noc_addr(const uint32_t* kvpt, uint32_t idx_blk, uint32_t d) {
    uint32_t slab_id = idx_blk >> 5;
    uint32_t local_blk = idx_blk & 31u;
    uint32_t tile_id = (local_blk << 2) + d;
    uint32_t bank_id = tile_id & 7u;
    uint32_t off = (tile_id >> 3) * 1088u;
    return get_noc_addr_from_bank_id<true>(bank_id, kvpt[512u + slab_id] + off);
}

static inline uint64_t qsa_w_idx_noc_addr_base(uint32_t slab_base, uint32_t idx_blk, uint32_t d) {
    uint32_t local_blk = idx_blk & 31u;
    uint32_t tile_id = (local_blk << 2) + d;
    uint32_t bank_id = tile_id & 7u;
    uint32_t off = (tile_id >> 3) * 1088u;
    return get_noc_addr_from_bank_id<true>(bank_id, slab_base + off);
}

static inline void qsa_pack_bf16_16_to_bfp8(const uint16_t* src, uint8_t* exp_out, uint8_t* man_out) {
    uint32_t max_exp = 0u;
    for (uint32_t i = 0u; i < 16u; ++i) {
        uint32_t e = (static_cast<uint32_t>(src[i]) >> 7) & 0xFFu;
        if (e == 255u) {
            e = 254u;
        }
        if (e > max_exp) {
            max_exp = e;
        }
    }
    *exp_out = static_cast<uint8_t>(max_exp);
    if (max_exp == 0u) {
        uint32_t* m32 = reinterpret_cast<uint32_t*>(man_out);
        m32[0] = 0u;
        m32[1] = 0u;
        m32[2] = 0u;
        m32[3] = 0u;
        return;
    }
    for (uint32_t i = 0u; i < 16u; ++i) {
        uint32_t v = static_cast<uint32_t>(src[i]);
        uint32_t e = (v >> 7) & 0xFFu;
        if (e == 0u) {
            man_out[i] = 0u;
            continue;
        }
        if (e == 255u) {
            e = 254u;
        }
        uint32_t rsh = (max_exp - e) + 1u;
        if (rsh >= 9u) {
            man_out[i] = 0u;
            continue;
        }
        uint32_t sig = 0x80u | (v & 0x7Fu);
        uint32_t half = 1u << (rsh - 1u);
        uint32_t rem = sig & ((1u << rsh) - 1u);
        uint32_t mag = sig >> rsh;
        if (rem > half || (rem == half && (mag & 1u) != 0u)) {
            ++mag;
        }
        if (mag > 0x7Fu) {
            mag = 0x7Fu;
        }
        uint32_t sign = (v >> 8) & 0x80u;
        man_out[i] = (mag == 0u) ? 0u : static_cast<uint8_t>(sign | mag);
    }
}

static inline void qsa_pack_bf16_8x32_row_to_bfp8(const uint16_t* src8, uint32_t sr, uint8_t* dst32, uint32_t dr) {
    uint32_t df0 = (dr >> 4) << 1;
    uint32_t dr16 = dr & 15u;
    qsa_pack_bf16_16_to_bfp8(
        src8 + (sr << 4),
        dst32 + (df0 << 4) + dr16,
        dst32 + 64u + (df0 << 8) + (dr16 << 4)
    );
    qsa_pack_bf16_16_to_bfp8(
        src8 + 128u + (sr << 4),
        dst32 + ((df0 + 1u) << 4) + dr16,
        dst32 + 64u + ((df0 + 1u) << 8) + (dr16 << 4)
    );
}

template <uint32_t MODE>
static inline void run_qsa_writer() {
    if constexpr (MODE == 0u) {
        constexpr auto s_out_args = TensorAccessorArgs<(MODE - 0u) + 1u>();
        uint32_t out_addr = get_arg_val<uint32_t>(0);
        uint32_t tm_start = get_arg_val<uint32_t>(1);
        uint32_t tm_cnt = get_arg_val<uint32_t>(2);

        constexpr tt::CBIndex cb_out = tt::CBIndex::c_16;
        const uint32_t o_tb = get_tile_size(cb_out);
        const auto s_out = TensorAccessor(s_out_args, out_addr, o_tb);

        for (uint32_t tm = tm_start; tm < tm_start + tm_cnt; ++tm) {
            for (uint32_t ih = 0u; ih < 4u; ++ih) {
                cb_wait_front(cb_out, 4u);
                uint32_t l_o = get_read_ptr(cb_out);
                uint32_t base = tm * 16u + ih * 4u;
                for (uint32_t d = 0u; d < 4u; ++d) {
                    noc_async_write_page(base + d, s_out, l_o + d * o_tb);
                }
                noc_async_writes_flushed();
                cb_pop_front(cb_out, 4u);
            }
        }
        noc_async_write_barrier();
    } else if constexpr (MODE == 1u) {
        constexpr auto s_kvpt_args = TensorAccessorArgs<(MODE - 1u) + 1u>();
        uint32_t kvpt_addr = get_arg_val<uint32_t>(0);
        uint32_t gqa_li = get_arg_val<uint32_t>(1);
        uint32_t cid = get_arg_val<uint32_t>(2);
        uint32_t n_cores = get_arg_val<uint32_t>(3);
        uint32_t max_ctx = get_arg_val<uint32_t>(4);
        uint32_t mt_rt = get_arg_val<uint32_t>(5);
        constexpr auto s_ctrl_args = TensorAccessorArgs<s_kvpt_args.next_compile_time_args_offset()>();
        uint32_t ctrl_addr = get_arg_val<uint32_t>(6);

        const auto s_kvpt = TensorAccessor(s_kvpt_args, kvpt_addr);
        const auto s_ctrl = TensorAccessor(s_ctrl_args, ctrl_addr);

        constexpr tt::CBIndex cb_meta = tt::CBIndex::c_4;
        constexpr tt::CBIndex cb_rmw = tt::CBIndex::c_7;
        constexpr tt::CBIndex cb_kvpt = tt::CBIndex::c_11;
        constexpr tt::CBIndex cb_ctrl_w = tt::CBIndex::c_13;
        constexpr tt::CBIndex cb_out = tt::CBIndex::c_16;

        uint32_t l1_kvpt = get_write_ptr(cb_kvpt);
        uint32_t l1_ctrl = get_write_ptr(cb_ctrl_w);
        noc_async_read(s_ctrl.get_noc_addr(0u), l1_ctrl, 64u);
        noc_async_read_barrier();
        invalidate_l1_cache();
        const uint32_t* kvpt = reinterpret_cast<const uint32_t*>(l1_kvpt);
        const uint32_t* ch = reinterpret_cast<const uint32_t*>(l1_ctrl);
        uint32_t m_tokens = ch[0];
        if (m_tokens > (mt_rt << 5)) {
            m_tokens = mt_rt << 5;
        }
        uint32_t pos0 = ch[1];
        uint32_t end_pos = pos0 + m_tokens;
        uint32_t g_start = pos0 >> 2;
        uint32_t g_end = end_pos >> 2;
        uint32_t ib_start = (g_end > g_start) ? (g_start >> 5) : 0u;
        uint32_t ib_end_excl = (g_end > g_start) ? (((g_end - 1u) >> 5) + 1u) : 0u;
        uint32_t n_ib_total = (ib_end_excl > ib_start) ? (ib_end_excl - ib_start) : 0u;
        uint32_t my_n_ib = 0u;
        for (uint32_t k = cid; k < n_ib_total; k += n_cores) {
            ++my_n_ib;
        }
        if (my_n_ib > 0u) {
            noc_async_read_page(gqa_li, s_kvpt, l1_kvpt);
            noc_async_read_barrier();
            invalidate_l1_cache();
        }
        uint32_t max_idx_blks = max_ctx >> 7;
        uint32_t l1_rmw = get_write_ptr(cb_rmw);

        for (uint32_t it = 0u; it < my_n_ib; ++it) {
            cb_wait_front(cb_meta, 1u);
            invalidate_l1_cache();
            const volatile uint32_t* mp = reinterpret_cast<const volatile uint32_t*>(get_read_ptr(cb_meta));
            uint32_t ib = mp[0];
            uint32_t r0 = mp[1];
            uint32_t r1 = mp[2];
            cb_pop_front(cb_meta, 1u);

            uint32_t sib = (max_idx_blks > 0u) ? (ib % max_idx_blks) : ib;
            cb_wait_front(cb_out, 4u);
            uint32_t l_o = get_read_ptr(cb_out);

            if (r0 == 0u && r1 == 32u) {
                for (uint32_t d = 0u; d < 4u; ++d) {
                    noc_async_write(l_o + d * 1088u, qsa_w_idx_noc_addr(kvpt, sib, d), 1088u);
                }
                noc_async_writes_flushed();
            } else {
                for (uint32_t d = 0u; d < 4u; ++d) {
                    noc_async_read(qsa_w_idx_noc_addr(kvpt, sib, d), l1_rmw + d * 1088u, 1088u);
                }
                noc_async_read_barrier();
                invalidate_l1_cache();
                for (uint32_t d = 0u; d < 4u; ++d) {
                    const uint8_t* s8 = reinterpret_cast<const uint8_t*>(l_o + d * 1088u);
                    uint8_t* d8 = reinterpret_cast<uint8_t*>(l1_rmw + d * 1088u);
                    for (uint32_t r = r0; r < r1; ++r) {
                        qsa_copy_bfp8_row(s8, r, d8, r);
                    }
                }
                qsa_w_fence(l1_rmw + 4u * 1088u - 4u);
                for (uint32_t d = 0u; d < 4u; ++d) {
                    noc_async_write(l1_rmw + d * 1088u, qsa_w_idx_noc_addr(kvpt, sib, d), 1088u);
                }
                noc_async_write_barrier();
            }
            cb_pop_front(cb_out, 4u);
        }
        noc_async_write_barrier();
    } else if constexpr (MODE == 2u) {
        constexpr auto s_sel_args = TensorAccessorArgs<(MODE - 2u) + 1u>();
        uint32_t sel_addr = get_arg_val<uint32_t>(0);
        uint32_t tm_cnt = get_arg_val<uint32_t>(1);

        const auto s_sel = TensorAccessor(s_sel_args, sel_addr, 256u);

        constexpr tt::CBIndex cb_meta = tt::CBIndex::c_4;
        constexpr tt::CBIndex cb_sel_l1 = tt::CBIndex::c_5;
        constexpr tt::CBIndex cb_out = tt::CBIndex::c_16;

        uint32_t l1_sel = get_write_ptr(cb_sel_l1);
        uint16_t* sel_out = reinterpret_cast<uint16_t*>(l1_sel);

        constexpr uint32_t K_HEAP = 58u;
        uint16_t h_sc[K_HEAP];
        uint16_t h_blk[K_HEAP];

        for (uint32_t it = 0u; it < tm_cnt; ++it) {
            cb_wait_front(cb_meta, 1u);
            invalidate_l1_cache();
            const volatile uint32_t* mp = reinterpret_cast<const volatile uint32_t*>(get_read_ptr(cb_meta));
            uint32_t tm = mp[0];
            uint32_t n_avail = mp[1];
            uint32_t n_idx_blks = mp[2];
            cb_pop_front(cb_meta, 1u);

            if (n_idx_blks == 0u) {
                sel_out[0] = 0u;
                qsa_w_fence(l1_sel);
                noc_async_write_page(tm, s_sel, l1_sel);
                noc_async_write_barrier();
                continue;
            }

            uint32_t local_start = n_avail - 5u;
            uint32_t h_sz = 0u;

            for (uint32_t ib = 0u; ib < n_idx_blks; ++ib) {
                cb_wait_front(cb_out, 1u);
                invalidate_l1_cache();
                const uint16_t* tp = reinterpret_cast<const uint16_t*>(get_read_ptr(cb_out));
                uint16_t row0[32];
                for (uint32_t c = 0u; c < 16u; ++c) {
                    row0[c] = tp[c];
                    row0[16u + c] = tp[256u + c];
                }
                cb_pop_front(cb_out, 1u);

                for (uint32_t j = 0u; j < 4u; ++j) {
                    uint32_t blk = (ib << 2) + j;
                    if (blk == 0u || blk >= local_start) {
                        continue;
                    }
                    uint32_t gbase = j << 3;
                    uint16_t mx = 0u;
                    for (uint32_t g = 0u; g < 8u; ++g) {
                        uint16_t v = row0[gbase + g];
                        if ((v & 0x8000u) == 0u && v > mx) {
                            mx = v;
                        }
                    }
                    if (h_sz < K_HEAP) {
                        uint32_t pos = h_sz++;
                        while (pos > 0u) {
                            uint32_t par = (pos - 1u) >> 1;
                            if (h_sc[par] <= mx) {
                                break;
                            }
                            h_sc[pos] = h_sc[par];
                            h_blk[pos] = h_blk[par];
                            pos = par;
                        }
                        h_sc[pos] = mx;
                        h_blk[pos] = static_cast<uint16_t>(blk);
                    } else if (mx > h_sc[0]) {
                        uint32_t pos = 0u;
                        for (;;) {
                            uint32_t l = (pos << 1) + 1u;
                            if (l >= K_HEAP) {
                                break;
                            }
                            uint32_t r = l + 1u;
                            uint32_t sm = (r < K_HEAP && h_sc[r] < h_sc[l]) ? r : l;
                            if (mx <= h_sc[sm]) {
                                break;
                            }
                            h_sc[pos] = h_sc[sm];
                            h_blk[pos] = h_blk[sm];
                            pos = sm;
                        }
                        h_sc[pos] = mx;
                        h_blk[pos] = static_cast<uint16_t>(blk);
                    }
                }
            }

            uint16_t pick[64];
            uint32_t n_pick = 0u;
            pick[n_pick++] = 0u;
            for (uint32_t i = 0u; i < h_sz; ++i) {
                pick[n_pick++] = h_blk[i];
            }
            for (uint32_t b = local_start; b < n_avail; ++b) {
                pick[n_pick++] = static_cast<uint16_t>(b);
            }
            for (uint32_t i = 1u; i < n_pick; ++i) {
                uint16_t key = pick[i];
                uint32_t j = i;
                while (j > 0u && pick[j - 1u] > key) {
                    pick[j] = pick[j - 1u];
                    --j;
                }
                pick[j] = key;
            }
            sel_out[0] = static_cast<uint16_t>(n_pick);
            for (uint32_t i = 0u; i < n_pick; ++i) {
                sel_out[1u + i] = pick[i];
            }
            qsa_w_fence(l1_sel + 128u);
            noc_async_write_page(tm, s_sel, l1_sel);
            noc_async_write_barrier();
        }
    } else if constexpr (MODE == 3u) {
        constexpr auto s_kvpt_args = TensorAccessorArgs<(MODE - 3u) + 1u>();
        constexpr auto s_ctrl_args = TensorAccessorArgs<s_kvpt_args.next_compile_time_args_offset()>();

        const uint32_t kvpt_addr = get_common_arg_val<uint32_t>(0);
        const uint32_t gqa_li = get_common_arg_val<uint32_t>(1);
        const uint32_t max_ctx = get_common_arg_val<uint32_t>(2);
        const uint32_t ctrl_addr = get_common_arg_val<uint32_t>(3);

        const auto s_kvpt = TensorAccessor(s_kvpt_args, kvpt_addr);
        const auto s_ctrl = TensorAccessor(s_ctrl_args, ctrl_addr);

        constexpr tt::CBIndex cb_rmw = tt::CBIndex::c_7;
        constexpr tt::CBIndex cb_kvpt = tt::CBIndex::c_11;
        constexpr tt::CBIndex cb_ctrl_w = tt::CBIndex::c_13;
        constexpr tt::CBIndex cb_out = tt::CBIndex::c_16;

        const uint32_t l1_ctrl = get_write_ptr(cb_ctrl_w);
        const uint32_t l1_kvpt = get_write_ptr(cb_kvpt);
        const uint32_t l1_rmw = get_write_ptr(cb_rmw);

        noc_async_read_one_packet(s_ctrl.get_noc_addr(0u), l1_ctrl, 64u);
        noc_async_read_barrier();
        invalidate_l1_cache();

        const uint32_t* ch = reinterpret_cast<const uint32_t*>(l1_ctrl);
        uint32_t m_tokens = ch[0];
        if (m_tokens > 32u) {
            m_tokens = 32u;
        }
        const uint32_t pos0 = ch[1];
        const uint32_t end_pos = pos0 + m_tokens;
        const uint32_t g_start = pos0 >> 2;
        const uint32_t g_end = end_pos >> 2;
        if (g_end <= g_start) {
            return;
        }

        const uint32_t max_idx_blks = max_ctx >> 7;
        const uint64_t kvpt_page_noc = s_kvpt.get_noc_addr(gqa_li);

        auto load_slab_base = [&](uint32_t sib) -> uint32_t {
            uint32_t widx = 512u + (sib >> 5);
            uint32_t wbase = widx & ~15u;
            noc_async_read_one_packet(kvpt_page_noc + (wbase << 2), l1_kvpt, 64u);
            noc_async_read_barrier();
            invalidate_l1_cache();
            return reinterpret_cast<const uint32_t*>(l1_kvpt)[widx & 15u];
        };

        const uint32_t first_ib = g_start >> 5;
        const uint32_t first_sib = (max_idx_blks > 0u) ? (first_ib % max_idx_blks) : first_ib;
        uint32_t cur_slab_base = load_slab_base(first_sib);
        for (uint32_t d = 0u; d < 4u; ++d) {
            noc_async_read_one_packet(qsa_w_idx_noc_addr_base(cur_slab_base, first_sib, d), l1_rmw + d * 1088u, 1088u);
        }

        cb_wait_front(cb_out, 4u);
        noc_async_read_barrier();
        invalidate_l1_cache();
        const uint32_t l_o = get_read_ptr(cb_out);

        uint32_t g = g_start;
        bool preloaded = true;
        while (g < g_end) {
            const uint32_t ib = g >> 5;
            const uint32_t sib = (max_idx_blks > 0u) ? (ib % max_idx_blks) : ib;
            uint32_t g_lim = (ib + 1u) << 5;
            if (g_lim > g_end) {
                g_lim = g_end;
            }
            if (!preloaded) {
                cur_slab_base = load_slab_base(sib);
                for (uint32_t d = 0u; d < 4u; ++d) {
                    noc_async_read_one_packet(qsa_w_idx_noc_addr_base(cur_slab_base, sib, d), l1_rmw + d * 1088u, 1088u);
                }
                noc_async_read_barrier();
                invalidate_l1_cache();
            }
            preloaded = false;
            for (uint32_t d = 0u; d < 4u; ++d) {
                const uint16_t* s16 = reinterpret_cast<const uint16_t*>(l_o + (d << 9));
                uint8_t* d8 = reinterpret_cast<uint8_t*>(l1_rmw + d * 1088u);
                for (uint32_t cg = g; cg < g_lim; ++cg) {
                    qsa_pack_bf16_8x32_row_to_bfp8(s16, cg - g_start, d8, cg & 31u);
                }
            }
            qsa_w_fence(l1_rmw + 4u * 1088u - 4u);
            for (uint32_t d = 0u; d < 4u; ++d) {
                noc_async_write_one_packet(l1_rmw + d * 1088u, qsa_w_idx_noc_addr_base(cur_slab_base, sib, d), 1088u);
            }
            if (g_lim < g_end) {
                noc_async_writes_flushed();
            }
            g = g_lim;
        }
        noc_async_write_barrier();
        cb_pop_front(cb_out, 4u);
    }
}

void kernel_main() {
    constexpr uint32_t mode = get_compile_time_arg_val(0);
    run_qsa_writer<mode>();
}
