#include <cstdint>
#include "api/dataflow/dataflow_api.h"
#include "../bh_qwen4_layout.hpp"

static inline void top16_insert(BhTop16Entry* row, uint32_t col_id, int32_t key, uint16_t val) {
    if (key <= row[15].key) {
        return;
    }
    uint32_t pos = 15u;
    while (pos > 0u && key > row[pos - 1u].key) {
        row[pos] = row[pos - 1u];
        --pos;
    }
    row[pos].id = col_id;
    row[pos].key = key;
    row[pos].val_bf16 = val;
    row[pos].pad = 0u;
}

static inline void scan_tile_top1(
    const uint16_t* tile,
    BhTop16Entry* top,
    uint32_t r_start,
    uint32_t r_end,
    uint32_t base_col,
    uint32_t vocab_unpadded) {
    if (base_col >= vocab_unpadded || r_start >= r_end) {
        return;
    }
    uint32_t c_end = vocab_unpadded - base_col;
    if (c_end > 32u) {
        c_end = 32u;
    }
    uint32_t c0_end = (c_end > 16u) ? 16u : c_end;
    uint32_t c1_end = (c_end > 16u) ? (c_end - 16u) : 0u;
    uint32_t r_lo_start = (r_start < 16u) ? r_start : 16u;
    uint32_t r_lo_end = (r_end < 16u) ? r_end : 16u;
    uint32_t r_hi_start = (r_start > 16u) ? (r_start - 16u) : 0u;
    uint32_t r_hi_end = (r_end > 16u) ? (r_end - 16u) : 0u;

    for (uint32_t r = r_lo_start; r < r_lo_end; ++r) {
        BhTop16Entry* best = top + (r << 4);
        int32_t bk = best->key;
        uint32_t bid = best->id;
        uint16_t bv = best->val_bf16;
        const uint32_t* f0_32 = reinterpret_cast<const uint32_t*>(tile + (r << 4));
        uint32_t c0_pairs = c0_end >> 1;
        for (uint32_t p = 0u; p < c0_pairs; ++p) {
            uint32_t w = f0_32[p];
            uint16_t u0 = static_cast<uint16_t>(w & 0xFFFFu);
            int32_t k0 = bh_bf16_sort_key(u0);
            if (k0 > bk) {
                bk = k0;
                bid = base_col + (p << 1);
                bv = u0;
            }
            uint16_t u1 = static_cast<uint16_t>(w >> 16);
            int32_t k1 = bh_bf16_sort_key(u1);
            if (k1 > bk) {
                bk = k1;
                bid = base_col + (p << 1) + 1u;
                bv = u1;
            }
        }
        if (c0_end & 1u) {
            uint16_t u = tile[(r << 4) + c0_end - 1u];
            int32_t k = bh_bf16_sort_key(u);
            if (k > bk) {
                bk = k;
                bid = base_col + c0_end - 1u;
                bv = u;
            }
        }
        if (c1_end != 0u) {
            const uint32_t* f1_32 = reinterpret_cast<const uint32_t*>(tile + 256u + (r << 4));
            uint32_t c1_pairs = c1_end >> 1;
            for (uint32_t p = 0u; p < c1_pairs; ++p) {
                uint32_t w = f1_32[p];
                uint16_t u0 = static_cast<uint16_t>(w & 0xFFFFu);
                int32_t k0 = bh_bf16_sort_key(u0);
                if (k0 > bk) {
                    bk = k0;
                    bid = base_col + 16u + (p << 1);
                    bv = u0;
                }
                uint16_t u1 = static_cast<uint16_t>(w >> 16);
                int32_t k1 = bh_bf16_sort_key(u1);
                if (k1 > bk) {
                    bk = k1;
                    bid = base_col + 16u + (p << 1) + 1u;
                    bv = u1;
                }
            }
            if (c1_end & 1u) {
                uint16_t u = tile[256u + (r << 4) + c1_end - 1u];
                int32_t k = bh_bf16_sort_key(u);
                if (k > bk) {
                    bk = k;
                    bid = base_col + 16u + c1_end - 1u;
                    bv = u;
                }
            }
        }
        best->key = bk;
        best->id = bid;
        best->val_bf16 = bv;
    }

    for (uint32_t r = r_hi_start; r < r_hi_end; ++r) {
        BhTop16Entry* best = top + ((16u + r) << 4);
        int32_t bk = best->key;
        uint32_t bid = best->id;
        uint16_t bv = best->val_bf16;
        const uint32_t* f2_32 = reinterpret_cast<const uint32_t*>(tile + 512u + (r << 4));
        uint32_t c0_pairs = c0_end >> 1;
        for (uint32_t p = 0u; p < c0_pairs; ++p) {
            uint32_t w = f2_32[p];
            uint16_t u0 = static_cast<uint16_t>(w & 0xFFFFu);
            int32_t k0 = bh_bf16_sort_key(u0);
            if (k0 > bk) {
                bk = k0;
                bid = base_col + (p << 1);
                bv = u0;
            }
            uint16_t u1 = static_cast<uint16_t>(w >> 16);
            int32_t k1 = bh_bf16_sort_key(u1);
            if (k1 > bk) {
                bk = k1;
                bid = base_col + (p << 1) + 1u;
                bv = u1;
            }
        }
        if (c0_end & 1u) {
            uint16_t u = tile[512u + (r << 4) + c0_end - 1u];
            int32_t k = bh_bf16_sort_key(u);
            if (k > bk) {
                bk = k;
                bid = base_col + c0_end - 1u;
                bv = u;
            }
        }
        if (c1_end != 0u) {
            const uint32_t* f3_32 = reinterpret_cast<const uint32_t*>(tile + 768u + (r << 4));
            uint32_t c1_pairs = c1_end >> 1;
            for (uint32_t p = 0u; p < c1_pairs; ++p) {
                uint32_t w = f3_32[p];
                uint16_t u0 = static_cast<uint16_t>(w & 0xFFFFu);
                int32_t k0 = bh_bf16_sort_key(u0);
                if (k0 > bk) {
                    bk = k0;
                    bid = base_col + 16u + (p << 1);
                    bv = u0;
                }
                uint16_t u1 = static_cast<uint16_t>(w >> 16);
                int32_t k1 = bh_bf16_sort_key(u1);
                if (k1 > bk) {
                    bk = k1;
                    bid = base_col + 16u + (p << 1) + 1u;
                    bv = u1;
                }
            }
            if (c1_end & 1u) {
                uint16_t u = tile[768u + (r << 4) + c1_end - 1u];
                int32_t k = bh_bf16_sort_key(u);
                if (k > bk) {
                    bk = k;
                    bid = base_col + 16u + c1_end - 1u;
                    bv = u;
                }
            }
        }
        best->key = bk;
        best->id = bid;
        best->val_bf16 = bv;
    }
}

static inline void scan_tile_top16(
    const uint16_t* tile,
    BhTop16Entry* top,
    uint32_t r_start,
    uint32_t r_end,
    uint32_t base_col,
    uint32_t vocab_unpadded) {
    if (base_col >= vocab_unpadded || r_start >= r_end) {
        return;
    }
    uint32_t c_end = vocab_unpadded - base_col;
    if (c_end > 32u) {
        c_end = 32u;
    }
    uint32_t c0_end = (c_end > 16u) ? 16u : c_end;
    uint32_t c1_end = (c_end > 16u) ? (c_end - 16u) : 0u;
    uint32_t r_lo_start = (r_start < 16u) ? r_start : 16u;
    uint32_t r_lo_end = (r_end < 16u) ? r_end : 16u;
    uint32_t r_hi_start = (r_start > 16u) ? (r_start - 16u) : 0u;
    uint32_t r_hi_end = (r_end > 16u) ? (r_end - 16u) : 0u;
    uint32_t c0_pairs = c0_end >> 1;
    uint32_t c1_pairs = c1_end >> 1;

    for (uint32_t r = r_lo_start; r < r_lo_end; ++r) {
        BhTop16Entry* row = top + (r << 4);
        int32_t thresh = row[15].key;
        const uint32_t* f0_32 = reinterpret_cast<const uint32_t*>(tile + (r << 4));
        for (uint32_t p = 0u; p < c0_pairs; ++p) {
            uint32_t w = f0_32[p];
            uint16_t u0 = static_cast<uint16_t>(w & 0xFFFFu);
            int32_t k0 = bh_bf16_sort_key(u0);
            if (k0 > thresh) {
                top16_insert(row, base_col + (p << 1), k0, u0);
                thresh = row[15].key;
            }
            uint16_t u1 = static_cast<uint16_t>(w >> 16);
            int32_t k1 = bh_bf16_sort_key(u1);
            if (k1 > thresh) {
                top16_insert(row, base_col + (p << 1) + 1u, k1, u1);
                thresh = row[15].key;
            }
        }
        if (c0_end & 1u) {
            uint16_t u = tile[(r << 4) + c0_end - 1u];
            int32_t k = bh_bf16_sort_key(u);
            if (k > thresh) {
                top16_insert(row, base_col + c0_end - 1u, k, u);
                thresh = row[15].key;
            }
        }
        if (c1_end != 0u) {
            const uint32_t* f1_32 = reinterpret_cast<const uint32_t*>(tile + 256u + (r << 4));
            for (uint32_t p = 0u; p < c1_pairs; ++p) {
                uint32_t w = f1_32[p];
                uint16_t u0 = static_cast<uint16_t>(w & 0xFFFFu);
                int32_t k0 = bh_bf16_sort_key(u0);
                if (k0 > thresh) {
                    top16_insert(row, base_col + 16u + (p << 1), k0, u0);
                    thresh = row[15].key;
                }
                uint16_t u1 = static_cast<uint16_t>(w >> 16);
                int32_t k1 = bh_bf16_sort_key(u1);
                if (k1 > thresh) {
                    top16_insert(row, base_col + 16u + (p << 1) + 1u, k1, u1);
                    thresh = row[15].key;
                }
            }
            if (c1_end & 1u) {
                uint16_t u = tile[256u + (r << 4) + c1_end - 1u];
                int32_t k = bh_bf16_sort_key(u);
                if (k > thresh) {
                    top16_insert(row, base_col + 16u + c1_end - 1u, k, u);
                }
            }
        }
    }

    for (uint32_t r = r_hi_start; r < r_hi_end; ++r) {
        BhTop16Entry* row = top + ((16u + r) << 4);
        int32_t thresh = row[15].key;
        const uint32_t* f2_32 = reinterpret_cast<const uint32_t*>(tile + 512u + (r << 4));
        for (uint32_t p = 0u; p < c0_pairs; ++p) {
            uint32_t w = f2_32[p];
            uint16_t u0 = static_cast<uint16_t>(w & 0xFFFFu);
            int32_t k0 = bh_bf16_sort_key(u0);
            if (k0 > thresh) {
                top16_insert(row, base_col + (p << 1), k0, u0);
                thresh = row[15].key;
            }
            uint16_t u1 = static_cast<uint16_t>(w >> 16);
            int32_t k1 = bh_bf16_sort_key(u1);
            if (k1 > thresh) {
                top16_insert(row, base_col + (p << 1) + 1u, k1, u1);
                thresh = row[15].key;
            }
        }
        if (c0_end & 1u) {
            uint16_t u = tile[512u + (r << 4) + c0_end - 1u];
            int32_t k = bh_bf16_sort_key(u);
            if (k > thresh) {
                top16_insert(row, base_col + c0_end - 1u, k, u);
                thresh = row[15].key;
            }
        }
        if (c1_end != 0u) {
            const uint32_t* f3_32 = reinterpret_cast<const uint32_t*>(tile + 768u + (r << 4));
            for (uint32_t p = 0u; p < c1_pairs; ++p) {
                uint32_t w = f3_32[p];
                uint16_t u0 = static_cast<uint16_t>(w & 0xFFFFu);
                int32_t k0 = bh_bf16_sort_key(u0);
                if (k0 > thresh) {
                    top16_insert(row, base_col + 16u + (p << 1), k0, u0);
                    thresh = row[15].key;
                }
                uint16_t u1 = static_cast<uint16_t>(w >> 16);
                int32_t k1 = bh_bf16_sort_key(u1);
                if (k1 > thresh) {
                    top16_insert(row, base_col + 16u + (p << 1) + 1u, k1, u1);
                    thresh = row[15].key;
                }
            }
            if (c1_end & 1u) {
                uint16_t u = tile[768u + (r << 4) + c1_end - 1u];
                int32_t k = bh_bf16_sort_key(u);
                if (k > thresh) {
                    top16_insert(row, base_col + 16u + c1_end - 1u, k, u);
                }
            }
        }
    }
}

template <uint32_t MODE>
static inline void run_writer_mm_bank() {
    uint32_t c_addr = get_arg_val<uint32_t>(0);
    uint32_t start_n = get_arg_val<uint32_t>(1);
    uint32_t n_tiles = get_arg_val<uint32_t>(2);
    uint32_t sub_w = get_arg_val<uint32_t>(3);
    uint32_t core_idx = get_arg_val<uint32_t>(4);
    uint32_t m_rows = get_arg_val<uint32_t>(5);
    uint32_t vocab_unpadded = get_arg_val<uint32_t>(6);
    uint32_t partial_out_addr = get_arg_val<uint32_t>(7);

    constexpr tt::CBIndex cb_out = tt::CBIndex::c_16;
    constexpr tt::CBIndex cb_top = tt::CBIndex::c_17;
    constexpr uint32_t partial_page_bytes = static_cast<uint32_t>(sizeof(BhTop16Entry) * 32u * 16u);

    constexpr auto c_args = TensorAccessorArgs<(MODE - MODE) + 1u>();

    if constexpr (MODE == 1u || MODE == 4u) {
        uint32_t r_start = m_rows >> 16;
        uint32_t r_end = m_rows & 0xFFFFu;
        if (r_end > 32u) {
            r_end = 32u;
        }
        if (r_start > r_end) {
            r_start = r_end;
        }
        const auto p_acc = TensorAccessor(c_args, partial_out_addr, partial_page_bytes);
        uint32_t top_l1 = get_write_ptr(cb_top);
        BhTop16Entry* top = reinterpret_cast<BhTop16Entry*>(top_l1);
        for (uint32_t i = 0u; i < 32u * 16u; ++i) {
            top[i].id = 0xFFFFFFFFu;
            top[i].key = -0x7FFFFFFF;
            top[i].val_bf16 = 0xFF80u;
            top[i].pad = 0u;
        }
        for (uint32_t ni = 0u; ni < n_tiles; ni += sub_w) {
            uint32_t cur_w = (ni + sub_w <= n_tiles) ? sub_w : (n_tiles - ni);
            cb_wait_front(cb_out, cur_w);
            uint32_t l1_read = get_read_ptr(cb_out);
            for (uint32_t wi = 0u; wi < cur_w; ++wi) {
                const uint16_t* tile = reinterpret_cast<const uint16_t*>(l1_read + wi * 2048u);
                uint32_t base_col = (start_n + ni + wi) * 32u;
                if constexpr (MODE == 4u) {
                    scan_tile_top1(tile, top, r_start, r_end, base_col, vocab_unpadded);
                } else {
                    scan_tile_top16(tile, top, r_start, r_end, base_col, vocab_unpadded);
                }
            }
            cb_pop_front(cb_out, cur_w);
        }
        noc_async_write_page(core_idx, p_acc, top_l1);
        noc_async_write_barrier();
    } else if constexpr (MODE == 2u) {
        constexpr auto ig_args = TensorAccessorArgs<(MODE - 2u) + c_args.next_compile_time_args_offset()>();
        const auto act_acc = TensorAccessor(c_args, c_addr, 2048u);
        const auto ig_acc = TensorAccessor(ig_args, partial_out_addr, 2048u);
        for (uint32_t ni = 0u; ni < n_tiles; ni += sub_w) {
            uint32_t cur_w = (ni + sub_w <= n_tiles) ? sub_w : (n_tiles - ni);
            cb_wait_front(cb_out, cur_w);
            uint32_t l1_read = get_read_ptr(cb_out);
            for (uint32_t wi = 0u; wi < cur_w; ++wi) {
                uint32_t g_idx = start_n + ni + wi;
                if (g_idx < 8u) {
                    noc_async_write_page(g_idx, act_acc, l1_read);
                } else {
                    uint16_t* ig_p = reinterpret_cast<uint16_t*>(l1_read);
                    for (uint32_t r = 0u; r < 32u; ++r) {
                        for (uint32_t c = 4u; c < 32u; ++c) {
                            ig_p[bh_tile_elem_off(r, c)] = 0u;
                        }
                    }
                    noc_async_write_page(0u, ig_acc, l1_read);
                }
                l1_read += 2048u;
            }
            noc_async_writes_flushed();
            cb_pop_front(cb_out, cur_w);
        }
        noc_async_write_barrier();
    } else if constexpr (MODE == 3u) {
        constexpr auto a_args = TensorAccessorArgs<(MODE - 3u) + c_args.next_compile_time_args_offset()>();
        const auto b_acc = TensorAccessor(c_args, c_addr, 2048u);
        const auto a_acc = TensorAccessor(a_args, partial_out_addr, 2048u);
        for (uint32_t ni = 0u; ni < n_tiles; ni += sub_w) {
            uint32_t cur_w = (ni + sub_w <= n_tiles) ? sub_w : (n_tiles - ni);
            cb_wait_front(cb_out, cur_w);
            uint32_t l1_read = get_read_ptr(cb_out);
            for (uint32_t wi = 0u; wi < cur_w; ++wi) {
                uint32_t g_idx = start_n + ni + wi;
                if (g_idx == 0u) {
                    noc_async_write_page(0u, b_acc, l1_read);
                } else {
                    noc_async_write_page(0u, a_acc, l1_read);
                }
                l1_read += 2048u;
            }
            noc_async_writes_flushed();
            cb_pop_front(cb_out, cur_w);
        }
        noc_async_write_barrier();
    } else {
        const auto c_acc = TensorAccessor(c_args, c_addr, 2048u);
        for (uint32_t ni = 0u; ni < n_tiles; ni += sub_w) {
            uint32_t cur_w = (ni + sub_w <= n_tiles) ? sub_w : (n_tiles - ni);
            cb_wait_front(cb_out, cur_w);
            uint32_t l1_read = get_read_ptr(cb_out);
            for (uint32_t wi = 0u; wi < cur_w; ++wi) {
                noc_async_write_page(start_n + ni + wi, c_acc, l1_read);
                l1_read += 2048u;
            }
            noc_async_writes_flushed();
            cb_pop_front(cb_out, cur_w);
        }
        noc_async_write_barrier();
    }
}

void kernel_main() {
    constexpr uint32_t mode = get_compile_time_arg_val(0);
    run_writer_mm_bank<mode>();
}
