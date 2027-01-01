#include <cstdint>
#include "api/dataflow/dataflow_api.h"
#include "../bh_qwen4_layout.hpp"

namespace {

FORCE_INLINE void l1_fence_w(uint32_t addr) {
    const uint32_t v = *reinterpret_cast<const volatile uint32_t*>(addr);
    asm volatile("addi zero, %0, 0" :: "r"(v) : "memory");
}

FORCE_INLINE void zero_scratch_slots(uint32_t scr_base, uint32_t n_slots) {
    uint32_t* p = reinterpret_cast<uint32_t*>(scr_base);
    uint32_t n_words = n_slots << 9;
    for (uint32_t i = 0u; i < n_words; ++i) {
        p[i] = 0u;
    }
    l1_fence_w(scr_base + (n_words << 2) - 4u);
}

FORCE_INLINE void expand_bf16_8_to_32_prezero(uint32_t src_512, uint32_t dst_2048) {
    const uint32_t* s = reinterpret_cast<const uint32_t*>(src_512);
    uint32_t* d = reinterpret_cast<uint32_t*>(dst_2048);
    for (uint32_t i = 0u; i < 64u; ++i) {
        d[i] = s[i];
        d[128u + i] = s[64u + i];
    }
    l1_fence_w(dst_2048 + 764u);
}

FORCE_INLINE void expand_bf16_8_to_32_ig_prezero(uint32_t src_512, uint32_t dst_2048) {
    const uint32_t* s = reinterpret_cast<const uint32_t*>(src_512);
    uint32_t* d = reinterpret_cast<uint32_t*>(dst_2048);
    for (uint32_t r = 0u; r < 8u; ++r) {
        uint32_t base = r << 3;
        d[base + 0u] = s[base + 0u];
        d[base + 1u] = s[base + 1u];
        d[base + 2u] = 0u;
        d[base + 3u] = 0u;
        d[base + 4u] = 0u;
        d[base + 5u] = 0u;
        d[base + 6u] = 0u;
        d[base + 7u] = 0u;
        uint32_t f1 = 128u + base;
        d[f1 + 0u] = 0u;
        d[f1 + 1u] = 0u;
        d[f1 + 2u] = 0u;
        d[f1 + 3u] = 0u;
        d[f1 + 4u] = 0u;
        d[f1 + 5u] = 0u;
        d[f1 + 6u] = 0u;
        d[f1 + 7u] = 0u;
    }
    l1_fence_w(dst_2048 + 764u);
}

FORCE_INLINE uint32_t probe_scratch_slots(tt::CBIndex cb_scr, uint32_t sub_w) {
    if (sub_w > 1u && cb_pages_reservable_at_back(cb_scr, sub_w)) {
        return sub_w;
    }
    if (sub_w > 1u && cb_pages_reservable_at_back(cb_scr, 2u)) {
        return 2u;
    }
    return 1u;
}

static inline void top16_insert_8(BhTop16Entry* row, uint32_t col_id, int32_t key, uint16_t val) {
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

static inline void scan_tile8_top1_compact(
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
    uint32_t c0_pairs = c0_end >> 1;
    uint32_t c1_pairs = c1_end >> 1;

    for (uint32_t r = r_start; r < r_end; ++r) {
        BhTop16Entry* best = top + r;
        int32_t bk = best->key;
        uint32_t bid = best->id;
        uint16_t bv = best->val_bf16;
        const uint32_t* f0_32 = reinterpret_cast<const uint32_t*>(tile + (r << 4));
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
            const uint32_t* f1_32 = reinterpret_cast<const uint32_t*>(tile + 128u + (r << 4));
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
                uint16_t u = tile[128u + (r << 4) + c1_end - 1u];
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

static inline void scan_tile8_top16(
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
    uint32_t c0_pairs = c0_end >> 1;
    uint32_t c1_pairs = c1_end >> 1;

    for (uint32_t r = r_start; r < r_end; ++r) {
        BhTop16Entry* row = top + (r << 4);
        int32_t thresh = row[15].key;
        const uint32_t* f0_32 = reinterpret_cast<const uint32_t*>(tile + (r << 4));
        for (uint32_t p = 0u; p < c0_pairs; ++p) {
            uint32_t w = f0_32[p];
            uint16_t u0 = static_cast<uint16_t>(w & 0xFFFFu);
            int32_t k0 = bh_bf16_sort_key(u0);
            if (k0 > thresh) {
                top16_insert_8(row, base_col + (p << 1), k0, u0);
                thresh = row[15].key;
            }
            uint16_t u1 = static_cast<uint16_t>(w >> 16);
            int32_t k1 = bh_bf16_sort_key(u1);
            if (k1 > thresh) {
                top16_insert_8(row, base_col + (p << 1) + 1u, k1, u1);
                thresh = row[15].key;
            }
        }
        if (c0_end & 1u) {
            uint16_t u = tile[(r << 4) + c0_end - 1u];
            int32_t k = bh_bf16_sort_key(u);
            if (k > thresh) {
                top16_insert_8(row, base_col + c0_end - 1u, k, u);
                thresh = row[15].key;
            }
        }
        if (c1_end != 0u) {
            const uint32_t* f1_32 = reinterpret_cast<const uint32_t*>(tile + 128u + (r << 4));
            for (uint32_t p = 0u; p < c1_pairs; ++p) {
                uint32_t w = f1_32[p];
                uint16_t u0 = static_cast<uint16_t>(w & 0xFFFFu);
                int32_t k0 = bh_bf16_sort_key(u0);
                if (k0 > thresh) {
                    top16_insert_8(row, base_col + 16u + (p << 1), k0, u0);
                    thresh = row[15].key;
                }
                uint16_t u1 = static_cast<uint16_t>(w >> 16);
                int32_t k1 = bh_bf16_sort_key(u1);
                if (k1 > thresh) {
                    top16_insert_8(row, base_col + 16u + (p << 1) + 1u, k1, u1);
                    thresh = row[15].key;
                }
            }
            if (c1_end & 1u) {
                uint16_t u = tile[128u + (r << 4) + c1_end - 1u];
                int32_t k = bh_bf16_sort_key(u);
                if (k > thresh) {
                    top16_insert_8(row, base_col + 16u + c1_end - 1u, k, u);
                }
            }
        }
    }
}

template <uint32_t MODE>
static inline void run_writer_mm_bank8() {
    uint32_t c_addr = get_arg_val<uint32_t>(0);
    uint32_t start_n = get_arg_val<uint32_t>(1);
    uint32_t n_tiles = get_arg_val<uint32_t>(2);
    uint32_t sub_w = get_arg_val<uint32_t>(3);
    uint32_t core_idx = get_arg_val<uint32_t>(4);
    uint32_t m_rows = get_arg_val<uint32_t>(5);
    uint32_t vocab_unpadded = get_arg_val<uint32_t>(6);
    uint32_t partial_out_addr = get_arg_val<uint32_t>(7);

    constexpr tt::CBIndex cb_scr = tt::CBIndex::c_15;
    constexpr tt::CBIndex cb_out = tt::CBIndex::c_16;
    constexpr tt::CBIndex cb_top = tt::CBIndex::c_17;
    constexpr uint32_t partial_page_bytes = static_cast<uint32_t>(sizeof(BhTop16Entry) * 32u * 16u);

    constexpr auto c_args = TensorAccessorArgs<(MODE - MODE) + 1u>();

    if constexpr (MODE == 1u || MODE == 4u) {
        uint32_t r_start = m_rows >> 16;
        uint32_t r_end = m_rows & 0xFFFFu;
        if (r_end > 8u) {
            r_end = 8u;
        }
        if (r_start > r_end) {
            r_start = r_end;
        }
        constexpr uint32_t p_bytes = (MODE == 4u) ? BH_LM_TOP1_PAGE_BYTES : partial_page_bytes;
        constexpr uint32_t n_init = (MODE == 4u) ? 32u : (32u * 16u);
        const auto p_acc = TensorAccessor(c_args, partial_out_addr, p_bytes);
        uint32_t top_l1 = get_write_ptr(cb_top);
        BhTop16Entry* top = reinterpret_cast<BhTop16Entry*>(top_l1);
        for (uint32_t i = 0u; i < n_init; ++i) {
            top[i].id = 0xFFFFFFFFu;
            top[i].key = -0x7FFFFFFF;
            top[i].val_bf16 = 0xFF80u;
            top[i].pad = 0u;
        }
        for (uint32_t ni = 0u; ni < n_tiles; ni += sub_w) {
            uint32_t cur_w = (ni + sub_w <= n_tiles) ? sub_w : (n_tiles - ni);
            cb_wait_front(cb_out, sub_w);
            invalidate_l1_cache();
            uint32_t l1_read = get_read_ptr(cb_out);
            for (uint32_t wi = 0u; wi < cur_w; ++wi) {
                const uint16_t* tile = reinterpret_cast<const uint16_t*>(l1_read + (wi << 9));
                uint32_t base_col = (start_n + ni + wi) * 32u;
                if constexpr (MODE == 4u) {
                    scan_tile8_top1_compact(tile, top, r_start, r_end, base_col, vocab_unpadded);
                } else {
                    scan_tile8_top16(tile, top, r_start, r_end, base_col, vocab_unpadded);
                }
            }
            cb_pop_front(cb_out, sub_w);
        }
        l1_fence_w(top_l1 + p_bytes - 4u);
        noc_async_write_page(core_idx, p_acc, top_l1);
        noc_async_write_barrier();
    } else if constexpr (MODE == 5u) {
        if (n_tiles == 0u) {
            return;
        }
        constexpr auto c1_args = TensorAccessorArgs<(MODE - 5u) + c_args.next_compile_time_args_offset()>();
        constexpr auto c2_args = TensorAccessorArgs<(MODE - 5u) + c1_args.next_compile_time_args_offset()>();
        uint32_t c1_addr = get_arg_val<uint32_t>(8);
        uint32_t c2_addr = get_arg_val<uint32_t>(9);
        uint32_t cut1 = get_arg_val<uint32_t>(10);
        uint32_t cut2 = get_arg_val<uint32_t>(11);
        const auto acc0 = TensorAccessor(c_args, c_addr, 2048u);
        const auto acc1 = TensorAccessor(c1_args, c1_addr, 2048u);
        const auto acc2 = TensorAccessor(c2_args, c2_addr, 2048u);
        const uint32_t scr_base = get_write_ptr(cb_scr);
        const uint32_t scr_slots = probe_scratch_slots(cb_scr, sub_w);
        zero_scratch_slots(scr_base, scr_slots);
        for (uint32_t ni = 0u; ni < n_tiles; ni += sub_w) {
            uint32_t cur_w = (ni + sub_w <= n_tiles) ? sub_w : (n_tiles - ni);
            cb_wait_front(cb_out, sub_w);
            invalidate_l1_cache();
            uint32_t l1_read = get_read_ptr(cb_out);
            uint32_t slot = 0u;
            for (uint32_t wi = 0u; wi < cur_w; ++wi) {
                if (slot == scr_slots) {
                    noc_async_writes_flushed();
                    slot = 0u;
                }
                uint32_t dst_32 = scr_base + (slot << 11);
                expand_bf16_8_to_32_prezero(l1_read, dst_32);
                uint32_t g_idx = start_n + ni + wi;
                if (g_idx < cut1) {
                    noc_async_write_page(partial_out_addr + g_idx, acc0, dst_32);
                } else if (g_idx < cut2) {
                    noc_async_write_page(g_idx - cut1, acc1, dst_32);
                } else {
                    noc_async_write_page(g_idx - cut2, acc2, dst_32);
                }
                l1_read += 512u;
                ++slot;
            }
            cb_pop_front(cb_out, sub_w);
            noc_async_writes_flushed();
        }
        noc_async_write_barrier();
    } else if constexpr (MODE == 6u) {
        if (n_tiles == 0u) {
            return;
        }
        constexpr auto c1_args = TensorAccessorArgs<(MODE - 6u) + c_args.next_compile_time_args_offset()>();
        constexpr auto c2_args = TensorAccessorArgs<(MODE - 6u) + c1_args.next_compile_time_args_offset()>();
        constexpr auto c3_args = TensorAccessorArgs<(MODE - 6u) + c2_args.next_compile_time_args_offset()>();
        uint32_t c1_addr = get_arg_val<uint32_t>(8);
        uint32_t c2_addr = get_arg_val<uint32_t>(9);
        uint32_t c3_addr = get_arg_val<uint32_t>(10);
        uint32_t cut1 = get_arg_val<uint32_t>(11);
        uint32_t cut2 = get_arg_val<uint32_t>(12);
        uint32_t cut3 = get_arg_val<uint32_t>(13);
        uint32_t c3_tile_off = get_arg_val<uint32_t>(14);
        const auto acc0 = TensorAccessor(c_args, c_addr, 2048u);
        const auto acc1 = TensorAccessor(c1_args, c1_addr, 2048u);
        const auto acc2 = TensorAccessor(c2_args, c2_addr, 2048u);
        const auto acc3 = TensorAccessor(c3_args, c3_addr, 2048u);
        const uint32_t scr_base = get_write_ptr(cb_scr);
        const uint32_t scr_slots = probe_scratch_slots(cb_scr, sub_w);
        zero_scratch_slots(scr_base, scr_slots);
        for (uint32_t ni = 0u; ni < n_tiles; ni += sub_w) {
            uint32_t cur_w = (ni + sub_w <= n_tiles) ? sub_w : (n_tiles - ni);
            cb_wait_front(cb_out, sub_w);
            invalidate_l1_cache();
            uint32_t l1_read = get_read_ptr(cb_out);
            uint32_t slot = 0u;
            for (uint32_t wi = 0u; wi < cur_w; ++wi) {
                if (slot == scr_slots) {
                    noc_async_writes_flushed();
                    slot = 0u;
                }
                uint32_t dst_32 = scr_base + (slot << 11);
                expand_bf16_8_to_32_prezero(l1_read, dst_32);
                uint32_t g_idx = start_n + ni + wi;
                if (g_idx < cut1) {
                    noc_async_write_page(partial_out_addr + g_idx, acc0, dst_32);
                } else if (g_idx < cut2) {
                    noc_async_write_page(g_idx - cut1, acc1, dst_32);
                } else if (g_idx < cut3) {
                    noc_async_write_page(g_idx - cut2, acc2, dst_32);
                } else {
                    noc_async_write_page(c3_tile_off + (g_idx - cut3), acc3, dst_32);
                }
                l1_read += 512u;
                ++slot;
            }
            cb_pop_front(cb_out, sub_w);
            noc_async_writes_flushed();
        }
        noc_async_write_barrier();
    } else if constexpr (MODE == 2u) {
        if (n_tiles == 0u) {
            return;
        }
        constexpr auto ig_args = TensorAccessorArgs<(MODE - 2u) + c_args.next_compile_time_args_offset()>();
        const auto act_acc = TensorAccessor(c_args, c_addr, 2048u);
        const auto ig_acc = TensorAccessor(ig_args, partial_out_addr, 2048u);
        const uint32_t scr_base = get_write_ptr(cb_scr);
        const uint32_t scr_slots = probe_scratch_slots(cb_scr, sub_w);
        zero_scratch_slots(scr_base, scr_slots);
        for (uint32_t ni = 0u; ni < n_tiles; ni += sub_w) {
            uint32_t cur_w = (ni + sub_w <= n_tiles) ? sub_w : (n_tiles - ni);
            cb_wait_front(cb_out, sub_w);
            invalidate_l1_cache();
            uint32_t l1_read = get_read_ptr(cb_out);
            uint32_t slot = 0u;
            for (uint32_t wi = 0u; wi < cur_w; ++wi) {
                if (slot == scr_slots) {
                    noc_async_writes_flushed();
                    slot = 0u;
                }
                uint32_t dst_32 = scr_base + (slot << 11);
                uint32_t g_idx = start_n + ni + wi;
                if (g_idx < 8u) {
                    expand_bf16_8_to_32_prezero(l1_read, dst_32);
                    noc_async_write_page(g_idx, act_acc, dst_32);
                } else {
                    expand_bf16_8_to_32_ig_prezero(l1_read, dst_32);
                    noc_async_write_page(0u, ig_acc, dst_32);
                }
                l1_read += 512u;
                ++slot;
            }
            cb_pop_front(cb_out, sub_w);
            noc_async_writes_flushed();
        }
        noc_async_write_barrier();
    } else if constexpr (MODE == 3u) {
        if (n_tiles == 0u) {
            return;
        }
        constexpr auto a_args = TensorAccessorArgs<(MODE - 3u) + c_args.next_compile_time_args_offset()>();
        uint32_t a_tile_off = get_arg_val<uint32_t>(8);
        const auto b_acc = TensorAccessor(c_args, c_addr, 2048u);
        const auto a_acc = TensorAccessor(a_args, partial_out_addr, 2048u);
        const uint32_t scr_base = get_write_ptr(cb_scr);
        const uint32_t scr_slots = probe_scratch_slots(cb_scr, sub_w);
        zero_scratch_slots(scr_base, scr_slots);
        for (uint32_t ni = 0u; ni < n_tiles; ni += sub_w) {
            uint32_t cur_w = (ni + sub_w <= n_tiles) ? sub_w : (n_tiles - ni);
            cb_wait_front(cb_out, sub_w);
            invalidate_l1_cache();
            uint32_t l1_read = get_read_ptr(cb_out);
            uint32_t slot = 0u;
            for (uint32_t wi = 0u; wi < cur_w; ++wi) {
                if (slot == scr_slots) {
                    noc_async_writes_flushed();
                    slot = 0u;
                }
                uint32_t dst_32 = scr_base + (slot << 11);
                expand_bf16_8_to_32_prezero(l1_read, dst_32);
                uint32_t g_idx = start_n + ni + wi;
                if (g_idx == 0u) {
                    noc_async_write_page(0u, b_acc, dst_32);
                } else {
                    noc_async_write_page(a_tile_off, a_acc, dst_32);
                }
                l1_read += 512u;
                ++slot;
            }
            cb_pop_front(cb_out, sub_w);
            noc_async_writes_flushed();
        }
        noc_async_write_barrier();
    } else {
        if (n_tiles == 0u) {
            return;
        }
        const auto c_acc = TensorAccessor(c_args, c_addr, 2048u);
        const uint32_t scr_base = get_write_ptr(cb_scr);
        const uint32_t scr_slots = probe_scratch_slots(cb_scr, sub_w);
        zero_scratch_slots(scr_base, scr_slots);
        for (uint32_t ni = 0u; ni < n_tiles; ni += sub_w) {
            uint32_t cur_w = (ni + sub_w <= n_tiles) ? sub_w : (n_tiles - ni);
            cb_wait_front(cb_out, sub_w);
            invalidate_l1_cache();
            uint32_t l1_read = get_read_ptr(cb_out);
            uint32_t slot = 0u;
            for (uint32_t wi = 0u; wi < cur_w; ++wi) {
                if (slot == scr_slots) {
                    noc_async_writes_flushed();
                    slot = 0u;
                }
                uint32_t dst_32 = scr_base + (slot << 11);
                expand_bf16_8_to_32_prezero(l1_read, dst_32);
                noc_async_write_page(partial_out_addr + start_n + ni + wi, c_acc, dst_32);
                l1_read += 512u;
                ++slot;
            }
            cb_pop_front(cb_out, sub_w);
            noc_async_writes_flushed();
        }
        noc_async_write_barrier();
    }
}

}

void kernel_main() {
    constexpr uint32_t mode = get_compile_time_arg_val(0);
    run_writer_mm_bank8<mode>();
}
