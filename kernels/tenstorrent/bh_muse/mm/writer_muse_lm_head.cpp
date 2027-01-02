#include <cstdint>
#include "api/dataflow/dataflow_api.h"
#include "../bh_muse_layout.hpp"

namespace {

FORCE_INLINE void mlm_fence_w(uint32_t addr) {
    const uint32_t v = *reinterpret_cast<const volatile uint32_t*>(addr);
    asm volatile("addi zero, %0, 0" :: "r"(v) : "memory");
}

FORCE_INLINE int32_t mlm_bf16_ukey_s32(uint32_t u) {
    uint32_t mask = static_cast<uint32_t>(-static_cast<int32_t>(u >> 15));
    return static_cast<int32_t>((u ^ (mask | 0x8000u)) & 0xFFFFu);
}

FORCE_INLINE bool mlm_entry_better(const MuseTop16Entry& a, const MuseTop16Entry& b) {
    if (a.key != b.key) {
        return a.key > b.key;
    }
    return a.id < b.id;
}

static inline void mlm_top16_insert(MuseTop16Entry* row, uint32_t col_id, int32_t key, uint16_t val) {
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

static inline void mlm_merge_insert(MuseTop16Entry* row, const MuseTop16Entry& e) {
    if (!mlm_entry_better(e, row[15])) {
        return;
    }
    uint32_t pos = 15u;
    while (pos > 0u && mlm_entry_better(e, row[pos - 1u])) {
        row[pos] = row[pos - 1u];
        --pos;
    }
    row[pos] = e;
}

template <uint32_t TALL>
static inline void mlm_scan_block_top1(
    uint32_t l1_read,
    uint32_t cur_w,
    uint32_t block_base_col,
    uint32_t vocab_unpadded,
    uint32_t r_start,
    uint32_t r_end,
    MuseTop16Entry* top
) {
    if (block_base_col >= vocab_unpadded || r_start >= r_end) {
        return;
    }
    constexpr uint32_t TILE_SHIFT = (TALL == 32u) ? 11u : ((TALL == 16u) ? 10u : 9u);
    constexpr uint32_t FACE1_U16 = (TALL == 8u) ? 128u : 256u;
    for (uint32_t r = r_start; r < r_end; ++r) {
        MuseTop16Entry* best = top + r;
        int32_t bk = best->key;
        uint32_t bid = best->id;
        uint16_t bv = best->val_bf16;
        const uint32_t row_off0 = (TALL == 32u && r >= 16u) ? (512u + ((r - 16u) << 4)) : (r << 4);
        const uint32_t row_off1 = FACE1_U16 + row_off0;

        for (uint32_t wi = 0u; wi < cur_w; ++wi) {
            uint32_t base_col = block_base_col + (wi << 5);
            if (base_col >= vocab_unpadded) {
                break;
            }
            const uint16_t* tile = reinterpret_cast<const uint16_t*>(l1_read + (wi << TILE_SHIFT));
            if (base_col + 32u <= vocab_unpadded) {
                const uint32_t* f0 = reinterpret_cast<const uint32_t*>(tile + row_off0);
                for (uint32_t p = 0u; p < 8u; ++p) {
                    uint32_t w = f0[p];
                    uint32_t u0 = w & 0xFFFFu;
                    int32_t k0 = mlm_bf16_ukey_s32(u0);
                    if (k0 > bk) {
                        bk = k0;
                        bid = base_col + (p << 1);
                        bv = static_cast<uint16_t>(u0);
                    }
                    uint32_t u1 = w >> 16;
                    int32_t k1 = mlm_bf16_ukey_s32(u1);
                    if (k1 > bk) {
                        bk = k1;
                        bid = base_col + (p << 1) + 1u;
                        bv = static_cast<uint16_t>(u1);
                    }
                }
                const uint32_t* f1 = reinterpret_cast<const uint32_t*>(tile + row_off1);
                uint32_t base1 = base_col + 16u;
                for (uint32_t p = 0u; p < 8u; ++p) {
                    uint32_t w = f1[p];
                    uint32_t u0 = w & 0xFFFFu;
                    int32_t k0 = mlm_bf16_ukey_s32(u0);
                    if (k0 > bk) {
                        bk = k0;
                        bid = base1 + (p << 1);
                        bv = static_cast<uint16_t>(u0);
                    }
                    uint32_t u1 = w >> 16;
                    int32_t k1 = mlm_bf16_ukey_s32(u1);
                    if (k1 > bk) {
                        bk = k1;
                        bid = base1 + (p << 1) + 1u;
                        bv = static_cast<uint16_t>(u1);
                    }
                }
            } else {
                uint32_t c_end = vocab_unpadded - base_col;
                uint32_t c0_end = (c_end > 16u) ? 16u : c_end;
                uint32_t c1_end = (c_end > 16u) ? (c_end - 16u) : 0u;
                for (uint32_t c = 0u; c < c0_end; ++c) {
                    uint16_t u = tile[row_off0 + c];
                    int32_t k = mlm_bf16_ukey_s32(u);
                    if (k > bk) {
                        bk = k;
                        bid = base_col + c;
                        bv = u;
                    }
                }
                for (uint32_t c = 0u; c < c1_end; ++c) {
                    uint16_t u = tile[row_off1 + c];
                    int32_t k = mlm_bf16_ukey_s32(u);
                    if (k > bk) {
                        bk = k;
                        bid = base_col + 16u + c;
                        bv = u;
                    }
                }
            }
        }
        best->key = bk;
        best->id = bid;
        best->val_bf16 = bv;
    }
}

template <uint32_t TALL>
static inline void mlm_scan_block_top16(
    uint32_t l1_read,
    uint32_t cur_w,
    uint32_t block_base_col,
    uint32_t vocab_unpadded,
    uint32_t r_start,
    uint32_t r_end,
    MuseTop16Entry* top
) {
    if (block_base_col >= vocab_unpadded || r_start >= r_end) {
        return;
    }
    constexpr uint32_t TILE_SHIFT = (TALL == 32u) ? 11u : ((TALL == 16u) ? 10u : 9u);
    constexpr uint32_t FACE1_U16 = (TALL == 8u) ? 128u : 256u;
    for (uint32_t r = r_start; r < r_end; ++r) {
        MuseTop16Entry* row = top + (r << 4);
        int32_t thresh = row[15].key;
        const uint32_t row_off0 = (TALL == 32u && r >= 16u) ? (512u + ((r - 16u) << 4)) : (r << 4);
        const uint32_t row_off1 = FACE1_U16 + row_off0;

        for (uint32_t wi = 0u; wi < cur_w; ++wi) {
            uint32_t base_col = block_base_col + (wi << 5);
            if (base_col >= vocab_unpadded) {
                break;
            }
            const uint16_t* tile = reinterpret_cast<const uint16_t*>(l1_read + (wi << TILE_SHIFT));
            if (base_col + 32u <= vocab_unpadded) {
                const uint32_t* f0 = reinterpret_cast<const uint32_t*>(tile + row_off0);
                for (uint32_t p = 0u; p < 8u; ++p) {
                    uint32_t w = f0[p];
                    uint32_t u0 = w & 0xFFFFu;
                    int32_t k0 = mlm_bf16_ukey_s32(u0);
                    if (k0 > thresh) {
                        mlm_top16_insert(row, base_col + (p << 1), k0, static_cast<uint16_t>(u0));
                        thresh = row[15].key;
                    }
                    uint32_t u1 = w >> 16;
                    int32_t k1 = mlm_bf16_ukey_s32(u1);
                    if (k1 > thresh) {
                        mlm_top16_insert(row, base_col + (p << 1) + 1u, k1, static_cast<uint16_t>(u1));
                        thresh = row[15].key;
                    }
                }
                const uint32_t* f1 = reinterpret_cast<const uint32_t*>(tile + row_off1);
                uint32_t base1 = base_col + 16u;
                for (uint32_t p = 0u; p < 8u; ++p) {
                    uint32_t w = f1[p];
                    uint32_t u0 = w & 0xFFFFu;
                    int32_t k0 = mlm_bf16_ukey_s32(u0);
                    if (k0 > thresh) {
                        mlm_top16_insert(row, base1 + (p << 1), k0, static_cast<uint16_t>(u0));
                        thresh = row[15].key;
                    }
                    uint32_t u1 = w >> 16;
                    int32_t k1 = mlm_bf16_ukey_s32(u1);
                    if (k1 > thresh) {
                        mlm_top16_insert(row, base1 + (p << 1) + 1u, k1, static_cast<uint16_t>(u1));
                        thresh = row[15].key;
                    }
                }
            } else {
                uint32_t c_end = vocab_unpadded - base_col;
                uint32_t c0_end = (c_end > 16u) ? 16u : c_end;
                uint32_t c1_end = (c_end > 16u) ? (c_end - 16u) : 0u;
                for (uint32_t c = 0u; c < c0_end; ++c) {
                    uint16_t u = tile[row_off0 + c];
                    int32_t k = mlm_bf16_ukey_s32(u);
                    if (k > thresh) {
                        mlm_top16_insert(row, base_col + c, k, u);
                        thresh = row[15].key;
                    }
                }
                for (uint32_t c = 0u; c < c1_end; ++c) {
                    uint16_t u = tile[row_off1 + c];
                    int32_t k = mlm_bf16_ukey_s32(u);
                    if (k > thresh) {
                        mlm_top16_insert(row, base_col + 16u + c, k, u);
                        thresh = row[15].key;
                    }
                }
            }
        }
    }
}

template <uint32_t TOP1_ONLY, uint32_t TALL, uint32_t TWO_STAGE>
static inline void run_writer_muse_lm_head() {
    static_assert(TALL == 8u || TALL == 16u || TALL == 32u);
    constexpr uint32_t W_TABLE_OFF = (TWO_STAGE != 0u) ? 17u : 15u;

    const uint32_t b_addr = get_common_arg_val<uint32_t>(0);
    const uint32_t kt = get_common_arg_val<uint32_t>(1);
    const uint32_t sub_w = get_common_arg_val<uint32_t>(2);
    const uint32_t block_k = get_common_arg_val<uint32_t>(3);
    const uint32_t rect_w = get_common_arg_val<uint32_t>(4);
    const uint32_t rect_total = get_common_arg_val<uint32_t>(5);
    const uint32_t n_active = get_common_arg_val<uint32_t>(6);
    const uint32_t m_rows = get_common_arg_val<uint32_t>(7);
    const uint32_t vocab_unpadded = get_common_arg_val<uint32_t>(8);
    const uint32_t out_addr = get_common_arg_val<uint32_t>(9);
    const uint32_t c0_sem_pk = get_common_arg_val<uint32_t>(10);
    const uint32_t c0_x = c0_sem_pk & 0xFFu;
    const uint32_t c0_y = (c0_sem_pk >> 8) & 0xFFu;
    const uint32_t sem_done_id = (c0_sem_pk >> 16) & 0xFFu;
    const uint32_t b_lo_addr = (TWO_STAGE != 0u) ? get_common_arg_val<uint32_t>(15) : 0u;
    const uint32_t kt_hi = (TWO_STAGE != 0u) ? get_common_arg_val<uint32_t>(16) : kt;
    const uint32_t kt_lo = kt - kt_hi;

    const uint32_t lx = get_absolute_logical_x();
    const uint32_t ly = get_absolute_logical_y();
    const uint32_t core_idx = ly * rect_w + lx;

    const uint32_t pk = get_common_arg_val<uint32_t>(W_TABLE_OFF + core_idx);
    const uint32_t bank_id = pk & 0x7u;
    const uint32_t n_tiles = (pk >> 3) & 0xFFFu;
    const uint32_t local_t = (pk >> 15) & 0xFFFu;

    if (n_tiles == 0u || kt == 0u) {
        return;
    }

    const uint32_t b_start_pk = get_common_arg_val<uint32_t>(11u + (bank_id >> 1));
    const uint32_t bank_start_n = (b_start_pk >> ((bank_id & 1u) << 4)) & 0xFFFFu;
    const uint32_t start_n = bank_start_n + local_t;

    uint32_t r_start = (m_rows >> 16) & 0x7FFFu;
    uint32_t r_end = m_rows & 0xFFFFu;
    if (r_end > TALL) {
        r_end = TALL;
    }
    if (r_start > r_end) {
        r_start = r_end;
    }

    constexpr uint32_t out_page_bytes = static_cast<uint32_t>(sizeof(MuseLmHeadOut));
    constexpr auto o_args = TensorAccessorArgs<3u>();
    const auto o_acc = TensorAccessor(o_args, out_addr, out_page_bytes);

    constexpr tt::CBIndex cb_w1 = tt::CBIndex::c_2;
    constexpr tt::CBIndex cb_w1_lo = tt::CBIndex::c_4;
    constexpr tt::CBIndex cb_out = tt::CBIndex::c_16;
    constexpr tt::CBIndex cb_top = tt::CBIndex::c_17;
    constexpr tt::CBIndex cb_gather = tt::CBIndex::c_18;
    constexpr tt::CBIndex cb_out_lm = tt::CBIndex::c_19;

    constexpr uint32_t n_init = (TOP1_ONLY != 0u) ? TALL : (TALL * 16u);
    constexpr uint32_t send_bytes = n_init * static_cast<uint32_t>(sizeof(MuseTop16Entry));
    constexpr uint32_t slot_stride = (TOP1_ONLY != 0u) ? ((TALL == 32u) ? 512u : ((TALL == 16u) ? 256u : 128u)) : ((TALL == 32u) ? 6144u : ((TALL == 16u) ? 3072u : 1536u));

    const uint32_t top_l1 = get_write_ptr(cb_top);
    const uint32_t gather_l1 = get_write_ptr(cb_gather);
    MuseTop16Entry* top = reinterpret_cast<MuseTop16Entry*>(top_l1);
    for (uint32_t i = 0u; i < n_init; ++i) {
        top[i].id = 0xFFFFFFFFu;
        top[i].key = -1;
        top[i].val_bf16 = 0xFF80u;
        top[i].pad = 0u;
    }
    mlm_fence_w(top_l1 + send_bytes - 4u);

    const uint32_t sem_done_addr = get_semaphore(sem_done_id);
    volatile tt_l1_ptr uint32_t* sem_done_ptr = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(sem_done_addr);

    const uint32_t b_tile_bytes = get_tile_size(cb_w1);
    const uint32_t b_lo_tbytes = (TWO_STAGE != 0u) ? 320u : b_tile_bytes;
    const uint32_t b_bank_off = local_t * kt_hi * b_tile_bytes;
    const uint32_t b_lo_bank_off = (TWO_STAGE != 0u) ? (local_t * kt_lo * b_lo_tbytes) : 0u;
    const uint32_t slot_tiles = block_k * sub_w;
    const uint32_t slot_bytes = slot_tiles * b_tile_bytes;
    const uint32_t slot_lo_bytes = slot_tiles * b_lo_tbytes;
    const uint32_t w_base = get_write_ptr(cb_w1);
    const uint32_t w_lo_base = (TWO_STAGE != 0u) ? get_write_ptr(cb_w1_lo) : 0u;
    const uint32_t k_step = block_k << 1;
    const uint32_t out_total = (n_tiles > 0u) ? ((n_tiles + sub_w - 1u) / sub_w) : 0u;

    uint32_t blk_boff = b_bank_off;
    uint32_t blk_lo_boff = b_lo_bank_off;
    uint32_t started = 0u;
    uint32_t handed = 0u;
    uint32_t slot_hi = 0u;
    uint32_t slot_lo = 0u;
    uint32_t inflight_hi = 0u;
    uint32_t inflight_lo = 0u;
    uint8_t q_is_lo[4] = {};
    uint32_t out_scanned = 0u;

    auto try_hand = [&]() {
        if (handed < started && noc_cmd_buf_ready(noc_index, read_cmd_buf) &&
            ncrisc_noc_read_with_transaction_id_flushed(noc_index, 1u + (handed % 12u))) {
            if constexpr (TWO_STAGE != 0u) {
                if (q_is_lo[handed & 3u] != 0u) {
                    cb_push_back(cb_w1_lo, slot_tiles);
                    --inflight_lo;
                } else {
                    cb_push_back(cb_w1, slot_tiles);
                    --inflight_hi;
                }
            } else {
                cb_push_back(cb_w1, slot_tiles);
                --inflight_hi;
            }
            ++handed;
        }
    };

    auto drain_one_out = [&]() {
        invalidate_l1_cache();
        uint32_t l1_read = get_read_ptr(cb_out);
        uint32_t b_ni = out_scanned * sub_w;
        uint32_t b_cur_w = (b_ni + sub_w <= n_tiles) ? sub_w : (n_tiles - b_ni);
        uint32_t b_base_col = (start_n + b_ni) << 5;
        if constexpr (TOP1_ONLY != 0u) {
            mlm_scan_block_top1<TALL>(l1_read, b_cur_w, b_base_col, vocab_unpadded, r_start, r_end, top);
        } else {
            mlm_scan_block_top16<TALL>(l1_read, b_cur_w, b_base_col, vocab_unpadded, r_start, r_end, top);
        }
        cb_pop_front(cb_out, sub_w);
        ++out_scanned;
    };

    uint32_t blk_idx = 0u;
    for (uint32_t ni = 0u; ni < n_tiles; ni += sub_w, ++blk_idx) {
        while (blk_idx >= out_scanned + 2u) {
            try_hand();
            if (out_scanned < out_total && cb_pages_available_at_front(cb_out, sub_w)) {
                drain_one_out();
            }
        }
        uint32_t cur_w = (ni + sub_w <= n_tiles) ? sub_w : (n_tiles - ni);
        for (uint32_t k0 = block_k; k0 < kt; k0 += k_step) {
            const bool is_lo = (TWO_STAGE != 0u) && (k0 >= kt_hi);
            const tt::CBIndex target_cb = is_lo ? cb_w1_lo : cb_w1;
            uint32_t cur_k = (k0 + block_k <= kt) ? block_k : (kt - k0);
            if constexpr (TWO_STAGE != 0u) {
                if (!is_lo && k0 + cur_k > kt_hi) {
                    cur_k = kt_hi - k0;
                }
            }
            while ((started - handed) >= 2u ||
                   !cb_pages_reservable_at_back(target_cb, ((is_lo ? inflight_lo : inflight_hi) + 1u) * slot_tiles)) {
                try_hand();
                if (out_scanned < blk_idx && cb_pages_available_at_front(cb_out, sub_w)) {
                    drain_one_out();
                }
            }
            while (!noc_cmd_buf_ready(noc_index, read_cmd_buf)) {
            }
            noc_async_read_set_trid(1u + (started % 12u));
            if constexpr (TWO_STAGE != 0u) {
                if (is_lo) {
                    uint32_t row_bytes = cur_w * b_lo_tbytes;
                    uint32_t dst = w_lo_base + slot_lo * slot_lo_bytes;
                    uint64_t b_noc = get_noc_addr_from_bank_id<true>(bank_id, b_lo_addr + blk_lo_boff + (k0 - kt_hi) * row_bytes);
                    noc_async_read(b_noc, dst, cur_k * row_bytes);
                    slot_lo ^= 1u;
                    q_is_lo[started & 3u] = 1u;
                    ++inflight_lo;
                } else {
                    uint32_t row_bytes = cur_w * b_tile_bytes;
                    uint32_t dst = w_base + slot_hi * slot_bytes;
                    uint64_t b_noc = get_noc_addr_from_bank_id<true>(bank_id, b_addr + blk_boff + k0 * row_bytes);
                    noc_async_read(b_noc, dst, cur_k * row_bytes);
                    slot_hi ^= 1u;
                    q_is_lo[started & 3u] = 0u;
                    ++inflight_hi;
                }
            } else {
                uint32_t row_bytes = cur_w * b_tile_bytes;
                uint32_t dst = w_base + slot_hi * slot_bytes;
                uint64_t b_noc = get_noc_addr_from_bank_id<true>(bank_id, b_addr + blk_boff + k0 * row_bytes);
                noc_async_read(b_noc, dst, cur_k * row_bytes);
                slot_hi ^= 1u;
                ++inflight_hi;
            }
            ++started;
        }
        blk_boff += kt_hi * cur_w * b_tile_bytes;
        if constexpr (TWO_STAGE != 0u) {
            blk_lo_boff += kt_lo * cur_w * b_lo_tbytes;
        }
    }

    while (handed < started || out_scanned < out_total) {
        try_hand();
        if (out_scanned < out_total && cb_pages_available_at_front(cb_out, sub_w)) {
            drain_one_out();
        }
    }
    noc_async_read_barrier();
    while (!noc_cmd_buf_ready(noc_index, read_cmd_buf)) {
    }
    noc_async_read_set_trid(0u);

    mlm_fence_w(top_l1 + send_bytes - 4u);

    if (core_idx != 0u) {
        uint64_t dst_noc = get_noc_addr(c0_x, c0_y, gather_l1 + core_idx * slot_stride);
        noc_async_write_one_packet(top_l1, dst_noc, send_bytes);
        noc_async_write_barrier();
        noc_semaphore_inc(get_noc_addr(c0_x, c0_y, sem_done_addr), 1u);
        noc_async_atomic_barrier();
        return;
    }

    if (n_active > 1u) {
        noc_semaphore_wait(sem_done_ptr, n_active - 1u);
        noc_semaphore_set(sem_done_ptr, 0u);
        mlm_fence_w(sem_done_addr);
        invalidate_l1_cache();
    }

    const uint32_t l1_out = get_write_ptr(cb_out_lm);
    MuseLmHeadOut* out = reinterpret_cast<MuseLmHeadOut*>(l1_out);

    if constexpr (TOP1_ONLY != 0u) {
        for (uint32_t ci = 1u; ci < rect_total; ++ci) {
            if (((get_common_arg_val<uint32_t>(W_TABLE_OFF + ci) >> 3) & 0xFFFu) == 0u) {
                continue;
            }
            const MuseTop16Entry* src = reinterpret_cast<const MuseTop16Entry*>(gather_l1 + ci * slot_stride);
            for (uint32_t r = r_start; r < r_end; ++r) {
                if (src[r].id != 0xFFFFFFFFu && mlm_entry_better(src[r], top[r])) {
                    top[r] = src[r];
                }
            }
        }
        for (uint32_t r = 0u; r < 32u; ++r) {
            if (r >= r_start && r < r_end && top[r].id != 0xFFFFFFFFu) {
                out->pred_toks[r] = static_cast<int32_t>(top[r].id);
            } else {
                out->pred_toks[r] = -1;
            }
        }
        mlm_fence_w(l1_out + 124u);
        noc_async_write(l1_out, o_acc.get_noc_addr(0u), 128u);
        noc_async_write_barrier();
        noc_async_atomic_barrier();
    } else {
        for (uint32_t ci = 1u; ci < rect_total; ++ci) {
            if (((get_common_arg_val<uint32_t>(W_TABLE_OFF + ci) >> 3) & 0xFFFu) == 0u) {
                continue;
            }
            const MuseTop16Entry* src = reinterpret_cast<const MuseTop16Entry*>(gather_l1 + ci * slot_stride);
            for (uint32_t r = r_start; r < r_end; ++r) {
                MuseTop16Entry* dst_row = top + (r << 4);
                const MuseTop16Entry* src_row = src + (r << 4);
                for (uint32_t j = 0u; j < 16u; ++j) {
                    if (src_row[j].id == 0xFFFFFFFFu) {
                        break;
                    }
                    mlm_merge_insert(dst_row, src_row[j]);
                }
            }
        }
        for (uint32_t r = 0u; r < 32u; ++r) {
            if (r >= r_start && r < r_end) {
                const MuseTop16Entry* row = top + (r << 4);
                out->pred_toks[r] = static_cast<int32_t>(row[0].id);
                for (uint32_t j = 0u; j < 16u; ++j) {
                    out->top16_ids[r][j] = static_cast<int32_t>(row[j].id);
                    out->top16_vals_bf16[r][j] = row[j].val_bf16;
                }
            } else {
                out->pred_toks[r] = -1;
                for (uint32_t j = 0u; j < 16u; ++j) {
                    out->top16_ids[r][j] = -1;
                    out->top16_vals_bf16[r][j] = 0u;
                }
            }
        }
        mlm_fence_w(l1_out + out_page_bytes - 4u);
        noc_async_write_page(0u, o_acc, l1_out);
        noc_async_write_barrier();
        noc_async_atomic_barrier();
    }
}

}

void kernel_main() {
    constexpr uint32_t top1_only = get_compile_time_arg_val(0);
    constexpr uint32_t tall = get_compile_time_arg_val(1);
    constexpr uint32_t two_stage = get_compile_time_arg_val(2);
    run_writer_muse_lm_head<top1_only, tall, two_stage>();
}
