#include <cstdint>
#include "api/dataflow/dataflow_api.h"
#include "../bh_qwen4_layout.hpp"

namespace {

FORCE_INLINE void l1_fence_lm(uint32_t addr) {
    const uint32_t v = *reinterpret_cast<const volatile uint32_t*>(addr);
    asm volatile("addi zero, %0, 0" :: "r"(v) : "memory");
}

FORCE_INLINE int32_t bf16_ukey_s32(uint32_t u) {
    uint32_t mask = static_cast<uint32_t>(-static_cast<int32_t>(u >> 15));
    return static_cast<int32_t>((u ^ (mask | 0x8000u)) & 0xFFFFu);
}

FORCE_INLINE bool entry_better_lm(const BhTop16Entry& a, const BhTop16Entry& b) {
    if (a.key != b.key) {
        return a.key > b.key;
    }
    return a.id < b.id;
}

static inline void top16_insert_lm(BhTop16Entry* row, uint32_t col_id, int32_t key, uint16_t val) {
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

static inline void merge_insert_lm(BhTop16Entry* row, const BhTop16Entry& e) {
    if (!entry_better_lm(e, row[15])) {
        return;
    }
    uint32_t pos = 15u;
    while (pos > 0u && entry_better_lm(e, row[pos - 1u])) {
        row[pos] = row[pos - 1u];
        --pos;
    }
    row[pos] = e;
}

template <uint32_t TALL>
static inline void scan_block_top1(
    uint32_t l1_read,
    uint32_t cur_w,
    uint32_t block_base_col,
    uint32_t vocab_unpadded,
    uint32_t r_start,
    uint32_t r_end,
    uint32_t skip_anchor4,
    BhTop16Entry* top
) {
    if (block_base_col >= vocab_unpadded || r_start >= r_end) {
        return;
    }
    constexpr uint32_t TILE_SHIFT = (TALL == 32u) ? 11u : ((TALL == 16u) ? 10u : 9u);
    constexpr uint32_t FACE1_U16 = (TALL == 8u) ? 128u : 256u;
    for (uint32_t r = r_start; r < r_end; ++r) {
        if (skip_anchor4 != 0u && (r & 3u) == 0u) {
            continue;
        }
        BhTop16Entry* best = top + r;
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
                    int32_t k0 = bf16_ukey_s32(u0);
                    if (k0 > bk) {
                        bk = k0;
                        bid = base_col + (p << 1);
                        bv = static_cast<uint16_t>(u0);
                    }
                    uint32_t u1 = w >> 16;
                    int32_t k1 = bf16_ukey_s32(u1);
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
                    int32_t k0 = bf16_ukey_s32(u0);
                    if (k0 > bk) {
                        bk = k0;
                        bid = base1 + (p << 1);
                        bv = static_cast<uint16_t>(u0);
                    }
                    uint32_t u1 = w >> 16;
                    int32_t k1 = bf16_ukey_s32(u1);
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
                    int32_t k = bf16_ukey_s32(u);
                    if (k > bk) {
                        bk = k;
                        bid = base_col + c;
                        bv = u;
                    }
                }
                for (uint32_t c = 0u; c < c1_end; ++c) {
                    uint16_t u = tile[row_off1 + c];
                    int32_t k = bf16_ukey_s32(u);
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
static inline void scan_block_top16(
    uint32_t l1_read,
    uint32_t cur_w,
    uint32_t block_base_col,
    uint32_t vocab_unpadded,
    uint32_t r_start,
    uint32_t r_end,
    uint32_t skip_anchor4,
    BhTop16Entry* top
) {
    if (block_base_col >= vocab_unpadded || r_start >= r_end) {
        return;
    }
    constexpr uint32_t TILE_SHIFT = (TALL == 32u) ? 11u : ((TALL == 16u) ? 10u : 9u);
    constexpr uint32_t FACE1_U16 = (TALL == 8u) ? 128u : 256u;
    for (uint32_t r = r_start; r < r_end; ++r) {
        if (skip_anchor4 != 0u && (r & 3u) == 0u) {
            continue;
        }
        BhTop16Entry* row = top + (r << 4);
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
                    int32_t k0 = bf16_ukey_s32(u0);
                    if (k0 > thresh) {
                        top16_insert_lm(row, base_col + (p << 1), k0, static_cast<uint16_t>(u0));
                        thresh = row[15].key;
                    }
                    uint32_t u1 = w >> 16;
                    int32_t k1 = bf16_ukey_s32(u1);
                    if (k1 > thresh) {
                        top16_insert_lm(row, base_col + (p << 1) + 1u, k1, static_cast<uint16_t>(u1));
                        thresh = row[15].key;
                    }
                }
                const uint32_t* f1 = reinterpret_cast<const uint32_t*>(tile + row_off1);
                uint32_t base1 = base_col + 16u;
                for (uint32_t p = 0u; p < 8u; ++p) {
                    uint32_t w = f1[p];
                    uint32_t u0 = w & 0xFFFFu;
                    int32_t k0 = bf16_ukey_s32(u0);
                    if (k0 > thresh) {
                        top16_insert_lm(row, base1 + (p << 1), k0, static_cast<uint16_t>(u0));
                        thresh = row[15].key;
                    }
                    uint32_t u1 = w >> 16;
                    int32_t k1 = bf16_ukey_s32(u1);
                    if (k1 > thresh) {
                        top16_insert_lm(row, base1 + (p << 1) + 1u, k1, static_cast<uint16_t>(u1));
                        thresh = row[15].key;
                    }
                }
            } else {
                uint32_t c_end = vocab_unpadded - base_col;
                uint32_t c0_end = (c_end > 16u) ? 16u : c_end;
                uint32_t c1_end = (c_end > 16u) ? (c_end - 16u) : 0u;
                for (uint32_t c = 0u; c < c0_end; ++c) {
                    uint16_t u = tile[row_off0 + c];
                    int32_t k = bf16_ukey_s32(u);
                    if (k > thresh) {
                        top16_insert_lm(row, base_col + c, k, u);
                        thresh = row[15].key;
                    }
                }
                for (uint32_t c = 0u; c < c1_end; ++c) {
                    uint16_t u = tile[row_off1 + c];
                    int32_t k = bf16_ukey_s32(u);
                    if (k > thresh) {
                        top16_insert_lm(row, base_col + 16u + c, k, u);
                        thresh = row[15].key;
                    }
                }
            }
        }
    }
}

template <uint32_t TOP1_ONLY, uint32_t TALL, uint32_t SPLIT_MODE>
static inline void run_writer_lm_head8() {
    static_assert(TALL == 8u || TALL == 16u || TALL == 32u);
    constexpr uint32_t LO_OFF = (SPLIT_MODE != 0u) ? 1u : 0u;
    constexpr uint32_t W_TABLE_OFF = 15u + LO_OFF;

    const uint32_t b_addr = get_common_arg_val<uint32_t>(0);
    const uint32_t b_lo_addr = (SPLIT_MODE != 0u) ? get_common_arg_val<uint32_t>(1) : 0u;
    const uint32_t kt = get_common_arg_val<uint32_t>(1u + LO_OFF);
    const uint32_t sub_w = get_common_arg_val<uint32_t>(2u + LO_OFF);
    const uint32_t block_k = get_common_arg_val<uint32_t>(3u + LO_OFF);
    const uint32_t rect_w = get_common_arg_val<uint32_t>(4u + LO_OFF);
    const uint32_t rect_total = get_common_arg_val<uint32_t>(5u + LO_OFF);
    const uint32_t n_active = get_common_arg_val<uint32_t>(6u + LO_OFF);
    const uint32_t m_rows = get_common_arg_val<uint32_t>(7u + LO_OFF);
    const uint32_t vocab_unpadded = get_common_arg_val<uint32_t>(8u + LO_OFF);
    const uint32_t out_addr = get_common_arg_val<uint32_t>(9u + LO_OFF);
    const uint32_t c0_sem_pk = get_common_arg_val<uint32_t>(10u + LO_OFF);
    const uint32_t c0_x = c0_sem_pk & 0xFFu;
    const uint32_t c0_y = (c0_sem_pk >> 8) & 0xFFu;
    const uint32_t sem_done_id = (c0_sem_pk >> 16) & 0xFFu;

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

    const uint32_t b_start_pk = get_common_arg_val<uint32_t>(11u + LO_OFF + (bank_id >> 1));
    const uint32_t bank_start_n = (b_start_pk >> ((bank_id & 1u) << 4)) & 0xFFFFu;
    const uint32_t start_n = bank_start_n + local_t;

    const uint32_t skip_anchor4 = m_rows >> 31;
    uint32_t r_start = (m_rows >> 16) & 0x7FFFu;
    uint32_t r_end = m_rows & 0xFFFFu;
    if (r_end > TALL) {
        r_end = TALL;
    }
    if (r_start > r_end) {
        r_start = r_end;
    }

    constexpr uint32_t out_page_bytes = static_cast<uint32_t>(sizeof(BhLmHeadOut));
    constexpr auto o_args = TensorAccessorArgs<3u>();
    const auto o_acc = TensorAccessor(o_args, out_addr, out_page_bytes);

    constexpr tt::CBIndex cb_w1 = tt::CBIndex::c_2;
    constexpr tt::CBIndex cb_w1_lo = tt::CBIndex::c_4;
    constexpr tt::CBIndex cb_out = tt::CBIndex::c_16;
    constexpr tt::CBIndex cb_top = tt::CBIndex::c_17;
    constexpr tt::CBIndex cb_gather = tt::CBIndex::c_18;
    constexpr tt::CBIndex cb_out_lm = tt::CBIndex::c_19;

    constexpr uint32_t n_init = (TOP1_ONLY != 0u) ? TALL : (TALL * 16u);
    constexpr uint32_t send_bytes = n_init * static_cast<uint32_t>(sizeof(BhTop16Entry));
    constexpr uint32_t slot_stride = (TOP1_ONLY != 0u) ? ((TALL == 32u) ? 512u : ((TALL == 16u) ? 256u : 128u)) : ((TALL == 32u) ? 6144u : ((TALL == 16u) ? 3072u : 1536u));

    const uint32_t top_l1 = get_write_ptr(cb_top);
    const uint32_t gather_l1 = get_write_ptr(cb_gather);
    BhTop16Entry* top = reinterpret_cast<BhTop16Entry*>(top_l1);
    for (uint32_t i = 0u; i < n_init; ++i) {
        top[i].id = 0xFFFFFFFFu;
        top[i].key = -1;
        top[i].val_bf16 = 0xFF80u;
        top[i].pad = 0u;
    }
    l1_fence_lm(top_l1 + send_bytes - 4u);

    const uint32_t sem_done_addr = get_semaphore(sem_done_id);
    volatile tt_l1_ptr uint32_t* sem_done_ptr = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(sem_done_addr);

    const uint32_t b_tile_bytes = get_tile_size(cb_w1);
    const uint32_t b_lo_tile_bytes = (SPLIT_MODE != 0u) ? get_tile_size(cb_w1_lo) : b_tile_bytes;
    const uint32_t kt_hi = (SPLIT_MODE != 0u) ? 16u : kt;
    const uint32_t kt_lo = (SPLIT_MODE != 0u && kt > 16u) ? (kt - 16u) : 0u;
    const uint32_t b_bank_off = (SPLIT_MODE == 2u) ? 0u : (local_t * kt_hi * b_tile_bytes);
    const uint32_t b_lo_bank_off = (SPLIT_MODE == 2u) ? 0u : (local_t * kt_lo * b_lo_tile_bytes);
    const uint32_t slot_tiles = block_k * sub_w;
    const uint32_t slot_bytes = slot_tiles * b_tile_bytes;
    const uint32_t slot_lo_bytes = slot_tiles * b_lo_tile_bytes;
    const uint32_t w_base = get_write_ptr(cb_w1);
    const uint32_t w_lo_base = (SPLIT_MODE != 0u) ? get_write_ptr(cb_w1_lo) : 0u;
    const uint32_t k_step = block_k << 1;
    const uint32_t out_total = (n_tiles > 0u) ? ((n_tiles + sub_w - 1u) / sub_w) : 0u;

    uint32_t blk_boff = b_bank_off;
    uint32_t blk_lo_off = b_lo_bank_off;
    uint32_t started = 0u;
    uint32_t handed = 0u;
    uint32_t slot = 0u;
    uint32_t slot_lo = 0u;
    uint8_t inflight_lo[4] = {};
    uint32_t out_scanned = 0u;

    auto push_handed = [&]() {
        if (SPLIT_MODE != 0u && inflight_lo[handed & 3u] != 0u) {
            cb_push_back(cb_w1_lo, slot_tiles);
        } else {
            cb_push_back(cb_w1, slot_tiles);
        }
        ++handed;
    };

    auto drain_one_out = [&]() {
        invalidate_l1_cache();
        uint32_t l1_read = get_read_ptr(cb_out);
        uint32_t b_ni = out_scanned * sub_w;
        uint32_t b_cur_w = (b_ni + sub_w <= n_tiles) ? sub_w : (n_tiles - b_ni);
        uint32_t b_base_col = (start_n + b_ni) << 5;
        if constexpr (TOP1_ONLY != 0u) {
            scan_block_top1<TALL>(l1_read, b_cur_w, b_base_col, vocab_unpadded, r_start, r_end, skip_anchor4, top);
        } else {
            scan_block_top16<TALL>(l1_read, b_cur_w, b_base_col, vocab_unpadded, r_start, r_end, skip_anchor4, top);
        }
        cb_pop_front(cb_out, sub_w);
        ++out_scanned;
    };

    uint32_t blk_idx = 0u;
    for (uint32_t ni = 0u; ni < n_tiles; ni += sub_w, ++blk_idx) {
        while (blk_idx >= out_scanned + 2u) {
            if (handed < started && noc_cmd_buf_ready(noc_index, read_cmd_buf) &&
                ncrisc_noc_read_with_transaction_id_flushed(noc_index, 1u + (handed & 1u))) {
                push_handed();
            }
            if (out_scanned < out_total && cb_pages_available_at_front(cb_out, sub_w)) {
                drain_one_out();
            }
        }
        uint32_t cur_w = (ni + sub_w <= n_tiles) ? sub_w : (n_tiles - ni);
        for (uint32_t k0 = block_k; k0 < kt; k0 += k_step) {
            uint32_t cur_k = (k0 + block_k <= kt) ? block_k : (kt - k0);
            const bool is_lo = (SPLIT_MODE != 0u && k0 >= 16u);
            tt::CBIndex target_cb = is_lo ? cb_w1_lo : cb_w1;
            while ((started - handed) >= 2u ||
                   !cb_pages_reservable_at_back(target_cb, (started - handed + 1u) * slot_tiles)) {
                if (handed < started && noc_cmd_buf_ready(noc_index, read_cmd_buf) &&
                    ncrisc_noc_read_with_transaction_id_flushed(noc_index, 1u + (handed & 1u))) {
                    push_handed();
                }
                if (out_scanned < blk_idx && cb_pages_available_at_front(cb_out, sub_w)) {
                    drain_one_out();
                }
            }
            while (!noc_cmd_buf_ready(noc_index, read_cmd_buf)) {
            }
            uint32_t tb = is_lo ? b_lo_tile_bytes : b_tile_bytes;
            uint32_t row_bytes = cur_w * tb;
            uint32_t dst = is_lo ? (w_lo_base + slot_lo * slot_lo_bytes) : (w_base + slot * slot_bytes);
            uint32_t bytes = cur_k * row_bytes;
            uint32_t src_off = is_lo ? (b_lo_addr + blk_lo_off + (k0 - 16u) * row_bytes) : (b_addr + blk_boff + k0 * row_bytes);
            uint64_t b_noc = (SPLIT_MODE == 2u) ? get_noc_addr(src_off) : get_noc_addr_from_bank_id<true>(bank_id, src_off);
            noc_async_read_set_trid(1u + (started & 1u));
            noc_async_read(b_noc, dst, bytes);
            inflight_lo[started & 3u] = is_lo ? 1u : 0u;
            if (is_lo) {
                slot_lo ^= 1u;
            } else {
                slot ^= 1u;
            }
            ++started;
        }
        blk_boff += kt_hi * cur_w * b_tile_bytes;
        blk_lo_off += kt_lo * cur_w * b_lo_tile_bytes;
    }

    while (handed < started || out_scanned < out_total) {
        if (handed < started && noc_cmd_buf_ready(noc_index, read_cmd_buf) &&
            ncrisc_noc_read_with_transaction_id_flushed(noc_index, 1u + (handed & 1u))) {
            push_handed();
        }
        if (out_scanned < out_total && cb_pages_available_at_front(cb_out, sub_w)) {
            drain_one_out();
        }
    }
    noc_async_read_barrier();
    while (!noc_cmd_buf_ready(noc_index, read_cmd_buf)) {
    }
    noc_async_read_set_trid(0u);

    l1_fence_lm(top_l1 + send_bytes - 4u);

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
        l1_fence_lm(sem_done_addr);
        invalidate_l1_cache();
    }

    const uint32_t l1_out = get_write_ptr(cb_out_lm);
    BhLmHeadOut* out = reinterpret_cast<BhLmHeadOut*>(l1_out);

    if constexpr (TOP1_ONLY != 0u) {
        for (uint32_t ci = 1u; ci < rect_total; ++ci) {
            if (((get_common_arg_val<uint32_t>(W_TABLE_OFF + ci) >> 3) & 0xFFFu) == 0u) {
                continue;
            }
            const BhTop16Entry* src = reinterpret_cast<const BhTop16Entry*>(gather_l1 + ci * slot_stride);
            for (uint32_t r = r_start; r < r_end; ++r) {
                if (skip_anchor4 != 0u && (r & 3u) == 0u) {
                    continue;
                }
                if (src[r].id != 0xFFFFFFFFu && entry_better_lm(src[r], top[r])) {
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
        l1_fence_lm(l1_out + 124u);
        noc_async_write(l1_out, o_acc.get_noc_addr(0u), 128u);
        noc_async_write_barrier();
        noc_async_atomic_barrier();
    } else {
        for (uint32_t ci = 1u; ci < rect_total; ++ci) {
            if (((get_common_arg_val<uint32_t>(W_TABLE_OFF + ci) >> 3) & 0xFFFu) == 0u) {
                continue;
            }
            const BhTop16Entry* src = reinterpret_cast<const BhTop16Entry*>(gather_l1 + ci * slot_stride);
            for (uint32_t r = r_start; r < r_end; ++r) {
                if (skip_anchor4 != 0u && (r & 3u) == 0u) {
                    continue;
                }
                BhTop16Entry* dst_row = top + (r << 4);
                const BhTop16Entry* src_row = src + (r << 4);
                for (uint32_t j = 0u; j < 16u; ++j) {
                    if (src_row[j].id == 0xFFFFFFFFu) {
                        break;
                    }
                    merge_insert_lm(dst_row, src_row[j]);
                }
            }
        }
        for (uint32_t r = 0u; r < 32u; ++r) {
            if (r >= r_start && r < r_end) {
                const BhTop16Entry* row = top + (r << 4);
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
        l1_fence_lm(l1_out + out_page_bytes - 4u);
        noc_async_write_page(0u, o_acc, l1_out);
        noc_async_write_barrier();
        noc_async_atomic_barrier();
    }
}

}

void kernel_main() {
    constexpr uint32_t top1_only = get_compile_time_arg_val(0);
    constexpr uint32_t tall = get_compile_time_arg_val(1);
    constexpr uint32_t split_mode = get_compile_time_arg_val(2);
    run_writer_lm_head8<top1_only, tall, split_mode>();
}
