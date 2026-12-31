#include <cstdint>
#include "api/dataflow/dataflow_api.h"
#include "../bh_qwen4_layout.hpp"

static inline bool entry_better(const BhTop16Entry& a, const BhTop16Entry& b) {
    if (a.key != b.key) {
        return a.key > b.key;
    }
    return a.id < b.id;
}

static inline void merge_insert(BhTop16Entry* row, const BhTop16Entry& e) {
    if (!entry_better(e, row[15])) {
        return;
    }
    uint32_t pos = 15u;
    while (pos > 0u && entry_better(e, row[pos - 1u])) {
        row[pos] = row[pos - 1u];
        --pos;
    }
    row[pos] = e;
}

void kernel_main() {
    uint32_t partial_addr = get_arg_val<uint32_t>(0);
    uint32_t out_addr = get_arg_val<uint32_t>(1);
    uint32_t n_cores = get_arg_val<uint32_t>(2);
    uint32_t m_rows = get_arg_val<uint32_t>(3);

    constexpr uint32_t top1_only = get_compile_time_arg_val(0);

    uint32_t r_start = m_rows >> 16;
    uint32_t r_end = m_rows & 0xFFFFu;
    if (r_end > 32u) {
        r_end = 32u;
    }
    if (r_start > r_end) {
        r_start = r_end;
    }

    constexpr uint32_t partial_page_bytes = (top1_only != 0u)
        ? BH_LM_TOP1_PAGE_BYTES
        : static_cast<uint32_t>(sizeof(BhTop16Entry) * 32u * 16u);
    constexpr uint32_t out_page_bytes = static_cast<uint32_t>(sizeof(BhLmHeadOut));

    constexpr auto p_args = TensorAccessorArgs<1>();
    const auto p_acc = TensorAccessor(p_args, partial_addr, partial_page_bytes);
    constexpr auto o_args = TensorAccessorArgs<p_args.next_compile_time_args_offset()>();
    const auto o_acc = TensorAccessor(o_args, out_addr, out_page_bytes);

    constexpr tt::CBIndex cb_in = tt::CBIndex::c_0;
    constexpr tt::CBIndex cb_top = tt::CBIndex::c_1;
    constexpr tt::CBIndex cb_out = tt::CBIndex::c_16;

    uint32_t l1_in = get_write_ptr(cb_in);
    uint32_t l1_top = get_write_ptr(cb_top);
    uint32_t l1_out = get_write_ptr(cb_out);

    if constexpr (top1_only != 0u) {
        BhTop16Entry* best = reinterpret_cast<BhTop16Entry*>(l1_top);
        for (uint32_t r = 0u; r < 32u; ++r) {
            best[r].id = 0xFFFFFFFFu;
            best[r].key = -0x7FFFFFFF;
            best[r].val_bf16 = 0xFF80u;
            best[r].pad = 0u;
        }
        uint32_t lim = (n_cores <= 64u) ? n_cores : 64u;
        for (uint32_t bi = 0u; bi < lim; ++bi) {
            noc_async_read_page(bi, p_acc, l1_in + bi * partial_page_bytes);
        }
        noc_async_read_barrier();
        for (uint32_t bi = 0u; bi < lim; ++bi) {
            const BhTop16Entry* src = reinterpret_cast<const BhTop16Entry*>(l1_in + bi * partial_page_bytes);
            for (uint32_t r = r_start; r < r_end; ++r) {
                if (src[r].id != 0xFFFFFFFFu && entry_better(src[r], best[r])) {
                    best[r] = src[r];
                }
            }
        }
        BhLmHeadOut* out = reinterpret_cast<BhLmHeadOut*>(l1_out);
        for (uint32_t r = 0u; r < 32u; ++r) {
            if (r >= r_start && r < r_end) {
                out->pred_toks[r] = static_cast<int32_t>(best[r].id);
            } else {
                out->pred_toks[r] = -1;
            }
        }
        const uint32_t f_out = *reinterpret_cast<const volatile uint32_t*>(l1_out + 124u);
        asm volatile("addi zero, %0, 0" :: "r"(f_out) : "memory");
        noc_async_write(l1_out, o_acc.get_noc_addr(0u), 128u);
        noc_async_write_barrier();
        return;
    }

    BhTop16Entry* merged = reinterpret_cast<BhTop16Entry*>(l1_top);
    for (uint32_t i = 0u; i < 32u * 16u; ++i) {
        merged[i].id = 0xFFFFFFFFu;
        merged[i].key = -0x7FFFFFFF;
        merged[i].val_bf16 = 0xFF80u;
        merged[i].pad = 0u;
    }

    constexpr uint32_t kBatch = 8u;
    for (uint32_t c0 = 0u; c0 < n_cores; c0 += kBatch) {
        uint32_t cnt = (c0 + kBatch <= n_cores) ? kBatch : (n_cores - c0);
        for (uint32_t bi = 0u; bi < cnt; ++bi) {
            noc_async_read_page(c0 + bi, p_acc, l1_in + bi * partial_page_bytes);
        }
        noc_async_read_barrier();
        for (uint32_t bi = 0u; bi < cnt; ++bi) {
            const BhTop16Entry* in_entries = reinterpret_cast<const BhTop16Entry*>(l1_in + bi * partial_page_bytes);
            for (uint32_t r = r_start; r < r_end; ++r) {
                BhTop16Entry* dst_row = merged + (r << 4);
                const BhTop16Entry* src_row = in_entries + (r << 4);
                for (uint32_t j = 0u; j < 16u; ++j) {
                    if (src_row[j].id == 0xFFFFFFFFu) {
                        break;
                    }
                    merge_insert(dst_row, src_row[j]);
                }
            }
        }
    }

    BhLmHeadOut* out = reinterpret_cast<BhLmHeadOut*>(l1_out);
    for (uint32_t r = 0u; r < 32u; ++r) {
        if (r >= r_start && r < r_end) {
            const BhTop16Entry* row = merged + (r << 4);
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

    noc_async_write_page(0u, o_acc, l1_out);
    noc_async_write_barrier();
}
