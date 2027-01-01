#include <cstdint>
#include "api/dataflow/dataflow_api.h"

namespace {

FORCE_INLINE void l1_fence_dgu_w(uint32_t addr) {
    const uint32_t v = *reinterpret_cast<const volatile uint32_t*>(addr);
    asm volatile("addi zero, %0, 0" :: "r"(v) : "memory");
}

FORCE_INLINE void zero_scratch_slots_dgu(uint32_t scr_base, uint32_t n_slots) {
    uint32_t* p = reinterpret_cast<uint32_t*>(scr_base);
    uint32_t n_words = n_slots << 9;
    for (uint32_t i = 0u; i < n_words; ++i) {
        p[i] = 0u;
    }
    l1_fence_dgu_w(scr_base + (n_words << 2) - 4u);
}

template <uint32_t TALL>
FORCE_INLINE void expand_bf16_tall_to_32_prezero_dgu(uint32_t src, uint32_t dst_2048) {
    const uint32_t* s = reinterpret_cast<const uint32_t*>(src);
    uint32_t* d = reinterpret_cast<uint32_t*>(dst_2048);
    if constexpr (TALL == 16u) {
        for (uint32_t i = 0u; i < 256u; ++i) {
            d[i] = s[i];
        }
        l1_fence_dgu_w(dst_2048 + 1020u);
    } else {
        for (uint32_t i = 0u; i < 64u; ++i) {
            d[i] = s[i];
            d[128u + i] = s[64u + i];
        }
        l1_fence_dgu_w(dst_2048 + 764u);
    }
}

FORCE_INLINE void issue_dram_read_dgu_w(uint64_t src_noc, uint32_t dst, uint32_t bytes) {
    if (bytes <= NOC_MAX_BURST_SIZE) {
        noc_async_read_one_packet(src_noc, dst, bytes);
    } else {
        noc_async_read(src_noc, dst, bytes);
    }
}

template <uint32_t CB_W_SLOTS, uint32_t TALL>
static inline void run_writer_ds_gu8() {
    static_assert(CB_W_SLOTS >= 2u && CB_W_SLOTS <= 8u && ((CB_W_SLOTS & (CB_W_SLOTS - 1u)) == 0u));
    static_assert(TALL == 8u || TALL == 16u || TALL == 32u);
    constexpr uint32_t SLOT_MASK = CB_W_SLOTS - 1u;
    constexpr uint32_t OUT_TILE_BYTES = (TALL == 32u) ? 2048u : ((TALL == 16u) ? 1024u : 512u);

    uint32_t b_addr = get_arg_val<uint32_t>(0);
    uint32_t bank_id = get_arg_val<uint32_t>(1);
    uint32_t b_bank_off = get_arg_val<uint32_t>(2);
    uint32_t kt = get_arg_val<uint32_t>(3);
    uint32_t start_n = get_arg_val<uint32_t>(4);
    uint32_t n_pairs = get_arg_val<uint32_t>(5);
    uint32_t block_k = get_arg_val<uint32_t>(6);
    uint32_t out_addr = get_arg_val<uint32_t>(7);

    if (n_pairs == 0u || kt == 0u) {
        return;
    }

    constexpr auto o_args = TensorAccessorArgs<2u>();
    const auto o_acc = TensorAccessor(o_args, out_addr, 2048u);

    constexpr tt::CBIndex cb_w1 = tt::CBIndex::c_2;
    constexpr tt::CBIndex cb_scr = tt::CBIndex::c_15;
    constexpr tt::CBIndex cb_out = tt::CBIndex::c_16;

    const uint32_t scr_base = get_write_ptr(cb_scr);
    if constexpr (TALL != 32u) {
        zero_scratch_slots_dgu(scr_base, 2u);
    }

    const uint32_t b_tile_bytes = get_tile_size(cb_w1);
    const uint32_t slot_tiles = block_k << 2;
    const uint32_t slot_bytes = slot_tiles * b_tile_bytes;
    const uint32_t row_bytes = b_tile_bytes << 2;
    const uint32_t w_base = get_write_ptr(cb_w1);
    const uint32_t k_step = block_k << 1;

    uint32_t pair_boff = b_bank_off;
    uint32_t started = 0u;
    uint32_t handed = 0u;
    uint32_t slot = 0u;
    uint32_t out_drained = 0u;

    auto drain_one_out = [&]() {
        uint32_t l1_read = get_read_ptr(cb_out);
        uint32_t g0 = start_n + (out_drained << 1);
        if constexpr (TALL == 32u) {
            noc_async_write_page(g0, o_acc, l1_read);
            noc_async_write_page(g0 + 1u, o_acc, l1_read + 2048u);
        } else {
            invalidate_l1_cache();
            expand_bf16_tall_to_32_prezero_dgu<TALL>(l1_read, scr_base);
            noc_async_write_page(g0, o_acc, scr_base);
            expand_bf16_tall_to_32_prezero_dgu<TALL>(l1_read + OUT_TILE_BYTES, scr_base + 2048u);
            noc_async_write_page(g0 + 1u, o_acc, scr_base + 2048u);
        }
        noc_async_writes_flushed();
        cb_pop_front(cb_out, 2u);
        ++out_drained;
    };

    for (uint32_t pi = 0u; pi < n_pairs; ++pi) {
        while (pi >= out_drained + 2u) {
            if (handed < started && noc_cmd_buf_ready(noc_index, read_cmd_buf) &&
                ncrisc_noc_read_with_transaction_id_flushed(noc_index, 1u + (handed & SLOT_MASK))) {
                cb_push_back(cb_w1, slot_tiles);
                ++handed;
            }
            if (out_drained < n_pairs && cb_pages_available_at_front(cb_out, 2u)) {
                drain_one_out();
            }
        }
        for (uint32_t k0 = block_k; k0 < kt; k0 += k_step) {
            uint32_t cur_k = (k0 + block_k <= kt) ? block_k : (kt - k0);
            while ((started - handed) >= CB_W_SLOTS ||
                   !cb_pages_reservable_at_back(cb_w1, (started - handed + 1u) * slot_tiles)) {
                if (handed < started && noc_cmd_buf_ready(noc_index, read_cmd_buf) &&
                    ncrisc_noc_read_with_transaction_id_flushed(noc_index, 1u + (handed & SLOT_MASK))) {
                    cb_push_back(cb_w1, slot_tiles);
                    ++handed;
                }
                if (out_drained < n_pairs && cb_pages_available_at_front(cb_out, 2u)) {
                    drain_one_out();
                }
            }
            while (!noc_cmd_buf_ready(noc_index, read_cmd_buf)) {
            }
            uint32_t dst = w_base + slot * slot_bytes;
            uint32_t bytes = cur_k * row_bytes;
            uint64_t b_noc = get_noc_addr_from_bank_id<true>(bank_id, b_addr + pair_boff + k0 * row_bytes);
            noc_async_read_set_trid(1u + (started & SLOT_MASK));
            issue_dram_read_dgu_w(b_noc, dst, bytes);
            slot = (slot + 1u) & SLOT_MASK;
            ++started;
        }
        pair_boff += kt * row_bytes;
    }

    while (handed < started || out_drained < n_pairs) {
        if (handed < started && noc_cmd_buf_ready(noc_index, read_cmd_buf) &&
            ncrisc_noc_read_with_transaction_id_flushed(noc_index, 1u + (handed & SLOT_MASK))) {
            cb_push_back(cb_w1, slot_tiles);
            ++handed;
        }
        if (out_drained < n_pairs && cb_pages_available_at_front(cb_out, 2u)) {
            drain_one_out();
        }
    }

    noc_async_read_barrier();
    while (!noc_cmd_buf_ready(noc_index, read_cmd_buf)) {
    }
    noc_async_read_set_trid(0u);
    noc_async_write_barrier();
    noc_async_atomic_barrier();
}

}

void kernel_main() {
    constexpr uint32_t cb_w_slots = get_compile_time_arg_val(0);
    constexpr uint32_t tall = get_compile_time_arg_val(1);
    run_writer_ds_gu8<cb_w_slots, tall>();
}
