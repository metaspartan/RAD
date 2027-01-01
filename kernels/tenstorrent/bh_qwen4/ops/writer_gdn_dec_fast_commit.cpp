#include <cstdint>
#include "api/dataflow/dataflow_api.h"

struct BhCtrlHeaderCommitW {
    uint32_t m_tokens;
    uint32_t pos0;
    uint32_t kv_len;
    uint32_t is_tree;
    uint32_t n_acc_prev;
    uint32_t ssm_in_slot;
    uint32_t ssm_out_slot;
    uint32_t ctrl_flags;
};

static inline void l1_fence_word_cw(uint32_t addr) {
    const uint32_t v = *reinterpret_cast<const volatile uint32_t*>(addr);
    asm volatile("addi zero, %0, 0" :: "r"(v) : "memory");
}

static inline void copy_cs256_row_to_cs256_cw(uint32_t src_256, uint32_t sr, uint32_t dst_256, uint32_t dr) {
    const uint32_t* s0 = reinterpret_cast<const uint32_t*>(src_256) + (sr << 3);
    const uint32_t* s1 = s0 + 32u;
    uint32_t* d0 = reinterpret_cast<uint32_t*>(dst_256) + (dr << 3);
    uint32_t* d1 = d0 + 32u;
    for (uint32_t c = 0u; c < 8u; ++c) {
        d0[c] = s0[c];
        d1[c] = s1[c];
    }
}

static inline void copy_tile8_row_to_cs256_cw(uint32_t src_512, uint32_t sr, uint32_t dst_256, uint32_t dr) {
    const uint32_t* s0 = reinterpret_cast<const uint32_t*>(src_512) + (sr << 3);
    const uint32_t* s1 = s0 + 64u;
    uint32_t* d0 = reinterpret_cast<uint32_t*>(dst_256) + (dr << 3);
    uint32_t* d1 = d0 + 32u;
    for (uint32_t c = 0u; c < 8u; ++c) {
        d0[c] = s0[c];
        d1[c] = s1[c];
    }
}

void kernel_main() {
    constexpr auto s_ctrl_args = TensorAccessorArgs<0>();
    constexpr auto s_raw_args = TensorAccessorArgs<s_ctrl_args.next_compile_time_args_offset()>();
    constexpr auto s_cs_args = TensorAccessorArgs<s_raw_args.next_compile_time_args_offset()>();

    uint32_t ctrl_addr = get_arg_val<uint32_t>(0);
    uint32_t raw_addr = get_arg_val<uint32_t>(1);
    uint32_t cs_addr = get_arg_val<uint32_t>(2);
    uint32_t start_tile = get_arg_val<uint32_t>(3);
    uint32_t num_tiles = get_arg_val<uint32_t>(4);

    if (num_tiles == 0u) {
        return;
    }

    const auto s_ctrl = TensorAccessor(s_ctrl_args, ctrl_addr);
    const auto s_raw = TensorAccessor(s_raw_args, raw_addr);
    const auto s_cs = TensorAccessor(s_cs_args, cs_addr);

    const uint32_t l1_ctrl = get_write_ptr(tt::CBIndex::c_3);
    const uint32_t l1_raw = get_write_ptr(tt::CBIndex::c_4);
    const uint32_t l1_cs_old = get_write_ptr(tt::CBIndex::c_5);
    const uint32_t l1_cs_new = get_write_ptr(tt::CBIndex::c_6);

    const uint64_t ctrl_noc0 = s_ctrl.get_noc_addr(0u);
    noc_async_read(ctrl_noc0, l1_ctrl, 64u);
    noc_async_read(ctrl_noc0 + 33152u, l1_ctrl + 64u, 160u);
    noc_async_read_barrier();
    invalidate_l1_cache();

    const BhCtrlHeaderCommitW* hdr = reinterpret_cast<const BhCtrlHeaderCommitW*>(l1_ctrl);
    const int32_t* prev_path = reinterpret_cast<const int32_t*>(l1_ctrl + 96u);
    uint32_t n_acc = hdr->n_acc_prev;
    if (n_acc == 0u) {
        return;
    }
    if (n_acc > 8u) {
        n_acc = 8u;
    }
    const uint32_t pos0 = hdr->pos0;

    uint32_t nodes[8];
    for (uint32_t s = 0u; s < n_acc; ++s) {
        nodes[s] = static_cast<uint32_t>(prev_path[s]) & 7u;
    }

    const uint32_t end_tile = start_tile + num_tiles;
    constexpr uint32_t kB = 8u;
    for (uint32_t t0 = start_tile; t0 < end_tile; t0 += kB) {
        uint32_t cur = end_tile - t0;
        if (cur > kB) {
            cur = kB;
        }
        for (uint32_t i = 0u; i < cur; ++i) {
            if (pos0 != 0u && n_acc < 3u) {
                uint64_t cs_noc = s_cs.get_noc_addr(t0 + i);
                uint32_t dst_old = l1_cs_old + (i << 8);
                noc_async_read(cs_noc, dst_old, 128u);
                noc_async_read(cs_noc + 512u, dst_old + 128u, 128u);
            }
            uint64_t raw_noc = s_raw.get_noc_addr(t0 + i);
            uint32_t dst_raw = l1_raw + (i << 9);
            noc_async_read(raw_noc, dst_raw, 256u);
            noc_async_read(raw_noc + 512u, dst_raw + 256u, 256u);
        }
        noc_async_read_barrier();
        invalidate_l1_cache();

        for (uint32_t i = 0u; i < cur; ++i) {
            uint32_t dst_addr = l1_cs_new + (i << 8);
            uint32_t* zp = reinterpret_cast<uint32_t*>(dst_addr);
            for (uint32_t k = 0u; k < 64u; ++k) {
                zp[k] = 0u;
            }
            uint32_t old_addr = l1_cs_old + (i << 8);
            uint32_t raw_addr_i = l1_raw + (i << 9);
            for (uint32_t tap = 0u; tap < 3u; ++tap) {
                int32_t idx = static_cast<int32_t>(n_acc) - 3 + static_cast<int32_t>(tap);
                if (idx < 0) {
                    if (pos0 != 0u) {
                        copy_cs256_row_to_cs256_cw(old_addr, static_cast<uint32_t>(idx + 3), dst_addr, tap);
                    }
                } else {
                    copy_tile8_row_to_cs256_cw(raw_addr_i, nodes[static_cast<uint32_t>(idx)], dst_addr, tap);
                }
            }
            l1_fence_word_cw(dst_addr + 252u);
            uint64_t cs_noc = s_cs.get_noc_addr(t0 + i);
            noc_async_write(dst_addr, cs_noc, 128u);
            noc_async_write(dst_addr + 128u, cs_noc + 512u, 128u);
        }
        noc_async_writes_flushed();
    }
    noc_async_write_barrier();
}
