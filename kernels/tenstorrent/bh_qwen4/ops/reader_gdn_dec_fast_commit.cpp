#include <cstdint>
#include "api/dataflow/dataflow_api.h"

struct BhCtrlHeaderCommitR {
    uint32_t m_tokens;
    uint32_t pos0;
    uint32_t kv_len;
    uint32_t is_tree;
    uint32_t n_acc_prev;
    uint32_t ssm_in_slot;
    uint32_t ssm_out_slot;
    uint32_t ctrl_flags;
};

static inline void l1_fence_word_cr(uint32_t addr) {
    const uint32_t v = *reinterpret_cast<const volatile uint32_t*>(addr);
    asm volatile("addi zero, %0, 0" :: "r"(v) : "memory");
}

static inline uint32_t tile32_row_byte_off_cr(uint32_t row, uint32_t half) {
    return ((((row >> 4) << 1) | half) << 9) + ((row & 15u) << 5);
}

void kernel_main() {
    constexpr auto s_ctrl_args = TensorAccessorArgs<0>();
    constexpr auto s_cand_ke_args = TensorAccessorArgs<s_ctrl_args.next_compile_time_args_offset()>();
    constexpr auto s_cand_g_args = TensorAccessorArgs<s_cand_ke_args.next_compile_time_args_offset()>();
    constexpr auto s_win_ke_args = TensorAccessorArgs<s_cand_g_args.next_compile_time_args_offset()>();
    constexpr auto s_win_g_args = TensorAccessorArgs<s_win_ke_args.next_compile_time_args_offset()>();

    uint32_t ctrl_addr = get_arg_val<uint32_t>(0);
    uint32_t cand_ke_addr = get_arg_val<uint32_t>(1);
    uint32_t cand_g_addr = get_arg_val<uint32_t>(2);
    uint32_t win_ke_addr = get_arg_val<uint32_t>(3);
    uint32_t win_g_addr = get_arg_val<uint32_t>(4);
    uint32_t start_head = get_arg_val<uint32_t>(5);
    uint32_t num_heads = get_arg_val<uint32_t>(6);

    if (num_heads == 0u) {
        return;
    }

    const auto s_ctrl = TensorAccessor(s_ctrl_args, ctrl_addr);
    const auto s_cand_ke = TensorAccessor(s_cand_ke_args, cand_ke_addr);
    const auto s_cand_g = TensorAccessor(s_cand_g_args, cand_g_addr);
    const auto s_win_ke = TensorAccessor(s_win_ke_args, win_ke_addr);
    const auto s_win_g = TensorAccessor(s_win_g_args, win_g_addr);

    const uint32_t l1_ctrl = get_write_ptr(tt::CBIndex::c_0);
    const uint32_t l1_ke = get_write_ptr(tt::CBIndex::c_1);
    const uint32_t l1_g = get_write_ptr(tt::CBIndex::c_2);
    const uint32_t l1_wg = l1_g;
    const uint32_t l1_cg = l1_g + 128u;

    const uint64_t ctrl_noc0 = s_ctrl.get_noc_addr(0u);
    noc_async_read(ctrl_noc0, l1_ctrl, 64u);
    noc_async_read(ctrl_noc0 + 33152u, l1_ctrl + 64u, 160u);
    noc_async_read_barrier();
    invalidate_l1_cache();

    const BhCtrlHeaderCommitR* hdr = reinterpret_cast<const BhCtrlHeaderCommitR*>(l1_ctrl);
    const int32_t* prev_path = reinterpret_cast<const int32_t*>(l1_ctrl + 96u);
    uint32_t n_acc = hdr->n_acc_prev;
    if (n_acc == 0u) {
        return;
    }
    if (n_acc > 8u) {
        n_acc = 8u;
    }
    uint32_t win_len = hdr->ssm_in_slot;
    if (win_len > 32u) {
        win_len = 32u;
    }

    uint32_t nodes[8];
    for (uint32_t s = 0u; s < n_acc; ++s) {
        nodes[s] = static_cast<uint32_t>(prev_path[s]) & 7u;
    }

    const uint32_t end_head = start_head + num_heads;
    for (uint32_t hid = start_head; hid < end_head; ++hid) {
        const uint32_t ke_base = hid * 8u;
        noc_async_read(s_cand_g.get_noc_addr(hid), l1_cg, 64u);
        if (win_len > 0u) {
            noc_async_read(s_win_g.get_noc_addr(hid), l1_wg, 128u);
        }
        for (uint32_t t = 0u; t < 8u; ++t) {
            noc_async_read_page(ke_base + t, s_cand_ke, l1_ke + (t << 9));
        }
        noc_async_read_barrier();
        invalidate_l1_cache();

        float* wg = reinterpret_cast<float*>(l1_wg);
        const float* cg = reinterpret_cast<const float*>(l1_cg);
        float acc = (win_len > 0u) ? wg[win_len - 1u] : 0.0f;
        for (uint32_t s = 0u; s < n_acc; ++s) {
            acc += cg[nodes[s]];
            if (win_len + s < 32u) {
                wg[win_len + s] = acc;
            }
        }
        l1_fence_word_cr(l1_wg + 124u);
        noc_async_write(l1_wg, s_win_g.get_noc_addr(hid), 128u);

        for (uint32_t t = 0u; t < 8u; ++t) {
            const uint64_t dst_noc = s_win_ke.get_noc_addr(ke_base + t);
            const uint32_t src_t = l1_ke + (t << 9);
            for (uint32_t s = 0u; s < n_acc; ++s) {
                const uint32_t dst_r = win_len + s;
                if (dst_r < 32u) {
                    const uint32_t sr = nodes[s];
                    noc_async_write(src_t + (sr << 5), dst_noc + tile32_row_byte_off_cr(dst_r, 0u), 32u);
                    noc_async_write(src_t + 256u + (sr << 5), dst_noc + tile32_row_byte_off_cr(dst_r, 1u), 32u);
                }
            }
        }
        noc_async_writes_flushed();
    }
    noc_async_write_barrier();
}
