#include <cstdint>
#include "api/dataflow/dataflow_api.h"

struct BhCtrlHeaderFoldW {
    uint32_t m_tokens;
    uint32_t pos0;
    uint32_t kv_len;
    uint32_t is_tree;
    uint32_t n_acc_prev;
    uint32_t ssm_in_slot;
    uint32_t ssm_out_slot;
    uint32_t ctrl_flags;
};

void kernel_main() {
    constexpr auto s_ctrl_args = TensorAccessorArgs<0>();
    constexpr auto s_ss_args = TensorAccessorArgs<s_ctrl_args.next_compile_time_args_offset()>();

    uint32_t ctrl_addr = get_arg_val<uint32_t>(0);
    uint32_t ss_addr = get_arg_val<uint32_t>(1);
    uint32_t start_head = get_arg_val<uint32_t>(2);
    uint32_t num_heads = get_arg_val<uint32_t>(3);

    if (num_heads == 0u) {
        return;
    }

    constexpr tt::CBIndex cb_s_out = tt::CBIndex::c_16;
    const uint32_t s_tb = get_tile_size(cb_s_out);

    const auto s_ctrl = TensorAccessor(s_ctrl_args, ctrl_addr);
    const auto s_ss = TensorAccessor(s_ss_args, ss_addr, s_tb);

    constexpr tt::CBIndex cb_wr_ctrl = tt::CBIndex::c_6;

    const uint32_t l1_ctrl = get_write_ptr(cb_wr_ctrl);
    noc_async_read(s_ctrl.get_noc_addr(0u), l1_ctrl, 64u);
    noc_async_read_barrier();
    invalidate_l1_cache();

    const BhCtrlHeaderFoldW* hdr = reinterpret_cast<const BhCtrlHeaderFoldW*>(l1_ctrl);
    uint32_t win_len = hdr->ssm_in_slot;
    if (win_len == 0u) {
        return;
    }

    const uint32_t end_head = start_head + num_heads;
    for (uint32_t hid = start_head; hid < end_head; ++hid) {
        const uint32_t s_base = hid * 16u;
        for (uint32_t b0 = 0u; b0 < 16u; b0 += 8u) {
            cb_wait_front(cb_s_out, 8u);
            const uint32_t l_sw = get_read_ptr(cb_s_out);
            for (uint32_t j = 0u; j < 8u; ++j) {
                noc_async_write_one_packet(l_sw + j * s_tb, s_ss.get_noc_addr(s_base + b0 + j), s_tb);
            }
            noc_async_writes_flushed();
            cb_pop_front(cb_s_out, 8u);
        }
    }
    noc_async_write_barrier();
}
