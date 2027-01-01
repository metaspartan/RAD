#include <cstdint>
#include "api/dataflow/dataflow_api.h"

struct BhCtrlHeaderDecFastW {
    uint32_t m_tokens;
    uint32_t pos0;
    uint32_t kv_len;
    uint32_t is_tree;
    uint32_t n_acc_prev;
    uint32_t ssm_in_slot;
    uint32_t ssm_out_slot;
    uint32_t ctrl_flags;
};

static inline void l1_fence_word_w(uint32_t addr) {
    const uint32_t v = *reinterpret_cast<const volatile uint32_t*>(addr);
    asm volatile("addi zero, %0, 0" :: "r"(v) : "memory");
}

static inline void zero_tile32_w(uint32_t l1_addr) {
    uint32_t* p = reinterpret_cast<uint32_t*>(l1_addr);
    for (uint32_t i = 0u; i < 512u; ++i) {
        p[i] = 0u;
    }
}

static inline void expand_tile8_to_tile32_w(uint32_t src_512, uint32_t dst_2048) {
    const uint32_t* s = reinterpret_cast<const uint32_t*>(src_512);
    uint32_t* d = reinterpret_cast<uint32_t*>(dst_2048);
    for (uint32_t i = 0u; i < 64u; ++i) {
        d[i] = s[i];
        d[128u + i] = s[64u + i];
    }
}

static inline uint32_t tile32_row_byte_off(uint32_t row, uint32_t half) {
    return ((((row >> 4) << 1) | half) << 9) + ((row & 15u) << 5);
}

void kernel_main() {
    constexpr auto s_ctrl_args = TensorAccessorArgs<0>();
    constexpr auto s_ss_args = TensorAccessorArgs<s_ctrl_args.next_compile_time_args_offset()>();
    constexpr auto s_out_args = TensorAccessorArgs<s_ss_args.next_compile_time_args_offset()>();
    constexpr auto s_cand_ke_args = TensorAccessorArgs<s_out_args.next_compile_time_args_offset()>();
    constexpr auto s_win_ke_args = TensorAccessorArgs<s_cand_ke_args.next_compile_time_args_offset()>();

    uint32_t ctrl_addr = get_common_arg_val<uint32_t>(0);
    uint32_t ss_addr = get_common_arg_val<uint32_t>(1);
    uint32_t out_addr = get_common_arg_val<uint32_t>(2);
    uint32_t cand_ke_addr = get_common_arg_val<uint32_t>(3);
    uint32_t win_ke_addr = get_common_arg_val<uint32_t>(4);
    uint32_t gdn_gi = get_common_arg_val<uint32_t>(5);
    uint32_t vh = get_absolute_logical_y() * 8u + get_absolute_logical_x();

    const auto s_ctrl = TensorAccessor(s_ctrl_args, ctrl_addr);
    const auto s_ss = TensorAccessor(s_ss_args, ss_addr);
    const auto s_out = TensorAccessor(s_out_args, out_addr);
    const auto s_cand_ke = TensorAccessor(s_cand_ke_args, cand_ke_addr);
    const auto s_win_ke = TensorAccessor(s_win_ke_args, win_ke_addr);

    constexpr tt::CBIndex cb_s_hi = tt::CBIndex::c_1;
    constexpr tt::CBIndex cb_out = tt::CBIndex::c_16;
    constexpr tt::CBIndex cb_cand_k = tt::CBIndex::c_17;
    constexpr tt::CBIndex cb_cand_e = tt::CBIndex::c_18;
    constexpr tt::CBIndex cb_wr_scr = tt::CBIndex::c_31;

    const uint32_t scr = get_write_ptr(cb_wr_scr);
    const uint32_t l1_ctrl = scr;
    const uint32_t l1_out_32 = scr + 64u;

    noc_async_read(s_ctrl.get_noc_addr(0u), l1_ctrl, 64u);
    noc_async_read_barrier();
    invalidate_l1_cache();

    const BhCtrlHeaderDecFastW* hdr = reinterpret_cast<const BhCtrlHeaderDecFastW*>(l1_ctrl);
    uint32_t m_valid = hdr->m_tokens;
    if (m_valid == 0u) {
        m_valid = 1u;
    }
    if (m_valid > 8u) {
        m_valid = 8u;
    }
    const uint32_t is_tree = hdr->is_tree;
    uint32_t win_len = hdr->ssm_in_slot;
    if (win_len > 32u) {
        win_len = 32u;
    }
    const uint32_t has_s0 = (hdr->ssm_out_slot != 0u) ? 1u : 0u;

    if (has_s0 != 0u) {
        cb_reserve_back(cb_s_hi, 8u);
        const uint32_t l_shi = get_write_ptr(cb_s_hi);
        const uint32_t s_base = gdn_gi * 512u + vh * 16u + 8u;
        for (uint32_t j = 0u; j < 8u; ++j) {
            noc_async_read_page(s_base + j, s_ss, l_shi + (j << 11));
        }
        for (uint32_t d = 0u; d < 4u; ++d) {
            zero_tile32_w(l1_out_32 + (d << 11));
        }
        noc_async_read_barrier();
        cb_push_back(cb_s_hi, 8u);
    } else {
        for (uint32_t d = 0u; d < 4u; ++d) {
            zero_tile32_w(l1_out_32 + (d << 11));
        }
    }

    const uint32_t ke_base = gdn_gi * 256u + vh * 8u;

    cb_wait_front(cb_cand_k, 4u);
    const uint32_t l_ck = get_read_ptr(cb_cand_k);
    if (is_tree != 0u) {
        for (uint32_t d = 0u; d < 4u; ++d) {
            noc_async_write_page(ke_base + d, s_cand_ke, l_ck + (d << 9));
        }
    } else {
        for (uint32_t d = 0u; d < 4u; ++d) {
            uint64_t dst_noc = s_win_ke.get_noc_addr(ke_base + d);
            uint32_t src_t = l_ck + (d << 9);
            for (uint32_t r = 0u; r < m_valid; ++r) {
                uint32_t dst_r = win_len + r;
                if (dst_r < 32u) {
                    noc_async_write(src_t + (r << 5), dst_noc + tile32_row_byte_off(dst_r, 0u), 32u);
                    noc_async_write(src_t + 256u + (r << 5), dst_noc + tile32_row_byte_off(dst_r, 1u), 32u);
                }
            }
        }
    }
    noc_async_writes_flushed();
    cb_pop_front(cb_cand_k, 4u);

    cb_wait_front(cb_cand_e, 4u);
    const uint32_t l_ce = get_read_ptr(cb_cand_e);
    if (is_tree != 0u) {
        for (uint32_t d = 0u; d < 4u; ++d) {
            noc_async_write_page(ke_base + 4u + d, s_cand_ke, l_ce + (d << 9));
        }
    } else {
        for (uint32_t d = 0u; d < 4u; ++d) {
            uint64_t dst_noc = s_win_ke.get_noc_addr(ke_base + 4u + d);
            uint32_t src_t = l_ce + (d << 9);
            for (uint32_t r = 0u; r < m_valid; ++r) {
                uint32_t dst_r = win_len + r;
                if (dst_r < 32u) {
                    noc_async_write(src_t + (r << 5), dst_noc + tile32_row_byte_off(dst_r, 0u), 32u);
                    noc_async_write(src_t + 256u + (r << 5), dst_noc + tile32_row_byte_off(dst_r, 1u), 32u);
                }
            }
        }
    }
    noc_async_writes_flushed();
    cb_pop_front(cb_cand_e, 4u);

    cb_wait_front(cb_out, 4u);
    invalidate_l1_cache();
    const uint32_t l_o8 = get_read_ptr(cb_out);
    for (uint32_t d = 0u; d < 4u; ++d) {
        expand_tile8_to_tile32_w(l_o8 + (d << 9), l1_out_32 + (d << 11));
    }
    l1_fence_word_w(l1_out_32 + (3u << 11) + 764u);
    const uint32_t out_base = vh * 4u;
    for (uint32_t d = 0u; d < 4u; ++d) {
        noc_async_write_page(out_base + d, s_out, l1_out_32 + (d << 11));
    }
    noc_async_write_barrier();
    cb_pop_front(cb_out, 4u);
}
