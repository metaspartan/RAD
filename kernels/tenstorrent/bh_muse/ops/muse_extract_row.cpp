#include <cstdint>
#include "api/dataflow/dataflow_api.h"
#include "../bh_muse_layout.hpp"

static inline void mer_copy_row(const uint16_t* src, uint32_t sr, uint16_t* dst, uint32_t dr) {
    uint32_t sf = (sr >> 4) << 1;
    uint32_t df = (dr >> 4) << 1;
    uint32_t sr16 = sr & 15u;
    uint32_t dr16 = dr & 15u;
    const uint32_t* s0 = reinterpret_cast<const uint32_t*>(src + (sf << 8) + (sr16 << 4));
    const uint32_t* s1 = reinterpret_cast<const uint32_t*>(src + ((sf + 1u) << 8) + (sr16 << 4));
    uint32_t* d0 = reinterpret_cast<uint32_t*>(dst + (df << 8) + (dr16 << 4));
    uint32_t* d1 = reinterpret_cast<uint32_t*>(dst + ((df + 1u) << 8) + (dr16 << 4));
    for (uint32_t c = 0u; c < 8u; ++c) {
        d0[c] = s0[c];
        d1[c] = s1[c];
    }
}

void kernel_main() {
    constexpr auto s_in_args = TensorAccessorArgs<0>();
    constexpr auto s_out_args = TensorAccessorArgs<s_in_args.next_compile_time_args_offset()>();
    constexpr auto s_ctrl_args = TensorAccessorArgs<s_out_args.next_compile_time_args_offset()>();

    const uint32_t in_addr = get_arg_val<uint32_t>(0);
    const uint32_t out_addr = get_arg_val<uint32_t>(1);
    const uint32_t ctrl_addr = get_arg_val<uint32_t>(2);
    const uint32_t et = get_arg_val<uint32_t>(3);
    uint32_t src_tm = get_arg_val<uint32_t>(4);
    uint32_t src_r0 = get_arg_val<uint32_t>(5);
    const uint32_t n_rows = get_arg_val<uint32_t>(6);
    const uint32_t td_start = get_arg_val<uint32_t>(7);
    const uint32_t td_cnt = get_arg_val<uint32_t>(8);

    const auto s_in = TensorAccessor(s_in_args, in_addr);
    const auto s_out = TensorAccessor(s_out_args, out_addr);
    const auto s_ctrl = TensorAccessor(s_ctrl_args, ctrl_addr);

    constexpr tt::CBIndex cb_in = tt::CBIndex::c_0;
    constexpr tt::CBIndex cb_out = tt::CBIndex::c_1;
    constexpr tt::CBIndex cb_ctrl = tt::CBIndex::c_2;

    if (src_tm == 0xFFFFFFFFu) {
        uint32_t l_ctrl = get_write_ptr(cb_ctrl);
        noc_async_read_page(0u, s_ctrl, l_ctrl);
        noc_async_read_barrier();
        invalidate_l1_cache();
        const MuseCtrlHeader* hdr = reinterpret_cast<const MuseCtrlHeader*>(l_ctrl);
        uint32_t m_tok = hdr->m_tokens;
        if (m_tok == 0u) m_tok = 1u;
        src_tm = (m_tok - 1u) >> 5;
        src_r0 = (m_tok - 1u) & 31u;
    }

    uint32_t l_in = get_write_ptr(cb_in);
    uint32_t l_out = get_write_ptr(cb_out);

    for (uint32_t i = 0u; i < td_cnt; ++i) {
        uint32_t td = td_start + i;
        noc_async_read_page(src_tm * et + td, s_in, l_in);
        noc_async_read_barrier();
        invalidate_l1_cache();

        uint32_t* o32 = reinterpret_cast<uint32_t*>(l_out);
        for (uint32_t w = 0u; w < 512u; ++w) {
            o32[w] = 0u;
        }
        const uint16_t* st = reinterpret_cast<const uint16_t*>(l_in);
        uint16_t* dt = reinterpret_cast<uint16_t*>(l_out);
        for (uint32_t r = 0u; r < n_rows; ++r) {
            mer_copy_row(st, src_r0 + r, dt, r);
        }
        const uint32_t f = *reinterpret_cast<const volatile uint32_t*>(l_out + 2044u);
        asm volatile("addi zero, %0, 0" :: "r"(f) : "memory");
        noc_async_write_page(td, s_out, l_out);
        noc_async_write_barrier();
    }
}
