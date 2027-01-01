#include <cstdint>
#include "api/dataflow/dataflow_api.h"
#include "../bh_muse_layout.hpp"

void kernel_main() {
    uint32_t ctrl_addr = get_arg_val<uint32_t>(0);
    uint32_t embd_addr = get_arg_val<uint32_t>(1);
    uint32_t out_addr = get_arg_val<uint32_t>(2);
    uint32_t start_td = get_arg_val<uint32_t>(3);
    uint32_t num_td = get_arg_val<uint32_t>(4);
    uint32_t embd_tiles = get_arg_val<uint32_t>(5);
    uint32_t m_tokens_override = get_arg_val<uint32_t>(6);
    uint32_t tm_start = get_arg_val<uint32_t>(7);
    uint32_t tm_cnt = get_arg_val<uint32_t>(8);

    constexpr auto s_ctrl_args = TensorAccessorArgs<0>();
    const auto s_ctrl = TensorAccessor(s_ctrl_args, ctrl_addr);
    constexpr auto s_embd_args = TensorAccessorArgs<s_ctrl_args.next_compile_time_args_offset()>();
    const auto s_embd = TensorAccessor(s_embd_args, embd_addr);
    constexpr auto s_out_args = TensorAccessorArgs<s_embd_args.next_compile_time_args_offset()>();
    const auto s_out = TensorAccessor(s_out_args, out_addr);

    constexpr tt::CBIndex cb_ctrl = tt::CBIndex::c_0;
    constexpr tt::CBIndex cb_row = tt::CBIndex::c_1;
    constexpr tt::CBIndex cb_tiles = tt::CBIndex::c_2;

    uint32_t l1_ctrl = get_write_ptr(cb_ctrl);
    uint32_t l1_row = get_write_ptr(cb_row);
    uint32_t l1_tiles = get_write_ptr(cb_tiles);

    noc_async_read_page(0u, s_ctrl, l1_ctrl);
    noc_async_read_barrier();
    invalidate_l1_cache();

    const MuseCtrlHeader* hdr = reinterpret_cast<const MuseCtrlHeader*>(l1_ctrl);
    uint32_t m_tokens = (m_tokens_override != 0u) ? m_tokens_override : hdr->m_tokens;
    if (m_tokens > MUSE_MAX_M_PF) {
        m_tokens = MUSE_MAX_M_PF;
    }
    if (m_tokens > 1000u) {
        for (uint32_t p = 1u; p < MUSE_CTRL_PAGES; ++p) {
            noc_async_read_page(p, s_ctrl, l1_ctrl + (p << 12));
        }
        noc_async_read_barrier();
        invalidate_l1_cache();
    }

    uint32_t mt = (m_tokens + 31u) >> 5;
    uint32_t tm_begin = tm_start;
    uint32_t tm_end = (tm_cnt != 0u) ? (tm_start + tm_cnt) : mt;
    if (tm_end > mt) {
        tm_end = mt;
    }

    uint32_t row_bytes = embd_tiles * 64u;
    uint32_t pages_per_row = (row_bytes + MUSE_EMBD_PAGE_BYTES - 1u) / MUSE_EMBD_PAGE_BYTES;
    uint32_t row_stride = pages_per_row * MUSE_EMBD_PAGE_BYTES;
    constexpr uint32_t kRowBatch = 4u;

    for (uint32_t tm = tm_begin; tm < tm_end; ++tm) {
        uint32_t* t32 = reinterpret_cast<uint32_t*>(l1_tiles);
        uint32_t total_u32 = num_td * 512u;
        for (uint32_t i = 0u; i < total_u32; ++i) {
            t32[i] = 0u;
        }
        uint32_t base_t = tm << 5;
        uint32_t rows = m_tokens - base_t;
        if (rows > 32u) {
            rows = 32u;
        }
        for (uint32_t r0 = 0u; r0 < rows; r0 += kRowBatch) {
            uint32_t cur = rows - r0;
            if (cur > kRowBatch) {
                cur = kRowBatch;
            }
            for (uint32_t bi = 0u; bi < cur; ++bi) {
                int32_t tok = hdr->tok_ids[base_t + r0 + bi];
                uint32_t tok_id = (tok < 0) ? 0u : static_cast<uint32_t>(tok);
                uint32_t page0 = tok_id * pages_per_row;
                uint32_t dst_row = l1_row + bi * row_stride;
                for (uint32_t p = 0u; p < pages_per_row; ++p) {
                    noc_async_read_page(page0 + p, s_embd, dst_row + (p << 10));
                }
            }
            noc_async_read_barrier();
            invalidate_l1_cache();
            for (uint32_t bi = 0u; bi < cur; ++bi) {
                uint32_t r = r0 + bi;
                uint32_t row_ptr = l1_row + bi * row_stride;
                uint32_t face_lo = (r >> 4) << 1;
                uint32_t fr = r & 15u;
                uint32_t off0 = (face_lo << 8) + (fr << 4);
                uint32_t off1 = ((face_lo + 1u) << 8) + (fr << 4);
                for (uint32_t ti = 0u; ti < num_td; ++ti) {
                    uint32_t td = start_td + ti;
                    const uint32_t* s32 = reinterpret_cast<const uint32_t*>(row_ptr + (td << 6));
                    uint16_t* dst = reinterpret_cast<uint16_t*>(l1_tiles + (ti << 11));
                    uint32_t* d0 = reinterpret_cast<uint32_t*>(dst + off0);
                    uint32_t* d1 = reinterpret_cast<uint32_t*>(dst + off1);
                    for (uint32_t c = 0u; c < 8u; ++c) {
                        d0[c] = s32[c];
                        d1[c] = s32[8u + c];
                    }
                }
            }
        }
        const uint32_t f_em = *reinterpret_cast<const volatile uint32_t*>(l1_tiles + (num_td << 11) - 4u);
        asm volatile("addi zero, %0, 0" :: "r"(f_em) : "memory");
        for (uint32_t ti = 0u; ti < num_td; ++ti) {
            uint32_t td = start_td + ti;
            uint32_t src_addr = l1_tiles + (ti << 11);
            noc_async_write_page(tm * embd_tiles + td, s_out, src_addr);
        }
        noc_async_write_barrier();
    }
}
