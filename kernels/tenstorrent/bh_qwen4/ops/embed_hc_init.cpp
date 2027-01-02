#include <cstdint>
#include "api/dataflow/dataflow_api.h"

struct BhCtrlHeaderLocal {
    uint32_t m_tokens;
    uint32_t pos0;
    uint32_t kv_len;
    uint32_t is_tree;
    uint32_t n_acc_prev;
    uint32_t pad0;
    uint32_t pad1;
    uint32_t pad2;
    int32_t tok_ids[4096];
    int32_t pos_ids[4096];
    int32_t parent[32];
    uint64_t anc_mask[32];
    int32_t prev_path[32];
    uint32_t tail_pad[8];
};

static_assert(sizeof(BhCtrlHeaderLocal) == 33344u, "ctrl size mismatch");

void kernel_main() {
    uint32_t ctrl_addr = get_arg_val<uint32_t>(0);
    uint32_t embd_addr = get_arg_val<uint32_t>(1);
    uint32_t cur_addr = get_arg_val<uint32_t>(2);
    uint32_t streams_addr = get_arg_val<uint32_t>(3);
    uint32_t start_td = get_arg_val<uint32_t>(4);
    uint32_t num_td = get_arg_val<uint32_t>(5);
    uint32_t m_tokens_override = get_arg_val<uint32_t>(6);
    uint32_t tm_start = get_arg_val<uint32_t>(7);
    uint32_t tm_cnt = get_arg_val<uint32_t>(8);
    uint32_t vis_addr = get_arg_val<uint32_t>(9);

    constexpr auto s_ctrl_args = TensorAccessorArgs<0>();
    const auto s_ctrl = TensorAccessor(s_ctrl_args, ctrl_addr);
    constexpr auto s_embd_args = TensorAccessorArgs<s_ctrl_args.next_compile_time_args_offset()>();
    const auto s_embd = TensorAccessor(s_embd_args, embd_addr);
    constexpr auto s_cur_args = TensorAccessorArgs<s_embd_args.next_compile_time_args_offset()>();
    const auto s_cur = TensorAccessor(s_cur_args, cur_addr);
    constexpr auto s_streams_args = TensorAccessorArgs<s_cur_args.next_compile_time_args_offset()>();
    const auto s_streams = TensorAccessor(s_streams_args, streams_addr);
    constexpr auto s_vis_args = TensorAccessorArgs<s_streams_args.next_compile_time_args_offset()>();
    const auto s_vis = TensorAccessor(s_vis_args, vis_addr);

    constexpr tt::CBIndex cb_ctrl = tt::CBIndex::c_0;
    constexpr tt::CBIndex cb_row = tt::CBIndex::c_1;
    constexpr tt::CBIndex cb_tiles = tt::CBIndex::c_2;

    uint32_t l1_ctrl = get_write_ptr(cb_ctrl);
    uint32_t l1_row = get_write_ptr(cb_row);
    uint32_t l1_tiles = get_write_ptr(cb_tiles);

    uint64_t ctrl_noc0 = s_ctrl.get_noc_addr(0u);
    noc_async_read(ctrl_noc0, l1_ctrl, 192u);
    noc_async_read_barrier();
    invalidate_l1_cache();

    const BhCtrlHeaderLocal* hdr = reinterpret_cast<const BhCtrlHeaderLocal*>(l1_ctrl);
    uint32_t m_tokens = (m_tokens_override != 0u) ? m_tokens_override : hdr->m_tokens;
    if (m_tokens > 4096u) {
        m_tokens = 4096u;
    }
    if (m_tokens > 32u) {
        noc_async_read_page(0, s_ctrl, l1_ctrl);
        noc_async_read_barrier();
        invalidate_l1_cache();
    }
    uint32_t mt = (m_tokens + 31u) >> 5;
    uint32_t tm_begin = tm_start;
    uint32_t tm_end = (tm_cnt != 0u) ? (tm_start + tm_cnt) : mt;
    if (tm_end > mt) {
        tm_end = mt;
    }

    uint32_t write_streams = (streams_addr != 0u) ? 1u : 0u;
    uint32_t row_bytes = 4096u;
    constexpr uint32_t kRowBatch = 16u;

    for (uint32_t tm = tm_begin; tm < tm_end; ++tm) {
        uint32_t* t32 = reinterpret_cast<uint32_t*>(l1_tiles);
        uint32_t total_u32 = num_td * 512u;
        for (uint32_t i = 0; i < total_u32; ++i) {
            t32[i] = 0u;
        }
        uint32_t base_t = tm << 5;
        uint32_t rows = m_tokens - base_t;
        if (rows > 32u) {
            rows = 32u;
        }
        for (uint32_t r0 = 0; r0 < rows; r0 += kRowBatch) {
            uint32_t cur = rows - r0;
            if (cur > kRowBatch) {
                cur = kRowBatch;
            }
            for (uint32_t bi = 0; bi < cur; ++bi) {
                int32_t tok = hdr->tok_ids[base_t + r0 + bi];
                if (tok < 0) {
                    uint32_t v_idx = static_cast<uint32_t>(-(tok + 1));
                    noc_async_read_page(v_idx, s_vis, l1_row + bi * row_bytes);
                } else {
                    noc_async_read_page(static_cast<uint32_t>(tok), s_embd, l1_row + bi * row_bytes);
                }
            }
            noc_async_read_barrier();
            invalidate_l1_cache();
            for (uint32_t bi = 0; bi < cur; ++bi) {
                uint32_t r = r0 + bi;
                uint32_t row_ptr = l1_row + bi * row_bytes;
                uint32_t face_lo = (r >> 4) << 1;
                uint32_t fr = r & 15u;
                uint32_t off0 = (face_lo << 8) + (fr << 4);
                uint32_t off1 = ((face_lo + 1u) << 8) + (fr << 4);
                const uint32_t f_em = *reinterpret_cast<const volatile uint32_t*>(l1_tiles + (num_td << 11) - 4u);
        asm volatile("addi zero, %0, 0" :: "r"(f_em) : "memory");
        for (uint32_t ti = 0; ti < num_td; ++ti) {
                    uint32_t td = start_td + ti;
                    const uint32_t* s32 = reinterpret_cast<const uint32_t*>(row_ptr + (td << 6));
                    uint16_t* dst = reinterpret_cast<uint16_t*>(l1_tiles + (ti << 11));
                    uint32_t* d0 = reinterpret_cast<uint32_t*>(dst + off0);
                    uint32_t* d1 = reinterpret_cast<uint32_t*>(dst + off1);
                    for (uint32_t c = 0; c < 8u; ++c) {
                        d0[c] = s32[c];
                        d1[c] = s32[8u + c];
                    }
                }
            }
        }
        const uint32_t f_em = *reinterpret_cast<const volatile uint32_t*>(l1_tiles + (num_td << 11) - 4u);
        asm volatile("addi zero, %0, 0" :: "r"(f_em) : "memory");
        for (uint32_t ti = 0; ti < num_td; ++ti) {
            uint32_t td = start_td + ti;
            uint32_t src_addr = l1_tiles + (ti << 11);
            noc_async_write_page(tm * 64u + td, s_cur, src_addr);
            if (write_streams != 0u) {
                for (uint32_t s = 0; s < 4u; ++s) {
                    noc_async_write_page(tm * 256u + s * 64u + td, s_streams, src_addr);
                }
            }
        }
        noc_async_write_barrier();
    }
}
