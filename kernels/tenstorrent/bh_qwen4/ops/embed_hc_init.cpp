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
    int32_t tok_ids[2048];
    int32_t pos_ids[2048];
    int32_t parent[32];
    uint64_t anc_mask[32];
    int32_t prev_path[32];
};

static_assert(sizeof(BhCtrlHeaderLocal) == 16928u, "ctrl size mismatch");

void kernel_main() {
    uint32_t ctrl_addr = get_arg_val<uint32_t>(0);
    uint32_t embd_addr = get_arg_val<uint32_t>(1);
    uint32_t cur_addr = get_arg_val<uint32_t>(2);
    uint32_t streams_addr = get_arg_val<uint32_t>(3);
    uint32_t start_td = get_arg_val<uint32_t>(4);
    uint32_t num_td = get_arg_val<uint32_t>(5);
    uint32_t m_tokens_override = get_arg_val<uint32_t>(6);

    constexpr auto s_ctrl_args = TensorAccessorArgs<0>();
    const auto s_ctrl = TensorAccessor(s_ctrl_args, ctrl_addr);
    constexpr auto s_embd_args = TensorAccessorArgs<s_ctrl_args.next_compile_time_args_offset()>();
    const auto s_embd = TensorAccessor(s_embd_args, embd_addr);
    constexpr auto s_cur_args = TensorAccessorArgs<s_embd_args.next_compile_time_args_offset()>();
    const auto s_cur = TensorAccessor(s_cur_args, cur_addr);
    constexpr auto s_streams_args = TensorAccessorArgs<s_cur_args.next_compile_time_args_offset()>();
    const auto s_streams = TensorAccessor(s_streams_args, streams_addr);

    constexpr tt::CBIndex cb_ctrl = tt::CBIndex::c_0;
    constexpr tt::CBIndex cb_row = tt::CBIndex::c_1;
    constexpr tt::CBIndex cb_tiles = tt::CBIndex::c_2;

    uint32_t l1_ctrl = get_write_ptr(cb_ctrl);
    uint32_t l1_row = get_write_ptr(cb_row);
    uint32_t l1_tiles = get_write_ptr(cb_tiles);

    noc_async_read_page(0, s_ctrl, l1_ctrl);
    noc_async_read_barrier();

    const BhCtrlHeaderLocal* hdr = reinterpret_cast<const BhCtrlHeaderLocal*>(l1_ctrl);
    uint32_t m_tokens = (m_tokens_override != 0u) ? m_tokens_override : hdr->m_tokens;
    if (m_tokens > 2048u) {
        m_tokens = 2048u;
    }
    uint32_t mt = (m_tokens + 31u) >> 5;

    for (uint32_t tm = 0; tm < mt; ++tm) {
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
        for (uint32_t r = 0; r < rows; ++r) {
            int32_t tok = hdr->tok_ids[base_t + r];
            uint32_t tok_id = (tok < 0) ? 0u : static_cast<uint32_t>(tok);
            noc_async_read_page(tok_id, s_embd, l1_row);
            noc_async_read_barrier();
            uint32_t face_lo = (r >> 4) << 1;
            uint32_t fr = r & 15u;
            uint32_t off0 = (face_lo << 8) + (fr << 4);
            uint32_t off1 = ((face_lo + 1u) << 8) + (fr << 4);
            for (uint32_t ti = 0; ti < num_td; ++ti) {
                uint32_t td = start_td + ti;
                const uint32_t* s32 = reinterpret_cast<const uint32_t*>(l1_row + (td << 6));
                uint16_t* dst = reinterpret_cast<uint16_t*>(l1_tiles + (ti << 11));
                uint32_t* d0 = reinterpret_cast<uint32_t*>(dst + off0);
                uint32_t* d1 = reinterpret_cast<uint32_t*>(dst + off1);
                for (uint32_t c = 0; c < 8u; ++c) {
                    d0[c] = s32[c];
                    d1[c] = s32[8u + c];
                }
            }
        }
        for (uint32_t ti = 0; ti < num_td; ++ti) {
            uint32_t td = start_td + ti;
            uint32_t src_addr = l1_tiles + (ti << 11);
            noc_async_write_page(tm * 64u + td, s_cur, src_addr);
            for (uint32_t s = 0; s < 4u; ++s) {
                noc_async_write_page(tm * 256u + s * 64u + td, s_streams, src_addr);
            }
        }
        noc_async_write_barrier();
    }
}
