#include <cstdint>
#include "api/dataflow/dataflow_api.h"

static inline void unpack_tile_to_rm_bf16(const uint16_t* src, uint16_t* dst, uint32_t m_rows) {
    uint32_t r_lo = (m_rows < 16) ? m_rows : 16;
    for (uint32_t r = 0; r < r_lo; ++r) {
        const uint32_t* s0 = reinterpret_cast<const uint32_t*>(src + r * 16);
        const uint32_t* s1 = reinterpret_cast<const uint32_t*>(src + 256 + r * 16);
        uint32_t* d32 = reinterpret_cast<uint32_t*>(dst + r * 32);
        for (uint32_t c = 0; c < 8; ++c) {
            d32[c] = s0[c];
            d32[8 + c] = s1[c];
        }
    }
    if (m_rows > 16) {
        uint32_t r_hi = (m_rows < 32) ? (m_rows - 16) : 16;
        for (uint32_t r = 0; r < r_hi; ++r) {
            const uint32_t* s2 = reinterpret_cast<const uint32_t*>(src + 512 + r * 16);
            const uint32_t* s3 = reinterpret_cast<const uint32_t*>(src + 768 + r * 16);
            uint32_t* d32 = reinterpret_cast<uint32_t*>(dst + (16 + r) * 32);
            for (uint32_t c = 0; c < 8; ++c) {
                d32[c] = s2[c];
                d32[8 + c] = s3[c];
            }
        }
    }
}

void kernel_main() {
    uint32_t dst_addr = get_arg_val<uint32_t>(0);
    uint32_t m_rows = get_arg_val<uint32_t>(1);
    uint32_t mt = get_arg_val<uint32_t>(2);
    uint32_t nt = get_arg_val<uint32_t>(3);
    uint32_t start_work = get_arg_val<uint32_t>(4);
    uint32_t num_work = get_arg_val<uint32_t>(5);
    uint32_t sub_h = get_arg_val<uint32_t>(6);
    uint32_t sub_w = get_arg_val<uint32_t>(7);

    constexpr uint32_t cb_out = tt::CBIndex::c_16;
    constexpr uint32_t cb_c_rm = tt::CBIndex::c_17;

    constexpr uint32_t compact_rm = get_compile_time_arg_val(0);
    constexpr auto s_args = TensorAccessorArgs<1>();
    const auto s = TensorAccessor(s_args, dst_addr);

    if (compact_rm) {
        uint32_t rm_page_bytes = m_rows * 64;
        uint32_t l1_rm_base = get_write_ptr(cb_c_rm);
        uint32_t n_done = 0;
        while (n_done < num_work) {
            uint32_t cur_w = (n_done + sub_w <= num_work) ? sub_w : (num_work - n_done);
            cb_wait_front(cb_out, cur_w);
            uint32_t l1_read = get_read_ptr(cb_out);
            for (uint32_t wi = 0; wi < cur_w; ++wi) {
                const uint16_t* src = reinterpret_cast<const uint16_t*>(l1_read + wi * 2048);
                uint16_t* dst = reinterpret_cast<uint16_t*>(l1_rm_base + wi * rm_page_bytes);
                unpack_tile_to_rm_bf16(src, dst, m_rows);
                noc_async_write_page(start_work + n_done + wi, s, l1_rm_base + wi * rm_page_bytes);
            }
            noc_async_write_barrier();
            cb_pop_front(cb_out, cur_w);
            n_done += cur_w;
        }
    } else {
        uint32_t nb_m = (mt + sub_h - 1) / sub_h;
        uint32_t nb_n = (nt + sub_w - 1) / sub_w;
        uint32_t end_blk = start_work + num_work;
        for (uint32_t blk_id = start_work; blk_id < end_blk; ++blk_id) {
            uint32_t bm = blk_id / nb_n;
            uint32_t bn = blk_id % nb_n;
            if (bm >= nb_m) break;
            uint32_t m0 = bm * sub_h;
            uint32_t n0 = bn * sub_w;
            uint32_t cur_h = (m0 + sub_h <= mt) ? sub_h : (mt - m0);
            uint32_t cur_w = (n0 + sub_w <= nt) ? sub_w : (nt - n0);
            uint32_t out_cnt = cur_h * cur_w;
            cb_wait_front(cb_out, out_cnt);
            uint32_t l1_read = get_read_ptr(cb_out);
            for (uint32_t hi = 0; hi < cur_h; ++hi) {
                uint32_t row_off = (m0 + hi) * nt + n0;
                for (uint32_t wi = 0; wi < cur_w; ++wi) {
                    noc_async_write_page(row_off + wi, s, l1_read);
                    l1_read += 2048;
                }
            }
            noc_async_write_barrier();
            cb_pop_front(cb_out, out_cnt);
        }
    }
}
