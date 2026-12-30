#include <cstdint>
#include "api/dataflow/dataflow_api.h"

static inline void pack_rm_to_tile_bf16(const uint16_t* src, uint16_t* dst, uint32_t m_rows) {
    uint32_t* dst32 = reinterpret_cast<uint32_t*>(dst);
    for (uint32_t i = 0; i < 512; ++i) {
        dst32[i] = 0;
    }
    uint32_t r_lo = (m_rows < 16) ? m_rows : 16;
    for (uint32_t r = 0; r < r_lo; ++r) {
        const uint32_t* s32 = reinterpret_cast<const uint32_t*>(src + r * 32);
        uint32_t* d0 = reinterpret_cast<uint32_t*>(dst + r * 16);
        uint32_t* d1 = reinterpret_cast<uint32_t*>(dst + 256 + r * 16);
        for (uint32_t c = 0; c < 8; ++c) {
            d0[c] = s32[c];
            d1[c] = s32[8 + c];
        }
    }
    if (m_rows > 16) {
        uint32_t r_hi = (m_rows < 32) ? (m_rows - 16) : 16;
        for (uint32_t r = 0; r < r_hi; ++r) {
            const uint32_t* s32 = reinterpret_cast<const uint32_t*>(src + (16 + r) * 32);
            uint32_t* d2 = reinterpret_cast<uint32_t*>(dst + 512 + r * 16);
            uint32_t* d3 = reinterpret_cast<uint32_t*>(dst + 768 + r * 16);
            for (uint32_t c = 0; c < 8; ++c) {
                d2[c] = s32[c];
                d3[c] = s32[8 + c];
            }
        }
    }
}

void kernel_main() {
    uint32_t a_addr = get_arg_val<uint32_t>(0);
    uint32_t m_rows = get_arg_val<uint32_t>(1);
    uint32_t mt = get_arg_val<uint32_t>(2);
    uint32_t kt = get_arg_val<uint32_t>(3);
    uint32_t nt = get_arg_val<uint32_t>(4);
    uint32_t start_work = get_arg_val<uint32_t>(5);
    uint32_t num_work = get_arg_val<uint32_t>(6);
    uint32_t sub_h = get_arg_val<uint32_t>(7);
    uint32_t sub_w = get_arg_val<uint32_t>(8);
    uint32_t block_k = get_arg_val<uint32_t>(9);
    uint32_t cache_a = get_arg_val<uint32_t>(10);

    uint32_t b_addr = get_common_arg_val<uint32_t>(0);
    uint32_t b_tile_offset = get_common_arg_val<uint32_t>(1);
    uint32_t nt_stride = get_common_arg_val<uint32_t>(2);

    constexpr uint32_t cb_in0 = tt::CBIndex::c_0;
    constexpr uint32_t cb_in1 = tt::CBIndex::c_1;
    constexpr uint32_t cb_a_rm = tt::CBIndex::c_2;

    constexpr uint32_t compact_rm = get_compile_time_arg_val(0);
    constexpr uint32_t b_tile_bytes = get_compile_time_arg_val(1);
    constexpr auto s0_args = TensorAccessorArgs<2>();
    const auto s0 = TensorAccessor(s0_args, a_addr);
    constexpr auto s1_args = TensorAccessorArgs<s0_args.next_compile_time_args_offset()>();
    const auto s1 = TensorAccessor(s1_args, b_addr);

    if (compact_rm) {
        uint32_t rm_page_bytes = m_rows * 64;
        if (cache_a) {
            cb_reserve_back(cb_in0, kt);
            uint32_t l1_a_base = get_write_ptr(cb_in0);
            uint32_t l1_rm_base = get_write_ptr(cb_a_rm);
            for (uint32_t k0 = 0; k0 < kt; k0 += block_k) {
                uint32_t cur_k = (k0 + block_k <= kt) ? block_k : (kt - k0);
                for (uint32_t ki = 0; ki < cur_k; ++ki) {
                    noc_async_read_page(k0 + ki, s0, l1_rm_base + ki * rm_page_bytes);
                }
                noc_async_read_barrier();
                for (uint32_t ki = 0; ki < cur_k; ++ki) {
                    const uint16_t* src = reinterpret_cast<const uint16_t*>(l1_rm_base + ki * rm_page_bytes);
                    uint16_t* dst = reinterpret_cast<uint16_t*>(l1_a_base + (k0 + ki) * 2048);
                    pack_rm_to_tile_bf16(src, dst, m_rows);
                }
            }
            cb_push_back(cb_in0, kt);

            uint32_t n_done = 0;
            while (n_done < num_work) {
                uint32_t cur_w = (n_done + sub_w <= num_work) ? sub_w : (num_work - n_done);
                uint32_t n_base = start_work + n_done;
                for (uint32_t k0 = 0; k0 < kt; k0 += block_k) {
                    uint32_t cur_k = (k0 + block_k <= kt) ? block_k : (kt - k0);
                    uint32_t b_cnt = cur_k * cur_w;
                    cb_reserve_back(cb_in1, b_cnt);
                    uint32_t l1_b = get_write_ptr(cb_in1);
                    for (uint32_t ki = 0; ki < cur_k; ++ki) {
                        uint32_t row_off = b_tile_offset + (k0 + ki) * nt_stride + n_base;
                        for (uint32_t wi = 0; wi < cur_w; ++wi) {
                            noc_async_read_page(row_off + wi, s1, l1_b);
                            l1_b += b_tile_bytes;
                        }
                    }
                    noc_async_read_barrier();
                    cb_push_back(cb_in1, b_cnt);
                }
                n_done += cur_w;
            }
        } else {
            uint32_t l1_rm_base = get_write_ptr(cb_a_rm);
            uint32_t n_done = 0;
            while (n_done < num_work) {
                uint32_t cur_w = (n_done + sub_w <= num_work) ? sub_w : (num_work - n_done);
                uint32_t n_base = start_work + n_done;
                for (uint32_t k0 = 0; k0 < kt; k0 += block_k) {
                    uint32_t cur_k = (k0 + block_k <= kt) ? block_k : (kt - k0);
                    uint32_t b_cnt = cur_k * cur_w;
                    cb_reserve_back(cb_in0, cur_k);
                    cb_reserve_back(cb_in1, b_cnt);
                    uint32_t l1_a = get_write_ptr(cb_in0);
                    uint32_t l1_b = get_write_ptr(cb_in1);
                    for (uint32_t ki = 0; ki < cur_k; ++ki) {
                        noc_async_read_page(k0 + ki, s0, l1_rm_base + ki * rm_page_bytes);
                        uint32_t row_off = b_tile_offset + (k0 + ki) * nt_stride + n_base;
                        for (uint32_t wi = 0; wi < cur_w; ++wi) {
                            noc_async_read_page(row_off + wi, s1, l1_b);
                            l1_b += b_tile_bytes;
                        }
                    }
                    noc_async_read_barrier();
                    for (uint32_t ki = 0; ki < cur_k; ++ki) {
                        const uint16_t* src = reinterpret_cast<const uint16_t*>(l1_rm_base + ki * rm_page_bytes);
                        uint16_t* dst = reinterpret_cast<uint16_t*>(l1_a + ki * 2048);
                        pack_rm_to_tile_bf16(src, dst, m_rows);
                    }
                    cb_push_back(cb_in0, cur_k);
                    cb_push_back(cb_in1, b_cnt);
                }
                n_done += cur_w;
            }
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
            for (uint32_t k0 = 0; k0 < kt; k0 += block_k) {
                uint32_t cur_k = (k0 + block_k <= kt) ? block_k : (kt - k0);
                uint32_t a_cnt = cur_h * cur_k;
                uint32_t b_cnt = cur_k * cur_w;
                cb_reserve_back(cb_in0, a_cnt);
                cb_reserve_back(cb_in1, b_cnt);
                uint32_t l1_a = get_write_ptr(cb_in0);
                uint32_t l1_b = get_write_ptr(cb_in1);
                for (uint32_t hi = 0; hi < cur_h; ++hi) {
                    uint32_t a_row = (m0 + hi) * kt + k0;
                    for (uint32_t ki = 0; ki < cur_k; ++ki) {
                        noc_async_read_page(a_row + ki, s0, l1_a);
                        l1_a += 2048;
                    }
                }
                for (uint32_t ki = 0; ki < cur_k; ++ki) {
                    uint32_t b_row = b_tile_offset + (k0 + ki) * nt_stride + n0;
                    for (uint32_t wi = 0; wi < cur_w; ++wi) {
                        noc_async_read_page(b_row + wi, s1, l1_b);
                        l1_b += b_tile_bytes;
                    }
                }
                noc_async_read_barrier();
                cb_push_back(cb_in0, a_cnt);
                cb_push_back(cb_in1, b_cnt);
            }
        }
    }
}
