#include <cstdint>
#include "api/dataflow/dataflow_api.h"
#include "../bh_qwen4_layout.hpp"

void kernel_main() {
    uint32_t route_addr = get_arg_val<uint32_t>(0);
    uint32_t act_addr = get_arg_val<uint32_t>(1);
    uint32_t bank_id = get_arg_val<uint32_t>(2);
    uint32_t sub_idx = get_arg_val<uint32_t>(3);
    uint32_t n_sub = get_arg_val<uint32_t>(4);

    constexpr uint32_t route_page_bytes = static_cast<uint32_t>(sizeof(BhRouteMeta));
    constexpr uint32_t dist_x_helper = get_compile_time_arg_val(0);
    constexpr auto r_args = TensorAccessorArgs<1>();
    const auto r_acc = TensorAccessor(r_args, route_addr, route_page_bytes);
    constexpr auto a_args = TensorAccessorArgs<r_args.next_compile_time_args_offset()>();
    constexpr tt::CBIndex cb_route = tt::CBIndex::c_2;
    constexpr tt::CBIndex cb_st0_go = tt::CBIndex::c_6;
    constexpr tt::CBIndex cb_st0_done = tt::CBIndex::c_7;
    constexpr tt::CBIndex cb_out = tt::CBIndex::c_16;
    const uint32_t a_tb = get_tile_size(cb_out);
    const auto a_acc = TensorAccessor(a_args, act_addr, a_tb);

    if constexpr (dist_x_helper == 1u) {
        for (;;) {
            cb_wait_front(cb_st0_go, 1u);
            invalidate_l1_cache();
            const volatile uint32_t* gm = reinterpret_cast<const volatile uint32_t*>(get_read_ptr(cb_st0_go));
            uint32_t tag = gm[0];
            uint32_t l1_c0 = gm[1];
            uint32_t l1_xh = gm[2];
            cb_pop_front(cb_st0_go, 1u);
            if (tag == 0u) {
                break;
            }
            uint32_t tag0 = tag - 1u;
            uint32_t s = tag0 >> 1;
            uint32_t h = tag0 & 1u;
            uint32_t kp = (h << 1) | 1u;
            uint32_t dst_kp_base = l1_xh + (((s << 2) + kp) << 15);
            for (uint32_t lk = 0u; lk < 16u; ++lk) {
                const uint32_t* s32 = reinterpret_cast<const uint32_t*>(l1_c0 + ((16u + lk) << 11));
                uint32_t dst_kp = dst_kp_base + (lk << 6);
                for (uint32_t r = 0u; r < 32u; ++r) {
                    uint32_t sf0 = ((r >> 4) << 8) + ((r & 15u) << 3);
                    uint32_t sf1 = sf0 + 128u;
                    uint32_t* d32 = reinterpret_cast<uint32_t*>(dst_kp + (r << 10));
                    uint32_t a0 = s32[sf0 + 0u];
                    uint32_t a1 = s32[sf0 + 1u];
                    uint32_t a2 = s32[sf0 + 2u];
                    uint32_t a3 = s32[sf0 + 3u];
                    uint32_t a4 = s32[sf0 + 4u];
                    uint32_t a5 = s32[sf0 + 5u];
                    uint32_t a6 = s32[sf0 + 6u];
                    uint32_t a7 = s32[sf0 + 7u];
                    d32[0] = a0;
                    d32[1] = a1;
                    d32[2] = a2;
                    d32[3] = a3;
                    d32[4] = a4;
                    d32[5] = a5;
                    d32[6] = a6;
                    d32[7] = a7;
                    uint32_t b0 = s32[sf1 + 0u];
                    uint32_t b1 = s32[sf1 + 1u];
                    uint32_t b2 = s32[sf1 + 2u];
                    uint32_t b3 = s32[sf1 + 3u];
                    uint32_t b4 = s32[sf1 + 4u];
                    uint32_t b5 = s32[sf1 + 5u];
                    uint32_t b6 = s32[sf1 + 6u];
                    uint32_t b7 = s32[sf1 + 7u];
                    d32[8] = b0;
                    d32[9] = b1;
                    d32[10] = b2;
                    d32[11] = b3;
                    d32[12] = b4;
                    d32[13] = b5;
                    d32[14] = b6;
                    d32[15] = b7;
                }
            }
            const uint32_t f_xh = *reinterpret_cast<const volatile uint32_t*>(dst_kp_base + 32764u);
            asm volatile("addi zero, %0, 0" :: "r"(f_xh) : "memory");
            cb_reserve_back(cb_st0_done, 1u);
            cb_push_back(cb_st0_done, 1u);
        }
    }

    cb_wait_front(cb_route, 1);
    invalidate_l1_cache();
    const BhRouteMeta* route = reinterpret_cast<const BhRouteMeta*>(get_read_ptr(cb_route));
    uint32_t n_groups = route->n_exp_groups;
    if (n_groups > BH_MAX_EXP_GROUPS) {
        n_groups = BH_MAX_EXP_GROUPS;
    }

    if constexpr (dist_x_helper == 2u || dist_x_helper == 3u) {
        constexpr uint32_t n_h_words = (dist_x_helper == 3u) ? 26u : 46u;
        uint8_t hx[92];
        uint8_t hy[92];
        for (uint32_t w = 0u; w < n_h_words; ++w) {
            uint32_t pk = get_arg_val<uint32_t>(5u + w);
            hx[(w << 1) + 0u] = static_cast<uint8_t>((pk >> 8) & 0xFFu);
            hy[(w << 1) + 0u] = static_cast<uint8_t>(pk & 0xFFu);
            hx[(w << 1) + 1u] = static_cast<uint8_t>((pk >> 24) & 0xFFu);
            hy[(w << 1) + 1u] = static_cast<uint8_t>((pk >> 16) & 0xFFu);
        }
        uint16_t my_bis[1024];
        uint32_t total_m = 0u;
        uint32_t done_g = 0u;
        uint32_t vjob = 0u;
        for (uint32_t gi = 0u; gi < n_groups && done_g < 192u; ++gi) {
            const BhExpGroup& eg = route->exp_groups[gi];
            for (uint32_t off = 0u; off < eg.b_cnt && done_g < 192u; off += 8u) {
                uint32_t c_cnt = (off + 8u <= eg.b_cnt) ? 8u : (eg.b_cnt - off);
                if ((vjob % n_sub) == sub_idx) {
                    ++done_g;
                    uint32_t b_start = eg.b_start + off;
                    for (uint32_t m = 0u; m < c_cnt; ++m) {
                        if (total_m < 1024u) {
                            my_bis[total_m++] = static_cast<uint16_t>(b_start + m);
                        }
                    }
                }
                ++vjob;
            }
        }
        uint32_t written_m = 0u;
        for (;;) {
            while (!cb_pages_available_at_front(cb_st0_go, 1)) {
                if (written_m < total_m && cb_pages_available_at_front(cb_out, 2)) {
                    uint32_t l1_r = get_read_ptr(cb_out);
                    uint32_t page_base = static_cast<uint32_t>(my_bis[written_m]) * 16u + bank_id * 2u;
                    noc_async_write_page(page_base + 0u, a_acc, l1_r);
                    noc_async_write_page(page_base + 1u, a_acc, l1_r + a_tb);
                    noc_async_writes_flushed();
                    cb_pop_front(cb_out, 2u);
                    ++written_m;
                }
            }
            cb_wait_front(cb_st0_go, 1u);
            invalidate_l1_cache();
            const volatile uint32_t* gm = reinterpret_cast<const volatile uint32_t*>(get_read_ptr(cb_st0_go));
            uint32_t tag = gm[0];
            uint32_t kp = gm[1];
            uint32_t l1_rm = gm[2];
            uint32_t x_hold_base = gm[3];
            cb_pop_front(cb_st0_go, 1u);
            if (tag == 0u) {
                break;
            }
            const BhBucketMeta& bm = route->buckets[tag - 1u];
            uint32_t cnt = bm.cnt;
            if (cnt > 32u) {
                cnt = 32u;
            }
            uint32_t mid = cnt >> 1;
            for (uint32_t r = mid; r < cnt; ++r) {
                uint32_t tok = bm.tok[r];
                uint32_t tm = tok >> 5;
                uint32_t tr = tok & 31u;
                uint32_t hid = 0u;
                uint32_t slot = 0u;
                if constexpr (dist_x_helper == 3u) {
                    slot = (tm >= 104u) ? 2u : ((tm >= 52u) ? 1u : 0u);
                    hid = tm - slot * 52u;
                } else {
                    hid = tm >> 1;
                    slot = tm & 1u;
                }
                uint32_t src_addr = x_hold_base + (((slot << 2) + kp) << 15) + (tr << 10);
                noc_async_read(get_noc_addr(hx[hid], hy[hid], src_addr), l1_rm + (r << 10), 1024u);
            }
            noc_async_read_barrier();
            cb_reserve_back(cb_st0_done, 1u);
            cb_push_back(cb_st0_done, 1u);
            while (written_m < total_m && cb_pages_available_at_front(cb_out, 2)) {
                uint32_t l1_r = get_read_ptr(cb_out);
                uint32_t page_base = static_cast<uint32_t>(my_bis[written_m]) * 16u + bank_id * 2u;
                noc_async_write_page(page_base + 0u, a_acc, l1_r);
                noc_async_write_page(page_base + 1u, a_acc, l1_r + a_tb);
                noc_async_writes_flushed();
                cb_pop_front(cb_out, 2u);
                ++written_m;
            }
        }
        while (written_m < total_m) {
            cb_wait_front(cb_out, 2u);
            uint32_t l1_r = get_read_ptr(cb_out);
            uint32_t page_base = static_cast<uint32_t>(my_bis[written_m]) * 16u + bank_id * 2u;
            noc_async_write_page(page_base + 0u, a_acc, l1_r);
            noc_async_write_page(page_base + 1u, a_acc, l1_r + a_tb);
            noc_async_writes_flushed();
            cb_pop_front(cb_out, 2u);
            ++written_m;
        }
    } else if constexpr (dist_x_helper != 0u) {
        uint32_t done_g = 0u;
        uint32_t vjob = 0u;
        for (uint32_t gi = 0u; gi < n_groups && done_g < 192u; ++gi) {
            const BhExpGroup& eg = route->exp_groups[gi];
            for (uint32_t off = 0u; off < eg.b_cnt && done_g < 192u; off += 8u) {
                uint32_t c_cnt = (off + 8u <= eg.b_cnt) ? 8u : (eg.b_cnt - off);
                if ((vjob % n_sub) == sub_idx) {
                    ++done_g;
                    uint32_t b_start = eg.b_start + off;
                    for (uint32_t m = 0u; m < c_cnt; ++m) {
                        uint32_t bi = b_start + m;
                        cb_wait_front(cb_out, 2u);
                        uint32_t l1_r = get_read_ptr(cb_out);
                        uint32_t page_base = bi * 16u + bank_id * 2u;
                        noc_async_write_page(page_base + 0u, a_acc, l1_r);
                        noc_async_write_page(page_base + 1u, a_acc, l1_r + a_tb);
                        noc_async_writes_flushed();
                        cb_pop_front(cb_out, 2u);
                    }
                }
                ++vjob;
            }
        }
    } else {
        for (uint32_t gi = sub_idx; gi < n_groups; gi += n_sub) {
            const BhExpGroup& eg = route->exp_groups[gi];
            uint32_t b_start = eg.b_start;
            uint32_t b_cnt = eg.b_cnt;
            for (uint32_t m = 0u; m < b_cnt; ++m) {
                uint32_t bi = b_start + m;
                cb_wait_front(cb_out, 2u);
                uint32_t l1_r = get_read_ptr(cb_out);
                uint32_t page_base = bi * 16u + bank_id * 2u;
                noc_async_write_page(page_base + 0u, a_acc, l1_r);
                noc_async_write_page(page_base + 1u, a_acc, l1_r + a_tb);
                noc_async_writes_flushed();
                cb_pop_front(cb_out, 2u);
            }
        }
    }
    cb_pop_front(cb_route, 1);
    noc_async_write_barrier();
    noc_async_atomic_barrier();
}
