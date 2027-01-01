#include <cstdint>
#include "api/dataflow/dataflow_api.h"
#include "../bh_qwen4_layout.hpp"

void kernel_main() {
    uint32_t route_addr = get_arg_val<uint32_t>(0);
    uint32_t x_addr = get_arg_val<uint32_t>(1);
    uint32_t w_gu_addr = get_arg_val<uint32_t>(2);
    uint32_t bank_id = get_arg_val<uint32_t>(3);
    uint32_t exp_gu_stride = get_arg_val<uint32_t>(4);
    uint32_t kt = get_arg_val<uint32_t>(5);
    uint32_t block_k = get_arg_val<uint32_t>(6);
    uint32_t sub_idx = get_arg_val<uint32_t>(7);
    uint32_t n_sub = get_arg_val<uint32_t>(8);
    uint32_t sync_l1_addr = get_arg_val<uint32_t>(9);
    uint32_t single_tok = get_arg_val<uint32_t>(10);
    uint32_t mx_start = get_arg_val<uint32_t>(11);
    uint32_t my_start = get_arg_val<uint32_t>(12);
    uint32_t mx_end = get_arg_val<uint32_t>(13);
    uint32_t my_end = get_arg_val<uint32_t>(14);
    uint32_t n_dests = get_arg_val<uint32_t>(15);
    uint32_t sender_x = get_arg_val<uint32_t>(16);
    uint32_t sender_y = get_arg_val<uint32_t>(17);
    uint32_t sender_sem_id = get_arg_val<uint32_t>(18);
    uint32_t recv_sem_id = get_arg_val<uint32_t>(19);
    uint32_t valid_sem_id = get_arg_val<uint32_t>(20);

    constexpr uint32_t x_mcast_mode = get_compile_time_arg_val(0);
    constexpr uint32_t preweight = get_compile_time_arg_val(1);
    constexpr uint32_t route_page_bytes = static_cast<uint32_t>(sizeof(BhRouteMeta));
    constexpr auto r_args = TensorAccessorArgs<2>();
    const auto r_acc = TensorAccessor(r_args, route_addr, route_page_bytes);
    constexpr auto x_args = TensorAccessorArgs<r_args.next_compile_time_args_offset()>();
    const auto x_acc = TensorAccessor(x_args, x_addr, 2048u);

    constexpr tt::CBIndex cb_in0 = tt::CBIndex::c_0;
    constexpr tt::CBIndex cb_in1 = (x_mcast_mode >= 5u) ? tt::CBIndex::c_8 : tt::CBIndex::c_1;
    constexpr tt::CBIndex cb_route = tt::CBIndex::c_2;
    constexpr tt::CBIndex cb_wt = (x_mcast_mode >= 5u) ? tt::CBIndex::c_1 : tt::CBIndex::c_3;
    constexpr tt::CBIndex cb_rm_a = tt::CBIndex::c_4;
    constexpr tt::CBIndex cb_x_hold = tt::CBIndex::c_5;
    constexpr tt::CBIndex cb_til_out = tt::CBIndex::c_5;
    constexpr tt::CBIndex cb_st0_go = tt::CBIndex::c_6;
    constexpr tt::CBIndex cb_st0_done = tt::CBIndex::c_7;

    const uint32_t b_tile_bytes = get_tile_size(cb_in1);
    cb_reserve_back(cb_route, 1);
    uint32_t l1_route = get_write_ptr(cb_route);

    const uint32_t sender_sem_addr = get_semaphore(sender_sem_id);
    const uint32_t recv_sem_addr = get_semaphore(recv_sem_id);
    const uint32_t valid_sem_addr = get_semaphore(valid_sem_id);
    volatile tt_l1_ptr uint32_t* sender_sem_ptr = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(sender_sem_addr);
    volatile tt_l1_ptr uint32_t* recv_sem_ptr = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(recv_sem_addr);
    const uint64_t sender_sem_noc = get_noc_addr(sender_x, sender_y, sender_sem_addr);
    const uint64_t recv_sem_mcast = get_noc_multicast_addr(mx_start, my_start, mx_end, my_end, recv_sem_addr);

    if constexpr (x_mcast_mode == 2u || x_mcast_mode == 4u || x_mcast_mode == 6u || x_mcast_mode == 7u) {
        noc_semaphore_set(recv_sem_ptr, 0u);
        { const uint32_t f = *recv_sem_ptr; asm volatile("addi zero, %0, 0" :: "r"(f) : "memory"); }
        noc_semaphore_inc(sender_sem_noc, 1u);
        noc_async_atomic_barrier();
        noc_semaphore_wait(recv_sem_ptr, 1u);
    } else {
        uint64_t r_noc0 = r_acc.get_noc_addr(0u);
        uint32_t need_bytes = BH_ROUTE_GRP_BYTES;
        if constexpr (preweight == 0u && x_mcast_mode != 3u && x_mcast_mode != 5u) {
            noc_async_read(r_noc0, l1_route, BH_ROUTE_GRP_BYTES);
            noc_async_read_barrier();
        } else {
            noc_async_read(r_noc0, l1_route, BH_ROUTE_FAST_BYTES);
            noc_async_read_barrier();
            invalidate_l1_cache();
            const BhRouteMeta* rt0 = reinterpret_cast<const BhRouteMeta*>(l1_route);
            uint32_t nb0 = rt0->n_buckets;
            if (nb0 > BH_MAX_BUCKETS) {
                nb0 = BH_MAX_BUCKETS;
            }
            need_bytes = (BH_ROUTE_GRP_BYTES + nb0 * static_cast<uint32_t>(sizeof(BhBucketMeta)) + 63u) & ~63u;
            if (need_bytes > route_page_bytes) {
                need_bytes = route_page_bytes;
            }
            if (need_bytes > BH_ROUTE_FAST_BYTES) {
                noc_async_read(r_noc0 + BH_ROUTE_FAST_BYTES, l1_route + BH_ROUTE_FAST_BYTES, need_bytes - BH_ROUTE_FAST_BYTES);
                noc_async_read_barrier();
            }
        }
        if constexpr (x_mcast_mode == 5u) {
            uint32_t r13_x0 = get_arg_val<uint32_t>(54);
            uint32_t r13_y0 = get_arg_val<uint32_t>(55);
            uint32_t r13_x1 = get_arg_val<uint32_t>(56);
            uint32_t r13_y1 = get_arg_val<uint32_t>(57);
            uint32_t r47_x0 = get_arg_val<uint32_t>(58);
            uint32_t r47_y0 = get_arg_val<uint32_t>(59);
            uint32_t r47_x1 = get_arg_val<uint32_t>(60);
            uint32_t r47_y1 = get_arg_val<uint32_t>(61);
            noc_semaphore_wait(sender_sem_ptr, 7u);
            noc_semaphore_set(sender_sem_ptr, 0u);
            { const uint32_t f = *sender_sem_ptr; asm volatile("addi zero, %0, 0" :: "r"(f) : "memory"); }
            uint32_t off = 0u;
            while (off < need_bytes) {
                uint32_t chunk = need_bytes - off;
                if (chunk > 32768u) {
                    chunk = 32768u;
                }
                noc_async_write_multicast(l1_route + off, get_noc_multicast_addr(r13_x0, r13_y0, r13_x1, r13_y1, l1_route + off), chunk, 3u);
                off += chunk;
            }
            noc_async_write_multicast(l1_route, get_noc_multicast_addr(r47_x0, r47_y0, r47_x1, r47_y1, l1_route), BH_ROUTE_GRP_BYTES, 4u);
            noc_async_write_barrier();
            noc_semaphore_set_multicast(valid_sem_addr, recv_sem_mcast, 7u);
            noc_async_writes_flushed();
        } else if constexpr (x_mcast_mode == 1u || x_mcast_mode == 3u) {
            if (n_dests > 0u) {
                uint32_t send_bytes = (x_mcast_mode == 3u) ? BH_ROUTE_GRP_BYTES : need_bytes;
                noc_semaphore_wait(sender_sem_ptr, n_dests);
                noc_semaphore_set(sender_sem_ptr, 0u);
        { const uint32_t f = *sender_sem_ptr; asm volatile("addi zero, %0, 0" :: "r"(f) : "memory"); }
                uint32_t off = 0u;
                while (off < send_bytes) {
                    uint32_t chunk = send_bytes - off;
                    if (chunk > 32768u) {
                        chunk = 32768u;
                    }
                    uint64_t r_dst = get_noc_multicast_addr(mx_start, my_start, mx_end, my_end, l1_route + off);
                    noc_async_write_multicast(l1_route + off, r_dst, chunk, n_dests);
                    off += chunk;
                }
                noc_async_write_barrier();
                noc_semaphore_set_multicast(valid_sem_addr, recv_sem_mcast, n_dests);
                noc_async_writes_flushed();
            }
        }
    }
    cb_push_back(cb_route, 1);
    invalidate_l1_cache();

    const BhRouteMeta* route = reinterpret_cast<const BhRouteMeta*>(l1_route);
    uint32_t n_groups = route->n_exp_groups;
    if (n_groups > BH_MAX_EXP_GROUPS) {
        n_groups = BH_MAX_EXP_GROUPS;
    }

    struct VJob {
        uint16_t exp;
        uint16_t b_start;
        uint16_t b_cnt;
    };
    VJob my_jobs[192];
    volatile uint32_t* sp = reinterpret_cast<volatile uint32_t*>(sync_l1_addr);
    uint32_t my_n_groups = 0u;
    if constexpr (x_mcast_mode >= 3u) {
        uint32_t vjob = 0u;
        for (uint32_t gi = 0u; gi < n_groups; ++gi) {
            const BhExpGroup& eg = route->exp_groups[gi];
            uint32_t bc = eg.b_cnt;
            for (uint32_t off = 0u; off < bc; off += 8u) {
                uint32_t cc = (off + 8u <= bc) ? 8u : (bc - off);
                if ((vjob % n_sub) == sub_idx) {
                    if (my_n_groups < 192u) {
                        my_jobs[my_n_groups] = {eg.exp, static_cast<uint16_t>(eg.b_start + off), static_cast<uint16_t>(cc)};
                        sp[64u + my_n_groups] = cc;
                    }
                    ++my_n_groups;
                }
                ++vjob;
            }
        }
    } else {
        for (uint32_t gi = sub_idx; gi < n_groups; gi += n_sub) {
            if (my_n_groups < 192u) {
                sp[64u + my_n_groups] = route->exp_groups[gi].b_cnt;
            }
            ++my_n_groups;
        }
    }

    sp[16] = 0u;
    sp[32] = 0u;
    sp[48] = 0u;
    { const uint32_t f = sp[48]; asm volatile("addi zero, %0, 0" :: "r"(f) : "memory"); }
    asm volatile("fence rw, rw" ::: "memory");
    sp[0] = my_n_groups + 1u;
    { const uint32_t f = sp[0]; asm volatile("addi zero, %0, 0" :: "r"(f) : "memory"); }
    do {
        invalidate_l1_cache();
        asm volatile("fence" ::: "memory");
    } while (sp[16] == 0u || sp[32] == 0u || sp[48] == 0u);
    asm volatile("fence rw, rw" ::: "memory");
    sp[0] = 0u;
    sp[16] = 0u;
    sp[32] = 0u;
    sp[48] = 0u;
    uint32_t clr_lim = (my_n_groups <= 192u) ? my_n_groups : 192u;
    for (uint32_t g = 0u; g < clr_lim; ++g) {
        sp[64u + g] = 0u;
    }
    { const uint32_t f = sp[63u + (clr_lim ? clr_lim : 1u)]; asm volatile("addi zero, %0, 0" :: "r"(f) : "memory"); }

    if constexpr (x_mcast_mode >= 5u) {
        uint32_t mt = get_arg_val<uint32_t>(21);
        uint32_t c0_x = get_arg_val<uint32_t>(22);
        uint32_t c0_y = get_arg_val<uint32_t>(23);
        uint32_t st0_arr_sem_addr = get_semaphore(get_arg_val<uint32_t>(24));
        uint32_t st0_go_sem_addr = get_semaphore(get_arg_val<uint32_t>(25));
        uint32_t done_arr_sem_addr = get_semaphore(get_arg_val<uint32_t>(26));
        uint32_t done_go_sem_addr = get_semaphore(get_arg_val<uint32_t>(27));
        uint32_t rdy_sem_addr = get_semaphore(get_arg_val<uint32_t>(28));
        uint32_t rcv_sem_addr[4] = {
            get_semaphore(get_arg_val<uint32_t>(29)),
            get_semaphore(get_arg_val<uint32_t>(30)),
            get_semaphore(get_arg_val<uint32_t>(31)),
            get_semaphore(get_arg_val<uint32_t>(32))
        };
        uint32_t dbl_b = get_arg_val<uint32_t>(33);
        uint32_t my_x = get_arg_val<uint32_t>(34);
        uint32_t my_y = get_arg_val<uint32_t>(35);
        uint32_t gx[4] = {get_arg_val<uint32_t>(36), get_arg_val<uint32_t>(38), get_arg_val<uint32_t>(40), get_arg_val<uint32_t>(42)};
        uint32_t gy[4] = {get_arg_val<uint32_t>(37), get_arg_val<uint32_t>(39), get_arg_val<uint32_t>(41), get_arg_val<uint32_t>(43)};
        volatile tt_l1_ptr uint32_t* st0_arr_ptr = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(st0_arr_sem_addr);
        volatile tt_l1_ptr uint32_t* st0_go_ptr = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(st0_go_sem_addr);
        volatile tt_l1_ptr uint32_t* done_arr_ptr = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(done_arr_sem_addr);
        volatile tt_l1_ptr uint32_t* done_go_ptr = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(done_go_sem_addr);
        volatile tt_l1_ptr uint32_t* rdy_sem_ptr = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(rdy_sem_addr);
        volatile tt_l1_ptr uint32_t* rcv_ptr[4] = {
            reinterpret_cast<volatile tt_l1_ptr uint32_t*>(rcv_sem_addr[0]),
            reinterpret_cast<volatile tt_l1_ptr uint32_t*>(rcv_sem_addr[1]),
            reinterpret_cast<volatile tt_l1_ptr uint32_t*>(rcv_sem_addr[2]),
            reinterpret_cast<volatile tt_l1_ptr uint32_t*>(rcv_sem_addr[3])
        };
        uint64_t g_rdy_noc[4] = {
            get_noc_addr(gx[0], gy[0], rdy_sem_addr),
            get_noc_addr(gx[1], gy[1], rdy_sem_addr),
            get_noc_addr(gx[2], gy[2], rdy_sem_addr),
            get_noc_addr(gx[3], gy[3], rdy_sem_addr)
        };
        const uint32_t full_b_tiles = kt * 4u;
        const uint32_t full_b_bytes = full_b_tiles * b_tile_bytes;

        if constexpr (x_mcast_mode == 7u) {
            uint32_t hid = sub_idx * 4u + (bank_id - 4u);
            uint32_t l1_c0 = get_write_ptr(cb_in0);
            uint32_t l1_xh = get_write_ptr(cb_x_hold);
            for (uint32_t s = 0u; s < 3u; ++s) {
                uint32_t tm = hid + s * 52u;
                if (tm < mt) {
                    uint32_t page_base = tm << 6;
                    for (uint32_t h = 0u; h < 2u; ++h) {
                        uint32_t k_off = h << 5;
                        for (uint32_t lk = 0u; lk < 32u; ++lk) {
                            noc_async_read_page(page_base + k_off + lk, x_acc, l1_c0 + (lk << 11));
                        }
                        noc_async_read_barrier();
                        cb_reserve_back(cb_st0_go, 1u);
                        volatile uint32_t* gm = reinterpret_cast<volatile uint32_t*>(get_write_ptr(cb_st0_go));
                        gm[0] = ((s << 1) | h) + 1u;
                        gm[1] = l1_c0;
                        gm[2] = l1_xh;
                        const uint32_t f_gm = gm[2];
                        asm volatile("addi zero, %0, 0" :: "r"(f_gm) : "memory");
                        cb_push_back(cb_st0_go, 1u);

                        uint32_t kp = h << 1;
                        uint32_t dst_kp_base = l1_xh + (((s << 2) + kp) << 15);
                        for (uint32_t lk = 0u; lk < 16u; ++lk) {
                            const uint32_t* s32 = reinterpret_cast<const uint32_t*>(l1_c0 + (lk << 11));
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
                        cb_wait_front(cb_st0_done, 1u);
                        cb_pop_front(cb_st0_done, 1u);
                    }
                }
            }
            cb_reserve_back(cb_st0_go, 1u);
            volatile uint32_t* gm = reinterpret_cast<volatile uint32_t*>(get_write_ptr(cb_st0_go));
            gm[0] = 0u;
            const uint32_t f_ge = gm[0];
            asm volatile("addi zero, %0, 0" :: "r"(f_ge) : "memory");
            cb_push_back(cb_st0_go, 1u);

            if (hid == 0u) {
                sp[10] = l1_xh;
                const uint32_t f_sp10 = sp[10];
                asm volatile("addi zero, %0, 0" :: "r"(f_sp10) : "memory");
                noc_async_write(sync_l1_addr + 40u, get_noc_addr(c0_x, c0_y, sync_l1_addr + 40u), 4u);
                noc_async_write_barrier();
                sp[10] = 0u;
                { const uint32_t f_sp10z = sp[10]; asm volatile("addi zero, %0, 0" :: "r"(f_sp10z) : "memory"); }
            }
            noc_semaphore_inc(get_noc_addr(c0_x, c0_y, st0_arr_sem_addr), 1u);
            noc_async_atomic_barrier();

            uint32_t lim_g = (my_n_groups <= 192u) ? my_n_groups : 192u;
            if (lim_g > 0u) {
                cb_reserve_back(cb_in1, full_b_tiles);
                noc_async_read(get_noc_addr_from_bank_id<true>(bank_id, w_gu_addr + my_jobs[0].exp * exp_gu_stride), get_write_ptr(cb_in1), full_b_bytes);
            }
            for (uint32_t ji = 0u; ji < lim_g; ++ji) {
                noc_async_read_barrier();
                cb_push_back(cb_in1, full_b_tiles);
                if (dbl_b != 0u && ji + 1u < lim_g) {
                    cb_reserve_back(cb_in1, full_b_tiles);
                    noc_async_read(get_noc_addr_from_bank_id<true>(bank_id, w_gu_addr + my_jobs[ji + 1u].exp * exp_gu_stride), get_write_ptr(cb_in1), full_b_bytes);
                }
                uint32_t c_cnt = my_jobs[ji].b_cnt;
                for (uint32_t m = 0u; m < c_cnt; ++m) {
                    cb_reserve_back(cb_wt, 1u);
                    cb_reserve_back(cb_in0, 64u);
                    for (uint32_t k = 0u; k < 4u; ++k) {
                        noc_semaphore_set(rcv_ptr[k], 0u);
                    }
                    { const uint32_t f = *rcv_ptr[3]; asm volatile("addi zero, %0, 0" :: "r"(f) : "memory"); }
                    for (uint32_t k = 0u; k < 4u; ++k) {
                        noc_semaphore_inc(g_rdy_noc[k], 1u);
                    }
                    noc_async_atomic_barrier();
                    for (uint32_t k = 0u; k < 4u; ++k) {
                        noc_semaphore_wait(rcv_ptr[k], 1u);
                    }
                    cb_push_back(cb_wt, 1u);
                    cb_push_back(cb_in0, 64u);
                }
                if (dbl_b == 0u && ji + 1u < lim_g) {
                    cb_reserve_back(cb_in1, full_b_tiles);
                    noc_async_read(get_noc_addr_from_bank_id<true>(bank_id, w_gu_addr + my_jobs[ji + 1u].exp * exp_gu_stride), get_write_ptr(cb_in1), full_b_bytes);
                }
            }
            noc_semaphore_wait(done_go_ptr, 1u);
            noc_semaphore_set(done_go_ptr, 0u);
            { const uint32_t f = *done_go_ptr; asm volatile("addi zero, %0, 0" :: "r"(f) : "memory"); }
            noc_async_write_barrier();
            noc_async_atomic_barrier();
            return;
        } else {
            uint32_t ma_x0 = get_arg_val<uint32_t>(44);
            uint32_t ma_y0 = get_arg_val<uint32_t>(45);
            uint32_t ma_x1 = get_arg_val<uint32_t>(46);
            uint32_t ma_y1 = get_arg_val<uint32_t>(47);
            uint32_t ma_nd = get_arg_val<uint32_t>(48);
            uint32_t mb_x0 = get_arg_val<uint32_t>(49);
            uint32_t mb_y0 = get_arg_val<uint32_t>(50);
            uint32_t mb_x1 = get_arg_val<uint32_t>(51);
            uint32_t mb_y1 = get_arg_val<uint32_t>(52);
            uint32_t mb_nd = get_arg_val<uint32_t>(53);
            uint8_t hx[52];
            uint8_t hy[52];
            for (uint32_t w = 0u; w < 26u; ++w) {
                uint32_t pk = get_arg_val<uint32_t>(82u + w);
                hx[(w << 1) + 0u] = static_cast<uint8_t>((pk >> 8) & 0xFFu);
                hy[(w << 1) + 0u] = static_cast<uint8_t>(pk & 0xFFu);
                hx[(w << 1) + 1u] = static_cast<uint8_t>((pk >> 24) & 0xFFu);
                hy[(w << 1) + 1u] = static_cast<uint8_t>((pk >> 16) & 0xFFu);
            }
            uint32_t l1_rm_init = get_write_ptr(cb_rm_a);
            uint32_t* rz = reinterpret_cast<uint32_t*>(l1_rm_init);
            for (uint32_t i = 0u; i < 8192u; ++i) {
                rz[i] = 0u;
            }
            const uint32_t f_rz = *reinterpret_cast<const volatile uint32_t*>(l1_rm_init + 32764u);
            asm volatile("addi zero, %0, 0" :: "r"(f_rz) : "memory");

            uint32_t x_hold_base = 0u;
            if (sub_idx == 0u && bank_id == 0u) {
                uint32_t s0_x0 = get_arg_val<uint32_t>(62);
                uint32_t s0_y0 = get_arg_val<uint32_t>(63);
                uint32_t s0_x1 = get_arg_val<uint32_t>(64);
                uint32_t s0_y1 = get_arg_val<uint32_t>(65);
                uint32_t s1_x0 = get_arg_val<uint32_t>(66);
                uint32_t s1_y0 = get_arg_val<uint32_t>(67);
                uint32_t s1_x1 = get_arg_val<uint32_t>(68);
                uint32_t s1_y1 = get_arg_val<uint32_t>(69);
                uint32_t s2_x0 = get_arg_val<uint32_t>(70);
                uint32_t s2_y0 = get_arg_val<uint32_t>(71);
                uint32_t s2_x1 = get_arg_val<uint32_t>(72);
                uint32_t s2_y1 = get_arg_val<uint32_t>(73);
                noc_semaphore_wait(st0_arr_ptr, 52u);
                noc_semaphore_set(st0_arr_ptr, 0u);
                { const uint32_t f = *st0_arr_ptr; asm volatile("addi zero, %0, 0" :: "r"(f) : "memory"); }
                invalidate_l1_cache();
                x_hold_base = sp[10];
                noc_async_write_multicast(sync_l1_addr + 40u, get_noc_multicast_addr(s0_x0, s0_y0, s0_x1, s0_y1, sync_l1_addr + 40u), 4u, 10u);
                noc_async_write_multicast(sync_l1_addr + 40u, get_noc_multicast_addr(s1_x0, s1_y0, s1_x1, s1_y1, sync_l1_addr + 40u), 4u, 33u);
                noc_async_write_multicast(sync_l1_addr + 40u, get_noc_multicast_addr(s2_x0, s2_y0, s2_x1, s2_y1, sync_l1_addr + 40u), 4u, 8u);
                noc_async_write_barrier();
                sp[10] = 0u;
                { const uint32_t f_sp10z = sp[10]; asm volatile("addi zero, %0, 0" :: "r"(f_sp10z) : "memory"); }
                noc_semaphore_set_multicast(valid_sem_addr, get_noc_multicast_addr(s0_x0, s0_y0, s0_x1, s0_y1, st0_go_sem_addr), 10u);
                noc_semaphore_set_multicast(valid_sem_addr, get_noc_multicast_addr(s1_x0, s1_y0, s1_x1, s1_y1, st0_go_sem_addr), 33u);
                noc_semaphore_set_multicast(valid_sem_addr, get_noc_multicast_addr(s2_x0, s2_y0, s2_x1, s2_y1, st0_go_sem_addr), 8u);
                noc_async_writes_flushed();
            } else {
                noc_semaphore_wait(st0_go_ptr, 1u);
                noc_semaphore_set(st0_go_ptr, 0u);
                { const uint32_t f = *st0_go_ptr; asm volatile("addi zero, %0, 0" :: "r"(f) : "memory"); }
                invalidate_l1_cache();
                x_hold_base = sp[10];
                sp[10] = 0u;
                { const uint32_t f_sp10z = sp[10]; asm volatile("addi zero, %0, 0" :: "r"(f_sp10z) : "memory"); }
            }

            uint32_t lim_g = (my_n_groups <= 192u) ? my_n_groups : 192u;
            if (lim_g > 0u) {
                cb_reserve_back(cb_in1, full_b_tiles);
                noc_async_read(get_noc_addr_from_bank_id<true>(bank_id, w_gu_addr + my_jobs[0].exp * exp_gu_stride), get_write_ptr(cb_in1), full_b_bytes);
            }
            const uint32_t b_off_bytes = bank_id * 17408u;
            for (uint32_t ji = 0u; ji < lim_g; ++ji) {
                noc_async_read_barrier();
                cb_push_back(cb_in1, full_b_tiles);
                uint32_t b_start = my_jobs[ji].b_start;
                uint32_t c_cnt = my_jobs[ji].b_cnt;
                bool prefetched_nxt = false;
                for (uint32_t m = 0u; m < c_cnt; ++m) {
                    uint32_t bi = b_start + m;
                    const BhBucketMeta& bm = route->buckets[bi];
                    uint32_t cnt = bm.cnt;
                    if (cnt > 32u) {
                        cnt = 32u;
                    }
                    uint32_t mid = cnt >> 1;
                    cb_reserve_back(cb_rm_a, 16u);
                    uint32_t l1_rm = get_write_ptr(cb_rm_a);
                    cb_reserve_back(cb_st0_go, 1u);
                    volatile uint32_t* gm = reinterpret_cast<volatile uint32_t*>(get_write_ptr(cb_st0_go));
                    gm[0] = bi + 1u;
                    gm[1] = bank_id;
                    gm[2] = l1_rm;
                    gm[3] = x_hold_base;
                    const uint32_t f_gm = gm[3];
                    asm volatile("addi zero, %0, 0" :: "r"(f_gm) : "memory");
                    cb_push_back(cb_st0_go, 1u);

                    for (uint32_t r = 0u; r < mid; ++r) {
                        uint32_t tok = bm.tok[r];
                        uint32_t tm = tok >> 5;
                        uint32_t tr = tok & 31u;
                        uint32_t slot = (tm >= 104u) ? 2u : ((tm >= 52u) ? 1u : 0u);
                        uint32_t hid = tm - slot * 52u;
                        uint32_t src_addr = x_hold_base + (((slot << 2) + bank_id) << 15) + (tr << 10);
                        noc_async_read(get_noc_addr(hx[hid], hy[hid], src_addr), l1_rm + (r << 10), 1024u);
                    }
                    noc_async_read_barrier();
                    if (m + 1u == c_cnt && ji + 1u < lim_g) {
                        cb_reserve_back(cb_in1, full_b_tiles);
                        noc_async_read(get_noc_addr_from_bank_id<true>(bank_id, w_gu_addr + my_jobs[ji + 1u].exp * exp_gu_stride), get_write_ptr(cb_in1), full_b_bytes);
                        prefetched_nxt = true;
                    }
                    cb_wait_front(cb_st0_done, 1u);
                    cb_pop_front(cb_st0_done, 1u);
                    cb_push_back(cb_rm_a, 16u);

                    cb_reserve_back(cb_wt, 1u);
                    cb_reserve_back(cb_in0, 64u);
                    uint32_t l1_wt = get_write_ptr(cb_wt);
                    uint32_t l1_in0 = get_write_ptr(cb_in0);
                    if constexpr (x_mcast_mode == 5u) {
                        uint16_t* wp = reinterpret_cast<uint16_t*>(l1_wt);
                        for (uint32_t r = 0u; r < cnt; ++r) {
                            wp[r] = bm.wt_bf16[r];
                        }
                        for (uint32_t r = cnt; r < 32u; ++r) {
                            wp[r] = 0u;
                        }
                        const uint32_t f_wt = *reinterpret_cast<const volatile uint32_t*>(l1_wt + 60u);
                        asm volatile("addi zero, %0, 0" :: "r"(f_wt) : "memory");
                    }
                    for (uint32_t k = 0u; k < 4u; ++k) {
                        if (k != bank_id) {
                            noc_semaphore_set(rcv_ptr[k], 0u);
                        }
                    }
                    { const uint32_t f = *rcv_ptr[(bank_id + 1u) & 3u]; asm volatile("addi zero, %0, 0" :: "r"(f) : "memory"); }
                    for (uint32_t k = 0u; k < 4u; ++k) {
                        if (k != bank_id) {
                            noc_semaphore_inc(g_rdy_noc[k], 1u);
                        }
                    }
                    noc_async_atomic_barrier();

                    cb_wait_front(cb_til_out, 16u);
                    uint32_t l1_til = get_read_ptr(cb_til_out);
                    noc_semaphore_wait(rdy_sem_ptr, 7u);
                    noc_semaphore_set(rdy_sem_ptr, 0u);
                    { const uint32_t f = *rdy_sem_ptr; asm volatile("addi zero, %0, 0" :: "r"(f) : "memory"); }
                    uint32_t dst_off = l1_in0 + b_off_bytes;
                    noc_async_write(l1_til, get_noc_addr(my_x, my_y, dst_off), 17408u);
                    if constexpr (x_mcast_mode == 5u) {
                        noc_async_write_multicast(l1_wt, get_noc_multicast_addr(ma_x0, ma_y0, ma_x1, ma_y1, l1_wt), 64u, ma_nd);
                    }
                    noc_async_write_multicast(l1_til, get_noc_multicast_addr(ma_x0, ma_y0, ma_x1, ma_y1, dst_off), 17408u, ma_nd);
                    if (mb_nd > 0u) {
                        noc_async_write_multicast(l1_til, get_noc_multicast_addr(mb_x0, mb_y0, mb_x1, mb_y1, dst_off), 17408u, mb_nd);
                    }
                    noc_async_write_barrier();
                    noc_semaphore_set_multicast(valid_sem_addr, get_noc_multicast_addr(ma_x0, ma_y0, ma_x1, ma_y1, rcv_sem_addr[bank_id]), ma_nd);
                    if (mb_nd > 0u) {
                        noc_semaphore_set_multicast(valid_sem_addr, get_noc_multicast_addr(mb_x0, mb_y0, mb_x1, mb_y1, rcv_sem_addr[bank_id]), mb_nd);
                    }
                    noc_async_writes_flushed();
                    cb_pop_front(cb_til_out, 16u);

                    for (uint32_t k = 0u; k < 4u; ++k) {
                        if (k != bank_id) {
                            noc_semaphore_wait(rcv_ptr[k], 1u);
                        }
                    }
                    cb_push_back(cb_wt, 1u);
                    cb_push_back(cb_in0, 64u);
                }
                if (!prefetched_nxt && ji + 1u < lim_g) {
                    cb_reserve_back(cb_in1, full_b_tiles);
                    noc_async_read(get_noc_addr_from_bank_id<true>(bank_id, w_gu_addr + my_jobs[ji + 1u].exp * exp_gu_stride), get_write_ptr(cb_in1), full_b_bytes);
                }
            }
            cb_reserve_back(cb_st0_go, 1u);
            volatile uint32_t* gm_end = reinterpret_cast<volatile uint32_t*>(get_write_ptr(cb_st0_go));
            gm_end[0] = 0u;
            const uint32_t f_ge = gm_end[0];
            asm volatile("addi zero, %0, 0" :: "r"(f_ge) : "memory");
            cb_push_back(cb_st0_go, 1u);

            noc_async_write_barrier();
            if (sub_idx == 0u && bank_id == 0u) {
                uint32_t d1_x0 = get_arg_val<uint32_t>(74);
                uint32_t d1_y0 = get_arg_val<uint32_t>(75);
                uint32_t d1_x1 = get_arg_val<uint32_t>(76);
                uint32_t d1_y1 = get_arg_val<uint32_t>(77);
                uint32_t d2_x0 = get_arg_val<uint32_t>(78);
                uint32_t d2_y0 = get_arg_val<uint32_t>(79);
                uint32_t d2_x1 = get_arg_val<uint32_t>(80);
                uint32_t d2_y1 = get_arg_val<uint32_t>(81);
                noc_semaphore_wait(done_arr_ptr, 51u);
                noc_semaphore_set(done_arr_ptr, 0u);
                { const uint32_t f = *done_arr_ptr; asm volatile("addi zero, %0, 0" :: "r"(f) : "memory"); }
                noc_semaphore_set_multicast(valid_sem_addr, get_noc_multicast_addr(d1_x0, d1_y0, d1_x1, d1_y1, done_go_sem_addr), 44u);
                noc_semaphore_set_multicast(valid_sem_addr, get_noc_multicast_addr(d2_x0, d2_y0, d2_x1, d2_y1, done_go_sem_addr), 8u);
                noc_async_writes_flushed();
            } else {
                noc_semaphore_inc(get_noc_addr(c0_x, c0_y, done_arr_sem_addr), 1u);
            }
            noc_async_write_barrier();
            noc_async_atomic_barrier();
            return;
        }
    }

    if constexpr (x_mcast_mode == 3u || x_mcast_mode == 4u) {
        uint32_t mt = get_arg_val<uint32_t>(21);
        uint32_t c0_x = get_arg_val<uint32_t>(22);
        uint32_t c0_y = get_arg_val<uint32_t>(23);
        uint32_t st0_arr_sem_addr = get_semaphore(get_arg_val<uint32_t>(24));
        uint32_t st0_go_sem_addr = get_semaphore(get_arg_val<uint32_t>(25));
        uint32_t done_arr_sem_addr = get_semaphore(get_arg_val<uint32_t>(26));
        uint32_t done_go_sem_addr = get_semaphore(get_arg_val<uint32_t>(27));
        volatile tt_l1_ptr uint32_t* st0_arr_ptr = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(st0_arr_sem_addr);
        volatile tt_l1_ptr uint32_t* st0_go_ptr = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(st0_go_sem_addr);
        volatile tt_l1_ptr uint32_t* done_arr_ptr = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(done_arr_sem_addr);
        volatile tt_l1_ptr uint32_t* done_go_ptr = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(done_go_sem_addr);
        const uint32_t full_b_tiles = kt * 4u;
        const uint32_t full_b_bytes = full_b_tiles * b_tile_bytes;

        if constexpr (x_mcast_mode == 4u) {
            uint32_t hid = sub_idx * 7u + (bank_id - 1u);
            uint32_t l1_c0 = get_write_ptr(cb_in0);
            uint32_t l1_xh = get_write_ptr(cb_x_hold);
            for (uint32_t s = 0u; s < 2u; ++s) {
                uint32_t tm = (hid << 1) + s;
                if (tm < mt) {
                    uint32_t page_base = tm << 6;
                    for (uint32_t h = 0u; h < 2u; ++h) {
                        uint32_t k_off = h << 5;
                        for (uint32_t lk = 0u; lk < 32u; ++lk) {
                            noc_async_read_page(page_base + k_off + lk, x_acc, l1_c0 + (lk << 11));
                        }
                        noc_async_read_barrier();
                        cb_reserve_back(cb_st0_go, 1u);
                        volatile uint32_t* gm = reinterpret_cast<volatile uint32_t*>(get_write_ptr(cb_st0_go));
                        gm[0] = ((s << 1) | h) + 1u;
                        gm[1] = l1_c0;
                        gm[2] = l1_xh;
                        const uint32_t f_gm = gm[2];
                        asm volatile("addi zero, %0, 0" :: "r"(f_gm) : "memory");
                        cb_push_back(cb_st0_go, 1u);

                        uint32_t kp = h << 1;
                        uint32_t dst_kp_base = l1_xh + (((s << 2) + kp) << 15);
                        for (uint32_t lk = 0u; lk < 16u; ++lk) {
                            const uint32_t* s32 = reinterpret_cast<const uint32_t*>(l1_c0 + (lk << 11));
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
                        cb_wait_front(cb_st0_done, 1u);
                        cb_pop_front(cb_st0_done, 1u);
                    }
                }
            }
            cb_reserve_back(cb_st0_go, 1u);
            volatile uint32_t* gm = reinterpret_cast<volatile uint32_t*>(get_write_ptr(cb_st0_go));
            gm[0] = 0u;
            const uint32_t f_ge = gm[0];
            asm volatile("addi zero, %0, 0" :: "r"(f_ge) : "memory");
            cb_push_back(cb_st0_go, 1u);

            if (sub_idx == 0u && bank_id == 1u) {
                sp[10] = l1_xh;
                const uint32_t f_sp10 = sp[10];
                asm volatile("addi zero, %0, 0" :: "r"(f_sp10) : "memory");
                noc_async_write(sync_l1_addr + 40u, get_noc_addr(c0_x, c0_y, sync_l1_addr + 40u), 4u);
                noc_async_write_barrier();
                sp[10] = 0u;
                { const uint32_t f_sp10z = sp[10]; asm volatile("addi zero, %0, 0" :: "r"(f_sp10z) : "memory"); }
            }
            noc_semaphore_inc(get_noc_addr(c0_x, c0_y, st0_arr_sem_addr), 1u);
            noc_async_atomic_barrier();

            uint32_t lim_g = (my_n_groups <= 192u) ? my_n_groups : 192u;
            if (lim_g > 0u) {
                cb_reserve_back(cb_in1, full_b_tiles);
                noc_async_read(get_noc_addr_from_bank_id<true>(bank_id, w_gu_addr + my_jobs[0].exp * exp_gu_stride), get_write_ptr(cb_in1), full_b_bytes);
            }
            for (uint32_t ji = 0u; ji < lim_g; ++ji) {
                noc_async_read_barrier();
                cb_push_back(cb_in1, full_b_tiles);
                if (ji + 1u < lim_g) {
                    cb_reserve_back(cb_in1, full_b_tiles);
                    noc_async_read(get_noc_addr_from_bank_id<true>(bank_id, w_gu_addr + my_jobs[ji + 1u].exp * exp_gu_stride), get_write_ptr(cb_in1), full_b_bytes);
                }
                uint32_t c_cnt = my_jobs[ji].b_cnt;
                for (uint32_t m = 0u; m < c_cnt; ++m) {
                    for (uint32_t kp = 0u; kp < 4u; ++kp) {
                        if (kp == 0u) {
                            cb_reserve_back(cb_wt, 1u);
                        }
                        cb_reserve_back(cb_rm_a, 16u);
                        noc_semaphore_set(recv_sem_ptr, 0u);
        { const uint32_t f = *recv_sem_ptr; asm volatile("addi zero, %0, 0" :: "r"(f) : "memory"); }
                        noc_semaphore_inc(sender_sem_noc, 1u);
                        noc_async_atomic_barrier();
                        noc_semaphore_wait(recv_sem_ptr, 1u);
                        if (kp == 0u) {
                            cb_push_back(cb_wt, 1u);
                        }
                        cb_push_back(cb_rm_a, 16u);
                    }
                }
            }
            noc_semaphore_wait(done_go_ptr, 1u);
            noc_semaphore_set(done_go_ptr, 0u);
            { const uint32_t f = *done_go_ptr; asm volatile("addi zero, %0, 0" :: "r"(f) : "memory"); }
            noc_async_write_barrier();
            noc_async_atomic_barrier();
            return;
        } else {
            uint8_t hx[92];
            uint8_t hy[92];
            for (uint32_t w = 0u; w < 46u; ++w) {
                uint32_t pk = get_arg_val<uint32_t>(44u + w);
                hx[(w << 1) + 0u] = static_cast<uint8_t>((pk >> 8) & 0xFFu);
                hy[(w << 1) + 0u] = static_cast<uint8_t>(pk & 0xFFu);
                hx[(w << 1) + 1u] = static_cast<uint8_t>((pk >> 24) & 0xFFu);
                hy[(w << 1) + 1u] = static_cast<uint8_t>((pk >> 16) & 0xFFu);
            }
            uint32_t l1_rm_init = get_write_ptr(cb_rm_a);
            uint32_t* rz = reinterpret_cast<uint32_t*>(l1_rm_init);
            for (uint32_t i = 0u; i < 16384u; ++i) {
                rz[i] = 0u;
            }
            const uint32_t f_rz = *reinterpret_cast<const volatile uint32_t*>(l1_rm_init + 65532u);
            asm volatile("addi zero, %0, 0" :: "r"(f_rz) : "memory");

            uint32_t x_hold_base = 0u;
            if (sub_idx == 0u) {
                uint32_t b0_x0 = get_arg_val<uint32_t>(28);
                uint32_t b0_y0 = get_arg_val<uint32_t>(29);
                uint32_t b0_x1 = get_arg_val<uint32_t>(30);
                uint32_t b0_y1 = get_arg_val<uint32_t>(31);
                uint32_t u1_x = get_arg_val<uint32_t>(32);
                uint32_t u1_y = get_arg_val<uint32_t>(33);
                uint32_t u2_x = get_arg_val<uint32_t>(34);
                uint32_t u2_y = get_arg_val<uint32_t>(35);
                noc_semaphore_wait(st0_arr_ptr, 91u);
                noc_semaphore_set(st0_arr_ptr, 0u);
                { const uint32_t f = *st0_arr_ptr; asm volatile("addi zero, %0, 0" :: "r"(f) : "memory"); }
                invalidate_l1_cache();
                x_hold_base = sp[10];
                noc_async_write_multicast(sync_l1_addr + 40u, get_noc_multicast_addr(b0_x0, b0_y0, b0_x1, b0_y1, sync_l1_addr + 40u), 4u, 10u);
                noc_async_write(sync_l1_addr + 40u, get_noc_addr(u1_x, u1_y, sync_l1_addr + 40u), 4u);
                noc_async_write(sync_l1_addr + 40u, get_noc_addr(u2_x, u2_y, sync_l1_addr + 40u), 4u);
                noc_async_write_barrier();
                sp[10] = 0u;
                { const uint32_t f_sp10z = sp[10]; asm volatile("addi zero, %0, 0" :: "r"(f_sp10z) : "memory"); }
                noc_semaphore_set_multicast(valid_sem_addr, get_noc_multicast_addr(b0_x0, b0_y0, b0_x1, b0_y1, st0_go_sem_addr), 10u);
                noc_semaphore_inc(get_noc_addr(u1_x, u1_y, st0_go_sem_addr), 1u);
                noc_semaphore_inc(get_noc_addr(u2_x, u2_y, st0_go_sem_addr), 1u);
                noc_async_writes_flushed();
                noc_async_atomic_barrier();
            } else {
                noc_semaphore_wait(st0_go_ptr, 1u);
                noc_semaphore_set(st0_go_ptr, 0u);
                { const uint32_t f = *st0_go_ptr; asm volatile("addi zero, %0, 0" :: "r"(f) : "memory"); }
                invalidate_l1_cache();
                x_hold_base = sp[10];
                sp[10] = 0u;
                { const uint32_t f_sp10z = sp[10]; asm volatile("addi zero, %0, 0" :: "r"(f_sp10z) : "memory"); }
            }

            uint32_t lim_g = (my_n_groups <= 192u) ? my_n_groups : 192u;
            if (lim_g > 0u) {
                cb_reserve_back(cb_in1, full_b_tiles);
                noc_async_read(get_noc_addr_from_bank_id<true>(bank_id, w_gu_addr + my_jobs[0].exp * exp_gu_stride), get_write_ptr(cb_in1), full_b_bytes);
            }
            for (uint32_t ji = 0u; ji < lim_g; ++ji) {
                noc_async_read_barrier();
                cb_push_back(cb_in1, full_b_tiles);
                uint32_t b_start = my_jobs[ji].b_start;
                uint32_t c_cnt = my_jobs[ji].b_cnt;
                bool prefetched_nxt = false;
                for (uint32_t m = 0u; m < c_cnt; ++m) {
                    uint32_t bi = b_start + m;
                    const BhBucketMeta& bm = route->buckets[bi];
                    uint32_t cnt = bm.cnt;
                    if (cnt > 32u) {
                        cnt = 32u;
                    }
                    uint32_t mid = cnt >> 1;
                    for (uint32_t kp = 0u; kp < 4u; ++kp) {
                        uint32_t l1_wt = 0u;
                        if (kp == 0u) {
                            cb_reserve_back(cb_wt, 1u);
                            l1_wt = get_write_ptr(cb_wt);
                            uint16_t* wp = reinterpret_cast<uint16_t*>(l1_wt);
                            for (uint32_t r = 0u; r < cnt; ++r) {
                                wp[r] = bm.wt_bf16[r];
                            }
                            for (uint32_t r = cnt; r < 32u; ++r) {
                                wp[r] = 0u;
                            }
                            const uint32_t f_wt = *reinterpret_cast<const volatile uint32_t*>(l1_wt + 60u);
                            asm volatile("addi zero, %0, 0" :: "r"(f_wt) : "memory");
                        }
                        cb_reserve_back(cb_rm_a, 16u);
                        uint32_t l1_rm = get_write_ptr(cb_rm_a);
                        cb_reserve_back(cb_st0_go, 1u);
                        volatile uint32_t* gm = reinterpret_cast<volatile uint32_t*>(get_write_ptr(cb_st0_go));
                        gm[0] = bi + 1u;
                        gm[1] = kp;
                        gm[2] = l1_rm;
                        gm[3] = x_hold_base;
                        const uint32_t f_gm = gm[3];
                        asm volatile("addi zero, %0, 0" :: "r"(f_gm) : "memory");
                        cb_push_back(cb_st0_go, 1u);
                        for (uint32_t r = 0u; r < mid; ++r) {
                            uint32_t tok = bm.tok[r];
                            uint32_t tm = tok >> 5;
                            uint32_t tr = tok & 31u;
                            uint32_t hid = tm >> 1;
                            uint32_t slot = tm & 1u;
                            uint32_t src_addr = x_hold_base + (((slot << 2) + kp) << 15) + (tr << 10);
                            noc_async_read(get_noc_addr(hx[hid], hy[hid], src_addr), l1_rm + (r << 10), 1024u);
                        }
                        noc_async_read_barrier();
                        if (m + 1u == c_cnt && kp == 3u && ji + 1u < lim_g) {
                            cb_reserve_back(cb_in1, full_b_tiles);
                            noc_async_read(get_noc_addr_from_bank_id<true>(bank_id, w_gu_addr + my_jobs[ji + 1u].exp * exp_gu_stride), get_write_ptr(cb_in1), full_b_bytes);
                            prefetched_nxt = true;
                        }
                        cb_wait_front(cb_st0_done, 1u);
                        cb_pop_front(cb_st0_done, 1u);
                        noc_semaphore_wait(sender_sem_ptr, n_dests);
                        noc_semaphore_set(sender_sem_ptr, 0u);
        { const uint32_t f = *sender_sem_ptr; asm volatile("addi zero, %0, 0" :: "r"(f) : "memory"); }
                        if (kp == 0u) {
                            uint64_t wt_mcast = get_noc_multicast_addr(mx_start, my_start, mx_end, my_end, l1_wt);
                            noc_async_write_multicast(l1_wt, wt_mcast, 64u, n_dests);
                        }
                        uint64_t dst_mcast = get_noc_multicast_addr(mx_start, my_start, mx_end, my_end, l1_rm);
                        noc_async_write_multicast(l1_rm, dst_mcast, 32768u, n_dests);
                        noc_async_write_barrier();
                        noc_semaphore_set_multicast(valid_sem_addr, recv_sem_mcast, n_dests);
                        noc_async_writes_flushed();
                        if (kp == 0u) {
                            cb_push_back(cb_wt, 1u);
                        }
                        cb_push_back(cb_rm_a, 16u);
                    }
                }
                if (!prefetched_nxt && ji + 1u < lim_g) {
                    cb_reserve_back(cb_in1, full_b_tiles);
                    noc_async_read(get_noc_addr_from_bank_id<true>(bank_id, w_gu_addr + my_jobs[ji + 1u].exp * exp_gu_stride), get_write_ptr(cb_in1), full_b_bytes);
                }
            }
            cb_reserve_back(cb_st0_go, 1u);
            volatile uint32_t* gm_end = reinterpret_cast<volatile uint32_t*>(get_write_ptr(cb_st0_go));
            gm_end[0] = 0u;
            const uint32_t f_ge = gm_end[0];
            asm volatile("addi zero, %0, 0" :: "r"(f_ge) : "memory");
            cb_push_back(cb_st0_go, 1u);

            noc_async_write_barrier();
            if (sub_idx == 0u) {
                uint32_t d1_x0 = get_arg_val<uint32_t>(36);
                uint32_t d1_y0 = get_arg_val<uint32_t>(37);
                uint32_t d1_x1 = get_arg_val<uint32_t>(38);
                uint32_t d1_y1 = get_arg_val<uint32_t>(39);
                uint32_t d2_x0 = get_arg_val<uint32_t>(40);
                uint32_t d2_y0 = get_arg_val<uint32_t>(41);
                uint32_t d2_x1 = get_arg_val<uint32_t>(42);
                uint32_t d2_y1 = get_arg_val<uint32_t>(43);
                noc_semaphore_wait(done_arr_ptr, 12u);
                noc_semaphore_set(done_arr_ptr, 0u);
                { const uint32_t f = *done_arr_ptr; asm volatile("addi zero, %0, 0" :: "r"(f) : "memory"); }
                noc_semaphore_set_multicast(valid_sem_addr, get_noc_multicast_addr(d1_x0, d1_y0, d1_x1, d1_y1, done_go_sem_addr), 77u);
                noc_semaphore_set_multicast(valid_sem_addr, get_noc_multicast_addr(d2_x0, d2_y0, d2_x1, d2_y1, done_go_sem_addr), 14u);
                noc_async_writes_flushed();
            } else {
                noc_semaphore_inc(get_noc_addr(c0_x, c0_y, done_arr_sem_addr), 1u);
            }
            noc_async_write_barrier();
            noc_async_atomic_barrier();
            return;
        }
    }

    if (single_tok != 0u) {
        cb_reserve_back(cb_in0, kt);
        uint32_t l1_a = get_write_ptr(cb_in0);
        if constexpr (x_mcast_mode == 2u) {
            noc_semaphore_set(recv_sem_ptr, 0u);
        { const uint32_t f = *recv_sem_ptr; asm volatile("addi zero, %0, 0" :: "r"(f) : "memory"); }
            noc_semaphore_inc(sender_sem_noc, 1u);
            noc_async_atomic_barrier();
            noc_semaphore_wait(recv_sem_ptr, 1u);
        } else {
            for (uint32_t k = 0u; k < kt; ++k) {
                noc_async_read_page(k, x_acc, l1_a + (k << 11));
            }
            noc_async_read_barrier();
            if constexpr (x_mcast_mode == 1u) {
                if (n_dests > 0u) {
                    noc_semaphore_wait(sender_sem_ptr, n_dests);
                    noc_semaphore_set(sender_sem_ptr, 0u);
        { const uint32_t f = *sender_sem_ptr; asm volatile("addi zero, %0, 0" :: "r"(f) : "memory"); }
                    uint64_t dst_mcast = get_noc_multicast_addr(mx_start, my_start, mx_end, my_end, l1_a);
                    noc_async_write_multicast(l1_a, dst_mcast, kt * 2048u, n_dests);
                    noc_async_write_barrier();
                    noc_semaphore_set_multicast(valid_sem_addr, recv_sem_mcast, n_dests);
                    noc_async_writes_flushed();
                }
            }
        }
        if (my_n_groups == 0u || kt == 0u) {
            return;
        }
        cb_push_back(cb_in0, kt);

        uint32_t prev_b_cnt = 0u;
        uint32_t done_g = 0u;
        for (uint32_t gi = sub_idx; gi < n_groups && done_g < 192u; gi += n_sub, ++done_g) {
            uint32_t exp_id = route->exp_groups[gi].exp;
            uint32_t exp_base = w_gu_addr + exp_id * exp_gu_stride;
            for (uint32_t k0 = 0u; k0 < kt; k0 += block_k) {
                uint32_t cur_k = (k0 + block_k <= kt) ? block_k : (kt - k0);
                uint32_t b_cnt = cur_k * 4u;
                uint32_t boff = k0 * 4u * b_tile_bytes;
                if (prev_b_cnt != 0u) {
                    noc_async_read_barrier();
                    cb_push_back(cb_in1, prev_b_cnt);
                }
                cb_reserve_back(cb_in1, b_cnt);
                uint32_t l1_b = get_write_ptr(cb_in1);
                noc_async_read(get_noc_addr_from_bank_id<true>(bank_id, exp_base + boff), l1_b, b_cnt * b_tile_bytes);
                prev_b_cnt = b_cnt;
            }
        }
        if (prev_b_cnt != 0u) {
            noc_async_read_barrier();
            cb_push_back(cb_in1, prev_b_cnt);
        }
    } else {
        if (my_n_groups == 0u || kt == 0u) {
            return;
        }
        const uint32_t full_b_tiles = kt * 4u;
        const uint32_t full_b_bytes = full_b_tiles * b_tile_bytes;
        uint32_t first_exp = route->exp_groups[sub_idx].exp;
        cb_reserve_back(cb_in1, full_b_tiles);
        noc_async_read(get_noc_addr_from_bank_id<true>(bank_id, w_gu_addr + first_exp * exp_gu_stride), get_write_ptr(cb_in1), full_b_bytes);
        uint32_t done_g = 0u;
        for (uint32_t gi = sub_idx; gi < n_groups && done_g < 192u; gi += n_sub, ++done_g) {
            const BhExpGroup& eg = route->exp_groups[gi];
            uint32_t b_start = eg.b_start;
            uint32_t b_cnt = eg.b_cnt;
            uint32_t nxt_gi = gi + n_sub;
            bool has_nxt = (nxt_gi < n_groups && (done_g + 1u) < 192u);

            noc_async_read_barrier();
            cb_push_back(cb_in1, full_b_tiles);

            if constexpr (x_mcast_mode == 2u) {
                if (has_nxt) {
                    uint32_t nxt_exp = route->exp_groups[nxt_gi].exp;
                    cb_reserve_back(cb_in1, full_b_tiles);
                    noc_async_read(get_noc_addr_from_bank_id<true>(bank_id, w_gu_addr + nxt_exp * exp_gu_stride), get_write_ptr(cb_in1), full_b_bytes);
                }
            }

            bool nxt_issued = false;
            if constexpr (preweight != 0u) {
                const uint32_t a_slot = block_k << 1;
                for (uint32_t m = 0u; m < b_cnt; m += 2u) {
                    uint32_t cur_m = (m + 2u <= b_cnt) ? 2u : 1u;
                    uint32_t bi0 = b_start + m;
                    uint32_t a_base0 = bi0 * kt;
                    uint32_t a_base1 = (bi0 + 1u) * kt;
                    bool is_last_pair = (m + 2u >= b_cnt);

                    cb_reserve_back(cb_wt, 2u);
                    uint32_t l1_w = get_write_ptr(cb_wt);
                    for (uint32_t mi = 0u; mi < cur_m; ++mi) {
                        const BhBucketMeta& bm = route->buckets[bi0 + mi];
                        uint16_t* wp = reinterpret_cast<uint16_t*>(l1_w + (mi << 11));
                        for (uint32_t r = 0u; r < 16u; ++r) {
                            wp[r << 4] = 0u;
                            wp[512u + (r << 4)] = 0u;
                        }
                        uint32_t cnt = bm.cnt;
                        if (cnt > 32u) {
                            cnt = 32u;
                        }
                        for (uint32_t r = 0u; r < cnt; ++r) {
                            wp[bh_tile_elem_off(r, 0u)] = bm.wt_bf16[r];
                        }
                    }
                    const uint32_t f_w = *reinterpret_cast<const volatile uint32_t*>(l1_w + ((cur_m - 1u) << 11) + 1504u);
                    asm volatile("addi zero, %0, 0" :: "r"(f_w) : "memory");
                    cb_push_back(cb_wt, 2u);

                    for (uint32_t k0 = 0u; k0 < kt; k0 += block_k) {
                        uint32_t cur_k = (k0 + block_k <= kt) ? block_k : (kt - k0);
                        cb_reserve_back(cb_in0, a_slot);
                        uint32_t l1_a = get_write_ptr(cb_in0);
                        if constexpr (x_mcast_mode == 2u) {
                            noc_semaphore_set(recv_sem_ptr, 0u);
        { const uint32_t f = *recv_sem_ptr; asm volatile("addi zero, %0, 0" :: "r"(f) : "memory"); }
                            noc_semaphore_inc(sender_sem_noc, 1u);
                            noc_async_atomic_barrier();
                            noc_semaphore_wait(recv_sem_ptr, 1u);
                        } else {
                            for (uint32_t ki = 0u; ki < cur_k; ++ki) {
                                noc_async_read_page(a_base0 + k0 + ki, x_acc, l1_a + (ki << 11));
                            }
                            if (cur_m == 2u) {
                                uint32_t l1_a1 = l1_a + (block_k << 11);
                                for (uint32_t ki = 0u; ki < cur_k; ++ki) {
                                    noc_async_read_page(a_base1 + k0 + ki, x_acc, l1_a1 + (ki << 11));
                                }
                            }
                            noc_async_read_barrier();
                            if (has_nxt && !nxt_issued && is_last_pair && (k0 + block_k >= kt)) {
                                uint32_t nxt_exp = route->exp_groups[nxt_gi].exp;
                                cb_reserve_back(cb_in1, full_b_tiles);
                                noc_async_read(get_noc_addr_from_bank_id<true>(bank_id, w_gu_addr + nxt_exp * exp_gu_stride), get_write_ptr(cb_in1), full_b_bytes);
                                nxt_issued = true;
                            }
                            if constexpr (x_mcast_mode == 1u) {
                                if (n_dests > 0u) {
                                    noc_semaphore_wait(sender_sem_ptr, n_dests);
                                    noc_semaphore_set(sender_sem_ptr, 0u);
        { const uint32_t f = *sender_sem_ptr; asm volatile("addi zero, %0, 0" :: "r"(f) : "memory"); }
                                    uint32_t m_bytes = (cur_m == 2u) ? ((block_k + cur_k) << 11) : (cur_k << 11);
                                    uint32_t off = 0u;
                                    while (off < m_bytes) {
                                        uint32_t chunk = m_bytes - off;
                                        if (chunk > 32768u) {
                                            chunk = 32768u;
                                        }
                                        uint64_t dst_mcast = get_noc_multicast_addr(mx_start, my_start, mx_end, my_end, l1_a + off);
                                        noc_async_write_multicast(l1_a + off, dst_mcast, chunk, n_dests);
                                        off += chunk;
                                    }
                                    noc_async_write_barrier();
                                    noc_semaphore_set_multicast(valid_sem_addr, recv_sem_mcast, n_dests);
                                    noc_async_writes_flushed();
                                }
                            }
                        }
                        cb_push_back(cb_in0, a_slot);
                    }
                }
            } else {
                for (uint32_t m = 0u; m < b_cnt; ++m) {
                    uint32_t bi = b_start + m;
                    uint32_t a_base = bi * kt;
                    for (uint32_t k0 = 0u; k0 < kt; k0 += block_k) {
                        uint32_t cur_k = (k0 + block_k <= kt) ? block_k : (kt - k0);
                        cb_reserve_back(cb_in0, cur_k);
                        uint32_t l1_a = get_write_ptr(cb_in0);
                        if constexpr (x_mcast_mode == 2u) {
                            noc_semaphore_set(recv_sem_ptr, 0u);
        { const uint32_t f = *recv_sem_ptr; asm volatile("addi zero, %0, 0" :: "r"(f) : "memory"); }
                            noc_semaphore_inc(sender_sem_noc, 1u);
                            noc_async_atomic_barrier();
                            noc_semaphore_wait(recv_sem_ptr, 1u);
                        } else {
                            for (uint32_t ki = 0u; ki < cur_k; ++ki) {
                                noc_async_read_page(a_base + k0 + ki, x_acc, l1_a + (ki << 11));
                            }
                            noc_async_read_barrier();
                            if (has_nxt && !nxt_issued && (m + 1u == b_cnt) && (k0 + block_k >= kt)) {
                                uint32_t nxt_exp = route->exp_groups[nxt_gi].exp;
                                cb_reserve_back(cb_in1, full_b_tiles);
                                noc_async_read(get_noc_addr_from_bank_id<true>(bank_id, w_gu_addr + nxt_exp * exp_gu_stride), get_write_ptr(cb_in1), full_b_bytes);
                                nxt_issued = true;
                            }
                            if constexpr (x_mcast_mode == 1u) {
                                if (n_dests > 0u) {
                                    noc_semaphore_wait(sender_sem_ptr, n_dests);
                                    noc_semaphore_set(sender_sem_ptr, 0u);
        { const uint32_t f = *sender_sem_ptr; asm volatile("addi zero, %0, 0" :: "r"(f) : "memory"); }
                                    uint32_t m_bytes = cur_k << 11;
                                    uint32_t off = 0u;
                                    while (off < m_bytes) {
                                        uint32_t chunk = m_bytes - off;
                                        if (chunk > 32768u) {
                                            chunk = 32768u;
                                        }
                                        uint64_t dst_mcast = get_noc_multicast_addr(mx_start, my_start, mx_end, my_end, l1_a + off);
                                        noc_async_write_multicast(l1_a + off, dst_mcast, chunk, n_dests);
                                        off += chunk;
                                    }
                                    noc_async_write_barrier();
                                    noc_semaphore_set_multicast(valid_sem_addr, recv_sem_mcast, n_dests);
                                    noc_async_writes_flushed();
                                }
                            }
                        }
                        cb_push_back(cb_in0, cur_k);
                    }
                }
            }

            if constexpr (x_mcast_mode != 2u) {
                if (has_nxt && !nxt_issued) {
                    uint32_t nxt_exp = route->exp_groups[nxt_gi].exp;
                    cb_reserve_back(cb_in1, full_b_tiles);
                    noc_async_read(get_noc_addr_from_bank_id<true>(bank_id, w_gu_addr + nxt_exp * exp_gu_stride), get_write_ptr(cb_in1), full_b_bytes);
                }
            }
        }
    }
    noc_async_write_barrier();
    noc_async_atomic_barrier();
}
