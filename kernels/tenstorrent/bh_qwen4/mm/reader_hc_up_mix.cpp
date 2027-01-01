#include <cstdint>
#include "api/dataflow/dataflow_api.h"

void kernel_main() {
    constexpr uint32_t pf_mode = get_compile_time_arg_val(0);
    constexpr auto a_args = TensorAccessorArgs<1>();
    constexpr auto n_args = TensorAccessorArgs<a_args.next_compile_time_args_offset()>();

    constexpr tt::CBIndex cb_in0 = tt::CBIndex::c_0;
    constexpr tt::CBIndex cb_in1 = tt::CBIndex::c_1;
    constexpr tt::CBIndex cb_norm = tt::CBIndex::c_2;

    if constexpr (pf_mode == 4u || pf_mode == 5u) {
        uint32_t a_addr = get_arg_val<uint32_t>(0);
        uint32_t b_addr = get_arg_val<uint32_t>(1);
        uint32_t norm_addr = get_arg_val<uint32_t>(2);
        uint32_t start_td = get_arg_val<uint32_t>(3);
        uint32_t n_td = get_arg_val<uint32_t>(4);
        uint32_t et = get_arg_val<uint32_t>(5);
        uint32_t m_start = get_arg_val<uint32_t>(6);
        uint32_t m_cnt = get_arg_val<uint32_t>(7);
        uint32_t mx0 = get_arg_val<uint32_t>(8);
        uint32_t my0 = get_arg_val<uint32_t>(9);
        uint32_t mx1 = get_arg_val<uint32_t>(10);
        uint32_t my1 = get_arg_val<uint32_t>(11);
        uint32_t n_dests = get_arg_val<uint32_t>(12);
        uint32_t sender_x = get_arg_val<uint32_t>(13);
        uint32_t sender_y = get_arg_val<uint32_t>(14);
        uint32_t sender_sem_id = get_arg_val<uint32_t>(15);
        uint32_t recv_sem_id = get_arg_val<uint32_t>(16);
        uint32_t valid_sem_id = get_arg_val<uint32_t>(17);
        uint32_t norm_blk_m = get_arg_val<uint32_t>(18);

        if (n_td == 0u || m_cnt == 0u) {
            return;
        }
        const auto a_acc = TensorAccessor(a_args, a_addr, 2048u);
        const auto n_acc = TensorAccessor(n_args, norm_addr, 2048u);
        const uint32_t b_tile_bytes = get_tile_size(cb_in1);
        const uint32_t b_td_bytes = 32u * b_tile_bytes;
        const uint32_t hct = et << 2;
        const uint32_t norm_blk_tiles = norm_blk_m << 2;

        const uint32_t sender_sem_addr = get_semaphore(sender_sem_id);
        const uint32_t recv_sem_addr = get_semaphore(recv_sem_id);
        const uint32_t valid_sem_addr = get_semaphore(valid_sem_id);
        volatile tt_l1_ptr uint32_t* sender_sem_ptr = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(sender_sem_addr);
        volatile tt_l1_ptr uint32_t* recv_sem_ptr = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(recv_sem_addr);
        const uint64_t sender_sem_noc = get_noc_addr(sender_x, sender_y, sender_sem_addr);
        const uint64_t recv_sem_mcast = get_noc_multicast_addr(mx0, my0, mx1, my1, recv_sem_addr);

        for (uint32_t m0 = 0u; m0 < m_cnt; m0 += norm_blk_m) {
            uint32_t cur_m = (m0 + norm_blk_m <= m_cnt) ? norm_blk_m : (m_cnt - m0);
            uint32_t a_tiles = cur_m << 3;
            uint32_t a_blk_tiles = norm_blk_m << 3;
            cb_reserve_back(cb_in0, a_blk_tiles);
            uint32_t l1_a = get_write_ptr(cb_in0);
            if constexpr (pf_mode == 5u) {
                noc_semaphore_set(recv_sem_ptr, 0u);
                { const uint32_t _sf = *(recv_sem_ptr); asm volatile("addi zero, %0, 0" :: "r"(_sf) : "memory"); }
                noc_semaphore_inc(sender_sem_noc, 1u);
                noc_async_atomic_barrier();
                noc_semaphore_wait(recv_sem_ptr, 1u);
            } else {
                for (uint32_t mi = 0u; mi < cur_m; ++mi) {
                    uint32_t a_base = (m_start + m0 + mi) << 3;
                    uint32_t dst_a = l1_a + (mi << 14);
                    for (uint32_t ki = 0u; ki < 8u; ++ki) {
                        noc_async_read_page(a_base + ki, a_acc, dst_a + (ki << 11));
                    }
                }
                noc_async_read_barrier();
                if (n_dests > 0u) {
                    noc_semaphore_wait(sender_sem_ptr, n_dests);
                    noc_semaphore_set(sender_sem_ptr, 0u);
                    { const uint32_t _sf = *(sender_sem_ptr); asm volatile("addi zero, %0, 0" :: "r"(_sf) : "memory"); }
                    uint32_t total_a_bytes = a_tiles << 11;
                    uint32_t off = 0u;
                    while (off < total_a_bytes) {
                        uint32_t chunk = total_a_bytes - off;
                        if (chunk > 32768u) {
                            chunk = 32768u;
                        }
                        uint64_t dst_mcast = get_noc_multicast_addr(mx0, my0, mx1, my1, l1_a + off);
                        noc_async_write_multicast(l1_a + off, dst_mcast, chunk, n_dests);
                        off += chunk;
                    }
                    noc_async_write_barrier();
                    noc_semaphore_set_multicast(valid_sem_addr, recv_sem_mcast, n_dests);
                    noc_async_writes_flushed();
                }
            }
            cb_push_back(cb_in0, a_blk_tiles);

            for (uint32_t ti = 0u; ti < n_td; ++ti) {
                uint32_t td = start_td + ti;
                uint32_t bank_id = td >> 3;
                uint32_t boff = (td & 7u) * b_td_bytes;
                cb_reserve_back(cb_in1, 32u);
                cb_reserve_back(cb_norm, norm_blk_tiles);
                uint32_t l1_b = get_write_ptr(cb_in1);
                uint32_t l1_n = get_write_ptr(cb_norm);
                noc_async_read(get_noc_addr_from_bank_id<true>(bank_id, b_addr + boff), l1_b, b_td_bytes);
                for (uint32_t mi = 0u; mi < cur_m; ++mi) {
                    uint32_t row_base = (m_start + m0 + mi) * hct + td;
                    uint32_t dst_base = l1_n + (mi << 13);
                    for (uint32_t s = 0u; s < 4u; ++s) {
                        noc_async_read_page(row_base + s * et, n_acc, dst_base + (s << 11));
                    }
                }
                noc_async_read_barrier();
                cb_push_back(cb_in1, 32u);
                cb_push_back(cb_norm, norm_blk_tiles);
            }
        }
        noc_async_write_barrier();
        noc_async_atomic_barrier();
        return;
    }

    if constexpr (pf_mode == 3u) {
        uint32_t norm_addr = get_arg_val<uint32_t>(0);
        uint32_t b_up_addr = get_arg_val<uint32_t>(1);
        uint32_t b_dn_addr = get_arg_val<uint32_t>(2);
        uint32_t bank_id = get_arg_val<uint32_t>(3);
        uint32_t up_boff = get_arg_val<uint32_t>(4);
        uint32_t dn_boff = get_arg_val<uint32_t>(5);
        uint32_t td = get_arg_val<uint32_t>(6);
        uint32_t et = get_arg_val<uint32_t>(7);
        uint32_t role = get_arg_val<uint32_t>(8);
        uint32_t dn_kt = get_arg_val<uint32_t>(9);

        const auto n_acc = TensorAccessor(n_args, norm_addr, 2048u);
        constexpr tt::CBIndex cb_da = tt::CBIndex::c_3;
        constexpr tt::CBIndex cb_db = tt::CBIndex::c_4;
        const uint32_t up_tile_bytes = get_tile_size(cb_in1);
        const uint32_t dn_tile_bytes = get_tile_size(cb_db);

        if (role != 0u) {
            constexpr uint32_t bk = 16u;
            uint32_t bk_bytes = bk * dn_tile_bytes;
            uint32_t da_base = get_write_ptr(cb_da);
            uint32_t db_base = get_write_ptr(cb_db);
            uint32_t da_stride = bk << 11;
            uint32_t db_stride = bk_bytes;
            uint32_t n_steps = dn_kt >> 4;
            cb_reserve_back(cb_da, bk);
            cb_reserve_back(cb_db, bk);
            noc_async_read_set_trid(1u);
            noc_async_read(get_noc_addr_from_bank_id<true>(bank_id, b_dn_addr + dn_boff), db_base, bk_bytes);
            for (uint32_t ki = 0u; ki < bk; ++ki) {
                noc_async_read_page(ki, n_acc, da_base + (ki << 11));
            }
            for (uint32_t st = 0u; st < n_steps; ++st) {
                uint32_t cur_trid = 1u + (st & 1u);
                uint32_t nxt_trid = 1u + ((st + 1u) & 1u);
                noc_async_read_barrier_with_trid(cur_trid);
                cb_push_back(cb_da, bk);
                cb_push_back(cb_db, bk);
                if (st + 1u < n_steps) {
                    uint32_t nxt_k0 = (st + 1u) << 4;
                    uint32_t nxt_slot = (st + 1u) & 1u;
                    cb_reserve_back(cb_da, bk);
                    cb_reserve_back(cb_db, bk);
                    noc_async_read_set_trid(nxt_trid);
                    noc_async_read(get_noc_addr_from_bank_id<true>(bank_id, b_dn_addr + dn_boff + nxt_k0 * dn_tile_bytes), db_base + nxt_slot * db_stride, bk_bytes);
                    uint32_t l1_da = da_base + nxt_slot * da_stride;
                    for (uint32_t ki = 0u; ki < bk; ++ki) {
                        noc_async_read_page(nxt_k0 + ki, n_acc, l1_da + (ki << 11));
                    }
                } else {
                    cb_reserve_back(cb_in1, 32u);
                    cb_reserve_back(cb_norm, 4u);
                    uint32_t l1_b = get_write_ptr(cb_in1);
                    uint32_t l1_n = get_write_ptr(cb_norm);
                    noc_async_read_set_trid(nxt_trid);
                    noc_async_read(get_noc_addr_from_bank_id<true>(bank_id, b_up_addr + up_boff), l1_b, 32u * up_tile_bytes);
                    for (uint32_t s = 0u; s < 4u; ++s) {
                        noc_async_read_page(s * et + td, n_acc, l1_n + (s << 11));
                    }
                }
            }
            noc_async_read_barrier_with_trid(1u + (n_steps & 1u));
            noc_async_read_set_trid(0u);
            noc_async_read_barrier();
            cb_push_back(cb_in1, 32u);
            cb_push_back(cb_norm, 4u);
            return;
        }

        cb_reserve_back(cb_in1, 32u);
        cb_reserve_back(cb_norm, 4u);
        uint32_t l1_b = get_write_ptr(cb_in1);
        uint32_t l1_n = get_write_ptr(cb_norm);
        uint64_t b_noc = get_noc_addr_from_bank_id<true>(bank_id, b_up_addr + up_boff);
        noc_async_read(b_noc, l1_b, 32u * up_tile_bytes);
        for (uint32_t s = 0u; s < 4u; ++s) {
            noc_async_read_page(s * et + td, n_acc, l1_n + (s << 11));
        }
        noc_async_read_barrier();
        cb_push_back(cb_in1, 32u);
        cb_push_back(cb_norm, 4u);
        return;
    }

    uint32_t a_addr = get_arg_val<uint32_t>(0);
    uint32_t b_addr = get_arg_val<uint32_t>(1);
    uint32_t norm_addr = get_arg_val<uint32_t>(2);
    uint32_t bank_id = get_arg_val<uint32_t>(3);
    uint32_t b_bank_off = get_arg_val<uint32_t>(4);
    uint32_t start_td = get_arg_val<uint32_t>(5);
    uint32_t n_td = get_arg_val<uint32_t>(6);
    uint32_t et = get_arg_val<uint32_t>(7);

    const uint32_t n_tb = get_tile_size(cb_norm);
    const auto a_acc = TensorAccessor(a_args, a_addr, 2048u);
    const auto n_acc = TensorAccessor(n_args, norm_addr, n_tb);

    if (n_td == 0u) {
        return;
    }

    const uint32_t b_tile_bytes = get_tile_size(cb_in1);

    if constexpr (pf_mode == 0u) {
        const uint32_t b_total_tiles = n_td * 32u;
        const uint32_t b_total_bytes = b_total_tiles * b_tile_bytes;
        const uint32_t n_total_tiles = n_td * 4u;

        cb_reserve_back(cb_in0, 8u);
        cb_reserve_back(cb_in1, b_total_tiles);
        cb_reserve_back(cb_norm, n_total_tiles);
        uint32_t l1_a = get_write_ptr(cb_in0);
        uint32_t l1_b = get_write_ptr(cb_in1);
        uint32_t l1_n = get_write_ptr(cb_norm);

        uint64_t b_noc = get_noc_addr_from_bank_id<true>(bank_id, b_addr + b_bank_off);
        noc_async_read(b_noc, l1_b, b_total_bytes);
        for (uint32_t ki = 0u; ki < 8u; ++ki) {
            noc_async_read_page(ki, a_acc, l1_a + (ki << 11));
        }
        for (uint32_t ti = 0u; ti < n_td; ++ti) {
            uint32_t td = start_td + ti;
            uint32_t base = l1_n + (ti << 13);
            for (uint32_t s = 0u; s < 4u; ++s) {
                noc_async_read_page(s * et + td, n_acc, base + (s << 11));
            }
        }
        noc_async_read_barrier();
        cb_push_back(cb_in0, 8u);
        cb_push_back(cb_in1, b_total_tiles);
        cb_push_back(cb_norm, n_total_tiles);
    } else {
        uint32_t m_cnt = get_arg_val<uint32_t>(8);
        uint32_t mx0 = get_arg_val<uint32_t>(9);
        uint32_t my0 = get_arg_val<uint32_t>(10);
        uint32_t mx1 = get_arg_val<uint32_t>(11);
        uint32_t my1 = get_arg_val<uint32_t>(12);
        uint32_t n_dests = get_arg_val<uint32_t>(13);
        uint32_t sender_x = get_arg_val<uint32_t>(14);
        uint32_t sender_y = get_arg_val<uint32_t>(15);
        uint32_t sender_sem_id = get_arg_val<uint32_t>(16);
        uint32_t recv_sem_id = get_arg_val<uint32_t>(17);
        uint32_t valid_sem_id = get_arg_val<uint32_t>(18);
        uint32_t bx0 = get_arg_val<uint32_t>(19);
        uint32_t by0 = get_arg_val<uint32_t>(20);
        uint32_t bx1 = get_arg_val<uint32_t>(21);
        uint32_t by1 = get_arg_val<uint32_t>(22);
        uint32_t n_dests_b = get_arg_val<uint32_t>(23);
        uint32_t m_start = get_arg_val<uint32_t>(24);

        const uint32_t sender_sem_addr = get_semaphore(sender_sem_id);
        const uint32_t recv_sem_addr = get_semaphore(recv_sem_id);
        const uint32_t valid_sem_addr = get_semaphore(valid_sem_id);
        volatile tt_l1_ptr uint32_t* sender_sem_ptr = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(sender_sem_addr);
        volatile tt_l1_ptr uint32_t* recv_sem_ptr = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(recv_sem_addr);
        const uint64_t sender_sem_noc = get_noc_addr(sender_x, sender_y, sender_sem_addr);
        const uint64_t recv_sem_mcast = get_noc_multicast_addr(mx0, my0, mx1, my1, recv_sem_addr);
        const uint64_t recv_sem_mcast_b = get_noc_multicast_addr(bx0, by0, bx1, by1, recv_sem_addr);
        const uint32_t total_dests = n_dests + n_dests_b;

        const uint32_t b_total_tiles = n_td * 32u;
        const uint32_t b_total_bytes = b_total_tiles * b_tile_bytes;
        cb_reserve_back(cb_in1, b_total_tiles);
        noc_async_read(get_noc_addr_from_bank_id<true>(bank_id, b_addr + b_bank_off), get_write_ptr(cb_in1), b_total_bytes);
        noc_async_read_barrier();
        cb_push_back(cb_in1, b_total_tiles);

        const uint32_t hct = et << 2;
        if (m_cnt == 0u) {
            noc_async_write_barrier();
            noc_async_atomic_barrier();
            return;
        }

        for (uint32_t m0 = 0u; m0 < m_cnt; m0 += 8u) {
            uint32_t cur_m = (m0 + 8u <= m_cnt) ? 8u : (m_cnt - m0);
            uint32_t tm0 = m_start + m0;
            uint32_t a_tiles = cur_m << 3;
            uint32_t n_tiles = cur_m << 2;
            cb_reserve_back(cb_in0, a_tiles);
            uint32_t l1_a = get_write_ptr(cb_in0);

            if constexpr (pf_mode == 2u) {
                noc_semaphore_set(recv_sem_ptr, 0u);
                { const uint32_t _sf = *(recv_sem_ptr); asm volatile("addi zero, %0, 0" :: "r"(_sf) : "memory"); }
                noc_semaphore_inc(sender_sem_noc, 1u);
                noc_async_atomic_barrier();
                cb_reserve_back(cb_norm, n_tiles);
                uint32_t l1_n0 = get_write_ptr(cb_norm);
                for (uint32_t mi = 0u; mi < cur_m; ++mi) {
                    uint32_t row_base = (tm0 + mi) * hct + start_td;
                    uint32_t dst_base = l1_n0 + (mi << 2) * n_tb;
                    for (uint32_t s = 0u; s < 4u; ++s) {
                        noc_async_read_page(row_base + s * et, n_acc, dst_base + s * n_tb);
                    }
                }
                noc_semaphore_wait(recv_sem_ptr, 1u);
                cb_push_back(cb_in0, a_tiles);
                noc_async_read_barrier();
                cb_push_back(cb_norm, n_tiles);
                for (uint32_t ti = 1u; ti < n_td; ++ti) {
                    uint32_t td = start_td + ti;
                    cb_reserve_back(cb_norm, n_tiles);
                    uint32_t l1_n = get_write_ptr(cb_norm);
                    for (uint32_t mi = 0u; mi < cur_m; ++mi) {
                        uint32_t row_base = (tm0 + mi) * hct + td;
                        uint32_t dst_base = l1_n + (mi << 2) * n_tb;
                        for (uint32_t s = 0u; s < 4u; ++s) {
                            noc_async_read_page(row_base + s * et, n_acc, dst_base + s * n_tb);
                        }
                    }
                    noc_async_read_barrier();
                    cb_push_back(cb_norm, n_tiles);
                }
            } else {
                cb_reserve_back(cb_norm, n_tiles);
                uint32_t l1_n0 = get_write_ptr(cb_norm);
                for (uint32_t mi = 0u; mi < cur_m; ++mi) {
                    uint32_t a_base = (tm0 + mi) << 3;
                    uint32_t dst_a = l1_a + (mi << 14);
                    for (uint32_t ki = 0u; ki < 8u; ++ki) {
                        noc_async_read_page(a_base + ki, a_acc, dst_a + (ki << 11));
                    }
                    uint32_t row_base = (tm0 + mi) * hct + start_td;
                    uint32_t dst_base = l1_n0 + (mi << 2) * n_tb;
                    for (uint32_t s = 0u; s < 4u; ++s) {
                        noc_async_read_page(row_base + s * et, n_acc, dst_base + s * n_tb);
                    }
                }
                noc_async_read_barrier();
                if (total_dests > 0u) {
                    noc_semaphore_wait(sender_sem_ptr, total_dests);
                    noc_semaphore_set(sender_sem_ptr, 0u);
                    { const uint32_t _sf = *(sender_sem_ptr); asm volatile("addi zero, %0, 0" :: "r"(_sf) : "memory"); }
                    uint32_t a_bytes = a_tiles << 11;
                    uint32_t off = 0u;
                    while (off < a_bytes) {
                        uint32_t chunk = a_bytes - off;
                        if (chunk > 32768u) {
                            chunk = 32768u;
                        }
                        if (n_dests > 0u) {
                            uint64_t dst_a = get_noc_multicast_addr(mx0, my0, mx1, my1, l1_a + off);
                            noc_async_write_multicast(l1_a + off, dst_a, chunk, n_dests);
                        }
                        if (n_dests_b > 0u) {
                            uint64_t dst_b = get_noc_multicast_addr(bx0, by0, bx1, by1, l1_a + off);
                            noc_async_write_multicast(l1_a + off, dst_b, chunk, n_dests_b);
                        }
                        off += chunk;
                    }
                    noc_async_write_barrier();
                    if (n_dests > 0u) {
                        noc_semaphore_set_multicast(valid_sem_addr, recv_sem_mcast, n_dests);
                    }
                    if (n_dests_b > 0u) {
                        noc_semaphore_set_multicast(valid_sem_addr, recv_sem_mcast_b, n_dests_b);
                    }
                    noc_async_writes_flushed();
                }
                cb_push_back(cb_in0, a_tiles);
                cb_push_back(cb_norm, n_tiles);
                for (uint32_t ti = 1u; ti < n_td; ++ti) {
                    uint32_t td = start_td + ti;
                    cb_reserve_back(cb_norm, n_tiles);
                    uint32_t l1_n = get_write_ptr(cb_norm);
                    for (uint32_t mi = 0u; mi < cur_m; ++mi) {
                        uint32_t row_base = (tm0 + mi) * hct + td;
                        uint32_t dst_base = l1_n + (mi << 2) * n_tb;
                        for (uint32_t s = 0u; s < 4u; ++s) {
                            noc_async_read_page(row_base + s * et, n_acc, dst_base + s * n_tb);
                        }
                    }
                    noc_async_read_barrier();
                    cb_push_back(cb_norm, n_tiles);
                }
            }
        }
        noc_async_write_barrier();
        noc_async_atomic_barrier();
    }
}
