#include <cstdint>
#include "api/dataflow/dataflow_api.h"

namespace {

FORCE_INLINE void bh_mcast_write(uint32_t src, uint64_t dst, uint32_t bytes, uint32_t dests) {
    uint32_t off = 0u;
    while (off < bytes) {
        uint32_t chk = bytes - off;
        if (chk > NOC_MAX_BURST_SIZE) {
            chk = NOC_MAX_BURST_SIZE;
        }
        ncrisc_noc_fast_write_any_len<noc_mode>(
            noc_index, write_cmd_buf, src + off, dst + off, chk,
            NOC_MULTICAST_WRITE_VC, true, false, dests, false
        );
        off += chk;
    }
}

FORCE_INLINE void bh_mcast_flag(uint32_t src, uint64_t dst, uint32_t dests) {
    ncrisc_noc_fast_write_any_len<noc_mode>(
        noc_index, write_reg_cmd_buf, src, dst, 4u,
        NOC_MULTICAST_WRITE_VC, true, false, dests, false
    );
}

}

void kernel_main() {
    uint32_t a_addr = get_arg_val<uint32_t>(0);
    uint32_t m_start = get_arg_val<uint32_t>(1);
    uint32_t m_count = get_arg_val<uint32_t>(2);
    uint32_t n_iters = get_arg_val<uint32_t>(3);
    uint32_t kt = get_arg_val<uint32_t>(4);
    uint32_t mh = get_arg_val<uint32_t>(5);
    uint32_t block_k = get_arg_val<uint32_t>(6);
    uint32_t mx0 = get_arg_val<uint32_t>(7);
    uint32_t my0 = get_arg_val<uint32_t>(8);
    uint32_t mx1 = get_arg_val<uint32_t>(9);
    uint32_t my1 = get_arg_val<uint32_t>(10);
    uint32_t n_dests = get_arg_val<uint32_t>(11);
    uint32_t sender_x = get_arg_val<uint32_t>(12);
    uint32_t sender_y = get_arg_val<uint32_t>(13);
    uint32_t sender_sem_id = get_arg_val<uint32_t>(14);
    uint32_t recv_sem_id = get_arg_val<uint32_t>(15);
    uint32_t kt_total = get_arg_val<uint32_t>(16);
    uint32_t valid_sem_id = get_arg_val<uint32_t>(17);

    constexpr uint32_t is_sender = get_compile_time_arg_val(0);
    constexpr uint32_t cache_a = get_compile_time_arg_val(1);
    constexpr auto a_args = TensorAccessorArgs<2>();

    constexpr tt::CBIndex cb_in0 = tt::CBIndex::c_0;
    constexpr tt::CBIndex cb_out = tt::CBIndex::c_16;
    const uint32_t a_tb = get_tile_size(cb_in0);
    const auto a_acc = TensorAccessor(a_args, a_addr, a_tb);
    const uint32_t a_blk = mh * block_k;
    const uint32_t a_bytes = a_blk * a_tb;
    const uint32_t m_end = m_start + m_count;

    if (m_count == 0u || n_iters == 0u || kt == 0u) {
        return;
    }

    const uint32_t sender_sem_addr = get_semaphore(sender_sem_id);
    const uint32_t recv_sem_addr = get_semaphore(recv_sem_id);
    const uint32_t valid_sem_addr = get_semaphore(valid_sem_id);
    volatile tt_l1_ptr uint32_t* sender_sem_ptr = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(sender_sem_addr);
    volatile tt_l1_ptr uint32_t* recv_sem_ptr = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(recv_sem_addr);
    const uint64_t sender_sem_noc = get_noc_addr(sender_x, sender_y, sender_sem_addr);
    const uint64_t recv_sem_mcast = get_noc_multicast_addr(mx0, my0, mx1, my1, recv_sem_addr);

    if constexpr (cache_a == 3u) {
        uint32_t col_x = get_arg_val<uint32_t>(18);
        uint32_t n_active = get_arg_val<uint32_t>(19);
        uint32_t rsem_addr[4];
        volatile tt_l1_ptr uint32_t* rsem_ptr[4];
        uint64_t rp_sender_noc[4];
        for (uint32_t c = 0u; c < 4u; ++c) {
            rsem_addr[c] = get_semaphore(get_arg_val<uint32_t>(20u + c));
            rsem_ptr[c] = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(rsem_addr[c]);
            uint32_t rpx = get_arg_val<uint32_t>(24u + c * 2u);
            uint32_t rpy = get_arg_val<uint32_t>(25u + c * 2u);
            rp_sender_noc[c] = get_noc_addr(rpx, rpy, sender_sem_addr);
        }
        uint32_t lx0 = get_arg_val<uint32_t>(32);
        uint32_t ly0 = get_arg_val<uint32_t>(33);
        uint32_t lx1 = get_arg_val<uint32_t>(34);
        uint32_t ly1 = get_arg_val<uint32_t>(35);
        uint32_t n_left = get_arg_val<uint32_t>(36);
        const uint32_t row_bytes = block_k * a_tb;
        const uint32_t my_rsem_addr = (col_x < 4u) ? rsem_addr[col_x] : 0u;
        const uint64_t left_sem_mcast = (n_left > 0u) ? get_noc_multicast_addr(lx0, ly0, lx1, ly1, my_rsem_addr) : 0ULL;
        const uint64_t right_sem_mcast = (n_dests > 0u) ? get_noc_multicast_addr(mx0, my0, mx1, my1, my_rsem_addr) : 0ULL;
        const uint32_t n_peers = (n_active > 1u) ? (n_active - 1u) : 0u;
        uint32_t my_step = 0u;

        for (uint32_t m0 = m_start; m0 < m_end; m0 += mh) {
            uint32_t cur_m = (m0 + mh <= m_end) ? mh : (m_end - m0);
            uint32_t n_readers = (cur_m < 4u) ? cur_m : 4u;
            for (uint32_t nb = 0u; nb < n_iters; ++nb) {
                for (uint32_t k0 = 0u; k0 < kt; k0 += block_k) {
                    uint32_t cur_k = (k0 + block_k <= kt) ? block_k : (kt - k0);
                    cb_reserve_back(cb_in0, a_blk);
                    uint32_t l1_a = get_write_ptr(cb_in0);
                    for (uint32_t c = 0u; c < n_readers; ++c) {
                        if (c != col_x) {
                            noc_semaphore_set(rsem_ptr[c], 0u);
                            { const uint32_t _sf = *(rsem_ptr[c]); asm volatile("addi zero, %0, 0" :: "r"(_sf) : "memory"); }
                            noc_semaphore_inc(rp_sender_noc[c], 1u);
                        }
                    }
                    noc_async_atomic_barrier();

                    if (col_x < n_readers) {
                        ++my_step;
                        uint32_t row_dst = l1_a + col_x * row_bytes;
                        uint32_t a_row = (m0 + col_x) * kt_total + k0;
                        for (uint32_t ki = 0u; ki < cur_k; ++ki) {
                            noc_async_read_page(a_row + ki, a_acc, row_dst + ki * a_tb);
                        }
                        noc_async_read_barrier();
                        if (cur_k < block_k) {
                            uint32_t* z = reinterpret_cast<uint32_t*>(row_dst + cur_k * a_tb);
                            uint32_t z_words = ((block_k - cur_k) * a_tb) >> 2;
                            for (uint32_t zi = 0u; zi < z_words; ++zi) {
                                z[zi] = 0u;
                            }
                            const uint32_t f_z = *reinterpret_cast<const volatile uint32_t*>(row_dst + row_bytes - 4u);
                            asm volatile("addi zero, %0, 0" :: "r"(f_z) : "memory");
                        }
                        if (n_peers > 0u) {
                            noc_semaphore_wait_min(sender_sem_ptr, my_step * n_peers);
                            if (n_left > 0u) {
                                uint64_t l_dst = get_noc_multicast_addr(lx0, ly0, lx1, ly1, row_dst);
                                bh_mcast_write(row_dst, l_dst, row_bytes, n_left);
                            }
                            if (n_dests > 0u) {
                                uint64_t r_dst = get_noc_multicast_addr(mx0, my0, mx1, my1, row_dst);
                                bh_mcast_write(row_dst, r_dst, row_bytes, n_dests);
                            }
                            noc_async_write_barrier();
                            if (n_left > 0u) {
                                bh_mcast_flag(valid_sem_addr, left_sem_mcast, n_left);
                            }
                            if (n_dests > 0u) {
                                bh_mcast_flag(valid_sem_addr, right_sem_mcast, n_dests);
                            }
                            noc_async_writes_flushed();
                        }
                    }

                    for (uint32_t c = 0u; c < n_readers; ++c) {
                        if (c != col_x) {
                            noc_semaphore_wait(rsem_ptr[c], 1u);
                        }
                    }
                    cb_push_back(cb_in0, a_blk);
                }
            }
        }
        noc_async_write_barrier();
        noc_async_atomic_barrier();
        if (col_x < 4u) {
            noc_semaphore_set(sender_sem_ptr, 0u);
            { const uint32_t _sf = *(sender_sem_ptr); asm volatile("addi zero, %0, 0" :: "r"(_sf) : "memory"); }
        }
        return;
    }

    if constexpr (cache_a == 1u || cache_a == 2u) {
        constexpr auto c_args = TensorAccessorArgs<a_args.next_compile_time_args_offset()>();
        uint32_t c_addr = get_arg_val<uint32_t>(18);
        uint32_t n_start = get_arg_val<uint32_t>(19);
        uint32_t n_count = get_arg_val<uint32_t>(20);
        uint32_t sub_w = get_arg_val<uint32_t>(21);
        uint32_t nt_total = get_arg_val<uint32_t>(22);
        const uint32_t c_tb = get_tile_size(cb_out);
        const auto c_acc = TensorAccessor(c_args, c_addr, c_tb);
        const uint32_t n_blocks = (n_count + sub_w - 1u) / sub_w;
        const uint32_t c_blk = mh * sub_w;
        const uint32_t a_full = mh * kt;
        const uint32_t a_full_bytes = a_full * a_tb;
        uint32_t c1_addr = 0u;
        uint32_t c2_addr = 0u;
        uint32_t cut1 = 0xFFFFFFFFu;
        uint32_t cut2 = 0xFFFFFFFFu;
        uint32_t nt0 = nt_total;
        uint32_t nt1 = nt_total;
        uint32_t nt2 = nt_total;
        if constexpr (cache_a == 2u) {
            c1_addr = get_arg_val<uint32_t>(23);
            c2_addr = get_arg_val<uint32_t>(24);
            cut1 = get_arg_val<uint32_t>(25);
            cut2 = get_arg_val<uint32_t>(26);
            nt0 = cut1;
            nt1 = (cut2 == 0xFFFFFFFFu) ? (nt_total - cut1) : (cut2 - cut1);
            nt2 = (cut2 == 0xFFFFFFFFu) ? 0u : (nt_total - cut2);
        }
        const auto c1_acc = TensorAccessor(c_args, c1_addr, c_tb);
        const auto c2_acc = TensorAccessor(c_args, c2_addr, c_tb);
        for (uint32_t m0 = m_start; m0 < m_end; m0 += mh) {
            uint32_t cur_m = (m0 + mh <= m_end) ? mh : (m_end - m0);
            cb_reserve_back(cb_in0, a_full);
            if constexpr (is_sender != 0u) {
                uint32_t l1_a = get_write_ptr(cb_in0);
                for (uint32_t hi = 0u; hi < cur_m; ++hi) {
                    uint32_t row_dst = l1_a + hi * kt * a_tb;
                    uint32_t a_row = (m0 + hi) * kt_total;
                    for (uint32_t ki = 0u; ki < kt; ++ki) {
                        noc_async_read_page(a_row + ki, a_acc, row_dst + ki * a_tb);
                    }
                }
                noc_async_read_barrier();
                if (n_dests > 0u) {
                    noc_semaphore_wait(sender_sem_ptr, n_dests);
                    noc_semaphore_set(sender_sem_ptr, 0u);
                    { const uint32_t _sf = *(sender_sem_ptr); asm volatile("addi zero, %0, 0" :: "r"(_sf) : "memory"); }
                    bh_mcast_write(l1_a, get_noc_multicast_addr(mx0, my0, mx1, my1, l1_a), a_full_bytes, n_dests);
                    noc_async_write_barrier();
                    bh_mcast_flag(valid_sem_addr, recv_sem_mcast, n_dests);
                    noc_async_writes_flushed();
                }
                cb_push_back(cb_in0, a_full);
            } else {
                noc_semaphore_set(recv_sem_ptr, 0u);
                { const uint32_t _sf = *(recv_sem_ptr); asm volatile("addi zero, %0, 0" :: "r"(_sf) : "memory"); }
                noc_semaphore_inc(sender_sem_noc, 1u);
                noc_async_atomic_barrier();
                noc_semaphore_wait(recv_sem_ptr, 1u);
                cb_push_back(cb_in0, a_full);
            }
            for (uint32_t nb = 0u; nb < n_blocks; ++nb) {
                uint32_t n0 = nb * sub_w;
                uint32_t cur_w = (n0 + sub_w <= n_count) ? sub_w : (n_count - n0);
                cb_wait_front(cb_out, c_blk);
                uint32_t l1_c = get_read_ptr(cb_out);
                for (uint32_t hi = 0u; hi < cur_m; ++hi) {
                    uint32_t row_m = m0 + hi;
                    for (uint32_t wi = 0u; wi < cur_w; ++wi) {
                        uint32_t col = n_start + n0 + wi;
                        if constexpr (cache_a == 2u) {
                            if (col < cut1) {
                                noc_async_write_one_packet(l1_c, c_acc.get_noc_addr(row_m * nt0 + col), c_tb, noc_index, 3u);
                            } else if (col < cut2) {
                                noc_async_write_one_packet(l1_c, c1_acc.get_noc_addr(row_m * nt1 + (col - cut1)), c_tb, noc_index, 3u);
                            } else {
                                noc_async_write_one_packet(l1_c, c2_acc.get_noc_addr(row_m * nt2 + (col - cut2)), c_tb, noc_index, 3u);
                            }
                        } else {
                            noc_async_write_one_packet(l1_c, c_acc.get_noc_addr(row_m * nt_total + col), c_tb, noc_index, 3u);
                        }
                        l1_c += c_tb;
                    }
                }
                noc_async_writes_flushed();
                cb_pop_front(cb_out, c_blk);
            }
        }
        noc_async_write_barrier();
        noc_async_atomic_barrier();
        return;
    }

    if constexpr (is_sender != 0u) {
        auto issue_a = [&](uint32_t rm0, uint32_t rk0, uint32_t l1_dst) {
            uint32_t cm = (rm0 + mh <= m_end) ? mh : (m_end - rm0);
            uint32_t ck = (rk0 + block_k <= kt) ? block_k : (kt - rk0);
            for (uint32_t hi = 0u; hi < cm; ++hi) {
                uint32_t row_dst = l1_dst + hi * block_k * a_tb;
                uint32_t a_row = (rm0 + hi) * kt_total + rk0;
                for (uint32_t ki = 0u; ki < ck; ++ki) {
                    noc_async_read_page(a_row + ki, a_acc, row_dst + ki * a_tb);
                }
                if (ck < block_k) {
                    uint32_t* z = reinterpret_cast<uint32_t*>(row_dst + ck * a_tb);
                    uint32_t z_words = ((block_k - ck) * a_tb) >> 2;
                    for (uint32_t zi = 0u; zi < z_words; ++zi) {
                        z[zi] = 0u;
                    }
                }
            }
        };
        uint32_t k_steps = (kt + block_k - 1u) / block_k;
        uint32_t m_steps = (m_count + mh - 1u) / mh;
        uint32_t total_steps = m_steps * n_iters * k_steps;
        cb_reserve_back(cb_in0, a_blk);
        uint32_t l1_cur = get_write_ptr(cb_in0);
        issue_a(m_start, 0u, l1_cur);
        uint32_t cur_ms = 0u;
        uint32_t cur_nb = 0u;
        uint32_t cur_ks = 0u;
        for (uint32_t st = 0u; st < total_steps; ++st) {
            noc_async_read_barrier();
            if (n_dests > 0u) {
                noc_semaphore_wait(sender_sem_ptr, n_dests);
                noc_semaphore_set(sender_sem_ptr, 0u);
                { const uint32_t _sf = *(sender_sem_ptr); asm volatile("addi zero, %0, 0" :: "r"(_sf) : "memory"); }
                bh_mcast_write(l1_cur, get_noc_multicast_addr(mx0, my0, mx1, my1, l1_cur), a_bytes, n_dests);
                noc_async_write_barrier();
                bh_mcast_flag(valid_sem_addr, recv_sem_mcast, n_dests);
                noc_async_writes_flushed();
            }
            cb_push_back(cb_in0, a_blk);
            if (st + 1u < total_steps) {
                if constexpr (cache_a == 4u) {
                    ++cur_ks;
                    if (cur_ks == k_steps) {
                        cur_ks = 0u;
                        ++cur_ms;
                        if (cur_ms == m_steps) {
                            cur_ms = 0u;
                            ++cur_nb;
                        }
                    }
                } else {
                    ++cur_ks;
                    if (cur_ks == k_steps) {
                        cur_ks = 0u;
                        ++cur_nb;
                        if (cur_nb == n_iters) {
                            cur_nb = 0u;
                            ++cur_ms;
                        }
                    }
                }
                cb_reserve_back(cb_in0, a_blk);
                l1_cur = get_write_ptr(cb_in0);
                issue_a(m_start + cur_ms * mh, cur_ks * block_k, l1_cur);
            }
        }
    } else {
        for (uint32_t m0 = m_start; m0 < m_end; m0 += mh) {
            for (uint32_t nb = 0u; nb < n_iters; ++nb) {
                for (uint32_t k0 = 0u; k0 < kt; k0 += block_k) {
                    cb_reserve_back(cb_in0, a_blk);
                    noc_semaphore_set(recv_sem_ptr, 0u);
                    { const uint32_t _sf = *(recv_sem_ptr); asm volatile("addi zero, %0, 0" :: "r"(_sf) : "memory"); }
                    noc_semaphore_inc(sender_sem_noc, 1u);
                    noc_async_atomic_barrier();
                    noc_semaphore_wait(recv_sem_ptr, 1u);
                    cb_push_back(cb_in0, a_blk);
                }
            }
        }
    }
    noc_async_write_barrier();
    noc_async_atomic_barrier();
}
