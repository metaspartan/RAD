#include <cstdint>
#include "api/dataflow/dataflow_api.h"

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
    const auto a_acc = TensorAccessor(a_args, a_addr, 2048u);

    constexpr tt::CBIndex cb_in0 = tt::CBIndex::c_0;
    constexpr tt::CBIndex cb_out = tt::CBIndex::c_16;
    const uint32_t a_blk = mh * block_k;
    const uint32_t a_bytes = a_blk * 2048u;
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

    if constexpr (cache_a != 0u) {
        constexpr auto c_args = TensorAccessorArgs<a_args.next_compile_time_args_offset()>();
        uint32_t c_addr = get_arg_val<uint32_t>(18);
        uint32_t n_start = get_arg_val<uint32_t>(19);
        uint32_t n_count = get_arg_val<uint32_t>(20);
        uint32_t sub_w = get_arg_val<uint32_t>(21);
        uint32_t nt_total = get_arg_val<uint32_t>(22);
        const auto c_acc = TensorAccessor(c_args, c_addr, 2048u);
        const uint32_t n_blocks = (n_count + sub_w - 1u) / sub_w;
        const uint32_t c_blk = mh * sub_w;
        const uint32_t a_full = mh * kt;
        const uint32_t a_full_bytes = a_full * 2048u;
        for (uint32_t m0 = m_start; m0 < m_end; m0 += mh) {
            uint32_t cur_m = (m0 + mh <= m_end) ? mh : (m_end - m0);
            cb_reserve_back(cb_in0, a_full);
            if constexpr (is_sender != 0u) {
                uint32_t l1_a = get_write_ptr(cb_in0);
                for (uint32_t hi = 0u; hi < cur_m; ++hi) {
                    uint32_t row_dst = l1_a + hi * kt * 2048u;
                    uint32_t a_row = (m0 + hi) * kt_total;
                    for (uint32_t ki = 0u; ki < kt; ++ki) {
                        noc_async_read_page(a_row + ki, a_acc, row_dst + ki * 2048u);
                    }
                }
                noc_async_read_barrier();
                if (n_dests > 0u) {
                    noc_semaphore_wait(sender_sem_ptr, n_dests);
                    noc_semaphore_set(sender_sem_ptr, 0u);
                    uint64_t dst_mcast = get_noc_multicast_addr(mx0, my0, mx1, my1, l1_a);
                    noc_async_write_multicast(l1_a, dst_mcast, a_full_bytes, n_dests);
                    noc_semaphore_set_multicast(valid_sem_addr, recv_sem_mcast, n_dests);
                    noc_async_writes_flushed();
                }
                cb_push_back(cb_in0, a_full);
            } else {
                noc_semaphore_set(recv_sem_ptr, 0u);
                noc_semaphore_inc(sender_sem_noc, 1u);
                noc_semaphore_wait(recv_sem_ptr, 1u);
                cb_push_back(cb_in0, a_full);
            }
            for (uint32_t nb = 0u; nb < n_blocks; ++nb) {
                uint32_t n0 = nb * sub_w;
                uint32_t cur_w = (n0 + sub_w <= n_count) ? sub_w : (n_count - n0);
                cb_wait_front(cb_out, c_blk);
                uint32_t l1_c = get_read_ptr(cb_out);
                for (uint32_t hi = 0u; hi < cur_m; ++hi) {
                    uint32_t c_row = (m0 + hi) * nt_total + n_start + n0;
                    for (uint32_t wi = 0u; wi < cur_w; ++wi) {
                        noc_async_write_page(c_row + wi, c_acc, l1_c);
                        l1_c += 2048u;
                    }
                }
                noc_async_writes_flushed();
                cb_pop_front(cb_out, c_blk);
            }
        }
        noc_async_write_barrier();
        return;
    }

    for (uint32_t m0 = m_start; m0 < m_end; m0 += mh) {
        uint32_t cur_m = (m0 + mh <= m_end) ? mh : (m_end - m0);
        for (uint32_t nb = 0u; nb < n_iters; ++nb) {
            for (uint32_t k0 = 0u; k0 < kt; k0 += block_k) {
                uint32_t cur_k = (k0 + block_k <= kt) ? block_k : (kt - k0);
                cb_reserve_back(cb_in0, a_blk);
                if constexpr (is_sender != 0u) {
                    uint32_t l1_a = get_write_ptr(cb_in0);
                    for (uint32_t hi = 0u; hi < cur_m; ++hi) {
                        uint32_t row_dst = l1_a + hi * block_k * 2048u;
                        uint32_t a_row = (m0 + hi) * kt_total + k0;
                        for (uint32_t ki = 0u; ki < cur_k; ++ki) {
                            noc_async_read_page(a_row + ki, a_acc, row_dst + ki * 2048u);
                        }
                        if (cur_k < block_k) {
                            uint32_t* z = reinterpret_cast<uint32_t*>(row_dst + cur_k * 2048u);
                            uint32_t z_words = (block_k - cur_k) * 512u;
                            for (uint32_t zi = 0u; zi < z_words; ++zi) {
                                z[zi] = 0u;
                            }
                        }
                    }
                    noc_async_read_barrier();
                    if (n_dests > 0u) {
                        noc_semaphore_wait(sender_sem_ptr, n_dests);
                        noc_semaphore_set(sender_sem_ptr, 0u);
                        uint64_t dst_mcast = get_noc_multicast_addr(mx0, my0, mx1, my1, l1_a);
                        noc_async_write_multicast(l1_a, dst_mcast, a_bytes, n_dests);
                        noc_semaphore_set_multicast(valid_sem_addr, recv_sem_mcast, n_dests);
                        noc_async_writes_flushed();
                    }
                    cb_push_back(cb_in0, a_blk);
                } else {
                    noc_semaphore_set(recv_sem_ptr, 0u);
                    noc_semaphore_inc(sender_sem_noc, 1u);
                    noc_semaphore_wait(recv_sem_ptr, 1u);
                    cb_push_back(cb_in0, a_blk);
                }
            }
        }
    }
}
