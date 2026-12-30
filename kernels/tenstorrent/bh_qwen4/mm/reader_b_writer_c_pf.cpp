#include <cstdint>
#include "api/dataflow/dataflow_api.h"

void kernel_main() {
    uint32_t b_addr = get_arg_val<uint32_t>(0);
    uint32_t c_addr = get_arg_val<uint32_t>(1);
    uint32_t bank_id = get_arg_val<uint32_t>(2);
    uint32_t b_bank_off = get_arg_val<uint32_t>(3);
    uint32_t m_start = get_arg_val<uint32_t>(4);
    uint32_t m_count = get_arg_val<uint32_t>(5);
    uint32_t n_start = get_arg_val<uint32_t>(6);
    uint32_t n_count = get_arg_val<uint32_t>(7);
    uint32_t n_iters = get_arg_val<uint32_t>(8);
    uint32_t kt = get_arg_val<uint32_t>(9);
    uint32_t mh = get_arg_val<uint32_t>(10);
    uint32_t sub_w = get_arg_val<uint32_t>(11);
    uint32_t block_k = get_arg_val<uint32_t>(12);
    uint32_t nt_total = get_arg_val<uint32_t>(13);
    uint32_t b_mx_start = get_arg_val<uint32_t>(14);
    uint32_t b_my_start = get_arg_val<uint32_t>(15);
    uint32_t b_mx_end = get_arg_val<uint32_t>(16);
    uint32_t b_my_end = get_arg_val<uint32_t>(17);
    uint32_t b_n_dests = get_arg_val<uint32_t>(18);
    uint32_t b_sender_x = get_arg_val<uint32_t>(19);
    uint32_t b_sender_y = get_arg_val<uint32_t>(20);
    uint32_t b_sender_sem_id = get_arg_val<uint32_t>(21);
    uint32_t b_recv_sem_id = get_arg_val<uint32_t>(22);
    uint32_t b_valid_sem_id = get_arg_val<uint32_t>(23);
    uint32_t m_iters = get_arg_val<uint32_t>(24);

    constexpr uint32_t b_mode = get_compile_time_arg_val(0);
    constexpr uint32_t skip_c = get_compile_time_arg_val(1);
    constexpr auto c_args = TensorAccessorArgs<2>();
    const auto c_acc = TensorAccessor(c_args, c_addr, 2048u);

    constexpr tt::CBIndex cb_in1 = tt::CBIndex::c_1;
    constexpr tt::CBIndex cb_out = tt::CBIndex::c_16;

    if (m_iters == 0u || n_iters == 0u || kt == 0u) {
        return;
    }

    const uint32_t b_tile_bytes = get_tile_size(cb_in1);
    const uint32_t b_blk = block_k * sub_w;
    const uint32_t b_blk_bytes = b_blk * b_tile_bytes;
    const uint32_t c_blk = mh * sub_w;
    const uint32_t b_block_stride = kt * sub_w * b_tile_bytes;
    const uint32_t n_blocks = (n_count + sub_w - 1u) / sub_w;
    const uint32_t m_end = m_start + m_count;

    const uint32_t b_sender_sem_addr = get_semaphore(b_sender_sem_id);
    const uint32_t b_recv_sem_addr = get_semaphore(b_recv_sem_id);
    const uint32_t b_valid_sem_addr = get_semaphore(b_valid_sem_id);
    volatile tt_l1_ptr uint32_t* b_sender_sem_ptr = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(b_sender_sem_addr);
    volatile tt_l1_ptr uint32_t* b_recv_sem_ptr = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(b_recv_sem_addr);
    const uint64_t b_sender_sem_noc = get_noc_addr(b_sender_x, b_sender_y, b_sender_sem_addr);
    const uint64_t b_recv_sem_mcast = get_noc_multicast_addr(b_mx_start, b_my_start, b_mx_end, b_my_end, b_recv_sem_addr);

    for (uint32_t mi = 0u; mi < m_iters; ++mi) {
        uint32_t m0 = m_start + mi * mh;
        bool active_m = (m0 < m_end);
        uint32_t cur_m = active_m ? ((m0 + mh <= m_end) ? mh : (m_end - m0)) : 0u;
        for (uint32_t nb = 0u; nb < n_iters; ++nb) {
            if (nb >= n_blocks) {
                continue;
            }
            uint32_t n0 = nb * sub_w;
            uint32_t cur_w = (n0 + sub_w <= n_count) ? sub_w : (n_count - n0);
            uint32_t nb_base = b_bank_off + nb * b_block_stride;
            for (uint32_t k0 = 0u; k0 < kt; k0 += block_k) {
                uint32_t cur_k = (k0 + block_k <= kt) ? block_k : (kt - k0);
                cb_reserve_back(cb_in1, b_blk);
                if constexpr (b_mode == 2u) {
                    noc_semaphore_set(b_recv_sem_ptr, 0u);
                    noc_semaphore_inc(b_sender_sem_noc, 1u);
                    noc_semaphore_wait(b_recv_sem_ptr, 1u);
                    if (active_m) {
                        cb_push_back(cb_in1, b_blk);
                    }
                } else {
                    uint32_t bytes = cur_k * cur_w * b_tile_bytes;
                    uint32_t boff = nb_base + k0 * cur_w * b_tile_bytes;
                    uint32_t l1_b = get_write_ptr(cb_in1);
                    uint64_t b_noc = get_noc_addr_from_bank_id<true>(bank_id, b_addr + boff);
                    noc_async_read(b_noc, l1_b, bytes);
                    noc_async_read_barrier();
                    if (cur_k < block_k) {
                        uint32_t* z = reinterpret_cast<uint32_t*>(l1_b + bytes);
                        uint32_t z_words = ((block_k - cur_k) * cur_w * b_tile_bytes) >> 2;
                        for (uint32_t zi = 0u; zi < z_words; ++zi) {
                            z[zi] = 0u;
                        }
                    }
                    if constexpr (b_mode == 1u) {
                        if (b_n_dests > 0u) {
                            noc_semaphore_wait(b_sender_sem_ptr, b_n_dests);
                            noc_semaphore_set(b_sender_sem_ptr, 0u);
                            uint64_t b_dst_mcast = get_noc_multicast_addr(b_mx_start, b_my_start, b_mx_end, b_my_end, l1_b);
                            noc_async_write_multicast(l1_b, b_dst_mcast, b_blk_bytes, b_n_dests);
                            noc_semaphore_set_multicast(b_valid_sem_addr, b_recv_sem_mcast, b_n_dests);
                            noc_async_writes_flushed();
                        }
                    }
                    if (active_m) {
                        cb_push_back(cb_in1, b_blk);
                    }
                }
            }
            if constexpr (skip_c == 0u) {
                if (active_m) {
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
        }
    }
    if constexpr (skip_c == 0u) {
        noc_async_write_barrier();
    }
}
