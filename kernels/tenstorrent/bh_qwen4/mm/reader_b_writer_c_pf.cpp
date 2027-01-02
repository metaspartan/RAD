#include <cstdint>
#include "api/dataflow/dataflow_api.h"
#include "../bh_qwen4_layout.hpp"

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

    constexpr uint32_t b_mode_raw = get_compile_time_arg_val(0);
    constexpr uint32_t b_mode = b_mode_raw & 3u;
    constexpr uint32_t cache_b = (b_mode_raw >> 2) & 1u;
    constexpr uint32_t nb_outer = (b_mode_raw >> 3) & 1u;
    constexpr uint32_t skip_c = get_compile_time_arg_val(1);
    constexpr auto c_args = TensorAccessorArgs<2>();
    constexpr tt::CBIndex cb_in1 = tt::CBIndex::c_1;
    constexpr tt::CBIndex cb_out = tt::CBIndex::c_16;
    const uint32_t c_tb = get_tile_size(cb_out);
    const auto c_acc = TensorAccessor(c_args, c_addr, c_tb);

    if (m_iters == 0u || n_iters == 0u || kt == 0u) {
        return;
    }

    const uint32_t b_tile_bytes = get_tile_size(cb_in1);
    const uint32_t b_blk = block_k * sub_w;
    const uint32_t b_blk_bytes = b_blk * b_tile_bytes;
    const uint32_t b_full = kt * sub_w;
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

    if constexpr (nb_outer != 0u) {
        for (uint32_t nb = 0u; nb < n_iters; ++nb) {
            if (nb >= n_blocks) {
                continue;
            }
            uint32_t n0 = nb * sub_w;
            uint32_t cur_w = (n0 + sub_w <= n_count) ? sub_w : (n_count - n0);
            uint32_t nb_base = b_bank_off + nb * b_block_stride;
            uint32_t cur_bytes = kt * cur_w * b_tile_bytes;
            cb_reserve_back(cb_in1, b_full);
            uint32_t l1_b = get_write_ptr(cb_in1);
            if constexpr (b_mode == 2u) {
                noc_semaphore_set(b_recv_sem_ptr, 0u);
                { const uint32_t _sf = *(b_recv_sem_ptr); asm volatile("addi zero, %0, 0" :: "r"(_sf) : "memory"); }
                noc_semaphore_inc(b_sender_sem_noc, 1u);
                noc_async_atomic_barrier();
                noc_semaphore_wait(b_recv_sem_ptr, 1u);
            } else {
                noc_async_read(get_noc_addr_from_bank_id<true>(bank_id, b_addr + nb_base), l1_b, cur_bytes);
                noc_async_read_barrier();
                if constexpr (b_mode == 1u) {
                    if (b_n_dests > 0u) {
                        noc_semaphore_wait(b_sender_sem_ptr, b_n_dests);
                        noc_semaphore_set(b_sender_sem_ptr, 0u);
                        { const uint32_t _sf = *(b_sender_sem_ptr); asm volatile("addi zero, %0, 0" :: "r"(_sf) : "memory"); }
                        bh_mcast_write(l1_b, get_noc_multicast_addr(b_mx_start, b_my_start, b_mx_end, b_my_end, l1_b), cur_bytes, b_n_dests);
                        noc_async_write_barrier();
                        bh_mcast_flag(b_valid_sem_addr, b_recv_sem_mcast, b_n_dests);
                        noc_async_writes_flushed();
                    }
                }
            }
            if (m_count > 0u) {
                cb_push_back(cb_in1, b_full);
            }
            for (uint32_t mi = 0u; mi < m_iters; ++mi) {
                uint32_t m0 = m_start + mi * mh;
                bool active_m = (m0 < m_end);
                uint32_t cur_m = active_m ? ((m0 + mh <= m_end) ? mh : (m_end - m0)) : 0u;
                if constexpr (skip_c == 0u) {
                    if (active_m) {
                        cb_wait_front(cb_out, c_blk);
                        uint32_t l1_c = get_read_ptr(cb_out);
                        for (uint32_t hi = 0u; hi < cur_m; ++hi) {
                            uint32_t c_row = (m0 + hi) * nt_total + n_start + n0;
                            for (uint32_t wi = 0u; wi < cur_w; ++wi) {
                                noc_async_write_one_packet(l1_c, c_acc.get_noc_addr(c_row + wi), c_tb, noc_index, 3u);
                                l1_c += c_tb;
                            }
                        }
                        noc_async_writes_flushed();
                        cb_pop_front(cb_out, c_blk);
                    }
                } else if constexpr (skip_c == 3u) {
                    if (active_m) {
                        uint32_t c1_addr = get_arg_val<uint32_t>(25);
                        uint32_t c2_addr = get_arg_val<uint32_t>(26);
                        uint32_t cut1 = get_arg_val<uint32_t>(27);
                        uint32_t cut2 = get_arg_val<uint32_t>(28);
                        uint32_t nt0 = cut1;
                        uint32_t nt1 = (cut2 == 0xFFFFFFFFu) ? (nt_total - cut1) : (cut2 - cut1);
                        uint32_t nt2 = (cut2 == 0xFFFFFFFFu) ? 0u : (nt_total - cut2);
                        const auto c1_acc = TensorAccessor(c_args, c1_addr, c_tb);
                        const auto c2_acc = TensorAccessor(c_args, c2_addr, c_tb);
                        cb_wait_front(cb_out, c_blk);
                        uint32_t l1_c = get_read_ptr(cb_out);
                        for (uint32_t hi = 0u; hi < cur_m; ++hi) {
                            uint32_t row_m = m0 + hi;
                            for (uint32_t wi = 0u; wi < cur_w; ++wi) {
                                uint32_t col = n_start + n0 + wi;
                                if (col < cut1) {
                                    noc_async_write_one_packet(l1_c, c_acc.get_noc_addr(row_m * nt0 + col), c_tb, noc_index, 3u);
                                } else if (col < cut2) {
                                    noc_async_write_one_packet(l1_c, c1_acc.get_noc_addr(row_m * nt1 + (col - cut1)), c_tb, noc_index, 3u);
                                } else {
                                    noc_async_write_one_packet(l1_c, c2_acc.get_noc_addr(row_m * nt2 + (col - cut2)), c_tb, noc_index, 3u);
                                }
                                l1_c += c_tb;
                            }
                        }
                        noc_async_writes_flushed();
                        cb_pop_front(cb_out, c_blk);
                    }
                }
            }
        }
        noc_async_write_barrier();
        noc_async_atomic_barrier();
        return;
    }

    if constexpr (cache_b != 0u) {
        if (n_blocks > 0u) {
            uint32_t b_all_tiles = kt * n_count;
            uint32_t full_bytes = b_all_tiles * b_tile_bytes;
            cb_reserve_back(cb_in1, b_all_tiles);
            uint32_t l1_b = get_write_ptr(cb_in1);
            if constexpr (b_mode == 2u) {
                noc_semaphore_set(b_recv_sem_ptr, 0u);
                { const uint32_t _sf = *(b_recv_sem_ptr); asm volatile("addi zero, %0, 0" :: "r"(_sf) : "memory"); }
                noc_semaphore_inc(b_sender_sem_noc, 1u);
                noc_async_atomic_barrier();
                noc_semaphore_wait(b_recv_sem_ptr, 1u);
            } else {
                uint64_t b_noc = get_noc_addr_from_bank_id<true>(bank_id, b_addr + b_bank_off);
                noc_async_read(b_noc, l1_b, full_bytes);
                noc_async_read_barrier();
                if constexpr (b_mode == 1u) {
                    if (b_n_dests > 0u) {
                        noc_semaphore_wait(b_sender_sem_ptr, b_n_dests);
                        noc_semaphore_set(b_sender_sem_ptr, 0u);
                        { const uint32_t _sf = *(b_sender_sem_ptr); asm volatile("addi zero, %0, 0" :: "r"(_sf) : "memory"); }
                        bh_mcast_write(l1_b, get_noc_multicast_addr(b_mx_start, b_my_start, b_mx_end, b_my_end, l1_b), full_bytes, b_n_dests);
                        noc_async_write_barrier();
                        bh_mcast_flag(b_valid_sem_addr, b_recv_sem_mcast, b_n_dests);
                        noc_async_writes_flushed();
                    }
                }
            }
            if (m_count > 0u) {
                cb_push_back(cb_in1, b_all_tiles);
            }
        }
    }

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
            if constexpr (cache_b == 0u) {
                if constexpr (b_mode == 2u) {
                    for (uint32_t k0 = 0u; k0 < kt; k0 += block_k) {
                        cb_reserve_back(cb_in1, b_blk);
                        noc_semaphore_set(b_recv_sem_ptr, 0u);
                        { const uint32_t _sf = *(b_recv_sem_ptr); asm volatile("addi zero, %0, 0" :: "r"(_sf) : "memory"); }
                        noc_semaphore_inc(b_sender_sem_noc, 1u);
                        noc_async_atomic_barrier();
                        noc_semaphore_wait(b_recv_sem_ptr, 1u);
                        if (active_m) {
                            cb_push_back(cb_in1, b_blk);
                        }
                    }
                } else {
                    cb_reserve_back(cb_in1, b_blk);
                    uint32_t l1_b = get_write_ptr(cb_in1);
                    uint32_t cur_k0 = (block_k <= kt) ? block_k : kt;
                    uint32_t bytes0 = cur_k0 * cur_w * b_tile_bytes;
                    noc_async_read(get_noc_addr_from_bank_id<true>(bank_id, b_addr + nb_base), l1_b, bytes0);
                    for (uint32_t k0 = 0u; k0 < kt; k0 += block_k) {
                        uint32_t cur_k = (k0 + block_k <= kt) ? block_k : (kt - k0);
                        uint32_t bytes = cur_k * cur_w * b_tile_bytes;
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
                                { const uint32_t _sf = *(b_sender_sem_ptr); asm volatile("addi zero, %0, 0" :: "r"(_sf) : "memory"); }
                                uint64_t b_dst_mcast = get_noc_multicast_addr(b_mx_start, b_my_start, b_mx_end, b_my_end, l1_b);
                                bh_mcast_write(l1_b, b_dst_mcast, b_blk_bytes, b_n_dests);
                                noc_async_write_barrier();
                                bh_mcast_flag(b_valid_sem_addr, b_recv_sem_mcast, b_n_dests);
                                noc_async_writes_flushed();
                            }
                        }
                        if (active_m) {
                            cb_push_back(cb_in1, b_blk);
                        }
                        uint32_t k_nxt = k0 + block_k;
                        if (k_nxt < kt) {
                            cb_reserve_back(cb_in1, b_blk);
                            l1_b = get_write_ptr(cb_in1);
                            uint32_t nk = (k_nxt + block_k <= kt) ? block_k : (kt - k_nxt);
                            uint32_t nbytes = nk * cur_w * b_tile_bytes;
                            uint32_t nboff = nb_base + k_nxt * cur_w * b_tile_bytes;
                            noc_async_read(get_noc_addr_from_bank_id<true>(bank_id, b_addr + nboff), l1_b, nbytes);
                        }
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
                            l1_c += c_tb;
                        }
                    }
                    noc_async_writes_flushed();
                    cb_pop_front(cb_out, c_blk);
                }
            } else if constexpr (skip_c == 2u) {
                if (active_m) {
                    cb_wait_front(cb_out, c_blk);
                    uint32_t l1_c = get_read_ptr(cb_out);
                    uint32_t col_id = n_start + n0;
                    for (uint32_t hi = 0u; hi < cur_m; ++hi) {
                        if (col_id < 8u) {
                            noc_async_write_one_packet(l1_c, c_acc.get_noc_addr((m0 + hi) * 8u + col_id), 2048u, noc_index, 3u);
                        } else {
                            uint16_t* ig_p = reinterpret_cast<uint16_t*>(l1_c);
                            for (uint32_t r = 0u; r < 32u; ++r) {
                                for (uint32_t c = 4u; c < 32u; ++c) {
                                    ig_p[bh_tile_elem_off(r, c)] = 0u;
                                }
                            }
                            const uint32_t f_ig = *reinterpret_cast<const volatile uint32_t*>(l1_c + 2044u);
                            asm volatile("addi zero, %0, 0" :: "r"(f_ig) : "memory");
                            noc_async_write_one_packet(l1_c, c_acc.get_noc_addr(m0 + hi), 2048u, noc_index, 3u);
                        }
                        l1_c += 2048u;
                    }
                    noc_async_writes_flushed();
                    cb_pop_front(cb_out, c_blk);
                }
            } else if constexpr (skip_c == 3u) {
                if (active_m) {
                    uint32_t c1_addr = get_arg_val<uint32_t>(25);
                    uint32_t c2_addr = get_arg_val<uint32_t>(26);
                    uint32_t cut1 = get_arg_val<uint32_t>(27);
                    uint32_t cut2 = get_arg_val<uint32_t>(28);
                    uint32_t nt0 = cut1;
                    uint32_t nt1 = (cut2 == 0xFFFFFFFFu) ? (nt_total - cut1) : (cut2 - cut1);
                    uint32_t nt2 = (cut2 == 0xFFFFFFFFu) ? 0u : (nt_total - cut2);
                    const auto c1_acc = TensorAccessor(c_args, c1_addr, c_tb);
                    const auto c2_acc = TensorAccessor(c_args, c2_addr, c_tb);
                    cb_wait_front(cb_out, c_blk);
                    uint32_t l1_c = get_read_ptr(cb_out);
                    for (uint32_t hi = 0u; hi < cur_m; ++hi) {
                        uint32_t row_m = m0 + hi;
                        for (uint32_t wi = 0u; wi < cur_w; ++wi) {
                            uint32_t col = n_start + n0 + wi;
                            if (col < cut1) {
                                noc_async_write_page(row_m * nt0 + col, c_acc, l1_c);
                            } else if (col < cut2) {
                                noc_async_write_page(row_m * nt1 + (col - cut1), c1_acc, l1_c);
                            } else {
                                noc_async_write_page(row_m * nt2 + (col - cut2), c2_acc, l1_c);
                            }
                            l1_c += c_tb;
                        }
                    }
                    noc_async_writes_flushed();
                    cb_pop_front(cb_out, c_blk);
                }
            }
        }
    }
    noc_async_write_barrier();
    noc_async_atomic_barrier();
}
