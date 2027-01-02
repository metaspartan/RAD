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
    uint32_t b_addr = get_arg_val<uint32_t>(1);
    uint32_t bank_id = get_arg_val<uint32_t>(2);
    uint32_t kt = get_arg_val<uint32_t>(3);
    uint32_t block_k = get_arg_val<uint32_t>(4);
    uint32_t mx0 = get_arg_val<uint32_t>(5);
    uint32_t my0 = get_arg_val<uint32_t>(6);
    uint32_t mx1 = get_arg_val<uint32_t>(7);
    uint32_t my1 = get_arg_val<uint32_t>(8);
    uint32_t n_dests = get_arg_val<uint32_t>(9);
    uint32_t sender_x = get_arg_val<uint32_t>(10);
    uint32_t sender_y = get_arg_val<uint32_t>(11);
    uint32_t sender_sem_id = get_arg_val<uint32_t>(12);
    uint32_t recv_sem_id = get_arg_val<uint32_t>(13);
    uint32_t valid_sem_id = get_arg_val<uint32_t>(14);
    uint32_t b_bank_off = get_arg_val<uint32_t>(15);
    uint32_t n_pairs = get_arg_val<uint32_t>(16);

    constexpr uint32_t a_mcast = get_compile_time_arg_val(0);
    constexpr uint32_t pf_mode = get_compile_time_arg_val(1);
    constexpr auto a_args = TensorAccessorArgs<2>();
    constexpr tt::CBIndex cb_in0 = tt::CBIndex::c_0;
    constexpr tt::CBIndex cb_in1 = tt::CBIndex::c_1;

    if (kt == 0u) {
        return;
    }

    const uint32_t a_tile_bytes = get_tile_size(cb_in0);
    const auto a_acc = TensorAccessor(a_args, a_addr, a_tile_bytes);
    const uint32_t b_tile_bytes = get_tile_size(cb_in1);
    const uint32_t sender_sem_addr = get_semaphore(sender_sem_id);
    const uint32_t recv_sem_addr = get_semaphore(recv_sem_id);
    const uint32_t valid_sem_addr = get_semaphore(valid_sem_id);
    volatile tt_l1_ptr uint32_t* sender_sem_ptr = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(sender_sem_addr);
    volatile tt_l1_ptr uint32_t* recv_sem_ptr = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(recv_sem_addr);
    const uint64_t sender_sem_noc = get_noc_addr(sender_x, sender_y, sender_sem_addr);
    const uint64_t recv_sem_mcast = get_noc_multicast_addr(mx0, my0, mx1, my1, recv_sem_addr);

    if constexpr (pf_mode != 0u) {
        uint32_t m_start = get_arg_val<uint32_t>(17);
        uint32_t m_cnt = get_arg_val<uint32_t>(18);
        if (m_cnt == 0u) {
            return;
        }
        uint32_t b_full = kt * 4u;
        cb_reserve_back(cb_in1, b_full);
        noc_async_read(get_noc_addr_from_bank_id<true>(bank_id, b_addr + b_bank_off), get_write_ptr(cb_in1), b_full * b_tile_bytes);
        noc_async_read_barrier();
        cb_push_back(cb_in1, b_full);

        uint32_t m_end = m_start + m_cnt;
        for (uint32_t m = m_start; m < m_end; ++m) {
            uint32_t a_row = m * kt;
            for (uint32_t k0 = 0u; k0 < kt; k0 += block_k) {
                uint32_t cur_k = (k0 + block_k <= kt) ? block_k : (kt - k0);
                cb_reserve_back(cb_in0, cur_k);
                uint32_t l1_a = get_write_ptr(cb_in0);
                if constexpr (a_mcast == 2u) {
                    noc_semaphore_set(recv_sem_ptr, 0u);
                    { const uint32_t _sf = *(recv_sem_ptr); asm volatile("addi zero, %0, 0" :: "r"(_sf) : "memory"); }
                    noc_semaphore_inc(sender_sem_noc, 1u);
                    noc_semaphore_wait(recv_sem_ptr, 1u);
                } else {
                    for (uint32_t ki = 0u; ki < cur_k; ++ki) {
                        noc_async_read_page(a_row + k0 + ki, a_acc, l1_a + ki * a_tile_bytes);
                    }
                    noc_async_read_barrier();
                    if constexpr (a_mcast == 1u) {
                        if (n_dests > 0u) {
                            noc_semaphore_wait(sender_sem_ptr, n_dests);
                            noc_semaphore_set(sender_sem_ptr, 0u);
                            { const uint32_t _sf = *(sender_sem_ptr); asm volatile("addi zero, %0, 0" :: "r"(_sf) : "memory"); }
                            bh_mcast_write(l1_a, get_noc_multicast_addr(mx0, my0, mx1, my1, l1_a), cur_k * a_tile_bytes, n_dests);
                            noc_async_write_barrier();
                            bh_mcast_flag(valid_sem_addr, recv_sem_mcast, n_dests);
                            noc_async_writes_flushed();
                        }
                    }
                }
                cb_push_back(cb_in0, cur_k);
            }
        }
        return;
    }

    cb_reserve_back(cb_in0, kt);
    uint32_t l1_a = get_write_ptr(cb_in0);
    if constexpr (a_mcast == 2u) {
        noc_semaphore_set(recv_sem_ptr, 0u);
        { const uint32_t _sf = *(recv_sem_ptr); asm volatile("addi zero, %0, 0" :: "r"(_sf) : "memory"); }
        noc_semaphore_inc(sender_sem_noc, 1u);
        noc_semaphore_wait(recv_sem_ptr, 1u);
    } else {
        for (uint32_t ki = 0u; ki < kt; ++ki) {
            noc_async_read_page(ki, a_acc, l1_a + ki * a_tile_bytes);
        }
        noc_async_read_barrier();
        if constexpr (a_mcast == 1u) {
            if (n_dests > 0u) {
                noc_semaphore_wait(sender_sem_ptr, n_dests);
                noc_semaphore_set(sender_sem_ptr, 0u);
                { const uint32_t _sf = *(sender_sem_ptr); asm volatile("addi zero, %0, 0" :: "r"(_sf) : "memory"); }
                bh_mcast_write(l1_a, get_noc_multicast_addr(mx0, my0, mx1, my1, l1_a), kt * a_tile_bytes, n_dests);
                noc_async_write_barrier();
                bh_mcast_flag(valid_sem_addr, recv_sem_mcast, n_dests);
                noc_async_writes_flushed();
            }
        }
    }
    cb_push_back(cb_in0, kt);

    uint32_t prev_b_cnt = 0u;
    uint32_t boff = b_bank_off;
    for (uint32_t pi = 0u; pi < n_pairs; ++pi) {
        for (uint32_t k0 = 0u; k0 < kt; k0 += block_k) {
            uint32_t cur_k = (k0 + block_k <= kt) ? block_k : (kt - k0);
            uint32_t b_cnt = cur_k * 4u;
            uint32_t bytes = b_cnt * b_tile_bytes;
            if (prev_b_cnt != 0u) {
                noc_async_read_barrier();
                cb_push_back(cb_in1, prev_b_cnt);
            }
            cb_reserve_back(cb_in1, b_cnt);
            uint32_t l1_b = get_write_ptr(cb_in1);
            noc_async_read(get_noc_addr_from_bank_id<true>(bank_id, b_addr + boff), l1_b, bytes);
            boff += bytes;
            prev_b_cnt = b_cnt;
        }
    }
    if (prev_b_cnt != 0u) {
        noc_async_read_barrier();
        cb_push_back(cb_in1, prev_b_cnt);
    }
}
