#include <cstdint>
#include "api/dataflow/dataflow_api.h"

namespace {

FORCE_INLINE void l1_fence_r(uint32_t addr) {
    const uint32_t v = *reinterpret_cast<const volatile uint32_t*>(addr);
    asm volatile("addi zero, %0, 0" :: "r"(v) : "memory");
}

FORCE_INLINE void bh_mcast_write_r(uint32_t src, uint64_t dst, uint32_t bytes, uint32_t dests) {
    ncrisc_noc_fast_write_any_len<noc_mode>(
        noc_index, write_cmd_buf, src, dst, bytes,
        NOC_MULTICAST_WRITE_VC, true, false, dests, false
    );
}

FORCE_INLINE void bh_mcast_flag_r(uint32_t src, uint64_t dst, uint32_t dests) {
    ncrisc_noc_fast_write_any_len<noc_mode>(
        noc_index, write_reg_cmd_buf, src, dst, 4u,
        NOC_MULTICAST_WRITE_VC, true, false, dests, false
    );
}

template <uint32_t A_MCAST, typename AAcc>
static inline void run_mm_bank_dual_reader(
    const AAcc& a_acc,
    uint32_t b_addr,
    uint32_t bank_id,
    uint32_t b_bank_off,
    uint32_t kt,
    uint32_t n_tiles,
    uint32_t sub_w,
    uint32_t block_k,
    uint32_t mx0,
    uint32_t my0,
    uint32_t mx1,
    uint32_t my1,
    uint32_t n_dests,
    uint32_t sender_x,
    uint32_t sender_y,
    uint32_t sender_sem_id,
    uint32_t recv_sem_id,
    uint32_t valid_sem_id) {
    constexpr uint32_t cb_in0 = tt::CBIndex::c_0;
    constexpr uint32_t cb_w0 = tt::CBIndex::c_1;

    if (n_tiles == 0u || kt == 0u) {
        return;
    }

    uint32_t sender_sem_addr = 0u;
    uint32_t recv_sem_addr = 0u;
    uint32_t valid_sem_addr = 0u;
    volatile tt_l1_ptr uint32_t* sender_sem_ptr = nullptr;
    volatile tt_l1_ptr uint32_t* recv_sem_ptr = nullptr;
    uint64_t sender_sem_noc = 0ULL;
    uint64_t recv_sem_mcast = 0ULL;
    if constexpr (A_MCAST != 0u) {
        sender_sem_addr = get_semaphore(sender_sem_id);
        recv_sem_addr = get_semaphore(recv_sem_id);
        valid_sem_addr = get_semaphore(valid_sem_id);
        sender_sem_ptr = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(sender_sem_addr);
        recv_sem_ptr = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(recv_sem_addr);
        sender_sem_noc = get_noc_addr(sender_x, sender_y, sender_sem_addr);
        recv_sem_mcast = get_noc_multicast_addr(mx0, my0, mx1, my1, recv_sem_addr);
    }

    cb_reserve_back(cb_in0, kt);
    uint32_t l1_a_base = get_write_ptr(cb_in0);
    if constexpr (A_MCAST == 2u) {
        noc_semaphore_set(recv_sem_ptr, 0u);
        l1_fence_r(recv_sem_addr);
        noc_semaphore_inc(sender_sem_noc, 1u);
        noc_async_atomic_barrier();
        noc_semaphore_wait(recv_sem_ptr, 1u);
        noc_semaphore_set(recv_sem_ptr, 0u);
        l1_fence_r(recv_sem_addr);
    } else {
        uint32_t l1_a = l1_a_base;
        for (uint32_t ki = 0u; ki < kt; ++ki) {
            noc_async_read_page(ki, a_acc, l1_a);
            l1_a += 2048u;
        }
        noc_async_read_barrier();
        if constexpr (A_MCAST == 1u) {
            if (n_dests > 0u) {
                noc_semaphore_wait(sender_sem_ptr, n_dests);
                noc_semaphore_set(sender_sem_ptr, 0u);
                l1_fence_r(sender_sem_addr);
                bh_mcast_write_r(
                    l1_a_base,
                    get_noc_multicast_addr(mx0, my0, mx1, my1, l1_a_base),
                    kt << 11,
                    n_dests);
                noc_async_write_barrier();
                bh_mcast_flag_r(valid_sem_addr, recv_sem_mcast, n_dests);
                noc_async_writes_flushed();
            }
        }
    }
    cb_push_back(cb_in0, kt);

    const uint32_t b_tile_bytes = get_tile_size(cb_w0);
    const uint32_t half_slot_tiles = (block_k >> 1) * sub_w;
    uint32_t boff = b_bank_off;
    bool prev_pending = false;

    for (uint32_t ni = 0u; ni < n_tiles; ni += sub_w) {
        uint32_t cur_w = (ni + sub_w <= n_tiles) ? sub_w : (n_tiles - ni);
        for (uint32_t k0 = 0u; k0 < kt; k0 += block_k) {
            uint32_t cur_k = (k0 + block_k <= kt) ? block_k : (kt - k0);
            uint32_t half_k = cur_k >> 1;
            uint32_t half_bytes = half_k * cur_w * b_tile_bytes;
            if (prev_pending) {
                noc_async_read_barrier();
                cb_push_back(cb_w0, half_slot_tiles);
            }
            cb_reserve_back(cb_w0, half_slot_tiles);
            uint32_t l1_b = get_write_ptr(cb_w0);
            uint64_t b_noc = get_noc_addr_from_bank_id<true>(bank_id, b_addr + boff);
            noc_async_read(b_noc, l1_b, half_bytes);
            boff += (half_bytes << 1);
            prev_pending = true;
        }
    }
    if (prev_pending) {
        noc_async_read_barrier();
        cb_push_back(cb_w0, half_slot_tiles);
    }

    noc_async_read_barrier();
    noc_async_write_barrier();
    noc_async_atomic_barrier();
}

}

void kernel_main() {
    uint32_t a_addr = get_arg_val<uint32_t>(0);
    uint32_t b_addr = get_arg_val<uint32_t>(1);
    uint32_t bank_id = get_arg_val<uint32_t>(2);
    uint32_t b_bank_off = get_arg_val<uint32_t>(3);
    uint32_t kt = get_arg_val<uint32_t>(4);
    uint32_t n_tiles = get_arg_val<uint32_t>(5);
    uint32_t sub_w = get_arg_val<uint32_t>(6);
    uint32_t block_k = get_arg_val<uint32_t>(7);

    constexpr uint32_t a_mcast = get_compile_time_arg_val(0);
    constexpr auto a_args = TensorAccessorArgs<1u>();
    const auto a_acc = TensorAccessor(a_args, a_addr, 2048u);

    uint32_t mx0 = 0u, my0 = 0u, mx1 = 0u, my1 = 0u, n_dests = 0u;
    uint32_t sender_x = 0u, sender_y = 0u, sender_sem_id = 0u, recv_sem_id = 0u, valid_sem_id = 0u;
    if constexpr (a_mcast != 0u) {
        mx0 = get_arg_val<uint32_t>(8);
        my0 = get_arg_val<uint32_t>(9);
        mx1 = get_arg_val<uint32_t>(10);
        my1 = get_arg_val<uint32_t>(11);
        n_dests = get_arg_val<uint32_t>(12);
        sender_x = get_arg_val<uint32_t>(13);
        sender_y = get_arg_val<uint32_t>(14);
        sender_sem_id = get_arg_val<uint32_t>(15);
        recv_sem_id = get_arg_val<uint32_t>(16);
        valid_sem_id = get_arg_val<uint32_t>(17);
    }

    run_mm_bank_dual_reader<a_mcast>(
        a_acc,
        b_addr,
        bank_id,
        b_bank_off,
        kt,
        n_tiles,
        sub_w,
        block_k,
        mx0,
        my0,
        mx1,
        my1,
        n_dests,
        sender_x,
        sender_y,
        sender_sem_id,
        recv_sem_id,
        valid_sem_id);
}
