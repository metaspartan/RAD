#include <cstdint>
#include "api/dataflow/dataflow_api.h"

namespace {

FORCE_INLINE void l1_fence_r(uint32_t addr) {
    const uint32_t v = *reinterpret_cast<const volatile uint32_t*>(addr);
    asm volatile("addi zero, %0, 0" :: "r"(v) : "memory");
}

FORCE_INLINE void read_bf16_32_to_8(uint64_t src_noc, uint32_t dst_512) {
    noc_async_read_one_packet(src_noc, dst_512, 256u);
    noc_async_read_one_packet(src_noc + 512u, dst_512 + 256u, 256u);
}

template <uint32_t A_MCAST>
static inline void run_reader_router_fused_dec8() {
    uint32_t a_addr = get_arg_val<uint32_t>(0);
    uint32_t b_addr = get_arg_val<uint32_t>(1);
    uint32_t bank_id = get_arg_val<uint32_t>(2);
    uint32_t b_bank_off = get_arg_val<uint32_t>(3);
    uint32_t kt = get_arg_val<uint32_t>(4);
    uint32_t n_tiles = get_arg_val<uint32_t>(5);
    uint32_t sub_w = get_arg_val<uint32_t>(6);
    uint32_t block_k = get_arg_val<uint32_t>(7);
    uint32_t core_idx = get_arg_val<uint32_t>(8);

    if (n_tiles == 0u || kt == 0u) {
        return;
    }

    uint32_t mx0 = 0u, my0 = 0u, mx1 = 0u, my1 = 0u, n_dests = 0u;
    uint32_t sender_x = 0u, sender_y = 0u;
    uint32_t sender_sem_id = 0u, recv_sem_id = 0u, valid_sem_id = 0u;
    if constexpr (A_MCAST != 0u) {
        mx0 = get_arg_val<uint32_t>(9);
        my0 = get_arg_val<uint32_t>(10);
        mx1 = get_arg_val<uint32_t>(11);
        my1 = get_arg_val<uint32_t>(12);
        n_dests = get_arg_val<uint32_t>(13);
        sender_x = get_arg_val<uint32_t>(14);
        sender_y = get_arg_val<uint32_t>(15);
        sender_sem_id = get_arg_val<uint32_t>(16);
        recv_sem_id = get_arg_val<uint32_t>(17);
        valid_sem_id = get_arg_val<uint32_t>(18);
    }

    constexpr auto a_args = TensorAccessorArgs<1>();
    const auto a_acc = TensorAccessor(a_args, a_addr, 2048u);

    constexpr tt::CBIndex cb_in0 = tt::CBIndex::c_0;
    constexpr tt::CBIndex cb_in1 = tt::CBIndex::c_1;

    const uint32_t b_tile_bytes = get_tile_size(cb_in1);
    const uint32_t slot_tiles = block_k * sub_w;
    const uint32_t slot_bytes = slot_tiles * b_tile_bytes;

    cb_reserve_back(cb_in0, kt);
    const uint32_t l1_a_base = get_write_ptr(cb_in0);
    if constexpr (A_MCAST == 2u) {
        const uint32_t sender_sem_addr = get_semaphore(sender_sem_id);
        const uint32_t recv_sem_addr = get_semaphore(recv_sem_id);
        volatile tt_l1_ptr uint32_t* recv_sem_ptr = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(recv_sem_addr);
        noc_semaphore_set(recv_sem_ptr, 0u);
        l1_fence_r(recv_sem_addr);
        noc_semaphore_inc(get_noc_addr(sender_x, sender_y, sender_sem_addr), 1u);
        noc_async_atomic_barrier();
        noc_semaphore_wait(recv_sem_ptr, 1u);
        noc_semaphore_set(recv_sem_ptr, 0u);
        l1_fence_r(recv_sem_addr);
    } else {
        const uint32_t rot = (core_idx * 7u) % kt;
        for (uint32_t i = 0u; i < kt; ++i) {
            uint32_t ki = i + rot;
            if (ki >= kt) {
                ki -= kt;
            }
            read_bf16_32_to_8(a_acc.get_noc_addr(ki), l1_a_base + (ki << 9));
        }
        noc_async_read_barrier();
        if constexpr (A_MCAST == 1u) {
            if (n_dests > 0u) {
                const uint32_t sender_sem_addr = get_semaphore(sender_sem_id);
                const uint32_t recv_sem_addr = get_semaphore(recv_sem_id);
                const uint32_t valid_sem_addr = get_semaphore(valid_sem_id);
                volatile tt_l1_ptr uint32_t* sender_sem_ptr = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(sender_sem_addr);
                noc_semaphore_wait(sender_sem_ptr, n_dests);
                noc_semaphore_set(sender_sem_ptr, 0u);
                l1_fence_r(sender_sem_addr);
                noc_async_write_multicast(
                    l1_a_base,
                    get_noc_multicast_addr(mx0, my0, mx1, my1, l1_a_base),
                    kt << 9,
                    n_dests);
                noc_async_write_barrier();
                noc_semaphore_set_multicast(
                    valid_sem_addr,
                    get_noc_multicast_addr(mx0, my0, mx1, my1, recv_sem_addr),
                    n_dests);
                noc_async_write_barrier();
            }
        }
    }
    cb_push_back(cb_in0, kt);

    const uint32_t w_base = get_write_ptr(cb_in1);
    uint32_t boff = b_bank_off;
    uint32_t started = 0u;
    uint32_t handed = 0u;
    uint32_t slot = 0u;

    for (uint32_t ni = 0u; ni < n_tiles; ni += sub_w) {
        uint32_t cur_w = (ni + sub_w <= n_tiles) ? sub_w : (n_tiles - ni);
        for (uint32_t k0 = 0u; k0 < kt; k0 += block_k) {
            uint32_t cur_k = (k0 + block_k <= kt) ? block_k : (kt - k0);
            while ((started - handed) >= 2u ||
                   !cb_pages_reservable_at_back(cb_in1, (started - handed + 1u) * slot_tiles)) {
                if (handed < started && noc_cmd_buf_ready(noc_index, read_cmd_buf) &&
                    ncrisc_noc_read_with_transaction_id_flushed(noc_index, 1u + (handed & 1u))) {
                    cb_push_back(cb_in1, slot_tiles);
                    ++handed;
                }
            }
            while (!noc_cmd_buf_ready(noc_index, read_cmd_buf)) {
            }
            uint32_t dst = w_base + slot * slot_bytes;
            uint32_t bytes = cur_k * cur_w * b_tile_bytes;
            uint64_t b_noc = get_noc_addr_from_bank_id<true>(bank_id, b_addr + boff);
            noc_async_read_set_trid(1u + (started & 1u));
            noc_async_read(b_noc, dst, bytes);
            boff += bytes;
            slot ^= 1u;
            ++started;
        }
    }

    while (handed < started) {
        if (noc_cmd_buf_ready(noc_index, read_cmd_buf) &&
            ncrisc_noc_read_with_transaction_id_flushed(noc_index, 1u + (handed & 1u))) {
            cb_push_back(cb_in1, slot_tiles);
            ++handed;
        }
    }
    noc_async_read_barrier();
    while (!noc_cmd_buf_ready(noc_index, read_cmd_buf)) {
    }
    noc_async_read_set_trid(0u);
    noc_async_write_barrier();
    noc_async_atomic_barrier();
}

}

void kernel_main() {
    constexpr uint32_t a_mcast = get_compile_time_arg_val(0);
    run_reader_router_fused_dec8<a_mcast>();
}
