#include <cstdint>
#include "dataflow_api.h"

void kernel_main() {
    constexpr uint32_t is_mcast_sender = get_compile_time_arg_val(0);
    constexpr uint32_t read_tap_ring = get_compile_time_arg_val(1);
    constexpr uint32_t tap_ring_mask = get_compile_time_arg_val(2);

    uint32_t act_l1_addr = get_arg_val<uint32_t>(0);
    uint32_t weight_l1_addr = get_arg_val<uint32_t>(1);
    uint32_t num_m_tiles = get_arg_val<uint32_t>(2);
    uint32_t num_k_tiles = get_arg_val<uint32_t>(3);
    uint32_t num_n_shard_tiles = get_arg_val<uint32_t>(4);
    uint32_t mcast_start_x = get_arg_val<uint32_t>(5);
    uint32_t mcast_start_y = get_arg_val<uint32_t>(6);
    uint32_t mcast_end_x = get_arg_val<uint32_t>(7);
    uint32_t mcast_end_y = get_arg_val<uint32_t>(8);
    uint32_t mcast_num_dests = get_arg_val<uint32_t>(9);
    uint32_t mcast_sender_sem_id = get_arg_val<uint32_t>(10);
    uint32_t mcast_recv_sem_id = get_arg_val<uint32_t>(11);
    uint32_t tap_ring_k_l1_addr = get_arg_val<uint32_t>(12);
    uint32_t tap_ring_v_l1_addr = get_arg_val<uint32_t>(13);
    uint32_t tap_ring_head = get_arg_val<uint32_t>(14);
    uint32_t tap_ring_len = get_arg_val<uint32_t>(15);
    uint32_t tap_d_tiles = get_arg_val<uint32_t>(16);

    constexpr uint32_t cb_act = tt::CBIndex::c_0;
    constexpr uint32_t cb_weight_l1 = tt::CBIndex::c_1;
    constexpr uint32_t cb_ring_k = tt::CBIndex::c_2;
    constexpr uint32_t cb_ring_v = tt::CBIndex::c_3;

    const uint32_t act_tile_bytes = get_tile_size(cb_act);
    const uint32_t weight_tile_bytes = get_tile_size(cb_weight_l1);
    const uint32_t recv_sem_addr = get_semaphore(mcast_recv_sem_id);
    const uint32_t sender_sem_addr = get_semaphore(mcast_sender_sem_id);
    volatile tt_l1_ptr uint32_t* recv_sem_ptr = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(recv_sem_addr);
    volatile tt_l1_ptr uint32_t* sender_sem_ptr = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(sender_sem_addr);

    if constexpr (is_mcast_sender != 0) {
        uint64_t mcast_sem_noc = get_noc_multicast_addr(
            mcast_start_x, mcast_start_y, mcast_end_x, mcast_end_y, recv_sem_addr
        );
        for (uint32_t m = 0; m < num_m_tiles; ++m) {
            for (uint32_t k = 0; k < num_k_tiles; ++k) {
                uint32_t tile_idx = m * num_k_tiles + k;
                cb_reserve_back(cb_act, 1);
                uint32_t dst_l1 = get_write_ptr(cb_act);
                uint32_t src_l1 = act_l1_addr + tile_idx * act_tile_bytes;
                if (src_l1 != dst_l1) {
                    noc_async_read(get_noc_addr(src_l1), dst_l1, act_tile_bytes);
                    noc_async_read_barrier();
                }
                if (mcast_num_dests > 0) {
                    noc_semaphore_wait(sender_sem_ptr, mcast_num_dests);
                    noc_semaphore_set(sender_sem_ptr, 0);
                    uint64_t mcast_data_noc = get_noc_multicast_addr(
                        mcast_start_x, mcast_start_y, mcast_end_x, mcast_end_y, dst_l1
                    );
                    noc_async_write_multicast(dst_l1, mcast_data_noc, act_tile_bytes, mcast_num_dests);
                    noc_semaphore_set(recv_sem_ptr, 1);
                    noc_semaphore_set_multicast(recv_sem_addr, mcast_sem_noc, mcast_num_dests);
                    noc_async_write_barrier();
                }
                cb_push_back(cb_act, 1);
            }
        }
    } else {
        uint64_t sender_ack_noc = get_noc_addr(mcast_start_x, mcast_start_y, sender_sem_addr);
        for (uint32_t m = 0; m < num_m_tiles; ++m) {
            for (uint32_t k = 0; k < num_k_tiles; ++k) {
                cb_reserve_back(cb_act, 1);
                noc_semaphore_set(recv_sem_ptr, 0);
                noc_semaphore_inc(sender_ack_noc, 1);
                noc_semaphore_wait(recv_sem_ptr, 1);
                cb_push_back(cb_act, 1);
            }
        }
    }

    uint32_t total_w_tiles = num_k_tiles * num_n_shard_tiles;
    for (uint32_t wt = 0; wt < total_w_tiles; ++wt) {
        cb_reserve_back(cb_weight_l1, 1);
        uint32_t dst_l1 = get_write_ptr(cb_weight_l1);
        uint32_t src_l1 = weight_l1_addr + wt * weight_tile_bytes;
        if (src_l1 != dst_l1) {
            noc_async_read(get_noc_addr(src_l1), dst_l1, weight_tile_bytes);
            noc_async_read_barrier();
        }
        cb_push_back(cb_weight_l1, 1);
    }

    if constexpr (read_tap_ring != 0) {
        const uint32_t ring_tile_bytes = get_tile_size(cb_ring_k);
        const uint32_t ring_tiles_len = (tap_ring_len + 31u) >> 5;
        for (uint32_t rt = 0; rt < ring_tiles_len; ++rt) {
            uint32_t ring_slot = ((tap_ring_head + rt) & tap_ring_mask);
            for (uint32_t dt = 0; dt < tap_d_tiles; ++dt) {
                uint32_t off = (ring_slot * tap_d_tiles + dt) * ring_tile_bytes;
                cb_reserve_back(cb_ring_k, 1);
                cb_reserve_back(cb_ring_v, 1);
                noc_async_read(get_noc_addr(tap_ring_k_l1_addr + off), get_write_ptr(cb_ring_k), ring_tile_bytes);
                noc_async_read(get_noc_addr(tap_ring_v_l1_addr + off), get_write_ptr(cb_ring_v), ring_tile_bytes);
                noc_async_read_barrier();
                cb_push_back(cb_ring_k, 1);
                cb_push_back(cb_ring_v, 1);
            }
        }
    }
}
