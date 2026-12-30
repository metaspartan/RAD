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
    constexpr uint32_t route_page_bytes = static_cast<uint32_t>(sizeof(BhRouteMeta));
    constexpr auto r_args = TensorAccessorArgs<1>();
    const auto r_acc = TensorAccessor(r_args, route_addr, route_page_bytes);
    constexpr auto x_args = TensorAccessorArgs<r_args.next_compile_time_args_offset()>();
    const auto x_acc = TensorAccessor(x_args, x_addr, 2048u);

    constexpr tt::CBIndex cb_in0 = tt::CBIndex::c_0;
    constexpr tt::CBIndex cb_in1 = tt::CBIndex::c_1;
    constexpr tt::CBIndex cb_route = tt::CBIndex::c_2;

    const uint32_t b_tile_bytes = get_tile_size(cb_in1);
    uint32_t l1_route = get_write_ptr(cb_route);

    const uint32_t sender_sem_addr = get_semaphore(sender_sem_id);
    const uint32_t recv_sem_addr = get_semaphore(recv_sem_id);
    const uint32_t valid_sem_addr = get_semaphore(valid_sem_id);
    volatile tt_l1_ptr uint32_t* sender_sem_ptr = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(sender_sem_addr);
    volatile tt_l1_ptr uint32_t* recv_sem_ptr = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(recv_sem_addr);
    const uint64_t sender_sem_noc = get_noc_addr(sender_x, sender_y, sender_sem_addr);
    const uint64_t recv_sem_mcast = get_noc_multicast_addr(mx_start, my_start, mx_end, my_end, recv_sem_addr);

    if constexpr (x_mcast_mode == 2u) {
        noc_semaphore_set(recv_sem_ptr, 0u);
        noc_semaphore_inc(sender_sem_noc, 1u);
        noc_semaphore_wait(recv_sem_ptr, 1u);
    } else {
        uint64_t r_noc0 = r_acc.get_noc_addr(0u);
        noc_async_read(r_noc0, l1_route, BH_ROUTE_GRP_BYTES);
        noc_async_read_barrier();
        if constexpr (x_mcast_mode == 1u) {
            if (n_dests > 0u) {
                noc_semaphore_wait(sender_sem_ptr, n_dests);
                noc_semaphore_set(sender_sem_ptr, 0u);
                uint64_t r_dst = get_noc_multicast_addr(mx_start, my_start, mx_end, my_end, l1_route);
                noc_async_write_multicast(l1_route, r_dst, BH_ROUTE_GRP_BYTES, n_dests);
                noc_semaphore_set_multicast(valid_sem_addr, recv_sem_mcast, n_dests);
                noc_async_writes_flushed();
            }
        }
    }

    const BhRouteMeta* route = reinterpret_cast<const BhRouteMeta*>(l1_route);
    uint32_t n_groups = route->n_exp_groups;
    if (n_groups > BH_MAX_EXP_GROUPS) {
        n_groups = BH_MAX_EXP_GROUPS;
    }

    volatile uint32_t* sp = reinterpret_cast<volatile uint32_t*>(sync_l1_addr);
    uint32_t my_n_groups = 0u;
    for (uint32_t gi = sub_idx; gi < n_groups; gi += n_sub) {
        if (my_n_groups < 192u) {
            sp[64u + my_n_groups] = route->exp_groups[gi].b_cnt;
        }
        ++my_n_groups;
    }

    sp[16] = 0u;
    sp[32] = 0u;
    sp[48] = 0u;
    asm volatile("fence rw, rw" ::: "memory");
    sp[0] = my_n_groups + 1u;
    while (sp[16] == 0u || sp[32] == 0u || sp[48] == 0u) {
        asm volatile("fence" ::: "memory");
    }
    asm volatile("fence rw, rw" ::: "memory");
    sp[0] = 0u;

    if (single_tok != 0u) {
        cb_reserve_back(cb_in0, kt);
        uint32_t l1_a = get_write_ptr(cb_in0);
        if constexpr (x_mcast_mode == 2u) {
            noc_semaphore_set(recv_sem_ptr, 0u);
            noc_semaphore_inc(sender_sem_noc, 1u);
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
                    uint64_t dst_mcast = get_noc_multicast_addr(mx_start, my_start, mx_end, my_end, l1_a);
                    noc_async_write_multicast(l1_a, dst_mcast, kt * 2048u, n_dests);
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
        for (uint32_t gi = sub_idx; gi < n_groups; gi += n_sub) {
            const BhExpGroup& eg = route->exp_groups[gi];
            uint32_t exp_id = eg.exp;
            uint32_t b_start = eg.b_start;
            uint32_t b_cnt = eg.b_cnt;
            uint32_t exp_base = w_gu_addr + exp_id * exp_gu_stride;

            cb_reserve_back(cb_in1, full_b_tiles);
            uint32_t l1_b = get_write_ptr(cb_in1);
            noc_async_read(get_noc_addr_from_bank_id<true>(bank_id, exp_base), l1_b, full_b_bytes);
            noc_async_read_barrier();
            cb_push_back(cb_in1, full_b_tiles);

            for (uint32_t m = 0u; m < b_cnt; ++m) {
                uint32_t bi = b_start + m;
                uint32_t a_base = bi * kt;
                for (uint32_t k0 = 0u; k0 < kt; k0 += block_k) {
                    uint32_t cur_k = (k0 + block_k <= kt) ? block_k : (kt - k0);
                    cb_reserve_back(cb_in0, cur_k);
                    uint32_t l1_a = get_write_ptr(cb_in0);
                    if constexpr (x_mcast_mode == 2u) {
                        noc_semaphore_set(recv_sem_ptr, 0u);
                        noc_semaphore_inc(sender_sem_noc, 1u);
                        noc_semaphore_wait(recv_sem_ptr, 1u);
                    } else {
                        for (uint32_t ki = 0u; ki < cur_k; ++ki) {
                            noc_async_read_page(a_base + k0 + ki, x_acc, l1_a + (ki << 11));
                        }
                        noc_async_read_barrier();
                        if constexpr (x_mcast_mode == 1u) {
                            if (n_dests > 0u) {
                                noc_semaphore_wait(sender_sem_ptr, n_dests);
                                noc_semaphore_set(sender_sem_ptr, 0u);
                                uint64_t dst_mcast = get_noc_multicast_addr(mx_start, my_start, mx_end, my_end, l1_a);
                                noc_async_write_multicast(l1_a, dst_mcast, cur_k * 2048u, n_dests);
                                noc_semaphore_set_multicast(valid_sem_addr, recv_sem_mcast, n_dests);
                                noc_async_writes_flushed();
                            }
                        }
                    }
                    cb_push_back(cb_in0, cur_k);
                }
            }
        }
    }
}
