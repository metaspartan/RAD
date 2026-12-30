#include <cstdint>
#include "api/dataflow/dataflow_api.h"
#include "../bh_qwen4_layout.hpp"

void kernel_main() {
    uint32_t route_addr = get_arg_val<uint32_t>(0);
    uint32_t act_addr = get_arg_val<uint32_t>(1);
    uint32_t w_dn_addr = get_arg_val<uint32_t>(2);
    uint32_t bank_id = get_arg_val<uint32_t>(3);
    uint32_t exp_dn_stride = get_arg_val<uint32_t>(4);
    uint32_t kt = get_arg_val<uint32_t>(5);
    uint32_t block_k = get_arg_val<uint32_t>(6);
    uint32_t sub_idx = get_arg_val<uint32_t>(7);
    uint32_t n_sub = get_arg_val<uint32_t>(8);
    uint32_t sync_l1_addr = get_arg_val<uint32_t>(9);
    uint32_t single_tok = get_arg_val<uint32_t>(10);
    uint32_t ax0 = get_arg_val<uint32_t>(11);
    uint32_t ay0 = get_arg_val<uint32_t>(12);
    uint32_t ax1 = get_arg_val<uint32_t>(13);
    uint32_t ay1 = get_arg_val<uint32_t>(14);
    uint32_t n_dests_a = get_arg_val<uint32_t>(15);
    uint32_t bx0 = get_arg_val<uint32_t>(16);
    uint32_t by0 = get_arg_val<uint32_t>(17);
    uint32_t bx1 = get_arg_val<uint32_t>(18);
    uint32_t by1 = get_arg_val<uint32_t>(19);
    uint32_t n_dests_b = get_arg_val<uint32_t>(20);
    uint32_t sender_x = get_arg_val<uint32_t>(21);
    uint32_t sender_y = get_arg_val<uint32_t>(22);
    uint32_t sender_sem_id = get_arg_val<uint32_t>(23);
    uint32_t recv_sem_id = get_arg_val<uint32_t>(24);
    uint32_t valid_sem_id = get_arg_val<uint32_t>(25);
    (void)block_k;

    constexpr uint32_t preweight = get_compile_time_arg_val(0);
    constexpr uint32_t mcast_role = get_compile_time_arg_val(1);
    constexpr uint32_t route_page_bytes = static_cast<uint32_t>(sizeof(BhRouteMeta));
    constexpr auto r_args = TensorAccessorArgs<2>();
    const auto r_acc = TensorAccessor(r_args, route_addr, route_page_bytes);
    constexpr auto a_args = TensorAccessorArgs<r_args.next_compile_time_args_offset()>();
    const auto a_acc = TensorAccessor(a_args, act_addr, 2048u);

    constexpr tt::CBIndex cb_in0 = tt::CBIndex::c_0;
    constexpr tt::CBIndex cb_in1 = tt::CBIndex::c_1;
    constexpr tt::CBIndex cb_route = tt::CBIndex::c_2;
    constexpr tt::CBIndex cb_wt = tt::CBIndex::c_3;

    const uint32_t b_tile_bytes = get_tile_size(cb_in1);
    uint32_t l1_route = get_write_ptr(cb_route);

    if constexpr (mcast_role == 2u) {
        uint32_t sender_sem_addr = get_semaphore(sender_sem_id);
        uint32_t recv_sem_addr = get_semaphore(recv_sem_id);
        volatile tt_l1_ptr uint32_t* recv_sem_ptr = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(recv_sem_addr);
        uint64_t sender_sem_noc = get_noc_addr(sender_x, sender_y, sender_sem_addr);
        noc_semaphore_set(recv_sem_ptr, 0u);
        noc_semaphore_inc(sender_sem_noc, 1u);
        noc_semaphore_wait(recv_sem_ptr, 1u);
    } else {
        uint64_t r_noc0 = r_acc.get_noc_addr(0u);
        uint32_t need_bytes = BH_ROUTE_GRP_BYTES;
        if constexpr (preweight == 0u) {
            noc_async_read(r_noc0, l1_route, BH_ROUTE_GRP_BYTES);
            noc_async_read_barrier();
        } else {
            noc_async_read(r_noc0, l1_route, BH_ROUTE_FAST_BYTES);
            noc_async_read_barrier();
            const BhRouteMeta* rt0 = reinterpret_cast<const BhRouteMeta*>(l1_route);
            uint32_t nb0 = rt0->n_buckets;
            if (nb0 > BH_MAX_BUCKETS) {
                nb0 = BH_MAX_BUCKETS;
            }
            need_bytes = (BH_ROUTE_GRP_BYTES + nb0 * static_cast<uint32_t>(sizeof(BhBucketMeta)) + 63u) & ~63u;
            if (need_bytes > route_page_bytes) {
                need_bytes = route_page_bytes;
            }
            if (need_bytes > BH_ROUTE_FAST_BYTES) {
                noc_async_read(r_noc0 + BH_ROUTE_FAST_BYTES, l1_route + BH_ROUTE_FAST_BYTES, need_bytes - BH_ROUTE_FAST_BYTES);
                noc_async_read_barrier();
            }
        }
        if constexpr (mcast_role == 1u) {
            uint32_t total_dests = n_dests_a + n_dests_b;
            if (total_dests > 0u) {
                uint32_t sender_sem_addr = get_semaphore(sender_sem_id);
                uint32_t recv_sem_addr = get_semaphore(recv_sem_id);
                uint32_t valid_sem_addr = get_semaphore(valid_sem_id);
                volatile tt_l1_ptr uint32_t* sender_sem_ptr = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(sender_sem_addr);
                noc_semaphore_wait(sender_sem_ptr, total_dests);
                noc_semaphore_set(sender_sem_ptr, 0u);
                if (n_dests_a > 0u) {
                    uint64_t dst_a = get_noc_multicast_addr(ax0, ay0, ax1, ay1, l1_route);
                    uint64_t sem_a = get_noc_multicast_addr(ax0, ay0, ax1, ay1, recv_sem_addr);
                    noc_async_write_multicast(l1_route, dst_a, need_bytes, n_dests_a);
                    noc_semaphore_set_multicast(valid_sem_addr, sem_a, n_dests_a);
                }
                if (n_dests_b > 0u) {
                    uint64_t dst_b = get_noc_multicast_addr(bx0, by0, bx1, by1, l1_route);
                    uint64_t sem_b = get_noc_multicast_addr(bx0, by0, bx1, by1, recv_sem_addr);
                    noc_async_write_multicast(l1_route, dst_b, need_bytes, n_dests_b);
                    noc_semaphore_set_multicast(valid_sem_addr, sem_b, n_dests_b);
                }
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

    if (my_n_groups == 0u || kt == 0u) {
        return;
    }

    const uint32_t full_b_tiles = kt * 8u;
    const uint32_t full_b_bytes = full_b_tiles * b_tile_bytes;
    const uint32_t a_bytes = kt * 2048u;
    const uint32_t sender_sem_addr_a = get_semaphore(sender_sem_id);
    const uint32_t recv_sem_addr_a = get_semaphore(recv_sem_id);
    const uint32_t valid_sem_addr_a = get_semaphore(valid_sem_id);
    volatile tt_l1_ptr uint32_t* sender_sem_ptr_a = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(sender_sem_addr_a);
    volatile tt_l1_ptr uint32_t* recv_sem_ptr_a = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(recv_sem_addr_a);
    const uint64_t sender_sem_noc_a = get_noc_addr(sender_x, sender_y, sender_sem_addr_a);
    const uint64_t recv_sem_mcast_a = get_noc_multicast_addr(ax0, ay0, ax1, ay1, recv_sem_addr_a);

    uint32_t done_g = 0u;
    for (uint32_t gi = sub_idx; gi < n_groups && done_g < 192u; gi += n_sub, ++done_g) {
        const BhExpGroup& eg = route->exp_groups[gi];
        uint32_t exp_id = eg.exp;
        uint32_t b_start = eg.b_start;
        uint32_t b_cnt = eg.b_cnt;
        uint32_t exp_base = w_dn_addr + exp_id * exp_dn_stride;

        cb_reserve_back(cb_in1, full_b_tiles);
        uint32_t l1_b = get_write_ptr(cb_in1);
        noc_async_read(get_noc_addr_from_bank_id<true>(bank_id, exp_base), l1_b, full_b_bytes);

        for (uint32_t m = 0u; m < b_cnt; ++m) {
            uint32_t bi = b_start + m;
            uint32_t a_base = bi * kt;

            cb_reserve_back(cb_in0, kt);
            uint32_t l1_a = get_write_ptr(cb_in0);
            if constexpr (mcast_role == 2u) {
                noc_semaphore_set(recv_sem_ptr_a, 0u);
                noc_semaphore_inc(sender_sem_noc_a, 1u);
                if constexpr (preweight != 0u) {
                    const BhBucketMeta& bm = route->buckets[bi];
                    cb_reserve_back(cb_wt, 1u);
                    uint32_t l1_w = get_write_ptr(cb_wt);
                    uint16_t* wp = reinterpret_cast<uint16_t*>(l1_w);
                    for (uint32_t r = 0u; r < 16u; ++r) {
                        wp[r << 4] = 0u;
                        wp[512u + (r << 4)] = 0u;
                    }
                    uint32_t cnt = bm.cnt;
                    if (cnt > 32u) {
                        cnt = 32u;
                    }
                    if (single_tok != 0u) {
                        for (uint32_t r = 0u; r < cnt; ++r) {
                            wp[bh_tile_elem_off(bm.tok[r] & 31u, 0u)] = bm.wt_bf16[r];
                        }
                    } else {
                        for (uint32_t r = 0u; r < cnt; ++r) {
                            wp[bh_tile_elem_off(r, 0u)] = bm.wt_bf16[r];
                        }
                    }
                    cb_push_back(cb_wt, 1u);
                }
                if (m == 0u) {
                    noc_async_read_barrier();
                    cb_push_back(cb_in1, full_b_tiles);
                }
                noc_semaphore_wait(recv_sem_ptr_a, 1u);
                cb_push_back(cb_in0, kt);
            } else {
                for (uint32_t ki = 0u; ki < kt; ++ki) {
                    noc_async_read_page(a_base + ki, a_acc, l1_a + (ki << 11));
                }

                if constexpr (preweight != 0u) {
                    const BhBucketMeta& bm = route->buckets[bi];
                    cb_reserve_back(cb_wt, 1u);
                    uint32_t l1_w = get_write_ptr(cb_wt);
                    uint16_t* wp = reinterpret_cast<uint16_t*>(l1_w);
                    for (uint32_t r = 0u; r < 16u; ++r) {
                        wp[r << 4] = 0u;
                        wp[512u + (r << 4)] = 0u;
                    }
                    uint32_t cnt = bm.cnt;
                    if (cnt > 32u) {
                        cnt = 32u;
                    }
                    if (single_tok != 0u) {
                        for (uint32_t r = 0u; r < cnt; ++r) {
                            wp[bh_tile_elem_off(bm.tok[r] & 31u, 0u)] = bm.wt_bf16[r];
                        }
                    } else {
                        for (uint32_t r = 0u; r < cnt; ++r) {
                            wp[bh_tile_elem_off(r, 0u)] = bm.wt_bf16[r];
                        }
                    }
                    cb_push_back(cb_wt, 1u);
                }

                noc_async_read_barrier();
                if (m == 0u) {
                    cb_push_back(cb_in1, full_b_tiles);
                }
                if constexpr (mcast_role == 1u) {
                    if (n_dests_a > 0u) {
                        noc_semaphore_wait(sender_sem_ptr_a, n_dests_a);
                        noc_semaphore_set(sender_sem_ptr_a, 0u);
                        uint64_t dst_a = get_noc_multicast_addr(ax0, ay0, ax1, ay1, l1_a);
                        noc_async_write_multicast(l1_a, dst_a, a_bytes, n_dests_a);
                        noc_semaphore_set_multicast(valid_sem_addr_a, recv_sem_mcast_a, n_dests_a);
                        noc_async_writes_flushed();
                    }
                }
                cb_push_back(cb_in0, kt);
            }
        }
    }
}
