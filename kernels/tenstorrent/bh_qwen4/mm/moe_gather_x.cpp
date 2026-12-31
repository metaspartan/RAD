#include <cstdint>
#include "api/dataflow/dataflow_api.h"
#include "../bh_qwen4_layout.hpp"

static inline void gather_bucket_tile(
    const BhBucketMeta& bm,
    uint32_t l1_xcache,
    uint32_t mt,
    uint32_t dst_addr
) {
    uint32_t cnt = bm.cnt;
    if (cnt > 32u) {
        cnt = 32u;
    }
    uint32_t* dst_tile = reinterpret_cast<uint32_t*>(dst_addr);
    for (uint32_t r = 0u; r < cnt; ++r) {
        uint32_t tok = bm.tok[r];
        uint32_t tm = tok >> 5;
        if (tm >= mt) {
            tm = mt - 1u;
        }
        uint32_t tr = tok & 31u;
        const uint32_t* src_tile = reinterpret_cast<const uint32_t*>(l1_xcache + (tm << 11));
        uint32_t s0 = ((tr >> 4) << 8) + ((tr & 15u) << 3);
        uint32_t s1 = s0 + 128u;
        uint32_t d0 = ((r >> 4) << 8) + ((r & 15u) << 3);
        uint32_t d1 = d0 + 128u;
        uint32_t a0 = src_tile[s0 + 0u];
        uint32_t a1 = src_tile[s0 + 1u];
        uint32_t a2 = src_tile[s0 + 2u];
        uint32_t a3 = src_tile[s0 + 3u];
        uint32_t a4 = src_tile[s0 + 4u];
        uint32_t a5 = src_tile[s0 + 5u];
        uint32_t a6 = src_tile[s0 + 6u];
        uint32_t a7 = src_tile[s0 + 7u];
        dst_tile[d0 + 0u] = a0;
        dst_tile[d0 + 1u] = a1;
        dst_tile[d0 + 2u] = a2;
        dst_tile[d0 + 3u] = a3;
        dst_tile[d0 + 4u] = a4;
        dst_tile[d0 + 5u] = a5;
        dst_tile[d0 + 6u] = a6;
        dst_tile[d0 + 7u] = a7;
        uint32_t b0 = src_tile[s1 + 0u];
        uint32_t b1 = src_tile[s1 + 1u];
        uint32_t b2 = src_tile[s1 + 2u];
        uint32_t b3 = src_tile[s1 + 3u];
        uint32_t b4 = src_tile[s1 + 4u];
        uint32_t b5 = src_tile[s1 + 5u];
        uint32_t b6 = src_tile[s1 + 6u];
        uint32_t b7 = src_tile[s1 + 7u];
        dst_tile[d1 + 0u] = b0;
        dst_tile[d1 + 1u] = b1;
        dst_tile[d1 + 2u] = b2;
        dst_tile[d1 + 3u] = b3;
        dst_tile[d1 + 4u] = b4;
        dst_tile[d1 + 5u] = b5;
        dst_tile[d1 + 6u] = b6;
        dst_tile[d1 + 7u] = b7;
    }
}

template <uint32_t ROLE>
static inline void run_moe_gather_x() {
    constexpr tt::CBIndex cb_route = tt::CBIndex::c_0;
    constexpr tt::CBIndex cb_xcache = tt::CBIndex::c_1;
    constexpr tt::CBIndex cb_out = tt::CBIndex::c_2;
    constexpr tt::CBIndex cb_sync = tt::CBIndex::c_3;
    constexpr tt::CBIndex cb_out2 = tt::CBIndex::c_4;
    constexpr tt::CBIndex cb_done = tt::CBIndex::c_5;

    if constexpr (ROLE == 3u) {
        uint32_t out_addr = get_arg_val<uint32_t>(0);
        uint32_t start_k = get_arg_val<uint32_t>(1);
        uint32_t num_k = get_arg_val<uint32_t>(2);
        uint32_t kt = get_arg_val<uint32_t>(3);
        uint32_t mt = get_arg_val<uint32_t>(4);
        uint32_t sub_b = get_arg_val<uint32_t>(5);
        uint32_t n_sub_b = get_arg_val<uint32_t>(6);
        uint32_t k_stride = get_arg_val<uint32_t>(7);
        constexpr auto o_args = TensorAccessorArgs<(ROLE - 3u) + 1u>();
        const auto o_acc = TensorAccessor(o_args, out_addr, 2048u);

        uint32_t l1_route = get_write_ptr(cb_route);
        uint32_t l1_xcache = get_write_ptr(cb_xcache);
        uint32_t l1_out_base = get_write_ptr(cb_out2);

        if (num_k == 0u || mt == 0u || n_sub_b == 0u) {
            return;
        }
        uint32_t slot = 0u;
        uint32_t step_b = n_sub_b << 1;
        for (uint32_t ki = 0u; ki < num_k; ++ki) {
            uint32_t k = start_k + ki * k_stride;
            cb_wait_front(cb_sync, 1u);
            invalidate_l1_cache();
            const BhRouteMeta* route = reinterpret_cast<const BhRouteMeta*>(l1_route);
            uint32_t n_buckets = route->n_buckets;
            if (n_buckets > BH_MAX_BUCKETS) {
                n_buckets = BH_MAX_BUCKETS;
            }
            for (uint32_t bi = sub_b + n_sub_b; bi < n_buckets; bi += step_b) {
                if (slot == 8u) {
                    noc_async_writes_flushed();
                    slot = 0u;
                }
                uint32_t dst_addr = l1_out_base + (slot << 11);
                gather_bucket_tile(route->buckets[bi], l1_xcache, mt, dst_addr);
                noc_async_write_page(bi * kt + k, o_acc, dst_addr);
                ++slot;
            }
            cb_pop_front(cb_sync, 1u);
            cb_reserve_back(cb_done, 1u);
            cb_push_back(cb_done, 1u);
        }
        noc_async_write_barrier();
    } else {
        uint32_t route_addr = get_arg_val<uint32_t>(0);
        uint32_t x_addr = get_arg_val<uint32_t>(1);
        uint32_t out_addr = get_arg_val<uint32_t>(2);
        uint32_t start_k = get_arg_val<uint32_t>(3);
        uint32_t num_k = get_arg_val<uint32_t>(4);
        uint32_t kt = get_arg_val<uint32_t>(5);
        uint32_t mt = get_arg_val<uint32_t>(6);
        uint32_t sub_b = get_arg_val<uint32_t>(7);
        uint32_t n_sub_b = get_arg_val<uint32_t>(8);
        uint32_t ax0 = get_arg_val<uint32_t>(9);
        uint32_t ay0 = get_arg_val<uint32_t>(10);
        uint32_t ax1 = get_arg_val<uint32_t>(11);
        uint32_t ay1 = get_arg_val<uint32_t>(12);
        uint32_t n_dests_a = get_arg_val<uint32_t>(13);
        uint32_t bx0 = get_arg_val<uint32_t>(14);
        uint32_t by0 = get_arg_val<uint32_t>(15);
        uint32_t bx1 = get_arg_val<uint32_t>(16);
        uint32_t by1 = get_arg_val<uint32_t>(17);
        uint32_t n_dests_b = get_arg_val<uint32_t>(18);
        uint32_t sender_x = get_arg_val<uint32_t>(19);
        uint32_t sender_y = get_arg_val<uint32_t>(20);
        uint32_t sender_sem_id = get_arg_val<uint32_t>(21);
        uint32_t recv_sem_id = get_arg_val<uint32_t>(22);
        uint32_t valid_sem_id = get_arg_val<uint32_t>(23);
        uint32_t k_stride = get_arg_val<uint32_t>(24);

        constexpr uint32_t route_page_bytes = static_cast<uint32_t>(sizeof(BhRouteMeta));
        constexpr auto r_args = TensorAccessorArgs<(ROLE - ROLE) + 1u>();
        const auto r_acc = TensorAccessor(r_args, route_addr, route_page_bytes);
        constexpr auto x_args = TensorAccessorArgs<r_args.next_compile_time_args_offset()>();
        const auto x_acc = TensorAccessor(x_args, x_addr, 2048u);
        constexpr auto o_args = TensorAccessorArgs<x_args.next_compile_time_args_offset()>();
        const auto o_acc = TensorAccessor(o_args, out_addr, 2048u);

        uint32_t l1_route = get_write_ptr(cb_route);
        uint32_t l1_xcache = get_write_ptr(cb_xcache);
        uint32_t l1_out_base = get_write_ptr(cb_out);

        if constexpr (ROLE == 2u) {
            uint32_t sender_sem_addr = get_semaphore(sender_sem_id);
            uint32_t recv_sem_addr = get_semaphore(recv_sem_id);
            volatile tt_l1_ptr uint32_t* recv_sem_ptr = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(recv_sem_addr);
            uint64_t sender_sem_noc = get_noc_addr(sender_x, sender_y, sender_sem_addr);
            noc_semaphore_set(recv_sem_ptr, 0u);
            { const uint32_t _sf = *(recv_sem_ptr); asm volatile("addi zero, %0, 0" :: "r"(_sf) : "memory"); }
            noc_semaphore_inc(sender_sem_noc, 1u);
            noc_semaphore_wait(recv_sem_ptr, 1u);
        } else {
            uint64_t r_noc0 = r_acc.get_noc_addr(0u);
            noc_async_read(r_noc0, l1_route, BH_ROUTE_FAST_BYTES);
            noc_async_read_barrier();
            invalidate_l1_cache();
            const BhRouteMeta* rt0 = reinterpret_cast<const BhRouteMeta*>(l1_route);
            uint32_t nb0 = rt0->n_buckets;
            if (nb0 > BH_MAX_BUCKETS) {
                nb0 = BH_MAX_BUCKETS;
            }
            uint32_t need_bytes = (BH_ROUTE_GRP_BYTES + nb0 * static_cast<uint32_t>(sizeof(BhBucketMeta)) + 63u) & ~63u;
            if (need_bytes > route_page_bytes) {
                need_bytes = route_page_bytes;
            }
            if (need_bytes > BH_ROUTE_FAST_BYTES) {
                noc_async_read(r_noc0 + BH_ROUTE_FAST_BYTES, l1_route + BH_ROUTE_FAST_BYTES, need_bytes - BH_ROUTE_FAST_BYTES);
                noc_async_read_barrier();
            }
            if constexpr (ROLE == 1u) {
                uint32_t total_dests = n_dests_a + n_dests_b;
                if (total_dests > 0u) {
                    uint32_t sender_sem_addr = get_semaphore(sender_sem_id);
                    uint32_t recv_sem_addr = get_semaphore(recv_sem_id);
                    uint32_t valid_sem_addr = get_semaphore(valid_sem_id);
                    volatile tt_l1_ptr uint32_t* sender_sem_ptr = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(sender_sem_addr);
                    noc_semaphore_wait(sender_sem_ptr, total_dests);
                    noc_semaphore_set(sender_sem_ptr, 0u);
                    { const uint32_t _sf = *(sender_sem_ptr); asm volatile("addi zero, %0, 0" :: "r"(_sf) : "memory"); }
                    if (n_dests_a > 0u) {
                        uint32_t off = 0u;
                        while (off < need_bytes) {
                            uint32_t chk = need_bytes - off;
                            if (chk > 32768u) chk = 32768u;
                            noc_async_write_multicast(l1_route + off, get_noc_multicast_addr(ax0, ay0, ax1, ay1, l1_route + off), chk, n_dests_a);
                            off += chk;
                        }
                    }
                    if (n_dests_b > 0u) {
                        uint32_t off = 0u;
                        while (off < need_bytes) {
                            uint32_t chk = need_bytes - off;
                            if (chk > 32768u) chk = 32768u;
                            noc_async_write_multicast(l1_route + off, get_noc_multicast_addr(bx0, by0, bx1, by1, l1_route + off), chk, n_dests_b);
                            off += chk;
                        }
                    }
                    noc_async_write_barrier();
                    if (n_dests_a > 0u) {
                        uint64_t sem_a = get_noc_multicast_addr(ax0, ay0, ax1, ay1, recv_sem_addr);
                        noc_semaphore_set_multicast(valid_sem_addr, sem_a, n_dests_a);
                    }
                    if (n_dests_b > 0u) {
                        uint64_t sem_b = get_noc_multicast_addr(bx0, by0, bx1, by1, recv_sem_addr);
                        noc_semaphore_set_multicast(valid_sem_addr, sem_b, n_dests_b);
                    }
                    noc_async_writes_flushed();
                }
            }
        }

        invalidate_l1_cache();
        const BhRouteMeta* route = reinterpret_cast<const BhRouteMeta*>(l1_route);
        uint32_t n_buckets = route->n_buckets;
        if (n_buckets > BH_MAX_BUCKETS) {
            n_buckets = BH_MAX_BUCKETS;
        }
        if (num_k == 0u || mt == 0u || n_sub_b == 0u) {
            return;
        }

        uint32_t slot = 0u;
        uint32_t step_b = n_sub_b << 1;
        for (uint32_t ki = 0u; ki < num_k; ++ki) {
            uint32_t k = start_k + ki * k_stride;
            for (uint32_t tm = 0u; tm < mt; ++tm) {
                noc_async_read_page(tm * kt + k, x_acc, l1_xcache + (tm << 11));
            }
            noc_async_read_barrier();
            cb_reserve_back(cb_sync, 1u);
            cb_push_back(cb_sync, 1u);

            for (uint32_t bi = sub_b; bi < n_buckets; bi += step_b) {
                if (slot == 8u) {
                    noc_async_writes_flushed();
                    slot = 0u;
                }
                uint32_t dst_addr = l1_out_base + (slot << 11);
                gather_bucket_tile(route->buckets[bi], l1_xcache, mt, dst_addr);
                noc_async_write_page(bi * kt + k, o_acc, dst_addr);
                ++slot;
            }
            cb_wait_front(cb_done, 1u);
            cb_pop_front(cb_done, 1u);
        }
        noc_async_write_barrier();
    }
}

void kernel_main() {
    constexpr uint32_t mcast_role = get_compile_time_arg_val(0);
    run_moe_gather_x<mcast_role>();
}
