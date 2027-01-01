#include <cstdint>
#include "api/dataflow/dataflow_api.h"
#include "../bh_qwen4_layout.hpp"

template <uint32_t mcast_role, uint32_t is_sh_col, uint32_t sh_dn_rm, uint32_t moe_16u>
static inline void run_reader_moe_fused_dec() {
    uint32_t route_addr = get_arg_val<uint32_t>(0);
    uint32_t x_addr = get_arg_val<uint32_t>(1);
    uint32_t w_gu_addr = get_arg_val<uint32_t>(2);
    uint32_t w_dn_addr = get_arg_val<uint32_t>(3);
    uint32_t bank_id = get_arg_val<uint32_t>(4);
    uint32_t exp_gu_stride = get_arg_val<uint32_t>(5);
    uint32_t exp_dn_stride = get_arg_val<uint32_t>(6);
    uint32_t sub_idx = get_arg_val<uint32_t>(7);
    uint32_t n_sub = get_arg_val<uint32_t>(8);
    uint32_t sync_l1_addr = get_arg_val<uint32_t>(9);
    uint32_t mx0 = get_arg_val<uint32_t>(10);
    uint32_t my0 = get_arg_val<uint32_t>(11);
    uint32_t mx1 = get_arg_val<uint32_t>(12);
    uint32_t my1 = get_arg_val<uint32_t>(13);
    uint32_t n_dests = get_arg_val<uint32_t>(14);
    uint32_t sender_x = get_arg_val<uint32_t>(15);
    uint32_t sender_y = get_arg_val<uint32_t>(16);
    uint32_t sender_sem_id = get_arg_val<uint32_t>(17);
    uint32_t recv_sem_id = get_arg_val<uint32_t>(18);
    uint32_t valid_sem_id = get_arg_val<uint32_t>(19);

    constexpr uint32_t route_page_bytes = static_cast<uint32_t>(sizeof(BhRouteMeta));
    constexpr uint32_t max_dec_route_bytes = 41216u;
    constexpr auto r_args = TensorAccessorArgs<4>();
    const auto r_acc = TensorAccessor(r_args, route_addr, route_page_bytes);
    constexpr auto x_args = TensorAccessorArgs<r_args.next_compile_time_args_offset()>();
    const auto x_acc = TensorAccessor(x_args, x_addr, 2048u);

    constexpr tt::CBIndex cb_x = tt::CBIndex::c_0;
    constexpr tt::CBIndex cb_w = tt::CBIndex::c_1;
    constexpr tt::CBIndex cb_route = tt::CBIndex::c_2;
    constexpr tt::CBIndex cb_wt = tt::CBIndex::c_3;

    const uint32_t b_tile_bytes = get_tile_size(cb_w);
    const uint32_t sender_sem_addr = get_semaphore(sender_sem_id);
    const uint32_t recv_sem_addr = get_semaphore(recv_sem_id);
    const uint32_t valid_sem_addr = get_semaphore(valid_sem_id);
    volatile tt_l1_ptr uint32_t* sender_sem_ptr = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(sender_sem_addr);
    volatile tt_l1_ptr uint32_t* recv_sem_ptr = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(recv_sem_addr);
    const uint64_t sender_sem_noc = get_noc_addr(sender_x, sender_y, sender_sem_addr);
    const uint64_t recv_sem_mcast = get_noc_multicast_addr(mx0, my0, mx1, my1, recv_sem_addr);

    if constexpr (is_sh_col == 1u) {
        cb_reserve_back(cb_x, 64u);
        uint32_t l1_a = get_write_ptr(cb_x);
        if constexpr (mcast_role == 2u) {
            noc_semaphore_set(recv_sem_ptr, 0u);
            { const uint32_t _sf = *(recv_sem_ptr); asm volatile("addi zero, %0, 0" :: "r"(_sf) : "memory"); }
            noc_semaphore_inc(sender_sem_noc, 1u);
            noc_async_atomic_barrier();
            noc_semaphore_wait(recv_sem_ptr, 1u);
        } else {
            for (uint32_t k = 0u; k < 64u; ++k) {
                noc_async_read_page(k, x_acc, l1_a + (k << 11));
            }
            noc_async_read_barrier();
            if constexpr (mcast_role == 1u) {
                if (n_dests > 0u) {
                    noc_semaphore_wait(sender_sem_ptr, n_dests);
                    noc_semaphore_set(sender_sem_ptr, 0u);
                    { const uint32_t _sf = *(sender_sem_ptr); asm volatile("addi zero, %0, 0" :: "r"(_sf) : "memory"); }
                    noc_async_write_multicast(l1_a, get_noc_multicast_addr(mx0, my0, mx1, my1, l1_a), 64u * 2048u, n_dests);
                    noc_async_write_barrier();
                    noc_semaphore_set_multicast(valid_sem_addr, recv_sem_mcast, n_dests);
                    noc_async_writes_flushed();
                }
            }
        }
        cb_push_back(cb_x, 64u);

        const uint32_t chunk_bytes = 64u * b_tile_bytes;

        cb_reserve_back(cb_w, 64u);
        uint32_t l1_c = get_write_ptr(cb_w);
        noc_async_read(get_noc_addr_from_bank_id<true>(bank_id, w_gu_addr), l1_c, chunk_bytes);
        for (uint32_t ck = 0u; ck < 4u; ++ck) {
            noc_async_read_barrier();
            cb_push_back(cb_w, 64u);
            if (ck + 1u < 4u) {
                cb_reserve_back(cb_w, 64u);
                l1_c = get_write_ptr(cb_w);
                noc_async_read(get_noc_addr_from_bank_id<true>(bank_id, w_gu_addr + (ck + 1u) * chunk_bytes), l1_c, chunk_bytes);
            }
        }

        if constexpr (sh_dn_rm != 0u) {
            cb_reserve_back(cb_w, 128u);
            uint32_t l1_dn = get_write_ptr(cb_w);
            constexpr auto sh_dn_args = TensorAccessorArgs<(sh_dn_rm - 1u) + x_args.next_compile_time_args_offset()>();
            const auto sh_dn_acc = TensorAccessor(sh_dn_args, w_dn_addr, b_tile_bytes);
            uint32_t b_col0 = bank_id * 8u;
            for (uint32_t ki = 0u; ki < 16u; ++ki) {
                uint32_t row_base = ki * 64u + b_col0;
                uint32_t l1_row = l1_dn + ki * 8u * b_tile_bytes;
                for (uint32_t wi = 0u; wi < 8u; ++wi) {
                    noc_async_read_page(row_base + wi, sh_dn_acc, l1_row + wi * b_tile_bytes);
                }
            }
            noc_async_read_barrier();
            cb_push_back(cb_w, 128u);
        } else {
            cb_reserve_back(cb_w, 128u);
            l1_c = get_write_ptr(cb_w);
            noc_async_read(get_noc_addr_from_bank_id<true>(bank_id, w_dn_addr), l1_c, chunk_bytes);
            noc_async_read(get_noc_addr_from_bank_id<true>(bank_id, w_dn_addr + chunk_bytes), l1_c + chunk_bytes, chunk_bytes);
            noc_async_read_barrier();
            cb_push_back(cb_w, 128u);
        }
        noc_async_write_barrier();
        noc_async_atomic_barrier();
        return;
    }

    cb_reserve_back(cb_route, 1);
    uint32_t l1_route = get_write_ptr(cb_route);
    cb_reserve_back(cb_x, 64u);
    uint32_t l1_a = get_write_ptr(cb_x);
    if constexpr (mcast_role == 2u) {
        noc_semaphore_set(recv_sem_ptr, 0u);
        { const uint32_t _sf = *(recv_sem_ptr); asm volatile("addi zero, %0, 0" :: "r"(_sf) : "memory"); }
        noc_semaphore_inc(sender_sem_noc, 1u);
        noc_async_atomic_barrier();
        noc_semaphore_wait(recv_sem_ptr, 1u);
    } else {
        uint64_t r_noc0 = r_acc.get_noc_addr(0u);
        noc_async_read(r_noc0, l1_route, BH_ROUTE_FAST_BYTES);
        for (uint32_t k = 0u; k < 64u; ++k) {
            noc_async_read_page(k, x_acc, l1_a + (k << 11));
        }
        noc_async_read_barrier();
        invalidate_l1_cache();
        const BhRouteMeta* rt0 = reinterpret_cast<const BhRouteMeta*>(l1_route);
        uint32_t nb0 = rt0->n_buckets;
        if (nb0 > 257u) {
            nb0 = 257u;
        }
        uint32_t need_bytes = (BH_ROUTE_GRP_BYTES + nb0 * static_cast<uint32_t>(sizeof(BhBucketMeta)) + 63u) & ~63u;
        if (need_bytes > max_dec_route_bytes) {
            need_bytes = max_dec_route_bytes;
        }
        if (need_bytes > BH_ROUTE_FAST_BYTES) {
            noc_async_read(r_noc0 + BH_ROUTE_FAST_BYTES, l1_route + BH_ROUTE_FAST_BYTES, need_bytes - BH_ROUTE_FAST_BYTES);
            noc_async_read_barrier();
        }
        if constexpr (mcast_role == 1u) {
            if (n_dests > 0u) {
                noc_semaphore_wait(sender_sem_ptr, n_dests);
                noc_semaphore_set(sender_sem_ptr, 0u);
                { const uint32_t _sf = *(sender_sem_ptr); asm volatile("addi zero, %0, 0" :: "r"(_sf) : "memory"); }
                noc_async_write_multicast(l1_route, get_noc_multicast_addr(mx0, my0, mx1, my1, l1_route), need_bytes, n_dests);
                noc_async_write_multicast(l1_a, get_noc_multicast_addr(mx0, my0, mx1, my1, l1_a), 64u * 2048u, n_dests);
                noc_async_write_barrier();
                noc_semaphore_set_multicast(valid_sem_addr, recv_sem_mcast, n_dests);
                noc_async_writes_flushed();
            }
        }
    }
    cb_push_back(cb_route, 1);
    cb_push_back(cb_x, 64u);
    invalidate_l1_cache();

    const BhRouteMeta* route = reinterpret_cast<const BhRouteMeta*>(l1_route);
    uint32_t n_groups = route->n_exp_groups;
    if (n_groups > BH_MAX_EXP_GROUPS) {
        n_groups = BH_MAX_EXP_GROUPS;
    }

    uint32_t my_n_groups = 0u;
    for (uint32_t gi = sub_idx; gi < n_groups; gi += n_sub) {
        ++my_n_groups;
    }

    volatile uint32_t* sp = reinterpret_cast<volatile uint32_t*>(sync_l1_addr);
    sp[4] = 0u;
    sp[5] = 0u;
    sp[8] = 0u;
    sp[16] = 0u;
    sp[32] = 0u;
    sp[48] = 0u;
    { const uint32_t f = sp[48]; asm volatile("addi zero, %0, 0" :: "r"(f) : "memory"); }
    asm volatile("fence rw, rw" ::: "memory");
    sp[0] = my_n_groups + 1u;
    { const uint32_t f = sp[0]; asm volatile("addi zero, %0, 0" :: "r"(f) : "memory"); }
    do {
        invalidate_l1_cache();
        asm volatile("fence" ::: "memory");
    } while (sp[8] == 0u || sp[16] == 0u || sp[32] == 0u || sp[48] == 0u);
    asm volatile("fence rw, rw" ::: "memory");
    sp[0] = 0u;
    sp[8] = 0u;
    sp[16] = 0u;
    sp[32] = 0u;
    sp[48] = 0u;
    { const uint32_t f = sp[48]; asm volatile("addi zero, %0, 0" :: "r"(f) : "memory"); }

    const uint32_t chunk_bytes = 64u * b_tile_bytes;
    auto issue_pair = [&](uint32_t dram_addr, uint32_t l1_dst) {
        uint64_t noc_a = get_noc_addr_from_bank_id<true>(bank_id, dram_addr);
        noc_async_read(noc_a, l1_dst, chunk_bytes);
        noc_async_read(noc_a + chunk_bytes, l1_dst + chunk_bytes, chunk_bytes);
    };

    if (my_n_groups == 0u) {
        if constexpr (is_sh_col == 2u) {
            uint32_t sh_gu_addr = get_arg_val<uint32_t>(20);
            uint32_t sh_dn_addr = get_arg_val<uint32_t>(21);
            cb_reserve_back(cb_w, 128u);
            issue_pair(sh_gu_addr, get_write_ptr(cb_w));
            noc_async_read_barrier();
            cb_push_back(cb_w, 128u);
            cb_reserve_back(cb_w, 128u);
            issue_pair(sh_gu_addr + 2u * chunk_bytes, get_write_ptr(cb_w));
            noc_async_read_barrier();
            cb_push_back(cb_w, 128u);
            if constexpr (sh_dn_rm != 0u) {
                cb_reserve_back(cb_w, 128u);
                uint32_t l1_dn = get_write_ptr(cb_w);
                constexpr auto sh_dn_args = TensorAccessorArgs<(sh_dn_rm - 1u) + x_args.next_compile_time_args_offset()>();
                const auto sh_dn_acc = TensorAccessor(sh_dn_args, sh_dn_addr, b_tile_bytes);
                uint32_t b_col0 = bank_id * 8u;
                for (uint32_t ki = 0u; ki < 16u; ++ki) {
                    uint32_t row_base = ki * 64u + b_col0;
                    uint32_t l1_row = l1_dn + ki * 8u * b_tile_bytes;
                    for (uint32_t wi = 0u; wi < 8u; ++wi) {
                        noc_async_read_page(row_base + wi, sh_dn_acc, l1_row + wi * b_tile_bytes);
                    }
                }
                noc_async_read_barrier();
                cb_push_back(cb_w, 128u);
            } else {
                cb_reserve_back(cb_w, 128u);
                issue_pair(sh_dn_addr, get_write_ptr(cb_w));
                noc_async_read_barrier();
                cb_push_back(cb_w, 128u);
            }
        }
        noc_async_write_barrier();
        noc_async_atomic_barrier();
        return;
    }

    auto push_wt = [&](uint32_t bi) {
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
        for (uint32_t r = 0u; r < cnt; ++r) {
            wp[bh_tile_elem_off(bm.tok[r] & 31u, 0u)] = bm.wt_bf16[r];
        }
        const uint32_t f_w = *reinterpret_cast<const volatile uint32_t*>(l1_w + 1504u);
        asm volatile("addi zero, %0, 0" :: "r"(f_w) : "memory");
        cb_push_back(cb_wt, 1u);
    };

    uint32_t w_base = get_write_ptr(cb_w);
    uint32_t w_slot = 0u;
    uint32_t w_stride = 128u * b_tile_bytes;
    uint32_t in_flight = 0u;
    uint32_t trid_head = 0u;
    uint32_t trid_tail = 0u;
    auto push_read = [&](uint32_t dram_addr) {
        cb_reserve_back(cb_w, (in_flight + 1u) << 7);
        uint32_t trid = 1u + (trid_head & 3u);
        ++trid_head;
        noc_async_read_set_trid(trid);
        issue_pair(dram_addr, w_base + w_slot * w_stride);
        w_slot = (w_slot == 2u) ? 0u : (w_slot + 1u);
        ++in_flight;
    };
    auto push_read_gu = [&](uint32_t exp_id, uint32_t half_u) {
        cb_reserve_back(cb_w, (in_flight + 1u) << 7);
        uint32_t trid = 1u + (trid_head & 3u);
        ++trid_head;
        noc_async_read_set_trid(trid);
        uint32_t l1_dst = w_base + w_slot * w_stride;
        if constexpr (moe_16u != 0u) {
            uint32_t u = (bank_id << 1) + half_u;
            uint32_t gu_base = w_gu_addr + exp_id * exp_gu_stride + u * 9216u;
            for (uint32_t pg = 0u; pg < 16u; ++pg) {
                uint32_t b = (u + pg) & 7u;
                uint32_t off = (pg >> 3) * 4608u;
                noc_async_read_one_packet(get_noc_addr_from_bank_id<true>(b, gu_base + off), l1_dst + pg * 4608u, 4608u);
            }
        } else {
            uint32_t gu_base = w_gu_addr + exp_id * exp_gu_stride + ((half_u != 0u) ? (2u * chunk_bytes) : 0u);
            issue_pair(gu_base, l1_dst);
        }
        w_slot = (w_slot == 2u) ? 0u : (w_slot + 1u);
        ++in_flight;
    };
    auto drain_one = [&]() {
        uint32_t trid = 1u + (trid_tail & 3u);
        ++trid_tail;
        noc_async_read_barrier_with_trid(trid);
        cb_push_back(cb_w, 128u);
        --in_flight;
    };

    uint32_t first_exp = route->exp_groups[sub_idx].exp;
    push_read_gu(first_exp, 0u);
    push_read_gu(first_exp, 1u);

    for (uint32_t gi = sub_idx; gi < n_groups; gi += n_sub) {
        const BhExpGroup& eg = route->exp_groups[gi];
        uint32_t exp_id = eg.exp;
        uint32_t dn_base = w_dn_addr + exp_id * exp_dn_stride;
        uint32_t nxt_gi = gi + n_sub;
        bool has_nxt = (nxt_gi < n_groups);

        drain_one();
        push_read(dn_base);
        push_wt(eg.b_start);
        drain_one();

        if (has_nxt) {
            uint32_t nxt_exp = route->exp_groups[nxt_gi].exp;
            push_read_gu(nxt_exp, 0u);
            drain_one();
            push_read_gu(nxt_exp, 1u);
        } else if constexpr (is_sh_col == 2u) {
            uint32_t sh_gu_addr = get_arg_val<uint32_t>(20);
            push_read(sh_gu_addr);
            drain_one();
            push_read(sh_gu_addr + 2u * chunk_bytes);
        } else {
            drain_one();
        }
    }

    if constexpr (is_sh_col == 2u) {
        uint32_t sh_dn_addr = get_arg_val<uint32_t>(21);
        drain_one();
        if constexpr (sh_dn_rm != 0u) {
            drain_one();
            noc_async_read_set_trid(0u);
            cb_reserve_back(cb_w, 128u);
            uint32_t l1_dn = get_write_ptr(cb_w);
            constexpr auto sh_dn_args = TensorAccessorArgs<(sh_dn_rm - 1u) + x_args.next_compile_time_args_offset()>();
            const auto sh_dn_acc = TensorAccessor(sh_dn_args, sh_dn_addr, b_tile_bytes);
            uint32_t b_col0 = bank_id * 8u;
            for (uint32_t ki = 0u; ki < 16u; ++ki) {
                uint32_t row_base = ki * 64u + b_col0;
                uint32_t l1_row = l1_dn + ki * 8u * b_tile_bytes;
                for (uint32_t wi = 0u; wi < 8u; ++wi) {
                    noc_async_read_page(row_base + wi, sh_dn_acc, l1_row + wi * b_tile_bytes);
                }
            }
            noc_async_read_barrier();
            cb_push_back(cb_w, 128u);
        } else {
            push_read(sh_dn_addr);
            drain_one();
            drain_one();
        }
    }
    noc_async_read_set_trid(0u);
    noc_async_read_barrier();
    noc_async_write_barrier();
    noc_async_atomic_barrier();
}

void kernel_main() {
    constexpr uint32_t mcast_role = get_compile_time_arg_val(0);
    constexpr uint32_t is_sh_col = get_compile_time_arg_val(1);
    constexpr uint32_t sh_dn_rm = get_compile_time_arg_val(2);
    constexpr uint32_t moe_16u = get_compile_time_arg_val(3);
    run_reader_moe_fused_dec<mcast_role, is_sh_col, sh_dn_rm, moe_16u>();
}
