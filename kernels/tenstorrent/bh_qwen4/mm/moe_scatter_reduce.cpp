#include <cstdint>
#include "api/dataflow/dataflow_api.h"
#include "../bh_qwen4_layout.hpp"

void kernel_main() {
    uint32_t route_addr = get_arg_val<uint32_t>(0);
    uint32_t down_addr = get_arg_val<uint32_t>(1);
    uint32_t ci_start = get_arg_val<uint32_t>(2);
    uint32_t ci_cnt = get_arg_val<uint32_t>(3);
    uint32_t tm_start = get_arg_val<uint32_t>(4);
    uint32_t tm_cnt = get_arg_val<uint32_t>(5);
    uint32_t mt = get_arg_val<uint32_t>(6);
    uint32_t has_shared = get_arg_val<uint32_t>(7);
    uint32_t chunk_mt = get_arg_val<uint32_t>(8);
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

    constexpr uint32_t mcast_role = get_compile_time_arg_val(0);
    constexpr uint32_t route_page_bytes = static_cast<uint32_t>(sizeof(BhRouteMeta));
    constexpr auto r_args = TensorAccessorArgs<1>();
    const auto r_acc = TensorAccessor(r_args, route_addr, route_page_bytes);
    constexpr auto d_args = TensorAccessorArgs<r_args.next_compile_time_args_offset()>();
    const auto d_acc = TensorAccessor(d_args, down_addr, 2048u);

    constexpr tt::CBIndex cb_in0 = tt::CBIndex::c_0;
    constexpr tt::CBIndex cb_route = tt::CBIndex::c_2;
    constexpr tt::CBIndex cb_tile_tmp = tt::CBIndex::c_3;
    constexpr tt::CBIndex cb_acc = tt::CBIndex::c_4;

    uint32_t l1_route = get_write_ptr(cb_route);
    uint32_t l1_tmp_base = get_write_ptr(cb_tile_tmp);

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
        noc_async_read(r_noc0, l1_route, BH_ROUTE_FAST_BYTES);
        noc_async_read_barrier();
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
    uint32_t n_buckets = route->n_buckets;
    if (n_buckets > BH_MAX_BUCKETS) {
        n_buckets = BH_MAX_BUCKETS;
    }
    uint32_t m_tokens = route->m_tokens;
    if (m_tokens > mt * 32u) {
        m_tokens = mt * 32u;
    }
    if (m_tokens > BH_MAX_M_PF) {
        m_tokens = BH_MAX_M_PF;
    }
    if (mt == 0u || ci_cnt == 0u || tm_cnt == 0u) {
        return;
    }
    if (chunk_mt == 0u) {
        chunk_mt = 1u;
    }
    const uint32_t n_slots = (has_shared != 0u) ? 9u : 8u;
    const uint32_t chunk_tiles = chunk_mt * n_slots;
    constexpr uint32_t max_batch = 12u;
    uint8_t* slot_cnt = reinterpret_cast<uint8_t*>(get_write_ptr(cb_acc));
    uint16_t hit_bis[12];
    uint32_t tm_end = tm_start + tm_cnt;

    for (uint32_t ci_off = 0u; ci_off < ci_cnt; ++ci_off) {
        uint32_t core_idx = ci_start + ci_off;
        for (uint32_t tm0 = tm_start; tm0 < tm_end; tm0 += chunk_mt) {
            uint32_t cur_mt = (tm0 + chunk_mt <= tm_end) ? chunk_mt : (tm_end - tm0);
            uint32_t t0 = tm0 << 5;
            uint32_t t1 = t0 + (cur_mt << 5);
            if (t1 > m_tokens) {
                t1 = m_tokens;
            }
            uint32_t max_lt = cur_mt << 5;
            for (uint32_t i = 0u; i < max_lt; ++i) {
                slot_cnt[i] = 0u;
            }

            cb_reserve_back(cb_in0, chunk_tiles);
            uint32_t l1_d = get_write_ptr(cb_in0);

            uint32_t bi = 0u;
            while (bi < n_buckets) {
                uint32_t n_batch = 0u;
                while (bi < n_buckets && n_batch < max_batch) {
                    const BhBucketMeta& bm = route->buckets[bi];
                    uint32_t cnt = bm.cnt;
                    if (cnt > 32u) {
                        cnt = 32u;
                    }
                    bool hit = false;
                    if (cnt > 0u) {
                        uint32_t t_min = bm.tok[0];
                        uint32_t t_max = bm.tok[cnt - 1u];
                        if (t_min >= t0 && t_max < t1) {
                            hit = true;
                        } else if (t_max >= t0 && t_min < t1) {
                            for (uint32_t r = 0u; r < cnt; ++r) {
                                uint32_t tok = bm.tok[r];
                                if (tok >= t0 && tok < t1) {
                                    hit = true;
                                    break;
                                }
                            }
                        }
                    }
                    if (hit) {
                        hit_bis[n_batch] = static_cast<uint16_t>(bi);
                        noc_async_read_page(bi * 64u + core_idx, d_acc, l1_tmp_base + (n_batch << 11));
                        ++n_batch;
                    }
                    ++bi;
                }
                if (n_batch == 0u) {
                    break;
                }
                noc_async_read_barrier();
                for (uint32_t k = 0u; k < n_batch; ++k) {
                    uint32_t cbi = hit_bis[k];
                    const BhBucketMeta& bm = route->buckets[cbi];
                    uint32_t cnt = bm.cnt;
                    if (cnt > 32u) {
                        cnt = 32u;
                    }
                    const uint32_t* s32 = reinterpret_cast<const uint32_t*>(l1_tmp_base + (k << 11));
                    for (uint32_t r = 0u; r < cnt; ++r) {
                        uint32_t tok = bm.tok[r];
                        if (tok < t0 || tok >= t1) {
                            continue;
                        }
                        uint32_t lt = tok - t0;
                        uint32_t s = slot_cnt[lt];
                        if (s >= n_slots) {
                            continue;
                        }
                        slot_cnt[lt] = static_cast<uint8_t>(s + 1u);
                        uint32_t tm_l = lt >> 5;
                        uint32_t tr = lt & 31u;
                        uint32_t sr = (mt == 1u) ? tr : r;
                        uint32_t s_off0 = ((sr >> 4) << 8) + ((sr & 15u) << 3);
                        uint32_t s_off1 = s_off0 + 128u;
                        uint32_t d_off0 = ((tr >> 4) << 8) + ((tr & 15u) << 3);
                        uint32_t d_off1 = d_off0 + 128u;
                        uint32_t slot_tile_base = tm_l * n_slots + s;
                        uint32_t* d32 = reinterpret_cast<uint32_t*>(l1_d + slot_tile_base * 2048u);
                        d32[d_off0 + 0u] = s32[s_off0 + 0u];
                        d32[d_off0 + 1u] = s32[s_off0 + 1u];
                        d32[d_off0 + 2u] = s32[s_off0 + 2u];
                        d32[d_off0 + 3u] = s32[s_off0 + 3u];
                        d32[d_off0 + 4u] = s32[s_off0 + 4u];
                        d32[d_off0 + 5u] = s32[s_off0 + 5u];
                        d32[d_off0 + 6u] = s32[s_off0 + 6u];
                        d32[d_off0 + 7u] = s32[s_off0 + 7u];
                        d32[d_off1 + 0u] = s32[s_off1 + 0u];
                        d32[d_off1 + 1u] = s32[s_off1 + 1u];
                        d32[d_off1 + 2u] = s32[s_off1 + 2u];
                        d32[d_off1 + 3u] = s32[s_off1 + 3u];
                        d32[d_off1 + 4u] = s32[s_off1 + 4u];
                        d32[d_off1 + 5u] = s32[s_off1 + 5u];
                        d32[d_off1 + 6u] = s32[s_off1 + 6u];
                        d32[d_off1 + 7u] = s32[s_off1 + 7u];
                    }
                }
            }

            for (uint32_t lt = 0u; lt < max_lt; ++lt) {
                uint32_t sc = slot_cnt[lt];
                if (sc >= n_slots) {
                    continue;
                }
                uint32_t tm_l = lt >> 5;
                uint32_t tr = lt & 31u;
                uint32_t d_off0 = ((tr >> 4) << 8) + ((tr & 15u) << 3);
                uint32_t d_off1 = d_off0 + 128u;
                for (uint32_t s = sc; s < n_slots; ++s) {
                    uint32_t* d32 = reinterpret_cast<uint32_t*>(l1_d + (tm_l * n_slots + s) * 2048u);
                    for (uint32_t j = 0u; j < 8u; ++j) {
                        d32[d_off0 + j] = 0u;
                        d32[d_off1 + j] = 0u;
                    }
                }
            }

            cb_push_back(cb_in0, chunk_tiles);
        }
    }
}
