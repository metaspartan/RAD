#include <cstdint>
#include "api/dataflow/dataflow_api.h"
#include "../bh_qwen4_layout.hpp"

static inline void scatter_row_bf16(const uint32_t* s32, uint32_t sr, uint32_t* d32, uint32_t tr) {
    uint32_t s_off0 = ((sr >> 4) << 8) + ((sr & 15u) << 3);
    uint32_t s_off1 = s_off0 + 128u;
    uint32_t d_off0 = ((tr >> 4) << 8) + ((tr & 15u) << 3);
    uint32_t d_off1 = d_off0 + 128u;
    uint32_t a0 = s32[s_off0 + 0u];
    uint32_t a1 = s32[s_off0 + 1u];
    uint32_t a2 = s32[s_off0 + 2u];
    uint32_t a3 = s32[s_off0 + 3u];
    uint32_t a4 = s32[s_off0 + 4u];
    uint32_t a5 = s32[s_off0 + 5u];
    uint32_t a6 = s32[s_off0 + 6u];
    uint32_t a7 = s32[s_off0 + 7u];
    d32[d_off0 + 0u] = a0;
    d32[d_off0 + 1u] = a1;
    d32[d_off0 + 2u] = a2;
    d32[d_off0 + 3u] = a3;
    d32[d_off0 + 4u] = a4;
    d32[d_off0 + 5u] = a5;
    d32[d_off0 + 6u] = a6;
    d32[d_off0 + 7u] = a7;
    uint32_t b0 = s32[s_off1 + 0u];
    uint32_t b1 = s32[s_off1 + 1u];
    uint32_t b2 = s32[s_off1 + 2u];
    uint32_t b3 = s32[s_off1 + 3u];
    uint32_t b4 = s32[s_off1 + 4u];
    uint32_t b5 = s32[s_off1 + 5u];
    uint32_t b6 = s32[s_off1 + 6u];
    uint32_t b7 = s32[s_off1 + 7u];
    d32[d_off1 + 0u] = b0;
    d32[d_off1 + 1u] = b1;
    d32[d_off1 + 2u] = b2;
    d32[d_off1 + 3u] = b3;
    d32[d_off1 + 4u] = b4;
    d32[d_off1 + 5u] = b5;
    d32[d_off1 + 6u] = b6;
    d32[d_off1 + 7u] = b7;
}

static inline void zero_row_bf16(uint32_t* d32, uint32_t tr) {
    uint32_t d_off0 = ((tr >> 4) << 8) + ((tr & 15u) << 3);
    uint32_t d_off1 = d_off0 + 128u;
    d32[d_off0 + 0u] = 0u;
    d32[d_off0 + 1u] = 0u;
    d32[d_off0 + 2u] = 0u;
    d32[d_off0 + 3u] = 0u;
    d32[d_off0 + 4u] = 0u;
    d32[d_off0 + 5u] = 0u;
    d32[d_off0 + 6u] = 0u;
    d32[d_off0 + 7u] = 0u;
    d32[d_off1 + 0u] = 0u;
    d32[d_off1 + 1u] = 0u;
    d32[d_off1 + 2u] = 0u;
    d32[d_off1 + 3u] = 0u;
    d32[d_off1 + 4u] = 0u;
    d32[d_off1 + 5u] = 0u;
    d32[d_off1 + 6u] = 0u;
    d32[d_off1 + 7u] = 0u;
}

static inline uint32_t mul1088_r(uint32_t x) {
    return (x << 10) + (x << 6);
}

static inline void scatter_row_bfp8(const uint8_t* s8, uint32_t sr, uint8_t* d8, uint32_t tr) {
    uint32_t sf0 = (sr >> 4) << 1;
    uint32_t sr16 = sr & 15u;
    uint32_t df0 = (tr >> 4) << 1;
    uint32_t tr16 = tr & 15u;
    d8[(df0 << 4) + tr16] = s8[(sf0 << 4) + sr16];
    d8[((df0 + 1u) << 4) + tr16] = s8[((sf0 + 1u) << 4) + sr16];
    const uint32_t* s32 = reinterpret_cast<const uint32_t*>(s8);
    uint32_t* d32 = reinterpret_cast<uint32_t*>(d8);
    uint32_t s_off0 = 16u + (sf0 << 6) + (sr16 << 2);
    uint32_t s_off1 = s_off0 + 64u;
    uint32_t d_off0 = 16u + (df0 << 6) + (tr16 << 2);
    uint32_t d_off1 = d_off0 + 64u;
    uint32_t a0 = s32[s_off0 + 0u];
    uint32_t a1 = s32[s_off0 + 1u];
    uint32_t a2 = s32[s_off0 + 2u];
    uint32_t a3 = s32[s_off0 + 3u];
    d32[d_off0 + 0u] = a0;
    d32[d_off0 + 1u] = a1;
    d32[d_off0 + 2u] = a2;
    d32[d_off0 + 3u] = a3;
    uint32_t b0 = s32[s_off1 + 0u];
    uint32_t b1 = s32[s_off1 + 1u];
    uint32_t b2 = s32[s_off1 + 2u];
    uint32_t b3 = s32[s_off1 + 3u];
    d32[d_off1 + 0u] = b0;
    d32[d_off1 + 1u] = b1;
    d32[d_off1 + 2u] = b2;
    d32[d_off1 + 3u] = b3;
}

static inline void zero_row_bfp8(uint8_t* d8, uint32_t tr) {
    uint32_t df0 = (tr >> 4) << 1;
    uint32_t tr16 = tr & 15u;
    d8[(df0 << 4) + tr16] = 0u;
    d8[((df0 + 1u) << 4) + tr16] = 0u;
    uint32_t* d32 = reinterpret_cast<uint32_t*>(d8);
    uint32_t d_off0 = 16u + (df0 << 6) + (tr16 << 2);
    uint32_t d_off1 = d_off0 + 64u;
    d32[d_off0 + 0u] = 0u;
    d32[d_off0 + 1u] = 0u;
    d32[d_off0 + 2u] = 0u;
    d32[d_off0 + 3u] = 0u;
    d32[d_off1 + 0u] = 0u;
    d32[d_off1 + 1u] = 0u;
    d32[d_off1 + 2u] = 0u;
    d32[d_off1 + 3u] = 0u;
}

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
    uint32_t ci_stride = get_arg_val<uint32_t>(24);

    constexpr uint32_t mcast_role = get_compile_time_arg_val(0);
    constexpr uint32_t do_weight = get_compile_time_arg_val(1);
    constexpr uint32_t reuse_route = get_compile_time_arg_val(2);
    constexpr uint32_t route_page_bytes = static_cast<uint32_t>(sizeof(BhRouteMeta));
    constexpr auto r_args = TensorAccessorArgs<3>();
    const auto r_acc = TensorAccessor(r_args, route_addr, route_page_bytes);
    constexpr auto d_args = TensorAccessorArgs<r_args.next_compile_time_args_offset()>();
    constexpr tt::CBIndex cb_in0 = tt::CBIndex::c_0;
    constexpr tt::CBIndex cb_wt = tt::CBIndex::c_1;
    constexpr tt::CBIndex cb_route = tt::CBIndex::c_2;
    constexpr tt::CBIndex cb_tile_tmp = tt::CBIndex::c_3;
    constexpr tt::CBIndex cb_scr = tt::CBIndex::c_4;
    constexpr tt::CBIndex cb_sync_go = tt::CBIndex::c_5;
    constexpr tt::CBIndex cb_sync_done = tt::CBIndex::c_6;

    const uint32_t d_tb = get_tile_size(cb_in0);
    const bool is_bfp8 = (d_tb == 1088u);
    const auto d_acc = TensorAccessor(d_args, down_addr, d_tb);

    uint32_t l1_route = (reuse_route != 0u) ? get_write_ptr(cb_in0) : get_write_ptr(cb_route);
    uint32_t l1_tmp_base = get_write_ptr(cb_tile_tmp);
    uint32_t l1_scr = get_write_ptr(cb_scr);

    if constexpr (mcast_role == 2u) {
        uint32_t sender_sem_addr = get_semaphore(sender_sem_id);
        uint32_t recv_sem_addr = get_semaphore(recv_sem_id);
        volatile tt_l1_ptr uint32_t* recv_sem_ptr = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(recv_sem_addr);
        uint64_t sender_sem_noc = get_noc_addr(sender_x, sender_y, sender_sem_addr);
        noc_semaphore_set(recv_sem_ptr, 0u);
        { const uint32_t _sf = *(recv_sem_ptr); asm volatile("addi zero, %0, 0" :: "r"(_sf) : "memory"); }
        noc_semaphore_inc(sender_sem_noc, 1u);
        noc_async_atomic_barrier();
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
        if constexpr (mcast_role == 1u) {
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
    uint32_t m_tokens = route->m_tokens;
    if (m_tokens > (mt << 5)) {
        m_tokens = mt << 5;
    }
    if (m_tokens > BH_MAX_M_PF) {
        m_tokens = BH_MAX_M_PF;
    }
    if (mt == 0u || ci_cnt == 0u || tm_cnt == 0u) {
        noc_async_write_barrier();
        noc_async_atomic_barrier();
        return;
    }

    const uint32_t n_slots = (has_shared != 0u) ? 9u : 8u;
    uint16_t* hit_bi = reinterpret_cast<uint16_t*>(l1_scr);
    uint8_t* slot_cnt = reinterpret_cast<uint8_t*>(l1_scr + 2560u);
    uint16_t* lo_off = reinterpret_cast<uint16_t*>(l1_scr + 4608u);
    uint16_t* hi_off = reinterpret_cast<uint16_t*>(l1_scr + 7172u);
    uint32_t* lo_ent = reinterpret_cast<uint32_t*>(l1_scr + 9736u);
    uint32_t* hi_ent = reinterpret_cast<uint32_t*>(l1_scr + 42504u);

    uint32_t tm_end = tm_start + tm_cnt;
    bool single_pass = (tm_cnt == chunk_mt);
    uint32_t cached_n_hit = 0u;
    bool hit_cached = false;
    bool use_fast_tbl = false;
    uint32_t cb_pos = 0u;

    for (uint32_t ci_off = 0u; ci_off < ci_cnt; ++ci_off) {
        const uint32_t core_idx = ci_start + ci_off * ci_stride;
        uint32_t tm0 = tm_start;
        while (tm0 < tm_end) {
            uint32_t cur_mt = tm_end - tm0;
            if (cur_mt > chunk_mt) {
                cur_mt = chunk_mt;
            }
            uint32_t contig = chunk_mt - cb_pos;
            if (cur_mt > contig) {
                cur_mt = contig;
            }
            uint32_t t_lo = tm0 << 5;
            uint32_t t_hi_raw = (tm0 + cur_mt) << 5;
            uint32_t t_hi = (m_tokens < t_hi_raw) ? m_tokens : t_hi_raw;
            uint32_t cur_toks = (t_hi > t_lo) ? (t_hi - t_lo) : 0u;
            uint32_t mid_mt = (do_weight == 0u && cur_mt >= 2u) ? (cur_mt >> 1) : cur_mt;
            uint32_t t_mid = (tm0 + mid_mt) << 5;
            if (t_mid > t_hi) {
                t_mid = t_hi;
            }
            uint32_t lo_toks = (t_mid > t_lo) ? (t_mid - t_lo) : 0u;

            uint32_t n_hit = 0u;
            if (single_pass && hit_cached) {
                n_hit = cached_n_hit;
            } else {
                if (cur_toks > 0u) {
                    for (uint32_t bi = 0u; bi < n_buckets; ++bi) {
                        const BhBucketMeta& bm = route->buckets[bi];
                        uint32_t cnt = bm.cnt;
                        if (cnt == 0u) {
                            continue;
                        }
                        if (cnt > 32u) {
                            cnt = 32u;
                        }
                        if (bm.tok[cnt - 1u] < t_lo || bm.tok[0] >= t_hi) {
                            continue;
                        }
                        hit_bi[n_hit++] = static_cast<uint16_t>(bi);
                    }
                }
                if constexpr (do_weight == 0u) {
                    if (single_pass && cur_toks <= 2048u) {
                        for (uint32_t i = 0u; i < cur_toks; ++i) {
                            slot_cnt[i] = 0u;
                        }
                        uint32_t lc = 0u;
                        uint32_t hc = 0u;
                        bool overflow = false;
                        for (uint32_t h = 0u; h < n_hit; ++h) {
                            lo_off[h] = static_cast<uint16_t>(lc);
                            hi_off[h] = static_cast<uint16_t>(hc);
                            const BhBucketMeta& bm = route->buckets[hit_bi[h]];
                            uint32_t cnt = bm.cnt;
                            if (cnt > 32u) {
                                cnt = 32u;
                            }
                            for (uint32_t r = 0u; r < cnt; ++r) {
                                uint32_t tok = bm.tok[r];
                                if (tok < t_lo) {
                                    continue;
                                }
                                if (tok >= t_hi) {
                                    break;
                                }
                                uint32_t rel = tok - t_lo;
                                uint32_t s = slot_cnt[rel];
                                if (s >= n_slots) {
                                    continue;
                                }
                                slot_cnt[rel] = static_cast<uint8_t>(s + 1u);
                                uint32_t tm_rel = rel >> 5;
                                uint32_t tr = rel & 31u;
                                uint32_t tile_idx = (n_slots == 8u) ? ((tm_rel << 3) + s) : (tm_rel * n_slots + s);
                                uint32_t pk = (r << 16) | (tile_idx << 5) | tr;
                                if (tok < t_mid) {
                                    if (lc < 8192u) {
                                        lo_ent[lc++] = pk;
                                    } else {
                                        overflow = true;
                                    }
                                } else {
                                    if (hc < 8192u) {
                                        hi_ent[hc++] = pk;
                                    } else {
                                        overflow = true;
                                    }
                                }
                            }
                        }
                        lo_off[n_hit] = static_cast<uint16_t>(lc);
                        hi_off[n_hit] = static_cast<uint16_t>(hc);
                        use_fast_tbl = !overflow;
                        const uint32_t f_tb = *reinterpret_cast<const volatile uint32_t*>(l1_scr + 42504u + ((hc > 0u) ? ((hc - 1u) << 2) : 0u));
                        asm volatile("addi zero, %0, 0" :: "r"(f_tb) : "memory");
                    }
                }
                if (single_pass) {
                    cached_n_hit = n_hit;
                    hit_cached = true;
                }
            }

            uint32_t cur_tiles = cur_mt * n_slots;
            cb_reserve_back(cb_in0, cur_tiles);
            uint32_t l1_d = get_write_ptr(cb_in0);
            uint32_t l1_w = 0u;
            if constexpr (do_weight != 0u) {
                cb_reserve_back(cb_wt, cur_tiles);
                l1_w = get_write_ptr(cb_wt);
                uint32_t* w32_init = reinterpret_cast<uint32_t*>(l1_w);
                uint32_t w32_cnt = cur_tiles << 9;
                for (uint32_t i = 0u; i < w32_cnt; ++i) {
                    w32_init[i] = 0u;
                }
            }

            if (!use_fast_tbl) {
                for (uint32_t i = 0u; i < cur_toks; ++i) {
                    slot_cnt[i] = 0u;
                }
            }

            const uint32_t batch_lim = is_bfp8 ? ((reuse_route != 0u) ? 64u : 32u) : ((reuse_route != 0u) ? 32u : 16u);
            const uint32_t buf_stride = batch_lim * d_tb;
            uint32_t cur_hi = 0u;
            uint32_t cur_cnt = (n_hit >= batch_lim) ? batch_lim : n_hit;
            uint32_t buf_idx = 0u;
            for (uint32_t k = 0u; k < cur_cnt; ++k) {
                noc_async_read_page(static_cast<uint32_t>(hit_bi[k]) * 64u + core_idx, d_acc, l1_tmp_base + k * d_tb);
            }

            while (cur_cnt > 0u) {
                noc_async_read_barrier();
                uint32_t nxt_hi = cur_hi + cur_cnt;
                uint32_t nxt_cnt = (nxt_hi < n_hit) ? ((n_hit - nxt_hi >= batch_lim) ? batch_lim : (n_hit - nxt_hi)) : 0u;
                uint32_t nxt_buf = 1u - buf_idx;
                uint32_t nxt_base = l1_tmp_base + (nxt_buf ? buf_stride : 0u);
                for (uint32_t k = 0u; k < nxt_cnt; ++k) {
                    noc_async_read_page(static_cast<uint32_t>(hit_bi[nxt_hi + k]) * 64u + core_idx, d_acc, nxt_base + k * d_tb);
                }

                if constexpr (do_weight == 0u) {
                    cb_reserve_back(cb_sync_go, 1u);
                    volatile uint32_t* msg = reinterpret_cast<volatile uint32_t*>(get_write_ptr(cb_sync_go));
                    msg[0] = l1_d;
                    msg[1] = t_lo;
                    msg[2] = t_mid;
                    msg[3] = t_hi;
                    msg[4] = cur_hi;
                    msg[5] = cur_cnt;
                    msg[6] = buf_idx | (use_fast_tbl ? 2u : 0u) | ((reuse_route != 0u) ? 4u : 0u);
                    msg[7] = n_slots;
                    msg[8] = cur_mt;
                    msg[9] = cur_toks;
                    const uint32_t f_m = msg[9];
                    asm volatile("addi zero, %0, 0" :: "r"(f_m) : "memory");
                    cb_push_back(cb_sync_go, 1u);
                }

                uint32_t cur_base = l1_tmp_base + (buf_idx ? buf_stride : 0u);
                if (use_fast_tbl) {
                    if (is_bfp8) {
                        for (uint32_t k = 0u; k < cur_cnt; ++k) {
                            uint32_t h = cur_hi + k;
                            uint32_t e0 = lo_off[h];
                            uint32_t e1 = lo_off[h + 1u];
                            if (e0 == e1) {
                                continue;
                            }
                            const uint8_t* s8 = reinterpret_cast<const uint8_t*>(cur_base + mul1088_r(k));
                            for (uint32_t e = e0; e < e1; ++e) {
                                uint32_t pk = lo_ent[e];
                                uint8_t* d8 = reinterpret_cast<uint8_t*>(l1_d + mul1088_r((pk >> 5) & 0x7FFu));
                                scatter_row_bfp8(s8, pk >> 16, d8, pk & 31u);
                            }
                        }
                    } else {
                        for (uint32_t k = 0u; k < cur_cnt; ++k) {
                            uint32_t h = cur_hi + k;
                            uint32_t e0 = lo_off[h];
                            uint32_t e1 = lo_off[h + 1u];
                            if (e0 == e1) {
                                continue;
                            }
                            const uint32_t* s32 = reinterpret_cast<const uint32_t*>(cur_base + (k << 11));
                            for (uint32_t e = e0; e < e1; ++e) {
                                uint32_t pk = lo_ent[e];
                                uint32_t* d32 = reinterpret_cast<uint32_t*>(l1_d + ((pk & 0xFFE0u) << 6));
                                scatter_row_bf16(s32, pk >> 16, d32, pk & 31u);
                            }
                        }
                    }
                } else {
                    const bool is_mt1 = (mt == 1u);
                    for (uint32_t k = 0u; k < cur_cnt; ++k) {
                        const BhBucketMeta& bm = route->buckets[hit_bi[cur_hi + k]];
                        uint32_t cnt = bm.cnt;
                        if (cnt > 32u) {
                            cnt = 32u;
                        }
                        if (cnt == 0u || bm.tok[0] >= t_mid) {
                            continue;
                        }
                        const uint32_t s_addr = cur_base + k * d_tb;
                        for (uint32_t r = 0u; r < cnt; ++r) {
                            uint32_t tok = bm.tok[r];
                            if (tok < t_lo) {
                                continue;
                            }
                            if (tok >= t_mid) {
                                break;
                            }
                            uint32_t rel = tok - t_lo;
                            uint32_t s = slot_cnt[rel];
                            if (s >= n_slots) {
                                continue;
                            }
                            slot_cnt[rel] = static_cast<uint8_t>(s + 1u);
                            uint32_t tm_rel = rel >> 5;
                            uint32_t tr = rel & 31u;
                            uint32_t tile_idx = (n_slots == 8u) ? ((tm_rel << 3) + s) : (tm_rel * n_slots + s);
                            if (is_bfp8) {
                                scatter_row_bfp8(reinterpret_cast<const uint8_t*>(s_addr), is_mt1 ? tok : r, reinterpret_cast<uint8_t*>(l1_d + tile_idx * 1088u), tr);
                            } else {
                                scatter_row_bf16(reinterpret_cast<const uint32_t*>(s_addr), is_mt1 ? tok : r, reinterpret_cast<uint32_t*>(l1_d + (tile_idx << 11)), tr);
                            }
                            if constexpr (do_weight != 0u) {
                                uint16_t* w16 = reinterpret_cast<uint16_t*>(l1_w + (tile_idx << 11));
                                w16[bh_tile_elem_off(tr, 0u)] = bm.wt_bf16[r];
                            }
                        }
                    }
                }

                if constexpr (do_weight == 0u) {
                    cb_wait_front(cb_sync_done, 1u);
                    cb_pop_front(cb_sync_done, 1u);
                }

                cur_hi = nxt_hi;
                cur_cnt = nxt_cnt;
                buf_idx = nxt_buf;
            }

            if constexpr (do_weight == 0u) {
                cb_reserve_back(cb_sync_go, 1u);
                volatile uint32_t* msg = reinterpret_cast<volatile uint32_t*>(get_write_ptr(cb_sync_go));
                msg[0] = l1_d;
                msg[1] = t_lo;
                msg[2] = t_mid;
                msg[3] = t_hi;
                msg[4] = 0u;
                msg[5] = 0u;
                msg[6] = 0u;
                msg[7] = n_slots;
                msg[8] = cur_mt;
                msg[9] = cur_toks;
                const uint32_t f_m2 = msg[9];
                asm volatile("addi zero, %0, 0" :: "r"(f_m2) : "memory");
                cb_push_back(cb_sync_go, 1u);
            }

            uint32_t lo_total_rows = (do_weight == 0u) ? (mid_mt << 5) : (cur_mt << 5);
            for (uint32_t rel = 0u; rel < lo_toks; ++rel) {
                uint32_t sc = slot_cnt[rel];
                if (sc < n_slots) {
                    uint32_t tm_rel = rel >> 5;
                    uint32_t tr = rel & 31u;
                    for (uint32_t s = sc; s < n_slots; ++s) {
                        uint32_t tile_idx = (n_slots == 8u) ? ((tm_rel << 3) + s) : (tm_rel * n_slots + s);
                        if (is_bfp8) {
                            zero_row_bfp8(reinterpret_cast<uint8_t*>(l1_d + tile_idx * 1088u), tr);
                        } else {
                            zero_row_bf16(reinterpret_cast<uint32_t*>(l1_d + (tile_idx << 11)), tr);
                        }
                        if constexpr (do_weight != 0u) {
                            uint16_t* w16 = reinterpret_cast<uint16_t*>(l1_w + (tile_idx << 11));
                            w16[bh_tile_elem_off(tr, 0u)] = 0u;
                        }
                    }
                }
            }
            for (uint32_t rel = lo_toks; rel < lo_total_rows; ++rel) {
                uint32_t tm_rel = rel >> 5;
                uint32_t tr = rel & 31u;
                for (uint32_t s = 0u; s < n_slots; ++s) {
                    uint32_t tile_idx = (n_slots == 8u) ? ((tm_rel << 3) + s) : (tm_rel * n_slots + s);
                    if (is_bfp8) {
                        zero_row_bfp8(reinterpret_cast<uint8_t*>(l1_d + tile_idx * 1088u), tr);
                    } else {
                        zero_row_bf16(reinterpret_cast<uint32_t*>(l1_d + (tile_idx << 11)), tr);
                    }
                    if constexpr (do_weight != 0u) {
                        uint16_t* w16 = reinterpret_cast<uint16_t*>(l1_w + (tile_idx << 11));
                        w16[bh_tile_elem_off(tr, 0u)] = 0u;
                    }
                }
            }

            if constexpr (do_weight == 0u) {
                cb_wait_front(cb_sync_done, 1u);
                cb_pop_front(cb_sync_done, 1u);
            }

            const uint32_t f_d = *reinterpret_cast<const volatile uint32_t*>(l1_d + cur_tiles * d_tb - 4u);
            asm volatile("addi zero, %0, 0" :: "r"(f_d) : "memory");
            cb_push_back(cb_in0, cur_tiles);
            if constexpr (do_weight != 0u) {
                cb_push_back(cb_wt, cur_tiles);
            }
            cb_pos += cur_mt;
            if (cb_pos >= chunk_mt) {
                cb_pos = 0u;
            }
            tm0 += cur_mt;
        }
    }
    noc_async_write_barrier();
    noc_async_atomic_barrier();
}
