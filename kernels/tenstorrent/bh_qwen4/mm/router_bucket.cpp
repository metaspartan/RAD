#include <cstdint>
#include "api/dataflow/dataflow_api.h"
#include "../bh_qwen4_layout.hpp"

static inline float bf16_to_f32(uint16_t u) {
    uint32_t bits = static_cast<uint32_t>(u) << 16;
    float f;
    __builtin_memcpy(&f, &bits, 4);
    return f;
}

static inline uint16_t f32_to_bf16(float f) {
    uint32_t bits;
    __builtin_memcpy(&bits, &f, 4);
    if ((bits & 0x7F800000u) == 0x7F800000u) {
        return static_cast<uint16_t>(bits >> 16);
    }
    uint32_t lsb = (bits >> 16) & 1u;
    bits += 0x7FFFu + lsb;
    return static_cast<uint16_t>(bits >> 16);
}

static inline float expf_nonpos(float x) {
    if (!(x > -88.0f)) {
        return 0.0f;
    }
    float t = x * 1.4426950408889634f;
    int32_t k = static_cast<int32_t>(t - 0.5f);
    if (static_cast<float>(k) > t) {
        --k;
    }
    if (static_cast<float>(k + 1) <= t) {
        ++k;
    }
    float r = x - static_cast<float>(k) * 0.6931471805599453f;
    float p = 1.0f + r * (1.0f + r * (0.5f + r * (0.16666667f + r * 0.041666668f)));
    int32_t e = k + 127;
    if (e <= 0) {
        return 0.0f;
    }
    uint32_t ebits = static_cast<uint32_t>(e) << 23;
    float exp2_k;
    __builtin_memcpy(&exp2_k, &ebits, 4);
    return p * exp2_k;
}

static inline void find_row_top8(
    uint32_t l1_logits,
    uint32_t r,
    uint16_t* out_ids,
    uint16_t* out_wts
) {
    uint32_t top_id[8];
    int32_t top_key[8];
    uint16_t top_u[8];
    for (uint32_t i = 0u; i < 8u; ++i) {
        top_id[i] = 0xFFFFu;
        top_key[i] = -0x7FFFFFFF;
        top_u[i] = 0xFF80u;
    }
    int32_t thresh = -0x7FFFFFFF;
    uint32_t f0_off = ((r >> 4) << 9) + ((r & 15u) << 4);
    uint32_t f1_off = f0_off + 256u;
    for (uint32_t ti = 0u; ti < 8u; ++ti) {
        const uint16_t* tile = reinterpret_cast<const uint16_t*>(l1_logits + (ti << 11));
        const uint32_t* row0 = reinterpret_cast<const uint32_t*>(tile + f0_off);
        const uint32_t* row1 = reinterpret_cast<const uint32_t*>(tile + f1_off);
        uint32_t e_base = ti << 5;
        for (uint32_t p = 0u; p < 8u; ++p) {
            uint32_t w = row0[p];
            uint16_t u0 = static_cast<uint16_t>(w & 0xFFFFu);
            int32_t k0 = bh_bf16_sort_key(u0);
            if (k0 > thresh) {
                uint32_t pos = 7u;
                while (pos > 0u && k0 > top_key[pos - 1u]) {
                    top_id[pos] = top_id[pos - 1u];
                    top_key[pos] = top_key[pos - 1u];
                    top_u[pos] = top_u[pos - 1u];
                    --pos;
                }
                top_id[pos] = e_base + (p << 1);
                top_key[pos] = k0;
                top_u[pos] = u0;
                thresh = top_key[7];
            }
            uint16_t u1 = static_cast<uint16_t>(w >> 16);
            int32_t k1 = bh_bf16_sort_key(u1);
            if (k1 > thresh) {
                uint32_t pos = 7u;
                while (pos > 0u && k1 > top_key[pos - 1u]) {
                    top_id[pos] = top_id[pos - 1u];
                    top_key[pos] = top_key[pos - 1u];
                    top_u[pos] = top_u[pos - 1u];
                    --pos;
                }
                top_id[pos] = e_base + (p << 1) + 1u;
                top_key[pos] = k1;
                top_u[pos] = u1;
                thresh = top_key[7];
            }
        }
        for (uint32_t p = 0u; p < 8u; ++p) {
            uint32_t w = row1[p];
            uint16_t u0 = static_cast<uint16_t>(w & 0xFFFFu);
            int32_t k0 = bh_bf16_sort_key(u0);
            if (k0 > thresh) {
                uint32_t pos = 7u;
                while (pos > 0u && k0 > top_key[pos - 1u]) {
                    top_id[pos] = top_id[pos - 1u];
                    top_key[pos] = top_key[pos - 1u];
                    top_u[pos] = top_u[pos - 1u];
                    --pos;
                }
                top_id[pos] = e_base + 16u + (p << 1);
                top_key[pos] = k0;
                top_u[pos] = u0;
                thresh = top_key[7];
            }
            uint16_t u1 = static_cast<uint16_t>(w >> 16);
            int32_t k1 = bh_bf16_sort_key(u1);
            if (k1 > thresh) {
                uint32_t pos = 7u;
                while (pos > 0u && k1 > top_key[pos - 1u]) {
                    top_id[pos] = top_id[pos - 1u];
                    top_key[pos] = top_key[pos - 1u];
                    top_u[pos] = top_u[pos - 1u];
                    --pos;
                }
                top_id[pos] = e_base + 16u + (p << 1) + 1u;
                top_key[pos] = k1;
                top_u[pos] = u1;
                thresh = top_key[7];
            }
        }
    }
    float fv[8];
    for (uint32_t i = 0u; i < 8u; ++i) {
        fv[i] = bf16_to_f32(top_u[i]);
    }
    float max_v = fv[0];
    float w[8];
    float sum = 0.0f;
    for (uint32_t i = 0u; i < 8u; ++i) {
        float ew = expf_nonpos(fv[i] - max_v);
        w[i] = ew;
        sum += ew;
    }
    float inv = (sum > 0.0f) ? (1.0f / sum) : 0.125f;
    for (uint32_t i = 0u; i < 8u; ++i) {
        out_ids[i] = static_cast<uint16_t>(top_id[i]);
        out_wts[i] = f32_to_bf16(w[i] * inv);
    }
}

template <uint32_t MODE>
static inline void run_router_bucket() {
    constexpr uint32_t ctrl_page_bytes = static_cast<uint32_t>(sizeof(BhCtrlHeader));
    constexpr uint32_t route_page_bytes = static_cast<uint32_t>(sizeof(BhRouteMeta));

    if constexpr (MODE == 1u) {
        constexpr auto c_args = TensorAccessorArgs<(MODE - 1u) + 1u>();
        constexpr auto l_args = TensorAccessorArgs<c_args.next_compile_time_args_offset()>();
        constexpr auto t_args = TensorAccessorArgs<l_args.next_compile_time_args_offset()>();
        uint32_t ctrl_addr = get_arg_val<uint32_t>(0);
        uint32_t logits_addr = get_arg_val<uint32_t>(1);
        uint32_t top8_addr = get_arg_val<uint32_t>(2);
        uint32_t start_tm = get_arg_val<uint32_t>(3);
        uint32_t num_tm = get_arg_val<uint32_t>(4);
        uint32_t m_tokens_override = get_arg_val<uint32_t>(5);
        uint32_t router_nt = get_arg_val<uint32_t>(6);

        const auto c_acc = TensorAccessor(c_args, ctrl_addr, ctrl_page_bytes);
        const auto l_acc = TensorAccessor(l_args, logits_addr, 2048u);
        const auto t_acc = TensorAccessor(t_args, top8_addr, BH_ROUTER_TOP8_PAGE);

        uint32_t l1_ctrl = get_write_ptr(tt::CBIndex::c_0);
        uint32_t l1_logits = get_write_ptr(tt::CBIndex::c_1);
        uint32_t l1_out = get_write_ptr(tt::CBIndex::c_16);
        constexpr tt::CBIndex cb_sync = tt::CBIndex::c_2;
        constexpr tt::CBIndex cb_done = tt::CBIndex::c_3;

        noc_async_read(c_acc.get_noc_addr(0u), l1_ctrl, 64u);
        noc_async_read_barrier();

        const BhCtrlHeader* ctrl = reinterpret_cast<const BhCtrlHeader*>(l1_ctrl);
        uint32_t m_tokens = (m_tokens_override != 0u) ? m_tokens_override : ctrl->m_tokens;
        if (m_tokens > BH_MAX_M_PF) {
            m_tokens = BH_MAX_M_PF;
        }
        uint32_t end_tm = start_tm + num_tm;
        for (uint32_t tm = start_tm; tm < end_tm; ++tm) {
            uint32_t t0 = tm << 5;
            uint32_t r_cnt = (t0 < m_tokens) ? (m_tokens - t0) : 0u;
            if (r_cnt > 32u) {
                r_cnt = 32u;
            }
            if (r_cnt > 0u) {
                uint32_t base_tile = tm * router_nt;
                for (uint32_t ti = 0u; ti < 8u; ++ti) {
                    noc_async_read_page(base_tile + ti, l_acc, l1_logits + (ti << 11));
                }
                noc_async_read_barrier();
            }
            cb_reserve_back(cb_sync, 1u);
            *reinterpret_cast<volatile uint32_t*>(get_write_ptr(cb_sync)) = r_cnt;
            asm volatile("fence rw, rw" ::: "memory");
            cb_push_back(cb_sync, 1u);

            if (r_cnt > 0u) {
                uint32_t* out32 = reinterpret_cast<uint32_t*>(l1_out);
                for (uint32_t i = r_cnt * 8u; i < 256u; ++i) {
                    out32[i] = 0x0000FFFFu;
                }
                uint32_t rr_end = (r_cnt < 16u) ? r_cnt : 16u;
                for (uint32_t rr = 0u; rr < rr_end; ++rr) {
                    uint16_t ids[8];
                    uint16_t wts[8];
                    find_row_top8(l1_logits, rr, ids, wts);
                    uint32_t* dst = out32 + (rr << 3);
                    for (uint32_t i = 0u; i < 8u; ++i) {
                        dst[i] = static_cast<uint32_t>(ids[i]) | (static_cast<uint32_t>(wts[i]) << 16);
                    }
                }
            }
            cb_wait_front(cb_done, 1u);
            cb_pop_front(cb_done, 1u);
            if (r_cnt > 0u) {
                noc_async_write_page(tm, t_acc, l1_out);
                noc_async_writes_flushed();
            }
        }
        noc_async_write_barrier();
    } else if constexpr (MODE == 3u) {
        uint32_t num_tm = get_arg_val<uint32_t>(0);
        uint32_t l1_logits = get_write_ptr(tt::CBIndex::c_1);
        uint32_t l1_out = get_write_ptr(tt::CBIndex::c_16);
        constexpr tt::CBIndex cb_sync = tt::CBIndex::c_2;
        constexpr tt::CBIndex cb_done = tt::CBIndex::c_3;
        uint32_t* out32 = reinterpret_cast<uint32_t*>(l1_out);
        for (uint32_t k = 0u; k < num_tm; ++k) {
            cb_wait_front(cb_sync, 1u);
            uint32_t r_cnt = *reinterpret_cast<volatile uint32_t*>(get_read_ptr(cb_sync));
            cb_pop_front(cb_sync, 1u);
            for (uint32_t rr = 16u; rr < r_cnt; ++rr) {
                uint16_t ids[8];
                uint16_t wts[8];
                find_row_top8(l1_logits, rr, ids, wts);
                uint32_t* dst = out32 + (rr << 3);
                for (uint32_t i = 0u; i < 8u; ++i) {
                    dst[i] = static_cast<uint32_t>(ids[i]) | (static_cast<uint32_t>(wts[i]) << 16);
                }
            }
            asm volatile("fence rw, rw" ::: "memory");
            cb_reserve_back(cb_done, 1u);
            cb_push_back(cb_done, 1u);
        }
    } else if constexpr (MODE == 2u) {
        constexpr auto c_args = TensorAccessorArgs<(MODE - 2u) + 1u>();
        constexpr auto t_args = TensorAccessorArgs<c_args.next_compile_time_args_offset()>();
        constexpr auto r_args = TensorAccessorArgs<t_args.next_compile_time_args_offset()>();
        uint32_t ctrl_addr = get_arg_val<uint32_t>(0);
        uint32_t top8_addr = get_arg_val<uint32_t>(1);
        uint32_t route_addr = get_arg_val<uint32_t>(2);
        uint32_t has_shared = get_arg_val<uint32_t>(3);
        uint32_t m_tokens_override = get_arg_val<uint32_t>(4);
        uint32_t worker_id = get_arg_val<uint32_t>(5);
        uint32_t n_workers = get_arg_val<uint32_t>(6);
        uint32_t mx0 = get_arg_val<uint32_t>(7);
        uint32_t my0 = get_arg_val<uint32_t>(8);
        uint32_t mx1 = get_arg_val<uint32_t>(9);
        uint32_t my1 = get_arg_val<uint32_t>(10);
        uint32_t c0_x = get_arg_val<uint32_t>(11);
        uint32_t c0_y = get_arg_val<uint32_t>(12);
        uint32_t sem_in_id = get_arg_val<uint32_t>(13);
        uint32_t sem_out_id = get_arg_val<uint32_t>(14);
        uint32_t sem_valid_id = get_arg_val<uint32_t>(15);

        const auto c_acc = TensorAccessor(c_args, ctrl_addr, ctrl_page_bytes);
        const auto t_acc = TensorAccessor(t_args, top8_addr, BH_ROUTER_TOP8_PAGE);
        const auto r_acc = TensorAccessor(r_args, route_addr, route_page_bytes);

        uint32_t l1_ctrl = get_write_ptr(tt::CBIndex::c_0);
        uint32_t l1_top8 = get_write_ptr(tt::CBIndex::c_1);
        uint32_t l1_scr = get_write_ptr(tt::CBIndex::c_2);
        uint32_t l1_route = get_write_ptr(tt::CBIndex::c_16);
        uint32_t l1_sync = get_write_ptr(tt::CBIndex::c_3);

        uint32_t sem_in_addr = get_semaphore(sem_in_id);
        uint32_t sem_out_addr = get_semaphore(sem_out_id);
        uint32_t sem_valid_addr = get_semaphore(sem_valid_id);
        volatile tt_l1_ptr uint32_t* sem_in_ptr = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(sem_in_addr);
        volatile tt_l1_ptr uint32_t* sem_out_ptr = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(sem_out_addr);
        uint64_t c0_sem_in_noc = get_noc_addr(c0_x, c0_y, sem_in_addr);
        uint32_t n_dests = (n_workers > 1u) ? (n_workers - 1u) : 0u;
        uint64_t sem_out_mcast = get_noc_multicast_addr(mx0, my0, mx1, my1, sem_out_addr);

        uint32_t m_tokens = 0u;
        if (worker_id == 0u) {
            noc_async_read(c_acc.get_noc_addr(0u), l1_ctrl, 64u);
            noc_async_read_barrier();
            const BhCtrlHeader* ctrl = reinterpret_cast<const BhCtrlHeader*>(l1_ctrl);
            m_tokens = (m_tokens_override != 0u) ? m_tokens_override : ctrl->m_tokens;
            if (m_tokens > BH_MAX_M_PF) {
                m_tokens = BH_MAX_M_PF;
            }
            const uint32_t n_tm = (m_tokens + 31u) >> 5;
            for (uint32_t tm = 0u; tm < n_tm; ++tm) {
                noc_async_read_page(tm, t_acc, l1_top8 + (tm << 10));
            }
            noc_async_read_barrier();
            if (n_dests > 0u) {
                noc_semaphore_wait(sem_in_ptr, n_dests);
                noc_semaphore_set(sem_in_ptr, 0u);
                noc_async_write_multicast(l1_ctrl, get_noc_multicast_addr(mx0, my0, mx1, my1, l1_ctrl), 64u, n_dests);
                noc_async_write_multicast(l1_top8, get_noc_multicast_addr(mx0, my0, mx1, my1, l1_top8), n_tm << 10, n_dests);
                noc_semaphore_set_multicast(sem_valid_addr, sem_out_mcast, n_dests);
                noc_async_writes_flushed();
            }
        } else {
            noc_semaphore_set(sem_out_ptr, 0u);
            noc_semaphore_inc(c0_sem_in_noc, 1u);
            noc_semaphore_wait(sem_out_ptr, 1u);
            const BhCtrlHeader* ctrl = reinterpret_cast<const BhCtrlHeader*>(l1_ctrl);
            m_tokens = (m_tokens_override != 0u) ? m_tokens_override : ctrl->m_tokens;
            if (m_tokens > BH_MAX_M_PF) {
                m_tokens = BH_MAX_M_PF;
            }
        }

        const uint32_t exp_per_w = BH_N_EXPERTS / n_workers;
        const uint32_t e_begin = worker_id * exp_per_w;
        const uint32_t e_cnt_w = exp_per_w;

        uint32_t* exp_cnt = reinterpret_cast<uint32_t*>(l1_scr);
        BhBucketMeta** cur_ptr = reinterpret_cast<BhBucketMeta**>(exp_cnt + 40u);
        BhBucketMeta** end_ptr = cur_ptr + 40u;
        uint32_t* cur_cnt = reinterpret_cast<uint32_t*>(end_ptr + 40u);
        for (uint32_t le = 0u; le < e_cnt_w; ++le) {
            exp_cnt[le] = 0u;
            cur_ptr[le] = nullptr;
            end_ptr[le] = nullptr;
            cur_cnt[le] = 0u;
        }

        const uint32_t* top8_u32 = reinterpret_cast<const uint32_t*>(l1_top8);
        const uint32_t total_pairs = m_tokens << 3;
        for (uint32_t p = 0u; p < total_pairs; p += 4u) {
            uint32_t d0 = (top8_u32[p + 0u] & 0xFFFFu) - e_begin;
            uint32_t d1 = (top8_u32[p + 1u] & 0xFFFFu) - e_begin;
            uint32_t d2 = (top8_u32[p + 2u] & 0xFFFFu) - e_begin;
            uint32_t d3 = (top8_u32[p + 3u] & 0xFFFFu) - e_begin;
            if (d0 < e_cnt_w) ++exp_cnt[d0];
            if (d1 < e_cnt_w) ++exp_cnt[d1];
            if (d2 < e_cnt_w) ++exp_cnt[d2];
            if (d3 < e_cnt_w) ++exp_cnt[d3];
        }

        BhRouteMeta* my_route = reinterpret_cast<BhRouteMeta*>(l1_route);
        BhExpGroup* my_grps = my_route->exp_groups;
        BhBucketMeta* my_bks = my_route->buckets;
        uint32_t my_ng = 0u;
        uint32_t my_nb = 0u;
        const uint32_t max_local_b = (worker_id == 0u) ? BH_MAX_BUCKETS : 240u;

        for (uint32_t le = 0u; le < e_cnt_w; ++le) {
            uint32_t ec = exp_cnt[le];
            if (ec == 0u) {
                continue;
            }
            uint32_t nb = (ec + 31u) >> 5;
            if (my_nb + nb > max_local_b) {
                nb = (my_nb < max_local_b) ? (max_local_b - my_nb) : 0u;
            }
            if (nb == 0u) {
                break;
            }
            uint32_t b0 = my_nb;
            uint32_t g = my_ng++;
            my_grps[g].exp = static_cast<uint16_t>(e_begin + le);
            my_grps[g].b_start = static_cast<uint16_t>(b0);
            my_grps[g].b_cnt = static_cast<uint16_t>(nb);
            my_grps[g].pad = 0u;
            BhBucketMeta* bp = &my_bks[b0];
            cur_ptr[le] = bp;
            end_ptr[le] = bp + nb;
            cur_cnt[le] = 0u;
            for (uint32_t m = 0u; m < nb; ++m) {
                bp[m].exp = static_cast<uint16_t>(e_begin + le);
                bp[m].cnt = 0u;
            }
            my_nb += nb;
        }

        for (uint32_t tok = 0u; tok < m_tokens; ++tok) {
            const uint32_t* row = top8_u32 + (tok << 3);
            uint16_t t_idx = static_cast<uint16_t>(tok);
            for (uint32_t i = 0u; i < 8u; ++i) {
                uint32_t packed = row[i];
                uint32_t le = (packed & 0xFFFFu) - e_begin;
                if (le >= e_cnt_w) {
                    continue;
                }
                BhBucketMeta* bm = cur_ptr[le];
                if (!bm) {
                    continue;
                }
                uint32_t pos = cur_cnt[le];
                bm->tok[pos] = t_idx;
                bm->wt_bf16[pos] = static_cast<uint16_t>(packed >> 16);
                ++pos;
                if (pos == 32u) {
                    bm->cnt = 32u;
                    ++bm;
                    cur_ptr[le] = (bm < end_ptr[le]) ? bm : nullptr;
                    cur_cnt[le] = 0u;
                } else {
                    cur_cnt[le] = pos;
                }
            }
        }
        for (uint32_t le = 0u; le < e_cnt_w; ++le) {
            BhBucketMeta* bm = cur_ptr[le];
            if (bm && cur_cnt[le] != 0u) {
                bm->cnt = static_cast<uint16_t>(cur_cnt[le]);
            }
        }

        volatile uint32_t* sync_u32 = reinterpret_cast<volatile uint32_t*>(l1_sync);
        if (worker_id == 0u) {
            sync_u32[0] = my_ng;
            sync_u32[1] = my_nb;
            if (n_dests > 0u) {
                noc_semaphore_wait(sem_in_ptr, n_dests);
                noc_semaphore_set(sem_in_ptr, 0u);
            }
            uint32_t tot_ng = my_ng;
            uint32_t tot_nb = my_nb;
            sync_u32[32] = 0u;
            sync_u32[33] = 0u;
            for (uint32_t w = 1u; w < n_workers; ++w) {
                uint32_t wng = sync_u32[w * 4u + 0u];
                uint32_t wnb = sync_u32[w * 4u + 1u];
                if (tot_nb + wnb > BH_MAX_BUCKETS) {
                    wnb = (tot_nb < BH_MAX_BUCKETS) ? (BH_MAX_BUCKETS - tot_nb) : 0u;
                }
                sync_u32[32u + w * 4u + 0u] = tot_ng;
                sync_u32[32u + w * 4u + 1u] = tot_nb;
                sync_u32[w * 4u + 1u] = wnb;
                tot_ng += wng;
                tot_nb += wnb;
            }
            if (n_dests > 0u) {
                noc_async_write_multicast(l1_sync, get_noc_multicast_addr(mx0, my0, mx1, my1, l1_sync), 256u, n_dests);
                noc_semaphore_set_multicast(sem_valid_addr, sem_out_mcast, n_dests);
                noc_async_writes_flushed();
                noc_semaphore_wait(sem_in_ptr, n_dests);
                noc_semaphore_set(sem_in_ptr, 0u);
            }

            my_route->n_buckets = tot_nb;
            my_route->m_tokens = m_tokens;
            my_route->has_shared = (has_shared != 0u) ? 1u : 0u;
            my_route->n_exp_groups = tot_ng;

            if (has_shared != 0u) {
                uint32_t b0 = my_route->n_buckets;
                uint32_t nb = 0u;
                for (uint32_t t = 0u; t < m_tokens; t += 32u) {
                    if (my_route->n_buckets >= BH_MAX_BUCKETS) {
                        break;
                    }
                    uint32_t cnt = m_tokens - t;
                    if (cnt > 32u) {
                        cnt = 32u;
                    }
                    uint32_t bi = my_route->n_buckets++;
                    ++nb;
                    my_route->buckets[bi].exp = static_cast<uint16_t>(BH_N_EXPERTS);
                    my_route->buckets[bi].cnt = static_cast<uint16_t>(cnt);
                    for (uint32_t r = 0u; r < cnt; ++r) {
                        my_route->buckets[bi].tok[r] = static_cast<uint16_t>(t + r);
                        my_route->buckets[bi].wt_bf16[r] = 0x3F80u;
                    }
                }
                if (nb > 0u && my_route->n_exp_groups < BH_MAX_EXP_GROUPS) {
                    uint32_t g = my_route->n_exp_groups++;
                    my_route->exp_groups[g].exp = static_cast<uint16_t>(BH_N_EXPERTS);
                    my_route->exp_groups[g].b_start = static_cast<uint16_t>(b0);
                    my_route->exp_groups[g].b_cnt = static_cast<uint16_t>(nb);
                    my_route->exp_groups[g].pad = 0u;
                }
            }

            uint32_t wbytes = (BH_ROUTE_GRP_BYTES + my_route->n_buckets * static_cast<uint32_t>(sizeof(BhBucketMeta)) + 63u) & ~63u;
            if (wbytes > route_page_bytes) {
                wbytes = route_page_bytes;
            }
            noc_async_write(l1_route, r_acc.get_noc_addr(0u), wbytes);
            noc_async_write_barrier();
        } else {
            sync_u32[worker_id * 4u + 0u] = my_ng;
            sync_u32[worker_id * 4u + 1u] = my_nb;
            noc_semaphore_set(sem_out_ptr, 0u);
            noc_async_write(l1_sync + worker_id * 16u, get_noc_addr(c0_x, c0_y, l1_sync + worker_id * 16u), 16u);
            noc_async_write_barrier();
            noc_semaphore_inc(c0_sem_in_noc, 1u);
            noc_semaphore_wait(sem_out_ptr, 1u);

            uint32_t g_off = sync_u32[32u + worker_id * 4u + 0u];
            uint32_t b_off = sync_u32[32u + worker_id * 4u + 1u];
            uint32_t allowed_nb = sync_u32[worker_id * 4u + 1u];
            if (allowed_nb < my_nb) {
                my_nb = allowed_nb;
            }
            for (uint32_t g = 0u; g < my_ng; ++g) {
                my_grps[g].b_start = static_cast<uint16_t>(my_grps[g].b_start + b_off);
            }
            if (my_ng > 0u) {
                uint32_t g_bytes = my_ng * static_cast<uint32_t>(sizeof(BhExpGroup));
                uint32_t dst_g = l1_route + 16u + g_off * static_cast<uint32_t>(sizeof(BhExpGroup));
                noc_async_write(l1_route + 16u, get_noc_addr(c0_x, c0_y, dst_g), g_bytes);
            }
            if (my_nb > 0u) {
                uint32_t b_bytes = my_nb * static_cast<uint32_t>(sizeof(BhBucketMeta));
                uint32_t dst_b = l1_route + BH_ROUTE_GRP_BYTES + b_off * static_cast<uint32_t>(sizeof(BhBucketMeta));
                noc_async_write(l1_route + BH_ROUTE_GRP_BYTES, get_noc_addr(c0_x, c0_y, dst_b), b_bytes);
            }
            noc_async_write_barrier();
            noc_semaphore_inc(c0_sem_in_noc, 1u);
        }
    } else {
        constexpr auto c_args = TensorAccessorArgs<(MODE - 0u) + 1u>();
        constexpr auto l_args = TensorAccessorArgs<c_args.next_compile_time_args_offset()>();
        constexpr auto r_args = TensorAccessorArgs<l_args.next_compile_time_args_offset()>();
        uint32_t ctrl_addr = get_arg_val<uint32_t>(0);
        uint32_t logits_addr = get_arg_val<uint32_t>(1);
        uint32_t route_addr = get_arg_val<uint32_t>(2);
        uint32_t has_shared = get_arg_val<uint32_t>(3);
        uint32_t m_tokens_override = get_arg_val<uint32_t>(4);
        uint32_t router_nt = get_arg_val<uint32_t>(5);

        const auto c_acc = TensorAccessor(c_args, ctrl_addr, ctrl_page_bytes);
        const auto l_acc = TensorAccessor(l_args, logits_addr, 2048u);
        const auto r_acc = TensorAccessor(r_args, route_addr, route_page_bytes);

        uint32_t l1_ctrl = get_write_ptr(tt::CBIndex::c_0);
        uint32_t l1_logits = get_write_ptr(tt::CBIndex::c_1);
        uint32_t l1_scr = get_write_ptr(tt::CBIndex::c_2);
        uint32_t l1_route = get_write_ptr(tt::CBIndex::c_16);

        noc_async_read(c_acc.get_noc_addr(0u), l1_ctrl, 64u);
        noc_async_read_barrier();

        const BhCtrlHeader* ctrl = reinterpret_cast<const BhCtrlHeader*>(l1_ctrl);
        uint32_t m_tokens = (m_tokens_override != 0u) ? m_tokens_override : ctrl->m_tokens;
        if (m_tokens > BH_MAX_M_PF) {
            m_tokens = BH_MAX_M_PF;
        }

        BhRouteMeta* route = reinterpret_cast<BhRouteMeta*>(l1_route);
        route->n_buckets = 0u;
        route->m_tokens = m_tokens;
        route->has_shared = (has_shared != 0u) ? 1u : 0u;
        route->n_exp_groups = 0u;

        uint32_t* cur_bucket = reinterpret_cast<uint32_t*>(l1_scr);
        for (uint32_t e = 0u; e <= BH_N_EXPERTS; ++e) {
            cur_bucket[e] = 0xFFFFFFFFu;
        }

        const uint32_t mt = (m_tokens + 31u) >> 5;
        for (uint32_t tm = 0u; tm < mt; ++tm) {
            uint32_t base_tile = tm * router_nt;
            for (uint32_t ti = 0u; ti < 8u; ++ti) {
                noc_async_read_page(base_tile + ti, l_acc, l1_logits + ti * 2048u);
            }
            noc_async_read_barrier();

            uint32_t t0 = tm << 5;
            uint32_t r_lim = m_tokens - t0;
            if (r_lim > 32u) {
                r_lim = 32u;
            }
            for (uint32_t r = 0u; r < r_lim; ++r) {
                uint16_t ids[8];
                uint16_t wts[8];
                find_row_top8(l1_logits, r, ids, wts);
                uint16_t t_idx = static_cast<uint16_t>(t0 + r);
                for (uint32_t i = 0u; i < 8u; ++i) {
                    uint32_t e = ids[i];
                    if (e >= BH_N_EXPERTS) {
                        continue;
                    }
                    uint32_t bi = cur_bucket[e];
                    if (bi == 0xFFFFFFFFu || route->buckets[bi].cnt >= 32u) {
                        if (route->n_buckets >= BH_MAX_BUCKETS) {
                            continue;
                        }
                        bi = route->n_buckets++;
                        cur_bucket[e] = bi;
                        route->buckets[bi].exp = static_cast<uint16_t>(e);
                        route->buckets[bi].cnt = 0u;
                    }
                    uint32_t pos = route->buckets[bi].cnt++;
                    route->buckets[bi].tok[pos] = t_idx;
                    route->buckets[bi].wt_bf16[pos] = wts[i];
                }
            }
        }

        if (has_shared != 0u) {
            for (uint32_t t = 0u; t < m_tokens; t += 32u) {
                if (route->n_buckets >= BH_MAX_BUCKETS) {
                    break;
                }
                uint32_t cnt = m_tokens - t;
                if (cnt > 32u) {
                    cnt = 32u;
                }
                uint32_t bi = route->n_buckets++;
                route->buckets[bi].exp = static_cast<uint16_t>(BH_N_EXPERTS);
                route->buckets[bi].cnt = static_cast<uint16_t>(cnt);
                for (uint32_t r = 0u; r < cnt; ++r) {
                    route->buckets[bi].tok[r] = static_cast<uint16_t>(t + r);
                    route->buckets[bi].wt_bf16[r] = 0x3F80u;
                }
            }
        }

        uint32_t ng = route->n_buckets;
        if (ng > BH_MAX_EXP_GROUPS) {
            ng = BH_MAX_EXP_GROUPS;
        }
        route->n_exp_groups = ng;
        for (uint32_t bi = 0u; bi < ng; ++bi) {
            route->exp_groups[bi].exp = route->buckets[bi].exp;
            route->exp_groups[bi].b_start = static_cast<uint16_t>(bi);
            route->exp_groups[bi].b_cnt = 1u;
            route->exp_groups[bi].pad = 0u;
        }

        uint32_t wbytes = (BH_ROUTE_GRP_BYTES + route->n_buckets * static_cast<uint32_t>(sizeof(BhBucketMeta)) + 63u) & ~63u;
        if (wbytes > route_page_bytes) {
            wbytes = route_page_bytes;
        }
        noc_async_write(l1_route, r_acc.get_noc_addr(0u), wbytes);
        noc_async_write_barrier();
    }
}

void kernel_main() {
    constexpr uint32_t mode = get_compile_time_arg_val(0);
    run_router_bucket<mode>();
}
