#include <cstdint>
#include "api/dataflow/dataflow_api.h"
#include "../bh_qwen4_layout.hpp"

static FORCE_INLINE void bh_mcast_write(uint32_t src, uint64_t dst, uint32_t bytes, uint32_t dests) {
    uint32_t off = 0u;
    while (off < bytes) {
        uint32_t chk = bytes - off;
        if (chk > NOC_MAX_BURST_SIZE) {
            chk = NOC_MAX_BURST_SIZE;
        }
        ncrisc_noc_fast_write_any_len<noc_mode>(
            noc_index, write_cmd_buf, src + off, dst + off, chk,
            NOC_MULTICAST_WRITE_VC, true, false, dests, false
        );
        off += chk;
    }
}

static FORCE_INLINE void bh_mcast_flag(uint32_t src, uint64_t dst, uint32_t dests) {
    ncrisc_noc_fast_write_any_len<noc_mode>(
        noc_index, write_reg_cmd_buf, src, dst, 4u,
        NOC_MULTICAST_WRITE_VC, true, false, dests, false
    );
}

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
    int32_t k = static_cast<int32_t>(t);
    if (static_cast<float>(k) > t) {
        --k;
    }
    float r = x - static_cast<float>(k) * 0.6931471805599453f;
    float p = 1.0f + r * (1.0f + r * (0.5f + r * 0.16666667f));
    int32_t e = k + 127;
    if (e <= 0) {
        return 0.0f;
    }
    uint32_t ebits = static_cast<uint32_t>(e) << 23;
    float exp2_k;
    __builtin_memcpy(&exp2_k, &ebits, 4);
    return p * exp2_k;
}

static inline uint32_t bf16_ukey(uint32_t u) {
    uint32_t mask = static_cast<uint32_t>(-static_cast<int32_t>(u >> 15));
    return (u ^ (mask | 0x8000u)) & 0xFFFFu;
}

static inline int32_t bf16_to_q8(uint16_t u) {
    uint32_t sign = u >> 15;
    uint32_t exp = (u >> 7) & 0xFFu;
    uint32_t frac = u & 0x7Fu;
    if (exp == 0u) {
        return 0;
    }
    if (exp == 255u) {
        return sign ? -32768 : 32767;
    }
    int32_t sh = static_cast<int32_t>(exp) - 126;
    uint32_t mant = 0x80u | frac;
    uint32_t mag = 0u;
    if (sh >= 0) {
        if (sh >= 16) {
            mag = 32767u;
        } else {
            mag = mant << sh;
            if (mag > 32767u) mag = 32767u;
        }
    } else {
        int32_t rsh = -sh;
        if (rsh < 8) {
            mag = mant >> rsh;
        }
    }
    return sign ? -static_cast<int32_t>(mag) : static_cast<int32_t>(mag);
}

static inline uint32_t exp_neg_q8_to_q15(int32_t d_q8) {
    if (d_q8 >= 0) {
        return 32768u;
    }
    uint32_t neg = static_cast<uint32_t>(-d_q8);
    if (neg >= 4096u) {
        return 0u;
    }
    uint32_t x2 = (neg * 94548u) >> 16;
    uint32_t k = x2 >> 8;
    if (k >= 15u) {
        return 0u;
    }
    static const uint16_t exp2_neg_lut[17] = {
        32768u, 31379u, 30048u, 28775u, 27555u, 26387u, 25268u, 24197u,
        23170u, 22188u, 21247u, 20347u, 19484u, 18658u, 17867u, 17109u, 16384u
    };
    uint32_t frac = x2 & 0xFFu;
    uint32_t idx = frac >> 4;
    uint32_t sub = frac & 0xFu;
    uint32_t y0 = exp2_neg_lut[idx];
    uint32_t y1 = exp2_neg_lut[idx + 1u];
    uint32_t val = y0 - (((y0 - y1) * sub) >> 4);
    return val >> k;
}

static inline uint16_t q16_prob_to_bf16(uint32_t v) {
    if (v == 0u) {
        return 0u;
    }
    if (v >= 65536u) {
        return 0x3F80u;
    }
    uint32_t lz = static_cast<uint32_t>(__builtin_clz(v));
    uint32_t bit = 31u - lz;
    uint32_t exp = 127u - (16u - bit);
    uint32_t mant = (bit >= 7u) ? ((v >> (bit - 7u)) & 0x7Fu) : ((v << (7u - bit)) & 0x7Fu);
    return static_cast<uint16_t>((exp << 7) | mant);
}

static inline uint16_t bf16_from_ukey(uint32_t k) {
    uint32_t mask = (k & 0x8000u) ? 0x8000u : 0xFFFFu;
    return static_cast<uint16_t>(k ^ mask);
}

static inline void find_row_top8(
    uint32_t l1_logits,
    uint32_t r,
    uint16_t* out_ids,
    uint16_t* out_wts
) {
    uint32_t top_id[8] = {0xFFFFu, 0xFFFFu, 0xFFFFu, 0xFFFFu, 0xFFFFu, 0xFFFFu, 0xFFFFu, 0xFFFFu};
    uint32_t top_key[8] = {0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u};
    uint32_t thresh = 0u;
    uint32_t f0_off = ((r >> 4) << 9) + ((r & 15u) << 4);
    uint32_t f1_off = f0_off + 256u;
    auto push_cand = [&](uint32_t u, uint32_t id) {
        uint32_t k = bf16_ukey(u);
        if (k > thresh) {
            uint32_t pos = 7u;
            while (pos > 0u && k > top_key[pos - 1u]) {
                top_id[pos] = top_id[pos - 1u];
                top_key[pos] = top_key[pos - 1u];
                --pos;
            }
            top_id[pos] = id;
            top_key[pos] = k;
            thresh = top_key[7];
        }
    };
    for (uint32_t ti = 0u; ti < 8u; ++ti) {
        const uint16_t* tile = reinterpret_cast<const uint16_t*>(l1_logits + (ti << 11));
        const uint32_t* row0 = reinterpret_cast<const uint32_t*>(tile + f0_off);
        const uint32_t* row1 = reinterpret_cast<const uint32_t*>(tile + f1_off);
        uint32_t e_base = ti << 5;
        for (uint32_t p = 0u; p < 8u; p += 2u) {
            uint32_t w0 = row0[p];
            uint32_t w1 = row0[p + 1u];
            push_cand(w0 & 0xFFFFu, e_base + (p << 1));
            push_cand(w0 >> 16, e_base + (p << 1) + 1u);
            push_cand(w1 & 0xFFFFu, e_base + (p << 1) + 2u);
            push_cand(w1 >> 16, e_base + (p << 1) + 3u);
        }
        uint32_t e_base1 = e_base + 16u;
        for (uint32_t p = 0u; p < 8u; p += 2u) {
            uint32_t w0 = row1[p];
            uint32_t w1 = row1[p + 1u];
            push_cand(w0 & 0xFFFFu, e_base1 + (p << 1));
            push_cand(w0 >> 16, e_base1 + (p << 1) + 1u);
            push_cand(w1 & 0xFFFFu, e_base1 + (p << 1) + 2u);
            push_cand(w1 >> 16, e_base1 + (p << 1) + 3u);
        }
    }
    int32_t qv[8];
    for (uint32_t i = 0u; i < 8u; ++i) {
        qv[i] = bf16_to_q8(bf16_from_ukey(top_key[i]));
    }
    int32_t max_q = qv[0];
    uint32_t wq[8];
    uint32_t sum = 0u;
    for (uint32_t i = 0u; i < 8u; ++i) {
        uint32_t ew = exp_neg_q8_to_q15(qv[i] - max_q);
        wq[i] = ew;
        sum += ew;
    }
    for (uint32_t i = 0u; i < 8u; ++i) {
        out_ids[i] = static_cast<uint16_t>(top_id[i]);
        uint32_t prob_q16 = (sum > 0u) ? ((wq[i] << 16) / sum) : 8192u;
        out_wts[i] = q16_prob_to_bf16(prob_q16);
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
        invalidate_l1_cache();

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
            volatile uint32_t* sy_p = reinterpret_cast<volatile uint32_t*>(get_write_ptr(cb_sync));
            sy_p[0] = r_cnt;
            const uint32_t f_sy = sy_p[0];
            asm volatile("addi zero, %0, 0" :: "r"(f_sy) : "memory");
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
                const uint32_t f_o0 = *reinterpret_cast<const volatile uint32_t*>(l1_out + 1020u);
                asm volatile("addi zero, %0, 0" :: "r"(f_o0) : "memory");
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
            invalidate_l1_cache();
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
            const uint32_t f_o1 = *reinterpret_cast<const volatile uint32_t*>(l1_out + 1020u);
            asm volatile("addi zero, %0, 0" :: "r"(f_o1) : "memory");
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
        uint32_t ax0 = get_arg_val<uint32_t>(7);
        uint32_t ay0 = get_arg_val<uint32_t>(8);
        uint32_t ax1 = get_arg_val<uint32_t>(9);
        uint32_t ay1 = get_arg_val<uint32_t>(10);
        uint32_t c0_x = get_arg_val<uint32_t>(11);
        uint32_t c0_y = get_arg_val<uint32_t>(12);
        uint32_t sem_in_id = get_arg_val<uint32_t>(13);
        uint32_t sem_out_id = get_arg_val<uint32_t>(14);
        uint32_t sem_valid_id = get_arg_val<uint32_t>(15);
        uint32_t n_dests_a = get_arg_val<uint32_t>(16);
        uint32_t bx0 = get_arg_val<uint32_t>(17);
        uint32_t by0 = get_arg_val<uint32_t>(18);
        uint32_t bx1 = get_arg_val<uint32_t>(19);
        uint32_t by1 = get_arg_val<uint32_t>(20);
        uint32_t n_dests_b = get_arg_val<uint32_t>(21);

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
        uint32_t n_dests = n_dests_a + n_dests_b;
        uint64_t sem_out_mcast_a = get_noc_multicast_addr(ax0, ay0, ax1, ay1, sem_out_addr);
        uint64_t sem_out_mcast_b = get_noc_multicast_addr(bx0, by0, bx1, by1, sem_out_addr);

        uint32_t m_tokens = 0u;
        if (worker_id == 0u) {
            noc_async_read(c_acc.get_noc_addr(0u), l1_ctrl, 64u);
            noc_async_read_barrier();
            invalidate_l1_cache();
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
                { const uint32_t _sf = *(sem_in_ptr); asm volatile("addi zero, %0, 0" :: "r"(_sf) : "memory"); }
                if (n_dests_a > 0u) {
                    bh_mcast_write(l1_ctrl, get_noc_multicast_addr(ax0, ay0, ax1, ay1, l1_ctrl), 64u, n_dests_a);
                    bh_mcast_write(l1_top8, get_noc_multicast_addr(ax0, ay0, ax1, ay1, l1_top8), n_tm << 10, n_dests_a);
                }
                if (n_dests_b > 0u) {
                    bh_mcast_write(l1_ctrl, get_noc_multicast_addr(bx0, by0, bx1, by1, l1_ctrl), 64u, n_dests_b);
                    bh_mcast_write(l1_top8, get_noc_multicast_addr(bx0, by0, bx1, by1, l1_top8), n_tm << 10, n_dests_b);
                }
                noc_async_write_barrier();
                if (n_dests_a > 0u) {
                    bh_mcast_flag(sem_valid_addr, sem_out_mcast_a, n_dests_a);
                }
                if (n_dests_b > 0u) {
                    bh_mcast_flag(sem_valid_addr, sem_out_mcast_b, n_dests_b);
                }
                noc_async_writes_flushed();
            }
        } else {
            noc_semaphore_set(sem_out_ptr, 0u);
            { const uint32_t _sf = *(sem_out_ptr); asm volatile("addi zero, %0, 0" :: "r"(_sf) : "memory"); }
            noc_semaphore_inc(c0_sem_in_noc, 1u);
            noc_async_atomic_barrier();
            noc_semaphore_wait(sem_out_ptr, 1u);
            invalidate_l1_cache();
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

        BhRouteMeta* my_route = reinterpret_cast<BhRouteMeta*>(l1_route);
        BhExpGroup* my_grps = my_route->exp_groups;
        BhBucketMeta* my_bks = my_route->buckets;
        uint32_t my_ng = 0u;
        uint32_t my_nb = 0u;
        const uint32_t max_local_b = (worker_id == 0u) ? BH_MAX_BUCKETS : 240u;
        const uint32_t* top8_u32 = reinterpret_cast<const uint32_t*>(l1_top8);

        if (e_cnt_w <= 4u) {
            constexpr tt::CBIndex cb_psync = tt::CBIndex::c_4;
            constexpr tt::CBIndex cb_pdone = tt::CBIndex::c_5;
            uint32_t mid = m_tokens >> 1;
            cb_reserve_back(cb_psync, 1u);
            volatile uint32_t* sm = reinterpret_cast<volatile uint32_t*>(get_write_ptr(cb_psync));
            sm[0] = m_tokens;
            sm[1] = mid;
            const uint32_t f_sm = sm[1];
            asm volatile("addi zero, %0, 0" :: "r"(f_sm) : "memory");
            cb_push_back(cb_psync, 1u);

            uint32_t* stage_lo = reinterpret_cast<uint32_t*>(l1_route + 90112u);
            uint32_t* st0 = stage_lo;
            uint32_t* st1 = stage_lo + 2048u;
            uint32_t* st2 = stage_lo + 4096u;
            uint32_t* st3 = stage_lo + 6144u;
            uint32_t c0 = 0u;
            uint32_t c1 = 0u;
            uint32_t c2 = 0u;
            uint32_t c3 = 0u;
            for (uint32_t tok = 0u; tok < mid; ++tok) {
                const uint32_t* row = top8_u32 + (tok << 3);
                uint32_t tok_hi = tok << 16;
                uint32_t p0 = row[0];
                uint32_t p1 = row[1];
                uint32_t p2 = row[2];
                uint32_t p3 = row[3];
                uint32_t p4 = row[4];
                uint32_t p5 = row[5];
                uint32_t p6 = row[6];
                uint32_t p7 = row[7];
                uint32_t ps[8] = {p0, p1, p2, p3, p4, p5, p6, p7};
                for (uint32_t i = 0u; i < 8u; ++i) {
                    uint32_t packed = ps[i];
                    uint32_t le = (packed & 0xFFFFu) - e_begin;
                    if (le < e_cnt_w) {
                        uint32_t val = tok_hi | (packed >> 16);
                        if (le == 0u) st0[c0++] = val;
                        else if (le == 1u) st1[c1++] = val;
                        else if (le == 2u) st2[c2++] = val;
                        else st3[c3++] = val;
                    }
                }
            }
            cb_wait_front(cb_pdone, 1u);
            invalidate_l1_cache();
            const volatile uint32_t* dm = reinterpret_cast<const volatile uint32_t*>(get_read_ptr(cb_pdone));
            uint32_t lo_c[4] = {c0, c1, c2, c3};
            uint32_t hi_c[4] = {dm[0], dm[1], dm[2], dm[3]};
            cb_pop_front(cb_pdone, 1u);
            uint32_t* stage_hi = reinterpret_cast<uint32_t*>(l1_route + 122880u);
            for (uint32_t le = 0u; le < e_cnt_w; ++le) {
                uint32_t lc = lo_c[le];
                uint32_t hc = hi_c[le];
                uint32_t ec = lc + hc;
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
                const uint32_t* sl = stage_lo + (le << 11);
                const uint32_t* sh = stage_hi + (le << 11);
                uint32_t idx = 0u;
                for (uint32_t m = 0u; m < nb; ++m) {
                    BhBucketMeta* bm = &my_bks[b0 + m];
                    uint32_t cnt = ec - idx;
                    if (cnt > 32u) {
                        cnt = 32u;
                    }
                    bm->exp = static_cast<uint16_t>(e_begin + le);
                    bm->cnt = static_cast<uint16_t>(cnt);
                    for (uint32_t r = 0u; r < cnt; ++r) {
                        uint32_t pos = idx + r;
                        uint32_t v = (pos < lc) ? sl[pos] : sh[pos - lc];
                        bm->tok[r] = static_cast<uint16_t>(v >> 16);
                        bm->wt_bf16[r] = static_cast<uint16_t>(v & 0xFFFFu);
                    }
                    idx += cnt;
                }
                my_nb += nb;
            }
        } else {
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
        }

        volatile uint32_t* sync_u32 = reinterpret_cast<volatile uint32_t*>(l1_sync);
        if (worker_id == 0u) {
            sync_u32[0] = my_ng;
            sync_u32[1] = my_nb;
            if (n_dests > 0u) {
                noc_semaphore_wait(sem_in_ptr, n_dests);
                noc_semaphore_set(sem_in_ptr, 0u);
                { const uint32_t _sf = *(sem_in_ptr); asm volatile("addi zero, %0, 0" :: "r"(_sf) : "memory"); }
                invalidate_l1_cache();
            }
            uint32_t tot_ng = my_ng;
            uint32_t tot_nb = my_nb;
            sync_u32[256] = 0u;
            sync_u32[257] = 0u;
            for (uint32_t w = 1u; w < n_workers; ++w) {
                uint32_t wng = sync_u32[w * 4u + 0u];
                uint32_t wnb = sync_u32[w * 4u + 1u];
                if (tot_nb + wnb > BH_MAX_BUCKETS) {
                    wnb = (tot_nb < BH_MAX_BUCKETS) ? (BH_MAX_BUCKETS - tot_nb) : 0u;
                }
                sync_u32[256u + w * 4u + 0u] = tot_ng;
                sync_u32[256u + w * 4u + 1u] = tot_nb;
                sync_u32[w * 4u + 1u] = wnb;
                tot_ng += wng;
                tot_nb += wnb;
            }
            if (n_dests > 0u) {
                const uint32_t f_s0 = sync_u32[256u + (n_workers - 1u) * 4u + 1u];
                asm volatile("addi zero, %0, 0" :: "r"(f_s0) : "memory");
                if (n_dests_a > 0u) {
                    bh_mcast_write(l1_sync, get_noc_multicast_addr(ax0, ay0, ax1, ay1, l1_sync), 2048u, n_dests_a);
                }
                if (n_dests_b > 0u) {
                    bh_mcast_write(l1_sync, get_noc_multicast_addr(bx0, by0, bx1, by1, l1_sync), 2048u, n_dests_b);
                }
                noc_async_write_barrier();
                if (n_dests_a > 0u) {
                    bh_mcast_flag(sem_valid_addr, sem_out_mcast_a, n_dests_a);
                }
                if (n_dests_b > 0u) {
                    bh_mcast_flag(sem_valid_addr, sem_out_mcast_b, n_dests_b);
                }
                noc_async_writes_flushed();
                noc_semaphore_wait(sem_in_ptr, n_dests);
                noc_semaphore_set(sem_in_ptr, 0u);
                { const uint32_t _sf = *(sem_in_ptr); asm volatile("addi zero, %0, 0" :: "r"(_sf) : "memory"); }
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
            const uint32_t f_r0 = *reinterpret_cast<const volatile uint32_t*>(l1_route + wbytes - 4u);
            asm volatile("addi zero, %0, 0" :: "r"(f_r0) : "memory");
            noc_async_write(l1_route, r_acc.get_noc_addr(0u), wbytes);
            noc_async_write_barrier();
            noc_async_atomic_barrier();
        } else {
            sync_u32[worker_id * 4u + 0u] = my_ng;
            sync_u32[worker_id * 4u + 1u] = my_nb;
            const uint32_t f_su = sync_u32[worker_id * 4u + 1u];
            asm volatile("addi zero, %0, 0" :: "r"(f_su) : "memory");
            noc_semaphore_set(sem_out_ptr, 0u);
            { const uint32_t _sf = *(sem_out_ptr); asm volatile("addi zero, %0, 0" :: "r"(_sf) : "memory"); }
            noc_async_write(l1_sync + worker_id * 16u, get_noc_addr(c0_x, c0_y, l1_sync + worker_id * 16u), 16u);
            noc_async_write_barrier();
            noc_semaphore_inc(c0_sem_in_noc, 1u);
            noc_async_atomic_barrier();
            noc_semaphore_wait(sem_out_ptr, 1u);
            invalidate_l1_cache();

            uint32_t g_off = sync_u32[256u + worker_id * 4u + 0u];
            uint32_t b_off = sync_u32[256u + worker_id * 4u + 1u];
            uint32_t allowed_nb = sync_u32[worker_id * 4u + 1u];
            if (allowed_nb < my_nb) {
                my_nb = allowed_nb;
            }
            for (uint32_t g = 0u; g < my_ng; ++g) {
                my_grps[g].b_start = static_cast<uint16_t>(my_grps[g].b_start + b_off);
            }
            if (my_ng > 0u) {
                uint32_t g_bytes = my_ng * static_cast<uint32_t>(sizeof(BhExpGroup));
                const uint32_t f_g = *reinterpret_cast<const volatile uint32_t*>(l1_route + 16u + g_bytes - 4u);
                asm volatile("addi zero, %0, 0" :: "r"(f_g) : "memory");
                uint32_t dst_g = l1_route + 16u + g_off * static_cast<uint32_t>(sizeof(BhExpGroup));
                noc_async_write(l1_route + 16u, get_noc_addr(c0_x, c0_y, dst_g), g_bytes);
            }
            if (my_nb > 0u) {
                uint32_t b_bytes = my_nb * static_cast<uint32_t>(sizeof(BhBucketMeta));
                const uint32_t f_b = *reinterpret_cast<const volatile uint32_t*>(l1_route + BH_ROUTE_GRP_BYTES + b_bytes - 4u);
                asm volatile("addi zero, %0, 0" :: "r"(f_b) : "memory");
                uint32_t dst_b = l1_route + BH_ROUTE_GRP_BYTES + b_off * static_cast<uint32_t>(sizeof(BhBucketMeta));
                noc_async_write(l1_route + BH_ROUTE_GRP_BYTES, get_noc_addr(c0_x, c0_y, dst_b), b_bytes);
            }
            noc_async_write_barrier();
            noc_semaphore_inc(c0_sem_in_noc, 1u);
            noc_async_atomic_barrier();
        }
    } else if constexpr (MODE == 5u) {
        uint32_t worker_id = get_arg_val<uint32_t>(0);
        uint32_t n_workers = get_arg_val<uint32_t>(1);
        const uint32_t exp_per_w = BH_N_EXPERTS / n_workers;
        const uint32_t e_begin = worker_id * exp_per_w;
        const uint32_t e_cnt_w = exp_per_w;
        if (e_cnt_w > 4u) {
            return;
        }
        constexpr tt::CBIndex cb_psync = tt::CBIndex::c_4;
        constexpr tt::CBIndex cb_pdone = tt::CBIndex::c_5;
        uint32_t l1_top8 = get_write_ptr(tt::CBIndex::c_1);
        uint32_t l1_route = get_write_ptr(tt::CBIndex::c_16);
        cb_wait_front(cb_psync, 1u);
        invalidate_l1_cache();
        const volatile uint32_t* sm = reinterpret_cast<const volatile uint32_t*>(get_read_ptr(cb_psync));
        uint32_t m_tokens = sm[0];
        uint32_t mid = sm[1];
        cb_pop_front(cb_psync, 1u);

        const uint32_t* top8_u32 = reinterpret_cast<const uint32_t*>(l1_top8);
        uint32_t* stage_hi = reinterpret_cast<uint32_t*>(l1_route + 122880u);
        uint32_t* st0 = stage_hi;
        uint32_t* st1 = stage_hi + 2048u;
        uint32_t* st2 = stage_hi + 4096u;
        uint32_t* st3 = stage_hi + 6144u;
        uint32_t c0 = 0u;
        uint32_t c1 = 0u;
        uint32_t c2 = 0u;
        uint32_t c3 = 0u;
        for (uint32_t tok = mid; tok < m_tokens; ++tok) {
            const uint32_t* row = top8_u32 + (tok << 3);
            uint32_t tok_hi = tok << 16;
            uint32_t p0 = row[0];
            uint32_t p1 = row[1];
            uint32_t p2 = row[2];
            uint32_t p3 = row[3];
            uint32_t p4 = row[4];
            uint32_t p5 = row[5];
            uint32_t p6 = row[6];
            uint32_t p7 = row[7];
            uint32_t ps[8] = {p0, p1, p2, p3, p4, p5, p6, p7};
            for (uint32_t i = 0u; i < 8u; ++i) {
                uint32_t packed = ps[i];
                uint32_t le = (packed & 0xFFFFu) - e_begin;
                if (le < e_cnt_w) {
                    uint32_t val = tok_hi | (packed >> 16);
                    if (le == 0u) st0[c0++] = val;
                    else if (le == 1u) st1[c1++] = val;
                    else if (le == 2u) st2[c2++] = val;
                    else st3[c3++] = val;
                }
            }
        }
        uint32_t f_sh = 0u;
        if (c0 > 0u) f_sh ^= *reinterpret_cast<const volatile uint32_t*>(st0 + c0 - 1u);
        if (c1 > 0u) f_sh ^= *reinterpret_cast<const volatile uint32_t*>(st1 + c1 - 1u);
        if (c2 > 0u) f_sh ^= *reinterpret_cast<const volatile uint32_t*>(st2 + c2 - 1u);
        if (c3 > 0u) f_sh ^= *reinterpret_cast<const volatile uint32_t*>(st3 + c3 - 1u);
        asm volatile("addi zero, %0, 0" :: "r"(f_sh) : "memory");
        cb_reserve_back(cb_pdone, 1u);
        volatile uint32_t* dm = reinterpret_cast<volatile uint32_t*>(get_write_ptr(cb_pdone));
        dm[0] = c0;
        dm[1] = c1;
        dm[2] = c2;
        dm[3] = c3;
        const uint32_t f_dm = dm[3];
        asm volatile("addi zero, %0, 0" :: "r"(f_dm) : "memory");
        cb_push_back(cb_pdone, 1u);
    } else if constexpr (MODE == 0u) {
        constexpr auto c_args = TensorAccessorArgs<(MODE - 0u) + 1u>();
        constexpr auto l_args = TensorAccessorArgs<c_args.next_compile_time_args_offset()>();
        constexpr auto r_args = TensorAccessorArgs<l_args.next_compile_time_args_offset()>();
        uint32_t ctrl_addr = get_arg_val<uint32_t>(0);
        uint32_t logits_addr = get_arg_val<uint32_t>(1);
        uint32_t route_addr = get_arg_val<uint32_t>(2);
        uint32_t has_shared = get_arg_val<uint32_t>(3);
        uint32_t m_tokens_override = get_arg_val<uint32_t>(4);
        uint32_t router_nt = get_arg_val<uint32_t>(5);
        uint32_t worker_id = get_arg_val<uint32_t>(6);
        uint32_t n_workers = get_arg_val<uint32_t>(7);
        uint32_t mx0 = get_arg_val<uint32_t>(8);
        uint32_t my0 = get_arg_val<uint32_t>(9);
        uint32_t mx1 = get_arg_val<uint32_t>(10);
        uint32_t my1 = get_arg_val<uint32_t>(11);
        uint32_t c0_x = get_arg_val<uint32_t>(12);
        uint32_t c0_y = get_arg_val<uint32_t>(13);
        uint32_t sem_in_id = get_arg_val<uint32_t>(14);
        uint32_t sem_out_id = get_arg_val<uint32_t>(15);
        uint32_t sem_valid_id = get_arg_val<uint32_t>(16);

        const auto c_acc = TensorAccessor(c_args, ctrl_addr, ctrl_page_bytes);
        const auto l_acc = TensorAccessor(l_args, logits_addr, 2048u);
        const auto r_acc = TensorAccessor(r_args, route_addr, route_page_bytes);

        uint32_t l1_ctrl = get_write_ptr(tt::CBIndex::c_0);
        uint32_t l1_logits = get_write_ptr(tt::CBIndex::c_1);
        uint32_t l1_scr = get_write_ptr(tt::CBIndex::c_2);
        uint32_t l1_top8 = get_write_ptr(tt::CBIndex::c_3);
        uint32_t l1_route = get_write_ptr(tt::CBIndex::c_16);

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
            for (uint32_t ti = 0u; ti < 8u; ++ti) {
                noc_async_read_page(ti, l_acc, l1_logits + (ti << 11));
            }
            noc_async_read_barrier();
            const BhCtrlHeader* ctrl = reinterpret_cast<const BhCtrlHeader*>(l1_ctrl);
            m_tokens = (m_tokens_override != 0u) ? m_tokens_override : ctrl->m_tokens;
            if (m_tokens > 32u) {
                m_tokens = 32u;
            }
            if (n_dests > 0u) {
                noc_semaphore_wait(sem_in_ptr, n_dests);
                noc_semaphore_set(sem_in_ptr, 0u);
                { const uint32_t _sf = *(sem_in_ptr); asm volatile("addi zero, %0, 0" :: "r"(_sf) : "memory"); }
                bh_mcast_write(l1_ctrl, get_noc_multicast_addr(mx0, my0, mx1, my1, l1_ctrl), 64u, n_dests);
                bh_mcast_write(l1_logits, get_noc_multicast_addr(mx0, my0, mx1, my1, l1_logits), 8u << 11, n_dests);
                noc_async_write_barrier();
                bh_mcast_flag(sem_valid_addr, sem_out_mcast, n_dests);
                noc_async_writes_flushed();
            }
        } else {
            noc_semaphore_set(sem_out_ptr, 0u);
            { const uint32_t _sf = *(sem_out_ptr); asm volatile("addi zero, %0, 0" :: "r"(_sf) : "memory"); }
            noc_semaphore_inc(c0_sem_in_noc, 1u);
            noc_semaphore_wait(sem_out_ptr, 1u);
            const BhCtrlHeader* ctrl = reinterpret_cast<const BhCtrlHeader*>(l1_ctrl);
            m_tokens = (m_tokens_override != 0u) ? m_tokens_override : ctrl->m_tokens;
            if (m_tokens > 32u) {
                m_tokens = 32u;
            }
        }
        (void)router_nt;

        uint32_t* top8_u32 = reinterpret_cast<uint32_t*>(l1_top8);
        for (uint32_t r = worker_id; r < m_tokens; r += n_workers) {
            uint16_t ids[8];
            uint16_t wts[8];
            find_row_top8(l1_logits, r, ids, wts);
            uint32_t* dst = top8_u32 + (r << 3);
            for (uint32_t i = 0u; i < 8u; ++i) {
                dst[i] = static_cast<uint32_t>(ids[i]) | (static_cast<uint32_t>(wts[i]) << 16);
            }
            if (worker_id != 0u) {
                uint32_t off = r << 5;
                noc_async_write(l1_top8 + off, get_noc_addr(c0_x, c0_y, l1_top8 + off), 32u);
            }
        }

        if (worker_id != 0u) {
            noc_async_write_barrier();
            noc_semaphore_inc(c0_sem_in_noc, 1u);
            return;
        }

        if (n_dests > 0u) {
            noc_semaphore_wait(sem_in_ptr, n_dests);
            noc_semaphore_set(sem_in_ptr, 0u);
            { const uint32_t _sf = *(sem_in_ptr); asm volatile("addi zero, %0, 0" :: "r"(_sf) : "memory"); }
            invalidate_l1_cache();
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

        for (uint32_t r = 0u; r < m_tokens; ++r) {
            const uint32_t* row = top8_u32 + (r << 3);
            uint16_t t_idx = static_cast<uint16_t>(r);
            for (uint32_t i = 0u; i < 8u; ++i) {
                uint32_t packed = row[i];
                uint32_t e = packed & 0xFFFFu;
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
                route->buckets[bi].wt_bf16[pos] = static_cast<uint16_t>(packed >> 16);
            }
        }

        if (has_shared != 0u && m_tokens > 0u && route->n_buckets < BH_MAX_BUCKETS) {
            uint32_t bi = route->n_buckets++;
            route->buckets[bi].exp = static_cast<uint16_t>(BH_N_EXPERTS);
            route->buckets[bi].cnt = static_cast<uint16_t>(m_tokens);
            for (uint32_t r = 0u; r < m_tokens; ++r) {
                route->buckets[bi].tok[r] = static_cast<uint16_t>(r);
                route->buckets[bi].wt_bf16[r] = 0x3F80u;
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
        const uint32_t f_rt = *reinterpret_cast<const volatile uint32_t*>(l1_route + wbytes - 4u);
        asm volatile("addi zero, %0, 0" :: "r"(f_rt) : "memory");
        noc_async_write(l1_route, r_acc.get_noc_addr(0u), wbytes);
        noc_async_write_barrier();
    } else if constexpr (MODE == 4u) {
        constexpr auto c_args = TensorAccessorArgs<(MODE - 4u) + 1u>();
        constexpr auto l_args = TensorAccessorArgs<c_args.next_compile_time_args_offset()>();
        constexpr auto r_args = TensorAccessorArgs<l_args.next_compile_time_args_offset()>();
        uint32_t ctrl_addr = get_arg_val<uint32_t>(0);
        uint32_t logits_addr = get_arg_val<uint32_t>(1);
        uint32_t route_addr = get_arg_val<uint32_t>(2);
        uint32_t has_shared = get_arg_val<uint32_t>(3);
        uint32_t m_tokens_override = get_arg_val<uint32_t>(4);
        uint32_t start_n = get_arg_val<uint32_t>(5);
        uint32_t n_tiles = get_arg_val<uint32_t>(6);
        uint32_t worker_id = get_arg_val<uint32_t>(7);
        uint32_t n_workers = get_arg_val<uint32_t>(8);
        uint32_t mx0 = get_arg_val<uint32_t>(9);
        uint32_t my0 = get_arg_val<uint32_t>(10);
        uint32_t mx1 = get_arg_val<uint32_t>(11);
        uint32_t my1 = get_arg_val<uint32_t>(12);
        uint32_t c0_x = get_arg_val<uint32_t>(13);
        uint32_t c0_y = get_arg_val<uint32_t>(14);
        uint32_t sem_in_id = get_arg_val<uint32_t>(15);
        uint32_t sem_out_id = get_arg_val<uint32_t>(16);
        uint32_t sem_valid_id = get_arg_val<uint32_t>(17);
        uint32_t n_in_senders = get_arg_val<uint32_t>(18);

        const auto c_acc = TensorAccessor(c_args, ctrl_addr, ctrl_page_bytes);
        const auto l_acc = TensorAccessor(l_args, logits_addr, 2048u);
        const auto r_acc = TensorAccessor(r_args, route_addr, route_page_bytes);

        constexpr tt::CBIndex cb_mm_out = tt::CBIndex::c_16;
        uint32_t l1_ctrl = get_write_ptr(tt::CBIndex::c_2);
        uint32_t l1_logits = get_write_ptr(tt::CBIndex::c_3);
        uint32_t l1_scr = get_write_ptr(tt::CBIndex::c_4);
        uint32_t l1_top8 = get_write_ptr(tt::CBIndex::c_5);
        uint32_t l1_route = get_write_ptr(tt::CBIndex::c_6);

        uint32_t sem_in_addr = get_semaphore(sem_in_id);
        uint32_t sem_out_addr = get_semaphore(sem_out_id);
        uint32_t sem_valid_addr = get_semaphore(sem_valid_id);
        volatile tt_l1_ptr uint32_t* sem_in_ptr = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(sem_in_addr);
        volatile tt_l1_ptr uint32_t* sem_out_ptr = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(sem_out_addr);
        uint64_t c0_sem_in_noc = get_noc_addr(c0_x, c0_y, sem_in_addr);
        uint32_t n_dests = (n_workers > 1u) ? (n_workers - 1u) : 0u;
        uint64_t sem_out_mcast = get_noc_multicast_addr(mx0, my0, mx1, my1, sem_out_addr);

        if (worker_id == 0u) {
            noc_async_read(c_acc.get_noc_addr(0u), l1_ctrl, 64u);
        }

        for (uint32_t k = 0u; k < n_tiles; ++k) {
            cb_wait_front(cb_mm_out, 1u);
            uint32_t l1_src = get_read_ptr(cb_mm_out);
            uint32_t ti = start_n + k;
            noc_async_write_page(ti, l_acc, l1_src);
            if (ti < 8u) {
                uint32_t dst_addr = l1_logits + (ti << 11);
                if (worker_id == 0u) {
                    invalidate_l1_cache();
                    const uint32_t* s32 = reinterpret_cast<const uint32_t*>(l1_src);
                    uint32_t* d32 = reinterpret_cast<uint32_t*>(dst_addr);
                    for (uint32_t i = 0u; i < 512u; ++i) {
                        d32[i] = s32[i];
                    }
                    const uint32_t f_cp = *reinterpret_cast<const volatile uint32_t*>(dst_addr + 2044u);
                    asm volatile("addi zero, %0, 0" :: "r"(f_cp) : "memory");
                } else {
                    noc_async_write(l1_src, get_noc_addr(c0_x, c0_y, dst_addr), 2048u);
                }
            }
            noc_async_write_barrier();
            cb_pop_front(cb_mm_out, 1u);
        }

        if (worker_id >= n_workers) {
            noc_semaphore_inc(c0_sem_in_noc, 1u);
            noc_async_atomic_barrier();
            return;
        }

        uint32_t m_tokens = 0u;
        if (worker_id == 0u) {
            noc_async_read_barrier();
            invalidate_l1_cache();
            const BhCtrlHeader* ctrl = reinterpret_cast<const BhCtrlHeader*>(l1_ctrl);
            m_tokens = (m_tokens_override != 0u) ? m_tokens_override : ctrl->m_tokens;
            if (m_tokens > 32u) {
                m_tokens = 32u;
            }
            if (n_in_senders > 0u) {
                noc_semaphore_wait(sem_in_ptr, n_in_senders);
                noc_semaphore_set(sem_in_ptr, 0u);
                { const uint32_t _sf = *(sem_in_ptr); asm volatile("addi zero, %0, 0" :: "r"(_sf) : "memory"); }
                invalidate_l1_cache();
            }
            if (n_dests > 0u) {
                bh_mcast_write(l1_ctrl, get_noc_multicast_addr(mx0, my0, mx1, my1, l1_ctrl), 64u, n_dests);
                bh_mcast_write(l1_logits, get_noc_multicast_addr(mx0, my0, mx1, my1, l1_logits), 8u << 11, n_dests);
                noc_async_write_barrier();
                bh_mcast_flag(sem_valid_addr, sem_out_mcast, n_dests);
                noc_async_writes_flushed();
            }
        } else {
            noc_semaphore_set(sem_out_ptr, 0u);
            { const uint32_t _sf = *(sem_out_ptr); asm volatile("addi zero, %0, 0" :: "r"(_sf) : "memory"); }
            noc_semaphore_inc(c0_sem_in_noc, 1u);
            noc_async_atomic_barrier();
            noc_semaphore_wait(sem_out_ptr, 1u);
            invalidate_l1_cache();
            const BhCtrlHeader* ctrl = reinterpret_cast<const BhCtrlHeader*>(l1_ctrl);
            m_tokens = (m_tokens_override != 0u) ? m_tokens_override : ctrl->m_tokens;
            if (m_tokens > 32u) {
                m_tokens = 32u;
            }
        }

        uint32_t* top8_u32 = reinterpret_cast<uint32_t*>(l1_top8);
        for (uint32_t r = worker_id; r < m_tokens; r += n_workers) {
            uint16_t ids[8];
            uint16_t wts[8];
            find_row_top8(l1_logits, r, ids, wts);
            uint32_t* dst = top8_u32 + (r << 3);
            for (uint32_t i = 0u; i < 8u; ++i) {
                dst[i] = static_cast<uint32_t>(ids[i]) | (static_cast<uint32_t>(wts[i]) << 16);
            }
            if (worker_id != 0u) {
                uint32_t off = r << 5;
                const uint32_t f_t8 = *reinterpret_cast<const volatile uint32_t*>(l1_top8 + off + 28u);
                asm volatile("addi zero, %0, 0" :: "r"(f_t8) : "memory");
                noc_async_write(l1_top8 + off, get_noc_addr(c0_x, c0_y, l1_top8 + off), 32u);
            } else {
                uint32_t off = r << 5;
                const uint32_t f_t8 = *reinterpret_cast<const volatile uint32_t*>(l1_top8 + off + 28u);
                asm volatile("addi zero, %0, 0" :: "r"(f_t8) : "memory");
            }
        }

        if (worker_id != 0u) {
            noc_async_write_barrier();
            noc_semaphore_inc(c0_sem_in_noc, 1u);
            noc_async_atomic_barrier();
            return;
        }

        if (n_dests > 0u) {
            noc_semaphore_wait(sem_in_ptr, n_dests);
            noc_semaphore_set(sem_in_ptr, 0u);
            { const uint32_t _sf = *(sem_in_ptr); asm volatile("addi zero, %0, 0" :: "r"(_sf) : "memory"); }
            invalidate_l1_cache();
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

        for (uint32_t r = 0u; r < m_tokens; ++r) {
            const uint32_t* row = top8_u32 + (r << 3);
            uint16_t t_idx = static_cast<uint16_t>(r);
            for (uint32_t i = 0u; i < 8u; ++i) {
                uint32_t packed = row[i];
                uint32_t e = packed & 0xFFFFu;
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
                route->buckets[bi].wt_bf16[pos] = static_cast<uint16_t>(packed >> 16);
            }
        }

        if (has_shared != 0u && m_tokens > 0u && route->n_buckets < BH_MAX_BUCKETS) {
            uint32_t bi = route->n_buckets++;
            route->buckets[bi].exp = static_cast<uint16_t>(BH_N_EXPERTS);
            route->buckets[bi].cnt = static_cast<uint16_t>(m_tokens);
            for (uint32_t r = 0u; r < m_tokens; ++r) {
                route->buckets[bi].tok[r] = static_cast<uint16_t>(r);
                route->buckets[bi].wt_bf16[r] = 0x3F80u;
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
        const uint32_t f_rt = *reinterpret_cast<const volatile uint32_t*>(l1_route + wbytes - 4u);
        asm volatile("addi zero, %0, 0" :: "r"(f_rt) : "memory");
        noc_async_write(l1_route, r_acc.get_noc_addr(0u), wbytes);
        noc_async_write_barrier();
    }
}

void kernel_main() {
    constexpr uint32_t mode = get_compile_time_arg_val(0);
    run_router_bucket<mode>();
}
