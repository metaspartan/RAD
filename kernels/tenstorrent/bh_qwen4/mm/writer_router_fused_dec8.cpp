#include <cstdint>
#include "api/dataflow/dataflow_api.h"
#include "../bh_qwen4_layout.hpp"

namespace {

FORCE_INLINE void l1_fence_rw(uint32_t addr) {
    const uint32_t v = *reinterpret_cast<const volatile uint32_t*>(addr);
    asm volatile("addi zero, %0, 0" :: "r"(v) : "memory");
}

FORCE_INLINE uint32_t bf16_ukey(uint32_t u) {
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
            if (mag > 32767u) {
                mag = 32767u;
            }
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

static inline void find_row_top8_8x32(
    uint32_t l1_logits,
    uint32_t r,
    uint16_t* out_ids,
    uint16_t* out_wts
) {
    uint32_t top_id[8] = {0xFFFFu, 0xFFFFu, 0xFFFFu, 0xFFFFu, 0xFFFFu, 0xFFFFu, 0xFFFFu, 0xFFFFu};
    uint32_t top_key[8] = {0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u};
    uint16_t top_u[8] = {0xFF80u, 0xFF80u, 0xFF80u, 0xFF80u, 0xFF80u, 0xFF80u, 0xFF80u, 0xFF80u};
    uint32_t thresh = 0u;
    const uint32_t f0_off = r << 4;
    const uint32_t f1_off = 128u + f0_off;
    auto push_cand = [&](uint32_t u, uint32_t id) {
        uint32_t k = bf16_ukey(u);
        if (k > thresh) {
            uint32_t pos = 7u;
            while (pos > 0u && k > top_key[pos - 1u]) {
                top_id[pos] = top_id[pos - 1u];
                top_key[pos] = top_key[pos - 1u];
                top_u[pos] = top_u[pos - 1u];
                --pos;
            }
            top_id[pos] = id;
            top_key[pos] = k;
            top_u[pos] = static_cast<uint16_t>(u);
            thresh = top_key[7];
        }
    };
    for (uint32_t ti = 0u; ti < 8u; ++ti) {
        const uint16_t* tile = reinterpret_cast<const uint16_t*>(l1_logits + (ti << 9));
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
        qv[i] = bf16_to_q8(top_u[i]);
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

FORCE_INLINE void zero_32x32_tile(uint32_t dst_2048) {
    uint32_t* d = reinterpret_cast<uint32_t*>(dst_2048);
    for (uint32_t i = 0u; i < 512u; ++i) {
        d[i] = 0u;
    }
    l1_fence_rw(dst_2048 + 2044u);
}

FORCE_INLINE void expand_8x32_to_32x32_prezero(uint32_t src_512, uint32_t dst_2048) {
    const uint32_t* s = reinterpret_cast<const uint32_t*>(src_512);
    uint32_t* d = reinterpret_cast<uint32_t*>(dst_2048);
    for (uint32_t i = 0u; i < 64u; ++i) {
        d[i] = s[i];
        d[128u + i] = s[64u + i];
    }
    l1_fence_rw(dst_2048 + 764u);
}

}

void kernel_main() {
    constexpr uint32_t ctrl_page_bytes = static_cast<uint32_t>(sizeof(BhCtrlHeader));
    constexpr uint32_t route_page_bytes = static_cast<uint32_t>(sizeof(BhRouteMeta));

    constexpr auto c_args = TensorAccessorArgs<0>();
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
    uint32_t sem_skip_id = get_arg_val<uint32_t>(18);
    uint32_t n_in_senders = get_arg_val<uint32_t>(19);

    const auto c_acc = TensorAccessor(c_args, ctrl_addr, ctrl_page_bytes);
    const auto l_acc = TensorAccessor(l_args, logits_addr, 2048u);
    const auto r_acc = TensorAccessor(r_args, route_addr, route_page_bytes);

    constexpr tt::CBIndex cb_mm_out = tt::CBIndex::c_16;
    const uint32_t l1_ctrl = get_write_ptr(tt::CBIndex::c_2);
    const uint32_t l1_logits = get_write_ptr(tt::CBIndex::c_3);
    const uint32_t l1_scr = get_write_ptr(tt::CBIndex::c_4);
    const uint32_t l1_top8 = get_write_ptr(tt::CBIndex::c_5);
    const uint32_t l1_route = get_write_ptr(tt::CBIndex::c_6);
    const uint32_t l1_rl_scr = get_write_ptr(tt::CBIndex::c_15);

    const uint32_t sem_in_addr = get_semaphore(sem_in_id);
    const uint32_t sem_out_addr = get_semaphore(sem_out_id);
    const uint32_t sem_valid_addr = get_semaphore(sem_valid_id);
    const uint32_t sem_skip_addr = get_semaphore(sem_skip_id);
    volatile tt_l1_ptr uint32_t* sem_in_ptr = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(sem_in_addr);
    volatile tt_l1_ptr uint32_t* sem_out_ptr = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(sem_out_addr);
    const uint64_t c0_sem_in_noc = get_noc_addr(c0_x, c0_y, sem_in_addr);
    const uint32_t n_dests = (n_workers > 1u) ? (n_workers - 1u) : 0u;
    const uint64_t sem_out_mcast = get_noc_multicast_addr(mx0, my0, mx1, my1, sem_out_addr);

    if (worker_id == 0u) {
        noc_async_read(c_acc.get_noc_addr(0u), l1_ctrl, 64u);
        uint32_t* cur_bucket = reinterpret_cast<uint32_t*>(l1_scr);
        for (uint32_t e = 0u; e <= BH_N_EXPERTS; ++e) {
            cur_bucket[e] = 0xFFFFFFFFu;
        }
        l1_fence_rw(l1_scr + BH_N_EXPERTS * 4u);
    } else if (worker_id < n_workers) {
        noc_semaphore_set(sem_out_ptr, 0u);
        l1_fence_rw(sem_out_addr);
    }

    if (start_n + n_tiles > 8u) {
        zero_32x32_tile(l1_rl_scr);
    }

    for (uint32_t k = 0u; k < n_tiles; ++k) {
        cb_wait_front(cb_mm_out, 1u);
        invalidate_l1_cache();
        uint32_t l1_src = get_read_ptr(cb_mm_out);
        uint32_t ti = start_n + k;
        if (ti < 8u) {
            uint32_t dst_addr = l1_logits + (ti << 9);
            if (worker_id == 0u) {
                const uint32_t* s32 = reinterpret_cast<const uint32_t*>(l1_src);
                uint32_t* d32 = reinterpret_cast<uint32_t*>(dst_addr);
                for (uint32_t i = 0u; i < 128u; ++i) {
                    d32[i] = s32[i];
                }
                l1_fence_rw(dst_addr + 508u);
            } else {
                noc_async_write_one_packet(l1_src, get_noc_addr(c0_x, c0_y, dst_addr), 512u);
                noc_async_writes_flushed();
            }
        } else {
            expand_8x32_to_32x32_prezero(l1_src, l1_rl_scr);
            noc_async_write_page(ti, l_acc, l1_rl_scr);
            noc_async_writes_flushed();
        }
        cb_pop_front(cb_mm_out, 1u);
    }

    if (worker_id >= n_workers) {
        noc_async_write_barrier();
        noc_semaphore_inc(c0_sem_in_noc, 1u);
        noc_async_atomic_barrier();
        return;
    }

    uint32_t m_tokens = 0u;
    if (worker_id == 0u) {
        noc_async_read_barrier();
        noc_async_write_barrier();
        invalidate_l1_cache();
        const BhCtrlHeader* ctrl = reinterpret_cast<const BhCtrlHeader*>(l1_ctrl);
        m_tokens = (m_tokens_override != 0u) ? m_tokens_override : ctrl->m_tokens;
        if (m_tokens > 8u) {
            m_tokens = 8u;
        }
        if (n_in_senders > 0u) {
            noc_semaphore_wait(sem_in_ptr, n_in_senders);
            noc_semaphore_set(sem_in_ptr, 0u);
            l1_fence_rw(sem_in_addr);
            invalidate_l1_cache();
        }
        if (n_dests > 0u) {
            if (m_tokens <= 1u) {
                noc_semaphore_set_multicast(sem_skip_addr, sem_out_mcast, n_dests);
                noc_async_writes_flushed();
            } else {
                noc_async_write_multicast(l1_ctrl, get_noc_multicast_addr(mx0, my0, mx1, my1, l1_ctrl), 64u, n_dests);
                noc_async_write_multicast(l1_logits, get_noc_multicast_addr(mx0, my0, mx1, my1, l1_logits), 4096u, n_dests);
                noc_async_write_barrier();
                noc_semaphore_set_multicast(sem_valid_addr, sem_out_mcast, n_dests);
                noc_async_writes_flushed();
            }
        }
    } else {
        noc_async_write_barrier();
        noc_semaphore_inc(c0_sem_in_noc, 1u);
        noc_async_atomic_barrier();
        noc_semaphore_wait_min(sem_out_ptr, 1u);
        uint32_t go_code = *sem_out_ptr;
        noc_semaphore_set(sem_out_ptr, 0u);
        l1_fence_rw(sem_out_addr);
        if (go_code >= 2u) {
            noc_async_atomic_barrier();
            return;
        }
        invalidate_l1_cache();
        const BhCtrlHeader* ctrl = reinterpret_cast<const BhCtrlHeader*>(l1_ctrl);
        m_tokens = (m_tokens_override != 0u) ? m_tokens_override : ctrl->m_tokens;
        if (m_tokens > 8u) {
            m_tokens = 8u;
        }
    }

    uint32_t* top8_u32 = reinterpret_cast<uint32_t*>(l1_top8);
    if (worker_id != 0u) {
        if (worker_id < m_tokens) {
            for (uint32_t r = worker_id; r < m_tokens; r += n_workers) {
                uint16_t ids[8];
                uint16_t wts[8];
                find_row_top8_8x32(l1_logits, r, ids, wts);
                uint32_t* dst = top8_u32 + (r << 3);
                for (uint32_t i = 0u; i < 8u; ++i) {
                    dst[i] = static_cast<uint32_t>(ids[i]) | (static_cast<uint32_t>(wts[i]) << 16);
                }
                uint32_t off = r << 5;
                l1_fence_rw(l1_top8 + off + 28u);
                noc_async_write_one_packet(l1_top8 + off, get_noc_addr(c0_x, c0_y, l1_top8 + off), 32u);
            }
            noc_async_write_barrier();
            noc_semaphore_inc(c0_sem_in_noc, 1u);
        }
        noc_async_atomic_barrier();
        return;
    }

    for (uint32_t r = 0u; r < m_tokens; r += n_workers) {
        uint16_t ids[8];
        uint16_t wts[8];
        find_row_top8_8x32(l1_logits, r, ids, wts);
        uint32_t* dst = top8_u32 + (r << 3);
        for (uint32_t i = 0u; i < 8u; ++i) {
            dst[i] = static_cast<uint32_t>(ids[i]) | (static_cast<uint32_t>(wts[i]) << 16);
        }
        l1_fence_rw(l1_top8 + (r << 5) + 28u);
    }

    if (m_tokens > 1u && n_dests > 0u) {
        uint32_t expected_w = (m_tokens - 1u < n_dests) ? (m_tokens - 1u) : n_dests;
        noc_semaphore_wait(sem_in_ptr, expected_w);
        noc_semaphore_set(sem_in_ptr, 0u);
        l1_fence_rw(sem_in_addr);
        invalidate_l1_cache();
    }

    BhRouteMeta* route = reinterpret_cast<BhRouteMeta*>(l1_route);
    route->n_buckets = 0u;
    route->m_tokens = m_tokens;
    route->has_shared = (has_shared != 0u) ? 1u : 0u;
    route->n_exp_groups = 0u;

    uint32_t* cur_bucket = reinterpret_cast<uint32_t*>(l1_scr);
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
    if (wbytes > BH_ROUTE_FAST_BYTES) {
        wbytes = BH_ROUTE_FAST_BYTES;
    }
    if (wbytes > route_page_bytes) {
        wbytes = route_page_bytes;
    }
    l1_fence_rw(l1_route + wbytes - 4u);
    noc_async_write(l1_route, r_acc.get_noc_addr(0u), wbytes);
    noc_async_write_barrier();
    noc_async_atomic_barrier();
}
