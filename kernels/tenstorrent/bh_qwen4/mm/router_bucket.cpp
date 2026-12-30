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
        constexpr auto c_args = TensorAccessorArgs<1>();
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

        noc_async_read_page(0u, c_acc, l1_ctrl);
        noc_async_read_barrier();

        const BhCtrlHeader* ctrl = reinterpret_cast<const BhCtrlHeader*>(l1_ctrl);
        uint32_t m_tokens = (m_tokens_override != 0u) ? m_tokens_override : ctrl->m_tokens;
        if (m_tokens > BH_MAX_M_PF) {
            m_tokens = BH_MAX_M_PF;
        }
        uint32_t end_tm = start_tm + num_tm;
        for (uint32_t tm = start_tm; tm < end_tm; ++tm) {
            uint32_t t0 = tm << 5;
            if (t0 >= m_tokens) {
                continue;
            }
            uint32_t base_tile = tm * router_nt;
            for (uint32_t ti = 0u; ti < 8u; ++ti) {
                noc_async_read_page(base_tile + ti, l_acc, l1_logits + (ti << 11));
            }
            noc_async_read_barrier();
            uint32_t r_cnt = m_tokens - t0;
            if (r_cnt > 32u) {
                r_cnt = 32u;
            }
            uint32_t* out32 = reinterpret_cast<uint32_t*>(l1_out);
            for (uint32_t i = r_cnt * 8u; i < 256u; ++i) {
                out32[i] = 0x0000FFFFu;
            }
            for (uint32_t rr = 0u; rr < r_cnt; ++rr) {
                uint16_t ids[8];
                uint16_t wts[8];
                find_row_top8(l1_logits, rr, ids, wts);
                uint32_t* dst = out32 + (rr << 3);
                for (uint32_t i = 0u; i < 8u; ++i) {
                    dst[i] = static_cast<uint32_t>(ids[i]) | (static_cast<uint32_t>(wts[i]) << 16);
                }
            }
            noc_async_write_page(tm, t_acc, l1_out);
            noc_async_writes_flushed();
        }
        noc_async_write_barrier();
    } else if constexpr (MODE == 2u) {
        constexpr auto c_args = TensorAccessorArgs<1>();
        constexpr auto t_args = TensorAccessorArgs<c_args.next_compile_time_args_offset()>();
        constexpr auto r_args = TensorAccessorArgs<t_args.next_compile_time_args_offset()>();
        uint32_t ctrl_addr = get_arg_val<uint32_t>(0);
        uint32_t top8_addr = get_arg_val<uint32_t>(1);
        uint32_t route_addr = get_arg_val<uint32_t>(2);
        uint32_t has_shared = get_arg_val<uint32_t>(3);
        uint32_t m_tokens_override = get_arg_val<uint32_t>(4);

        const auto c_acc = TensorAccessor(c_args, ctrl_addr, ctrl_page_bytes);
        const auto t_acc = TensorAccessor(t_args, top8_addr, BH_ROUTER_TOP8_PAGE);
        const auto r_acc = TensorAccessor(r_args, route_addr, route_page_bytes);

        uint32_t l1_ctrl = get_write_ptr(tt::CBIndex::c_0);
        uint32_t l1_top8 = get_write_ptr(tt::CBIndex::c_1);
        uint32_t l1_scr = get_write_ptr(tt::CBIndex::c_2);
        uint32_t l1_route = get_write_ptr(tt::CBIndex::c_16);

        noc_async_read_page(0u, c_acc, l1_ctrl);
        noc_async_read_barrier();

        const BhCtrlHeader* ctrl = reinterpret_cast<const BhCtrlHeader*>(l1_ctrl);
        uint32_t m_tokens = (m_tokens_override != 0u) ? m_tokens_override : ctrl->m_tokens;
        if (m_tokens > BH_MAX_M_PF) {
            m_tokens = BH_MAX_M_PF;
        }
        const uint32_t n_tm = (m_tokens + 31u) >> 5;
        for (uint32_t tm = 0u; tm < n_tm; ++tm) {
            noc_async_read_page(tm, t_acc, l1_top8 + (tm << 10));
        }
        noc_async_read_barrier();

        BhRouteMeta* route = reinterpret_cast<BhRouteMeta*>(l1_route);
        route->n_buckets = 0u;
        route->m_tokens = m_tokens;
        route->has_shared = (has_shared != 0u) ? 1u : 0u;
        route->n_exp_groups = 0u;

        uint32_t* exp_cnt = reinterpret_cast<uint32_t*>(l1_scr);
        BhBucketMeta** cur_ptr = reinterpret_cast<BhBucketMeta**>(exp_cnt + 260u);
        BhBucketMeta** end_ptr = cur_ptr + 260u;
        uint32_t* cur_cnt = reinterpret_cast<uint32_t*>(end_ptr + 260u);
        for (uint32_t e = 0u; e <= BH_N_EXPERTS; ++e) {
            exp_cnt[e] = 0u;
            cur_ptr[e] = nullptr;
            end_ptr[e] = nullptr;
            cur_cnt[e] = 0u;
        }

        const uint32_t* top8_u32 = reinterpret_cast<const uint32_t*>(l1_top8);
        const uint32_t total_pairs = m_tokens << 3;
        for (uint32_t p = 0u; p < total_pairs; p += 4u) {
            uint32_t e0 = top8_u32[p + 0u] & 0xFFFFu;
            uint32_t e1 = top8_u32[p + 1u] & 0xFFFFu;
            uint32_t e2 = top8_u32[p + 2u] & 0xFFFFu;
            uint32_t e3 = top8_u32[p + 3u] & 0xFFFFu;
            if (e0 < BH_N_EXPERTS) ++exp_cnt[e0];
            if (e1 < BH_N_EXPERTS) ++exp_cnt[e1];
            if (e2 < BH_N_EXPERTS) ++exp_cnt[e2];
            if (e3 < BH_N_EXPERTS) ++exp_cnt[e3];
        }

        for (uint32_t e = 0u; e < BH_N_EXPERTS; ++e) {
            uint32_t ec = exp_cnt[e];
            if (ec == 0u) {
                continue;
            }
            uint32_t nb = (ec + 31u) >> 5;
            if (route->n_buckets + nb > BH_MAX_BUCKETS) {
                nb = (route->n_buckets < BH_MAX_BUCKETS) ? (BH_MAX_BUCKETS - route->n_buckets) : 0u;
            }
            if (nb == 0u) {
                break;
            }
            uint32_t b0 = route->n_buckets;
            uint32_t g = route->n_exp_groups++;
            route->exp_groups[g].exp = static_cast<uint16_t>(e);
            route->exp_groups[g].b_start = static_cast<uint16_t>(b0);
            route->exp_groups[g].b_cnt = static_cast<uint16_t>(nb);
            route->exp_groups[g].pad = 0u;
            BhBucketMeta* bp = &route->buckets[b0];
            cur_ptr[e] = bp;
            end_ptr[e] = bp + nb;
            cur_cnt[e] = 0u;
            for (uint32_t m = 0u; m < nb; ++m) {
                bp[m].exp = static_cast<uint16_t>(e);
                bp[m].cnt = 0u;
            }
            route->n_buckets += nb;
        }

        for (uint32_t tok = 0u; tok < m_tokens; ++tok) {
            const uint32_t* row = top8_u32 + (tok << 3);
            uint16_t t_idx = static_cast<uint16_t>(tok);
            for (uint32_t i = 0u; i < 8u; ++i) {
                uint32_t packed = row[i];
                uint32_t e = packed & 0xFFFFu;
                if (e >= BH_N_EXPERTS) {
                    continue;
                }
                BhBucketMeta* bm = cur_ptr[e];
                if (!bm) {
                    continue;
                }
                uint32_t pos = cur_cnt[e];
                bm->tok[pos] = t_idx;
                bm->wt_bf16[pos] = static_cast<uint16_t>(packed >> 16);
                ++pos;
                if (pos == 32u) {
                    bm->cnt = 32u;
                    ++bm;
                    cur_ptr[e] = (bm < end_ptr[e]) ? bm : nullptr;
                    cur_cnt[e] = 0u;
                } else {
                    cur_cnt[e] = pos;
                }
            }
        }
        for (uint32_t e = 0u; e < BH_N_EXPERTS; ++e) {
            BhBucketMeta* bm = cur_ptr[e];
            if (bm && cur_cnt[e] != 0u) {
                bm->cnt = static_cast<uint16_t>(cur_cnt[e]);
            }
        }

        if (has_shared != 0u) {
            uint32_t b0 = route->n_buckets;
            uint32_t nb = 0u;
            for (uint32_t t = 0u; t < m_tokens; t += 32u) {
                if (route->n_buckets >= BH_MAX_BUCKETS) {
                    break;
                }
                uint32_t cnt = m_tokens - t;
                if (cnt > 32u) {
                    cnt = 32u;
                }
                uint32_t bi = route->n_buckets++;
                ++nb;
                route->buckets[bi].exp = static_cast<uint16_t>(BH_N_EXPERTS);
                route->buckets[bi].cnt = static_cast<uint16_t>(cnt);
                for (uint32_t r = 0u; r < cnt; ++r) {
                    route->buckets[bi].tok[r] = static_cast<uint16_t>(t + r);
                    route->buckets[bi].wt_bf16[r] = 0x3F80u;
                }
            }
            if (nb > 0u && route->n_exp_groups < BH_MAX_EXP_GROUPS) {
                uint32_t g = route->n_exp_groups++;
                route->exp_groups[g].exp = static_cast<uint16_t>(BH_N_EXPERTS);
                route->exp_groups[g].b_start = static_cast<uint16_t>(b0);
                route->exp_groups[g].b_cnt = static_cast<uint16_t>(nb);
                route->exp_groups[g].pad = 0u;
            }
        }

        uint32_t wbytes = (BH_ROUTE_GRP_BYTES + route->n_buckets * static_cast<uint32_t>(sizeof(BhBucketMeta)) + 63u) & ~63u;
        if (wbytes > route_page_bytes) {
            wbytes = route_page_bytes;
        }
        noc_async_write(l1_route, r_acc.get_noc_addr(0u), wbytes);
        noc_async_write_barrier();
    } else {
        constexpr auto c_args = TensorAccessorArgs<1>();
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

        noc_async_read_page(0u, c_acc, l1_ctrl);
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
