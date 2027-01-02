#include <cstdint>
#include "api/dataflow/dataflow_api.h"
#include "../bh_muse_layout.hpp"

namespace {

FORCE_INLINE void mda_fence(uint32_t addr) {
    const uint32_t v = *reinterpret_cast<const volatile uint32_t*>(addr);
    asm volatile("addi zero, %0, 0" :: "r"(v) : "memory");
}

FORCE_INLINE uint32_t mda_tile_off(uint32_t r, uint32_t c) {
    uint32_t face = ((r >> 4) << 1) | (c >> 4);
    return (face << 8) + ((r & 15u) << 4) + (c & 15u);
}

FORCE_INLINE float mda_bf16_to_f32(uint16_t b) {
    return __builtin_bit_cast(float, static_cast<uint32_t>(b) << 16);
}

FORCE_INLINE uint16_t mda_f32_to_bf16(float x) {
    uint32_t u = __builtin_bit_cast(uint32_t, x);
    u += 0x7FFFu + ((u >> 16) & 1u);
    return static_cast<uint16_t>(u >> 16);
}

static inline void mda_fill_bf16(uint32_t l1_addr, uint16_t val) {
    uint32_t v32 = (static_cast<uint32_t>(val) << 16) | val;
    uint32_t* p = reinterpret_cast<uint32_t*>(l1_addr);
    for (uint32_t i = 0u; i < 512u; ++i) {
        p[i] = v32;
    }
    mda_fence(l1_addr + 2044u);
}

static inline void mda_zero_tile(uint32_t l1_addr) {
    uint32_t* p = reinterpret_cast<uint32_t*>(l1_addr);
    for (uint32_t i = 0u; i < 512u; ++i) {
        p[i] = 0u;
    }
    mda_fence(l1_addr + 2044u);
}

template <typename RopeAcc>
static inline void mda_load_rope_32x32(
    const int32_t* pos_ids,
    uint32_t rows,
    uint32_t l1_rcache,
    uint32_t l1_cs_base,
    const RopeAcc& s_rope,
    uint32_t& cached_pt_lo,
    uint32_t& cached_pt_hi
) {
    const uint32_t c0_dst = l1_cs_base + 0u * 2048u;
    const uint32_t s0_dst = l1_cs_base + 1u * 2048u;
    const uint32_t c1_dst = l1_cs_base + 2u * 2048u;
    const uint32_t s1_dst = l1_cs_base + 3u * 2048u;
    const uint32_t lo_base = l1_rcache;
    const uint32_t hi_base = l1_rcache + 4u * 2048u;

    mda_fill_bf16(c0_dst, 0x3F80u);
    mda_zero_tile(s0_dst);
    mda_fill_bf16(c1_dst, 0x3F80u);
    mda_zero_tile(s1_dst);

    auto copy_row = [&](uint32_t src_tile, uint32_t src_r, uint32_t dst_tile, uint32_t dst_r) {
        const uint16_t* st = reinterpret_cast<const uint16_t*>(src_tile);
        uint16_t* dt = reinterpret_cast<uint16_t*>(dst_tile);
        uint32_t sf = (src_r >> 4) << 1;
        uint32_t sr16 = src_r & 15u;
        uint32_t df = (dst_r >> 4) << 1;
        uint32_t dr16 = dst_r & 15u;
        const uint32_t* sp0 = reinterpret_cast<const uint32_t*>(st + (sf << 8) + (sr16 << 4));
        const uint32_t* sp1 = reinterpret_cast<const uint32_t*>(st + ((sf + 1u) << 8) + (sr16 << 4));
        uint32_t* dp0 = reinterpret_cast<uint32_t*>(dt + (df << 8) + (dr16 << 4));
        uint32_t* dp1 = reinterpret_cast<uint32_t*>(dt + ((df + 1u) << 8) + (dr16 << 4));
        for (uint32_t i = 0u; i < 8u; ++i) {
            dp0[i] = sp0[i];
            dp1[i] = sp1[i];
        }
    };

    auto combine_row = [&](
        uint32_t c_lo_t, uint32_t s_lo_t, uint32_t src_r_lo,
        uint32_t c_hi_t, uint32_t s_hi_t, uint32_t src_r_hi,
        uint32_t c_dst_t, uint32_t s_dst_t, uint32_t dst_r
    ) {
        const uint16_t* cl = reinterpret_cast<const uint16_t*>(c_lo_t);
        const uint16_t* sl = reinterpret_cast<const uint16_t*>(s_lo_t);
        const uint16_t* ch = reinterpret_cast<const uint16_t*>(c_hi_t);
        const uint16_t* sh = reinterpret_cast<const uint16_t*>(s_hi_t);
        uint16_t* cd = reinterpret_cast<uint16_t*>(c_dst_t);
        uint16_t* sd = reinterpret_cast<uint16_t*>(s_dst_t);
        const uint32_t f_lo0 = (src_r_lo >> 4) << 1;
        const uint32_t r_lo16 = (src_r_lo & 15u) << 4;
        const uint32_t f_hi0 = (src_r_hi >> 4) << 1;
        const uint32_t r_hi16 = (src_r_hi & 15u) << 4;
        const uint32_t f_d0 = (dst_r >> 4) << 1;
        const uint32_t r_d16 = (dst_r & 15u) << 4;
        for (uint32_t sub = 0u; sub < 2u; ++sub) {
            const uint32_t o_lo = ((f_lo0 + sub) << 8) + r_lo16;
            const uint32_t o_hi = ((f_hi0 + sub) << 8) + r_hi16;
            const uint32_t o_d = ((f_d0 + sub) << 8) + r_d16;
            for (uint32_t c = 0u; c < 16u; ++c) {
                float clo = mda_bf16_to_f32(cl[o_lo + c]);
                float slo = mda_bf16_to_f32(sl[o_lo + c]);
                float chi = mda_bf16_to_f32(ch[o_hi + c]);
                float shi = mda_bf16_to_f32(sh[o_hi + c]);
                cd[o_d + c] = mda_f32_to_bf16(clo * chi - slo * shi);
                sd[o_d + c] = mda_f32_to_bf16(slo * chi + clo * shi);
            }
        }
    };

    for (uint32_t r = 0u; r < rows; ++r) {
        int32_t pos = pos_ids[r];
        uint32_t upos = (pos < 0) ? 0u : static_cast<uint32_t>(pos);
        if (upos >= 1048576u) upos = 1048575u;
        uint32_t pos_lo = upos & 1023u;
        uint32_t pos_hi = upos >> 10;
        uint32_t pt_lo = pos_lo >> 5;
        uint32_t pr_lo = pos_lo & 31u;
        if (pt_lo != cached_pt_lo) {
            noc_async_read_page(pt_lo * 4u + 0u, s_rope, lo_base + 0u * 2048u);
            noc_async_read_page(pt_lo * 4u + 1u, s_rope, lo_base + 1u * 2048u);
            noc_async_read_page(pt_lo * 4u + 2u, s_rope, lo_base + 2u * 2048u);
            noc_async_read_page(pt_lo * 4u + 3u, s_rope, lo_base + 3u * 2048u);
            noc_async_read_barrier();
            invalidate_l1_cache();
            cached_pt_lo = pt_lo;
        }
        if (pos_hi == 0u) {
            copy_row(lo_base + 0u * 2048u, pr_lo, c0_dst, r);
            copy_row(lo_base + 1u * 2048u, pr_lo, s0_dst, r);
            copy_row(lo_base + 2u * 2048u, pr_lo, c1_dst, r);
            copy_row(lo_base + 3u * 2048u, pr_lo, s1_dst, r);
        } else {
            uint32_t pt_hi = pos_hi >> 5;
            uint32_t pr_hi = pos_hi & 31u;
            if (pt_hi != cached_pt_hi) {
                noc_async_read_page(128u + pt_hi * 4u + 0u, s_rope, hi_base + 0u * 2048u);
                noc_async_read_page(128u + pt_hi * 4u + 1u, s_rope, hi_base + 1u * 2048u);
                noc_async_read_page(128u + pt_hi * 4u + 2u, s_rope, hi_base + 2u * 2048u);
                noc_async_read_page(128u + pt_hi * 4u + 3u, s_rope, hi_base + 3u * 2048u);
                noc_async_read_barrier();
                invalidate_l1_cache();
                cached_pt_hi = pt_hi;
            }
            combine_row(
                lo_base + 0u * 2048u, lo_base + 1u * 2048u, pr_lo,
                hi_base + 0u * 2048u, hi_base + 1u * 2048u, pr_hi,
                c0_dst, s0_dst, r
            );
            combine_row(
                lo_base + 2u * 2048u, lo_base + 3u * 2048u, pr_lo,
                hi_base + 2u * 2048u, hi_base + 3u * 2048u, pr_hi,
                c1_dst, s1_dst, r
            );
        }
    }
    mda_fence(c0_dst + 2044u);
    mda_fence(s0_dst + 2044u);
    mda_fence(c1_dst + 2044u);
    mda_fence(s1_dst + 2044u);
    asm volatile("fence rw, rw" ::: "memory");
}

}

void kernel_main() {
    constexpr uint32_t MODE = get_compile_time_arg_val(0);
    constexpr auto s_ctrl_args = TensorAccessorArgs<1>();
    constexpr auto s_q_args = TensorAccessorArgs<s_ctrl_args.next_compile_time_args_offset()>();
    constexpr auto s_k_args = TensorAccessorArgs<s_q_args.next_compile_time_args_offset()>();
    constexpr auto s_v_args = TensorAccessorArgs<s_k_args.next_compile_time_args_offset()>();
    constexpr auto s_qn_args = TensorAccessorArgs<s_v_args.next_compile_time_args_offset()>();
    constexpr auto s_kn_args = TensorAccessorArgs<s_qn_args.next_compile_time_args_offset()>();
    constexpr auto s_rope_args = TensorAccessorArgs<s_kn_args.next_compile_time_args_offset()>();
    constexpr auto s_kr_args = TensorAccessorArgs<s_rope_args.next_compile_time_args_offset()>();
    constexpr auto s_vr_args = TensorAccessorArgs<s_kr_args.next_compile_time_args_offset()>();

    const uint32_t ctrl_addr = get_common_arg_val<uint32_t>(0);
    const uint32_t q_addr = get_common_arg_val<uint32_t>(1);
    const uint32_t k_addr = get_common_arg_val<uint32_t>(2);
    const uint32_t v_addr = get_common_arg_val<uint32_t>(3);
    const uint32_t qn_addr = get_common_arg_val<uint32_t>(4);
    const uint32_t kn_addr = get_common_arg_val<uint32_t>(5);
    const uint32_t rope_addr = get_common_arg_val<uint32_t>(6);
    const uint32_t kr_addr = get_common_arg_val<uint32_t>(7);
    const uint32_t vr_addr = get_common_arg_val<uint32_t>(8);
    const uint32_t n_head = get_common_arg_val<uint32_t>(9);
    const uint32_t n_head_kv = get_common_arg_val<uint32_t>(10);
    const uint32_t ring_tiles = get_common_arg_val<uint32_t>(11);
    const uint32_t causal_blk = get_common_arg_val<uint32_t>(12);
    const uint32_t mt_total = get_common_arg_val<uint32_t>(13);
    const uint32_t sync_l1_addr = get_common_arg_val<uint32_t>(14);
    const uint32_t rect_w = get_common_arg_val<uint32_t>(15);
    const uint32_t n_workers = get_common_arg_val<uint32_t>(16);

    const uint32_t cid = get_absolute_logical_y() * rect_w + get_absolute_logical_x();
    const uint32_t total_jobs = (MODE == 0u) ? (mt_total * n_head_kv) : n_head;
    if (cid >= n_workers || cid >= total_jobs) {
        return;
    }

    const auto s_ctrl = TensorAccessor(s_ctrl_args, ctrl_addr);
    const auto s_q = TensorAccessor(s_q_args, q_addr);
    const auto s_k = TensorAccessor(s_k_args, k_addr);
    const auto s_v = TensorAccessor(s_v_args, v_addr);
    const auto s_qn = TensorAccessor(s_qn_args, qn_addr);
    const auto s_kn = TensorAccessor(s_kn_args, kn_addr);
    const auto s_rope = TensorAccessor(s_rope_args, rope_addr);
    const auto s_kr = TensorAccessor(s_kr_args, kr_addr);
    const auto s_vr = TensorAccessor(s_vr_args, vr_addr);

    constexpr tt::CBIndex cb_q_raw = tt::CBIndex::c_0;
    constexpr tt::CBIndex cb_k_raw = tt::CBIndex::c_1;
    constexpr tt::CBIndex cb_v_raw = tt::CBIndex::c_2;
    constexpr tt::CBIndex cb_qn = tt::CBIndex::c_4;
    constexpr tt::CBIndex cb_kn = tt::CBIndex::c_5;
    constexpr tt::CBIndex cb_cs = tt::CBIndex::c_6;
    constexpr tt::CBIndex cb_k_blk = tt::CBIndex::c_8;
    constexpr tt::CBIndex cb_v_blk = tt::CBIndex::c_9;
    constexpr tt::CBIndex cb_mask = tt::CBIndex::c_10;
    constexpr tt::CBIndex cb_ctrl = tt::CBIndex::c_28;
    constexpr tt::CBIndex cb_pt = tt::CBIndex::c_29;
    constexpr tt::CBIndex cb_rcache = tt::CBIndex::c_31;

    const uint32_t l1_ctrl = get_write_ptr(cb_ctrl);
    const uint32_t l1_rcache = get_write_ptr(cb_rcache);
    for (uint32_t p = 0u; p < MUSE_CTRL_PAGES; ++p) {
        noc_async_read_page(p, s_ctrl, l1_ctrl + (p << 12));
    }
    noc_async_read_barrier();
    invalidate_l1_cache();

    const MuseCtrlHeader* hdr = reinterpret_cast<const MuseCtrlHeader*>(l1_ctrl);
    uint32_t cached_pt_lo = 0xFFFFFFFFu;
    uint32_t cached_pt_hi = 0xFFFFFFFFu;

    if constexpr (MODE == 0u) {
        const uint32_t kv_nt = n_head_kv * 4u;
        uint32_t m_tokens = hdr->m_tokens;
        if (m_tokens == 0u) m_tokens = 1u;

        cb_reserve_back(cb_kn, 4u);
        uint32_t l_kn = get_write_ptr(cb_kn);
        for (uint32_t d = 0u; d < 4u; ++d) {
            noc_async_read_page(d, s_kn, l_kn + (d << 11));
        }
        noc_async_read_barrier();
        cb_push_back(cb_kn, 4u);

        for (uint32_t job = cid; job < total_jobs; job += n_workers) {
            const uint32_t tm = job / n_head_kv;
            const uint32_t kh = job % n_head_kv;
            uint32_t base_t = tm << 5;
            uint32_t rows = (mt_total <= 1u) ? 32u : ((base_t < m_tokens) ? (m_tokens - base_t) : 0u);
            if (rows > 32u) rows = 32u;

            cb_reserve_back(cb_k_raw, 4u);
            uint32_t l_k = get_write_ptr(cb_k_raw);
            for (uint32_t d = 0u; d < 4u; ++d) {
                noc_async_read_page(tm * kv_nt + (kh << 2) + d, s_k, l_k + (d << 11));
            }
            noc_async_read_barrier();
            cb_push_back(cb_k_raw, 4u);

            cb_reserve_back(cb_cs, 4u);
            mda_load_rope_32x32(hdr->pos_ids + base_t, rows, l1_rcache, get_write_ptr(cb_cs), s_rope, cached_pt_lo, cached_pt_hi);
            cb_push_back(cb_cs, 4u);
        }
        return;
    }

    const uint32_t h = cid;
    const uint32_t q_per_kv = (n_head_kv > 0u) ? (n_head / n_head_kv) : 1u;
    const uint32_t kh = h / q_per_kv;
    const uint32_t kv_nt = n_head_kv * 4u;
    uint32_t k_len = hdr->m_tokens;
    if (k_len == 0u) k_len = 1u;
    if (k_len > 32u) k_len = 32u;
    const uint32_t ring_cap = ring_tiles << 5;

    uint32_t n_users = 0u;
    uint32_t u_seq[16];
    uint32_t u_r0[16];
    uint32_t u_r1[16];
    uint32_t u_ring_len[16];
    uint32_t u_n_blks[16];
    uint32_t total_ring_blks = 0u;
    const uint32_t* ds_pt = nullptr;

    if constexpr (MODE == 2u) {
        const uint32_t l1_pt = get_write_ptr(cb_pt);
        noc_async_read_page(vr_addr, s_kr, l1_pt);
        noc_async_read_barrier();
        invalidate_l1_cache();
        ds_pt = reinterpret_cast<const uint32_t*>(l1_pt);

        uint32_t r = 0u;
        while (r < k_len && n_users < 16u) {
            uint32_t su = hdr->row_seq[r] & 15u;
            uint32_t r0 = r;
            while (r < k_len && (hdr->row_seq[r] & 15u) == su) {
                ++r;
            }
            uint32_t rlen = hdr->row_kv_len[r0];
            if (rlen > ring_cap) rlen = ring_cap;
            uint32_t nb = (rlen + 31u) >> 5;
            u_seq[n_users] = su;
            u_r0[n_users] = r0;
            u_r1[n_users] = r;
            u_ring_len[n_users] = rlen;
            u_n_blks[n_users] = nb;
            total_ring_blks += nb;
            ++n_users;
        }
    } else {
        uint32_t ring_len = hdr->kv_len;
        if (ring_len > ring_cap) ring_len = ring_cap;
        total_ring_blks = (ring_len + 31u) >> 5;
        u_ring_len[0] = ring_len;
        u_n_blks[0] = total_ring_blks;
    }

    volatile uint32_t* sp = reinterpret_cast<volatile uint32_t*>(sync_l1_addr);
    sp[1] = total_ring_blks;
    sp[16] = 0u;
    sp[32] = 0u;
    sp[48] = 0u;
    mda_fence(sync_l1_addr + 192u);
    asm volatile("fence rw, rw" ::: "memory");
    sp[0] = 0x80000001u;
    mda_fence(sync_l1_addr);
    do {
        invalidate_l1_cache();
        asm volatile("fence" ::: "memory");
    } while (sp[16] == 0u || sp[32] == 0u || sp[48] == 0u);
    asm volatile("fence rw, rw" ::: "memory");
    sp[0] = 0u;
    mda_fence(sync_l1_addr);

    cb_reserve_back(cb_qn, 4u);
    cb_reserve_back(cb_kn, 4u);
    cb_reserve_back(cb_q_raw, 4u);
    cb_reserve_back(cb_k_raw, 4u);
    cb_reserve_back(cb_v_raw, 4u);
    uint32_t l_qn = get_write_ptr(cb_qn);
    uint32_t l_kn = get_write_ptr(cb_kn);
    uint32_t l_q = get_write_ptr(cb_q_raw);
    uint32_t l_k = get_write_ptr(cb_k_raw);
    uint32_t l_v = get_write_ptr(cb_v_raw);
    for (uint32_t d = 0u; d < 4u; ++d) {
        noc_async_read_page(d, s_qn, l_qn + (d << 11));
        noc_async_read_page(d, s_kn, l_kn + (d << 11));
        noc_async_read_page((h << 2) + d, s_q, l_q + (d << 11));
        noc_async_read_page((kh << 2) + d, s_k, l_k + (d << 11));
        noc_async_read_page((kh << 2) + d, s_v, l_v + (d << 11));
    }
    noc_async_read_barrier();
    cb_push_back(cb_qn, 4u);
    cb_push_back(cb_kn, 4u);
    cb_push_back(cb_q_raw, 4u);
    cb_push_back(cb_k_raw, 4u);
    cb_push_back(cb_v_raw, 4u);

    cb_reserve_back(cb_cs, 4u);
    mda_load_rope_32x32(hdr->pos_ids, k_len, l1_rcache, get_write_ptr(cb_cs), s_rope, cached_pt_lo, cached_pt_hi);
    cb_push_back(cb_cs, 4u);

    constexpr uint16_t NEG_INF_BF16 = 0xCF00u;

    if constexpr (MODE == 2u) {
        uint64_t door[8];
        for (uint32_t b = 0u; b < 8u; ++b) {
            door[b] = get_noc_addr_from_bank_id<true>(b, 0u);
        }
        for (uint32_t u = 0u; u < n_users; ++u) {
            const uint32_t su = u_seq[u];
            const uint32_t r0 = u_r0[u];
            const uint32_t r1 = u_r1[u];
            const uint32_t rlen = u_ring_len[u];
            const uint32_t nb = u_n_blks[u];
            const uint32_t kr_u = ds_pt[su];
            const uint32_t vr_u = ds_pt[16u + su];
            for (uint32_t bi = 0u; bi < nb; ++bi) {
                uint32_t blk_pos0 = bi << 5;
                uint32_t valid_k = (blk_pos0 + 32u <= rlen) ? 32u : (rlen - blk_pos0);
                cb_reserve_back(cb_k_blk, 4u);
                cb_reserve_back(cb_v_blk, 4u);
                cb_reserve_back(cb_mask, 1u);
                uint32_t l_kb = get_write_ptr(cb_k_blk);
                uint32_t l_vb = get_write_ptr(cb_v_blk);
                uint32_t l_mk = get_write_ptr(cb_mask);
                uint32_t pbase = bi * kv_nt + (kh << 2);
                for (uint32_t d = 0u; d < 4u; ++d) {
                    uint32_t pg = pbase + d;
                    uint64_t off = (pg >> 3) << 11;
                    noc_async_read_one_packet(door[pg & 7u] + kr_u + off, l_kb + (d << 11), 2048u);
                    noc_async_read_one_packet(door[pg & 7u] + vr_u + off, l_vb + (d << 11), 2048u);
                }
                mda_fill_bf16(l_mk, NEG_INF_BF16);
                uint16_t* dst = reinterpret_cast<uint16_t*>(l_mk);
                for (uint32_t r = r0; r < r1; ++r) {
                    for (uint32_t c = 0u; c < valid_k; ++c) {
                        dst[mda_tile_off(r, c)] = 0u;
                    }
                }
                mda_fence(l_mk + 508u);
                mda_fence(l_mk + 1020u);
                mda_fence(l_mk + 1532u);
                mda_fence(l_mk + 2044u);
                asm volatile("fence rw, rw" ::: "memory");
                noc_async_read_barrier();
                cb_push_back(cb_k_blk, 4u);
                cb_push_back(cb_v_blk, 4u);
                cb_push_back(cb_mask, 1u);
            }
        }
        cb_reserve_back(cb_mask, 1u);
        uint32_t l_mk_cur = get_write_ptr(cb_mask);
        mda_fill_bf16(l_mk_cur, NEG_INF_BF16);
        uint16_t* dst = reinterpret_cast<uint16_t*>(l_mk_cur);
        for (uint32_t r = 0u; r < k_len; ++r) {
            uint64_t am = hdr->anc_mask[r];
            for (uint32_t c = 0u; c < k_len; ++c) {
                if (((am >> c) & 1ULL) != 0ULL) {
                    dst[mda_tile_off(r, c)] = 0u;
                }
            }
        }
        mda_fence(l_mk_cur + 508u);
        mda_fence(l_mk_cur + 1020u);
        mda_fence(l_mk_cur + 1532u);
        mda_fence(l_mk_cur + 2044u);
        asm volatile("fence rw, rw" ::: "memory");
        cb_push_back(cb_mask, 1u);
        return;
    }

    const uint32_t ring_len = u_ring_len[0];
    const uint32_t n_ring_blks = u_n_blks[0];
    for (uint32_t bi = 0u; bi < n_ring_blks; ++bi) {
        uint32_t blk_pos0 = bi << 5;
        uint32_t valid_k = (blk_pos0 + 32u <= ring_len) ? 32u : (ring_len - blk_pos0);
        cb_reserve_back(cb_k_blk, 4u);
        cb_reserve_back(cb_v_blk, 4u);
        cb_reserve_back(cb_mask, 1u);
        uint32_t l_kb = get_write_ptr(cb_k_blk);
        uint32_t l_vb = get_write_ptr(cb_v_blk);
        uint32_t l_mk = get_write_ptr(cb_mask);
        uint32_t pbase = bi * kv_nt + (kh << 2);
        for (uint32_t d = 0u; d < 4u; ++d) {
            noc_async_read_page(pbase + d, s_kr, l_kb + (d << 11));
            noc_async_read_page(pbase + d, s_vr, l_vb + (d << 11));
        }
        mda_fill_bf16(l_mk, NEG_INF_BF16);
        uint16_t* dst = reinterpret_cast<uint16_t*>(l_mk);
        for (uint32_t r = 0u; r < k_len; ++r) {
            for (uint32_t c = 0u; c < valid_k; ++c) {
                dst[mda_tile_off(r, c)] = 0u;
            }
        }
        mda_fence(l_mk + 508u);
        mda_fence(l_mk + 1020u);
        mda_fence(l_mk + 1532u);
        mda_fence(l_mk + 2044u);
        asm volatile("fence rw, rw" ::: "memory");
        noc_async_read_barrier();
        cb_push_back(cb_k_blk, 4u);
        cb_push_back(cb_v_blk, 4u);
        cb_push_back(cb_mask, 1u);
    }

    cb_reserve_back(cb_mask, 1u);
    uint32_t l_mk_cur = get_write_ptr(cb_mask);
    mda_fill_bf16(l_mk_cur, NEG_INF_BF16);
    uint16_t* dst = reinterpret_cast<uint16_t*>(l_mk_cur);
    for (uint32_t r = 0u; r < k_len; ++r) {
        for (uint32_t c = 0u; c < k_len; ++c) {
            if (causal_blk == 0u || c <= r) {
                dst[mda_tile_off(r, c)] = 0u;
            }
        }
    }
    mda_fence(l_mk_cur + 508u);
    mda_fence(l_mk_cur + 1020u);
    mda_fence(l_mk_cur + 1532u);
    mda_fence(l_mk_cur + 2044u);
    asm volatile("fence rw, rw" ::: "memory");
    cb_push_back(cb_mask, 1u);
}
