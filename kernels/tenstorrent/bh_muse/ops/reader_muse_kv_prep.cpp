#include <cstdint>
#include "api/dataflow/dataflow_api.h"
#include "../bh_muse_layout.hpp"

namespace {

FORCE_INLINE void mkp_fence(uint32_t addr) {
    const uint32_t v = *reinterpret_cast<const volatile uint32_t*>(addr);
    asm volatile("addi zero, %0, 0" :: "r"(v) : "memory");
}

static inline void mkp_fill_bf16(uint32_t l1_addr, uint16_t val) {
    uint32_t v32 = (static_cast<uint32_t>(val) << 16) | val;
    uint32_t* p = reinterpret_cast<uint32_t*>(l1_addr);
    for (uint32_t i = 0u; i < 512u; ++i) {
        p[i] = v32;
    }
    mkp_fence(l1_addr + 2044u);
}

static inline void mkp_zero_tile(uint32_t l1_addr) {
    uint32_t* p = reinterpret_cast<uint32_t*>(l1_addr);
    for (uint32_t i = 0u; i < 512u; ++i) {
        p[i] = 0u;
    }
    mkp_fence(l1_addr + 2044u);
}

FORCE_INLINE float mkp_bf16_to_f32(uint16_t b) {
    return __builtin_bit_cast(float, static_cast<uint32_t>(b) << 16);
}

FORCE_INLINE uint16_t mkp_f32_to_bf16(float x) {
    uint32_t u = __builtin_bit_cast(uint32_t, x);
    u += 0x7FFFu + ((u >> 16) & 1u);
    return static_cast<uint16_t>(u >> 16);
}

template <typename RopeAcc>
static inline void mkp_load_rope_32x32(
    const int32_t* pos_ids,
    uint32_t rows,
    uint32_t l1_rcache,
    uint32_t l1_cs_base,
    const RopeAcc& s_rope
) {
    const uint32_t c0_dst = l1_cs_base + 0u * 2048u;
    const uint32_t s0_dst = l1_cs_base + 1u * 2048u;
    const uint32_t c1_dst = l1_cs_base + 2u * 2048u;
    const uint32_t s1_dst = l1_cs_base + 3u * 2048u;
    const uint32_t lo_base = l1_rcache;
    const uint32_t hi_base = l1_rcache + 4u * 2048u;

    mkp_fill_bf16(c0_dst, 0x3F80u);
    mkp_zero_tile(s0_dst);
    mkp_fill_bf16(c1_dst, 0x3F80u);
    mkp_zero_tile(s1_dst);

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
                float clo = mkp_bf16_to_f32(cl[o_lo + c]);
                float slo = mkp_bf16_to_f32(sl[o_lo + c]);
                float chi = mkp_bf16_to_f32(ch[o_hi + c]);
                float shi = mkp_bf16_to_f32(sh[o_hi + c]);
                cd[o_d + c] = mkp_f32_to_bf16(clo * chi - slo * shi);
                sd[o_d + c] = mkp_f32_to_bf16(slo * chi + clo * shi);
            }
        }
    };

    uint32_t cached_pt_lo = 0xFFFFFFFFu;
    uint32_t cached_pt_hi = 0xFFFFFFFFu;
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
    mkp_fence(c0_dst + 2044u);
    mkp_fence(s0_dst + 2044u);
    mkp_fence(c1_dst + 2044u);
    mkp_fence(s1_dst + 2044u);
    asm volatile("fence rw, rw" ::: "memory");
}

}

void kernel_main() {
    constexpr uint32_t IS_SWA = get_compile_time_arg_val(0);
    constexpr uint32_t KV_MODE = get_compile_time_arg_val(1);
    constexpr auto s_ctrl_args = TensorAccessorArgs<2>();
    constexpr auto s_k_args = TensorAccessorArgs<s_ctrl_args.next_compile_time_args_offset()>();
    constexpr auto s_v_args = TensorAccessorArgs<s_k_args.next_compile_time_args_offset()>();
    constexpr auto s_kn_args = TensorAccessorArgs<s_v_args.next_compile_time_args_offset()>();
    constexpr auto s_rope_args = TensorAccessorArgs<s_kn_args.next_compile_time_args_offset()>();
    constexpr auto s_fwht_args = TensorAccessorArgs<s_rope_args.next_compile_time_args_offset()>();

    const uint32_t ctrl_addr = get_common_arg_val<uint32_t>(0);
    const uint32_t k_addr = get_common_arg_val<uint32_t>(1);
    const uint32_t v_addr = get_common_arg_val<uint32_t>(2);
    const uint32_t kn_addr = get_common_arg_val<uint32_t>(3);
    const uint32_t rope_addr = get_common_arg_val<uint32_t>(4);
    const uint32_t fwht_addr = get_common_arg_val<uint32_t>(5);
    const uint32_t mt_total = get_common_arg_val<uint32_t>(6);
    const uint32_t rect_w = get_common_arg_val<uint32_t>(7);
    const uint32_t n_workers = get_common_arg_val<uint32_t>(8);

    const uint32_t cid = get_absolute_logical_y() * rect_w + get_absolute_logical_x();
    const uint32_t total_jobs = mt_total * 2u;
    if (cid >= n_workers || cid >= total_jobs) {
        return;
    }

    const auto s_ctrl = TensorAccessor(s_ctrl_args, ctrl_addr);
    const auto s_k = TensorAccessor(s_k_args, k_addr);
    const auto s_v = TensorAccessor(s_v_args, v_addr);
    const auto s_kn = TensorAccessor(s_kn_args, kn_addr);
    const auto s_rope = TensorAccessor(s_rope_args, rope_addr);
    const auto s_fwht = TensorAccessor(s_fwht_args, fwht_addr);

    constexpr tt::CBIndex cb_k_raw = tt::CBIndex::c_0;
    constexpr tt::CBIndex cb_v_raw = tt::CBIndex::c_1;
    constexpr tt::CBIndex cb_kn = tt::CBIndex::c_2;
    constexpr tt::CBIndex cb_cs = tt::CBIndex::c_3;
    constexpr tt::CBIndex cb_fwht = tt::CBIndex::c_4;
    constexpr tt::CBIndex cb_ctrl = tt::CBIndex::c_28;
    constexpr tt::CBIndex cb_rcache = tt::CBIndex::c_31;

    const uint32_t l1_ctrl = get_write_ptr(cb_ctrl);
    const uint32_t l1_rcache = get_write_ptr(cb_rcache);
    for (uint32_t p = 0u; p < MUSE_CTRL_PAGES; ++p) {
        noc_async_read_page(p, s_ctrl, l1_ctrl + (p << 12));
    }
    cb_reserve_back(cb_kn, 4u);
    uint32_t l_kn = get_write_ptr(cb_kn);
    for (uint32_t d = 0u; d < 4u; ++d) {
        noc_async_read_page(d, s_kn, l_kn + (d << 11));
    }
    if constexpr (KV_MODE == 4u) {
        cb_reserve_back(cb_fwht, 2u);
        uint32_t l_fw = get_write_ptr(cb_fwht);
        noc_async_read_page(0u, s_fwht, l_fw);
        noc_async_read_page(1u, s_fwht, l_fw + 2048u);
    }
    noc_async_read_barrier();
    invalidate_l1_cache();
    cb_push_back(cb_kn, 4u);
    if constexpr (KV_MODE == 4u) {
        cb_push_back(cb_fwht, 2u);
    }

    const MuseCtrlHeader* hdr = reinterpret_cast<const MuseCtrlHeader*>(l1_ctrl);
    uint32_t m_tokens = hdr->m_tokens;
    if (m_tokens == 0u) m_tokens = 1u;
    if (m_tokens > MUSE_MAX_M_PF) m_tokens = MUSE_MAX_M_PF;

    for (uint32_t job = cid; job < total_jobs; job += n_workers) {
        const uint32_t kh = job & 1u;
        const uint32_t tm = job >> 1;
        uint32_t base_t = tm << 5;
        uint32_t rows = (base_t < m_tokens) ? (m_tokens - base_t) : 0u;
        if (rows > 32u) rows = 32u;

        cb_reserve_back(cb_k_raw, 4u);
        cb_reserve_back(cb_v_raw, 4u);
        uint32_t l_k = get_write_ptr(cb_k_raw);
        uint32_t l_v = get_write_ptr(cb_v_raw);
        uint32_t kv_base = tm * 8u + (kh << 2);
        for (uint32_t d = 0u; d < 4u; ++d) {
            noc_async_read_page(kv_base + d, s_k, l_k + (d << 11));
            noc_async_read_page(kv_base + d, s_v, l_v + (d << 11));
        }
        noc_async_read_barrier();
        cb_push_back(cb_k_raw, 4u);
        cb_push_back(cb_v_raw, 4u);

        if constexpr (IS_SWA != 0u) {
            cb_reserve_back(cb_cs, 4u);
            mkp_load_rope_32x32(hdr->pos_ids + base_t, rows, l1_rcache, get_write_ptr(cb_cs), s_rope);
            cb_push_back(cb_cs, 4u);
        }
    }
}
