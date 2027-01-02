#include <cstdint>
#include "api/dataflow/dataflow_api.h"
#include "../bh_muse_layout.hpp"

namespace {

FORCE_INLINE void ma_fence(uint32_t addr) {
    const uint32_t v = *reinterpret_cast<const volatile uint32_t*>(addr);
    asm volatile("addi zero, %0, 0" :: "r"(v) : "memory");
}

FORCE_INLINE uint32_t ma_tile_off(uint32_t r, uint32_t c) {
    uint32_t face = ((r >> 4) << 1) | (c >> 4);
    return (face << 8) + ((r & 15u) << 4) + (c & 15u);
}

static inline void ma_fill_tile_bf16(uint32_t l1_addr, uint16_t val) {
    uint32_t v32 = (static_cast<uint32_t>(val) << 16) | val;
    uint32_t* p = reinterpret_cast<uint32_t*>(l1_addr);
    for (uint32_t i = 0u; i < 512u; ++i) {
        p[i] = v32;
    }
    ma_fence(l1_addr + 2044u);
}

static inline void ma_zero_tile(uint32_t l1_addr) {
    uint32_t* p = reinterpret_cast<uint32_t*>(l1_addr);
    for (uint32_t i = 0u; i < 512u; ++i) {
        p[i] = 0u;
    }
    ma_fence(l1_addr + 2044u);
}

static inline uint64_t ma_global_kv_noc(
    const uint32_t* kvpt,
    uint32_t is_v,
    uint32_t kh,
    uint32_t abs_blk,
    uint32_t d,
    uint32_t tbytes
) {
    uint32_t slab_id = abs_blk >> 7;
    uint32_t local_blk = abs_blk & 127u;
    uint32_t slab_addr = kvpt[(slab_id << 1) + is_v];
    uint32_t bank_id = (kh << 2) + d;
    uint32_t off = local_blk * tbytes;
    return get_noc_addr_from_bank_id<true>(bank_id, slab_addr + off);
}

static inline uint64_t ma_swa_kv_noc(
    uint32_t ring_addr,
    uint32_t kh,
    uint32_t ring_blk,
    uint32_t d,
    uint32_t tbytes
) {
    uint32_t bank_id = (kh << 2) + d;
    uint32_t off = (ring_blk & 127u) * tbytes;
    return get_noc_addr_from_bank_id<true>(bank_id, ring_addr + off);
}

FORCE_INLINE float ma_bf16_to_f32(uint16_t b) {
    return __builtin_bit_cast(float, static_cast<uint32_t>(b) << 16);
}

FORCE_INLINE uint16_t ma_f32_to_bf16(float x) {
    uint32_t u = __builtin_bit_cast(uint32_t, x);
    u += 0x7FFFu + ((u >> 16) & 1u);
    return static_cast<uint16_t>(u >> 16);
}

template <typename RopeAcc>
static inline void ma_load_rope_32x32(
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

    ma_fill_tile_bf16(c0_dst, 0x3F80u);
    ma_zero_tile(s0_dst);
    ma_fill_tile_bf16(c1_dst, 0x3F80u);
    ma_zero_tile(s1_dst);

    auto copy_row_from_l1 = [&](uint32_t src_tile, uint32_t src_r, uint32_t dst_tile, uint32_t dst_r) {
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

    auto combine_row_from_l1 = [&](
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
                float clo = ma_bf16_to_f32(cl[o_lo + c]);
                float slo = ma_bf16_to_f32(sl[o_lo + c]);
                float chi = ma_bf16_to_f32(ch[o_hi + c]);
                float shi = ma_bf16_to_f32(sh[o_hi + c]);
                cd[o_d + c] = ma_f32_to_bf16(clo * chi - slo * shi);
                sd[o_d + c] = ma_f32_to_bf16(slo * chi + clo * shi);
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
            copy_row_from_l1(lo_base + 0u * 2048u, pr_lo, c0_dst, r);
            copy_row_from_l1(lo_base + 1u * 2048u, pr_lo, s0_dst, r);
            copy_row_from_l1(lo_base + 2u * 2048u, pr_lo, c1_dst, r);
            copy_row_from_l1(lo_base + 3u * 2048u, pr_lo, s1_dst, r);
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
            combine_row_from_l1(
                lo_base + 0u * 2048u, lo_base + 1u * 2048u, pr_lo,
                hi_base + 0u * 2048u, hi_base + 1u * 2048u, pr_hi,
                c0_dst, s0_dst, r
            );
            combine_row_from_l1(
                lo_base + 2u * 2048u, lo_base + 3u * 2048u, pr_lo,
                hi_base + 2u * 2048u, hi_base + 3u * 2048u, pr_hi,
                c1_dst, s1_dst, r
            );
        }
    }
    ma_fence(c0_dst + 2044u);
    ma_fence(s0_dst + 2044u);
    ma_fence(c1_dst + 2044u);
    ma_fence(s1_dst + 2044u);
    asm volatile("fence rw, rw" ::: "memory");
}

static inline void ma_build_mask_tile(
    uint32_t l1_mask,
    uint32_t rows,
    const int32_t* q_pos,
    uint32_t blk_pos0,
    uint32_t valid_k_rows,
    uint32_t is_swa,
    uint32_t swa_win,
    uint32_t is_cur_blk,
    uint32_t is_tree,
    const uint64_t* anc_mask,
    uint32_t is_multi_seq,
    uint32_t seq_row_mask
) {
    constexpr uint16_t NEG_INF_BF16 = 0xCF00u;
    if (is_cur_blk == 0u && is_tree == 0u && is_multi_seq == 0u && valid_k_rows == 32u && rows > 0u) {
        int32_t min_qp = q_pos[0];
        int32_t max_qp = q_pos[rows - 1u];
        int32_t blk_end = static_cast<int32_t>(blk_pos0 + 31u);
        bool all_causal = (blk_end <= min_qp);
        bool all_in_win = (is_swa == 0u) || (max_qp >= static_cast<int32_t>(blk_pos0) && static_cast<uint32_t>(max_qp - static_cast<int32_t>(blk_pos0)) < swa_win);
        if (all_causal && all_in_win) {
            ma_zero_tile(l1_mask);
            ma_fence(l1_mask + 508u);
            ma_fence(l1_mask + 1020u);
            ma_fence(l1_mask + 1532u);
            ma_fence(l1_mask + 2044u);
            asm volatile("fence rw, rw" ::: "memory");
            return;
        }
    }
    ma_fill_tile_bf16(l1_mask, NEG_INF_BF16);
    uint16_t* dst = reinterpret_cast<uint16_t*>(l1_mask);
    if (is_multi_seq != 0u && is_cur_blk == 0u) {
        uint32_t m = seq_row_mask;
        while (m != 0u) {
            uint32_t r = static_cast<uint32_t>(__builtin_ctz(m));
            m &= (m - 1u);
            if (r >= rows) {
                break;
            }
            int32_t qp = q_pos[r];
            uint32_t df = (r >> 4) << 1;
            uint32_t dr = (r & 15u) << 4;
            uint16_t* r0 = dst + (df << 8) + dr;
            uint16_t* r1 = dst + ((df + 1u) << 8) + dr;
            for (uint32_t c = 0u; c < valid_k_rows; ++c) {
                int32_t kp = static_cast<int32_t>(blk_pos0 + c);
                if (kp <= qp && (is_swa == 0u || static_cast<uint32_t>(qp - kp) < swa_win)) {
                    if (c < 16u) {
                        r0[c] = 0u;
                    } else {
                        r1[c - 16u] = 0u;
                    }
                }
            }
        }
        ma_fence(l1_mask + 508u);
        ma_fence(l1_mask + 1020u);
        ma_fence(l1_mask + 1532u);
        ma_fence(l1_mask + 2044u);
        asm volatile("fence rw, rw" ::: "memory");
        return;
    }
    for (uint32_t r = 0u; r < rows; ++r) {
        if (is_multi_seq != 0u && ((seq_row_mask >> r) & 1u) == 0u) {
            continue;
        }
        int32_t qp = q_pos[r];
        if (is_cur_blk != 0u) {
            if (is_tree != 0u) {
                uint64_t am = anc_mask[r];
                for (uint32_t c = 0u; c < valid_k_rows; ++c) {
                    if ((am >> c) & 1ULL) {
                        dst[ma_tile_off(r, c)] = 0u;
                    }
                }
            } else if (is_multi_seq != 0u) {
                dst[ma_tile_off(r, r)] = 0u;
            } else {
                for (uint32_t c = 0u; c < valid_k_rows; ++c) {
                    if (c <= r) {
                        dst[ma_tile_off(r, c)] = 0u;
                    }
                }
            }
        } else {
            for (uint32_t c = 0u; c < valid_k_rows; ++c) {
                int32_t kp = static_cast<int32_t>(blk_pos0 + c);
                if (kp <= qp) {
                    if (is_swa == 0u || static_cast<uint32_t>(qp - kp) < swa_win) {
                        dst[ma_tile_off(r, c)] = 0u;
                    }
                }
            }
        }
    }
    ma_fence(l1_mask + 508u);
    ma_fence(l1_mask + 1020u);
    ma_fence(l1_mask + 1532u);
    ma_fence(l1_mask + 2044u);
    asm volatile("fence rw, rw" ::: "memory");
}

}

void kernel_main() {
    constexpr uint32_t IS_SWA = get_compile_time_arg_val(0);
    constexpr uint32_t KV_MODE = get_compile_time_arg_val(1);
    constexpr uint32_t PF_SPLIT = get_compile_time_arg_val(2);
    constexpr uint32_t MULTI_SPLIT = get_compile_time_arg_val(3);
    constexpr auto s_ctrl_args = TensorAccessorArgs<4>();
    constexpr auto s_q_args = TensorAccessorArgs<s_ctrl_args.next_compile_time_args_offset()>();
    constexpr auto s_g_args = TensorAccessorArgs<s_q_args.next_compile_time_args_offset()>();
    constexpr auto s_k_args = TensorAccessorArgs<s_g_args.next_compile_time_args_offset()>();
    constexpr auto s_v_args = TensorAccessorArgs<s_k_args.next_compile_time_args_offset()>();
    constexpr auto s_qn_args = TensorAccessorArgs<s_v_args.next_compile_time_args_offset()>();
    constexpr auto s_kn_args = TensorAccessorArgs<s_qn_args.next_compile_time_args_offset()>();
    constexpr auto s_rope_args = TensorAccessorArgs<s_kn_args.next_compile_time_args_offset()>();
    constexpr auto s_kvpt_args = TensorAccessorArgs<s_rope_args.next_compile_time_args_offset()>();
    constexpr auto s_fwht_args = TensorAccessorArgs<s_kvpt_args.next_compile_time_args_offset()>();

    const uint32_t ctrl_addr = get_common_arg_val<uint32_t>(0);
    const uint32_t q_addr = get_common_arg_val<uint32_t>(1);
    const uint32_t g_addr = get_common_arg_val<uint32_t>(2);
    const uint32_t k_addr = get_common_arg_val<uint32_t>(3);
    const uint32_t v_addr = get_common_arg_val<uint32_t>(4);
    const uint32_t qn_addr = get_common_arg_val<uint32_t>(5);
    const uint32_t kn_addr = get_common_arg_val<uint32_t>(6);
    const uint32_t rope_addr = get_common_arg_val<uint32_t>(7);
    const uint32_t kvpt_addr = get_common_arg_val<uint32_t>(8);
    const uint32_t fwht_addr = get_common_arg_val<uint32_t>(9);
    const uint32_t swa_k_addr = get_common_arg_val<uint32_t>(10);
    const uint32_t swa_v_addr = get_common_arg_val<uint32_t>(11);
    const uint32_t swa_win = get_common_arg_val<uint32_t>(12);
    const uint32_t glob_li = get_common_arg_val<uint32_t>(13);
    const uint32_t n_glob_layers = get_common_arg_val<uint32_t>(14);
    const uint32_t mt_total = get_common_arg_val<uint32_t>(15);
    const uint32_t sync_l1_addr = get_common_arg_val<uint32_t>(16);
    const uint32_t sem_kv_ready_addr = get_semaphore(get_common_arg_val<uint32_t>(17));
    const uint32_t rect_w = get_common_arg_val<uint32_t>(18);

    const uint32_t cid = get_absolute_logical_y() * rect_w + get_absolute_logical_x();
    constexpr uint32_t N_SPLITS = (PF_SPLIT > 1u) ? PF_SPLIT : 1u;
    constexpr uint32_t MS_SPLITS = (MULTI_SPLIT > 1u) ? MULTI_SPLIT : 1u;
    constexpr uint32_t TOTAL_SPLITS = (PF_SPLIT > 1u) ? PF_SPLIT : MS_SPLITS;
    if (cid >= 32u * TOTAL_SPLITS) {
        return;
    }
    const uint32_t h = (TOTAL_SPLITS > 1u) ? (cid / TOTAL_SPLITS) : cid;
    const uint32_t split_id = (PF_SPLIT > 1u) ? (cid % N_SPLITS) : 0u;
    const uint32_t ms_id = (MULTI_SPLIT > 1u) ? (cid % MS_SPLITS) : 0u;
    const uint32_t kh = h >> 4;
    const uint32_t qh_in_kv = h & 15u;

    const auto s_ctrl = TensorAccessor(s_ctrl_args, ctrl_addr);
    const auto s_q = TensorAccessor(s_q_args, q_addr);
    const auto s_g = TensorAccessor(s_g_args, g_addr);
    const auto s_k = TensorAccessor(s_k_args, k_addr);
    const auto s_v = TensorAccessor(s_v_args, v_addr);
    const auto s_qn = TensorAccessor(s_qn_args, qn_addr);
    const auto s_kn = TensorAccessor(s_kn_args, kn_addr);
    const auto s_rope = TensorAccessor(s_rope_args, rope_addr);
    const auto s_kvpt = TensorAccessor(s_kvpt_args, kvpt_addr);
    const auto s_fwht = TensorAccessor(s_fwht_args, fwht_addr);

    constexpr tt::CBIndex cb_q_raw = tt::CBIndex::c_0;
    constexpr tt::CBIndex cb_k_raw = tt::CBIndex::c_1;
    constexpr tt::CBIndex cb_v_raw = tt::CBIndex::c_2;
    constexpr tt::CBIndex cb_gate = tt::CBIndex::c_3;
    constexpr tt::CBIndex cb_qn = tt::CBIndex::c_4;
    constexpr tt::CBIndex cb_kn = tt::CBIndex::c_5;
    constexpr tt::CBIndex cb_cs = tt::CBIndex::c_6;
    constexpr tt::CBIndex cb_fwht = tt::CBIndex::c_7;
    constexpr tt::CBIndex cb_k_blk = tt::CBIndex::c_8;
    constexpr tt::CBIndex cb_v_blk = tt::CBIndex::c_9;
    constexpr tt::CBIndex cb_mask = tt::CBIndex::c_10;
    constexpr tt::CBIndex cb_ctrl = tt::CBIndex::c_28;
    constexpr tt::CBIndex cb_kvpt = tt::CBIndex::c_29;
    constexpr tt::CBIndex cb_rcache = tt::CBIndex::c_31;

    constexpr uint32_t kv_tbytes = (KV_MODE == 4u) ? MUSE_TILE_BFP4 : MUSE_TILE_BF16;

    const uint32_t l1_ctrl = get_write_ptr(cb_ctrl);
    const uint32_t l1_kvpt = get_write_ptr(cb_kvpt);
    const uint32_t l1_rcache = get_write_ptr(cb_rcache);

    for (uint32_t p = 0u; p < MUSE_CTRL_PAGES; ++p) {
        noc_async_read_page(p, s_ctrl, l1_ctrl + (p << 12));
    }
    if constexpr (IS_SWA == 0u) {
        noc_async_read_page(glob_li, s_kvpt, l1_kvpt);
    } else if (swa_k_addr == 0u) {
        noc_async_read_page(glob_li, s_kvpt, l1_kvpt);
    }
    noc_async_read_barrier();
    invalidate_l1_cache();

    const MuseCtrlHeader* hdr = reinterpret_cast<const MuseCtrlHeader*>(l1_ctrl);
    uint32_t m_tokens = hdr->m_tokens;
    if (m_tokens == 0u) m_tokens = 1u;
    if (m_tokens > MUSE_MAX_M_PF) m_tokens = MUSE_MAX_M_PF;
    const uint32_t is_tree = hdr->is_tree;
    const uint32_t is_multi_seq = hdr->ctrl_flags & MUSE_CTRL_FLAG_MULTI_SEQ;
    const uint32_t mt = (mt_total > 0u) ? mt_total : ((m_tokens + 31u) >> 5);

    cb_reserve_back(cb_qn, 4u);
    uint32_t l_qn = get_write_ptr(cb_qn);
    for (uint32_t d = 0u; d < 4u; ++d) {
        noc_async_read_page(d, s_qn, l_qn + (d << 11));
    }
    if constexpr (PF_SPLIT <= 1u) {
        cb_reserve_back(cb_kn, 4u);
        uint32_t l_kn = get_write_ptr(cb_kn);
        for (uint32_t d = 0u; d < 4u; ++d) {
            noc_async_read_page(d, s_kn, l_kn + (d << 11));
        }
    }
    if constexpr (KV_MODE == 4u) {
        cb_reserve_back(cb_fwht, 2u);
        uint32_t l_fw = get_write_ptr(cb_fwht);
        noc_async_read_page(0u, s_fwht, l_fw);
        noc_async_read_page(1u, s_fwht, l_fw + 2048u);
    }
    noc_async_read_barrier();
    cb_push_back(cb_qn, 4u);
    if constexpr (PF_SPLIT <= 1u) {
        cb_push_back(cb_kn, 4u);
    }
    if constexpr (KV_MODE == 4u) {
        cb_push_back(cb_fwht, 2u);
    }

    volatile uint32_t* sp = reinterpret_cast<volatile uint32_t*>(sync_l1_addr);
    volatile tt_l1_ptr uint32_t* sem_kv_ready = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(sem_kv_ready_addr);
    const uint32_t* kvpt = reinterpret_cast<const uint32_t*>(l1_kvpt);
    uint32_t cached_pt_lo = 0xFFFFFFFFu;
    uint32_t cached_pt_hi = 0xFFFFFFFFu;

    if constexpr (PF_SPLIT > 1u) {
        for (uint32_t tm = split_id; tm < mt; tm += N_SPLITS) {
            uint32_t base_t = tm << 5;
            uint32_t rows = m_tokens - base_t;
            if (rows > 32u) rows = 32u;
            const int32_t* q_pos = hdr->pos_ids + base_t;
            uint32_t own_blk = (hdr->kv_len >> 5) + tm;
            uint32_t first_blk = 0u;
            if constexpr (IS_SWA != 0u) {
                int32_t min_p = (q_pos[0] > static_cast<int32_t>(swa_win)) ? (q_pos[0] - static_cast<int32_t>(swa_win)) : 0;
                first_blk = static_cast<uint32_t>(min_p) >> 5;
                if (first_blk > own_blk) first_blk = own_blk;
            }
            uint32_t n_blks = own_blk - first_blk + 1u;

            sp[1] = mt;
            sp[2] = n_blks;
            sp[3] = 0u;
            sp[4] = rows;
            sp[5] = hdr->kv_len + base_t;
            sp[6] = 0u;
            sp[16] = 0u;
            sp[32] = 0u;
            sp[48] = 0u;
            sp[64] = 0u;
            ma_fence(sync_l1_addr + 256u);
            asm volatile("fence rw, rw" ::: "memory");
            sp[0] = 0x80000000u | (tm + 1u);
            ma_fence(sync_l1_addr);
            do {
                invalidate_l1_cache();
                asm volatile("fence" ::: "memory");
            } while (sp[16] == 0u || sp[32] == 0u || sp[48] == 0u || sp[64] == 0u);
            asm volatile("fence rw, rw" ::: "memory");
            sp[0] = 0u;
            ma_fence(sync_l1_addr);

            cb_reserve_back(cb_q_raw, 4u);
            cb_reserve_back(cb_gate, 4u);
            uint32_t l_q = get_write_ptr(cb_q_raw);
            uint32_t l_g = get_write_ptr(cb_gate);
            uint32_t q_base = tm * 128u + (h << 2);
            for (uint32_t d = 0u; d < 4u; ++d) {
                noc_async_read_page(q_base + d, s_q, l_q + (d << 11));
                noc_async_read_page(q_base + d, s_g, l_g + (d << 11));
            }
            noc_async_read_barrier();
            cb_push_back(cb_q_raw, 4u);
            cb_push_back(cb_gate, 4u);

            if constexpr (IS_SWA != 0u) {
                cb_reserve_back(cb_cs, 4u);
                ma_load_rope_32x32(q_pos, rows, l1_rcache, get_write_ptr(cb_cs), s_rope, cached_pt_lo, cached_pt_hi);
                cb_push_back(cb_cs, 4u);
            }

            auto issue_pf_kv = [&](uint32_t bi_idx, uint32_t l_kb, uint32_t l_vb) {
                const uint32_t abs_blk = first_blk + bi_idx;
                noc_async_read_set_trid(1u + (bi_idx % 12u));
                for (uint32_t d = 0u; d < 4u; ++d) {
                    if constexpr (IS_SWA != 0u) {
                        noc_async_read_one_packet(ma_swa_kv_noc(swa_k_addr, kh, abs_blk, d, kv_tbytes), l_kb + d * kv_tbytes, kv_tbytes);
                        noc_async_read_one_packet(ma_swa_kv_noc(swa_v_addr, kh, abs_blk, d, kv_tbytes), l_vb + d * kv_tbytes, kv_tbytes);
                    } else {
                        noc_async_read_one_packet(ma_global_kv_noc(kvpt, 0u, kh, abs_blk, d, kv_tbytes), l_kb + d * kv_tbytes, kv_tbytes);
                        noc_async_read_one_packet(ma_global_kv_noc(kvpt, 1u, kh, abs_blk, d, kv_tbytes), l_vb + d * kv_tbytes, kv_tbytes);
                    }
                }
            };

            if (n_blks > 0u) {
                cb_reserve_back(cb_k_blk, 4u);
                cb_reserve_back(cb_v_blk, 4u);
                issue_pf_kv(0u, get_write_ptr(cb_k_blk), get_write_ptr(cb_v_blk));
                for (uint32_t bi = 0u; bi < n_blks; ++bi) {
                    const uint32_t abs_blk = first_blk + bi;
                    const uint32_t valid_k = (abs_blk == own_blk) ? rows : 32u;
                    cb_reserve_back(cb_mask, 1u);
                    ma_build_mask_tile(get_write_ptr(cb_mask), rows, q_pos, abs_blk << 5, valid_k, IS_SWA, swa_win, 0u, 0u, hdr->anc_mask, 0u, 0u);
                    while (!noc_cmd_buf_ready(noc_index, read_cmd_buf) ||
                           !ncrisc_noc_read_with_transaction_id_flushed(noc_index, 1u + (bi % 12u))) {
                    }
                    cb_push_back(cb_k_blk, 4u);
                    cb_push_back(cb_v_blk, 4u);
                    cb_push_back(cb_mask, 1u);
                    if (bi + 1u < n_blks) {
                        cb_reserve_back(cb_k_blk, 4u);
                        cb_reserve_back(cb_v_blk, 4u);
                        issue_pf_kv(bi + 1u, get_write_ptr(cb_k_blk), get_write_ptr(cb_v_blk));
                    }
                }
                noc_async_read_barrier();
                while (!noc_cmd_buf_ready(noc_index, read_cmd_buf)) {
                }
                noc_async_read_set_trid(0u);
            }
        }
        return;
    }

    for (uint32_t tm = 0u; tm < mt; ++tm) {
        if (tm > 0u) {
            noc_semaphore_wait(sem_kv_ready, tm);
            invalidate_l1_cache();
        }
        uint32_t base_t = tm << 5;
        uint32_t rows = m_tokens - base_t;
        if (rows > 32u) rows = 32u;
        const int32_t* q_pos = hdr->pos_ids + base_t;

        uint32_t first_past_blk = 0u;
        uint32_t n_past_blks = 0u;
        uint32_t rem_past = 0u;
        uint32_t cur_kv_len = hdr->kv_len + base_t;
        if (is_multi_seq == 0u) {
            uint32_t total_past_blks = (cur_kv_len + 31u) >> 5;
            rem_past = cur_kv_len & 31u;
            if constexpr (IS_SWA != 0u) {
                int32_t min_p = (q_pos[0] > static_cast<int32_t>(swa_win)) ? (q_pos[0] - static_cast<int32_t>(swa_win)) : 0;
                first_past_blk = static_cast<uint32_t>(min_p) >> 5;
            } else {
                first_past_blk = 0u;
            }
            n_past_blks = (total_past_blks > first_past_blk) ? (total_past_blks - first_past_blk) : 0u;
        } else {
            uint32_t total_blks = 0u;
            uint32_t u_idx = 0u;
            uint32_t r = 0u;
            while (r < rows) {
                uint32_t seq_u = hdr->row_seq[r];
                uint32_t r0 = r;
                while (r < rows && hdr->row_seq[r] == seq_u) {
                    ++r;
                }
                if ((u_idx % MS_SPLITS) == ms_id) {
                    uint32_t klen_u = hdr->row_kv_len[r0];
                    uint32_t nb = (klen_u + 31u) >> 5;
                    uint32_t first_b = 0u;
                    if constexpr (IS_SWA != 0u) {
                        int32_t mp = (q_pos[r0] > static_cast<int32_t>(swa_win)) ? (q_pos[r0] - static_cast<int32_t>(swa_win)) : 0;
                        first_b = static_cast<uint32_t>(mp) >> 5;
                    }
                    if (nb > first_b) {
                        total_blks += (nb - first_b);
                    }
                }
                ++u_idx;
            }
            n_past_blks = total_blks;
        }

        sp[1] = mt;
        sp[2] = n_past_blks;
        sp[3] = (qh_in_kv == 0u) ? 1u : 0u;
        sp[4] = rows;
        sp[5] = cur_kv_len;
        sp[6] = is_multi_seq;
        sp[16] = 0u;
        sp[32] = 0u;
        sp[48] = 0u;
        sp[64] = 0u;
        ma_fence(sync_l1_addr + 256u);
        asm volatile("fence rw, rw" ::: "memory");
        sp[0] = 0x80000000u | (tm + 1u);
        ma_fence(sync_l1_addr);
        do {
            invalidate_l1_cache();
            asm volatile("fence" ::: "memory");
        } while (sp[16] == 0u || sp[32] == 0u || sp[48] == 0u || sp[64] == 0u);
        asm volatile("fence rw, rw" ::: "memory");
        sp[0] = 0u;
        ma_fence(sync_l1_addr);

        cb_reserve_back(cb_q_raw, 4u);
        cb_reserve_back(cb_k_raw, 4u);
        cb_reserve_back(cb_v_raw, 4u);
        cb_reserve_back(cb_gate, 4u);
        uint32_t l_q = get_write_ptr(cb_q_raw);
        uint32_t l_k = get_write_ptr(cb_k_raw);
        uint32_t l_v = get_write_ptr(cb_v_raw);
        uint32_t l_g = get_write_ptr(cb_gate);
        uint32_t q_base = tm * 128u + (h << 2);
        uint32_t kv_base = tm * 8u + (kh << 2);
        for (uint32_t d = 0u; d < 4u; ++d) {
            noc_async_read_page(q_base + d, s_q, l_q + (d << 11));
            noc_async_read_page(q_base + d, s_g, l_g + (d << 11));
            noc_async_read_page(kv_base + d, s_k, l_k + (d << 11));
            noc_async_read_page(kv_base + d, s_v, l_v + (d << 11));
        }
        noc_async_read_barrier();
        cb_push_back(cb_q_raw, 4u);
        cb_push_back(cb_k_raw, 4u);
        cb_push_back(cb_v_raw, 4u);
        cb_push_back(cb_gate, 4u);

        if constexpr (IS_SWA != 0u) {
            cb_reserve_back(cb_cs, 4u);
            ma_load_rope_32x32(q_pos, rows, l1_rcache, get_write_ptr(cb_cs), s_rope, cached_pt_lo, cached_pt_hi);
            cb_push_back(cb_cs, 4u);
        }

        if (is_multi_seq == 0u) {
            for (uint32_t bi = 0u; bi < n_past_blks; ++bi) {
                uint32_t abs_blk = first_past_blk + bi;
                uint32_t valid_k = (bi + 1u == n_past_blks && rem_past != 0u) ? rem_past : 32u;
                cb_reserve_back(cb_k_blk, 4u);
                cb_reserve_back(cb_v_blk, 4u);
                cb_reserve_back(cb_mask, 1u);
                uint32_t l_kb = get_write_ptr(cb_k_blk);
                uint32_t l_vb = get_write_ptr(cb_v_blk);
                uint32_t l_mk = get_write_ptr(cb_mask);
                for (uint32_t d = 0u; d < 4u; ++d) {
                    if constexpr (IS_SWA != 0u) {
                        noc_async_read_one_packet(ma_swa_kv_noc(swa_k_addr, kh, abs_blk, d, kv_tbytes), l_kb + d * kv_tbytes, kv_tbytes);
                        noc_async_read_one_packet(ma_swa_kv_noc(swa_v_addr, kh, abs_blk, d, kv_tbytes), l_vb + d * kv_tbytes, kv_tbytes);
                    } else {
                        noc_async_read_one_packet(ma_global_kv_noc(kvpt, 0u, kh, abs_blk, d, kv_tbytes), l_kb + d * kv_tbytes, kv_tbytes);
                        noc_async_read_one_packet(ma_global_kv_noc(kvpt, 1u, kh, abs_blk, d, kv_tbytes), l_vb + d * kv_tbytes, kv_tbytes);
                    }
                }
                ma_build_mask_tile(l_mk, rows, q_pos, abs_blk << 5, valid_k, IS_SWA, swa_win, 0u, 0u, hdr->anc_mask, 0u, 0u);
                noc_async_read_barrier();
                cb_push_back(cb_k_blk, 4u);
                cb_push_back(cb_v_blk, 4u);
                cb_push_back(cb_mask, 1u);
            }
        } else {
            uint32_t u_idx = 0u;
            uint32_t r = 0u;
            while (r < rows) {
                uint32_t seq_u = hdr->row_seq[r];
                uint32_t r0 = r;
                while (r < rows && hdr->row_seq[r] == seq_u) {
                    ++r;
                }
                if ((u_idx % MS_SPLITS) == ms_id) {
                    uint32_t klen_u = hdr->row_kv_len[r0];
                    uint32_t nb_u = (klen_u + 31u) >> 5;
                    uint32_t rem_u = klen_u & 31u;
                    uint32_t first_b = 0u;
                    if constexpr (IS_SWA != 0u) {
                        int32_t mp = (q_pos[r0] > static_cast<int32_t>(swa_win)) ? (q_pos[r0] - static_cast<int32_t>(swa_win)) : 0;
                        first_b = static_cast<uint32_t>(mp) >> 5;
                    }
                    uint32_t u_cnt = r - r0;
                    uint32_t u_row_mask = (u_cnt >= 32u) ? 0xFFFFFFFFu : (((1u << u_cnt) - 1u) << r0);
                    if constexpr (IS_SWA == 0u) {
                        noc_async_read_page(seq_u * n_glob_layers + glob_li, s_kvpt, l1_kvpt);
                        noc_async_read_barrier();
                        invalidate_l1_cache();
                    }
                    for (uint32_t bi = first_b; bi < nb_u; ++bi) {
                        uint32_t valid_k = (bi + 1u == nb_u && rem_u != 0u) ? rem_u : 32u;
                        cb_reserve_back(cb_k_blk, 4u);
                        cb_reserve_back(cb_v_blk, 4u);
                        cb_reserve_back(cb_mask, 1u);
                        uint32_t l_kb = get_write_ptr(cb_k_blk);
                        uint32_t l_vb = get_write_ptr(cb_v_blk);
                        uint32_t l_mk = get_write_ptr(cb_mask);
                        for (uint32_t d = 0u; d < 4u; ++d) {
                            if constexpr (IS_SWA != 0u) {
                                uint32_t seq_k = kvpt[seq_u];
                                uint32_t seq_v = kvpt[16u + seq_u];
                                noc_async_read_one_packet(ma_swa_kv_noc(seq_k, kh, bi, d, kv_tbytes), l_kb + d * kv_tbytes, kv_tbytes);
                                noc_async_read_one_packet(ma_swa_kv_noc(seq_v, kh, bi, d, kv_tbytes), l_vb + d * kv_tbytes, kv_tbytes);
                            } else {
                                noc_async_read_one_packet(ma_global_kv_noc(kvpt, 0u, kh, bi, d, kv_tbytes), l_kb + d * kv_tbytes, kv_tbytes);
                                noc_async_read_one_packet(ma_global_kv_noc(kvpt, 1u, kh, bi, d, kv_tbytes), l_vb + d * kv_tbytes, kv_tbytes);
                            }
                        }
                        ma_build_mask_tile(l_mk, rows, q_pos, bi << 5, valid_k, IS_SWA, swa_win, 0u, 0u, hdr->anc_mask, 1u, u_row_mask);
                        noc_async_read_barrier();
                        cb_push_back(cb_k_blk, 4u);
                        cb_push_back(cb_v_blk, 4u);
                        cb_push_back(cb_mask, 1u);
                    }
                }
                ++u_idx;
            }
        }

        cb_reserve_back(cb_mask, 1u);
        uint32_t l_mk_cur = get_write_ptr(cb_mask);
        uint32_t all_rows_mask = (rows >= 32u) ? 0xFFFFFFFFu : ((1u << rows) - 1u);
        ma_build_mask_tile(l_mk_cur, rows, q_pos, cur_kv_len, rows, IS_SWA, swa_win, 1u, is_tree, hdr->anc_mask, is_multi_seq, all_rows_mask);
        cb_push_back(cb_mask, 1u);
    }

    if (mt > 1u) {
        noc_semaphore_set(sem_kv_ready, 0u);
        ma_fence(sem_kv_ready_addr);
    }
}
