#include <cstdint>
#include "api/dataflow/dataflow_api.h"
#include "../bh_qwen4_layout.hpp"

struct BhCtrlHeaderQsa {
    uint32_t m_tokens;
    uint32_t pos0;
    uint32_t kv_len;
    uint32_t is_tree;
    uint32_t n_acc_prev;
    uint32_t pad0;
    uint32_t pad1;
    uint32_t pad2;
    int32_t tok_ids[4096];
    int32_t pos_ids[4096];
    int32_t parent[32];
    uint64_t anc_mask[32];
    int32_t prev_path[32];
    uint32_t tail_pad[8];
};

static inline uint32_t qsa_tile_off(uint32_t r, uint32_t c) {
    uint32_t face = ((r >> 4) << 1) | (c >> 4);
    return (face << 8) + ((r & 15u) << 4) + (c & 15u);
}

static inline void qsa_fence(uint32_t addr) {
    const uint32_t v = *reinterpret_cast<const volatile uint32_t*>(addr);
    asm volatile("addi zero, %0, 0" :: "r"(v) : "memory");
}

static inline void qsa_fill_bf16(uint32_t l1_addr, uint16_t val) {
    uint32_t v32 = (static_cast<uint32_t>(val) << 16) | val;
    uint32_t* p = reinterpret_cast<uint32_t*>(l1_addr);
    for (uint32_t i = 0u; i < 512u; ++i) {
        p[i] = v32;
    }
    qsa_fence(l1_addr + 2044u);
}

static inline void qsa_zero_tile(uint32_t l1_addr) {
    uint32_t* p = reinterpret_cast<uint32_t*>(l1_addr);
    for (uint32_t i = 0u; i < 512u; ++i) {
        p[i] = 0u;
    }
    qsa_fence(l1_addr + 2044u);
}

static inline void qsa_zero_tile_row(uint16_t* dst, uint32_t r) {
    uint32_t df = (r >> 4) << 1;
    uint32_t dr = r & 15u;
    uint32_t* d0 = reinterpret_cast<uint32_t*>(dst + (df << 8) + (dr << 4));
    uint32_t* d1 = reinterpret_cast<uint32_t*>(dst + ((df + 1u) << 8) + (dr << 4));
    for (uint32_t c = 0u; c < 8u; ++c) {
        d0[c] = 0u;
        d1[c] = 0u;
    }
}

static inline void qsa_copy_tile_row(const uint16_t* src, uint32_t sr, uint16_t* dst, uint32_t dr) {
    uint32_t sf = (sr >> 4) << 1;
    uint32_t df = (dr >> 4) << 1;
    uint32_t sr16 = sr & 15u;
    uint32_t dr16 = dr & 15u;
    const uint32_t* s0 = reinterpret_cast<const uint32_t*>(src + (sf << 8) + (sr16 << 4));
    const uint32_t* s1 = reinterpret_cast<const uint32_t*>(src + ((sf + 1u) << 8) + (sr16 << 4));
    uint32_t* d0 = reinterpret_cast<uint32_t*>(dst + (df << 8) + (dr16 << 4));
    uint32_t* d1 = reinterpret_cast<uint32_t*>(dst + ((df + 1u) << 8) + (dr16 << 4));
    for (uint32_t c = 0u; c < 8u; ++c) {
        d0[c] = s0[c];
        d1[c] = s1[c];
    }
}

static inline void qsa_copy_32_to_8_row(const uint16_t* src32, uint32_t sr, uint16_t* dst8, uint32_t dr) {
    uint32_t sf = (sr >> 4) << 1;
    uint32_t sr16 = sr & 15u;
    const uint32_t* s0 = reinterpret_cast<const uint32_t*>(src32 + (sf << 8) + (sr16 << 4));
    const uint32_t* s1 = reinterpret_cast<const uint32_t*>(src32 + ((sf + 1u) << 8) + (sr16 << 4));
    uint32_t* d0 = reinterpret_cast<uint32_t*>(dst8 + (dr << 4));
    uint32_t* d1 = reinterpret_cast<uint32_t*>(dst8 + 128u + (dr << 4));
    for (uint32_t c = 0u; c < 8u; ++c) {
        d0[c] = s0[c];
        d1[c] = s1[c];
    }
}

static inline void qsa_fill_8_row_bf16(uint16_t* dst8, uint32_t dr, uint16_t val) {
    uint32_t v32 = (static_cast<uint32_t>(val) << 16) | val;
    uint32_t* d0 = reinterpret_cast<uint32_t*>(dst8 + (dr << 4));
    uint32_t* d1 = reinterpret_cast<uint32_t*>(dst8 + 128u + (dr << 4));
    for (uint32_t c = 0u; c < 8u; ++c) {
        d0[c] = v32;
        d1[c] = v32;
    }
}

static inline float qsa_bf16_to_f32(uint16_t b) {
    union { uint32_t u; float f; } cv;
    cv.u = static_cast<uint32_t>(b) << 16;
    return cv.f;
}

static inline uint16_t qsa_f32_to_bf16(float f) {
    union { uint32_t u; float f; } cv;
    cv.f = f;
    uint32_t u = cv.u;
    u += 0x7FFFu + ((u >> 16) & 1u);
    return static_cast<uint16_t>(u >> 16);
}

static inline uint64_t qsa_idx_noc_addr(const uint32_t* kvpt, uint32_t idx_blk, uint32_t d) {
    uint32_t slab_id = idx_blk >> 5;
    uint32_t local_blk = idx_blk & 31u;
    uint32_t tile_id = (local_blk << 2) + d;
    uint32_t bank_id = tile_id & 7u;
    uint32_t off = (tile_id >> 3) * 1088u;
    return get_noc_addr_from_bank_id<true>(bank_id, kvpt[512u + slab_id] + off);
}

template <typename RopeAccessor>
static __attribute__((noinline)) void qsa_fill_rope_rows(
    const uint32_t* pos_arr,
    uint32_t n_rows,
    uint32_t l1_rope_cache,
    uint32_t& cached_pt_lo,
    uint32_t& cached_pt_hi,
    uint32_t l1_cs_base,
    const RopeAccessor& s_rope
) {
    uint32_t l1_cos_lo = l1_cs_base;
    uint32_t l1_sin_lo = l1_cs_base + 2048u;
    uint32_t l1_cos_hi = l1_cs_base + 4096u;
    uint32_t l1_sin_hi = l1_cs_base + 6144u;
    uint32_t l_rcos_lo = l1_rope_cache;
    uint32_t l_rsin_lo = l1_rope_cache + 2048u;
    uint32_t l_rcos_hi = l1_rope_cache + 4096u;
    uint32_t l_rsin_hi = l1_rope_cache + 6144u;

    if (n_rows == 32u && (pos_arr[0] & 31u) == 0u && pos_arr[31] == pos_arr[0] + 31u) {
        uint32_t up0 = pos_arr[0];
        if (up0 >= 1048576u) {
            up0 = 1048544u;
        }
        uint32_t pt_lo = (up0 & 1023u) >> 5;
        uint32_t pos_hi = up0 >> 10;
        noc_async_read_page(pt_lo * 2u, s_rope, l1_cos_lo);
        noc_async_read_page(pt_lo * 2u + 1u, s_rope, l1_sin_lo);
        if (pos_hi == 0u) {
            noc_async_read_barrier();
            qsa_fill_bf16(l1_cos_hi, 0x3F80u);
            qsa_zero_tile(l1_sin_hi);
            qsa_fence(l1_cos_hi + 2044u);
            qsa_fence(l1_sin_hi + 2044u);
            return;
        }
        uint32_t pt_hi = pos_hi >> 5;
        uint32_t pr_hi = pos_hi & 31u;
        if (pt_hi != cached_pt_hi) {
            noc_async_read_page(64u + pt_hi * 2u, s_rope, l_rcos_hi);
            noc_async_read_page(64u + pt_hi * 2u + 1u, s_rope, l_rsin_hi);
            cached_pt_hi = pt_hi;
        }
        noc_async_read_barrier();
        invalidate_l1_cache();
        uint16_t* dc_hi = reinterpret_cast<uint16_t*>(l1_cos_hi);
        uint16_t* ds_hi = reinterpret_cast<uint16_t*>(l1_sin_hi);
        const uint16_t* rc_hi = reinterpret_cast<const uint16_t*>(l_rcos_hi);
        const uint16_t* rs_hi = reinterpret_cast<const uint16_t*>(l_rsin_hi);
        for (uint32_t r = 0u; r < 32u; ++r) {
            qsa_copy_tile_row(rc_hi, pr_hi, dc_hi, r);
            qsa_copy_tile_row(rs_hi, pr_hi, ds_hi, r);
        }
        qsa_fence(l1_cos_hi + 2044u);
        qsa_fence(l1_sin_hi + 2044u);
        return;
    }

    qsa_fill_bf16(l1_cos_lo, 0x3F80u);
    qsa_zero_tile(l1_sin_lo);
    qsa_fill_bf16(l1_cos_hi, 0x3F80u);
    qsa_zero_tile(l1_sin_hi);
    uint16_t* dc_lo = reinterpret_cast<uint16_t*>(l1_cos_lo);
    uint16_t* ds_lo = reinterpret_cast<uint16_t*>(l1_sin_lo);
    uint16_t* dc_hi = reinterpret_cast<uint16_t*>(l1_cos_hi);
    uint16_t* ds_hi = reinterpret_cast<uint16_t*>(l1_sin_hi);
    const uint16_t* rc_lo = reinterpret_cast<const uint16_t*>(l_rcos_lo);
    const uint16_t* rs_lo = reinterpret_cast<const uint16_t*>(l_rsin_lo);
    const uint16_t* rc_hi = reinterpret_cast<const uint16_t*>(l_rcos_hi);
    const uint16_t* rs_hi = reinterpret_cast<const uint16_t*>(l_rsin_hi);
    for (uint32_t r = 0u; r < n_rows; ++r) {
        uint32_t up = pos_arr[r];
        if (up >= 1048576u) {
            up = 1048575u;
        }
        uint32_t p_lo = up & 1023u;
        uint32_t pt_lo = p_lo >> 5;
        uint32_t pr_lo = p_lo & 31u;
        uint32_t p_hi = up >> 10;
        uint32_t pt_hi = p_hi >> 5;
        uint32_t pr_hi = p_hi & 31u;
        bool need_sync = false;
        if (pt_lo != cached_pt_lo) {
            noc_async_read_page(pt_lo * 2u, s_rope, l_rcos_lo);
            noc_async_read_page(pt_lo * 2u + 1u, s_rope, l_rsin_lo);
            cached_pt_lo = pt_lo;
            need_sync = true;
        }
        if (p_hi != 0u && pt_hi != cached_pt_hi) {
            noc_async_read_page(64u + pt_hi * 2u, s_rope, l_rcos_hi);
            noc_async_read_page(64u + pt_hi * 2u + 1u, s_rope, l_rsin_hi);
            cached_pt_hi = pt_hi;
            need_sync = true;
        }
        if (need_sync) {
            noc_async_read_barrier();
            invalidate_l1_cache();
        }
        qsa_copy_tile_row(rc_lo, pr_lo, dc_lo, r);
        qsa_copy_tile_row(rs_lo, pr_lo, ds_lo, r);
        if (p_hi != 0u) {
            qsa_copy_tile_row(rc_hi, pr_hi, dc_hi, r);
            qsa_copy_tile_row(rs_hi, pr_hi, ds_hi, r);
        }
    }
    qsa_fence(l1_cos_lo + 2044u);
    qsa_fence(l1_sin_lo + 2044u);
    qsa_fence(l1_cos_hi + 2044u);
    qsa_fence(l1_sin_hi + 2044u);
}

template <uint32_t MODE>
static inline void run_qsa_reader() {
    if constexpr (MODE == 0u) {
        constexpr auto s_ctrl_args = TensorAccessorArgs<(MODE - 0u) + 1u>();
        constexpr auto s_qk_args = TensorAccessorArgs<s_ctrl_args.next_compile_time_args_offset()>();
        constexpr auto s_qn_args = TensorAccessorArgs<s_qk_args.next_compile_time_args_offset()>();
        constexpr auto s_rope_args = TensorAccessorArgs<s_qn_args.next_compile_time_args_offset()>();

        uint32_t ctrl_addr = get_arg_val<uint32_t>(0);
        uint32_t qk_addr = get_arg_val<uint32_t>(1);
        uint32_t qn_addr = get_arg_val<uint32_t>(2);
        uint32_t rope_addr = get_arg_val<uint32_t>(3);
        uint32_t tm_start = get_arg_val<uint32_t>(4);
        uint32_t tm_cnt = get_arg_val<uint32_t>(5);
        uint32_t mt_rt = get_arg_val<uint32_t>(6);

        const auto s_ctrl = TensorAccessor(s_ctrl_args, ctrl_addr);
        const auto s_qk = TensorAccessor(s_qk_args, qk_addr);
        const auto s_qn = TensorAccessor(s_qn_args, qn_addr);
        const auto s_rope = TensorAccessor(s_rope_args, rope_addr);

        constexpr tt::CBIndex cb_x = tt::CBIndex::c_0;
        constexpr tt::CBIndex cb_w = tt::CBIndex::c_1;
        constexpr tt::CBIndex cb_cs = tt::CBIndex::c_2;
        constexpr tt::CBIndex cb_inv = tt::CBIndex::c_3;
        constexpr tt::CBIndex cb_ctrl = tt::CBIndex::c_10;
        constexpr tt::CBIndex cb_rcache = tt::CBIndex::c_12;

        uint32_t l1_ctrl = get_write_ptr(cb_ctrl);
        uint32_t l1_rcache = get_write_ptr(cb_rcache);
        noc_async_read_page(0u, s_ctrl, l1_ctrl);
        noc_async_read_barrier();
        invalidate_l1_cache();
        const BhCtrlHeaderQsa* hdr = reinterpret_cast<const BhCtrlHeaderQsa*>(l1_ctrl);
        uint32_t m_tokens = hdr->m_tokens;
        if (m_tokens > (mt_rt << 5)) {
            m_tokens = mt_rt << 5;
        }

        cb_reserve_back(cb_inv, 1u);
        qsa_fill_bf16(get_write_ptr(cb_inv), 0x3C00u);
        cb_push_back(cb_inv, 1u);

        cb_reserve_back(cb_w, 4u);
        uint32_t lw = get_write_ptr(cb_w);
        for (uint32_t d = 0u; d < 4u; ++d) {
            noc_async_read_page(d, s_qn, lw + (d << 11));
        }
        noc_async_read_barrier();
        cb_push_back(cb_w, 4u);

        uint32_t cached_pt_lo = 0xFFFFFFFFu;
        uint32_t cached_pt_hi = 0xFFFFFFFFu;
        uint32_t pos_arr[32];

        for (uint32_t tm = tm_start; tm < tm_start + tm_cnt; ++tm) {
            uint32_t base_t = tm << 5;
            uint32_t rows = (m_tokens > base_t) ? (m_tokens - base_t) : 0u;
            if (rows > 32u) {
                rows = 32u;
            }
            for (uint32_t r = 0u; r < rows; ++r) {
                int32_t p = hdr->pos_ids[base_t + r];
                pos_arr[r] = (p > 0) ? static_cast<uint32_t>(p) : 0u;
            }
            cb_reserve_back(cb_cs, 4u);
            qsa_fill_rope_rows(pos_arr, rows, l1_rcache, cached_pt_lo, cached_pt_hi, get_write_ptr(cb_cs), s_rope);
            cb_push_back(cb_cs, 4u);

            for (uint32_t ih = 0u; ih < 4u; ++ih) {
                cb_reserve_back(cb_x, 4u);
                uint32_t lx = get_write_ptr(cb_x);
                uint32_t q_base = tm * 20u + ih * 4u;
                for (uint32_t d = 0u; d < 4u; ++d) {
                    noc_async_read_page(q_base + d, s_qk, lx + (d << 11));
                }
                noc_async_read_barrier();
                if (rows < 32u) {
                    invalidate_l1_cache();
                    for (uint32_t d = 0u; d < 4u; ++d) {
                        uint16_t* tp = reinterpret_cast<uint16_t*>(lx + (d << 11));
                        for (uint32_t r = rows; r < 32u; ++r) {
                            qsa_zero_tile_row(tp, r);
                        }
                    }
                    qsa_fence(lx + 8188u);
                }
                cb_push_back(cb_x, 4u);
            }
        }
    } else if constexpr (MODE == 1u) {
        constexpr auto s_ctrl_args = TensorAccessorArgs<(MODE - 1u) + 1u>();
        constexpr auto s_qk_args = TensorAccessorArgs<s_ctrl_args.next_compile_time_args_offset()>();
        constexpr auto s_kn_args = TensorAccessorArgs<s_qk_args.next_compile_time_args_offset()>();
        constexpr auto s_rope_args = TensorAccessorArgs<s_kn_args.next_compile_time_args_offset()>();
        constexpr auto s_tail_args = TensorAccessorArgs<s_rope_args.next_compile_time_args_offset()>();

        uint32_t ctrl_addr = get_arg_val<uint32_t>(0);
        uint32_t qk_addr = get_arg_val<uint32_t>(1);
        uint32_t kn_addr = get_arg_val<uint32_t>(2);
        uint32_t rope_addr = get_arg_val<uint32_t>(3);
        uint32_t tail_addr = get_arg_val<uint32_t>(4);
        uint32_t cid = get_arg_val<uint32_t>(5);
        uint32_t n_cores = get_arg_val<uint32_t>(6);
        uint32_t mt_rt = get_arg_val<uint32_t>(7);
        uint32_t gqa_li = get_arg_val<uint32_t>(8);
        uint32_t sync_l1_addr = get_arg_val<uint32_t>(9);

        const auto s_ctrl = TensorAccessor(s_ctrl_args, ctrl_addr);
        const auto s_qk = TensorAccessor(s_qk_args, qk_addr);
        const auto s_kn = TensorAccessor(s_kn_args, kn_addr);
        const auto s_rope = TensorAccessor(s_rope_args, rope_addr);
        const auto s_tail = TensorAccessor(s_tail_args, tail_addr);

        constexpr tt::CBIndex cb_w = tt::CBIndex::c_1;
        constexpr tt::CBIndex cb_cs = tt::CBIndex::c_2;
        constexpr tt::CBIndex cb_inv = tt::CBIndex::c_3;
        constexpr tt::CBIndex cb_meta = tt::CBIndex::c_4;
        constexpr tt::CBIndex cb_raw = tt::CBIndex::c_5;
        constexpr tt::CBIndex cb_tail_l1 = tt::CBIndex::c_6;
        constexpr tt::CBIndex cb_pool = tt::CBIndex::c_8;
        constexpr tt::CBIndex cb_raw16 = tt::CBIndex::c_9;
        constexpr tt::CBIndex cb_ctrl = tt::CBIndex::c_10;
        constexpr tt::CBIndex cb_rcache = tt::CBIndex::c_12;

        uint32_t l1_ctrl = get_write_ptr(cb_ctrl);
        uint32_t l1_rcache = get_write_ptr(cb_rcache);
        uint32_t l1_raw = get_write_ptr(cb_raw);
        uint32_t l1_tail = get_write_ptr(cb_tail_l1);
        noc_async_read(s_ctrl.get_noc_addr(0u), l1_ctrl, 64u);
        noc_async_read_barrier();
        invalidate_l1_cache();
        const BhCtrlHeaderQsa* hdr = reinterpret_cast<const BhCtrlHeaderQsa*>(l1_ctrl);
        uint32_t m_tokens = hdr->m_tokens;
        if (m_tokens > (mt_rt << 5)) {
            m_tokens = mt_rt << 5;
        }
        uint32_t pos0 = hdr->pos0;
        uint32_t end_pos = pos0 + m_tokens;
        uint32_t g_start = pos0 >> 2;
        uint32_t g_end = end_pos >> 2;
        uint32_t ib_start = (g_end > g_start) ? (g_start >> 5) : 0u;
        uint32_t ib_end_excl = (g_end > g_start) ? (((g_end - 1u) >> 5) + 1u) : 0u;
        uint32_t n_ib_total = (ib_end_excl > ib_start) ? (ib_end_excl - ib_start) : 0u;
        uint32_t my_n_ib = 0u;
        for (uint32_t k = cid; k < n_ib_total; k += n_cores) {
            ++my_n_ib;
        }

        volatile uint32_t* sp = reinterpret_cast<volatile uint32_t*>(sync_l1_addr);
        sp[16] = 0u;
        sp[32] = 0u;
        sp[48] = 0u;
        qsa_fence(sync_l1_addr + 192u);
        asm volatile("fence rw, rw" ::: "memory");
        sp[0] = my_n_ib + 1u;
        qsa_fence(sync_l1_addr);
        do {
            invalidate_l1_cache();
            asm volatile("fence" ::: "memory");
        } while (sp[16] == 0u || sp[32] == 0u || sp[48] == 0u);
        asm volatile("fence rw, rw" ::: "memory");
        sp[0] = 0u;
        sp[16] = 0u;
        sp[32] = 0u;
        sp[48] = 0u;
        qsa_fence(sync_l1_addr + 192u);

        bool old_tail_loaded = false;
        if (cid == 0u && (pos0 & 3u) != 0u) {
            for (uint32_t d = 0u; d < 4u; ++d) {
                noc_async_read_page(gqa_li * 4u + d, s_tail, l1_tail + (d << 11));
            }
            noc_async_read_barrier();
            invalidate_l1_cache();
            old_tail_loaded = true;
        }

        if (my_n_ib > 0u) {
            cb_reserve_back(cb_inv, 1u);
            qsa_fill_bf16(get_write_ptr(cb_inv), 0x3C00u);
            cb_push_back(cb_inv, 1u);

            cb_reserve_back(cb_pool, 4u);
            uint32_t l_pool = get_write_ptr(cb_pool);
            for (uint32_t sub = 0u; sub < 4u; ++sub) {
                uint32_t tp_addr = l_pool + (sub << 11);
                qsa_zero_tile(tp_addr);
                uint16_t* tp = reinterpret_cast<uint16_t*>(tp_addr);
                for (uint32_t rr = 0u; rr < 8u; ++rr) {
                    uint32_t r = (sub << 3) + rr;
                    uint32_t c0 = rr << 2;
                    tp[qsa_tile_off(r, c0 + 0u)] = 0x3E80u;
                    tp[qsa_tile_off(r, c0 + 1u)] = 0x3E80u;
                    tp[qsa_tile_off(r, c0 + 2u)] = 0x3E80u;
                    tp[qsa_tile_off(r, c0 + 3u)] = 0x3E80u;
                }
            }
            qsa_fence(l_pool + 8188u);
            cb_push_back(cb_pool, 4u);

            cb_reserve_back(cb_w, 4u);
            uint32_t lw = get_write_ptr(cb_w);
            for (uint32_t d = 0u; d < 4u; ++d) {
                noc_async_read_page(d, s_kn, lw + (d << 11));
            }
            noc_async_read_barrier();
            cb_push_back(cb_w, 4u);

            uint32_t cached_pt_lo = 0xFFFFFFFFu;
            uint32_t cached_pt_hi = 0xFFFFFFFFu;
            uint32_t pos_arr[32];

            for (uint32_t k = cid; k < n_ib_total; k += n_cores) {
                uint32_t ib = ib_start + k;
                uint32_t g0_blk = ib << 5;
                uint32_t g1_blk = g0_blk + 32u;
                uint32_t g0 = (g_start > g0_blk) ? g_start : g0_blk;
                uint32_t g1 = (g_end < g1_blk) ? g_end : g1_blk;
                uint32_t r0 = g0 - g0_blk;
                uint32_t r1 = g1 - g0_blk;

                for (uint32_t r = 0u; r < 32u; ++r) {
                    pos_arr[r] = (g0_blk + r) << 2;
                }

                cb_reserve_back(cb_raw16, 16u);
                uint32_t l_raw16 = get_write_ptr(cb_raw16);
                bool fast_aligned = (r0 == 0u && r1 == 32u && (g0 << 2) >= pos0 && ((((g0 << 2) - pos0) & 31u) == 0u));
                if (fast_aligned) {
                    uint32_t tm0 = ((g0 << 2) - pos0) >> 5;
                    for (uint32_t sub = 0u; sub < 4u; ++sub) {
                        uint32_t page_base = (tm0 + sub) * 20u + 16u;
                        uint32_t dst_sub = l_raw16 + (sub << 13);
                        for (uint32_t d = 0u; d < 4u; ++d) {
                            noc_async_read_page(page_base + d, s_qk, dst_sub + (d << 11));
                        }
                    }
                    noc_async_read_barrier();
                } else {
                    if ((g0 << 2) < pos0 && !old_tail_loaded) {
                        for (uint32_t d = 0u; d < 4u; ++d) {
                            noc_async_read_page(gqa_li * 4u + d, s_tail, l1_tail + (d << 11));
                        }
                        noc_async_read_barrier();
                        invalidate_l1_cache();
                        old_tail_loaded = true;
                    }
                    for (uint32_t t = 0u; t < 16u; ++t) {
                        qsa_zero_tile(l_raw16 + (t << 11));
                    }
                    uint32_t loaded_tm = 0xFFFFFFFFu;
                    for (uint32_t g = g0; g < g1; ++g) {
                        uint32_t dst_r = g - g0_blk;
                        uint32_t sub = dst_r >> 3;
                        uint32_t c0 = (dst_r & 7u) << 2;
                        uint32_t dst_sub = l_raw16 + (sub << 13);
                        for (uint32_t s = 0u; s < 4u; ++s) {
                            uint32_t p = (g << 2) + s;
                            uint32_t src_base = l1_tail;
                            uint32_t src_r = s;
                            if (p >= pos0) {
                                uint32_t loc = p - pos0;
                                uint32_t tm = loc >> 5;
                                src_r = loc & 31u;
                                if (tm != loaded_tm) {
                                    for (uint32_t d = 0u; d < 4u; ++d) {
                                        noc_async_read_page(tm * 20u + 16u + d, s_qk, l1_raw + (d << 11));
                                    }
                                    noc_async_read_barrier();
                                    invalidate_l1_cache();
                                    loaded_tm = tm;
                                }
                                src_base = l1_raw;
                            }
                            for (uint32_t d = 0u; d < 4u; ++d) {
                                qsa_copy_tile_row(
                                    reinterpret_cast<const uint16_t*>(src_base + (d << 11)), src_r,
                                    reinterpret_cast<uint16_t*>(dst_sub + (d << 11)), c0 + s
                                );
                            }
                        }
                    }
                    qsa_fence(l_raw16 + 32764u);
                }
                cb_push_back(cb_raw16, 16u);

                cb_reserve_back(cb_cs, 4u);
                qsa_fill_rope_rows(pos_arr, 32u, l1_rcache, cached_pt_lo, cached_pt_hi, get_write_ptr(cb_cs), s_rope);
                cb_push_back(cb_cs, 4u);

                cb_reserve_back(cb_meta, 1u);
                volatile uint32_t* mp = reinterpret_cast<volatile uint32_t*>(get_write_ptr(cb_meta));
                mp[0] = ib;
                mp[1] = r0;
                mp[2] = r1;
                qsa_fence(get_write_ptr(cb_meta) + 8u);
                cb_push_back(cb_meta, 1u);
            }
        }

        if (cid == 0u) {
            uint32_t rem_end = end_pos & 3u;
            if (rem_end > 0u) {
                uint32_t tail_base_pos = end_pos - rem_end;
                bool need_old_tail = (tail_base_pos < pos0);
                if (!need_old_tail) {
                    for (uint32_t d = 0u; d < 4u; ++d) {
                        qsa_zero_tile(l1_tail + (d << 11));
                    }
                }
                uint32_t loaded_tm = 0xFFFFFFFFu;
                for (uint32_t tr = 0u; tr < rem_end; ++tr) {
                    uint32_t p = tail_base_pos + tr;
                    if (p < pos0) {
                        continue;
                    }
                    uint32_t loc = p - pos0;
                    uint32_t tm = loc >> 5;
                    uint32_t r = loc & 31u;
                    if (tm != loaded_tm) {
                        for (uint32_t d = 0u; d < 4u; ++d) {
                            noc_async_read_page(tm * 20u + 16u + d, s_qk, l1_raw + (d << 11));
                        }
                        noc_async_read_barrier();
                        invalidate_l1_cache();
                        loaded_tm = tm;
                    }
                    for (uint32_t d = 0u; d < 4u; ++d) {
                        qsa_copy_tile_row(
                            reinterpret_cast<const uint16_t*>(l1_raw + (d << 11)), r,
                            reinterpret_cast<uint16_t*>(l1_tail + (d << 11)), tr
                        );
                    }
                }
                qsa_fence(l1_tail + 8188u);
                for (uint32_t d = 0u; d < 4u; ++d) {
                    noc_async_write_page(gqa_li * 4u + d, s_tail, l1_tail + (d << 11));
                }
                noc_async_write_barrier();
            }
        }
    } else if constexpr (MODE == 2u) {
        constexpr auto s_ctrl_args = TensorAccessorArgs<(MODE - 2u) + 1u>();
        constexpr auto s_iq_args = TensorAccessorArgs<s_ctrl_args.next_compile_time_args_offset()>();
        constexpr auto s_kvpt_args = TensorAccessorArgs<s_iq_args.next_compile_time_args_offset()>();

        uint32_t ctrl_addr = get_arg_val<uint32_t>(0);
        uint32_t iq_addr = get_arg_val<uint32_t>(1);
        uint32_t kvpt_addr = get_arg_val<uint32_t>(2);
        uint32_t tm_start = get_arg_val<uint32_t>(3);
        uint32_t tm_cnt = get_arg_val<uint32_t>(4);
        uint32_t gqa_li = get_arg_val<uint32_t>(5);
        uint32_t sync_l1_addr = get_arg_val<uint32_t>(6);
        uint32_t max_ctx = get_arg_val<uint32_t>(7);

        const auto s_ctrl = TensorAccessor(s_ctrl_args, ctrl_addr);
        const auto s_iq = TensorAccessor(s_iq_args, iq_addr);
        const auto s_kvpt = TensorAccessor(s_kvpt_args, kvpt_addr);

        constexpr tt::CBIndex cb_iq = tt::CBIndex::c_0;
        constexpr tt::CBIndex cb_ik = tt::CBIndex::c_1;
        constexpr tt::CBIndex cb_ones = tt::CBIndex::c_2;
        constexpr tt::CBIndex cb_meta = tt::CBIndex::c_4;
        constexpr tt::CBIndex cb_ctrl = tt::CBIndex::c_10;
        constexpr tt::CBIndex cb_kvpt = tt::CBIndex::c_11;

        uint32_t l1_ctrl = get_write_ptr(cb_ctrl);
        uint32_t l1_kvpt = get_write_ptr(cb_kvpt);
        noc_async_read_page(0u, s_ctrl, l1_ctrl);
        noc_async_read_page(gqa_li, s_kvpt, l1_kvpt);
        noc_async_read_barrier();
        invalidate_l1_cache();
        const BhCtrlHeaderQsa* hdr = reinterpret_cast<const BhCtrlHeaderQsa*>(l1_ctrl);
        const uint32_t* kvpt = reinterpret_cast<const uint32_t*>(l1_kvpt);
        uint32_t kv_len = hdr->kv_len;
        uint32_t n_full_past = kv_len >> 5;
        uint32_t max_idx_blks = max_ctx >> 7;

        volatile uint32_t* sp = reinterpret_cast<volatile uint32_t*>(sync_l1_addr);
        sp[16] = 0u;
        sp[32] = 0u;
        sp[48] = 0u;
        qsa_fence(sync_l1_addr + 192u);
        asm volatile("fence rw, rw" ::: "memory");
        sp[0] = n_full_past + 1u;
        qsa_fence(sync_l1_addr);
        do {
            invalidate_l1_cache();
            asm volatile("fence" ::: "memory");
        } while (sp[16] == 0u || sp[32] == 0u || sp[48] == 0u);
        asm volatile("fence rw, rw" ::: "memory");
        sp[0] = 0u;
        sp[16] = 0u;
        sp[32] = 0u;
        sp[48] = 0u;
        qsa_fence(sync_l1_addr + 192u);

        cb_reserve_back(cb_ones, 1u);
        qsa_fill_bf16(get_write_ptr(cb_ones), 0x3F80u);
        cb_push_back(cb_ones, 1u);

        for (uint32_t tm = tm_start; tm < tm_start + tm_cnt; ++tm) {
            uint32_t n_avail = n_full_past + tm;
            uint32_t n_idx_blks = (n_avail > 64u) ? ((n_avail + 3u) >> 2) : 0u;
            cb_reserve_back(cb_meta, 1u);
            volatile uint32_t* mp = reinterpret_cast<volatile uint32_t*>(get_write_ptr(cb_meta));
            mp[0] = tm;
            mp[1] = n_avail;
            mp[2] = n_idx_blks;
            qsa_fence(get_write_ptr(cb_meta) + 8u);
            cb_push_back(cb_meta, 1u);

            if (n_idx_blks == 0u) {
                continue;
            }
            cb_reserve_back(cb_iq, 16u);
            uint32_t l_iq = get_write_ptr(cb_iq);
            uint32_t iq_base = tm * 16u;
            for (uint32_t t = 0u; t < 16u; ++t) {
                noc_async_read_page(iq_base + t, s_iq, l_iq + t * 1088u);
            }
            noc_async_read_barrier();
            cb_push_back(cb_iq, 16u);

            for (uint32_t ib = 0u; ib < n_idx_blks; ++ib) {
                uint32_t sib = (max_idx_blks > 0u) ? (ib % max_idx_blks) : ib;
                cb_reserve_back(cb_ik, 4u);
                uint32_t l_ik = get_write_ptr(cb_ik);
                for (uint32_t d = 0u; d < 4u; ++d) {
                    noc_async_read(qsa_idx_noc_addr(kvpt, sib, d), l_ik + d * 1088u, 1088u);
                }
                noc_async_read_barrier();
                cb_push_back(cb_ik, 4u);
            }
        }
    } else if constexpr (MODE == 3u) {
        constexpr auto s_ctrl_args = TensorAccessorArgs<(MODE - 3u) + 1u>();
        constexpr auto s_qk_args = TensorAccessorArgs<s_ctrl_args.next_compile_time_args_offset()>();
        constexpr auto s_kn_args = TensorAccessorArgs<s_qk_args.next_compile_time_args_offset()>();
        constexpr auto s_rope_args = TensorAccessorArgs<s_kn_args.next_compile_time_args_offset()>();
        constexpr auto s_tail_args = TensorAccessorArgs<s_rope_args.next_compile_time_args_offset()>();

        const uint32_t ctrl_addr = get_common_arg_val<uint32_t>(0);
        const uint32_t qk_addr = get_common_arg_val<uint32_t>(1);
        const uint32_t kn_addr = get_common_arg_val<uint32_t>(2);
        const uint32_t rope_addr = get_common_arg_val<uint32_t>(3);
        const uint32_t tail_addr = get_common_arg_val<uint32_t>(4);
        const uint32_t gqa_li = get_common_arg_val<uint32_t>(5);

        const auto s_ctrl = TensorAccessor(s_ctrl_args, ctrl_addr);
        const auto s_qk = TensorAccessor(s_qk_args, qk_addr);
        const auto s_kn = TensorAccessor(s_kn_args, kn_addr);
        const auto s_rope = TensorAccessor(s_rope_args, rope_addr);
        const auto s_tail = TensorAccessor(s_tail_args, tail_addr);

        constexpr tt::CBIndex cb_raw = tt::CBIndex::c_0;
        constexpr tt::CBIndex cb_w = tt::CBIndex::c_1;
        constexpr tt::CBIndex cb_cs = tt::CBIndex::c_2;
        constexpr tt::CBIndex cb_meta = tt::CBIndex::c_4;
        constexpr tt::CBIndex cb_raw_qk = tt::CBIndex::c_5;
        constexpr tt::CBIndex cb_tail_l1 = tt::CBIndex::c_6;
        constexpr tt::CBIndex cb_ctrl = tt::CBIndex::c_10;
        constexpr tt::CBIndex cb_rcache = tt::CBIndex::c_12;

        const uint32_t l1_ctrl = get_write_ptr(cb_ctrl);
        const uint32_t l1_raw_qk = get_write_ptr(cb_raw_qk);
        const uint32_t l1_tail = get_write_ptr(cb_tail_l1);
        const uint32_t l1_rcache = get_write_ptr(cb_rcache);

        cb_reserve_back(cb_w, 4u);
        const uint32_t lw = get_write_ptr(cb_w);
        noc_async_read_one_packet(s_ctrl.get_noc_addr(0u), l1_ctrl, 64u);
        for (uint32_t d = 0u; d < 4u; ++d) {
            uint64_t kn_noc = s_kn.get_noc_addr(d);
            uint32_t dst_w = lw + (d << 9);
            noc_async_read_one_packet(kn_noc, dst_w, 256u);
            noc_async_read_one_packet(kn_noc + 512u, dst_w + 256u, 256u);
            uint64_t tl_noc = s_tail.get_noc_addr(gqa_li * 4u + d);
            uint32_t dst_tl = l1_tail + (d << 11);
            noc_async_read_one_packet(tl_noc, dst_tl, 128u);
            noc_async_read_one_packet(tl_noc + 512u, dst_tl + 512u, 128u);
        }
        noc_async_read_barrier();
        invalidate_l1_cache();

        const uint32_t* ch = reinterpret_cast<const uint32_t*>(l1_ctrl);
        uint32_t m_tokens = ch[0];
        if (m_tokens > 32u) {
            m_tokens = 32u;
        }
        const uint32_t pos0 = ch[1];
        const uint32_t end_pos = pos0 + m_tokens;
        const uint32_t g_start = pos0 >> 2;
        const uint32_t g_end = end_pos >> 2;
        const uint32_t n_groups = (g_end > g_start) ? (g_end - g_start) : 0u;

        cb_reserve_back(cb_meta, 1u);
        const uint32_t lm = get_write_ptr(cb_meta);
        *reinterpret_cast<volatile uint32_t*>(lm) = n_groups;
        qsa_fence(lm);
        cb_push_back(cb_meta, 1u);

        const uint32_t rem_end = end_pos & 3u;
        if (n_groups == 0u && rem_end == 0u) {
            return;
        }

        if (m_tokens <= 8u) {
            for (uint32_t d = 0u; d < 4u; ++d) {
                uint64_t qk_noc = s_qk.get_noc_addr(16u + d);
                uint32_t dst_qk = l1_raw_qk + (d << 11);
                noc_async_read_one_packet(qk_noc, dst_qk, 256u);
                noc_async_read_one_packet(qk_noc + 512u, dst_qk + 512u, 256u);
            }
        } else {
            for (uint32_t d = 0u; d < 4u; ++d) {
                noc_async_read_page(16u + d, s_qk, l1_raw_qk + (d << 11));
            }
        }

        uint32_t cached_pt_lo = 0xFFFFFFFFu;
        uint32_t cached_pt_hi = 0xFFFFFFFFu;
        const uint32_t l_rcos_lo = l1_rcache;
        const uint32_t l_rsin_lo = l1_rcache + 2048u;
        const uint32_t l_rcos_hi = l1_rcache + 4096u;
        const uint32_t l_rsin_hi = l1_rcache + 6144u;
        if (n_groups > 0u) {
            uint32_t up0 = g_start << 2;
            if (up0 >= 1048576u) {
                up0 = 1048575u;
            }
            cached_pt_lo = (up0 & 1023u) >> 5;
            noc_async_read_page(cached_pt_lo * 2u, s_rope, l_rcos_lo);
            noc_async_read_page(cached_pt_lo * 2u + 1u, s_rope, l_rsin_lo);
            uint32_t p_hi0 = up0 >> 10;
            if (p_hi0 != 0u) {
                cached_pt_hi = p_hi0 >> 5;
                noc_async_read_page(64u + cached_pt_hi * 2u, s_rope, l_rcos_hi);
                noc_async_read_page(64u + cached_pt_hi * 2u + 1u, s_rope, l_rsin_hi);
            }
        }
        noc_async_read_barrier();
        invalidate_l1_cache();

        if (n_groups > 0u) {
            cb_push_back(cb_w, 4u);

            cb_reserve_back(cb_cs, 4u);
            const uint32_t l_cs = get_write_ptr(cb_cs);
            uint16_t* dc_lo = reinterpret_cast<uint16_t*>(l_cs);
            uint16_t* ds_lo = reinterpret_cast<uint16_t*>(l_cs + 512u);
            uint16_t* dc_hi = reinterpret_cast<uint16_t*>(l_cs + 1024u);
            uint16_t* ds_hi = reinterpret_cast<uint16_t*>(l_cs + 1536u);
            const uint16_t* rc_lo = reinterpret_cast<const uint16_t*>(l_rcos_lo);
            const uint16_t* rs_lo = reinterpret_cast<const uint16_t*>(l_rsin_lo);
            const uint16_t* rc_hi = reinterpret_cast<const uint16_t*>(l_rcos_hi);
            const uint16_t* rs_hi = reinterpret_cast<const uint16_t*>(l_rsin_hi);
            for (uint32_t gi = 0u; gi < n_groups; ++gi) {
                uint32_t up = (g_start + gi) << 2;
                if (up >= 1048576u) {
                    up = 1048575u;
                }
                uint32_t p_lo = up & 1023u;
                uint32_t pt_lo = p_lo >> 5;
                uint32_t pr_lo = p_lo & 31u;
                uint32_t p_hi = up >> 10;
                uint32_t pt_hi = p_hi >> 5;
                uint32_t pr_hi = p_hi & 31u;
                bool need_sync = false;
                if (pt_lo != cached_pt_lo) {
                    noc_async_read_page(pt_lo * 2u, s_rope, l_rcos_lo);
                    noc_async_read_page(pt_lo * 2u + 1u, s_rope, l_rsin_lo);
                    cached_pt_lo = pt_lo;
                    need_sync = true;
                }
                if (p_hi != 0u && pt_hi != cached_pt_hi) {
                    noc_async_read_page(64u + pt_hi * 2u, s_rope, l_rcos_hi);
                    noc_async_read_page(64u + pt_hi * 2u + 1u, s_rope, l_rsin_hi);
                    cached_pt_hi = pt_hi;
                    need_sync = true;
                }
                if (need_sync) {
                    noc_async_read_barrier();
                    invalidate_l1_cache();
                }
                qsa_copy_32_to_8_row(rc_lo, pr_lo, dc_lo, gi);
                qsa_copy_32_to_8_row(rs_lo, pr_lo, ds_lo, gi);
                if (p_hi != 0u) {
                    qsa_copy_32_to_8_row(rc_hi, pr_hi, dc_hi, gi);
                    qsa_copy_32_to_8_row(rs_hi, pr_hi, ds_hi, gi);
                } else {
                    qsa_fill_8_row_bf16(dc_hi, gi, 0x3F80u);
                    qsa_fill_8_row_bf16(ds_hi, gi, 0u);
                }
            }
            qsa_fence(l_cs + 2044u);
            cb_push_back(cb_cs, 4u);

            cb_reserve_back(cb_raw, 16u);
            const uint32_t l_raw = get_write_ptr(cb_raw);
            for (uint32_t gi = 0u; gi < n_groups; ++gi) {
                uint32_t g = g_start + gi;
                for (uint32_t s = 0u; s < 4u; ++s) {
                    uint32_t p = (g << 2) + s;
                    uint32_t src_base = (p >= pos0) ? l1_raw_qk : l1_tail;
                    uint32_t src_r = (p >= pos0) ? (p - pos0) : s;
                    uint32_t dst_s = l_raw + (s << 11);
                    for (uint32_t d = 0u; d < 4u; ++d) {
                        qsa_copy_32_to_8_row(
                            reinterpret_cast<const uint16_t*>(src_base + (d << 11)), src_r,
                            reinterpret_cast<uint16_t*>(dst_s + (d << 9)), gi
                        );
                    }
                }
            }
            qsa_fence(l_raw + 8188u);
            cb_push_back(cb_raw, 16u);
        }

        if (rem_end > 0u) {
            uint32_t tail_base_pos = end_pos - rem_end;
            for (uint32_t tr = 0u; tr < rem_end; ++tr) {
                uint32_t p = tail_base_pos + tr;
                if (p < pos0) {
                    continue;
                }
                uint32_t r = p - pos0;
                for (uint32_t d = 0u; d < 4u; ++d) {
                    qsa_copy_tile_row(
                        reinterpret_cast<const uint16_t*>(l1_raw_qk + (d << 11)), r,
                        reinterpret_cast<uint16_t*>(l1_tail + (d << 11)), tr
                    );
                }
            }
            qsa_fence(l1_tail + 3u * 2048u + 636u);
            for (uint32_t d = 0u; d < 4u; ++d) {
                uint64_t tl_noc = s_tail.get_noc_addr(gqa_li * 4u + d);
                uint32_t src_tl = l1_tail + (d << 11);
                noc_async_write_one_packet(src_tl, tl_noc, 128u);
                noc_async_write_one_packet(src_tl + 512u, tl_noc + 512u, 128u);
            }
            noc_async_write_barrier();
        }
    }
}

void kernel_main() {
    constexpr uint32_t mode = get_compile_time_arg_val(0);
    run_qsa_reader<mode>();
}
