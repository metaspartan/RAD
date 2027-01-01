#include <cstddef>
#include <cstdint>
#include "api/dataflow/dataflow_api.h"
#include "../bh_qwen4_layout.hpp"

namespace {

struct BhCtrlHeaderQsaWide {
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

static_assert(offsetof(BhCtrlHeaderQsaWide, pos_ids) == 16416u);

FORCE_INLINE void qw_fence(uint32_t addr) {
    const uint32_t v = *reinterpret_cast<const volatile uint32_t*>(addr);
    asm volatile("addi zero, %0, 0" :: "r"(v) : "memory");
}

FORCE_INLINE uint64_t qw_mcast_addr(uint32_t xy0, uint32_t xy1, uint32_t l1_addr) {
    uint32_t x0 = xy0 >> 8;
    uint32_t y0 = xy0 & 0xFFu;
    uint32_t x1 = xy1 >> 8;
    uint32_t y1 = xy1 & 0xFFu;
    return (noc_index == 0u) ? get_noc_multicast_addr(x0, y0, x1, y1, l1_addr)
                             : get_noc_multicast_addr(x1, y1, x0, y0, l1_addr);
}

FORCE_INLINE void qw_mcast_write(uint32_t src, uint64_t dst, uint32_t bytes, uint32_t dests) {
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

FORCE_INLINE void qw_mcast_flag(uint32_t src, uint64_t dst, uint32_t dests) {
    ncrisc_noc_fast_write_any_len<noc_mode>(
        noc_index, write_reg_cmd_buf, src, dst, 4u,
        NOC_MULTICAST_WRITE_VC, true, false, dests, false
    );
}

static inline void qw_fill_bf16(uint32_t l1_addr, uint16_t val) {
    uint32_t v32 = (static_cast<uint32_t>(val) << 16) | val;
    uint32_t* p = reinterpret_cast<uint32_t*>(l1_addr);
    for (uint32_t i = 0u; i < 512u; ++i) {
        p[i] = v32;
    }
    qw_fence(l1_addr + 2044u);
}

static inline void qw_zero_tile(uint32_t l1_addr) {
    uint32_t* p = reinterpret_cast<uint32_t*>(l1_addr);
    for (uint32_t i = 0u; i < 512u; ++i) {
        p[i] = 0u;
    }
    qw_fence(l1_addr + 2044u);
}

static inline void qw_zero_tile_row(uint16_t* dst, uint32_t r) {
    uint32_t df = (r >> 4) << 1;
    uint32_t dr = r & 15u;
    uint32_t* d0 = reinterpret_cast<uint32_t*>(dst + (df << 8) + (dr << 4));
    uint32_t* d1 = reinterpret_cast<uint32_t*>(dst + ((df + 1u) << 8) + (dr << 4));
    for (uint32_t c = 0u; c < 8u; ++c) {
        d0[c] = 0u;
        d1[c] = 0u;
    }
}

static inline void qw_copy_tile_row(const uint16_t* src, uint32_t sr, uint16_t* dst, uint32_t dr) {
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

FORCE_INLINE uint64_t qw_idx_noc_addr(const uint32_t* kvpt, uint32_t idx_blk, uint32_t d) {
    uint32_t slab_id = idx_blk >> 5;
    uint32_t local_blk = idx_blk & 31u;
    uint32_t tile_id = (local_blk << 2) + d;
    uint32_t bank_id = tile_id & 7u;
    uint32_t off = (tile_id >> 3) * 1088u;
    return get_noc_addr_from_bank_id<true>(bank_id, kvpt[512u + slab_id] + off);
}

template <typename RopeAccessor>
static __attribute__((noinline)) void qw_fill_rope_rows(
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
            qw_fill_bf16(l1_cos_hi, 0x3F80u);
            qw_zero_tile(l1_sin_hi);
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
            qw_copy_tile_row(rc_hi, pr_hi, dc_hi, r);
            qw_copy_tile_row(rs_hi, pr_hi, ds_hi, r);
        }
        qw_fence(l1_cos_hi + 2044u);
        qw_fence(l1_sin_hi + 2044u);
        return;
    }

    qw_fill_bf16(l1_cos_lo, 0x3F80u);
    qw_zero_tile(l1_sin_lo);
    qw_fill_bf16(l1_cos_hi, 0x3F80u);
    qw_zero_tile(l1_sin_hi);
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
        qw_copy_tile_row(rc_lo, pr_lo, dc_lo, r);
        qw_copy_tile_row(rs_lo, pr_lo, ds_lo, r);
        if (p_hi != 0u) {
            qw_copy_tile_row(rc_hi, pr_hi, dc_hi, r);
            qw_copy_tile_row(rs_hi, pr_hi, ds_hi, r);
        }
    }
    qw_fence(l1_cos_lo + 2044u);
    qw_fence(l1_sin_lo + 2044u);
    qw_fence(l1_cos_hi + 2044u);
    qw_fence(l1_sin_hi + 2044u);
}

template <uint32_t MODE>
static inline void run_qsa_wide_reader() {
    if constexpr (MODE == 0u) {
        constexpr auto s_ctrl_args = TensorAccessorArgs<1>();
        constexpr auto s_qk_args = TensorAccessorArgs<s_ctrl_args.next_compile_time_args_offset()>();
        constexpr auto s_qn_args = TensorAccessorArgs<s_qk_args.next_compile_time_args_offset()>();
        constexpr auto s_rope_args = TensorAccessorArgs<s_qn_args.next_compile_time_args_offset()>();

        const uint32_t ctrl_addr = get_common_arg_val<uint32_t>(0);
        const uint32_t qk_addr = get_common_arg_val<uint32_t>(1);
        const uint32_t qn_addr = get_common_arg_val<uint32_t>(2);
        const uint32_t rope_addr = get_common_arg_val<uint32_t>(3);
        const uint32_t mt_rt = get_common_arg_val<uint32_t>(4);
        const uint32_t rect_w = get_common_arg_val<uint32_t>(5);
        const uint32_t n_active = get_common_arg_val<uint32_t>(6);

        const uint32_t cid = get_absolute_logical_y() * rect_w + get_absolute_logical_x();
        if (cid >= n_active) {
            return;
        }
        const uint32_t n_jobs = mt_rt * 4u;
        const uint32_t base_j = n_jobs / n_active;
        const uint32_t rem_j = n_jobs % n_active;
        const uint32_t job_start = cid * base_j + ((cid < rem_j) ? cid : rem_j);
        const uint32_t job_cnt = base_j + ((cid < rem_j) ? 1u : 0u);
        if (job_cnt == 0u) {
            return;
        }

        const auto s_ctrl = TensorAccessor(s_ctrl_args, ctrl_addr);
        const auto s_qk = TensorAccessor(s_qk_args, qk_addr);
        const auto s_qn = TensorAccessor(s_qn_args, qn_addr);
        const auto s_rope = TensorAccessor(s_rope_args, rope_addr);

        constexpr tt::CBIndex cb_x = tt::CBIndex::c_0;
        constexpr tt::CBIndex cb_w = tt::CBIndex::c_1;
        constexpr tt::CBIndex cb_cs = tt::CBIndex::c_2;
        constexpr tt::CBIndex cb_inv = tt::CBIndex::c_3;
        constexpr tt::CBIndex cb_meta = tt::CBIndex::c_4;
        constexpr tt::CBIndex cb_ctrl = tt::CBIndex::c_10;
        constexpr tt::CBIndex cb_rcache = tt::CBIndex::c_12;

        const uint32_t l1_ctrl = get_write_ptr(cb_ctrl);
        const uint32_t l1_rcache = get_write_ptr(cb_rcache);
        const int32_t* pos_ids_ptr = nullptr;
        uint32_t m_tokens = 0u;
        if (mt_rt == 1u) {
            const uint64_t ctrl_noc0 = s_ctrl.get_noc_addr(0u);
            noc_async_read_one_packet(ctrl_noc0, l1_ctrl, 64u);
            noc_async_read_one_packet(ctrl_noc0 + 16384u, l1_ctrl + 64u, 192u);
            noc_async_read_barrier();
            invalidate_l1_cache();
            m_tokens = reinterpret_cast<const uint32_t*>(l1_ctrl)[0];
            pos_ids_ptr = reinterpret_cast<const int32_t*>(l1_ctrl + 96u);
        } else {
            noc_async_read_page(0u, s_ctrl, l1_ctrl);
            noc_async_read_barrier();
            invalidate_l1_cache();
            const BhCtrlHeaderQsaWide* hdr = reinterpret_cast<const BhCtrlHeaderQsaWide*>(l1_ctrl);
            m_tokens = hdr->m_tokens;
            pos_ids_ptr = hdr->pos_ids;
        }
        if (m_tokens > (mt_rt << 5)) {
            m_tokens = mt_rt << 5;
        }

        cb_reserve_back(cb_inv, 1u);
        qw_fill_bf16(get_write_ptr(cb_inv), 0x3C00u);
        cb_push_back(cb_inv, 1u);

        cb_reserve_back(cb_w, 4u);
        const uint32_t lw = get_write_ptr(cb_w);
        for (uint32_t d = 0u; d < 4u; ++d) {
            noc_async_read_page(d, s_qn, lw + (d << 11));
        }
        noc_async_read_barrier();
        cb_push_back(cb_w, 4u);

        uint32_t cached_pt_lo = 0xFFFFFFFFu;
        uint32_t cached_pt_hi = 0xFFFFFFFFu;
        uint32_t last_tm = 0xFFFFFFFFu;
        uint32_t pos_arr[32];

        for (uint32_t j = job_start; j < job_start + job_cnt; ++j) {
            const uint32_t tm = j >> 2;
            const uint32_t ih = j & 3u;
            const uint32_t base_t = tm << 5;
            uint32_t rows = (m_tokens > base_t) ? (m_tokens - base_t) : 0u;
            if (rows > 32u) {
                rows = 32u;
            }
            const uint32_t new_cs = (tm != last_tm) ? 1u : 0u;
            if (new_cs != 0u) {
                for (uint32_t r = 0u; r < rows; ++r) {
                    int32_t p = pos_ids_ptr[base_t + r];
                    pos_arr[r] = (p > 0) ? static_cast<uint32_t>(p) : 0u;
                }
                cb_reserve_back(cb_cs, 4u);
                qw_fill_rope_rows(pos_arr, rows, l1_rcache, cached_pt_lo, cached_pt_hi, get_write_ptr(cb_cs), s_rope);
                cb_push_back(cb_cs, 4u);
                last_tm = tm;
            }

            cb_reserve_back(cb_meta, 1u);
            const uint32_t lm = get_write_ptr(cb_meta);
            *reinterpret_cast<volatile uint32_t*>(lm) = new_cs;
            qw_fence(lm);
            cb_push_back(cb_meta, 1u);

            cb_reserve_back(cb_x, 4u);
            const uint32_t lx = get_write_ptr(cb_x);
            const uint32_t q_base = tm * 20u + ih * 4u;
            for (uint32_t d = 0u; d < 4u; ++d) {
                noc_async_read_page(q_base + d, s_qk, lx + (d << 11));
            }
            noc_async_read_barrier();
            if (rows < 32u) {
                invalidate_l1_cache();
                for (uint32_t d = 0u; d < 4u; ++d) {
                    uint16_t* tp = reinterpret_cast<uint16_t*>(lx + (d << 11));
                    for (uint32_t r = rows; r < 32u; ++r) {
                        qw_zero_tile_row(tp, r);
                    }
                }
                qw_fence(lx + 8188u);
            }
            cb_push_back(cb_x, 4u);
        }
    } else if constexpr (MODE == 1u) {
        constexpr uint32_t n_workers = get_compile_time_arg_val(1);
        constexpr auto s_ctrl_args = TensorAccessorArgs<2>();
        constexpr auto s_iq_args = TensorAccessorArgs<s_ctrl_args.next_compile_time_args_offset()>();
        constexpr auto s_kvpt_args = TensorAccessorArgs<s_iq_args.next_compile_time_args_offset()>();

        const uint32_t ctrl_addr = get_common_arg_val<uint32_t>(0);
        const uint32_t iq_addr = get_common_arg_val<uint32_t>(1);
        const uint32_t kvpt_addr = get_common_arg_val<uint32_t>(2);
        const uint32_t gx = get_common_arg_val<uint32_t>(3);
        const uint32_t gqa_li = get_common_arg_val<uint32_t>(4);
        const uint32_t max_ctx = get_common_arg_val<uint32_t>(5);
        const uint32_t sem_bcast_addr = get_semaphore(get_common_arg_val<uint32_t>(6));
        const uint32_t mcast_xy0 = get_common_arg_val<uint32_t>(7);
        const uint32_t mcast_xy1 = get_common_arg_val<uint32_t>(8);
        const uint32_t mt_rt = get_common_arg_val<uint32_t>(9);
        const uint32_t sem_tm_done_addr = get_semaphore(get_common_arg_val<uint32_t>(10));
        const uint32_t cid = get_absolute_logical_y() * gx + get_absolute_logical_x();

        const auto s_ctrl = TensorAccessor(s_ctrl_args, ctrl_addr);
        const auto s_iq = TensorAccessor(s_iq_args, iq_addr);
        const auto s_kvpt = TensorAccessor(s_kvpt_args, kvpt_addr);

        constexpr tt::CBIndex cb_iq = tt::CBIndex::c_0;
        constexpr tt::CBIndex cb_ik = tt::CBIndex::c_1;
        constexpr tt::CBIndex cb_ones = tt::CBIndex::c_2;
        constexpr tt::CBIndex cb_meta_c = tt::CBIndex::c_4;
        constexpr tt::CBIndex cb_meta_w = tt::CBIndex::c_5;
        constexpr tt::CBIndex cb_cand_out = tt::CBIndex::c_6;
        constexpr tt::CBIndex cb_ctrl = tt::CBIndex::c_10;
        constexpr tt::CBIndex cb_kvpt = tt::CBIndex::c_11;

        const uint32_t l1_ctrl = get_write_ptr(cb_ctrl);
        const uint32_t l1_kvpt = get_write_ptr(cb_kvpt);
        const uint32_t l1_one_addr = get_write_ptr(cb_cand_out) + 256u;

        uint32_t n_full_past = 0u;
        bool any_qsa = false;

        if (cid == 0u) {
            *reinterpret_cast<volatile tt_l1_ptr uint32_t*>(l1_one_addr) = 1u;
            qw_fence(l1_one_addr);

            noc_async_read(s_ctrl.get_noc_addr(0u), l1_ctrl, 64u);
            noc_async_read_barrier();
            invalidate_l1_cache();
            const uint32_t kv_len = reinterpret_cast<const uint32_t*>(l1_ctrl)[2];
            n_full_past = kv_len >> 5;
            any_qsa = ((n_full_past + mt_rt) > 65u);

            if (any_qsa) {
                noc_async_read_page(gqa_li, s_kvpt, l1_kvpt);
                noc_async_read_barrier();
            }

            if constexpr (n_workers > 1u) {
                qw_mcast_write(l1_ctrl, qw_mcast_addr(mcast_xy0, mcast_xy1, l1_ctrl), 64u, n_workers - 1u);
                if (any_qsa) {
                    qw_mcast_write(l1_kvpt, qw_mcast_addr(mcast_xy0, mcast_xy1, l1_kvpt), 4096u, n_workers - 1u);
                }
                noc_async_write_barrier();
                qw_mcast_flag(l1_one_addr, qw_mcast_addr(mcast_xy0, mcast_xy1, sem_bcast_addr), n_workers - 1u);
                noc_async_write_barrier();
            }
        } else {
            volatile tt_l1_ptr uint32_t* sb = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(sem_bcast_addr);
            noc_semaphore_wait(sb, 1u);
            *sb = 0u;
            qw_fence(sem_bcast_addr);
            invalidate_l1_cache();
            const uint32_t kv_len = reinterpret_cast<const uint32_t*>(l1_ctrl)[2];
            n_full_past = kv_len >> 5;
            any_qsa = ((n_full_past + mt_rt) > 65u);
        }

        if (any_qsa) {
            cb_reserve_back(cb_ones, 1u);
            qw_fill_bf16(get_write_ptr(cb_ones), 0x3F80u);
            cb_push_back(cb_ones, 1u);
        }

        invalidate_l1_cache();
        const uint32_t* kvpt = reinterpret_cast<const uint32_t*>(l1_kvpt);
        const uint32_t max_idx_blks = max_ctx >> 7;
        volatile tt_l1_ptr uint32_t* sb = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(sem_bcast_addr);
        volatile tt_l1_ptr uint32_t* std_p = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(sem_tm_done_addr);

        for (uint32_t tm = 0u; tm < mt_rt; ++tm) {
            const uint32_t n_avail = n_full_past + tm;
            const uint32_t n_idx_blks = (n_avail > 64u) ? ((n_avail + 3u) >> 2) : 0u;
            const uint32_t base_ib = n_idx_blks / n_workers;
            const uint32_t rem_ib = n_idx_blks % n_workers;
            const uint32_t ib_start = cid * base_ib + ((cid < rem_ib) ? cid : rem_ib);
            const uint32_t ib_cnt = base_ib + ((cid < rem_ib) ? 1u : 0u);

            if (n_idx_blks > 0u) {
                cb_reserve_back(cb_iq, 16u);
                const uint32_t l1_iq = get_write_ptr(cb_iq);
                if (cid == 0u) {
                    const uint32_t iq_base = tm * 16u;
                    for (uint32_t t = 0u; t < 16u; ++t) {
                        noc_async_read_page(iq_base + t, s_iq, l1_iq + t * 1088u);
                    }
                    noc_async_read_barrier();
                    if constexpr (n_workers > 1u) {
                        qw_mcast_write(l1_iq, qw_mcast_addr(mcast_xy0, mcast_xy1, l1_iq), 8u * 1088u, n_workers - 1u);
                        qw_mcast_write(l1_iq + 8u * 1088u, qw_mcast_addr(mcast_xy0, mcast_xy1, l1_iq + 8u * 1088u), 8u * 1088u, n_workers - 1u);
                        noc_async_write_barrier();
                        qw_mcast_flag(l1_one_addr, qw_mcast_addr(mcast_xy0, mcast_xy1, sem_bcast_addr), n_workers - 1u);
                        noc_async_write_barrier();
                    }
                } else {
                    noc_semaphore_wait(sb, 1u);
                    *sb = 0u;
                    qw_fence(sem_bcast_addr);
                }
                cb_push_back(cb_iq, 16u);
            }

            cb_reserve_back(cb_meta_c, 1u);
            const uint32_t lmc = get_write_ptr(cb_meta_c);
            volatile uint32_t* mpc = reinterpret_cast<volatile uint32_t*>(lmc);
            mpc[0] = ib_cnt;
            mpc[1] = (n_idx_blks > 0u) ? 1u : 0u;
            qw_fence(lmc + 4u);
            cb_push_back(cb_meta_c, 1u);

            cb_reserve_back(cb_meta_w, 1u);
            const uint32_t lmw = get_write_ptr(cb_meta_w);
            volatile uint32_t* mpw = reinterpret_cast<volatile uint32_t*>(lmw);
            mpw[0] = n_avail;
            mpw[1] = n_idx_blks;
            mpw[2] = ib_start;
            mpw[3] = ib_cnt;
            qw_fence(lmw + 12u);
            cb_push_back(cb_meta_w, 1u);

            for (uint32_t it = 0u; it < ib_cnt; ++it) {
                const uint32_t ib = ib_start + it;
                const uint32_t sib = (max_idx_blks > 0u) ? (ib % max_idx_blks) : ib;
                cb_reserve_back(cb_ik, 4u);
                const uint32_t l_ik = get_write_ptr(cb_ik);
                for (uint32_t d = 0u; d < 4u; ++d) {
                    noc_async_read(qw_idx_noc_addr(kvpt, sib, d), l_ik + d * 1088u, 1088u);
                }
                noc_async_read_barrier();
                cb_push_back(cb_ik, 4u);
            }

            if (n_idx_blks > 0u && tm + 1u < mt_rt && cid == 0u) {
                noc_semaphore_wait(std_p, 1u);
                *std_p = 0u;
                qw_fence(sem_tm_done_addr);
            }
        }
    }
}

}

void kernel_main() {
    constexpr uint32_t mode = get_compile_time_arg_val(0);
    run_qsa_wide_reader<mode>();
}
