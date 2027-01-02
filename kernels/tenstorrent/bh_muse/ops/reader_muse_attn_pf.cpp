#include <cstdint>
#include "api/dataflow/dataflow_api.h"
#include "../bh_muse_layout.hpp"

namespace {

FORCE_INLINE void mapf_fence(uint32_t addr) {
    const uint32_t v = *reinterpret_cast<const volatile uint32_t*>(addr);
    asm volatile("addi zero, %0, 0" :: "r"(v) : "memory");
}

static inline void mapf_fill_bf16(uint32_t l1_addr, uint16_t val) {
    uint32_t v32 = (static_cast<uint32_t>(val) << 16) | val;
    uint32_t* p = reinterpret_cast<uint32_t*>(l1_addr);
    for (uint32_t i = 0u; i < 512u; ++i) {
        p[i] = v32;
    }
}

static inline void mapf_zero_tile(uint32_t l1_addr) {
    uint32_t* p = reinterpret_cast<uint32_t*>(l1_addr);
    for (uint32_t i = 0u; i < 512u; ++i) {
        p[i] = 0u;
    }
}

FORCE_INLINE float mapf_bf16_to_f32(uint16_t b) {
    return __builtin_bit_cast(float, static_cast<uint32_t>(b) << 16);
}

FORCE_INLINE uint16_t mapf_f32_to_bf16(float x) {
    uint32_t u = __builtin_bit_cast(uint32_t, x);
    u += 0x7FFFu + ((u >> 16) & 1u);
    return static_cast<uint16_t>(u >> 16);
}

static inline uint64_t mapf_global_kv_noc(
    const uint64_t* door,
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
    return door[bank_id] + slab_addr + local_blk * tbytes;
}

static inline uint64_t mapf_swa_kv_noc(
    const uint64_t* door,
    uint32_t ring_addr,
    uint32_t kh,
    uint32_t ring_blk,
    uint32_t d,
    uint32_t tbytes
) {
    uint32_t bank_id = (kh << 2) + d;
    return door[bank_id] + ring_addr + (ring_blk & 127u) * tbytes;
}

static inline void mapf_load_rope_32x32(
    const int32_t* pos_ids,
    uint32_t rows,
    uint32_t l1_rcache,
    uint32_t l1_cs_base,
    const uint64_t* door,
    uint32_t rope_addr,
    uint32_t& cached_pt_lo,
    uint32_t& cached_pt_hi
) {
    const uint32_t c0_dst = l1_cs_base + 0u * 2048u;
    const uint32_t s0_dst = l1_cs_base + 1u * 2048u;
    const uint32_t c1_dst = l1_cs_base + 2u * 2048u;
    const uint32_t s1_dst = l1_cs_base + 3u * 2048u;
    const uint32_t lo_base = l1_rcache;
    const uint32_t hi_base = l1_rcache + 4u * 2048u;

    mapf_fill_bf16(c0_dst, 0x3F80u);
    mapf_zero_tile(s0_dst);
    mapf_fill_bf16(c1_dst, 0x3F80u);
    mapf_zero_tile(s1_dst);

    auto rd_rope = [&](uint32_t page, uint32_t dst) {
        noc_async_read_one_packet(door[page & 7u] + rope_addr + ((page >> 3) << 11), dst, 2048u);
    };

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
                float clo = mapf_bf16_to_f32(cl[o_lo + c]);
                float slo = mapf_bf16_to_f32(sl[o_lo + c]);
                float chi = mapf_bf16_to_f32(ch[o_hi + c]);
                float shi = mapf_bf16_to_f32(sh[o_hi + c]);
                cd[o_d + c] = mapf_f32_to_bf16(clo * chi - slo * shi);
                sd[o_d + c] = mapf_f32_to_bf16(slo * chi + clo * shi);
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
            rd_rope(pt_lo * 4u + 0u, lo_base + 0u * 2048u);
            rd_rope(pt_lo * 4u + 1u, lo_base + 1u * 2048u);
            rd_rope(pt_lo * 4u + 2u, lo_base + 2u * 2048u);
            rd_rope(pt_lo * 4u + 3u, lo_base + 3u * 2048u);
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
                rd_rope(128u + pt_hi * 4u + 0u, hi_base + 0u * 2048u);
                rd_rope(128u + pt_hi * 4u + 1u, hi_base + 1u * 2048u);
                rd_rope(128u + pt_hi * 4u + 2u, hi_base + 2u * 2048u);
                rd_rope(128u + pt_hi * 4u + 3u, hi_base + 3u * 2048u);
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
    mapf_fence(c0_dst + 2044u);
    mapf_fence(s0_dst + 2044u);
    mapf_fence(c1_dst + 2044u);
    mapf_fence(s1_dst + 2044u);
    asm volatile("fence rw, rw" ::: "memory");
}

}

void kernel_main() {
    constexpr uint32_t IS_SWA = get_compile_time_arg_val(0);
    constexpr uint32_t KV_MODE = get_compile_time_arg_val(1);
    constexpr auto s_ctrl_args = TensorAccessorArgs<2>();
    constexpr auto s_kvpt_args = TensorAccessorArgs<s_ctrl_args.next_compile_time_args_offset()>();

    const uint32_t ctrl_addr = get_common_arg_val<uint32_t>(0);
    const uint32_t q_addr = get_common_arg_val<uint32_t>(1);
    const uint32_t gate_addr = get_common_arg_val<uint32_t>(2);
    const uint32_t qn_addr = get_common_arg_val<uint32_t>(3);
    const uint32_t rope_addr = get_common_arg_val<uint32_t>(4);
    const uint32_t kvpt_addr = get_common_arg_val<uint32_t>(5);
    const uint32_t fwht_addr = get_common_arg_val<uint32_t>(6);
    const uint32_t swa_k_addr = get_common_arg_val<uint32_t>(7);
    const uint32_t swa_v_addr = get_common_arg_val<uint32_t>(8);
    const uint32_t swa_win = get_common_arg_val<uint32_t>(9);
    const uint32_t glob_li = get_common_arg_val<uint32_t>(10);
    const uint32_t mt_total = get_common_arg_val<uint32_t>(11);
    const uint32_t sync_l1_addr = get_common_arg_val<uint32_t>(12);
    const uint32_t rect_w = get_common_arg_val<uint32_t>(13);
    const uint32_t n_workers = get_common_arg_val<uint32_t>(14);

    const uint32_t cid = get_absolute_logical_y() * rect_w + get_absolute_logical_x();
    const uint32_t total_jobs = mt_total * 4u;
    if (cid >= n_workers || cid >= total_jobs) {
        return;
    }

    uint64_t door[8];
    for (uint32_t b = 0u; b < 8u; ++b) {
        door[b] = get_noc_addr_from_bank_id<true>(b, 0u);
    }

    const auto s_ctrl = TensorAccessor(s_ctrl_args, ctrl_addr);
    const auto s_kvpt = TensorAccessor(s_kvpt_args, kvpt_addr);

    constexpr tt::CBIndex cb_q_raw = tt::CBIndex::c_0;
    constexpr tt::CBIndex cb_gate = tt::CBIndex::c_1;
    constexpr tt::CBIndex cb_qn = tt::CBIndex::c_2;
    constexpr tt::CBIndex cb_cs = tt::CBIndex::c_3;
    constexpr tt::CBIndex cb_fwht = tt::CBIndex::c_4;
    constexpr tt::CBIndex cb_k_blk = tt::CBIndex::c_5;
    constexpr tt::CBIndex cb_v_blk = tt::CBIndex::c_6;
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
    }
    cb_reserve_back(cb_qn, 4u);
    uint32_t l_qn = get_write_ptr(cb_qn);
    for (uint32_t d = 0u; d < 4u; ++d) {
        noc_async_read_one_packet(door[d] + qn_addr, l_qn + (d << 11), 2048u);
    }
    if constexpr (KV_MODE == 4u) {
        cb_reserve_back(cb_fwht, 2u);
        uint32_t l_fw = get_write_ptr(cb_fwht);
        noc_async_read_one_packet(door[0] + fwht_addr, l_fw, 2048u);
        noc_async_read_one_packet(door[1] + fwht_addr, l_fw + 2048u, 2048u);
    }
    noc_async_read_barrier();
    invalidate_l1_cache();
    cb_push_back(cb_qn, 4u);
    if constexpr (KV_MODE == 4u) {
        cb_push_back(cb_fwht, 2u);
    }

    const MuseCtrlHeader* hdr = reinterpret_cast<const MuseCtrlHeader*>(l1_ctrl);
    uint32_t m_tokens = hdr->m_tokens;
    if (m_tokens == 0u) m_tokens = 1u;
    if (m_tokens > MUSE_MAX_M_PF) m_tokens = MUSE_MAX_M_PF;
    const uint32_t* kvpt = reinterpret_cast<const uint32_t*>(l1_kvpt);
    volatile uint32_t* sp = reinterpret_cast<volatile uint32_t*>(sync_l1_addr);
    const uint32_t swa_blks = swa_win >> 5;

    uint32_t cached_pt_lo = 0xFFFFFFFFu;
    uint32_t cached_pt_hi = 0xFFFFFFFFu;
    uint32_t seq_tag = 0u;

    for (uint32_t job = cid; job < total_jobs; job += n_workers) {
        const uint32_t slot = job >> 2;
        const uint32_t sub = job & 3u;
        const uint32_t kh = sub >> 1;
        const uint32_t half = sub & 1u;
        const uint32_t tm = ((slot & 1u) != 0u) ? (mt_total - 1u - (slot >> 1)) : (slot >> 1);
        const uint32_t h0 = (kh << 4) + (half << 3);

        uint32_t base_t = tm << 5;
        uint32_t rows = (base_t < m_tokens) ? (m_tokens - base_t) : 0u;
        if (rows > 32u) rows = 32u;
        const int32_t* q_pos = hdr->pos_ids + base_t;
        uint32_t own_blk = (hdr->kv_len >> 5) + tm;
        uint32_t first_blk = 0u;
        uint32_t swa_cut_first = 0u;
        if constexpr (IS_SWA != 0u) {
            if (own_blk >= swa_blks) {
                first_blk = own_blk - swa_blks;
                swa_cut_first = 1u;
            }
        }
        uint32_t n_blks = own_blk - first_blk + 1u;

        ++seq_tag;
        sp[1] = n_blks;
        sp[2] = swa_cut_first;
        sp[16] = 0u;
        sp[32] = 0u;
        sp[48] = 0u;
        mapf_fence(sync_l1_addr + 192u);
        asm volatile("fence rw, rw" ::: "memory");
        sp[0] = 0x80000000u | seq_tag;
        mapf_fence(sync_l1_addr);
        do {
            invalidate_l1_cache();
            asm volatile("fence" ::: "memory");
        } while (sp[16] == 0u || sp[32] == 0u || sp[48] == 0u);
        asm volatile("fence rw, rw" ::: "memory");
        sp[0] = 0u;
        mapf_fence(sync_l1_addr);

        cb_reserve_back(cb_q_raw, 32u);
        uint32_t l_q = get_write_ptr(cb_q_raw);
        uint32_t q_base = tm * 128u + (h0 << 2);
        for (uint32_t t = 0u; t < 32u; ++t) {
            uint32_t page = q_base + t;
            noc_async_read_one_packet(door[page & 7u] + q_addr + ((page >> 3) << 11), l_q + (t << 11), 2048u);
        }
        noc_async_read_barrier();
        cb_push_back(cb_q_raw, 32u);

        if constexpr (IS_SWA != 0u) {
            cb_reserve_back(cb_cs, 4u);
            mapf_load_rope_32x32(q_pos, rows, l1_rcache, get_write_ptr(cb_cs), door, rope_addr, cached_pt_lo, cached_pt_hi);
            cb_push_back(cb_cs, 4u);
        }

        auto issue_kv = [&](uint32_t bi_idx, uint32_t l_kb, uint32_t l_vb) {
            const uint32_t abs_blk = first_blk + bi_idx;
            while (!noc_cmd_buf_ready(noc_index, read_cmd_buf)) {
            }
            noc_async_read_set_trid(1u + (bi_idx % 12u));
            for (uint32_t d = 0u; d < 4u; ++d) {
                if constexpr (IS_SWA != 0u) {
                    noc_async_read_one_packet(mapf_swa_kv_noc(door, swa_k_addr, kh, abs_blk, d, kv_tbytes), l_kb + d * kv_tbytes, kv_tbytes);
                    noc_async_read_one_packet(mapf_swa_kv_noc(door, swa_v_addr, kh, abs_blk, d, kv_tbytes), l_vb + d * kv_tbytes, kv_tbytes);
                } else {
                    noc_async_read_one_packet(mapf_global_kv_noc(door, kvpt, 0u, kh, abs_blk, d, kv_tbytes), l_kb + d * kv_tbytes, kv_tbytes);
                    noc_async_read_one_packet(mapf_global_kv_noc(door, kvpt, 1u, kh, abs_blk, d, kv_tbytes), l_vb + d * kv_tbytes, kv_tbytes);
                }
            }
        };

        if (n_blks > 0u) {
            cb_reserve_back(cb_k_blk, 4u);
            cb_reserve_back(cb_v_blk, 4u);
            issue_kv(0u, get_write_ptr(cb_k_blk), get_write_ptr(cb_v_blk));
            for (uint32_t bi = 0u; bi < n_blks; ++bi) {
                while (!noc_cmd_buf_ready(noc_index, read_cmd_buf) ||
                       !ncrisc_noc_read_with_transaction_id_flushed(noc_index, 1u + (bi % 12u))) {
                }
                cb_push_back(cb_k_blk, 4u);
                cb_push_back(cb_v_blk, 4u);
                if (bi + 1u < n_blks) {
                    cb_reserve_back(cb_k_blk, 4u);
                    cb_reserve_back(cb_v_blk, 4u);
                    issue_kv(bi + 1u, get_write_ptr(cb_k_blk), get_write_ptr(cb_v_blk));
                }
            }
            noc_async_read_barrier();
            while (!noc_cmd_buf_ready(noc_index, read_cmd_buf)) {
            }
            noc_async_read_set_trid(0u);
        }

        cb_reserve_back(cb_gate, 32u);
        uint32_t l_g = get_write_ptr(cb_gate);
        for (uint32_t t = 0u; t < 32u; ++t) {
            uint32_t page = q_base + t;
            noc_async_read_one_packet(door[page & 7u] + gate_addr + ((page >> 3) << 11), l_g + (t << 11), 2048u);
        }
        noc_async_read_barrier();
        cb_push_back(cb_gate, 32u);
    }
}
