#include <cstdint>
#include "api/dataflow/dataflow_api.h"
#include "../bh_qwen4_layout.hpp"

struct BhCtrlHeaderPfBndW {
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

static_assert(sizeof(BhCtrlHeaderPfBndW) == 33344u, "ctrl size mismatch");

static constexpr uint16_t TQ3_CENTROID_BF16_WR[8] = {
    0xC00Au, 0xBFACu, 0xBF42u, 0xBE7Bu, 0x3E7Bu, 0x3F42u, 0x3FACu, 0x400Au
};

static inline uint32_t tile_elem_off_wr(uint32_t r, uint32_t c) {
    uint32_t face = ((r >> 4) << 1) | (c >> 4);
    return (face << 8) + ((r & 15u) << 4) + (c & 15u);
}

static inline void bh_l1_store_fence_wr(uint32_t last_word_addr) {
    const uint32_t v = *reinterpret_cast<const volatile uint32_t*>(last_word_addr);
    asm volatile("addi zero, %0, 0" :: "r"(v) : "memory");
}

static inline void fill_tile_bf16_wr(uint32_t l1_addr, uint16_t val) {
    uint32_t v32 = (static_cast<uint32_t>(val) << 16) | val;
    uint32_t* p = reinterpret_cast<uint32_t*>(l1_addr);
    for (uint32_t i = 0u; i < 512u; ++i) {
        p[i] = v32;
    }
    bh_l1_store_fence_wr(l1_addr + 2044u);
}

static inline void fill_tile_bfp4_ones_wr(uint32_t l1_addr) {
    uint32_t* p = reinterpret_cast<uint32_t*>(l1_addr);
    for (uint32_t i = 0u; i < 16u; ++i) {
        p[i] = 0x7F7F7F7Fu;
    }
    for (uint32_t i = 16u; i < 144u; ++i) {
        p[i] = 0x44444444u;
    }
    bh_l1_store_fence_wr(l1_addr + 572u);
}

static inline void zero_tile_wr(uint32_t l1_addr) {
    uint32_t* p = reinterpret_cast<uint32_t*>(l1_addr);
    for (uint32_t i = 0u; i < 512u; ++i) {
        p[i] = 0u;
    }
}

static __attribute__((noinline)) void copy_tile_row_wr(const uint16_t* src, uint32_t src_r, uint16_t* dst, uint32_t dst_r) {
    uint32_t sf = (src_r >> 4) << 1;
    uint32_t df = (dst_r >> 4) << 1;
    uint32_t sr = src_r & 15u;
    uint32_t dr = dst_r & 15u;
    const uint32_t* s0 = reinterpret_cast<const uint32_t*>(src + (sf << 8) + (sr << 4));
    const uint32_t* s1 = reinterpret_cast<const uint32_t*>(src + ((sf + 1u) << 8) + (sr << 4));
    uint32_t* d0 = reinterpret_cast<uint32_t*>(dst + (df << 8) + (dr << 4));
    uint32_t* d1 = reinterpret_cast<uint32_t*>(dst + ((df + 1u) << 8) + (dr << 4));
    for (uint32_t c = 0u; c < 8u; ++c) {
        d0[c] = s0[c];
        d1[c] = s1[c];
    }
}

static __attribute__((noinline)) void tq3_unpack_block_wr(
    uint32_t l1_raw_3200,
    uint32_t l1_tiles_8,
    uint32_t l1_scale_row
) {
    zero_tile_wr(l1_scale_row);
    uint16_t* scp = reinterpret_cast<uint16_t*>(l1_scale_row);
    const uint8_t* base = reinterpret_cast<const uint8_t*>(l1_raw_3200);
    for (uint32_t r = 0u; r < 32u; ++r) {
        const uint8_t* rec = base + r * 100u;
        uint16_t sc = static_cast<uint16_t>(rec[0]) | (static_cast<uint16_t>(rec[1]) << 8);
        scp[tile_elem_off_wr(0u, r)] = sc;
        scp[tile_elem_off_wr(16u, r)] = sc;
        const uint8_t* in = rec + 4u;
        uint32_t f_lo = (r >> 4) << 1;
        uint32_t fr = r & 15u;
        for (uint32_t d = 0u; d < 8u; ++d) {
            uint16_t* tile = reinterpret_cast<uint16_t*>(l1_tiles_8 + (d << 11));
            for (uint32_t half = 0u; half < 2u; ++half) {
                uint32_t* dp = reinterpret_cast<uint32_t*>(tile + ((f_lo + half) << 8) + (fr << 4));
                for (uint32_t g = 0u; g < 2u; ++g) {
                    uint32_t v = static_cast<uint32_t>(in[0])
                        | (static_cast<uint32_t>(in[1]) << 8)
                        | (static_cast<uint32_t>(in[2]) << 16);
                    in += 3u;
                    uint32_t c0 = TQ3_CENTROID_BF16_WR[v & 7u];
                    uint32_t c1 = TQ3_CENTROID_BF16_WR[(v >> 3) & 7u];
                    uint32_t c2 = TQ3_CENTROID_BF16_WR[(v >> 6) & 7u];
                    uint32_t c3 = TQ3_CENTROID_BF16_WR[(v >> 9) & 7u];
                    uint32_t c4 = TQ3_CENTROID_BF16_WR[(v >> 12) & 7u];
                    uint32_t c5 = TQ3_CENTROID_BF16_WR[(v >> 15) & 7u];
                    uint32_t c6 = TQ3_CENTROID_BF16_WR[(v >> 18) & 7u];
                    uint32_t c7 = TQ3_CENTROID_BF16_WR[(v >> 21) & 7u];
                    uint32_t* gp = dp + (g << 2);
                    gp[0] = c0 | (c1 << 16);
                    gp[1] = c2 | (c3 << 16);
                    gp[2] = c4 | (c5 << 16);
                    gp[3] = c6 | (c7 << 16);
                }
            }
        }
    }
    bh_l1_store_fence_wr(l1_tiles_8 + 16380u);
    bh_l1_store_fence_wr(l1_scale_row + 2044u);
}

static inline uint64_t paged_v_noc_addr_tile(
    const uint32_t* kvpt,
    uint32_t kh,
    uint32_t abs_blk,
    uint32_t d,
    uint32_t tile_bytes
) {
    uint32_t slab_id = abs_blk >> 7;
    uint32_t local_blk = abs_blk & 127u;
    uint32_t slab_addr = kvpt[(slab_id << 1) + 1u];
    uint32_t off = ((kh << 7) + local_blk) * tile_bytes;
    return get_noc_addr_from_bank_id<true>(d, slab_addr + off);
}

static inline uint64_t paged_v_noc_addr_tq3(
    const uint32_t* kvpt,
    uint32_t kh,
    uint32_t abs_blk
) {
    uint32_t slab_id = abs_blk >> 7;
    uint32_t local_blk = abs_blk & 127u;
    uint32_t slab_addr = kvpt[(slab_id << 1) + 1u];
    uint32_t page_id = (kh << 7) + local_blk;
    uint32_t bank_id = page_id & 7u;
    uint32_t off = (page_id >> 3) * BH_TQ3_BLK_BYTES;
    return get_noc_addr_from_bank_id<true>(bank_id, slab_addr + off);
}

template <typename RopeAccessor>
static __attribute__((noinline)) void fill_rope_tiles_factored_wr(
    const BhCtrlHeaderPfBndW* hdr,
    uint32_t tm,
    uint32_t rows,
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
    uint32_t base_t = tm << 5;
    if (rows == 32u) {
        int32_t p0 = hdr->pos_ids[base_t];
        if (p0 >= 0 && (p0 & 31) == 0 && hdr->pos_ids[base_t + 31u] == p0 + 31) {
            uint32_t up0 = static_cast<uint32_t>(p0);
            if (up0 >= 1048576u) {
                up0 = 1048544u;
            }
            uint32_t pt_lo = (up0 & 1023u) >> 5;
            uint32_t pos_hi = up0 >> 10;
            noc_async_read_page(pt_lo * 2u, s_rope, l1_cos_lo);
            noc_async_read_page(pt_lo * 2u + 1u, s_rope, l1_sin_lo);
            if (pos_hi == 0u) {
                noc_async_read_barrier();
                fill_tile_bf16_wr(l1_cos_hi, 0x3F80u);
                zero_tile_wr(l1_sin_hi);
                bh_l1_store_fence_wr(l1_sin_hi + 2044u);
                return;
            }
            uint32_t pt_hi = pos_hi >> 5;
            uint32_t pr_hi = pos_hi & 31u;
            if (pt_hi != cached_pt_hi) {
                cached_pt_hi = pt_hi;
                noc_async_read_page(64u + pt_hi * 2u, s_rope, l_rcos_hi);
                noc_async_read_page(64u + pt_hi * 2u + 1u, s_rope, l_rsin_hi);
            }
            noc_async_read_barrier();
            invalidate_l1_cache();
            const uint16_t* chi_src = reinterpret_cast<const uint16_t*>(l_rcos_hi);
            const uint16_t* shi_src = reinterpret_cast<const uint16_t*>(l_rsin_hi);
            uint16_t* chi_dst = reinterpret_cast<uint16_t*>(l1_cos_hi);
            uint16_t* shi_dst = reinterpret_cast<uint16_t*>(l1_sin_hi);
            for (uint32_t r = 0u; r < 32u; ++r) {
                copy_tile_row_wr(chi_src, pr_hi, chi_dst, r);
                copy_tile_row_wr(shi_src, pr_hi, shi_dst, r);
            }
            bh_l1_store_fence_wr(l1_sin_hi + 2044u);
            return;
        }
    }
    fill_tile_bf16_wr(l1_cos_lo, 0x3F80u);
    zero_tile_wr(l1_sin_lo);
    fill_tile_bf16_wr(l1_cos_hi, 0x3F80u);
    zero_tile_wr(l1_sin_hi);
    for (uint32_t r = 0u; r < rows; ++r) {
        int32_t pos = hdr->pos_ids[base_t + r];
        uint32_t upos = (pos < 0) ? 0u : static_cast<uint32_t>(pos);
        if (upos >= 1048576u) {
            upos = 1048575u;
        }
        uint32_t pos_lo = upos & 1023u;
        uint32_t pos_hi = upos >> 10;
        uint32_t pt_lo = pos_lo >> 5;
        uint32_t pr_lo = pos_lo & 31u;
        uint32_t pt_hi = pos_hi >> 5;
        uint32_t pr_hi = pos_hi & 31u;
        bool need_b = false;
        if (pt_lo != cached_pt_lo) {
            cached_pt_lo = pt_lo;
            noc_async_read_page(pt_lo * 2u, s_rope, l_rcos_lo);
            noc_async_read_page(pt_lo * 2u + 1u, s_rope, l_rsin_lo);
            need_b = true;
        }
        if (pt_hi != cached_pt_hi) {
            cached_pt_hi = pt_hi;
            noc_async_read_page(64u + pt_hi * 2u, s_rope, l_rcos_hi);
            noc_async_read_page(64u + pt_hi * 2u + 1u, s_rope, l_rsin_hi);
            need_b = true;
        }
        if (need_b) {
            noc_async_read_barrier();
            invalidate_l1_cache();
        }
        copy_tile_row_wr(reinterpret_cast<const uint16_t*>(l_rcos_lo), pr_lo, reinterpret_cast<uint16_t*>(l1_cos_lo), r);
        copy_tile_row_wr(reinterpret_cast<const uint16_t*>(l_rsin_lo), pr_lo, reinterpret_cast<uint16_t*>(l1_sin_lo), r);
        copy_tile_row_wr(reinterpret_cast<const uint16_t*>(l_rcos_hi), pr_hi, reinterpret_cast<uint16_t*>(l1_cos_hi), r);
        copy_tile_row_wr(reinterpret_cast<const uint16_t*>(l_rsin_hi), pr_hi, reinterpret_cast<uint16_t*>(l1_sin_hi), r);
    }
    bh_l1_store_fence_wr(l1_sin_hi + 2044u);
}

static inline void sync_wait_wr(volatile uint32_t* sp, uint32_t& want) {
    ++want;
    const uint32_t tag = 0x80000000u | want;
    do {
        invalidate_l1_cache();
        asm volatile("fence" ::: "memory");
    } while (sp[0] != tag);
    asm volatile("fence" ::: "memory");
    invalidate_l1_cache();
}

static inline void sync_ack_wr(volatile uint32_t* sp, uint32_t sync_l1_addr, uint32_t want) {
    sp[64] = want;
    bh_l1_store_fence_wr(sync_l1_addr + 256u);
}

void kernel_main() {
    constexpr uint32_t kvm_qsa = get_compile_time_arg_val(0);
    constexpr uint32_t HANDS = get_compile_time_arg_val(1);
    constexpr uint32_t KV_MODE = kvm_qsa & 15u;
    constexpr uint32_t USE_QSA = (kvm_qsa >> 4) & 1u;

    constexpr auto s_qf_args = TensorAccessorArgs<2>();
    constexpr auto s_vrot_args = TensorAccessorArgs<s_qf_args.next_compile_time_args_offset()>();
    constexpr auto s_rope_args = TensorAccessorArgs<s_vrot_args.next_compile_time_args_offset()>();

    uint32_t qf_addr = get_arg_val<uint32_t>(0);
    uint32_t vrot_addr = get_arg_val<uint32_t>(1);
    uint32_t rope_addr = get_arg_val<uint32_t>(2);
    uint32_t max_ctx = get_arg_val<uint32_t>(3);
    uint32_t mt_rt = get_arg_val<uint32_t>(4);
    uint32_t sync_l1_addr = get_arg_val<uint32_t>(5);
    uint32_t n_jobs = get_arg_val<uint32_t>(6);

    if (n_jobs == 0u) {
        return;
    }

    const auto s_qf = TensorAccessor(s_qf_args, qf_addr);
    const auto s_vrot = TensorAccessor(s_vrot_args, vrot_addr);
    const auto s_rope = TensorAccessor(s_rope_args, rope_addr);

    constexpr tt::CBIndex cb_cs = tt::CBIndex::c_2;
    constexpr tt::CBIndex cb_gate = tt::CBIndex::c_3;
    constexpr tt::CBIndex cb_ones = tt::CBIndex::c_4;
    constexpr tt::CBIndex cb_v_blk = tt::CBIndex::c_6;
    constexpr tt::CBIndex cb_v_sc = tt::CBIndex::c_8;
    constexpr tt::CBIndex cb_ctrl = tt::CBIndex::c_10;
    constexpr tt::CBIndex cb_kvpt = tt::CBIndex::c_11;
    constexpr tt::CBIndex cb_rcache = tt::CBIndex::c_12;
    constexpr tt::CBIndex cb_kvraw_v = tt::CBIndex::c_14;

    constexpr uint32_t kv_tbytes = (KV_MODE == 4u) ? BH_TILE_BFP4 : BH_TILE_BF16;
    constexpr uint32_t kv_8bytes = 8u * kv_tbytes;
    const uint32_t max_ctx_tiles = max_ctx >> 5;

    cb_reserve_back(cb_ones, 1u);
    if constexpr (KV_MODE == 4u) {
        fill_tile_bfp4_ones_wr(get_write_ptr(cb_ones));
    } else {
        fill_tile_bf16_wr(get_write_ptr(cb_ones), 0x3F80u);
    }
    cb_push_back(cb_ones, 1u);

    volatile uint32_t* sp = reinterpret_cast<volatile uint32_t*>(sync_l1_addr);
    uint32_t want = 0u;
    sync_wait_wr(sp, want);
    uint32_t packed = sp[1];
    uint32_t m_tokens = sp[2];
    sync_ack_wr(sp, sync_l1_addr, want);

    if (m_tokens > (mt_rt << 5)) {
        m_tokens = mt_rt << 5;
    }
    uint32_t has_part_past = packed & 1u;
    uint32_t n_full_past = packed >> 6;
    uint32_t past_b4 = n_full_past & ~3u;

    const BhCtrlHeaderPfBndW* hdr = reinterpret_cast<const BhCtrlHeaderPfBndW*>(get_write_ptr(cb_ctrl));
    const uint32_t* kvpt = reinterpret_cast<const uint32_t*>(get_write_ptr(cb_kvpt));
    uint32_t l1_rcache = get_write_ptr(cb_rcache);
    uint32_t l1_kvraw = get_write_ptr(cb_kvraw_v);
    uint32_t cached_pt_lo = 0xFFFFFFFFu;
    uint32_t cached_pt_hi = 0xFFFFFFFFu;

    auto load_past_v = [&](uint32_t kh, uint32_t b0, uint32_t cnt) {
        if constexpr (KV_MODE == 3u) {
            for (uint32_t j = 0u; j < cnt; ++j) {
                uint32_t sb = (max_ctx_tiles > 0u) ? ((b0 + j) % max_ctx_tiles) : (b0 + j);
                noc_async_read(paged_v_noc_addr_tq3(kvpt, kh, sb), l1_kvraw + j * BH_TQ3_BLK_BYTES, BH_TQ3_BLK_BYTES);
            }
            noc_async_read_barrier();
            invalidate_l1_cache();
            cb_reserve_back(cb_v_blk, 32u);
            cb_reserve_back(cb_v_sc, 4u);
            uint32_t l_dst = get_write_ptr(cb_v_blk);
            uint32_t l_sc = get_write_ptr(cb_v_sc);
            for (uint32_t j = 0u; j < cnt; ++j) {
                tq3_unpack_block_wr(l1_kvraw + j * BH_TQ3_BLK_BYTES, l_dst + (j << 14), l_sc + (j << 11));
            }
            cb_push_back(cb_v_sc, 4u);
            cb_push_back(cb_v_blk, 32u);
        } else {
            cb_reserve_back(cb_v_blk, 32u);
            uint32_t l_dst = get_write_ptr(cb_v_blk);
            for (uint32_t j = 0u; j < cnt; ++j) {
                uint32_t sb = (max_ctx_tiles > 0u) ? ((b0 + j) % max_ctx_tiles) : (b0 + j);
                uint32_t ld = l_dst + j * kv_8bytes;
                for (uint32_t d = 0u; d < 8u; ++d) {
                    noc_async_read(paged_v_noc_addr_tile(kvpt, kh, sb, d, kv_tbytes), ld + d * kv_tbytes, kv_tbytes);
                }
            }
            noc_async_read_barrier();
            cb_push_back(cb_v_blk, 32u);
        }
    };

    auto load_cur_v = [&](uint32_t kh, uint32_t tm0, uint32_t cnt) {
        if constexpr (KV_MODE == 3u) {
            for (uint32_t j = 0u; j < cnt; ++j) {
                uint32_t pg = (tm0 + j) * 2u + kh;
                noc_async_read_page(pg, s_vrot, l1_kvraw + j * BH_TQ3_BLK_BYTES);
            }
            noc_async_read_barrier();
            invalidate_l1_cache();
            cb_reserve_back(cb_v_blk, 32u);
            cb_reserve_back(cb_v_sc, 4u);
            uint32_t l_dst = get_write_ptr(cb_v_blk);
            uint32_t l_sc = get_write_ptr(cb_v_sc);
            for (uint32_t j = 0u; j < cnt; ++j) {
                tq3_unpack_block_wr(l1_kvraw + j * BH_TQ3_BLK_BYTES, l_dst + (j << 14), l_sc + (j << 11));
            }
            cb_push_back(cb_v_sc, 4u);
            cb_push_back(cb_v_blk, 32u);
        } else {
            cb_reserve_back(cb_v_blk, 32u);
            uint32_t l_dst = get_write_ptr(cb_v_blk);
            for (uint32_t j = 0u; j < cnt; ++j) {
                uint32_t jb = (tm0 + j) * 16u + kh * 8u;
                uint32_t ld = l_dst + j * kv_8bytes;
                for (uint32_t d = 0u; d < 8u; ++d) {
                    noc_async_read_page(jb + d, s_vrot, ld + d * kv_tbytes);
                }
            }
            noc_async_read_barrier();
            cb_push_back(cb_v_blk, 32u);
        }
    };

    for (uint32_t ji = 0u; ji < n_jobs; ++ji) {
        uint32_t job = get_arg_val<uint32_t>(7u + ji);
        uint32_t kh = job >> 16;
        uint32_t tm = job & 0xFFFFu;
        uint32_t base_t = tm << 5;
        uint32_t rows_in_tm = (m_tokens > base_t) ? (m_tokens - base_t) : 0u;
        if (rows_in_tm > 32u) {
            rows_in_tm = 32u;
        }

        cb_reserve_back(cb_cs, 4u);
        fill_rope_tiles_factored_wr(hdr, tm, rows_in_tm, l1_rcache, cached_pt_lo, cached_pt_hi, get_write_ptr(cb_cs), s_rope);
        cb_push_back(cb_cs, 4u);

        uint32_t n_sel = 0u;
        uint16_t sel_ids[64];
        if constexpr (USE_QSA != 0u) {
            sync_wait_wr(sp, want);
            n_sel = sp[1];
            const volatile uint16_t* sh_sel = reinterpret_cast<const volatile uint16_t*>(sync_l1_addr + 320u);
            for (uint32_t i = 0u; i < n_sel; ++i) {
                sel_ids[i] = sh_sel[i];
            }
            sync_ack_wr(sp, sync_l1_addr, want);
        }

        if (n_sel > 0u) {
            for (uint32_t si = 0u; si < n_sel; si += 4u) {
                if constexpr (KV_MODE == 3u) {
                    for (uint32_t j = 0u; j < 4u; ++j) {
                        uint32_t u = sel_ids[si + j];
                        if (u < n_full_past) {
                            uint32_t sb = (max_ctx_tiles > 0u) ? (u % max_ctx_tiles) : u;
                            noc_async_read(paged_v_noc_addr_tq3(kvpt, kh, sb), l1_kvraw + j * BH_TQ3_BLK_BYTES, BH_TQ3_BLK_BYTES);
                        } else {
                            uint32_t pg = (u - n_full_past) * 2u + kh;
                            noc_async_read_page(pg, s_vrot, l1_kvraw + j * BH_TQ3_BLK_BYTES);
                        }
                    }
                    noc_async_read_barrier();
                    invalidate_l1_cache();
                    cb_reserve_back(cb_v_blk, 32u);
                    cb_reserve_back(cb_v_sc, 4u);
                    uint32_t l_dst = get_write_ptr(cb_v_blk);
                    uint32_t l_sc = get_write_ptr(cb_v_sc);
                    for (uint32_t j = 0u; j < 4u; ++j) {
                        tq3_unpack_block_wr(l1_kvraw + j * BH_TQ3_BLK_BYTES, l_dst + (j << 14), l_sc + (j << 11));
                    }
                    cb_push_back(cb_v_sc, 4u);
                    cb_push_back(cb_v_blk, 32u);
                } else {
                    cb_reserve_back(cb_v_blk, 32u);
                    uint32_t l_dst = get_write_ptr(cb_v_blk);
                    for (uint32_t j = 0u; j < 4u; ++j) {
                        uint32_t u = sel_ids[si + j];
                        uint32_t ld = l_dst + j * kv_8bytes;
                        if (u < n_full_past) {
                            uint32_t sb = (max_ctx_tiles > 0u) ? (u % max_ctx_tiles) : u;
                            for (uint32_t d = 0u; d < 8u; ++d) {
                                noc_async_read(paged_v_noc_addr_tile(kvpt, kh, sb, d, kv_tbytes), ld + d * kv_tbytes, kv_tbytes);
                            }
                        } else {
                            uint32_t jb = (u - n_full_past) * 16u + kh * 8u;
                            for (uint32_t d = 0u; d < 8u; ++d) {
                                noc_async_read_page(jb + d, s_vrot, ld + d * kv_tbytes);
                            }
                        }
                    }
                    noc_async_read_barrier();
                    cb_push_back(cb_v_blk, 32u);
                }
            }
            if (has_part_past != 0u) {
                load_past_v(kh, n_full_past, 1u);
            }
            load_cur_v(kh, tm, 1u);
        } else {
            for (uint32_t blk = 0u; blk < past_b4; blk += 4u) {
                load_past_v(kh, blk, 4u);
            }
            if (n_full_past > past_b4) {
                load_past_v(kh, past_b4, n_full_past - past_b4);
            }
            if (has_part_past != 0u) {
                load_past_v(kh, n_full_past, 1u);
            }
            uint32_t cur_b4 = tm & ~3u;
            for (uint32_t tm_k = 0u; tm_k < cur_b4; tm_k += 4u) {
                load_cur_v(kh, tm_k, 4u);
            }
            load_cur_v(kh, cur_b4, (tm - cur_b4) + 1u);
        }

        for (uint32_t u = 0u; u < HANDS; ++u) {
            uint32_t h = kh * HANDS + u;
            uint32_t g_base = tm * 256u + h * 16u + 8u;
            cb_reserve_back(cb_gate, 8u);
            uint32_t lg = get_write_ptr(cb_gate);
            for (uint32_t d = 0u; d < 8u; ++d) {
                noc_async_read_page(g_base + d, s_qf, lg + (d << 11));
            }
            noc_async_read_barrier();
            cb_push_back(cb_gate, 8u);
        }
    }
}
