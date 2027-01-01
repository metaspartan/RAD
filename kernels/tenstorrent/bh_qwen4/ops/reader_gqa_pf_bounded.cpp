#include <cstdint>
#include "api/dataflow/dataflow_api.h"
#include "../bh_qwen4_layout.hpp"

struct BhCtrlHeaderPfBnd {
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

static_assert(sizeof(BhCtrlHeaderPfBnd) == 33344u, "ctrl size mismatch");

static constexpr uint16_t TQ3_CENTROID_BF16_RD[8] = {
    0xC00Au, 0xBFACu, 0xBF42u, 0xBE7Bu, 0x3E7Bu, 0x3F42u, 0x3FACu, 0x400Au
};

static inline uint32_t tile_elem_off_rd(uint32_t r, uint32_t c) {
    uint32_t face = ((r >> 4) << 1) | (c >> 4);
    return (face << 8) + ((r & 15u) << 4) + (c & 15u);
}

static inline void bh_l1_store_fence_rd(uint32_t last_word_addr) {
    const uint32_t v = *reinterpret_cast<const volatile uint32_t*>(last_word_addr);
    asm volatile("addi zero, %0, 0" :: "r"(v) : "memory");
}

static inline void zero_tile_rd(uint32_t l1_addr) {
    uint32_t* p = reinterpret_cast<uint32_t*>(l1_addr);
    for (uint32_t i = 0u; i < 512u; ++i) {
        p[i] = 0u;
    }
}

static __attribute__((noinline)) void tq3_unpack_block_strided_rd(
    uint32_t l1_raw_3200,
    uint32_t l1_tiles_base,
    uint32_t tile_stride_bytes,
    uint32_t l1_scale_row
) {
    zero_tile_rd(l1_scale_row);
    uint16_t* scp = reinterpret_cast<uint16_t*>(l1_scale_row);
    const uint8_t* base = reinterpret_cast<const uint8_t*>(l1_raw_3200);
    for (uint32_t r = 0u; r < 32u; ++r) {
        const uint8_t* rec = base + r * 100u;
        uint16_t sc = static_cast<uint16_t>(rec[0]) | (static_cast<uint16_t>(rec[1]) << 8);
        scp[tile_elem_off_rd(0u, r)] = sc;
        scp[tile_elem_off_rd(16u, r)] = sc;
        const uint8_t* in = rec + 4u;
        uint32_t f_lo = (r >> 4) << 1;
        uint32_t fr = r & 15u;
        for (uint32_t d = 0u; d < 8u; ++d) {
            uint16_t* tile = reinterpret_cast<uint16_t*>(l1_tiles_base + d * tile_stride_bytes);
            for (uint32_t half = 0u; half < 2u; ++half) {
                uint32_t* dp = reinterpret_cast<uint32_t*>(tile + ((f_lo + half) << 8) + (fr << 4));
                for (uint32_t g = 0u; g < 2u; ++g) {
                    uint32_t v = static_cast<uint32_t>(in[0])
                        | (static_cast<uint32_t>(in[1]) << 8)
                        | (static_cast<uint32_t>(in[2]) << 16);
                    in += 3u;
                    uint32_t c0 = TQ3_CENTROID_BF16_RD[v & 7u];
                    uint32_t c1 = TQ3_CENTROID_BF16_RD[(v >> 3) & 7u];
                    uint32_t c2 = TQ3_CENTROID_BF16_RD[(v >> 6) & 7u];
                    uint32_t c3 = TQ3_CENTROID_BF16_RD[(v >> 9) & 7u];
                    uint32_t c4 = TQ3_CENTROID_BF16_RD[(v >> 12) & 7u];
                    uint32_t c5 = TQ3_CENTROID_BF16_RD[(v >> 15) & 7u];
                    uint32_t c6 = TQ3_CENTROID_BF16_RD[(v >> 18) & 7u];
                    uint32_t c7 = TQ3_CENTROID_BF16_RD[(v >> 21) & 7u];
                    uint32_t* gp = dp + (g << 2);
                    gp[0] = c0 | (c1 << 16);
                    gp[1] = c2 | (c3 << 16);
                    gp[2] = c4 | (c5 << 16);
                    gp[3] = c6 | (c7 << 16);
                }
            }
        }
    }
    bh_l1_store_fence_rd(l1_tiles_base + 7u * tile_stride_bytes + 2044u);
    bh_l1_store_fence_rd(l1_scale_row + 2044u);
}

static inline uint64_t paged_k_noc_addr_tile(
    const uint32_t* kvpt,
    uint32_t kh,
    uint32_t abs_blk,
    uint32_t d,
    uint32_t tile_bytes
) {
    uint32_t slab_id = abs_blk >> 7;
    uint32_t local_blk = abs_blk & 127u;
    uint32_t slab_addr = kvpt[slab_id << 1];
    uint32_t off = ((kh << 7) + local_blk) * tile_bytes;
    return get_noc_addr_from_bank_id<true>(d, slab_addr + off);
}

static inline uint64_t paged_k_noc_addr_tq3(
    const uint32_t* kvpt,
    uint32_t kh,
    uint32_t abs_blk
) {
    uint32_t slab_id = abs_blk >> 7;
    uint32_t local_blk = abs_blk & 127u;
    uint32_t slab_addr = kvpt[slab_id << 1];
    uint32_t page_id = (kh << 7) + local_blk;
    uint32_t bank_id = page_id & 7u;
    uint32_t off = (page_id >> 3) * BH_TQ3_BLK_BYTES;
    return get_noc_addr_from_bank_id<true>(bank_id, slab_addr + off);
}

static inline void sync_publish_rd(volatile uint32_t* sp, uint32_t sync_l1_addr, uint32_t& seq) {
    ++seq;
    sp[16] = 0u;
    sp[32] = 0u;
    sp[48] = 0u;
    sp[64] = 0u;
    bh_l1_store_fence_rd(sync_l1_addr + 444u);
    asm volatile("fence rw, rw" ::: "memory");
    sp[0] = 0x80000000u | seq;
    bh_l1_store_fence_rd(sync_l1_addr);
    do {
        invalidate_l1_cache();
        asm volatile("fence" ::: "memory");
    } while (sp[16] != seq || sp[32] != seq || sp[48] != seq || sp[64] != seq);
    asm volatile("fence rw, rw" ::: "memory");
    sp[0] = 0u;
    bh_l1_store_fence_rd(sync_l1_addr);
}

void kernel_main() {
    constexpr uint32_t kvm_qsa = get_compile_time_arg_val(0);
    constexpr uint32_t HANDS = get_compile_time_arg_val(1);
    constexpr uint32_t KV_MODE = kvm_qsa & 15u;
    constexpr uint32_t USE_QSA = (kvm_qsa >> 4) & 1u;

    constexpr auto s_ctrl_args = TensorAccessorArgs<2>();
    constexpr auto s_qf_args = TensorAccessorArgs<s_ctrl_args.next_compile_time_args_offset()>();
    constexpr auto s_krope_args = TensorAccessorArgs<s_qf_args.next_compile_time_args_offset()>();
    constexpr auto s_qn_args = TensorAccessorArgs<s_krope_args.next_compile_time_args_offset()>();
    constexpr auto s_kvpt_args = TensorAccessorArgs<s_qn_args.next_compile_time_args_offset()>();
    constexpr auto s_fwht_args = TensorAccessorArgs<s_kvpt_args.next_compile_time_args_offset()>();
    constexpr auto s_out_args = TensorAccessorArgs<s_fwht_args.next_compile_time_args_offset()>();
    constexpr auto s_sel_args = TensorAccessorArgs<(USE_QSA != 0u) ? s_out_args.next_compile_time_args_offset() : 2u>();

    uint32_t ctrl_addr = get_arg_val<uint32_t>(0);
    uint32_t qf_addr = get_arg_val<uint32_t>(1);
    uint32_t krope_addr = get_arg_val<uint32_t>(2);
    uint32_t qn_addr = get_arg_val<uint32_t>(3);
    uint32_t kvpt_addr = get_arg_val<uint32_t>(4);
    uint32_t fwht_addr = get_arg_val<uint32_t>(5);
    uint32_t out_addr = get_arg_val<uint32_t>(6);
    uint32_t max_ctx = get_arg_val<uint32_t>(7);
    uint32_t mt_rt = get_arg_val<uint32_t>(8);
    uint32_t sync_l1_addr = get_arg_val<uint32_t>(9);
    uint32_t gqa_li = get_arg_val<uint32_t>(10);
    uint32_t sel_addr = get_arg_val<uint32_t>(11);
    uint32_t n_jobs = get_arg_val<uint32_t>(12);

    if (n_jobs == 0u) {
        return;
    }

    const auto s_ctrl = TensorAccessor(s_ctrl_args, ctrl_addr);
    const auto s_qf = TensorAccessor(s_qf_args, qf_addr);
    const auto s_krope = TensorAccessor(s_krope_args, krope_addr);
    const auto s_qn = TensorAccessor(s_qn_args, qn_addr);
    const auto s_kvpt = TensorAccessor(s_kvpt_args, kvpt_addr);
    const auto s_fwht = TensorAccessor(s_fwht_args, fwht_addr);
    const auto s_out = TensorAccessor(s_out_args, out_addr);
    const auto s_sel = TensorAccessor(s_sel_args, sel_addr, 256u);

    constexpr tt::CBIndex cb_x = tt::CBIndex::c_0;
    constexpr tt::CBIndex cb_w = tt::CBIndex::c_1;
    constexpr tt::CBIndex cb_k_blk = tt::CBIndex::c_5;
    constexpr tt::CBIndex cb_k_sc = tt::CBIndex::c_7;
    constexpr tt::CBIndex cb_ctrl = tt::CBIndex::c_10;
    constexpr tt::CBIndex cb_kvpt = tt::CBIndex::c_11;
    constexpr tt::CBIndex cb_kvraw_k = tt::CBIndex::c_13;
    constexpr tt::CBIndex cb_fwht = tt::CBIndex::c_15;
    constexpr tt::CBIndex cb_out = tt::CBIndex::c_16;

    constexpr uint32_t kv_tbytes = (KV_MODE == 4u) ? BH_TILE_BFP4 : BH_TILE_BF16;
    const uint32_t out_tb = get_tile_size(cb_out);
    const uint32_t max_ctx_tiles = max_ctx >> 5;

    uint32_t l1_ctrl = get_write_ptr(cb_ctrl);
    uint32_t l1_kvpt = get_write_ptr(cb_kvpt);
    uint32_t l1_kvraw = get_write_ptr(cb_kvraw_k);

    noc_async_read_page(0u, s_ctrl, l1_ctrl);
    noc_async_read_page(gqa_li, s_kvpt, l1_kvpt);
    noc_async_read_barrier();
    invalidate_l1_cache();

    const BhCtrlHeaderPfBnd* hdr = reinterpret_cast<const BhCtrlHeaderPfBnd*>(l1_ctrl);
    const uint32_t* kvpt = reinterpret_cast<const uint32_t*>(l1_kvpt);
    uint32_t m_tokens = hdr->m_tokens;
    uint32_t kv_len = hdr->kv_len;
    if (m_tokens > (mt_rt << 5)) {
        m_tokens = mt_rt << 5;
    }
    uint32_t n_full_past = kv_len >> 5;
    uint32_t rem_past = kv_len & 31u;
    uint32_t has_part_past = (rem_past != 0u) ? 1u : 0u;
    uint32_t past_b4 = n_full_past & ~3u;

    volatile uint32_t* sp = reinterpret_cast<volatile uint32_t*>(sync_l1_addr);
    uint32_t seq = 0u;
    sp[1] = (n_full_past << 6) | (rem_past << 1) | has_part_past;
    sp[2] = m_tokens;
    sync_publish_rd(sp, sync_l1_addr, seq);

    cb_reserve_back(cb_w, 8u);
    uint32_t lw = get_write_ptr(cb_w);
    for (uint32_t d = 0u; d < 8u; ++d) {
        noc_async_read_page(d, s_qn, lw + (d << 11));
    }
    if constexpr (KV_MODE != 0u) {
        cb_reserve_back(cb_fwht, 2u);
        uint32_t l_fw = get_write_ptr(cb_fwht);
        noc_async_read_page(0u, s_fwht, l_fw);
        noc_async_read_page(1u, s_fwht, l_fw + 2048u);
        noc_async_read_barrier();
        cb_push_back(cb_w, 8u);
        cb_push_back(cb_fwht, 2u);
    } else {
        noc_async_read_barrier();
        cb_push_back(cb_w, 8u);
    }

    auto load_past_k = [&](uint32_t kh, uint32_t b0, uint32_t cnt) {
        if constexpr (KV_MODE == 3u) {
            for (uint32_t j = 0u; j < cnt; ++j) {
                uint32_t sb = (max_ctx_tiles > 0u) ? ((b0 + j) % max_ctx_tiles) : (b0 + j);
                noc_async_read(paged_k_noc_addr_tq3(kvpt, kh, sb), l1_kvraw + j * BH_TQ3_BLK_BYTES, BH_TQ3_BLK_BYTES);
            }
            noc_async_read_barrier();
            invalidate_l1_cache();
            cb_reserve_back(cb_k_blk, 32u);
            cb_reserve_back(cb_k_sc, 4u);
            uint32_t l_dst = get_write_ptr(cb_k_blk);
            uint32_t l_sc = get_write_ptr(cb_k_sc);
            for (uint32_t j = 0u; j < cnt; ++j) {
                tq3_unpack_block_strided_rd(l1_kvraw + j * BH_TQ3_BLK_BYTES, l_dst + (j << 11), 4u * 2048u, l_sc + (j << 11));
            }
            cb_push_back(cb_k_sc, 4u);
            cb_push_back(cb_k_blk, 32u);
        } else {
            cb_reserve_back(cb_k_blk, 32u);
            uint32_t l_dst = get_write_ptr(cb_k_blk);
            for (uint32_t j = 0u; j < cnt; ++j) {
                uint32_t sb = (max_ctx_tiles > 0u) ? ((b0 + j) % max_ctx_tiles) : (b0 + j);
                for (uint32_t d = 0u; d < 8u; ++d) {
                    noc_async_read(paged_k_noc_addr_tile(kvpt, kh, sb, d, kv_tbytes), l_dst + ((d << 2) + j) * kv_tbytes, kv_tbytes);
                }
            }
            noc_async_read_barrier();
            cb_push_back(cb_k_blk, 32u);
        }
    };

    auto load_cur_k = [&](uint32_t kh, uint32_t tm0, uint32_t cnt) {
        if constexpr (KV_MODE == 3u) {
            for (uint32_t j = 0u; j < cnt; ++j) {
                uint32_t pg = (tm0 + j) * 2u + kh;
                noc_async_read_page(pg, s_krope, l1_kvraw + j * BH_TQ3_BLK_BYTES);
            }
            noc_async_read_barrier();
            invalidate_l1_cache();
            cb_reserve_back(cb_k_blk, 32u);
            cb_reserve_back(cb_k_sc, 4u);
            uint32_t l_dst = get_write_ptr(cb_k_blk);
            uint32_t l_sc = get_write_ptr(cb_k_sc);
            for (uint32_t j = 0u; j < cnt; ++j) {
                tq3_unpack_block_strided_rd(l1_kvraw + j * BH_TQ3_BLK_BYTES, l_dst + (j << 11), 4u * 2048u, l_sc + (j << 11));
            }
            cb_push_back(cb_k_sc, 4u);
            cb_push_back(cb_k_blk, 32u);
        } else {
            cb_reserve_back(cb_k_blk, 32u);
            uint32_t l_dst = get_write_ptr(cb_k_blk);
            for (uint32_t j = 0u; j < cnt; ++j) {
                uint32_t jb = (tm0 + j) * 16u + kh * 8u;
                for (uint32_t d = 0u; d < 8u; ++d) {
                    noc_async_read_page(jb + d, s_krope, l_dst + ((d << 2) + j) * kv_tbytes);
                }
            }
            noc_async_read_barrier();
            cb_push_back(cb_k_blk, 32u);
        }
    };

    for (uint32_t ji = 0u; ji < n_jobs; ++ji) {
        uint32_t job = get_arg_val<uint32_t>(13u + ji);
        uint32_t kh = job >> 16;
        uint32_t tm = job & 0xFFFFu;

        for (uint32_t u = 0u; u < HANDS; ++u) {
            uint32_t h = kh * HANDS + u;
            uint32_t q_base = tm * 256u + h * 16u;
            cb_reserve_back(cb_x, 8u);
            uint32_t lx = get_write_ptr(cb_x);
            for (uint32_t d = 0u; d < 8u; ++d) {
                noc_async_read_page(q_base + d, s_qf, lx + (d << 11));
            }
            noc_async_read_barrier();
            cb_push_back(cb_x, 8u);
        }

        uint32_t n_sel = 0u;
        uint16_t sel_ids[64];
        if constexpr (USE_QSA != 0u) {
            noc_async_read_page(tm, s_sel, l1_kvraw);
            noc_async_read_barrier();
            invalidate_l1_cache();
            const uint16_t* sp_sel = reinterpret_cast<const uint16_t*>(l1_kvraw);
            n_sel = sp_sel[0];
            if (n_sel > 64u) {
                n_sel = 64u;
            }
            n_sel &= ~3u;
            const uint32_t max_u = n_full_past + tm;
            if (max_u == 0u) {
                n_sel = 0u;
            }
            volatile uint16_t* sh_sel = reinterpret_cast<volatile uint16_t*>(sync_l1_addr + 320u);
            for (uint32_t i = 0u; i < n_sel; ++i) {
                uint32_t id = static_cast<uint32_t>(sp_sel[1u + i]);
                if (id >= max_u) {
                    id = max_u - 1u;
                }
                sel_ids[i] = static_cast<uint16_t>(id);
                sh_sel[i] = static_cast<uint16_t>(id);
            }
            sp[1] = n_sel;
            sync_publish_rd(sp, sync_l1_addr, seq);
        }

        if (n_sel > 0u) {
            for (uint32_t si = 0u; si < n_sel; si += 4u) {
                if constexpr (KV_MODE == 3u) {
                    for (uint32_t j = 0u; j < 4u; ++j) {
                        uint32_t u = sel_ids[si + j];
                        if (u < n_full_past) {
                            uint32_t sb = (max_ctx_tiles > 0u) ? (u % max_ctx_tiles) : u;
                            noc_async_read(paged_k_noc_addr_tq3(kvpt, kh, sb), l1_kvraw + j * BH_TQ3_BLK_BYTES, BH_TQ3_BLK_BYTES);
                        } else {
                            uint32_t pg = (u - n_full_past) * 2u + kh;
                            noc_async_read_page(pg, s_krope, l1_kvraw + j * BH_TQ3_BLK_BYTES);
                        }
                    }
                    noc_async_read_barrier();
                    invalidate_l1_cache();
                    cb_reserve_back(cb_k_blk, 32u);
                    cb_reserve_back(cb_k_sc, 4u);
                    uint32_t l_dst = get_write_ptr(cb_k_blk);
                    uint32_t l_sc = get_write_ptr(cb_k_sc);
                    for (uint32_t j = 0u; j < 4u; ++j) {
                        tq3_unpack_block_strided_rd(l1_kvraw + j * BH_TQ3_BLK_BYTES, l_dst + (j << 11), 4u * 2048u, l_sc + (j << 11));
                    }
                    cb_push_back(cb_k_sc, 4u);
                    cb_push_back(cb_k_blk, 32u);
                } else {
                    cb_reserve_back(cb_k_blk, 32u);
                    uint32_t l_dst = get_write_ptr(cb_k_blk);
                    for (uint32_t j = 0u; j < 4u; ++j) {
                        uint32_t u = sel_ids[si + j];
                        if (u < n_full_past) {
                            uint32_t sb = (max_ctx_tiles > 0u) ? (u % max_ctx_tiles) : u;
                            for (uint32_t d = 0u; d < 8u; ++d) {
                                noc_async_read(paged_k_noc_addr_tile(kvpt, kh, sb, d, kv_tbytes), l_dst + ((d << 2) + j) * kv_tbytes, kv_tbytes);
                            }
                        } else {
                            uint32_t jb = (u - n_full_past) * 16u + kh * 8u;
                            for (uint32_t d = 0u; d < 8u; ++d) {
                                noc_async_read_page(jb + d, s_krope, l_dst + ((d << 2) + j) * kv_tbytes);
                            }
                        }
                    }
                    noc_async_read_barrier();
                    cb_push_back(cb_k_blk, 32u);
                }
            }
            if (has_part_past != 0u) {
                load_past_k(kh, n_full_past, 1u);
            }
            load_cur_k(kh, tm, 1u);
        } else {
            for (uint32_t blk = 0u; blk < past_b4; blk += 4u) {
                load_past_k(kh, blk, 4u);
            }
            if (n_full_past > past_b4) {
                load_past_k(kh, past_b4, n_full_past - past_b4);
            }
            if (has_part_past != 0u) {
                load_past_k(kh, n_full_past, 1u);
            }
            uint32_t cur_b4 = tm & ~3u;
            for (uint32_t tm_k = 0u; tm_k < cur_b4; tm_k += 4u) {
                load_cur_k(kh, tm_k, 4u);
            }
            load_cur_k(kh, cur_b4, (tm - cur_b4) + 1u);
        }

        for (uint32_t u = 0u; u < HANDS; ++u) {
            uint32_t h = kh * HANDS + u;
            uint32_t out_base = tm * 128u + h * 8u;
            cb_wait_front(cb_out, 8u);
            uint32_t l_out = get_read_ptr(cb_out);
            for (uint32_t d = 0u; d < 8u; ++d) {
                noc_async_write_page(out_base + d, s_out, l_out + d * out_tb);
            }
            noc_async_writes_flushed();
            cb_pop_front(cb_out, 8u);
        }
    }

    noc_async_write_barrier();
    for (uint32_t i = 0u; i < 128u; ++i) {
        sp[i] = 0u;
    }
    bh_l1_store_fence_rd(sync_l1_addr + 508u);
}
