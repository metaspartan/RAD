#include <cstdint>
#include "api/dataflow/dataflow_api.h"
#include "../bh_muse_layout.hpp"

namespace {

FORCE_INLINE void maw_fence(uint32_t addr) {
    const uint32_t v = *reinterpret_cast<const volatile uint32_t*>(addr);
    asm volatile("addi zero, %0, 0" :: "r"(v) : "memory");
}

static inline void maw_zero_bytes(uint32_t addr, uint32_t n_bytes) {
    uint32_t* p = reinterpret_cast<uint32_t*>(addr);
    uint32_t n = n_bytes >> 2;
    for (uint32_t i = 0u; i < n; ++i) {
        p[i] = 0u;
    }
}

static inline void maw_copy_bf16_row(const uint16_t* src, uint32_t sr, uint16_t* dst, uint32_t dr) {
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

static inline void maw_copy_bfp4_row(const uint8_t* src, uint32_t sr, uint8_t* dst, uint32_t dr) {
    uint32_t sf0 = (sr >> 4) << 1;
    uint32_t sr16 = sr & 15u;
    uint32_t df0 = (dr >> 4) << 1;
    uint32_t dr16 = dr & 15u;
    dst[(df0 << 4) + dr16] = src[(sf0 << 4) + sr16];
    dst[((df0 + 1u) << 4) + dr16] = src[((sf0 + 1u) << 4) + sr16];
    const uint32_t* s0 = reinterpret_cast<const uint32_t*>(src + 64u + (sf0 << 7) + (sr16 << 3));
    const uint32_t* s1 = reinterpret_cast<const uint32_t*>(src + 64u + ((sf0 + 1u) << 7) + (sr16 << 3));
    uint32_t* d0 = reinterpret_cast<uint32_t*>(dst + 64u + (df0 << 7) + (dr16 << 3));
    uint32_t* d1 = reinterpret_cast<uint32_t*>(dst + 64u + ((df0 + 1u) << 7) + (dr16 << 3));
    d0[0] = s0[0];
    d0[1] = s0[1];
    d1[0] = s1[0];
    d1[1] = s1[1];
}

static inline uint64_t maw_global_kv_noc(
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

static inline uint64_t maw_swa_kv_noc(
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

template <uint32_t IS_SWA, uint32_t KV_MODE>
static inline void maw_commit_kv_block(
    const uint32_t* kvpt,
    uint32_t swa_addr,
    uint32_t is_v,
    uint32_t kh,
    uint32_t abs0,
    uint32_t rows,
    uint32_t l1_src,
    uint32_t l1_stage
) {
    constexpr uint32_t tbytes = (KV_MODE == 4u) ? MUSE_TILE_BFP4 : MUSE_TILE_BF16;
    if ((abs0 & 31u) == 0u && rows == 32u) {
        uint32_t dst_blk = abs0 >> 5;
        for (uint32_t d = 0u; d < 4u; ++d) {
            uint64_t dst_noc = (IS_SWA != 0u)
                ? maw_swa_kv_noc(swa_addr, kh, dst_blk, d, tbytes)
                : maw_global_kv_noc(kvpt, is_v, kh, dst_blk, d, tbytes);
            noc_async_write(l1_src + d * tbytes, dst_noc, tbytes);
        }
        noc_async_write_barrier();
        return;
    }

    uint32_t open_blk = 0xFFFFFFFFu;
    for (uint32_t r = 0u; r < rows; ++r) {
        uint32_t pos = abs0 + r;
        uint32_t dst_blk = pos >> 5;
        uint32_t dst_r = pos & 31u;
        if (dst_blk != open_blk) {
            if (open_blk != 0xFFFFFFFFu) {
                maw_fence(l1_stage + 4u * tbytes - 4u);
                for (uint32_t d = 0u; d < 4u; ++d) {
                    uint64_t dst_noc = (IS_SWA != 0u)
                        ? maw_swa_kv_noc(swa_addr, kh, open_blk, d, tbytes)
                        : maw_global_kv_noc(kvpt, is_v, kh, open_blk, d, tbytes);
                    noc_async_write(l1_stage + d * tbytes, dst_noc, tbytes);
                }
                noc_async_write_barrier();
            }
            open_blk = dst_blk;
            if (dst_r == 0u) {
                maw_zero_bytes(l1_stage, 4u * tbytes);
            } else {
                for (uint32_t d = 0u; d < 4u; ++d) {
                    uint64_t src_noc = (IS_SWA != 0u)
                        ? maw_swa_kv_noc(swa_addr, kh, dst_blk, d, tbytes)
                        : maw_global_kv_noc(kvpt, is_v, kh, dst_blk, d, tbytes);
                    noc_async_read(src_noc, l1_stage + d * tbytes, tbytes);
                }
                noc_async_read_barrier();
                invalidate_l1_cache();
            }
        }
        for (uint32_t d = 0u; d < 4u; ++d) {
            if constexpr (KV_MODE == 4u) {
                maw_copy_bfp4_row(
                    reinterpret_cast<const uint8_t*>(l1_src + d * tbytes),
                    r,
                    reinterpret_cast<uint8_t*>(l1_stage + d * tbytes),
                    dst_r);
            } else {
                maw_copy_bf16_row(
                    reinterpret_cast<const uint16_t*>(l1_src + d * tbytes),
                    r,
                    reinterpret_cast<uint16_t*>(l1_stage + d * tbytes),
                    dst_r);
            }
        }
    }
    if (open_blk != 0xFFFFFFFFu) {
        maw_fence(l1_stage + 4u * tbytes - 4u);
        for (uint32_t d = 0u; d < 4u; ++d) {
            uint64_t dst_noc = (IS_SWA != 0u)
                ? maw_swa_kv_noc(swa_addr, kh, open_blk, d, tbytes)
                : maw_global_kv_noc(kvpt, is_v, kh, open_blk, d, tbytes);
            noc_async_write(l1_stage + d * tbytes, dst_noc, tbytes);
        }
        noc_async_write_barrier();
    }
}

}

void kernel_main() {
    constexpr uint32_t IS_SWA = get_compile_time_arg_val(0);
    constexpr uint32_t KV_MODE = get_compile_time_arg_val(1);
    constexpr uint32_t PF_SPLIT = get_compile_time_arg_val(2);
    constexpr uint32_t MULTI_SPLIT = get_compile_time_arg_val(3);
    constexpr auto s_out_args = TensorAccessorArgs<4>();
    constexpr auto s_kvpt_args = TensorAccessorArgs<s_out_args.next_compile_time_args_offset()>();
    constexpr auto s_tk_args = TensorAccessorArgs<s_kvpt_args.next_compile_time_args_offset()>();
    constexpr auto s_tv_args = TensorAccessorArgs<s_tk_args.next_compile_time_args_offset()>();

    const uint32_t out_addr = get_common_arg_val<uint32_t>(0);
    const uint32_t kvpt_addr = get_common_arg_val<uint32_t>(1);
    const uint32_t swa_k_addr = get_common_arg_val<uint32_t>(2);
    const uint32_t swa_v_addr = get_common_arg_val<uint32_t>(3);
    const uint32_t glob_li = get_common_arg_val<uint32_t>(4);
    const uint32_t n_glob_layers = get_common_arg_val<uint32_t>(5);
    const uint32_t mt_total = get_common_arg_val<uint32_t>(6);
    const uint32_t sync_l1_addr = get_common_arg_val<uint32_t>(7);
    const uint32_t sem_kv_ready_addr = get_semaphore(get_common_arg_val<uint32_t>(8));
    const uint32_t rect_w = get_common_arg_val<uint32_t>(9);
    const uint32_t tk_addr = get_common_arg_val<uint32_t>(10);
    const uint32_t tv_addr = get_common_arg_val<uint32_t>(11);
    const uint32_t layer_idx = get_common_arg_val<uint32_t>(12);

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

    const auto s_kvpt = TensorAccessor(s_kvpt_args, kvpt_addr);
    const auto s_tk = TensorAccessor(s_tk_args, tk_addr);
    const auto s_tv = TensorAccessor(s_tv_args, tv_addr);

    constexpr tt::CBIndex cb_kvpt_w = tt::CBIndex::c_14;
    constexpr tt::CBIndex cb_out = tt::CBIndex::c_16;
    constexpr tt::CBIndex cb_k_out = tt::CBIndex::c_17;
    constexpr tt::CBIndex cb_v_out = tt::CBIndex::c_18;
    constexpr tt::CBIndex cb_merge = tt::CBIndex::c_19;
    constexpr tt::CBIndex cb_ctrl = tt::CBIndex::c_28;
    constexpr tt::CBIndex cb_stage = tt::CBIndex::c_30;

    constexpr uint32_t kv_tbytes = (KV_MODE == 4u) ? MUSE_TILE_BFP4 : MUSE_TILE_BF16;

    const uint32_t l1_ctrl = get_write_ptr(cb_ctrl);
    const uint32_t l1_kvpt = get_write_ptr(cb_kvpt_w);
    const uint32_t l1_stage = get_write_ptr(cb_stage);
    const uint32_t l1_merge = get_write_ptr(cb_merge);
    const MuseCtrlHeader* hdr = reinterpret_cast<const MuseCtrlHeader*>(l1_ctrl);
    const uint32_t* kvpt = reinterpret_cast<const uint32_t*>(l1_kvpt);

    if constexpr (PF_SPLIT <= 1u) {
        if (qh_in_kv == 0u) {
            if constexpr (IS_SWA == 0u) {
                noc_async_read_page(glob_li, s_kvpt, l1_kvpt);
                noc_async_read_barrier();
                invalidate_l1_cache();
            } else if (swa_k_addr == 0u) {
                noc_async_read_page(glob_li, s_kvpt, l1_kvpt);
                noc_async_read_barrier();
                invalidate_l1_cache();
            }
        }
    }

    volatile uint32_t* sp = reinterpret_cast<volatile uint32_t*>(sync_l1_addr);
    const uint32_t mt_loop = (mt_total > 0u) ? mt_total : 1u;

    for (uint32_t tm = split_id; tm < mt_loop; tm += N_SPLITS) {
        uint32_t want = 0x80000000u | (tm + 1u);
        uint32_t v = 0u;
        do {
            invalidate_l1_cache();
            asm volatile("fence" ::: "memory");
            v = sp[0];
        } while (v != want);
        invalidate_l1_cache();
        asm volatile("fence" ::: "memory");
        const uint32_t is_kv_writer = sp[3];
        const uint32_t rows = sp[4];
        const uint32_t cur_kv_len = sp[5];
        const uint32_t is_multi_seq = sp[6];
        sp[64] = want;
        maw_fence(sync_l1_addr + 256u);

        if (is_kv_writer != 0u) {
            cb_wait_front(cb_k_out, 4u);
            cb_wait_front(cb_v_out, 4u);
            uint32_t l_ko = get_read_ptr(cb_k_out);
            uint32_t l_vo = get_read_ptr(cb_v_out);

            if (is_multi_seq == 0u) {
                if (hdr->is_tree == 0u) {
                    maw_commit_kv_block<IS_SWA, KV_MODE>(kvpt, swa_k_addr, 0u, kh, cur_kv_len, rows, l_ko, l1_stage);
                    maw_commit_kv_block<IS_SWA, KV_MODE>(kvpt, swa_v_addr, 1u, kh, cur_kv_len, rows, l_vo, l1_stage);
                } else {
                    uint32_t tbase = (layer_idx * 2u + kh) * 4u;
                    for (uint32_t d = 0u; d < 4u; ++d) {
                        noc_async_write(l_ko + d * kv_tbytes, s_tk.get_noc_addr(tbase + d), kv_tbytes);
                        noc_async_write(l_vo + d * kv_tbytes, s_tv.get_noc_addr(tbase + d), kv_tbytes);
                    }
                    noc_async_write_barrier();
                }
            } else {
                const uint32_t l1_stage_k = l1_stage;
                const uint32_t l1_stage_v = l1_stage + 4u * kv_tbytes;
                uint32_t u_idx = 0u;
                uint32_t r = 0u;
                while (r < rows) {
                    uint32_t seq_u = hdr->row_seq[r];
                    uint32_t r0 = r;
                    while (r < rows && hdr->row_seq[r] == seq_u) {
                        ++r;
                    }
                    if ((u_idx % MS_SPLITS) == ms_id) {
                        if constexpr (IS_SWA == 0u) {
                            noc_async_read_page(seq_u * n_glob_layers + glob_li, s_kvpt, l1_kvpt);
                            noc_async_read_barrier();
                            invalidate_l1_cache();
                        }
                        uint32_t swa_k_base = (IS_SWA != 0u) ? kvpt[seq_u] : 0u;
                        uint32_t swa_v_base = (IS_SWA != 0u) ? kvpt[16u + seq_u] : 0u;
                        uint32_t open_blk = 0xFFFFFFFFu;
                        for (uint32_t rr = r0; rr < r; ++rr) {
                            uint32_t pos_r = hdr->row_kv_len[rr];
                            uint32_t dst_blk = pos_r >> 5;
                            uint32_t dst_r = pos_r & 31u;
                            if (dst_blk != open_blk) {
                                if (open_blk != 0xFFFFFFFFu) {
                                    maw_fence(l1_stage_v + 4u * kv_tbytes - 4u);
                                    for (uint32_t d = 0u; d < 4u; ++d) {
                                        uint64_t wnk = (IS_SWA != 0u)
                                            ? maw_swa_kv_noc(swa_k_base, kh, open_blk, d, kv_tbytes)
                                            : maw_global_kv_noc(kvpt, 0u, kh, open_blk, d, kv_tbytes);
                                        uint64_t wnv = (IS_SWA != 0u)
                                            ? maw_swa_kv_noc(swa_v_base, kh, open_blk, d, kv_tbytes)
                                            : maw_global_kv_noc(kvpt, 1u, kh, open_blk, d, kv_tbytes);
                                        noc_async_write(l1_stage_k + d * kv_tbytes, wnk, kv_tbytes);
                                        noc_async_write(l1_stage_v + d * kv_tbytes, wnv, kv_tbytes);
                                    }
                                    noc_async_write_barrier();
                                }
                                open_blk = dst_blk;
                                if (dst_r == 0u) {
                                    maw_zero_bytes(l1_stage_k, 8u * kv_tbytes);
                                } else {
                                    for (uint32_t d = 0u; d < 4u; ++d) {
                                        uint64_t rnk = (IS_SWA != 0u)
                                            ? maw_swa_kv_noc(swa_k_base, kh, dst_blk, d, kv_tbytes)
                                            : maw_global_kv_noc(kvpt, 0u, kh, dst_blk, d, kv_tbytes);
                                        uint64_t rnv = (IS_SWA != 0u)
                                            ? maw_swa_kv_noc(swa_v_base, kh, dst_blk, d, kv_tbytes)
                                            : maw_global_kv_noc(kvpt, 1u, kh, dst_blk, d, kv_tbytes);
                                        noc_async_read(rnk, l1_stage_k + d * kv_tbytes, kv_tbytes);
                                        noc_async_read(rnv, l1_stage_v + d * kv_tbytes, kv_tbytes);
                                    }
                                    noc_async_read_barrier();
                                    invalidate_l1_cache();
                                }
                            }
                            for (uint32_t d = 0u; d < 4u; ++d) {
                                if constexpr (KV_MODE == 4u) {
                                    maw_copy_bfp4_row(
                                        reinterpret_cast<const uint8_t*>(l_ko + d * kv_tbytes),
                                        rr,
                                        reinterpret_cast<uint8_t*>(l1_stage_k + d * kv_tbytes),
                                        dst_r);
                                    maw_copy_bfp4_row(
                                        reinterpret_cast<const uint8_t*>(l_vo + d * kv_tbytes),
                                        rr,
                                        reinterpret_cast<uint8_t*>(l1_stage_v + d * kv_tbytes),
                                        dst_r);
                                } else {
                                    maw_copy_bf16_row(
                                        reinterpret_cast<const uint16_t*>(l_ko + d * kv_tbytes),
                                        rr,
                                        reinterpret_cast<uint16_t*>(l1_stage_k + d * kv_tbytes),
                                        dst_r);
                                    maw_copy_bf16_row(
                                        reinterpret_cast<const uint16_t*>(l_vo + d * kv_tbytes),
                                        rr,
                                        reinterpret_cast<uint16_t*>(l1_stage_v + d * kv_tbytes),
                                        dst_r);
                                }
                            }
                        }
                        if (open_blk != 0xFFFFFFFFu) {
                            maw_fence(l1_stage_v + 4u * kv_tbytes - 4u);
                            for (uint32_t d = 0u; d < 4u; ++d) {
                                uint64_t wnk = (IS_SWA != 0u)
                                    ? maw_swa_kv_noc(swa_k_base, kh, open_blk, d, kv_tbytes)
                                    : maw_global_kv_noc(kvpt, 0u, kh, open_blk, d, kv_tbytes);
                                uint64_t wnv = (IS_SWA != 0u)
                                    ? maw_swa_kv_noc(swa_v_base, kh, open_blk, d, kv_tbytes)
                                    : maw_global_kv_noc(kvpt, 1u, kh, open_blk, d, kv_tbytes);
                                noc_async_write(l1_stage_k + d * kv_tbytes, wnk, kv_tbytes);
                                noc_async_write(l1_stage_v + d * kv_tbytes, wnv, kv_tbytes);
                            }
                            noc_async_write_barrier();
                        }
                    }
                    ++u_idx;
                }
            }

            cb_pop_front(cb_k_out, 4u);
            cb_pop_front(cb_v_out, 4u);

            if (mt_loop > 1u && tm + 1u < mt_loop) {
                uint32_t base_peer = kh << 4;
                for (uint32_t p = 0u; p < 16u; ++p) {
                    uint32_t ph = base_peer + p;
                    uint32_t px_pk = get_common_arg_val<uint32_t>(13u + (ph >> 1));
                    uint32_t pxy = (px_pk >> ((ph & 1u) << 4)) & 0xFFFFu;
                    uint32_t px = pxy & 0xFFu;
                    uint32_t py = (pxy >> 8) & 0xFFu;
                    noc_semaphore_inc(get_noc_addr(px, py, sem_kv_ready_addr), 1u);
                }
                noc_async_atomic_barrier();
            }
        }

        cb_wait_front(cb_out, 4u);
        uint32_t l_o = get_read_ptr(cb_out);
        if constexpr (MULTI_SPLIT > 1u) {
            if (ms_id != 0u) {
                uint32_t px_pk = get_common_arg_val<uint32_t>(13u + (h >> 1));
                uint32_t pxy = (px_pk >> ((h & 1u) << 4)) & 0xFFFFu;
                uint32_t px = pxy & 0xFFu;
                uint32_t py = (pxy >> 8) & 0xFFu;
                uint32_t dst_l1 = l1_merge + (ms_id - 1u) * 8192u;
                noc_async_write_one_packet(l_o, get_noc_addr(px, py, dst_l1), 8192u);
                noc_async_write_barrier();
                noc_semaphore_inc(get_noc_addr(px, py, sem_kv_ready_addr), 1u);
                noc_async_atomic_barrier();
                cb_pop_front(cb_out, 4u);
                continue;
            } else {
                volatile tt_l1_ptr uint32_t* sem_r = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(sem_kv_ready_addr);
                noc_semaphore_wait(sem_r, MULTI_SPLIT - 1u);
                noc_semaphore_set(sem_r, 0u);
                maw_fence(sem_kv_ready_addr);
                invalidate_l1_cache();
                uint32_t u_idx = 0u;
                uint32_t r = 0u;
                while (r < rows) {
                    uint32_t seq_u = hdr->row_seq[r];
                    uint32_t r0 = r;
                    while (r < rows && hdr->row_seq[r] == seq_u) {
                        ++r;
                    }
                    uint32_t owner = u_idx % MULTI_SPLIT;
                    if (owner != 0u) {
                        uint32_t src_base = l1_merge + (owner - 1u) * 8192u;
                        for (uint32_t rr = r0; rr < r; ++rr) {
                            for (uint32_t d = 0u; d < 4u; ++d) {
                                maw_copy_bf16_row(
                                    reinterpret_cast<const uint16_t*>(src_base + (d << 11)),
                                    rr,
                                    reinterpret_cast<uint16_t*>(l_o + (d << 11)),
                                    rr);
                            }
                        }
                    }
                    ++u_idx;
                }
                maw_fence(l_o + 8188u);
            }
        }
        uint32_t out_base = tm * 128u + (h << 2);
        for (uint32_t d = 0u; d < 4u; ++d) {
            uint32_t page = out_base + d;
            uint64_t dst = get_noc_addr_from_bank_id<true>(page & 7u, out_addr + ((page >> 3) << 11));
            noc_async_write_one_packet(l_o + (d << 11), dst, 2048u, noc_index, 3u);
        }
        noc_async_writes_flushed();
        cb_pop_front(cb_out, 4u);
    }
    noc_async_write_barrier();
}
