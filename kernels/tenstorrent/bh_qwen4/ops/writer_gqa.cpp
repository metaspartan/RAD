#include <cstdint>
#include "api/dataflow/dataflow_api.h"
#include "../bh_qwen4_layout.hpp"

struct BhCtrlHeaderWr {
    uint32_t m_tokens;
    uint32_t pos0;
    uint32_t kv_len;
    uint32_t is_tree;
    uint32_t n_acc_prev;
    uint32_t ssm_in_slot;
    uint32_t ssm_out_slot;
    uint32_t ctrl_flags;
    int32_t tok_ids[4096];
    int32_t pos_ids[4096];
    int32_t parent[32];
    uint64_t anc_mask[32];
    int32_t prev_path[32];
    uint32_t tail_pad[8];
};

static_assert(sizeof(BhCtrlHeaderWr) == 33344u, "ctrl size mismatch");

static inline uint32_t tile_elem_off_w(uint32_t r, uint32_t c) {
    uint32_t face = ((r >> 4) << 1) | (c >> 4);
    return (face << 8) + ((r & 15u) << 4) + (c & 15u);
}

static inline void bh_l1_store_fence_w(uint32_t last_word_addr) {
    const uint32_t v = *reinterpret_cast<const volatile uint32_t*>(last_word_addr);
    asm volatile("addi zero, %0, 0" :: "r"(v) : "memory");
}

static inline void zero_bytes_u32_w(uint32_t l1_addr, uint32_t n_bytes) {
    uint32_t* p = reinterpret_cast<uint32_t*>(l1_addr);
    uint32_t n = n_bytes >> 2;
    for (uint32_t i = 0u; i < n; ++i) {
        p[i] = 0u;
    }
}

static inline void copy_bytes_u32_w(uint32_t src_addr, uint32_t dst_addr, uint32_t n_bytes) {
    const uint32_t* s = reinterpret_cast<const uint32_t*>(src_addr);
    uint32_t* d = reinterpret_cast<uint32_t*>(dst_addr);
    uint32_t n = n_bytes >> 2;
    for (uint32_t i = 0u; i < n; ++i) {
        d[i] = s[i];
    }
}

static inline void copy_tile_row_w(const uint16_t* src, uint32_t src_r, uint16_t* dst, uint32_t dst_r) {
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

static inline void copy_bfp4_row_w(const uint8_t* src, uint32_t src_r, uint8_t* dst, uint32_t dst_r) {
    uint32_t sf0 = (src_r >> 4) << 1;
    uint32_t sr = src_r & 15u;
    uint32_t df0 = (dst_r >> 4) << 1;
    uint32_t dr = dst_r & 15u;
    dst[(df0 << 4) + dr] = src[(sf0 << 4) + sr];
    dst[((df0 + 1u) << 4) + dr] = src[((sf0 + 1u) << 4) + sr];
    const uint32_t* s0 = reinterpret_cast<const uint32_t*>(src + 64u + (sf0 << 7) + (sr << 3));
    const uint32_t* s1 = reinterpret_cast<const uint32_t*>(src + 64u + ((sf0 + 1u) << 7) + (sr << 3));
    uint32_t* d0 = reinterpret_cast<uint32_t*>(dst + 64u + (df0 << 7) + (dr << 3));
    uint32_t* d1 = reinterpret_cast<uint32_t*>(dst + 64u + ((df0 + 1u) << 7) + (dr << 3));
    d0[0] = s0[0];
    d0[1] = s0[1];
    d1[0] = s1[0];
    d1[1] = s1[1];
}

static inline void canonicalize_bfp4_tile_w(uint32_t l1_addr) {
    uint32_t* p = reinterpret_cast<uint32_t*>(l1_addr + 64u);
    for (uint32_t i = 0u; i < 128u; ++i) {
        uint32_t w = p[i];
        uint32_t m = (w & 0x88888888u) & ~(((w & 0x77777777u) + 0x77777777u) & 0x88888888u);
        p[i] = w & ~m;
    }
}

static inline uint32_t quant_tq3_bf16_w(uint16_t u) {
    int32_t k = (u & 0x8000u) ? -static_cast<int32_t>(u & 0x7FFFu) : static_cast<int32_t>(u);
    if (k < 0) {
        if (k < -0x3F86) {
            return (k < -0x3FE0) ? 0u : 1u;
        }
        return (k < -0x3F00) ? 2u : 3u;
    }
    if (k < 0x3F86) {
        return (k < 0x3F00) ? 4u : 5u;
    }
    return (k < 0x3FE0) ? 6u : 7u;
}

static inline void tq3_pack_row_w(
    uint32_t l1_tiles_8,
    uint32_t l1_sigma,
    uint32_t src_r,
    uint8_t* dst_rec
) {
    uint16_t sc = reinterpret_cast<const uint16_t*>(l1_sigma)[tile_elem_off_w(src_r, 0u)];
    dst_rec[0] = static_cast<uint8_t>(sc & 0xFFu);
    dst_rec[1] = static_cast<uint8_t>(sc >> 8);
    dst_rec[2] = 0u;
    dst_rec[3] = 0u;
    uint8_t* out = dst_rec + 4u;
    uint32_t f_lo = (src_r >> 4) << 1;
    uint32_t fr = src_r & 15u;
    for (uint32_t d = 0u; d < 8u; ++d) {
        const uint16_t* tile = reinterpret_cast<const uint16_t*>(l1_tiles_8 + (d << 11));
        for (uint32_t half = 0u; half < 2u; ++half) {
            const uint16_t* rp = tile + ((f_lo + half) << 8) + (fr << 4);
            for (uint32_t g = 0u; g < 2u; ++g) {
                const uint16_t* gp = rp + (g << 3);
                uint32_t v = quant_tq3_bf16_w(gp[0])
                    | (quant_tq3_bf16_w(gp[1]) << 3)
                    | (quant_tq3_bf16_w(gp[2]) << 6)
                    | (quant_tq3_bf16_w(gp[3]) << 9)
                    | (quant_tq3_bf16_w(gp[4]) << 12)
                    | (quant_tq3_bf16_w(gp[5]) << 15)
                    | (quant_tq3_bf16_w(gp[6]) << 18)
                    | (quant_tq3_bf16_w(gp[7]) << 21);
                out[0] = static_cast<uint8_t>(v & 0xFFu);
                out[1] = static_cast<uint8_t>((v >> 8) & 0xFFu);
                out[2] = static_cast<uint8_t>((v >> 16) & 0xFFu);
                out += 3u;
            }
        }
    }
}

static inline uint64_t paged_kv_noc_addr_tile_w(
    const uint32_t* kvpt,
    uint32_t is_v,
    uint32_t kh,
    uint32_t abs_blk,
    uint32_t d,
    uint32_t tile_bytes
) {
    uint32_t slab_id = abs_blk >> 7;
    uint32_t local_blk = abs_blk & 127u;
    uint32_t slab_addr = kvpt[(slab_id << 1) + is_v];
    uint32_t off = ((kh << 7) + local_blk) * tile_bytes;
    return get_noc_addr_from_bank_id<true>(d, slab_addr + off);
}

static inline uint64_t paged_kv_noc_addr_tq3_w(
    const uint32_t* kvpt,
    uint32_t is_v,
    uint32_t kh,
    uint32_t abs_blk
) {
    uint32_t slab_id = abs_blk >> 7;
    uint32_t local_blk = abs_blk & 127u;
    uint32_t slab_addr = kvpt[(slab_id << 1) + is_v];
    uint32_t page_id = (kh << 7) + local_blk;
    uint32_t bank_id = page_id & 7u;
    uint32_t off = (page_id >> 3) * BH_TQ3_BLK_BYTES;
    return get_noc_addr_from_bank_id<true>(bank_id, slab_addr + off);
}

template <uint32_t KV_MODE>
static inline void write_kv_block_paged_w(
    const uint32_t* kvpt,
    uint32_t is_v,
    uint32_t kh,
    uint32_t abs0,
    uint32_t rows,
    uint32_t max_ctx,
    uint32_t l1_src,
    uint32_t l1_tmp
) {
    if (rows == 0u) {
        return;
    }
    if constexpr (KV_MODE == 3u) {
        if ((abs0 & 31u) == 0u) {
            uint32_t slot0 = (max_ctx > 0u) ? (abs0 % max_ctx) : abs0;
            uint32_t dst_blk = slot0 >> 5;
            noc_async_write(l1_src, paged_kv_noc_addr_tq3_w(kvpt, is_v, kh, dst_blk), BH_TQ3_BLK_BYTES);
            noc_async_write_barrier();
            return;
        }
        uint32_t open_blk = 0xFFFFFFFFu;
        for (uint32_t r = 0u; r < rows; ++r) {
            uint32_t abs_s = abs0 + r;
            uint32_t slot = (max_ctx > 0u) ? (abs_s % max_ctx) : abs_s;
            uint32_t dst_blk = slot >> 5;
            uint32_t dst_r = slot & 31u;
            if (dst_blk != open_blk) {
                if (open_blk != 0xFFFFFFFFu) {
                    bh_l1_store_fence_w(l1_tmp + BH_TQ3_BLK_BYTES - 4u);
                    noc_async_write(l1_tmp, paged_kv_noc_addr_tq3_w(kvpt, is_v, kh, open_blk), BH_TQ3_BLK_BYTES);
                    noc_async_write_barrier();
                }
                open_blk = dst_blk;
                if (dst_r == 0u) {
                    zero_bytes_u32_w(l1_tmp, BH_TQ3_BLK_BYTES);
                } else {
                    noc_async_read(paged_kv_noc_addr_tq3_w(kvpt, is_v, kh, dst_blk), l1_tmp, BH_TQ3_BLK_BYTES);
                    noc_async_read_barrier();
                    invalidate_l1_cache();
                }
            }
            copy_bytes_u32_w(l1_src + r * 100u, l1_tmp + dst_r * 100u, 100u);
        }
        if (open_blk != 0xFFFFFFFFu) {
            bh_l1_store_fence_w(l1_tmp + BH_TQ3_BLK_BYTES - 4u);
            noc_async_write(l1_tmp, paged_kv_noc_addr_tq3_w(kvpt, is_v, kh, open_blk), BH_TQ3_BLK_BYTES);
            noc_async_write_barrier();
        }
    } else {
        constexpr uint32_t tbytes = (KV_MODE == 4u) ? BH_TILE_BFP4 : BH_TILE_BF16;
        if ((abs0 & 31u) == 0u) {
            uint32_t slot0 = (max_ctx > 0u) ? (abs0 % max_ctx) : abs0;
            uint32_t dst_blk = slot0 >> 5;
            for (uint32_t d = 0u; d < 8u; ++d) {
                noc_async_write(l1_src + d * tbytes, paged_kv_noc_addr_tile_w(kvpt, is_v, kh, dst_blk, d, tbytes), tbytes);
            }
            noc_async_write_barrier();
            return;
        }
        uint32_t open_blk = 0xFFFFFFFFu;
        for (uint32_t r = 0u; r < rows; ++r) {
            uint32_t abs_s = abs0 + r;
            uint32_t slot = (max_ctx > 0u) ? (abs_s % max_ctx) : abs_s;
            uint32_t dst_blk = slot >> 5;
            uint32_t dst_r = slot & 31u;
            if (dst_blk != open_blk) {
                if (open_blk != 0xFFFFFFFFu) {
                    bh_l1_store_fence_w(l1_tmp + 8u * tbytes - 4u);
                    for (uint32_t d = 0u; d < 8u; ++d) {
                        noc_async_write(l1_tmp + d * tbytes, paged_kv_noc_addr_tile_w(kvpt, is_v, kh, open_blk, d, tbytes), tbytes);
                    }
                    noc_async_write_barrier();
                }
                open_blk = dst_blk;
                if (dst_r == 0u) {
                    zero_bytes_u32_w(l1_tmp, 8u * tbytes);
                } else {
                    for (uint32_t d = 0u; d < 8u; ++d) {
                        noc_async_read(paged_kv_noc_addr_tile_w(kvpt, is_v, kh, dst_blk, d, tbytes), l1_tmp + d * tbytes, tbytes);
                    }
                    noc_async_read_barrier();
                    invalidate_l1_cache();
                }
            }
            for (uint32_t d = 0u; d < 8u; ++d) {
                if constexpr (KV_MODE == 4u) {
                    copy_bfp4_row_w(
                        reinterpret_cast<const uint8_t*>(l1_src + d * tbytes),
                        r,
                        reinterpret_cast<uint8_t*>(l1_tmp + d * tbytes),
                        dst_r);
                } else {
                    copy_tile_row_w(
                        reinterpret_cast<const uint16_t*>(l1_src + d * tbytes),
                        r,
                        reinterpret_cast<uint16_t*>(l1_tmp + d * tbytes),
                        dst_r);
                }
            }
        }
        if (open_blk != 0xFFFFFFFFu) {
            bh_l1_store_fence_w(l1_tmp + 8u * tbytes - 4u);
            for (uint32_t d = 0u; d < 8u; ++d) {
                noc_async_write(l1_tmp + d * tbytes, paged_kv_noc_addr_tile_w(kvpt, is_v, kh, open_blk, d, tbytes), tbytes);
            }
            noc_async_write_barrier();
        }
    }
}

template <uint32_t COND, uint32_t IDX>
static constexpr uint32_t opt_gqa_w_ct_arg() {
    if constexpr (COND != 0u) {
        return get_compile_time_arg_val((COND - COND) + IDX);
    } else {
        return 0u;
    }
}

template <uint32_t MODE, uint32_t KV_MODE>
static inline void run_gqa_writer() {
    if constexpr (MODE == 0u) {
        constexpr auto s_out_args = TensorAccessorArgs<(MODE - 0u) + 1u>();
        uint32_t out_addr = get_arg_val<uint32_t>(0);
        uint32_t h = get_arg_val<uint32_t>(1);
        uint32_t mt_rt = get_arg_val<uint32_t>(2);

        const auto s_out = TensorAccessor(s_out_args, out_addr);
        constexpr tt::CBIndex cb_out = tt::CBIndex::c_16;
        const uint32_t out_tb = get_tile_size(cb_out);

        for (uint32_t tm = 0u; tm < mt_rt; ++tm) {
            uint32_t out_base = tm * 128u + h * 8u;
            cb_wait_front(cb_out, 8);
            uint32_t l_out = get_read_ptr(cb_out);
            for (uint32_t d = 0u; d < 8u; ++d) {
                noc_async_write_page(out_base + d, s_out, l_out + d * out_tb);
            }
            noc_async_writes_flushed();
            cb_pop_front(cb_out, 8);
        }
        noc_async_write_barrier();
    } else if constexpr (MODE == 2u) {
        constexpr auto s_ctrl_args = TensorAccessorArgs<(MODE - 2u) + 2u>();
        constexpr auto s_vr_args = TensorAccessorArgs<s_ctrl_args.next_compile_time_args_offset()>();
        constexpr auto s_krope_args = TensorAccessorArgs<s_vr_args.next_compile_time_args_offset()>();
        constexpr auto s_vrot_args = TensorAccessorArgs<s_krope_args.next_compile_time_args_offset()>();
        constexpr auto s_kvpt_args = TensorAccessorArgs<s_vrot_args.next_compile_time_args_offset()>();

        uint32_t ctrl_addr = get_arg_val<uint32_t>(0);
        uint32_t vr_addr = get_arg_val<uint32_t>(1);
        uint32_t krope_addr = get_arg_val<uint32_t>(2);
        uint32_t vrot_addr = get_arg_val<uint32_t>(3);
        uint32_t kvpt_addr = get_arg_val<uint32_t>(4);
        uint32_t kh = get_arg_val<uint32_t>(5);
        uint32_t max_ctx = get_arg_val<uint32_t>(6);
        uint32_t tm_start = get_arg_val<uint32_t>(7);
        uint32_t tm_cnt = get_arg_val<uint32_t>(8);
        uint32_t mt_rt = get_arg_val<uint32_t>(9);
        uint32_t gqa_li = get_arg_val<uint32_t>(10);

        const auto s_ctrl = TensorAccessor(s_ctrl_args, ctrl_addr);
        const auto s_vr = TensorAccessor(s_vr_args, vr_addr);
        const auto s_krope = TensorAccessor(s_krope_args, krope_addr);
        const auto s_vrot = TensorAccessor(s_vrot_args, vrot_addr);
        const auto s_kvpt = TensorAccessor(s_kvpt_args, kvpt_addr);

        constexpr tt::CBIndex cb_ctrl_w = tt::CBIndex::c_11;
        constexpr tt::CBIndex cb_v_tmp = tt::CBIndex::c_13;
        constexpr tt::CBIndex cb_kvpt_w = tt::CBIndex::c_14;
        constexpr tt::CBIndex cb_k_out = tt::CBIndex::c_16;
        constexpr tt::CBIndex cb_v_out = tt::CBIndex::c_17;
        constexpr tt::CBIndex cb_sc_out = tt::CBIndex::c_18;

        uint32_t l1_ctrl = get_write_ptr(cb_ctrl_w);
        uint32_t l1_kvpt = get_write_ptr(cb_kvpt_w);
        noc_async_read(s_ctrl.get_noc_addr(0u), l1_ctrl, 64u);
        noc_async_read_page(gqa_li, s_kvpt, l1_kvpt);
        noc_async_read_barrier();
        invalidate_l1_cache();
        const BhCtrlHeaderWr* hdr = reinterpret_cast<const BhCtrlHeaderWr*>(l1_ctrl);
        const uint32_t* kvpt = reinterpret_cast<const uint32_t*>(l1_kvpt);
        uint32_t m_tokens = hdr->m_tokens;
        uint32_t kv_len = hdr->kv_len;
        if (m_tokens > (mt_rt << 5)) {
            m_tokens = mt_rt << 5;
        }
        uint32_t l1_tmp = get_write_ptr(cb_v_tmp);

        uint32_t tm_end = tm_start + tm_cnt;
        for (uint32_t tm = tm_start; tm < tm_end; ++tm) {
            uint32_t base_t = tm << 5;
            uint32_t rows = (m_tokens > base_t) ? (m_tokens - base_t) : 0u;
            if (rows > 32u) {
                rows = 32u;
            }
            uint32_t kv_in_base = tm * 16u + kh * 8u;
            if constexpr (KV_MODE == 0u) {
                for (uint32_t d = 0u; d < 8u; ++d) {
                    noc_async_read_page(kv_in_base + d, s_vr, l1_tmp + (d << 11));
                }
                cb_wait_front(cb_k_out, 8);
                noc_async_read_barrier();
                uint32_t l_k = get_read_ptr(cb_k_out);
                for (uint32_t d = 0u; d < 8u; ++d) {
                    noc_async_write_page(kv_in_base + d, s_krope, l_k + (d << 11));
                }
                noc_async_writes_flushed();
                write_kv_block_paged_w<0u>(kvpt, 0u, kh, kv_len + base_t, rows, max_ctx, l_k, l1_tmp + 16384u);
                write_kv_block_paged_w<0u>(kvpt, 1u, kh, kv_len + base_t, rows, max_ctx, l1_tmp, l1_tmp + 16384u);
                cb_pop_front(cb_k_out, 8);
            } else if constexpr (KV_MODE == 4u) {
                cb_wait_front(cb_k_out, 8);
                invalidate_l1_cache();
                uint32_t l_k = get_read_ptr(cb_k_out);
                for (uint32_t d = 0u; d < 8u; ++d) {
                    canonicalize_bfp4_tile_w(l_k + d * BH_TILE_BFP4);
                }
                bh_l1_store_fence_w(l_k + 8u * BH_TILE_BFP4 - 4u);
                for (uint32_t d = 0u; d < 8u; ++d) {
                    noc_async_write_page(kv_in_base + d, s_krope, l_k + d * BH_TILE_BFP4);
                }
                write_kv_block_paged_w<4u>(kvpt, 0u, kh, kv_len + base_t, rows, max_ctx, l_k, l1_tmp);
                cb_pop_front(cb_k_out, 8);

                cb_wait_front(cb_v_out, 8);
                invalidate_l1_cache();
                uint32_t l_v = get_read_ptr(cb_v_out);
                for (uint32_t d = 0u; d < 8u; ++d) {
                    canonicalize_bfp4_tile_w(l_v + d * BH_TILE_BFP4);
                }
                bh_l1_store_fence_w(l_v + 8u * BH_TILE_BFP4 - 4u);
                for (uint32_t d = 0u; d < 8u; ++d) {
                    noc_async_write_page(kv_in_base + d, s_vrot, l_v + d * BH_TILE_BFP4);
                }
                write_kv_block_paged_w<4u>(kvpt, 1u, kh, kv_len + base_t, rows, max_ctx, l_v, l1_tmp);
                cb_pop_front(cb_v_out, 8);
            } else {
                uint32_t tq3_pg = tm * 2u + kh;
                cb_wait_front(cb_k_out, 8);
                cb_wait_front(cb_sc_out, 1);
                invalidate_l1_cache();
                uint32_t l_k = get_read_ptr(cb_k_out);
                uint32_t l_sk = get_read_ptr(cb_sc_out);
                zero_bytes_u32_w(l1_tmp, BH_TQ3_BLK_BYTES);
                for (uint32_t r = 0u; r < rows; ++r) {
                    tq3_pack_row_w(l_k, l_sk, r, reinterpret_cast<uint8_t*>(l1_tmp + r * 100u));
                }
                bh_l1_store_fence_w(l1_tmp + BH_TQ3_BLK_BYTES - 4u);
                noc_async_write_page(tq3_pg, s_krope, l1_tmp);
                write_kv_block_paged_w<3u>(kvpt, 0u, kh, kv_len + base_t, rows, max_ctx, l1_tmp, l1_tmp + BH_TQ3_BLK_BYTES);
                cb_pop_front(cb_k_out, 8);
                cb_pop_front(cb_sc_out, 1);

                cb_wait_front(cb_v_out, 8);
                cb_wait_front(cb_sc_out, 1);
                invalidate_l1_cache();
                uint32_t l_v = get_read_ptr(cb_v_out);
                uint32_t l_sv = get_read_ptr(cb_sc_out);
                zero_bytes_u32_w(l1_tmp, BH_TQ3_BLK_BYTES);
                for (uint32_t r = 0u; r < rows; ++r) {
                    tq3_pack_row_w(l_v, l_sv, r, reinterpret_cast<uint8_t*>(l1_tmp + r * 100u));
                }
                bh_l1_store_fence_w(l1_tmp + BH_TQ3_BLK_BYTES - 4u);
                noc_async_write_page(tq3_pg, s_vrot, l1_tmp);
                write_kv_block_paged_w<3u>(kvpt, 1u, kh, kv_len + base_t, rows, max_ctx, l1_tmp, l1_tmp + BH_TQ3_BLK_BYTES);
                cb_pop_front(cb_v_out, 8);
                cb_pop_front(cb_sc_out, 1);
            }
        }
        noc_async_write_barrier();
    } else if constexpr (MODE == 3u) {
        constexpr auto s_out_args = TensorAccessorArgs<(MODE - 3u) + 1u>();
        uint32_t out_addr = get_arg_val<uint32_t>(0);
        uint32_t h = get_arg_val<uint32_t>(1);
        uint32_t grp_id = get_arg_val<uint32_t>(2);
        uint32_t n_grp = get_arg_val<uint32_t>(3);
        uint32_t mt_rt = get_arg_val<uint32_t>(4);

        const auto s_out = TensorAccessor(s_out_args, out_addr);
        constexpr tt::CBIndex cb_out = tt::CBIndex::c_16;
        const uint32_t out_tb = get_tile_size(cb_out);

        for (uint32_t row = 0u; row * n_grp < mt_rt; ++row) {
            uint32_t tm = ((row & 1u) == 0u) ? (row * n_grp + grp_id) : (row * n_grp + (n_grp - 1u - grp_id));
            if (tm >= mt_rt) {
                continue;
            }
            uint32_t out_base = tm * 128u + h * 8u;
            cb_wait_front(cb_out, 8);
            uint32_t l_out = get_read_ptr(cb_out);
            for (uint32_t d = 0u; d < 8u; ++d) {
                noc_async_write_page(out_base + d, s_out, l_out + d * out_tb);
            }
            noc_async_writes_flushed();
            cb_pop_front(cb_out, 8);
        }
        noc_async_write_barrier();
    } else if constexpr (MODE == 4u) {
        constexpr auto s_part_args = TensorAccessorArgs<(MODE - 4u) + 1u>();
        uint32_t part_addr = get_arg_val<uint32_t>(0);
        uint32_t h = get_arg_val<uint32_t>(1);
        uint32_t split_id = get_arg_val<uint32_t>(2);
        uint32_t n_splits = get_arg_val<uint32_t>(3);

        const auto s_part = TensorAccessor(s_part_args, part_addr);
        constexpr tt::CBIndex cb_out = tt::CBIndex::c_16;

        uint32_t pbase = (h * n_splits + split_id) * 10u;
        cb_wait_front(cb_out, 10);
        uint32_t l_out = get_read_ptr(cb_out);
        for (uint32_t j = 0u; j < 10u; ++j) {
            noc_async_write_page(pbase + j, s_part, l_out + (j << 11));
        }
        noc_async_write_barrier();
        cb_pop_front(cb_out, 10);
    }
}

void kernel_main() {
    constexpr uint32_t mode = get_compile_time_arg_val(0);
    constexpr uint32_t kv_mode = opt_gqa_w_ct_arg<(mode == 2u ? 1u : 0u), 1u>();
    run_gqa_writer<mode, kv_mode>();
}
