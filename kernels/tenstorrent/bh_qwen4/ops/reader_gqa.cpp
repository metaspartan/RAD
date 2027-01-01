#include <cstdint>
#include "api/dataflow/dataflow_api.h"
#include "../bh_qwen4_layout.hpp"

struct BhCtrlHeaderLocal {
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

static_assert(sizeof(BhCtrlHeaderLocal) == 33344u, "ctrl size mismatch");

static constexpr uint16_t TQ3_CENTROID_BF16[8] = {
    0xC00Au, 0xBFACu, 0xBF42u, 0xBE7Bu, 0x3E7Bu, 0x3F42u, 0x3FACu, 0x400Au
};

static inline uint32_t tile_elem_off(uint32_t r, uint32_t c) {
    uint32_t face = ((r >> 4) << 1) | (c >> 4);
    return (face << 8) + ((r & 15u) << 4) + (c & 15u);
}

static inline void bh_l1_store_fence(uint32_t last_word_addr) {
    const uint32_t v = *reinterpret_cast<const volatile uint32_t*>(last_word_addr);
    asm volatile("addi zero, %0, 0" :: "r"(v) : "memory");
}

static inline void bh_sem_set0(volatile tt_l1_ptr uint32_t* p) {
    noc_semaphore_set(p, 0u);
    const uint32_t f = *p;
    asm volatile("addi zero, %0, 0" :: "r"(f) : "memory");
}

static __attribute__((noinline)) void gqa_mcast_recv(
    volatile tt_l1_ptr uint32_t* recv_sem_ptr,
    uint64_t sender_sem_noc
) {
    bh_sem_set0(recv_sem_ptr);
    noc_semaphore_inc(sender_sem_noc, 1u);
    noc_async_atomic_barrier();
    noc_semaphore_wait(recv_sem_ptr, 1u);
}

FORCE_INLINE void bh_mcast_write(uint32_t src, uint64_t dst, uint32_t bytes, uint32_t dests) {
    ncrisc_noc_fast_write_any_len<noc_mode>(
        noc_index, write_cmd_buf, src, dst, bytes,
        NOC_MULTICAST_WRITE_VC, true, false, dests, false
    );
}

FORCE_INLINE void bh_mcast_flag(uint32_t src, uint64_t dst, uint32_t dests) {
    ncrisc_noc_fast_write_any_len<noc_mode>(
        noc_index, write_reg_cmd_buf, src, dst, 4u,
        NOC_MULTICAST_WRITE_VC, true, false, dests, false
    );
}

static __attribute__((noinline)) void gqa_mcast_send(
    uint32_t l1_src,
    uint32_t n_bytes,
    uint32_t mx0,
    uint32_t my0,
    uint32_t mx1,
    uint32_t my1,
    uint32_t n_dests,
    volatile tt_l1_ptr uint32_t* sender_sem_ptr,
    uint32_t valid_sem_addr,
    uint64_t recv_sem_mcast
) {
    if (n_dests == 0u) {
        return;
    }
    noc_semaphore_wait(sender_sem_ptr, n_dests);
    bh_sem_set0(sender_sem_ptr);
    uint32_t off = 0u;
    while (off < n_bytes) {
        uint32_t chk = n_bytes - off;
        if (chk > 32768u) {
            chk = 32768u;
        }
        bh_mcast_write(l1_src + off, get_noc_multicast_addr(mx0, my0, mx1, my1, l1_src + off), chk, n_dests);
        off += chk;
    }
    noc_async_write_barrier();
    bh_mcast_flag(valid_sem_addr, recv_sem_mcast, n_dests);
    noc_async_writes_flushed();
}

static __attribute__((noinline)) void fill_tile_bf16(uint32_t l1_addr, uint16_t val) {
    uint32_t v32 = (static_cast<uint32_t>(val) << 16) | val;
    uint32_t* p = reinterpret_cast<uint32_t*>(l1_addr);
    for (uint32_t i = 0; i < 512u; ++i) {
        p[i] = v32;
    }
    bh_l1_store_fence(l1_addr + 2044u);
}

static inline void zero_tile(uint32_t l1_addr) {
    uint32_t* p = reinterpret_cast<uint32_t*>(l1_addr);
    for (uint32_t i = 0; i < 512u; ++i) {
        p[i] = 0u;
    }
}

static inline void zero_bytes_u32(uint32_t l1_addr, uint32_t n_bytes) {
    uint32_t* p = reinterpret_cast<uint32_t*>(l1_addr);
    uint32_t n = n_bytes >> 2;
    for (uint32_t i = 0u; i < n; ++i) {
        p[i] = 0u;
    }
}

static __attribute__((noinline)) void copy_tile_row(const uint16_t* src, uint32_t src_r, uint16_t* dst, uint32_t dst_r) {
    uint32_t sf = (src_r >> 4) << 1;
    uint32_t df = (dst_r >> 4) << 1;
    uint32_t sr = src_r & 15u;
    uint32_t dr = dst_r & 15u;
    const uint32_t* s0 = reinterpret_cast<const uint32_t*>(src + (sf << 8) + (sr << 4));
    const uint32_t* s1 = reinterpret_cast<const uint32_t*>(src + ((sf + 1u) << 8) + (sr << 4));
    uint32_t* d0 = reinterpret_cast<uint32_t*>(dst + (df << 8) + (dr << 4));
    uint32_t* d1 = reinterpret_cast<uint32_t*>(dst + ((df + 1u) << 8) + (dr << 4));
    for (uint32_t c = 0; c < 8u; ++c) {
        d0[c] = s0[c];
        d1[c] = s1[c];
    }
}

static inline void zero_tile_row(uint16_t* dst, uint32_t dst_r) {
    uint32_t df = (dst_r >> 4) << 1;
    uint32_t dr = dst_r & 15u;
    uint32_t* d0 = reinterpret_cast<uint32_t*>(dst + (df << 8) + (dr << 4));
    uint32_t* d1 = reinterpret_cast<uint32_t*>(dst + ((df + 1u) << 8) + (dr << 4));
    for (uint32_t c = 0u; c < 8u; ++c) {
        d0[c] = 0u;
        d1[c] = 0u;
    }
}

static inline void zero_tile_rows_from(uint32_t tile_addr, uint32_t start_row) {
    if (start_row >= 32u) {
        return;
    }
    uint32_t* base = reinterpret_cast<uint32_t*>(tile_addr);
    if (start_row <= 16u) {
        uint32_t n = (16u - start_row) << 3;
        uint32_t off = start_row << 3;
        uint32_t* d0 = base + off;
        uint32_t* d1 = base + 128u + off;
        for (uint32_t i = 0u; i < n; ++i) {
            d0[i] = 0u;
            d1[i] = 0u;
        }
        for (uint32_t i = 256u; i < 512u; ++i) {
            base[i] = 0u;
        }
    } else {
        uint32_t r0 = start_row - 16u;
        uint32_t n = (16u - r0) << 3;
        uint32_t off = r0 << 3;
        uint32_t* d2 = base + 256u + off;
        uint32_t* d3 = base + 384u + off;
        for (uint32_t i = 0u; i < n; ++i) {
            d2[i] = 0u;
            d3[i] = 0u;
        }
    }
}

static __attribute__((noinline)) void copy_bfp4_row(const uint8_t* src, uint32_t src_r, uint8_t* dst, uint32_t dst_r) {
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

static inline void zero_bfp4_row(uint8_t* dst, uint32_t dst_r) {
    uint32_t df0 = (dst_r >> 4) << 1;
    uint32_t dr = dst_r & 15u;
    dst[(df0 << 4) + dr] = 0u;
    dst[((df0 + 1u) << 4) + dr] = 0u;
    uint32_t* d0 = reinterpret_cast<uint32_t*>(dst + 64u + (df0 << 7) + (dr << 3));
    uint32_t* d1 = reinterpret_cast<uint32_t*>(dst + 64u + ((df0 + 1u) << 7) + (dr << 3));
    d0[0] = 0u;
    d0[1] = 0u;
    d1[0] = 0u;
    d1[1] = 0u;
}

static __attribute__((noinline)) void canonicalize_bfp4_tile(uint32_t l1_addr) {
    uint32_t* p = reinterpret_cast<uint32_t*>(l1_addr + 64u);
    for (uint32_t i = 0u; i < 128u; ++i) {
        uint32_t w = p[i];
        uint32_t m = (w & 0x88888888u) & ~(((w & 0x77777777u) + 0x77777777u) & 0x88888888u);
        p[i] = w & ~m;
    }
}

static inline void copy_bytes_u32(uint32_t src_addr, uint32_t dst_addr, uint32_t n_bytes) {
    const uint32_t* s = reinterpret_cast<const uint32_t*>(src_addr);
    uint32_t* d = reinterpret_cast<uint32_t*>(dst_addr);
    uint32_t n = n_bytes >> 2;
    for (uint32_t i = 0u; i < n; ++i) {
        d[i] = s[i];
    }
}

static inline uint32_t quant_tq3_bf16(uint16_t u) {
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

static __attribute__((noinline)) void tq3_pack_row(
    uint32_t l1_tiles_8,
    uint32_t l1_sigma,
    uint32_t src_r,
    uint8_t* dst_rec
) {
    uint16_t sc = reinterpret_cast<const uint16_t*>(l1_sigma)[tile_elem_off(src_r, 0u)];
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
                uint32_t v = quant_tq3_bf16(gp[0])
                    | (quant_tq3_bf16(gp[1]) << 3)
                    | (quant_tq3_bf16(gp[2]) << 6)
                    | (quant_tq3_bf16(gp[3]) << 9)
                    | (quant_tq3_bf16(gp[4]) << 12)
                    | (quant_tq3_bf16(gp[5]) << 15)
                    | (quant_tq3_bf16(gp[6]) << 18)
                    | (quant_tq3_bf16(gp[7]) << 21);
                out[0] = static_cast<uint8_t>(v & 0xFFu);
                out[1] = static_cast<uint8_t>((v >> 8) & 0xFFu);
                out[2] = static_cast<uint8_t>((v >> 16) & 0xFFu);
                out += 3u;
            }
        }
    }
}

static __attribute__((noinline)) void tq3_unpack_block(
    uint32_t l1_raw_3200,
    uint32_t l1_tiles_8,
    uint32_t l1_scale_row
) {
    zero_tile(l1_scale_row);
    uint16_t* scp = reinterpret_cast<uint16_t*>(l1_scale_row);
    const uint8_t* base = reinterpret_cast<const uint8_t*>(l1_raw_3200);
    for (uint32_t r = 0u; r < 32u; ++r) {
        const uint8_t* rec = base + r * 100u;
        uint16_t sc = static_cast<uint16_t>(rec[0]) | (static_cast<uint16_t>(rec[1]) << 8);
        scp[tile_elem_off(0u, r)] = sc;
        scp[tile_elem_off(16u, r)] = sc;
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
                    uint32_t c0 = TQ3_CENTROID_BF16[v & 7u];
                    uint32_t c1 = TQ3_CENTROID_BF16[(v >> 3) & 7u];
                    uint32_t c2 = TQ3_CENTROID_BF16[(v >> 6) & 7u];
                    uint32_t c3 = TQ3_CENTROID_BF16[(v >> 9) & 7u];
                    uint32_t c4 = TQ3_CENTROID_BF16[(v >> 12) & 7u];
                    uint32_t c5 = TQ3_CENTROID_BF16[(v >> 15) & 7u];
                    uint32_t c6 = TQ3_CENTROID_BF16[(v >> 18) & 7u];
                    uint32_t c7 = TQ3_CENTROID_BF16[(v >> 21) & 7u];
                    uint32_t* gp = dp + (g << 2);
                    gp[0] = c0 | (c1 << 16);
                    gp[1] = c2 | (c3 << 16);
                    gp[2] = c4 | (c5 << 16);
                    gp[3] = c6 | (c7 << 16);
                }
            }
        }
    }
    bh_l1_store_fence(l1_tiles_8 + 16380u);
    bh_l1_store_fence(l1_scale_row + 2044u);
}

static inline uint64_t paged_kv_noc_addr_tile(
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

static inline uint64_t paged_kv_noc_addr_tq3(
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

template <typename RopeAccessor>
static __attribute__((noinline)) void fill_rope_tiles_factored(
    const BhCtrlHeaderLocal* hdr,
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
                fill_tile_bf16(l1_cos_hi, 0x3F80u);
                zero_tile(l1_sin_hi);
                bh_l1_store_fence(l1_sin_hi + 2044u);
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
                copy_tile_row(chi_src, pr_hi, chi_dst, r);
                copy_tile_row(shi_src, pr_hi, shi_dst, r);
            }
            bh_l1_store_fence(l1_sin_hi + 2044u);
            return;
        }
    }
    fill_tile_bf16(l1_cos_lo, 0x3F80u);
    zero_tile(l1_sin_lo);
    fill_tile_bf16(l1_cos_hi, 0x3F80u);
    zero_tile(l1_sin_hi);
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
        bool need_b = false;
        if (pt_lo != cached_pt_lo) {
            cached_pt_lo = pt_lo;
            noc_async_read_page(pt_lo * 2u, s_rope, l_rcos_lo);
            noc_async_read_page(pt_lo * 2u + 1u, s_rope, l_rsin_lo);
            need_b = true;
        }
        if (pos_hi != 0u) {
            uint32_t pt_hi = pos_hi >> 5;
            if (pt_hi != cached_pt_hi) {
                cached_pt_hi = pt_hi;
                noc_async_read_page(64u + pt_hi * 2u, s_rope, l_rcos_hi);
                noc_async_read_page(64u + pt_hi * 2u + 1u, s_rope, l_rsin_hi);
                need_b = true;
            }
        }
        if (need_b) {
            noc_async_read_barrier();
            invalidate_l1_cache();
        }
        copy_tile_row(reinterpret_cast<const uint16_t*>(l_rcos_lo), pr_lo, reinterpret_cast<uint16_t*>(l1_cos_lo), r);
        copy_tile_row(reinterpret_cast<const uint16_t*>(l_rsin_lo), pr_lo, reinterpret_cast<uint16_t*>(l1_sin_lo), r);
        if (pos_hi != 0u) {
            uint32_t pr_hi = pos_hi & 31u;
            copy_tile_row(reinterpret_cast<const uint16_t*>(l_rcos_hi), pr_hi, reinterpret_cast<uint16_t*>(l1_cos_hi), r);
            copy_tile_row(reinterpret_cast<const uint16_t*>(l_rsin_hi), pr_hi, reinterpret_cast<uint16_t*>(l1_sin_hi), r);
        }
    }
    bh_l1_store_fence(l1_sin_hi + 2044u);
}

static __attribute__((noinline)) void fill_partial_mask(uint16_t* dst, uint32_t valid_cols) {
    uint32_t rlo[8];
    uint32_t rhi[8];
    for (uint32_t g = 0u; g < 8u; ++g) {
        uint32_t c0 = g << 1;
        uint32_t v0 = (c0 < valid_cols) ? 0x0000u : 0xC61Cu;
        uint32_t v1 = (c0 + 1u < valid_cols) ? 0x0000u : 0xC61Cu;
        rlo[g] = v0 | (v1 << 16);
        uint32_t c2 = 16u + c0;
        uint32_t w0 = (c2 < valid_cols) ? 0x0000u : 0xC61Cu;
        uint32_t w1 = (c2 + 1u < valid_cols) ? 0x0000u : 0xC61Cu;
        rhi[g] = w0 | (w1 << 16);
    }
    uint32_t* p = reinterpret_cast<uint32_t*>(dst);
    for (uint32_t r = 0u; r < 16u; ++r) {
        uint32_t off = r << 3;
        for (uint32_t g = 0u; g < 8u; ++g) {
            p[off + g] = rlo[g];
            p[128u + off + g] = rhi[g];
            p[256u + off + g] = rlo[g];
            p[384u + off + g] = rhi[g];
        }
    }
    bh_l1_store_fence(reinterpret_cast<uint32_t>(dst) + 2044u);
}

static __attribute__((noinline)) void fill_diag_mask(
    uint16_t* dst,
    uint32_t rows_in_tm,
    uint32_t is_tree,
    const BhCtrlHeaderLocal* hdr
) {
    uint32_t* p = reinterpret_cast<uint32_t*>(dst);
    for (uint32_t i = 0u; i < 512u; ++i) {
        p[i] = 0xC61CC61Cu;
    }
    for (uint32_t r = 0u; r < 32u; ++r) {
        if (r >= rows_in_tm) {
            dst[tile_elem_off(r, 0u)] = 0x0000u;
            continue;
        }
        if (is_tree != 0u) {
            uint64_t anc = hdr->anc_mask[r];
            for (uint32_t c = 0u; c < rows_in_tm; ++c) {
                if (((anc >> c) & 1ULL) != 0ULL) {
                    dst[tile_elem_off(r, c)] = 0x0000u;
                }
            }
        } else {
            uint32_t lim = (r + 1u < rows_in_tm) ? (r + 1u) : rows_in_tm;
            for (uint32_t c = 0u; c < lim; ++c) {
                dst[tile_elem_off(r, c)] = 0x0000u;
            }
        }
    }
    bh_l1_store_fence(reinterpret_cast<uint32_t>(dst) + 2044u);
}

template <uint32_t KV_MODE>
static __attribute__((noinline)) void write_current_kv_to_paged(
    const uint32_t* kvpt,
    uint32_t is_v,
    uint32_t kh,
    uint32_t abs0,
    uint32_t krows,
    uint32_t max_ctx,
    uint32_t l1_src,
    uint32_t l1_tmp
) {
    if (krows == 0u) {
        return;
    }
    if constexpr (KV_MODE == 3u) {
        if ((abs0 & 31u) == 0u) {
            uint32_t slot0 = (max_ctx > 0u) ? (abs0 % max_ctx) : abs0;
            uint32_t dst_blk = slot0 >> 5;
            uint64_t dst_noc = paged_kv_noc_addr_tq3(kvpt, is_v, kh, dst_blk);
            noc_async_write(l1_src, dst_noc, BH_TQ3_BLK_BYTES);
            noc_async_write_barrier();
            return;
        }
        uint32_t open_blk = 0xFFFFFFFFu;
        for (uint32_t r = 0u; r < krows; ++r) {
            uint32_t abs_s = abs0 + r;
            uint32_t slot = (max_ctx > 0u) ? (abs_s % max_ctx) : abs_s;
            uint32_t dst_blk = slot >> 5;
            uint32_t dst_r = slot & 31u;
            if (dst_blk != open_blk) {
                if (open_blk != 0xFFFFFFFFu) {
                    bh_l1_store_fence(l1_tmp + BH_TQ3_BLK_BYTES - 4u);
                    noc_async_write(l1_tmp, paged_kv_noc_addr_tq3(kvpt, is_v, kh, open_blk), BH_TQ3_BLK_BYTES);
                    noc_async_write_barrier();
                }
                open_blk = dst_blk;
                if (dst_r == 0u) {
                    zero_bytes_u32(l1_tmp, BH_TQ3_BLK_BYTES);
                } else {
                    noc_async_read(paged_kv_noc_addr_tq3(kvpt, is_v, kh, dst_blk), l1_tmp, BH_TQ3_BLK_BYTES);
                    noc_async_read_barrier();
                    invalidate_l1_cache();
                }
            }
            copy_bytes_u32(l1_src + r * 100u, l1_tmp + dst_r * 100u, 100u);
        }
        if (open_blk != 0xFFFFFFFFu) {
            bh_l1_store_fence(l1_tmp + BH_TQ3_BLK_BYTES - 4u);
            noc_async_write(l1_tmp, paged_kv_noc_addr_tq3(kvpt, is_v, kh, open_blk), BH_TQ3_BLK_BYTES);
            noc_async_write_barrier();
        }
    } else {
        constexpr uint32_t tbytes = (KV_MODE == 4u) ? BH_TILE_BFP4 : BH_TILE_BF16;
        if ((abs0 & 31u) == 0u) {
            uint32_t slot0 = (max_ctx > 0u) ? (abs0 % max_ctx) : abs0;
            uint32_t dst_blk = slot0 >> 5;
            for (uint32_t d = 0u; d < 8u; ++d) {
                noc_async_write(l1_src + d * tbytes, paged_kv_noc_addr_tile(kvpt, is_v, kh, dst_blk, d, tbytes), tbytes);
            }
            noc_async_write_barrier();
            return;
        }
        uint32_t open_blk = 0xFFFFFFFFu;
        for (uint32_t r = 0u; r < krows; ++r) {
            uint32_t abs_s = abs0 + r;
            uint32_t slot = (max_ctx > 0u) ? (abs_s % max_ctx) : abs_s;
            uint32_t dst_blk = slot >> 5;
            uint32_t dst_r = slot & 31u;
            if (dst_blk != open_blk) {
                if (open_blk != 0xFFFFFFFFu) {
                    bh_l1_store_fence(l1_tmp + 8u * tbytes - 4u);
                    for (uint32_t d = 0u; d < 8u; ++d) {
                        noc_async_write(l1_tmp + d * tbytes, paged_kv_noc_addr_tile(kvpt, is_v, kh, open_blk, d, tbytes), tbytes);
                    }
                    noc_async_write_barrier();
                }
                open_blk = dst_blk;
                if (dst_r == 0u) {
                    zero_bytes_u32(l1_tmp, 8u * tbytes);
                } else {
                    for (uint32_t d = 0u; d < 8u; ++d) {
                        noc_async_read(paged_kv_noc_addr_tile(kvpt, is_v, kh, dst_blk, d, tbytes), l1_tmp + d * tbytes, tbytes);
                    }
                    noc_async_read_barrier();
                    invalidate_l1_cache();
                }
            }
            for (uint32_t d = 0u; d < 8u; ++d) {
                if constexpr (KV_MODE == 4u) {
                    copy_bfp4_row(
                        reinterpret_cast<const uint8_t*>(l1_src + d * tbytes),
                        r,
                        reinterpret_cast<uint8_t*>(l1_tmp + d * tbytes),
                        dst_r);
                } else {
                    copy_tile_row(
                        reinterpret_cast<const uint16_t*>(l1_src + d * tbytes),
                        r,
                        reinterpret_cast<uint16_t*>(l1_tmp + d * tbytes),
                        dst_r);
                }
            }
        }
        if (open_blk != 0xFFFFFFFFu) {
            bh_l1_store_fence(l1_tmp + 8u * tbytes - 4u);
            for (uint32_t d = 0u; d < 8u; ++d) {
                noc_async_write(l1_tmp + d * tbytes, paged_kv_noc_addr_tile(kvpt, is_v, kh, open_blk, d, tbytes), tbytes);
            }
            noc_async_write_barrier();
        }
    }
}

template <uint32_t COND, uint32_t IDX>
static constexpr uint32_t opt_gqa_ct_arg() {
    if constexpr (COND != 0u) {
        return get_compile_time_arg_val((COND - COND) + IDX);
    } else {
        return 0u;
    }
}

template <uint32_t MODE, uint32_t MCAST_ROLE, uint32_t KV_MODE, uint32_t IS_SPLIT0, uint32_t USE_QSA>
static inline void run_gqa_reader() {
    if constexpr (MODE == 0u || MODE == 4u) {
        constexpr uint32_t ct_off = (MODE == 4u) ? 4u : 3u;
        constexpr auto s_ctrl_args = TensorAccessorArgs<ct_off>();
        constexpr auto s_qf_args = TensorAccessorArgs<s_ctrl_args.next_compile_time_args_offset()>();
        constexpr auto s_kr_args = TensorAccessorArgs<s_qf_args.next_compile_time_args_offset()>();
        constexpr auto s_vr_args = TensorAccessorArgs<s_kr_args.next_compile_time_args_offset()>();
        constexpr auto s_qn_args = TensorAccessorArgs<s_vr_args.next_compile_time_args_offset()>();
        constexpr auto s_kn_args = TensorAccessorArgs<s_qn_args.next_compile_time_args_offset()>();
        constexpr auto s_rope_args = TensorAccessorArgs<s_kn_args.next_compile_time_args_offset()>();
        constexpr auto s_kvpt_args = TensorAccessorArgs<s_rope_args.next_compile_time_args_offset()>();
        constexpr auto s_fwht_args = TensorAccessorArgs<s_kvpt_args.next_compile_time_args_offset()>();
        constexpr auto s_sel_args = TensorAccessorArgs<(USE_QSA != 0u) ? s_fwht_args.next_compile_time_args_offset() : ct_off>();

        uint32_t ctrl_addr = get_arg_val<uint32_t>(0);
        uint32_t qf_addr = get_arg_val<uint32_t>(1);
        uint32_t kr_addr = get_arg_val<uint32_t>(2);
        uint32_t vr_addr = get_arg_val<uint32_t>(3);
        uint32_t qn_addr = get_arg_val<uint32_t>(4);
        uint32_t kn_addr = get_arg_val<uint32_t>(5);
        uint32_t rope_addr = get_arg_val<uint32_t>(6);
        uint32_t kvpt_addr = get_arg_val<uint32_t>(7);
        uint32_t fwht_addr = get_arg_val<uint32_t>(8);
        uint32_t h = get_arg_val<uint32_t>(9);
        uint32_t max_ctx = get_arg_val<uint32_t>(10);
        uint32_t mt_rt = get_arg_val<uint32_t>(11);
        uint32_t gqa_li = get_arg_val<uint32_t>(12);
        uint32_t sync_l1_addr = get_arg_val<uint32_t>(13);
        uint32_t mx0 = get_arg_val<uint32_t>(14);
        uint32_t my0 = get_arg_val<uint32_t>(15);
        uint32_t mx1 = get_arg_val<uint32_t>(16);
        uint32_t my1 = get_arg_val<uint32_t>(17);
        uint32_t n_dests = get_arg_val<uint32_t>(18);
        uint32_t sender_x = get_arg_val<uint32_t>(19);
        uint32_t sender_y = get_arg_val<uint32_t>(20);
        uint32_t sender_sem_id = get_arg_val<uint32_t>(21);
        uint32_t recv_sem_id = get_arg_val<uint32_t>(22);
        uint32_t valid_sem_id = get_arg_val<uint32_t>(23);
        uint32_t split_id = (MODE == 4u) ? get_arg_val<uint32_t>(24) : 0u;
        uint32_t n_splits = (MODE == 4u) ? get_arg_val<uint32_t>(25) : 1u;
        uint32_t sel_addr = 0u;
        if constexpr (USE_QSA != 0u) {
            sel_addr = get_arg_val<uint32_t>((MODE == 4u) ? 26u : 24u);
        }

        const auto s_ctrl = TensorAccessor(s_ctrl_args, ctrl_addr);
        const auto s_qf = TensorAccessor(s_qf_args, qf_addr);
        const auto s_kr = TensorAccessor(s_kr_args, kr_addr);
        const auto s_vr = TensorAccessor(s_vr_args, vr_addr);
        const auto s_qn = TensorAccessor(s_qn_args, qn_addr);
        const auto s_kn = TensorAccessor(s_kn_args, kn_addr);
        const auto s_rope = TensorAccessor(s_rope_args, rope_addr);
        const auto s_kvpt = TensorAccessor(s_kvpt_args, kvpt_addr);
        const auto s_fwht = TensorAccessor(s_fwht_args, fwht_addr);
        const auto s_sel = TensorAccessor(s_sel_args, sel_addr, 256u);

        uint32_t kh = h >> 3;
        uint32_t is_kv_writer = ((MCAST_ROLE != 2u) && (MODE == 0u || IS_SPLIT0 != 0u)) ? 1u : 0u;
        uint32_t max_ctx_tiles = max_ctx >> 5;
        constexpr uint32_t kv_tbytes = (KV_MODE == 4u) ? BH_TILE_BFP4 : BH_TILE_BF16;
        constexpr uint32_t kv_8bytes = 8u * kv_tbytes;

        const uint32_t sender_sem_addr = get_semaphore(sender_sem_id);
        const uint32_t recv_sem_addr = get_semaphore(recv_sem_id);
        const uint32_t valid_sem_addr = get_semaphore(valid_sem_id);
        volatile tt_l1_ptr uint32_t* sender_sem_ptr = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(sender_sem_addr);
        volatile tt_l1_ptr uint32_t* recv_sem_ptr = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(recv_sem_addr);
        const uint64_t sender_sem_noc = get_noc_addr(sender_x, sender_y, sender_sem_addr);
        const uint64_t recv_sem_mcast = get_noc_multicast_addr(mx0, my0, mx1, my1, recv_sem_addr);

        constexpr tt::CBIndex cb_x = tt::CBIndex::c_0;
        constexpr tt::CBIndex cb_w = tt::CBIndex::c_1;
        constexpr tt::CBIndex cb_cs = tt::CBIndex::c_2;
        constexpr tt::CBIndex cb_inv = tt::CBIndex::c_3;
        constexpr tt::CBIndex cb_ones = tt::CBIndex::c_4;
        constexpr tt::CBIndex cb_k_blk = tt::CBIndex::c_5;
        constexpr tt::CBIndex cb_v_blk = tt::CBIndex::c_6;
        constexpr tt::CBIndex cb_mask = tt::CBIndex::c_7;
        constexpr tt::CBIndex cb_ctrl = tt::CBIndex::c_10;
        constexpr tt::CBIndex cb_kvpt = tt::CBIndex::c_11;
        constexpr tt::CBIndex cb_rcache = tt::CBIndex::c_12;
        constexpr tt::CBIndex cb_kv_raw = tt::CBIndex::c_13;
        constexpr tt::CBIndex cb_fwht = tt::CBIndex::c_15;
        constexpr tt::CBIndex cb_kr_fb = tt::CBIndex::c_18;
        constexpr tt::CBIndex cb_vr_fb = tt::CBIndex::c_19;
        constexpr tt::CBIndex cb_k_sc = tt::CBIndex::c_20;
        constexpr tt::CBIndex cb_v_sc = tt::CBIndex::c_21;
        constexpr tt::CBIndex cb_sc_fb = tt::CBIndex::c_22;

        uint32_t l1_ctrl = get_write_ptr(cb_ctrl);
        uint32_t l1_kvpt = get_write_ptr(cb_kvpt);
        uint32_t l1_rcache = get_write_ptr(cb_rcache);
        uint32_t l1_kvraw = get_write_ptr(cb_kv_raw);

        if constexpr (MCAST_ROLE == 2u) {
            bh_sem_set0(recv_sem_ptr);
            noc_semaphore_inc(sender_sem_noc, 1u);
            noc_async_atomic_barrier();
            noc_semaphore_wait(recv_sem_ptr, 1u);
        } else {
            uint64_t ctrl_noc0 = s_ctrl.get_noc_addr(0u);
            if (mt_rt == 1u) {
                noc_async_read(ctrl_noc0, l1_ctrl, 64u);
                noc_async_read(ctrl_noc0 + 16384u, l1_ctrl + 16384u, 192u);
                noc_async_read(ctrl_noc0 + 32896u, l1_ctrl + 32896u, 448u);
                noc_async_read_page(gqa_li, s_kvpt, l1_kvpt);
                noc_async_read_barrier();
                if constexpr (MCAST_ROLE == 1u) {
                    if (n_dests > 0u) {
                        noc_semaphore_wait(sender_sem_ptr, n_dests);
                        bh_sem_set0(sender_sem_ptr);
                        bh_mcast_write(l1_ctrl, get_noc_multicast_addr(mx0, my0, mx1, my1, l1_ctrl), 64u, n_dests);
                        bh_mcast_write(l1_ctrl + 16384u, get_noc_multicast_addr(mx0, my0, mx1, my1, l1_ctrl + 16384u), 192u, n_dests);
                        bh_mcast_write(l1_ctrl + 32896u, get_noc_multicast_addr(mx0, my0, mx1, my1, l1_ctrl + 32896u), 448u, n_dests);
                        noc_async_write_barrier();
                        bh_mcast_flag(valid_sem_addr, recv_sem_mcast, n_dests);
                        noc_async_writes_flushed();
                    }
                }
            } else {
                noc_async_read_page(0, s_ctrl, l1_ctrl);
                noc_async_read_page(gqa_li, s_kvpt, l1_kvpt);
                noc_async_read_barrier();
                if constexpr (MCAST_ROLE == 1u) {
                    if (n_dests > 0u) {
                        noc_semaphore_wait(sender_sem_ptr, n_dests);
                        bh_sem_set0(sender_sem_ptr);
                        uint32_t c_off = 0u;
                        uint32_t c_tot = static_cast<uint32_t>(sizeof(BhCtrlHeaderLocal));
                        while (c_off < c_tot) {
                            uint32_t c_chk = c_tot - c_off;
                            if (c_chk > 32768u) c_chk = 32768u;
                            bh_mcast_write(l1_ctrl + c_off, get_noc_multicast_addr(mx0, my0, mx1, my1, l1_ctrl + c_off), c_chk, n_dests);
                            c_off += c_chk;
                        }
                        noc_async_write_barrier();
                        bh_mcast_flag(valid_sem_addr, recv_sem_mcast, n_dests);
                        noc_async_writes_flushed();
                    }
                }
            }
        }
        invalidate_l1_cache();
        const BhCtrlHeaderLocal* hdr = reinterpret_cast<const BhCtrlHeaderLocal*>(l1_ctrl);
        const uint32_t* kvpt = reinterpret_cast<const uint32_t*>(l1_kvpt);
        uint32_t m_tokens = hdr->m_tokens;
        uint32_t kv_len = hdr->kv_len;
        uint32_t is_tree = hdr->is_tree;
        if (m_tokens > (mt_rt << 5)) {
            m_tokens = mt_rt << 5;
        }
        uint32_t cached_pt_lo = 0xFFFFFFFFu;
        uint32_t cached_pt_hi = 0xFFFFFFFFu;
        uint32_t n_full_past = kv_len >> 5;
        uint32_t rem_past = kv_len & 31u;
        uint32_t has_part_past = (rem_past != 0u) ? 1u : 0u;
        uint32_t n_sel_qsa = 0u;
        uint16_t sel_ids[64];
        if constexpr (USE_QSA != 0u) {
            if (mt_rt == 1u && n_full_past > 64u) {
                if constexpr (MCAST_ROLE == 2u) {
                    gqa_mcast_recv(recv_sem_ptr, sender_sem_noc);
                } else {
                    noc_async_read_page(0u, s_sel, l1_kvraw);
                    noc_async_read_barrier();
                    if constexpr (MCAST_ROLE == 1u) {
                        gqa_mcast_send(l1_kvraw, 256u, mx0, my0, mx1, my1, n_dests, sender_sem_ptr, valid_sem_addr, recv_sem_mcast);
                    }
                }
                invalidate_l1_cache();
                const uint16_t* sp_sel = reinterpret_cast<const uint16_t*>(l1_kvraw);
                uint32_t ns = sp_sel[0];
                if (ns > 64u) {
                    ns = 64u;
                }
                n_sel_qsa = ns;
                for (uint32_t i = 0u; i < ns; ++i) {
                    uint32_t id = static_cast<uint32_t>(sp_sel[1u + i]);
                    if (id >= n_full_past) {
                        id = n_full_past - 1u;
                    }
                    sel_ids[i] = static_cast<uint16_t>(id);
                }
            }
        }
        uint32_t eff_full_past = (n_sel_qsa > 0u) ? n_sel_qsa : n_full_past;
        uint32_t n_past_blks = eff_full_past + has_part_past;

        uint32_t blk_start = 0u;
        uint32_t blk_end = n_past_blks;
        if constexpr (MODE == 4u) {
            uint32_t base_b = n_past_blks / n_splits;
            uint32_t rem_b = n_past_blks % n_splits;
            blk_start = split_id * base_b + ((split_id < rem_b) ? split_id : rem_b);
            uint32_t cnt_b = base_b + ((split_id < rem_b) ? 1u : 0u);
            blk_end = blk_start + cnt_b;
        }
        uint32_t my_past_blks = blk_end - blk_start;
        uint32_t my_has_part = (has_part_past != 0u && blk_start <= eff_full_past && eff_full_past < blk_end) ? 1u : 0u;

        volatile uint32_t* sp = reinterpret_cast<volatile uint32_t*>(sync_l1_addr);
        sp[16] = 0u;
        sp[32] = 0u;
        sp[48] = 0u;
        bh_l1_store_fence(sync_l1_addr + 192u);
        asm volatile("fence rw, rw" ::: "memory");
        sp[0] = 0x80000000u | (my_past_blks << 1) | my_has_part;
        bh_l1_store_fence(sync_l1_addr);
        do {
            invalidate_l1_cache();
            asm volatile("fence" ::: "memory");
        } while (sp[16] == 0u || sp[32] == 0u || sp[48] == 0u);
        asm volatile("fence rw, rw" ::: "memory");
        sp[0] = 0u;
        sp[16] = 0u;
        sp[32] = 0u;
        sp[48] = 0u;
        bh_l1_store_fence(sync_l1_addr + 192u);

        if constexpr (KV_MODE != 0u) {
            cb_reserve_back(cb_fwht, 2);
            uint32_t l_fw = get_write_ptr(cb_fwht);
            noc_async_read_page(0u, s_fwht, l_fw);
            noc_async_read_page(1u, s_fwht, l_fw + 2048u);
        }
        cb_reserve_back(cb_inv, 1);
        fill_tile_bf16(get_write_ptr(cb_inv), 0x3B80u);
        cb_push_back(cb_inv, 1);
        cb_reserve_back(cb_ones, 1);
        fill_tile_bf16(get_write_ptr(cb_ones), 0x3F80u);
        cb_push_back(cb_ones, 1);
        if constexpr (KV_MODE != 0u) {
            noc_async_read_barrier();
            cb_push_back(cb_fwht, 2);
        }

        auto map_past_blk = [&](uint32_t idx) -> uint32_t {
            if constexpr (USE_QSA != 0u) {
                if (n_sel_qsa > 0u) {
                    return (idx < n_sel_qsa) ? static_cast<uint32_t>(sel_ids[idx]) : n_full_past;
                }
            }
            return idx;
        };

        auto load_paged_blk = [&](tt::CBIndex cb_dst, tt::CBIndex cb_sc_dst, uint32_t is_v, uint32_t blk_idx) {
            uint32_t abs_blk = map_past_blk(blk_idx);
            uint32_t slot_blk = (max_ctx_tiles > 0u) ? (abs_blk % max_ctx_tiles) : abs_blk;
            if constexpr (KV_MODE == 3u) {
                if constexpr (MCAST_ROLE == 2u) {
                    bh_sem_set0(recv_sem_ptr);
                    noc_semaphore_inc(sender_sem_noc, 1u);
                    noc_async_atomic_barrier();
                    noc_semaphore_wait(recv_sem_ptr, 1u);
                } else {
                    noc_async_read(paged_kv_noc_addr_tq3(kvpt, is_v, kh, slot_blk), l1_kvraw, BH_TQ3_BLK_BYTES);
                    noc_async_read_barrier();
                    if constexpr (MCAST_ROLE == 1u) {
                        if (n_dests > 0u) {
                            noc_semaphore_wait(sender_sem_ptr, n_dests);
                            bh_sem_set0(sender_sem_ptr);
                            bh_mcast_write(l1_kvraw, get_noc_multicast_addr(mx0, my0, mx1, my1, l1_kvraw), BH_TQ3_BLK_BYTES, n_dests);
                            noc_async_write_barrier();
                            bh_mcast_flag(valid_sem_addr, recv_sem_mcast, n_dests);
                            noc_async_writes_flushed();
                        }
                    }
                }
                invalidate_l1_cache();
                cb_reserve_back(cb_dst, 8);
                cb_reserve_back(cb_sc_dst, 1);
                tq3_unpack_block(l1_kvraw, get_write_ptr(cb_dst), get_write_ptr(cb_sc_dst));
                cb_push_back(cb_dst, 8);
                cb_push_back(cb_sc_dst, 1);
            } else {
                cb_reserve_back(cb_dst, 8);
                uint32_t l_dst = get_write_ptr(cb_dst);
                if constexpr (MCAST_ROLE == 2u) {
                    bh_sem_set0(recv_sem_ptr);
                    noc_semaphore_inc(sender_sem_noc, 1u);
                    noc_async_atomic_barrier();
                    noc_semaphore_wait(recv_sem_ptr, 1u);
                } else {
                    for (uint32_t d = 0u; d < 8u; ++d) {
                        noc_async_read(paged_kv_noc_addr_tile(kvpt, is_v, kh, slot_blk, d, kv_tbytes), l_dst + d * kv_tbytes, kv_tbytes);
                    }
                    noc_async_read_barrier();
                    if constexpr (MCAST_ROLE == 1u) {
                        if (n_dests > 0u) {
                            noc_semaphore_wait(sender_sem_ptr, n_dests);
                            bh_sem_set0(sender_sem_ptr);
                            bh_mcast_write(l_dst, get_noc_multicast_addr(mx0, my0, mx1, my1, l_dst), kv_8bytes, n_dests);
                            noc_async_write_barrier();
                            bh_mcast_flag(valid_sem_addr, recv_sem_mcast, n_dests);
                            noc_async_writes_flushed();
                        }
                    }
                }
                cb_push_back(cb_dst, 8);
            }
        };

        auto load_paged_kv_pair = [&](uint32_t blk_idx, bool push_part_mask) {
            uint32_t abs_blk = map_past_blk(blk_idx);
            uint32_t slot_blk = (max_ctx_tiles > 0u) ? (abs_blk % max_ctx_tiles) : abs_blk;
            if constexpr (KV_MODE == 3u) {
                if constexpr (MCAST_ROLE == 2u) {
                    gqa_mcast_recv(recv_sem_ptr, sender_sem_noc);
                } else {
                    noc_async_read(paged_kv_noc_addr_tq3(kvpt, 0u, kh, slot_blk), l1_kvraw, BH_TQ3_BLK_BYTES);
                    noc_async_read(paged_kv_noc_addr_tq3(kvpt, 1u, kh, slot_blk), l1_kvraw + BH_TQ3_BLK_BYTES, BH_TQ3_BLK_BYTES);
                    noc_async_read_barrier();
                    if constexpr (MCAST_ROLE == 1u) {
                        gqa_mcast_send(l1_kvraw, 2u * BH_TQ3_BLK_BYTES, mx0, my0, mx1, my1, n_dests, sender_sem_ptr, valid_sem_addr, recv_sem_mcast);
                    }
                }
                invalidate_l1_cache();
                cb_reserve_back(cb_k_blk, 8);
                cb_reserve_back(cb_k_sc, 1);
                tq3_unpack_block(l1_kvraw, get_write_ptr(cb_k_blk), get_write_ptr(cb_k_sc));
                cb_push_back(cb_k_blk, 8);
                cb_push_back(cb_k_sc, 1);
                if (push_part_mask) {
                    cb_reserve_back(cb_mask, 1);
                    fill_partial_mask(reinterpret_cast<uint16_t*>(get_write_ptr(cb_mask)), rem_past);
                    cb_push_back(cb_mask, 1);
                }
                cb_reserve_back(cb_v_blk, 8);
                cb_reserve_back(cb_v_sc, 1);
                tq3_unpack_block(l1_kvraw + BH_TQ3_BLK_BYTES, get_write_ptr(cb_v_blk), get_write_ptr(cb_v_sc));
                cb_push_back(cb_v_blk, 8);
                cb_push_back(cb_v_sc, 1);
            } else {
                cb_reserve_back(cb_k_blk, 8);
                cb_reserve_back(cb_v_blk, 8);
                uint32_t l_kd = get_write_ptr(cb_k_blk);
                uint32_t l_vd = get_write_ptr(cb_v_blk);
                if constexpr (MCAST_ROLE == 2u) {
                    gqa_mcast_recv(recv_sem_ptr, sender_sem_noc);
                } else {
                    for (uint32_t d = 0u; d < 8u; ++d) {
                        noc_async_read(paged_kv_noc_addr_tile(kvpt, 0u, kh, slot_blk, d, kv_tbytes), l_kd + d * kv_tbytes, kv_tbytes);
                        noc_async_read(paged_kv_noc_addr_tile(kvpt, 1u, kh, slot_blk, d, kv_tbytes), l_vd + d * kv_tbytes, kv_tbytes);
                    }
                    noc_async_read_barrier();
                    if constexpr (MCAST_ROLE == 1u) {
                        if (n_dests > 0u) {
                            noc_semaphore_wait(sender_sem_ptr, n_dests);
                            bh_sem_set0(sender_sem_ptr);
                            bh_mcast_write(l_kd, get_noc_multicast_addr(mx0, my0, mx1, my1, l_kd), kv_8bytes, n_dests);
                            bh_mcast_write(l_vd, get_noc_multicast_addr(mx0, my0, mx1, my1, l_vd), kv_8bytes, n_dests);
                            noc_async_write_barrier();
                            bh_mcast_flag(valid_sem_addr, recv_sem_mcast, n_dests);
                            noc_async_writes_flushed();
                        }
                    }
                }
                cb_push_back(cb_k_blk, 8);
                if (push_part_mask) {
                    cb_reserve_back(cb_mask, 1);
                    fill_partial_mask(reinterpret_cast<uint16_t*>(get_write_ptr(cb_mask)), rem_past);
                    cb_push_back(cb_mask, 1);
                }
                cb_push_back(cb_v_blk, 8);
            }
        };

        auto load_paged_blk_x4 = [&](tt::CBIndex cb_dst, tt::CBIndex cb_sc_dst, uint32_t is_v, uint32_t b0) {
            if constexpr (KV_MODE == 3u) {
                if constexpr (MCAST_ROLE == 2u) {
                    bh_sem_set0(recv_sem_ptr);
                    noc_semaphore_inc(sender_sem_noc, 1u);
                    noc_async_atomic_barrier();
                    noc_semaphore_wait(recv_sem_ptr, 1u);
                } else {
                    for (uint32_t j = 0u; j < 4u; ++j) {
                        uint32_t ab = map_past_blk(b0 + j);
                        uint32_t sb = (max_ctx_tiles > 0u) ? (ab % max_ctx_tiles) : ab;
                        noc_async_read(paged_kv_noc_addr_tq3(kvpt, is_v, kh, sb), l1_kvraw + j * BH_TQ3_BLK_BYTES, BH_TQ3_BLK_BYTES);
                    }
                    noc_async_read_barrier();
                    if constexpr (MCAST_ROLE == 1u) {
                        if (n_dests > 0u) {
                            noc_semaphore_wait(sender_sem_ptr, n_dests);
                            bh_sem_set0(sender_sem_ptr);
                            bh_mcast_write(l1_kvraw, get_noc_multicast_addr(mx0, my0, mx1, my1, l1_kvraw), 4u * BH_TQ3_BLK_BYTES, n_dests);
                            noc_async_write_barrier();
                            bh_mcast_flag(valid_sem_addr, recv_sem_mcast, n_dests);
                            noc_async_writes_flushed();
                        }
                    }
                }
                invalidate_l1_cache();
                cb_reserve_back(cb_dst, 32);
                uint32_t l_dst = get_write_ptr(cb_dst);
                for (uint32_t j = 0u; j < 4u; ++j) {
                    cb_reserve_back(cb_sc_dst, 1);
                    tq3_unpack_block(l1_kvraw + j * BH_TQ3_BLK_BYTES, l_dst + (j << 14), get_write_ptr(cb_sc_dst));
                    cb_push_back(cb_sc_dst, 1);
                }
                cb_push_back(cb_dst, 32);
            } else {
                cb_reserve_back(cb_dst, 32);
                uint32_t l_dst = get_write_ptr(cb_dst);
                if constexpr (MCAST_ROLE == 2u) {
                    bh_sem_set0(recv_sem_ptr);
                    noc_semaphore_inc(sender_sem_noc, 1u);
                    noc_async_atomic_barrier();
                    noc_semaphore_wait(recv_sem_ptr, 1u);
                } else {
                    for (uint32_t j = 0u; j < 4u; ++j) {
                        uint32_t ab = map_past_blk(b0 + j);
                        uint32_t sb = (max_ctx_tiles > 0u) ? (ab % max_ctx_tiles) : ab;
                        uint32_t ld = l_dst + j * kv_8bytes;
                        for (uint32_t d = 0u; d < 8u; ++d) {
                            noc_async_read(paged_kv_noc_addr_tile(kvpt, is_v, kh, sb, d, kv_tbytes), ld + d * kv_tbytes, kv_tbytes);
                        }
                    }
                    noc_async_read_barrier();
                    if constexpr (MCAST_ROLE == 1u) {
                        if (n_dests > 0u) {
                            noc_semaphore_wait(sender_sem_ptr, n_dests);
                            bh_sem_set0(sender_sem_ptr);
                            uint32_t tot_b = 4u * kv_8bytes;
                            if (tot_b <= 32768u) {
                                bh_mcast_write(l_dst, get_noc_multicast_addr(mx0, my0, mx1, my1, l_dst), tot_b, n_dests);
                            } else {
                                bh_mcast_write(l_dst, get_noc_multicast_addr(mx0, my0, mx1, my1, l_dst), 32768u, n_dests);
                                bh_mcast_write(l_dst + 32768u, get_noc_multicast_addr(mx0, my0, mx1, my1, l_dst + 32768u), tot_b - 32768u, n_dests);
                            }
                            noc_async_write_barrier();
                            bh_mcast_flag(valid_sem_addr, recv_sem_mcast, n_dests);
                            noc_async_writes_flushed();
                        }
                    }
                }
                cb_push_back(cb_dst, 32);
            }
        };

        for (uint32_t tm = 0u; tm < mt_rt; ++tm) {
            uint32_t base_t = tm << 5;
            uint32_t rows_in_tm = (m_tokens > base_t) ? (m_tokens - base_t) : 0u;
            if (rows_in_tm > 32u) {
                rows_in_tm = 32u;
            }

            cb_reserve_back(cb_x, 8);
            cb_reserve_back(cb_w, 8);
            uint32_t lx = get_write_ptr(cb_x);
            uint32_t lw = get_write_ptr(cb_w);
            uint32_t q_base = tm * 256u + h * 16u;
            for (uint32_t d = 0u; d < 8u; ++d) {
                noc_async_read_page(q_base + d, s_qf, lx + (d << 11));
                noc_async_read_page(d, s_qn, lw + (d << 11));
            }
            noc_async_read_barrier();
            cb_push_back(cb_x, 8);
            cb_push_back(cb_w, 8);

            cb_reserve_back(cb_cs, 4);
            fill_rope_tiles_factored(hdr, tm, rows_in_tm, l1_rcache, cached_pt_lo, cached_pt_hi, get_write_ptr(cb_cs), s_rope);
            cb_push_back(cb_cs, 4);

            uint32_t my_full = my_past_blks - my_has_part;
            uint32_t full_x4 = (MODE == 4u) ? (my_full & ~3u) : 0u;
            for (uint32_t off = 0u; off < full_x4; off += 4u) {
                load_paged_blk_x4(cb_k_blk, cb_k_sc, 0u, blk_start + off);
                load_paged_blk_x4(cb_v_blk, cb_v_sc, 1u, blk_start + off);
            }
            for (uint32_t off = full_x4; off < my_past_blks; ++off) {
                uint32_t blk = blk_start + off;
                load_paged_kv_pair(blk, my_has_part != 0u && blk == eff_full_past);
            }
            (void)load_paged_blk;

            uint32_t defer_wr_k_addr = 0u;
            uint32_t defer_wr_v_addr = 0u;
            uint32_t defer_wr_abs0 = 0u;
            uint32_t defer_wr_rows = 0u;
            if constexpr (MODE == 0u || IS_SPLIT0 != 0u) {
                for (uint32_t tm_k = 0u; tm_k <= tm; ++tm_k) {
                    uint32_t kbase_t = tm_k << 5;
                    uint32_t krows = (m_tokens > kbase_t) ? (m_tokens - kbase_t) : 0u;
                    if (krows > 32u) {
                        krows = 32u;
                    }
                    if constexpr (MCAST_ROLE == 2u) {
                        if constexpr (KV_MODE == 3u) {
                            bh_sem_set0(recv_sem_ptr);
                            noc_semaphore_inc(sender_sem_noc, 1u);
                            noc_async_atomic_barrier();
                            noc_semaphore_wait(recv_sem_ptr, 1u);
                            invalidate_l1_cache();
                            cb_reserve_back(cb_k_blk, 8);
                            cb_reserve_back(cb_k_sc, 1);
                            tq3_unpack_block(l1_kvraw, get_write_ptr(cb_k_blk), get_write_ptr(cb_k_sc));
                            cb_push_back(cb_k_blk, 8);
                            cb_push_back(cb_k_sc, 1);
                        } else {
                            cb_reserve_back(cb_k_blk, 8);
                            bh_sem_set0(recv_sem_ptr);
                            noc_semaphore_inc(sender_sem_noc, 1u);
                            noc_async_atomic_barrier();
                            noc_semaphore_wait(recv_sem_ptr, 1u);
                            cb_push_back(cb_k_blk, 8);
                        }

                        if (tm_k == tm) {
                            cb_reserve_back(cb_mask, 1);
                            fill_diag_mask(reinterpret_cast<uint16_t*>(get_write_ptr(cb_mask)), rows_in_tm, is_tree, hdr);
                            cb_push_back(cb_mask, 1);
                        }

                        if constexpr (KV_MODE == 3u) {
                            bh_sem_set0(recv_sem_ptr);
                            noc_semaphore_inc(sender_sem_noc, 1u);
                            noc_async_atomic_barrier();
                            noc_semaphore_wait(recv_sem_ptr, 1u);
                            invalidate_l1_cache();
                            cb_reserve_back(cb_v_blk, 8);
                            cb_reserve_back(cb_v_sc, 1);
                            tq3_unpack_block(l1_kvraw + BH_TQ3_BLK_BYTES, get_write_ptr(cb_v_blk), get_write_ptr(cb_v_sc));
                            cb_push_back(cb_v_blk, 8);
                            cb_push_back(cb_v_sc, 1);
                        } else {
                            cb_reserve_back(cb_v_blk, 8);
                            bh_sem_set0(recv_sem_ptr);
                            noc_semaphore_inc(sender_sem_noc, 1u);
                            noc_async_atomic_barrier();
                            noc_semaphore_wait(recv_sem_ptr, 1u);
                            cb_push_back(cb_v_blk, 8);
                        }
                    } else {
                        uint32_t kv_in_base = tm_k * 16u + kh * 8u;
                        cb_reserve_back(cb_x, 8);
                        cb_reserve_back(cb_w, 8);
                        uint32_t lx2 = get_write_ptr(cb_x);
                        uint32_t lw2 = get_write_ptr(cb_w);
                        for (uint32_t d = 0u; d < 8u; ++d) {
                            noc_async_read_page(kv_in_base + d, s_kr, lx2 + (d << 11));
                            noc_async_read_page(d, s_kn, lw2 + (d << 11));
                        }
                        noc_async_read_barrier();
                        cb_push_back(cb_x, 8);
                        cb_push_back(cb_w, 8);

                        cb_reserve_back(cb_cs, 4);
                        fill_rope_tiles_factored(hdr, tm_k, krows, l1_rcache, cached_pt_lo, cached_pt_hi, get_write_ptr(cb_cs), s_rope);
                        cb_push_back(cb_cs, 4);

                        if constexpr (KV_MODE == 3u) {
                            cb_wait_front(cb_kr_fb, 8);
                            cb_wait_front(cb_sc_fb, 1);
                            invalidate_l1_cache();
                            uint32_t l_kfb = get_read_ptr(cb_kr_fb);
                            uint32_t l_sfb = get_read_ptr(cb_sc_fb);
                            zero_bytes_u32(l1_kvraw, BH_TQ3_BLK_BYTES);
                            for (uint32_t r = 0u; r < krows; ++r) {
                                tq3_pack_row(l_kfb, l_sfb, r, reinterpret_cast<uint8_t*>(l1_kvraw + r * 100u));
                            }
                            bh_l1_store_fence(l1_kvraw + BH_TQ3_BLK_BYTES - 4u);
                            cb_pop_front(cb_kr_fb, 8);
                            cb_pop_front(cb_sc_fb, 1);
                            if constexpr (MCAST_ROLE == 1u) {
                                if (n_dests > 0u) {
                                    noc_semaphore_wait(sender_sem_ptr, n_dests);
                                    bh_sem_set0(sender_sem_ptr);
                                    bh_mcast_write(l1_kvraw, get_noc_multicast_addr(mx0, my0, mx1, my1, l1_kvraw), BH_TQ3_BLK_BYTES, n_dests);
                                    noc_async_write_barrier();
                                    bh_mcast_flag(valid_sem_addr, recv_sem_mcast, n_dests);
                                    noc_async_writes_flushed();
                                }
                            }
                            if (is_kv_writer && tm_k == tm && krows > 0u) {
                                defer_wr_k_addr = l1_kvraw;
                                defer_wr_abs0 = kv_len + kbase_t;
                                defer_wr_rows = krows;
                            }
                            cb_reserve_back(cb_k_blk, 8);
                            cb_reserve_back(cb_k_sc, 1);
                            tq3_unpack_block(l1_kvraw, get_write_ptr(cb_k_blk), get_write_ptr(cb_k_sc));
                            cb_push_back(cb_k_blk, 8);
                            cb_push_back(cb_k_sc, 1);
                        } else {
                            cb_wait_front(cb_kr_fb, 8);
                            cb_reserve_back(cb_k_blk, 8);
                            uint32_t l_kfb = get_read_ptr(cb_kr_fb);
                            uint32_t lk2 = get_write_ptr(cb_k_blk);
                            invalidate_l1_cache();
                            copy_bytes_u32(l_kfb, lk2, kv_8bytes);
                            cb_pop_front(cb_kr_fb, 8);
                            if constexpr (KV_MODE == 4u) {
                                for (uint32_t d = 0u; d < 8u; ++d) {
                                    uint32_t td_addr = lk2 + d * kv_tbytes;
                                    canonicalize_bfp4_tile(td_addr);
                                    for (uint32_t r = krows; r < 32u; ++r) {
                                        zero_bfp4_row(reinterpret_cast<uint8_t*>(td_addr), r);
                                    }
                                }
                            } else if (krows < 32u) {
                                for (uint32_t d = 0u; d < 8u; ++d) {
                                    zero_tile_rows_from(lk2 + (d << 11), krows);
                                }
                            }
                            bh_l1_store_fence(lk2 + kv_8bytes - 4u);
                            if constexpr (MCAST_ROLE == 1u) {
                                if (n_dests > 0u) {
                                    noc_semaphore_wait(sender_sem_ptr, n_dests);
                                    bh_sem_set0(sender_sem_ptr);
                                    bh_mcast_write(lk2, get_noc_multicast_addr(mx0, my0, mx1, my1, lk2), kv_8bytes, n_dests);
                                    noc_async_write_barrier();
                                    bh_mcast_flag(valid_sem_addr, recv_sem_mcast, n_dests);
                                    noc_async_writes_flushed();
                                }
                            }
                            if (is_kv_writer && tm_k == tm && krows > 0u) {
                                defer_wr_k_addr = lk2;
                                defer_wr_abs0 = kv_len + kbase_t;
                                defer_wr_rows = krows;
                            }
                            cb_push_back(cb_k_blk, 8);
                        }

                        if (tm_k == tm) {
                            cb_reserve_back(cb_mask, 1);
                            fill_diag_mask(reinterpret_cast<uint16_t*>(get_write_ptr(cb_mask)), rows_in_tm, is_tree, hdr);
                            cb_push_back(cb_mask, 1);
                        }

                        if constexpr (KV_MODE == 0u) {
                            cb_reserve_back(cb_v_blk, 8);
                            uint32_t lv2 = get_write_ptr(cb_v_blk);
                            for (uint32_t d = 0u; d < 8u; ++d) {
                                noc_async_read_page(kv_in_base + d, s_vr, lv2 + (d << 11));
                            }
                            noc_async_read_barrier();
                            if (krows < 32u) {
                                invalidate_l1_cache();
                                for (uint32_t d = 0u; d < 8u; ++d) {
                                    zero_tile_rows_from(lv2 + (d << 11), krows);
                                }
                                bh_l1_store_fence(lv2 + 16380u);
                            }
                            if constexpr (MCAST_ROLE == 1u) {
                                if (n_dests > 0u) {
                                    noc_semaphore_wait(sender_sem_ptr, n_dests);
                                    bh_sem_set0(sender_sem_ptr);
                                    bh_mcast_write(lv2, get_noc_multicast_addr(mx0, my0, mx1, my1, lv2), 16384u, n_dests);
                                    noc_async_write_barrier();
                                    bh_mcast_flag(valid_sem_addr, recv_sem_mcast, n_dests);
                                    noc_async_writes_flushed();
                                }
                            }
                            if (is_kv_writer && tm_k == tm && krows > 0u) {
                                defer_wr_v_addr = lv2;
                            }
                            cb_push_back(cb_v_blk, 8);
                        } else {
                            cb_reserve_back(cb_x, 8);
                            uint32_t lv_in = get_write_ptr(cb_x);
                            for (uint32_t d = 0u; d < 8u; ++d) {
                                noc_async_read_page(kv_in_base + d, s_vr, lv_in + (d << 11));
                            }
                            noc_async_read_barrier();
                            cb_push_back(cb_x, 8);

                            if constexpr (KV_MODE == 3u) {
                                cb_wait_front(cb_vr_fb, 8);
                                cb_wait_front(cb_sc_fb, 1);
                                invalidate_l1_cache();
                                uint32_t l_vfb = get_read_ptr(cb_vr_fb);
                                uint32_t l_sfb = get_read_ptr(cb_sc_fb);
                                uint32_t l_vraw = l1_kvraw + BH_TQ3_BLK_BYTES;
                                zero_bytes_u32(l_vraw, BH_TQ3_BLK_BYTES);
                                for (uint32_t r = 0u; r < krows; ++r) {
                                    tq3_pack_row(l_vfb, l_sfb, r, reinterpret_cast<uint8_t*>(l_vraw + r * 100u));
                                }
                                bh_l1_store_fence(l_vraw + BH_TQ3_BLK_BYTES - 4u);
                                cb_pop_front(cb_vr_fb, 8);
                                cb_pop_front(cb_sc_fb, 1);
                                if constexpr (MCAST_ROLE == 1u) {
                                    if (n_dests > 0u) {
                                        noc_semaphore_wait(sender_sem_ptr, n_dests);
                                        bh_sem_set0(sender_sem_ptr);
                                        bh_mcast_write(l_vraw, get_noc_multicast_addr(mx0, my0, mx1, my1, l_vraw), BH_TQ3_BLK_BYTES, n_dests);
                                        noc_async_write_barrier();
                                        bh_mcast_flag(valid_sem_addr, recv_sem_mcast, n_dests);
                                        noc_async_writes_flushed();
                                    }
                                }
                                if (is_kv_writer && tm_k == tm && krows > 0u) {
                                    defer_wr_v_addr = l_vraw;
                                }
                                cb_reserve_back(cb_v_blk, 8);
                                cb_reserve_back(cb_v_sc, 1);
                                tq3_unpack_block(l_vraw, get_write_ptr(cb_v_blk), get_write_ptr(cb_v_sc));
                                cb_push_back(cb_v_blk, 8);
                                cb_push_back(cb_v_sc, 1);
                            } else {
                                cb_wait_front(cb_vr_fb, 8);
                                cb_reserve_back(cb_v_blk, 8);
                                uint32_t l_vfb = get_read_ptr(cb_vr_fb);
                                uint32_t lv2 = get_write_ptr(cb_v_blk);
                                invalidate_l1_cache();
                                copy_bytes_u32(l_vfb, lv2, kv_8bytes);
                                cb_pop_front(cb_vr_fb, 8);
                                for (uint32_t d = 0u; d < 8u; ++d) {
                                    uint32_t td_addr = lv2 + d * kv_tbytes;
                                    canonicalize_bfp4_tile(td_addr);
                                    for (uint32_t r = krows; r < 32u; ++r) {
                                        zero_bfp4_row(reinterpret_cast<uint8_t*>(td_addr), r);
                                    }
                                }
                                bh_l1_store_fence(lv2 + kv_8bytes - 4u);
                                if constexpr (MCAST_ROLE == 1u) {
                                    if (n_dests > 0u) {
                                        noc_semaphore_wait(sender_sem_ptr, n_dests);
                                        bh_sem_set0(sender_sem_ptr);
                                        bh_mcast_write(lv2, get_noc_multicast_addr(mx0, my0, mx1, my1, lv2), kv_8bytes, n_dests);
                                        noc_async_write_barrier();
                                        bh_mcast_flag(valid_sem_addr, recv_sem_mcast, n_dests);
                                        noc_async_writes_flushed();
                                    }
                                }
                                if (is_kv_writer && tm_k == tm && krows > 0u) {
                                    defer_wr_v_addr = lv2;
                                }
                                cb_push_back(cb_v_blk, 8);
                            }
                        }
                    }
                }
            }

            if constexpr (MODE == 0u) {
                cb_reserve_back(cb_x, 8);
                uint32_t lg = get_write_ptr(cb_x);
                uint32_t g_base = tm * 256u + h * 16u + 8u;
                for (uint32_t d = 0u; d < 8u; ++d) {
                    noc_async_read_page(g_base + d, s_qf, lg + (d << 11));
                }
                noc_async_read_barrier();
                cb_push_back(cb_x, 8);
            }

            if (defer_wr_rows > 0u) {
                uint32_t wr_tmp = (KV_MODE == 3u) ? (l1_kvraw + 2u * BH_TQ3_BLK_BYTES) : l1_kvraw;
                write_current_kv_to_paged<KV_MODE>(kvpt, 0u, kh, defer_wr_abs0, defer_wr_rows, max_ctx, defer_wr_k_addr, wr_tmp);
                write_current_kv_to_paged<KV_MODE>(kvpt, 1u, kh, defer_wr_abs0, defer_wr_rows, max_ctx, defer_wr_v_addr, wr_tmp);
            }
        }
        noc_async_write_barrier();
        noc_async_atomic_barrier();
    } else if constexpr (MODE == 1u) {
        constexpr auto s_ctrl_args = TensorAccessorArgs<(MODE - 1u) + 2u>();
        constexpr auto s_kvpt_args = TensorAccessorArgs<s_ctrl_args.next_compile_time_args_offset()>();

        uint32_t ctrl_addr = get_arg_val<uint32_t>(0);
        uint32_t kvpt_addr = get_arg_val<uint32_t>(1);
        uint32_t gqa_li = get_arg_val<uint32_t>(2);
        uint32_t start_kh = get_arg_val<uint32_t>(3);
        uint32_t num_kh = get_arg_val<uint32_t>(4);
        uint32_t max_ctx = get_arg_val<uint32_t>(5);

        const auto s_ctrl = TensorAccessor(s_ctrl_args, ctrl_addr);
        const auto s_kvpt = TensorAccessor(s_kvpt_args, kvpt_addr);

        uint32_t l1_ctrl = get_write_ptr(tt::CBIndex::c_0);
        uint32_t l1_k = get_write_ptr(tt::CBIndex::c_1);
        uint32_t l1_v = get_write_ptr(tt::CBIndex::c_2);
        uint32_t l1_kvpt = get_write_ptr(tt::CBIndex::c_3);
        uint32_t l1_dk = get_write_ptr(tt::CBIndex::c_4);
        uint32_t l1_dv = get_write_ptr(tt::CBIndex::c_5);

        noc_async_read_page(0, s_ctrl, l1_ctrl);
        noc_async_read_page(gqa_li, s_kvpt, l1_kvpt);
        noc_async_read_barrier();
        invalidate_l1_cache();
        const BhCtrlHeaderLocal* hdr = reinterpret_cast<const BhCtrlHeaderLocal*>(l1_ctrl);
        const uint32_t* kvpt = reinterpret_cast<const uint32_t*>(l1_kvpt);
        uint32_t n_acc = hdr->n_acc_prev;
        if (n_acc <= 1u) {
            return;
        }
        if (n_acc > 32u) {
            n_acc = 32u;
        }
        uint32_t pos0 = hdr->kv_len;
        uint32_t end_kh = start_kh + num_kh;
        for (uint32_t step = 1u; step < n_acc; ++step) {
            int32_t src_i = hdr->prev_path[step];
            if (src_i < 0 || static_cast<uint32_t>(src_i) == step) {
                continue;
            }
            uint32_t sslot = (max_ctx > 0u) ? ((pos0 + static_cast<uint32_t>(src_i)) % max_ctx) : (pos0 + static_cast<uint32_t>(src_i));
            uint32_t dslot = (max_ctx > 0u) ? ((pos0 + step) % max_ctx) : (pos0 + step);
            uint32_t s_blk = sslot >> 5;
            uint32_t s_r = sslot & 31u;
            uint32_t d_blk = dslot >> 5;
            uint32_t d_r = dslot & 31u;
            for (uint32_t kh = start_kh; kh < end_kh; ++kh) {
                if constexpr (KV_MODE == 3u) {
                    noc_async_read(paged_kv_noc_addr_tq3(kvpt, 0u, kh, s_blk), l1_k, BH_TQ3_BLK_BYTES);
                    noc_async_read(paged_kv_noc_addr_tq3(kvpt, 1u, kh, s_blk), l1_v, BH_TQ3_BLK_BYTES);
                    noc_async_read(paged_kv_noc_addr_tq3(kvpt, 0u, kh, d_blk), l1_dk, BH_TQ3_BLK_BYTES);
                    noc_async_read(paged_kv_noc_addr_tq3(kvpt, 1u, kh, d_blk), l1_dv, BH_TQ3_BLK_BYTES);
                    noc_async_read_barrier();
                    invalidate_l1_cache();
                    copy_bytes_u32(l1_k + s_r * 100u, l1_dk + d_r * 100u, 100u);
                    copy_bytes_u32(l1_v + s_r * 100u, l1_dv + d_r * 100u, 100u);
                    bh_l1_store_fence(l1_dk + BH_TQ3_BLK_BYTES - 4u);
                    bh_l1_store_fence(l1_dv + BH_TQ3_BLK_BYTES - 4u);
                    noc_async_write(l1_dk, paged_kv_noc_addr_tq3(kvpt, 0u, kh, d_blk), BH_TQ3_BLK_BYTES);
                    noc_async_write(l1_dv, paged_kv_noc_addr_tq3(kvpt, 1u, kh, d_blk), BH_TQ3_BLK_BYTES);
                    noc_async_write_barrier();
                } else {
                    constexpr uint32_t tbytes = (KV_MODE == 4u) ? BH_TILE_BFP4 : BH_TILE_BF16;
                    for (uint32_t d = 0u; d < 8u; ++d) {
                        noc_async_read(paged_kv_noc_addr_tile(kvpt, 0u, kh, s_blk, d, tbytes), l1_k, tbytes);
                        noc_async_read(paged_kv_noc_addr_tile(kvpt, 1u, kh, s_blk, d, tbytes), l1_v, tbytes);
                        noc_async_read(paged_kv_noc_addr_tile(kvpt, 0u, kh, d_blk, d, tbytes), l1_dk, tbytes);
                        noc_async_read(paged_kv_noc_addr_tile(kvpt, 1u, kh, d_blk, d, tbytes), l1_dv, tbytes);
                        noc_async_read_barrier();
                        invalidate_l1_cache();
                        if constexpr (KV_MODE == 4u) {
                            copy_bfp4_row(reinterpret_cast<const uint8_t*>(l1_k), s_r, reinterpret_cast<uint8_t*>(l1_dk), d_r);
                            copy_bfp4_row(reinterpret_cast<const uint8_t*>(l1_v), s_r, reinterpret_cast<uint8_t*>(l1_dv), d_r);
                        } else {
                            copy_tile_row(reinterpret_cast<const uint16_t*>(l1_k), s_r, reinterpret_cast<uint16_t*>(l1_dk), d_r);
                            copy_tile_row(reinterpret_cast<const uint16_t*>(l1_v), s_r, reinterpret_cast<uint16_t*>(l1_dv), d_r);
                        }
                        bh_l1_store_fence(l1_dk + tbytes - 4u);
                        bh_l1_store_fence(l1_dv + tbytes - 4u);
                        noc_async_write(l1_dk, paged_kv_noc_addr_tile(kvpt, 0u, kh, d_blk, d, tbytes), tbytes);
                        noc_async_write(l1_dv, paged_kv_noc_addr_tile(kvpt, 1u, kh, d_blk, d, tbytes), tbytes);
                        noc_async_write_barrier();
                    }
                }
            }
        }
    } else if constexpr (MODE == 2u) {
        constexpr auto s_ctrl_args = TensorAccessorArgs<(MODE - 2u) + 2u>();
        constexpr auto s_kr_args = TensorAccessorArgs<s_ctrl_args.next_compile_time_args_offset()>();
        constexpr auto s_vr_args = TensorAccessorArgs<s_kr_args.next_compile_time_args_offset()>();
        constexpr auto s_kn_args = TensorAccessorArgs<s_vr_args.next_compile_time_args_offset()>();
        constexpr auto s_rope_args = TensorAccessorArgs<s_kn_args.next_compile_time_args_offset()>();
        constexpr auto s_fwht_args = TensorAccessorArgs<s_rope_args.next_compile_time_args_offset()>();

        uint32_t ctrl_addr = get_arg_val<uint32_t>(0);
        uint32_t kr_addr = get_arg_val<uint32_t>(1);
        uint32_t vr_addr = get_arg_val<uint32_t>(2);
        uint32_t kn_addr = get_arg_val<uint32_t>(3);
        uint32_t rope_addr = get_arg_val<uint32_t>(4);
        uint32_t fwht_addr = get_arg_val<uint32_t>(5);
        uint32_t kh = get_arg_val<uint32_t>(6);
        uint32_t tm_start = get_arg_val<uint32_t>(7);
        uint32_t tm_cnt = get_arg_val<uint32_t>(8);
        uint32_t mt_rt = get_arg_val<uint32_t>(9);

        const auto s_ctrl = TensorAccessor(s_ctrl_args, ctrl_addr);
        const auto s_kr = TensorAccessor(s_kr_args, kr_addr);
        const auto s_vr = TensorAccessor(s_vr_args, vr_addr);
        const auto s_kn = TensorAccessor(s_kn_args, kn_addr);
        const auto s_rope = TensorAccessor(s_rope_args, rope_addr);
        const auto s_fwht = TensorAccessor(s_fwht_args, fwht_addr);

        constexpr tt::CBIndex cb_x = tt::CBIndex::c_0;
        constexpr tt::CBIndex cb_w = tt::CBIndex::c_1;
        constexpr tt::CBIndex cb_cs = tt::CBIndex::c_2;
        constexpr tt::CBIndex cb_inv = tt::CBIndex::c_3;
        constexpr tt::CBIndex cb_vin = tt::CBIndex::c_4;
        constexpr tt::CBIndex cb_ctrl = tt::CBIndex::c_10;
        constexpr tt::CBIndex cb_rcache = tt::CBIndex::c_12;
        constexpr tt::CBIndex cb_fwht = tt::CBIndex::c_15;

        uint32_t l1_ctrl = get_write_ptr(cb_ctrl);
        uint32_t l1_rcache = get_write_ptr(cb_rcache);
        noc_async_read_page(0, s_ctrl, l1_ctrl);
        noc_async_read_barrier();
        invalidate_l1_cache();
        const BhCtrlHeaderLocal* hdr = reinterpret_cast<const BhCtrlHeaderLocal*>(l1_ctrl);
        uint32_t m_tokens = hdr->m_tokens;
        if (m_tokens > (mt_rt << 5)) {
            m_tokens = mt_rt << 5;
        }
        uint32_t cached_pt_lo = 0xFFFFFFFFu;
        uint32_t cached_pt_hi = 0xFFFFFFFFu;

        cb_reserve_back(cb_inv, 1);
        fill_tile_bf16(get_write_ptr(cb_inv), 0x3B80u);
        cb_push_back(cb_inv, 1);
        if constexpr (KV_MODE != 0u) {
            cb_reserve_back(cb_fwht, 2);
            uint32_t l_fw = get_write_ptr(cb_fwht);
            noc_async_read_page(0u, s_fwht, l_fw);
            noc_async_read_page(1u, s_fwht, l_fw + 2048u);
            noc_async_read_barrier();
            cb_push_back(cb_fwht, 2);
        }

        uint32_t tm_end = tm_start + tm_cnt;
        for (uint32_t tm = tm_start; tm < tm_end; ++tm) {
            uint32_t base_t = tm << 5;
            uint32_t rows = (m_tokens > base_t) ? (m_tokens - base_t) : 0u;
            if (rows > 32u) {
                rows = 32u;
            }
            uint32_t kv_in_base = tm * 16u + kh * 8u;
            cb_reserve_back(cb_x, 8);
            cb_reserve_back(cb_w, 8);
            uint32_t lx = get_write_ptr(cb_x);
            uint32_t lw = get_write_ptr(cb_w);
            for (uint32_t d = 0u; d < 8u; ++d) {
                noc_async_read_page(kv_in_base + d, s_kr, lx + (d << 11));
                noc_async_read_page(d, s_kn, lw + (d << 11));
            }
            noc_async_read_barrier();
            cb_push_back(cb_x, 8);
            cb_push_back(cb_w, 8);

            cb_reserve_back(cb_cs, 4);
            fill_rope_tiles_factored(hdr, tm, rows, l1_rcache, cached_pt_lo, cached_pt_hi, get_write_ptr(cb_cs), s_rope);
            cb_push_back(cb_cs, 4);

            if constexpr (KV_MODE != 0u) {
                cb_reserve_back(cb_vin, 8);
                uint32_t lv = get_write_ptr(cb_vin);
                for (uint32_t d = 0u; d < 8u; ++d) {
                    noc_async_read_page(kv_in_base + d, s_vr, lv + (d << 11));
                }
                noc_async_read_barrier();
                cb_push_back(cb_vin, 8);
            }
        }
    } else if constexpr (MODE == 3u) {
        constexpr auto s_ctrl_args = TensorAccessorArgs<(MODE - 3u) + 3u>();
        constexpr auto s_qf_args = TensorAccessorArgs<s_ctrl_args.next_compile_time_args_offset()>();
        constexpr auto s_krope_args = TensorAccessorArgs<s_qf_args.next_compile_time_args_offset()>();
        constexpr auto s_vrot_args = TensorAccessorArgs<s_krope_args.next_compile_time_args_offset()>();
        constexpr auto s_qn_args = TensorAccessorArgs<s_vrot_args.next_compile_time_args_offset()>();
        constexpr auto s_rope_args = TensorAccessorArgs<s_qn_args.next_compile_time_args_offset()>();
        constexpr auto s_kvpt_args = TensorAccessorArgs<s_rope_args.next_compile_time_args_offset()>();
        constexpr auto s_fwht_args = TensorAccessorArgs<s_kvpt_args.next_compile_time_args_offset()>();
        constexpr auto s_sel_args = TensorAccessorArgs<(USE_QSA != 0u) ? s_fwht_args.next_compile_time_args_offset() : ((MODE - 3u) + 3u)>();

        uint32_t ctrl_addr = get_arg_val<uint32_t>(0);
        uint32_t qf_addr = get_arg_val<uint32_t>(1);
        uint32_t krope_addr = get_arg_val<uint32_t>(2);
        uint32_t vrot_addr = get_arg_val<uint32_t>(3);
        uint32_t qn_addr = get_arg_val<uint32_t>(4);
        uint32_t rope_addr = get_arg_val<uint32_t>(5);
        uint32_t kvpt_addr = get_arg_val<uint32_t>(6);
        uint32_t fwht_addr = get_arg_val<uint32_t>(7);
        uint32_t h = get_arg_val<uint32_t>(8);
        uint32_t max_ctx = get_arg_val<uint32_t>(9);
        uint32_t grp_id = get_arg_val<uint32_t>(10);
        uint32_t n_grp = get_arg_val<uint32_t>(11);
        uint32_t mt_rt = get_arg_val<uint32_t>(12);
        uint32_t sync_l1_addr = get_arg_val<uint32_t>(13);
        uint32_t mx0 = get_arg_val<uint32_t>(14);
        uint32_t my0 = get_arg_val<uint32_t>(15);
        uint32_t mx1 = get_arg_val<uint32_t>(16);
        uint32_t my1 = get_arg_val<uint32_t>(17);
        uint32_t n_dests = get_arg_val<uint32_t>(18);
        uint32_t sender_x = get_arg_val<uint32_t>(19);
        uint32_t sender_y = get_arg_val<uint32_t>(20);
        uint32_t sender_sem_id = get_arg_val<uint32_t>(21);
        uint32_t recv_sem_id = get_arg_val<uint32_t>(22);
        uint32_t valid_sem_id = get_arg_val<uint32_t>(23);
        uint32_t gqa_li = get_arg_val<uint32_t>(24);
        uint32_t sel_addr = 0u;
        if constexpr (USE_QSA != 0u) {
            sel_addr = get_arg_val<uint32_t>(25);
        }

        const auto s_ctrl = TensorAccessor(s_ctrl_args, ctrl_addr);
        const auto s_qf = TensorAccessor(s_qf_args, qf_addr);
        const auto s_krope = TensorAccessor(s_krope_args, krope_addr);
        const auto s_vrot = TensorAccessor(s_vrot_args, vrot_addr);
        const auto s_qn = TensorAccessor(s_qn_args, qn_addr);
        const auto s_rope = TensorAccessor(s_rope_args, rope_addr);
        const auto s_kvpt = TensorAccessor(s_kvpt_args, kvpt_addr);
        const auto s_fwht = TensorAccessor(s_fwht_args, fwht_addr);
        const auto s_sel = TensorAccessor(s_sel_args, sel_addr, 256u);

        uint32_t kh = h >> 3;
        uint32_t max_ctx_tiles = max_ctx >> 5;
        constexpr uint32_t kv_tbytes = (KV_MODE == 4u) ? BH_TILE_BFP4 : BH_TILE_BF16;
        constexpr uint32_t kv_8bytes = 8u * kv_tbytes;

        const uint32_t sender_sem_addr = get_semaphore(sender_sem_id);
        const uint32_t recv_sem_addr = get_semaphore(recv_sem_id);
        const uint32_t valid_sem_addr = get_semaphore(valid_sem_id);
        volatile tt_l1_ptr uint32_t* sender_sem_ptr = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(sender_sem_addr);
        volatile tt_l1_ptr uint32_t* recv_sem_ptr = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(recv_sem_addr);
        const uint64_t sender_sem_noc = get_noc_addr(sender_x, sender_y, sender_sem_addr);
        const uint64_t recv_sem_mcast = get_noc_multicast_addr(mx0, my0, mx1, my1, recv_sem_addr);

        constexpr tt::CBIndex cb_x = tt::CBIndex::c_0;
        constexpr tt::CBIndex cb_w = tt::CBIndex::c_1;
        constexpr tt::CBIndex cb_cs = tt::CBIndex::c_2;
        constexpr tt::CBIndex cb_inv = tt::CBIndex::c_3;
        constexpr tt::CBIndex cb_ones = tt::CBIndex::c_4;
        constexpr tt::CBIndex cb_k_blk = tt::CBIndex::c_5;
        constexpr tt::CBIndex cb_v_blk = tt::CBIndex::c_6;
        constexpr tt::CBIndex cb_k_1 = tt::CBIndex::c_20;
        constexpr tt::CBIndex cb_v_1 = tt::CBIndex::c_21;
        constexpr tt::CBIndex cb_k_sc = tt::CBIndex::c_22;
        constexpr tt::CBIndex cb_v_sc = tt::CBIndex::c_23;
        constexpr tt::CBIndex cb_mask = tt::CBIndex::c_7;
        constexpr tt::CBIndex cb_ctrl = tt::CBIndex::c_10;
        constexpr tt::CBIndex cb_kvpt = tt::CBIndex::c_11;
        constexpr tt::CBIndex cb_rcache = tt::CBIndex::c_12;
        constexpr tt::CBIndex cb_kv_raw = tt::CBIndex::c_13;
        constexpr tt::CBIndex cb_fwht = tt::CBIndex::c_15;

        uint32_t l1_ctrl = get_write_ptr(cb_ctrl);
        uint32_t l1_kvpt = get_write_ptr(cb_kvpt);
        uint32_t l1_rcache = get_write_ptr(cb_rcache);
        uint32_t l1_kvraw = get_write_ptr(cb_kv_raw);

        if constexpr (MCAST_ROLE == 2u) {
            gqa_mcast_recv(recv_sem_ptr, sender_sem_noc);
        } else {
            noc_async_read_page(0, s_ctrl, l1_ctrl);
            noc_async_read_page(gqa_li, s_kvpt, l1_kvpt);
            noc_async_read_barrier();
            if constexpr (MCAST_ROLE == 1u) {
                gqa_mcast_send(l1_ctrl, static_cast<uint32_t>(sizeof(BhCtrlHeaderLocal)), mx0, my0, mx1, my1, n_dests, sender_sem_ptr, valid_sem_addr, recv_sem_mcast);
            }
        }
        invalidate_l1_cache();
        const BhCtrlHeaderLocal* hdr = reinterpret_cast<const BhCtrlHeaderLocal*>(l1_ctrl);
        const uint32_t* kvpt = reinterpret_cast<const uint32_t*>(l1_kvpt);
        uint32_t m_tokens = hdr->m_tokens;
        uint32_t kv_len = hdr->kv_len;
        if (m_tokens > (mt_rt << 5)) {
            m_tokens = mt_rt << 5;
        }
        uint32_t cached_pt_lo = 0xFFFFFFFFu;
        uint32_t cached_pt_hi = 0xFFFFFFFFu;
        uint32_t n_full_past = kv_len >> 5;
        uint32_t rem_past = kv_len & 31u;
        uint32_t has_part_past = (rem_past != 0u) ? 1u : 0u;
        uint32_t n_past_blks = n_full_past + has_part_past;

        volatile uint32_t* sp = reinterpret_cast<volatile uint32_t*>(sync_l1_addr);
        sp[16] = 0u;
        sp[32] = 0u;
        sp[48] = 0u;
        bh_l1_store_fence(sync_l1_addr + 192u);
        asm volatile("fence rw, rw" ::: "memory");
        sp[0] = 0x80000000u | (n_past_blks << 1) | has_part_past;
        bh_l1_store_fence(sync_l1_addr);
        do {
            invalidate_l1_cache();
            asm volatile("fence" ::: "memory");
        } while (sp[16] == 0u || sp[32] == 0u || sp[48] == 0u);
        asm volatile("fence rw, rw" ::: "memory");
        sp[0] = 0u;
        sp[16] = 0u;
        sp[32] = 0u;
        sp[48] = 0u;
        bh_l1_store_fence(sync_l1_addr + 192u);

        if constexpr (KV_MODE != 0u) {
            cb_reserve_back(cb_fwht, 2);
            uint32_t l_fw = get_write_ptr(cb_fwht);
            noc_async_read_page(0u, s_fwht, l_fw);
            noc_async_read_page(1u, s_fwht, l_fw + 2048u);
        }
        cb_reserve_back(cb_inv, 1);
        fill_tile_bf16(get_write_ptr(cb_inv), 0x3B80u);
        cb_push_back(cb_inv, 1);
        cb_reserve_back(cb_ones, 1);
        fill_tile_bf16(get_write_ptr(cb_ones), 0x3F80u);
        cb_push_back(cb_ones, 1);
        if constexpr (KV_MODE != 0u) {
            noc_async_read_barrier();
            cb_push_back(cb_fwht, 2);
        }

        auto load_past = [&](tt::CBIndex cb_dst, tt::CBIndex cb_sc_dst, uint32_t is_v, uint32_t b0, uint32_t cnt) {
            uint32_t n_tiles = cnt << 3;
            if constexpr (KV_MODE == 3u) {
                if constexpr (MCAST_ROLE == 2u) {
                    gqa_mcast_recv(recv_sem_ptr, sender_sem_noc);
                } else {
                    for (uint32_t j = 0u; j < cnt; ++j) {
                        uint32_t sb = (max_ctx_tiles > 0u) ? ((b0 + j) % max_ctx_tiles) : (b0 + j);
                        noc_async_read(paged_kv_noc_addr_tq3(kvpt, is_v, kh, sb), l1_kvraw + j * BH_TQ3_BLK_BYTES, BH_TQ3_BLK_BYTES);
                    }
                    noc_async_read_barrier();
                    if constexpr (MCAST_ROLE == 1u) {
                        gqa_mcast_send(l1_kvraw, cnt * BH_TQ3_BLK_BYTES, mx0, my0, mx1, my1, n_dests, sender_sem_ptr, valid_sem_addr, recv_sem_mcast);
                    }
                }
                invalidate_l1_cache();
                cb_reserve_back(cb_dst, n_tiles);
                uint32_t l_dst = get_write_ptr(cb_dst);
                for (uint32_t j = 0u; j < cnt; ++j) {
                    cb_reserve_back(cb_sc_dst, 1);
                    tq3_unpack_block(l1_kvraw + j * BH_TQ3_BLK_BYTES, l_dst + (j << 14), get_write_ptr(cb_sc_dst));
                    cb_push_back(cb_sc_dst, 1);
                }
                cb_push_back(cb_dst, n_tiles);
            } else {
                cb_reserve_back(cb_dst, n_tiles);
                uint32_t l_dst = get_write_ptr(cb_dst);
                if constexpr (MCAST_ROLE == 2u) {
                    gqa_mcast_recv(recv_sem_ptr, sender_sem_noc);
                } else {
                    for (uint32_t j = 0u; j < cnt; ++j) {
                        uint32_t sb = (max_ctx_tiles > 0u) ? ((b0 + j) % max_ctx_tiles) : (b0 + j);
                        uint32_t ld = l_dst + j * kv_8bytes;
                        for (uint32_t d = 0u; d < 8u; ++d) {
                            noc_async_read(paged_kv_noc_addr_tile(kvpt, is_v, kh, sb, d, kv_tbytes), ld + d * kv_tbytes, kv_tbytes);
                        }
                    }
                    noc_async_read_barrier();
                    if constexpr (MCAST_ROLE == 1u) {
                        gqa_mcast_send(l_dst, cnt * kv_8bytes, mx0, my0, mx1, my1, n_dests, sender_sem_ptr, valid_sem_addr, recv_sem_mcast);
                    }
                }
                cb_push_back(cb_dst, n_tiles);
            }
        };

        auto load_cur = [&](tt::CBIndex cb_dst, tt::CBIndex cb_sc_dst, uint32_t tm0, uint32_t cnt, const auto& acc) {
            uint32_t n_tiles = cnt << 3;
            if constexpr (KV_MODE == 3u) {
                if constexpr (MCAST_ROLE == 2u) {
                    gqa_mcast_recv(recv_sem_ptr, sender_sem_noc);
                } else {
                    for (uint32_t j = 0u; j < cnt; ++j) {
                        uint32_t pg = (tm0 + j) * 2u + kh;
                        noc_async_read_page(pg, acc, l1_kvraw + j * BH_TQ3_BLK_BYTES);
                    }
                    noc_async_read_barrier();
                    if constexpr (MCAST_ROLE == 1u) {
                        gqa_mcast_send(l1_kvraw, cnt * BH_TQ3_BLK_BYTES, mx0, my0, mx1, my1, n_dests, sender_sem_ptr, valid_sem_addr, recv_sem_mcast);
                    }
                }
                invalidate_l1_cache();
                cb_reserve_back(cb_dst, n_tiles);
                uint32_t l_dst = get_write_ptr(cb_dst);
                for (uint32_t j = 0u; j < cnt; ++j) {
                    cb_reserve_back(cb_sc_dst, 1);
                    tq3_unpack_block(l1_kvraw + j * BH_TQ3_BLK_BYTES, l_dst + (j << 14), get_write_ptr(cb_sc_dst));
                    cb_push_back(cb_sc_dst, 1);
                }
                cb_push_back(cb_dst, n_tiles);
            } else {
                cb_reserve_back(cb_dst, n_tiles);
                uint32_t l_dst = get_write_ptr(cb_dst);
                if constexpr (MCAST_ROLE == 2u) {
                    gqa_mcast_recv(recv_sem_ptr, sender_sem_noc);
                } else {
                    for (uint32_t j = 0u; j < cnt; ++j) {
                        uint32_t jb = (tm0 + j) * 16u + kh * 8u;
                        uint32_t ld = l_dst + j * kv_8bytes;
                        for (uint32_t d = 0u; d < 8u; ++d) {
                            noc_async_read_page(jb + d, acc, ld + d * kv_tbytes);
                        }
                    }
                    noc_async_read_barrier();
                    if constexpr (MCAST_ROLE == 1u) {
                        gqa_mcast_send(l_dst, cnt * kv_8bytes, mx0, my0, mx1, my1, n_dests, sender_sem_ptr, valid_sem_addr, recv_sem_mcast);
                    }
                }
                cb_push_back(cb_dst, n_tiles);
            }
        };

        for (uint32_t row = 0u; row * n_grp < mt_rt; ++row) {
            uint32_t tm = ((row & 1u) == 0u) ? (row * n_grp + grp_id) : (row * n_grp + (n_grp - 1u - grp_id));
            if (tm >= mt_rt) {
                continue;
            }
            uint32_t base_t = tm << 5;
            uint32_t rows_in_tm = (m_tokens > base_t) ? (m_tokens - base_t) : 0u;
            if (rows_in_tm > 32u) {
                rows_in_tm = 32u;
            }

            cb_reserve_back(cb_x, 8);
            cb_reserve_back(cb_w, 8);
            uint32_t lx = get_write_ptr(cb_x);
            uint32_t lw = get_write_ptr(cb_w);
            uint32_t q_base = tm * 256u + h * 16u;
            for (uint32_t d = 0u; d < 8u; ++d) {
                noc_async_read_page(q_base + d, s_qf, lx + (d << 11));
                noc_async_read_page(d, s_qn, lw + (d << 11));
            }
            noc_async_read_barrier();
            cb_push_back(cb_x, 8);
            cb_push_back(cb_w, 8);

            cb_reserve_back(cb_cs, 4);
            fill_rope_tiles_factored(hdr, tm, rows_in_tm, l1_rcache, cached_pt_lo, cached_pt_hi, get_write_ptr(cb_cs), s_rope);
            cb_push_back(cb_cs, 4);

            uint32_t n_sel = 0u;
            uint16_t sel_ids[64];
            if constexpr (USE_QSA != 0u) {
                if constexpr (MCAST_ROLE == 2u) {
                    gqa_mcast_recv(recv_sem_ptr, sender_sem_noc);
                } else {
                    noc_async_read_page(tm, s_sel, l1_kvraw);
                    noc_async_read_barrier();
                    if constexpr (MCAST_ROLE == 1u) {
                        gqa_mcast_send(l1_kvraw, 256u, mx0, my0, mx1, my1, n_dests, sender_sem_ptr, valid_sem_addr, recv_sem_mcast);
                    }
                }
                invalidate_l1_cache();
                const uint16_t* sp_sel = reinterpret_cast<const uint16_t*>(l1_kvraw);
                n_sel = sp_sel[0];
                if (n_sel > 64u) {
                    n_sel = 64u;
                }
                n_sel &= ~3u;
                for (uint32_t i = 0u; i < n_sel; ++i) {
                    sel_ids[i] = sp_sel[1u + i];
                }
                sp[16] = 0u;
                sp[32] = 0u;
                sp[48] = 0u;
                bh_l1_store_fence(sync_l1_addr + 192u);
                asm volatile("fence rw, rw" ::: "memory");
                sp[0] = 0x80000000u | n_sel;
                bh_l1_store_fence(sync_l1_addr);
                do {
                    invalidate_l1_cache();
                    asm volatile("fence" ::: "memory");
                } while (sp[16] == 0u || sp[32] == 0u || sp[48] == 0u);
                asm volatile("fence rw, rw" ::: "memory");
                sp[0] = 0u;
                sp[16] = 0u;
                sp[32] = 0u;
                sp[48] = 0u;
                bh_l1_store_fence(sync_l1_addr + 192u);
            }

            if (n_sel > 0u) {
                auto load_sel4 = [&](tt::CBIndex cb_dst, tt::CBIndex cb_sc_dst, uint32_t is_v, uint32_t si, const auto& cur_acc) {
                    if constexpr (KV_MODE == 3u) {
                        if constexpr (MCAST_ROLE == 2u) {
                            gqa_mcast_recv(recv_sem_ptr, sender_sem_noc);
                        } else {
                            for (uint32_t j = 0u; j < 4u; ++j) {
                                uint32_t u = sel_ids[si + j];
                                if (u < n_full_past) {
                                    uint32_t sb = (max_ctx_tiles > 0u) ? (u % max_ctx_tiles) : u;
                                    noc_async_read(paged_kv_noc_addr_tq3(kvpt, is_v, kh, sb), l1_kvraw + j * BH_TQ3_BLK_BYTES, BH_TQ3_BLK_BYTES);
                                } else {
                                    uint32_t pg = (u - n_full_past) * 2u + kh;
                                    noc_async_read_page(pg, cur_acc, l1_kvraw + j * BH_TQ3_BLK_BYTES);
                                }
                            }
                            noc_async_read_barrier();
                            if constexpr (MCAST_ROLE == 1u) {
                                gqa_mcast_send(l1_kvraw, 4u * BH_TQ3_BLK_BYTES, mx0, my0, mx1, my1, n_dests, sender_sem_ptr, valid_sem_addr, recv_sem_mcast);
                            }
                        }
                        invalidate_l1_cache();
                        cb_reserve_back(cb_dst, 32u);
                        uint32_t l_dst = get_write_ptr(cb_dst);
                        for (uint32_t j = 0u; j < 4u; ++j) {
                            cb_reserve_back(cb_sc_dst, 1u);
                            tq3_unpack_block(l1_kvraw + j * BH_TQ3_BLK_BYTES, l_dst + (j << 14), get_write_ptr(cb_sc_dst));
                            cb_push_back(cb_sc_dst, 1u);
                        }
                        cb_push_back(cb_dst, 32u);
                    } else {
                        cb_reserve_back(cb_dst, 32u);
                        uint32_t l_dst = get_write_ptr(cb_dst);
                        if constexpr (MCAST_ROLE == 2u) {
                            gqa_mcast_recv(recv_sem_ptr, sender_sem_noc);
                        } else {
                            for (uint32_t j = 0u; j < 4u; ++j) {
                                uint32_t u = sel_ids[si + j];
                                uint32_t ld = l_dst + j * kv_8bytes;
                                if (u < n_full_past) {
                                    uint32_t sb = (max_ctx_tiles > 0u) ? (u % max_ctx_tiles) : u;
                                    for (uint32_t d = 0u; d < 8u; ++d) {
                                        noc_async_read(paged_kv_noc_addr_tile(kvpt, is_v, kh, sb, d, kv_tbytes), ld + d * kv_tbytes, kv_tbytes);
                                    }
                                } else {
                                    uint32_t jb = (u - n_full_past) * 16u + kh * 8u;
                                    for (uint32_t d = 0u; d < 8u; ++d) {
                                        noc_async_read_page(jb + d, cur_acc, ld + d * kv_tbytes);
                                    }
                                }
                            }
                            noc_async_read_barrier();
                            if constexpr (MCAST_ROLE == 1u) {
                                gqa_mcast_send(l_dst, 4u * kv_8bytes, mx0, my0, mx1, my1, n_dests, sender_sem_ptr, valid_sem_addr, recv_sem_mcast);
                            }
                        }
                        cb_push_back(cb_dst, 32u);
                    }
                };
                for (uint32_t si = 0u; si < n_sel; si += 4u) {
                    load_sel4(cb_k_blk, cb_k_sc, 0u, si, s_krope);
                    load_sel4(cb_v_blk, cb_v_sc, 1u, si, s_vrot);
                }
                if (has_part_past != 0u) {
                    load_past(cb_k_1, cb_k_sc, 0u, n_full_past, 1u);
                    cb_reserve_back(cb_mask, 1);
                    fill_partial_mask(reinterpret_cast<uint16_t*>(get_write_ptr(cb_mask)), rem_past);
                    cb_push_back(cb_mask, 1);
                    load_past(cb_v_1, cb_v_sc, 1u, n_full_past, 1u);
                }
                load_cur(cb_k_1, cb_k_sc, tm, 1u, s_krope);
                cb_reserve_back(cb_mask, 1);
                fill_diag_mask(reinterpret_cast<uint16_t*>(get_write_ptr(cb_mask)), rows_in_tm, 0u, hdr);
                cb_push_back(cb_mask, 1);
                load_cur(cb_v_1, cb_v_sc, tm, 1u, s_vrot);
            } else {
                uint32_t past_b4 = n_full_past & ~3u;
                for (uint32_t blk = 0u; blk < past_b4; blk += 4u) {
                    load_past(cb_k_blk, cb_k_sc, 0u, blk, 4u);
                    load_past(cb_v_blk, cb_v_sc, 1u, blk, 4u);
                }
                for (uint32_t blk = past_b4; blk < n_past_blks; ++blk) {
                    load_past(cb_k_1, cb_k_sc, 0u, blk, 1u);
                    if (has_part_past != 0u && blk == n_full_past) {
                        cb_reserve_back(cb_mask, 1);
                        fill_partial_mask(reinterpret_cast<uint16_t*>(get_write_ptr(cb_mask)), rem_past);
                        cb_push_back(cb_mask, 1);
                    }
                    load_past(cb_v_1, cb_v_sc, 1u, blk, 1u);
                }

                uint32_t cur_b4 = tm & ~3u;
                for (uint32_t tm_k = 0u; tm_k < cur_b4; tm_k += 4u) {
                    load_cur(cb_k_blk, cb_k_sc, tm_k, 4u, s_krope);
                    load_cur(cb_v_blk, cb_v_sc, tm_k, 4u, s_vrot);
                }
                for (uint32_t tm_k = cur_b4; tm_k <= tm; ++tm_k) {
                    load_cur(cb_k_1, cb_k_sc, tm_k, 1u, s_krope);
                    if (tm_k == tm) {
                        cb_reserve_back(cb_mask, 1);
                        fill_diag_mask(reinterpret_cast<uint16_t*>(get_write_ptr(cb_mask)), rows_in_tm, 0u, hdr);
                        cb_push_back(cb_mask, 1);
                    }
                    load_cur(cb_v_1, cb_v_sc, tm_k, 1u, s_vrot);
                }
            }

            cb_reserve_back(cb_x, 8);
            uint32_t lg = get_write_ptr(cb_x);
            uint32_t g_base = tm * 256u + h * 16u + 8u;
            for (uint32_t d = 0u; d < 8u; ++d) {
                noc_async_read_page(g_base + d, s_qf, lg + (d << 11));
            }
            noc_async_read_barrier();
            cb_push_back(cb_x, 8);
        }
        noc_async_write_barrier();
        noc_async_atomic_barrier();
    } else if constexpr (MODE == 5u) {
        constexpr auto s_part_args = TensorAccessorArgs<(MODE - 5u) + 2u>();
        constexpr auto s_qf_args = TensorAccessorArgs<s_part_args.next_compile_time_args_offset()>();
        constexpr auto s_fwht_args = TensorAccessorArgs<s_qf_args.next_compile_time_args_offset()>();

        uint32_t part_addr = get_arg_val<uint32_t>(0);
        uint32_t qf_addr = get_arg_val<uint32_t>(1);
        uint32_t fwht_addr = get_arg_val<uint32_t>(2);
        uint32_t h = get_arg_val<uint32_t>(3);
        uint32_t n_splits = get_arg_val<uint32_t>(4);

        const auto s_part = TensorAccessor(s_part_args, part_addr);
        const auto s_qf = TensorAccessor(s_qf_args, qf_addr);
        const auto s_fwht = TensorAccessor(s_fwht_args, fwht_addr);

        constexpr tt::CBIndex cb_m_in = tt::CBIndex::c_0;
        constexpr tt::CBIndex cb_l_in = tt::CBIndex::c_1;
        constexpr tt::CBIndex cb_o_in = tt::CBIndex::c_2;
        constexpr tt::CBIndex cb_gate = tt::CBIndex::c_3;
        constexpr tt::CBIndex cb_fwht = tt::CBIndex::c_15;

        if constexpr (KV_MODE != 0u) {
            cb_reserve_back(cb_fwht, 2);
            uint32_t l_fw = get_write_ptr(cb_fwht);
            noc_async_read_page(0u, s_fwht, l_fw);
            noc_async_read_page(1u, s_fwht, l_fw + 2048u);
            noc_async_read_barrier();
            cb_push_back(cb_fwht, 2);
        }

        cb_reserve_back(cb_m_in, n_splits);
        uint32_t l_m = get_write_ptr(cb_m_in);
        for (uint32_t s = 0u; s < n_splits; ++s) {
            uint32_t pbase = (h * n_splits + s) * 10u;
            noc_async_read_page(pbase + 8u, s_part, l_m + (s << 11));
        }
        noc_async_read_barrier();
        cb_push_back(cb_m_in, n_splits);

        for (uint32_t s = 0u; s < n_splits; ++s) {
            uint32_t pbase = (h * n_splits + s) * 10u;
            cb_reserve_back(cb_l_in, 1);
            cb_reserve_back(cb_o_in, 8);
            uint32_t l_l = get_write_ptr(cb_l_in);
            uint32_t l_o = get_write_ptr(cb_o_in);
            noc_async_read_page(pbase + 9u, s_part, l_l);
            for (uint32_t d = 0u; d < 8u; ++d) {
                noc_async_read_page(pbase + d, s_part, l_o + (d << 11));
            }
            noc_async_read_barrier();
            cb_push_back(cb_l_in, 1);
            cb_push_back(cb_o_in, 8);
        }

        cb_reserve_back(cb_gate, 8);
        uint32_t lg = get_write_ptr(cb_gate);
        uint32_t g_base = h * 16u + 8u;
        for (uint32_t d = 0u; d < 8u; ++d) {
            noc_async_read_page(g_base + d, s_qf, lg + (d << 11));
        }
        noc_async_read_barrier();
        cb_push_back(cb_gate, 8);
    }
}

void kernel_main() {
    constexpr uint32_t mode = get_compile_time_arg_val(0);
    constexpr uint32_t mcast_role = opt_gqa_ct_arg<((mode == 0u || mode == 3u || mode == 4u) ? 1u : 0u), 1u>();
    constexpr uint32_t kv_raw = opt_gqa_ct_arg<((mode == 0u || mode == 3u || mode == 4u) ? 1u : 0u), 2u>()
        + opt_gqa_ct_arg<((mode == 1u || mode == 2u || mode == 5u) ? 1u : 0u), 1u>();
    constexpr uint32_t kv_mode = kv_raw & 15u;
    constexpr uint32_t use_qsa = (kv_raw >> 4) & 1u;
    constexpr uint32_t is_split0 = opt_gqa_ct_arg<(mode == 4u ? 1u : 0u), 3u>();
    run_gqa_reader<mode, mcast_role, kv_mode, is_split0, use_qsa>();
}
