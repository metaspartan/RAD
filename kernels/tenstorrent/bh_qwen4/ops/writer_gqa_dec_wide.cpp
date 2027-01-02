#include <cstddef>
#include <cstdint>
#include "api/dataflow/dataflow_api.h"
#include "../bh_qwen4_layout.hpp"

namespace {

struct CtrlCompactGqaW {
    uint32_t m_tokens;
    uint32_t pos0;
    uint32_t kv_len;
    uint32_t is_tree;
    uint32_t n_acc_prev;
    uint32_t ssm_in_slot;
    uint32_t ssm_out_slot;
    uint32_t ctrl_flags;
    uint32_t pad_hdr[8];
    uint32_t pos_pad[8];
    int32_t pos_ids[32];
    uint32_t pos_tail[8];
    uint32_t anc_pad[8];
    uint64_t anc_mask[12];
    uint32_t seq_pad[8];
    uint32_t row_seq[8];
    uint32_t l1_one;
};

static_assert(offsetof(CtrlCompactGqaW, pos_ids) == 96u, "pos_ids offset");
static_assert(offsetof(CtrlCompactGqaW, anc_mask) == 288u, "anc_mask offset");
static_assert(offsetof(CtrlCompactGqaW, row_seq) == 416u, "row_seq offset");
static_assert(sizeof(CtrlCompactGqaW) <= 512u, "CtrlCompactGqaW size");

FORCE_INLINE void gdw_fence(uint32_t addr) {
    const uint32_t v = *reinterpret_cast<const volatile uint32_t*>(addr);
    asm volatile("addi zero, %0, 0" :: "r"(v) : "memory");
}

FORCE_INLINE void gdw_sem_reset0(volatile tt_l1_ptr uint32_t* p) {
    noc_semaphore_set(p, 0u);
    const uint32_t f = *p;
    asm volatile("addi zero, %0, 0" :: "r"(f) : "memory");
}

FORCE_INLINE uint64_t gdw_core_noc(uint32_t xy, uint32_t l1_addr) {
    return get_noc_addr(xy >> 8, xy & 0xFFu, l1_addr);
}

FORCE_INLINE uint64_t gdw_mcast_noc_w(uint32_t min_x, uint32_t min_y, uint32_t max_x, uint32_t max_y, uint32_t l1_addr) {
    return (noc_index == 0u) ? get_noc_multicast_addr(min_x, min_y, max_x, max_y, l1_addr)
                             : get_noc_multicast_addr(max_x, max_y, min_x, min_y, l1_addr);
}

FORCE_INLINE void gdw_mcast_write_w(uint32_t src, uint64_t dst, uint32_t bytes, uint32_t dests) {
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

static inline void zero_tile32_rows_from_w(uint32_t tile_addr, uint32_t start_row) {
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

FORCE_INLINE uint32_t tile32_elem_off_w(uint32_t r, uint32_t c) {
    uint32_t face = ((r >> 4) << 1) | (c >> 4);
    return (face << 8) + ((r & 15u) << 4) + (c & 15u);
}

FORCE_INLINE uint32_t tile8_elem_off_w(uint32_t r, uint32_t c) {
    return ((c >> 4) << 7) + (r << 4) + (c & 15u);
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

static inline void copy_tile8_row_to_tile32_w(uint32_t src_512, uint32_t sr, uint32_t dst_2048, uint32_t dr) {
    const uint32_t* s0 = reinterpret_cast<const uint32_t*>(src_512) + (sr << 3);
    const uint32_t* s1 = s0 + 64u;
    uint32_t df = (dr >> 4) << 1;
    uint32_t dr16 = dr & 15u;
    uint32_t* d0 = reinterpret_cast<uint32_t*>(dst_2048) + (df << 7) + (dr16 << 3);
    uint32_t* d1 = reinterpret_cast<uint32_t*>(dst_2048) + ((df + 1u) << 7) + (dr16 << 3);
    for (uint32_t c = 0u; c < 8u; ++c) {
        d0[c] = s0[c];
        d1[c] = s1[c];
    }
}

static inline void copy_tile8_row_to_tile8_w(uint32_t src_512, uint32_t sr, uint32_t dst_512, uint32_t dr) {
    const uint32_t* s0 = reinterpret_cast<const uint32_t*>(src_512) + (sr << 3);
    const uint32_t* s1 = s0 + 64u;
    uint32_t* d0 = reinterpret_cast<uint32_t*>(dst_512) + (dr << 3);
    uint32_t* d1 = d0 + 64u;
    for (uint32_t c = 0u; c < 8u; ++c) {
        d0[c] = s0[c];
        d1[c] = s1[c];
    }
}

static inline void copy_tile16_row_to_tile8_w(uint32_t src_1024, uint32_t sr, uint32_t dst_512, uint32_t dr) {
    const uint32_t* s0 = reinterpret_cast<const uint32_t*>(src_1024) + (sr << 3);
    const uint32_t* s1 = s0 + 128u;
    uint32_t* d0 = reinterpret_cast<uint32_t*>(dst_512) + (dr << 3);
    uint32_t* d1 = d0 + 64u;
    for (uint32_t c = 0u; c < 8u; ++c) {
        d0[c] = s0[c];
        d1[c] = s1[c];
    }
}

static inline void copy_tile32_row_to_tile8_w(uint32_t src_2048, uint32_t sr, uint32_t dst_512, uint32_t dr) {
    uint32_t sf = (sr >> 4) << 1;
    uint32_t sr16 = sr & 15u;
    const uint32_t* s0 = reinterpret_cast<const uint32_t*>(src_2048) + (sf << 7) + (sr16 << 3);
    const uint32_t* s1 = reinterpret_cast<const uint32_t*>(src_2048) + ((sf + 1u) << 7) + (sr16 << 3);
    uint32_t* d0 = reinterpret_cast<uint32_t*>(dst_512) + (dr << 3);
    uint32_t* d1 = d0 + 64u;
    for (uint32_t c = 0u; c < 8u; ++c) {
        d0[c] = s0[c];
        d1[c] = s1[c];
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

static inline void zero_bfp4_row_w(uint8_t* dst, uint32_t dst_r) {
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

static __attribute__((noinline)) void tq3_pack_row_w(
    uint32_t l1_tiles_8,
    uint32_t l1_sigma,
    uint32_t src_r,
    uint8_t* dst_rec
) {
    uint16_t sc = reinterpret_cast<const uint16_t*>(l1_sigma)[tile32_elem_off_w(src_r, 0u)];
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

static __attribute__((noinline)) void pack_bf16_32_to_bfp8_32_rows(uint32_t src_2048, uint32_t dst_1088, uint32_t valid_rows) {
    zero_bytes_u32_w(dst_1088, 1088u);
    const uint16_t* s = reinterpret_cast<const uint16_t*>(src_2048);
    uint8_t* d = reinterpret_cast<uint8_t*>(dst_1088);
    const uint32_t n_faces = (valid_rows > 16u) ? 4u : 2u;
    for (uint32_t f = 0u; f < n_faces; ++f) {
        const uint32_t r_lim = (f < 2u) ? ((valid_rows < 16u) ? valid_rows : 16u) : (valid_rows - 16u);
        const uint16_t* sf = s + (f << 8);
        uint8_t* ep = d + (f << 4);
        uint8_t* mp = d + 64u + (f << 8);
        for (uint32_t r = 0u; r < r_lim; ++r) {
            const uint16_t* sr = sf + (r << 4);
            uint8_t* mr = mp + (r << 4);
            uint32_t max_e = 0u;
            for (uint32_t c = 0u; c < 16u; ++c) {
                uint32_t e = (sr[c] >> 7) & 0xFFu;
                if (e > max_e) {
                    max_e = e;
                }
            }
            ep[r] = static_cast<uint8_t>(max_e);
            if (max_e != 0u) {
                for (uint32_t c = 0u; c < 16u; ++c) {
                    uint16_t u = sr[c];
                    uint32_t e = (u >> 7) & 0xFFu;
                    if (e != 0u) {
                        uint32_t sh = max_e - e;
                        if (sh < 8u) {
                            uint32_t mant = (0x80u | (u & 0x7Fu)) >> (sh + 1u);
                            if (mant > 0x7Fu) {
                                mant = 0x7Fu;
                            }
                            uint32_t sgn = (u & 0x8000u) >> 8;
                            mr[c] = static_cast<uint8_t>(mant ? (sgn | mant) : 0u);
                        }
                    }
                }
            }
        }
    }
    gdw_fence(dst_1088 + 1084u);
}

static inline uint64_t paged_kv_noc_tile_w(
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

static inline uint64_t paged_kv_noc_tq3_w(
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

static inline uint64_t paged_kv_noc_tile_slab_w(
    uint32_t slab_addr,
    uint32_t kh,
    uint32_t local_blk,
    uint32_t d,
    uint32_t tile_bytes
) {
    uint32_t off = ((kh << 7) + local_blk) * tile_bytes;
    return get_noc_addr_from_bank_id<true>(d, slab_addr + off);
}

static inline uint64_t paged_kv_noc_tq3_slab_w(
    uint32_t slab_addr,
    uint32_t kh,
    uint32_t local_blk
) {
    uint32_t page_id = (kh << 7) + local_blk;
    uint32_t bank_id = page_id & 7u;
    uint32_t off = (page_id >> 3) * BH_TQ3_BLK_BYTES;
    return get_noc_addr_from_bank_id<true>(bank_id, slab_addr + off);
}

template <uint32_t KV_MODE>
static __attribute__((noinline)) void write_kv_rows_batch_w(
    const uint32_t* slab_addrs,
    const uint32_t* local_blks,
    const uint32_t* dst_rows,
    uint32_t m_tokens,
    uint32_t kh,
    uint32_t l1_src,
    uint32_t l1_stage,
    uint32_t max_batch
) {
    constexpr uint32_t tbytes = (KV_MODE == 4u) ? BH_TILE_BFP4 : BH_TILE_BF16;
    constexpr uint32_t blk_b = (KV_MODE == 3u) ? BH_TQ3_BLK_BYTES : (8u * tbytes);
    uint32_t r0 = 0u;
    while (r0 < m_tokens) {
        uint32_t cnt = m_tokens - r0;
        if (cnt > max_batch) {
            cnt = max_batch;
        }
        bool any_rd = false;
        for (uint32_t j = 0u; j < cnt; ++j) {
            uint32_t r = r0 + j;
            uint32_t dst_addr = l1_stage + j * blk_b;
            if (dst_rows[r] != 0u) {
                any_rd = true;
                if constexpr (KV_MODE == 3u) {
                    noc_async_read(paged_kv_noc_tq3_slab_w(slab_addrs[r], kh, local_blks[r]), dst_addr, BH_TQ3_BLK_BYTES);
                } else {
                    for (uint32_t d = 0u; d < 8u; ++d) {
                        noc_async_read(paged_kv_noc_tile_slab_w(slab_addrs[r], kh, local_blks[r], d, tbytes), dst_addr + d * tbytes, tbytes);
                    }
                }
            }
        }
        for (uint32_t j = 0u; j < cnt; ++j) {
            uint32_t r = r0 + j;
            if (dst_rows[r] == 0u) {
                zero_bytes_u32_w(l1_stage + j * blk_b, blk_b);
            }
        }
        if (any_rd) {
            noc_async_read_barrier();
            invalidate_l1_cache();
        }
        for (uint32_t j = 0u; j < cnt; ++j) {
            uint32_t r = r0 + j;
            uint32_t dst_addr = l1_stage + j * blk_b;
            uint32_t dr = dst_rows[r];
            if constexpr (KV_MODE == 3u) {
                copy_bytes_u32_w(l1_src + r * 100u, dst_addr + dr * 100u, 100u);
            } else {
                for (uint32_t d = 0u; d < 8u; ++d) {
                    if constexpr (KV_MODE == 4u) {
                        copy_bfp4_row_w(
                            reinterpret_cast<const uint8_t*>(l1_src + d * tbytes),
                            r,
                            reinterpret_cast<uint8_t*>(dst_addr + d * tbytes),
                            dr);
                    } else {
                        copy_tile_row_w(
                            reinterpret_cast<const uint16_t*>(l1_src + d * tbytes),
                            r,
                            reinterpret_cast<uint16_t*>(dst_addr + d * tbytes),
                            dr);
                    }
                }
            }
        }
        gdw_fence(l1_stage + cnt * blk_b - 4u);
        for (uint32_t j = 0u; j < cnt; ++j) {
            uint32_t r = r0 + j;
            uint32_t dst_addr = l1_stage + j * blk_b;
            if constexpr (KV_MODE == 3u) {
                noc_async_write(dst_addr, paged_kv_noc_tq3_slab_w(slab_addrs[r], kh, local_blks[r]), BH_TQ3_BLK_BYTES);
            } else {
                for (uint32_t d = 0u; d < 8u; ++d) {
                    noc_async_write(dst_addr + d * tbytes, paged_kv_noc_tile_slab_w(slab_addrs[r], kh, local_blks[r], d, tbytes), tbytes);
                }
            }
        }
        noc_async_write_barrier();
        r0 += cnt;
    }
}

template <uint32_t KV_MODE>
static __attribute__((noinline)) void write_kv_seq_to_paged_w(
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
            noc_async_write(l1_src, paged_kv_noc_tq3_w(kvpt, is_v, kh, slot0 >> 5), BH_TQ3_BLK_BYTES);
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
                    gdw_fence(l1_tmp + BH_TQ3_BLK_BYTES - 4u);
                    noc_async_write(l1_tmp, paged_kv_noc_tq3_w(kvpt, is_v, kh, open_blk), BH_TQ3_BLK_BYTES);
                    noc_async_write_barrier();
                }
                open_blk = dst_blk;
                if (dst_r == 0u) {
                    zero_bytes_u32_w(l1_tmp, BH_TQ3_BLK_BYTES);
                } else {
                    noc_async_read(paged_kv_noc_tq3_w(kvpt, is_v, kh, dst_blk), l1_tmp, BH_TQ3_BLK_BYTES);
                    noc_async_read_barrier();
                    invalidate_l1_cache();
                }
            }
            copy_bytes_u32_w(l1_src + r * 100u, l1_tmp + dst_r * 100u, 100u);
        }
        if (open_blk != 0xFFFFFFFFu) {
            gdw_fence(l1_tmp + BH_TQ3_BLK_BYTES - 4u);
            noc_async_write(l1_tmp, paged_kv_noc_tq3_w(kvpt, is_v, kh, open_blk), BH_TQ3_BLK_BYTES);
            noc_async_write_barrier();
        }
    } else {
        constexpr uint32_t tbytes = (KV_MODE == 4u) ? BH_TILE_BFP4 : BH_TILE_BF16;
        if ((abs0 & 31u) == 0u) {
            uint32_t slot0 = (max_ctx > 0u) ? (abs0 % max_ctx) : abs0;
            uint32_t dst_blk = slot0 >> 5;
            for (uint32_t d = 0u; d < 8u; ++d) {
                noc_async_write(l1_src + d * tbytes, paged_kv_noc_tile_w(kvpt, is_v, kh, dst_blk, d, tbytes), tbytes);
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
                    gdw_fence(l1_tmp + 8u * tbytes - 4u);
                    for (uint32_t d = 0u; d < 8u; ++d) {
                        noc_async_write(l1_tmp + d * tbytes, paged_kv_noc_tile_w(kvpt, is_v, kh, open_blk, d, tbytes), tbytes);
                    }
                    noc_async_write_barrier();
                }
                open_blk = dst_blk;
                if (dst_r == 0u) {
                    zero_bytes_u32_w(l1_tmp, 8u * tbytes);
                } else {
                    for (uint32_t d = 0u; d < 8u; ++d) {
                        noc_async_read(paged_kv_noc_tile_w(kvpt, is_v, kh, dst_blk, d, tbytes), l1_tmp + d * tbytes, tbytes);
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
            gdw_fence(l1_tmp + 8u * tbytes - 4u);
            for (uint32_t d = 0u; d < 8u; ++d) {
                noc_async_write(l1_tmp + d * tbytes, paged_kv_noc_tile_w(kvpt, is_v, kh, open_blk, d, tbytes), tbytes);
            }
            noc_async_write_barrier();
        }
    }
}

template <uint32_t KV_MODE>
static __attribute__((noinline)) void write_kv_pairs_batch_w(
    const uint32_t* slab0,
    const uint32_t* blk0,
    const uint32_t* dr0,
    const uint32_t* slab1,
    const uint32_t* blk1,
    uint32_t n_seqs,
    uint32_t kh,
    uint32_t l1_src,
    uint32_t l1_stage,
    uint32_t max_batch
) {
    constexpr uint32_t tbytes = (KV_MODE == 4u) ? BH_TILE_BFP4 : BH_TILE_BF16;
    constexpr uint32_t blk_b = (KV_MODE == 3u) ? BH_TQ3_BLK_BYTES : (8u * tbytes);
    uint32_t s0 = 0u;
    while (s0 < n_seqs) {
        uint32_t cnt = n_seqs - s0;
        if (cnt > max_batch) {
            cnt = max_batch;
        }
        bool any_rd = false;
        for (uint32_t j = 0u; j < cnt; ++j) {
            uint32_t si = s0 + j;
            uint32_t dst_addr = l1_stage + j * blk_b;
            if (dr0[si] != 0u) {
                any_rd = true;
                if constexpr (KV_MODE == 3u) {
                    noc_async_read(paged_kv_noc_tq3_slab_w(slab0[si], kh, blk0[si]), dst_addr, BH_TQ3_BLK_BYTES);
                } else {
                    for (uint32_t d = 0u; d < 8u; ++d) {
                        noc_async_read(paged_kv_noc_tile_slab_w(slab0[si], kh, blk0[si], d, tbytes), dst_addr + d * tbytes, tbytes);
                    }
                }
            }
        }
        for (uint32_t j = 0u; j < cnt; ++j) {
            uint32_t si = s0 + j;
            if (dr0[si] == 0u) {
                zero_bytes_u32_w(l1_stage + j * blk_b, blk_b);
            }
        }
        if (any_rd) {
            noc_async_read_barrier();
            invalidate_l1_cache();
        }
        for (uint32_t j = 0u; j < cnt; ++j) {
            uint32_t si = s0 + j;
            uint32_t r_a = si << 1;
            uint32_t dst_addr = l1_stage + j * blk_b;
            uint32_t dr = dr0[si];
            if constexpr (KV_MODE == 3u) {
                copy_bytes_u32_w(l1_src + r_a * 100u, dst_addr + dr * 100u, 100u);
                if (dr < 31u) {
                    copy_bytes_u32_w(l1_src + (r_a + 1u) * 100u, dst_addr + (dr + 1u) * 100u, 100u);
                }
            } else {
                for (uint32_t d = 0u; d < 8u; ++d) {
                    if constexpr (KV_MODE == 4u) {
                        copy_bfp4_row_w(
                            reinterpret_cast<const uint8_t*>(l1_src + d * tbytes),
                            r_a,
                            reinterpret_cast<uint8_t*>(dst_addr + d * tbytes),
                            dr);
                        if (dr < 31u) {
                            copy_bfp4_row_w(
                                reinterpret_cast<const uint8_t*>(l1_src + d * tbytes),
                                r_a + 1u,
                                reinterpret_cast<uint8_t*>(dst_addr + d * tbytes),
                                dr + 1u);
                        }
                    } else {
                        copy_tile_row_w(
                            reinterpret_cast<const uint16_t*>(l1_src + d * tbytes),
                            r_a,
                            reinterpret_cast<uint16_t*>(dst_addr + d * tbytes),
                            dr);
                        if (dr < 31u) {
                            copy_tile_row_w(
                                reinterpret_cast<const uint16_t*>(l1_src + d * tbytes),
                                r_a + 1u,
                                reinterpret_cast<uint16_t*>(dst_addr + d * tbytes),
                                dr + 1u);
                        }
                    }
                }
            }
        }
        gdw_fence(l1_stage + cnt * blk_b - 4u);
        for (uint32_t j = 0u; j < cnt; ++j) {
            uint32_t si = s0 + j;
            uint32_t dst_addr = l1_stage + j * blk_b;
            if constexpr (KV_MODE == 3u) {
                noc_async_write(dst_addr, paged_kv_noc_tq3_slab_w(slab0[si], kh, blk0[si]), BH_TQ3_BLK_BYTES);
            } else {
                for (uint32_t d = 0u; d < 8u; ++d) {
                    noc_async_write(dst_addr + d * tbytes, paged_kv_noc_tile_slab_w(slab0[si], kh, blk0[si], d, tbytes), tbytes);
                }
            }
        }
        noc_async_write_barrier();
        s0 += cnt;
    }
    for (uint32_t si = 0u; si < n_seqs; ++si) {
        if (dr0[si] != 31u) {
            continue;
        }
        uint32_t r_d = (si << 1) + 1u;
        zero_bytes_u32_w(l1_stage, blk_b);
        if constexpr (KV_MODE == 3u) {
            copy_bytes_u32_w(l1_src + r_d * 100u, l1_stage, 100u);
        } else {
            for (uint32_t d = 0u; d < 8u; ++d) {
                if constexpr (KV_MODE == 4u) {
                    copy_bfp4_row_w(
                        reinterpret_cast<const uint8_t*>(l1_src + d * tbytes),
                        r_d,
                        reinterpret_cast<uint8_t*>(l1_stage + d * tbytes),
                        0u);
                } else {
                    copy_tile_row_w(
                        reinterpret_cast<const uint16_t*>(l1_src + d * tbytes),
                        r_d,
                        reinterpret_cast<uint16_t*>(l1_stage + d * tbytes),
                        0u);
                }
            }
        }
        gdw_fence(l1_stage + blk_b - 4u);
        if constexpr (KV_MODE == 3u) {
            noc_async_write(l1_stage, paged_kv_noc_tq3_slab_w(slab1[si], kh, blk1[si]), BH_TQ3_BLK_BYTES);
        } else {
            for (uint32_t d = 0u; d < 8u; ++d) {
                noc_async_write(l1_stage + d * tbytes, paged_kv_noc_tile_slab_w(slab1[si], kh, blk1[si], d, tbytes), tbytes);
            }
        }
        noc_async_write_barrier();
    }
}

template <uint32_t KV_MODE>
static __attribute__((noinline)) void write_kv_spec_batch_w(
    const uint32_t* slab0,
    const uint32_t* blk0,
    const uint32_t* dr0,
    const uint32_t* slab1,
    const uint32_t* blk1,
    const uint32_t* unit_off,
    const uint32_t* unit_k,
    uint32_t n_seqs,
    uint32_t kh,
    uint32_t l1_src,
    uint32_t l1_stage,
    uint32_t max_batch
) {
    constexpr uint32_t tbytes = (KV_MODE == 4u) ? BH_TILE_BFP4 : BH_TILE_BF16;
    constexpr uint32_t blk_b = (KV_MODE == 3u) ? BH_TQ3_BLK_BYTES : (8u * tbytes);
    uint32_t s0 = 0u;
    while (s0 < n_seqs) {
        uint32_t cnt = n_seqs - s0;
        if (cnt > max_batch) {
            cnt = max_batch;
        }
        bool any_rd = false;
        for (uint32_t j = 0u; j < cnt; ++j) {
            uint32_t si = s0 + j;
            uint32_t dst_addr = l1_stage + j * blk_b;
            if (dr0[si] != 0u) {
                any_rd = true;
                if constexpr (KV_MODE == 3u) {
                    noc_async_read(paged_kv_noc_tq3_slab_w(slab0[si], kh, blk0[si]), dst_addr, BH_TQ3_BLK_BYTES);
                } else {
                    for (uint32_t d = 0u; d < 8u; ++d) {
                        noc_async_read(paged_kv_noc_tile_slab_w(slab0[si], kh, blk0[si], d, tbytes), dst_addr + d * tbytes, tbytes);
                    }
                }
            }
        }
        for (uint32_t j = 0u; j < cnt; ++j) {
            uint32_t si = s0 + j;
            if (dr0[si] == 0u) {
                zero_bytes_u32_w(l1_stage + j * blk_b, blk_b);
            }
        }
        if (any_rd) {
            noc_async_read_barrier();
            invalidate_l1_cache();
        }
        for (uint32_t j = 0u; j < cnt; ++j) {
            uint32_t si = s0 + j;
            uint32_t r_a = unit_off[si];
            uint32_t ku = unit_k[si];
            uint32_t dst_addr = l1_stage + j * blk_b;
            uint32_t dr = dr0[si];
            uint32_t n_first = (dr + ku <= 32u) ? ku : (32u - dr);
            for (uint32_t st = 0u; st < n_first; ++st) {
                if constexpr (KV_MODE == 3u) {
                    copy_bytes_u32_w(l1_src + (r_a + st) * 100u, dst_addr + (dr + st) * 100u, 100u);
                } else {
                    for (uint32_t d = 0u; d < 8u; ++d) {
                        if constexpr (KV_MODE == 4u) {
                            copy_bfp4_row_w(
                                reinterpret_cast<const uint8_t*>(l1_src + d * tbytes),
                                r_a + st,
                                reinterpret_cast<uint8_t*>(dst_addr + d * tbytes),
                                dr + st);
                        } else {
                            copy_tile_row_w(
                                reinterpret_cast<const uint16_t*>(l1_src + d * tbytes),
                                r_a + st,
                                reinterpret_cast<uint16_t*>(dst_addr + d * tbytes),
                                dr + st);
                        }
                    }
                }
            }
        }
        gdw_fence(l1_stage + cnt * blk_b - 4u);
        for (uint32_t j = 0u; j < cnt; ++j) {
            uint32_t si = s0 + j;
            uint32_t dst_addr = l1_stage + j * blk_b;
            if constexpr (KV_MODE == 3u) {
                noc_async_write(dst_addr, paged_kv_noc_tq3_slab_w(slab0[si], kh, blk0[si]), BH_TQ3_BLK_BYTES);
            } else {
                for (uint32_t d = 0u; d < 8u; ++d) {
                    noc_async_write(dst_addr + d * tbytes, paged_kv_noc_tile_slab_w(slab0[si], kh, blk0[si], d, tbytes), tbytes);
                }
            }
        }
        noc_async_write_barrier();
        s0 += cnt;
    }
    for (uint32_t si = 0u; si < n_seqs; ++si) {
        uint32_t dr = dr0[si];
        uint32_t ku = unit_k[si];
        if (dr + ku <= 32u) {
            continue;
        }
        uint32_t n_first = 32u - dr;
        uint32_t n_rem = ku - n_first;
        uint32_t r_base = unit_off[si] + n_first;
        zero_bytes_u32_w(l1_stage, blk_b);
        for (uint32_t st = 0u; st < n_rem; ++st) {
            if constexpr (KV_MODE == 3u) {
                copy_bytes_u32_w(l1_src + (r_base + st) * 100u, l1_stage + st * 100u, 100u);
            } else {
                for (uint32_t d = 0u; d < 8u; ++d) {
                    if constexpr (KV_MODE == 4u) {
                        copy_bfp4_row_w(
                            reinterpret_cast<const uint8_t*>(l1_src + d * tbytes),
                            r_base + st,
                            reinterpret_cast<uint8_t*>(l1_stage + d * tbytes),
                            st);
                    } else {
                        copy_tile_row_w(
                            reinterpret_cast<const uint16_t*>(l1_src + d * tbytes),
                            r_base + st,
                            reinterpret_cast<uint16_t*>(l1_stage + d * tbytes),
                            st);
                    }
                }
            }
        }
        gdw_fence(l1_stage + blk_b - 4u);
        if constexpr (KV_MODE == 3u) {
            noc_async_write(l1_stage, paged_kv_noc_tq3_slab_w(slab1[si], kh, blk1[si]), BH_TQ3_BLK_BYTES);
        } else {
            for (uint32_t d = 0u; d < 8u; ++d) {
                noc_async_write(l1_stage + d * tbytes, paged_kv_noc_tile_slab_w(slab1[si], kh, blk1[si], d, tbytes), tbytes);
            }
        }
        noc_async_write_barrier();
    }
}

static inline uint32_t gdw_lut_byte_w(const uint32_t* lut, uint32_t idx) {
    return (lut[idx >> 2] >> ((idx & 3u) << 3)) & 0xFFu;
}

static inline uint32_t gdw_packed_xy_from_s_w(
    uint32_t kh,
    uint32_t idx,
    uint32_t gx,
    uint32_t half_y,
    const uint32_t* px_lut,
    const uint32_t* py_lut
) {
    uint32_t lx = idx % gx;
    uint32_t ly = kh * half_y + (idx / gx);
    return (gdw_lut_byte_w(px_lut, lx) << 8) | gdw_lut_byte_w(py_lut, ly);
}

}

void kernel_main() {
    constexpr uint32_t KV_MODE = get_compile_time_arg_val(0);
    constexpr uint32_t S_HALF = get_compile_time_arg_val(1);
    constexpr uint32_t OUT_BFP8 = get_compile_time_arg_val(2);
    constexpr uint32_t PAIR_MODE = get_compile_time_arg_val(3);

    constexpr auto s_out_args = TensorAccessorArgs<4>();
    constexpr auto s_qf_args = TensorAccessorArgs<s_out_args.next_compile_time_args_offset()>();
    constexpr auto s_kvpt_args = TensorAccessorArgs<s_qf_args.next_compile_time_args_offset()>();
    constexpr auto s_krope_args = TensorAccessorArgs<s_kvpt_args.next_compile_time_args_offset()>();
    constexpr auto s_vrot_args = TensorAccessorArgs<s_krope_args.next_compile_time_args_offset()>();

    const uint32_t gx = get_common_arg_val<uint32_t>(12);
    const uint32_t half_y = get_common_arg_val<uint32_t>(13);
    const uint32_t lx = get_absolute_logical_x();
    const uint32_t ly = get_absolute_logical_y();
    const uint32_t kh = ly / half_y;
    if (kh >= 2u) {
        return;
    }
    const uint32_t s = (ly - kh * half_y) * gx + lx;

    const uint32_t out_addr = get_common_arg_val<uint32_t>(0);
    const uint32_t qf_addr = get_common_arg_val<uint32_t>(1);
    const uint32_t kvpt_addr = get_common_arg_val<uint32_t>(2);
    const uint32_t max_ctx = get_common_arg_val<uint32_t>(3);
    const uint32_t gqa_li = get_common_arg_val<uint32_t>(4);
    const uint32_t n_gqa_layers = get_common_arg_val<uint32_t>(5);
    const uint32_t sync_l1_addr = get_common_arg_val<uint32_t>(6);
    const uint32_t sem_kv_cur_addr = get_semaphore(get_common_arg_val<uint32_t>(7));
    const uint32_t sem_kv_wr_go_addr = get_semaphore(get_common_arg_val<uint32_t>(8));
    const uint32_t sem_part_addr = get_semaphore(get_common_arg_val<uint32_t>(9));
    const uint32_t krope_addr = get_common_arg_val<uint32_t>(10);
    const uint32_t vrot_addr = get_common_arg_val<uint32_t>(11);
    uint32_t px_lut[4];
    uint32_t py_lut[4];
    for (uint32_t i = 0u; i < 4u; ++i) {
        px_lut[i] = get_common_arg_val<uint32_t>(14u + i);
        py_lut[i] = get_common_arg_val<uint32_t>(18u + i);
    }
    uint32_t red_xy[8];
    for (uint32_t d = 0u; d < 8u; ++d) {
        red_xy[d] = gdw_packed_xy_from_s_w(kh, d, gx, half_y, px_lut, py_lut);
    }
    const uint32_t root_xy = red_xy[0];
    (void)krope_addr;
    (void)vrot_addr;
    (void)s_krope_args;
    (void)s_vrot_args;

    const auto s_out = TensorAccessor(s_out_args, out_addr);
    const auto s_qf = TensorAccessor(s_qf_args, qf_addr);
    const auto s_kvpt = TensorAccessor(s_kvpt_args, kvpt_addr);

    constexpr tt::CBIndex cb_ctrl = tt::CBIndex::c_10;
    constexpr tt::CBIndex cb_kvpt = tt::CBIndex::c_11;
    constexpr tt::CBIndex cb_kv_raw = tt::CBIndex::c_13;
    constexpr tt::CBIndex cb_kv_cur = tt::CBIndex::c_14;
    constexpr tt::CBIndex cb_gate = tt::CBIndex::c_15;
    constexpr tt::CBIndex cb_part_o = tt::CBIndex::c_16;
    constexpr tt::CBIndex cb_part_ml = tt::CBIndex::c_17;
    constexpr tt::CBIndex cb_out_o = tt::CBIndex::c_18;
    constexpr tt::CBIndex cb_out_ml = tt::CBIndex::c_19;
    constexpr tt::CBIndex cb_kv_out = tt::CBIndex::c_21;
    constexpr tt::CBIndex cb_sc_out = tt::CBIndex::c_22;
    constexpr tt::CBIndex cb_red_o = tt::CBIndex::c_23;
    constexpr tt::CBIndex cb_red_w = tt::CBIndex::c_31;

    constexpr uint32_t kv_tbytes = (KV_MODE == 4u) ? BH_TILE_BFP4 : BH_TILE_BF16;
    constexpr uint32_t blk_bytes = (KV_MODE == 3u) ? BH_TQ3_BLK_BYTES : (8u * kv_tbytes);

    volatile uint32_t* sp = reinterpret_cast<volatile uint32_t*>(sync_l1_addr);
    uint32_t v;
    do {
        asm volatile("fence" ::: "memory");
        v = sp[0];
    } while (v == 0u);
    asm volatile("fence" ::: "memory");
    const uint32_t m_tokens = sp[1];
    const uint32_t is_multi_seq = (PAIR_MODE != 0u) ? 1u : sp[2];
    const uint32_t n_units = (PAIR_MODE == 2u) ? sp[2] : ((PAIR_MODE == 1u) ? (m_tokens >> 1) : m_tokens);
    const uint32_t total_parts_expected = sp[3];
    const uint32_t my_any_work = sp[4];
    const uint32_t sp7 = sp[7];
    const uint32_t my_r = sp7 >> 16;
    const uint32_t my_sub = sp7 & 0xFFFFu;
    uint32_t unit_off[16];
    uint32_t unit_k[16];
    uint32_t unit_seq[16];
    uint32_t row_unit[32];
    if constexpr (PAIR_MODE == 2u) {
        for (uint32_t u = 0u; u < n_units; ++u) {
            uint32_t pk = (u < 8u) ? sp[8u + u] : sp[33u + (u - 8u)];
            unit_seq[u] = (pk >> 16) & 0xFu;
            unit_off[u] = (pk >> 8) & 0xFFu;
            unit_k[u] = pk & 0xFFu;
            for (uint32_t st = 0u; st < unit_k[u]; ++st) {
                uint32_t rr = unit_off[u] + st;
                if (rr < 32u) {
                    row_unit[rr] = u;
                }
            }
        }
    } else if constexpr (PAIR_MODE == 1u) {
        for (uint32_t u = 0u; u < n_units; ++u) {
            unit_off[u] = u << 1;
            unit_k[u] = 2u;
            unit_seq[u] = 0u;
        }
    } else {
        for (uint32_t u = 0u; u < n_units; ++u) {
            unit_off[u] = u;
            unit_k[u] = 1u;
            unit_seq[u] = 0u;
        }
    }
    uint32_t row_n_act[16];
    if (is_multi_seq == 0u) {
        row_n_act[0] = sp7;
    } else {
        for (uint32_t r = 0u; r < n_units; ++r) {
            row_n_act[r] = (r < 8u) ? sp[20u + r] : sp[49u + (r - 8u)];
        }
    }
    sp[64] = 1u;
    gdw_fence(sync_l1_addr + 256u);

    invalidate_l1_cache();
    const CtrlCompactGqaW* hdr = reinterpret_cast<const CtrlCompactGqaW*>(get_write_ptr(cb_ctrl));
    const uint32_t l1_kvcur = get_write_ptr(cb_kv_cur);
    const uint32_t l1_part_o_base = get_write_ptr(cb_part_o);
    const uint32_t l1_part_ml_base = get_write_ptr(cb_part_ml);

    if constexpr (KV_MODE != 3u) {
        if (s < 8u) {
            const uint32_t d = s;
            const uint32_t l1_scratch = get_write_ptr(cb_kv_raw);
            for (uint32_t sub = 0u; sub < 8u; ++sub) {
                const uint32_t h = (kh << 3) + sub;
                const uint64_t g_noc = s_qf.get_noc_addr((h << 4) + 8u + d);
                if constexpr (PAIR_MODE == 2u) {
                    noc_async_read_one_packet(g_noc, l1_scratch + (sub << 11), 2048u);
                } else if constexpr (PAIR_MODE == 1u) {
                    noc_async_read_one_packet(g_noc, l1_scratch + (sub << 10), 1024u);
                } else {
                    const uint32_t dst_512 = l1_scratch + (sub << 9);
                    noc_async_read_one_packet(g_noc, dst_512, 256u);
                    noc_async_read_one_packet(g_noc + 512u, dst_512 + 256u, 256u);
                }
            }
            noc_async_read_barrier();
            invalidate_l1_cache();

            cb_reserve_back(cb_gate, m_tokens);
            const uint32_t l_gate = get_write_ptr(cb_gate);
            for (uint32_t r = 0u; r < m_tokens; ++r) {
                for (uint32_t sub = 0u; sub < 8u; ++sub) {
                    if constexpr (PAIR_MODE == 2u) {
                        copy_tile32_row_to_tile8_w(l1_scratch + (sub << 11), r, l_gate + (r << 9), sub);
                    } else if constexpr (PAIR_MODE == 1u) {
                        copy_tile16_row_to_tile8_w(l1_scratch + (sub << 10), r, l_gate + (r << 9), sub);
                    } else {
                        copy_tile8_row_to_tile8_w(l1_scratch + (sub << 9), r, l_gate + (r << 9), sub);
                    }
                }
            }
            gdw_fence(l_gate + (m_tokens << 9) - 4u);
            cb_push_back(cb_gate, m_tokens);

            if constexpr (OUT_BFP8 == 0u) {
                for (uint32_t sub = 0u; sub < 8u; ++sub) {
                    zero_tile32_rows_from_w(l1_scratch + (sub << 11), m_tokens);
                }
            }
        }
    }

    uint32_t ms_slab_addrs[16];
    uint32_t ms_local_blks[16];
    uint32_t ms_dst_rows[16];
    uint32_t ms_slab1_addrs[16];
    uint32_t ms_local1_blks[16];
    if (s == 8u || s == 9u) {
        const uint32_t is_v = (s == 9u) ? 1u : 0u;
        if constexpr (KV_MODE == 3u) {
            cb_wait_front(cb_kv_out, 8u);
            cb_wait_front(cb_sc_out, 2u);
            invalidate_l1_cache();
            const uint32_t l_ko = get_read_ptr(cb_kv_out);
            const uint32_t l_sc = get_read_ptr(cb_sc_out);
            zero_bytes_u32_w(l1_kvcur, BH_TQ3_BLK_BYTES);
            for (uint32_t r = 0u; r < m_tokens; ++r) {
                tq3_pack_row_w(l_ko, l_sc, r, reinterpret_cast<uint8_t*>(l1_kvcur + r * 100u));
            }
            gdw_fence(l1_kvcur + BH_TQ3_BLK_BYTES - 4u);
            cb_pop_front(cb_kv_out, 8u);
            cb_pop_front(cb_sc_out, 2u);
        } else {
            cb_wait_front(cb_kv_out, 8u);
            invalidate_l1_cache();
            const uint32_t l_ko = get_read_ptr(cb_kv_out);
            copy_bytes_u32_w(l_ko, l1_kvcur, blk_bytes);
            cb_pop_front(cb_kv_out, 8u);
            if constexpr (KV_MODE == 4u) {
                for (uint32_t d = 0u; d < 8u; ++d) {
                    uint32_t td_addr = l1_kvcur + d * kv_tbytes;
                    canonicalize_bfp4_tile_w(td_addr);
                    for (uint32_t r = m_tokens; r < 32u; ++r) {
                        zero_bfp4_row_w(reinterpret_cast<uint8_t*>(td_addr), r);
                    }
                }
            }
            gdw_fence(l1_kvcur + blk_bytes - 4u);
        }
        const uint32_t dst_off = is_v ? blk_bytes : 0u;
        if constexpr (PAIR_MODE == 0u) {
            if (is_multi_seq == 0u) {
                noc_async_write(l1_kvcur, gdw_core_noc(root_xy, l1_kvcur + dst_off), blk_bytes);
                noc_async_write_barrier();
                noc_semaphore_inc(gdw_core_noc(root_xy, sem_kv_cur_addr), 1u);
                noc_async_atomic_barrier();
            }
        }
        if (is_multi_seq != 0u) {
            auto unit_dst_xy = [&](uint32_t si) -> uint32_t {
                return (si < 8u) ? red_xy[si] : gdw_packed_xy_from_s_w(kh, 10u + (si - 8u), gx, half_y, px_lut, py_lut);
            };
            if constexpr (KV_MODE == 3u) {
                const uint32_t l1_tmp = l1_kvcur + blk_bytes;
                if constexpr (PAIR_MODE == 2u) {
                    for (uint32_t si0 = 0u; si0 < n_units; si0 += 8u) {
                        uint32_t batch_n = n_units - si0;
                        if (batch_n > 8u) {
                            batch_n = 8u;
                        }
                        for (uint32_t j = 0u; j < batch_n; ++j) {
                            uint32_t si = si0 + j;
                            copy_bytes_u32_w(l1_kvcur + unit_off[si] * 100u, l1_tmp + j * 448u, unit_k[si] * 100u);
                        }
                        uint32_t last_si = si0 + batch_n - 1u;
                        gdw_fence(l1_tmp + (batch_n - 1u) * 448u + unit_k[last_si] * 100u - 4u);
                        for (uint32_t j = 0u; j < batch_n; ++j) {
                            uint32_t si = si0 + j;
                            uint32_t sz = (unit_k[si] * 100u + 31u) & ~31u;
                            noc_async_write(l1_tmp + j * 448u, gdw_core_noc(unit_dst_xy(si), l1_kvcur + dst_off), sz);
                        }
                        if (si0 + batch_n < n_units) {
                            noc_async_writes_flushed();
                        }
                    }
                } else if constexpr (PAIR_MODE == 1u) {
                    for (uint32_t si = 0u; si < n_units; ++si) {
                        copy_bytes_u32_w(l1_kvcur + (si << 1) * 100u, l1_tmp + (si << 8), 200u);
                    }
                    gdw_fence(l1_tmp + ((n_units - 1u) << 8) + 196u);
                    for (uint32_t si = 0u; si < n_units; ++si) {
                        noc_async_write(l1_tmp + (si << 8), gdw_core_noc(red_xy[si], l1_kvcur + dst_off), 224u);
                    }
                } else {
                    for (uint32_t r = 0u; r < m_tokens; ++r) {
                        copy_bytes_u32_w(l1_kvcur + r * 100u, l1_tmp + (r << 7), 100u);
                    }
                    gdw_fence(l1_tmp + ((m_tokens - 1u) << 7) + 96u);
                    for (uint32_t r = 0u; r < m_tokens; ++r) {
                        noc_async_write(l1_tmp + (r << 7), gdw_core_noc(red_xy[r], l1_kvcur + dst_off), 112u);
                    }
                }
            } else {
                if (n_units > 1u && n_units <= 8u && n_units <= gx) {
                    uint32_t y0 = red_xy[0] & 0xFFu;
                    uint32_t min_x = red_xy[0] >> 8;
                    uint32_t max_x = min_x;
                    bool same_y = true;
                    for (uint32_t si = 1u; si < n_units; ++si) {
                        uint32_t xi = red_xy[si] >> 8;
                        uint32_t yi = red_xy[si] & 0xFFu;
                        if (yi != y0) {
                            same_y = false;
                        }
                        if (xi < min_x) {
                            min_x = xi;
                        }
                        if (xi > max_x) {
                            max_x = xi;
                        }
                    }
                    const uint32_t my_xy = gdw_packed_xy_from_s_w(kh, s, gx, half_y, px_lut, py_lut);
                    const uint32_t my_x = my_xy >> 8;
                    const uint32_t my_y = my_xy & 0xFFu;
                    const bool self_outside = (my_y != y0) || (my_x < min_x) || (my_x > max_x);
                    if (same_y && self_outside) {
                        gdw_mcast_write_w(l1_kvcur, gdw_mcast_noc_w(min_x, y0, max_x, y0, l1_kvcur + dst_off), blk_bytes, n_units);
                    } else {
                        for (uint32_t si = 0u; si < n_units; ++si) {
                            noc_async_write(l1_kvcur, gdw_core_noc(unit_dst_xy(si), l1_kvcur + dst_off), blk_bytes);
                        }
                    }
                } else {
                    for (uint32_t si = 0u; si < n_units; ++si) {
                        noc_async_write(l1_kvcur, gdw_core_noc(unit_dst_xy(si), l1_kvcur + dst_off), blk_bytes);
                    }
                }
            }
            noc_async_write_barrier();
            for (uint32_t si = 0u; si < n_units; ++si) {
                noc_semaphore_inc(gdw_core_noc(unit_dst_xy(si), sem_kv_cur_addr), 1u);
            }
            noc_async_atomic_barrier();

            const uint32_t l1_kvpt_w = get_write_ptr(cb_kvpt);
            uint32_t widx_arr[16];
            uint32_t widx1_arr[16];
            for (uint32_t si = 0u; si < n_units; ++si) {
                const uint32_t seq_r = (PAIR_MODE == 2u) ? unit_seq[si] : hdr->row_seq[si];
                int32_t p = hdr->pos_ids[unit_off[si]];
                uint32_t abs_p = (p > 0) ? static_cast<uint32_t>(p) : 0u;
                uint32_t slot = (max_ctx > 0u) ? (abs_p % max_ctx) : abs_p;
                uint32_t dst_blk = slot >> 5;
                ms_local_blks[si] = dst_blk & 127u;
                ms_dst_rows[si] = slot & 31u;
                uint32_t slab_id = dst_blk >> 7;
                uint32_t widx = (slab_id << 1) + is_v;
                widx_arr[si] = widx;
                uint32_t byte_off = (widx << 2) & ~63u;
                noc_async_read(s_kvpt.get_noc_addr(seq_r * n_gqa_layers + gqa_li) + byte_off, l1_kvpt_w + (si << 6), 64u);
                if constexpr (PAIR_MODE != 0u) {
                    const uint32_t ku = unit_k[si];
                    int32_t p1 = hdr->pos_ids[unit_off[si] + ku - 1u];
                    uint32_t abs_p1 = (p1 > 0) ? static_cast<uint32_t>(p1) : 0u;
                    uint32_t slot1 = (max_ctx > 0u) ? (abs_p1 % max_ctx) : abs_p1;
                    uint32_t dst_blk1 = slot1 >> 5;
                    ms_local1_blks[si] = dst_blk1 & 127u;
                    uint32_t slab_id1 = dst_blk1 >> 7;
                    uint32_t widx1 = (slab_id1 << 1) + is_v;
                    widx1_arr[si] = widx1;
                    if (ms_dst_rows[si] + ku > 32u) {
                        uint32_t byte_off1 = (widx1 << 2) & ~63u;
                        noc_async_read(s_kvpt.get_noc_addr(seq_r * n_gqa_layers + gqa_li) + byte_off1, l1_kvpt_w + 1024u + (si << 6), 64u);
                    }
                }
            }
            noc_async_read_barrier();
            invalidate_l1_cache();
            for (uint32_t si = 0u; si < n_units; ++si) {
                const uint32_t* chunk = reinterpret_cast<const uint32_t*>(l1_kvpt_w + (si << 6));
                ms_slab_addrs[si] = chunk[widx_arr[si] & 15u];
                if constexpr (PAIR_MODE != 0u) {
                    if (ms_dst_rows[si] + unit_k[si] > 32u) {
                        const uint32_t* chunk1 = reinterpret_cast<const uint32_t*>(l1_kvpt_w + 1024u + (si << 6));
                        ms_slab1_addrs[si] = chunk1[widx1_arr[si] & 15u];
                    } else {
                        ms_slab1_addrs[si] = ms_slab_addrs[si];
                    }
                }
            }
        }
    }

    if (my_any_work != 0u) {
        if constexpr (PAIR_MODE == 0u) {
            if (is_multi_seq == 0u) {
                for (uint32_t r = 0u; r < m_tokens; ++r) {
                    cb_wait_front(cb_out_o, 8u);
                    cb_wait_front(cb_out_ml, 2u);
                    invalidate_l1_cache();
                    const uint32_t l_o = get_read_ptr(cb_out_o);
                    const uint32_t l_m = get_read_ptr(cb_out_ml);
                    const uint32_t l_l = l_m + 512u;

                    uint16_t ml_pkt[16];
                    const uint16_t* mp = reinterpret_cast<const uint16_t*>(l_m);
                    const uint16_t* lp = reinterpret_cast<const uint16_t*>(l_l);
                    for (uint32_t sub = 0u; sub < 8u; ++sub) {
                        ml_pkt[sub] = mp[tile8_elem_off_w(sub, 0u)];
                        ml_pkt[8u + sub] = lp[tile8_elem_off_w(sub, 0u)];
                    }
                    uint16_t* ml_stage = reinterpret_cast<uint16_t*>(l_m);
                    for (uint32_t i = 0u; i < 16u; ++i) {
                        ml_stage[i] = ml_pkt[i];
                    }
                    gdw_fence(l_m + 28u);

                    const uint32_t slot_idx = r * S_HALF + s;
                    const uint32_t dst_o_addr = l1_part_o_base + (slot_idx << 9);
                    const uint32_t dst_ml_addr = l1_part_ml_base + (slot_idx << 5);
                    for (uint32_t d = 0u; d < 8u; ++d) {
                        if (d == s) {
                            copy_bytes_u32_w(l_o + (d << 9), dst_o_addr, 512u);
                            copy_bytes_u32_w(l_m, dst_ml_addr, 32u);
                            gdw_fence(dst_o_addr + 508u);
                            gdw_fence(dst_ml_addr + 28u);
                        } else {
                            noc_async_write_one_packet(l_o + (d << 9), gdw_core_noc(red_xy[d], dst_o_addr), 512u);
                            noc_async_write_one_packet(l_m, gdw_core_noc(red_xy[d], dst_ml_addr), 32u);
                        }
                    }
                    noc_async_write_barrier();
                    cb_pop_front(cb_out_o, 8u);
                    cb_pop_front(cb_out_ml, 2u);
                }
                for (uint32_t d = 0u; d < 8u; ++d) {
                    if (d != s) {
                        noc_semaphore_inc(gdw_core_noc(red_xy[d], sem_part_addr), 1u);
                    }
                }
                noc_async_atomic_barrier();
            }
        }
        if (is_multi_seq != 0u) {
            const uint32_t n_sub_rows = (PAIR_MODE == 2u) ? unit_k[my_r] : ((PAIR_MODE == 1u) ? 2u : 1u);
            for (uint32_t sr = 0u; sr < n_sub_rows; ++sr) {
                cb_wait_front(cb_out_o, 8u);
                cb_wait_front(cb_out_ml, 2u);
                invalidate_l1_cache();
                const uint32_t l_o = get_read_ptr(cb_out_o);
                const uint32_t l_m = get_read_ptr(cb_out_ml);
                const uint32_t l_l = l_m + 512u;

                uint16_t ml_pkt[16];
                const uint16_t* mp = reinterpret_cast<const uint16_t*>(l_m);
                const uint16_t* lp = reinterpret_cast<const uint16_t*>(l_l);
                for (uint32_t sub = 0u; sub < 8u; ++sub) {
                    ml_pkt[sub] = mp[tile8_elem_off_w(sub, 0u)];
                    ml_pkt[8u + sub] = lp[tile8_elem_off_w(sub, 0u)];
                }
                uint16_t* ml_stage = reinterpret_cast<uint16_t*>(l_m);
                for (uint32_t i = 0u; i < 16u; ++i) {
                    ml_stage[i] = ml_pkt[i];
                }
                gdw_fence(l_m + 28u);

                const uint32_t row_abs = (PAIR_MODE == 2u) ? (unit_off[my_r] + sr) : ((PAIR_MODE == 1u) ? ((my_r << 1) + sr) : my_r);
                const uint32_t slot_idx = (PAIR_MODE != 0u) ? ((row_abs << 3) + my_sub) : (row_abs * S_HALF + my_sub);
                const uint32_t dst_o_addr = l1_part_o_base + (slot_idx << 9);
                const uint32_t dst_ml_addr = l1_part_ml_base + (slot_idx << 5);
                for (uint32_t d = 0u; d < 8u; ++d) {
                    if (d == s) {
                        copy_bytes_u32_w(l_o + (d << 9), dst_o_addr, 512u);
                        copy_bytes_u32_w(l_m, dst_ml_addr, 32u);
                        gdw_fence(dst_o_addr + 508u);
                        gdw_fence(dst_ml_addr + 28u);
                    } else {
                        noc_async_write_one_packet(l_o + (d << 9), gdw_core_noc(red_xy[d], dst_o_addr), 512u);
                        noc_async_write_one_packet(l_m, gdw_core_noc(red_xy[d], dst_ml_addr), 32u);
                    }
                }
                noc_async_write_barrier();
                cb_pop_front(cb_out_o, 8u);
                cb_pop_front(cb_out_ml, 2u);
            }
            for (uint32_t d = 0u; d < 8u; ++d) {
                if (d != s) {
                    noc_semaphore_inc(gdw_core_noc(red_xy[d], sem_part_addr), 1u);
                }
            }
            noc_async_atomic_barrier();
        }
    }

    if (s == 8u || s == 9u) {
        volatile tt_l1_ptr uint32_t* sem_go = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(sem_kv_wr_go_addr);
        const uint32_t go_need = (is_multi_seq == 0u) ? 1u : n_units;
        noc_semaphore_wait(sem_go, go_need);
        gdw_sem_reset0(sem_go);
        const uint32_t is_v = (s == 9u) ? 1u : 0u;
        const uint32_t l1_tmp = l1_kvcur + blk_bytes;
        if constexpr (PAIR_MODE == 2u) {
            constexpr uint32_t stage_cap = (32u * 8u * 512u) / blk_bytes;
            constexpr uint32_t max_batch = (stage_cap > 8u) ? 8u : ((stage_cap < 1u) ? 1u : stage_cap);
            write_kv_spec_batch_w<KV_MODE>(
                ms_slab_addrs,
                ms_local_blks,
                ms_dst_rows,
                ms_slab1_addrs,
                ms_local1_blks,
                unit_off,
                unit_k,
                n_units,
                kh,
                l1_kvcur,
                l1_part_o_base,
                max_batch);
        } else if constexpr (PAIR_MODE == 1u) {
            constexpr uint32_t stage_cap = (16u * 8u * 512u) / blk_bytes;
            constexpr uint32_t max_batch = (stage_cap > 8u) ? 8u : ((stage_cap < 1u) ? 1u : stage_cap);
            write_kv_pairs_batch_w<KV_MODE>(
                ms_slab_addrs,
                ms_local_blks,
                ms_dst_rows,
                ms_slab1_addrs,
                ms_local1_blks,
                n_units,
                kh,
                l1_kvcur,
                l1_part_o_base,
                max_batch);
        } else if (is_multi_seq == 0u) {
            const uint32_t* kvpt = reinterpret_cast<const uint32_t*>(get_write_ptr(cb_kvpt));
            write_kv_seq_to_paged_w<KV_MODE>(kvpt, is_v, kh, hdr->kv_len, m_tokens, max_ctx, l1_kvcur, l1_tmp);
        } else {
            constexpr uint32_t max_batch_cap = (8u * S_HALF * 512u) / blk_bytes;
            constexpr uint32_t max_batch = (max_batch_cap > 8u) ? 8u : ((max_batch_cap < 1u) ? 1u : max_batch_cap);
            write_kv_rows_batch_w<KV_MODE>(
                ms_slab_addrs,
                ms_local_blks,
                ms_dst_rows,
                m_tokens,
                kh,
                l1_kvcur,
                l1_part_o_base,
                max_batch);
        }
    }

    if (s < 8u) {
        const uint32_t d = s;
        const uint32_t l1_scratch = get_write_ptr(cb_kv_raw);
        if constexpr (KV_MODE == 3u) {
            for (uint32_t sub = 0u; sub < 8u; ++sub) {
                const uint32_t h = (kh << 3) + sub;
                const uint64_t g_noc = s_qf.get_noc_addr((h << 4) + 8u + d);
                if constexpr (PAIR_MODE == 2u) {
                    noc_async_read_one_packet(g_noc, l1_scratch + (sub << 11), 2048u);
                } else if constexpr (PAIR_MODE == 1u) {
                    noc_async_read_one_packet(g_noc, l1_scratch + (sub << 10), 1024u);
                } else {
                    const uint32_t dst_512 = l1_scratch + (sub << 9);
                    noc_async_read_one_packet(g_noc, dst_512, 256u);
                    noc_async_read_one_packet(g_noc + 512u, dst_512 + 256u, 256u);
                }
            }
            noc_async_read_barrier();
            invalidate_l1_cache();

            cb_reserve_back(cb_gate, m_tokens);
            const uint32_t l_gate = get_write_ptr(cb_gate);
            for (uint32_t r = 0u; r < m_tokens; ++r) {
                for (uint32_t sub = 0u; sub < 8u; ++sub) {
                    if constexpr (PAIR_MODE == 2u) {
                        copy_tile32_row_to_tile8_w(l1_scratch + (sub << 11), r, l_gate + (r << 9), sub);
                    } else if constexpr (PAIR_MODE == 1u) {
                        copy_tile16_row_to_tile8_w(l1_scratch + (sub << 10), r, l_gate + (r << 9), sub);
                    } else {
                        copy_tile8_row_to_tile8_w(l1_scratch + (sub << 9), r, l_gate + (r << 9), sub);
                    }
                }
            }
            gdw_fence(l_gate + (m_tokens << 9) - 4u);
            cb_push_back(cb_gate, m_tokens);
        }

        uint32_t self_parts = 0u;
        if (is_multi_seq == 0u) {
            self_parts = (s < row_n_act[0]) ? 1u : 0u;
        } else {
            self_parts = (my_any_work != 0u) ? 1u : 0u;
        }
        const uint32_t remote_parts = total_parts_expected - self_parts;
        if (remote_parts > 0u) {
            volatile tt_l1_ptr uint32_t* sem_p = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(sem_part_addr);
            noc_semaphore_wait(sem_p, remote_parts);
            gdw_sem_reset0(sem_p);
        }
        invalidate_l1_cache();

        if constexpr (KV_MODE == 3u && OUT_BFP8 == 0u) {
            for (uint32_t sub = 0u; sub < 8u; ++sub) {
                zero_tile32_rows_from_w(l1_scratch + (sub << 11), m_tokens);
            }
        }

        uint32_t max_n_act = (is_multi_seq == 0u) ? row_n_act[0] : 1u;
        if (is_multi_seq != 0u) {
            for (uint32_t r = 0u; r < n_units; ++r) {
                if (row_n_act[r] > max_n_act) {
                    max_n_act = row_n_act[r];
                }
            }
        }
        const uint32_t red_stride = (max_n_act <= 1u) ? 1u : ((max_n_act <= 2u) ? 2u : ((max_n_act <= 4u) ? 4u : 8u));

        for (uint32_t r = 0u; r < m_tokens; ++r) {
            if (r >= 4u) {
                const uint32_t out_r = r - 4u;
                cb_wait_front(cb_out_o, 1u);
                invalidate_l1_cache();
                const uint32_t l_fin = get_read_ptr(cb_out_o);
                for (uint32_t sub = 0u; sub < 8u; ++sub) {
                    copy_tile8_row_to_tile32_w(l_fin, sub, l1_scratch + (sub << 11), out_r);
                }
                cb_pop_front(cb_out_o, 1u);
            }
            const uint32_t n_act = (is_multi_seq == 0u) ? row_n_act[0] : row_n_act[(PAIR_MODE == 2u) ? row_unit[r] : ((PAIR_MODE == 1u) ? (r >> 1) : r)];
            cb_reserve_back(cb_red_o, red_stride);
            cb_reserve_back(cb_red_w, 1u);
            const uint32_t l_ro = get_write_ptr(cb_red_o);
            const uint32_t l_rw = get_write_ptr(cb_red_w);
            for (uint32_t k = 0u; k < n_act; ++k) {
                const uint32_t slot = (PAIR_MODE != 0u) ? ((r << 3) + k) : (r * S_HALF + k);
                copy_bytes_u32_w(l1_part_o_base + (slot << 9), l_ro + (k << 9), 512u);
            }
            if (n_act == 1u) {
                const uint32_t slot = (PAIR_MODE != 0u) ? (r << 3) : (r * S_HALF);
                const uint16_t* pkt = reinterpret_cast<const uint16_t*>(l1_part_ml_base + (slot << 5));
                if (max_n_act > 1u || r < 8u) {
                    zero_bytes_u32_w(l_rw + 256u, 256u);
                }
                for (uint32_t sub = 0u; sub < 8u; ++sub) {
                    uint32_t* l_row32 = reinterpret_cast<uint32_t*>(l_rw) + 64u + (sub << 3);
                    uint32_t lv = pkt[8u + sub];
                    l_row32[0] = (lv << 16) | lv;
                }
            } else {
                for (uint32_t sub = 0u; sub < 8u; ++sub) {
                    uint32_t* m_row32 = reinterpret_cast<uint32_t*>(l_rw) + (sub << 3);
                    uint32_t* l_row32 = m_row32 + 64u;
                    for (uint32_t k = 0u; k < 8u; ++k) {
                        if (k < n_act) {
                            const uint32_t slot = (PAIR_MODE != 0u) ? ((r << 3) + k) : (r * S_HALF + k);
                            const uint16_t* pkt = reinterpret_cast<const uint16_t*>(l1_part_ml_base + (slot << 5));
                            uint32_t mv = pkt[sub];
                            uint32_t lv = pkt[8u + sub];
                            m_row32[k] = (mv << 16) | mv;
                            l_row32[k] = (lv << 16) | lv;
                        } else {
                            m_row32[k] = 0xD015D015u;
                            l_row32[k] = 0u;
                        }
                    }
                }
            }
            gdw_fence(l_ro + (n_act << 9) - 4u);
            gdw_fence(l_rw + 508u);
            cb_push_back(cb_red_o, red_stride);
            cb_push_back(cb_red_w, 1u);
        }

        const uint32_t drain_start = (m_tokens > 4u) ? (m_tokens - 4u) : 0u;
        for (uint32_t out_r = drain_start; out_r < m_tokens; ++out_r) {
            cb_wait_front(cb_out_o, 1u);
            invalidate_l1_cache();
            const uint32_t l_fin = get_read_ptr(cb_out_o);
            for (uint32_t sub = 0u; sub < 8u; ++sub) {
                copy_tile8_row_to_tile32_w(l_fin, sub, l1_scratch + (sub << 11), out_r);
            }
            cb_pop_front(cb_out_o, 1u);
        }

        gdw_fence(l1_scratch + 16380u);
        if constexpr (OUT_BFP8 == 0u) {
            for (uint32_t sub = 0u; sub < 8u; ++sub) {
                const uint32_t h = (kh << 3) + sub;
                noc_async_write_page((h << 3) + d, s_out, l1_scratch + (sub << 11));
            }
            noc_async_write_barrier();
        } else {
            const uint32_t l_bfp8 = l1_part_o_base;
            for (uint32_t sub = 0u; sub < 8u; ++sub) {
                pack_bf16_32_to_bfp8_32_rows(l1_scratch + (sub << 11), l_bfp8 + sub * BH_TILE_BFP8, m_tokens);
                const uint32_t h = (kh << 3) + sub;
                noc_async_write_page((h << 3) + d, s_out, l_bfp8 + sub * BH_TILE_BFP8);
            }
            noc_async_write_barrier();
        }
    }

    noc_async_write_barrier();
    noc_async_atomic_barrier();
}
