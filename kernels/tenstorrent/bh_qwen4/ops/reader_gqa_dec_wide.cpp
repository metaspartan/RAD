#include <cstddef>
#include <cstdint>
#include "api/dataflow/dataflow_api.h"
#include "../bh_qwen4_layout.hpp"

namespace {

struct CtrlCompactGqa {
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

static_assert(offsetof(CtrlCompactGqa, pos_ids) == 96u, "pos_ids offset");
static_assert(offsetof(CtrlCompactGqa, anc_mask) == 288u, "anc_mask offset");
static_assert(offsetof(CtrlCompactGqa, row_seq) == 416u, "row_seq offset");
static_assert(sizeof(CtrlCompactGqa) <= 512u, "CtrlCompactGqa size");

static constexpr uint16_t TQ3_CENTROID_BF16[8] = {
    0xC00Au, 0xBFACu, 0xBF42u, 0xBE7Bu, 0x3E7Bu, 0x3F42u, 0x3FACu, 0x400Au
};

FORCE_INLINE void gd_fence(uint32_t addr) {
    const uint32_t v = *reinterpret_cast<const volatile uint32_t*>(addr);
    asm volatile("addi zero, %0, 0" :: "r"(v) : "memory");
}

FORCE_INLINE void gd_sem_reset0(volatile tt_l1_ptr uint32_t* p) {
    noc_semaphore_set(p, 0u);
    const uint32_t f = *p;
    asm volatile("addi zero, %0, 0" :: "r"(f) : "memory");
}

FORCE_INLINE uint64_t gd_core_noc(uint32_t xy, uint32_t l1_addr) {
    return get_noc_addr(xy >> 8, xy & 0xFFu, l1_addr);
}

FORCE_INLINE uint64_t gd_mcast_noc(uint32_t xy0, uint32_t xy1, uint32_t l1_addr) {
    uint32_t x0 = xy0 >> 8;
    uint32_t y0 = xy0 & 0xFFu;
    uint32_t x1 = xy1 >> 8;
    uint32_t y1 = xy1 & 0xFFu;
    return (noc_index == 0u) ? get_noc_multicast_addr(x0, y0, x1, y1, l1_addr)
                             : get_noc_multicast_addr(x1, y1, x0, y0, l1_addr);
}

FORCE_INLINE void gd_mcast_write(uint32_t src, uint64_t dst, uint32_t bytes, uint32_t dests) {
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

FORCE_INLINE void gd_mcast_flag(uint32_t src, uint64_t dst, uint32_t dests) {
    ncrisc_noc_fast_write_any_len<noc_mode>(
        noc_index, write_reg_cmd_buf, src, dst, 4u,
        NOC_MULTICAST_WRITE_VC, true, false, dests, false
    );
}

FORCE_INLINE uint32_t tile32_elem_off(uint32_t r, uint32_t c) {
    uint32_t face = ((r >> 4) << 1) | (c >> 4);
    return (face << 8) + ((r & 15u) << 4) + (c & 15u);
}

FORCE_INLINE uint32_t tile8_elem_off(uint32_t r, uint32_t c) {
    return ((c >> 4) << 7) + (r << 4) + (c & 15u);
}

FORCE_INLINE void read_bf16_32_to_8(uint64_t src_noc, uint32_t dst_512) {
    noc_async_read_one_packet(src_noc, dst_512, 256u);
    noc_async_read_one_packet(src_noc + 512u, dst_512 + 256u, 256u);
}

FORCE_INLINE void read_bf16_32_chunk8_to_8(uint64_t src_noc, uint32_t dst_512, uint32_t ck) {
    uint32_t f_base = (ck >= 2u) ? 1024u : 0u;
    uint32_t h_off = ((ck & 1u) != 0u) ? 256u : 0u;
    noc_async_read_one_packet(src_noc + f_base + h_off, dst_512, 256u);
    noc_async_read_one_packet(src_noc + f_base + 512u + h_off, dst_512 + 256u, 256u);
}

static inline void zero_tile32(uint32_t l1_addr) {
    uint32_t* p = reinterpret_cast<uint32_t*>(l1_addr);
    for (uint32_t i = 0u; i < 512u; ++i) {
        p[i] = 0u;
    }
}

static inline void expand_tile8_to_tile32_chunk_masked(uint32_t src_512, uint32_t dst_2048, uint32_t ck, uint32_t c_rows) {
    if (ck == 0u) {
        zero_tile32(dst_2048);
    }
    const uint32_t* s = reinterpret_cast<const uint32_t*>(src_512);
    uint32_t* d = reinterpret_cast<uint32_t*>(dst_2048);
    uint32_t f_base = (ck >= 2u) ? 256u : 0u;
    uint32_t h_off = ((ck & 1u) != 0u) ? 64u : 0u;
    uint32_t words = c_rows << 3;
    for (uint32_t i = 0u; i < words; ++i) {
        d[f_base + h_off + i] = s[i];
        d[f_base + 128u + h_off + i] = s[64u + i];
    }
}

static inline void fill_tile8_bf16(uint32_t l1_addr, uint16_t val) {
    uint32_t v32 = (static_cast<uint32_t>(val) << 16) | val;
    uint32_t* p = reinterpret_cast<uint32_t*>(l1_addr);
    for (uint32_t i = 0u; i < 128u; ++i) {
        p[i] = v32;
    }
    gd_fence(l1_addr + 508u);
}

static inline void zero_tile8(uint32_t l1_addr) {
    uint32_t* p = reinterpret_cast<uint32_t*>(l1_addr);
    for (uint32_t i = 0u; i < 128u; ++i) {
        p[i] = 0u;
    }
}

static inline void copy_tile32_row_to_tile8(const uint16_t* src, uint32_t sr, uint16_t* dst, uint32_t dr) {
    uint32_t sf = (sr >> 4) << 1;
    uint32_t sr16 = sr & 15u;
    const uint32_t* s0 = reinterpret_cast<const uint32_t*>(src + (sf << 8) + (sr16 << 4));
    const uint32_t* s1 = reinterpret_cast<const uint32_t*>(src + ((sf + 1u) << 8) + (sr16 << 4));
    uint32_t* d0 = reinterpret_cast<uint32_t*>(dst + (dr << 4));
    uint32_t* d1 = reinterpret_cast<uint32_t*>(dst + 128u + (dr << 4));
    for (uint32_t c = 0u; c < 8u; ++c) {
        d0[c] = s0[c];
        d1[c] = s1[c];
    }
}

static inline void copy_tile8_row_to_tile8(uint32_t src_512, uint32_t sr, uint32_t dst_512, uint32_t dr) {
    const uint32_t* s0 = reinterpret_cast<const uint32_t*>(src_512) + (sr << 3);
    const uint32_t* s1 = s0 + 64u;
    uint32_t* d0 = reinterpret_cast<uint32_t*>(dst_512) + (dr << 3);
    uint32_t* d1 = d0 + 64u;
    for (uint32_t c = 0u; c < 8u; ++c) {
        d0[c] = s0[c];
        d1[c] = s1[c];
    }
}

static inline void expand_tile8_to_tile32_masked(uint32_t src_512, uint32_t dst_2048, uint32_t valid_rows) {
    zero_tile32(dst_2048);
    const uint32_t* s = reinterpret_cast<const uint32_t*>(src_512);
    uint32_t* d = reinterpret_cast<uint32_t*>(dst_2048);
    uint32_t words = valid_rows << 3;
    for (uint32_t i = 0u; i < words; ++i) {
        d[i] = s[i];
        d[128u + i] = s[64u + i];
    }
}

static inline void expand_tile8_to_tile32_hi8_masked(uint32_t src_512, uint32_t dst_2048, uint32_t hi_rows) {
    const uint32_t* s = reinterpret_cast<const uint32_t*>(src_512);
    uint32_t* d = reinterpret_cast<uint32_t*>(dst_2048);
    uint32_t words = hi_rows << 3;
    for (uint32_t i = 0u; i < words; ++i) {
        d[64u + i] = s[i];
        d[192u + i] = s[64u + i];
    }
}

static inline void zero_tile32_rows_from(uint32_t tile_addr, uint32_t start_row) {
    uint32_t* base = reinterpret_cast<uint32_t*>(tile_addr);
    if (start_row < 16u) {
        for (uint32_t r = start_row; r < 16u; ++r) {
            uint32_t* d0 = base + (r << 3);
            uint32_t* d1 = d0 + 128u;
            for (uint32_t c = 0u; c < 8u; ++c) {
                d0[c] = 0u;
                d1[c] = 0u;
            }
        }
        for (uint32_t i = 256u; i < 512u; ++i) {
            base[i] = 0u;
        }
    } else if (start_row < 32u) {
        for (uint32_t r = start_row - 16u; r < 16u; ++r) {
            uint32_t* d2 = base + 256u + (r << 3);
            uint32_t* d3 = d2 + 128u;
            for (uint32_t c = 0u; c < 8u; ++c) {
                d2[c] = 0u;
                d3[c] = 0u;
            }
        }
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

static inline uint64_t paged_kv_noc_tile(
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

static inline uint64_t paged_kv_noc_tq3(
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

static __attribute__((noinline)) void tq3_unpack_rows_8x32sc(
    uint32_t l1_raw_3200,
    uint32_t l1_tiles_8,
    uint32_t l1_scale_8x32,
    uint32_t n_rows
) {
    uint16_t* scp = reinterpret_cast<uint16_t*>(l1_scale_8x32);
    if (n_rows < 32u) {
        zero_tile8(l1_scale_8x32);
        for (uint32_t d = 0u; d < 8u; ++d) {
            zero_tile32_rows_from(l1_tiles_8 + (d << 11), n_rows);
        }
    }
    const uint8_t* base = reinterpret_cast<const uint8_t*>(l1_raw_3200);
    for (uint32_t r = 0u; r < n_rows; ++r) {
        const uint8_t* rec = base + r * 100u;
        uint16_t sc = static_cast<uint16_t>(rec[0]) | (static_cast<uint16_t>(rec[1]) << 8);
        for (uint32_t qr = 0u; qr < 8u; ++qr) {
            scp[tile8_elem_off(qr, r)] = sc;
        }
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
    gd_fence(l1_tiles_8 + 16380u);
    gd_fence(l1_scale_8x32 + 508u);
}

template <typename RopeAccessor>
static __attribute__((noinline)) void fill_rope_tiles_8x32(
    const int32_t* pos_ids,
    uint32_t rows,
    uint32_t l1_rope_cache,
    uint32_t l1_cs_base,
    const RopeAccessor& s_rope
) {
    const uint32_t l1_cos_lo = l1_cs_base;
    const uint32_t l1_sin_lo = l1_cs_base + 512u;
    const uint32_t l1_cos_hi = l1_cs_base + 1024u;
    const uint32_t l1_sin_hi = l1_cs_base + 1536u;

    uint32_t sub_lo[8];
    uint32_t sub_hi[8];
    uint32_t has_hi[8];
    for (uint32_t r = 0u; r < rows; ++r) {
        int32_t pos = pos_ids[r];
        uint32_t upos = (pos < 0) ? 0u : static_cast<uint32_t>(pos);
        if (upos >= 1048576u) {
            upos = 1048575u;
        }
        const uint32_t pos_lo = upos & 1023u;
        const uint32_t pos_hi = upos >> 10;
        const uint32_t pt_lo = pos_lo >> 5;
        const uint32_t pr_lo = pos_lo & 31u;
        const uint32_t f0_lo = ((pr_lo >> 4) << 10) + ((pr_lo & 15u) << 5);
        const uint32_t a0_lo = f0_lo & ~63u;
        sub_lo[r] = f0_lo & 32u;
        const uint32_t lo_dst = l1_rope_cache + (r << 8);
        const uint64_t c_lo_noc = s_rope.get_noc_addr(pt_lo * 2u) + a0_lo;
        const uint64_t s_lo_noc = s_rope.get_noc_addr(pt_lo * 2u + 1u) + a0_lo;
        noc_async_read_one_packet(c_lo_noc, lo_dst, 64u);
        noc_async_read_one_packet(c_lo_noc + 512u, lo_dst + 64u, 64u);
        noc_async_read_one_packet(s_lo_noc, lo_dst + 128u, 64u);
        noc_async_read_one_packet(s_lo_noc + 512u, lo_dst + 192u, 64u);
        if (pos_hi != 0u) {
            has_hi[r] = 1u;
            const uint32_t pt_hi = pos_hi >> 5;
            const uint32_t pr_hi = pos_hi & 31u;
            const uint32_t f0_hi = ((pr_hi >> 4) << 10) + ((pr_hi & 15u) << 5);
            const uint32_t a0_hi = f0_hi & ~63u;
            sub_hi[r] = f0_hi & 32u;
            const uint32_t hi_dst = l1_rope_cache + 2048u + (r << 8);
            const uint64_t c_hi_noc = s_rope.get_noc_addr(64u + pt_hi * 2u) + a0_hi;
            const uint64_t s_hi_noc = s_rope.get_noc_addr(64u + pt_hi * 2u + 1u) + a0_hi;
            noc_async_read_one_packet(c_hi_noc, hi_dst, 64u);
            noc_async_read_one_packet(c_hi_noc + 512u, hi_dst + 64u, 64u);
            noc_async_read_one_packet(s_hi_noc, hi_dst + 128u, 64u);
            noc_async_read_one_packet(s_hi_noc + 512u, hi_dst + 192u, 64u);
        } else {
            has_hi[r] = 0u;
            sub_hi[r] = 0u;
        }
    }

    if (rows < 8u) {
        fill_tile8_bf16(l1_cos_lo, 0x3F80u);
        zero_tile8(l1_sin_lo);
    }
    fill_tile8_bf16(l1_cos_hi, 0x3F80u);
    zero_tile8(l1_sin_hi);

    noc_async_read_barrier();
    invalidate_l1_cache();

    for (uint32_t r = 0u; r < rows; ++r) {
        const uint32_t lo_src = l1_rope_cache + (r << 8) + sub_lo[r];
        const uint32_t ro = r << 5;
        copy_bytes_u32(lo_src, l1_cos_lo + ro, 32u);
        copy_bytes_u32(lo_src + 64u, l1_cos_lo + 256u + ro, 32u);
        copy_bytes_u32(lo_src + 128u, l1_sin_lo + ro, 32u);
        copy_bytes_u32(lo_src + 192u, l1_sin_lo + 256u + ro, 32u);
        if (has_hi[r] != 0u) {
            const uint32_t hi_src = l1_rope_cache + 2048u + (r << 8) + sub_hi[r];
            copy_bytes_u32(hi_src, l1_cos_hi + ro, 32u);
            copy_bytes_u32(hi_src + 64u, l1_cos_hi + 256u + ro, 32u);
            copy_bytes_u32(hi_src + 128u, l1_sin_hi + ro, 32u);
            copy_bytes_u32(hi_src + 192u, l1_sin_hi + 256u + ro, 32u);
        }
    }
    gd_fence(l1_cos_lo + 508u);
    gd_fence(l1_sin_lo + 508u);
    gd_fence(l1_cos_hi + 508u);
    gd_fence(l1_sin_hi + 508u);
}

static inline void compute_split_range(
    uint32_t eff_full_past,
    uint32_t s,
    uint32_t s_half,
    uint32_t& blk_start,
    uint32_t& blk_end,
    uint32_t& n_act
) {
    blk_start = 0u;
    blk_end = 0u;
    if (eff_full_past < s_half) {
        n_act = 1u + eff_full_past;
        if (s >= 1u && s <= eff_full_past) {
            blk_start = s - 1u;
            blk_end = s;
        }
    } else {
        n_act = s_half;
        if (s < s_half) {
            uint32_t base_b = eff_full_past / s_half;
            uint32_t rem_b = eff_full_past % s_half;
            if (s == 0u) {
                blk_start = 0u;
                blk_end = base_b;
            } else {
                uint32_t prev_extra = ((s - 1u) < rem_b) ? (s - 1u) : rem_b;
                uint32_t my_extra = ((s - 1u) < rem_b) ? 1u : 0u;
                blk_start = s * base_b + prev_extra;
                blk_end = blk_start + base_b + my_extra;
            }
        }
    }
}

static inline void compute_split_range_mseq(
    uint32_t nf,
    uint32_t sub,
    uint32_t max_splits,
    uint32_t min_blks,
    uint32_t& blk_start,
    uint32_t& blk_end,
    uint32_t& n_act
) {
    blk_start = 0u;
    blk_end = 0u;
    if (nf <= min_blks || max_splits <= 1u) {
        n_act = 1u;
        if (sub == 0u) {
            blk_start = 0u;
            blk_end = nf;
        }
        return;
    }
    uint32_t want = (nf + min_blks - 1u) / min_blks;
    n_act = (want < max_splits) ? want : max_splits;
    if (sub >= n_act) {
        return;
    }
    uint32_t base_b = nf / n_act;
    uint32_t rem_b = nf % n_act;
    if (sub == 0u) {
        blk_start = 0u;
        blk_end = base_b;
    } else {
        uint32_t prev_extra = ((sub - 1u) < rem_b) ? (sub - 1u) : rem_b;
        uint32_t my_extra = ((sub - 1u) < rem_b) ? 1u : 0u;
        blk_start = sub * base_b + prev_extra;
        blk_end = blk_start + base_b + my_extra;
    }
}

static inline uint32_t gdw_lut_byte(const uint32_t* lut, uint32_t idx) {
    return (lut[idx >> 2] >> ((idx & 3u) << 3)) & 0xFFu;
}

static inline uint32_t gdw_packed_xy_from_s(
    uint32_t kh,
    uint32_t idx,
    uint32_t gx,
    uint32_t half_y,
    const uint32_t* px_lut,
    const uint32_t* py_lut
) {
    uint32_t lx = idx % gx;
    uint32_t ly = kh * half_y + (idx / gx);
    return (gdw_lut_byte(px_lut, lx) << 8) | gdw_lut_byte(py_lut, ly);
}

}

void kernel_main() {
    constexpr uint32_t KV_MODE = get_compile_time_arg_val(0);
    constexpr uint32_t USE_QSA = get_compile_time_arg_val(1);
    constexpr uint32_t S_HALF = get_compile_time_arg_val(2);
    constexpr uint32_t PAIR_MODE = get_compile_time_arg_val(3);

    constexpr auto s_ctrl_args = TensorAccessorArgs<4>();
    constexpr auto s_qf_args = TensorAccessorArgs<s_ctrl_args.next_compile_time_args_offset()>();
    constexpr auto s_kr_args = TensorAccessorArgs<s_qf_args.next_compile_time_args_offset()>();
    constexpr auto s_vr_args = TensorAccessorArgs<s_kr_args.next_compile_time_args_offset()>();
    constexpr auto s_qn_args = TensorAccessorArgs<s_vr_args.next_compile_time_args_offset()>();
    constexpr auto s_kn_args = TensorAccessorArgs<s_qn_args.next_compile_time_args_offset()>();
    constexpr auto s_rope_args = TensorAccessorArgs<s_kn_args.next_compile_time_args_offset()>();
    constexpr auto s_kvpt_args = TensorAccessorArgs<s_rope_args.next_compile_time_args_offset()>();
    constexpr auto s_fwht_args = TensorAccessorArgs<s_kvpt_args.next_compile_time_args_offset()>();
    constexpr auto s_sel_args = TensorAccessorArgs<(USE_QSA != 0u) ? s_fwht_args.next_compile_time_args_offset() : 4u>();

    const uint32_t gx = get_common_arg_val<uint32_t>(18);
    const uint32_t half_y = get_common_arg_val<uint32_t>(19);
    const uint32_t lx = get_absolute_logical_x();
    const uint32_t ly = get_absolute_logical_y();
    const uint32_t kh = ly / half_y;
    if (kh >= 2u) {
        return;
    }
    const uint32_t s = (ly - kh * half_y) * gx + lx;

    const uint32_t ctrl_addr = get_common_arg_val<uint32_t>(0);
    const uint32_t qf_addr = get_common_arg_val<uint32_t>(1);
    const uint32_t kr_addr = get_common_arg_val<uint32_t>(2);
    const uint32_t vr_addr = get_common_arg_val<uint32_t>(3);
    const uint32_t qn_addr = get_common_arg_val<uint32_t>(4);
    const uint32_t kn_addr = get_common_arg_val<uint32_t>(5);
    const uint32_t rope_addr = get_common_arg_val<uint32_t>(6);
    const uint32_t kvpt_addr = get_common_arg_val<uint32_t>(7);
    const uint32_t fwht_addr = get_common_arg_val<uint32_t>(8);
    const uint32_t max_ctx = get_common_arg_val<uint32_t>(9);
    const uint32_t gqa_li = get_common_arg_val<uint32_t>(10);
    const uint32_t n_gqa_layers = get_common_arg_val<uint32_t>(11);
    const uint32_t sync_l1_addr = get_common_arg_val<uint32_t>(12);
    const uint32_t sem_ctrl_addr = get_semaphore(get_common_arg_val<uint32_t>(13));
    const uint32_t sem_qg_addr = get_semaphore(get_common_arg_val<uint32_t>(14));
    const uint32_t sem_qb_addr = get_semaphore(get_common_arg_val<uint32_t>(15));
    const uint32_t sem_kv_cur_addr = get_semaphore(get_common_arg_val<uint32_t>(16));
    const uint32_t sem_kv_wr_go_addr = get_semaphore(get_common_arg_val<uint32_t>(17));
    const uint32_t mcast_xy0 = (kh == 0u) ? get_common_arg_val<uint32_t>(20) : get_common_arg_val<uint32_t>(21);
    const uint32_t mcast_xy1 = (kh == 0u) ? get_common_arg_val<uint32_t>(22) : get_common_arg_val<uint32_t>(23);
    uint32_t px_lut[4];
    uint32_t py_lut[4];
    for (uint32_t i = 0u; i < 4u; ++i) {
        px_lut[i] = get_common_arg_val<uint32_t>(24u + i);
        py_lut[i] = get_common_arg_val<uint32_t>(28u + i);
    }
    const uint32_t root_xy = gdw_packed_xy_from_s(kh, 0u, gx, half_y, px_lut, py_lut);
    const uint32_t kprep_xy = gdw_packed_xy_from_s(kh, 8u, gx, half_y, px_lut, py_lut);
    const uint32_t vprep_xy = gdw_packed_xy_from_s(kh, 9u, gx, half_y, px_lut, py_lut);
    uint32_t sel_addr = 0u;
    if constexpr (USE_QSA != 0u) {
        sel_addr = get_common_arg_val<uint32_t>(32);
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

    constexpr tt::CBIndex cb_q = tt::CBIndex::c_0;
    constexpr tt::CBIndex cb_k_blk = tt::CBIndex::c_1;
    constexpr tt::CBIndex cb_v_blk = tt::CBIndex::c_2;
    constexpr tt::CBIndex cb_prep_x = tt::CBIndex::c_3;
    constexpr tt::CBIndex cb_prep_w = tt::CBIndex::c_4;
    constexpr tt::CBIndex cb_cs = tt::CBIndex::c_5;
    constexpr tt::CBIndex cb_fwht = tt::CBIndex::c_6;
    constexpr tt::CBIndex cb_k_sc = tt::CBIndex::c_7;
    constexpr tt::CBIndex cb_v_sc = tt::CBIndex::c_8;
    constexpr tt::CBIndex cb_prep_32 = tt::CBIndex::c_9;
    constexpr tt::CBIndex cb_ctrl = tt::CBIndex::c_10;
    constexpr tt::CBIndex cb_kvpt = tt::CBIndex::c_11;
    constexpr tt::CBIndex cb_rcache = tt::CBIndex::c_12;
    constexpr tt::CBIndex cb_kv_raw = tt::CBIndex::c_13;
    constexpr tt::CBIndex cb_kv_cur = tt::CBIndex::c_14;
    constexpr tt::CBIndex cb_prep_out = tt::CBIndex::c_20;
    constexpr tt::CBIndex cb_kv_out = tt::CBIndex::c_21;

    constexpr uint32_t kv_tbytes = (KV_MODE == 4u) ? BH_TILE_BFP4 : BH_TILE_BF16;
    constexpr uint32_t blk_bytes = (KV_MODE == 3u) ? BH_TQ3_BLK_BYTES : (8u * kv_tbytes);
    constexpr uint32_t kv_x4_cap = (KV_MODE == 4u) ? 4u : 2u;
    constexpr uint32_t kv_cb_blks = (KV_MODE == 4u) ? 8u : 4u;

    const uint32_t l1_ctrl = get_write_ptr(cb_ctrl);
    const uint32_t l1_kvpt = get_write_ptr(cb_kvpt);
    const uint32_t l1_rcache = get_write_ptr(cb_rcache);
    const uint32_t l1_sel = l1_rcache + 8192u;
    const uint32_t l1_kvraw = get_write_ptr(cb_kv_raw);
    const uint32_t l1_kvcur = get_write_ptr(cb_kv_cur);

    volatile tt_l1_ptr uint32_t* sem_ctrl = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(sem_ctrl_addr);
    volatile tt_l1_ptr uint32_t* sem_qg = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(sem_qg_addr);
    volatile tt_l1_ptr uint32_t* sem_qb = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(sem_qb_addr);
    volatile tt_l1_ptr uint32_t* sem_kv_cur = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(sem_kv_cur_addr);

    if (s == 0u) {
        uint64_t ctrl_noc0 = s_ctrl.get_noc_addr(0u);
        noc_async_read_one_packet(ctrl_noc0, l1_ctrl, 64u);
        noc_async_read_one_packet(ctrl_noc0 + 16384u, l1_ctrl + 64u, 192u);
        if constexpr (PAIR_MODE == 2u) {
            noc_async_read_one_packet(ctrl_noc0 + 32768u, l1_ctrl + 256u, 128u);
        } else {
            noc_async_read_one_packet(ctrl_noc0 + 32896u, l1_ctrl + 256u, 128u);
        }
        noc_async_read_one_packet(ctrl_noc0 + 33280u, l1_ctrl + 384u, 64u);
        if constexpr (PAIR_MODE == 0u) {
            noc_async_read_page(gqa_li, s_kvpt, l1_kvpt);
        }
        if constexpr (USE_QSA != 0u) {
            noc_async_read_page(0u, s_sel, l1_sel);
        }
        noc_async_read_barrier();
        invalidate_l1_cache();

        CtrlCompactGqa* ch = reinterpret_cast<CtrlCompactGqa*>(l1_ctrl);
        ch->l1_one = 1u;
        const uint32_t l1_one_addr = l1_ctrl + offsetof(CtrlCompactGqa, l1_one);
        gd_fence(l1_one_addr);

        if constexpr (S_HALF > 1u) {
            gd_mcast_write(l1_ctrl, gd_mcast_noc(mcast_xy0, mcast_xy1, l1_ctrl), 448u, S_HALF - 1u);
            if constexpr (PAIR_MODE == 0u) {
                if ((ch->ctrl_flags & 1u) == 0u) {
                    gd_mcast_write(l1_kvpt, gd_mcast_noc(mcast_xy0, mcast_xy1, l1_kvpt), BH_KV_PAGE_TABLE_BYTES, S_HALF - 1u);
                }
            }
            if constexpr (USE_QSA != 0u) {
                gd_mcast_write(l1_sel, gd_mcast_noc(mcast_xy0, mcast_xy1, l1_sel), 256u, S_HALF - 1u);
            }
            noc_async_write_barrier();
            gd_mcast_flag(l1_one_addr, gd_mcast_noc(mcast_xy0, mcast_xy1, sem_ctrl_addr), S_HALF - 1u);
            noc_async_writes_flushed();
        }
    } else {
        noc_semaphore_wait(sem_ctrl, 1u);
        gd_sem_reset0(sem_ctrl);
        invalidate_l1_cache();
    }

    const CtrlCompactGqa* hdr = reinterpret_cast<const CtrlCompactGqa*>(l1_ctrl);
    uint32_t m_tokens = hdr->m_tokens;
    uint32_t n_units_v = 1u;
    uint32_t unit_off[16];
    uint32_t unit_k[16];
    uint32_t unit_seq[16];
    if constexpr (PAIR_MODE == 2u) {
        if (m_tokens == 0u) {
            m_tokens = 1u;
        }
        if (m_tokens > 32u) {
            m_tokens = 32u;
        }
        n_units_v = hdr->pos0;
        if (n_units_v == 0u) {
            n_units_v = 1u;
        }
        if (n_units_v > 16u) {
            n_units_v = 16u;
        }
        const int32_t* par_p = reinterpret_cast<const int32_t*>(l1_ctrl + 288u);
        for (uint32_t u = 0u; u < n_units_v; ++u) {
            uint32_t pk = static_cast<uint32_t>(par_p[u]);
            unit_off[u] = (pk >> 8) & 0xFFu;
            uint32_t ku = pk & 0xFFu;
            unit_k[u] = (ku == 0u) ? 1u : ((ku > 4u) ? 4u : ku);
            unit_seq[u] = ((pk >> 16) != 0u || u >= 8u) ? ((pk >> 16) & 0xFu) : (hdr->row_seq[u] & 0xFu);
        }
    } else if constexpr (PAIR_MODE == 1u) {
        if (m_tokens < 2u) {
            m_tokens = 2u;
        }
        if (m_tokens > 16u) {
            m_tokens = 16u;
        }
        m_tokens &= ~1u;
        n_units_v = m_tokens >> 1;
        for (uint32_t u = 0u; u < n_units_v; ++u) {
            unit_off[u] = u << 1;
            unit_k[u] = 2u;
            unit_seq[u] = hdr->row_seq[u] & 0xFu;
        }
    } else {
        if (m_tokens == 0u) {
            m_tokens = 1u;
        }
        if (m_tokens > 8u) {
            m_tokens = 8u;
        }
        n_units_v = m_tokens;
        for (uint32_t u = 0u; u < n_units_v; ++u) {
            unit_off[u] = u;
            unit_k[u] = 1u;
            unit_seq[u] = hdr->row_seq[u] & 0xFu;
        }
    }
    const uint32_t kv_len = hdr->kv_len;
    const uint32_t is_tree = hdr->is_tree;
    const uint32_t is_multi_seq = (PAIR_MODE != 0u) ? 1u : (hdr->ctrl_flags & 1u);
    const uint32_t n_units = n_units_v;
    const uint32_t max_ctx_tiles = max_ctx >> 5;

    uint32_t n_sel_qsa = 0u;
    uint16_t sel_ids[64];
    if constexpr (USE_QSA != 0u && PAIR_MODE == 0u) {
        if (is_multi_seq == 0u) {
            const uint32_t n_fp_qsa = kv_len >> 5;
            if (n_fp_qsa > 64u) {
                const uint16_t* sp_sel = reinterpret_cast<const uint16_t*>(l1_sel);
                uint32_t ns = sp_sel[0];
                if (ns > 64u) {
                    ns = 64u;
                }
                n_sel_qsa = ns;
                for (uint32_t i = 0u; i < ns; ++i) {
                    uint32_t id = static_cast<uint32_t>(sp_sel[1u + i]);
                    if (id >= n_fp_qsa) {
                        id = n_fp_qsa - 1u;
                    }
                    sel_ids[i] = static_cast<uint16_t>(id);
                }
            }
        }
    }

    uint32_t row_blk_start[16];
    uint32_t row_blk_end[16];
    uint32_t row_n_act[16];
    uint32_t row_rem_past[16];
    uint32_t row_full_past[16];
    uint32_t row_col_mask[16];
    uint32_t total_parts_expected = 0u;
    uint32_t my_any_work = 0u;
    uint32_t my_r = 0u;
    uint32_t my_sub = 0u;
    uint32_t my_bs = 0u;
    uint32_t my_be = 0u;

    constexpr uint32_t MAX_SPLITS = (S_HALF > 8u) ? 8u : S_HALF;
    if constexpr (PAIR_MODE == 0u) {
        if (is_multi_seq == 0u) {
            uint32_t n_full_past = kv_len >> 5;
            uint32_t rem_past = kv_len & 31u;
            uint32_t eff_full = (n_sel_qsa > 0u) ? n_sel_qsa : n_full_past;
            uint32_t bs = 0u, be = 0u, na = 1u;
            compute_split_range(eff_full, s, MAX_SPLITS, bs, be, na);
            row_blk_start[0] = bs;
            row_blk_end[0] = be;
            row_n_act[0] = na;
            row_rem_past[0] = rem_past;
            row_full_past[0] = n_full_past;
            total_parts_expected = na;
            my_any_work = (s < na) ? 1u : 0u;
            for (uint32_t r = 0u; r < m_tokens; ++r) {
                if (is_tree != 0u) {
                    row_col_mask[r] = static_cast<uint32_t>(hdr->anc_mask[r] & 0xFFu);
                } else {
                    row_col_mask[r] = (1u << (r + 1u)) - 1u;
                }
            }
        }
    }
    if (is_multi_seq != 0u) {
        constexpr uint32_t MIN_BLKS_MSEQ = (KV_MODE == 3u) ? 1u : ((KV_MODE == 4u) ? 4u : 2u);
        const uint32_t sub0_end = (n_units <= 8u) ? 10u : (10u + (n_units - 8u));
        uint32_t extra_splits = (S_HALF > sub0_end) ? ((S_HALF - sub0_end) / n_units) : 0u;
        uint32_t max_multi_splits = 1u + extra_splits;
        if (max_multi_splits > 8u) {
            max_multi_splits = 8u;
            extra_splits = 7u;
        }
        for (uint32_t r = 0u; r < n_units; ++r) {
            int32_t p = hdr->pos_ids[unit_off[r]];
            uint32_t klen_r = (p > 0) ? static_cast<uint32_t>(p) : 0u;
            uint32_t nf = klen_r >> 5;
            uint32_t rm = klen_r & 31u;
            uint32_t bs = 0u, be = 0u, na = 1u;
            compute_split_range_mseq(nf, 0u, max_multi_splits, MIN_BLKS_MSEQ, bs, be, na);
            row_n_act[r] = na;
            row_rem_past[r] = rm;
            row_full_past[r] = nf;
            row_col_mask[r] = (KV_MODE == 3u) ? 1u : (1u << (r & 7u));
            total_parts_expected += na;
        }
        bool has_slot = false;
        if (s < 8u && s < n_units) {
            my_r = s;
            my_sub = 0u;
            has_slot = true;
        } else if (n_units > 8u && s >= 10u && s < sub0_end) {
            my_r = 8u + (s - 10u);
            my_sub = 0u;
            has_slot = true;
        } else if (s >= sub0_end && extra_splits > 0u) {
            uint32_t idx = s - sub0_end;
            uint32_t u = idx / extra_splits;
            if (u < n_units) {
                my_r = u;
                my_sub = 1u + (idx - u * extra_splits);
                has_slot = true;
            }
        }
        if (has_slot && my_sub < row_n_act[my_r]) {
            uint32_t dummy_na = 1u;
            compute_split_range_mseq(row_full_past[my_r], my_sub, max_multi_splits, MIN_BLKS_MSEQ, my_bs, my_be, dummy_na);
            my_any_work = 1u;
        }
    }

    volatile uint32_t* sp = reinterpret_cast<volatile uint32_t*>(sync_l1_addr);
    sp[1] = m_tokens;
    sp[2] = (PAIR_MODE == 2u) ? n_units : is_multi_seq;
    sp[3] = total_parts_expected;
    sp[4] = my_any_work;
    sp[5] = (is_multi_seq == 0u) ? (row_blk_end[0] - row_blk_start[0]) : (my_be - my_bs);
    sp[6] = (is_multi_seq == 0u) ? row_rem_past[0] : ((my_any_work != 0u) ? row_rem_past[my_r] : 0u);
    sp[7] = (is_multi_seq == 0u) ? row_n_act[0] : ((my_any_work != 0u) ? ((my_r << 16) | my_sub) : 0u);
    if constexpr (PAIR_MODE == 0u) {
        for (uint32_t r = 0u; r < m_tokens; ++r) {
            sp[8u + r] = row_col_mask[r];
        }
    } else if constexpr (PAIR_MODE == 2u) {
        for (uint32_t u = 0u; u < n_units; ++u) {
            uint32_t pk_w = (unit_seq[u] << 16) | (unit_off[u] << 8) | unit_k[u];
            if (u < 8u) {
                sp[8u + u] = pk_w;
            } else {
                sp[33u + (u - 8u)] = pk_w;
            }
        }
    }
    if (is_multi_seq != 0u) {
        for (uint32_t r = 0u; r < n_units; ++r) {
            if (r < 8u) {
                sp[20u + r] = row_n_act[r];
            } else {
                sp[49u + (r - 8u)] = row_n_act[r];
            }
        }
    }
    sp[16] = 0u;
    sp[32] = 0u;
    sp[48] = 0u;
    sp[64] = 0u;
    gd_fence(sync_l1_addr + 256u);
    asm volatile("fence rw, rw" ::: "memory");
    sp[0] = 0x80000000u | (m_tokens << 1) | is_multi_seq;
    gd_fence(sync_l1_addr);
    do {
        invalidate_l1_cache();
        asm volatile("fence" ::: "memory");
    } while (sp[16] == 0u || sp[32] == 0u || sp[48] == 0u || sp[64] == 0u);
    asm volatile("fence rw, rw" ::: "memory");
    for (uint32_t i = 0u; i <= 64u; ++i) {
        sp[i] = 0u;
    }
    gd_fence(sync_l1_addr + 256u);

    if constexpr (KV_MODE != 0u) {
        if (s < 10u) {
            cb_reserve_back(cb_fwht, 2u);
            uint32_t l_fw = get_write_ptr(cb_fwht);
            noc_async_read_page(0u, s_fwht, l_fw);
            noc_async_read_page(1u, s_fwht, l_fw + 2048u);
            noc_async_read_barrier();
            cb_push_back(cb_fwht, 2u);
        }
    }

    cb_reserve_back(cb_q, m_tokens << 3);
    const uint32_t l1_q_base = get_write_ptr(cb_q);

    if (s < 8u) {
        const uint32_t h = (kh << 3) + s;
        const uint32_t q_base = h << 4;
        const uint32_t n_chunks = (PAIR_MODE != 0u) ? ((m_tokens + 7u) >> 3) : 1u;
        for (uint32_t ck = 0u; ck < n_chunks; ++ck) {
            const uint32_t r_off = ck << 3;
            const uint32_t c_rows = (m_tokens - r_off > 8u) ? 8u : (m_tokens - r_off);
            cb_reserve_back(cb_prep_x, 8u);
            cb_reserve_back(cb_prep_w, 8u);
            const uint32_t lx = get_write_ptr(cb_prep_x);
            const uint32_t lw = get_write_ptr(cb_prep_w);
            for (uint32_t d = 0u; d < 8u; ++d) {
                read_bf16_32_chunk8_to_8(s_qf.get_noc_addr(q_base + d), lx + (d << 9), ck);
                read_bf16_32_to_8(s_qn.get_noc_addr(d), lw + (d << 9));
            }
            noc_async_read_barrier();
            cb_push_back(cb_prep_x, 8u);
            cb_push_back(cb_prep_w, 8u);

            cb_reserve_back(cb_cs, 4u);
            fill_rope_tiles_8x32(hdr->pos_ids + r_off, c_rows, l1_rcache, get_write_ptr(cb_cs), s_rope);
            cb_push_back(cb_cs, 4u);

            cb_wait_front(cb_prep_out, 8u);
            invalidate_l1_cache();
            const uint32_t l_pout = get_read_ptr(cb_prep_out);
            if (s == 0u) {
                for (uint32_t ri = 0u; ri < c_rows; ++ri) {
                    const uint32_t r = r_off + ri;
                    for (uint32_t d = 0u; d < 8u; ++d) {
                        copy_tile8_row_to_tile8(l_pout + (d << 9), ri, l1_q_base + (((r << 3) + d) << 9), 0u);
                    }
                }
            } else {
                for (uint32_t ri = 0u; ri < c_rows; ++ri) {
                    const uint32_t r = r_off + ri;
                    for (uint32_t d = 0u; d < 8u; ++d) {
                        const uint32_t src_t = l_pout + (d << 9);
                        const uint32_t dst_t = l1_q_base + (((r << 3) + d) << 9);
                        noc_async_write(src_t + (ri << 5), gd_core_noc(root_xy, dst_t + (s << 5)), 32u);
                        noc_async_write(src_t + 256u + (ri << 5), gd_core_noc(root_xy, dst_t + 256u + (s << 5)), 32u);
                    }
                }
                noc_async_write_barrier();
            }
            cb_pop_front(cb_prep_out, 8u);
        }
        if (s == 0u) {
            gd_fence(l1_q_base + (m_tokens << 12) - 4u);
            noc_semaphore_wait(sem_qg, 7u);
            gd_sem_reset0(sem_qg);
            if constexpr (S_HALF > 1u) {
                const uint32_t q_bytes = m_tokens << 12;
                gd_mcast_write(l1_q_base, gd_mcast_noc(mcast_xy0, mcast_xy1, l1_q_base), q_bytes, S_HALF - 1u);
                noc_async_write_barrier();
                const uint32_t l1_one_addr = l1_ctrl + offsetof(CtrlCompactGqa, l1_one);
                gd_mcast_flag(l1_one_addr, gd_mcast_noc(mcast_xy0, mcast_xy1, sem_qb_addr), S_HALF - 1u);
                noc_async_writes_flushed();
            }
        } else {
            noc_semaphore_inc(gd_core_noc(root_xy, sem_qg_addr), 1u);
            noc_async_atomic_barrier();
            noc_semaphore_wait(sem_qb, 1u);
            gd_sem_reset0(sem_qb);
        }
    } else if (s == 8u) {
        const uint32_t kv_base = kh << 3;
        const uint32_t n_chunks = (PAIR_MODE != 0u) ? ((m_tokens + 7u) >> 3) : 1u;
        constexpr tt::CBIndex cb_k_dst = (KV_MODE == 0u) ? cb_kv_out : cb_prep_32;
        cb_reserve_back(cb_k_dst, 8u);
        const uint32_t l_kdst = get_write_ptr(cb_k_dst);
        for (uint32_t ck = 0u; ck < n_chunks; ++ck) {
            const uint32_t r_off = ck << 3;
            const uint32_t c_rows = (m_tokens - r_off > 8u) ? 8u : (m_tokens - r_off);
            cb_reserve_back(cb_prep_x, 8u);
            cb_reserve_back(cb_prep_w, 8u);
            const uint32_t lx = get_write_ptr(cb_prep_x);
            const uint32_t lw = get_write_ptr(cb_prep_w);
            for (uint32_t d = 0u; d < 8u; ++d) {
                read_bf16_32_chunk8_to_8(s_kr.get_noc_addr(kv_base + d), lx + (d << 9), ck);
                read_bf16_32_to_8(s_kn.get_noc_addr(d), lw + (d << 9));
            }
            noc_async_read_barrier();
            cb_push_back(cb_prep_x, 8u);
            cb_push_back(cb_prep_w, 8u);

            cb_reserve_back(cb_cs, 4u);
            fill_rope_tiles_8x32(hdr->pos_ids + r_off, c_rows, l1_rcache, get_write_ptr(cb_cs), s_rope);
            cb_push_back(cb_cs, 4u);

            cb_wait_front(cb_prep_out, 8u);
            invalidate_l1_cache();
            const uint32_t l_pout = get_read_ptr(cb_prep_out);
            for (uint32_t d = 0u; d < 8u; ++d) {
                expand_tile8_to_tile32_chunk_masked(l_pout + (d << 9), l_kdst + (d << 11), ck, c_rows);
            }
            cb_pop_front(cb_prep_out, 8u);
        }
        gd_fence(l_kdst + 16380u);
        cb_push_back(cb_k_dst, 8u);

        noc_semaphore_wait(sem_qb, 1u);
        gd_sem_reset0(sem_qb);
    } else if (s == 9u) {
        const uint32_t kv_base = kh << 3;
        if constexpr (KV_MODE == 0u) {
            cb_reserve_back(cb_kv_out, 8u);
            const uint32_t l_vo = get_write_ptr(cb_kv_out);
            for (uint32_t d = 0u; d < 8u; ++d) {
                noc_async_read_page(kv_base + d, s_vr, l_vo + (d << 11));
            }
            noc_async_read_barrier();
            invalidate_l1_cache();
            for (uint32_t d = 0u; d < 8u; ++d) {
                zero_tile32_rows_from(l_vo + (d << 11), m_tokens);
            }
            gd_fence(l_vo + 16380u);
            cb_push_back(cb_kv_out, 8u);
        } else {
            cb_reserve_back(cb_prep_32, 8u);
            const uint32_t l_p32 = get_write_ptr(cb_prep_32);
            for (uint32_t d = 0u; d < 8u; ++d) {
                noc_async_read_page(kv_base + d, s_vr, l_p32 + (d << 11));
            }
            noc_async_read_barrier();
            invalidate_l1_cache();
            for (uint32_t d = 0u; d < 8u; ++d) {
                zero_tile32_rows_from(l_p32 + (d << 11), m_tokens);
            }
            gd_fence(l_p32 + 16380u);
            cb_push_back(cb_prep_32, 8u);
        }

        noc_semaphore_wait(sem_qb, 1u);
        gd_sem_reset0(sem_qb);
    } else {
        if (is_multi_seq != 0u && my_any_work != 0u && my_bs < my_be) {
            const uint32_t seq_r = unit_seq[my_r];
            const uint32_t max_blk_r = row_full_past[my_r];
            const uint32_t kvpt_need = (((max_blk_r >> 7) + 1u) * 8u + 63u) & ~63u;
            const uint32_t kvpt_bytes = (kvpt_need < BH_KV_PAGE_TABLE_BYTES) ? kvpt_need : BH_KV_PAGE_TABLE_BYTES;
            noc_async_read_one_packet(s_kvpt.get_noc_addr(seq_r * n_gqa_layers + gqa_li), l1_kvpt, kvpt_bytes);
        }
        noc_semaphore_wait(sem_qb, 1u);
        gd_sem_reset0(sem_qb);
    }

    cb_push_back(cb_q, m_tokens << 3);

    const uint32_t* kvpt = reinterpret_cast<const uint32_t*>(l1_kvpt);

    auto map_past_blk = [&](uint32_t idx) -> uint32_t {
        if constexpr (USE_QSA != 0u) {
            if (is_multi_seq == 0u && n_sel_qsa > 0u) {
                return (idx < n_sel_qsa) ? static_cast<uint32_t>(sel_ids[idx]) : ((row_full_past[0] > 0u) ? (row_full_past[0] - 1u) : 0u);
            }
        }
        return idx;
    };

    auto load_paged_kv_pair = [&](uint32_t b0, uint32_t cnt, bool mapped, uint32_t tq3_rows = 32u) {
        const uint32_t n_tiles = cnt << 3;
        if constexpr (KV_MODE == 3u) {
            const uint32_t v_raw_base = l1_kvraw + cnt * BH_TQ3_BLK_BYTES;
            for (uint32_t j = 0u; j < cnt; ++j) {
                uint32_t ab = mapped ? map_past_blk(b0 + j) : (b0 + j);
                uint32_t sb = (max_ctx_tiles > 0u) ? (ab % max_ctx_tiles) : ab;
                noc_async_read_one_packet(paged_kv_noc_tq3(kvpt, 0u, kh, sb), l1_kvraw + j * BH_TQ3_BLK_BYTES, BH_TQ3_BLK_BYTES);
                noc_async_read_one_packet(paged_kv_noc_tq3(kvpt, 1u, kh, sb), v_raw_base + j * BH_TQ3_BLK_BYTES, BH_TQ3_BLK_BYTES);
            }
            noc_async_read_barrier();
            invalidate_l1_cache();
            cb_reserve_back(cb_k_blk, n_tiles);
            cb_reserve_back(cb_k_sc, cnt);
            uint32_t l_kdst = get_write_ptr(cb_k_blk);
            uint32_t l_ksc = get_write_ptr(cb_k_sc);
            for (uint32_t j = 0u; j < cnt; ++j) {
                tq3_unpack_rows_8x32sc(l1_kvraw + j * BH_TQ3_BLK_BYTES, l_kdst + (j << 14), l_ksc + (j << 9), tq3_rows);
            }
            cb_push_back(cb_k_blk, n_tiles);
            cb_push_back(cb_k_sc, cnt);
            cb_reserve_back(cb_v_blk, n_tiles);
            cb_reserve_back(cb_v_sc, cnt);
            uint32_t l_vdst = get_write_ptr(cb_v_blk);
            uint32_t l_vsc = get_write_ptr(cb_v_sc);
            for (uint32_t j = 0u; j < cnt; ++j) {
                tq3_unpack_rows_8x32sc(v_raw_base + j * BH_TQ3_BLK_BYTES, l_vdst + (j << 14), l_vsc + (j << 9), tq3_rows);
            }
            cb_push_back(cb_v_blk, n_tiles);
            cb_push_back(cb_v_sc, cnt);
        } else {
            cb_reserve_back(cb_k_blk, n_tiles);
            cb_reserve_back(cb_v_blk, n_tiles);
            uint32_t l_kdst = get_write_ptr(cb_k_blk);
            uint32_t l_vdst = get_write_ptr(cb_v_blk);
            for (uint32_t j = 0u; j < cnt; ++j) {
                uint32_t ab = mapped ? map_past_blk(b0 + j) : (b0 + j);
                uint32_t sb = (max_ctx_tiles > 0u) ? (ab % max_ctx_tiles) : ab;
                uint32_t lkd = l_kdst + j * (8u * kv_tbytes);
                uint32_t lvd = l_vdst + j * (8u * kv_tbytes);
                for (uint32_t d = 0u; d < 8u; ++d) {
                    noc_async_read_one_packet(paged_kv_noc_tile(kvpt, 0u, kh, sb, d, kv_tbytes), lkd + d * kv_tbytes, kv_tbytes);
                    noc_async_read_one_packet(paged_kv_noc_tile(kvpt, 1u, kh, sb, d, kv_tbytes), lvd + d * kv_tbytes, kv_tbytes);
                }
            }
            noc_async_read_barrier();
            cb_push_back(cb_k_blk, n_tiles);
            cb_push_back(cb_v_blk, n_tiles);
        }
    };

    auto push_cur_kv_block = [&](tt::CBIndex cb_dst, tt::CBIndex cb_sc_dst, uint32_t is_v, uint32_t valid_rows) {
        const uint32_t src_addr = l1_kvcur + (is_v ? blk_bytes : 0u);
        if constexpr (KV_MODE == 3u) {
            cb_reserve_back(cb_dst, 8u);
            cb_reserve_back(cb_sc_dst, 1u);
            tq3_unpack_rows_8x32sc(src_addr, get_write_ptr(cb_dst), get_write_ptr(cb_sc_dst), valid_rows);
            cb_push_back(cb_dst, 8u);
            cb_push_back(cb_sc_dst, 1u);
        } else {
            cb_reserve_back(cb_dst, 8u);
            uint32_t l_dst = get_write_ptr(cb_dst);
            copy_bytes_u32(src_addr, l_dst, 8u * kv_tbytes);
            gd_fence(l_dst + 8u * kv_tbytes - 4u);
            cb_push_back(cb_dst, 8u);
        }
    };

    uint32_t cb_kv_used = 0u;
    if constexpr (PAIR_MODE == 0u) {
        if (is_multi_seq == 0u) {
            if (my_any_work != 0u) {
                if (s == 0u) {
                    if (row_rem_past[0] != 0u) {
                        load_paged_kv_pair(row_full_past[0], 1u, false);
                        cb_kv_used = (cb_kv_used + 1u) & (kv_cb_blks - 1u);
                    }
                    noc_semaphore_inc(gd_core_noc(kprep_xy, sem_kv_wr_go_addr), 1u);
                    noc_semaphore_inc(gd_core_noc(vprep_xy, sem_kv_wr_go_addr), 1u);
                    noc_async_atomic_barrier();
                    noc_semaphore_wait(sem_kv_cur, 2u);
                    gd_sem_reset0(sem_kv_cur);
                    invalidate_l1_cache();
                    push_cur_kv_block(cb_k_blk, cb_k_sc, 0u, m_tokens);
                    push_cur_kv_block(cb_v_blk, cb_v_sc, 1u, m_tokens);
                    cb_kv_used = (cb_kv_used + 1u) & (kv_cb_blks - 1u);
                }
                const uint32_t b_start = row_blk_start[0];
                const uint32_t b_end = row_blk_end[0];
                uint32_t blk = b_start;
                while (blk < b_end) {
                    uint32_t cur = b_end - blk;
                    if (cur > kv_x4_cap) {
                        cur = kv_x4_cap;
                    }
                    uint32_t rem_wrap = kv_cb_blks - cb_kv_used;
                    if (cur > rem_wrap) {
                        cur = rem_wrap;
                    }
                    load_paged_kv_pair(blk, cur, true);
                    cb_kv_used = (cb_kv_used + cur) & (kv_cb_blks - 1u);
                    blk += cur;
                }
            }
        }
    }
    if (is_multi_seq != 0u && my_any_work != 0u) {
        const uint32_t seq_r = unit_seq[my_r];
        const bool need_kvpt = (my_bs < my_be) || (my_sub == 0u && row_rem_past[my_r] != 0u);
        if (need_kvpt) {
            const bool already_have_kvpt = (PAIR_MODE == 0u && s == 0u && seq_r == 0u);
            if (!already_have_kvpt) {
                if (my_sub == 0u) {
                    const uint32_t max_blk_r = row_full_past[my_r];
                    const uint32_t kvpt_need = (((max_blk_r >> 7) + 1u) * 8u + 63u) & ~63u;
                    const uint32_t kvpt_bytes = (kvpt_need < BH_KV_PAGE_TABLE_BYTES) ? kvpt_need : BH_KV_PAGE_TABLE_BYTES;
                    noc_async_read_one_packet(s_kvpt.get_noc_addr(seq_r * n_gqa_layers + gqa_li), l1_kvpt, kvpt_bytes);
                }
                noc_async_read_barrier();
                invalidate_l1_cache();
            }
        }
        if (my_sub == 0u) {
            if (row_rem_past[my_r] != 0u) {
                load_paged_kv_pair(row_full_past[my_r], 1u, false, row_rem_past[my_r]);
                cb_kv_used = (cb_kv_used + 1u) & (kv_cb_blks - 1u);
            }
            noc_semaphore_inc(gd_core_noc(kprep_xy, sem_kv_wr_go_addr), 1u);
            noc_semaphore_inc(gd_core_noc(vprep_xy, sem_kv_wr_go_addr), 1u);
            noc_async_atomic_barrier();
            noc_semaphore_wait(sem_kv_cur, 2u);
            gd_sem_reset0(sem_kv_cur);
            invalidate_l1_cache();
            const uint32_t cur_tq3_rows = (PAIR_MODE == 2u) ? unit_k[my_r] : ((PAIR_MODE == 1u) ? 2u : 1u);
            push_cur_kv_block(cb_k_blk, cb_k_sc, 0u, (KV_MODE == 3u) ? cur_tq3_rows : m_tokens);
            push_cur_kv_block(cb_v_blk, cb_v_sc, 1u, (KV_MODE == 3u) ? cur_tq3_rows : m_tokens);
            cb_kv_used = (cb_kv_used + 1u) & (kv_cb_blks - 1u);
        }
        uint32_t blk = my_bs;
        while (blk < my_be) {
            uint32_t cur = my_be - blk;
            if (cur > kv_x4_cap) {
                cur = kv_x4_cap;
            }
            uint32_t rem_wrap = kv_cb_blks - cb_kv_used;
            if (cur > rem_wrap) {
                cur = rem_wrap;
            }
            load_paged_kv_pair(blk, cur, false);
            cb_kv_used = (cb_kv_used + cur) & (kv_cb_blks - 1u);
            blk += cur;
        }
    }

    noc_async_write_barrier();
    noc_async_atomic_barrier();
}
