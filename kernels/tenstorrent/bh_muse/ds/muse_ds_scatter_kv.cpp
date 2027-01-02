#include <cstdint>
#include "api/dataflow/dataflow_api.h"
#include "../bh_muse_layout.hpp"

namespace {

FORCE_INLINE void mds_fence(uint32_t addr) {
    const uint32_t v = *reinterpret_cast<const volatile uint32_t*>(addr);
    asm volatile("addi zero, %0, 0" :: "r"(v) : "memory");
}

FORCE_INLINE uint32_t mds_ring_slot(uint32_t abs_pos, uint32_t ring_cap) {
    if (ring_cap <= 4u) {
        return (ring_cap > 0u) ? (abs_pos % ring_cap) : abs_pos;
    }
    return (abs_pos < 4u) ? abs_pos : (4u + ((abs_pos - 4u) % (ring_cap - 4u)));
}

static inline void mds_zero_tile(uint32_t l1_addr) {
    uint32_t* p = reinterpret_cast<uint32_t*>(l1_addr);
    for (uint32_t i = 0u; i < 512u; ++i) {
        p[i] = 0u;
    }
}

static inline void mds_copy_row(const uint16_t* src, uint32_t sr, uint16_t* dst, uint32_t dr) {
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

}

void kernel_main() {
    constexpr uint32_t USE_PATH = get_compile_time_arg_val(0);
    constexpr auto s_ctrl_args = TensorAccessorArgs<1>();
    constexpr auto s_src_args = TensorAccessorArgs<s_ctrl_args.next_compile_time_args_offset()>();
    constexpr auto s_dst_args = TensorAccessorArgs<s_src_args.next_compile_time_args_offset()>();

    const uint32_t ctrl_addr = get_arg_val<uint32_t>(0);
    const uint32_t src_addr = get_arg_val<uint32_t>(1);
    const uint32_t dst_addr = get_arg_val<uint32_t>(2);
    const uint32_t kv_nt = get_arg_val<uint32_t>(3);
    const uint32_t ring_tiles = get_arg_val<uint32_t>(4);
    const uint32_t start_col = get_arg_val<uint32_t>(5);
    const uint32_t num_cols = get_arg_val<uint32_t>(6);

    if (num_cols == 0u || kv_nt == 0u || ring_tiles == 0u) {
        return;
    }

    const auto s_ctrl = TensorAccessor(s_ctrl_args, ctrl_addr);
    const auto s_src = TensorAccessor(s_src_args, src_addr);
    const auto s_dst = TensorAccessor(s_dst_args, dst_addr);

    constexpr tt::CBIndex cb_ctrl = tt::CBIndex::c_0;
    constexpr tt::CBIndex cb_src = tt::CBIndex::c_1;
    constexpr tt::CBIndex cb_dst = tt::CBIndex::c_2;
    constexpr tt::CBIndex cb_pt = tt::CBIndex::c_3;

    const uint32_t l1_ctrl = get_write_ptr(cb_ctrl);
    const uint32_t l1_src = get_write_ptr(cb_src);
    const uint32_t l1_dst = get_write_ptr(cb_dst);

    for (uint32_t p = 0u; p < MUSE_CTRL_PAGES; ++p) {
        noc_async_read_page(p, s_ctrl, l1_ctrl + (p << 12));
    }
    noc_async_read_barrier();
    invalidate_l1_cache();

    const MuseCtrlHeader* hdr = reinterpret_cast<const MuseCtrlHeader*>(l1_ctrl);
    const uint32_t count = hdr->m_tokens;
    if (count == 0u) {
        return;
    }
    const uint32_t ring_cap = ring_tiles << 5;

    if constexpr (USE_PATH == 2u) {
        const uint32_t dl = get_arg_val<uint32_t>(7);
        const uint32_t is_v = get_arg_val<uint32_t>(8);
        const uint32_t l1_pt = get_write_ptr(cb_pt);
        noc_async_read_page(dl, s_dst, l1_pt);
        noc_async_read_barrier();
        invalidate_l1_cache();
        const uint32_t* ring_addrs = reinterpret_cast<const uint32_t*>(l1_pt) + (is_v ? 16u : 0u);
        uint64_t door[8];
        for (uint32_t b = 0u; b < 8u; ++b) {
            door[b] = get_noc_addr_from_bank_id<true>(b, 0u);
        }
        auto rd_ring = [&](uint32_t seq_s, uint32_t page, uint32_t l1_addr) {
            noc_async_read_one_packet(door[page & 7u] + ring_addrs[seq_s] + ((page >> 3) << 11), l1_addr, 2048u);
        };
        auto wr_ring = [&](uint32_t seq_s, uint32_t page, uint32_t l1_addr) {
            noc_async_write_one_packet(l1_addr, door[page & 7u] + ring_addrs[seq_s] + ((page >> 3) << 11), 2048u);
        };

        for (uint32_t ci = 0u; ci < num_cols; ++ci) {
            const uint32_t td = start_col + ci;
            if (td >= kv_nt) {
                break;
            }
            noc_async_read_page(td, s_src, l1_src);
            noc_async_read_barrier();
            invalidate_l1_cache();

            uint32_t open_seq = 0xFFFFFFFFu;
            uint32_t open_dblk = 0xFFFFFFFFu;
            for (uint32_t step = 0u; step < count; ++step) {
                uint32_t src_tok = static_cast<uint32_t>(hdr->parent[step]) & 31u;
                uint32_t seq_s = hdr->row_seq[step] & 15u;
                uint32_t abs_pos = hdr->row_kv_len[step];
                uint32_t slot = mds_ring_slot(abs_pos, ring_cap);
                uint32_t d_blk = slot >> 5;
                uint32_t d_r = slot & 31u;
                if (seq_s != open_seq || d_blk != open_dblk) {
                    if (open_dblk != 0xFFFFFFFFu) {
                        mds_fence(l1_dst + 2044u);
                        asm volatile("fence rw, rw" ::: "memory");
                        wr_ring(open_seq, open_dblk * kv_nt + td, l1_dst);
                        noc_async_write_barrier();
                    }
                    open_seq = seq_s;
                    open_dblk = d_blk;
                    if (d_r == 0u && abs_pos < 32u) {
                        mds_zero_tile(l1_dst);
                    } else {
                        rd_ring(seq_s, d_blk * kv_nt + td, l1_dst);
                        noc_async_read_barrier();
                        invalidate_l1_cache();
                    }
                }
                mds_copy_row(reinterpret_cast<const uint16_t*>(l1_src), src_tok, reinterpret_cast<uint16_t*>(l1_dst), d_r);
            }
            if (open_dblk != 0xFFFFFFFFu) {
                mds_fence(l1_dst + 2044u);
                asm volatile("fence rw, rw" ::: "memory");
                wr_ring(open_seq, open_dblk * kv_nt + td, l1_dst);
                noc_async_write_barrier();
            }
        }
        return;
    }

    const uint32_t pos0 = hdr->pos0;
    for (uint32_t ci = 0u; ci < num_cols; ++ci) {
        const uint32_t td = start_col + ci;
        if (td >= kv_nt) {
            break;
        }
        uint32_t cached_stm = 0xFFFFFFFFu;
        uint32_t open_dblk = 0xFFFFFFFFu;
        for (uint32_t step = 0u; step < count; ++step) {
            uint32_t src_tok = (USE_PATH != 0u) ? (static_cast<uint32_t>(hdr->parent[step]) & 31u) : step;
            uint32_t s_tm = src_tok >> 5;
            uint32_t s_r = src_tok & 31u;
            uint32_t slot = mds_ring_slot(pos0 + step, ring_cap);
            uint32_t d_blk = slot >> 5;
            uint32_t d_r = slot & 31u;
            if (s_tm != cached_stm) {
                noc_async_read_page(s_tm * kv_nt + td, s_src, l1_src);
                noc_async_read_barrier();
                invalidate_l1_cache();
                cached_stm = s_tm;
            }
            if (d_blk != open_dblk) {
                if (open_dblk != 0xFFFFFFFFu) {
                    mds_fence(l1_dst + 2044u);
                    asm volatile("fence rw, rw" ::: "memory");
                    noc_async_write_page(open_dblk * kv_nt + td, s_dst, l1_dst);
                    noc_async_write_barrier();
                }
                open_dblk = d_blk;
                if (d_r == 0u && pos0 + step < 32u) {
                    mds_zero_tile(l1_dst);
                } else {
                    noc_async_read_page(d_blk * kv_nt + td, s_dst, l1_dst);
                    noc_async_read_barrier();
                    invalidate_l1_cache();
                }
            }
            mds_copy_row(reinterpret_cast<const uint16_t*>(l1_src), s_r, reinterpret_cast<uint16_t*>(l1_dst), d_r);
        }
        if (open_dblk != 0xFFFFFFFFu) {
            mds_fence(l1_dst + 2044u);
            asm volatile("fence rw, rw" ::: "memory");
            noc_async_write_page(open_dblk * kv_nt + td, s_dst, l1_dst);
            noc_async_write_barrier();
        }
    }
}
