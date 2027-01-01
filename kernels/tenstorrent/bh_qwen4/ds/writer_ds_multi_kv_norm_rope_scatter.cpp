#include <cstdint>
#include "api/dataflow/dataflow_api.h"

namespace {

FORCE_INLINE void l1_fence_dkrs_w(uint32_t addr) {
    const uint32_t v = *reinterpret_cast<const volatile uint32_t*>(addr);
    asm volatile("addi zero, %0, 0" :: "r"(v) : "memory");
}

FORCE_INLINE uint32_t ds_ring_slot_dkrs(uint32_t abs_pos, uint32_t ring_cap) {
    if (ring_cap <= 4u) {
        return (ring_cap > 0u) ? (abs_pos % ring_cap) : abs_pos;
    }
    return (abs_pos < 4u) ? abs_pos : (4u + ((abs_pos - 4u) % (ring_cap - 4u)));
}

FORCE_INLINE void zero_tiles32_4_dkrs(uint32_t l1_addr) {
    uint32_t* p = reinterpret_cast<uint32_t*>(l1_addr);
    for (uint32_t i = 0u; i < 2048u; ++i) {
        p[i] = 0u;
    }
}

template <uint32_t TALL>
FORCE_INLINE void copy_tile_row_to_tile32_dkrs(uint32_t src_tile, uint32_t src_r, uint32_t dst_2048, uint32_t dst_r) {
    uint32_t df = (dst_r >> 4) << 1;
    uint32_t dr = dst_r & 15u;
    const uint32_t* s0;
    if constexpr (TALL == 32u) {
        uint32_t sf = (src_r >> 4) << 1;
        uint32_t sr = src_r & 15u;
        s0 = reinterpret_cast<const uint32_t*>(src_tile) + (sf << 7) + (sr << 3);
    } else {
        s0 = reinterpret_cast<const uint32_t*>(src_tile) + (src_r << 3);
    }
    const uint32_t* s1 = s0 + 128u;
    uint32_t* d0 = reinterpret_cast<uint32_t*>(dst_2048) + (df << 7) + (dr << 3);
    uint32_t* d1 = reinterpret_cast<uint32_t*>(dst_2048) + ((df + 1u) << 7) + (dr << 3);
    for (uint32_t c = 0u; c < 8u; ++c) {
        d0[c] = s0[c];
        d1[c] = s1[c];
    }
}

}

void kernel_main() {
    constexpr uint32_t tall = get_compile_time_arg_val(0);
    constexpr uint32_t spec_mode = get_compile_time_arg_val(1);
    static_assert(tall == 16u || tall == 32u);
    constexpr uint32_t tile_shift = (tall == 32u) ? 11u : 10u;
    constexpr auto s_ctrl_args = TensorAccessorArgs<2u>();
    constexpr auto s_tbl_args = TensorAccessorArgs<s_ctrl_args.next_compile_time_args_offset()>();
    constexpr auto s_ring_args = TensorAccessorArgs<s_tbl_args.next_compile_time_args_offset()>();

    uint32_t ctrl_addr = get_arg_val<uint32_t>(0);
    uint32_t tbl_addr = get_arg_val<uint32_t>(1);
    uint32_t ds_layer_idx = get_arg_val<uint32_t>(2);
    uint32_t kh = get_arg_val<uint32_t>(3);
    uint32_t d_kv_tiles = get_arg_val<uint32_t>(4);
    uint32_t ring_tiles = get_arg_val<uint32_t>(5);

    const auto s_ctrl = TensorAccessor(s_ctrl_args, ctrl_addr);
    const auto s_tbl = TensorAccessor(s_tbl_args, tbl_addr, 4096u);

    constexpr tt::CBIndex cb_w_ctrl = tt::CBIndex::c_14;
    constexpr tt::CBIndex cb_w_dst = tt::CBIndex::c_15;
    constexpr tt::CBIndex cb_out = tt::CBIndex::c_16;

    const uint32_t l1_ctrl = get_write_ptr(cb_w_ctrl);
    const uint32_t l1_dst = get_write_ptr(cb_w_dst);

    const uint64_t ctrl_noc0 = s_ctrl.get_noc_addr(0u);
    noc_async_read(ctrl_noc0, l1_ctrl, 64u);
    noc_async_read(ctrl_noc0 + 32768u, l1_ctrl + 256u, 576u);
    noc_async_read(s_tbl.get_noc_addr(ds_layer_idx), l1_ctrl + 832u, 128u);
    noc_async_read_barrier();

    cb_wait_front(cb_out, 4u);
    invalidate_l1_cache();
    const uint32_t l1_src = get_read_ptr(cb_out);

    uint32_t n_seqs = *reinterpret_cast<const uint32_t*>(l1_ctrl + 16u);
    if (n_seqs > 8u) {
        n_seqs = 8u;
    }
    const int32_t* parent = reinterpret_cast<const int32_t*>(l1_ctrl + 288u);
    const int32_t* prev_path = reinterpret_cast<const int32_t*>(l1_ctrl + 672u);
    const uint32_t* tail_pad = reinterpret_cast<const uint32_t*>(l1_ctrl + 800u);
    const uint32_t* ring_tbl = reinterpret_cast<const uint32_t*>(l1_ctrl + 832u);
    const uint32_t ring_cap = ring_tiles << 5;
    const uint32_t td_base = kh << 2;

    for (uint32_t u = 0u; u < n_seqs; ++u) {
        uint32_t acc = 0u;
        uint32_t row_off = u << 1;
        if constexpr (spec_mode != 0u) {
            uint32_t packed = static_cast<uint32_t>(prev_path[u]);
            acc = packed & 0xFFu;
            row_off = (packed >> 8) & 0xFFu;
            if (acc > 4u) {
                acc = 4u;
            }
        } else {
            int32_t acc_i = prev_path[u];
            if (acc_i > 0) {
                acc = (acc_i > 2) ? 2u : static_cast<uint32_t>(acc_i);
            }
        }
        if (acc == 0u) {
            continue;
        }
        uint32_t sid = tail_pad[u] & 15u;
        uint32_t ring_addr = ring_tbl[sid];
        if (ring_addr == 0u) {
            continue;
        }
        int32_t p0_i = parent[u];
        uint32_t p0 = (p0_i > 0) ? static_cast<uint32_t>(p0_i) : 0u;
        const auto s_dst = TensorAccessor(s_ring_args, ring_addr, 2048u);

        uint32_t open_dblk = 0xFFFFFFFFu;
        for (uint32_t step = 0u; step < acc; ++step) {
            uint32_t src_r = row_off + step;
            uint32_t abs_s = p0 + step;
            uint32_t slot = ds_ring_slot_dkrs(abs_s, ring_cap);
            uint32_t d_blk = slot >> 5;
            uint32_t d_r = slot & 31u;
            if (d_blk != open_dblk) {
                if (open_dblk != 0xFFFFFFFFu) {
                    l1_fence_dkrs_w(l1_dst + 8188u);
                    uint32_t pbase = open_dblk * d_kv_tiles + td_base;
                    for (uint32_t d = 0u; d < 4u; ++d) {
                        noc_async_write_page(pbase + d, s_dst, l1_dst + (d << 11));
                    }
                    noc_async_write_barrier();
                }
                open_dblk = d_blk;
                bool need_read = (d_r != 0u) || (ring_cap > 0u && abs_s >= ring_cap);
                if (need_read) {
                    uint32_t pbase = d_blk * d_kv_tiles + td_base;
                    for (uint32_t d = 0u; d < 4u; ++d) {
                        noc_async_read_page(pbase + d, s_dst, l1_dst + (d << 11));
                    }
                    noc_async_read_barrier();
                    invalidate_l1_cache();
                } else {
                    zero_tiles32_4_dkrs(l1_dst);
                }
            }
            for (uint32_t d = 0u; d < 4u; ++d) {
                copy_tile_row_to_tile32_dkrs<tall>(l1_src + (d << tile_shift), src_r, l1_dst + (d << 11), d_r);
            }
        }
        if (open_dblk != 0xFFFFFFFFu) {
            l1_fence_dkrs_w(l1_dst + 8188u);
            uint32_t pbase = open_dblk * d_kv_tiles + td_base;
            for (uint32_t d = 0u; d < 4u; ++d) {
                noc_async_write_page(pbase + d, s_dst, l1_dst + (d << 11));
            }
            noc_async_write_barrier();
        }
    }
    cb_pop_front(cb_out, 4u);
}
