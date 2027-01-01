#include <cstdint>
#include "api/dataflow/dataflow_api.h"

namespace {

FORCE_INLINE void l1_fence_dms(uint32_t addr) {
    const uint32_t v = *reinterpret_cast<const volatile uint32_t*>(addr);
    asm volatile("addi zero, %0, 0" :: "r"(v) : "memory");
}

FORCE_INLINE uint32_t ds_ring_slot_ms(uint32_t abs_pos, uint32_t ring_cap) {
    if (ring_cap <= 4u) {
        return (ring_cap > 0u) ? (abs_pos % ring_cap) : abs_pos;
    }
    return (abs_pos < 4u) ? abs_pos : (4u + ((abs_pos - 4u) % (ring_cap - 4u)));
}

FORCE_INLINE void zero_tile32_ms(uint32_t l1_addr) {
    uint32_t* p = reinterpret_cast<uint32_t*>(l1_addr);
    for (uint32_t i = 0u; i < 512u; ++i) {
        p[i] = 0u;
    }
}

FORCE_INLINE void copy_tile32_row_ms(uint32_t src_addr, uint32_t src_r, uint32_t dst_addr, uint32_t dst_r) {
    uint32_t sf = (src_r >> 4) << 1;
    uint32_t df = (dst_r >> 4) << 1;
    uint32_t sr = src_r & 15u;
    uint32_t dr = dst_r & 15u;
    const uint32_t* s0 = reinterpret_cast<const uint32_t*>(src_addr) + (sf << 7) + (sr << 3);
    const uint32_t* s1 = reinterpret_cast<const uint32_t*>(src_addr) + ((sf + 1u) << 7) + (sr << 3);
    uint32_t* d0 = reinterpret_cast<uint32_t*>(dst_addr) + (df << 7) + (dr << 3);
    uint32_t* d1 = reinterpret_cast<uint32_t*>(dst_addr) + ((df + 1u) << 7) + (dr << 3);
    for (uint32_t c = 0u; c < 8u; ++c) {
        d0[c] = s0[c];
        d1[c] = s1[c];
    }
}

}

void kernel_main() {
    constexpr uint32_t spec_mode = get_compile_time_arg_val(0);
    constexpr auto s_ctrl_args = TensorAccessorArgs<1u>();
    constexpr auto s_tbl_args = TensorAccessorArgs<s_ctrl_args.next_compile_time_args_offset()>();
    constexpr auto s_src_args = TensorAccessorArgs<s_tbl_args.next_compile_time_args_offset()>();
    constexpr auto s_ring_args = TensorAccessorArgs<s_src_args.next_compile_time_args_offset()>();

    uint32_t ctrl_addr = get_arg_val<uint32_t>(0);
    uint32_t tbl_addr = get_arg_val<uint32_t>(1);
    uint32_t src_addr = get_arg_val<uint32_t>(2);
    uint32_t ds_layer_idx = get_arg_val<uint32_t>(3);
    uint32_t is_v = get_arg_val<uint32_t>(4);
    uint32_t td = get_arg_val<uint32_t>(5);
    uint32_t d_kv_tiles = get_arg_val<uint32_t>(6);
    uint32_t ring_tiles = get_arg_val<uint32_t>(7);

    const auto s_ctrl = TensorAccessor(s_ctrl_args, ctrl_addr);
    const auto s_tbl = TensorAccessor(s_tbl_args, tbl_addr, 4096u);
    const auto s_src = TensorAccessor(s_src_args, src_addr, 2048u);

    const uint32_t l1_ctrl = get_write_ptr(tt::CBIndex::c_0);
    const uint32_t l1_src = get_write_ptr(tt::CBIndex::c_1);
    const uint32_t l1_dst = get_write_ptr(tt::CBIndex::c_2);

    const uint64_t ctrl_noc0 = s_ctrl.get_noc_addr(0u);
    noc_async_read(ctrl_noc0, l1_ctrl, 64u);
    noc_async_read(ctrl_noc0 + 32768u, l1_ctrl + 256u, 576u);
    noc_async_read(s_tbl.get_noc_addr(ds_layer_idx), l1_ctrl + 832u, 128u);
    noc_async_read_page(td, s_src, l1_src);
    noc_async_read_barrier();
    invalidate_l1_cache();

    uint32_t n_seqs = *reinterpret_cast<const uint32_t*>(l1_ctrl + 16u);
    if (n_seqs > 8u) {
        n_seqs = 8u;
    }
    const int32_t* parent = reinterpret_cast<const int32_t*>(l1_ctrl + 288u);
    const int32_t* prev_path = reinterpret_cast<const int32_t*>(l1_ctrl + 672u);
    const uint32_t* tail_pad = reinterpret_cast<const uint32_t*>(l1_ctrl + 800u);
    const uint32_t* ring_tbl = reinterpret_cast<const uint32_t*>(l1_ctrl + ((is_v != 0u) ? 896u : 832u));
    const uint32_t ring_cap = ring_tiles << 5;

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

        uint32_t open_dpage = 0xFFFFFFFFu;
        for (uint32_t step = 0u; step < acc; ++step) {
            uint32_t src_r = row_off + step;
            uint32_t abs_s = p0 + step;
            uint32_t slot = ds_ring_slot_ms(abs_s, ring_cap);
            uint32_t d_blk = slot >> 5;
            uint32_t d_r = slot & 31u;
            uint32_t d_page = d_blk * d_kv_tiles + td;
            if (d_page != open_dpage) {
                if (open_dpage != 0xFFFFFFFFu) {
                    l1_fence_dms(l1_dst + 2044u);
                    noc_async_write_page(open_dpage, s_dst, l1_dst);
                    noc_async_write_barrier();
                }
                open_dpage = d_page;
                bool need_read = (d_r != 0u) || (ring_cap > 0u && abs_s >= ring_cap);
                if (need_read) {
                    noc_async_read_page(d_page, s_dst, l1_dst);
                    noc_async_read_barrier();
                    invalidate_l1_cache();
                } else {
                    zero_tile32_ms(l1_dst);
                }
            }
            copy_tile32_row_ms(l1_src, src_r, l1_dst, d_r);
        }
        if (open_dpage != 0xFFFFFFFFu) {
            l1_fence_dms(l1_dst + 2044u);
            noc_async_write_page(open_dpage, s_dst, l1_dst);
            noc_async_write_barrier();
        }
    }
}
