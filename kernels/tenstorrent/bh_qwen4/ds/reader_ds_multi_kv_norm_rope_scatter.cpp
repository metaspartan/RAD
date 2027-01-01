#include <cstdint>
#include "api/dataflow/dataflow_api.h"

namespace {

FORCE_INLINE void l1_fence_dkrs_r(uint32_t addr) {
    const uint32_t v = *reinterpret_cast<const volatile uint32_t*>(addr);
    asm volatile("addi zero, %0, 0" :: "r"(v) : "memory");
}

template <uint32_t TALL>
FORCE_INLINE void fill_tile_bf16_dkrs(uint32_t l1_addr, uint16_t val) {
    constexpr uint32_t N_U32 = (TALL == 32u) ? 512u : 256u;
    uint32_t v32 = (static_cast<uint32_t>(val) << 16) | val;
    uint32_t* p = reinterpret_cast<uint32_t*>(l1_addr);
    for (uint32_t i = 0u; i < N_U32; ++i) {
        p[i] = v32;
    }
}

template <uint32_t TALL>
FORCE_INLINE void copy_tile32_row_to_tile_dkrs(uint32_t src_2048, uint32_t sr, uint32_t dst_tile, uint32_t dr) {
    uint32_t sf = (sr >> 4) << 1;
    uint32_t sr16 = sr & 15u;
    const uint32_t* s0 = reinterpret_cast<const uint32_t*>(src_2048) + (sf << 7) + (sr16 << 3);
    const uint32_t* s1 = reinterpret_cast<const uint32_t*>(src_2048) + ((sf + 1u) << 7) + (sr16 << 3);
    uint32_t* d0;
    if constexpr (TALL == 32u) {
        uint32_t df = (dr >> 4) << 1;
        uint32_t dr16 = dr & 15u;
        d0 = reinterpret_cast<uint32_t*>(dst_tile) + (df << 7) + (dr16 << 3);
    } else {
        d0 = reinterpret_cast<uint32_t*>(dst_tile) + (dr << 3);
    }
    uint32_t* d1 = d0 + 128u;
    for (uint32_t c = 0u; c < 8u; ++c) {
        d0[c] = s0[c];
        d1[c] = s1[c];
    }
}

}

void kernel_main() {
    constexpr uint32_t tall = get_compile_time_arg_val(0);
    static_assert(tall == 16u || tall == 32u);
    constexpr uint32_t tile_shift = (tall == 32u) ? 11u : 10u;
    constexpr uint32_t tile_bytes = 1u << tile_shift;
    constexpr auto s_ctrl_args = TensorAccessorArgs<1u>();
    constexpr auto s_k_args = TensorAccessorArgs<s_ctrl_args.next_compile_time_args_offset()>();
    constexpr auto s_kw_args = TensorAccessorArgs<s_k_args.next_compile_time_args_offset()>();
    constexpr auto s_rope_args = TensorAccessorArgs<s_kw_args.next_compile_time_args_offset()>();

    uint32_t ctrl_addr = get_arg_val<uint32_t>(0);
    uint32_t k_addr = get_arg_val<uint32_t>(1);
    uint32_t kw_addr = get_arg_val<uint32_t>(2);
    uint32_t rope_addr = get_arg_val<uint32_t>(3);
    uint32_t kh = get_arg_val<uint32_t>(4);
    uint32_t max_ctx = get_arg_val<uint32_t>(5);

    const auto s_ctrl = TensorAccessor(s_ctrl_args, ctrl_addr);
    const auto s_k = TensorAccessor(s_k_args, k_addr, 2048u);
    const auto s_kw = TensorAccessor(s_kw_args, kw_addr, 2048u);
    const auto s_rope = TensorAccessor(s_rope_args, rope_addr, 2048u);

    constexpr tt::CBIndex cb_x = tt::CBIndex::c_0;
    constexpr tt::CBIndex cb_w = tt::CBIndex::c_1;
    constexpr tt::CBIndex cb_cs = tt::CBIndex::c_2;
    constexpr tt::CBIndex cb_scr = tt::CBIndex::c_7;

    const uint32_t l1_ctrl = get_write_ptr(cb_scr);
    const uint32_t l1_rc = l1_ctrl + 1024u;
    const uint32_t kb_base = kh << 2;

    cb_reserve_back(cb_x, 4u);
    cb_reserve_back(cb_w, 4u);
    const uint32_t l_x = get_write_ptr(cb_x);
    const uint32_t l_w = get_write_ptr(cb_w);

    const uint64_t ctrl_noc0 = s_ctrl.get_noc_addr(0u);
    noc_async_read(ctrl_noc0, l1_ctrl, 64u);
    noc_async_read(ctrl_noc0 + 16384u, l1_ctrl + 64u, 192u);
    for (uint32_t d = 0u; d < 4u; ++d) {
        noc_async_read_one_packet(s_k.get_noc_addr(kb_base + d), l_x + (d << tile_shift), tile_bytes);
        noc_async_read_one_packet(s_kw.get_noc_addr(kb_base + d), l_w + (d << tile_shift), tile_bytes);
    }
    noc_async_read_barrier();
    cb_push_back(cb_x, 4u);
    cb_push_back(cb_w, 4u);

    invalidate_l1_cache();
    uint32_t m_tok = *reinterpret_cast<const uint32_t*>(l1_ctrl);
    if (m_tok > tall) {
        m_tok = tall;
    }
    const int32_t* pos_ids = reinterpret_cast<const int32_t*>(l1_ctrl + 96u);

    cb_reserve_back(cb_cs, 8u);
    const uint32_t l_cs = get_write_ptr(cb_cs);
    for (uint32_t j = 0u; j < 8u; ++j) {
        fill_tile_bf16_dkrs<tall>(l_cs + (j << tile_shift), ((j & 1u) == 0u) ? 0x3F80u : 0x0000u);
    }

    uint32_t cached_pt_lo = 0xFFFFFFFFu;
    uint32_t cached_pt_hi = 0xFFFFFFFFu;
    for (uint32_t r = 0u; r < m_tok; ++r) {
        int32_t pos_i = pos_ids[r];
        uint32_t pos = (pos_i > 0) ? static_cast<uint32_t>(pos_i) : 0u;
        if (max_ctx > 0u && pos >= max_ctx) {
            pos = max_ctx - 1u;
        }
        if (pos >= 1048576u) {
            pos = 1048575u;
        }
        uint32_t pos_lo = pos & 1023u;
        uint32_t pos_hi = pos >> 10;
        uint32_t pt_lo = pos_lo >> 5;
        uint32_t pr_lo = pos_lo & 31u;
        uint32_t pt_hi = pos_hi >> 5;
        uint32_t pr_hi = pos_hi & 31u;
        if (pt_lo != cached_pt_lo) {
            cached_pt_lo = pt_lo;
            for (uint32_t j = 0u; j < 4u; ++j) {
                noc_async_read_page((pt_lo << 2) + j, s_rope, l1_rc + (j << 11));
            }
            noc_async_read_barrier();
            invalidate_l1_cache();
        }
        if (pt_hi != cached_pt_hi) {
            cached_pt_hi = pt_hi;
            for (uint32_t j = 0u; j < 4u; ++j) {
                noc_async_read_page(128u + (pt_hi << 2) + j, s_rope, l1_rc + ((4u + j) << 11));
            }
            noc_async_read_barrier();
            invalidate_l1_cache();
        }
        for (uint32_t j = 0u; j < 4u; ++j) {
            copy_tile32_row_to_tile_dkrs<tall>(l1_rc + (j << 11), pr_lo, l_cs + (j << tile_shift), r);
            copy_tile32_row_to_tile_dkrs<tall>(l1_rc + ((4u + j) << 11), pr_hi, l_cs + ((4u + j) << tile_shift), r);
        }
    }
    l1_fence_dkrs_r(l_cs + (8u * tile_bytes) - 4u);
    cb_push_back(cb_cs, 8u);
}
