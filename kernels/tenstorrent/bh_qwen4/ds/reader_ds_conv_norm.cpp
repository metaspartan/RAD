#include <cstdint>
#include "api/dataflow/dataflow_api.h"

namespace {

struct BhCtrlHeadDsC {
    uint32_t m_tokens;
    uint32_t pos0;
    uint32_t kv_len;
    uint32_t is_tree;
    uint32_t n_acc_prev;
    uint32_t pad0;
    uint32_t pad1;
    uint32_t pad2;
    int32_t tok_ids[32];
};

FORCE_INLINE void l1_fence_dsc_r(uint32_t addr) {
    const uint32_t v = *reinterpret_cast<const volatile uint32_t*>(addr);
    asm volatile("addi zero, %0, 0" :: "r"(v) : "memory");
}

template <uint32_t TALL>
FORCE_INLINE void read_bf16_32_to_tall_dsc(uint64_t src_noc, uint32_t dst) {
    if constexpr (TALL == 32u) {
        noc_async_read_one_packet(src_noc, dst, 2048u);
    } else if constexpr (TALL == 16u) {
        noc_async_read_one_packet(src_noc, dst, 1024u);
    } else {
        noc_async_read_one_packet(src_noc, dst, 256u);
        noc_async_read_one_packet(src_noc + 512u, dst + 256u, 256u);
    }
}

template <uint32_t TALL>
FORCE_INLINE uint32_t tile_elem_off_dsc(uint32_t r, uint32_t c) {
    if constexpr (TALL == 32u) {
        uint32_t face = ((r >> 4) << 1) | (c >> 4);
        return (face << 8) + ((r & 15u) << 4) + (c & 15u);
    } else {
        constexpr uint32_t FACE_SHIFT = (TALL == 16u) ? 8u : 7u;
        return ((c >> 4) << FACE_SHIFT) + (r << 4) + (c & 15u);
    }
}

template <uint32_t TALL>
FORCE_INLINE void zero_tile_row_dsc(uint32_t tile_base, uint32_t r) {
    if constexpr (TALL == 32u) {
        uint32_t rf = (r >> 4) << 1;
        uint32_t rr = r & 15u;
        uint32_t* d0 = reinterpret_cast<uint32_t*>(tile_base) + (rf << 7) + (rr << 3);
        uint32_t* d1 = d0 + 128u;
        for (uint32_t c = 0u; c < 8u; ++c) {
            d0[c] = 0u;
            d1[c] = 0u;
        }
    } else {
        constexpr uint32_t FACE1_U32 = (TALL == 16u) ? 128u : 64u;
        uint32_t* d0 = reinterpret_cast<uint32_t*>(tile_base) + (r << 3);
        uint32_t* d1 = d0 + FACE1_U32;
        for (uint32_t c = 0u; c < 8u; ++c) {
            d0[c] = 0u;
            d1[c] = 0u;
        }
    }
}

template <uint32_t TALL>
FORCE_INLINE void copy_tile_row_dsc(uint32_t src_base, uint32_t sr, uint32_t dst_base, uint32_t dr) {
    if constexpr (TALL == 32u) {
        uint32_t sf = (sr >> 4) << 1;
        uint32_t srr = sr & 15u;
        uint32_t df = (dr >> 4) << 1;
        uint32_t drr = dr & 15u;
        const uint32_t* s0 = reinterpret_cast<const uint32_t*>(src_base) + (sf << 7) + (srr << 3);
        const uint32_t* s1 = s0 + 128u;
        uint32_t* d0 = reinterpret_cast<uint32_t*>(dst_base) + (df << 7) + (drr << 3);
        uint32_t* d1 = d0 + 128u;
        for (uint32_t c = 0u; c < 8u; ++c) {
            d0[c] = s0[c];
            d1[c] = s1[c];
        }
    } else {
        constexpr uint32_t FACE1_U32 = (TALL == 16u) ? 128u : 64u;
        const uint32_t* s0 = reinterpret_cast<const uint32_t*>(src_base) + (sr << 3);
        const uint32_t* s1 = s0 + FACE1_U32;
        uint32_t* d0 = reinterpret_cast<uint32_t*>(dst_base) + (dr << 3);
        uint32_t* d1 = d0 + FACE1_U32;
        for (uint32_t c = 0u; c < 8u; ++c) {
            d0[c] = s0[c];
            d1[c] = s1[c];
        }
    }
}

template <uint32_t TALL>
FORCE_INLINE void bcast_tile_row_dsc(uint32_t tile_base, uint32_t r, uint16_t val_lo, uint16_t val_hi) {
    uint32_t v0_32 = (static_cast<uint32_t>(val_lo) << 16) | val_lo;
    uint32_t v1_32 = (static_cast<uint32_t>(val_hi) << 16) | val_hi;
    if constexpr (TALL == 32u) {
        uint32_t rf = (r >> 4) << 1;
        uint32_t rr = r & 15u;
        uint32_t* d0 = reinterpret_cast<uint32_t*>(tile_base) + (rf << 7) + (rr << 3);
        uint32_t* d1 = d0 + 128u;
        for (uint32_t c = 0u; c < 8u; ++c) {
            d0[c] = v0_32;
            d1[c] = v1_32;
        }
    } else {
        constexpr uint32_t FACE1_U32 = (TALL == 16u) ? 128u : 64u;
        uint32_t* d0 = reinterpret_cast<uint32_t*>(tile_base) + (r << 3);
        uint32_t* d1 = d0 + FACE1_U32;
        for (uint32_t c = 0u; c < 8u; ++c) {
            d0[c] = v0_32;
            d1[c] = v1_32;
        }
    }
}

template <uint32_t PROLOGUE, uint32_t HAS_CONV_PRE, uint32_t CONV_PROJ_L1, uint32_t GROUP_SIZE, uint32_t TALL, uint32_t PAIR_MODE>
static inline void run_reader_ds_conv_norm() {
    static_assert(TALL == 8u || TALL == 16u || TALL == 32u);
    constexpr uint32_t OUT_W = (GROUP_SIZE == 16u) ? 2u : 1u;
    constexpr uint32_t DYN_NT = 8u * OUT_W;
    constexpr uint32_t TILE_SHIFT = (TALL == 32u) ? 11u : ((TALL == 16u) ? 10u : 9u);
    constexpr uint32_t TILE_BYTES = 1u << TILE_SHIFT;
    constexpr uint32_t FACE1_U32 = (TALL == 16u || TALL == 32u) ? 128u : 64u;

    constexpr auto s_ctrl_args = TensorAccessorArgs<6u>();
    constexpr auto s_embd_args = TensorAccessorArgs<s_ctrl_args.next_compile_time_args_offset()>();
    constexpr auto s_hid_args = TensorAccessorArgs<s_embd_args.next_compile_time_args_offset()>();
    constexpr auto s_dyn_in_args = TensorAccessorArgs<s_hid_args.next_compile_time_args_offset()>();
    constexpr auto s_base_in_args = TensorAccessorArgs<s_dyn_in_args.next_compile_time_args_offset()>();
    constexpr auto s_xin_args = TensorAccessorArgs<s_base_in_args.next_compile_time_args_offset()>();
    constexpr auto s_norm_w_args = TensorAccessorArgs<s_xin_args.next_compile_time_args_offset()>();
    constexpr auto s_conv_w_args = TensorAccessorArgs<s_norm_w_args.next_compile_time_args_offset()>();
    constexpr auto s_base_pre_args = TensorAccessorArgs<s_conv_w_args.next_compile_time_args_offset()>();

    uint32_t sub = get_arg_val<uint32_t>(0);
    uint32_t k_len = get_arg_val<uint32_t>(1);
    uint32_t ctrl_addr = get_arg_val<uint32_t>(2);
    uint32_t embd_addr = get_arg_val<uint32_t>(3);
    uint32_t hid_addr = get_arg_val<uint32_t>(4);
    uint32_t dyn_in_addr = get_arg_val<uint32_t>(5);
    uint32_t base_in_addr = get_arg_val<uint32_t>(6);
    uint32_t xin_addr = get_arg_val<uint32_t>(7);
    uint32_t norm_w_addr = get_arg_val<uint32_t>(8);
    uint32_t conv_w_addr = get_arg_val<uint32_t>(9);
    uint32_t base_pre_addr = get_arg_val<uint32_t>(10);

    if (k_len > TALL) {
        k_len = TALL;
    }

    constexpr tt::CBIndex cb_h0 = tt::CBIndex::c_0;
    constexpr tt::CBIndex cb_h1 = tt::CBIndex::c_1;
    constexpr tt::CBIndex cb_b0 = tt::CBIndex::c_2;
    constexpr tt::CBIndex cb_b1 = tt::CBIndex::c_3;
    constexpr tt::CBIndex cb_d0 = tt::CBIndex::c_4;
    constexpr tt::CBIndex cb_d1 = tt::CBIndex::c_5;
    constexpr tt::CBIndex cb_xin = tt::CBIndex::c_6;
    constexpr tt::CBIndex cb_norm_w = tt::CBIndex::c_7;
    constexpr tt::CBIndex cb_w0 = tt::CBIndex::c_8;
    constexpr tt::CBIndex cb_rd_scr = tt::CBIndex::c_13;

    const auto s_norm_w = TensorAccessor(s_norm_w_args, norm_w_addr, 2048u);
    const uint32_t td0 = sub << 3;
    const uint32_t scr_base = get_write_ptr(cb_rd_scr);

    if constexpr (PROLOGUE == 0u) {
        const auto s_ctrl = TensorAccessor(s_ctrl_args, ctrl_addr);
        const auto s_embd = TensorAccessor(s_embd_args, embd_addr, 4096u);

        noc_async_read(s_ctrl.get_noc_addr(0u), scr_base, 192u);
        noc_async_read_barrier();
        invalidate_l1_cache();

        const BhCtrlHeadDsC* hdr = reinterpret_cast<const BhCtrlHeadDsC*>(scr_base);
        uint32_t m_tok = (k_len != 0u) ? k_len : hdr->m_tokens;
        if (m_tok > TALL) {
            m_tok = TALL;
        }

        cb_reserve_back(cb_h0, 8u);
        uint32_t l_h0 = get_write_ptr(cb_h0);
        uint32_t* h32 = reinterpret_cast<uint32_t*>(l_h0);
        constexpr uint32_t H0_WORDS = (8u * TILE_BYTES) >> 2;
        for (uint32_t i = 0u; i < H0_WORDS; ++i) {
            h32[i] = 0u;
        }

        const uint32_t row_buf = scr_base + 256u;
        uint32_t prev_tok = 0xFFFFFFFFu;
        uint32_t sub_byte_off = sub << 9;
        for (uint32_t r = 0u; r < m_tok; ++r) {
            int32_t tok_i = hdr->tok_ids[r];
            uint32_t tok = (tok_i < 0) ? 0u : static_cast<uint32_t>(tok_i);
            if (tok != prev_tok) {
                prev_tok = tok;
                noc_async_read_one_packet(s_embd.get_noc_addr(tok) + sub_byte_off, row_buf, 512u);
                noc_async_read_barrier();
                invalidate_l1_cache();
            }
            for (uint32_t ti = 0u; ti < 8u; ++ti) {
                const uint32_t* s32 = reinterpret_cast<const uint32_t*>(row_buf + (ti << 6));
                uint32_t* d0;
                if constexpr (TALL == 32u) {
                    uint32_t rf = (r >> 4) << 1;
                    uint32_t rr = r & 15u;
                    d0 = reinterpret_cast<uint32_t*>(l_h0 + (ti << TILE_SHIFT)) + (rf << 7) + (rr << 3);
                } else {
                    d0 = reinterpret_cast<uint32_t*>(l_h0 + (ti << TILE_SHIFT)) + (r << 3);
                }
                uint32_t* d1 = d0 + FACE1_U32;
                for (uint32_t c = 0u; c < 8u; ++c) {
                    d0[c] = s32[c];
                    d1[c] = s32[8u + c];
                }
            }
        }
        l1_fence_dsc_r(l_h0 + (8u * TILE_BYTES) - 4u);
        cb_push_back(cb_h0, 8u);
    } else {
        const auto s_hid = TensorAccessor(s_hid_args, hid_addr, 2048u);
        const auto s_dyn_in = TensorAccessor(s_dyn_in_args, dyn_in_addr, 2048u);
        const auto s_base_in = TensorAccessor(s_base_in_args, base_in_addr, 2048u);
        const auto s_xin = TensorAccessor(s_xin_args, xin_addr, 2048u);

        cb_reserve_back(cb_h0, 8u);
        cb_reserve_back(cb_h1, 8u);
        cb_reserve_back(cb_b0, 8u);
        cb_reserve_back(cb_b1, 8u);
        cb_reserve_back(cb_d0, 8u);
        cb_reserve_back(cb_d1, 8u);
        cb_reserve_back(cb_xin, 8u);

        uint32_t l_h0 = get_write_ptr(cb_h0);
        uint32_t l_h1 = get_write_ptr(cb_h1);
        uint32_t l_b0 = get_write_ptr(cb_b0);
        uint32_t l_b1 = get_write_ptr(cb_b1);
        uint32_t l_d0 = get_write_ptr(cb_d0);
        uint32_t l_d1 = get_write_ptr(cb_d1);
        uint32_t l_xin = get_write_ptr(cb_xin);

        uint32_t pg0 = (GROUP_SIZE == 16u) ? (8u + (sub >> 1)) : (4u + (sub >> 2));
        uint32_t pg1 = (GROUP_SIZE == 16u) ? (12u + (sub >> 1)) : (6u + (sub >> 2));
        read_bf16_32_to_tall_dsc<TALL>(s_dyn_in.get_noc_addr(pg0), scr_base);
        read_bf16_32_to_tall_dsc<TALL>(s_dyn_in.get_noc_addr(pg1), scr_base + TILE_BYTES);
        for (uint32_t ti = 0u; ti < 8u; ++ti) {
            uint32_t td = td0 + ti;
            read_bf16_32_to_tall_dsc<TALL>(s_hid.get_noc_addr(td), l_h0 + (ti << TILE_SHIFT));
            read_bf16_32_to_tall_dsc<TALL>(s_base_in.get_noc_addr(128u + td), l_b0 + (ti << TILE_SHIFT));
            read_bf16_32_to_tall_dsc<TALL>(s_base_in.get_noc_addr(192u + td), l_b1 + (ti << TILE_SHIFT));
            read_bf16_32_to_tall_dsc<TALL>(s_xin.get_noc_addr(td), l_xin + (ti << TILE_SHIFT));
        }
        noc_async_read_barrier();
        invalidate_l1_cache();

        const uint16_t* dc0 = reinterpret_cast<const uint16_t*>(scr_base);
        const uint16_t* dc1 = reinterpret_cast<const uint16_t*>(scr_base + TILE_BYTES);

        for (uint32_t ti = 0u; ti < 8u; ++ti) {
            uint32_t td = td0 + ti;
            uint32_t c_lo = (GROUP_SIZE == 16u) ? (((sub & 1u) << 4) + (ti << 1)) : (td & 31u);
            uint32_t c_hi = (GROUP_SIZE == 16u) ? (c_lo + 1u) : c_lo;
            uint32_t t_h0 = l_h0 + (ti << TILE_SHIFT);
            uint32_t t_h1 = l_h1 + (ti << TILE_SHIFT);
            uint32_t t_d0 = l_d0 + (ti << TILE_SHIFT);
            uint32_t t_d1 = l_d1 + (ti << TILE_SHIFT);
            for (uint32_t r = 0u; r < TALL; ++r) {
                if (r >= k_len) {
                    zero_tile_row_dsc<TALL>(t_h0, r);
                    zero_tile_row_dsc<TALL>(t_h1, r);
                    zero_tile_row_dsc<TALL>(t_d0, r);
                    zero_tile_row_dsc<TALL>(t_d1, r);
                } else {
                    bool is_seq_start = (r == 0u) ||
                        ((PAIR_MODE == 1u || PAIR_MODE == 2u) && ((r & 1u) == 0u)) ||
                        (PAIR_MODE == 3u && ((r & 3u) == 0u));
                    if (is_seq_start) {
                        zero_tile_row_dsc<TALL>(t_h1, r);
                    } else {
                        copy_tile_row_dsc<TALL>(t_h0, r - 1u, t_h1, r);
                    }
                    uint32_t off_lo = tile_elem_off_dsc<TALL>(r, c_lo);
                    uint32_t off_hi = tile_elem_off_dsc<TALL>(r, c_hi);
                    bcast_tile_row_dsc<TALL>(t_d0, r, dc0[off_lo], dc0[off_hi]);
                    bcast_tile_row_dsc<TALL>(t_d1, r, dc1[off_lo], dc1[off_hi]);
                }
            }
        }
        l1_fence_dsc_r(l_h0 + (8u * TILE_BYTES) - 4u);
        l1_fence_dsc_r(l_h1 + (8u * TILE_BYTES) - 4u);
        l1_fence_dsc_r(l_d0 + (8u * TILE_BYTES) - 4u);
        l1_fence_dsc_r(l_d1 + (8u * TILE_BYTES) - 4u);

        cb_push_back(cb_h0, 8u);
        cb_push_back(cb_h1, 8u);
        cb_push_back(cb_b0, 8u);
        cb_push_back(cb_b1, 8u);
        cb_push_back(cb_d0, 8u);
        cb_push_back(cb_d1, 8u);
        cb_push_back(cb_xin, 8u);
    }

    cb_reserve_back(cb_norm_w, 8u);
    uint32_t l_nw = get_write_ptr(cb_norm_w);
    for (uint32_t ti = 0u; ti < 8u; ++ti) {
        read_bf16_32_to_tall_dsc<TALL>(s_norm_w.get_noc_addr(td0 + ti), l_nw + (ti << TILE_SHIFT));
    }
    noc_async_read_barrier();
    cb_push_back(cb_norm_w, 8u);

    if constexpr (HAS_CONV_PRE != 0u) {
        const uint32_t w_tb = get_tile_size(cb_w0);
        constexpr uint32_t block_k = 4u;
        constexpr uint32_t k_step = 8u;
        constexpr uint32_t slot_tiles = block_k * OUT_W;
        const uint32_t slot_bytes = slot_tiles * w_tb;
        const uint32_t row_bytes = OUT_W * w_tb;
        const uint32_t w_base = get_write_ptr(cb_w0);
        const uint32_t n_base = sub * OUT_W;
        uint32_t started = 0u;
        uint32_t handed = 0u;
        uint32_t slot = 0u;

        if constexpr (CONV_PROJ_L1 != 0u) {
            const auto s_cw = TensorAccessor(s_conv_w_args, conv_w_addr, w_tb);
            for (uint32_t k0 = 0u; k0 < 64u; k0 += k_step) {
                while ((started - handed) >= 4u ||
                       !cb_pages_reservable_at_back(cb_w0, (started - handed + 1u) * slot_tiles)) {
                    if (handed < started && noc_cmd_buf_ready(noc_index, read_cmd_buf) &&
                        ncrisc_noc_read_with_transaction_id_flushed(noc_index, 1u + (handed & 3u))) {
                        cb_push_back(cb_w0, slot_tiles);
                        ++handed;
                    }
                }
                while (!noc_cmd_buf_ready(noc_index, read_cmd_buf)) {
                }
                uint32_t dst = w_base + slot * slot_bytes;
                noc_async_read_set_trid(1u + (started & 3u));
                for (uint32_t ki = 0u; ki < block_k; ++ki) {
                    uint32_t page_row = (k0 + ki) * DYN_NT + n_base;
                    for (uint32_t wi = 0u; wi < OUT_W; ++wi) {
                        noc_async_read_one_packet(s_cw.get_noc_addr(page_row + wi), dst, w_tb);
                        dst += w_tb;
                    }
                }
                slot = (slot + 1u) & 3u;
                ++started;
            }
        } else {
            for (uint32_t k0 = 0u; k0 < 64u; k0 += k_step) {
                while ((started - handed) >= 4u ||
                       !cb_pages_reservable_at_back(cb_w0, (started - handed + 1u) * slot_tiles)) {
                    if (handed < started && noc_cmd_buf_ready(noc_index, read_cmd_buf) &&
                        ncrisc_noc_read_with_transaction_id_flushed(noc_index, 1u + (handed & 3u))) {
                        cb_push_back(cb_w0, slot_tiles);
                        ++handed;
                    }
                }
                while (!noc_cmd_buf_ready(noc_index, read_cmd_buf)) {
                }
                uint32_t dst = w_base + slot * slot_bytes;
                uint64_t b_noc = get_noc_addr_from_bank_id<true>(sub, conv_w_addr + k0 * row_bytes);
                noc_async_read_set_trid(1u + (started & 3u));
                noc_async_read_one_packet(b_noc, dst, slot_bytes);
                slot = (slot + 1u) & 3u;
                ++started;
            }
        }

        while (handed < started) {
            if (noc_cmd_buf_ready(noc_index, read_cmd_buf) &&
                ncrisc_noc_read_with_transaction_id_flushed(noc_index, 1u + (handed & 3u))) {
                cb_push_back(cb_w0, slot_tiles);
                ++handed;
            }
        }
        noc_async_read_barrier();
        while (!noc_cmd_buf_ready(noc_index, read_cmd_buf)) {
        }
        noc_async_read_set_trid(0u);

        const auto s_base_pre = TensorAccessor(s_base_pre_args, base_pre_addr, 2048u);
        cb_reserve_back(cb_b0, 8u);
        cb_reserve_back(cb_b1, 8u);
        uint32_t l_pb0 = get_write_ptr(cb_b0);
        uint32_t l_pb1 = get_write_ptr(cb_b1);
        for (uint32_t ti = 0u; ti < 8u; ++ti) {
            uint32_t td = td0 + ti;
            read_bf16_32_to_tall_dsc<TALL>(s_base_pre.get_noc_addr(td), l_pb0 + (ti << TILE_SHIFT));
            read_bf16_32_to_tall_dsc<TALL>(s_base_pre.get_noc_addr(64u + td), l_pb1 + (ti << TILE_SHIFT));
        }
        noc_async_read_barrier();
        cb_push_back(cb_b0, 8u);
        cb_push_back(cb_b1, 8u);
    }
}

}

void kernel_main() {
    constexpr uint32_t prologue = get_compile_time_arg_val(0);
    constexpr uint32_t has_conv_pre = get_compile_time_arg_val(1);
    constexpr uint32_t conv_proj_l1 = get_compile_time_arg_val(2);
    constexpr uint32_t group_size = get_compile_time_arg_val(3);
    constexpr uint32_t tall = get_compile_time_arg_val(4);
    constexpr uint32_t pair_mode = get_compile_time_arg_val(5);
    run_reader_ds_conv_norm<prologue, has_conv_pre, conv_proj_l1, group_size, tall, pair_mode>();
}
