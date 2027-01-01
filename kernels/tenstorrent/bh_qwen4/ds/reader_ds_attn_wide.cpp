#include <cstdint>
#include "api/dataflow/dataflow_api.h"

namespace {

struct BhCtrlHeadDsA {
    uint32_t m_tokens;
    uint32_t pos0;
    uint32_t kv_len;
    uint32_t is_tree;
    uint32_t n_acc_prev;
    uint32_t pad0;
    uint32_t pad1;
    uint32_t pad2;
};

FORCE_INLINE void l1_fence_dsa_r(uint32_t addr) {
    const uint32_t v = *reinterpret_cast<const volatile uint32_t*>(addr);
    asm volatile("addi zero, %0, 0" :: "r"(v) : "memory");
}

FORCE_INLINE void bh_dsa_mcast_write(uint32_t src, uint64_t dst, uint32_t bytes, uint32_t dests) {
    ncrisc_noc_fast_write_any_len<noc_mode>(
        noc_index, write_cmd_buf, src, dst, bytes,
        NOC_MULTICAST_WRITE_VC, true, false, dests, false
    );
}

FORCE_INLINE void bh_dsa_mcast_flag(uint32_t src, uint64_t dst, uint32_t dests) {
    ncrisc_noc_fast_write_any_len<noc_mode>(
        noc_index, write_reg_cmd_buf, src, dst, 4u,
        NOC_MULTICAST_WRITE_VC, true, false, dests, false
    );
}

FORCE_INLINE void read_bf16_32_to_8_dsa(uint64_t src_noc, uint32_t dst_512) {
    noc_async_read_one_packet(src_noc, dst_512, 256u);
    noc_async_read_one_packet(src_noc + 512u, dst_512 + 256u, 256u);
}

FORCE_INLINE void zero_tile32_row_dsa(uint16_t* dst, uint32_t r) {
    uint32_t df = (r >> 4) << 1;
    uint32_t dr = r & 15u;
    uint32_t* d0 = reinterpret_cast<uint32_t*>(dst + (df << 8) + (dr << 4));
    uint32_t* d1 = reinterpret_cast<uint32_t*>(dst + ((df + 1u) << 8) + (dr << 4));
    for (uint32_t c = 0u; c < 8u; ++c) {
        d0[c] = 0u;
        d1[c] = 0u;
    }
}

FORCE_INLINE void fill_tile8_bf16_dsa(uint32_t l1_addr, uint16_t val) {
    uint32_t v32 = (static_cast<uint32_t>(val) << 16) | val;
    uint32_t* p = reinterpret_cast<uint32_t*>(l1_addr);
    for (uint32_t i = 0u; i < 128u; ++i) {
        p[i] = v32;
    }
}

FORCE_INLINE void copy_tile32_row_to_tile8_dsa(uint32_t src_2048, uint32_t sr, uint32_t dst_512, uint32_t dr) {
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

template <uint32_t MCAST_ROLE, uint32_t HAS_NORM_ROPE>
static inline void run_reader_ds_attn_wide() {
    constexpr auto s_q_args = TensorAccessorArgs<2u>();
    constexpr auto s_kr_args = TensorAccessorArgs<s_q_args.next_compile_time_args_offset()>();
    constexpr auto s_vr_args = TensorAccessorArgs<s_kr_args.next_compile_time_args_offset()>();
    constexpr auto s_kb_args = TensorAccessorArgs<s_vr_args.next_compile_time_args_offset()>();
    constexpr auto s_vb_args = TensorAccessorArgs<s_kb_args.next_compile_time_args_offset()>();
    constexpr auto s_ctrl_args = TensorAccessorArgs<s_vb_args.next_compile_time_args_offset()>();
    constexpr auto s_qw_args = TensorAccessorArgs<s_ctrl_args.next_compile_time_args_offset()>();
    constexpr auto s_kw_args = TensorAccessorArgs<s_qw_args.next_compile_time_args_offset()>();
    constexpr auto s_rope_args = TensorAccessorArgs<s_kw_args.next_compile_time_args_offset()>();

    uint32_t q_addr = get_arg_val<uint32_t>(0);
    uint32_t kr_addr = get_arg_val<uint32_t>(1);
    uint32_t vr_addr = get_arg_val<uint32_t>(2);
    uint32_t kb_addr = get_arg_val<uint32_t>(3);
    uint32_t vb_addr = get_arg_val<uint32_t>(4);
    uint32_t ctrl_addr = get_arg_val<uint32_t>(5);
    uint32_t qw_addr = get_arg_val<uint32_t>(6);
    uint32_t kw_addr = get_arg_val<uint32_t>(7);
    uint32_t rope_addr = get_arg_val<uint32_t>(8);
    uint32_t h = get_arg_val<uint32_t>(9);
    uint32_t kh = get_arg_val<uint32_t>(10);
    uint32_t n_head_kv = get_arg_val<uint32_t>(11);
    uint32_t split_id = get_arg_val<uint32_t>(12);
    uint32_t ring_len_arg = get_arg_val<uint32_t>(13);
    uint32_t ring_tiles = get_arg_val<uint32_t>(14);
    uint32_t k_len = get_arg_val<uint32_t>(15);
    uint32_t max_ctx = get_arg_val<uint32_t>(16);
    uint32_t sync_l1_addr = get_arg_val<uint32_t>(17);
    uint32_t mx0 = get_arg_val<uint32_t>(18);
    uint32_t my0 = get_arg_val<uint32_t>(19);
    uint32_t mx1 = get_arg_val<uint32_t>(20);
    uint32_t my1 = get_arg_val<uint32_t>(21);
    uint32_t n_dests = get_arg_val<uint32_t>(22);
    uint32_t sender_x = get_arg_val<uint32_t>(23);
    uint32_t sender_y = get_arg_val<uint32_t>(24);
    uint32_t sender_sem_id = get_arg_val<uint32_t>(25);
    uint32_t recv_sem_id = get_arg_val<uint32_t>(26);
    uint32_t valid_sem_id = get_arg_val<uint32_t>(27);

    const auto s_q = TensorAccessor(s_q_args, q_addr, 2048u);
    const auto s_kr = TensorAccessor(s_kr_args, kr_addr, 2048u);
    const auto s_vr = TensorAccessor(s_vr_args, vr_addr, 2048u);
    const auto s_kb = TensorAccessor(s_kb_args, kb_addr, 2048u);
    const auto s_vb = TensorAccessor(s_vb_args, vb_addr, 2048u);
    const auto s_ctrl = TensorAccessor(s_ctrl_args, ctrl_addr);
    const auto s_qw = TensorAccessor(s_qw_args, qw_addr, 2048u);
    const auto s_kw = TensorAccessor(s_kw_args, kw_addr, 2048u);
    const auto s_rope = TensorAccessor(s_rope_args, rope_addr, 2048u);

    constexpr tt::CBIndex cb_q_raw = tt::CBIndex::c_0;
    constexpr tt::CBIndex cb_k = tt::CBIndex::c_1;
    constexpr tt::CBIndex cb_v = tt::CBIndex::c_2;
    constexpr tt::CBIndex cb_qw = tt::CBIndex::c_3;
    constexpr tt::CBIndex cb_cs = tt::CBIndex::c_4;
    constexpr tt::CBIndex cb_k_raw = tt::CBIndex::c_5;
    constexpr tt::CBIndex cb_kw = tt::CBIndex::c_6;
    constexpr tt::CBIndex cb_ctrl_rc = tt::CBIndex::c_7;

    const uint32_t sender_sem_addr = get_semaphore(sender_sem_id);
    const uint32_t recv_sem_addr = get_semaphore(recv_sem_id);
    const uint32_t valid_sem_addr = get_semaphore(valid_sem_id);
    volatile tt_l1_ptr uint32_t* sender_sem_ptr = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(sender_sem_addr);
    volatile tt_l1_ptr uint32_t* recv_sem_ptr = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(recv_sem_addr);
    const uint64_t sender_sem_noc = get_noc_addr(sender_x, sender_y, sender_sem_addr);
    const uint64_t recv_sem_mcast = get_noc_multicast_addr(mx0, my0, mx1, my1, recv_sem_addr);

    auto mcast_buf = [&](uint32_t l1_addr, uint32_t bytes) {
        if constexpr (MCAST_ROLE == 1u) {
            if (n_dests > 0u) {
                noc_semaphore_wait(sender_sem_ptr, n_dests);
                noc_semaphore_set(sender_sem_ptr, 0u);
                l1_fence_dsa_r(sender_sem_addr);
                uint32_t off = 0u;
                while (off < bytes) {
                    uint32_t chk = bytes - off;
                    if (chk > 16384u) {
                        chk = 16384u;
                    }
                    bh_dsa_mcast_write(
                        l1_addr + off,
                        get_noc_multicast_addr(mx0, my0, mx1, my1, l1_addr + off),
                        chk,
                        n_dests);
                    off += chk;
                }
                noc_async_write_barrier();
                bh_dsa_mcast_flag(valid_sem_addr, recv_sem_mcast, n_dests);
                noc_async_write_barrier();
            }
        }
    };

    auto recv_wait = [&]() {
        if constexpr (MCAST_ROLE == 2u) {
            noc_semaphore_set(recv_sem_ptr, 0u);
            l1_fence_dsa_r(recv_sem_addr);
            noc_semaphore_inc(sender_sem_noc, 1u);
            noc_async_atomic_barrier();
            noc_semaphore_wait(recv_sem_ptr, 1u);
            noc_semaphore_set(recv_sem_ptr, 0u);
            l1_fence_dsa_r(recv_sem_addr);
        }
    };

    const uint32_t l1_ctrl = get_write_ptr(cb_ctrl_rc);
    const uint32_t l1_rc = l1_ctrl + 256u;

    if constexpr (MCAST_ROLE == 2u) {
        recv_wait();
    } else {
        const uint64_t ctrl_noc0 = s_ctrl.get_noc_addr(0u);
        noc_async_read(ctrl_noc0, l1_ctrl, 64u);
        noc_async_read_barrier();
        invalidate_l1_cache();
        const BhCtrlHeadDsA* h_chk = reinterpret_cast<const BhCtrlHeadDsA*>(l1_ctrl);
        if (h_chk->is_tree == 2u) {
            noc_async_read(ctrl_noc0 + 16384u, l1_ctrl + 64u, 64u);
            noc_async_read_barrier();
        }
        mcast_buf(l1_ctrl, 128u);
    }
    invalidate_l1_cache();
    const BhCtrlHeadDsA* hdr = reinterpret_cast<const BhCtrlHeadDsA*>(l1_ctrl);
    const int32_t* pos_ids = reinterpret_cast<const int32_t*>(l1_ctrl + 96u);
    const uint32_t use_pos_ids = (hdr->is_tree == 2u) ? 1u : 0u;
    uint32_t pos0 = hdr->pos0;
    uint32_t max_ring = ring_tiles << 5;
    uint32_t ring_len = (ring_len_arg == 0xFFFFFFFFu) ? hdr->kv_len : ring_len_arg;
    if (ring_len > max_ring) {
        ring_len = max_ring;
    }
    if (k_len > 8u) {
        k_len = 8u;
    }
    uint32_t n_ring_blks = (ring_len + 31u) >> 5;
    uint32_t active_splits = (n_ring_blks >= 4u) ? 4u : ((n_ring_blks == 0u) ? 1u : n_ring_blks);

    volatile uint32_t* sp = reinterpret_cast<volatile uint32_t*>(sync_l1_addr);
    sp[16] = 0u;
    sp[32] = 0u;
    sp[48] = 0u;
    sp[64] = 0u;
    sp[1] = ring_len;
    sp[2] = active_splits;
    sp[3] = k_len;
    l1_fence_dsa_r(sync_l1_addr + 256u);
    asm volatile("fence rw, rw" ::: "memory");
    sp[0] = n_ring_blks + 1u;
    l1_fence_dsa_r(sync_l1_addr);
    do {
        invalidate_l1_cache();
        asm volatile("fence" ::: "memory");
    } while (sp[16] == 0u || sp[32] == 0u || sp[48] == 0u || sp[64] == 0u);
    asm volatile("fence rw, rw" ::: "memory");
    sp[0] = 0u;
    sp[1] = 0u;
    sp[2] = 0u;
    sp[3] = 0u;
    sp[16] = 0u;
    sp[32] = 0u;
    sp[48] = 0u;
    sp[64] = 0u;
    l1_fence_dsa_r(sync_l1_addr + 256u);
    asm volatile("fence rw, rw" ::: "memory");

    if (split_id >= active_splits) {
        return;
    }

    uint32_t base_b = n_ring_blks >> 2;
    uint32_t rem_b = n_ring_blks & 3u;
    uint32_t blk_cnt = base_b + ((split_id < rem_b) ? 1u : 0u);
    uint32_t blk_start = split_id * base_b + ((split_id < rem_b) ? split_id : rem_b);
    uint32_t blk_end = blk_start + blk_cnt;

    cb_reserve_back(cb_q_raw, 4u);
    uint32_t l_q = get_write_ptr(cb_q_raw);
    uint32_t q_base = h << 2;
    for (uint32_t d = 0u; d < 4u; ++d) {
        read_bf16_32_to_8_dsa(s_q.get_noc_addr(q_base + d), l_q + (d << 9));
    }

    if constexpr (HAS_NORM_ROPE != 0u) {
        cb_reserve_back(cb_qw, 4u);
        uint32_t l_qw = get_write_ptr(cb_qw);
        for (uint32_t d = 0u; d < 4u; ++d) {
            read_bf16_32_to_8_dsa(s_qw.get_noc_addr(q_base + d), l_qw + (d << 9));
        }
        if (split_id == 0u) {
            cb_reserve_back(cb_k_raw, 4u);
            cb_reserve_back(cb_kw, 4u);
            uint32_t l_kr = get_write_ptr(cb_k_raw);
            uint32_t l_kw = get_write_ptr(cb_kw);
            uint32_t kb_base = kh << 2;
            for (uint32_t d = 0u; d < 4u; ++d) {
                read_bf16_32_to_8_dsa(s_kb.get_noc_addr(kb_base + d), l_kr + (d << 9));
                read_bf16_32_to_8_dsa(s_kw.get_noc_addr(kb_base + d), l_kw + (d << 9));
            }
        }
        noc_async_read_barrier();
        cb_push_back(cb_q_raw, 4u);
        cb_push_back(cb_qw, 4u);
        if (split_id == 0u) {
            cb_push_back(cb_k_raw, 4u);
            cb_push_back(cb_kw, 4u);
        }

        cb_reserve_back(cb_cs, 8u);
        uint32_t l_cs = get_write_ptr(cb_cs);
        if constexpr (MCAST_ROLE == 2u) {
            recv_wait();
        } else {
            fill_tile8_bf16_dsa(l_cs + 0u, 0x3F80u);
            fill_tile8_bf16_dsa(l_cs + 512u, 0x0000u);
            fill_tile8_bf16_dsa(l_cs + 1024u, 0x3F80u);
            fill_tile8_bf16_dsa(l_cs + 1536u, 0x0000u);
            fill_tile8_bf16_dsa(l_cs + 2048u, 0x3F80u);
            fill_tile8_bf16_dsa(l_cs + 2560u, 0x0000u);
            fill_tile8_bf16_dsa(l_cs + 3072u, 0x3F80u);
            fill_tile8_bf16_dsa(l_cs + 3584u, 0x0000u);

            uint32_t cached_pt_lo = 0xFFFFFFFFu;
            uint32_t cached_pt_hi = 0xFFFFFFFFu;
            for (uint32_t step = 0u; step < k_len; ++step) {
                uint32_t pos = use_pos_ids ? static_cast<uint32_t>(pos_ids[step]) : (pos0 + step);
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
                    copy_tile32_row_to_tile8_dsa(l1_rc + (j << 11), pr_lo, l_cs + (j << 9), step);
                    copy_tile32_row_to_tile8_dsa(l1_rc + ((4u + j) << 11), pr_hi, l_cs + ((4u + j) << 9), step);
                }
            }
            l1_fence_dsa_r(l_cs + 4092u);
            mcast_buf(l_cs, 4096u);
        }
        cb_push_back(cb_cs, 8u);
    } else {
        noc_async_read_barrier();
        cb_push_back(cb_q_raw, 4u);
    }

    auto load_kv_batch = [&](tt::CBIndex cb_dst, const auto& acc, uint32_t b0, uint32_t cnt, uint32_t last_valid) {
        uint32_t n_tiles_tot = cnt << 2;
        uint32_t n_bytes = n_tiles_tot << 11;
        cb_reserve_back(cb_dst, 16u);
        uint32_t l_dst = get_write_ptr(cb_dst);
        if constexpr (MCAST_ROLE == 2u) {
            recv_wait();
        } else {
            for (uint32_t j = 0u; j < cnt; ++j) {
                uint32_t kv_base = ((b0 + j) * n_head_kv + kh) << 2;
                uint32_t dst_blk = l_dst + (j << 13);
                for (uint32_t d = 0u; d < 4u; ++d) {
                    noc_async_read_page(kv_base + d, acc, dst_blk + (d << 11));
                }
            }
            noc_async_read_barrier();
            if (last_valid < 32u) {
                uint32_t dst_last = l_dst + ((cnt - 1u) << 13);
                for (uint32_t d = 0u; d < 4u; ++d) {
                    uint16_t* dp = reinterpret_cast<uint16_t*>(dst_last + (d << 11));
                    for (uint32_t r = last_valid; r < 32u; ++r) {
                        zero_tile32_row_dsa(dp, r);
                    }
                }
                l1_fence_dsa_r(l_dst + n_bytes - 4u);
            }
            mcast_buf(l_dst, n_bytes);
        }
        cb_push_back(cb_dst, 16u);
    };

    uint32_t tail_valid = ring_len & 31u;
    uint32_t full_end = (tail_valid != 0u && blk_end == n_ring_blks) ? (blk_end - 1u) : blk_end;

    uint32_t b = blk_start;
    while (b < full_end) {
        uint32_t cnt = full_end - b;
        if (cnt > 4u) {
            cnt = 4u;
        }
        load_kv_batch(cb_k, s_kr, b, cnt, 32u);
        load_kv_batch(cb_v, s_vr, b, cnt, 32u);
        b += cnt;
    }
    if (full_end < blk_end) {
        load_kv_batch(cb_k, s_kr, full_end, 1u, tail_valid);
        load_kv_batch(cb_v, s_vr, full_end, 1u, tail_valid);
    }

    if (split_id == 0u) {
        if constexpr (HAS_NORM_ROPE == 0u) {
            cb_reserve_back(cb_k, 16u);
            uint32_t l_k = get_write_ptr(cb_k);
            if constexpr (MCAST_ROLE == 2u) {
                recv_wait();
            } else {
                uint32_t kb_base = kh << 2;
                for (uint32_t d = 0u; d < 4u; ++d) {
                    noc_async_read_page(kb_base + d, s_kb, l_k + (d << 11));
                }
                noc_async_read_barrier();
                if (k_len < 32u) {
                    for (uint32_t d = 0u; d < 4u; ++d) {
                        uint16_t* dp = reinterpret_cast<uint16_t*>(l_k + (d << 11));
                        for (uint32_t r = k_len; r < 32u; ++r) {
                            zero_tile32_row_dsa(dp, r);
                        }
                    }
                    l1_fence_dsa_r(l_k + 8188u);
                }
                mcast_buf(l_k, 8192u);
            }
            cb_push_back(cb_k, 16u);
        }
        cb_reserve_back(cb_v, 16u);
        uint32_t l_v = get_write_ptr(cb_v);
        if constexpr (MCAST_ROLE == 2u) {
            recv_wait();
        } else {
            uint32_t vb_base = kh << 2;
            for (uint32_t d = 0u; d < 4u; ++d) {
                noc_async_read_page(vb_base + d, s_vb, l_v + (d << 11));
            }
            noc_async_read_barrier();
            if (k_len < 32u) {
                for (uint32_t d = 0u; d < 4u; ++d) {
                    uint16_t* dp = reinterpret_cast<uint16_t*>(l_v + (d << 11));
                    for (uint32_t r = k_len; r < 32u; ++r) {
                        zero_tile32_row_dsa(dp, r);
                    }
                }
                l1_fence_dsa_r(l_v + 8188u);
            }
            mcast_buf(l_v, 8192u);
        }
        cb_push_back(cb_v, 16u);
    }

    noc_async_read_barrier();
    noc_async_write_barrier();
    noc_async_atomic_barrier();
}

}

void kernel_main() {
    constexpr uint32_t mcast_role = get_compile_time_arg_val(0);
    constexpr uint32_t has_norm_rope = get_compile_time_arg_val(1);
    run_reader_ds_attn_wide<mcast_role, has_norm_rope>();
}
