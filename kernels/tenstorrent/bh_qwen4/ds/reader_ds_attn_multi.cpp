#include <cstdint>
#include "api/dataflow/dataflow_api.h"

namespace {

FORCE_INLINE void l1_fence_dam_r(uint32_t addr) {
    const uint32_t v = *reinterpret_cast<const volatile uint32_t*>(addr);
    asm volatile("addi zero, %0, 0" :: "r"(v) : "memory");
}

template <uint32_t STEP_K>
FORCE_INLINE void read_bf16_32_to_tile_dam(uint64_t src_noc, uint32_t dst) {
    if constexpr (STEP_K == 4u) {
        noc_async_read_one_packet(src_noc, dst, 1024u);
    } else {
        noc_async_read_one_packet(src_noc, dst, 256u);
        noc_async_read_one_packet(src_noc + 512u, dst + 256u, 256u);
    }
}

FORCE_INLINE void zero_u32_dam(uint32_t addr, uint32_t n_words) {
    uint32_t* p = reinterpret_cast<uint32_t*>(addr);
    for (uint32_t i = 0u; i < n_words; ++i) {
        p[i] = 0u;
    }
    l1_fence_dam_r(addr + (n_words << 2) - 4u);
}

FORCE_INLINE void zero_tile32_row_dam(uint16_t* dst, uint32_t r) {
    uint32_t df = (r >> 4) << 1;
    uint32_t dr = r & 15u;
    uint32_t* d0 = reinterpret_cast<uint32_t*>(dst + (df << 8) + (dr << 4));
    uint32_t* d1 = reinterpret_cast<uint32_t*>(dst + ((df + 1u) << 8) + (dr << 4));
    for (uint32_t c = 0u; c < 8u; ++c) {
        d0[c] = 0u;
        d1[c] = 0u;
    }
}

template <uint32_t STEP_K>
FORCE_INLINE void fill_tile_bf16_dam(uint32_t l1_addr, uint16_t val) {
    constexpr uint32_t N_U32 = (STEP_K == 4u) ? 256u : 128u;
    uint32_t v32 = (static_cast<uint32_t>(val) << 16) | val;
    uint32_t* p = reinterpret_cast<uint32_t*>(l1_addr);
    for (uint32_t i = 0u; i < N_U32; ++i) {
        p[i] = v32;
    }
}

template <uint32_t STEP_K>
FORCE_INLINE void copy_tile32_row_to_tile_dam(uint32_t src_2048, uint32_t sr, uint32_t dst_tile, uint32_t dr) {
    constexpr uint32_t FACE1_U32 = (STEP_K == 4u) ? 128u : 64u;
    uint32_t sf = (sr >> 4) << 1;
    uint32_t sr16 = sr & 15u;
    const uint32_t* s0 = reinterpret_cast<const uint32_t*>(src_2048) + (sf << 7) + (sr16 << 3);
    const uint32_t* s1 = reinterpret_cast<const uint32_t*>(src_2048) + ((sf + 1u) << 7) + (sr16 << 3);
    uint32_t* d0 = reinterpret_cast<uint32_t*>(dst_tile) + (dr << 3);
    uint32_t* d1 = d0 + FACE1_U32;
    for (uint32_t c = 0u; c < 8u; ++c) {
        d0[c] = s0[c];
        d1[c] = s1[c];
    }
}

template <uint32_t MCAST_ROLE, uint32_t HAS_NORM_ROPE, uint32_t STEP_K>
static inline void run_reader_ds_attn_multi() {
    static_assert(STEP_K == 2u || STEP_K == 4u);
    constexpr uint32_t STEP_SHIFT = (STEP_K == 4u) ? 2u : 1u;
    constexpr uint32_t TILE_SHIFT = (STEP_K == 4u) ? 10u : 9u;
    constexpr uint32_t TILE_BYTES = 1u << TILE_SHIFT;
    constexpr uint32_t FACE1_BYTES = TILE_BYTES >> 1;
    constexpr uint32_t ROW_GRP_BYTES = STEP_K << 5;
    constexpr uint32_t QI_SHIFT = (STEP_K == 4u) ? 7u : 6u;

    constexpr auto s_q_args = TensorAccessorArgs<3u>();
    constexpr auto s_kr_args = TensorAccessorArgs<s_q_args.next_compile_time_args_offset()>();
    constexpr auto s_vr_args = TensorAccessorArgs<s_kr_args.next_compile_time_args_offset()>();
    constexpr auto s_kb_args = TensorAccessorArgs<s_vr_args.next_compile_time_args_offset()>();
    constexpr auto s_vb_args = TensorAccessorArgs<s_kb_args.next_compile_time_args_offset()>();
    constexpr auto s_ctrl_args = TensorAccessorArgs<s_vb_args.next_compile_time_args_offset()>();
    constexpr auto s_tbl_args = TensorAccessorArgs<s_ctrl_args.next_compile_time_args_offset()>();
    constexpr auto s_qw_args = TensorAccessorArgs<s_tbl_args.next_compile_time_args_offset()>();
    constexpr auto s_kw_args = TensorAccessorArgs<s_qw_args.next_compile_time_args_offset()>();
    constexpr auto s_rope_args = TensorAccessorArgs<s_kw_args.next_compile_time_args_offset()>();

    uint32_t q_addr = get_arg_val<uint32_t>(0);
    uint32_t kb_addr = get_arg_val<uint32_t>(1);
    uint32_t vb_addr = get_arg_val<uint32_t>(2);
    uint32_t ctrl_addr = get_arg_val<uint32_t>(3);
    uint32_t tbl_addr = get_arg_val<uint32_t>(4);
    uint32_t qw_addr = get_arg_val<uint32_t>(5);
    uint32_t kw_addr = get_arg_val<uint32_t>(6);
    uint32_t rope_addr = get_arg_val<uint32_t>(7);
    uint32_t seq_slot = get_arg_val<uint32_t>(8);
    uint32_t kh = get_arg_val<uint32_t>(9);
    uint32_t q_grp = get_arg_val<uint32_t>(10);
    uint32_t n_head_kv = get_arg_val<uint32_t>(11);
    uint32_t ds_layer_idx = get_arg_val<uint32_t>(12);
    uint32_t ring_tiles = get_arg_val<uint32_t>(13);
    uint32_t max_ctx = get_arg_val<uint32_t>(14);
    uint32_t sync_l1_addr = get_arg_val<uint32_t>(15);
    uint32_t peer_x = get_arg_val<uint32_t>(16);
    uint32_t peer_y = get_arg_val<uint32_t>(17);
    uint32_t sender_sem_id = get_arg_val<uint32_t>(18);
    uint32_t recv_sem_id = get_arg_val<uint32_t>(19);

    const auto s_q = TensorAccessor(s_q_args, q_addr, 2048u);
    const auto s_kb = TensorAccessor(s_kb_args, kb_addr, 2048u);
    const auto s_vb = TensorAccessor(s_vb_args, vb_addr, 2048u);
    const auto s_ctrl = TensorAccessor(s_ctrl_args, ctrl_addr);
    const auto s_tbl = TensorAccessor(s_tbl_args, tbl_addr, 4096u);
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
    volatile tt_l1_ptr uint32_t* sender_sem_ptr = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(sender_sem_addr);
    volatile tt_l1_ptr uint32_t* recv_sem_ptr = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(recv_sem_addr);
    const uint64_t peer_sender_sem = get_noc_addr(peer_x, peer_y, sender_sem_addr);
    const uint64_t peer_recv_sem = get_noc_addr(peer_x, peer_y, recv_sem_addr);

    auto send_peer = [&](uint32_t l1_addr, uint32_t bytes) {
        if constexpr (MCAST_ROLE == 1u) {
            noc_semaphore_wait(sender_sem_ptr, 1u);
            noc_semaphore_set(sender_sem_ptr, 0u);
            l1_fence_dam_r(sender_sem_addr);
            uint32_t off = 0u;
            while (off < bytes) {
                uint32_t chk = bytes - off;
                if (chk > 16384u) {
                    chk = 16384u;
                }
                noc_async_write_one_packet(l1_addr + off, get_noc_addr(peer_x, peer_y, l1_addr + off), chk);
                off += chk;
            }
            noc_async_write_barrier();
            noc_semaphore_inc(peer_recv_sem, 1u);
            noc_async_atomic_barrier();
        }
    };

    auto recv_wait = [&]() {
        if constexpr (MCAST_ROLE == 2u) {
            noc_semaphore_set(recv_sem_ptr, 0u);
            l1_fence_dam_r(recv_sem_addr);
            noc_semaphore_inc(peer_sender_sem, 1u);
            noc_async_atomic_barrier();
            noc_semaphore_wait(recv_sem_ptr, 1u);
            noc_semaphore_set(recv_sem_ptr, 0u);
            l1_fence_dam_r(recv_sem_addr);
        }
    };

    const uint32_t l1_ctrl = get_write_ptr(cb_ctrl_rc);
    const uint32_t l1_rc = l1_ctrl + 1024u;

    if constexpr (MCAST_ROLE == 2u) {
        recv_wait();
    } else {
        const uint64_t ctrl_noc0 = s_ctrl.get_noc_addr(0u);
        noc_async_read(ctrl_noc0, l1_ctrl, 64u);
        noc_async_read(ctrl_noc0 + 16384u, l1_ctrl + 64u, 192u);
        noc_async_read(ctrl_noc0 + 32768u, l1_ctrl + 256u, 576u);
        noc_async_read(s_tbl.get_noc_addr(ds_layer_idx), l1_ctrl + 832u, 128u);
        noc_async_read_barrier();
        send_peer(l1_ctrl, 960u);
    }
    invalidate_l1_cache();

    const uint32_t m_tokens = *reinterpret_cast<const uint32_t*>(l1_ctrl);
    const int32_t* pos_ids = reinterpret_cast<const int32_t*>(l1_ctrl + 96u);
    const int32_t* parent = reinterpret_cast<const int32_t*>(l1_ctrl + 288u);
    const uint32_t* tail_pad = reinterpret_cast<const uint32_t*>(l1_ctrl + 800u);
    const uint32_t* k_ring_tbl = reinterpret_cast<const uint32_t*>(l1_ctrl + 832u);
    const uint32_t* v_ring_tbl = reinterpret_cast<const uint32_t*>(l1_ctrl + 896u);

    uint32_t n_seqs = m_tokens >> STEP_SHIFT;
    if (n_seqs > 8u) {
        n_seqs = 8u;
    }
    uint32_t active = (seq_slot < n_seqs) ? 1u : 0u;
    uint32_t max_ring = ring_tiles << 5;
    uint32_t ring_len = 0u;
    uint32_t kr_addr = 0u;
    uint32_t vr_addr = 0u;
    if (active != 0u) {
        int32_t rl_i = parent[seq_slot];
        ring_len = (rl_i > 0) ? static_cast<uint32_t>(rl_i) : 0u;
        if (ring_len > max_ring) {
            ring_len = max_ring;
        }
        uint32_t sid = tail_pad[seq_slot] & 15u;
        kr_addr = k_ring_tbl[sid];
        vr_addr = v_ring_tbl[sid];
        if (kr_addr == 0u || vr_addr == 0u) {
            ring_len = 0u;
        }
    }
    uint32_t n_ring_blks = (ring_len + 31u) >> 5;

    volatile uint32_t* sp = reinterpret_cast<volatile uint32_t*>(sync_l1_addr);
    sp[16] = 0u;
    sp[32] = 0u;
    sp[48] = 0u;
    sp[64] = 0u;
    sp[1] = ring_len;
    sp[2] = active;
    sp[3] = STEP_K;
    l1_fence_dam_r(sync_l1_addr + 256u);
    asm volatile("fence rw, rw" ::: "memory");
    sp[0] = n_ring_blks + 1u;
    l1_fence_dam_r(sync_l1_addr);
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
    l1_fence_dam_r(sync_l1_addr + 256u);
    asm volatile("fence rw, rw" ::: "memory");

    if (active == 0u) {
        return;
    }

    const auto s_kr = TensorAccessor(s_kr_args, kr_addr, 2048u);
    const auto s_vr = TensorAccessor(s_vr_args, vr_addr, 2048u);
    const uint32_t grp_f0_off = (STEP_K == 4u)
        ? (((seq_slot >> 2) << 10) + ((seq_slot & 3u) << 7))
        : (seq_slot << 6);
    const uint32_t grp_f1_off = grp_f0_off + 512u;
    const uint32_t q_head_base = (kh << 3) + (q_grp << 2);
    const uint32_t kb_base = kh << 2;

    if constexpr (HAS_NORM_ROPE != 0u) {
        cb_reserve_back(cb_cs, 8u);
        uint32_t l_cs = get_write_ptr(cb_cs);
        if constexpr (MCAST_ROLE == 2u) {
            recv_wait();
        } else {
            for (uint32_t j = 0u; j < 8u; ++j) {
                fill_tile_bf16_dam<STEP_K>(l_cs + (j << TILE_SHIFT), ((j & 1u) == 0u) ? 0x3F80u : 0x0000u);
            }

            uint32_t cached_pt_lo = 0xFFFFFFFFu;
            uint32_t cached_pt_hi = 0xFFFFFFFFu;
            for (uint32_t step = 0u; step < STEP_K; ++step) {
                int32_t pos_i = pos_ids[(seq_slot << STEP_SHIFT) + step];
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
                    for (uint32_t qi = 0u; qi < 4u; ++qi) {
                        uint32_t dr = (qi << STEP_SHIFT) + step;
                        copy_tile32_row_to_tile_dam<STEP_K>(l1_rc + (j << 11), pr_lo, l_cs + (j << TILE_SHIFT), dr);
                        copy_tile32_row_to_tile_dam<STEP_K>(l1_rc + ((4u + j) << 11), pr_hi, l_cs + ((4u + j) << TILE_SHIFT), dr);
                    }
                }
            }
            l1_fence_dam_r(l_cs + (8u * TILE_BYTES) - 4u);
            send_peer(l_cs, 8u * TILE_BYTES);
        }
        cb_push_back(cb_cs, 8u);
    }

    cb_reserve_back(cb_q_raw, 4u);
    uint32_t l_q = get_write_ptr(cb_q_raw);
    for (uint32_t qi = 0u; qi < 4u; ++qi) {
        uint32_t q_base = (q_head_base + qi) << 2;
        uint32_t qi_off = qi << QI_SHIFT;
        for (uint32_t d = 0u; d < 4u; ++d) {
            uint64_t q_noc = s_q.get_noc_addr(q_base + d);
            noc_async_read_one_packet(q_noc + grp_f0_off, l_q + (d << TILE_SHIFT) + qi_off, ROW_GRP_BYTES);
            noc_async_read_one_packet(q_noc + grp_f1_off, l_q + (d << TILE_SHIFT) + FACE1_BYTES + qi_off, ROW_GRP_BYTES);
        }
    }

    if constexpr (HAS_NORM_ROPE != 0u) {
        cb_reserve_back(cb_qw, 4u);
        cb_reserve_back(cb_k_raw, 4u);
        cb_reserve_back(cb_kw, 4u);
        uint32_t l_qw = get_write_ptr(cb_qw);
        uint32_t l_kr = get_write_ptr(cb_k_raw);
        uint32_t l_kw = get_write_ptr(cb_kw);
        zero_u32_dam(l_kr, TILE_BYTES);
        for (uint32_t qi = 0u; qi < 4u; ++qi) {
            uint32_t qw_base = (q_head_base + qi) << 2;
            uint32_t qi_off = qi << QI_SHIFT;
            for (uint32_t d = 0u; d < 4u; ++d) {
                uint64_t qw_noc = s_qw.get_noc_addr(qw_base + d);
                noc_async_read_one_packet(qw_noc, l_qw + (d << TILE_SHIFT) + qi_off, ROW_GRP_BYTES);
                noc_async_read_one_packet(qw_noc + 512u, l_qw + (d << TILE_SHIFT) + FACE1_BYTES + qi_off, ROW_GRP_BYTES);
            }
        }
        for (uint32_t d = 0u; d < 4u; ++d) {
            uint64_t k_noc = s_kb.get_noc_addr(kb_base + d);
            noc_async_read_one_packet(k_noc + grp_f0_off, l_kr + (d << TILE_SHIFT), ROW_GRP_BYTES);
            noc_async_read_one_packet(k_noc + grp_f1_off, l_kr + (d << TILE_SHIFT) + FACE1_BYTES, ROW_GRP_BYTES);
            read_bf16_32_to_tile_dam<STEP_K>(s_kw.get_noc_addr(kb_base + d), l_kw + (d << TILE_SHIFT));
        }
        noc_async_read_barrier();
        cb_push_back(cb_q_raw, 4u);
        cb_push_back(cb_qw, 4u);
        cb_push_back(cb_k_raw, 4u);
        cb_push_back(cb_kw, 4u);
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
                invalidate_l1_cache();
                uint32_t dst_last = l_dst + ((cnt - 1u) << 13);
                for (uint32_t d = 0u; d < 4u; ++d) {
                    uint16_t* dp = reinterpret_cast<uint16_t*>(dst_last + (d << 11));
                    for (uint32_t r = last_valid; r < 32u; ++r) {
                        zero_tile32_row_dam(dp, r);
                    }
                }
                l1_fence_dam_r(l_dst + n_bytes - 4u);
            }
            send_peer(l_dst, n_bytes);
        }
        cb_push_back(cb_dst, 16u);
    };

    uint32_t tail_valid = ring_len & 31u;
    uint32_t full_end = (tail_valid != 0u && n_ring_blks > 0u) ? (n_ring_blks - 1u) : n_ring_blks;

    uint32_t b = 0u;
    while (b < full_end) {
        uint32_t cnt = full_end - b;
        if (cnt > 4u) {
            cnt = 4u;
        }
        load_kv_batch(cb_k, s_kr, b, cnt, 32u);
        load_kv_batch(cb_v, s_vr, b, cnt, 32u);
        b += cnt;
    }
    if (full_end < n_ring_blks) {
        load_kv_batch(cb_k, s_kr, full_end, 1u, tail_valid);
        load_kv_batch(cb_v, s_vr, full_end, 1u, tail_valid);
    }

    if constexpr (HAS_NORM_ROPE == 0u) {
        cb_reserve_back(cb_k, 16u);
        uint32_t l_k = get_write_ptr(cb_k);
        if constexpr (MCAST_ROLE == 2u) {
            recv_wait();
        } else {
            zero_u32_dam(l_k, 2048u);
            for (uint32_t d = 0u; d < 4u; ++d) {
                uint64_t k_noc = s_kb.get_noc_addr(kb_base + d);
                noc_async_read_one_packet(k_noc + grp_f0_off, l_k + (d << 11), ROW_GRP_BYTES);
                noc_async_read_one_packet(k_noc + grp_f1_off, l_k + (d << 11) + 512u, ROW_GRP_BYTES);
            }
            noc_async_read_barrier();
            send_peer(l_k, 8192u);
        }
        cb_push_back(cb_k, 16u);
    }

    cb_reserve_back(cb_v, 16u);
    uint32_t l_v = get_write_ptr(cb_v);
    if constexpr (MCAST_ROLE == 2u) {
        recv_wait();
    } else {
        zero_u32_dam(l_v, 2048u);
        for (uint32_t d = 0u; d < 4u; ++d) {
            uint64_t v_noc = s_vb.get_noc_addr(kb_base + d);
            noc_async_read_one_packet(v_noc + grp_f0_off, l_v + (d << 11), ROW_GRP_BYTES);
            noc_async_read_one_packet(v_noc + grp_f1_off, l_v + (d << 11) + 512u, ROW_GRP_BYTES);
        }
        noc_async_read_barrier();
        send_peer(l_v, 8192u);
    }
    cb_push_back(cb_v, 16u);

    noc_async_read_barrier();
    noc_async_write_barrier();
    noc_async_atomic_barrier();
}

}

void kernel_main() {
    constexpr uint32_t mcast_role = get_compile_time_arg_val(0);
    constexpr uint32_t has_norm_rope = get_compile_time_arg_val(1);
    constexpr uint32_t step_k = get_compile_time_arg_val(2);
    run_reader_ds_attn_multi<mcast_role, has_norm_rope, step_k>();
}
