#include <cstdint>
#include "api/dataflow/dataflow_api.h"

namespace {

FORCE_INLINE void l1_fence_dsc_w(uint32_t addr) {
    const uint32_t v = *reinterpret_cast<const volatile uint32_t*>(addr);
    asm volatile("addi zero, %0, 0" :: "r"(v) : "memory");
}

FORCE_INLINE uint64_t core_noc_dsc(uint32_t xy, uint32_t l1_addr) {
    return get_noc_addr(xy >> 8, xy & 0xFFu, l1_addr);
}

FORCE_INLINE void zero_scratch_4_dsc(uint32_t base) {
    uint32_t* p = reinterpret_cast<uint32_t*>(base);
    for (uint32_t i = 0u; i < 2048u; ++i) {
        p[i] = 0u;
    }
    l1_fence_dsc_w(base + 8188u);
}

template <uint32_t TALL>
FORCE_INLINE void expand_bf16_tall_to_32_prezero_dsc(uint32_t src, uint32_t dst_2048) {
    const uint32_t* s = reinterpret_cast<const uint32_t*>(src);
    uint32_t* d = reinterpret_cast<uint32_t*>(dst_2048);
    if constexpr (TALL == 32u) {
        for (uint32_t i = 0u; i < 512u; ++i) {
            d[i] = s[i];
        }
        l1_fence_dsc_w(dst_2048 + 2044u);
    } else if constexpr (TALL == 16u) {
        for (uint32_t i = 0u; i < 256u; ++i) {
            d[i] = s[i];
        }
        l1_fence_dsc_w(dst_2048 + 1020u);
    } else {
        for (uint32_t i = 0u; i < 64u; ++i) {
            d[i] = s[i];
            d[128u + i] = s[64u + i];
        }
        l1_fence_dsc_w(dst_2048 + 764u);
    }
}

FORCE_INLINE void expand_odd8_16_to_32_prezero_dsc(uint32_t src_1024, uint32_t dst_2048) {
    const uint32_t* s = reinterpret_cast<const uint32_t*>(src_1024);
    uint32_t* d = reinterpret_cast<uint32_t*>(dst_2048);
    for (uint32_t u = 0u; u < 8u; ++u) {
        const uint32_t sr = (u << 1) + 1u;
        const uint32_t* s0 = s + (sr << 3);
        const uint32_t* s1 = s0 + 128u;
        uint32_t* d0 = d + (u << 3);
        uint32_t* d1 = d0 + 128u;
        for (uint32_t c = 0u; c < 8u; ++c) {
            d0[c] = s0[c];
            d1[c] = s1[c];
        }
    }
    l1_fence_dsc_w(dst_2048 + 764u);
}

FORCE_INLINE void copy_u32_dsc(uint32_t src, uint32_t dst, uint32_t n_words) {
    const uint32_t* s = reinterpret_cast<const uint32_t*>(src);
    uint32_t* d = reinterpret_cast<uint32_t*>(dst);
    for (uint32_t i = 0u; i < n_words; ++i) {
        d[i] = s[i];
    }
}

template <uint32_t TALL>
FORCE_INLINE uint32_t tile_elem_off_dsc_w(uint32_t r, uint32_t c) {
    if constexpr (TALL == 32u) {
        uint32_t face = ((r >> 4) << 1) | (c >> 4);
        return (face << 8) + ((r & 15u) << 4) + (c & 15u);
    } else {
        constexpr uint32_t FACE_SHIFT = (TALL == 16u) ? 8u : 7u;
        return ((c >> 4) << FACE_SHIFT) + (r << 4) + (c & 15u);
    }
}

template <uint32_t TALL>
FORCE_INLINE void zero_tile_row_dsc_w(uint32_t tile_base, uint32_t r) {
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
FORCE_INLINE void copy_tile_row_dsc_w(uint32_t src_base, uint32_t sr, uint32_t dst_base, uint32_t dr) {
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
FORCE_INLINE void bcast_tile_row_dsc_w(uint32_t tile_base, uint32_t r, uint16_t val_lo, uint16_t val_hi) {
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

template <uint32_t WRITE_X_OUT, uint32_t HAS_CONV_PRE, uint32_t CONV_PROJ_L1, uint32_t GROUP_SIZE, uint32_t TALL, uint32_t PAIR_MODE>
static inline void run_writer_ds_conv_norm() {
    static_assert(TALL == 8u || TALL == 16u || TALL == 32u);
    constexpr uint32_t OUT_W = (GROUP_SIZE == 16u) ? 2u : 1u;
    constexpr uint32_t DYN_NT = 8u * OUT_W;
    constexpr uint32_t TILE_SHIFT = (TALL == 32u) ? 11u : ((TALL == 16u) ? 10u : 9u);
    constexpr uint32_t TILE_BYTES = 1u << TILE_SHIFT;
    constexpr uint32_t TILE_U32 = TILE_BYTES >> 2;

    constexpr auto s_xout_args = TensorAccessorArgs<6u>();
    constexpr auto s_cw_args = TensorAccessorArgs<s_xout_args.next_compile_time_args_offset()>();
    constexpr auto s_dyn_out_args = TensorAccessorArgs<s_cw_args.next_compile_time_args_offset()>();
    constexpr auto s_out_args = TensorAccessorArgs<s_dyn_out_args.next_compile_time_args_offset()>();

    uint32_t sub = get_arg_val<uint32_t>(0);
    uint32_t k_len = get_arg_val<uint32_t>(1);
    uint32_t xout_addr = get_arg_val<uint32_t>(2);
    uint32_t conv_w_addr = get_arg_val<uint32_t>(3);
    uint32_t dyn_out_addr = get_arg_val<uint32_t>(4);
    uint32_t out_addr = get_arg_val<uint32_t>(5);
    uint32_t gather_sem_id = get_arg_val<uint32_t>(6);
    uint32_t inv_sem_id = get_arg_val<uint32_t>(7);
    uint32_t ag_sem_id = get_arg_val<uint32_t>(8);
    uint32_t dyn_sem_id = get_arg_val<uint32_t>(9);
    uint32_t core_xy[8];
    for (uint32_t i = 0u; i < 8u; ++i) {
        core_xy[i] = get_arg_val<uint32_t>(10u + i);
    }

    if (k_len > TALL) {
        k_len = TALL;
    }

    constexpr tt::CBIndex cb_w1 = tt::CBIndex::c_9;
    constexpr tt::CBIndex cb_xnorm_all = tt::CBIndex::c_10;
    constexpr tt::CBIndex cb_gather = tt::CBIndex::c_11;
    constexpr tt::CBIndex cb_inv_rms = tt::CBIndex::c_12;
    constexpr tt::CBIndex cb_dyn_exch = tt::CBIndex::c_14;
    constexpr tt::CBIndex cb_scr = tt::CBIndex::c_15;
    constexpr tt::CBIndex cb_x_out = tt::CBIndex::c_16;
    constexpr tt::CBIndex cb_psq = tt::CBIndex::c_17;
    constexpr tt::CBIndex cb_inv_out = tt::CBIndex::c_18;
    constexpr tt::CBIndex cb_xnorm = tt::CBIndex::c_19;
    constexpr tt::CBIndex cb_dyn_out = tt::CBIndex::c_20;
    constexpr tt::CBIndex cb_conv_out = tt::CBIndex::c_21;
    constexpr tt::CBIndex cb_pre_h1 = tt::CBIndex::c_29;
    constexpr tt::CBIndex cb_pre_d0 = tt::CBIndex::c_30;
    constexpr tt::CBIndex cb_pre_d1 = tt::CBIndex::c_31;

    const auto s_out = TensorAccessor(s_out_args, out_addr, 2048u);
    const uint32_t scr_base = get_write_ptr(cb_scr);
    zero_scratch_4_dsc(scr_base);

    const uint32_t td0 = sub << 3;
    const uint32_t gather_sem_addr = get_semaphore(gather_sem_id);
    const uint32_t inv_sem_addr = get_semaphore(inv_sem_id);
    const uint32_t ag_sem_addr = get_semaphore(ag_sem_id);
    const uint32_t dyn_sem_addr = get_semaphore(dyn_sem_id);
    volatile tt_l1_ptr uint32_t* gather_sem_ptr = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(gather_sem_addr);
    volatile tt_l1_ptr uint32_t* inv_sem_ptr = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(inv_sem_addr);
    volatile tt_l1_ptr uint32_t* ag_sem_ptr = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(ag_sem_addr);
    volatile tt_l1_ptr uint32_t* dyn_sem_ptr = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(dyn_sem_addr);

    if constexpr (WRITE_X_OUT != 0u) {
        const auto s_xout = TensorAccessor(s_xout_args, xout_addr, 2048u);
        cb_wait_front(cb_x_out, 8u);
        invalidate_l1_cache();
        uint32_t l_xo = get_read_ptr(cb_x_out);
        for (uint32_t half = 0u; half < 2u; ++half) {
            for (uint32_t ti = 0u; ti < 4u; ++ti) {
                uint32_t idx = (half << 2) + ti;
                expand_bf16_tall_to_32_prezero_dsc<TALL>(l_xo + (idx << TILE_SHIFT), scr_base + (ti << 11));
                noc_async_write_page(td0 + idx, s_xout, scr_base + (ti << 11));
            }
            noc_async_writes_flushed();
        }
        cb_pop_front(cb_x_out, 8u);
    }

    cb_wait_front(cb_psq, 1u);
    uint32_t l_psq = get_read_ptr(cb_psq);
    if (sub == 0u) {
        uint32_t g_base = get_write_ptr(cb_gather);
        invalidate_l1_cache();
        copy_u32_dsc(l_psq, g_base, TILE_U32);
        l1_fence_dsc_w(g_base + TILE_BYTES - 4u);
        cb_pop_front(cb_psq, 1u);
        noc_semaphore_wait(gather_sem_ptr, 7u);
        noc_semaphore_set(gather_sem_ptr, 0u);
        l1_fence_dsc_w(gather_sem_addr);
        invalidate_l1_cache();
        cb_reserve_back(cb_gather, 8u);
        cb_push_back(cb_gather, 8u);

        cb_wait_front(cb_inv_out, 1u);
        uint32_t l_inv_src = get_read_ptr(cb_inv_out);
        uint32_t l_inv_dst = get_write_ptr(cb_inv_rms);
        for (uint32_t dst_c = 1u; dst_c < 8u; ++dst_c) {
            noc_async_write_one_packet(l_inv_src, core_noc_dsc(core_xy[dst_c], l_inv_dst), TILE_BYTES);
        }
        noc_async_write_barrier();
        for (uint32_t dst_c = 1u; dst_c < 8u; ++dst_c) {
            noc_semaphore_inc(core_noc_dsc(core_xy[dst_c], inv_sem_addr), 1u);
        }
        noc_async_atomic_barrier();
        cb_pop_front(cb_inv_out, 1u);
    } else {
        uint32_t g_dst = get_write_ptr(cb_gather) + (sub << TILE_SHIFT);
        noc_async_write_one_packet(l_psq, core_noc_dsc(core_xy[0], g_dst), TILE_BYTES);
        noc_async_write_barrier();
        noc_semaphore_inc(core_noc_dsc(core_xy[0], gather_sem_addr), 1u);
        noc_async_atomic_barrier();
        cb_pop_front(cb_psq, 1u);

        noc_semaphore_wait(inv_sem_ptr, 1u);
        noc_semaphore_set(inv_sem_ptr, 0u);
        l1_fence_dsc_w(inv_sem_addr);
        invalidate_l1_cache();
        cb_reserve_back(cb_inv_rms, 1u);
        cb_push_back(cb_inv_rms, 1u);
    }

    if constexpr (HAS_CONV_PRE == 0u) {
        if constexpr (WRITE_X_OUT != 0u && PAIR_MODE == 2u && TALL == 16u) {
            noc_async_write_barrier();
            zero_scratch_4_dsc(scr_base);
        }
        cb_wait_front(cb_xnorm, 8u);
        invalidate_l1_cache();
        uint32_t l_xn = get_read_ptr(cb_xnorm);
        for (uint32_t half = 0u; half < 2u; ++half) {
            for (uint32_t ti = 0u; ti < 4u; ++ti) {
                uint32_t idx = (half << 2) + ti;
                if constexpr (PAIR_MODE == 2u && TALL == 16u) {
                    expand_odd8_16_to_32_prezero_dsc(l_xn + (idx << TILE_SHIFT), scr_base + (ti << 11));
                } else {
                    expand_bf16_tall_to_32_prezero_dsc<TALL>(l_xn + (idx << TILE_SHIFT), scr_base + (ti << 11));
                }
                noc_async_write_page(td0 + idx, s_out, scr_base + (ti << 11));
            }
            noc_async_writes_flushed();
        }
        noc_async_write_barrier();
        cb_pop_front(cb_xnorm, 8u);
        return;
    }

    cb_wait_front(cb_xnorm, 8u);
    uint32_t l_xn = get_read_ptr(cb_xnorm);
    uint32_t xall_base = get_write_ptr(cb_xnorm_all);
    uint32_t my_slot_addr = xall_base + (sub << (TILE_SHIFT + 3u));
    invalidate_l1_cache();
    copy_u32_dsc(l_xn, my_slot_addr, 8u * TILE_U32);
    l1_fence_dsc_w(my_slot_addr + 8u * TILE_BYTES - 4u);
    for (uint32_t dst_c = 0u; dst_c < 8u; ++dst_c) {
        if (dst_c == sub) {
            continue;
        }
        noc_async_write_one_packet(l_xn, core_noc_dsc(core_xy[dst_c], my_slot_addr), 8u * TILE_BYTES);
    }
    noc_async_write_barrier();
    for (uint32_t dst_c = 0u; dst_c < 8u; ++dst_c) {
        if (dst_c == sub) {
            continue;
        }
        noc_semaphore_inc(core_noc_dsc(core_xy[dst_c], ag_sem_addr), 1u);
    }
    noc_async_atomic_barrier();
    cb_pop_front(cb_xnorm, 8u);

    noc_semaphore_wait(ag_sem_ptr, 7u);
    noc_semaphore_set(ag_sem_ptr, 0u);
    l1_fence_dsc_w(ag_sem_addr);
    invalidate_l1_cache();
    cb_reserve_back(cb_xnorm_all, 64u);
    cb_push_back(cb_xnorm_all, 64u);

    const uint32_t w_tb = get_tile_size(cb_w1);
    constexpr uint32_t block_k = 4u;
    constexpr uint32_t k_step = 8u;
    constexpr uint32_t slot_tiles = block_k * OUT_W;
    const uint32_t slot_bytes = slot_tiles * w_tb;
    const uint32_t row_bytes = OUT_W * w_tb;
    const uint32_t w_base = get_write_ptr(cb_w1);
    const uint32_t n_base = sub * OUT_W;
    uint32_t started = 0u;
    uint32_t handed = 0u;
    uint32_t slot = 0u;

    if constexpr (CONV_PROJ_L1 != 0u) {
        const auto s_cw = TensorAccessor(s_cw_args, conv_w_addr, w_tb);
        for (uint32_t k0 = block_k; k0 < 64u; k0 += k_step) {
            while ((started - handed) >= 4u ||
                   !cb_pages_reservable_at_back(cb_w1, (started - handed + 1u) * slot_tiles)) {
                if (handed < started && noc_cmd_buf_ready(noc_index, read_cmd_buf) &&
                    ncrisc_noc_read_with_transaction_id_flushed(noc_index, 1u + (handed & 3u))) {
                    cb_push_back(cb_w1, slot_tiles);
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
        for (uint32_t k0 = block_k; k0 < 64u; k0 += k_step) {
            while ((started - handed) >= 4u ||
                   !cb_pages_reservable_at_back(cb_w1, (started - handed + 1u) * slot_tiles)) {
                if (handed < started && noc_cmd_buf_ready(noc_index, read_cmd_buf) &&
                    ncrisc_noc_read_with_transaction_id_flushed(noc_index, 1u + (handed & 3u))) {
                    cb_push_back(cb_w1, slot_tiles);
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
            cb_push_back(cb_w1, slot_tiles);
            ++handed;
        }
    }
    noc_async_read_barrier();
    while (!noc_cmd_buf_ready(noc_index, read_cmd_buf)) {
    }
    noc_async_read_set_trid(0u);

    const auto s_dyn_out = TensorAccessor(s_dyn_out_args, dyn_out_addr, 2048u);
    cb_wait_front(cb_dyn_out, OUT_W);
    invalidate_l1_cache();
    uint32_t l_do = get_read_ptr(cb_dyn_out);
    for (uint32_t wi = 0u; wi < OUT_W; ++wi) {
        expand_bf16_tall_to_32_prezero_dsc<TALL>(l_do + (wi << TILE_SHIFT), scr_base + (wi << 11));
        noc_async_write_page(n_base + wi, s_dyn_out, scr_base + (wi << 11));
    }

    const uint32_t exch_base = get_write_ptr(cb_dyn_exch);
    if (sub < 4u) {
        if constexpr (GROUP_SIZE == 16u) {
            uint32_t dst_off = (sub >= 2u) ? TILE_BYTES : 0u;
            uint32_t grp_base = (sub & 1u) ? 4u : 0u;
            for (uint32_t wi = 0u; wi < 2u; ++wi) {
                uint32_t src_t = l_do + (wi << TILE_SHIFT);
                for (uint32_t k = 0u; k < 2u; ++k) {
                    uint32_t dst_c = grp_base + (wi << 1) + k;
                    if (dst_c == sub) {
                        copy_u32_dsc(src_t, exch_base + dst_off, TILE_U32);
                        l1_fence_dsc_w(exch_base + dst_off + TILE_BYTES - 4u);
                    } else {
                        noc_async_write_one_packet(src_t, core_noc_dsc(core_xy[dst_c], exch_base + dst_off), TILE_BYTES);
                    }
                }
            }
            noc_async_write_barrier();
            for (uint32_t k = 0u; k < 4u; ++k) {
                uint32_t dst_c = grp_base + k;
                noc_semaphore_inc(core_noc_dsc(core_xy[dst_c], dyn_sem_addr), 1u);
            }
            noc_async_atomic_barrier();
        } else {
            uint32_t grp_base = (sub & 1u) ? 4u : 0u;
            uint32_t dst_off = (sub >= 2u) ? TILE_BYTES : 0u;
            for (uint32_t k = 0u; k < 4u; ++k) {
                uint32_t dst_c = grp_base + k;
                if (dst_c == sub) {
                    copy_u32_dsc(l_do, exch_base + dst_off, TILE_U32);
                    l1_fence_dsc_w(exch_base + dst_off + TILE_BYTES - 4u);
                } else {
                    noc_async_write_one_packet(l_do, core_noc_dsc(core_xy[dst_c], exch_base + dst_off), TILE_BYTES);
                }
            }
            noc_async_write_barrier();
            for (uint32_t k = 0u; k < 4u; ++k) {
                uint32_t dst_c = grp_base + k;
                noc_semaphore_inc(core_noc_dsc(core_xy[dst_c], dyn_sem_addr), 1u);
            }
            noc_async_atomic_barrier();
        }
    } else {
        noc_async_writes_flushed();
    }
    cb_pop_front(cb_dyn_out, OUT_W);

    noc_semaphore_wait(dyn_sem_ptr, 2u);
    noc_semaphore_set(dyn_sem_ptr, 0u);
    l1_fence_dsc_w(dyn_sem_addr);
    invalidate_l1_cache();

    cb_reserve_back(cb_pre_h1, 8u);
    cb_reserve_back(cb_pre_d0, 8u);
    cb_reserve_back(cb_pre_d1, 8u);
    uint32_t l_ph1 = get_write_ptr(cb_pre_h1);
    uint32_t l_pd0 = get_write_ptr(cb_pre_d0);
    uint32_t l_pd1 = get_write_ptr(cb_pre_d1);

    const uint16_t* dc0 = reinterpret_cast<const uint16_t*>(exch_base);
    const uint16_t* dc1 = reinterpret_cast<const uint16_t*>(exch_base + TILE_BYTES);
    for (uint32_t ti = 0u; ti < 8u; ++ti) {
        uint32_t td = td0 + ti;
        uint32_t c_lo = (GROUP_SIZE == 16u) ? (((sub & 1u) << 4) + (ti << 1)) : (td & 31u);
        uint32_t c_hi = (GROUP_SIZE == 16u) ? (c_lo + 1u) : c_lo;
        uint32_t t_h0 = my_slot_addr + (ti << TILE_SHIFT);
        uint32_t t_h1 = l_ph1 + (ti << TILE_SHIFT);
        uint32_t t_d0 = l_pd0 + (ti << TILE_SHIFT);
        uint32_t t_d1 = l_pd1 + (ti << TILE_SHIFT);
        for (uint32_t r = 0u; r < TALL; ++r) {
            if (r >= k_len) {
                zero_tile_row_dsc_w<TALL>(t_h1, r);
                zero_tile_row_dsc_w<TALL>(t_d0, r);
                zero_tile_row_dsc_w<TALL>(t_d1, r);
            } else {
                bool is_seq_start = (r == 0u) ||
                    ((PAIR_MODE == 1u || PAIR_MODE == 2u) && ((r & 1u) == 0u)) ||
                    (PAIR_MODE == 3u && ((r & 3u) == 0u));
                if (is_seq_start) {
                    zero_tile_row_dsc_w<TALL>(t_h1, r);
                } else {
                    copy_tile_row_dsc_w<TALL>(t_h0, r - 1u, t_h1, r);
                }
                uint32_t off_lo = tile_elem_off_dsc_w<TALL>(r, c_lo);
                uint32_t off_hi = tile_elem_off_dsc_w<TALL>(r, c_hi);
                bcast_tile_row_dsc_w<TALL>(t_d0, r, dc0[off_lo], dc0[off_hi]);
                bcast_tile_row_dsc_w<TALL>(t_d1, r, dc1[off_lo], dc1[off_hi]);
            }
        }
    }
    l1_fence_dsc_w(l_ph1 + 8u * TILE_BYTES - 4u);
    l1_fence_dsc_w(l_pd0 + 8u * TILE_BYTES - 4u);
    l1_fence_dsc_w(l_pd1 + 8u * TILE_BYTES - 4u);
    cb_push_back(cb_pre_h1, 8u);
    cb_push_back(cb_pre_d0, 8u);
    cb_push_back(cb_pre_d1, 8u);

    cb_wait_front(cb_conv_out, 8u);
    invalidate_l1_cache();
    uint32_t l_co = get_read_ptr(cb_conv_out);
    for (uint32_t half = 0u; half < 2u; ++half) {
        for (uint32_t ti = 0u; ti < 4u; ++ti) {
            uint32_t idx = (half << 2) + ti;
            expand_bf16_tall_to_32_prezero_dsc<TALL>(l_co + (idx << TILE_SHIFT), scr_base + (ti << 11));
            noc_async_write_page(td0 + idx, s_out, scr_base + (ti << 11));
        }
        noc_async_writes_flushed();
    }
    noc_async_write_barrier();
    cb_pop_front(cb_conv_out, 8u);
}

}

void kernel_main() {
    constexpr uint32_t write_x_out = get_compile_time_arg_val(0);
    constexpr uint32_t has_conv_pre = get_compile_time_arg_val(1);
    constexpr uint32_t conv_proj_l1 = get_compile_time_arg_val(2);
    constexpr uint32_t group_size = get_compile_time_arg_val(3);
    constexpr uint32_t tall = get_compile_time_arg_val(4);
    constexpr uint32_t pair_mode = get_compile_time_arg_val(5);
    run_writer_ds_conv_norm<write_x_out, has_conv_pre, conv_proj_l1, group_size, tall, pair_mode>();
}
