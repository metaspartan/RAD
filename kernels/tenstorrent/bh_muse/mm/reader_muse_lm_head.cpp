#include <cstdint>
#include "api/dataflow/dataflow_api.h"

namespace {

FORCE_INLINE void mlm_fence_r(uint32_t addr) {
    const uint32_t v = *reinterpret_cast<const volatile uint32_t*>(addr);
    asm volatile("addi zero, %0, 0" :: "r"(v) : "memory");
}

FORCE_INLINE void mlm_mcast_write(uint32_t src, uint64_t dst, uint32_t bytes, uint32_t dests) {
    ncrisc_noc_fast_write_any_len<noc_mode>(
        noc_index,
        write_cmd_buf,
        src,
        dst,
        bytes,
        NOC_MULTICAST_WRITE_VC,
        true,
        false,
        dests,
        false
    );
}

FORCE_INLINE void mlm_mcast_flag(uint32_t src, uint64_t dst, uint32_t dests) {
    ncrisc_noc_fast_write_any_len<noc_mode>(
        noc_index,
        write_reg_cmd_buf,
        src,
        dst,
        4u,
        NOC_MULTICAST_WRITE_VC,
        true,
        false,
        dests,
        false
    );
}

template <uint32_t TALL>
FORCE_INLINE void mlm_read_bf16_tall(uint64_t src_noc, uint32_t dst) {
    if constexpr (TALL == 32u) {
        noc_async_read_one_packet(src_noc, dst, 2048u);
    } else if constexpr (TALL == 16u) {
        noc_async_read_one_packet(src_noc, dst, 1024u);
    } else {
        noc_async_read_one_packet(src_noc, dst, 256u);
        noc_async_read_one_packet(src_noc + 512u, dst + 256u, 256u);
    }
}

FORCE_INLINE void mlm_dram_read(uint64_t src_noc, uint32_t dst, uint32_t bytes) {
    if (bytes <= 8192u) {
        noc_async_read_one_packet(src_noc, dst, bytes);
    } else {
        noc_async_read(src_noc, dst, bytes);
    }
}

template <uint32_t A_MCAST, uint32_t TALL, uint32_t TWO_STAGE>
static inline void run_reader_muse_lm_head() {
    static_assert(TALL == 8u || TALL == 16u || TALL == 32u);
    constexpr uint32_t X_SHIFT = (TALL == 32u) ? 11u : ((TALL == 16u) ? 10u : 9u);
    constexpr uint32_t BASE_OFF = (A_MCAST != 0u) ? 11u : 6u;
    constexpr uint32_t R_TABLE_OFF = BASE_OFF + ((TWO_STAGE != 0u) ? 2u : 0u);

    const uint32_t a_addr = get_common_arg_val<uint32_t>(0);
    const uint32_t b_addr = get_common_arg_val<uint32_t>(1);
    const uint32_t kt = get_common_arg_val<uint32_t>(2);
    const uint32_t sub_w = get_common_arg_val<uint32_t>(3);
    const uint32_t block_k = get_common_arg_val<uint32_t>(4);
    const uint32_t rect_pk = get_common_arg_val<uint32_t>(5);
    const uint32_t rect_w = rect_pk & 0xFFFFu;
    const uint32_t rect_total = rect_pk >> 16;
    const uint32_t b_lo_addr = (TWO_STAGE != 0u) ? get_common_arg_val<uint32_t>(BASE_OFF + 0u) : 0u;
    const uint32_t kt_hi = (TWO_STAGE != 0u) ? get_common_arg_val<uint32_t>(BASE_OFF + 1u) : kt;
    const uint32_t kt_lo = kt - kt_hi;

    const uint32_t lx = get_absolute_logical_x();
    const uint32_t ly = get_absolute_logical_y();
    const uint32_t core_idx = ly * rect_w + lx;
    const bool is_sender = (core_idx == 0u);

    const uint32_t pk = get_common_arg_val<uint32_t>(R_TABLE_OFF + core_idx);
    const uint32_t bank_id = pk & 0x7u;
    const uint32_t n_tiles = (pk >> 3) & 0xFFFu;
    const uint32_t local_t = (pk >> 15) & 0xFFFu;

    if (kt == 0u) {
        return;
    }

    if constexpr (A_MCAST == 0u) {
        if (n_tiles == 0u) {
            return;
        }
    } else {
        if (!is_sender && n_tiles == 0u) {
            const uint32_t sem_pk = get_common_arg_val<uint32_t>(6);
            const uint32_t sender_pk = get_common_arg_val<uint32_t>(7);
            const uint32_t sender_sem_addr = get_semaphore(sem_pk & 0xFFu);
            const uint32_t recv_sem_addr = get_semaphore((sem_pk >> 8) & 0xFFu);
            const uint32_t sender_x = sender_pk & 0xFFu;
            const uint32_t sender_y = (sender_pk >> 8) & 0xFFu;
            volatile tt_l1_ptr uint32_t* recv_sem_ptr = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(recv_sem_addr);
            noc_semaphore_set(recv_sem_ptr, 0u);
            mlm_fence_r(recv_sem_addr);
            noc_semaphore_inc(get_noc_addr(sender_x, sender_y, sender_sem_addr), 1u);
            noc_async_atomic_barrier();
            do {
                invalidate_l1_cache();
            } while (*recv_sem_ptr == 0u);
            noc_semaphore_set(recv_sem_ptr, 0u);
            mlm_fence_r(recv_sem_addr);
            return;
        }
    }

    constexpr tt::CBIndex cb_in0 = tt::CBIndex::c_0;
    constexpr tt::CBIndex cb_w0 = tt::CBIndex::c_1;
    constexpr tt::CBIndex cb_w0_lo = tt::CBIndex::c_3;

    const uint32_t b_tile_bytes = get_tile_size(cb_w0);
    const uint32_t b_lo_tbytes = (TWO_STAGE != 0u) ? 320u : b_tile_bytes;
    const uint32_t b_bank_off = local_t * kt_hi * b_tile_bytes;
    const uint32_t b_lo_bank_off = (TWO_STAGE != 0u) ? (local_t * kt_lo * b_lo_tbytes) : 0u;
    const uint32_t slot_tiles = block_k * sub_w;
    const uint32_t slot_bytes = slot_tiles * b_tile_bytes;
    const uint32_t slot_lo_bytes = slot_tiles * b_lo_tbytes;

    cb_reserve_back(cb_in0, kt);
    const uint32_t l1_a_base = get_write_ptr(cb_in0);
    const uint32_t a_bytes = kt << X_SHIFT;
    const uint32_t w_base = get_write_ptr(cb_w0);
    const uint32_t w_lo_base = (TWO_STAGE != 0u) ? get_write_ptr(cb_w0_lo) : 0u;
    const uint32_t k_step = block_k << 1;
    const uint64_t b_bank_base = get_noc_addr_from_bank_id<true>(bank_id, b_addr);
    const uint64_t b_lo_bank_base = (TWO_STAGE != 0u) ? get_noc_addr_from_bank_id<true>(bank_id, b_lo_addr) : 0u;

    uint32_t started = 0u;
    uint32_t handed = 0u;
    uint32_t slot_hi = 0u;
    uint32_t slot_lo = 0u;
    uint32_t inflight_hi = 0u;
    uint32_t inflight_lo = 0u;
    uint8_t q_is_lo[4] = {};
    uint32_t cur_ni = 0u;
    uint32_t cur_k0 = 0u;
    uint32_t blk_boff = b_bank_off;
    uint32_t blk_lo_boff = b_lo_bank_off;

    uint32_t recv_sem_addr = 0u;
    volatile tt_l1_ptr uint32_t* recv_sem_ptr = nullptr;
    bool a_pushed = false;

    auto poll_a = [&]() {
        if constexpr (A_MCAST != 0u) {
            if (!a_pushed) {
                invalidate_l1_cache();
                if (*recv_sem_ptr != 0u) {
                    noc_semaphore_set(recv_sem_ptr, 0u);
                    mlm_fence_r(recv_sem_addr);
                    cb_push_back(cb_in0, kt);
                    a_pushed = true;
                }
            }
        }
    };

    auto try_hand = [&]() {
        if (handed < started && noc_cmd_buf_ready(noc_index, read_cmd_buf) &&
            ncrisc_noc_read_with_transaction_id_flushed(noc_index, 1u + (handed % 12u))) {
            if constexpr (TWO_STAGE != 0u) {
                if (q_is_lo[handed & 3u] != 0u) {
                    cb_push_back(cb_w0_lo, slot_tiles);
                    --inflight_lo;
                } else {
                    cb_push_back(cb_w0, slot_tiles);
                    --inflight_hi;
                }
            } else {
                cb_push_back(cb_w0, slot_tiles);
                --inflight_hi;
            }
            ++handed;
        }
    };

    auto issue_one_w0 = [&]() {
        uint32_t cur_w = (cur_ni + sub_w <= n_tiles) ? sub_w : (n_tiles - cur_ni);
        bool is_lo = (TWO_STAGE != 0u) && (cur_k0 >= kt_hi);
        uint32_t cur_k = (cur_k0 + block_k <= kt) ? block_k : (kt - cur_k0);
        if constexpr (TWO_STAGE != 0u) {
            if (!is_lo && cur_k0 + cur_k > kt_hi) {
                cur_k = kt_hi - cur_k0;
            }
        }
        while (!noc_cmd_buf_ready(noc_index, read_cmd_buf)) {
            poll_a();
        }
        noc_async_read_set_trid(1u + (started % 12u));
        if constexpr (TWO_STAGE != 0u) {
            if (is_lo) {
                uint32_t row_bytes = cur_w * b_lo_tbytes;
                uint32_t dst = w_lo_base + slot_lo * slot_lo_bytes;
                uint64_t b_noc = b_lo_bank_base + blk_lo_boff + (cur_k0 - kt_hi) * row_bytes;
                mlm_dram_read(b_noc, dst, cur_k * row_bytes);
                slot_lo ^= 1u;
                q_is_lo[started & 3u] = 1u;
                ++inflight_lo;
            } else {
                uint32_t row_bytes = cur_w * b_tile_bytes;
                uint32_t dst = w_base + slot_hi * slot_bytes;
                uint64_t b_noc = b_bank_base + blk_boff + cur_k0 * row_bytes;
                mlm_dram_read(b_noc, dst, cur_k * row_bytes);
                slot_hi ^= 1u;
                q_is_lo[started & 3u] = 0u;
                ++inflight_hi;
            }
        } else {
            uint32_t row_bytes = cur_w * b_tile_bytes;
            uint32_t dst = w_base + slot_hi * slot_bytes;
            uint64_t b_noc = b_bank_base + blk_boff + cur_k0 * row_bytes;
            mlm_dram_read(b_noc, dst, cur_k * row_bytes);
            slot_hi ^= 1u;
            ++inflight_hi;
        }
        ++started;
        cur_k0 += k_step;
        if (cur_k0 >= kt) {
            cur_k0 = 0u;
            blk_boff += kt_hi * cur_w * b_tile_bytes;
            if constexpr (TWO_STAGE != 0u) {
                blk_lo_boff += kt_lo * cur_w * b_lo_tbytes;
            }
            cur_ni += sub_w;
        }
    };

    auto read_a_from_dram = [&]() {
        uint64_t a_door[8];
        for (uint32_t b = 0u; b < 8u; ++b) {
            a_door[b] = get_noc_addr_from_bank_id<true>(b, a_addr);
        }
        if constexpr (TWO_STAGE != 0u) {
            const uint32_t perm_off = R_TABLE_OFF + rect_total;
            for (uint32_t ki = 0u; ki < kt; ++ki) {
                uint32_t pw = get_common_arg_val<uint32_t>(perm_off + (ki >> 2));
                uint32_t src_ki = (pw >> ((ki & 3u) << 3)) & 0xFFu;
                mlm_read_bf16_tall<TALL>(a_door[src_ki & 7u] + ((src_ki >> 3) << 11), l1_a_base + (ki << X_SHIFT));
            }
        } else if constexpr (A_MCAST == 0u) {
            const uint32_t rot = (core_idx * 7u) % kt;
            for (uint32_t i = 0u; i < kt; ++i) {
                uint32_t ki = i + rot;
                if (ki >= kt) {
                    ki -= kt;
                }
                mlm_read_bf16_tall<TALL>(a_door[ki & 7u] + ((ki >> 3) << 11), l1_a_base + (ki << X_SHIFT));
            }
        } else {
            for (uint32_t b = 0u; b < 8u; ++b) {
                const uint64_t bn = a_door[b];
                uint32_t off_b = 0u;
                for (uint32_t ki = b; ki < kt; ki += 8u, off_b += 2048u) {
                    mlm_read_bf16_tall<TALL>(bn + off_b, l1_a_base + (ki << X_SHIFT));
                }
            }
        }
        noc_async_read_barrier();
    };

    if constexpr (A_MCAST == 0u) {
        read_a_from_dram();
        cb_push_back(cb_in0, kt);
        a_pushed = true;
    } else {
        const uint32_t sem_pk = get_common_arg_val<uint32_t>(6);
        const uint32_t sender_pk = get_common_arg_val<uint32_t>(7);
        const uint32_t sender_sem_addr = get_semaphore(sem_pk & 0xFFu);
        recv_sem_addr = get_semaphore((sem_pk >> 8) & 0xFFu);

        if (is_sender) {
            const uint32_t valid_sem_addr = get_semaphore((sem_pk >> 16) & 0xFFu);
            const uint32_t n_dests_total = sender_pk >> 16;
            const uint32_t r0_xy = get_common_arg_val<uint32_t>(8);
            const uint32_t r1_xy = get_common_arg_val<uint32_t>(9);
            const uint32_t r_nd_pk = get_common_arg_val<uint32_t>(10);
            const uint32_t r0_nd = r_nd_pk & 0xFFFFu;
            const uint32_t r1_nd = r_nd_pk >> 16;
            volatile tt_l1_ptr uint32_t* sender_sem_ptr = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(sender_sem_addr);

            read_a_from_dram();

            auto send_rect_data = [&](uint32_t r_xy, uint32_t nd) {
                if (nd == 0u) {
                    return;
                }
                const uint32_t rx0 = r_xy & 0xFFu;
                const uint32_t ry0 = (r_xy >> 8) & 0xFFu;
                const uint32_t rx1 = (r_xy >> 16) & 0xFFu;
                const uint32_t ry1 = r_xy >> 24;
                for (uint32_t off = 0u; off < a_bytes; off += 8192u) {
                    uint32_t chk = a_bytes - off;
                    if (chk > 8192u) chk = 8192u;
                    if (nd == 1u) {
                        noc_async_write_one_packet(l1_a_base + off, get_noc_addr(rx0, ry0, l1_a_base + off), chk);
                    } else {
                        mlm_mcast_write(
                            l1_a_base + off,
                            get_noc_multicast_addr(rx0, ry0, rx1, ry1, l1_a_base + off),
                            chk,
                            nd);
                    }
                }
            };
            auto send_rect_flag = [&](uint32_t r_xy, uint32_t nd) {
                if (nd == 0u) {
                    return;
                }
                const uint32_t rx0 = r_xy & 0xFFu;
                const uint32_t ry0 = (r_xy >> 8) & 0xFFu;
                const uint32_t rx1 = (r_xy >> 16) & 0xFFu;
                const uint32_t ry1 = r_xy >> 24;
                if (nd == 1u) {
                    noc_semaphore_inc(get_noc_addr(rx0, ry0, recv_sem_addr), 1u);
                } else {
                    mlm_mcast_flag(
                        valid_sem_addr,
                        get_noc_multicast_addr(rx0, ry0, rx1, ry1, recv_sem_addr),
                        nd);
                }
            };

            if (n_dests_total > 0u) {
                noc_semaphore_wait(sender_sem_ptr, n_dests_total);
                noc_semaphore_set(sender_sem_ptr, 0u);
                mlm_fence_r(sender_sem_addr);
                send_rect_data(r0_xy, r0_nd);
                send_rect_data(r1_xy, r1_nd);
                noc_async_write_barrier();
                send_rect_flag(r0_xy, r0_nd);
                send_rect_flag(r1_xy, r1_nd);
            }
            if (n_tiles > 0u) {
                cb_push_back(cb_in0, kt);
            }
            a_pushed = true;
        } else {
            const uint32_t sender_x = sender_pk & 0xFFu;
            const uint32_t sender_y = (sender_pk >> 8) & 0xFFu;
            recv_sem_ptr = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(recv_sem_addr);
            noc_semaphore_set(recv_sem_ptr, 0u);
            mlm_fence_r(recv_sem_addr);
            noc_semaphore_inc(get_noc_addr(sender_x, sender_y, sender_sem_addr), 1u);
            noc_async_atomic_barrier();
        }
    }

    while (cur_ni < n_tiles) {
        const bool next_is_lo = (TWO_STAGE != 0u) && (cur_k0 >= kt_hi);
        const tt::CBIndex next_cb = next_is_lo ? cb_w0_lo : cb_w0;
        while ((started - handed) >= 2u ||
               !cb_pages_reservable_at_back(next_cb, ((next_is_lo ? inflight_lo : inflight_hi) + 1u) * slot_tiles)) {
            poll_a();
            try_hand();
        }
        poll_a();
        issue_one_w0();
    }

    while (handed < started || !a_pushed) {
        poll_a();
        try_hand();
    }
    noc_async_read_barrier();
    while (!noc_cmd_buf_ready(noc_index, read_cmd_buf)) {
    }
    noc_async_read_set_trid(0u);
    noc_async_write_barrier();
    noc_async_atomic_barrier();
}

}

void kernel_main() {
    constexpr uint32_t a_mcast = get_compile_time_arg_val(0);
    constexpr uint32_t tall = get_compile_time_arg_val(1);
    constexpr uint32_t two_stage = get_compile_time_arg_val(2);
    run_reader_muse_lm_head<a_mcast, tall, two_stage>();
}
