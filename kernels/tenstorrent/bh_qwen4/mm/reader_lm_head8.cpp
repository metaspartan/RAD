#include <cstdint>
#include "api/dataflow/dataflow_api.h"

namespace {

FORCE_INLINE void l1_fence_lm_r(uint32_t addr) {
    const uint32_t v = *reinterpret_cast<const volatile uint32_t*>(addr);
    asm volatile("addi zero, %0, 0" :: "r"(v) : "memory");
}

FORCE_INLINE void bh_lm_mcast_write(uint32_t src, uint64_t dst, uint32_t bytes, uint32_t dests) {
    ncrisc_noc_fast_write_any_len<noc_mode>(
        noc_index, write_cmd_buf, src, dst, bytes,
        NOC_MULTICAST_WRITE_VC, true, false, dests, false
    );
}

FORCE_INLINE void bh_lm_mcast_flag(uint32_t src, uint64_t dst, uint32_t dests) {
    ncrisc_noc_fast_write_any_len<noc_mode>(
        noc_index, write_reg_cmd_buf, src, dst, 4u,
        NOC_MULTICAST_WRITE_VC, true, false, dests, false
    );
}

template <uint32_t TALL>
FORCE_INLINE void read_bf16_32_to_tall_lm(uint64_t src_noc, uint32_t dst) {
    if constexpr (TALL == 32u) {
        noc_async_read_one_packet(src_noc, dst, 2048u);
    } else if constexpr (TALL == 16u) {
        noc_async_read_one_packet(src_noc, dst, 1024u);
    } else {
        noc_async_read_one_packet(src_noc, dst, 256u);
        noc_async_read_one_packet(src_noc + 512u, dst + 256u, 256u);
    }
}

template <uint32_t A_MCAST, uint32_t TALL, uint32_t SPLIT_MODE>
static inline void run_reader_lm_head8() {
    static_assert(TALL == 8u || TALL == 16u || TALL == 32u);
    constexpr uint32_t X_SHIFT = (TALL == 32u) ? 11u : ((TALL == 16u) ? 10u : 9u);
    constexpr uint32_t LO_OFF = (SPLIT_MODE != 0u) ? 1u : 0u;
    constexpr uint32_t R_TABLE_OFF = ((A_MCAST != 0u) ? 11u : 6u) + LO_OFF;

    const uint32_t a_addr = get_common_arg_val<uint32_t>(0);
    const uint32_t b_addr = get_common_arg_val<uint32_t>(1);
    const uint32_t b_lo_addr = (SPLIT_MODE != 0u) ? get_common_arg_val<uint32_t>(2) : 0u;
    const uint32_t kt = get_common_arg_val<uint32_t>(2u + LO_OFF);
    const uint32_t sub_w = get_common_arg_val<uint32_t>(3u + LO_OFF);
    const uint32_t block_k = get_common_arg_val<uint32_t>(4u + LO_OFF);
    const uint32_t rect_w = get_common_arg_val<uint32_t>(5u + LO_OFF);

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
            const uint32_t sem_pk = get_common_arg_val<uint32_t>(6u + LO_OFF);
            const uint32_t sender_pk = get_common_arg_val<uint32_t>(7u + LO_OFF);
            const uint32_t sender_sem_addr = get_semaphore(sem_pk & 0xFFu);
            const uint32_t recv_sem_addr = get_semaphore((sem_pk >> 8) & 0xFFu);
            const uint32_t sender_x = sender_pk & 0xFFu;
            const uint32_t sender_y = (sender_pk >> 8) & 0xFFu;
            volatile tt_l1_ptr uint32_t* recv_sem_ptr = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(recv_sem_addr);
            noc_semaphore_set(recv_sem_ptr, 0u);
            l1_fence_lm_r(recv_sem_addr);
            noc_semaphore_inc(get_noc_addr(sender_x, sender_y, sender_sem_addr), 1u);
            noc_async_atomic_barrier();
            do {
                invalidate_l1_cache();
            } while (*recv_sem_ptr == 0u);
            noc_semaphore_set(recv_sem_ptr, 0u);
            l1_fence_lm_r(recv_sem_addr);
            return;
        }
    }

    constexpr auto a_args = TensorAccessorArgs<3u>();
    const auto a_acc = TensorAccessor(a_args, a_addr, 2048u);

    constexpr tt::CBIndex cb_in0 = tt::CBIndex::c_0;
    constexpr tt::CBIndex cb_w0 = tt::CBIndex::c_1;
    constexpr tt::CBIndex cb_w0_lo = tt::CBIndex::c_3;

    const uint32_t b_tile_bytes = get_tile_size(cb_w0);
    const uint32_t b_lo_tile_bytes = (SPLIT_MODE != 0u) ? get_tile_size(cb_w0_lo) : b_tile_bytes;
    const uint32_t kt_hi = (SPLIT_MODE != 0u) ? 16u : kt;
    const uint32_t kt_lo = (SPLIT_MODE != 0u && kt > 16u) ? (kt - 16u) : 0u;
    const uint32_t b_bank_off = (SPLIT_MODE == 2u) ? 0u : (local_t * kt_hi * b_tile_bytes);
    const uint32_t b_lo_bank_off = (SPLIT_MODE == 2u) ? 0u : (local_t * kt_lo * b_lo_tile_bytes);
    const uint32_t slot_tiles = block_k * sub_w;
    const uint32_t slot_bytes = slot_tiles * b_tile_bytes;
    const uint32_t slot_lo_bytes = slot_tiles * b_lo_tile_bytes;

    cb_reserve_back(cb_in0, kt);
    const uint32_t l1_a_base = get_write_ptr(cb_in0);
    const uint32_t a_bytes = kt << X_SHIFT;
    const uint32_t w_base = get_write_ptr(cb_w0);
    const uint32_t w_lo_base = (SPLIT_MODE != 0u) ? get_write_ptr(cb_w0_lo) : 0u;
    const uint32_t k_step = block_k << 1;

    uint32_t pre_ni = 0u;
    uint32_t pre_k0 = 0u;
    uint32_t pre_blk_boff = b_bank_off;
    uint32_t pre_blk_lo_off = b_lo_bank_off;
    uint32_t started = 0u;
    uint32_t handed = 0u;
    uint32_t slot = 0u;
    uint32_t slot_lo = 0u;
    uint8_t inflight_lo[4] = {};

    auto issue_w_read = [&](uint32_t cur_w, uint32_t k0, uint32_t cur_k, uint32_t hi_off, uint32_t lo_off) {
        const bool is_lo = (SPLIT_MODE != 0u && k0 >= 16u);
        uint32_t tb = is_lo ? b_lo_tile_bytes : b_tile_bytes;
        uint32_t row_bytes = cur_w * tb;
        uint32_t dst = is_lo ? (w_lo_base + slot_lo * slot_lo_bytes) : (w_base + slot * slot_bytes);
        uint32_t bytes = cur_k * row_bytes;
        uint32_t src_off = is_lo ? (b_lo_addr + lo_off + (k0 - 16u) * row_bytes) : (b_addr + hi_off + k0 * row_bytes);
        uint64_t b_noc = (SPLIT_MODE == 2u) ? get_noc_addr(src_off) : get_noc_addr_from_bank_id<true>(bank_id, src_off);
        while (!noc_cmd_buf_ready(noc_index, read_cmd_buf)) {
        }
        noc_async_read_set_trid(1u + (started & 1u));
        noc_async_read(b_noc, dst, bytes);
        inflight_lo[started & 3u] = is_lo ? 1u : 0u;
        if (is_lo) {
            slot_lo ^= 1u;
        } else {
            slot ^= 1u;
        }
        ++started;
    };

    auto push_handed = [&]() {
        if (SPLIT_MODE != 0u && inflight_lo[handed & 3u] != 0u) {
            cb_push_back(cb_w0_lo, slot_tiles);
        } else {
            cb_push_back(cb_w0, slot_tiles);
        }
        ++handed;
    };

    while (started < 2u && pre_ni < n_tiles) {
        uint32_t cur_w = (pre_ni + sub_w <= n_tiles) ? sub_w : (n_tiles - pre_ni);
        uint32_t cur_k = (pre_k0 + block_k <= kt) ? block_k : (kt - pre_k0);
        issue_w_read(cur_w, pre_k0, cur_k, pre_blk_boff, pre_blk_lo_off);
        if (pre_k0 + k_step < kt) {
            pre_k0 += k_step;
        } else {
            pre_blk_boff += kt_hi * cur_w * b_tile_bytes;
            pre_blk_lo_off += kt_lo * cur_w * b_lo_tile_bytes;
            pre_ni += sub_w;
            pre_k0 = 0u;
        }
    }

    if constexpr (A_MCAST == 0u) {
        while (!noc_cmd_buf_ready(noc_index, read_cmd_buf)) {
        }
        noc_async_read_set_trid(3u);
        const uint32_t rot = (core_idx * 7u) % kt;
        for (uint32_t i = 0u; i < kt; ++i) {
            uint32_t ki = i + rot;
            if (ki >= kt) {
                ki -= kt;
            }
            read_bf16_32_to_tall_lm<TALL>(a_acc.get_noc_addr(ki), l1_a_base + (ki << X_SHIFT));
        }
        while (!noc_cmd_buf_ready(noc_index, read_cmd_buf) ||
               !ncrisc_noc_read_with_transaction_id_flushed(noc_index, 3u)) {
        }
        cb_push_back(cb_in0, kt);
    } else {
        const uint32_t sem_pk = get_common_arg_val<uint32_t>(6u + LO_OFF);
        const uint32_t sender_pk = get_common_arg_val<uint32_t>(7u + LO_OFF);
        const uint32_t sender_sem_addr = get_semaphore(sem_pk & 0xFFu);
        const uint32_t recv_sem_addr = get_semaphore((sem_pk >> 8) & 0xFFu);

        if (is_sender) {
            const uint32_t valid_sem_addr = get_semaphore((sem_pk >> 16) & 0xFFu);
            const uint32_t n_dests_total = sender_pk >> 16;
            const uint32_t r0_xy = get_common_arg_val<uint32_t>(8u + LO_OFF);
            const uint32_t r1_xy = get_common_arg_val<uint32_t>(9u + LO_OFF);
            const uint32_t r_nd_pk = get_common_arg_val<uint32_t>(10u + LO_OFF);
            const uint32_t r0_nd = r_nd_pk & 0xFFFFu;
            const uint32_t r1_nd = r_nd_pk >> 16;
            volatile tt_l1_ptr uint32_t* sender_sem_ptr = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(sender_sem_addr);

            while (!noc_cmd_buf_ready(noc_index, read_cmd_buf)) {
            }
            noc_async_read_set_trid(3u);
            for (uint32_t ki = 0u; ki < kt; ++ki) {
                read_bf16_32_to_tall_lm<TALL>(a_acc.get_noc_addr(ki), l1_a_base + (ki << X_SHIFT));
            }
            while (!noc_cmd_buf_ready(noc_index, read_cmd_buf) ||
                   !ncrisc_noc_read_with_transaction_id_flushed(noc_index, 3u)) {
            }

            noc_semaphore_wait(sender_sem_ptr, n_dests_total);
            noc_semaphore_set(sender_sem_ptr, 0u);
            l1_fence_lm_r(sender_sem_addr);

            auto send_rect_data = [&](uint32_t r_xy, uint32_t nd) {
                if (nd == 0u) {
                    return;
                }
                const uint32_t rx0 = r_xy & 0xFFu;
                const uint32_t ry0 = (r_xy >> 8) & 0xFFu;
                const uint32_t rx1 = (r_xy >> 16) & 0xFFu;
                const uint32_t ry1 = r_xy >> 24;
                uint32_t off = 0u;
                while (off < a_bytes) {
                    uint32_t chk = a_bytes - off;
                    if (chk > 8192u) {
                        chk = 8192u;
                    }
                    if (nd == 1u) {
                        noc_async_write_one_packet(l1_a_base + off, get_noc_addr(rx0, ry0, l1_a_base + off), chk);
                    } else {
                        bh_lm_mcast_write(l1_a_base + off, get_noc_multicast_addr(rx0, ry0, rx1, ry1, l1_a_base + off), chk, nd);
                    }
                    off += chk;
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
                    bh_lm_mcast_flag(valid_sem_addr, get_noc_multicast_addr(rx0, ry0, rx1, ry1, recv_sem_addr), nd);
                }
            };

            send_rect_data(r0_xy, r0_nd);
            send_rect_data(r1_xy, r1_nd);
            noc_async_write_barrier();
            send_rect_flag(r0_xy, r0_nd);
            send_rect_flag(r1_xy, r1_nd);
            cb_push_back(cb_in0, kt);
        } else {
            const uint32_t sender_x = sender_pk & 0xFFu;
            const uint32_t sender_y = (sender_pk >> 8) & 0xFFu;
            volatile tt_l1_ptr uint32_t* recv_sem_ptr = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(recv_sem_addr);
            noc_semaphore_set(recv_sem_ptr, 0u);
            l1_fence_lm_r(recv_sem_addr);
            noc_semaphore_inc(get_noc_addr(sender_x, sender_y, sender_sem_addr), 1u);
            do {
                invalidate_l1_cache();
            } while (*recv_sem_ptr == 0u);
            noc_semaphore_set(recv_sem_ptr, 0u);
            l1_fence_lm_r(recv_sem_addr);
            cb_push_back(cb_in0, kt);
        }
    }

    uint32_t blk_boff = pre_blk_boff;
    uint32_t blk_lo_off = pre_blk_lo_off;

    for (uint32_t ni = pre_ni; ni < n_tiles; ni += sub_w) {
        uint32_t cur_w = (ni + sub_w <= n_tiles) ? sub_w : (n_tiles - ni);
        uint32_t k_init = (ni == pre_ni) ? pre_k0 : 0u;
        for (uint32_t k0 = k_init; k0 < kt; k0 += k_step) {
            uint32_t cur_k = (k0 + block_k <= kt) ? block_k : (kt - k0);
            tt::CBIndex target_cb = (SPLIT_MODE != 0u && k0 >= 16u) ? cb_w0_lo : cb_w0;
            while ((started - handed) >= 2u ||
                   !cb_pages_reservable_at_back(target_cb, (started - handed + 1u) * slot_tiles)) {
                if (handed < started && noc_cmd_buf_ready(noc_index, read_cmd_buf) &&
                    ncrisc_noc_read_with_transaction_id_flushed(noc_index, 1u + (handed & 1u))) {
                    push_handed();
                }
            }
            issue_w_read(cur_w, k0, cur_k, blk_boff, blk_lo_off);
        }
        blk_boff += kt_hi * cur_w * b_tile_bytes;
        blk_lo_off += kt_lo * cur_w * b_lo_tile_bytes;
    }

    while (handed < started) {
        if (noc_cmd_buf_ready(noc_index, read_cmd_buf) &&
            ncrisc_noc_read_with_transaction_id_flushed(noc_index, 1u + (handed & 1u))) {
            push_handed();
        }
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
    constexpr uint32_t split_mode = get_compile_time_arg_val(2);
    run_reader_lm_head8<a_mcast, tall, split_mode>();
}
