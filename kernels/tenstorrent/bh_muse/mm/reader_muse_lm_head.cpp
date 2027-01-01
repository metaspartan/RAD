#include <cstdint>
#include "api/dataflow/dataflow_api.h"

namespace {

FORCE_INLINE void mlm_fence_r(uint32_t addr) {
    const uint32_t v = *reinterpret_cast<const volatile uint32_t*>(addr);
    asm volatile("addi zero, %0, 0" :: "r"(v) : "memory");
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

template <uint32_t A_MCAST, uint32_t TALL>
static inline void run_reader_muse_lm_head() {
    static_assert(TALL == 8u || TALL == 16u || TALL == 32u);
    constexpr uint32_t X_SHIFT = (TALL == 32u) ? 11u : ((TALL == 16u) ? 10u : 9u);
    constexpr uint32_t R_TABLE_OFF = (A_MCAST != 0u) ? 11u : 6u;

    const uint32_t a_addr = get_common_arg_val<uint32_t>(0);
    const uint32_t b_addr = get_common_arg_val<uint32_t>(1);
    const uint32_t kt = get_common_arg_val<uint32_t>(2);
    const uint32_t sub_w = get_common_arg_val<uint32_t>(3);
    const uint32_t block_k = get_common_arg_val<uint32_t>(4);
    const uint32_t rect_w = get_common_arg_val<uint32_t>(5);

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

    constexpr auto a_args = TensorAccessorArgs<2u>();
    const auto a_acc = TensorAccessor(a_args, a_addr, 2048u);

    constexpr tt::CBIndex cb_in0 = tt::CBIndex::c_0;
    constexpr tt::CBIndex cb_w0 = tt::CBIndex::c_1;

    const uint32_t b_tile_bytes = get_tile_size(cb_w0);
    const uint32_t b_bank_off = local_t * kt * b_tile_bytes;
    const uint32_t slot_tiles = block_k * sub_w;
    const uint32_t slot_bytes = slot_tiles * b_tile_bytes;

    cb_reserve_back(cb_in0, kt);
    const uint32_t l1_a_base = get_write_ptr(cb_in0);
    const uint32_t a_bytes = kt << X_SHIFT;
    const uint32_t w_base = get_write_ptr(cb_w0);
    const uint32_t k_step = block_k << 1;

    uint32_t started = 0u;
    uint32_t handed = 0u;
    uint32_t slot = 0u;
    uint32_t cur_ni = 0u;
    uint32_t cur_k0 = 0u;
    uint32_t blk_boff = b_bank_off;

    auto issue_one_w0 = [&]() {
        uint32_t cur_w = (cur_ni + sub_w <= n_tiles) ? sub_w : (n_tiles - cur_ni);
        uint32_t row_bytes = cur_w * b_tile_bytes;
        uint32_t cur_k = (cur_k0 + block_k <= kt) ? block_k : (kt - cur_k0);
        while (!noc_cmd_buf_ready(noc_index, read_cmd_buf)) {
        }
        uint32_t dst = w_base + slot * slot_bytes;
        uint32_t bytes = cur_k * row_bytes;
        uint64_t b_noc = get_noc_addr_from_bank_id<true>(bank_id, b_addr + blk_boff + cur_k0 * row_bytes);
        noc_async_read_set_trid(1u + (started % 12u));
        noc_async_read(b_noc, dst, bytes);
        slot ^= 1u;
        ++started;
        cur_k0 += k_step;
        if (cur_k0 >= kt) {
            cur_k0 = 0u;
            blk_boff += kt * row_bytes;
            cur_ni += sub_w;
        }
    };

    if constexpr (A_MCAST == 0u) {
        const uint32_t rot = (core_idx * 7u) % kt;
        for (uint32_t i = 0u; i < kt; ++i) {
            uint32_t ki = i + rot;
            if (ki >= kt) {
                ki -= kt;
            }
            mlm_read_bf16_tall<TALL>(a_acc.get_noc_addr(ki), l1_a_base + (ki << X_SHIFT));
        }
        noc_async_read_barrier();
        cb_push_back(cb_in0, kt);
    } else {
        const uint32_t sem_pk = get_common_arg_val<uint32_t>(6);
        const uint32_t sender_pk = get_common_arg_val<uint32_t>(7);
        const uint32_t sender_sem_addr = get_semaphore(sem_pk & 0xFFu);
        const uint32_t recv_sem_addr = get_semaphore((sem_pk >> 8) & 0xFFu);

        if (is_sender) {
            const uint32_t valid_sem_addr = get_semaphore((sem_pk >> 16) & 0xFFu);
            const uint32_t n_dests_total = sender_pk >> 16;
            const uint32_t r0_xy = get_common_arg_val<uint32_t>(8);
            const uint32_t r1_xy = get_common_arg_val<uint32_t>(9);
            const uint32_t r_nd_pk = get_common_arg_val<uint32_t>(10);
            const uint32_t r0_nd = r_nd_pk & 0xFFFFu;
            const uint32_t r1_nd = r_nd_pk >> 16;
            volatile tt_l1_ptr uint32_t* sender_sem_ptr = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(sender_sem_addr);

            for (uint32_t ki = 0u; ki < kt; ++ki) {
                mlm_read_bf16_tall<TALL>(a_acc.get_noc_addr(ki), l1_a_base + (ki << X_SHIFT));
            }
            noc_async_read_barrier();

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
                        noc_async_write_multicast(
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
                    noc_semaphore_set_multicast(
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
                noc_async_write_barrier();
                noc_async_atomic_barrier();
            }
            if (n_tiles > 0u) {
                cb_push_back(cb_in0, kt);
            }
        } else {
            const uint32_t sender_x = sender_pk & 0xFFu;
            const uint32_t sender_y = (sender_pk >> 8) & 0xFFu;
            volatile tt_l1_ptr uint32_t* recv_sem_ptr = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(recv_sem_addr);
            noc_semaphore_set(recv_sem_ptr, 0u);
            mlm_fence_r(recv_sem_addr);
            noc_semaphore_inc(get_noc_addr(sender_x, sender_y, sender_sem_addr), 1u);
            noc_async_atomic_barrier();
            while (started < 2u && cur_ni < n_tiles) {
                issue_one_w0();
            }
            noc_semaphore_wait(recv_sem_ptr, 1u);
            noc_semaphore_set(recv_sem_ptr, 0u);
            mlm_fence_r(recv_sem_addr);
            cb_push_back(cb_in0, kt);
        }
    }

    while (cur_ni < n_tiles) {
        while ((started - handed) >= 2u ||
               !cb_pages_reservable_at_back(cb_w0, (started - handed + 1u) * slot_tiles)) {
            if (handed < started && noc_cmd_buf_ready(noc_index, read_cmd_buf) &&
                ncrisc_noc_read_with_transaction_id_flushed(noc_index, 1u + (handed % 12u))) {
                cb_push_back(cb_w0, slot_tiles);
                ++handed;
            }
        }
        issue_one_w0();
    }

    while (handed < started) {
        if (noc_cmd_buf_ready(noc_index, read_cmd_buf) &&
            ncrisc_noc_read_with_transaction_id_flushed(noc_index, 1u + (handed % 12u))) {
            cb_push_back(cb_w0, slot_tiles);
            ++handed;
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
    run_reader_muse_lm_head<a_mcast, tall>();
}
