#include <cstdint>
#include "api/dataflow/dataflow_api.h"

namespace {

FORCE_INLINE void mpf_fence_r(uint32_t addr) {
    const uint32_t v = *reinterpret_cast<const volatile uint32_t*>(addr);
    asm volatile("addi zero, %0, 0" :: "r"(v) : "memory");
}

FORCE_INLINE void mpf_mcast_write(uint32_t src, uint64_t dst, uint32_t bytes, uint32_t dests) {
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

FORCE_INLINE void mpf_mcast_flag(uint32_t src, uint64_t dst, uint32_t dests) {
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

struct MpfTaken {
    uint32_t cb;
    uint32_t tiles;
    uint32_t times;
    uint16_t seen;

    MpfTaken(uint32_t cb_idx, uint32_t step_tiles)
        : cb(cb_idx),
          tiles(step_tiles),
          times(0u),
          seen(static_cast<uint16_t>(*get_cb_tiles_acked_ptr(cb_idx))) {}

    FORCE_INLINE uint32_t now() {
        const uint16_t cur = static_cast<uint16_t>(*get_cb_tiles_acked_ptr(cb));
        while (static_cast<uint16_t>(cur - seen) >= tiles) {
            seen = static_cast<uint16_t>(seen + tiles);
            ++times;
        }
        return times;
    }
};

}

void kernel_main() {
    constexpr uint32_t ACT_MODE = get_compile_time_arg_val(0);
    constexpr uint32_t M_STEP = get_compile_time_arg_val(1);
    constexpr uint32_t A_MCAST = get_compile_time_arg_val(2);
    constexpr uint32_t A_SLOTS = get_compile_time_arg_val(3);
    constexpr uint32_t A_TILE_BYTES = get_compile_time_arg_val(4);
    constexpr uint32_t N_GROUPS = get_compile_time_arg_val(5);
    (void)ACT_MODE;

    const uint32_t a_addr = get_common_arg_val<uint32_t>(0);
    const uint32_t mt_pk = get_common_arg_val<uint32_t>(1);
    const uint32_t mt_total = mt_pk & 0xFFFFu;
    const uint32_t m_split = mt_pk >> 16;
    const uint32_t kt = get_common_arg_val<uint32_t>(2);
    const uint32_t sub_w = get_common_arg_val<uint32_t>(3);
    const uint32_t block_k = get_common_arg_val<uint32_t>(4);
    const uint32_t geom_pk = get_common_arg_val<uint32_t>(5);
    const uint32_t origin_x = geom_pk & 0xFFu;
    const uint32_t origin_y = (geom_pk >> 8) & 0xFFu;
    const uint32_t rect_w = (geom_pk >> 16) & 0xFFu;
    const uint32_t half_h = geom_pk >> 24;
    const uint32_t lx = get_absolute_logical_x();
    const uint32_t ly = get_absolute_logical_y();
    const uint32_t grp_id = (N_GROUPS > 1u && (ly - origin_y) >= half_h) ? 1u : 0u;
    const uint32_t rel_x = lx - origin_x;
    const uint32_t rel_y = (ly - origin_y) - grp_id * half_h;
    const uint32_t core_idx = rel_y * rect_w + rel_x;
    const uint32_t global_max_blks = get_common_arg_val<uint32_t>(6);
    const uint32_t m_start = (N_GROUPS > 1u && grp_id != 0u) ? m_split : 0u;
    const uint32_t m_cnt = (N_GROUPS > 1u) ? ((grp_id == 0u) ? m_split : (mt_total - m_split)) : mt_total;
    constexpr uint32_t TABLE_OFF = (A_MCAST != 0u) ? 14u : 7u;

    const uint32_t pk = get_common_arg_val<uint32_t>(TABLE_OFF + core_idx);
    const uint32_t n_tiles = (pk >> 3) & 0x3FFu;

    if (kt == 0u || m_cnt == 0u || global_max_blks == 0u) {
        return;
    }
    if constexpr (A_MCAST == 0u) {
        if (n_tiles == 0u) {
            return;
        }
    }

    constexpr tt::CBIndex cb_in0 = tt::CBIndex::c_0;
    const uint32_t my_ni_blks = (n_tiles + sub_w - 1u) / sub_w;
    const uint32_t a_slot_tiles = M_STEP * block_k;
    const uint32_t a_slot_bytes = a_slot_tiles * A_TILE_BYTES;
    const uint32_t a_base = get_write_ptr(cb_in0);
    const uint32_t m_iters = (m_cnt + M_STEP - 1u) / M_STEP;
    const uint32_t k_iters = (kt + block_k - 1u) / block_k;
    const uint32_t steps_per_blk = m_iters * k_iters;
    const uint32_t total_steps = global_max_blks * steps_per_blk;
    const uint32_t my_active_steps = my_ni_blks * steps_per_blk;

    uint64_t door[8];
    if (A_MCAST == 0u || core_idx == 0u) {
        for (uint32_t b = 0u; b < 8u; ++b) {
            door[b] = get_noc_addr_from_bank_id<true>(b, a_addr);
        }
    }

    auto issue_read_a = [&](uint32_t step_id, uint32_t trid) {
        const uint32_t in_blk = step_id % steps_per_blk;
        const uint32_t m_idx = in_blk / k_iters;
        const uint32_t k_idx = in_blk % k_iters;
        const uint32_t m0 = m_idx * M_STEP;
        const uint32_t k0 = k_idx * block_k;
        const uint32_t cur_m = (m0 + M_STEP <= m_cnt) ? M_STEP : (m_cnt - m0);
        const uint32_t cur_k = (k0 + block_k <= kt) ? block_k : (kt - k0);
        const uint32_t l_a = a_base + (step_id & (A_SLOTS - 1u)) * a_slot_bytes;
        if (trid != 0u) {
            noc_async_read_set_trid(trid);
        }
        for (uint32_t b = 0u; b < 8u; ++b) {
            const uint64_t bank_noc = door[b];
            for (uint32_t rm = 0u; rm < cur_m; ++rm) {
                const uint32_t page = (m_start + m0 + rm) * kt + k0;
                const uint32_t lack = (b - page) & 7u;
                uint32_t tile_idx = (page + lack) >> 3;
                uint32_t dst_l1 = l_a + (rm * cur_k + lack) * A_TILE_BYTES;
                for (uint32_t ki = lack; ki < cur_k; ki += 8u, ++tile_idx, dst_l1 += 8u * A_TILE_BYTES) {
                    noc_async_read_one_packet(bank_noc + tile_idx * A_TILE_BYTES, dst_l1, A_TILE_BYTES);
                }
            }
        }
    };

    if constexpr (A_MCAST == 0u) {
        for (uint32_t step_idx = 0u; step_idx < my_active_steps; ++step_idx) {
            cb_reserve_back(cb_in0, a_slot_tiles);
            issue_read_a(step_idx, 0u);
            noc_async_read_barrier();
            cb_push_back(cb_in0, a_slot_tiles);
        }
        return;
    }

    const uint32_t sem_pk0 = get_common_arg_val<uint32_t>(7);
    const uint32_t sem_pk1 = get_common_arg_val<uint32_t>(8);
    const uint32_t recv_sem_addr = get_semaphore(sem_pk0 & 0xFFu);
    const uint32_t there_addr = get_semaphore((sem_pk0 >> 8) & 0xFFu);
    uint32_t free_sem_addr[4];
    free_sem_addr[0] = get_semaphore(sem_pk1 & 0xFFu);
    free_sem_addr[1] = get_semaphore((sem_pk1 >> 8) & 0xFFu);
    free_sem_addr[2] = get_semaphore((sem_pk1 >> 16) & 0xFFu);
    free_sem_addr[3] = get_semaphore((sem_pk1 >> 24) & 0xFFu);

    const uint32_t n_dests_total = get_common_arg_val<uint32_t>(9);
    const uint32_t nd_pk = get_common_arg_val<uint32_t>(10);
    const uint32_t r_right_nd = nd_pk & 0xFFFFu;
    const uint32_t r_bot_nd = nd_pk >> 16;
    const uint32_t s_xy = get_common_arg_val<uint32_t>(11);
    const uint32_t r_right_xy = get_common_arg_val<uint32_t>(12);
    const uint32_t r_bot_xy = get_common_arg_val<uint32_t>(13);

    if (core_idx != 0u) {
        const uint32_t sx = s_xy & 0xFFu;
        const uint32_t sy = (s_xy >> 8) & 0xFFu;
        uint64_t sender_free_noc[4];
        for (uint32_t s = 0u; s < 4u; ++s) {
            sender_free_noc[s] = get_noc_addr(sx, sy, free_sem_addr[s]);
        }
        volatile tt_l1_ptr uint32_t* recv_sem_ptr = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(recv_sem_addr);
        MpfTaken taken(cb_in0, a_slot_tiles);
        uint32_t came = 0u;
        uint32_t acked = 0u;
        while (acked < total_steps) {
            invalidate_l1_cache();
            const uint32_t target = *recv_sem_ptr;
            while (came < target) {
                if (came < my_active_steps) {
                    cb_reserve_back(cb_in0, a_slot_tiles);
                    cb_push_back(cb_in0, a_slot_tiles);
                }
                ++came;
            }
            const uint32_t active_done = (my_active_steps > 0u) ? taken.now() : 0u;
            const uint32_t can_ack = (active_done < my_active_steps) ? active_done : came;
            while (acked < can_ack) {
                noc_semaphore_inc(sender_free_noc[acked & (A_SLOTS - 1u)], 1u);
                ++acked;
            }
        }
        noc_async_atomic_barrier();
        return;
    }

    volatile tt_l1_ptr uint32_t* there_ptr = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(there_addr);
    volatile tt_l1_ptr uint32_t* free_sem_ptr[4];
    for (uint32_t s = 0u; s < 4u; ++s) {
        free_sem_ptr[s] = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(free_sem_addr[s]);
    }

    auto send_rect_data = [&](uint32_t l_src, uint32_t bytes, uint32_t r_xy, uint32_t nd) {
        if (nd == 0u || bytes == 0u) return;
        const uint32_t rx0 = r_xy & 0xFFu;
        const uint32_t ry0 = (r_xy >> 8) & 0xFFu;
        const uint32_t rx1 = (r_xy >> 16) & 0xFFu;
        const uint32_t ry1 = r_xy >> 24;
        for (uint32_t off = 0u; off < bytes; off += 8192u) {
            uint32_t chk = bytes - off;
            if (chk > 8192u) chk = 8192u;
            if (nd == 1u) {
                noc_async_write_one_packet(l_src + off, get_noc_addr(rx0, ry0, l_src + off), chk);
            } else {
                mpf_mcast_write(
                    l_src + off,
                    get_noc_multicast_addr(rx0, ry0, rx1, ry1, l_src + off),
                    chk,
                    nd
                );
            }
        }
    };

    auto send_rect_flag = [&](uint32_t r_xy, uint32_t nd) {
        if (nd == 0u) return;
        const uint32_t rx0 = r_xy & 0xFFu;
        const uint32_t ry0 = (r_xy >> 8) & 0xFFu;
        const uint32_t rx1 = (r_xy >> 16) & 0xFFu;
        const uint32_t ry1 = r_xy >> 24;
        if (nd == 1u) {
            noc_async_write_one_packet(there_addr, get_noc_addr(rx0, ry0, recv_sem_addr), 4u);
        } else {
            mpf_mcast_flag(
                there_addr,
                get_noc_multicast_addr(rx0, ry0, rx1, ry1, recv_sem_addr),
                nd
            );
        }
    };

    MpfTaken local_taken(cb_in0, a_slot_tiles);
    auto can_read = [&](uint32_t st) -> bool {
        if (st >= total_steps) return false;
        const uint32_t s = st & (A_SLOTS - 1u);
        const uint32_t need_rx = (st / A_SLOTS) * n_dests_total;
        if (n_dests_total > 0u && static_cast<int32_t>(*free_sem_ptr[s] - need_rx) < 0) {
            return false;
        }
        if (st >= A_SLOTS && (st - A_SLOTS) < my_active_steps) {
            if (local_taken.now() < (st - A_SLOTS + 1u)) {
                return false;
            }
        }
        return true;
    };

    uint32_t asked = 0u;
    uint32_t sent = 0u;
    while (sent < total_steps) {
        invalidate_l1_cache();
        if ((asked - sent) < 2u && noc_cmd_buf_ready(noc_index, read_cmd_buf) && can_read(asked)) {
            issue_read_a(asked, 1u + (asked % 12u));
            ++asked;
        }
        if (sent < asked && noc_cmd_buf_ready(noc_index, read_cmd_buf) &&
            ncrisc_noc_read_with_transaction_id_flushed(noc_index, 1u + (sent % 12u))) {
            if ((asked - sent) < 2u && can_read(asked)) {
                issue_read_a(asked, 1u + (asked % 12u));
                ++asked;
            }
            const uint32_t in_blk = sent % steps_per_blk;
            const uint32_t m_idx = in_blk / k_iters;
            const uint32_t k_idx = in_blk % k_iters;
            const uint32_t m0 = m_idx * M_STEP;
            const uint32_t k0 = k_idx * block_k;
            const uint32_t cur_m = (m0 + M_STEP <= m_cnt) ? M_STEP : (m_cnt - m0);
            const uint32_t cur_k = (k0 + block_k <= kt) ? block_k : (kt - k0);
            const uint32_t l_a = a_base + (sent & (A_SLOTS - 1u)) * a_slot_bytes;
            const uint32_t send_bytes = cur_m * cur_k * A_TILE_BYTES;
            if (n_dests_total > 0u) {
                send_rect_data(l_a, send_bytes, r_right_xy, r_right_nd);
                send_rect_data(l_a, send_bytes, r_bot_xy, r_bot_nd);
                noc_async_write_barrier();
                *there_ptr = sent + 1u;
                mpf_fence_r(there_addr);
                send_rect_flag(r_right_xy, r_right_nd);
                send_rect_flag(r_bot_xy, r_bot_nd);
                noc_async_write_barrier();
            }
            if (sent < my_active_steps) {
                cb_reserve_back(cb_in0, a_slot_tiles);
                cb_push_back(cb_in0, a_slot_tiles);
            }
            ++sent;
        }
    }

    noc_async_read_barrier();
    while (!noc_cmd_buf_ready(noc_index, read_cmd_buf)) {}
    noc_async_read_set_trid(0u);

    if (n_dests_total > 0u) {
        for (uint32_t s = 0u; s < A_SLOTS; ++s) {
            const uint32_t uses = (s < total_steps) ? ((total_steps - 1u - s) / A_SLOTS + 1u) : 0u;
            const uint32_t need = uses * n_dests_total;
            while (true) {
                invalidate_l1_cache();
                if (static_cast<int32_t>(*free_sem_ptr[s] - need) >= 0) {
                    break;
                }
            }
        }
        noc_async_write_barrier();
        *there_ptr = 0u;
        mpf_fence_r(there_addr);
        send_rect_flag(r_right_xy, r_right_nd);
        send_rect_flag(r_bot_xy, r_bot_nd);
        noc_async_write_barrier();
        for (uint32_t s = 0u; s < A_SLOTS; ++s) {
            *free_sem_ptr[s] = 0u;
        }
        mpf_fence_r(free_sem_addr[A_SLOTS - 1u]);
    }
    noc_async_atomic_barrier();
}
