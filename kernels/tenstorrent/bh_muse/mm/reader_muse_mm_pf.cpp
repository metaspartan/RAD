#include <cstdint>
#include "api/dataflow/dataflow_api.h"

namespace {

FORCE_INLINE void mpf_fence_r(uint32_t addr) {
    const uint32_t v = *reinterpret_cast<const volatile uint32_t*>(addr);
    asm volatile("addi zero, %0, 0" :: "r"(v) : "memory");
}

}

void kernel_main() {
    constexpr uint32_t ACT_MODE = get_compile_time_arg_val(0);
    constexpr uint32_t M_STEP = get_compile_time_arg_val(1);
    constexpr uint32_t A_MCAST = get_compile_time_arg_val(2);
    constexpr uint32_t A_SLOTS = get_compile_time_arg_val(3);
    constexpr auto a_args = TensorAccessorArgs<4u>();
    (void)ACT_MODE;

    const uint32_t a_addr = get_common_arg_val<uint32_t>(0);
    const uint32_t mt = get_common_arg_val<uint32_t>(1);
    const uint32_t kt = get_common_arg_val<uint32_t>(2);
    const uint32_t sub_w = get_common_arg_val<uint32_t>(3);
    const uint32_t block_k = get_common_arg_val<uint32_t>(4);
    const uint32_t geom_pk = get_common_arg_val<uint32_t>(5);
    const uint32_t origin_x = geom_pk & 0xFFu;
    const uint32_t origin_y = (geom_pk >> 8) & 0xFFu;
    const uint32_t rect_w = (geom_pk >> 16) & 0xFFu;
    const uint32_t lx = get_absolute_logical_x();
    const uint32_t ly = get_absolute_logical_y();
    const uint32_t rel_x = lx - origin_x;
    const uint32_t rel_y = ly - origin_y;
    const uint32_t core_idx = rel_y * rect_w + rel_x;
    const uint32_t global_max_blks = get_common_arg_val<uint32_t>(6);
    constexpr uint32_t N_SENDERS = (A_MCAST == 0u) ? 1u : ((A_SLOTS >= 4u) ? 4u : 2u);
    constexpr uint32_t TABLE_OFF = (A_MCAST != 0u) ? 24u : 7u;

    const uint32_t pk = get_common_arg_val<uint32_t>(TABLE_OFF + core_idx);
    const uint32_t n_tiles = (pk >> 3) & 0x3FFu;

    if (kt == 0u || mt == 0u || global_max_blks == 0u) {
        return;
    }
    if constexpr (A_MCAST == 0u) {
        if (n_tiles == 0u) {
            return;
        }
    }

    const auto a_acc = TensorAccessor(a_args, a_addr, 2048u);

    constexpr tt::CBIndex cb_in0 = tt::CBIndex::c_0;
    const uint32_t my_ni_blks = (n_tiles + sub_w - 1u) / sub_w;
    const uint32_t a_slot_tiles = M_STEP * block_k;
    const uint32_t a_slot_bytes = a_slot_tiles << 11;
    const uint32_t a_base = get_write_ptr(cb_in0);
    const uint32_t m_iters = (mt + M_STEP - 1u) / M_STEP;
    const uint32_t k_iters = (kt + block_k - 1u) / block_k;
    const uint32_t steps_per_blk = m_iters * k_iters;
    const uint32_t total_steps = global_max_blks * steps_per_blk;

    uint32_t sender_sem_addr = 0u;
    uint32_t recv_sem_addr = 0u;
    uint32_t valid_sem_addr = 0u;
    uint32_t n_dests_total = 0u;
    uint32_t eff_senders = 1u;
    uint32_t s_xy[4] = {};
    uint32_t r_bot_xy = 0u, r_bot_nd = 0u;
    uint32_t r_left_xy[4] = {}, r_left_nd[4] = {};
    uint32_t r_right_xy[4] = {}, r_right_nd[4] = {};
    volatile tt_l1_ptr uint32_t* sender_sem_ptr = nullptr;
    volatile tt_l1_ptr uint32_t* recv_sem_ptr = nullptr;

    if constexpr (A_MCAST != 0u) {
        uint32_t sem_pk = get_common_arg_val<uint32_t>(7);
        sender_sem_addr = get_semaphore(sem_pk & 0xFFu);
        recv_sem_addr = get_semaphore((sem_pk >> 8) & 0xFFu);
        valid_sem_addr = get_semaphore((sem_pk >> 16) & 0xFFu);
        uint32_t meta_pk = get_common_arg_val<uint32_t>(8);
        n_dests_total = meta_pk & 0xFFFFu;
        eff_senders = meta_pk >> 16;
        if (eff_senders == 0u) eff_senders = 1u;
        if (eff_senders > N_SENDERS) eff_senders = N_SENDERS;
        r_bot_xy = get_common_arg_val<uint32_t>(9);
        r_bot_nd = get_common_arg_val<uint32_t>(10);
        uint32_t s_xy01 = get_common_arg_val<uint32_t>(11);
        uint32_t s_xy23 = get_common_arg_val<uint32_t>(12);
        s_xy[0] = s_xy01 & 0xFFFFu;
        s_xy[1] = s_xy01 >> 16;
        s_xy[2] = s_xy23 & 0xFFFFu;
        s_xy[3] = s_xy23 >> 16;
        for (uint32_t s = 0u; s < 4u; ++s) {
            r_left_xy[s] = get_common_arg_val<uint32_t>(13u + s);
            r_right_xy[s] = get_common_arg_val<uint32_t>(17u + s);
        }
        uint32_t nd01 = get_common_arg_val<uint32_t>(21);
        uint32_t nd23 = get_common_arg_val<uint32_t>(22);
        uint32_t ndr01 = get_common_arg_val<uint32_t>(23);
        r_left_nd[0] = nd01 & 0xFFu;
        r_left_nd[1] = (nd01 >> 8) & 0xFFu;
        r_left_nd[2] = (nd01 >> 16) & 0xFFu;
        r_left_nd[3] = nd01 >> 24;
        r_right_nd[0] = nd23 & 0xFFu;
        r_right_nd[1] = (nd23 >> 8) & 0xFFu;
        r_right_nd[2] = (nd23 >> 16) & 0xFFu;
        r_right_nd[3] = nd23 >> 24;
        (void)ndr01;
        sender_sem_ptr = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(sender_sem_addr);
        recv_sem_ptr = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(recv_sem_addr);
        noc_semaphore_set(recv_sem_ptr, 0u);
        mpf_fence_r(recv_sem_addr);
    }

    auto send_rect_data = [&](uint32_t l_src, uint32_t bytes, uint32_t r_xy, uint32_t nd) {
        if (nd == 0u || bytes == 0u) return;
        uint32_t rx0 = r_xy & 0xFFu;
        uint32_t ry0 = (r_xy >> 8) & 0xFFu;
        uint32_t rx1 = (r_xy >> 16) & 0xFFu;
        uint32_t ry1 = r_xy >> 24;
        for (uint32_t off = 0u; off < bytes; off += 8192u) {
            uint32_t chk = bytes - off;
            if (chk > 8192u) chk = 8192u;
            if (nd == 1u) {
                noc_async_write_one_packet(l_src + off, get_noc_addr(rx0, ry0, l_src + off), chk);
            } else {
                noc_async_write_multicast(
                    l_src + off,
                    get_noc_multicast_addr(rx0, ry0, rx1, ry1, l_src + off),
                    chk,
                    nd);
            }
        }
    };
    auto send_rect_flag = [&](uint32_t r_xy, uint32_t nd) {
        if (nd == 0u) return;
        uint32_t rx0 = r_xy & 0xFFu;
        uint32_t ry0 = (r_xy >> 8) & 0xFFu;
        uint32_t rx1 = (r_xy >> 16) & 0xFFu;
        uint32_t ry1 = r_xy >> 24;
        if (nd == 1u) {
            noc_semaphore_inc(get_noc_addr(rx0, ry0, recv_sem_addr), 1u);
        } else {
            noc_semaphore_set_multicast(
                valid_sem_addr,
                get_noc_multicast_addr(rx0, ry0, rx1, ry1, recv_sem_addr),
                nd);
        }
    };

    auto issue_read_a = [&](uint32_t step_id) {
        uint32_t in_blk = step_id % steps_per_blk;
        uint32_t m_idx = in_blk / k_iters;
        uint32_t k_idx = in_blk % k_iters;
        uint32_t m0 = m_idx * M_STEP;
        uint32_t k0 = k_idx * block_k;
        uint32_t cur_m = (m0 + M_STEP <= mt) ? M_STEP : (mt - m0);
        uint32_t cur_k = (k0 + block_k <= kt) ? block_k : (kt - k0);
        uint32_t l_a = a_base + (step_id & (A_SLOTS - 1u)) * a_slot_bytes;
        for (uint32_t rm = 0u; rm < cur_m; ++rm) {
            uint32_t a_row = (m0 + rm) * kt + k0;
            for (uint32_t ki = 0u; ki < cur_k; ++ki) {
                noc_async_read_page(a_row + ki, a_acc, l_a + ((rm * cur_k + ki) << 11));
            }
        }
    };

    uint32_t prefetched_step = 0xFFFFFFFFu;
    bool drained_idle = (my_ni_blks == 0u);
    const uint32_t my_active_steps = my_ni_blks * steps_per_blk;
    const bool is_any_sender = (A_MCAST != 0u && core_idx < eff_senders);

    auto maybe_prefetch_next = [&](uint32_t cur_step) {
        if (!is_any_sender || eff_senders <= 1u) return;
        uint32_t cur_s = cur_step % eff_senders;
        if (cur_s == core_idx) return;
        uint32_t dist = (core_idx + eff_senders - cur_s) % eff_senders;
        uint32_t next_s = cur_step + dist;
        if (next_s >= total_steps || prefetched_step == next_s) return;
        if (!drained_idle && !cb_pages_reservable_at_back(cb_in0, (dist + 1u) * a_slot_tiles)) {
            return;
        }
        issue_read_a(next_s);
        prefetched_step = next_s;
    };

    for (uint32_t step_idx = 0u; step_idx < total_steps; ++step_idx) {
        const bool active_blk = (step_idx < my_active_steps);
        if (!active_blk && !drained_idle) {
            cb_reserve_back(cb_in0, A_SLOTS * a_slot_tiles);
            drained_idle = true;
        }
        uint32_t in_blk = step_idx % steps_per_blk;
        uint32_t m_idx = in_blk / k_iters;
        uint32_t k_idx = in_blk % k_iters;
        uint32_t m0 = m_idx * M_STEP;
        uint32_t k0 = k_idx * block_k;
        uint32_t cur_m = (m0 + M_STEP <= mt) ? M_STEP : (mt - m0);
        uint32_t cur_k = (k0 + block_k <= kt) ? block_k : (kt - k0);
        uint32_t a_slot = step_idx & (A_SLOTS - 1u);
        uint32_t l_a = a_base + a_slot * a_slot_bytes;
        uint32_t send_bytes = (cur_m * cur_k) << 11;

        if constexpr (A_MCAST == 0u) {
            cb_reserve_back(cb_in0, a_slot_tiles);
            issue_read_a(step_idx);
            noc_async_read_barrier();
            cb_push_back(cb_in0, a_slot_tiles);
        } else {
            const uint32_t cur_sender = step_idx % eff_senders;
            if (core_idx == cur_sender) {
                if (active_blk) {
                    cb_reserve_back(cb_in0, a_slot_tiles);
                }
                if (prefetched_step != step_idx) {
                    issue_read_a(step_idx);
                }
                noc_async_read_barrier();
                prefetched_step = 0xFFFFFFFFu;
                if (n_dests_total > 0u) {
                    noc_semaphore_wait(sender_sem_ptr, n_dests_total);
                    noc_semaphore_set(sender_sem_ptr, 0u);
                    mpf_fence_r(sender_sem_addr);
                    send_rect_data(l_a, send_bytes, r_left_xy[cur_sender], r_left_nd[cur_sender]);
                    send_rect_data(l_a, send_bytes, r_right_xy[cur_sender], r_right_nd[cur_sender]);
                    send_rect_data(l_a, send_bytes, r_bot_xy, r_bot_nd);
                    noc_async_write_barrier();
                    send_rect_flag(r_left_xy[cur_sender], r_left_nd[cur_sender]);
                    send_rect_flag(r_right_xy[cur_sender], r_right_nd[cur_sender]);
                    send_rect_flag(r_bot_xy, r_bot_nd);
                    noc_async_write_barrier();
                    noc_async_atomic_barrier();
                }
                if (active_blk) {
                    cb_push_back(cb_in0, a_slot_tiles);
                }
            } else {
                if (active_blk) {
                    cb_reserve_back(cb_in0, a_slot_tiles);
                }
                uint32_t sx = s_xy[cur_sender] & 0xFFu;
                uint32_t sy = (s_xy[cur_sender] >> 8) & 0xFFu;
                noc_semaphore_inc(get_noc_addr(sx, sy, sender_sem_addr), 1u);
                noc_async_atomic_barrier();
                maybe_prefetch_next(step_idx);
                noc_semaphore_wait(recv_sem_ptr, 1u);
                noc_semaphore_set(recv_sem_ptr, 0u);
                mpf_fence_r(recv_sem_addr);
                if (active_blk) {
                    cb_push_back(cb_in0, a_slot_tiles);
                }
            }
        }
    }

    noc_async_read_barrier();
    noc_async_write_barrier();
    noc_async_atomic_barrier();
}
