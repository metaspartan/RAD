#include <cstdint>
#include "api/dataflow/dataflow_api.h"
#include "../bh_qwen4_layout.hpp"

static FORCE_INLINE void bh_mcast_ring_write(uint32_t src, uint64_t dst, uint32_t bytes, uint32_t dests) {
    ncrisc_noc_fast_write_any_len<noc_mode>(
        noc_index, write_cmd_buf, src, dst, bytes,
        NOC_MULTICAST_WRITE_VC, true, false, dests, false
    );
}

static FORCE_INLINE void bh_mcast_ring_flag(uint32_t src, uint64_t dst, uint32_t dests) {
    ncrisc_noc_fast_write_any_len<noc_mode>(
        noc_index, write_reg_cmd_buf, src, dst, 4u,
        NOC_MULTICAST_WRITE_VC, true, false, dests, false
    );
}

void kernel_main() {
    constexpr uint32_t moe_16u = get_compile_time_arg_val(0);
    uint32_t bank_id = get_arg_val<uint32_t>(0);
    uint32_t sub_idx = get_arg_val<uint32_t>(1);
    uint32_t n_sub = get_arg_val<uint32_t>(2);
    uint32_t my_x = get_arg_val<uint32_t>(3);
    uint32_t my_y = get_arg_val<uint32_t>(4);
    uint32_t m_x0 = get_arg_val<uint32_t>(5);
    uint32_t m_y0 = get_arg_val<uint32_t>(6);
    uint32_t m_x1 = get_arg_val<uint32_t>(7);
    uint32_t m_y1 = get_arg_val<uint32_t>(8);
    uint32_t m_nd = get_arg_val<uint32_t>(9);
    uint32_t w_gu_addr = get_arg_val<uint32_t>(11);
    uint32_t exp_gu_stride = get_arg_val<uint32_t>(12);
    uint32_t ex_sem_addr[8];
    volatile tt_l1_ptr uint32_t* ex_sem_ptr[8];
    for (uint32_t k = 0u; k < 8u; ++k) {
        ex_sem_addr[k] = get_semaphore(get_arg_val<uint32_t>(15u + k));
        ex_sem_ptr[k] = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(ex_sem_addr[k]);
    }

    constexpr tt::CBIndex cb_x = tt::CBIndex::c_0;
    constexpr tt::CBIndex cb_own_x = tt::CBIndex::c_1;
    constexpr tt::CBIndex cb_route = tt::CBIndex::c_3;
    constexpr tt::CBIndex cb_w1 = tt::CBIndex::c_9;

    cb_wait_front(cb_route, 1u);
    invalidate_l1_cache();
    const BhRouteMeta* route = reinterpret_cast<const BhRouteMeta*>(get_read_ptr(cb_route));
    uint32_t n_groups = route->n_exp_groups;
    if (n_groups > BH_MAX_EXP_GROUPS) {
        n_groups = BH_MAX_EXP_GROUPS;
    }

    uint16_t job_exp[192];
    uint32_t my_n_groups = 0u;
    uint32_t p_total = 0u;
    uint32_t vjob = 0u;
    for (uint32_t gi = 0u; gi < n_groups; ++gi) {
        const BhExpGroup& eg = route->exp_groups[gi];
        for (uint32_t off = 0u; off < eg.b_cnt; off += 8u) {
            uint32_t cc = (off + 8u <= eg.b_cnt) ? 8u : (eg.b_cnt - off);
            if ((vjob % n_sub) == sub_idx) {
                if (my_n_groups < 192u) {
                    job_exp[my_n_groups] = eg.exp;
                    p_total += cc;
                }
                ++my_n_groups;
            }
            ++vjob;
        }
    }
    uint32_t lim_g = (my_n_groups <= 192u) ? my_n_groups : 192u;
    cb_pop_front(cb_route, 1u);

    if (p_total == 0u && lim_g == 0u) {
        return;
    }

    constexpr uint32_t half_b_tiles = 128u;
    constexpr uint32_t half_b_bytes = half_b_tiles * 576u;
    const uint32_t w1_base = get_write_ptr(cb_w1);
    const uint32_t x_base = get_write_ptr(cb_x);
    const uint32_t own_base = get_write_ptr(cb_own_x);
    const uint32_t piece_bytes = 8u * 1088u;
    const uint32_t full_x_bytes = 64u * 1088u;
    const uint32_t my_flag_addr = ex_sem_addr[bank_id];
    volatile tt_l1_ptr uint32_t* my_flag_ptr = ex_sem_ptr[bank_id];

    uint32_t w_ji = 0u;
    uint32_t w_asked = 0u;
    uint32_t w_got = 0u;

    uint32_t x_sent = 0u;
    uint32_t x_got = 0u;
    uint32_t x_free = 0u;
    uint32_t told = 0u;
    uint32_t over = 0u;

    auto more = [&](uint32_t shift, uint32_t n) -> bool {
        uint32_t nm = n & 1023u;
        for (uint32_t k = 0u; k < 8u; ++k) {
            if (((*ex_sem_ptr[k] >> shift) & 1023u) == nm) {
                return false;
            }
        }
        return true;
    };

    auto send_data_and_flag = [&](uint32_t src, uint32_t dst, uint32_t bytes) {
        if (bytes != 0u) {
            noc_async_write_one_packet(src, get_noc_addr(my_x, my_y, dst), bytes);
            bh_mcast_ring_write(src, get_noc_multicast_addr(m_x0, m_y0, m_x1, m_y1, dst), bytes, m_nd);
        }
        noc_async_write_barrier();
        *my_flag_ptr = (x_sent & 1023u) | ((x_free & 1023u) << 10);
        { const uint32_t f = *my_flag_ptr; asm volatile("addi zero, %0, 0" :: "r"(f) : "memory"); }
        bh_mcast_ring_flag(my_flag_addr, get_noc_multicast_addr(m_x0, m_y0, m_x1, m_y1, my_flag_addr), m_nd);
        told = x_free;
    };

    while (!(w_ji == lim_g && w_got == w_asked && over == p_total && x_free == p_total && told == p_total)) {
        invalidate_l1_cache();

        bool rd_rdy = noc_cmd_buf_ready(noc_index, read_cmd_buf);
        if (rd_rdy && w_got < w_asked && ncrisc_noc_read_with_transaction_id_flushed(noc_index, 1u + (w_got & 1u))) {
            cb_push_back(cb_w1, half_b_tiles);
            ++w_got;
        }
        if (rd_rdy && w_ji < lim_g && (w_asked - w_got) < 2u) {
            uint32_t w_ahead = (w_asked - w_got) + 1u;
            if (cb_pages_reservable_at_back(cb_w1, w_ahead * half_b_tiles)) {
                uint32_t sl = w_asked & 1u;
                noc_async_read_set_trid(1u + sl);
                if constexpr (moe_16u != 0u) {
                    uint32_t u1 = (bank_id << 1) + 1u;
                    uint32_t gu_base = w_gu_addr + job_exp[w_ji] * exp_gu_stride + u1 * 9216u;
                    uint32_t dst_base = w1_base + sl * half_b_bytes;
                    for (uint32_t pg = 0u; pg < 16u; ++pg) {
                        uint32_t b = (u1 + pg) & 7u;
                        uint32_t off = (pg >> 3) * 4608u;
                        noc_async_read_one_packet(get_noc_addr_from_bank_id<true>(b, gu_base + off), dst_base + pg * 4608u, 4608u);
                    }
                } else {
                    noc_async_read(
                        get_noc_addr_from_bank_id<true>(bank_id, w_gu_addr + job_exp[w_ji] * exp_gu_stride + half_b_bytes),
                        w1_base + sl * half_b_bytes,
                        half_b_bytes
                    );
                }
                ++w_ji;
                ++w_asked;
                rd_rdy = false;
            }
        }

        if (x_got < p_total && more(0u, x_got) && cb_pages_reservable_at_back(cb_x, 64u)) {
            cb_push_back(cb_x, 64u);
            ++x_got;
        }
        if (x_free < x_got && cb_pages_reservable_at_back(cb_x, (2u - (x_got - x_free - 1u)) * 64u)) {
            cb_pop_front(cb_own_x, 8u);
            ++x_free;
        }
        if (over < x_free && more(10u, over)) {
            ++over;
        }
        if (x_sent < p_total && x_sent < over + 2u && cb_pages_available_at_front(cb_own_x, (x_sent - x_free + 1u) * 8u)) {
            uint32_t sl = x_sent & 1u;
            uint32_t src = own_base + sl * piece_bytes;
            uint32_t dst = x_base + sl * full_x_bytes + bank_id * piece_bytes;
            ++x_sent;
            send_data_and_flag(src, dst, piece_bytes);
        } else if (told != x_free) {
            send_data_and_flag(0u, 0u, 0u);
        }
    }

    noc_async_read_barrier();
    noc_async_read_set_trid(0u);
    noc_async_write_barrier();
    for (uint32_t k = 0u; k < 8u; ++k) {
        *ex_sem_ptr[k] = 0u;
    }
    { const uint32_t f = *ex_sem_ptr[7]; asm volatile("addi zero, %0, 0" :: "r"(f) : "memory"); }
    noc_async_atomic_barrier();
}
