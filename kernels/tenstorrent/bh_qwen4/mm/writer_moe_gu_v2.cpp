#include <cstdint>
#include "api/dataflow/dataflow_api.h"
#include "../bh_qwen4_layout.hpp"

static constexpr uint32_t V2_SH_EXP_ID = 256u;
static constexpr uint32_t V2_MAX_VJOBS = 448u;
static constexpr uint32_t V2_TAKEN_END = 0xFFFFFFFFu;

static inline uint32_t v2_pack_vjob(uint32_t exp, uint32_t b_start, uint32_t b_cnt) {
    return (exp & 0x1FFu) | ((b_start & 0x7FFu) << 9) | ((b_cnt & 0xFu) << 20);
}

static inline uint32_t v2_vjob_exp(uint32_t v) {
    return v & 0x1FFu;
}

static inline uint32_t v2_vjob_bcnt(uint32_t v) {
    return (v >> 20) & 0xFu;
}

static inline uint32_t v2_build_vjobs_desc(const BhRouteMeta* route, uint32_t mt, uint32_t has_sh, uint32_t* out_jobs) {
    uint32_t n_groups = route->n_exp_groups;
    if (n_groups > BH_MAX_EXP_GROUPS) {
        n_groups = BH_MAX_EXP_GROUPS;
    }
    uint32_t cnt_by_len[9] = {};
    for (uint32_t gi = 0u; gi < n_groups; ++gi) {
        uint32_t bc = route->exp_groups[gi].b_cnt;
        for (uint32_t off = 0u; off < bc; off += 8u) {
            uint32_t cc = (off + 8u <= bc) ? 8u : (bc - off);
            ++cnt_by_len[cc];
        }
    }
    if (has_sh != 0u) {
        for (uint32_t off = 0u; off < mt; off += 8u) {
            uint32_t cc = (off + 8u <= mt) ? 8u : (mt - off);
            ++cnt_by_len[cc];
        }
    }
    uint32_t pos_by_len[9] = {};
    uint32_t total = 0u;
    for (uint32_t len = 8u; len >= 1u; --len) {
        pos_by_len[len] = total;
        total += cnt_by_len[len];
    }
    if (total > V2_MAX_VJOBS) {
        total = V2_MAX_VJOBS;
    }
    if (has_sh != 0u) {
        for (uint32_t off = 0u; off < mt; off += 8u) {
            uint32_t cc = (off + 8u <= mt) ? 8u : (mt - off);
            uint32_t p = pos_by_len[cc]++;
            if (p < V2_MAX_VJOBS) {
                out_jobs[p] = v2_pack_vjob(V2_SH_EXP_ID, BH_MAX_BUCKETS + off, cc);
            }
        }
    }
    for (uint32_t gi = 0u; gi < n_groups; ++gi) {
        const BhExpGroup& eg = route->exp_groups[gi];
        for (uint32_t off = 0u; off < eg.b_cnt; off += 8u) {
            uint32_t cc = (off + 8u <= eg.b_cnt) ? 8u : (eg.b_cnt - off);
            uint32_t p = pos_by_len[cc]++;
            if (p < V2_MAX_VJOBS) {
                out_jobs[p] = v2_pack_vjob(eg.exp, eg.b_start + off, cc);
            }
        }
    }
    return total;
}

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
    uint32_t mt = get_arg_val<uint32_t>(10);
    uint32_t w_gu_addr = get_arg_val<uint32_t>(11);
    uint32_t exp_gu_stride = get_arg_val<uint32_t>(12);
    uint32_t sh_gu_addr = get_arg_val<uint32_t>(13);
    uint32_t ex_sem_addr[8];
    volatile tt_l1_ptr uint32_t* ex_sem_ptr[8];
    for (uint32_t k = 0u; k < 8u; ++k) {
        ex_sem_addr[k] = get_semaphore(get_arg_val<uint32_t>(14u + k));
        ex_sem_ptr[k] = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(ex_sem_addr[k]);
    }
    uint32_t hearing_sem_id = get_arg_val<uint32_t>(22);
    uint32_t ticket_sem_id = get_arg_val<uint32_t>(23);
    uint32_t b0_x = get_arg_val<uint32_t>(24);
    uint32_t b0_y = get_arg_val<uint32_t>(25);
    uint32_t c0_x = get_arg_val<uint32_t>(26);
    uint32_t c0_y = get_arg_val<uint32_t>(27);

    constexpr uint32_t has_sh = get_compile_time_arg_val(0);

    constexpr tt::CBIndex cb_x = tt::CBIndex::c_0;
    constexpr tt::CBIndex cb_own_x = tt::CBIndex::c_1;
    constexpr tt::CBIndex cb_route = tt::CBIndex::c_3;
    constexpr tt::CBIndex cb_w1 = tt::CBIndex::c_9;
    constexpr tt::CBIndex cb_taken = tt::CBIndex::c_10;

    const uint32_t hearing_sem_addr = get_semaphore(hearing_sem_id);
    const uint32_t ticket_sem_addr = get_semaphore(ticket_sem_id);
    volatile tt_l1_ptr uint32_t* hearing_ptr = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(hearing_sem_addr);
    volatile tt_l1_ptr uint32_t* ticket_ptr = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(ticket_sem_addr);
    const uint64_t ticket_noc = get_noc_addr(c0_x, c0_y, ticket_sem_addr);

    cb_wait_front(cb_route, 1u);
    invalidate_l1_cache();
    const BhRouteMeta* route = reinterpret_cast<const BhRouteMeta*>(get_read_ptr(cb_route));
    uint32_t all_jobs[V2_MAX_VJOBS];
    const uint32_t n_vjobs = v2_build_vjobs_desc(route, mt, has_sh, all_jobs);
    cb_pop_front(cb_route, 1u);

    const uint32_t taken_base = get_write_ptr(cb_taken);
    volatile tt_l1_ptr uint32_t* taken_ptr = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(taken_base);
    const uint32_t answer_addr = taken_base + 2032u;
    volatile tt_l1_ptr uint32_t* answer_ptr = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(answer_addr);

    if (bank_id != 0u) {
        noc_semaphore_inc(get_noc_addr(b0_x, b0_y, hearing_sem_addr), 1u);
        noc_async_atomic_barrier();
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

    bool hearing_done = (bank_id != 0u);
    uint32_t t_known = 0u;
    bool t_asked = false;
    bool t_ended = (bank_id != 0u);

    uint32_t w_ji = 0u;
    uint32_t w_asked = 0u;
    uint32_t w_got = 0u;
    bool w_ended = false;

    uint32_t ex_ji = 0u;
    uint32_t p_total = 0u;
    bool ex_ended = false;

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

    while (!(t_ended && w_ended && w_got == w_asked && ex_ended && over == p_total && x_free == p_total && told == p_total)) {
        invalidate_l1_cache();

        if (!t_ended) {
            if (!hearing_done) {
                if (*hearing_ptr == 7u) {
                    *hearing_ptr = 0u;
                    { const uint32_t f = *hearing_ptr; asm volatile("addi zero, %0, 0" :: "r"(f) : "memory"); }
                    hearing_done = true;
                }
            } else if (!t_asked) {
                if (t_known <= w_ji + 1u) {
                    *answer_ptr = V2_TAKEN_END;
                    { const uint32_t f = *answer_ptr; asm volatile("addi zero, %0, 0" :: "r"(f) : "memory"); }
                    noc_fast_atomic_increment<noc_mode, true>(
                        noc_index, write_at_cmd_buf, ticket_noc,
                        NOC_UNICAST_WRITE_VC, 1u, 31u, false, false, answer_addr
                    );
                    t_asked = true;
                }
            } else {
                uint32_t n = *answer_ptr;
                if (n != V2_TAKEN_END) {
                    t_asked = false;
                    uint32_t val;
                    if (n >= n_vjobs) {
                        t_ended = true;
                        val = V2_TAKEN_END;
                    } else {
                        val = n + 1u;
                    }
                    taken_ptr[t_known] = val;
                    { const uint32_t f = taken_ptr[t_known]; asm volatile("addi zero, %0, 0" :: "r"(f) : "memory"); }
                    uint32_t to_addr = taken_base + (t_known << 2);
                    bh_mcast_ring_flag(to_addr, get_noc_multicast_addr(m_x0, m_y0, m_x1, m_y1, to_addr), m_nd);
                    ++t_known;
                }
            }
        }

        bool rd_rdy = noc_cmd_buf_ready(noc_index, read_cmd_buf);
        if (rd_rdy && w_got < w_asked && ncrisc_noc_read_with_transaction_id_flushed(noc_index, 1u + (w_got & 1u))) {
            cb_push_back(cb_w1, half_b_tiles);
            ++w_got;
        }
        if (!w_ended) {
            uint32_t w_tv = taken_ptr[w_ji];
            if (w_tv == V2_TAKEN_END) {
                w_ended = true;
            } else if (w_tv != 0u && rd_rdy && (w_asked - w_got) < 2u) {
                uint32_t w_ahead = (w_asked - w_got) + 1u;
                if (cb_pages_reservable_at_back(cb_w1, w_ahead * half_b_tiles)) {
                    uint32_t sl = w_asked & 1u;
                    uint32_t exp = v2_vjob_exp(all_jobs[w_tv - 1u]);
                    uint32_t dram_a = (exp == V2_SH_EXP_ID)
                        ? (sh_gu_addr + half_b_bytes)
                        : (w_gu_addr + exp * exp_gu_stride + half_b_bytes);
                    noc_async_read_set_trid(1u + sl);
                    noc_async_read(
                        get_noc_addr_from_bank_id<true>(bank_id, dram_a),
                        w1_base + sl * half_b_bytes,
                        half_b_bytes
                    );
                    ++w_ji;
                    ++w_asked;
                    rd_rdy = false;
                }
            }
        }

        while (!ex_ended) {
            uint32_t tv = taken_ptr[ex_ji];
            if (tv == 0u) {
                break;
            }
            if (tv == V2_TAKEN_END) {
                ex_ended = true;
                break;
            }
            p_total += v2_vjob_bcnt(all_jobs[tv - 1u]);
            ++ex_ji;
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
    noc_async_atomic_barrier();

    if (bank_id == 0u) {
        while (!noc_cmd_buf_ready(noc_index, write_at_cmd_buf)) {
        }
        NOC_CMD_BUF_WRITE_REG(noc_index, write_at_cmd_buf, NOC_RET_ADDR_LO, MEM_NOC_ATOMIC_RET_VAL_ADDR);
        *answer_ptr = 0u;
        { const uint32_t f = *answer_ptr; asm volatile("addi zero, %0, 0" :: "r"(f) : "memory"); }
    }

    for (uint32_t k = 0u; k < 8u; ++k) {
        *ex_sem_ptr[k] = 0u;
    }
    { const uint32_t f = *ex_sem_ptr[7]; asm volatile("addi zero, %0, 0" :: "r"(f) : "memory"); }

    if (sub_idx == 0u && bank_id == 0u) {
        const uint32_t expected_tickets = n_vjobs + n_sub;
        while (*ticket_ptr != expected_tickets) {
            invalidate_l1_cache();
        }
        *ticket_ptr = 0u;
        { const uint32_t f = *ticket_ptr; asm volatile("addi zero, %0, 0" :: "r"(f) : "memory"); }
    }
}
