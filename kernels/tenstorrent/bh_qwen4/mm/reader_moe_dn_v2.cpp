#include <cstdint>
#include "api/dataflow/dataflow_api.h"
#include "../bh_qwen4_layout.hpp"

static constexpr uint32_t V2_SH_EXP_ID = 256u;
static constexpr uint32_t V2_MAX_VJOBS = 448u;
static constexpr uint32_t V2_TAKEN_END = 0xFFFFFFFFu;

static inline constexpr uint32_t sum_word_of(uint32_t k) {
    return 4u * (k / 3u) + 1u + (k % 3u);
}

static inline uint32_t v2_pack_vjob(uint32_t exp, uint32_t b_start, uint32_t b_cnt) {
    return (exp & 0x1FFu) | ((b_start & 0x7FFu) << 9) | ((b_cnt & 0xFu) << 20);
}

static inline uint32_t v2_vjob_exp(uint32_t v) {
    return v & 0x1FFu;
}

static inline uint32_t v2_vjob_bstart(uint32_t v) {
    return (v >> 9) & 0x7FFu;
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

void kernel_main() {
    uint32_t route_addr = get_arg_val<uint32_t>(0);
    uint32_t act_addr = get_arg_val<uint32_t>(1);
    uint32_t w_dn_addr = get_arg_val<uint32_t>(2);
    uint32_t out_addr = get_arg_val<uint32_t>(3);
    uint32_t bank_id = get_arg_val<uint32_t>(4);
    uint32_t exp_dn_stride = get_arg_val<uint32_t>(5);
    uint32_t kt = get_arg_val<uint32_t>(6);
    uint32_t sub_idx = get_arg_val<uint32_t>(7);
    uint32_t n_sub = get_arg_val<uint32_t>(8);
    uint32_t mt = get_arg_val<uint32_t>(9);
    uint32_t ax0 = get_arg_val<uint32_t>(10);
    uint32_t ay0 = get_arg_val<uint32_t>(11);
    uint32_t ax1 = get_arg_val<uint32_t>(12);
    uint32_t ay1 = get_arg_val<uint32_t>(13);
    uint32_t n_dests_a = get_arg_val<uint32_t>(14);
    uint32_t sender_x = get_arg_val<uint32_t>(15);
    uint32_t sender_y = get_arg_val<uint32_t>(16);
    uint32_t sender_sem_id = get_arg_val<uint32_t>(17);
    uint32_t recv_sem_id = get_arg_val<uint32_t>(18);
    uint32_t valid_sem_id = get_arg_val<uint32_t>(19);
    uint32_t h_rdy0_sem_id = get_arg_val<uint32_t>(20);
    uint32_t h_rdy1_sem_id = get_arg_val<uint32_t>(21);
    uint32_t h_rcv0_sem_id = get_arg_val<uint32_t>(22);
    uint32_t h_rcv1_sem_id = get_arg_val<uint32_t>(23);
    uint32_t sh_dn_addr = get_arg_val<uint32_t>(24);
    uint32_t c0_x = get_arg_val<uint32_t>(25);
    uint32_t c0_y = get_arg_val<uint32_t>(26);
    uint32_t ticket_sem_id = get_arg_val<uint32_t>(27);

    constexpr uint32_t mcast_role = get_compile_time_arg_val(0);
    constexpr uint32_t has_sh = get_compile_time_arg_val(1);
    constexpr uint32_t sh_dn_rm = get_compile_time_arg_val(2);
    constexpr uint32_t sh_dn_sub4 = get_compile_time_arg_val(3);
    constexpr uint32_t route_page_bytes = static_cast<uint32_t>(sizeof(BhRouteMeta));
    constexpr auto r_args = TensorAccessorArgs<4>();
    const auto r_acc = TensorAccessor(r_args, route_addr, route_page_bytes);
    constexpr auto a_args = TensorAccessorArgs<r_args.next_compile_time_args_offset()>();
    constexpr auto o_args = TensorAccessorArgs<a_args.next_compile_time_args_offset()>();
    constexpr auto sd_args = TensorAccessorArgs<o_args.next_compile_time_args_offset()>();

    constexpr tt::CBIndex cb_h = tt::CBIndex::c_0;
    constexpr tt::CBIndex cb_w0 = tt::CBIndex::c_1;
    constexpr tt::CBIndex cb_pages = tt::CBIndex::c_2;
    constexpr tt::CBIndex cb_route = tt::CBIndex::c_4;
    constexpr tt::CBIndex cb_bmeta = tt::CBIndex::c_8;
    constexpr tt::CBIndex cb_notes = tt::CBIndex::c_9;
    constexpr tt::CBIndex cb_taken = tt::CBIndex::c_10;
    constexpr tt::CBIndex cb_tiles = tt::CBIndex::c_20;

    const uint32_t a_tb = get_tile_size(cb_h);
    const uint32_t w_tb = get_tile_size(cb_w0);
    const uint32_t o_tb = get_tile_size(cb_tiles);
    const auto a_acc = TensorAccessor(a_args, act_addr, a_tb);
    const auto o_acc = TensorAccessor(o_args, out_addr, o_tb);
    const auto sd_acc = TensorAccessor(sd_args, sh_dn_addr, w_tb);

    const uint32_t valid_sem_addr = get_semaphore(valid_sem_id);
    const uint32_t ticket_sem_addr = get_semaphore(ticket_sem_id);
    volatile tt_l1_ptr uint32_t* ticket_ptr = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(ticket_sem_addr);
    const uint64_t ticket_noc = get_noc_addr(c0_x, c0_y, ticket_sem_addr);
    const uint32_t h_rdy_addr[2] = {get_semaphore(h_rdy0_sem_id), get_semaphore(h_rdy1_sem_id)};
    const uint32_t h_rcv_addr[2] = {get_semaphore(h_rcv0_sem_id), get_semaphore(h_rcv1_sem_id)};
    volatile tt_l1_ptr uint32_t* h_rdy_ptr[2] = {
        reinterpret_cast<volatile tt_l1_ptr uint32_t*>(h_rdy_addr[0]),
        reinterpret_cast<volatile tt_l1_ptr uint32_t*>(h_rdy_addr[1])
    };
    volatile tt_l1_ptr uint32_t* h_rcv_ptr[2] = {
        reinterpret_cast<volatile tt_l1_ptr uint32_t*>(h_rcv_addr[0]),
        reinterpret_cast<volatile tt_l1_ptr uint32_t*>(h_rcv_addr[1])
    };
    const uint64_t s_h_rdy_noc[2] = {
        get_noc_addr(sender_x, sender_y, h_rdy_addr[0]),
        get_noc_addr(sender_x, sender_y, h_rdy_addr[1])
    };

    const uint32_t taken_base = get_write_ptr(cb_taken);
    volatile tt_l1_ptr uint32_t* taken_ptr = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(taken_base);
    const uint32_t answer_addr = taken_base + 2032u;
    volatile tt_l1_ptr uint32_t* answer_ptr = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(answer_addr);
    for (uint32_t i = 0u; i < 512u; ++i) {
        taken_ptr[i] = 0u;
    }
    { const uint32_t f = taken_ptr[511]; asm volatile("addi zero, %0, 0" :: "r"(f) : "memory"); }

    cb_reserve_back(cb_route, 1u);
    uint32_t l1_route = get_write_ptr(cb_route);
    uint64_t r_noc0 = r_acc.get_noc_addr(0u);
    if constexpr (mcast_role == 2u) {
        uint32_t sender_sem_addr = get_semaphore(sender_sem_id);
        uint32_t recv_sem_addr = get_semaphore(recv_sem_id);
        volatile tt_l1_ptr uint32_t* recv_sem_ptr = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(recv_sem_addr);
        noc_semaphore_set(recv_sem_ptr, 0u);
        { const uint32_t f = *recv_sem_ptr; asm volatile("addi zero, %0, 0" :: "r"(f) : "memory"); }
        noc_semaphore_inc(get_noc_addr(sender_x, sender_y, sender_sem_addr), 1u);
        noc_async_atomic_barrier();
        noc_semaphore_wait(recv_sem_ptr, 1u);
        noc_semaphore_set(recv_sem_ptr, 0u);
        { const uint32_t f = *recv_sem_ptr; asm volatile("addi zero, %0, 0" :: "r"(f) : "memory"); }
    } else {
        noc_async_read(r_noc0, l1_route, BH_ROUTE_GRP_BYTES);
        noc_async_read_barrier();
        if constexpr (mcast_role == 1u) {
            if (n_dests_a > 0u) {
                uint32_t sender_sem_addr = get_semaphore(sender_sem_id);
                uint32_t recv_sem_addr = get_semaphore(recv_sem_id);
                volatile tt_l1_ptr uint32_t* sender_sem_ptr = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(sender_sem_addr);
                noc_semaphore_wait(sender_sem_ptr, n_dests_a);
                noc_semaphore_set(sender_sem_ptr, 0u);
                { const uint32_t f = *sender_sem_ptr; asm volatile("addi zero, %0, 0" :: "r"(f) : "memory"); }
                uint64_t dst_a = get_noc_multicast_addr(ax0, ay0, ax1, ay1, l1_route);
                noc_async_write_multicast(l1_route, dst_a, BH_ROUTE_GRP_BYTES, n_dests_a);
                noc_async_write_barrier();
                uint64_t sem_a = get_noc_multicast_addr(ax0, ay0, ax1, ay1, recv_sem_addr);
                noc_semaphore_set_multicast(valid_sem_addr, sem_a, n_dests_a);
                noc_async_writes_flushed();
            }
        }
    }
    invalidate_l1_cache();
    cb_push_back(cb_route, 1u);

    const BhRouteMeta* route = reinterpret_cast<const BhRouteMeta*>(l1_route);
    uint32_t m_tokens = route->m_tokens;
    const uint32_t max_tok = mt << 5;
    if (m_tokens == 0u || m_tokens > max_tok) {
        m_tokens = max_tok;
    }

    uint32_t all_jobs[V2_MAX_VJOBS];
    const uint32_t n_vjobs = v2_build_vjobs_desc(route, mt, has_sh, all_jobs);

    uint16_t home_from[14];
    uint8_t tm_home[128];
    for (uint32_t h = 0u; h <= n_sub; ++h) {
        home_from[h] = static_cast<uint16_t>(((h * mt) / n_sub) << 5);
    }
    for (uint32_t h = 0u; h < n_sub; ++h) {
        uint32_t t0 = home_from[h] >> 5;
        uint32_t t1 = home_from[h + 1u] >> 5;
        for (uint32_t tm = t0; tm < t1; ++tm) {
            tm_home[tm] = static_cast<uint8_t>(h);
        }
    }

    const uint32_t half_k = kt >> 1;
    const uint32_t half_b_tiles = half_k * 8u;
    const uint32_t half_b_bytes = half_b_tiles * w_tb;
    const uint32_t h_page_bytes = kt * a_tb;
    const uint32_t h_base = get_write_ptr(cb_h);
    const uint32_t w0_base = get_write_ptr(cb_w0);
    const uint32_t pages_base = get_write_ptr(cb_pages);
    const uint32_t bmeta_base = get_write_ptr(cb_bmeta);
    const uint32_t notes_base = get_write_ptr(cb_notes);

    volatile uint32_t* bmz = reinterpret_cast<volatile uint32_t*>(bmeta_base);
    for (uint32_t i = 0u; i < 128u; ++i) {
        bmz[i] = 0u;
    }
    { const uint32_t f = bmz[127]; asm volatile("addi zero, %0, 0" :: "r"(f) : "memory"); }

    uint32_t t_known = 0u;
    bool t_asked = false;
    bool t_ended = (mcast_role != 1u);

    uint32_t w_ji = 0u;
    uint32_t w_asked = 0u;
    uint32_t w_got = 0u;
    bool w_ended = false;

    uint32_t p_ji = 0u;
    uint32_t p_m = 0u;
    uint32_t p_asked = 0u;
    uint32_t p_got = 0u;
    uint32_t p_total = 0u;
    bool p_ended = false;
    bool p_stopped = false;
    bool mcast_pending = false;
    uint32_t pending_note_bytes = 0u;
    uint32_t p_pad[2] = {0u, 0u};
    uint32_t p_flag[2] = {0u, 0u};
    uint32_t p_is_sh[2] = {0u, 0u};
    uint32_t p_sh_tm[2] = {0u, 0u};

    constexpr uint32_t note_page_bytes = 14u * 64u;
    constexpr uint32_t bmeta_bytes = static_cast<uint32_t>(sizeof(BhBucketMeta));

    while (!(t_ended && w_ended && w_got == w_asked && p_stopped)) {
        invalidate_l1_cache();

        if constexpr (mcast_role == 1u) {
            if (!t_ended && !mcast_pending) {
                if (!t_asked) {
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
                        if (n_dests_a > 0u) {
                            uint32_t to_addr = taken_base + (t_known << 2);
                            noc_async_write_multicast(to_addr, get_noc_multicast_addr(ax0, ay0, ax1, ay1, to_addr), 4u, n_dests_a);
                            noc_async_writes_flushed();
                        }
                        ++t_known;
                    }
                }
            }
        }

        bool rd_rdy = noc_cmd_buf_ready(noc_index, read_cmd_buf);
        if (rd_rdy && w_got < w_asked && ncrisc_noc_read_with_transaction_id_flushed(noc_index, 1u + (w_got & 1u))) {
            cb_push_back(cb_w0, half_b_tiles);
            ++w_got;
        }
        if (!w_ended) {
            uint32_t w_tv = taken_ptr[w_ji];
            if (w_tv == V2_TAKEN_END) {
                w_ended = true;
            } else if (w_tv != 0u && rd_rdy && (w_asked - w_got) < 2u) {
                uint32_t w_ahead = (w_asked - w_got) + 1u;
                if (cb_pages_reservable_at_back(cb_w0, w_ahead * half_b_tiles)) {
                    uint32_t slot = w_asked & 1u;
                    uint32_t dst_w = w0_base + slot * half_b_bytes;
                    uint32_t exp = v2_vjob_exp(all_jobs[w_tv - 1u]);
                    noc_async_read_set_trid(1u + slot);
                    if constexpr (has_sh != 0u) {
                        if (exp == V2_SH_EXP_ID) {
                            if constexpr (sh_dn_rm != 0u) {
                                uint32_t b_col0 = bank_id << 3;
                                for (uint32_t ki = 0u; ki < half_k; ++ki) {
                                    uint32_t row_base = (ki << 6) + b_col0;
                                    uint32_t l1_row = dst_w + (ki << 3) * w_tb;
                                    for (uint32_t wi = 0u; wi < 8u; ++wi) {
                                        noc_async_read_page(row_base + wi, sd_acc, l1_row + wi * w_tb);
                                    }
                                }
                            } else if constexpr (sh_dn_sub4 != 0u) {
                                const uint32_t row4_bytes = 4u * w_tb;
                                const uint32_t blk1_off = (kt << 2) * w_tb;
                                for (uint32_t ki = 0u; ki < half_k; ++ki) {
                                    uint32_t src0 = sh_dn_addr + (ki << 2) * w_tb;
                                    uint32_t src1 = sh_dn_addr + blk1_off + (ki << 2) * w_tb;
                                    uint32_t l1_row = dst_w + (ki << 3) * w_tb;
                                    noc_async_read_one_packet(get_noc_addr_from_bank_id<true>(bank_id, src0), l1_row, row4_bytes);
                                    noc_async_read_one_packet(get_noc_addr_from_bank_id<true>(bank_id, src1), l1_row + row4_bytes, row4_bytes);
                                }
                            } else {
                                noc_async_read(
                                    get_noc_addr_from_bank_id<true>(bank_id, sh_dn_addr),
                                    dst_w,
                                    half_b_bytes
                                );
                            }
                        } else {
                            noc_async_read(
                                get_noc_addr_from_bank_id<true>(bank_id, w_dn_addr + exp * exp_dn_stride),
                                dst_w,
                                half_b_bytes
                            );
                        }
                    } else {
                        noc_async_read(
                            get_noc_addr_from_bank_id<true>(bank_id, w_dn_addr + exp * exp_dn_stride),
                            dst_w,
                            half_b_bytes
                        );
                    }
                    ++w_ji;
                    ++w_asked;
                    rd_rdy = false;
                }
            }
        }

        if (!p_stopped) {
            if constexpr (mcast_role == 1u) {
                if (!p_ended && taken_ptr[p_ji] == V2_TAKEN_END) {
                    p_ended = true;
                }
                if (mcast_pending) {
                    uint32_t slot = p_got & 1u;
                    if (n_dests_a == 0u || *h_rdy_ptr[slot] == n_dests_a) {
                        if (n_dests_a > 0u) {
                            *h_rdy_ptr[slot] = 0u;
                            { const uint32_t f = *h_rdy_ptr[slot]; asm volatile("addi zero, %0, 0" :: "r"(f) : "memory"); }
                            uint32_t h_addr = h_base + slot * h_page_bytes;
                            uint32_t n_addr = notes_base + (p_got & 3u) * note_page_bytes;
                            uint32_t pg_addr = pages_base + ((p_got & 3u) << 4);
                            noc_async_write_multicast(h_addr, get_noc_multicast_addr(ax0, ay0, ax1, ay1, h_addr), h_page_bytes, n_dests_a);
                            noc_async_write_multicast(n_addr, get_noc_multicast_addr(ax0, ay0, ax1, ay1, n_addr), pending_note_bytes, n_dests_a);
                            noc_async_write_multicast(pg_addr, get_noc_multicast_addr(ax0, ay0, ax1, ay1, pg_addr), 16u, n_dests_a);
                            noc_async_write_barrier();
                            noc_semaphore_set_multicast(valid_sem_addr, get_noc_multicast_addr(ax0, ay0, ax1, ay1, h_rcv_addr[slot]), n_dests_a);
                            noc_async_writes_flushed();
                        }
                        cb_push_back(cb_notes, 1u);
                        cb_push_back(cb_h, kt);
                        cb_push_back(cb_pages, 1u);
                        ++p_got;
                        mcast_pending = false;
                    }
                } else if (rd_rdy && p_got < p_asked && ncrisc_noc_read_with_transaction_id_flushed(noc_index, 3u + (p_got & 1u))) {
                    uint32_t slot = p_got & 1u;
                    volatile uint32_t* to = reinterpret_cast<volatile uint32_t*>(notes_base + (p_got & 3u) * note_page_bytes);
                    uint32_t count = 0u;
                    uint32_t n = 0u;
                    if (p_is_sh[slot] != 0u) {
                        uint32_t tm = p_sh_tm[slot];
                        if (tm >= mt) {
                            tm = 0u;
                        }
                        uint32_t t0 = tm << 5;
                        n = (t0 < m_tokens) ? (m_tokens - t0) : 0u;
                        if (n > 32u) {
                            n = 32u;
                        }
                        if (n > 0u) {
                            uint32_t home = tm_home[tm];
                            uint32_t from = home_from[home];
                            uint32_t base_r = t0 - from;
                            count = 1u;
                            volatile uint32_t* note = to + 16u;
                            uint32_t some = 0u;
                            uint32_t bits = 0u;
                            uint32_t k = 1u;
                            for (uint32_t j = 0u; j < n; ++j) {
                                some |= (base_r + j) << bits;
                                bits += 10u;
                                if (bits == 30u) {
                                    note[sum_word_of(k++)] = some;
                                    some = 0u;
                                    bits = 0u;
                                }
                            }
                            if (bits != 0u) {
                                note[sum_word_of(k)] = some;
                            }
                            note[sum_word_of(0u)] = n << 8;
                            note[0] = home;
                        }
                    } else {
                        const BhBucketMeta* bm = reinterpret_cast<const BhBucketMeta*>(bmeta_base + (slot << 8) + p_pad[slot]);
                        n = bm->cnt;
                        if (n > 32u) {
                            n = 32u;
                        }
                        for (uint32_t j = 0u; j < n;) {
                            uint32_t r = bm->tok[j];
                            if (r >= max_tok) {
                                r = 0u;
                            }
                            uint32_t home = tm_home[r >> 5];
                            uint32_t from = home_from[home];
                            uint32_t end = home_from[home + 1u];
                            uint32_t first = j;
                            volatile uint32_t* note = to + 16u * (++count);
                            uint32_t some = 0u;
                            uint32_t bits = 0u;
                            uint32_t k = 1u;
                            do {
                                some |= (r - from) << bits;
                                bits += 10u;
                                if (bits == 30u) {
                                    note[sum_word_of(k++)] = some;
                                    some = 0u;
                                    bits = 0u;
                                }
                                ++j;
                                if (j < n) {
                                    r = bm->tok[j];
                                    if (r >= max_tok) {
                                        r = 0u;
                                    }
                                }
                            } while (j < n && r >= from && r < end);
                            if (bits != 0u) {
                                note[sum_word_of(k)] = some;
                            }
                            note[sum_word_of(0u)] = first | ((j - first) << 8);
                            note[0] = home;
                        }
                    }
                    to[0] = count;
                    to[1] = n;
                    { const uint32_t f = to[1]; asm volatile("addi zero, %0, 0" :: "r"(f) : "memory"); }
                    volatile uint32_t* pg = reinterpret_cast<volatile uint32_t*>(pages_base + ((p_got & 3u) << 4));
                    pg[0] = p_flag[slot];
                    { const uint32_t f = pg[0]; asm volatile("addi zero, %0, 0" :: "r"(f) : "memory"); }
                    pending_note_bytes = (count + 1u) << 6;
                    mcast_pending = true;
                } else if (p_got == p_asked && p_ended) {
                    if (cb_pages_reservable_at_back(cb_pages, 1u) && cb_pages_reservable_at_back(cb_notes, 1u)) {
                        volatile uint32_t* to = reinterpret_cast<volatile uint32_t*>(notes_base + (p_got & 3u) * note_page_bytes);
                        to[0] = 0u;
                        to[1] = 0u;
                        { const uint32_t f = to[1]; asm volatile("addi zero, %0, 0" :: "r"(f) : "memory"); }
                        volatile uint32_t* pg = reinterpret_cast<volatile uint32_t*>(pages_base + ((p_got & 3u) << 4));
                        pg[0] = 4u;
                        { const uint32_t f = pg[0]; asm volatile("addi zero, %0, 0" :: "r"(f) : "memory"); }
                        cb_push_back(cb_notes, 1u);
                        cb_push_back(cb_pages, 1u);
                        p_stopped = true;
                    }
                } else if (rd_rdy && !p_ended && (p_asked - p_got) < 2u) {
                    uint32_t p_tv = taken_ptr[p_ji];
                    if (p_tv != 0u && p_tv != V2_TAKEN_END) {
                        uint32_t p_ahead = (p_asked - p_got) + 1u;
                        if (cb_pages_reservable_at_back(cb_h, p_ahead * kt) &&
                            cb_pages_reservable_at_back(cb_pages, p_ahead) &&
                            cb_pages_reservable_at_back(cb_notes, p_ahead)) {
                            uint32_t slot = p_asked & 1u;
                            uint32_t vj = all_jobs[p_tv - 1u];
                            uint32_t exp = v2_vjob_exp(vj);
                            uint32_t b_cnt = v2_vjob_bcnt(vj);
                            uint32_t bi = v2_vjob_bstart(vj) + p_m;
                            uint32_t a_base = bi * kt;
                            uint32_t dst_h = h_base + slot * h_page_bytes;
                            noc_async_read_set_trid(3u + slot);
                            for (uint32_t ki = 0u; ki < kt; ++ki) {
                                noc_async_read_page(a_base + ki, a_acc, dst_h + ki * a_tb);
                            }
                            if (exp == V2_SH_EXP_ID) {
                                p_is_sh[slot] = 1u;
                                p_sh_tm[slot] = bi - BH_MAX_BUCKETS;
                                p_pad[slot] = 0u;
                            } else {
                                p_is_sh[slot] = 0u;
                                p_sh_tm[slot] = 0u;
                                uint32_t raw_off = BH_ROUTE_GRP_BYTES + bi * bmeta_bytes;
                                uint32_t aln_off = raw_off & ~63u;
                                p_pad[slot] = raw_off - aln_off;
                                noc_async_read(r_noc0 + aln_off, bmeta_base + (slot << 8), 256u);
                            }
                            p_flag[slot] = (p_m + 1u == b_cnt) ? 1u : 0u;
                            ++p_m;
                            if (p_m == b_cnt) {
                                p_m = 0u;
                                ++p_ji;
                            }
                            ++p_asked;
                            rd_rdy = false;
                        }
                    }
                }
            } else {
                while (!p_ended) {
                    uint32_t tv = taken_ptr[p_ji];
                    if (tv == 0u) {
                        break;
                    }
                    if (tv == V2_TAKEN_END) {
                        p_ended = true;
                        break;
                    }
                    p_total += v2_vjob_bcnt(all_jobs[tv - 1u]);
                    ++p_ji;
                }
                if (p_got < p_asked) {
                    uint32_t slot = p_got & 1u;
                    if (*h_rcv_ptr[slot] != 0u) {
                        *h_rcv_ptr[slot] = 0u;
                        { const uint32_t f = *h_rcv_ptr[slot]; asm volatile("addi zero, %0, 0" :: "r"(f) : "memory"); }
                        cb_push_back(cb_notes, 1u);
                        cb_push_back(cb_h, kt);
                        cb_push_back(cb_pages, 1u);
                        ++p_got;
                    }
                }
                if (p_ended && p_got == p_total) {
                    if (cb_pages_reservable_at_back(cb_pages, 1u) && cb_pages_reservable_at_back(cb_notes, 1u)) {
                        volatile uint32_t* to = reinterpret_cast<volatile uint32_t*>(notes_base + (p_got & 3u) * note_page_bytes);
                        to[0] = 0u;
                        to[1] = 0u;
                        { const uint32_t f = to[1]; asm volatile("addi zero, %0, 0" :: "r"(f) : "memory"); }
                        volatile uint32_t* pg = reinterpret_cast<volatile uint32_t*>(pages_base + ((p_got & 3u) << 4));
                        pg[0] = 4u;
                        { const uint32_t f = pg[0]; asm volatile("addi zero, %0, 0" :: "r"(f) : "memory"); }
                        cb_push_back(cb_notes, 1u);
                        cb_push_back(cb_pages, 1u);
                        p_stopped = true;
                    }
                } else if (p_asked < p_total && (p_asked - p_got) < 2u) {
                    uint32_t p_ahead = (p_asked - p_got) + 1u;
                    if (cb_pages_reservable_at_back(cb_h, p_ahead * kt) &&
                        cb_pages_reservable_at_back(cb_pages, p_ahead) &&
                        cb_pages_reservable_at_back(cb_notes, p_ahead)) {
                        uint32_t slot = p_asked & 1u;
                        *h_rcv_ptr[slot] = 0u;
                        { const uint32_t f = *h_rcv_ptr[slot]; asm volatile("addi zero, %0, 0" :: "r"(f) : "memory"); }
                        noc_semaphore_inc(s_h_rdy_noc[slot], 1u);
                        ++p_asked;
                    }
                }
            }
        }
    }

    noc_async_read_barrier();
    noc_async_read_set_trid(0u);

    uint32_t my_tm0 = home_from[sub_idx] >> 5;
    uint32_t my_tm1 = home_from[sub_idx + 1u] >> 5;
    for (uint32_t t = my_tm0; t < my_tm1; ++t) {
        cb_wait_front(cb_tiles, 8u);
        uint32_t from = get_read_ptr(cb_tiles);
        uint32_t page_base = (t << 6) + (bank_id << 3);
        for (uint32_t c = 0u; c < 8u; ++c) {
            noc_async_write_one_packet(from + c * o_tb, o_acc.get_noc_addr(page_base + c), o_tb, noc_index, 3u);
        }
        noc_async_writes_flushed();
        cb_pop_front(cb_tiles, 8u);
    }

    noc_async_write_barrier();
    noc_async_atomic_barrier();

    if constexpr (mcast_role == 1u) {
        while (!noc_cmd_buf_ready(noc_index, write_at_cmd_buf)) {
        }
        NOC_CMD_BUF_WRITE_REG(noc_index, write_at_cmd_buf, NOC_RET_ADDR_LO, MEM_NOC_ATOMIC_RET_VAL_ADDR);
        *answer_ptr = 0u;
        { const uint32_t f = *answer_ptr; asm volatile("addi zero, %0, 0" :: "r"(f) : "memory"); }
    }

    if (sub_idx == 0u && bank_id == 0u) {
        const uint32_t expected_tickets = n_vjobs + n_sub;
        while (*ticket_ptr != expected_tickets) {
            invalidate_l1_cache();
        }
        *ticket_ptr = 0u;
        { const uint32_t f = *ticket_ptr; asm volatile("addi zero, %0, 0" :: "r"(f) : "memory"); }
    }
}
