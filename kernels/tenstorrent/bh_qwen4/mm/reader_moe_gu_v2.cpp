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

static inline int32_t v2_bf16_to_q8(uint16_t u) {
    uint32_t sign = u >> 15;
    uint32_t exp = (u >> 7) & 0xFFu;
    uint32_t frac = u & 0x7Fu;
    if (exp == 0u) {
        return 0;
    }
    if (exp == 255u) {
        return sign ? -32768 : 32767;
    }
    int32_t sh = static_cast<int32_t>(exp) - 126;
    uint32_t mant = 0x80u | frac;
    uint32_t mag = 0u;
    if (sh >= 0) {
        if (sh >= 16) {
            mag = 32767u;
        } else {
            mag = mant << sh;
            if (mag > 32767u) {
                mag = 32767u;
            }
        }
    } else {
        int32_t rsh = -sh;
        if (rsh < 8) {
            mag = mant >> rsh;
        }
    }
    return sign ? -static_cast<int32_t>(mag) : static_cast<int32_t>(mag);
}

static inline uint32_t v2_exp_neg_q8_to_q15(int32_t d_q8) {
    if (d_q8 >= 0) {
        return 32768u;
    }
    uint32_t neg = static_cast<uint32_t>(-d_q8);
    if (neg >= 4096u) {
        return 0u;
    }
    uint32_t x2 = (neg * 94548u) >> 16;
    uint32_t k = x2 >> 8;
    if (k >= 15u) {
        return 0u;
    }
    static const uint16_t exp2_neg_lut[17] = {
        32768u, 31379u, 30048u, 28775u, 27555u, 26387u, 25268u, 24197u,
        23170u, 22188u, 21247u, 20347u, 19484u, 18658u, 17867u, 17109u, 16384u
    };
    uint32_t frac = x2 & 0xFFu;
    uint32_t idx = frac >> 4;
    uint32_t sub = frac & 0xFu;
    uint32_t y0 = exp2_neg_lut[idx];
    uint32_t y1 = exp2_neg_lut[idx + 1u];
    uint32_t val = y0 - (((y0 - y1) * sub) >> 4);
    return val >> k;
}

static inline uint16_t v2_q16_prob_to_bf16(uint32_t v) {
    if (v == 0u) {
        return 0u;
    }
    if (v >= 65536u) {
        return 0x3F80u;
    }
    uint32_t lz = static_cast<uint32_t>(__builtin_clz(v));
    uint32_t bit = 31u - lz;
    uint32_t exp = 127u - (16u - bit);
    uint32_t mant = 0u;
    if (bit >= 8u) {
        uint32_t sh = bit - 7u;
        uint32_t half = 1u << (sh - 1u);
        uint32_t vr = v + half;
        if (vr >= (2u << bit)) {
            ++exp;
            mant = 0u;
        } else {
            mant = (vr >> sh) & 0x7Fu;
        }
    } else if (bit == 7u) {
        mant = v & 0x7Fu;
    } else {
        mant = (v << (7u - bit)) & 0x7Fu;
    }
    return static_cast<uint16_t>((exp << 7) | mant);
}

static inline uint16_t v2_sigmoid_bf16(uint16_t u) {
    int32_t q8 = v2_bf16_to_q8(u);
    uint32_t prob_q16;
    if (q8 >= 0) {
        uint32_t e = v2_exp_neg_q8_to_q15(-q8);
        prob_q16 = (32768u << 16) / (32768u + e);
    } else {
        uint32_t e = v2_exp_neg_q8_to_q15(q8);
        prob_q16 = (e << 16) / (32768u + e);
    }
    return v2_q16_prob_to_bf16(prob_q16);
}

void kernel_main() {
    uint32_t route_addr = get_arg_val<uint32_t>(0);
    uint32_t x_addr = get_arg_val<uint32_t>(1);
    uint32_t w_gu_addr = get_arg_val<uint32_t>(2);
    uint32_t act_addr = get_arg_val<uint32_t>(3);
    uint32_t bank_id = get_arg_val<uint32_t>(4);
    uint32_t exp_gu_stride = get_arg_val<uint32_t>(5);
    uint32_t sub_idx = get_arg_val<uint32_t>(6);
    uint32_t n_sub = get_arg_val<uint32_t>(7);
    uint32_t mt = get_arg_val<uint32_t>(8);
    uint32_t sh_gu_addr = get_arg_val<uint32_t>(9);
    uint32_t rl_addr = get_arg_val<uint32_t>(10);
    uint32_t router_nt = get_arg_val<uint32_t>(11);
    uint32_t rx0 = get_arg_val<uint32_t>(12);
    uint32_t ry0 = get_arg_val<uint32_t>(13);
    uint32_t rx1 = get_arg_val<uint32_t>(14);
    uint32_t ry1 = get_arg_val<uint32_t>(15);
    uint32_t r_nd = get_arg_val<uint32_t>(16);
    uint32_t rs_x = get_arg_val<uint32_t>(17);
    uint32_t rs_y = get_arg_val<uint32_t>(18);
    uint32_t rt_sender_sem_id = get_arg_val<uint32_t>(19);
    uint32_t rt_recv_sem_id = get_arg_val<uint32_t>(20);
    uint32_t valid_sem_id = get_arg_val<uint32_t>(21);
    uint32_t c0_x = get_arg_val<uint32_t>(22);
    uint32_t c0_y = get_arg_val<uint32_t>(23);
    uint32_t st0_arr_sem_id = get_arg_val<uint32_t>(24);
    uint32_t st0_go_sem_id = get_arg_val<uint32_t>(25);

    constexpr uint32_t mcast_role = get_compile_time_arg_val(0);
    constexpr uint32_t has_sh = get_compile_time_arg_val(1);
    constexpr uint32_t route_page_bytes = static_cast<uint32_t>(sizeof(BhRouteMeta));
    constexpr auto r_args = TensorAccessorArgs<2>();
    const auto r_acc = TensorAccessor(r_args, route_addr, route_page_bytes);
    constexpr auto x_args = TensorAccessorArgs<r_args.next_compile_time_args_offset()>();
    constexpr auto a_args = TensorAccessorArgs<x_args.next_compile_time_args_offset()>();
    constexpr auto rl_args = TensorAccessorArgs<a_args.next_compile_time_args_offset()>();

    constexpr tt::CBIndex cb_jobs = tt::CBIndex::c_2;
    constexpr tt::CBIndex cb_route = tt::CBIndex::c_3;
    constexpr tt::CBIndex cb_rm = tt::CBIndex::c_4;
    constexpr tt::CBIndex cb_bmeta = tt::CBIndex::c_5;
    constexpr tt::CBIndex cb_st0_done = tt::CBIndex::c_6;
    constexpr tt::CBIndex cb_xh = tt::CBIndex::c_7;
    constexpr tt::CBIndex cb_w0 = tt::CBIndex::c_8;
    constexpr tt::CBIndex cb_taken = tt::CBIndex::c_10;
    constexpr tt::CBIndex cb_out = tt::CBIndex::c_16;

    const uint32_t o_tb = get_tile_size(cb_out);
    const auto x_acc = TensorAccessor(x_args, x_addr, 2048u);
    const auto a_acc = TensorAccessor(a_args, act_addr, o_tb);
    const auto rl_acc = TensorAccessor(rl_args, rl_addr, 2048u);

    uint8_t hx[104];
    uint8_t hy[104];
    for (uint32_t w = 0u; w < 52u; ++w) {
        uint32_t pk = get_arg_val<uint32_t>(38u + w);
        hx[(w << 1) + 0u] = static_cast<uint8_t>((pk >> 8) & 0xFFu);
        hy[(w << 1) + 0u] = static_cast<uint8_t>(pk & 0xFFu);
        hx[(w << 1) + 1u] = static_cast<uint8_t>((pk >> 24) & 0xFFu);
        hy[(w << 1) + 1u] = static_cast<uint8_t>((pk >> 16) & 0xFFu);
    }

    const uint32_t valid_sem_addr = get_semaphore(valid_sem_id);
    const uint32_t st0_arr_addr = get_semaphore(st0_arr_sem_id);
    const uint32_t st0_go_addr = get_semaphore(st0_go_sem_id);
    volatile tt_l1_ptr uint32_t* st0_arr_ptr = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(st0_arr_addr);
    volatile tt_l1_ptr uint32_t* st0_go_ptr = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(st0_go_addr);

    const uint32_t taken_base = get_write_ptr(cb_taken);
    volatile tt_l1_ptr uint32_t* taken_ptr = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(taken_base);
    for (uint32_t i = 0u; i < 512u; ++i) {
        taken_ptr[i] = 0u;
    }
    { const uint32_t f = taken_ptr[511]; asm volatile("addi zero, %0, 0" :: "r"(f) : "memory"); }

    const uint32_t my_hid = (sub_idx << 3) + bank_id;
    const uint32_t n_tm = (my_hid < mt) ? ((my_hid + 104u < mt) ? 2u : 1u) : 0u;
    const uint32_t xh_base = get_write_ptr(cb_xh);

    for (uint32_t s = 0u; s < n_tm; ++s) {
        uint32_t tm = my_hid + s * 104u;
        uint32_t page_base = tm << 6;
        for (uint32_t kp = 0u; kp < 8u; ++kp) {
            cb_reserve_back(cb_rm, 8u);
            uint32_t dst = get_write_ptr(cb_rm);
            uint32_t p0 = page_base + (kp << 3);
            for (uint32_t lk = 0u; lk < 8u; ++lk) {
                noc_async_read_page(p0 + lk, x_acc, dst + (lk << 11));
            }
            noc_async_read_barrier();
            cb_push_back(cb_rm, 8u);
        }
    }

    cb_reserve_back(cb_route, 1u);
    uint32_t l1_route = get_write_ptr(cb_route);
    uint64_t r_noc0 = r_acc.get_noc_addr(0u);
    if constexpr (mcast_role == 2u) {
        uint32_t s_sem = get_semaphore(rt_sender_sem_id);
        uint32_t r_sem = get_semaphore(rt_recv_sem_id);
        volatile tt_l1_ptr uint32_t* rp = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(r_sem);
        noc_semaphore_set(rp, 0u);
        { const uint32_t f = *rp; asm volatile("addi zero, %0, 0" :: "r"(f) : "memory"); }
        noc_semaphore_inc(get_noc_addr(rs_x, rs_y, s_sem), 1u);
        noc_async_atomic_barrier();
        noc_semaphore_wait(rp, 1u);
        noc_semaphore_set(rp, 0u);
        { const uint32_t f = *rp; asm volatile("addi zero, %0, 0" :: "r"(f) : "memory"); }
    } else {
        noc_async_read(r_noc0, l1_route, BH_ROUTE_GRP_BYTES);
        noc_async_read_barrier();
        if (r_nd > 0u) {
            uint32_t s_sem = get_semaphore(rt_sender_sem_id);
            uint32_t r_sem = get_semaphore(rt_recv_sem_id);
            volatile tt_l1_ptr uint32_t* sp = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(s_sem);
            noc_semaphore_wait(sp, r_nd);
            noc_semaphore_set(sp, 0u);
            { const uint32_t f = *sp; asm volatile("addi zero, %0, 0" :: "r"(f) : "memory"); }
            noc_async_write_multicast(l1_route, get_noc_multicast_addr(rx0, ry0, rx1, ry1, l1_route), BH_ROUTE_GRP_BYTES, r_nd);
            noc_async_write_barrier();
            noc_semaphore_set_multicast(valid_sem_addr, get_noc_multicast_addr(rx0, ry0, rx1, ry1, r_sem), r_nd);
            noc_async_writes_flushed();
        }
    }
    invalidate_l1_cache();

    if (n_tm > 0u) {
        cb_wait_front(cb_st0_done, 1u);
        cb_pop_front(cb_st0_done, 1u);
    }

    uint32_t rm_base = get_write_ptr(cb_rm);
    uint32_t* rmz = reinterpret_cast<uint32_t*>(rm_base);
    for (uint32_t i = 0u; i < 8192u; ++i) {
        rmz[i] = 0u;
    }
    { const uint32_t f = *reinterpret_cast<const volatile uint32_t*>(rm_base + 32764u); asm volatile("addi zero, %0, 0" :: "r"(f) : "memory"); }

    const uint32_t bmeta_base = get_write_ptr(cb_bmeta);
    volatile uint32_t* bmz = reinterpret_cast<volatile uint32_t*>(bmeta_base);
    for (uint32_t i = 0u; i < 1024u; ++i) {
        bmz[i] = 0u;
    }
    { const uint32_t f = bmz[1023]; asm volatile("addi zero, %0, 0" :: "r"(f) : "memory"); }

    if (my_hid == 0u) {
        uint32_t s0_x0 = get_arg_val<uint32_t>(26);
        uint32_t s0_y0 = get_arg_val<uint32_t>(27);
        uint32_t s0_x1 = get_arg_val<uint32_t>(28);
        uint32_t s0_y1 = get_arg_val<uint32_t>(29);
        uint32_t s1_x0 = get_arg_val<uint32_t>(30);
        uint32_t s1_y0 = get_arg_val<uint32_t>(31);
        uint32_t s1_x1 = get_arg_val<uint32_t>(32);
        uint32_t s1_y1 = get_arg_val<uint32_t>(33);
        uint32_t s2_x0 = get_arg_val<uint32_t>(34);
        uint32_t s2_y0 = get_arg_val<uint32_t>(35);
        uint32_t s2_x1 = get_arg_val<uint32_t>(36);
        uint32_t s2_y1 = get_arg_val<uint32_t>(37);
        noc_semaphore_wait(st0_arr_ptr, 103u);
        noc_semaphore_set(st0_arr_ptr, 0u);
        { const uint32_t f = *st0_arr_ptr; asm volatile("addi zero, %0, 0" :: "r"(f) : "memory"); }
        noc_semaphore_set_multicast(valid_sem_addr, get_noc_multicast_addr(s0_x0, s0_y0, s0_x1, s0_y1, st0_go_addr), 10u);
        noc_async_write_barrier();
        noc_semaphore_set_multicast(valid_sem_addr, get_noc_multicast_addr(s1_x0, s1_y0, s1_x1, s1_y1, st0_go_addr), 77u);
        noc_async_write_barrier();
        noc_semaphore_set_multicast(valid_sem_addr, get_noc_multicast_addr(s2_x0, s2_y0, s2_x1, s2_y1, st0_go_addr), 16u);
        noc_async_writes_flushed();
    } else {
        noc_semaphore_inc(get_noc_addr(c0_x, c0_y, st0_arr_addr), 1u);
        noc_async_atomic_barrier();
        noc_semaphore_wait(st0_go_ptr, 1u);
        noc_semaphore_set(st0_go_ptr, 0u);
        { const uint32_t f = *st0_go_ptr; asm volatile("addi zero, %0, 0" :: "r"(f) : "memory"); }
    }

    cb_push_back(cb_route, 1u);

    const BhRouteMeta* route = reinterpret_cast<const BhRouteMeta*>(l1_route);
    uint32_t m_tokens = route->m_tokens;
    const uint32_t max_tok = mt << 5;
    if (m_tokens == 0u || m_tokens > max_tok) {
        m_tokens = max_tok;
    }

    uint32_t all_jobs[V2_MAX_VJOBS];
    (void)v2_build_vjobs_desc(route, mt, has_sh, all_jobs);

    constexpr uint32_t half_b_tiles = 128u;
    constexpr uint32_t half_b_bytes = half_b_tiles * 576u;
    const uint32_t w0_base = get_write_ptr(cb_w0);
    const uint32_t jobs_base = get_write_ptr(cb_jobs);
    constexpr uint32_t bmeta_bytes = static_cast<uint32_t>(sizeof(BhBucketMeta));

    uint32_t w_ji = 0u;
    uint32_t w_asked = 0u;
    uint32_t w_got = 0u;
    bool w_ended = false;

    uint32_t bm_ji = 0u;
    uint32_t bm_m = 0u;
    uint32_t bm_asked = 0u;
    bool bm_ended = false;
    uint32_t bm_pad[2] = {0u, 0u};
    uint32_t bm_flag[2] = {0u, 0u};
    uint32_t bm_sh_tm[2] = {0u, 0u};

    uint32_t x_begun = 0u;
    uint32_t x_got = 0u;
    bool p_stopped = false;

    uint32_t out_ji = 0u;
    uint32_t out_m = 0u;
    uint32_t out_done = 0u;
    bool out_ended = false;

    while (!(w_ended && w_got == w_asked && p_stopped && out_ended)) {
        invalidate_l1_cache();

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
                    uint32_t sl = w_asked & 1u;
                    uint32_t exp = v2_vjob_exp(all_jobs[w_tv - 1u]);
                    uint32_t dram_a = (exp == V2_SH_EXP_ID) ? sh_gu_addr : (w_gu_addr + exp * exp_gu_stride);
                    noc_async_read_set_trid(1u + sl);
                    noc_async_read(
                        get_noc_addr_from_bank_id<true>(bank_id, dram_a),
                        w0_base + sl * half_b_bytes,
                        half_b_bytes
                    );
                    ++w_ji;
                    ++w_asked;
                    rd_rdy = false;
                }
            }
        }

        if (!out_ended) {
            uint32_t o_tv = taken_ptr[out_ji];
            if (o_tv == V2_TAKEN_END) {
                out_ended = true;
            } else if (o_tv != 0u && cb_pages_available_at_front(cb_out, 2u)) {
                uint32_t vj = all_jobs[o_tv - 1u];
                uint32_t bi = v2_vjob_bstart(vj) + out_m;
                uint32_t from = get_read_ptr(cb_out);
                uint32_t page_base = (bi << 4) + (bank_id << 1);
                noc_async_write_one_packet(from, a_acc.get_noc_addr(page_base), o_tb, noc_index, 3u);
                noc_async_write_one_packet(from + o_tb, a_acc.get_noc_addr(page_base + 1u), o_tb, noc_index, 3u);
                noc_async_writes_flushed();
                cb_pop_front(cb_out, 2u);
                ++out_m;
                if (out_m == v2_vjob_bcnt(vj)) {
                    out_m = 0u;
                    ++out_ji;
                }
                ++out_done;
            }
        }

        if (!p_stopped) {
            if (rd_rdy && x_got < x_begun && ncrisc_noc_read_with_transaction_id_flushed(noc_index, 5u + (x_got & 1u))) {
                cb_push_back(cb_rm, 8u);
                cb_push_back(cb_jobs, 1u);
                ++x_got;
            }

            if (!bm_ended && taken_ptr[bm_ji] == V2_TAKEN_END) {
                bm_ended = true;
            }

            if (bm_ended && x_got == x_begun && x_begun == bm_asked) {
                if ((x_got - out_done) < 4u && cb_pages_reservable_at_back(cb_jobs, 1u)) {
                    volatile uint32_t* jp = reinterpret_cast<volatile uint32_t*>(jobs_base + ((x_got & 7u) << 7));
                    jp[0] = 4u;
                    jp[1] = 0u;
                    { const uint32_t f = jp[1]; asm volatile("addi zero, %0, 0" :: "r"(f) : "memory"); }
                    cb_push_back(cb_jobs, 1u);
                    p_stopped = true;
                }
            } else if (rd_rdy) {
                uint32_t b_tv = bm_ended ? 0u : taken_ptr[bm_ji];
                if (!bm_ended && b_tv != 0u && b_tv != V2_TAKEN_END && (bm_asked - x_begun) < 2u) {
                    uint32_t sl = bm_asked & 1u;
                    uint32_t vj = all_jobs[b_tv - 1u];
                    uint32_t exp = v2_vjob_exp(vj);
                    uint32_t b_cnt = v2_vjob_bcnt(vj);
                    uint32_t bi = v2_vjob_bstart(vj) + bm_m;
                    uint32_t is_last = (bm_m + 1u == b_cnt) ? 1u : 0u;
                    if constexpr (has_sh != 0u) {
                        if (exp == V2_SH_EXP_ID) {
                            uint32_t tm = bi - BH_MAX_BUCKETS;
                            bm_flag[sl] = is_last | 2u;
                            bm_sh_tm[sl] = tm;
                            noc_async_read_set_trid(3u + sl);
                            noc_async_read_page(tm * router_nt + 8u, rl_acc, bmeta_base + (sl << 11));
                        } else {
                            uint32_t raw_off = BH_ROUTE_GRP_BYTES + bi * bmeta_bytes;
                            uint32_t aln_off = raw_off & ~63u;
                            bm_pad[sl] = raw_off - aln_off;
                            bm_flag[sl] = is_last;
                            bm_sh_tm[sl] = 0u;
                            noc_async_read_set_trid(3u + sl);
                            noc_async_read(r_noc0 + aln_off, bmeta_base + (sl << 11), 256u);
                        }
                    } else {
                        uint32_t raw_off = BH_ROUTE_GRP_BYTES + bi * bmeta_bytes;
                        uint32_t aln_off = raw_off & ~63u;
                        bm_pad[sl] = raw_off - aln_off;
                        bm_flag[sl] = is_last;
                        bm_sh_tm[sl] = 0u;
                        noc_async_read_set_trid(3u + sl);
                        noc_async_read(r_noc0 + aln_off, bmeta_base + (sl << 11), 256u);
                    }
                    ++bm_m;
                    if (bm_m == b_cnt) {
                        bm_m = 0u;
                        ++bm_ji;
                    }
                    ++bm_asked;
                    rd_rdy = false;
                } else if (x_begun < bm_asked && (x_begun - x_got) < 2u &&
                           ncrisc_noc_read_with_transaction_id_flushed(noc_index, 3u + (x_begun & 1u))) {
                    uint32_t rm_ahead = (x_begun - x_got) + 1u;
                    if ((x_begun - out_done) < 4u &&
                        cb_pages_reservable_at_back(cb_rm, rm_ahead * 8u) &&
                        cb_pages_reservable_at_back(cb_jobs, rm_ahead)) {
                        uint32_t bsl = x_begun & 1u;
                        uint32_t j_addr = jobs_base + ((x_begun & 7u) << 7);
                        volatile uint32_t* jp = reinterpret_cast<volatile uint32_t*>(j_addr);
                        volatile uint16_t* wp = reinterpret_cast<volatile uint16_t*>(j_addr + 8u);
                        uint32_t dst_rm = rm_base + (bsl << 14);
                        invalidate_l1_cache();
                        if constexpr (has_sh != 0u) {
                            if ((bm_flag[bsl] & 2u) != 0u) {
                                uint32_t tm = bm_sh_tm[bsl];
                                if (tm >= mt) {
                                    tm = 0u;
                                }
                                uint32_t t0 = tm << 5;
                                uint32_t cnt = (t0 < m_tokens) ? (m_tokens - t0) : 0u;
                                if (cnt > 32u) {
                                    cnt = 32u;
                                }
                                jp[0] = bm_flag[bsl] & 1u;
                                jp[1] = cnt;
                                const uint16_t* rl_tile = reinterpret_cast<const uint16_t*>(bmeta_base + (bsl << 11));
                                for (uint32_t r = 0u; r < cnt; ++r) {
                                    wp[r] = v2_sigmoid_bf16(rl_tile[bh_tile_elem_off(r, 0u)]);
                                }
                                for (uint32_t r = cnt; r < 32u; ++r) {
                                    wp[r] = 0u;
                                }
                                { const uint32_t f = jp[17]; asm volatile("addi zero, %0, 0" :: "r"(f) : "memory"); }
                                uint32_t slot = (tm >= 104u) ? 1u : 0u;
                                uint32_t hid = (slot != 0u) ? (tm - 104u) : tm;
                                uint32_t src_addr = xh_base + (((slot << 3) + bank_id) << 14);
                                noc_async_read_set_trid(5u + bsl);
                                noc_async_read(get_noc_addr(hx[hid], hy[hid], src_addr), dst_rm, 16384u);
                                ++x_begun;
                                rd_rdy = false;
                                continue;
                            }
                        }
                        const BhBucketMeta* bm = reinterpret_cast<const BhBucketMeta*>(bmeta_base + (bsl << 11) + bm_pad[bsl]);
                        uint32_t cnt = bm->cnt;
                        if (cnt > 32u) {
                            cnt = 32u;
                        }
                        jp[0] = bm_flag[bsl] & 1u;
                        jp[1] = cnt;
                        for (uint32_t r = 0u; r < cnt; ++r) {
                            wp[r] = bm->wt_bf16[r];
                        }
                        for (uint32_t r = cnt; r < 32u; ++r) {
                            wp[r] = 0u;
                        }
                        { const uint32_t f = jp[17]; asm volatile("addi zero, %0, 0" :: "r"(f) : "memory"); }
                        noc_async_read_set_trid(5u + bsl);
                        for (uint32_t r = 0u; r < cnt; ++r) {
                            uint32_t tok = bm->tok[r];
                            if (tok >= max_tok) {
                                tok = 0u;
                            }
                            uint32_t tm = tok >> 5;
                            uint32_t tr = tok & 31u;
                            if (tm >= mt) {
                                tm = 0u;
                                tr = 0u;
                            }
                            uint32_t slot = (tm >= 104u) ? 1u : 0u;
                            uint32_t hid = (slot != 0u) ? (tm - 104u) : tm;
                            uint32_t src_addr = xh_base + (((slot << 3) + bank_id) << 14) + (tr << 9);
                            noc_async_read_one_packet(get_noc_addr(hx[hid], hy[hid], src_addr), dst_rm + (r << 9), 512u);
                        }
                        ++x_begun;
                        rd_rdy = false;
                    }
                }
            }
        }
    }

    noc_async_read_barrier();
    noc_async_read_set_trid(0u);
    noc_async_write_barrier();
    noc_async_atomic_barrier();
}
