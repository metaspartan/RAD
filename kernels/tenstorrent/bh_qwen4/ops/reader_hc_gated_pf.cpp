#include <cstdint>
#include "api/dataflow/dataflow_api.h"

namespace {

constexpr uint32_t STREAMS = 4u;
constexpr uint32_t PAGES = 256u;
constexpr uint32_t TOGETHER = 8u;

constexpr uint32_t CB_H = tt::CBIndex::c_0;
constexpr uint32_t CB_Y = tt::CBIndex::c_1;
constexpr uint32_t CB_TAKE = tt::CBIndex::c_2;
constexpr uint32_t CB_DOWN = tt::CBIndex::c_3;
constexpr uint32_t CB_INJECT = tt::CBIndex::c_4;
constexpr uint32_t CB_UP = tt::CBIndex::c_5;
constexpr uint32_t CB_SCALE = tt::CBIndex::c_6;
constexpr uint32_t CB_SHARES = tt::CBIndex::c_7;
constexpr uint32_t CB_FACTORS = tt::CBIndex::c_8;
constexpr uint32_t CB_Z = tt::CBIndex::c_9;
constexpr uint32_t CB_RL = tt::CBIndex::c_11;
constexpr uint32_t CB_COL_PACK = tt::CBIndex::c_15;
constexpr uint32_t CB_SQUARES = tt::CBIndex::c_18;
constexpr uint32_t CB_PARTS = tt::CBIndex::c_19;
constexpr uint32_t CB_INVERSE = tt::CBIndex::c_20;
constexpr uint32_t CB_MIXED = tt::CBIndex::c_21;

enum : uint32_t {
    TRID_WEIGHTS = 1u,
    TRID_SHARES = 2u,
    TRID_FACTORS = 3u,
    TRID_Z = 4u,
    TRID_ROWS = 5u
};

FORCE_INLINE uint64_t core_noc_addr(uint32_t xy, uint32_t l1_addr) {
    return get_noc_addr(xy >> 8, xy & 0xFFu, l1_addr);
}

FORCE_INLINE uint64_t col_mcast_addr(uint32_t top_xy, uint32_t bot_xy, uint32_t l1_addr) {
    uint32_t tx = top_xy >> 8;
    uint32_t ty = top_xy & 0xFFu;
    uint32_t bx = bot_xy >> 8;
    uint32_t by = bot_xy & 0xFFu;
    return (noc_index == 0u) ? get_noc_multicast_addr(tx, ty, bx, by, l1_addr)
                             : get_noc_multicast_addr(bx, by, tx, ty, l1_addr);
}

FORCE_INLINE void mcast_ring_write(uint32_t src, uint64_t dst, uint32_t bytes, uint32_t dests) {
    ncrisc_noc_fast_write_any_len<noc_mode>(
        noc_index, write_cmd_buf, src, dst, bytes,
        NOC_MULTICAST_WRITE_VC, true, false, dests, false
    );
}

FORCE_INLINE void ask_trid(uint32_t trid) {
    noc_async_read_set_trid(trid);
}

FORCE_INLINE bool trid_arrived(uint32_t trid) {
    return noc_cmd_buf_ready(noc_index, read_cmd_buf) &&
           ncrisc_noc_read_with_transaction_id_flushed(noc_index, trid);
}

FORCE_INLINE bool cb_has_more(uint32_t cb, uint32_t before, uint32_t count) {
    return cb_pages_available_at_front(cb, before + count);
}

FORCE_INLINE void tell_byte(uint32_t xy, const uint32_t sem_addrs[4], uint32_t idx) {
    noc_semaphore_inc(core_noc_addr(xy, sem_addrs[idx >> 2]), 1u << ((idx & 3u) << 3));
}

FORCE_INLINE bool all_told(const uint32_t sem_addrs[4], uint32_t first_idx, uint32_t last_idx, uint32_t row) {
    for (uint32_t i = first_idx; i <= last_idx; ++i) {
        volatile tt_l1_ptr uint32_t* p = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(sem_addrs[i >> 2]);
        uint32_t v = (*p >> ((i & 3u) << 3)) & 0xFFu;
        if (v <= row) {
            return false;
        }
    }
    return true;
}

}

void kernel_main() {
    constexpr uint32_t parts = get_compile_time_arg_val(0);
    constexpr uint32_t rank = get_compile_time_arg_val(1);
    constexpr uint32_t tall = get_compile_time_arg_val(2);
    constexpr uint32_t wide = get_compile_time_arg_val(3);
    constexpr uint32_t high = get_compile_time_arg_val(4);
    constexpr uint32_t update_mode = get_compile_time_arg_val(5);
    constexpr uint32_t ys = get_compile_time_arg_val(6);
    constexpr uint32_t reads = get_compile_time_arg_val(7);
    constexpr uint32_t takes = get_compile_time_arg_val(8);
    constexpr uint32_t has_sh_gated = get_compile_time_arg_val(9);
    constexpr uint32_t early = get_compile_time_arg_val(10);
    constexpr uint32_t group = get_compile_time_arg_val(11);
    constexpr uint32_t groups = get_compile_time_arg_val(12);
    constexpr uint32_t router_nt = get_compile_time_arg_val(13);

    constexpr bool adds = (update_mode == 1u);
    constexpr bool begins = (update_mode == 2u);
    constexpr uint32_t sums = rank + takes;
    constexpr uint32_t take_cnt = (has_sh_gated != 0u) ? (ys - 1u) : ys;

    constexpr auto s_h_args = TensorAccessorArgs<14>();
    constexpr auto s_y0_args = TensorAccessorArgs<s_h_args.next_compile_time_args_offset()>();
    constexpr auto s_y1_args = TensorAccessorArgs<s_y0_args.next_compile_time_args_offset()>();
    constexpr auto s_y2_args = TensorAccessorArgs<s_y1_args.next_compile_time_args_offset()>();
    constexpr auto s_take0_args = TensorAccessorArgs<s_y2_args.next_compile_time_args_offset()>();
    constexpr auto s_take1_args = TensorAccessorArgs<s_take0_args.next_compile_time_args_offset()>();
    constexpr auto s_rl_args = TensorAccessorArgs<s_take1_args.next_compile_time_args_offset()>();
    constexpr auto s_down_args = TensorAccessorArgs<s_rl_args.next_compile_time_args_offset()>();
    constexpr auto s_inj_args = TensorAccessorArgs<s_down_args.next_compile_time_args_offset()>();
    constexpr auto s_scale_args = TensorAccessorArgs<s_inj_args.next_compile_time_args_offset()>();

    const uint32_t line = get_arg_val<uint32_t>(0);
    const uint32_t column = get_arg_val<uint32_t>(1);
    const uint32_t st_in_addr = get_arg_val<uint32_t>(2);
    const uint32_t y0_addr = get_arg_val<uint32_t>(3);
    const uint32_t y1_addr = get_arg_val<uint32_t>(4);
    const uint32_t y2_addr = get_arg_val<uint32_t>(5);
    const uint32_t take0_addr = get_arg_val<uint32_t>(6);
    const uint32_t take1_addr = get_arg_val<uint32_t>(7);
    const uint32_t rl_addr = get_arg_val<uint32_t>(8);
    const uint32_t down_addr = get_arg_val<uint32_t>(9);
    const uint32_t inj_addr = get_arg_val<uint32_t>(10);
    const uint32_t up_addr = get_arg_val<uint32_t>(11);
    const uint32_t scale_addr = get_arg_val<uint32_t>(12);

    const uint32_t sem_weights_addr = get_semaphore(get_arg_val<uint32_t>(13));
    uint32_t sem_sq_addrs[4];
    uint32_t sem_pt_addrs[4];
    uint32_t sem_sm_addrs[4];
    for (uint32_t k = 0u; k < 4u; ++k) {
        sem_sq_addrs[k] = get_semaphore(get_arg_val<uint32_t>(14u + k));
        sem_pt_addrs[k] = get_semaphore(get_arg_val<uint32_t>(18u + k));
        sem_sm_addrs[k] = get_semaphore(get_arg_val<uint32_t>(22u + k));
    }
    const uint32_t sem_done_addr = get_semaphore(get_arg_val<uint32_t>(26));

    const uint32_t col_top_xy = get_arg_val<uint32_t>(27);
    const uint32_t col_bot_xy = get_arg_val<uint32_t>(28);
    uint32_t line_xy[16];
    for (uint32_t c = 0u; c < wide; ++c) {
        line_xy[c] = get_arg_val<uint32_t>(29u + c);
    }
    uint32_t col_xy[16];
    for (uint32_t l = 0u; l < high; ++l) {
        col_xy[l] = get_arg_val<uint32_t>(29u + wide + l);
    }

    const uint32_t first = (column * parts) / wide;
    const uint32_t places = ((column + 1u) * parts) / wide - first;
    const uint32_t start = (line * tall) / high;
    const uint32_t rows = ((line + 1u) * tall) / high - start;

    const uint32_t y_tb = (ys != 0u) ? get_tile_size(CB_Y) : 2048u;
    const uint32_t down_tb = (reads != 0u) ? get_tile_size(CB_DOWN) : 1088u;
    const uint32_t up_tb = (reads != 0u) ? get_tile_size(CB_UP) : 1088u;

    const auto s_h = TensorAccessor(s_h_args, st_in_addr, 2048u);
    const auto s_y0 = TensorAccessor(s_y0_args, y0_addr, y_tb);
    const auto s_y1 = TensorAccessor(s_y1_args, y1_addr, y_tb);
    const auto s_y2 = TensorAccessor(s_y2_args, y2_addr, y_tb);
    const auto s_take0 = TensorAccessor(s_take0_args, take0_addr, 4096u);
    const auto s_take1 = TensorAccessor(s_take1_args, take1_addr, 4096u);
    const auto s_rl = TensorAccessor(s_rl_args, rl_addr, 2048u);
    const auto s_down = TensorAccessor(s_down_args, down_addr, TOGETHER * down_tb);
    const auto s_inj = TensorAccessor(s_inj_args, inj_addr, STREAMS * down_tb);
    const auto s_scale = TensorAccessor(s_scale_args, scale_addr, 2048u);

    if constexpr (reads != 0u) {
        cb_reserve_back(CB_COL_PACK, 4u);
        const uint32_t l_cp = get_write_ptr(CB_COL_PACK);
        uint32_t* cp32 = reinterpret_cast<uint32_t*>(l_cp);
        for (uint32_t i = 0u; i < 4u * 512u; ++i) {
            cp32[i] = 0u;
        }
        for (uint32_t s = 0u; s < STREAMS; ++s) {
            uint16_t* tp = reinterpret_cast<uint16_t*>(l_cp + (s << 11));
            for (uint32_t r = 0u; r < 32u; ++r) {
                uint32_t off = ((r >> 4) << 9) + ((r & 15u) << 4) + (s << 2);
                tp[off] = 0x3F80u;
            }
        }
        const uint32_t fence_cp = *reinterpret_cast<const volatile uint32_t*>(l_cp + 4u * 2048u - 4u);
        asm volatile("addi zero, %0, 0" :: "r"(fence_cp) : "memory");
        cb_push_back(CB_COL_PACK, 4u);
    }

    constexpr uint32_t each_w = (rank * STREAMS) / TOGETHER;
    struct MatrixSpec {
        uint32_t kind;
        uint32_t cb;
        uint32_t tiles;
        uint32_t each;
    };
    constexpr MatrixSpec matrices[4] = {
        {0u, CB_DOWN, TOGETHER, each_w},
        {1u, CB_INJECT, STREAMS, takes},
        {2u, CB_UP, TOGETHER, each_w},
        {3u, CB_SCALE, 1u, STREAMS}
    };

    const auto my_pages = [&](auto f) {
        const uint32_t all_p = places * (2u * each_w + takes + STREAMS);
        const uint32_t begin_p = (line * all_p) / high;
        const uint32_t end_p = ((line + 1u) * all_p) / high;
        uint32_t before_p = 0u;
        for (uint32_t mi = 0u; mi < 4u; ++mi) {
            const MatrixSpec& m = matrices[mi];
            const uint32_t n_p = places * m.each;
            const uint32_t a_p = (begin_p > before_p) ? (begin_p - before_p) : 0u;
            const uint32_t b_p = (end_p > before_p) ? (((end_p - before_p) < n_p) ? (end_p - before_p) : n_p) : 0u;
            if (a_p < b_p) {
                f(m, a_p, b_p - a_p);
            }
            before_p += n_p;
        }
    };

    enum : uint32_t { W_WANTED = 0u, W_COMING = 1u, W_GOING = 2u, W_SENT = 3u };
    uint32_t weights_state = (reads != 0u) ? W_WANTED : W_SENT;
    bool all_weights = (reads == 0u);

    const uint32_t squares_at = (reads != 0u) ? get_read_ptr(CB_SQUARES) : 0u;
    const uint32_t inverse_at = (reads != 0u) ? get_read_ptr(CB_INVERSE) : 0u;
    const uint32_t parts_at = (reads != 0u) ? get_read_ptr(CB_PARTS) : 0u;
    const uint32_t mixed_at = (reads != 0u) ? get_read_ptr(CB_MIXED) : 0u;
    const bool first_sum = (column == 0u);
    const bool any_sum = (reads != 0u) && (column <= sums);
    const bool is_inject_col = (takes != 0u) && (column == sums);

    constexpr uint32_t of_streams = begins ? 0u : STREAMS;
    const uint32_t pages_of_row = places * (of_streams + ys) + (adds ? take_cnt : 0u) + has_sh_gated;
    const uint32_t groups_of_row = (pages_of_row + group - 1u) / group;
    const uint32_t h_at = begins ? 0u : get_write_ptr(CB_H);
    const uint32_t y_at = (ys != 0u) ? get_write_ptr(CB_Y) : 0u;
    const uint32_t take_at = adds ? get_write_ptr(CB_TAKE) : 0u;
    const uint32_t rl_at = (has_sh_gated != 0u) ? get_write_ptr(CB_RL) : 0u;

    const auto ask_for_page = [&](uint32_t t, uint32_t i) {
        const uint32_t row = start + t;
        const uint32_t slot = t % early;
        if (i < places * of_streams) {
            const uint32_t s = i / places;
            const uint32_t c = i % places;
            const uint32_t page_id = (row * STREAMS + s) * parts + first + c;
            noc_async_read(s_h.get_noc_addr(page_id), h_at + 2048u * (slot * STREAMS * places + STREAMS * c + s), 2048u);
        } else if (i < places * (of_streams + ys)) {
            const uint32_t yi = i - places * of_streams;
            const uint32_t j = yi / places;
            const uint32_t c = yi % places;
            const uint32_t page_id = row * parts + first + c;
            const uint32_t dst = y_at + y_tb * ((slot * ys + j) * places + c);
            if (j == 0u) {
                noc_async_read(s_y0.get_noc_addr(page_id), dst, y_tb);
            } else if (j == 1u) {
                noc_async_read(s_y1.get_noc_addr(page_id), dst, y_tb);
            } else {
                noc_async_read(s_y2.get_noc_addr(page_id), dst, y_tb);
            }
        } else if (i < places * (of_streams + ys) + (adds ? take_cnt : 0u)) {
            const uint32_t j = i - places * (of_streams + ys);
            const uint32_t dst = take_at + 4096u * (slot * take_cnt + j);
            if (j == 0u) {
                noc_async_read(s_take0.get_noc_addr(row), dst, 4096u);
            } else {
                noc_async_read(s_take1.get_noc_addr(row), dst, 4096u);
            }
        } else {
            noc_async_read(s_rl.get_noc_addr(row * router_nt + 8u), rl_at + 2048u * slot, 2048u);
        }
    };

    uint32_t asked_groups = 0u;
    uint32_t landed = 0u;
    uint32_t there = 0u;
    uint32_t squares = 0u;
    uint32_t shares = 0u;
    uint32_t results = 0u;
    uint32_t factors = 0u;
    uint32_t given = 0u;
    uint32_t mixes = 0u;
    bool some_shares = false;
    bool some_factors = false;
    bool some_z = false;

    const uint32_t sum_rows = any_sum ? rows : 0u;
    const uint32_t results_of_all = (any_sum && !is_inject_col) ? rows : 0u;
    const uint32_t rows_read = (reads != 0u) ? rows : 0u;

    const auto room_for = [&](uint32_t t) -> bool {
        const uint32_t ahead = t - there + 1u;
        return (begins || cb_pages_reservable_at_back(CB_H, ahead * STREAMS * places)) &&
               (ys == 0u || cb_pages_reservable_at_back(CB_Y, ahead * ys * places)) &&
               (!adds || cb_pages_reservable_at_back(CB_TAKE, ahead * take_cnt * PAGES)) &&
               (has_sh_gated == 0u || cb_pages_reservable_at_back(CB_RL, ahead));
    };

    volatile tt_l1_ptr uint32_t* sem_w_ptr = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(sem_weights_addr);

    while (there < rows || !all_weights || shares < sum_rows || results < results_of_all || mixes < rows_read) {
        invalidate_l1_cache();

        if constexpr (reads != 0u) {
            if (weights_state == W_WANTED && asked_groups >= groups_of_row) {
                ask_trid(TRID_WEIGHTS);
                my_pages([&](const MatrixSpec& m, uint32_t a, uint32_t n) {
                    const uint32_t bytes = m.tiles * get_tile_size(m.cb);
                    const uint32_t base_l1 = get_write_ptr(m.cb);
                    if (m.kind == 0u) {
                        for (uint32_t i = a; i < a + n; ++i) {
                            noc_async_read(s_down.get_noc_addr(first * each_w + i), base_l1 + i * bytes, bytes);
                        }
                    } else if (m.kind == 1u) {
                        for (uint32_t i = a; i < a + n; ++i) {
                            noc_async_read(s_inj.get_noc_addr(first + i), base_l1 + i * bytes, bytes);
                        }
                    } else if (m.kind == 2u) {
                        for (uint32_t i = a; i < a + n; ++i) {
                            const uint32_t c = i / each_w;
                            const uint32_t sub = i % each_w;
                            const uint32_t td = first + c;
                            const uint32_t bank_id = td >> 3;
                            const uint32_t boff = ((td & 7u) * 32u + sub * TOGETHER) * up_tb;
                            noc_async_read(get_noc_addr_from_bank_id<true>(bank_id, up_addr + boff), base_l1 + i * bytes, bytes);
                        }
                    } else {
                        for (uint32_t i = a; i < a + n; ++i) {
                            const uint32_t c = i / STREAMS;
                            const uint32_t s = i % STREAMS;
                            const uint32_t td = first + c;
                            noc_async_read(s_scale.get_noc_addr(s * parts + td), base_l1 + i * bytes, bytes);
                        }
                    }
                });
                weights_state = W_COMING;
            } else if (weights_state == W_COMING && trid_arrived(TRID_WEIGHTS)) {
                if constexpr (high > 1u) {
                    my_pages([&](const MatrixSpec& m, uint32_t a, uint32_t n) {
                        const uint32_t bytes = m.tiles * get_tile_size(m.cb);
                        const uint32_t from = get_write_ptr(m.cb) + a * bytes;
                        mcast_ring_write(from, col_mcast_addr(col_top_xy, col_bot_xy, from), n * bytes, high - 1u);
                    });
                }
                weights_state = W_GOING;
            } else if (weights_state == W_GOING && ncrisc_noc_nonposted_writes_flushed(noc_index)) {
                for (uint32_t l = 0u; l < high; ++l) {
                    noc_semaphore_inc(core_noc_addr(col_xy[l], sem_weights_addr), 1u);
                }
                weights_state = W_SENT;
            }

            if (!all_weights && *sem_w_ptr == high) {
                *sem_w_ptr = 0u;
                { const uint32_t f = *sem_w_ptr; asm volatile("addi zero, %0, 0" :: "r"(f) : "memory"); }
                for (uint32_t mi = 0u; mi < 4u; ++mi) {
                    const MatrixSpec& m = matrices[mi];
                    if (m.each != 0u) {
                        cb_push_back(m.cb, places * m.each * m.tiles);
                    }
                }
                all_weights = true;
            }
        }

        if (landed < asked_groups && trid_arrived(TRID_ROWS + (landed % groups))) {
            ++landed;
            if ((landed % groups_of_row) == 0u) {
                if constexpr (!begins) {
                    cb_push_back(CB_H, STREAMS * places);
                }
                if constexpr (ys != 0u) {
                    cb_push_back(CB_Y, ys * places);
                }
                if constexpr (adds) {
                    cb_push_back(CB_TAKE, take_cnt * PAGES);
                }
                if constexpr (has_sh_gated != 0u) {
                    cb_push_back(CB_RL, 1u);
                }
                ++there;
            }
        }

        if (asked_groups < (all_weights ? rows : 1u) * groups_of_row && (asked_groups - landed) < groups) {
            const uint32_t t = asked_groups / groups_of_row;
            const uint32_t g = asked_groups % groups_of_row;
            if (g != 0u || room_for(t)) {
                ask_trid(TRID_ROWS + (asked_groups % groups));
                for (uint32_t p = g * group; p < (g + 1u) * group && p < pages_of_row; ++p) {
                    ask_for_page(t, p);
                }
                ++asked_groups;
            }
        }

        if constexpr (reads == 0u) {
            continue;
        }

        if (squares < rows && cb_has_more(CB_SQUARES, squares - factors - (some_factors ? 1u : 0u), 1u)) {
            tell_byte(line_xy[0], sem_sq_addrs, column);
            ++squares;
        }
        if (some_factors) {
            if (trid_arrived(TRID_FACTORS)) {
                cb_push_back(CB_FACTORS, PAGES);
                some_factors = false;
                ++factors;
            }
        } else if (factors < rows && all_told(sem_sm_addrs, 0u, 0u, factors) && cb_pages_reservable_at_back(CB_FACTORS, PAGES)) {
            cb_reserve_back(CB_FACTORS, PAGES);
            ask_trid(TRID_FACTORS);
            noc_async_read(core_noc_addr(line_xy[0], inverse_at + (factors & 1u) * 4096u), get_write_ptr(CB_FACTORS), 4096u);
            cb_pop_front(CB_SQUARES, 1u);
            some_factors = true;
        }

        if (given < rows && cb_has_more(CB_PARTS, (given - mixes - (some_z ? 1u : 0u)) * sums, sums)) {
            for (uint32_t q = 1u; q <= sums; ++q) {
                tell_byte(line_xy[q], sem_pt_addrs, column);
            }
            ++given;
        }
        if (some_z) {
            if (trid_arrived(TRID_Z)) {
                cb_push_back(CB_Z, rank);
                some_z = false;
                ++mixes;
            }
        } else if (mixes < rows && all_told(sem_sm_addrs, 1u, sums, mixes) && cb_pages_reservable_at_back(CB_Z, rank)) {
            cb_reserve_back(CB_Z, rank);
            ask_trid(TRID_Z);
            const uint32_t z_dst = get_write_ptr(CB_Z);
            for (uint32_t q = 0u; q < rank; ++q) {
                noc_async_read(core_noc_addr(line_xy[1u + q], mixed_at + (mixes & 1u) * 2048u), z_dst + 2048u * q, 2048u);
            }
            cb_pop_front(CB_PARTS, sums);
            some_z = true;
        }

        if (!any_sum) {
            continue;
        }

        if (some_shares) {
            if (trid_arrived(TRID_SHARES)) {
                cb_push_back(CB_SHARES, wide);
                some_shares = false;
                if (is_inject_col) {
                    for (uint32_t i = 0u; i < wide; ++i) {
                        tell_byte(line_xy[i], sem_sm_addrs, column);
                    }
                }
                ++shares;
            }
        } else if (shares < rows &&
                   all_told(first_sum ? sem_sq_addrs : sem_pt_addrs, 0u, wide - 1u, shares) &&
                   cb_pages_reservable_at_back(CB_SHARES, wide)) {
            const uint32_t from = first_sum
                ? (squares_at + (shares & 1u) * 4096u)
                : (parts_at + ((shares & 1u) * sums + (column - 1u)) * 4096u);
            if (!is_inject_col && shares >= 2u) {
                cb_pop_front(first_sum ? CB_INVERSE : CB_MIXED, 1u);
            }
            cb_reserve_back(CB_SHARES, wide);
            ask_trid(TRID_SHARES);
            const uint32_t sh_dst = get_write_ptr(CB_SHARES);
            for (uint32_t i = 0u; i < wide; ++i) {
                noc_async_read(core_noc_addr(line_xy[i], from), sh_dst + 4096u * i, 4096u);
            }
            some_shares = true;
        }

        const uint32_t gone_res = shares + (some_shares ? 1u : 0u);
        const uint32_t popped_res = (gone_res > 2u) ? (gone_res - 2u) : 0u;
        if (results < results_of_all && cb_has_more(first_sum ? CB_INVERSE : CB_MIXED, results - popped_res, 1u)) {
            for (uint32_t i = 0u; i < wide; ++i) {
                tell_byte(line_xy[i], sem_sm_addrs, column);
            }
            ++results;
        }
    }

    ask_trid(0u);
    noc_async_read_barrier();
    noc_async_write_barrier();
    noc_async_atomic_barrier();

    if constexpr (reads != 0u) {
        volatile tt_l1_ptr uint32_t* sem_done_ptr = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(sem_done_addr);
        if (column == 0u) {
            noc_semaphore_wait(sem_done_ptr, wide - 1u);
            *sem_done_ptr = 0u;
            for (uint32_t k = 0u; k < 4u; ++k) {
                *reinterpret_cast<volatile tt_l1_ptr uint32_t*>(sem_sq_addrs[k]) = 0u;
                *reinterpret_cast<volatile tt_l1_ptr uint32_t*>(sem_pt_addrs[k]) = 0u;
                *reinterpret_cast<volatile tt_l1_ptr uint32_t*>(sem_sm_addrs[k]) = 0u;
            }
            { const uint32_t f = *sem_done_ptr; asm volatile("addi zero, %0, 0" :: "r"(f) : "memory"); }
            for (uint32_t ci = 1u; ci < wide; ++ci) {
                noc_semaphore_inc(core_noc_addr(line_xy[ci], sem_done_addr), 1u);
            }
            noc_async_atomic_barrier();
        } else {
            noc_semaphore_inc(core_noc_addr(line_xy[0], sem_done_addr), 1u);
            noc_async_atomic_barrier();
            noc_semaphore_wait(sem_done_ptr, 1u);
            *sem_done_ptr = 0u;
            for (uint32_t k = 0u; k < 4u; ++k) {
                *reinterpret_cast<volatile tt_l1_ptr uint32_t*>(sem_sq_addrs[k]) = 0u;
                *reinterpret_cast<volatile tt_l1_ptr uint32_t*>(sem_pt_addrs[k]) = 0u;
                *reinterpret_cast<volatile tt_l1_ptr uint32_t*>(sem_sm_addrs[k]) = 0u;
            }
            { const uint32_t f = *sem_done_ptr; asm volatile("addi zero, %0, 0" :: "r"(f) : "memory"); }
        }
    }
}
