#include <cstdint>
#include "api/dataflow/dataflow_api.h"

namespace {

constexpr uint32_t MWS_NUM_BANKS = 8u;
constexpr uint32_t MWS_CHANNEL = 3u;
constexpr uint32_t MWS_MAX_PKT = 8192u;

FORCE_INLINE void mws_w_fence(uint32_t addr) {
    const uint32_t v = *reinterpret_cast<const volatile uint32_t*>(addr);
    asm volatile("addi zero, %0, 0" :: "r"(v) : "memory");
}

FORCE_INLINE uint32_t mws_wall_clock() {
    return *reinterpret_cast<volatile tt_reg_ptr uint32_t*>(RISCV_DEBUG_REG_WALL_CLOCK_L);
}

struct MwsWTaken {
    uint32_t cb;
    uint32_t tiles;
    uint32_t times;
    uint16_t seen;

    MwsWTaken(uint32_t cb_idx, uint32_t step_tiles)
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
    constexpr uint32_t kt = get_compile_time_arg_val(0);
    constexpr uint32_t block = get_compile_time_arg_val(1);
    constexpr uint32_t rows = get_compile_time_arg_val(2);
    constexpr uint32_t columns = get_compile_time_arg_val(3);
    constexpr uint32_t turns = get_compile_time_arg_val(4);
    constexpr uint32_t passes = get_compile_time_arg_val(5);
    constexpr uint32_t hold = get_compile_time_arg_val(6);
    constexpr uint32_t mt = get_compile_time_arg_val(7);
    constexpr uint32_t nt = get_compile_time_arg_val(8);
    constexpr uint32_t sub_w = get_compile_time_arg_val(9);
    constexpr uint32_t b_tb = get_compile_time_arg_val(10);
    constexpr uint32_t c_tb = get_compile_time_arg_val(11);
    constexpr uint32_t act_mode = get_compile_time_arg_val(12);
    constexpr uint32_t pace = get_compile_time_arg_val(13);

    constexpr uint32_t blocks = kt / block;
    constexpr uint32_t weights = block * columns;
    constexpr uint32_t w_bytes = weights * b_tb;
    constexpr uint32_t loads = passes * blocks;
    constexpr uint32_t out_cols = (act_mode == 2u) ? (columns >> 1) : columns;
    constexpr uint32_t out_tiles = rows * out_cols;
    constexpr uint32_t all_out = passes * turns;
    constexpr uint32_t nt_out = (act_mode == 2u) ? (nt >> 1) : nt;
    constexpr tt::CBIndex cb_w = tt::CBIndex::c_1;
    constexpr tt::CBIndex cb_y = tt::CBIndex::c_16;

    if (loads == 0u || mt == 0u) {
        return;
    }

    const uint32_t worker_id = get_arg_val<uint32_t>(0);
    const uint32_t group_id = get_arg_val<uint32_t>(1);
    const uint32_t fed = get_arg_val<uint32_t>(2);
    const uint32_t feeds = get_arg_val<uint32_t>(3);
    const uint32_t prev_x = get_arg_val<uint32_t>(4);
    const uint32_t prev_y = get_arg_val<uint32_t>(5);
    const uint32_t next_x = get_arg_val<uint32_t>(6);
    const uint32_t next_y = get_arg_val<uint32_t>(7);
    const uint32_t sem_given_id = get_arg_val<uint32_t>(8);
    const uint32_t sem_used_id = get_arg_val<uint32_t>(9);
    const uint32_t b_addr = get_arg_val<uint32_t>(10);
    const uint32_t c0_addr = get_arg_val<uint32_t>(11);
    const uint32_t c1_addr = get_arg_val<uint32_t>(12);
    const uint32_t c2_addr = get_arg_val<uint32_t>(13);
    const uint32_t c3_addr = get_arg_val<uint32_t>(14);
    const uint32_t cut1 = get_arg_val<uint32_t>(15);
    const uint32_t cut2 = get_arg_val<uint32_t>(16);
    const uint32_t cut3 = get_arg_val<uint32_t>(17);
    const uint32_t nt1 = get_arg_val<uint32_t>(18);
    const uint32_t nt2 = get_arg_val<uint32_t>(19);
    const uint32_t nt3 = get_arg_val<uint32_t>(20);

    uint32_t b_start_n[8];
    for (uint32_t i = 0u; i < 4u; ++i) {
        const uint32_t pk = get_arg_val<uint32_t>(21u + i);
        b_start_n[i * 2u] = pk & 0xFFFFu;
        b_start_n[i * 2u + 1u] = pk >> 16;
    }

    const uint32_t given_addr = get_semaphore(sem_given_id);
    const uint32_t used_addr = get_semaphore(sem_used_id);
    volatile tt_l1_ptr uint32_t* given_ptr = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(given_addr);
    volatile tt_l1_ptr uint32_t* used_ptr = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(used_addr);
    const uint64_t prev_used_noc = (fed != 0u) ? get_noc_addr(prev_x, prev_y, used_addr) : 0ULL;
    const uint64_t next_given_noc = (feeds != 0u) ? get_noc_addr(next_x, next_y, given_addr) : 0ULL;

    const uint32_t w_base = get_write_ptr(cb_w);
    uint64_t door[MWS_NUM_BANKS];
    if (fed == 0u) {
        for (uint32_t b = 0u; b < MWS_NUM_BANKS; ++b) {
            door[b] = get_noc_addr_from_bank_id<true>(b, b_addr);
        }
    }

    const uint32_t row_base = group_id * turns * rows;

    MwsWTaken w_taken(cb_w, weights);
    uint32_t w_asked = 0u;
    uint32_t w_came = 0u;
    uint32_t w_gone = 0u;
    uint32_t w_due = mws_wall_clock();
    uint32_t y_gone = 0u;

    auto ask_weights = [&]() {
        const uint32_t pass = w_asked / blocks;
        const uint32_t from_k = (w_asked % blocks) * block;
        const uint32_t col_begin = (worker_id * passes + pass) * columns;
        const uint32_t to = w_base + (w_asked % hold) * w_bytes;
        const uint32_t trid = 1u + (w_asked % 12u);
        noc_async_read_set_trid(trid);
        for (uint32_t c = 0u; c < columns;) {
            const uint32_t col = col_begin + c;
            if (col >= nt) {
                const uint32_t n = columns - c;
                const uint32_t n_words = (n * b_tb) >> 2;
                uint32_t last_z = to;
                for (uint32_t k_rel = 0u; k_rel < block; ++k_rel) {
                    uint32_t dst_l1 = to + (k_rel * columns + c) * b_tb;
                    uint32_t* zp = reinterpret_cast<uint32_t*>(dst_l1);
                    for (uint32_t z = 0u; z < n_words; ++z) {
                        zp[z] = 0u;
                    }
                    last_z = dst_l1 + n * b_tb - 4u;
                }
                mws_w_fence(last_z);
                c += n;
                continue;
            }
            uint32_t bank_id = 0u;
            for (uint32_t b = 1u; b < MWS_NUM_BANKS; ++b) {
                if (col >= b_start_n[b]) {
                    bank_id = b;
                } else {
                    break;
                }
            }
            const uint32_t local_col = col - b_start_n[bank_id];
            const uint32_t nb = local_col / sub_w;
            const uint32_t wi = local_col - nb * sub_w;
            const uint32_t blk_start = b_start_n[bank_id] + nb * sub_w;
            const uint32_t cur_w = (blk_start + sub_w <= nt) ? sub_w : (nt - blk_start);
            uint32_t n = cur_w - wi;
            if (n > columns - c) {
                n = columns - c;
            }
            const uint32_t nb_base = (local_col - wi) * kt * b_tb;
            const uint64_t bank_noc = door[bank_id];
            if (n == columns && n == cur_w) {
                const uint32_t src_base = nb_base + from_k * columns * b_tb;
                for (uint32_t off = 0u; off < w_bytes; off += MWS_MAX_PKT) {
                    const uint32_t chunk = (w_bytes - off < MWS_MAX_PKT) ? (w_bytes - off) : MWS_MAX_PKT;
                    noc_async_read_one_packet(bank_noc + src_base + off, to + off, chunk);
                }
            } else {
                const uint32_t seg_bytes = n * b_tb;
                for (uint32_t k_rel = 0u; k_rel < block; ++k_rel) {
                    const uint32_t src_off = nb_base + ((from_k + k_rel) * cur_w + wi) * b_tb;
                    const uint32_t dst_l1 = to + (k_rel * columns + c) * b_tb;
                    noc_async_read_one_packet(bank_noc + src_off, dst_l1, seg_bytes);
                }
            }
            c += n;
        }
        ++w_asked;
    };

    while (w_gone < loads || y_gone < all_out) {
        invalidate_l1_cache();

        uint32_t used = w_taken.now();
        if (feeds != 0u) {
            const uint32_t downstream = *used_ptr;
            if (downstream < used) {
                used = downstream;
            }
        }
        if (fed != 0u && used > w_gone) {
            noc_semaphore_inc(prev_used_noc, used - w_gone);
        }
        w_gone = used;

        bool rd_rdy = (fed == 0u) ? noc_cmd_buf_ready(noc_index, read_cmd_buf) : false;
        const uint32_t now_clk = (fed == 0u) ? mws_wall_clock() : 0u;
        if (fed == 0u && rd_rdy && w_asked < loads && (w_asked - w_came) < 2u &&
            (w_asked - w_gone) < hold && static_cast<int32_t>(now_clk - w_due) >= 0) {
            ask_weights();
            w_due += pace;
            rd_rdy = false;
        }

        const bool w_ready = (fed != 0u)
            ? (w_came < *given_ptr)
            : (rd_rdy && w_came < w_asked &&
               ncrisc_noc_read_with_transaction_id_flushed(noc_index, 1u + (w_came % 12u)));
        if (w_ready) {
            const uint32_t from = w_base + (w_came % hold) * w_bytes;
            if (feeds != 0u) {
                for (uint32_t off = 0u; off < w_bytes; off += MWS_MAX_PKT) {
                    const uint32_t chunk = (w_bytes - off < MWS_MAX_PKT) ? (w_bytes - off) : MWS_MAX_PKT;
                    noc_async_write_one_packet(from + off, get_noc_addr(next_x, next_y, from + off), chunk, noc_index, MWS_CHANNEL);
                }
            }
            cb_push_back(cb_w, weights);
            if (feeds != 0u) {
                noc_async_write_barrier();
                noc_semaphore_inc(next_given_noc, 1u);
            }
            ++w_came;
        }

        if (y_gone < all_out && cb_pages_available_at_front(cb_y, out_tiles)) {
            const uint32_t pass = y_gone / turns;
            const uint32_t turn = y_gone % turns;
            const uint32_t row0 = row_base + turn * rows;
            const uint32_t col0 = (worker_id * passes + pass) * out_cols;
            uint32_t from = get_read_ptr(cb_y);
            for (uint32_t r = 0u; r < rows; ++r) {
                const uint32_t row = row0 + r;
                for (uint32_t c = 0u; c < out_cols; ++c, from += c_tb) {
                    const uint32_t col = col0 + c;
                    if (row < mt && col < nt_out) {
                        if constexpr (act_mode == 1u) {
                            uint32_t tile = 0u;
                            uint32_t dst_base = c0_addr;
                            if (col < cut1) {
                                tile = row * cut1 + col;
                                dst_base = c0_addr;
                            } else if (col < cut2) {
                                tile = row * nt1 + (col - cut1);
                                dst_base = c1_addr;
                            } else if (col < cut3) {
                                tile = row * nt2 + (col - cut2);
                                dst_base = c2_addr;
                            } else {
                                tile = row * nt3 + (col - cut3);
                                dst_base = c3_addr;
                            }
                            const uint64_t dst = get_noc_addr_from_bank_id<true>(tile & 7u, dst_base + (tile >> 3) * c_tb);
                            noc_async_write_one_packet(from, dst, c_tb, noc_index, MWS_CHANNEL);
                        } else {
                            const uint32_t tile = row * nt_out + col;
                            const uint64_t dst = get_noc_addr_from_bank_id<true>(tile & 7u, c0_addr + (tile >> 3) * c_tb);
                            noc_async_write_one_packet(from, dst, c_tb, noc_index, MWS_CHANNEL);
                        }
                    }
                }
            }
            noc_async_writes_flushed();
            cb_pop_front(cb_y, out_tiles);
            ++y_gone;
        }
    }

    if (fed == 0u) {
        noc_async_read_barrier();
        while (!noc_cmd_buf_ready(noc_index, read_cmd_buf)) {}
        noc_async_read_set_trid(0u);
    }
    noc_async_write_barrier();
    noc_async_atomic_barrier();

    if (fed != 0u) {
        *given_ptr = 0u;
        mws_w_fence(given_addr);
    }
    if (feeds != 0u) {
        *given_ptr = 0u;
        *used_ptr = 0u;
        mws_w_fence(used_addr);
    }
}
