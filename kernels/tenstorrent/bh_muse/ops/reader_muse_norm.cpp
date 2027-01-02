#include <cstdint>
#include "api/dataflow/dataflow_api.h"

void kernel_main() {
    constexpr uint32_t MODE = get_compile_time_arg_val(0);
    constexpr uint32_t N_PARTS = get_compile_time_arg_val(1);

    const uint32_t x_addr = get_arg_val<uint32_t>(0);
    const uint32_t d_addr = get_arg_val<uint32_t>(1);
    const uint32_t pw_addr = get_arg_val<uint32_t>(2);
    const uint32_t nw_addr = get_arg_val<uint32_t>(3);
    const uint32_t total_tiles = get_arg_val<uint32_t>(4);
    const uint32_t tm_start = get_arg_val<uint32_t>(5);
    const uint32_t tm_cnt = get_arg_val<uint32_t>(6);
    const uint32_t t_start = get_arg_val<uint32_t>(7);
    const uint32_t n_local = get_arg_val<uint32_t>(8);

    constexpr tt::CBIndex cb_x = tt::CBIndex::c_0;
    constexpr tt::CBIndex cb_d = tt::CBIndex::c_1;
    constexpr tt::CBIndex cb_pw = tt::CBIndex::c_2;
    constexpr tt::CBIndex cb_nw = tt::CBIndex::c_3;

    if (tm_cnt == 0u || n_local == 0u) {
        return;
    }

    uint64_t door[8];
    for (uint32_t b = 0u; b < 8u; ++b) {
        door[b] = get_noc_addr_from_bank_id<true>(b, 0u);
    }

    auto rd_tile = [&](uint32_t addr, uint32_t page, uint32_t l1_dst) {
        noc_async_read_one_packet(door[page & 7u] + addr + ((page >> 3) << 11), l1_dst, 2048u);
    };

    if constexpr (N_PARTS > 1u) {
        if constexpr (MODE != 0u) {
            cb_reserve_back(cb_pw, n_local);
            uint32_t l_pw = get_write_ptr(cb_pw);
            for (uint32_t t = 0u; t < n_local; ++t) {
                rd_tile(pw_addr, t_start + t, l_pw + (t << 11));
            }
        }
        cb_reserve_back(cb_nw, n_local);
        uint32_t l_nw = get_write_ptr(cb_nw);
        for (uint32_t t = 0u; t < n_local; ++t) {
            rd_tile(nw_addr, t_start + t, l_nw + (t << 11));
        }
        noc_async_read_barrier();
        if constexpr (MODE != 0u) {
            cb_push_back(cb_pw, n_local);
        }
        cb_push_back(cb_nw, n_local);
    }

    for (uint32_t m = 0u; m < tm_cnt; ++m) {
        uint32_t base = (tm_start + m) * total_tiles + t_start;
        if constexpr (MODE != 0u) {
            if constexpr (N_PARTS > 1u) {
                cb_reserve_back(cb_d, n_local);
                uint32_t l_d = get_write_ptr(cb_d);
                for (uint32_t t = 0u; t < n_local; ++t) {
                    rd_tile(d_addr, base + t, l_d + (t << 11));
                }
                noc_async_read_barrier();
                cb_push_back(cb_d, n_local);

                cb_reserve_back(cb_x, n_local);
                uint32_t l_x = get_write_ptr(cb_x);
                for (uint32_t t = 0u; t < n_local; ++t) {
                    rd_tile(x_addr, base + t, l_x + (t << 11));
                }
                noc_async_read_barrier();
                cb_push_back(cb_x, n_local);
            } else {
                cb_reserve_back(cb_d, n_local);
                uint32_t l_d = get_write_ptr(cb_d);
                for (uint32_t t = 0u; t < n_local; ++t) {
                    rd_tile(d_addr, base + t, l_d + (t << 11));
                }
                noc_async_read_barrier();
                cb_push_back(cb_d, n_local);

                for (uint32_t t0 = 0u; t0 < n_local; t0 += 16u) {
                    uint32_t cur = (t0 + 16u <= n_local) ? 16u : (n_local - t0);
                    cb_reserve_back(cb_pw, cur);
                    cb_reserve_back(cb_x, cur);
                    uint32_t l_pw = get_write_ptr(cb_pw);
                    uint32_t l_x = get_write_ptr(cb_x);
                    for (uint32_t j = 0u; j < cur; ++j) {
                        rd_tile(pw_addr, t_start + t0 + j, l_pw + (j << 11));
                        rd_tile(x_addr, base + t0 + j, l_x + (j << 11));
                    }
                    noc_async_read_barrier();
                    cb_push_back(cb_pw, cur);
                    cb_push_back(cb_x, cur);
                }

                for (uint32_t t0 = 0u; t0 < n_local; t0 += 16u) {
                    uint32_t cur = (t0 + 16u <= n_local) ? 16u : (n_local - t0);
                    cb_reserve_back(cb_nw, cur);
                    uint32_t l_nw = get_write_ptr(cb_nw);
                    for (uint32_t j = 0u; j < cur; ++j) {
                        rd_tile(nw_addr, t_start + t0 + j, l_nw + (j << 11));
                    }
                    noc_async_read_barrier();
                    cb_push_back(cb_nw, cur);
                }
            }
        } else {
            cb_reserve_back(cb_x, n_local);
            uint32_t l_x = get_write_ptr(cb_x);
            for (uint32_t t = 0u; t < n_local; ++t) {
                rd_tile(x_addr, base + t, l_x + (t << 11));
            }
            noc_async_read_barrier();
            cb_push_back(cb_x, n_local);
            if constexpr (N_PARTS <= 1u) {
                for (uint32_t t0 = 0u; t0 < n_local; t0 += 16u) {
                    uint32_t cur = (t0 + 16u <= n_local) ? 16u : (n_local - t0);
                    cb_reserve_back(cb_nw, cur);
                    uint32_t l_nw = get_write_ptr(cb_nw);
                    for (uint32_t j = 0u; j < cur; ++j) {
                        rd_tile(nw_addr, t_start + t0 + j, l_nw + (j << 11));
                    }
                    noc_async_read_barrier();
                    cb_push_back(cb_nw, cur);
                }
            }
        }
    }
}
