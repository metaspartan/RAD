#include <cstdint>
#include "api/dataflow/dataflow_api.h"

void kernel_main() {
    constexpr uint32_t MODE = get_compile_time_arg_val(0);
    constexpr uint32_t N_PARTS = get_compile_time_arg_val(1);
    constexpr auto s_x_args = TensorAccessorArgs<2>();
    constexpr auto s_d_args = TensorAccessorArgs<s_x_args.next_compile_time_args_offset()>();
    constexpr auto s_pw_args = TensorAccessorArgs<s_d_args.next_compile_time_args_offset()>();
    constexpr auto s_nw_args = TensorAccessorArgs<s_pw_args.next_compile_time_args_offset()>();

    const uint32_t x_addr = get_arg_val<uint32_t>(0);
    const uint32_t d_addr = get_arg_val<uint32_t>(1);
    const uint32_t pw_addr = get_arg_val<uint32_t>(2);
    const uint32_t nw_addr = get_arg_val<uint32_t>(3);
    const uint32_t total_tiles = get_arg_val<uint32_t>(4);
    const uint32_t tm_start = get_arg_val<uint32_t>(5);
    const uint32_t tm_cnt = get_arg_val<uint32_t>(6);
    const uint32_t t_start = get_arg_val<uint32_t>(7);
    const uint32_t n_local = get_arg_val<uint32_t>(8);

    const auto s_x = TensorAccessor(s_x_args, x_addr);
    const auto s_d = TensorAccessor(s_d_args, d_addr);
    const auto s_pw = TensorAccessor(s_pw_args, pw_addr);
    const auto s_nw = TensorAccessor(s_nw_args, nw_addr);

    constexpr tt::CBIndex cb_x = tt::CBIndex::c_0;
    constexpr tt::CBIndex cb_d = tt::CBIndex::c_1;
    constexpr tt::CBIndex cb_pw = tt::CBIndex::c_2;
    constexpr tt::CBIndex cb_nw = tt::CBIndex::c_3;

    if (tm_cnt == 0u || n_local == 0u) {
        return;
    }

    for (uint32_t m = 0u; m < tm_cnt; ++m) {
        uint32_t base = (tm_start + m) * total_tiles + t_start;
        if constexpr (MODE != 0u) {
            cb_reserve_back(cb_d, n_local);
            uint32_t l_d = get_write_ptr(cb_d);
            for (uint32_t t = 0u; t < n_local; ++t) {
                noc_async_read_page(base + t, s_d, l_d + (t << 11));
            }
            noc_async_read_barrier();
            cb_push_back(cb_d, n_local);

            if constexpr (N_PARTS > 1u) {
                cb_reserve_back(cb_pw, n_local);
                cb_reserve_back(cb_x, n_local);
                cb_reserve_back(cb_nw, n_local);
                uint32_t l_pw = get_write_ptr(cb_pw);
                uint32_t l_x = get_write_ptr(cb_x);
                uint32_t l_nw = get_write_ptr(cb_nw);
                for (uint32_t t = 0u; t < n_local; ++t) {
                    noc_async_read_page(t_start + t, s_pw, l_pw + (t << 11));
                    noc_async_read_page(base + t, s_x, l_x + (t << 11));
                    noc_async_read_page(t_start + t, s_nw, l_nw + (t << 11));
                }
                noc_async_read_barrier();
                cb_push_back(cb_pw, n_local);
                cb_push_back(cb_x, n_local);
                cb_push_back(cb_nw, n_local);
            } else {
                for (uint32_t t0 = 0u; t0 < n_local; t0 += 16u) {
                    uint32_t cur = (t0 + 16u <= n_local) ? 16u : (n_local - t0);
                    cb_reserve_back(cb_pw, cur);
                    cb_reserve_back(cb_x, cur);
                    uint32_t l_pw = get_write_ptr(cb_pw);
                    uint32_t l_x = get_write_ptr(cb_x);
                    for (uint32_t j = 0u; j < cur; ++j) {
                        noc_async_read_page(t_start + t0 + j, s_pw, l_pw + (j << 11));
                        noc_async_read_page(base + t0 + j, s_x, l_x + (j << 11));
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
                        noc_async_read_page(t_start + t0 + j, s_nw, l_nw + (j << 11));
                    }
                    noc_async_read_barrier();
                    cb_push_back(cb_nw, cur);
                }
            }
        } else {
            cb_reserve_back(cb_x, n_local);
            uint32_t l_x = get_write_ptr(cb_x);
            for (uint32_t t = 0u; t < n_local; ++t) {
                noc_async_read_page(base + t, s_x, l_x + (t << 11));
            }
            if constexpr (N_PARTS > 1u) {
                cb_reserve_back(cb_nw, n_local);
                uint32_t l_nw = get_write_ptr(cb_nw);
                for (uint32_t t = 0u; t < n_local; ++t) {
                    noc_async_read_page(t_start + t, s_nw, l_nw + (t << 11));
                }
                noc_async_read_barrier();
                cb_push_back(cb_x, n_local);
                cb_push_back(cb_nw, n_local);
            } else {
                noc_async_read_barrier();
                cb_push_back(cb_x, n_local);
                for (uint32_t t0 = 0u; t0 < n_local; t0 += 16u) {
                    uint32_t cur = (t0 + 16u <= n_local) ? 16u : (n_local - t0);
                    cb_reserve_back(cb_nw, cur);
                    uint32_t l_nw = get_write_ptr(cb_nw);
                    for (uint32_t j = 0u; j < cur; ++j) {
                        noc_async_read_page(t_start + t0 + j, s_nw, l_nw + (j << 11));
                    }
                    noc_async_read_barrier();
                    cb_push_back(cb_nw, cur);
                }
            }
        }
    }
}
