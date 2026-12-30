#include <cstdint>
#include "api/dataflow/dataflow_api.h"

static inline uint32_t tile_elem_off(uint32_t r, uint32_t c) {
    uint32_t face = ((r >> 4) << 1) | (c >> 4);
    return (face << 8) + ((r & 15u) << 4) + (c & 15u);
}

template <uint32_t MODE, uint32_t SUB>
static inline void run_hc_writer() {
    if constexpr (MODE == 0u) {
        constexpr uint32_t n_streams = get_compile_time_arg_val((MODE - 0u) + 1u);
        constexpr uint32_t n_tiles = get_compile_time_arg_val((MODE - 0u) + 2u);
        constexpr auto s_out_args = TensorAccessorArgs<(MODE - 0u) + 3u>();
        uint32_t out_addr = get_arg_val<uint32_t>(0);
        uint32_t start_work = get_arg_val<uint32_t>(1);
        uint32_t num_work = get_arg_val<uint32_t>(2);
        const auto s_out = TensorAccessor(s_out_args, out_addr);
        constexpr tt::CBIndex cb_out = tt::CBIndex::c_16;

        uint32_t end_work = start_work + num_work;
        for (uint32_t wid = start_work; wid < end_work; ++wid) {
            uint32_t tm = wid / n_streams;
            uint32_t st = wid % n_streams;
            uint32_t base = (tm * n_streams + st) * n_tiles;
            for (uint32_t ti = 0; ti < n_tiles; ti += 8u) {
                uint32_t cur = (ti + 8u <= n_tiles) ? 8u : (n_tiles - ti);
                cb_wait_front(cb_out, cur);
                uint32_t l_out = get_read_ptr(cb_out);
                for (uint32_t j = 0; j < cur; ++j) {
                    noc_async_write_page(base + ti + j, s_out, l_out + (j << 11));
                }
                noc_async_write_barrier();
                cb_pop_front(cb_out, cur);
            }
        }
    } else if constexpr (MODE == 1u) {
        constexpr auto s_act_args = TensorAccessorArgs<(MODE - 1u) + 1u>();
        constexpr auto s_ig_args = TensorAccessorArgs<s_act_args.next_compile_time_args_offset()>();
        uint32_t act_addr = get_arg_val<uint32_t>(0);
        uint32_t ig_addr = get_arg_val<uint32_t>(1);
        uint32_t start_tm = get_arg_val<uint32_t>(2);
        uint32_t num_tm = get_arg_val<uint32_t>(3);
        const auto s_act = TensorAccessor(s_act_args, act_addr);
        const auto s_ig = TensorAccessor(s_ig_args, ig_addr);
        constexpr tt::CBIndex cb_out = tt::CBIndex::c_16;

        uint32_t end_tm = start_tm + num_tm;
        for (uint32_t tm = start_tm; tm < end_tm; ++tm) {
            uint32_t base = tm * 8u;
            for (uint32_t ti = 0; ti < 8u; ++ti) {
                cb_wait_front(cb_out, 1);
                noc_async_write_page(base + ti, s_act, get_read_ptr(cb_out));
                noc_async_write_barrier();
                cb_pop_front(cb_out, 1);
            }
            cb_wait_front(cb_out, 1);
            uint32_t l_ig = get_read_ptr(cb_out);
            uint16_t* ig_p = reinterpret_cast<uint16_t*>(l_ig);
            for (uint32_t r = 0; r < 32u; ++r) {
                for (uint32_t c = 4u; c < 32u; ++c) {
                    ig_p[tile_elem_off(r, c)] = 0u;
                }
            }
            noc_async_write_page(tm, s_ig, l_ig);
            noc_async_write_barrier();
            cb_pop_front(cb_out, 1);
        }
    } else if constexpr (MODE == 2u) {
        constexpr uint32_t n_tiles = get_compile_time_arg_val((MODE - 2u) + 2u);
        constexpr auto s_out_args = TensorAccessorArgs<(MODE - 2u) + 3u>();
        uint32_t out_addr = get_arg_val<uint32_t>(0);
        uint32_t start_work = get_arg_val<uint32_t>(1);
        uint32_t num_work = get_arg_val<uint32_t>(2);
        const auto s_out = TensorAccessor(s_out_args, out_addr);
        constexpr tt::CBIndex cb_out = tt::CBIndex::c_16;

        uint32_t end_work = start_work + num_work;
        for (uint32_t wid = start_work; wid < end_work; ++wid) {
            uint32_t tm = wid / n_tiles;
            uint32_t td = wid % n_tiles;
            cb_wait_front(cb_out, 1);
            noc_async_write_page(tm * n_tiles + td, s_out, get_read_ptr(cb_out));
            noc_async_writes_flushed();
            cb_pop_front(cb_out, 1);
        }
        noc_async_write_barrier();
    } else if constexpr (MODE == 3u) {
        constexpr uint32_t n_streams = get_compile_time_arg_val((MODE - 3u) + 1u);
        constexpr uint32_t n_tiles = get_compile_time_arg_val((MODE - 3u) + 2u);
        constexpr auto s_st_args = TensorAccessorArgs<(MODE - 3u) + 3u>();
        uint32_t st_addr = get_arg_val<uint32_t>(0);
        uint32_t start_work = get_arg_val<uint32_t>(1);
        uint32_t num_work = get_arg_val<uint32_t>(2);
        const auto s_st = TensorAccessor(s_st_args, st_addr);
        constexpr tt::CBIndex cb_out = tt::CBIndex::c_16;

        uint32_t end_work = start_work + num_work;
        for (uint32_t wid = start_work; wid < end_work; ++wid) {
            uint32_t tm = wid / n_tiles;
            uint32_t td = wid % n_tiles;
            uint32_t base = tm * n_streams * n_tiles + td;
            for (uint32_t r = 0; r < n_streams; ++r) {
                cb_wait_front(cb_out, 1);
                noc_async_write_page(base + r * n_tiles, s_st, get_read_ptr(cb_out));
                noc_async_writes_flushed();
                cb_pop_front(cb_out, 1);
            }
        }
        noc_async_write_barrier();
    } else if constexpr (MODE == 4u) {
        constexpr uint32_t n_streams = get_compile_time_arg_val((MODE - 4u) + 1u);
        constexpr uint32_t n_tiles = get_compile_time_arg_val((MODE - 4u) + 2u);
        constexpr auto s_st_args = TensorAccessorArgs<(MODE - 4u) + 3u>();
        uint32_t st_addr = get_arg_val<uint32_t>(0);
        uint32_t start_work = get_arg_val<uint32_t>(1);
        uint32_t num_work = get_arg_val<uint32_t>(2);
        const auto s_st = TensorAccessor(s_st_args, st_addr);
        constexpr tt::CBIndex cb_out = tt::CBIndex::c_16;

        uint32_t end_work = start_work + num_work;
        for (uint32_t wid = start_work; wid < end_work; ++wid) {
            uint32_t tm = wid / n_tiles;
            uint32_t td = wid % n_tiles;
            uint32_t base = tm * n_streams * n_tiles + td;
            cb_wait_front(cb_out, n_streams);
            uint32_t l_out = get_read_ptr(cb_out);
            for (uint32_t r = 0u; r < n_streams; ++r) {
                noc_async_write_page(base + r * n_tiles, s_st, l_out + (r << 11));
            }
            noc_async_writes_flushed();
            cb_pop_front(cb_out, n_streams);
        }
        noc_async_write_barrier();
    } else if constexpr (MODE == 5u) {
        if constexpr (SUB == 0u) {
            constexpr uint32_t n_streams = get_compile_time_arg_val((MODE - 5u) + (SUB - 0u) + 2u);
            constexpr uint32_t n_tiles = get_compile_time_arg_val((MODE - 5u) + (SUB - 0u) + 3u);
            constexpr auto s_gv_args = TensorAccessorArgs<(MODE - 5u) + (SUB - 0u) + 4u>();
            uint32_t gv_addr = get_arg_val<uint32_t>(0);
            uint32_t start_work = get_arg_val<uint32_t>(1);
            uint32_t num_work = get_arg_val<uint32_t>(2);
            const auto s_gv = TensorAccessor(s_gv_args, gv_addr);
            constexpr tt::CBIndex cb_out = tt::CBIndex::c_16;

            uint32_t end_work = start_work + num_work;
            for (uint32_t wid = start_work; wid < end_work; ++wid) {
                uint32_t tm = wid / n_streams;
                uint32_t st = wid % n_streams;
                uint32_t base = (tm * n_streams + st) * n_tiles;
                for (uint32_t ti = 0; ti < n_tiles; ++ti) {
                    cb_wait_front(cb_out, 1);
                    noc_async_write_page(base + ti, s_gv, get_read_ptr(cb_out));
                    noc_async_write_barrier();
                    cb_pop_front(cb_out, 1);
                }
            }
        } else if constexpr (SUB == 1u) {
            constexpr uint32_t hc_tiles = 256u;
            constexpr auto s_st_args = TensorAccessorArgs<(MODE - 5u) + (SUB - 1u) + 2u>();
            uint32_t st_addr = get_arg_val<uint32_t>(0);
            uint32_t start_td = get_arg_val<uint32_t>(1);
            uint32_t num_td = get_arg_val<uint32_t>(2);
            uint32_t mt_rt = get_arg_val<uint32_t>(3);
            const auto s_st = TensorAccessor(s_st_args, st_addr);
            constexpr tt::CBIndex cb_out = tt::CBIndex::c_16;

            uint32_t end_td = start_td + num_td;
            for (uint32_t td = start_td; td < end_td; ++td) {
                for (uint32_t tm = 0; tm < mt_rt; ++tm) {
                    cb_wait_front(cb_out, 1);
                    noc_async_write_page(tm * hc_tiles + td, s_st, get_read_ptr(cb_out));
                    noc_async_writes_flushed();
                    cb_pop_front(cb_out, 1);
                }
            }
            noc_async_write_barrier();
        }
    }
}

template <uint32_t COND, uint32_t IDX>
static constexpr uint32_t opt_ct_arg() {
    if constexpr (COND != 0u) {
        return get_compile_time_arg_val((COND - COND) + IDX);
    } else {
        return 0u;
    }
}

void kernel_main() {
    constexpr uint32_t op_mode = get_compile_time_arg_val(0);
    constexpr uint32_t ple_mode = opt_ct_arg<(op_mode == 5u ? 1u : 0u), 1u>();
    run_hc_writer<op_mode, ple_mode>();
}
