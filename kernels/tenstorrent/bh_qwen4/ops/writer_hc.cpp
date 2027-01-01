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
        const uint32_t out_tb = get_tile_size(cb_out);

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
                    noc_async_write_page(base + ti + j, s_out, l_out + j * out_tb);
                }
                noc_async_writes_flushed();
                cb_pop_front(cb_out, cur);
            }
        }
        noc_async_write_barrier();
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
            invalidate_l1_cache();
            uint16_t* ig_p = reinterpret_cast<uint16_t*>(l_ig);
            for (uint32_t r = 0; r < 32u; ++r) {
                for (uint32_t c = 4u; c < 32u; ++c) {
                    ig_p[tile_elem_off(r, c)] = 0u;
                }
            }
            { const uint32_t f_ig = *reinterpret_cast<const volatile uint32_t*>(l_ig + 2044u); asm volatile("addi zero, %0, 0" :: "r"(f_ig) : "memory"); }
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
            cb_wait_front(cb_out, n_streams);
            uint32_t l_out = get_read_ptr(cb_out);
            for (uint32_t r = 0u; r < n_streams; ++r) {
                noc_async_write_page(base + r * n_tiles, s_st, l_out + (r << 11));
            }
            noc_async_writes_flushed();
            cb_pop_front(cb_out, n_streams);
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
    } else if constexpr (MODE == 7u || MODE == 8u) {
        constexpr uint32_t n_streams = get_compile_time_arg_val((MODE - MODE) + 1u);
        constexpr uint32_t n_tiles = get_compile_time_arg_val((MODE - MODE) + 2u);
        constexpr auto s_st_args = TensorAccessorArgs<(MODE - MODE) + 3u>();
        constexpr auto s_norm_args = TensorAccessorArgs<s_st_args.next_compile_time_args_offset()>();
        uint32_t st_out_addr = get_arg_val<uint32_t>(0);
        uint32_t norm_out_addr = get_arg_val<uint32_t>(1);
        uint32_t st = get_arg_val<uint32_t>(2);
        uint32_t tm_start = get_arg_val<uint32_t>(3);
        uint32_t num_tm = get_arg_val<uint32_t>(4);
        const auto s_st_out = TensorAccessor(s_st_args, st_out_addr);
        const auto s_norm_out = TensorAccessor(s_norm_args, norm_out_addr);
        constexpr tt::CBIndex cb_st_out = tt::CBIndex::c_16;
        constexpr tt::CBIndex cb_norm_out = tt::CBIndex::c_17;
        const uint32_t norm_tb = get_tile_size(cb_norm_out);

        uint32_t tm_end = tm_start + num_tm;
        for (uint32_t tm = tm_start; tm < tm_end; ++tm) {
            uint32_t base = (tm * n_streams + st) * n_tiles;
            for (uint32_t ti = 0u; ti < n_tiles; ti += 8u) {
                uint32_t cur = (ti + 8u <= n_tiles) ? 8u : (n_tiles - ti);
                cb_wait_front(cb_st_out, cur);
                uint32_t l_out = get_read_ptr(cb_st_out);
                for (uint32_t j = 0u; j < cur; ++j) {
                    noc_async_write_page(base + ti + j, s_st_out, l_out + (j << 11));
                }
                noc_async_writes_flushed();
                cb_pop_front(cb_st_out, cur);
            }
            for (uint32_t ti = 0u; ti < n_tiles; ti += 8u) {
                uint32_t cur = (ti + 8u <= n_tiles) ? 8u : (n_tiles - ti);
                cb_wait_front(cb_norm_out, cur);
                uint32_t l_out = get_read_ptr(cb_norm_out);
                for (uint32_t j = 0u; j < cur; ++j) {
                    noc_async_write_page(base + ti + j, s_norm_out, l_out + j * norm_tb);
                }
                noc_async_writes_flushed();
                cb_pop_front(cb_norm_out, cur);
            }
        }
        noc_async_write_barrier();
        noc_async_atomic_barrier();
    } else if constexpr (MODE == 9u) {
        constexpr tt::CBIndex cb_red = tt::CBIndex::c_8;
        constexpr tt::CBIndex cb_inv_in = tt::CBIndex::c_9;
        constexpr tt::CBIndex cb_norm_out = tt::CBIndex::c_16;
        constexpr tt::CBIndex cb_part_out = tt::CBIndex::c_17;
        constexpr tt::CBIndex cb_inv_out = tt::CBIndex::c_18;
        constexpr tt::CBIndex cb_st_out = tt::CBIndex::c_19;

        uint32_t a_idx = 0u;
        uint32_t st_out_addr = 0u;
        if constexpr (SUB != 0u) {
            st_out_addr = get_arg_val<uint32_t>(a_idx++);
        }
        uint32_t norm_out_addr = get_arg_val<uint32_t>(a_idx++);
        uint32_t st = get_arg_val<uint32_t>(a_idx++);
        uint32_t sub = get_arg_val<uint32_t>(a_idx++);
        uint32_t n_sub = get_arg_val<uint32_t>(a_idx++);
        uint32_t s0_x = get_arg_val<uint32_t>(a_idx++);
        uint32_t s0_y = get_arg_val<uint32_t>(a_idx++);
        uint32_t mx0 = get_arg_val<uint32_t>(a_idx++);
        uint32_t my0 = get_arg_val<uint32_t>(a_idx++);
        uint32_t mx1 = get_arg_val<uint32_t>(a_idx++);
        uint32_t my1 = get_arg_val<uint32_t>(a_idx++);
        uint32_t n_dests = get_arg_val<uint32_t>(a_idx++);
        uint32_t gather_sem_id = get_arg_val<uint32_t>(a_idx++);
        uint32_t mcast_ready_sem_id = get_arg_val<uint32_t>(a_idx++);
        uint32_t mcast_recv_sem_id = get_arg_val<uint32_t>(a_idx++);
        uint32_t valid_sem_id = get_arg_val<uint32_t>(a_idx++);
        (void)n_sub;

        uint32_t base = st * 64u + (sub << 3);

        if constexpr (SUB != 0u) {
            constexpr auto s_st_args = TensorAccessorArgs<(MODE - 9u) + (SUB - SUB) + 2u>();
            const auto s_st_out = TensorAccessor(s_st_args, st_out_addr);
            cb_wait_front(cb_st_out, 8);
            uint32_t l_so = get_read_ptr(cb_st_out);
            for (uint32_t j = 0u; j < 8u; ++j) {
                noc_async_write_page(base + j, s_st_out, l_so + (j << 11));
            }
            noc_async_writes_flushed();
            cb_pop_front(cb_st_out, 8);
        }

        uint32_t gather_sem_addr = get_semaphore(gather_sem_id);
        uint32_t mcast_ready_sem_addr = get_semaphore(mcast_ready_sem_id);
        uint32_t mcast_recv_sem_addr = get_semaphore(mcast_recv_sem_id);
        uint32_t valid_sem_addr = get_semaphore(valid_sem_id);
        volatile tt_l1_ptr uint32_t* gather_sem_ptr = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(gather_sem_addr);
        volatile tt_l1_ptr uint32_t* mcast_ready_sem_ptr = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(mcast_ready_sem_addr);
        volatile tt_l1_ptr uint32_t* mcast_recv_sem_ptr = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(mcast_recv_sem_addr);

        uint32_t l1_red = get_write_ptr(cb_red);
        cb_wait_front(cb_part_out, 1);
        uint32_t l_part = get_read_ptr(cb_part_out);
        if (sub == 0u) {
            cb_reserve_back(cb_red, 8);
            invalidate_l1_cache();
            uint32_t* dst32 = reinterpret_cast<uint32_t*>(l1_red);
            const uint32_t* src32 = reinterpret_cast<const uint32_t*>(l_part);
            for (uint32_t i = 0u; i < 512u; ++i) {
                dst32[i] = src32[i];
            }
            { const uint32_t f_rd = *reinterpret_cast<const volatile uint32_t*>(l1_red + 2044u); asm volatile("addi zero, %0, 0" :: "r"(f_rd) : "memory"); }
            cb_pop_front(cb_part_out, 1);
            if (n_dests > 0u) {
                noc_semaphore_wait(gather_sem_ptr, n_dests);
                noc_semaphore_set(gather_sem_ptr, 0u);
                { const uint32_t _sf = *(gather_sem_ptr); asm volatile("addi zero, %0, 0" :: "r"(_sf) : "memory"); }
            }
            cb_push_back(cb_red, 8);

            cb_wait_front(cb_inv_out, 1);
            cb_reserve_back(cb_inv_in, 1);
            uint32_t l_io = get_read_ptr(cb_inv_out);
            uint32_t l_ii = get_write_ptr(cb_inv_in);
            if (n_dests > 0u) {
                noc_semaphore_wait(mcast_ready_sem_ptr, n_dests);
                noc_semaphore_set(mcast_ready_sem_ptr, 0u);
                { const uint32_t _sf = *(mcast_ready_sem_ptr); asm volatile("addi zero, %0, 0" :: "r"(_sf) : "memory"); }
                uint64_t dst_mcast = get_noc_multicast_addr(mx0, my0, mx1, my1, l_ii);
                uint64_t sem_mcast = get_noc_multicast_addr(mx0, my0, mx1, my1, mcast_recv_sem_addr);
                noc_async_write_multicast(l_io, dst_mcast, 2048u, n_dests);
                noc_async_write_barrier();
                noc_semaphore_set_multicast(valid_sem_addr, sem_mcast, n_dests);
            }
            invalidate_l1_cache();
            uint32_t* id32 = reinterpret_cast<uint32_t*>(l_ii);
            const uint32_t* is32 = reinterpret_cast<const uint32_t*>(l_io);
            for (uint32_t i = 0u; i < 512u; ++i) {
                id32[i] = is32[i];
            }
            { const uint32_t f_ii = *reinterpret_cast<const volatile uint32_t*>(l_ii + 2044u); asm volatile("addi zero, %0, 0" :: "r"(f_ii) : "memory"); }
            if (n_dests > 0u) {
                noc_async_write_barrier();
            }
            cb_pop_front(cb_inv_out, 1);
            cb_push_back(cb_inv_in, 1);
        } else {
            uint64_t dst_noc = get_noc_addr(s0_x, s0_y, l1_red + (sub << 11));
            uint64_t gsem_noc = get_noc_addr(s0_x, s0_y, gather_sem_addr);
            uint64_t rsem_noc = get_noc_addr(s0_x, s0_y, mcast_ready_sem_addr);
            noc_async_write(l_part, dst_noc, 2048u);
            noc_async_write_barrier();
            noc_semaphore_inc(gsem_noc, 1u);
            noc_async_atomic_barrier();
            cb_pop_front(cb_part_out, 1);

            cb_reserve_back(cb_inv_in, 1);
            noc_semaphore_set(mcast_recv_sem_ptr, 0u);
            { const uint32_t _sf = *(mcast_recv_sem_ptr); asm volatile("addi zero, %0, 0" :: "r"(_sf) : "memory"); }
            noc_semaphore_inc(rsem_noc, 1u);
            noc_async_atomic_barrier();
            noc_semaphore_wait(mcast_recv_sem_ptr, 1u);
            cb_push_back(cb_inv_in, 1);
        }

        if constexpr (SUB == 0u) {
            constexpr auto s_norm_args = TensorAccessorArgs<(MODE - 9u) + (SUB - 0u) + 2u>();
            const auto s_norm_out = TensorAccessor(s_norm_args, norm_out_addr);
            cb_wait_front(cb_norm_out, 8);
            uint32_t l_no = get_read_ptr(cb_norm_out);
            for (uint32_t j = 0u; j < 8u; ++j) {
                noc_async_write_page(base + j, s_norm_out, l_no + (j << 11));
            }
            noc_async_write_barrier();
            cb_pop_front(cb_norm_out, 8);
        } else {
            constexpr auto s_st_args = TensorAccessorArgs<(MODE - 9u) + (SUB - SUB) + 2u>();
            constexpr auto s_norm_args = TensorAccessorArgs<s_st_args.next_compile_time_args_offset()>();
            const auto s_norm_out = TensorAccessor(s_norm_args, norm_out_addr);
            cb_wait_front(cb_norm_out, 8);
            uint32_t l_no = get_read_ptr(cb_norm_out);
            for (uint32_t j = 0u; j < 8u; ++j) {
                noc_async_write_page(base + j, s_norm_out, l_no + (j << 11));
            }
            noc_async_write_barrier();
            cb_pop_front(cb_norm_out, 8);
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
    constexpr uint32_t ple_mode = opt_ct_arg<((op_mode == 5u || op_mode == 9u) ? 1u : 0u), 1u>();
    run_hc_writer<op_mode, ple_mode>();
}
