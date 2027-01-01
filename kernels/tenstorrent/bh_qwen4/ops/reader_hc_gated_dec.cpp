#include <cstdint>
#include "api/dataflow/dataflow_api.h"

namespace {

constexpr uint32_t STREAMS = 4u;
constexpr uint32_t RANK = 8u;
constexpr uint32_t PARTS = 64u;
constexpr uint32_t PAGES8 = 64u;

constexpr uint32_t CB_H = tt::CBIndex::c_0;
constexpr uint32_t CB_Y = tt::CBIndex::c_1;
constexpr uint32_t CB_TAKE = tt::CBIndex::c_2;
constexpr uint32_t CB_REDUCE_IN = tt::CBIndex::c_7;
constexpr uint32_t CB_FACTORS = tt::CBIndex::c_8;
constexpr uint32_t CB_Z = tt::CBIndex::c_9;
constexpr uint32_t CB_RL = tt::CBIndex::c_10;
constexpr uint32_t CB_SCRATCH = tt::CBIndex::c_15;
constexpr uint32_t CB_SQUARES = tt::CBIndex::c_18;
constexpr uint32_t CB_PARTS = tt::CBIndex::c_19;
constexpr uint32_t CB_INVERSE = tt::CBIndex::c_20;
constexpr uint32_t CB_MIXED = tt::CBIndex::c_21;
constexpr uint32_t CB_Y_SCR = tt::CBIndex::c_27;
constexpr uint32_t CB_INJ_PART = tt::CBIndex::c_28;

FORCE_INLINE void l1_fence(uint32_t addr) {
    const uint32_t v = *reinterpret_cast<const volatile uint32_t*>(addr);
    asm volatile("addi zero, %0, 0" :: "r"(v) : "memory");
}

FORCE_INLINE uint64_t core_noc_addr(uint32_t xy, uint32_t l1_addr) {
    return get_noc_addr(xy >> 8, xy & 0xFFu, l1_addr);
}

FORCE_INLINE uint64_t rect_mcast_addr(uint32_t xy0, uint32_t xy1, uint32_t l1_addr) {
    uint32_t x0 = xy0 >> 8;
    uint32_t y0 = xy0 & 0xFFu;
    uint32_t x1 = xy1 >> 8;
    uint32_t y1 = xy1 & 0xFFu;
    return (noc_index == 0u) ? get_noc_multicast_addr(x0, y0, x1, y1, l1_addr)
                             : get_noc_multicast_addr(x1, y1, x0, y0, l1_addr);
}

FORCE_INLINE void read_bf16_32_to_8(uint64_t src_noc, uint32_t dst_512) {
    noc_async_read(src_noc, dst_512, 256u);
    noc_async_read(src_noc + 512u, dst_512 + 256u, 256u);
}

FORCE_INLINE float hc_bf16_to_f32(uint16_t b) {
    uint32_t u = static_cast<uint32_t>(b) << 16;
    float f;
    __builtin_memcpy(&f, &u, 4);
    return f;
}

FORCE_INLINE uint16_t hc_f32_to_bf16(float f) {
    uint32_t u;
    __builtin_memcpy(&u, &f, 4);
    u += 0x7FFFu + ((u >> 16) & 1u);
    return static_cast<uint16_t>(u >> 16);
}

FORCE_INLINE uint16_t bfp8_elem_to_bf16(uint8_t exp_val, uint8_t m_val) {
    uint32_t mag = m_val & 0x7Fu;
    if (mag == 0u || exp_val == 0u) {
        return 0u;
    }
    uint32_t lz = static_cast<uint32_t>(__builtin_clz(mag)) - 25u;
    int32_t exp_out = static_cast<int32_t>(exp_val) - static_cast<int32_t>(lz);
    if (exp_out <= 0) {
        return 0u;
    }
    uint32_t frac = (mag << (lz + 1u)) & 0x7Fu;
    uint32_t sign = (static_cast<uint32_t>(m_val) & 0x80u) << 8;
    return static_cast<uint16_t>(sign | (static_cast<uint32_t>(exp_out) << 7) | frac);
}

static inline void unpack_bfp8_32_to_bf16_8(uint32_t src_1088, uint32_t dst_512) {
    const uint8_t* s = reinterpret_cast<const uint8_t*>(src_1088);
    uint16_t* d = reinterpret_cast<uint16_t*>(dst_512);
    for (uint32_t f = 0u; f < 2u; ++f) {
        const uint8_t* exp_p = s + (f << 4);
        const uint8_t* man_p = s + 64u + (f << 8);
        uint16_t* d_face = d + (f << 7);
        for (uint32_t r = 0u; r < 8u; ++r) {
            uint8_t ev = exp_p[r];
            const uint8_t* mr = man_p + (r << 4);
            uint16_t* dr = d_face + (r << 4);
            for (uint32_t c = 0u; c < 16u; ++c) {
                dr[c] = bfp8_elem_to_bf16(ev, mr[c]);
            }
        }
    }
    l1_fence(dst_512 + 508u);
}

static inline void add_inplace_store_only(uint32_t l_h, uint32_t l_y, uint32_t l_tk) {
    const float* tk = reinterpret_cast<const float*>(l_tk);
    const uint16_t* y = reinterpret_cast<const uint16_t*>(l_y);
    for (uint32_t s = 0u; s < STREAMS; ++s) {
        uint16_t* h = reinterpret_cast<uint16_t*>(l_h + (s << 9));
        for (uint32_t r = 0u; r < 8u; ++r) {
            const float g = tk[(r << 4) + (s << 2)];
            for (uint32_t f = 0u; f < 2u; ++f) {
                const uint32_t base = (f << 7) + (r << 4);
                for (uint32_t c = 0u; c < 16u; ++c) {
                    const uint32_t idx = base + c;
                    h[idx] = hc_f32_to_bf16(hc_bf16_to_f32(h[idx]) + g * hc_bf16_to_f32(y[idx]));
                }
            }
        }
    }
    l1_fence(l_h + STREAMS * 512u - 4u);
}

}

void kernel_main() {
    constexpr uint32_t update_mode = get_compile_time_arg_val(0);
    constexpr uint32_t ys = get_compile_time_arg_val(1);
    constexpr uint32_t reads = get_compile_time_arg_val(2);
    constexpr uint32_t takes = get_compile_time_arg_val(3);
    constexpr uint32_t has_sh_gated = get_compile_time_arg_val(4);
    constexpr uint32_t y_is_bfp8 = get_compile_time_arg_val(5);

    constexpr bool adds = (update_mode == 1u);
    constexpr bool begins = (update_mode == 2u);
    constexpr uint32_t take_cnt = (has_sh_gated != 0u) ? (ys - 1u) : ys;

    constexpr auto s_h_args = TensorAccessorArgs<6>();
    constexpr auto s_y0_args = TensorAccessorArgs<s_h_args.next_compile_time_args_offset()>();
    constexpr auto s_y1_args = TensorAccessorArgs<s_y0_args.next_compile_time_args_offset()>();
    constexpr auto s_y2_args = TensorAccessorArgs<s_y1_args.next_compile_time_args_offset()>();
    constexpr auto s_take0_args = TensorAccessorArgs<s_y2_args.next_compile_time_args_offset()>();
    constexpr auto s_take1_args = TensorAccessorArgs<s_take0_args.next_compile_time_args_offset()>();
    constexpr auto s_rl_args = TensorAccessorArgs<s_take1_args.next_compile_time_args_offset()>();

    const uint32_t role = get_arg_val<uint32_t>(0);
    const uint32_t id = get_arg_val<uint32_t>(1);
    const uint32_t st_in_addr = get_arg_val<uint32_t>(2);
    const uint32_t y0_addr = get_arg_val<uint32_t>(3);
    const uint32_t y1_addr = get_arg_val<uint32_t>(4);
    const uint32_t y2_addr = get_arg_val<uint32_t>(5);
    const uint32_t take0_addr = get_arg_val<uint32_t>(6);
    const uint32_t take1_addr = get_arg_val<uint32_t>(7);
    const uint32_t rl_addr = get_arg_val<uint32_t>(8);

    const uint32_t sem_sq_addr = get_semaphore(get_arg_val<uint32_t>(9));
    const uint32_t sem_fac_addr = get_semaphore(get_arg_val<uint32_t>(10));
    const uint32_t sem_pt_addr = get_semaphore(get_arg_val<uint32_t>(11));
    uint32_t sem_z_addr[RANK];
    for (uint32_t q = 0u; q < RANK; ++q) {
        sem_z_addr[q] = get_semaphore(get_arg_val<uint32_t>(12u + q));
    }
    const uint32_t root_xy = get_arg_val<uint32_t>(20);
    uint32_t sum_xy[RANK + 1u];
    for (uint32_t q = 0u; q < RANK + 1u; ++q) {
        sum_xy[q] = get_arg_val<uint32_t>(21u + q);
    }
    const uint32_t mcast_xy0 = get_arg_val<uint32_t>(30);
    const uint32_t mcast_xy1 = get_arg_val<uint32_t>(31);

    if (role == 0u) {
        const uint32_t td = id;
        constexpr uint32_t y_page_bytes = (y_is_bfp8 != 0u) ? 1088u : 2048u;
        const auto s_h = TensorAccessor(s_h_args, st_in_addr, 2048u);
        const auto s_y0 = TensorAccessor(s_y0_args, y0_addr, y_page_bytes);
        const auto s_y1 = TensorAccessor(s_y1_args, y1_addr, y_page_bytes);
        const auto s_y2 = TensorAccessor(s_y2_args, y2_addr, y_page_bytes);
        const auto s_take0 = TensorAccessor(s_take0_args, take0_addr, 4096u);
        const auto s_take1 = TensorAccessor(s_take1_args, take1_addr, 4096u);
        const auto s_rl = TensorAccessor(s_rl_args, rl_addr, 2048u);

        if constexpr (!begins) {
            cb_reserve_back(CB_H, STREAMS);
            const uint32_t l_h = get_write_ptr(CB_H);
            for (uint32_t s = 0u; s < STREAMS; ++s) {
                read_bf16_32_to_8(s_h.get_noc_addr(s * PARTS + td), l_h + (s << 9));
            }
        }
        if constexpr (adds) {
            cb_reserve_back(CB_TAKE, take_cnt * PAGES8);
            const uint32_t l_tk = get_write_ptr(CB_TAKE);
            noc_async_read(s_take0.get_noc_addr(0u), l_tk, 1024u);
            if constexpr (take_cnt >= 2u) {
                noc_async_read(s_take1.get_noc_addr(0u), l_tk + 1024u, 1024u);
            }
        }
        if constexpr (has_sh_gated != 0u) {
            cb_reserve_back(CB_RL, 1u);
            read_bf16_32_to_8(s_rl.get_noc_addr(8u), get_write_ptr(CB_RL));
        }
        if constexpr (ys != 0u && y_is_bfp8 == 0u) {
            cb_reserve_back(CB_Y, ys);
            const uint32_t l_y = get_write_ptr(CB_Y);
            read_bf16_32_to_8(s_y0.get_noc_addr(td), l_y);
            if constexpr (ys >= 2u) {
                read_bf16_32_to_8(s_y1.get_noc_addr(td), l_y + 512u);
            }
            if constexpr (ys >= 3u) {
                read_bf16_32_to_8(s_y2.get_noc_addr(td), l_y + 1024u);
            }
        }
        noc_async_read_barrier();

        if constexpr (ys != 0u && y_is_bfp8 != 0u) {
            cb_reserve_back(CB_Y, ys);
            const uint32_t l_y = get_write_ptr(CB_Y);
            const uint32_t l_scr = get_write_ptr(CB_Y_SCR);
            noc_async_read(s_y0.get_noc_addr(td), l_scr, 1088u);
            noc_async_read_barrier();
            invalidate_l1_cache();
            unpack_bfp8_32_to_bf16_8(l_scr, l_y);
            if constexpr (ys >= 2u) {
                noc_async_read(s_y1.get_noc_addr(td), l_scr, 1088u);
                noc_async_read_barrier();
                invalidate_l1_cache();
                unpack_bfp8_32_to_bf16_8(l_scr, l_y + 512u);
            }
            if constexpr (ys >= 3u) {
                noc_async_read(s_y2.get_noc_addr(td), l_scr, 1088u);
                noc_async_read_barrier();
                invalidate_l1_cache();
                unpack_bfp8_32_to_bf16_8(l_scr, l_y + 1024u);
            }
        }

        if constexpr (reads == 0u) {
            if constexpr (adds) {
                invalidate_l1_cache();
                const uint32_t l_h = get_write_ptr(CB_H);
                const uint32_t l_y = get_write_ptr(CB_Y);
                const uint32_t l_tk = get_write_ptr(CB_TAKE);
                add_inplace_store_only(l_h, l_y, l_tk);
                if constexpr (take_cnt >= 2u) {
                    add_inplace_store_only(l_h, l_y + 512u, l_tk + 1024u);
                }
            }
            cb_push_back(CB_H, STREAMS);
            return;
        }

        if constexpr (!begins) {
            cb_push_back(CB_H, STREAMS);
        }
        if constexpr (ys != 0u) {
            cb_push_back(CB_Y, ys);
        }
        if constexpr (adds) {
            cb_push_back(CB_TAKE, take_cnt * PAGES8);
        }
        if constexpr (has_sh_gated != 0u) {
            cb_push_back(CB_RL, 1u);
        }

        const uint32_t red_dst_l1 = get_write_ptr(CB_REDUCE_IN) + (td << 10);

        cb_wait_front(CB_SQUARES, 1u);
        noc_async_write(get_read_ptr(CB_SQUARES), core_noc_addr(root_xy, red_dst_l1), 1024u);
        noc_async_writes_flushed();
        noc_semaphore_inc(core_noc_addr(root_xy, sem_sq_addr), 1u);
        cb_pop_front(CB_SQUARES, 1u);

        volatile tt_l1_ptr uint32_t* sem_fac_ptr = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(sem_fac_addr);
        noc_semaphore_wait(sem_fac_ptr, 1u);
        *sem_fac_ptr = 0u;
        l1_fence(sem_fac_addr);
        cb_reserve_back(CB_FACTORS, PAGES8);
        cb_push_back(CB_FACTORS, PAGES8);

        cb_wait_front(CB_PARTS, 4u);
        const uint32_t l_p0 = get_read_ptr(CB_PARTS);
        for (uint32_t q = 0u; q < 4u; ++q) {
            noc_async_write(l_p0 + (q << 10), core_noc_addr(sum_xy[q], red_dst_l1), 1024u);
        }
        noc_async_writes_flushed();
        for (uint32_t q = 0u; q < 4u; ++q) {
            noc_semaphore_inc(core_noc_addr(sum_xy[q], sem_pt_addr), 1u);
        }
        cb_pop_front(CB_PARTS, 4u);

        cb_wait_front(CB_PARTS, 4u);
        const uint32_t l_p1 = get_read_ptr(CB_PARTS);
        for (uint32_t q = 0u; q < 4u; ++q) {
            noc_async_write(l_p1 + (q << 10), core_noc_addr(sum_xy[4u + q], red_dst_l1), 1024u);
        }
        noc_async_writes_flushed();
        for (uint32_t q = 0u; q < 4u; ++q) {
            noc_semaphore_inc(core_noc_addr(sum_xy[4u + q], sem_pt_addr), 1u);
        }
        cb_pop_front(CB_PARTS, 4u);

        if constexpr (takes != 0u) {
            cb_wait_front(CB_INJ_PART, 1u);
            noc_async_write(get_read_ptr(CB_INJ_PART), core_noc_addr(sum_xy[RANK], red_dst_l1), 1024u);
            noc_async_writes_flushed();
            noc_semaphore_inc(core_noc_addr(sum_xy[RANK], sem_pt_addr), 1u);
            cb_pop_front(CB_INJ_PART, 1u);
        }

        for (uint32_t q = 0u; q < RANK; ++q) {
            volatile tt_l1_ptr uint32_t* sz = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(sem_z_addr[q]);
            noc_semaphore_wait(sz, 1u);
            *sz = 0u;
            l1_fence(sem_z_addr[q]);
        }
        cb_reserve_back(CB_Z, RANK);
        cb_push_back(CB_Z, RANK);

        noc_async_write_barrier();
        noc_async_atomic_barrier();
        return;
    }

    if constexpr (reads == 0u) {
        return;
    }

    const uint32_t l1_one_addr = get_write_ptr(CB_SCRATCH) + 4u * 2048u;
    *reinterpret_cast<volatile tt_l1_ptr uint32_t*>(l1_one_addr) = 1u;
    l1_fence(l1_one_addr);

    if (role == 1u) {
        volatile tt_l1_ptr uint32_t* sem_sq_ptr = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(sem_sq_addr);
        noc_semaphore_wait(sem_sq_ptr, PARTS);
        *sem_sq_ptr = 0u;
        l1_fence(sem_sq_addr);
        cb_reserve_back(CB_REDUCE_IN, PARTS);
        cb_push_back(CB_REDUCE_IN, PARTS);

        cb_wait_front(CB_INVERSE, 1u);
        const uint32_t fac_dst_l1 = get_write_ptr(CB_FACTORS);
        noc_async_write_multicast(get_read_ptr(CB_INVERSE), rect_mcast_addr(mcast_xy0, mcast_xy1, fac_dst_l1), 1024u, PARTS);
        noc_async_write_barrier();
        noc_semaphore_set_multicast(l1_one_addr, rect_mcast_addr(mcast_xy0, mcast_xy1, sem_fac_addr), PARTS);
        noc_async_write_barrier();
        cb_pop_front(CB_INVERSE, 1u);
        return;
    }

    volatile tt_l1_ptr uint32_t* sem_pt_ptr = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(sem_pt_addr);
    noc_semaphore_wait(sem_pt_ptr, PARTS);
    *sem_pt_ptr = 0u;
    l1_fence(sem_pt_addr);
    cb_reserve_back(CB_REDUCE_IN, PARTS);
    cb_push_back(CB_REDUCE_IN, PARTS);

    if (id < RANK) {
        cb_wait_front(CB_MIXED, 1u);
        const uint32_t z_dst_l1 = get_write_ptr(CB_Z) + (id << 9);
        noc_async_write_multicast(get_read_ptr(CB_MIXED), rect_mcast_addr(mcast_xy0, mcast_xy1, z_dst_l1), 512u, PARTS);
        noc_async_write_barrier();
        noc_semaphore_set_multicast(l1_one_addr, rect_mcast_addr(mcast_xy0, mcast_xy1, sem_z_addr[id]), PARTS);
        noc_async_write_barrier();
        cb_pop_front(CB_MIXED, 1u);
    }
}
