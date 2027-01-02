#include <cstdint>
#include "api/dataflow/dataflow_api.h"

struct BhCtrlHeaderLocal {
    uint32_t m_tokens;
    uint32_t pos0;
    uint32_t kv_len;
    uint32_t is_tree;
    uint32_t n_acc_prev;
    uint32_t pad0;
    uint32_t pad1;
    uint32_t pad2;
    int32_t tok_ids[4096];
    int32_t pos_ids[4096];
    int32_t parent[32];
    uint64_t anc_mask[32];
    int32_t prev_path[32];
    uint32_t tail_pad[8];
};

static_assert(sizeof(BhCtrlHeaderLocal) == 33344u, "ctrl size mismatch");

static inline uint32_t tile_elem_off(uint32_t r, uint32_t c) {
    uint32_t face = ((r >> 4) << 1) | (c >> 4);
    return (face << 8) + ((r & 15u) << 4) + (c & 15u);
}

static inline float bf16_to_f32(uint16_t b) {
    uint32_t u = static_cast<uint32_t>(b) << 16;
    float f;
    __builtin_memcpy(&f, &u, 4);
    return f;
}

static inline uint16_t f32_to_bf16(float f) {
    uint32_t u;
    __builtin_memcpy(&u, &f, 4);
    uint32_t lsb = (u >> 16) & 1u;
    u += 0x7FFFu + lsb;
    return static_cast<uint16_t>(u >> 16);
}

static inline float fast_exp_f32(float x) {
    if (x < -87.0f) {
        return 0.0f;
    }
    if (x > 88.0f) {
        x = 88.0f;
    }
    float z = x * 1.4426950408889634f;
    int32_t n = static_cast<int32_t>(z);
    if (z < 0.0f && static_cast<float>(n) != z) {
        --n;
    }
    float f = x - static_cast<float>(n) * 0.6931471805599453f;
    float p = 1.0f + f * (1.0f + f * (0.5f + f * (0.16666667f + f * (0.041666668f + f * 0.008333334f))));
    uint32_t su = static_cast<uint32_t>(n + 127) << 23;
    float sc;
    __builtin_memcpy(&sc, &su, 4);
    return p * sc;
}

static inline float fast_sigmoid_f32(float x) {
    return 1.0f / (1.0f + fast_exp_f32(-x));
}

static inline float fast_sqrt_f32(float x) {
    if (x <= 0.0f) {
        return 0.0f;
    }
    uint32_t u;
    __builtin_memcpy(&u, &x, 4);
    u = 0x1FBD1DF5u + (u >> 1);
    float y;
    __builtin_memcpy(&y, &u, 4);
    y = 0.5f * (y + x / y);
    y = 0.5f * (y + x / y);
    y = 0.5f * (y + x / y);
    return y;
}

static inline float fast_rsqrt_f32(float x) {
    if (x <= 0.0f) {
        return 0.0f;
    }
    uint32_t i;
    __builtin_memcpy(&i, &x, 4);
    i = 0x5F3759DFu - (i >> 1);
    float y;
    __builtin_memcpy(&y, &i, 4);
    float x2 = 0.5f * x;
    y = y * (1.5f - x2 * y * y);
    y = y * (1.5f - x2 * y * y);
    return y;
}

static inline void fill_tile_bf16(uint32_t l1_addr, uint16_t val) {
    uint32_t v32 = (static_cast<uint32_t>(val) << 16) | val;
    uint32_t* p = reinterpret_cast<uint32_t*>(l1_addr);
    for (uint32_t i = 0; i < 512u; ++i) {
        p[i] = v32;
    }
    const uint32_t f_ft = *reinterpret_cast<const volatile uint32_t*>(l1_addr + 2044u);
    asm volatile("addi zero, %0, 0" :: "r"(f_ft) : "memory");
}

static inline void copy_tile_row(const uint16_t* src, uint32_t src_r, uint16_t* dst, uint32_t dst_r) {
    uint32_t sf = (src_r >> 4) << 1;
    uint32_t df = (dst_r >> 4) << 1;
    uint32_t sr = src_r & 15u;
    uint32_t dr = dst_r & 15u;
    const uint32_t* s0 = reinterpret_cast<const uint32_t*>(src + (sf << 8) + (sr << 4));
    const uint32_t* s1 = reinterpret_cast<const uint32_t*>(src + ((sf + 1u) << 8) + (sr << 4));
    uint32_t* d0 = reinterpret_cast<uint32_t*>(dst + (df << 8) + (dr << 4));
    uint32_t* d1 = reinterpret_cast<uint32_t*>(dst + ((df + 1u) << 8) + (dr << 4));
    for (uint32_t c = 0; c < 8u; ++c) {
        d0[c] = s0[c];
        d1[c] = s1[c];
    }
}

static inline void zero_tile_row(uint16_t* dst, uint32_t dst_r) {
    uint32_t df = (dst_r >> 4) << 1;
    uint32_t dr = dst_r & 15u;
    uint32_t* d0 = reinterpret_cast<uint32_t*>(dst + (df << 8) + (dr << 4));
    uint32_t* d1 = reinterpret_cast<uint32_t*>(dst + ((df + 1u) << 8) + (dr << 4));
    for (uint32_t c = 0; c < 8u; ++c) {
        d0[c] = 0u;
        d1[c] = 0u;
    }
}

static inline void build_col_bcast_from_inject(const uint16_t* inj_tile, uint32_t stream, uint16_t* dst_tile) {
    invalidate_l1_cache();
    for (uint32_t r = 0; r < 32u; ++r) {
        dst_tile[tile_elem_off(r, 0u)] = inj_tile[tile_elem_off(r, stream)];
    }
    const uint32_t f_bc = *reinterpret_cast<const volatile uint32_t*>(reinterpret_cast<uint32_t>(dst_tile) + 1504u);
    asm volatile("addi zero, %0, 0" :: "r"(f_bc) : "memory");
}

template <uint32_t MODE, uint32_t SUB>
static inline void run_hc_reader() {
    if constexpr (MODE == 0u) {
        constexpr uint32_t n_streams = get_compile_time_arg_val((MODE - 0u) + 1u);
        constexpr uint32_t n_tiles = get_compile_time_arg_val((MODE - 0u) + 2u);
        constexpr uint32_t inv_n_bits = get_compile_time_arg_val((MODE - 0u) + 4u);
        constexpr auto s_x_args = TensorAccessorArgs<(MODE - 0u) + 5u>();
        constexpr auto s_w_args = TensorAccessorArgs<s_x_args.next_compile_time_args_offset()>();

        uint32_t x_addr = get_arg_val<uint32_t>(0);
        uint32_t w_addr = get_arg_val<uint32_t>(1);
        uint32_t start_work = get_arg_val<uint32_t>(2);
        uint32_t num_work = get_arg_val<uint32_t>(3);

        const auto s_x = TensorAccessor(s_x_args, x_addr);
        const auto s_w = TensorAccessor(s_w_args, w_addr);

        constexpr tt::CBIndex cb_x = tt::CBIndex::c_0;
        constexpr tt::CBIndex cb_w = tt::CBIndex::c_1;
        constexpr tt::CBIndex cb_scaler = tt::CBIndex::c_2;

        cb_reserve_back(cb_scaler, 1);
        fill_tile_bf16(get_write_ptr(cb_scaler), static_cast<uint16_t>(inv_n_bits >> 16));
        cb_push_back(cb_scaler, 1);

        uint32_t end_work = start_work + num_work;
        for (uint32_t wid = start_work; wid < end_work; ++wid) {
            uint32_t tm = wid / n_streams;
            uint32_t st = wid % n_streams;
            uint32_t x_base = (tm * n_streams + st) * n_tiles;
            uint32_t w_base = st * n_tiles;
            cb_reserve_back(cb_x, n_tiles);
            uint32_t lx = get_write_ptr(cb_x);
            for (uint32_t ti = 0; ti < n_tiles; ++ti) {
                noc_async_read_page(x_base + ti, s_x, lx + (ti << 11));
            }
            noc_async_read_barrier();
            cb_push_back(cb_x, n_tiles);
            for (uint32_t ti = 0; ti < n_tiles; ti += 8u) {
                uint32_t cur = (ti + 8u <= n_tiles) ? 8u : (n_tiles - ti);
                cb_reserve_back(cb_w, cur);
                uint32_t lw = get_write_ptr(cb_w);
                for (uint32_t j = 0; j < cur; ++j) {
                    noc_async_read_page(w_base + ti + j, s_w, lw + (j << 11));
                }
                noc_async_read_barrier();
                cb_push_back(cb_w, cur);
            }
        }
    } else if constexpr (MODE == 1u) {
        constexpr auto s_in_args = TensorAccessorArgs<(MODE - 1u) + 1u>();
        uint32_t in_addr = get_arg_val<uint32_t>(0);
        uint32_t start_tm = get_arg_val<uint32_t>(1);
        uint32_t num_tm = get_arg_val<uint32_t>(2);
        const auto s_in = TensorAccessor(s_in_args, in_addr);
        constexpr tt::CBIndex cb_in = tt::CBIndex::c_0;
        uint32_t end_tm = start_tm + num_tm;
        for (uint32_t tm = start_tm; tm < end_tm; ++tm) {
            uint32_t base = tm * 9u;
            for (uint32_t ti = 0; ti < 9u; ++ti) {
                cb_reserve_back(cb_in, 1);
                noc_async_read_page(base + ti, s_in, get_write_ptr(cb_in));
                noc_async_read_barrier();
                cb_push_back(cb_in, 1);
            }
        }
    } else if constexpr (MODE == 2u) {
        constexpr uint32_t n_streams = get_compile_time_arg_val((MODE - 2u) + 1u);
        constexpr uint32_t n_tiles = get_compile_time_arg_val((MODE - 2u) + 2u);
        constexpr auto s_norm_args = TensorAccessorArgs<(MODE - 2u) + 4u>();
        constexpr auto s_mix_args = TensorAccessorArgs<s_norm_args.next_compile_time_args_offset()>();

        uint32_t norm_addr = get_arg_val<uint32_t>(0);
        uint32_t mix_addr = get_arg_val<uint32_t>(1);
        uint32_t start_work = get_arg_val<uint32_t>(2);
        uint32_t num_work = get_arg_val<uint32_t>(3);

        const auto s_norm = TensorAccessor(s_norm_args, norm_addr);
        const auto s_mix = TensorAccessor(s_mix_args, mix_addr);

        constexpr tt::CBIndex cb_norm = tt::CBIndex::c_0;
        constexpr tt::CBIndex cb_mix = tt::CBIndex::c_1;

        uint32_t end_work = start_work + num_work;
        for (uint32_t wid = start_work; wid < end_work; ++wid) {
            uint32_t tm = wid / n_tiles;
            uint32_t td = wid % n_tiles;
            uint32_t base = tm * n_streams * n_tiles + td;
            cb_reserve_back(cb_norm, n_streams);
            cb_reserve_back(cb_mix, n_streams);
            uint32_t ln = get_write_ptr(cb_norm);
            uint32_t lm = get_write_ptr(cb_mix);
            for (uint32_t r = 0; r < n_streams; ++r) {
                noc_async_read_page(base + r * n_tiles, s_norm, ln + (r << 11));
                noc_async_read_page(base + r * n_tiles, s_mix, lm + (r << 11));
            }
            noc_async_read_barrier();
            cb_push_back(cb_norm, n_streams);
            cb_push_back(cb_mix, n_streams);
        }
    } else if constexpr (MODE == 3u) {
        constexpr uint32_t n_streams = get_compile_time_arg_val((MODE - 3u) + 1u);
        constexpr uint32_t n_tiles = get_compile_time_arg_val((MODE - 3u) + 2u);
        constexpr auto s_st_args = TensorAccessorArgs<(MODE - 3u) + 3u>();
        constexpr auto s_dt_args = TensorAccessorArgs<s_st_args.next_compile_time_args_offset()>();
        constexpr auto s_ig_args = TensorAccessorArgs<s_dt_args.next_compile_time_args_offset()>();

        uint32_t streams_addr = get_arg_val<uint32_t>(0);
        uint32_t delta_addr = get_arg_val<uint32_t>(1);
        uint32_t ig_addr = get_arg_val<uint32_t>(2);
        uint32_t start_work = get_arg_val<uint32_t>(3);
        uint32_t num_work = get_arg_val<uint32_t>(4);

        const auto s_st = TensorAccessor(s_st_args, streams_addr);
        const auto s_dt = TensorAccessor(s_dt_args, delta_addr);
        const auto s_ig = TensorAccessor(s_ig_args, ig_addr);

        constexpr tt::CBIndex cb_st = tt::CBIndex::c_0;
        constexpr tt::CBIndex cb_dt = tt::CBIndex::c_1;
        constexpr tt::CBIndex cb_gc = tt::CBIndex::c_2;
        constexpr tt::CBIndex cb_ig_raw = tt::CBIndex::c_3;

        uint32_t l1_ig = get_write_ptr(cb_ig_raw);
        uint32_t cached_tm = 0xFFFFFFFFu;
        uint32_t end_work = start_work + num_work;
        for (uint32_t wid = start_work; wid < end_work; ++wid) {
            uint32_t tm = wid / n_tiles;
            uint32_t td = wid % n_tiles;
            cb_reserve_back(cb_dt, 1);
            cb_reserve_back(cb_st, n_streams);
            uint32_t l_st = get_write_ptr(cb_st);
            if (tm != cached_tm) {
                cached_tm = tm;
                noc_async_read_page(tm, s_ig, l1_ig);
            }
            noc_async_read_page(tm * n_tiles + td, s_dt, get_write_ptr(cb_dt));
            uint32_t base = tm * n_streams * n_tiles + td;
            for (uint32_t r = 0u; r < n_streams; ++r) {
                noc_async_read_page(base + r * n_tiles, s_st, l_st + (r << 11));
            }
            noc_async_read_barrier();
            cb_reserve_back(cb_gc, n_streams);
            uint32_t l_gc = get_write_ptr(cb_gc);
            for (uint32_t r = 0u; r < n_streams; ++r) {
                build_col_bcast_from_inject(
                    reinterpret_cast<const uint16_t*>(l1_ig),
                    r,
                    reinterpret_cast<uint16_t*>(l_gc + (r << 11)));
            }
            cb_push_back(cb_dt, 1);
            cb_push_back(cb_st, n_streams);
            cb_push_back(cb_gc, n_streams);
        }
    } else if constexpr (MODE == 4u) {
        constexpr uint32_t n_streams = get_compile_time_arg_val((MODE - 4u) + 1u);
        constexpr uint32_t n_tiles = get_compile_time_arg_val((MODE - 4u) + 2u);
        constexpr auto s_rl_args = TensorAccessorArgs<(MODE - 4u) + 3u>();
        constexpr auto s_moe_args = TensorAccessorArgs<s_rl_args.next_compile_time_args_offset()>();
        constexpr auto s_sh_args = TensorAccessorArgs<s_moe_args.next_compile_time_args_offset()>();
        constexpr auto s_ig_args = TensorAccessorArgs<s_sh_args.next_compile_time_args_offset()>();
        constexpr auto s_st_args = TensorAccessorArgs<s_ig_args.next_compile_time_args_offset()>();

        uint32_t rl_addr = get_arg_val<uint32_t>(0);
        uint32_t moe_addr = get_arg_val<uint32_t>(1);
        uint32_t sh_addr = get_arg_val<uint32_t>(2);
        uint32_t ig_addr = get_arg_val<uint32_t>(3);
        uint32_t st_addr = get_arg_val<uint32_t>(4);
        uint32_t start_work = get_arg_val<uint32_t>(5);
        uint32_t num_work = get_arg_val<uint32_t>(6);
        uint32_t router_nt = get_arg_val<uint32_t>(7);

        const auto s_rl = TensorAccessor(s_rl_args, rl_addr);
        const auto s_moe = TensorAccessor(s_moe_args, moe_addr);
        const auto s_sh = TensorAccessor(s_sh_args, sh_addr);
        const auto s_ig = TensorAccessor(s_ig_args, ig_addr);
        const auto s_st = TensorAccessor(s_st_args, st_addr);

        constexpr tt::CBIndex cb_gsig = tt::CBIndex::c_0;
        constexpr tt::CBIndex cb_moe = tt::CBIndex::c_3;
        constexpr tt::CBIndex cb_sh = tt::CBIndex::c_4;
        constexpr tt::CBIndex cb_gc = tt::CBIndex::c_5;
        constexpr tt::CBIndex cb_st = tt::CBIndex::c_6;
        constexpr tt::CBIndex cb_ig_raw = tt::CBIndex::c_7;

        uint32_t l1_ig = get_write_ptr(cb_ig_raw);
        uint32_t cached_tm = 0xFFFFFFFFu;
        uint32_t end_work = start_work + num_work;
        for (uint32_t wid = start_work; wid < end_work; ++wid) {
            uint32_t tm = wid / n_tiles;
            uint32_t td = wid % n_tiles;
            cb_reserve_back(cb_gsig, 1);
            cb_reserve_back(cb_moe, 1);
            cb_reserve_back(cb_sh, 1);
            cb_reserve_back(cb_st, n_streams);
            uint32_t l_st = get_write_ptr(cb_st);
            noc_async_read_page(tm * router_nt + 8u, s_rl, get_write_ptr(cb_gsig));
            noc_async_read_page(tm * n_tiles + td, s_moe, get_write_ptr(cb_moe));
            noc_async_read_page(tm * n_tiles + td, s_sh, get_write_ptr(cb_sh));
            if (tm != cached_tm) {
                cached_tm = tm;
                noc_async_read_page(tm, s_ig, l1_ig);
            }
            uint32_t base_s = tm * n_streams * n_tiles + td;
            for (uint32_t r = 0u; r < n_streams; ++r) {
                noc_async_read_page(base_s + r * n_tiles, s_st, l_st + (r << 11));
            }
            noc_async_read_barrier();
            cb_reserve_back(cb_gc, n_streams);
            uint32_t l_gc = get_write_ptr(cb_gc);
            for (uint32_t r = 0u; r < n_streams; ++r) {
                build_col_bcast_from_inject(
                    reinterpret_cast<const uint16_t*>(l1_ig),
                    r,
                    reinterpret_cast<uint16_t*>(l_gc + (r << 11)));
            }
            cb_push_back(cb_gsig, 1);
            cb_push_back(cb_moe, 1);
            cb_push_back(cb_sh, 1);
            cb_push_back(cb_gc, n_streams);
            cb_push_back(cb_st, n_streams);
        }
    } else if constexpr (MODE == 5u) {
        if constexpr (SUB == 0u) {
            constexpr uint32_t n_streams = get_compile_time_arg_val((MODE - 5u) + (SUB - 0u) + 2u);
            constexpr uint32_t n_tiles = get_compile_time_arg_val((MODE - 5u) + (SUB - 0u) + 3u);
            constexpr uint32_t inv_sqrt_d_bits = get_compile_time_arg_val((MODE - 5u) + (SUB - 0u) + 4u);
            constexpr auto s_k_args = TensorAccessorArgs<(MODE - 5u) + (SUB - 0u) + 5u>();
            constexpr auto s_q_args = TensorAccessorArgs<s_k_args.next_compile_time_args_offset()>();
            constexpr auto s_v_args = TensorAccessorArgs<s_q_args.next_compile_time_args_offset()>();

            uint32_t k_addr = get_arg_val<uint32_t>(0);
            uint32_t q_addr = get_arg_val<uint32_t>(1);
            uint32_t v_addr = get_arg_val<uint32_t>(2);
            uint32_t start_work = get_arg_val<uint32_t>(3);
            uint32_t num_work = get_arg_val<uint32_t>(4);

            const auto s_k = TensorAccessor(s_k_args, k_addr);
            const auto s_q = TensorAccessor(s_q_args, q_addr);
            const auto s_v = TensorAccessor(s_v_args, v_addr);

            constexpr tt::CBIndex cb_k = tt::CBIndex::c_0;
            constexpr tt::CBIndex cb_q = tt::CBIndex::c_1;
            constexpr tt::CBIndex cb_ones = tt::CBIndex::c_2;
            constexpr tt::CBIndex cb_g = tt::CBIndex::c_3;
            constexpr tt::CBIndex cb_v = tt::CBIndex::c_4;
            constexpr tt::CBIndex cb_dot_fb = tt::CBIndex::c_17;

            float inv_sqrt_d;
            uint32_t isd_bits = inv_sqrt_d_bits;
            __builtin_memcpy(&inv_sqrt_d, &isd_bits, 4);

            cb_reserve_back(cb_ones, 1);
            fill_tile_bf16(get_write_ptr(cb_ones), 0x3F80u);
            cb_push_back(cb_ones, 1);

            uint32_t end_work = start_work + num_work;
            for (uint32_t wid = start_work; wid < end_work; ++wid) {
                uint32_t tm = wid / n_streams;
                uint32_t st = wid % n_streams;
                uint32_t kq_base = (tm * n_streams + st) * n_tiles;
                uint32_t v_base = tm * n_tiles;
                for (uint32_t ti = 0; ti < n_tiles; ++ti) {
                    cb_reserve_back(cb_k, 1);
                    cb_reserve_back(cb_q, 1);
                    noc_async_read_page(kq_base + ti, s_k, get_write_ptr(cb_k));
                    noc_async_read_page(kq_base + ti, s_q, get_write_ptr(cb_q));
                    noc_async_read_barrier();
                    cb_push_back(cb_k, 1);
                    cb_push_back(cb_q, 1);
                }
                cb_wait_front(cb_dot_fb, 1);
                const uint16_t* dot_p = reinterpret_cast<const uint16_t*>(get_read_ptr(cb_dot_fb));
                cb_reserve_back(cb_g, 1);
                uint16_t* g_p = reinterpret_cast<uint16_t*>(get_write_ptr(cb_g));
                uint32_t* g32 = reinterpret_cast<uint32_t*>(g_p);
                for (uint32_t i = 0; i < 512u; ++i) {
                    g32[i] = 0u;
                }
                for (uint32_t r = 0; r < 32u; ++r) {
                    float d = bf16_to_f32(dot_p[tile_elem_off(r, 0u)]) * inv_sqrt_d;
                    float ad = (d < 0.0f) ? -d : d;
                    if (ad < 1e-6f) {
                        ad = 1e-6f;
                    }
                    float mag = fast_sqrt_f32(ad);
                    float sgn = (d > 0.0f) ? 1.0f : ((d < 0.0f) ? -1.0f : 0.0f);
                    g_p[tile_elem_off(r, 0u)] = f32_to_bf16(fast_sigmoid_f32(sgn * mag));
                }
                cb_pop_front(cb_dot_fb, 1);
                cb_push_back(cb_g, 1);
                for (uint32_t ti = 0; ti < n_tiles; ++ti) {
                    cb_reserve_back(cb_v, 1);
                    noc_async_read_page(v_base + ti, s_v, get_write_ptr(cb_v));
                    noc_async_read_barrier();
                    cb_push_back(cb_v, 1);
                }
            }
        } else if constexpr (SUB == 1u || SUB == 3u) {
            constexpr uint32_t hc_tiles = 256u;
            constexpr auto s_ctrl_args = TensorAccessorArgs<(MODE - 5u) + (SUB - SUB) + 5u>();
            constexpr auto s_gv_args = TensorAccessorArgs<s_ctrl_args.next_compile_time_args_offset()>();
            constexpr auto s_gvn_args = TensorAccessorArgs<s_gv_args.next_compile_time_args_offset()>();
            constexpr auto s_cw_args = TensorAccessorArgs<s_gvn_args.next_compile_time_args_offset()>();
            constexpr auto s_cs_args = TensorAccessorArgs<s_cw_args.next_compile_time_args_offset()>();
            constexpr auto s_st_args = TensorAccessorArgs<s_cs_args.next_compile_time_args_offset()>();

            uint32_t ctrl_addr = get_arg_val<uint32_t>(0);
            uint32_t gv_addr = get_arg_val<uint32_t>(1);
            uint32_t gvn_addr = get_arg_val<uint32_t>(2);
            uint32_t cw_addr = get_arg_val<uint32_t>(3);
            uint32_t cs_addr = get_arg_val<uint32_t>(4);
            uint32_t st_addr = get_arg_val<uint32_t>(5);
            uint32_t start_td = get_arg_val<uint32_t>(6);
            uint32_t num_td = get_arg_val<uint32_t>(7);
            uint32_t mt_rt = get_arg_val<uint32_t>(8);

            const auto s_ctrl = TensorAccessor(s_ctrl_args, ctrl_addr);
            const auto s_gv = TensorAccessor(s_gv_args, gv_addr);
            const auto s_gvn = TensorAccessor(s_gvn_args, gvn_addr);
            const auto s_cw = TensorAccessor(s_cw_args, cw_addr);
            const auto s_cs = TensorAccessor(s_cs_args, cs_addr);
            const auto s_st = TensorAccessor(s_st_args, st_addr);

            constexpr tt::CBIndex cb_tap = tt::CBIndex::c_0;
            constexpr tt::CBIndex cb_cw = tt::CBIndex::c_1;
            constexpr tt::CBIndex cb_gv = tt::CBIndex::c_2;
            constexpr tt::CBIndex cb_st = tt::CBIndex::c_3;
            constexpr tt::CBIndex cb_ctrl = tt::CBIndex::c_4;
            constexpr tt::CBIndex cb_state = tt::CBIndex::c_5;
            constexpr tt::CBIndex cb_prev = tt::CBIndex::c_6;
            constexpr tt::CBIndex cb_cur = tt::CBIndex::c_7;
            constexpr tt::CBIndex cb_state_out = tt::CBIndex::c_8;

            uint32_t l1_ctrl = get_write_ptr(cb_ctrl);
            uint32_t l1_state = get_write_ptr(cb_state);
            uint32_t l1_prev = get_write_ptr(cb_prev);
            uint32_t l1_cur = get_write_ptr(cb_cur);
            uint32_t l1_state_out = get_write_ptr(cb_state_out);

            if constexpr (SUB == 3u) {
                noc_async_read(s_ctrl.get_noc_addr(0u), l1_ctrl, 64u);
            } else {
                noc_async_read_page(0, s_ctrl, l1_ctrl);
            }
            noc_async_read_barrier();
            invalidate_l1_cache();
            const BhCtrlHeaderLocal* hdr = reinterpret_cast<const BhCtrlHeaderLocal*>(l1_ctrl);
            uint32_t m_tokens = hdr->m_tokens;
            uint32_t pos0 = hdr->pos0;
            uint32_t is_tree = hdr->is_tree;
            uint32_t max_tok = mt_rt << 5;
            if (m_tokens > max_tok) {
                m_tokens = max_tok;
            }
            if (is_tree && m_tokens > 32u) {
                m_tokens = 32u;
            }

            if constexpr (SUB == 3u) {
                cb_reserve_back(cb_prev, 7);
                uint32_t l_sh = get_write_ptr(cb_prev);
                for (uint32_t m = 0u; m < 7u; ++m) {
                    uint32_t* zp = reinterpret_cast<uint32_t*>(l_sh + (m << 11));
                    for (uint32_t zi = 0u; zi < 512u; ++zi) zp[zi] = 0u;
                }
                uint16_t* s0 = reinterpret_cast<uint16_t*>(l_sh + (0u << 11));
                uint16_t* s1 = reinterpret_cast<uint16_t*>(l_sh + (1u << 11));
                uint16_t* s2 = reinterpret_cast<uint16_t*>(l_sh + (2u << 11));
                uint16_t* t0 = reinterpret_cast<uint16_t*>(l_sh + (3u << 11));
                uint16_t* t1 = reinterpret_cast<uint16_t*>(l_sh + (4u << 11));
                uint16_t* t2 = reinterpret_cast<uint16_t*>(l_sh + (5u << 11));
                uint16_t* id = reinterpret_cast<uint16_t*>(l_sh + (6u << 11));
                for (uint32_t r = 0u; r < 32u; ++r) {
                    id[tile_elem_off(r, r)] = 0x3F80u;
                    if (r >= 3u) s0[tile_elem_off(r, r - 3u)] = 0x3F80u;
                    if (r >= 2u) s1[tile_elem_off(r, r - 2u)] = 0x3F80u;
                    if (r >= 1u) s2[tile_elem_off(r, r - 1u)] = 0x3F80u;
                }
                t0[tile_elem_off(0u, 29u)] = 0x3F80u;
                t0[tile_elem_off(1u, 30u)] = 0x3F80u;
                t0[tile_elem_off(2u, 31u)] = 0x3F80u;
                t1[tile_elem_off(0u, 30u)] = 0x3F80u;
                t1[tile_elem_off(1u, 31u)] = 0x3F80u;
                t2[tile_elem_off(0u, 31u)] = 0x3F80u;
                cb_push_back(cb_prev, 7);

                uint32_t end_td = start_td + num_td;
                uint32_t ring_pos = 0u;
                for (uint32_t td = start_td; td < end_td; ++td) {
                    if (pos0 != 0u) {
                        noc_async_read_page(td, s_cs, l1_state);
                    } else {
                        uint32_t* stz = reinterpret_cast<uint32_t*>(l1_state);
                        for (uint32_t zi = 0u; zi < 512u; ++zi) stz[zi] = 0u;
                    }
                    cb_reserve_back(cb_cw, 4);
                    uint32_t l_cw = get_write_ptr(cb_cw);
                    for (uint32_t tap = 0u; tap < 4u; ++tap) {
                        noc_async_read_page(tap * hc_tiles + td, s_cw, l_cw + (tap << 11));
                    }
                    noc_async_read_barrier();
                    cb_push_back(cb_cw, 4);

                    cb_reserve_back(cb_cur, 1);
                    uint32_t l_p0 = get_write_ptr(cb_cur);
                    uint32_t* p0z = reinterpret_cast<uint32_t*>(l_p0);
                    for (uint32_t zi = 0u; zi < 512u; ++zi) p0z[zi] = 0u;
                    const uint16_t* sp = reinterpret_cast<const uint16_t*>(l1_state);
                    uint16_t* p0 = reinterpret_cast<uint16_t*>(l_p0);
                    copy_tile_row(sp, 0u, p0, 29u);
                    copy_tile_row(sp, 1u, p0, 30u);
                    copy_tile_row(sp, 2u, p0, 31u);
                    cb_push_back(cb_cur, 1);

                    uint32_t* so32 = reinterpret_cast<uint32_t*>(l1_state_out);
                    for (uint32_t zi = 0u; zi < 512u; ++zi) so32[zi] = 0u;
                    uint16_t* so = reinterpret_cast<uint16_t*>(l1_state_out);
                    uint32_t tm = 0u;
                    while (tm < mt_rt) {
                        uint32_t rem = mt_rt - tm;
                        uint32_t contig = 8u - ring_pos;
                        uint32_t cur_n = (rem < 4u) ? rem : 4u;
                        if (cur_n > contig) {
                            cur_n = contig;
                        }
                        cb_reserve_back(cb_tap, cur_n);
                        cb_reserve_back(cb_gv, cur_n);
                        cb_reserve_back(cb_st, cur_n);
                        uint32_t l_dst = get_write_ptr(cb_tap);
                        uint32_t l_gv = get_write_ptr(cb_gv);
                        uint32_t l_st = get_write_ptr(cb_st);
                        for (uint32_t i = 0u; i < cur_n; ++i) {
                            uint32_t page = (tm + i) * hc_tiles + td;
                            noc_async_read_page(page, s_gvn, l_dst + (i << 11));
                            noc_async_read_page(page, s_gv, l_gv + (i << 11));
                            noc_async_read_page(page, s_st, l_st + (i << 11));
                        }
                        noc_async_read_barrier();
                        for (uint32_t h = 0u; h < 3u; ++h) {
                            int32_t pos = static_cast<int32_t>(m_tokens) + static_cast<int32_t>(h) - 3;
                            if (pos < 0) {
                                if (tm == 0u) {
                                    copy_tile_row(sp, static_cast<uint32_t>(pos + 3), so, h);
                                }
                            } else {
                                uint32_t ptm = static_cast<uint32_t>(pos) >> 5;
                                if (ptm >= tm && ptm < tm + cur_n) {
                                    const uint16_t* src_p = reinterpret_cast<const uint16_t*>(l_dst + ((ptm - tm) << 11));
                                    copy_tile_row(src_p, static_cast<uint32_t>(pos) & 31u, so, h);
                                }
                            }
                        }
                        cb_push_back(cb_tap, cur_n);
                        cb_push_back(cb_gv, cur_n);
                        cb_push_back(cb_st, cur_n);
                        ring_pos = (ring_pos + cur_n) & 7u;
                        tm += cur_n;
                    }
                    noc_async_write_page(td, s_cs, l1_state_out);
                    noc_async_writes_flushed();
                }
                noc_async_write_barrier();
                return;
            }

            uint32_t end_td = start_td + num_td;
            const bool multi_seq = ((hdr->pad2 & 1u) != 0u);
            uint32_t mst_addr = 0u;
            uint32_t ple_idx = 0u;
            uint32_t l1_mst = 0u;
            if constexpr (SUB == 1u) {
                if (multi_seq) {
                    constexpr auto s_mst_args = TensorAccessorArgs<s_st_args.next_compile_time_args_offset()>();
                    mst_addr = get_arg_val<uint32_t>(9);
                    ple_idx = get_arg_val<uint32_t>(10);
                    const auto s_mst = TensorAccessor(s_mst_args, mst_addr);
                    constexpr tt::CBIndex cb_mst = tt::CBIndex::c_9;
                    l1_mst = get_write_ptr(cb_mst);
                    noc_async_read_page(ple_idx, s_mst, l1_mst);
                    noc_async_read_barrier();
                    invalidate_l1_cache();
                }
            }
            if constexpr (SUB == 1u) {
                if (multi_seq) {
                    const uint32_t* mst_u32 = reinterpret_cast<const uint32_t*>(l1_mst);
                    const uint32_t* ple_addrs = mst_u32 + 32u;
                    uint32_t nb = (m_tokens > 16u) ? 16u : m_tokens;
                    for (uint32_t td = start_td; td < end_td; ++td) {
                        cb_reserve_back(cb_cw, 4);
                        uint32_t l_cw = get_write_ptr(cb_cw);
                        for (uint32_t tap = 0u; tap < 4u; ++tap) {
                            noc_async_read_page(tap * hc_tiles + td, s_cw, l_cw + (tap << 11));
                        }
                        noc_async_read_page(td, s_gvn, l1_cur);
                        cb_reserve_back(cb_gv, 1);
                        cb_reserve_back(cb_st, 1);
                        noc_async_read_page(td, s_gv, get_write_ptr(cb_gv));
                        noc_async_read_page(td, s_st, get_write_ptr(cb_st));
                        noc_async_read_barrier();
                        cb_push_back(cb_cw, 4);

                        cb_reserve_back(cb_tap, 4);
                        uint32_t l_tap = get_write_ptr(cb_tap);
                        for (uint32_t tap = 0u; tap < 4u; ++tap) {
                            uint32_t* z = reinterpret_cast<uint32_t*>(l_tap + (tap << 11));
                            for (uint32_t zi = 0u; zi < 512u; ++zi) z[zi] = 0u;
                        }
                        uint16_t* dp0 = reinterpret_cast<uint16_t*>(l_tap);
                        uint16_t* dp1 = reinterpret_cast<uint16_t*>(l_tap + (1u << 11));
                        uint16_t* dp2 = reinterpret_cast<uint16_t*>(l_tap + (2u << 11));
                        uint16_t* dp3 = reinterpret_cast<uint16_t*>(l_tap + (3u << 11));
                        const uint16_t* cur_p = reinterpret_cast<const uint16_t*>(l1_cur);
                        uint16_t* so = reinterpret_cast<uint16_t*>(l1_state_out);
                        uint32_t* so32 = reinterpret_cast<uint32_t*>(so);
                        for (uint32_t zi = 0u; zi < 512u; ++zi) so32[zi] = 0u;

                        for (uint32_t r = 0u; r < nb; ++r) {
                            uint32_t seq_r = (r < 8u) ? (hdr->tail_pad[r] & 15u) : ((static_cast<uint32_t>(hdr->parent[r]) >> 16) & 15u);
                            uint32_t cs_r_addr = ple_addrs[seq_r];
                            const auto s_cs_r = TensorAccessor(s_cs_args, cs_r_addr);
                            if (hdr->pos_ids[r] != 0) {
                                noc_async_read_page(td, s_cs_r, l1_state);
                                noc_async_read_barrier();
                                invalidate_l1_cache();
                            } else {
                                uint32_t* stz = reinterpret_cast<uint32_t*>(l1_state);
                                for (uint32_t zi = 0u; zi < 512u; ++zi) stz[zi] = 0u;
                            }
                            const uint16_t* state_p = reinterpret_cast<const uint16_t*>(l1_state);
                            copy_tile_row(state_p, 0u, dp0, r);
                            copy_tile_row(state_p, 1u, dp1, r);
                            copy_tile_row(state_p, 2u, dp2, r);
                            copy_tile_row(cur_p, r, dp3, r);
                            copy_tile_row(state_p, 1u, so, 0u);
                            copy_tile_row(state_p, 2u, so, 1u);
                            copy_tile_row(cur_p, r, so, 2u);
                            noc_async_write_page(td, s_cs_r, l1_state_out);
                            noc_async_write_barrier();
                        }
                        cb_push_back(cb_tap, 4);
                        cb_push_back(cb_gv, 1);
                        cb_push_back(cb_st, 1);
                    }
                    return;
                }
            }
            for (uint32_t td = start_td; td < end_td; ++td) {
                if (pos0 != 0u) {
                    noc_async_read_page(td, s_cs, l1_state);
                } else {
                    uint32_t* stz = reinterpret_cast<uint32_t*>(l1_state);
                    for (uint32_t zi = 0u; zi < 512u; ++zi) stz[zi] = 0u;
                }
                cb_reserve_back(cb_cw, 4);
                uint32_t l_cw = get_write_ptr(cb_cw);
                for (uint32_t tap = 0; tap < 4u; ++tap) {
                    noc_async_read_page(tap * hc_tiles + td, s_cw, l_cw + (tap << 11));
                }
                for (uint32_t tm = 0u; tm < mt_rt; ++tm) {
                    noc_async_read_page(tm * hc_tiles + td, s_gvn, l1_cur + (tm << 11));
                }
                noc_async_read_barrier();
                cb_push_back(cb_cw, 4);

                const uint16_t* state_p = reinterpret_cast<const uint16_t*>(l1_state);
                for (uint32_t tm = 0; tm < mt_rt; ++tm) {
                    uint32_t page = tm * hc_tiles + td;
                    cb_reserve_back(cb_gv, 1);
                    cb_reserve_back(cb_st, 1);
                    noc_async_read_page(page, s_gv, get_write_ptr(cb_gv));
                    noc_async_read_page(page, s_st, get_write_ptr(cb_st));
                    const uint16_t* cur_p = reinterpret_cast<const uint16_t*>(l1_cur + (tm << 11));
                    const uint16_t* prev_p = (tm > 0u) ? reinterpret_cast<const uint16_t*>(l1_cur + ((tm - 1u) << 11)) : state_p;
                    cb_reserve_back(cb_tap, 4);
                    uint32_t l_tap = get_write_ptr(cb_tap);
                    if (!is_tree && ((tm + 1u) << 5) <= m_tokens) {
                        const uint32_t* c32 = reinterpret_cast<const uint32_t*>(cur_p);
                        uint32_t* d3 = reinterpret_cast<uint32_t*>(l_tap + (3u << 11));
                        for (uint32_t i = 0u; i < 512u; ++i) {
                            d3[i] = c32[i];
                        }
                        uint16_t* dp0 = reinterpret_cast<uint16_t*>(l_tap);
                        uint16_t* dp1 = reinterpret_cast<uint16_t*>(l_tap + (1u << 11));
                        uint16_t* dp2 = reinterpret_cast<uint16_t*>(l_tap + (2u << 11));
                        uint32_t pr0 = (tm == 0u) ? 0u : 29u;
                        uint32_t pr1 = (tm == 0u) ? 1u : 30u;
                        uint32_t pr2 = (tm == 0u) ? 2u : 31u;
                        copy_tile_row(prev_p, pr0, dp0, 0u);
                        copy_tile_row(prev_p, pr1, dp0, 1u);
                        copy_tile_row(prev_p, pr2, dp0, 2u);
                        copy_tile_row(prev_p, pr1, dp1, 0u);
                        copy_tile_row(prev_p, pr2, dp1, 1u);
                        copy_tile_row(cur_p, 0u, dp1, 2u);
                        copy_tile_row(prev_p, pr2, dp2, 0u);
                        copy_tile_row(cur_p, 0u, dp2, 1u);
                        copy_tile_row(cur_p, 1u, dp2, 2u);
                        for (uint32_t r = 3u; r < 32u; ++r) {
                            copy_tile_row(cur_p, r - 3u, dp0, r);
                            copy_tile_row(cur_p, r - 2u, dp1, r);
                            copy_tile_row(cur_p, r - 1u, dp2, r);
                        }
                    } else {
                        for (uint32_t r = 0; r < 32u; ++r) {
                            uint32_t t = (tm << 5) + r;
                            if (t >= m_tokens) {
                                for (uint32_t tap = 0; tap < 4u; ++tap) {
                                    zero_tile_row(reinterpret_cast<uint16_t*>(l_tap + (tap << 11)), r);
                                }
                                continue;
                            }
                            if (is_tree) {
                                int32_t nodes[4];
                                int32_t cur_nid = static_cast<int32_t>(t);
                                for (uint32_t back = 0; back < 4u; ++back) {
                                    nodes[3u - back] = cur_nid;
                                    cur_nid = (cur_nid >= 0) ? hdr->parent[cur_nid] : (cur_nid - 1);
                                }
                                for (uint32_t tap = 0; tap < 4u; ++tap) {
                                    uint16_t* dp = reinterpret_cast<uint16_t*>(l_tap + (tap << 11));
                                    int32_t nid = nodes[tap];
                                    if (nid >= 0) {
                                        copy_tile_row(cur_p, static_cast<uint32_t>(nid), dp, r);
                                    } else {
                                        int32_t hs = 3 + nid;
                                        if (hs >= 0 && hs < 3) {
                                            copy_tile_row(state_p, static_cast<uint32_t>(hs), dp, r);
                                        } else {
                                            zero_tile_row(dp, r);
                                        }
                                    }
                                }
                            } else {
                                for (uint32_t tap = 0; tap < 4u; ++tap) {
                                    uint16_t* dp = reinterpret_cast<uint16_t*>(l_tap + (tap << 11));
                                    int32_t src_t = static_cast<int32_t>(t) - 3 + static_cast<int32_t>(tap);
                                    if (src_t < 0) {
                                        copy_tile_row(state_p, static_cast<uint32_t>(src_t + 3), dp, r);
                                    } else if (static_cast<uint32_t>(src_t) < (tm << 5)) {
                                        copy_tile_row(prev_p, static_cast<uint32_t>(src_t) & 31u, dp, r);
                                    } else {
                                        copy_tile_row(cur_p, static_cast<uint32_t>(src_t) & 31u, dp, r);
                                    }
                                }
                            }
                        }
                    }
                    cb_push_back(cb_tap, 4);
                    noc_async_read_barrier();
                    cb_push_back(cb_gv, 1);
                    cb_push_back(cb_st, 1);

                    if (!is_tree && tm + 1u == mt_rt) {
                        uint16_t* so = reinterpret_cast<uint16_t*>(l1_state_out);
                        uint32_t* so32 = reinterpret_cast<uint32_t*>(so);
                        for (uint32_t i = 0; i < 512u; ++i) {
                            so32[i] = 0u;
                        }
                        for (uint32_t h = 0; h < 3u; ++h) {
                            int32_t pos = static_cast<int32_t>(m_tokens) + static_cast<int32_t>(h) - 3;
                            if (pos < 0) {
                                copy_tile_row(state_p, static_cast<uint32_t>(pos + 3), so, h);
                            } else {
                                uint32_t ptm = static_cast<uint32_t>(pos) >> 5;
                                uint32_t pr = static_cast<uint32_t>(pos) & 31u;
                                const uint16_t* src_p = reinterpret_cast<const uint16_t*>(l1_cur + (ptm << 11));
                                copy_tile_row(src_p, pr, so, h);
                            }
                        }
                        noc_async_write_page(td, s_cs, l1_state_out);
                        noc_async_write_barrier();
                    }
                }
            }
        } else if constexpr (SUB == 2u) {
            constexpr auto s_ctrl_args = TensorAccessorArgs<(MODE - 5u) + (SUB - 2u) + 2u>();
            constexpr auto s_gvn_args = TensorAccessorArgs<s_ctrl_args.next_compile_time_args_offset()>();
            constexpr auto s_cs_args = TensorAccessorArgs<s_gvn_args.next_compile_time_args_offset()>();

            uint32_t ctrl_addr = get_arg_val<uint32_t>(0);
            uint32_t gvn_addr = get_arg_val<uint32_t>(1);
            uint32_t cs_addr = get_arg_val<uint32_t>(2);
            uint32_t start_td = get_arg_val<uint32_t>(3);
            uint32_t num_td = get_arg_val<uint32_t>(4);

            const auto s_ctrl = TensorAccessor(s_ctrl_args, ctrl_addr);
            const auto s_gvn = TensorAccessor(s_gvn_args, gvn_addr);
            const auto s_cs = TensorAccessor(s_cs_args, cs_addr);

            constexpr tt::CBIndex cb_ctrl = tt::CBIndex::c_0;
            constexpr tt::CBIndex cb_state = tt::CBIndex::c_1;
            constexpr tt::CBIndex cb_gvn = tt::CBIndex::c_2;
            constexpr tt::CBIndex cb_state_out = tt::CBIndex::c_3;

            uint32_t l1_ctrl = get_write_ptr(cb_ctrl);
            uint32_t l1_state = get_write_ptr(cb_state);
            uint32_t l1_gvn = get_write_ptr(cb_gvn);
            uint32_t l1_state_out = get_write_ptr(cb_state_out);

            if constexpr (SUB == 3u) {
                noc_async_read(s_ctrl.get_noc_addr(0u), l1_ctrl, 64u);
            } else {
                noc_async_read_page(0, s_ctrl, l1_ctrl);
            }
            noc_async_read_barrier();
            invalidate_l1_cache();
            const BhCtrlHeaderLocal* hdr = reinterpret_cast<const BhCtrlHeaderLocal*>(l1_ctrl);
            uint32_t n_acc = hdr->n_acc_prev;
            uint32_t pos0 = hdr->pos0;
            if (n_acc == 0u) {
                return;
            }
            if (n_acc > 32u) {
                n_acc = 32u;
            }
            uint32_t end_td = start_td + num_td;
            for (uint32_t td = start_td; td < end_td; ++td) {
                if (pos0 != 0u) {
                    noc_async_read_page(td, s_cs, l1_state);
                } else {
                    uint32_t* stz = reinterpret_cast<uint32_t*>(l1_state);
                    for (uint32_t zi = 0u; zi < 512u; ++zi) stz[zi] = 0u;
                }
                noc_async_read_page(td, s_gvn, l1_gvn);
                noc_async_read_barrier();
                const uint16_t* sp = reinterpret_cast<const uint16_t*>(l1_state);
                const uint16_t* gp = reinterpret_cast<const uint16_t*>(l1_gvn);
                uint16_t* dp = reinterpret_cast<uint16_t*>(l1_state_out);
                uint32_t* d32 = reinterpret_cast<uint32_t*>(dp);
                for (uint32_t i = 0; i < 512u; ++i) {
                    d32[i] = 0u;
                }
                for (uint32_t h = 0; h < 3u; ++h) {
                    int32_t idx = static_cast<int32_t>(n_acc) - 3 + static_cast<int32_t>(h);
                    if (idx < 0) {
                        copy_tile_row(sp, static_cast<uint32_t>(idx + 3), dp, h);
                    } else {
                        copy_tile_row(gp, static_cast<uint32_t>(hdr->prev_path[idx]) & 31u, dp, h);
                    }
                }
                noc_async_write_page(td, s_cs, l1_state_out);
                noc_async_write_barrier();
            }
        }
    } else if constexpr (MODE == 7u) {
        constexpr uint32_t n_streams = get_compile_time_arg_val((MODE - 7u) + 1u);
        constexpr uint32_t n_tiles = get_compile_time_arg_val((MODE - 7u) + 2u);
        constexpr uint32_t inv_n_bits = get_compile_time_arg_val((MODE - 7u) + 3u);
        constexpr uint32_t mcast_role = get_compile_time_arg_val((MODE - 7u) + 4u);
        constexpr auto s_st_args = TensorAccessorArgs<(MODE - 7u) + 5u>();
        constexpr auto s_dt_args = TensorAccessorArgs<s_st_args.next_compile_time_args_offset()>();
        constexpr auto s_ig_args = TensorAccessorArgs<s_dt_args.next_compile_time_args_offset()>();
        constexpr auto s_w_args = TensorAccessorArgs<s_ig_args.next_compile_time_args_offset()>();

        uint32_t st_addr = get_arg_val<uint32_t>(0);
        uint32_t dt_addr = get_arg_val<uint32_t>(1);
        uint32_t ig_addr = get_arg_val<uint32_t>(2);
        uint32_t w_addr = get_arg_val<uint32_t>(3);
        uint32_t st = get_arg_val<uint32_t>(4);
        uint32_t tm_start = get_arg_val<uint32_t>(5);
        uint32_t num_tm = get_arg_val<uint32_t>(6);
        uint32_t mx0 = get_arg_val<uint32_t>(7);
        uint32_t my0 = get_arg_val<uint32_t>(8);
        uint32_t mx1 = get_arg_val<uint32_t>(9);
        uint32_t my1 = get_arg_val<uint32_t>(10);
        uint32_t n_dests = get_arg_val<uint32_t>(11);
        uint32_t sender_x = get_arg_val<uint32_t>(12);
        uint32_t sender_y = get_arg_val<uint32_t>(13);
        uint32_t sender_sem_id = get_arg_val<uint32_t>(14);
        uint32_t recv_sem_id = get_arg_val<uint32_t>(15);
        uint32_t valid_sem_id = get_arg_val<uint32_t>(16);

        const auto s_st = TensorAccessor(s_st_args, st_addr);
        const auto s_dt = TensorAccessor(s_dt_args, dt_addr);
        const auto s_ig = TensorAccessor(s_ig_args, ig_addr);
        const auto s_w = TensorAccessor(s_w_args, w_addr);

        constexpr tt::CBIndex cb_st = tt::CBIndex::c_0;
        constexpr tt::CBIndex cb_dt = tt::CBIndex::c_1;
        constexpr tt::CBIndex cb_gc = tt::CBIndex::c_2;
        constexpr tt::CBIndex cb_w = tt::CBIndex::c_3;
        constexpr tt::CBIndex cb_scaler = tt::CBIndex::c_4;
        constexpr tt::CBIndex cb_ig_raw = tt::CBIndex::c_5;

        const uint32_t sender_sem_addr = get_semaphore(sender_sem_id);
        const uint32_t recv_sem_addr = get_semaphore(recv_sem_id);
        const uint32_t valid_sem_addr = get_semaphore(valid_sem_id);
        volatile tt_l1_ptr uint32_t* sender_sem_ptr = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(sender_sem_addr);
        volatile tt_l1_ptr uint32_t* recv_sem_ptr = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(recv_sem_addr);
        const uint64_t sender_sem_noc = get_noc_addr(sender_x, sender_y, sender_sem_addr);
        const uint64_t recv_sem_mcast = get_noc_multicast_addr(mx0, my0, mx1, my1, recv_sem_addr);

        cb_reserve_back(cb_scaler, 1);
        uint32_t l_sc = get_write_ptr(cb_scaler);
        fill_tile_bf16(l_sc, static_cast<uint16_t>(inv_n_bits >> 16));
        const uint32_t f_sc = *reinterpret_cast<const volatile uint32_t*>(l_sc + 2044u);
        asm volatile("addi zero, %0, 0" :: "r"(f_sc) : "memory");
        cb_push_back(cb_scaler, 1);

        cb_reserve_back(cb_w, n_tiles);
        uint32_t lw = get_write_ptr(cb_w);
        uint32_t w_base = st * n_tiles;
        for (uint32_t ti = 0u; ti < n_tiles; ++ti) {
            noc_async_read_page(w_base + ti, s_w, lw + (ti << 11));
        }
        noc_async_read_barrier();
        cb_push_back(cb_w, n_tiles);

        uint32_t l1_ig = get_write_ptr(cb_ig_raw);
        uint32_t tm_end = tm_start + num_tm;
        for (uint32_t tm = tm_start; tm < tm_end; ++tm) {
            if constexpr (mcast_role == 2u) {
                noc_semaphore_set(recv_sem_ptr, 0u);
                { const uint32_t _sf = *(recv_sem_ptr); asm volatile("addi zero, %0, 0" :: "r"(_sf) : "memory"); }
                noc_semaphore_inc(sender_sem_noc, 1u);
                noc_async_atomic_barrier();
                noc_semaphore_wait(recv_sem_ptr, 1u);
            } else {
                noc_async_read_page(tm, s_ig, l1_ig);
                noc_async_read_barrier();
                if constexpr (mcast_role == 1u) {
                    if (n_dests > 0u) {
                        noc_semaphore_wait(sender_sem_ptr, n_dests);
                        noc_semaphore_set(sender_sem_ptr, 0u);
                        { const uint32_t _sf = *(sender_sem_ptr); asm volatile("addi zero, %0, 0" :: "r"(_sf) : "memory"); }
                        noc_async_write_multicast(l1_ig, get_noc_multicast_addr(mx0, my0, mx1, my1, l1_ig), 2048u, n_dests);
                        noc_async_write_barrier();
                        noc_semaphore_set_multicast(valid_sem_addr, recv_sem_mcast, n_dests);
                        noc_async_writes_flushed();
                    }
                }
            }
            cb_reserve_back(cb_gc, 1);
            uint32_t l_gc = get_write_ptr(cb_gc);
            build_col_bcast_from_inject(
                reinterpret_cast<const uint16_t*>(l1_ig),
                st,
                reinterpret_cast<uint16_t*>(l_gc));
            const uint32_t f_gc = *reinterpret_cast<const volatile uint32_t*>(l_gc + 1504u);
            asm volatile("addi zero, %0, 0" :: "r"(f_gc) : "memory");
            cb_push_back(cb_gc, 1);

            uint32_t s_base = (tm * n_streams + st) * n_tiles;
            uint32_t d_base = tm * n_tiles;
            const uint32_t dt_tb = get_tile_size(cb_dt);
            for (uint32_t ti = 0u; ti < n_tiles; ti += 16u) {
                uint32_t cur = (ti + 16u <= n_tiles) ? 16u : (n_tiles - ti);
                cb_reserve_back(cb_st, cur);
                cb_reserve_back(cb_dt, cur);
                uint32_t ls = get_write_ptr(cb_st);
                uint32_t ld = get_write_ptr(cb_dt);
                if constexpr (mcast_role == 2u) {
                    noc_semaphore_set(recv_sem_ptr, 0u);
                    { const uint32_t _sf = *(recv_sem_ptr); asm volatile("addi zero, %0, 0" :: "r"(_sf) : "memory"); }
                    noc_semaphore_inc(sender_sem_noc, 1u);
                    noc_async_atomic_barrier();
                    for (uint32_t j = 0u; j < cur; ++j) {
                        noc_async_read_page(s_base + ti + j, s_st, ls + (j << 11));
                    }
                    noc_async_read_barrier();
                    noc_semaphore_wait(recv_sem_ptr, 1u);
                } else {
                    for (uint32_t j = 0u; j < cur; ++j) {
                        noc_async_read_page(d_base + ti + j, s_dt, ld + j * dt_tb);
                        noc_async_read_page(s_base + ti + j, s_st, ls + (j << 11));
                    }
                    noc_async_read_barrier();
                    if constexpr (mcast_role == 1u) {
                        if (n_dests > 0u) {
                            noc_semaphore_wait(sender_sem_ptr, n_dests);
                            noc_semaphore_set(sender_sem_ptr, 0u);
                            { const uint32_t _sf = *(sender_sem_ptr); asm volatile("addi zero, %0, 0" :: "r"(_sf) : "memory"); }
                            noc_async_write_multicast(ld, get_noc_multicast_addr(mx0, my0, mx1, my1, ld), cur * dt_tb, n_dests);
                            noc_async_write_barrier();
                            noc_semaphore_set_multicast(valid_sem_addr, recv_sem_mcast, n_dests);
                            noc_async_writes_flushed();
                        }
                    }
                }
                cb_push_back(cb_st, cur);
                cb_push_back(cb_dt, cur);
            }
        }
        noc_async_write_barrier();
        noc_async_atomic_barrier();
    } else if constexpr (MODE == 8u) {
        constexpr uint32_t n_streams = get_compile_time_arg_val((MODE - 8u) + 1u);
        constexpr uint32_t n_tiles = get_compile_time_arg_val((MODE - 8u) + 2u);
        constexpr uint32_t inv_n_bits = get_compile_time_arg_val((MODE - 8u) + 3u);
        constexpr uint32_t mcast_role = get_compile_time_arg_val((MODE - 8u) + 4u);
        constexpr auto s_rl_args = TensorAccessorArgs<(MODE - 8u) + 5u>();
        constexpr auto s_moe_args = TensorAccessorArgs<s_rl_args.next_compile_time_args_offset()>();
        constexpr auto s_sh_args = TensorAccessorArgs<s_moe_args.next_compile_time_args_offset()>();
        constexpr auto s_ig_args = TensorAccessorArgs<s_sh_args.next_compile_time_args_offset()>();
        constexpr auto s_st_args = TensorAccessorArgs<s_ig_args.next_compile_time_args_offset()>();
        constexpr auto s_w_args = TensorAccessorArgs<s_st_args.next_compile_time_args_offset()>();

        uint32_t rl_addr = get_arg_val<uint32_t>(0);
        uint32_t moe_addr = get_arg_val<uint32_t>(1);
        uint32_t sh_addr = get_arg_val<uint32_t>(2);
        uint32_t ig_addr = get_arg_val<uint32_t>(3);
        uint32_t st_addr = get_arg_val<uint32_t>(4);
        uint32_t w_addr = get_arg_val<uint32_t>(5);
        uint32_t st = get_arg_val<uint32_t>(6);
        uint32_t tm_start = get_arg_val<uint32_t>(7);
        uint32_t num_tm = get_arg_val<uint32_t>(8);
        uint32_t router_nt = get_arg_val<uint32_t>(9);
        uint32_t mx0 = get_arg_val<uint32_t>(10);
        uint32_t my0 = get_arg_val<uint32_t>(11);
        uint32_t mx1 = get_arg_val<uint32_t>(12);
        uint32_t my1 = get_arg_val<uint32_t>(13);
        uint32_t n_dests = get_arg_val<uint32_t>(14);
        uint32_t sender_x = get_arg_val<uint32_t>(15);
        uint32_t sender_y = get_arg_val<uint32_t>(16);
        uint32_t sender_sem_id = get_arg_val<uint32_t>(17);
        uint32_t recv_sem_id = get_arg_val<uint32_t>(18);
        uint32_t valid_sem_id = get_arg_val<uint32_t>(19);

        const auto s_rl = TensorAccessor(s_rl_args, rl_addr);
        const auto s_moe = TensorAccessor(s_moe_args, moe_addr);
        const auto s_sh = TensorAccessor(s_sh_args, sh_addr);
        const auto s_ig = TensorAccessor(s_ig_args, ig_addr);
        const auto s_st = TensorAccessor(s_st_args, st_addr);
        const auto s_w = TensorAccessor(s_w_args, w_addr);

        constexpr tt::CBIndex cb_st = tt::CBIndex::c_0;
        constexpr tt::CBIndex cb_moe = tt::CBIndex::c_1;
        constexpr tt::CBIndex cb_gc = tt::CBIndex::c_2;
        constexpr tt::CBIndex cb_w = tt::CBIndex::c_3;
        constexpr tt::CBIndex cb_scaler = tt::CBIndex::c_4;
        constexpr tt::CBIndex cb_ig_raw = tt::CBIndex::c_5;
        constexpr tt::CBIndex cb_gsig_in = tt::CBIndex::c_6;
        constexpr tt::CBIndex cb_sh = tt::CBIndex::c_7;

        const uint32_t sender_sem_addr = get_semaphore(sender_sem_id);
        const uint32_t recv_sem_addr = get_semaphore(recv_sem_id);
        const uint32_t valid_sem_addr = get_semaphore(valid_sem_id);
        volatile tt_l1_ptr uint32_t* sender_sem_ptr = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(sender_sem_addr);
        volatile tt_l1_ptr uint32_t* recv_sem_ptr = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(recv_sem_addr);
        const uint64_t sender_sem_noc = get_noc_addr(sender_x, sender_y, sender_sem_addr);
        const uint64_t recv_sem_mcast = get_noc_multicast_addr(mx0, my0, mx1, my1, recv_sem_addr);

        cb_reserve_back(cb_scaler, 1);
        uint32_t l_sc = get_write_ptr(cb_scaler);
        fill_tile_bf16(l_sc, static_cast<uint16_t>(inv_n_bits >> 16));
        const uint32_t f_sc = *reinterpret_cast<const volatile uint32_t*>(l_sc + 2044u);
        asm volatile("addi zero, %0, 0" :: "r"(f_sc) : "memory");
        cb_push_back(cb_scaler, 1);

        cb_reserve_back(cb_w, n_tiles);
        uint32_t lw = get_write_ptr(cb_w);
        uint32_t w_base = st * n_tiles;
        for (uint32_t ti = 0u; ti < n_tiles; ++ti) {
            noc_async_read_page(w_base + ti, s_w, lw + (ti << 11));
        }
        noc_async_read_barrier();
        cb_push_back(cb_w, n_tiles);

        uint32_t l1_ig = get_write_ptr(cb_ig_raw);
        uint32_t tm_end = tm_start + num_tm;
        for (uint32_t tm = tm_start; tm < tm_end; ++tm) {
            cb_reserve_back(cb_gsig_in, 1);
            uint32_t l_gs = get_write_ptr(cb_gsig_in);
            if constexpr (mcast_role == 2u) {
                noc_semaphore_set(recv_sem_ptr, 0u);
                { const uint32_t _sf = *(recv_sem_ptr); asm volatile("addi zero, %0, 0" :: "r"(_sf) : "memory"); }
                noc_semaphore_inc(sender_sem_noc, 1u);
                noc_async_atomic_barrier();
                noc_semaphore_wait(recv_sem_ptr, 1u);
            } else {
                noc_async_read_page(tm, s_ig, l1_ig);
                noc_async_read_page(tm * router_nt + 8u, s_rl, l_gs);
                noc_async_read_barrier();
                if constexpr (mcast_role == 1u) {
                    if (n_dests > 0u) {
                        noc_semaphore_wait(sender_sem_ptr, n_dests);
                        noc_semaphore_set(sender_sem_ptr, 0u);
                        { const uint32_t _sf = *(sender_sem_ptr); asm volatile("addi zero, %0, 0" :: "r"(_sf) : "memory"); }
                        noc_async_write_multicast(l1_ig, get_noc_multicast_addr(mx0, my0, mx1, my1, l1_ig), 2048u, n_dests);
                        noc_async_write_multicast(l_gs, get_noc_multicast_addr(mx0, my0, mx1, my1, l_gs), 2048u, n_dests);
                        noc_async_write_barrier();
                        noc_semaphore_set_multicast(valid_sem_addr, recv_sem_mcast, n_dests);
                        noc_async_writes_flushed();
                    }
                }
            }
            cb_push_back(cb_gsig_in, 1);
            cb_reserve_back(cb_gc, 1);
            uint32_t l_gc = get_write_ptr(cb_gc);
            build_col_bcast_from_inject(
                reinterpret_cast<const uint16_t*>(l1_ig),
                st,
                reinterpret_cast<uint16_t*>(l_gc));
            const uint32_t f_gc = *reinterpret_cast<const volatile uint32_t*>(l_gc + 1504u);
            asm volatile("addi zero, %0, 0" :: "r"(f_gc) : "memory");
            cb_push_back(cb_gc, 1);

            uint32_t s_base = (tm * n_streams + st) * n_tiles;
            uint32_t d_base = tm * n_tiles;
            const uint32_t moe_tb = get_tile_size(cb_moe);
            const uint32_t sh_tb = get_tile_size(cb_sh);
            for (uint32_t ti = 0u; ti < n_tiles; ti += 16u) {
                uint32_t cur = (ti + 16u <= n_tiles) ? 16u : (n_tiles - ti);
                cb_reserve_back(cb_st, cur);
                cb_reserve_back(cb_moe, cur);
                cb_reserve_back(cb_sh, cur);
                uint32_t ls = get_write_ptr(cb_st);
                uint32_t lm = get_write_ptr(cb_moe);
                uint32_t lsh = get_write_ptr(cb_sh);
                if constexpr (mcast_role == 2u) {
                    noc_semaphore_set(recv_sem_ptr, 0u);
                    { const uint32_t _sf = *(recv_sem_ptr); asm volatile("addi zero, %0, 0" :: "r"(_sf) : "memory"); }
                    noc_semaphore_inc(sender_sem_noc, 1u);
                    noc_async_atomic_barrier();
                    for (uint32_t j = 0u; j < cur; ++j) {
                        noc_async_read_page(s_base + ti + j, s_st, ls + (j << 11));
                    }
                    noc_async_read_barrier();
                    noc_semaphore_wait(recv_sem_ptr, 1u);
                } else {
                    for (uint32_t j = 0u; j < cur; ++j) {
                        noc_async_read_page(d_base + ti + j, s_moe, lm + j * moe_tb);
                        noc_async_read_page(d_base + ti + j, s_sh, lsh + j * sh_tb);
                        noc_async_read_page(s_base + ti + j, s_st, ls + (j << 11));
                    }
                    noc_async_read_barrier();
                    if constexpr (mcast_role == 1u) {
                        if (n_dests > 0u) {
                            noc_semaphore_wait(sender_sem_ptr, n_dests);
                            noc_semaphore_set(sender_sem_ptr, 0u);
                            { const uint32_t _sf = *(sender_sem_ptr); asm volatile("addi zero, %0, 0" :: "r"(_sf) : "memory"); }
                            noc_async_write_multicast(lm, get_noc_multicast_addr(mx0, my0, mx1, my1, lm), cur * moe_tb, n_dests);
                            noc_async_write_multicast(lsh, get_noc_multicast_addr(mx0, my0, mx1, my1, lsh), cur * sh_tb, n_dests);
                            noc_async_write_barrier();
                            noc_semaphore_set_multicast(valid_sem_addr, recv_sem_mcast, n_dests);
                            noc_async_writes_flushed();
                        }
                    }
                }
                cb_push_back(cb_st, cur);
                cb_push_back(cb_moe, cur);
                cb_push_back(cb_sh, cur);
            }
        }
        noc_async_write_barrier();
        noc_async_atomic_barrier();
    } else if constexpr (MODE == 9u) {
        constexpr uint32_t inv_n_bits = get_compile_time_arg_val((MODE - 9u) + 2u);
        constexpr tt::CBIndex cb_x = tt::CBIndex::c_0;
        constexpr tt::CBIndex cb_w = tt::CBIndex::c_1;
        constexpr tt::CBIndex cb_scaler = tt::CBIndex::c_2;
        constexpr tt::CBIndex cb_delta = tt::CBIndex::c_3;
        constexpr tt::CBIndex cb_sh = tt::CBIndex::c_4;
        constexpr tt::CBIndex cb_gc = tt::CBIndex::c_5;
        constexpr tt::CBIndex cb_gsig_in = tt::CBIndex::c_6;
        constexpr tt::CBIndex cb_ig_raw = tt::CBIndex::c_7;

        cb_reserve_back(cb_scaler, 1);
        fill_tile_bf16(get_write_ptr(cb_scaler), static_cast<uint16_t>(inv_n_bits >> 16));
        cb_push_back(cb_scaler, 1);

        if constexpr (SUB == 0u) {
            constexpr auto s_x_args = TensorAccessorArgs<(MODE - 9u) + (SUB - 0u) + 3u>();
            constexpr auto s_w_args = TensorAccessorArgs<s_x_args.next_compile_time_args_offset()>();
            uint32_t x_addr = get_arg_val<uint32_t>(0);
            uint32_t w_addr = get_arg_val<uint32_t>(1);
            uint32_t st = get_arg_val<uint32_t>(2);
            uint32_t ti_start = get_arg_val<uint32_t>(3);
            const auto s_x = TensorAccessor(s_x_args, x_addr);
            const auto s_w = TensorAccessor(s_w_args, w_addr);
            uint32_t base = st * 64u + ti_start;
            cb_reserve_back(cb_x, 8);
            cb_reserve_back(cb_w, 8);
            uint32_t lx = get_write_ptr(cb_x);
            uint32_t lw = get_write_ptr(cb_w);
            for (uint32_t j = 0u; j < 8u; ++j) {
                noc_async_read_page(base + j, s_x, lx + (j << 11));
                noc_async_read_page(base + j, s_w, lw + (j << 11));
            }
            noc_async_read_barrier();
            cb_push_back(cb_x, 8);
            cb_push_back(cb_w, 8);
        } else if constexpr (SUB == 1u) {
            constexpr auto s_st_args = TensorAccessorArgs<(MODE - 9u) + (SUB - 1u) + 3u>();
            constexpr auto s_dt_args = TensorAccessorArgs<s_st_args.next_compile_time_args_offset()>();
            constexpr auto s_ig_args = TensorAccessorArgs<s_dt_args.next_compile_time_args_offset()>();
            constexpr auto s_w_args = TensorAccessorArgs<s_ig_args.next_compile_time_args_offset()>();
            uint32_t st_addr = get_arg_val<uint32_t>(0);
            uint32_t dt_addr = get_arg_val<uint32_t>(1);
            uint32_t ig_addr = get_arg_val<uint32_t>(2);
            uint32_t w_addr = get_arg_val<uint32_t>(3);
            uint32_t st = get_arg_val<uint32_t>(4);
            uint32_t ti_start = get_arg_val<uint32_t>(5);
            const auto s_st = TensorAccessor(s_st_args, st_addr);
            const auto s_dt = TensorAccessor(s_dt_args, dt_addr);
            const auto s_ig = TensorAccessor(s_ig_args, ig_addr);
            const auto s_w = TensorAccessor(s_w_args, w_addr);
            uint32_t base = st * 64u + ti_start;
            uint32_t l1_ig = get_write_ptr(cb_ig_raw);
            cb_reserve_back(cb_x, 8);
            cb_reserve_back(cb_delta, 8);
            cb_reserve_back(cb_w, 8);
            uint32_t ls = get_write_ptr(cb_x);
            uint32_t ld = get_write_ptr(cb_delta);
            uint32_t lw = get_write_ptr(cb_w);
            noc_async_read_page(0u, s_ig, l1_ig);
            for (uint32_t j = 0u; j < 8u; ++j) {
                noc_async_read_page(base + j, s_st, ls + (j << 11));
                noc_async_read_page(ti_start + j, s_dt, ld + (j << 11));
                noc_async_read_page(base + j, s_w, lw + (j << 11));
            }
            noc_async_read_barrier();
            cb_reserve_back(cb_gc, 1);
            build_col_bcast_from_inject(
                reinterpret_cast<const uint16_t*>(l1_ig),
                st,
                reinterpret_cast<uint16_t*>(get_write_ptr(cb_gc)));
            cb_push_back(cb_gc, 1);
            cb_push_back(cb_x, 8);
            cb_push_back(cb_delta, 8);
            cb_push_back(cb_w, 8);
        } else if constexpr (SUB == 2u) {
            constexpr auto s_rl_args = TensorAccessorArgs<(MODE - 9u) + (SUB - 2u) + 3u>();
            constexpr auto s_moe_args = TensorAccessorArgs<s_rl_args.next_compile_time_args_offset()>();
            constexpr auto s_sh_args = TensorAccessorArgs<s_moe_args.next_compile_time_args_offset()>();
            constexpr auto s_ig_args = TensorAccessorArgs<s_sh_args.next_compile_time_args_offset()>();
            constexpr auto s_st_args = TensorAccessorArgs<s_ig_args.next_compile_time_args_offset()>();
            constexpr auto s_w_args = TensorAccessorArgs<s_st_args.next_compile_time_args_offset()>();
            uint32_t rl_addr = get_arg_val<uint32_t>(0);
            uint32_t moe_addr = get_arg_val<uint32_t>(1);
            uint32_t sh_addr = get_arg_val<uint32_t>(2);
            uint32_t ig_addr = get_arg_val<uint32_t>(3);
            uint32_t st_addr = get_arg_val<uint32_t>(4);
            uint32_t w_addr = get_arg_val<uint32_t>(5);
            uint32_t st = get_arg_val<uint32_t>(6);
            uint32_t ti_start = get_arg_val<uint32_t>(7);
            const auto s_rl = TensorAccessor(s_rl_args, rl_addr);
            const auto s_moe = TensorAccessor(s_moe_args, moe_addr);
            const auto s_sh = TensorAccessor(s_sh_args, sh_addr);
            const auto s_ig = TensorAccessor(s_ig_args, ig_addr);
            const auto s_st = TensorAccessor(s_st_args, st_addr);
            const auto s_w = TensorAccessor(s_w_args, w_addr);
            uint32_t base = st * 64u + ti_start;
            uint32_t l1_ig = get_write_ptr(cb_ig_raw);
            cb_reserve_back(cb_gsig_in, 1);
            cb_reserve_back(cb_x, 8);
            cb_reserve_back(cb_delta, 8);
            cb_reserve_back(cb_sh, 8);
            cb_reserve_back(cb_w, 8);
            uint32_t ls = get_write_ptr(cb_x);
            uint32_t lm = get_write_ptr(cb_delta);
            uint32_t lsh = get_write_ptr(cb_sh);
            uint32_t lw = get_write_ptr(cb_w);
            noc_async_read_page(8u, s_rl, get_write_ptr(cb_gsig_in));
            noc_async_read_page(0u, s_ig, l1_ig);
            for (uint32_t j = 0u; j < 8u; ++j) {
                noc_async_read_page(base + j, s_st, ls + (j << 11));
                noc_async_read_page(ti_start + j, s_moe, lm + (j << 11));
                noc_async_read_page(ti_start + j, s_sh, lsh + (j << 11));
                noc_async_read_page(base + j, s_w, lw + (j << 11));
            }
            noc_async_read_barrier();
            cb_reserve_back(cb_gc, 1);
            build_col_bcast_from_inject(
                reinterpret_cast<const uint16_t*>(l1_ig),
                st,
                reinterpret_cast<uint16_t*>(get_write_ptr(cb_gc)));
            cb_push_back(cb_gc, 1);
            cb_push_back(cb_gsig_in, 1);
            cb_push_back(cb_x, 8);
            cb_push_back(cb_delta, 8);
            cb_push_back(cb_sh, 8);
            cb_push_back(cb_w, 8);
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
    run_hc_reader<op_mode, ple_mode>();
}
