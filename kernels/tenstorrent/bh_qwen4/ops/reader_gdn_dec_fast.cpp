#include <cstdint>
#include "api/dataflow/dataflow_api.h"

struct BhCtrlHeaderDecFast {
    uint32_t m_tokens;
    uint32_t pos0;
    uint32_t kv_len;
    uint32_t is_tree;
    uint32_t n_acc_prev;
    uint32_t ssm_in_slot;
    uint32_t ssm_out_slot;
    uint32_t ctrl_flags;
};

static inline void l1_fence_word(uint32_t addr) {
    const uint32_t v = *reinterpret_cast<const volatile uint32_t*>(addr);
    asm volatile("addi zero, %0, 0" :: "r"(v) : "memory");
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

static inline float fast_log_f32(float x) {
    if (x <= 0.0f) {
        return -87.0f;
    }
    uint32_t u;
    __builtin_memcpy(&u, &x, 4);
    int32_t e = static_cast<int32_t>((u >> 23) & 0xFFu) - 127;
    uint32_t mu = (u & 0x007FFFFFu) | 0x3F800000u;
    float m;
    __builtin_memcpy(&m, &mu, 4);
    if (m > 1.41421356f) {
        m *= 0.5f;
        ++e;
    }
    float t = (m - 1.0f) / (m + 1.0f);
    float t2 = t * t;
    float lnm = 2.0f * t * (1.0f + t2 * (0.33333333f + t2 * (0.2f + t2 * 0.14285714f)));
    return lnm + static_cast<float>(e) * 0.6931471805599453f;
}

static inline float fast_softplus_f32(float x) {
    if (x > 20.0f) {
        return x;
    }
    if (x < -20.0f) {
        return fast_exp_f32(x);
    }
    return fast_log_f32(1.0f + fast_exp_f32(x));
}

static inline float fast_sigmoid_f32(float x) {
    return 1.0f / (1.0f + fast_exp_f32(-x));
}

static inline uint32_t tile8_elem_off(uint32_t r, uint32_t c) {
    return ((c >> 4) << 7) + (r << 4) + (c & 15u);
}

static inline void fill_tile32_bf16(uint32_t l1_addr, uint16_t val) {
    uint32_t v32 = (static_cast<uint32_t>(val) << 16) | val;
    uint32_t* p = reinterpret_cast<uint32_t*>(l1_addr);
    for (uint32_t i = 0u; i < 512u; ++i) {
        p[i] = v32;
    }
}

static inline void zero_tile32(uint32_t l1_addr) {
    uint32_t* p = reinterpret_cast<uint32_t*>(l1_addr);
    for (uint32_t i = 0u; i < 512u; ++i) {
        p[i] = 0u;
    }
}

static inline void zero_tile8(uint32_t l1_addr) {
    uint32_t* p = reinterpret_cast<uint32_t*>(l1_addr);
    for (uint32_t i = 0u; i < 128u; ++i) {
        p[i] = 0u;
    }
}

static inline void fill_tile8_row(uint32_t l1_addr, uint32_t r, uint16_t val) {
    uint32_t v32 = (static_cast<uint32_t>(val) << 16) | val;
    uint32_t* d0 = reinterpret_cast<uint32_t*>(l1_addr) + (r << 3);
    uint32_t* d1 = d0 + 64u;
    for (uint32_t c = 0u; c < 8u; ++c) {
        d0[c] = v32;
        d1[c] = v32;
    }
}

static inline void broadcast_row0_128_to_tile8(uint32_t src_128, uint32_t dst_512) {
    const uint32_t* s0 = reinterpret_cast<const uint32_t*>(src_128);
    const uint32_t* s1 = reinterpret_cast<const uint32_t*>(src_128 + 64u);
    uint32_t* d0_base = reinterpret_cast<uint32_t*>(dst_512);
    uint32_t* d1_base = d0_base + 64u;
    for (uint32_t r = 0u; r < 8u; ++r) {
        uint32_t* d0 = d0_base + (r << 3);
        uint32_t* d1 = d1_base + (r << 3);
        for (uint32_t c = 0u; c < 8u; ++c) {
            d0[c] = s0[c];
            d1[c] = s1[c];
        }
    }
}

static inline void copy_tile8_row_to_tile8(uint32_t src_512, uint32_t sr, uint32_t dst_512, uint32_t dr) {
    const uint32_t* s0 = reinterpret_cast<const uint32_t*>(src_512) + (sr << 3);
    const uint32_t* s1 = s0 + 64u;
    uint32_t* d0 = reinterpret_cast<uint32_t*>(dst_512) + (dr << 3);
    uint32_t* d1 = d0 + 64u;
    for (uint32_t c = 0u; c < 8u; ++c) {
        d0[c] = s0[c];
        d1[c] = s1[c];
    }
}

static inline void copy_cs256_row_to_tile8(uint32_t src_256, uint32_t sr, uint32_t dst_512, uint32_t dr) {
    const uint32_t* s0 = reinterpret_cast<const uint32_t*>(src_256) + (sr << 3);
    const uint32_t* s1 = s0 + 32u;
    uint32_t* d0 = reinterpret_cast<uint32_t*>(dst_512) + (dr << 3);
    uint32_t* d1 = d0 + 64u;
    for (uint32_t c = 0u; c < 8u; ++c) {
        d0[c] = s0[c];
        d1[c] = s1[c];
    }
}

static inline void zero_tile8_row(uint32_t dst_512, uint32_t dr) {
    uint32_t* d0 = reinterpret_cast<uint32_t*>(dst_512) + (dr << 3);
    uint32_t* d1 = d0 + 64u;
    for (uint32_t c = 0u; c < 8u; ++c) {
        d0[c] = 0u;
        d1[c] = 0u;
    }
}

static inline void copy_cs256_row_to_cs256(uint32_t src_256, uint32_t sr, uint32_t dst_256, uint32_t dr) {
    const uint32_t* s0 = reinterpret_cast<const uint32_t*>(src_256) + (sr << 3);
    const uint32_t* s1 = s0 + 32u;
    uint32_t* d0 = reinterpret_cast<uint32_t*>(dst_256) + (dr << 3);
    uint32_t* d1 = d0 + 32u;
    for (uint32_t c = 0u; c < 8u; ++c) {
        d0[c] = s0[c];
        d1[c] = s1[c];
    }
}

static inline void copy_tile8_row_to_cs256(uint32_t src_512, uint32_t sr, uint32_t dst_256, uint32_t dr) {
    const uint32_t* s0 = reinterpret_cast<const uint32_t*>(src_512) + (sr << 3);
    const uint32_t* s1 = s0 + 64u;
    uint32_t* d0 = reinterpret_cast<uint32_t*>(dst_256) + (dr << 3);
    uint32_t* d1 = d0 + 32u;
    for (uint32_t c = 0u; c < 8u; ++c) {
        d0[c] = s0[c];
        d1[c] = s1[c];
    }
}

static inline void zero_tile32_rows_from(uint32_t tile_addr, uint32_t start_row) {
    if (start_row >= 32u) {
        return;
    }
    uint32_t* base = reinterpret_cast<uint32_t*>(tile_addr);
    if (start_row <= 16u) {
        for (uint32_t r = start_row; r < 16u; ++r) {
            uint32_t* d0 = base + (r << 3);
            uint32_t* d1 = d0 + 128u;
            for (uint32_t c = 0u; c < 8u; ++c) {
                d0[c] = 0u;
                d1[c] = 0u;
            }
        }
        for (uint32_t i = 256u; i < 512u; ++i) {
            base[i] = 0u;
        }
    } else {
        for (uint32_t r = start_row - 16u; r < 16u; ++r) {
            uint32_t* d2 = base + 256u + (r << 3);
            uint32_t* d3 = d2 + 128u;
            for (uint32_t c = 0u; c < 8u; ++c) {
                d2[c] = 0u;
                d3[c] = 0u;
            }
        }
    }
}

static inline void expand_tile8_to_tile32(uint32_t src_512, uint32_t dst_2048) {
    const uint32_t* s = reinterpret_cast<const uint32_t*>(src_512);
    uint32_t* d = reinterpret_cast<uint32_t*>(dst_2048);
    for (uint32_t i = 0u; i < 64u; ++i) {
        d[i] = s[i];
        d[128u + i] = s[64u + i];
    }
}

struct BhMultiSeqTableDecFast {
    uint32_t gdn_conv_addr[16];
    uint32_t gdn_ssm_addr[16];
    uint32_t ple_conv_addr[16];
    uint32_t alt_pad[96];
    uint32_t gdn_win_ke_addr[16];
    uint32_t gdn_win_g_addr[16];
};

void kernel_main() {
    constexpr uint32_t MULTI_MODE = get_compile_time_arg_val(0);
    constexpr auto s_ctrl_args = TensorAccessorArgs<1>();
    constexpr auto s_raw_args = TensorAccessorArgs<s_ctrl_args.next_compile_time_args_offset()>();
    constexpr auto s_z_args = TensorAccessorArgs<s_raw_args.next_compile_time_args_offset()>();
    constexpr auto s_a_args = TensorAccessorArgs<s_z_args.next_compile_time_args_offset()>();
    constexpr auto s_b_args = TensorAccessorArgs<s_a_args.next_compile_time_args_offset()>();
    constexpr auto s_cw_args = TensorAccessorArgs<s_b_args.next_compile_time_args_offset()>();
    constexpr auto s_cs_args = TensorAccessorArgs<s_cw_args.next_compile_time_args_offset()>();
    constexpr auto s_sn_args = TensorAccessorArgs<s_cs_args.next_compile_time_args_offset()>();
    constexpr auto s_adt_args = TensorAccessorArgs<s_sn_args.next_compile_time_args_offset()>();
    constexpr auto s_ss_args = TensorAccessorArgs<s_adt_args.next_compile_time_args_offset()>();
    constexpr auto s_win_ke_args = TensorAccessorArgs<s_ss_args.next_compile_time_args_offset()>();
    constexpr auto s_win_g_args = TensorAccessorArgs<s_win_ke_args.next_compile_time_args_offset()>();
    constexpr auto s_cand_g_args = TensorAccessorArgs<s_win_g_args.next_compile_time_args_offset()>();

    uint32_t ctrl_addr = get_common_arg_val<uint32_t>(0);
    uint32_t raw_addr = get_common_arg_val<uint32_t>(1);
    uint32_t z_addr = get_common_arg_val<uint32_t>(2);
    uint32_t a_addr = get_common_arg_val<uint32_t>(3);
    uint32_t b_addr = get_common_arg_val<uint32_t>(4);
    uint32_t cw_addr = get_common_arg_val<uint32_t>(5);
    uint32_t cs_addr = get_common_arg_val<uint32_t>(6);
    uint32_t sn_addr = get_common_arg_val<uint32_t>(7);
    uint32_t adt_addr = get_common_arg_val<uint32_t>(8);
    uint32_t ss_addr = get_common_arg_val<uint32_t>(9);
    uint32_t win_ke_addr = get_common_arg_val<uint32_t>(10);
    uint32_t win_g_addr = get_common_arg_val<uint32_t>(11);
    uint32_t cand_g_addr = get_common_arg_val<uint32_t>(12);
    uint32_t gdn_gi = get_common_arg_val<uint32_t>(13);
    uint32_t raw_tile_off = get_common_arg_val<uint32_t>(14);
    uint32_t a_tile_off = get_common_arg_val<uint32_t>(15);
    uint32_t sem_conv_id = get_common_arg_val<uint32_t>(16);
    uint32_t px_lut[4];
    uint32_t py_lut[4];
    for (uint32_t i = 0u; i < 4u; ++i) {
        px_lut[i] = get_common_arg_val<uint32_t>(17u + i);
        py_lut[i] = get_common_arg_val<uint32_t>(21u + i);
    }

    constexpr tt::CBIndex cb_s_lo = tt::CBIndex::c_0;
    constexpr tt::CBIndex cb_k_win = tt::CBIndex::c_2;
    constexpr tt::CBIndex cb_e_win = tt::CBIndex::c_3;
    constexpr tt::CBIndex cb_conv_tap = tt::CBIndex::c_4;
    constexpr tt::CBIndex cb_conv_w = tt::CBIndex::c_5;
    constexpr tt::CBIndex cb_z_8 = tt::CBIndex::c_6;
    constexpr tt::CBIndex cb_sn_8 = tt::CBIndex::c_7;
    constexpr tt::CBIndex cb_scal_8 = tt::CBIndex::c_8;
    constexpr tt::CBIndex cb_gamma_8 = tt::CBIndex::c_9;
    constexpr tt::CBIndex cb_ones_32 = tt::CBIndex::c_10;
    constexpr tt::CBIndex cb_invd_32 = tt::CBIndex::c_11;
    constexpr tt::CBIndex cb_id_8 = tt::CBIndex::c_12;
    constexpr tt::CBIndex cb_k_32 = tt::CBIndex::c_13;
    constexpr tt::CBIndex cb_l_32 = tt::CBIndex::c_14;
    constexpr tt::CBIndex cb_rhs_e_32 = tt::CBIndex::c_15;
    constexpr tt::CBIndex cb_k_to_rd = tt::CBIndex::c_19;
    constexpr tt::CBIndex cb_l_to_rd = tt::CBIndex::c_20;
    constexpr tt::CBIndex cb_rhs_e_to_rd = tt::CBIndex::c_21;
    constexpr tt::CBIndex cb_meta = tt::CBIndex::c_22;
    constexpr tt::CBIndex cb_rd_scr = tt::CBIndex::c_23;

    const uint32_t s_tb = get_tile_size(cb_s_lo);

    if constexpr (MULTI_MODE == 1u) {
        uint32_t grid_x = get_common_arg_val<uint32_t>(25);
        uint32_t n_lanes = get_common_arg_val<uint32_t>(26);
        uint32_t idx = get_absolute_logical_y() * grid_x + get_absolute_logical_x();
        uint32_t lane = idx >> 5;
        uint32_t vh = idx & 31u;
        if (lane >= n_lanes) {
            return;
        }
        uint32_t partner_idx = (lane << 5) | (vh & 15u);
        uint32_t partner_lx = partner_idx % grid_x;
        uint32_t partner_ly = partner_idx / grid_x;
        uint32_t partner_x = (px_lut[partner_lx >> 2] >> ((partner_lx & 3u) << 3)) & 0xFFu;
        uint32_t partner_y = (py_lut[partner_ly >> 2] >> ((partner_ly & 3u) << 3)) & 0xFFu;

        const auto s_ctrl = TensorAccessor(s_ctrl_args, ctrl_addr);
        const auto s_raw = TensorAccessor(s_raw_args, raw_addr);
        const auto s_z = TensorAccessor(s_z_args, z_addr);
        const auto s_a = TensorAccessor(s_a_args, a_addr);
        const auto s_b = TensorAccessor(s_b_args, b_addr);
        const auto s_cw = TensorAccessor(s_cw_args, cw_addr);
        const auto s_sn = TensorAccessor(s_sn_args, sn_addr);
        const auto s_adt = TensorAccessor(s_adt_args, adt_addr);
        const auto s_mtbl = TensorAccessor(s_cand_g_args, cand_g_addr);

        const uint32_t scr = get_write_ptr(cb_rd_scr);
        const uint32_t l1_ctrl = scr;
        const uint32_t l1_pos = scr + 64u;
        const uint32_t l1_par = scr + 128u;
        const uint32_t l1_prev = scr + 192u;
        const uint32_t l1_mtbl = scr + 256u;
        const uint32_t l1_adt = scr + 1024u;
        const uint32_t l1_a = scr + 1280u;
        const uint32_t l1_b = scr + 1792u;
        const uint32_t l1_win_g = scr + 2304u;
        const uint32_t l1_sn_raw = scr + 3072u;
        const uint32_t l1_raw = scr + 3584u;
        const uint32_t l1_cw = scr + 9728u;
        const uint32_t l1_cs_new = scr + 15872u;
        const uint32_t l1_cs_base = scr + 18944u;

        const uint32_t kh = vh & 15u;
        const uint32_t ab_face_off = (vh >= 16u) ? 512u : 0u;
        const uint32_t cs_tile_off = gdn_gi * 256u;
        const uint32_t head_idx = gdn_gi * 32u + vh;

        uint32_t tds[12];
        for (uint32_t d = 0u; d < 4u; ++d) {
            tds[d] = kh * 4u + d;
            tds[4u + d] = 64u + kh * 4u + d;
            tds[8u + d] = 128u + vh * 4u + d;
        }

        const uint64_t ctrl_noc0 = s_ctrl.get_noc_addr(0u);
        noc_async_read(ctrl_noc0, l1_ctrl, 64u);
        noc_async_read(ctrl_noc0 + 16416u, l1_pos, 64u);
        noc_async_read(ctrl_noc0 + 32800u, l1_par, 64u);
        noc_async_read(ctrl_noc0 + 33184u, l1_prev, 64u);
        noc_async_read(s_mtbl.get_noc_addr(0u), l1_mtbl, 704u);
        noc_async_read(s_adt.get_noc_addr(0u) + gdn_gi * 256u, l1_adt, 256u);
        noc_async_read(s_a.get_noc_addr(a_tile_off) + ab_face_off, l1_a, 512u);
        noc_async_read(s_b.get_noc_addr(0u) + ab_face_off, l1_b, 512u);

        for (uint32_t d = 0u; d < 4u; ++d) {
            uint64_t sn_noc = s_sn.get_noc_addr(d);
            noc_async_read(sn_noc, l1_sn_raw + (d << 7), 64u);
            noc_async_read(sn_noc + 512u, l1_sn_raw + (d << 7) + 64u, 64u);
        }
        for (uint32_t ci = 0u; ci < 12u; ++ci) {
            uint32_t td = tds[ci];
            for (uint32_t tap = 0u; tap < 4u; ++tap) {
                uint64_t cw_noc = s_cw.get_noc_addr(tap * 256u + td);
                uint32_t cw_dst = l1_cw + ((ci * 4u + tap) << 7);
                noc_async_read(cw_noc, cw_dst, 64u);
                noc_async_read(cw_noc + 512u, cw_dst + 64u, 64u);
            }
        }

        cb_reserve_back(cb_ones_32, 1u);
        fill_tile32_bf16(get_write_ptr(cb_ones_32), 0x3F80u);
        l1_fence_word(get_write_ptr(cb_ones_32) + 2044u);
        cb_push_back(cb_ones_32, 1u);

        cb_reserve_back(cb_invd_32, 1u);
        fill_tile32_bf16(get_write_ptr(cb_invd_32), 0x3C00u);
        l1_fence_word(get_write_ptr(cb_invd_32) + 2044u);
        cb_push_back(cb_invd_32, 1u);

        noc_async_read_barrier();
        invalidate_l1_cache();

        const BhCtrlHeaderDecFast* hdr = reinterpret_cast<const BhCtrlHeaderDecFast*>(l1_ctrl);
        uint32_t m_valid = hdr->m_tokens;
        if (m_valid > 16u) {
            m_valid = 16u;
        }
        const uint32_t u_start = (m_valid * lane) / n_lanes;
        const uint32_t u_end = (m_valid * (lane + 1u)) / n_lanes;
        const uint32_t u_cnt = (u_end > u_start) ? (u_end - u_start) : 0u;

        const int32_t* pos_arr = reinterpret_cast<const int32_t*>(l1_pos);
        const uint32_t* par_arr = reinterpret_cast<const uint32_t*>(l1_par);
        const uint32_t* prev_arr = reinterpret_cast<const uint32_t*>(l1_prev);
        const BhMultiSeqTableDecFast* mtbl = reinterpret_cast<const BhMultiSeqTableDecFast*>(l1_mtbl);

        uint32_t sids[8];
        uint32_t poss[8];
        uint32_t wlens[8];
        uint32_t hs0[8];
        uint32_t meta_word = u_cnt & 0xFu;
        for (uint32_t li = 0u; li < u_cnt; ++li) {
            uint32_t u = u_start + li;
            sids[li] = (par_arr[u] >> 16) & 0xFu;
            poss[li] = static_cast<uint32_t>(pos_arr[u]);
            uint32_t wm = prev_arr[u];
            wlens[li] = wm & 0x3Fu;
            if (wlens[li] > 32u) {
                wlens[li] = 32u;
            }
            hs0[li] = (wm >> 6) & 1u;
            meta_word |= ((hs0[li] & 1u) << (16u + li * 2u));
            meta_word |= (((wlens[li] > 0u) ? 1u : 0u) << (17u + li * 2u));
        }

        cb_reserve_back(cb_meta, 1u);
        uint32_t l_meta = get_write_ptr(cb_meta);
        *reinterpret_cast<uint32_t*>(l_meta) = meta_word;
        l1_fence_word(l_meta);
        cb_push_back(cb_meta, 1u);

        if (u_cnt == 0u) {
            return;
        }

        cb_reserve_back(cb_z_8, 4u);
        const uint32_t l_z = get_write_ptr(cb_z_8);
        for (uint32_t d = 0u; d < 4u; ++d) {
            zero_tile8(l_z + (d << 9));
            uint64_t z_noc = s_z.get_noc_addr(vh * 4u + d);
            noc_async_read(z_noc + (u_start << 5), l_z + (d << 9), u_cnt << 5);
            noc_async_read(z_noc + 512u + (u_start << 5), l_z + (d << 9) + 256u, u_cnt << 5);
        }

        for (uint32_t ci = 0u; ci < 12u; ++ci) {
            uint32_t raw_dst = l1_raw + (ci << 9);
            zero_tile8(raw_dst);
            uint64_t raw_noc = s_raw.get_noc_addr(raw_tile_off + tds[ci]);
            noc_async_read(raw_noc + (u_start << 5), raw_dst, u_cnt << 5);
            noc_async_read(raw_noc + 512u + (u_start << 5), raw_dst + 256u, u_cnt << 5);
        }

        for (uint32_t li = 0u; li < u_cnt; ++li) {
            uint32_t sid = sids[li];
            if (poss[li] != 0u) {
                const auto s_cs_i = TensorAccessor(s_cs_args, mtbl->gdn_conv_addr[sid]);
                uint32_t cs_base_li = l1_cs_base + li * 3072u;
                for (uint32_t ci = 0u; ci < 12u; ++ci) {
                    uint64_t cs_noc = s_cs_i.get_noc_addr(cs_tile_off + tds[ci]);
                    uint32_t cs_dst = cs_base_li + (ci << 8);
                    noc_async_read(cs_noc, cs_dst, 128u);
                    noc_async_read(cs_noc + 512u, cs_dst + 128u, 128u);
                }
            }
            if (wlens[li] > 0u) {
                const auto s_wg_i = TensorAccessor(s_win_g_args, mtbl->gdn_win_g_addr[sid]);
                noc_async_read(s_wg_i.get_noc_addr(head_idx), l1_win_g + (li << 7), 128u);
            }
        }

        cb_reserve_back(cb_sn_8, 4u);
        const uint32_t l_sn = get_write_ptr(cb_sn_8);
        for (uint32_t d = 0u; d < 4u; ++d) {
            broadcast_row0_128_to_tile8(l1_sn_raw + (d << 7), l_sn + (d << 9));
        }
        l1_fence_word(l_sn + 2044u);
        cb_push_back(cb_sn_8, 4u);

        noc_async_read_barrier();
        invalidate_l1_cache();

        cb_push_back(cb_z_8, 4u);

        if (vh >= 16u) {
            uint32_t sem_conv_addr = get_semaphore(sem_conv_id);
            noc_semaphore_inc(get_noc_addr(partner_x, partner_y, sem_conv_addr), 1u);
        }

        const float* adt_f = reinterpret_cast<const float*>(l1_adt);
        const float ssm_a_vh = adt_f[vh];
        const float ssm_dt_vh = adt_f[32u + vh];
        const uint16_t* ap = reinterpret_cast<const uint16_t*>(l1_a);
        const uint16_t* bp = reinterpret_cast<const uint16_t*>(l1_b);
        const uint32_t col_in_face = vh & 15u;

        float g_log[8];
        float beta[8];
        float g_win_last[8];
        for (uint32_t li = 0u; li < u_cnt; ++li) {
            uint32_t u = u_start + li;
            float a_val = bf16_to_f32(ap[(u << 4) + col_in_face]);
            float b_val = bf16_to_f32(bp[(u << 4) + col_in_face]);
            g_log[li] = ssm_a_vh * fast_softplus_f32(a_val + ssm_dt_vh);
            beta[li] = fast_sigmoid_f32(b_val);
            float* wg_f = reinterpret_cast<float*>(l1_win_g + (li << 7));
            g_win_last[li] = (wlens[li] > 0u) ? wg_f[wlens[li] - 1u] : 0.0f;
            if (wlens[li] < 32u) {
                wg_f[wlens[li]] = g_win_last[li] + g_log[li];
            }
            l1_fence_word(l1_win_g + (li << 7) + 124u);
            const auto s_wg_i = TensorAccessor(s_win_g_args, mtbl->gdn_win_g_addr[sids[li]]);
            noc_async_write(l1_win_g + (li << 7), s_wg_i.get_noc_addr(head_idx), 128u);
        }

        cb_reserve_back(cb_scal_8, 1u);
        const uint32_t l_sc = get_write_ptr(cb_scal_8);
        zero_tile8(l_sc);
        for (uint32_t li = 0u; li < u_cnt; ++li) {
            fill_tile8_row(l_sc, li, f32_to_bf16(beta[li]));
        }
        l1_fence_word(l_sc + 508u);
        cb_push_back(cb_scal_8, 1u);

        for (uint32_t li = 0u; li < u_cnt; ++li) {
            const auto s_cs_i = TensorAccessor(s_cs_args, mtbl->gdn_conv_addr[sids[li]]);
            uint32_t cs_base_li = l1_cs_base + li * 3072u;
            for (uint32_t ci = 8u; ci < 12u; ++ci) {
                uint32_t cs_old = cs_base_li + (ci << 8);
                uint32_t raw_c = l1_raw + (ci << 9);
                uint32_t cs_dst = l1_cs_new + (ci << 8);
                uint32_t* zp = reinterpret_cast<uint32_t*>(cs_dst);
                for (uint32_t i = 0u; i < 64u; ++i) {
                    zp[i] = 0u;
                }
                if (poss[li] != 0u) {
                    copy_cs256_row_to_cs256(cs_old, 1u, cs_dst, 0u);
                    copy_cs256_row_to_cs256(cs_old, 2u, cs_dst, 1u);
                }
                copy_tile8_row_to_cs256(raw_c, li, cs_dst, 2u);
                l1_fence_word(cs_dst + 252u);
                uint64_t cs_noc = s_cs_i.get_noc_addr(cs_tile_off + tds[ci]);
                noc_async_write_one_packet(cs_dst, cs_noc, 128u);
                noc_async_write_one_packet(cs_dst + 128u, cs_noc + 512u, 128u);
            }
            noc_async_writes_flushed();
        }

        for (uint32_t ci = 0u; ci < 12u; ++ci) {
            cb_reserve_back(cb_conv_w, 4u);
            const uint32_t l_cw_dst = get_write_ptr(cb_conv_w);
            for (uint32_t tap = 0u; tap < 4u; ++tap) {
                broadcast_row0_128_to_tile8(l1_cw + ((ci * 4u + tap) << 7), l_cw_dst + (tap << 9));
            }
            l1_fence_word(l_cw_dst + 2044u);
            cb_push_back(cb_conv_w, 4u);

            cb_reserve_back(cb_conv_tap, 4u);
            const uint32_t l_tp = get_write_ptr(cb_conv_tap);
            const uint32_t raw_c = l1_raw + (ci << 9);
            for (uint32_t r = 0u; r < 8u; ++r) {
                if (r < u_cnt) {
                    uint32_t cs_c = l1_cs_base + r * 3072u + (ci << 8);
                    for (uint32_t tap = 0u; tap < 3u; ++tap) {
                        uint32_t dst_t = l_tp + (tap << 9);
                        if (poss[r] != 0u) {
                            copy_cs256_row_to_tile8(cs_c, tap, dst_t, r);
                        } else {
                            zero_tile8_row(dst_t, r);
                        }
                    }
                    copy_tile8_row_to_tile8(raw_c, r, l_tp + (3u << 9), r);
                } else {
                    for (uint32_t tap = 0u; tap < 4u; ++tap) {
                        zero_tile8_row(l_tp + (tap << 9), r);
                    }
                }
            }
            l1_fence_word(l_tp + 2044u);
            cb_push_back(cb_conv_tap, 4u);
        }

        const uint32_t s_base = gdn_gi * 512u + vh * 16u;
        const uint32_t wk_base = gdn_gi * 256u + vh * 8u;
        const uint32_t bank_rot = vh & 7u;
        for (uint32_t li = 0u; li < u_cnt; ++li) {
            uint32_t wlen_i = wlens[li];
            uint32_t hs0_i = hs0[li];
            if (hs0_i == 0u && wlen_i == 0u) {
                continue;
            }
            uint32_t sid = sids[li];
            uint32_t l_slo = 0u;
            uint32_t l_kw = 0u;
            if (hs0_i != 0u) {
                cb_reserve_back(cb_s_lo, 8u);
                l_slo = get_write_ptr(cb_s_lo);
                const auto s_ss_i = TensorAccessor(s_ss_args, mtbl->gdn_ssm_addr[sid], s_tb);
                for (uint32_t j = 0u; j < 8u; ++j) {
                    uint32_t jj = (j + bank_rot) & 7u;
                    noc_async_read_one_packet(s_ss_i.get_noc_addr(s_base + jj), l_slo + jj * s_tb, s_tb);
                }
            }
            if (wlen_i > 0u) {
                cb_reserve_back(cb_k_win, 4u);
                l_kw = get_write_ptr(cb_k_win);
                const auto s_wke_i = TensorAccessor(s_win_ke_args, mtbl->gdn_win_ke_addr[sid]);
                uint32_t rd_bytes = (wlen_i <= 16u) ? 1024u : 2048u;
                for (uint32_t d = 0u; d < 4u; ++d) {
                    noc_async_read_one_packet(s_wke_i.get_noc_addr(wk_base + d), l_kw + (d << 11), rd_bytes);
                }
            }
            cb_reserve_back(cb_gamma_8, 2u);
            const uint32_t l_gm = get_write_ptr(cb_gamma_8);
            zero_tile8(l_gm);
            zero_tile8(l_gm + 512u);
            if (hs0_i != 0u) {
                fill_tile8_row(l_gm, li, f32_to_bf16(fast_exp_f32(g_log[li] + g_win_last[li])));
            }
            if (wlen_i > 0u) {
                uint16_t* wd = reinterpret_cast<uint16_t*>(l_gm + 512u);
                const float* wg_f = reinterpret_cast<const float*>(l1_win_g + (li << 7));
                for (uint32_t j = 0u; j < wlen_i; ++j) {
                    wd[tile8_elem_off(li, j)] = f32_to_bf16(fast_exp_f32(g_log[li] + g_win_last[li] - wg_f[j]));
                }
            }
            l1_fence_word(l_gm + 1020u);
            cb_push_back(cb_gamma_8, 2u);

            noc_async_read_barrier();
            if (hs0_i != 0u) {
                cb_push_back(cb_s_lo, 8u);
            }
            if (wlen_i > 0u) {
                if (wlen_i < 32u) {
                    invalidate_l1_cache();
                    for (uint32_t d = 0u; d < 4u; ++d) {
                        zero_tile32_rows_from(l_kw + (d << 11), wlen_i);
                    }
                    l1_fence_word(l_kw + (3u << 11) + 2044u);
                }
                cb_push_back(cb_k_win, 4u);
            }
        }

        if (vh < 16u) {
            volatile tt_l1_ptr uint32_t* sem_conv_ptr = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(sem_conv_id));
            noc_semaphore_wait(sem_conv_ptr, 1u);
            noc_semaphore_set(sem_conv_ptr, 0u);
            for (uint32_t li = 0u; li < u_cnt; ++li) {
                const auto s_cs_i = TensorAccessor(s_cs_args, mtbl->gdn_conv_addr[sids[li]]);
                uint32_t cs_base_li = l1_cs_base + li * 3072u;
                for (uint32_t ci = 0u; ci < 8u; ++ci) {
                    uint32_t cs_old = cs_base_li + (ci << 8);
                    uint32_t raw_c = l1_raw + (ci << 9);
                    uint32_t cs_dst = l1_cs_new + (ci << 8);
                    uint32_t* zp = reinterpret_cast<uint32_t*>(cs_dst);
                    for (uint32_t i = 0u; i < 64u; ++i) {
                        zp[i] = 0u;
                    }
                    if (poss[li] != 0u) {
                        copy_cs256_row_to_cs256(cs_old, 1u, cs_dst, 0u);
                        copy_cs256_row_to_cs256(cs_old, 2u, cs_dst, 1u);
                    }
                    copy_tile8_row_to_cs256(raw_c, li, cs_dst, 2u);
                    l1_fence_word(cs_dst + 252u);
                    uint64_t cs_noc = s_cs_i.get_noc_addr(cs_tile_off + tds[ci]);
                    noc_async_write_one_packet(cs_dst, cs_noc, 128u);
                    noc_async_write_one_packet(cs_dst + 128u, cs_noc + 512u, 128u);
                }
                noc_async_writes_flushed();
            }
        }

        noc_async_write_barrier();
        noc_async_atomic_barrier();
        return;
    }

    uint32_t vh = get_absolute_logical_y() * 8u + get_absolute_logical_x();
    uint32_t partner_vh = vh & 15u;
    uint32_t partner_lx = partner_vh & 7u;
    uint32_t partner_ly = partner_vh >> 3;
    uint32_t partner_x = (px_lut[partner_lx >> 2] >> ((partner_lx & 3u) << 3)) & 0xFFu;
    uint32_t partner_y = (py_lut[partner_ly >> 2] >> ((partner_ly & 3u) << 3)) & 0xFFu;

    const auto s_ctrl = TensorAccessor(s_ctrl_args, ctrl_addr);
    const auto s_raw = TensorAccessor(s_raw_args, raw_addr);
    const auto s_z = TensorAccessor(s_z_args, z_addr);
    const auto s_a = TensorAccessor(s_a_args, a_addr);
    const auto s_b = TensorAccessor(s_b_args, b_addr);
    const auto s_cw = TensorAccessor(s_cw_args, cw_addr);
    const auto s_cs = TensorAccessor(s_cs_args, cs_addr);
    const auto s_sn = TensorAccessor(s_sn_args, sn_addr);
    const auto s_adt = TensorAccessor(s_adt_args, adt_addr);
    const auto s_ss = TensorAccessor(s_ss_args, ss_addr, s_tb);
    const auto s_win_ke = TensorAccessor(s_win_ke_args, win_ke_addr);
    const auto s_win_g = TensorAccessor(s_win_g_args, win_g_addr);
    const auto s_cand_g = TensorAccessor(s_cand_g_args, cand_g_addr);

    const uint32_t scr = get_write_ptr(cb_rd_scr);
    const uint32_t l1_ctrl = scr;
    const uint32_t l1_adt = scr + 640u;
    const uint32_t l1_a = scr + 896u;
    const uint32_t l1_b = scr + 1152u;
    const uint32_t l1_win_g = scr + 1408u;
    const uint32_t l1_cand_g = scr + 1536u;
    const uint32_t l1_sn_raw = scr + 1600u;
    const uint32_t l1_raw = scr + 2112u;
    const uint32_t l1_cs = scr + 8256u;
    const uint32_t l1_cw = scr + 11328u;
    const uint32_t l1_cs_new = scr + 17472u;

    const uint32_t kh = vh & 15u;
    const uint32_t ab_face_off = (vh >= 16u) ? 512u : 0u;
    const uint32_t cs_tile_off = gdn_gi * 256u;
    const uint32_t head_idx = gdn_gi * 32u + vh;

    const uint64_t ctrl_noc0 = s_ctrl.get_noc_addr(0u);
    noc_async_read(ctrl_noc0, l1_ctrl, 64u);
    noc_async_read(ctrl_noc0 + 32768u, l1_ctrl + 64u, 512u);
    noc_async_read(s_adt.get_noc_addr(0u) + gdn_gi * 256u, l1_adt, 256u);
    noc_async_read(s_a.get_noc_addr(a_tile_off) + ab_face_off, l1_a, 256u);
    noc_async_read(s_b.get_noc_addr(0u) + ab_face_off, l1_b, 256u);
    noc_async_read(s_win_g.get_noc_addr(head_idx), l1_win_g, 128u);

    for (uint32_t d = 0u; d < 4u; ++d) {
        uint64_t sn_noc = s_sn.get_noc_addr(d);
        noc_async_read(sn_noc, l1_sn_raw + (d << 7), 64u);
        noc_async_read(sn_noc + 512u, l1_sn_raw + (d << 7) + 64u, 64u);
    }

    cb_reserve_back(cb_z_8, 4u);
    const uint32_t l_z = get_write_ptr(cb_z_8);
    for (uint32_t d = 0u; d < 4u; ++d) {
        uint64_t z_noc = s_z.get_noc_addr(vh * 4u + d);
        noc_async_read(z_noc, l_z + (d << 9), 256u);
        noc_async_read(z_noc + 512u, l_z + (d << 9) + 256u, 256u);
    }

    uint32_t tds[12];
    for (uint32_t d = 0u; d < 4u; ++d) {
        tds[d] = kh * 4u + d;
        tds[4u + d] = 64u + kh * 4u + d;
        tds[8u + d] = 128u + vh * 4u + d;
    }
    for (uint32_t ci = 0u; ci < 12u; ++ci) {
        uint32_t td = tds[ci];
        uint64_t raw_noc = s_raw.get_noc_addr(raw_tile_off + td);
        noc_async_read(raw_noc, l1_raw + (ci << 9), 256u);
        noc_async_read(raw_noc + 512u, l1_raw + (ci << 9) + 256u, 256u);
        for (uint32_t tap = 0u; tap < 4u; ++tap) {
            uint64_t cw_noc = s_cw.get_noc_addr(tap * 256u + td);
            uint32_t cw_dst = l1_cw + ((ci * 4u + tap) << 7);
            noc_async_read(cw_noc, cw_dst, 64u);
            noc_async_read(cw_noc + 512u, cw_dst + 64u, 64u);
        }
    }

    cb_reserve_back(cb_ones_32, 1u);
    fill_tile32_bf16(get_write_ptr(cb_ones_32), 0x3F80u);
    l1_fence_word(get_write_ptr(cb_ones_32) + 2044u);
    cb_push_back(cb_ones_32, 1u);

    cb_reserve_back(cb_invd_32, 1u);
    fill_tile32_bf16(get_write_ptr(cb_invd_32), 0x3C00u);
    l1_fence_word(get_write_ptr(cb_invd_32) + 2044u);
    cb_push_back(cb_invd_32, 1u);

    noc_async_read_barrier();
    invalidate_l1_cache();

    cb_push_back(cb_z_8, 4u);

    const BhCtrlHeaderDecFast* hdr = reinterpret_cast<const BhCtrlHeaderDecFast*>(l1_ctrl);
    uint32_t m_valid = hdr->m_tokens;
    if (m_valid == 0u) {
        m_valid = 1u;
    }
    if (m_valid > 8u) {
        m_valid = 8u;
    }
    const uint32_t pos0 = hdr->pos0;
    const uint32_t is_tree = hdr->is_tree;
    uint32_t win_len = hdr->ssm_in_slot;
    if (win_len > 32u) {
        win_len = 32u;
    }
    const uint32_t win_base_pos = hdr->ssm_out_slot;
    const uint32_t has_s0 = (win_base_pos != 0u) ? 1u : 0u;

    const int32_t* par_arr = reinterpret_cast<const int32_t*>(l1_ctrl + 96u);
    const uint64_t* anc_arr = reinterpret_cast<const uint64_t*>(l1_ctrl + 224u);

    uint32_t depth[8];
    uint32_t max_depth = 0u;
    for (uint32_t r = 0u; r < m_valid; ++r) {
        if (is_tree != 0u) {
            int32_t p = par_arr[r];
            depth[r] = (p >= 0 && static_cast<uint32_t>(p) < r) ? (depth[static_cast<uint32_t>(p)] + 1u) : 0u;
        } else {
            depth[r] = r;
        }
        if (depth[r] > max_depth) {
            max_depth = depth[r];
        }
    }

    cb_reserve_back(cb_meta, 1u);
    uint32_t l_meta = get_write_ptr(cb_meta);
    uint32_t meta_word = (m_valid & 0xFu) | ((win_len & 0x3Fu) << 4) | ((has_s0 & 1u) << 10) | ((max_depth & 0xFu) << 11) | ((is_tree & 1u) << 15);
    *reinterpret_cast<uint32_t*>(l_meta) = meta_word;
    l1_fence_word(l_meta);
    cb_push_back(cb_meta, 1u);

    if (pos0 != 0u) {
        for (uint32_t ci = 0u; ci < 12u; ++ci) {
            uint64_t cs_noc = s_cs.get_noc_addr(cs_tile_off + tds[ci]);
            uint32_t cs_dst = l1_cs + (ci << 8);
            noc_async_read(cs_noc, cs_dst, 128u);
            noc_async_read(cs_noc + 512u, cs_dst + 128u, 128u);
        }
    }

    cb_reserve_back(cb_sn_8, 4u);
    const uint32_t l_sn = get_write_ptr(cb_sn_8);
    for (uint32_t d = 0u; d < 4u; ++d) {
        broadcast_row0_128_to_tile8(l1_sn_raw + (d << 7), l_sn + (d << 9));
    }
    l1_fence_word(l_sn + 2044u);
    cb_push_back(cb_sn_8, 4u);

    const float* adt_f = reinterpret_cast<const float*>(l1_adt);
    const float ssm_a_vh = adt_f[vh];
    const float ssm_dt_vh = adt_f[32u + vh];
    const uint16_t* ap = reinterpret_cast<const uint16_t*>(l1_a);
    const uint16_t* bp = reinterpret_cast<const uint16_t*>(l1_b);
    const uint32_t col_in_face = vh & 15u;

    float g_log[8];
    float beta[8];
    float c_cum[8];
    for (uint32_t r = 0u; r < 8u; ++r) {
        if (r < m_valid) {
            float a_val = bf16_to_f32(ap[(r << 4) + col_in_face]);
            float b_val = bf16_to_f32(bp[(r << 4) + col_in_face]);
            g_log[r] = ssm_a_vh * fast_softplus_f32(a_val + ssm_dt_vh);
            beta[r] = fast_sigmoid_f32(b_val);
        } else {
            g_log[r] = 0.0f;
            beta[r] = 0.0f;
        }
    }
    for (uint32_t r = 0u; r < 8u; ++r) {
        if (r < m_valid) {
            if (is_tree != 0u) {
                uint64_t am = anc_arr[r];
                float acc = 0.0f;
                for (uint32_t i = 0u; i <= r; ++i) {
                    if ((am >> i) & 1ULL) {
                        acc += g_log[i];
                    }
                }
                c_cum[r] = acc;
            } else {
                c_cum[r] = (r == 0u) ? g_log[0] : (c_cum[r - 1u] + g_log[r]);
            }
        } else {
            c_cum[r] = 0.0f;
        }
    }

    float* win_g_f = reinterpret_cast<float*>(l1_win_g);
    const float g_win_last = (win_len > 0u) ? win_g_f[win_len - 1u] : 0.0f;

    if (is_tree != 0u) {
        float* cg = reinterpret_cast<float*>(l1_cand_g);
        for (uint32_t r = 0u; r < 8u; ++r) {
            cg[r] = g_log[r];
        }
        l1_fence_word(l1_cand_g + 28u);
        noc_async_write(l1_cand_g, s_cand_g.get_noc_addr(head_idx), 64u);
    } else {
        for (uint32_t r = 0u; r < m_valid; ++r) {
            if (win_len + r < 32u) {
                win_g_f[win_len + r] = g_win_last + c_cum[r];
            }
        }
        l1_fence_word(l1_win_g + 124u);
        noc_async_write(l1_win_g, s_win_g.get_noc_addr(head_idx), 128u);
    }

    cb_reserve_back(cb_scal_8, 4u);
    const uint32_t l_sc = get_write_ptr(cb_scal_8);
    zero_tile8(l_sc);
    zero_tile8(l_sc + 512u);
    zero_tile8(l_sc + 1024u);
    zero_tile8(l_sc + 1536u);
    uint16_t* win_dec_p = reinterpret_cast<uint16_t*>(l_sc + 1536u);
    for (uint32_t r = 0u; r < m_valid; ++r) {
        fill_tile8_row(l_sc, r, f32_to_bf16(beta[r]));
        fill_tile8_row(l_sc + 512u, r, f32_to_bf16(fast_exp_f32(c_cum[r] + g_win_last)));
        fill_tile8_row(l_sc + 1024u, r, f32_to_bf16(fast_exp_f32(c_cum[r])));
        for (uint32_t j = 0u; j < win_len; ++j) {
            win_dec_p[tile8_elem_off(r, j)] = f32_to_bf16(fast_exp_f32(c_cum[r] + g_win_last - win_g_f[j]));
        }
    }
    l1_fence_word(l_sc + 2044u);
    cb_push_back(cb_scal_8, 4u);

    if (m_valid > 1u) {
        cb_reserve_back(cb_gamma_8, 2u);
        const uint32_t l_gm = get_write_ptr(cb_gamma_8);
        zero_tile8(l_gm);
        zero_tile8(l_gm + 512u);
        uint16_t* g_tril = reinterpret_cast<uint16_t*>(l_gm);
        uint16_t* g_sbet = reinterpret_cast<uint16_t*>(l_gm + 512u);
        for (uint32_t r = 0u; r < m_valid; ++r) {
            uint64_t am = (is_tree != 0u) ? anc_arr[r] : ((1ULL << (r + 1u)) - 1ULL);
            g_tril[tile8_elem_off(r, r)] = 0x3F80u;
            for (uint32_t i = 0u; i < r; ++i) {
                if ((am >> i) & 1ULL) {
                    float dec = fast_exp_f32(c_cum[r] - c_cum[i]);
                    uint32_t off = tile8_elem_off(r, i);
                    g_tril[off] = f32_to_bf16(dec);
                    g_sbet[off] = f32_to_bf16(beta[r] * dec);
                }
            }
        }
        l1_fence_word(l_gm + 1020u);
        cb_push_back(cb_gamma_8, 2u);

        if (max_depth > 0u) {
            cb_reserve_back(cb_id_8, 1u);
            const uint32_t l_id = get_write_ptr(cb_id_8);
            zero_tile8(l_id);
            uint16_t* id_p = reinterpret_cast<uint16_t*>(l_id);
            for (uint32_t r = 0u; r < 8u; ++r) {
                id_p[tile8_elem_off(r, r)] = 0x3F80u;
            }
            l1_fence_word(l_id + 508u);
            cb_push_back(cb_id_8, 1u);
        }
    }

    int32_t tab[8][4];
    for (uint32_t r = 0u; r < m_valid; ++r) {
        int32_t cur_nid = static_cast<int32_t>(r);
        for (uint32_t back = 0u; back < 4u; ++back) {
            tab[r][3u - back] = cur_nid;
            if (is_tree != 0u) {
                cur_nid = (cur_nid >= 0) ? par_arr[cur_nid] : (cur_nid - 1);
            } else {
                cur_nid = cur_nid - 1;
            }
        }
    }

    if (pos0 != 0u) {
        noc_async_read_barrier();
        invalidate_l1_cache();
    }

    if (is_tree == 0u && vh >= 16u) {
        uint32_t sem_conv_addr = get_semaphore(sem_conv_id);
        noc_semaphore_inc(get_noc_addr(partner_x, partner_y, sem_conv_addr), 1u);
    }

    bool conv_lo_pending = (is_tree == 0u && vh < 16u);
    if (is_tree == 0u) {
        for (uint32_t ci = 8u; ci < 12u; ++ci) {
            uint32_t cs_old = l1_cs + (ci << 8);
            uint32_t raw_c = l1_raw + (ci << 9);
            uint32_t cs_dst = l1_cs_new + (ci << 8);
            uint32_t* zp = reinterpret_cast<uint32_t*>(cs_dst);
            for (uint32_t i = 0u; i < 64u; ++i) {
                zp[i] = 0u;
            }
            for (uint32_t tap = 0u; tap < 3u; ++tap) {
                int32_t st = static_cast<int32_t>(m_valid) - 3 + static_cast<int32_t>(tap);
                if (st < 0) {
                    if (pos0 != 0u) {
                        copy_cs256_row_to_cs256(cs_old, static_cast<uint32_t>(st + 3), cs_dst, tap);
                    }
                } else {
                    copy_tile8_row_to_cs256(raw_c, static_cast<uint32_t>(st), cs_dst, tap);
                }
            }
            l1_fence_word(cs_dst + 252u);
            uint64_t cs_noc = s_cs.get_noc_addr(cs_tile_off + tds[ci]);
            noc_async_write_one_packet(cs_dst, cs_noc, 128u);
            noc_async_write_one_packet(cs_dst + 128u, cs_noc + 512u, 128u);
        }
    }

    uint32_t l_slo = 0u;
    uint32_t l_kw = 0u;
    uint32_t l_ew = 0u;
    if (has_s0 != 0u) {
        cb_reserve_back(cb_s_lo, 8u);
        l_slo = get_write_ptr(cb_s_lo);
        uint32_t s_base = gdn_gi * 512u + vh * 16u;
        const uint32_t bank_rot = vh & 7u;
        for (uint32_t j = 0u; j < 8u; ++j) {
            uint32_t jj = (j + bank_rot) & 7u;
            noc_async_read_one_packet(s_ss.get_noc_addr(s_base + jj), l_slo + jj * s_tb, s_tb);
        }
    }
    if (win_len > 0u) {
        cb_reserve_back(cb_k_win, 4u);
        cb_reserve_back(cb_e_win, 4u);
        l_kw = get_write_ptr(cb_k_win);
        l_ew = get_write_ptr(cb_e_win);
        uint32_t wk_base = gdn_gi * 256u + vh * 8u;
        if (win_len <= 16u) {
            for (uint32_t d = 0u; d < 4u; ++d) {
                noc_async_read(s_win_ke.get_noc_addr(wk_base + d), l_kw + (d << 11), 1024u);
                noc_async_read(s_win_ke.get_noc_addr(wk_base + 4u + d), l_ew + (d << 11), 1024u);
            }
        } else {
            for (uint32_t d = 0u; d < 4u; ++d) {
                noc_async_read_page(wk_base + d, s_win_ke, l_kw + (d << 11));
                noc_async_read_page(wk_base + 4u + d, s_win_ke, l_ew + (d << 11));
            }
        }
    }

    for (uint32_t ci = 0u; ci < 12u; ++ci) {
        cb_reserve_back(cb_conv_w, 4u);
        const uint32_t l_cw_dst = get_write_ptr(cb_conv_w);
        for (uint32_t tap = 0u; tap < 4u; ++tap) {
            broadcast_row0_128_to_tile8(l1_cw + ((ci * 4u + tap) << 7), l_cw_dst + (tap << 9));
        }
        l1_fence_word(l_cw_dst + 2044u);
        cb_push_back(cb_conv_w, 4u);

        cb_reserve_back(cb_conv_tap, 4u);
        const uint32_t l_tp = get_write_ptr(cb_conv_tap);
        const uint32_t raw_c = l1_raw + (ci << 9);
        const uint32_t cs_c = l1_cs + (ci << 8);
        for (uint32_t r = 0u; r < 8u; ++r) {
            if (r < m_valid) {
                for (uint32_t tap = 0u; tap < 4u; ++tap) {
                    int32_t nid = tab[r][tap];
                    uint32_t dst_t = l_tp + (tap << 9);
                    if (nid >= 0) {
                        copy_tile8_row_to_tile8(raw_c, static_cast<uint32_t>(nid), dst_t, r);
                    } else {
                        int32_t hs = 3 + nid;
                        if (pos0 != 0u && hs >= 0 && hs < 3) {
                            copy_cs256_row_to_tile8(cs_c, static_cast<uint32_t>(hs), dst_t, r);
                        } else {
                            zero_tile8_row(dst_t, r);
                        }
                    }
                }
            } else {
                for (uint32_t tap = 0u; tap < 4u; ++tap) {
                    zero_tile8_row(l_tp + (tap << 9), r);
                }
            }
        }
        l1_fence_word(l_tp + 2044u);
        cb_push_back(cb_conv_tap, 4u);
    }

    if (has_s0 != 0u || win_len > 0u) {
        noc_async_read_barrier();
    }
    if (has_s0 != 0u) {
        cb_push_back(cb_s_lo, 8u);
    }
    if (win_len > 0u) {
        if (win_len < 32u) {
            invalidate_l1_cache();
            for (uint32_t d = 0u; d < 4u; ++d) {
                zero_tile32_rows_from(l_kw + (d << 11), win_len);
                zero_tile32_rows_from(l_ew + (d << 11), win_len);
            }
            l1_fence_word(l_ew + (3u << 11) + 2044u);
        }
        cb_push_back(cb_k_win, 4u);
        cb_push_back(cb_e_win, 4u);
    }

    if (m_valid > 1u) {
        cb_reserve_back(cb_k_32, 4u);
        const uint32_t l_k32 = get_write_ptr(cb_k_32);
        for (uint32_t d = 0u; d < 4u; ++d) {
            zero_tile32(l_k32 + (d << 11));
        }
        cb_wait_front(cb_k_to_rd, 4u);
        invalidate_l1_cache();
        const uint32_t l_k8 = get_read_ptr(cb_k_to_rd);
        for (uint32_t d = 0u; d < 4u; ++d) {
            expand_tile8_to_tile32(l_k8 + (d << 9), l_k32 + (d << 11));
        }
        l1_fence_word(l_k32 + (3u << 11) + 764u);
        cb_pop_front(cb_k_to_rd, 4u);
        cb_push_back(cb_k_32, 4u);

        if (max_depth > 0u) {
            cb_reserve_back(cb_l_32, 1u);
            const uint32_t l_l32 = get_write_ptr(cb_l_32);
            zero_tile32(l_l32);
            cb_wait_front(cb_l_to_rd, 1u);
            invalidate_l1_cache();
            expand_tile8_to_tile32(get_read_ptr(cb_l_to_rd), l_l32);
            l1_fence_word(l_l32 + 764u);
            cb_pop_front(cb_l_to_rd, 1u);
            cb_push_back(cb_l_32, 1u);

            cb_reserve_back(cb_rhs_e_32, 4u);
            const uint32_t l_r32 = get_write_ptr(cb_rhs_e_32);
            for (uint32_t d = 0u; d < 4u; ++d) {
                zero_tile32(l_r32 + (d << 11));
            }
            cb_wait_front(cb_rhs_e_to_rd, 4u);
            invalidate_l1_cache();
            const uint32_t l_r8 = get_read_ptr(cb_rhs_e_to_rd);
            for (uint32_t d = 0u; d < 4u; ++d) {
                expand_tile8_to_tile32(l_r8 + (d << 9), l_r32 + (d << 11));
            }
            l1_fence_word(l_r32 + (3u << 11) + 764u);
            cb_pop_front(cb_rhs_e_to_rd, 4u);
            cb_push_back(cb_rhs_e_32, 4u);
        }

        cb_reserve_back(cb_rhs_e_32, 4u);
        const uint32_t l_e32 = get_write_ptr(cb_rhs_e_32);
        for (uint32_t d = 0u; d < 4u; ++d) {
            zero_tile32(l_e32 + (d << 11));
        }
        cb_wait_front(cb_rhs_e_to_rd, 4u);
        invalidate_l1_cache();
        const uint32_t l_e8 = get_read_ptr(cb_rhs_e_to_rd);
        for (uint32_t d = 0u; d < 4u; ++d) {
            expand_tile8_to_tile32(l_e8 + (d << 9), l_e32 + (d << 11));
        }
        l1_fence_word(l_e32 + (3u << 11) + 764u);
        cb_pop_front(cb_rhs_e_to_rd, 4u);
        cb_push_back(cb_rhs_e_32, 4u);
    }

    if (conv_lo_pending) {
        volatile tt_l1_ptr uint32_t* sem_conv_ptr = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(sem_conv_id));
        noc_semaphore_wait(sem_conv_ptr, 1u);
        noc_semaphore_set(sem_conv_ptr, 0u);
        for (uint32_t ci = 0u; ci < 8u; ++ci) {
            uint32_t cs_old = l1_cs + (ci << 8);
            uint32_t raw_c = l1_raw + (ci << 9);
            uint32_t cs_dst = l1_cs_new + (ci << 8);
            uint32_t* zp = reinterpret_cast<uint32_t*>(cs_dst);
            for (uint32_t i = 0u; i < 64u; ++i) {
                zp[i] = 0u;
            }
            for (uint32_t tap = 0u; tap < 3u; ++tap) {
                int32_t st = static_cast<int32_t>(m_valid) - 3 + static_cast<int32_t>(tap);
                if (st < 0) {
                    if (pos0 != 0u) {
                        copy_cs256_row_to_cs256(cs_old, static_cast<uint32_t>(st + 3), cs_dst, tap);
                    }
                } else {
                    copy_tile8_row_to_cs256(raw_c, static_cast<uint32_t>(st), cs_dst, tap);
                }
            }
            l1_fence_word(cs_dst + 252u);
            uint64_t cs_noc = s_cs.get_noc_addr(cs_tile_off + tds[ci]);
            noc_async_write_one_packet(cs_dst, cs_noc, 128u);
            noc_async_write_one_packet(cs_dst + 128u, cs_noc + 512u, 128u);
        }
    }

    noc_async_write_barrier();
    noc_async_atomic_barrier();
}
