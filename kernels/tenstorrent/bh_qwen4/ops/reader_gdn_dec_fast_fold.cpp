#include <cstdint>
#include "api/dataflow/dataflow_api.h"

struct BhCtrlHeaderFoldR {
    uint32_t m_tokens;
    uint32_t pos0;
    uint32_t kv_len;
    uint32_t is_tree;
    uint32_t n_acc_prev;
    uint32_t ssm_in_slot;
    uint32_t ssm_out_slot;
    uint32_t ctrl_flags;
};

static inline void l1_fence_word_fr(uint32_t addr) {
    const uint32_t v = *reinterpret_cast<const volatile uint32_t*>(addr);
    asm volatile("addi zero, %0, 0" :: "r"(v) : "memory");
}

static inline uint16_t f32_to_bf16_fr(float f) {
    uint32_t u;
    __builtin_memcpy(&u, &f, 4);
    uint32_t lsb = (u >> 16) & 1u;
    u += 0x7FFFu + lsb;
    return static_cast<uint16_t>(u >> 16);
}

static inline float fast_exp_f32_fr(float x) {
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

static inline void fill_tile32_bf16_fr(uint32_t l1_addr, uint16_t val) {
    uint32_t v32 = (static_cast<uint32_t>(val) << 16) | val;
    uint32_t* p = reinterpret_cast<uint32_t*>(l1_addr);
    for (uint32_t i = 0u; i < 512u; ++i) {
        p[i] = v32;
    }
}

static inline void fill_tile32_row_bf16_fr(uint32_t tile_addr, uint32_t r, uint16_t val) {
    uint32_t v32 = (static_cast<uint32_t>(val) << 16) | val;
    uint32_t df = (r >> 4) << 1;
    uint32_t dr = r & 15u;
    uint32_t* d0 = reinterpret_cast<uint32_t*>(tile_addr + (df << 9) + (dr << 5));
    uint32_t* d1 = reinterpret_cast<uint32_t*>(tile_addr + ((df + 1u) << 9) + (dr << 5));
    for (uint32_t c = 0u; c < 8u; ++c) {
        d0[c] = v32;
        d1[c] = v32;
    }
}

static inline void zero_tile32_rows_from_fr(uint32_t tile_addr, uint32_t start_row) {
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

void kernel_main() {
    constexpr auto s_ctrl_args = TensorAccessorArgs<0>();
    constexpr auto s_ss_args = TensorAccessorArgs<s_ctrl_args.next_compile_time_args_offset()>();
    constexpr auto s_win_ke_args = TensorAccessorArgs<s_ss_args.next_compile_time_args_offset()>();
    constexpr auto s_win_g_args = TensorAccessorArgs<s_win_ke_args.next_compile_time_args_offset()>();

    uint32_t ctrl_addr = get_arg_val<uint32_t>(0);
    uint32_t ss_addr = get_arg_val<uint32_t>(1);
    uint32_t win_ke_addr = get_arg_val<uint32_t>(2);
    uint32_t win_g_addr = get_arg_val<uint32_t>(3);
    uint32_t start_head = get_arg_val<uint32_t>(4);
    uint32_t num_heads = get_arg_val<uint32_t>(5);

    if (num_heads == 0u) {
        return;
    }

    constexpr tt::CBIndex cb_s_in = tt::CBIndex::c_0;
    const uint32_t s_tb = get_tile_size(cb_s_in);

    const auto s_ctrl = TensorAccessor(s_ctrl_args, ctrl_addr);
    const auto s_ss = TensorAccessor(s_ss_args, ss_addr, s_tb);
    const auto s_win_ke = TensorAccessor(s_win_ke_args, win_ke_addr);
    const auto s_win_g = TensorAccessor(s_win_g_args, win_g_addr);

    constexpr tt::CBIndex cb_k_win = tt::CBIndex::c_1;
    constexpr tt::CBIndex cb_e_win = tt::CBIndex::c_2;
    constexpr tt::CBIndex cb_scal = tt::CBIndex::c_3;
    constexpr tt::CBIndex cb_meta = tt::CBIndex::c_4;
    constexpr tt::CBIndex cb_ctrl_scr = tt::CBIndex::c_5;

    const uint32_t l1_scr = get_write_ptr(cb_ctrl_scr);
    const uint32_t l1_ctrl = l1_scr;
    const uint32_t l1_wg = l1_scr + 64u;

    noc_async_read(s_ctrl.get_noc_addr(0u), l1_ctrl, 64u);
    noc_async_read_barrier();
    invalidate_l1_cache();

    const BhCtrlHeaderFoldR* hdr = reinterpret_cast<const BhCtrlHeaderFoldR*>(l1_ctrl);
    uint32_t win_len = hdr->ssm_in_slot;
    if (win_len > 32u) {
        win_len = 32u;
    }
    const uint32_t has_s0 = (hdr->ssm_out_slot != 0u) ? 1u : 0u;

    cb_reserve_back(cb_meta, 1u);
    uint32_t l_meta = get_write_ptr(cb_meta);
    *reinterpret_cast<uint32_t*>(l_meta) = (win_len & 0x3Fu) | ((has_s0 & 1u) << 6);
    l1_fence_word_fr(l_meta);
    cb_push_back(cb_meta, 1u);

    if (win_len == 0u) {
        return;
    }

    const uint32_t end_head = start_head + num_heads;
    for (uint32_t hid = start_head; hid < end_head; ++hid) {
        const uint32_t wk_base = hid * 8u;
        const uint32_t s_base = hid * 16u;

        cb_reserve_back(cb_k_win, 4u);
        cb_reserve_back(cb_e_win, 4u);
        cb_reserve_back(cb_scal, 2u);
        if (has_s0 != 0u) {
            cb_reserve_back(cb_s_in, 16u);
        }

        const uint32_t l_kw = get_write_ptr(cb_k_win);
        const uint32_t l_ew = get_write_ptr(cb_e_win);
        const uint32_t l_sc = get_write_ptr(cb_scal);
        const uint32_t l_si = (has_s0 != 0u) ? get_write_ptr(cb_s_in) : 0u;

        noc_async_read(s_win_g.get_noc_addr(hid), l1_wg, 128u);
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
        if (has_s0 != 0u) {
            for (uint32_t j = 0u; j < 16u; ++j) {
                noc_async_read_one_packet(s_ss.get_noc_addr(s_base + j), l_si + j * s_tb, s_tb);
            }
        }
        noc_async_read_barrier();
        invalidate_l1_cache();

        const float* wg = reinterpret_cast<const float*>(l1_wg);
        const float g_last = wg[win_len - 1u];
        for (uint32_t r = 0u; r < 32u; ++r) {
            uint16_t v = (r < win_len) ? f32_to_bf16_fr(fast_exp_f32_fr(g_last - wg[r])) : 0u;
            fill_tile32_row_bf16_fr(l_sc, r, v);
        }
        fill_tile32_bf16_fr(l_sc + 2048u, f32_to_bf16_fr(fast_exp_f32_fr(g_last)));
        l1_fence_word_fr(l_sc + 4092u);

        if (win_len < 32u) {
            for (uint32_t d = 0u; d < 4u; ++d) {
                zero_tile32_rows_from_fr(l_kw + (d << 11), win_len);
                zero_tile32_rows_from_fr(l_ew + (d << 11), win_len);
            }
            l1_fence_word_fr(l_ew + (3u << 11) + 2044u);
        }

        cb_push_back(cb_scal, 2u);
        cb_push_back(cb_k_win, 4u);
        cb_push_back(cb_e_win, 4u);
        if (has_s0 != 0u) {
            cb_push_back(cb_s_in, 16u);
        }
    }
}
