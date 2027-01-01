#include <cstdint>
#include "api/dataflow/dataflow_api.h"

namespace {

FORCE_INLINE uint32_t mdc_tile_off(uint32_t r, uint32_t c) {
    uint32_t face = ((r >> 4) << 1) | (c >> 4);
    return (face << 8) + ((r & 15u) << 4) + (c & 15u);
}

FORCE_INLINE void mdc_fence(uint32_t addr) {
    const uint32_t v = *reinterpret_cast<const volatile uint32_t*>(addr);
    asm volatile("addi zero, %0, 0" :: "r"(v) : "memory");
}

static inline void mdc_zero_tile(uint32_t l1_addr) {
    uint32_t* p = reinterpret_cast<uint32_t*>(l1_addr);
    for (uint32_t i = 0u; i < 512u; ++i) {
        p[i] = 0u;
    }
}

static inline void mdc_copy_row(const uint16_t* src, uint32_t src_r, uint16_t* dst, uint32_t dst_r) {
    uint32_t sf = (src_r >> 4) << 1;
    uint32_t df = (dst_r >> 4) << 1;
    uint32_t sr = src_r & 15u;
    uint32_t dr = dst_r & 15u;
    const uint32_t* s0 = reinterpret_cast<const uint32_t*>(src + (sf << 8) + (sr << 4));
    const uint32_t* s1 = reinterpret_cast<const uint32_t*>(src + ((sf + 1u) << 8) + (sr << 4));
    uint32_t* d0 = reinterpret_cast<uint32_t*>(dst + (df << 8) + (dr << 4));
    uint32_t* d1 = reinterpret_cast<uint32_t*>(dst + ((df + 1u) << 8) + (dr << 4));
    for (uint32_t c = 0u; c < 8u; ++c) {
        d0[c] = s0[c];
        d1[c] = s1[c];
    }
}

static inline void mdc_zero_row(uint16_t* dst, uint32_t dst_r) {
    uint32_t df = (dst_r >> 4) << 1;
    uint32_t dr = dst_r & 15u;
    uint32_t* d0 = reinterpret_cast<uint32_t*>(dst + (df << 8) + (dr << 4));
    uint32_t* d1 = reinterpret_cast<uint32_t*>(dst + ((df + 1u) << 8) + (dr << 4));
    for (uint32_t c = 0u; c < 8u; ++c) {
        d0[c] = 0u;
        d1[c] = 0u;
    }
}

}

void kernel_main() {
    constexpr uint32_t add_mode = get_compile_time_arg_val(1);
    constexpr uint32_t n_tiles = get_compile_time_arg_val(2);
    constexpr auto s_hid_args = TensorAccessorArgs<3>();
    constexpr auto s_dyn_args = TensorAccessorArgs<s_hid_args.next_compile_time_args_offset()>();
    constexpr auto s_base_args = TensorAccessorArgs<s_dyn_args.next_compile_time_args_offset()>();
    constexpr auto s_x_args = TensorAccessorArgs<s_base_args.next_compile_time_args_offset()>();

    const uint32_t hid_addr = get_arg_val<uint32_t>(0);
    const uint32_t dyn_addr = get_arg_val<uint32_t>(1);
    const uint32_t base_addr = get_arg_val<uint32_t>(2);
    const uint32_t x_addr = get_arg_val<uint32_t>(3);
    const uint32_t block_size = get_arg_val<uint32_t>(4);
    const uint32_t group_size = get_arg_val<uint32_t>(5);
    const uint32_t side = get_arg_val<uint32_t>(6);
    const uint32_t start_work = get_arg_val<uint32_t>(7);
    const uint32_t num_work = get_arg_val<uint32_t>(8);
    const uint32_t b_total = get_arg_val<uint32_t>(9);

    const auto s_hid = TensorAccessor(s_hid_args, hid_addr);
    const auto s_dyn = TensorAccessor(s_dyn_args, dyn_addr);
    const auto s_base = TensorAccessor(s_base_args, base_addr);
    const auto s_x = TensorAccessor(s_x_args, x_addr);

    constexpr tt::CBIndex cb_h0 = tt::CBIndex::c_0;
    constexpr tt::CBIndex cb_h1 = tt::CBIndex::c_1;
    constexpr tt::CBIndex cb_b0 = tt::CBIndex::c_2;
    constexpr tt::CBIndex cb_b1 = tt::CBIndex::c_3;
    constexpr tt::CBIndex cb_d0 = tt::CBIndex::c_4;
    constexpr tt::CBIndex cb_d1 = tt::CBIndex::c_5;
    constexpr tt::CBIndex cb_xin = tt::CBIndex::c_6;
    constexpr tt::CBIndex cb_dcache = tt::CBIndex::c_7;
    constexpr tt::CBIndex cb_hprev = tt::CBIndex::c_8;

    const uint32_t l1_dc0 = get_write_ptr(cb_dcache);
    const uint32_t l1_dc1 = l1_dc0 + 2048u;
    const uint32_t l1_hp = get_write_ptr(cb_hprev);
    uint32_t cached_pg0 = 0xFFFFFFFFu;
    uint32_t cached_pg1 = 0xFFFFFFFFu;

    const uint32_t n_embd = n_tiles << 5;
    const uint32_t n_groups = n_embd / group_size;
    const uint32_t dyn_nt = (4u * n_groups + 31u) >> 5;
    const uint32_t side_off = side * 2u * n_groups;
    const uint32_t base_s0 = side * 2u * n_tiles;
    const uint32_t base_s1 = (side * 2u + 1u) * n_tiles;
    const bool is_g16 = (group_size == 16u);
    const bool uniform_group = (group_size >= 32u) && ((group_size & 31u) == 0u);

    const uint32_t end_work = start_work + num_work;
    for (uint32_t wid = start_work; wid < end_work; ++wid) {
        const uint32_t tm = wid / n_tiles;
        const uint32_t td = wid % n_tiles;
        const uint32_t h_page = tm * n_tiles + td;
        const uint32_t base_bt = tm << 5;

        cb_reserve_back(cb_h0, 1u);
        cb_reserve_back(cb_h1, 1u);
        cb_reserve_back(cb_b0, 1u);
        cb_reserve_back(cb_b1, 1u);
        cb_reserve_back(cb_d0, 1u);
        cb_reserve_back(cb_d1, 1u);

        const uint32_t l_h0 = get_write_ptr(cb_h0);
        const uint32_t l_h1 = get_write_ptr(cb_h1);
        const uint32_t l_d0 = get_write_ptr(cb_d0);
        const uint32_t l_d1 = get_write_ptr(cb_d1);

        noc_async_read_page(h_page, s_hid, l_h0);
        noc_async_read_page(base_s0 + td, s_base, get_write_ptr(cb_b0));
        noc_async_read_page(base_s1 + td, s_base, get_write_ptr(cb_b1));
        if (tm > 0u) {
            noc_async_read_page((tm - 1u) * n_tiles + td, s_hid, l1_hp);
        }
        if constexpr (add_mode != 0u) {
            cb_reserve_back(cb_xin, 1u);
            noc_async_read_page(h_page, s_x, get_write_ptr(cb_xin));
        }

        if (is_g16) {
            const uint32_t g0 = td << 1;
            const uint32_t col0_a = side_off + g0;
            const uint32_t col1_a = side_off + n_groups + g0;
            const uint32_t pg0 = tm * dyn_nt + (col0_a >> 5);
            const uint32_t pg1 = tm * dyn_nt + (col1_a >> 5);
            if (pg0 != cached_pg0) {
                cached_pg0 = pg0;
                noc_async_read_page(pg0, s_dyn, l1_dc0);
            }
            if (pg1 != cached_pg1) {
                cached_pg1 = pg1;
                noc_async_read_page(pg1, s_dyn, l1_dc1);
            }
            noc_async_read_barrier();
            invalidate_l1_cache();

            uint16_t* h0p = reinterpret_cast<uint16_t*>(l_h0);
            uint16_t* h1p = reinterpret_cast<uint16_t*>(l_h1);
            const uint16_t* hpp = reinterpret_cast<const uint16_t*>(l1_hp);
            uint16_t* d0p = reinterpret_cast<uint16_t*>(l_d0);
            uint16_t* d1p = reinterpret_cast<uint16_t*>(l_d1);
            const uint16_t* dc0p = reinterpret_cast<const uint16_t*>(l1_dc0);
            const uint16_t* dc1p = reinterpret_cast<const uint16_t*>(l1_dc1);
            const uint32_t c0_a = col0_a & 31u;
            const uint32_t c1_a = col1_a & 31u;
            const uint32_t active_r = (base_bt < b_total) ? ((b_total - base_bt < 32u) ? (b_total - base_bt) : 32u) : 0u;

            for (uint32_t r = 0u; r < active_r; ++r) {
                const uint32_t bt = base_bt + r;
                const uint32_t slot = bt % block_size;
                if (slot == 0u) {
                    mdc_zero_row(h1p, r);
                } else if (r > 0u) {
                    mdc_copy_row(h0p, r - 1u, h1p, r);
                } else {
                    mdc_copy_row(hpp, 31u, h1p, 0u);
                }
                const uint32_t df = (r >> 4) << 1;
                const uint32_t dr = r & 15u;
                const uint32_t o0 = (df << 8) + (dr << 4);
                const uint32_t o1 = ((df + 1u) << 8) + (dr << 4);
                uint32_t* d0_f0 = reinterpret_cast<uint32_t*>(d0p + o0);
                uint32_t* d0_f1 = reinterpret_cast<uint32_t*>(d0p + o1);
                uint32_t* d1_f0 = reinterpret_cast<uint32_t*>(d1p + o0);
                uint32_t* d1_f1 = reinterpret_cast<uint32_t*>(d1p + o1);
                const uint16_t v0a = dc0p[mdc_tile_off(r, c0_a)];
                const uint16_t v0b = dc0p[mdc_tile_off(r, c0_a + 1u)];
                const uint16_t v1a = dc1p[mdc_tile_off(r, c1_a)];
                const uint16_t v1b = dc1p[mdc_tile_off(r, c1_a + 1u)];
                const uint32_t w0a = (static_cast<uint32_t>(v0a) << 16) | v0a;
                const uint32_t w0b = (static_cast<uint32_t>(v0b) << 16) | v0b;
                const uint32_t w1a = (static_cast<uint32_t>(v1a) << 16) | v1a;
                const uint32_t w1b = (static_cast<uint32_t>(v1b) << 16) | v1b;
                for (uint32_t j = 0u; j < 8u; ++j) {
                    d0_f0[j] = w0a;
                    d0_f1[j] = w0b;
                    d1_f0[j] = w1a;
                    d1_f1[j] = w1b;
                }
            }
            for (uint32_t r = active_r; r < 32u; ++r) {
                mdc_zero_row(h0p, r);
                mdc_zero_row(h1p, r);
                mdc_zero_row(d0p, r);
                mdc_zero_row(d1p, r);
            }
        } else if (uniform_group) {
            const uint32_t g_uni = (td << 5) / group_size;
            const uint32_t col0_uni = side_off + g_uni;
            const uint32_t col1_uni = side_off + n_groups + g_uni;
            const uint32_t pg0_uni = tm * dyn_nt + (col0_uni >> 5);
            const uint32_t pg1_uni = tm * dyn_nt + (col1_uni >> 5);
            if (pg0_uni != cached_pg0) {
                cached_pg0 = pg0_uni;
                noc_async_read_page(pg0_uni, s_dyn, l1_dc0);
            }
            if (pg1_uni != cached_pg1) {
                cached_pg1 = pg1_uni;
                noc_async_read_page(pg1_uni, s_dyn, l1_dc1);
            }
            noc_async_read_barrier();
            invalidate_l1_cache();

            uint16_t* h0p = reinterpret_cast<uint16_t*>(l_h0);
            uint16_t* h1p = reinterpret_cast<uint16_t*>(l_h1);
            const uint16_t* hpp = reinterpret_cast<const uint16_t*>(l1_hp);
            uint16_t* d0p = reinterpret_cast<uint16_t*>(l_d0);
            uint16_t* d1p = reinterpret_cast<uint16_t*>(l_d1);
            const uint16_t* dc0p = reinterpret_cast<const uint16_t*>(l1_dc0);
            const uint16_t* dc1p = reinterpret_cast<const uint16_t*>(l1_dc1);
            const uint32_t c0_in = col0_uni & 31u;
            const uint32_t c1_in = col1_uni & 31u;
            const uint32_t active_r = (base_bt < b_total) ? ((b_total - base_bt < 32u) ? (b_total - base_bt) : 32u) : 0u;

            for (uint32_t r = 0u; r < active_r; ++r) {
                const uint32_t bt = base_bt + r;
                const uint32_t slot = bt % block_size;
                if (slot == 0u) {
                    mdc_zero_row(h1p, r);
                } else if (r > 0u) {
                    mdc_copy_row(h0p, r - 1u, h1p, r);
                } else {
                    mdc_copy_row(hpp, 31u, h1p, 0u);
                }
                const uint32_t df = (r >> 4) << 1;
                const uint32_t dr = r & 15u;
                uint32_t* d0_f0 = reinterpret_cast<uint32_t*>(d0p + (df << 8) + (dr << 4));
                uint32_t* d0_f1 = reinterpret_cast<uint32_t*>(d0p + ((df + 1u) << 8) + (dr << 4));
                uint32_t* d1_f0 = reinterpret_cast<uint32_t*>(d1p + (df << 8) + (dr << 4));
                uint32_t* d1_f1 = reinterpret_cast<uint32_t*>(d1p + ((df + 1u) << 8) + (dr << 4));
                const uint16_t v0 = dc0p[mdc_tile_off(r, c0_in)];
                const uint16_t v1 = dc1p[mdc_tile_off(r, c1_in)];
                const uint32_t v0_32 = (static_cast<uint32_t>(v0) << 16) | v0;
                const uint32_t v1_32 = (static_cast<uint32_t>(v1) << 16) | v1;
                for (uint32_t j = 0u; j < 8u; ++j) {
                    d0_f0[j] = v0_32;
                    d0_f1[j] = v0_32;
                    d1_f0[j] = v1_32;
                    d1_f1[j] = v1_32;
                }
            }
            for (uint32_t r = active_r; r < 32u; ++r) {
                mdc_zero_row(h0p, r);
                mdc_zero_row(h1p, r);
                mdc_zero_row(d0p, r);
                mdc_zero_row(d1p, r);
            }
        } else {
            noc_async_read_barrier();
            invalidate_l1_cache();
            mdc_zero_tile(l_d0);
            mdc_zero_tile(l_d1);
            uint16_t* h0p = reinterpret_cast<uint16_t*>(l_h0);
            uint16_t* h1p = reinterpret_cast<uint16_t*>(l_h1);
            const uint16_t* hpp = reinterpret_cast<const uint16_t*>(l1_hp);
            uint16_t* d0p = reinterpret_cast<uint16_t*>(l_d0);
            uint16_t* d1p = reinterpret_cast<uint16_t*>(l_d1);
            const uint16_t* dc0p = reinterpret_cast<const uint16_t*>(l1_dc0);
            const uint16_t* dc1p = reinterpret_cast<const uint16_t*>(l1_dc1);
            for (uint32_t r = 0u; r < 32u; ++r) {
                const uint32_t bt = base_bt + r;
                if (bt >= b_total) {
                    mdc_zero_row(h0p, r);
                    mdc_zero_row(h1p, r);
                    continue;
                }
                const uint32_t slot = bt % block_size;
                if (slot == 0u) {
                    mdc_zero_row(h1p, r);
                } else if (r > 0u) {
                    mdc_copy_row(h0p, r - 1u, h1p, r);
                } else {
                    mdc_copy_row(hpp, 31u, h1p, 0u);
                }
                for (uint32_t c = 0u; c < 32u; ++c) {
                    const uint32_t g = ((td << 5) + c) / group_size;
                    const uint32_t col0 = side_off + g;
                    const uint32_t col1 = side_off + n_groups + g;
                    const uint32_t pg0 = tm * dyn_nt + (col0 >> 5);
                    const uint32_t pg1 = tm * dyn_nt + (col1 >> 5);
                    if (pg0 != cached_pg0) {
                        cached_pg0 = pg0;
                        noc_async_read_page(pg0, s_dyn, l1_dc0);
                        noc_async_read_barrier();
                        invalidate_l1_cache();
                    }
                    if (pg1 != cached_pg1) {
                        cached_pg1 = pg1;
                        noc_async_read_page(pg1, s_dyn, l1_dc1);
                        noc_async_read_barrier();
                        invalidate_l1_cache();
                    }
                    d0p[mdc_tile_off(r, c)] = dc0p[mdc_tile_off(r, col0 & 31u)];
                    d1p[mdc_tile_off(r, c)] = dc1p[mdc_tile_off(r, col1 & 31u)];
                }
            }
        }

        mdc_fence(l_h0 + 2044u);
        mdc_fence(l_h1 + 2044u);
        mdc_fence(l_d0 + 2044u);
        mdc_fence(l_d1 + 2044u);
        asm volatile("fence rw, rw" ::: "memory");

        cb_push_back(cb_h0, 1u);
        cb_push_back(cb_h1, 1u);
        cb_push_back(cb_b0, 1u);
        cb_push_back(cb_b1, 1u);
        cb_push_back(cb_d0, 1u);
        cb_push_back(cb_d1, 1u);
        if constexpr (add_mode != 0u) {
            cb_push_back(cb_xin, 1u);
        }
    }
}
