#include <cstdint>
#include "api/dataflow/dataflow_api.h"

namespace {

constexpr uint32_t CB_CW_ROW0 = tt::CBIndex::c_3;
constexpr uint32_t CB_SCAL = tt::CBIndex::c_5;
constexpr uint32_t CB_CW_CACHE = tt::CBIndex::c_8;
constexpr uint32_t CB_AB_TMP = tt::CBIndex::c_9;
constexpr uint32_t CB_GAM_IN = tt::CBIndex::c_10;
constexpr uint32_t CB_PKT = tt::CBIndex::c_16;
constexpr uint32_t CB_CW_STAGE = tt::CBIndex::c_30;

constexpr uint32_t PKT_TILES = 24u;
constexpr uint32_t CW_STAGE_STRIDE = 576u;

FORCE_INLINE uint32_t tile_elem_off(uint32_t r, uint32_t c) {
    uint32_t face = ((r >> 4) << 1) | (c >> 4);
    return (face << 8) + ((r & 15u) << 4) + (c & 15u);
}

FORCE_INLINE uint64_t core_noc_addr(uint32_t xy, uint32_t l1_addr) {
    return get_noc_addr(xy >> 8, xy & 0xFFu, l1_addr);
}

FORCE_INLINE uint32_t fp32_neg_bits_to_fixed19(uint32_t u) {
    if ((u & 0x80000000u) == 0u) {
        return 0u;
    }
    uint32_t mag = u & 0x7FFFFFFFu;
    int32_t exp = static_cast<int32_t>(mag >> 23) - 127;
    if (exp < -19) {
        return 0u;
    }
    if (exp >= 12) {
        return 0x7FFFFFFFu;
    }
    uint32_t mant = (mag & 0x007FFFFFu) | 0x00800000u;
    int32_t sh = exp + 19 - 23;
    return (sh >= 0) ? (mant << sh) : (mant >> (-sh));
}

FORCE_INLINE void zero_tile_bf16(uint32_t l1_addr) {
    uint32_t* p = reinterpret_cast<uint32_t*>(l1_addr);
    for (uint32_t i = 0u; i < 512u; ++i) {
        p[i] = 0u;
    }
}

FORCE_INLINE void l1_fence_word(uint32_t addr) {
    const uint32_t v = *reinterpret_cast<const volatile uint32_t*>(addr);
    asm volatile("addi zero, %0, 0" :: "r"(v) : "memory");
}

}

void kernel_main() {
    constexpr auto s_ctrl_args = TensorAccessorArgs<0>();
    constexpr auto s_a_args = TensorAccessorArgs<s_ctrl_args.next_compile_time_args_offset()>();
    constexpr auto s_b_args = TensorAccessorArgs<s_a_args.next_compile_time_args_offset()>();
    constexpr auto s_sa_args = TensorAccessorArgs<s_b_args.next_compile_time_args_offset()>();
    constexpr auto s_sdt_args = TensorAccessorArgs<s_sa_args.next_compile_time_args_offset()>();
    constexpr auto s_cw_args = TensorAccessorArgs<s_sdt_args.next_compile_time_args_offset()>();

    const uint32_t ctrl_addr = get_arg_val<uint32_t>(0);
    const uint32_t a_addr = get_arg_val<uint32_t>(1);
    const uint32_t b_addr = get_arg_val<uint32_t>(2);
    const uint32_t sa_addr = get_arg_val<uint32_t>(3);
    const uint32_t sdt_addr = get_arg_val<uint32_t>(4);
    const uint32_t cw_addr = get_arg_val<uint32_t>(5);
    const uint32_t me = get_arg_val<uint32_t>(6);
    const uint32_t n_makers = get_arg_val<uint32_t>(7);
    const uint32_t mt = get_arg_val<uint32_t>(8);
    const uint32_t sync_l1_addr = get_arg_val<uint32_t>(9);

    uint32_t sem_addrs[4];
    for (uint32_t s = 0u; s < 4u; ++s) {
        sem_addrs[s] = get_semaphore(get_arg_val<uint32_t>(10u + s));
    }
    uint32_t keeper_xy[32];
    for (uint32_t h = 0u; h < 32u; ++h) {
        keeper_xy[h] = get_arg_val<uint32_t>(14u + h);
    }

    const auto s_ctrl = TensorAccessor(s_ctrl_args, ctrl_addr);
    const auto s_a = TensorAccessor(s_a_args, a_addr, 2048u);
    const auto s_b = TensorAccessor(s_b_args, b_addr, 2048u);
    const auto s_sa = TensorAccessor(s_sa_args, sa_addr, 2048u);
    const auto s_sdt = TensorAccessor(s_sdt_args, sdt_addr, 2048u);
    const auto s_cw = TensorAccessor(s_cw_args, cw_addr, 2048u);

    const uint32_t l_cw_stage = get_write_ptr(CB_CW_STAGE);
    const uint32_t l_ab = get_write_ptr(CB_AB_TMP);
    const uint32_t l_sa = l_ab;
    const uint32_t l_sdt = l_ab + 2048u;
    const uint32_t l_a_blk = l_ab + 4096u;
    const uint32_t l_b_blk = l_ab + 6144u;

    noc_async_read(s_ctrl.get_noc_addr(0u), l_cw_stage, 64u);
    noc_async_read_page(0u, s_sa, l_sa);
    noc_async_read_page(0u, s_sdt, l_sdt);

    const uint32_t cw_row0_base = get_write_ptr(CB_CW_ROW0);
    for (uint32_t t = 0u; t < 8u; ++t) {
        zero_tile_bf16(cw_row0_base + (t << 11));
    }
    const uint32_t scal_base = get_write_ptr(CB_SCAL);
    for (uint32_t t = 0u; t < 8u; ++t) {
        zero_tile_bf16(scal_base + (t << 11));
    }
    l1_fence_word(scal_base + (7u << 11) + 2044u);

    noc_async_read_barrier();
    invalidate_l1_cache();

    uint32_t m_valid = reinterpret_cast<const volatile uint32_t*>(l_cw_stage)[0];
    const uint32_t max_tok = mt << 5;
    if (m_valid > max_tok) {
        m_valid = max_tok;
    }

    uint16_t ssm_a_bf[32];
    uint16_t ssm_dt_bf[32];
    const uint16_t* sa_p = reinterpret_cast<const uint16_t*>(l_sa);
    const uint16_t* sdt_p = reinterpret_cast<const uint16_t*>(l_sdt);
    for (uint32_t h = 0u; h < 32u; ++h) {
        uint32_t off = tile_elem_off(0u, h);
        ssm_a_bf[h] = sa_p[off];
        ssm_dt_bf[h] = sdt_p[off];
    }

    const uint32_t cw_cache_base = get_write_ptr(CB_CW_CACHE);
    uint8_t kh_slot[16];
    for (uint32_t k = 0u; k < 16u; ++k) {
        kh_slot[k] = 0xFFu;
    }
    uint32_t n_cached = 0u;
    uint32_t shown = 0u;
    uint32_t freed = 0u;

    const auto free_pkts = [&]() {
        invalidate_l1_cache();
        while (freed < shown) {
            volatile tt_l1_ptr uint32_t* sp = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(sem_addrs[freed & 3u]);
            if (*sp < (freed >> 2) + 1u) {
                break;
            }
            cb_pop_front(CB_PKT, PKT_TILES);
            ++freed;
        }
    };

    const auto push_cw_4 = [&](uint32_t cache_half_addr) {
        while (!cb_pages_reservable_at_back(CB_CW_ROW0, 4u)) {
            free_pkts();
        }
        cb_reserve_back(CB_CW_ROW0, 4u);
        const uint32_t dst_base = get_write_ptr(CB_CW_ROW0);
        for (uint32_t p = 0u; p < 4u; ++p) {
            uint32_t* dst32 = reinterpret_cast<uint32_t*>(dst_base + (p << 11));
            const uint32_t grp = p >> 1;
            const uint32_t d_base = (p & 1u) << 1;
            const uint32_t grp_addr = cache_half_addr + (grp << 10);
            for (uint32_t sub = 0u; sub < 2u; ++sub) {
                const uint32_t d = d_base + sub;
                for (uint32_t tap = 0u; tap < 4u; ++tap) {
                    const uint32_t* src32 = reinterpret_cast<const uint32_t*>(grp_addr + (((tap << 2) + d) << 6));
                    const uint32_t r = (sub << 2) + tap;
                    uint32_t* f0 = dst32 + (r << 3);
                    uint32_t* f1 = dst32 + 128u + (r << 3);
                    for (uint32_t w = 0u; w < 8u; ++w) {
                        f0[w] = src32[w];
                        f1[w] = src32[8u + w];
                    }
                }
            }
        }
        l1_fence_word(dst_base + (3u << 11) + 764u);
        cb_push_back(CB_CW_ROW0, 4u);
    };

    const uint32_t total_pieces = mt << 4;
    if (me < total_pieces) {
        const uint32_t tm0 = me >> 4;
        noc_async_read_page(tm0, s_a, l_a_blk);
        noc_async_read_page(tm0, s_b, l_b_blk);
    }

    for (uint32_t i = me; i < total_pieces; i += n_makers) {
        const uint32_t tm = i >> 4;
        const uint32_t kh = i & 15u;
        const uint32_t vh0 = kh;
        const uint32_t vh1 = kh + 16u;
        const uint32_t t_start = tm << 5;
        const uint32_t valid_rows = (m_valid > t_start) ? ((m_valid - t_start > 32u) ? 32u : (m_valid - t_start)) : 0u;

        if (kh_slot[kh] == 0xFFu) {
            const uint32_t slot = n_cached++;
            kh_slot[kh] = static_cast<uint8_t>(slot);
            const uint32_t dst_kh = cw_cache_base + (slot << 12);
            const uint32_t g_offs[4] = {
                kh << 2,
                64u + (kh << 2),
                128u + (vh0 << 2),
                128u + (vh1 << 2)
            };
            for (uint32_t g = 0u; g < 4u; ++g) {
                for (uint32_t tap = 0u; tap < 4u; ++tap) {
                    for (uint32_t d = 0u; d < 4u; ++d) {
                        uint32_t page_id = (tap << 8) + g_offs[g] + d;
                        noc_async_read(s_cw.get_noc_addr(page_id), l_cw_stage + ((tap << 2) + d) * CW_STAGE_STRIDE, CW_STAGE_STRIDE);
                    }
                }
                noc_async_read_barrier();
                invalidate_l1_cache();
                for (uint32_t t = 0u; t < 16u; ++t) {
                    const uint32_t* s32 = reinterpret_cast<const uint32_t*>(l_cw_stage + t * CW_STAGE_STRIDE);
                    uint32_t* d32 = reinterpret_cast<uint32_t*>(dst_kh + (((g << 4) + t) << 6));
                    for (uint32_t w = 0u; w < 8u; ++w) {
                        d32[w] = s32[w];
                        d32[8u + w] = s32[128u + w];
                    }
                }
            }
        }

        const uint32_t cache_kh = cw_cache_base + (static_cast<uint32_t>(kh_slot[kh]) << 12);
        push_cw_4(cache_kh + 0u);
        push_cw_4(cache_kh + 2048u);

        noc_async_read_barrier();
        invalidate_l1_cache();

        while (!cb_pages_reservable_at_back(CB_SCAL, 4u)) {
            free_pkts();
        }
        cb_reserve_back(CB_SCAL, 4u);
        const uint32_t l_sc = get_write_ptr(CB_SCAL);
        const uint16_t* ap = reinterpret_cast<const uint16_t*>(l_a_blk);
        const uint16_t* bp = reinterpret_cast<const uint16_t*>(l_b_blk);
        uint16_t* dst_a = reinterpret_cast<uint16_t*>(l_sc + (0u << 11));
        uint16_t* dst_b = reinterpret_cast<uint16_t*>(l_sc + (1u << 11));
        uint16_t* dst_sa = reinterpret_cast<uint16_t*>(l_sc + (2u << 11));
        uint16_t* dst_sdt = reinterpret_cast<uint16_t*>(l_sc + (3u << 11));
        const uint16_t sa0 = ssm_a_bf[vh0];
        const uint16_t sdt0 = ssm_dt_bf[vh0];
        const uint16_t sa1 = ssm_a_bf[vh1];
        const uint16_t sdt1 = ssm_dt_bf[vh1];
        for (uint32_t r = 0u; r < 32u; ++r) {
            uint32_t dst_off0 = tile_elem_off(r, 0u);
            uint32_t dst_off1 = dst_off0 + 1u;
            if (r < valid_rows) {
                uint32_t src_off0 = tile_elem_off(r, vh0);
                uint32_t src_off1 = tile_elem_off(r, vh1);
                dst_a[dst_off0] = ap[src_off0];
                dst_b[dst_off0] = bp[src_off0];
                dst_sa[dst_off0] = sa0;
                dst_sdt[dst_off0] = sdt0;
                dst_a[dst_off1] = ap[src_off1];
                dst_b[dst_off1] = bp[src_off1];
                dst_sa[dst_off1] = sa1;
                dst_sdt[dst_off1] = sdt1;
            } else {
                dst_a[dst_off0] = 0u;
                dst_b[dst_off0] = 0xC1A0u;
                dst_sa[dst_off0] = 0u;
                dst_sdt[dst_off0] = 0u;
                dst_a[dst_off1] = 0u;
                dst_b[dst_off1] = 0xC1A0u;
                dst_sa[dst_off1] = 0u;
                dst_sdt[dst_off1] = 0u;
            }
        }
        l1_fence_word(l_sc + (3u << 11) + 1504u);
        cb_push_back(CB_SCAL, 4u);

        if (i + n_makers < total_pieces) {
            const uint32_t tm_next = (i + n_makers) >> 4;
            noc_async_read_page(tm_next, s_a, l_a_blk);
            noc_async_read_page(tm_next, s_b, l_b_blk);
        }

        while (!cb_pages_available_at_front(CB_GAM_IN, 1u)) {
            free_pkts();
        }
        invalidate_l1_cache();
        const volatile uint32_t* g31_p = reinterpret_cast<const volatile uint32_t*>(get_read_ptr(CB_GAM_IN));
        const uint32_t c_fixed0 = fp32_neg_bits_to_fixed19(g31_p[0]);
        const uint32_t c_fixed1 = fp32_neg_bits_to_fixed19(g31_p[1]);
        cb_pop_front(CB_GAM_IN, 1u);

        while (!cb_pages_available_at_front(CB_PKT, (shown - freed + 1u) * PKT_TILES)) {
            free_pkts();
        }
        noc_semaphore_inc(core_noc_addr(keeper_xy[vh0], sync_l1_addr + (tm << 2)), c_fixed0 + 1u);
        ++shown;

        while (!cb_pages_available_at_front(CB_PKT, (shown - freed + 1u) * PKT_TILES)) {
            free_pkts();
        }
        noc_semaphore_inc(core_noc_addr(keeper_xy[vh1], sync_l1_addr + (tm << 2)), c_fixed1 + 1u);
        ++shown;
    }

    while (freed < shown) {
        free_pkts();
    }
    for (uint32_t s = 0u; s < 4u; ++s) {
        volatile tt_l1_ptr uint32_t* sp = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(sem_addrs[s]);
        noc_semaphore_set(sp, 0u);
        l1_fence_word(sem_addrs[s]);
    }
    noc_async_atomic_barrier();
}
