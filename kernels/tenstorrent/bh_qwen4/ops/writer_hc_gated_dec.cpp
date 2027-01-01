#include <cstdint>
#include "api/dataflow/dataflow_api.h"

namespace {

constexpr uint32_t STREAMS = 4u;
constexpr uint32_t RANK = 8u;
constexpr uint32_t PARTS = 64u;

constexpr uint32_t CB_DOWN = tt::CBIndex::c_3;
constexpr uint32_t CB_INJECT = tt::CBIndex::c_4;
constexpr uint32_t CB_UP = tt::CBIndex::c_5;
constexpr uint32_t CB_SCALE = tt::CBIndex::c_6;
constexpr uint32_t CB_SCRATCH = tt::CBIndex::c_15;
constexpr uint32_t CB_NEW = tt::CBIndex::c_16;
constexpr uint32_t CB_X = tt::CBIndex::c_22;
constexpr uint32_t CB_TAKEN = tt::CBIndex::c_23;
constexpr uint32_t CB_FRESH = tt::CBIndex::c_29;
constexpr uint32_t CB_SAVED = tt::CBIndex::c_30;

FORCE_INLINE void l1_fence_w(uint32_t addr) {
    const uint32_t v = *reinterpret_cast<const volatile uint32_t*>(addr);
    asm volatile("addi zero, %0, 0" :: "r"(v) : "memory");
}

FORCE_INLINE void read_bf16_32_to_8_w(uint64_t src_noc, uint32_t dst_512) {
    noc_async_read(src_noc, dst_512, 256u);
    noc_async_read(src_noc + 512u, dst_512 + 256u, 256u);
}

FORCE_INLINE void expand_bf16_8_to_32_prezero(uint32_t src_512, uint32_t dst_2048) {
    const uint32_t* s = reinterpret_cast<const uint32_t*>(src_512);
    uint32_t* d = reinterpret_cast<uint32_t*>(dst_2048);
    for (uint32_t i = 0u; i < 64u; ++i) {
        d[i] = s[i];
        d[128u + i] = s[64u + i];
    }
    l1_fence_w(dst_2048 + 764u);
}

}

void kernel_main() {
    constexpr uint32_t stores = get_compile_time_arg_val(0);
    constexpr uint32_t reads = get_compile_time_arg_val(1);
    constexpr uint32_t takes = get_compile_time_arg_val(2);
    constexpr uint32_t has_tap = get_compile_time_arg_val(3);
    constexpr uint32_t down_tb = get_compile_time_arg_val(4);
    constexpr uint32_t up_tb = get_compile_time_arg_val(5);

    constexpr auto s_down_args = TensorAccessorArgs<6>();
    constexpr auto s_inj_args = TensorAccessorArgs<s_down_args.next_compile_time_args_offset()>();
    constexpr auto s_scale_args = TensorAccessorArgs<s_inj_args.next_compile_time_args_offset()>();
    constexpr auto s_st_args = TensorAccessorArgs<s_scale_args.next_compile_time_args_offset()>();
    constexpr auto s_x_args = TensorAccessorArgs<s_st_args.next_compile_time_args_offset()>();
    constexpr auto s_take_args = TensorAccessorArgs<s_x_args.next_compile_time_args_offset()>();
    constexpr auto s_tap_args = TensorAccessorArgs<s_take_args.next_compile_time_args_offset()>();

    const uint32_t role = get_arg_val<uint32_t>(0);
    const uint32_t id = get_arg_val<uint32_t>(1);
    const uint32_t down_addr = get_arg_val<uint32_t>(2);
    const uint32_t inj_addr = get_arg_val<uint32_t>(3);
    const uint32_t up_addr = get_arg_val<uint32_t>(4);
    const uint32_t scale_addr = get_arg_val<uint32_t>(5);
    const uint32_t st_out_addr = get_arg_val<uint32_t>(6);
    const uint32_t x_out_addr = get_arg_val<uint32_t>(7);
    const uint32_t take_out_addr = get_arg_val<uint32_t>(8);
    const uint32_t tap_out_addr = get_arg_val<uint32_t>(9);
    const uint32_t tap_tile_off = get_arg_val<uint32_t>(10);

    if (role == 1u) {
        return;
    }

    if (role == 2u) {
        if constexpr (takes != 0u) {
            if (id == RANK) {
                const auto s_take_out = TensorAccessor(s_take_args, take_out_addr, 4096u);
                cb_wait_front(CB_TAKEN, 1u);
                noc_async_write(get_read_ptr(CB_TAKEN), s_take_out.get_noc_addr(0u), 1024u);
                noc_async_write_barrier();
                cb_pop_front(CB_TAKEN, 1u);
            }
        }
        return;
    }

    const uint32_t td = id;
    const uint32_t scr_base = get_write_ptr(CB_SCRATCH);
    uint32_t* scr32 = reinterpret_cast<uint32_t*>(scr_base);
    constexpr uint32_t scr_words = (stores != 0u) ? (STREAMS * 512u) : 512u;
    for (uint32_t i = 0u; i < scr_words; ++i) {
        scr32[i] = 0u;
    }
    l1_fence_w(scr_base + (scr_words << 2) - 4u);

    if constexpr (reads != 0u) {
        const auto s_down = TensorAccessor(s_down_args, down_addr, 8u * down_tb);
        const auto s_inj = TensorAccessor(s_inj_args, inj_addr, 4u * down_tb);
        const auto s_scale = TensorAccessor(s_scale_args, scale_addr, 2048u);

        cb_reserve_back(CB_DOWN, STREAMS * RANK);
        const uint32_t l_dn = get_write_ptr(CB_DOWN);
        constexpr uint32_t dn_page = 8u * down_tb;
        for (uint32_t s = 0u; s < STREAMS; ++s) {
            noc_async_read(s_down.get_noc_addr(td * STREAMS + s), l_dn + s * dn_page, dn_page);
        }
        noc_async_read_barrier();
        cb_push_back(CB_DOWN, STREAMS * RANK);

        if constexpr (takes != 0u) {
            cb_reserve_back(CB_INJECT, STREAMS);
            noc_async_read(s_inj.get_noc_addr(td), get_write_ptr(CB_INJECT), 4u * down_tb);
            noc_async_read_barrier();
            cb_push_back(CB_INJECT, STREAMS);
        }

        cb_reserve_back(CB_SCALE, STREAMS);
        const uint32_t l_sc = get_write_ptr(CB_SCALE);
        for (uint32_t s = 0u; s < STREAMS; ++s) {
            read_bf16_32_to_8_w(s_scale.get_noc_addr(s * PARTS + td), l_sc + (s << 9));
        }
        noc_async_read_barrier();
        cb_push_back(CB_SCALE, STREAMS);

        cb_reserve_back(CB_UP, STREAMS * RANK);
        const uint32_t l_up = get_write_ptr(CB_UP);
        const uint32_t bank_id = td >> 3;
        const uint32_t boff_base = (td & 7u) * 32u * up_tb;
        constexpr uint32_t up_chunk = 8u * up_tb;
        for (uint32_t ch = 0u; ch < 4u; ++ch) {
            noc_async_read(
                get_noc_addr_from_bank_id<true>(bank_id, up_addr + boff_base + ch * up_chunk),
                l_up + ch * up_chunk,
                up_chunk
            );
        }
        noc_async_read_barrier();
        cb_push_back(CB_UP, STREAMS * RANK);
    }

    if constexpr (stores != 0u) {
        const auto s_st_out = TensorAccessor(s_st_args, st_out_addr, 2048u);
        if constexpr (reads != 0u) {
            cb_wait_front(CB_FRESH, 1u);
        } else {
            cb_wait_front(CB_NEW, STREAMS);
        }
        invalidate_l1_cache();
        const uint32_t l_new = get_read_ptr(CB_NEW);
        for (uint32_t s = 0u; s < STREAMS; ++s) {
            const uint32_t dst_32 = scr_base + (s << 11);
            expand_bf16_8_to_32_prezero(l_new + (s << 9), dst_32);
            noc_async_write(dst_32, s_st_out.get_noc_addr(s * PARTS + td), 2048u);
        }
        noc_async_write_barrier();
        if constexpr (reads != 0u) {
            cb_pop_front(CB_FRESH, 1u);
            cb_reserve_back(CB_SAVED, 1u);
            cb_push_back(CB_SAVED, 1u);
        } else {
            cb_pop_front(CB_NEW, STREAMS);
        }
    }

    if constexpr (reads != 0u) {
        const auto s_x_out = TensorAccessor(s_x_args, x_out_addr, 2048u);
        const auto s_tap_out = TensorAccessor(s_tap_args, tap_out_addr, 2048u);
        cb_wait_front(CB_X, 1u);
        invalidate_l1_cache();
        expand_bf16_8_to_32_prezero(get_read_ptr(CB_X), scr_base);
        noc_async_write(scr_base, s_x_out.get_noc_addr(td), 2048u);
        if constexpr (has_tap != 0u) {
            noc_async_write(scr_base, s_tap_out.get_noc_addr(tap_tile_off + td), 2048u);
        }
        noc_async_write_barrier();
        cb_pop_front(CB_X, 1u);
    }
}
