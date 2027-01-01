#include <cstdint>
#include "api/dataflow/dataflow_api.h"

namespace {

FORCE_INLINE void l1_fence_dam_w(uint32_t addr) {
    const uint32_t v = *reinterpret_cast<const volatile uint32_t*>(addr);
    asm volatile("addi zero, %0, 0" :: "r"(v) : "memory");
}

FORCE_INLINE void zero_u32_dam_w(uint32_t base, uint32_t n_words) {
    uint32_t* p = reinterpret_cast<uint32_t*>(base);
    for (uint32_t i = 0u; i < n_words; ++i) {
        p[i] = 0u;
    }
    l1_fence_dam_w(base + (n_words << 2) - 4u);
}

template <uint32_t STEP_K>
FORCE_INLINE void expand_grp_to_32_prezero_dam(uint32_t src_tile, uint32_t dst_2048) {
    constexpr uint32_t N_U32 = STEP_K << 3;
    constexpr uint32_t FACE1_U32 = (STEP_K == 4u) ? 128u : 64u;
    const uint32_t* s = reinterpret_cast<const uint32_t*>(src_tile);
    uint32_t* d = reinterpret_cast<uint32_t*>(dst_2048);
    for (uint32_t i = 0u; i < N_U32; ++i) {
        d[i] = s[i];
        d[128u + i] = s[FACE1_U32 + i];
    }
    l1_fence_dam_w(dst_2048 + ((128u + N_U32) << 2) - 4u);
}

}

void kernel_main() {
    constexpr uint32_t has_norm_rope = get_compile_time_arg_val(0);
    constexpr uint32_t step_k = get_compile_time_arg_val(1);
    static_assert(step_k == 2u || step_k == 4u);
    constexpr uint32_t tile_shift = (step_k == 4u) ? 10u : 9u;
    constexpr uint32_t face1_bytes = 1u << (tile_shift - 1u);
    constexpr uint32_t row_grp_bytes = step_k << 5;
    constexpr uint32_t qi_shift = (step_k == 4u) ? 7u : 6u;
    constexpr auto s_out_args = TensorAccessorArgs<2u>();

    uint32_t out_addr = get_arg_val<uint32_t>(0);
    uint32_t seq_slot = get_arg_val<uint32_t>(1);
    uint32_t kh = get_arg_val<uint32_t>(2);
    uint32_t q_grp = get_arg_val<uint32_t>(3);
    uint32_t sync_l1_addr = get_arg_val<uint32_t>(4);

    const auto s_out = TensorAccessor(s_out_args, out_addr, 2048u);

    volatile uint32_t* sp = reinterpret_cast<volatile uint32_t*>(sync_l1_addr);
    uint32_t v;
    do {
        invalidate_l1_cache();
        asm volatile("fence" ::: "memory");
        v = sp[0];
    } while (v == 0u);
    asm volatile("fence" ::: "memory");
    invalidate_l1_cache();
    uint32_t active = sp[2];
    asm volatile("fence rw, rw" ::: "memory");
    sp[64] = 1u;
    l1_fence_dam_w(sync_l1_addr + 256u);

    constexpr tt::CBIndex cb_kblk_32 = tt::CBIndex::c_8;
    constexpr tt::CBIndex cb_scr = tt::CBIndex::c_15;
    constexpr tt::CBIndex cb_out = tt::CBIndex::c_16;
    constexpr tt::CBIndex cb_kblk_8 = tt::CBIndex::c_18;

    const uint32_t grp_f0_off = (step_k == 4u)
        ? (((seq_slot >> 2) << 10) + ((seq_slot & 3u) << 7))
        : (seq_slot << 6);
    const uint32_t grp_f1_off = grp_f0_off + 512u;
    const uint32_t q_head_base = (kh << 3) + (q_grp << 2);

    if (active == 0u) {
        const uint32_t z_base = get_write_ptr(cb_scr);
        zero_u32_dam_w(z_base, row_grp_bytes >> 2);
        for (uint32_t qi = 0u; qi < 4u; ++qi) {
            uint32_t out_base = (q_head_base + qi) << 2;
            for (uint32_t d = 0u; d < 4u; ++d) {
                uint64_t out_noc = s_out.get_noc_addr(out_base + d);
                noc_async_write_one_packet(z_base, out_noc + grp_f0_off, row_grp_bytes);
                noc_async_write_one_packet(z_base, out_noc + grp_f1_off, row_grp_bytes);
            }
        }
        noc_async_write_barrier();
        return;
    }

    if constexpr (has_norm_rope != 0u) {
        cb_reserve_back(cb_kblk_32, 4u);
        uint32_t l_k32 = get_write_ptr(cb_kblk_32);
        zero_u32_dam_w(l_k32, 2048u);
        cb_wait_front(cb_kblk_8, 4u);
        invalidate_l1_cache();
        uint32_t l_k8 = get_read_ptr(cb_kblk_8);
        for (uint32_t d = 0u; d < 4u; ++d) {
            expand_grp_to_32_prezero_dam<step_k>(l_k8 + (d << tile_shift), l_k32 + (d << 11));
        }
        cb_pop_front(cb_kblk_8, 4u);
        cb_push_back(cb_kblk_32, 4u);
    }

    cb_wait_front(cb_out, 4u);
    uint32_t l_out = get_read_ptr(cb_out);
    for (uint32_t qi = 0u; qi < 4u; ++qi) {
        uint32_t out_base = (q_head_base + qi) << 2;
        uint32_t qi_off = qi << qi_shift;
        for (uint32_t d = 0u; d < 4u; ++d) {
            uint64_t out_noc = s_out.get_noc_addr(out_base + d);
            noc_async_write_one_packet(l_out + (d << tile_shift) + qi_off, out_noc + grp_f0_off, row_grp_bytes);
            noc_async_write_one_packet(l_out + (d << tile_shift) + face1_bytes + qi_off, out_noc + grp_f1_off, row_grp_bytes);
        }
    }
    noc_async_write_barrier();
    cb_pop_front(cb_out, 4u);
}
