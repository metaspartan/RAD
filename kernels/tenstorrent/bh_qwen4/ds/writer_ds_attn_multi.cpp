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

FORCE_INLINE void expand_pair_8_to_32_prezero_dam(uint32_t src_512, uint32_t dst_2048) {
    const uint32_t* s = reinterpret_cast<const uint32_t*>(src_512);
    uint32_t* d = reinterpret_cast<uint32_t*>(dst_2048);
    for (uint32_t i = 0u; i < 16u; ++i) {
        d[i] = s[i];
        d[128u + i] = s[64u + i];
    }
    l1_fence_dam_w(dst_2048 + 572u);
}

}

void kernel_main() {
    constexpr uint32_t has_norm_rope = get_compile_time_arg_val(0);
    constexpr auto s_out_args = TensorAccessorArgs<1u>();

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

    const uint32_t pair_byte_off = seq_slot << 6;
    const uint32_t q_head_base = (kh << 3) + (q_grp << 2);

    if (active == 0u) {
        const uint32_t z_base = get_write_ptr(cb_scr);
        zero_u32_dam_w(z_base, 16u);
        for (uint32_t qi = 0u; qi < 4u; ++qi) {
            uint32_t out_base = (q_head_base + qi) << 2;
            for (uint32_t d = 0u; d < 4u; ++d) {
                uint64_t out_noc = s_out.get_noc_addr(out_base + d);
                noc_async_write_one_packet(z_base, out_noc + pair_byte_off, 64u);
                noc_async_write_one_packet(z_base, out_noc + 512u + pair_byte_off, 64u);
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
            expand_pair_8_to_32_prezero_dam(l_k8 + (d << 9), l_k32 + (d << 11));
        }
        cb_pop_front(cb_kblk_8, 4u);
        cb_push_back(cb_kblk_32, 4u);
    }

    cb_wait_front(cb_out, 4u);
    uint32_t l_out = get_read_ptr(cb_out);
    for (uint32_t qi = 0u; qi < 4u; ++qi) {
        uint32_t out_base = (q_head_base + qi) << 2;
        uint32_t qi_off = qi << 6;
        for (uint32_t d = 0u; d < 4u; ++d) {
            uint64_t out_noc = s_out.get_noc_addr(out_base + d);
            noc_async_write_one_packet(l_out + (d << 9) + qi_off, out_noc + pair_byte_off, 64u);
            noc_async_write_one_packet(l_out + (d << 9) + 256u + qi_off, out_noc + 512u + pair_byte_off, 64u);
        }
    }
    noc_async_write_barrier();
    cb_pop_front(cb_out, 4u);
}
