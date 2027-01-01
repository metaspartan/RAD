#include <cstdint>
#include "api/dataflow/dataflow_api.h"

namespace {

FORCE_INLINE void l1_fence_dsa_w(uint32_t addr) {
    const uint32_t v = *reinterpret_cast<const volatile uint32_t*>(addr);
    asm volatile("addi zero, %0, 0" :: "r"(v) : "memory");
}

FORCE_INLINE void zero_scratch_4_dsa(uint32_t base) {
    uint32_t* p = reinterpret_cast<uint32_t*>(base);
    for (uint32_t i = 0u; i < 2048u; ++i) {
        p[i] = 0u;
    }
    l1_fence_dsa_w(base + 8188u);
}

FORCE_INLINE void expand_bf16_8_to_32_prezero_dsa(uint32_t src_512, uint32_t dst_2048, uint32_t valid_rows) {
    const uint32_t* s = reinterpret_cast<const uint32_t*>(src_512);
    uint32_t* d = reinterpret_cast<uint32_t*>(dst_2048);
    uint32_t n_words = valid_rows << 3;
    for (uint32_t i = 0u; i < n_words; ++i) {
        d[i] = s[i];
        d[128u + i] = s[64u + i];
    }
    for (uint32_t i = n_words; i < 64u; ++i) {
        d[i] = 0u;
        d[128u + i] = 0u;
    }
    l1_fence_dsa_w(dst_2048 + 764u);
}

}

void kernel_main() {
    constexpr uint32_t has_norm_rope = get_compile_time_arg_val(0);
    constexpr auto s_out_args = TensorAccessorArgs<1u>();

    uint32_t out_addr = get_arg_val<uint32_t>(0);
    uint32_t h = get_arg_val<uint32_t>(1);
    uint32_t split_id = get_arg_val<uint32_t>(2);
    uint32_t sync_l1_addr = get_arg_val<uint32_t>(3);
    uint32_t sp0_x = get_arg_val<uint32_t>(4);
    uint32_t sp0_y = get_arg_val<uint32_t>(5);
    uint32_t red_sem_id = get_arg_val<uint32_t>(6);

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
    uint32_t active_splits = sp[2];
    uint32_t k_len = sp[3];
    asm volatile("fence rw, rw" ::: "memory");
    sp[64] = 1u;
    l1_fence_dsa_w(sync_l1_addr + 256u);

    if (split_id >= active_splits) {
        return;
    }

    constexpr tt::CBIndex cb_kblk_32 = tt::CBIndex::c_8;
    constexpr tt::CBIndex cb_red_in = tt::CBIndex::c_9;
    constexpr tt::CBIndex cb_scr = tt::CBIndex::c_15;
    constexpr tt::CBIndex cb_out = tt::CBIndex::c_16;
    constexpr tt::CBIndex cb_part_out = tt::CBIndex::c_17;
    constexpr tt::CBIndex cb_kblk_8 = tt::CBIndex::c_18;

    const uint32_t red_sem_addr = get_semaphore(red_sem_id);
    volatile tt_l1_ptr uint32_t* red_sem_ptr = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(red_sem_addr);

    if (split_id == 0u) {
        if constexpr (has_norm_rope != 0u) {
            cb_reserve_back(cb_kblk_32, 4u);
            uint32_t l_k32 = get_write_ptr(cb_kblk_32);
            zero_scratch_4_dsa(l_k32);
            cb_wait_front(cb_kblk_8, 4u);
            invalidate_l1_cache();
            uint32_t l_k8 = get_read_ptr(cb_kblk_8);
            for (uint32_t d = 0u; d < 4u; ++d) {
                expand_bf16_8_to_32_prezero_dsa(l_k8 + (d << 9), l_k32 + (d << 11), k_len);
            }
            cb_pop_front(cb_kblk_8, 4u);
            cb_push_back(cb_kblk_32, 4u);
        }

        if (active_splits > 1u) {
            uint32_t n_remote = active_splits - 1u;
            noc_semaphore_wait(red_sem_ptr, n_remote);
            noc_semaphore_set(red_sem_ptr, 0u);
            l1_fence_dsa_w(red_sem_addr);
            invalidate_l1_cache();
            cb_reserve_back(cb_red_in, 18u);
            cb_push_back(cb_red_in, 18u);
        }

        const uint32_t scr_base = get_write_ptr(cb_scr);
        zero_scratch_4_dsa(scr_base);
        cb_wait_front(cb_out, 4u);
        invalidate_l1_cache();
        uint32_t l_out = get_read_ptr(cb_out);
        uint32_t out_base = h << 2;
        for (uint32_t d = 0u; d < 4u; ++d) {
            expand_bf16_8_to_32_prezero_dsa(l_out + (d << 9), scr_base + (d << 11), k_len);
            noc_async_write_page(out_base + d, s_out, scr_base + (d << 11));
        }
        noc_async_write_barrier();
        cb_pop_front(cb_out, 4u);
    } else {
        cb_wait_front(cb_part_out, 6u);
        uint32_t l_part = get_read_ptr(cb_part_out);
        uint32_t dst_l1 = get_write_ptr(cb_red_in) + (split_id - 1u) * 3072u;
        noc_async_write_one_packet(l_part, get_noc_addr(sp0_x, sp0_y, dst_l1), 3072u);
        noc_async_write_barrier();
        noc_semaphore_inc(get_noc_addr(sp0_x, sp0_y, red_sem_addr), 1u);
        noc_async_atomic_barrier();
        cb_pop_front(cb_part_out, 6u);
    }
}
