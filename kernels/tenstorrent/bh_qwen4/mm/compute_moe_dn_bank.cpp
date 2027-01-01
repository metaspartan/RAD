#include <cstdint>
#include "api/compute/compute_kernel_api.h"
#include "api/compute/tile_move_copy.h"
#include "api/compute/matmul.h"
#include "api/compute/bcast.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "../bh_replay_mm.hpp"

void kernel_main() {
    uint32_t kt = get_arg_val<uint32_t>(0);
    uint32_t block_k = get_arg_val<uint32_t>(1);
    uint32_t sync_l1_addr = get_arg_val<uint32_t>(2);
    (void)block_k;
    constexpr uint32_t preweight = get_compile_time_arg_val(0);

    volatile uint32_t* sp = reinterpret_cast<volatile uint32_t*>(sync_l1_addr);
    uint32_t v;
    do {
        asm volatile("fence" ::: "memory");
        v = sp[0];
    } while (v == 0u);
    asm volatile("fence" ::: "memory");
    uint32_t my_n_groups = v - 1u;
    uint32_t grp_cnts[192];
    uint32_t lim = (my_n_groups <= 192u) ? my_n_groups : 192u;
    for (uint32_t g = 0u; g < lim; ++g) {
        grp_cnts[g] = sp[64u + g];
    }
#if defined(TRISC_UNPACK)
    sp[16] = 1u;
    { const uint32_t f = sp[16]; asm volatile("addi zero, %0, 0" :: "r"(f) : "memory"); }
#elif defined(TRISC_MATH)
    sp[32] = 1u;
    { const uint32_t f = sp[32]; asm volatile("addi zero, %0, 0" :: "r"(f) : "memory"); }
#elif defined(TRISC_PACK)
    sp[48] = 1u;
    { const uint32_t f = sp[48]; asm volatile("addi zero, %0, 0" :: "r"(f) : "memory"); }
#endif

    if (my_n_groups == 0u || kt == 0u) {
        return;
    }

    constexpr tt::CBIndex cb_in0 = tt::CBIndex::c_0;
    constexpr tt::CBIndex cb_in1 = tt::CBIndex::c_1;
    constexpr tt::CBIndex cb_wt = tt::CBIndex::c_3;
    constexpr tt::CBIndex cb_out = tt::CBIndex::c_16;
    constexpr tt::CBIndex cb_tmp = tt::CBIndex::c_24;
    constexpr tt::CBIndex cb_mm = (preweight != 0u) ? cb_tmp : cb_out;

    const uint32_t full_b_tiles = kt * 8u;
    compute_kernel_hw_startup<SrcOrder::Reverse>(cb_in0, cb_in1, cb_mm);
    if constexpr (preweight == 0u) {
        bh_replay_mm_init<false>(cb_in0, cb_in1, 8u, kt);
        UNPACK((bh_rflow::init(cb_in0, cb_in1, 8u, kt)));
        for (uint32_t g = 0u; g < lim; ++g) {
            uint32_t bc = grp_cnts[g];
            cb_wait_front(cb_in1, full_b_tiles);
            for (uint32_t m = 0u; m < bc; ++m) {
                cb_wait_front(cb_in0, kt);
                tile_regs_acquire();
                UNPACK((bh_rflow::row(cb_in0, cb_in1, 0u, 0u)));
                bh_replay_mm_math(0u, 8u, kt);
                tile_regs_commit();
                tile_regs_wait();
                cb_reserve_back(cb_out, 8u);
                for (uint32_t wi = 0u; wi < 8u; ++wi) {
                    pack_tile(wi, cb_out);
                }
                cb_push_back(cb_out, 8u);
                tile_regs_release();
                cb_pop_front(cb_in0, kt);
            }
            cb_pop_front(cb_in1, full_b_tiles);
        }
        UNPACK((bh_rflow::reset()));
        return;
    }
    matmul_block_init(cb_in0, cb_in1, false, 8u, 1u, kt);

    for (uint32_t g = 0u; g < lim; ++g) {
        uint32_t bc = grp_cnts[g];
        cb_wait_front(cb_in1, full_b_tiles);
        for (uint32_t m = 0u; m < bc; ++m) {
            cb_wait_front(cb_in0, kt);
            tile_regs_acquire();
            for (uint32_t ki = 0u; ki < kt; ++ki) {
                matmul_block(cb_in0, cb_in1, ki, ki * 8u, 0u, false, 8u, 1u, kt);
            }
            tile_regs_commit();
            tile_regs_wait();
            cb_reserve_back(cb_mm, 8u);
            for (uint32_t wi = 0u; wi < 8u; ++wi) {
                pack_tile(wi, cb_mm);
            }
            cb_push_back(cb_mm, 8u);
            tile_regs_release();
            cb_pop_front(cb_in0, kt);

            if constexpr (preweight != 0u) {
                cb_wait_front(cb_tmp, 8u);
                cb_wait_front(cb_wt, 1u);
                reconfig_data_format<SrcOrder::Regular>(cb_tmp, cb_wt);
                mul_bcast_cols_init(cb_tmp, cb_wt);
                tile_regs_acquire();
                for (uint32_t wi = 0u; wi < 8u; ++wi) {
                    mul_tiles_bcast_cols(cb_tmp, cb_wt, wi, 0u, wi);
                }
                tile_regs_commit();
                tile_regs_wait();
                cb_reserve_back(cb_out, 8u);
                for (uint32_t wi = 0u; wi < 8u; ++wi) {
                    pack_tile(wi, cb_out);
                }
                cb_push_back(cb_out, 8u);
                tile_regs_release();
                cb_pop_front(cb_tmp, 8u);
                cb_pop_front(cb_wt, 1u);
                if (m + 1u < bc || g + 1u < lim) {
                    reconfig_data_format<SrcOrder::Reverse>(cb_in0, cb_in1);
                    matmul_block_init(cb_in0, cb_in1, false, 8u, 1u, kt);
                }
            }
        }
        cb_pop_front(cb_in1, full_b_tiles);
    }
}
