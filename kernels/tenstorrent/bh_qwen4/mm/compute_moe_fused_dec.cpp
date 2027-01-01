#include <cstdint>
#include "api/compute/compute_kernel_api.h"
#include "api/compute/tile_move_copy.h"
#include "api/compute/matmul.h"
#include "api/compute/eltwise_binary.h"
#include "api/compute/bcast.h"
#include "api/compute/silu_glu.h"
#include "api/compute/compute_kernel_hw_startup.h"

void kernel_main() {
    uint32_t sub_idx = get_arg_val<uint32_t>(0);
    uint32_t sync_l1_addr = get_arg_val<uint32_t>(1);
    constexpr uint32_t is_sh_col = get_compile_time_arg_val(0);
    constexpr uint32_t sh_dn_sub4 = get_compile_time_arg_val(1);
    constexpr uint32_t n_sub_moe = get_compile_time_arg_val(2);
    constexpr uint32_t moe_16u = get_compile_time_arg_val(3);

    constexpr tt::CBIndex cb_x = tt::CBIndex::c_0;
    constexpr tt::CBIndex cb_w = tt::CBIndex::c_1;
    constexpr tt::CBIndex cb_wt = tt::CBIndex::c_3;
    constexpr tt::CBIndex cb_act_all = tt::CBIndex::c_4;
    constexpr tt::CBIndex cb_red_in = tt::CBIndex::c_5;
    constexpr tt::CBIndex cb_act_loc = tt::CBIndex::c_16;
    constexpr tt::CBIndex cb_out = tt::CBIndex::c_17;
    constexpr tt::CBIndex cb_dn_tmp = tt::CBIndex::c_24;
    constexpr tt::CBIndex cb_dn_w = tt::CBIndex::c_25;
    constexpr tt::CBIndex cb_acc_a = tt::CBIndex::c_26;
    constexpr tt::CBIndex cb_acc_b = tt::CBIndex::c_27;

    if constexpr (is_sh_col == 1u) {
        compute_kernel_hw_startup<SrcOrder::Reverse>(cb_x, cb_w, cb_act_loc);
        cb_wait_front(cb_x, 64u);

        matmul_block_init(cb_x, cb_w, false, 4u, 1u, 64u);
        silu_glu_tile_init();
        tile_regs_acquire();
        for (uint32_t ck = 0u; ck < 4u; ++ck) {
            cb_wait_front(cb_w, (ck + 1u) * 64u);
            uint32_t k0 = ck << 4;
            for (uint32_t ki = 0u; ki < 16u; ++ki) {
                uint32_t k = k0 + ki;
                matmul_block(cb_x, cb_w, k, k * 4u, 0u, false, 4u, 1u, 64u);
            }
        }
        silu_glu_tile(0u, 2u, 4u);
        silu_glu_tile(1u, 3u, 5u);
        tile_regs_commit();
        tile_regs_wait();
        cb_reserve_back(cb_act_loc, 2u);
        pack_tile(4u, cb_act_loc);
        pack_tile(5u, cb_act_loc);
        cb_push_back(cb_act_loc, 2u);
        tile_regs_release();
        cb_pop_front(cb_w, 256u);
        cb_pop_front(cb_x, 64u);

        cb_wait_front(cb_act_all, 16u);
        if constexpr (sh_dn_sub4 != 0u) {
            matmul_block_init(cb_act_all, cb_w, false, 4u, 1u, 16u);
            tile_regs_acquire();
            cb_wait_front(cb_w, 64u);
            for (uint32_t ki = 0u; ki < 16u; ++ki) {
                matmul_block(cb_act_all, cb_w, ki, ki * 4u, 0u, false, 4u, 1u, 16u);
            }
            cb_wait_front(cb_w, 128u);
            for (uint32_t ki = 0u; ki < 16u; ++ki) {
                matmul_block(cb_act_all, cb_w, ki, 64u + ki * 4u, 4u, false, 4u, 1u, 16u);
            }
        } else {
            matmul_block_init(cb_act_all, cb_w, false, 8u, 1u, 16u);
            tile_regs_acquire();
            for (uint32_t ck = 0u; ck < 2u; ++ck) {
                cb_wait_front(cb_w, (ck + 1u) * 64u);
                uint32_t k0 = ck << 3;
                for (uint32_t ki = 0u; ki < 8u; ++ki) {
                    uint32_t k = k0 + ki;
                    matmul_block(cb_act_all, cb_w, k, k * 8u, 0u, false, 8u, 1u, 16u);
                }
            }
        }
        tile_regs_commit();
        tile_regs_wait();
        cb_reserve_back(cb_out, 8u);
        for (uint32_t wi = 0u; wi < 8u; ++wi) {
            pack_tile(wi, cb_out);
        }
        cb_push_back(cb_out, 8u);
        tile_regs_release();
        cb_pop_front(cb_act_all, 16u);
        cb_pop_front(cb_w, 128u);
        return;
    }

    volatile uint32_t* sp = reinterpret_cast<volatile uint32_t*>(sync_l1_addr);
    uint32_t v;
    do {
        asm volatile("fence" ::: "memory");
        v = sp[0];
    } while (v == 0u);
    asm volatile("fence" ::: "memory");
    uint32_t my_n_groups = v - 1u;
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

    compute_kernel_hw_startup<SrcOrder::Reverse>(cb_x, cb_w, cb_act_loc);
    cb_wait_front(cb_x, 64u);

    tt::CBIndex cur_acc = cb_acc_a;
    tt::CBIndex nxt_acc = cb_acc_b;
    bool is_top_sender = (n_sub_moe == 2u)
        ? (sub_idx >= 1u)
        : ((n_sub_moe == 4u)
            ? (sub_idx >= 2u)
            : ((sub_idx >= 8u) || (sub_idx >= 4u && (sub_idx + 8u >= n_sub_moe))));

    if (my_n_groups == 0u) {
        tt::CBIndex z_dst = is_top_sender ? cb_out : cur_acc;
        reconfig_data_format<SrcOrder::Regular>(cb_x, cb_x);
        sub_init(cb_x, cb_x);
        tile_regs_acquire();
        for (uint32_t wi = 0u; wi < 8u; ++wi) {
            sub_tiles(cb_x, cb_x, 0u, 0u, wi);
        }
        tile_regs_commit();
        tile_regs_wait();
        cb_reserve_back(z_dst, 8u);
        for (uint32_t wi = 0u; wi < 8u; ++wi) {
            pack_tile(wi, z_dst);
        }
        cb_push_back(z_dst, 8u);
        tile_regs_release();
    } else {
        for (uint32_t g = 0u; g < my_n_groups; ++g) {
            bool is_last_g = (g + 1u == my_n_groups);
            if (g > 0u) {
                reconfig_data_format<SrcOrder::Reverse>(cb_x, cb_w);
            }
            if constexpr (moe_16u != 0u) {
                matmul_block_init(cb_x, cb_w, false, 2u, 1u, 64u);
                silu_glu_tile_init();
                tile_regs_acquire();
                cb_wait_front(cb_w, 128u);
                for (uint32_t k = 0u; k < 64u; ++k) {
                    matmul_block(cb_x, cb_w, k, k << 1, 0u, false, 2u, 1u, 64u);
                }
                cb_wait_front(cb_w, 256u);
                for (uint32_t k = 0u; k < 64u; ++k) {
                    matmul_block(cb_x, cb_w, k, 128u + (k << 1), 2u, false, 2u, 1u, 64u);
                }
                silu_glu_tile(0u, 1u, 4u);
                silu_glu_tile(2u, 3u, 5u);
            } else {
                matmul_block_init(cb_x, cb_w, false, 4u, 1u, 64u);
                silu_glu_tile_init();
                tile_regs_acquire();
                for (uint32_t ck = 0u; ck < 4u; ++ck) {
                    cb_wait_front(cb_w, (ck + 1u) * 64u);
                    uint32_t k0 = ck << 4;
                    for (uint32_t ki = 0u; ki < 16u; ++ki) {
                        uint32_t k = k0 + ki;
                        matmul_block(cb_x, cb_w, k, k * 4u, 0u, false, 4u, 1u, 64u);
                    }
                }
                silu_glu_tile(0u, 2u, 4u);
                silu_glu_tile(1u, 3u, 5u);
            }
            tile_regs_commit();
            tile_regs_wait();
            cb_reserve_back(cb_act_loc, 2u);
            pack_tile(4u, cb_act_loc);
            pack_tile(5u, cb_act_loc);
            cb_push_back(cb_act_loc, 2u);
            tile_regs_release();
            cb_pop_front(cb_w, 256u);

            matmul_block_init(cb_act_all, cb_w, false, 8u, 1u, 16u);
            cb_wait_front(cb_act_all, 16u);
            tile_regs_acquire();
            for (uint32_t ck = 0u; ck < 2u; ++ck) {
                cb_wait_front(cb_w, (ck + 1u) * 64u);
                uint32_t k0 = ck << 3;
                for (uint32_t ki = 0u; ki < 8u; ++ki) {
                    uint32_t k = k0 + ki;
                    matmul_block(cb_act_all, cb_w, k, k * 8u, 0u, false, 8u, 1u, 16u);
                }
            }
            tile_regs_commit();
            tile_regs_wait();
            cb_reserve_back(cb_dn_tmp, 8u);
            for (uint32_t wi = 0u; wi < 8u; ++wi) {
                pack_tile(wi, cb_dn_tmp);
            }
            cb_push_back(cb_dn_tmp, 8u);
            tile_regs_release();
            cb_pop_front(cb_act_all, 16u);
            cb_pop_front(cb_w, 128u);

            cb_wait_front(cb_dn_tmp, 8u);
            cb_wait_front(cb_wt, 1u);
            reconfig_data_format<SrcOrder::Regular>(cb_dn_tmp, cb_wt);
            mul_bcast_cols_init(cb_dn_tmp, cb_wt);
            tile_regs_acquire();
            for (uint32_t wi = 0u; wi < 8u; ++wi) {
                mul_tiles_bcast_cols(cb_dn_tmp, cb_wt, wi, 0u, wi);
            }
            tile_regs_commit();
            tile_regs_wait();
            tt::CBIndex w_dst = (g == 0u) ? ((is_top_sender && is_last_g) ? cb_out : cur_acc) : cb_dn_w;
            cb_reserve_back(w_dst, 8u);
            for (uint32_t wi = 0u; wi < 8u; ++wi) {
                pack_tile(wi, w_dst);
            }
            cb_push_back(w_dst, 8u);
            tile_regs_release();
            cb_pop_front(cb_dn_tmp, 8u);
            cb_pop_front(cb_wt, 1u);

            if (g > 0u) {
                cb_wait_front(cur_acc, 8u);
                cb_wait_front(cb_dn_w, 8u);
                add_init(cur_acc, cb_dn_w);
                tile_regs_acquire();
                for (uint32_t wi = 0u; wi < 8u; ++wi) {
                    add_tiles(cur_acc, cb_dn_w, wi, wi, wi);
                }
                tile_regs_commit();
                tile_regs_wait();
                tt::CBIndex a_dst = (is_top_sender && is_last_g) ? cb_out : nxt_acc;
                cb_reserve_back(a_dst, 8u);
                for (uint32_t wi = 0u; wi < 8u; ++wi) {
                    pack_tile(wi, a_dst);
                }
                cb_push_back(a_dst, 8u);
                tile_regs_release();
                cb_pop_front(cur_acc, 8u);
                cb_pop_front(cb_dn_w, 8u);
                if (!is_top_sender || !is_last_g) {
                    tt::CBIndex tmp = cur_acc;
                    cur_acc = nxt_acc;
                    nxt_acc = tmp;
                }
            }
        }
    }

    if constexpr (is_sh_col == 2u) {
        reconfig_data_format<SrcOrder::Reverse>(cb_x, cb_w);
        matmul_block_init(cb_x, cb_w, false, 4u, 1u, 64u);
        silu_glu_tile_init();
        tile_regs_acquire();
        for (uint32_t ck = 0u; ck < 4u; ++ck) {
            cb_wait_front(cb_w, (ck + 1u) * 64u);
            uint32_t k0 = ck << 4;
            for (uint32_t ki = 0u; ki < 16u; ++ki) {
                uint32_t k = k0 + ki;
                matmul_block(cb_x, cb_w, k, k * 4u, 0u, false, 4u, 1u, 64u);
            }
        }
        silu_glu_tile(0u, 2u, 4u);
        silu_glu_tile(1u, 3u, 5u);
        tile_regs_commit();
        tile_regs_wait();
        cb_reserve_back(cb_act_loc, 2u);
        pack_tile(4u, cb_act_loc);
        pack_tile(5u, cb_act_loc);
        cb_push_back(cb_act_loc, 2u);
        tile_regs_release();
        cb_pop_front(cb_w, 256u);
        cb_pop_front(cb_x, 64u);

        cb_wait_front(cb_act_all, 16u);
        if constexpr (sh_dn_sub4 != 0u) {
            matmul_block_init(cb_act_all, cb_w, false, 4u, 1u, 16u);
            tile_regs_acquire();
            cb_wait_front(cb_w, 64u);
            for (uint32_t ki = 0u; ki < 16u; ++ki) {
                matmul_block(cb_act_all, cb_w, ki, ki * 4u, 0u, false, 4u, 1u, 16u);
            }
            cb_wait_front(cb_w, 128u);
            for (uint32_t ki = 0u; ki < 16u; ++ki) {
                matmul_block(cb_act_all, cb_w, ki, 64u + ki * 4u, 4u, false, 4u, 1u, 16u);
            }
        } else {
            matmul_block_init(cb_act_all, cb_w, false, 8u, 1u, 16u);
            tile_regs_acquire();
            for (uint32_t ck = 0u; ck < 2u; ++ck) {
                cb_wait_front(cb_w, (ck + 1u) * 64u);
                uint32_t k0 = ck << 3;
                for (uint32_t ki = 0u; ki < 8u; ++ki) {
                    uint32_t k = k0 + ki;
                    matmul_block(cb_act_all, cb_w, k, k * 8u, 0u, false, 8u, 1u, 16u);
                }
            }
        }
        tile_regs_commit();
        tile_regs_wait();
        cb_reserve_back(cb_out, 8u);
        for (uint32_t wi = 0u; wi < 8u; ++wi) {
            pack_tile(wi, cb_out);
        }
        cb_push_back(cb_out, 8u);
        tile_regs_release();
        cb_pop_front(cb_act_all, 16u);
        cb_pop_front(cb_w, 128u);
        return;
    }

    cb_pop_front(cb_x, 64u);
    if (is_top_sender) {
        return;
    }

    if constexpr (n_sub_moe > 8u) {
        if (sub_idx + 8u < n_sub_moe) {
            bool done_after_hi = (sub_idx >= 4u);
            tt::CBIndex hi_dst = done_after_hi ? cb_out : nxt_acc;
            cb_wait_front(cur_acc, 8u);
            cb_wait_front(cb_red_in, 8u);
            add_init(cur_acc, cb_red_in);
            tile_regs_acquire();
            for (uint32_t wi = 0u; wi < 8u; ++wi) {
                add_tiles(cur_acc, cb_red_in, wi, wi, wi);
            }
            tile_regs_commit();
            tile_regs_wait();
            cb_reserve_back(hi_dst, 8u);
            for (uint32_t wi = 0u; wi < 8u; ++wi) {
                pack_tile(wi, hi_dst);
            }
            cb_push_back(hi_dst, 8u);
            tile_regs_release();
            cb_pop_front(cur_acc, 8u);
            cb_pop_front(cb_red_in, 8u);
            if (done_after_hi) {
                return;
            }
            tt::CBIndex tmp = cur_acc;
            cur_acc = nxt_acc;
            nxt_acc = tmp;
        }
    }

    constexpr uint32_t init_stride = (n_sub_moe == 2u) ? 1u : ((n_sub_moe == 4u) ? 2u : 4u);
    for (uint32_t stride = init_stride; stride >= 1u; stride >>= 1) {
        if (sub_idx < stride) {
            bool is_final_for_me = (stride == 1u) || (sub_idx >= (stride >> 1));
            cb_wait_front(cur_acc, 8u);
            cb_wait_front(cb_red_in, 8u);
            add_init(cur_acc, cb_red_in);
            tile_regs_acquire();
            for (uint32_t wi = 0u; wi < 8u; ++wi) {
                add_tiles(cur_acc, cb_red_in, wi, wi, wi);
            }
            tile_regs_commit();
            tile_regs_wait();
            tt::CBIndex r_dst = is_final_for_me ? cb_out : nxt_acc;
            cb_reserve_back(r_dst, 8u);
            for (uint32_t wi = 0u; wi < 8u; ++wi) {
                pack_tile(wi, r_dst);
            }
            cb_push_back(r_dst, 8u);
            tile_regs_release();
            cb_pop_front(cur_acc, 8u);
            cb_pop_front(cb_red_in, 8u);
            if (is_final_for_me) {
                return;
            }
            tt::CBIndex tmp = cur_acc;
            cur_acc = nxt_acc;
            nxt_acc = tmp;
        }
    }
}
