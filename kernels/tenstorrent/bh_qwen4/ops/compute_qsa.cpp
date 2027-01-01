#include <cstdint>
#include "api/compute/compute_kernel_api.h"
#include "api/compute/tile_move_copy.h"
#include "api/compute/matmul.h"
#include "api/compute/eltwise_binary.h"
#include "api/compute/eltwise_binary_sfpu.h"
#include "api/compute/bcast.h"
#include "api/compute/reduce.h"
#include "api/compute/eltwise_unary/rsqrt.h"
#include "api/compute/eltwise_unary/relu.h"
#include "api/compute/eltwise_unary/binop_with_scalar.h"
#include "api/compute/pack.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/reconfig_data_format.h"
#include "internal/tt-1xx/cache.h"

#ifdef TRISC_MATH
sfpi_inline sfpi::vFloat qsa_sum_across8(sfpi::vFloat x) {
    sfpi::vFloat y = x;
#pragma GCC unroll 4
    for (uint32_t i = 0u; i < 4u; ++i) {
        y = sfpi::subvec_shflror1(y);
    }
    x += y;
    y = sfpi::subvec_shflror1(x);
    y = sfpi::subvec_shflror1(y);
    x += y;
    return x + sfpi::subvec_shflror1(x);
}

sfpi_inline sfpi::vFloat qsa_inverse_root(sfpi::vFloat x) {
    sfpi::vFloat y = sfpi::as<sfpi::vFloat>(sfpi::vInt(0x5f1110a0) - sfpi::as<sfpi::vInt>(sfpi::as<sfpi::vUInt>(x) >> 1));
    sfpi::vFloat c = x * y;
    c = c * -y;
    y = y * (2.2825186f + c * (2.2533049f + c));
    c = x * y;
    c = 1.0f - c * y;
    return y * (c * 0.5f) + y;
}

static inline void qsa_sfpu_prep() {
    ckernel::addr_mod_t{.srca = {.incr = 0}, .srcb = {.incr = 0}, .dest = {.incr = 0}}.set(ckernel::ADDR_MOD_3);
    ckernel::addr_mod_t{.srca = {.incr = 0}, .srcb = {.incr = 0}, .dest = {.incr = 0}}.set(ckernel::ADDR_MOD_7);
}

static inline void qsa_rope_pair_8x32() {
    qsa_sfpu_prep();
    _llk_math_eltwise_sfpu_start_(0);
    for (uint32_t g = 0u; g < 2u; ++g) {
        const uint32_t off[4] = {0u, 1u, 8u, 9u};
#pragma GCC unroll 4
        for (uint32_t k = 0u; k < 4u; ++k) {
            const uint32_t o = off[k];
            sfpi::vFloat a0 = sfpi::dst_reg[o];
            sfpi::vFloat b0 = sfpi::dst_reg[32u + o];
            sfpi::dst_reg[o] = a0 - b0;
            sfpi::vFloat c0 = sfpi::dst_reg[64u + o];
            sfpi::vFloat d0 = sfpi::dst_reg[96u + o];
            sfpi::dst_reg[64u + o] = c0 + d0;
        }
        sfpi::dst_reg += 2;
    }
    TTI_STALLWAIT(p_stall::STALL_MATH, p_stall::WAIT_SFPU);
    _llk_math_eltwise_sfpu_done_();
}

static inline void qsa_mean_rmsnorm_4x8x32() {
    qsa_sfpu_prep();
    _llk_math_eltwise_sfpu_start_(0);
    const uint32_t off[4] = {0u, 1u, 8u, 9u};
    for (uint32_t g = 0u; g < 2u; ++g) {
        sfpi::vFloat sum = 0.0f;
#pragma GCC unroll 4
        for (uint32_t d = 0u; d < 4u; ++d) {
            const uint32_t tb = d << 5;
            const uint32_t tb2 = (4u + d) << 5;
#pragma GCC unroll 4
            for (uint32_t k = 0u; k < 4u; ++k) {
                const uint32_t o = off[k];
                sfpi::vFloat v = (sfpi::vFloat(sfpi::dst_reg[tb + o]) + sfpi::vFloat(sfpi::dst_reg[tb2 + o])) * 0.25f;
                sfpi::dst_reg[tb + o] = v;
                sum += v * v;
            }
        }
        const sfpi::vFloat inv = qsa_inverse_root(qsa_sum_across8(sum) * 0.0078125f + 1e-6f);
#pragma GCC unroll 4
        for (uint32_t d = 0u; d < 4u; ++d) {
            const uint32_t tb = d << 5;
#pragma GCC unroll 4
            for (uint32_t k = 0u; k < 4u; ++k) {
                const uint32_t o = off[k];
                sfpi::dst_reg[tb + o] = sfpi::vFloat(sfpi::dst_reg[tb + o]) * inv;
            }
        }
        sfpi::dst_reg += 2;
    }
    TTI_STALLWAIT(p_stall::STALL_MATH, p_stall::WAIT_SFPU);
    _llk_math_eltwise_sfpu_done_();
}
#endif

static inline uint32_t qsa_read_meta_word(tt::CBIndex cb_meta) {
    uint32_t w = 0u;
    cb_wait_front(cb_meta, 1u);
    const uint32_t meta_addr = get_tile_address(cb_meta, 0u);
    UNPACK(({
        ckernel::invalidate_data_cache();
        w = *reinterpret_cast<const volatile uint32_t*>(meta_addr);
        mailbox_write(ckernel::ThreadId::MathThreadId, w);
        mailbox_write(ckernel::ThreadId::PackThreadId, w);
    }));
    MATH((w = mailbox_read(ckernel::ThreadId::UnpackThreadId)));
    PACK((w = mailbox_read(ckernel::ThreadId::UnpackThreadId)));
    cb_pop_front(cb_meta, 1u);
    return w;
}

static __attribute__((noinline)) void qsa_combine_rope(
    tt::CBIndex cb_cs_raw,
    tt::CBIndex cb_cs_out
) {
    cb_wait_front(cb_cs_raw, 4u);
    mul_init(cb_cs_raw, cb_cs_raw);
    tile_regs_acquire();
    mul_tiles(cb_cs_raw, cb_cs_raw, 0u, 2u, 0u);
    mul_tiles(cb_cs_raw, cb_cs_raw, 1u, 3u, 1u);
    mul_tiles(cb_cs_raw, cb_cs_raw, 1u, 2u, 2u);
    mul_tiles(cb_cs_raw, cb_cs_raw, 0u, 3u, 3u);
    sub_binary_tile_init();
    sub_binary_tile(0u, 1u, 0u);
    add_binary_tile_init();
    add_binary_tile(2u, 3u, 2u);
    tile_regs_commit();
    tile_regs_wait();
    cb_reserve_back(cb_cs_out, 2u);
    pack_tile(0u, cb_cs_out);
    pack_tile(2u, cb_cs_out);
    cb_push_back(cb_cs_out, 2u);
    tile_regs_release();
    cb_pop_front(cb_cs_raw, 4u);
}

static __attribute__((noinline)) void qsa_rmsnorm_rope_4(
    tt::CBIndex cb_x,
    tt::CBIndex cb_w,
    tt::CBIndex cb_cs_comb,
    tt::CBIndex cb_inv,
    tt::CBIndex cb_tmp,
    tt::CBIndex cb_acc,
    tt::CBIndex cb_norm,
    tt::CBIndex cb_out
) {
    cb_wait_front(cb_x, 4u);
    mul_init(cb_x, cb_x);
    tile_regs_acquire();
    for (uint32_t d = 0u; d < 4u; ++d) {
        mul_tiles(cb_x, cb_x, d, d, d);
    }
    add_binary_tile_init();
    add_binary_tile(0u, 2u, 0u);
    add_binary_tile(1u, 3u, 1u);
    add_binary_tile(0u, 1u, 0u);
    tile_regs_commit();
    tile_regs_wait();
    cb_reserve_back(cb_tmp, 1u);
    pack_tile(0u, cb_tmp);
    cb_push_back(cb_tmp, 1u);
    tile_regs_release();

    cb_wait_front(cb_tmp, 1u);
    reduce_init<PoolType::SUM, ReduceDim::REDUCE_ROW>(cb_tmp, cb_inv, cb_acc);
    tile_regs_acquire();
    reduce_tile<PoolType::SUM, ReduceDim::REDUCE_ROW>(cb_tmp, cb_inv, 0u, 0u, 0u);
    binop_with_scalar_tile_init();
    add_unary_tile(0u, 0x358637BDu);
    rsqrt_tile_init();
    rsqrt_tile(0u);
    tile_regs_commit();
    tile_regs_wait();
    cb_pop_front(cb_tmp, 1u);
    cb_reserve_back(cb_acc, 1u);
    pack_tile(0u, cb_acc);
    cb_push_back(cb_acc, 1u);
    tile_regs_release();
    reduce_uninit();

    cb_wait_front(cb_acc, 1u);
    mul_bcast_cols_init(cb_x, cb_acc);
    tile_regs_acquire();
    for (uint32_t d = 0u; d < 4u; ++d) {
        mul_tiles_bcast_cols(cb_x, cb_acc, d, 0u, d);
    }
    tile_regs_commit();
    tile_regs_wait();
    cb_pop_front(cb_x, 4u);
    cb_pop_front(cb_acc, 1u);
    cb_reserve_back(cb_norm, 4u);
    for (uint32_t d = 0u; d < 4u; ++d) {
        pack_tile(d, cb_norm);
    }
    cb_push_back(cb_norm, 4u);
    tile_regs_release();

    cb_wait_front(cb_norm, 4u);
    mul_init(cb_norm, cb_w);
    tile_regs_acquire();
    for (uint32_t d = 0u; d < 4u; ++d) {
        mul_tiles(cb_norm, cb_w, d, d, d);
    }
    tile_regs_commit();
    tile_regs_wait();
    cb_pop_front(cb_norm, 4u);
    cb_reserve_back(cb_norm, 4u);
    for (uint32_t d = 0u; d < 4u; ++d) {
        pack_tile(d, cb_norm);
    }
    cb_push_back(cb_norm, 4u);
    tile_regs_release();

    cb_wait_front(cb_norm, 4u);
    mul_init(cb_norm, cb_cs_comb);
    tile_regs_acquire();
    mul_tiles(cb_norm, cb_cs_comb, 0u, 0u, 0u);
    mul_tiles(cb_norm, cb_cs_comb, 1u, 1u, 1u);
    mul_tiles(cb_norm, cb_cs_comb, 0u, 1u, 2u);
    mul_tiles(cb_norm, cb_cs_comb, 1u, 0u, 3u);
    sub_binary_tile_init();
    sub_binary_tile(0u, 1u, 0u);
    add_binary_tile_init();
    add_binary_tile(2u, 3u, 2u);
    tile_regs_commit();
    tile_regs_wait();
    pack_reconfig_data_format(cb_out);
    cb_reserve_back(cb_out, 4u);
    pack_tile(0u, cb_out);
    pack_tile(2u, cb_out);
    tile_regs_release();

    copy_init(cb_norm);
    tile_regs_acquire();
    copy_tile(cb_norm, 2u, 0u);
    copy_tile(cb_norm, 3u, 1u);
    tile_regs_commit();
    tile_regs_wait();
    pack_tile(0u, cb_out);
    pack_tile(1u, cb_out);
    cb_push_back(cb_out, 4u);
    pack_reconfig_data_format(cb_norm);
    tile_regs_release();
    cb_pop_front(cb_norm, 4u);
}

void kernel_main() {
    constexpr uint32_t mode = get_compile_time_arg_val(0);

    if constexpr (mode == 0u || mode == 1u) {
        constexpr tt::CBIndex cb_x = tt::CBIndex::c_0;
        constexpr tt::CBIndex cb_w = tt::CBIndex::c_1;
        constexpr tt::CBIndex cb_cs = tt::CBIndex::c_2;
        constexpr tt::CBIndex cb_inv = tt::CBIndex::c_3;
        constexpr tt::CBIndex cb_pool = tt::CBIndex::c_8;
        constexpr tt::CBIndex cb_raw16 = tt::CBIndex::c_9;
        constexpr tt::CBIndex cb_out = tt::CBIndex::c_16;
        constexpr tt::CBIndex cb_cs_comb = tt::CBIndex::c_24;
        constexpr tt::CBIndex cb_tmp = tt::CBIndex::c_25;
        constexpr tt::CBIndex cb_acc = tt::CBIndex::c_26;
        constexpr tt::CBIndex cb_norm = tt::CBIndex::c_27;

        uint32_t n_iters = 0u;
        if constexpr (mode == 0u) {
            n_iters = get_arg_val<uint32_t>(0);
        } else {
            uint32_t sync_l1_addr = get_arg_val<uint32_t>(0);
            volatile uint32_t* sp = reinterpret_cast<volatile uint32_t*>(sync_l1_addr);
            uint32_t v;
            do {
                ckernel::invalidate_data_cache();
                asm volatile("fence" ::: "memory");
                v = sp[0];
            } while (v == 0u);
            asm volatile("fence" ::: "memory");
            n_iters = v - 1u;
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
        }
        if (n_iters == 0u) {
            return;
        }

        compute_kernel_hw_startup<SrcOrder::Reverse>(cb_x, cb_w, cb_norm);
        cb_wait_front(cb_inv, 1u);
        if constexpr (mode == 1u) {
            cb_wait_front(cb_pool, 4u);
        }
        cb_wait_front(cb_w, 4u);

        for (uint32_t it = 0u; it < n_iters; ++it) {
            if constexpr (mode == 1u) {
                cb_wait_front(cb_raw16, 16u);
                matmul_init(cb_pool, cb_raw16, 0u);
                tile_regs_acquire();
                for (uint32_t d = 0u; d < 4u; ++d) {
                    for (uint32_t sub = 0u; sub < 4u; ++sub) {
                        matmul_tiles(cb_pool, cb_raw16, sub, (sub << 2) + d, d);
                    }
                }
                tile_regs_commit();
                tile_regs_wait();
                cb_pop_front(cb_raw16, 16u);
                cb_reserve_back(cb_x, 4u);
                for (uint32_t d = 0u; d < 4u; ++d) {
                    pack_tile(d, cb_x);
                }
                cb_push_back(cb_x, 4u);
                tile_regs_release();
            }
            qsa_combine_rope(cb_cs, cb_cs_comb);
            cb_wait_front(cb_cs_comb, 2u);
            if constexpr (mode == 0u) {
                for (uint32_t ih = 0u; ih < 4u; ++ih) {
                    qsa_rmsnorm_rope_4(cb_x, cb_w, cb_cs_comb, cb_inv, cb_tmp, cb_acc, cb_norm, cb_out);
                }
            } else {
                qsa_rmsnorm_rope_4(cb_x, cb_w, cb_cs_comb, cb_inv, cb_tmp, cb_acc, cb_norm, cb_out);
            }
            cb_pop_front(cb_cs_comb, 2u);
        }
        cb_pop_front(cb_w, 4u);
        if constexpr (mode == 1u) {
            cb_pop_front(cb_pool, 4u);
        }
        cb_pop_front(cb_inv, 1u);
    } else if constexpr (mode == 2u) {
        uint32_t tm_start = get_arg_val<uint32_t>(0);
        uint32_t tm_cnt = get_arg_val<uint32_t>(1);
        uint32_t sync_l1_addr = get_arg_val<uint32_t>(2);

        volatile uint32_t* sp = reinterpret_cast<volatile uint32_t*>(sync_l1_addr);
        uint32_t v;
        do {
            ckernel::invalidate_data_cache();
            asm volatile("fence" ::: "memory");
            v = sp[0];
        } while (v == 0u);
        asm volatile("fence" ::: "memory");
        uint32_t n_full_past = v - 1u;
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

        constexpr tt::CBIndex cb_iq = tt::CBIndex::c_0;
        constexpr tt::CBIndex cb_ik = tt::CBIndex::c_1;
        constexpr tt::CBIndex cb_ones = tt::CBIndex::c_2;
        constexpr tt::CBIndex cb_out = tt::CBIndex::c_16;
        constexpr tt::CBIndex cb_s = tt::CBIndex::c_24;

        compute_kernel_hw_startup<SrcOrder::Reverse>(cb_iq, cb_ik, cb_s);
        cb_wait_front(cb_ones, 1u);

        for (uint32_t tm = tm_start; tm < tm_start + tm_cnt; ++tm) {
            uint32_t n_avail = n_full_past + tm;
            uint32_t n_idx_blks = (n_avail > 64u) ? ((n_avail + 3u) >> 2) : 0u;
            if (n_idx_blks == 0u) {
                continue;
            }
            cb_wait_front(cb_iq, 16u);
            for (uint32_t ib = 0u; ib < n_idx_blks; ++ib) {
                cb_wait_front(cb_ik, 4u);
                reconfig_data_format<SrcOrder::Reverse>(cb_iq, cb_ik);
                matmul_init(cb_iq, cb_ik, 1u);
                tile_regs_acquire();
                for (uint32_t ih = 0u; ih < 4u; ++ih) {
                    uint32_t base = ih << 2;
                    for (uint32_t d = 0u; d < 4u; ++d) {
                        matmul_tiles(cb_iq, cb_ik, base + d, d, ih);
                    }
                }
                relu_tile_init();
                relu_tile(0u);
                relu_tile(1u);
                relu_tile(2u);
                relu_tile(3u);
                add_binary_tile_init();
                add_binary_tile(0u, 1u, 0u);
                add_binary_tile(2u, 3u, 2u);
                add_binary_tile(0u, 2u, 0u);
                tile_regs_commit();
                tile_regs_wait();
                cb_pop_front(cb_ik, 4u);
                cb_reserve_back(cb_s, 1u);
                pack_tile(0u, cb_s);
                cb_push_back(cb_s, 1u);
                tile_regs_release();

                cb_wait_front(cb_s, 1u);
                reconfig_data_format<SrcOrder::Regular>(cb_s, cb_ones);
                reduce_init<PoolType::MAX, ReduceDim::REDUCE_COL>(cb_s, cb_ones, cb_out);
                tile_regs_acquire();
                reduce_tile<PoolType::MAX, ReduceDim::REDUCE_COL>(cb_s, cb_ones, 0u, 0u, 0u);
                tile_regs_commit();
                tile_regs_wait();
                cb_pop_front(cb_s, 1u);
                cb_reserve_back(cb_out, 1u);
                pack_tile(0u, cb_out);
                cb_push_back(cb_out, 1u);
                tile_regs_release();
                reduce_uninit();
            }
            cb_pop_front(cb_iq, 16u);
        }
        cb_pop_front(cb_ones, 1u);
    } else if constexpr (mode == 3u) {
        constexpr tt::CBIndex cb_raw = tt::CBIndex::c_0;
        constexpr tt::CBIndex cb_w = tt::CBIndex::c_1;
        constexpr tt::CBIndex cb_cs = tt::CBIndex::c_2;
        constexpr tt::CBIndex cb_meta = tt::CBIndex::c_4;
        constexpr tt::CBIndex cb_out = tt::CBIndex::c_16;
        constexpr tt::CBIndex cb_cs_comb = tt::CBIndex::c_24;
        constexpr tt::CBIndex cb_norm = tt::CBIndex::c_25;

        compute_kernel_hw_startup<SrcOrder::Reverse>(cb_cs, cb_cs, cb_cs_comb);
        const uint32_t n_groups = qsa_read_meta_word(cb_meta);
        if (n_groups == 0u) {
            return;
        }

        cb_wait_front(cb_cs, 4u);
        mul_init(cb_cs, cb_cs);
        tile_regs_acquire();
        mul_tiles(cb_cs, cb_cs, 0u, 2u, 0u);
        mul_tiles(cb_cs, cb_cs, 1u, 3u, 1u);
        mul_tiles(cb_cs, cb_cs, 1u, 2u, 2u);
        mul_tiles(cb_cs, cb_cs, 0u, 3u, 3u);
        MATH((qsa_rope_pair_8x32()));
        tile_regs_commit();
        tile_regs_wait();
        cb_reserve_back(cb_cs_comb, 2u);
        pack_tile(0u, cb_cs_comb);
        pack_tile(2u, cb_cs_comb);
        cb_push_back(cb_cs_comb, 2u);
        tile_regs_release();
        cb_pop_front(cb_cs, 4u);

        cb_wait_front(cb_raw, 16u);
        add_init(cb_raw, cb_raw);
        tile_regs_acquire();
        for (uint32_t d = 0u; d < 4u; ++d) {
            add_tiles(cb_raw, cb_raw, d, 4u + d, d);
            add_tiles(cb_raw, cb_raw, 8u + d, 12u + d, 4u + d);
        }
        MATH((qsa_mean_rmsnorm_4x8x32()));
        tile_regs_commit();
        tile_regs_wait();
        cb_pop_front(cb_raw, 16u);
        cb_reserve_back(cb_norm, 4u);
        for (uint32_t d = 0u; d < 4u; ++d) {
            pack_tile(d, cb_norm);
        }
        cb_push_back(cb_norm, 4u);
        tile_regs_release();

        cb_wait_front(cb_norm, 4u);
        cb_wait_front(cb_w, 4u);
        mul_init(cb_norm, cb_w);
        tile_regs_acquire();
        for (uint32_t d = 0u; d < 4u; ++d) {
            mul_tiles(cb_norm, cb_w, d, d, d);
        }
        tile_regs_commit();
        tile_regs_wait();
        cb_pop_front(cb_norm, 4u);
        cb_pop_front(cb_w, 4u);
        cb_reserve_back(cb_norm, 4u);
        for (uint32_t d = 0u; d < 4u; ++d) {
            pack_tile(d, cb_norm);
        }
        cb_push_back(cb_norm, 4u);
        tile_regs_release();

        cb_wait_front(cb_norm, 4u);
        cb_wait_front(cb_cs_comb, 2u);
        mul_init(cb_norm, cb_cs_comb);
        tile_regs_acquire();
        mul_tiles(cb_norm, cb_cs_comb, 0u, 0u, 0u);
        mul_tiles(cb_norm, cb_cs_comb, 1u, 1u, 1u);
        mul_tiles(cb_norm, cb_cs_comb, 0u, 1u, 2u);
        mul_tiles(cb_norm, cb_cs_comb, 1u, 0u, 3u);
        MATH((qsa_rope_pair_8x32()));
        tile_regs_commit();
        tile_regs_wait();
        cb_reserve_back(cb_out, 4u);
        pack_tile(0u, cb_out);
        pack_tile(2u, cb_out);
        tile_regs_release();

        copy_init(cb_norm);
        tile_regs_acquire();
        copy_tile(cb_norm, 2u, 0u);
        copy_tile(cb_norm, 3u, 1u);
        tile_regs_commit();
        tile_regs_wait();
        pack_tile(0u, cb_out);
        pack_tile(1u, cb_out);
        cb_push_back(cb_out, 4u);
        tile_regs_release();
        cb_pop_front(cb_norm, 4u);
        cb_pop_front(cb_cs_comb, 2u);
    }
}
