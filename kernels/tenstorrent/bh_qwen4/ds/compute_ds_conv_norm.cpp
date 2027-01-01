#include <cstdint>
#include "api/compute/common.h"
#include "api/compute/compute_kernel_api.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/reconfig_data_format.h"
#include "api/compute/tile_move_copy.h"
#include "api/compute/matmul.h"
#include "api/compute/eltwise_binary.h"
#include "api/compute/pack.h"

namespace {

#ifdef TRISC_MATH
sfpi_inline sfpi::vFloat dsc_sum_across8(sfpi::vFloat x) {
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

sfpi_inline sfpi::vFloat dsc_inverse_root(sfpi::vFloat x) {
    sfpi::vFloat y = sfpi::as<sfpi::vFloat>(sfpi::vInt(0x5f1110a0) - sfpi::as<sfpi::vInt>(sfpi::as<sfpi::vUInt>(x) >> 1));
    sfpi::vFloat c = x * y;
    c = c * -y;
    y = y * (2.2825186f + c * (2.2533049f + c));
    c = x * y;
    c = 1.0f - c * y;
    return y * (c * 0.5f) + y;
}

static inline void dsc_sfpu_begin() {
    ckernel::addr_mod_t{.srca = {.incr = 0}, .srcb = {.incr = 0}, .dest = {.incr = 0}}.set(ckernel::ADDR_MOD_3);
    ckernel::addr_mod_t{.srca = {.incr = 0}, .srcb = {.incr = 0}, .dest = {.incr = 0}}.set(ckernel::ADDR_MOD_7);
    TTI_SETRWC(p_setrwc::CLR_NONE, 0, 0, 0, 0, p_setrwc::SET_D);
    _llk_math_eltwise_sfpu_start_(0);
    TTI_SFPLOADI(0, sfpi::SFPLOADI_MOD0_FLOATB, 0xbf80);
    TTI_SFPCONFIG(0, 11, 0);
}

template <uint32_t TALL>
static inline void dsc_add_pairs4() {
    constexpr uint32_t G_GROUPS = (TALL == 32u) ? 8u : ((TALL == 16u) ? 4u : 2u);
    dsc_sfpu_begin();
    for (uint32_t g = 0u; g < G_GROUPS; ++g) {
        const uint32_t v = ((g & 4u) << 2) | ((g & 3u) << 1);
#pragma GCC unroll 4
        for (uint32_t t = 0u; t < 4u; ++t) {
            const uint32_t a = (t << 5) + v;
            const uint32_t b = ((t + 4u) << 5) + v;
            sfpi::vFloat a0 = sfpi::dst_reg[a + 0u];
            sfpi::vFloat b0 = sfpi::dst_reg[b + 0u];
            sfpi::dst_reg[a + 0u] = a0 + b0;
            sfpi::vFloat a1 = sfpi::dst_reg[a + 1u];
            sfpi::vFloat b1 = sfpi::dst_reg[b + 1u];
            sfpi::dst_reg[a + 1u] = a1 + b1;
            sfpi::vFloat a2 = sfpi::dst_reg[a + 8u];
            sfpi::vFloat b2 = sfpi::dst_reg[b + 8u];
            sfpi::dst_reg[a + 8u] = a2 + b2;
            sfpi::vFloat a3 = sfpi::dst_reg[a + 9u];
            sfpi::vFloat b3 = sfpi::dst_reg[b + 9u];
            sfpi::dst_reg[a + 9u] = a3 + b3;
        }
    }
    TTI_STALLWAIT(p_stall::STALL_MATH, p_stall::WAIT_SFPU);
    _llk_math_eltwise_sfpu_done_();
}

template <uint32_t TALL>
static inline void dsc_sum8_sq() {
    constexpr uint32_t G_GROUPS = (TALL == 32u) ? 8u : ((TALL == 16u) ? 4u : 2u);
    dsc_sfpu_begin();
    for (uint32_t g = 0u; g < G_GROUPS; ++g) {
        const uint32_t v = ((g & 4u) << 2) | ((g & 3u) << 1);
        sfpi::vFloat sum = 0.0f;
#pragma GCC unroll 8
        for (uint32_t t = 0u; t < 8u; ++t) {
            const uint32_t tb = (t << 5) + v;
            sum += sfpi::dst_reg[tb + 0u];
            sum += sfpi::dst_reg[tb + 1u];
            sum += sfpi::dst_reg[tb + 8u];
            sum += sfpi::dst_reg[tb + 9u];
        }
        const sfpi::vFloat s = dsc_sum_across8(sum);
        sfpi::dst_reg[v + 0u] = s;
        sfpi::dst_reg[v + 1u] = s;
        sfpi::dst_reg[v + 8u] = s;
        sfpi::dst_reg[v + 9u] = s;
    }
    TTI_STALLWAIT(p_stall::STALL_MATH, p_stall::WAIT_SFPU);
    _llk_math_eltwise_sfpu_done_();
}

template <uint32_t EPS_BITS, uint32_t TALL>
static inline void dsc_finish_inv_rms() {
    constexpr float eps = __builtin_bit_cast(float, EPS_BITS);
    constexpr uint32_t G_GROUPS = (TALL == 32u) ? 8u : ((TALL == 16u) ? 4u : 2u);
    dsc_sfpu_begin();
    for (uint32_t g = 0u; g < G_GROUPS; ++g) {
        const uint32_t v = ((g & 4u) << 2) | ((g & 3u) << 1);
        sfpi::vFloat sum = 0.0f;
#pragma GCC unroll 8
        for (uint32_t t = 0u; t < 8u; ++t) {
            sum += sfpi::dst_reg[(t << 5) + v];
        }
        const sfpi::vFloat inv = dsc_inverse_root(sum * 0.00048828125f + eps);
        sfpi::dst_reg[v + 0u] = inv;
        sfpi::dst_reg[v + 1u] = inv;
        sfpi::dst_reg[v + 8u] = inv;
        sfpi::dst_reg[v + 9u] = inv;
    }
    TTI_STALLWAIT(p_stall::STALL_MATH, p_stall::WAIT_SFPU);
    _llk_math_eltwise_sfpu_done_();
}
#endif

template <uint32_t TALL>
static __attribute__((noinline)) void run_conv8_half(
    tt::CBIndex cb_h0,
    uint32_t h0_off,
    tt::CBIndex cb_h1,
    tt::CBIndex cb_b0,
    tt::CBIndex cb_b1,
    tt::CBIndex cb_d0,
    tt::CBIndex cb_d1,
    tt::CBIndex cb_w0_tmp,
    tt::CBIndex cb_w1_tmp,
    tt::CBIndex cb_dst,
    uint32_t dst_off,
    uint32_t base_i
) {
    UNPACK((ckernel::unpacker::wait_for_idle()));
    reconfig_full_operand(cb_b0, cb_d0);
    add_init(cb_b0, cb_d0);
    tile_regs_acquire();
    for (uint32_t ti = 0u; ti < 4u; ++ti) {
        add_tiles(cb_b0, cb_d0, base_i + ti, base_i + ti, ti);
        add_tiles(cb_b1, cb_d1, base_i + ti, base_i + ti, 4u + ti);
    }
    tile_regs_commit();
    tile_regs_wait();
    cb_reserve_back(cb_w0_tmp, 4u);
    cb_reserve_back(cb_w1_tmp, 4u);
    for (uint32_t ti = 0u; ti < 4u; ++ti) {
        pack_tile<true>(ti, cb_w0_tmp, ti);
        pack_tile<true>(4u + ti, cb_w1_tmp, ti);
    }
    cb_push_back(cb_w0_tmp, 4u);
    cb_push_back(cb_w1_tmp, 4u);
    tile_regs_release();

    cb_wait_front(cb_w0_tmp, 4u);
    cb_wait_front(cb_w1_tmp, 4u);
    UNPACK((ckernel::unpacker::wait_for_idle()));
    reconfig_full_operand(cb_w0_tmp, cb_h0);
    mul_init(cb_w0_tmp, cb_h0);
    tile_regs_acquire();
    for (uint32_t ti = 0u; ti < 4u; ++ti) {
        mul_tiles(cb_w0_tmp, cb_h0, ti, h0_off + base_i + ti, ti);
        mul_tiles(cb_w1_tmp, cb_h1, ti, base_i + ti, 4u + ti);
    }
    MATH((dsc_add_pairs4<TALL>()));
    tile_regs_commit();
    tile_regs_wait();
    UNPACK((ckernel::unpacker::wait_for_idle()));
    cb_pop_front(cb_w0_tmp, 4u);
    cb_pop_front(cb_w1_tmp, 4u);
    for (uint32_t ti = 0u; ti < 4u; ++ti) {
        pack_tile<true>(ti, cb_dst, dst_off + ti);
    }
    tile_regs_release();
}

}

void kernel_main() {
    constexpr uint32_t prologue = get_compile_time_arg_val(0);
    constexpr uint32_t write_x_out = get_compile_time_arg_val(1);
    constexpr uint32_t has_conv_pre = get_compile_time_arg_val(2);
    constexpr uint32_t eps_bits = get_compile_time_arg_val(3);
    constexpr uint32_t group_size = get_compile_time_arg_val(4);
    constexpr uint32_t tall = get_compile_time_arg_val(5);
    static_assert(tall == 8u || tall == 16u || tall == 32u);
    constexpr uint32_t out_w = (group_size == 16u) ? 2u : 1u;
    constexpr uint32_t slot_tiles = 4u * out_w;

    uint32_t sub = get_arg_val<uint32_t>(0);

    constexpr tt::CBIndex cb_h0 = tt::CBIndex::c_0;
    constexpr tt::CBIndex cb_h1 = tt::CBIndex::c_1;
    constexpr tt::CBIndex cb_b0 = tt::CBIndex::c_2;
    constexpr tt::CBIndex cb_b1 = tt::CBIndex::c_3;
    constexpr tt::CBIndex cb_d0 = tt::CBIndex::c_4;
    constexpr tt::CBIndex cb_d1 = tt::CBIndex::c_5;
    constexpr tt::CBIndex cb_xin = tt::CBIndex::c_6;
    constexpr tt::CBIndex cb_norm_w = tt::CBIndex::c_7;
    constexpr tt::CBIndex cb_w0 = tt::CBIndex::c_8;
    constexpr tt::CBIndex cb_w1 = tt::CBIndex::c_9;
    constexpr tt::CBIndex cb_xnorm_all = tt::CBIndex::c_10;
    constexpr tt::CBIndex cb_gather = tt::CBIndex::c_11;
    constexpr tt::CBIndex cb_inv_rms = tt::CBIndex::c_12;
    constexpr tt::CBIndex cb_x_out = tt::CBIndex::c_16;
    constexpr tt::CBIndex cb_psq = tt::CBIndex::c_17;
    constexpr tt::CBIndex cb_inv_out = tt::CBIndex::c_18;
    constexpr tt::CBIndex cb_xnorm = tt::CBIndex::c_19;
    constexpr tt::CBIndex cb_dyn_out = tt::CBIndex::c_20;
    constexpr tt::CBIndex cb_conv_out = tt::CBIndex::c_21;
    constexpr tt::CBIndex cb_inv_self = tt::CBIndex::c_22;
    constexpr tt::CBIndex cb_x_keep = tt::CBIndex::c_24;
    constexpr tt::CBIndex cb_w0_tmp = tt::CBIndex::c_25;
    constexpr tt::CBIndex cb_w1_tmp = tt::CBIndex::c_26;
    constexpr tt::CBIndex cb_t0 = tt::CBIndex::c_27;
    constexpr tt::CBIndex cb_t8 = tt::CBIndex::c_28;
    constexpr tt::CBIndex cb_pre_h1 = tt::CBIndex::c_29;
    constexpr tt::CBIndex cb_pre_d0 = tt::CBIndex::c_30;
    constexpr tt::CBIndex cb_pre_d1 = tt::CBIndex::c_31;

    compute_kernel_hw_startup<SrcOrder::Reverse>(cb_h0, cb_b0, cb_x_out);
    MATH((ckernel::llk_math_sfpu_init_once()));

    tt::CBIndex cb_x_src = cb_h0;
    if constexpr (prologue == 0u) {
        cb_wait_front(cb_h0, 8u);
        if constexpr (write_x_out != 0u) {
            reconfig_full_operand_srca(cb_h0);
            copy_init(cb_h0);
            tile_regs_acquire();
            for (uint32_t ti = 0u; ti < 8u; ++ti) {
                copy_tile(cb_h0, ti, ti);
            }
            tile_regs_commit();
            tile_regs_wait();
            cb_reserve_back(cb_x_out, 8u);
            for (uint32_t ti = 0u; ti < 8u; ++ti) {
                pack_tile<true>(ti, cb_x_out, ti);
            }
            cb_push_back(cb_x_out, 8u);
            tile_regs_release();
        }
        cb_x_src = cb_h0;
    } else {
        cb_wait_front(cb_h0, 8u);
        cb_wait_front(cb_h1, 8u);
        cb_wait_front(cb_b0, 8u);
        cb_wait_front(cb_b1, 8u);
        cb_wait_front(cb_d0, 8u);
        cb_wait_front(cb_d1, 8u);
        cb_wait_front(cb_xin, 8u);

        cb_reserve_back(cb_x_keep, 8u);
        if constexpr (write_x_out != 0u) {
            cb_reserve_back(cb_x_out, 8u);
        }
        for (uint32_t half = 0u; half < 2u; ++half) {
            uint32_t base_i = half << 2;
            cb_reserve_back(cb_t0, 4u);
            run_conv8_half<tall>(cb_h0, 0u, cb_h1, cb_b0, cb_b1, cb_d0, cb_d1, cb_w0_tmp, cb_w1_tmp, cb_t0, 0u, base_i);
            cb_push_back(cb_t0, 4u);

            cb_wait_front(cb_t0, 4u);
            UNPACK((ckernel::unpacker::wait_for_idle()));
            reconfig_full_operand(cb_xin, cb_t0);
            add_init(cb_xin, cb_t0);
            tile_regs_acquire();
            for (uint32_t ti = 0u; ti < 4u; ++ti) {
                add_tiles(cb_xin, cb_t0, base_i + ti, ti, ti);
            }
            tile_regs_commit();
            tile_regs_wait();
            UNPACK((ckernel::unpacker::wait_for_idle()));
            cb_pop_front(cb_t0, 4u);
            for (uint32_t ti = 0u; ti < 4u; ++ti) {
                pack_tile<true>(ti, cb_x_keep, base_i + ti);
                if constexpr (write_x_out != 0u) {
                    pack_tile<true>(ti, cb_x_out, base_i + ti);
                }
            }
            tile_regs_release();
        }
        cb_push_back(cb_x_keep, 8u);
        if constexpr (write_x_out != 0u) {
            cb_push_back(cb_x_out, 8u);
        }
        UNPACK((ckernel::unpacker::wait_for_idle()));
        cb_pop_front(cb_h0, 8u);
        cb_pop_front(cb_h1, 8u);
        cb_pop_front(cb_b0, 8u);
        cb_pop_front(cb_b1, 8u);
        cb_pop_front(cb_d0, 8u);
        cb_pop_front(cb_d1, 8u);
        cb_pop_front(cb_xin, 8u);
        cb_x_src = cb_x_keep;
        cb_wait_front(cb_x_src, 8u);
    }

    UNPACK((ckernel::unpacker::wait_for_idle()));
    reconfig_full_operand(cb_x_src, cb_x_src);
    mul_init(cb_x_src, cb_x_src);
    tile_regs_acquire();
    for (uint32_t ti = 0u; ti < 8u; ++ti) {
        mul_tiles(cb_x_src, cb_x_src, ti, ti, ti);
    }
    MATH((dsc_sum8_sq<tall>()));
    tile_regs_commit();
    tile_regs_wait();
    cb_reserve_back(cb_psq, 1u);
    pack_tile<true>(0u, cb_psq, 0u);
    cb_push_back(cb_psq, 1u);
    tile_regs_release();

    tt::CBIndex cb_inv_use = cb_inv_rms;
    if (sub == 0u) {
        cb_wait_front(cb_gather, 8u);
        UNPACK((ckernel::unpacker::wait_for_idle()));
        reconfig_full_operand_srca(cb_gather);
        copy_init(cb_gather);
        tile_regs_acquire();
        for (uint32_t ti = 0u; ti < 8u; ++ti) {
            copy_tile(cb_gather, ti, ti);
        }
        MATH((dsc_finish_inv_rms<eps_bits, tall>()));
        tile_regs_commit();
        tile_regs_wait();
        UNPACK((ckernel::unpacker::wait_for_idle()));
        cb_pop_front(cb_gather, 8u);
        cb_reserve_back(cb_inv_out, 1u);
        cb_reserve_back(cb_inv_self, 1u);
        pack_tile<true>(0u, cb_inv_out, 0u);
        pack_tile<true>(0u, cb_inv_self, 0u);
        cb_push_back(cb_inv_out, 1u);
        cb_push_back(cb_inv_self, 1u);
        tile_regs_release();
        cb_inv_use = cb_inv_self;
    }

    cb_wait_front(cb_inv_use, 1u);
    UNPACK((ckernel::unpacker::wait_for_idle()));
    reconfig_full_operand(cb_x_src, cb_inv_use);
    mul_init(cb_x_src, cb_inv_use);
    tile_regs_acquire();
    for (uint32_t ti = 0u; ti < 8u; ++ti) {
        mul_tiles(cb_x_src, cb_inv_use, ti, 0u, ti);
    }
    tile_regs_commit();
    tile_regs_wait();
    UNPACK((ckernel::unpacker::wait_for_idle()));
    cb_pop_front(cb_x_src, 8u);
    cb_pop_front(cb_inv_use, 1u);
    cb_reserve_back(cb_t8, 8u);
    for (uint32_t ti = 0u; ti < 8u; ++ti) {
        pack_tile<true>(ti, cb_t8, ti);
    }
    cb_push_back(cb_t8, 8u);
    tile_regs_release();

    cb_wait_front(cb_t8, 8u);
    cb_wait_front(cb_norm_w, 8u);
    UNPACK((ckernel::unpacker::wait_for_idle()));
    reconfig_full_operand(cb_t8, cb_norm_w);
    mul_init(cb_t8, cb_norm_w);
    tile_regs_acquire();
    for (uint32_t ti = 0u; ti < 8u; ++ti) {
        mul_tiles(cb_t8, cb_norm_w, ti, ti, ti);
    }
    tile_regs_commit();
    tile_regs_wait();
    UNPACK((ckernel::unpacker::wait_for_idle()));
    cb_pop_front(cb_t8, 8u);
    cb_pop_front(cb_norm_w, 8u);
    cb_reserve_back(cb_xnorm, 8u);
    for (uint32_t ti = 0u; ti < 8u; ++ti) {
        pack_tile<true>(ti, cb_xnorm, ti);
    }
    cb_push_back(cb_xnorm, 8u);
    tile_regs_release();

    if constexpr (has_conv_pre == 0u) {
        return;
    }

    cb_wait_front(cb_xnorm_all, 64u);
    UNPACK((ckernel::unpacker::wait_for_idle()));
    reconfig_full_operand(cb_w0, cb_xnorm_all);
    pack_reconfig_data_format(cb_dyn_out);
    pack_init(cb_dyn_out);
    UNPACK((llk_unpack_AB_matmul_init(cb_xnorm_all, cb_w0, 0u, out_w)));
    MATH((llk_math_matmul_init<MATH_FIDELITY, 0>(cb_xnorm_all, cb_w0, 0u, out_w)));
    tile_regs_acquire();
    uint32_t kc = 0u;
    for (uint32_t k0 = 0u; k0 < 64u; k0 += 4u, ++kc) {
        tt::CBIndex wcb = ((kc & 1u) == 0u) ? cb_w0 : cb_w1;
        cb_wait_front(wcb, slot_tiles);
        UNPACK(({
            for (uint32_t ki = 0u; ki < 4u; ++ki) {
                llk_unpack_AB_matmul(cb_xnorm_all, wcb, k0 + ki, ki * out_w, out_w, 1u, 1u);
            }
        }));
        MATH((llk_math_matmul<MATH_FIDELITY, 0>(0u, out_w, 1u, 4u)));
        UNPACK((ckernel::unpacker::wait_for_idle()));
        cb_pop_front(wcb, slot_tiles);
    }
    tile_regs_commit();
    cb_reserve_back(cb_dyn_out, out_w);
    tile_regs_wait();
    for (uint32_t wi = 0u; wi < out_w; ++wi) {
        pack_tile<true>(wi, cb_dyn_out, wi);
    }
    tile_regs_release();
    cb_push_back(cb_dyn_out, out_w);

    cb_wait_front(cb_b0, 8u);
    cb_wait_front(cb_b1, 8u);
    cb_wait_front(cb_pre_h1, 8u);
    cb_wait_front(cb_pre_d0, 8u);
    cb_wait_front(cb_pre_d1, 8u);

    pack_reconfig_data_format(cb_w0_tmp);
    pack_init(cb_w0_tmp);
    cb_reserve_back(cb_conv_out, 8u);
    run_conv8_half<tall>(cb_xnorm_all, sub << 3, cb_pre_h1, cb_b0, cb_b1, cb_pre_d0, cb_pre_d1, cb_w0_tmp, cb_w1_tmp, cb_conv_out, 0u, 0u);
    run_conv8_half<tall>(cb_xnorm_all, sub << 3, cb_pre_h1, cb_b0, cb_b1, cb_pre_d0, cb_pre_d1, cb_w0_tmp, cb_w1_tmp, cb_conv_out, 4u, 4u);
    cb_push_back(cb_conv_out, 8u);

    UNPACK((ckernel::unpacker::wait_for_idle()));
    cb_pop_front(cb_xnorm_all, 64u);
    cb_pop_front(cb_b0, 8u);
    cb_pop_front(cb_b1, 8u);
    cb_pop_front(cb_pre_h1, 8u);
    cb_pop_front(cb_pre_d0, 8u);
    cb_pop_front(cb_pre_d1, 8u);
}
