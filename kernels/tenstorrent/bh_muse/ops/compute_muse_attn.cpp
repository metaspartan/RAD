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
sfpi_inline sfpi::vFloat ma_f32_load(uint32_t tile, uint32_t i) {
    return sfpi::dst_reg[(tile << 5) + i].mode<sfpi::DataLayout::F32>();
}

sfpi_inline void ma_f32_store(uint32_t tile, uint32_t i, sfpi::vFloat x) {
    sfpi::dst_reg[(tile << 5) + i].mode<sfpi::DataLayout::F32>() = x;
}

sfpi_inline sfpi::vFloat ma_v_max(sfpi::vFloat a, sfpi::vFloat b) {
    v_if (b > a) {
        a = b;
    }
    v_endif;
    return a;
}

sfpi_inline sfpi::vFloat ma_sum_across8(sfpi::vFloat x) {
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

sfpi_inline sfpi::vFloat ma_max_across8(sfpi::vFloat x) {
    sfpi::vFloat y = x;
#pragma GCC unroll 4
    for (uint32_t i = 0u; i < 4u; ++i) {
        y = sfpi::subvec_shflror1(y);
    }
    x = ma_v_max(x, y);
    y = sfpi::subvec_shflror1(x);
    y = sfpi::subvec_shflror1(y);
    x = ma_v_max(x, y);
    return ma_v_max(x, sfpi::subvec_shflror1(x));
}

sfpi_inline sfpi::vFloat ma_inverse_root(sfpi::vFloat x) {
    sfpi::vFloat y = sfpi::as<sfpi::vFloat>(sfpi::vInt(0x5f1110a0) - sfpi::as<sfpi::vInt>(sfpi::as<sfpi::vUInt>(x) >> 1));
    sfpi::vFloat c = x * y;
    c = c * -y;
    y = y * (2.2825186f + c * (2.2533049f + c));
    c = x * y;
    c = 1.0f - c * y;
    return y * (c * 0.5f) + y;
}

sfpi_inline sfpi::vFloat ma_fast_exp_neg(sfpi::vFloat x) {
    sfpi::vFloat z = x * 1.442695041f;
    v_if (z < -125.0f) {
        z = -125.0f;
    }
    v_endif;
    v_if (z > 0.0f) {
        z = 0.0f;
    }
    v_endif;
    const sfpi::vFloat z_shift = z + 127.0f;
    const sfpi::vFloat zp = z_shift + 12582912.0f;
    const sfpi::vFloat e_round = zp - 12582912.0f;
    sfpi::vInt e_int = sfpi::as<sfpi::vInt>(zp) - sfpi::vInt(0x4B400000);
    const sfpi::vFloat f = z_shift - e_round;
    sfpi::vFloat p = ((f * 0.055023193359375f + 0.2421875f) * f + 0.693359375f) * f + 1.0f;
    v_if (p < 1.0f) {
        p = p + p;
        e_int = e_int - 1;
    }
    v_endif;
    sfpi::vFloat res = sfpi::setexp(p, e_int);
    v_if (x < -86.0f) {
        res = 0.0f;
    }
    v_endif;
    return res;
}

static inline void ma_sfpu_begin() {
    ckernel::addr_mod_t{.srca = {.incr = 0}, .srcb = {.incr = 0}, .dest = {.incr = 0}}.set(ckernel::ADDR_MOD_3);
    ckernel::addr_mod_t{.srca = {.incr = 0}, .srcb = {.incr = 0}, .dest = {.incr = 0}}.set(ckernel::ADDR_MOD_7);
    TTI_SETRWC(p_setrwc::CLR_NONE, 0, 0, 0, 0, p_setrwc::SET_D);
    _llk_math_eltwise_sfpu_start_(0);
    TTI_SFPLOADI(0, sfpi::SFPLOADI_MOD0_FLOATB, 0xbf80);
    TTI_SFPCONFIG(0, 11, 0);
}

static __attribute__((noinline)) void ma_rmsnorm4_inv_32x32(uint32_t eps_bits) {
    const float eps = __builtin_bit_cast(float, eps_bits);
    ma_sfpu_begin();
    for (uint32_t g = 0u; g < 8u; ++g) {
        sfpi::vFloat sum = 0.0f;
#pragma GCC unroll 4
        for (uint32_t t = 0u; t < 4u; ++t) {
            sum += ma_f32_load(t, 0u);
            sum += ma_f32_load(t, 1u);
            sum += ma_f32_load(t, 8u);
            sum += ma_f32_load(t, 9u);
        }
        const sfpi::vFloat inv = ma_inverse_root(ma_sum_across8(sum) * 0.0078125f + eps);
        ma_f32_store(0u, 0u, inv);
        ma_f32_store(0u, 1u, inv);
        ma_f32_store(0u, 8u, inv);
        ma_f32_store(0u, 9u, inv);
        sfpi::dst_reg += 2;
        if (g == 3u) {
#pragma GCC unroll 4
            for (uint32_t i = 0u; i < 4u; ++i) {
                sfpi::dst_reg += 2;
            }
        }
    }
    TTI_STALLWAIT(p_stall::STALL_MATH, p_stall::WAIT_SFPU);
    _llk_math_eltwise_sfpu_done_();
}

static __attribute__((noinline)) void ma_rope_rot_32x32() {
    ma_sfpu_begin();
    const uint32_t off[4] = {0u, 1u, 8u, 9u};
    for (uint32_t g = 0u; g < 8u; ++g) {
#pragma GCC unroll 4
        for (uint32_t k = 0u; k < 4u; ++k) {
            const uint32_t o = off[k];
            const sfpi::vFloat x = ma_f32_load(0u, o);
            const sfpi::vFloat y = ma_f32_load(1u, o);
            const sfpi::vFloat c = ma_f32_load(2u, o);
            const sfpi::vFloat s = ma_f32_load(3u, o);
            const sfpi::vFloat ys = y * s;
            const sfpi::vFloat r0 = x * c - ys;
            ma_f32_store(0u, o, r0);
            const sfpi::vFloat yc = y * c;
            const sfpi::vFloat r1 = x * s + yc;
            ma_f32_store(1u, o, r1);
        }
        sfpi::dst_reg += 2;
        if (g == 3u) {
#pragma GCC unroll 4
            for (uint32_t i = 0u; i < 4u; ++i) {
                sfpi::dst_reg += 2;
            }
        }
    }
    TTI_STALLWAIT(p_stall::STALL_MATH, p_stall::WAIT_SFPU);
    _llk_math_eltwise_sfpu_done_();
}

static __attribute__((noinline)) void ma_scale_add_mask_softmax_32x32() {
    ma_sfpu_begin();
    const uint32_t off[4] = {0u, 1u, 8u, 9u};
    for (uint32_t g = 0u; g < 8u; ++g) {
        sfpi::vFloat rm = -1e10f;
#pragma GCC unroll 4
        for (uint32_t k = 0u; k < 4u; ++k) {
            const uint32_t o = off[k];
            sfpi::vFloat s = ma_f32_load(0u, o) * 0.08838834764831843f + ma_f32_load(1u, o);
            ma_f32_store(0u, o, s);
            rm = ma_v_max(rm, s);
        }
        rm = ma_v_max(ma_max_across8(rm), sfpi::vFloat(-1e9f));
        ma_f32_store(2u, 0u, rm);
        ma_f32_store(2u, 1u, rm);
        ma_f32_store(2u, 8u, rm);
        ma_f32_store(2u, 9u, rm);

        sfpi::vFloat rs = 0.0f;
#pragma GCC unroll 4
        for (uint32_t k = 0u; k < 4u; ++k) {
            const uint32_t o = off[k];
            sfpi::vFloat p = ma_fast_exp_neg(ma_f32_load(0u, o) - rm);
            ma_f32_store(0u, o, p);
            rs += p;
        }
        rs = ma_sum_across8(rs);
        ma_f32_store(3u, 0u, rs);
        ma_f32_store(3u, 1u, rs);
        ma_f32_store(3u, 8u, rs);
        ma_f32_store(3u, 9u, rs);

        sfpi::dst_reg += 2;
        if (g == 3u) {
#pragma GCC unroll 4
            for (uint32_t i = 0u; i < 4u; ++i) {
                sfpi::dst_reg += 2;
            }
        }
    }
    TTI_STALLWAIT(p_stall::STALL_MATH, p_stall::WAIT_SFPU);
    _llk_math_eltwise_sfpu_done_();
}

static __attribute__((noinline)) void ma_merge_ml_32x32() {
    ma_sfpu_begin();
    for (uint32_t g = 0u; g < 8u; ++g) {
        sfpi::vFloat mp = ma_f32_load(0u, 0u);
        sfpi::vFloat ml = ma_f32_load(2u, 0u);
        sfpi::vFloat mn = ma_v_max(mp, ml);
        sfpi::vFloat d0 = mp - mn;
        sfpi::vFloat d1 = ml - mn;
        ma_f32_store(0u, 0u, mn);
        ma_f32_store(0u, 1u, mn);
        ma_f32_store(0u, 8u, mn);
        ma_f32_store(0u, 9u, mn);
        ma_f32_store(2u, 0u, d0);
        ma_f32_store(3u, 1u, d1);
        sfpi::vFloat alpha = ma_fast_exp_neg(ma_f32_load(2u, 0u));
        ma_f32_store(2u, 0u, alpha);
        ma_f32_store(2u, 1u, alpha);
        ma_f32_store(2u, 8u, alpha);
        ma_f32_store(2u, 9u, alpha);
        sfpi::vFloat beta = ma_fast_exp_neg(ma_f32_load(3u, 1u));
        sfpi::vFloat ll = ma_f32_load(3u, 0u);
        sfpi::vFloat lp = ma_f32_load(1u, 0u);
        sfpi::vFloat a2 = ma_f32_load(2u, 0u);
        sfpi::vFloat ln = lp * a2 + ll * beta;
        ma_f32_store(1u, 0u, ln);
        ma_f32_store(1u, 1u, ln);
        ma_f32_store(1u, 8u, ln);
        ma_f32_store(1u, 9u, ln);
        ma_f32_store(3u, 0u, beta);
        ma_f32_store(3u, 1u, beta);
        ma_f32_store(3u, 8u, beta);
        ma_f32_store(3u, 9u, beta);
        sfpi::dst_reg += 2;
        if (g == 3u) {
#pragma GCC unroll 4
            for (uint32_t i = 0u; i < 4u; ++i) {
                sfpi::dst_reg += 2;
            }
        }
    }
    TTI_STALLWAIT(p_stall::STALL_MATH, p_stall::WAIT_SFPU);
    _llk_math_eltwise_sfpu_done_();
}

static __attribute__((noinline)) void ma_invl_gate_32x32() {
    ma_sfpu_begin();
    const uint32_t off[4] = {0u, 1u, 8u, 9u};
    for (uint32_t g = 0u; g < 8u; ++g) {
        const sfpi::vFloat l_val = ma_f32_load(1u, 0u);
        sfpi::vFloat inv_l = 0.0f;
        v_if (l_val > 1e-20f) {
            sfpi::vFloat r = sfpi::approx_recip(l_val);
            r = r * (2.0f - l_val * r);
            r = r * (2.0f - l_val * r);
            inv_l = r;
        }
        v_endif;
#pragma GCC unroll 4
        for (uint32_t k = 0u; k < 4u; ++k) {
            const uint32_t o = off[k];
            const sfpi::vFloat gx = ma_f32_load(2u, o);
            const sfpi::vFloat e = ma_fast_exp_neg(-sfpi::abs(gx));
            const sfpi::vFloat y = 1.0f + e;
            sfpi::vFloat r = 1.466f - 0.466f * y;
            r = r * (2.0f - y * r);
            r = r * (2.0f - y * r);
            r = r * (2.0f - y * r);
            sfpi::vFloat sig = r;
            v_if (gx < 0.0f) {
                sig = e * r;
            }
            v_endif;
            ma_f32_store(0u, o, ma_f32_load(0u, o) * inv_l * sig);
        }
        sfpi::dst_reg += 2;
        if (g == 3u) {
#pragma GCC unroll 4
            for (uint32_t i = 0u; i < 4u; ++i) {
                sfpi::dst_reg += 2;
            }
        }
    }
    TTI_STALLWAIT(p_stall::STALL_MATH, p_stall::WAIT_SFPU);
    _llk_math_eltwise_sfpu_done_();
}

static __attribute__((noinline)) void ma_invl_only_32x32() {
    ma_sfpu_begin();
    const uint32_t off[4] = {0u, 1u, 8u, 9u};
    for (uint32_t g = 0u; g < 8u; ++g) {
        const sfpi::vFloat l_val = ma_f32_load(1u, 0u);
        sfpi::vFloat inv_l = 0.0f;
        v_if (l_val > 1e-20f) {
            sfpi::vFloat r = sfpi::approx_recip(l_val);
            r = r * (2.0f - l_val * r);
            r = r * (2.0f - l_val * r);
            inv_l = r;
        }
        v_endif;
#pragma GCC unroll 4
        for (uint32_t k = 0u; k < 4u; ++k) {
            const uint32_t o = off[k];
            ma_f32_store(0u, o, ma_f32_load(0u, o) * inv_l);
        }
        sfpi::dst_reg += 2;
        if (g == 3u) {
#pragma GCC unroll 4
            for (uint32_t i = 0u; i < 4u; ++i) {
                sfpi::dst_reg += 2;
            }
        }
    }
    TTI_STALLWAIT(p_stall::STALL_MATH, p_stall::WAIT_SFPU);
    _llk_math_eltwise_sfpu_done_();
}

static __attribute__((noinline)) void ma_sigmoid_mul_32x32() {
    ma_sfpu_begin();
    const uint32_t off[4] = {0u, 1u, 8u, 9u};
    for (uint32_t g = 0u; g < 8u; ++g) {
#pragma GCC unroll 4
        for (uint32_t k = 0u; k < 4u; ++k) {
            const uint32_t o = off[k];
            const sfpi::vFloat gx = ma_f32_load(1u, o);
            const sfpi::vFloat e = ma_fast_exp_neg(-sfpi::abs(gx));
            const sfpi::vFloat y = 1.0f + e;
            sfpi::vFloat r = 1.466f - 0.466f * y;
            r = r * (2.0f - y * r);
            r = r * (2.0f - y * r);
            r = r * (2.0f - y * r);
            sfpi::vFloat sig = r;
            v_if (gx < 0.0f) {
                sig = e * r;
            }
            v_endif;
            ma_f32_store(0u, o, ma_f32_load(0u, o) * sig);
        }
        sfpi::dst_reg += 2;
        if (g == 3u) {
#pragma GCC unroll 4
            for (uint32_t i = 0u; i < 4u; ++i) {
                sfpi::dst_reg += 2;
            }
        }
    }
    TTI_STALLWAIT(p_stall::STALL_MATH, p_stall::WAIT_SFPU);
    _llk_math_eltwise_sfpu_done_();
}
#endif

static __attribute__((noinline)) void prep_qk_head_32x32(
    tt::CBIndex cb_raw,
    tt::CBIndex cb_w,
    tt::CBIndex cb_cs,
    tt::CBIndex cb_inv,
    tt::CBIndex cb_tmp,
    tt::CBIndex cb_rot_hi,
    tt::CBIndex cb_dst,
    uint32_t is_swa,
    uint32_t eps_bits
) {
    UNPACK((ckernel::unpacker::wait_for_idle()));
    reconfig_full_operand(cb_raw, cb_raw);
    mul_init(cb_raw, cb_raw);
    tile_regs_acquire();
    for (uint32_t d = 0u; d < 4u; ++d) {
        mul_tiles(cb_raw, cb_raw, d, d, d);
    }
    MATH((ma_rmsnorm4_inv_32x32(eps_bits)));
    tile_regs_commit();
    tile_regs_wait();
    cb_reserve_back(cb_inv, 1u);
    pack_tile(0u, cb_inv);
    cb_push_back(cb_inv, 1u);
    tile_regs_release();

    cb_wait_front(cb_inv, 1u);
    UNPACK((ckernel::unpacker::wait_for_idle()));
    reconfig_full_operand(cb_raw, cb_inv);
    mul_init(cb_raw, cb_inv);
    tile_regs_acquire();
    for (uint32_t d = 0u; d < 4u; ++d) {
        mul_tiles(cb_raw, cb_inv, d, 0u, d);
    }
    tile_regs_commit();
    tile_regs_wait();
    UNPACK((ckernel::unpacker::wait_for_idle()));
    cb_pop_front(cb_inv, 1u);
    cb_pop_front(cb_raw, 4u);
    cb_reserve_back(cb_tmp, 4u);
    for (uint32_t d = 0u; d < 4u; ++d) {
        pack_tile(d, cb_tmp);
    }
    cb_push_back(cb_tmp, 4u);
    tile_regs_release();

    cb_wait_front(cb_tmp, 4u);
    UNPACK((ckernel::unpacker::wait_for_idle()));
    reconfig_full_operand(cb_tmp, cb_w);
    mul_init(cb_tmp, cb_w);
    tile_regs_acquire();
    for (uint32_t d = 0u; d < 4u; ++d) {
        mul_tiles(cb_tmp, cb_w, d, d, d);
    }
    tile_regs_commit();
    tile_regs_wait();
    UNPACK((ckernel::unpacker::wait_for_idle()));
    cb_pop_front(cb_tmp, 4u);

    if (is_swa == 0u) {
        cb_reserve_back(cb_dst, 4u);
        for (uint32_t d = 0u; d < 4u; ++d) {
            pack_tile(d, cb_dst);
        }
        cb_push_back(cb_dst, 4u);
        tile_regs_release();
        return;
    }

    cb_reserve_back(cb_tmp, 4u);
    for (uint32_t d = 0u; d < 4u; ++d) {
        pack_tile(d, cb_tmp);
    }
    cb_push_back(cb_tmp, 4u);
    tile_regs_release();

    cb_wait_front(cb_tmp, 4u);
    UNPACK((ckernel::unpacker::wait_for_idle()));
    reconfig_full_operand_srca(cb_tmp);
    copy_init(cb_tmp);
    tile_regs_acquire();
    copy_tile(cb_tmp, 0u, 0u);
    copy_tile(cb_tmp, 2u, 1u);
    copy_tile(cb_cs, 0u, 2u);
    copy_tile(cb_cs, 1u, 3u);
    MATH((ma_rope_rot_32x32()));
    tile_regs_commit();
    tile_regs_wait();
    cb_reserve_back(cb_dst, 4u);
    cb_reserve_back(cb_rot_hi, 2u);
    pack_tile(0u, cb_dst);
    pack_tile(1u, cb_rot_hi);
    tile_regs_release();

    UNPACK((ckernel::unpacker::wait_for_idle()));
    reconfig_full_operand_srca(cb_tmp);
    copy_init(cb_tmp);
    tile_regs_acquire();
    copy_tile(cb_tmp, 1u, 0u);
    copy_tile(cb_tmp, 3u, 1u);
    copy_tile(cb_cs, 2u, 2u);
    copy_tile(cb_cs, 3u, 3u);
    MATH((ma_rope_rot_32x32()));
    tile_regs_commit();
    tile_regs_wait();
    pack_tile(0u, cb_dst);
    pack_tile(1u, cb_rot_hi);
    cb_push_back(cb_rot_hi, 2u);
    tile_regs_release();

    UNPACK((ckernel::unpacker::wait_for_idle()));
    cb_pop_front(cb_tmp, 4u);
    cb_wait_front(cb_rot_hi, 2u);
    reconfig_full_operand_srca(cb_rot_hi);
    copy_init(cb_rot_hi);
    tile_regs_acquire();
    copy_tile(cb_rot_hi, 0u, 0u);
    copy_tile(cb_rot_hi, 1u, 1u);
    tile_regs_commit();
    tile_regs_wait();
    pack_tile(0u, cb_dst);
    pack_tile(1u, cb_dst);
    cb_push_back(cb_dst, 4u);
    tile_regs_release();

    UNPACK((ckernel::unpacker::wait_for_idle()));
    cb_pop_front(cb_rot_hi, 2u);
}

static __attribute__((noinline)) void attend_one_kv_block(
    tt::CBIndex cb_q,
    tt::CBIndex cb_k,
    tt::CBIndex cb_v,
    tt::CBIndex cb_mask,
    tt::CBIndex cb_p,
    tt::CBIndex cb_o_acc,
    tt::CBIndex cb_ml,
    tt::CBIndex cb_ml_cur,
    tt::CBIndex cb_ab,
    tt::CBIndex cb_tmp,
    bool first_blk
) {
    cb_wait_front(cb_mask, 1u);
    UNPACK((ckernel::unpacker::wait_for_idle()));
    reconfig_full_operand(cb_k, cb_q);
    matmul_init(cb_q, cb_k, 1u);
    tile_regs_acquire();
    for (uint32_t d = 0u; d < 4u; ++d) {
        matmul_tiles(cb_q, cb_k, d, d, 0u);
    }
    tile_regs_commit();
    tile_regs_wait();
    cb_reserve_back(cb_p, 1u);
    pack_tile(0u, cb_p);
    cb_push_back(cb_p, 1u);
    tile_regs_release();

    cb_wait_front(cb_p, 1u);
    UNPACK((ckernel::unpacker::wait_for_idle()));
    reconfig_full_operand_srca(cb_p);
    copy_init(cb_p);
    tile_regs_acquire();
    copy_tile(cb_p, 0u, 0u);
    copy_tile(cb_mask, 0u, 1u);
    MATH((ma_scale_add_mask_softmax_32x32()));
    tile_regs_commit();
    tile_regs_wait();
    UNPACK((ckernel::unpacker::wait_for_idle()));
    cb_pop_front(cb_p, 1u);
    cb_pop_front(cb_mask, 1u);
    cb_reserve_back(cb_p, 1u);
    pack_tile(0u, cb_p);
    cb_push_back(cb_p, 1u);

    if (first_blk) {
        cb_reserve_back(cb_ml, 2u);
        pack_tile(2u, cb_ml);
        pack_tile(3u, cb_ml);
        cb_push_back(cb_ml, 2u);
        tile_regs_release();

        cb_wait_front(cb_p, 1u);
        UNPACK((ckernel::unpacker::wait_for_idle()));
        reconfig_full_operand(cb_v, cb_p);
        matmul_init(cb_p, cb_v, 0u);
        tile_regs_acquire();
        for (uint32_t d = 0u; d < 4u; ++d) {
            matmul_tiles(cb_p, cb_v, 0u, d, d);
        }
        tile_regs_commit();
        tile_regs_wait();
        UNPACK((ckernel::unpacker::wait_for_idle()));
        cb_pop_front(cb_p, 1u);
        cb_reserve_back(cb_o_acc, 4u);
        for (uint32_t d = 0u; d < 4u; ++d) {
            pack_tile(d, cb_o_acc);
        }
        cb_push_back(cb_o_acc, 4u);
        tile_regs_release();
    } else {
        cb_reserve_back(cb_ml_cur, 2u);
        pack_tile(2u, cb_ml_cur);
        pack_tile(3u, cb_ml_cur);
        cb_push_back(cb_ml_cur, 2u);
        tile_regs_release();

        cb_wait_front(cb_ml, 2u);
        cb_wait_front(cb_ml_cur, 2u);
        UNPACK((ckernel::unpacker::wait_for_idle()));
        reconfig_full_operand_srca(cb_ml);
        copy_init(cb_ml);
        tile_regs_acquire();
        copy_tile(cb_ml, 0u, 0u);
        copy_tile(cb_ml, 1u, 1u);
        copy_tile(cb_ml_cur, 0u, 2u);
        copy_tile(cb_ml_cur, 1u, 3u);
        MATH((ma_merge_ml_32x32()));
        tile_regs_commit();
        tile_regs_wait();
        UNPACK((ckernel::unpacker::wait_for_idle()));
        cb_pop_front(cb_ml, 2u);
        cb_pop_front(cb_ml_cur, 2u);
        cb_reserve_back(cb_ml, 2u);
        cb_reserve_back(cb_ab, 2u);
        pack_tile(0u, cb_ml);
        pack_tile(1u, cb_ml);
        pack_tile(2u, cb_ab);
        pack_tile(3u, cb_ab);
        cb_push_back(cb_ml, 2u);
        cb_push_back(cb_ab, 2u);
        tile_regs_release();

        cb_wait_front(cb_p, 1u);
        cb_wait_front(cb_ab, 2u);
        UNPACK((ckernel::unpacker::wait_for_idle()));
        reconfig_full_operand(cb_p, cb_ab);
        mul_init(cb_p, cb_ab);
        tile_regs_acquire();
        mul_tiles(cb_p, cb_ab, 0u, 1u, 0u);
        tile_regs_commit();
        tile_regs_wait();
        UNPACK((ckernel::unpacker::wait_for_idle()));
        cb_pop_front(cb_p, 1u);
        cb_reserve_back(cb_p, 1u);
        pack_tile(0u, cb_p);
        cb_push_back(cb_p, 1u);
        tile_regs_release();

        cb_wait_front(cb_p, 1u);
        UNPACK((ckernel::unpacker::wait_for_idle()));
        reconfig_full_operand(cb_v, cb_p);
        matmul_init(cb_p, cb_v, 0u);
        tile_regs_acquire();
        for (uint32_t d = 0u; d < 4u; ++d) {
            matmul_tiles(cb_p, cb_v, 0u, d, d);
        }
        tile_regs_commit();
        tile_regs_wait();
        UNPACK((ckernel::unpacker::wait_for_idle()));
        cb_pop_front(cb_p, 1u);
        cb_reserve_back(cb_tmp, 4u);
        for (uint32_t d = 0u; d < 4u; ++d) {
            pack_tile(d, cb_tmp);
        }
        cb_push_back(cb_tmp, 4u);
        tile_regs_release();

        cb_wait_front(cb_o_acc, 4u);
        UNPACK((ckernel::unpacker::wait_for_idle()));
        reconfig_full_operand(cb_o_acc, cb_ab);
        mul_init(cb_o_acc, cb_ab);
        tile_regs_acquire();
        for (uint32_t d = 0u; d < 4u; ++d) {
            mul_tiles(cb_o_acc, cb_ab, d, 0u, d);
        }
        tile_regs_commit();
        tile_regs_wait();
        UNPACK((ckernel::unpacker::wait_for_idle()));
        cb_pop_front(cb_o_acc, 4u);
        cb_pop_front(cb_ab, 2u);
        cb_reserve_back(cb_o_acc, 4u);
        for (uint32_t d = 0u; d < 4u; ++d) {
            pack_tile(d, cb_o_acc);
        }
        cb_push_back(cb_o_acc, 4u);
        tile_regs_release();

        cb_wait_front(cb_o_acc, 4u);
        cb_wait_front(cb_tmp, 4u);
        UNPACK((ckernel::unpacker::wait_for_idle()));
        reconfig_full_operand(cb_o_acc, cb_tmp);
        add_init(cb_o_acc, cb_tmp);
        tile_regs_acquire();
        for (uint32_t d = 0u; d < 4u; ++d) {
            add_tiles(cb_o_acc, cb_tmp, d, d, d);
        }
        tile_regs_commit();
        tile_regs_wait();
        UNPACK((ckernel::unpacker::wait_for_idle()));
        cb_pop_front(cb_o_acc, 4u);
        cb_pop_front(cb_tmp, 4u);
        cb_reserve_back(cb_o_acc, 4u);
        for (uint32_t d = 0u; d < 4u; ++d) {
            pack_tile(d, cb_o_acc);
        }
        cb_push_back(cb_o_acc, 4u);
        tile_regs_release();
    }
}

}

void kernel_main() {
    constexpr uint32_t IS_SWA = get_compile_time_arg_val(0);
    constexpr uint32_t KV_MODE = get_compile_time_arg_val(1);
    constexpr uint32_t PF_SPLIT = get_compile_time_arg_val(2);
    const uint32_t eps_bits = get_common_arg_val<uint32_t>(0);
    const uint32_t sync_l1_addr = get_common_arg_val<uint32_t>(1);
    const uint32_t mt_total = get_common_arg_val<uint32_t>(2);
    const uint32_t rect_w = get_common_arg_val<uint32_t>(3);

    const uint32_t cid = get_absolute_logical_y() * rect_w + get_absolute_logical_x();
    constexpr uint32_t N_SPLITS = (PF_SPLIT > 1u) ? PF_SPLIT : 1u;
    if (cid >= 32u * N_SPLITS) {
        return;
    }
    const uint32_t split_id = (PF_SPLIT > 1u) ? (cid % N_SPLITS) : 0u;

    constexpr tt::CBIndex cb_q_raw = tt::CBIndex::c_0;
    constexpr tt::CBIndex cb_k_raw = tt::CBIndex::c_1;
    constexpr tt::CBIndex cb_v_raw = tt::CBIndex::c_2;
    constexpr tt::CBIndex cb_gate = tt::CBIndex::c_3;
    constexpr tt::CBIndex cb_qn = tt::CBIndex::c_4;
    constexpr tt::CBIndex cb_kn = tt::CBIndex::c_5;
    constexpr tt::CBIndex cb_cs = tt::CBIndex::c_6;
    constexpr tt::CBIndex cb_fwht = tt::CBIndex::c_7;
    constexpr tt::CBIndex cb_k_blk = tt::CBIndex::c_8;
    constexpr tt::CBIndex cb_v_blk = tt::CBIndex::c_9;
    constexpr tt::CBIndex cb_mask = tt::CBIndex::c_10;
    constexpr tt::CBIndex cb_inv = tt::CBIndex::c_11;
    constexpr tt::CBIndex cb_ml_cur = tt::CBIndex::c_12;
    constexpr tt::CBIndex cb_ab = tt::CBIndex::c_13;
    constexpr tt::CBIndex cb_out = tt::CBIndex::c_16;
    constexpr tt::CBIndex cb_k_out = tt::CBIndex::c_17;
    constexpr tt::CBIndex cb_v_out = tt::CBIndex::c_18;
    constexpr tt::CBIndex cb_q_prep = tt::CBIndex::c_20;
    constexpr tt::CBIndex cb_k_prep = tt::CBIndex::c_21;
    constexpr tt::CBIndex cb_v_prep = tt::CBIndex::c_22;
    constexpr tt::CBIndex cb_o_acc = tt::CBIndex::c_23;
    constexpr tt::CBIndex cb_ml = tt::CBIndex::c_24;
    constexpr tt::CBIndex cb_p = tt::CBIndex::c_25;
    constexpr tt::CBIndex cb_tmp = tt::CBIndex::c_26;
    constexpr tt::CBIndex cb_rot_hi = tt::CBIndex::c_27;

    compute_kernel_hw_startup<SrcOrder::Reverse>(cb_q_raw, cb_qn, cb_out);
    MATH((ckernel::llk_math_sfpu_init_once()));

    cb_wait_front(cb_qn, 4u);
    if constexpr (PF_SPLIT <= 1u) {
        cb_wait_front(cb_kn, 4u);
    }
    if constexpr (KV_MODE == 4u) {
        cb_wait_front(cb_fwht, 2u);
    }

    volatile uint32_t* sp = reinterpret_cast<volatile uint32_t*>(sync_l1_addr);
    const uint32_t mt_loop = (mt_total > 0u) ? mt_total : 1u;

    for (uint32_t tm = split_id; tm < mt_loop; tm += N_SPLITS) {
        uint32_t want = 0x80000000u | (tm + 1u);
        uint32_t v = 0u;
        do {
            asm volatile("fence" ::: "memory");
            v = sp[0];
        } while (v != want);
        asm volatile("fence" ::: "memory");
        const uint32_t n_past_blks = sp[2];
        const uint32_t is_kv_writer = sp[3];
        UNPACK((sp[16] = want));
        MATH((sp[32] = want));
        PACK((sp[48] = want));
        asm volatile("fence rw, rw" ::: "memory");

        cb_wait_front(cb_q_raw, 4u);
        if constexpr (PF_SPLIT <= 1u) {
            cb_wait_front(cb_k_raw, 4u);
            cb_wait_front(cb_v_raw, 4u);
        }
        cb_wait_front(cb_gate, 4u);

        if constexpr (IS_SWA != 0u) {
            cb_wait_front(cb_cs, 4u);
        }

        prep_qk_head_32x32(cb_q_raw, cb_qn, cb_cs, cb_inv, cb_tmp, cb_rot_hi, cb_q_prep, IS_SWA, eps_bits);
        if constexpr (PF_SPLIT <= 1u) {
            prep_qk_head_32x32(cb_k_raw, cb_kn, cb_cs, cb_inv, cb_tmp, cb_rot_hi, cb_k_prep, IS_SWA, eps_bits);
        }

        if constexpr (IS_SWA != 0u) {
            UNPACK((ckernel::unpacker::wait_for_idle()));
            cb_pop_front(cb_cs, 4u);
        }

        if constexpr (KV_MODE == 4u) {
            cb_wait_front(cb_q_prep, 4u);
            UNPACK((ckernel::unpacker::wait_for_idle()));
            reconfig_full_operand(cb_fwht, cb_q_prep);
            matmul_init(cb_q_prep, cb_fwht, 0u);
            tile_regs_acquire();
            for (uint32_t d = 0u; d < 4u; ++d) {
                matmul_tiles(cb_q_prep, cb_fwht, d, 0u, d);
            }
            tile_regs_commit();
            tile_regs_wait();
            UNPACK((ckernel::unpacker::wait_for_idle()));
            cb_pop_front(cb_q_prep, 4u);
            cb_reserve_back(cb_q_prep, 4u);
            for (uint32_t d = 0u; d < 4u; ++d) {
                pack_tile(d, cb_q_prep);
            }
            cb_push_back(cb_q_prep, 4u);
            tile_regs_release();

            if constexpr (PF_SPLIT <= 1u) {
                cb_wait_front(cb_k_prep, 4u);
                UNPACK((ckernel::unpacker::wait_for_idle()));
                reconfig_full_operand(cb_fwht, cb_k_prep);
                matmul_init(cb_k_prep, cb_fwht, 0u);
                tile_regs_acquire();
                for (uint32_t d = 0u; d < 4u; ++d) {
                    matmul_tiles(cb_k_prep, cb_fwht, d, 0u, d);
                }
                tile_regs_commit();
                tile_regs_wait();
                UNPACK((ckernel::unpacker::wait_for_idle()));
                cb_pop_front(cb_k_prep, 4u);
                cb_reserve_back(cb_k_prep, 4u);
                for (uint32_t d = 0u; d < 4u; ++d) {
                    pack_tile(d, cb_k_prep);
                }
                cb_push_back(cb_k_prep, 4u);
                tile_regs_release();

                UNPACK((ckernel::unpacker::wait_for_idle()));
                reconfig_full_operand(cb_fwht, cb_v_raw);
                matmul_init(cb_v_raw, cb_fwht, 0u);
                tile_regs_acquire();
                for (uint32_t d = 0u; d < 4u; ++d) {
                    matmul_tiles(cb_v_raw, cb_fwht, d, 0u, d);
                }
                tile_regs_commit();
                tile_regs_wait();
                UNPACK((ckernel::unpacker::wait_for_idle()));
                cb_pop_front(cb_v_raw, 4u);
                cb_reserve_back(cb_v_prep, 4u);
                for (uint32_t d = 0u; d < 4u; ++d) {
                    pack_tile(d, cb_v_prep);
                }
                cb_push_back(cb_v_prep, 4u);
                tile_regs_release();
            }
        } else if constexpr (PF_SPLIT <= 1u) {
            UNPACK((ckernel::unpacker::wait_for_idle()));
            reconfig_full_operand_srca(cb_v_raw);
            copy_init(cb_v_raw);
            tile_regs_acquire();
            for (uint32_t d = 0u; d < 4u; ++d) {
                copy_tile(cb_v_raw, d, d);
            }
            tile_regs_commit();
            tile_regs_wait();
            UNPACK((ckernel::unpacker::wait_for_idle()));
            cb_pop_front(cb_v_raw, 4u);
            cb_reserve_back(cb_v_prep, 4u);
            for (uint32_t d = 0u; d < 4u; ++d) {
                pack_tile(d, cb_v_prep);
            }
            cb_push_back(cb_v_prep, 4u);
            tile_regs_release();
        }

        cb_wait_front(cb_q_prep, 4u);
        if constexpr (PF_SPLIT <= 1u) {
            cb_wait_front(cb_k_prep, 4u);
            cb_wait_front(cb_v_prep, 4u);
        }

        bool first_blk = true;
        for (uint32_t bi = 0u; bi < n_past_blks; ++bi) {
            cb_wait_front(cb_k_blk, 4u);
            cb_wait_front(cb_v_blk, 4u);
            attend_one_kv_block(cb_q_prep, cb_k_blk, cb_v_blk, cb_mask, cb_p, cb_o_acc, cb_ml, cb_ml_cur, cb_ab, cb_tmp, first_blk);
            UNPACK((ckernel::unpacker::wait_for_idle()));
            cb_pop_front(cb_k_blk, 4u);
            cb_pop_front(cb_v_blk, 4u);
            first_blk = false;
        }

        if constexpr (PF_SPLIT <= 1u) {
            if (is_kv_writer != 0u) {
                pack_reconfig_data_format(cb_k_out);
                pack_init(cb_k_out);
                UNPACK((ckernel::unpacker::wait_for_idle()));
                reconfig_full_operand_srca(cb_k_prep);
                copy_init(cb_k_prep);
                tile_regs_acquire();
                for (uint32_t d = 0u; d < 4u; ++d) {
                    copy_tile(cb_k_prep, d, d);
                }
                tile_regs_commit();
                tile_regs_wait();
                cb_reserve_back(cb_k_out, 4u);
                for (uint32_t d = 0u; d < 4u; ++d) {
                    pack_tile(d, cb_k_out);
                }
                cb_push_back(cb_k_out, 4u);
                tile_regs_release();

                UNPACK((ckernel::unpacker::wait_for_idle()));
                reconfig_full_operand_srca(cb_v_prep);
                copy_init(cb_v_prep);
                tile_regs_acquire();
                for (uint32_t d = 0u; d < 4u; ++d) {
                    copy_tile(cb_v_prep, d, d);
                }
                tile_regs_commit();
                tile_regs_wait();
                cb_reserve_back(cb_v_out, 4u);
                for (uint32_t d = 0u; d < 4u; ++d) {
                    pack_tile(d, cb_v_out);
                }
                cb_push_back(cb_v_out, 4u);
                tile_regs_release();

                pack_reconfig_data_format(cb_out);
                pack_init(cb_out);
            }

            attend_one_kv_block(cb_q_prep, cb_k_prep, cb_v_prep, cb_mask, cb_p, cb_o_acc, cb_ml, cb_ml_cur, cb_ab, cb_tmp, first_blk);
            UNPACK((ckernel::unpacker::wait_for_idle()));
            cb_pop_front(cb_k_prep, 4u);
            cb_pop_front(cb_v_prep, 4u);
        }
        UNPACK((ckernel::unpacker::wait_for_idle()));
        cb_pop_front(cb_q_prep, 4u);

        cb_wait_front(cb_o_acc, 4u);
        cb_wait_front(cb_ml, 2u);

        if constexpr (KV_MODE == 4u) {
            cb_reserve_back(cb_tmp, 4u);
            for (uint32_t d = 0u; d < 4u; ++d) {
                UNPACK((ckernel::unpacker::wait_for_idle()));
                reconfig_full_operand_srca(cb_o_acc);
                copy_init(cb_o_acc);
                tile_regs_acquire();
                copy_tile(cb_o_acc, d, 0u);
                copy_tile(cb_ml, 1u, 1u);
                MATH((ma_invl_only_32x32()));
                tile_regs_commit();
                tile_regs_wait();
                pack_tile(0u, cb_tmp);
                tile_regs_release();
            }
            cb_push_back(cb_tmp, 4u);
            UNPACK((ckernel::unpacker::wait_for_idle()));
            cb_pop_front(cb_o_acc, 4u);
            cb_pop_front(cb_ml, 2u);

            cb_wait_front(cb_tmp, 4u);
            UNPACK((ckernel::unpacker::wait_for_idle()));
            reconfig_full_operand(cb_fwht, cb_tmp);
            matmul_init(cb_tmp, cb_fwht, 0u);
            tile_regs_acquire();
            for (uint32_t d = 0u; d < 4u; ++d) {
                matmul_tiles(cb_tmp, cb_fwht, d, 1u, d);
            }
            tile_regs_commit();
            tile_regs_wait();
            UNPACK((ckernel::unpacker::wait_for_idle()));
            cb_pop_front(cb_tmp, 4u);
            cb_reserve_back(cb_tmp, 4u);
            for (uint32_t d = 0u; d < 4u; ++d) {
                pack_tile(d, cb_tmp);
            }
            cb_push_back(cb_tmp, 4u);
            tile_regs_release();

            cb_wait_front(cb_tmp, 4u);
            cb_reserve_back(cb_out, 4u);
            for (uint32_t d = 0u; d < 4u; ++d) {
                UNPACK((ckernel::unpacker::wait_for_idle()));
                reconfig_full_operand_srca(cb_tmp);
                copy_init(cb_tmp);
                tile_regs_acquire();
                copy_tile(cb_tmp, d, 0u);
                copy_tile(cb_gate, d, 1u);
                MATH((ma_sigmoid_mul_32x32()));
                tile_regs_commit();
                tile_regs_wait();
                pack_tile(0u, cb_out);
                tile_regs_release();
            }
            cb_push_back(cb_out, 4u);
            UNPACK((ckernel::unpacker::wait_for_idle()));
            cb_pop_front(cb_tmp, 4u);
            cb_pop_front(cb_gate, 4u);
        } else {
            cb_reserve_back(cb_out, 4u);
            for (uint32_t d = 0u; d < 4u; ++d) {
                UNPACK((ckernel::unpacker::wait_for_idle()));
                reconfig_full_operand_srca(cb_o_acc);
                copy_init(cb_o_acc);
                tile_regs_acquire();
                copy_tile(cb_o_acc, d, 0u);
                copy_tile(cb_ml, 1u, 1u);
                copy_tile(cb_gate, d, 2u);
                MATH((ma_invl_gate_32x32()));
                tile_regs_commit();
                tile_regs_wait();
                pack_tile(0u, cb_out);
                tile_regs_release();
            }
            cb_push_back(cb_out, 4u);
            UNPACK((ckernel::unpacker::wait_for_idle()));
            cb_pop_front(cb_o_acc, 4u);
            cb_pop_front(cb_ml, 2u);
            cb_pop_front(cb_gate, 4u);
        }
    }

    UNPACK((ckernel::unpacker::wait_for_idle()));
    cb_pop_front(cb_qn, 4u);
    if constexpr (PF_SPLIT <= 1u) {
        cb_pop_front(cb_kn, 4u);
    }
    if constexpr (KV_MODE == 4u) {
        cb_pop_front(cb_fwht, 2u);
    }
}
