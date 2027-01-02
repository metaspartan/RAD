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
sfpi_inline sfpi::vFloat mkp_f32_load(uint32_t tile, uint32_t i) {
    return sfpi::dst_reg[(tile << 5) + i].mode<sfpi::DataLayout::F32>();
}

sfpi_inline void mkp_f32_store(uint32_t tile, uint32_t i, sfpi::vFloat x) {
    sfpi::dst_reg[(tile << 5) + i].mode<sfpi::DataLayout::F32>() = x;
}

sfpi_inline sfpi::vFloat mkp_sum_across8(sfpi::vFloat x) {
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

sfpi_inline sfpi::vFloat mkp_inverse_root(sfpi::vFloat x) {
    sfpi::vFloat y = sfpi::as<sfpi::vFloat>(sfpi::vInt(0x5f1110a0) - sfpi::as<sfpi::vInt>(sfpi::as<sfpi::vUInt>(x) >> 1));
    sfpi::vFloat c = x * y;
    c = c * -y;
    y = y * (2.2825186f + c * (2.2533049f + c));
    c = x * y;
    c = 1.0f - c * y;
    return y * (c * 0.5f) + y;
}

static inline void mkp_sfpu_begin() {
    ckernel::addr_mod_t{.srca = {.incr = 0}, .srcb = {.incr = 0}, .dest = {.incr = 0}}.set(ckernel::ADDR_MOD_3);
    ckernel::addr_mod_t{.srca = {.incr = 0}, .srcb = {.incr = 0}, .dest = {.incr = 0}}.set(ckernel::ADDR_MOD_7);
    TTI_SETRWC(p_setrwc::CLR_NONE, 0, 0, 0, 0, p_setrwc::SET_D);
    _llk_math_eltwise_sfpu_start_(0);
    TTI_SFPLOADI(0, sfpi::SFPLOADI_MOD0_FLOATB, 0xbf80);
    TTI_SFPCONFIG(0, 11, 0);
}

static __attribute__((noinline)) void mkp_rmsnorm4_inv_32x32(uint32_t eps_bits) {
    const float eps = __builtin_bit_cast(float, eps_bits);
    mkp_sfpu_begin();
    for (uint32_t g = 0u; g < 8u; ++g) {
        sfpi::vFloat sum = 0.0f;
#pragma GCC unroll 4
        for (uint32_t t = 0u; t < 4u; ++t) {
            sum += mkp_f32_load(t, 0u);
            sum += mkp_f32_load(t, 1u);
            sum += mkp_f32_load(t, 8u);
            sum += mkp_f32_load(t, 9u);
        }
        const sfpi::vFloat inv = mkp_inverse_root(mkp_sum_across8(sum) * 0.0078125f + eps);
        mkp_f32_store(0u, 0u, inv);
        mkp_f32_store(0u, 1u, inv);
        mkp_f32_store(0u, 8u, inv);
        mkp_f32_store(0u, 9u, inv);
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

static __attribute__((noinline)) void mkp_rope_rot_32x32() {
    mkp_sfpu_begin();
    const uint32_t off[4] = {0u, 1u, 8u, 9u};
    for (uint32_t g = 0u; g < 8u; ++g) {
#pragma GCC unroll 4
        for (uint32_t k = 0u; k < 4u; ++k) {
            const uint32_t o = off[k];
            const sfpi::vFloat x = mkp_f32_load(0u, o);
            const sfpi::vFloat y = mkp_f32_load(1u, o);
            const sfpi::vFloat c = mkp_f32_load(2u, o);
            const sfpi::vFloat s = mkp_f32_load(3u, o);
            const sfpi::vFloat ys = y * s;
            const sfpi::vFloat r0 = x * c - ys;
            mkp_f32_store(0u, o, r0);
            const sfpi::vFloat yc = y * c;
            const sfpi::vFloat r1 = x * s + yc;
            mkp_f32_store(1u, o, r1);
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

}

void kernel_main() {
    constexpr uint32_t IS_SWA = get_compile_time_arg_val(0);
    constexpr uint32_t KV_MODE = get_compile_time_arg_val(1);
    const uint32_t eps_bits = get_common_arg_val<uint32_t>(0);
    const uint32_t mt_total = get_common_arg_val<uint32_t>(1);
    const uint32_t rect_w = get_common_arg_val<uint32_t>(2);
    const uint32_t n_workers = get_common_arg_val<uint32_t>(3);

    const uint32_t cid = get_absolute_logical_y() * rect_w + get_absolute_logical_x();
    const uint32_t total_jobs = mt_total * 2u;
    if (cid >= n_workers || cid >= total_jobs) {
        return;
    }

    constexpr tt::CBIndex cb_k_raw = tt::CBIndex::c_0;
    constexpr tt::CBIndex cb_v_raw = tt::CBIndex::c_1;
    constexpr tt::CBIndex cb_kn = tt::CBIndex::c_2;
    constexpr tt::CBIndex cb_cs = tt::CBIndex::c_3;
    constexpr tt::CBIndex cb_fwht = tt::CBIndex::c_4;
    constexpr tt::CBIndex cb_inv = tt::CBIndex::c_5;
    constexpr tt::CBIndex cb_k_out = tt::CBIndex::c_16;
    constexpr tt::CBIndex cb_v_out = tt::CBIndex::c_17;
    constexpr tt::CBIndex cb_tmp = tt::CBIndex::c_24;
    constexpr tt::CBIndex cb_rot_hi = tt::CBIndex::c_25;
    constexpr tt::CBIndex cb_k_bf16 = tt::CBIndex::c_26;

    compute_kernel_hw_startup<SrcOrder::Reverse>(cb_k_raw, cb_kn, cb_tmp);
    MATH((ckernel::llk_math_sfpu_init_once()));

    cb_wait_front(cb_kn, 4u);
    if constexpr (KV_MODE == 4u) {
        cb_wait_front(cb_fwht, 2u);
    }

    for (uint32_t job = cid; job < total_jobs; job += n_workers) {
        if constexpr (KV_MODE == 4u) {
            pack_reconfig_data_format(cb_tmp);
            pack_init(cb_tmp);
        }
        cb_wait_front(cb_k_raw, 4u);
        cb_wait_front(cb_v_raw, 4u);
        if constexpr (IS_SWA != 0u) {
            cb_wait_front(cb_cs, 4u);
        }

        UNPACK((ckernel::unpacker::wait_for_idle()));
        reconfig_full_operand(cb_k_raw, cb_k_raw);
        mul_init(cb_k_raw, cb_k_raw);
        tile_regs_acquire();
        for (uint32_t d = 0u; d < 4u; ++d) {
            mul_tiles(cb_k_raw, cb_k_raw, d, d, d);
        }
        MATH((mkp_rmsnorm4_inv_32x32(eps_bits)));
        tile_regs_commit();
        tile_regs_wait();
        cb_reserve_back(cb_inv, 1u);
        pack_tile(0u, cb_inv);
        cb_push_back(cb_inv, 1u);
        tile_regs_release();

        cb_wait_front(cb_inv, 1u);
        UNPACK((ckernel::unpacker::wait_for_idle()));
        reconfig_full_operand(cb_k_raw, cb_inv);
        mul_init(cb_k_raw, cb_inv);
        tile_regs_acquire();
        for (uint32_t d = 0u; d < 4u; ++d) {
            mul_tiles(cb_k_raw, cb_inv, d, 0u, d);
        }
        tile_regs_commit();
        tile_regs_wait();
        UNPACK((ckernel::unpacker::wait_for_idle()));
        cb_pop_front(cb_inv, 1u);
        cb_pop_front(cb_k_raw, 4u);
        cb_reserve_back(cb_tmp, 4u);
        for (uint32_t d = 0u; d < 4u; ++d) {
            pack_tile(d, cb_tmp);
        }
        cb_push_back(cb_tmp, 4u);
        tile_regs_release();

        cb_wait_front(cb_tmp, 4u);
        UNPACK((ckernel::unpacker::wait_for_idle()));
        reconfig_full_operand(cb_tmp, cb_kn);
        mul_init(cb_tmp, cb_kn);
        tile_regs_acquire();
        for (uint32_t d = 0u; d < 4u; ++d) {
            mul_tiles(cb_tmp, cb_kn, d, d, d);
        }
        tile_regs_commit();
        tile_regs_wait();
        UNPACK((ckernel::unpacker::wait_for_idle()));
        cb_pop_front(cb_tmp, 4u);

        if constexpr (IS_SWA != 0u) {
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
            MATH((mkp_rope_rot_32x32()));
            tile_regs_commit();
            tile_regs_wait();
            cb_reserve_back(cb_k_out, 4u);
            cb_reserve_back(cb_rot_hi, 2u);
            pack_tile(0u, cb_k_out);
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
            MATH((mkp_rope_rot_32x32()));
            tile_regs_commit();
            tile_regs_wait();
            pack_tile(0u, cb_k_out);
            pack_tile(1u, cb_rot_hi);
            cb_push_back(cb_rot_hi, 2u);
            tile_regs_release();

            UNPACK((ckernel::unpacker::wait_for_idle()));
            cb_pop_front(cb_tmp, 4u);
            cb_pop_front(cb_cs, 4u);
            cb_wait_front(cb_rot_hi, 2u);
            reconfig_full_operand_srca(cb_rot_hi);
            copy_init(cb_rot_hi);
            tile_regs_acquire();
            copy_tile(cb_rot_hi, 0u, 0u);
            copy_tile(cb_rot_hi, 1u, 1u);
            tile_regs_commit();
            tile_regs_wait();
            pack_tile(0u, cb_k_out);
            pack_tile(1u, cb_k_out);
            cb_push_back(cb_k_out, 4u);
            tile_regs_release();
            UNPACK((ckernel::unpacker::wait_for_idle()));
            cb_pop_front(cb_rot_hi, 2u);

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
            cb_reserve_back(cb_v_out, 4u);
            for (uint32_t d = 0u; d < 4u; ++d) {
                pack_tile(d, cb_v_out);
            }
            cb_push_back(cb_v_out, 4u);
            tile_regs_release();
        } else if constexpr (KV_MODE == 4u) {
            cb_reserve_back(cb_k_bf16, 4u);
            for (uint32_t d = 0u; d < 4u; ++d) {
                pack_tile(d, cb_k_bf16);
            }
            cb_push_back(cb_k_bf16, 4u);
            tile_regs_release();

            pack_reconfig_data_format(cb_k_out);
            pack_init(cb_k_out);

            cb_wait_front(cb_k_bf16, 4u);
            UNPACK((ckernel::unpacker::wait_for_idle()));
            reconfig_full_operand(cb_fwht, cb_k_bf16);
            matmul_init(cb_k_bf16, cb_fwht, 0u);
            tile_regs_acquire();
            for (uint32_t d = 0u; d < 4u; ++d) {
                matmul_tiles(cb_k_bf16, cb_fwht, d, 0u, d);
            }
            tile_regs_commit();
            tile_regs_wait();
            UNPACK((ckernel::unpacker::wait_for_idle()));
            cb_pop_front(cb_k_bf16, 4u);
            cb_reserve_back(cb_k_out, 4u);
            for (uint32_t d = 0u; d < 4u; ++d) {
                pack_tile(d, cb_k_out);
            }
            cb_push_back(cb_k_out, 4u);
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
            cb_reserve_back(cb_v_out, 4u);
            for (uint32_t d = 0u; d < 4u; ++d) {
                pack_tile(d, cb_v_out);
            }
            cb_push_back(cb_v_out, 4u);
            tile_regs_release();
        } else {
            cb_reserve_back(cb_k_out, 4u);
            for (uint32_t d = 0u; d < 4u; ++d) {
                pack_tile(d, cb_k_out);
            }
            cb_push_back(cb_k_out, 4u);
            tile_regs_release();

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
            cb_reserve_back(cb_v_out, 4u);
            for (uint32_t d = 0u; d < 4u; ++d) {
                pack_tile(d, cb_v_out);
            }
            cb_push_back(cb_v_out, 4u);
            tile_regs_release();
        }
    }

    UNPACK((ckernel::unpacker::wait_for_idle()));
    cb_pop_front(cb_kn, 4u);
    if constexpr (KV_MODE == 4u) {
        cb_pop_front(cb_fwht, 2u);
    }
}
