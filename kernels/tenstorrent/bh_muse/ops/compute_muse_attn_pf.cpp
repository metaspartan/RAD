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

FORCE_INLINE void mapfc_fence(uint32_t addr) {
    const uint32_t v = *reinterpret_cast<const volatile uint32_t*>(addr);
    asm volatile("addi zero, %0, 0" :: "r"(v) : "memory");
}

#ifdef TRISC_MATH
sfpi_inline sfpi::vFloat mapf_f32_load(uint32_t tile, uint32_t i) {
    return sfpi::dst_reg[(tile << 5) + i].mode<sfpi::DataLayout::F32>();
}

sfpi_inline void mapf_f32_store(uint32_t tile, uint32_t i, sfpi::vFloat x) {
    sfpi::dst_reg[(tile << 5) + i].mode<sfpi::DataLayout::F32>() = x;
}

sfpi_inline sfpi::vFloat mapf_sum_across8(sfpi::vFloat x) {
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

sfpi_inline sfpi::vFloat mapf_inverse_root(sfpi::vFloat x) {
    sfpi::vFloat y = sfpi::as<sfpi::vFloat>(sfpi::vInt(0x5f1110a0) - sfpi::as<sfpi::vInt>(sfpi::as<sfpi::vUInt>(x) >> 1));
    sfpi::vFloat c = x * y;
    c = c * -y;
    y = y * (2.2825186f + c * (2.2533049f + c));
    c = x * y;
    c = 1.0f - c * y;
    return y * (c * 0.5f) + y;
}

sfpi_inline sfpi::vFloat mapf_fast_exp_neg(sfpi::vFloat x) {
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

sfpi_inline sfpi::vFloat mapf_fast_exp_scaled(sfpi::vFloat s) {
    sfpi::vFloat z = s * 0.127517456f;
    v_if (z < -125.0f) {
        z = -125.0f;
    }
    v_endif;
    v_if (z > 125.0f) {
        z = 125.0f;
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
    v_if (z < -124.0f) {
        res = 0.0f;
    }
    v_endif;
    return res;
}

static inline void mapf_sfpu_begin() {
    ckernel::addr_mod_t{.srca = {.incr = 0}, .srcb = {.incr = 0}, .dest = {.incr = 0}}.set(ckernel::ADDR_MOD_3);
    ckernel::addr_mod_t{.srca = {.incr = 0}, .srcb = {.incr = 0}, .dest = {.incr = 0}}.set(ckernel::ADDR_MOD_7);
    TTI_SETRWC(p_setrwc::CLR_NONE, 0, 0, 0, 0, p_setrwc::SET_D);
    _llk_math_eltwise_sfpu_start_(0);
    TTI_SFPLOADI(0, sfpi::SFPLOADI_MOD0_FLOATB, 0xbf80);
    TTI_SFPCONFIG(0, 11, 0);
}

static __attribute__((noinline)) void mapf_rmsnorm4_inv_32x32(uint32_t eps_bits) {
    const float eps = __builtin_bit_cast(float, eps_bits);
    mapf_sfpu_begin();
    for (uint32_t g = 0u; g < 8u; ++g) {
        sfpi::vFloat sum = 0.0f;
#pragma GCC unroll 4
        for (uint32_t t = 0u; t < 4u; ++t) {
            sum += mapf_f32_load(t, 0u);
            sum += mapf_f32_load(t, 1u);
            sum += mapf_f32_load(t, 8u);
            sum += mapf_f32_load(t, 9u);
        }
        const sfpi::vFloat inv = mapf_inverse_root(mapf_sum_across8(sum) * 0.0078125f + eps);
        mapf_f32_store(0u, 0u, inv);
        mapf_f32_store(0u, 1u, inv);
        mapf_f32_store(0u, 8u, inv);
        mapf_f32_store(0u, 9u, inv);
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

static __attribute__((noinline)) void mapf_rope_rot_32x32() {
    mapf_sfpu_begin();
    const uint32_t off[4] = {0u, 1u, 8u, 9u};
    for (uint32_t g = 0u; g < 8u; ++g) {
#pragma GCC unroll 4
        for (uint32_t k = 0u; k < 4u; ++k) {
            const uint32_t o = off[k];
            const sfpi::vFloat x = mapf_f32_load(0u, o);
            const sfpi::vFloat y = mapf_f32_load(1u, o);
            const sfpi::vFloat c = mapf_f32_load(2u, o);
            const sfpi::vFloat s = mapf_f32_load(3u, o);
            const sfpi::vFloat ys = y * s;
            const sfpi::vFloat r0 = x * c - ys;
            mapf_f32_store(0u, o, r0);
            const sfpi::vFloat yc = y * c;
            const sfpi::vFloat r1 = x * s + yc;
            mapf_f32_store(1u, o, r1);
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

template <uint32_t MASK_MODE>
static __attribute__((noinline)) void mapf_exp_mask_4_32x32() {
    mapf_sfpu_begin();
    const uint32_t off[4] = {0u, 1u, 8u, 9u};
    for (uint32_t g = 0u; g < 8u; ++g) {
#pragma GCC unroll 4
        for (uint32_t k = 0u; k < 4u; ++k) {
            const uint32_t o = off[k];
            const int32_t after = static_cast<int32_t>(g << 2) - static_cast<int32_t>((k >> 1) << 4) - static_cast<int32_t>(k & 1u);
#pragma GCC unroll 4
            for (uint32_t t = 0u; t < 4u; ++t) {
                sfpi::vFloat p = mapf_fast_exp_scaled(mapf_f32_load(t, o));
                if constexpr (MASK_MODE == 1u) {
                    const sfpi::vInt diag = (sfpi::vConstTileId & 14) - sfpi::as<sfpi::vInt>(sfpi::as<sfpi::vUInt>(sfpi::vConstTileId) >> 4);
                    v_if (diag > after) {
                        p = 0.0f;
                    }
                    v_endif;
                } else if constexpr (MASK_MODE == 2u) {
                    const sfpi::vInt diag = (sfpi::vConstTileId & 14) - sfpi::as<sfpi::vInt>(sfpi::as<sfpi::vUInt>(sfpi::vConstTileId) >> 4);
                    v_if (diag <= after) {
                        p = 0.0f;
                    }
                    v_endif;
                }
                mapf_f32_store(t, o, p);
            }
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

static __attribute__((noinline)) void mapf_div_rowsum_32x32() {
    mapf_sfpu_begin();
    const uint32_t off[4] = {0u, 1u, 8u, 9u};
    for (uint32_t g = 0u; g < 8u; ++g) {
        sfpi::vFloat l_val = mapf_f32_load(1u, 0u) + mapf_f32_load(1u, 1u) + mapf_f32_load(1u, 8u) + mapf_f32_load(1u, 9u);
        l_val = mapf_sum_across8(l_val);
        sfpi::vFloat inv_l = 0.0f;
        v_if (l_val > 1e-30f) {
            sfpi::vFloat rl = sfpi::approx_recip(l_val);
            rl = rl * (2.0f - l_val * rl);
            rl = rl * (2.0f - l_val * rl);
            inv_l = rl;
        }
        v_endif;
#pragma GCC unroll 4
        for (uint32_t k = 0u; k < 4u; ++k) {
            const uint32_t o = off[k];
            mapf_f32_store(0u, o, mapf_f32_load(0u, o) * inv_l);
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

static __attribute__((noinline)) void mapf_sigmoid_mul_32x32() {
    mapf_sfpu_begin();
    const uint32_t off[4] = {0u, 1u, 8u, 9u};
    for (uint32_t g = 0u; g < 8u; ++g) {
#pragma GCC unroll 4
        for (uint32_t k = 0u; k < 4u; ++k) {
            const uint32_t o = off[k];
            const sfpi::vFloat o0 = mapf_f32_load(0u, o);
            const sfpi::vFloat gx = mapf_f32_load(1u, o);
            const sfpi::vFloat e = mapf_fast_exp_neg(-sfpi::abs(gx));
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
            mapf_f32_store(0u, o, o0 * sig);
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
    constexpr uint32_t OUT_IS_BFP8 = get_compile_time_arg_val(2);
    const uint32_t eps_bits = get_common_arg_val<uint32_t>(0);
    const uint32_t sync_l1_addr = get_common_arg_val<uint32_t>(1);
    const uint32_t mt_total = get_common_arg_val<uint32_t>(2);
    const uint32_t rect_w = get_common_arg_val<uint32_t>(3);
    const uint32_t n_workers = get_common_arg_val<uint32_t>(4);

    const uint32_t cid = get_absolute_logical_y() * rect_w + get_absolute_logical_x();
    const uint32_t total_jobs = mt_total * 4u;
    if (cid >= n_workers || cid >= total_jobs) {
        return;
    }

    constexpr tt::CBIndex cb_q_raw = tt::CBIndex::c_0;
    constexpr tt::CBIndex cb_gate = tt::CBIndex::c_1;
    constexpr tt::CBIndex cb_qn = tt::CBIndex::c_2;
    constexpr tt::CBIndex cb_cs = tt::CBIndex::c_3;
    constexpr tt::CBIndex cb_fwht = tt::CBIndex::c_4;
    constexpr tt::CBIndex cb_k_blk = tt::CBIndex::c_5;
    constexpr tt::CBIndex cb_v_blk = tt::CBIndex::c_6;
    constexpr tt::CBIndex cb_q_prep = tt::CBIndex::c_8;
    constexpr tt::CBIndex cb_k_dec = tt::CBIndex::c_9;
    constexpr tt::CBIndex cb_v_dec = tt::CBIndex::c_10;
    constexpr tt::CBIndex cb_p_all = tt::CBIndex::c_11;
    constexpr tt::CBIndex cb_l_all = tt::CBIndex::c_12;
    constexpr tt::CBIndex cb_o_all = tt::CBIndex::c_15;
    constexpr tt::CBIndex cb_out = tt::CBIndex::c_16;
    constexpr tt::CBIndex cb_inv = tt::CBIndex::c_24;
    constexpr tt::CBIndex cb_tmp = tt::CBIndex::c_25;
    constexpr tt::CBIndex cb_rot_hi = tt::CBIndex::c_26;

    compute_kernel_hw_startup<SrcOrder::Reverse>(cb_q_raw, cb_qn, cb_out);
    MATH((ckernel::llk_math_sfpu_init_once()));

    cb_wait_front(cb_qn, 4u);
    if constexpr (KV_MODE == 4u) {
        cb_wait_front(cb_fwht, 2u);
    }

    volatile uint32_t* sp = reinterpret_cast<volatile uint32_t*>(sync_l1_addr);
    uint32_t seq_tag = 0u;

    for (uint32_t job = cid; job < total_jobs; job += n_workers) {
        ++seq_tag;
        const uint32_t want = 0x80000000u | seq_tag;
        uint32_t v = 0u;
        do {
            asm volatile("fence" ::: "memory");
            v = sp[0];
        } while (v != want);
        asm volatile("fence" ::: "memory");
        const uint32_t n_blks = sp[1];
        const uint32_t swa_cut_first = sp[2];
        UNPACK(sp[16] = want);
        UNPACK(mapfc_fence(sync_l1_addr + 64u));
        MATH(sp[32] = want);
        MATH(mapfc_fence(sync_l1_addr + 128u));
        PACK(sp[48] = want);
        PACK(mapfc_fence(sync_l1_addr + 192u));

        pack_reconfig_l1_acc(0u);
        pack_reconfig_data_format(cb_q_prep);
        if constexpr (OUT_IS_BFP8 != 0u) {
            pack_init(cb_q_prep);
        }

        cb_wait_front(cb_q_raw, 32u);
        if constexpr (IS_SWA != 0u) {
            cb_wait_front(cb_cs, 4u);
        }

        cb_reserve_back(cb_q_prep, 32u);
        for (uint32_t qh = 0u; qh < 8u; ++qh) {
            const uint32_t qb = qh << 2;
            UNPACK((ckernel::unpacker::wait_for_idle()));
            reconfig_full_operand(cb_q_raw, cb_q_raw);
            mul_init(cb_q_raw, cb_q_raw);
            tile_regs_acquire();
            for (uint32_t d = 0u; d < 4u; ++d) {
                mul_tiles(cb_q_raw, cb_q_raw, qb + d, qb + d, d);
            }
            MATH((mapf_rmsnorm4_inv_32x32(eps_bits)));
            tile_regs_commit();
            tile_regs_wait();
            cb_reserve_back(cb_inv, 1u);
            pack_tile(0u, cb_inv);
            cb_push_back(cb_inv, 1u);
            tile_regs_release();

            cb_wait_front(cb_inv, 1u);
            UNPACK((ckernel::unpacker::wait_for_idle()));
            reconfig_full_operand(cb_q_raw, cb_inv);
            mul_init(cb_q_raw, cb_inv);
            tile_regs_acquire();
            for (uint32_t d = 0u; d < 4u; ++d) {
                mul_tiles(cb_q_raw, cb_inv, qb + d, 0u, d);
            }
            tile_regs_commit();
            tile_regs_wait();
            UNPACK((ckernel::unpacker::wait_for_idle()));
            cb_pop_front(cb_inv, 1u);
            cb_reserve_back(cb_tmp, 4u);
            for (uint32_t d = 0u; d < 4u; ++d) {
                pack_tile(d, cb_tmp);
            }
            cb_push_back(cb_tmp, 4u);
            tile_regs_release();

            cb_wait_front(cb_tmp, 4u);
            UNPACK((ckernel::unpacker::wait_for_idle()));
            reconfig_full_operand(cb_tmp, cb_qn);
            mul_init(cb_tmp, cb_qn);
            tile_regs_acquire();
            for (uint32_t d = 0u; d < 4u; ++d) {
                mul_tiles(cb_tmp, cb_qn, d, d, d);
            }
            tile_regs_commit();
            tile_regs_wait();
            UNPACK((ckernel::unpacker::wait_for_idle()));
            cb_pop_front(cb_tmp, 4u);

            if constexpr (IS_SWA == 0u) {
                for (uint32_t d = 0u; d < 4u; ++d) {
                    pack_tile(d, cb_q_prep);
                }
                tile_regs_release();
            } else {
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
                MATH((mapf_rope_rot_32x32()));
                tile_regs_commit();
                tile_regs_wait();
                cb_reserve_back(cb_rot_hi, 2u);
                pack_tile(0u, cb_q_prep);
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
                MATH((mapf_rope_rot_32x32()));
                tile_regs_commit();
                tile_regs_wait();
                pack_tile(0u, cb_q_prep);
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
                pack_tile(0u, cb_q_prep);
                pack_tile(1u, cb_q_prep);
                tile_regs_release();
                UNPACK((ckernel::unpacker::wait_for_idle()));
                cb_pop_front(cb_rot_hi, 2u);
            }
        }
        cb_push_back(cb_q_prep, 32u);
        UNPACK((ckernel::unpacker::wait_for_idle()));
        cb_pop_front(cb_q_raw, 32u);
        if constexpr (IS_SWA != 0u) {
            cb_pop_front(cb_cs, 4u);
        }

        cb_wait_front(cb_q_prep, 32u);
        cb_reserve_back(cb_l_all, 8u);
        cb_reserve_back(cb_o_all, 32u);

        for (uint32_t bi = 0u; bi < n_blks; ++bi) {
            const bool first_blk = (bi == 0u);
            const uint32_t mask_mode = (bi + 1u == n_blks) ? 1u : ((first_blk && swa_cut_first != 0u) ? 2u : 0u);
            cb_wait_front(cb_k_blk, 4u);
            cb_wait_front(cb_v_blk, 4u);

            constexpr tt::CBIndex cb_k_use = (KV_MODE == 4u) ? cb_k_dec : cb_k_blk;
            constexpr tt::CBIndex cb_v_use = (KV_MODE == 4u) ? cb_v_dec : cb_v_blk;
            if constexpr (KV_MODE == 4u) {
                pack_reconfig_l1_acc(0u);
                pack_reconfig_data_format(cb_k_dec);
                UNPACK((ckernel::unpacker::wait_for_idle()));
                reconfig_full_operand(cb_fwht, cb_k_blk);
                matmul_init(cb_k_blk, cb_fwht, 0u);
                tile_regs_acquire();
                for (uint32_t d = 0u; d < 4u; ++d) {
                    matmul_tiles(cb_k_blk, cb_fwht, d, 1u, d);
                }
                tile_regs_commit();
                tile_regs_wait();
                cb_reserve_back(cb_k_dec, 4u);
                for (uint32_t d = 0u; d < 4u; ++d) {
                    pack_tile(d, cb_k_dec);
                }
                cb_push_back(cb_k_dec, 4u);
                tile_regs_release();

                UNPACK((ckernel::unpacker::wait_for_idle()));
                reconfig_full_operand(cb_fwht, cb_v_blk);
                matmul_init(cb_v_blk, cb_fwht, 0u);
                tile_regs_acquire();
                for (uint32_t d = 0u; d < 4u; ++d) {
                    matmul_tiles(cb_v_blk, cb_fwht, d, 1u, d);
                }
                tile_regs_commit();
                tile_regs_wait();
                cb_reserve_back(cb_v_dec, 4u);
                for (uint32_t d = 0u; d < 4u; ++d) {
                    pack_tile(d, cb_v_dec);
                }
                cb_push_back(cb_v_dec, 4u);
                tile_regs_release();

                UNPACK((ckernel::unpacker::wait_for_idle()));
                cb_pop_front(cb_k_blk, 4u);
                cb_pop_front(cb_v_blk, 4u);
                cb_wait_front(cb_k_dec, 4u);
                cb_wait_front(cb_v_dec, 4u);
            }

            UNPACK((ckernel::unpacker::wait_for_idle()));
            reconfig_full_operand(cb_k_use, cb_q_prep);
            cb_reserve_back(cb_p_all, 8u);
            for (uint32_t grp = 0u; grp < 2u; ++grp) {
                UNPACK((ckernel::unpacker::wait_for_idle()));
                matmul_init(cb_q_prep, cb_k_use, 1u);
                tile_regs_acquire();
                for (uint32_t q = 0u; q < 4u; ++q) {
                    uint32_t qb = ((grp << 2) + q) << 2;
                    for (uint32_t d = 0u; d < 4u; ++d) {
                        matmul_tiles(cb_q_prep, cb_k_use, qb + d, d, q);
                    }
                }
                if (mask_mode == 0u) {
                    MATH((mapf_exp_mask_4_32x32<0u>()));
                } else if (mask_mode == 1u) {
                    MATH((mapf_exp_mask_4_32x32<1u>()));
                } else {
                    MATH((mapf_exp_mask_4_32x32<2u>()));
                }
                tile_regs_commit();
                tile_regs_wait();
                pack_reconfig_l1_acc(0u);
                pack_reconfig_data_format(cb_p_all);
                for (uint32_t q = 0u; q < 4u; ++q) {
                    pack_tile<true>(q, cb_p_all, (grp << 2) + q);
                }
                pack_reconfig_data_format(cb_l_all);
                pack_reconfig_l1_acc(first_blk ? 0u : 1u);
                for (uint32_t q = 0u; q < 4u; ++q) {
                    pack_tile<true>(q, cb_l_all, (grp << 2) + q);
                }
                tile_regs_release();
            }
            cb_push_back(cb_p_all, 8u);
            UNPACK((ckernel::unpacker::wait_for_idle()));
            cb_pop_front(cb_k_use, 4u);

            cb_wait_front(cb_p_all, 8u);
            UNPACK((ckernel::unpacker::wait_for_idle()));
            reconfig_full_operand(cb_v_use, cb_p_all);
            matmul_init(cb_p_all, cb_v_use, 0u);
            pack_reconfig_data_format(cb_o_all);
            pack_reconfig_l1_acc(first_blk ? 0u : 1u);
            for (uint32_t qh = 0u; qh < 8u; ++qh) {
                tile_regs_acquire();
                for (uint32_t d = 0u; d < 4u; ++d) {
                    matmul_tiles(cb_p_all, cb_v_use, qh, d, d);
                }
                tile_regs_commit();
                tile_regs_wait();
                for (uint32_t d = 0u; d < 4u; ++d) {
                    pack_tile<true>(d, cb_o_all, (qh << 2) + d);
                }
                tile_regs_release();
            }
            UNPACK((ckernel::unpacker::wait_for_idle()));
            cb_pop_front(cb_p_all, 8u);
            cb_pop_front(cb_v_use, 4u);
        }

        cb_push_back(cb_l_all, 8u);
        cb_push_back(cb_o_all, 32u);
        UNPACK((ckernel::unpacker::wait_for_idle()));
        cb_pop_front(cb_q_prep, 32u);

        pack_reconfig_l1_acc(0u);
        pack_reconfig_data_format(cb_q_prep);
        if constexpr (OUT_IS_BFP8 != 0u) {
            pack_init(cb_q_prep);
        }
        cb_wait_front(cb_o_all, 32u);
        cb_wait_front(cb_l_all, 8u);
        UNPACK((ckernel::unpacker::wait_for_idle()));
        reconfig_full_operand_srca(cb_o_all);
        cb_reserve_back(cb_q_prep, 32u);
        for (uint32_t qh = 0u; qh < 8u; ++qh) {
            uint32_t ob = qh << 2;
            for (uint32_t d = 0u; d < 4u; ++d) {
                UNPACK((ckernel::unpacker::wait_for_idle()));
                copy_init(cb_o_all);
                tile_regs_acquire();
                copy_tile(cb_o_all, ob + d, 0u);
                copy_tile(cb_l_all, qh, 1u);
                MATH((mapf_div_rowsum_32x32()));
                tile_regs_commit();
                tile_regs_wait();
                pack_tile(0u, cb_q_prep);
                tile_regs_release();
            }
        }
        cb_push_back(cb_q_prep, 32u);
        UNPACK((ckernel::unpacker::wait_for_idle()));
        cb_pop_front(cb_o_all, 32u);
        cb_pop_front(cb_l_all, 8u);

        cb_wait_front(cb_q_prep, 32u);
        cb_wait_front(cb_gate, 32u);
        UNPACK((ckernel::unpacker::wait_for_idle()));
        reconfig_full_operand_srca(cb_q_prep);
        pack_reconfig_data_format(cb_out);
        if constexpr (OUT_IS_BFP8 != 0u) {
            pack_init(cb_out);
        }
        cb_reserve_back(cb_out, 32u);
        for (uint32_t t = 0u; t < 32u; ++t) {
            UNPACK((ckernel::unpacker::wait_for_idle()));
            copy_init(cb_q_prep);
            tile_regs_acquire();
            copy_tile(cb_q_prep, t, 0u);
            copy_tile(cb_gate, t, 1u);
            MATH((mapf_sigmoid_mul_32x32()));
            tile_regs_commit();
            tile_regs_wait();
            pack_tile(0u, cb_out);
            tile_regs_release();
        }
        UNPACK((ckernel::unpacker::wait_for_idle()));
        cb_pop_front(cb_q_prep, 32u);
        cb_pop_front(cb_gate, 32u);
        cb_push_back(cb_out, 32u);
    }

    UNPACK((ckernel::unpacker::wait_for_idle()));
    cb_pop_front(cb_qn, 4u);
    if constexpr (KV_MODE == 4u) {
        cb_pop_front(cb_fwht, 2u);
    }
}
