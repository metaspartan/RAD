#include <cstdint>
#include "api/compute/common.h"
#include "api/compute/compute_kernel_api.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/reconfig_data_format.h"
#include "api/compute/eltwise_binary.h"
#include "api/compute/tile_move_copy.h"
#include "api/compute/pack.h"

namespace {

#ifdef TRISC_MATH
sfpi_inline sfpi::vFloat mn_f32_load(uint32_t tile, uint32_t i) {
    return sfpi::dst_reg[(tile << 5) + i].mode<sfpi::DataLayout::F32>();
}

sfpi_inline void mn_f32_store(uint32_t tile, uint32_t i, sfpi::vFloat x) {
    sfpi::dst_reg[(tile << 5) + i].mode<sfpi::DataLayout::F32>() = x;
}

sfpi_inline sfpi::vFloat mn_sum_across8(sfpi::vFloat x) {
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

sfpi_inline sfpi::vFloat mn_inverse_root(sfpi::vFloat x) {
    sfpi::vFloat y = sfpi::as<sfpi::vFloat>(sfpi::vInt(0x5f1110a0) - sfpi::as<sfpi::vInt>(sfpi::as<sfpi::vUInt>(x) >> 1));
    sfpi::vFloat c = x * y;
    c = c * -y;
    y = y * (2.2825186f + c * (2.2533049f + c));
    c = x * y;
    c = 1.0f - c * y;
    return y * (c * 0.5f) + y;
}

static inline void mn_sfpu_begin() {
    ckernel::addr_mod_t{.srca = {.incr = 0}, .srcb = {.incr = 0}, .dest = {.incr = 0}}.set(ckernel::ADDR_MOD_3);
    ckernel::addr_mod_t{.srca = {.incr = 0}, .srcb = {.incr = 0}, .dest = {.incr = 0}}.set(ckernel::ADDR_MOD_7);
    TTI_SETRWC(p_setrwc::CLR_NONE, 0, 0, 0, 0, p_setrwc::SET_D);
    _llk_math_eltwise_sfpu_start_(0);
    TTI_SFPLOADI(0, sfpi::SFPLOADI_MOD0_FLOATB, 0xbf80);
    TTI_SFPCONFIG(0, 11, 0);
}

static __attribute__((noinline)) void mn_sum4_to_dst0_32x32(uint32_t cur) {
    mn_sfpu_begin();
    for (uint32_t g = 0u; g < 8u; ++g) {
        sfpi::vFloat acc = 0.0f;
        for (uint32_t t = 0u; t < cur; ++t) {
            acc += mn_f32_load(t, 0u);
            acc += mn_f32_load(t, 1u);
            acc += mn_f32_load(t, 8u);
            acc += mn_f32_load(t, 9u);
        }
        const sfpi::vFloat s = mn_sum_across8(acc);
        mn_f32_store(0u, 0u, s);
        mn_f32_store(0u, 1u, s);
        mn_f32_store(0u, 8u, s);
        mn_f32_store(0u, 9u, s);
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

static __attribute__((noinline)) void mn_sum4_scalar_to_dst0_32x32(uint32_t cur) {
    mn_sfpu_begin();
    for (uint32_t g = 0u; g < 8u; ++g) {
        sfpi::vFloat s = 0.0f;
        for (uint32_t t = 0u; t < cur; ++t) {
            s += mn_f32_load(t, 0u);
        }
        mn_f32_store(0u, 0u, s);
        mn_f32_store(0u, 1u, s);
        mn_f32_store(0u, 8u, s);
        mn_f32_store(0u, 9u, s);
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

static __attribute__((noinline)) void mn_sum4_scalar_finalize_inv_rms_32x32(uint32_t cur, uint32_t inv_dim_bits, uint32_t eps_bits) {
    const float inv_dim = __builtin_bit_cast(float, inv_dim_bits);
    const float eps = __builtin_bit_cast(float, eps_bits);
    mn_sfpu_begin();
    for (uint32_t g = 0u; g < 8u; ++g) {
        sfpi::vFloat s = 0.0f;
        for (uint32_t t = 0u; t < cur; ++t) {
            s += mn_f32_load(t, 0u);
        }
        const sfpi::vFloat inv = mn_inverse_root(s * inv_dim + eps);
        mn_f32_store(0u, 0u, inv);
        mn_f32_store(0u, 1u, inv);
        mn_f32_store(0u, 8u, inv);
        mn_f32_store(0u, 9u, inv);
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

static inline void mn_cb_reset(tt::CBIndex cb, uint32_t used, uint32_t cap) {
    if (used < cap) {
        uint32_t pad = cap - used;
        cb_reserve_back(cb, pad);
        cb_push_back(cb, pad);
        cb_wait_front(cb, pad);
        cb_pop_front(cb, pad);
    }
}

static inline void mn_cb_align4(tt::CBIndex cb, uint32_t used) {
    uint32_t rem = used & 3u;
    if (rem != 0u) {
        uint32_t pad = 4u - rem;
        cb_reserve_back(cb, pad);
        cb_push_back(cb, pad);
        cb_wait_front(cb, pad);
        cb_pop_front(cb, pad);
    }
}

template <uint32_t N_PARTS>
static __attribute__((noinline)) void compute_inv_rms_row(
    tt::CBIndex cb_in,
    tt::CBIndex cb_part,
    tt::CBIndex cb_acc,
    tt::CBIndex cb_gather,
    tt::CBIndex cb_inv,
    tt::CBIndex cb_inv_bcast,
    uint32_t n_local,
    uint32_t part_id,
    uint32_t inv_dim_bits,
    uint32_t eps_bits
) {
    pack_reconfig_data_format(cb_part);
    pack_init(cb_part);
    UNPACK((ckernel::unpacker::wait_for_idle()));
    reconfig_full_operand(cb_in, cb_in);
    uint32_t pending = 0u;
    for (uint32_t t0 = 0u; t0 < n_local; t0 += 4u) {
        uint32_t cur = (t0 + 4u <= n_local) ? 4u : (n_local - t0);
        UNPACK((ckernel::unpacker::wait_for_idle()));
        mul_init(cb_in, cb_in);
        tile_regs_acquire();
        for (uint32_t j = 0u; j < cur; ++j) {
            mul_tiles(cb_in, cb_in, t0 + j, t0 + j, j);
        }
        MATH((mn_sum4_to_dst0_32x32(cur)));
        tile_regs_commit();
        tile_regs_wait();
        cb_reserve_back(cb_part, 1u);
        pack_tile(0u, cb_part);
        cb_push_back(cb_part, 1u);
        tile_regs_release();
        ++pending;

        if (pending == 4u && (t0 + 4u < n_local)) {
            cb_wait_front(cb_part, 4u);
            UNPACK((ckernel::unpacker::wait_for_idle()));
            reconfig_full_operand_srca(cb_part);
            copy_init(cb_part);
            tile_regs_acquire();
            for (uint32_t j = 0u; j < 4u; ++j) {
                copy_tile(cb_part, j, j);
            }
            MATH((mn_sum4_scalar_to_dst0_32x32(4u)));
            tile_regs_commit();
            tile_regs_wait();
            UNPACK((ckernel::unpacker::wait_for_idle()));
            cb_pop_front(cb_part, 4u);
            cb_reserve_back(cb_part, 1u);
            pack_tile(0u, cb_part);
            cb_push_back(cb_part, 1u);
            tile_regs_release();
            pending = 1u;
            reconfig_full_operand(cb_in, cb_in);
        }
    }

    if constexpr (N_PARTS == 1u) {
        cb_wait_front(cb_part, pending);
        UNPACK((ckernel::unpacker::wait_for_idle()));
        reconfig_full_operand_srca(cb_part);
        copy_init(cb_part);
        pack_reconfig_data_format(cb_inv);
        pack_init(cb_inv);
        tile_regs_acquire();
        for (uint32_t j = 0u; j < pending; ++j) {
            copy_tile(cb_part, j, j);
        }
        MATH((mn_sum4_scalar_finalize_inv_rms_32x32(pending, inv_dim_bits, eps_bits)));
        tile_regs_commit();
        tile_regs_wait();
        UNPACK((ckernel::unpacker::wait_for_idle()));
        cb_pop_front(cb_part, pending);
        mn_cb_align4(cb_part, pending);
        cb_reserve_back(cb_inv, 1u);
        pack_tile(0u, cb_inv);
        cb_push_back(cb_inv, 1u);
        tile_regs_release();
    } else {
        cb_wait_front(cb_part, pending);
        UNPACK((ckernel::unpacker::wait_for_idle()));
        reconfig_full_operand_srca(cb_part);
        copy_init(cb_part);
        pack_reconfig_data_format(cb_acc);
        pack_init(cb_acc);
        tile_regs_acquire();
        for (uint32_t j = 0u; j < pending; ++j) {
            copy_tile(cb_part, j, j);
        }
        if (pending > 1u) {
            MATH((mn_sum4_scalar_to_dst0_32x32(pending)));
        }
        tile_regs_commit();
        tile_regs_wait();
        UNPACK((ckernel::unpacker::wait_for_idle()));
        cb_pop_front(cb_part, pending);
        mn_cb_align4(cb_part, pending);
        cb_reserve_back(cb_acc, 1u);
        pack_tile(0u, cb_acc);
        cb_push_back(cb_acc, 1u);
        tile_regs_release();

        if (part_id == 0u) {
            pack_reconfig_data_format(cb_part);
            pack_init(cb_part);
            cb_wait_front(cb_gather, N_PARTS);
            uint32_t n_groups = (N_PARTS + 3u) >> 2;
            for (uint32_t grp = 0u; grp < n_groups; ++grp) {
                uint32_t base_g = grp << 2;
                uint32_t rem = (base_g + 4u <= N_PARTS) ? 4u : (N_PARTS - base_g);
                UNPACK((ckernel::unpacker::wait_for_idle()));
                reconfig_full_operand_srca(cb_gather);
                copy_init(cb_gather);
                tile_regs_acquire();
                for (uint32_t j = 0u; j < rem; ++j) {
                    copy_tile(cb_gather, base_g + j, j);
                }
                MATH((mn_sum4_scalar_to_dst0_32x32(rem)));
                tile_regs_commit();
                tile_regs_wait();
                UNPACK((ckernel::unpacker::wait_for_idle()));
                if (grp + 1u == n_groups) {
                    cb_pop_front(cb_gather, N_PARTS);
                }
                cb_reserve_back(cb_part, 1u);
                pack_tile(0u, cb_part);
                cb_push_back(cb_part, 1u);
                tile_regs_release();
            }

            cb_wait_front(cb_part, n_groups);
            UNPACK((ckernel::unpacker::wait_for_idle()));
            reconfig_full_operand_srca(cb_part);
            copy_init(cb_part);
            pack_reconfig_data_format(cb_inv_bcast);
            pack_init(cb_inv_bcast);
            tile_regs_acquire();
            for (uint32_t j = 0u; j < n_groups; ++j) {
                copy_tile(cb_part, j, j);
            }
            MATH((mn_sum4_scalar_finalize_inv_rms_32x32(n_groups, inv_dim_bits, eps_bits)));
            tile_regs_commit();
            tile_regs_wait();
            UNPACK((ckernel::unpacker::wait_for_idle()));
            cb_pop_front(cb_part, n_groups);
            mn_cb_align4(cb_part, n_groups);
            cb_reserve_back(cb_inv_bcast, 1u);
            pack_tile(0u, cb_inv_bcast);
            cb_push_back(cb_inv_bcast, 1u);
            tile_regs_release();
        }
        pack_reconfig_data_format(cb_inv);
        pack_init(cb_inv);
    }
}

}

void kernel_main() {
    constexpr uint32_t MODE = get_compile_time_arg_val(0);
    constexpr uint32_t N_PARTS = get_compile_time_arg_val(1);
    constexpr uint32_t Y_IS_BFP8 = get_compile_time_arg_val(2);
    const uint32_t n_local = get_arg_val<uint32_t>(0);
    const uint32_t tm_cnt = get_arg_val<uint32_t>(1);
    const uint32_t inv_dim_bits = get_arg_val<uint32_t>(2);
    const uint32_t post_eps_bits = get_arg_val<uint32_t>(3);
    const uint32_t pre_eps_bits = get_arg_val<uint32_t>(4);
    const uint32_t part_id = get_arg_val<uint32_t>(5);
    const uint32_t max_local = get_arg_val<uint32_t>(6);

    if (tm_cnt == 0u || n_local == 0u) {
        return;
    }

    constexpr tt::CBIndex cb_x = tt::CBIndex::c_0;
    constexpr tt::CBIndex cb_d = tt::CBIndex::c_1;
    constexpr tt::CBIndex cb_pw = tt::CBIndex::c_2;
    constexpr tt::CBIndex cb_nw = tt::CBIndex::c_3;
    constexpr tt::CBIndex cb_xout = tt::CBIndex::c_16;
    constexpr tt::CBIndex cb_yout = tt::CBIndex::c_17;
    constexpr tt::CBIndex cb_part = tt::CBIndex::c_24;
    constexpr tt::CBIndex cb_tmp = tt::CBIndex::c_25;
    constexpr tt::CBIndex cb_xnew = tt::CBIndex::c_26;
    constexpr tt::CBIndex cb_tmp2 = tt::CBIndex::c_27;
    constexpr tt::CBIndex cb_acc = tt::CBIndex::c_28;
    constexpr tt::CBIndex cb_gather = tt::CBIndex::c_29;
    constexpr tt::CBIndex cb_inv = tt::CBIndex::c_30;
    constexpr tt::CBIndex cb_inv_bcast = tt::CBIndex::c_31;

    compute_kernel_hw_startup<SrcOrder::Reverse>(cb_x, cb_nw, cb_yout);
    MATH((ckernel::llk_math_sfpu_init_once()));

    if constexpr (N_PARTS > 1u) {
        if constexpr (MODE != 0u) {
            cb_wait_front(cb_pw, n_local);
        }
        cb_wait_front(cb_nw, n_local);
    }

    for (uint32_t m = 0u; m < tm_cnt; ++m) {
        if constexpr (MODE != 0u) {
            cb_wait_front(cb_d, n_local);
            compute_inv_rms_row<N_PARTS>(cb_d, cb_part, cb_acc, cb_gather, cb_inv, cb_inv_bcast, n_local, part_id, inv_dim_bits, post_eps_bits);
            cb_wait_front(cb_inv, 1u);
            UNPACK((ckernel::unpacker::wait_for_idle()));
            reconfig_full_operand(cb_d, cb_inv);

            if constexpr (N_PARTS > 1u) {
                mul_init(cb_d, cb_inv);
                for (uint32_t t0 = 0u; t0 < n_local; t0 += 4u) {
                    uint32_t cur = (t0 + 4u <= n_local) ? 4u : (n_local - t0);
                    tile_regs_acquire();
                    for (uint32_t j = 0u; j < cur; ++j) {
                        mul_tiles(cb_d, cb_inv, t0 + j, 0u, j);
                    }
                    tile_regs_commit();
                    tile_regs_wait();
                    cb_reserve_back(cb_tmp, cur);
                    for (uint32_t j = 0u; j < cur; ++j) {
                        pack_tile(j, cb_tmp);
                    }
                    cb_push_back(cb_tmp, cur);
                    tile_regs_release();
                }
                UNPACK((ckernel::unpacker::wait_for_idle()));
                cb_pop_front(cb_inv, 1u);
                cb_pop_front(cb_d, n_local);

                cb_wait_front(cb_tmp, n_local);
                UNPACK((ckernel::unpacker::wait_for_idle()));
                reconfig_full_operand(cb_tmp, cb_pw);
                mul_init(cb_tmp, cb_pw);
                for (uint32_t t0 = 0u; t0 < n_local; t0 += 4u) {
                    uint32_t cur = (t0 + 4u <= n_local) ? 4u : (n_local - t0);
                    tile_regs_acquire();
                    for (uint32_t j = 0u; j < cur; ++j) {
                        mul_tiles(cb_tmp, cb_pw, t0 + j, t0 + j, j);
                    }
                    tile_regs_commit();
                    tile_regs_wait();
                    cb_reserve_back(cb_xnew, cur);
                    for (uint32_t j = 0u; j < cur; ++j) {
                        pack_tile(j, cb_xnew);
                    }
                    cb_push_back(cb_xnew, cur);
                    tile_regs_release();
                }
                UNPACK((ckernel::unpacker::wait_for_idle()));
                cb_pop_front(cb_tmp, n_local);
                mn_cb_reset(cb_tmp, n_local, max_local);

                cb_wait_front(cb_x, n_local);
                cb_wait_front(cb_xnew, n_local);
                UNPACK((ckernel::unpacker::wait_for_idle()));
                reconfig_full_operand(cb_x, cb_xnew);
                add_init(cb_x, cb_xnew);
                for (uint32_t t0 = 0u; t0 < n_local; t0 += 4u) {
                    uint32_t cur = (t0 + 4u <= n_local) ? 4u : (n_local - t0);
                    tile_regs_acquire();
                    for (uint32_t j = 0u; j < cur; ++j) {
                        add_tiles(cb_x, cb_xnew, t0 + j, t0 + j, j);
                    }
                    tile_regs_commit();
                    tile_regs_wait();
                    cb_reserve_back(cb_tmp, cur);
                    cb_reserve_back(cb_xout, cur);
                    for (uint32_t j = 0u; j < cur; ++j) {
                        pack_tile(j, cb_tmp);
                        pack_tile(j, cb_xout);
                    }
                    cb_push_back(cb_tmp, cur);
                    cb_push_back(cb_xout, cur);
                    tile_regs_release();
                }
                UNPACK((ckernel::unpacker::wait_for_idle()));
                cb_pop_front(cb_x, n_local);
                cb_pop_front(cb_xnew, n_local);
                mn_cb_reset(cb_xnew, n_local, max_local);

                cb_wait_front(cb_tmp, n_local);
                compute_inv_rms_row<N_PARTS>(cb_tmp, cb_part, cb_acc, cb_gather, cb_inv, cb_inv_bcast, n_local, part_id, inv_dim_bits, pre_eps_bits);
                cb_wait_front(cb_inv, 1u);
                UNPACK((ckernel::unpacker::wait_for_idle()));
                reconfig_full_operand(cb_tmp, cb_inv);
                mul_init(cb_tmp, cb_inv);
                for (uint32_t t0 = 0u; t0 < n_local; t0 += 4u) {
                    uint32_t cur = (t0 + 4u <= n_local) ? 4u : (n_local - t0);
                    tile_regs_acquire();
                    for (uint32_t j = 0u; j < cur; ++j) {
                        mul_tiles(cb_tmp, cb_inv, t0 + j, 0u, j);
                    }
                    tile_regs_commit();
                    tile_regs_wait();
                    cb_reserve_back(cb_xnew, cur);
                    for (uint32_t j = 0u; j < cur; ++j) {
                        pack_tile(j, cb_xnew);
                    }
                    cb_push_back(cb_xnew, cur);
                    tile_regs_release();
                }
                UNPACK((ckernel::unpacker::wait_for_idle()));
                cb_pop_front(cb_inv, 1u);
                cb_pop_front(cb_tmp, n_local);
                mn_cb_reset(cb_tmp, n_local, max_local);

                cb_wait_front(cb_xnew, n_local);
                UNPACK((ckernel::unpacker::wait_for_idle()));
                if constexpr (Y_IS_BFP8 != 0u) {
                    pack_reconfig_data_format(cb_yout);
                    pack_init(cb_yout);
                }
                reconfig_full_operand(cb_xnew, cb_nw);
                mul_init(cb_xnew, cb_nw);
                for (uint32_t t0 = 0u; t0 < n_local; t0 += 4u) {
                    uint32_t cur = (t0 + 4u <= n_local) ? 4u : (n_local - t0);
                    tile_regs_acquire();
                    for (uint32_t j = 0u; j < cur; ++j) {
                        mul_tiles(cb_xnew, cb_nw, t0 + j, t0 + j, j);
                    }
                    tile_regs_commit();
                    tile_regs_wait();
                    cb_reserve_back(cb_yout, cur);
                    for (uint32_t j = 0u; j < cur; ++j) {
                        pack_tile(j, cb_yout);
                    }
                    cb_push_back(cb_yout, cur);
                    tile_regs_release();
                }
                UNPACK((ckernel::unpacker::wait_for_idle()));
                cb_pop_front(cb_xnew, n_local);
                mn_cb_reset(cb_xnew, n_local, max_local);
            } else {
                for (uint32_t t0 = 0u; t0 < n_local; t0 += 4u) {
                    uint32_t cur = (t0 + 4u <= n_local) ? 4u : (n_local - t0);
                    UNPACK((ckernel::unpacker::wait_for_idle()));
                    mul_init(cb_d, cb_inv);
                    tile_regs_acquire();
                    for (uint32_t j = 0u; j < cur; ++j) {
                        mul_tiles(cb_d, cb_inv, t0 + j, 0u, j);
                    }
                    tile_regs_commit();
                    tile_regs_wait();
                    cb_reserve_back(cb_tmp, cur);
                    for (uint32_t j = 0u; j < cur; ++j) {
                        pack_tile(j, cb_tmp);
                    }
                    cb_push_back(cb_tmp, cur);
                    tile_regs_release();

                    cb_wait_front(cb_tmp, cur);
                    cb_wait_front(cb_pw, cur);
                    UNPACK((ckernel::unpacker::wait_for_idle()));
                    mul_init(cb_tmp, cb_pw);
                    tile_regs_acquire();
                    for (uint32_t j = 0u; j < cur; ++j) {
                        mul_tiles(cb_tmp, cb_pw, j, j, j);
                    }
                    tile_regs_commit();
                    tile_regs_wait();
                    UNPACK((ckernel::unpacker::wait_for_idle()));
                    cb_pop_front(cb_tmp, cur);
                    mn_cb_align4(cb_tmp, cur);
                    cb_pop_front(cb_pw, cur);
                    cb_reserve_back(cb_tmp2, cur);
                    for (uint32_t j = 0u; j < cur; ++j) {
                        pack_tile(j, cb_tmp2);
                    }
                    cb_push_back(cb_tmp2, cur);
                    tile_regs_release();

                    cb_wait_front(cb_x, cur);
                    cb_wait_front(cb_tmp2, cur);
                    UNPACK((ckernel::unpacker::wait_for_idle()));
                    add_init(cb_x, cb_tmp2);
                    tile_regs_acquire();
                    for (uint32_t j = 0u; j < cur; ++j) {
                        add_tiles(cb_x, cb_tmp2, j, j, j);
                    }
                    tile_regs_commit();
                    tile_regs_wait();
                    UNPACK((ckernel::unpacker::wait_for_idle()));
                    cb_pop_front(cb_x, cur);
                    cb_pop_front(cb_tmp2, cur);
                    mn_cb_align4(cb_tmp2, cur);
                    cb_reserve_back(cb_xnew, cur);
                    cb_reserve_back(cb_xout, cur);
                    for (uint32_t j = 0u; j < cur; ++j) {
                        pack_tile(j, cb_xnew);
                        pack_tile(j, cb_xout);
                    }
                    cb_push_back(cb_xnew, cur);
                    cb_push_back(cb_xout, cur);
                    tile_regs_release();
                }
                UNPACK((ckernel::unpacker::wait_for_idle()));
                cb_pop_front(cb_inv, 1u);
                cb_pop_front(cb_d, n_local);

                cb_wait_front(cb_xnew, n_local);
                compute_inv_rms_row<N_PARTS>(cb_xnew, cb_part, cb_acc, cb_gather, cb_inv, cb_inv_bcast, n_local, part_id, inv_dim_bits, pre_eps_bits);
                cb_wait_front(cb_inv, 1u);
                UNPACK((ckernel::unpacker::wait_for_idle()));
                reconfig_full_operand(cb_xnew, cb_inv);
                mul_init(cb_xnew, cb_inv);

                for (uint32_t t0 = 0u; t0 < n_local; t0 += 4u) {
                    uint32_t cur = (t0 + 4u <= n_local) ? 4u : (n_local - t0);
                    if constexpr (Y_IS_BFP8 != 0u) {
                        pack_reconfig_data_format(cb_tmp);
                        pack_init(cb_tmp);
                    }
                    tile_regs_acquire();
                    for (uint32_t j = 0u; j < cur; ++j) {
                        mul_tiles(cb_xnew, cb_inv, t0 + j, 0u, j);
                    }
                    tile_regs_commit();
                    tile_regs_wait();
                    cb_reserve_back(cb_tmp, cur);
                    for (uint32_t j = 0u; j < cur; ++j) {
                        pack_tile(j, cb_tmp);
                    }
                    cb_push_back(cb_tmp, cur);
                    tile_regs_release();

                    cb_wait_front(cb_tmp, cur);
                    cb_wait_front(cb_nw, cur);
                    UNPACK((ckernel::unpacker::wait_for_idle()));
                    if constexpr (Y_IS_BFP8 != 0u) {
                        pack_reconfig_data_format(cb_yout);
                        pack_init(cb_yout);
                    }
                    tile_regs_acquire();
                    for (uint32_t j = 0u; j < cur; ++j) {
                        mul_tiles(cb_tmp, cb_nw, j, j, j);
                    }
                    tile_regs_commit();
                    tile_regs_wait();
                    UNPACK((ckernel::unpacker::wait_for_idle()));
                    cb_pop_front(cb_tmp, cur);
                    mn_cb_align4(cb_tmp, cur);
                    cb_pop_front(cb_nw, cur);
                    cb_reserve_back(cb_yout, cur);
                    for (uint32_t j = 0u; j < cur; ++j) {
                        pack_tile(j, cb_yout);
                    }
                    cb_push_back(cb_yout, cur);
                    tile_regs_release();
                }
                UNPACK((ckernel::unpacker::wait_for_idle()));
                cb_pop_front(cb_inv, 1u);
                cb_pop_front(cb_xnew, n_local);
            }
        } else {
            cb_wait_front(cb_x, n_local);
            compute_inv_rms_row<N_PARTS>(cb_x, cb_part, cb_acc, cb_gather, cb_inv, cb_inv_bcast, n_local, part_id, inv_dim_bits, pre_eps_bits);
            cb_wait_front(cb_inv, 1u);
            UNPACK((ckernel::unpacker::wait_for_idle()));
            reconfig_full_operand(cb_x, cb_inv);
            mul_init(cb_x, cb_inv);

            if constexpr (N_PARTS > 1u) {
                for (uint32_t t0 = 0u; t0 < n_local; t0 += 4u) {
                    uint32_t cur = (t0 + 4u <= n_local) ? 4u : (n_local - t0);
                    tile_regs_acquire();
                    for (uint32_t j = 0u; j < cur; ++j) {
                        mul_tiles(cb_x, cb_inv, t0 + j, 0u, j);
                    }
                    tile_regs_commit();
                    tile_regs_wait();
                    cb_reserve_back(cb_tmp, cur);
                    for (uint32_t j = 0u; j < cur; ++j) {
                        pack_tile(j, cb_tmp);
                    }
                    cb_push_back(cb_tmp, cur);
                    tile_regs_release();
                }
                UNPACK((ckernel::unpacker::wait_for_idle()));
                cb_pop_front(cb_inv, 1u);
                cb_pop_front(cb_x, n_local);

                cb_wait_front(cb_tmp, n_local);
                UNPACK((ckernel::unpacker::wait_for_idle()));
                if constexpr (Y_IS_BFP8 != 0u) {
                    pack_reconfig_data_format(cb_yout);
                    pack_init(cb_yout);
                }
                reconfig_full_operand(cb_tmp, cb_nw);
                mul_init(cb_tmp, cb_nw);
                for (uint32_t t0 = 0u; t0 < n_local; t0 += 4u) {
                    uint32_t cur = (t0 + 4u <= n_local) ? 4u : (n_local - t0);
                    tile_regs_acquire();
                    for (uint32_t j = 0u; j < cur; ++j) {
                        mul_tiles(cb_tmp, cb_nw, t0 + j, t0 + j, j);
                    }
                    tile_regs_commit();
                    tile_regs_wait();
                    cb_reserve_back(cb_yout, cur);
                    for (uint32_t j = 0u; j < cur; ++j) {
                        pack_tile(j, cb_yout);
                    }
                    cb_push_back(cb_yout, cur);
                    tile_regs_release();
                }
                UNPACK((ckernel::unpacker::wait_for_idle()));
                cb_pop_front(cb_tmp, n_local);
                mn_cb_reset(cb_tmp, n_local, max_local);
            } else {
                for (uint32_t t0 = 0u; t0 < n_local; t0 += 4u) {
                    uint32_t cur = (t0 + 4u <= n_local) ? 4u : (n_local - t0);
                    if constexpr (Y_IS_BFP8 != 0u) {
                        pack_reconfig_data_format(cb_tmp);
                        pack_init(cb_tmp);
                    }
                    tile_regs_acquire();
                    for (uint32_t j = 0u; j < cur; ++j) {
                        mul_tiles(cb_x, cb_inv, t0 + j, 0u, j);
                    }
                    tile_regs_commit();
                    tile_regs_wait();
                    cb_reserve_back(cb_tmp, cur);
                    for (uint32_t j = 0u; j < cur; ++j) {
                        pack_tile(j, cb_tmp);
                    }
                    cb_push_back(cb_tmp, cur);
                    tile_regs_release();

                    cb_wait_front(cb_tmp, cur);
                    cb_wait_front(cb_nw, cur);
                    UNPACK((ckernel::unpacker::wait_for_idle()));
                    if constexpr (Y_IS_BFP8 != 0u) {
                        pack_reconfig_data_format(cb_yout);
                        pack_init(cb_yout);
                    }
                    tile_regs_acquire();
                    for (uint32_t j = 0u; j < cur; ++j) {
                        mul_tiles(cb_tmp, cb_nw, j, j, j);
                    }
                    tile_regs_commit();
                    tile_regs_wait();
                    UNPACK((ckernel::unpacker::wait_for_idle()));
                    cb_pop_front(cb_tmp, cur);
                    mn_cb_align4(cb_tmp, cur);
                    cb_pop_front(cb_nw, cur);
                    cb_reserve_back(cb_yout, cur);
                    for (uint32_t j = 0u; j < cur; ++j) {
                        pack_tile(j, cb_yout);
                    }
                    cb_push_back(cb_yout, cur);
                    tile_regs_release();
                }
                UNPACK((ckernel::unpacker::wait_for_idle()));
                cb_pop_front(cb_inv, 1u);
                cb_pop_front(cb_x, n_local);
            }
        }
    }
    if constexpr (N_PARTS > 1u) {
        UNPACK((ckernel::unpacker::wait_for_idle()));
        if constexpr (MODE != 0u) {
            cb_pop_front(cb_pw, n_local);
        }
        cb_pop_front(cb_nw, n_local);
    }
}
