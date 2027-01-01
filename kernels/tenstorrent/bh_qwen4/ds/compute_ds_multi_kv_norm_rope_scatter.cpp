#include <cstdint>
#include "api/compute/common.h"
#include "api/compute/compute_kernel_api.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/reconfig_data_format.h"
#include "api/compute/eltwise_binary.h"
#include "api/compute/pack.h"

namespace {

#ifdef TRISC_MATH
sfpi_inline sfpi::vFloat dkrs_sum_across8(sfpi::vFloat x) {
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

sfpi_inline sfpi::vFloat dkrs_inverse_root(sfpi::vFloat x) {
    sfpi::vFloat y = sfpi::as<sfpi::vFloat>(sfpi::vInt(0x5f1110a0) - sfpi::as<sfpi::vInt>(sfpi::as<sfpi::vUInt>(x) >> 1));
    sfpi::vFloat c = x * y;
    c = c * -y;
    y = y * (2.2825186f + c * (2.2533049f + c));
    c = x * y;
    c = 1.0f - c * y;
    return y * (c * 0.5f) + y;
}

static inline void dkrs_sfpu_begin() {
    ckernel::addr_mod_t{.srca = {.incr = 0}, .srcb = {.incr = 0}, .dest = {.incr = 0}}.set(ckernel::ADDR_MOD_3);
    ckernel::addr_mod_t{.srca = {.incr = 0}, .srcb = {.incr = 0}, .dest = {.incr = 0}}.set(ckernel::ADDR_MOD_7);
    TTI_SETRWC(p_setrwc::CLR_NONE, 0, 0, 0, 0, p_setrwc::SET_D);
    _llk_math_eltwise_sfpu_start_(0);
    TTI_SFPLOADI(0, sfpi::SFPLOADI_MOD0_FLOATB, 0xbf80);
    TTI_SFPCONFIG(0, 11, 0);
}

template <uint32_t EPS_BITS, uint32_t TALL>
static inline void dkrs_rmsnorm4_inv() {
    constexpr float eps = __builtin_bit_cast(float, EPS_BITS);
    constexpr uint32_t G_GROUPS = (TALL == 32u) ? 8u : 4u;
    dkrs_sfpu_begin();
    for (uint32_t g = 0u; g < G_GROUPS; ++g) {
        const uint32_t v = ((g & 4u) << 2) | ((g & 3u) << 1);
        sfpi::vFloat sum = 0.0f;
#pragma GCC unroll 4
        for (uint32_t t = 0u; t < 4u; ++t) {
            const uint32_t tb = (t << 5) + v;
            sum += sfpi::dst_reg[tb + 0u];
            sum += sfpi::dst_reg[tb + 1u];
            sum += sfpi::dst_reg[tb + 8u];
            sum += sfpi::dst_reg[tb + 9u];
        }
        const sfpi::vFloat inv = dkrs_inverse_root(dkrs_sum_across8(sum) * 0.0078125f + eps);
        sfpi::dst_reg[v + 0u] = inv;
        sfpi::dst_reg[v + 1u] = inv;
        sfpi::dst_reg[v + 8u] = inv;
        sfpi::dst_reg[v + 9u] = inv;
    }
    TTI_STALLWAIT(p_stall::STALL_MATH, p_stall::WAIT_SFPU);
    _llk_math_eltwise_sfpu_done_();
}

template <uint32_t TALL>
static inline void dkrs_rope_pair() {
    constexpr uint32_t G_GROUPS = (TALL == 32u) ? 8u : 4u;
    dkrs_sfpu_begin();
    for (uint32_t g = 0u; g < G_GROUPS; ++g) {
        const uint32_t v = ((g & 4u) << 2) | ((g & 3u) << 1);
        const uint32_t off[4] = {0u, 1u, 8u, 9u};
#pragma GCC unroll 4
        for (uint32_t k = 0u; k < 4u; ++k) {
            const uint32_t o = v + off[k];
            sfpi::vFloat a0 = sfpi::dst_reg[o];
            sfpi::vFloat b0 = sfpi::dst_reg[32u + o];
            sfpi::dst_reg[o] = a0 - b0;
            sfpi::vFloat c0 = sfpi::dst_reg[64u + o];
            sfpi::vFloat d0 = sfpi::dst_reg[96u + o];
            sfpi::dst_reg[64u + o] = c0 + d0;
        }
    }
    TTI_STALLWAIT(p_stall::STALL_MATH, p_stall::WAIT_SFPU);
    _llk_math_eltwise_sfpu_done_();
}
#endif

}

void kernel_main() {
    constexpr uint32_t eps_bits = get_compile_time_arg_val(0);
    constexpr uint32_t tall = get_compile_time_arg_val(1);
    static_assert(tall == 16u || tall == 32u);

    constexpr tt::CBIndex cb_x = tt::CBIndex::c_0;
    constexpr tt::CBIndex cb_w = tt::CBIndex::c_1;
    constexpr tt::CBIndex cb_cs = tt::CBIndex::c_2;
    constexpr tt::CBIndex cb_cs_comb = tt::CBIndex::c_10;
    constexpr tt::CBIndex cb_inv = tt::CBIndex::c_11;
    constexpr tt::CBIndex cb_out = tt::CBIndex::c_16;
    constexpr tt::CBIndex cb_tmp4 = tt::CBIndex::c_31;

    compute_kernel_hw_startup<SrcOrder::Reverse>(cb_x, cb_w, cb_out);
    MATH((ckernel::llk_math_sfpu_init_once()));

    cb_wait_front(cb_x, 4u);
    cb_wait_front(cb_w, 4u);

    UNPACK((ckernel::unpacker::wait_for_idle()));
    reconfig_full_operand(cb_x, cb_x);
    mul_init(cb_x, cb_x);
    tile_regs_acquire();
    for (uint32_t d = 0u; d < 4u; ++d) {
        mul_tiles(cb_x, cb_x, d, d, d);
    }
    MATH((dkrs_rmsnorm4_inv<eps_bits, tall>()));
    tile_regs_commit();
    tile_regs_wait();
    cb_reserve_back(cb_inv, 1u);
    pack_tile<true>(0u, cb_inv, 0u);
    cb_push_back(cb_inv, 1u);
    tile_regs_release();

    cb_wait_front(cb_inv, 1u);
    UNPACK((ckernel::unpacker::wait_for_idle()));
    reconfig_full_operand(cb_x, cb_inv);
    mul_init(cb_x, cb_inv);
    tile_regs_acquire();
    for (uint32_t d = 0u; d < 4u; ++d) {
        mul_tiles(cb_x, cb_inv, d, 0u, d);
    }
    tile_regs_commit();
    tile_regs_wait();
    UNPACK((ckernel::unpacker::wait_for_idle()));
    cb_pop_front(cb_x, 4u);
    cb_pop_front(cb_inv, 1u);
    cb_reserve_back(cb_tmp4, 4u);
    for (uint32_t d = 0u; d < 4u; ++d) {
        pack_tile<true>(d, cb_tmp4, d);
    }
    cb_push_back(cb_tmp4, 4u);
    tile_regs_release();

    cb_wait_front(cb_tmp4, 4u);
    UNPACK((ckernel::unpacker::wait_for_idle()));
    reconfig_full_operand(cb_tmp4, cb_w);
    mul_init(cb_tmp4, cb_w);
    tile_regs_acquire();
    for (uint32_t d = 0u; d < 4u; ++d) {
        mul_tiles(cb_tmp4, cb_w, d, d, d);
    }
    tile_regs_commit();
    tile_regs_wait();
    UNPACK((ckernel::unpacker::wait_for_idle()));
    cb_pop_front(cb_tmp4, 4u);
    cb_pop_front(cb_w, 4u);
    cb_reserve_back(cb_tmp4, 4u);
    for (uint32_t d = 0u; d < 4u; ++d) {
        pack_tile<true>(d, cb_tmp4, d);
    }
    cb_push_back(cb_tmp4, 4u);
    tile_regs_release();

    cb_wait_front(cb_cs, 8u);
    UNPACK((ckernel::unpacker::wait_for_idle()));
    reconfig_full_operand(cb_cs, cb_cs);
    cb_reserve_back(cb_cs_comb, 4u);
    for (uint32_t p = 0u; p < 2u; ++p) {
        uint32_t off = p << 1;
        mul_init(cb_cs, cb_cs);
        tile_regs_acquire();
        mul_tiles(cb_cs, cb_cs, off + 0u, 4u + off + 0u, 0u);
        mul_tiles(cb_cs, cb_cs, off + 1u, 4u + off + 1u, 1u);
        mul_tiles(cb_cs, cb_cs, off + 1u, 4u + off + 0u, 2u);
        mul_tiles(cb_cs, cb_cs, off + 0u, 4u + off + 1u, 3u);
        MATH((dkrs_rope_pair<tall>()));
        tile_regs_commit();
        tile_regs_wait();
        pack_tile<true>(0u, cb_cs_comb, off + 0u);
        pack_tile<true>(2u, cb_cs_comb, off + 1u);
        tile_regs_release();
    }
    cb_push_back(cb_cs_comb, 4u);
    UNPACK((ckernel::unpacker::wait_for_idle()));
    cb_pop_front(cb_cs, 8u);

    cb_wait_front(cb_tmp4, 4u);
    cb_wait_front(cb_cs_comb, 4u);
    UNPACK((ckernel::unpacker::wait_for_idle()));
    reconfig_full_operand(cb_tmp4, cb_cs_comb);
    cb_reserve_back(cb_out, 4u);

    mul_init(cb_tmp4, cb_cs_comb);
    tile_regs_acquire();
    mul_tiles(cb_tmp4, cb_cs_comb, 0u, 0u, 0u);
    mul_tiles(cb_tmp4, cb_cs_comb, 2u, 1u, 1u);
    mul_tiles(cb_tmp4, cb_cs_comb, 2u, 0u, 2u);
    mul_tiles(cb_tmp4, cb_cs_comb, 0u, 1u, 3u);
    MATH((dkrs_rope_pair<tall>()));
    tile_regs_commit();
    tile_regs_wait();
    pack_tile<true>(0u, cb_out, 0u);
    pack_tile<true>(2u, cb_out, 2u);
    tile_regs_release();

    mul_init(cb_tmp4, cb_cs_comb);
    tile_regs_acquire();
    mul_tiles(cb_tmp4, cb_cs_comb, 1u, 2u, 0u);
    mul_tiles(cb_tmp4, cb_cs_comb, 3u, 3u, 1u);
    mul_tiles(cb_tmp4, cb_cs_comb, 3u, 2u, 2u);
    mul_tiles(cb_tmp4, cb_cs_comb, 1u, 3u, 3u);
    MATH((dkrs_rope_pair<tall>()));
    tile_regs_commit();
    tile_regs_wait();
    pack_tile<true>(0u, cb_out, 1u);
    pack_tile<true>(2u, cb_out, 3u);
    tile_regs_release();

    cb_push_back(cb_out, 4u);
    UNPACK((ckernel::unpacker::wait_for_idle()));
    cb_pop_front(cb_tmp4, 4u);
    cb_pop_front(cb_cs_comb, 4u);
}
