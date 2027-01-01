#include <cstdint>
#include "api/compute/compute_kernel_api.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/common.h"
#include "api/compute/cb_api.h"
#include "api/compute/tile_move_copy.h"
#include "api/compute/matmul.h"
#include "api/compute/pack.h"
#include "api/compute/reconfig_data_format.h"
#include "internal/tt-1xx/cache.h"
#ifdef TRISC_PACK
#include "ckernel_addrmod.h"
#endif
#include "../bh_qwen4_layout.hpp"

namespace {

constexpr uint32_t WIDE_CORES = 110u;

template <uint32_t TALL>
struct BhFusedRoute {
    static constexpr uint32_t MAX_EXPS = (TALL == 32u) ? 256u : ((TALL == 16u) ? 128u : 64u);
    static constexpr uint32_t ORDER_PAD = 28u;
    static constexpr uint32_t WT_OFF = (TALL == 32u) ? 576u : ((TALL == 16u) ? 320u : 192u);
    uint32_t n_exp;
    uint32_t m_tokens;
    uint16_t exp_id[MAX_EXPS];
    uint16_t order_pad[ORDER_PAD];
    uint16_t sh_gate_bf16[TALL];
    uint16_t wt_bf16[MAX_EXPS][TALL];
};

static_assert(offsetof(BhFusedRoute<8u>, sh_gate_bf16) == 192u);
static_assert(sizeof(BhFusedRoute<8u>) == 1232u);
static_assert(offsetof(BhFusedRoute<16u>, sh_gate_bf16) == 320u);
static_assert(sizeof(BhFusedRoute<16u>) == 4448u);
static_assert(offsetof(BhFusedRoute<32u>, sh_gate_bf16) == 576u);
static_assert(sizeof(BhFusedRoute<32u>) == 17024u);

constexpr tt::CBIndex cb_x = tt::CBIndex::c_0;
constexpr tt::CBIndex cb_w0 = tt::CBIndex::c_1;
constexpr tt::CBIndex cb_w1 = tt::CBIndex::c_2;
constexpr tt::CBIndex cb_route = tt::CBIndex::c_3;
constexpr tt::CBIndex cb_h = tt::CBIndex::c_4;
constexpr tt::CBIndex cb_rw0 = tt::CBIndex::c_5;
constexpr tt::CBIndex cb_parts = tt::CBIndex::c_6;
constexpr tt::CBIndex cb_rw1 = tt::CBIndex::c_7;
constexpr tt::CBIndex cb_r_out = tt::CBIndex::c_8;
constexpr tt::CBIndex cb_sum = tt::CBIndex::c_16;
constexpr tt::CBIndex cb_y = tt::CBIndex::c_17;

static inline uint32_t compute_last_pass_rank(uint32_t lx, uint32_t ly) {
    static constexpr uint8_t col_order[11] = {0u, 2u, 7u, 8u, 9u, 10u, 1u, 4u, 5u, 6u, 3u};
    return static_cast<uint32_t>(col_order[lx]) * 10u + (9u - ly);
}

static inline uint32_t next_unit_uid(uint32_t uid, uint32_t total_units, uint32_t last_rank) {
    uint32_t next_pass = (uid / WIDE_CORES) + 1u;
    uint32_t pass_base = next_pass * WIDE_CORES;
    if (pass_base >= total_units) {
        return total_units;
    }
    if (pass_base + WIDE_CORES > total_units) {
        return pass_base + last_rank;
    }
    return (2u * pass_base) - 1u - uid;
}

ALWI void wait_w(uint32_t n) {
    cb_wait_front(cb_w0, n);
    cb_wait_front(cb_w1, n);
}

ALWI void pop_w(uint32_t n) {
    UNPACK((ckernel::unpacker::wait_for_idle()));
    cb_pop_front(cb_w0, n);
    cb_pop_front(cb_w1, n);
}

ALWI void wait_rw(uint32_t n) {
    cb_wait_front(cb_rw0, n);
    cb_wait_front(cb_rw1, n);
}

ALWI void pop_rw(uint32_t n) {
    UNPACK((ckernel::unpacker::wait_for_idle()));
    cb_pop_front(cb_rw0, n);
    cb_pop_front(cb_rw1, n);
}

#ifdef TRISC_PACK
namespace fused_sfpu {
using sfpi::vFloat;

inline void look_at(uint32_t row) {
    TT_SETC16(DEST_TARGET_REG_CFG_MATH_Offset_ADDR32, ckernel::packer::get_packer_dest_offset() + row);
}

inline void begin_vectors(uint32_t tile = 0u) {
    look_at(64u * tile);
    TTI_SETRWC(p_setrwc::CLR_NONE, 0, 0, 0, 0, p_setrwc::SET_D);
}

inline void end_vectors() {
    TTI_SETRWC(p_setrwc::CLR_NONE, 0, 0, 0, 0, p_setrwc::SET_D);
}

inline void await_math() {
    TTI_SEMWAIT(
        p_stall::STALL_TDMA | p_stall::STALL_SYNC | p_stall::STALL_CFG | p_stall::STALL_SFPU,
        ckernel::semaphore::t6_sem(ckernel::semaphore::MATH_PACK),
        p_stall::STALL_ON_ZERO
    );
}

inline void await_vectors() {
    TTI_STALLWAIT(p_stall::STALL_PACK, p_stall::WAIT_SFPU);
}

sfpi_inline vFloat f32_load(uint32_t i) {
    return sfpi::dst_reg[i].mode<sfpi::DataLayout::F32>();
}

sfpi_inline void f32_store(uint32_t i, vFloat x) {
    sfpi::dst_reg[i].mode<sfpi::DataLayout::F32>() = x;
}

inline void init() {
    TTI_SFPCONFIG(0, 0xf, 1);
    ckernel::addr_mod_t{.srca = {.incr = 0}, .srcb = {.incr = 0}, .dest = {.incr = 0}}.set(ADDR_MOD_3);
    ckernel::addr_mod_t{.srca = {.incr = 0}, .srcb = {.incr = 0}, .dest = {.incr = 0}}.set(ADDR_MOD_7);
}

template <uint32_t i, uint32_t bits>
inline void set_constant() {
    TTI_SFPLOADI(0, sfpi::SFPLOADI_MOD0_FLOATA, bits);
    TTI_SFPCONFIG(0, i, 0);
}

FORCE_INLINE uint16_t bf16_half(uint16_t u) {
    uint32_t exp = u & 0x7F80u;
    if (exp > 0x0080u) {
        return static_cast<uint16_t>(u - 0x0080u);
    }
    return static_cast<uint16_t>((u & 0x8000u) | ((u & 0x7FFFu) >> 1));
}

template <uint32_t N_COLS>
inline void load_gate_program() {
    constexpr uint32_t length = 31u;
    constexpr uint32_t f32 = sfpi::SFPLOAD_MOD0_FMT_FP32;
    constexpr uint32_t zero = p_sfpu::LCONST_0;
    constexpr uint32_t unity = p_sfpu::LCONST_1;
    constexpr uint32_t up = (N_COLS == 1u) ? 64u : 128u;
    set_constant<11, 0xa88b>();
    set_constant<12, 0x300d>();
    set_constant<13, 0xa974>();
    set_constant<14, 0x3505>();
    TTI_SFPLOADI(6, sfpi::SFPLOADI_MOD0_FLOATA, 0x37d4);
    TTI_SFPLOADI(7, sfpi::SFPLOADI_MOD0_FLOATB, 0x4000);
    TTI_REPLAY(0, length, 0, 1);
    TTI_SFPLOAD(0, f32, ADDR_MOD_7, 0);
    TTI_SFPLOAD(1, f32, ADDR_MOD_7, 2);
    TTI_SFPABS(0, 0, 0, 1);
    TTI_SFPABS(0, 1, 1, 1);
    TTI_SFPLOADI(2, sfpi::SFPLOADI_MOD0_FLOATA, 0x1ea9);
    TTI_SFPMAD(2, 1, 11, 3, 0);
    TTI_SFPMAD(2, 0, 11, 2, 0);
    TTI_SFPMAD(3, 1, 12, 3, 0);
    TTI_SFPMAD(2, 0, 12, 2, 0);
    TTI_SFPMAD(3, 1, 13, 3, 0);
    TTI_SFPMAD(2, 0, 13, 2, 0);
    TTI_SFPMAD(3, 1, 14, 3, 0);
    TTI_SFPMAD(2, 0, 14, 2, 0);
    TTI_SFPMAD(3, 1, 6, 3, 0);
    TTI_SFPMAD(2, 0, 6, 2, 0);
    TTI_SFPMAD(3, 1, unity, 3, 0);
    TTI_SFPMAD(2, 0, unity, 2, 0);
    TTI_SFPARECIP(0, 3, 5, 0);
    TTI_SFPARECIP(0, 2, 4, 0);
    TTI_SFPMAD(3, 5, 7, 3, 1);
    TTI_SFPMAD(2, 4, 7, 2, 1);
    TTI_SFPMAD(3, 5, unity, 5, 1);
    TTI_SFPMAD(2, 4, unity, 4, 1);
    TTI_SFPLOAD(2, f32, ADDR_MOD_7, 0);
    TTI_SFPLOAD(3, f32, ADDR_MOD_7, 2);
    TTI_SFPMAD(0, 4, 2, 2, 0);
    TTI_SFPMAD(1, 5, 3, 3, 0);
    TTI_SFPLOAD(0, f32, ADDR_MOD_7, up);
    TTI_SFPLOAD(1, f32, ADDR_MOD_7, up + 2);
    TTI_SFPMAD(2, 0, zero, 2, 0);
    TTI_SFPMAD(3, 1, zero, 3, 0);
}

inline void restore_l11() {
    TTI_SFPLOADI(0, sfpi::SFPLOADI_MOD0_FLOATB, 0xbf80);
    TTI_SFPCONFIG(0, 11, 0);
}

template <uint32_t N_COLS, uint32_t TALL>
inline void activate_gu(bool scale_h, const uint16_t* wt16) {
    constexpr uint32_t length = 31u;
    constexpr uint32_t f32 = sfpi::SFPLOAD_MOD0_FMT_FP32;
    constexpr uint32_t GROUPS = TALL >> 2;
    TTI_SFPLOADI(6, sfpi::SFPLOADI_MOD0_FLOATA, 0x37d4);
    TTI_SFPLOADI(7, sfpi::SFPLOADI_MOD0_FLOATB, 0x4000);
    for (uint32_t c = 0u; c < N_COLS; ++c) {
        begin_vectors(c);
        if constexpr (TALL == 32u) {
#pragma GCC unroll 8
            for (uint32_t i = 0u; i < 16u; ++i) {
                TTI_REPLAY(0, length, 0, 0);
                TTI_SFPSTORE(2, f32, ADDR_MOD_7, 0);
                TTI_SFPSTORE(3, f32, ADDR_MOD_7, 2);
                if (i < 15u) {
                    sfpi::dst_reg += 2;
                }
            }
        } else if constexpr (TALL == 16u) {
#pragma GCC unroll 8
            for (uint32_t i = 0u; i < 8u; ++i) {
                TTI_REPLAY(0, length, 0, 0);
                TTI_SFPSTORE(2, f32, ADDR_MOD_7, 0);
                TTI_SFPSTORE(3, f32, ADDR_MOD_7, 2);
                if (i < 7u) {
                    sfpi::dst_reg += 2;
                }
            }
        } else {
            TTI_REPLAY(0, length, 0, 0);
            TTI_SFPSTORE(2, f32, ADDR_MOD_7, 0);
            TTI_SFPSTORE(3, f32, ADDR_MOD_7, 2);
            sfpi::dst_reg += 2;
            TTI_REPLAY(0, length, 0, 0);
            TTI_SFPSTORE(2, f32, ADDR_MOD_7, 0);
            TTI_SFPSTORE(3, f32, ADDR_MOD_7, 2);
            sfpi::dst_reg += 2;
            sfpi::dst_reg += 2;
            sfpi::dst_reg += 2;
            TTI_REPLAY(0, length, 0, 0);
            TTI_SFPSTORE(2, f32, ADDR_MOD_7, 0);
            TTI_SFPSTORE(3, f32, ADDR_MOD_7, 2);
            sfpi::dst_reg += 2;
            TTI_REPLAY(0, length, 0, 0);
            TTI_SFPSTORE(2, f32, ADDR_MOD_7, 0);
            TTI_SFPSTORE(3, f32, ADDR_MOD_7, 2);
        }
        end_vectors();
    }
    begin_vectors(0u);
    if (scale_h) {
        for (uint32_t g = 0u; g < GROUPS; ++g) {
            const uint32_t r0 = g << 2;
            ckernel::instrn_buffer[0] = TT_OP_SFPLOADI(0, sfpi::SFPLOADI_MOD0_FLOATB, bf16_half(wt16[r0 + 0u]));
            ckernel::instrn_buffer[0] = TT_OP_SFPLOADI(1, sfpi::SFPLOADI_MOD0_FLOATB, bf16_half(wt16[r0 + 1u]));
            ckernel::instrn_buffer[0] = TT_OP_SFPLOADI(2, sfpi::SFPLOADI_MOD0_FLOATB, bf16_half(wt16[r0 + 2u]));
            ckernel::instrn_buffer[0] = TT_OP_SFPLOADI(3, sfpi::SFPLOADI_MOD0_FLOATB, bf16_half(wt16[r0 + 3u]));
            TTI_SFPTRANSP(0, 0, 0, 0);
            vFloat w = sfpi::l_reg[sfpi::LRegs::LReg0];
            const uint32_t base = ((g & 4u) << 2) | ((g & 3u) << 1);
            f32_store(base + 0u, f32_load(base + 0u) * w);
            f32_store(base + 1u, f32_load(base + 1u) * w);
            f32_store(base + 8u, f32_load(base + 8u) * w);
            f32_store(base + 9u, f32_load(base + 9u) * w);
            if constexpr (N_COLS == 2u) {
                f32_store(32u + base + 0u, f32_load(32u + base + 0u) * w);
                f32_store(32u + base + 1u, f32_load(32u + base + 1u) * w);
                f32_store(32u + base + 8u, f32_load(32u + base + 8u) * w);
                f32_store(32u + base + 9u, f32_load(32u + base + 9u) * w);
            }
        }
    } else {
        vFloat half = 0.5f;
        for (uint32_t g = 0u; g < GROUPS; ++g) {
            const uint32_t base = ((g & 4u) << 2) | ((g & 3u) << 1);
            f32_store(base + 0u, f32_load(base + 0u) * half);
            f32_store(base + 1u, f32_load(base + 1u) * half);
            f32_store(base + 8u, f32_load(base + 8u) * half);
            f32_store(base + 9u, f32_load(base + 9u) * half);
            if constexpr (N_COLS == 2u) {
                f32_store(32u + base + 0u, f32_load(32u + base + 0u) * half);
                f32_store(32u + base + 1u, f32_load(32u + base + 1u) * half);
                f32_store(32u + base + 8u, f32_load(32u + base + 8u) * half);
                f32_store(32u + base + 9u, f32_load(32u + base + 9u) * half);
            }
        }
    }
    end_vectors();
}

template <uint32_t N_TILES, uint32_t TALL>
inline void scale_dst_rows(const uint16_t* wt16) {
    constexpr uint32_t GROUPS = TALL >> 2;
    begin_vectors(0u);
    for (uint32_t g = 0u; g < GROUPS; ++g) {
        const uint32_t r0 = g << 2;
        ckernel::instrn_buffer[0] = TT_OP_SFPLOADI(0, sfpi::SFPLOADI_MOD0_FLOATB, wt16[r0 + 0u]);
        ckernel::instrn_buffer[0] = TT_OP_SFPLOADI(1, sfpi::SFPLOADI_MOD0_FLOATB, wt16[r0 + 1u]);
        ckernel::instrn_buffer[0] = TT_OP_SFPLOADI(2, sfpi::SFPLOADI_MOD0_FLOATB, wt16[r0 + 2u]);
        ckernel::instrn_buffer[0] = TT_OP_SFPLOADI(3, sfpi::SFPLOADI_MOD0_FLOATB, wt16[r0 + 3u]);
        TTI_SFPTRANSP(0, 0, 0, 0);
        vFloat w = sfpi::l_reg[sfpi::LRegs::LReg0];
        const uint32_t base = ((g & 4u) << 2) | ((g & 3u) << 1);
        for (uint32_t t = 0u; t < N_TILES; ++t) {
            const uint32_t tb = (t << 5) + base;
            f32_store(tb + 0u, f32_load(tb + 0u) * w);
            f32_store(tb + 1u, f32_load(tb + 1u) * w);
            f32_store(tb + 8u, f32_load(tb + 8u) * w);
            f32_store(tb + 9u, f32_load(tb + 9u) * w);
        }
    }
    end_vectors();
}
}
#endif

#ifdef TRISC_MATH
sfpi_inline sfpi::vFloat f32_load(uint32_t i) {
    return sfpi::dst_reg[i].mode<sfpi::DataLayout::F32>();
}

sfpi_inline void f32_store(uint32_t i, sfpi::vFloat x) {
    sfpi::dst_reg[i].mode<sfpi::DataLayout::F32>() = x;
}

template <uint32_t TALL, uint32_t MAX_CNT, bool FIRST>
static inline void pile_parts_var(uint32_t count = MAX_CNT) {
    constexpr uint32_t PERIOD = TALL;
    _llk_math_eltwise_sfpu_start_(0);
#pragma GCC unroll 4
    for (uint32_t i = 0u; i < PERIOD; i += 4u) {
        sfpi::vFloat a = 0.0f;
        sfpi::vFloat b = 0.0f;
        sfpi::vFloat c = 0.0f;
        sfpi::vFloat d = 0.0f;
        if constexpr (!FIRST) {
            a = f32_load(i + 0u);
            b = f32_load(i + 1u);
            c = f32_load(i + 2u);
            d = f32_load(i + 3u);
        }
#pragma GCC unroll 7
        for (uint32_t t = 1u; t <= count; ++t) {
#pragma GCC unroll 4
            for (uint32_t v = 0u; v < 32u; v += PERIOD) {
                a += f32_load((t << 5) + v + i + 0u);
                b += f32_load((t << 5) + v + i + 1u);
                c += f32_load((t << 5) + v + i + 2u);
                d += f32_load((t << 5) + v + i + 3u);
            }
        }
        f32_store(i + 0u, a);
        f32_store(i + 1u, b);
        f32_store(i + 2u, c);
        f32_store(i + 3u, d);
    }
    TTI_STALLWAIT(p_stall::STALL_MATH, p_stall::WAIT_SFPU);
    _llk_math_eltwise_sfpu_done_();
}

template <uint32_t TALL>
static inline void layout_to_32x32() {
    if constexpr (TALL == 32u) {
        return;
    }
    _llk_math_eltwise_sfpu_start_(0);
    if constexpr (TALL == 16u) {
#pragma GCC unroll 16
        for (uint32_t i = 16u; i < 32u; ++i) {
            f32_store(i, 0.0f);
        }
    } else {
#pragma GCC unroll 4
        for (uint32_t i = 0u; i < 4u; ++i) {
            f32_store(8u + i, f32_load(4u + i));
        }
#pragma GCC unroll 4
        for (uint32_t i = 4u; i < 8u; ++i) {
            f32_store(i, 0.0f);
        }
#pragma GCC unroll 20
        for (uint32_t i = 12u; i < 32u; ++i) {
            f32_store(i, 0.0f);
        }
    }
    _llk_math_eltwise_sfpu_done_();
}

static inline void zero_dst0() {
    _llk_math_eltwise_sfpu_start_(0);
#pragma GCC unroll 32
    for (uint32_t i = 0u; i < 32u; ++i) {
        f32_store(i, 0.0f);
    }
    _llk_math_eltwise_sfpu_done_();
}
#endif

static inline void unpack_parts_batch([[maybe_unused]] uint32_t first, [[maybe_unused]] uint32_t count) {
#ifdef TRISC_UNPACK
    using namespace ckernel;
    using namespace ckernel::unpacker;
    const auto& cb = get_local_cb_interface(static_cast<uint32_t>(cb_parts));
    const uint32_t format = unpack_dst_format[get_operand_id(static_cast<uint32_t>(cb_parts))];
    TTI_SETADCZW(0b011, 0, 0, 0, 0, 0b1111);
    wait_for_next_context(2);
    get_cfg_pointer()[unp_cfg_context ? THCON_SEC0_REG3_Base_cntx1_address_ADDR32 : THCON_SEC0_REG3_Base_address_ADDR32] =
        cb.fifo_rd_ptr - 1u + first * cb.fifo_page_size;
    semaphore_post(semaphore::UNPACK_SYNC);
    set_dst_write_addr(unp_cfg_context, format);
    wait_for_dest_available();
    TTI_STALLWAIT(p_stall::STALL_UNPACK, p_stall::TRISC_CFG);
    for (uint32_t i = 0u; i < count; ++i) {
        ckernel_template::run();
    }
    unpack_to_dest_tile_done(unp_cfg_context, format);
    t6_semaphore_get(semaphore::UNPACK_SYNC);
    switch_config_context(unp_cfg_context);
#elif defined(TRISC_MATH)
    using namespace ckernel;
    math::math_unpack_to_dest_math_ready();
    math::set_dst_write_addr<DstTileShape::Tile32x32, UnpackDestination::DestReg>(1);
    math::math_unpack_to_dest_tile_ready();
    for (uint32_t t = 1u; t <= count; ++t) {
#pragma GCC unroll 4
        for (uint32_t f = 0u; f < 4u; ++f) {
            TT_ZEROACC(p_zeroacc::CLR_16, 1, 1, ADDR_MOD_3, math::get_dest_index_in_faces(t, f));
        }
    }
#endif
}

template <uint32_t MOE_16U, uint32_t CB_H_FP32, uint32_t TALL>
static inline void run_gu_phase(bool reconfig_from_dn, bool scale_h, const uint16_t* wt16) {
    if (reconfig_from_dn) {
        pack_reconfig_l1_acc(0);
        if constexpr (CB_H_FP32 != 0u) {
            reconfig_data_format_srcb(cb_h, cb_x);
        } else {
            pack_reconfig_data_format(cb_h);
            pack_init(cb_h);
        }
    }

    if constexpr (MOE_16U != 0u) {
        UNPACK((llk_unpack_AB_matmul_init(cb_x, cb_w0, 0u, 2u)));
        MATH((llk_math_matmul_init<ckernel::MathFidelity::LoFi, 0>(cb_x, cb_w0, 0u, 2u)));
        tile_regs_acquire();
        for (uint32_t cg = 0u; cg < 8u; ++cg) {
            uint32_t need = (cg + 1u) << 4;
            uint32_t w_off = cg << 4;
            uint32_t k0 = cg << 3;
            wait_w(need);
            UNPACK(({
                for (uint32_t ki = 0u; ki < 8u; ++ki) {
                    llk_unpack_AB_matmul(cb_x, cb_w0, k0 + ki, w_off + (ki << 1), 2u, 1u, 1u);
                }
            }));
            MATH((llk_math_matmul<ckernel::MathFidelity::LoFi, 0>(0u, 2u, 1u, 8u)));
        }
        tile_regs_commit();
        pop_w(128u);

        cb_reserve_back(cb_h, 1u);
        PACK((fused_sfpu::await_math()));
        PACK((fused_sfpu::activate_gu<1u, TALL>(scale_h, wt16)));
        PACK((fused_sfpu::await_vectors()));
        pack_tile<true>(0u, cb_h, 0u);
        tile_regs_release();
        cb_push_back(cb_h, 1u);
    } else {
        tile_regs_acquire();
        for (uint32_t hg = 0u; hg < 2u; ++hg) {
            uint32_t k_base = hg << 5;
            for (uint32_t cg = 0u; cg < 8u; ++cg) {
                uint32_t need = (cg + 1u) << 4;
                uint32_t w_off = cg << 4;
                uint32_t k0 = k_base + (cg << 2);
                wait_w(need);
                UNPACK(({
                    for (uint32_t ki = 0u; ki < 4u; ++ki) {
                        llk_unpack_AB_matmul(cb_x, cb_w0, k0 + ki, w_off + (ki << 2), 4u, 1u, 1u);
                    }
                }));
                MATH((llk_math_matmul<ckernel::MathFidelity::LoFi, 0>(0u, 4u, 1u, 4u)));
            }
            if (hg == 0u) {
                pop_w(128u);
            }
        }
        tile_regs_commit();
        pop_w(128u);

        cb_reserve_back(cb_h, 2u);
        PACK((fused_sfpu::await_math()));
        PACK((fused_sfpu::activate_gu<2u, TALL>(scale_h, wt16)));
        PACK((fused_sfpu::await_vectors()));
        pack_tile<true>(0u, cb_h, 0u);
        pack_tile<true>(1u, cb_h, 1u);
        tile_regs_release();
        cb_push_back(cb_h, 2u);
    }
}

template <bool SCALE_DOWN, bool SUB4_LAYOUT, uint32_t MOE_16U, uint32_t DST_FULL, uint32_t CB_H_FP32, uint32_t TALL>
static inline void run_down_phase(uint32_t u, bool l1_acc, bool early_send, const uint16_t* wt16) {
    constexpr uint32_t H_TILES = (MOE_16U != 0u) ? 1u : 2u;
    cb_wait_front(cb_h, H_TILES);
    if constexpr (CB_H_FP32 != 0u) {
        reconfig_data_format_srcb(cb_x, cb_h);
        pack_reconfig_l1_acc(l1_acc ? 1 : 0);
    } else {
        pack_reconfig_data_format(cb_sum);
        pack_init(cb_sum);
        pack_reconfig_l1_acc(l1_acc ? 1 : 0);
    }

    if constexpr (MOE_16U != 0u) {
        constexpr uint32_t DN_CT = (DST_FULL != 0u) ? 8u : 4u;
        UNPACK((llk_unpack_AB_matmul_init(cb_h, cb_w0, 0u, DN_CT)));
        MATH((llk_math_matmul_init<ckernel::MathFidelity::LoFi, 0>(cb_h, cb_w0, 0u, DN_CT)));
        for (uint32_t p = 0u; p < 8u; ++p) {
            if ((p & 1u) == 0u) {
                wait_w(((p >> 1) + 1u) << 4);
            }
            uint32_t w_off = p << 3;
            uint32_t b = (u + p) & 7u;
            uint32_t n0 = b << 3;
            if constexpr (DST_FULL != 0u) {
                tile_regs_acquire();
                UNPACK((llk_unpack_AB_matmul(cb_h, cb_w0, 0u, w_off, 8u, 1u, 1u)));
                MATH((llk_math_matmul<ckernel::MathFidelity::LoFi, 0>(0u, 8u, 1u, 1u)));
                tile_regs_commit();
                if constexpr (SCALE_DOWN) {
                    PACK((fused_sfpu::await_math()));
                    PACK((fused_sfpu::scale_dst_rows<8u, TALL>(wt16)));
                    PACK((fused_sfpu::await_vectors()));
                } else {
                    tile_regs_wait();
                }
                for (uint32_t i = 0u; i < 8u; ++i) {
                    pack_tile<true>(i, cb_sum, n0 + i);
                }
                tile_regs_release();
            } else {
                for (uint32_t half = 0u; half < 2u; ++half) {
                    tile_regs_acquire();
                    UNPACK((llk_unpack_AB_matmul(cb_h, cb_w0, 0u, w_off + (half << 2), 4u, 1u, 1u)));
                    MATH((llk_math_matmul<ckernel::MathFidelity::LoFi, 0>(0u, 4u, 1u, 1u)));
                    tile_regs_commit();
                    if constexpr (SCALE_DOWN) {
                        PACK((fused_sfpu::await_math()));
                        PACK((fused_sfpu::scale_dst_rows<4u, TALL>(wt16)));
                        PACK((fused_sfpu::await_vectors()));
                    } else {
                        tile_regs_wait();
                    }
                    uint32_t out_off = n0 + (half << 2);
                    for (uint32_t i = 0u; i < 4u; ++i) {
                        pack_tile<true>(i, cb_sum, out_off + i);
                    }
                    tile_regs_release();
                }
            }
            if (early_send) {
                uint32_t saved_wr = 0u;
                PACK((saved_wr = get_local_cb_interface(static_cast<uint32_t>(cb_sum)).fifo_wr_ptr));
                cb_push_back(cb_sum, 8u);
                PACK((get_local_cb_interface(static_cast<uint32_t>(cb_sum)).fifo_wr_ptr = saved_wr));
            }
        }
        pop_w(64u);
    } else {
        for (uint32_t p = 0u; p < 8u; ++p) {
            uint32_t need = (p + 1u) << 4;
            uint32_t w_off = p << 4;
            wait_w(need);
            uint32_t b = (u + p) & 7u;
            uint32_t n0 = b << 3;
            for (uint32_t half = 0u; half < 2u; ++half) {
                tile_regs_acquire();
                UNPACK(({
                    if constexpr (SUB4_LAYOUT) {
                        uint32_t base = w_off + (half << 3);
                        llk_unpack_AB_matmul(cb_h, cb_w0, 0u, base, 4u, 1u, 1u);
                        llk_unpack_AB_matmul(cb_h, cb_w0, 1u, base + 4u, 4u, 1u, 1u);
                    } else {
                        uint32_t base = w_off + (half << 2);
                        llk_unpack_AB_matmul(cb_h, cb_w0, 0u, base, 4u, 1u, 1u);
                        llk_unpack_AB_matmul(cb_h, cb_w0, 1u, base + 8u, 4u, 1u, 1u);
                    }
                }));
                MATH((llk_math_matmul<ckernel::MathFidelity::LoFi, 0>(0u, 4u, 1u, 2u)));
                tile_regs_commit();
                if constexpr (SCALE_DOWN) {
                    PACK((fused_sfpu::await_math()));
                    PACK((fused_sfpu::scale_dst_rows<4u, TALL>(wt16)));
                    PACK((fused_sfpu::await_vectors()));
                } else {
                    tile_regs_wait();
                }
                uint32_t out_off = n0 + (half << 2);
                for (uint32_t i = 0u; i < 4u; ++i) {
                    pack_tile<true>(i, cb_sum, out_off + i);
                }
                tile_regs_release();
            }
            if (early_send) {
                uint32_t saved_wr = 0u;
                PACK((saved_wr = get_local_cb_interface(static_cast<uint32_t>(cb_sum)).fifo_wr_ptr));
                cb_push_back(cb_sum, 8u);
                PACK((get_local_cb_interface(static_cast<uint32_t>(cb_sum)).fifo_wr_ptr = saved_wr));
            }
        }
        pop_w(128u);
    }
    cb_pop_front(cb_h, H_TILES);
}

template <uint32_t DST_FULL, uint32_t TALL>
static inline void reduce_parts_to_y(uint32_t n_tiles) {
    constexpr uint32_t BATCH = (DST_FULL != 0u) ? 7u : 3u;
    tile_regs_acquire();
    if (n_tiles == 0u) {
        MATH((zero_dst0()));
    } else {
        for (uint32_t t = 0u; t < n_tiles; t += BATCH) {
            uint32_t cnt = (n_tiles - t >= BATCH) ? BATCH : (n_tiles - t);
            unpack_parts_batch(t, cnt);
            if (t == 0u) {
                if (cnt == BATCH) {
                    MATH((pile_parts_var<TALL, BATCH, true>(BATCH)));
                } else {
                    MATH((pile_parts_var<TALL, BATCH, true>(cnt)));
                }
            } else {
                if (cnt == BATCH) {
                    MATH((pile_parts_var<TALL, BATCH, false>(BATCH)));
                } else {
                    MATH((pile_parts_var<TALL, BATCH, false>(cnt)));
                }
            }
        }
        MATH((layout_to_32x32<TALL>()));
    }
    tile_regs_commit();

    cb_reserve_back(cb_y, 1u);
    tile_regs_wait();
    pack_tile(0u, cb_y);
    tile_regs_release();
    cb_push_back(cb_y, 1u);
}

template <
    uint32_t HAS_SH,
    uint32_t SH_DN_SUB4,
    uint32_t ROUTER_BFP8,
    uint32_t ROUTER_NT,
    uint32_t MOE_16U,
    uint32_t DST_FULL,
    uint32_t CB_H_FP32,
    uint32_t TALL
>
static inline void run_compute_moe_dec_fused() {
    static_assert(TALL == 8u || TALL == 16u || TALL == 32u);
    constexpr uint32_t PART_BYTES = TALL * 32u * 4u;
    constexpr uint32_t MAX_HEAP_TILES = (WIDE_CORES * PART_BYTES + 4095u) >> 12;
    constexpr uint32_t MAX_FUSED_EXPS = BhFusedRoute<TALL>::MAX_EXPS;

    const uint32_t lx = get_absolute_logical_x();
    const uint32_t ly = get_absolute_logical_y();
    const uint32_t me = ly * 11u + lx;
    const uint32_t core_num = (100u * lx + 11u * ly) % 110u;

    constexpr uint32_t SH_UNITS = (HAS_SH != 0u) ? ((MOE_16U != 0u) ? 16u : 8u) : 0u;
    constexpr uint32_t ROUTER_BASE = (SH_UNITS > 0u) ? SH_UNITS : 1u;
    constexpr uint32_t UNIT_SHIFT = (MOE_16U != 0u) ? 4u : 3u;
    constexpr uint32_t UNIT_MASK = (MOE_16U != 0u) ? 15u : 7u;
    constexpr auto ROUTER_FIDELITY = (ROUTER_BFP8 != 0u) ? ckernel::MathFidelity::HiFi2 : ckernel::MathFidelity::LoFi;

    const bool is_router = (core_num >= ROUTER_BASE && core_num < ROUTER_BASE + ROUTER_NT);

    if (is_router) {
        compute_kernel_hw_startup<SrcOrder::Reverse>(cb_x, cb_rw0, cb_r_out);
        UNPACK((llk_unpack_AB_matmul_init(cb_x, cb_rw0, 0u, 1u)));
        MATH((llk_math_matmul_init<ROUTER_FIDELITY, 0>(cb_x, cb_rw0, 0u, 1u)));
        tile_regs_acquire();
        for (uint32_t ck = 0u; ck < 4u; ++ck) {
            uint32_t k0 = ck << 4;
            if (ck == 0u) {
                cb_wait_front(cb_x, 32u);
            } else if (ck == 2u) {
                cb_wait_front(cb_x, 64u);
            }
            wait_rw(k0 + 16u);
            UNPACK(({
                for (uint32_t ki = 0u; ki < 16u; ++ki) {
                    llk_unpack_AB_matmul(cb_x, cb_rw0, k0 + ki, k0 + ki, 1u, 1u, 1u);
                }
            }));
            MATH((llk_math_matmul<ROUTER_FIDELITY, 0>(0u, 1u, 1u, 16u)));
        }
        tile_regs_commit();
        pop_rw(64u);
        cb_reserve_back(cb_r_out, 1u);
        tile_regs_wait();
        pack_tile<true>(0u, cb_r_out, 0u);
        tile_regs_release();
        cb_push_back(cb_r_out, 1u);

        reconfig_data_format_srca(cb_w0);
        pack_reconfig_data_format(cb_h);
        pack_init(cb_h);
    } else {
        compute_kernel_hw_startup<SrcOrder::Reverse>(cb_x, cb_w0, cb_h);
        cb_wait_front(cb_x, 64u);
    }

    if constexpr (MOE_16U == 0u) {
        UNPACK((llk_unpack_AB_matmul_init(cb_x, cb_w0, 0u, 4u)));
        MATH((llk_math_matmul_init<ckernel::MathFidelity::LoFi, 0>(cb_x, cb_w0, 0u, 4u)));
    }

    PACK((fused_sfpu::init()));
    PACK((fused_sfpu::load_gate_program<(MOE_16U != 0u) ? 1u : 2u>()));

    bool do_shared = (HAS_SH != 0u) && (core_num < SH_UNITS);
    uint16_t wt16[TALL];
    bool pack_is_sum = false;
    bool sum_reserved = false;

    if constexpr (HAS_SH != 0u) {
        if (do_shared) {
            cb_reserve_back(cb_sum, 64u);
            sum_reserved = true;
            run_gu_phase<MOE_16U, CB_H_FP32, TALL>(false, false, wt16);
        }
    }

    cb_wait_front(cb_route, 1u);
    uint32_t route_addr = get_tile_address(cb_route, 0u);
    uint32_t n_exp = 0u;
    UNPACK(({
        ckernel::invalidate_data_cache();
        const volatile BhFusedRoute<TALL>* rt = reinterpret_cast<const volatile BhFusedRoute<TALL>*>(route_addr);
        n_exp = rt->n_exp;
        if (n_exp > MAX_FUSED_EXPS) {
            n_exp = MAX_FUSED_EXPS;
        }
        mailbox_write(ckernel::ThreadId::MathThreadId, n_exp);
        mailbox_write(ckernel::ThreadId::PackThreadId, n_exp);
    }));
    MATH(({
        n_exp = mailbox_read(ckernel::ThreadId::UnpackThreadId);
    }));
    PACK(({
        n_exp = mailbox_read(ckernel::ThreadId::UnpackThreadId);
        ckernel::invalidate_data_cache();
    }));

    uint32_t routed_units = n_exp << UNIT_SHIFT;
    uint32_t active_routed = (routed_units < WIDE_CORES) ? routed_units : WIDE_CORES;
    uint32_t active_workers = (active_routed > SH_UNITS) ? active_routed : SH_UNITS;
    uint32_t last_rank = compute_last_pass_rank(lx, ly);
    uint32_t uid = core_num;

    if constexpr (HAS_SH != 0u) {
        if (do_shared) {
            PACK(({
                const volatile BhFusedRoute<TALL>* rt = reinterpret_cast<const volatile BhFusedRoute<TALL>*>(route_addr);
                for (uint32_t r = 0u; r < TALL; ++r) {
                    wt16[r] = rt->sh_gate_bf16[r];
                }
            }));
            bool sh_is_last = (uid >= routed_units);
            run_down_phase<true, (SH_DN_SUB4 != 0u), MOE_16U, DST_FULL, CB_H_FP32, TALL>(core_num, false, sh_is_last, wt16);
            pack_is_sum = true;
        }
    }

    if (uid < routed_units) {
        if (!sum_reserved) {
            cb_reserve_back(cb_sum, 64u);
            sum_reserved = true;
        }
        bool l1_acc = do_shared;
        while (uid < routed_units) {
            uint32_t gi = uid >> UNIT_SHIFT;
            uint32_t u = uid & UNIT_MASK;
            uint32_t nxt_uid = next_unit_uid(uid, routed_units, last_rank);
            bool is_last = (nxt_uid >= routed_units);
            PACK(({
                const volatile BhFusedRoute<TALL>* rt = reinterpret_cast<const volatile BhFusedRoute<TALL>*>(route_addr);
                for (uint32_t r = 0u; r < TALL; ++r) {
                    wt16[r] = rt->wt_bf16[gi][r];
                }
            }));
            run_gu_phase<MOE_16U, CB_H_FP32, TALL>(pack_is_sum, true, wt16);
            run_down_phase<false, false, MOE_16U, DST_FULL, CB_H_FP32, TALL>(u, l1_acc, is_last, wt16);
            pack_is_sum = true;
            l1_acc = true;
            uid = nxt_uid;
        }
    }

    PACK((fused_sfpu::restore_l11()));
    cb_pop_front(cb_x, 64u);

    if (me < 64u) {
        reconfig_data_format_srca(cb_parts);
        copy_init(cb_parts);
        pack_reconfig_l1_acc(0);
        pack_reconfig_data_format(cb_y);
        pack_init(cb_y);

        uint32_t active_tiles = (active_workers * PART_BYTES + 4095u) >> 12;
        cb_wait_front(cb_parts, MAX_HEAP_TILES);
        reduce_parts_to_y<DST_FULL, TALL>(active_tiles);
        cb_pop_front(cb_parts, MAX_HEAP_TILES);
    }
}

}

void kernel_main() {
    constexpr uint32_t has_sh = get_compile_time_arg_val(0);
    constexpr uint32_t sh_dn_sub4 = get_compile_time_arg_val(1);
    constexpr uint32_t router_bfp8 = get_compile_time_arg_val(2);
    constexpr uint32_t router_nt = get_compile_time_arg_val(3);
    constexpr uint32_t moe_16u = get_compile_time_arg_val(4);
    constexpr uint32_t dst_full = get_compile_time_arg_val(5);
    constexpr uint32_t cb_h_fp32 = get_compile_time_arg_val(6);
    constexpr uint32_t tall = get_compile_time_arg_val(7);
    run_compute_moe_dec_fused<has_sh, sh_dn_sub4, router_bfp8, router_nt, moe_16u, dst_full, cb_h_fp32, tall>();
}
