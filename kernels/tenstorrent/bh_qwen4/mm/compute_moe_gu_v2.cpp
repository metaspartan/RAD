#include <cstdint>
#include "api/compute/compute_kernel_api.h"
#include "api/compute/tile_move_copy.h"
#include "api/compute/matmul.h"
#include "api/compute/tilize.h"
#include "api/compute/pack.h"
#include "api/compute/pack_untilize.h"
#include "api/compute/reconfig_data_format.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "internal/tt-1xx/cache.h"
#include "../bh_replay_mm.hpp"
#ifdef TRISC_PACK
#include "ckernel_addrmod.h"
#include "sfpu/ckernel_sfpu_converter.h"
#endif

#ifdef TRISC_PACK
namespace gu_sfpu {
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

sfpi_inline vFloat load(uint32_t i) {
    return sfpi::dst_reg[i].mode<sfpi::DataLayout::F32>();
}

sfpi_inline void store(uint32_t i, vFloat x) {
    sfpi::dst_reg[i].mode<sfpi::DataLayout::F32>() = x;
}

constexpr uint32_t at(uint32_t right, uint32_t g, uint32_t odd) {
    return 16u * (g >> 2) + 8u * right + 2u * (g & 3u) + odd;
}

sfpi_inline vFloat across_bf16(const volatile uint16_t* wp, uint32_t g) {
    const uint32_t r0 = g << 2;
    ckernel::instrn_buffer[0] = TT_OP_SFPLOADI(0, sfpi::SFPLOADI_MOD0_FLOATB, wp[r0 + 0u]);
    ckernel::instrn_buffer[0] = TT_OP_SFPLOADI(1, sfpi::SFPLOADI_MOD0_FLOATB, wp[r0 + 1u]);
    ckernel::instrn_buffer[0] = TT_OP_SFPLOADI(2, sfpi::SFPLOADI_MOD0_FLOATB, wp[r0 + 2u]);
    ckernel::instrn_buffer[0] = TT_OP_SFPLOADI(3, sfpi::SFPLOADI_MOD0_FLOATB, wp[r0 + 3u]);
    TTI_SFPTRANSP(0, 0, 0, 0);
    return sfpi::l_reg[sfpi::LRegs::LReg0];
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

inline void gate_two_tiles(uint32_t rows) {
    constexpr uint32_t length = 31u;
    constexpr uint32_t f32 = sfpi::SFPLOAD_MOD0_FMT_FP32;
    constexpr uint32_t zero = p_sfpu::LCONST_0;
    constexpr uint32_t unity = p_sfpu::LCONST_1;
    constexpr uint32_t up = 128u;
    const uint32_t faces = (rows > 16u) ? 4u : 2u;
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
    for (uint32_t c = 0u; c < 2u; ++c) {
        begin_vectors(c);
        for (uint32_t f = 0u; f < faces; ++f) {
            const uint32_t face_row_base = (f >= 2u) ? 16u : 0u;
            for (uint32_t g = 0u; g < 4u; ++g) {
                if (face_row_base + (g << 2) < rows) {
                    TTI_REPLAY(0, length, 0, 0);
                    TTI_SFPSTORE(2, f32, ADDR_MOD_7, 0);
                    TTI_SFPSTORE(3, f32, ADDR_MOD_7, 2);
                }
                sfpi::dst_reg += 2;
            }
        }
        end_vectors();
    }
    TTI_SFPLOADI(0, sfpi::SFPLOADI_MOD0_FLOATB, 0xbf80);
    TTI_SFPCONFIG(0, 11, 0);
}

inline void activate(uint32_t j_addr) {
    ckernel::invalidate_data_cache();
    const volatile uint32_t* jp = reinterpret_cast<const volatile uint32_t*>(j_addr);
    const uint32_t rows = jp[1];
    const volatile uint16_t* wp = reinterpret_cast<const volatile uint16_t*>(j_addr + 8u);
    gate_two_tiles(rows);
    constexpr float scale = 1.0088f * 0.5f;
    const uint32_t n_grp = (rows + 3u) >> 2;
    begin_vectors(0u);
    for (uint32_t g = 0u; g < n_grp; ++g) {
        vFloat weight = across_bf16(wp, g);
        weight *= scale;
        for (uint32_t c = 0u; c < 2u; ++c) {
            for (uint32_t right = 0u; right < 2u; ++right) {
                const uint32_t i = at(right, g, 0u);
                vFloat even = load(32u * c + i);
                vFloat odd = load(32u * c + i + 1u);
                even *= weight;
                odd *= weight;
                store(32u * c + i, even);
                store(32u * c + i + 1u, odd);
            }
        }
    }
    end_vectors();
}
}
#endif

static inline uint32_t gu_read_job_flags(uint32_t jobs_base, uint32_t idx, uint32_t wait_cnt) {
    uint32_t fl = 0u;
    UNPACK(({
        cb_wait_front(tt::CBIndex::c_2, wait_cnt);
        ckernel::invalidate_data_cache();
        const volatile uint32_t* jp = reinterpret_cast<const volatile uint32_t*>(jobs_base + ((idx & 7u) << 7));
        fl = jp[0];
        mailbox_write(ckernel::ThreadId::MathThreadId, fl);
        mailbox_write(ckernel::ThreadId::PackThreadId, fl);
    }));
    MATH((fl = mailbox_read(ckernel::ThreadId::UnpackThreadId)));
    PACK((fl = mailbox_read(ckernel::ThreadId::UnpackThreadId)));
    return fl;
}

void kernel_main() {
    uint32_t n_tm = get_arg_val<uint32_t>(0);

    constexpr tt::CBIndex cb_x = tt::CBIndex::c_0;
    constexpr tt::CBIndex cb_own_x = tt::CBIndex::c_1;
    constexpr tt::CBIndex cb_jobs = tt::CBIndex::c_2;
    constexpr tt::CBIndex cb_rm = tt::CBIndex::c_4;
    constexpr tt::CBIndex cb_st0_done = tt::CBIndex::c_6;
    constexpr tt::CBIndex cb_xh = tt::CBIndex::c_7;
    constexpr tt::CBIndex cb_w0 = tt::CBIndex::c_8;
    constexpr tt::CBIndex cb_w1 = tt::CBIndex::c_9;
    constexpr tt::CBIndex cb_out = tt::CBIndex::c_16;

    compute_kernel_hw_startup<SrcOrder::Reverse>(cb_x, cb_w0, cb_xh);

    if (n_tm > 0u) {
        reconfig_data_format_srca(cb_rm);
        pack_reconfig_data_format(cb_xh);
        pack_untilize_dest_init<4u, 8u>(cb_xh);
        copy_init(cb_rm);
        uint32_t n_slices = n_tm << 3;
        for (uint32_t s = 0u; s < n_slices; ++s) {
            cb_wait_front(cb_rm, 8u);
            cb_reserve_back(cb_xh, 8u);
            for (uint32_t part = 0u; part < 2u; ++part) {
                tile_regs_acquire();
                for (uint32_t i = 0u; i < 4u; ++i) {
                    copy_tile(cb_rm, (part << 2) + i, i);
                }
                tile_regs_commit();
                tile_regs_wait();
                pack_untilize_dest<4u, 8u>(cb_xh, 1u, part);
                tile_regs_release();
            }
            cb_push_back(cb_xh, 8u);
            cb_pop_front(cb_rm, 8u);
        }
        pack_untilize_uninit(cb_own_x);
        MATH((llk_math_reconfig_remap(false)));
        cb_reserve_back(cb_st0_done, 1u);
        cb_push_back(cb_st0_done, 1u);
    }

    PACK((gu_sfpu::init()));

    cb_wait_front(cb_jobs, 1u);
    const uint32_t jobs_base = get_tile_address(cb_jobs, 0u);
    uint32_t made = 0u;
    bool stopped = false;

    for (uint32_t n = 0u;; ) {
        if (!stopped && made == n) {
            bool til_active = false;
            while (!stopped && made < n + 2u) {
                uint32_t fl = gu_read_job_flags(jobs_base, made, (made - n) + 1u);
                if (fl & 4u) {
                    stopped = true;
                    break;
                }
                if (!til_active) {
                    reconfig_data_format_srca(cb_rm);
                    pack_reconfig_data_format(cb_own_x);
                    tilize_init(cb_rm, 8u, cb_own_x);
                    til_active = true;
                }
                cb_wait_front(cb_rm, 8u);
                cb_reserve_back(cb_own_x, 8u);
                tilize_block(cb_rm, 8u, cb_own_x);
                cb_push_back(cb_own_x, 8u);
                cb_pop_front(cb_rm, 8u);
                ++made;
            }
            if (til_active) {
                tilize_uninit(cb_rm, cb_own_x);
            }
        }
        if (n == made) {
            break;
        }

        reconfig_data_format<SrcOrder::Reverse>(cb_x, cb_w0);
        pack_reconfig_data_format(cb_out);
        PACK((gu_sfpu::init()));
        bh_replay_mm_init<false>(cb_x, cb_w0, 4u, 32u);
        UNPACK((bh_rflow::init(cb_x, cb_w0, 4u, 32u)));
        while (n < made) {
            uint32_t fl = gu_read_job_flags(jobs_base, n, 1u);
            cb_wait_front(cb_w0, 128u);
            cb_wait_front(cb_w1, 128u);
            cb_wait_front(cb_x, 64u);
            tile_regs_acquire();
            UNPACK((bh_rflow::row(cb_x, cb_w0, 0u, 0u)));
            bh_replay_mm_math(0u, 4u, 32u);
            UNPACK((bh_rflow::row(cb_x, cb_w1, 32u, 0u)));
            bh_replay_mm_math(0u, 4u, 32u);
            tile_regs_commit();
            cb_reserve_back(cb_out, 2u);
            PACK((gu_sfpu::await_math()));
            PACK((gu_sfpu::activate(jobs_base + ((n & 7u) << 7))));
            PACK((gu_sfpu::await_vectors()));
            pack_tile(0u, cb_out);
            pack_tile(1u, cb_out);
            cb_push_back(cb_out, 2u);
            tile_regs_release();
            UNPACK((ckernel::unpacker::wait_for_idle()));
            cb_pop_front(cb_x, 64u);
            cb_pop_front(cb_jobs, 1u);
            if (fl & 1u) {
                cb_pop_front(cb_w0, 128u);
                cb_pop_front(cb_w1, 128u);
            }
            ++n;
        }
        UNPACK((bh_rflow::reset()));
    }

    cb_pop_front(cb_jobs, 1u);
    if (n_tm > 0u) {
        cb_wait_front(cb_xh, n_tm << 6);
        cb_pop_front(cb_xh, n_tm << 6);
    }
}
