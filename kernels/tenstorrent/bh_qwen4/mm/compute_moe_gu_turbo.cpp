#include <cstdint>
#include "api/compute/compute_kernel_api.h"
#include "api/compute/tile_move_copy.h"
#include "api/compute/matmul.h"
#include "api/compute/tilize.h"
#include "api/compute/pack.h"
#include "api/compute/pack_untilize.h"
#include "api/compute/reconfig_data_format.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/silu_glu.h"
#include "internal/tt-1xx/cache.h"
#include "../bh_replay_mm.hpp"

#ifdef TRISC_MATH
static inline void bh_scale_two_dst_rows_bf16_fast(uint32_t tile_a, const uint16_t* wt16) {
    _llk_math_eltwise_sfpu_start_(tile_a);
    for (uint32_t g = 0u; g < 8u; ++g) {
        const uint32_t r0 = g << 2;
        ckernel::instrn_buffer[0] = TT_OP_SFPLOADI(0, sfpi::SFPLOADI_MOD0_FLOATB, wt16[r0 + 0u]);
        ckernel::instrn_buffer[0] = TT_OP_SFPLOADI(1, sfpi::SFPLOADI_MOD0_FLOATB, wt16[r0 + 1u]);
        ckernel::instrn_buffer[0] = TT_OP_SFPLOADI(2, sfpi::SFPLOADI_MOD0_FLOATB, wt16[r0 + 2u]);
        ckernel::instrn_buffer[0] = TT_OP_SFPLOADI(3, sfpi::SFPLOADI_MOD0_FLOATB, wt16[r0 + 3u]);
        TTI_SFPTRANSP(0, 0, 0, 0);
        sfpi::vFloat w = sfpi::l_reg[sfpi::LRegs::LReg0];
        const uint32_t base = ((g >> 2) << 4) + ((g & 3u) << 1);
        sfpi::vFloat a0 = sfpi::dst_reg[base + 0u];
        sfpi::vFloat a1 = sfpi::dst_reg[base + 1u];
        sfpi::dst_reg[base + 0u] = a0 * w;
        sfpi::dst_reg[base + 1u] = a1 * w;
        sfpi::vFloat a2 = sfpi::dst_reg[base + 8u];
        sfpi::vFloat a3 = sfpi::dst_reg[base + 9u];
        sfpi::dst_reg[base + 8u] = a2 * w;
        sfpi::dst_reg[base + 9u] = a3 * w;
        sfpi::vFloat b0 = sfpi::dst_reg[32u + base + 0u];
        sfpi::vFloat b1 = sfpi::dst_reg[32u + base + 1u];
        sfpi::dst_reg[32u + base + 0u] = b0 * w;
        sfpi::dst_reg[32u + base + 1u] = b1 * w;
        sfpi::vFloat b2 = sfpi::dst_reg[32u + base + 8u];
        sfpi::vFloat b3 = sfpi::dst_reg[32u + base + 9u];
        sfpi::dst_reg[32u + base + 8u] = b2 * w;
        sfpi::dst_reg[32u + base + 9u] = b3 * w;
    }
    _llk_math_eltwise_sfpu_done_();
}
#endif

static inline uint32_t gu_read_job_flags(uint32_t jobs_base, uint32_t idx, uint32_t wait_cnt) {
    uint32_t fl = 0u;
    UNPACK(({
        cb_wait_front(tt::CBIndex::c_2, wait_cnt);
        ckernel::invalidate_data_cache();
        const volatile uint32_t* jp = reinterpret_cast<const volatile uint32_t*>(jobs_base + ((idx & 3u) << 7));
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
        pack_untilize_init<8u>(cb_rm, cb_xh);
        uint32_t n_slices = n_tm << 3;
        for (uint32_t s = 0u; s < n_slices; ++s) {
            cb_wait_front(cb_rm, 8u);
            cb_reserve_back(cb_xh, 8u);
            pack_untilize_block<8u>(cb_rm, 1u, cb_xh);
            cb_push_back(cb_xh, 8u);
            cb_pop_front(cb_rm, 8u);
        }
        pack_untilize_uninit(cb_own_x);
        MATH((llk_math_reconfig_remap(false)));
        cb_reserve_back(cb_st0_done, 1u);
        cb_push_back(cb_st0_done, 1u);
    }

    cb_wait_front(cb_jobs, 1u);
    const uint32_t jobs_base = get_tile_address(cb_jobs, 0u);
    uint32_t made = 0u;
    bool stopped = false;
    uint16_t wt16[32];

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
        bh_replay_mm_init<false>(cb_x, cb_w0, 4u, 32u);
        UNPACK((bh_rflow::init(cb_x, cb_w0, 4u, 32u)));
        while (n < made) {
            uint32_t fl = gu_read_job_flags(jobs_base, n, 1u);
            bool is_sh = ((fl & 2u) != 0u);
            if (!is_sh) {
                MATH({
                    ckernel::invalidate_data_cache();
                    const volatile uint16_t* wp = reinterpret_cast<const volatile uint16_t*>(jobs_base + ((n & 3u) << 7) + 8u);
                    for (uint32_t r = 0u; r < 32u; ++r) {
                        wt16[r] = wp[r];
                    }
                    mailbox_write(ckernel::ThreadId::UnpackThreadId, 1u);
                });
                UNPACK({
                    (void)mailbox_read(ckernel::ThreadId::MathThreadId);
                });
            }
            cb_wait_front(cb_w0, 128u);
            cb_wait_front(cb_w1, 128u);
            cb_wait_front(cb_x, 64u);
            tile_regs_acquire();
            UNPACK((bh_rflow::row(cb_x, cb_w0, 0u, 0u)));
            bh_replay_mm_math(0u, 4u, 32u);
            UNPACK((bh_rflow::row(cb_x, cb_w1, 32u, 0u)));
            bh_replay_mm_math(0u, 4u, 32u);
            silu_glu_tile_init();
            silu_glu_tile(0u, 2u, 4u);
            silu_glu_tile(1u, 3u, 5u);
            if (!is_sh) {
                MATH((bh_scale_two_dst_rows_bf16_fast(4u, wt16)));
            }
            tile_regs_commit();
            tile_regs_wait();
            cb_reserve_back(cb_out, 2u);
            pack_tile(4u, cb_out);
            pack_tile(5u, cb_out);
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
