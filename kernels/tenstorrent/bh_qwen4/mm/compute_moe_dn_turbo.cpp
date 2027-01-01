#include <cstdint>
#include "api/compute/common.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/cb_api.h"
#include "api/compute/tile_move_copy.h"
#include "api/compute/matmul.h"
#include "api/compute/pack.h"
#include "api/compute/pack_untilize.h"
#include "api/compute/tilize.h"
#include "api/compute/reconfig_data_format.h"
#include "internal/tt-1xx/cache.h"

namespace {
constexpr uint32_t cb_h = tt::CBIndex::c_0;
constexpr uint32_t cb_w0 = tt::CBIndex::c_1;
constexpr uint32_t cb_pages = tt::CBIndex::c_2;
constexpr uint32_t cb_in = tt::CBIndex::c_3;
constexpr uint32_t cb_runs = tt::CBIndex::c_5;
constexpr uint32_t cb_w1 = tt::CBIndex::c_7;
constexpr uint32_t cb_y = tt::CBIndex::c_16;
constexpr uint32_t cb_sums = tt::CBIndex::c_17;
constexpr uint32_t cb_all = tt::CBIndex::c_18;
constexpr uint32_t cb_flat = tt::CBIndex::c_19;
constexpr uint32_t cb_tiles = tt::CBIndex::c_20;
constexpr uint32_t cb_added = tt::CBIndex::c_21;

enum : uint32_t { SUM_NOTHING = 0u, SUM_PAGE = 1u, SUM_RUN = 2u, SUM_END = 3u };
constexpr uint32_t SUM_KINDS = 4u;

#ifdef TRISC_UNPACK
inline uint32_t sum_here(uint32_t cb) {
    return uint16_t(reg_read(reinterpret_cast<uint32_t>(get_cb_tiles_received_ptr(cb))) - get_local_cb_interface(cb).tiles_acked);
}

inline uint32_t sum_first_word(uint32_t cb) {
    return *reinterpret_cast<const volatile uint32_t*>(get_tile_l1_byte_address(cb, 0u));
}

struct SumChoice {
    uint16_t begun = 0u;
    bool stopped = false;
    bool ended = false;
    uint32_t run_streak = 0u;
    uint32_t page_streak = 0u;
    uint32_t half_w_tiles = 64u;

    uint32_t page_of_y() {
        if (stopped || !sum_here(cb_pages)) {
            return SUM_NOTHING;
        }
        uint32_t what = sum_first_word(cb_pages);
        if (what & 4u) {
            stopped = true;
            cb_pop_front(cb_pages, 1u);
            return SUM_NOTHING;
        }
        uint16_t there = begun - uint16_t(reg_read(reinterpret_cast<uint32_t>(get_cb_tiles_acked_ptr(cb_y))));
        if (there > 8u || sum_here(cb_w0) < half_w_tiles || sum_here(cb_w1) < half_w_tiles) {
            return SUM_NOTHING;
        }
        return SUM_PAGE | ((what & 1u) ? SUM_KINDS : 0u);
    }

    uint32_t next() {
        for (;;) {
            ckernel::invalidate_data_cache();
            if (!ended && sum_here(cb_runs) && (stopped || run_streak < 6u || page_streak >= 2u)) {
                uint32_t pairs = sum_first_word(cb_runs);
                if (pairs != 0u) {
                    ++run_streak;
                    page_streak = 0u;
                    return SUM_RUN | (pairs * SUM_KINDS);
                }
                ended = true;
                cb_pop_front(cb_runs, 1u);
            }
            if (uint32_t what = page_of_y()) {
                begun += 8u;
                ++page_streak;
                run_streak = 0u;
                return what;
            }
            if (!ended && sum_here(cb_runs)) {
                uint32_t pairs = sum_first_word(cb_runs);
                if (pairs != 0u) {
                    ++run_streak;
                    page_streak = 0u;
                    return SUM_RUN | (pairs * SUM_KINDS);
                }
                ended = true;
                cb_pop_front(cb_runs, 1u);
            }
            run_streak = 0u;
            page_streak = 0u;
            if (stopped && ended) {
                return SUM_END;
            }
        }
    }
};
#endif

#ifdef TRISC_PACK
inline void sum_add_dst(const volatile uint16_t* row, uint32_t first, uint32_t pairs) {
    const uint32_t sums = get_local_cb_interface(cb_sums).fifo_wr_ptr - 1u;
    const uint32_t last = first + 16u;
    for (uint32_t k = first, r = 0u; k < pairs && k < last; ++k, r += 16u) {
        TT_SETADC(p_setadc::PAC, p_setadc::CH_0, p_setadc::SET_W, r >> 6);
        TT_SETADC(p_setadc::PAC, p_setadc::CH_0, p_setadc::SET_Z, (r >> 4) & 3u);
        ckernel::packer::program_packer_destination(sums + static_cast<uint32_t>(row[k]) * 64u);
        ckernel::ckernel_template::run();
    }
    TTI_SETADCZW(p_setadc::PAC, 0, 0, 0, 0, 0b0101);
}
#endif

inline void sum_multiply(uint32_t kt, bool last) {
    const uint32_t half_k = kt >> 1;
    cb_wait_front(cb_h, kt);
    cb_reserve_back(cb_y, 8u);
    for (uint32_t part = 0u; part < 2u; ++part) {
        tile_regs_acquire();
        UNPACK(({
            for (uint32_t k = 0u; k < half_k; ++k) {
                llk_unpack_AB_matmul(cb_h, cb_w0, k, (part << 2) + (k << 3), 4u, 1u, 1u);
            }
            for (uint32_t k = half_k; k < kt; ++k) {
                llk_unpack_AB_matmul(cb_h, cb_w1, k, (part << 2) + ((k - half_k) << 3), 4u, 1u, 1u);
            }
        }));
        MATH((llk_math_matmul<ckernel::MathFidelity::LoFi, 0>(0u, 4u, 1u, kt)));
        tile_regs_commit();
        tile_regs_wait();
        pack_untilize_dest<4u, 8u>(cb_y, 1u, part);
        tile_regs_release();
    }
    cb_push_back(cb_y, 8u);
    UNPACK((ckernel::unpacker::wait_for_idle()));
    cb_pop_front(cb_h, kt);
    cb_pop_front(cb_pages, 1u);
    if (last) {
        cb_pop_front(cb_w0, half_k << 3);
        cb_pop_front(cb_w1, half_k << 3);
    }
}

inline void sum_add_run(uint32_t pairs, uint32_t at) {
    uint32_t tiles = (pairs + 3u) >> 2;
    cb_wait_front(cb_in, tiles);
    PACK((invalidate_l1_cache()));
    for (uint32_t t = 0u; t < tiles; t += 4u) {
        tile_regs_acquire();
        for (uint32_t i = 0u; i < 4u && t + i < tiles; ++i) {
            copy_tile(cb_in, t + i, i);
        }
        tile_regs_commit();
        tile_regs_wait();
        PACK((sum_add_dst(reinterpret_cast<const volatile uint16_t*>(at + 4u), t << 2, pairs)));
        tile_regs_release();
    }
    cb_pop_front(cb_in, tiles);
    cb_pop_front(cb_runs, 1u);
    cb_reserve_back(cb_added, 1u);
    cb_push_back(cb_added, 1u);
}

inline void sum_lay_out(uint32_t high) {
    if (high == 0u) {
        return;
    }
    cb_reserve_back(cb_all, high << 3);
    cb_push_back(cb_all, high << 3);
    cb_wait_front(cb_all, high << 3);
    pack_reconfig_l1_acc(0);
    for (uint32_t t = 0u; t < high; ++t) {
        reconfig_data_format_srca(cb_all);
        pack_reconfig_data_format(cb_flat);
        copy_init(cb_all);
        pack_init(cb_flat);
        cb_reserve_back(cb_flat, 8u);
        for (uint32_t k = 0u; k < 8u; k += 4u) {
            tile_regs_acquire();
            for (uint32_t i = 0u; i < 4u; ++i) {
                copy_tile(cb_all, (t << 3) + k + i, i);
            }
            tile_regs_commit();
            tile_regs_wait();
            for (uint32_t i = 0u; i < 4u; ++i) {
                pack_tile(i, cb_flat);
            }
            tile_regs_release();
        }
        cb_push_back(cb_flat, 8u);

        reconfig_data_format_srca(cb_flat);
        pack_reconfig_data_format(cb_tiles);
        tilize_init(cb_flat, 8u, cb_tiles);
        cb_wait_front(cb_flat, 8u);
        cb_reserve_back(cb_tiles, 8u);
        tilize_block(cb_flat, 8u, cb_tiles);
        cb_push_back(cb_tiles, 8u);
        tilize_uninit(cb_flat, cb_tiles);
        cb_pop_front(cb_flat, 8u);
    }
    cb_pop_front(cb_all, high << 3);
}

template <uint32_t SH_DN_SUB4>
inline void run_shared_down(uint32_t kt, uint32_t high) {
    if (high == 0u) {
        return;
    }
    const uint32_t half_k = kt >> 1;
    const uint32_t half_w = half_k << 3;
    cb_wait_front(cb_w0, half_w);
    cb_wait_front(cb_w1, half_w);
    reconfig_data_format<SrcOrder::Reverse>(cb_h, cb_w0);
    pack_reconfig_data_format(cb_tiles);
    pack_init(cb_tiles);
    UNPACK((llk_unpack_AB_matmul_init(cb_h, cb_w0, 0u, 4u)));
    MATH((llk_math_matmul_init<ckernel::MathFidelity::LoFi, 0>(cb_h, cb_w0, 0u, 4u)));
    for (uint32_t t = 0u; t < high; ++t) {
        cb_wait_front(cb_h, kt);
        cb_reserve_back(cb_tiles, 8u);
        for (uint32_t part = 0u; part < 2u; ++part) {
            tile_regs_acquire();
            if constexpr (SH_DN_SUB4 != 0u) {
                UNPACK(({
                    uint32_t wcb = (part == 0u) ? cb_w0 : cb_w1;
                    for (uint32_t k = 0u; k < kt; ++k) {
                        llk_unpack_AB_matmul(cb_h, wcb, k, k << 2, 4u, 1u, 1u);
                    }
                }));
            } else {
                UNPACK(({
                    for (uint32_t k = 0u; k < half_k; ++k) {
                        llk_unpack_AB_matmul(cb_h, cb_w0, k, (part << 2) + (k << 3), 4u, 1u, 1u);
                    }
                    for (uint32_t k = half_k; k < kt; ++k) {
                        llk_unpack_AB_matmul(cb_h, cb_w1, k, (part << 2) + ((k - half_k) << 3), 4u, 1u, 1u);
                    }
                }));
            }
            MATH((llk_math_matmul<ckernel::MathFidelity::LoFi, 0>(0u, 4u, 1u, kt)));
            tile_regs_commit();
            tile_regs_wait();
            for (uint32_t i = 0u; i < 4u; ++i) {
                pack_tile(i, cb_tiles);
            }
            tile_regs_release();
        }
        cb_push_back(cb_tiles, 8u);
        UNPACK((ckernel::unpacker::wait_for_idle()));
        cb_pop_front(cb_h, kt);
    }
    UNPACK((ckernel::unpacker::wait_for_idle()));
    cb_pop_front(cb_w0, half_w);
    cb_pop_front(cb_w1, half_w);
}
}

void kernel_main() {
    constexpr uint32_t has_sh = get_compile_time_arg_val(0);
    constexpr uint32_t sh_dn_sub4 = get_compile_time_arg_val(1);
    uint32_t kt = get_arg_val<uint32_t>(0);
    uint32_t my_high = get_arg_val<uint32_t>(1);

    compute_kernel_hw_startup<SrcOrder::Reverse>(cb_h, cb_w0, cb_y);
    pack_untilize_dest_init<4u, 8u>(cb_y);
    const uint32_t said = get_tile_address(cb_runs, 0u);
    UNPACK(SumChoice choice);
    UNPACK((choice.half_w_tiles = (kt >> 1) << 3));
    uint32_t before = SUM_NOTHING;
    uint32_t nth = 0u;

    for (;;) {
        uint32_t what = 0u;
        UNPACK(({
            what = choice.next();
            mailbox_write(ckernel::ThreadId::MathThreadId, what);
            mailbox_write(ckernel::ThreadId::PackThreadId, what);
        }));
        MATH((what = mailbox_read(ckernel::ThreadId::UnpackThreadId)));
        PACK((what = mailbox_read(ckernel::ThreadId::UnpackThreadId)));
        uint32_t kind = what & 3u;
        if (kind == SUM_END) {
            break;
        }
        if (kind != before) {
            if (kind == SUM_RUN) {
                reconfig_data_format_srca(cb_in);
                copy_init(cb_in);
                pack_untilize_uninit(cb_sums);
                pack_reconfig_l1_acc(1);
            } else {
                if (before == SUM_RUN) {
                    pack_reconfig_l1_acc(0);
                    pack_untilize_dest_init<4u, 8u, false, 32u, false, false>(cb_y);
                }
                reconfig_data_format<SrcOrder::Reverse>(cb_h, cb_w0);
                UNPACK((llk_unpack_AB_matmul_init(cb_h, cb_w0, 0u, 4u)));
                MATH((llk_math_matmul_init<ckernel::MathFidelity::LoFi, 0>(cb_h, cb_w0, 0u, 4u)));
            }
            before = kind;
        }
        if (kind == SUM_RUN) {
            sum_add_run(what >> 2, said + ((nth++ & 7u) << 7));
        } else {
            sum_multiply(kt, (what >> 2) != 0u);
        }
    }

    if (before != SUM_RUN) {
        pack_untilize_uninit(cb_sums);
    }
    sum_lay_out(my_high);
    if constexpr (has_sh != 0u) {
        run_shared_down<sh_dn_sub4>(kt, my_high);
    }
}
