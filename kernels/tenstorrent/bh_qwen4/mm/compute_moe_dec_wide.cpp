#include <cstdint>
#include "api/compute/compute_kernel_api.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/common.h"
#include "api/compute/cb_api.h"
#include "api/compute/tile_move_copy.h"
#include "api/compute/matmul.h"
#include "api/compute/pack.h"
#include "api/compute/reconfig_data_format.h"
#include "api/compute/silu_glu.h"
#include "internal/tt-1xx/cache.h"
#include "../bh_qwen4_layout.hpp"

namespace {

constexpr uint32_t WIDE_CORES = 110u;

constexpr tt::CBIndex cb_x = tt::CBIndex::c_0;
constexpr tt::CBIndex cb_w0 = tt::CBIndex::c_1;
constexpr tt::CBIndex cb_w1 = tt::CBIndex::c_2;
constexpr tt::CBIndex cb_route = tt::CBIndex::c_3;
constexpr tt::CBIndex cb_h = tt::CBIndex::c_4;
constexpr tt::CBIndex cb_parts = tt::CBIndex::c_6;
constexpr tt::CBIndex cb_sum = tt::CBIndex::c_16;
constexpr tt::CBIndex cb_y = tt::CBIndex::c_17;

static inline uint32_t next_zigzag_uid(uint32_t uid) {
    uint32_t pass = (uid / WIDE_CORES) + 1u;
    return (2u * pass * WIDE_CORES) - 1u - uid;
}

static inline uint32_t compute_routed_workers(uint32_t n_groups, uint32_t has_sh) {
    uint32_t r = n_groups << 3;
    if (has_sh == 0u) {
        return (r < WIDE_CORES) ? r : WIDE_CORES;
    }
    uint32_t total = 8u + r;
    if (total <= 8u) {
        return 0u;
    }
    if (total <= WIDE_CORES) {
        return total - 8u;
    }
    if (total <= (2u * WIDE_CORES - 8u)) {
        return WIDE_CORES - 8u;
    }
    if (total < 2u * WIDE_CORES) {
        return (WIDE_CORES - 8u) + (total - (2u * WIDE_CORES - 8u));
    }
    return WIDE_CORES;
}

static inline bool has_any_routed(uint32_t core_num, uint32_t n_groups, uint32_t has_sh) {
    uint32_t r = n_groups << 3;
    if (has_sh == 0u) {
        return core_num < r;
    }
    uint32_t total = 8u + r;
    if (core_num >= 8u) {
        return core_num < total;
    }
    return ((2u * WIDE_CORES - 1u) - core_num) < total;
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

#ifdef TRISC_MATH
sfpi_inline sfpi::vFloat f32_load(uint32_t i) {
    return sfpi::dst_reg[i].mode<sfpi::DataLayout::F32>();
}

sfpi_inline void f32_store(uint32_t i, sfpi::vFloat x) {
    sfpi::dst_reg[i].mode<sfpi::DataLayout::F32>() = x;
}

template <uint32_t TALL>
static inline void scale_two_dst_rows_f32(const uint16_t* wt16) {
    constexpr uint32_t N_GRPS = TALL >> 2;
    _llk_math_eltwise_sfpu_start_(0);
    for (uint32_t g = 0u; g < N_GRPS; ++g) {
        const uint32_t r0 = g << 2;
        ckernel::instrn_buffer[0] = TT_OP_SFPLOADI(0, sfpi::SFPLOADI_MOD0_FLOATB, wt16[r0 + 0u]);
        ckernel::instrn_buffer[0] = TT_OP_SFPLOADI(1, sfpi::SFPLOADI_MOD0_FLOATB, wt16[r0 + 1u]);
        ckernel::instrn_buffer[0] = TT_OP_SFPLOADI(2, sfpi::SFPLOADI_MOD0_FLOATB, wt16[r0 + 2u]);
        ckernel::instrn_buffer[0] = TT_OP_SFPLOADI(3, sfpi::SFPLOADI_MOD0_FLOATB, wt16[r0 + 3u]);
        TTI_SFPTRANSP(0, 0, 0, 0);
        sfpi::vFloat w = sfpi::l_reg[sfpi::LRegs::LReg0];
        const uint32_t base = g << 1;
        f32_store(base + 0u, f32_load(base + 0u) * w);
        f32_store(base + 1u, f32_load(base + 1u) * w);
        f32_store(base + 8u, f32_load(base + 8u) * w);
        f32_store(base + 9u, f32_load(base + 9u) * w);
        f32_store(32u + base + 0u, f32_load(32u + base + 0u) * w);
        f32_store(32u + base + 1u, f32_load(32u + base + 1u) * w);
        f32_store(32u + base + 8u, f32_load(32u + base + 8u) * w);
        f32_store(32u + base + 9u, f32_load(32u + base + 9u) * w);
    }
    _llk_math_eltwise_sfpu_done_();
}

template <uint32_t TALL, bool FIRST>
static inline void pile_parts(uint32_t count) {
    _llk_math_eltwise_sfpu_start_(0);
#pragma GCC unroll 4
    for (uint32_t i = 0u; i < TALL; i += 4u) {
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
        for (uint32_t t = 1u; t <= count; ++t) {
            uint32_t tb = t << 5;
            for (uint32_t v = i; v < 32u; v += TALL) {
                a += f32_load(tb + v + 0u);
                b += f32_load(tb + v + 1u);
                c += f32_load(tb + v + 2u);
                d += f32_load(tb + v + 3u);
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
    _llk_math_eltwise_sfpu_start_(0);
    if constexpr (TALL == 8u) {
        for (uint32_t i = 0u; i < 4u; ++i) {
            f32_store(8u + i, f32_load(4u + i));
        }
        for (uint32_t i = 4u; i < 8u; ++i) {
            f32_store(i, 0.0f);
        }
        for (uint32_t i = 12u; i < 32u; ++i) {
            f32_store(i, 0.0f);
        }
    } else {
        for (uint32_t i = 16u; i < 32u; ++i) {
            f32_store(i, 0.0f);
        }
    }
    _llk_math_eltwise_sfpu_done_();
}

static inline void zero_dst0() {
    _llk_math_eltwise_sfpu_start_(0);
    for (uint32_t i = 0u; i < 32u; ++i) {
        f32_store(i, 0.0f);
    }
    _llk_math_eltwise_sfpu_done_();
}
#endif

template <uint32_t TALL, bool IS_SHARED, bool SUB4_LAYOUT>
static inline void run_one_unit(
    uint32_t u,
    bool l1_acc,
    bool reconfig_pack_h,
    const uint16_t* wt16
) {
    if (reconfig_pack_h) {
        pack_reconfig_l1_acc(0);
        pack_reconfig_data_format(cb_h);
        pack_init(cb_h);
    }
    UNPACK((llk_unpack_AB_matmul_init(cb_x, cb_w0, 0u, 4u)));
    MATH((llk_math_matmul_init<ckernel::MathFidelity::LoFi, 0>(cb_x, cb_w0, 0u, 4u)));

    tile_regs_acquire();
    for (uint32_t cp = 0u; cp < 8u; ++cp) {
        wait_w(16u);
        UNPACK(({
            uint32_t k0 = cp << 3;
            for (uint32_t ki = 0u; ki < 4u; ++ki) {
                llk_unpack_AB_matmul(cb_x, cb_w0, k0 + ki, ki << 2, 4u, 1u, 1u);
            }
        }));
        MATH((llk_math_matmul<ckernel::MathFidelity::LoFi, 0>(0u, 4u, 1u, 4u)));
        wait_w(32u);
        UNPACK(({
            uint32_t k0 = (cp << 3) + 4u;
            for (uint32_t ki = 0u; ki < 4u; ++ki) {
                llk_unpack_AB_matmul(cb_x, cb_w0, k0 + ki, 16u + (ki << 2), 4u, 1u, 1u);
            }
        }));
        MATH((llk_math_matmul<ckernel::MathFidelity::LoFi, 0>(0u, 4u, 1u, 4u)));
        pop_w(32u);
    }

    silu_glu_tile_init();
    silu_glu_tile(0u, 2u, 0u);
    silu_glu_tile(1u, 3u, 1u);
    if constexpr (!IS_SHARED) {
        MATH((scale_two_dst_rows_f32<TALL>(wt16)));
    }
    tile_regs_commit();

    cb_reserve_back(cb_h, 2u);
    tile_regs_wait();
    pack_tile<true>(0u, cb_h, 0u);
    pack_tile<true>(1u, cb_h, 1u);
    tile_regs_release();
    cb_push_back(cb_h, 2u);

    cb_wait_front(cb_h, 2u);
    pack_reconfig_data_format(cb_sum);
    pack_init(cb_sum);
    pack_reconfig_l1_acc(l1_acc ? 1 : 0);
    UNPACK((llk_unpack_AB_matmul_init(cb_h, cb_w0, 0u, 4u)));
    MATH((llk_math_matmul_init<ckernel::MathFidelity::LoFi, 0>(cb_h, cb_w0, 0u, 4u)));

    for (uint32_t p = 0u; p < 8u; ++p) {
        uint32_t b = (u + p) & 7u;
        uint32_t n0 = b << 3;
        wait_w(16u);
        for (uint32_t half = 0u; half < 2u; ++half) {
            tile_regs_acquire();
            UNPACK(({
                if constexpr (SUB4_LAYOUT) {
                    uint32_t base = half << 3;
                    llk_unpack_AB_matmul(cb_h, cb_w0, 0u, base, 4u, 1u, 1u);
                    llk_unpack_AB_matmul(cb_h, cb_w0, 1u, base + 4u, 4u, 1u, 1u);
                } else {
                    uint32_t base = half << 2;
                    llk_unpack_AB_matmul(cb_h, cb_w0, 0u, base, 4u, 1u, 1u);
                    llk_unpack_AB_matmul(cb_h, cb_w0, 1u, base + 8u, 4u, 1u, 1u);
                }
            }));
            MATH((llk_math_matmul<ckernel::MathFidelity::LoFi, 0>(0u, 4u, 1u, 2u)));
            tile_regs_commit();
            tile_regs_wait();
            uint32_t out_off = n0 + (half << 2);
            for (uint32_t i = 0u; i < 4u; ++i) {
                pack_tile<true>(i, cb_sum, out_off + i);
            }
            tile_regs_release();
        }
        pop_w(16u);
    }

    cb_pop_front(cb_h, 2u);
}

template <uint32_t TALL>
static inline void reduce_parts_to_y(uint32_t start_tile, uint32_t n_tiles) {
    tile_regs_acquire();
    if (n_tiles == 0u) {
        MATH((zero_dst0()));
    } else {
        for (uint32_t t = 0u; t < n_tiles; t += 3u) {
            uint32_t cnt = (n_tiles - t >= 3u) ? 3u : (n_tiles - t);
            for (uint32_t i = 0u; i < cnt; ++i) {
                copy_tile(cb_parts, start_tile + t + i, 1u + i);
            }
            if (t == 0u) {
                MATH((pile_parts<TALL, true>(cnt)));
            } else {
                MATH((pile_parts<TALL, false>(cnt)));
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

template <uint32_t TALL, uint32_t HAS_SH, uint32_t SH_DN_SUB4>
static inline void run_compute_moe_dec_wide() {
    uint32_t me = get_arg_val<uint32_t>(0);
    uint32_t core_num = get_arg_val<uint32_t>(1);

    constexpr uint32_t PART_BYTES = TALL * 32u * 4u;
    constexpr uint32_t MAX_BUCKETS = (TALL == 8u) ? 66u : 129u;
    constexpr uint32_t MAX_HEAP_TILES = (TALL == 8u) ? 28u : 55u;
    constexpr uint32_t SH_HEAP_TILES = (TALL == 8u) ? 16u : 32u;
    constexpr uint32_t SH_TILES_PER_OUT = (TALL == 8u) ? 2u : 4u;
    constexpr uint32_t SH_UNITS = (HAS_SH != 0u) ? 8u : 0u;

    compute_kernel_hw_startup<SrcOrder::Reverse>(cb_x, cb_w0, cb_h);
    silu_glu_tile_init();

    cb_wait_front(cb_route, 1u);
    uint32_t route_addr = get_tile_address(cb_route, 0u);
    uint32_t n_groups = 0u;
    UNPACK(({
        ckernel::invalidate_data_cache();
        const volatile BhRouteMeta* rt = reinterpret_cast<const volatile BhRouteMeta*>(route_addr);
        n_groups = rt->n_exp_groups;
        if (n_groups > MAX_BUCKETS) {
            n_groups = MAX_BUCKETS;
        }
        mailbox_write(ckernel::ThreadId::MathThreadId, n_groups);
        mailbox_write(ckernel::ThreadId::PackThreadId, n_groups);
    }));
    MATH(({
        n_groups = mailbox_read(ckernel::ThreadId::UnpackThreadId);
        ckernel::invalidate_data_cache();
    }));
    PACK(({
        n_groups = mailbox_read(ckernel::ThreadId::UnpackThreadId);
    }));

    cb_wait_front(cb_x, 64u);

    uint32_t total_units = SH_UNITS + (n_groups << 3);
    bool do_shared = (HAS_SH != 0u) && (core_num < 8u);
    bool do_routed = has_any_routed(core_num, n_groups, HAS_SH);
    bool pack_is_sum = false;
    uint16_t wt16[TALL];

    if constexpr (HAS_SH != 0u) {
        if (do_shared) {
            cb_reserve_back(cb_sum, 64u);
            run_one_unit<TALL, true, (SH_DN_SUB4 != 0u)>(core_num, false, false, wt16);
            cb_push_back(cb_sum, 64u);
            pack_is_sum = true;
        }
    }

    if (do_routed) {
        cb_reserve_back(cb_sum, 64u);
        uint32_t uid = do_shared ? next_zigzag_uid(core_num) : core_num;
        bool first_routed = true;
        while (uid < total_units) {
            uint32_t r_uid = uid - SH_UNITS;
            uint32_t gi = r_uid >> 3;
            uint32_t u = r_uid & 7u;
            MATH(({
                const volatile BhRouteMeta* rt = reinterpret_cast<const volatile BhRouteMeta*>(route_addr);
                uint32_t bi = rt->exp_groups[gi].b_start;
                for (uint32_t r = 0u; r < TALL; ++r) {
                    wt16[r] = 0u;
                }
                if (bi < MAX_BUCKETS) {
                    const volatile BhBucketMeta& bm = rt->buckets[bi];
                    uint32_t cnt = bm.cnt;
                    if (cnt > 32u) {
                        cnt = 32u;
                    }
                    for (uint32_t j = 0u; j < cnt; ++j) {
                        uint32_t tr = bm.tok[j] & 31u;
                        if (tr < TALL) {
                            wt16[tr] = bm.wt_bf16[j];
                        }
                    }
                }
            }));
            run_one_unit<TALL, false, false>(u, !first_routed, pack_is_sum, wt16);
            pack_is_sum = true;
            first_routed = false;
            uid = next_zigzag_uid(uid);
        }
        cb_push_back(cb_sum, 64u);
    }

    cb_pop_front(cb_x, 64u);

    bool is_moe_red = (me < 64u);
    bool is_sh_red = (HAS_SH != 0u) && (me >= 64u) && (me < 72u);

    if (is_moe_red || is_sh_red) {
        reconfig_data_format_srca(cb_parts);
        copy_init(cb_parts);
        pack_reconfig_l1_acc(0);
        pack_reconfig_data_format(cb_y);
        pack_init(cb_y);

        if (is_moe_red) {
            uint32_t routed_workers = compute_routed_workers(n_groups, HAS_SH);
            uint32_t active_tiles = (routed_workers * PART_BYTES + 4095u) >> 12;
            cb_wait_front(cb_parts, MAX_HEAP_TILES);
            reduce_parts_to_y<TALL>(0u, active_tiles);
            cb_pop_front(cb_parts, MAX_HEAP_TILES);
        } else {
            cb_wait_front(cb_parts, SH_HEAP_TILES);
            for (uint32_t j = 0u; j < 8u; ++j) {
                reduce_parts_to_y<TALL>(j * SH_TILES_PER_OUT, SH_TILES_PER_OUT);
            }
            cb_pop_front(cb_parts, SH_HEAP_TILES);
        }
    }
}

}

void kernel_main() {
    constexpr uint32_t tall = get_compile_time_arg_val(0);
    constexpr uint32_t has_sh = get_compile_time_arg_val(1);
    constexpr uint32_t sh_dn_sub4 = get_compile_time_arg_val(2);
    run_compute_moe_dec_wide<tall, has_sh, sh_dn_sub4>();
}
