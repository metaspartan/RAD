#include <cstdint>
#include "api/compute/common.h"
#include "api/compute/compute_kernel_api.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/reconfig_data_format.h"
#include "api/compute/tile_move_copy.h"
#include "api/compute/matmul.h"
#include "api/compute/eltwise_binary.h"
#include "api/compute/eltwise_binary_sfpu.h"
#include "api/compute/bcast.h"
#include "api/compute/reduce.h"
#include "api/compute/eltwise_unary/rsqrt.h"
#include "api/compute/eltwise_unary/relu.h"
#include "api/compute/eltwise_unary/binop_with_scalar.h"
#include "api/compute/pack.h"
#include "internal/tt-1xx/cache.h"

namespace {

static inline void qw_read_meta_pair(tt::CBIndex cb_meta, uint32_t& w0, uint32_t& w1) {
    cb_wait_front(cb_meta, 1u);
    const uint32_t meta_addr = get_tile_address(cb_meta, 0u);
    UNPACK(({
        ckernel::invalidate_data_cache();
        const volatile uint32_t* p = reinterpret_cast<const volatile uint32_t*>(meta_addr);
        w0 = p[0];
        w1 = p[1];
        mailbox_write(ckernel::ThreadId::MathThreadId, w0);
        mailbox_write(ckernel::ThreadId::MathThreadId, w1);
        mailbox_write(ckernel::ThreadId::PackThreadId, w0);
        mailbox_write(ckernel::ThreadId::PackThreadId, w1);
    }));
    MATH(({
        w0 = mailbox_read(ckernel::ThreadId::UnpackThreadId);
        w1 = mailbox_read(ckernel::ThreadId::UnpackThreadId);
    }));
    PACK(({
        w0 = mailbox_read(ckernel::ThreadId::UnpackThreadId);
        w1 = mailbox_read(ckernel::ThreadId::UnpackThreadId);
    }));
    cb_pop_front(cb_meta, 1u);
}

static __attribute__((noinline)) void qw_combine_rope(
    tt::CBIndex cb_cs_raw,
    tt::CBIndex cb_cs_out
) {
    cb_wait_front(cb_cs_raw, 4u);
    mul_init(cb_cs_raw, cb_cs_raw);
    tile_regs_acquire();
    mul_tiles(cb_cs_raw, cb_cs_raw, 0u, 2u, 0u);
    mul_tiles(cb_cs_raw, cb_cs_raw, 1u, 3u, 1u);
    mul_tiles(cb_cs_raw, cb_cs_raw, 1u, 2u, 2u);
    mul_tiles(cb_cs_raw, cb_cs_raw, 0u, 3u, 3u);
    sub_binary_tile_init();
    sub_binary_tile(0u, 1u, 0u);
    add_binary_tile_init();
    add_binary_tile(2u, 3u, 2u);
    tile_regs_commit();
    tile_regs_wait();
    cb_reserve_back(cb_cs_out, 2u);
    pack_tile(0u, cb_cs_out);
    pack_tile(2u, cb_cs_out);
    cb_push_back(cb_cs_out, 2u);
    tile_regs_release();
    cb_pop_front(cb_cs_raw, 4u);
}

static __attribute__((noinline)) void qw_rmsnorm_rope_4(
    tt::CBIndex cb_x,
    tt::CBIndex cb_w,
    tt::CBIndex cb_cs_comb,
    tt::CBIndex cb_inv,
    tt::CBIndex cb_tmp,
    tt::CBIndex cb_acc,
    tt::CBIndex cb_norm,
    tt::CBIndex cb_out
) {
    cb_wait_front(cb_x, 4u);
    mul_init(cb_x, cb_x);
    tile_regs_acquire();
    for (uint32_t d = 0u; d < 4u; ++d) {
        mul_tiles(cb_x, cb_x, d, d, d);
    }
    add_binary_tile_init();
    add_binary_tile(0u, 2u, 0u);
    add_binary_tile(1u, 3u, 1u);
    add_binary_tile(0u, 1u, 0u);
    tile_regs_commit();
    tile_regs_wait();
    cb_reserve_back(cb_tmp, 1u);
    pack_tile(0u, cb_tmp);
    cb_push_back(cb_tmp, 1u);
    tile_regs_release();

    cb_wait_front(cb_tmp, 1u);
    reduce_init<PoolType::SUM, ReduceDim::REDUCE_ROW>(cb_tmp, cb_inv, cb_acc);
    tile_regs_acquire();
    reduce_tile<PoolType::SUM, ReduceDim::REDUCE_ROW>(cb_tmp, cb_inv, 0u, 0u, 0u);
    binop_with_scalar_tile_init();
    add_unary_tile(0u, 0x358637BDu);
    rsqrt_tile_init();
    rsqrt_tile(0u);
    tile_regs_commit();
    tile_regs_wait();
    cb_pop_front(cb_tmp, 1u);
    cb_reserve_back(cb_acc, 1u);
    pack_tile(0u, cb_acc);
    cb_push_back(cb_acc, 1u);
    tile_regs_release();
    reduce_uninit();

    cb_wait_front(cb_acc, 1u);
    mul_bcast_cols_init(cb_x, cb_acc);
    tile_regs_acquire();
    for (uint32_t d = 0u; d < 4u; ++d) {
        mul_tiles_bcast_cols(cb_x, cb_acc, d, 0u, d);
    }
    tile_regs_commit();
    tile_regs_wait();
    cb_pop_front(cb_x, 4u);
    cb_pop_front(cb_acc, 1u);
    cb_reserve_back(cb_norm, 4u);
    for (uint32_t d = 0u; d < 4u; ++d) {
        pack_tile(d, cb_norm);
    }
    cb_push_back(cb_norm, 4u);
    tile_regs_release();

    cb_wait_front(cb_norm, 4u);
    mul_init(cb_norm, cb_w);
    tile_regs_acquire();
    for (uint32_t d = 0u; d < 4u; ++d) {
        mul_tiles(cb_norm, cb_w, d, d, d);
    }
    tile_regs_commit();
    tile_regs_wait();
    cb_pop_front(cb_norm, 4u);
    cb_reserve_back(cb_norm, 4u);
    for (uint32_t d = 0u; d < 4u; ++d) {
        pack_tile(d, cb_norm);
    }
    cb_push_back(cb_norm, 4u);
    tile_regs_release();

    cb_wait_front(cb_norm, 4u);
    mul_init(cb_norm, cb_cs_comb);
    tile_regs_acquire();
    mul_tiles(cb_norm, cb_cs_comb, 0u, 0u, 0u);
    mul_tiles(cb_norm, cb_cs_comb, 1u, 1u, 1u);
    mul_tiles(cb_norm, cb_cs_comb, 0u, 1u, 2u);
    mul_tiles(cb_norm, cb_cs_comb, 1u, 0u, 3u);
    sub_binary_tile_init();
    sub_binary_tile(0u, 1u, 0u);
    add_binary_tile_init();
    add_binary_tile(2u, 3u, 2u);
    tile_regs_commit();
    tile_regs_wait();
    pack_reconfig_data_format(cb_out);
    cb_reserve_back(cb_out, 4u);
    pack_tile(0u, cb_out);
    pack_tile(2u, cb_out);
    tile_regs_release();

    copy_init(cb_norm);
    tile_regs_acquire();
    copy_tile(cb_norm, 2u, 0u);
    copy_tile(cb_norm, 3u, 1u);
    tile_regs_commit();
    tile_regs_wait();
    pack_tile(0u, cb_out);
    pack_tile(1u, cb_out);
    cb_push_back(cb_out, 4u);
    pack_reconfig_data_format(cb_norm);
    tile_regs_release();
    cb_pop_front(cb_norm, 4u);
}

}

void kernel_main() {
    constexpr uint32_t mode = get_compile_time_arg_val(0);

    if constexpr (mode == 0u) {
        constexpr tt::CBIndex cb_x = tt::CBIndex::c_0;
        constexpr tt::CBIndex cb_w = tt::CBIndex::c_1;
        constexpr tt::CBIndex cb_cs = tt::CBIndex::c_2;
        constexpr tt::CBIndex cb_inv = tt::CBIndex::c_3;
        constexpr tt::CBIndex cb_meta = tt::CBIndex::c_4;
        constexpr tt::CBIndex cb_out = tt::CBIndex::c_16;
        constexpr tt::CBIndex cb_cs_comb = tt::CBIndex::c_24;
        constexpr tt::CBIndex cb_tmp = tt::CBIndex::c_25;
        constexpr tt::CBIndex cb_acc = tt::CBIndex::c_26;
        constexpr tt::CBIndex cb_norm = tt::CBIndex::c_27;

        const uint32_t mt_rt = get_common_arg_val<uint32_t>(0);
        const uint32_t rect_w = get_common_arg_val<uint32_t>(1);
        const uint32_t n_active = get_common_arg_val<uint32_t>(2);
        const uint32_t cid = get_absolute_logical_y() * rect_w + get_absolute_logical_x();
        if (cid >= n_active) {
            return;
        }
        const uint32_t n_jobs = mt_rt * 4u;
        const uint32_t base_j = n_jobs / n_active;
        const uint32_t rem_j = n_jobs % n_active;
        const uint32_t job_cnt = base_j + ((cid < rem_j) ? 1u : 0u);
        if (job_cnt == 0u) {
            return;
        }

        compute_kernel_hw_startup<SrcOrder::Reverse>(cb_x, cb_w, cb_norm);
        cb_wait_front(cb_inv, 1u);
        cb_wait_front(cb_w, 4u);

        bool have_cs = false;
        for (uint32_t it = 0u; it < job_cnt; ++it) {
            uint32_t new_cs = 0u;
            uint32_t dummy_w = 0u;
            qw_read_meta_pair(cb_meta, new_cs, dummy_w);
            if (new_cs != 0u) {
                if (have_cs) {
                    cb_pop_front(cb_cs_comb, 2u);
                }
                qw_combine_rope(cb_cs, cb_cs_comb);
                cb_wait_front(cb_cs_comb, 2u);
                have_cs = true;
            }
            qw_rmsnorm_rope_4(cb_x, cb_w, cb_cs_comb, cb_inv, cb_tmp, cb_acc, cb_norm, cb_out);
        }
        if (have_cs) {
            cb_pop_front(cb_cs_comb, 2u);
        }
        cb_pop_front(cb_w, 4u);
        cb_pop_front(cb_inv, 1u);
    } else if constexpr (mode == 1u) {
        constexpr tt::CBIndex cb_iq = tt::CBIndex::c_0;
        constexpr tt::CBIndex cb_ik = tt::CBIndex::c_1;
        constexpr tt::CBIndex cb_ones = tt::CBIndex::c_2;
        constexpr tt::CBIndex cb_meta_c = tt::CBIndex::c_4;
        constexpr tt::CBIndex cb_out = tt::CBIndex::c_16;
        constexpr tt::CBIndex cb_s = tt::CBIndex::c_24;

        const uint32_t mt_rt = get_common_arg_val<uint32_t>(0);
        compute_kernel_hw_startup<SrcOrder::Reverse>(cb_iq, cb_ik, cb_s);
        bool have_ones = false;

        for (uint32_t tm = 0u; tm < mt_rt; ++tm) {
            uint32_t ib_cnt = 0u;
            uint32_t has_iq = 0u;
            qw_read_meta_pair(cb_meta_c, ib_cnt, has_iq);
            if (has_iq == 0u) {
                continue;
            }
            if (!have_ones) {
                cb_wait_front(cb_ones, 1u);
                have_ones = true;
            }
            cb_wait_front(cb_iq, 16u);

            for (uint32_t it = 0u; it < ib_cnt; ++it) {
                cb_wait_front(cb_ik, 4u);
                reconfig_data_format<SrcOrder::Reverse>(cb_iq, cb_ik);
                matmul_init(cb_iq, cb_ik, 1u);
                tile_regs_acquire();
                for (uint32_t ih = 0u; ih < 4u; ++ih) {
                    uint32_t base = ih << 2;
                    for (uint32_t d = 0u; d < 4u; ++d) {
                        matmul_tiles(cb_iq, cb_ik, base + d, d, ih);
                    }
                }
                relu_tile_init();
                relu_tile(0u);
                relu_tile(1u);
                relu_tile(2u);
                relu_tile(3u);
                add_binary_tile_init();
                add_binary_tile(0u, 1u, 0u);
                add_binary_tile(2u, 3u, 2u);
                add_binary_tile(0u, 2u, 0u);
                tile_regs_commit();
                tile_regs_wait();
                cb_pop_front(cb_ik, 4u);
                cb_reserve_back(cb_s, 1u);
                pack_tile(0u, cb_s);
                cb_push_back(cb_s, 1u);
                tile_regs_release();

                cb_wait_front(cb_s, 1u);
                reconfig_data_format<SrcOrder::Regular>(cb_s, cb_ones);
                reduce_init<PoolType::MAX, ReduceDim::REDUCE_COL>(cb_s, cb_ones, cb_out);
                tile_regs_acquire();
                reduce_tile<PoolType::MAX, ReduceDim::REDUCE_COL>(cb_s, cb_ones, 0u, 0u, 0u);
                tile_regs_commit();
                tile_regs_wait();
                cb_pop_front(cb_s, 1u);
                cb_reserve_back(cb_out, 1u);
                pack_tile(0u, cb_out);
                cb_push_back(cb_out, 1u);
                tile_regs_release();
                reduce_uninit();
            }
            cb_pop_front(cb_iq, 16u);
        }
        if (have_ones) {
            cb_pop_front(cb_ones, 1u);
        }
    }
}
