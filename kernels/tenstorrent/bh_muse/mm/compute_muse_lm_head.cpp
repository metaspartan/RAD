#include <cstdint>
#include "api/compute/compute_kernel_api.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/reconfig_data_format.h"
#include "api/compute/common.h"
#include "api/compute/cb_api.h"
#include "api/compute/matmul.h"
#include "api/compute/pack.h"

void kernel_main() {
    constexpr uint32_t TWO_STAGE = get_compile_time_arg_val(0);
    const uint32_t kt = get_common_arg_val<uint32_t>(0);
    const uint32_t sub_w = get_common_arg_val<uint32_t>(1);
    const uint32_t block_k = get_common_arg_val<uint32_t>(2);
    const uint32_t rect_w = get_common_arg_val<uint32_t>(3);
    const uint32_t kt_hi = (TWO_STAGE != 0u) ? get_common_arg_val<uint32_t>(4) : kt;
    constexpr uint32_t NT_OFF = (TWO_STAGE != 0u) ? 5u : 4u;
    const uint32_t core_idx = get_absolute_logical_y() * rect_w + get_absolute_logical_x();
    const uint32_t nt_pk = get_common_arg_val<uint32_t>(NT_OFF + (core_idx >> 1));
    const uint32_t n_tiles = (nt_pk >> ((core_idx & 1u) << 4)) & 0xFFFFu;

    if (n_tiles == 0u || kt == 0u) {
        return;
    }

    constexpr tt::CBIndex cb_in0 = tt::CBIndex::c_0;
    constexpr tt::CBIndex cb_w0 = tt::CBIndex::c_1;
    constexpr tt::CBIndex cb_w1 = tt::CBIndex::c_2;
    constexpr tt::CBIndex cb_w0_lo = tt::CBIndex::c_3;
    constexpr tt::CBIndex cb_w1_lo = tt::CBIndex::c_4;
    constexpr tt::CBIndex cb_out = tt::CBIndex::c_16;

    compute_kernel_hw_startup<SrcOrder::Reverse>(cb_in0, cb_w0, cb_out);

    const uint32_t slot_tiles = block_k * sub_w;
    cb_wait_front(cb_in0, kt);

    uint32_t last_w = 0u;
    for (uint32_t ni = 0u; ni < n_tiles; ni += sub_w) {
        uint32_t cur_w = (ni + sub_w <= n_tiles) ? sub_w : (n_tiles - ni);
        if constexpr (TWO_STAGE != 0u) {
            UNPACK(({
                ckernel::unpacker::wait_for_idle();
                const uint32_t id = get_operand_id(cb_w0);
                _llk_unpack_reconfig_data_format_srca_impl_<DST_ACCUM_MODE, p_dim_stride_target::IGNORE, false>(
                    unpack_src_format[id], unpack_dst_format[id], get_local_cb_interface(id).fifo_page_size,
                    get_operand_face_r_dim(id), get_operand_num_faces(id));
                llk_unpack_AB_matmul_init(cb_in0, cb_w0, 0u, cur_w);
            }));
            if (cur_w != last_w) {
                MATH((llk_math_matmul_init<MATH_FIDELITY, 0>(cb_in0, cb_w0, 0u, cur_w)));
                last_w = cur_w;
            }
        } else if (cur_w != last_w) {
            UNPACK((llk_unpack_AB_matmul_init(cb_in0, cb_w0, 0u, cur_w)));
            MATH((llk_math_matmul_init<MATH_FIDELITY, 0>(cb_in0, cb_w0, 0u, cur_w)));
            last_w = cur_w;
        }
        tile_regs_acquire();
        uint32_t kc = 0u;
        for (uint32_t k0 = 0u; k0 < kt_hi; k0 += block_k, ++kc) {
            uint32_t cur_k = (k0 + block_k <= kt_hi) ? block_k : (kt_hi - k0);
            tt::CBIndex wcb = ((kc & 1u) == 0u) ? cb_w0 : cb_w1;
            cb_wait_front(wcb, slot_tiles);
            UNPACK(({
                for (uint32_t ki = 0u; ki < cur_k; ++ki) {
                    llk_unpack_AB_matmul(cb_in0, wcb, k0 + ki, ki * cur_w, cur_w, 1u, 1u);
                }
            }));
            MATH((llk_math_matmul<MATH_FIDELITY, 0>(0u, cur_w, 1u, cur_k)));
            UNPACK((ckernel::unpacker::wait_for_idle()));
            cb_pop_front(wcb, slot_tiles);
        }
        if constexpr (TWO_STAGE != 0u) {
            if (kt_hi < kt) {
                UNPACK(({
                    ckernel::unpacker::wait_for_idle();
                    const uint32_t id = get_operand_id(cb_w0_lo);
                    _llk_unpack_reconfig_data_format_srca_impl_<DST_ACCUM_MODE, p_dim_stride_target::IGNORE, false>(
                        15u, unpack_dst_format[id], get_local_cb_interface(id).fifo_page_size,
                        get_operand_face_r_dim(id), get_operand_num_faces(id));
                    llk_unpack_AB_matmul_init(cb_in0, cb_w0_lo, 0u, cur_w);
                }));
                for (uint32_t k0 = kt_hi; k0 < kt; k0 += block_k, ++kc) {
                    uint32_t cur_k = (k0 + block_k <= kt) ? block_k : (kt - k0);
                    tt::CBIndex wcb = ((kc & 1u) == 0u) ? cb_w0_lo : cb_w1_lo;
                    cb_wait_front(wcb, slot_tiles);
                    UNPACK(({
                        for (uint32_t ki = 0u; ki < cur_k; ++ki) {
                            llk_unpack_AB_matmul(cb_in0, wcb, k0 + ki, ki * cur_w, cur_w, 1u, 1u);
                        }
                    }));
                    MATH((llk_math_matmul<MATH_FIDELITY, 0>(0u, cur_w, 1u, cur_k)));
                    UNPACK((ckernel::unpacker::wait_for_idle()));
                    cb_pop_front(wcb, slot_tiles);
                }
            }
        }
        tile_regs_commit();
        cb_reserve_back(cb_out, sub_w);
        tile_regs_wait();
        for (uint32_t wi = 0u; wi < cur_w; ++wi) {
            pack_tile<true>(wi, cb_out, wi);
        }
        cb_push_back(cb_out, sub_w);
        tile_regs_release();
    }

    UNPACK((ckernel::unpacker::wait_for_idle()));
    cb_pop_front(cb_in0, kt);
}
