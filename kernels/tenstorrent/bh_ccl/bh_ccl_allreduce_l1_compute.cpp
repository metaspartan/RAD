#include "api/compute/compute_kernel_hw_startup.h"
#include "bh_ccl_common.hpp"

#ifdef TRISC_MATH
namespace bh_ccl {
using sfpi::vFloat;
sfpi_inline vFloat dst_load_f32(uint32_t idx) { return sfpi::dst_reg[idx].mode<sfpi::DataLayout::F32>(); }
sfpi_inline void dst_store_f32(uint32_t idx, vFloat x) { sfpi::dst_reg[idx].mode<sfpi::DataLayout::F32>() = x; }

inline void sum_two_chips_f32() {
    _llk_math_eltwise_sfpu_start_(0);
#pragma GCC unroll 8
    for (uint32_t i = 0; i < 32u; ++i) {
        vFloat a = dst_load_f32(i);
        vFloat b = dst_load_f32(32u + i);
        dst_store_f32(i, a + b);
    }
    _llk_math_eltwise_sfpu_done_();
}
}
#endif

namespace bh_ccl {
ALWI void unpack_tile_to_dst(uint32_t src_addr, uint32_t dst_tile_idx) {
    UNPACK((llk_unpack_A_impl<BroadcastType::NONE, false, EltwiseBinaryReuseDestType::NONE, UnpackToDestEn>(
        src_addr / 16u - 1u,
        unpack_src_format[0],
        unpack_dst_format[0]
    )));
    MATH((llk_math_eltwise_unary_datacopy<DataCopyType::A2D, DST_ACCUM_MODE, BroadcastType::NONE, UnpackToDestEn>(
        dst_tile_idx,
        0
    )));
}
}

void kernel_main() {
    using namespace bh_ccl;
    const uint32_t src_addr = get_common_arg_val<uint32_t>(CARG_SRC);
    const uint32_t area_addr = get_common_arg_val<uint32_t>(CARG_AREA);
    const uint32_t dst_addr = get_common_arg_val<uint32_t>(CARG_DST);
    const uint32_t packet_bytes = get_common_arg_val<uint32_t>(CARG_PACKET_BYTES);
    const uint32_t line_cores = get_common_arg_val<uint32_t>(CARG_LINE_CORES);
    const uint32_t grid_w = get_common_arg_val<uint32_t>(CARG_GRID_W);
    const uint32_t each_tiles = get_common_arg_val<uint32_t>(CARG_EACH_TILES);
    const uint32_t piece_wide = get_common_arg_val<uint32_t>(CARG_PIECE_WIDE);
    const uint32_t core_bytes = get_common_arg_val<uint32_t>(CARG_CORE_BYTES);

    uint32_t sum_id = 0u;
    UNPACK((sum_id = next_sum_id(area_addr, 2u)));

    const uint32_t self = core_index(grid_w);
    if (self >= line_cores) {
        return;
    }

    compute_kernel_hw_startup(0, 1);
    copy_init(0);

    const uint32_t my_rank = *area_word(area_addr, AREA_ME);
    const uint32_t before = (self % grid_w) % piece_wide;
    const uint32_t piece_size = piece_wide * core_bytes + BH_CCL_STAMP_BYTES;
    const uint32_t tile_bytes = 2048u;

    for (uint32_t e = 0u; e < each_tiles; ++e) {
        tile_regs_acquire();
        for (uint32_t turn = 0u; turn < 2u; ++turn) {
            const uint32_t card = turn ^ my_rank;
            const bool ours = (card == my_rank);
            uint32_t addr = src_addr + e * tile_bytes;
            if (!ours) {
                if (e == 0u) {
                    UNPACK((wait_stamp_trisc(area_addr, sum_id, 0u, packet_bytes)));
                }
                addr = landing_addr(area_addr, sum_id, 0u, packet_bytes, piece_size)
                    + before * core_bytes
                    + e * tile_bytes;
            }
            unpack_tile_to_dst(addr, card);
        }
        MATH((sum_two_chips_f32()));
        tile_regs_commit();
        tile_regs_wait();
        PACK((llk_pack_impl<DST_ACCUM_MODE>(0, (dst_addr + e * tile_bytes) / 16u - 1u)));
        tile_regs_release();
    }
}
