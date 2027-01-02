#include "bh_ccl_common.hpp"

namespace {

uint32_t fill_scatter_header(
    bh_ccl::l1_word* hdr,
    uint32_t landing,
    uint32_t piece_size,
    uint32_t piece_wide,
    uint32_t grid_w,
    uint32_t line_cores,
    uint32_t y,
    uint32_t x,
    uint32_t max_pieces
) {
    const uint32_t first = y * grid_w + x;
    uint32_t many = 0u;
    while (many < max_pieces && (y * grid_w + x) < line_cores) {
        const uint64_t dst = bh_ccl::core_l1_noc_addr(y * grid_w + x, grid_w, landing);
        hdr[2u * many] = static_cast<uint32_t>(dst & 0xFFFFFFFFULL);
        hdr[2u * many + 1u] = static_cast<uint32_t>(dst >> 32);
        x += piece_wide;
        if (x >= grid_w) {
            x = 0u;
            ++y;
        }
        ++many;
    }
    hdr[8] = (piece_size << 16) | piece_size;
    hdr[9] = (0x55u << 24) | (many << 16) | piece_size;
    hdr[10] = ((many > 1u ? 4u : 0u) << 16) | (many * piece_size);
    const uint32_t last = y * grid_w + x;
    return ((last < line_cores) ? last : line_cores) - first;
}

}

void kernel_main() {
    using namespace bh_ccl;
    const uint32_t src_addr = get_common_arg_val<uint32_t>(CARG_SRC);
    const uint32_t area_addr = get_common_arg_val<uint32_t>(CARG_AREA);
    const uint32_t packet_bytes = get_common_arg_val<uint32_t>(CARG_PACKET_BYTES);
    const uint32_t header_bytes = get_common_arg_val<uint32_t>(CARG_HEADER_BYTES);
    const uint32_t line_cores = get_common_arg_val<uint32_t>(CARG_LINE_CORES);
    const uint32_t grid_w = get_common_arg_val<uint32_t>(CARG_GRID_W);
    const uint32_t piece_wide = get_common_arg_val<uint32_t>(CARG_PIECE_WIDE);
    const uint32_t together = get_common_arg_val<uint32_t>(CARG_TOGETHER);
    const uint32_t across = get_common_arg_val<uint32_t>(CARG_ACROSS);
    const uint32_t share = get_common_arg_val<uint32_t>(CARG_SHARE);
    const uint32_t core_bytes = get_common_arg_val<uint32_t>(CARG_CORE_BYTES);
    const uint32_t n_lanes = active_lanes(area_addr, get_common_arg_val<uint32_t>(CARG_ACTIVE_LANES));

    const uint32_t sum_id = next_sum_id(area_addr, 0u);
    const uint32_t self = core_index(grid_w);
    if (self >= line_cores) {
        reset_trids();
        return;
    }

    const uint32_t y = get_absolute_logical_y();
    const uint32_t x = get_absolute_logical_x();
    uint32_t nth = 0u;
    uint32_t before = x;
    while (before >= piece_wide) {
        before -= piece_wide;
        ++nth;
    }
    const uint32_t start_x = x - before;
    const uint32_t row_end = (y < (line_cores / grid_w)) ? grid_w : (line_cores % grid_w);
    const uint32_t rem_in_row = row_end - start_x;
    const uint32_t in_piece = (rem_in_row < piece_wide) ? rem_in_row : piece_wide;
    const uint32_t last_in_piece = in_piece - 1u;
    const uint32_t piece_size = piece_wide * core_bytes + BH_CCL_STAMP_BYTES;

    uint32_t lane = 0u;
    uint32_t piece = y * across + nth;
    while (piece >= share && (lane + 1u) < n_lanes) {
        piece -= share;
        ++lane;
    }

    const uint32_t pkt_idx = piece / together;
    const uint32_t part_idx = piece - pkt_idx * together;
    const uint32_t seat_bytes = header_bytes + packet_bytes;
    const uint32_t cb_out_base = get_write_ptr(2u);
    const uint32_t pkt_l1 = cb_out_base + pkt_idx * seat_bytes;
    const uint32_t payload_l1 = pkt_l1 + header_bytes + part_idx * piece_size;

    const uint32_t sender_core = *area_word(area_addr, AREA_SENDERS + lane);
    const uint64_t sender_base = core_l1_noc_addr(sender_core, grid_w, 0u);

    write_chunked(src_addr, sender_base + payload_l1 + before * core_bytes, core_bytes);

    if (before == last_in_piece) {
        const uint32_t stamp_src = reinterpret_cast<uint32_t>(area_word(area_addr, AREA_STAMP));
        write_stamp(stamp_src, sum_id);
        noc_async_write_one_packet(stamp_src, sender_base + payload_l1 + piece_size - BH_CCL_STAMP_BYTES, BH_CCL_STAMP_BYTES);
    }

    uint32_t ready_inc = 1u;
    if (part_idx == 0u && before == 0u) {
        l1_word* hdr = area_word(area_addr, AREA_HEADERS);
        const uint32_t place = *area_word(area_addr, AREA_WAY + WAY_PLACE);
        const uint32_t rem_share = share - piece;
        const uint32_t n_parts = (rem_share < together) ? rem_share : together;
        const uint32_t givers = fill_scatter_header(
            hdr,
            landing_addr(area_addr, sum_id, place, packet_bytes, piece_size),
            piece_size,
            piece_wide,
            grid_w,
            line_cores,
            y,
            start_x,
            n_parts
        );
        settle(hdr + 10u);
        noc_async_write_one_packet(reinterpret_cast<uint32_t>(hdr), sender_base + pkt_l1, header_bytes);
        ready_inc = BH_CCL_FULL_READY + 1u - givers;
    }

    noc_async_write_barrier();
    *area_word(area_addr, AREA_LEFT) = 2u * sum_id;
    noc_semaphore_inc(core_l1_noc_addr(sender_core, grid_w, reinterpret_cast<uint32_t>(area_word(area_addr, AREA_READY + pkt_idx))), ready_inc);

    if (before == 0u && in_piece > 1u) {
        wait_stamp_dm(area_addr, sum_id, 0u, packet_bytes);
        const uint32_t piece_l1 = landing_addr(area_addr, sum_id, 0u, packet_bytes, piece_size);
        const uint64_t mcast_dst = row_mcast_noc_addr(self + 1u, self + in_piece - 1u, grid_w, piece_l1);
        mcast_safe(piece_l1, mcast_dst, piece_size, in_piece - 1u);
        noc_async_write_barrier();
    }
    noc_async_atomic_barrier();
    reset_trids();
}
