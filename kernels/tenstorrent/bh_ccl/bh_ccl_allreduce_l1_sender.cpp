#include "bh_ccl_common.hpp"
#include "tt_metal/fabric/hw/inc/edm_fabric/edm_fabric_worker_adapters.hpp"
#include "tt_metal/fabric/hw/inc/tt_fabric_api.h"

namespace {

class BhCclSender {
    uint32_t area_addr = 0u;
    uint32_t n_lanes = bh_ccl::BH_CCL_DEFAULT_LANES;
    uint32_t lane_idx = bh_ccl::BH_CCL_MAX_LANES;
    tt::tt_fabric::WorkerToFabricEdmSender router;

public:
    BhCclSender(uint32_t area, uint32_t grid_w, uint32_t lanes) : area_addr(area), n_lanes(lanes) {
        const uint32_t self = bh_ccl::core_index(grid_w);
        for (uint32_t l = 0u; l < n_lanes; ++l) {
            if (*bh_ccl::area_word(area_addr, bh_ccl::AREA_SENDERS + l) == self) {
                lane_idx = l;
                break;
            }
        }
        if (!active()) {
            return;
        }
        const auto* table = reinterpret_cast<tt_l1_ptr tensix_fabric_connections_l1_info_t*>(FABRIC_CONNECTIONS_BASE);
        const uint32_t channel = *bh_ccl::area_word(area_addr, bh_ccl::AREA_WAY + bh_ccl::WAY_CHAN0 + lane_idx);
        const auto& to = table->read_only[channel];
        router.init(
            true,
            to.edm_noc_x,
            to.edm_noc_y,
            to.edm_buffer_base_addr,
            to.num_buffers_per_channel,
            to.edm_connection_handshake_addr,
            to.edm_worker_location_info_addr,
            to.buffer_size_bytes,
            to.buffer_index_semaphore_id,
            reinterpret_cast<volatile uint32_t*>(&table->read_write[channel].worker_flow_control_semaphore),
            reinterpret_cast<volatile uint32_t*>(bh_ccl::area_word(area_addr, bh_ccl::AREA_CLOSED)),
            reinterpret_cast<uint32_t>(bh_ccl::area_word(area_addr, bh_ccl::AREA_CURSOR)),
            to.worker_free_slots_stream_id,
            StreamId{0xFFFFFFFFu}
        );
        router.open();
    }

    bool active() const { return lane_idx < n_lanes; }

    void run(
        uint32_t packet_bytes,
        uint32_t header_bytes,
        uint32_t line_cores,
        uint32_t grid_w,
        uint32_t piece_wide,
        uint32_t together,
        uint32_t across,
        uint32_t share
    ) {
        bh_ccl::next_sum_id(area_addr, 1u);
        if (!active()) {
            return;
        }
        const uint32_t end_row = line_cores % grid_w;
        const uint32_t total_pieces = (line_cores / grid_w) * across + (end_row + piece_wide - 1u) / piece_wide;
        const uint32_t first_piece = lane_idx * share;
        const uint32_t my_pieces = (first_piece >= total_pieces)
            ? 0u
            : ((total_pieces - first_piece < share) ? (total_pieces - first_piece) : share);
        uint32_t left = (my_pieces + together - 1u) / together;
        if (left == 0u) {
            return;
        }
        if (left > 64u) {
            left = 64u;
        }
        uint8_t pending[64];
        for (uint32_t n = 0u; n < left; ++n) {
            pending[n] = static_cast<uint8_t>(n);
        }

        const uint32_t cb_out = get_write_ptr(2u);
        const uint32_t seat_bytes = header_bytes + packet_bytes;
        router.setup_stateful_send_cmd_bufs();

        uint32_t i = 0u;
        while (left > 0u) {
            if (i >= left) {
                i = 0u;
                invalidate_l1_cache();
            }
            const uint32_t pkt_idx = pending[i];
            auto* ready = bh_ccl::area_word(area_addr, bh_ccl::AREA_READY + pkt_idx);
            if (*ready != bh_ccl::BH_CCL_FULL_READY) {
                ++i;
                continue;
            }
            *ready = 0u;
            pending[i] = pending[--left];
            const uint32_t pkt_addr = cb_out + pkt_idx * seat_bytes;
            const uint32_t payload_len = bh_ccl::words(pkt_addr)[10] & 0xFFFFu;
            router.wait_for_empty_write_slot();
            router.send_current_slot_stateful_non_blocking_from_address(pkt_addr, header_bytes + payload_len);
        }
    }

    void close() {
        if (active()) {
            router.close();
        }
    }
};

}

void kernel_main() {
    using namespace bh_ccl;
    const uint32_t area_addr = get_common_arg_val<uint32_t>(CARG_AREA);
    const uint32_t packet_bytes = get_common_arg_val<uint32_t>(CARG_PACKET_BYTES);
    const uint32_t header_bytes = get_common_arg_val<uint32_t>(CARG_HEADER_BYTES);
    const uint32_t line_cores = get_common_arg_val<uint32_t>(CARG_LINE_CORES);
    const uint32_t grid_w = get_common_arg_val<uint32_t>(CARG_GRID_W);
    const uint32_t piece_wide = get_common_arg_val<uint32_t>(CARG_PIECE_WIDE);
    const uint32_t together = get_common_arg_val<uint32_t>(CARG_TOGETHER);
    const uint32_t across = get_common_arg_val<uint32_t>(CARG_ACROSS);
    const uint32_t share = get_common_arg_val<uint32_t>(CARG_SHARE);
    const uint32_t n_lanes = active_lanes(area_addr, get_common_arg_val<uint32_t>(CARG_ACTIVE_LANES));

    BhCclSender sender(area_addr, grid_w, n_lanes);
    sender.run(packet_bytes, header_bytes, line_cores, grid_w, piece_wide, together, across, share);
    sender.close();
    noc_async_write_barrier();
    reset_trids();
}
