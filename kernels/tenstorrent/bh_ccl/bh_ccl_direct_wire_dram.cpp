#include <cstdint>
#include "api/dataflow/dataflow_api.h"
#include "tt_metal/fabric/hw/inc/edm_fabric/edm_fabric_worker_adapters.hpp"
#include "tt_metal/fabric/hw/inc/tt_fabric_api.h"

namespace bh_wire {

constexpr uint32_t TOGETHER = 2u;
constexpr uint32_t MAX_PIECE_BYTES = 2048u;
constexpr uint32_t MAX_NOC_BURST = 8192u;
constexpr uint32_t DRAM_ISOLATED_VC = 3u;
constexpr uint32_t DRAM_USUAL_VC = 1u;

enum Mode : uint32_t {
    MODE_ALLREDUCE = 0u,
    MODE_REDUCE_SCATTER = 1u,
    MODE_ALLGATHER = 2u,
    MODE_RING_ATTN = 3u,
    MODE_EP2_ALLTOALL = 4u
};

struct DramPlace {
    uint32_t piece_bytes;
    uint32_t buf_addr;
    uint32_t page_bytes;
    uint32_t each;
    uint32_t first_off;
    uint32_t start_row;
};

class LanePieces {
    const DramPlace place;
    uint32_t n_lanes;
    uint32_t row;
    uint32_t idx;

    void fold() {
        while (idx >= place.each) {
            idx -= place.each;
            ++row;
        }
    }

public:
    LanePieces(const DramPlace& p, uint32_t lane, uint32_t lanes)
        : place(p), n_lanes(lanes), row(p.start_row), idx(lane) {
        fold();
    }

    uint64_t next(uint8_t noc) {
        const uint32_t bank_id = row % NUM_DRAM_BANKS;
        const uint32_t addr = place.buf_addr + (row / NUM_DRAM_BANKS) * place.page_bytes + place.first_off + idx * place.piece_bytes;
        const uint64_t noc_addr = get_noc_addr_from_bank_id<true>(bank_id, addr, noc);
        idx += n_lanes;
        fold();
        return noc_addr;
    }
};

inline void set_read_vc(uint32_t vc) {
    while (!noc_cmd_buf_ready(noc_index, read_cmd_buf)) {}
    NOC_CMD_BUF_WRITE_REG(
        noc_index,
        read_cmd_buf,
        NOC_CTRL,
        NOC_CMD_CPY | NOC_CMD_RD | NOC_CMD_RESP_MARKED | NOC_CMD_VC_STATIC | NOC_CMD_STATIC_VC(vc)
    );
}

inline void set_write_vc(uint32_t vc) {
    while (!noc_cmd_buf_ready(noc_index, write_cmd_buf)) {}
    NOC_CMD_BUF_WRITE_REG(
        noc_index,
        write_cmd_buf,
        NOC_CTRL,
        NOC_CMD_CPY | NOC_CMD_WR | NOC_CMD_RESP_MARKED | NOC_CMD_VC_STATIC | NOC_CMD_STATIC_VC(vc)
    );
}

inline void read_piece_safe(uint64_t src_noc, uint32_t dst_l1, uint32_t nbytes) {
    uint32_t off = 0u;
    while (off < nbytes) {
        const uint32_t rem = nbytes - off;
        const uint32_t burst = (rem < MAX_NOC_BURST) ? rem : MAX_NOC_BURST;
        noc_async_read_one_packet(src_noc + off, dst_l1 + off, burst);
        off += burst;
    }
}

inline void raise_flag(
    tt::tt_fabric::WorkerToFabricEdmSender& router,
    volatile tt_l1_ptr PACKET_HEADER_TYPE* header,
    uint64_t flag_addr,
    uint32_t inc_val = 1u
) {
    header->to_noc_unicast_atomic_inc(tt::tt_fabric::NocUnicastAtomicIncCommandHeader(flag_addr, inc_val, true));
    router.wait_for_empty_write_slot();
    router.send_payload_flush_blocking_from_address(reinterpret_cast<uint32_t>(header), sizeof(PACKET_HEADER_TYPE));
}

inline void post_packet(
    tt::tt_fabric::WorkerToFabricEdmSender& router,
    volatile tt_l1_ptr PACKET_HEADER_TYPE* header,
    uint32_t src_l1,
    uint16_t piece_bytes,
    uint64_t dst_a,
    uint64_t dst_b,
    uint64_t flag_addr
) {
    using namespace tt::tt_fabric;
    if (dst_b != 0ULL && flag_addr != 0ULL) {
        header->to_noc_fused_unicast_scatter_write_atomic_inc(
            NocUnicastScatterAtomicIncFusedCommandHeader({dst_a, dst_b}, flag_addr, {piece_bytes}, 1u, true),
            static_cast<uint16_t>(2u * piece_bytes)
        );
    } else if (dst_b != 0ULL) {
        header->to_noc_unicast_scatter_write(
            NocUnicastScatterCommandHeader({dst_a, dst_b}, {piece_bytes}),
            static_cast<uint16_t>(2u * piece_bytes)
        );
    } else if (flag_addr != 0ULL) {
        header->to_noc_fused_unicast_write_atomic_inc(
            NocUnicastAtomicIncFusedCommandHeader(dst_a, flag_addr, 1u, true),
            piece_bytes
        );
    } else {
        header->to_noc_unicast_write(NocUnicastCommandHeader{dst_a}, piece_bytes);
    }
    router.wait_for_empty_write_slot();
    router.send_current_slot_non_blocking(src_l1, (dst_b != 0ULL) ? (2u * piece_bytes) : piece_bytes, reinterpret_cast<uint32_t>(header));
    noc_async_writes_flushed();
}

}

void kernel_main() {
    using namespace bh_wire;
    const uint32_t src_dram_addr = get_arg_val<uint32_t>(0);
    const uint32_t dst_dram_addr = get_arg_val<uint32_t>(1);
    const uint32_t piece_bytes_raw = get_arg_val<uint32_t>(2);
    const uint32_t page_bytes = get_arg_val<uint32_t>(3);
    const uint32_t pieces_per_page = get_arg_val<uint32_t>(4);
    const uint32_t total_pieces = get_arg_val<uint32_t>(5);
    const uint32_t lane = get_arg_val<uint32_t>(6);
    const uint32_t peer_chip_id = get_arg_val<uint32_t>(7);
    const uint32_t peer_mesh_id = get_arg_val<uint32_t>(8);
    const uint32_t fab_channel = get_arg_val<uint32_t>(9);
    const uint32_t hdr_l1_addr = get_arg_val<uint32_t>(10);
    const uint32_t scratch_l1_addr = get_arg_val<uint32_t>(11);
    const uint32_t closed_l1_addr = get_arg_val<uint32_t>(12);
    const uint32_t cursor_l1_addr = get_arg_val<uint32_t>(13);
    const uint32_t flag_noc_lo = get_arg_val<uint32_t>(14);
    const uint32_t flag_noc_hi = get_arg_val<uint32_t>(15);
    const uint32_t src_start_row = get_arg_val<uint32_t>(16);
    const uint32_t dst_start_row = get_arg_val<uint32_t>(17);
    const uint32_t mode = get_arg_val<uint32_t>(18);
    const uint32_t active_lanes_arg = get_arg_val<uint32_t>(19);
    (void)mode;

    const uint32_t n_lanes = (active_lanes_arg >= 8u) ? 8u : ((active_lanes_arg >= 4u) ? 4u : ((active_lanes_arg >= 2u) ? 2u : 4u));
    const uint32_t piece_bytes = (piece_bytes_raw > MAX_PIECE_BYTES) ? MAX_PIECE_BYTES : piece_bytes_raw;
    const uint64_t remote_flag = (static_cast<uint64_t>(flag_noc_hi) << 32) | static_cast<uint64_t>(flag_noc_lo);

    const auto* table = reinterpret_cast<tt_l1_ptr tensix_fabric_connections_l1_info_t*>(FABRIC_CONNECTIONS_BASE);
    const auto& to = table->read_only[fab_channel];
    tt::tt_fabric::WorkerToFabricEdmSender router;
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
        reinterpret_cast<volatile uint32_t*>(&table->read_write[fab_channel].worker_flow_control_semaphore),
        reinterpret_cast<volatile uint32_t*>(closed_l1_addr),
        cursor_l1_addr,
        to.worker_free_slots_stream_id,
        StreamId{0xFFFFFFFFu}
    );
    router.open();

    auto* header = reinterpret_cast<volatile tt_l1_ptr PACKET_HEADER_TYPE*>(hdr_l1_addr);
    fabric_set_unicast_route(header, peer_chip_id, peer_mesh_id);

    if (total_pieces <= lane) {
        if (remote_flag != 0ULL) {
            raise_flag(router, header, remote_flag, 1u);
        }
        router.close();
        noc_async_write_barrier();
        noc_async_read_set_trid(0);
        noc_async_write_set_trid(0);
        return;
    }

    const DramPlace src_place{piece_bytes, src_dram_addr, page_bytes, pieces_per_page, 0u, src_start_row};
    const DramPlace dst_place{piece_bytes, dst_dram_addr, page_bytes, pieces_per_page, 0u, dst_start_row};
    LanePieces src_iter(src_place, lane, n_lanes);
    LanePieces dst_iter(dst_place, lane, n_lanes);

    set_read_vc(DRAM_ISOLATED_VC);
    set_write_vc(DRAM_ISOLATED_VC);
    uint32_t buf_toggle = 0u;
    for (uint32_t i = lane; i < total_pieces; i += n_lanes * TOGETHER) {
        const uint32_t l1_slot = scratch_l1_addr + buf_toggle * (2u * piece_bytes);
        const bool has_b = (i + n_lanes) < total_pieces;
        const bool is_last = (i + n_lanes * TOGETHER) >= total_pieces;

        read_piece_safe(src_iter.next(noc_index), l1_slot, piece_bytes);
        if (has_b) {
            read_piece_safe(src_iter.next(noc_index), l1_slot + piece_bytes, piece_bytes);
        }
        noc_async_read_barrier();

        const uint64_t dst_a = dst_iter.next(tt::tt_fabric::edm_to_local_chip_noc);
        const uint64_t dst_b = has_b ? dst_iter.next(tt::tt_fabric::edm_to_local_chip_noc) : 0ULL;
        post_packet(router, header, l1_slot, static_cast<uint16_t>(piece_bytes), dst_a, dst_b, is_last ? remote_flag : 0ULL);
        buf_toggle ^= 1u;
    }
    set_read_vc(DRAM_USUAL_VC);
    set_write_vc(DRAM_USUAL_VC);

    router.close();
    noc_async_write_barrier();
    noc_async_read_set_trid(0);
    noc_async_write_set_trid(0);
}
