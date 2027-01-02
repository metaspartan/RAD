#include "bh_ccl_common.hpp"
#include "tt_metal/fabric/hw/inc/edm_fabric/edm_fabric_worker_adapters.hpp"
#include "tt_metal/fabric/hw/inc/tt_fabric_api.h"

namespace bh_top16 {

constexpr uint32_t K = 16u;
constexpr uint32_t PAIR_BYTES = 8u;
constexpr uint32_t PAYLOAD_BYTES = K * PAIR_BYTES;
constexpr uint32_t TOTAL_BYTES = PAYLOAD_BYTES + bh_ccl::BH_CCL_STAMP_BYTES;

struct Candidate {
    float logit;
    uint32_t token_id;
};

inline bool better_cand(const Candidate& a, const Candidate& b) {
    if (a.logit != b.logit) {
        return a.logit > b.logit;
    }
    return a.token_id < b.token_id;
}

inline void merge_top16(const Candidate* local_c, const Candidate* remote_c, Candidate* out_c) {
    Candidate all[2u * K];
    for (uint32_t i = 0u; i < K; ++i) {
        all[i] = local_c[i];
        all[K + i] = remote_c[i];
    }
    for (uint32_t i = 0u; i < K; ++i) {
        uint32_t best = i;
        for (uint32_t j = i + 1u; j < 2u * K; ++j) {
            if (better_cand(all[j], all[best])) {
                best = j;
            }
        }
        if (best != i) {
            Candidate tmp = all[i];
            all[i] = all[best];
            all[best] = tmp;
        }
        out_c[i] = all[i];
    }
}

}

void kernel_main() {
    using namespace bh_ccl;
    using namespace bh_top16;

    const uint32_t local_in_l1 = get_arg_val<uint32_t>(0);
    const uint32_t merged_out_l1 = get_arg_val<uint32_t>(1);
    const uint32_t area_addr = get_arg_val<uint32_t>(2);
    const uint32_t tx_buf_l1 = get_arg_val<uint32_t>(3);
    const uint32_t packet_bytes = get_arg_val<uint32_t>(4);
    const uint32_t peer_noc_x = get_arg_val<uint32_t>(5);
    const uint32_t peer_noc_y = get_arg_val<uint32_t>(6);

    const uint32_t sum_id = next_sum_id(area_addr, 0u);
    const l1_word* way = area_word(area_addr, AREA_WAY);
    const uint32_t fab_channel = way[WAY_CHAN0];

    const auto* src_w = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(local_in_l1);
    auto* tx_w = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(tx_buf_l1);
    for (uint32_t i = 0u; i < PAYLOAD_BYTES / 4u; ++i) {
        tx_w[i] = src_w[i];
    }
    write_stamp(tx_buf_l1 + PAYLOAD_BYTES, sum_id);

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
        reinterpret_cast<volatile uint32_t*>(area_word(area_addr, AREA_CLOSED)),
        reinterpret_cast<uint32_t>(area_word(area_addr, AREA_CURSOR)),
        to.worker_free_slots_stream_id,
        StreamId{0xFFFFFFFFu}
    );
    router.open();

    auto* hdr = reinterpret_cast<volatile tt_l1_ptr PACKET_HEADER_TYPE*>(area_word(area_addr, AREA_HEADERS));
    fabric_set_unicast_route(hdr, way[WAY_PEER_CHIP], way[WAY_PEER_MESH]);
    const uint32_t land_l1 = landing_addr(area_addr, sum_id, 0u, packet_bytes, TOTAL_BYTES);
    const uint64_t remote_dst = get_noc_addr(peer_noc_x, peer_noc_y, land_l1);
    hdr->to_noc_unicast_write(tt::tt_fabric::NocUnicastCommandHeader{remote_dst}, TOTAL_BYTES);

    router.wait_for_empty_write_slot();
    router.send_current_slot_non_blocking(tx_buf_l1, TOTAL_BYTES, reinterpret_cast<uint32_t>(hdr));
    noc_async_writes_flushed();

    wait_stamp_dm(area_addr, sum_id, 0u, packet_bytes);

    Candidate local_c[K];
    Candidate remote_c[K];
    Candidate merged_c[K];
    const auto* rem_w = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(land_l1);
    for (uint32_t i = 0u; i < K; ++i) {
        uint32_t lb = src_w[2u * i];
        local_c[i].logit = __builtin_bit_cast(float, lb);
        local_c[i].token_id = src_w[2u * i + 1u];
        uint32_t rb = rem_w[2u * i];
        remote_c[i].logit = __builtin_bit_cast(float, rb);
        remote_c[i].token_id = rem_w[2u * i + 1u];
    }

    merge_top16(local_c, remote_c, merged_c);

    auto* out_w = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(merged_out_l1);
    for (uint32_t i = 0u; i < K; ++i) {
        out_w[2u * i] = __builtin_bit_cast(uint32_t, merged_c[i].logit);
        out_w[2u * i + 1u] = merged_c[i].token_id;
    }
    settle(out_w + 2u * K - 1u);

    router.close();
    noc_async_write_barrier();
    reset_trids();
}
