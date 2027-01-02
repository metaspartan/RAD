#include "bh_ccl_common.hpp"
#include "tt_metal/fabric/hw/inc/tt_fabric_api.h"

namespace {

uint32_t read_noc_column(uint32_t scratch_addr, uint64_t reg_noc_addr) {
    noc_async_read(reg_noc_addr, scratch_addr, 4u);
    noc_async_read_barrier();
    invalidate_l1_cache();
    return (*bh_ccl::words(scratch_addr)) & 0x3Fu;
}

}

void kernel_main() {
    using namespace bh_ccl;
    const uint32_t area_addr = get_common_arg_val<uint32_t>(CARG_AREA);
    const uint32_t grid_w = get_common_arg_val<uint32_t>(CARG_GRID_W);
    const uint32_t lanes_arg = get_common_arg_val<uint32_t>(CARG_ACTIVE_LANES);
    const uint32_t n_lanes = clamp_lanes(lanes_arg);
    *area_word(area_addr, AREA_ACTIVE_LANES) = n_lanes;

    const l1_word* way = area_word(area_addr, AREA_WAY);
    auto* hdr0 = reinterpret_cast<volatile tt_l1_ptr PACKET_HEADER_TYPE*>(area_word(area_addr, AREA_HEADERS));
    fabric_set_unicast_route(hdr0, way[WAY_PEER_CHIP], way[WAY_PEER_MESH]);

    auto* hdr1 = reinterpret_cast<volatile tt_l1_ptr PACKET_HEADER_TYPE*>(area_word(area_addr, AREA_HEADERS + 32u));
    fabric_set_unicast_route(hdr1, way[WAY_PEER_CHIP], way[WAY_PEER_MESH]);

    const auto* table = reinterpret_cast<tt_l1_ptr tensix_fabric_connections_l1_info_t*>(FABRIC_CONNECTIONS_BASE);
    const uint32_t scratch = reinterpret_cast<uint32_t>(area_word(area_addr, AREA_STAMP + 1u));

    uint32_t col_map[16];
    const uint32_t w_lim = (grid_w < 16u) ? grid_w : 16u;
    for (uint32_t x = 0u; x < w_lim; ++x) {
        col_map[x] = read_noc_column(scratch, core_l1_noc_addr(x, grid_w, NOC_NODE_ID));
    }

    uint32_t taken = 0u;
    for (uint32_t lane = 0u; lane < n_lanes; ++lane) {
        const uint32_t chan = way[WAY_CHAN0 + lane];
        const auto& router = table->read_only[chan];
        const uint32_t router_col = read_noc_column(scratch, get_noc_addr(router.edm_noc_x, router.edm_noc_y, NOC_NODE_ID));
        uint32_t best = lane % w_lim;
        uint32_t nearest = noc_size_x;
        for (uint32_t x = 0u; x < w_lim; ++x) {
            const uint32_t dist = (col_map[x] + noc_size_x - router_col) % noc_size_x;
            if (((taken >> x) & 1u) == 0u && dist < nearest) {
                best = x;
                nearest = dist;
            }
        }
        taken |= (1u << best);
        *area_word(area_addr, AREA_SENDERS + lane) = best;
    }

    *area_word(area_addr, AREA_COUNT) = 0u;
    *area_word(area_addr, AREA_COUNT + 4u) = 0u;
    *area_word(area_addr, AREA_COUNT + 8u) = 0u;
    *area_word(area_addr, AREA_LEFT) = 0u;
    for (uint32_t r = 0u; r < 64u; ++r) {
        *area_word(area_addr, AREA_READY + r) = 0u;
    }
    settle(area_word(area_addr, AREA_READY + 63u));
    reset_trids();
}
