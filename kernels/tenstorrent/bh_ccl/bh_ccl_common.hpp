#pragma once
#include <cstdint>

#ifdef COMPILE_FOR_TRISC
#include "api/compute/common.h"
#include "api/compute/tile_move_copy.h"
namespace bh_ccl {
using l1_word = volatile tt_l1_ptr uint32_t;
inline l1_word* words(uint32_t addr) { return reinterpret_cast<l1_word*>(addr); }
inline uint32_t core_index(uint32_t grid_w) {
    return grid_w * get_absolute_logical_y() + get_absolute_logical_x();
}
}
#else
#include "api/dataflow/dataflow_api.h"
#include "internal/firmware_common.h"
namespace bh_ccl {
using l1_word = volatile tt_l1_ptr uint32_t;
inline l1_word* words(uint32_t addr) { return reinterpret_cast<l1_word*>(addr); }
inline uint32_t core_index(uint32_t grid_w) {
    return grid_w * get_absolute_logical_y() + get_absolute_logical_x();
}
inline void settle(const l1_word* ptr) {
    const uint32_t v = *ptr;
    asm volatile("and x0, x0, %0" : : "r"(v) : "memory");
}
inline coord_t worker_virt_coord(uint32_t idx, uint32_t grid_w) {
    return get_virtual_coord_from_worker_logical_coord(idx % grid_w, idx / grid_w);
}
inline uint64_t core_l1_noc_addr(uint32_t idx, uint32_t grid_w, uint32_t addr) {
    const auto c = worker_virt_coord(idx, grid_w);
    return get_noc_addr(c.x, c.y, addr);
}
inline uint64_t row_mcast_noc_addr(uint32_t first_idx, uint32_t last_idx, uint32_t grid_w, uint32_t addr) {
    const auto a = worker_virt_coord(first_idx, grid_w);
    const auto b = worker_virt_coord(last_idx, grid_w);
    return noc_index == 0
        ? get_noc_multicast_addr(a.x, a.y, b.x, b.y, addr)
        : get_noc_multicast_addr(b.x, b.y, a.x, a.y, addr);
}
}
#endif

namespace bh_ccl {

constexpr uint32_t BH_CCL_CARDS = 2;
constexpr uint32_t BH_CCL_LINKS = 1;
constexpr uint32_t BH_CCL_LANES = 2;
constexpr uint32_t BH_CCL_PLACES = 1;
constexpr uint32_t BH_CCL_STAMP_BYTES = 64;
constexpr uint32_t BH_CCL_FULL_READY = 128;
constexpr uint32_t BH_CCL_HEAD_WORDS = 304;
constexpr uint32_t BH_CCL_ALIGN_BYTES = 64;

enum AreaWords : uint32_t {
    AREA_ME = 0,
    AREA_PLACE0 = 1,
    AREA_PLACE1 = 2,
    AREA_WAY = 8,
    AREA_COUNT = 64,
    AREA_LEFT = 76,
    AREA_CLOSED = 80,
    AREA_CURSOR = 84,
    AREA_SENDERS = 88,
    AREA_STAMP = 96,
    AREA_HEADERS = 112,
    AREA_READY = 240,
    AREA_HEAD = 304
};

enum WayFields : uint32_t {
    WAY_PEER_CHIP = 0,
    WAY_PEER_MESH = 1,
    WAY_HOP_E = 2,
    WAY_HOP_W = 3,
    WAY_HOP_N = 4,
    WAY_HOP_S = 5,
    WAY_PLACE = 6,
    WAY_CHAN0 = 7,
    WAY_CHAN1 = 8
};

enum CommonArgs : uint32_t {
    CARG_SRC = 0,
    CARG_AREA = 1,
    CARG_DST = 2,
    CARG_PACKET_BYTES = 3,
    CARG_HEADER_BYTES = 4,
    CARG_LINE_CORES = 5,
    CARG_GRID_W = 6,
    CARG_EACH_TILES = 7,
    CARG_PIECE_WIDE = 8,
    CARG_TOGETHER = 9,
    CARG_ACROSS = 10,
    CARG_SHARE = 11,
    CARG_CORE_BYTES = 12
};

inline l1_word* area_word(uint32_t area_addr, uint32_t word_off) {
    return words(area_addr) + word_off;
}

inline uint32_t next_sum_id(uint32_t area_addr, uint32_t proc_slot) {
    l1_word* cnt = area_word(area_addr, AREA_COUNT + 4u * proc_slot);
    const uint32_t id = *cnt + 1u;
    *cnt = id;
    return id;
}

inline uint32_t landing_addr(uint32_t area_addr, uint32_t sum_id, uint32_t place, uint32_t packet_bytes, uint32_t size) {
    const uint32_t slot = (sum_id & 1u) * BH_CCL_PLACES + place;
    return area_addr + 4u * AREA_HEAD + (slot + 1u) * packet_bytes - size;
}

inline bool stamp_here(uint32_t area_addr, uint32_t sum_id, uint32_t place, uint32_t packet_bytes) {
    const l1_word* at = words(landing_addr(area_addr, sum_id, place, packet_bytes, BH_CCL_STAMP_BYTES));
    return at[0] == sum_id && at[4] == sum_id && at[8] == sum_id && at[12] == sum_id;
}

#ifndef COMPILE_FOR_TRISC
inline void write_stamp(uint32_t stamp_addr, uint32_t sum_id) {
    l1_word* s = words(stamp_addr);
    s[0] = sum_id;
    s[4] = sum_id;
    s[8] = sum_id;
    s[12] = sum_id;
    settle(s);
}

inline void wait_stamp_dm(uint32_t area_addr, uint32_t sum_id, uint32_t place, uint32_t packet_bytes) {
    while (!stamp_here(area_addr, sum_id, place, packet_bytes)) {
        invalidate_l1_cache();
    }
}
#else
#ifdef TRISC_UNPACK
inline void wait_stamp_trisc(uint32_t area_addr, uint32_t sum_id, uint32_t place, uint32_t packet_bytes) {
    do {
        ckernel::invalidate_data_cache();
    } while (*area_word(area_addr, AREA_LEFT) != (2u * sum_id) || !stamp_here(area_addr, sum_id, place, packet_bytes));
}
#endif
#endif

}
