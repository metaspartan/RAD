#include <cstdint>
#include "api/dataflow/dataflow_api.h"

namespace {

constexpr uint32_t MNW_WR_VC = 3u;

FORCE_INLINE void mnw_fence(uint32_t addr) {
    const uint32_t v = *reinterpret_cast<const volatile uint32_t*>(addr);
    asm volatile("addi zero, %0, 0" :: "r"(v) : "memory");
}

template <uint32_t N_PARTS>
static inline void mnw_reduce_inv(
    uint32_t part_id,
    uint32_t sem_arrived_addr,
    uint32_t sem_ready_addr,
    const uint32_t* peer_xy
) {
    if constexpr (N_PARTS <= 1u) {
        return;
    } else {
        constexpr tt::CBIndex cb_acc = tt::CBIndex::c_28;
        constexpr tt::CBIndex cb_gather = tt::CBIndex::c_29;
        constexpr tt::CBIndex cb_inv = tt::CBIndex::c_30;
        constexpr tt::CBIndex cb_inv_bcast = tt::CBIndex::c_31;

        const uint32_t c0_x = peer_xy[0] & 0xFFu;
        const uint32_t c0_y = (peer_xy[0] >> 8) & 0xFFu;
        const uint32_t l1_gather = get_write_ptr(cb_gather);
        const uint32_t l1_inv = get_write_ptr(cb_inv);

        cb_reserve_back(cb_inv, 1u);
        cb_wait_front(cb_acc, 1u);
        uint32_t l_acc = get_read_ptr(cb_acc);

        if (part_id != 0u) {
            noc_async_write_one_packet(l_acc, get_noc_addr(c0_x, c0_y, l1_gather + (part_id << 12)), 4096u);
            noc_async_write_barrier();
            cb_pop_front(cb_acc, 1u);
            noc_semaphore_inc(get_noc_addr(c0_x, c0_y, sem_arrived_addr), 1u);
            noc_async_atomic_barrier();
            volatile tt_l1_ptr uint32_t* sem_ready = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(sem_ready_addr);
            noc_semaphore_wait(sem_ready, 1u);
            noc_semaphore_set(sem_ready, 0u);
            mnw_fence(sem_ready_addr);
            cb_push_back(cb_inv, 1u);
        } else {
            cb_reserve_back(cb_gather, N_PARTS);
            noc_async_write_one_packet(l_acc, get_noc_addr(c0_x, c0_y, l1_gather), 4096u);
            noc_async_write_barrier();
            cb_pop_front(cb_acc, 1u);
            volatile tt_l1_ptr uint32_t* sem_arr = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(sem_arrived_addr);
            noc_semaphore_wait(sem_arr, N_PARTS - 1u);
            noc_semaphore_set(sem_arr, 0u);
            mnw_fence(sem_arrived_addr);
            cb_push_back(cb_gather, N_PARTS);

            cb_wait_front(cb_inv_bcast, 1u);
            uint32_t l_bcast = get_read_ptr(cb_inv_bcast);
            for (uint32_t p = 0u; p < N_PARTS; ++p) {
                uint32_t px = peer_xy[p] & 0xFFu;
                uint32_t py = (peer_xy[p] >> 8) & 0xFFu;
                noc_async_write_one_packet(l_bcast, get_noc_addr(px, py, l1_inv), 2048u);
            }
            noc_async_write_barrier();
            cb_pop_front(cb_inv_bcast, 1u);
            for (uint32_t p = 1u; p < N_PARTS; ++p) {
                uint32_t px = peer_xy[p] & 0xFFu;
                uint32_t py = (peer_xy[p] >> 8) & 0xFFu;
                noc_semaphore_inc(get_noc_addr(px, py, sem_ready_addr), 1u);
            }
            noc_async_atomic_barrier();
            cb_push_back(cb_inv, 1u);
        }
    }
}

}

void kernel_main() {
    constexpr uint32_t MODE = get_compile_time_arg_val(0);
    constexpr uint32_t N_PARTS = get_compile_time_arg_val(1);
    constexpr uint32_t Y_TILE_BYTES = get_compile_time_arg_val(2);

    const uint32_t xo_addr = get_arg_val<uint32_t>(0);
    const uint32_t yo_addr = get_arg_val<uint32_t>(1);
    const uint32_t tap_addr = get_arg_val<uint32_t>(2);
    const uint32_t tap_tile_off = get_arg_val<uint32_t>(3);
    const uint32_t total_tiles = get_arg_val<uint32_t>(4);
    const uint32_t tm_start = get_arg_val<uint32_t>(5);
    const uint32_t tm_cnt = get_arg_val<uint32_t>(6);
    const uint32_t t_start = get_arg_val<uint32_t>(7);
    const uint32_t n_local = get_arg_val<uint32_t>(8);
    const uint32_t part_id = get_arg_val<uint32_t>(9);
    const uint32_t sem_arrived_addr = (N_PARTS > 1u) ? get_semaphore(get_arg_val<uint32_t>(10)) : 0u;
    const uint32_t sem_ready_addr = (N_PARTS > 1u) ? get_semaphore(get_arg_val<uint32_t>(11)) : 0u;

    uint32_t peer_xy[16] = {};
    if constexpr (N_PARTS > 1u) {
        constexpr uint32_t n_pk = (N_PARTS + 1u) >> 1;
        for (uint32_t i = 0u; i < n_pk; ++i) {
            uint32_t pk = get_arg_val<uint32_t>(12u + i);
            peer_xy[i * 2u] = pk & 0xFFFFu;
            peer_xy[i * 2u + 1u] = pk >> 16;
        }
    }

    constexpr tt::CBIndex cb_xout = tt::CBIndex::c_16;
    constexpr tt::CBIndex cb_yout = tt::CBIndex::c_17;

    if (tm_cnt == 0u || n_local == 0u) {
        return;
    }

    uint64_t door[8];
    for (uint32_t b = 0u; b < 8u; ++b) {
        door[b] = get_noc_addr_from_bank_id<true>(b, 0u);
    }

    auto wr_bf16 = [&](uint32_t addr, uint32_t page, uint32_t l1_src) {
        noc_async_write_one_packet(l1_src, door[page & 7u] + addr + ((page >> 3) << 11), 2048u, noc_index, MNW_WR_VC);
    };
    auto wr_y = [&](uint32_t addr, uint32_t page, uint32_t l1_src) {
        noc_async_write_one_packet(l1_src, door[page & 7u] + addr + (page >> 3) * Y_TILE_BYTES, Y_TILE_BYTES, noc_index, MNW_WR_VC);
    };

    for (uint32_t m = 0u; m < tm_cnt; ++m) {
        uint32_t base = (tm_start + m) * total_tiles + t_start;
        if constexpr (MODE != 0u) {
            mnw_reduce_inv<N_PARTS>(part_id, sem_arrived_addr, sem_ready_addr, peer_xy);
            if constexpr (N_PARTS > 1u) {
                cb_wait_front(cb_xout, n_local);
                uint32_t l_xo = get_read_ptr(cb_xout);
                for (uint32_t j = 0u; j < n_local; ++j) {
                    wr_bf16(xo_addr, base + j, l_xo + (j << 11));
                    if constexpr (MODE == 2u) {
                        wr_bf16(tap_addr, tap_tile_off + base + j, l_xo + (j << 11));
                    }
                }
                noc_async_writes_flushed();
                cb_pop_front(cb_xout, n_local);
            } else {
                for (uint32_t t0 = 0u; t0 < n_local; t0 += 16u) {
                    uint32_t cur = (t0 + 16u <= n_local) ? 16u : (n_local - t0);
                    cb_wait_front(cb_xout, cur);
                    uint32_t l_xo = get_read_ptr(cb_xout);
                    for (uint32_t j = 0u; j < cur; ++j) {
                        wr_bf16(xo_addr, base + t0 + j, l_xo + (j << 11));
                        if constexpr (MODE == 2u) {
                            wr_bf16(tap_addr, tap_tile_off + base + t0 + j, l_xo + (j << 11));
                        }
                    }
                    noc_async_writes_flushed();
                    cb_pop_front(cb_xout, cur);
                }
            }
            mnw_reduce_inv<N_PARTS>(part_id, sem_arrived_addr, sem_ready_addr, peer_xy);
        } else {
            mnw_reduce_inv<N_PARTS>(part_id, sem_arrived_addr, sem_ready_addr, peer_xy);
        }
        if constexpr (N_PARTS > 1u) {
            cb_wait_front(cb_yout, n_local);
            uint32_t l_yo = get_read_ptr(cb_yout);
            for (uint32_t j = 0u; j < n_local; ++j) {
                wr_y(yo_addr, base + j, l_yo + j * Y_TILE_BYTES);
            }
            noc_async_writes_flushed();
            cb_pop_front(cb_yout, n_local);
        } else {
            for (uint32_t t0 = 0u; t0 < n_local; t0 += 16u) {
                uint32_t cur = (t0 + 16u <= n_local) ? 16u : (n_local - t0);
                cb_wait_front(cb_yout, cur);
                uint32_t l_yo = get_read_ptr(cb_yout);
                for (uint32_t j = 0u; j < cur; ++j) {
                    wr_y(yo_addr, base + t0 + j, l_yo + j * Y_TILE_BYTES);
                }
                noc_async_writes_flushed();
                cb_pop_front(cb_yout, cur);
            }
        }
    }
    noc_async_write_barrier();
}
