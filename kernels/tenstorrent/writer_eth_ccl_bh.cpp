#include <cstdint>
#include "dataflow_api.h"

void kernel_main() {
    constexpr uint32_t dst_in_l1 = get_compile_time_arg_val(0);
    constexpr uint32_t use_eth_edm = get_compile_time_arg_val(1);
    constexpr uint32_t send_peer_copy = get_compile_time_arg_val(2);

    uint32_t local_dst_addr = get_arg_val<uint32_t>(0);
    uint32_t peer_send_l1_addr = get_arg_val<uint32_t>(1);
    uint32_t num_tiles = get_arg_val<uint32_t>(2);
    uint32_t tile_offset = get_arg_val<uint32_t>(3);
    uint32_t peer_sem_addr = get_arg_val<uint32_t>(4);
    uint32_t peer_noc_x = get_arg_val<uint32_t>(5);
    uint32_t peer_noc_y = get_arg_val<uint32_t>(6);

    constexpr uint32_t cb_out = tt::CBIndex::c_16;
    const uint32_t tile_bytes = get_tile_size(cb_out);
    const DataFormat df = get_dataformat(cb_out);

    const InterleavedAddrGenFast<true> dram_dst = {
        .bank_base_address = local_dst_addr,
        .page_size = tile_bytes,
        .data_format = df
    };

    for (uint32_t t = 0; t < num_tiles; ++t) {
        cb_wait_front(cb_out, 1);
        uint32_t src_l1 = get_read_ptr(cb_out);

        if constexpr (send_peer_copy != 0) {
            uint64_t peer_buf_noc = get_noc_addr(peer_noc_x, peer_noc_y, peer_send_l1_addr + t * tile_bytes);
            if constexpr (use_eth_edm != 0) {
                noc_async_write(src_l1, peer_buf_noc, tile_bytes);
                noc_async_write_barrier();
                uint64_t peer_sem_noc = get_noc_addr(peer_noc_x, peer_noc_y, peer_sem_addr);
                noc_semaphore_inc(peer_sem_noc, 1);
            } else {
                noc_async_write(src_l1, peer_buf_noc, tile_bytes);
                noc_async_write_barrier();
                uint64_t peer_sem_noc = get_noc_addr(peer_noc_x, peer_noc_y, peer_sem_addr);
                noc_semaphore_inc(peer_sem_noc, 1);
            }
        }

        if constexpr (dst_in_l1 != 0) {
            uint32_t tgt_l1 = local_dst_addr + (tile_offset + t) * tile_bytes;
            if (tgt_l1 != src_l1) {
                noc_async_write(src_l1, get_noc_addr(tgt_l1), tile_bytes);
                noc_async_write_barrier();
            }
        } else {
            noc_async_write_tile(tile_offset + t, dram_dst, src_l1);
            noc_async_write_barrier();
        }
        cb_pop_front(cb_out, 1);
    }
}
