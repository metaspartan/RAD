#include <cstdint>
#include "dataflow_api.h"

void kernel_main() {
    constexpr uint32_t src_in_l1 = get_compile_time_arg_val(0);
    constexpr uint32_t use_eth_edm = get_compile_time_arg_val(1);

    uint32_t local_src_addr = get_arg_val<uint32_t>(0);
    uint32_t remote_recv_l1_addr = get_arg_val<uint32_t>(1);
    uint32_t num_tiles = get_arg_val<uint32_t>(2);
    uint32_t tile_offset = get_arg_val<uint32_t>(3);
    uint32_t eth_recv_sem_id = get_arg_val<uint32_t>(4);
    uint32_t peer_noc_x = get_arg_val<uint32_t>(5);
    uint32_t peer_noc_y = get_arg_val<uint32_t>(6);

    constexpr uint32_t cb_local = tt::CBIndex::c_0;
    constexpr uint32_t cb_remote = tt::CBIndex::c_1;
    const uint32_t tile_bytes = get_tile_size(cb_local);
    const DataFormat df = get_dataformat(cb_local);

    const InterleavedAddrGenFast<true> dram_src = {
        .bank_base_address = local_src_addr,
        .page_size = tile_bytes,
        .data_format = df
    };

    const uint32_t sem_addr = get_semaphore(eth_recv_sem_id);
    volatile tt_l1_ptr uint32_t* recv_sem = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(sem_addr);

    for (uint32_t t = 0; t < num_tiles; ++t) {
        cb_reserve_back(cb_local, 1);
        uint32_t dst_local = get_write_ptr(cb_local);
        if constexpr (src_in_l1 != 0) {
            uint32_t src_l1 = local_src_addr + (tile_offset + t) * tile_bytes;
            if (src_l1 != dst_local) {
                noc_async_read(get_noc_addr(src_l1), dst_local, tile_bytes);
                noc_async_read_barrier();
            }
        } else {
            noc_async_read_tile(tile_offset + t, dram_src, dst_local);
            noc_async_read_barrier();
        }
        cb_push_back(cb_local, 1);

        cb_reserve_back(cb_remote, 1);
        uint32_t dst_remote = get_write_ptr(cb_remote);
        noc_semaphore_wait_min(recv_sem, t + 1);
        if constexpr (use_eth_edm != 0) {
            uint64_t edm_noc = get_noc_addr(peer_noc_x, peer_noc_y, remote_recv_l1_addr + t * tile_bytes);
            noc_async_read(edm_noc, dst_remote, tile_bytes);
            noc_async_read_barrier();
        } else {
            uint32_t staging_addr = remote_recv_l1_addr + t * tile_bytes;
            if (staging_addr != dst_remote) {
                noc_async_read(get_noc_addr(staging_addr), dst_remote, tile_bytes);
                noc_async_read_barrier();
            }
        }
        cb_push_back(cb_remote, 1);
    }
}
