#include <cstdint>
#include "dataflow_api.h"

void kernel_main() {
    constexpr uint32_t write_to_dram_spill = get_compile_time_arg_val(0);
    constexpr uint32_t push_tap_ring = get_compile_time_arg_val(1);
    constexpr uint32_t tap_ring_mask = get_compile_time_arg_val(2);

    uint32_t dst_l1_addr = get_arg_val<uint32_t>(0);
    uint32_t dst_dram_addr = get_arg_val<uint32_t>(1);
    uint32_t num_m_tiles = get_arg_val<uint32_t>(2);
    uint32_t num_n_shard_tiles = get_arg_val<uint32_t>(3);
    uint32_t global_nt = get_arg_val<uint32_t>(4);
    uint32_t start_m = get_arg_val<uint32_t>(5);
    uint32_t start_n = get_arg_val<uint32_t>(6);
    uint32_t tap_ring_k_l1_addr = get_arg_val<uint32_t>(7);
    uint32_t tap_ring_v_l1_addr = get_arg_val<uint32_t>(8);
    uint32_t tap_write_pos = get_arg_val<uint32_t>(9);
    uint32_t tap_d_tiles = get_arg_val<uint32_t>(10);

    constexpr uint32_t cb_out = tt::CBIndex::c_16;
    constexpr uint32_t cb_new_k = tt::CBIndex::c_17;
    constexpr uint32_t cb_new_v = tt::CBIndex::c_18;

    const uint32_t out_tile_bytes = get_tile_size(cb_out);
    const DataFormat out_df = get_dataformat(cb_out);

    const InterleavedAddrGenFast<true> dst_dram = {
        .bank_base_address = dst_dram_addr,
        .page_size = out_tile_bytes,
        .data_format = out_df
    };

    uint32_t local_idx = 0;
    for (uint32_t m = 0; m < num_m_tiles; ++m) {
        for (uint32_t n = 0; n < num_n_shard_tiles; ++n) {
            cb_wait_front(cb_out, 1);
            uint32_t src_l1 = get_read_ptr(cb_out);
            uint32_t tgt_l1 = dst_l1_addr + local_idx * out_tile_bytes;
            if (tgt_l1 != src_l1) {
                noc_async_write(src_l1, get_noc_addr(tgt_l1), out_tile_bytes);
                noc_async_write_barrier();
            }
            if constexpr (write_to_dram_spill != 0) {
                uint32_t global_tile = (start_m + m) * global_nt + (start_n + n);
                noc_async_write_tile(global_tile, dst_dram, src_l1);
                noc_async_write_barrier();
            }
            cb_pop_front(cb_out, 1);
            ++local_idx;
        }
    }

    if constexpr (push_tap_ring != 0) {
        const uint32_t kv_tile_bytes = get_tile_size(cb_new_k);
        uint32_t slot = tap_write_pos & tap_ring_mask;
        for (uint32_t dt = 0; dt < tap_d_tiles; ++dt) {
            uint32_t off = (slot * tap_d_tiles + dt) * kv_tile_bytes;
            cb_wait_front(cb_new_k, 1);
            cb_wait_front(cb_new_v, 1);
            noc_async_write(get_read_ptr(cb_new_k), get_noc_addr(tap_ring_k_l1_addr + off), kv_tile_bytes);
            noc_async_write(get_read_ptr(cb_new_v), get_noc_addr(tap_ring_v_l1_addr + off), kv_tile_bytes);
            noc_async_write_barrier();
            cb_pop_front(cb_new_k, 1);
            cb_pop_front(cb_new_v, 1);
        }
    }
}
