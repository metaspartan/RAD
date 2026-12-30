#include <cstdint>
#include "api/dataflow/dataflow_api.h"

static inline void pack_row_to_tile_bf16(const uint16_t* src, uint16_t* dst) {
    uint32_t* dst32 = reinterpret_cast<uint32_t*>(dst);
    for (uint32_t i = 0; i < 512; ++i) {
        dst32[i] = 0;
    }
    const uint32_t* s32 = reinterpret_cast<const uint32_t*>(src);
    uint32_t* d0 = reinterpret_cast<uint32_t*>(dst);
    uint32_t* d1 = reinterpret_cast<uint32_t*>(dst + 256);
    for (uint32_t c = 0; c < 8; ++c) {
        d0[c] = s32[c];
        d1[c] = s32[8 + c];
    }
}

void kernel_main() {
    uint32_t a_addr = get_arg_val<uint32_t>(0);
    uint32_t kt = get_arg_val<uint32_t>(1);
    uint32_t nt = get_arg_val<uint32_t>(2);
    uint32_t topk = get_arg_val<uint32_t>(3);
    uint32_t batch = get_arg_val<uint32_t>(4);
    uint32_t start_work = get_arg_val<uint32_t>(5);
    uint32_t num_work = get_arg_val<uint32_t>(6);
    uint32_t block_k = get_arg_val<uint32_t>(7);

    uint32_t gate_addr = get_common_arg_val<uint32_t>(0);
    uint32_t up_addr = get_common_arg_val<uint32_t>(1);

    constexpr uint32_t cb_in0 = tt::CBIndex::c_0;
    constexpr uint32_t cb_gate = tt::CBIndex::c_1;
    constexpr uint32_t cb_up = tt::CBIndex::c_2;
    constexpr uint32_t cb_a_rm = tt::CBIndex::c_3;

    constexpr uint32_t b_tile_bytes = get_compile_time_arg_val(0);
    constexpr auto sa_args = TensorAccessorArgs<1>();
    const auto sa = TensorAccessor(sa_args, a_addr);
    constexpr auto sg_args = TensorAccessorArgs<sa_args.next_compile_time_args_offset()>();
    const auto sg = TensorAccessor(sg_args, gate_addr);
    constexpr auto su_args = TensorAccessorArgs<sg_args.next_compile_time_args_offset()>();
    const auto su = TensorAccessor(su_args, up_addr);

    uint32_t tiles_per_exp = kt * nt;
    uint32_t per_b = topk * nt;
    uint32_t end_work = start_work + num_work;
    uint32_t l1_rm_base = get_write_ptr(cb_a_rm);
    uint32_t cur_cached_b = 0xFFFFFFFFu;

    for (uint32_t wid = start_work; wid < end_work; ++wid) {
        uint32_t bi = wid / per_b;
        if (bi >= batch) break;
        uint32_t rem = wid % per_b;
        uint32_t slot = rem / nt;
        uint32_t n = rem % nt;
        uint32_t exp_id = get_common_arg_val<uint32_t>(2 + bi * topk + slot);
        uint32_t b_base = exp_id * tiles_per_exp;

        if (bi != cur_cached_b) {
            cur_cached_b = bi;
            for (uint32_t k0 = 0; k0 < kt; k0 += block_k) {
                uint32_t cur_k = (k0 + block_k <= kt) ? block_k : (kt - k0);
                for (uint32_t ki = 0; ki < cur_k; ++ki) {
                    noc_async_read_page(bi * kt + k0 + ki, sa, l1_rm_base + (k0 + ki) * 64);
                }
                noc_async_read_barrier();
            }
        }

        for (uint32_t k0 = 0; k0 < kt; k0 += block_k) {
            uint32_t cur_k = (k0 + block_k <= kt) ? block_k : (kt - k0);
            cb_reserve_back(cb_in0, cur_k);
            cb_reserve_back(cb_gate, cur_k);
            cb_reserve_back(cb_up, cur_k);
            uint32_t l1_a = get_write_ptr(cb_in0);
            uint32_t l1_g = get_write_ptr(cb_gate);
            uint32_t l1_u = get_write_ptr(cb_up);
            for (uint32_t ki = 0; ki < cur_k; ++ki) {
                uint32_t idx = b_base + (k0 + ki) * nt + n;
                noc_async_read_page(idx, sg, l1_g + ki * b_tile_bytes);
                noc_async_read_page(idx, su, l1_u + ki * b_tile_bytes);
                const uint16_t* src = reinterpret_cast<const uint16_t*>(l1_rm_base + (k0 + ki) * 64);
                uint16_t* dst = reinterpret_cast<uint16_t*>(l1_a + ki * 2048);
                pack_row_to_tile_bf16(src, dst);
            }
            noc_async_read_barrier();
            cb_push_back(cb_in0, cur_k);
            cb_push_back(cb_gate, cur_k);
            cb_push_back(cb_up, cur_k);
        }
    }
}
