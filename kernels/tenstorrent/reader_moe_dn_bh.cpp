#include <cstdint>
#include "api/dataflow/dataflow_api.h"

void kernel_main() {
    uint32_t act_addr = get_arg_val<uint32_t>(0);
    uint32_t kt = get_arg_val<uint32_t>(1);
    uint32_t nt = get_arg_val<uint32_t>(2);
    uint32_t topk = get_arg_val<uint32_t>(3);
    uint32_t batch = get_arg_val<uint32_t>(4);
    uint32_t start_work = get_arg_val<uint32_t>(5);
    uint32_t num_work = get_arg_val<uint32_t>(6);
    uint32_t block_k = get_arg_val<uint32_t>(7);

    uint32_t dn_addr = get_common_arg_val<uint32_t>(0);

    constexpr uint32_t cb_in0 = tt::CBIndex::c_0;
    constexpr uint32_t cb_in1 = tt::CBIndex::c_1;

    constexpr uint32_t b_tile_bytes = get_compile_time_arg_val(0);
    constexpr auto sa_args = TensorAccessorArgs<1>();
    const auto sa = TensorAccessor(sa_args, act_addr);
    constexpr auto sd_args = TensorAccessorArgs<sa_args.next_compile_time_args_offset()>();
    const auto sd = TensorAccessor(sd_args, dn_addr);

    uint32_t tiles_per_exp = kt * nt;
    uint32_t end_work = start_work + num_work;

    for (uint32_t wid = start_work; wid < end_work; ++wid) {
        uint32_t bi = wid / nt;
        if (bi >= batch) break;
        uint32_t n = wid % nt;
        for (uint32_t s = 0; s < topk; ++s) {
            uint32_t exp_id = get_common_arg_val<uint32_t>(1 + bi * topk + s);
            uint32_t a_base = (bi * topk + s) * kt;
            uint32_t b_base = exp_id * tiles_per_exp;
            for (uint32_t k0 = 0; k0 < kt; k0 += block_k) {
                uint32_t cur_k = (k0 + block_k <= kt) ? block_k : (kt - k0);
                cb_reserve_back(cb_in0, cur_k);
                cb_reserve_back(cb_in1, cur_k);
                uint32_t l1_a = get_write_ptr(cb_in0);
                uint32_t l1_b = get_write_ptr(cb_in1);
                for (uint32_t ki = 0; ki < cur_k; ++ki) {
                    noc_async_read_page(a_base + k0 + ki, sa, l1_a + ki * 2048);
                    noc_async_read_page(b_base + (k0 + ki) * nt + n, sd, l1_b + ki * b_tile_bytes);
                }
                noc_async_read_barrier();
                cb_push_back(cb_in0, cur_k);
                cb_push_back(cb_in1, cur_k);
            }
        }
    }
}
