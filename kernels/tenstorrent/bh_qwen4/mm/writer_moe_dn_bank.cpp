#include <cstdint>
#include "api/dataflow/dataflow_api.h"
#include "../bh_qwen4_layout.hpp"

void kernel_main() {
    uint32_t route_addr = get_arg_val<uint32_t>(0);
    uint32_t down_addr = get_arg_val<uint32_t>(1);
    uint32_t bank_id = get_arg_val<uint32_t>(2);
    uint32_t sub_idx = get_arg_val<uint32_t>(3);
    uint32_t n_sub = get_arg_val<uint32_t>(4);

    constexpr uint32_t route_page_bytes = static_cast<uint32_t>(sizeof(BhRouteMeta));
    constexpr auto r_args = TensorAccessorArgs<0>();
    const auto r_acc = TensorAccessor(r_args, route_addr, route_page_bytes);
    constexpr auto d_args = TensorAccessorArgs<r_args.next_compile_time_args_offset()>();
    constexpr tt::CBIndex cb_route = tt::CBIndex::c_2;
    constexpr tt::CBIndex cb_out = tt::CBIndex::c_16;
    const uint32_t d_tb = get_tile_size(cb_out);
    const auto d_acc = TensorAccessor(d_args, down_addr, d_tb);

    cb_wait_front(cb_route, 1);
    invalidate_l1_cache();
    const BhRouteMeta* route = reinterpret_cast<const BhRouteMeta*>(get_read_ptr(cb_route));
    uint32_t n_groups = route->n_exp_groups;
    if (n_groups > BH_MAX_EXP_GROUPS) {
        n_groups = BH_MAX_EXP_GROUPS;
    }

    uint32_t done_g = 0u;
    uint32_t vjob = 0u;
    for (uint32_t gi = 0u; gi < n_groups && done_g < 192u; ++gi) {
        const BhExpGroup& eg = route->exp_groups[gi];
        for (uint32_t off = 0u; off < eg.b_cnt && done_g < 192u; off += 8u) {
            uint32_t c_cnt = (off + 8u <= eg.b_cnt) ? 8u : (eg.b_cnt - off);
            if ((vjob % n_sub) == sub_idx) {
                ++done_g;
                uint32_t b_start = eg.b_start + off;
                for (uint32_t m = 0u; m < c_cnt; ++m) {
                    uint32_t bi = b_start + m;
                    cb_wait_front(cb_out, 8u);
                    uint32_t l1_r = get_read_ptr(cb_out);
                    uint32_t page_base = bi * 64u + bank_id * 8u;
                    for (uint32_t wi = 0u; wi < 8u; ++wi) {
                        noc_async_write_page(page_base + wi, d_acc, l1_r + wi * d_tb);
                    }
                    noc_async_writes_flushed();
                    cb_pop_front(cb_out, 8u);
                }
            }
            ++vjob;
        }
    }
    cb_pop_front(cb_route, 1);
    noc_async_write_barrier();
    noc_async_atomic_barrier();
}
