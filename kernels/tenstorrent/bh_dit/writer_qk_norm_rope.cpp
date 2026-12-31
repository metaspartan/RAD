#include <cstdint>
#include "api/dataflow/dataflow_api.h"
#include "bh_dit_common.hpp"

void kernel_main() {
    uint32_t core_id = get_arg_val<uint32_t>(0);
    uint32_t n_cores = get_arg_val<uint32_t>(1);

    uint32_t q_addr = get_common_arg_val<uint32_t>(0);
    uint32_t q_elem_off = get_common_arg_val<uint32_t>(1);
    uint32_t k_addr = get_common_arg_val<uint32_t>(2);
    uint32_t k_elem_off = get_common_arg_val<uint32_t>(3);
    uint32_t cos_addr = get_common_arg_val<uint32_t>(4);
    uint32_t cos_elem_off = get_common_arg_val<uint32_t>(5);
    uint32_t sin_addr = get_common_arg_val<uint32_t>(6);
    uint32_t sin_elem_off = get_common_arg_val<uint32_t>(7);
    uint32_t seq_len = get_common_arg_val<uint32_t>(8);
    uint32_t n_head = get_common_arg_val<uint32_t>(9);
    uint32_t dh = get_common_arg_val<uint32_t>(10);
    uint32_t rope_mode = get_common_arg_val<uint32_t>(11);
    uint32_t do_k = get_common_arg_val<uint32_t>(12);

    constexpr uint32_t DH_TILES = get_compile_time_arg_val(0);
    constexpr auto q_args = TensorAccessorArgs<1>();
    const auto q_acc = TensorAccessor(q_args, q_addr, 2048u);
    constexpr auto k_args = TensorAccessorArgs<q_args.next_compile_time_args_offset()>();
    const auto k_acc = TensorAccessor(k_args, k_addr, 2048u);
    constexpr auto cos_args = TensorAccessorArgs<k_args.next_compile_time_args_offset()>();
    const auto cos_acc = TensorAccessor(cos_args, cos_addr, 2048u);
    constexpr auto sin_args = TensorAccessorArgs<cos_args.next_compile_time_args_offset()>();
    const auto sin_acc = TensorAccessor(sin_args, sin_addr, 2048u);

    constexpr tt::CBIndex cb_out = tt::CBIndex::c_16;
    constexpr tt::CBIndex cb_stg = tt::CBIndex::c_17;
    constexpr tt::CBIndex cb_cpg = tt::CBIndex::c_18;

    if (seq_len == 0u || n_head == 0u || dh == 0u) {
        return;
    }

    uint32_t mt = (seq_len + 31u) >> 5;
    uint32_t total_work = n_head * mt;
    uint32_t base_w = total_work / n_cores;
    uint32_t rem_w = total_work % n_cores;
    uint32_t w_start = core_id * base_w + ((core_id < rem_w) ? core_id : rem_w);
    uint32_t w_cnt = base_w + ((core_id < rem_w) ? 1u : 0u);
    if (w_cnt == 0u) {
        return;
    }

    uint32_t stage_l1 = get_write_ptr(cb_stg);
    BhPageCache pc_cos{get_write_ptr(cb_cpg), 0xFFFFFFFFu};
    BhPageCache pc_sin{get_write_ptr(cb_cpg) + 2048u, 0xFFFFFFFFu};

    uint32_t stride_tok = n_head * dh;
    uint32_t half_d = dh >> 1;
    uint32_t passes = (do_k != 0u) ? 2u : 1u;

    float vec[256];
    uint32_t c_u32[256];
    uint32_t s_u32[256];
    uint32_t out_u32[256];

    for (uint32_t wi = 0u; wi < w_cnt; ++wi) {
        uint32_t wid = w_start + wi;
        uint32_t h = wid / mt;
        uint32_t tm = wid - h * mt;
        uint32_t r0 = tm << 5;
        uint32_t r_lim = (r0 + 32u <= seq_len) ? 32u : (seq_len - r0);

        for (uint32_t pass = 0u; pass < passes; ++pass) {
            cb_wait_front(cb_out, DH_TILES);
            uint32_t l1_o = get_read_ptr(cb_out);

            for (uint32_t r = 0u; r < r_lim; ++r) {
                uint32_t tok = r0 + r;
                for (uint32_t dt = 0u; dt < DH_TILES; ++dt) {
                    uint32_t d0 = dt << 5;
                    if (d0 >= dh) continue;
                    uint32_t d_lim = (d0 + 32u <= dh) ? 32u : (dh - d0);
                    const uint16_t* t16 = reinterpret_cast<const uint16_t*>(l1_o + (dt << 11));
                    for (uint32_t d = 0u; d < d_lim; ++d) {
                        vec[d0 + d] = bh_bf16_to_f32(t16[bh_tile_off(r, d)]);
                    }
                }

                if (rope_mode == 1u) {
                    uint32_t cs_base = (tok * n_head + h) * half_d;
                    bh_read_f32_cached(cos_acc, cos_elem_off + cs_base, half_d, c_u32, pc_cos);
                    bh_read_f32_cached(sin_acc, sin_elem_off + cs_base, half_d, s_u32, pc_sin);
                    for (uint32_t i = 0u; i < half_d; ++i) {
                        float cv = bh_u32_as_f32(c_u32[i]);
                        float sv = bh_u32_as_f32(s_u32[i]);
                        float x0 = vec[i];
                        float x1 = vec[i + half_d];
                        out_u32[i] = bh_f32_as_u32(x0 * cv - x1 * sv);
                        out_u32[i + half_d] = bh_f32_as_u32(x1 * cv + x0 * sv);
                    }
                } else {
                    bh_read_f32_cached(cos_acc, cos_elem_off + tok * dh, dh, c_u32, pc_cos);
                    bh_read_f32_cached(sin_acc, sin_elem_off + tok * dh, dh, s_u32, pc_sin);
                    for (uint32_t i = 0u; i < half_d; ++i) {
                        uint32_t i0 = i << 1;
                        uint32_t i1 = i0 + 1u;
                        float cv = bh_u32_as_f32(c_u32[i0]);
                        float sv = bh_u32_as_f32(s_u32[i0]);
                        float x0 = vec[i0];
                        float x1 = vec[i1];
                        out_u32[i0] = bh_f32_as_u32(x0 * cv - x1 * sv);
                        out_u32[i1] = bh_f32_as_u32(x0 * sv + x1 * cv);
                    }
                }

                uint32_t dst_off = (pass == 0u ? q_elem_off : k_elem_off) + tok * stride_tok + h * dh;
                if (pass == 0u) {
                    bh_write_f32_span(q_acc, dst_off, dh, out_u32, stage_l1);
                } else {
                    bh_write_f32_span(k_acc, dst_off, dh, out_u32, stage_l1);
                }
            }
            cb_pop_front(cb_out, DH_TILES);
        }
    }
}
