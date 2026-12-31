#include <cstdint>
#include "api/dataflow/dataflow_api.h"
#include "bh_dit_common.hpp"

void kernel_main() {
    uint32_t core_id = get_arg_val<uint32_t>(0);
    uint32_t n_cores = get_arg_val<uint32_t>(1);

    uint32_t x_addr = get_common_arg_val<uint32_t>(0);
    uint32_t x_elem_off = get_common_arg_val<uint32_t>(1);
    uint32_t w_addr = get_common_arg_val<uint32_t>(2);
    uint32_t w_elem_off = get_common_arg_val<uint32_t>(3);
    uint32_t b_addr = get_common_arg_val<uint32_t>(4);
    uint32_t b_elem_off = get_common_arg_val<uint32_t>(5);
    uint32_t y_addr = get_common_arg_val<uint32_t>(6);
    uint32_t y_elem_off = get_common_arg_val<uint32_t>(7);
    uint32_t c_dim = get_common_arg_val<uint32_t>(8);
    uint32_t hw = get_common_arg_val<uint32_t>(9);
    uint32_t groups = get_common_arg_val<uint32_t>(10);
    uint32_t eps_bits = get_common_arg_val<uint32_t>(11);
    uint32_t do_silu = get_common_arg_val<uint32_t>(12);
    uint32_t norm_kind = get_common_arg_val<uint32_t>(13);

    constexpr auto x_args = TensorAccessorArgs<0>();
    const auto x_acc = TensorAccessor(x_args, x_addr, 2048u);
    constexpr auto w_args = TensorAccessorArgs<x_args.next_compile_time_args_offset()>();
    const auto w_acc = TensorAccessor(w_args, w_addr, 2048u);
    constexpr auto b_args = TensorAccessorArgs<w_args.next_compile_time_args_offset()>();
    const auto b_acc = TensorAccessor(b_args, b_addr, 2048u);
    constexpr auto y_args = TensorAccessorArgs<b_args.next_compile_time_args_offset()>();
    const auto y_acc = TensorAccessor(y_args, y_addr, 2048u);

    constexpr tt::CBIndex cb_pg = tt::CBIndex::c_0;
    constexpr tt::CBIndex cb_stg = tt::CBIndex::c_1;

    if (c_dim == 0u || hw == 0u) {
        return;
    }

    BhPageCache pc_x{get_write_ptr(cb_pg), 0xFFFFFFFFu};
    BhPageCache pc_w{get_write_ptr(cb_pg) + 2048u, 0xFFFFFFFFu};
    BhPageCache pc_b{get_write_ptr(cb_pg) + 4096u, 0xFFFFFFFFu};
    uint32_t stage_l1 = get_write_ptr(cb_stg);
    float eps = bh_u32_as_f32(eps_bits);
    uint32_t buf[64];
    uint32_t out_buf[64];

    if (norm_kind == 0u) {
        if (groups == 0u) return;
        uint32_t base_g = groups / n_cores;
        uint32_t rem_g = groups % n_cores;
        uint32_t g0 = core_id * base_g + ((core_id < rem_g) ? core_id : rem_g);
        uint32_t gn = base_g + ((core_id < rem_g) ? 1u : 0u);
        uint32_t cpg = c_dim / groups;
        uint32_t tot = cpg * hw;
        if (tot == 0u) return;
        float inv_n = 1.0f / static_cast<float>(tot);

        for (uint32_t gi = 0u; gi < gn; ++gi) {
            uint32_t g = g0 + gi;
            uint32_t c0 = g * cpg;
            float sum = 0.0f;
            float sq = 0.0f;
            for (uint32_t lc = 0u; lc < cpg; ++lc) {
                uint32_t ch_base = x_elem_off + (c0 + lc) * hw;
                for (uint32_t p = 0u; p < hw; p += 64u) {
                    uint32_t take = (p + 64u <= hw) ? 64u : (hw - p);
                    bh_read_f32_cached(x_acc, ch_base + p, take, buf, pc_x);
                    for (uint32_t j = 0u; j < take; ++j) {
                        float v = bh_u32_as_f32(buf[j]);
                        sum += v;
                        sq += v * v;
                    }
                }
            }
            float mean = sum * inv_n;
            float var = sq * inv_n - mean * mean;
            if (var < 0.0f) var = 0.0f;
            float inv = bh_fast_rsqrt(var + eps);

            for (uint32_t lc = 0u; lc < cpg; ++lc) {
                uint32_t ch = c0 + lc;
                float gw = bh_read_f32_elem(w_acc, w_elem_off + ch, pc_w);
                float gb = bh_read_f32_elem(b_acc, b_elem_off + ch, pc_b);
                float sc = inv * gw;
                float bi = gb - mean * sc;
                uint32_t x_base = x_elem_off + ch * hw;
                uint32_t y_base = y_elem_off + ch * hw;
                for (uint32_t p = 0u; p < hw; p += 64u) {
                    uint32_t take = (p + 64u <= hw) ? 64u : (hw - p);
                    bh_read_f32_cached(x_acc, x_base + p, take, buf, pc_x);
                    for (uint32_t j = 0u; j < take; ++j) {
                        float v = bh_u32_as_f32(buf[j]) * sc + bi;
                        if (do_silu != 0u) v = bh_fast_silu(v);
                        out_buf[j] = bh_f32_as_u32(v);
                    }
                    bh_write_f32_span(y_acc, y_base + p, take, out_buf, stage_l1);
                }
            }
        }
    } else {
        uint32_t n_blocks = (hw + 15u) >> 4;
        uint32_t base_b = n_blocks / n_cores;
        uint32_t rem_b = n_blocks % n_cores;
        uint32_t b0 = core_id * base_b + ((core_id < rem_b) ? core_id : rem_b);
        uint32_t bn = base_b + ((core_id < rem_b) ? 1u : 0u);
        float sqrt_c = bh_fast_sqrt(static_cast<float>(c_dim));
        float sq_arr[16];
        float inv_arr[16];

        for (uint32_t bi = 0u; bi < bn; ++bi) {
            uint32_t p0 = (b0 + bi) << 4;
            uint32_t take = (p0 + 16u <= hw) ? 16u : (hw - p0);
            for (uint32_t j = 0u; j < take; ++j) sq_arr[j] = 0.0f;
            for (uint32_t ch = 0u; ch < c_dim; ++ch) {
                bh_read_f32_cached(x_acc, x_elem_off + ch * hw + p0, take, buf, pc_x);
                for (uint32_t j = 0u; j < take; ++j) {
                    float v = bh_u32_as_f32(buf[j]);
                    sq_arr[j] += v * v;
                }
            }
            for (uint32_t j = 0u; j < take; ++j) {
                float r = bh_fast_sqrt(sq_arr[j]);
                if (r < 1e-12f) r = 1e-12f;
                inv_arr[j] = sqrt_c / r;
            }
            for (uint32_t ch = 0u; ch < c_dim; ++ch) {
                float g = bh_read_f32_elem(w_acc, w_elem_off + ch, pc_w);
                bh_read_f32_cached(x_acc, x_elem_off + ch * hw + p0, take, buf, pc_x);
                for (uint32_t j = 0u; j < take; ++j) {
                    float v = bh_u32_as_f32(buf[j]) * inv_arr[j] * g;
                    if (do_silu != 0u) v = bh_fast_silu(v);
                    out_buf[j] = bh_f32_as_u32(v);
                }
                bh_write_f32_span(y_acc, y_elem_off + ch * hw + p0, take, out_buf, stage_l1);
            }
        }
    }
}
