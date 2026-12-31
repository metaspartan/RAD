#include <cstdint>
#include "api/dataflow/dataflow_api.h"
#include "bh_dit_common.hpp"

void kernel_main() {
    uint32_t core_id = get_arg_val<uint32_t>(0);
    uint32_t n_cores = get_arg_val<uint32_t>(1);

    uint32_t sp_op = get_common_arg_val<uint32_t>(0);
    uint32_t p0_addr = get_common_arg_val<uint32_t>(1);
    uint32_t p0_off = get_common_arg_val<uint32_t>(2);
    uint32_t p1_addr = get_common_arg_val<uint32_t>(3);
    uint32_t p1_off = get_common_arg_val<uint32_t>(4);
    uint32_t p2_addr = get_common_arg_val<uint32_t>(5);
    uint32_t p2_off = get_common_arg_val<uint32_t>(6);
    uint32_t p3_addr = get_common_arg_val<uint32_t>(7);
    uint32_t p3_off = get_common_arg_val<uint32_t>(8);
    uint32_t dst_addr = get_common_arg_val<uint32_t>(9);
    uint32_t dst_off = get_common_arg_val<uint32_t>(10);
    uint32_t a0 = get_common_arg_val<uint32_t>(11);
    uint32_t a1 = get_common_arg_val<uint32_t>(12);
    uint32_t a2 = get_common_arg_val<uint32_t>(13);
    uint32_t a3 = get_common_arg_val<uint32_t>(14);
    uint32_t a4 = get_common_arg_val<uint32_t>(15);
    uint32_t a5 = get_common_arg_val<uint32_t>(16);

    constexpr auto acc0_args = TensorAccessorArgs<0>();
    const auto acc0 = TensorAccessor(acc0_args, p0_addr, 2048u);
    constexpr auto acc1_args = TensorAccessorArgs<acc0_args.next_compile_time_args_offset()>();
    const auto acc1 = TensorAccessor(acc1_args, p1_addr, 2048u);
    constexpr auto acc2_args = TensorAccessorArgs<acc1_args.next_compile_time_args_offset()>();
    const auto acc2 = TensorAccessor(acc2_args, p2_addr, 2048u);
    constexpr auto acc3_args = TensorAccessorArgs<acc2_args.next_compile_time_args_offset()>();
    const auto acc3 = TensorAccessor(acc3_args, p3_addr, 2048u);
    constexpr auto dst_args = TensorAccessorArgs<acc3_args.next_compile_time_args_offset()>();
    const auto dst_acc = TensorAccessor(dst_args, dst_addr, 2048u);

    constexpr tt::CBIndex cb_pg = tt::CBIndex::c_0;
    constexpr tt::CBIndex cb_stg = tt::CBIndex::c_1;

    BhPageCache pc0{get_write_ptr(cb_pg), 0xFFFFFFFFu};
    BhPageCache pc1{get_write_ptr(cb_pg) + 2048u, 0xFFFFFFFFu};
    BhPageCache pc2{get_write_ptr(cb_pg) + 4096u, 0xFFFFFFFFu};
    BhPageCache pc3{get_write_ptr(cb_pg) + 6144u, 0xFFFFFFFFu};
    uint32_t stage_l1 = get_write_ptr(cb_stg);

    uint32_t b0[64];
    uint32_t b1[64];
    uint32_t b2[64];
    uint32_t b3[64];
    uint32_t ob[64];

    if (sp_op == 0u) {
        uint32_t c_dim = a0, h = a1, w = a2;
        uint32_t oh = h << 1, ow = w << 1;
        uint32_t total_rows = c_dim * oh;
        uint32_t base = total_rows / n_cores, rem = total_rows % n_cores;
        uint32_t r0 = core_id * base + ((core_id < rem) ? core_id : rem);
        uint32_t rn = base + ((core_id < rem) ? 1u : 0u);
        for (uint32_t ri = 0u; ri < rn; ++ri) {
            uint32_t gr = r0 + ri;
            uint32_t ch = gr / oh;
            uint32_t oy = gr - ch * oh;
            uint32_t iy = oy >> 1;
            uint32_t src_row = p0_off + (ch * h + iy) * w;
            uint32_t dst_row = dst_off + (ch * oh + oy) * ow;
            for (uint32_t ox = 0u; ox < ow; ox += 64u) {
                uint32_t take = (ox + 64u <= ow) ? 64u : (ow - ox);
                uint32_t ix0 = ox >> 1;
                uint32_t in_cnt = ((ox + take - 1u) >> 1) - ix0 + 1u;
                bh_read_f32_cached(acc0, src_row + ix0, in_cnt, b0, pc0);
                for (uint32_t j = 0u; j < take; ++j) {
                    ob[j] = b0[((ox + j) >> 1) - ix0];
                }
                bh_write_f32_span(dst_acc, dst_row + ox, take, ob, stage_l1);
            }
        }
    } else if (sp_op == 1u) {
        uint32_t c_in = a0, c_out = a1, h = a2, w = a3;
        int32_t factor_t = static_cast<int32_t>(a4);
        uint32_t ft = static_cast<uint32_t>(factor_t < 0 ? -factor_t : factor_t);
        uint32_t dt = (factor_t < 0) ? 0u : (ft - 1u);
        uint32_t repeats = (c_out * ft * 4u) / c_in;
        uint32_t oh = h << 1, ow = w << 1;
        uint32_t total_rows = c_out * oh;
        uint32_t base = total_rows / n_cores, rem = total_rows % n_cores;
        uint32_t r0 = core_id * base + ((core_id < rem) ? core_id : rem);
        uint32_t rn = base + ((core_id < rem) ? 1u : 0u);
        for (uint32_t ri = 0u; ri < rn; ++ri) {
            uint32_t gr = r0 + ri;
            uint32_t oc = gr / oh;
            uint32_t oy = gr - oc * oh;
            uint32_t iy = oy >> 1;
            uint32_t dy = oy & 1u;
            uint32_t k_even = ((oc * ft + dt) * 2u + dy) * 2u;
            uint32_t ic_even = k_even / repeats;
            uint32_t ic_odd = (k_even + 1u) / repeats;
            uint32_t dst_row = dst_off + (oc * oh + oy) * ow;
            for (uint32_t ox = 0u; ox < ow; ox += 64u) {
                uint32_t take = (ox + 64u <= ow) ? 64u : (ow - ox);
                bh_read_f32_cached(dst_acc, dst_row + ox, take, b1, pc1);
                for (uint32_t j = 0u; j < take; ++j) {
                    uint32_t gx = ox + j;
                    uint32_t ic = ((gx & 1u) == 0u) ? ic_even : ic_odd;
                    float xv = bh_read_f32_elem(acc0, p0_off + (ic * h + iy) * w + (gx >> 1), pc0);
                    ob[j] = bh_f32_as_u32(bh_u32_as_f32(b1[j]) + xv);
                }
                bh_write_f32_span(dst_acc, dst_row + ox, take, ob, stage_l1);
            }
        }
    } else if (sp_op == 2u) {
        uint32_t c_lat = a0, lh = a1, lw = a2;
        float eps = bh_u32_as_f32(a3);
        uint32_t oh = lh << 1, ow = lw << 1;
        uint32_t total_rows = c_lat * oh;
        uint32_t base = total_rows / n_cores, rem = total_rows % n_cores;
        uint32_t r0 = core_id * base + ((core_id < rem) ? core_id : rem);
        uint32_t rn = base + ((core_id < rem) ? 1u : 0u);
        for (uint32_t ri = 0u; ri < rn; ++ri) {
            uint32_t gr = r0 + ri;
            uint32_t c = gr / oh;
            uint32_t y = gr - c * oh;
            uint32_t dy = y & 1u;
            uint32_t ch_e = c * 4u + dy * 2u;
            uint32_t ch_o = ch_e + 1u;
            float m_e = bh_read_f32_elem(acc1, p1_off + ch_e, pc1);
            float s_e = bh_fast_sqrt(bh_read_f32_elem(acc2, p2_off + ch_e, pc2) + eps);
            float m_o = bh_read_f32_elem(acc1, p1_off + ch_o, pc1);
            float s_o = bh_fast_sqrt(bh_read_f32_elem(acc2, p2_off + ch_o, pc2) + eps);
            uint32_t dst_row = dst_off + (c * oh + y) * ow;
            for (uint32_t x = 0u; x < ow; x += 64u) {
                uint32_t take = (x + 64u <= ow) ? 64u : (ow - x);
                for (uint32_t j = 0u; j < take; ++j) {
                    uint32_t gx = x + j;
                    uint32_t tok = (y >> 1) * lw + (gx >> 1);
                    bool odd = (gx & 1u) != 0u;
                    uint32_t ch_pack = odd ? ch_o : ch_e;
                    float v = bh_read_f32_elem(acc0, p0_off + tok * (c_lat * 4u) + ch_pack, pc0);
                    v = v * (odd ? s_o : s_e) + (odd ? m_o : m_e);
                    ob[j] = bh_f32_as_u32(v);
                }
                bh_write_f32_span(dst_acc, dst_row + x, take, ob, stage_l1);
            }
        }
    } else if (sp_op == 3u) {
        uint32_t c_lat = a0, lh = a1, lw = a2;
        float eps = bh_u32_as_f32(a3);
        uint32_t oh = lh << 1, ow = lw << 1;
        uint32_t n_tok = lh * lw;
        uint32_t c4 = c_lat * 4u;
        uint32_t base = n_tok / n_cores, rem = n_tok % n_cores;
        uint32_t t0 = core_id * base + ((core_id < rem) ? core_id : rem);
        uint32_t tn = base + ((core_id < rem) ? 1u : 0u);
        for (uint32_t ti = 0u; ti < tn; ++ti) {
            uint32_t tok = t0 + ti;
            uint32_t ty = tok / lw;
            uint32_t tx = tok - ty * lw;
            uint32_t dst_row = dst_off + tok * c4;
            for (uint32_t ch_base = 0u; ch_base < c4; ch_base += 64u) {
                uint32_t take = (ch_base + 64u <= c4) ? 64u : (c4 - ch_base);
                for (uint32_t j = 0u; j < take; ++j) {
                    uint32_t ch_pack = ch_base + j;
                    uint32_t c = ch_pack >> 2;
                    uint32_t dy = (ch_pack >> 1) & 1u;
                    uint32_t dx = ch_pack & 1u;
                    float v = bh_read_f32_elem(acc0, p0_off + (c * oh + (ty << 1) + dy) * ow + (tx << 1) + dx, pc0);
                    float m = bh_read_f32_elem(acc1, p1_off + ch_pack, pc1);
                    float s = bh_fast_sqrt(bh_read_f32_elem(acc2, p2_off + ch_pack, pc2) + eps);
                    ob[j] = bh_f32_as_u32((v - m) / s);
                }
                bh_write_f32_span(dst_acc, dst_row + ch_base, take, ob, stage_l1);
            }
        }
    } else if (sp_op == 4u) {
        uint32_t rows = a0, f_dim = a1;
        uint32_t base = rows / n_cores, rem = rows % n_cores;
        uint32_t r0 = core_id * base + ((core_id < rem) ? core_id : rem);
        uint32_t rn = base + ((core_id < rem) ? 1u : 0u);
        for (uint32_t ri = 0u; ri < rn; ++ri) {
            uint32_t r = r0 + ri;
            uint32_t row_off = r * f_dim;
            for (uint32_t c = 0u; c < f_dim; c += 64u) {
                uint32_t take = (c + 64u <= f_dim) ? 64u : (f_dim - c);
                bh_read_f32_cached(acc0, p0_off + row_off + c, take, b0, pc0);
                bh_read_f32_cached(acc1, p1_off + c, take, b1, pc1);
                bh_read_f32_cached(acc2, p2_off + c, take, b2, pc2);
                for (uint32_t j = 0u; j < take; ++j) {
                    float v = bh_u32_as_f32(b0[j]);
                    float s = bh_fast_sin(v * bh_u32_as_f32(b1[j]));
                    ob[j] = bh_f32_as_u32(v + s * s * bh_u32_as_f32(b2[j]));
                }
                bh_write_f32_span(dst_acc, dst_off + row_off + c, take, ob, stage_l1);
            }
        }
    } else if (sp_op == 5u) {
        uint32_t cout = a0, t = a1, f = a2, t_up = a3, f_up = a4;
        uint32_t st = a5 & 0xFFFFu;
        uint32_t sf = a5 >> 16;
        uint32_t t_out = t * st, f_out = f * sf;
        uint32_t hw_up = t_up * f_up, hw_sc = t * f;
        uint32_t off_t = (st > 1u) ? (st >> 1) : 0u;
        uint32_t off_f = (sf > 1u) ? (sf >> 1) : 0u;
        uint32_t total_rows = cout * t_out;
        uint32_t base = total_rows / n_cores, rem = total_rows % n_cores;
        uint32_t r0 = core_id * base + ((core_id < rem) ? core_id : rem);
        uint32_t rn = base + ((core_id < rem) ? 1u : 0u);
        for (uint32_t ri = 0u; ri < rn; ++ri) {
            uint32_t gr = r0 + ri;
            uint32_t co = gr / t_out;
            uint32_t yo = gr - co * t_out;
            uint32_t yt_full = yo + off_t;
            uint32_t ti = yt_full / st;
            uint32_t slot_t = yt_full - ti * st;
            float bv = bh_read_f32_elem(acc2, p2_off + co, pc2);
            uint32_t dst_row = dst_off + (co * t_out + yo) * f_out;
            for (uint32_t xo = 0u; xo < f_out; xo += 64u) {
                uint32_t take = (xo + 64u <= f_out) ? 64u : (f_out - xo);
                for (uint32_t j = 0u; j < take; ++j) {
                    uint32_t gx = xo + j;
                    uint32_t xf_full = gx + off_f;
                    uint32_t fi = xf_full / sf;
                    uint32_t slot_f = xf_full - fi * sf;
                    uint32_t ch_src = (co * st + slot_t) * sf + slot_f;
                    float v_up = bh_read_f32_elem(acc0, p0_off + ch_src * hw_up + ti * f_up + fi, pc0);
                    float v_sc = bh_read_f32_elem(acc1, p1_off + co * hw_sc + (yo / st) * f + (gx / sf), pc1);
                    ob[j] = bh_f32_as_u32(v_up + v_sc + bv);
                }
                bh_write_f32_span(dst_acc, dst_row + xo, take, ob, stage_l1);
            }
        }
    } else if (sp_op == 6u) {
        uint32_t seq = a0, n_heads = a1, n_kv = a2, dh = a3;
        uint32_t rep = n_heads / n_kv;
        uint32_t q_dim = n_heads * dh, kv_dim = n_kv * dh;
        uint32_t base = seq / n_cores, rem = seq % n_cores;
        uint32_t s0 = core_id * base + ((core_id < rem) ? core_id : rem);
        uint32_t sn = base + ((core_id < rem) ? 1u : 0u);
        for (uint32_t si = 0u; si < sn; ++si) {
            uint32_t t = s0 + si;
            for (uint32_t h = 0u; h < n_heads; ++h) {
                uint32_t kh = h / rep;
                uint32_t s_off = p0_off + t * kv_dim + kh * dh;
                uint32_t d_off = dst_off + t * q_dim + h * dh;
                for (uint32_t d = 0u; d < dh; d += 64u) {
                    uint32_t take = (d + 64u <= dh) ? 64u : (dh - d);
                    bh_read_f32_cached(acc0, s_off + d, take, ob, pc0);
                    bh_write_f32_span(dst_acc, d_off + d, take, ob, stage_l1);
                }
            }
        }
    } else if (sp_op == 7u) {
        uint32_t seq = a0, dim = a1;
        uint32_t base = seq / n_cores, rem = seq % n_cores;
        uint32_t r0 = core_id * base + ((core_id < rem) ? core_id : rem);
        uint32_t rn = base + ((core_id < rem) ? 1u : 0u);
        for (uint32_t ri = 0u; ri < rn; ++ri) {
            uint32_t r = r0 + ri;
            uint32_t src_row = p0_off + (seq - 1u - r) * dim;
            uint32_t dst_row = dst_off + r * dim;
            for (uint32_t c = 0u; c < dim; c += 64u) {
                uint32_t take = (c + 64u <= dim) ? 64u : (dim - c);
                bh_read_f32_cached(acc0, src_row + c, take, ob, pc0);
                bh_write_f32_span(dst_acc, dst_row + c, take, ob, stage_l1);
            }
        }
    } else if (sp_op == 8u) {
        uint32_t t_frames = a0, c_2d = a1, f_dim = a2;
        uint32_t total_rows = c_2d * t_frames;
        uint32_t base = total_rows / n_cores, rem = total_rows % n_cores;
        uint32_t r0 = core_id * base + ((core_id < rem) ? core_id : rem);
        uint32_t rn = base + ((core_id < rem) ? 1u : 0u);
        for (uint32_t ri = 0u; ri < rn; ++ri) {
            uint32_t gr = r0 + ri;
            uint32_t ch = gr / t_frames;
            uint32_t ti = gr - ch * t_frames;
            uint32_t s_off = (ti * c_2d + ch) * f_dim;
            uint32_t d_off = dst_off + (ch * t_frames + ti) * f_dim;
            for (uint32_t fi = 0u; fi < f_dim; fi += 64u) {
                uint32_t take = (fi + 64u <= f_dim) ? 64u : (f_dim - fi);
                bh_read_f32_cached(acc0, p0_off + s_off + fi, take, b0, pc0);
                bh_read_f32_cached(acc1, p1_off + s_off + fi, take, b1, pc1);
                for (uint32_t j = 0u; j < take; ++j) {
                    ob[j] = bh_f32_as_u32(bh_u32_as_f32(b0[j]) + bh_u32_as_f32(b1[j]));
                }
                bh_write_f32_span(dst_acc, d_off + fi, take, ob, stage_l1);
            }
        }
    } else if (sp_op == 9u) {
        uint32_t n_elems = a0;
        uint32_t n_pages = (n_elems + 511u) >> 9;
        uint32_t base = n_pages / n_cores, rem = n_pages % n_cores;
        uint32_t p0_i = core_id * base + ((core_id < rem) ? core_id : rem);
        uint32_t pn = base + ((core_id < rem) ? 1u : 0u);
        for (uint32_t pi = 0u; pi < pn; ++pi) {
            uint32_t base_e = (p0_i + pi) << 9;
            uint32_t end_e = base_e + 512u;
            if (end_e > n_elems) end_e = n_elems;
            for (uint32_t e0 = base_e; e0 < end_e; e0 += 64u) {
                uint32_t take = (e0 + 64u <= end_e) ? 64u : (end_e - e0);
                bh_read_f32_cached(acc0, p0_off + e0, take, ob, pc0);
                bh_write_f32_span(dst_acc, dst_off + e0, take, ob, stage_l1);
            }
        }
    } else if (sp_op == 10u) {
        uint32_t dim = a0, seq_len = a1, has_b = a2, use_tanh = a3;
        uint32_t base = seq_len / n_cores, rem = seq_len % n_cores;
        uint32_t r0 = core_id * base + ((core_id < rem) ? core_id : rem);
        uint32_t rn = base + ((core_id < rem) ? 1u : 0u);
        for (uint32_t ri = 0u; ri < rn; ++ri) {
            uint32_t r = r0 + ri;
            uint32_t roff = r * dim;
            for (uint32_t c = 0u; c < dim; c += 64u) {
                uint32_t take = (c + 64u <= dim) ? 64u : (dim - c);
                bh_read_f32_cached(dst_acc, dst_off + roff + c, take, b0, pc0);
                bh_read_f32_cached(acc0, p0_off + roff + c, take, b1, pc1);
                if (has_b != 0u) bh_read_f32_cached(acc1, p1_off + roff + c, take, b2, pc2);
                bh_read_f32_cached(acc2, p2_off + c, take, b3, pc3);
                for (uint32_t j = 0u; j < take; ++j) {
                    float xv = bh_u32_as_f32(b0[j]);
                    float av = bh_u32_as_f32(b1[j]);
                    float bv = (has_b != 0u) ? bh_u32_as_f32(b2[j]) : 0.0f;
                    float gv = bh_u32_as_f32(b3[j]);
                    if (use_tanh != 0u) gv = bh_fast_tanh(gv);
                    ob[j] = bh_f32_as_u32(xv + gv * (av + bv));
                }
                bh_write_f32_span(dst_acc, dst_off + roff + c, take, ob, stage_l1);
            }
        }
    } else if (sp_op == 11u) {
        uint32_t n_elems = a0;
        float dt = bh_u32_as_f32(a1);
        uint32_t n_pages = (n_elems + 511u) >> 9;
        uint32_t base = n_pages / n_cores, rem = n_pages % n_cores;
        uint32_t p0_i = core_id * base + ((core_id < rem) ? core_id : rem);
        uint32_t pn = base + ((core_id < rem) ? 1u : 0u);
        for (uint32_t pi = 0u; pi < pn; ++pi) {
            uint32_t base_e = (p0_i + pi) << 9;
            uint32_t end_e = base_e + 512u;
            if (end_e > n_elems) end_e = n_elems;
            for (uint32_t e0 = base_e; e0 < end_e; e0 += 64u) {
                uint32_t take = (e0 + 64u <= end_e) ? 64u : (end_e - e0);
                bh_read_f32_cached(dst_acc, dst_off + e0, take, b0, pc0);
                bh_read_f32_cached(acc0, p0_off + e0, take, b1, pc1);
                for (uint32_t j = 0u; j < take; ++j) {
                    ob[j] = bh_f32_as_u32(bh_u32_as_f32(b0[j]) + dt * bh_u32_as_f32(b1[j]));
                }
                bh_write_f32_span(dst_acc, dst_off + e0, take, ob, stage_l1);
            }
        }
    } else if (sp_op == 12u) {
        uint32_t n_elems = a0;
        uint32_t n_pages = (n_elems + 511u) >> 9;
        uint32_t base = n_pages / n_cores, rem = n_pages % n_cores;
        uint32_t p0_i = core_id * base + ((core_id < rem) ? core_id : rem);
        uint32_t pn = base + ((core_id < rem) ? 1u : 0u);
        for (uint32_t pi = 0u; pi < pn; ++pi) {
            uint32_t base_e = (p0_i + pi) << 9;
            uint32_t end_e = base_e + 512u;
            if (end_e > n_elems) end_e = n_elems;
            for (uint32_t e0 = base_e; e0 < end_e; e0 += 64u) {
                uint32_t take = (e0 + 64u <= end_e) ? 64u : (end_e - e0);
                bh_read_f32_cached(acc0, p0_off + e0, take, b0, pc0);
                bh_read_f32_cached(acc1, p1_off + e0, take, b1, pc1);
                for (uint32_t j = 0u; j < take; ++j) {
                    ob[j] = bh_f32_as_u32(bh_u32_as_f32(b0[j]) + bh_u32_as_f32(b1[j]));
                }
                bh_write_f32_span(dst_acc, dst_off + e0, take, ob, stage_l1);
            }
        }
    } else if (sp_op == 13u) {
        uint32_t n = a0, b = a1;
        uint32_t base = b / n_cores, rem = b % n_cores;
        uint32_t r0 = core_id * base + ((core_id < rem) ? core_id : rem);
        uint32_t rn = base + ((core_id < rem) ? 1u : 0u);
        for (uint32_t ri = 0u; ri < rn; ++ri) {
            uint32_t r = r0 + ri;
            uint32_t roff = r * n;
            for (uint32_t c = 0u; c < n; c += 64u) {
                uint32_t take = (c + 64u <= n) ? 64u : (n - c);
                bh_read_f32_cached(dst_acc, dst_off + roff + c, take, b0, pc0);
                bh_read_f32_cached(acc0, p0_off + c, take, b1, pc1);
                for (uint32_t j = 0u; j < take; ++j) {
                    ob[j] = bh_f32_as_u32(bh_u32_as_f32(b0[j]) + bh_u32_as_f32(b1[j]));
                }
                bh_write_f32_span(dst_acc, dst_off + roff + c, take, ob, stage_l1);
            }
        }
    } else if (sp_op == 14u) {
        uint32_t n_elems = a0, sub_op = a1;
        uint32_t n_pages = (n_elems + 511u) >> 9;
        uint32_t base = n_pages / n_cores, rem = n_pages % n_cores;
        uint32_t p0_i = core_id * base + ((core_id < rem) ? core_id : rem);
        uint32_t pn = base + ((core_id < rem) ? 1u : 0u);
        for (uint32_t pi = 0u; pi < pn; ++pi) {
            uint32_t base_e = (p0_i + pi) << 9;
            uint32_t end_e = base_e + 512u;
            if (end_e > n_elems) end_e = n_elems;
            for (uint32_t e0 = base_e; e0 < end_e; e0 += 64u) {
                uint32_t take = (e0 + 64u <= end_e) ? 64u : (end_e - e0);
                bh_read_f32_cached(acc0, p0_off + e0, take, b0, pc0);
                if (sub_op == 0u) bh_read_f32_cached(acc1, p1_off + e0, take, b1, pc1);
                for (uint32_t j = 0u; j < take; ++j) {
                    float av = bh_u32_as_f32(b0[j]);
                    float r;
                    if (sub_op == 0u) {
                        r = av * (1.0f + bh_u32_as_f32(b1[j]));
                    } else if (sub_op == 1u) {
                        r = bh_fast_gelu(av);
                    } else {
                        r = bh_fast_tanh(av);
                    }
                    ob[j] = bh_f32_as_u32(r);
                }
                bh_write_f32_span(dst_acc, dst_off + e0, take, ob, stage_l1);
            }
        }
    }
    (void)acc3;
    (void)p3_off;
}
