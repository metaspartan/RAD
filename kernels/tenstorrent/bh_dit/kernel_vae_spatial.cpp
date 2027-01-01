#include <cstdint>
#include "api/dataflow/dataflow_api.h"
#include "bh_dit_common.hpp"

static inline float bh_sp_sigmoid(float x) {
    return 1.0f / (1.0f + bh_fast_exp(-x));
}

static inline float bh_sp_cos(float x) {
    return bh_fast_sin(x + 1.5707963267948966f);
}

static inline float bh_sp_f16_to_f32(uint16_t h) {
    uint32_t sign = (static_cast<uint32_t>(h & 0x8000u)) << 16;
    uint32_t exp = (h >> 10) & 0x1Fu;
    uint32_t mant = h & 0x03FFu;
    uint32_t bits;
    if (exp == 0u) {
        if (mant == 0u) {
            bits = sign;
        } else {
            exp = 1u;
            while ((mant & 0x0400u) == 0u) {
                mant <<= 1;
                --exp;
            }
            mant &= 0x03FFu;
            bits = sign | ((exp + 112u) << 23) | (mant << 13);
        }
    } else if (exp == 31u) {
        bits = sign | 0x7F800000u | (mant << 13);
    } else {
        bits = sign | ((exp + 112u) << 23) | (mant << 13);
    }
    return bh_u32_as_f32(bits);
}

static inline uint16_t bh_sp_f32_to_f16(float x) {
    uint32_t bits = bh_f32_as_u32(x);
    uint16_t sign = static_cast<uint16_t>((bits >> 16) & 0x8000u);
    int32_t exp = static_cast<int32_t>((bits >> 23) & 0xFFu) - 127;
    uint32_t frac = bits & 0x007FFFFFu;
    if (exp > 15) return static_cast<uint16_t>(sign | 0x7C00u);
    if (exp < -24) return sign;
    if (exp < -14) {
        uint32_t shift = static_cast<uint32_t>(-14 - exp);
        return static_cast<uint16_t>(sign | static_cast<uint16_t>((frac | 0x00800000u) >> (shift + 13u)));
    }
    return static_cast<uint16_t>(sign | static_cast<uint16_t>(((exp + 15) << 10) + ((frac + 0x1000u) >> 13)));
}

template <typename Acc>
static inline uint32_t bh_sp_read_u32_elem(
    const Acc& acc,
    uint32_t elem_idx,
    BhPageCache& pc) {
    uint32_t page = elem_idx >> 9;
    uint32_t off = elem_idx & 511u;
    if (page != pc.cached_page) {
        noc_async_read_page(page, acc, pc.l1_addr);
        noc_async_read_barrier();
        pc.cached_page = page;
    }
    const uint32_t* page_ptr = reinterpret_cast<const uint32_t*>(pc.l1_addr);
    return page_ptr[off];
}

template <typename Acc>
static inline void bh_sp_read_u8_cached(
    const Acc& acc,
    uint64_t byte_start,
    uint32_t count,
    uint8_t* dst,
    BhPageCache& pc) {
    uint64_t cur = byte_start;
    uint32_t rem = count;
    uint32_t out_i = 0u;
    const uint8_t* page_ptr = reinterpret_cast<const uint8_t*>(pc.l1_addr);
    while (rem > 0u) {
        uint32_t page = static_cast<uint32_t>(cur >> 11);
        uint32_t off = static_cast<uint32_t>(cur & 2047u);
        uint32_t take = 2048u - off;
        if (take > rem) take = rem;
        if (page != pc.cached_page) {
            noc_async_read_page(page, acc, pc.l1_addr);
            noc_async_read_barrier();
            pc.cached_page = page;
        }
        for (uint32_t i = 0u; i < take; ++i) {
            dst[out_i + i] = page_ptr[off + i];
        }
        cur += take;
        out_i += take;
        rem -= take;
    }
}

template <typename Acc>
static inline void bh_sp_read_f16_cached(
    const Acc& acc,
    uint64_t half_start,
    uint32_t count,
    float* dst,
    BhPageCache& pc) {
    uint64_t cur = half_start;
    uint32_t rem = count;
    uint32_t out_i = 0u;
    const uint16_t* page_ptr = reinterpret_cast<const uint16_t*>(pc.l1_addr);
    while (rem > 0u) {
        uint32_t page = static_cast<uint32_t>(cur >> 10);
        uint32_t off = static_cast<uint32_t>(cur & 1023u);
        uint32_t take = 1024u - off;
        if (take > rem) take = rem;
        if (page != pc.cached_page) {
            noc_async_read_page(page, acc, pc.l1_addr);
            noc_async_read_barrier();
            pc.cached_page = page;
        }
        for (uint32_t i = 0u; i < take; ++i) {
            dst[out_i + i] = bh_sp_f16_to_f32(page_ptr[off + i]);
        }
        cur += take;
        out_i += take;
        rem -= take;
    }
}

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
    float* sc_a = reinterpret_cast<float*>(stage_l1 + 2048u);
    float* sc_b = reinterpret_cast<float*>(stage_l1 + 3072u);
    float* sc_c = reinterpret_cast<float*>(stage_l1 + 4096u);
    uint32_t* sc_u = reinterpret_cast<uint32_t*>(stage_l1 + 5120u);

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
    } else if (sp_op == 15u) {
        uint32_t mode = a1;
        if (mode == 2u) {
            uint32_t n_head = a0, dh = a2, b_cnt = a3;
            uint32_t total_h = b_cnt * n_head;
            uint32_t base = total_h / n_cores, rem = total_h % n_cores;
            uint32_t h0 = core_id * base + ((core_id < rem) ? core_id : rem);
            uint32_t hn = base + ((core_id < rem) ? 1u : 0u);
            for (uint32_t hi = 0u; hi < hn; ++hi) {
                uint32_t gh = h0 + hi;
                float g = bh_sp_sigmoid(bh_read_f32_elem(acc1, p1_off + gh, pc1));
                uint32_t row_off = gh * dh;
                for (uint32_t d = 0u; d < dh; d += 64u) {
                    uint32_t take = (d + 64u <= dh) ? 64u : (dh - d);
                    bh_read_f32_cached(dst_acc, dst_off + row_off + d, take, b0, pc0);
                    for (uint32_t j = 0u; j < take; ++j) {
                        ob[j] = bh_f32_as_u32(bh_u32_as_f32(b0[j]) * g);
                    }
                    bh_write_f32_span(dst_acc, dst_off + row_off + d, take, ob, stage_l1);
                }
            }
        } else {
            uint32_t n_elems = a0;
            float beta = bh_u32_as_f32(a2);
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
                        float v0 = bh_u32_as_f32(b0[j]);
                        float v1 = bh_u32_as_f32(b1[j]);
                        float r = (mode == 0u) ? (v0 * bh_sp_sigmoid(v1)) : ((v0 * bh_sp_sigmoid(beta * v0)) * v1);
                        ob[j] = bh_f32_as_u32(r);
                    }
                    bh_write_f32_span(dst_acc, dst_off + e0, take, ob, stage_l1);
                }
            }
        }
    } else if (sp_op == 16u) {
        uint32_t n_tokens = a0, dim = a1, per_tok = a3, flags = a4;
        float eps = bh_u32_as_f32(a2);
        uint32_t base = n_tokens / n_cores, rem = n_tokens % n_cores;
        uint32_t r0 = core_id * base + ((core_id < rem) ? core_id : rem);
        uint32_t rn = base + ((core_id < rem) ? 1u : 0u);
        uint32_t do_ln = flags & 1u;
        uint32_t has_gamma = (flags >> 1) & 1u;
        uint32_t has_mod = (flags >> 3) & 1u;
        for (uint32_t ri = 0u; ri < rn; ++ri) {
            uint32_t row = r0 + ri;
            uint32_t roff = row * dim;
            uint32_t moff = (per_tok == 2u) ? (row * 6u * dim) : ((per_tok != 0u) ? (row * dim) : 0u);
            if (do_ln == 0u) {
                for (uint32_t c = 0u; c < dim; c += 64u) {
                    uint32_t take = (c + 64u <= dim) ? 64u : (dim - c);
                    bh_read_f32_cached(dst_acc, dst_off + roff + c, take, b0, pc0);
                    bh_read_f32_cached(acc0, p0_off + moff + c, take, b1, pc1);
                    bh_read_f32_cached(acc1, p1_off + moff + c, take, b2, pc2);
                    for (uint32_t j = 0u; j < take; ++j) {
                        float v = bh_u32_as_f32(b0[j]);
                        float sh = bh_u32_as_f32(b1[j]);
                        float sc = bh_u32_as_f32(b2[j]);
                        ob[j] = bh_f32_as_u32(v * (1.0f + sc) + sh);
                    }
                    bh_write_f32_span(dst_acc, dst_off + roff + c, take, ob, stage_l1);
                }
            } else {
                float sum = 0.0f;
                for (uint32_t c = 0u; c < dim; c += 64u) {
                    uint32_t take = (c + 64u <= dim) ? 64u : (dim - c);
                    bh_read_f32_cached(acc0, p0_off + roff + c, take, b0, pc0);
                    for (uint32_t j = 0u; j < take; ++j) sum += bh_u32_as_f32(b0[j]);
                }
                float mean = sum / static_cast<float>(dim);
                float sq = 0.0f;
                for (uint32_t c = 0u; c < dim; c += 64u) {
                    uint32_t take = (c + 64u <= dim) ? 64u : (dim - c);
                    bh_read_f32_cached(acc0, p0_off + roff + c, take, b0, pc0);
                    for (uint32_t j = 0u; j < take; ++j) {
                        float d = bh_u32_as_f32(b0[j]) - mean;
                        sq += d * d;
                    }
                }
                float inv = bh_fast_rsqrt(sq / static_cast<float>(dim) + eps);
                for (uint32_t c = 0u; c < dim; c += 64u) {
                    uint32_t take = (c + 64u <= dim) ? 64u : (dim - c);
                    bh_read_f32_cached(acc0, p0_off + roff + c, take, b0, pc0);
                    if (has_gamma) bh_read_f32_cached(acc1, p1_off + c, take, b1, pc1);
                    if (has_mod) {
                        bh_read_f32_cached(acc2, p2_off + moff + c, take, b2, pc2);
                        bh_read_f32_cached(acc3, p3_off + moff + c, take, b3, pc3);
                    }
                    for (uint32_t j = 0u; j < take; ++j) {
                        float v = (bh_u32_as_f32(b0[j]) - mean) * inv;
                        if (has_gamma) v *= bh_u32_as_f32(b1[j]);
                        if (has_mod) v = v * (1.0f + bh_u32_as_f32(b3[j])) + bh_u32_as_f32(b2[j]);
                        ob[j] = bh_f32_as_u32(v);
                    }
                    bh_write_f32_span(dst_acc, dst_off + roff + c, take, ob, stage_l1);
                }
            }
        }
    } else if (sp_op == 17u) {
        uint32_t n_tokens = a0;
        uint32_t n_heads = a1 & 0xFFFFu;
        uint32_t dh = a1 >> 16;
        float eps = bh_u32_as_f32(a2);
        float log_base = bh_u32_as_f32(a3);
        uint32_t has_gamma = a4 & 1u;
        uint32_t has_coords = (a4 >> 1) & 1u;
        uint32_t norm_first = (a4 >> 2) & 1u;
        uint32_t per_head_g = (a4 >> 3) & 1u;
        uint32_t fdim = (dh >> 1) / 3u;
        float inv_fdim = (fdim > 0u) ? (1.0f / static_cast<float>(fdim)) : 0.0f;
        uint32_t base = n_tokens / n_cores, rem = n_tokens % n_cores;
        uint32_t t0 = core_id * base + ((core_id < rem) ? core_id : rem);
        uint32_t tn = base + ((core_id < rem) ? 1u : 0u);
        for (uint32_t ti = 0u; ti < tn; ++ti) {
            uint32_t tok = t0 + ti;
            float cx = 0.0f, cy = 0.0f, cz = 0.0f;
            if (has_coords && fdim > 0u) {
                cx = static_cast<float>(static_cast<int32_t>(bh_sp_read_u32_elem(acc1, p1_off + tok * 3u + 0u, pc1)));
                cy = static_cast<float>(static_cast<int32_t>(bh_sp_read_u32_elem(acc1, p1_off + tok * 3u + 1u, pc1)));
                cz = static_cast<float>(static_cast<int32_t>(bh_sp_read_u32_elem(acc1, p1_off + tok * 3u + 2u, pc1)));
            }
            for (uint32_t h = 0u; h < n_heads; ++h) {
                uint32_t h_off = (tok * n_heads + h) * dh;
                bh_read_f32_cached(dst_acc, dst_off + h_off, dh, sc_u, pc2);
                for (uint32_t d = 0u; d < dh; ++d) sc_a[d] = bh_u32_as_f32(sc_u[d]);
                auto do_rope = [&]() {
                    if (!has_coords || fdim == 0u) return;
                    for (uint32_t m = 0u; m < 3u * fdim; ++m) {
                        uint32_t axis = m / fdim;
                        uint32_t fi = m - axis * fdim;
                        float coord = (axis == 0u) ? cx : ((axis == 1u) ? cy : cz);
                        float ang = coord * bh_fast_exp(-static_cast<float>(fi) * inv_fdim * log_base);
                        float cv = bh_sp_cos(ang);
                        float sv = bh_fast_sin(ang);
                        float v0 = sc_a[2u * m], v1 = sc_a[2u * m + 1u];
                        sc_a[2u * m] = v0 * cv - v1 * sv;
                        sc_a[2u * m + 1u] = v0 * sv + v1 * cv;
                    }
                };
                if (!norm_first) do_rope();
                if (has_gamma) {
                    uint32_t goff = per_head_g ? (h * dh) : 0u;
                    bh_read_f32_cached(acc0, p0_off + goff, dh, sc_u, pc0);
                    float ss = 0.0f;
                    for (uint32_t d = 0u; d < dh; ++d) ss += sc_a[d] * sc_a[d];
                    float inv = bh_fast_rsqrt(ss / static_cast<float>(dh) + eps);
                    for (uint32_t d = 0u; d < dh; ++d) sc_a[d] = sc_a[d] * inv * bh_u32_as_f32(sc_u[d]);
                }
                if (norm_first) do_rope();
                for (uint32_t d = 0u; d < dh; ++d) sc_u[d] = bh_f32_as_u32(sc_a[d]);
                bh_write_f32_span(dst_acc, dst_off + h_off, dh, sc_u, stage_l1);
            }
        }
    } else if (sp_op == 18u) {
        uint32_t n_apply = a0, n_heads = a1, dh = a2, cs_stride = a3;
        uint32_t half_d = dh >> 1;
        uint32_t base = n_apply / n_cores, rem = n_apply % n_cores;
        uint32_t t0 = core_id * base + ((core_id < rem) ? core_id : rem);
        uint32_t tn = base + ((core_id < rem) ? 1u : 0u);
        for (uint32_t ti = 0u; ti < tn; ++ti) {
            uint32_t pt = t0 + ti;
            bh_read_f32_cached(acc0, p0_off + pt * cs_stride, half_d, reinterpret_cast<uint32_t*>(sc_b), pc0);
            bh_read_f32_cached(acc1, p1_off + pt * cs_stride, half_d, reinterpret_cast<uint32_t*>(sc_c), pc1);
            for (uint32_t h = 0u; h < n_heads; ++h) {
                uint32_t h_off = (pt * n_heads + h) * dh;
                bh_read_f32_cached(dst_acc, dst_off + h_off, dh, sc_u, pc2);
                for (uint32_t m = 0u; m < half_d; ++m) {
                    float cv = sc_b[m], sv = sc_c[m];
                    float v0 = bh_u32_as_f32(sc_u[m]);
                    float v1 = bh_u32_as_f32(sc_u[m + half_d]);
                    sc_u[m] = bh_f32_as_u32(v0 * cv - v1 * sv);
                    sc_u[m + half_d] = bh_f32_as_u32(v1 * cv + v0 * sv);
                }
                bh_write_f32_span(dst_acc, dst_off + h_off, dh, sc_u, stage_l1);
            }
        }
    } else if (sp_op == 19u) {
        uint32_t n_rows = a0, dim = a1, gate_stride = a2;
        uint32_t base = n_rows / n_cores, rem = n_rows % n_cores;
        uint32_t r0 = core_id * base + ((core_id < rem) ? core_id : rem);
        uint32_t rn = base + ((core_id < rem) ? 1u : 0u);
        for (uint32_t ri = 0u; ri < rn; ++ri) {
            uint32_t row = r0 + ri;
            uint32_t roff = row * dim;
            uint32_t goff = row * gate_stride;
            for (uint32_t c = 0u; c < dim; c += 64u) {
                uint32_t take = (c + 64u <= dim) ? 64u : (dim - c);
                bh_read_f32_cached(dst_acc, dst_off + roff + c, take, b0, pc0);
                bh_read_f32_cached(acc0, p0_off + roff + c, take, b1, pc1);
                bh_read_f32_cached(acc1, p1_off + goff + c, take, b2, pc2);
                for (uint32_t j = 0u; j < take; ++j) {
                    ob[j] = bh_f32_as_u32(bh_u32_as_f32(b0[j]) + bh_u32_as_f32(b2[j]) * bh_u32_as_f32(b1[j]));
                }
                bh_write_f32_span(dst_acc, dst_off + roff + c, take, ob, stage_l1);
            }
        }
    } else if (sp_op == 20u) {
        uint32_t c_dim = a0, spatial = a1, flags = a3;
        float eps = bh_u32_as_f32(a2);
        uint32_t has_gamma = flags & 1u;
        uint32_t has_beta = (flags >> 1) & 1u;
        uint32_t do_silu = (flags >> 2) & 1u;
        uint32_t n_blk = (spatial + 15u) >> 4;
        uint32_t base = n_blk / n_cores, rem = n_blk % n_cores;
        uint32_t bi0 = core_id * base + ((core_id < rem) ? core_id : rem);
        uint32_t bin = base + ((core_id < rem) ? 1u : 0u);
        float inv_c = 1.0f / static_cast<float>(c_dim);
        for (uint32_t bi = 0u; bi < bin; ++bi) {
            uint32_t pos0 = (bi0 + bi) << 4;
            uint32_t take = (pos0 + 16u <= spatial) ? 16u : (spatial - pos0);
            for (uint32_t j = 0u; j < take; ++j) { sc_a[j] = 0.0f; sc_b[j] = 0.0f; }
            for (uint32_t ci = 0u; ci < c_dim; ++ci) {
                bh_read_f32_cached(acc0, p0_off + ci * spatial + pos0, take, b0, pc0);
                for (uint32_t j = 0u; j < take; ++j) sc_a[j] += bh_u32_as_f32(b0[j]);
            }
            for (uint32_t j = 0u; j < take; ++j) sc_a[j] *= inv_c;
            for (uint32_t ci = 0u; ci < c_dim; ++ci) {
                bh_read_f32_cached(acc0, p0_off + ci * spatial + pos0, take, b0, pc0);
                for (uint32_t j = 0u; j < take; ++j) {
                    float d = bh_u32_as_f32(b0[j]) - sc_a[j];
                    sc_b[j] += d * d;
                }
            }
            for (uint32_t j = 0u; j < take; ++j) sc_b[j] = bh_fast_rsqrt(sc_b[j] * inv_c + eps);
            for (uint32_t ci = 0u; ci < c_dim; ++ci) {
                bh_read_f32_cached(acc0, p0_off + ci * spatial + pos0, take, b0, pc0);
                float gv = has_gamma ? bh_read_f32_elem(acc1, p1_off + ci, pc1) : 1.0f;
                float bv = has_beta ? bh_read_f32_elem(acc2, p2_off + ci, pc2) : 0.0f;
                for (uint32_t j = 0u; j < take; ++j) {
                    float v = (bh_u32_as_f32(b0[j]) - sc_a[j]) * sc_b[j];
                    if (has_gamma) v *= gv;
                    if (has_beta) v += bv;
                    if (do_silu) v = bh_fast_silu(v);
                    ob[j] = bh_f32_as_u32(v);
                }
                bh_write_f32_span(dst_acc, dst_off + ci * spatial + pos0, take, ob, stage_l1);
            }
        }
    } else if (sp_op == 21u) {
        uint32_t c_out = a0, d = a1, h = a2, w_sp = a3;
        uint32_t d2 = d << 1, h2 = h << 1, w2 = w_sp << 1;
        uint32_t in_sp = d * h * w_sp;
        uint32_t total_rows = c_out * d2 * h2;
        uint32_t base = total_rows / n_cores, rem = total_rows % n_cores;
        uint32_t r0 = core_id * base + ((core_id < rem) ? core_id : rem);
        uint32_t rn = base + ((core_id < rem) ? 1u : 0u);
        for (uint32_t ri = 0u; ri < rn; ++ri) {
            uint32_t gr = r0 + ri;
            uint32_t co = gr / (d2 * h2);
            uint32_t r_dh = gr - co * d2 * h2;
            uint32_t od = r_dh / h2;
            uint32_t oh = r_dh - od * h2;
            uint32_t ci_e = co * 8u + ((od & 1u) << 2) + ((oh & 1u) << 1);
            uint32_t ci_o = ci_e + 1u;
            uint32_t in_row = ((od >> 1) * h + (oh >> 1)) * w_sp;
            uint32_t dst_row = dst_off + gr * w2;
            for (uint32_t ow = 0u; ow < w2; ow += 64u) {
                uint32_t take = (ow + 64u <= w2) ? 64u : (w2 - ow);
                uint32_t in_cnt = take >> 1;
                uint32_t iw0 = ow >> 1;
                bh_read_f32_cached(acc0, p0_off + ci_e * in_sp + in_row + iw0, in_cnt, b0, pc0);
                bh_read_f32_cached(acc0, p0_off + ci_o * in_sp + in_row + iw0, in_cnt, b1, pc1);
                for (uint32_t j = 0u; j < in_cnt; ++j) {
                    ob[2u * j] = b0[j];
                    ob[2u * j + 1u] = b1[j];
                }
                bh_write_f32_span(dst_acc, dst_row + ow, take, ob, stage_l1);
            }
        }
    } else if (sp_op == 22u) {
        uint32_t chunk_vox = a0, c_in = a1, k_tap_start = a2, n_taps = a3, vox_off = a4;
        uint32_t base = chunk_vox / n_cores, rem = chunk_vox % n_cores;
        uint32_t v0 = core_id * base + ((core_id < rem) ? core_id : rem);
        uint32_t vn = base + ((core_id < rem) ? 1u : 0u);
        for (uint32_t i = 0u; i < 64u; ++i) b3[i] = 0u;
        for (uint32_t vi = 0u; vi < vn; ++vi) {
            uint32_t lv = v0 + vi;
            uint32_t gv = vox_off + lv;
            for (uint32_t kt = 0u; kt < n_taps; ++kt) {
                int32_t src = static_cast<int32_t>(bh_sp_read_u32_elem(acc1, p1_off + gv * 27u + k_tap_start + kt, pc1));
                uint32_t d_base = dst_off + (lv * n_taps + kt) * c_in;
                if (src >= 0) {
                    uint32_t s_base = p0_off + static_cast<uint32_t>(src) * c_in;
                    for (uint32_t c = 0u; c < c_in; c += 64u) {
                        uint32_t take = (c + 64u <= c_in) ? 64u : (c_in - c);
                        bh_read_f32_cached(acc0, s_base + c, take, ob, pc0);
                        bh_write_f32_span(dst_acc, d_base + c, take, ob, stage_l1);
                    }
                } else {
                    for (uint32_t c = 0u; c < c_in; c += 64u) {
                        uint32_t take = (c + 64u <= c_in) ? 64u : (c_in - c);
                        bh_write_f32_span(dst_acc, d_base + c, take, b3, stage_l1);
                    }
                }
            }
        }
    } else if (sp_op == 23u) {
        if (a5 == 0u) {
            uint32_t c_in = a0;
            uint32_t d = a1 & 0x3FFu;
            uint32_t h = (a1 >> 10) & 0x3FFu;
            uint32_t w_sp = (a1 >> 20) & 0x3FFu;
            uint32_t p0_s = a2, chunk_p = a3;
            uint32_t hw = h * w_sp;
            uint32_t dhw = d * hw;
            uint32_t row_w = c_in * 27u;
            uint32_t base = chunk_p / n_cores, rem = chunk_p % n_cores;
            uint32_t l0 = core_id * base + ((core_id < rem) ? core_id : rem);
            uint32_t ln = base + ((core_id < rem) ? 1u : 0u);
            for (uint32_t li = 0u; li < ln; ++li) {
                uint32_t lp = l0 + li;
                uint32_t gp = p0_s + lp;
                uint32_t dx = gp / hw;
                uint32_t r_hw = gp - dx * hw;
                uint32_t hy = r_hw / w_sp;
                uint32_t wz = r_hw - hy * w_sp;
                uint32_t d_row = dst_off + lp * row_w;
                uint32_t flushed = 0u;
                uint32_t buf_n = 0u;
                for (uint32_t ci = 0u; ci < c_in; ++ci) {
                    uint32_t xc = p0_off + ci * dhw;
                    for (int32_t kd = 0; kd < 3; ++kd) {
                        int32_t ix = static_cast<int32_t>(dx) + kd - 1;
                        bool ok_x = (ix >= 0 && ix < static_cast<int32_t>(d));
                        for (int32_t kh = 0; kh < 3; ++kh) {
                            int32_t iy = static_cast<int32_t>(hy) + kh - 1;
                            bool ok_xy = ok_x && (iy >= 0 && iy < static_cast<int32_t>(h));
                            uint32_t xr = ok_xy ? (xc + static_cast<uint32_t>(ix) * hw + static_cast<uint32_t>(iy) * w_sp) : 0u;
                            sc_u[buf_n++] = (ok_xy && wz > 0u) ? bh_sp_read_u32_elem(acc0, xr + wz - 1u, pc0) : 0u;
                            sc_u[buf_n++] = ok_xy ? bh_sp_read_u32_elem(acc0, xr + wz, pc0) : 0u;
                            sc_u[buf_n++] = (ok_xy && wz + 1u < w_sp) ? bh_sp_read_u32_elem(acc0, xr + wz + 1u, pc0) : 0u;
                        }
                    }
                    while (buf_n >= 64u) {
                        bh_write_f32_span(dst_acc, d_row + flushed, 64u, sc_u, stage_l1);
                        flushed += 64u;
                        buf_n -= 64u;
                        for (uint32_t j = 0u; j < buf_n; ++j) sc_u[j] = sc_u[j + 64u];
                    }
                }
                if (buf_n > 0u) {
                    bh_write_f32_span(dst_acc, d_row + flushed, buf_n, sc_u, stage_l1);
                }
            }
        } else {
            uint32_t c_out = a0, dhw = a1, p0_s = a2, chunk_p = a3;
            uint32_t base = c_out / n_cores, rem = c_out % n_cores;
            uint32_t c0 = core_id * base + ((core_id < rem) ? core_id : rem);
            uint32_t cn = base + ((core_id < rem) ? 1u : 0u);
            for (uint32_t ci = 0u; ci < cn; ++ci) {
                uint32_t co = c0 + ci;
                uint32_t d_base = dst_off + co * dhw + p0_s;
                for (uint32_t p = 0u; p < chunk_p; p += 64u) {
                    uint32_t take = (p + 64u <= chunk_p) ? 64u : (chunk_p - p);
                    for (uint32_t j = 0u; j < take; ++j) {
                        ob[j] = bh_sp_read_u32_elem(acc0, p0_off + (p + j) * c_out + co, pc0);
                    }
                    bh_write_f32_span(dst_acc, d_base + p, take, ob, stage_l1);
                }
            }
        }
    } else if (sp_op == 24u) {
        uint32_t n_tokens = a0, n_heads = a1, dh = a2, head_off = a3, head_cnt = a4, is_scatter = a5;
        uint32_t span = head_cnt * dh;
        uint32_t full_stride = n_heads * dh;
        uint32_t h_off_e = head_off * dh;
        uint32_t base = n_tokens / n_cores, rem = n_tokens % n_cores;
        uint32_t t0 = core_id * base + ((core_id < rem) ? core_id : rem);
        uint32_t tn = base + ((core_id < rem) ? 1u : 0u);
        for (uint32_t ti = 0u; ti < tn; ++ti) {
            uint32_t i = t0 + ti;
            uint32_t tok = bh_sp_read_u32_elem(acc1, p1_off + i, pc1);
            uint32_t s_base = is_scatter ? (p0_off + i * span) : (p0_off + tok * full_stride + h_off_e);
            uint32_t d_base = is_scatter ? (dst_off + tok * full_stride + h_off_e) : (dst_off + i * span);
            for (uint32_t k = 0u; k < span; k += 64u) {
                uint32_t take = (k + 64u <= span) ? 64u : (span - k);
                bh_read_f32_cached(acc0, s_base + k, take, ob, pc0);
                bh_write_f32_span(dst_acc, d_base + k, take, ob, stage_l1);
            }
        }
    } else if (sp_op == 25u) {
        uint32_t n_embd = a0, b_cnt = a1, fmt = a2;
        float scale = bh_u32_as_f32(a3);
        uint32_t n_chunks = (n_embd + 127u) >> 7;
        uint32_t total_w = b_cnt * n_chunks;
        uint32_t base = total_w / n_cores, rem = total_w % n_cores;
        uint32_t w0 = core_id * base + ((core_id < rem) ? core_id : rem);
        uint32_t wn = base + ((core_id < rem) ? 1u : 0u);
        uint8_t* raw_b = reinterpret_cast<uint8_t*>(sc_b);
        for (uint32_t wi = 0u; wi < wn; ++wi) {
            uint32_t gw = w0 + wi;
            uint32_t t = gw / n_chunks;
            uint32_t ch = gw - t * n_chunks;
            uint32_t c0 = ch << 7;
            uint32_t take = (c0 + 128u <= n_embd) ? 128u : (n_embd - c0);
            uint32_t tok = bh_sp_read_u32_elem(acc1, p1_off + t, pc1);
            uint64_t p0_bytes = static_cast<uint64_t>(p0_off) << 2;
            if (fmt == 8u) {
                uint32_t nblk = n_embd >> 5;
                uint32_t b_start = c0 >> 5;
                uint32_t b_take = take >> 5;
                uint64_t off_b = p0_bytes + (static_cast<uint64_t>(tok) * nblk + b_start) * 34u;
                bh_sp_read_u8_cached(acc0, off_b, b_take * 34u, raw_b, pc0);
                for (uint32_t bi = 0u; bi < b_take; ++bi) {
                    const uint8_t* blk = raw_b + bi * 34u;
                    float d = bh_sp_f16_to_f32(static_cast<uint16_t>(blk[0]) | (static_cast<uint16_t>(blk[1]) << 8)) * scale;
                    for (uint32_t j = 0u; j < 32u; ++j) {
                        sc_u[bi * 32u + j] = bh_f32_as_u32(d * static_cast<float>(static_cast<int8_t>(blk[2u + j])));
                    }
                }
            } else if (fmt == 41u) {
                uint32_t nblk = n_embd >> 7;
                uint64_t off_b = p0_bytes + (static_cast<uint64_t>(tok) * nblk + ch) * 18u;
                bh_sp_read_u8_cached(acc0, off_b, 18u, raw_b, pc0);
                float d = bh_sp_f16_to_f32(static_cast<uint16_t>(raw_b[0]) | (static_cast<uint16_t>(raw_b[1]) << 8)) * scale;
                for (uint32_t j = 0u; j < take; ++j) {
                    sc_u[j] = bh_f32_as_u32((((raw_b[2u + (j >> 3)] >> (j & 7u)) & 1u) ? d : -d));
                }
            } else if (fmt == 42u) {
                uint32_t nblk = n_embd >> 6;
                uint32_t b_start = c0 >> 6;
                uint32_t b_take = take >> 6;
                uint64_t off_b = p0_bytes + (static_cast<uint64_t>(tok) * nblk + b_start) * 18u;
                bh_sp_read_u8_cached(acc0, off_b, b_take * 18u, raw_b, pc0);
                for (uint32_t bi = 0u; bi < b_take; ++bi) {
                    const uint8_t* blk = raw_b + bi * 18u;
                    float d = bh_sp_f16_to_f32(static_cast<uint16_t>(blk[0]) | (static_cast<uint16_t>(blk[1]) << 8)) * scale;
                    for (uint32_t j = 0u; j < 64u; ++j) {
                        int32_t q = static_cast<int32_t>((blk[2u + (j >> 2)] >> ((j & 3u) * 2u)) & 3u) - 1;
                        sc_u[bi * 64u + j] = bh_f32_as_u32(d * static_cast<float>(q));
                    }
                }
            } else if (fmt == 30u) {
                uint64_t off_b = p0_bytes + (static_cast<uint64_t>(tok) * n_embd + c0) * 2u;
                bh_sp_read_u8_cached(acc0, off_b, take * 2u, raw_b, pc0);
                const uint16_t* bf = reinterpret_cast<const uint16_t*>(raw_b);
                for (uint32_t j = 0u; j < take; ++j) {
                    sc_u[j] = bh_f32_as_u32(bh_bf16_to_f32(bf[j]) * scale);
                }
            } else {
                uint64_t off_b = p0_bytes + (static_cast<uint64_t>(tok) * n_embd + c0) * 4u;
                bh_sp_read_u8_cached(acc0, off_b, take * 4u, raw_b, pc0);
                const uint32_t* fp = reinterpret_cast<const uint32_t*>(raw_b);
                for (uint32_t j = 0u; j < take; ++j) {
                    sc_u[j] = bh_f32_as_u32(bh_u32_as_f32(fp[j]) * scale);
                }
            }
            bh_write_f32_span(dst_acc, dst_off + t * n_embd + c0, take, sc_u, stage_l1);
        }
    } else if (sp_op == 26u) {
        uint32_t vocab_pad = a0, n_unpad = a1, b_cnt = a3, mode = a4;
        float cap = bh_u32_as_f32(a2);
        if (mode == 1u) {
            float inv_cap = 1.0f / cap;
            uint32_t n_pages_row = (n_unpad + 511u) >> 9;
            uint32_t total_p = b_cnt * n_pages_row;
            uint32_t base = total_p / n_cores, rem = total_p % n_cores;
            uint32_t p0_i = core_id * base + ((core_id < rem) ? core_id : rem);
            uint32_t pn = base + ((core_id < rem) ? 1u : 0u);
            for (uint32_t pi = 0u; pi < pn; ++pi) {
                uint32_t gp = p0_i + pi;
                uint32_t t = gp / n_pages_row;
                uint32_t lp = gp - t * n_pages_row;
                uint32_t base_e = lp << 9;
                uint32_t end_e = base_e + 512u;
                if (end_e > n_unpad) end_e = n_unpad;
                uint32_t row_off = dst_off + t * vocab_pad;
                for (uint32_t e0 = base_e; e0 < end_e; e0 += 64u) {
                    uint32_t take = (e0 + 64u <= end_e) ? 64u : (end_e - e0);
                    bh_read_f32_cached(dst_acc, row_off + e0, take, b0, pc0);
                    for (uint32_t j = 0u; j < take; ++j) {
                        ob[j] = bh_f32_as_u32(cap * bh_fast_tanh(bh_u32_as_f32(b0[j]) * inv_cap));
                    }
                    bh_write_f32_span(dst_acc, row_off + e0, take, ob, stage_l1);
                }
            }
        } else {
            if (core_id == 0u) {
                for (uint32_t t0 = 0u; t0 < b_cnt; t0 += 64u) {
                    uint32_t ttake = (t0 + 64u <= b_cnt) ? 64u : (b_cnt - t0);
                    for (uint32_t ti = 0u; ti < ttake; ++ti) {
                        uint32_t t = t0 + ti;
                        uint32_t row_off = p0_off + t * vocab_pad;
                        uint32_t best = 0u;
                        float bv = -1e30f;
                        for (uint32_t i = 0u; i < n_unpad; i += 64u) {
                            uint32_t take = (i + 64u <= n_unpad) ? 64u : (n_unpad - i);
                            bh_read_f32_cached(acc0, row_off + i, take, b0, pc0);
                            for (uint32_t j = 0u; j < take; ++j) {
                                float v = bh_u32_as_f32(b0[j]);
                                if (v > bv) {
                                    bv = v;
                                    best = i + j;
                                }
                            }
                        }
                        ob[ti] = best;
                    }
                    bh_write_f32_span(dst_acc, dst_off + t0, ttake, ob, stage_l1);
                }
            }
        }
    } else if (sp_op == 27u) {
        uint32_t total_h = a0, dh = a1, src_stride = a2, src_off = a3;
        uint32_t base = total_h / n_cores, rem = total_h % n_cores;
        uint32_t h0 = core_id * base + ((core_id < rem) ? core_id : rem);
        uint32_t hn = base + ((core_id < rem) ? 1u : 0u);
        for (uint32_t hi = 0u; hi < hn; ++hi) {
            uint32_t gh = h0 + hi;
            uint32_t s_base = p0_off + gh * src_stride + src_off;
            uint32_t d_base = dst_off + gh * dh;
            for (uint32_t d = 0u; d < dh; d += 64u) {
                uint32_t take = (d + 64u <= dh) ? 64u : (dh - d);
                bh_read_f32_cached(acc0, s_base + d, take, ob, pc0);
                bh_write_f32_span(dst_acc, d_base + d, take, ob, stage_l1);
            }
        }
    } else if (sp_op == 28u) {
        uint32_t b_cnt = a0;
        uint32_t n_head = a1 & 0xFFFFu;
        uint32_t dh = a1 >> 16;
        uint32_t rope_dim = a2 & 0xFFFFu;
        uint32_t has_norm = (a2 >> 16) & 1u;
        uint32_t neox = (a2 >> 17) & 1u;
        float eps = bh_u32_as_f32(a3);
        float log_theta = bh_u32_as_f32(a4);
        float norm_off = bh_u32_as_f32(a5);
        uint32_t total_h = b_cnt * n_head;
        uint32_t base = total_h / n_cores, rem = total_h % n_cores;
        uint32_t h0 = core_id * base + ((core_id < rem) ? core_id : rem);
        uint32_t hn = base + ((core_id < rem) ? 1u : 0u);
        uint32_t half_r = rope_dim >> 1;
        float inv_rdim = (rope_dim > 0u) ? (-2.0f / static_cast<float>(rope_dim)) : 0.0f;
        if (has_norm) {
            bh_read_f32_cached(acc0, p0_off, dh, reinterpret_cast<uint32_t*>(sc_b), pc0);
        }
        for (uint32_t hi = 0u; hi < hn; ++hi) {
            uint32_t gh = h0 + hi;
            uint32_t t = gh / n_head;
            int32_t pos = static_cast<int32_t>(bh_sp_read_u32_elem(acc1, p1_off + t, pc1));
            bh_read_f32_cached(dst_acc, dst_off + gh * dh, dh, sc_u, pc2);
            for (uint32_t d = 0u; d < dh; ++d) sc_a[d] = bh_u32_as_f32(sc_u[d]);
            if (has_norm) {
                float ss = 0.0f;
                for (uint32_t d = 0u; d < dh; ++d) ss += sc_a[d] * sc_a[d];
                float inv = bh_fast_rsqrt(ss / static_cast<float>(dh) + eps);
                for (uint32_t d = 0u; d < dh; ++d) sc_a[d] = sc_a[d] * inv * (sc_b[d] + norm_off);
            }
            if (rope_dim > 0u) {
                float pf = static_cast<float>(pos);
                if (neox) {
                    for (uint32_t i = 0u; i < half_r; ++i) {
                        float ang = pf * bh_fast_exp(static_cast<float>(i) * inv_rdim * log_theta);
                        float cv = bh_sp_cos(ang), sv = bh_fast_sin(ang);
                        float x0 = sc_a[i], x1 = sc_a[i + half_r];
                        sc_a[i] = x0 * cv - x1 * sv;
                        sc_a[i + half_r] = x0 * sv + x1 * cv;
                    }
                } else {
                    for (uint32_t i = 0u; i < half_r; ++i) {
                        float ang = pf * bh_fast_exp(static_cast<float>(i) * inv_rdim * log_theta);
                        float cv = bh_sp_cos(ang), sv = bh_fast_sin(ang);
                        float x0 = sc_a[2u * i], x1 = sc_a[2u * i + 1u];
                        sc_a[2u * i] = x0 * cv - x1 * sv;
                        sc_a[2u * i + 1u] = x0 * sv + x1 * cv;
                    }
                }
            }
            for (uint32_t d = 0u; d < dh; ++d) sc_u[d] = bh_f32_as_u32(sc_a[d]);
            bh_write_f32_span(dst_acc, dst_off + gh * dh, dh, sc_u, stage_l1);
        }
    } else if (sp_op == 29u) {
        uint32_t b_cnt = a0, n_kv = a1, dh = a2, max_ctx = a3;
        uint32_t dh_u32 = dh >> 1;
        uint32_t total_h = b_cnt * n_kv;
        uint32_t base = total_h / n_cores, rem = total_h % n_cores;
        uint32_t h0 = core_id * base + ((core_id < rem) ? core_id : rem);
        uint32_t hn = base + ((core_id < rem) ? 1u : 0u);
        for (uint32_t hi = 0u; hi < hn; ++hi) {
            uint32_t gh = h0 + hi;
            uint32_t t = gh / n_kv;
            uint32_t h = gh - t * n_kv;
            int32_t kvp = static_cast<int32_t>(bh_sp_read_u32_elem(acc1, p1_off + t, pc1));
            if (kvp >= 0 && kvp < static_cast<int32_t>(max_ctx)) {
                uint32_t s_base = p0_off + gh * dh;
                uint32_t d_base = dst_off + (h * max_ctx + static_cast<uint32_t>(kvp)) * dh_u32;
                for (uint32_t d = 0u; d < dh; d += 64u) {
                    uint32_t take = (d + 64u <= dh) ? 64u : (dh - d);
                    bh_read_f32_cached(acc0, s_base + d, take, b0, pc0);
                    uint32_t pairs = take >> 1;
                    for (uint32_t j = 0u; j < pairs; ++j) {
                        uint16_t h0v = bh_sp_f32_to_f16(bh_u32_as_f32(b0[2u * j]));
                        uint16_t h1v = bh_sp_f32_to_f16(bh_u32_as_f32(b0[2u * j + 1u]));
                        ob[j] = static_cast<uint32_t>(h0v) | (static_cast<uint32_t>(h1v) << 16);
                    }
                    bh_write_f32_span(dst_acc, d_base + (d >> 1), pairs, ob, stage_l1);
                }
            }
        }
    } else if (sp_op == 30u) {
        uint32_t seq_len = a0;
        uint32_t n_head = a1 & 0xFFFFu;
        uint32_t n_kv = a1 >> 16;
        uint32_t dh = a2, max_ctx = a3, swa_win = a4;
        float softcap = bh_u32_as_f32(a5);
        uint32_t group = (n_kv > 0u) ? (n_head / n_kv) : 1u;
        if (group == 0u) group = 1u;
        uint32_t p_start = (swa_win > 0u && seq_len > swa_win) ? (seq_len - swa_win) : 0u;
        float scale = bh_fast_rsqrt(static_cast<float>(dh));
        float inv_cap = (softcap > 0.0f) ? (1.0f / softcap) : 0.0f;
        uint32_t base = n_head / n_cores, rem = n_head % n_cores;
        uint32_t h0 = core_id * base + ((core_id < rem) ? core_id : rem);
        uint32_t hn = base + ((core_id < rem) ? 1u : 0u);
        for (uint32_t hi = 0u; hi < hn; ++hi) {
            uint32_t h = h0 + hi;
            uint32_t kv_h = h / group;
            bh_read_f32_cached(acc0, p0_off + h * dh, dh, sc_u, pc0);
            for (uint32_t d = 0u; d < dh; ++d) {
                sc_a[d] = bh_u32_as_f32(sc_u[d]) * scale;
                sc_c[d] = 0.0f;
            }
            float m = -1e30f;
            float l = 0.0f;
            uint64_t k_base = (static_cast<uint64_t>(p1_off) << 1) + static_cast<uint64_t>(kv_h) * max_ctx * dh;
            uint64_t v_base = (static_cast<uint64_t>(p2_off) << 1) + static_cast<uint64_t>(kv_h) * max_ctx * dh;
            for (uint32_t p = p_start; p < seq_len; ++p) {
                bh_sp_read_f16_cached(acc1, k_base + static_cast<uint64_t>(p) * dh, dh, sc_b, pc1);
                float dot = 0.0f;
                for (uint32_t d = 0u; d < dh; ++d) dot += sc_a[d] * sc_b[d];
                if (softcap > 0.0f) dot = softcap * bh_fast_tanh(dot * inv_cap);
                float m_new = (dot > m) ? dot : m;
                float alpha = (p == p_start) ? 0.0f : bh_fast_exp(m - m_new);
                float w = bh_fast_exp(dot - m_new);
                bh_sp_read_f16_cached(acc2, v_base + static_cast<uint64_t>(p) * dh, dh, sc_b, pc2);
                for (uint32_t d = 0u; d < dh; ++d) sc_c[d] = sc_c[d] * alpha + w * sc_b[d];
                l = l * alpha + w;
                m = m_new;
            }
            float inv_l = (l > 0.0f) ? (1.0f / l) : 0.0f;
            for (uint32_t d = 0u; d < dh; ++d) sc_u[d] = bh_f32_as_u32(sc_c[d] * inv_l);
            bh_write_f32_span(dst_acc, dst_off + h * dh, dh, sc_u, stage_l1);
        }
    }
    (void)acc3;
    (void)p3_off;
    (void)sc_a;
    (void)sc_b;
    (void)sc_c;
    (void)sc_u;
}
