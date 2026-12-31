#include <cstdint>
#include "api/dataflow/dataflow_api.h"
#include "bh_dit_common.hpp"

static inline float bh_f16_to_f32_dev(uint16_t h) {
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

template <typename Acc>
static inline void read_f16_span_cached(
    const Acc& acc,
    uint32_t half_start,
    uint32_t count,
    uint16_t* dst_bf16,
    BhPageCache& pc) {
    uint32_t cur = half_start;
    uint32_t rem = count;
    uint32_t out_i = 0u;
    const uint16_t* page_ptr = reinterpret_cast<const uint16_t*>(pc.l1_addr);
    while (rem > 0u) {
        uint32_t page = cur >> 10;
        uint32_t off = cur & 1023u;
        uint32_t take = 1024u - off;
        if (take > rem) take = rem;
        if (page != pc.cached_page) {
            noc_async_read_page(page, acc, pc.l1_addr);
            noc_async_read_barrier();
            pc.cached_page = page;
        }
        for (uint32_t i = 0u; i < take; ++i) {
            dst_bf16[out_i + i] = bh_f32_to_bf16(bh_f16_to_f32_dev(page_ptr[off + i]));
        }
        cur += take;
        out_i += take;
        rem -= take;
    }
}

void kernel_main() {
    uint32_t core_id = get_arg_val<uint32_t>(0);
    uint32_t n_cores = get_arg_val<uint32_t>(1);

    uint32_t q_addr = get_common_arg_val<uint32_t>(0);
    uint32_t q_elem_off = get_common_arg_val<uint32_t>(1);
    uint32_t k_addr = get_common_arg_val<uint32_t>(2);
    uint32_t k_elem_off = get_common_arg_val<uint32_t>(3);
    uint32_t v_addr = get_common_arg_val<uint32_t>(4);
    uint32_t v_elem_off = get_common_arg_val<uint32_t>(5);
    uint32_t q_len = get_common_arg_val<uint32_t>(6);
    uint32_t kv_len = get_common_arg_val<uint32_t>(7);
    uint32_t n_head = get_common_arg_val<uint32_t>(8);
    uint32_t n_head_kv = get_common_arg_val<uint32_t>(9);
    uint32_t dh = get_common_arg_val<uint32_t>(10);
    uint32_t is_causal = get_common_arg_val<uint32_t>(11);
    uint32_t layout_mode = get_common_arg_val<uint32_t>(12);
    uint32_t pos0 = get_common_arg_val<uint32_t>(13);
    uint32_t max_ctx = get_common_arg_val<uint32_t>(14);
    uint32_t swa_window = get_common_arg_val<uint32_t>(15);

    constexpr uint32_t DH_TILES = get_compile_time_arg_val(0);
    constexpr auto q_args = TensorAccessorArgs<1>();
    const auto q_acc = TensorAccessor(q_args, q_addr, 2048u);
    constexpr auto k_args = TensorAccessorArgs<q_args.next_compile_time_args_offset()>();
    const auto k_acc = TensorAccessor(k_args, k_addr, 2048u);
    constexpr auto v_args = TensorAccessorArgs<k_args.next_compile_time_args_offset()>();
    const auto v_acc = TensorAccessor(v_args, v_addr, 2048u);

    constexpr tt::CBIndex cb_q = tt::CBIndex::c_0;
    constexpr tt::CBIndex cb_k = tt::CBIndex::c_1;
    constexpr tt::CBIndex cb_v = tt::CBIndex::c_2;
    constexpr tt::CBIndex cb_ones = tt::CBIndex::c_3;
    constexpr tt::CBIndex cb_mask = tt::CBIndex::c_4;
    constexpr tt::CBIndex cb_pg = tt::CBIndex::c_5;

    if (q_len == 0u || kv_len == 0u || n_head == 0u || dh == 0u) {
        return;
    }

    uint32_t n_q_tiles = (q_len + 31u) >> 5;
    uint32_t total_work = n_head * n_q_tiles;
    uint32_t base_w = total_work / n_cores;
    uint32_t rem_w = total_work % n_cores;
    uint32_t w_start = core_id * base_w + ((core_id < rem_w) ? core_id : rem_w);
    uint32_t w_cnt = base_w + ((core_id < rem_w) ? 1u : 0u);
    if (w_cnt == 0u) {
        return;
    }

    cb_reserve_back(cb_ones, 1);
    bh_fill_tile_bf16(get_write_ptr(cb_ones), 0x3F80u);
    cb_push_back(cb_ones, 1);

    uint32_t group = (n_head_kv > 0u) ? (n_head / n_head_kv) : 1u;
    if (group == 0u) group = 1u;
    uint32_t q_stride = n_head * dh;
    uint32_t kv_stride = n_head_kv * dh;
    uint32_t n_kv_tiles = (kv_len + 31u) >> 5;

    BhPageCache pc_q{get_write_ptr(cb_pg), 0xFFFFFFFFu};
    BhPageCache pc_k{get_write_ptr(cb_pg) + 2048u, 0xFFFFFFFFu};
    BhPageCache pc_v{get_write_ptr(cb_pg) + 4096u, 0xFFFFFFFFu};
    uint32_t row_f32[32];
    uint16_t row_bf16[32];

    for (uint32_t wi = 0u; wi < w_cnt; ++wi) {
        uint32_t wid = w_start + wi;
        uint32_t h = wid / n_q_tiles;
        uint32_t qt = wid - h * n_q_tiles;
        uint32_t kv_h = h / group;
        uint32_t q_row0 = qt << 5;
        uint32_t q_rows = (q_row0 + 32u <= q_len) ? 32u : (q_len - q_row0);

        cb_reserve_back(cb_q, DH_TILES);
        uint32_t l1_q = get_write_ptr(cb_q);
        for (uint32_t dt = 0u; dt < DH_TILES; ++dt) {
            uint32_t tile_addr = l1_q + (dt << 11);
            bh_zero_l1_u32(tile_addr, 512u);
            uint32_t d0 = dt << 5;
            if (d0 >= dh) continue;
            uint32_t d_lim = (d0 + 32u <= dh) ? 32u : (dh - d0);
            uint16_t* dst16 = reinterpret_cast<uint16_t*>(tile_addr);
            if (layout_mode == 1u) {
                for (uint32_t d = 0u; d < d_lim; ++d) {
                    bh_read_f32_cached(q_acc, q_elem_off + (d0 + d) * q_len + q_row0, q_rows, row_f32, pc_q);
                    for (uint32_t r = 0u; r < q_rows; ++r) {
                        dst16[bh_tile_off(r, d)] = bh_u32_to_bf16(row_f32[r]);
                    }
                }
            } else {
                for (uint32_t r = 0u; r < q_rows; ++r) {
                    uint32_t off = q_elem_off + (q_row0 + r) * q_stride + h * dh + d0;
                    bh_read_f32_cached(q_acc, off, d_lim, row_f32, pc_q);
                    for (uint32_t d = 0u; d < d_lim; ++d) {
                        dst16[bh_tile_off(r, d)] = bh_u32_to_bf16(row_f32[d]);
                    }
                }
            }
        }
        cb_push_back(cb_q, DH_TILES);

        uint32_t kb_start = 0u;
        uint32_t kb_end = n_kv_tiles;
        if (is_causal != 0u) {
            uint32_t max_qpos = pos0 + q_row0 + q_rows - 1u;
            uint32_t lim_tiles = (max_qpos + 32u) >> 5;
            if (lim_tiles < kb_end) kb_end = lim_tiles;
            if (swa_window > 0u && (pos0 + q_row0) > swa_window) {
                kb_start = (pos0 + q_row0 - swa_window) >> 5;
            }
        }

        for (uint32_t kb = kb_start; kb < kb_end; ++kb) {
            uint32_t k_row0 = kb << 5;
            uint32_t k_rows = (k_row0 + 32u <= kv_len) ? 32u : (kv_len - k_row0);

            cb_reserve_back(cb_k, DH_TILES);
            uint32_t l1_k = get_write_ptr(cb_k);
            for (uint32_t dt = 0u; dt < DH_TILES; ++dt) {
                uint32_t tile_addr = l1_k + (dt << 11);
                bh_zero_l1_u32(tile_addr, 512u);
                uint32_t d0 = dt << 5;
                if (d0 >= dh) continue;
                uint32_t d_lim = (d0 + 32u <= dh) ? 32u : (dh - d0);
                uint16_t* dst16 = reinterpret_cast<uint16_t*>(tile_addr);
                if (layout_mode == 1u) {
                    for (uint32_t d = 0u; d < d_lim; ++d) {
                        bh_read_f32_cached(k_acc, k_elem_off + (d0 + d) * kv_len + k_row0, k_rows, row_f32, pc_k);
                        for (uint32_t r = 0u; r < k_rows; ++r) {
                            dst16[bh_tile_off(r, d)] = bh_u32_to_bf16(row_f32[r]);
                        }
                    }
                } else if (layout_mode == 2u) {
                    uint32_t k_half_base = (k_elem_off << 1) + kv_h * max_ctx * dh;
                    for (uint32_t r = 0u; r < k_rows; ++r) {
                        uint32_t h_off = k_half_base + (k_row0 + r) * dh + d0;
                        read_f16_span_cached(k_acc, h_off, d_lim, row_bf16, pc_k);
                        for (uint32_t d = 0u; d < d_lim; ++d) {
                            dst16[bh_tile_off(r, d)] = row_bf16[d];
                        }
                    }
                } else {
                    for (uint32_t r = 0u; r < k_rows; ++r) {
                        uint32_t off = k_elem_off + (k_row0 + r) * kv_stride + kv_h * dh + d0;
                        bh_read_f32_cached(k_acc, off, d_lim, row_f32, pc_k);
                        for (uint32_t d = 0u; d < d_lim; ++d) {
                            dst16[bh_tile_off(r, d)] = bh_u32_to_bf16(row_f32[d]);
                        }
                    }
                }
            }
            cb_push_back(cb_k, DH_TILES);

            uint32_t need_mask = (k_rows < 32u) ? 1u : 0u;
            if (is_causal != 0u) {
                if (k_row0 + 31u > pos0 + q_row0) need_mask = 1u;
                if (swa_window > 0u && (pos0 + q_row0 + 31u) >= swa_window && k_row0 < (pos0 + q_row0 + 31u - swa_window)) {
                    need_mask = 1u;
                }
            }
            if (need_mask != 0u) {
                cb_reserve_back(cb_mask, 1);
                uint16_t* mp = reinterpret_cast<uint16_t*>(get_write_ptr(cb_mask));
                for (uint32_t r = 0u; r < 32u; ++r) {
                    if (r >= q_rows) {
                        mp[bh_tile_off(r, 0u)] = 0x0000u;
                        for (uint32_t c = 1u; c < 32u; ++c) {
                            mp[bh_tile_off(r, c)] = 0xC61Cu;
                        }
                        continue;
                    }
                    uint32_t qpos = pos0 + q_row0 + r;
                    uint32_t win_lo = (swa_window > 0u && qpos + 1u > swa_window) ? (qpos + 1u - swa_window) : 0u;
                    for (uint32_t c = 0u; c < 32u; ++c) {
                        uint32_t kpos = k_row0 + c;
                        bool ok = (kpos < kv_len);
                        if (is_causal != 0u && kpos > qpos) ok = false;
                        if (swa_window > 0u && kpos < win_lo) ok = false;
                        mp[bh_tile_off(r, c)] = ok ? 0x0000u : 0xC61Cu;
                    }
                }
                cb_push_back(cb_mask, 1);
            }

            cb_reserve_back(cb_v, DH_TILES);
            uint32_t l1_v = get_write_ptr(cb_v);
            for (uint32_t dt = 0u; dt < DH_TILES; ++dt) {
                uint32_t tile_addr = l1_v + (dt << 11);
                bh_zero_l1_u32(tile_addr, 512u);
                uint32_t d0 = dt << 5;
                if (d0 >= dh) continue;
                uint32_t d_lim = (d0 + 32u <= dh) ? 32u : (dh - d0);
                uint16_t* dst16 = reinterpret_cast<uint16_t*>(tile_addr);
                if (layout_mode == 1u) {
                    for (uint32_t d = 0u; d < d_lim; ++d) {
                        bh_read_f32_cached(v_acc, v_elem_off + (d0 + d) * kv_len + k_row0, k_rows, row_f32, pc_v);
                        for (uint32_t r = 0u; r < k_rows; ++r) {
                            dst16[bh_tile_off(r, d)] = bh_u32_to_bf16(row_f32[r]);
                        }
                    }
                } else if (layout_mode == 2u) {
                    uint32_t v_half_base = (v_elem_off << 1) + kv_h * max_ctx * dh;
                    for (uint32_t r = 0u; r < k_rows; ++r) {
                        uint32_t h_off = v_half_base + (k_row0 + r) * dh + d0;
                        read_f16_span_cached(v_acc, h_off, d_lim, row_bf16, pc_v);
                        for (uint32_t d = 0u; d < d_lim; ++d) {
                            dst16[bh_tile_off(r, d)] = row_bf16[d];
                        }
                    }
                } else {
                    for (uint32_t r = 0u; r < k_rows; ++r) {
                        uint32_t off = v_elem_off + (k_row0 + r) * kv_stride + kv_h * dh + d0;
                        bh_read_f32_cached(v_acc, off, d_lim, row_f32, pc_v);
                        for (uint32_t d = 0u; d < d_lim; ++d) {
                            dst16[bh_tile_off(r, d)] = bh_u32_to_bf16(row_f32[d]);
                        }
                    }
                }
            }
            cb_push_back(cb_v, DH_TILES);
        }
    }
}
