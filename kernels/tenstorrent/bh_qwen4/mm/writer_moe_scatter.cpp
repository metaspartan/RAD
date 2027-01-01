#include <cstdint>
#include "api/dataflow/dataflow_api.h"
#include "../bh_qwen4_layout.hpp"

static inline void scatter_row_bf16_w(const uint32_t* s32, uint32_t sr, uint32_t* d32, uint32_t tr) {
    uint32_t s_off0 = ((sr >> 4) << 8) + ((sr & 15u) << 3);
    uint32_t s_off1 = s_off0 + 128u;
    uint32_t d_off0 = ((tr >> 4) << 8) + ((tr & 15u) << 3);
    uint32_t d_off1 = d_off0 + 128u;
    uint32_t a0 = s32[s_off0 + 0u];
    uint32_t a1 = s32[s_off0 + 1u];
    uint32_t a2 = s32[s_off0 + 2u];
    uint32_t a3 = s32[s_off0 + 3u];
    uint32_t a4 = s32[s_off0 + 4u];
    uint32_t a5 = s32[s_off0 + 5u];
    uint32_t a6 = s32[s_off0 + 6u];
    uint32_t a7 = s32[s_off0 + 7u];
    d32[d_off0 + 0u] = a0;
    d32[d_off0 + 1u] = a1;
    d32[d_off0 + 2u] = a2;
    d32[d_off0 + 3u] = a3;
    d32[d_off0 + 4u] = a4;
    d32[d_off0 + 5u] = a5;
    d32[d_off0 + 6u] = a6;
    d32[d_off0 + 7u] = a7;
    uint32_t b0 = s32[s_off1 + 0u];
    uint32_t b1 = s32[s_off1 + 1u];
    uint32_t b2 = s32[s_off1 + 2u];
    uint32_t b3 = s32[s_off1 + 3u];
    uint32_t b4 = s32[s_off1 + 4u];
    uint32_t b5 = s32[s_off1 + 5u];
    uint32_t b6 = s32[s_off1 + 6u];
    uint32_t b7 = s32[s_off1 + 7u];
    d32[d_off1 + 0u] = b0;
    d32[d_off1 + 1u] = b1;
    d32[d_off1 + 2u] = b2;
    d32[d_off1 + 3u] = b3;
    d32[d_off1 + 4u] = b4;
    d32[d_off1 + 5u] = b5;
    d32[d_off1 + 6u] = b6;
    d32[d_off1 + 7u] = b7;
}

static inline void zero_row_bf16_w(uint32_t* d32, uint32_t tr) {
    uint32_t d_off0 = ((tr >> 4) << 8) + ((tr & 15u) << 3);
    uint32_t d_off1 = d_off0 + 128u;
    d32[d_off0 + 0u] = 0u;
    d32[d_off0 + 1u] = 0u;
    d32[d_off0 + 2u] = 0u;
    d32[d_off0 + 3u] = 0u;
    d32[d_off0 + 4u] = 0u;
    d32[d_off0 + 5u] = 0u;
    d32[d_off0 + 6u] = 0u;
    d32[d_off0 + 7u] = 0u;
    d32[d_off1 + 0u] = 0u;
    d32[d_off1 + 1u] = 0u;
    d32[d_off1 + 2u] = 0u;
    d32[d_off1 + 3u] = 0u;
    d32[d_off1 + 4u] = 0u;
    d32[d_off1 + 5u] = 0u;
    d32[d_off1 + 6u] = 0u;
    d32[d_off1 + 7u] = 0u;
}

static inline uint32_t mul1088_w(uint32_t x) {
    return (x << 10) + (x << 6);
}

static inline void scatter_row_bfp8_w(const uint8_t* s8, uint32_t sr, uint8_t* d8, uint32_t tr) {
    uint32_t sf0 = (sr >> 4) << 1;
    uint32_t sr16 = sr & 15u;
    uint32_t df0 = (tr >> 4) << 1;
    uint32_t tr16 = tr & 15u;
    d8[(df0 << 4) + tr16] = s8[(sf0 << 4) + sr16];
    d8[((df0 + 1u) << 4) + tr16] = s8[((sf0 + 1u) << 4) + sr16];
    const uint32_t* s32 = reinterpret_cast<const uint32_t*>(s8);
    uint32_t* d32 = reinterpret_cast<uint32_t*>(d8);
    uint32_t s_off0 = 16u + (sf0 << 6) + (sr16 << 2);
    uint32_t s_off1 = s_off0 + 64u;
    uint32_t d_off0 = 16u + (df0 << 6) + (tr16 << 2);
    uint32_t d_off1 = d_off0 + 64u;
    uint32_t a0 = s32[s_off0 + 0u];
    uint32_t a1 = s32[s_off0 + 1u];
    uint32_t a2 = s32[s_off0 + 2u];
    uint32_t a3 = s32[s_off0 + 3u];
    d32[d_off0 + 0u] = a0;
    d32[d_off0 + 1u] = a1;
    d32[d_off0 + 2u] = a2;
    d32[d_off0 + 3u] = a3;
    uint32_t b0 = s32[s_off1 + 0u];
    uint32_t b1 = s32[s_off1 + 1u];
    uint32_t b2 = s32[s_off1 + 2u];
    uint32_t b3 = s32[s_off1 + 3u];
    d32[d_off1 + 0u] = b0;
    d32[d_off1 + 1u] = b1;
    d32[d_off1 + 2u] = b2;
    d32[d_off1 + 3u] = b3;
}

static inline void zero_row_bfp8_w(uint8_t* d8, uint32_t tr) {
    uint32_t df0 = (tr >> 4) << 1;
    uint32_t tr16 = tr & 15u;
    d8[(df0 << 4) + tr16] = 0u;
    d8[((df0 + 1u) << 4) + tr16] = 0u;
    uint32_t* d32 = reinterpret_cast<uint32_t*>(d8);
    uint32_t d_off0 = 16u + (df0 << 6) + (tr16 << 2);
    uint32_t d_off1 = d_off0 + 64u;
    d32[d_off0 + 0u] = 0u;
    d32[d_off0 + 1u] = 0u;
    d32[d_off0 + 2u] = 0u;
    d32[d_off0 + 3u] = 0u;
    d32[d_off1 + 0u] = 0u;
    d32[d_off1 + 1u] = 0u;
    d32[d_off1 + 2u] = 0u;
    d32[d_off1 + 3u] = 0u;
}

void kernel_main() {
    uint32_t out_addr = get_arg_val<uint32_t>(0);
    uint32_t ci_start = get_arg_val<uint32_t>(1);
    uint32_t ci_cnt = get_arg_val<uint32_t>(2);
    uint32_t tm_start = get_arg_val<uint32_t>(3);
    uint32_t tm_cnt = get_arg_val<uint32_t>(4);
    uint32_t ci_stride = get_arg_val<uint32_t>(5);

    constexpr uint32_t par_scatter = get_compile_time_arg_val(0);
    constexpr auto o_args = TensorAccessorArgs<1>();
    constexpr tt::CBIndex cb_route = tt::CBIndex::c_2;
    constexpr tt::CBIndex cb_tile_tmp = tt::CBIndex::c_3;
    constexpr tt::CBIndex cb_scr = tt::CBIndex::c_4;
    constexpr tt::CBIndex cb_sync_go = tt::CBIndex::c_5;
    constexpr tt::CBIndex cb_sync_done = tt::CBIndex::c_6;
    constexpr tt::CBIndex cb_out = tt::CBIndex::c_16;
    const uint32_t o_tb = get_tile_size(cb_out);
    const auto o_acc = TensorAccessor(o_args, out_addr, o_tb);

    if (ci_cnt == 0u || tm_cnt == 0u) {
        return;
    }

    uint32_t tm_end = tm_start + tm_cnt;
    uint32_t cb_pos = 0u;

    if constexpr (par_scatter == 2u) {
        uint32_t bank_id = ci_start;
        for (uint32_t tm = tm_start; tm < tm_end; ++tm) {
            cb_wait_front(cb_out, 2u);
            uint32_t l1_r = get_read_ptr(cb_out);
            uint32_t base = tm * 16u + (bank_id << 1);
            noc_async_write_page(base + 0u, o_acc, l1_r);
            noc_async_write_page(base + 1u, o_acc, l1_r + o_tb);
            noc_async_writes_flushed();
            cb_pop_front(cb_out, 2u);
        }
        noc_async_write_barrier();
        return;
    }

    if constexpr (par_scatter == 3u) {
        uint32_t norm_blk_m = get_arg_val<uint32_t>(6);
        for (uint32_t m0 = 0u; m0 < tm_cnt; m0 += norm_blk_m) {
            uint32_t cur_m = (m0 + norm_blk_m <= tm_cnt) ? norm_blk_m : (tm_cnt - m0);
            for (uint32_t ci_off = 0u; ci_off < ci_cnt; ++ci_off) {
                uint32_t core_idx = ci_start + ci_off * ci_stride;
                uint32_t tm = tm_start + m0;
                uint32_t tm_lim = tm + cur_m;
                while (tm < tm_lim) {
                    uint32_t cur = tm_lim - tm;
                    uint32_t contig = 8u - cb_pos;
                    if (cur > contig) {
                        cur = contig;
                    }
                    cb_wait_front(cb_out, cur);
                    uint32_t l1_r = get_read_ptr(cb_out);
                    for (uint32_t j = 0u; j < cur; ++j) {
                        noc_async_write_page((tm + j) * 64u + core_idx, o_acc, l1_r + j * o_tb);
                    }
                    noc_async_writes_flushed();
                    cb_pop_front(cb_out, cur);
                    cb_pos += cur;
                    if (cb_pos >= 8u) {
                        cb_pos = 0u;
                    }
                    tm += cur;
                }
            }
        }
        noc_async_write_barrier();
        return;
    }

    if constexpr (par_scatter == 5u) {
        for (uint32_t m0 = 0u; m0 < tm_cnt; m0 += 8u) {
            uint32_t cur_m = (m0 + 8u <= tm_cnt) ? 8u : (tm_cnt - m0);
            for (uint32_t ci_off = 0u; ci_off < ci_cnt; ++ci_off) {
                uint32_t core_idx = ci_start + ci_off * ci_stride;
                uint32_t tm = tm_start + m0;
                uint32_t tm_lim = tm + cur_m;
                while (tm < tm_lim) {
                    uint32_t cur = tm_lim - tm;
                    uint32_t contig = 8u - cb_pos;
                    if (cur > contig) {
                        cur = contig;
                    }
                    cb_wait_front(cb_out, cur);
                    uint32_t l1_r = get_read_ptr(cb_out);
                    for (uint32_t j = 0u; j < cur; ++j) {
                        noc_async_write_page((tm + j) * 64u + core_idx, o_acc, l1_r + j * o_tb);
                    }
                    noc_async_writes_flushed();
                    cb_pop_front(cb_out, cur);
                    cb_pos += cur;
                    if (cb_pos >= 8u) {
                        cb_pos = 0u;
                    }
                    tm += cur;
                }
            }
        }
        noc_async_write_barrier();
        noc_async_atomic_barrier();
        return;
    }

    if constexpr (par_scatter == 0u || par_scatter == 4u) {
        constexpr uint32_t ring_sz = (par_scatter == 4u) ? 8u : 2u;
        for (uint32_t ci_off = 0u; ci_off < ci_cnt; ++ci_off) {
            uint32_t core_idx = ci_start + ci_off * ci_stride;
            uint32_t tm = tm_start;
            while (tm < tm_end) {
                uint32_t cur = tm_end - tm;
                uint32_t contig = ring_sz - cb_pos;
                if (cur > contig) {
                    cur = contig;
                }
                cb_wait_front(cb_out, cur);
                uint32_t l1_r = get_read_ptr(cb_out);
                for (uint32_t j = 0u; j < cur; ++j) {
                    noc_async_write_page((tm + j) * 64u + core_idx, o_acc, l1_r + j * o_tb);
                }
                noc_async_writes_flushed();
                cb_pop_front(cb_out, cur);
                cb_pos += cur;
                if (cb_pos >= ring_sz) {
                    cb_pos = 0u;
                }
                tm += cur;
            }
        }
        noc_async_write_barrier();
        noc_async_atomic_barrier();
        return;
    }

    uint32_t l1_route = get_write_ptr(cb_route);
    uint32_t l1_tmp_base = get_write_ptr(cb_tile_tmp);
    uint32_t l1_scr = get_write_ptr(cb_scr);
    const uint32_t in_tb = get_tile_size(cb_tile_tmp);
    const bool is_bfp8 = (in_tb == 1088u);
    const BhRouteMeta* route = reinterpret_cast<const BhRouteMeta*>(l1_route);
    const uint16_t* hit_bi = reinterpret_cast<const uint16_t*>(l1_scr);
    uint8_t* slot_cnt = reinterpret_cast<uint8_t*>(l1_scr + 2560u);
    const uint16_t* hi_off = reinterpret_cast<const uint16_t*>(l1_scr + 7172u);
    const uint32_t* hi_ent = reinterpret_cast<const uint32_t*>(l1_scr + 42504u);

    uint32_t out_ci = 0u;
    uint32_t out_tm = tm_start;
    auto drain_out = [&]() {
        while (out_ci < ci_cnt && cb_pages_available_at_front(cb_out, 1u)) {
            uint32_t core_o = ci_start + out_ci * ci_stride;
            uint32_t avail_tm = tm_end - out_tm;
            uint32_t contig = 8u - cb_pos;
            uint32_t want = (avail_tm < contig) ? avail_tm : contig;
            uint32_t cur = 1u;
            while (cur < want && cb_pages_available_at_front(cb_out, cur + 1u)) {
                ++cur;
            }
            uint32_t l1_r = get_read_ptr(cb_out);
            for (uint32_t j = 0u; j < cur; ++j) {
                noc_async_write_page((out_tm + j) * 64u + core_o, o_acc, l1_r + j * o_tb);
            }
            noc_async_writes_flushed();
            cb_pop_front(cb_out, cur);
            cb_pos += cur;
            if (cb_pos >= 8u) {
                cb_pos = 0u;
            }
            out_tm += cur;
            if (out_tm >= tm_end) {
                out_tm = tm_start;
                ++out_ci;
            }
        }
    };

    for (uint32_t ci_off = 0u; ci_off < ci_cnt; ++ci_off) {
        uint32_t tm = tm_start;
        while (tm < tm_end) {
            uint32_t chunk_done_mt = 0u;
            for (;;) {
                while (!cb_pages_available_at_front(cb_sync_go, 1u)) {
                    drain_out();
                }
                cb_wait_front(cb_sync_go, 1u);
                invalidate_l1_cache();
                const volatile uint32_t* msg = reinterpret_cast<const volatile uint32_t*>(get_read_ptr(cb_sync_go));
                uint32_t l1_d = msg[0];
                uint32_t t_lo = msg[1];
                uint32_t t_mid = msg[2];
                uint32_t t_hi = msg[3];
                uint32_t cur_hi = msg[4];
                uint32_t cur_cnt = msg[5];
                uint32_t buf_idx = msg[6];
                uint32_t n_slots = msg[7];
                uint32_t cur_mt = msg[8];
                uint32_t cur_toks = msg[9];
                cb_pop_front(cb_sync_go, 1u);

                if (cur_cnt == 0u) {
                    uint32_t hi_start_rel = (t_mid > t_lo) ? (t_mid - t_lo) : 0u;
                    for (uint32_t rel = hi_start_rel; rel < cur_toks; ++rel) {
                        uint32_t sc = slot_cnt[rel];
                        if (sc < n_slots) {
                            uint32_t tm_rel = rel >> 5;
                            uint32_t tr = rel & 31u;
                            for (uint32_t s = sc; s < n_slots; ++s) {
                                uint32_t tile_idx = (n_slots == 8u) ? ((tm_rel << 3) + s) : (tm_rel * n_slots + s);
                                if (is_bfp8) {
                                    zero_row_bfp8_w(reinterpret_cast<uint8_t*>(l1_d + tile_idx * 1088u), tr);
                                } else {
                                    zero_row_bf16_w(reinterpret_cast<uint32_t*>(l1_d + (tile_idx << 11)), tr);
                                }
                            }
                        }
                    }
                    uint32_t total_rows = cur_mt << 5;
                    uint32_t zero_start = (cur_toks > hi_start_rel) ? cur_toks : hi_start_rel;
                    for (uint32_t rel = zero_start; rel < total_rows; ++rel) {
                        uint32_t tm_rel = rel >> 5;
                        uint32_t tr = rel & 31u;
                        for (uint32_t s = 0u; s < n_slots; ++s) {
                            uint32_t tile_idx = (n_slots == 8u) ? ((tm_rel << 3) + s) : (tm_rel * n_slots + s);
                            if (is_bfp8) {
                                zero_row_bfp8_w(reinterpret_cast<uint8_t*>(l1_d + tile_idx * 1088u), tr);
                            } else {
                                zero_row_bf16_w(reinterpret_cast<uint32_t*>(l1_d + (tile_idx << 11)), tr);
                            }
                        }
                    }
                    const uint32_t f_z = *reinterpret_cast<const volatile uint32_t*>(l1_d + (cur_mt * n_slots * in_tb) - 4u);
                    asm volatile("addi zero, %0, 0" :: "r"(f_z) : "memory");
                    cb_reserve_back(cb_sync_done, 1u);
                    cb_push_back(cb_sync_done, 1u);
                    chunk_done_mt = cur_mt;
                    break;
                }

                if (t_mid < t_hi) {
                    uint32_t batch_lim = is_bfp8 ? (((buf_idx & 4u) != 0u) ? 64u : 32u) : (((buf_idx & 4u) != 0u) ? 32u : 16u);
                    uint32_t cur_base = l1_tmp_base + ((buf_idx & 1u) ? (batch_lim * in_tb) : 0u);
                    if ((buf_idx & 2u) != 0u) {
                        if (is_bfp8) {
                            for (uint32_t k = 0u; k < cur_cnt; ++k) {
                                uint32_t h = cur_hi + k;
                                uint32_t e0 = hi_off[h];
                                uint32_t e1 = hi_off[h + 1u];
                                if (e0 == e1) {
                                    continue;
                                }
                                const uint8_t* s8 = reinterpret_cast<const uint8_t*>(cur_base + mul1088_w(k));
                                for (uint32_t e = e0; e < e1; ++e) {
                                    uint32_t pk = hi_ent[e];
                                    uint8_t* d8 = reinterpret_cast<uint8_t*>(l1_d + mul1088_w((pk >> 5) & 0x7FFu));
                                    scatter_row_bfp8_w(s8, pk >> 16, d8, pk & 31u);
                                }
                            }
                        } else {
                            for (uint32_t k = 0u; k < cur_cnt; ++k) {
                                uint32_t h = cur_hi + k;
                                uint32_t e0 = hi_off[h];
                                uint32_t e1 = hi_off[h + 1u];
                                if (e0 == e1) {
                                    continue;
                                }
                                const uint32_t* s32 = reinterpret_cast<const uint32_t*>(cur_base + (k << 11));
                                for (uint32_t e = e0; e < e1; ++e) {
                                    uint32_t pk = hi_ent[e];
                                    uint32_t* d32 = reinterpret_cast<uint32_t*>(l1_d + ((pk & 0xFFE0u) << 6));
                                    scatter_row_bf16_w(s32, pk >> 16, d32, pk & 31u);
                                }
                            }
                        }
                    } else {
                        for (uint32_t k = 0u; k < cur_cnt; ++k) {
                            const BhBucketMeta& bm = route->buckets[hit_bi[cur_hi + k]];
                            uint32_t cnt = bm.cnt;
                            if (cnt > 32u) {
                                cnt = 32u;
                            }
                            if (cnt == 0u || bm.tok[cnt - 1u] < t_mid) {
                                continue;
                            }
                            const uint32_t s_addr = cur_base + k * in_tb;
                            for (uint32_t r = 0u; r < cnt; ++r) {
                                uint32_t tok = bm.tok[r];
                                if (tok < t_mid) {
                                    continue;
                                }
                                if (tok >= t_hi) {
                                    break;
                                }
                                uint32_t rel = tok - t_lo;
                                uint32_t s = slot_cnt[rel];
                                if (s >= n_slots) {
                                    continue;
                                }
                                slot_cnt[rel] = static_cast<uint8_t>(s + 1u);
                                uint32_t tm_rel = rel >> 5;
                                uint32_t tr = rel & 31u;
                                uint32_t tile_idx = (n_slots == 8u) ? ((tm_rel << 3) + s) : (tm_rel * n_slots + s);
                                if (is_bfp8) {
                                    scatter_row_bfp8_w(reinterpret_cast<const uint8_t*>(s_addr), r, reinterpret_cast<uint8_t*>(l1_d + tile_idx * 1088u), tr);
                                } else {
                                    scatter_row_bf16_w(reinterpret_cast<const uint32_t*>(s_addr), r, reinterpret_cast<uint32_t*>(l1_d + (tile_idx << 11)), tr);
                                }
                            }
                        }
                    }
                }
                const uint32_t f_w = *reinterpret_cast<const volatile uint32_t*>(l1_d);
                asm volatile("addi zero, %0, 0" :: "r"(f_w) : "memory");
                cb_reserve_back(cb_sync_done, 1u);
                cb_push_back(cb_sync_done, 1u);
                drain_out();
            }
            tm += chunk_done_mt;
            drain_out();
        }
    }
    while (out_ci < ci_cnt) {
        cb_wait_front(cb_out, 1u);
        drain_out();
    }
    noc_async_write_barrier();
    noc_async_atomic_barrier();
}
