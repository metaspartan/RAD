#include <cstdint>
#include "api/dataflow/dataflow_api.h"

template <uint32_t ACT_MODE, uint32_t M_STEP, uint32_t W_BUFS, uint32_t C_TILE_BYTES, uint32_t N_GROUPS, bool HAS_SPLIT = (ACT_MODE == 1u)>
struct MusePfWriter {
    static inline void run() {
        constexpr uint32_t BASE_CT = (ACT_MODE - ACT_MODE) + 5u;
        constexpr auto c0_args = TensorAccessorArgs<BASE_CT>();

        const uint32_t b_addr = get_common_arg_val<uint32_t>(0);
        const uint32_t mt_pk = get_common_arg_val<uint32_t>(1);
        const uint32_t mt_total = mt_pk & 0xFFFFu;
        const uint32_t m_split = mt_pk >> 16;
        const uint32_t kt = get_common_arg_val<uint32_t>(2);
        const uint32_t sub_w = get_common_arg_val<uint32_t>(3);
        const uint32_t nt_out = get_common_arg_val<uint32_t>(4);
        const uint32_t geom_pk = get_common_arg_val<uint32_t>(5);
        const uint32_t c0_addr = get_common_arg_val<uint32_t>(6);

        const uint32_t origin_x = geom_pk & 0xFFu;
        const uint32_t origin_y = (geom_pk >> 8) & 0xFFu;
        const uint32_t rect_w = (geom_pk >> 16) & 0xFFu;
        const uint32_t half_h = geom_pk >> 24;
        const uint32_t ly = get_absolute_logical_y();
        const uint32_t grp_id = (N_GROUPS > 1u && (ly - origin_y) >= half_h) ? 1u : 0u;
        const uint32_t core_idx = ((ly - origin_y) - grp_id * half_h) * rect_w + (get_absolute_logical_x() - origin_x);
        const uint32_t m_start = (N_GROUPS > 1u && grp_id != 0u) ? m_split : 0u;
        const uint32_t m_cnt = (N_GROUPS > 1u) ? ((grp_id == 0u) ? m_split : (mt_total - m_split)) : mt_total;

        const uint32_t pk = get_common_arg_val<uint32_t>(11u + core_idx);
        const uint32_t bank_id = pk & 0x7u;
        const uint32_t n_tiles = (pk >> 3) & 0x3FFu;
        const uint32_t local_t = pk >> 13;

        if (n_tiles == 0u || m_cnt == 0u || kt == 0u) {
            return;
        }

        const uint32_t b_start_pk = get_common_arg_val<uint32_t>(7u + (bank_id >> 1));
        const uint32_t bank_start_n = (b_start_pk >> ((bank_id & 1u) << 4)) & 0xFFFFu;
        const uint32_t start_n = bank_start_n + local_t;

        const auto acc0 = TensorAccessor(c0_args, c0_addr, C_TILE_BYTES);
        constexpr tt::CBIndex cb_w = tt::CBIndex::c_1;
        constexpr tt::CBIndex cb_out = tt::CBIndex::c_16;

        const uint32_t b_tile_bytes = get_tile_size(cb_w);
        const uint32_t w_slot_tiles = kt * sub_w;
        const uint32_t total_blks = (n_tiles + sub_w - 1u) / sub_w;
        uint32_t w_boff = local_t * kt * b_tile_bytes;

        auto issue_blk_w = [&](uint32_t blk_i) {
            uint32_t ni = blk_i * sub_w;
            uint32_t cur_w = (ni + sub_w <= n_tiles) ? sub_w : (n_tiles - ni);
            uint32_t total_w_bytes = kt * cur_w * b_tile_bytes;
            cb_reserve_back(cb_w, w_slot_tiles);
            uint32_t dst = get_write_ptr(cb_w);
            uint64_t b_noc = get_noc_addr_from_bank_id<true>(bank_id, b_addr + w_boff);
            noc_async_read(b_noc, dst, total_w_bytes);
            w_boff += total_w_bytes;
        };

        issue_blk_w(0u);
        noc_async_read_barrier();
        cb_push_back(cb_w, w_slot_tiles);

        for (uint32_t blk = 0u; blk < total_blks; ++blk) {
            bool prefetched = false;
            if constexpr (W_BUFS >= 2u) {
                if (blk + 1u < total_blks) {
                    issue_blk_w(blk + 1u);
                    prefetched = true;
                }
            }
            uint32_t ni = blk * sub_w;
            uint32_t cur_w = (ACT_MODE == 2u) ? 2u : ((ni + sub_w <= n_tiles) ? sub_w : (n_tiles - ni));
            uint32_t out_col0 = (ACT_MODE == 2u) ? ((start_n + ni) >> 1) : (start_n + ni);
            const uint32_t out_slot = (ACT_MODE == 2u) ? (M_STEP * 2u) : (M_STEP * sub_w);
            for (uint32_t m0 = 0u; m0 < m_cnt; m0 += M_STEP) {
                uint32_t cur_m = (m0 + M_STEP <= m_cnt) ? M_STEP : (m_cnt - m0);
                cb_wait_front(cb_out, out_slot);
                uint32_t l_r = get_read_ptr(cb_out);
                for (uint32_t rm = 0u; rm < cur_m; ++rm) {
                    uint32_t row_off = (m_start + m0 + rm) * nt_out + out_col0;
                    for (uint32_t wi = 0u; wi < cur_w; ++wi) {
                        noc_async_write_page(row_off + wi, acc0, l_r + (rm * cur_w + wi) * C_TILE_BYTES);
                    }
                }
                noc_async_writes_flushed();
                cb_pop_front(cb_out, out_slot);
            }
            if (prefetched) {
                noc_async_read_barrier();
                cb_push_back(cb_w, w_slot_tiles);
            } else if (blk + 1u < total_blks) {
                issue_blk_w(blk + 1u);
                noc_async_read_barrier();
                cb_push_back(cb_w, w_slot_tiles);
            }
        }
        noc_async_write_barrier();
    }
};

template <uint32_t ACT_MODE, uint32_t M_STEP, uint32_t W_BUFS, uint32_t C_TILE_BYTES, uint32_t N_GROUPS>
struct MusePfWriter<ACT_MODE, M_STEP, W_BUFS, C_TILE_BYTES, N_GROUPS, true> {
    static inline void run() {
        constexpr uint32_t BASE_CT = (ACT_MODE - ACT_MODE) + 5u;
        constexpr auto c0_args = TensorAccessorArgs<BASE_CT>();
        constexpr auto c1_args = TensorAccessorArgs<c0_args.next_compile_time_args_offset()>();
        constexpr auto c2_args = TensorAccessorArgs<c1_args.next_compile_time_args_offset()>();
        constexpr auto c3_args = TensorAccessorArgs<c2_args.next_compile_time_args_offset()>();

        const uint32_t b_addr = get_common_arg_val<uint32_t>(0);
        const uint32_t mt_pk = get_common_arg_val<uint32_t>(1);
        const uint32_t mt_total = mt_pk & 0xFFFFu;
        const uint32_t m_split = mt_pk >> 16;
        const uint32_t kt = get_common_arg_val<uint32_t>(2);
        const uint32_t sub_w = get_common_arg_val<uint32_t>(3);
        const uint32_t geom_pk = get_common_arg_val<uint32_t>(5);
        const uint32_t c0_addr = get_common_arg_val<uint32_t>(6);
        const uint32_t c1_addr = get_common_arg_val<uint32_t>(7);
        const uint32_t c2_addr = get_common_arg_val<uint32_t>(8);
        const uint32_t c3_addr = get_common_arg_val<uint32_t>(9);
        const uint32_t cut1 = get_common_arg_val<uint32_t>(10);
        const uint32_t cut2 = get_common_arg_val<uint32_t>(11);
        const uint32_t cut3 = get_common_arg_val<uint32_t>(12);
        const uint32_t nt1 = get_common_arg_val<uint32_t>(13);
        const uint32_t nt2 = get_common_arg_val<uint32_t>(14);
        const uint32_t nt3 = get_common_arg_val<uint32_t>(15);

        const uint32_t origin_x = geom_pk & 0xFFu;
        const uint32_t origin_y = (geom_pk >> 8) & 0xFFu;
        const uint32_t rect_w = (geom_pk >> 16) & 0xFFu;
        const uint32_t half_h = geom_pk >> 24;
        const uint32_t ly = get_absolute_logical_y();
        const uint32_t grp_id = (N_GROUPS > 1u && (ly - origin_y) >= half_h) ? 1u : 0u;
        const uint32_t core_idx = ((ly - origin_y) - grp_id * half_h) * rect_w + (get_absolute_logical_x() - origin_x);
        const uint32_t m_start = (N_GROUPS > 1u && grp_id != 0u) ? m_split : 0u;
        const uint32_t m_cnt = (N_GROUPS > 1u) ? ((grp_id == 0u) ? m_split : (mt_total - m_split)) : mt_total;

        const uint32_t pk = get_common_arg_val<uint32_t>(20u + core_idx);
        const uint32_t bank_id = pk & 0x7u;
        const uint32_t n_tiles = (pk >> 3) & 0x3FFu;
        const uint32_t local_t = pk >> 13;

        if (n_tiles == 0u || m_cnt == 0u || kt == 0u) {
            return;
        }

        const uint32_t b_start_pk = get_common_arg_val<uint32_t>(16u + (bank_id >> 1));
        const uint32_t bank_start_n = (b_start_pk >> ((bank_id & 1u) << 4)) & 0xFFFFu;
        const uint32_t start_n = bank_start_n + local_t;

        const auto acc0 = TensorAccessor(c0_args, c0_addr, C_TILE_BYTES);
        const auto acc1 = TensorAccessor(c1_args, c1_addr, C_TILE_BYTES);
        const auto acc2 = TensorAccessor(c2_args, c2_addr, C_TILE_BYTES);
        const auto acc3 = TensorAccessor(c3_args, c3_addr, C_TILE_BYTES);
        constexpr tt::CBIndex cb_w = tt::CBIndex::c_1;
        constexpr tt::CBIndex cb_out = tt::CBIndex::c_16;

        const uint32_t b_tile_bytes = get_tile_size(cb_w);
        const uint32_t w_slot_tiles = kt * sub_w;
        const uint32_t total_blks = (n_tiles + sub_w - 1u) / sub_w;
        uint32_t w_boff = local_t * kt * b_tile_bytes;

        auto issue_blk_w = [&](uint32_t blk_i) {
            uint32_t ni = blk_i * sub_w;
            uint32_t cur_w = (ni + sub_w <= n_tiles) ? sub_w : (n_tiles - ni);
            uint32_t total_w_bytes = kt * cur_w * b_tile_bytes;
            cb_reserve_back(cb_w, w_slot_tiles);
            uint32_t dst = get_write_ptr(cb_w);
            uint64_t b_noc = get_noc_addr_from_bank_id<true>(bank_id, b_addr + w_boff);
            noc_async_read(b_noc, dst, total_w_bytes);
            w_boff += total_w_bytes;
        };

        issue_blk_w(0u);
        noc_async_read_barrier();
        cb_push_back(cb_w, w_slot_tiles);

        for (uint32_t blk = 0u; blk < total_blks; ++blk) {
            bool prefetched = false;
            if constexpr (W_BUFS >= 2u) {
                if (blk + 1u < total_blks) {
                    issue_blk_w(blk + 1u);
                    prefetched = true;
                }
            }
            uint32_t ni = blk * sub_w;
            uint32_t cur_w = (ni + sub_w <= n_tiles) ? sub_w : (n_tiles - ni);
            const uint32_t out_slot = M_STEP * sub_w;
            for (uint32_t m0 = 0u; m0 < m_cnt; m0 += M_STEP) {
                uint32_t cur_m = (m0 + M_STEP <= m_cnt) ? M_STEP : (m_cnt - m0);
                cb_wait_front(cb_out, out_slot);
                uint32_t l_r = get_read_ptr(cb_out);
                for (uint32_t rm = 0u; rm < cur_m; ++rm) {
                    uint32_t tm = m_start + m0 + rm;
                    for (uint32_t wi = 0u; wi < cur_w; ++wi) {
                        uint32_t g_idx = start_n + ni + wi;
                        uint32_t src = l_r + (rm * cur_w + wi) * C_TILE_BYTES;
                        if (g_idx < cut1) {
                            noc_async_write_page(tm * cut1 + g_idx, acc0, src);
                        } else if (g_idx < cut2) {
                            noc_async_write_page(tm * nt1 + (g_idx - cut1), acc1, src);
                        } else if (g_idx < cut3) {
                            noc_async_write_page(tm * nt2 + (g_idx - cut2), acc2, src);
                        } else {
                            noc_async_write_page(tm * nt3 + (g_idx - cut3), acc3, src);
                        }
                    }
                }
                noc_async_writes_flushed();
                cb_pop_front(cb_out, out_slot);
            }
            if (prefetched) {
                noc_async_read_barrier();
                cb_push_back(cb_w, w_slot_tiles);
            } else if (blk + 1u < total_blks) {
                issue_blk_w(blk + 1u);
                noc_async_read_barrier();
                cb_push_back(cb_w, w_slot_tiles);
            }
        }
        noc_async_write_barrier();
    }
};

void kernel_main() {
    constexpr uint32_t ACT_MODE = get_compile_time_arg_val(0);
    constexpr uint32_t M_STEP = get_compile_time_arg_val(1);
    constexpr uint32_t W_BUFS = get_compile_time_arg_val(2);
    constexpr uint32_t C_TILE_BYTES = get_compile_time_arg_val(3);
    constexpr uint32_t N_GROUPS = get_compile_time_arg_val(4);
    if constexpr (ACT_MODE == 1u) {
        MusePfWriter<1u, M_STEP, W_BUFS, C_TILE_BYTES, N_GROUPS>::run();
    } else if constexpr (ACT_MODE == 2u) {
        MusePfWriter<2u, M_STEP, W_BUFS, C_TILE_BYTES, N_GROUPS>::run();
    } else {
        MusePfWriter<0u, M_STEP, W_BUFS, C_TILE_BYTES, N_GROUPS>::run();
    }
}
