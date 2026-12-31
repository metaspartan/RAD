#include <cstdint>
#include "api/dataflow/dataflow_api.h"
#include "bh_dit_common.hpp"

void kernel_main() {
    uint32_t cx = get_arg_val<uint32_t>(0);
    uint32_t cy = get_arg_val<uint32_t>(1);
    uint32_t gx = get_arg_val<uint32_t>(2);
    uint32_t gy = get_arg_val<uint32_t>(3);
    uint32_t mx0 = get_arg_val<uint32_t>(4);
    uint32_t my0 = get_arg_val<uint32_t>(5);
    uint32_t mx1 = get_arg_val<uint32_t>(6);
    uint32_t my1 = get_arg_val<uint32_t>(7);
    uint32_t n_dests = get_arg_val<uint32_t>(8);
    uint32_t sender_x = get_arg_val<uint32_t>(9);
    uint32_t sender_y = get_arg_val<uint32_t>(10);
    uint32_t sender_sem_id = get_arg_val<uint32_t>(11);
    uint32_t recv_sem_id = get_arg_val<uint32_t>(12);
    uint32_t valid_sem_id = get_arg_val<uint32_t>(13);

    uint32_t x_addr = get_common_arg_val<uint32_t>(0);
    uint32_t x_elem_off = get_common_arg_val<uint32_t>(1);
    uint32_t cin = get_common_arg_val<uint32_t>(2);
    uint32_t cout = get_common_arg_val<uint32_t>(3);
    uint32_t hin = get_common_arg_val<uint32_t>(4);
    uint32_t win = get_common_arg_val<uint32_t>(5);
    uint32_t hout = get_common_arg_val<uint32_t>(6);
    uint32_t wout = get_common_arg_val<uint32_t>(7);
    uint32_t kh = get_common_arg_val<uint32_t>(8);
    uint32_t kw = get_common_arg_val<uint32_t>(9);
    uint32_t stride = get_common_arg_val<uint32_t>(10);
    uint32_t pad = get_common_arg_val<uint32_t>(11);

    constexpr uint32_t is_sender = get_compile_time_arg_val(0);
    constexpr uint32_t mh = get_compile_time_arg_val(1);
    constexpr uint32_t sub_w = get_compile_time_arg_val(2);
    constexpr uint32_t block_k = get_compile_time_arg_val(3);
    constexpr auto x_args = TensorAccessorArgs<4>();
    const auto x_acc = TensorAccessor(x_args, x_addr, 2048u);

    constexpr tt::CBIndex cb_in0 = tt::CBIndex::c_0;
    constexpr tt::CBIndex cb_pg = tt::CBIndex::c_2;

    uint32_t m_rows = hout * wout;
    uint32_t k_cols = cin * kh * kw;
    uint32_t n_cols = cout;
    if (m_rows == 0u || k_cols == 0u || n_cols == 0u) {
        return;
    }

    const uint32_t mt = (m_rows + 31u) >> 5;
    const uint32_t kt = (k_cols + 31u) >> 5;
    const uint32_t nt = (n_cols + 31u) >> 5;
    const uint32_t hw_in = hin * win;
    const uint32_t kk = kh * kw;

    const uint32_t total_m_blks = (mt + mh - 1u) / mh;
    const uint32_t total_n_blks = (nt + sub_w - 1u) / sub_w;
    const uint32_t max_m_blks = (total_m_blks + gy - 1u) / gy;
    const uint32_t max_n_blks = (total_n_blks + gx - 1u) / gx;

    const uint32_t base_m = total_m_blks / gy;
    const uint32_t rem_m = total_m_blks % gy;
    const uint32_t m_blk_start = cy * base_m + ((cy < rem_m) ? cy : rem_m);
    const uint32_t m_blk_cnt = base_m + ((cy < rem_m) ? 1u : 0u);

    const uint32_t a_blk = mh * block_k;
    const uint32_t a_bytes = a_blk * 2048u;

    const uint32_t sender_sem_addr = get_semaphore(sender_sem_id);
    const uint32_t recv_sem_addr = get_semaphore(recv_sem_id);
    const uint32_t valid_sem_addr = get_semaphore(valid_sem_id);
    volatile tt_l1_ptr uint32_t* sender_sem_ptr = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(sender_sem_addr);
    volatile tt_l1_ptr uint32_t* recv_sem_ptr = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(recv_sem_addr);
    const uint64_t sender_sem_noc = get_noc_addr(sender_x, sender_y, sender_sem_addr);
    const uint64_t recv_sem_mcast = get_noc_multicast_addr(mx0, my0, mx1, my1, recv_sem_addr);

    BhPageCache pc{get_write_ptr(cb_pg), 0xFFFFFFFFu};

    for (uint32_t mi = 0u; mi < max_m_blks; ++mi) {
        bool active_m = (mi < m_blk_cnt);
        uint32_t tm0 = (m_blk_start + mi) * mh;
        for (uint32_t ni = 0u; ni < max_n_blks; ++ni) {
            for (uint32_t k0 = 0u; k0 < kt; k0 += block_k) {
                uint32_t cur_k = (k0 + block_k <= kt) ? block_k : (kt - k0);
                cb_reserve_back(cb_in0, a_blk);
                if constexpr (is_sender != 0u) {
                    uint32_t l1_a = get_write_ptr(cb_in0);
                    if (active_m) {
                        for (uint32_t hi = 0u; hi < mh; ++hi) {
                            uint32_t p_base = (tm0 + hi) << 5;
                            for (uint32_t ki = 0u; ki < block_k; ++ki) {
                                uint32_t tile_addr = l1_a + (hi * block_k + ki) * 2048u;
                                bh_zero_l1_u32(tile_addr, 512u);
                                if (ki >= cur_k || p_base >= m_rows) continue;
                                uint32_t c_base = (k0 + ki) << 5;
                                uint32_t c_lim = (c_base + 32u <= k_cols) ? 32u : (k_cols - c_base);
                                uint32_t p_lim = (p_base + 32u <= m_rows) ? 32u : (m_rows - p_base);
                                uint16_t* dst16 = reinterpret_cast<uint16_t*>(tile_addr);
                                for (uint32_t c = 0u; c < c_lim; ++c) {
                                    uint32_t k_idx = c_base + c;
                                    uint32_t ic = k_idx / kk;
                                    uint32_t rem = k_idx - ic * kk;
                                    uint32_t ky = rem / kw;
                                    uint32_t kx = rem - ky * kw;
                                    uint32_t ch_base = x_elem_off + ic * hw_in;
                                    for (uint32_t p = 0u; p < p_lim; ++p) {
                                        uint32_t gp = p_base + p;
                                        uint32_t oy = gp / wout;
                                        uint32_t ox = gp - oy * wout;
                                        int32_t iy = static_cast<int32_t>(oy * stride + ky) - static_cast<int32_t>(pad);
                                        int32_t ix = static_cast<int32_t>(ox * stride + kx) - static_cast<int32_t>(pad);
                                        if (iy >= 0 && iy < static_cast<int32_t>(hin) && ix >= 0 && ix < static_cast<int32_t>(win)) {
                                            float v = bh_read_f32_elem(x_acc, ch_base + static_cast<uint32_t>(iy) * win + static_cast<uint32_t>(ix), pc);
                                            dst16[bh_tile_off(p, c)] = bh_f32_to_bf16(v);
                                        }
                                    }
                                }
                            }
                        }
                    }
                    if (n_dests > 0u) {
                        noc_semaphore_wait(sender_sem_ptr, n_dests);
                        noc_semaphore_set(sender_sem_ptr, 0u);
                        uint64_t dst_mcast = get_noc_multicast_addr(mx0, my0, mx1, my1, l1_a);
                        noc_async_write_multicast(l1_a, dst_mcast, a_bytes, n_dests);
                        noc_semaphore_set_multicast(valid_sem_addr, recv_sem_mcast, n_dests);
                        noc_async_writes_flushed();
                    }
                    cb_push_back(cb_in0, a_blk);
                } else {
                    noc_semaphore_set(recv_sem_ptr, 0u);
                    noc_semaphore_inc(sender_sem_noc, 1u);
                    noc_semaphore_wait(recv_sem_ptr, 1u);
                    cb_push_back(cb_in0, a_blk);
                }
            }
        }
    }
    (void)cx;
}
