#include <cstdint>
#include "api/dataflow/dataflow_api.h"

namespace {

constexpr uint32_t K_HEAP = 58u;

FORCE_INLINE void qw_w_fence(uint32_t addr) {
    const uint32_t v = *reinterpret_cast<const volatile uint32_t*>(addr);
    asm volatile("addi zero, %0, 0" :: "r"(v) : "memory");
}

FORCE_INLINE uint64_t qw_core_noc_addr(uint32_t xy, uint32_t l1_addr) {
    return get_noc_addr(xy >> 8, xy & 0xFFu, l1_addr);
}

FORCE_INLINE void heap_push_top58(uint16_t* h_sc, uint16_t* h_blk, uint32_t& h_sz, uint16_t sc, uint16_t blk) {
    if (h_sz < K_HEAP) {
        uint32_t pos = h_sz++;
        while (pos > 0u) {
            uint32_t par = (pos - 1u) >> 1;
            if (h_sc[par] <= sc) {
                break;
            }
            h_sc[pos] = h_sc[par];
            h_blk[pos] = h_blk[par];
            pos = par;
        }
        h_sc[pos] = sc;
        h_blk[pos] = blk;
    } else if (sc > h_sc[0]) {
        uint32_t pos = 0u;
        for (;;) {
            uint32_t l = (pos << 1) + 1u;
            if (l >= K_HEAP) {
                break;
            }
            uint32_t r = l + 1u;
            uint32_t sm = (r < K_HEAP && h_sc[r] < h_sc[l]) ? r : l;
            if (sc <= h_sc[sm]) {
                break;
            }
            h_sc[pos] = h_sc[sm];
            h_blk[pos] = h_blk[sm];
            pos = sm;
        }
        h_sc[pos] = sc;
        h_blk[pos] = blk;
    }
}

template <uint32_t MODE>
static inline void run_qsa_wide_writer() {
    if constexpr (MODE == 0u) {
        constexpr auto s_out_args = TensorAccessorArgs<1>();
        const uint32_t out_addr = get_common_arg_val<uint32_t>(0);
        const uint32_t mt_rt = get_common_arg_val<uint32_t>(1);
        const uint32_t rect_w = get_common_arg_val<uint32_t>(2);
        const uint32_t n_active = get_common_arg_val<uint32_t>(3);

        const uint32_t cid = get_absolute_logical_y() * rect_w + get_absolute_logical_x();
        if (cid >= n_active) {
            return;
        }
        const uint32_t n_jobs = mt_rt * 4u;
        const uint32_t base_j = n_jobs / n_active;
        const uint32_t rem_j = n_jobs % n_active;
        const uint32_t job_start = cid * base_j + ((cid < rem_j) ? cid : rem_j);
        const uint32_t job_cnt = base_j + ((cid < rem_j) ? 1u : 0u);
        if (job_cnt == 0u) {
            return;
        }

        constexpr tt::CBIndex cb_out = tt::CBIndex::c_16;
        const uint32_t o_tb = get_tile_size(cb_out);
        const auto s_out = TensorAccessor(s_out_args, out_addr, o_tb);

        for (uint32_t j = job_start; j < job_start + job_cnt; ++j) {
            const uint32_t tm = j >> 2;
            const uint32_t ih = j & 3u;
            cb_wait_front(cb_out, 4u);
            const uint32_t l_o = get_read_ptr(cb_out);
            const uint32_t base = tm * 16u + ih * 4u;
            for (uint32_t d = 0u; d < 4u; ++d) {
                noc_async_write_page(base + d, s_out, l_o + d * o_tb);
            }
            noc_async_writes_flushed();
            cb_pop_front(cb_out, 4u);
        }
        noc_async_write_barrier();
    } else if constexpr (MODE == 1u) {
        constexpr uint32_t n_workers = get_compile_time_arg_val(1);
        constexpr auto s_sel_args = TensorAccessorArgs<2>();

        const uint32_t sel_addr = get_common_arg_val<uint32_t>(0);
        const uint32_t gx = get_common_arg_val<uint32_t>(1);
        const uint32_t c0_xy = get_common_arg_val<uint32_t>(2);
        const uint32_t sem_gather_addr = get_semaphore(get_common_arg_val<uint32_t>(3));
        const uint32_t mt_rt = get_common_arg_val<uint32_t>(4);
        const uint32_t sem_tm_done_addr = get_semaphore(get_common_arg_val<uint32_t>(5));
        const uint32_t cid = get_absolute_logical_y() * gx + get_absolute_logical_x();

        const auto s_sel = TensorAccessor(s_sel_args, sel_addr, 256u);

        constexpr tt::CBIndex cb_meta_w = tt::CBIndex::c_5;
        constexpr tt::CBIndex cb_cand_out = tt::CBIndex::c_6;
        constexpr tt::CBIndex cb_gather = tt::CBIndex::c_7;
        constexpr tt::CBIndex cb_out = tt::CBIndex::c_16;

        const uint32_t l1_cand = get_write_ptr(cb_cand_out);
        uint16_t* cand_p = reinterpret_cast<uint16_t*>(l1_cand);
        volatile tt_l1_ptr uint32_t* sg = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(sem_gather_addr);
        volatile tt_l1_ptr uint32_t* std_p = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(sem_tm_done_addr);

        for (uint32_t tm = 0u; tm < mt_rt; ++tm) {
            cb_wait_front(cb_meta_w, 1u);
            invalidate_l1_cache();
            const volatile uint32_t* mp = reinterpret_cast<const volatile uint32_t*>(get_read_ptr(cb_meta_w));
            const uint32_t n_avail = mp[0];
            const uint32_t n_idx_blks = mp[1];
            const uint32_t ib_start = mp[2];
            const uint32_t ib_cnt = mp[3];
            cb_pop_front(cb_meta_w, 1u);

            if (n_idx_blks == 0u) {
                if (cid == 0u) {
                    cand_p[0] = 0u;
                    qw_w_fence(l1_cand);
                    noc_async_write_page(tm, s_sel, l1_cand);
                    noc_async_write_barrier();
                }
                continue;
            }

            const uint32_t n_active = (n_idx_blks < n_workers) ? n_idx_blks : n_workers;
            const uint32_t local_start = n_avail - 5u;
            uint16_t h_sc[K_HEAP];
            uint16_t h_blk[K_HEAP];
            uint32_t h_sz = 0u;

            for (uint32_t it = 0u; it < ib_cnt; ++it) {
                const uint32_t ib = ib_start + it;
                cb_wait_front(cb_out, 1u);
                invalidate_l1_cache();
                const uint16_t* tp = reinterpret_cast<const uint16_t*>(get_read_ptr(cb_out));
                uint16_t row0[32];
                for (uint32_t c = 0u; c < 16u; ++c) {
                    row0[c] = tp[c];
                    row0[16u + c] = tp[256u + c];
                }
                cb_pop_front(cb_out, 1u);

                for (uint32_t j = 0u; j < 4u; ++j) {
                    const uint32_t blk = (ib << 2) + j;
                    if (blk == 0u || blk >= local_start) {
                        continue;
                    }
                    const uint32_t gbase = j << 3;
                    uint16_t mx = 0u;
                    for (uint32_t g = 0u; g < 8u; ++g) {
                        uint16_t v = row0[gbase + g];
                        if ((v & 0x8000u) == 0u && v > mx) {
                            mx = v;
                        }
                    }
                    heap_push_top58(h_sc, h_blk, h_sz, mx, static_cast<uint16_t>(blk));
                }
            }

            if (cid != 0u) {
                if (ib_cnt > 0u) {
                    cand_p[0] = static_cast<uint16_t>(h_sz);
                    cand_p[1] = 0u;
                    for (uint32_t i = 0u; i < h_sz; ++i) {
                        cand_p[2u + (i << 1)] = h_sc[i];
                        cand_p[3u + (i << 1)] = h_blk[i];
                    }
                    qw_w_fence(l1_cand + 252u);
                    const uint32_t gather_dst = get_write_ptr(cb_gather) + (cid << 8);
                    noc_async_write(l1_cand, qw_core_noc_addr(c0_xy, gather_dst), 256u);
                    noc_async_write_barrier();
                }
                noc_semaphore_inc(qw_core_noc_addr(c0_xy, sem_gather_addr), 1u);
                noc_async_atomic_barrier();
                continue;
            }

            if constexpr (n_workers > 1u) {
                noc_semaphore_wait(sg, n_workers - 1u);
                *sg = 0u;
                qw_w_fence(sem_gather_addr);
                invalidate_l1_cache();

                const uint32_t gather_base = get_write_ptr(cb_gather);
                for (uint32_t w = 1u; w < n_active; ++w) {
                    const uint16_t* pkt = reinterpret_cast<const uint16_t*>(gather_base + (w << 8));
                    uint32_t cnt = pkt[0];
                    if (cnt > K_HEAP) {
                        cnt = K_HEAP;
                    }
                    for (uint32_t i = 0u; i < cnt; ++i) {
                        heap_push_top58(h_sc, h_blk, h_sz, pkt[2u + (i << 1)], pkt[3u + (i << 1)]);
                    }
                }
            }

            uint16_t pick[64];
            uint32_t n_pick = 0u;
            pick[n_pick++] = 0u;
            for (uint32_t i = 0u; i < h_sz; ++i) {
                pick[n_pick++] = h_blk[i];
            }
            for (uint32_t b = local_start; b < n_avail; ++b) {
                pick[n_pick++] = static_cast<uint16_t>(b);
            }
            for (uint32_t i = 1u; i < n_pick; ++i) {
                uint16_t key = pick[i];
                uint32_t j = i;
                while (j > 0u && pick[j - 1u] > key) {
                    pick[j] = pick[j - 1u];
                    --j;
                }
                pick[j] = key;
            }
            cand_p[0] = static_cast<uint16_t>(n_pick);
            for (uint32_t i = 0u; i < n_pick; ++i) {
                cand_p[1u + i] = pick[i];
            }
            qw_w_fence(l1_cand + 128u);
            noc_async_write_page(tm, s_sel, l1_cand);
            noc_async_write_barrier();

            if (tm + 1u < mt_rt) {
                *std_p = 1u;
                qw_w_fence(sem_tm_done_addr);
            }
        }
    }
}

}

void kernel_main() {
    constexpr uint32_t mode = get_compile_time_arg_val(0);
    run_qsa_wide_writer<mode>();
}
