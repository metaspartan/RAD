#include <cstdint>
#include "api/dataflow/dataflow_api.h"

namespace {

FORCE_INLINE void l1_fence_dml_r(uint32_t addr) {
    const uint32_t v = *reinterpret_cast<const volatile uint32_t*>(addr);
    asm volatile("addi zero, %0, 0" :: "r"(v) : "memory");
}

FORCE_INLINE void bh_dml_mcast_write(uint32_t src, uint64_t dst, uint32_t bytes, uint32_t dests) {
    ncrisc_noc_fast_write_any_len<noc_mode>(
        noc_index, write_cmd_buf, src, dst, bytes,
        NOC_MULTICAST_WRITE_VC, true, false, dests, false
    );
}

FORCE_INLINE void bh_dml_mcast_flag(uint32_t src, uint64_t dst, uint32_t dests) {
    ncrisc_noc_fast_write_any_len<noc_mode>(
        noc_index, write_reg_cmd_buf, src, dst, 4u,
        NOC_MULTICAST_WRITE_VC, true, false, dests, false
    );
}

template <uint32_t TALL>
FORCE_INLINE void read_bf16_32_to_tall_dml(uint64_t src_noc, uint32_t dst) {
    if constexpr (TALL == 32u) {
        noc_async_read_one_packet(src_noc, dst, 2048u);
    } else if constexpr (TALL == 16u) {
        noc_async_read_one_packet(src_noc, dst, 1024u);
    } else {
        noc_async_read_one_packet(src_noc, dst, 256u);
        noc_async_read_one_packet(src_noc + 512u, dst + 256u, 256u);
    }
}

template <uint32_t A_MCAST, uint32_t CB_W_SLOTS, uint32_t TALL>
static inline void run_reader_ds_mm_l1() {
    static_assert(CB_W_SLOTS >= 2u && CB_W_SLOTS <= 8u && ((CB_W_SLOTS & (CB_W_SLOTS - 1u)) == 0u));
    static_assert(TALL == 8u || TALL == 16u || TALL == 32u);
    constexpr uint32_t SLOT_MASK = CB_W_SLOTS - 1u;
    constexpr uint32_t X_SHIFT = (TALL == 32u) ? 11u : ((TALL == 16u) ? 10u : 9u);

    uint32_t a_addr = get_arg_val<uint32_t>(0);
    uint32_t b_addr = get_arg_val<uint32_t>(1);
    uint32_t kt = get_arg_val<uint32_t>(2);
    uint32_t start_n = get_arg_val<uint32_t>(3);
    uint32_t n_tiles = get_arg_val<uint32_t>(4);
    uint32_t sub_w = get_arg_val<uint32_t>(5);
    uint32_t block_k = get_arg_val<uint32_t>(6);
    uint32_t nt_total = get_arg_val<uint32_t>(7);

    if (n_tiles == 0u || kt == 0u) {
        return;
    }

    constexpr tt::CBIndex cb_in0 = tt::CBIndex::c_0;
    constexpr tt::CBIndex cb_w0 = tt::CBIndex::c_1;

    const uint32_t b_tile_bytes = get_tile_size(cb_w0);
    constexpr auto a_args = TensorAccessorArgs<3u>();
    constexpr auto b_args = TensorAccessorArgs<a_args.next_compile_time_args_offset()>();
    const auto a_acc = TensorAccessor(a_args, a_addr, 2048u);
    const auto b_acc = TensorAccessor(b_args, b_addr, b_tile_bytes);

    const uint32_t slot_tiles = block_k * sub_w;
    const uint32_t slot_bytes = slot_tiles * b_tile_bytes;

    cb_reserve_back(cb_in0, kt);
    const uint32_t l1_a_base = get_write_ptr(cb_in0);
    const uint32_t a_bytes = kt << X_SHIFT;

    uint32_t recv_sem_addr = 0u;
    volatile tt_l1_ptr uint32_t* recv_sem_ptr = nullptr;
    bool a_pushed = false;

    if constexpr (A_MCAST == 0u) {
        for (uint32_t ki = 0u; ki < kt; ++ki) {
            read_bf16_32_to_tall_dml<TALL>(a_acc.get_noc_addr(ki), l1_a_base + (ki << X_SHIFT));
        }
        noc_async_read_barrier();
        cb_push_back(cb_in0, kt);
        a_pushed = true;
    } else if constexpr (A_MCAST == 1u) {
        uint32_t sender_sem_id = get_arg_val<uint32_t>(8);
        uint32_t recv_sem_id = get_arg_val<uint32_t>(9);
        uint32_t valid_sem_id = get_arg_val<uint32_t>(10);
        uint32_t n_dests_total = get_arg_val<uint32_t>(11);
        uint32_t n_rects = get_arg_val<uint32_t>(12);

        uint32_t sender_sem_addr = get_semaphore(sender_sem_id);
        recv_sem_addr = get_semaphore(recv_sem_id);
        uint32_t valid_sem_addr = get_semaphore(valid_sem_id);
        volatile tt_l1_ptr uint32_t* sender_sem_ptr = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(sender_sem_addr);

        for (uint32_t ki = 0u; ki < kt; ++ki) {
            read_bf16_32_to_tall_dml<TALL>(a_acc.get_noc_addr(ki), l1_a_base + (ki << X_SHIFT));
        }
        noc_async_read_barrier();

        if (n_dests_total > 0u && n_rects > 0u) {
            noc_semaphore_wait(sender_sem_ptr, n_dests_total);
            noc_semaphore_set(sender_sem_ptr, 0u);
            l1_fence_dml_r(sender_sem_addr);

            for (uint32_t ri = 0u; ri < n_rects; ++ri) {
                uint32_t base_arg = 13u + ri * 5u;
                uint32_t rx0 = get_arg_val<uint32_t>(base_arg + 0u);
                uint32_t ry0 = get_arg_val<uint32_t>(base_arg + 1u);
                uint32_t rx1 = get_arg_val<uint32_t>(base_arg + 2u);
                uint32_t ry1 = get_arg_val<uint32_t>(base_arg + 3u);
                uint32_t nd = get_arg_val<uint32_t>(base_arg + 4u);
                if (nd == 0u) {
                    continue;
                }
                if (nd == 1u) {
                    uint32_t off = 0u;
                    while (off < a_bytes) {
                        uint32_t chk = a_bytes - off;
                        if (chk > NOC_MAX_BURST_SIZE) {
                            chk = NOC_MAX_BURST_SIZE;
                        }
                        noc_async_write_one_packet(l1_a_base + off, get_noc_addr(rx0, ry0, l1_a_base + off), chk);
                        off += chk;
                    }
                } else {
                    uint32_t off = 0u;
                    while (off < a_bytes) {
                        uint32_t chk = a_bytes - off;
                        if (chk > NOC_MAX_BURST_SIZE) {
                            chk = NOC_MAX_BURST_SIZE;
                        }
                        bh_dml_mcast_write(
                            l1_a_base + off,
                            get_noc_multicast_addr(rx0, ry0, rx1, ry1, l1_a_base + off),
                            chk,
                            nd);
                        off += chk;
                    }
                }
            }
            noc_async_write_barrier();

            for (uint32_t ri = 0u; ri < n_rects; ++ri) {
                uint32_t base_arg = 13u + ri * 5u;
                uint32_t rx0 = get_arg_val<uint32_t>(base_arg + 0u);
                uint32_t ry0 = get_arg_val<uint32_t>(base_arg + 1u);
                uint32_t rx1 = get_arg_val<uint32_t>(base_arg + 2u);
                uint32_t ry1 = get_arg_val<uint32_t>(base_arg + 3u);
                uint32_t nd = get_arg_val<uint32_t>(base_arg + 4u);
                if (nd == 0u) {
                    continue;
                }
                if (nd == 1u) {
                    noc_semaphore_inc(get_noc_addr(rx0, ry0, recv_sem_addr), 1u);
                } else {
                    bh_dml_mcast_flag(
                        valid_sem_addr,
                        get_noc_multicast_addr(rx0, ry0, rx1, ry1, recv_sem_addr),
                        nd);
                }
            }
            noc_async_write_barrier();
            noc_async_atomic_barrier();
        }
        cb_push_back(cb_in0, kt);
        a_pushed = true;
    } else {
        uint32_t sender_sem_id = get_arg_val<uint32_t>(8);
        uint32_t recv_sem_id = get_arg_val<uint32_t>(9);
        uint32_t sender_x = get_arg_val<uint32_t>(10);
        uint32_t sender_y = get_arg_val<uint32_t>(11);

        uint32_t sender_sem_addr = get_semaphore(sender_sem_id);
        recv_sem_addr = get_semaphore(recv_sem_id);
        recv_sem_ptr = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(recv_sem_addr);

        noc_semaphore_set(recv_sem_ptr, 0u);
        l1_fence_dml_r(recv_sem_addr);
        noc_semaphore_inc(get_noc_addr(sender_x, sender_y, sender_sem_addr), 1u);
        noc_async_atomic_barrier();
    }

    auto poll_a = [&]() {
        if constexpr (A_MCAST == 2u) {
            if (!a_pushed) {
                invalidate_l1_cache();
                if (*recv_sem_ptr != 0u) {
                    noc_semaphore_set(recv_sem_ptr, 0u);
                    l1_fence_dml_r(recv_sem_addr);
                    cb_push_back(cb_in0, kt);
                    a_pushed = true;
                }
            }
        }
    };

    const uint32_t w_base = get_write_ptr(cb_w0);
    uint32_t started = 0u;
    uint32_t handed = 0u;
    uint32_t slot = 0u;
    const uint32_t k_step = block_k << 1;

    for (uint32_t ni = 0u; ni < n_tiles; ni += sub_w) {
        uint32_t cur_w = (ni + sub_w <= n_tiles) ? sub_w : (n_tiles - ni);
        uint32_t n_base = start_n + ni;
        for (uint32_t k0 = 0u; k0 < kt; k0 += k_step) {
            uint32_t cur_k = (k0 + block_k <= kt) ? block_k : (kt - k0);
            while ((started - handed) >= CB_W_SLOTS ||
                   !cb_pages_reservable_at_back(cb_w0, (started - handed + 1u) * slot_tiles)) {
                poll_a();
                if (handed < started && noc_cmd_buf_ready(noc_index, read_cmd_buf) &&
                    ncrisc_noc_read_with_transaction_id_flushed(noc_index, 1u + (handed & SLOT_MASK))) {
                    cb_push_back(cb_w0, slot_tiles);
                    ++handed;
                }
            }
            poll_a();
            while (!noc_cmd_buf_ready(noc_index, read_cmd_buf)) {
                poll_a();
            }
            uint32_t dst = w_base + slot * slot_bytes;
            noc_async_read_set_trid(1u + (started & SLOT_MASK));
            for (uint32_t ki = 0u; ki < cur_k; ++ki) {
                uint32_t row = (k0 + ki) * nt_total + n_base;
                for (uint32_t wi = 0u; wi < cur_w; ++wi) {
                    noc_async_read_one_packet(b_acc.get_noc_addr(row + wi), dst, b_tile_bytes);
                    dst += b_tile_bytes;
                }
            }
            slot = (slot + 1u) & SLOT_MASK;
            ++started;
        }
    }

    while (handed < started || !a_pushed) {
        poll_a();
        if (handed < started && noc_cmd_buf_ready(noc_index, read_cmd_buf) &&
            ncrisc_noc_read_with_transaction_id_flushed(noc_index, 1u + (handed & SLOT_MASK))) {
            cb_push_back(cb_w0, slot_tiles);
            ++handed;
        }
    }

    noc_async_read_barrier();
    while (!noc_cmd_buf_ready(noc_index, read_cmd_buf)) {
    }
    noc_async_read_set_trid(0u);
    noc_async_write_barrier();
    noc_async_atomic_barrier();
}

}

void kernel_main() {
    constexpr uint32_t a_mcast = get_compile_time_arg_val(0);
    constexpr uint32_t cb_w_slots = get_compile_time_arg_val(1);
    constexpr uint32_t tall = get_compile_time_arg_val(2);
    run_reader_ds_mm_l1<a_mcast, cb_w_slots, tall>();
}
