#include <cstdint>
#include "api/dataflow/dataflow_api.h"

namespace {

FORCE_INLINE void l1_fence_r(uint32_t addr) {
    const uint32_t v = *reinterpret_cast<const volatile uint32_t*>(addr);
    asm volatile("addi zero, %0, 0" :: "r"(v) : "memory");
}

FORCE_INLINE void bh_mcast_write(uint32_t src, uint64_t dst, uint32_t bytes, uint32_t dests) {
    uint32_t off = 0u;
    while (off < bytes) {
        uint32_t chk = bytes - off;
        if (chk > NOC_MAX_BURST_SIZE) {
            chk = NOC_MAX_BURST_SIZE;
        }
        ncrisc_noc_fast_write_any_len<noc_mode>(
            noc_index, write_cmd_buf, src + off, dst + off, chk,
            NOC_MULTICAST_WRITE_VC, true, false, dests, false
        );
        off += chk;
    }
}

FORCE_INLINE void bh_mcast_flag(uint32_t src, uint64_t dst, uint32_t dests) {
    ncrisc_noc_fast_write_any_len<noc_mode>(
        noc_index, write_reg_cmd_buf, src, dst, 4u,
        NOC_MULTICAST_WRITE_VC, true, false, dests, false
    );
}

FORCE_INLINE void read_bf16_32_to_8(uint64_t src_noc, uint32_t dst_512) {
    noc_async_read_one_packet(src_noc, dst_512, 256u);
    noc_async_read_one_packet(src_noc + 512u, dst_512 + 256u, 256u);
}

template <uint32_t IS_L1, typename BAcc>
FORCE_INLINE void issue_b_chunk(
    const BAcc& b_acc,
    uint32_t b_addr,
    uint32_t bank_id,
    uint32_t& boff,
    uint32_t b_tile_bytes,
    uint32_t b_start_tile,
    uint32_t nt_total,
    uint32_t start_n,
    uint32_t ni,
    uint32_t k0,
    uint32_t cur_k,
    uint32_t cur_w,
    uint32_t dst) {
    if constexpr (IS_L1 == 0u) {
        uint32_t bytes = cur_k * cur_w * b_tile_bytes;
        uint64_t b_noc = get_noc_addr_from_bank_id<true>(bank_id, b_addr + boff);
        noc_async_read(b_noc, dst, bytes);
        boff += bytes;
    } else {
        uint32_t l1_b = dst;
        for (uint32_t ki = 0u; ki < cur_k; ++ki) {
            uint32_t b_row = b_start_tile + (k0 + ki) * nt_total + start_n + ni;
            for (uint32_t wi = 0u; wi < cur_w; ++wi) {
                noc_async_read_page(b_row + wi, b_acc, l1_b);
                l1_b += b_tile_bytes;
            }
        }
    }
}

template <uint32_t IS_L1, uint32_t HAS_RES, uint32_t A_MCAST, typename AAcc, typename BAcc, typename RAcc>
static inline void run_mm_bank8(
    const AAcc& a_acc,
    const BAcc& b_acc,
    const RAcc& r_acc,
    uint32_t b_addr,
    uint32_t bank_id,
    uint32_t b_bank_off,
    uint32_t kt,
    uint32_t n_tiles,
    uint32_t sub_w,
    uint32_t block_k,
    uint32_t start_n,
    uint32_t b_start_tile,
    uint32_t nt_total,
    uint32_t mx0,
    uint32_t my0,
    uint32_t mx1,
    uint32_t my1,
    uint32_t n_dests,
    uint32_t sender_x,
    uint32_t sender_y,
    uint32_t sender_sem_id,
    uint32_t recv_sem_id,
    uint32_t valid_sem_id) {
    constexpr uint32_t cb_in0 = tt::CBIndex::c_0;
    constexpr uint32_t cb_in1 = tt::CBIndex::c_1;
    constexpr uint32_t cb_res = tt::CBIndex::c_2;

    if (n_tiles == 0u || kt == 0u) {
        return;
    }

    uint32_t sender_sem_addr = 0u;
    uint32_t recv_sem_addr = 0u;
    uint32_t valid_sem_addr = 0u;
    volatile tt_l1_ptr uint32_t* sender_sem_ptr = nullptr;
    volatile tt_l1_ptr uint32_t* recv_sem_ptr = nullptr;
    uint64_t sender_sem_noc = 0ULL;
    uint64_t recv_sem_mcast = 0ULL;
    if constexpr (A_MCAST != 0u) {
        sender_sem_addr = get_semaphore(sender_sem_id);
        recv_sem_addr = get_semaphore(recv_sem_id);
        valid_sem_addr = get_semaphore(valid_sem_id);
        sender_sem_ptr = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(sender_sem_addr);
        recv_sem_ptr = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(recv_sem_addr);
        sender_sem_noc = get_noc_addr(sender_x, sender_y, sender_sem_addr);
        recv_sem_mcast = get_noc_multicast_addr(mx0, my0, mx1, my1, recv_sem_addr);
    }

    const uint32_t b_tile_bytes = get_tile_size(cb_in1);
    const uint32_t slot_tiles = block_k * sub_w;
    const uint32_t slot_bytes = slot_tiles * b_tile_bytes;
    const bool cache_a = (kt <= 256u);
    uint32_t boff = b_bank_off;

    if (cache_a) {
        cb_reserve_back(cb_in0, kt);
        uint32_t l1_a_base = get_write_ptr(cb_in0);
        if constexpr (A_MCAST == 2u) {
            noc_semaphore_set(recv_sem_ptr, 0u);
            l1_fence_r(recv_sem_addr);
            noc_semaphore_inc(sender_sem_noc, 1u);
            noc_async_atomic_barrier();
            noc_semaphore_wait(recv_sem_ptr, 1u);
            noc_semaphore_set(recv_sem_ptr, 0u);
            l1_fence_r(recv_sem_addr);
        } else {
            uint32_t l1_a = l1_a_base;
            for (uint32_t ki = 0u; ki < kt; ++ki) {
                read_bf16_32_to_8(a_acc.get_noc_addr(ki), l1_a);
                l1_a += 512u;
            }
            noc_async_read_barrier();
            if constexpr (A_MCAST == 1u) {
                if (n_dests > 0u) {
                    noc_semaphore_wait(sender_sem_ptr, n_dests);
                    noc_semaphore_set(sender_sem_ptr, 0u);
                    l1_fence_r(sender_sem_addr);
                    bh_mcast_write(
                        l1_a_base,
                        get_noc_multicast_addr(mx0, my0, mx1, my1, l1_a_base),
                        kt << 9,
                        n_dests);
                    noc_async_write_barrier();
                    bh_mcast_flag(valid_sem_addr, recv_sem_mcast, n_dests);
                    noc_async_writes_flushed();
                }
            }
        }
        cb_push_back(cb_in0, kt);

        const uint32_t w_base = get_write_ptr(cb_in1);
        uint32_t cb1_bufs = 1u;
        while (cb1_bufs < 16u && cb_pages_reservable_at_back(cb_in1, (cb1_bufs + 1u) * slot_tiles)) {
            ++cb1_bufs;
        }
        const uint32_t window = (cb1_bufs < 11u) ? cb1_bufs : 11u;

        if constexpr (HAS_RES == 0u) {
            uint32_t ni = 0u;
            uint32_t k0 = 0u;
            uint32_t slot = 0u;
            uint32_t started = 0u;
            uint32_t handed = 0u;
            while (ni < n_tiles || handed < started) {
                bool ready = noc_cmd_buf_ready(noc_index, read_cmd_buf);
                if (ready && handed < started &&
                    ncrisc_noc_read_with_transaction_id_flushed(noc_index, 1u + (handed % 12u))) {
                    cb_push_back(cb_in1, slot_tiles);
                    ++handed;
                }
                if (ni < n_tiles && ready && (started - handed) < window &&
                    cb_pages_reservable_at_back(cb_in1, (started - handed + 1u) * slot_tiles)) {
                    uint32_t cur_w = (ni + sub_w <= n_tiles) ? sub_w : (n_tiles - ni);
                    uint32_t cur_k = (k0 + block_k <= kt) ? block_k : (kt - k0);
                    uint32_t dst = w_base + slot * slot_bytes;
                    noc_async_read_set_trid(1u + (started % 12u));
                    issue_b_chunk<IS_L1>(b_acc, b_addr, bank_id, boff, b_tile_bytes, b_start_tile, nt_total, start_n, ni, k0, cur_k, cur_w, dst);
                    ++slot;
                    if (slot == cb1_bufs) {
                        slot = 0u;
                    }
                    ++started;
                    k0 += block_k;
                    if (k0 >= kt) {
                        k0 = 0u;
                        ni += sub_w;
                    }
                }
            }
            noc_async_read_set_trid(0u);
        } else {
            uint32_t slot = 0u;
            uint32_t started = 0u;
            uint32_t handed = 0u;
            for (uint32_t ni = 0u; ni < n_tiles; ni += sub_w) {
                uint32_t cur_w = (ni + sub_w <= n_tiles) ? sub_w : (n_tiles - ni);
                while (!cb_pages_reservable_at_back(cb_res, sub_w)) {
                    if (handed < started && noc_cmd_buf_ready(noc_index, read_cmd_buf) &&
                        ncrisc_noc_read_with_transaction_id_flushed(noc_index, 1u + (handed % 12u))) {
                        cb_push_back(cb_in1, slot_tiles);
                        ++handed;
                    }
                }
                while (!noc_cmd_buf_ready(noc_index, read_cmd_buf)) {
                }
                uint32_t l1_r = get_write_ptr(cb_res);
                noc_async_read_set_trid(13u);
                for (uint32_t wi = 0u; wi < cur_w; ++wi) {
                    read_bf16_32_to_8(r_acc.get_noc_addr(start_n + ni + wi), l1_r);
                    l1_r += 512u;
                }
                bool res_pushed = false;
                uint32_t k0 = 0u;
                while (k0 < kt || !res_pushed) {
                    bool ready = noc_cmd_buf_ready(noc_index, read_cmd_buf);
                    if (ready && handed < started &&
                        ncrisc_noc_read_with_transaction_id_flushed(noc_index, 1u + (handed % 12u))) {
                        cb_push_back(cb_in1, slot_tiles);
                        ++handed;
                    }
                    if (!res_pushed && ready &&
                        ncrisc_noc_read_with_transaction_id_flushed(noc_index, 13u)) {
                        cb_push_back(cb_res, sub_w);
                        res_pushed = true;
                    }
                    if (k0 < kt && ready && (started - handed) < window &&
                        cb_pages_reservable_at_back(cb_in1, (started - handed + 1u) * slot_tiles)) {
                        uint32_t cur_k = (k0 + block_k <= kt) ? block_k : (kt - k0);
                        uint32_t dst = w_base + slot * slot_bytes;
                        noc_async_read_set_trid(1u + (started % 12u));
                        issue_b_chunk<IS_L1>(b_acc, b_addr, bank_id, boff, b_tile_bytes, b_start_tile, nt_total, start_n, ni, k0, cur_k, cur_w, dst);
                        ++slot;
                        if (slot == cb1_bufs) {
                            slot = 0u;
                        }
                        ++started;
                        k0 += block_k;
                    }
                }
            }
            while (handed < started) {
                if (noc_cmd_buf_ready(noc_index, read_cmd_buf) &&
                    ncrisc_noc_read_with_transaction_id_flushed(noc_index, 1u + (handed % 12u))) {
                    cb_push_back(cb_in1, slot_tiles);
                    ++handed;
                }
            }
            noc_async_read_set_trid(0u);
        }
    } else {
        for (uint32_t ni = 0u; ni < n_tiles; ni += sub_w) {
            uint32_t cur_w = (ni + sub_w <= n_tiles) ? sub_w : (n_tiles - ni);
            if constexpr (HAS_RES != 0u) {
                cb_reserve_back(cb_res, sub_w);
                uint32_t l1_r = get_write_ptr(cb_res);
                for (uint32_t wi = 0u; wi < cur_w; ++wi) {
                    read_bf16_32_to_8(r_acc.get_noc_addr(start_n + ni + wi), l1_r);
                    l1_r += 512u;
                }
            }
            for (uint32_t k0 = 0u; k0 < kt; k0 += block_k) {
                uint32_t cur_k = (k0 + block_k <= kt) ? block_k : (kt - k0);
                cb_reserve_back(cb_in0, block_k);
                cb_reserve_back(cb_in1, slot_tiles);
                uint32_t l1_a_base = get_write_ptr(cb_in0);
                uint32_t l1_b = get_write_ptr(cb_in1);
                issue_b_chunk<IS_L1>(b_acc, b_addr, bank_id, boff, b_tile_bytes, b_start_tile, nt_total, start_n, ni, k0, cur_k, cur_w, l1_b);
                if constexpr (A_MCAST == 2u) {
                    noc_semaphore_set(recv_sem_ptr, 0u);
                    l1_fence_r(recv_sem_addr);
                    noc_semaphore_inc(sender_sem_noc, 1u);
                    noc_async_atomic_barrier();
                    noc_semaphore_wait(recv_sem_ptr, 1u);
                    noc_semaphore_set(recv_sem_ptr, 0u);
                    l1_fence_r(recv_sem_addr);
                    noc_async_read_barrier();
                } else {
                    uint32_t l1_a = l1_a_base;
                    for (uint32_t ki = 0u; ki < cur_k; ++ki) {
                        read_bf16_32_to_8(a_acc.get_noc_addr(k0 + ki), l1_a);
                        l1_a += 512u;
                    }
                    noc_async_read_barrier();
                    if constexpr (A_MCAST == 1u) {
                        if (n_dests > 0u) {
                            noc_semaphore_wait(sender_sem_ptr, n_dests);
                            noc_semaphore_set(sender_sem_ptr, 0u);
                            l1_fence_r(sender_sem_addr);
                            bh_mcast_write(
                                l1_a_base,
                                get_noc_multicast_addr(mx0, my0, mx1, my1, l1_a_base),
                                cur_k << 9,
                                n_dests);
                            noc_async_write_barrier();
                            bh_mcast_flag(valid_sem_addr, recv_sem_mcast, n_dests);
                            noc_async_writes_flushed();
                        }
                    }
                }
                if constexpr (HAS_RES != 0u) {
                    if (k0 == 0u) {
                        cb_push_back(cb_res, sub_w);
                    }
                }
                cb_push_back(cb_in0, block_k);
                cb_push_back(cb_in1, slot_tiles);
            }
        }
    }

    noc_async_read_barrier();
    noc_async_write_barrier();
    noc_async_atomic_barrier();
}

template <uint32_t IS_L1, uint32_t HAS_RES, uint32_t A_MCAST, uint32_t A_OFF>
static FORCE_INLINE void dispatch_mm_bank8(
    uint32_t a_addr,
    uint32_t b_addr,
    uint32_t bank_id,
    uint32_t b_bank_off,
    uint32_t kt,
    uint32_t n_tiles,
    uint32_t sub_w,
    uint32_t block_k,
    uint32_t res_addr,
    uint32_t start_n,
    uint32_t b_start_tile,
    uint32_t nt_total,
    uint32_t mx0,
    uint32_t my0,
    uint32_t mx1,
    uint32_t my1,
    uint32_t n_dests,
    uint32_t sender_x,
    uint32_t sender_y,
    uint32_t sender_sem_id,
    uint32_t recv_sem_id,
    uint32_t valid_sem_id) {
    constexpr auto a_args = TensorAccessorArgs<A_OFF>();
    const auto a_acc = TensorAccessor(a_args, a_addr, 2048u);
    if constexpr (IS_L1 == 0u && HAS_RES == 0u) {
        uint32_t dummy = 0u;
        run_mm_bank8<0u, 0u, A_MCAST>(a_acc, dummy, dummy, b_addr, bank_id, b_bank_off, kt, n_tiles, sub_w, block_k, start_n, b_start_tile, nt_total, mx0, my0, mx1, my1, n_dests, sender_x, sender_y, sender_sem_id, recv_sem_id, valid_sem_id);
    } else if constexpr (IS_L1 == 0u && HAS_RES != 0u) {
        constexpr auto r_args = TensorAccessorArgs<a_args.next_compile_time_args_offset()>();
        const auto r_acc = TensorAccessor(r_args, res_addr, 2048u);
        uint32_t dummy = 0u;
        run_mm_bank8<0u, 1u, A_MCAST>(a_acc, dummy, r_acc, b_addr, bank_id, b_bank_off, kt, n_tiles, sub_w, block_k, start_n, b_start_tile, nt_total, mx0, my0, mx1, my1, n_dests, sender_x, sender_y, sender_sem_id, recv_sem_id, valid_sem_id);
    } else if constexpr (IS_L1 != 0u && HAS_RES == 0u) {
        constexpr auto b_args = TensorAccessorArgs<a_args.next_compile_time_args_offset()>();
        const auto b_acc = TensorAccessor(b_args, b_addr, get_tile_size(tt::CBIndex::c_1));
        uint32_t dummy = 0u;
        run_mm_bank8<1u, 0u, A_MCAST>(a_acc, b_acc, dummy, b_addr, bank_id, b_bank_off, kt, n_tiles, sub_w, block_k, start_n, b_start_tile, nt_total, mx0, my0, mx1, my1, n_dests, sender_x, sender_y, sender_sem_id, recv_sem_id, valid_sem_id);
    } else {
        constexpr auto b_args = TensorAccessorArgs<a_args.next_compile_time_args_offset()>();
        const auto b_acc = TensorAccessor(b_args, b_addr, get_tile_size(tt::CBIndex::c_1));
        constexpr auto r_args = TensorAccessorArgs<b_args.next_compile_time_args_offset()>();
        const auto r_acc = TensorAccessor(r_args, res_addr, 2048u);
        run_mm_bank8<1u, 1u, A_MCAST>(a_acc, b_acc, r_acc, b_addr, bank_id, b_bank_off, kt, n_tiles, sub_w, block_k, start_n, b_start_tile, nt_total, mx0, my0, mx1, my1, n_dests, sender_x, sender_y, sender_sem_id, recv_sem_id, valid_sem_id);
    }
}

}

void kernel_main() {
    uint32_t a_addr = get_arg_val<uint32_t>(0);
    uint32_t b_addr = get_arg_val<uint32_t>(1);
    uint32_t bank_id = get_arg_val<uint32_t>(2);
    uint32_t b_bank_off = get_arg_val<uint32_t>(3);
    uint32_t kt = get_arg_val<uint32_t>(4);
    uint32_t n_tiles = get_arg_val<uint32_t>(5);
    uint32_t sub_w = get_arg_val<uint32_t>(6);
    uint32_t block_k = get_arg_val<uint32_t>(7);
    uint32_t res_addr = get_arg_val<uint32_t>(8);
    uint32_t start_n = get_arg_val<uint32_t>(9);
    uint32_t b_start_tile = get_arg_val<uint32_t>(10);
    uint32_t nt_total = get_arg_val<uint32_t>(11);

    constexpr uint32_t is_l1 = get_compile_time_arg_val(0);
    constexpr uint32_t has_res = get_compile_time_arg_val(1);
    constexpr uint32_t a_mcast = get_compile_time_arg_val(2);

    uint32_t mx0 = 0u, my0 = 0u, mx1 = 0u, my1 = 0u, n_dests = 0u;
    uint32_t sender_x = 0u, sender_y = 0u, sender_sem_id = 0u, recv_sem_id = 0u, valid_sem_id = 0u;
    if constexpr (a_mcast != 0u) {
        mx0 = get_arg_val<uint32_t>(12);
        my0 = get_arg_val<uint32_t>(13);
        mx1 = get_arg_val<uint32_t>(14);
        my1 = get_arg_val<uint32_t>(15);
        n_dests = get_arg_val<uint32_t>(16);
        sender_x = get_arg_val<uint32_t>(17);
        sender_y = get_arg_val<uint32_t>(18);
        sender_sem_id = get_arg_val<uint32_t>(19);
        recv_sem_id = get_arg_val<uint32_t>(20);
        valid_sem_id = get_arg_val<uint32_t>(21);
    }
    dispatch_mm_bank8<is_l1, has_res, a_mcast, 3u>(a_addr, b_addr, bank_id, b_bank_off, kt, n_tiles, sub_w, block_k, res_addr, start_n, b_start_tile, nt_total, mx0, my0, mx1, my1, n_dests, sender_x, sender_y, sender_sem_id, recv_sem_id, valid_sem_id);
}
