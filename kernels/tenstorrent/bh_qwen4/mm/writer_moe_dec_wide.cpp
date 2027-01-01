#include <cstdint>
#include "api/dataflow/dataflow_api.h"
#include "../bh_qwen4_layout.hpp"

namespace {

constexpr uint32_t WIDE_CORES = 110u;
constexpr uint32_t W_TILE_BYTES = 576u;
constexpr uint32_t W_CHUNK_TILES = 16u;
constexpr uint32_t W_CHUNK_BYTES = W_CHUNK_TILES * W_TILE_BYTES;
constexpr uint32_t W_HALF_BYTES = 8u * W_TILE_BYTES;

static inline uint32_t next_zigzag_uid(uint32_t uid) {
    uint32_t pass = (uid / WIDE_CORES) + 1u;
    return (2u * pass * WIDE_CORES) - 1u - uid;
}

static inline uint32_t compute_routed_workers(uint32_t n_groups, uint32_t has_sh) {
    uint32_t r = n_groups << 3;
    if (has_sh == 0u) {
        return (r < WIDE_CORES) ? r : WIDE_CORES;
    }
    uint32_t total = 8u + r;
    if (total <= 8u) {
        return 0u;
    }
    if (total <= WIDE_CORES) {
        return total - 8u;
    }
    if (total <= (2u * WIDE_CORES - 8u)) {
        return WIDE_CORES - 8u;
    }
    if (total < 2u * WIDE_CORES) {
        return (WIDE_CORES - 8u) + (total - (2u * WIDE_CORES - 8u));
    }
    return WIDE_CORES;
}

static inline bool compute_routed_slot(uint32_t core_num, uint32_t n_groups, uint32_t has_sh, uint32_t& slot_out) {
    uint32_t r = n_groups << 3;
    if (has_sh == 0u) {
        if (core_num < r) {
            slot_out = core_num;
            return true;
        }
        return false;
    }
    uint32_t total = 8u + r;
    if (core_num >= 8u) {
        if (core_num < total) {
            slot_out = core_num - 8u;
            return true;
        }
        return false;
    }
    uint32_t second_uid = (2u * WIDE_CORES - 1u) - core_num;
    if (second_uid < total) {
        slot_out = (WIDE_CORES - 8u) + (7u - core_num);
        return true;
    }
    return false;
}

template <uint32_t TALL, uint32_t CB_W_CHUNKS, uint32_t HAS_SH, uint32_t SH_DN_RM, uint32_t SH_DN_SUB4>
static inline void run_writer_moe_dec_wide() {
    uint32_t w_gu_addr = get_arg_val<uint32_t>(0);
    uint32_t w_dn_addr = get_arg_val<uint32_t>(1);
    uint32_t sh_gu_addr = get_arg_val<uint32_t>(2);
    uint32_t sh_dn_addr = get_arg_val<uint32_t>(3);
    uint32_t moe_out_addr = get_arg_val<uint32_t>(4);
    uint32_t sh_out_addr = get_arg_val<uint32_t>(5);
    uint32_t exp_gu_stride = get_arg_val<uint32_t>(6);
    uint32_t exp_dn_stride = get_arg_val<uint32_t>(7);
    uint32_t me = get_arg_val<uint32_t>(8);
    uint32_t core_num = get_arg_val<uint32_t>(9);
    uint32_t my_x = get_arg_val<uint32_t>(10);
    uint32_t my_y = get_arg_val<uint32_t>(11);
    uint32_t sem_moe_arr_id = get_arg_val<uint32_t>(12);
    uint32_t sem_sh_arr_id = get_arg_val<uint32_t>(13);
    uint32_t sem_sh_sent_id = get_arg_val<uint32_t>(14);
    uint32_t sem_sum_rdy_id = get_arg_val<uint32_t>(15);

    uint8_t odd_red_x[32];
    uint8_t odd_red_y[32];
    for (uint32_t i = 0u; i < 16u; ++i) {
        uint32_t pk = get_arg_val<uint32_t>(16u + i);
        odd_red_x[i << 1] = static_cast<uint8_t>((pk >> 8) & 0xFFu);
        odd_red_y[i << 1] = static_cast<uint8_t>(pk & 0xFFu);
        odd_red_x[(i << 1) + 1u] = static_cast<uint8_t>((pk >> 24) & 0xFFu);
        odd_red_y[(i << 1) + 1u] = static_cast<uint8_t>((pk >> 16) & 0xFFu);
    }
    uint8_t odd_sh_x[4];
    uint8_t odd_sh_y[4];
    if constexpr (HAS_SH != 0u) {
        for (uint32_t i = 0u; i < 2u; ++i) {
            uint32_t pk = get_arg_val<uint32_t>(32u + i);
            odd_sh_x[i << 1] = static_cast<uint8_t>((pk >> 8) & 0xFFu);
            odd_sh_y[i << 1] = static_cast<uint8_t>(pk & 0xFFu);
            odd_sh_x[(i << 1) + 1u] = static_cast<uint8_t>((pk >> 24) & 0xFFu);
            odd_sh_y[(i << 1) + 1u] = static_cast<uint8_t>((pk >> 16) & 0xFFu);
        }
    }

    constexpr uint32_t PART_BYTES = TALL * 32u * 4u;
    constexpr uint32_t MAX_BUCKETS = (TALL == 8u) ? 66u : 129u;
    constexpr uint32_t MAX_HEAP_TILES = (TALL == 8u) ? 28u : 55u;
    constexpr uint32_t SH_HEAP_TILES = (TALL == 8u) ? 16u : 32u;

    constexpr auto o_args = TensorAccessorArgs<5>();
    const auto moe_out_acc = TensorAccessor(o_args, moe_out_addr, 2048u);

    constexpr tt::CBIndex cb_w1 = tt::CBIndex::c_2;
    constexpr tt::CBIndex cb_route = tt::CBIndex::c_3;
    constexpr tt::CBIndex cb_parts = tt::CBIndex::c_6;
    constexpr tt::CBIndex cb_sum = tt::CBIndex::c_16;
    constexpr tt::CBIndex cb_y = tt::CBIndex::c_17;

    const uint32_t sem_moe_arr_addr = get_semaphore(sem_moe_arr_id);
    const uint32_t sem_sh_arr_addr = get_semaphore(sem_sh_arr_id);
    const uint32_t sem_sh_sent_addr = get_semaphore(sem_sh_sent_id);
    const uint32_t sem_sum_rdy_addr = get_semaphore(sem_sum_rdy_id);
    volatile tt_l1_ptr uint32_t* sem_moe_arr_ptr = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(sem_moe_arr_addr);
    volatile tt_l1_ptr uint32_t* sem_sh_arr_ptr = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(sem_sh_arr_addr);
    volatile tt_l1_ptr uint32_t* sem_sum_rdy_ptr = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(sem_sum_rdy_addr);

    cb_wait_front(cb_route, 1u);
    invalidate_l1_cache();
    const uint32_t l1_route = get_read_ptr(cb_route);
    const BhRouteMeta* route = reinterpret_cast<const BhRouteMeta*>(l1_route);
    uint32_t n_groups = route->n_exp_groups;
    if (n_groups > MAX_BUCKETS) {
        n_groups = MAX_BUCKETS;
    }

    constexpr uint32_t SH_UNITS = (HAS_SH != 0u) ? 8u : 0u;
    uint32_t total_units = SH_UNITS + (n_groups << 3);
    uint32_t window = 6u;

    uint32_t routed_workers = compute_routed_workers(n_groups, HAS_SH);
    uint32_t routed_slot = 0u;
    bool has_routed = compute_routed_slot(core_num, n_groups, HAS_SH, routed_slot);
    bool do_shared = (HAS_SH != 0u) && (core_num < 8u);

    const uint32_t w_base = get_write_ptr(cb_w1);
    const uint32_t parts_base = get_write_ptr(cb_parts);
    uint32_t slot = 0u;

    if constexpr (HAS_SH != 0u) {
        if (do_shared) {
            constexpr auto sh_o_args_tmp = TensorAccessorArgs<o_args.next_compile_time_args_offset()>();
            uint32_t u = core_num;
            uint32_t ck = 0u;
            uint32_t started = 0u;
            uint32_t handed = 0u;
            while (ck < 24u || handed < started) {
                bool ready = noc_cmd_buf_ready(noc_index, read_cmd_buf);
                if (ready && handed < started && ncrisc_noc_read_with_transaction_id_flushed(noc_index, 1u + (handed % 12u))) {
                    cb_push_back(cb_w1, W_CHUNK_TILES);
                    ++handed;
                }
                if (ck < 24u && ready && (started - handed) < window && cb_pages_reservable_at_back(cb_w1, (started - handed + 1u) << 4)) {
                    uint32_t dst = w_base + slot * W_CHUNK_BYTES + W_HALF_BYTES;
                    noc_async_read_set_trid(1u + (started % 12u));
                    if (ck < 16u) {
                        uint64_t src = get_noc_addr_from_bank_id<true>(u, sh_gu_addr + ck * W_CHUNK_BYTES + W_HALF_BYTES);
                        noc_async_read_one_packet(src, dst, W_HALF_BYTES);
                    } else {
                        uint32_t p = ck - 16u;
                        uint32_t b = (u + p) & 7u;
                        if constexpr (SH_DN_RM != 0u) {
                            constexpr auto sh_dn_args = TensorAccessorArgs<(SH_DN_RM - 1u) + sh_o_args_tmp.next_compile_time_args_offset()>();
                            const auto sh_dn_acc = TensorAccessor(sh_dn_args, sh_dn_addr, W_TILE_BYTES);
                            uint32_t row_base = ((u << 1) + 1u) * 64u + (b << 3);
                            for (uint32_t wi = 0u; wi < 8u; ++wi) {
                                noc_async_read_page(row_base + wi, sh_dn_acc, dst + wi * W_TILE_BYTES);
                            }
                        } else if constexpr (SH_DN_SUB4 != 0u) {
                            uint64_t src = get_noc_addr_from_bank_id<true>(b, sh_dn_addr + (64u + (u << 3)) * W_TILE_BYTES);
                            noc_async_read_one_packet(src, dst, W_HALF_BYTES);
                        } else {
                            uint64_t src = get_noc_addr_from_bank_id<true>(b, sh_dn_addr + (u << 4) * W_TILE_BYTES + W_HALF_BYTES);
                            noc_async_read_one_packet(src, dst, W_HALF_BYTES);
                        }
                    }
                    ++slot;
                    if (slot == CB_W_CHUNKS) {
                        slot = 0u;
                    }
                    ++started;
                    ++ck;
                }
            }
            noc_async_read_set_trid(0u);

            cb_wait_front(cb_sum, 64u);
            uint32_t sum_base = get_read_ptr(cb_sum);
            for (uint32_t k = 0u; k < 4u; ++k) {
                uint32_t s = (k << 1) + 1u;
                uint32_t rx = odd_sh_x[k];
                uint32_t ry = odd_sh_y[k];
                for (uint32_t j = 0u; j < 8u; ++j) {
                    uint32_t src_addr = sum_base + ((s << 3) + j) * PART_BYTES;
                    uint32_t dst_off = ((j << 3) + core_num) * PART_BYTES;
                    noc_async_write_one_packet(src_addr, get_noc_addr(rx, ry, parts_base + dst_off), PART_BYTES);
                }
            }
            noc_async_write_barrier();
            for (uint32_t k = 0u; k < 4u; ++k) {
                noc_semaphore_inc(get_noc_addr(odd_sh_x[k], odd_sh_y[k], sem_sh_arr_addr), 1u);
            }
            noc_semaphore_inc(get_noc_addr(my_x, my_y, sem_sh_sent_addr), 1u);
            noc_async_atomic_barrier();
        }
    }

    if (has_routed) {
        uint32_t uid = do_shared ? next_zigzag_uid(core_num) : core_num;
        uint32_t ck = 24u;
        uint32_t cur_exp = 0u;
        uint32_t cur_u = 0u;
        uint32_t started = 0u;
        uint32_t handed = 0u;

        while (uid < total_units || ck < 24u || handed < started) {
            bool ready = noc_cmd_buf_ready(noc_index, read_cmd_buf);
            if (ready && handed < started && ncrisc_noc_read_with_transaction_id_flushed(noc_index, 1u + (handed % 12u))) {
                cb_push_back(cb_w1, W_CHUNK_TILES);
                ++handed;
            }
            if (ck == 24u && uid < total_units) {
                uint32_t r_uid = uid - SH_UNITS;
                uint32_t gi = r_uid >> 3;
                cur_u = r_uid & 7u;
                cur_exp = route->exp_groups[gi].exp;
                uid = next_zigzag_uid(uid);
                ck = 0u;
            }
            if (ck < 24u && ready && (started - handed) < window && cb_pages_reservable_at_back(cb_w1, (started - handed + 1u) << 4)) {
                uint32_t dst = w_base + slot * W_CHUNK_BYTES + W_HALF_BYTES;
                noc_async_read_set_trid(1u + (started % 12u));
                if (ck < 16u) {
                    uint64_t src = get_noc_addr_from_bank_id<true>(cur_u, w_gu_addr + cur_exp * exp_gu_stride + ck * W_CHUNK_BYTES + W_HALF_BYTES);
                    noc_async_read_one_packet(src, dst, W_HALF_BYTES);
                } else {
                    uint32_t p = ck - 16u;
                    uint32_t b = (cur_u + p) & 7u;
                    uint64_t src = get_noc_addr_from_bank_id<true>(b, w_dn_addr + cur_exp * exp_dn_stride + (cur_u << 4) * W_TILE_BYTES + W_HALF_BYTES);
                    noc_async_read_one_packet(src, dst, W_HALF_BYTES);
                }
                ++slot;
                if (slot == CB_W_CHUNKS) {
                    slot = 0u;
                }
                ++started;
                ++ck;
            }
        }
        noc_async_read_set_trid(0u);

        if (do_shared) {
            noc_semaphore_wait(sem_sum_rdy_ptr, 1u);
            noc_semaphore_set(sem_sum_rdy_ptr, 0u);
            { const uint32_t f = *sem_sum_rdy_ptr; asm volatile("addi zero, %0, 0" :: "r"(f) : "memory"); }
        } else {
            cb_wait_front(cb_sum, 64u);
        }
        uint32_t sum_base = get_read_ptr(cb_sum);
        uint32_t dst_off = routed_slot * PART_BYTES;
        uint32_t shift = me & 31u;
        for (uint32_t i = 0u; i < 32u; ++i) {
            uint32_t k = (i + shift) & 31u;
            uint32_t t = (k << 1) + 1u;
            noc_async_write_one_packet(sum_base + t * PART_BYTES, get_noc_addr(odd_red_x[k], odd_red_y[k], parts_base + dst_off), PART_BYTES);
        }
        noc_async_write_barrier();
        for (uint32_t i = 0u; i < 32u; ++i) {
            uint32_t k = (i + shift) & 31u;
            noc_semaphore_inc(get_noc_addr(odd_red_x[k], odd_red_y[k], sem_moe_arr_addr), 1u);
        }
        noc_async_atomic_barrier();
    }

    if (me < 64u) {
        cb_reserve_back(cb_parts, MAX_HEAP_TILES);
        if (routed_workers > 0u) {
            noc_semaphore_wait(sem_moe_arr_ptr, routed_workers);
            noc_semaphore_set(sem_moe_arr_ptr, 0u);
            { const uint32_t f = *sem_moe_arr_ptr; asm volatile("addi zero, %0, 0" :: "r"(f) : "memory"); }
            uint32_t active_bytes = routed_workers * PART_BYTES;
            uint32_t active_tiles = (active_bytes + 4095u) >> 12;
            uint32_t pad_end = active_tiles << 12;
            if (active_bytes < pad_end) {
                volatile uint32_t* zp = reinterpret_cast<volatile uint32_t*>(parts_base + active_bytes);
                uint32_t n_words = (pad_end - active_bytes) >> 2;
                for (uint32_t w = 0u; w < n_words; ++w) {
                    zp[w] = 0u;
                }
                { const uint32_t f = zp[n_words - 1u]; asm volatile("addi zero, %0, 0" :: "r"(f) : "memory"); }
            }
        }
        cb_push_back(cb_parts, MAX_HEAP_TILES);

        cb_wait_front(cb_y, 1u);
        noc_async_write_page(me, moe_out_acc, get_read_ptr(cb_y));
        noc_async_write_barrier();
        cb_pop_front(cb_y, 1u);
    } else if constexpr (HAS_SH != 0u) {
        if (me < 72u) {
            constexpr auto sh_o_args = TensorAccessorArgs<o_args.next_compile_time_args_offset()>();
            const auto sh_out_acc = TensorAccessor(sh_o_args, sh_out_addr, 2048u);
            uint32_t s = me - 64u;
            cb_reserve_back(cb_parts, SH_HEAP_TILES);
            noc_semaphore_wait(sem_sh_arr_ptr, 8u);
            noc_semaphore_set(sem_sh_arr_ptr, 0u);
            { const uint32_t f = *sem_sh_arr_ptr; asm volatile("addi zero, %0, 0" :: "r"(f) : "memory"); }
            cb_push_back(cb_parts, SH_HEAP_TILES);

            for (uint32_t j = 0u; j < 8u; ++j) {
                cb_wait_front(cb_y, 1u);
                noc_async_write_page((s << 3) + j, sh_out_acc, get_read_ptr(cb_y));
                noc_async_write_barrier();
                cb_pop_front(cb_y, 1u);
            }
        }
    }

    noc_async_write_barrier();
    noc_async_atomic_barrier();
}

}

void kernel_main() {
    constexpr uint32_t tall = get_compile_time_arg_val(0);
    constexpr uint32_t cb_w_chunks = get_compile_time_arg_val(1);
    constexpr uint32_t has_sh = get_compile_time_arg_val(2);
    constexpr uint32_t sh_dn_rm = get_compile_time_arg_val(3);
    constexpr uint32_t sh_dn_sub4 = get_compile_time_arg_val(4);
    run_writer_moe_dec_wide<tall, cb_w_chunks, has_sh, sh_dn_rm, sh_dn_sub4>();
}
