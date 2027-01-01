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

template <uint32_t MCAST_ROLE, uint32_t TALL, uint32_t CB_W_CHUNKS, uint32_t HAS_SH, uint32_t SH_DN_RM, uint32_t SH_DN_SUB4>
static inline void run_reader_moe_dec_wide() {
    uint32_t route_addr = get_arg_val<uint32_t>(0);
    uint32_t x_addr = get_arg_val<uint32_t>(1);
    uint32_t w_gu_addr = get_arg_val<uint32_t>(2);
    uint32_t w_dn_addr = get_arg_val<uint32_t>(3);
    uint32_t sh_gu_addr = get_arg_val<uint32_t>(4);
    uint32_t sh_dn_addr = get_arg_val<uint32_t>(5);
    uint32_t exp_gu_stride = get_arg_val<uint32_t>(6);
    uint32_t exp_dn_stride = get_arg_val<uint32_t>(7);
    uint32_t me = get_arg_val<uint32_t>(8);
    uint32_t core_num = get_arg_val<uint32_t>(9);
    uint32_t c0_x = get_arg_val<uint32_t>(10);
    uint32_t c0_y = get_arg_val<uint32_t>(11);
    uint32_t ax0 = get_arg_val<uint32_t>(12);
    uint32_t ay0 = get_arg_val<uint32_t>(13);
    uint32_t ax1 = get_arg_val<uint32_t>(14);
    uint32_t ay1 = get_arg_val<uint32_t>(15);
    uint32_t bx0 = get_arg_val<uint32_t>(16);
    uint32_t by0 = get_arg_val<uint32_t>(17);
    uint32_t bx1 = get_arg_val<uint32_t>(18);
    uint32_t by1 = get_arg_val<uint32_t>(19);
    uint32_t sem_bcast_rdy_id = get_arg_val<uint32_t>(20);
    uint32_t sem_bcast_go_id = get_arg_val<uint32_t>(21);
    uint32_t sem_valid_id = get_arg_val<uint32_t>(22);
    uint32_t sem_moe_arr_id = get_arg_val<uint32_t>(23);
    uint32_t sem_sh_arr_id = get_arg_val<uint32_t>(24);
    uint32_t sem_sh_sent_id = get_arg_val<uint32_t>(25);
    uint32_t sem_sum_rdy_id = get_arg_val<uint32_t>(26);
    uint32_t my_x = get_arg_val<uint32_t>(27);
    uint32_t my_y = get_arg_val<uint32_t>(28);

    uint8_t even_red_x[32];
    uint8_t even_red_y[32];
    for (uint32_t i = 0u; i < 16u; ++i) {
        uint32_t pk = get_arg_val<uint32_t>(29u + i);
        even_red_x[i << 1] = static_cast<uint8_t>((pk >> 8) & 0xFFu);
        even_red_y[i << 1] = static_cast<uint8_t>(pk & 0xFFu);
        even_red_x[(i << 1) + 1u] = static_cast<uint8_t>((pk >> 24) & 0xFFu);
        even_red_y[(i << 1) + 1u] = static_cast<uint8_t>((pk >> 16) & 0xFFu);
    }
    uint8_t even_sh_x[4];
    uint8_t even_sh_y[4];
    if constexpr (HAS_SH != 0u) {
        for (uint32_t i = 0u; i < 2u; ++i) {
            uint32_t pk = get_arg_val<uint32_t>(45u + i);
            even_sh_x[i << 1] = static_cast<uint8_t>((pk >> 8) & 0xFFu);
            even_sh_y[i << 1] = static_cast<uint8_t>(pk & 0xFFu);
            even_sh_x[(i << 1) + 1u] = static_cast<uint8_t>((pk >> 24) & 0xFFu);
            even_sh_y[(i << 1) + 1u] = static_cast<uint8_t>((pk >> 16) & 0xFFu);
        }
    }

    constexpr uint32_t X_TILE_BYTES = TALL * 32u * 2u;
    constexpr uint32_t PART_BYTES = TALL * 32u * 4u;
    constexpr uint32_t MAX_BUCKETS = (TALL == 8u) ? 66u : 129u;
    constexpr uint32_t MAX_ROUTE_BYTES = (BH_ROUTE_GRP_BYTES + MAX_BUCKETS * static_cast<uint32_t>(sizeof(BhBucketMeta)) + 63u) & ~63u;
    constexpr uint32_t route_page_bytes = static_cast<uint32_t>(sizeof(BhRouteMeta));

    constexpr auto r_args = TensorAccessorArgs<6>();
    const auto r_acc = TensorAccessor(r_args, route_addr, route_page_bytes);
    constexpr auto x_args = TensorAccessorArgs<r_args.next_compile_time_args_offset()>();
    const auto x_acc = TensorAccessor(x_args, x_addr, 2048u);

    constexpr tt::CBIndex cb_x = tt::CBIndex::c_0;
    constexpr tt::CBIndex cb_w0 = tt::CBIndex::c_1;
    constexpr tt::CBIndex cb_route = tt::CBIndex::c_3;
    constexpr tt::CBIndex cb_parts = tt::CBIndex::c_6;
    constexpr tt::CBIndex cb_sum = tt::CBIndex::c_16;

    const uint32_t sem_bcast_rdy_addr = get_semaphore(sem_bcast_rdy_id);
    const uint32_t sem_bcast_go_addr = get_semaphore(sem_bcast_go_id);
    const uint32_t sem_valid_addr = get_semaphore(sem_valid_id);
    const uint32_t sem_moe_arr_addr = get_semaphore(sem_moe_arr_id);
    const uint32_t sem_sh_arr_addr = get_semaphore(sem_sh_arr_id);
    const uint32_t sem_sh_sent_addr = get_semaphore(sem_sh_sent_id);
    const uint32_t sem_sum_rdy_addr = get_semaphore(sem_sum_rdy_id);
    volatile tt_l1_ptr uint32_t* sem_bcast_rdy_ptr = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(sem_bcast_rdy_addr);
    volatile tt_l1_ptr uint32_t* sem_bcast_go_ptr = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(sem_bcast_go_addr);
    volatile tt_l1_ptr uint32_t* sem_sh_sent_ptr = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(sem_sh_sent_addr);

    cb_reserve_back(cb_route, 1u);
    uint32_t l1_route = get_write_ptr(cb_route);
    cb_reserve_back(cb_x, 64u);
    uint32_t l1_x = get_write_ptr(cb_x);

    if constexpr (MCAST_ROLE == 2u) {
        noc_semaphore_set(sem_bcast_go_ptr, 0u);
        { const uint32_t f = *sem_bcast_go_ptr; asm volatile("addi zero, %0, 0" :: "r"(f) : "memory"); }
        noc_semaphore_inc(get_noc_addr(c0_x, c0_y, sem_bcast_rdy_addr), 1u);
        noc_async_atomic_barrier();
        noc_semaphore_wait(sem_bcast_go_ptr, 1u);
    } else {
        uint64_t r_noc0 = r_acc.get_noc_addr(0u);
        noc_async_read(r_noc0, l1_route, BH_ROUTE_GRP_BYTES);
        for (uint32_t k = 0u; k < 64u; ++k) {
            uint64_t x_noc = x_acc.get_noc_addr(k);
            if constexpr (TALL == 8u) {
                noc_async_read_one_packet(x_noc, l1_x + (k << 9), 256u);
                noc_async_read_one_packet(x_noc + 512u, l1_x + (k << 9) + 256u, 256u);
            } else {
                noc_async_read_one_packet(x_noc, l1_x + (k << 10), 1024u);
            }
        }
        noc_async_read_barrier();
        invalidate_l1_cache();
        const BhRouteMeta* rt0 = reinterpret_cast<const BhRouteMeta*>(l1_route);
        uint32_t nb0 = rt0->n_buckets;
        if (nb0 > MAX_BUCKETS) {
            nb0 = MAX_BUCKETS;
        }
        uint32_t need_bytes = (BH_ROUTE_GRP_BYTES + nb0 * static_cast<uint32_t>(sizeof(BhBucketMeta)) + 63u) & ~63u;
        if (need_bytes > MAX_ROUTE_BYTES) {
            need_bytes = MAX_ROUTE_BYTES;
        }
        if (need_bytes > BH_ROUTE_GRP_BYTES) {
            noc_async_read(r_noc0 + BH_ROUTE_GRP_BYTES, l1_route + BH_ROUTE_GRP_BYTES, need_bytes - BH_ROUTE_GRP_BYTES);
            noc_async_read_barrier();
        }
        noc_semaphore_wait(sem_bcast_rdy_ptr, WIDE_CORES - 1u);
        noc_semaphore_set(sem_bcast_rdy_ptr, 0u);
        { const uint32_t f = *sem_bcast_rdy_ptr; asm volatile("addi zero, %0, 0" :: "r"(f) : "memory"); }
        uint64_t dst_r_a = get_noc_multicast_addr(ax0, ay0, ax1, ay1, l1_route);
        uint64_t dst_r_b = get_noc_multicast_addr(bx0, by0, bx1, by1, l1_route);
        uint64_t dst_x_a = get_noc_multicast_addr(ax0, ay0, ax1, ay1, l1_x);
        uint64_t dst_x_b = get_noc_multicast_addr(bx0, by0, bx1, by1, l1_x);
        noc_async_write_multicast(l1_route, dst_r_a, need_bytes, 10u);
        noc_async_write_multicast(l1_route, dst_r_b, need_bytes, 99u);
        noc_async_write_multicast(l1_x, dst_x_a, 64u * X_TILE_BYTES, 10u);
        noc_async_write_multicast(l1_x, dst_x_b, 64u * X_TILE_BYTES, 99u);
        noc_async_write_barrier();
        noc_semaphore_set_multicast(sem_valid_addr, get_noc_multicast_addr(ax0, ay0, ax1, ay1, sem_bcast_go_addr), 10u);
        noc_semaphore_set_multicast(sem_valid_addr, get_noc_multicast_addr(bx0, by0, bx1, by1, sem_bcast_go_addr), 99u);
        noc_async_writes_flushed();
    }
    cb_push_back(cb_route, 1u);
    cb_push_back(cb_x, 64u);
    invalidate_l1_cache();

    const BhRouteMeta* route = reinterpret_cast<const BhRouteMeta*>(l1_route);
    uint32_t n_groups = route->n_exp_groups;
    if (n_groups > MAX_BUCKETS) {
        n_groups = MAX_BUCKETS;
    }

    constexpr uint32_t SH_UNITS = (HAS_SH != 0u) ? 8u : 0u;
    uint32_t total_units = SH_UNITS + (n_groups << 3);
    uint32_t window = 6u;

    uint32_t routed_slot = 0u;
    bool has_routed = compute_routed_slot(core_num, n_groups, HAS_SH, routed_slot);
    bool do_shared = (HAS_SH != 0u) && (core_num < 8u);

    const uint32_t w_base = get_write_ptr(cb_w0);
    const uint32_t parts_base = get_write_ptr(cb_parts);
    uint32_t slot = 0u;

    if constexpr (HAS_SH != 0u) {
        if (do_shared) {
            uint32_t u = core_num;
            uint32_t ck = 0u;
            uint32_t started = 0u;
            uint32_t handed = 0u;
            while (ck < 24u || handed < started) {
                bool ready = noc_cmd_buf_ready(noc_index, read_cmd_buf);
                if (ready && handed < started && ncrisc_noc_read_with_transaction_id_flushed(noc_index, 1u + (handed % 12u))) {
                    cb_push_back(cb_w0, W_CHUNK_TILES);
                    ++handed;
                }
                if (ck < 24u && ready && (started - handed) < window && cb_pages_reservable_at_back(cb_w0, (started - handed + 1u) << 4)) {
                    uint32_t dst = w_base + slot * W_CHUNK_BYTES;
                    noc_async_read_set_trid(1u + (started % 12u));
                    if (ck < 16u) {
                        uint64_t src = get_noc_addr_from_bank_id<true>(u, sh_gu_addr + ck * W_CHUNK_BYTES);
                        noc_async_read_one_packet(src, dst, W_HALF_BYTES);
                    } else {
                        uint32_t p = ck - 16u;
                        uint32_t b = (u + p) & 7u;
                        if constexpr (SH_DN_RM != 0u) {
                            constexpr auto sh_dn_args = TensorAccessorArgs<(SH_DN_RM - 1u) + x_args.next_compile_time_args_offset()>();
                            const auto sh_dn_acc = TensorAccessor(sh_dn_args, sh_dn_addr, W_TILE_BYTES);
                            uint32_t row_base = (u << 1) * 64u + (b << 3);
                            for (uint32_t wi = 0u; wi < 8u; ++wi) {
                                noc_async_read_page(row_base + wi, sh_dn_acc, dst + wi * W_TILE_BYTES);
                            }
                        } else if constexpr (SH_DN_SUB4 != 0u) {
                            uint64_t src = get_noc_addr_from_bank_id<true>(b, sh_dn_addr + (u << 3) * W_TILE_BYTES);
                            noc_async_read_one_packet(src, dst, W_HALF_BYTES);
                        } else {
                            uint64_t src = get_noc_addr_from_bank_id<true>(b, sh_dn_addr + (u << 4) * W_TILE_BYTES);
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
                uint32_t s = k << 1;
                uint32_t rx = even_sh_x[k];
                uint32_t ry = even_sh_y[k];
                for (uint32_t j = 0u; j < 8u; ++j) {
                    uint32_t src_addr = sum_base + ((s << 3) + j) * PART_BYTES;
                    uint32_t dst_off = ((j << 3) + core_num) * PART_BYTES;
                    noc_async_write_one_packet(src_addr, get_noc_addr(rx, ry, parts_base + dst_off), PART_BYTES);
                }
            }
            noc_async_write_barrier();
            for (uint32_t k = 0u; k < 4u; ++k) {
                noc_semaphore_inc(get_noc_addr(even_sh_x[k], even_sh_y[k], sem_sh_arr_addr), 1u);
            }
            noc_async_atomic_barrier();
            noc_semaphore_wait(sem_sh_sent_ptr, 1u);
            noc_semaphore_set(sem_sh_sent_ptr, 0u);
            { const uint32_t f = *sem_sh_sent_ptr; asm volatile("addi zero, %0, 0" :: "r"(f) : "memory"); }
            cb_pop_front(cb_sum, 64u);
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
                cb_push_back(cb_w0, W_CHUNK_TILES);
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
            if (ck < 24u && ready && (started - handed) < window && cb_pages_reservable_at_back(cb_w0, (started - handed + 1u) << 4)) {
                uint32_t dst = w_base + slot * W_CHUNK_BYTES;
                noc_async_read_set_trid(1u + (started % 12u));
                if (ck < 16u) {
                    uint64_t src = get_noc_addr_from_bank_id<true>(cur_u, w_gu_addr + cur_exp * exp_gu_stride + ck * W_CHUNK_BYTES);
                    noc_async_read_one_packet(src, dst, W_HALF_BYTES);
                } else {
                    uint32_t p = ck - 16u;
                    uint32_t b = (cur_u + p) & 7u;
                    uint64_t src = get_noc_addr_from_bank_id<true>(b, w_dn_addr + cur_exp * exp_dn_stride + (cur_u << 4) * W_TILE_BYTES);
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

        cb_wait_front(cb_sum, 64u);
        if constexpr (HAS_SH != 0u) {
            if (do_shared) {
                noc_semaphore_inc(get_noc_addr(my_x, my_y, sem_sum_rdy_addr), 1u);
                noc_async_atomic_barrier();
            }
        }
        uint32_t sum_base = get_read_ptr(cb_sum);
        uint32_t dst_off = routed_slot * PART_BYTES;
        uint32_t shift = me & 31u;
        for (uint32_t i = 0u; i < 32u; ++i) {
            uint32_t k = (i + shift) & 31u;
            uint32_t t = k << 1;
            noc_async_write_one_packet(sum_base + t * PART_BYTES, get_noc_addr(even_red_x[k], even_red_y[k], parts_base + dst_off), PART_BYTES);
        }
        noc_async_write_barrier();
        for (uint32_t i = 0u; i < 32u; ++i) {
            uint32_t k = (i + shift) & 31u;
            noc_semaphore_inc(get_noc_addr(even_red_x[k], even_red_y[k], sem_moe_arr_addr), 1u);
        }
        noc_async_atomic_barrier();
    }

    noc_async_write_barrier();
    noc_async_atomic_barrier();
}

}

void kernel_main() {
    constexpr uint32_t mcast_role = get_compile_time_arg_val(0);
    constexpr uint32_t tall = get_compile_time_arg_val(1);
    constexpr uint32_t cb_w_chunks = get_compile_time_arg_val(2);
    constexpr uint32_t has_sh = get_compile_time_arg_val(3);
    constexpr uint32_t sh_dn_rm = get_compile_time_arg_val(4);
    constexpr uint32_t sh_dn_sub4 = get_compile_time_arg_val(5);
    run_reader_moe_dec_wide<mcast_role, tall, cb_w_chunks, has_sh, sh_dn_rm, sh_dn_sub4>();
}
