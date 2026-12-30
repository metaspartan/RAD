#include <cstdint>
#include "api/dataflow/dataflow_api.h"

template <uint32_t IS_L1, uint32_t HAS_RES, typename AAcc, typename BAcc, typename RAcc>
static inline void run_mm_bank(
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
    uint32_t nt_total) {
    constexpr uint32_t cb_in0 = tt::CBIndex::c_0;
    constexpr uint32_t cb_in1 = tt::CBIndex::c_1;
    constexpr uint32_t cb_res = tt::CBIndex::c_2;

    if (n_tiles == 0u || kt == 0u) {
        return;
    }

    const uint32_t b_tile_bytes = get_tile_size(cb_in1);
    const bool cache_a = (kt <= 128u) && (HAS_RES == 0u || kt <= 64u);
    uint32_t boff = b_bank_off;

    if (cache_a) {
        cb_reserve_back(cb_in0, kt);
        uint32_t l1_a = get_write_ptr(cb_in0);
        for (uint32_t ki = 0u; ki < kt; ++ki) {
            noc_async_read_page(ki, a_acc, l1_a);
            l1_a += 2048u;
        }
        noc_async_read_barrier();
        cb_push_back(cb_in0, kt);

        if constexpr (IS_L1 == 0u && HAS_RES == 0u) {
            uint32_t prev_b_cnt = 0u;
            for (uint32_t ni = 0u; ni < n_tiles; ni += sub_w) {
                uint32_t cur_w = (ni + sub_w <= n_tiles) ? sub_w : (n_tiles - ni);
                for (uint32_t k0 = 0u; k0 < kt; k0 += block_k) {
                    uint32_t cur_k = (k0 + block_k <= kt) ? block_k : (kt - k0);
                    uint32_t b_cnt = cur_k * cur_w;
                    uint32_t bytes = b_cnt * b_tile_bytes;
                    if (prev_b_cnt != 0u) {
                        noc_async_read_barrier();
                        cb_push_back(cb_in1, prev_b_cnt);
                    }
                    cb_reserve_back(cb_in1, b_cnt);
                    uint32_t l1_b = get_write_ptr(cb_in1);
                    uint64_t b_noc = get_noc_addr_from_bank_id<true>(bank_id, b_addr + boff);
                    noc_async_read(b_noc, l1_b, bytes);
                    boff += bytes;
                    prev_b_cnt = b_cnt;
                }
            }
            if (prev_b_cnt != 0u) {
                noc_async_read_barrier();
                cb_push_back(cb_in1, prev_b_cnt);
            }
        } else if constexpr (IS_L1 != 0u && HAS_RES == 0u) {
            uint32_t prev_b_cnt = 0u;
            for (uint32_t ni = 0u; ni < n_tiles; ni += sub_w) {
                uint32_t cur_w = (ni + sub_w <= n_tiles) ? sub_w : (n_tiles - ni);
                for (uint32_t k0 = 0u; k0 < kt; k0 += block_k) {
                    uint32_t cur_k = (k0 + block_k <= kt) ? block_k : (kt - k0);
                    uint32_t b_cnt = cur_k * cur_w;
                    if (prev_b_cnt != 0u) {
                        noc_async_read_barrier();
                        cb_push_back(cb_in1, prev_b_cnt);
                    }
                    cb_reserve_back(cb_in1, b_cnt);
                    uint32_t l1_b = get_write_ptr(cb_in1);
                    for (uint32_t ki = 0u; ki < cur_k; ++ki) {
                        uint32_t b_row = b_start_tile + (k0 + ki) * nt_total + start_n + ni;
                        for (uint32_t wi = 0u; wi < cur_w; ++wi) {
                            noc_async_read_page(b_row + wi, b_acc, l1_b);
                            l1_b += b_tile_bytes;
                        }
                    }
                    prev_b_cnt = b_cnt;
                }
            }
            if (prev_b_cnt != 0u) {
                noc_async_read_barrier();
                cb_push_back(cb_in1, prev_b_cnt);
            }
        } else {
            for (uint32_t ni = 0u; ni < n_tiles; ni += sub_w) {
                uint32_t cur_w = (ni + sub_w <= n_tiles) ? sub_w : (n_tiles - ni);
                if constexpr (HAS_RES != 0u) {
                    cb_reserve_back(cb_res, cur_w);
                    uint32_t l1_r = get_write_ptr(cb_res);
                    for (uint32_t wi = 0u; wi < cur_w; ++wi) {
                        noc_async_read_page(start_n + ni + wi, r_acc, l1_r);
                        l1_r += 2048u;
                    }
                }
                for (uint32_t k0 = 0u; k0 < kt; k0 += block_k) {
                    uint32_t cur_k = (k0 + block_k <= kt) ? block_k : (kt - k0);
                    uint32_t b_cnt = cur_k * cur_w;
                    cb_reserve_back(cb_in1, b_cnt);
                    uint32_t l1_b = get_write_ptr(cb_in1);
                    if constexpr (IS_L1 == 0u) {
                        uint32_t bytes = b_cnt * b_tile_bytes;
                        uint64_t b_noc = get_noc_addr_from_bank_id<true>(bank_id, b_addr + boff);
                        noc_async_read(b_noc, l1_b, bytes);
                        boff += bytes;
                    } else {
                        for (uint32_t ki = 0u; ki < cur_k; ++ki) {
                            uint32_t b_row = b_start_tile + (k0 + ki) * nt_total + start_n + ni;
                            for (uint32_t wi = 0u; wi < cur_w; ++wi) {
                                noc_async_read_page(b_row + wi, b_acc, l1_b);
                                l1_b += b_tile_bytes;
                            }
                        }
                    }
                    noc_async_read_barrier();
                    if constexpr (HAS_RES != 0u) {
                        if (k0 == 0u) {
                            cb_push_back(cb_res, cur_w);
                        }
                    }
                    cb_push_back(cb_in1, b_cnt);
                }
            }
        }
    } else if constexpr (IS_L1 == 0u && HAS_RES == 0u) {
        uint32_t prev_k_cnt = 0u;
        uint32_t prev_b_cnt = 0u;
        for (uint32_t ni = 0u; ni < n_tiles; ni += sub_w) {
            uint32_t cur_w = (ni + sub_w <= n_tiles) ? sub_w : (n_tiles - ni);
            for (uint32_t k0 = 0u; k0 < kt; k0 += block_k) {
                uint32_t cur_k = (k0 + block_k <= kt) ? block_k : (kt - k0);
                uint32_t b_cnt = cur_k * cur_w;
                if (prev_k_cnt != 0u) {
                    noc_async_read_barrier();
                    cb_push_back(cb_in0, prev_k_cnt);
                    cb_push_back(cb_in1, prev_b_cnt);
                }
                cb_reserve_back(cb_in0, cur_k);
                cb_reserve_back(cb_in1, b_cnt);
                uint32_t l1_a = get_write_ptr(cb_in0);
                uint32_t l1_b = get_write_ptr(cb_in1);
                for (uint32_t ki = 0u; ki < cur_k; ++ki) {
                    noc_async_read_page(k0 + ki, a_acc, l1_a);
                    l1_a += 2048u;
                }
                uint32_t bytes = b_cnt * b_tile_bytes;
                uint64_t b_noc = get_noc_addr_from_bank_id<true>(bank_id, b_addr + boff);
                noc_async_read(b_noc, l1_b, bytes);
                boff += bytes;
                prev_k_cnt = cur_k;
                prev_b_cnt = b_cnt;
            }
        }
        if (prev_k_cnt != 0u) {
            noc_async_read_barrier();
            cb_push_back(cb_in0, prev_k_cnt);
            cb_push_back(cb_in1, prev_b_cnt);
        }
    } else {
        for (uint32_t ni = 0u; ni < n_tiles; ni += sub_w) {
            uint32_t cur_w = (ni + sub_w <= n_tiles) ? sub_w : (n_tiles - ni);
            if constexpr (HAS_RES != 0u) {
                cb_reserve_back(cb_res, cur_w);
                uint32_t l1_r = get_write_ptr(cb_res);
                for (uint32_t wi = 0u; wi < cur_w; ++wi) {
                    noc_async_read_page(start_n + ni + wi, r_acc, l1_r);
                    l1_r += 2048u;
                }
            }
            for (uint32_t k0 = 0u; k0 < kt; k0 += block_k) {
                uint32_t cur_k = (k0 + block_k <= kt) ? block_k : (kt - k0);
                uint32_t b_cnt = cur_k * cur_w;
                cb_reserve_back(cb_in0, cur_k);
                cb_reserve_back(cb_in1, b_cnt);
                uint32_t l1_a = get_write_ptr(cb_in0);
                uint32_t l1_b = get_write_ptr(cb_in1);
                for (uint32_t ki = 0u; ki < cur_k; ++ki) {
                    noc_async_read_page(k0 + ki, a_acc, l1_a);
                    l1_a += 2048u;
                }
                if constexpr (IS_L1 == 0u) {
                    uint32_t bytes = b_cnt * b_tile_bytes;
                    uint64_t b_noc = get_noc_addr_from_bank_id<true>(bank_id, b_addr + boff);
                    noc_async_read(b_noc, l1_b, bytes);
                    boff += bytes;
                } else {
                    for (uint32_t ki = 0u; ki < cur_k; ++ki) {
                        uint32_t b_row = b_start_tile + (k0 + ki) * nt_total + start_n + ni;
                        for (uint32_t wi = 0u; wi < cur_w; ++wi) {
                            noc_async_read_page(b_row + wi, b_acc, l1_b);
                            l1_b += b_tile_bytes;
                        }
                    }
                }
                noc_async_read_barrier();
                if constexpr (HAS_RES != 0u) {
                    if (k0 == 0u) {
                        cb_push_back(cb_res, cur_w);
                    }
                }
                cb_push_back(cb_in0, cur_k);
                cb_push_back(cb_in1, b_cnt);
            }
        }
    }
}

template <uint32_t IS_L1, uint32_t HAS_RES, uint32_t A_OFF>
static FORCE_INLINE void dispatch_mm_bank(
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
    uint32_t nt_total
) {
    constexpr auto a_args = TensorAccessorArgs<A_OFF>();
    const auto a_acc = TensorAccessor(a_args, a_addr, 2048u);
    if constexpr (IS_L1 == 0u && HAS_RES == 0u) {
        uint32_t dummy = 0u;
        run_mm_bank<0u, 0u>(a_acc, dummy, dummy, b_addr, bank_id, b_bank_off, kt, n_tiles, sub_w, block_k, start_n, b_start_tile, nt_total);
    } else if constexpr (IS_L1 == 0u && HAS_RES != 0u) {
        constexpr auto r_args = TensorAccessorArgs<a_args.next_compile_time_args_offset()>();
        const auto r_acc = TensorAccessor(r_args, res_addr, 2048u);
        uint32_t dummy = 0u;
        run_mm_bank<0u, 1u>(a_acc, dummy, r_acc, b_addr, bank_id, b_bank_off, kt, n_tiles, sub_w, block_k, start_n, b_start_tile, nt_total);
    } else if constexpr (IS_L1 != 0u && HAS_RES == 0u) {
        constexpr auto b_args = TensorAccessorArgs<a_args.next_compile_time_args_offset()>();
        const auto b_acc = TensorAccessor(b_args, b_addr, get_tile_size(tt::CBIndex::c_1));
        uint32_t dummy = 0u;
        run_mm_bank<1u, 0u>(a_acc, b_acc, dummy, b_addr, bank_id, b_bank_off, kt, n_tiles, sub_w, block_k, start_n, b_start_tile, nt_total);
    } else {
        constexpr auto b_args = TensorAccessorArgs<a_args.next_compile_time_args_offset()>();
        const auto b_acc = TensorAccessor(b_args, b_addr, get_tile_size(tt::CBIndex::c_1));
        constexpr auto r_args = TensorAccessorArgs<b_args.next_compile_time_args_offset()>();
        const auto r_acc = TensorAccessor(r_args, res_addr, 2048u);
        run_mm_bank<1u, 1u>(a_acc, b_acc, r_acc, b_addr, bank_id, b_bank_off, kt, n_tiles, sub_w, block_k, start_n, b_start_tile, nt_total);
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
    dispatch_mm_bank<is_l1, has_res, 2u>(a_addr, b_addr, bank_id, b_bank_off, kt, n_tiles, sub_w, block_k, res_addr, start_n, b_start_tile, nt_total);
}
