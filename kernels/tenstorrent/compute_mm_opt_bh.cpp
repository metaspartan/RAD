#include <cstdint>
#include "api/compute/compute_kernel_api.h"
#include "api/compute/tile_move_copy.h"
#include "api/compute/matmul.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/eltwise_unary/sfpu_split_includes.h"

void kernel_main() {
    uint32_t mt = get_arg_val<uint32_t>(0);
    uint32_t kt = get_arg_val<uint32_t>(1);
    uint32_t nt = get_arg_val<uint32_t>(2);
    uint32_t start_work = get_arg_val<uint32_t>(3);
    uint32_t num_work = get_arg_val<uint32_t>(4);
    uint32_t sub_h = get_arg_val<uint32_t>(5);
    uint32_t sub_w = get_arg_val<uint32_t>(6);
    uint32_t block_k = get_arg_val<uint32_t>(7);
    uint32_t cache_a = get_arg_val<uint32_t>(8);

    constexpr uint32_t fuse_silu = get_compile_time_arg_val(0);
    constexpr uint32_t compact_rm = get_compile_time_arg_val(1);

    constexpr tt::CBIndex cb_in0 = tt::CBIndex::c_0;
    constexpr tt::CBIndex cb_in1 = tt::CBIndex::c_1;
    constexpr tt::CBIndex cb_out = tt::CBIndex::c_16;

    compute_kernel_hw_startup<SrcOrder::Reverse>(cb_in0, cb_in1, cb_out);
    if (fuse_silu) {
        silu_tile_init();
    }

    if (compact_rm) {
        uint32_t last_w = 0u;
        if (cache_a) {
            cb_wait_front(cb_in0, kt);
            uint32_t n_done = 0;
            while (n_done < num_work) {
                uint32_t cur_w = (n_done + sub_w <= num_work) ? sub_w : (num_work - n_done);
                if (cur_w != last_w) {
                    matmul_block_init(cb_in0, cb_in1, false, cur_w, 1u, kt);
                    last_w = cur_w;
                }
                tile_regs_acquire();
                for (uint32_t k0 = 0; k0 < kt; k0 += block_k) {
                    uint32_t cur_k = (k0 + block_k <= kt) ? block_k : (kt - k0);
                    uint32_t b_cnt = cur_k * cur_w;
                    cb_wait_front(cb_in1, b_cnt);
                    for (uint32_t ki = 0; ki < cur_k; ++ki) {
                        matmul_block(cb_in0, cb_in1, k0 + ki, ki * cur_w, 0u, false, cur_w, 1u, kt);
                    }
                    cb_pop_front(cb_in1, b_cnt);
                }
                if (fuse_silu) {
                    for (uint32_t wi = 0; wi < cur_w; ++wi) {
                        silu_tile(wi);
                    }
                    last_w = 0u;
                }
                tile_regs_commit();
                tile_regs_wait();
                cb_reserve_back(cb_out, cur_w);
                for (uint32_t wi = 0; wi < cur_w; ++wi) {
                    pack_tile(wi, cb_out);
                }
                cb_push_back(cb_out, cur_w);
                tile_regs_release();
                n_done += cur_w;
            }
            cb_pop_front(cb_in0, kt);
        } else {
            uint32_t n_done = 0;
            while (n_done < num_work) {
                uint32_t cur_w = (n_done + sub_w <= num_work) ? sub_w : (num_work - n_done);
                if (cur_w != last_w) {
                    matmul_block_init(cb_in0, cb_in1, false, cur_w, 1u, block_k);
                    last_w = cur_w;
                }
                tile_regs_acquire();
                for (uint32_t k0 = 0; k0 < kt; k0 += block_k) {
                    uint32_t cur_k = (k0 + block_k <= kt) ? block_k : (kt - k0);
                    uint32_t b_cnt = cur_k * cur_w;
                    cb_wait_front(cb_in0, cur_k);
                    cb_wait_front(cb_in1, b_cnt);
                    for (uint32_t ki = 0; ki < cur_k; ++ki) {
                        matmul_block(cb_in0, cb_in1, ki, ki * cur_w, 0u, false, cur_w, 1u, cur_k);
                    }
                    cb_pop_front(cb_in0, cur_k);
                    cb_pop_front(cb_in1, b_cnt);
                }
                if (fuse_silu) {
                    for (uint32_t wi = 0; wi < cur_w; ++wi) {
                        silu_tile(wi);
                    }
                    last_w = 0u;
                }
                tile_regs_commit();
                tile_regs_wait();
                cb_reserve_back(cb_out, cur_w);
                for (uint32_t wi = 0; wi < cur_w; ++wi) {
                    pack_tile(wi, cb_out);
                }
                cb_push_back(cb_out, cur_w);
                tile_regs_release();
                n_done += cur_w;
            }
        }
    } else {
        uint32_t nb_m = (mt + sub_h - 1) / sub_h;
        uint32_t nb_n = (nt + sub_w - 1) / sub_w;
        uint32_t end_blk = start_work + num_work;
        uint32_t last_h = 0u;
        uint32_t last_w = 0u;
        uint32_t last_k = 0u;
        for (uint32_t blk_id = start_work; blk_id < end_blk; ++blk_id) {
            uint32_t bm = blk_id / nb_n;
            uint32_t bn = blk_id % nb_n;
            if (bm >= nb_m) break;
            uint32_t m0 = bm * sub_h;
            uint32_t n0 = bn * sub_w;
            uint32_t cur_h = (m0 + sub_h <= mt) ? sub_h : (mt - m0);
            uint32_t cur_w = (n0 + sub_w <= nt) ? sub_w : (nt - n0);
            uint32_t out_cnt = cur_h * cur_w;
            tile_regs_acquire();
            for (uint32_t k0 = 0; k0 < kt; k0 += block_k) {
                uint32_t cur_k = (k0 + block_k <= kt) ? block_k : (kt - k0);
                uint32_t a_cnt = cur_h * cur_k;
                uint32_t b_cnt = cur_k * cur_w;
                if (cur_h != last_h || cur_w != last_w || cur_k != last_k) {
                    matmul_block_init(cb_in0, cb_in1, false, cur_w, cur_h, cur_k);
                    last_h = cur_h;
                    last_w = cur_w;
                    last_k = cur_k;
                }
                cb_wait_front(cb_in0, a_cnt);
                cb_wait_front(cb_in1, b_cnt);
                for (uint32_t ki = 0; ki < cur_k; ++ki) {
                    matmul_block(cb_in0, cb_in1, ki, ki * cur_w, 0u, false, cur_w, cur_h, cur_k);
                }
                cb_pop_front(cb_in0, a_cnt);
                cb_pop_front(cb_in1, b_cnt);
            }
            if (fuse_silu) {
                for (uint32_t di = 0; di < out_cnt; ++di) {
                    silu_tile(di);
                }
                last_k = 0u;
            }
            tile_regs_commit();
            tile_regs_wait();
            cb_reserve_back(cb_out, out_cnt);
            for (uint32_t di = 0; di < out_cnt; ++di) {
                pack_tile(di, cb_out);
            }
            cb_push_back(cb_out, out_cnt);
            tile_regs_release();
        }
    }
}
