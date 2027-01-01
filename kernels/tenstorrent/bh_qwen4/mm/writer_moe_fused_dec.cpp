#include <cstdint>
#include "api/dataflow/dataflow_api.h"

template <uint32_t is_sh_col, uint32_t n_sub_moe>
static inline void run_writer_moe_fused_dec() {
    uint32_t out_addr = get_arg_val<uint32_t>(0);
    uint32_t bank_id = get_arg_val<uint32_t>(1);
    uint32_t sub_idx = get_arg_val<uint32_t>(2);
    uint32_t sync_l1_addr = get_arg_val<uint32_t>(3);
    uint32_t sem_ag_free_id = get_arg_val<uint32_t>(4);
    uint32_t sem_ag_arr_id = get_arg_val<uint32_t>(5);
    uint32_t sem_red_rdy_id = get_arg_val<uint32_t>(6);
    uint32_t sem_red_arr_id = get_arg_val<uint32_t>(7);
    uint32_t tx0 = get_arg_val<uint32_t>(8);
    uint32_t ty0 = get_arg_val<uint32_t>(9);
    uint32_t tx1 = get_arg_val<uint32_t>(10);
    uint32_t ty1 = get_arg_val<uint32_t>(11);
    uint32_t n_top = get_arg_val<uint32_t>(12);
    uint32_t bx0 = get_arg_val<uint32_t>(13);
    uint32_t by0 = get_arg_val<uint32_t>(14);
    uint32_t bx1 = get_arg_val<uint32_t>(15);
    uint32_t by1 = get_arg_val<uint32_t>(16);
    uint32_t n_bot = get_arg_val<uint32_t>(17);

    uint32_t col_x[8];
    uint32_t col_y[8];
    for (uint32_t b = 0u; b < 8u; ++b) {
        col_x[b] = get_arg_val<uint32_t>(18u + b * 2u);
        col_y[b] = get_arg_val<uint32_t>(19u + b * 2u);
    }
    uint32_t row_x[13];
    uint32_t row_y[13];
    if constexpr (is_sh_col != 1u) {
        for (uint32_t s = 0u; s < n_sub_moe; ++s) {
            row_x[s] = get_arg_val<uint32_t>(34u + s * 2u);
            row_y[s] = get_arg_val<uint32_t>(35u + s * 2u);
        }
    }

    constexpr auto o_args = TensorAccessorArgs<2>();
    const auto o_acc = TensorAccessor(o_args, out_addr, 2048u);

    constexpr tt::CBIndex cb_act_all = tt::CBIndex::c_4;
    constexpr tt::CBIndex cb_red_in = tt::CBIndex::c_5;
    constexpr tt::CBIndex cb_act_loc = tt::CBIndex::c_16;
    constexpr tt::CBIndex cb_out = tt::CBIndex::c_17;

    volatile uint32_t* sp = reinterpret_cast<volatile uint32_t*>(sync_l1_addr);
    uint32_t my_n_groups = 1u;
    if constexpr (is_sh_col != 1u) {
        uint32_t v;
        do {
            asm volatile("fence" ::: "memory");
            v = sp[0];
        } while (v == 0u);
        asm volatile("fence" ::: "memory");
        my_n_groups = v - 1u;
        sp[8] = 1u;
        { const uint32_t f = sp[8]; asm volatile("addi zero, %0, 0" :: "r"(f) : "memory"); }
        asm volatile("fence rw, rw" ::: "memory");
    }

    const uint32_t sem_ag_free_addr = get_semaphore(sem_ag_free_id);
    const uint32_t sem_ag_arr_addr = get_semaphore(sem_ag_arr_id);
    const uint32_t sem_red_rdy_addr = get_semaphore(sem_red_rdy_id);
    const uint32_t sem_red_arr_addr = get_semaphore(sem_red_arr_id);
    volatile tt_l1_ptr uint32_t* sem_ag_free_ptr = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(sem_ag_free_addr);
    volatile tt_l1_ptr uint32_t* sem_ag_arr_ptr = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(sem_ag_arr_addr);
    volatile tt_l1_ptr uint32_t* sem_red_rdy_ptr = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(sem_red_rdy_addr);
    volatile tt_l1_ptr uint32_t* sem_red_arr_ptr = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(sem_red_arr_addr);

    auto do_allgather = [&](bool wait_free) {
        cb_reserve_back(cb_act_all, 16u);
        uint32_t l1_all = get_write_ptr(cb_act_all);
        uint32_t dst_off = l1_all + (bank_id << 12);
        if (wait_free) {
            for (uint32_t b = 0u; b < 8u; ++b) {
                if (b != bank_id) {
                    noc_semaphore_inc(get_noc_addr(col_x[b], col_y[b], sem_ag_free_addr), 1u);
                }
            }
            noc_async_atomic_barrier();
            noc_semaphore_wait(sem_ag_free_ptr, 7u);
            noc_semaphore_set(sem_ag_free_ptr, 0u);
            { const uint32_t _sf = *(sem_ag_free_ptr); asm volatile("addi zero, %0, 0" :: "r"(_sf) : "memory"); }
        }
        cb_wait_front(cb_act_loc, 2u);
        uint32_t l1_loc = get_read_ptr(cb_act_loc);
        if (n_top > 0u) {
            noc_async_write_multicast(l1_loc, get_noc_multicast_addr(tx0, ty0, tx1, ty1, dst_off), 4096u, n_top);
        }
        if (n_bot > 0u) {
            noc_async_write_multicast(l1_loc, get_noc_multicast_addr(bx0, by0, bx1, by1, dst_off), 4096u, n_bot);
        }
        invalidate_l1_cache();
        const uint32_t* s32 = reinterpret_cast<const uint32_t*>(l1_loc);
        uint32_t* d32 = reinterpret_cast<uint32_t*>(dst_off);
        for (uint32_t i = 0u; i < 1024u; ++i) {
            d32[i] = s32[i];
        }
        const uint32_t f_loc = *reinterpret_cast<const volatile uint32_t*>(dst_off + 4092u);
        asm volatile("addi zero, %0, 0" :: "r"(f_loc) : "memory");
        noc_async_write_barrier();
        for (uint32_t b = 0u; b < 8u; ++b) {
            if (b != bank_id) {
                noc_semaphore_inc(get_noc_addr(col_x[b], col_y[b], sem_ag_arr_addr), 1u);
            }
        }
        noc_async_atomic_barrier();
        noc_semaphore_wait(sem_ag_arr_ptr, 7u);
        noc_semaphore_set(sem_ag_arr_ptr, 0u);
        { const uint32_t _sf = *(sem_ag_arr_ptr); asm volatile("addi zero, %0, 0" :: "r"(_sf) : "memory"); }
        cb_push_back(cb_act_all, 16u);
        cb_pop_front(cb_act_loc, 2u);
    };

    for (uint32_t g = 0u; g < my_n_groups; ++g) {
        do_allgather(g > 0u);
    }

    if constexpr (is_sh_col != 1u) {
        if constexpr (n_sub_moe > 8u) {
            if (sub_idx >= 8u) {
                uint32_t dst_sub = sub_idx - 8u;
                cb_wait_front(cb_out, 8u);
                uint32_t l1_out = get_read_ptr(cb_out);
                uint32_t l1_red = get_write_ptr(cb_red_in);
                noc_semaphore_wait(sem_red_rdy_ptr, 1u);
                noc_semaphore_set(sem_red_rdy_ptr, 0u);
                { const uint32_t _sf = *(sem_red_rdy_ptr); asm volatile("addi zero, %0, 0" :: "r"(_sf) : "memory"); }
                noc_async_write(l1_out, get_noc_addr(row_x[dst_sub], row_y[dst_sub], l1_red), 16384u);
                noc_async_write_barrier();
                noc_semaphore_inc(get_noc_addr(row_x[dst_sub], row_y[dst_sub], sem_red_arr_addr), 1u);
                noc_async_atomic_barrier();
                cb_pop_front(cb_out, 8u);
                if constexpr (is_sh_col == 2u) {
                    uint32_t sh_out_addr = get_arg_val<uint32_t>(34u + n_sub_moe * 2u);
                    constexpr auto sh_o_args = TensorAccessorArgs<(is_sh_col - 2u) + o_args.next_compile_time_args_offset()>();
                    const auto sh_o_acc = TensorAccessor(sh_o_args, sh_out_addr, 2048u);
                    do_allgather(my_n_groups > 0u);
                    cb_wait_front(cb_out, 8u);
                    uint32_t l1_sh_out = get_read_ptr(cb_out);
                    uint32_t base_tile = bank_id * 8u;
                    for (uint32_t wi = 0u; wi < 8u; ++wi) {
                        noc_async_write_page(base_tile + wi, sh_o_acc, l1_sh_out + (wi << 11));
                    }
                    noc_async_write_barrier();
                    noc_async_atomic_barrier();
                    cb_pop_front(cb_out, 8u);
                }
                return;
            }
            if (sub_idx + 8u < n_sub_moe) {
                uint32_t src_sub = sub_idx + 8u;
                cb_reserve_back(cb_red_in, 8u);
                noc_semaphore_inc(get_noc_addr(row_x[src_sub], row_y[src_sub], sem_red_rdy_addr), 1u);
                noc_async_atomic_barrier();
                noc_semaphore_wait(sem_red_arr_ptr, 1u);
                noc_semaphore_set(sem_red_arr_ptr, 0u);
                { const uint32_t _sf = *(sem_red_arr_ptr); asm volatile("addi zero, %0, 0" :: "r"(_sf) : "memory"); }
                cb_push_back(cb_red_in, 8u);
            }
        }
        constexpr uint32_t init_stride = (n_sub_moe == 2u) ? 1u : ((n_sub_moe == 4u) ? 2u : 4u);
        for (uint32_t stride = init_stride; stride >= 1u; stride >>= 1) {
            if (sub_idx >= stride && sub_idx < (stride << 1)) {
                uint32_t dst_sub = sub_idx - stride;
                cb_wait_front(cb_out, 8u);
                uint32_t l1_out = get_read_ptr(cb_out);
                uint32_t l1_red = get_write_ptr(cb_red_in);
                noc_semaphore_wait(sem_red_rdy_ptr, 1u);
                noc_semaphore_set(sem_red_rdy_ptr, 0u);
                { const uint32_t _sf = *(sem_red_rdy_ptr); asm volatile("addi zero, %0, 0" :: "r"(_sf) : "memory"); }
                noc_async_write(l1_out, get_noc_addr(row_x[dst_sub], row_y[dst_sub], l1_red), 16384u);
                noc_async_write_barrier();
                noc_semaphore_inc(get_noc_addr(row_x[dst_sub], row_y[dst_sub], sem_red_arr_addr), 1u);
                noc_async_atomic_barrier();
                cb_pop_front(cb_out, 8u);
                return;
            }
            if (sub_idx < stride) {
                uint32_t src_sub = sub_idx + stride;
                cb_reserve_back(cb_red_in, 8u);
                noc_semaphore_inc(get_noc_addr(row_x[src_sub], row_y[src_sub], sem_red_rdy_addr), 1u);
                noc_async_atomic_barrier();
                noc_semaphore_wait(sem_red_arr_ptr, 1u);
                noc_semaphore_set(sem_red_arr_ptr, 0u);
                { const uint32_t _sf = *(sem_red_arr_ptr); asm volatile("addi zero, %0, 0" :: "r"(_sf) : "memory"); }
                cb_push_back(cb_red_in, 8u);
            }
        }
    }

    cb_wait_front(cb_out, 8u);
    uint32_t l1_out = get_read_ptr(cb_out);
    uint32_t base_tile = bank_id * 8u;
    for (uint32_t wi = 0u; wi < 8u; ++wi) {
        noc_async_write_page(base_tile + wi, o_acc, l1_out + (wi << 11));
    }
    noc_async_write_barrier();
    noc_async_atomic_barrier();
    cb_pop_front(cb_out, 8u);
}

void kernel_main() {
    constexpr uint32_t is_sh_col = get_compile_time_arg_val(0);
    constexpr uint32_t n_sub_moe = get_compile_time_arg_val(1);
    run_writer_moe_fused_dec<is_sh_col, n_sub_moe>();
}
