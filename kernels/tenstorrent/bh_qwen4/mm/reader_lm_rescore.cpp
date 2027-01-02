#include <cstdint>
#include "api/dataflow/dataflow_api.h"
#include "../bh_qwen4_layout.hpp"

namespace {

FORCE_INLINE void l1_fence_rs(uint32_t addr) {
    const uint32_t v = *reinterpret_cast<const volatile uint32_t*>(addr);
    asm volatile("addi zero, %0, 0" :: "r"(v) : "memory");
}

FORCE_INLINE uint16_t f32_to_bf16_rs(float f) {
    uint32_t u;
    __builtin_memcpy(&u, &f, 4);
    uint32_t lsb = (u >> 16) & 1u;
    u += 0x7FFFu + lsb;
    return static_cast<uint16_t>(u >> 16);
}

FORCE_INLINE float pow2_f32_rs(int32_t exp_unbiased) {
    int32_t be = exp_unbiased + 127;
    if (be <= 0) {
        return 0.0f;
    }
    if (be >= 255) {
        be = 254;
    }
    uint32_t u = static_cast<uint32_t>(be) << 23;
    float f;
    __builtin_memcpy(&f, &u, 4);
    return f;
}

template <uint32_t TALL>
FORCE_INLINE void read_bf16_32_to_tall_rs(uint64_t src_noc, uint32_t dst) {
    if constexpr (TALL == 32u) {
        noc_async_read_one_packet(src_noc, dst, 2048u);
    } else if constexpr (TALL == 16u) {
        noc_async_read_one_packet(src_noc, dst, 1024u);
    } else {
        noc_async_read_one_packet(src_noc, dst, 256u);
        noc_async_read_one_packet(src_noc + 512u, dst + 256u, 256u);
    }
}

struct RescorePair {
    int32_t id;
    float score;
};

template <uint32_t TALL>
static inline float dot_x_q8_row(uint32_t l1_a, uint32_t r, uint32_t l1_qrow) {
    constexpr uint32_t X_SHIFT = (TALL == 32u) ? 11u : ((TALL == 16u) ? 10u : 9u);
    constexpr uint32_t FACE1_U16 = (TALL == 8u) ? 128u : 256u;
    const uint32_t row_off0 = (TALL == 32u && r >= 16u) ? (512u + ((r - 16u) << 4)) : (r << 4);
    const uint32_t row_off1 = FACE1_U16 + row_off0;

    float acc = 0.0f;
    for (uint32_t ki = 0u; ki < 64u; ++ki) {
        const uint16_t* tile = reinterpret_cast<const uint16_t*>(l1_a + (ki << X_SHIFT));
        const uint16_t* x0 = tile + row_off0;
        const uint16_t* x1 = tile + row_off1;
        const uint8_t* blk = reinterpret_cast<const uint8_t*>(l1_qrow + ki * 36u);
        float q_sc;
        __builtin_memcpy(&q_sc, blk, 4u);
        const int8_t* qp = reinterpret_cast<const int8_t*>(blk + 4u);

        uint32_t emax = 0u;
        for (uint32_t j = 0u; j < 16u; ++j) {
            uint32_t e0 = (x0[j] >> 7) & 0xFFu;
            uint32_t e1 = (x1[j] >> 7) & 0xFFu;
            if (e0 > emax) emax = e0;
            if (e1 > emax) emax = e1;
        }
        if (emax == 0u) {
            continue;
        }
        int32_t isum = 0;
        for (uint32_t j = 0u; j < 16u; ++j) {
            uint32_t u0 = x0[j];
            uint32_t e0 = (u0 >> 7) & 0xFFu;
            if (e0 != 0u) {
                uint32_t sh = emax - e0;
                if (sh < 15u) {
                    int32_t m = static_cast<int32_t>(((128u | (u0 & 0x7Fu)) << 7) >> sh);
                    if ((u0 & 0x8000u) != 0u) m = -m;
                    isum += m * static_cast<int32_t>(qp[j]);
                }
            }
            uint32_t u1 = x1[j];
            uint32_t e1 = (u1 >> 7) & 0xFFu;
            if (e1 != 0u) {
                uint32_t sh = emax - e1;
                if (sh < 15u) {
                    int32_t m = static_cast<int32_t>(((128u | (u1 & 0x7Fu)) << 7) >> sh);
                    if ((u1 & 0x8000u) != 0u) m = -m;
                    isum += m * static_cast<int32_t>(qp[16u + j]);
                }
            }
        }
        acc += static_cast<float>(isum) * (q_sc * pow2_f32_rs(static_cast<int32_t>(emax) - 141));
    }
    return acc;
}

template <uint32_t TALL>
static inline void run_lm_rescore() {
    constexpr uint32_t X_SHIFT = (TALL == 32u) ? 11u : ((TALL == 16u) ? 10u : 9u);
    const uint32_t a_addr = get_common_arg_val<uint32_t>(0);
    const uint32_t q8_addr = get_common_arg_val<uint32_t>(1);
    const uint32_t out_addr = get_common_arg_val<uint32_t>(2);
    const uint32_t m_rows = get_common_arg_val<uint32_t>(3);
    const uint32_t vocab_unpadded = get_common_arg_val<uint32_t>(4);
    const uint32_t c0_sem_pk = get_common_arg_val<uint32_t>(5);
    const uint32_t c0_x = c0_sem_pk & 0xFFu;
    const uint32_t c0_y = (c0_sem_pk >> 8) & 0xFFu;
    const uint32_t sem_done_id = (c0_sem_pk >> 16) & 0xFFu;

    const uint32_t lx = get_absolute_logical_x();
    const uint32_t ly = get_absolute_logical_y();
    const uint32_t c = ly * 8u + lx;
    if (c >= 16u) {
        return;
    }

    const uint32_t skip_anchor4 = m_rows >> 31;
    uint32_t r_start = (m_rows >> 16) & 0x7FFFu;
    uint32_t r_end = m_rows & 0xFFFFu;
    if (r_end > TALL) r_end = TALL;
    if (r_start > r_end) r_start = r_end;

    constexpr uint32_t out_page_bytes = static_cast<uint32_t>(sizeof(BhLmHeadOut));
    constexpr uint32_t q8_row_bytes = 64u * 36u;
    constexpr auto a_args = TensorAccessorArgs<1u>();
    constexpr auto q8_args = TensorAccessorArgs<a_args.next_compile_time_args_offset()>();
    constexpr auto o_args = TensorAccessorArgs<q8_args.next_compile_time_args_offset()>();

    const auto a_acc = TensorAccessor(a_args, a_addr, 2048u);
    const auto q8_acc = TensorAccessor(q8_args, q8_addr, q8_row_bytes);
    const auto o_acc = TensorAccessor(o_args, out_addr, out_page_bytes);

    const uint32_t l1_out = get_write_ptr(tt::CBIndex::c_0);
    const uint32_t l1_a = get_write_ptr(tt::CBIndex::c_1);
    const uint32_t l1_q = get_write_ptr(tt::CBIndex::c_2);
    const uint32_t l1_gather = get_write_ptr(tt::CBIndex::c_3);
    const uint32_t l1_send = get_write_ptr(tt::CBIndex::c_4);

    noc_async_read_page(0u, o_acc, l1_out);
    const uint32_t rot = (c * 5u) & 63u;
    for (uint32_t i = 0u; i < 64u; ++i) {
        uint32_t ki = (i + rot) & 63u;
        read_bf16_32_to_tall_rs<TALL>(a_acc.get_noc_addr(ki), l1_a + (ki << X_SHIFT));
    }
    noc_async_read_barrier();
    invalidate_l1_cache();

    BhLmHeadOut* lm = reinterpret_cast<BhLmHeadOut*>(l1_out);
    RescorePair* my_res = reinterpret_cast<RescorePair*>(l1_send);

    uint32_t active_rows[32];
    uint32_t n_act = 0u;
    for (uint32_t r = r_start; r < r_end; ++r) {
        if (skip_anchor4 != 0u && (r & 3u) == 0u) continue;
        active_rows[n_act++] = r;
    }

    for (uint32_t r = 0u; r < TALL; ++r) {
        my_res[r].id = -1;
        my_res[r].score = -1.0e30f;
    }

    if (n_act > 0u) {
        int32_t vid0 = lm->top16_ids[active_rows[0]][c];
        if (vid0 >= 0 && static_cast<uint32_t>(vid0) < vocab_unpadded) {
            noc_async_read_page(static_cast<uint32_t>(vid0), q8_acc, l1_q);
        }
        for (uint32_t ai = 0u; ai < n_act; ++ai) {
            uint32_t r = active_rows[ai];
            uint32_t cur_slot = ai & 1u;
            uint32_t nxt_slot = cur_slot ^ 1u;
            noc_async_read_barrier();
            invalidate_l1_cache();
            if (ai + 1u < n_act) {
                int32_t vn = lm->top16_ids[active_rows[ai + 1u]][c];
                if (vn >= 0 && static_cast<uint32_t>(vn) < vocab_unpadded) {
                    noc_async_read_page(static_cast<uint32_t>(vn), q8_acc, l1_q + nxt_slot * q8_row_bytes);
                }
            }
            int32_t vid = lm->top16_ids[r][c];
            if (vid >= 0 && static_cast<uint32_t>(vid) < vocab_unpadded) {
                my_res[r].id = vid;
                my_res[r].score = dot_x_q8_row<TALL>(l1_a, r, l1_q + cur_slot * q8_row_bytes);
            }
        }
    }

    const uint32_t send_bytes = TALL * static_cast<uint32_t>(sizeof(RescorePair));
    l1_fence_rs(l1_send + send_bytes - 4u);

    const uint32_t sem_done_addr = get_semaphore(sem_done_id);
    volatile tt_l1_ptr uint32_t* sem_done_ptr = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(sem_done_addr);

    if (c != 0u) {
        noc_async_write_one_packet(l1_send, get_noc_addr(c0_x, c0_y, l1_gather + c * 256u), send_bytes);
        noc_async_write_barrier();
        noc_semaphore_inc(get_noc_addr(c0_x, c0_y, sem_done_addr), 1u);
        noc_async_atomic_barrier();
        return;
    }

    RescorePair* g0 = reinterpret_cast<RescorePair*>(l1_gather);
    for (uint32_t r = 0u; r < TALL; ++r) {
        g0[r] = my_res[r];
    }
    noc_semaphore_wait(sem_done_ptr, 15u);
    noc_semaphore_set(sem_done_ptr, 0u);
    l1_fence_rs(sem_done_addr);
    invalidate_l1_cache();

    for (uint32_t ai = 0u; ai < n_act; ++ai) {
        uint32_t r = active_rows[ai];
        RescorePair arr[16];
        for (uint32_t k = 0u; k < 16u; ++k) {
            const RescorePair* src = reinterpret_cast<const RescorePair*>(l1_gather + k * 256u);
            arr[k] = src[r];
        }
        for (uint32_t i = 1u; i < 16u; ++i) {
            RescorePair key = arr[i];
            int32_t j = static_cast<int32_t>(i) - 1;
            while (j >= 0 && (arr[j].score < key.score || (arr[j].score == key.score && arr[j].id > key.id))) {
                arr[j + 1] = arr[j];
                --j;
            }
            arr[j + 1] = key;
        }
        lm->pred_toks[r] = (arr[0].id >= 0) ? arr[0].id : 0;
        for (uint32_t k = 0u; k < 16u; ++k) {
            lm->top16_ids[r][k] = arr[k].id;
            lm->top16_vals_bf16[r][k] = f32_to_bf16_rs(arr[k].score);
        }
    }
    l1_fence_rs(l1_out + out_page_bytes - 4u);
    noc_async_write_page(0u, o_acc, l1_out);
    noc_async_write_barrier();
}

}

void kernel_main() {
    constexpr uint32_t tall = get_compile_time_arg_val(0);
    run_lm_rescore<tall>();
}
