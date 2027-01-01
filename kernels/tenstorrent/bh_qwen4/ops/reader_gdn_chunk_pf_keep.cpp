#include <cstdint>
#include "api/dataflow/dataflow_api.h"

namespace {

constexpr uint32_t CB_S_IN = tt::CBIndex::c_0;
constexpr uint32_t CB_SN = tt::CBIndex::c_6;
constexpr uint32_t CB_INV_D = tt::CBIndex::c_8;
constexpr uint32_t CB_CTRL_RD = tt::CBIndex::c_11;
constexpr uint32_t CB_PKT = tt::CBIndex::c_16;

constexpr uint32_t PKT_TILES = 20u;
constexpr uint32_t PKT_BYTES = PKT_TILES * 2048u;

constexpr uint32_t TASK_INIT_LOAD = 1u;
constexpr uint32_t TASK_INIT_ZERO = 2u;
constexpr uint32_t TASK_BLOCK = 3u;
constexpr uint32_t TASK_FINAL = 4u;

constexpr uint32_t MODE_STAYS = 0u;
constexpr uint32_t MODE_TAKEN_UP = 1u;
constexpr uint32_t MODE_FORGOTTEN = 2u;

constexpr uint32_t ENOUGH_FIXED = 17u << 19;
constexpr uint32_t MOST_DECAY_FIXED = 40u << 19;

FORCE_INLINE uint64_t core_noc_addr(uint32_t xy, uint32_t l1_addr) {
    return get_noc_addr(xy >> 8, xy & 0xFFu, l1_addr);
}

FORCE_INLINE void zero_tile_bf16(uint32_t l1_addr) {
    uint32_t* p = reinterpret_cast<uint32_t*>(l1_addr);
    for (uint32_t i = 0u; i < 512u; ++i) {
        p[i] = 0u;
    }
}

FORCE_INLINE void fill_tile_bf16(uint32_t l1_addr, uint16_t val) {
    uint32_t v32 = (static_cast<uint32_t>(val) << 16) | val;
    uint32_t* p = reinterpret_cast<uint32_t*>(l1_addr);
    for (uint32_t i = 0u; i < 512u; ++i) {
        p[i] = v32;
    }
}

FORCE_INLINE uint32_t exp_q19_to_f32_bits(int32_t x_q19) {
    if (x_q19 == 0) {
        return 0x3F800000u;
    }
    int64_t z64 = (static_cast<int64_t>(x_q19) * 24204406LL) >> 24;
    int32_t z_q19 = static_cast<int32_t>(z64);
    int32_t n = z_q19 >> 19;
    uint32_t f = static_cast<uint32_t>(z_q19 & 0x7FFFF);
    if (n < -126) {
        return 0u;
    }
    if (n > 126) {
        n = 126;
    }
    uint32_t p = 12622u;
    p = 80683u + static_cast<uint32_t>((static_cast<uint64_t>(p) * f) >> 19);
    p = 465602u + static_cast<uint32_t>((static_cast<uint64_t>(p) * f) >> 19);
    p = 2015165u + static_cast<uint32_t>((static_cast<uint64_t>(p) * f) >> 19);
    p = 5814536u + static_cast<uint32_t>((static_cast<uint64_t>(p) * f) >> 19);
    uint32_t mant = static_cast<uint32_t>((static_cast<uint64_t>(p) * f) >> 19);
    if (mant >= 0x00800000u) {
        mant = 0u;
        ++n;
    }
    return (static_cast<uint32_t>(n + 127) << 23) | (mant & 0x007FFFFFu);
}

FORCE_INLINE void l1_fence_word(uint32_t addr) {
    const uint32_t v = *reinterpret_cast<const volatile uint32_t*>(addr);
    asm volatile("addi zero, %0, 0" :: "r"(v) : "memory");
}

}

void kernel_main() {
    constexpr auto s_ctrl_args = TensorAccessorArgs<0>();
    constexpr auto s_ss_args = TensorAccessorArgs<s_ctrl_args.next_compile_time_args_offset()>();
    constexpr auto s_sn_args = TensorAccessorArgs<s_ss_args.next_compile_time_args_offset()>();

    const uint32_t ctrl_addr = get_arg_val<uint32_t>(0);
    const uint32_t ss_addr = get_arg_val<uint32_t>(1);
    const uint32_t sn_addr = get_arg_val<uint32_t>(2);
    const uint32_t vh = get_arg_val<uint32_t>(3);
    const uint32_t n_makers = get_arg_val<uint32_t>(4);
    const uint32_t mt = get_arg_val<uint32_t>(5);
    const uint32_t ssm_tile_off = get_arg_val<uint32_t>(6);
    const uint32_t sync_l1_addr = get_arg_val<uint32_t>(7);

    uint32_t sem_addrs[4];
    for (uint32_t s = 0u; s < 4u; ++s) {
        sem_addrs[s] = get_semaphore(get_arg_val<uint32_t>(8u + s));
    }
    uint32_t maker_xy[128];
    for (uint32_t m = 0u; m < n_makers; ++m) {
        maker_xy[m] = get_arg_val<uint32_t>(12u + m);
    }

    const auto s_ctrl = TensorAccessor(s_ctrl_args, ctrl_addr);
    const auto s_ss = TensorAccessor(s_ss_args, ss_addr, 2048u);
    const auto s_sn = TensorAccessor(s_sn_args, sn_addr, 2048u);

    const uint32_t l_ctrl = get_write_ptr(CB_CTRL_RD);
    noc_async_read(s_ctrl.get_noc_addr(0u), l_ctrl, 64u);

    cb_reserve_back(CB_SN, 4u);
    const uint32_t l_sn = get_write_ptr(CB_SN);
    for (uint32_t d = 0u; d < 4u; ++d) {
        noc_async_read_page(d, s_sn, l_sn + (d << 11));
    }

    cb_reserve_back(CB_INV_D, 1u);
    const uint32_t l_invd = get_write_ptr(CB_INV_D);
    fill_tile_bf16(l_invd, 0x3C00u);
    l1_fence_word(l_invd + 2044u);
    cb_push_back(CB_INV_D, 1u);

    noc_async_read_barrier();
    invalidate_l1_cache();
    cb_push_back(CB_SN, 4u);

    const uint32_t pos0 = reinterpret_cast<const volatile uint32_t*>(l_ctrl)[1];
    const uint32_t task_ring_base = sync_l1_addr + 512u;
    uint32_t task_seq = 0u;

    const auto send_task = [&](uint32_t what, uint32_t p1, uint32_t p2, uint32_t mode) {
        const uint32_t slot_addr = task_ring_base + ((task_seq & 7u) << 6);
        volatile uint32_t* slot = reinterpret_cast<volatile uint32_t*>(slot_addr);
        if (task_seq >= 8u) {
            const uint32_t need = task_seq - 7u;
            do {
                invalidate_l1_cache();
            } while (slot[8] < need || slot[9] < need || slot[10] < need);
        }
        slot[1] = what;
        slot[2] = p1;
        slot[3] = p2;
        slot[4] = mode;
        l1_fence_word(slot_addr + 16u);
        slot[0] = task_seq + 1u;
        l1_fence_word(slot_addr);
        ++task_seq;
    };

    if (pos0 != 0u) {
        send_task(TASK_INIT_LOAD, 0u, 0u, 0u);
        const uint32_t s_base = ssm_tile_off + (vh << 4);
        for (uint32_t cj = 0u; cj < 4u; ++cj) {
            cb_reserve_back(CB_S_IN, 4u);
            const uint32_t l_si = get_write_ptr(CB_S_IN);
            for (uint32_t ri = 0u; ri < 4u; ++ri) {
                noc_async_read_page(s_base + (ri << 2) + cj, s_ss, l_si + (ri << 11));
            }
            noc_async_read_barrier();
            cb_push_back(CB_S_IN, 4u);
        }
    } else {
        send_task(TASK_INIT_ZERO, 0u, 0u, 0u);
        cb_reserve_back(CB_S_IN, 4u);
        const uint32_t l_si = get_write_ptr(CB_S_IN);
        for (uint32_t j = 0u; j < 4u; ++j) {
            zero_tile_bf16(l_si + (j << 11));
        }
        l1_fence_word(l_si + (3u << 11) + 2044u);
        cb_push_back(CB_S_IN, 4u);
    }

    const uint32_t cb_pkt_base = get_write_ptr(CB_PKT);
    volatile tt_l1_ptr uint32_t* ready_ptr = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(sync_l1_addr);
    const uint32_t kh = vh & 15u;
    const uint32_t f_idx = vh >> 4;

    uint32_t asked = 0u;
    uint32_t done = 0u;
    uint32_t a_fixed = 0u;
    uint32_t inflight_maker[2] = {0u, 0u};
    uint32_t inflight_mslot[2] = {0u, 0u};

    const auto ask_next = [&]() {
        while (asked < mt && (asked - done) < 2u) {
            if (ready_ptr[asked] == 0u) {
                break;
            }
            if (!cb_pages_reservable_at_back(CB_PKT, (asked - done + 1u) * PKT_TILES)) {
                break;
            }
            const uint32_t piece = (asked << 4) + kh;
            const uint32_t maker_id = piece % n_makers;
            const uint32_t round = piece / n_makers;
            const uint32_t mslot = ((round << 1) + f_idx) & 3u;
            const uint32_t dst_slot = asked & 3u;
            const uint32_t trid = 1u + (asked & 1u);
            noc_async_read_set_trid(trid);
            noc_async_read(
                core_noc_addr(maker_xy[maker_id], cb_pkt_base + mslot * PKT_BYTES),
                cb_pkt_base + dst_slot * PKT_BYTES,
                PKT_BYTES
            );
            inflight_maker[asked & 1u] = maker_id;
            inflight_mslot[asked & 1u] = mslot;
            ++asked;
        }
    };

    for (uint32_t tm = 0u; tm < mt; ++tm) {
        const uint32_t trid = 1u + (tm & 1u);
        do {
            invalidate_l1_cache();
            ask_next();
        } while (asked == tm || !noc_cmd_buf_ready(noc_index, read_cmd_buf) || !ncrisc_noc_read_with_transaction_id_flushed(noc_index, trid));

        const uint32_t own_fixed = ready_ptr[tm] - 1u;
        ready_ptr[tm] = 0u;
        l1_fence_word(sync_l1_addr + (tm << 2));

        const uint32_t m_id = inflight_maker[tm & 1u];
        const uint32_t m_sl = inflight_mslot[tm & 1u];
        noc_semaphore_inc(core_noc_addr(maker_xy[m_id], sem_addrs[m_sl]), 1u);

        cb_reserve_back(CB_PKT, PKT_TILES);
        cb_push_back(CB_PKT, PKT_TILES);
        ++done;

        const uint32_t after_fixed = a_fixed + own_fixed;
        uint32_t mode = MODE_STAYS;
        if (own_fixed > ENOUGH_FIXED) {
            mode = MODE_FORGOTTEN;
        } else if (after_fixed > MOST_DECAY_FIXED) {
            mode = MODE_TAKEN_UP;
        }

        const uint32_t exp_neg_a = exp_q19_to_f32_bits(-static_cast<int32_t>(a_fixed));
        uint32_t scale2 = 0x3F800000u;
        if (mode == MODE_STAYS) {
            scale2 = exp_q19_to_f32_bits(static_cast<int32_t>(after_fixed));
        } else if (mode == MODE_TAKEN_UP) {
            scale2 = exp_q19_to_f32_bits(-static_cast<int32_t>(after_fixed));
        }
        send_task(TASK_BLOCK, exp_neg_a, scale2, mode);
        a_fixed = (mode == MODE_STAYS) ? after_fixed : 0u;
    }

    noc_async_read_set_trid(0u);
    const uint32_t final_exp_neg_a = exp_q19_to_f32_bits(-static_cast<int32_t>(a_fixed));
    const uint32_t final_seq = task_seq + 1u;
    const uint32_t final_slot_addr = task_ring_base + ((task_seq & 7u) << 6);
    send_task(TASK_FINAL, final_exp_neg_a, 0u, 0u);

    volatile uint32_t* fslot = reinterpret_cast<volatile uint32_t*>(final_slot_addr);
    do {
        invalidate_l1_cache();
    } while (fslot[8] < final_seq || fslot[9] < final_seq || fslot[10] < final_seq);

    volatile uint32_t* tr = reinterpret_cast<volatile uint32_t*>(task_ring_base);
    for (uint32_t w = 0u; w < 128u; ++w) {
        tr[w] = 0u;
    }
    l1_fence_word(task_ring_base + 508u);
    noc_async_atomic_barrier();
}
