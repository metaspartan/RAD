#include <cstdint>
#include "api/dataflow/dataflow_api.h"
#include "../bh_qwen4_layout.hpp"

namespace {

constexpr uint32_t WIDE_CORES = 110u;
constexpr uint32_t W_TILE_BYTES = 576u;
constexpr uint32_t W_CHUNK_TILES = 16u;
constexpr uint32_t W_CHUNK_BYTES = W_CHUNK_TILES * W_TILE_BYTES;
constexpr uint32_t W_HALF_BYTES = 8u * W_TILE_BYTES;
constexpr uint32_t W_QUARTER_BYTES = 4u * W_TILE_BYTES;
constexpr uint32_t TRIDS = 12u;

template <uint32_t TALL>
struct BhFusedRoute {
    static constexpr uint32_t MAX_EXPS = (TALL == 32u) ? 256u : ((TALL == 16u) ? 128u : 64u);
    static constexpr uint32_t ORDER_PAD = 28u;
    static constexpr uint32_t WT_OFF = (TALL == 32u) ? 576u : ((TALL == 16u) ? 320u : 192u);
    uint32_t n_exp;
    uint32_t m_tokens;
    uint16_t exp_id[MAX_EXPS];
    uint16_t order_pad[ORDER_PAD];
    uint16_t sh_gate_bf16[TALL];
    uint16_t wt_bf16[MAX_EXPS][TALL];
};

static_assert(offsetof(BhFusedRoute<8u>, sh_gate_bf16) == 192u);
static_assert(sizeof(BhFusedRoute<8u>) == 1232u);
static_assert(offsetof(BhFusedRoute<16u>, sh_gate_bf16) == 320u);
static_assert(sizeof(BhFusedRoute<16u>) == 4448u);
static_assert(offsetof(BhFusedRoute<32u>, sh_gate_bf16) == 576u);
static_assert(sizeof(BhFusedRoute<32u>) == 17024u);

FORCE_INLINE void l1_fence(uint32_t addr) {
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

static inline uint32_t compute_last_pass_rank(uint32_t lx, uint32_t ly) {
    static constexpr uint8_t col_order[11] = {0u, 2u, 7u, 8u, 9u, 10u, 1u, 4u, 5u, 6u, 3u};
    return static_cast<uint32_t>(col_order[lx]) * 10u + (9u - ly);
}

static inline uint32_t next_unit_uid(uint32_t uid, uint32_t total_units, uint32_t last_rank) {
    uint32_t next_pass = (uid / WIDE_CORES) + 1u;
    uint32_t pass_base = next_pass * WIDE_CORES;
    if (pass_base >= total_units) {
        return total_units;
    }
    if (pass_base + WIDE_CORES > total_units) {
        return pass_base + last_rank;
    }
    return (2u * pass_base) - 1u - uid;
}

FORCE_INLINE uint32_t bf16_ukey(uint32_t u) {
    uint32_t mask = static_cast<uint32_t>(-static_cast<int32_t>(u >> 15));
    return (u ^ (mask | 0x8000u)) & 0xFFFFu;
}

FORCE_INLINE uint16_t ukey_to_bf16(uint32_t k) {
    uint32_t mask = static_cast<uint32_t>(static_cast<int32_t>(k << 16) >> 31);
    return static_cast<uint16_t>((k ^ (~mask | 0x8000u)) & 0xFFFFu);
}

FORCE_INLINE void sort_pair_desc(uint32_t& a, uint32_t& b) {
    uint32_t hi = (a > b) ? a : b;
    uint32_t lo = (a > b) ? b : a;
    a = hi;
    b = lo;
}

FORCE_INLINE void sort8_desc(uint32_t* x) {
    sort_pair_desc(x[0], x[2]);
    sort_pair_desc(x[1], x[3]);
    sort_pair_desc(x[4], x[6]);
    sort_pair_desc(x[5], x[7]);
    sort_pair_desc(x[0], x[4]);
    sort_pair_desc(x[1], x[5]);
    sort_pair_desc(x[2], x[6]);
    sort_pair_desc(x[3], x[7]);
    sort_pair_desc(x[0], x[1]);
    sort_pair_desc(x[2], x[3]);
    sort_pair_desc(x[4], x[5]);
    sort_pair_desc(x[6], x[7]);
    sort_pair_desc(x[2], x[4]);
    sort_pair_desc(x[3], x[5]);
    sort_pair_desc(x[1], x[4]);
    sort_pair_desc(x[3], x[6]);
    sort_pair_desc(x[1], x[2]);
    sort_pair_desc(x[3], x[4]);
    sort_pair_desc(x[5], x[6]);
}

FORCE_INLINE void merge8_desc(uint32_t* top, const uint32_t* x) {
#pragma GCC unroll 8
    for (uint32_t i = 0u; i < 8u; ++i) {
        if (x[i] > top[7u - i]) {
            top[7u - i] = x[i];
        }
    }
    sort_pair_desc(top[0], top[4]);
    sort_pair_desc(top[1], top[5]);
    sort_pair_desc(top[2], top[6]);
    sort_pair_desc(top[3], top[7]);
    sort_pair_desc(top[0], top[2]);
    sort_pair_desc(top[1], top[3]);
    sort_pair_desc(top[4], top[6]);
    sort_pair_desc(top[5], top[7]);
    sort_pair_desc(top[0], top[1]);
    sort_pair_desc(top[2], top[3]);
    sort_pair_desc(top[4], top[5]);
    sort_pair_desc(top[6], top[7]);
}

static inline int32_t bf16_to_q8(uint16_t u) {
    uint32_t sign = u >> 15;
    uint32_t exp = (u >> 7) & 0xFFu;
    uint32_t frac = u & 0x7Fu;
    if (exp == 0u) {
        return 0;
    }
    if (exp == 255u) {
        return sign ? -32768 : 32767;
    }
    int32_t sh = static_cast<int32_t>(exp) - 126;
    uint32_t mant = 0x80u | frac;
    uint32_t mag = 0u;
    if (sh >= 0) {
        if (sh >= 16) {
            mag = 32767u;
        } else {
            mag = mant << sh;
            if (mag > 32767u) {
                mag = 32767u;
            }
        }
    } else {
        int32_t rsh = -sh;
        if (rsh < 8) {
            mag = mant >> rsh;
        }
    }
    return sign ? -static_cast<int32_t>(mag) : static_cast<int32_t>(mag);
}

static inline uint32_t exp_neg_q8_to_q15(int32_t d_q8) {
    if (d_q8 >= 0) {
        return 32768u;
    }
    uint32_t neg = static_cast<uint32_t>(-d_q8);
    if (neg >= 4096u) {
        return 0u;
    }
    uint32_t x2 = (neg * 94548u) >> 16;
    uint32_t k = x2 >> 8;
    if (k >= 15u) {
        return 0u;
    }
    static const uint16_t exp2_neg_lut[17] = {
        32768u, 31379u, 30048u, 28775u, 27555u, 26387u, 25268u, 24197u,
        23170u, 22188u, 21247u, 20347u, 19484u, 18658u, 17867u, 17109u, 16384u
    };
    uint32_t frac = x2 & 0xFFu;
    uint32_t idx = frac >> 4;
    uint32_t sub = frac & 0xFu;
    uint32_t y0 = exp2_neg_lut[idx];
    uint32_t y1 = exp2_neg_lut[idx + 1u];
    uint32_t val = y0 - (((y0 - y1) * sub) >> 4);
    return val >> k;
}

static inline uint16_t q16_prob_to_bf16(uint32_t v) {
    if (v == 0u) {
        return 0u;
    }
    if (v >= 65536u) {
        return 0x3F80u;
    }
    uint32_t lz = static_cast<uint32_t>(__builtin_clz(v));
    uint32_t bit = 31u - lz;
    uint32_t exp = 127u - (16u - bit);
    uint32_t mant = (bit >= 7u) ? ((v >> (bit - 7u)) & 0x7Fu) : ((v << (7u - bit)) & 0x7Fu);
    return static_cast<uint16_t>((exp << 7) | mant);
}

template <uint32_t TALL>
static inline void find_tile_row_top8(uint32_t r_src, uint32_t r, uint32_t* out8) {
    const uint16_t* tile = reinterpret_cast<const uint16_t*>(r_src);
    uint32_t row_off0;
    uint32_t row_off1;
    if constexpr (TALL == 32u) {
        row_off0 = (r < 16u) ? (r << 4) : (512u + ((r - 16u) << 4));
        row_off1 = row_off0 + 256u;
    } else {
        row_off0 = r << 4;
        row_off1 = (TALL * 16u) + row_off0;
    }
    const uint32_t* row0 = reinterpret_cast<const uint32_t*>(tile + row_off0);
    const uint32_t* row1 = reinterpret_cast<const uint32_t*>(tile + row_off1);
    uint32_t top[8];
    uint32_t x[8];
    auto load8 = [](const uint32_t* src, uint32_t ic0, uint32_t* dst) {
        uint32_t w0 = src[0];
        uint32_t w1 = src[1];
        uint32_t w2 = src[2];
        uint32_t w3 = src[3];
        dst[0] = (bf16_ukey(w0 & 0xFFFFu) << 16) | ic0;
        dst[1] = (bf16_ukey(w0 >> 16) << 16) | (ic0 - 1u);
        dst[2] = (bf16_ukey(w1 & 0xFFFFu) << 16) | (ic0 - 2u);
        dst[3] = (bf16_ukey(w1 >> 16) << 16) | (ic0 - 3u);
        dst[4] = (bf16_ukey(w2 & 0xFFFFu) << 16) | (ic0 - 4u);
        dst[5] = (bf16_ukey(w2 >> 16) << 16) | (ic0 - 5u);
        dst[6] = (bf16_ukey(w3 & 0xFFFFu) << 16) | (ic0 - 6u);
        dst[7] = (bf16_ukey(w3 >> 16) << 16) | (ic0 - 7u);
    };
    load8(row0, 32u, top);
    sort8_desc(top);
    load8(row0 + 4u, 24u, x);
    sort8_desc(x);
    merge8_desc(top, x);
    load8(row1, 16u, x);
    sort8_desc(x);
    merge8_desc(top, x);
    load8(row1 + 4u, 8u, x);
    sort8_desc(x);
    merge8_desc(top, x);
#pragma GCC unroll 8
    for (uint32_t i = 0u; i < 8u; ++i) {
        out8[i] = top[i];
    }
}

static inline void merge_row_top8_ids(
    uint32_t offers_base,
    uint16_t* out_ids,
    uint16_t* out_logits
) {
    uint32_t head[8];
    uint32_t cur[8] = {0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u};
#pragma GCC unroll 8
    for (uint32_t ti = 0u; ti < 8u; ++ti) {
        uint32_t v = *reinterpret_cast<const uint32_t*>(offers_base + (ti << 5));
        uint32_t k = v >> 16;
        uint32_t e = (ti << 5) + (32u - (v & 63u));
        head[ti] = (k << 16) | (256u - e);
    }
    for (uint32_t out_i = 0u; out_i < 8u; ++out_i) {
        uint32_t best_v = head[0];
        uint32_t best_ti = 0u;
#pragma GCC unroll 7
        for (uint32_t ti = 1u; ti < 8u; ++ti) {
            if (head[ti] > best_v) {
                best_v = head[ti];
                best_ti = ti;
            }
        }
        out_ids[out_i] = static_cast<uint16_t>(256u - (best_v & 0xFFFFu));
        out_logits[out_i] = ukey_to_bf16(best_v >> 16);
        uint32_t nj = ++cur[best_ti];
        if (nj < 8u) {
            uint32_t v = *reinterpret_cast<const uint32_t*>(offers_base + (best_ti << 5) + (nj << 2));
            uint32_t k = v >> 16;
            uint32_t e = (best_ti << 5) + (32u - (v & 63u));
            head[best_ti] = (k << 16) | (256u - e);
        } else {
            head[best_ti] = 0u;
        }
    }
}

static inline void softmax_top8_bf16(const uint16_t* logits, uint16_t* out_wts) {
    int32_t qv[8];
#pragma GCC unroll 8
    for (uint32_t i = 0u; i < 8u; ++i) {
        qv[i] = bf16_to_q8(logits[i]);
    }
    int32_t max_q = qv[0];
    uint32_t wq[8];
    uint32_t sum = 0u;
#pragma GCC unroll 8
    for (uint32_t i = 0u; i < 8u; ++i) {
        uint32_t ew = exp_neg_q8_to_q15(qv[i] - max_q);
        wq[i] = ew;
        sum += ew;
    }
    uint32_t inv_sum = (sum > 0u) ? (0x40000000u / sum) : 0u;
#pragma GCC unroll 8
    for (uint32_t i = 0u; i < 8u; ++i) {
        uint32_t prob_q16 = (sum > 0u) ? ((wq[i] * inv_sum) >> 14) : 8192u;
        out_wts[i] = q16_prob_to_bf16(prob_q16);
    }
}

FORCE_INLINE uint32_t unpack_xy(uint32_t arg_base, uint32_t idx) {
    uint32_t pk = get_common_arg_val<uint32_t>(arg_base + (idx >> 1));
    return ((idx & 1u) != 0u) ? (pk >> 16) : (pk & 0xFFFFu);
}

template <
    uint32_t CB_W_CHUNKS,
    uint32_t HAS_SH,
    uint32_t SH_DN_RM,
    uint32_t SH_DN_SUB4,
    uint32_t ROUTER_BFP8,
    uint32_t ROUTER_NT,
    uint32_t MOE_16U,
    uint32_t TALL
>
static inline void run_reader_moe_dec_fused() {
    static_assert(TALL == 8u || TALL == 16u || TALL == 32u);
    constexpr uint32_t X_TILE_BYTES = TALL * 32u * 2u;
    constexpr uint32_t X_TILE_SHIFT = (TALL == 32u) ? 11u : ((TALL == 16u) ? 10u : 9u);
    constexpr uint32_t X_HALF_BYTES = 32u * X_TILE_BYTES;
    constexpr uint32_t PART_BYTES = TALL * 32u * 4u;
    constexpr uint32_t MAX_FUSED_EXPS = BhFusedRoute<TALL>::MAX_EXPS;
    constexpr uint32_t R_OUT_BYTES = TALL * 32u * 2u;

    const uint32_t lx = get_absolute_logical_x();
    const uint32_t ly = get_absolute_logical_y();
    const uint32_t me = ly * 11u + lx;
    const uint32_t core_num = (100u * lx + 11u * ly) % 110u;

    constexpr uint32_t SH_UNITS = (HAS_SH != 0u) ? ((MOE_16U != 0u) ? 16u : 8u) : 0u;
    constexpr uint32_t ROUTER_BASE = (SH_UNITS > 0u) ? SH_UNITS : 1u;
    constexpr uint32_t GROUPS_PER_UNIT = (MOE_16U != 0u) ? 12u : 24u;
    constexpr uint32_t UNIT_SHIFT = (MOE_16U != 0u) ? 4u : 3u;
    constexpr uint32_t UNIT_MASK = (MOE_16U != 0u) ? 15u : 7u;
    constexpr uint32_t PICK_BASE = ROUTER_BASE + ROUTER_NT;
    constexpr uint32_t MERGE_BASE = PICK_BASE + 24u;

    const bool is_router = (core_num >= ROUTER_BASE && core_num < PICK_BASE);
    const bool is_picker = (core_num >= PICK_BASE && core_num < MERGE_BASE);
    const bool is_merger = (core_num >= MERGE_BASE && core_num < MERGE_BASE + 8u);

    uint32_t x_addr = get_common_arg_val<uint32_t>(0);
    uint32_t ctrl_addr = get_common_arg_val<uint32_t>(1);
    uint32_t w_router_addr = get_common_arg_val<uint32_t>(2);
    uint32_t w_gu_addr = get_common_arg_val<uint32_t>(3);
    uint32_t w_dn_addr = get_common_arg_val<uint32_t>(4);
    uint32_t sh_gu_addr = get_common_arg_val<uint32_t>(5);
    uint32_t sh_dn_addr = get_common_arg_val<uint32_t>(6);
    uint32_t exp_gu_stride = get_common_arg_val<uint32_t>(7);
    uint32_t exp_dn_stride = get_common_arg_val<uint32_t>(8);
    uint32_t m_override = get_common_arg_val<uint32_t>(9);
    uint32_t c0_xy = get_common_arg_val<uint32_t>(10);
    uint32_t c109_xy = get_common_arg_val<uint32_t>(11);
    uint32_t c0_x = (c0_xy >> 8) & 0xFFu;
    uint32_t c0_y = c0_xy & 0xFFu;
    uint32_t c109_x = (c109_xy >> 8) & 0xFFu;
    uint32_t c109_y = c109_xy & 0xFFu;
    uint32_t ax0 = get_common_arg_val<uint32_t>(12);
    uint32_t ay0 = get_common_arg_val<uint32_t>(13);
    uint32_t ax1 = get_common_arg_val<uint32_t>(14);
    uint32_t ay1 = get_common_arg_val<uint32_t>(15);
    uint32_t bx0 = get_common_arg_val<uint32_t>(16);
    uint32_t by0 = get_common_arg_val<uint32_t>(17);
    uint32_t bx1 = get_common_arg_val<uint32_t>(18);
    uint32_t by1 = get_common_arg_val<uint32_t>(19);
    uint32_t cx0 = get_common_arg_val<uint32_t>(20);
    uint32_t cy0 = get_common_arg_val<uint32_t>(21);
    uint32_t cx1 = get_common_arg_val<uint32_t>(22);
    uint32_t cy1 = get_common_arg_val<uint32_t>(23);
    uint32_t dx0 = get_common_arg_val<uint32_t>(24);
    uint32_t dy0 = get_common_arg_val<uint32_t>(25);
    uint32_t dx1 = get_common_arg_val<uint32_t>(26);
    uint32_t dy1 = get_common_arg_val<uint32_t>(27);
    uint32_t sem_x_rdy_id = get_common_arg_val<uint32_t>(28);
    uint32_t sem_x_go_id = get_common_arg_val<uint32_t>(29);
    uint32_t sem_rt_rdy_id = get_common_arg_val<uint32_t>(30);
    uint32_t sem_rt_go_id = get_common_arg_val<uint32_t>(31);
    uint32_t sem_r_tile_id = get_common_arg_val<uint32_t>(32);
    uint32_t sem_r_half_id = get_common_arg_val<uint32_t>(33);
    uint32_t sem_valid_id = get_common_arg_val<uint32_t>(34);
    uint32_t sem_moe_arr_id = get_common_arg_val<uint32_t>(35);

    uint8_t red_x[64];
    uint8_t red_y[64];
    for (uint32_t i = 0u; i < 32u; ++i) {
        uint32_t pk = get_common_arg_val<uint32_t>(45u + i);
        red_x[i << 1] = static_cast<uint8_t>((pk >> 8) & 0xFFu);
        red_y[i << 1] = static_cast<uint8_t>(pk & 0xFFu);
        red_x[(i << 1) + 1u] = static_cast<uint8_t>((pk >> 24) & 0xFFu);
        red_y[(i << 1) + 1u] = static_cast<uint8_t>((pk >> 16) & 0xFFu);
    }

    constexpr uint32_t ctrl_page_bytes = static_cast<uint32_t>(sizeof(BhCtrlHeader));
    constexpr auto x_args = TensorAccessorArgs<8>();
    const auto x_acc = TensorAccessor(x_args, x_addr, 2048u);
    constexpr auto ctrl_args = TensorAccessorArgs<x_args.next_compile_time_args_offset()>();
    const auto ctrl_acc = TensorAccessor(ctrl_args, ctrl_addr, ctrl_page_bytes);

    constexpr tt::CBIndex cb_x = tt::CBIndex::c_0;
    constexpr tt::CBIndex cb_w0 = tt::CBIndex::c_1;
    constexpr tt::CBIndex cb_route = tt::CBIndex::c_3;
    constexpr tt::CBIndex cb_rw0 = tt::CBIndex::c_5;
    constexpr tt::CBIndex cb_parts = tt::CBIndex::c_6;
    constexpr tt::CBIndex cb_r_out = tt::CBIndex::c_8;
    constexpr tt::CBIndex cb_sum = tt::CBIndex::c_16;

    const uint32_t sem_x_rdy_addr = get_semaphore(sem_x_rdy_id);
    const uint32_t sem_x_go_addr = get_semaphore(sem_x_go_id);
    const uint32_t sem_rt_rdy_addr = get_semaphore(sem_rt_rdy_id);
    const uint32_t sem_rt_go_addr = get_semaphore(sem_rt_go_id);
    const uint32_t sem_r_tile_addr = get_semaphore(sem_r_tile_id);
    const uint32_t sem_r_half_addr = get_semaphore(sem_r_half_id);
    const uint32_t sem_valid_addr = get_semaphore(sem_valid_id);
    const uint32_t sem_moe_arr_addr = get_semaphore(sem_moe_arr_id);
    volatile tt_l1_ptr uint32_t* sem_x_rdy_ptr = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(sem_x_rdy_addr);
    volatile tt_l1_ptr uint32_t* sem_x_go_ptr = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(sem_x_go_addr);
    volatile tt_l1_ptr uint32_t* sem_rt_rdy_ptr = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(sem_rt_rdy_addr);
    volatile tt_l1_ptr uint32_t* sem_rt_go_ptr = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(sem_rt_go_addr);
    volatile tt_l1_ptr uint32_t* sem_r_tile_ptr = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(sem_r_tile_addr);
    volatile tt_l1_ptr uint32_t* sem_r_half_ptr = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(sem_r_half_addr);

    cb_reserve_back(cb_route, 1u);
    const uint32_t l1_route = get_write_ptr(cb_route);
    cb_reserve_back(cb_x, 64u);
    const uint32_t l1_x = get_write_ptr(cb_x);
    const uint32_t w_base = get_write_ptr(cb_w0);
    const uint32_t parts_base = get_write_ptr(cb_parts);
    const uint32_t sum_base = get_write_ptr(cb_sum);

    if (me != 0u && me < 64u && (me & 1u) == 0u) {
        uint64_t x_noc = x_acc.get_noc_addr(me);
        uint32_t my_x = l1_x + (me << X_TILE_SHIFT);
        if constexpr (TALL == 32u) {
            noc_async_read_one_packet(x_noc, my_x, 2048u);
        } else if constexpr (TALL == 16u) {
            noc_async_read_one_packet(x_noc, my_x, 1024u);
        } else {
            noc_async_read_one_packet(x_noc, my_x, 256u);
            noc_async_read_one_packet(x_noc + 512u, my_x + 256u, 256u);
        }
        noc_async_read_barrier();
        noc_async_write_one_packet(my_x, get_noc_addr(c0_x, c0_y, my_x), X_TILE_BYTES);
        noc_async_write_barrier();
        uint32_t rdy_sem = (me < 32u) ? sem_x_rdy_addr : sem_rt_rdy_addr;
        noc_semaphore_inc(get_noc_addr(c0_x, c0_y, rdy_sem), 1u);
    }

    uint32_t x_state = 0u;
    bool order_ready = false;
    bool wt_pushed = false;

    if (me == 0u) {
        uint64_t x_noc0 = x_acc.get_noc_addr(0u);
        if constexpr (TALL == 32u) {
            noc_async_read_one_packet(x_noc0, l1_x, 2048u);
        } else if constexpr (TALL == 16u) {
            noc_async_read_one_packet(x_noc0, l1_x, 1024u);
        } else {
            noc_async_read_one_packet(x_noc0, l1_x, 256u);
            noc_async_read_one_packet(x_noc0 + 512u, l1_x + 256u, 256u);
        }
        volatile tt_l1_ptr uint32_t* x_flags = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(sum_base);
        x_flags[0] = 1u;
        x_flags[16] = 2u;
        l1_fence(sum_base);
        l1_fence(sum_base + 64u);
        noc_async_read_barrier();
        noc_semaphore_wait(sem_x_rdy_ptr, 31u);
        noc_semaphore_set(sem_x_rdy_ptr, 0u);
        l1_fence(sem_x_rdy_addr);
        bh_mcast_write(l1_x, get_noc_multicast_addr(ax0, ay0, ax1, ay1, l1_x), X_HALF_BYTES, 10u);
        bh_mcast_write(l1_x, get_noc_multicast_addr(bx0, by0, bx1, by1, l1_x), X_HALF_BYTES, 99u);
        noc_async_write_barrier();
        bh_mcast_flag(sum_base, get_noc_multicast_addr(ax0, ay0, ax1, ay1, sem_x_go_addr), 10u);
        bh_mcast_flag(sum_base, get_noc_multicast_addr(bx0, by0, bx1, by1, sem_x_go_addr), 99u);
        noc_semaphore_wait(sem_rt_rdy_ptr, 32u);
        noc_semaphore_set(sem_rt_rdy_ptr, 0u);
        l1_fence(sem_rt_rdy_addr);
        bh_mcast_write(l1_x + X_HALF_BYTES, get_noc_multicast_addr(ax0, ay0, ax1, ay1, l1_x + X_HALF_BYTES), X_HALF_BYTES, 10u);
        bh_mcast_write(l1_x + X_HALF_BYTES, get_noc_multicast_addr(bx0, by0, bx1, by1, l1_x + X_HALF_BYTES), X_HALF_BYTES, 99u);
        noc_async_write_barrier();
        bh_mcast_flag(sum_base + 64u, get_noc_multicast_addr(ax0, ay0, ax1, ay1, sem_x_go_addr), 10u);
        bh_mcast_flag(sum_base + 64u, get_noc_multicast_addr(bx0, by0, bx1, by1, sem_x_go_addr), 99u);
        noc_async_writes_flushed();
        cb_push_back(cb_x, 64u);
        x_state = 2u;
    } else if (is_router) {
        constexpr uint32_t R_TILE_BYTES = (ROUTER_BFP8 != 0u) ? 1088u : 576u;
        constexpr uint32_t R_CHUNK_TILES = 16u;
        constexpr uint32_t R_CHUNK_BYTES = R_CHUNK_TILES * R_TILE_BYTES;
        constexpr uint32_t R_N0_BYTES = (ROUTER_BFP8 != 0u) ? (8u * R_TILE_BYTES + 512u) : (8u * R_TILE_BYTES + 256u);
        uint32_t r_pk = get_common_arg_val<uint32_t>(36u + (core_num - ROUTER_BASE));
        uint32_t r_bank = r_pk & 0xFu;
        uint32_t r_tile_n = (r_pk >> 4) & 0xFu;
        uint32_t r_boff = (r_pk >> 8) << 6;
        const uint32_t rw_base = get_write_ptr(cb_rw0);
        for (uint32_t ck = 0u; ck < 4u; ++ck) {
            uint32_t dst = rw_base + ck * R_CHUNK_BYTES;
            noc_async_read_set_trid(1u + ck);
            uint64_t src = get_noc_addr_from_bank_id<true>(r_bank, w_router_addr + r_boff + ck * R_CHUNK_BYTES);
            noc_async_read_one_packet(src, dst, R_N0_BYTES);
        }
        uint32_t handed = 0u;
        while (handed < 4u) {
            if (x_state < 2u) {
                invalidate_l1_cache();
                uint32_t xv = *sem_x_go_ptr;
                if (xv >= 2u) {
                    noc_semaphore_set(sem_x_go_ptr, 0u);
                    l1_fence(sem_x_go_addr);
                    cb_push_back(cb_x, (x_state == 0u) ? 64u : 32u);
                    x_state = 2u;
                } else if (xv == 1u && x_state == 0u) {
                    cb_push_back(cb_x, 32u);
                    x_state = 1u;
                }
            }
            if (noc_cmd_buf_ready(noc_index, read_cmd_buf) &&
                ncrisc_noc_read_with_transaction_id_flushed(noc_index, 1u + handed)) {
                cb_push_back(cb_rw0, R_CHUNK_TILES);
                ++handed;
            }
        }
        noc_async_read_barrier();
        while (!noc_cmd_buf_ready(noc_index, read_cmd_buf)) {
        }
        noc_async_read_set_trid(0u);
        if (x_state < 2u) {
            noc_semaphore_wait(sem_x_go_ptr, 2u);
            noc_semaphore_set(sem_x_go_ptr, 0u);
            l1_fence(sem_x_go_addr);
            cb_push_back(cb_x, (x_state == 0u) ? 64u : 32u);
            x_state = 2u;
        }
        if (r_tile_n < 8u) {
            noc_semaphore_wait(sem_r_half_ptr, 1u);
            invalidate_l1_cache();
            const volatile uint32_t* meta = reinterpret_cast<const volatile uint32_t*>(sum_base + 256u);
            uint32_t r_src = meta[0];
            uint32_t p0_xy = unpack_xy(77u, r_tile_n * 3u);
            uint32_t p0_x = (p0_xy >> 8) & 0xFFu;
            uint32_t p0_y = p0_xy & 0xFFu;
            uint32_t dst_rout = get_write_ptr(cb_r_out);
            noc_async_write_one_packet(r_src, get_noc_addr(p0_x, p0_y, dst_rout), R_OUT_BYTES);
            noc_async_write_barrier();
            noc_semaphore_inc(get_noc_addr(p0_x, p0_y, sem_r_tile_addr), 1u);

            uint32_t* out0 = reinterpret_cast<uint32_t*>(sum_base);
            find_tile_row_top8<TALL>(r_src, 6u, out0);
            if constexpr (TALL == 32u) {
                find_tile_row_top8<TALL>(r_src, 14u, out0 + 8u);
                find_tile_row_top8<TALL>(r_src, 22u, out0 + 16u);
                find_tile_row_top8<TALL>(r_src, 30u, out0 + 24u);
                l1_fence(sum_base + 124u);
            } else if constexpr (TALL == 16u) {
                find_tile_row_top8<TALL>(r_src, 14u, out0 + 8u);
                l1_fence(sum_base + 60u);
            } else {
                l1_fence(sum_base + 28u);
            }
            noc_semaphore_set(sem_r_half_ptr, 2u);
            l1_fence(sem_r_half_addr);

            uint32_t m6_xy = unpack_xy(89u, 6u);
            uint32_t m6_x = (m6_xy >> 8) & 0xFFu;
            uint32_t m6_y = m6_xy & 0xFFu;
            noc_async_write_one_packet(sum_base, get_noc_addr(m6_x, m6_y, sum_base + (r_tile_n << 5)), 32u);
            if constexpr (TALL >= 16u) {
                noc_async_write_one_packet(sum_base + 32u, get_noc_addr(m6_x, m6_y, sum_base + 256u + (r_tile_n << 5)), 32u);
            }
            if constexpr (TALL == 32u) {
                noc_async_write_one_packet(sum_base + 64u, get_noc_addr(m6_x, m6_y, sum_base + 512u + (r_tile_n << 5)), 32u);
                noc_async_write_one_packet(sum_base + 96u, get_noc_addr(m6_x, m6_y, sum_base + 768u + (r_tile_n << 5)), 32u);
            }
            noc_async_write_barrier();
            noc_semaphore_inc(get_noc_addr(m6_x, m6_y, sem_r_tile_addr), (TALL == 32u) ? 2u : 1u);
            if constexpr (TALL >= 16u) {
                noc_semaphore_inc(get_noc_addr(m6_x, m6_y, sem_r_half_addr), (TALL == 32u) ? 2u : 1u);
            }
        }
    } else if (is_picker) {
        uint32_t p_idx = core_num - PICK_BASE;
        uint32_t c = p_idx / 3u;
        uint32_t h = p_idx - c * 3u;
        uint32_t r0 = h << 1;
        while (*sem_r_tile_ptr == 0u) {
            invalidate_l1_cache();
            if (x_state < 2u && *sem_x_go_ptr >= 2u) {
                noc_semaphore_set(sem_x_go_ptr, 0u);
                l1_fence(sem_x_go_addr);
                cb_push_back(cb_x, 64u);
                x_state = 2u;
            }
        }
        noc_semaphore_set(sem_r_tile_ptr, 0u);
        l1_fence(sem_r_tile_addr);
        noc_semaphore_set(sem_r_half_ptr, 1u);
        l1_fence(sem_r_half_addr);
        invalidate_l1_cache();

        uint32_t r_src = get_write_ptr(cb_r_out);
        uint32_t* out0 = reinterpret_cast<uint32_t*>(sum_base);
        find_tile_row_top8<TALL>(r_src, r0, out0);
        if constexpr (TALL == 32u) {
            find_tile_row_top8<TALL>(r_src, r0 + 8u, out0 + 8u);
            find_tile_row_top8<TALL>(r_src, r0 + 16u, out0 + 16u);
            find_tile_row_top8<TALL>(r_src, r0 + 24u, out0 + 24u);
            l1_fence(sum_base + 124u);
        } else if constexpr (TALL == 16u) {
            find_tile_row_top8<TALL>(r_src, r0 + 8u, out0 + 8u);
            l1_fence(sum_base + 60u);
        } else {
            l1_fence(sum_base + 28u);
        }
        uint32_t m_xy = unpack_xy(89u, r0);
        uint32_t m_x = (m_xy >> 8) & 0xFFu;
        uint32_t m_y = m_xy & 0xFFu;
        noc_async_write_one_packet(sum_base, get_noc_addr(m_x, m_y, sum_base + (c << 5)), 32u);
        if constexpr (TALL >= 16u) {
            noc_async_write_one_packet(sum_base + 32u, get_noc_addr(m_x, m_y, sum_base + 256u + (c << 5)), 32u);
        }
        if constexpr (TALL == 32u) {
            noc_async_write_one_packet(sum_base + 64u, get_noc_addr(m_x, m_y, sum_base + 512u + (c << 5)), 32u);
            noc_async_write_one_packet(sum_base + 96u, get_noc_addr(m_x, m_y, sum_base + 768u + (c << 5)), 32u);
        }
        noc_async_write_barrier();
        noc_semaphore_inc(get_noc_addr(m_x, m_y, sem_r_tile_addr), (TALL == 32u) ? 2u : 1u);
        if constexpr (TALL >= 16u) {
            noc_semaphore_inc(get_noc_addr(m_x, m_y, sem_r_half_addr), (TALL == 32u) ? 2u : 1u);
        }
    } else if (is_merger) {
        uint32_t r = core_num - MERGE_BASE;
        constexpr uint32_t NEED_OFFERS = (TALL == 32u) ? 16u : 8u;
        constexpr uint32_t C109_WTS_OFF = (TALL == 32u) ? 512u : 256u;
        constexpr uint32_t SCR_IDS_OFF = (TALL == 32u) ? 1024u : 512u;
        constexpr uint32_t SCR_WTS_OFF = (TALL == 32u) ? 1056u : 544u;
        while (*sem_r_tile_ptr < NEED_OFFERS) {
            invalidate_l1_cache();
            if (x_state < 2u && *sem_x_go_ptr >= 2u) {
                noc_semaphore_set(sem_x_go_ptr, 0u);
                l1_fence(sem_x_go_addr);
                cb_push_back(cb_x, 64u);
                x_state = 2u;
            }
        }
        noc_semaphore_set(sem_r_tile_ptr, 0u);
        l1_fence(sem_r_tile_addr);
        invalidate_l1_cache();

        uint16_t* ids_out = reinterpret_cast<uint16_t*>(sum_base + SCR_IDS_OFF);
        uint16_t logits[8];
        merge_row_top8_ids(sum_base, ids_out, logits);
        l1_fence(sum_base + SCR_IDS_OFF + 12u);
        noc_async_write_one_packet(sum_base + SCR_IDS_OFF, get_noc_addr(c109_x, c109_y, sum_base + (r << 4)), 16u);
        noc_async_write_barrier();
        noc_semaphore_inc(get_noc_addr(c109_x, c109_y, sem_r_tile_addr), 1u);

        uint16_t* wts_out = reinterpret_cast<uint16_t*>(sum_base + SCR_WTS_OFF);
        softmax_top8_bf16(logits, wts_out);
        l1_fence(sum_base + SCR_WTS_OFF + 12u);
        noc_async_write_one_packet(sum_base + SCR_WTS_OFF, get_noc_addr(c109_x, c109_y, sum_base + C109_WTS_OFF + (r << 4)), 16u);
        noc_async_write_barrier();
        noc_semaphore_inc(get_noc_addr(c109_x, c109_y, sem_rt_rdy_addr), 1u);

        if constexpr (TALL == 32u) {
            uint32_t r2 = r + 16u;
            merge_row_top8_ids(sum_base + 512u, ids_out, logits);
            l1_fence(sum_base + SCR_IDS_OFF + 12u);
            noc_async_write_one_packet(sum_base + SCR_IDS_OFF, get_noc_addr(c109_x, c109_y, sum_base + (r2 << 4)), 16u);
            noc_async_write_barrier();
            noc_semaphore_inc(get_noc_addr(c109_x, c109_y, sem_r_tile_addr), 1u);

            softmax_top8_bf16(logits, wts_out);
            l1_fence(sum_base + SCR_WTS_OFF + 12u);
            noc_async_write_one_packet(sum_base + SCR_WTS_OFF, get_noc_addr(c109_x, c109_y, sum_base + C109_WTS_OFF + (r2 << 4)), 16u);
            noc_async_write_barrier();
            noc_semaphore_inc(get_noc_addr(c109_x, c109_y, sem_rt_rdy_addr), 1u);
        }
    } else if (me == 109u) {
        const uint32_t l1_ids_gather = sum_base;
        const uint32_t l1_ctrl = sum_base + ((TALL == 32u) ? 1088u : 576u);
        const uint32_t l1_exp_slot = sum_base + ((TALL == 32u) ? 1152u : 640u);
        const uint32_t l1_meta_109 = sum_base + ((TALL == 32u) ? 1408u : 896u);
        if (m_override == 0u) {
            noc_async_read(ctrl_acc.get_noc_addr(0u), l1_ctrl, 64u);
        }
        uint32_t m_tokens = m_override;
        if (m_override == 0u) {
            noc_async_read_barrier();
            invalidate_l1_cache();
            const BhCtrlHeader* ctrl = reinterpret_cast<const BhCtrlHeader*>(l1_ctrl);
            m_tokens = ctrl->m_tokens;
        }
        if (m_tokens > TALL) {
            m_tokens = TALL;
        }

        while (*sem_r_tile_ptr < TALL) {
            invalidate_l1_cache();
            if (x_state < 2u && *sem_x_go_ptr >= 2u) {
                noc_semaphore_set(sem_x_go_ptr, 0u);
                l1_fence(sem_x_go_addr);
                cb_push_back(cb_x, 64u);
                x_state = 2u;
            }
        }
        noc_semaphore_set(sem_r_tile_ptr, 0u);
        l1_fence(sem_r_tile_addr);
        invalidate_l1_cache();

        uint32_t used[8] = {0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u};
        for (uint32_t r = 0u; r < m_tokens; ++r) {
            const uint16_t* row = reinterpret_cast<const uint16_t*>(l1_ids_gather + (r << 4));
#pragma GCC unroll 8
            for (uint32_t i = 0u; i < 8u; ++i) {
                uint32_t e = static_cast<uint32_t>(row[i]);
                if (e < BH_N_EXPERTS) {
                    used[e >> 5] |= (1u << (e & 31u));
                }
            }
        }
        BhFusedRoute<TALL>* rt = reinterpret_cast<BhFusedRoute<TALL>*>(l1_route);
        uint8_t* exp_slot = reinterpret_cast<uint8_t*>(l1_exp_slot);
        uint32_t n_exp = 0u;
        for (uint32_t b = 0u; b < 8u; ++b) {
            uint32_t bits = used[b];
            while (bits != 0u) {
                uint32_t bit = static_cast<uint32_t>(__builtin_ctz(bits));
                bits &= bits - 1u;
                uint32_t e = (b << 5) | bit;
                if (n_exp < MAX_FUSED_EXPS) {
                    uint32_t gi = n_exp++;
                    exp_slot[e] = static_cast<uint8_t>(gi);
                    rt->exp_id[gi] = static_cast<uint16_t>(e);
                }
            }
        }
        rt->n_exp = n_exp;
        rt->m_tokens = m_tokens;
        volatile uint32_t* meta109 = reinterpret_cast<volatile uint32_t*>(l1_meta_109);
        meta109[0] = n_exp;
        meta109[1] = m_tokens;
        uint32_t order_bytes = (8u + (n_exp << 1) + 63u) & ~63u;
        l1_fence(l1_route + order_bytes - 4u);
        l1_fence(l1_meta_109 + 4u);
        noc_semaphore_set(sem_r_half_ptr, 1u);
        l1_fence(sem_r_half_addr);

        bh_mcast_write(l1_route, get_noc_multicast_addr(cx0, cy0, cx1, cy1, l1_route), order_bytes, 99u);
        bh_mcast_write(l1_route, get_noc_multicast_addr(dx0, dy0, dx1, dy1, l1_route), order_bytes, 10u);
        noc_async_write_barrier();
        bh_mcast_flag(sem_valid_addr, get_noc_multicast_addr(cx0, cy0, cx1, cy1, sem_rt_go_addr), 99u);
        bh_mcast_flag(sem_valid_addr, get_noc_multicast_addr(dx0, dy0, dx1, dy1, sem_rt_go_addr), 10u);
        noc_async_writes_flushed();
        order_ready = true;
    }

    bool do_shared = (HAS_SH != 0u) && (core_num < SH_UNITS);
    uint32_t slot = 0u;

    if constexpr (HAS_SH != 0u) {
        if (do_shared) {
            constexpr uint32_t sh_window = 4u;
            constexpr uint32_t sh_n0_bytes = W_QUARTER_BYTES + 128u;
            uint32_t u = core_num;
            uint32_t g = 0u;
            uint32_t j = 2u;
            uint32_t cur_g = 0u;
            uint32_t cur_dst = 0u;
            uint32_t trid_start = 1u;
            uint32_t trid_hand = 1u;
            uint32_t started = 0u;
            uint32_t handed = 0u;
            while (g < GROUPS_PER_UNIT || j < 2u || handed < started) {
                if (x_state < 2u || !order_ready || !wt_pushed) {
                    invalidate_l1_cache();
                    if (x_state < 2u && *sem_x_go_ptr >= 2u) {
                        noc_semaphore_set(sem_x_go_ptr, 0u);
                        l1_fence(sem_x_go_addr);
                        cb_push_back(cb_x, 64u);
                        x_state = 2u;
                    }
                    if (!order_ready && *sem_rt_go_ptr != 0u) {
                        noc_semaphore_set(sem_rt_go_ptr, 0u);
                        l1_fence(sem_rt_go_addr);
                        noc_semaphore_set(sem_r_half_ptr, 1u);
                        l1_fence(sem_r_half_addr);
                        order_ready = true;
                    }
                    if (!wt_pushed && *sem_x_rdy_ptr != 0u) {
                        noc_semaphore_set(sem_x_rdy_ptr, 0u);
                        l1_fence(sem_x_rdy_addr);
                        cb_push_back(cb_route, 1u);
                        wt_pushed = true;
                    }
                }
                bool cmd_ready = noc_cmd_buf_ready(noc_index, read_cmd_buf);
                if (cmd_ready && handed < started &&
                    (handed + 1u < started || j == 2u) &&
                    ncrisc_noc_read_with_transaction_id_flushed(noc_index, trid_hand)) {
                    cb_push_back(cb_w0, W_CHUNK_TILES);
                    ++handed;
                    if (++trid_hand > TRIDS) {
                        trid_hand = 1u;
                    }
                }
                if (j == 2u && g < GROUPS_PER_UNIT && (started - handed) < TRIDS &&
                    cb_pages_reservable_at_back(cb_w0, (started - handed + 1u) << 4)) {
                    cur_dst = w_base + slot * W_CHUNK_BYTES;
                    if (++slot == CB_W_CHUNKS) {
                        slot = 0u;
                    }
                    cur_g = g++;
                    noc_async_read_set_trid(trid_start);
                    if (++trid_start > TRIDS) {
                        trid_start = 1u;
                    }
                    ++started;
                    j = 0u;
                }
                if (j < 2u && cmd_ready) {
                    uint32_t under_way = noc_reads_num_issued[noc_index] - NOC_STATUS_READ_REG(noc_index, NIU_MST_RD_RESP_RECEIVED);
                    if (under_way < sh_window) {
                        uint32_t half_off = (j != 0u) ? W_HALF_BYTES : 0u;
                        if constexpr (MOE_16U != 0u) {
                            if (cur_g < 8u) {
                                uint32_t p = (cur_g << 1) + j;
                                uint32_t b = (u + p) & 7u;
                                uint32_t off = ((u << 1) + (p >> 3)) * W_HALF_BYTES;
                                uint64_t src = get_noc_addr_from_bank_id<true>(b, sh_gu_addr + off);
                                noc_async_read_one_packet(src, cur_dst + half_off, sh_n0_bytes);
                            } else {
                                uint32_t p = ((cur_g - 8u) << 1) + j;
                                uint32_t b = (u + p) & 7u;
                                if constexpr (SH_DN_RM != 0u) {
                                    constexpr auto sh_dn_args = TensorAccessorArgs<(SH_DN_RM - 1u) + ctrl_args.next_compile_time_args_offset()>();
                                    const auto sh_dn_acc = TensorAccessor(sh_dn_args, sh_dn_addr, W_TILE_BYTES);
                                    uint32_t row = (u << 6) + (b << 3);
                                    uint32_t dst_h = cur_dst + half_off;
                                    for (uint32_t wi = 0u; wi < 4u; ++wi) {
                                        noc_async_read_page(row + wi, sh_dn_acc, dst_h + wi * W_TILE_BYTES);
                                    }
                                } else if constexpr (SH_DN_SUB4 != 0u) {
                                    uint64_t src = get_noc_addr_from_bank_id<true>(b, sh_dn_addr + (u << 2) * W_TILE_BYTES);
                                    noc_async_read_one_packet(src, cur_dst + half_off, W_QUARTER_BYTES);
                                } else {
                                    uint64_t src = get_noc_addr_from_bank_id<true>(b, sh_dn_addr + u * W_HALF_BYTES);
                                    noc_async_read_one_packet(src, cur_dst + half_off, sh_n0_bytes);
                                }
                            }
                        } else {
                            if (cur_g < 16u) {
                                uint64_t src = get_noc_addr_from_bank_id<true>(u, sh_gu_addr + cur_g * W_CHUNK_BYTES + half_off);
                                noc_async_read_one_packet(src, cur_dst + half_off, sh_n0_bytes);
                            } else {
                                uint32_t p = cur_g - 16u;
                                uint32_t b = (u + p) & 7u;
                                if constexpr (SH_DN_RM != 0u) {
                                    constexpr auto sh_dn_args = TensorAccessorArgs<(SH_DN_RM - 1u) + ctrl_args.next_compile_time_args_offset()>();
                                    const auto sh_dn_acc = TensorAccessor(sh_dn_args, sh_dn_addr, W_TILE_BYTES);
                                    uint32_t row = ((u << 1) + j) * 64u + (b << 3);
                                    uint32_t dst_h = cur_dst + half_off;
                                    for (uint32_t wi = 0u; wi < 4u; ++wi) {
                                        noc_async_read_page(row + wi, sh_dn_acc, dst_h + wi * W_TILE_BYTES);
                                    }
                                } else if constexpr (SH_DN_SUB4 != 0u) {
                                    uint32_t soff = (j == 0u) ? ((u << 3) * W_TILE_BYTES) : ((64u + (u << 3)) * W_TILE_BYTES);
                                    uint64_t src = get_noc_addr_from_bank_id<true>(b, sh_dn_addr + soff);
                                    noc_async_read_one_packet(src, cur_dst + half_off, sh_n0_bytes);
                                } else {
                                    uint64_t src = get_noc_addr_from_bank_id<true>(b, sh_dn_addr + (u << 4) * W_TILE_BYTES + half_off);
                                    noc_async_read_one_packet(src, cur_dst + half_off, sh_n0_bytes);
                                }
                            }
                        }
                        ++j;
                    }
                }
            }
            noc_async_read_barrier();
            while (!noc_cmd_buf_ready(noc_index, read_cmd_buf)) {
            }
            noc_async_read_set_trid(0u);
        }
    }

    if (x_state < 2u) {
        noc_semaphore_wait(sem_x_go_ptr, 2u);
        noc_semaphore_set(sem_x_go_ptr, 0u);
        l1_fence(sem_x_go_addr);
        cb_push_back(cb_x, (x_state == 0u) ? 64u : 32u);
        x_state = 2u;
    }
    if (!order_ready) {
        noc_semaphore_wait(sem_rt_go_ptr, 1u);
        noc_semaphore_set(sem_rt_go_ptr, 0u);
        l1_fence(sem_rt_go_addr);
        noc_semaphore_set(sem_r_half_ptr, 1u);
        l1_fence(sem_r_half_addr);
        order_ready = true;
    }
    invalidate_l1_cache();

    const BhFusedRoute<TALL>* route = reinterpret_cast<const BhFusedRoute<TALL>*>(l1_route);
    uint32_t n_exp = route->n_exp;
    if (n_exp > MAX_FUSED_EXPS) {
        n_exp = MAX_FUSED_EXPS;
    }
    uint32_t m_tokens = route->m_tokens;
    uint32_t split = (m_tokens <= 1u) ? 256u : 128u;
    uint32_t n0_bytes = W_QUARTER_BYTES + split;

    uint32_t routed_units = n_exp << UNIT_SHIFT;
    uint32_t active_routed = (routed_units < WIDE_CORES) ? routed_units : WIDE_CORES;
    uint32_t active_workers = (active_routed > SH_UNITS) ? active_routed : SH_UNITS;
    bool has_work = (core_num < active_workers);
    uint32_t last_rank = compute_last_pass_rank(lx, ly);
    uint32_t last_u = do_shared ? core_num : 0u;

    if (core_num < routed_units) {
        uint64_t bank_gu_base[8];
        uint64_t bank_dn_base[8];
#pragma GCC unroll 8
        for (uint32_t b = 0u; b < 8u; ++b) {
            bank_gu_base[b] = get_noc_addr_from_bank_id<true>(b, w_gu_addr);
            bank_dn_base[b] = get_noc_addr_from_bank_id<true>(b, w_dn_addr);
        }
        uint32_t last_pass_base = (routed_units / WIDE_CORES) * WIDE_CORES;
        uint32_t rem_units = routed_units - last_pass_base;
        uint32_t base_win = (active_routed <= 32u) ? 6u : ((active_routed < 76u) ? 4u : 3u);
        uint32_t tail_win = (rem_units > 0u && rem_units <= 32u) ? 6u : ((rem_units > 0u && rem_units < 76u) ? 4u : base_win);
        uint32_t uid = core_num;
        uint32_t g = GROUPS_PER_UNIT;
        uint32_t j = 2u;
        uint32_t cur_g = 0u;
        uint32_t cur_dst = 0u;
        uint32_t trid_start = 1u;
        uint32_t trid_hand = 1u;
        uint32_t cur_u = 0u;
        uint32_t cur_gu_off = 0u;
        uint32_t cur_dn_off = 0u;
        uint32_t cur_window = base_win;
        uint32_t started = 0u;
        uint32_t handed = 0u;

        while (uid < routed_units || g < GROUPS_PER_UNIT || j < 2u || handed < started) {
            if (!wt_pushed) {
                invalidate_l1_cache();
                if (*sem_x_rdy_ptr != 0u) {
                    noc_semaphore_set(sem_x_rdy_ptr, 0u);
                    l1_fence(sem_x_rdy_addr);
                    cb_push_back(cb_route, 1u);
                    wt_pushed = true;
                }
            }
            bool cmd_ready = noc_cmd_buf_ready(noc_index, read_cmd_buf);
            if (cmd_ready && handed < started &&
                (handed + 1u < started || j == 2u) &&
                ncrisc_noc_read_with_transaction_id_flushed(noc_index, trid_hand)) {
                cb_push_back(cb_w0, W_CHUNK_TILES);
                ++handed;
                if (++trid_hand > TRIDS) {
                    trid_hand = 1u;
                }
            }
            if (j == 2u && (started - handed) < TRIDS && (g < GROUPS_PER_UNIT || uid < routed_units)) {
                if (g == GROUPS_PER_UNIT) {
                    uint32_t gi = uid >> UNIT_SHIFT;
                    cur_u = uid & UNIT_MASK;
                    uint32_t cur_exp = static_cast<uint32_t>(route->exp_id[gi]);
                    if constexpr (MOE_16U != 0u) {
                        cur_gu_off = cur_exp * exp_gu_stride + (cur_u << 1) * W_HALF_BYTES;
                        cur_dn_off = cur_exp * exp_dn_stride + cur_u * W_HALF_BYTES;
                    } else {
                        cur_gu_off = cur_exp * exp_gu_stride;
                        cur_dn_off = cur_exp * exp_dn_stride + (cur_u << 4) * W_TILE_BYTES;
                    }
                    cur_window = (uid >= last_pass_base) ? tail_win : base_win;
                    last_u = cur_u;
                    uid = next_unit_uid(uid, routed_units, last_rank);
                    g = 0u;
                }
                if (cb_pages_reservable_at_back(cb_w0, (started - handed + 1u) << 4)) {
                    cur_dst = w_base + slot * W_CHUNK_BYTES;
                    if (++slot == CB_W_CHUNKS) {
                        slot = 0u;
                    }
                    cur_g = g++;
                    noc_async_read_set_trid(trid_start);
                    if (++trid_start > TRIDS) {
                        trid_start = 1u;
                    }
                    ++started;
                    j = 0u;
                }
            }
            if (j < 2u && cmd_ready) {
                uint32_t under_way = noc_reads_num_issued[noc_index] - NOC_STATUS_READ_REG(noc_index, NIU_MST_RD_RESP_RECEIVED);
                if (under_way < cur_window) {
                    uint32_t half_off = (j != 0u) ? W_HALF_BYTES : 0u;
                    uint64_t src;
                    if constexpr (MOE_16U != 0u) {
                        if (cur_g < 8u) {
                            uint32_t p = (cur_g << 1) + j;
                            src = bank_gu_base[(cur_u + p) & 7u] + cur_gu_off + (p >> 3) * W_HALF_BYTES;
                        } else {
                            uint32_t p = ((cur_g - 8u) << 1) + j;
                            src = bank_dn_base[(cur_u + p) & 7u] + cur_dn_off;
                        }
                    } else {
                        src = (cur_g < 16u)
                            ? (bank_gu_base[cur_u] + cur_gu_off + cur_g * W_CHUNK_BYTES + half_off)
                            : (bank_dn_base[(cur_u + (cur_g - 16u)) & 7u] + cur_dn_off + half_off);
                    }
                    noc_async_read_one_packet(src, cur_dst + half_off, n0_bytes);
                    ++j;
                }
            }
        }
        noc_async_read_barrier();
        while (!noc_cmd_buf_ready(noc_index, read_cmd_buf)) {
        }
        noc_async_read_set_trid(0u);
    }

    if (!wt_pushed) {
        noc_semaphore_wait(sem_x_rdy_ptr, 1u);
        noc_semaphore_set(sem_x_rdy_ptr, 0u);
        l1_fence(sem_x_rdy_addr);
        cb_push_back(cb_route, 1u);
        wt_pushed = true;
    }

    if (has_work) {
        uint32_t s_base = get_read_ptr(cb_sum);
        uint32_t dst_off = core_num * PART_BYTES;
        for (uint32_t p = 0u; p < 8u; ++p) {
            cb_wait_front(cb_sum, (p + 1u) << 3);
            uint32_t b = (last_u + p) & 7u;
            uint32_t n0 = b << 3;
#pragma GCC unroll 4
            for (uint32_t j = 0u; j < 8u; j += 2u) {
                uint32_t t = n0 + ((j + me) & 7u);
                noc_async_write_one_packet(s_base + t * PART_BYTES, get_noc_addr(red_x[t], red_y[t], parts_base + dst_off), PART_BYTES);
            }
        }
        noc_async_write_barrier();
        noc_semaphore_inc(get_noc_addr(c109_x, c109_y, sem_r_tile_addr), 1u);
    }

    if (me == 109u) {
        if (active_workers > 0u) {
            noc_semaphore_wait(sem_r_tile_ptr, active_workers << 1);
            noc_semaphore_set(sem_r_tile_ptr, 0u);
            l1_fence(sem_r_tile_addr);
            bh_mcast_flag(sem_valid_addr, get_noc_multicast_addr(cx0, cy0, cx1, cy1, sem_moe_arr_addr), 99u);
            noc_async_writes_flushed();
        }
    }

    noc_async_write_barrier();
    noc_async_atomic_barrier();
}

}

void kernel_main() {
    constexpr uint32_t cb_w_chunks = get_compile_time_arg_val(0);
    constexpr uint32_t has_sh = get_compile_time_arg_val(1);
    constexpr uint32_t sh_dn_rm = get_compile_time_arg_val(2);
    constexpr uint32_t sh_dn_sub4 = get_compile_time_arg_val(3);
    constexpr uint32_t router_bfp8 = get_compile_time_arg_val(4);
    constexpr uint32_t router_nt = get_compile_time_arg_val(5);
    constexpr uint32_t moe_16u = get_compile_time_arg_val(6);
    constexpr uint32_t tall = get_compile_time_arg_val(7);
    run_reader_moe_dec_fused<cb_w_chunks, has_sh, sh_dn_rm, sh_dn_sub4, router_bfp8, router_nt, moe_16u, tall>();
}
