#include <cstdint>
#include "api/dataflow/dataflow_api.h"
#include "../bh_muse_layout.hpp"

namespace {

FORCE_INLINE void mck_fence(uint32_t addr) {
    const uint32_t v = *reinterpret_cast<const volatile uint32_t*>(addr);
    asm volatile("addi zero, %0, 0" :: "r"(v) : "memory");
}

static inline void mck_zero_bytes(uint32_t addr, uint32_t n_bytes) {
    uint32_t* p = reinterpret_cast<uint32_t*>(addr);
    uint32_t n = n_bytes >> 2;
    for (uint32_t i = 0u; i < n; ++i) {
        p[i] = 0u;
    }
}

static inline void mck_copy_bf16_row(const uint16_t* src, uint32_t sr, uint16_t* dst, uint32_t dr) {
    uint32_t sf = (sr >> 4) << 1;
    uint32_t df = (dr >> 4) << 1;
    uint32_t sr16 = sr & 15u;
    uint32_t dr16 = dr & 15u;
    const uint32_t* s0 = reinterpret_cast<const uint32_t*>(src + (sf << 8) + (sr16 << 4));
    const uint32_t* s1 = reinterpret_cast<const uint32_t*>(src + ((sf + 1u) << 8) + (sr16 << 4));
    uint32_t* d0 = reinterpret_cast<uint32_t*>(dst + (df << 8) + (dr16 << 4));
    uint32_t* d1 = reinterpret_cast<uint32_t*>(dst + ((df + 1u) << 8) + (dr16 << 4));
    for (uint32_t c = 0u; c < 8u; ++c) {
        d0[c] = s0[c];
        d1[c] = s1[c];
    }
}

static inline void mck_copy_bfp4_row(const uint8_t* src, uint32_t sr, uint8_t* dst, uint32_t dr) {
    uint32_t sf0 = (sr >> 4) << 1;
    uint32_t sr16 = sr & 15u;
    uint32_t df0 = (dr >> 4) << 1;
    uint32_t dr16 = dr & 15u;
    dst[(df0 << 4) + dr16] = src[(sf0 << 4) + sr16];
    dst[((df0 + 1u) << 4) + dr16] = src[((sf0 + 1u) << 4) + sr16];
    const uint32_t* s0 = reinterpret_cast<const uint32_t*>(src + 64u + (sf0 << 7) + (sr16 << 3));
    const uint32_t* s1 = reinterpret_cast<const uint32_t*>(src + 64u + ((sf0 + 1u) << 7) + (sr16 << 3));
    uint32_t* d0 = reinterpret_cast<uint32_t*>(dst + 64u + (df0 << 7) + (dr16 << 3));
    uint32_t* d1 = reinterpret_cast<uint32_t*>(dst + 64u + ((df0 + 1u) << 7) + (dr16 << 3));
    d0[0] = s0[0];
    d0[1] = s0[1];
    d1[0] = s1[0];
    d1[1] = s1[1];
}

static inline uint64_t mck_global_kv_noc(
    const uint32_t* kvpt,
    uint32_t is_v,
    uint32_t kh,
    uint32_t abs_blk,
    uint32_t d,
    uint32_t tbytes
) {
    uint32_t slab_id = abs_blk >> 7;
    uint32_t local_blk = abs_blk & 127u;
    uint32_t slab_addr = kvpt[(slab_id << 1) + is_v];
    uint32_t bank_id = (kh << 2) + d;
    uint32_t off = local_blk * tbytes;
    return get_noc_addr_from_bank_id<true>(bank_id, slab_addr + off);
}

static inline uint64_t mck_swa_kv_noc(
    uint32_t ring_addr,
    uint32_t kh,
    uint32_t ring_blk,
    uint32_t d,
    uint32_t tbytes
) {
    uint32_t bank_id = (kh << 2) + d;
    uint32_t off = (ring_blk & 127u) * tbytes;
    return get_noc_addr_from_bank_id<true>(bank_id, ring_addr + off);
}

}

void kernel_main() {
    constexpr uint32_t IS_SWA = get_compile_time_arg_val(0);
    constexpr uint32_t KV_MODE = get_compile_time_arg_val(1);
    constexpr auto s_ctrl_args = TensorAccessorArgs<2>();
    constexpr auto s_tk_args = TensorAccessorArgs<s_ctrl_args.next_compile_time_args_offset()>();
    constexpr auto s_tv_args = TensorAccessorArgs<s_tk_args.next_compile_time_args_offset()>();
    constexpr auto s_kvpt_args = TensorAccessorArgs<s_tv_args.next_compile_time_args_offset()>();

    const uint32_t ctrl_addr = get_arg_val<uint32_t>(0);
    const uint32_t tk_addr = get_arg_val<uint32_t>(1);
    const uint32_t tv_addr = get_arg_val<uint32_t>(2);
    const uint32_t kvpt_addr = get_arg_val<uint32_t>(3);
    const uint32_t swa_k_addr = get_arg_val<uint32_t>(4);
    const uint32_t swa_v_addr = get_arg_val<uint32_t>(5);
    const uint32_t layer_idx = get_arg_val<uint32_t>(6);
    const uint32_t glob_li = get_arg_val<uint32_t>(7);
    const uint32_t kh = get_arg_val<uint32_t>(8);

    const auto s_ctrl = TensorAccessor(s_ctrl_args, ctrl_addr);
    const auto s_tk = TensorAccessor(s_tk_args, tk_addr);
    const auto s_tv = TensorAccessor(s_tv_args, tv_addr);
    const auto s_kvpt = TensorAccessor(s_kvpt_args, kvpt_addr);

    constexpr tt::CBIndex cb_ctrl = tt::CBIndex::c_0;
    constexpr tt::CBIndex cb_kvpt = tt::CBIndex::c_1;
    constexpr tt::CBIndex cb_src = tt::CBIndex::c_2;
    constexpr tt::CBIndex cb_stage = tt::CBIndex::c_3;

    constexpr uint32_t kv_tbytes = (KV_MODE == 4u) ? MUSE_TILE_BFP4 : MUSE_TILE_BF16;

    const uint32_t l1_ctrl = get_write_ptr(cb_ctrl);
    const uint32_t l1_kvpt = get_write_ptr(cb_kvpt);
    const uint32_t l1_src = get_write_ptr(cb_src);
    const uint32_t l1_stage = get_write_ptr(cb_stage);

    for (uint32_t p = 0u; p < MUSE_CTRL_PAGES; ++p) {
        noc_async_read_page(p, s_ctrl, l1_ctrl + (p << 12));
    }
    if constexpr (IS_SWA == 0u) {
        noc_async_read_page(glob_li, s_kvpt, l1_kvpt);
    }
    noc_async_read_barrier();
    invalidate_l1_cache();

    const MuseCtrlHeader* hdr = reinterpret_cast<const MuseCtrlHeader*>(l1_ctrl);
    const uint32_t* kvpt = reinterpret_cast<const uint32_t*>(l1_kvpt);
    const uint32_t n_acc = hdr->m_tokens;
    const uint32_t pos0 = hdr->pos0;
    if (n_acc == 0u || n_acc > 32u) {
        return;
    }

    uint32_t tbase = (layer_idx * 2u + kh) * 4u;
    for (uint32_t is_v = 0u; is_v < 2u; ++is_v) {
        for (uint32_t d = 0u; d < 4u; ++d) {
            if (is_v == 0u) {
                noc_async_read(s_tk.get_noc_addr(tbase + d), l1_src + d * kv_tbytes, kv_tbytes);
            } else {
                noc_async_read(s_tv.get_noc_addr(tbase + d), l1_src + d * kv_tbytes, kv_tbytes);
            }
        }
        noc_async_read_barrier();
        invalidate_l1_cache();

        uint32_t swa_addr = (is_v == 0u) ? swa_k_addr : swa_v_addr;
        uint32_t open_blk = 0xFFFFFFFFu;
        for (uint32_t i = 0u; i < n_acc; ++i) {
            uint32_t src_r = static_cast<uint32_t>(hdr->parent[i]);
            uint32_t dst_pos = pos0 + i;
            uint32_t dst_blk = dst_pos >> 5;
            uint32_t dst_r = dst_pos & 31u;
            if (dst_blk != open_blk) {
                if (open_blk != 0xFFFFFFFFu) {
                    mck_fence(l1_stage + 4u * kv_tbytes - 4u);
                    for (uint32_t d = 0u; d < 4u; ++d) {
                        uint64_t wn = (IS_SWA != 0u)
                            ? mck_swa_kv_noc(swa_addr, kh, open_blk, d, kv_tbytes)
                            : mck_global_kv_noc(kvpt, is_v, kh, open_blk, d, kv_tbytes);
                        noc_async_write(l1_stage + d * kv_tbytes, wn, kv_tbytes);
                    }
                    noc_async_write_barrier();
                }
                open_blk = dst_blk;
                if (dst_r == 0u) {
                    mck_zero_bytes(l1_stage, 4u * kv_tbytes);
                } else {
                    for (uint32_t d = 0u; d < 4u; ++d) {
                        uint64_t rn = (IS_SWA != 0u)
                            ? mck_swa_kv_noc(swa_addr, kh, dst_blk, d, kv_tbytes)
                            : mck_global_kv_noc(kvpt, is_v, kh, dst_blk, d, kv_tbytes);
                        noc_async_read(rn, l1_stage + d * kv_tbytes, kv_tbytes);
                    }
                    noc_async_read_barrier();
                    invalidate_l1_cache();
                }
            }
            for (uint32_t d = 0u; d < 4u; ++d) {
                if constexpr (KV_MODE == 4u) {
                    mck_copy_bfp4_row(
                        reinterpret_cast<const uint8_t*>(l1_src + d * kv_tbytes),
                        src_r,
                        reinterpret_cast<uint8_t*>(l1_stage + d * kv_tbytes),
                        dst_r);
                } else {
                    mck_copy_bf16_row(
                        reinterpret_cast<const uint16_t*>(l1_src + d * kv_tbytes),
                        src_r,
                        reinterpret_cast<uint16_t*>(l1_stage + d * kv_tbytes),
                        dst_r);
                }
            }
        }
        if (open_blk != 0xFFFFFFFFu) {
            mck_fence(l1_stage + 4u * kv_tbytes - 4u);
            for (uint32_t d = 0u; d < 4u; ++d) {
                uint64_t wn = (IS_SWA != 0u)
                    ? mck_swa_kv_noc(swa_addr, kh, open_blk, d, kv_tbytes)
                    : mck_global_kv_noc(kvpt, is_v, kh, open_blk, d, kv_tbytes);
                noc_async_write(l1_stage + d * kv_tbytes, wn, kv_tbytes);
            }
            noc_async_write_barrier();
        }
    }
}
