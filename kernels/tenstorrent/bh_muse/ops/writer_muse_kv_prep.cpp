#include <cstdint>
#include "api/dataflow/dataflow_api.h"
#include "../bh_muse_layout.hpp"

namespace {

static inline uint64_t mkpw_global_kv_noc(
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

static inline uint64_t mkpw_swa_kv_noc(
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
    constexpr auto s_kvpt_args = TensorAccessorArgs<s_ctrl_args.next_compile_time_args_offset()>();

    const uint32_t ctrl_addr = get_common_arg_val<uint32_t>(0);
    const uint32_t kvpt_addr = get_common_arg_val<uint32_t>(1);
    const uint32_t swa_k_addr = get_common_arg_val<uint32_t>(2);
    const uint32_t swa_v_addr = get_common_arg_val<uint32_t>(3);
    const uint32_t glob_li = get_common_arg_val<uint32_t>(4);
    const uint32_t mt_total = get_common_arg_val<uint32_t>(5);
    const uint32_t rect_w = get_common_arg_val<uint32_t>(6);
    const uint32_t n_workers = get_common_arg_val<uint32_t>(7);

    const uint32_t cid = get_absolute_logical_y() * rect_w + get_absolute_logical_x();
    const uint32_t total_jobs = mt_total * 2u;
    if (cid >= n_workers || cid >= total_jobs) {
        return;
    }

    const auto s_ctrl = TensorAccessor(s_ctrl_args, ctrl_addr);
    const auto s_kvpt = TensorAccessor(s_kvpt_args, kvpt_addr);

    constexpr tt::CBIndex cb_k_out = tt::CBIndex::c_16;
    constexpr tt::CBIndex cb_v_out = tt::CBIndex::c_17;
    constexpr tt::CBIndex cb_ctrl_w = tt::CBIndex::c_29;
    constexpr tt::CBIndex cb_kvpt = tt::CBIndex::c_30;
    constexpr uint32_t kv_tbytes = (KV_MODE == 4u) ? MUSE_TILE_BFP4 : MUSE_TILE_BF16;

    const uint32_t l1_ctrl = get_write_ptr(cb_ctrl_w);
    const uint32_t l1_kvpt = get_write_ptr(cb_kvpt);
    noc_async_read_page(0u, s_ctrl, l1_ctrl);
    if constexpr (IS_SWA == 0u) {
        noc_async_read_page(glob_li, s_kvpt, l1_kvpt);
    }
    noc_async_read_barrier();
    invalidate_l1_cache();

    const MuseCtrlHeader* hdr = reinterpret_cast<const MuseCtrlHeader*>(l1_ctrl);
    const uint32_t* kvpt = reinterpret_cast<const uint32_t*>(l1_kvpt);

    for (uint32_t job = cid; job < total_jobs; job += n_workers) {
        const uint32_t kh = job & 1u;
        const uint32_t tm = job >> 1;
        const uint32_t dst_blk = (hdr->kv_len >> 5) + tm;

        cb_wait_front(cb_k_out, 4u);
        uint32_t l_ko = get_read_ptr(cb_k_out);
        for (uint32_t d = 0u; d < 4u; ++d) {
            uint64_t dst_noc = (IS_SWA != 0u)
                ? mkpw_swa_kv_noc(swa_k_addr, kh, dst_blk, d, kv_tbytes)
                : mkpw_global_kv_noc(kvpt, 0u, kh, dst_blk, d, kv_tbytes);
            noc_async_write_one_packet(l_ko + d * kv_tbytes, dst_noc, kv_tbytes, noc_index, 3u);
        }
        noc_async_writes_flushed();
        cb_pop_front(cb_k_out, 4u);

        cb_wait_front(cb_v_out, 4u);
        uint32_t l_vo = get_read_ptr(cb_v_out);
        for (uint32_t d = 0u; d < 4u; ++d) {
            uint64_t dst_noc = (IS_SWA != 0u)
                ? mkpw_swa_kv_noc(swa_v_addr, kh, dst_blk, d, kv_tbytes)
                : mkpw_global_kv_noc(kvpt, 1u, kh, dst_blk, d, kv_tbytes);
            noc_async_write_one_packet(l_vo + d * kv_tbytes, dst_noc, kv_tbytes, noc_index, 3u);
        }
        noc_async_writes_flushed();
        cb_pop_front(cb_v_out, 4u);
    }
    noc_async_write_barrier();
}
