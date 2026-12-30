#include <cstdint>
#include "api/dataflow/dataflow_api.h"

struct BhCtrlHeaderWr {
    uint32_t m_tokens;
    uint32_t pos0;
    uint32_t kv_len;
    uint32_t is_tree;
    uint32_t n_acc_prev;
    uint32_t pad0;
    uint32_t pad1;
    uint32_t pad2;
    int32_t tok_ids[2048];
    int32_t pos_ids[2048];
    int32_t parent[32];
    uint64_t anc_mask[32];
    int32_t prev_path[32];
};

static inline uint32_t face_row_byte_off_w(uint32_t r, uint32_t half) {
    return ((r >> 4) * 1024u) + (half * 512u) + ((r & 15u) * 32u);
}

template <typename CacheAccessor>
static inline void write_kv_row_to_cache_w(
    uint32_t l1_src_tile,
    uint32_t src_r,
    uint32_t dst_page,
    uint32_t dst_r,
    const CacheAccessor& s_cache) {
    uint32_t s_off0 = l1_src_tile + face_row_byte_off_w(src_r, 0u);
    uint32_t s_off1 = l1_src_tile + face_row_byte_off_w(src_r, 1u);
    uint32_t d_off0 = face_row_byte_off_w(dst_r, 0u);
    uint32_t d_off1 = face_row_byte_off_w(dst_r, 1u);
    noc_async_write(s_off0, s_cache.get_noc_addr(dst_page, d_off0), 32u);
    noc_async_write(s_off1, s_cache.get_noc_addr(dst_page, d_off1), 32u);
}

template <uint32_t MODE>
static inline void run_gqa_writer() {
    if constexpr (MODE == 0u) {
        constexpr auto s_out_args = TensorAccessorArgs<(MODE - 0u) + 1u>();
        uint32_t out_addr = get_arg_val<uint32_t>(0);
        uint32_t h = get_arg_val<uint32_t>(1);
        uint32_t mt_rt = get_arg_val<uint32_t>(2);

        const auto s_out = TensorAccessor(s_out_args, out_addr);
        constexpr tt::CBIndex cb_out = tt::CBIndex::c_16;

        for (uint32_t tm = 0u; tm < mt_rt; ++tm) {
            uint32_t out_base = tm * 128u + h * 8u;
            cb_wait_front(cb_out, 8);
            uint32_t l_out = get_read_ptr(cb_out);
            for (uint32_t d = 0u; d < 8u; ++d) {
                noc_async_write_page(out_base + d, s_out, l_out + (d << 11));
            }
            noc_async_write_barrier();
            cb_pop_front(cb_out, 8);
        }
    } else if constexpr (MODE == 2u) {
        constexpr auto s_ctrl_args = TensorAccessorArgs<(MODE - 2u) + 1u>();
        constexpr auto s_vr_args = TensorAccessorArgs<s_ctrl_args.next_compile_time_args_offset()>();
        constexpr auto s_krope_args = TensorAccessorArgs<s_vr_args.next_compile_time_args_offset()>();
        constexpr auto s_kc_args = TensorAccessorArgs<s_krope_args.next_compile_time_args_offset()>();
        constexpr auto s_vc_args = TensorAccessorArgs<s_kc_args.next_compile_time_args_offset()>();

        uint32_t ctrl_addr = get_arg_val<uint32_t>(0);
        uint32_t vr_addr = get_arg_val<uint32_t>(1);
        uint32_t krope_addr = get_arg_val<uint32_t>(2);
        uint32_t kc_addr = get_arg_val<uint32_t>(3);
        uint32_t vc_addr = get_arg_val<uint32_t>(4);
        uint32_t kh = get_arg_val<uint32_t>(5);
        uint32_t max_ctx = get_arg_val<uint32_t>(6);
        uint32_t tm_start = get_arg_val<uint32_t>(7);
        uint32_t tm_cnt = get_arg_val<uint32_t>(8);
        uint32_t mt_rt = get_arg_val<uint32_t>(9);

        const auto s_ctrl = TensorAccessor(s_ctrl_args, ctrl_addr);
        const auto s_vr = TensorAccessor(s_vr_args, vr_addr);
        const auto s_krope = TensorAccessor(s_krope_args, krope_addr);
        const auto s_kc = TensorAccessor(s_kc_args, kc_addr);
        const auto s_vc = TensorAccessor(s_vc_args, vc_addr);

        uint32_t max_ctx_tiles = max_ctx >> 5;
        constexpr tt::CBIndex cb_ctrl_w = tt::CBIndex::c_11;
        constexpr tt::CBIndex cb_v_tmp = tt::CBIndex::c_13;
        constexpr tt::CBIndex cb_out = tt::CBIndex::c_16;

        uint32_t l1_ctrl = get_write_ptr(cb_ctrl_w);
        noc_async_read(s_ctrl.get_noc_addr(0u), l1_ctrl, 64u);
        noc_async_read_barrier();
        const BhCtrlHeaderWr* hdr = reinterpret_cast<const BhCtrlHeaderWr*>(l1_ctrl);
        uint32_t m_tokens = hdr->m_tokens;
        uint32_t kv_len = hdr->kv_len;
        if (m_tokens > (mt_rt << 5)) {
            m_tokens = mt_rt << 5;
        }
        uint32_t l1_v = get_write_ptr(cb_v_tmp);

        uint32_t tm_end = tm_start + tm_cnt;
        for (uint32_t tm = tm_start; tm < tm_end; ++tm) {
            uint32_t kv_in_base = tm * 16u + kh * 8u;
            for (uint32_t d = 0u; d < 8u; ++d) {
                noc_async_read_page(kv_in_base + d, s_vr, l1_v + (d << 11));
            }
            cb_wait_front(cb_out, 8);
            noc_async_read_barrier();
            uint32_t l_k = get_read_ptr(cb_out);

            for (uint32_t d = 0u; d < 8u; ++d) {
                noc_async_write_page(kv_in_base + d, s_krope, l_k + (d << 11));
            }

            uint32_t base_t = tm << 5;
            uint32_t rows = (m_tokens > base_t) ? (m_tokens - base_t) : 0u;
            if (rows > 32u) {
                rows = 32u;
            }
            if (rows > 0u) {
                if ((kv_len & 31u) == 0u) {
                    uint32_t abs_blk = (kv_len >> 5) + tm;
                    uint32_t dst_blk = (max_ctx_tiles > 0u) ? (abs_blk % max_ctx_tiles) : abs_blk;
                    uint32_t dst_base = (kh * max_ctx_tiles + dst_blk) * 8u;
                    for (uint32_t d = 0u; d < 8u; ++d) {
                        noc_async_write_page(dst_base + d, s_kc, l_k + (d << 11));
                        noc_async_write_page(dst_base + d, s_vc, l1_v + (d << 11));
                    }
                } else {
                    for (uint32_t r = 0u; r < rows; ++r) {
                        uint32_t abs_s = kv_len + base_t + r;
                        uint32_t slot = (max_ctx > 0u) ? (abs_s % max_ctx) : abs_s;
                        uint32_t dst_blk = slot >> 5;
                        uint32_t dst_r = slot & 31u;
                        uint32_t dst_base = (kh * max_ctx_tiles + dst_blk) * 8u;
                        for (uint32_t d = 0u; d < 8u; ++d) {
                            write_kv_row_to_cache_w(l_k + (d << 11), r, dst_base + d, dst_r, s_kc);
                            write_kv_row_to_cache_w(l1_v + (d << 11), r, dst_base + d, dst_r, s_vc);
                        }
                    }
                }
            }
            noc_async_write_barrier();
            cb_pop_front(cb_out, 8);
        }
    } else if constexpr (MODE == 3u) {
        constexpr auto s_out_args = TensorAccessorArgs<(MODE - 3u) + 1u>();
        uint32_t out_addr = get_arg_val<uint32_t>(0);
        uint32_t h = get_arg_val<uint32_t>(1);
        uint32_t grp_id = get_arg_val<uint32_t>(2);
        uint32_t n_grp = get_arg_val<uint32_t>(3);
        uint32_t mt_rt = get_arg_val<uint32_t>(4);

        const auto s_out = TensorAccessor(s_out_args, out_addr);
        constexpr tt::CBIndex cb_out = tt::CBIndex::c_16;

        for (uint32_t row = 0u; row * n_grp < mt_rt; ++row) {
            uint32_t tm = ((row & 1u) == 0u) ? (row * n_grp + grp_id) : (row * n_grp + (n_grp - 1u - grp_id));
            if (tm >= mt_rt) {
                continue;
            }
            uint32_t out_base = tm * 128u + h * 8u;
            cb_wait_front(cb_out, 8);
            uint32_t l_out = get_read_ptr(cb_out);
            for (uint32_t d = 0u; d < 8u; ++d) {
                noc_async_write_page(out_base + d, s_out, l_out + (d << 11));
            }
            noc_async_writes_flushed();
            cb_pop_front(cb_out, 8);
        }
        noc_async_write_barrier();
    }
}

void kernel_main() {
    constexpr uint32_t mode = get_compile_time_arg_val(0);
    run_gqa_writer<mode>();
}
