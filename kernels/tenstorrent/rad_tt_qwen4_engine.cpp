#include "rad_tt_qwen4_engine.hpp"
#include "bh_qwen4/bh_qwen4_layout.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <mutex>
#include <set>
#include <string>
#include <thread>
#include <unordered_map>
#include <vector>

#ifdef RAD_WITH_TT_METAL
#include <tt-metalium/workload/legacy/host_api.hpp>
#include <tt-metalium/discovery/cluster.hpp>
#include <tt-metalium/data_formats/tile_constants.hpp>
#include <tt-metalium/data_formats/bfloat16.hpp>
#include <tt-metalium/data_formats/bfloat8.hpp>
#include <tt-metalium/data_formats/bfloat4.hpp>
#include <tt-metalium/execution/distributed.hpp>
#include <tt-metalium/utils/work_split.hpp>
#include <tt-metalium/workload/legacy/tensor_accessor_args.hpp>
#include <tt-metalium/mesh/legacy/device.hpp>

extern std::shared_ptr<tt::tt_metal::distributed::MeshDevice> rad_tt_shared_get_device(int dev_id);
extern void rad_tt_shared_wake_and_touch(int dev_id);
extern void rad_tt_shared_begin_op(int dev_id);
extern void rad_tt_shared_end_op(int dev_id);
extern void rad_tt_shared_add_dram_bytes(uint64_t bytes);
extern void rad_tt_shared_add_l1_bytes(uint64_t bytes);
extern "C" uint64_t rad_tt_l1_bytes_allocated();

struct RadTtOpGuard {
    int dev_id;
    explicit RadTtOpGuard(int d) : dev_id(d) { rad_tt_shared_begin_op(d); }
    ~RadTtOpGuard() { rad_tt_shared_end_op(dev_id); }
};

namespace {

using namespace tt::tt_metal;

static constexpr uint32_t Q4_TILE_BF16 = BH_TILE_BF16;
static constexpr uint32_t Q4_TILE_BFP4 = BH_TILE_BFP4;
static constexpr uint32_t Q4_TILE_BFP8 = BH_TILE_BFP8;
static constexpr uint32_t Q4_PREFILL_CHUNK_M = 2048u;
static constexpr uint32_t Q4_PREFILL_CHUNK_MT = 64u;
static constexpr uint32_t Q4_MAX_SEQS = 4u;
static constexpr uint32_t Q4_DS_RING_CAP = 256u;
static constexpr uint32_t Q4_DS_RING_TILES = Q4_DS_RING_CAP / 32u;
static constexpr uint64_t Q4_L1_CAP_BYTES = 110ULL * 1120000ULL;
static constexpr uint32_t Q4_MAX_TRACE_BUCKETS = 16u;
static constexpr uint32_t Q4_N_BUCKETS = 11u;
static constexpr uint32_t Q4_PAST_BUCKETS[Q4_N_BUCKETS] = {1u, 2u, 4u, 8u, 16u, 32u, 64u, 128u, 256u, 512u, 1024u};

static inline uint16_t q4_f32_to_bf16(float v) {
    uint32_t bits;
    std::memcpy(&bits, &v, 4);
    uint32_t lsb = (bits >> 16) & 1u;
    bits += 0x7FFFu + lsb;
    return static_cast<uint16_t>(bits >> 16);
}

static inline float q4_bf16_to_f32(uint16_t b) {
    uint32_t bits = static_cast<uint32_t>(b) << 16;
    float v;
    std::memcpy(&v, &bits, 4);
    return v;
}

static inline uint32_t q4_f32_bits(float v) {
    uint32_t bits;
    std::memcpy(&bits, &v, 4);
    return bits;
}

static std::string q4_kpath(const char* rel) {
    const char* root = std::getenv("RAD_TT_KERNEL_DIR");
    std::string dir = (root && root[0]) ? std::string(root) : std::string("kernels/tenstorrent");
    return dir + "/" + rel;
}

static inline uint32_t q4_choose_sub_w(uint32_t nt) {
    if (nt >= 32u) return 4u;
    if (nt >= 16u) return 2u;
    return 1u;
}

static inline uint32_t q4_pick_bucket(uint32_t need, uint32_t max_blks) {
    uint32_t cap = std::max(1u, max_blks);
    uint32_t target = std::max(1u, need);
    for (uint32_t i = 0u; i < Q4_N_BUCKETS; ++i) {
        if (Q4_PAST_BUCKETS[i] >= target) {
            return std::min(Q4_PAST_BUCKETS[i], cap);
        }
    }
    return cap;
}

static std::shared_ptr<distributed::MeshBuffer> q4_make_dram(
    const std::shared_ptr<distributed::MeshDevice>& dev,
    uint64_t bytes,
    uint32_t page_size
) {
    uint64_t aligned = ((bytes + page_size - 1u) / page_size) * page_size;
    if (aligned == 0u) aligned = page_size;
    distributed::DeviceLocalBufferConfig cfg{.page_size = page_size, .buffer_type = BufferType::DRAM};
    distributed::ReplicatedBufferConfig rcfg{.size = aligned};
    return distributed::MeshBuffer::create(rcfg, cfg, dev.get());
}

static std::shared_ptr<distributed::MeshBuffer> q4_make_l1(
    const std::shared_ptr<distributed::MeshDevice>& dev,
    uint64_t bytes,
    uint32_t page_size
) {
    uint64_t aligned = ((bytes + page_size - 1u) / page_size) * page_size;
    if (aligned == 0u) aligned = page_size;
    distributed::DeviceLocalBufferConfig cfg{.page_size = page_size, .buffer_type = BufferType::L1};
    distributed::ReplicatedBufferConfig rcfg{.size = aligned};
    return distributed::MeshBuffer::create(rcfg, cfg, dev.get());
}

static void q4_zero_buf(
    distributed::MeshCommandQueue& cq,
    std::shared_ptr<distributed::MeshBuffer> buf,
    bool blocking = true
) {
    (void)blocking;
    if (!buf) return;
    size_t n_words = static_cast<size_t>((buf->size() + 3u) / 4u);
    std::vector<uint32_t> z(n_words, 0u);
    distributed::EnqueueWriteMeshBuffer(cq, buf, z, true);
}

static void q4_compute_bank_layout(
    uint32_t nt,
    uint32_t sub_w,
    uint32_t b_start_n[8],
    uint32_t b_nt[8],
    uint32_t b_blks[8]
) {
    uint32_t n_blocks_total = (nt + sub_w - 1u) / sub_w;
    uint32_t base_blk = n_blocks_total / BH_N_BANKS;
    uint32_t rem_blk = n_blocks_total % BH_N_BANKS;
    uint32_t cur_n = 0u;
    for (uint32_t b = 0u; b < BH_N_BANKS; ++b) {
        uint32_t nb = base_blk + ((b < rem_blk) ? 1u : 0u);
        b_blks[b] = nb;
        b_start_n[b] = cur_n;
        uint32_t span = nb * sub_w;
        uint32_t avail = (nt > cur_n) ? (nt - cur_n) : 0u;
        b_nt[b] = std::min(span, avail);
        cur_n += span;
    }
}

static void q4_pack_single_tile(
    const float* w_f32,
    const uint16_t* w_bf16,
    int row_off,
    int n_out,
    int n_in,
    int tk,
    int tn,
    bool is_bfp8,
    float* tile_f,
    uint8_t* dst
) {
    std::fill(tile_f, tile_f + 1024u, 0.0f);
    for (int f = 0; f < 4; ++f) {
        int fr = (f / 2) * 16;
        int fc = (f % 2) * 16;
        float* fdst = tile_f + f * 256;
        for (int c = 0; c < 16; ++c) {
            int out_r = tn * 32 + fc + c;
            if (out_r >= n_out) continue;
            size_t base = static_cast<size_t>(row_off + out_r) * static_cast<size_t>(n_in);
            if (w_f32) {
                const float* row = w_f32 + base;
                for (int r = 0; r < 16; ++r) {
                    int in_c = tk * 32 + fr + r;
                    if (in_c < n_in) fdst[r * 16 + c] = row[in_c];
                }
            } else {
                const uint16_t* row = w_bf16 + base;
                for (int r = 0; r < 16; ++r) {
                    int in_c = tk * 32 + fr + r;
                    if (in_c < n_in) fdst[r * 16 + c] = q4_bf16_to_f32(row[in_c]);
                }
            }
        }
    }
    auto packed = is_bfp8
        ? pack_as_bfp8_tiles(ttsl::Span<const float>(tile_f, 1024u), false, false)
        : pack_as_bfp4_tiles(ttsl::Span<const float>(tile_f, 1024u), false, false);
    std::memcpy(dst, packed.data(), is_bfp8 ? Q4_TILE_BFP8 : Q4_TILE_BFP4);
}

static std::vector<uint32_t> q4_stripe_8banks(
    const std::array<std::vector<uint8_t>, 8>& banks,
    uint64_t& out_bytes
) {
    uint64_t max_b = 0u;
    for (uint32_t b = 0u; b < BH_N_BANKS; ++b) {
        if (banks[b].size() > max_b) max_b = static_cast<uint64_t>(banks[b].size());
    }
    uint64_t n_chunks = (max_b + BH_BANK_PAGE - 1u) / BH_BANK_PAGE;
    if (n_chunks == 0u) n_chunks = 1u;
    out_bytes = n_chunks * BH_N_BANKS * BH_BANK_PAGE;
    std::vector<uint32_t> words(static_cast<size_t>(out_bytes / 4u), 0u);
    uint8_t* raw = reinterpret_cast<uint8_t*>(words.data());
    for (uint64_t c = 0u; c < n_chunks; ++c) {
        uint64_t src_off = c * BH_BANK_PAGE;
        for (uint32_t b = 0u; b < BH_N_BANKS; ++b) {
            if (src_off >= banks[b].size()) continue;
            size_t copy_n = std::min<size_t>(BH_BANK_PAGE, banks[b].size() - static_cast<size_t>(src_off));
            uint64_t dst_off = (c * BH_N_BANKS + b) * BH_BANK_PAGE;
            std::memcpy(raw + dst_off, banks[b].data() + src_off, copy_n);
        }
    }
    return words;
}

static std::vector<uint16_t> q4_tilize_bf16_rows(
    const uint16_t* src,
    int n_tok,
    int n_cols,
    uint32_t mt,
    uint32_t nt
) {
    std::vector<uint16_t> out(static_cast<size_t>(mt) * nt * 1024u, 0u);
    if (!src || n_tok <= 0 || n_cols <= 0) return out;
    for (uint32_t tm = 0u; tm < mt; ++tm) {
        for (uint32_t tn = 0u; tn < nt; ++tn) {
            uint16_t* tile = out.data() + (static_cast<size_t>(tm) * nt + tn) * 1024u;
            for (int r = 0; r < 32; ++r) {
                int gr = static_cast<int>(tm * 32u) + r;
                if (gr >= n_tok) break;
                const uint16_t* row = src + static_cast<size_t>(gr) * n_cols;
                for (int c = 0; c < 32; ++c) {
                    int gc = static_cast<int>(tn * 32u) + c;
                    if (gc >= n_cols) break;
                    tile[bh_tile_elem_off(static_cast<uint32_t>(r), static_cast<uint32_t>(c))] = row[gc];
                }
            }
        }
    }
    return out;
}

static std::vector<uint16_t> q4_tilize_1d_bcast(const float* data, int n_elems, uint32_t nt) {
    std::vector<uint16_t> out(static_cast<size_t>(nt) * 1024u, 0u);
    for (uint32_t t = 0u; t < nt; ++t) {
        uint16_t* tile = out.data() + static_cast<size_t>(t) * 1024u;
        for (uint32_t c = 0u; c < 32u; ++c) {
            int idx = static_cast<int>(t * 32u + c);
            uint16_t v = (idx < n_elems) ? q4_f32_to_bf16(data[idx]) : 0u;
            for (uint32_t r = 0u; r < 32u; ++r) {
                tile[bh_tile_elem_off(r, c)] = v;
            }
        }
    }
    return out;
}

static std::vector<uint16_t> q4_tilize_conv_w(const float* data, int conv_dim) {
    uint32_t n_tiles = static_cast<uint32_t>((conv_dim + 31) / 32);
    std::vector<uint16_t> out(static_cast<size_t>(4u) * n_tiles * 1024u, 0u);
    for (uint32_t tap = 0u; tap < 4u; ++tap) {
        for (uint32_t td = 0u; td < n_tiles; ++td) {
            uint16_t* tile = out.data() + (static_cast<size_t>(tap) * n_tiles + td) * 1024u;
            for (uint32_t c = 0u; c < 32u; ++c) {
                int ch = static_cast<int>(td * 32u + c);
                uint16_t v = (ch < conv_dim) ? q4_f32_to_bf16(data[static_cast<size_t>(ch) * 4u + tap]) : 0u;
                for (uint32_t r = 0u; r < 32u; ++r) {
                    tile[bh_tile_elem_off(r, c)] = v;
                }
            }
        }
    }
    return out;
}

static std::vector<uint16_t> q4_build_rope_table(int max_ctx, int rope_dim, float rope_theta) {
    uint32_t max_pt = static_cast<uint32_t>((max_ctx + 31) / 32);
    int half = rope_dim / 2;
    std::vector<float> inv_freq(static_cast<size_t>(half), 0.0f);
    for (int i = 0; i < half; ++i) {
        inv_freq[i] = std::pow(rope_theta, -2.0f * static_cast<float>(i) / static_cast<float>(rope_dim));
    }
    std::vector<uint16_t> out(static_cast<size_t>(max_pt) * 2u * 1024u, 0u);
    for (uint32_t pt = 0u; pt < max_pt; ++pt) {
        uint16_t* cos_tile = out.data() + (static_cast<size_t>(pt) * 2u) * 1024u;
        uint16_t* sin_tile = cos_tile + 1024u;
        for (uint32_t r = 0u; r < 32u; ++r) {
            int pos = static_cast<int>(pt * 32u + r);
            for (int c = 0; c < half && c < 32; ++c) {
                float ang = static_cast<float>(pos) * inv_freq[c];
                cos_tile[bh_tile_elem_off(r, static_cast<uint32_t>(c))] = q4_f32_to_bf16(std::cos(ang));
                sin_tile[bh_tile_elem_off(r, static_cast<uint32_t>(c))] = q4_f32_to_bf16(std::sin(ang));
            }
        }
    }
    return out;
}

static std::vector<uint16_t> q4_build_ds_rope_table(int max_ctx, int rope_dim, float rope_theta) {
    uint32_t max_pt = static_cast<uint32_t>((max_ctx + 31) / 32);
    int half = rope_dim / 2;
    std::vector<float> inv_freq(static_cast<size_t>(half), 0.0f);
    for (int i = 0; i < half; ++i) {
        inv_freq[i] = std::pow(rope_theta, -2.0f * static_cast<float>(i) / static_cast<float>(rope_dim));
    }
    std::vector<uint16_t> out(static_cast<size_t>(max_pt) * 4u * 1024u, 0u);
    for (uint32_t pt = 0u; pt < max_pt; ++pt) {
        uint16_t* cos0 = out.data() + (static_cast<size_t>(pt) * 4u + 0u) * 1024u;
        uint16_t* sin0 = out.data() + (static_cast<size_t>(pt) * 4u + 1u) * 1024u;
        uint16_t* cos1 = out.data() + (static_cast<size_t>(pt) * 4u + 2u) * 1024u;
        uint16_t* sin1 = out.data() + (static_cast<size_t>(pt) * 4u + 3u) * 1024u;
        for (uint32_t r = 0u; r < 32u; ++r) {
            int pos = static_cast<int>(pt * 32u + r);
            for (int c = 0; c < 32; ++c) {
                float ang0 = (c < half) ? (static_cast<float>(pos) * inv_freq[c]) : 0.0f;
                cos0[bh_tile_elem_off(r, static_cast<uint32_t>(c))] = q4_f32_to_bf16(std::cos(ang0));
                sin0[bh_tile_elem_off(r, static_cast<uint32_t>(c))] = q4_f32_to_bf16(std::sin(ang0));
                int c1 = 32 + c;
                float ang1 = (c1 < half) ? (static_cast<float>(pos) * inv_freq[c1]) : 0.0f;
                cos1[bh_tile_elem_off(r, static_cast<uint32_t>(c))] = q4_f32_to_bf16(std::cos(ang1));
                sin1[bh_tile_elem_off(r, static_cast<uint32_t>(c))] = q4_f32_to_bf16(std::sin(ang1));
            }
        }
    }
    return out;
}

static CoreRangeSet q4_crs_from_vec(const std::vector<CoreCoord>& cores) {
    std::set<CoreRange> s;
    for (const auto& c : cores) {
        s.emplace(c, c);
    }
    return CoreRangeSet(s);
}

static void q4_add_cb(Program& prog, const CoreRangeSet& cores, tt::CBIndex idx, uint32_t n_bytes, uint32_t page_size, tt::DataFormat df) {
    CreateCircularBuffer(
        prog,
        cores,
        CircularBufferConfig(n_bytes, {{idx, df}}).set_page_size(idx, page_size));
}

struct LmSubCore {
    uint32_t bank_id = 0u;
    uint32_t start_n = 0u;
    uint32_t n_tiles = 0u;
    uint32_t b_bank_off = 0u;
};

struct DenseWeight {
    int n_out = 0;
    int n_in = 0;
    uint32_t kt = 0u;
    uint32_t nt = 0u;
    uint32_t sub_w = 1u;
    uint32_t tile_bytes = Q4_TILE_BFP4;
    bool is_bfp8 = false;
    bool is_l1 = false;
    bool rm_tiled = false;
    bool loaded = false;
    bool has_mm_cores = false;
    uint32_t b_start_n[8]{};
    uint32_t b_nt[8]{};
    uint32_t b_blks[8]{};
    uint64_t total_bytes = 0u;
    std::shared_ptr<distributed::MeshBuffer> buf;
    std::array<LmSubCore, BH_MM_SUB_CORES> mm_cores{};
    std::array<LmSubCore, BH_LMHEAD_CORES> lm_cores{};
};

struct VecWeight {
    int n_elems = 0;
    uint32_t nt = 0u;
    bool loaded = false;
    std::shared_ptr<distributed::MeshBuffer> buf;
};

struct LayerWeights {
    DenseWeight hc_attn_down;
    DenseWeight hc_attn_up;
    DenseWeight hc_ffn_down;
    DenseWeight hc_ffn_up;
    DenseWeight gdn_wqkv;
    DenseWeight gdn_wgate;
    DenseWeight gdn_wbeta;
    DenseWeight gdn_walpha;
    DenseWeight gdn_wba;
    DenseWeight gdn_wo;
    DenseWeight gqa_wq;
    DenseWeight gqa_wk;
    DenseWeight gqa_wv;
    DenseWeight gqa_wo;
    DenseWeight router;
    DenseWeight sh_gate;
    DenseWeight sh_up;
    DenseWeight sh_down;
    DenseWeight ple_key;
    DenseWeight ple_val;
    VecWeight hc_attn_norm;
    VecWeight hc_ffn_norm;
    VecWeight gdn_conv_w;
    VecWeight gdn_ssm_a;
    VecWeight gdn_ssm_dt;
    VecWeight gdn_ssm_norm;
    VecWeight gqa_q_norm;
    VecWeight gqa_k_norm;
    VecWeight sh_gate_w;
    VecWeight ple_norm_key;
    VecWeight ple_norm_query;
    VecWeight ple_norm_conv;
    VecWeight ple_conv_w;
    bool has_gdn = false;
    bool has_gqa = false;
    bool has_moe = false;
    bool has_ple = false;
    bool has_sh_gated = false;
    bool has_moe_shared_exp = false;
    uint32_t exp_gu_stride = 0u;
    uint32_t exp_dn_stride = 0u;
    std::shared_ptr<distributed::MeshBuffer> w_gu_buf;
    std::shared_ptr<distributed::MeshBuffer> w_dn_buf;
    std::array<std::vector<uint8_t>, 8> stage_gu;
    std::array<std::vector<uint8_t>, 8> stage_dn;
    bool moe_staged = false;
    std::vector<float> stage_sh_gate;
    std::shared_ptr<distributed::MeshBuffer> sh_gu_buf;
    uint32_t sh_gu_kt = 0u;
    bool has_sh_gu = false;
};

struct DsLayerWeights {
    DenseWeight q;
    DenseWeight k;
    DenseWeight v;
    DenseWeight o;
    DenseWeight gate;
    DenseWeight up;
    DenseWeight down;
    DenseWeight conv_proj;
    DenseWeight ffn_conv_proj;
    VecWeight in_norm;
    VecWeight post_norm;
    VecWeight q_norm;
    VecWeight k_norm;
    VecWeight base_kern;
    VecWeight ffn_base_kern;
    std::shared_ptr<distributed::MeshBuffer> q_norm_rep;
    std::shared_ptr<distributed::MeshBuffer> k_norm_rep;
};

struct SeqState {
    bool initialized = false;
    int ds_kv_synced_pos = 0;
    std::vector<std::shared_ptr<distributed::MeshBuffer>> gdn_conv_state;
    std::vector<std::shared_ptr<distributed::MeshBuffer>> gdn_ssm_state;
    std::vector<std::shared_ptr<distributed::MeshBuffer>> gqa_k_cache;
    std::vector<std::shared_ptr<distributed::MeshBuffer>> gqa_v_cache;
    std::vector<std::shared_ptr<distributed::MeshBuffer>> ple_conv_state;
    std::vector<std::shared_ptr<distributed::MeshBuffer>> gdn_raw_tree;
    std::vector<std::shared_ptr<distributed::MeshBuffer>> gdn_qkv_tree;
    std::vector<std::shared_ptr<distributed::MeshBuffer>> gdn_a_tree;
    std::vector<std::shared_ptr<distributed::MeshBuffer>> gdn_b_tree;
    std::vector<std::shared_ptr<distributed::MeshBuffer>> ple_gvn_tree;
    std::vector<std::shared_ptr<distributed::MeshBuffer>> tap_tree;
    std::shared_ptr<distributed::MeshBuffer> ds_tap_ring;
    std::vector<std::shared_ptr<distributed::MeshBuffer>> ds_k_ring;
    std::vector<std::shared_ptr<distributed::MeshBuffer>> ds_v_ring;
};

struct PipelinePack {
    std::vector<distributed::MeshWorkload> workloads;
    distributed::MeshTraceId trace_id{};
    bool has_trace = false;
    uint64_t last_use = 0u;
};

struct Qwen4Engine {
    int dev_id = 0;
    int n_layers = 0;
    int n_embd = 0;
    int hc_mult = 4;
    int hc_low_rank = 256;
    int n_head = 16;
    int n_head_kv = 2;
    int head_dim = 256;
    int rope_dim = 64;
    float rope_theta = 1e7f;
    int n_k_heads = 16;
    int n_v_heads = 32;
    int gdn_head_dim = 128;
    int d_conv = 4;
    int n_experts = 256;
    int topk = 8;
    int n_ff_exp = 512;
    int n_ff_sh = 512;
    int vocab_size = 0;
    int max_ctx = 4096;
    float rms_eps = 1e-6f;
    bool finalized = false;

    bool has_dstreamer = false;
    int ds_n_layers = 0;
    std::vector<int> tap_layers;
    std::unordered_map<int, int> layer_to_tap;
    int ds_k = 8;
    int ds_group_size = 32;
    int ds_rank = 64;
    int ds_vocab = 0;
    float ds_softcap = 0.0f;
    int ds_mask_id = 248077;
    uint32_t ds_d_tiles = 4u;
    uint32_t ds_n_ff_tiles = 0u;
    std::vector<uint16_t> ds_pred_cb;
    std::vector<uint16_t> ds_succ_cb;

    std::shared_ptr<distributed::MeshDevice> dev;
    distributed::MeshCoordinateRange dev_range{distributed::MeshCoordinate(0, 0)};
    CoreCoord grid_size{1, 1};
    std::array<CoreCoord, 8> bank_core0{};
    std::array<CoreCoord, 8> bank_core1{};
    std::array<CoreCoord, 16> sync_cores_16{};
    std::array<CoreCoord, BH_MM_SUB_CORES> mm_core_coords{};
    std::array<CoreCoord, BH_LMHEAD_CORES> lm_core_coords{};
    std::shared_ptr<distributed::MeshBuffer> sync_l1_buf;

    std::shared_ptr<distributed::MeshBuffer> tok_embd_buf;
    std::shared_ptr<distributed::MeshBuffer> cos_sin_rope_buf;
    std::shared_ptr<distributed::MeshBuffer> ds_cos_sin_rope_buf;
    DenseWeight lm_head;
    DenseWeight out_hc_down;
    DenseWeight out_hc_up;
    VecWeight out_norm;
    VecWeight out_hc_norm;
    std::vector<LayerWeights> layers;

    DenseWeight ds_fc;
    DenseWeight ds_sel_proj;
    VecWeight ds_hid_norm;
    VecWeight ds_out_norm;
    std::vector<DsLayerWeights> ds_layers;

    std::shared_ptr<distributed::MeshBuffer> ctrl_buf;
    std::shared_ptr<distributed::MeshBuffer> ple_emb_buf;
    std::shared_ptr<distributed::MeshBuffer> ple_emb_1t_buf;
    std::vector<uint32_t> ctrl_stage;
    std::vector<uint16_t> ple_stage_1t;
    std::vector<uint16_t> ple_stage_pf;
    std::shared_ptr<distributed::MeshBuffer> zero_hc_buf;
    std::shared_ptr<distributed::MeshBuffer> streams_a;
    std::shared_ptr<distributed::MeshBuffer> streams_b;
    std::shared_ptr<distributed::MeshBuffer> norm_buf;
    std::shared_ptr<distributed::MeshBuffer> hc_down_buf;
    std::shared_ptr<distributed::MeshBuffer> hc_act_buf;
    std::shared_ptr<distributed::MeshBuffer> ig_buf;
    std::shared_ptr<distributed::MeshBuffer> hc_mix_buf;
    std::shared_ptr<distributed::MeshBuffer> cur_buf;
    std::shared_ptr<distributed::MeshBuffer> gdn_raw_buf;
    std::shared_ptr<distributed::MeshBuffer> gdn_qkv_buf;
    std::shared_ptr<distributed::MeshBuffer> gdn_z_buf;
    std::shared_ptr<distributed::MeshBuffer> gdn_a_buf;
    std::shared_ptr<distributed::MeshBuffer> gdn_b_buf;
    std::shared_ptr<distributed::MeshBuffer> gdn_tree_states_buf;
    std::shared_ptr<distributed::MeshBuffer> gqa_qf_buf;
    std::shared_ptr<distributed::MeshBuffer> gqa_kr_buf;
    std::shared_ptr<distributed::MeshBuffer> gqa_k_rope_buf;
    std::shared_ptr<distributed::MeshBuffer> gqa_vr_buf;
    std::shared_ptr<distributed::MeshBuffer> attn_out_buf;
    std::shared_ptr<distributed::MeshBuffer> delta_buf;
    std::shared_ptr<distributed::MeshBuffer> ple_key_raw_buf;
    std::shared_ptr<distributed::MeshBuffer> ple_key_norm_buf;
    std::shared_ptr<distributed::MeshBuffer> ple_q_norm_buf;
    std::shared_ptr<distributed::MeshBuffer> ple_val_buf;
    std::shared_ptr<distributed::MeshBuffer> ple_gv_buf;
    std::shared_ptr<distributed::MeshBuffer> ple_gvn_buf;
    std::shared_ptr<distributed::MeshBuffer> router_logits_buf;
    std::shared_ptr<distributed::MeshBuffer> router_top8_buf;
    std::shared_ptr<distributed::MeshBuffer> route_meta_buf;
    std::shared_ptr<distributed::MeshBuffer> moe_x_buf;
    std::shared_ptr<distributed::MeshBuffer> moe_act_buf;
    std::shared_ptr<distributed::MeshBuffer> moe_down_buf;
    std::shared_ptr<distributed::MeshBuffer> moe_out_buf;
    std::shared_ptr<distributed::MeshBuffer> sh_gate_buf;
    std::shared_ptr<distributed::MeshBuffer> sh_up_buf;
    std::shared_ptr<distributed::MeshBuffer> sh_act_buf;
    std::shared_ptr<distributed::MeshBuffer> sh_out_buf;
    std::shared_ptr<distributed::MeshBuffer> out_normed_buf;
    std::shared_ptr<distributed::MeshBuffer> lm_in_1t_buf;
    std::shared_ptr<distributed::MeshBuffer> lm_partial_buf;
    std::shared_ptr<distributed::MeshBuffer> lm_out_buf;
    std::shared_ptr<distributed::MeshBuffer> tap_tmp_buf;

    std::shared_ptr<distributed::MeshBuffer> ds_fc_a_buf;
    std::shared_ptr<distributed::MeshBuffer> ds_fc_b_buf;
    std::shared_ptr<distributed::MeshBuffer> ds_fc_norm_buf;
    std::shared_ptr<distributed::MeshBuffer> ds_k_tmp_buf;
    std::shared_ptr<distributed::MeshBuffer> ds_k_normed_buf;
    std::shared_ptr<distributed::MeshBuffer> ds_k_rope_buf;
    std::shared_ptr<distributed::MeshBuffer> ds_v_tmp_buf;
    std::shared_ptr<distributed::MeshBuffer> ds_x_a_buf;
    std::shared_ptr<distributed::MeshBuffer> ds_x_b_buf;
    std::shared_ptr<distributed::MeshBuffer> ds_x_norm_buf;
    std::shared_ptr<distributed::MeshBuffer> ds_dyn_buf;
    std::shared_ptr<distributed::MeshBuffer> ds_x_conv_buf;
    std::shared_ptr<distributed::MeshBuffer> ds_q_raw_buf;
    std::shared_ptr<distributed::MeshBuffer> ds_q_buf;
    std::shared_ptr<distributed::MeshBuffer> ds_q_rope_buf;
    std::shared_ptr<distributed::MeshBuffer> ds_attn_buf;
    std::shared_ptr<distributed::MeshBuffer> ds_o_buf;
    std::shared_ptr<distributed::MeshBuffer> ds_gate_buf;
    std::shared_ptr<distributed::MeshBuffer> ds_up_buf;
    std::shared_ptr<distributed::MeshBuffer> ds_act_buf;
    std::shared_ptr<distributed::MeshBuffer> ds_ffn_buf;
    std::shared_ptr<distributed::MeshBuffer> ds_out_norm_buf;
    std::shared_ptr<distributed::MeshBuffer> ds_h_proj_buf;
    std::shared_ptr<distributed::MeshBuffer> ds_tap_tile_buf;

    std::array<SeqState, Q4_MAX_SEQS> seqs;
    std::unordered_map<uint64_t, PipelinePack> prefill_cache;
    std::unordered_map<uint64_t, PipelinePack> decode_cache;
    std::unordered_map<uint64_t, PipelinePack> verify_b8_cache;
    std::unordered_map<uint64_t, PipelinePack> commit_cache;
    std::unordered_map<uint64_t, PipelinePack> ds_draft_cache;
    std::unordered_map<uint64_t, PipelinePack> ds_sync_cache;
    PipelinePack lm_head_1t_pack;
    bool lm_head_1t_ready = false;
    uint64_t trace_clock = 0u;
    std::mutex exec_mtx;

    DenseWeight* get_dense_slot(int layer_idx, int slot_id) {
        if (slot_id == BH_SLOT_LM_HEAD) return &lm_head;
        if (slot_id == BH_SLOT_OUT_HC_DOWN) return &out_hc_down;
        if (slot_id == BH_SLOT_OUT_HC_UP) return &out_hc_up;
        if (slot_id == BH_SLOT_DS_FC) return &ds_fc;
        if (slot_id == BH_SLOT_DS_SEL_PROJ) return &ds_sel_proj;
        if ((slot_id >= BH_SLOT_DS_Q && slot_id <= BH_SLOT_DS_CONV_PROJ) || slot_id == BH_SLOT_DS_FFN_CONV_PROJ) {
            if (layer_idx < 0) return nullptr;
            if (layer_idx >= static_cast<int>(ds_layers.size())) ds_layers.resize(static_cast<size_t>(layer_idx + 1));
            auto& d = ds_layers[layer_idx];
            switch (slot_id) {
                case BH_SLOT_DS_Q: return &d.q;
                case BH_SLOT_DS_K: return &d.k;
                case BH_SLOT_DS_V: return &d.v;
                case BH_SLOT_DS_O: return &d.o;
                case BH_SLOT_DS_GATE: return &d.gate;
                case BH_SLOT_DS_UP: return &d.up;
                case BH_SLOT_DS_DOWN: return &d.down;
                case BH_SLOT_DS_CONV_PROJ: return &d.conv_proj;
                case BH_SLOT_DS_FFN_CONV_PROJ: return &d.ffn_conv_proj;
                default: return nullptr;
            }
        }
        if (layer_idx < 0 || layer_idx >= n_layers) return nullptr;
        auto& l = layers[layer_idx];
        switch (slot_id) {
            case BH_SLOT_HC_ATTN_DOWN: return &l.hc_attn_down;
            case BH_SLOT_HC_ATTN_UP: return &l.hc_attn_up;
            case BH_SLOT_HC_FFN_DOWN: return &l.hc_ffn_down;
            case BH_SLOT_HC_FFN_UP: return &l.hc_ffn_up;
            case BH_SLOT_GDN_WQKV: return &l.gdn_wqkv;
            case BH_SLOT_GDN_WGATE: return &l.gdn_wgate;
            case BH_SLOT_GDN_WO: return &l.gdn_wo;
            case BH_SLOT_GQA_WQ: return &l.gqa_wq;
            case BH_SLOT_GQA_WK: return &l.gqa_wk;
            case BH_SLOT_GQA_WV: return &l.gqa_wv;
            case BH_SLOT_GQA_WO: return &l.gqa_wo;
            case BH_SLOT_ROUTER: return &l.router;
            case BH_SLOT_SH_GATE: return &l.sh_gate;
            case BH_SLOT_SH_UP: return &l.sh_up;
            case BH_SLOT_SH_DOWN: return &l.sh_down;
            case BH_SLOT_PLE_KEY: return &l.ple_key;
            case BH_SLOT_PLE_VAL: return &l.ple_val;
            default: return nullptr;
        }
    }

    VecWeight* get_vec_slot(int layer_idx, int vec_id) {
        if (vec_id == BH_VEC_OUT_NORM) return &out_norm;
        if (vec_id == BH_VEC_OUT_HC_NORM) return &out_hc_norm;
        if (vec_id == BH_VEC_DS_HID_NORM) return &ds_hid_norm;
        if (vec_id == BH_VEC_DS_OUT_NORM) return &ds_out_norm;
        if ((vec_id >= BH_VEC_DS_IN_NORM && vec_id <= BH_VEC_DS_BASE_KERN) || vec_id == BH_VEC_DS_FFN_BASE_KERN) {
            if (layer_idx < 0) return nullptr;
            if (layer_idx >= static_cast<int>(ds_layers.size())) ds_layers.resize(static_cast<size_t>(layer_idx + 1));
            auto& d = ds_layers[layer_idx];
            switch (vec_id) {
                case BH_VEC_DS_IN_NORM: return &d.in_norm;
                case BH_VEC_DS_POST_NORM: return &d.post_norm;
                case BH_VEC_DS_Q_NORM: return &d.q_norm;
                case BH_VEC_DS_K_NORM: return &d.k_norm;
                case BH_VEC_DS_BASE_KERN: return &d.base_kern;
                case BH_VEC_DS_FFN_BASE_KERN: return &d.ffn_base_kern;
                default: return nullptr;
            }
        }
        if (layer_idx < 0 || layer_idx >= n_layers) return nullptr;
        auto& l = layers[layer_idx];
        switch (vec_id) {
            case BH_VEC_HC_ATTN_NORM: return &l.hc_attn_norm;
            case BH_VEC_HC_FFN_NORM: return &l.hc_ffn_norm;
            case BH_VEC_GDN_CONV_W: return &l.gdn_conv_w;
            case BH_VEC_GDN_SSM_A: return &l.gdn_ssm_a;
            case BH_VEC_GDN_SSM_DT: return &l.gdn_ssm_dt;
            case BH_VEC_GDN_SSM_NORM: return &l.gdn_ssm_norm;
            case BH_VEC_GQA_Q_NORM: return &l.gqa_q_norm;
            case BH_VEC_GQA_K_NORM: return &l.gqa_k_norm;
            case BH_VEC_SH_GATE_W: return &l.sh_gate_w;
            case BH_VEC_PLE_NORM_KEY: return &l.ple_norm_key;
            case BH_VEC_PLE_NORM_QUERY: return &l.ple_norm_query;
            case BH_VEC_PLE_NORM_CONV: return &l.ple_norm_conv;
            case BH_VEC_PLE_CONV_W: return &l.ple_conv_w;
            default: return nullptr;
        }
    }

    uint32_t embd_tiles() const { return static_cast<uint32_t>((n_embd + 31) / 32); }
    uint32_t hc_tiles() const { return static_cast<uint32_t>(hc_mult) * embd_tiles(); }
    uint32_t n_ff_exp_tiles() const { return static_cast<uint32_t>((n_ff_exp + 31) / 32); }
    uint32_t n_ff_sh_tiles() const { return static_cast<uint32_t>((n_ff_sh + 31) / 32); }
    uint32_t max_ctx_tiles() const { return static_cast<uint32_t>((max_ctx + 31) / 32); }

    void init_cores_and_sync() {
        grid_size = dev->compute_with_storage_grid_size();
        auto dram_cores0 = dev->get_optimal_dram_bank_to_logical_worker_assignment(NOC::NOC_0, distributed::MeshCoordinate(0, 0));
        auto dram_cores1 = dev->get_optimal_dram_bank_to_logical_worker_assignment(NOC::NOC_1, distributed::MeshCoordinate(0, 0));
        std::set<CoreCoord> used;
        for (uint32_t b = 0u; b < BH_N_BANKS; ++b) {
            CoreCoord c = (b < dram_cores0.size()) ? dram_cores0[b] : CoreCoord{b % grid_size.x, b / grid_size.x};
            bank_core0[b] = c;
            used.insert(c);
        }
        auto pick_nearest = [&](CoreCoord ref) -> CoreCoord {
            CoreCoord best{0, 0};
            int best_d = 1 << 30;
            bool found = false;
            for (uint32_t y = 0u; y < grid_size.y; ++y) {
                for (uint32_t x = 0u; x < grid_size.x; ++x) {
                    CoreCoord c{x, y};
                    if (used.count(c)) continue;
                    int d = std::abs(static_cast<int>(x) - static_cast<int>(ref.x)) +
                            std::abs(static_cast<int>(y) - static_cast<int>(ref.y));
                    if (d < best_d) {
                        best_d = d;
                        best = c;
                        found = true;
                    }
                }
            }
            if (!found) return ref;
            used.insert(best);
            return best;
        };
        for (uint32_t b = 0u; b < BH_N_BANKS; ++b) {
            CoreCoord cand = (b < dram_cores1.size()) ? dram_cores1[b] : bank_core0[b];
            if (!used.count(cand)) {
                used.insert(cand);
                bank_core1[b] = cand;
            } else {
                bank_core1[b] = pick_nearest(cand);
            }
        }
        for (uint32_t b = 0u; b < BH_N_BANKS; ++b) {
            sync_cores_16[b * 2u + 0u] = bank_core0[b];
            sync_cores_16[b * 2u + 1u] = bank_core1[b];
            mm_core_coords[b * 2u + 0u] = bank_core0[b];
            mm_core_coords[b * 2u + 1u] = bank_core1[b];
            lm_core_coords[b * 4u + 0u] = bank_core0[b];
            lm_core_coords[b * 4u + 1u] = bank_core1[b];
            lm_core_coords[b * 4u + 2u] = pick_nearest(bank_core0[b]);
            lm_core_coords[b * 4u + 3u] = pick_nearest(bank_core1[b]);
        }
        uint32_t total_cores = grid_size.x * grid_size.y;
        CoreRangeSet sync_crs(CoreRange({0u, 0u}, {grid_size.x - 1u, grid_size.y - 1u}));
        ShardSpecBuffer shard_spec(
            sync_crs,
            {1u, 1u},
            ShardOrientation::ROW_MAJOR,
            {1u, 1u},
            {total_cores, 1u});
        distributed::DeviceLocalBufferConfig sync_cfg{
            .page_size = 1024u,
            .buffer_type = BufferType::L1,
            .sharding_args = BufferShardingArgs(shard_spec, TensorMemoryLayout::HEIGHT_SHARDED),
        };
        sync_l1_buf = distributed::MeshBuffer::create(
            distributed::ReplicatedBufferConfig{.size = total_cores * 1024u}, sync_cfg, dev.get());
        auto& cq = dev->mesh_command_queue(0);
        q4_zero_buf(cq, sync_l1_buf, true);
        rad_tt_shared_add_l1_bytes(total_cores * 1024u);
    }

    void init_seq_state(int seq_id) {
        if (seq_id < 0 || seq_id >= static_cast<int>(Q4_MAX_SEQS)) return;
        auto& sq = seqs[seq_id];
        if (sq.initialized) return;
        auto& cq = dev->mesh_command_queue(0);
        uint32_t hct = hc_tiles();
        uint32_t et = embd_tiles();
        uint32_t mct = max_ctx_tiles();
        uint32_t kv_tiles = static_cast<uint32_t>(n_head_kv) * mct * static_cast<uint32_t>(head_dim / 32);
        sq.gdn_conv_state.resize(n_layers);
        sq.gdn_ssm_state.resize(n_layers);
        sq.gqa_k_cache.resize(n_layers);
        sq.gqa_v_cache.resize(n_layers);
        sq.ple_conv_state.resize(n_layers);
        sq.gdn_raw_tree.resize(n_layers);
        sq.gdn_qkv_tree.resize(n_layers);
        sq.gdn_a_tree.resize(n_layers);
        sq.gdn_b_tree.resize(n_layers);
        sq.ple_gvn_tree.resize(n_layers);
        sq.tap_tree.resize(std::max<size_t>(1u, tap_layers.size()));
        uint64_t added = 0u;
        for (int li = 0; li < n_layers; ++li) {
            const auto& lw = layers[li];
            if (lw.has_gdn) {
                sq.gdn_conv_state[li] = q4_make_dram(dev, 256u * Q4_TILE_BF16, Q4_TILE_BF16);
                sq.gdn_ssm_state[li] = q4_make_dram(dev, 32u * 16u * Q4_TILE_BF16, Q4_TILE_BF16);
                sq.gdn_raw_tree[li] = q4_make_dram(dev, 256u * Q4_TILE_BF16, Q4_TILE_BF16);
                sq.gdn_qkv_tree[li] = q4_make_dram(dev, 256u * Q4_TILE_BF16, Q4_TILE_BF16);
                sq.gdn_a_tree[li] = q4_make_dram(dev, Q4_TILE_BF16, Q4_TILE_BF16);
                sq.gdn_b_tree[li] = q4_make_dram(dev, Q4_TILE_BF16, Q4_TILE_BF16);
                q4_zero_buf(cq, sq.gdn_conv_state[li], false);
                q4_zero_buf(cq, sq.gdn_ssm_state[li], false);
                added += sq.gdn_conv_state[li]->size() + sq.gdn_ssm_state[li]->size() +
                         sq.gdn_raw_tree[li]->size() + sq.gdn_qkv_tree[li]->size() +
                         sq.gdn_a_tree[li]->size() + sq.gdn_b_tree[li]->size();
            }
            if (lw.has_gqa) {
                sq.gqa_k_cache[li] = q4_make_dram(dev, static_cast<uint64_t>(kv_tiles) * Q4_TILE_BF16, Q4_TILE_BF16);
                sq.gqa_v_cache[li] = q4_make_dram(dev, static_cast<uint64_t>(kv_tiles) * Q4_TILE_BF16, Q4_TILE_BF16);
                q4_zero_buf(cq, sq.gqa_k_cache[li], false);
                q4_zero_buf(cq, sq.gqa_v_cache[li], false);
                added += sq.gqa_k_cache[li]->size() + sq.gqa_v_cache[li]->size();
            }
            if (lw.has_ple) {
                sq.ple_conv_state[li] = q4_make_dram(dev, hct * Q4_TILE_BF16, Q4_TILE_BF16);
                sq.ple_gvn_tree[li] = q4_make_dram(dev, hct * Q4_TILE_BF16, Q4_TILE_BF16);
                q4_zero_buf(cq, sq.ple_conv_state[li], false);
                added += sq.ple_conv_state[li]->size() + sq.ple_gvn_tree[li]->size();
            }
        }
        if (has_dstreamer && ds_n_layers > 0) {
            uint32_t ntaps = std::max<uint32_t>(1u, static_cast<uint32_t>(tap_layers.size()));
            for (uint32_t ti = 0u; ti < ntaps; ++ti) {
                sq.tap_tree[ti] = q4_make_dram(dev, et * Q4_TILE_BF16, Q4_TILE_BF16);
                added += sq.tap_tree[ti]->size();
            }
            sq.ds_tap_ring = q4_make_dram(dev, static_cast<uint64_t>(ntaps) * Q4_DS_RING_TILES * et * Q4_TILE_BF16, Q4_TILE_BF16);
            q4_zero_buf(cq, sq.ds_tap_ring, false);
            added += sq.ds_tap_ring->size();
            uint32_t d_kv_tiles = static_cast<uint32_t>(n_head_kv) * ds_d_tiles;
            sq.ds_k_ring.resize(ds_n_layers);
            sq.ds_v_ring.resize(ds_n_layers);
            for (int dl = 0; dl < ds_n_layers; ++dl) {
                sq.ds_k_ring[dl] = q4_make_dram(dev, static_cast<uint64_t>(Q4_DS_RING_TILES) * d_kv_tiles * Q4_TILE_BF16, Q4_TILE_BF16);
                sq.ds_v_ring[dl] = q4_make_dram(dev, static_cast<uint64_t>(Q4_DS_RING_TILES) * d_kv_tiles * Q4_TILE_BF16, Q4_TILE_BF16);
                q4_zero_buf(cq, sq.ds_k_ring[dl], false);
                q4_zero_buf(cq, sq.ds_v_ring[dl], false);
                added += sq.ds_k_ring[dl]->size() + sq.ds_v_ring[dl]->size();
            }
        }
        distributed::Finish(cq);
        sq.ds_kv_synced_pos = 0;
        sq.initialized = true;
        rad_tt_shared_add_dram_bytes(added);
    }

    void reset_seq_state(int seq_id) {
        if (seq_id < 0 || seq_id >= static_cast<int>(Q4_MAX_SEQS)) return;
        init_seq_state(seq_id);
        auto& sq = seqs[seq_id];
        auto& cq = dev->mesh_command_queue(0);
        for (int li = 0; li < n_layers; ++li) {
            if (sq.gdn_conv_state[li]) q4_zero_buf(cq, sq.gdn_conv_state[li], false);
            if (sq.gdn_ssm_state[li]) q4_zero_buf(cq, sq.gdn_ssm_state[li], false);
            if (sq.ple_conv_state[li]) q4_zero_buf(cq, sq.ple_conv_state[li], false);
        }
        if (sq.ds_tap_ring) q4_zero_buf(cq, sq.ds_tap_ring, false);
        for (auto& b : sq.ds_k_ring) if (b) q4_zero_buf(cq, b, false);
        for (auto& b : sq.ds_v_ring) if (b) q4_zero_buf(cq, b, false);
        sq.ds_kv_synced_pos = 0;
        distributed::Finish(cq);
    }

    void release_trace_pack(PipelinePack& p) {
        if (p.has_trace && dev) {
            try {
                dev->release_mesh_trace(p.trace_id);
            } catch (const std::exception&) {
            }
            p.has_trace = false;
        }
    }

    void evict_traces_if_full(std::unordered_map<uint64_t, PipelinePack>& cache) {
        size_t active = 0u;
        for (const auto& kv : cache) {
            if (kv.second.has_trace) ++active;
        }
        while (active >= Q4_MAX_TRACE_BUCKETS) {
            auto oldest = cache.end();
            for (auto it = cache.begin(); it != cache.end(); ++it) {
                if (!it->second.has_trace) continue;
                if (oldest == cache.end() || it->second.last_use < oldest->second.last_use) oldest = it;
            }
            if (oldest == cache.end()) break;
            release_trace_pack(oldest->second);
            --active;
        }
    }

    distributed::MeshWorkload wl_embed_hc(
        const std::shared_ptr<distributed::MeshBuffer>& ctrl,
        const std::shared_ptr<distributed::MeshBuffer>& embd,
        const std::shared_ptr<distributed::MeshBuffer>& cur,
        const std::shared_ptr<distributed::MeshBuffer>& streams,
        uint32_t m_override
    ) {
        uint32_t et = embd_tiles();
        Program prog = CreateProgram(*dev);
        auto [nc, all_cores, g1, g2, w1, w2] = split_work_to_cores(grid_size, et);
        (void)nc;
        uint32_t max_w = std::max(w1, w2);
        q4_add_cb(prog, all_cores, tt::CBIndex::c_0, sizeof(BhCtrlHeader), sizeof(BhCtrlHeader), tt::DataFormat::UInt32);
        q4_add_cb(prog, all_cores, tt::CBIndex::c_1, static_cast<uint32_t>(n_embd * 2), static_cast<uint32_t>(n_embd * 2), tt::DataFormat::Float16_b);
        q4_add_cb(prog, all_cores, tt::CBIndex::c_2, std::max(1u, max_w) * Q4_TILE_BF16, Q4_TILE_BF16, tt::DataFormat::Float16_b);
        std::vector<uint32_t> ct;
        TensorAccessorArgs(*ctrl).append_to(ct);
        TensorAccessorArgs(*embd).append_to(ct);
        TensorAccessorArgs(*cur).append_to(ct);
        TensorAccessorArgs(*streams).append_to(ct);
        auto k = CreateKernel(prog, q4_kpath("bh_qwen4/ops/embed_hc_init.cpp"), all_cores,
            DataMovementConfig{.processor = DataMovementProcessor::RISCV_0, .noc = NOC::RISCV_0_default, .compile_args = ct});
        uint32_t off = 0u;
        for (const auto& [ranges, wpc] : {std::make_pair(g1, w1), std::make_pair(g2, w2)}) {
            if (!wpc) continue;
            for (const auto& r : ranges.ranges()) {
                for (const auto& c : r) {
                    SetRuntimeArgs(prog, k, c, {
                        static_cast<uint32_t>(ctrl->address()),
                        static_cast<uint32_t>(embd->address()),
                        static_cast<uint32_t>(cur->address()),
                        static_cast<uint32_t>(streams->address()),
                        off, wpc, m_override
                    });
                    off += wpc;
                }
            }
        }
        distributed::MeshWorkload wl;
        wl.add_program(dev_range, std::move(prog));
        return wl;
    }

    distributed::MeshWorkload wl_hc_norm(
        const std::shared_ptr<distributed::MeshBuffer>& x,
        const std::shared_ptr<distributed::MeshBuffer>& w,
        const std::shared_ptr<distributed::MeshBuffer>& out,
        uint32_t n_streams,
        uint32_t n_tiles,
        uint32_t mt
    ) {
        uint32_t total = mt * n_streams;
        Program prog = CreateProgram(*dev);
        auto [nc, all_cores, g1, g2, w1, w2] = split_work_to_cores(grid_size, total);
        (void)nc;
        uint32_t chunk_w = std::min<uint32_t>(8u, n_tiles);
        q4_add_cb(prog, all_cores, tt::CBIndex::c_0, n_tiles * Q4_TILE_BF16, Q4_TILE_BF16, tt::DataFormat::Float16_b);
        q4_add_cb(prog, all_cores, tt::CBIndex::c_1, chunk_w * Q4_TILE_BF16, Q4_TILE_BF16, tt::DataFormat::Float16_b);
        q4_add_cb(prog, all_cores, tt::CBIndex::c_2, Q4_TILE_BF16, Q4_TILE_BF16, tt::DataFormat::Float16_b);
        q4_add_cb(prog, all_cores, tt::CBIndex::c_16, chunk_w * Q4_TILE_BF16, Q4_TILE_BF16, tt::DataFormat::Float16_b);
        q4_add_cb(prog, all_cores, tt::CBIndex::c_24, Q4_TILE_BF16, Q4_TILE_BF16, tt::DataFormat::Float16_b);
        q4_add_cb(prog, all_cores, tt::CBIndex::c_25, Q4_TILE_BF16, Q4_TILE_BF16, tt::DataFormat::Float16_b);
        q4_add_cb(prog, all_cores, tt::CBIndex::c_26, chunk_w * Q4_TILE_BF16, Q4_TILE_BF16, tt::DataFormat::Float16_b);
        uint32_t eps_b = q4_f32_bits(rms_eps);
        uint32_t inv_n_b = q4_f32_bits(1.0f / static_cast<float>(n_tiles * 32u));
        std::vector<uint32_t> rct = {0u, n_streams, n_tiles, eps_b, inv_n_b};
        TensorAccessorArgs(*x).append_to(rct);
        TensorAccessorArgs(*w).append_to(rct);
        std::vector<uint32_t> wct = {0u, n_streams, n_tiles};
        TensorAccessorArgs(*out).append_to(wct);
        std::vector<uint32_t> cct = {0u, n_streams, n_tiles, eps_b, inv_n_b};
        auto rd = CreateKernel(prog, q4_kpath("bh_qwen4/ops/reader_hc.cpp"), all_cores,
            DataMovementConfig{.processor = DataMovementProcessor::RISCV_0, .noc = NOC::NOC_0, .compile_args = rct});
        auto wr = CreateKernel(prog, q4_kpath("bh_qwen4/ops/writer_hc.cpp"), all_cores,
            DataMovementConfig{.processor = DataMovementProcessor::RISCV_1, .noc = NOC::NOC_1, .compile_args = wct});
        auto cp = CreateKernel(prog, q4_kpath("bh_qwen4/ops/compute_hc.cpp"), all_cores,
            ComputeConfig{.math_fidelity = MathFidelity::HiFi2, .compile_args = cct});
        uint32_t off = 0u;
        for (const auto& [ranges, wpc] : {std::make_pair(g1, w1), std::make_pair(g2, w2)}) {
            if (!wpc) continue;
            for (const auto& r : ranges.ranges()) {
                for (const auto& c : r) {
                    SetRuntimeArgs(prog, rd, c, {static_cast<uint32_t>(x->address()), static_cast<uint32_t>(w->address()), off, wpc});
                    SetRuntimeArgs(prog, wr, c, {static_cast<uint32_t>(out->address()), off, wpc});
                    SetRuntimeArgs(prog, cp, c, {wpc});
                    off += wpc;
                }
            }
        }
        distributed::MeshWorkload wl;
        wl.add_program(dev_range, std::move(prog));
        return wl;
    }

    distributed::MeshWorkload wl_hc_act(
        const std::shared_ptr<distributed::MeshBuffer>& in,
        const std::shared_ptr<distributed::MeshBuffer>& act,
        const std::shared_ptr<distributed::MeshBuffer>& ig,
        uint32_t mt
    ) {
        Program prog = CreateProgram(*dev);
        auto [nc, all_cores, g1, g2, w1, w2] = split_work_to_cores(grid_size, mt);
        (void)nc;
        q4_add_cb(prog, all_cores, tt::CBIndex::c_0, 2u * Q4_TILE_BF16, Q4_TILE_BF16, tt::DataFormat::Float16_b);
        q4_add_cb(prog, all_cores, tt::CBIndex::c_16, 2u * Q4_TILE_BF16, Q4_TILE_BF16, tt::DataFormat::Float16_b);
        std::vector<uint32_t> rct = {1u};
        TensorAccessorArgs(*in).append_to(rct);
        std::vector<uint32_t> wct = {1u};
        TensorAccessorArgs(*act).append_to(wct);
        TensorAccessorArgs(*ig).append_to(wct);
        auto rd = CreateKernel(prog, q4_kpath("bh_qwen4/ops/reader_hc.cpp"), all_cores,
            DataMovementConfig{.processor = DataMovementProcessor::RISCV_0, .noc = NOC::NOC_0, .compile_args = rct});
        auto wr = CreateKernel(prog, q4_kpath("bh_qwen4/ops/writer_hc.cpp"), all_cores,
            DataMovementConfig{.processor = DataMovementProcessor::RISCV_1, .noc = NOC::NOC_1, .compile_args = wct});
        auto cp = CreateKernel(prog, q4_kpath("bh_qwen4/ops/compute_hc.cpp"), all_cores,
            ComputeConfig{.math_fidelity = MathFidelity::HiFi2, .compile_args = {1u}});
        uint32_t off = 0u;
        for (const auto& [ranges, wpc] : {std::make_pair(g1, w1), std::make_pair(g2, w2)}) {
            if (!wpc) continue;
            for (const auto& r : ranges.ranges()) {
                for (const auto& c : r) {
                    SetRuntimeArgs(prog, rd, c, {static_cast<uint32_t>(in->address()), off, wpc});
                    SetRuntimeArgs(prog, wr, c, {static_cast<uint32_t>(act->address()), static_cast<uint32_t>(ig->address()), off, wpc});
                    SetRuntimeArgs(prog, cp, c, {wpc});
                    off += wpc;
                }
            }
        }
        distributed::MeshWorkload wl;
        wl.add_program(dev_range, std::move(prog));
        return wl;
    }

    distributed::MeshWorkload wl_hc_mix(
        const std::shared_ptr<distributed::MeshBuffer>& norm,
        const std::shared_ptr<distributed::MeshBuffer>& mix,
        const std::shared_ptr<distributed::MeshBuffer>& out,
        uint32_t n_streams,
        uint32_t n_tiles,
        uint32_t mt,
        float inv_m
    ) {
        uint32_t total = mt * n_tiles;
        Program prog = CreateProgram(*dev);
        auto [nc, all_cores, g1, g2, w1, w2] = split_work_to_cores(grid_size, total);
        (void)nc;
        q4_add_cb(prog, all_cores, tt::CBIndex::c_0, 2u * n_streams * Q4_TILE_BF16, Q4_TILE_BF16, tt::DataFormat::Float16_b);
        q4_add_cb(prog, all_cores, tt::CBIndex::c_1, 2u * n_streams * Q4_TILE_BF16, Q4_TILE_BF16, tt::DataFormat::Float16_b);
        q4_add_cb(prog, all_cores, tt::CBIndex::c_16, 2u * Q4_TILE_BF16, Q4_TILE_BF16, tt::DataFormat::Float16_b);
        q4_add_cb(prog, all_cores, tt::CBIndex::c_24, 2u * Q4_TILE_BF16, Q4_TILE_BF16, tt::DataFormat::Float16_b);
        q4_add_cb(prog, all_cores, tt::CBIndex::c_25, 4u * Q4_TILE_BF16, Q4_TILE_BF16, tt::DataFormat::Float16_b);
        uint32_t inv_m_b = q4_f32_bits(inv_m);
        std::vector<uint32_t> rct = {2u, n_streams, n_tiles, inv_m_b};
        TensorAccessorArgs(*norm).append_to(rct);
        TensorAccessorArgs(*mix).append_to(rct);
        std::vector<uint32_t> wct = {2u, n_streams, n_tiles};
        TensorAccessorArgs(*out).append_to(wct);
        auto rd = CreateKernel(prog, q4_kpath("bh_qwen4/ops/reader_hc.cpp"), all_cores,
            DataMovementConfig{.processor = DataMovementProcessor::RISCV_0, .noc = NOC::NOC_0, .compile_args = rct});
        auto wr = CreateKernel(prog, q4_kpath("bh_qwen4/ops/writer_hc.cpp"), all_cores,
            DataMovementConfig{.processor = DataMovementProcessor::RISCV_1, .noc = NOC::NOC_1, .compile_args = wct});
        auto cp = CreateKernel(prog, q4_kpath("bh_qwen4/ops/compute_hc.cpp"), all_cores,
            ComputeConfig{.math_fidelity = MathFidelity::HiFi2, .compile_args = {2u, n_streams, n_tiles, inv_m_b}});
        uint32_t off = 0u;
        for (const auto& [ranges, wpc] : {std::make_pair(g1, w1), std::make_pair(g2, w2)}) {
            if (!wpc) continue;
            for (const auto& r : ranges.ranges()) {
                for (const auto& c : r) {
                    SetRuntimeArgs(prog, rd, c, {static_cast<uint32_t>(norm->address()), static_cast<uint32_t>(mix->address()), off, wpc});
                    SetRuntimeArgs(prog, wr, c, {static_cast<uint32_t>(out->address()), off, wpc});
                    SetRuntimeArgs(prog, cp, c, {wpc});
                    off += wpc;
                }
            }
        }
        distributed::MeshWorkload wl;
        wl.add_program(dev_range, std::move(prog));
        return wl;
    }

    distributed::MeshWorkload wl_hc_inject(
        const std::shared_ptr<distributed::MeshBuffer>& st,
        const std::shared_ptr<distributed::MeshBuffer>& dt,
        const std::shared_ptr<distributed::MeshBuffer>& ig,
        const std::shared_ptr<distributed::MeshBuffer>& st_out,
        uint32_t n_streams,
        uint32_t n_tiles,
        uint32_t mt
    ) {
        uint32_t total = mt * n_tiles;
        Program prog = CreateProgram(*dev);
        auto [nc, all_cores, g1, g2, w1, w2] = split_work_to_cores(grid_size, total);
        (void)nc;
        q4_add_cb(prog, all_cores, tt::CBIndex::c_0, 2u * Q4_TILE_BF16, Q4_TILE_BF16, tt::DataFormat::Float16_b);
        q4_add_cb(prog, all_cores, tt::CBIndex::c_1, 2u * Q4_TILE_BF16, Q4_TILE_BF16, tt::DataFormat::Float16_b);
        q4_add_cb(prog, all_cores, tt::CBIndex::c_2, 2u * Q4_TILE_BF16, Q4_TILE_BF16, tt::DataFormat::Float16_b);
        q4_add_cb(prog, all_cores, tt::CBIndex::c_3, Q4_TILE_BF16, Q4_TILE_BF16, tt::DataFormat::Float16_b);
        q4_add_cb(prog, all_cores, tt::CBIndex::c_16, 2u * Q4_TILE_BF16, Q4_TILE_BF16, tt::DataFormat::Float16_b);
        q4_add_cb(prog, all_cores, tt::CBIndex::c_24, Q4_TILE_BF16, Q4_TILE_BF16, tt::DataFormat::Float16_b);
        std::vector<uint32_t> rct = {3u, n_streams, n_tiles};
        TensorAccessorArgs(*st).append_to(rct);
        TensorAccessorArgs(*dt).append_to(rct);
        TensorAccessorArgs(*ig).append_to(rct);
        std::vector<uint32_t> wct = {3u, n_streams, n_tiles};
        TensorAccessorArgs(*st_out).append_to(wct);
        auto rd = CreateKernel(prog, q4_kpath("bh_qwen4/ops/reader_hc.cpp"), all_cores,
            DataMovementConfig{.processor = DataMovementProcessor::RISCV_0, .noc = NOC::NOC_0, .compile_args = rct});
        auto wr = CreateKernel(prog, q4_kpath("bh_qwen4/ops/writer_hc.cpp"), all_cores,
            DataMovementConfig{.processor = DataMovementProcessor::RISCV_1, .noc = NOC::NOC_1, .compile_args = wct});
        auto cp = CreateKernel(prog, q4_kpath("bh_qwen4/ops/compute_hc.cpp"), all_cores,
            ComputeConfig{.math_fidelity = MathFidelity::HiFi2, .compile_args = {3u, n_streams, n_tiles}});
        uint32_t off = 0u;
        for (const auto& [ranges, wpc] : {std::make_pair(g1, w1), std::make_pair(g2, w2)}) {
            if (!wpc) continue;
            for (const auto& r : ranges.ranges()) {
                for (const auto& c : r) {
                    SetRuntimeArgs(prog, rd, c, {
                        static_cast<uint32_t>(st->address()),
                        static_cast<uint32_t>(dt->address()),
                        static_cast<uint32_t>(ig->address()),
                        off, wpc
                    });
                    SetRuntimeArgs(prog, wr, c, {static_cast<uint32_t>(st_out->address()), off, wpc});
                    SetRuntimeArgs(prog, cp, c, {wpc});
                    off += wpc;
                }
            }
        }
        distributed::MeshWorkload wl;
        wl.add_program(dev_range, std::move(prog));
        return wl;
    }

    distributed::MeshWorkload wl_hc_post_ffn(
        const std::shared_ptr<distributed::MeshBuffer>& rl,
        const std::shared_ptr<distributed::MeshBuffer>& moe,
        const std::shared_ptr<distributed::MeshBuffer>& sh,
        const std::shared_ptr<distributed::MeshBuffer>& ig,
        const std::shared_ptr<distributed::MeshBuffer>& st,
        const std::shared_ptr<distributed::MeshBuffer>& st_out,
        uint32_t n_streams,
        uint32_t n_tiles,
        uint32_t mt,
        uint32_t router_nt
    ) {
        uint32_t total = mt * n_tiles;
        Program prog = CreateProgram(*dev);
        auto [nc, all_cores, g1, g2, w1, w2] = split_work_to_cores(grid_size, total);
        (void)nc;
        q4_add_cb(prog, all_cores, tt::CBIndex::c_0, 2u * Q4_TILE_BF16, Q4_TILE_BF16, tt::DataFormat::Float16_b);
        q4_add_cb(prog, all_cores, tt::CBIndex::c_3, 2u * Q4_TILE_BF16, Q4_TILE_BF16, tt::DataFormat::Float16_b);
        q4_add_cb(prog, all_cores, tt::CBIndex::c_4, 2u * Q4_TILE_BF16, Q4_TILE_BF16, tt::DataFormat::Float16_b);
        q4_add_cb(prog, all_cores, tt::CBIndex::c_5, 2u * n_streams * Q4_TILE_BF16, Q4_TILE_BF16, tt::DataFormat::Float16_b);
        q4_add_cb(prog, all_cores, tt::CBIndex::c_6, 2u * n_streams * Q4_TILE_BF16, Q4_TILE_BF16, tt::DataFormat::Float16_b);
        q4_add_cb(prog, all_cores, tt::CBIndex::c_7, Q4_TILE_BF16, Q4_TILE_BF16, tt::DataFormat::Float16_b);
        q4_add_cb(prog, all_cores, tt::CBIndex::c_16, 2u * n_streams * Q4_TILE_BF16, Q4_TILE_BF16, tt::DataFormat::Float16_b);
        q4_add_cb(prog, all_cores, tt::CBIndex::c_25, Q4_TILE_BF16, Q4_TILE_BF16, tt::DataFormat::Float16_b);
        q4_add_cb(prog, all_cores, tt::CBIndex::c_26, n_streams * Q4_TILE_BF16, Q4_TILE_BF16, tt::DataFormat::Float16_b);
        q4_add_cb(prog, all_cores, tt::CBIndex::c_27, Q4_TILE_BF16, Q4_TILE_BF16, tt::DataFormat::Float16_b);
        std::vector<uint32_t> rct = {4u, n_streams, n_tiles};
        TensorAccessorArgs(*rl).append_to(rct);
        TensorAccessorArgs(*moe).append_to(rct);
        TensorAccessorArgs(*sh).append_to(rct);
        TensorAccessorArgs(*ig).append_to(rct);
        TensorAccessorArgs(*st).append_to(rct);
        std::vector<uint32_t> wct = {4u, n_streams, n_tiles};
        TensorAccessorArgs(*st_out).append_to(wct);
        auto rd = CreateKernel(prog, q4_kpath("bh_qwen4/ops/reader_hc.cpp"), all_cores,
            DataMovementConfig{.processor = DataMovementProcessor::RISCV_0, .noc = NOC::NOC_0, .compile_args = rct});
        auto wr = CreateKernel(prog, q4_kpath("bh_qwen4/ops/writer_hc.cpp"), all_cores,
            DataMovementConfig{.processor = DataMovementProcessor::RISCV_1, .noc = NOC::NOC_1, .compile_args = wct});
        auto cp = CreateKernel(prog, q4_kpath("bh_qwen4/ops/compute_hc.cpp"), all_cores,
            ComputeConfig{.math_fidelity = MathFidelity::HiFi2, .compile_args = {4u, n_streams, n_tiles}});
        uint32_t off = 0u;
        for (const auto& [ranges, wpc] : {std::make_pair(g1, w1), std::make_pair(g2, w2)}) {
            if (!wpc) continue;
            for (const auto& r : ranges.ranges()) {
                for (const auto& c : r) {
                    SetRuntimeArgs(prog, rd, c, {
                        static_cast<uint32_t>(rl->address()),
                        static_cast<uint32_t>(moe->address()),
                        static_cast<uint32_t>(sh->address()),
                        static_cast<uint32_t>(ig->address()),
                        static_cast<uint32_t>(st->address()),
                        off, wpc, router_nt
                    });
                    SetRuntimeArgs(prog, wr, c, {static_cast<uint32_t>(st_out->address()), off, wpc});
                    SetRuntimeArgs(prog, cp, c, {wpc});
                    off += wpc;
                }
            }
        }
        distributed::MeshWorkload wl;
        wl.add_program(dev_range, std::move(prog));
        return wl;
    }

    distributed::MeshWorkload wl_ple_gate_val(
        const std::shared_ptr<distributed::MeshBuffer>& k,
        const std::shared_ptr<distributed::MeshBuffer>& q,
        const std::shared_ptr<distributed::MeshBuffer>& v,
        const std::shared_ptr<distributed::MeshBuffer>& gv,
        uint32_t n_streams,
        uint32_t n_tiles,
        uint32_t mt
    ) {
        uint32_t total = mt * n_streams;
        Program prog = CreateProgram(*dev);
        auto [nc, all_cores, g1, g2, w1, w2] = split_work_to_cores(grid_size, total);
        (void)nc;
        q4_add_cb(prog, all_cores, tt::CBIndex::c_0, 2u * Q4_TILE_BF16, Q4_TILE_BF16, tt::DataFormat::Float16_b);
        q4_add_cb(prog, all_cores, tt::CBIndex::c_1, 2u * Q4_TILE_BF16, Q4_TILE_BF16, tt::DataFormat::Float16_b);
        q4_add_cb(prog, all_cores, tt::CBIndex::c_2, Q4_TILE_BF16, Q4_TILE_BF16, tt::DataFormat::Float16_b);
        q4_add_cb(prog, all_cores, tt::CBIndex::c_3, Q4_TILE_BF16, Q4_TILE_BF16, tt::DataFormat::Float16_b);
        q4_add_cb(prog, all_cores, tt::CBIndex::c_4, 2u * Q4_TILE_BF16, Q4_TILE_BF16, tt::DataFormat::Float16_b);
        q4_add_cb(prog, all_cores, tt::CBIndex::c_16, 2u * Q4_TILE_BF16, Q4_TILE_BF16, tt::DataFormat::Float16_b);
        q4_add_cb(prog, all_cores, tt::CBIndex::c_17, Q4_TILE_BF16, Q4_TILE_BF16, tt::DataFormat::Float16_b);
        q4_add_cb(prog, all_cores, tt::CBIndex::c_24, Q4_TILE_BF16, Q4_TILE_BF16, tt::DataFormat::Float16_b);
        q4_add_cb(prog, all_cores, tt::CBIndex::c_25, Q4_TILE_BF16, Q4_TILE_BF16, tt::DataFormat::Float16_b);
        q4_add_cb(prog, all_cores, tt::CBIndex::c_26, Q4_TILE_BF16, Q4_TILE_BF16, tt::DataFormat::Float16_b);
        uint32_t inv_sd = q4_f32_bits(1.0f / std::sqrt(static_cast<float>(n_tiles * 32u)));
        std::vector<uint32_t> rct = {5u, 0u, n_streams, n_tiles, inv_sd};
        TensorAccessorArgs(*k).append_to(rct);
        TensorAccessorArgs(*q).append_to(rct);
        TensorAccessorArgs(*v).append_to(rct);
        std::vector<uint32_t> wct = {5u, 0u, n_streams, n_tiles};
        TensorAccessorArgs(*gv).append_to(wct);
        auto rd = CreateKernel(prog, q4_kpath("bh_qwen4/ops/reader_hc.cpp"), all_cores,
            DataMovementConfig{.processor = DataMovementProcessor::RISCV_0, .noc = NOC::NOC_0, .compile_args = rct});
        auto wr = CreateKernel(prog, q4_kpath("bh_qwen4/ops/writer_hc.cpp"), all_cores,
            DataMovementConfig{.processor = DataMovementProcessor::RISCV_1, .noc = NOC::NOC_1, .compile_args = wct});
        auto cp = CreateKernel(prog, q4_kpath("bh_qwen4/ops/compute_hc.cpp"), all_cores,
            ComputeConfig{.math_fidelity = MathFidelity::HiFi2, .compile_args = {5u, 0u, n_streams, n_tiles}});
        uint32_t off = 0u;
        for (const auto& [ranges, wpc] : {std::make_pair(g1, w1), std::make_pair(g2, w2)}) {
            if (!wpc) continue;
            for (const auto& r : ranges.ranges()) {
                for (const auto& c : r) {
                    SetRuntimeArgs(prog, rd, c, {
                        static_cast<uint32_t>(k->address()),
                        static_cast<uint32_t>(q->address()),
                        static_cast<uint32_t>(v->address()),
                        off, wpc
                    });
                    SetRuntimeArgs(prog, wr, c, {static_cast<uint32_t>(gv->address()), off, wpc});
                    SetRuntimeArgs(prog, cp, c, {wpc});
                    off += wpc;
                }
            }
        }
        distributed::MeshWorkload wl;
        wl.add_program(dev_range, std::move(prog));
        return wl;
    }

    distributed::MeshWorkload wl_ple_conv_add(
        const std::shared_ptr<distributed::MeshBuffer>& ctrl,
        const std::shared_ptr<distributed::MeshBuffer>& gv,
        const std::shared_ptr<distributed::MeshBuffer>& gvn,
        const std::shared_ptr<distributed::MeshBuffer>& cw,
        const std::shared_ptr<distributed::MeshBuffer>& cs,
        const std::shared_ptr<distributed::MeshBuffer>& st,
        const std::shared_ptr<distributed::MeshBuffer>& st_out,
        uint32_t mt
    ) {
        uint32_t ple_sub = (mt > 1u) ? 3u : 1u;
        Program prog = CreateProgram(*dev);
        auto [nc, all_cores, g1, g2, w1, w2] = split_work_to_cores(grid_size, 256u);
        (void)nc;
        q4_add_cb(prog, all_cores, tt::CBIndex::c_0, 8u * Q4_TILE_BF16, Q4_TILE_BF16, tt::DataFormat::Float16_b);
        q4_add_cb(prog, all_cores, tt::CBIndex::c_1, 4u * Q4_TILE_BF16, Q4_TILE_BF16, tt::DataFormat::Float16_b);
        q4_add_cb(prog, all_cores, tt::CBIndex::c_2, (ple_sub == 3u ? 8u : 4u) * Q4_TILE_BF16, Q4_TILE_BF16, tt::DataFormat::Float16_b);
        q4_add_cb(prog, all_cores, tt::CBIndex::c_3, (ple_sub == 3u ? 8u : 4u) * Q4_TILE_BF16, Q4_TILE_BF16, tt::DataFormat::Float16_b);
        q4_add_cb(prog, all_cores, tt::CBIndex::c_4, (ple_sub == 3u) ? 64u : sizeof(BhCtrlHeader), (ple_sub == 3u) ? 64u : sizeof(BhCtrlHeader), tt::DataFormat::UInt32);
        q4_add_cb(prog, all_cores, tt::CBIndex::c_5, Q4_TILE_BF16, Q4_TILE_BF16, tt::DataFormat::Float16_b);
        q4_add_cb(prog, all_cores, tt::CBIndex::c_6, (ple_sub == 3u ? 7u : 1u) * Q4_TILE_BF16, Q4_TILE_BF16, tt::DataFormat::Float16_b);
        q4_add_cb(prog, all_cores, tt::CBIndex::c_7, (ple_sub == 3u ? 2u : mt) * Q4_TILE_BF16, Q4_TILE_BF16, tt::DataFormat::Float16_b);
        q4_add_cb(prog, all_cores, tt::CBIndex::c_8, Q4_TILE_BF16, Q4_TILE_BF16, tt::DataFormat::Float16_b);
        q4_add_cb(prog, all_cores, tt::CBIndex::c_16, 4u * Q4_TILE_BF16, Q4_TILE_BF16, tt::DataFormat::Float16_b);
        q4_add_cb(prog, all_cores, tt::CBIndex::c_24, 2u * Q4_TILE_BF16, Q4_TILE_BF16, tt::DataFormat::Float16_b);
        q4_add_cb(prog, all_cores, tt::CBIndex::c_25, 4u * Q4_TILE_BF16, Q4_TILE_BF16, tt::DataFormat::Float16_b);
        if (ple_sub == 3u) {
            q4_add_cb(prog, all_cores, tt::CBIndex::c_26, 2u * Q4_TILE_BF16, Q4_TILE_BF16, tt::DataFormat::Float16_b);
        }
        std::vector<uint32_t> rct = {5u, ple_sub, static_cast<uint32_t>(hc_mult), embd_tiles(), 0u};
        TensorAccessorArgs(*ctrl).append_to(rct);
        TensorAccessorArgs(*gv).append_to(rct);
        TensorAccessorArgs(*gvn).append_to(rct);
        TensorAccessorArgs(*cw).append_to(rct);
        TensorAccessorArgs(*cs).append_to(rct);
        TensorAccessorArgs(*st).append_to(rct);
        std::vector<uint32_t> wct = {5u, 1u};
        TensorAccessorArgs(*st_out).append_to(wct);
        auto rd = CreateKernel(prog, q4_kpath("bh_qwen4/ops/reader_hc.cpp"), all_cores,
            DataMovementConfig{.processor = DataMovementProcessor::RISCV_0, .noc = NOC::NOC_0, .compile_args = rct});
        auto wr = CreateKernel(prog, q4_kpath("bh_qwen4/ops/writer_hc.cpp"), all_cores,
            DataMovementConfig{.processor = DataMovementProcessor::RISCV_1, .noc = NOC::NOC_1, .compile_args = wct});
        auto cp = CreateKernel(prog, q4_kpath("bh_qwen4/ops/compute_hc.cpp"), all_cores,
            ComputeConfig{.math_fidelity = MathFidelity::HiFi2, .compile_args = {5u, ple_sub}});
        uint32_t off = 0u;
        for (const auto& [ranges, wpc] : {std::make_pair(g1, w1), std::make_pair(g2, w2)}) {
            if (!wpc) continue;
            for (const auto& r : ranges.ranges()) {
                for (const auto& c : r) {
                    SetRuntimeArgs(prog, rd, c, {
                        static_cast<uint32_t>(ctrl->address()),
                        static_cast<uint32_t>(gv->address()),
                        static_cast<uint32_t>(gvn->address()),
                        static_cast<uint32_t>(cw->address()),
                        static_cast<uint32_t>(cs->address()),
                        static_cast<uint32_t>(st->address()),
                        off, wpc, mt
                    });
                    SetRuntimeArgs(prog, wr, c, {static_cast<uint32_t>(st_out->address()), off, wpc, mt});
                    SetRuntimeArgs(prog, cp, c, {wpc, mt});
                    off += wpc;
                }
            }
        }
        distributed::MeshWorkload wl;
        wl.add_program(dev_range, std::move(prog));
        return wl;
    }

    distributed::MeshWorkload wl_ple_commit(
        const std::shared_ptr<distributed::MeshBuffer>& ctrl,
        const std::shared_ptr<distributed::MeshBuffer>& gvn,
        const std::shared_ptr<distributed::MeshBuffer>& cs
    ) {
        Program prog = CreateProgram(*dev);
        auto [nc, all_cores, g1, g2, w1, w2] = split_work_to_cores(grid_size, 256u);
        (void)nc;
        q4_add_cb(prog, all_cores, tt::CBIndex::c_0, sizeof(BhCtrlHeader), sizeof(BhCtrlHeader), tt::DataFormat::UInt32);
        q4_add_cb(prog, all_cores, tt::CBIndex::c_1, Q4_TILE_BF16, Q4_TILE_BF16, tt::DataFormat::Float16_b);
        q4_add_cb(prog, all_cores, tt::CBIndex::c_2, Q4_TILE_BF16, Q4_TILE_BF16, tt::DataFormat::Float16_b);
        q4_add_cb(prog, all_cores, tt::CBIndex::c_3, Q4_TILE_BF16, Q4_TILE_BF16, tt::DataFormat::Float16_b);
        std::vector<uint32_t> rct = {5u, 2u};
        TensorAccessorArgs(*ctrl).append_to(rct);
        TensorAccessorArgs(*gvn).append_to(rct);
        TensorAccessorArgs(*cs).append_to(rct);
        auto rd = CreateKernel(prog, q4_kpath("bh_qwen4/ops/reader_hc.cpp"), all_cores,
            DataMovementConfig{.processor = DataMovementProcessor::RISCV_0, .noc = NOC::NOC_0, .compile_args = rct});
        uint32_t off = 0u;
        for (const auto& [ranges, wpc] : {std::make_pair(g1, w1), std::make_pair(g2, w2)}) {
            if (!wpc) continue;
            for (const auto& r : ranges.ranges()) {
                for (const auto& c : r) {
                    SetRuntimeArgs(prog, rd, c, {
                        static_cast<uint32_t>(ctrl->address()),
                        static_cast<uint32_t>(gvn->address()),
                        static_cast<uint32_t>(cs->address()),
                        off, wpc
                    });
                    off += wpc;
                }
            }
        }
        distributed::MeshWorkload wl;
        wl.add_program(dev_range, std::move(prog));
        return wl;
    }

    distributed::MeshWorkload wl_mm_bank(
        const std::shared_ptr<distributed::MeshBuffer>& a,
        const DenseWeight& w,
        const std::shared_ptr<distributed::MeshBuffer>& c,
        const std::shared_ptr<distributed::MeshBuffer>& res,
        uint32_t kt_override,
        uint32_t b_start_tile,
        uint32_t nt_total_l1
    ) {
        uint32_t kt = (kt_override != 0u) ? kt_override : w.kt;
        uint32_t sub_w = w.sub_w;
        uint32_t has_res = res ? 1u : 0u;
        uint32_t is_l1 = w.rm_tiled ? 1u : 0u;
        uint32_t max_bk = 8u;
        if (is_l1 != 0u) {
            max_bk = (w.is_bfp8 && sub_w >= 8u) ? (has_res ? 2u : 4u) : ((sub_w <= 2u && !has_res) ? 16u : 8u);
        } else {
            max_bk = w.is_bfp8 ? ((sub_w >= 8u) ? (has_res ? 2u : 4u) : 8u) : ((has_res && sub_w >= 8u) ? 4u : ((kt > 128u) ? 8u : 16u));
        }
        uint32_t block_k = std::min<uint32_t>(kt, max_bk);
        tt::DataFormat b_df = w.is_bfp8 ? tt::DataFormat::Bfp8_b : tt::DataFormat::Bfp4_b;

        std::vector<CoreCoord> cores;
        std::vector<uint32_t> cb_banks, cb_sn, cb_nt, cb_boff, cb_noc1;
        if (w.rm_tiled) {
            uint32_t nt_eff = (nt_total_l1 != 0u) ? nt_total_l1 : w.nt;
            uint32_t n_blocks = (nt_eff + sub_w - 1u) / sub_w;
            uint32_t max_l1_cores = std::min<uint32_t>(64u, grid_size.x * grid_size.y);
            uint32_t n_use = std::min<uint32_t>(max_l1_cores, n_blocks);
            uint32_t base_b = n_blocks / n_use;
            uint32_t rem_b = n_blocks % n_use;
            uint32_t cur_n = 0u;
            for (uint32_t i = 0u; i < n_use; ++i) {
                uint32_t nb = base_b + ((i < rem_b) ? 1u : 0u);
                uint32_t span = nb * sub_w;
                uint32_t avail = (nt_eff > cur_n) ? (nt_eff - cur_n) : 0u;
                uint32_t my_nt = std::min(span, avail);
                if (my_nt > 0u) {
                    cores.push_back(CoreCoord{i % grid_size.x, i / grid_size.x});
                    cb_banks.push_back(i % BH_N_BANKS);
                    cb_sn.push_back(cur_n);
                    cb_nt.push_back(my_nt);
                    cb_boff.push_back(0u);
                    cb_noc1.push_back(i & 1u);
                }
                cur_n += span;
            }
        } else if (w.has_mm_cores) {
            for (uint32_t i = 0u; i < BH_MM_SUB_CORES; ++i) {
                const auto& m = w.mm_cores[i];
                if (m.n_tiles == 0u) continue;
                cores.push_back(mm_core_coords[i]);
                cb_banks.push_back(m.bank_id);
                cb_sn.push_back(m.start_n);
                cb_nt.push_back(m.n_tiles);
                cb_boff.push_back(m.b_bank_off);
                cb_noc1.push_back(i & 1u);
            }
        } else {
            for (uint32_t b = 0u; b < BH_N_BANKS; ++b) {
                if (w.b_nt[b] == 0u) continue;
                cores.push_back(bank_core0[b]);
                cb_banks.push_back(b);
                cb_sn.push_back(w.b_start_n[b]);
                cb_nt.push_back(w.b_nt[b]);
                cb_boff.push_back(0u);
                cb_noc1.push_back(0u);
            }
        }

        Program prog = CreateProgram(*dev);
        CoreRangeSet all_cores = q4_crs_from_vec(cores);
        bool cache_a = (kt <= 128u) && (!has_res || kt <= 64u);
        uint32_t cb0_tiles = cache_a ? kt : (2u * block_k);
        uint32_t cb1_bufs = (is_l1 == 0u && !has_res && kt <= 64u) ? 3u : 2u;
        q4_add_cb(prog, all_cores, tt::CBIndex::c_0, cb0_tiles * Q4_TILE_BF16, Q4_TILE_BF16, tt::DataFormat::Float16_b);
        q4_add_cb(prog, all_cores, tt::CBIndex::c_1, cb1_bufs * block_k * sub_w * w.tile_bytes, w.tile_bytes, b_df);
        q4_add_cb(prog, all_cores, tt::CBIndex::c_16, 2u * sub_w * Q4_TILE_BF16, Q4_TILE_BF16, tt::DataFormat::Float16_b);
        if (has_res) {
            q4_add_cb(prog, all_cores, tt::CBIndex::c_2, 2u * sub_w * Q4_TILE_BF16, Q4_TILE_BF16, tt::DataFormat::Float16_b);
            q4_add_cb(prog, all_cores, tt::CBIndex::c_24, 2u * sub_w * Q4_TILE_BF16, Q4_TILE_BF16, tt::DataFormat::Float16_b);
        }

        std::vector<uint32_t> rct = {is_l1, has_res};
        TensorAccessorArgs(*a).append_to(rct);
        if (is_l1) TensorAccessorArgs(*w.buf).append_to(rct);
        if (has_res) TensorAccessorArgs(*res).append_to(rct);
        std::vector<uint32_t> wct = {0u};
        TensorAccessorArgs(*c).append_to(wct);

        std::vector<CoreCoord> c_n0, c_n1;
        for (size_t i = 0u; i < cores.size(); ++i) {
            if (cb_noc1[i]) c_n1.push_back(cores[i]);
            else c_n0.push_back(cores[i]);
        }
        KernelHandle rd0 = 0, wr0 = 0, rd1 = 0, wr1 = 0;
        if (!c_n0.empty()) {
            CoreRangeSet crs0 = q4_crs_from_vec(c_n0);
            rd0 = CreateKernel(prog, q4_kpath("bh_qwen4/mm/reader_mm_bank.cpp"), crs0,
                DataMovementConfig{.processor = DataMovementProcessor::RISCV_0, .noc = NOC::NOC_0, .compile_args = rct});
            wr0 = CreateKernel(prog, q4_kpath("bh_qwen4/mm/writer_mm_bank.cpp"), crs0,
                DataMovementConfig{.processor = DataMovementProcessor::RISCV_1, .noc = NOC::NOC_1, .compile_args = wct});
        }
        if (!c_n1.empty()) {
            CoreRangeSet crs1 = q4_crs_from_vec(c_n1);
            rd1 = CreateKernel(prog, q4_kpath("bh_qwen4/mm/reader_mm_bank.cpp"), crs1,
                DataMovementConfig{.processor = DataMovementProcessor::RISCV_1, .noc = NOC::NOC_1, .compile_args = rct});
            wr1 = CreateKernel(prog, q4_kpath("bh_qwen4/mm/writer_mm_bank.cpp"), crs1,
                DataMovementConfig{.processor = DataMovementProcessor::RISCV_0, .noc = NOC::NOC_0, .compile_args = wct});
        }
        auto cp = CreateKernel(prog, q4_kpath("bh_qwen4/mm/compute_mm_bank.cpp"), all_cores,
            ComputeConfig{.math_fidelity = w.is_bfp8 ? MathFidelity::HiFi2 : MathFidelity::LoFi, .compile_args = {has_res}});

        uint32_t nt_tot = (nt_total_l1 != 0u) ? nt_total_l1 : w.nt;
        for (size_t i = 0u; i < cores.size(); ++i) {
            SetRuntimeArgs(prog, cb_noc1[i] ? rd1 : rd0, cores[i], {
                static_cast<uint32_t>(a->address()),
                static_cast<uint32_t>(w.buf->address()),
                cb_banks[i],
                cb_boff[i],
                kt,
                cb_nt[i],
                sub_w,
                block_k,
                has_res ? static_cast<uint32_t>(res->address()) : 0u,
                cb_sn[i],
                b_start_tile,
                nt_tot
            });
            SetRuntimeArgs(prog, cb_noc1[i] ? wr1 : wr0, cores[i], {
                static_cast<uint32_t>(c->address()),
                cb_sn[i],
                cb_nt[i],
                sub_w,
                static_cast<uint32_t>(i),
                1u,
                0u,
                0u
            });
            SetRuntimeArgs(prog, cp, cores[i], {kt, cb_nt[i], sub_w, block_k});
        }
        distributed::MeshWorkload wl;
        wl.add_program(dev_range, std::move(prog));
        return wl;
    }

    distributed::MeshWorkload wl_mm_bank_hc_act(
        const std::shared_ptr<distributed::MeshBuffer>& a,
        const DenseWeight& w,
        const std::shared_ptr<distributed::MeshBuffer>& act_out,
        const std::shared_ptr<distributed::MeshBuffer>& ig_out
    ) {
        uint32_t kt = w.kt;
        uint32_t sub_w = w.sub_w;
        uint32_t block_k = std::min<uint32_t>(kt, 16u);
        tt::DataFormat b_df = w.is_bfp8 ? tt::DataFormat::Bfp8_b : tt::DataFormat::Bfp4_b;
        std::vector<CoreCoord> cores, c_n0, c_n1;
        std::vector<uint32_t> cb_banks, cb_sn, cb_nt, cb_boff, cb_noc1;
        for (uint32_t b = 0u; b < BH_N_BANKS; ++b) {
            if (w.b_nt[b] == 0u) continue;
            if (w.b_nt[b] == 2u && sub_w == 1u) {
                cores.push_back(bank_core0[b]);
                c_n0.push_back(bank_core0[b]);
                cb_banks.push_back(b);
                cb_sn.push_back(w.b_start_n[b]);
                cb_nt.push_back(1u);
                cb_boff.push_back(0u);
                cb_noc1.push_back(0u);
                cores.push_back(bank_core1[b]);
                c_n1.push_back(bank_core1[b]);
                cb_banks.push_back(b);
                cb_sn.push_back(w.b_start_n[b] + 1u);
                cb_nt.push_back(1u);
                cb_boff.push_back(kt * w.tile_bytes);
                cb_noc1.push_back(1u);
            } else {
                cores.push_back(bank_core0[b]);
                c_n0.push_back(bank_core0[b]);
                cb_banks.push_back(b);
                cb_sn.push_back(w.b_start_n[b]);
                cb_nt.push_back(w.b_nt[b]);
                cb_boff.push_back(0u);
                cb_noc1.push_back(0u);
            }
        }
        Program prog = CreateProgram(*dev);
        CoreRangeSet all_cores = q4_crs_from_vec(cores);
        bool cache_a = (kt <= 64u);
        uint32_t cb0_tiles = cache_a ? kt : (2u * block_k);
        q4_add_cb(prog, all_cores, tt::CBIndex::c_0, cb0_tiles * Q4_TILE_BF16, Q4_TILE_BF16, tt::DataFormat::Float16_b);
        q4_add_cb(prog, all_cores, tt::CBIndex::c_1, 3u * block_k * sub_w * w.tile_bytes, w.tile_bytes, b_df);
        q4_add_cb(prog, all_cores, tt::CBIndex::c_16, 2u * sub_w * Q4_TILE_BF16, Q4_TILE_BF16, tt::DataFormat::Float16_b);
        std::vector<uint32_t> rct = {0u, 0u};
        TensorAccessorArgs(*a).append_to(rct);
        std::vector<uint32_t> wct = {2u};
        TensorAccessorArgs(*act_out).append_to(wct);
        TensorAccessorArgs(*ig_out).append_to(wct);
        KernelHandle rd0 = 0, wr0 = 0, rd1 = 0, wr1 = 0;
        if (!c_n0.empty()) {
            CoreRangeSet crs0 = q4_crs_from_vec(c_n0);
            rd0 = CreateKernel(prog, q4_kpath("bh_qwen4/mm/reader_mm_bank.cpp"), crs0,
                DataMovementConfig{.processor = DataMovementProcessor::RISCV_0, .noc = NOC::NOC_0, .compile_args = rct});
            wr0 = CreateKernel(prog, q4_kpath("bh_qwen4/mm/writer_mm_bank.cpp"), crs0,
                DataMovementConfig{.processor = DataMovementProcessor::RISCV_1, .noc = NOC::NOC_1, .compile_args = wct});
        }
        if (!c_n1.empty()) {
            CoreRangeSet crs1 = q4_crs_from_vec(c_n1);
            rd1 = CreateKernel(prog, q4_kpath("bh_qwen4/mm/reader_mm_bank.cpp"), crs1,
                DataMovementConfig{.processor = DataMovementProcessor::RISCV_1, .noc = NOC::NOC_1, .compile_args = rct});
            wr1 = CreateKernel(prog, q4_kpath("bh_qwen4/mm/writer_mm_bank.cpp"), crs1,
                DataMovementConfig{.processor = DataMovementProcessor::RISCV_0, .noc = NOC::NOC_0, .compile_args = wct});
        }
        auto cp = CreateKernel(prog, q4_kpath("bh_qwen4/mm/compute_mm_bank.cpp"), all_cores,
            ComputeConfig{.math_fidelity = w.is_bfp8 ? MathFidelity::HiFi2 : MathFidelity::LoFi, .compile_args = {2u}});
        for (size_t i = 0u; i < cores.size(); ++i) {
            SetRuntimeArgs(prog, cb_noc1[i] ? rd1 : rd0, cores[i], {
                static_cast<uint32_t>(a->address()),
                static_cast<uint32_t>(w.buf->address()),
                cb_banks[i], cb_boff[i], kt, cb_nt[i], sub_w, block_k, 0u, cb_sn[i], 0u, w.nt
            });
            SetRuntimeArgs(prog, cb_noc1[i] ? wr1 : wr0, cores[i], {
                static_cast<uint32_t>(act_out->address()),
                cb_sn[i], cb_nt[i], sub_w, static_cast<uint32_t>(i), 1u, 0u,
                static_cast<uint32_t>(ig_out->address())
            });
            SetRuntimeArgs(prog, cp, cores[i], {kt, cb_nt[i], sub_w, block_k, cb_sn[i]});
        }
        distributed::MeshWorkload wl;
        wl.add_program(dev_range, std::move(prog));
        return wl;
    }

    distributed::MeshWorkload wl_mm_bank_wba(
        const std::shared_ptr<distributed::MeshBuffer>& a,
        const DenseWeight& w,
        const std::shared_ptr<distributed::MeshBuffer>& b_out,
        const std::shared_ptr<distributed::MeshBuffer>& a_out
    ) {
        uint32_t kt = w.kt;
        uint32_t sub_w = w.sub_w;
        uint32_t block_k = std::min<uint32_t>(kt, 16u);
        tt::DataFormat b_df = w.is_bfp8 ? tt::DataFormat::Bfp8_b : tt::DataFormat::Bfp4_b;
        std::vector<CoreCoord> cores;
        std::vector<uint32_t> cb_banks, cb_sn, cb_nt;
        for (uint32_t b = 0u; b < BH_N_BANKS; ++b) {
            if (w.b_nt[b] == 0u) continue;
            cores.push_back(bank_core0[b]);
            cb_banks.push_back(b);
            cb_sn.push_back(w.b_start_n[b]);
            cb_nt.push_back(w.b_nt[b]);
        }
        Program prog = CreateProgram(*dev);
        CoreRangeSet all_cores = q4_crs_from_vec(cores);
        bool cache_a = (kt <= 64u);
        uint32_t cb0_tiles = cache_a ? kt : (2u * block_k);
        q4_add_cb(prog, all_cores, tt::CBIndex::c_0, cb0_tiles * Q4_TILE_BF16, Q4_TILE_BF16, tt::DataFormat::Float16_b);
        q4_add_cb(prog, all_cores, tt::CBIndex::c_1, 3u * block_k * sub_w * w.tile_bytes, w.tile_bytes, b_df);
        q4_add_cb(prog, all_cores, tt::CBIndex::c_16, 2u * sub_w * Q4_TILE_BF16, Q4_TILE_BF16, tt::DataFormat::Float16_b);
        std::vector<uint32_t> rct = {0u, 0u};
        TensorAccessorArgs(*a).append_to(rct);
        std::vector<uint32_t> wct = {3u};
        TensorAccessorArgs(*b_out).append_to(wct);
        TensorAccessorArgs(*a_out).append_to(wct);
        auto rd = CreateKernel(prog, q4_kpath("bh_qwen4/mm/reader_mm_bank.cpp"), all_cores,
            DataMovementConfig{.processor = DataMovementProcessor::RISCV_0, .noc = NOC::NOC_0, .compile_args = rct});
        auto wr = CreateKernel(prog, q4_kpath("bh_qwen4/mm/writer_mm_bank.cpp"), all_cores,
            DataMovementConfig{.processor = DataMovementProcessor::RISCV_1, .noc = NOC::NOC_1, .compile_args = wct});
        auto cp = CreateKernel(prog, q4_kpath("bh_qwen4/mm/compute_mm_bank.cpp"), all_cores,
            ComputeConfig{.math_fidelity = w.is_bfp8 ? MathFidelity::HiFi2 : MathFidelity::LoFi, .compile_args = {0u}});
        for (size_t i = 0u; i < cores.size(); ++i) {
            SetRuntimeArgs(prog, rd, cores[i], {
                static_cast<uint32_t>(a->address()),
                static_cast<uint32_t>(w.buf->address()),
                cb_banks[i], 0u, kt, cb_nt[i], sub_w, block_k, 0u, cb_sn[i], 0u, w.nt
            });
            SetRuntimeArgs(prog, wr, cores[i], {
                static_cast<uint32_t>(b_out->address()),
                cb_sn[i], cb_nt[i], sub_w, static_cast<uint32_t>(i), 1u, 0u,
                static_cast<uint32_t>(a_out->address())
            });
            SetRuntimeArgs(prog, cp, cores[i], {kt, cb_nt[i], sub_w, block_k});
        }
        distributed::MeshWorkload wl;
        wl.add_program(dev_range, std::move(prog));
        return wl;
    }

    distributed::MeshWorkload wl_sh_gu_bank(
        const std::shared_ptr<distributed::MeshBuffer>& a,
        const LayerWeights& lw,
        const std::shared_ptr<distributed::MeshBuffer>& act_out
    ) {
        uint32_t kt = lw.sh_gu_kt;
        uint32_t block_k = std::min<uint32_t>(kt, 16u);
        std::vector<CoreCoord> cores(bank_core0.begin(), bank_core0.end());
        CoreRangeSet all_cores = q4_crs_from_vec(cores);
        Program prog = CreateProgram(*dev);
        q4_add_cb(prog, all_cores, tt::CBIndex::c_0, kt * Q4_TILE_BF16, Q4_TILE_BF16, tt::DataFormat::Float16_b);
        q4_add_cb(prog, all_cores, tt::CBIndex::c_1, 2u * block_k * 4u * Q4_TILE_BFP4, Q4_TILE_BFP4, tt::DataFormat::Bfp4_b);
        q4_add_cb(prog, all_cores, tt::CBIndex::c_16, 4u * Q4_TILE_BF16, Q4_TILE_BF16, tt::DataFormat::Float16_b);
        q4_add_cb(prog, all_cores, tt::CBIndex::c_24, 2u * Q4_TILE_BF16, Q4_TILE_BF16, tt::DataFormat::Float16_b);
        q4_add_cb(prog, all_cores, tt::CBIndex::c_25, 2u * Q4_TILE_BF16, Q4_TILE_BF16, tt::DataFormat::Float16_b);
        std::vector<uint32_t> rct;
        TensorAccessorArgs(*a).append_to(rct);
        std::vector<uint32_t> wct = {0u};
        TensorAccessorArgs(*act_out).append_to(wct);
        auto rd = CreateKernel(prog, q4_kpath("bh_qwen4/mm/reader_sh_gu.cpp"), all_cores,
            DataMovementConfig{.processor = DataMovementProcessor::RISCV_0, .noc = NOC::NOC_0, .compile_args = rct});
        auto wr = CreateKernel(prog, q4_kpath("bh_qwen4/mm/writer_mm_bank.cpp"), all_cores,
            DataMovementConfig{.processor = DataMovementProcessor::RISCV_1, .noc = NOC::NOC_1, .compile_args = wct});
        auto cp = CreateKernel(prog, q4_kpath("bh_qwen4/mm/compute_sh_gu.cpp"), all_cores,
            ComputeConfig{.math_fidelity = MathFidelity::LoFi});
        for (uint32_t b = 0u; b < BH_N_BANKS; ++b) {
            SetRuntimeArgs(prog, rd, cores[b], {
                static_cast<uint32_t>(a->address()),
                static_cast<uint32_t>(lw.sh_gu_buf->address()),
                b, kt, block_k
            });
            SetRuntimeArgs(prog, wr, cores[b], {
                static_cast<uint32_t>(act_out->address()),
                b * 2u, 2u, 2u, b, 1u, 0u, 0u
            });
            SetRuntimeArgs(prog, cp, cores[b], {kt, block_k});
        }
        distributed::MeshWorkload wl;
        wl.add_program(dev_range, std::move(prog));
        return wl;
    }

    void append_lmhead(
        std::vector<distributed::MeshWorkload>& out,
        const std::shared_ptr<distributed::MeshBuffer>& a,
        uint32_t m_rows,
        bool top1_only = false
    ) {
        uint32_t kt = lm_head.kt;
        uint32_t sub_w = lm_head.sub_w;
        uint32_t block_k = std::min<uint32_t>(kt, lm_head.is_bfp8 ? 4u : 16u);
        tt::DataFormat b_df = lm_head.is_bfp8 ? tt::DataFormat::Bfp8_b : tt::DataFormat::Bfp4_b;
        std::vector<CoreCoord> active_coords;
        std::vector<LmSubCore> active_meta;
        std::vector<uint32_t> active_noc1;
        for (uint32_t i = 0u; i < BH_LMHEAD_CORES; ++i) {
            if (lm_head.lm_cores[i].n_tiles == 0u) continue;
            active_coords.push_back(lm_core_coords[i]);
            active_meta.push_back(lm_head.lm_cores[i]);
            active_noc1.push_back(i & 1u);
        }
        Program p1 = CreateProgram(*dev);
        CoreRangeSet crs = q4_crs_from_vec(active_coords);
        bool cache_a = (kt <= 64u);
        uint32_t cb0_tiles = cache_a ? kt : (2u * block_k);
        uint32_t partial_bytes = static_cast<uint32_t>(sizeof(BhTop16Entry) * 32u * 16u);
        q4_add_cb(p1, crs, tt::CBIndex::c_0, cb0_tiles * Q4_TILE_BF16, Q4_TILE_BF16, tt::DataFormat::Float16_b);
        q4_add_cb(p1, crs, tt::CBIndex::c_1, 2u * block_k * sub_w * lm_head.tile_bytes, lm_head.tile_bytes, b_df);
        q4_add_cb(p1, crs, tt::CBIndex::c_16, 2u * sub_w * Q4_TILE_BF16, Q4_TILE_BF16, tt::DataFormat::Float16_b);
        q4_add_cb(p1, crs, tt::CBIndex::c_17, partial_bytes, partial_bytes, tt::DataFormat::UInt32);
        std::vector<uint32_t> rct = {0u, 0u};
        TensorAccessorArgs(*a).append_to(rct);
        std::vector<uint32_t> wct = {top1_only ? 4u : 1u};
        TensorAccessorArgs(*lm_partial_buf).append_to(wct);
        std::vector<CoreCoord> c_n0, c_n1;
        for (size_t i = 0u; i < active_coords.size(); ++i) {
            if (active_noc1[i]) c_n1.push_back(active_coords[i]);
            else c_n0.push_back(active_coords[i]);
        }
        KernelHandle rd0 = 0, wr0 = 0, rd1 = 0, wr1 = 0;
        if (!c_n0.empty()) {
            CoreRangeSet crs0 = q4_crs_from_vec(c_n0);
            rd0 = CreateKernel(p1, q4_kpath("bh_qwen4/mm/reader_mm_bank.cpp"), crs0,
                DataMovementConfig{.processor = DataMovementProcessor::RISCV_0, .noc = NOC::NOC_0, .compile_args = rct});
            wr0 = CreateKernel(p1, q4_kpath("bh_qwen4/mm/writer_mm_bank.cpp"), crs0,
                DataMovementConfig{.processor = DataMovementProcessor::RISCV_1, .noc = NOC::NOC_1, .compile_args = wct});
        }
        if (!c_n1.empty()) {
            CoreRangeSet crs1 = q4_crs_from_vec(c_n1);
            rd1 = CreateKernel(p1, q4_kpath("bh_qwen4/mm/reader_mm_bank.cpp"), crs1,
                DataMovementConfig{.processor = DataMovementProcessor::RISCV_1, .noc = NOC::NOC_1, .compile_args = rct});
            wr1 = CreateKernel(p1, q4_kpath("bh_qwen4/mm/writer_mm_bank.cpp"), crs1,
                DataMovementConfig{.processor = DataMovementProcessor::RISCV_0, .noc = NOC::NOC_0, .compile_args = wct});
        }
        auto cp = CreateKernel(p1, q4_kpath("bh_qwen4/mm/compute_mm_bank.cpp"), crs,
            ComputeConfig{.math_fidelity = lm_head.is_bfp8 ? MathFidelity::HiFi2 : MathFidelity::LoFi, .compile_args = {0u}});
        for (size_t i = 0u; i < active_coords.size(); ++i) {
            const auto& m = active_meta[i];
            SetRuntimeArgs(p1, active_noc1[i] ? rd1 : rd0, active_coords[i], {
                static_cast<uint32_t>(a->address()),
                static_cast<uint32_t>(lm_head.buf->address()),
                m.bank_id, m.b_bank_off, kt, m.n_tiles, sub_w, block_k, 0u, m.start_n, 0u, lm_head.nt
            });
            SetRuntimeArgs(p1, active_noc1[i] ? wr1 : wr0, active_coords[i], {
                0u, m.start_n, m.n_tiles, sub_w,
                static_cast<uint32_t>(i),
                m_rows,
                static_cast<uint32_t>(vocab_size),
                static_cast<uint32_t>(lm_partial_buf->address())
            });
            SetRuntimeArgs(p1, cp, active_coords[i], {kt, m.n_tiles, sub_w, block_k});
        }
        distributed::MeshWorkload wl1;
        wl1.add_program(dev_range, std::move(p1));
        out.push_back(std::move(wl1));

        Program p2 = CreateProgram(*dev);
        CoreCoord c0{0, 0};
        CoreRangeSet cr0(c0);
        uint32_t out_bytes = static_cast<uint32_t>(sizeof(BhLmHeadOut));
        q4_add_cb(p2, cr0, tt::CBIndex::c_0, 8u * partial_bytes, partial_bytes, tt::DataFormat::UInt32);
        q4_add_cb(p2, cr0, tt::CBIndex::c_1, partial_bytes, partial_bytes, tt::DataFormat::UInt32);
        q4_add_cb(p2, cr0, tt::CBIndex::c_16, out_bytes, out_bytes, tt::DataFormat::UInt32);
        std::vector<uint32_t> mct;
        TensorAccessorArgs(*lm_partial_buf).append_to(mct);
        TensorAccessorArgs(*lm_out_buf).append_to(mct);
        auto mk = CreateKernel(p2, q4_kpath("bh_qwen4/mm/merge_top16.cpp"), cr0,
            DataMovementConfig{.processor = DataMovementProcessor::RISCV_1, .noc = NOC::RISCV_1_default, .compile_args = mct});
        SetRuntimeArgs(p2, mk, c0, {
            static_cast<uint32_t>(lm_partial_buf->address()),
            static_cast<uint32_t>(lm_out_buf->address()),
            static_cast<uint32_t>(active_coords.size()),
            m_rows
        });
        distributed::MeshWorkload wl2;
        wl2.add_program(dev_range, std::move(p2));
        out.push_back(std::move(wl2));
    }

    distributed::MeshWorkload wl_pf_blk(
        const std::shared_ptr<distributed::MeshBuffer>& a,
        const DenseWeight& w,
        const std::shared_ptr<distributed::MeshBuffer>& c,
        uint32_t mt
    ) {
        uint32_t kt = w.kt;
        uint32_t sub_w = w.sub_w;
        uint32_t n_active = 0u;
        uint32_t max_blks = 0u;
        std::vector<uint32_t> active_banks;
        for (uint32_t b = 0u; b < BH_N_BANKS; ++b) {
            if (w.b_nt[b] == 0u) continue;
            active_banks.push_back(b);
            max_blks = std::max(max_blks, w.b_blks[b]);
        }
        n_active = static_cast<uint32_t>(active_banks.size());
        bool transpose_grid = (max_blks > 1u) && (kt <= 64u) && (grid_size.x > grid_size.y && n_active <= grid_size.y);
        uint32_t max_rows_dim = transpose_grid ? grid_size.x : grid_size.y;
        uint32_t n_active_rows = std::min<uint32_t>(max_rows_dim, mt);
        if (n_active_rows == 0u) n_active_rows = 1u;
        uint32_t base_m = mt / n_active_rows;
        uint32_t rem_m = mt % n_active_rows;
        uint32_t max_m_row = base_m + ((rem_m > 0u) ? 1u : 0u);
        uint32_t mh = std::min<uint32_t>(8u / sub_w, max_m_row);
        if (sub_w > 1u && mh > 4u) mh = 4u;
        if (mh == 0u) mh = 1u;
        bool cache_a = (max_blks > 1u) && (kt <= 64u);
        if (cache_a && mh * kt > 160u) {
            uint32_t max_mh = 160u / kt;
            if (max_mh >= 2u) mh = std::min(mh, max_mh);
            else cache_a = false;
        }
        uint32_t block_k = (kt >= 16u && !w.is_bfp8 && mh * sub_w <= 8u && !(cache_a && mh * kt >= 128u)) ? 16u : ((kt >= 8u && mh * sub_w <= 8u) ? 8u : std::min<uint32_t>(kt, 4u));
        if (!cache_a && 2u * mh * block_k > 144u) {
            if (block_k > 8u) block_k = 8u;
            if (2u * mh * block_k > 144u) mh = std::max<uint32_t>(1u, 72u / block_k);
        }
        uint32_t max_m_iters = (max_m_row + mh - 1u) / mh;

        Program prog = CreateProgram(*dev);
        std::vector<CoreCoord> sender_cores;
        std::vector<CoreCoord> recv_cores;
        std::vector<CoreCoord> b_sender_cores;
        std::vector<CoreCoord> b_recv_cores;
        std::vector<CoreCoord> all_vec;
        auto mk_lc = [&](uint32_t x, uint32_t r) -> CoreCoord {
            return transpose_grid ? CoreCoord{r, x} : CoreCoord{x, r};
        };
        for (uint32_t r = 0u; r < n_active_rows; ++r) {
            for (uint32_t x = 0u; x < n_active; ++x) {
                CoreCoord lc = mk_lc(x, r);
                all_vec.push_back(lc);
                if (x == 0u) sender_cores.push_back(lc);
                else recv_cores.push_back(lc);
                if (r == 0u) b_sender_cores.push_back(lc);
                else b_recv_cores.push_back(lc);
            }
        }
        bool use_b_mcast = (n_active_rows > 1u);
        CoreRangeSet all_crs = q4_crs_from_vec(all_vec);
        CoreRangeSet sender_crs = q4_crs_from_vec(sender_cores);
        CoreRangeSet recv_crs = q4_crs_from_vec(recv_cores);

        tt::DataFormat b_df = w.is_bfp8 ? tt::DataFormat::Bfp8_b : tt::DataFormat::Bfp4_b;
        uint32_t cb0_tiles = cache_a ? (mh * kt) : (2u * mh * block_k);
        q4_add_cb(prog, all_crs, tt::CBIndex::c_0, cb0_tiles * Q4_TILE_BF16, Q4_TILE_BF16, tt::DataFormat::Float16_b);
        q4_add_cb(prog, all_crs, tt::CBIndex::c_1, 2u * block_k * sub_w * w.tile_bytes, w.tile_bytes, b_df);
        q4_add_cb(prog, all_crs, tt::CBIndex::c_16, 2u * mh * sub_w * Q4_TILE_BF16, Q4_TILE_BF16, tt::DataFormat::Float16_b);

        uint32_t sender_sem = CreateSemaphore(prog, all_crs, 0u);
        uint32_t recv_sem = CreateSemaphore(prog, all_crs, 0u);
        uint32_t valid_sem = CreateSemaphore(prog, all_crs, 1u);
        uint32_t b_sender_sem = CreateSemaphore(prog, all_crs, 0u);
        uint32_t b_recv_sem = CreateSemaphore(prog, all_crs, 0u);

        uint32_t cache_a_u = cache_a ? 1u : 0u;
        std::vector<uint32_t> act_s = {1u, cache_a_u};
        TensorAccessorArgs(*a).append_to(act_s);
        TensorAccessorArgs(*c).append_to(act_s);
        std::vector<uint32_t> act_r = {0u, cache_a_u};
        TensorAccessorArgs(*a).append_to(act_r);
        TensorAccessorArgs(*c).append_to(act_r);

        auto rd_as = CreateKernel(prog, q4_kpath("bh_qwen4/mm/reader_a_mcast_pf.cpp"), sender_crs,
            DataMovementConfig{.processor = DataMovementProcessor::RISCV_1, .noc = NOC::NOC_1, .compile_args = act_s});
        KernelHandle rd_ar = 0;
        if (!recv_cores.empty()) {
            rd_ar = CreateKernel(prog, q4_kpath("bh_qwen4/mm/reader_a_mcast_pf.cpp"), recv_crs,
                DataMovementConfig{.processor = DataMovementProcessor::RISCV_1, .noc = NOC::NOC_1, .compile_args = act_r});
        }
        KernelHandle rd_bw_s = 0;
        KernelHandle rd_bw_r = 0;
        if (use_b_mcast) {
            std::vector<uint32_t> bct_s = {1u, cache_a_u};
            TensorAccessorArgs(*c).append_to(bct_s);
            std::vector<uint32_t> bct_r = {2u, cache_a_u};
            TensorAccessorArgs(*c).append_to(bct_r);
            rd_bw_s = CreateKernel(prog, q4_kpath("bh_qwen4/mm/reader_b_writer_c_pf.cpp"), q4_crs_from_vec(b_sender_cores),
                DataMovementConfig{.processor = DataMovementProcessor::RISCV_0, .noc = NOC::NOC_0, .compile_args = bct_s});
            rd_bw_r = CreateKernel(prog, q4_kpath("bh_qwen4/mm/reader_b_writer_c_pf.cpp"), q4_crs_from_vec(b_recv_cores),
                DataMovementConfig{.processor = DataMovementProcessor::RISCV_0, .noc = NOC::NOC_0, .compile_args = bct_r});
        } else {
            std::vector<uint32_t> bct = {0u, cache_a_u};
            TensorAccessorArgs(*c).append_to(bct);
            rd_bw_s = CreateKernel(prog, q4_kpath("bh_qwen4/mm/reader_b_writer_c_pf.cpp"), all_crs,
                DataMovementConfig{.processor = DataMovementProcessor::RISCV_0, .noc = NOC::NOC_0, .compile_args = bct});
        }
        auto cp = CreateKernel(prog, q4_kpath("bh_qwen4/mm/compute_pf_blk.cpp"), all_crs,
            ComputeConfig{.math_fidelity = w.is_bfp8 ? MathFidelity::HiFi2 : MathFidelity::LoFi, .compile_args = {cache_a_u}});

        for (uint32_t r = 0u; r < n_active_rows; ++r) {
            uint32_t m0 = r * base_m + std::min(r, rem_m);
            uint32_t m_cnt = base_m + ((r < rem_m) ? 1u : 0u);
            CoreCoord s_phys = dev->worker_core_from_logical_core(mk_lc(0u, r));
            uint32_t mx0 = 0u, my0 = 0u, mx1 = 0u, my1 = 0u;
            uint32_t n_dests = (n_active > 1u) ? (n_active - 1u) : 0u;
            if (n_dests > 0u) {
                CoreCoord p0 = dev->worker_core_from_logical_core(mk_lc(1u, r));
                CoreCoord p1 = dev->worker_core_from_logical_core(mk_lc(n_active - 1u, r));
                mx0 = static_cast<uint32_t>(std::max(p0.x, p1.x));
                mx1 = static_cast<uint32_t>(std::min(p0.x, p1.x));
                my0 = static_cast<uint32_t>(std::max(p0.y, p1.y));
                my1 = static_cast<uint32_t>(std::min(p0.y, p1.y));
            }
            for (uint32_t x = 0u; x < n_active; ++x) {
                CoreCoord lc = mk_lc(x, r);
                uint32_t b = active_banks[x];
                std::vector<uint32_t> a_rt = {
                    static_cast<uint32_t>(a->address()),
                    m0, m_cnt, max_blks, kt, mh, block_k,
                    mx0, my0, mx1, my1, n_dests,
                    static_cast<uint32_t>(s_phys.x),
                    static_cast<uint32_t>(s_phys.y),
                    sender_sem, recv_sem, kt, valid_sem,
                    static_cast<uint32_t>(c->address()),
                    w.b_start_n[b], w.b_nt[b], sub_w, w.nt
                };
                if (x == 0u) SetRuntimeArgs(prog, rd_as, lc, a_rt);
                else SetRuntimeArgs(prog, rd_ar, lc, a_rt);

                CoreCoord bs_phys = dev->worker_core_from_logical_core(mk_lc(x, 0u));
                uint32_t bmx0 = 0u, bmy0 = 0u, bmx1 = 0u, bmy1 = 0u;
                uint32_t b_ndests = use_b_mcast ? (n_active_rows - 1u) : 0u;
                if (b_ndests > 0u) {
                    CoreCoord bp0 = dev->worker_core_from_logical_core(mk_lc(x, 1u));
                    CoreCoord bp1 = dev->worker_core_from_logical_core(mk_lc(x, n_active_rows - 1u));
                    bmx0 = static_cast<uint32_t>(std::min(bp0.x, bp1.x));
                    bmy0 = static_cast<uint32_t>(std::min(bp0.y, bp1.y));
                    bmx1 = static_cast<uint32_t>(std::max(bp0.x, bp1.x));
                    bmy1 = static_cast<uint32_t>(std::max(bp0.y, bp1.y));
                }
                std::vector<uint32_t> b_rt = {
                    static_cast<uint32_t>(w.buf->address()),
                    static_cast<uint32_t>(c->address()),
                    b, 0u, m0, m_cnt, w.b_start_n[b], w.b_nt[b], max_blks, kt, mh, sub_w, block_k, w.nt,
                    bmx0, bmy0, bmx1, bmy1, b_ndests,
                    static_cast<uint32_t>(bs_phys.x),
                    static_cast<uint32_t>(bs_phys.y),
                    b_sender_sem, b_recv_sem, valid_sem, max_m_iters
                };
                if (use_b_mcast && r > 0u) SetRuntimeArgs(prog, rd_bw_r, lc, b_rt);
                else SetRuntimeArgs(prog, rd_bw_s, lc, b_rt);
                SetRuntimeArgs(prog, cp, lc, {m_cnt, w.b_nt[b], max_blks, kt, mh, sub_w, block_k});
            }
        }
        distributed::MeshWorkload wl;
        wl.add_program(dev_range, std::move(prog));
        return wl;
    }

    distributed::MeshWorkload wl_dense(
        const std::shared_ptr<distributed::MeshBuffer>& a,
        const DenseWeight& w,
        const std::shared_ptr<distributed::MeshBuffer>& c,
        uint32_t mt
    ) {
        if (mt <= 1u || w.rm_tiled) return wl_mm_bank(a, w, c, nullptr, 0u, 0u, 0u);
        return wl_pf_blk(a, w, c, mt);
    }

    distributed::MeshWorkload wl_router_bucket(uint32_t has_shared, uint32_t m_override, uint32_t router_nt) {
        Program prog = CreateProgram(*dev);
        CoreCoord c0{0, 0};
        CoreRangeSet cr0(c0);
        q4_add_cb(prog, cr0, tt::CBIndex::c_0, 64u, 64u, tt::DataFormat::UInt32);
        q4_add_cb(prog, cr0, tt::CBIndex::c_1, 8u * Q4_TILE_BF16, Q4_TILE_BF16, tt::DataFormat::Float16_b);
        q4_add_cb(prog, cr0, tt::CBIndex::c_2, 2048u, 2048u, tt::DataFormat::UInt32);
        q4_add_cb(prog, cr0, tt::CBIndex::c_16, sizeof(BhRouteMeta), sizeof(BhRouteMeta), tt::DataFormat::UInt32);
        std::vector<uint32_t> ct = {0u};
        TensorAccessorArgs(*ctrl_buf).append_to(ct);
        TensorAccessorArgs(*router_logits_buf).append_to(ct);
        TensorAccessorArgs(*route_meta_buf).append_to(ct);
        auto k = CreateKernel(prog, q4_kpath("bh_qwen4/mm/router_bucket.cpp"), cr0,
            DataMovementConfig{.processor = DataMovementProcessor::RISCV_0, .noc = NOC::NOC_0, .compile_args = ct});
        SetRuntimeArgs(prog, k, c0, {
            static_cast<uint32_t>(ctrl_buf->address()),
            static_cast<uint32_t>(router_logits_buf->address()),
            static_cast<uint32_t>(route_meta_buf->address()),
            has_shared, m_override, router_nt
        });
        distributed::MeshWorkload wl;
        wl.add_program(dev_range, std::move(prog));
        return wl;
    }

    distributed::MeshWorkload wl_router_top8(uint32_t mt, uint32_t m_override, uint32_t router_nt) {
        Program prog = CreateProgram(*dev);
        auto [nc, crs, g1, g2, w1, w2] = split_work_to_cores(grid_size, mt);
        (void)nc;
        q4_add_cb(prog, crs, tt::CBIndex::c_0, 64u, 64u, tt::DataFormat::UInt32);
        q4_add_cb(prog, crs, tt::CBIndex::c_1, 8u * Q4_TILE_BF16, Q4_TILE_BF16, tt::DataFormat::Float16_b);
        q4_add_cb(prog, crs, tt::CBIndex::c_2, 64u, 64u, tt::DataFormat::UInt32);
        q4_add_cb(prog, crs, tt::CBIndex::c_3, 64u, 64u, tt::DataFormat::UInt32);
        q4_add_cb(prog, crs, tt::CBIndex::c_16, BH_ROUTER_TOP8_PAGE, BH_ROUTER_TOP8_PAGE, tt::DataFormat::UInt32);
        std::vector<uint32_t> ct = {1u};
        TensorAccessorArgs(*ctrl_buf).append_to(ct);
        TensorAccessorArgs(*router_logits_buf).append_to(ct);
        TensorAccessorArgs(*router_top8_buf).append_to(ct);
        auto k = CreateKernel(prog, q4_kpath("bh_qwen4/mm/router_bucket.cpp"), crs,
            DataMovementConfig{.processor = DataMovementProcessor::RISCV_0, .noc = NOC::NOC_0, .compile_args = ct});
        auto kh = CreateKernel(prog, q4_kpath("bh_qwen4/mm/router_bucket.cpp"), crs,
            DataMovementConfig{.processor = DataMovementProcessor::RISCV_1, .noc = NOC::NOC_1, .compile_args = {3u}});
        uint32_t off = 0u;
        for (const auto& [ranges, wpc] : {std::make_pair(g1, w1), std::make_pair(g2, w2)}) {
            if (!wpc) continue;
            for (const auto& r : ranges.ranges()) {
                for (const auto& c : r) {
                    SetRuntimeArgs(prog, k, c, {
                        static_cast<uint32_t>(ctrl_buf->address()),
                        static_cast<uint32_t>(router_logits_buf->address()),
                        static_cast<uint32_t>(router_top8_buf->address()),
                        off, wpc, m_override, router_nt
                    });
                    SetRuntimeArgs(prog, kh, c, {wpc});
                    off += wpc;
                }
            }
        }
        distributed::MeshWorkload wl;
        wl.add_program(dev_range, std::move(prog));
        return wl;
    }

    distributed::MeshWorkload wl_router_pack(uint32_t mt, uint32_t has_shared, uint32_t m_override) {
        Program prog = CreateProgram(*dev);
        uint32_t n_workers = (grid_size.x >= 8u) ? 8u : 1u;
        std::vector<CoreCoord> cores;
        cores.reserve(n_workers);
        for (uint32_t w = 0u; w < n_workers; ++w) {
            cores.push_back(CoreCoord{w, 0u});
        }
        CoreRangeSet crs = q4_crs_from_vec(cores);
        q4_add_cb(prog, crs, tt::CBIndex::c_0, 64u, 64u, tt::DataFormat::UInt32);
        q4_add_cb(prog, crs, tt::CBIndex::c_1, mt * BH_ROUTER_TOP8_PAGE, BH_ROUTER_TOP8_PAGE, tt::DataFormat::UInt32);
        q4_add_cb(prog, crs, tt::CBIndex::c_2, 2048u, 2048u, tt::DataFormat::UInt32);
        q4_add_cb(prog, crs, tt::CBIndex::c_3, 256u, 256u, tt::DataFormat::UInt32);
        q4_add_cb(prog, crs, tt::CBIndex::c_16, sizeof(BhRouteMeta), sizeof(BhRouteMeta), tt::DataFormat::UInt32);
        uint32_t sem_in = CreateSemaphore(prog, crs, 0u);
        uint32_t sem_out = CreateSemaphore(prog, crs, 0u);
        uint32_t sem_valid = CreateSemaphore(prog, crs, 1u);
        std::vector<uint32_t> ct = {2u};
        TensorAccessorArgs(*ctrl_buf).append_to(ct);
        TensorAccessorArgs(*router_top8_buf).append_to(ct);
        TensorAccessorArgs(*route_meta_buf).append_to(ct);
        auto k = CreateKernel(prog, q4_kpath("bh_qwen4/mm/router_bucket.cpp"), crs,
            DataMovementConfig{.processor = DataMovementProcessor::RISCV_0, .noc = NOC::NOC_0, .compile_args = ct});
        CoreCoord c0_phys = dev->worker_core_from_logical_core({0u, 0u});
        uint32_t mx0 = 0u, my0 = 0u, mx1 = 0u, my1 = 0u;
        if (n_workers > 1u) {
            CoreCoord p0 = dev->worker_core_from_logical_core({1u, 0u});
            CoreCoord p1 = dev->worker_core_from_logical_core({n_workers - 1u, 0u});
            mx0 = static_cast<uint32_t>(std::min(p0.x, p1.x));
            my0 = static_cast<uint32_t>(std::min(p0.y, p1.y));
            mx1 = static_cast<uint32_t>(std::max(p0.x, p1.x));
            my1 = static_cast<uint32_t>(std::max(p0.y, p1.y));
        }
        for (uint32_t w = 0u; w < n_workers; ++w) {
            SetRuntimeArgs(prog, k, cores[w], {
                static_cast<uint32_t>(ctrl_buf->address()),
                static_cast<uint32_t>(router_top8_buf->address()),
                static_cast<uint32_t>(route_meta_buf->address()),
                has_shared, m_override, w, n_workers,
                mx0, my0, mx1, my1,
                static_cast<uint32_t>(c0_phys.x),
                static_cast<uint32_t>(c0_phys.y),
                sem_in, sem_out, sem_valid
            });
        }
        distributed::MeshWorkload wl;
        wl.add_program(dev_range, std::move(prog));
        return wl;
    }

    distributed::MeshWorkload wl_moe_gather_x(
        const std::shared_ptr<distributed::MeshBuffer>& x,
        uint32_t mt
    ) {
        uint32_t kt = embd_tiles();
        bool use_128 = (kt == 64u && grid_size.x >= 13u && grid_size.y >= 10u);
        bool use_96 = (!use_128 && kt == 64u && grid_size.x >= 10u && grid_size.y >= 10u);
        uint32_t rect_w = use_128 ? 13u : (use_96 ? 10u : 8u);
        uint32_t rect_h = (use_128 || use_96) ? 10u : 8u;
        uint32_t n_sub_b = use_128 ? 2u : (use_96 ? 3u : 1u);
        std::vector<CoreCoord> all_vec;
        std::vector<CoreCoord> recv_vec;
        all_vec.reserve(rect_w * rect_h);
        for (uint32_t y = 0u; y < rect_h; ++y) {
            for (uint32_t x_c = 0u; x_c < rect_w; ++x_c) {
                CoreCoord c{x_c, y};
                all_vec.push_back(c);
                if (!(x_c == 0u && y == 0u)) recv_vec.push_back(c);
            }
        }
        CoreRangeSet all_cores = q4_crs_from_vec(all_vec);
        CoreRangeSet sender_crs(CoreCoord{0u, 0u});
        CoreRangeSet recv_crs = q4_crs_from_vec(recv_vec);
        Program prog = CreateProgram(*dev);
        q4_add_cb(prog, all_cores, tt::CBIndex::c_0, sizeof(BhRouteMeta), sizeof(BhRouteMeta), tt::DataFormat::UInt32);
        q4_add_cb(prog, all_cores, tt::CBIndex::c_1, mt * Q4_TILE_BF16, Q4_TILE_BF16, tt::DataFormat::Float16_b);
        q4_add_cb(prog, all_cores, tt::CBIndex::c_2, 16u * Q4_TILE_BF16, Q4_TILE_BF16, tt::DataFormat::Float16_b);
        q4_add_cb(prog, all_cores, tt::CBIndex::c_3, 64u, 64u, tt::DataFormat::UInt32);
        q4_add_cb(prog, all_cores, tt::CBIndex::c_4, 16u * Q4_TILE_BF16, Q4_TILE_BF16, tt::DataFormat::Float16_b);
        q4_add_cb(prog, all_cores, tt::CBIndex::c_5, 64u, 64u, tt::DataFormat::UInt32);
        uint32_t sender_sem = CreateSemaphore(prog, all_cores, 0u);
        uint32_t recv_sem = CreateSemaphore(prog, all_cores, 0u);
        uint32_t valid_sem = CreateSemaphore(prog, all_cores, 1u);
        std::vector<uint32_t> ct_s = {1u};
        TensorAccessorArgs(*route_meta_buf).append_to(ct_s);
        TensorAccessorArgs(*x).append_to(ct_s);
        TensorAccessorArgs(*moe_x_buf).append_to(ct_s);
        std::vector<uint32_t> ct_r = {2u};
        TensorAccessorArgs(*route_meta_buf).append_to(ct_r);
        TensorAccessorArgs(*x).append_to(ct_r);
        TensorAccessorArgs(*moe_x_buf).append_to(ct_r);
        std::vector<uint32_t> ct_h = {3u};
        TensorAccessorArgs(*moe_x_buf).append_to(ct_h);
        auto ks = CreateKernel(prog, q4_kpath("bh_qwen4/mm/moe_gather_x.cpp"), sender_crs,
            DataMovementConfig{.processor = DataMovementProcessor::RISCV_0, .noc = NOC::NOC_0, .compile_args = ct_s});
        auto kr = CreateKernel(prog, q4_kpath("bh_qwen4/mm/moe_gather_x.cpp"), recv_crs,
            DataMovementConfig{.processor = DataMovementProcessor::RISCV_0, .noc = NOC::NOC_0, .compile_args = ct_r});
        auto kh = CreateKernel(prog, q4_kpath("bh_qwen4/mm/moe_gather_x.cpp"), all_cores,
            DataMovementConfig{.processor = DataMovementProcessor::RISCV_1, .noc = NOC::NOC_1, .compile_args = ct_h});
        CoreCoord s_phys = dev->worker_core_from_logical_core({0u, 0u});
        CoreCoord pa0 = dev->worker_core_from_logical_core({1u, 0u});
        CoreCoord pa1 = dev->worker_core_from_logical_core({rect_w - 1u, 0u});
        CoreCoord pb0 = dev->worker_core_from_logical_core({0u, 1u});
        CoreCoord pb1 = dev->worker_core_from_logical_core({rect_w - 1u, rect_h - 1u});
        uint32_t ax0 = static_cast<uint32_t>(std::min(pa0.x, pa1.x));
        uint32_t ay0 = static_cast<uint32_t>(std::min(pa0.y, pa1.y));
        uint32_t ax1 = static_cast<uint32_t>(std::max(pa0.x, pa1.x));
        uint32_t ay1 = static_cast<uint32_t>(std::max(pa0.y, pa1.y));
        uint32_t n_dests_a = rect_w - 1u;
        uint32_t bx0 = static_cast<uint32_t>(std::min(pb0.x, pb1.x));
        uint32_t by0 = static_cast<uint32_t>(std::min(pb0.y, pb1.y));
        uint32_t bx1 = static_cast<uint32_t>(std::max(pb0.x, pb1.x));
        uint32_t by1 = static_cast<uint32_t>(std::max(pb0.y, pb1.y));
        uint32_t n_dests_b = rect_w * (rect_h - 1u);
        for (uint32_t idx = 0u; idx < all_vec.size(); ++idx) {
            uint32_t start_k = use_128 ? ((idx < 128u) ? (idx >> 1) : 0u) : (use_96 ? ((idx < 96u) ? ((idx / 3u) * 2u) : 0u) : idx);
            uint32_t num_k = use_128 ? ((idx < 128u) ? 1u : 0u) : (use_96 ? ((idx < 96u) ? 2u : 0u) : ((idx < kt) ? 1u : 0u));
            uint32_t sub_b = use_128 ? (idx & 1u) : (use_96 ? (idx % 3u) : 0u);
            std::vector<uint32_t> rt = {
                static_cast<uint32_t>(route_meta_buf->address()),
                static_cast<uint32_t>(x->address()),
                static_cast<uint32_t>(moe_x_buf->address()),
                start_k, num_k, kt, mt, sub_b, n_sub_b,
                ax0, ay0, ax1, ay1, n_dests_a,
                bx0, by0, bx1, by1, n_dests_b,
                static_cast<uint32_t>(s_phys.x),
                static_cast<uint32_t>(s_phys.y),
                sender_sem, recv_sem, valid_sem
            };
            if (idx == 0u) SetRuntimeArgs(prog, ks, all_vec[idx], rt);
            else SetRuntimeArgs(prog, kr, all_vec[idx], rt);
            SetRuntimeArgs(prog, kh, all_vec[idx], {
                static_cast<uint32_t>(moe_x_buf->address()),
                start_k, num_k, kt, mt, sub_b, n_sub_b
            });
        }
        distributed::MeshWorkload wl;
        wl.add_program(dev_range, std::move(prog));
        return wl;
    }

    distributed::MeshWorkload wl_moe_gu_bank(
        const std::shared_ptr<distributed::MeshBuffer>& x,
        const LayerWeights& lw,
        uint32_t single_tok
    ) {
        uint32_t kt = embd_tiles();
        if (single_tok != 0u) {
            uint32_t block_k = std::min<uint32_t>(kt, 32u);
            uint32_t cb0_tiles = kt;
            uint32_t cb1_tiles = 2u * block_k * 4u;
            uint32_t n_sub = 2u;
            std::vector<CoreCoord> cores;
            std::vector<CoreCoord> c_n0, c_n1;
            cores.reserve(BH_N_BANKS * n_sub);
            for (uint32_t b = 0u; b < BH_N_BANKS; ++b) {
                CoreCoord c0 = bank_core0[b];
                CoreCoord c1 = bank_core1[b];
                cores.push_back(c0);
                cores.push_back(c1);
                c_n0.push_back(c0);
                c_n1.push_back(c1);
            }
            CoreRangeSet crs = q4_crs_from_vec(cores);
            CoreRangeSet crs0 = q4_crs_from_vec(c_n0);
            CoreRangeSet crs1 = q4_crs_from_vec(c_n1);
            Program prog = CreateProgram(*dev);
            q4_add_cb(prog, crs, tt::CBIndex::c_0, cb0_tiles * Q4_TILE_BF16, Q4_TILE_BF16, tt::DataFormat::Float16_b);
            q4_add_cb(prog, crs, tt::CBIndex::c_1, cb1_tiles * Q4_TILE_BFP4, Q4_TILE_BFP4, tt::DataFormat::Bfp4_b);
            q4_add_cb(prog, crs, tt::CBIndex::c_2, BH_ROUTE_GRP_BYTES, BH_ROUTE_GRP_BYTES, tt::DataFormat::UInt32);
            q4_add_cb(prog, crs, tt::CBIndex::c_16, 4u * Q4_TILE_BF16, Q4_TILE_BF16, tt::DataFormat::Float16_b);
            uint32_t x_sender_sem = CreateSemaphore(prog, crs, 0u);
            uint32_t x_recv_sem = CreateSemaphore(prog, crs, 0u);
            uint32_t x_valid_sem = CreateSemaphore(prog, crs, 1u);
            std::vector<uint32_t> rct = {0u};
            TensorAccessorArgs(*route_meta_buf).append_to(rct);
            TensorAccessorArgs(*x).append_to(rct);
            std::vector<uint32_t> wct;
            TensorAccessorArgs(*route_meta_buf).append_to(wct);
            TensorAccessorArgs(*moe_act_buf).append_to(wct);
            auto rd0 = CreateKernel(prog, q4_kpath("bh_qwen4/mm/reader_moe_gu_bank.cpp"), crs0,
                DataMovementConfig{.processor = DataMovementProcessor::RISCV_0, .noc = NOC::NOC_0, .compile_args = rct});
            auto wr0 = CreateKernel(prog, q4_kpath("bh_qwen4/mm/writer_moe_gu_bank.cpp"), crs0,
                DataMovementConfig{.processor = DataMovementProcessor::RISCV_1, .noc = NOC::NOC_1, .compile_args = wct});
            auto rd1 = CreateKernel(prog, q4_kpath("bh_qwen4/mm/reader_moe_gu_bank.cpp"), crs1,
                DataMovementConfig{.processor = DataMovementProcessor::RISCV_1, .noc = NOC::NOC_1, .compile_args = rct});
            auto wr1 = CreateKernel(prog, q4_kpath("bh_qwen4/mm/writer_moe_gu_bank.cpp"), crs1,
                DataMovementConfig{.processor = DataMovementProcessor::RISCV_0, .noc = NOC::NOC_0, .compile_args = wct});
            auto cp = CreateKernel(prog, q4_kpath("bh_qwen4/mm/compute_moe_gu_bank.cpp"), crs,
                ComputeConfig{.math_fidelity = MathFidelity::LoFi});
            uint32_t sync_addr = static_cast<uint32_t>(sync_l1_buf->address());
            for (uint32_t b = 0u; b < BH_N_BANKS; ++b) {
                for (uint32_t sub = 0u; sub < n_sub; ++sub) {
                    CoreCoord c = (sub == 0u) ? bank_core0[b] : bank_core1[b];
                    SetRuntimeArgs(prog, (sub == 0u) ? rd0 : rd1, c, {
                        static_cast<uint32_t>(route_meta_buf->address()),
                        static_cast<uint32_t>(x->address()),
                        static_cast<uint32_t>(lw.w_gu_buf->address()),
                        b, lw.exp_gu_stride, kt, block_k, sub, n_sub, sync_addr, 1u,
                        0u, 0u, 0u, 0u, 0u, 0u, 0u, x_sender_sem, x_recv_sem, x_valid_sem
                    });
                    SetRuntimeArgs(prog, (sub == 0u) ? wr0 : wr1, c, {
                        static_cast<uint32_t>(route_meta_buf->address()),
                        static_cast<uint32_t>(moe_act_buf->address()),
                        b, sub, n_sub
                    });
                    SetRuntimeArgs(prog, cp, c, {kt, block_k, sync_addr, 1u});
                }
            }
            distributed::MeshWorkload wl;
            wl.add_program(dev_range, std::move(prog));
            return wl;
        }
        uint32_t block_k = std::min<uint32_t>(kt, 32u);
        uint32_t cb0_tiles = 2u * block_k;
        uint32_t cb1_tiles = kt * 4u;
        uint32_t n_sub = std::min<uint32_t>(14u, grid_size.x);
        std::vector<CoreCoord> cores;
        std::vector<CoreCoord> s_n0, r_n0, s_n1, r_n1, c_n0, c_n1;
        cores.reserve(BH_N_BANKS * n_sub);
        for (uint32_t b = 0u; b < BH_N_BANKS; ++b) {
            for (uint32_t sub = 0u; sub < n_sub; ++sub) {
                CoreCoord c{sub, b};
                cores.push_back(c);
                bool u1 = (sub & 1u) != 0u;
                if (u1) {
                    c_n1.push_back(c);
                    if (b == 0u) s_n1.push_back(c); else r_n1.push_back(c);
                } else {
                    c_n0.push_back(c);
                    if (b == 0u) s_n0.push_back(c); else r_n0.push_back(c);
                }
            }
        }
        CoreRangeSet crs = q4_crs_from_vec(cores);
        Program prog = CreateProgram(*dev);
        q4_add_cb(prog, crs, tt::CBIndex::c_0, cb0_tiles * Q4_TILE_BF16, Q4_TILE_BF16, tt::DataFormat::Float16_b);
        q4_add_cb(prog, crs, tt::CBIndex::c_1, cb1_tiles * Q4_TILE_BFP4, Q4_TILE_BFP4, tt::DataFormat::Bfp4_b);
        q4_add_cb(prog, crs, tt::CBIndex::c_2, BH_ROUTE_GRP_BYTES, BH_ROUTE_GRP_BYTES, tt::DataFormat::UInt32);
        q4_add_cb(prog, crs, tt::CBIndex::c_16, 4u * Q4_TILE_BF16, Q4_TILE_BF16, tt::DataFormat::Float16_b);
        uint32_t x_sender_sem = CreateSemaphore(prog, crs, 0u);
        uint32_t x_recv_sem = CreateSemaphore(prog, crs, 0u);
        uint32_t x_valid_sem = CreateSemaphore(prog, crs, 1u);
        std::vector<uint32_t> wct;
        TensorAccessorArgs(*route_meta_buf).append_to(wct);
        TensorAccessorArgs(*moe_act_buf).append_to(wct);
        std::vector<uint32_t> rct_s = {1u};
        TensorAccessorArgs(*route_meta_buf).append_to(rct_s);
        TensorAccessorArgs(*x).append_to(rct_s);
        std::vector<uint32_t> rct_r = {2u};
        TensorAccessorArgs(*route_meta_buf).append_to(rct_r);
        TensorAccessorArgs(*x).append_to(rct_r);
        KernelHandle rd_s0 = 0, rd_r0 = 0, wr0 = 0, rd_s1 = 0, rd_r1 = 0, wr1 = 0;
        if (!c_n0.empty()) {
            rd_s0 = CreateKernel(prog, q4_kpath("bh_qwen4/mm/reader_moe_gu_bank.cpp"), q4_crs_from_vec(s_n0),
                DataMovementConfig{.processor = DataMovementProcessor::RISCV_0, .noc = NOC::NOC_0, .compile_args = rct_s});
            rd_r0 = CreateKernel(prog, q4_kpath("bh_qwen4/mm/reader_moe_gu_bank.cpp"), q4_crs_from_vec(r_n0),
                DataMovementConfig{.processor = DataMovementProcessor::RISCV_0, .noc = NOC::NOC_0, .compile_args = rct_r});
            wr0 = CreateKernel(prog, q4_kpath("bh_qwen4/mm/writer_moe_gu_bank.cpp"), q4_crs_from_vec(c_n0),
                DataMovementConfig{.processor = DataMovementProcessor::RISCV_1, .noc = NOC::NOC_1, .compile_args = wct});
        }
        if (!c_n1.empty()) {
            rd_s1 = CreateKernel(prog, q4_kpath("bh_qwen4/mm/reader_moe_gu_bank.cpp"), q4_crs_from_vec(s_n1),
                DataMovementConfig{.processor = DataMovementProcessor::RISCV_1, .noc = NOC::NOC_1, .compile_args = rct_s});
            rd_r1 = CreateKernel(prog, q4_kpath("bh_qwen4/mm/reader_moe_gu_bank.cpp"), q4_crs_from_vec(r_n1),
                DataMovementConfig{.processor = DataMovementProcessor::RISCV_1, .noc = NOC::NOC_1, .compile_args = rct_r});
            wr1 = CreateKernel(prog, q4_kpath("bh_qwen4/mm/writer_moe_gu_bank.cpp"), q4_crs_from_vec(c_n1),
                DataMovementConfig{.processor = DataMovementProcessor::RISCV_0, .noc = NOC::NOC_0, .compile_args = wct});
        }
        auto cp = CreateKernel(prog, q4_kpath("bh_qwen4/mm/compute_moe_gu_bank.cpp"), crs,
            ComputeConfig{.math_fidelity = MathFidelity::LoFi});
        uint32_t sync_addr = static_cast<uint32_t>(sync_l1_buf->address());
        for (uint32_t b = 0u; b < BH_N_BANKS; ++b) {
            for (uint32_t sub = 0u; sub < n_sub; ++sub) {
                CoreCoord c{sub, b};
                bool u1 = (sub & 1u) != 0u;
                CoreCoord s_phys = dev->worker_core_from_logical_core({sub, 0u});
                uint32_t n_dests = BH_N_BANKS - 1u;
                CoreCoord p0 = dev->worker_core_from_logical_core({sub, 1u});
                CoreCoord p1 = dev->worker_core_from_logical_core({sub, BH_N_BANKS - 1u});
                uint32_t mx0 = static_cast<uint32_t>(u1 ? std::max(p0.x, p1.x) : std::min(p0.x, p1.x));
                uint32_t my0 = static_cast<uint32_t>(u1 ? std::max(p0.y, p1.y) : std::min(p0.y, p1.y));
                uint32_t mx1 = static_cast<uint32_t>(u1 ? std::min(p0.x, p1.x) : std::max(p0.x, p1.x));
                uint32_t my1 = static_cast<uint32_t>(u1 ? std::min(p0.y, p1.y) : std::max(p0.y, p1.y));
                std::vector<uint32_t> r_rt = {
                    static_cast<uint32_t>(route_meta_buf->address()),
                    static_cast<uint32_t>(x->address()),
                    static_cast<uint32_t>(lw.w_gu_buf->address()),
                    b, lw.exp_gu_stride, kt, block_k, sub, n_sub, sync_addr, 0u,
                    mx0, my0, mx1, my1, n_dests,
                    static_cast<uint32_t>(s_phys.x),
                    static_cast<uint32_t>(s_phys.y),
                    x_sender_sem, x_recv_sem, x_valid_sem
                };
                KernelHandle rkh = u1 ? ((b == 0u) ? rd_s1 : rd_r1) : ((b == 0u) ? rd_s0 : rd_r0);
                SetRuntimeArgs(prog, rkh, c, r_rt);
                SetRuntimeArgs(prog, u1 ? wr1 : wr0, c, {
                    static_cast<uint32_t>(route_meta_buf->address()),
                    static_cast<uint32_t>(moe_act_buf->address()),
                    b, sub, n_sub
                });
                SetRuntimeArgs(prog, cp, c, {kt, block_k, sync_addr, 0u});
            }
        }
        distributed::MeshWorkload wl;
        wl.add_program(dev_range, std::move(prog));
        return wl;
    }

    distributed::MeshWorkload wl_moe_dn_bank(const LayerWeights& lw, uint32_t single_tok) {
        uint32_t kt = n_ff_exp_tiles();
        uint32_t block_k = std::min<uint32_t>(kt, 8u);
        if (single_tok != 0u) {
            uint32_t n_sub = 2u;
            std::vector<CoreCoord> cores, c_n0, c_n1;
            cores.reserve(BH_N_BANKS * n_sub);
            for (uint32_t b = 0u; b < BH_N_BANKS; ++b) {
                CoreCoord c0 = bank_core0[b];
                CoreCoord c1 = bank_core1[b];
                cores.push_back(c0);
                cores.push_back(c1);
                c_n0.push_back(c0);
                c_n1.push_back(c1);
            }
            CoreRangeSet crs = q4_crs_from_vec(cores);
            CoreRangeSet crs0 = q4_crs_from_vec(c_n0);
            CoreRangeSet crs1 = q4_crs_from_vec(c_n1);
            Program prog = CreateProgram(*dev);
            q4_add_cb(prog, crs, tt::CBIndex::c_0, 2u * kt * Q4_TILE_BF16, Q4_TILE_BF16, tt::DataFormat::Float16_b);
            q4_add_cb(prog, crs, tt::CBIndex::c_1, 2u * kt * 8u * Q4_TILE_BFP4, Q4_TILE_BFP4, tt::DataFormat::Bfp4_b);
            q4_add_cb(prog, crs, tt::CBIndex::c_2, static_cast<uint32_t>(sizeof(BhRouteMeta)), static_cast<uint32_t>(sizeof(BhRouteMeta)), tt::DataFormat::UInt32);
            q4_add_cb(prog, crs, tt::CBIndex::c_3, 2u * Q4_TILE_BF16, Q4_TILE_BF16, tt::DataFormat::Float16_b);
            q4_add_cb(prog, crs, tt::CBIndex::c_24, 8u * Q4_TILE_BF16, Q4_TILE_BF16, tt::DataFormat::Float16_b);
            q4_add_cb(prog, crs, tt::CBIndex::c_16, 8u * Q4_TILE_BF16, Q4_TILE_BF16, tt::DataFormat::Float16_b);
            uint32_t sender_sem = CreateSemaphore(prog, crs, 0u);
            uint32_t recv_sem = CreateSemaphore(prog, crs, 0u);
            uint32_t valid_sem = CreateSemaphore(prog, crs, 1u);
            std::vector<uint32_t> rct = {1u, 0u};
            TensorAccessorArgs(*route_meta_buf).append_to(rct);
            TensorAccessorArgs(*moe_act_buf).append_to(rct);
            std::vector<uint32_t> wct;
            TensorAccessorArgs(*route_meta_buf).append_to(wct);
            TensorAccessorArgs(*moe_down_buf).append_to(wct);
            auto rd0 = CreateKernel(prog, q4_kpath("bh_qwen4/mm/reader_moe_dn_bank.cpp"), crs0,
                DataMovementConfig{.processor = DataMovementProcessor::RISCV_0, .noc = NOC::NOC_0, .compile_args = rct});
            auto wr0 = CreateKernel(prog, q4_kpath("bh_qwen4/mm/writer_moe_dn_bank.cpp"), crs0,
                DataMovementConfig{.processor = DataMovementProcessor::RISCV_1, .noc = NOC::NOC_1, .compile_args = wct});
            auto rd1 = CreateKernel(prog, q4_kpath("bh_qwen4/mm/reader_moe_dn_bank.cpp"), crs1,
                DataMovementConfig{.processor = DataMovementProcessor::RISCV_1, .noc = NOC::NOC_1, .compile_args = rct});
            auto wr1 = CreateKernel(prog, q4_kpath("bh_qwen4/mm/writer_moe_dn_bank.cpp"), crs1,
                DataMovementConfig{.processor = DataMovementProcessor::RISCV_0, .noc = NOC::NOC_0, .compile_args = wct});
            auto cp = CreateKernel(prog, q4_kpath("bh_qwen4/mm/compute_moe_dn_bank.cpp"), crs,
                ComputeConfig{.math_fidelity = MathFidelity::LoFi, .compile_args = {1u}});
            uint32_t sync_addr = static_cast<uint32_t>(sync_l1_buf->address());
            for (uint32_t b = 0u; b < BH_N_BANKS; ++b) {
                for (uint32_t sub = 0u; sub < n_sub; ++sub) {
                    CoreCoord c = (sub == 0u) ? bank_core0[b] : bank_core1[b];
                    SetRuntimeArgs(prog, (sub == 0u) ? rd0 : rd1, c, {
                        static_cast<uint32_t>(route_meta_buf->address()),
                        static_cast<uint32_t>(moe_act_buf->address()),
                        static_cast<uint32_t>(lw.w_dn_buf->address()),
                        b, lw.exp_dn_stride, kt, block_k, sub, n_sub, sync_addr, 1u,
                        0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u,
                        sender_sem, recv_sem, valid_sem
                    });
                    SetRuntimeArgs(prog, (sub == 0u) ? wr0 : wr1, c, {
                        static_cast<uint32_t>(route_meta_buf->address()),
                        static_cast<uint32_t>(moe_down_buf->address()),
                        b, sub, n_sub
                    });
                    SetRuntimeArgs(prog, cp, c, {kt, block_k, sync_addr});
                }
            }
            distributed::MeshWorkload wl;
            wl.add_program(dev_range, std::move(prog));
            return wl;
        }
        uint32_t n_sub = std::min<uint32_t>(14u, grid_size.x);
        std::vector<CoreCoord> cores;
        std::vector<CoreCoord> s_n0, r_n0, s_n1, r_n1, c_n0, c_n1;
        cores.reserve(BH_N_BANKS * n_sub);
        for (uint32_t b = 0u; b < BH_N_BANKS; ++b) {
            for (uint32_t sub = 0u; sub < n_sub; ++sub) {
                CoreCoord c{sub, b};
                cores.push_back(c);
                bool u1 = (sub & 1u) != 0u;
                if (u1) {
                    c_n1.push_back(c);
                    if (b == 0u) s_n1.push_back(c); else r_n1.push_back(c);
                } else {
                    c_n0.push_back(c);
                    if (b == 0u) s_n0.push_back(c); else r_n0.push_back(c);
                }
            }
        }
        CoreRangeSet crs = q4_crs_from_vec(cores);
        Program prog = CreateProgram(*dev);
        q4_add_cb(prog, crs, tt::CBIndex::c_0, 2u * kt * Q4_TILE_BF16, Q4_TILE_BF16, tt::DataFormat::Float16_b);
        q4_add_cb(prog, crs, tt::CBIndex::c_1, 2u * kt * 8u * Q4_TILE_BFP4, Q4_TILE_BFP4, tt::DataFormat::Bfp4_b);
        q4_add_cb(prog, crs, tt::CBIndex::c_2, static_cast<uint32_t>(sizeof(BhRouteMeta)), static_cast<uint32_t>(sizeof(BhRouteMeta)), tt::DataFormat::UInt32);
        q4_add_cb(prog, crs, tt::CBIndex::c_3, 2u * Q4_TILE_BF16, Q4_TILE_BF16, tt::DataFormat::Float16_b);
        q4_add_cb(prog, crs, tt::CBIndex::c_24, 8u * Q4_TILE_BF16, Q4_TILE_BF16, tt::DataFormat::Float16_b);
        q4_add_cb(prog, crs, tt::CBIndex::c_16, 8u * Q4_TILE_BF16, Q4_TILE_BF16, tt::DataFormat::Float16_b);
        uint32_t sender_sem = CreateSemaphore(prog, crs, 0u);
        uint32_t recv_sem = CreateSemaphore(prog, crs, 0u);
        uint32_t valid_sem = CreateSemaphore(prog, crs, 1u);
        std::vector<uint32_t> rct_s = {1u, 1u};
        TensorAccessorArgs(*route_meta_buf).append_to(rct_s);
        TensorAccessorArgs(*moe_act_buf).append_to(rct_s);
        std::vector<uint32_t> rct_r = {1u, 2u};
        TensorAccessorArgs(*route_meta_buf).append_to(rct_r);
        TensorAccessorArgs(*moe_act_buf).append_to(rct_r);
        std::vector<uint32_t> wct;
        TensorAccessorArgs(*route_meta_buf).append_to(wct);
        TensorAccessorArgs(*moe_down_buf).append_to(wct);
        KernelHandle rd_s0 = 0, rd_r0 = 0, wr0 = 0, rd_s1 = 0, rd_r1 = 0, wr1 = 0;
        if (!c_n0.empty()) {
            rd_s0 = CreateKernel(prog, q4_kpath("bh_qwen4/mm/reader_moe_dn_bank.cpp"), q4_crs_from_vec(s_n0),
                DataMovementConfig{.processor = DataMovementProcessor::RISCV_0, .noc = NOC::NOC_0, .compile_args = rct_s});
            rd_r0 = CreateKernel(prog, q4_kpath("bh_qwen4/mm/reader_moe_dn_bank.cpp"), q4_crs_from_vec(r_n0),
                DataMovementConfig{.processor = DataMovementProcessor::RISCV_0, .noc = NOC::NOC_0, .compile_args = rct_r});
            wr0 = CreateKernel(prog, q4_kpath("bh_qwen4/mm/writer_moe_dn_bank.cpp"), q4_crs_from_vec(c_n0),
                DataMovementConfig{.processor = DataMovementProcessor::RISCV_1, .noc = NOC::NOC_1, .compile_args = wct});
        }
        if (!c_n1.empty()) {
            rd_s1 = CreateKernel(prog, q4_kpath("bh_qwen4/mm/reader_moe_dn_bank.cpp"), q4_crs_from_vec(s_n1),
                DataMovementConfig{.processor = DataMovementProcessor::RISCV_1, .noc = NOC::NOC_1, .compile_args = rct_s});
            rd_r1 = CreateKernel(prog, q4_kpath("bh_qwen4/mm/reader_moe_dn_bank.cpp"), q4_crs_from_vec(r_n1),
                DataMovementConfig{.processor = DataMovementProcessor::RISCV_1, .noc = NOC::NOC_1, .compile_args = rct_r});
            wr1 = CreateKernel(prog, q4_kpath("bh_qwen4/mm/writer_moe_dn_bank.cpp"), q4_crs_from_vec(c_n1),
                DataMovementConfig{.processor = DataMovementProcessor::RISCV_0, .noc = NOC::NOC_0, .compile_args = wct});
        }
        auto cp = CreateKernel(prog, q4_kpath("bh_qwen4/mm/compute_moe_dn_bank.cpp"), crs,
            ComputeConfig{.math_fidelity = MathFidelity::LoFi, .compile_args = {1u}});
        uint32_t sync_addr = static_cast<uint32_t>(sync_l1_buf->address());
        for (uint32_t b = 0u; b < BH_N_BANKS; ++b) {
            for (uint32_t sub = 0u; sub < n_sub; ++sub) {
                CoreCoord c{sub, b};
                bool u1 = (sub & 1u) != 0u;
                CoreCoord s_phys = dev->worker_core_from_logical_core({sub, 0u});
                CoreCoord p0 = dev->worker_core_from_logical_core({sub, 1u});
                CoreCoord p1 = dev->worker_core_from_logical_core({sub, BH_N_BANKS - 1u});
                uint32_t ax0 = static_cast<uint32_t>(u1 ? std::max(p0.x, p1.x) : std::min(p0.x, p1.x));
                uint32_t ay0 = static_cast<uint32_t>(u1 ? std::max(p0.y, p1.y) : std::min(p0.y, p1.y));
                uint32_t ax1 = static_cast<uint32_t>(u1 ? std::min(p0.x, p1.x) : std::max(p0.x, p1.x));
                uint32_t ay1 = static_cast<uint32_t>(u1 ? std::min(p0.y, p1.y) : std::max(p0.y, p1.y));
                std::vector<uint32_t> r_rt = {
                    static_cast<uint32_t>(route_meta_buf->address()),
                    static_cast<uint32_t>(moe_act_buf->address()),
                    static_cast<uint32_t>(lw.w_dn_buf->address()),
                    b, lw.exp_dn_stride, kt, block_k, sub, n_sub, sync_addr, 0u,
                    ax0, ay0, ax1, ay1, BH_N_BANKS - 1u,
                    0u, 0u, 0u, 0u, 0u,
                    static_cast<uint32_t>(s_phys.x),
                    static_cast<uint32_t>(s_phys.y),
                    sender_sem, recv_sem, valid_sem
                };
                KernelHandle rkh = u1 ? ((b == 0u) ? rd_s1 : rd_r1) : ((b == 0u) ? rd_s0 : rd_r0);
                SetRuntimeArgs(prog, rkh, c, r_rt);
                SetRuntimeArgs(prog, u1 ? wr1 : wr0, c, {
                    static_cast<uint32_t>(route_meta_buf->address()),
                    static_cast<uint32_t>(moe_down_buf->address()),
                    b, sub, n_sub
                });
                SetRuntimeArgs(prog, cp, c, {kt, block_k, sync_addr});
            }
        }
        distributed::MeshWorkload wl;
        wl.add_program(dev_range, std::move(prog));
        return wl;
    }

    distributed::MeshWorkload wl_moe_scatter(uint32_t mt, uint32_t has_shared) {
        bool use_128 = (mt >= 2u && grid_size.x >= 13u && grid_size.y >= 10u);
        uint32_t max_chunk_96 = has_shared ? 11u : 11u;
        uint32_t base_t96 = mt / 6u;
        uint32_t rem_t96 = mt % 6u;
        uint32_t max_t96 = base_t96 + ((rem_t96 > 0u) ? 1u : 0u);
        bool use_96 = (!use_128 && mt >= 6u && max_t96 <= max_chunk_96 && grid_size.x >= 10u && grid_size.y >= 10u);
        uint32_t rect_w = use_128 ? 13u : (use_96 ? 10u : 8u);
        uint32_t rect_h = (use_128 || use_96) ? 10u : 8u;
        uint32_t n_slots = has_shared ? 9u : 8u;
        uint32_t max_tm_cnt = use_128 ? (mt - (mt >> 1)) : (use_96 ? max_t96 : mt);
        uint32_t max_chunk = (use_128 || use_96 || has_shared) ? 11u : 13u;
        uint32_t chunk_mt = std::min<uint32_t>(max_tm_cnt, max_chunk);
        if (chunk_mt == 0u) chunk_mt = 1u;
        std::vector<CoreCoord> cores;
        std::vector<CoreCoord> recv_cores;
        std::vector<CoreCoord> c_hi, c_lo, c_idle;
        cores.reserve(rect_w * rect_h);
        for (uint32_t y = 0u; y < rect_h; ++y) {
            for (uint32_t x_c = 0u; x_c < rect_w; ++x_c) {
                CoreCoord c{x_c, y};
                uint32_t idx = static_cast<uint32_t>(cores.size());
                cores.push_back(c);
                if (!(x_c == 0u && y == 0u)) recv_cores.push_back(c);
                if (use_96) {
                    if (idx >= 96u) c_idle.push_back(c);
                    else if ((idx % 6u) < rem_t96) c_hi.push_back(c);
                    else c_lo.push_back(c);
                }
            }
        }
        CoreRangeSet crs = q4_crs_from_vec(cores);
        CoreRangeSet sender_crs(CoreCoord{0u, 0u});
        CoreRangeSet recv_crs = q4_crs_from_vec(recv_cores);
        Program prog = CreateProgram(*dev);
        if (use_96) {
            if (!c_hi.empty()) {
                q4_add_cb(prog, q4_crs_from_vec(c_hi), tt::CBIndex::c_0, (base_t96 + 1u) * n_slots * Q4_TILE_BF16, Q4_TILE_BF16, tt::DataFormat::Float16_b);
            }
            if (!c_lo.empty()) {
                q4_add_cb(prog, q4_crs_from_vec(c_lo), tt::CBIndex::c_0, std::max(1u, base_t96) * n_slots * Q4_TILE_BF16, Q4_TILE_BF16, tt::DataFormat::Float16_b);
            }
            if (!c_idle.empty()) {
                q4_add_cb(prog, q4_crs_from_vec(c_idle), tt::CBIndex::c_0, n_slots * Q4_TILE_BF16, Q4_TILE_BF16, tt::DataFormat::Float16_b);
            }
        } else {
            q4_add_cb(prog, crs, tt::CBIndex::c_0, chunk_mt * n_slots * Q4_TILE_BF16, Q4_TILE_BF16, tt::DataFormat::Float16_b);
        }
        q4_add_cb(prog, crs, tt::CBIndex::c_2, sizeof(BhRouteMeta), sizeof(BhRouteMeta), tt::DataFormat::UInt32);
        q4_add_cb(prog, crs, tt::CBIndex::c_3, 16u * Q4_TILE_BF16, Q4_TILE_BF16, tt::DataFormat::Float16_b);
        q4_add_cb(prog, crs, tt::CBIndex::c_4, 2048u, 2048u, tt::DataFormat::UInt32);
        q4_add_cb(prog, crs, tt::CBIndex::c_16, 2u * Q4_TILE_BF16, Q4_TILE_BF16, tt::DataFormat::Float16_b);
        q4_add_cb(prog, crs, tt::CBIndex::c_24, Q4_TILE_BF16, Q4_TILE_BF16, tt::DataFormat::Float16_b);
        uint32_t sender_sem = CreateSemaphore(prog, crs, 0u);
        uint32_t recv_sem = CreateSemaphore(prog, crs, 0u);
        uint32_t valid_sem = CreateSemaphore(prog, crs, 1u);
        std::vector<uint32_t> rct_s = {1u};
        TensorAccessorArgs(*route_meta_buf).append_to(rct_s);
        TensorAccessorArgs(*moe_down_buf).append_to(rct_s);
        std::vector<uint32_t> rct_r = {2u};
        TensorAccessorArgs(*route_meta_buf).append_to(rct_r);
        TensorAccessorArgs(*moe_down_buf).append_to(rct_r);
        std::vector<uint32_t> wct;
        TensorAccessorArgs(*moe_out_buf).append_to(wct);
        auto rd_s = CreateKernel(prog, q4_kpath("bh_qwen4/mm/moe_scatter_reduce.cpp"), sender_crs,
            DataMovementConfig{.processor = DataMovementProcessor::RISCV_0, .noc = NOC::NOC_0, .compile_args = rct_s});
        auto rd_r = CreateKernel(prog, q4_kpath("bh_qwen4/mm/moe_scatter_reduce.cpp"), recv_crs,
            DataMovementConfig{.processor = DataMovementProcessor::RISCV_0, .noc = NOC::NOC_0, .compile_args = rct_r});
        auto wr = CreateKernel(prog, q4_kpath("bh_qwen4/mm/writer_moe_scatter.cpp"), crs,
            DataMovementConfig{.processor = DataMovementProcessor::RISCV_1, .noc = NOC::NOC_1, .compile_args = wct});
        auto cp = CreateKernel(prog, q4_kpath("bh_qwen4/mm/compute_moe_scatter.cpp"), crs,
            ComputeConfig{.math_fidelity = MathFidelity::HiFi2});
        CoreCoord s_phys = dev->worker_core_from_logical_core({0u, 0u});
        CoreCoord pa0 = dev->worker_core_from_logical_core({1u, 0u});
        CoreCoord pa1 = dev->worker_core_from_logical_core({rect_w - 1u, 0u});
        CoreCoord pb0 = dev->worker_core_from_logical_core({0u, 1u});
        CoreCoord pb1 = dev->worker_core_from_logical_core({rect_w - 1u, rect_h - 1u});
        uint32_t ax0 = static_cast<uint32_t>(std::min(pa0.x, pa1.x));
        uint32_t ay0 = static_cast<uint32_t>(std::min(pa0.y, pa1.y));
        uint32_t ax1 = static_cast<uint32_t>(std::max(pa0.x, pa1.x));
        uint32_t ay1 = static_cast<uint32_t>(std::max(pa0.y, pa1.y));
        uint32_t n_dests_a = rect_w - 1u;
        uint32_t bx0 = static_cast<uint32_t>(std::min(pb0.x, pb1.x));
        uint32_t by0 = static_cast<uint32_t>(std::min(pb0.y, pb1.y));
        uint32_t bx1 = static_cast<uint32_t>(std::max(pb0.x, pb1.x));
        uint32_t by1 = static_cast<uint32_t>(std::max(pb0.y, pb1.y));
        uint32_t n_dests_b = rect_w * (rect_h - 1u);
        for (uint32_t idx = 0u; idx < cores.size(); ++idx) {
            uint32_t ci_start = idx;
            uint32_t ci_cnt = 1u;
            uint32_t tm_start = 0u;
            uint32_t tm_cnt = mt;
            uint32_t core_chunk = chunk_mt;
            if (use_128) {
                ci_start = idx & 63u;
                ci_cnt = (idx < 128u) ? 1u : 0u;
                if (idx < 64u) {
                    tm_start = 0u;
                    tm_cnt = mt >> 1;
                } else if (idx < 128u) {
                    tm_start = mt >> 1;
                    tm_cnt = mt - (mt >> 1);
                } else {
                    tm_start = 0u;
                    tm_cnt = 0u;
                }
            } else if (use_96) {
                if (idx < 96u) {
                    uint32_t q = idx / 6u;
                    uint32_t s = idx % 6u;
                    ci_start = q * 4u;
                    ci_cnt = 4u;
                    tm_start = s * base_t96 + std::min(s, rem_t96);
                    tm_cnt = base_t96 + ((s < rem_t96) ? 1u : 0u);
                    core_chunk = std::max(1u, tm_cnt);
                } else {
                    ci_start = 0u;
                    ci_cnt = 0u;
                    tm_start = 0u;
                    tm_cnt = 0u;
                    core_chunk = 1u;
                }
            }
            std::vector<uint32_t> r_rt = {
                static_cast<uint32_t>(route_meta_buf->address()),
                static_cast<uint32_t>(moe_down_buf->address()),
                ci_start, ci_cnt, tm_start, tm_cnt, mt, has_shared, core_chunk,
                ax0, ay0, ax1, ay1, n_dests_a,
                bx0, by0, bx1, by1, n_dests_b,
                static_cast<uint32_t>(s_phys.x),
                static_cast<uint32_t>(s_phys.y),
                sender_sem, recv_sem, valid_sem
            };
            if (idx == 0u) SetRuntimeArgs(prog, rd_s, cores[idx], r_rt);
            else SetRuntimeArgs(prog, rd_r, cores[idx], r_rt);
            SetRuntimeArgs(prog, wr, cores[idx], {
                static_cast<uint32_t>(moe_out_buf->address()),
                ci_start, ci_cnt, tm_start, tm_cnt
            });
            SetRuntimeArgs(prog, cp, cores[idx], {ci_cnt, tm_cnt, has_shared});
        }
        distributed::MeshWorkload wl;
        wl.add_program(dev_range, std::move(prog));
        return wl;
    }

    distributed::MeshWorkload wl_swiglu(
        const std::shared_ptr<distributed::MeshBuffer>& g,
        const std::shared_ptr<distributed::MeshBuffer>& u,
        const std::shared_ptr<distributed::MeshBuffer>& out,
        uint32_t n_tiles
    ) {
        Program prog = CreateProgram(*dev);
        auto [nc, all_cores, g1, g2, w1, w2] = split_work_to_cores(grid_size, n_tiles);
        (void)nc;
        q4_add_cb(prog, all_cores, tt::CBIndex::c_0, 2u * Q4_TILE_BF16, Q4_TILE_BF16, tt::DataFormat::Float16_b);
        q4_add_cb(prog, all_cores, tt::CBIndex::c_1, 2u * Q4_TILE_BF16, Q4_TILE_BF16, tt::DataFormat::Float16_b);
        q4_add_cb(prog, all_cores, tt::CBIndex::c_16, 2u * Q4_TILE_BF16, Q4_TILE_BF16, tt::DataFormat::Float16_b);
        q4_add_cb(prog, all_cores, tt::CBIndex::c_24, Q4_TILE_BF16, Q4_TILE_BF16, tt::DataFormat::Float16_b);
        std::vector<uint32_t> rct;
        TensorAccessorArgs(*g).append_to(rct);
        TensorAccessorArgs(*u).append_to(rct);
        std::vector<uint32_t> wct;
        TensorAccessorArgs(*out).append_to(wct);
        auto rd = CreateKernel(prog, q4_kpath("bh_qwen4/ops/reader_swiglu.cpp"), all_cores,
            DataMovementConfig{.processor = DataMovementProcessor::RISCV_0, .noc = NOC::NOC_0, .compile_args = rct});
        auto wr = CreateKernel(prog, q4_kpath("writer_dram_interleaved_bh.cpp"), all_cores,
            DataMovementConfig{.processor = DataMovementProcessor::RISCV_1, .noc = NOC::NOC_1, .compile_args = wct});
        auto cp = CreateKernel(prog, q4_kpath("bh_qwen4/ops/compute_swiglu.cpp"), all_cores,
            ComputeConfig{.math_fidelity = MathFidelity::HiFi2});
        uint32_t off = 0u;
        for (const auto& [ranges, wpc] : {std::make_pair(g1, w1), std::make_pair(g2, w2)}) {
            if (!wpc) continue;
            for (const auto& r : ranges.ranges()) {
                for (const auto& c : r) {
                    SetRuntimeArgs(prog, rd, c, {static_cast<uint32_t>(g->address()), static_cast<uint32_t>(u->address()), off, wpc});
                    SetRuntimeArgs(prog, wr, c, {static_cast<uint32_t>(out->address()), wpc, off});
                    SetRuntimeArgs(prog, cp, c, {wpc});
                    off += wpc;
                }
            }
        }
        distributed::MeshWorkload wl;
        wl.add_program(dev_range, std::move(prog));
        return wl;
    }

    distributed::MeshWorkload wl_gdn_conv(
        const std::shared_ptr<distributed::MeshBuffer>& raw,
        const std::shared_ptr<distributed::MeshBuffer>& cw,
        const std::shared_ptr<distributed::MeshBuffer>& cs,
        const std::shared_ptr<distributed::MeshBuffer>& out,
        uint32_t mt
    ) {
        uint32_t fast_shift = (mt > 1u) ? 1u : 0u;
        Program prog = CreateProgram(*dev);
        auto [nc, all_cores, g1, g2, w1, w2] = split_work_to_cores(grid_size, 256u);
        (void)nc;
        q4_add_cb(prog, all_cores, tt::CBIndex::c_0, 8u * Q4_TILE_BF16, Q4_TILE_BF16, tt::DataFormat::Float16_b);
        q4_add_cb(prog, all_cores, tt::CBIndex::c_1, 4u * Q4_TILE_BF16, Q4_TILE_BF16, tt::DataFormat::Float16_b);
        q4_add_cb(prog, all_cores, tt::CBIndex::c_2, (fast_shift != 0u) ? 64u : sizeof(BhCtrlHeader), (fast_shift != 0u) ? 64u : sizeof(BhCtrlHeader), tt::DataFormat::UInt32);
        q4_add_cb(prog, all_cores, tt::CBIndex::c_3, Q4_TILE_BF16, Q4_TILE_BF16, tt::DataFormat::Float16_b);
        q4_add_cb(prog, all_cores, tt::CBIndex::c_4, (fast_shift != 0u ? 2u : 1u) * Q4_TILE_BF16, Q4_TILE_BF16, tt::DataFormat::Float16_b);
        q4_add_cb(prog, all_cores, tt::CBIndex::c_5, (fast_shift != 0u ? 1u : mt) * Q4_TILE_BF16, Q4_TILE_BF16, tt::DataFormat::Float16_b);
        q4_add_cb(prog, all_cores, tt::CBIndex::c_6, Q4_TILE_BF16, Q4_TILE_BF16, tt::DataFormat::Float16_b);
        if (fast_shift != 0u) {
            q4_add_cb(prog, all_cores, tt::CBIndex::c_7, 7u * Q4_TILE_BF16, Q4_TILE_BF16, tt::DataFormat::Float16_b);
        }
        q4_add_cb(prog, all_cores, tt::CBIndex::c_16, 4u * Q4_TILE_BF16, Q4_TILE_BF16, tt::DataFormat::Float16_b);
        q4_add_cb(prog, all_cores, tt::CBIndex::c_24, 2u * Q4_TILE_BF16, Q4_TILE_BF16, tt::DataFormat::Float16_b);
        q4_add_cb(prog, all_cores, tt::CBIndex::c_25, 4u * Q4_TILE_BF16, Q4_TILE_BF16, tt::DataFormat::Float16_b);
        std::vector<uint32_t> rct = {0u, fast_shift};
        TensorAccessorArgs(*ctrl_buf).append_to(rct);
        TensorAccessorArgs(*raw).append_to(rct);
        TensorAccessorArgs(*cw).append_to(rct);
        TensorAccessorArgs(*cs).append_to(rct);
        std::vector<uint32_t> wct = {0u};
        TensorAccessorArgs(*out).append_to(wct);
        auto rd = CreateKernel(prog, q4_kpath("bh_qwen4/ops/reader_gdn.cpp"), all_cores,
            DataMovementConfig{.processor = DataMovementProcessor::RISCV_0, .noc = NOC::NOC_0, .compile_args = rct});
        auto wr = CreateKernel(prog, q4_kpath("bh_qwen4/ops/writer_gdn.cpp"), all_cores,
            DataMovementConfig{.processor = DataMovementProcessor::RISCV_1, .noc = NOC::NOC_1, .compile_args = wct});
        auto cp = CreateKernel(prog, q4_kpath("bh_qwen4/ops/compute_gdn.cpp"), all_cores,
            ComputeConfig{.math_fidelity = MathFidelity::HiFi2, .compile_args = {0u, fast_shift}});
        uint32_t off = 0u;
        for (const auto& [ranges, wpc] : {std::make_pair(g1, w1), std::make_pair(g2, w2)}) {
            if (!wpc) continue;
            for (const auto& r : ranges.ranges()) {
                for (const auto& c : r) {
                    SetRuntimeArgs(prog, rd, c, {
                        static_cast<uint32_t>(ctrl_buf->address()),
                        static_cast<uint32_t>(raw->address()),
                        static_cast<uint32_t>(cw->address()),
                        static_cast<uint32_t>(cs->address()),
                        off, wpc, mt
                    });
                    SetRuntimeArgs(prog, wr, c, {static_cast<uint32_t>(out->address()), off, wpc, mt});
                    SetRuntimeArgs(prog, cp, c, {wpc, mt});
                    off += wpc;
                }
            }
        }
        distributed::MeshWorkload wl;
        wl.add_program(dev_range, std::move(prog));
        return wl;
    }

    distributed::MeshWorkload wl_gdn_ab_prep(
        const std::shared_ptr<distributed::MeshBuffer>& a_in,
        const std::shared_ptr<distributed::MeshBuffer>& b_in,
        const std::shared_ptr<distributed::MeshBuffer>& g_out,
        const std::shared_ptr<distributed::MeshBuffer>& b_out,
        const LayerWeights& lw,
        uint32_t mt
    ) {
        Program prog = CreateProgram(*dev);
        std::vector<CoreCoord> cores;
        cores.reserve(mt);
        for (uint32_t tm = 0u; tm < mt; ++tm) {
            cores.push_back(CoreCoord{tm % grid_size.x, tm / grid_size.x});
        }
        CoreRangeSet crs = q4_crs_from_vec(cores);
        q4_add_cb(prog, crs, tt::CBIndex::c_0, Q4_TILE_BF16, Q4_TILE_BF16, tt::DataFormat::Float16_b);
        q4_add_cb(prog, crs, tt::CBIndex::c_1, Q4_TILE_BF16, Q4_TILE_BF16, tt::DataFormat::Float16_b);
        q4_add_cb(prog, crs, tt::CBIndex::c_2, Q4_TILE_BF16, Q4_TILE_BF16, tt::DataFormat::Float16_b);
        q4_add_cb(prog, crs, tt::CBIndex::c_3, Q4_TILE_BF16, Q4_TILE_BF16, tt::DataFormat::Float16_b);
        q4_add_cb(prog, crs, tt::CBIndex::c_16, Q4_TILE_BF16, Q4_TILE_BF16, tt::DataFormat::Float16_b);
        q4_add_cb(prog, crs, tt::CBIndex::c_17, Q4_TILE_BF16, Q4_TILE_BF16, tt::DataFormat::Float16_b);
        q4_add_cb(prog, crs, tt::CBIndex::c_24, Q4_TILE_BF16, Q4_TILE_BF16, tt::DataFormat::Float16_b);
        std::vector<uint32_t> rct = {3u};
        TensorAccessorArgs(*a_in).append_to(rct);
        TensorAccessorArgs(*b_in).append_to(rct);
        TensorAccessorArgs(*lw.gdn_ssm_a.buf).append_to(rct);
        TensorAccessorArgs(*lw.gdn_ssm_dt.buf).append_to(rct);
        std::vector<uint32_t> wct = {3u};
        TensorAccessorArgs(*g_out).append_to(wct);
        TensorAccessorArgs(*b_out).append_to(wct);
        auto rd = CreateKernel(prog, q4_kpath("bh_qwen4/ops/reader_gdn.cpp"), crs,
            DataMovementConfig{.processor = DataMovementProcessor::RISCV_0, .noc = NOC::NOC_0, .compile_args = rct});
        auto wr = CreateKernel(prog, q4_kpath("bh_qwen4/ops/writer_gdn.cpp"), crs,
            DataMovementConfig{.processor = DataMovementProcessor::RISCV_1, .noc = NOC::NOC_1, .compile_args = wct});
        auto cp = CreateKernel(prog, q4_kpath("bh_qwen4/ops/compute_gdn.cpp"), crs,
            ComputeConfig{.math_fidelity = MathFidelity::HiFi2, .compile_args = {3u}});
        for (uint32_t tm = 0u; tm < mt; ++tm) {
            SetRuntimeArgs(prog, rd, cores[tm], {
                static_cast<uint32_t>(a_in->address()),
                static_cast<uint32_t>(b_in->address()),
                static_cast<uint32_t>(lw.gdn_ssm_a.buf->address()),
                static_cast<uint32_t>(lw.gdn_ssm_dt.buf->address()),
                tm
            });
            SetRuntimeArgs(prog, wr, cores[tm], {
                static_cast<uint32_t>(g_out->address()),
                static_cast<uint32_t>(b_out->address()),
                tm
            });
            SetRuntimeArgs(prog, cp, cores[tm], {});
        }
        distributed::MeshWorkload wl;
        wl.add_program(dev_range, std::move(prog));
        return wl;
    }

    distributed::MeshWorkload wl_gdn_recur(
        const std::shared_ptr<distributed::MeshBuffer>& qkv,
        const std::shared_ptr<distributed::MeshBuffer>& z,
        const std::shared_ptr<distributed::MeshBuffer>& a,
        const std::shared_ptr<distributed::MeshBuffer>& b,
        const LayerWeights& lw,
        const std::shared_ptr<distributed::MeshBuffer>& ss,
        uint32_t m_tokens_rt,
        uint32_t tree_mode
    ) {
        Program prog = CreateProgram(*dev);
        std::vector<CoreCoord> cores;
        for (uint32_t vh = 0u; vh < 32u; ++vh) {
            cores.push_back(CoreCoord{vh % grid_size.x, vh / grid_size.x});
        }
        CoreRangeSet crs = q4_crs_from_vec(cores);
        if (tree_mode == 1u) {
            q4_add_cb(prog, crs, tt::CBIndex::c_0, 2u * Q4_TILE_BF16, Q4_TILE_BF16, tt::DataFormat::Float16_b);
            q4_add_cb(prog, crs, tt::CBIndex::c_13, 16u * Q4_TILE_BF16, Q4_TILE_BF16, tt::DataFormat::Float16_b);
            q4_add_cb(prog, crs, tt::CBIndex::c_15, sizeof(BhCtrlHeader), sizeof(BhCtrlHeader), tt::DataFormat::UInt32);
            q4_add_cb(prog, crs, tt::CBIndex::c_19, 64u, 64u, tt::DataFormat::UInt32);
            q4_add_cb(prog, crs, tt::CBIndex::c_1, 4u * Q4_TILE_BF16, Q4_TILE_BF16, tt::DataFormat::Float16_b);
            q4_add_cb(prog, crs, tt::CBIndex::c_3, 4u * Q4_TILE_BF16, Q4_TILE_BF16, tt::DataFormat::Float16_b);
            q4_add_cb(prog, crs, tt::CBIndex::c_4, 4u * Q4_TILE_BF16, Q4_TILE_BF16, tt::DataFormat::Float16_b);
            q4_add_cb(prog, crs, tt::CBIndex::c_5, 2u * Q4_TILE_BF16, Q4_TILE_BF16, tt::DataFormat::Float16_b);
            q4_add_cb(prog, crs, tt::CBIndex::c_6, 4u * Q4_TILE_BF16, Q4_TILE_BF16, tt::DataFormat::Float16_b);
            q4_add_cb(prog, crs, tt::CBIndex::c_7, Q4_TILE_BF16, Q4_TILE_BF16, tt::DataFormat::Float16_b);
            q4_add_cb(prog, crs, tt::CBIndex::c_8, Q4_TILE_BF16, Q4_TILE_BF16, tt::DataFormat::Float16_b);
            q4_add_cb(prog, crs, tt::CBIndex::c_9, 4u * Q4_TILE_BF16, Q4_TILE_BF16, tt::DataFormat::Float16_b);
            q4_add_cb(prog, crs, tt::CBIndex::c_10, 4u * Q4_TILE_BF16, Q4_TILE_BF16, tt::DataFormat::Float16_b);
            q4_add_cb(prog, crs, tt::CBIndex::c_11, sizeof(BhCtrlHeader), sizeof(BhCtrlHeader), tt::DataFormat::UInt32);
            q4_add_cb(prog, crs, tt::CBIndex::c_12, 6u * Q4_TILE_BF16, Q4_TILE_BF16, tt::DataFormat::Float16_b);
            q4_add_cb(prog, crs, tt::CBIndex::c_14, 4u * Q4_TILE_BF16, Q4_TILE_BF16, tt::DataFormat::Float16_b);
            q4_add_cb(prog, crs, tt::CBIndex::c_16, 2u * Q4_TILE_BF16, Q4_TILE_BF16, tt::DataFormat::Float16_b);
            q4_add_cb(prog, crs, tt::CBIndex::c_17, 4u * Q4_TILE_BF16, Q4_TILE_BF16, tt::DataFormat::Float16_b);
            q4_add_cb(prog, crs, tt::CBIndex::c_20, 2u * Q4_TILE_BF16, Q4_TILE_BF16, tt::DataFormat::Float16_b);
            q4_add_cb(prog, crs, tt::CBIndex::c_23, 16u * Q4_TILE_BF16, Q4_TILE_BF16, tt::DataFormat::Float16_b);
            q4_add_cb(prog, crs, tt::CBIndex::c_24, 16u * Q4_TILE_BF16, Q4_TILE_BF16, tt::DataFormat::Float16_b);
            q4_add_cb(prog, crs, tt::CBIndex::c_26, 4u * Q4_TILE_BF16, Q4_TILE_BF16, tt::DataFormat::Float16_b);
            q4_add_cb(prog, crs, tt::CBIndex::c_29, 4u * Q4_TILE_BF16, Q4_TILE_BF16, tt::DataFormat::Float16_b);
            q4_add_cb(prog, crs, tt::CBIndex::c_30, 2u * Q4_TILE_BF16, Q4_TILE_BF16, tt::DataFormat::Float16_b);
            q4_add_cb(prog, crs, tt::CBIndex::c_31, 4u * Q4_TILE_BF16, Q4_TILE_BF16, tt::DataFormat::Float16_b);
        } else {
            q4_add_cb(prog, crs, tt::CBIndex::c_0, 4u * Q4_TILE_BF16, Q4_TILE_BF16, tt::DataFormat::Float16_b);
            q4_add_cb(prog, crs, tt::CBIndex::c_1, 8u * Q4_TILE_BF16, Q4_TILE_BF16, tt::DataFormat::Float16_b);
            q4_add_cb(prog, crs, tt::CBIndex::c_2, 4u * Q4_TILE_BF16, Q4_TILE_BF16, tt::DataFormat::Float16_b);
            q4_add_cb(prog, crs, tt::CBIndex::c_3, 8u * Q4_TILE_BF16, Q4_TILE_BF16, tt::DataFormat::Float16_b);
            q4_add_cb(prog, crs, tt::CBIndex::c_5, 5u * Q4_TILE_BF16, Q4_TILE_BF16, tt::DataFormat::Float16_b);
            q4_add_cb(prog, crs, tt::CBIndex::c_6, 4u * Q4_TILE_BF16, Q4_TILE_BF16, tt::DataFormat::Float16_b);
            q4_add_cb(prog, crs, tt::CBIndex::c_7, Q4_TILE_BF16, Q4_TILE_BF16, tt::DataFormat::Float16_b);
            q4_add_cb(prog, crs, tt::CBIndex::c_8, Q4_TILE_BF16, Q4_TILE_BF16, tt::DataFormat::Float16_b);
            q4_add_cb(prog, crs, tt::CBIndex::c_9, 10u * Q4_TILE_BF16, Q4_TILE_BF16, tt::DataFormat::Float16_b);
            q4_add_cb(prog, crs, tt::CBIndex::c_10, 2u * Q4_TILE_BF16, Q4_TILE_BF16, tt::DataFormat::Float16_b);
            q4_add_cb(prog, crs, tt::CBIndex::c_11, 64u, 64u, tt::DataFormat::UInt32);
            q4_add_cb(prog, crs, tt::CBIndex::c_12, 2u * Q4_TILE_BF16, Q4_TILE_BF16, tt::DataFormat::Float16_b);
            q4_add_cb(prog, crs, tt::CBIndex::c_16, 8u * Q4_TILE_BF16, Q4_TILE_BF16, tt::DataFormat::Float16_b);
            q4_add_cb(prog, crs, tt::CBIndex::c_17, 2u * Q4_TILE_BF16, Q4_TILE_BF16, tt::DataFormat::Float16_b);
            q4_add_cb(prog, crs, tt::CBIndex::c_18, 2u * Q4_TILE_BF16, Q4_TILE_BF16, tt::DataFormat::Float16_b);
            q4_add_cb(prog, crs, tt::CBIndex::c_19, 2u * Q4_TILE_BF16, Q4_TILE_BF16, tt::DataFormat::Float16_b);
            q4_add_cb(prog, crs, tt::CBIndex::c_20, 4u * Q4_TILE_BF16, Q4_TILE_BF16, tt::DataFormat::Float16_b);
            q4_add_cb(prog, crs, tt::CBIndex::c_21, 4u * Q4_TILE_BF16, Q4_TILE_BF16, tt::DataFormat::Float16_b);
            q4_add_cb(prog, crs, tt::CBIndex::c_22, 4u * Q4_TILE_BF16, Q4_TILE_BF16, tt::DataFormat::Float16_b);
            q4_add_cb(prog, crs, tt::CBIndex::c_24, 16u * Q4_TILE_BF16, Q4_TILE_BF16, tt::DataFormat::Float16_b);
            q4_add_cb(prog, crs, tt::CBIndex::c_25, 16u * Q4_TILE_BF16, Q4_TILE_BF16, tt::DataFormat::Float16_b);
            q4_add_cb(prog, crs, tt::CBIndex::c_26, 4u * Q4_TILE_BF16, Q4_TILE_BF16, tt::DataFormat::Float16_b);
            q4_add_cb(prog, crs, tt::CBIndex::c_27, 4u * Q4_TILE_BF16, Q4_TILE_BF16, tt::DataFormat::Float16_b);
            q4_add_cb(prog, crs, tt::CBIndex::c_28, 4u * Q4_TILE_BF16, Q4_TILE_BF16, tt::DataFormat::Float16_b);
            q4_add_cb(prog, crs, tt::CBIndex::c_29, 4u * Q4_TILE_BF16, Q4_TILE_BF16, tt::DataFormat::Float16_b);
            q4_add_cb(prog, crs, tt::CBIndex::c_30, 2u * Q4_TILE_BF16, Q4_TILE_BF16, tt::DataFormat::Float16_b);
            q4_add_cb(prog, crs, tt::CBIndex::c_31, 2u * Q4_TILE_BF16, Q4_TILE_BF16, tt::DataFormat::Float16_b);
        }
        std::vector<uint32_t> rct = {1u, tree_mode};
        TensorAccessorArgs(*ctrl_buf).append_to(rct);
        TensorAccessorArgs(*qkv).append_to(rct);
        TensorAccessorArgs(*z).append_to(rct);
        TensorAccessorArgs(*a).append_to(rct);
        TensorAccessorArgs(*b).append_to(rct);
        TensorAccessorArgs(*lw.gdn_ssm_a.buf).append_to(rct);
        TensorAccessorArgs(*lw.gdn_ssm_dt.buf).append_to(rct);
        TensorAccessorArgs(*lw.gdn_ssm_norm.buf).append_to(rct);
        TensorAccessorArgs(*ss).append_to(rct);
        TensorAccessorArgs(*gdn_tree_states_buf).append_to(rct);
        std::vector<uint32_t> wct = {1u, tree_mode};
        TensorAccessorArgs(*ctrl_buf).append_to(wct);
        TensorAccessorArgs(*ss).append_to(wct);
        TensorAccessorArgs(*gdn_tree_states_buf).append_to(wct);
        TensorAccessorArgs(*attn_out_buf).append_to(wct);
        auto rd = CreateKernel(prog, q4_kpath("bh_qwen4/ops/reader_gdn.cpp"), crs,
            DataMovementConfig{.processor = DataMovementProcessor::RISCV_0, .noc = NOC::NOC_0, .compile_args = rct});
        auto wr = CreateKernel(prog, q4_kpath("bh_qwen4/ops/writer_gdn.cpp"), crs,
            DataMovementConfig{.processor = DataMovementProcessor::RISCV_1, .noc = NOC::NOC_1, .compile_args = wct});
        auto cp = CreateKernel(prog, q4_kpath("bh_qwen4/ops/compute_gdn.cpp"), crs,
            ComputeConfig{.math_fidelity = MathFidelity::HiFi2, .compile_args = {1u, tree_mode}});
        for (uint32_t vh = 0u; vh < 32u; ++vh) {
            SetRuntimeArgs(prog, rd, cores[vh], {
                static_cast<uint32_t>(ctrl_buf->address()),
                static_cast<uint32_t>(qkv->address()),
                static_cast<uint32_t>(z->address()),
                static_cast<uint32_t>(a->address()),
                static_cast<uint32_t>(b->address()),
                static_cast<uint32_t>(lw.gdn_ssm_a.buf->address()),
                static_cast<uint32_t>(lw.gdn_ssm_dt.buf->address()),
                static_cast<uint32_t>(lw.gdn_ssm_norm.buf->address()),
                static_cast<uint32_t>(ss->address()),
                static_cast<uint32_t>(gdn_tree_states_buf->address()),
                vh, m_tokens_rt
            });
            SetRuntimeArgs(prog, wr, cores[vh], {
                static_cast<uint32_t>(ctrl_buf->address()),
                static_cast<uint32_t>(ss->address()),
                static_cast<uint32_t>(gdn_tree_states_buf->address()),
                static_cast<uint32_t>(attn_out_buf->address()),
                vh, m_tokens_rt
            });
            SetRuntimeArgs(prog, cp, cores[vh], {m_tokens_rt});
        }
        distributed::MeshWorkload wl;
        wl.add_program(dev_range, std::move(prog));
        return wl;
    }

    distributed::MeshWorkload wl_gdn_commit(
        const LayerWeights& lw,
        const SeqState& sq,
        int li,
        uint32_t n_acc_rt
    ) {
        Program prog = CreateProgram(*dev);
        std::vector<CoreCoord> cores;
        for (uint32_t vh = 0u; vh < 32u; ++vh) {
            cores.push_back(CoreCoord{vh % grid_size.x, vh / grid_size.x});
        }
        CoreRangeSet crs = q4_crs_from_vec(cores);
        q4_add_cb(prog, crs, tt::CBIndex::c_0, 4u * Q4_TILE_BF16, Q4_TILE_BF16, tt::DataFormat::Float16_b);
        q4_add_cb(prog, crs, tt::CBIndex::c_2, 4u * Q4_TILE_BF16, Q4_TILE_BF16, tt::DataFormat::Float16_b);
        q4_add_cb(prog, crs, tt::CBIndex::c_3, 4u * Q4_TILE_BF16, Q4_TILE_BF16, tt::DataFormat::Float16_b);
        q4_add_cb(prog, crs, tt::CBIndex::c_5, 5u * Q4_TILE_BF16, Q4_TILE_BF16, tt::DataFormat::Float16_b);
        q4_add_cb(prog, crs, tt::CBIndex::c_7, Q4_TILE_BF16, Q4_TILE_BF16, tt::DataFormat::Float16_b);
        q4_add_cb(prog, crs, tt::CBIndex::c_9, 8u * Q4_TILE_BF16, Q4_TILE_BF16, tt::DataFormat::Float16_b);
        q4_add_cb(prog, crs, tt::CBIndex::c_10, Q4_TILE_BF16, Q4_TILE_BF16, tt::DataFormat::Float16_b);
        q4_add_cb(prog, crs, tt::CBIndex::c_11, sizeof(BhCtrlHeader), sizeof(BhCtrlHeader), tt::DataFormat::UInt32);
        q4_add_cb(prog, crs, tt::CBIndex::c_12, 6u * Q4_TILE_BF16, Q4_TILE_BF16, tt::DataFormat::Float16_b);
        q4_add_cb(prog, crs, tt::CBIndex::c_16, 4u * Q4_TILE_BF16, Q4_TILE_BF16, tt::DataFormat::Float16_b);
        q4_add_cb(prog, crs, tt::CBIndex::c_17, Q4_TILE_BF16, Q4_TILE_BF16, tt::DataFormat::Float16_b);
        q4_add_cb(prog, crs, tt::CBIndex::c_18, Q4_TILE_BF16, Q4_TILE_BF16, tt::DataFormat::Float16_b);
        q4_add_cb(prog, crs, tt::CBIndex::c_19, Q4_TILE_BF16, Q4_TILE_BF16, tt::DataFormat::Float16_b);
        q4_add_cb(prog, crs, tt::CBIndex::c_21, 4u * Q4_TILE_BF16, Q4_TILE_BF16, tt::DataFormat::Float16_b);
        q4_add_cb(prog, crs, tt::CBIndex::c_22, 4u * Q4_TILE_BF16, Q4_TILE_BF16, tt::DataFormat::Float16_b);
        q4_add_cb(prog, crs, tt::CBIndex::c_24, 16u * Q4_TILE_BF16, Q4_TILE_BF16, tt::DataFormat::Float16_b);
        q4_add_cb(prog, crs, tt::CBIndex::c_26, 4u * Q4_TILE_BF16, Q4_TILE_BF16, tt::DataFormat::Float16_b);
        q4_add_cb(prog, crs, tt::CBIndex::c_27, 4u * Q4_TILE_BF16, Q4_TILE_BF16, tt::DataFormat::Float16_b);
        q4_add_cb(prog, crs, tt::CBIndex::c_29, 4u * Q4_TILE_BF16, Q4_TILE_BF16, tt::DataFormat::Float16_b);
        q4_add_cb(prog, crs, tt::CBIndex::c_30, Q4_TILE_BF16, Q4_TILE_BF16, tt::DataFormat::Float16_b);
        q4_add_cb(prog, crs, tt::CBIndex::c_31, 2u * Q4_TILE_BF16, Q4_TILE_BF16, tt::DataFormat::Float16_b);
        std::vector<uint32_t> rct = {2u};
        TensorAccessorArgs(*ctrl_buf).append_to(rct);
        TensorAccessorArgs(*sq.gdn_raw_tree[li]).append_to(rct);
        TensorAccessorArgs(*sq.gdn_qkv_tree[li]).append_to(rct);
        TensorAccessorArgs(*sq.gdn_a_tree[li]).append_to(rct);
        TensorAccessorArgs(*sq.gdn_b_tree[li]).append_to(rct);
        TensorAccessorArgs(*lw.gdn_ssm_a.buf).append_to(rct);
        TensorAccessorArgs(*lw.gdn_ssm_dt.buf).append_to(rct);
        TensorAccessorArgs(*sq.gdn_conv_state[li]).append_to(rct);
        TensorAccessorArgs(*sq.gdn_ssm_state[li]).append_to(rct);
        std::vector<uint32_t> wct = {2u};
        TensorAccessorArgs(*sq.gdn_ssm_state[li]).append_to(wct);
        auto rd = CreateKernel(prog, q4_kpath("bh_qwen4/ops/reader_gdn.cpp"), crs,
            DataMovementConfig{.processor = DataMovementProcessor::RISCV_0, .noc = NOC::NOC_0, .compile_args = rct});
        auto wr = CreateKernel(prog, q4_kpath("bh_qwen4/ops/writer_gdn.cpp"), crs,
            DataMovementConfig{.processor = DataMovementProcessor::RISCV_1, .noc = NOC::NOC_1, .compile_args = wct});
        auto cp = CreateKernel(prog, q4_kpath("bh_qwen4/ops/compute_gdn.cpp"), crs,
            ComputeConfig{.math_fidelity = MathFidelity::HiFi2, .compile_args = {2u}});
        for (uint32_t vh = 0u; vh < 32u; ++vh) {
            SetRuntimeArgs(prog, rd, cores[vh], {
                static_cast<uint32_t>(ctrl_buf->address()),
                static_cast<uint32_t>(sq.gdn_raw_tree[li]->address()),
                static_cast<uint32_t>(sq.gdn_qkv_tree[li]->address()),
                static_cast<uint32_t>(sq.gdn_a_tree[li]->address()),
                static_cast<uint32_t>(sq.gdn_b_tree[li]->address()),
                static_cast<uint32_t>(lw.gdn_ssm_a.buf->address()),
                static_cast<uint32_t>(lw.gdn_ssm_dt.buf->address()),
                static_cast<uint32_t>(sq.gdn_conv_state[li]->address()),
                static_cast<uint32_t>(sq.gdn_ssm_state[li]->address()),
                vh, vh * 8u, 8u, n_acc_rt
            });
            SetRuntimeArgs(prog, wr, cores[vh], {static_cast<uint32_t>(sq.gdn_ssm_state[li]->address()), vh});
            SetRuntimeArgs(prog, cp, cores[vh], {n_acc_rt});
        }
        distributed::MeshWorkload wl;
        wl.add_program(dev_range, std::move(prog));
        return wl;
    }

    distributed::MeshWorkload wl_gqa(
        const LayerWeights& lw,
        const SeqState& sq,
        int li,
        uint32_t mt_rt,
        uint32_t n_past_blks_rt
    ) {
        Program prog = CreateProgram(*dev);
        std::vector<CoreCoord> cores(sync_cores_16.begin(), sync_cores_16.end());
        CoreRangeSet crs = q4_crs_from_vec(cores);
        uint32_t sync_addr = static_cast<uint32_t>(sync_l1_buf->address());
        uint32_t past_arg = 0xFFFFFFFFu;
        (void)n_past_blks_rt;
        q4_add_cb(prog, crs, tt::CBIndex::c_0, 8u * Q4_TILE_BF16, Q4_TILE_BF16, tt::DataFormat::Float16_b);
        q4_add_cb(prog, crs, tt::CBIndex::c_1, 8u * Q4_TILE_BF16, Q4_TILE_BF16, tt::DataFormat::Float16_b);
        q4_add_cb(prog, crs, tt::CBIndex::c_2, 2u * Q4_TILE_BF16, Q4_TILE_BF16, tt::DataFormat::Float16_b);
        q4_add_cb(prog, crs, tt::CBIndex::c_3, Q4_TILE_BF16, Q4_TILE_BF16, tt::DataFormat::Float16_b);
        q4_add_cb(prog, crs, tt::CBIndex::c_4, Q4_TILE_BF16, Q4_TILE_BF16, tt::DataFormat::Float16_b);
        q4_add_cb(prog, crs, tt::CBIndex::c_5, 8u * Q4_TILE_BF16, Q4_TILE_BF16, tt::DataFormat::Float16_b);
        q4_add_cb(prog, crs, tt::CBIndex::c_6, 8u * Q4_TILE_BF16, Q4_TILE_BF16, tt::DataFormat::Float16_b);
        q4_add_cb(prog, crs, tt::CBIndex::c_7, 2u * Q4_TILE_BF16, Q4_TILE_BF16, tt::DataFormat::Float16_b);
        q4_add_cb(prog, crs, tt::CBIndex::c_8, 2u * Q4_TILE_BF16, Q4_TILE_BF16, tt::DataFormat::Float16_b);
        q4_add_cb(prog, crs, tt::CBIndex::c_9, 2u * Q4_TILE_BF16, Q4_TILE_BF16, tt::DataFormat::Float16_b);
        q4_add_cb(prog, crs, tt::CBIndex::c_10, sizeof(BhCtrlHeader), sizeof(BhCtrlHeader), tt::DataFormat::UInt32);
        q4_add_cb(prog, crs, tt::CBIndex::c_12, 2u * Q4_TILE_BF16, Q4_TILE_BF16, tt::DataFormat::Float16_b);
        q4_add_cb(prog, crs, tt::CBIndex::c_16, 8u * Q4_TILE_BF16, Q4_TILE_BF16, tt::DataFormat::Float16_b);
        q4_add_cb(prog, crs, tt::CBIndex::c_17, 2u * Q4_TILE_BF16, Q4_TILE_BF16, tt::DataFormat::Float16_b);
        q4_add_cb(prog, crs, tt::CBIndex::c_18, 8u * Q4_TILE_BF16, Q4_TILE_BF16, tt::DataFormat::Float16_b);
        q4_add_cb(prog, crs, tt::CBIndex::c_24, 8u * Q4_TILE_BF16, Q4_TILE_BF16, tt::DataFormat::Float16_b);
        q4_add_cb(prog, crs, tt::CBIndex::c_25, 16u * Q4_TILE_BF16, Q4_TILE_BF16, tt::DataFormat::Float16_b);
        q4_add_cb(prog, crs, tt::CBIndex::c_26, 2u * Q4_TILE_BF16, Q4_TILE_BF16, tt::DataFormat::Float16_b);
        q4_add_cb(prog, crs, tt::CBIndex::c_27, 2u * Q4_TILE_BF16, Q4_TILE_BF16, tt::DataFormat::Float16_b);
        q4_add_cb(prog, crs, tt::CBIndex::c_28, 2u * Q4_TILE_BF16, Q4_TILE_BF16, tt::DataFormat::Float16_b);
        q4_add_cb(prog, crs, tt::CBIndex::c_29, 2u * Q4_TILE_BF16, Q4_TILE_BF16, tt::DataFormat::Float16_b);
        q4_add_cb(prog, crs, tt::CBIndex::c_30, 2u * Q4_TILE_BF16, Q4_TILE_BF16, tt::DataFormat::Float16_b);
        q4_add_cb(prog, crs, tt::CBIndex::c_31, 8u * Q4_TILE_BF16, Q4_TILE_BF16, tt::DataFormat::Float16_b);
        std::vector<uint32_t> rct = {0u};
        TensorAccessorArgs(*ctrl_buf).append_to(rct);
        TensorAccessorArgs(*gqa_qf_buf).append_to(rct);
        TensorAccessorArgs(*gqa_kr_buf).append_to(rct);
        TensorAccessorArgs(*gqa_vr_buf).append_to(rct);
        TensorAccessorArgs(*lw.gqa_q_norm.buf).append_to(rct);
        TensorAccessorArgs(*lw.gqa_k_norm.buf).append_to(rct);
        TensorAccessorArgs(*cos_sin_rope_buf).append_to(rct);
        TensorAccessorArgs(*sq.gqa_k_cache[li]).append_to(rct);
        TensorAccessorArgs(*sq.gqa_v_cache[li]).append_to(rct);
        std::vector<uint32_t> wct = {0u};
        TensorAccessorArgs(*attn_out_buf).append_to(wct);
        auto rd = CreateKernel(prog, q4_kpath("bh_qwen4/ops/reader_gqa.cpp"), crs,
            DataMovementConfig{.processor = DataMovementProcessor::RISCV_0, .noc = NOC::NOC_0, .compile_args = rct});
        auto wr = CreateKernel(prog, q4_kpath("bh_qwen4/ops/writer_gqa.cpp"), crs,
            DataMovementConfig{.processor = DataMovementProcessor::RISCV_1, .noc = NOC::NOC_1, .compile_args = wct});
        auto cp = CreateKernel(prog, q4_kpath("bh_qwen4/ops/compute_gqa.cpp"), crs,
            ComputeConfig{.math_fidelity = MathFidelity::HiFi2, .compile_args = {0u}});
        for (uint32_t h = 0u; h < 16u; ++h) {
            SetRuntimeArgs(prog, rd, cores[h], {
                static_cast<uint32_t>(ctrl_buf->address()),
                static_cast<uint32_t>(gqa_qf_buf->address()),
                static_cast<uint32_t>(gqa_kr_buf->address()),
                static_cast<uint32_t>(gqa_vr_buf->address()),
                static_cast<uint32_t>(lw.gqa_q_norm.buf->address()),
                static_cast<uint32_t>(lw.gqa_k_norm.buf->address()),
                static_cast<uint32_t>(cos_sin_rope_buf->address()),
                static_cast<uint32_t>(sq.gqa_k_cache[li]->address()),
                static_cast<uint32_t>(sq.gqa_v_cache[li]->address()),
                h, static_cast<uint32_t>(max_ctx), mt_rt, past_arg, sync_addr
            });
            SetRuntimeArgs(prog, wr, cores[h], {static_cast<uint32_t>(attn_out_buf->address()), h, mt_rt});
            SetRuntimeArgs(prog, cp, cores[h], {mt_rt, past_arg, sync_addr});
        }
        distributed::MeshWorkload wl;
        wl.add_program(dev_range, std::move(prog));
        return wl;
    }

    distributed::MeshWorkload wl_gqa_kv_prep(
        const LayerWeights& lw,
        const SeqState& sq,
        int li,
        uint32_t mt_rt
    ) {
        Program prog = CreateProgram(*dev);
        uint32_t nkh = static_cast<uint32_t>(n_head_kv);
        uint32_t n_grp = std::min<uint32_t>(mt_rt, 16u);
        uint32_t tm_per = (mt_rt + n_grp - 1u) / n_grp;
        struct KvJob { CoreCoord c; uint32_t kh; uint32_t tm0; uint32_t cnt; };
        std::vector<KvJob> jobs;
        std::vector<CoreCoord> cores;
        uint32_t ci = 0u;
        for (uint32_t kh = 0u; kh < nkh; ++kh) {
            for (uint32_t g = 0u; g < n_grp; ++g) {
                uint32_t tm0 = g * tm_per;
                if (tm0 >= mt_rt) break;
                uint32_t cnt = std::min<uint32_t>(tm_per, mt_rt - tm0);
                CoreCoord c{ci % grid_size.x, ci / grid_size.x};
                ++ci;
                cores.push_back(c);
                jobs.push_back(KvJob{c, kh, tm0, cnt});
            }
        }
        CoreRangeSet crs = q4_crs_from_vec(cores);
        q4_add_cb(prog, crs, tt::CBIndex::c_0, 8u * Q4_TILE_BF16, Q4_TILE_BF16, tt::DataFormat::Float16_b);
        q4_add_cb(prog, crs, tt::CBIndex::c_1, 8u * Q4_TILE_BF16, Q4_TILE_BF16, tt::DataFormat::Float16_b);
        q4_add_cb(prog, crs, tt::CBIndex::c_2, 2u * Q4_TILE_BF16, Q4_TILE_BF16, tt::DataFormat::Float16_b);
        q4_add_cb(prog, crs, tt::CBIndex::c_3, Q4_TILE_BF16, Q4_TILE_BF16, tt::DataFormat::Float16_b);
        q4_add_cb(prog, crs, tt::CBIndex::c_10, sizeof(BhCtrlHeader), sizeof(BhCtrlHeader), tt::DataFormat::UInt32);
        q4_add_cb(prog, crs, tt::CBIndex::c_11, 64u, 64u, tt::DataFormat::UInt32);
        q4_add_cb(prog, crs, tt::CBIndex::c_12, 2u * Q4_TILE_BF16, Q4_TILE_BF16, tt::DataFormat::Float16_b);
        q4_add_cb(prog, crs, tt::CBIndex::c_13, 8u * Q4_TILE_BF16, Q4_TILE_BF16, tt::DataFormat::Float16_b);
        q4_add_cb(prog, crs, tt::CBIndex::c_16, 16u * Q4_TILE_BF16, Q4_TILE_BF16, tt::DataFormat::Float16_b);
        q4_add_cb(prog, crs, tt::CBIndex::c_29, Q4_TILE_BF16, Q4_TILE_BF16, tt::DataFormat::Float16_b);
        q4_add_cb(prog, crs, tt::CBIndex::c_30, Q4_TILE_BF16, Q4_TILE_BF16, tt::DataFormat::Float16_b);
        q4_add_cb(prog, crs, tt::CBIndex::c_31, 8u * Q4_TILE_BF16, Q4_TILE_BF16, tt::DataFormat::Float16_b);
        std::vector<uint32_t> rct = {2u};
        TensorAccessorArgs(*ctrl_buf).append_to(rct);
        TensorAccessorArgs(*gqa_kr_buf).append_to(rct);
        TensorAccessorArgs(*lw.gqa_k_norm.buf).append_to(rct);
        TensorAccessorArgs(*cos_sin_rope_buf).append_to(rct);
        std::vector<uint32_t> wct = {2u};
        TensorAccessorArgs(*ctrl_buf).append_to(wct);
        TensorAccessorArgs(*gqa_vr_buf).append_to(wct);
        TensorAccessorArgs(*gqa_k_rope_buf).append_to(wct);
        TensorAccessorArgs(*sq.gqa_k_cache[li]).append_to(wct);
        TensorAccessorArgs(*sq.gqa_v_cache[li]).append_to(wct);
        auto rd = CreateKernel(prog, q4_kpath("bh_qwen4/ops/reader_gqa.cpp"), crs,
            DataMovementConfig{.processor = DataMovementProcessor::RISCV_0, .noc = NOC::NOC_0, .compile_args = rct});
        auto wr = CreateKernel(prog, q4_kpath("bh_qwen4/ops/writer_gqa.cpp"), crs,
            DataMovementConfig{.processor = DataMovementProcessor::RISCV_1, .noc = NOC::NOC_1, .compile_args = wct});
        auto cp = CreateKernel(prog, q4_kpath("bh_qwen4/ops/compute_gqa.cpp"), crs,
            ComputeConfig{.math_fidelity = MathFidelity::HiFi2, .compile_args = {2u}});
        for (const auto& jb : jobs) {
            SetRuntimeArgs(prog, rd, jb.c, {
                static_cast<uint32_t>(ctrl_buf->address()),
                static_cast<uint32_t>(gqa_kr_buf->address()),
                static_cast<uint32_t>(lw.gqa_k_norm.buf->address()),
                static_cast<uint32_t>(cos_sin_rope_buf->address()),
                jb.kh, jb.tm0, jb.cnt, mt_rt
            });
            SetRuntimeArgs(prog, wr, jb.c, {
                static_cast<uint32_t>(ctrl_buf->address()),
                static_cast<uint32_t>(gqa_vr_buf->address()),
                static_cast<uint32_t>(gqa_k_rope_buf->address()),
                static_cast<uint32_t>(sq.gqa_k_cache[li]->address()),
                static_cast<uint32_t>(sq.gqa_v_cache[li]->address()),
                jb.kh, static_cast<uint32_t>(max_ctx), jb.tm0, jb.cnt, mt_rt
            });
            SetRuntimeArgs(prog, cp, jb.c, {jb.cnt});
        }
        distributed::MeshWorkload wl;
        wl.add_program(dev_range, std::move(prog));
        return wl;
    }

    distributed::MeshWorkload wl_gqa_flash_pf(
        const LayerWeights& lw,
        const SeqState& sq,
        int li,
        uint32_t mt_rt
    ) {
        Program prog = CreateProgram(*dev);
        uint32_t nh = static_cast<uint32_t>(n_head);
        uint32_t nkh = static_cast<uint32_t>(n_head_kv);
        uint32_t q_per_kv = nh / nkh;
        bool use_kv_mcast = (q_per_kv > 1u && grid_size.y >= q_per_kv && grid_size.x >= nkh);
        uint32_t max_grp = use_kv_mcast ? (grid_size.x / nkh) : ((grid_size.x * grid_size.y) / nh);
        if (max_grp > 8u) max_grp = 8u;
        uint32_t n_grp = std::min<uint32_t>(mt_rt, std::max<uint32_t>(1u, max_grp));
        struct GqaJob { CoreCoord c; uint32_t h; uint32_t g; uint32_t kh; uint32_t sub; };
        std::vector<GqaJob> jobs;
        std::vector<CoreCoord> cores, sender_cores, recv_cores;
        if (use_kv_mcast) {
            for (uint32_t kh = 0u; kh < nkh; ++kh) {
                for (uint32_t g = 0u; g < n_grp; ++g) {
                    uint32_t col = kh * n_grp + g;
                    for (uint32_t sub = 0u; sub < q_per_kv; ++sub) {
                        CoreCoord c{col, sub};
                        cores.push_back(c);
                        if (sub == 0u) sender_cores.push_back(c);
                        else recv_cores.push_back(c);
                        jobs.push_back(GqaJob{c, kh * q_per_kv + sub, g, kh, sub});
                    }
                }
            }
        } else {
            uint32_t ci = 0u;
            for (uint32_t h = 0u; h < nh; ++h) {
                for (uint32_t g = 0u; g < n_grp; ++g) {
                    CoreCoord c{ci % grid_size.x, ci / grid_size.x};
                    ++ci;
                    cores.push_back(c);
                    sender_cores.push_back(c);
                    jobs.push_back(GqaJob{c, h, g, h / q_per_kv, 0u});
                }
            }
        }
        CoreRangeSet crs = q4_crs_from_vec(cores);
        uint32_t sync_addr = static_cast<uint32_t>(sync_l1_buf->address());
        q4_add_cb(prog, crs, tt::CBIndex::c_0, 8u * Q4_TILE_BF16, Q4_TILE_BF16, tt::DataFormat::Float16_b);
        q4_add_cb(prog, crs, tt::CBIndex::c_1, 8u * Q4_TILE_BF16, Q4_TILE_BF16, tt::DataFormat::Float16_b);
        q4_add_cb(prog, crs, tt::CBIndex::c_2, 2u * Q4_TILE_BF16, Q4_TILE_BF16, tt::DataFormat::Float16_b);
        q4_add_cb(prog, crs, tt::CBIndex::c_3, Q4_TILE_BF16, Q4_TILE_BF16, tt::DataFormat::Float16_b);
        q4_add_cb(prog, crs, tt::CBIndex::c_4, Q4_TILE_BF16, Q4_TILE_BF16, tt::DataFormat::Float16_b);
        q4_add_cb(prog, crs, tt::CBIndex::c_5, 16u * Q4_TILE_BF16, Q4_TILE_BF16, tt::DataFormat::Float16_b);
        q4_add_cb(prog, crs, tt::CBIndex::c_6, 16u * Q4_TILE_BF16, Q4_TILE_BF16, tt::DataFormat::Float16_b);
        q4_add_cb(prog, crs, tt::CBIndex::c_7, 2u * Q4_TILE_BF16, Q4_TILE_BF16, tt::DataFormat::Float16_b);
        q4_add_cb(prog, crs, tt::CBIndex::c_8, 2u * Q4_TILE_BF16, Q4_TILE_BF16, tt::DataFormat::Float16_b);
        q4_add_cb(prog, crs, tt::CBIndex::c_9, 2u * Q4_TILE_BF16, Q4_TILE_BF16, tt::DataFormat::Float16_b);
        q4_add_cb(prog, crs, tt::CBIndex::c_10, sizeof(BhCtrlHeader), sizeof(BhCtrlHeader), tt::DataFormat::UInt32);
        q4_add_cb(prog, crs, tt::CBIndex::c_12, 2u * Q4_TILE_BF16, Q4_TILE_BF16, tt::DataFormat::Float16_b);
        q4_add_cb(prog, crs, tt::CBIndex::c_16, 8u * Q4_TILE_BF16, Q4_TILE_BF16, tt::DataFormat::Float16_b);
        q4_add_cb(prog, crs, tt::CBIndex::c_17, 4u * Q4_TILE_BF16, Q4_TILE_BF16, tt::DataFormat::Float16_b);
        q4_add_cb(prog, crs, tt::CBIndex::c_24, 8u * Q4_TILE_BF16, Q4_TILE_BF16, tt::DataFormat::Float16_b);
        q4_add_cb(prog, crs, tt::CBIndex::c_25, 8u * Q4_TILE_BF16, Q4_TILE_BF16, tt::DataFormat::Float16_b);
        q4_add_cb(prog, crs, tt::CBIndex::c_26, 2u * Q4_TILE_BF16, Q4_TILE_BF16, tt::DataFormat::Float16_b);
        q4_add_cb(prog, crs, tt::CBIndex::c_27, 2u * Q4_TILE_BF16, Q4_TILE_BF16, tt::DataFormat::Float16_b);
        q4_add_cb(prog, crs, tt::CBIndex::c_28, 4u * Q4_TILE_BF16, Q4_TILE_BF16, tt::DataFormat::Float16_b);
        q4_add_cb(prog, crs, tt::CBIndex::c_29, 2u * Q4_TILE_BF16, Q4_TILE_BF16, tt::DataFormat::Float16_b);
        q4_add_cb(prog, crs, tt::CBIndex::c_30, 2u * Q4_TILE_BF16, Q4_TILE_BF16, tt::DataFormat::Float16_b);
        q4_add_cb(prog, crs, tt::CBIndex::c_31, 8u * Q4_TILE_BF16, Q4_TILE_BF16, tt::DataFormat::Float16_b);
        uint32_t sender_sem = CreateSemaphore(prog, crs, 0u);
        uint32_t recv_sem = CreateSemaphore(prog, crs, 0u);
        uint32_t valid_sem = CreateSemaphore(prog, crs, 1u);
        std::vector<uint32_t> rct_s = {3u, use_kv_mcast ? 1u : 0u};
        TensorAccessorArgs(*ctrl_buf).append_to(rct_s);
        TensorAccessorArgs(*gqa_qf_buf).append_to(rct_s);
        TensorAccessorArgs(*gqa_k_rope_buf).append_to(rct_s);
        TensorAccessorArgs(*gqa_vr_buf).append_to(rct_s);
        TensorAccessorArgs(*lw.gqa_q_norm.buf).append_to(rct_s);
        TensorAccessorArgs(*cos_sin_rope_buf).append_to(rct_s);
        TensorAccessorArgs(*sq.gqa_k_cache[li]).append_to(rct_s);
        TensorAccessorArgs(*sq.gqa_v_cache[li]).append_to(rct_s);
        std::vector<uint32_t> rct_r = {3u, 2u};
        TensorAccessorArgs(*ctrl_buf).append_to(rct_r);
        TensorAccessorArgs(*gqa_qf_buf).append_to(rct_r);
        TensorAccessorArgs(*gqa_k_rope_buf).append_to(rct_r);
        TensorAccessorArgs(*gqa_vr_buf).append_to(rct_r);
        TensorAccessorArgs(*lw.gqa_q_norm.buf).append_to(rct_r);
        TensorAccessorArgs(*cos_sin_rope_buf).append_to(rct_r);
        TensorAccessorArgs(*sq.gqa_k_cache[li]).append_to(rct_r);
        TensorAccessorArgs(*sq.gqa_v_cache[li]).append_to(rct_r);
        std::vector<uint32_t> wct = {3u};
        TensorAccessorArgs(*attn_out_buf).append_to(wct);
        auto rd_s = CreateKernel(prog, q4_kpath("bh_qwen4/ops/reader_gqa.cpp"), q4_crs_from_vec(sender_cores),
            DataMovementConfig{.processor = DataMovementProcessor::RISCV_0, .noc = NOC::NOC_0, .compile_args = rct_s});
        KernelHandle rd_r = 0;
        if (!recv_cores.empty()) {
            rd_r = CreateKernel(prog, q4_kpath("bh_qwen4/ops/reader_gqa.cpp"), q4_crs_from_vec(recv_cores),
                DataMovementConfig{.processor = DataMovementProcessor::RISCV_0, .noc = NOC::NOC_0, .compile_args = rct_r});
        }
        auto wr = CreateKernel(prog, q4_kpath("bh_qwen4/ops/writer_gqa.cpp"), crs,
            DataMovementConfig{.processor = DataMovementProcessor::RISCV_1, .noc = NOC::NOC_1, .compile_args = wct});
        auto cp = CreateKernel(prog, q4_kpath("bh_qwen4/ops/compute_gqa.cpp"), crs,
            ComputeConfig{.math_fidelity = MathFidelity::HiFi2, .compile_args = {3u}});
        for (const auto& jb : jobs) {
            uint32_t mx0 = 0u, my0 = 0u, mx1 = 0u, my1 = 0u, n_dests = 0u;
            CoreCoord s_phys{0, 0};
            if (use_kv_mcast) {
                uint32_t col = jb.kh * n_grp + jb.g;
                s_phys = dev->worker_core_from_logical_core({col, 0u});
                CoreCoord p0 = dev->worker_core_from_logical_core({col, 1u});
                CoreCoord p1 = dev->worker_core_from_logical_core({col, q_per_kv - 1u});
                mx0 = static_cast<uint32_t>(std::min(p0.x, p1.x));
                my0 = static_cast<uint32_t>(std::min(p0.y, p1.y));
                mx1 = static_cast<uint32_t>(std::max(p0.x, p1.x));
                my1 = static_cast<uint32_t>(std::max(p0.y, p1.y));
                n_dests = q_per_kv - 1u;
            }
            std::vector<uint32_t> r_rt = {
                static_cast<uint32_t>(ctrl_buf->address()),
                static_cast<uint32_t>(gqa_qf_buf->address()),
                static_cast<uint32_t>(gqa_k_rope_buf->address()),
                static_cast<uint32_t>(gqa_vr_buf->address()),
                static_cast<uint32_t>(lw.gqa_q_norm.buf->address()),
                static_cast<uint32_t>(cos_sin_rope_buf->address()),
                static_cast<uint32_t>(sq.gqa_k_cache[li]->address()),
                static_cast<uint32_t>(sq.gqa_v_cache[li]->address()),
                jb.h, static_cast<uint32_t>(max_ctx), jb.g, n_grp, mt_rt, sync_addr,
                mx0, my0, mx1, my1, n_dests,
                static_cast<uint32_t>(s_phys.x),
                static_cast<uint32_t>(s_phys.y),
                sender_sem, recv_sem, valid_sem
            };
            SetRuntimeArgs(prog, (use_kv_mcast && jb.sub > 0u) ? rd_r : rd_s, jb.c, r_rt);
            SetRuntimeArgs(prog, wr, jb.c, {static_cast<uint32_t>(attn_out_buf->address()), jb.h, jb.g, n_grp, mt_rt});
            SetRuntimeArgs(prog, cp, jb.c, {jb.g, n_grp, mt_rt, sync_addr});
        }
        distributed::MeshWorkload wl;
        wl.add_program(dev_range, std::move(prog));
        return wl;
    }

    distributed::MeshWorkload wl_gqa_commit(const SeqState& sq, int li) {
        Program prog = CreateProgram(*dev);
        std::vector<CoreCoord> cores;
        uint32_t nkh = static_cast<uint32_t>(n_head_kv);
        for (uint32_t kh = 0u; kh < nkh; ++kh) {
            cores.push_back(CoreCoord{kh % grid_size.x, kh / grid_size.x});
        }
        CoreRangeSet crs = q4_crs_from_vec(cores);
        q4_add_cb(prog, crs, tt::CBIndex::c_0, sizeof(BhCtrlHeader), sizeof(BhCtrlHeader), tt::DataFormat::UInt32);
        q4_add_cb(prog, crs, tt::CBIndex::c_1, Q4_TILE_BF16, Q4_TILE_BF16, tt::DataFormat::Float16_b);
        q4_add_cb(prog, crs, tt::CBIndex::c_2, Q4_TILE_BF16, Q4_TILE_BF16, tt::DataFormat::Float16_b);
        std::vector<uint32_t> rct = {1u};
        TensorAccessorArgs(*ctrl_buf).append_to(rct);
        TensorAccessorArgs(*sq.gqa_k_cache[li]).append_to(rct);
        TensorAccessorArgs(*sq.gqa_v_cache[li]).append_to(rct);
        auto rd = CreateKernel(prog, q4_kpath("bh_qwen4/ops/reader_gqa.cpp"), crs,
            DataMovementConfig{.processor = DataMovementProcessor::RISCV_0, .noc = NOC::NOC_0, .compile_args = rct});
        for (uint32_t kh = 0u; kh < nkh; ++kh) {
            SetRuntimeArgs(prog, rd, cores[kh], {
                static_cast<uint32_t>(ctrl_buf->address()),
                static_cast<uint32_t>(sq.gqa_k_cache[li]->address()),
                static_cast<uint32_t>(sq.gqa_v_cache[li]->address()),
                kh, 1u, static_cast<uint32_t>(max_ctx)
            });
        }
        distributed::MeshWorkload wl;
        wl.add_program(dev_range, std::move(prog));
        return wl;
    }

    distributed::MeshWorkload wl_ds_conv(
        const std::shared_ptr<distributed::MeshBuffer>& hid,
        const std::shared_ptr<distributed::MeshBuffer>& dyn,
        const std::shared_ptr<distributed::MeshBuffer>& base,
        const std::shared_ptr<distributed::MeshBuffer>& x,
        const std::shared_ptr<distributed::MeshBuffer>& out,
        uint32_t block_size,
        uint32_t group_size,
        uint32_t side,
        uint32_t add_mode,
        uint32_t n_tiles,
        uint32_t b_total
    ) {
        Program prog = CreateProgram(*dev);
        auto [nc, all_cores, g1, g2, w1, w2] = split_work_to_cores(grid_size, n_tiles);
        (void)nc;
        q4_add_cb(prog, all_cores, tt::CBIndex::c_0, 2u * Q4_TILE_BF16, Q4_TILE_BF16, tt::DataFormat::Float16_b);
        q4_add_cb(prog, all_cores, tt::CBIndex::c_1, 2u * Q4_TILE_BF16, Q4_TILE_BF16, tt::DataFormat::Float16_b);
        q4_add_cb(prog, all_cores, tt::CBIndex::c_2, 2u * Q4_TILE_BF16, Q4_TILE_BF16, tt::DataFormat::Float16_b);
        q4_add_cb(prog, all_cores, tt::CBIndex::c_3, 2u * Q4_TILE_BF16, Q4_TILE_BF16, tt::DataFormat::Float16_b);
        q4_add_cb(prog, all_cores, tt::CBIndex::c_4, 2u * Q4_TILE_BF16, Q4_TILE_BF16, tt::DataFormat::Float16_b);
        q4_add_cb(prog, all_cores, tt::CBIndex::c_5, 2u * Q4_TILE_BF16, Q4_TILE_BF16, tt::DataFormat::Float16_b);
        q4_add_cb(prog, all_cores, tt::CBIndex::c_6, 2u * Q4_TILE_BF16, Q4_TILE_BF16, tt::DataFormat::Float16_b);
        q4_add_cb(prog, all_cores, tt::CBIndex::c_7, 2u * Q4_TILE_BF16, Q4_TILE_BF16, tt::DataFormat::Float16_b);
        q4_add_cb(prog, all_cores, tt::CBIndex::c_8, Q4_TILE_BF16, Q4_TILE_BF16, tt::DataFormat::Float16_b);
        q4_add_cb(prog, all_cores, tt::CBIndex::c_16, 2u * Q4_TILE_BF16, Q4_TILE_BF16, tt::DataFormat::Float16_b);
        q4_add_cb(prog, all_cores, tt::CBIndex::c_24, 2u * Q4_TILE_BF16, Q4_TILE_BF16, tt::DataFormat::Float16_b);
        q4_add_cb(prog, all_cores, tt::CBIndex::c_25, 4u * Q4_TILE_BF16, Q4_TILE_BF16, tt::DataFormat::Float16_b);
        q4_add_cb(prog, all_cores, tt::CBIndex::c_26, Q4_TILE_BF16, Q4_TILE_BF16, tt::DataFormat::Float16_b);
        q4_add_cb(prog, all_cores, tt::CBIndex::c_27, Q4_TILE_BF16, Q4_TILE_BF16, tt::DataFormat::Float16_b);
        std::vector<uint32_t> rct = {0u, add_mode, n_tiles};
        TensorAccessorArgs(*hid).append_to(rct);
        TensorAccessorArgs(*dyn).append_to(rct);
        TensorAccessorArgs(*base).append_to(rct);
        TensorAccessorArgs(*x).append_to(rct);
        std::vector<uint32_t> wct = {0u, add_mode, n_tiles};
        TensorAccessorArgs(*out).append_to(wct);
        auto rd = CreateKernel(prog, q4_kpath("bh_qwen4/ops/reader_ds_ops.cpp"), all_cores,
            DataMovementConfig{.processor = DataMovementProcessor::RISCV_0, .noc = NOC::NOC_0, .compile_args = rct});
        auto wr = CreateKernel(prog, q4_kpath("bh_qwen4/ops/writer_ds_ops.cpp"), all_cores,
            DataMovementConfig{.processor = DataMovementProcessor::RISCV_1, .noc = NOC::NOC_1, .compile_args = wct});
        auto cp = CreateKernel(prog, q4_kpath("bh_qwen4/ops/compute_ds_ops.cpp"), all_cores,
            ComputeConfig{.math_fidelity = MathFidelity::HiFi2, .compile_args = {0u, add_mode}});
        uint32_t off = 0u;
        for (const auto& [ranges, wpc] : {std::make_pair(g1, w1), std::make_pair(g2, w2)}) {
            if (!wpc) continue;
            for (const auto& r : ranges.ranges()) {
                for (const auto& c : r) {
                    SetRuntimeArgs(prog, rd, c, {
                        static_cast<uint32_t>(hid->address()),
                        static_cast<uint32_t>(dyn->address()),
                        static_cast<uint32_t>(base->address()),
                        static_cast<uint32_t>(x->address()),
                        block_size, group_size, side, off, wpc, b_total
                    });
                    SetRuntimeArgs(prog, wr, c, {static_cast<uint32_t>(out->address()), off, wpc});
                    SetRuntimeArgs(prog, cp, c, {wpc});
                    off += wpc;
                }
            }
        }
        distributed::MeshWorkload wl;
        wl.add_program(dev_range, std::move(prog));
        return wl;
    }

    distributed::MeshWorkload wl_ds_attn(
        const std::shared_ptr<distributed::MeshBuffer>& q,
        const std::shared_ptr<distributed::MeshBuffer>& kr,
        const std::shared_ptr<distributed::MeshBuffer>& vr,
        const std::shared_ptr<distributed::MeshBuffer>& kb,
        const std::shared_ptr<distributed::MeshBuffer>& vb,
        const std::shared_ptr<distributed::MeshBuffer>& out,
        uint32_t ring_len,
        uint32_t k_len
    ) {
        uint32_t nh = static_cast<uint32_t>(n_head);
        uint32_t n_ring_blks = (ring_len == 0xFFFFFFFFu)
            ? Q4_DS_RING_TILES
            : ((std::min(ring_len, Q4_DS_RING_CAP) + 31u) >> 5);
        Program prog = CreateProgram(*dev);
        std::vector<CoreCoord> cores;
        for (uint32_t h = 0u; h < nh; ++h) {
            cores.push_back(CoreCoord{h % grid_size.x, h / grid_size.x});
        }
        CoreRangeSet crs = q4_crs_from_vec(cores);
        uint32_t sync_addr = static_cast<uint32_t>(sync_l1_buf->address());
        q4_add_cb(prog, crs, tt::CBIndex::c_0, ds_d_tiles * Q4_TILE_BF16, Q4_TILE_BF16, tt::DataFormat::Float16_b);
        q4_add_cb(prog, crs, tt::CBIndex::c_1, 2u * ds_d_tiles * Q4_TILE_BF16, Q4_TILE_BF16, tt::DataFormat::Float16_b);
        q4_add_cb(prog, crs, tt::CBIndex::c_2, 2u * ds_d_tiles * Q4_TILE_BF16, Q4_TILE_BF16, tt::DataFormat::Float16_b);
        q4_add_cb(prog, crs, tt::CBIndex::c_3, Q4_TILE_BF16, Q4_TILE_BF16, tt::DataFormat::Float16_b);
        q4_add_cb(prog, crs, tt::CBIndex::c_4, 2u * Q4_TILE_BF16, Q4_TILE_BF16, tt::DataFormat::Float16_b);
        q4_add_cb(prog, crs, tt::CBIndex::c_5, 2u * Q4_TILE_BF16, Q4_TILE_BF16, tt::DataFormat::Float16_b);
        q4_add_cb(prog, crs, tt::CBIndex::c_6, 2u * Q4_TILE_BF16, Q4_TILE_BF16, tt::DataFormat::Float16_b);
        q4_add_cb(prog, crs, tt::CBIndex::c_7, sizeof(BhCtrlHeader), sizeof(BhCtrlHeader), tt::DataFormat::UInt32);
        q4_add_cb(prog, crs, tt::CBIndex::c_16, ds_d_tiles * Q4_TILE_BF16, Q4_TILE_BF16, tt::DataFormat::Float16_b);
        q4_add_cb(prog, crs, tt::CBIndex::c_17, 2u * Q4_TILE_BF16, Q4_TILE_BF16, tt::DataFormat::Float16_b);
        q4_add_cb(prog, crs, tt::CBIndex::c_24, 2u * ds_d_tiles * Q4_TILE_BF16, Q4_TILE_BF16, tt::DataFormat::Float16_b);
        q4_add_cb(prog, crs, tt::CBIndex::c_25, 2u * Q4_TILE_BF16, Q4_TILE_BF16, tt::DataFormat::Float16_b);
        q4_add_cb(prog, crs, tt::CBIndex::c_26, 2u * Q4_TILE_BF16, Q4_TILE_BF16, tt::DataFormat::Float16_b);
        q4_add_cb(prog, crs, tt::CBIndex::c_27, 2u * Q4_TILE_BF16, Q4_TILE_BF16, tt::DataFormat::Float16_b);
        q4_add_cb(prog, crs, tt::CBIndex::c_28, ds_d_tiles * Q4_TILE_BF16, Q4_TILE_BF16, tt::DataFormat::Float16_b);
        q4_add_cb(prog, crs, tt::CBIndex::c_29, ds_d_tiles * Q4_TILE_BF16, Q4_TILE_BF16, tt::DataFormat::Float16_b);
        std::vector<uint32_t> rct = {1u, ds_d_tiles};
        TensorAccessorArgs(*q).append_to(rct);
        TensorAccessorArgs(*kr).append_to(rct);
        TensorAccessorArgs(*vr).append_to(rct);
        TensorAccessorArgs(*kb).append_to(rct);
        TensorAccessorArgs(*vb).append_to(rct);
        TensorAccessorArgs(*ctrl_buf).append_to(rct);
        std::vector<uint32_t> wct = {1u, ds_d_tiles};
        TensorAccessorArgs(*out).append_to(wct);
        auto rd = CreateKernel(prog, q4_kpath("bh_qwen4/ops/reader_ds_ops.cpp"), crs,
            DataMovementConfig{.processor = DataMovementProcessor::RISCV_0, .noc = NOC::NOC_0, .compile_args = rct});
        auto wr = CreateKernel(prog, q4_kpath("bh_qwen4/ops/writer_ds_ops.cpp"), crs,
            DataMovementConfig{.processor = DataMovementProcessor::RISCV_1, .noc = NOC::NOC_1, .compile_args = wct});
        auto cp = CreateKernel(prog, q4_kpath("bh_qwen4/ops/compute_ds_ops.cpp"), crs,
            ComputeConfig{.math_fidelity = MathFidelity::HiFi2, .compile_args = {1u, ds_d_tiles}});
        for (uint32_t h = 0u; h < nh; ++h) {
            SetRuntimeArgs(prog, rd, cores[h], {
                static_cast<uint32_t>(q->address()),
                static_cast<uint32_t>(kr->address()),
                static_cast<uint32_t>(vr->address()),
                static_cast<uint32_t>(kb->address()),
                static_cast<uint32_t>(vb->address()),
                h, ring_len, Q4_DS_RING_TILES, k_len, 1u,
                static_cast<uint32_t>(ctrl_buf->address()),
                sync_addr
            });
            SetRuntimeArgs(prog, wr, cores[h], {static_cast<uint32_t>(out->address()), h});
            SetRuntimeArgs(prog, cp, cores[h], {n_ring_blks, sync_addr});
        }
        distributed::MeshWorkload wl;
        wl.add_program(dev_range, std::move(prog));
        return wl;
    }

    distributed::MeshWorkload wl_ds_capture(
        const std::shared_ptr<distributed::MeshBuffer>& src,
        const std::shared_ptr<distributed::MeshBuffer>& dst,
        uint32_t tap_idx,
        uint32_t n_taps,
        uint32_t n_tiles,
        uint32_t use_prev_path,
        uint32_t src_mt
    ) {
        Program prog = CreateProgram(*dev);
        auto [nc, all_cores, g1, g2, w1, w2] = split_work_to_cores(grid_size, n_tiles);
        (void)nc;
        q4_add_cb(prog, all_cores, tt::CBIndex::c_0, sizeof(BhCtrlHeader), sizeof(BhCtrlHeader), tt::DataFormat::UInt32);
        q4_add_cb(prog, all_cores, tt::CBIndex::c_1, Q4_TILE_BF16, Q4_TILE_BF16, tt::DataFormat::Float16_b);
        std::vector<uint32_t> rct = {2u};
        TensorAccessorArgs(*ctrl_buf).append_to(rct);
        TensorAccessorArgs(*src).append_to(rct);
        TensorAccessorArgs(*dst).append_to(rct);
        auto rd = CreateKernel(prog, q4_kpath("bh_qwen4/ops/reader_ds_ops.cpp"), all_cores,
            DataMovementConfig{.processor = DataMovementProcessor::RISCV_0, .noc = NOC::NOC_0, .compile_args = rct});
        uint32_t off = 0u;
        for (const auto& [ranges, wpc] : {std::make_pair(g1, w1), std::make_pair(g2, w2)}) {
            if (!wpc) continue;
            for (const auto& r : ranges.ranges()) {
                for (const auto& c : r) {
                    SetRuntimeArgs(prog, rd, c, {
                        static_cast<uint32_t>(ctrl_buf->address()),
                        static_cast<uint32_t>(src->address()),
                        static_cast<uint32_t>(dst->address()),
                        tap_idx, n_taps, n_tiles, Q4_DS_RING_TILES, off, wpc, use_prev_path, src_mt
                    });
                    off += wpc;
                }
            }
        }
        distributed::MeshWorkload wl;
        wl.add_program(dev_range, std::move(prog));
        return wl;
    }

    distributed::MeshWorkload wl_ds_rope(
        const std::shared_ptr<distributed::MeshBuffer>& x,
        const std::shared_ptr<distributed::MeshBuffer>& out,
        uint32_t n_heads,
        uint32_t use_prev_path
    ) {
        Program prog = CreateProgram(*dev);
        std::vector<CoreCoord> cores;
        for (uint32_t h = 0u; h < n_heads; ++h) {
            cores.push_back(CoreCoord{h % grid_size.x, h / grid_size.x});
        }
        CoreRangeSet crs = q4_crs_from_vec(cores);
        q4_add_cb(prog, crs, tt::CBIndex::c_0, 4u * Q4_TILE_BF16, Q4_TILE_BF16, tt::DataFormat::Float16_b);
        q4_add_cb(prog, crs, tt::CBIndex::c_1, 4u * Q4_TILE_BF16, Q4_TILE_BF16, tt::DataFormat::Float16_b);
        q4_add_cb(prog, crs, tt::CBIndex::c_2, sizeof(BhCtrlHeader), sizeof(BhCtrlHeader), tt::DataFormat::UInt32);
        q4_add_cb(prog, crs, tt::CBIndex::c_3, 4u * Q4_TILE_BF16, Q4_TILE_BF16, tt::DataFormat::Float16_b);
        q4_add_cb(prog, crs, tt::CBIndex::c_16, 4u * Q4_TILE_BF16, Q4_TILE_BF16, tt::DataFormat::Float16_b);
        q4_add_cb(prog, crs, tt::CBIndex::c_24, Q4_TILE_BF16, Q4_TILE_BF16, tt::DataFormat::Float16_b);
        q4_add_cb(prog, crs, tt::CBIndex::c_25, Q4_TILE_BF16, Q4_TILE_BF16, tt::DataFormat::Float16_b);
        std::vector<uint32_t> rct = {3u};
        TensorAccessorArgs(*ctrl_buf).append_to(rct);
        TensorAccessorArgs(*x).append_to(rct);
        TensorAccessorArgs(*ds_cos_sin_rope_buf).append_to(rct);
        std::vector<uint32_t> wct = {3u};
        TensorAccessorArgs(*out).append_to(wct);
        auto rd = CreateKernel(prog, q4_kpath("bh_qwen4/ops/reader_ds_ops.cpp"), crs,
            DataMovementConfig{.processor = DataMovementProcessor::RISCV_0, .noc = NOC::NOC_0, .compile_args = rct});
        auto wr = CreateKernel(prog, q4_kpath("bh_qwen4/ops/writer_ds_ops.cpp"), crs,
            DataMovementConfig{.processor = DataMovementProcessor::RISCV_1, .noc = NOC::NOC_1, .compile_args = wct});
        auto cp = CreateKernel(prog, q4_kpath("bh_qwen4/ops/compute_ds_ops.cpp"), crs,
            ComputeConfig{.math_fidelity = MathFidelity::HiFi2, .compile_args = {3u}});
        for (uint32_t h = 0u; h < n_heads; ++h) {
            SetRuntimeArgs(prog, rd, cores[h], {
                static_cast<uint32_t>(ctrl_buf->address()),
                static_cast<uint32_t>(x->address()),
                static_cast<uint32_t>(ds_cos_sin_rope_buf->address()),
                h, use_prev_path, static_cast<uint32_t>(max_ctx)
            });
            SetRuntimeArgs(prog, wr, cores[h], {static_cast<uint32_t>(out->address()), h});
            SetRuntimeArgs(prog, cp, cores[h], {});
        }
        distributed::MeshWorkload wl;
        wl.add_program(dev_range, std::move(prog));
        return wl;
    }

    distributed::MeshWorkload wl_ds_copy(
        const std::shared_ptr<distributed::MeshBuffer>& src,
        const std::shared_ptr<distributed::MeshBuffer>& dst,
        uint32_t n_tiles
    ) {
        Program prog = CreateProgram(*dev);
        auto [nc, all_cores, g1, g2, w1, w2] = split_work_to_cores(grid_size, n_tiles);
        (void)nc;
        q4_add_cb(prog, all_cores, tt::CBIndex::c_0, Q4_TILE_BF16, Q4_TILE_BF16, tt::DataFormat::Float16_b);
        std::vector<uint32_t> rct = {4u};
        TensorAccessorArgs(*src).append_to(rct);
        TensorAccessorArgs(*dst).append_to(rct);
        auto rd = CreateKernel(prog, q4_kpath("bh_qwen4/ops/reader_ds_ops.cpp"), all_cores,
            DataMovementConfig{.processor = DataMovementProcessor::RISCV_0, .noc = NOC::NOC_0, .compile_args = rct});
        uint32_t off = 0u;
        for (const auto& [ranges, wpc] : {std::make_pair(g1, w1), std::make_pair(g2, w2)}) {
            if (!wpc) continue;
            for (const auto& r : ranges.ranges()) {
                for (const auto& c : r) {
                    SetRuntimeArgs(prog, rd, c, {
                        static_cast<uint32_t>(src->address()),
                        static_cast<uint32_t>(dst->address()),
                        off, wpc
                    });
                    off += wpc;
                }
            }
        }
        distributed::MeshWorkload wl;
        wl.add_program(dev_range, std::move(prog));
        return wl;
    }

    distributed::MeshWorkload wl_extract_last_row(
        const std::shared_ptr<distributed::MeshBuffer>& src,
        const std::shared_ptr<distributed::MeshBuffer>& dst,
        uint32_t n_tiles
    ) {
        Program prog = CreateProgram(*dev);
        auto [nc, all_cores, g1, g2, w1, w2] = split_work_to_cores(grid_size, n_tiles);
        (void)nc;
        q4_add_cb(prog, all_cores, tt::CBIndex::c_0, sizeof(BhCtrlHeader), sizeof(BhCtrlHeader), tt::DataFormat::UInt32);
        q4_add_cb(prog, all_cores, tt::CBIndex::c_1, Q4_TILE_BF16, Q4_TILE_BF16, tt::DataFormat::Float16_b);
        q4_add_cb(prog, all_cores, tt::CBIndex::c_2, Q4_TILE_BF16, Q4_TILE_BF16, tt::DataFormat::Float16_b);
        std::vector<uint32_t> rct = {5u};
        TensorAccessorArgs(*ctrl_buf).append_to(rct);
        TensorAccessorArgs(*src).append_to(rct);
        TensorAccessorArgs(*dst).append_to(rct);
        auto rd = CreateKernel(prog, q4_kpath("bh_qwen4/ops/reader_ds_ops.cpp"), all_cores,
            DataMovementConfig{.processor = DataMovementProcessor::RISCV_0, .noc = NOC::NOC_0, .compile_args = rct});
        uint32_t off = 0u;
        for (const auto& [ranges, wpc] : {std::make_pair(g1, w1), std::make_pair(g2, w2)}) {
            if (!wpc) continue;
            for (const auto& r : ranges.ranges()) {
                for (const auto& c : r) {
                    SetRuntimeArgs(prog, rd, c, {
                        static_cast<uint32_t>(ctrl_buf->address()),
                        static_cast<uint32_t>(src->address()),
                        static_cast<uint32_t>(dst->address()),
                        off, wpc, n_tiles
                    });
                    off += wpc;
                }
            }
        }
        distributed::MeshWorkload wl;
        wl.add_program(dev_range, std::move(prog));
        return wl;
    }

    distributed::MeshWorkload wl_ds_ring_slice(
        const std::shared_ptr<distributed::MeshBuffer>& ring,
        const std::shared_ptr<distributed::MeshBuffer>& dst,
        uint32_t tap_idx,
        uint32_t n_tiles
    ) {
        Program prog = CreateProgram(*dev);
        auto [nc, all_cores, g1, g2, w1, w2] = split_work_to_cores(grid_size, n_tiles);
        (void)nc;
        q4_add_cb(prog, all_cores, tt::CBIndex::c_0, sizeof(BhCtrlHeader), sizeof(BhCtrlHeader), tt::DataFormat::UInt32);
        q4_add_cb(prog, all_cores, tt::CBIndex::c_1, Q4_TILE_BF16, Q4_TILE_BF16, tt::DataFormat::Float16_b);
        std::vector<uint32_t> rct = {6u};
        TensorAccessorArgs(*ctrl_buf).append_to(rct);
        TensorAccessorArgs(*ring).append_to(rct);
        TensorAccessorArgs(*dst).append_to(rct);
        auto rd = CreateKernel(prog, q4_kpath("bh_qwen4/ops/reader_ds_ops.cpp"), all_cores,
            DataMovementConfig{.processor = DataMovementProcessor::RISCV_0, .noc = NOC::NOC_0, .compile_args = rct});
        uint32_t off = 0u;
        for (const auto& [ranges, wpc] : {std::make_pair(g1, w1), std::make_pair(g2, w2)}) {
            if (!wpc) continue;
            for (const auto& r : ranges.ranges()) {
                for (const auto& c : r) {
                    SetRuntimeArgs(prog, rd, c, {
                        static_cast<uint32_t>(ctrl_buf->address()),
                        static_cast<uint32_t>(ring->address()),
                        static_cast<uint32_t>(dst->address()),
                        tap_idx, Q4_DS_RING_TILES, n_tiles, off, wpc
                    });
                    off += wpc;
                }
            }
        }
        distributed::MeshWorkload wl;
        wl.add_program(dev_range, std::move(prog));
        return wl;
    }

    void append_ds_kv_project(
        std::vector<distributed::MeshWorkload>& out,
        const SeqState& sq,
        const std::vector<std::shared_ptr<distributed::MeshBuffer>>& tap_srcs,
        uint32_t use_prev_path
    ) {
        if (!has_dstreamer || ds_n_layers <= 0 || !ds_fc.loaded || !ds_hid_norm.loaded) return;
        uint32_t et = embd_tiles();
        uint32_t ntaps = static_cast<uint32_t>(tap_srcs.size());
        std::shared_ptr<distributed::MeshBuffer> fc_dst = ds_fc_a_buf;
        for (uint32_t ti = 0u; ti < ntaps; ++ti) {
            std::shared_ptr<distributed::MeshBuffer> res = (ti > 0u) ? fc_dst : nullptr;
            std::shared_ptr<distributed::MeshBuffer> next_dst = (fc_dst == ds_fc_a_buf) ? ds_fc_b_buf : ds_fc_a_buf;
            if (ti == 0u) next_dst = ds_fc_a_buf;
            out.push_back(wl_mm_bank(tap_srcs[ti], ds_fc, next_dst, res, et, ti * et * et, et));
            fc_dst = next_dst;
        }
        out.push_back(wl_hc_norm(fc_dst, ds_hid_norm.buf, ds_fc_norm_buf, 1u, et, 1u));
        uint32_t d_kv_tiles = static_cast<uint32_t>(n_head_kv) * ds_d_tiles;
        for (int dl = 0; dl < ds_n_layers; ++dl) {
            const auto& d = ds_layers[dl];
            out.push_back(wl_mm_bank(ds_fc_norm_buf, d.k, ds_k_tmp_buf, nullptr, 0u, 0u, 0u));
            auto k_src = ds_k_tmp_buf;
            if (d.k_norm_rep) {
                out.push_back(wl_hc_norm(ds_k_tmp_buf, d.k_norm_rep, ds_k_normed_buf, static_cast<uint32_t>(n_head_kv), ds_d_tiles, 1u));
                k_src = ds_k_normed_buf;
            }
            if (ds_cos_sin_rope_buf && ds_k_rope_buf) {
                out.push_back(wl_ds_rope(k_src, ds_k_rope_buf, static_cast<uint32_t>(n_head_kv), use_prev_path));
                k_src = ds_k_rope_buf;
            }
            out.push_back(wl_ds_capture(k_src, sq.ds_k_ring[dl], 0u, 1u, d_kv_tiles, use_prev_path, 1u));
            out.push_back(wl_mm_bank(ds_fc_norm_buf, d.v, ds_v_tmp_buf, nullptr, 0u, 0u, 0u));
            out.push_back(wl_ds_capture(ds_v_tmp_buf, sq.ds_v_ring[dl], 0u, 1u, d_kv_tiles, use_prev_path, 1u));
        }
    }

    std::vector<distributed::MeshWorkload> build_forward_workloads(
        int seq_id,
        uint32_t mt,
        uint32_t m_tokens_rt,
        uint32_t is_tree,
        uint32_t n_past_blks_rt,
        bool save_tree_buffers,
        bool capture_taps,
        bool update_ds_kv,
        bool run_lmhead_inline
    ) {
        std::vector<distributed::MeshWorkload> out;
        auto& sq = seqs[seq_id];
        uint32_t et = embd_tiles();
        uint32_t hcm = static_cast<uint32_t>(hc_mult);
        float inv_m = 1.0f / static_cast<float>(hc_mult);
        float inv_m_zero_sig = 2.0f / static_cast<float>(hc_mult);
        uint32_t m_override = (m_tokens_rt == 1u && !is_tree) ? 1u : 0u;
        out.push_back(wl_embed_hc(ctrl_buf, tok_embd_buf, cur_buf, streams_a, m_override));

        std::shared_ptr<distributed::MeshBuffer> st_cur = streams_a;
        std::shared_ptr<distributed::MeshBuffer> st_nxt = streams_b;
        std::vector<std::shared_ptr<distributed::MeshBuffer>> captured_single;
        if (update_ds_kv && mt == 1u && has_dstreamer) {
            captured_single.resize(tap_layers.size());
        }

        for (int li = 0; li < n_layers; ++li) {
            const auto& lw = layers[li];
            out.push_back(wl_hc_norm(st_cur, lw.hc_attn_norm.buf, norm_buf, hcm, et, mt));
            if (mt == 1u) {
                out.push_back(wl_mm_bank_hc_act(norm_buf, lw.hc_attn_down, hc_act_buf, ig_buf));
            } else {
                out.push_back(wl_dense(norm_buf, lw.hc_attn_down, hc_down_buf, mt));
                out.push_back(wl_hc_act(hc_down_buf, hc_act_buf, ig_buf, mt));
            }
            out.push_back(wl_dense(hc_act_buf, lw.hc_attn_up, hc_mix_buf, mt));
            out.push_back(wl_hc_mix(norm_buf, hc_mix_buf, cur_buf, hcm, et, mt, inv_m));

            if (has_dstreamer) {
                auto tit = layer_to_tap.find(li);
                if (tit != layer_to_tap.end()) {
                    int ti = tit->second;
                    if (capture_taps) {
                        out.push_back(wl_ds_capture(cur_buf, sq.ds_tap_ring, static_cast<uint32_t>(ti), static_cast<uint32_t>(tap_layers.size()), et, 0u, mt));
                    }
                    if (save_tree_buffers || (update_ds_kv && mt == 1u)) {
                        out.push_back(wl_ds_copy(cur_buf, sq.tap_tree[ti], et));
                        if (update_ds_kv && mt == 1u) {
                            captured_single[ti] = sq.tap_tree[ti];
                        }
                    }
                }
            }

            if (lw.has_gdn) {
                auto& raw_dst = save_tree_buffers ? sq.gdn_raw_tree[li] : gdn_raw_buf;
                auto& qkv_dst = save_tree_buffers ? sq.gdn_qkv_tree[li] : gdn_qkv_buf;
                auto& a_dst = save_tree_buffers ? sq.gdn_a_tree[li] : gdn_a_buf;
                auto& b_dst = save_tree_buffers ? sq.gdn_b_tree[li] : gdn_b_buf;
                out.push_back(wl_dense(cur_buf, lw.gdn_wqkv, raw_dst, mt));
                out.push_back(wl_dense(cur_buf, lw.gdn_wgate, gdn_z_buf, mt));
                if (mt == 1u && lw.gdn_wba.loaded) {
                    out.push_back(wl_mm_bank_wba(cur_buf, lw.gdn_wba, b_dst, a_dst));
                } else {
                    out.push_back(wl_dense(cur_buf, lw.gdn_wbeta, b_dst, mt));
                    out.push_back(wl_dense(cur_buf, lw.gdn_walpha, a_dst, mt));
                }
                out.push_back(wl_gdn_conv(raw_dst, lw.gdn_conv_w.buf, sq.gdn_conv_state[li], qkv_dst, mt));
                if (is_tree != 1u) {
                    out.push_back(wl_gdn_ab_prep(a_dst, b_dst, gdn_a_buf, gdn_b_buf, lw, mt));
                    out.push_back(wl_gdn_recur(qkv_dst, gdn_z_buf, gdn_a_buf, gdn_b_buf, lw, sq.gdn_ssm_state[li], m_tokens_rt, is_tree));
                } else {
                    out.push_back(wl_gdn_recur(qkv_dst, gdn_z_buf, a_dst, b_dst, lw, sq.gdn_ssm_state[li], m_tokens_rt, is_tree));
                }
                out.push_back(wl_dense(attn_out_buf, lw.gdn_wo, delta_buf, mt));
            } else if (lw.has_gqa) {
                out.push_back(wl_dense(cur_buf, lw.gqa_wq, gqa_qf_buf, mt));
                out.push_back(wl_dense(cur_buf, lw.gqa_wk, gqa_kr_buf, mt));
                out.push_back(wl_dense(cur_buf, lw.gqa_wv, gqa_vr_buf, mt));
                if (mt > 1u) {
                    out.push_back(wl_gqa_kv_prep(lw, sq, li, mt));
                    out.push_back(wl_gqa_flash_pf(lw, sq, li, mt));
                } else {
                    out.push_back(wl_gqa(lw, sq, li, mt, n_past_blks_rt));
                }
                out.push_back(wl_dense(attn_out_buf, lw.gqa_wo, delta_buf, mt));
            }

            out.push_back(wl_hc_inject(st_cur, delta_buf, ig_buf, st_nxt, hcm, et, mt));
            std::swap(st_cur, st_nxt);

            if (lw.has_ple) {
                const auto& ple_in = (mt == 1u && ple_emb_1t_buf) ? ple_emb_1t_buf : ple_emb_buf;
                out.push_back(wl_dense(ple_in, lw.ple_key, ple_key_raw_buf, mt));
                out.push_back(wl_dense(ple_in, lw.ple_val, ple_val_buf, mt));
                out.push_back(wl_hc_norm(ple_key_raw_buf, lw.ple_norm_key.buf, ple_key_norm_buf, hcm, et, mt));
                out.push_back(wl_hc_norm(st_cur, lw.ple_norm_query.buf, ple_q_norm_buf, hcm, et, mt));
                out.push_back(wl_ple_gate_val(ple_key_norm_buf, ple_q_norm_buf, ple_val_buf, ple_gv_buf, hcm, et, mt));
                auto& gvn_dst = save_tree_buffers ? sq.ple_gvn_tree[li] : ple_gvn_buf;
                out.push_back(wl_hc_norm(ple_gv_buf, lw.ple_norm_conv.buf, gvn_dst, hcm, et, mt));
                out.push_back(wl_ple_conv_add(ctrl_buf, ple_gv_buf, gvn_dst, lw.ple_conv_w.buf, sq.ple_conv_state[li], st_cur, st_nxt, mt));
                std::swap(st_cur, st_nxt);
            }

            out.push_back(wl_hc_norm(st_cur, lw.hc_ffn_norm.buf, norm_buf, hcm, et, mt));
            if (mt == 1u) {
                out.push_back(wl_mm_bank_hc_act(norm_buf, lw.hc_ffn_down, hc_act_buf, ig_buf));
            } else {
                out.push_back(wl_dense(norm_buf, lw.hc_ffn_down, hc_down_buf, mt));
                out.push_back(wl_hc_act(hc_down_buf, hc_act_buf, ig_buf, mt));
            }
            out.push_back(wl_dense(hc_act_buf, lw.hc_ffn_up, hc_mix_buf, mt));
            out.push_back(wl_hc_mix(norm_buf, hc_mix_buf, cur_buf, hcm, et, mt, inv_m));

            if (lw.has_moe) {
                uint32_t moe_sh = (!lw.has_sh_gated && lw.has_moe_shared_exp) ? 1u : 0u;
                uint32_t r_nt = std::max<uint32_t>(8u, lw.router.nt);
                out.push_back(wl_dense(cur_buf, lw.router, router_logits_buf, mt));
                if (mt > 1u) {
                    out.push_back(wl_router_top8(mt, 0u, r_nt));
                    out.push_back(wl_router_pack(mt, moe_sh, 0u));
                    out.push_back(wl_moe_gather_x(cur_buf, mt));
                    out.push_back(wl_moe_gu_bank(moe_x_buf, lw, 0u));
                } else {
                    out.push_back(wl_router_bucket(moe_sh, 0u, r_nt));
                    out.push_back(wl_moe_gu_bank(cur_buf, lw, 1u));
                }
                out.push_back(wl_moe_dn_bank(lw, (mt == 1u) ? 1u : 0u));
                out.push_back(wl_moe_scatter(mt, moe_sh));
                if (lw.has_sh_gated) {
                    if (mt == 1u && lw.has_sh_gu) {
                        out.push_back(wl_sh_gu_bank(cur_buf, lw, sh_act_buf));
                    } else {
                        out.push_back(wl_dense(cur_buf, lw.sh_gate, sh_gate_buf, mt));
                        out.push_back(wl_dense(cur_buf, lw.sh_up, sh_up_buf, mt));
                        out.push_back(wl_swiglu(sh_gate_buf, sh_up_buf, sh_act_buf, mt * n_ff_sh_tiles()));
                    }
                    out.push_back(wl_dense(sh_act_buf, lw.sh_down, sh_out_buf, mt));
                    out.push_back(wl_hc_post_ffn(router_logits_buf, moe_out_buf, sh_out_buf, ig_buf, st_cur, st_nxt, hcm, et, mt, r_nt));
                } else {
                    out.push_back(wl_hc_inject(st_cur, moe_out_buf, ig_buf, st_nxt, hcm, et, mt));
                }
                std::swap(st_cur, st_nxt);
            }
        }

        if (update_ds_kv && mt == 1u && has_dstreamer && !captured_single.empty()) {
            bool all_ready = true;
            for (const auto& t : captured_single) if (!t) all_ready = false;
            if (all_ready) append_ds_kv_project(out, sq, captured_single, 0u);
        }

        if (out_hc_norm.loaded && out_hc_down.loaded && out_hc_up.loaded) {
            out.push_back(wl_hc_norm(st_cur, out_hc_norm.buf, norm_buf, hcm, et, mt));
            if (mt == 1u) {
                out.push_back(wl_mm_bank_hc_act(norm_buf, out_hc_down, hc_act_buf, ig_buf));
            } else {
                out.push_back(wl_dense(norm_buf, out_hc_down, hc_down_buf, mt));
                out.push_back(wl_hc_act(hc_down_buf, hc_act_buf, ig_buf, mt));
            }
            out.push_back(wl_dense(hc_act_buf, out_hc_up, hc_mix_buf, mt));
            out.push_back(wl_hc_mix(norm_buf, hc_mix_buf, cur_buf, hcm, et, mt, inv_m));
        } else {
            out.push_back(wl_hc_mix(st_cur, zero_hc_buf, cur_buf, hcm, et, mt, inv_m_zero_sig));
        }
        out.push_back(wl_hc_norm(cur_buf, out_norm.buf, out_normed_buf, 1u, et, mt));
        if (run_lmhead_inline && lm_head.loaded) {
            append_lmhead(out, out_normed_buf, m_tokens_rt, true);
        }
        return out;
    }

    PipelinePack& get_or_build_traced(
        std::unordered_map<uint64_t, PipelinePack>& cache,
        int seq_id,
        uint32_t bucket,
        uint32_t m_tokens_rt,
        uint32_t is_tree,
        bool save_tree,
        bool& already_ran
    ) {
        uint64_t key = (static_cast<uint64_t>(seq_id) << 40) | (static_cast<uint64_t>(m_tokens_rt) << 20) | static_cast<uint64_t>(bucket);
        auto it = cache.find(key);
        if (it != cache.end()) {
            it->second.last_use = ++trace_clock;
            already_ran = false;
            return it->second;
        }
        already_ran = true;
        PipelinePack pack;
        pack.workloads = build_forward_workloads(
            seq_id,
            1u,
            m_tokens_rt,
            is_tree,
            bucket,
            save_tree,
            !save_tree,
            !save_tree,
            true);
        pack.last_use = ++trace_clock;
        auto& cq = dev->mesh_command_queue(0);
        for (auto& wl : pack.workloads) {
            distributed::EnqueueMeshWorkload(cq, wl, false);
        }
        distributed::Finish(cq);
        evict_traces_if_full(cache);
        try {
            auto tid = dev->begin_mesh_trace(cq);
            for (auto& wl : pack.workloads) {
                distributed::EnqueueMeshWorkload(cq, wl, false);
            }
            dev->end_mesh_trace(cq, tid);
            pack.trace_id = tid;
            pack.has_trace = true;
        } catch (const std::exception& ex) {
            std::fprintf(stderr, "rad-tt-qwen4: trace capture FAILED (key=%llu n_wl=%zu): %s\n", (unsigned long long)key, pack.workloads.size(), ex.what());
            pack.has_trace = false;
        }
        auto [ins, ok] = cache.emplace(key, std::move(pack));
        (void)ok;
        return ins->second;
    }

    PipelinePack& get_or_build_prefill_traced(
        int seq_id,
        uint32_t mt,
        uint32_t bucket,
        bool& already_ran
    ) {
        uint64_t key = (static_cast<uint64_t>(seq_id) << 40) | (static_cast<uint64_t>(mt) << 20) | static_cast<uint64_t>(bucket);
        auto it = prefill_cache.find(key);
        if (it != prefill_cache.end()) {
            it->second.last_use = ++trace_clock;
            already_ran = false;
            return it->second;
        }
        already_ran = true;
        PipelinePack pack;
        pack.workloads = build_forward_workloads(
            seq_id,
            mt,
            mt * 32u,
            0u,
            bucket,
            false,
            has_dstreamer,
            false,
            false);
        pack.last_use = ++trace_clock;
        auto& cq = dev->mesh_command_queue(0);
        for (auto& wl : pack.workloads) {
            distributed::EnqueueMeshWorkload(cq, wl, false);
        }
        distributed::Finish(cq);
        evict_traces_if_full(prefill_cache);
        try {
            auto tid = dev->begin_mesh_trace(cq);
            for (auto& wl : pack.workloads) {
                distributed::EnqueueMeshWorkload(cq, wl, false);
            }
            dev->end_mesh_trace(cq, tid);
            pack.trace_id = tid;
            pack.has_trace = true;
        } catch (const std::exception& ex) {
            std::fprintf(stderr, "rad-tt-qwen4: trace capture FAILED (prefill mt=%u n_wl=%zu): %s\n", mt, pack.workloads.size(), ex.what());
            pack.has_trace = false;
        }
        auto [ins, ok] = prefill_cache.emplace(key, std::move(pack));
        (void)ok;
        return ins->second;
    }

    void run_lmhead_1t_traced() {
        auto& cq = dev->mesh_command_queue(0);
        if (!lm_head_1t_ready) {
            lm_head_1t_pack.workloads.clear();
            lm_head_1t_pack.workloads.push_back(wl_extract_last_row(out_normed_buf, lm_in_1t_buf, embd_tiles()));
            append_lmhead(lm_head_1t_pack.workloads, lm_in_1t_buf, 1u, true);
            for (auto& wl : lm_head_1t_pack.workloads) {
                distributed::EnqueueMeshWorkload(cq, wl, false);
            }
            distributed::Finish(cq);
            try {
                auto tid = dev->begin_mesh_trace(cq);
                for (auto& wl : lm_head_1t_pack.workloads) {
                    distributed::EnqueueMeshWorkload(cq, wl, false);
                }
                dev->end_mesh_trace(cq, tid);
                lm_head_1t_pack.trace_id = tid;
                lm_head_1t_pack.has_trace = true;
            } catch (const std::exception&) {
                lm_head_1t_pack.has_trace = false;
            }
            lm_head_1t_ready = true;
            return;
        }
        run_pack(lm_head_1t_pack);
    }

    void write_ctrl(const BhCtrlHeader& hdr, bool blocking = true) {
        (void)blocking;
        if (ctrl_stage.size() != sizeof(BhCtrlHeader) / 4u) {
            ctrl_stage.assign(sizeof(BhCtrlHeader) / 4u, 0u);
        }
        std::memcpy(ctrl_stage.data(), &hdr, sizeof(BhCtrlHeader));
        auto& cq = dev->mesh_command_queue(0);
        distributed::EnqueueWriteMeshBuffer(cq, ctrl_buf, ctrl_stage, true);
    }

    void write_ple(const uint16_t* ple_emb_bf16, int n_tok, uint32_t mt) {
        if (!ple_emb_bf16) return;
        uint32_t et = embd_tiles();
        auto& cq = dev->mesh_command_queue(0);
        if (mt == 1u && ple_emb_1t_buf) {
            size_t total = static_cast<size_t>(et) * 1024u;
            if (ple_stage_1t.size() != total) ple_stage_1t.assign(total, 0u);
            else std::memset(ple_stage_1t.data(), 0, total * sizeof(uint16_t));
            int rows = std::min(n_tok, 32);
            for (int r = 0; r < rows; ++r) {
                const uint16_t* row = ple_emb_bf16 + static_cast<size_t>(r) * static_cast<size_t>(n_embd);
                for (uint32_t tc = 0u; tc < et; ++tc) {
                    uint16_t* tile = ple_stage_1t.data() + static_cast<size_t>(tc) * 1024u;
                    int c0 = static_cast<int>(tc * 32u);
                    for (int c = 0; c < 32; ++c) {
                        int gc = c0 + c;
                        if (gc >= n_embd) break;
                        tile[bh_tile_elem_off(static_cast<uint32_t>(r), static_cast<uint32_t>(c))] = row[gc];
                    }
                }
            }
            distributed::EnqueueWriteMeshBuffer(cq, ple_emb_1t_buf, ple_stage_1t, true);
            return;
        }
        if (!ple_emb_buf) return;
        size_t total = static_cast<size_t>(Q4_PREFILL_CHUNK_MT) * static_cast<size_t>(et) * 1024u;
        if (ple_stage_pf.size() != total) ple_stage_pf.assign(total, 0u);
        uint32_t active_mt = std::min<uint32_t>(Q4_PREFILL_CHUNK_MT, static_cast<uint32_t>((n_tok + 31) / 32));
        std::memset(ple_stage_pf.data(), 0, static_cast<size_t>(active_mt) * static_cast<size_t>(et) * 1024u * sizeof(uint16_t));
        for (int gr = 0; gr < n_tok && gr < static_cast<int>(Q4_PREFILL_CHUNK_MT * 32u); ++gr) {
            uint32_t tm = static_cast<uint32_t>(gr >> 5);
            uint32_t r = static_cast<uint32_t>(gr & 31);
            const uint16_t* row = ple_emb_bf16 + static_cast<size_t>(gr) * static_cast<size_t>(n_embd);
            for (uint32_t tc = 0u; tc < et; ++tc) {
                uint16_t* tile = ple_stage_pf.data() + (static_cast<size_t>(tm) * et + tc) * 1024u;
                int c0 = static_cast<int>(tc * 32u);
                for (int c = 0; c < 32; ++c) {
                    int gc = c0 + c;
                    if (gc >= n_embd) break;
                    tile[bh_tile_elem_off(r, static_cast<uint32_t>(c))] = row[gc];
                }
            }
        }
        distributed::EnqueueWriteMeshBuffer(cq, ple_emb_buf, ple_stage_pf, true);
    }

    void run_pack(PipelinePack& pack) {
        auto& cq = dev->mesh_command_queue(0);
        if (pack.has_trace) {
            dev->replay_mesh_trace(cq, pack.trace_id, false);
        } else {
            for (auto& wl : pack.workloads) {
                distributed::EnqueueMeshWorkload(cq, wl, false);
            }
        }
    }

    void profile_workloads_once(const char* tag, std::vector<distributed::MeshWorkload>& wls) {
        const char* penv = std::getenv("RAD_TT_PROF");
        if (!penv || penv[0] != '1') return;
        auto& cq = dev->mesh_command_queue(0);
        distributed::Finish(cq);
        double total_ms = 0.0;
        std::fprintf(stderr, "=== PROF %s n_wl=%zu ===\n", tag, wls.size());
        size_t lim = std::min<size_t>(wls.size(), 140u);
        for (size_t i = 0u; i < lim; ++i) {
            auto t0 = std::chrono::steady_clock::now();
            distributed::EnqueueMeshWorkload(cq, wls[i], false);
            distributed::Finish(cq);
            double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
            total_ms += ms;
            if (i < 100u || ms >= 0.5) {
                std::fprintf(stderr, "  wl[%3zu] = %.3f ms\n", i, ms);
            }
        }
        std::fprintf(stderr, "=== PROF %s first_%zu_sum = %.2f ms ===\n", tag, lim, total_ms);
        std::fflush(stderr);
    }

    PipelinePack& get_or_build_custom_traced(
        std::unordered_map<uint64_t, PipelinePack>& cache,
        uint64_t key,
        std::vector<distributed::MeshWorkload>&& wls,
        bool& already_ran
    ) {
        auto it = cache.find(key);
        if (it != cache.end()) {
            it->second.last_use = ++trace_clock;
            already_ran = false;
            return it->second;
        }
        already_ran = true;
        PipelinePack pack;
        pack.workloads = std::move(wls);
        pack.last_use = ++trace_clock;
        auto& cq = dev->mesh_command_queue(0);
        for (auto& wl : pack.workloads) {
            distributed::EnqueueMeshWorkload(cq, wl, false);
        }
        distributed::Finish(cq);
        evict_traces_if_full(cache);
        try {
            auto tid = dev->begin_mesh_trace(cq);
            for (auto& wl : pack.workloads) {
                distributed::EnqueueMeshWorkload(cq, wl, false);
            }
            dev->end_mesh_trace(cq, tid);
            pack.trace_id = tid;
            pack.has_trace = true;
        } catch (const std::exception& ex) {
            std::fprintf(stderr, "rad-tt-qwen4: trace capture FAILED (key=%llu n_wl=%zu): %s\n", (unsigned long long)key, pack.workloads.size(), ex.what());
            pack.has_trace = false;
        }
        auto [ins, ok] = cache.emplace(key, std::move(pack));
        (void)ok;
        return ins->second;
    }

    void sync_ds_kv_from_ring(int seq_id, int up_to_pos) {
        if (!has_dstreamer || ds_n_layers <= 0) return;
        auto& sq = seqs[seq_id];
        if (sq.ds_kv_synced_pos >= up_to_pos) return;
        int start_pos = std::max(sq.ds_kv_synced_pos, up_to_pos - static_cast<int>(Q4_DS_RING_CAP));
        if (start_pos < 0) start_pos = 0;
        int start_blk = start_pos / 32;
        int end_blk = (up_to_pos + 31) / 32;
        uint32_t et = embd_tiles();
        uint32_t ntaps = static_cast<uint32_t>(tap_layers.size());
        auto& cq = dev->mesh_command_queue(0);
        for (int blk = start_blk; blk < end_blk; ++blk) {
            uint32_t cnt = static_cast<uint32_t>(std::min(32, up_to_pos - blk * 32));
            BhCtrlHeader hdr{};
            hdr.m_tokens = cnt;
            hdr.kv_len = static_cast<uint32_t>(blk * 32);
            hdr.pos0 = static_cast<uint32_t>(blk * 32);
            write_ctrl(hdr, true);
            uint64_t key = static_cast<uint64_t>(seq_id);
            auto it = ds_sync_cache.find(key);
            if (it != ds_sync_cache.end()) {
                it->second.last_use = ++trace_clock;
                run_pack(it->second);
            } else {
                std::vector<distributed::MeshWorkload> wls;
                for (uint32_t ti = 0u; ti < ntaps; ++ti) {
                    wls.push_back(wl_ds_ring_slice(sq.ds_tap_ring, sq.tap_tree[ti], ti, et));
                }
                append_ds_kv_project(wls, sq, sq.tap_tree, 0u);
                bool already_ran = false;
                auto& pack = get_or_build_custom_traced(ds_sync_cache, key, std::move(wls), already_ran);
                if (!already_ran) run_pack(pack);
            }
        }
        distributed::Finish(cq);
        sq.ds_kv_synced_pos = up_to_pos;
    }
};

static std::mutex g_q4_mtx;
static std::unordered_map<int64_t, std::unique_ptr<Qwen4Engine>> g_q4_engines;
static int64_t g_q4_next_handle = 1;

static Qwen4Engine* q4_find(int64_t handle) {
    std::lock_guard<std::mutex> lk(g_q4_mtx);
    auto it = g_q4_engines.find(handle);
    return (it == g_q4_engines.end()) ? nullptr : it->second.get();
}

static int q4_upload_dense_internal(
    Qwen4Engine* eng,
    DenseWeight& dst,
    const float* w_f32,
    const uint16_t* w_bf16,
    int row_off,
    int n_out,
    int n_out_pad,
    int n_in,
    bool is_bfp8,
    bool prefer_l1,
    bool is_lm_head,
    bool force_dram_rm = false
) {
    uint32_t kt = static_cast<uint32_t>((n_in + 31) / 32);
    uint32_t nt = static_cast<uint32_t>((n_out_pad + 31) / 32);
    uint32_t tile_bytes = is_bfp8 ? Q4_TILE_BFP8 : Q4_TILE_BFP4;
    uint32_t sub_w = is_lm_head ? 8u : q4_choose_sub_w(nt);
    unsigned n_thr = std::thread::hardware_concurrency();
    if (n_thr == 0u) n_thr = 4u;
    if (n_thr > 16u) n_thr = 16u;

    uint64_t l1_need = static_cast<uint64_t>(kt) * nt * tile_bytes;
    bool try_l1 = prefer_l1 && (force_dram_rm || ((rad_tt_l1_bytes_allocated() + l1_need) <= Q4_L1_CAP_BYTES));

    dst.n_out = n_out_pad;
    dst.n_in = n_in;
    dst.kt = kt;
    dst.nt = nt;
    dst.sub_w = sub_w;
    dst.tile_bytes = tile_bytes;
    dst.is_bfp8 = is_bfp8;
    dst.is_l1 = false;
    dst.rm_tiled = try_l1;

    if (try_l1) {
        uint64_t n_bytes = static_cast<uint64_t>(kt) * nt * tile_bytes;
        std::vector<uint32_t> words((n_bytes + 3u) / 4u, 0u);
        uint8_t* raw = reinterpret_cast<uint8_t*>(words.data());
        unsigned thr_use = std::min<unsigned>(n_thr, std::max(1u, kt));
        auto worker = [&](uint32_t tk0, uint32_t tk1) {
            std::vector<float> tile_f(1024u, 0.0f);
            for (uint32_t tk = tk0; tk < tk1; ++tk) {
                for (uint32_t tn = 0u; tn < nt; ++tn) {
                    size_t off = (static_cast<size_t>(tk) * nt + tn) * tile_bytes;
                    q4_pack_single_tile(w_f32, w_bf16, row_off, n_out, n_in, static_cast<int>(tk), static_cast<int>(tn), is_bfp8, tile_f.data(), raw + off);
                }
            }
        };
        if (thr_use <= 1u) {
            worker(0u, kt);
        } else {
            std::vector<std::thread> ts;
            uint32_t per = (kt + thr_use - 1u) / thr_use;
            for (unsigned i = 0u; i < thr_use; ++i) {
                uint32_t a = i * per;
                uint32_t b = std::min(kt, a + per);
                if (a < b) ts.emplace_back(worker, a, b);
            }
            for (auto& t : ts) t.join();
        }
        bool use_l1 = false;
        if (!force_dram_rm && (rad_tt_l1_bytes_allocated() + n_bytes) <= Q4_L1_CAP_BYTES) {
            try {
                dst.buf = q4_make_l1(eng->dev, n_bytes, tile_bytes);
                use_l1 = true;
            } catch (const std::exception&) {
                dst.buf.reset();
                use_l1 = false;
            }
        }
        if (!dst.buf) {
            dst.buf = q4_make_dram(eng->dev, n_bytes, tile_bytes);
        }
        rad_tt_shared_wake_and_touch(eng->dev_id);
        auto& cq = eng->dev->mesh_command_queue(0);
        distributed::EnqueueWriteMeshBuffer(cq, dst.buf, words, true);
        dst.is_l1 = use_l1;
        dst.total_bytes = dst.buf->size();
        dst.loaded = true;
        if (use_l1) rad_tt_shared_add_l1_bytes(dst.total_bytes);
        else rad_tt_shared_add_dram_bytes(dst.total_bytes);
        return 0;
    }

    q4_compute_bank_layout(nt, sub_w, dst.b_start_n, dst.b_nt, dst.b_blks);
    std::array<std::vector<uint8_t>, 8> banks;
    for (uint32_t b = 0u; b < BH_N_BANKS; ++b) {
        if (dst.b_nt[b] == 0u) continue;
        banks[b].assign(static_cast<size_t>(dst.b_nt[b]) * kt * tile_bytes, 0u);
    }

    struct PackJob {
        uint32_t bank;
        uint32_t ni;
        uint32_t cur_w;
        size_t boff;
    };
    std::vector<PackJob> jobs;
    for (uint32_t b = 0u; b < BH_N_BANKS; ++b) {
        size_t boff = 0u;
        for (uint32_t ni = 0u; ni < dst.b_nt[b]; ni += sub_w) {
            uint32_t cur_w = std::min(sub_w, dst.b_nt[b] - ni);
            jobs.push_back(PackJob{b, ni, cur_w, boff});
            boff += static_cast<size_t>(cur_w) * kt * tile_bytes;
        }
    }

    unsigned thr_use = std::min<unsigned>(n_thr, std::max<unsigned>(1u, static_cast<unsigned>(jobs.size())));
    auto worker = [&](size_t j0, size_t j1) {
        std::vector<float> tile_f(1024u, 0.0f);
        for (size_t ji = j0; ji < j1; ++ji) {
            const auto& job = jobs[ji];
            uint8_t* ptr = banks[job.bank].data() + job.boff;
            for (uint32_t k = 0u; k < kt; ++k) {
                for (uint32_t wi = 0u; wi < job.cur_w; ++wi) {
                    int tn = static_cast<int>(dst.b_start_n[job.bank] + job.ni + wi);
                    q4_pack_single_tile(w_f32, w_bf16, row_off, n_out, n_in, static_cast<int>(k), tn, is_bfp8, tile_f.data(), ptr);
                    ptr += tile_bytes;
                }
            }
        }
    };
    if (thr_use <= 1u) {
        worker(0u, jobs.size());
    } else {
        std::vector<std::thread> ts;
        size_t per = (jobs.size() + thr_use - 1u) / thr_use;
        for (unsigned i = 0u; i < thr_use; ++i) {
            size_t a = static_cast<size_t>(i) * per;
            size_t b = std::min(jobs.size(), a + per);
            if (a < b) ts.emplace_back(worker, a, b);
        }
        for (auto& t : ts) t.join();
    }

    if (is_lm_head) {
        for (uint32_t b = 0u; b < BH_N_BANKS; ++b) {
            uint32_t n_blk = dst.b_blks[b];
            uint32_t base_s = n_blk / 4u;
            uint32_t rem_s = n_blk % 4u;
            uint32_t cur_local_t = 0u;
            for (uint32_t s = 0u; s < 4u; ++s) {
                uint32_t sb = base_s + ((s < rem_s) ? 1u : 0u);
                uint32_t span = sb * sub_w;
                uint32_t avail = (dst.b_nt[b] > cur_local_t) ? (dst.b_nt[b] - cur_local_t) : 0u;
                uint32_t cnt = std::min(span, avail);
                dst.lm_cores[b * 4u + s] = LmSubCore{
                    b,
                    dst.b_start_n[b] + cur_local_t,
                    cnt,
                    cur_local_t * kt * tile_bytes
                };
                cur_local_t += span;
            }
        }
    } else {
        uint32_t max_b_blks = 0u;
        for (uint32_t b = 0u; b < BH_N_BANKS; ++b) {
            max_b_blks = std::max(max_b_blks, dst.b_blks[b]);
        }
        if (max_b_blks >= 2u) {
            dst.has_mm_cores = true;
            for (uint32_t b = 0u; b < BH_N_BANKS; ++b) {
                uint32_t n_blk = dst.b_blks[b];
                uint32_t base_s = n_blk / 2u;
                uint32_t rem_s = n_blk % 2u;
                uint32_t cur_local_t = 0u;
                for (uint32_t s = 0u; s < 2u; ++s) {
                    uint32_t sb = base_s + ((s < rem_s) ? 1u : 0u);
                    uint32_t span = sb * sub_w;
                    uint32_t avail = (dst.b_nt[b] > cur_local_t) ? (dst.b_nt[b] - cur_local_t) : 0u;
                    uint32_t cnt = std::min(span, avail);
                    dst.mm_cores[b * 2u + s] = LmSubCore{
                        b,
                        dst.b_start_n[b] + cur_local_t,
                        cnt,
                        cur_local_t * kt * tile_bytes
                    };
                    cur_local_t += span;
                }
            }
        }
    }

    uint64_t total_bytes = 0u;
    std::vector<uint32_t> striped = q4_stripe_8banks(banks, total_bytes);
    dst.buf = q4_make_dram(eng->dev, total_bytes, BH_BANK_PAGE);
    rad_tt_shared_wake_and_touch(eng->dev_id);
    auto& cq = eng->dev->mesh_command_queue(0);
    distributed::EnqueueWriteMeshBuffer(cq, dst.buf, striped, true);
    dst.total_bytes = dst.buf->size();
    dst.loaded = true;
    rad_tt_shared_add_dram_bytes(dst.total_bytes);
    return 0;
}

}

extern "C" {

int64_t rad_tt_qwen4_create(
    int dev_id,
    int n_layers,
    int n_embd,
    int hc_mult,
    int hc_low_rank,
    int n_head,
    int n_head_kv,
    int head_dim,
    int rope_dim,
    float rope_theta,
    int n_k_heads,
    int n_v_heads,
    int gdn_head_dim,
    int d_conv,
    int n_experts,
    int topk,
    int n_ff_exp,
    int n_ff_sh,
    int vocab_size,
    int max_ctx,
    float rms_eps
) {
    if (n_layers <= 0 || n_embd <= 0 || vocab_size <= 0 || max_ctx <= 0) return -1;
    auto dev = rad_tt_shared_get_device(dev_id);
    if (!dev) return -1;
    auto eng = std::make_unique<Qwen4Engine>();
    eng->dev_id = dev_id;
    eng->n_layers = n_layers;
    eng->n_embd = n_embd;
    eng->hc_mult = hc_mult;
    eng->hc_low_rank = hc_low_rank;
    eng->n_head = n_head;
    eng->n_head_kv = n_head_kv;
    eng->head_dim = head_dim;
    eng->rope_dim = rope_dim;
    eng->rope_theta = rope_theta;
    eng->n_k_heads = n_k_heads;
    eng->n_v_heads = n_v_heads;
    eng->gdn_head_dim = gdn_head_dim;
    eng->d_conv = d_conv;
    eng->n_experts = n_experts;
    eng->topk = topk;
    eng->n_ff_exp = n_ff_exp;
    eng->n_ff_sh = n_ff_sh;
    eng->vocab_size = vocab_size;
    eng->max_ctx = max_ctx;
    eng->rms_eps = rms_eps;
    eng->dev = dev;
    eng->dev_range = distributed::MeshCoordinateRange(dev->shape());
    eng->layers.resize(static_cast<size_t>(n_layers));
    eng->init_cores_and_sync();

    std::lock_guard<std::mutex> lk(g_q4_mtx);
    int64_t h = g_q4_next_handle++;
    g_q4_engines[h] = std::move(eng);
    return h;
}

int rad_tt_qwen4_destroy(int64_t handle) {
    std::unique_ptr<Qwen4Engine> eng;
    {
        std::lock_guard<std::mutex> lk(g_q4_mtx);
        auto it = g_q4_engines.find(handle);
        if (it == g_q4_engines.end()) return -1;
        eng = std::move(it->second);
        g_q4_engines.erase(it);
    }
    if (!eng) return -1;
    std::lock_guard<std::mutex> elk(eng->exec_mtx);
    for (auto& kv : eng->prefill_cache) eng->release_trace_pack(kv.second);
    for (auto& kv : eng->decode_cache) eng->release_trace_pack(kv.second);
    for (auto& kv : eng->verify_b8_cache) eng->release_trace_pack(kv.second);
    for (auto& kv : eng->commit_cache) eng->release_trace_pack(kv.second);
    for (auto& kv : eng->ds_draft_cache) eng->release_trace_pack(kv.second);
    for (auto& kv : eng->ds_sync_cache) eng->release_trace_pack(kv.second);
    if (eng->lm_head_1t_ready) eng->release_trace_pack(eng->lm_head_1t_pack);
    eng->prefill_cache.clear();
    eng->decode_cache.clear();
    eng->verify_b8_cache.clear();
    eng->commit_cache.clear();
    eng->ds_draft_cache.clear();
    eng->ds_sync_cache.clear();
    return 0;
}

int rad_tt_qwen4_upload_tok_embd(
    int64_t handle,
    const uint16_t* bf16_rows,
    int vocab,
    int n_embd
) {
    auto* eng = q4_find(handle);
    if (!eng || !bf16_rows || vocab <= 0 || n_embd != eng->n_embd) return -1;
    uint32_t page_bytes = static_cast<uint32_t>(n_embd * 2);
    uint64_t total_bytes = static_cast<uint64_t>(vocab) * page_bytes;
    eng->tok_embd_buf = q4_make_dram(eng->dev, total_bytes, page_bytes);
    std::vector<uint32_t> words(static_cast<size_t>(eng->tok_embd_buf->size() / 4u), 0u);
    std::memcpy(words.data(), bf16_rows, static_cast<size_t>(total_bytes));
    rad_tt_shared_wake_and_touch(eng->dev_id);
    auto& cq = eng->dev->mesh_command_queue(0);
    distributed::EnqueueWriteMeshBuffer(cq, eng->tok_embd_buf, words, true);
    rad_tt_shared_add_dram_bytes(eng->tok_embd_buf->size());
    return 0;
}

int rad_tt_qwen4_upload_dense(
    int64_t handle,
    int layer_idx,
    int slot_id,
    const float* w_f32,
    const uint16_t* w_bf16,
    int n_out,
    int n_in,
    int fmt_bfp8,
    int in_l1
) {
    auto* eng = q4_find(handle);
    if (!eng || (!w_f32 && !w_bf16) || n_out <= 0 || n_in <= 0) return -1;
    bool is_bfp8 = (fmt_bfp8 != 0);
    bool prefer_l1 = (in_l1 != 0);

    if (slot_id == BH_SLOT_GDN_WBA) {
        if (layer_idx < 0 || layer_idx >= eng->n_layers) return -1;
        auto& l = eng->layers[layer_idx];
        int half = n_out / 2;
        int rc0 = q4_upload_dense_internal(eng, l.gdn_wbeta, w_f32, w_bf16, 0, half, half, n_in, is_bfp8, prefer_l1, false);
        if (rc0 != 0) return rc0;
        int rc1 = q4_upload_dense_internal(eng, l.gdn_walpha, w_f32, w_bf16, half, n_out - half, n_out - half, n_in, is_bfp8, prefer_l1, false);
        if (rc1 != 0) return rc1;
        if (half == 32 && n_out == 64) {
            q4_upload_dense_internal(eng, l.gdn_wba, w_f32, w_bf16, 0, n_out, n_out, n_in, is_bfp8, prefer_l1, false);
        }
        return 0;
    }

    DenseWeight* slot = eng->get_dense_slot(layer_idx, slot_id);
    if (!slot) return -1;

    int n_out_pad = n_out;
    if (slot_id == BH_SLOT_OUT_HC_DOWN && n_out == eng->hc_low_rank && ((n_out + 31) / 32) == 8) {
        n_out_pad = eng->hc_low_rank + 32;
    }
    bool is_lm = (slot_id == BH_SLOT_LM_HEAD);
    bool rm_only = (slot_id == BH_SLOT_DS_FC);
    int rc = q4_upload_dense_internal(eng, *slot, w_f32, w_bf16, 0, n_out, n_out_pad, n_in, is_bfp8, prefer_l1 || rm_only, is_lm, rm_only);
    if (rc != 0) return rc;

    if (layer_idx >= 0 && layer_idx < eng->n_layers) {
        auto& l = eng->layers[layer_idx];
        if (slot_id == BH_SLOT_GDN_WQKV) l.has_gdn = true;
        if (slot_id == BH_SLOT_GQA_WQ) l.has_gqa = true;
        if (slot_id == BH_SLOT_PLE_KEY) l.has_ple = true;
        if (slot_id == BH_SLOT_SH_GATE) {
            if (l.sh_gate_w.loaded) l.has_sh_gated = true;
            if (w_f32 && n_out == 512 && ((n_in + 31) / 32) <= 64) {
                l.stage_sh_gate.assign(w_f32, w_f32 + static_cast<size_t>(n_out) * static_cast<size_t>(n_in));
            }
        }
        if (slot_id == BH_SLOT_SH_UP && w_f32 && !l.stage_sh_gate.empty() && n_out == 512) {
            uint32_t kt_gu = static_cast<uint32_t>((n_in + 31) / 32);
            std::array<std::vector<uint8_t>, 8> banks;
            for (uint32_t b = 0u; b < BH_N_BANKS; ++b) {
                banks[b].assign(static_cast<size_t>(kt_gu) * 4u * Q4_TILE_BFP4, 0u);
            }
            auto pack_b = [&](uint32_t b) {
                std::vector<float> tile_f(1024u, 0.0f);
                uint8_t* p = banks[b].data();
                for (uint32_t k = 0u; k < kt_gu; ++k) {
                    q4_pack_single_tile(l.stage_sh_gate.data(), nullptr, 0, n_out, n_in, static_cast<int>(k), static_cast<int>(b * 2u + 0u), false, tile_f.data(), p);
                    p += Q4_TILE_BFP4;
                    q4_pack_single_tile(l.stage_sh_gate.data(), nullptr, 0, n_out, n_in, static_cast<int>(k), static_cast<int>(b * 2u + 1u), false, tile_f.data(), p);
                    p += Q4_TILE_BFP4;
                    q4_pack_single_tile(w_f32, nullptr, 0, n_out, n_in, static_cast<int>(k), static_cast<int>(b * 2u + 0u), false, tile_f.data(), p);
                    p += Q4_TILE_BFP4;
                    q4_pack_single_tile(w_f32, nullptr, 0, n_out, n_in, static_cast<int>(k), static_cast<int>(b * 2u + 1u), false, tile_f.data(), p);
                    p += Q4_TILE_BFP4;
                }
            };
            std::vector<std::thread> ts;
            for (uint32_t b = 0u; b < BH_N_BANKS; ++b) ts.emplace_back(pack_b, b);
            for (auto& t : ts) t.join();
            uint64_t sh_bytes = 0u;
            std::vector<uint32_t> striped = q4_stripe_8banks(banks, sh_bytes);
            l.sh_gu_buf = q4_make_dram(eng->dev, sh_bytes, BH_BANK_PAGE);
            rad_tt_shared_wake_and_touch(eng->dev_id);
            auto& cq = eng->dev->mesh_command_queue(0);
            distributed::EnqueueWriteMeshBuffer(cq, l.sh_gu_buf, striped, true);
            rad_tt_shared_add_dram_bytes(l.sh_gu_buf->size());
            l.sh_gu_kt = kt_gu;
            l.has_sh_gu = true;
            std::vector<float>().swap(l.stage_sh_gate);
        }
    }
    if (slot_id == BH_SLOT_DS_Q && eng->n_head > 0) {
        int dh = n_out / eng->n_head;
        if (dh >= 32) eng->ds_d_tiles = static_cast<uint32_t>(dh / 32);
    }
    if (slot_id == BH_SLOT_DS_GATE) {
        eng->ds_n_ff_tiles = static_cast<uint32_t>((n_out + 31) / 32);
    }
    return 0;
}

int rad_tt_qwen4_upload_vec(
    int64_t handle,
    int layer_idx,
    int vec_id,
    const float* data,
    int n_elems
) {
    auto* eng = q4_find(handle);
    if (!eng || !data || n_elems <= 0) return -1;
    VecWeight* slot = eng->get_vec_slot(layer_idx, vec_id);
    if (!slot) return -1;

    std::vector<uint16_t> tiled;
    uint32_t nt = 0u;
    if (vec_id == BH_VEC_GDN_CONV_W || vec_id == BH_VEC_PLE_CONV_W) {
        int conv_dim = n_elems / 4;
        nt = static_cast<uint32_t>(4 * ((conv_dim + 31) / 32));
        tiled = q4_tilize_conv_w(data, conv_dim);
    } else {
        nt = static_cast<uint32_t>((n_elems + 31) / 32);
        tiled = q4_tilize_1d_bcast(data, n_elems, nt);
    }

    uint64_t n_bytes = static_cast<uint64_t>(nt) * Q4_TILE_BF16;
    slot->buf = q4_make_dram(eng->dev, n_bytes, Q4_TILE_BF16);
    rad_tt_shared_wake_and_touch(eng->dev_id);
    auto& cq = eng->dev->mesh_command_queue(0);
    distributed::EnqueueWriteMeshBuffer(cq, slot->buf, tiled, true);
    slot->n_elems = n_elems;
    slot->nt = nt;
    slot->loaded = true;
    rad_tt_shared_add_dram_bytes(slot->buf->size());

    if (layer_idx >= 0 && layer_idx < eng->n_layers && vec_id == BH_VEC_SH_GATE_W) {
        auto& l = eng->layers[layer_idx];
        if (l.sh_gate.loaded) l.has_sh_gated = true;
    }
    return 0;
}

int rad_tt_qwen4_upload_moe_expert(
    int64_t handle,
    int layer_idx,
    int exp_id,
    const float* w_gate,
    const float* w_up,
    const float* w_down,
    int n_ff,
    int n_embd
) {
    auto* eng = q4_find(handle);
    if (!eng || layer_idx < 0 || layer_idx >= eng->n_layers) return -1;
    if (exp_id < 0 || exp_id > eng->n_experts) return -1;
    if (!w_gate || !w_up || !w_down || n_ff <= 0 || n_embd <= 0) return -1;

    auto& l = eng->layers[layer_idx];
    uint32_t kt_gu = static_cast<uint32_t>((n_embd + 31) / 32);
    uint32_t nt_gu_bank = static_cast<uint32_t>((n_ff + 31) / 32) / BH_N_BANKS;
    uint32_t kt_dn = static_cast<uint32_t>((n_ff + 31) / 32);
    uint32_t nt_dn_bank = static_cast<uint32_t>((n_embd + 31) / 32) / BH_N_BANKS;
    if (nt_gu_bank != 2u || nt_dn_bank != 8u) return -1;

    if (!l.moe_staged) {
        l.exp_gu_stride = kt_gu * 4u * Q4_TILE_BFP4;
        l.exp_dn_stride = kt_dn * 8u * Q4_TILE_BFP4;
        size_t n_slots = static_cast<size_t>(eng->n_experts + 1);
        for (uint32_t b = 0u; b < BH_N_BANKS; ++b) {
            l.stage_gu[b].assign(n_slots * l.exp_gu_stride, 0u);
            l.stage_dn[b].assign(n_slots * l.exp_dn_stride, 0u);
        }
        l.moe_staged = true;
    }

    auto pack_bank = [&](uint32_t b) {
        std::vector<float> tile_f(1024u, 0.0f);
        uint8_t* gu = l.stage_gu[b].data() + static_cast<size_t>(exp_id) * l.exp_gu_stride;
        for (uint32_t k = 0u; k < kt_gu; ++k) {
            q4_pack_single_tile(w_gate, nullptr, 0, n_ff, n_embd, static_cast<int>(k), static_cast<int>(b * 2u + 0u), false, tile_f.data(), gu);
            gu += Q4_TILE_BFP4;
            q4_pack_single_tile(w_gate, nullptr, 0, n_ff, n_embd, static_cast<int>(k), static_cast<int>(b * 2u + 1u), false, tile_f.data(), gu);
            gu += Q4_TILE_BFP4;
            q4_pack_single_tile(w_up, nullptr, 0, n_ff, n_embd, static_cast<int>(k), static_cast<int>(b * 2u + 0u), false, tile_f.data(), gu);
            gu += Q4_TILE_BFP4;
            q4_pack_single_tile(w_up, nullptr, 0, n_ff, n_embd, static_cast<int>(k), static_cast<int>(b * 2u + 1u), false, tile_f.data(), gu);
            gu += Q4_TILE_BFP4;
        }
        uint8_t* dn = l.stage_dn[b].data() + static_cast<size_t>(exp_id) * l.exp_dn_stride;
        for (uint32_t k = 0u; k < kt_dn; ++k) {
            for (uint32_t w = 0u; w < 8u; ++w) {
                q4_pack_single_tile(w_down, nullptr, 0, n_embd, n_ff, static_cast<int>(k), static_cast<int>(b * 8u + w), false, tile_f.data(), dn);
                dn += Q4_TILE_BFP4;
            }
        }
    };

    std::vector<std::thread> ts;
    ts.reserve(BH_N_BANKS);
    for (uint32_t b = 0u; b < BH_N_BANKS; ++b) {
        ts.emplace_back(pack_bank, b);
    }
    for (auto& t : ts) t.join();

    if (exp_id == eng->n_experts) l.has_moe_shared_exp = true;
    return 0;
}

int rad_tt_qwen4_commit_moe_layer(int64_t handle, int layer_idx) {
    auto* eng = q4_find(handle);
    if (!eng || layer_idx < 0 || layer_idx >= eng->n_layers) return -1;
    auto& l = eng->layers[layer_idx];
    if (!l.moe_staged) return -1;

    uint64_t gu_bytes = 0u, dn_bytes = 0u;
    std::vector<uint32_t> gu_striped = q4_stripe_8banks(l.stage_gu, gu_bytes);
    for (uint32_t b = 0u; b < BH_N_BANKS; ++b) {
        std::vector<uint8_t>().swap(l.stage_gu[b]);
    }
    std::vector<uint32_t> dn_striped = q4_stripe_8banks(l.stage_dn, dn_bytes);
    for (uint32_t b = 0u; b < BH_N_BANKS; ++b) {
        std::vector<uint8_t>().swap(l.stage_dn[b]);
    }

    l.w_gu_buf = q4_make_dram(eng->dev, gu_bytes, BH_BANK_PAGE);
    l.w_dn_buf = q4_make_dram(eng->dev, dn_bytes, BH_BANK_PAGE);
    rad_tt_shared_wake_and_touch(eng->dev_id);
    auto& cq = eng->dev->mesh_command_queue(0);
    distributed::EnqueueWriteMeshBuffer(cq, l.w_gu_buf, gu_striped, true);
    distributed::EnqueueWriteMeshBuffer(cq, l.w_dn_buf, dn_striped, true);
    rad_tt_shared_add_dram_bytes(l.w_gu_buf->size() + l.w_dn_buf->size());
    l.has_moe = true;
    l.moe_staged = false;
    return 0;
}

int rad_tt_qwen4_upload_ds_selector(
    int64_t handle,
    const uint16_t* pred_cb_bf16,
    const uint16_t* succ_cb_bf16,
    int vocab,
    int rank,
    float softcap
) {
    auto* eng = q4_find(handle);
    if (!eng || !pred_cb_bf16 || !succ_cb_bf16 || vocab <= 0 || rank <= 0) return -1;
    size_t n = static_cast<size_t>(vocab) * static_cast<size_t>(rank);
    eng->ds_pred_cb.assign(pred_cb_bf16, pred_cb_bf16 + n);
    eng->ds_succ_cb.assign(succ_cb_bf16, succ_cb_bf16 + n);
    eng->ds_vocab = vocab;
    eng->ds_rank = rank;
    eng->ds_softcap = softcap;
    return 0;
}

int rad_tt_qwen4_finalize(
    int64_t handle,
    int has_dstreamer,
    int ds_n_layers,
    const int* tap_layers,
    int n_taps,
    int ds_k,
    int ds_group_size,
    int ds_mask_id
) {
    auto* eng = q4_find(handle);
    if (!eng) return -1;
    std::lock_guard<std::mutex> elk(eng->exec_mtx);
    rad_tt_shared_wake_and_touch(eng->dev_id);

    eng->has_dstreamer = (has_dstreamer != 0 && ds_n_layers > 0);
    eng->ds_n_layers = eng->has_dstreamer ? ds_n_layers : 0;
    eng->ds_k = (ds_k > 0) ? ds_k : 8;
    eng->ds_group_size = (ds_group_size > 0) ? ds_group_size : 32;
    eng->ds_mask_id = (ds_mask_id >= 0) ? ds_mask_id : 248077;
    eng->tap_layers.clear();
    eng->layer_to_tap.clear();
    if (eng->has_dstreamer && tap_layers && n_taps > 0) {
        for (int i = 0; i < n_taps; ++i) {
            eng->tap_layers.push_back(tap_layers[i]);
            int cap_li = tap_layers[i] + 1;
            if (cap_li >= 0 && cap_li < eng->n_layers) {
                eng->layer_to_tap[cap_li] = i;
            }
        }
    }

    std::vector<uint16_t> rope = q4_build_rope_table(eng->max_ctx, eng->rope_dim, eng->rope_theta);
    eng->cos_sin_rope_buf = q4_make_dram(eng->dev, static_cast<uint64_t>(rope.size()) * 2u, Q4_TILE_BF16);
    auto& cq = eng->dev->mesh_command_queue(0);
    distributed::EnqueueWriteMeshBuffer(cq, eng->cos_sin_rope_buf, rope, true);
    if (eng->has_dstreamer) {
        int ds_rope_dim = static_cast<int>(eng->ds_d_tiles * 32u);
        std::vector<uint16_t> ds_rope = q4_build_ds_rope_table(eng->max_ctx, ds_rope_dim, eng->rope_theta);
        eng->ds_cos_sin_rope_buf = q4_make_dram(eng->dev, static_cast<uint64_t>(ds_rope.size()) * 2u, Q4_TILE_BF16);
        distributed::EnqueueWriteMeshBuffer(cq, eng->ds_cos_sin_rope_buf, ds_rope, true);
    }

    uint32_t et = eng->embd_tiles();
    uint32_t hct = eng->hc_tiles();
    uint32_t cm = Q4_PREFILL_CHUNK_MT;
    uint32_t n_ff_sh_t = eng->n_ff_sh_tiles();
    uint64_t scratch = 0u;

    auto mk = [&](uint64_t sz, uint32_t pg) {
        auto b = q4_make_dram(eng->dev, sz, pg);
        scratch += b->size();
        return b;
    };

    eng->ctrl_buf = mk(sizeof(BhCtrlHeader), sizeof(BhCtrlHeader));
    eng->ple_emb_buf = mk(static_cast<uint64_t>(cm) * et * Q4_TILE_BF16, Q4_TILE_BF16);
    eng->ple_emb_1t_buf = mk(static_cast<uint64_t>(et) * Q4_TILE_BF16, Q4_TILE_BF16);
    eng->zero_hc_buf = mk(static_cast<uint64_t>(cm) * hct * Q4_TILE_BF16, Q4_TILE_BF16);
    q4_zero_buf(cq, eng->zero_hc_buf, false);
    eng->streams_a = mk(static_cast<uint64_t>(cm) * hct * Q4_TILE_BF16, Q4_TILE_BF16);
    eng->streams_b = mk(static_cast<uint64_t>(cm) * hct * Q4_TILE_BF16, Q4_TILE_BF16);
    eng->norm_buf = mk(static_cast<uint64_t>(cm) * hct * Q4_TILE_BF16, Q4_TILE_BF16);
    eng->hc_down_buf = mk(static_cast<uint64_t>(cm) * 9u * Q4_TILE_BF16, Q4_TILE_BF16);
    eng->hc_act_buf = mk(static_cast<uint64_t>(cm) * 8u * Q4_TILE_BF16, Q4_TILE_BF16);
    eng->ig_buf = mk(static_cast<uint64_t>(cm) * Q4_TILE_BF16, Q4_TILE_BF16);
    eng->hc_mix_buf = mk(static_cast<uint64_t>(cm) * hct * Q4_TILE_BF16, Q4_TILE_BF16);
    eng->cur_buf = mk(static_cast<uint64_t>(cm) * et * Q4_TILE_BF16, Q4_TILE_BF16);
    eng->gdn_raw_buf = mk(static_cast<uint64_t>(cm) * 256u * Q4_TILE_BF16, Q4_TILE_BF16);
    eng->gdn_qkv_buf = mk(static_cast<uint64_t>(cm) * 256u * Q4_TILE_BF16, Q4_TILE_BF16);
    eng->gdn_z_buf = mk(static_cast<uint64_t>(cm) * 128u * Q4_TILE_BF16, Q4_TILE_BF16);
    eng->gdn_a_buf = mk(static_cast<uint64_t>(cm) * Q4_TILE_BF16, Q4_TILE_BF16);
    eng->gdn_b_buf = mk(static_cast<uint64_t>(cm) * Q4_TILE_BF16, Q4_TILE_BF16);
    eng->gdn_tree_states_buf = mk(32ULL * 32ULL * 16ULL * Q4_TILE_BF16, Q4_TILE_BF16);
    eng->gqa_qf_buf = mk(static_cast<uint64_t>(cm) * 256u * Q4_TILE_BF16, Q4_TILE_BF16);
    eng->gqa_kr_buf = mk(static_cast<uint64_t>(cm) * 16u * Q4_TILE_BF16, Q4_TILE_BF16);
    eng->gqa_k_rope_buf = mk(static_cast<uint64_t>(cm) * 16u * Q4_TILE_BF16, Q4_TILE_BF16);
    eng->gqa_vr_buf = mk(static_cast<uint64_t>(cm) * 16u * Q4_TILE_BF16, Q4_TILE_BF16);
    eng->attn_out_buf = mk(static_cast<uint64_t>(cm) * 128u * Q4_TILE_BF16, Q4_TILE_BF16);
    eng->delta_buf = mk(static_cast<uint64_t>(cm) * et * Q4_TILE_BF16, Q4_TILE_BF16);
    eng->ple_key_raw_buf = mk(static_cast<uint64_t>(cm) * hct * Q4_TILE_BF16, Q4_TILE_BF16);
    eng->ple_key_norm_buf = mk(static_cast<uint64_t>(cm) * hct * Q4_TILE_BF16, Q4_TILE_BF16);
    eng->ple_q_norm_buf = mk(static_cast<uint64_t>(cm) * hct * Q4_TILE_BF16, Q4_TILE_BF16);
    eng->ple_val_buf = mk(static_cast<uint64_t>(cm) * et * Q4_TILE_BF16, Q4_TILE_BF16);
    eng->ple_gv_buf = mk(static_cast<uint64_t>(cm) * hct * Q4_TILE_BF16, Q4_TILE_BF16);
    eng->ple_gvn_buf = mk(static_cast<uint64_t>(cm) * hct * Q4_TILE_BF16, Q4_TILE_BF16);
    eng->router_logits_buf = mk(static_cast<uint64_t>(cm) * 9u * Q4_TILE_BF16, Q4_TILE_BF16);
    eng->router_top8_buf = mk(static_cast<uint64_t>(cm) * BH_ROUTER_TOP8_PAGE, BH_ROUTER_TOP8_PAGE);
    eng->route_meta_buf = mk(sizeof(BhRouteMeta), sizeof(BhRouteMeta));
    eng->moe_x_buf = mk(static_cast<uint64_t>(BH_MAX_BUCKETS) * et * Q4_TILE_BF16, Q4_TILE_BF16);
    eng->moe_act_buf = mk(static_cast<uint64_t>(BH_MAX_BUCKETS) * 16u * Q4_TILE_BF16, Q4_TILE_BF16);
    eng->moe_down_buf = mk(static_cast<uint64_t>(BH_MAX_BUCKETS) * 64u * Q4_TILE_BF16, Q4_TILE_BF16);
    eng->moe_out_buf = mk(static_cast<uint64_t>(cm) * et * Q4_TILE_BF16, Q4_TILE_BF16);
    eng->sh_gate_buf = mk(static_cast<uint64_t>(cm) * n_ff_sh_t * Q4_TILE_BF16, Q4_TILE_BF16);
    eng->sh_up_buf = mk(static_cast<uint64_t>(cm) * n_ff_sh_t * Q4_TILE_BF16, Q4_TILE_BF16);
    eng->sh_act_buf = mk(static_cast<uint64_t>(cm) * n_ff_sh_t * Q4_TILE_BF16, Q4_TILE_BF16);
    eng->sh_out_buf = mk(static_cast<uint64_t>(cm) * et * Q4_TILE_BF16, Q4_TILE_BF16);
    eng->out_normed_buf = mk(static_cast<uint64_t>(cm) * et * Q4_TILE_BF16, Q4_TILE_BF16);
    eng->lm_in_1t_buf = mk(static_cast<uint64_t>(et) * Q4_TILE_BF16, Q4_TILE_BF16);
    eng->lm_partial_buf = mk(static_cast<uint64_t>(BH_LMHEAD_CORES) * sizeof(BhTop16Entry) * 32u * 16u, static_cast<uint32_t>(sizeof(BhTop16Entry) * 32u * 16u));
    eng->lm_out_buf = mk(sizeof(BhLmHeadOut), sizeof(BhLmHeadOut));
    eng->tap_tmp_buf = mk(static_cast<uint64_t>(cm) * et * Q4_TILE_BF16, Q4_TILE_BF16);

    if (eng->has_dstreamer && eng->ds_n_layers > 0) {
        uint32_t d_q_tiles = static_cast<uint32_t>(eng->n_head) * eng->ds_d_tiles;
        uint32_t d_kv_tiles = static_cast<uint32_t>(eng->n_head_kv) * eng->ds_d_tiles;
        uint32_t d_ff_tiles = std::max(1u, eng->ds_n_ff_tiles);
        uint32_t n_groups = static_cast<uint32_t>(eng->n_embd / std::max(1, eng->ds_group_size));
        uint32_t dyn_tiles = std::max(1u, (4u * n_groups + 31u) / 32u);
        uint32_t rank_tiles = std::max(1u, static_cast<uint32_t>((eng->ds_rank + 31) / 32));
        eng->ds_fc_a_buf = mk(et * Q4_TILE_BF16, Q4_TILE_BF16);
        eng->ds_fc_b_buf = mk(et * Q4_TILE_BF16, Q4_TILE_BF16);
        eng->ds_fc_norm_buf = mk(et * Q4_TILE_BF16, Q4_TILE_BF16);
        eng->ds_k_tmp_buf = mk(d_kv_tiles * Q4_TILE_BF16, Q4_TILE_BF16);
        eng->ds_k_normed_buf = mk(d_kv_tiles * Q4_TILE_BF16, Q4_TILE_BF16);
        eng->ds_k_rope_buf = mk(d_kv_tiles * Q4_TILE_BF16, Q4_TILE_BF16);
        eng->ds_v_tmp_buf = mk(d_kv_tiles * Q4_TILE_BF16, Q4_TILE_BF16);
        eng->ds_x_a_buf = mk(et * Q4_TILE_BF16, Q4_TILE_BF16);
        eng->ds_x_b_buf = mk(et * Q4_TILE_BF16, Q4_TILE_BF16);
        eng->ds_x_norm_buf = mk(et * Q4_TILE_BF16, Q4_TILE_BF16);
        eng->ds_dyn_buf = mk(dyn_tiles * Q4_TILE_BF16, Q4_TILE_BF16);
        eng->ds_x_conv_buf = mk(et * Q4_TILE_BF16, Q4_TILE_BF16);
        eng->ds_q_raw_buf = mk(d_q_tiles * Q4_TILE_BF16, Q4_TILE_BF16);
        eng->ds_q_buf = mk(d_q_tiles * Q4_TILE_BF16, Q4_TILE_BF16);
        eng->ds_q_rope_buf = mk(d_q_tiles * Q4_TILE_BF16, Q4_TILE_BF16);
        eng->ds_attn_buf = mk(d_q_tiles * Q4_TILE_BF16, Q4_TILE_BF16);
        eng->ds_o_buf = mk(et * Q4_TILE_BF16, Q4_TILE_BF16);
        eng->ds_gate_buf = mk(d_ff_tiles * Q4_TILE_BF16, Q4_TILE_BF16);
        eng->ds_up_buf = mk(d_ff_tiles * Q4_TILE_BF16, Q4_TILE_BF16);
        eng->ds_act_buf = mk(d_ff_tiles * Q4_TILE_BF16, Q4_TILE_BF16);
        eng->ds_ffn_buf = mk(et * Q4_TILE_BF16, Q4_TILE_BF16);
        eng->ds_out_norm_buf = mk(et * Q4_TILE_BF16, Q4_TILE_BF16);
        eng->ds_h_proj_buf = mk(rank_tiles * Q4_TILE_BF16, Q4_TILE_BF16);
        eng->ds_tap_tile_buf = mk(et * Q4_TILE_BF16, Q4_TILE_BF16);

        for (int dl = 0; dl < eng->ds_n_layers && dl < static_cast<int>(eng->ds_layers.size()); ++dl) {
            auto& d = eng->ds_layers[dl];
            auto replicate_norm = [&](const VecWeight& vw, uint32_t target_heads) -> std::shared_ptr<distributed::MeshBuffer> {
                if (!vw.loaded) return nullptr;
                if (vw.nt >= target_heads * eng->ds_d_tiles) return vw.buf;
                std::vector<uint16_t> one(static_cast<size_t>(vw.nt) * 1024u, 0u);
                auto vb = vw.buf;
                distributed::EnqueueReadMeshBuffer(cq, one, vb, true);
                std::vector<uint16_t> rep(static_cast<size_t>(target_heads) * eng->ds_d_tiles * 1024u, 0u);
                for (uint32_t h = 0u; h < target_heads; ++h) {
                    for (uint32_t t = 0u; t < eng->ds_d_tiles && t < vw.nt; ++t) {
                        std::memcpy(
                            rep.data() + (static_cast<size_t>(h) * eng->ds_d_tiles + t) * 1024u,
                            one.data() + static_cast<size_t>(t) * 1024u,
                            Q4_TILE_BF16);
                    }
                }
                auto rb = mk(static_cast<uint64_t>(rep.size()) * 2u, Q4_TILE_BF16);
                distributed::EnqueueWriteMeshBuffer(cq, rb, rep, true);
                return rb;
            };
            d.q_norm_rep = replicate_norm(d.q_norm, static_cast<uint32_t>(eng->n_head));
            d.k_norm_rep = replicate_norm(d.k_norm, static_cast<uint32_t>(eng->n_head_kv));
        }
    }

    rad_tt_shared_add_dram_bytes(scratch + eng->cos_sin_rope_buf->size());
    distributed::Finish(cq);
    eng->init_seq_state(0);
    eng->finalized = true;
    return 0;
}

int rad_tt_qwen4_reset_seq(int64_t handle, int seq_id) {
    auto* eng = q4_find(handle);
    if (!eng || !eng->finalized || seq_id < 0 || seq_id >= static_cast<int>(Q4_MAX_SEQS)) return -1;
    std::lock_guard<std::mutex> elk(eng->exec_mtx);
    RadTtOpGuard op_guard(eng->dev_id);
    eng->reset_seq_state(seq_id);
    return 0;
}

int rad_tt_qwen4_prefill(
    int64_t handle,
    int seq_id,
    const int32_t* tok_ids,
    const uint16_t* ple_emb_bf16,
    int n_tok,
    int pos0,
    int32_t* out_first_tok
) {
    try {
    auto* eng = q4_find(handle);
    if (!eng || !eng->finalized || !tok_ids || n_tok <= 0 || seq_id < 0 || seq_id >= static_cast<int>(Q4_MAX_SEQS)) return -1;
    std::lock_guard<std::mutex> elk(eng->exec_mtx);
    RadTtOpGuard op_guard(eng->dev_id);
    eng->init_seq_state(seq_id);
    auto& cq = eng->dev->mesh_command_queue(0);
    int done = 0;

    while (done < n_tok) {
        int cur_n = std::min<int>(static_cast<int>(Q4_PREFILL_CHUNK_M), n_tok - done);
        uint32_t mt = static_cast<uint32_t>((cur_n + 31) / 32);
        int cur_pos0 = pos0 + done;
        bool is_last = (done + cur_n == n_tok);

        BhCtrlHeader hdr{};
        hdr.m_tokens = static_cast<uint32_t>(cur_n);
        hdr.pos0 = static_cast<uint32_t>(cur_pos0);
        hdr.kv_len = static_cast<uint32_t>(cur_pos0);
        hdr.is_tree = 0u;
        for (int i = 0; i < cur_n; ++i) {
            hdr.tok_ids[i] = tok_ids[done + i];
            hdr.pos_ids[i] = cur_pos0 + i;
        }
        eng->write_ctrl(hdr, false);
        if (ple_emb_bf16) {
            eng->write_ple(ple_emb_bf16 + static_cast<size_t>(done) * eng->n_embd, cur_n, mt);
        }

        bool already_ran = false;
        auto t_pf0 = std::chrono::steady_clock::now();
        auto& pack = eng->get_or_build_prefill_traced(seq_id, mt, 0u, already_ran);
        if (!already_ran) {
            eng->run_pack(pack);
        }
        if (const char* penv = std::getenv("RAD_TT_PROF"); penv && penv[0] == '1') {
            distributed::Finish(cq);
            double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_pf0).count();
            std::fprintf(stderr, "PROF prefill cur_n=%d mt=%u pos0=%d trace=%d already=%d ms=%.2f\n", cur_n, mt, cur_pos0, (int)pack.has_trace, (int)already_ran, ms);
            static int pf_dumped = 0;
            if (!already_ran && (mt == 32u || mt == 64u) && pf_dumped == 0) {
                pf_dumped = 1;
                eng->profile_workloads_once("prefill_chunk", pack.workloads);
            }
            std::fflush(stderr);
        }

        if (is_last && out_first_tok && eng->lm_head.loaded) {
            eng->run_lmhead_1t_traced();
            BhLmHeadOut lm_out{};
            std::vector<uint32_t> lm_words(sizeof(BhLmHeadOut) / 4u, 0u);
            distributed::EnqueueReadMeshBuffer(cq, lm_words, eng->lm_out_buf, true);
            std::memcpy(&lm_out, lm_words.data(), sizeof(BhLmHeadOut));
            *out_first_tok = lm_out.pred_toks[0];
        } else if (is_last) {
            distributed::Finish(cq);
        }
        done += cur_n;
    }

    return 0;
    } catch (const std::exception& ex) {
        std::fprintf(stderr, "rad-tt-qwen4: EXCEPTION in rad_tt_qwen4_prefill(n=%d pos0=%d): %s\n", n_tok, pos0, ex.what());
        std::fflush(stderr);
        return -1;
    }
}

int rad_tt_qwen4_step_decode(
    int64_t handle,
    int seq_id,
    int32_t tok_id,
    int pos,
    const uint16_t* ple_emb_bf16,
    int32_t* out_next_tok
) {
    auto* eng = q4_find(handle);
    if (!eng || !eng->finalized || seq_id < 0 || seq_id >= static_cast<int>(Q4_MAX_SEQS)) return -1;
    std::lock_guard<std::mutex> elk(eng->exec_mtx);
    RadTtOpGuard op_guard(eng->dev_id);
    eng->init_seq_state(seq_id);

    BhCtrlHeader hdr{};
    hdr.m_tokens = 1u;
    hdr.pos0 = static_cast<uint32_t>(pos);
    hdr.kv_len = static_cast<uint32_t>(pos);
    hdr.is_tree = 0u;
    hdr.tok_ids[0] = tok_id;
    hdr.pos_ids[0] = pos;
    eng->write_ctrl(hdr, false);
    if (ple_emb_bf16) eng->write_ple(ple_emb_bf16, 1, 1u);

    bool already_ran = false;
    auto& pack = eng->get_or_build_traced(eng->decode_cache, seq_id, 0u, 1u, 0u, false, already_ran);
    if (!already_ran) eng->run_pack(pack);

    auto& cq = eng->dev->mesh_command_queue(0);
    std::vector<uint32_t> lm_words(sizeof(BhLmHeadOut) / 4u, 0u);
    distributed::EnqueueReadMeshBuffer(cq, lm_words, eng->lm_out_buf, true);
    BhLmHeadOut lm_out{};
    std::memcpy(&lm_out, lm_words.data(), sizeof(BhLmHeadOut));
    if (out_next_tok) *out_next_tok = lm_out.pred_toks[0];
    if (eng->has_dstreamer) eng->seqs[seq_id].ds_kv_synced_pos = pos + 1;
    return 0;
}

int rad_tt_qwen4_verify_tree(
    int64_t handle,
    int seq_id,
    const int32_t* tok_ids,
    const int32_t* parents,
    const int32_t* depths,
    const uint64_t* anc_masks,
    const uint16_t* ple_emb_bf16,
    int pos0,
    int b,
    int32_t* out_preds
) {
    try {
    auto* eng = q4_find(handle);
    if (!eng || !eng->finalized || !tok_ids || !parents || !depths || !anc_masks || b <= 0 || b > 32) return -1;
    if (seq_id < 0 || seq_id >= static_cast<int>(Q4_MAX_SEQS)) return -1;
    std::lock_guard<std::mutex> elk(eng->exec_mtx);
    RadTtOpGuard op_guard(eng->dev_id);
    eng->init_seq_state(seq_id);

    BhCtrlHeader hdr{};
    hdr.m_tokens = static_cast<uint32_t>(b);
    hdr.pos0 = static_cast<uint32_t>(pos0);
    hdr.kv_len = static_cast<uint32_t>(pos0);
    hdr.is_tree = 1u;
    for (int i = 0; i < b; ++i) {
        hdr.tok_ids[i] = tok_ids[i];
        hdr.pos_ids[i] = pos0 + depths[i];
        hdr.parent[i] = parents[i];
        hdr.anc_mask[i] = anc_masks[i];
    }
    eng->write_ctrl(hdr, false);
    if (ple_emb_bf16) eng->write_ple(ple_emb_bf16, b, 1u);

    auto& cq = eng->dev->mesh_command_queue(0);
    uint32_t b_bucket = (b <= 8) ? 8u : ((b <= 16) ? 16u : 32u);
    bool is_chain = true;
    for (int i = 0; i < b; ++i) {
        if (parents[i] != i - 1) {
            is_chain = false;
            break;
        }
    }
    uint32_t tree_mode = is_chain ? 2u : 1u;
    bool already_ran = false;
    auto t_v0 = std::chrono::steady_clock::now();
    auto& pack = eng->get_or_build_traced(eng->verify_b8_cache, seq_id, tree_mode, b_bucket, tree_mode, true, already_ran);
    if (!already_ran) eng->run_pack(pack);

    std::vector<uint32_t> lm_words(sizeof(BhLmHeadOut) / 4u, 0u);
    distributed::EnqueueReadMeshBuffer(cq, lm_words, eng->lm_out_buf, true);
    if (const char* penv = std::getenv("RAD_TT_PROF"); penv && penv[0] == '1') {
        double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_v0).count();
        std::fprintf(stderr, "PROF verify b=%d pos0=%d trace=%d already=%d ms=%.2f\n", b, pos0, (int)pack.has_trace, (int)already_ran, ms);
        static int v_dumped = 0;
        if (!already_ran && v_dumped == 0) {
            v_dumped = 1;
            eng->profile_workloads_once("verify_b8", pack.workloads);
        }
        std::fflush(stderr);
    }
    BhLmHeadOut lm_out{};
    std::memcpy(&lm_out, lm_words.data(), sizeof(BhLmHeadOut));
    if (out_preds) {
        for (int i = 0; i < b; ++i) out_preds[i] = lm_out.pred_toks[i];
    }
    if (const char* penv = std::getenv("RAD_TT_PROF"); penv && penv[0] == '1') {
        static int v_tok_cnt = 0;
        if (v_tok_cnt < 4) {
            ++v_tok_cnt;
            std::fprintf(stderr, "PROF verify_toks in=[");
            for (int i = 0; i < b; ++i) std::fprintf(stderr, "%s%d", i ? "," : "", tok_ids[i]);
            std::fprintf(stderr, "] pred=[");
            for (int i = 0; i < b; ++i) std::fprintf(stderr, "%s%d", i ? "," : "", lm_out.pred_toks[i]);
            std::fprintf(stderr, "]\n");
            std::fflush(stderr);
        }
    }
    return 0;
    } catch (const std::exception& ex) {
        std::fprintf(stderr, "rad-tt-qwen4: EXCEPTION in rad_tt_qwen4_verify_tree(b=%d pos0=%d): %s\n", b, pos0, ex.what());
        std::fflush(stderr);
        return -1;
    }
}

int rad_tt_qwen4_commit_tree(
    int64_t handle,
    int seq_id,
    const int32_t* path,
    int n_acc,
    int pos0
) {
    auto* eng = q4_find(handle);
    if (!eng || !eng->finalized || !path || n_acc <= 0 || n_acc > 32) return -1;
    if (seq_id < 0 || seq_id >= static_cast<int>(Q4_MAX_SEQS)) return -1;
    std::lock_guard<std::mutex> elk(eng->exec_mtx);
    RadTtOpGuard op_guard(eng->dev_id);
    eng->init_seq_state(seq_id);
    auto& sq = eng->seqs[seq_id];

    BhCtrlHeader hdr{};
    hdr.m_tokens = static_cast<uint32_t>(n_acc);
    hdr.pos0 = static_cast<uint32_t>(pos0);
    hdr.kv_len = static_cast<uint32_t>(pos0);
    hdr.is_tree = 1u;
    hdr.n_acc_prev = static_cast<uint32_t>(n_acc);
    for (int i = 0; i < n_acc; ++i) hdr.prev_path[i] = path[i];
    eng->write_ctrl(hdr, false);

    uint64_t ckey = static_cast<uint64_t>(seq_id);
    auto t_c0 = std::chrono::steady_clock::now();
    bool c_has_trace = false;
    auto cit = eng->commit_cache.find(ckey);
    if (cit != eng->commit_cache.end()) {
        cit->second.last_use = ++eng->trace_clock;
        c_has_trace = cit->second.has_trace;
        eng->run_pack(cit->second);
    } else {
        std::vector<distributed::MeshWorkload> wls;
        for (int li = 0; li < eng->n_layers; ++li) {
            const auto& lw = eng->layers[li];
            if (lw.has_gdn) wls.push_back(eng->wl_gdn_commit(lw, sq, li, 32u));
            if (lw.has_gqa) wls.push_back(eng->wl_gqa_commit(sq, li));
            if (lw.has_ple) wls.push_back(eng->wl_ple_commit(eng->ctrl_buf, sq.ple_gvn_tree[li], sq.ple_conv_state[li]));
        }
        if (eng->has_dstreamer && !eng->tap_layers.empty()) {
            uint32_t et = eng->embd_tiles();
            uint32_t ntaps = static_cast<uint32_t>(eng->tap_layers.size());
            for (uint32_t ti = 0u; ti < ntaps; ++ti) {
                wls.push_back(eng->wl_ds_capture(sq.tap_tree[ti], sq.ds_tap_ring, ti, ntaps, et, 1u, 1u));
            }
            eng->append_ds_kv_project(wls, sq, sq.tap_tree, 1u);
        }
        bool already_ran = false;
        auto& pack = eng->get_or_build_custom_traced(eng->commit_cache, ckey, std::move(wls), already_ran);
        c_has_trace = pack.has_trace;
        if (!already_ran) eng->run_pack(pack);
    }
    if (const char* penv = std::getenv("RAD_TT_PROF"); penv && penv[0] == '1') {
        distributed::Finish(eng->dev->mesh_command_queue(0));
        double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_c0).count();
        std::fprintf(stderr, "PROF commit n_acc=%d pos0=%d trace=%d ms=%.2f\n", n_acc, pos0, (int)c_has_trace, ms);
        std::fflush(stderr);
    }
    if (eng->has_dstreamer) sq.ds_kv_synced_pos = pos0 + n_acc;
    return 0;
}

int rad_tt_qwen4_dstreamer_draft(
    int64_t handle,
    int seq_id,
    int32_t anchor_tok,
    int pos0,
    int k_len,
    int32_t* out_draft_toks
) {
    try {
    auto* eng = q4_find(handle);
    if (!eng || !eng->finalized || !eng->has_dstreamer || !eng->ds_out_norm.loaded || !out_draft_toks || k_len <= 0 || k_len > 32) return -1;
    if (seq_id < 0 || seq_id >= static_cast<int>(Q4_MAX_SEQS)) return -1;
    std::lock_guard<std::mutex> elk(eng->exec_mtx);
    RadTtOpGuard op_guard(eng->dev_id);
    eng->init_seq_state(seq_id);
    auto& sq = eng->seqs[seq_id];

    out_draft_toks[0] = anchor_tok;
    if (k_len == 1) return 0;

    if (sq.ds_kv_synced_pos < pos0) {
        eng->sync_ds_kv_from_ring(seq_id, pos0);
    }

    int32_t mask_tok = (eng->ds_mask_id >= 0 && eng->ds_mask_id < eng->vocab_size) ? eng->ds_mask_id : ((eng->vocab_size > 1) ? (eng->vocab_size - 1) : 0);
    uint32_t et = eng->embd_tiles();
    uint32_t has_ring = (pos0 > 0) ? 1u : 0u;
    uint32_t ring_arg = has_ring ? 0xFFFFFFFFu : 0u;
    uint32_t d_ff_tiles = std::max(1u, eng->ds_n_ff_tiles);
    bool has_sel = eng->ds_sel_proj.loaded && !eng->ds_pred_cb.empty() && !eng->ds_succ_cb.empty() && eng->ds_rank > 0;
    auto& cq = eng->dev->mesh_command_queue(0);
    uint32_t rank_tiles = std::max(1u, static_cast<uint32_t>((eng->ds_rank + 31) / 32));

    auto run_ds_pass = [&](int cur_k, int n_prefix, const int32_t* prefix_toks, int slot_begin, BhLmHeadOut& lm_out, std::vector<uint16_t>& hp_tiles, bool& d_has_trace) {
        BhCtrlHeader hdr{};
        hdr.m_tokens = static_cast<uint32_t>(cur_k);
        hdr.pos0 = static_cast<uint32_t>(pos0);
        hdr.kv_len = static_cast<uint32_t>(pos0);
        hdr.is_tree = 0u;
        for (int i = 0; i < cur_k; ++i) {
            hdr.tok_ids[i] = (i < n_prefix) ? prefix_toks[i] : mask_tok;
            hdr.pos_ids[i] = pos0 + i;
        }
        eng->write_ctrl(hdr, false);

        uint64_t dkey = (static_cast<uint64_t>(seq_id) << 40) | (static_cast<uint64_t>(cur_k) << 20) | (static_cast<uint64_t>(slot_begin) << 4) | static_cast<uint64_t>(has_ring);
        auto dit = eng->ds_draft_cache.find(dkey);
        if (dit != eng->ds_draft_cache.end()) {
            dit->second.last_use = ++eng->trace_clock;
            d_has_trace = dit->second.has_trace;
            eng->run_pack(dit->second);
        } else {
            std::vector<distributed::MeshWorkload> wls;
            wls.push_back(eng->wl_embed_hc(eng->ctrl_buf, eng->tok_embd_buf, eng->ds_x_a_buf, eng->streams_a, static_cast<uint32_t>(cur_k)));
            auto x_cur = eng->ds_x_a_buf;
            auto x_nxt = eng->ds_x_b_buf;
            for (int dl = 0; dl < eng->ds_n_layers && dl < static_cast<int>(eng->ds_layers.size()); ++dl) {
                const auto& d = eng->ds_layers[dl];
                bool has_aconv = d.conv_proj.loaded && d.base_kern.loaded;
                bool has_mconv = d.ffn_conv_proj.loaded && d.ffn_base_kern.loaded;
                wls.push_back(eng->wl_hc_norm(x_cur, d.in_norm.buf, eng->ds_x_norm_buf, 1u, et, 1u));
                auto attn_in = eng->ds_x_norm_buf;
                if (has_aconv) {
                    wls.push_back(eng->wl_mm_bank(eng->ds_x_norm_buf, d.conv_proj, eng->ds_dyn_buf, nullptr, 0u, 0u, 0u));
                    wls.push_back(eng->wl_ds_conv(eng->ds_x_norm_buf, eng->ds_dyn_buf, d.base_kern.buf, x_cur, eng->ds_x_conv_buf, static_cast<uint32_t>(cur_k), static_cast<uint32_t>(eng->ds_group_size), 0u, 0u, et, static_cast<uint32_t>(cur_k)));
                    attn_in = eng->ds_x_conv_buf;
                }
                wls.push_back(eng->wl_mm_bank(attn_in, d.q, eng->ds_q_raw_buf, nullptr, 0u, 0u, 0u));
                wls.push_back(eng->wl_mm_bank(attn_in, d.k, eng->ds_k_tmp_buf, nullptr, 0u, 0u, 0u));
                wls.push_back(eng->wl_mm_bank(attn_in, d.v, eng->ds_v_tmp_buf, nullptr, 0u, 0u, 0u));
                auto q_src = eng->ds_q_raw_buf;
                if (d.q_norm_rep) {
                    wls.push_back(eng->wl_hc_norm(eng->ds_q_raw_buf, d.q_norm_rep, eng->ds_q_buf, static_cast<uint32_t>(eng->n_head), eng->ds_d_tiles, 1u));
                    q_src = eng->ds_q_buf;
                }
                if (eng->ds_cos_sin_rope_buf && eng->ds_q_rope_buf) {
                    wls.push_back(eng->wl_ds_rope(q_src, eng->ds_q_rope_buf, static_cast<uint32_t>(eng->n_head), 0u));
                    q_src = eng->ds_q_rope_buf;
                }
                auto k_src = eng->ds_k_tmp_buf;
                if (d.k_norm_rep) {
                    wls.push_back(eng->wl_hc_norm(eng->ds_k_tmp_buf, d.k_norm_rep, eng->ds_k_normed_buf, static_cast<uint32_t>(eng->n_head_kv), eng->ds_d_tiles, 1u));
                    k_src = eng->ds_k_normed_buf;
                }
                if (eng->ds_cos_sin_rope_buf && eng->ds_k_rope_buf) {
                    wls.push_back(eng->wl_ds_rope(k_src, eng->ds_k_rope_buf, static_cast<uint32_t>(eng->n_head_kv), 0u));
                    k_src = eng->ds_k_rope_buf;
                }
                wls.push_back(eng->wl_ds_attn(q_src, sq.ds_k_ring[dl], sq.ds_v_ring[dl], k_src, eng->ds_v_tmp_buf, eng->ds_attn_buf, ring_arg, static_cast<uint32_t>(cur_k)));
                if (has_aconv) {
                    wls.push_back(eng->wl_mm_bank(eng->ds_attn_buf, d.o, eng->ds_o_buf, nullptr, 0u, 0u, 0u));
                    wls.push_back(eng->wl_ds_conv(eng->ds_o_buf, eng->ds_dyn_buf, d.base_kern.buf, x_cur, x_nxt, static_cast<uint32_t>(cur_k), static_cast<uint32_t>(eng->ds_group_size), 1u, 1u, et, static_cast<uint32_t>(cur_k)));
                } else {
                    wls.push_back(eng->wl_mm_bank(eng->ds_attn_buf, d.o, x_nxt, x_cur, 0u, 0u, 0u));
                }
                std::swap(x_cur, x_nxt);

                wls.push_back(eng->wl_hc_norm(x_cur, d.post_norm.buf, eng->ds_x_norm_buf, 1u, et, 1u));
                auto ffn_in = eng->ds_x_norm_buf;
                if (has_mconv) {
                    wls.push_back(eng->wl_mm_bank(eng->ds_x_norm_buf, d.ffn_conv_proj, eng->ds_dyn_buf, nullptr, 0u, 0u, 0u));
                    wls.push_back(eng->wl_ds_conv(eng->ds_x_norm_buf, eng->ds_dyn_buf, d.ffn_base_kern.buf, x_cur, eng->ds_x_conv_buf, static_cast<uint32_t>(cur_k), static_cast<uint32_t>(eng->ds_group_size), 0u, 0u, et, static_cast<uint32_t>(cur_k)));
                    ffn_in = eng->ds_x_conv_buf;
                }
                wls.push_back(eng->wl_mm_bank(ffn_in, d.gate, eng->ds_gate_buf, nullptr, 0u, 0u, 0u));
                wls.push_back(eng->wl_mm_bank(ffn_in, d.up, eng->ds_up_buf, nullptr, 0u, 0u, 0u));
                wls.push_back(eng->wl_swiglu(eng->ds_gate_buf, eng->ds_up_buf, eng->ds_act_buf, d_ff_tiles));
                if (has_mconv) {
                    wls.push_back(eng->wl_mm_bank(eng->ds_act_buf, d.down, eng->ds_ffn_buf, nullptr, 0u, 0u, 0u));
                    wls.push_back(eng->wl_ds_conv(eng->ds_ffn_buf, eng->ds_dyn_buf, d.ffn_base_kern.buf, x_cur, x_nxt, static_cast<uint32_t>(cur_k), static_cast<uint32_t>(eng->ds_group_size), 1u, 1u, et, static_cast<uint32_t>(cur_k)));
                } else {
                    wls.push_back(eng->wl_mm_bank(eng->ds_act_buf, d.down, x_nxt, x_cur, 0u, 0u, 0u));
                }
                std::swap(x_cur, x_nxt);
            }
            wls.push_back(eng->wl_hc_norm(x_cur, eng->ds_out_norm.buf, eng->ds_out_norm_buf, 1u, et, 1u));
            uint32_t packed_rows = (static_cast<uint32_t>(slot_begin) << 16) | static_cast<uint32_t>(cur_k);
            eng->append_lmhead(wls, eng->ds_out_norm_buf, packed_rows);
            if (has_sel) {
                wls.push_back(eng->wl_mm_bank(eng->ds_out_norm_buf, eng->ds_sel_proj, eng->ds_h_proj_buf, nullptr, 0u, 0u, 0u));
            }
            bool already_ran = false;
            auto& pack = eng->get_or_build_custom_traced(eng->ds_draft_cache, dkey, std::move(wls), already_ran);
            d_has_trace = pack.has_trace;
            if (!already_ran) eng->run_pack(pack);
        }

        std::vector<uint32_t> lm_words(sizeof(BhLmHeadOut) / 4u, 0u);
        hp_tiles.assign(static_cast<size_t>(rank_tiles) * 1024u, 0u);
        distributed::EnqueueReadMeshBuffer(cq, lm_words, eng->lm_out_buf, true);
        if (has_sel) {
            distributed::EnqueueReadMeshBuffer(cq, hp_tiles, eng->ds_h_proj_buf, true);
        }
        std::memcpy(&lm_out, lm_words.data(), sizeof(BhLmHeadOut));

        if (!has_sel) {
            for (int slot = slot_begin; slot < cur_k; ++slot) {
                out_draft_toks[slot] = lm_out.pred_toks[slot];
            }
            return;
        }
        int rank = eng->ds_rank;
        std::vector<float> cond(static_cast<size_t>(rank), 0.0f);
        std::vector<float> h_proj_row(static_cast<size_t>(rank), 0.0f);
        int prev_tok = out_draft_toks[slot_begin - 1];
        for (int slot = slot_begin; slot < cur_k; ++slot) {
            for (int r = 0; r < rank; ++r) {
                uint32_t rt = static_cast<uint32_t>(r) >> 5;
                uint32_t rc = static_cast<uint32_t>(r) & 31u;
                h_proj_row[r] = q4_bf16_to_f32(hp_tiles[static_cast<size_t>(rt) * 1024u + bh_tile_elem_off(static_cast<uint32_t>(slot), rc)]);
            }
            if (prev_tok < 0 || prev_tok >= eng->ds_vocab) {
                out_draft_toks[slot] = lm_out.pred_toks[slot];
                prev_tok = out_draft_toks[slot];
                continue;
            }
            const uint16_t* pb = eng->ds_pred_cb.data() + static_cast<size_t>(prev_tok) * static_cast<size_t>(rank);
            for (int r = 0; r < rank; ++r) {
                cond[r] = q4_bf16_to_f32(pb[r]) * h_proj_row[r];
            }
            float bv = -1e30f;
            int bi = 0;
            for (int k = 0; k < 16; ++k) {
                int cid = lm_out.top16_ids[slot][k];
                if (cid < 0 || cid >= eng->ds_vocab) continue;
                const uint16_t* sb = eng->ds_succ_cb.data() + static_cast<size_t>(cid) * static_cast<size_t>(rank);
                float dot = 0.0f;
                for (int r = 0; r < rank; ++r) {
                    dot += q4_bf16_to_f32(sb[r]) * cond[r];
                }
                float sc = q4_bf16_to_f32(lm_out.top16_vals_bf16[slot][k]) + dot;
                if (eng->ds_softcap > 0.0f) sc = eng->ds_softcap * std::tanh(sc / eng->ds_softcap);
                if (sc > bv) {
                    bv = sc;
                    bi = k;
                }
            }
            int chosen = lm_out.top16_ids[slot][bi];
            out_draft_toks[slot] = chosen;
            prev_tok = chosen;
        }
    };

    auto t_d0 = std::chrono::steady_clock::now();
    int k1 = std::min(k_len, eng->ds_k > 0 ? eng->ds_k : 8);
    BhLmHeadOut lm_out{};
    std::vector<uint16_t> hp_tiles;
    bool d_has_trace = false;
    run_ds_pass(k1, 1, out_draft_toks, 1, lm_out, hp_tiles, d_has_trace);

    int out_k = k1;
    if (k_len > k1 && k1 >= 4) {
        float sum_gap = 0.0f;
        float min_gap = 1e9f;
        bool has_eos = false;
        for (int slot = 1; slot < k1; ++slot) {
            if (out_draft_toks[slot] < 0 || out_draft_toks[slot] >= 248044) {
                has_eos = true;
                break;
            }
            float g = q4_bf16_to_f32(lm_out.top16_vals_bf16[slot][0]) - q4_bf16_to_f32(lm_out.top16_vals_bf16[slot][1]);
            sum_gap += g;
            if (g < min_gap) min_gap = g;
        }
        float avg_gap = sum_gap / static_cast<float>(k1 - 1);
        if (!has_eos && avg_gap >= 3.2f && min_gap >= 1.0f) {
            run_ds_pass(k_len, k1, out_draft_toks, k1, lm_out, hp_tiles, d_has_trace);
            out_k = k_len;
        }
    }

    if (const char* penv = std::getenv("RAD_TT_PROF"); penv && penv[0] == '1') {
        double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_d0).count();
        std::fprintf(stderr, "PROF draft k=%d pos0=%d trace=%d ms=%.2f\n", out_k, pos0, (int)d_has_trace, ms);
        std::fflush(stderr);
    }
    return out_k;
    } catch (const std::exception& ex) {
        std::fprintf(stderr, "rad-tt-qwen4: EXCEPTION in rad_tt_qwen4_dstreamer_draft(k=%d pos0=%d): %s\n", k_len, pos0, ex.what());
        std::fflush(stderr);
        return -1;
    }
}

}

#else

extern "C" {

int64_t rad_tt_qwen4_create(int, int, int, int, int, int, int, int, int, float, int, int, int, int, int, int, int, int, int, int, float) { return -1; }
int rad_tt_qwen4_destroy(int64_t) { return -1; }
int rad_tt_qwen4_upload_tok_embd(int64_t, const uint16_t*, int, int) { return -1; }
int rad_tt_qwen4_upload_dense(int64_t, int, int, const float*, const uint16_t*, int, int, int, int) { return -1; }
int rad_tt_qwen4_upload_vec(int64_t, int, int, const float*, int) { return -1; }
int rad_tt_qwen4_upload_moe_expert(int64_t, int, int, const float*, const float*, const float*, int, int) { return -1; }
int rad_tt_qwen4_commit_moe_layer(int64_t, int) { return -1; }
int rad_tt_qwen4_upload_ds_selector(int64_t, const uint16_t*, const uint16_t*, int, int, float) { return -1; }
int rad_tt_qwen4_finalize(int64_t, int, int, const int*, int, int, int, int) { return -1; }
int rad_tt_qwen4_reset_seq(int64_t, int) { return -1; }
int rad_tt_qwen4_prefill(int64_t, int, const int32_t*, const uint16_t*, int, int, int32_t*) { return -1; }
int rad_tt_qwen4_step_decode(int64_t, int, int32_t, int, const uint16_t*, int32_t*) { return -1; }
int rad_tt_qwen4_verify_tree(int64_t, int, const int32_t*, const int32_t*, const int32_t*, const uint64_t*, const uint16_t*, int, int, int32_t*) { return -1; }
int rad_tt_qwen4_commit_tree(int64_t, int, const int32_t*, int, int) { return -1; }
int rad_tt_qwen4_dstreamer_draft(int64_t, int, int32_t, int, int, int32_t*) { return -1; }

}

#endif
