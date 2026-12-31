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
extern "C" uint64_t rad_tt_dram_bytes_allocated();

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
static constexpr uint32_t Q4_PREFILL_CHUNK_M = 4096u;
static constexpr uint32_t Q4_PREFILL_CHUNK_MT = 128u;
static constexpr uint32_t Q4_MAX_SEQS = 4u;
static constexpr uint32_t Q4_DS_RING_CAP = 2048u;
static constexpr uint32_t Q4_DS_RING_TILES = Q4_DS_RING_CAP / 32u;
static constexpr uint64_t Q4_L1_CAP_BYTES = 110ULL * 950000ULL;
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
    if (!is_bfp8) {
        for (uint32_t i = 64u; i < Q4_TILE_BFP4; ++i) {
            uint8_t v = dst[i];
            if ((v & 0x0Fu) == 0x08u) v &= 0xF0u;
            if ((v & 0xF0u) == 0x80u) v &= 0x0Fu;
            dst[i] = v;
        }
    }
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

static std::vector<uint16_t> q4_build_rope_table(int rope_dim, float rope_theta) {
    int half = rope_dim / 2;
    std::vector<double> inv_freq(static_cast<size_t>(half), 0.0);
    for (int i = 0; i < half; ++i) {
        inv_freq[i] = std::pow(static_cast<double>(rope_theta), -2.0 * static_cast<double>(i) / static_cast<double>(rope_dim));
    }
    std::vector<uint16_t> out(128u * 1024u, 0u);
    for (uint32_t pt = 0u; pt < 32u; ++pt) {
        uint16_t* cos_lo = out.data() + (static_cast<size_t>(pt) * 2u) * 1024u;
        uint16_t* sin_lo = cos_lo + 1024u;
        uint16_t* cos_hi = out.data() + (64u + static_cast<size_t>(pt) * 2u) * 1024u;
        uint16_t* sin_hi = cos_hi + 1024u;
        for (uint32_t r = 0u; r < 32u; ++r) {
            double pos_lo = static_cast<double>(pt * 32u + r);
            double pos_hi = pos_lo * 1024.0;
            for (int c = 0; c < half && c < 32; ++c) {
                double ang_lo = pos_lo * inv_freq[c];
                double ang_hi = pos_hi * inv_freq[c];
                uint32_t off = bh_tile_elem_off(r, static_cast<uint32_t>(c));
                cos_lo[off] = q4_f32_to_bf16(static_cast<float>(std::cos(ang_lo)));
                sin_lo[off] = q4_f32_to_bf16(static_cast<float>(std::sin(ang_lo)));
                cos_hi[off] = q4_f32_to_bf16(static_cast<float>(std::cos(ang_hi)));
                sin_hi[off] = q4_f32_to_bf16(static_cast<float>(std::sin(ang_hi)));
            }
        }
    }
    return out;
}

static std::vector<uint16_t> q4_build_ds_rope_table(int rope_dim, float rope_theta) {
    int half = rope_dim / 2;
    std::vector<double> inv_freq(static_cast<size_t>(half), 0.0);
    for (int i = 0; i < half; ++i) {
        inv_freq[i] = std::pow(static_cast<double>(rope_theta), -2.0 * static_cast<double>(i) / static_cast<double>(rope_dim));
    }
    std::vector<uint16_t> out(256u * 1024u, 0u);
    for (uint32_t pt = 0u; pt < 32u; ++pt) {
        uint16_t* cos0_lo = out.data() + (static_cast<size_t>(pt) * 4u + 0u) * 1024u;
        uint16_t* sin0_lo = out.data() + (static_cast<size_t>(pt) * 4u + 1u) * 1024u;
        uint16_t* cos1_lo = out.data() + (static_cast<size_t>(pt) * 4u + 2u) * 1024u;
        uint16_t* sin1_lo = out.data() + (static_cast<size_t>(pt) * 4u + 3u) * 1024u;
        uint16_t* cos0_hi = out.data() + (128u + static_cast<size_t>(pt) * 4u + 0u) * 1024u;
        uint16_t* sin0_hi = out.data() + (128u + static_cast<size_t>(pt) * 4u + 1u) * 1024u;
        uint16_t* cos1_hi = out.data() + (128u + static_cast<size_t>(pt) * 4u + 2u) * 1024u;
        uint16_t* sin1_hi = out.data() + (128u + static_cast<size_t>(pt) * 4u + 3u) * 1024u;
        for (uint32_t r = 0u; r < 32u; ++r) {
            double pos_lo = static_cast<double>(pt * 32u + r);
            double pos_hi = pos_lo * 1024.0;
            for (int c = 0; c < 32; ++c) {
                uint32_t off = bh_tile_elem_off(r, static_cast<uint32_t>(c));
                double a0_lo = (c < half) ? (pos_lo * inv_freq[c]) : 0.0;
                double a0_hi = (c < half) ? (pos_hi * inv_freq[c]) : 0.0;
                cos0_lo[off] = q4_f32_to_bf16(static_cast<float>(std::cos(a0_lo)));
                sin0_lo[off] = q4_f32_to_bf16(static_cast<float>(std::sin(a0_lo)));
                cos0_hi[off] = q4_f32_to_bf16(static_cast<float>(std::cos(a0_hi)));
                sin0_hi[off] = q4_f32_to_bf16(static_cast<float>(std::sin(a0_hi)));
                int c1 = 32 + c;
                double a1_lo = (c1 < half) ? (pos_lo * inv_freq[c1]) : 0.0;
                double a1_hi = (c1 < half) ? (pos_hi * inv_freq[c1]) : 0.0;
                cos1_lo[off] = q4_f32_to_bf16(static_cast<float>(std::cos(a1_lo)));
                sin1_lo[off] = q4_f32_to_bf16(static_cast<float>(std::sin(a1_lo)));
                cos1_hi[off] = q4_f32_to_bf16(static_cast<float>(std::cos(a1_hi)));
                sin1_hi[off] = q4_f32_to_bf16(static_cast<float>(std::sin(a1_hi)));
            }
        }
    }
    return out;
}

static std::vector<uint16_t> q4_build_fwht_h32() {
    std::vector<uint16_t> out(2u * 1024u, 0u);
    uint16_t* h_tile = out.data();
    uint16_t* ht_tile = out.data() + 1024u;
    double signs[32];
    for (uint32_t i = 0u; i < 32u; ++i) {
        uint32_t x = (i + 1u) * 0x9E3779B9u;
        x ^= x >> 16;
        x *= 0x85EBCA6Bu;
        x ^= x >> 13;
        x *= 0xC2B2AE35u;
        x ^= x >> 16;
        signs[i] = (x & 1u) ? -1.0 : 1.0;
    }
    const double inv_s = 1.0 / std::sqrt(32.0);
    for (uint32_t r = 0u; r < 32u; ++r) {
        for (uint32_t c = 0u; c < 32u; ++c) {
            uint32_t v = r & c;
            uint32_t p = 0u;
            while (v != 0u) {
                p ^= (v & 1u);
                v >>= 1;
            }
            double val = signs[r] * (p ? -inv_s : inv_s);
            uint16_t bf = q4_f32_to_bf16(static_cast<float>(val));
            h_tile[bh_tile_elem_off(r, c)] = bf;
            ht_tile[bh_tile_elem_off(c, r)] = bf;
        }
    }
    return out;
}

static CoreRangeSet q4_crs_from_vec(const std::vector<CoreCoord>& cores) {
    if (cores.empty()) {
        return CoreRangeSet();
    }
    std::vector<CoreCoord> sorted = cores;
    std::sort(sorted.begin(), sorted.end(), [](const CoreCoord& a, const CoreCoord& b) {
        return (a.y != b.y) ? (a.y < b.y) : (a.x < b.x);
    });
    sorted.erase(std::unique(sorted.begin(), sorted.end()), sorted.end());
    struct Span { uint32_t x0, x1, y0, y1; };
    std::vector<Span> hspans;
    for (size_t i = 0u; i < sorted.size(); ) {
        uint32_t y = static_cast<uint32_t>(sorted[i].y);
        uint32_t x0 = static_cast<uint32_t>(sorted[i].x);
        uint32_t x1 = x0;
        ++i;
        while (i < sorted.size() && static_cast<uint32_t>(sorted[i].y) == y && static_cast<uint32_t>(sorted[i].x) == x1 + 1u) {
            x1 = static_cast<uint32_t>(sorted[i].x);
            ++i;
        }
        hspans.push_back(Span{x0, x1, y, y});
    }
    std::vector<Span> merged;
    for (const auto& sp : hspans) {
        bool did = false;
        for (auto& m : merged) {
            if (m.x0 == sp.x0 && m.x1 == sp.x1 && m.y1 + 1u == sp.y0) {
                m.y1 = sp.y1;
                did = true;
                break;
            }
        }
        if (!did) {
            merged.push_back(sp);
        }
    }
    std::set<CoreRange> s;
    for (const auto& m : merged) {
        s.emplace(CoreCoord{m.x0, m.y0}, CoreCoord{m.x1, m.y1});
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
    std::shared_ptr<distributed::MeshBuffer> hc_up_mix_buf;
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
    DenseWeight gdn_wqkvg;
    DenseWeight gdn_wqkvgba;
    DenseWeight gdn_wbeta;
    DenseWeight gdn_walpha;
    DenseWeight gdn_wba;
    DenseWeight gdn_wo;
    DenseWeight gqa_wq;
    DenseWeight gqa_wk;
    DenseWeight gqa_wv;
    DenseWeight gqa_wqkv;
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
    std::vector<float> stage_gdn_wqkv;
    std::vector<float> stage_gdn_wgate;
    std::vector<float> stage_gdn_wba;
    int stage_gdn_qkv_out = 0;
    int stage_gdn_gate_out = 0;
    int stage_gdn_ba_out = 0;
    int stage_gdn_in = 0;
    std::vector<float> stage_gqa_wq;
    std::vector<float> stage_gqa_wk;
    int stage_gqa_q_out = 0;
    int stage_gqa_k_out = 0;
    int stage_gqa_in = 0;
    std::vector<float> ssm_a_host;
    std::vector<float> ssm_dt_host;
    std::shared_ptr<distributed::MeshBuffer> sh_gu_buf;
    uint32_t sh_gu_kt = 0u;
    bool has_sh_gu = false;
};

struct DsLayerWeights {
    DenseWeight q;
    DenseWeight k;
    DenseWeight v;
    DenseWeight qkv;
    DenseWeight kv;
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
    std::shared_ptr<distributed::MeshBuffer> gu_buf;
    uint32_t gu_kt = 0u;
    uint32_t gu_pairs_per_bank = 0u;
    bool gu_is_bfp8 = false;
    uint32_t gu_tile_bytes = Q4_TILE_BFP4;
    std::vector<float> stage_q;
    std::vector<float> stage_k;
    int stage_q_out = 0;
    int stage_k_out = 0;
    int stage_qkv_in = 0;
    std::vector<float> stage_gate;
    int stage_gate_out = 0;
    int stage_gate_in = 0;
};

struct SeqState {
    bool initialized = false;
    bool last_verify_was_chain = false;
    bool last_verify_was_tree = false;
    uint32_t active_ssm_slot = 0u;
    int ds_kv_synced_pos = 0;
    std::shared_ptr<distributed::MeshBuffer> gdn_conv_state_all;
    std::shared_ptr<distributed::MeshBuffer> gdn_raw_tree_all;
    std::shared_ptr<distributed::MeshBuffer> gdn_ssm_state_all;
    std::shared_ptr<distributed::MeshBuffer> gdn_tree_states_all;
    std::shared_ptr<distributed::MeshBuffer> gdn_uk_tree_all;
    std::shared_ptr<distributed::MeshBuffer> gdn_a_tree_all;
    std::shared_ptr<distributed::MeshBuffer> tap_tree_all;
    std::vector<std::shared_ptr<distributed::MeshBuffer>> gdn_conv_state;
    std::vector<std::shared_ptr<distributed::MeshBuffer>> gdn_ssm_state;
    std::vector<std::vector<std::shared_ptr<distributed::MeshBuffer>>> gqa_k_slabs;
    std::vector<std::vector<std::shared_ptr<distributed::MeshBuffer>>> gqa_v_slabs;
    std::shared_ptr<distributed::MeshBuffer> kv_page_table_buf;
    std::vector<uint32_t> kv_page_table_host;
    uint32_t allocated_kv_slabs = 0u;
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
    int kv_tq_bits = 0;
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
    uint32_t ds_causal_block = 0u;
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
    std::shared_ptr<distributed::MeshBuffer> fwht_h32_buf;
    DenseWeight lm_head;
    DenseWeight ds_lm_head;
    std::vector<int32_t> ds_lm_id_map;
    DenseWeight out_hc_down;
    DenseWeight out_hc_up;
    VecWeight out_norm;
    VecWeight out_hc_norm;
    std::vector<LayerWeights> layers;
    std::vector<int> layer_gdn_idx;
    uint32_t n_gdn_layers = 0u;
    std::vector<int> layer_gqa_idx;
    uint32_t n_gqa_layers = 0u;
    std::shared_ptr<distributed::MeshBuffer> gdn_adt_table_buf;
    std::shared_ptr<distributed::MeshBuffer> gdn_wy_masks_buf;

    DenseWeight ds_fc;
    DenseWeight ds_sel_proj;
    VecWeight ds_hid_norm;
    VecWeight ds_out_norm;
    std::vector<DsLayerWeights> ds_layers;

    std::shared_ptr<distributed::MeshBuffer> ctrl_buf;
    std::shared_ptr<distributed::MeshBuffer> ple_emb_buf;
    std::shared_ptr<distributed::MeshBuffer> ple_emb_1t_buf;
    std::array<std::vector<uint32_t>, 64> ctrl_stage_ring;
    uint32_t ctrl_stage_idx = 0u;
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
    std::shared_ptr<distributed::MeshBuffer> gqa_v_rot_buf;
    std::shared_ptr<distributed::MeshBuffer> gqa_vr_buf;
    std::shared_ptr<distributed::MeshBuffer> gqa_splitk_buf;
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
    std::shared_ptr<distributed::MeshBuffer> streams_a_1t;
    std::shared_ptr<distributed::MeshBuffer> streams_b_1t;
    std::shared_ptr<distributed::MeshBuffer> norm_buf_1t;
    std::shared_ptr<distributed::MeshBuffer> cur_buf_1t;
    std::shared_ptr<distributed::MeshBuffer> delta_buf_1t;
    std::shared_ptr<distributed::MeshBuffer> hc_act_buf_1t;
    std::shared_ptr<distributed::MeshBuffer> ig_buf_1t;
    std::shared_ptr<distributed::MeshBuffer> attn_out_buf_1t;
    std::shared_ptr<distributed::MeshBuffer> moe_out_buf_1t;
    std::shared_ptr<distributed::MeshBuffer> sh_out_buf_1t;
    std::shared_ptr<distributed::MeshBuffer> sh_act_buf_1t;
    std::shared_ptr<distributed::MeshBuffer> router_logits_buf_1t;
    std::shared_ptr<distributed::MeshBuffer> out_normed_1t;
    std::shared_ptr<distributed::MeshBuffer> gdn_z_buf_1t;
    std::shared_ptr<distributed::MeshBuffer> gqa_qf_buf_1t;
    std::shared_ptr<distributed::MeshBuffer> gqa_kr_buf_1t;
    std::shared_ptr<distributed::MeshBuffer> gqa_vr_buf_1t;
    std::shared_ptr<distributed::MeshBuffer> moe_act_buf_b16;
    std::shared_ptr<distributed::MeshBuffer> moe_down_buf_b16;
    std::shared_ptr<distributed::MeshBuffer> lm_in_1t_buf;
    std::shared_ptr<distributed::MeshBuffer> lm_partial_buf;
    std::shared_ptr<distributed::MeshBuffer> lm_partial_top1_buf;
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
    uint32_t kv_mode_u32() const { return (kv_tq_bits == 3) ? 3u : ((kv_tq_bits == 4) ? 4u : 0u); }

    void ensure_kv_slabs(int seq_id, uint32_t need_tokens) {
        if (seq_id < 0 || seq_id >= static_cast<int>(Q4_MAX_SEQS) || n_gqa_layers == 0u) return;
        auto& sq = seqs[seq_id];
        if (!sq.initialized) return;
        uint32_t capped = (max_ctx > 0) ? std::min<uint32_t>(need_tokens, static_cast<uint32_t>(max_ctx)) : need_tokens;
        uint32_t need_slabs = std::max<uint32_t>(1u, (capped + BH_KV_SLAB_TOKENS - 1u) / BH_KV_SLAB_TOKENS);
        if (need_slabs > BH_MAX_KV_SLABS) need_slabs = BH_MAX_KV_SLABS;
        if (sq.allocated_kv_slabs >= need_slabs) return;

        auto& cq = dev->mesh_command_queue(0);
        distributed::Finish(cq);

        uint32_t kvm = kv_mode_u32();
        uint32_t nkh = static_cast<uint32_t>(n_head_kv);
        uint32_t blks_per_slab = nkh * BH_KV_SLAB_BLKS;
        uint32_t page_sz = (kvm == 3u) ? BH_TQ3_BLK_BYTES : ((kvm == 4u) ? Q4_TILE_BFP4 : Q4_TILE_BF16);
        uint64_t slab_bytes = (kvm == 3u)
            ? (static_cast<uint64_t>(blks_per_slab) * BH_TQ3_BLK_BYTES)
            : (static_cast<uint64_t>(blks_per_slab) * 8u * page_sz);
        uint64_t added = 0u;
        for (uint32_t s = sq.allocated_kv_slabs; s < need_slabs; ++s) {
            for (uint32_t g = 0u; g < n_gqa_layers; ++g) {
                auto kb = q4_make_dram(dev, slab_bytes, page_sz);
                auto vb = q4_make_dram(dev, slab_bytes, page_sz);
                added += kb->size() + vb->size();
                sq.gqa_k_slabs[g][s] = kb;
                sq.gqa_v_slabs[g][s] = vb;
                size_t pt_base = static_cast<size_t>(g) * (BH_KV_PAGE_TABLE_BYTES / 4u);
                sq.kv_page_table_host[pt_base + static_cast<size_t>(s) * 2u + 0u] = static_cast<uint32_t>(kb->address());
                sq.kv_page_table_host[pt_base + static_cast<size_t>(s) * 2u + 1u] = static_cast<uint32_t>(vb->address());
            }
        }
        sq.allocated_kv_slabs = need_slabs;
        rad_tt_shared_add_dram_bytes(added);
        distributed::EnqueueWriteMeshBuffer(cq, sq.kv_page_table_buf, sq.kv_page_table_host, true);
        double used_gb = static_cast<double>(rad_tt_dram_bytes_allocated()) / (1024.0 * 1024.0 * 1024.0);
        std::fprintf(stderr, "rad-tt-qwen4: kv_slabs seq=%d slabs=%u (+%.2f MB) dram_used=%.2f GiB\n",
            seq_id, sq.allocated_kv_slabs, static_cast<double>(added) / (1024.0 * 1024.0), used_gb);
        std::fflush(stderr);
    }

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
            lm_core_coords[b * 8u + 0u] = bank_core0[b];
            lm_core_coords[b * 8u + 1u] = bank_core1[b];
        }
        for (uint32_t s = 2u; s < 8u; ++s) {
            for (uint32_t b = 0u; b < BH_N_BANKS; ++b) {
                lm_core_coords[b * 8u + s] = pick_nearest((s & 1u) ? bank_core1[b] : bank_core0[b]);
            }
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
        uint32_t hct = hc_tiles();
        uint32_t et = embd_tiles();
        sq.gdn_conv_state.resize(n_layers);
        sq.gdn_ssm_state.resize(n_layers);
        sq.gqa_k_slabs.assign(n_gqa_layers, std::vector<std::shared_ptr<distributed::MeshBuffer>>(BH_MAX_KV_SLABS));
        sq.gqa_v_slabs.assign(n_gqa_layers, std::vector<std::shared_ptr<distributed::MeshBuffer>>(BH_MAX_KV_SLABS));
        sq.allocated_kv_slabs = 0u;
        sq.ple_conv_state.resize(n_layers);
        sq.gdn_raw_tree.resize(n_layers);
        sq.gdn_qkv_tree.resize(n_layers);
        sq.gdn_a_tree.resize(n_layers);
        sq.gdn_b_tree.resize(n_layers);
        sq.ple_gvn_tree.resize(n_layers);
        sq.tap_tree.resize(std::max<size_t>(1u, tap_layers.size()));
        uint64_t added = 0u;
        if (n_gqa_layers > 0u) {
            uint64_t pt_bytes = static_cast<uint64_t>(n_gqa_layers) * BH_KV_PAGE_TABLE_BYTES;
            sq.kv_page_table_buf = q4_make_dram(dev, pt_bytes, BH_KV_PAGE_TABLE_BYTES);
            sq.kv_page_table_host.assign(static_cast<size_t>(pt_bytes / 4u), 0u);
            added += sq.kv_page_table_buf->size();
        }
        if (n_gdn_layers > 0u) {
            sq.gdn_conv_state_all = q4_make_dram(dev, static_cast<uint64_t>(n_gdn_layers) * 256u * Q4_TILE_BF16, Q4_TILE_BF16);
            sq.gdn_raw_tree_all = q4_make_dram(dev, static_cast<uint64_t>(n_gdn_layers) * 256u * Q4_TILE_BF16, Q4_TILE_BF16);
            sq.gdn_ssm_state_all = q4_make_dram(dev, static_cast<uint64_t>(n_gdn_layers) * 512u * Q4_TILE_BF16, Q4_TILE_BF16);
            sq.gdn_uk_tree_all = q4_make_dram(dev, static_cast<uint64_t>(n_gdn_layers) * 256u * Q4_TILE_BF16, Q4_TILE_BF16);
            sq.gdn_a_tree_all = q4_make_dram(dev, static_cast<uint64_t>(n_gdn_layers) * Q4_TILE_BF16, Q4_TILE_BF16);
            added += sq.gdn_conv_state_all->size() + sq.gdn_raw_tree_all->size() +
                     sq.gdn_ssm_state_all->size() + sq.gdn_uk_tree_all->size() + sq.gdn_a_tree_all->size();
        }
        for (int li = 0; li < n_layers; ++li) {
            const auto& lw = layers[li];
            if (lw.has_gdn) {
                sq.gdn_conv_state[li] = sq.gdn_conv_state_all;
                sq.gdn_raw_tree[li] = sq.gdn_raw_tree_all;
                sq.gdn_ssm_state[li] = sq.gdn_ssm_state_all;
                sq.gdn_qkv_tree[li] = q4_make_dram(dev, 256u * Q4_TILE_BF16, Q4_TILE_BF16);
                sq.gdn_a_tree[li] = sq.gdn_a_tree_all;
                sq.gdn_b_tree[li] = q4_make_dram(dev, Q4_TILE_BF16, Q4_TILE_BF16);
                added += sq.gdn_qkv_tree[li]->size() + sq.gdn_b_tree[li]->size();
            }
            if (lw.has_ple) {
                sq.ple_conv_state[li] = q4_make_dram(dev, hct * Q4_TILE_BF16, Q4_TILE_BF16);
                sq.ple_gvn_tree[li] = q4_make_dram(dev, hct * Q4_TILE_BF16, Q4_TILE_BF16);
                added += sq.ple_conv_state[li]->size() + sq.ple_gvn_tree[li]->size();
            }
        }
        if (has_dstreamer && ds_n_layers > 0) {
            uint32_t ntaps = std::max<uint32_t>(1u, static_cast<uint32_t>(tap_layers.size()));
            sq.tap_tree_all = q4_make_dram(dev, static_cast<uint64_t>(ntaps) * et * Q4_TILE_BF16, Q4_TILE_BF16);
            added += sq.tap_tree_all->size();
            for (uint32_t ti = 0u; ti < ntaps; ++ti) {
                sq.tap_tree[ti] = sq.tap_tree_all;
            }
            sq.ds_tap_ring = q4_make_dram(dev, static_cast<uint64_t>(ntaps) * Q4_DS_RING_TILES * et * Q4_TILE_BF16, Q4_TILE_BF16);
            added += sq.ds_tap_ring->size();
            uint32_t d_kv_tiles = static_cast<uint32_t>(n_head_kv) * ds_d_tiles;
            sq.ds_k_ring.resize(ds_n_layers);
            sq.ds_v_ring.resize(ds_n_layers);
            for (int dl = 0; dl < ds_n_layers; ++dl) {
                sq.ds_k_ring[dl] = q4_make_dram(dev, static_cast<uint64_t>(Q4_DS_RING_TILES) * d_kv_tiles * Q4_TILE_BF16, Q4_TILE_BF16);
                sq.ds_v_ring[dl] = q4_make_dram(dev, static_cast<uint64_t>(Q4_DS_RING_TILES) * d_kv_tiles * Q4_TILE_BF16, Q4_TILE_BF16);
                added += sq.ds_k_ring[dl]->size() + sq.ds_v_ring[dl]->size();
            }
        }
        sq.active_ssm_slot = 0u;
        sq.last_verify_was_chain = false;
        sq.last_verify_was_tree = false;
        sq.ds_kv_synced_pos = 0;
        sq.initialized = true;
        rad_tt_shared_add_dram_bytes(added);
        ensure_kv_slabs(seq_id, BH_KV_SLAB_TOKENS);
    }

    void reset_seq_state(int seq_id) {
        if (seq_id < 0 || seq_id >= static_cast<int>(Q4_MAX_SEQS)) return;
        init_seq_state(seq_id);
        auto& sq = seqs[seq_id];
        sq.active_ssm_slot = 0u;
        sq.last_verify_was_chain = false;
        sq.last_verify_was_tree = false;
        sq.ds_kv_synced_pos = 0;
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
        uint32_t m_override,
        uint32_t mt = 1u
    ) {
        uint32_t et = embd_tiles();
        Program prog = CreateProgram(*dev);
        bool split_mt = (mt > 1u);
        auto [nc, all_cores, g1, g2, w1, w2] = split_work_to_cores(grid_size, split_mt ? mt : et);
        (void)nc;
        uint32_t max_w = split_mt ? et : std::max(w1, w2);
        uint32_t row_bytes = static_cast<uint32_t>(n_embd * 2);
        q4_add_cb(prog, all_cores, tt::CBIndex::c_0, sizeof(BhCtrlHeader), sizeof(BhCtrlHeader), tt::DataFormat::UInt32);
        q4_add_cb(prog, all_cores, tt::CBIndex::c_1, 16u * row_bytes, row_bytes, tt::DataFormat::Float16_b);
        q4_add_cb(prog, all_cores, tt::CBIndex::c_2, std::max(1u, max_w) * Q4_TILE_BF16, Q4_TILE_BF16, tt::DataFormat::Float16_b);
        std::vector<uint32_t> ct;
        TensorAccessorArgs(*ctrl).append_to(ct);
        TensorAccessorArgs(*embd).append_to(ct);
        TensorAccessorArgs(*cur).append_to(ct);
        TensorAccessorArgs(streams ? *streams : *cur).append_to(ct);
        auto k = CreateKernel(prog, q4_kpath("bh_qwen4/ops/embed_hc_init.cpp"), all_cores,
            DataMovementConfig{.processor = DataMovementProcessor::RISCV_0, .noc = NOC::RISCV_0_default, .compile_args = ct});
        uint32_t off = 0u;
        uint32_t st_addr = streams ? static_cast<uint32_t>(streams->address()) : 0u;
        for (const auto& [ranges, wpc] : {std::make_pair(g1, w1), std::make_pair(g2, w2)}) {
            if (!wpc) continue;
            for (const auto& r : ranges.ranges()) {
                for (const auto& c : r) {
                    SetRuntimeArgs(prog, k, c, {
                        static_cast<uint32_t>(ctrl->address()),
                        static_cast<uint32_t>(embd->address()),
                        static_cast<uint32_t>(cur->address()),
                        st_addr,
                        split_mt ? 0u : off,
                        split_mt ? et : wpc,
                        m_override,
                        split_mt ? off : 0u,
                        split_mt ? wpc : 1u
                    });
                    off += wpc;
                }
            }
        }
        distributed::MeshWorkload wl;
        wl.add_program(dev_range, std::move(prog));
        return wl;
    }

    distributed::MeshWorkload wl_hc_norm_par(
        const std::shared_ptr<distributed::MeshBuffer>& x,
        const std::shared_ptr<distributed::MeshBuffer>& w,
        const std::shared_ptr<distributed::MeshBuffer>& out,
        uint32_t n_streams,
        uint32_t n_tiles
    ) {
        uint32_t n_sub = 8u;
        std::vector<CoreCoord> cores;
        cores.reserve(n_streams * n_sub);
        for (uint32_t st = 0u; st < n_streams; ++st) {
            for (uint32_t sub = 0u; sub < n_sub; ++sub) {
                cores.push_back(CoreCoord{sub, st});
            }
        }
        CoreRangeSet all_cores = q4_crs_from_vec(cores);
        Program prog = CreateProgram(*dev);
        q4_add_cb(prog, all_cores, tt::CBIndex::c_0, 8u * Q4_TILE_BF16, Q4_TILE_BF16, tt::DataFormat::Float16_b);
        q4_add_cb(prog, all_cores, tt::CBIndex::c_1, 8u * Q4_TILE_BF16, Q4_TILE_BF16, tt::DataFormat::Float16_b);
        q4_add_cb(prog, all_cores, tt::CBIndex::c_2, Q4_TILE_BF16, Q4_TILE_BF16, tt::DataFormat::Float16_b);
        q4_add_cb(prog, all_cores, tt::CBIndex::c_8, 8u * Q4_TILE_BF16, Q4_TILE_BF16, tt::DataFormat::Float16_b);
        q4_add_cb(prog, all_cores, tt::CBIndex::c_9, Q4_TILE_BF16, Q4_TILE_BF16, tt::DataFormat::Float16_b);
        q4_add_cb(prog, all_cores, tt::CBIndex::c_16, 8u * Q4_TILE_BF16, Q4_TILE_BF16, tt::DataFormat::Float16_b);
        q4_add_cb(prog, all_cores, tt::CBIndex::c_17, Q4_TILE_BF16, Q4_TILE_BF16, tt::DataFormat::Float16_b);
        q4_add_cb(prog, all_cores, tt::CBIndex::c_18, Q4_TILE_BF16, Q4_TILE_BF16, tt::DataFormat::Float16_b);
        q4_add_cb(prog, all_cores, tt::CBIndex::c_25, 8u * Q4_TILE_BF16, Q4_TILE_BF16, tt::DataFormat::Float16_b);
        q4_add_cb(prog, all_cores, tt::CBIndex::c_26, 2u * Q4_TILE_BF16, Q4_TILE_BF16, tt::DataFormat::Float16_b);
        uint32_t gather_sem = CreateSemaphore(prog, all_cores, 0u);
        uint32_t mcast_ready_sem = CreateSemaphore(prog, all_cores, 0u);
        uint32_t mcast_recv_sem = CreateSemaphore(prog, all_cores, 0u);
        uint32_t valid_sem = CreateSemaphore(prog, all_cores, 1u);
        uint32_t eps_b = q4_f32_bits(rms_eps);
        uint32_t inv_n_b = q4_f32_bits(1.0f / static_cast<float>(n_tiles * 32u));
        std::vector<uint32_t> rct = {9u, 0u, inv_n_b};
        TensorAccessorArgs(*x).append_to(rct);
        TensorAccessorArgs(*w).append_to(rct);
        std::vector<uint32_t> wct = {9u, 0u};
        TensorAccessorArgs(*out).append_to(wct);
        std::vector<uint32_t> cct = {9u, 0u, eps_b};
        auto rd = CreateKernel(prog, q4_kpath("bh_qwen4/ops/reader_hc.cpp"), all_cores,
            DataMovementConfig{.processor = DataMovementProcessor::RISCV_0, .noc = NOC::NOC_0, .compile_args = rct});
        auto wr = CreateKernel(prog, q4_kpath("bh_qwen4/ops/writer_hc.cpp"), all_cores,
            DataMovementConfig{.processor = DataMovementProcessor::RISCV_1, .noc = NOC::NOC_1, .compile_args = wct});
        auto cp = CreateKernel(prog, q4_kpath("bh_qwen4/ops/compute_hc.cpp"), all_cores,
            ComputeConfig{.math_fidelity = MathFidelity::HiFi2, .compile_args = cct});
        for (uint32_t st = 0u; st < n_streams; ++st) {
            CoreCoord s0_phys = dev->worker_core_from_logical_core({0u, st});
            CoreCoord p0 = dev->worker_core_from_logical_core({1u, st});
            CoreCoord p1 = dev->worker_core_from_logical_core({n_sub - 1u, st});
            uint32_t mx0 = static_cast<uint32_t>(std::max(p0.x, p1.x));
            uint32_t my0 = static_cast<uint32_t>(std::max(p0.y, p1.y));
            uint32_t mx1 = static_cast<uint32_t>(std::min(p0.x, p1.x));
            uint32_t my1 = static_cast<uint32_t>(std::min(p0.y, p1.y));
            for (uint32_t sub = 0u; sub < n_sub; ++sub) {
                CoreCoord c{sub, st};
                SetRuntimeArgs(prog, rd, c, {static_cast<uint32_t>(x->address()), static_cast<uint32_t>(w->address()), st, sub * 8u});
                SetRuntimeArgs(prog, wr, c, {
                    static_cast<uint32_t>(out->address()), st, sub, n_sub,
                    static_cast<uint32_t>(s0_phys.x), static_cast<uint32_t>(s0_phys.y),
                    mx0, my0, mx1, my1, n_sub - 1u,
                    gather_sem, mcast_ready_sem, mcast_recv_sem, valid_sem
                });
                SetRuntimeArgs(prog, cp, c, {sub == 0u ? 1u : 0u});
            }
        }
        distributed::MeshWorkload wl;
        wl.add_program(dev_range, std::move(prog));
        return wl;
    }

    distributed::MeshWorkload wl_hc_inject_norm_par(
        const std::shared_ptr<distributed::MeshBuffer>& st_in,
        const std::shared_ptr<distributed::MeshBuffer>& delta,
        const std::shared_ptr<distributed::MeshBuffer>& ig,
        const std::shared_ptr<distributed::MeshBuffer>& st_out,
        const std::shared_ptr<distributed::MeshBuffer>& w_norm,
        const std::shared_ptr<distributed::MeshBuffer>& norm_out
    ) {
        uint32_t n_streams = 4u;
        uint32_t n_sub = 8u;
        std::vector<CoreCoord> cores;
        cores.reserve(n_streams * n_sub);
        for (uint32_t st = 0u; st < n_streams; ++st) {
            for (uint32_t sub = 0u; sub < n_sub; ++sub) {
                cores.push_back(CoreCoord{sub, st});
            }
        }
        CoreRangeSet all_cores = q4_crs_from_vec(cores);
        Program prog = CreateProgram(*dev);
        q4_add_cb(prog, all_cores, tt::CBIndex::c_0, 8u * Q4_TILE_BF16, Q4_TILE_BF16, tt::DataFormat::Float16_b);
        q4_add_cb(prog, all_cores, tt::CBIndex::c_1, 8u * Q4_TILE_BF16, Q4_TILE_BF16, tt::DataFormat::Float16_b);
        q4_add_cb(prog, all_cores, tt::CBIndex::c_2, Q4_TILE_BF16, Q4_TILE_BF16, tt::DataFormat::Float16_b);
        q4_add_cb(prog, all_cores, tt::CBIndex::c_3, 8u * Q4_TILE_BF16, Q4_TILE_BF16, tt::DataFormat::Float16_b);
        q4_add_cb(prog, all_cores, tt::CBIndex::c_5, Q4_TILE_BF16, Q4_TILE_BF16, tt::DataFormat::Float16_b);
        q4_add_cb(prog, all_cores, tt::CBIndex::c_7, Q4_TILE_BF16, Q4_TILE_BF16, tt::DataFormat::Float16_b);
        q4_add_cb(prog, all_cores, tt::CBIndex::c_8, 8u * Q4_TILE_BF16, Q4_TILE_BF16, tt::DataFormat::Float16_b);
        q4_add_cb(prog, all_cores, tt::CBIndex::c_9, Q4_TILE_BF16, Q4_TILE_BF16, tt::DataFormat::Float16_b);
        q4_add_cb(prog, all_cores, tt::CBIndex::c_16, 8u * Q4_TILE_BF16, Q4_TILE_BF16, tt::DataFormat::Float16_b);
        q4_add_cb(prog, all_cores, tt::CBIndex::c_17, Q4_TILE_BF16, Q4_TILE_BF16, tt::DataFormat::Float16_b);
        q4_add_cb(prog, all_cores, tt::CBIndex::c_18, Q4_TILE_BF16, Q4_TILE_BF16, tt::DataFormat::Float16_b);
        q4_add_cb(prog, all_cores, tt::CBIndex::c_19, 8u * Q4_TILE_BF16, Q4_TILE_BF16, tt::DataFormat::Float16_b);
        q4_add_cb(prog, all_cores, tt::CBIndex::c_24, 8u * Q4_TILE_BF16, Q4_TILE_BF16, tt::DataFormat::Float16_b);
        q4_add_cb(prog, all_cores, tt::CBIndex::c_25, 8u * Q4_TILE_BF16, Q4_TILE_BF16, tt::DataFormat::Float16_b);
        q4_add_cb(prog, all_cores, tt::CBIndex::c_26, 2u * Q4_TILE_BF16, Q4_TILE_BF16, tt::DataFormat::Float16_b);
        uint32_t gather_sem = CreateSemaphore(prog, all_cores, 0u);
        uint32_t mcast_ready_sem = CreateSemaphore(prog, all_cores, 0u);
        uint32_t mcast_recv_sem = CreateSemaphore(prog, all_cores, 0u);
        uint32_t valid_sem = CreateSemaphore(prog, all_cores, 1u);
        uint32_t eps_b = q4_f32_bits(rms_eps);
        uint32_t inv_n_b = q4_f32_bits(1.0f / 2048.0f);
        std::vector<uint32_t> rct = {9u, 1u, inv_n_b};
        TensorAccessorArgs(*st_in).append_to(rct);
        TensorAccessorArgs(*delta).append_to(rct);
        TensorAccessorArgs(*ig).append_to(rct);
        TensorAccessorArgs(*w_norm).append_to(rct);
        std::vector<uint32_t> wct = {9u, 1u};
        TensorAccessorArgs(*st_out).append_to(wct);
        TensorAccessorArgs(*norm_out).append_to(wct);
        std::vector<uint32_t> cct = {9u, 1u, eps_b};
        auto rd = CreateKernel(prog, q4_kpath("bh_qwen4/ops/reader_hc.cpp"), all_cores,
            DataMovementConfig{.processor = DataMovementProcessor::RISCV_0, .noc = NOC::NOC_0, .compile_args = rct});
        auto wr = CreateKernel(prog, q4_kpath("bh_qwen4/ops/writer_hc.cpp"), all_cores,
            DataMovementConfig{.processor = DataMovementProcessor::RISCV_1, .noc = NOC::NOC_1, .compile_args = wct});
        auto cp = CreateKernel(prog, q4_kpath("bh_qwen4/ops/compute_hc.cpp"), all_cores,
            ComputeConfig{.math_fidelity = MathFidelity::HiFi2, .compile_args = cct});
        for (uint32_t st = 0u; st < n_streams; ++st) {
            CoreCoord s0_phys = dev->worker_core_from_logical_core({0u, st});
            CoreCoord p0 = dev->worker_core_from_logical_core({1u, st});
            CoreCoord p1 = dev->worker_core_from_logical_core({n_sub - 1u, st});
            uint32_t mx0 = static_cast<uint32_t>(std::max(p0.x, p1.x));
            uint32_t my0 = static_cast<uint32_t>(std::max(p0.y, p1.y));
            uint32_t mx1 = static_cast<uint32_t>(std::min(p0.x, p1.x));
            uint32_t my1 = static_cast<uint32_t>(std::min(p0.y, p1.y));
            for (uint32_t sub = 0u; sub < n_sub; ++sub) {
                CoreCoord c{sub, st};
                SetRuntimeArgs(prog, rd, c, {
                    static_cast<uint32_t>(st_in->address()),
                    static_cast<uint32_t>(delta->address()),
                    static_cast<uint32_t>(ig->address()),
                    static_cast<uint32_t>(w_norm->address()),
                    st, sub * 8u
                });
                SetRuntimeArgs(prog, wr, c, {
                    static_cast<uint32_t>(st_out->address()),
                    static_cast<uint32_t>(norm_out->address()),
                    st, sub, n_sub,
                    static_cast<uint32_t>(s0_phys.x), static_cast<uint32_t>(s0_phys.y),
                    mx0, my0, mx1, my1, n_sub - 1u,
                    gather_sem, mcast_ready_sem, mcast_recv_sem, valid_sem
                });
                SetRuntimeArgs(prog, cp, c, {sub == 0u ? 1u : 0u});
            }
        }
        distributed::MeshWorkload wl;
        wl.add_program(dev_range, std::move(prog));
        return wl;
    }

    distributed::MeshWorkload wl_hc_post_ffn_norm_par(
        const std::shared_ptr<distributed::MeshBuffer>& rl,
        const std::shared_ptr<distributed::MeshBuffer>& moe_out,
        const std::shared_ptr<distributed::MeshBuffer>& sh_out,
        const std::shared_ptr<distributed::MeshBuffer>& ig,
        const std::shared_ptr<distributed::MeshBuffer>& st_in,
        const std::shared_ptr<distributed::MeshBuffer>& st_out,
        const std::shared_ptr<distributed::MeshBuffer>& w_norm,
        const std::shared_ptr<distributed::MeshBuffer>& norm_out
    ) {
        uint32_t n_streams = 4u;
        uint32_t n_sub = 8u;
        std::vector<CoreCoord> cores;
        cores.reserve(n_streams * n_sub);
        for (uint32_t st = 0u; st < n_streams; ++st) {
            for (uint32_t sub = 0u; sub < n_sub; ++sub) {
                cores.push_back(CoreCoord{sub, st});
            }
        }
        CoreRangeSet all_cores = q4_crs_from_vec(cores);
        Program prog = CreateProgram(*dev);
        q4_add_cb(prog, all_cores, tt::CBIndex::c_0, 8u * Q4_TILE_BF16, Q4_TILE_BF16, tt::DataFormat::Float16_b);
        q4_add_cb(prog, all_cores, tt::CBIndex::c_1, 8u * Q4_TILE_BF16, Q4_TILE_BF16, tt::DataFormat::Float16_b);
        q4_add_cb(prog, all_cores, tt::CBIndex::c_2, Q4_TILE_BF16, Q4_TILE_BF16, tt::DataFormat::Float16_b);
        q4_add_cb(prog, all_cores, tt::CBIndex::c_3, 8u * Q4_TILE_BF16, Q4_TILE_BF16, tt::DataFormat::Float16_b);
        q4_add_cb(prog, all_cores, tt::CBIndex::c_4, 8u * Q4_TILE_BF16, Q4_TILE_BF16, tt::DataFormat::Float16_b);
        q4_add_cb(prog, all_cores, tt::CBIndex::c_5, Q4_TILE_BF16, Q4_TILE_BF16, tt::DataFormat::Float16_b);
        q4_add_cb(prog, all_cores, tt::CBIndex::c_6, Q4_TILE_BF16, Q4_TILE_BF16, tt::DataFormat::Float16_b);
        q4_add_cb(prog, all_cores, tt::CBIndex::c_7, Q4_TILE_BF16, Q4_TILE_BF16, tt::DataFormat::Float16_b);
        q4_add_cb(prog, all_cores, tt::CBIndex::c_8, 8u * Q4_TILE_BF16, Q4_TILE_BF16, tt::DataFormat::Float16_b);
        q4_add_cb(prog, all_cores, tt::CBIndex::c_9, Q4_TILE_BF16, Q4_TILE_BF16, tt::DataFormat::Float16_b);
        q4_add_cb(prog, all_cores, tt::CBIndex::c_16, 8u * Q4_TILE_BF16, Q4_TILE_BF16, tt::DataFormat::Float16_b);
        q4_add_cb(prog, all_cores, tt::CBIndex::c_17, Q4_TILE_BF16, Q4_TILE_BF16, tt::DataFormat::Float16_b);
        q4_add_cb(prog, all_cores, tt::CBIndex::c_18, Q4_TILE_BF16, Q4_TILE_BF16, tt::DataFormat::Float16_b);
        q4_add_cb(prog, all_cores, tt::CBIndex::c_19, 8u * Q4_TILE_BF16, Q4_TILE_BF16, tt::DataFormat::Float16_b);
        q4_add_cb(prog, all_cores, tt::CBIndex::c_24, 8u * Q4_TILE_BF16, Q4_TILE_BF16, tt::DataFormat::Float16_b);
        q4_add_cb(prog, all_cores, tt::CBIndex::c_25, 8u * Q4_TILE_BF16, Q4_TILE_BF16, tt::DataFormat::Float16_b);
        q4_add_cb(prog, all_cores, tt::CBIndex::c_26, 2u * Q4_TILE_BF16, Q4_TILE_BF16, tt::DataFormat::Float16_b);
        q4_add_cb(prog, all_cores, tt::CBIndex::c_27, Q4_TILE_BF16, Q4_TILE_BF16, tt::DataFormat::Float16_b);
        uint32_t gather_sem = CreateSemaphore(prog, all_cores, 0u);
        uint32_t mcast_ready_sem = CreateSemaphore(prog, all_cores, 0u);
        uint32_t mcast_recv_sem = CreateSemaphore(prog, all_cores, 0u);
        uint32_t valid_sem = CreateSemaphore(prog, all_cores, 1u);
        uint32_t eps_b = q4_f32_bits(rms_eps);
        uint32_t inv_n_b = q4_f32_bits(1.0f / 2048.0f);
        std::vector<uint32_t> rct = {9u, 2u, inv_n_b};
        TensorAccessorArgs(*rl).append_to(rct);
        TensorAccessorArgs(*moe_out).append_to(rct);
        TensorAccessorArgs(*sh_out).append_to(rct);
        TensorAccessorArgs(*ig).append_to(rct);
        TensorAccessorArgs(*st_in).append_to(rct);
        TensorAccessorArgs(*w_norm).append_to(rct);
        std::vector<uint32_t> wct = {9u, 2u};
        TensorAccessorArgs(*st_out).append_to(wct);
        TensorAccessorArgs(*norm_out).append_to(wct);
        std::vector<uint32_t> cct = {9u, 2u, eps_b};
        auto rd = CreateKernel(prog, q4_kpath("bh_qwen4/ops/reader_hc.cpp"), all_cores,
            DataMovementConfig{.processor = DataMovementProcessor::RISCV_0, .noc = NOC::NOC_0, .compile_args = rct});
        auto wr = CreateKernel(prog, q4_kpath("bh_qwen4/ops/writer_hc.cpp"), all_cores,
            DataMovementConfig{.processor = DataMovementProcessor::RISCV_1, .noc = NOC::NOC_1, .compile_args = wct});
        auto cp = CreateKernel(prog, q4_kpath("bh_qwen4/ops/compute_hc.cpp"), all_cores,
            ComputeConfig{.math_fidelity = MathFidelity::HiFi2, .compile_args = cct});
        for (uint32_t st = 0u; st < n_streams; ++st) {
            CoreCoord s0_phys = dev->worker_core_from_logical_core({0u, st});
            CoreCoord p0 = dev->worker_core_from_logical_core({1u, st});
            CoreCoord p1 = dev->worker_core_from_logical_core({n_sub - 1u, st});
            uint32_t mx0 = static_cast<uint32_t>(std::max(p0.x, p1.x));
            uint32_t my0 = static_cast<uint32_t>(std::max(p0.y, p1.y));
            uint32_t mx1 = static_cast<uint32_t>(std::min(p0.x, p1.x));
            uint32_t my1 = static_cast<uint32_t>(std::min(p0.y, p1.y));
            for (uint32_t sub = 0u; sub < n_sub; ++sub) {
                CoreCoord c{sub, st};
                SetRuntimeArgs(prog, rd, c, {
                    static_cast<uint32_t>(rl->address()),
                    static_cast<uint32_t>(moe_out->address()),
                    static_cast<uint32_t>(sh_out->address()),
                    static_cast<uint32_t>(ig->address()),
                    static_cast<uint32_t>(st_in->address()),
                    static_cast<uint32_t>(w_norm->address()),
                    st, sub * 8u
                });
                SetRuntimeArgs(prog, wr, c, {
                    static_cast<uint32_t>(st_out->address()),
                    static_cast<uint32_t>(norm_out->address()),
                    st, sub, n_sub,
                    static_cast<uint32_t>(s0_phys.x), static_cast<uint32_t>(s0_phys.y),
                    mx0, my0, mx1, my1, n_sub - 1u,
                    gather_sem, mcast_ready_sem, mcast_recv_sem, valid_sem
                });
                SetRuntimeArgs(prog, cp, c, {sub == 0u ? 1u : 0u});
            }
        }
        distributed::MeshWorkload wl;
        wl.add_program(dev_range, std::move(prog));
        return wl;
    }

    distributed::MeshWorkload wl_hc_inject_norm_pf(
        const std::shared_ptr<distributed::MeshBuffer>& st_in,
        const std::shared_ptr<distributed::MeshBuffer>& delta,
        const std::shared_ptr<distributed::MeshBuffer>& ig,
        const std::shared_ptr<distributed::MeshBuffer>& st_out,
        const std::shared_ptr<distributed::MeshBuffer>& w_norm,
        const std::shared_ptr<distributed::MeshBuffer>& norm_out,
        uint32_t n_streams,
        uint32_t n_tiles,
        uint32_t mt
    ) {
        std::vector<std::array<CoreCoord, 4>> groups;
        uint32_t gx = static_cast<uint32_t>(grid_size.x);
        uint32_t gy = static_cast<uint32_t>(grid_size.y);
        for (uint32_t y0 = 0u; y0 + 4u <= gy; y0 += 4u) {
            for (uint32_t x = 0u; x < gx; ++x) {
                groups.push_back({CoreCoord{x, y0}, CoreCoord{x, y0 + 1u}, CoreCoord{x, y0 + 2u}, CoreCoord{x, y0 + 3u}});
            }
        }
        uint32_t rem_y = (gy / 4u) * 4u;
        for (uint32_t y = rem_y; y < gy; ++y) {
            for (uint32_t x0 = 0u; x0 + 4u <= gx; x0 += 4u) {
                groups.push_back({CoreCoord{x0, y}, CoreCoord{x0 + 1u, y}, CoreCoord{x0 + 2u, y}, CoreCoord{x0 + 3u, y}});
            }
        }
        uint32_t n_grp = std::min<uint32_t>(mt, static_cast<uint32_t>(groups.size()));
        if (n_grp == 0u) n_grp = 1u;
        std::vector<CoreCoord> all_vec, s_vec, r_vec;
        all_vec.reserve(n_grp * 4u);
        for (uint32_t g = 0u; g < n_grp; ++g) {
            for (uint32_t st = 0u; st < 4u; ++st) {
                CoreCoord c = groups[g][st];
                all_vec.push_back(c);
                if (st == 0u) s_vec.push_back(c); else r_vec.push_back(c);
            }
        }
        CoreRangeSet all_cores = q4_crs_from_vec(all_vec);
        Program prog = CreateProgram(*dev);
        uint32_t chunk_w = std::min<uint32_t>(8u, n_tiles);
        q4_add_cb(prog, all_cores, tt::CBIndex::c_0, 2u * chunk_w * Q4_TILE_BF16, Q4_TILE_BF16, tt::DataFormat::Float16_b);
        q4_add_cb(prog, all_cores, tt::CBIndex::c_1, 2u * chunk_w * Q4_TILE_BF16, Q4_TILE_BF16, tt::DataFormat::Float16_b);
        q4_add_cb(prog, all_cores, tt::CBIndex::c_2, Q4_TILE_BF16, Q4_TILE_BF16, tt::DataFormat::Float16_b);
        q4_add_cb(prog, all_cores, tt::CBIndex::c_3, n_tiles * Q4_TILE_BF16, Q4_TILE_BF16, tt::DataFormat::Float16_b);
        q4_add_cb(prog, all_cores, tt::CBIndex::c_4, Q4_TILE_BF16, Q4_TILE_BF16, tt::DataFormat::Float16_b);
        q4_add_cb(prog, all_cores, tt::CBIndex::c_5, Q4_TILE_BF16, Q4_TILE_BF16, tt::DataFormat::Float16_b);
        q4_add_cb(prog, all_cores, tt::CBIndex::c_16, 2u * chunk_w * Q4_TILE_BF16, Q4_TILE_BF16, tt::DataFormat::Float16_b);
        q4_add_cb(prog, all_cores, tt::CBIndex::c_17, 2u * chunk_w * Q4_TILE_BF16, Q4_TILE_BF16, tt::DataFormat::Float16_b);
        q4_add_cb(prog, all_cores, tt::CBIndex::c_24, Q4_TILE_BF16, Q4_TILE_BF16, tt::DataFormat::Float16_b);
        q4_add_cb(prog, all_cores, tt::CBIndex::c_25, Q4_TILE_BF16, Q4_TILE_BF16, tt::DataFormat::Float16_b);
        q4_add_cb(prog, all_cores, tt::CBIndex::c_26, chunk_w * Q4_TILE_BF16, Q4_TILE_BF16, tt::DataFormat::Float16_b);
        q4_add_cb(prog, all_cores, tt::CBIndex::c_27, n_tiles * Q4_TILE_BF16, Q4_TILE_BF16, tt::DataFormat::Float16_b);
        q4_add_cb(prog, all_cores, tt::CBIndex::c_29, Q4_TILE_BF16, Q4_TILE_BF16, tt::DataFormat::Float16_b);
        uint32_t sender_sem = CreateSemaphore(prog, all_cores, 0u);
        uint32_t recv_sem = CreateSemaphore(prog, all_cores, 0u);
        uint32_t valid_sem = CreateSemaphore(prog, all_cores, 1u);
        uint32_t eps_b = q4_f32_bits(rms_eps);
        uint32_t inv_n_b = q4_f32_bits(1.0f / static_cast<float>(n_tiles * 32u));
        std::vector<uint32_t> rct_s = {7u, n_streams, n_tiles, inv_n_b, 1u};
        TensorAccessorArgs(*st_in).append_to(rct_s);
        TensorAccessorArgs(*delta).append_to(rct_s);
        TensorAccessorArgs(*ig).append_to(rct_s);
        TensorAccessorArgs(*w_norm).append_to(rct_s);
        std::vector<uint32_t> rct_r = {7u, n_streams, n_tiles, inv_n_b, 2u};
        TensorAccessorArgs(*st_in).append_to(rct_r);
        TensorAccessorArgs(*delta).append_to(rct_r);
        TensorAccessorArgs(*ig).append_to(rct_r);
        TensorAccessorArgs(*w_norm).append_to(rct_r);
        std::vector<uint32_t> wct = {7u, n_streams, n_tiles};
        TensorAccessorArgs(*st_out).append_to(wct);
        TensorAccessorArgs(*norm_out).append_to(wct);
        std::vector<uint32_t> cct = {7u, n_streams, n_tiles, eps_b};
        auto rd_s = CreateKernel(prog, q4_kpath("bh_qwen4/ops/reader_hc.cpp"), q4_crs_from_vec(s_vec),
            DataMovementConfig{.processor = DataMovementProcessor::RISCV_0, .noc = NOC::NOC_0, .compile_args = rct_s});
        auto rd_r = CreateKernel(prog, q4_kpath("bh_qwen4/ops/reader_hc.cpp"), q4_crs_from_vec(r_vec),
            DataMovementConfig{.processor = DataMovementProcessor::RISCV_0, .noc = NOC::NOC_0, .compile_args = rct_r});
        auto wr = CreateKernel(prog, q4_kpath("bh_qwen4/ops/writer_hc.cpp"), all_cores,
            DataMovementConfig{.processor = DataMovementProcessor::RISCV_1, .noc = NOC::NOC_1, .compile_args = wct});
        auto cp = CreateKernel(prog, q4_kpath("bh_qwen4/ops/compute_hc.cpp"), all_cores,
            ComputeConfig{.math_fidelity = MathFidelity::HiFi2, .compile_args = cct});
        uint32_t base_tm = mt / n_grp;
        uint32_t rem_tm = mt % n_grp;
        for (uint32_t g = 0u; g < n_grp; ++g) {
            uint32_t tm0 = g * base_tm + std::min(g, rem_tm);
            uint32_t ntm = base_tm + ((g < rem_tm) ? 1u : 0u);
            CoreCoord s_phys = dev->worker_core_from_logical_core(groups[g][0]);
            CoreCoord p0 = dev->worker_core_from_logical_core(groups[g][1]);
            CoreCoord p1 = dev->worker_core_from_logical_core(groups[g][3]);
            uint32_t mx0 = static_cast<uint32_t>(std::min(p0.x, p1.x));
            uint32_t my0 = static_cast<uint32_t>(std::min(p0.y, p1.y));
            uint32_t mx1 = static_cast<uint32_t>(std::max(p0.x, p1.x));
            uint32_t my1 = static_cast<uint32_t>(std::max(p0.y, p1.y));
            for (uint32_t st = 0u; st < 4u; ++st) {
                CoreCoord c = groups[g][st];
                SetRuntimeArgs(prog, (st == 0u) ? rd_s : rd_r, c, {
                    static_cast<uint32_t>(st_in->address()),
                    static_cast<uint32_t>(delta->address()),
                    static_cast<uint32_t>(ig->address()),
                    static_cast<uint32_t>(w_norm->address()),
                    st, tm0, ntm,
                    mx0, my0, mx1, my1, 3u,
                    static_cast<uint32_t>(s_phys.x),
                    static_cast<uint32_t>(s_phys.y),
                    sender_sem, recv_sem, valid_sem
                });
                SetRuntimeArgs(prog, wr, c, {
                    static_cast<uint32_t>(st_out->address()),
                    static_cast<uint32_t>(norm_out->address()),
                    st, tm0, ntm
                });
                SetRuntimeArgs(prog, cp, c, {ntm});
            }
        }
        distributed::MeshWorkload wl;
        wl.add_program(dev_range, std::move(prog));
        return wl;
    }

    distributed::MeshWorkload wl_hc_post_ffn_norm_pf(
        const std::shared_ptr<distributed::MeshBuffer>& rl,
        const std::shared_ptr<distributed::MeshBuffer>& moe_out,
        const std::shared_ptr<distributed::MeshBuffer>& sh_out,
        const std::shared_ptr<distributed::MeshBuffer>& ig,
        const std::shared_ptr<distributed::MeshBuffer>& st_in,
        const std::shared_ptr<distributed::MeshBuffer>& st_out,
        const std::shared_ptr<distributed::MeshBuffer>& w_norm,
        const std::shared_ptr<distributed::MeshBuffer>& norm_out,
        uint32_t n_streams,
        uint32_t n_tiles,
        uint32_t mt,
        uint32_t router_nt
    ) {
        std::vector<std::array<CoreCoord, 4>> groups;
        uint32_t gx = static_cast<uint32_t>(grid_size.x);
        uint32_t gy = static_cast<uint32_t>(grid_size.y);
        for (uint32_t y0 = 0u; y0 + 4u <= gy; y0 += 4u) {
            for (uint32_t x = 0u; x < gx; ++x) {
                groups.push_back({CoreCoord{x, y0}, CoreCoord{x, y0 + 1u}, CoreCoord{x, y0 + 2u}, CoreCoord{x, y0 + 3u}});
            }
        }
        uint32_t rem_y = (gy / 4u) * 4u;
        for (uint32_t y = rem_y; y < gy; ++y) {
            for (uint32_t x0 = 0u; x0 + 4u <= gx; x0 += 4u) {
                groups.push_back({CoreCoord{x0, y}, CoreCoord{x0 + 1u, y}, CoreCoord{x0 + 2u, y}, CoreCoord{x0 + 3u, y}});
            }
        }
        uint32_t n_grp = std::min<uint32_t>(mt, static_cast<uint32_t>(groups.size()));
        if (n_grp == 0u) n_grp = 1u;
        std::vector<CoreCoord> all_vec, s_vec, r_vec;
        all_vec.reserve(n_grp * 4u);
        for (uint32_t g = 0u; g < n_grp; ++g) {
            for (uint32_t st = 0u; st < 4u; ++st) {
                CoreCoord c = groups[g][st];
                all_vec.push_back(c);
                if (st == 0u) s_vec.push_back(c); else r_vec.push_back(c);
            }
        }
        CoreRangeSet all_cores = q4_crs_from_vec(all_vec);
        Program prog = CreateProgram(*dev);
        uint32_t chunk_w = std::min<uint32_t>(8u, n_tiles);
        q4_add_cb(prog, all_cores, tt::CBIndex::c_0, 2u * chunk_w * Q4_TILE_BF16, Q4_TILE_BF16, tt::DataFormat::Float16_b);
        q4_add_cb(prog, all_cores, tt::CBIndex::c_1, 2u * chunk_w * Q4_TILE_BF16, Q4_TILE_BF16, tt::DataFormat::Float16_b);
        q4_add_cb(prog, all_cores, tt::CBIndex::c_2, Q4_TILE_BF16, Q4_TILE_BF16, tt::DataFormat::Float16_b);
        q4_add_cb(prog, all_cores, tt::CBIndex::c_3, n_tiles * Q4_TILE_BF16, Q4_TILE_BF16, tt::DataFormat::Float16_b);
        q4_add_cb(prog, all_cores, tt::CBIndex::c_4, Q4_TILE_BF16, Q4_TILE_BF16, tt::DataFormat::Float16_b);
        q4_add_cb(prog, all_cores, tt::CBIndex::c_5, Q4_TILE_BF16, Q4_TILE_BF16, tt::DataFormat::Float16_b);
        q4_add_cb(prog, all_cores, tt::CBIndex::c_6, Q4_TILE_BF16, Q4_TILE_BF16, tt::DataFormat::Float16_b);
        q4_add_cb(prog, all_cores, tt::CBIndex::c_7, 2u * chunk_w * Q4_TILE_BF16, Q4_TILE_BF16, tt::DataFormat::Float16_b);
        q4_add_cb(prog, all_cores, tt::CBIndex::c_16, 2u * chunk_w * Q4_TILE_BF16, Q4_TILE_BF16, tt::DataFormat::Float16_b);
        q4_add_cb(prog, all_cores, tt::CBIndex::c_17, 2u * chunk_w * Q4_TILE_BF16, Q4_TILE_BF16, tt::DataFormat::Float16_b);
        q4_add_cb(prog, all_cores, tt::CBIndex::c_24, Q4_TILE_BF16, Q4_TILE_BF16, tt::DataFormat::Float16_b);
        q4_add_cb(prog, all_cores, tt::CBIndex::c_25, Q4_TILE_BF16, Q4_TILE_BF16, tt::DataFormat::Float16_b);
        q4_add_cb(prog, all_cores, tt::CBIndex::c_26, chunk_w * Q4_TILE_BF16, Q4_TILE_BF16, tt::DataFormat::Float16_b);
        q4_add_cb(prog, all_cores, tt::CBIndex::c_27, n_tiles * Q4_TILE_BF16, Q4_TILE_BF16, tt::DataFormat::Float16_b);
        q4_add_cb(prog, all_cores, tt::CBIndex::c_28, Q4_TILE_BF16, Q4_TILE_BF16, tt::DataFormat::Float16_b);
        q4_add_cb(prog, all_cores, tt::CBIndex::c_29, Q4_TILE_BF16, Q4_TILE_BF16, tt::DataFormat::Float16_b);
        uint32_t sender_sem = CreateSemaphore(prog, all_cores, 0u);
        uint32_t recv_sem = CreateSemaphore(prog, all_cores, 0u);
        uint32_t valid_sem = CreateSemaphore(prog, all_cores, 1u);
        uint32_t eps_b = q4_f32_bits(rms_eps);
        uint32_t inv_n_b = q4_f32_bits(1.0f / static_cast<float>(n_tiles * 32u));
        std::vector<uint32_t> rct_s = {8u, n_streams, n_tiles, inv_n_b, 1u};
        TensorAccessorArgs(*rl).append_to(rct_s);
        TensorAccessorArgs(*moe_out).append_to(rct_s);
        TensorAccessorArgs(*sh_out).append_to(rct_s);
        TensorAccessorArgs(*ig).append_to(rct_s);
        TensorAccessorArgs(*st_in).append_to(rct_s);
        TensorAccessorArgs(*w_norm).append_to(rct_s);
        std::vector<uint32_t> rct_r = {8u, n_streams, n_tiles, inv_n_b, 2u};
        TensorAccessorArgs(*rl).append_to(rct_r);
        TensorAccessorArgs(*moe_out).append_to(rct_r);
        TensorAccessorArgs(*sh_out).append_to(rct_r);
        TensorAccessorArgs(*ig).append_to(rct_r);
        TensorAccessorArgs(*st_in).append_to(rct_r);
        TensorAccessorArgs(*w_norm).append_to(rct_r);
        std::vector<uint32_t> wct = {8u, n_streams, n_tiles};
        TensorAccessorArgs(*st_out).append_to(wct);
        TensorAccessorArgs(*norm_out).append_to(wct);
        std::vector<uint32_t> cct = {8u, n_streams, n_tiles, eps_b};
        auto rd_s = CreateKernel(prog, q4_kpath("bh_qwen4/ops/reader_hc.cpp"), q4_crs_from_vec(s_vec),
            DataMovementConfig{.processor = DataMovementProcessor::RISCV_0, .noc = NOC::NOC_0, .compile_args = rct_s});
        auto rd_r = CreateKernel(prog, q4_kpath("bh_qwen4/ops/reader_hc.cpp"), q4_crs_from_vec(r_vec),
            DataMovementConfig{.processor = DataMovementProcessor::RISCV_0, .noc = NOC::NOC_0, .compile_args = rct_r});
        auto wr = CreateKernel(prog, q4_kpath("bh_qwen4/ops/writer_hc.cpp"), all_cores,
            DataMovementConfig{.processor = DataMovementProcessor::RISCV_1, .noc = NOC::NOC_1, .compile_args = wct});
        auto cp = CreateKernel(prog, q4_kpath("bh_qwen4/ops/compute_hc.cpp"), all_cores,
            ComputeConfig{.math_fidelity = MathFidelity::HiFi2, .compile_args = cct});
        uint32_t base_tm = mt / n_grp;
        uint32_t rem_tm = mt % n_grp;
        for (uint32_t g = 0u; g < n_grp; ++g) {
            uint32_t tm0 = g * base_tm + std::min(g, rem_tm);
            uint32_t ntm = base_tm + ((g < rem_tm) ? 1u : 0u);
            CoreCoord s_phys = dev->worker_core_from_logical_core(groups[g][0]);
            CoreCoord p0 = dev->worker_core_from_logical_core(groups[g][1]);
            CoreCoord p1 = dev->worker_core_from_logical_core(groups[g][3]);
            uint32_t mx0 = static_cast<uint32_t>(std::min(p0.x, p1.x));
            uint32_t my0 = static_cast<uint32_t>(std::min(p0.y, p1.y));
            uint32_t mx1 = static_cast<uint32_t>(std::max(p0.x, p1.x));
            uint32_t my1 = static_cast<uint32_t>(std::max(p0.y, p1.y));
            for (uint32_t st = 0u; st < 4u; ++st) {
                CoreCoord c = groups[g][st];
                SetRuntimeArgs(prog, (st == 0u) ? rd_s : rd_r, c, {
                    static_cast<uint32_t>(rl->address()),
                    static_cast<uint32_t>(moe_out->address()),
                    static_cast<uint32_t>(sh_out->address()),
                    static_cast<uint32_t>(ig->address()),
                    static_cast<uint32_t>(st_in->address()),
                    static_cast<uint32_t>(w_norm->address()),
                    st, tm0, ntm, router_nt,
                    mx0, my0, mx1, my1, 3u,
                    static_cast<uint32_t>(s_phys.x),
                    static_cast<uint32_t>(s_phys.y),
                    sender_sem, recv_sem, valid_sem
                });
                SetRuntimeArgs(prog, wr, c, {
                    static_cast<uint32_t>(st_out->address()),
                    static_cast<uint32_t>(norm_out->address()),
                    st, tm0, ntm
                });
                SetRuntimeArgs(prog, cp, c, {ntm});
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
        if (mt == 1u && n_tiles == 64u && grid_size.x >= 8u && grid_size.y >= n_streams) {
            return wl_hc_norm_par(x, w, out, n_streams, n_tiles);
        }
        uint32_t total = mt * n_streams;
        Program prog = CreateProgram(*dev);
        auto [nc, all_cores, g1, g2, w1, w2] = split_work_to_cores(grid_size, total);
        (void)nc;
        uint32_t chunk_w = std::min<uint32_t>(8u, n_tiles);
        q4_add_cb(prog, all_cores, tt::CBIndex::c_0, n_tiles * Q4_TILE_BF16, Q4_TILE_BF16, tt::DataFormat::Float16_b);
        q4_add_cb(prog, all_cores, tt::CBIndex::c_1, 2u * chunk_w * Q4_TILE_BF16, Q4_TILE_BF16, tt::DataFormat::Float16_b);
        q4_add_cb(prog, all_cores, tt::CBIndex::c_2, Q4_TILE_BF16, Q4_TILE_BF16, tt::DataFormat::Float16_b);
        q4_add_cb(prog, all_cores, tt::CBIndex::c_16, 2u * chunk_w * Q4_TILE_BF16, Q4_TILE_BF16, tt::DataFormat::Float16_b);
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
        q4_add_cb(prog, all_cores, tt::CBIndex::c_0, 2u * n_streams * Q4_TILE_BF16, Q4_TILE_BF16, tt::DataFormat::Float16_b);
        q4_add_cb(prog, all_cores, tt::CBIndex::c_1, 2u * Q4_TILE_BF16, Q4_TILE_BF16, tt::DataFormat::Float16_b);
        q4_add_cb(prog, all_cores, tt::CBIndex::c_2, 2u * n_streams * Q4_TILE_BF16, Q4_TILE_BF16, tt::DataFormat::Float16_b);
        q4_add_cb(prog, all_cores, tt::CBIndex::c_3, Q4_TILE_BF16, Q4_TILE_BF16, tt::DataFormat::Float16_b);
        q4_add_cb(prog, all_cores, tt::CBIndex::c_16, 2u * n_streams * Q4_TILE_BF16, Q4_TILE_BF16, tt::DataFormat::Float16_b);
        q4_add_cb(prog, all_cores, tt::CBIndex::c_24, n_streams * Q4_TILE_BF16, Q4_TILE_BF16, tt::DataFormat::Float16_b);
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
        uint32_t nt_total_l1,
        uint32_t c_tile_off = 0u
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
        std::vector<uint32_t> cb_banks, cb_sn, cb_nt, cb_boff, cb_noc1, cb_mrole;
        bool use_a_mcast = false;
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
                    cb_mrole.push_back(0u);
                }
                cur_n += span;
            }
        } else if (w.has_mm_cores) {
            bool a_is_l1 = (a->device_local_config().buffer_type == BufferType::L1);
            bool can_mc = (!a_is_l1 && !has_res && kt <= 128u && grid_size.y >= BH_N_BANKS && grid_size.x >= 2u);
            uint32_t cnt_sub[2] = {0u, 0u};
            if (can_mc) {
                for (uint32_t i = 0u; i < BH_MM_SUB_CORES; ++i) {
                    if (w.mm_cores[i].n_tiles > 0u) ++cnt_sub[i & 1u];
                }
            }
            bool mc_sub[2] = {can_mc && cnt_sub[0] == BH_N_BANKS, can_mc && cnt_sub[1] == BH_N_BANKS};
            use_a_mcast = mc_sub[0] || mc_sub[1];
            for (uint32_t i = 0u; i < BH_MM_SUB_CORES; ++i) {
                const auto& m = w.mm_cores[i];
                if (m.n_tiles == 0u) continue;
                uint32_t sub = i & 1u;
                uint32_t b = m.bank_id;
                cores.push_back(use_a_mcast ? CoreCoord{sub, b} : mm_core_coords[i]);
                cb_banks.push_back(b);
                cb_sn.push_back(m.start_n);
                cb_nt.push_back(m.n_tiles);
                cb_boff.push_back(m.b_bank_off);
                cb_noc1.push_back(sub);
                cb_mrole.push_back(mc_sub[sub] ? ((b == 0u) ? 1u : 2u) : 0u);
            }
        } else {
            uint32_t active_b = 0u;
            for (uint32_t b = 0u; b < BH_N_BANKS; ++b) {
                if (w.b_nt[b] > 0u) ++active_b;
            }
            bool a_is_l1 = (a->device_local_config().buffer_type == BufferType::L1);
            use_a_mcast = (!a_is_l1 && !has_res && kt <= 128u && active_b == BH_N_BANKS && grid_size.y >= BH_N_BANKS);
            for (uint32_t b = 0u; b < BH_N_BANKS; ++b) {
                if (w.b_nt[b] == 0u) continue;
                cores.push_back(use_a_mcast ? CoreCoord{0u, b} : bank_core0[b]);
                cb_banks.push_back(b);
                cb_sn.push_back(w.b_start_n[b]);
                cb_nt.push_back(w.b_nt[b]);
                cb_boff.push_back(0u);
                cb_noc1.push_back(0u);
                cb_mrole.push_back(use_a_mcast ? ((b == 0u) ? 1u : 2u) : 0u);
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

        uint32_t sender_sem = 0u, recv_sem = 0u, valid_sem = 0u;
        if (use_a_mcast) {
            sender_sem = CreateSemaphore(prog, all_cores, 0u);
            recv_sem = CreateSemaphore(prog, all_cores, 0u);
            valid_sem = CreateSemaphore(prog, all_cores, 1u);
        }

        auto make_rct = [&](uint32_t mrole) {
            std::vector<uint32_t> rct = {is_l1, has_res, mrole};
            TensorAccessorArgs(*a).append_to(rct);
            if (is_l1) TensorAccessorArgs(*w.buf).append_to(rct);
            if (has_res) TensorAccessorArgs(*res).append_to(rct);
            return rct;
        };
        std::vector<uint32_t> wct = {0u};
        TensorAccessorArgs(*c).append_to(wct);

        std::vector<CoreCoord> c_n0, c_n1;
        std::vector<CoreCoord> r_grp[2][3];
        for (size_t i = 0u; i < cores.size(); ++i) {
            uint32_t u1 = cb_noc1[i];
            if (u1) c_n1.push_back(cores[i]);
            else c_n0.push_back(cores[i]);
            r_grp[u1][cb_mrole[i]].push_back(cores[i]);
        }
        KernelHandle rd_k[2][3]{};
        KernelHandle wr0 = 0, wr1 = 0;
        for (uint32_t mr = 0u; mr < 3u; ++mr) {
            if (!r_grp[0][mr].empty()) {
                rd_k[0][mr] = CreateKernel(prog, q4_kpath("bh_qwen4/mm/reader_mm_bank.cpp"), q4_crs_from_vec(r_grp[0][mr]),
                    DataMovementConfig{.processor = DataMovementProcessor::RISCV_0, .noc = NOC::NOC_0, .compile_args = make_rct(mr)});
            }
            if (!r_grp[1][mr].empty()) {
                rd_k[1][mr] = CreateKernel(prog, q4_kpath("bh_qwen4/mm/reader_mm_bank.cpp"), q4_crs_from_vec(r_grp[1][mr]),
                    DataMovementConfig{.processor = DataMovementProcessor::RISCV_1, .noc = NOC::NOC_1, .compile_args = make_rct(mr)});
            }
        }
        if (!c_n0.empty()) {
            wr0 = CreateKernel(prog, q4_kpath("bh_qwen4/mm/writer_mm_bank.cpp"), q4_crs_from_vec(c_n0),
                DataMovementConfig{.processor = DataMovementProcessor::RISCV_1, .noc = NOC::NOC_1, .compile_args = wct});
        }
        if (!c_n1.empty()) {
            wr1 = CreateKernel(prog, q4_kpath("bh_qwen4/mm/writer_mm_bank.cpp"), q4_crs_from_vec(c_n1),
                DataMovementConfig{.processor = DataMovementProcessor::RISCV_0, .noc = NOC::NOC_0, .compile_args = wct});
        }
        auto cp = CreateKernel(prog, q4_kpath("bh_qwen4/mm/compute_mm_bank.cpp"), all_cores,
            ComputeConfig{.math_fidelity = w.is_bfp8 ? MathFidelity::HiFi2 : MathFidelity::LoFi, .compile_args = {has_res}});

        uint32_t nt_tot = (nt_total_l1 != 0u) ? nt_total_l1 : w.nt;
        for (size_t i = 0u; i < cores.size(); ++i) {
            uint32_t u1 = cb_noc1[i];
            uint32_t mr = cb_mrole[i];
            std::vector<uint32_t> r_rt = {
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
            };
            if (mr != 0u) {
                uint32_t col = cores[i].x;
                CoreCoord s_phys = dev->worker_core_from_logical_core({col, 0u});
                CoreCoord p0 = dev->worker_core_from_logical_core({col, 1u});
                CoreCoord p1 = dev->worker_core_from_logical_core({col, BH_N_BANKS - 1u});
                uint32_t mx0 = static_cast<uint32_t>(u1 ? std::max(p0.x, p1.x) : std::min(p0.x, p1.x));
                uint32_t my0 = static_cast<uint32_t>(u1 ? std::max(p0.y, p1.y) : std::min(p0.y, p1.y));
                uint32_t mx1 = static_cast<uint32_t>(u1 ? std::min(p0.x, p1.x) : std::max(p0.x, p1.x));
                uint32_t my1 = static_cast<uint32_t>(u1 ? std::min(p0.y, p1.y) : std::max(p0.y, p1.y));
                r_rt.insert(r_rt.end(), {
                    mx0, my0, mx1, my1, BH_N_BANKS - 1u,
                    static_cast<uint32_t>(s_phys.x),
                    static_cast<uint32_t>(s_phys.y),
                    sender_sem, recv_sem, valid_sem
                });
            }
            SetRuntimeArgs(prog, rd_k[u1][mr], cores[i], r_rt);
            SetRuntimeArgs(prog, u1 ? wr1 : wr0, cores[i], {
                static_cast<uint32_t>(c->address()),
                cb_sn[i],
                cb_nt[i],
                sub_w,
                static_cast<uint32_t>(i),
                1u,
                0u,
                c_tile_off
            });
            SetRuntimeArgs(prog, cp, cores[i], {kt, cb_nt[i], sub_w, block_k});
        }
        distributed::MeshWorkload wl;
        wl.add_program(dev_range, std::move(prog));
        return wl;
    }

    distributed::MeshWorkload wl_mm_bank_split3(
        const std::shared_ptr<distributed::MeshBuffer>& a,
        const DenseWeight& w,
        const std::shared_ptr<distributed::MeshBuffer>& c0,
        const std::shared_ptr<distributed::MeshBuffer>& c1,
        const std::shared_ptr<distributed::MeshBuffer>& c2,
        uint32_t cut1,
        uint32_t cut2,
        uint32_t c0_tile_off = 0u,
        const DenseWeight* w_wba = nullptr,
        const std::shared_ptr<distributed::MeshBuffer>& wba_b_out = nullptr,
        const std::shared_ptr<distributed::MeshBuffer>& wba_a_out = nullptr,
        uint32_t wba_a_tile_off = 0u
    ) {
        uint32_t kt = w.kt;
        uint32_t sub_w = w.sub_w;
        uint32_t is_l1 = w.rm_tiled ? 1u : 0u;
        uint32_t max_bk = (is_l1 != 0u)
            ? ((w.is_bfp8 && sub_w >= 8u) ? 4u : ((sub_w <= 2u) ? 16u : 8u))
            : (w.is_bfp8 ? ((sub_w >= 8u) ? 4u : 8u) : ((kt > 128u) ? 8u : 16u));
        uint32_t block_k = std::min<uint32_t>(kt, max_bk);
        tt::DataFormat b_df = w.is_bfp8 ? tt::DataFormat::Bfp8_b : tt::DataFormat::Bfp4_b;

        std::vector<CoreCoord> cores;
        std::vector<uint32_t> cb_banks, cb_sn, cb_nt, cb_boff, cb_noc1, cb_mrole;
        bool use_a_mcast = false;
        if (w.rm_tiled) {
            uint32_t n_blocks = (w.nt + sub_w - 1u) / sub_w;
            uint32_t max_l1_cores = std::min<uint32_t>(64u, grid_size.x * grid_size.y);
            uint32_t n_use = std::min<uint32_t>(max_l1_cores, n_blocks);
            uint32_t base_b = n_blocks / n_use;
            uint32_t rem_b = n_blocks % n_use;
            uint32_t cur_n = 0u;
            for (uint32_t i = 0u; i < n_use; ++i) {
                uint32_t nb = base_b + ((i < rem_b) ? 1u : 0u);
                uint32_t span = nb * sub_w;
                uint32_t avail = (w.nt > cur_n) ? (w.nt - cur_n) : 0u;
                uint32_t my_nt = std::min(span, avail);
                if (my_nt > 0u) {
                    cores.push_back(CoreCoord{i % grid_size.x, i / grid_size.x});
                    cb_banks.push_back(i % BH_N_BANKS);
                    cb_sn.push_back(cur_n);
                    cb_nt.push_back(my_nt);
                    cb_boff.push_back(0u);
                    cb_noc1.push_back(i & 1u);
                    cb_mrole.push_back(0u);
                }
                cur_n += span;
            }
        } else if (w.has_mm_cores) {
            bool a_is_l1 = (a->device_local_config().buffer_type == BufferType::L1);
            bool can_mc = (!a_is_l1 && kt <= 128u && grid_size.y >= BH_N_BANKS && grid_size.x >= 2u);
            uint32_t cnt_sub[2] = {0u, 0u};
            if (can_mc) {
                for (uint32_t i = 0u; i < BH_MM_SUB_CORES; ++i) {
                    if (w.mm_cores[i].n_tiles > 0u) ++cnt_sub[i & 1u];
                }
            }
            bool mc_sub[2] = {can_mc && cnt_sub[0] == BH_N_BANKS, can_mc && cnt_sub[1] == BH_N_BANKS};
            use_a_mcast = mc_sub[0] || mc_sub[1];
            for (uint32_t i = 0u; i < BH_MM_SUB_CORES; ++i) {
                const auto& m = w.mm_cores[i];
                if (m.n_tiles == 0u) continue;
                uint32_t sub = i & 1u;
                uint32_t b = m.bank_id;
                cores.push_back(use_a_mcast ? CoreCoord{sub, b} : mm_core_coords[i]);
                cb_banks.push_back(b);
                cb_sn.push_back(m.start_n);
                cb_nt.push_back(m.n_tiles);
                cb_boff.push_back(m.b_bank_off);
                cb_noc1.push_back(sub);
                cb_mrole.push_back(mc_sub[sub] ? ((b == 0u) ? 1u : 2u) : 0u);
            }
        } else {
            uint32_t active_b = 0u;
            for (uint32_t b = 0u; b < BH_N_BANKS; ++b) {
                if (w.b_nt[b] > 0u) ++active_b;
            }
            bool a_is_l1 = (a->device_local_config().buffer_type == BufferType::L1);
            use_a_mcast = (!a_is_l1 && kt <= 128u && active_b == BH_N_BANKS && grid_size.y >= BH_N_BANKS);
            for (uint32_t b = 0u; b < BH_N_BANKS; ++b) {
                if (w.b_nt[b] == 0u) continue;
                cores.push_back(use_a_mcast ? CoreCoord{0u, b} : bank_core0[b]);
                cb_banks.push_back(b);
                cb_sn.push_back(w.b_start_n[b]);
                cb_nt.push_back(w.b_nt[b]);
                cb_boff.push_back(0u);
                cb_noc1.push_back(0u);
                cb_mrole.push_back(use_a_mcast ? ((b == 0u) ? 1u : 2u) : 0u);
            }
        }

        Program prog = CreateProgram(*dev);
        CoreRangeSet all_cores = q4_crs_from_vec(cores);
        bool cache_a = (kt <= 128u);
        uint32_t cb0_tiles = cache_a ? kt : (2u * block_k);
        uint32_t cb1_bufs = (is_l1 == 0u && kt <= 64u) ? 3u : 2u;
        q4_add_cb(prog, all_cores, tt::CBIndex::c_0, cb0_tiles * Q4_TILE_BF16, Q4_TILE_BF16, tt::DataFormat::Float16_b);
        q4_add_cb(prog, all_cores, tt::CBIndex::c_1, cb1_bufs * block_k * sub_w * w.tile_bytes, w.tile_bytes, b_df);
        q4_add_cb(prog, all_cores, tt::CBIndex::c_16, 2u * sub_w * Q4_TILE_BF16, Q4_TILE_BF16, tt::DataFormat::Float16_b);

        uint32_t sender_sem = 0u, recv_sem = 0u, valid_sem = 0u;
        if (use_a_mcast) {
            sender_sem = CreateSemaphore(prog, all_cores, 0u);
            recv_sem = CreateSemaphore(prog, all_cores, 0u);
            valid_sem = CreateSemaphore(prog, all_cores, 1u);
        }

        auto make_rct = [&](uint32_t mrole) {
            std::vector<uint32_t> rct = {is_l1, 0u, mrole};
            TensorAccessorArgs(*a).append_to(rct);
            if (is_l1) TensorAccessorArgs(*w.buf).append_to(rct);
            return rct;
        };
        std::vector<uint32_t> wct = {5u};
        TensorAccessorArgs(*c0).append_to(wct);
        TensorAccessorArgs(*c1).append_to(wct);
        TensorAccessorArgs(*c2).append_to(wct);

        std::vector<CoreCoord> c_n0, c_n1;
        std::vector<CoreCoord> r_grp[2][3];
        for (size_t i = 0u; i < cores.size(); ++i) {
            uint32_t u1 = cb_noc1[i];
            if (u1) c_n1.push_back(cores[i]);
            else c_n0.push_back(cores[i]);
            r_grp[u1][cb_mrole[i]].push_back(cores[i]);
        }
        KernelHandle rd_k[2][3]{};
        KernelHandle wr0 = 0, wr1 = 0;
        for (uint32_t mr = 0u; mr < 3u; ++mr) {
            if (!r_grp[0][mr].empty()) {
                rd_k[0][mr] = CreateKernel(prog, q4_kpath("bh_qwen4/mm/reader_mm_bank.cpp"), q4_crs_from_vec(r_grp[0][mr]),
                    DataMovementConfig{.processor = DataMovementProcessor::RISCV_0, .noc = NOC::NOC_0, .compile_args = make_rct(mr)});
            }
            if (!r_grp[1][mr].empty()) {
                rd_k[1][mr] = CreateKernel(prog, q4_kpath("bh_qwen4/mm/reader_mm_bank.cpp"), q4_crs_from_vec(r_grp[1][mr]),
                    DataMovementConfig{.processor = DataMovementProcessor::RISCV_1, .noc = NOC::NOC_1, .compile_args = make_rct(mr)});
            }
        }
        if (!c_n0.empty()) {
            wr0 = CreateKernel(prog, q4_kpath("bh_qwen4/mm/writer_mm_bank.cpp"), q4_crs_from_vec(c_n0),
                DataMovementConfig{.processor = DataMovementProcessor::RISCV_1, .noc = NOC::NOC_1, .compile_args = wct});
        }
        if (!c_n1.empty()) {
            wr1 = CreateKernel(prog, q4_kpath("bh_qwen4/mm/writer_mm_bank.cpp"), q4_crs_from_vec(c_n1),
                DataMovementConfig{.processor = DataMovementProcessor::RISCV_0, .noc = NOC::NOC_0, .compile_args = wct});
        }
        auto cp = CreateKernel(prog, q4_kpath("bh_qwen4/mm/compute_mm_bank.cpp"), all_cores,
            ComputeConfig{.math_fidelity = w.is_bfp8 ? MathFidelity::HiFi2 : MathFidelity::LoFi, .compile_args = {0u}});

        for (size_t i = 0u; i < cores.size(); ++i) {
            uint32_t u1 = cb_noc1[i];
            uint32_t mr = cb_mrole[i];
            std::vector<uint32_t> r_rt = {
                static_cast<uint32_t>(a->address()),
                static_cast<uint32_t>(w.buf->address()),
                cb_banks[i], cb_boff[i], kt, cb_nt[i], sub_w, block_k, 0u, cb_sn[i], 0u, w.nt
            };
            if (mr != 0u) {
                uint32_t col = cores[i].x;
                CoreCoord s_phys = dev->worker_core_from_logical_core({col, 0u});
                CoreCoord p0 = dev->worker_core_from_logical_core({col, 1u});
                CoreCoord p1 = dev->worker_core_from_logical_core({col, BH_N_BANKS - 1u});
                uint32_t mx0 = static_cast<uint32_t>(u1 ? std::max(p0.x, p1.x) : std::min(p0.x, p1.x));
                uint32_t my0 = static_cast<uint32_t>(u1 ? std::max(p0.y, p1.y) : std::min(p0.y, p1.y));
                uint32_t mx1 = static_cast<uint32_t>(u1 ? std::min(p0.x, p1.x) : std::max(p0.x, p1.x));
                uint32_t my1 = static_cast<uint32_t>(u1 ? std::min(p0.y, p1.y) : std::max(p0.y, p1.y));
                r_rt.insert(r_rt.end(), {
                    mx0, my0, mx1, my1, BH_N_BANKS - 1u,
                    static_cast<uint32_t>(s_phys.x),
                    static_cast<uint32_t>(s_phys.y),
                    sender_sem, recv_sem, valid_sem
                });
            }
            SetRuntimeArgs(prog, rd_k[u1][mr], cores[i], r_rt);
            SetRuntimeArgs(prog, u1 ? wr1 : wr0, cores[i], {
                static_cast<uint32_t>(c0->address()),
                cb_sn[i], cb_nt[i], sub_w, static_cast<uint32_t>(i), 1u, 0u, c0_tile_off,
                static_cast<uint32_t>(c1->address()),
                static_cast<uint32_t>(c2->address()),
                cut1, cut2
            });
            SetRuntimeArgs(prog, cp, cores[i], {kt, cb_nt[i], sub_w, block_k});
        }
        if (w_wba != nullptr && w_wba->loaded && !w_wba->rm_tiled && wba_b_out != nullptr && wba_a_out != nullptr) {
            std::vector<uint32_t> wb_banks, wb_sn, wb_nt;
            for (uint32_t b = 0u; b < BH_N_BANKS; ++b) {
                if (w_wba->b_nt[b] == 0u) continue;
                wb_banks.push_back(b);
                wb_sn.push_back(w_wba->b_start_n[b]);
                wb_nt.push_back(w_wba->b_nt[b]);
            }
            if (!wb_banks.empty()) {
                auto core_used = [&](CoreCoord cand) {
                    for (const auto& cc : cores) {
                        if (cc.x == cand.x && cc.y == cand.y) return true;
                    }
                    return false;
                };
                std::vector<CoreCoord> wb_cores;
                wb_cores.reserve(wb_banks.size());
                for (uint32_t x = 2u; x < grid_size.x && wb_cores.size() < wb_banks.size(); ++x) {
                    for (uint32_t y = 0u; y < grid_size.y && wb_cores.size() < wb_banks.size(); ++y) {
                        CoreCoord cand{x, y};
                        if (!core_used(cand)) wb_cores.push_back(cand);
                    }
                }
                if (wb_cores.size() == wb_banks.size()) {
                    uint32_t wba_kt = w_wba->kt;
                    uint32_t wba_sw = w_wba->sub_w;
                    uint32_t wba_bk = std::min<uint32_t>(wba_kt, 16u);
                    tt::DataFormat wba_df = w_wba->is_bfp8 ? tt::DataFormat::Bfp8_b : tt::DataFormat::Bfp4_b;
                    uint32_t wba_cb0 = (wba_kt <= 64u) ? wba_kt : (2u * wba_bk);
                    CoreRangeSet wb_crs = q4_crs_from_vec(wb_cores);
                    q4_add_cb(prog, wb_crs, tt::CBIndex::c_0, wba_cb0 * Q4_TILE_BF16, Q4_TILE_BF16, tt::DataFormat::Float16_b);
                    q4_add_cb(prog, wb_crs, tt::CBIndex::c_1, 3u * wba_bk * wba_sw * w_wba->tile_bytes, w_wba->tile_bytes, wba_df);
                    q4_add_cb(prog, wb_crs, tt::CBIndex::c_16, 2u * wba_sw * Q4_TILE_BF16, Q4_TILE_BF16, tt::DataFormat::Float16_b);
                    std::vector<uint32_t> wb_rct = {0u, 0u, 0u};
                    TensorAccessorArgs(*a).append_to(wb_rct);
                    std::vector<uint32_t> wb_wct = {3u};
                    TensorAccessorArgs(*wba_b_out).append_to(wb_wct);
                    TensorAccessorArgs(*wba_a_out).append_to(wb_wct);
                    auto rd_wb = CreateKernel(prog, q4_kpath("bh_qwen4/mm/reader_mm_bank.cpp"), wb_crs,
                        DataMovementConfig{.processor = DataMovementProcessor::RISCV_0, .noc = NOC::NOC_0, .compile_args = wb_rct});
                    auto wr_wb = CreateKernel(prog, q4_kpath("bh_qwen4/mm/writer_mm_bank.cpp"), wb_crs,
                        DataMovementConfig{.processor = DataMovementProcessor::RISCV_1, .noc = NOC::NOC_1, .compile_args = wb_wct});
                    auto cp_wb = CreateKernel(prog, q4_kpath("bh_qwen4/mm/compute_mm_bank.cpp"), wb_crs,
                        ComputeConfig{.math_fidelity = w_wba->is_bfp8 ? MathFidelity::HiFi2 : MathFidelity::LoFi, .compile_args = {0u}});
                    for (size_t i = 0u; i < wb_cores.size(); ++i) {
                        SetRuntimeArgs(prog, rd_wb, wb_cores[i], {
                            static_cast<uint32_t>(a->address()),
                            static_cast<uint32_t>(w_wba->buf->address()),
                            wb_banks[i], 0u, wba_kt, wb_nt[i], wba_sw, wba_bk, 0u, wb_sn[i], 0u, w_wba->nt
                        });
                        SetRuntimeArgs(prog, wr_wb, wb_cores[i], {
                            static_cast<uint32_t>(wba_b_out->address()),
                            wb_sn[i], wb_nt[i], wba_sw, static_cast<uint32_t>(i), 1u, 0u,
                            static_cast<uint32_t>(wba_a_out->address()),
                            wba_a_tile_off
                        });
                        SetRuntimeArgs(prog, cp_wb, wb_cores[i], {wba_kt, wb_nt[i], wba_sw, wba_bk});
                    }
                }
            }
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
        std::vector<uint32_t> cb_banks, cb_sn, cb_nt, cb_boff;
        for (uint32_t b = 0u; b < BH_N_BANKS; ++b) {
            if (w.b_nt[b] == 0u) continue;
            if (w.b_nt[b] == 2u && sub_w == 1u) {
                cb_banks.push_back(b);
                cb_sn.push_back(w.b_start_n[b]);
                cb_nt.push_back(1u);
                cb_boff.push_back(0u);
                cb_banks.push_back(b);
                cb_sn.push_back(w.b_start_n[b] + 1u);
                cb_nt.push_back(1u);
                cb_boff.push_back(kt * w.tile_bytes);
            } else {
                cb_banks.push_back(b);
                cb_sn.push_back(w.b_start_n[b]);
                cb_nt.push_back(w.b_nt[b]);
                cb_boff.push_back(0u);
            }
        }
        bool all_same_nt = !cb_nt.empty();
        for (uint32_t nt_v : cb_nt) {
            if (nt_v != cb_nt[0]) all_same_nt = false;
        }
        bool a_is_l1 = (a->device_local_config().buffer_type == BufferType::L1);
        bool use_a_mcast = !a_is_l1 && all_same_nt && cb_nt.size() >= 2u && cb_nt.size() <= grid_size.y;
        std::vector<CoreCoord> cores;
        cores.reserve(cb_nt.size());
        if (use_a_mcast) {
            for (size_t i = 0u; i < cb_nt.size(); ++i) {
                cores.push_back(CoreCoord{0u, static_cast<uint32_t>(i)});
            }
        } else {
            for (size_t i = 0u; i < cb_nt.size(); ++i) {
                cores.push_back(CoreCoord{static_cast<uint32_t>(i % grid_size.x), static_cast<uint32_t>(i / grid_size.x)});
            }
        }
        Program prog = CreateProgram(*dev);
        CoreRangeSet all_cores = q4_crs_from_vec(cores);
        bool cache_a = (kt <= 64u);
        uint32_t cb0_tiles = cache_a ? kt : (2u * block_k);
        q4_add_cb(prog, all_cores, tt::CBIndex::c_0, cb0_tiles * Q4_TILE_BF16, Q4_TILE_BF16, tt::DataFormat::Float16_b);
        q4_add_cb(prog, all_cores, tt::CBIndex::c_1, 3u * block_k * sub_w * w.tile_bytes, w.tile_bytes, b_df);
        q4_add_cb(prog, all_cores, tt::CBIndex::c_16, 2u * sub_w * Q4_TILE_BF16, Q4_TILE_BF16, tt::DataFormat::Float16_b);
        uint32_t sender_sem = 0u, recv_sem = 0u, valid_sem = 0u;
        if (use_a_mcast) {
            sender_sem = CreateSemaphore(prog, all_cores, 0u);
            recv_sem = CreateSemaphore(prog, all_cores, 0u);
            valid_sem = CreateSemaphore(prog, all_cores, 1u);
        }
        std::vector<uint32_t> wct = {2u};
        TensorAccessorArgs(*act_out).append_to(wct);
        TensorAccessorArgs(*ig_out).append_to(wct);
        auto wr = CreateKernel(prog, q4_kpath("bh_qwen4/mm/writer_mm_bank.cpp"), all_cores,
            DataMovementConfig{.processor = DataMovementProcessor::RISCV_1, .noc = NOC::NOC_1, .compile_args = wct});
        KernelHandle rd_s = 0, rd_r = 0;
        if (use_a_mcast) {
            std::vector<uint32_t> rct_s = {0u, 0u, 1u};
            TensorAccessorArgs(*a).append_to(rct_s);
            std::vector<uint32_t> rct_r = {0u, 0u, 2u};
            TensorAccessorArgs(*a).append_to(rct_r);
            std::vector<CoreCoord> recv_v(cores.begin() + 1, cores.end());
            rd_s = CreateKernel(prog, q4_kpath("bh_qwen4/mm/reader_mm_bank.cpp"), CoreRangeSet(cores[0]),
                DataMovementConfig{.processor = DataMovementProcessor::RISCV_0, .noc = NOC::NOC_0, .compile_args = rct_s});
            rd_r = CreateKernel(prog, q4_kpath("bh_qwen4/mm/reader_mm_bank.cpp"), q4_crs_from_vec(recv_v),
                DataMovementConfig{.processor = DataMovementProcessor::RISCV_0, .noc = NOC::NOC_0, .compile_args = rct_r});
        } else {
            std::vector<uint32_t> rct = {0u, 0u, 0u};
            TensorAccessorArgs(*a).append_to(rct);
            rd_s = CreateKernel(prog, q4_kpath("bh_qwen4/mm/reader_mm_bank.cpp"), all_cores,
                DataMovementConfig{.processor = DataMovementProcessor::RISCV_0, .noc = NOC::NOC_0, .compile_args = rct});
        }
        auto cp = CreateKernel(prog, q4_kpath("bh_qwen4/mm/compute_mm_bank.cpp"), all_cores,
            ComputeConfig{.math_fidelity = w.is_bfp8 ? MathFidelity::HiFi2 : MathFidelity::LoFi, .compile_args = {2u}});
        uint32_t mx0 = 0u, my0 = 0u, mx1 = 0u, my1 = 0u, n_dests = 0u;
        CoreCoord s_phys{0u, 0u};
        if (use_a_mcast) {
            s_phys = dev->worker_core_from_logical_core(cores[0]);
            CoreCoord p0 = dev->worker_core_from_logical_core(cores[1]);
            CoreCoord p1 = dev->worker_core_from_logical_core(cores.back());
            mx0 = static_cast<uint32_t>(std::min(p0.x, p1.x));
            my0 = static_cast<uint32_t>(std::min(p0.y, p1.y));
            mx1 = static_cast<uint32_t>(std::max(p0.x, p1.x));
            my1 = static_cast<uint32_t>(std::max(p0.y, p1.y));
            n_dests = static_cast<uint32_t>(cores.size() - 1u);
        }
        for (size_t i = 0u; i < cores.size(); ++i) {
            std::vector<uint32_t> r_rt = {
                static_cast<uint32_t>(a->address()),
                static_cast<uint32_t>(w.buf->address()),
                cb_banks[i], cb_boff[i], kt, cb_nt[i], sub_w, block_k, 0u, cb_sn[i], 0u, w.nt
            };
            if (use_a_mcast) {
                r_rt.insert(r_rt.end(), {
                    mx0, my0, mx1, my1, n_dests,
                    static_cast<uint32_t>(s_phys.x),
                    static_cast<uint32_t>(s_phys.y),
                    sender_sem, recv_sem, valid_sem
                });
            }
            SetRuntimeArgs(prog, (use_a_mcast && i > 0u) ? rd_r : rd_s, cores[i], r_rt);
            SetRuntimeArgs(prog, wr, cores[i], {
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
        const std::shared_ptr<distributed::MeshBuffer>& a_out,
        uint32_t a_tile_off = 0u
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
        std::vector<uint32_t> rct = {0u, 0u, 0u};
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
                static_cast<uint32_t>(a_out->address()),
                a_tile_off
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
        bool use_mcast = (a->device_local_config().buffer_type != BufferType::L1) && (grid_size.y >= BH_N_BANKS);
        std::vector<CoreCoord> cores;
        std::vector<CoreCoord> sender_c, recv_c;
        cores.reserve(BH_N_BANKS);
        for (uint32_t b = 0u; b < BH_N_BANKS; ++b) {
            CoreCoord c = use_mcast ? CoreCoord{0u, b} : bank_core0[b];
            cores.push_back(c);
            if (!use_mcast || b == 0u) sender_c.push_back(c);
            else recv_c.push_back(c);
        }
        CoreRangeSet all_cores = q4_crs_from_vec(cores);
        Program prog = CreateProgram(*dev);
        q4_add_cb(prog, all_cores, tt::CBIndex::c_0, kt * Q4_TILE_BF16, Q4_TILE_BF16, tt::DataFormat::Float16_b);
        q4_add_cb(prog, all_cores, tt::CBIndex::c_1, 2u * block_k * 4u * Q4_TILE_BFP4, Q4_TILE_BFP4, tt::DataFormat::Bfp4_b);
        q4_add_cb(prog, all_cores, tt::CBIndex::c_16, 4u * Q4_TILE_BF16, Q4_TILE_BF16, tt::DataFormat::Float16_b);
        uint32_t sender_sem = CreateSemaphore(prog, all_cores, 0u);
        uint32_t recv_sem = CreateSemaphore(prog, all_cores, 0u);
        uint32_t valid_sem = CreateSemaphore(prog, all_cores, 1u);
        std::vector<uint32_t> rct_s = {use_mcast ? 1u : 0u, 0u};
        TensorAccessorArgs(*a).append_to(rct_s);
        std::vector<uint32_t> rct_r = {2u, 0u};
        TensorAccessorArgs(*a).append_to(rct_r);
        std::vector<uint32_t> wct = {0u};
        TensorAccessorArgs(*act_out).append_to(wct);
        auto rd_s = CreateKernel(prog, q4_kpath("bh_qwen4/mm/reader_sh_gu.cpp"), q4_crs_from_vec(sender_c),
            DataMovementConfig{.processor = DataMovementProcessor::RISCV_0, .noc = NOC::NOC_0, .compile_args = rct_s});
        KernelHandle rd_r = 0;
        if (!recv_c.empty()) {
            rd_r = CreateKernel(prog, q4_kpath("bh_qwen4/mm/reader_sh_gu.cpp"), q4_crs_from_vec(recv_c),
                DataMovementConfig{.processor = DataMovementProcessor::RISCV_0, .noc = NOC::NOC_0, .compile_args = rct_r});
        }
        auto wr = CreateKernel(prog, q4_kpath("bh_qwen4/mm/writer_mm_bank.cpp"), all_cores,
            DataMovementConfig{.processor = DataMovementProcessor::RISCV_1, .noc = NOC::NOC_1, .compile_args = wct});
        auto cp = CreateKernel(prog, q4_kpath("bh_qwen4/mm/compute_sh_gu.cpp"), all_cores,
            ComputeConfig{.math_fidelity = MathFidelity::LoFi, .compile_args = {0u}});
        uint32_t mx0 = 0u, my0 = 0u, mx1 = 0u, my1 = 0u, n_dests = 0u;
        CoreCoord s_phys{0u, 0u};
        if (use_mcast) {
            s_phys = dev->worker_core_from_logical_core({0u, 0u});
            CoreCoord p0 = dev->worker_core_from_logical_core({0u, 1u});
            CoreCoord p1 = dev->worker_core_from_logical_core({0u, BH_N_BANKS - 1u});
            mx0 = static_cast<uint32_t>(std::min(p0.x, p1.x));
            my0 = static_cast<uint32_t>(std::min(p0.y, p1.y));
            mx1 = static_cast<uint32_t>(std::max(p0.x, p1.x));
            my1 = static_cast<uint32_t>(std::max(p0.y, p1.y));
            n_dests = BH_N_BANKS - 1u;
        }
        for (uint32_t b = 0u; b < BH_N_BANKS; ++b) {
            SetRuntimeArgs(prog, (use_mcast && b > 0u) ? rd_r : rd_s, cores[b], {
                static_cast<uint32_t>(a->address()),
                static_cast<uint32_t>(lw.sh_gu_buf->address()),
                b, kt, block_k,
                mx0, my0, mx1, my1, n_dests,
                static_cast<uint32_t>(s_phys.x),
                static_cast<uint32_t>(s_phys.y),
                sender_sem, recv_sem, valid_sem,
                0u, 1u
            });
            SetRuntimeArgs(prog, wr, cores[b], {
                static_cast<uint32_t>(act_out->address()),
                b * 2u, 2u, 2u, b, 1u, 0u, 0u
            });
            SetRuntimeArgs(prog, cp, cores[b], {kt, block_k, 1u});
        }
        distributed::MeshWorkload wl;
        wl.add_program(dev_range, std::move(prog));
        return wl;
    }

    distributed::MeshWorkload wl_sh_gu_pf(
        const std::shared_ptr<distributed::MeshBuffer>& a,
        const LayerWeights& lw,
        const std::shared_ptr<distributed::MeshBuffer>& act_out,
        uint32_t mt
    ) {
        uint32_t kt = lw.sh_gu_kt;
        uint32_t block_k = std::min<uint32_t>(kt, 32u);
        uint32_t n_rows = std::min<uint32_t>(grid_size.x, mt);
        if (n_rows == 0u) n_rows = 1u;
        uint32_t base_m = mt / n_rows;
        uint32_t rem_m = mt % n_rows;
        std::vector<CoreCoord> cores, sender_c, recv_c;
        cores.reserve(n_rows * BH_N_BANKS);
        for (uint32_t r = 0u; r < n_rows; ++r) {
            for (uint32_t b = 0u; b < BH_N_BANKS; ++b) {
                CoreCoord c{r, b};
                cores.push_back(c);
                if (b == 0u) sender_c.push_back(c);
                else recv_c.push_back(c);
            }
        }
        CoreRangeSet all_cores = q4_crs_from_vec(cores);
        Program prog = CreateProgram(*dev);
        q4_add_cb(prog, all_cores, tt::CBIndex::c_0, 2u * block_k * Q4_TILE_BF16, Q4_TILE_BF16, tt::DataFormat::Float16_b);
        q4_add_cb(prog, all_cores, tt::CBIndex::c_1, kt * 4u * Q4_TILE_BFP4, Q4_TILE_BFP4, tt::DataFormat::Bfp4_b);
        q4_add_cb(prog, all_cores, tt::CBIndex::c_16, 4u * Q4_TILE_BF16, Q4_TILE_BF16, tt::DataFormat::Float16_b);
        uint32_t sender_sem = CreateSemaphore(prog, all_cores, 0u);
        uint32_t recv_sem = CreateSemaphore(prog, all_cores, 0u);
        uint32_t valid_sem = CreateSemaphore(prog, all_cores, 1u);
        std::vector<uint32_t> rct_s = {1u, 1u};
        TensorAccessorArgs(*a).append_to(rct_s);
        std::vector<uint32_t> rct_r = {2u, 1u};
        TensorAccessorArgs(*a).append_to(rct_r);
        std::vector<uint32_t> wct = {2u};
        TensorAccessorArgs(*act_out).append_to(wct);
        auto rd_s = CreateKernel(prog, q4_kpath("bh_qwen4/mm/reader_sh_gu.cpp"), q4_crs_from_vec(sender_c),
            DataMovementConfig{.processor = DataMovementProcessor::RISCV_0, .noc = NOC::NOC_0, .compile_args = rct_s});
        auto rd_r = CreateKernel(prog, q4_kpath("bh_qwen4/mm/reader_sh_gu.cpp"), q4_crs_from_vec(recv_c),
            DataMovementConfig{.processor = DataMovementProcessor::RISCV_0, .noc = NOC::NOC_0, .compile_args = rct_r});
        auto wr = CreateKernel(prog, q4_kpath("bh_qwen4/mm/writer_moe_scatter.cpp"), all_cores,
            DataMovementConfig{.processor = DataMovementProcessor::RISCV_1, .noc = NOC::NOC_1, .compile_args = wct});
        auto cp = CreateKernel(prog, q4_kpath("bh_qwen4/mm/compute_sh_gu.cpp"), all_cores,
            ComputeConfig{.math_fidelity = MathFidelity::LoFi, .compile_args = {1u}});
        for (uint32_t r = 0u; r < n_rows; ++r) {
            uint32_t m0 = r * base_m + std::min(r, rem_m);
            uint32_t m_cnt = base_m + ((r < rem_m) ? 1u : 0u);
            CoreCoord s_phys = dev->worker_core_from_logical_core({r, 0u});
            CoreCoord p0 = dev->worker_core_from_logical_core({r, 1u});
            CoreCoord p1 = dev->worker_core_from_logical_core({r, BH_N_BANKS - 1u});
            uint32_t mx0 = static_cast<uint32_t>(std::min(p0.x, p1.x));
            uint32_t my0 = static_cast<uint32_t>(std::min(p0.y, p1.y));
            uint32_t mx1 = static_cast<uint32_t>(std::max(p0.x, p1.x));
            uint32_t my1 = static_cast<uint32_t>(std::max(p0.y, p1.y));
            for (uint32_t b = 0u; b < BH_N_BANKS; ++b) {
                CoreCoord c{r, b};
                SetRuntimeArgs(prog, (b == 0u) ? rd_s : rd_r, c, {
                    static_cast<uint32_t>(a->address()),
                    static_cast<uint32_t>(lw.sh_gu_buf->address()),
                    b, kt, block_k,
                    mx0, my0, mx1, my1, BH_N_BANKS - 1u,
                    static_cast<uint32_t>(s_phys.x),
                    static_cast<uint32_t>(s_phys.y),
                    sender_sem, recv_sem, valid_sem,
                    0u, 1u, m0, m_cnt
                });
                SetRuntimeArgs(prog, wr, c, {
                    static_cast<uint32_t>(act_out->address()),
                    b, 1u, m0, m_cnt, 1u
                });
                SetRuntimeArgs(prog, cp, c, {kt, block_k, m_cnt});
            }
        }
        distributed::MeshWorkload wl;
        wl.add_program(dev_range, std::move(prog));
        return wl;
    }

    distributed::MeshWorkload wl_ds_gu_swiglu(
        const std::shared_ptr<distributed::MeshBuffer>& a,
        const DsLayerWeights& d,
        const std::shared_ptr<distributed::MeshBuffer>& act_out
    ) {
        uint32_t kt = d.gu_kt;
        uint32_t block_k = std::min<uint32_t>(kt, d.gu_is_bfp8 ? 8u : 16u);
        uint32_t gu_tb = d.gu_tile_bytes;
        tt::DataFormat b_df = d.gu_is_bfp8 ? tt::DataFormat::Bfp8_b : tt::DataFormat::Bfp4_b;
        uint32_t ppb = d.gu_pairs_per_bank;
        bool two_sub = (ppb >= 2u && grid_size.x >= 2u);
        uint32_t p0 = two_sub ? ((ppb + 1u) / 2u) : ppb;
        uint32_t p1 = ppb - p0;
        bool use_mcast = (a->device_local_config().buffer_type != BufferType::L1) && (grid_size.y >= BH_N_BANKS);
        struct GuJob { CoreCoord c; uint32_t b; uint32_t sub; uint32_t sn; uint32_t np; uint32_t boff; };
        std::vector<GuJob> jobs;
        std::vector<CoreCoord> cores, c_n0, c_n1, s_n0, r_n0, s_n1, r_n1;
        for (uint32_t b = 0u; b < BH_N_BANKS; ++b) {
            CoreCoord c0 = use_mcast ? CoreCoord{0u, b} : bank_core0[b];
            cores.push_back(c0);
            c_n0.push_back(c0);
            if (!use_mcast || b == 0u) s_n0.push_back(c0);
            else r_n0.push_back(c0);
            jobs.push_back(GuJob{c0, b, 0u, b * ppb * 2u, p0, 0u});
            if (two_sub && p1 > 0u) {
                CoreCoord c1 = use_mcast ? CoreCoord{1u, b} : bank_core1[b];
                cores.push_back(c1);
                c_n1.push_back(c1);
                if (!use_mcast || b == 0u) s_n1.push_back(c1);
                else r_n1.push_back(c1);
                jobs.push_back(GuJob{c1, b, 1u, (b * ppb + p0) * 2u, p1, p0 * kt * 4u * gu_tb});
            }
        }
        CoreRangeSet all_cores = q4_crs_from_vec(cores);
        Program prog = CreateProgram(*dev);
        q4_add_cb(prog, all_cores, tt::CBIndex::c_0, kt * Q4_TILE_BF16, Q4_TILE_BF16, tt::DataFormat::Float16_b);
        q4_add_cb(prog, all_cores, tt::CBIndex::c_1, 2u * block_k * 4u * gu_tb, gu_tb, b_df);
        q4_add_cb(prog, all_cores, tt::CBIndex::c_16, 4u * Q4_TILE_BF16, Q4_TILE_BF16, tt::DataFormat::Float16_b);
        uint32_t sender_sem = CreateSemaphore(prog, all_cores, 0u);
        uint32_t recv_sem = CreateSemaphore(prog, all_cores, 0u);
        uint32_t valid_sem = CreateSemaphore(prog, all_cores, 1u);
        std::vector<uint32_t> rct_s = {use_mcast ? 1u : 0u, 0u};
        TensorAccessorArgs(*a).append_to(rct_s);
        std::vector<uint32_t> rct_r = {2u, 0u};
        TensorAccessorArgs(*a).append_to(rct_r);
        std::vector<uint32_t> wct = {0u};
        TensorAccessorArgs(*act_out).append_to(wct);
        KernelHandle rd_s0 = CreateKernel(prog, q4_kpath("bh_qwen4/mm/reader_sh_gu.cpp"), q4_crs_from_vec(s_n0),
            DataMovementConfig{.processor = DataMovementProcessor::RISCV_0, .noc = NOC::NOC_0, .compile_args = rct_s});
        KernelHandle rd_r0 = 0, rd_s1 = 0, rd_r1 = 0, wr1 = 0;
        if (!r_n0.empty()) {
            rd_r0 = CreateKernel(prog, q4_kpath("bh_qwen4/mm/reader_sh_gu.cpp"), q4_crs_from_vec(r_n0),
                DataMovementConfig{.processor = DataMovementProcessor::RISCV_0, .noc = NOC::NOC_0, .compile_args = rct_r});
        }
        KernelHandle wr0 = CreateKernel(prog, q4_kpath("bh_qwen4/mm/writer_mm_bank.cpp"), q4_crs_from_vec(c_n0),
            DataMovementConfig{.processor = DataMovementProcessor::RISCV_1, .noc = NOC::NOC_1, .compile_args = wct});
        if (!c_n1.empty()) {
            rd_s1 = CreateKernel(prog, q4_kpath("bh_qwen4/mm/reader_sh_gu.cpp"), q4_crs_from_vec(s_n1),
                DataMovementConfig{.processor = DataMovementProcessor::RISCV_1, .noc = NOC::NOC_1, .compile_args = rct_s});
            if (!r_n1.empty()) {
                rd_r1 = CreateKernel(prog, q4_kpath("bh_qwen4/mm/reader_sh_gu.cpp"), q4_crs_from_vec(r_n1),
                    DataMovementConfig{.processor = DataMovementProcessor::RISCV_1, .noc = NOC::NOC_1, .compile_args = rct_r});
            }
            wr1 = CreateKernel(prog, q4_kpath("bh_qwen4/mm/writer_mm_bank.cpp"), q4_crs_from_vec(c_n1),
                DataMovementConfig{.processor = DataMovementProcessor::RISCV_0, .noc = NOC::NOC_0, .compile_args = wct});
        }
        auto cp = CreateKernel(prog, q4_kpath("bh_qwen4/mm/compute_sh_gu.cpp"), all_cores,
            ComputeConfig{.math_fidelity = d.gu_is_bfp8 ? MathFidelity::HiFi2 : MathFidelity::LoFi, .compile_args = {0u}});
        for (size_t i = 0u; i < jobs.size(); ++i) {
            const auto& jb = jobs[i];
            uint32_t mx0 = 0u, my0 = 0u, mx1 = 0u, my1 = 0u, n_dests = 0u;
            CoreCoord s_phys{0u, 0u};
            if (use_mcast) {
                s_phys = dev->worker_core_from_logical_core({jb.sub, 0u});
                CoreCoord cp0 = dev->worker_core_from_logical_core({jb.sub, 1u});
                CoreCoord cp1 = dev->worker_core_from_logical_core({jb.sub, BH_N_BANKS - 1u});
                mx0 = static_cast<uint32_t>(jb.sub ? std::max(cp0.x, cp1.x) : std::min(cp0.x, cp1.x));
                my0 = static_cast<uint32_t>(jb.sub ? std::max(cp0.y, cp1.y) : std::min(cp0.y, cp1.y));
                mx1 = static_cast<uint32_t>(jb.sub ? std::min(cp0.x, cp1.x) : std::max(cp0.x, cp1.x));
                my1 = static_cast<uint32_t>(jb.sub ? std::min(cp0.y, cp1.y) : std::max(cp0.y, cp1.y));
                n_dests = BH_N_BANKS - 1u;
            }
            KernelHandle rkh = jb.sub ? ((use_mcast && jb.b > 0u) ? rd_r1 : rd_s1) : ((use_mcast && jb.b > 0u) ? rd_r0 : rd_s0);
            SetRuntimeArgs(prog, rkh, jb.c, {
                static_cast<uint32_t>(a->address()),
                static_cast<uint32_t>(d.gu_buf->address()),
                jb.b, kt, block_k,
                mx0, my0, mx1, my1, n_dests,
                static_cast<uint32_t>(s_phys.x),
                static_cast<uint32_t>(s_phys.y),
                sender_sem, recv_sem, valid_sem,
                jb.boff, jb.np
            });
            SetRuntimeArgs(prog, jb.sub ? wr1 : wr0, jb.c, {
                static_cast<uint32_t>(act_out->address()),
                jb.sn, jb.np * 2u, 2u, static_cast<uint32_t>(i), 1u, 0u, 0u
            });
            SetRuntimeArgs(prog, cp, jb.c, {kt, block_k, jb.np});
        }
        distributed::MeshWorkload wl;
        wl.add_program(dev_range, std::move(prog));
        return wl;
    }

    distributed::MeshWorkload wl_hc_up_mix(
        const std::shared_ptr<distributed::MeshBuffer>& a,
        const DenseWeight& w,
        const std::shared_ptr<distributed::MeshBuffer>& norm,
        const std::shared_ptr<distributed::MeshBuffer>& c,
        float inv_m
    ) {
        tt::DataFormat b_df = w.is_bfp8 ? tt::DataFormat::Bfp8_b : tt::DataFormat::Bfp4_b;
        uint32_t et = embd_tiles();
        std::vector<CoreCoord> cores, c_n0, c_n1;
        cores.reserve(32u);
        for (uint32_t b = 0u; b < BH_N_BANKS; ++b) {
            for (uint32_t s = 0u; s < 4u; ++s) {
                CoreCoord cc = lm_core_coords[b * 8u + s];
                cores.push_back(cc);
                if ((s & 1u) != 0u) c_n1.push_back(cc);
                else c_n0.push_back(cc);
            }
        }
        CoreRangeSet all_cores = q4_crs_from_vec(cores);
        Program prog = CreateProgram(*dev);
        q4_add_cb(prog, all_cores, tt::CBIndex::c_0, 8u * Q4_TILE_BF16, Q4_TILE_BF16, tt::DataFormat::Float16_b);
        q4_add_cb(prog, all_cores, tt::CBIndex::c_1, 64u * w.tile_bytes, w.tile_bytes, b_df);
        q4_add_cb(prog, all_cores, tt::CBIndex::c_2, 8u * Q4_TILE_BF16, Q4_TILE_BF16, tt::DataFormat::Float16_b);
        q4_add_cb(prog, all_cores, tt::CBIndex::c_16, 2u * Q4_TILE_BF16, Q4_TILE_BF16, tt::DataFormat::Float16_b);
        q4_add_cb(prog, all_cores, tt::CBIndex::c_24, 8u * Q4_TILE_BF16, Q4_TILE_BF16, tt::DataFormat::Float16_b);
        std::vector<uint32_t> rct = {0u};
        TensorAccessorArgs(*a).append_to(rct);
        TensorAccessorArgs(*norm).append_to(rct);
        std::vector<uint32_t> wct = {0u};
        TensorAccessorArgs(*c).append_to(wct);
        auto rd0 = CreateKernel(prog, q4_kpath("bh_qwen4/mm/reader_hc_up_mix.cpp"), q4_crs_from_vec(c_n0),
            DataMovementConfig{.processor = DataMovementProcessor::RISCV_0, .noc = NOC::NOC_0, .compile_args = rct});
        auto wr0 = CreateKernel(prog, q4_kpath("bh_qwen4/mm/writer_mm_bank.cpp"), q4_crs_from_vec(c_n0),
            DataMovementConfig{.processor = DataMovementProcessor::RISCV_1, .noc = NOC::NOC_1, .compile_args = wct});
        auto rd1 = CreateKernel(prog, q4_kpath("bh_qwen4/mm/reader_hc_up_mix.cpp"), q4_crs_from_vec(c_n1),
            DataMovementConfig{.processor = DataMovementProcessor::RISCV_1, .noc = NOC::NOC_1, .compile_args = rct});
        auto wr1 = CreateKernel(prog, q4_kpath("bh_qwen4/mm/writer_mm_bank.cpp"), q4_crs_from_vec(c_n1),
            DataMovementConfig{.processor = DataMovementProcessor::RISCV_0, .noc = NOC::NOC_0, .compile_args = wct});
        auto cp = CreateKernel(prog, q4_kpath("bh_qwen4/mm/compute_hc_up_mix.cpp"), all_cores,
            ComputeConfig{.math_fidelity = w.is_bfp8 ? MathFidelity::HiFi2 : MathFidelity::LoFi, .compile_args = {q4_f32_bits(inv_m), 0u}});
        uint32_t qtr_boff = 2u * 32u * w.tile_bytes;
        for (uint32_t b = 0u; b < BH_N_BANKS; ++b) {
            for (uint32_t s = 0u; s < 4u; ++s) {
                uint32_t idx = b * 4u + s;
                CoreCoord cc = lm_core_coords[b * 8u + s];
                uint32_t td = b * 8u + s * 2u;
                bool u1 = (s & 1u) != 0u;
                SetRuntimeArgs(prog, u1 ? rd1 : rd0, cc, {
                    static_cast<uint32_t>(a->address()),
                    static_cast<uint32_t>(w.hc_up_mix_buf->address()),
                    static_cast<uint32_t>(norm->address()),
                    b, s * qtr_boff, td, 2u, et
                });
                SetRuntimeArgs(prog, u1 ? wr1 : wr0, cc, {
                    static_cast<uint32_t>(c->address()),
                    td, 2u, 2u, idx, 1u, 0u, 0u
                });
                SetRuntimeArgs(prog, cp, cc, {2u});
            }
        }
        distributed::MeshWorkload wl;
        wl.add_program(dev_range, std::move(prog));
        return wl;
    }

    distributed::MeshWorkload wl_hc_down_up_mix(
        const std::shared_ptr<distributed::MeshBuffer>& norm,
        const DenseWeight& w_down,
        const DenseWeight& w_up,
        const std::shared_ptr<distributed::MeshBuffer>& ig_out,
        const std::shared_ptr<distributed::MeshBuffer>& c_out,
        float inv_m,
        const std::shared_ptr<distributed::MeshBuffer>& tap_out = nullptr,
        uint32_t tap_tile_off = 0u
    ) {
        tt::DataFormat b_dn_df = w_down.is_bfp8 ? tt::DataFormat::Bfp8_b : tt::DataFormat::Bfp4_b;
        tt::DataFormat b_up_df = w_up.is_bfp8 ? tt::DataFormat::Bfp8_b : tt::DataFormat::Bfp4_b;
        uint32_t et = embd_tiles();
        uint32_t dn_kt = w_down.kt;
        uint32_t down_role[8][8] = {};
        uint32_t down_sn[8][8] = {};
        uint32_t down_boff[8][8] = {};
        CoreCoord c0_lc{0u, 0u};
        for (uint32_t b = 0u; b < BH_N_BANKS; ++b) {
            uint32_t cnt = w_down.b_nt[b];
            for (uint32_t k = 0u; k < cnt && k < 8u; ++k) {
                uint32_t sn = w_down.b_start_n[b] + k;
                down_sn[b][k] = sn;
                down_boff[b][k] = k * dn_kt * w_down.tile_bytes;
                if (sn == 0u) {
                    down_role[b][k] = 1u;
                    c0_lc = CoreCoord{b, k};
                } else if (sn < 8u) {
                    down_role[b][k] = 2u;
                } else {
                    down_role[b][k] = 3u;
                }
            }
        }
        std::vector<CoreCoord> cores;
        cores.reserve(64u);
        for (uint32_t b = 0u; b < BH_N_BANKS; ++b) {
            for (uint32_t s = 0u; s < 8u; ++s) {
                cores.push_back(CoreCoord{b, s});
            }
        }
        CoreRangeSet all_cores = q4_crs_from_vec(cores);
        Program prog = CreateProgram(*dev);
        q4_add_cb(prog, all_cores, tt::CBIndex::c_0, 8u * Q4_TILE_BF16, Q4_TILE_BF16, tt::DataFormat::Float16_b);
        q4_add_cb(prog, all_cores, tt::CBIndex::c_1, 32u * w_up.tile_bytes, w_up.tile_bytes, b_up_df);
        q4_add_cb(prog, all_cores, tt::CBIndex::c_2, 4u * Q4_TILE_BF16, Q4_TILE_BF16, tt::DataFormat::Float16_b);
        q4_add_cb(prog, all_cores, tt::CBIndex::c_16, Q4_TILE_BF16, Q4_TILE_BF16, tt::DataFormat::Float16_b);
        q4_add_cb(prog, all_cores, tt::CBIndex::c_24, 4u * Q4_TILE_BF16, Q4_TILE_BF16, tt::DataFormat::Float16_b);
        q4_add_cb(prog, all_cores, tt::CBIndex::c_3, 32u * Q4_TILE_BF16, Q4_TILE_BF16, tt::DataFormat::Float16_b);
        q4_add_cb(prog, all_cores, tt::CBIndex::c_4, 32u * w_down.tile_bytes, w_down.tile_bytes, b_dn_df);
        q4_add_cb(prog, all_cores, tt::CBIndex::c_5, Q4_TILE_BF16, Q4_TILE_BF16, tt::DataFormat::Float16_b);

        uint32_t sem_p1 = CreateSemaphore(prog, all_cores, 0u);
        uint32_t sem_rdy = CreateSemaphore(prog, all_cores, 0u);
        uint32_t sem_go = CreateSemaphore(prog, all_cores, 0u);
        uint32_t sem_valid = CreateSemaphore(prog, all_cores, 1u);

        std::vector<uint32_t> rct = {3u};
        TensorAccessorArgs(*norm).append_to(rct);
        TensorAccessorArgs(*norm).append_to(rct);
        bool has_tap = (tap_out != nullptr);
        std::vector<uint32_t> wct = {has_tap ? 8u : 7u};
        TensorAccessorArgs(*c_out).append_to(wct);
        TensorAccessorArgs(*ig_out).append_to(wct);
        if (has_tap) {
            TensorAccessorArgs(*tap_out).append_to(wct);
        }

        auto rd = CreateKernel(prog, q4_kpath("bh_qwen4/mm/reader_hc_up_mix.cpp"), all_cores,
            DataMovementConfig{.processor = DataMovementProcessor::RISCV_0, .noc = NOC::NOC_0, .compile_args = rct});
        auto wr = CreateKernel(prog, q4_kpath("bh_qwen4/mm/writer_mm_bank.cpp"), all_cores,
            DataMovementConfig{.processor = DataMovementProcessor::RISCV_1, .noc = NOC::NOC_1, .compile_args = wct});
        auto cp = CreateKernel(prog, q4_kpath("bh_qwen4/mm/compute_hc_up_mix.cpp"), all_cores,
            ComputeConfig{.math_fidelity = w_up.is_bfp8 ? MathFidelity::HiFi2 : MathFidelity::LoFi, .compile_args = {q4_f32_bits(inv_m), 3u}});

        CoreCoord c0_phys = dev->worker_core_from_logical_core(c0_lc);
        CoreCoord pa0 = dev->worker_core_from_logical_core({1u, 0u});
        CoreCoord pa1 = dev->worker_core_from_logical_core({7u, 0u});
        CoreCoord pb0 = dev->worker_core_from_logical_core({0u, 1u});
        CoreCoord pb1 = dev->worker_core_from_logical_core({7u, 7u});
        uint32_t ax0 = static_cast<uint32_t>(std::max(pa0.x, pa1.x));
        uint32_t ay0 = static_cast<uint32_t>(std::max(pa0.y, pa1.y));
        uint32_t ax1 = static_cast<uint32_t>(std::min(pa0.x, pa1.x));
        uint32_t ay1 = static_cast<uint32_t>(std::min(pa0.y, pa1.y));
        uint32_t bx0 = static_cast<uint32_t>(std::max(pb0.x, pb1.x));
        uint32_t by0 = static_cast<uint32_t>(std::max(pb0.y, pb1.y));
        uint32_t bx1 = static_cast<uint32_t>(std::min(pb0.x, pb1.x));
        uint32_t by1 = static_cast<uint32_t>(std::min(pb0.y, pb1.y));

        uint32_t up_tile_boff = 32u * w_up.tile_bytes;
        for (uint32_t b = 0u; b < BH_N_BANKS; ++b) {
            for (uint32_t s = 0u; s < 8u; ++s) {
                CoreCoord cc{b, s};
                uint32_t td = b * 8u + s;
                uint32_t role = down_role[b][s];
                SetRuntimeArgs(prog, rd, cc, {
                    static_cast<uint32_t>(norm->address()),
                    static_cast<uint32_t>(w_up.hc_up_mix_buf->address()),
                    static_cast<uint32_t>(w_down.buf->address()),
                    b, s * up_tile_boff, down_boff[b][s], td, et, role, dn_kt
                });
                std::vector<uint32_t> w_rt = {
                    static_cast<uint32_t>(c_out->address()),
                    static_cast<uint32_t>(ig_out->address()),
                    td, role, down_sn[b][s],
                    static_cast<uint32_t>(c0_phys.x),
                    static_cast<uint32_t>(c0_phys.y),
                    ax0, ay0, ax1, ay1, 7u,
                    bx0, by0, bx1, by1, 56u,
                    sem_p1, sem_rdy, sem_go, sem_valid
                };
                if (has_tap) {
                    w_rt.push_back(static_cast<uint32_t>(tap_out->address()));
                    w_rt.push_back(tap_tile_off);
                }
                SetRuntimeArgs(prog, wr, cc, w_rt);
                SetRuntimeArgs(prog, cp, cc, {role, dn_kt});
            }
        }
        distributed::MeshWorkload wl;
        wl.add_program(dev_range, std::move(prog));
        return wl;
    }

    distributed::MeshWorkload wl_hc_up_mix_pf(
        const std::shared_ptr<distributed::MeshBuffer>& a,
        const DenseWeight& w,
        const std::shared_ptr<distributed::MeshBuffer>& norm,
        const std::shared_ptr<distributed::MeshBuffer>& c,
        uint32_t mt,
        float inv_m
    ) {
        tt::DataFormat b_df = w.is_bfp8 ? tt::DataFormat::Bfp8_b : tt::DataFormat::Bfp4_b;
        uint32_t et = embd_tiles();
        bool use_96 = (mt >= 16u && grid_size.x >= 10u && grid_size.y >= 10u);
        uint32_t n_td_per_core = use_96 ? 2u : 1u;
        struct UpJob {
            CoreCoord cc;
            bool is_sender;
            uint32_t bank;
            uint32_t boff;
            uint32_t td;
            uint32_t m_start;
            uint32_t m_cnt;
            CoreCoord s_lc;
            CoreCoord pa0, pa1;
            uint32_t nd_a;
            CoreCoord pb0, pb1;
            uint32_t nd_b;
        };
        std::vector<UpJob> jobs;
        std::vector<CoreCoord> cores, s_cores, r_cores;
        uint32_t tile_boff = 32u * w.tile_bytes;
        if (use_96) {
            uint32_t base_m = mt / 3u;
            uint32_t rem_m = mt % 3u;
            uint32_t ms[3], mc[3];
            for (uint32_t s = 0u; s < 3u; ++s) {
                ms[s] = s * base_m + std::min(s, rem_m);
                mc[s] = base_m + ((s < rem_m) ? 1u : 0u);
            }
            jobs.reserve(96u);
            cores.reserve(96u);
            for (uint32_t s = 0u; s < 2u; ++s) {
                uint32_t x0 = s * 4u;
                CoreCoord slc{x0, 0u};
                for (uint32_t b = 0u; b < BH_N_BANKS; ++b) {
                    for (uint32_t p = 0u; p < 4u; ++p) {
                        CoreCoord cc{x0 + p, b};
                        bool is_s = (p == 0u && b == 0u);
                        cores.push_back(cc);
                        if (is_s) s_cores.push_back(cc); else r_cores.push_back(cc);
                        jobs.push_back(UpJob{
                            cc, is_s, b, (p * 2u) * tile_boff, b * 8u + p * 2u,
                            ms[s], mc[s], slc,
                            CoreCoord{x0 + 1u, 0u}, CoreCoord{x0 + 3u, 0u}, 3u,
                            CoreCoord{x0, 1u}, CoreCoord{x0 + 3u, 7u}, 28u
                        });
                    }
                }
            }
            for (uint32_t b = 0u; b < BH_N_BANKS; ++b) {
                for (uint32_t p = 0u; p < 2u; ++p) {
                    CoreCoord cc{8u + p, b};
                    bool is_s = (p == 0u && b == 0u);
                    cores.push_back(cc);
                    if (is_s) s_cores.push_back(cc); else r_cores.push_back(cc);
                    jobs.push_back(UpJob{
                        cc, is_s, b, (p * 2u) * tile_boff, b * 8u + p * 2u,
                        ms[2], mc[2], CoreCoord{8u, 0u},
                        CoreCoord{9u, 0u}, CoreCoord{9u, 0u}, 1u,
                        CoreCoord{8u, 1u}, CoreCoord{9u, 7u}, 14u
                    });
                }
                for (uint32_t p = 2u; p < 4u; ++p) {
                    CoreCoord cc{b, 8u + (p - 2u)};
                    bool is_s = (b == 0u && p == 2u);
                    cores.push_back(cc);
                    if (is_s) s_cores.push_back(cc); else r_cores.push_back(cc);
                    jobs.push_back(UpJob{
                        cc, is_s, b, (p * 2u) * tile_boff, b * 8u + p * 2u,
                        ms[2], mc[2], CoreCoord{0u, 8u},
                        CoreCoord{1u, 8u}, CoreCoord{7u, 8u}, 7u,
                        CoreCoord{0u, 9u}, CoreCoord{7u, 9u}, 8u
                    });
                }
            }
        } else {
            jobs.reserve(64u);
            cores.reserve(64u);
            for (uint32_t b = 0u; b < BH_N_BANKS; ++b) {
                for (uint32_t ti = 0u; ti < 8u; ++ti) {
                    CoreCoord cc{ti, b};
                    bool is_s = (ti == 0u && b == 0u);
                    cores.push_back(cc);
                    if (is_s) s_cores.push_back(cc); else r_cores.push_back(cc);
                    jobs.push_back(UpJob{
                        cc, is_s, b, ti * tile_boff, b * 8u + ti,
                        0u, mt, CoreCoord{0u, 0u},
                        CoreCoord{1u, 0u}, CoreCoord{7u, 0u}, 7u,
                        CoreCoord{0u, 1u}, CoreCoord{7u, 7u}, 56u
                    });
                }
            }
        }
        CoreRangeSet all_cores = q4_crs_from_vec(cores);
        Program prog = CreateProgram(*dev);
        q4_add_cb(prog, all_cores, tt::CBIndex::c_0, 128u * Q4_TILE_BF16, Q4_TILE_BF16, tt::DataFormat::Float16_b);
        q4_add_cb(prog, all_cores, tt::CBIndex::c_1, n_td_per_core * 32u * w.tile_bytes, w.tile_bytes, b_df);
        q4_add_cb(prog, all_cores, tt::CBIndex::c_2, 64u * Q4_TILE_BF16, Q4_TILE_BF16, tt::DataFormat::Float16_b);
        q4_add_cb(prog, all_cores, tt::CBIndex::c_16, 8u * Q4_TILE_BF16, Q4_TILE_BF16, tt::DataFormat::Float16_b);
        q4_add_cb(prog, all_cores, tt::CBIndex::c_24, 32u * Q4_TILE_BF16, Q4_TILE_BF16, tt::DataFormat::Float16_b);
        uint32_t sender_sem = CreateSemaphore(prog, all_cores, 0u);
        uint32_t recv_sem = CreateSemaphore(prog, all_cores, 0u);
        uint32_t valid_sem = CreateSemaphore(prog, all_cores, 1u);
        std::vector<uint32_t> rct_s = {1u};
        TensorAccessorArgs(*a).append_to(rct_s);
        TensorAccessorArgs(*norm).append_to(rct_s);
        std::vector<uint32_t> rct_r = {2u};
        TensorAccessorArgs(*a).append_to(rct_r);
        TensorAccessorArgs(*norm).append_to(rct_r);
        std::vector<uint32_t> wct = {5u};
        TensorAccessorArgs(*c).append_to(wct);
        auto rd_s = CreateKernel(prog, q4_kpath("bh_qwen4/mm/reader_hc_up_mix.cpp"), q4_crs_from_vec(s_cores),
            DataMovementConfig{.processor = DataMovementProcessor::RISCV_0, .noc = NOC::NOC_0, .compile_args = rct_s});
        auto rd_r = CreateKernel(prog, q4_kpath("bh_qwen4/mm/reader_hc_up_mix.cpp"), q4_crs_from_vec(r_cores),
            DataMovementConfig{.processor = DataMovementProcessor::RISCV_0, .noc = NOC::NOC_0, .compile_args = rct_r});
        auto wr = CreateKernel(prog, q4_kpath("bh_qwen4/mm/writer_moe_scatter.cpp"), all_cores,
            DataMovementConfig{.processor = DataMovementProcessor::RISCV_1, .noc = NOC::NOC_1, .compile_args = wct});
        auto cp = CreateKernel(prog, q4_kpath("bh_qwen4/mm/compute_hc_up_mix.cpp"), all_cores,
            ComputeConfig{.math_fidelity = (mt > 4u) ? MathFidelity::LoFi : (w.is_bfp8 ? MathFidelity::HiFi2 : MathFidelity::LoFi), .compile_args = {q4_f32_bits(inv_m), 1u}});
        for (const auto& jb : jobs) {
            CoreCoord s_phys = dev->worker_core_from_logical_core(jb.s_lc);
            CoreCoord pa0 = dev->worker_core_from_logical_core(jb.pa0);
            CoreCoord pa1 = dev->worker_core_from_logical_core(jb.pa1);
            CoreCoord pb0 = dev->worker_core_from_logical_core(jb.pb0);
            CoreCoord pb1 = dev->worker_core_from_logical_core(jb.pb1);
            uint32_t mx0 = static_cast<uint32_t>(std::min(pa0.x, pa1.x));
            uint32_t my0 = static_cast<uint32_t>(std::min(pa0.y, pa1.y));
            uint32_t mx1 = static_cast<uint32_t>(std::max(pa0.x, pa1.x));
            uint32_t my1 = static_cast<uint32_t>(std::max(pa0.y, pa1.y));
            uint32_t bx0 = static_cast<uint32_t>(std::min(pb0.x, pb1.x));
            uint32_t by0 = static_cast<uint32_t>(std::min(pb0.y, pb1.y));
            uint32_t bx1 = static_cast<uint32_t>(std::max(pb0.x, pb1.x));
            uint32_t by1 = static_cast<uint32_t>(std::max(pb0.y, pb1.y));
            SetRuntimeArgs(prog, jb.is_sender ? rd_s : rd_r, jb.cc, {
                static_cast<uint32_t>(a->address()),
                static_cast<uint32_t>(w.hc_up_mix_buf->address()),
                static_cast<uint32_t>(norm->address()),
                jb.bank, jb.boff, jb.td, n_td_per_core, et, jb.m_cnt,
                mx0, my0, mx1, my1, jb.nd_a,
                static_cast<uint32_t>(s_phys.x),
                static_cast<uint32_t>(s_phys.y),
                sender_sem, recv_sem, valid_sem,
                bx0, by0, bx1, by1, jb.nd_b, jb.m_start
            });
            SetRuntimeArgs(prog, wr, jb.cc, {
                static_cast<uint32_t>(c->address()),
                jb.td, n_td_per_core, jb.m_start, jb.m_cnt, 1u
            });
            SetRuntimeArgs(prog, cp, jb.cc, {n_td_per_core, jb.m_cnt});
        }
        distributed::MeshWorkload wl;
        wl.add_program(dev_range, std::move(prog));
        return wl;
    }

    distributed::MeshWorkload wl_mm_bank_split4(
        const std::shared_ptr<distributed::MeshBuffer>& a,
        const DenseWeight& w,
        const std::shared_ptr<distributed::MeshBuffer>& c0,
        const std::shared_ptr<distributed::MeshBuffer>& c1,
        const std::shared_ptr<distributed::MeshBuffer>& c2,
        const std::shared_ptr<distributed::MeshBuffer>& c3,
        uint32_t cut1,
        uint32_t cut2,
        uint32_t cut3,
        uint32_t c0_tile_off,
        uint32_t c3_tile_off
    ) {
        uint32_t kt = w.kt;
        uint32_t sub_w = w.sub_w;
        uint32_t is_l1 = w.rm_tiled ? 1u : 0u;
        uint32_t max_bk = w.is_bfp8 ? ((sub_w >= 8u) ? 4u : 8u) : ((kt > 128u) ? 8u : 16u);
        uint32_t block_k = std::min<uint32_t>(kt, max_bk);
        tt::DataFormat b_df = w.is_bfp8 ? tt::DataFormat::Bfp8_b : tt::DataFormat::Bfp4_b;

        std::vector<CoreCoord> cores;
        std::vector<uint32_t> cb_banks, cb_sn, cb_nt, cb_boff, cb_noc1, cb_mrole;
        bool use_a_mcast = false;
        bool a_is_l1 = (a->device_local_config().buffer_type == BufferType::L1);
        if (w.has_mm_cores) {
            bool can_mc = (!a_is_l1 && kt <= 128u && grid_size.y >= BH_N_BANKS && grid_size.x >= 2u);
            uint32_t cnt_sub[2] = {0u, 0u};
            if (can_mc) {
                for (uint32_t i = 0u; i < BH_MM_SUB_CORES; ++i) {
                    if (w.mm_cores[i].n_tiles > 0u) ++cnt_sub[i & 1u];
                }
            }
            bool mc_sub[2] = {can_mc && cnt_sub[0] == BH_N_BANKS, can_mc && cnt_sub[1] == BH_N_BANKS};
            use_a_mcast = mc_sub[0] || mc_sub[1];
            for (uint32_t i = 0u; i < BH_MM_SUB_CORES; ++i) {
                const auto& m = w.mm_cores[i];
                if (m.n_tiles == 0u) continue;
                uint32_t sub = i & 1u;
                uint32_t b = m.bank_id;
                cores.push_back(use_a_mcast ? CoreCoord{sub, b} : mm_core_coords[i]);
                cb_banks.push_back(b);
                cb_sn.push_back(m.start_n);
                cb_nt.push_back(m.n_tiles);
                cb_boff.push_back(m.b_bank_off);
                cb_noc1.push_back(sub);
                cb_mrole.push_back(mc_sub[sub] ? ((b == 0u) ? 1u : 2u) : 0u);
            }
        } else {
            uint32_t active_b = 0u;
            for (uint32_t b = 0u; b < BH_N_BANKS; ++b) {
                if (w.b_nt[b] > 0u) ++active_b;
            }
            use_a_mcast = (!a_is_l1 && kt <= 128u && active_b == BH_N_BANKS && grid_size.y >= BH_N_BANKS);
            for (uint32_t b = 0u; b < BH_N_BANKS; ++b) {
                if (w.b_nt[b] == 0u) continue;
                cores.push_back(use_a_mcast ? CoreCoord{0u, b} : bank_core0[b]);
                cb_banks.push_back(b);
                cb_sn.push_back(w.b_start_n[b]);
                cb_nt.push_back(w.b_nt[b]);
                cb_boff.push_back(0u);
                cb_noc1.push_back(0u);
                cb_mrole.push_back(use_a_mcast ? ((b == 0u) ? 1u : 2u) : 0u);
            }
        }

        Program prog = CreateProgram(*dev);
        CoreRangeSet all_cores = q4_crs_from_vec(cores);
        bool cache_a = (kt <= 128u);
        uint32_t cb0_tiles = cache_a ? kt : (2u * block_k);
        uint32_t cb1_bufs = (is_l1 == 0u && kt <= 64u) ? 3u : 2u;
        q4_add_cb(prog, all_cores, tt::CBIndex::c_0, cb0_tiles * Q4_TILE_BF16, Q4_TILE_BF16, tt::DataFormat::Float16_b);
        q4_add_cb(prog, all_cores, tt::CBIndex::c_1, cb1_bufs * block_k * sub_w * w.tile_bytes, w.tile_bytes, b_df);
        q4_add_cb(prog, all_cores, tt::CBIndex::c_16, 2u * sub_w * Q4_TILE_BF16, Q4_TILE_BF16, tt::DataFormat::Float16_b);

        uint32_t sender_sem = 0u, recv_sem = 0u, valid_sem = 0u;
        if (use_a_mcast) {
            sender_sem = CreateSemaphore(prog, all_cores, 0u);
            recv_sem = CreateSemaphore(prog, all_cores, 0u);
            valid_sem = CreateSemaphore(prog, all_cores, 1u);
        }

        auto make_rct = [&](uint32_t mrole) {
            std::vector<uint32_t> rct = {is_l1, 0u, mrole};
            TensorAccessorArgs(*a).append_to(rct);
            if (is_l1) TensorAccessorArgs(*w.buf).append_to(rct);
            return rct;
        };
        std::vector<uint32_t> wct = {6u};
        TensorAccessorArgs(*c0).append_to(wct);
        TensorAccessorArgs(*c1).append_to(wct);
        TensorAccessorArgs(*c2).append_to(wct);
        TensorAccessorArgs(*c3).append_to(wct);

        std::vector<CoreCoord> c_n0, c_n1;
        std::vector<CoreCoord> r_grp[2][3];
        for (size_t i = 0u; i < cores.size(); ++i) {
            uint32_t u1 = cb_noc1[i];
            if (u1) c_n1.push_back(cores[i]);
            else c_n0.push_back(cores[i]);
            r_grp[u1][cb_mrole[i]].push_back(cores[i]);
        }
        KernelHandle rd_k[2][3]{};
        KernelHandle wr0 = 0, wr1 = 0;
        for (uint32_t mr = 0u; mr < 3u; ++mr) {
            if (!r_grp[0][mr].empty()) {
                rd_k[0][mr] = CreateKernel(prog, q4_kpath("bh_qwen4/mm/reader_mm_bank.cpp"), q4_crs_from_vec(r_grp[0][mr]),
                    DataMovementConfig{.processor = DataMovementProcessor::RISCV_0, .noc = NOC::NOC_0, .compile_args = make_rct(mr)});
            }
            if (!r_grp[1][mr].empty()) {
                rd_k[1][mr] = CreateKernel(prog, q4_kpath("bh_qwen4/mm/reader_mm_bank.cpp"), q4_crs_from_vec(r_grp[1][mr]),
                    DataMovementConfig{.processor = DataMovementProcessor::RISCV_1, .noc = NOC::NOC_1, .compile_args = make_rct(mr)});
            }
        }
        if (!c_n0.empty()) {
            wr0 = CreateKernel(prog, q4_kpath("bh_qwen4/mm/writer_mm_bank.cpp"), q4_crs_from_vec(c_n0),
                DataMovementConfig{.processor = DataMovementProcessor::RISCV_1, .noc = NOC::NOC_1, .compile_args = wct});
        }
        if (!c_n1.empty()) {
            wr1 = CreateKernel(prog, q4_kpath("bh_qwen4/mm/writer_mm_bank.cpp"), q4_crs_from_vec(c_n1),
                DataMovementConfig{.processor = DataMovementProcessor::RISCV_0, .noc = NOC::NOC_0, .compile_args = wct});
        }
        auto cp = CreateKernel(prog, q4_kpath("bh_qwen4/mm/compute_mm_bank.cpp"), all_cores,
            ComputeConfig{.math_fidelity = w.is_bfp8 ? MathFidelity::HiFi2 : MathFidelity::LoFi, .compile_args = {0u}});

        for (size_t i = 0u; i < cores.size(); ++i) {
            uint32_t u1 = cb_noc1[i];
            uint32_t mr = cb_mrole[i];
            std::vector<uint32_t> r_rt = {
                static_cast<uint32_t>(a->address()),
                static_cast<uint32_t>(w.buf->address()),
                cb_banks[i], cb_boff[i], kt, cb_nt[i], sub_w, block_k, 0u, cb_sn[i], 0u, w.nt
            };
            if (mr != 0u) {
                uint32_t col = cores[i].x;
                CoreCoord s_phys = dev->worker_core_from_logical_core({col, 0u});
                CoreCoord p0 = dev->worker_core_from_logical_core({col, 1u});
                CoreCoord p1 = dev->worker_core_from_logical_core({col, BH_N_BANKS - 1u});
                uint32_t mx0 = static_cast<uint32_t>(u1 ? std::max(p0.x, p1.x) : std::min(p0.x, p1.x));
                uint32_t my0 = static_cast<uint32_t>(u1 ? std::max(p0.y, p1.y) : std::min(p0.y, p1.y));
                uint32_t mx1 = static_cast<uint32_t>(u1 ? std::min(p0.x, p1.x) : std::max(p0.x, p1.x));
                uint32_t my1 = static_cast<uint32_t>(u1 ? std::min(p0.y, p1.y) : std::max(p0.y, p1.y));
                r_rt.insert(r_rt.end(), {
                    mx0, my0, mx1, my1, BH_N_BANKS - 1u,
                    static_cast<uint32_t>(s_phys.x),
                    static_cast<uint32_t>(s_phys.y),
                    sender_sem, recv_sem, valid_sem
                });
            }
            SetRuntimeArgs(prog, rd_k[u1][mr], cores[i], r_rt);
            SetRuntimeArgs(prog, u1 ? wr1 : wr0, cores[i], {
                static_cast<uint32_t>(c0->address()),
                cb_sn[i], cb_nt[i], sub_w, static_cast<uint32_t>(i), 1u, 0u, c0_tile_off,
                static_cast<uint32_t>(c1->address()),
                static_cast<uint32_t>(c2->address()),
                static_cast<uint32_t>(c3->address()),
                cut1, cut2, cut3, c3_tile_off
            });
            SetRuntimeArgs(prog, cp, cores[i], {kt, cb_nt[i], sub_w, block_k});
        }
        distributed::MeshWorkload wl;
        wl.add_program(dev_range, std::move(prog));
        return wl;
    }

    distributed::MeshWorkload wl_hc_inject_norm(
        const std::shared_ptr<distributed::MeshBuffer>& st,
        const std::shared_ptr<distributed::MeshBuffer>& dt,
        const std::shared_ptr<distributed::MeshBuffer>& ig,
        const std::shared_ptr<distributed::MeshBuffer>& w,
        const std::shared_ptr<distributed::MeshBuffer>& st_out,
        const std::shared_ptr<distributed::MeshBuffer>& norm_out,
        uint32_t n_streams,
        uint32_t n_tiles
    ) {
        std::vector<CoreCoord> cores;
        cores.reserve(n_streams);
        for (uint32_t s = 0u; s < n_streams; ++s) {
            cores.push_back(CoreCoord{s % grid_size.x, s / grid_size.x});
        }
        CoreRangeSet all_cores = q4_crs_from_vec(cores);
        Program prog = CreateProgram(*dev);
        q4_add_cb(prog, all_cores, tt::CBIndex::c_0, 16u * Q4_TILE_BF16, Q4_TILE_BF16, tt::DataFormat::Float16_b);
        q4_add_cb(prog, all_cores, tt::CBIndex::c_1, 16u * Q4_TILE_BF16, Q4_TILE_BF16, tt::DataFormat::Float16_b);
        q4_add_cb(prog, all_cores, tt::CBIndex::c_2, Q4_TILE_BF16, Q4_TILE_BF16, tt::DataFormat::Float16_b);
        q4_add_cb(prog, all_cores, tt::CBIndex::c_3, 16u * Q4_TILE_BF16, Q4_TILE_BF16, tt::DataFormat::Float16_b);
        q4_add_cb(prog, all_cores, tt::CBIndex::c_4, Q4_TILE_BF16, Q4_TILE_BF16, tt::DataFormat::Float16_b);
        q4_add_cb(prog, all_cores, tt::CBIndex::c_5, Q4_TILE_BF16, Q4_TILE_BF16, tt::DataFormat::Float16_b);
        q4_add_cb(prog, all_cores, tt::CBIndex::c_16, 16u * Q4_TILE_BF16, Q4_TILE_BF16, tt::DataFormat::Float16_b);
        q4_add_cb(prog, all_cores, tt::CBIndex::c_17, 16u * Q4_TILE_BF16, Q4_TILE_BF16, tt::DataFormat::Float16_b);
        q4_add_cb(prog, all_cores, tt::CBIndex::c_24, Q4_TILE_BF16, Q4_TILE_BF16, tt::DataFormat::Float16_b);
        q4_add_cb(prog, all_cores, tt::CBIndex::c_25, Q4_TILE_BF16, Q4_TILE_BF16, tt::DataFormat::Float16_b);
        q4_add_cb(prog, all_cores, tt::CBIndex::c_26, 16u * Q4_TILE_BF16, Q4_TILE_BF16, tt::DataFormat::Float16_b);
        q4_add_cb(prog, all_cores, tt::CBIndex::c_27, n_tiles * Q4_TILE_BF16, Q4_TILE_BF16, tt::DataFormat::Float16_b);
        q4_add_cb(prog, all_cores, tt::CBIndex::c_29, Q4_TILE_BF16, Q4_TILE_BF16, tt::DataFormat::Float16_b);
        uint32_t eps_b = q4_f32_bits(rms_eps);
        uint32_t inv_n_b = q4_f32_bits(1.0f / static_cast<float>(n_tiles * 32u));
        std::vector<uint32_t> rct = {7u, n_tiles, eps_b, inv_n_b};
        TensorAccessorArgs(*st).append_to(rct);
        TensorAccessorArgs(*dt).append_to(rct);
        TensorAccessorArgs(*ig).append_to(rct);
        TensorAccessorArgs(*w).append_to(rct);
        std::vector<uint32_t> wct = {7u, n_tiles};
        TensorAccessorArgs(*st_out).append_to(wct);
        TensorAccessorArgs(*norm_out).append_to(wct);
        auto rd = CreateKernel(prog, q4_kpath("bh_qwen4/ops/reader_hc.cpp"), all_cores,
            DataMovementConfig{.processor = DataMovementProcessor::RISCV_0, .noc = NOC::NOC_0, .compile_args = rct});
        auto wr = CreateKernel(prog, q4_kpath("bh_qwen4/ops/writer_hc.cpp"), all_cores,
            DataMovementConfig{.processor = DataMovementProcessor::RISCV_1, .noc = NOC::NOC_1, .compile_args = wct});
        auto cp = CreateKernel(prog, q4_kpath("bh_qwen4/ops/compute_hc.cpp"), all_cores,
            ComputeConfig{.math_fidelity = MathFidelity::HiFi2, .compile_args = {7u, n_tiles, eps_b}});
        for (uint32_t s = 0u; s < n_streams; ++s) {
            SetRuntimeArgs(prog, rd, cores[s], {
                static_cast<uint32_t>(st->address()),
                static_cast<uint32_t>(dt->address()),
                static_cast<uint32_t>(ig->address()),
                static_cast<uint32_t>(w->address()),
                s
            });
            SetRuntimeArgs(prog, wr, cores[s], {
                static_cast<uint32_t>(st_out->address()),
                static_cast<uint32_t>(norm_out->address()),
                s
            });
            SetRuntimeArgs(prog, cp, cores[s], {});
        }
        distributed::MeshWorkload wl;
        wl.add_program(dev_range, std::move(prog));
        return wl;
    }

    distributed::MeshWorkload wl_hc_post_ffn_norm(
        const std::shared_ptr<distributed::MeshBuffer>& rl,
        const std::shared_ptr<distributed::MeshBuffer>& moe,
        const std::shared_ptr<distributed::MeshBuffer>& sh,
        const std::shared_ptr<distributed::MeshBuffer>& ig,
        const std::shared_ptr<distributed::MeshBuffer>& st,
        const std::shared_ptr<distributed::MeshBuffer>& w,
        const std::shared_ptr<distributed::MeshBuffer>& st_out,
        const std::shared_ptr<distributed::MeshBuffer>& norm_out,
        uint32_t n_streams,
        uint32_t n_tiles
    ) {
        std::vector<CoreCoord> cores;
        cores.reserve(n_streams);
        for (uint32_t s = 0u; s < n_streams; ++s) {
            cores.push_back(CoreCoord{s % grid_size.x, s / grid_size.x});
        }
        CoreRangeSet all_cores = q4_crs_from_vec(cores);
        Program prog = CreateProgram(*dev);
        q4_add_cb(prog, all_cores, tt::CBIndex::c_0, 16u * Q4_TILE_BF16, Q4_TILE_BF16, tt::DataFormat::Float16_b);
        q4_add_cb(prog, all_cores, tt::CBIndex::c_1, 16u * Q4_TILE_BF16, Q4_TILE_BF16, tt::DataFormat::Float16_b);
        q4_add_cb(prog, all_cores, tt::CBIndex::c_2, Q4_TILE_BF16, Q4_TILE_BF16, tt::DataFormat::Float16_b);
        q4_add_cb(prog, all_cores, tt::CBIndex::c_3, 16u * Q4_TILE_BF16, Q4_TILE_BF16, tt::DataFormat::Float16_b);
        q4_add_cb(prog, all_cores, tt::CBIndex::c_4, Q4_TILE_BF16, Q4_TILE_BF16, tt::DataFormat::Float16_b);
        q4_add_cb(prog, all_cores, tt::CBIndex::c_5, Q4_TILE_BF16, Q4_TILE_BF16, tt::DataFormat::Float16_b);
        q4_add_cb(prog, all_cores, tt::CBIndex::c_6, Q4_TILE_BF16, Q4_TILE_BF16, tt::DataFormat::Float16_b);
        q4_add_cb(prog, all_cores, tt::CBIndex::c_7, 16u * Q4_TILE_BF16, Q4_TILE_BF16, tt::DataFormat::Float16_b);
        q4_add_cb(prog, all_cores, tt::CBIndex::c_16, 16u * Q4_TILE_BF16, Q4_TILE_BF16, tt::DataFormat::Float16_b);
        q4_add_cb(prog, all_cores, tt::CBIndex::c_17, 16u * Q4_TILE_BF16, Q4_TILE_BF16, tt::DataFormat::Float16_b);
        q4_add_cb(prog, all_cores, tt::CBIndex::c_24, Q4_TILE_BF16, Q4_TILE_BF16, tt::DataFormat::Float16_b);
        q4_add_cb(prog, all_cores, tt::CBIndex::c_25, Q4_TILE_BF16, Q4_TILE_BF16, tt::DataFormat::Float16_b);
        q4_add_cb(prog, all_cores, tt::CBIndex::c_26, 16u * Q4_TILE_BF16, Q4_TILE_BF16, tt::DataFormat::Float16_b);
        q4_add_cb(prog, all_cores, tt::CBIndex::c_27, n_tiles * Q4_TILE_BF16, Q4_TILE_BF16, tt::DataFormat::Float16_b);
        q4_add_cb(prog, all_cores, tt::CBIndex::c_28, Q4_TILE_BF16, Q4_TILE_BF16, tt::DataFormat::Float16_b);
        q4_add_cb(prog, all_cores, tt::CBIndex::c_29, Q4_TILE_BF16, Q4_TILE_BF16, tt::DataFormat::Float16_b);
        uint32_t eps_b = q4_f32_bits(rms_eps);
        uint32_t inv_n_b = q4_f32_bits(1.0f / static_cast<float>(n_tiles * 32u));
        std::vector<uint32_t> rct = {8u, n_tiles, eps_b, inv_n_b};
        TensorAccessorArgs(*rl).append_to(rct);
        TensorAccessorArgs(*moe).append_to(rct);
        TensorAccessorArgs(*sh).append_to(rct);
        TensorAccessorArgs(*ig).append_to(rct);
        TensorAccessorArgs(*st).append_to(rct);
        TensorAccessorArgs(*w).append_to(rct);
        std::vector<uint32_t> wct = {8u, n_tiles};
        TensorAccessorArgs(*st_out).append_to(wct);
        TensorAccessorArgs(*norm_out).append_to(wct);
        auto rd = CreateKernel(prog, q4_kpath("bh_qwen4/ops/reader_hc.cpp"), all_cores,
            DataMovementConfig{.processor = DataMovementProcessor::RISCV_0, .noc = NOC::NOC_0, .compile_args = rct});
        auto wr = CreateKernel(prog, q4_kpath("bh_qwen4/ops/writer_hc.cpp"), all_cores,
            DataMovementConfig{.processor = DataMovementProcessor::RISCV_1, .noc = NOC::NOC_1, .compile_args = wct});
        auto cp = CreateKernel(prog, q4_kpath("bh_qwen4/ops/compute_hc.cpp"), all_cores,
            ComputeConfig{.math_fidelity = MathFidelity::HiFi2, .compile_args = {8u, n_tiles, eps_b}});
        for (uint32_t s = 0u; s < n_streams; ++s) {
            SetRuntimeArgs(prog, rd, cores[s], {
                static_cast<uint32_t>(rl->address()),
                static_cast<uint32_t>(moe->address()),
                static_cast<uint32_t>(sh->address()),
                static_cast<uint32_t>(ig->address()),
                static_cast<uint32_t>(st->address()),
                static_cast<uint32_t>(w->address()),
                s
            });
            SetRuntimeArgs(prog, wr, cores[s], {
                static_cast<uint32_t>(st_out->address()),
                static_cast<uint32_t>(norm_out->address()),
                s
            });
            SetRuntimeArgs(prog, cp, cores[s], {});
        }
        distributed::MeshWorkload wl;
        wl.add_program(dev_range, std::move(prog));
        return wl;
    }

    void append_lmhead(
        std::vector<distributed::MeshWorkload>& out,
        const std::shared_ptr<distributed::MeshBuffer>& a,
        uint32_t m_rows,
        bool top1_only = false,
        const DenseWeight* w_override = nullptr,
        uint32_t vocab_override = 0u
    ) {
        const DenseWeight& lm_w = w_override ? *w_override : lm_head;
        uint32_t eff_vocab = (vocab_override != 0u) ? vocab_override : static_cast<uint32_t>(vocab_size);
        const auto& pbuf = top1_only ? lm_partial_top1_buf : lm_partial_buf;
        uint32_t kt = lm_w.kt;
        uint32_t sub_w = lm_w.sub_w;
        uint32_t block_k = std::min<uint32_t>(kt, lm_w.is_bfp8 ? 4u : 16u);
        tt::DataFormat b_df = lm_w.is_bfp8 ? tt::DataFormat::Bfp8_b : tt::DataFormat::Bfp4_b;
        std::vector<CoreCoord> active_coords;
        std::vector<LmSubCore> active_meta;
        std::vector<uint32_t> active_noc1;
        for (uint32_t i = 0u; i < BH_LMHEAD_CORES; ++i) {
            if (lm_w.lm_cores[i].n_tiles == 0u) continue;
            active_coords.push_back(lm_core_coords[i]);
            active_meta.push_back(lm_w.lm_cores[i]);
            active_noc1.push_back(i & 1u);
        }
        Program p1 = CreateProgram(*dev);
        CoreRangeSet crs = q4_crs_from_vec(active_coords);
        bool cache_a = (kt <= 64u);
        uint32_t cb0_tiles = cache_a ? kt : (2u * block_k);
        uint32_t partial_bytes = top1_only ? BH_LM_TOP1_PAGE_BYTES : static_cast<uint32_t>(sizeof(BhTop16Entry) * 32u * 16u);
        q4_add_cb(p1, crs, tt::CBIndex::c_0, cb0_tiles * Q4_TILE_BF16, Q4_TILE_BF16, tt::DataFormat::Float16_b);
        q4_add_cb(p1, crs, tt::CBIndex::c_1, 2u * block_k * sub_w * lm_w.tile_bytes, lm_w.tile_bytes, b_df);
        q4_add_cb(p1, crs, tt::CBIndex::c_16, 2u * sub_w * Q4_TILE_BF16, Q4_TILE_BF16, tt::DataFormat::Float16_b);
        q4_add_cb(p1, crs, tt::CBIndex::c_17, partial_bytes, partial_bytes, tt::DataFormat::UInt32);
        std::vector<uint32_t> rct = {0u, 0u, 0u};
        TensorAccessorArgs(*a).append_to(rct);
        std::vector<uint32_t> wct = {top1_only ? 4u : 1u};
        TensorAccessorArgs(*pbuf).append_to(wct);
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
            ComputeConfig{.math_fidelity = lm_w.is_bfp8 ? MathFidelity::HiFi2 : MathFidelity::LoFi, .compile_args = {0u}});
        for (size_t i = 0u; i < active_coords.size(); ++i) {
            const auto& m = active_meta[i];
            SetRuntimeArgs(p1, active_noc1[i] ? rd1 : rd0, active_coords[i], {
                static_cast<uint32_t>(a->address()),
                static_cast<uint32_t>(lm_w.buf->address()),
                m.bank_id, m.b_bank_off, kt, m.n_tiles, sub_w, block_k, 0u, m.start_n, 0u, lm_w.nt
            });
            SetRuntimeArgs(p1, active_noc1[i] ? wr1 : wr0, active_coords[i], {
                0u, m.start_n, m.n_tiles, sub_w,
                static_cast<uint32_t>(i),
                m_rows,
                eff_vocab,
                static_cast<uint32_t>(pbuf->address())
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
        uint32_t in_pages = top1_only ? BH_LMHEAD_CORES : 8u;
        q4_add_cb(p2, cr0, tt::CBIndex::c_0, in_pages * partial_bytes, partial_bytes, tt::DataFormat::UInt32);
        q4_add_cb(p2, cr0, tt::CBIndex::c_1, partial_bytes, partial_bytes, tt::DataFormat::UInt32);
        q4_add_cb(p2, cr0, tt::CBIndex::c_16, out_bytes, out_bytes, tt::DataFormat::UInt32);
        std::vector<uint32_t> mct = {top1_only ? 1u : 0u};
        TensorAccessorArgs(*pbuf).append_to(mct);
        TensorAccessorArgs(*lm_out_buf).append_to(mct);
        auto mk = CreateKernel(p2, q4_kpath("bh_qwen4/mm/merge_top16.cpp"), cr0,
            DataMovementConfig{.processor = DataMovementProcessor::RISCV_1, .noc = NOC::RISCV_1_default, .compile_args = mct});
        SetRuntimeArgs(p2, mk, c0, {
            static_cast<uint32_t>(pbuf->address()),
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
        uint32_t mt,
        const std::shared_ptr<distributed::MeshBuffer>& c1 = nullptr,
        const std::shared_ptr<distributed::MeshBuffer>& c2 = nullptr,
        uint32_t cut1 = 0xFFFFFFFFu,
        uint32_t cut2 = 0xFFFFFFFFu
    ) {
        uint32_t kt = w.kt;
        uint32_t sub_w = w.sub_w;
        uint32_t n_active = 0u;
        uint32_t max_blks = 0u;
        uint32_t max_b_nt = 0u;
        std::vector<uint32_t> active_banks;
        for (uint32_t b = 0u; b < BH_N_BANKS; ++b) {
            if (w.b_nt[b] == 0u) continue;
            active_banks.push_back(b);
            max_blks = std::max(max_blks, w.b_blks[b]);
            max_b_nt = std::max(max_b_nt, w.b_nt[b]);
        }
        n_active = static_cast<uint32_t>(active_banks.size());
        bool transpose_grid = (grid_size.x > grid_size.y && n_active <= grid_size.y && mt >= grid_size.x);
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
        uint32_t block_k = (kt >= 16u && !w.is_bfp8 && mh * sub_w <= 8u) ? 16u : ((kt >= 8u && mh * sub_w <= 8u) ? 8u : std::min<uint32_t>(kt, 4u));
        if (!cache_a && 2u * mh * block_k > 144u) {
            if (block_k > 8u) block_k = 8u;
            if (2u * mh * block_k > 144u) mh = std::max<uint32_t>(1u, 72u / block_k);
        }
        uint32_t max_m_iters = (max_m_row + mh - 1u) / mh;
        bool is_split3 = (c1 != nullptr);
        uint32_t c1_addr = is_split3 ? static_cast<uint32_t>(c1->address()) : 0u;
        uint32_t c2_addr = c2 ? static_cast<uint32_t>(c2->address()) : c1_addr;

        Program prog = CreateProgram(*dev);
        std::vector<CoreCoord> as_n1, ar_n1, as_n0, ar_n0;
        std::vector<CoreCoord> bs_n0, br_n0, br_n1;
        std::vector<CoreCoord> all_vec;
        auto mk_lc = [&](uint32_t x, uint32_t r) -> CoreCoord {
            return transpose_grid ? CoreCoord{r, x} : CoreCoord{x, r};
        };
        for (uint32_t r = 0u; r < n_active_rows; ++r) {
            bool odd_r = false;
            for (uint32_t x = 0u; x < n_active; ++x) {
                CoreCoord lc = mk_lc(x, r);
                all_vec.push_back(lc);
                if (odd_r) {
                    if (x == 0u) as_n0.push_back(lc); else ar_n0.push_back(lc);
                    br_n1.push_back(lc);
                } else {
                    if (x == 0u) as_n1.push_back(lc); else ar_n1.push_back(lc);
                    if (r == 0u) bs_n0.push_back(lc); else br_n0.push_back(lc);
                }
            }
        }
        bool use_b_mcast = (n_active_rows > 1u);
        CoreRangeSet all_crs = q4_crs_from_vec(all_vec);

        tt::DataFormat b_df = w.is_bfp8 ? tt::DataFormat::Bfp8_b : tt::DataFormat::Bfp4_b;
        uint32_t cb0_tiles = cache_a ? (mh * kt) : (2u * mh * block_k);
        uint32_t cb0_bytes = cb0_tiles * Q4_TILE_BF16;
        uint32_t cb16_bytes = 2u * mh * sub_w * Q4_TILE_BF16;
        uint32_t b_cached_bytes = max_b_nt * kt * w.tile_bytes;
        bool cache_b = (max_m_iters > 1u && max_b_nt > 0u && b_cached_bytes <= 600u * 1024u && (cb0_bytes + b_cached_bytes + cb16_bytes) <= 660u * 1024u);
        if (!cache_b && !cache_a && max_m_iters > 1u && max_b_nt > 0u && b_cached_bytes <= 600u * 1024u && block_k > 4u) {
            uint32_t shrunk_cb0 = 2u * mh * 4u * Q4_TILE_BF16;
            if (shrunk_cb0 + b_cached_bytes + cb16_bytes <= 660u * 1024u) {
                block_k = 4u;
                cb0_tiles = 2u * mh * block_k;
                cb0_bytes = shrunk_cb0;
                cache_b = true;
            }
        }
        uint32_t cb1_bytes = cache_b ? b_cached_bytes : (2u * block_k * sub_w * w.tile_bytes);
        q4_add_cb(prog, all_crs, tt::CBIndex::c_0, cb0_bytes, Q4_TILE_BF16, tt::DataFormat::Float16_b);
        q4_add_cb(prog, all_crs, tt::CBIndex::c_1, cb1_bytes, w.tile_bytes, b_df);
        q4_add_cb(prog, all_crs, tt::CBIndex::c_16, cb16_bytes, Q4_TILE_BF16, tt::DataFormat::Float16_b);

        uint32_t sender_sem = CreateSemaphore(prog, all_crs, 0u);
        uint32_t recv_sem = CreateSemaphore(prog, all_crs, 0u);
        uint32_t valid_sem = CreateSemaphore(prog, all_crs, 1u);
        uint32_t b_sender_sem = CreateSemaphore(prog, all_crs, 0u);
        uint32_t b_recv_sem = CreateSemaphore(prog, all_crs, 0u);

        uint32_t cache_a_u = cache_a ? (is_split3 ? 2u : 1u) : 0u;
        uint32_t skip_c_u = cache_a ? 1u : (is_split3 ? 3u : 0u);
        uint32_t b_cache_flag = cache_b ? 4u : 0u;
        std::vector<uint32_t> act_s = {1u, cache_a_u};
        TensorAccessorArgs(*a).append_to(act_s);
        TensorAccessorArgs(*c).append_to(act_s);
        std::vector<uint32_t> act_r = {0u, cache_a_u};
        TensorAccessorArgs(*a).append_to(act_r);
        TensorAccessorArgs(*c).append_to(act_r);

        auto rd_as1 = CreateKernel(prog, q4_kpath("bh_qwen4/mm/reader_a_mcast_pf.cpp"), q4_crs_from_vec(as_n1),
            DataMovementConfig{.processor = DataMovementProcessor::RISCV_1, .noc = NOC::NOC_1, .compile_args = act_s});
        KernelHandle rd_ar1 = 0, rd_as0 = 0, rd_ar0 = 0;
        if (!ar_n1.empty()) {
            rd_ar1 = CreateKernel(prog, q4_kpath("bh_qwen4/mm/reader_a_mcast_pf.cpp"), q4_crs_from_vec(ar_n1),
                DataMovementConfig{.processor = DataMovementProcessor::RISCV_1, .noc = NOC::NOC_1, .compile_args = act_r});
        }
        if (!as_n0.empty()) {
            rd_as0 = CreateKernel(prog, q4_kpath("bh_qwen4/mm/reader_a_mcast_pf.cpp"), q4_crs_from_vec(as_n0),
                DataMovementConfig{.processor = DataMovementProcessor::RISCV_0, .noc = NOC::NOC_0, .compile_args = act_s});
        }
        if (!ar_n0.empty()) {
            rd_ar0 = CreateKernel(prog, q4_kpath("bh_qwen4/mm/reader_a_mcast_pf.cpp"), q4_crs_from_vec(ar_n0),
                DataMovementConfig{.processor = DataMovementProcessor::RISCV_0, .noc = NOC::NOC_0, .compile_args = act_r});
        }
        KernelHandle rd_bw_s = 0, rd_bw_r0 = 0, rd_bw_r1 = 0;
        if (use_b_mcast) {
            std::vector<uint32_t> bct_s = {1u | b_cache_flag, skip_c_u};
            TensorAccessorArgs(*c).append_to(bct_s);
            std::vector<uint32_t> bct_r = {2u | b_cache_flag, skip_c_u};
            TensorAccessorArgs(*c).append_to(bct_r);
            rd_bw_s = CreateKernel(prog, q4_kpath("bh_qwen4/mm/reader_b_writer_c_pf.cpp"), q4_crs_from_vec(bs_n0),
                DataMovementConfig{.processor = DataMovementProcessor::RISCV_0, .noc = NOC::NOC_0, .compile_args = bct_s});
            if (!br_n0.empty()) {
                rd_bw_r0 = CreateKernel(prog, q4_kpath("bh_qwen4/mm/reader_b_writer_c_pf.cpp"), q4_crs_from_vec(br_n0),
                    DataMovementConfig{.processor = DataMovementProcessor::RISCV_0, .noc = NOC::NOC_0, .compile_args = bct_r});
            }
            if (!br_n1.empty()) {
                rd_bw_r1 = CreateKernel(prog, q4_kpath("bh_qwen4/mm/reader_b_writer_c_pf.cpp"), q4_crs_from_vec(br_n1),
                    DataMovementConfig{.processor = DataMovementProcessor::RISCV_1, .noc = NOC::NOC_1, .compile_args = bct_r});
            }
        } else {
            std::vector<uint32_t> bct = {0u | b_cache_flag, skip_c_u};
            TensorAccessorArgs(*c).append_to(bct);
            rd_bw_s = CreateKernel(prog, q4_kpath("bh_qwen4/mm/reader_b_writer_c_pf.cpp"), all_crs,
                DataMovementConfig{.processor = DataMovementProcessor::RISCV_0, .noc = NOC::NOC_0, .compile_args = bct});
        }
        auto cp = CreateKernel(prog, q4_kpath("bh_qwen4/mm/compute_pf_blk.cpp"), all_crs,
            ComputeConfig{.math_fidelity = w.is_bfp8 ? MathFidelity::HiFi2 : MathFidelity::LoFi, .compile_args = {(cache_a ? 1u : 0u) | (cache_b ? 2u : 0u), 0u}});

        for (uint32_t r = 0u; r < n_active_rows; ++r) {
            bool odd_r = false;
            uint32_t m0 = r * base_m + std::min(r, rem_m);
            uint32_t m_cnt = base_m + ((r < rem_m) ? 1u : 0u);
            CoreCoord s_phys = dev->worker_core_from_logical_core(mk_lc(0u, r));
            uint32_t mx0 = 0u, my0 = 0u, mx1 = 0u, my1 = 0u;
            uint32_t n_dests = (n_active > 1u) ? (n_active - 1u) : 0u;
            if (n_dests > 0u) {
                CoreCoord p0 = dev->worker_core_from_logical_core(mk_lc(1u, r));
                CoreCoord p1 = dev->worker_core_from_logical_core(mk_lc(n_active - 1u, r));
                mx0 = static_cast<uint32_t>(odd_r ? std::min(p0.x, p1.x) : std::max(p0.x, p1.x));
                mx1 = static_cast<uint32_t>(odd_r ? std::max(p0.x, p1.x) : std::min(p0.x, p1.x));
                my0 = static_cast<uint32_t>(odd_r ? std::min(p0.y, p1.y) : std::max(p0.y, p1.y));
                my1 = static_cast<uint32_t>(odd_r ? std::max(p0.y, p1.y) : std::min(p0.y, p1.y));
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
                    w.b_start_n[b], w.b_nt[b], sub_w, w.nt,
                    c1_addr, c2_addr, cut1, cut2
                };
                KernelHandle akh = odd_r ? ((x == 0u) ? rd_as0 : rd_ar0) : ((x == 0u) ? rd_as1 : rd_ar1);
                SetRuntimeArgs(prog, akh, lc, a_rt);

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
                    b_sender_sem, b_recv_sem, valid_sem, max_m_iters,
                    c1_addr, c2_addr, cut1, cut2
                };
                KernelHandle bkh = (use_b_mcast && r > 0u) ? (odd_r ? rd_bw_r1 : rd_bw_r0) : rd_bw_s;
                SetRuntimeArgs(prog, bkh, lc, b_rt);
                SetRuntimeArgs(prog, cp, lc, {m_cnt, w.b_nt[b], max_blks, kt, mh, sub_w, block_k});
            }
        }
        distributed::MeshWorkload wl;
        wl.add_program(dev_range, std::move(prog));
        return wl;
    }

    distributed::MeshWorkload wl_pf_blk_hc_act(
        const std::shared_ptr<distributed::MeshBuffer>& a,
        const DenseWeight& w,
        const std::shared_ptr<distributed::MeshBuffer>& act_out,
        const std::shared_ptr<distributed::MeshBuffer>& ig_out,
        uint32_t mt
    ) {
        uint32_t kt = w.kt;
        uint32_t sub_w = 1u;
        struct ColSpec { uint32_t bank; uint32_t boff; uint32_t sn; };
        std::vector<ColSpec> cols;
        for (uint32_t b = 0u; b < BH_N_BANKS; ++b) {
            if (w.b_nt[b] == 0u) continue;
            if (w.b_nt[b] == 2u && w.sub_w == 1u) {
                cols.push_back(ColSpec{b, 0u, w.b_start_n[b]});
                cols.push_back(ColSpec{b, kt * w.tile_bytes, w.b_start_n[b] + 1u});
            } else {
                cols.push_back(ColSpec{b, 0u, w.b_start_n[b]});
            }
        }
        uint32_t n_active = static_cast<uint32_t>(cols.size());
        bool transpose_grid = false;
        uint32_t max_rows_dim = transpose_grid ? grid_size.x : grid_size.y;
        uint32_t n_active_rows = std::min<uint32_t>(max_rows_dim, mt);
        if (n_active_rows == 0u) n_active_rows = 1u;
        uint32_t base_m = mt / n_active_rows;
        uint32_t rem_m = mt % n_active_rows;
        uint32_t max_m_row = base_m + ((rem_m > 0u) ? 1u : 0u);
        uint32_t mh = std::min<uint32_t>(4u, max_m_row);
        if (mh == 0u) mh = 1u;
        uint32_t block_k = std::min<uint32_t>(kt, 16u);
        uint32_t max_m_iters = (max_m_row + mh - 1u) / mh;
        bool cache_b = (max_m_iters > 1u && kt * w.tile_bytes <= 384u * 1024u);
        bool use_par_a4 = false;

        Program prog = CreateProgram(*dev);
        std::vector<CoreCoord> as_n1, ar_n1, as_n0, ar_n0, bs_n0, br_n0, br_n1, all_vec;
        auto mk_lc = [&](uint32_t x, uint32_t r) -> CoreCoord {
            return transpose_grid ? CoreCoord{r, x} : CoreCoord{x, r};
        };
        for (uint32_t r = 0u; r < n_active_rows; ++r) {
            bool odd_r = false;
            for (uint32_t x = 0u; x < n_active; ++x) {
                CoreCoord lc = mk_lc(x, r);
                all_vec.push_back(lc);
                if (odd_r) {
                    if (x == 0u) as_n0.push_back(lc); else ar_n0.push_back(lc);
                    br_n1.push_back(lc);
                } else {
                    if (x == 0u) as_n1.push_back(lc); else ar_n1.push_back(lc);
                    if (r == 0u) bs_n0.push_back(lc); else br_n0.push_back(lc);
                }
            }
        }
        bool use_b_mcast = (n_active_rows > 1u);
        CoreRangeSet all_crs = q4_crs_from_vec(all_vec);
        tt::DataFormat b_df = w.is_bfp8 ? tt::DataFormat::Bfp8_b : tt::DataFormat::Bfp4_b;
        uint32_t cb1_bytes = cache_b ? (kt * w.tile_bytes) : (2u * block_k * w.tile_bytes);
        q4_add_cb(prog, all_crs, tt::CBIndex::c_0, 2u * mh * block_k * Q4_TILE_BF16, Q4_TILE_BF16, tt::DataFormat::Float16_b);
        q4_add_cb(prog, all_crs, tt::CBIndex::c_1, cb1_bytes, w.tile_bytes, b_df);
        q4_add_cb(prog, all_crs, tt::CBIndex::c_16, 2u * mh * Q4_TILE_BF16, Q4_TILE_BF16, tt::DataFormat::Float16_b);

        uint32_t sender_sem = CreateSemaphore(prog, all_crs, 0u);
        uint32_t recv_sem = CreateSemaphore(prog, all_crs, 0u);
        uint32_t valid_sem = CreateSemaphore(prog, all_crs, 1u);
        uint32_t b_sender_sem = CreateSemaphore(prog, all_crs, 0u);
        uint32_t b_recv_sem = CreateSemaphore(prog, all_crs, 0u);
        uint32_t rsem[4] = {0u, 0u, 0u, 0u};
        if (use_par_a4) {
            for (uint32_t c = 0u; c < 4u; ++c) {
                rsem[c] = CreateSemaphore(prog, all_crs, 0u);
            }
        }

        uint32_t b_cache_flag = cache_b ? 4u : 0u;
        KernelHandle rd_as1 = 0, rd_ar1 = 0, rd_as0 = 0, rd_ar0 = 0;
        if (use_par_a4) {
            std::vector<uint32_t> act_p4 = {0u, 3u};
            TensorAccessorArgs(*a).append_to(act_p4);
            TensorAccessorArgs(*act_out).append_to(act_p4);
            rd_as1 = CreateKernel(prog, q4_kpath("bh_qwen4/mm/reader_a_mcast_pf.cpp"), all_crs,
                DataMovementConfig{.processor = DataMovementProcessor::RISCV_1, .noc = NOC::NOC_1, .compile_args = act_p4});
        } else {
            std::vector<uint32_t> act_s = {1u, 0u};
            TensorAccessorArgs(*a).append_to(act_s);
            TensorAccessorArgs(*act_out).append_to(act_s);
            std::vector<uint32_t> act_r = {0u, 0u};
            TensorAccessorArgs(*a).append_to(act_r);
            TensorAccessorArgs(*act_out).append_to(act_r);
            rd_as1 = CreateKernel(prog, q4_kpath("bh_qwen4/mm/reader_a_mcast_pf.cpp"), q4_crs_from_vec(as_n1),
                DataMovementConfig{.processor = DataMovementProcessor::RISCV_1, .noc = NOC::NOC_1, .compile_args = act_s});
            if (!ar_n1.empty()) {
                rd_ar1 = CreateKernel(prog, q4_kpath("bh_qwen4/mm/reader_a_mcast_pf.cpp"), q4_crs_from_vec(ar_n1),
                    DataMovementConfig{.processor = DataMovementProcessor::RISCV_1, .noc = NOC::NOC_1, .compile_args = act_r});
            }
            if (!as_n0.empty()) {
                rd_as0 = CreateKernel(prog, q4_kpath("bh_qwen4/mm/reader_a_mcast_pf.cpp"), q4_crs_from_vec(as_n0),
                    DataMovementConfig{.processor = DataMovementProcessor::RISCV_0, .noc = NOC::NOC_0, .compile_args = act_s});
            }
            if (!ar_n0.empty()) {
                rd_ar0 = CreateKernel(prog, q4_kpath("bh_qwen4/mm/reader_a_mcast_pf.cpp"), q4_crs_from_vec(ar_n0),
                    DataMovementConfig{.processor = DataMovementProcessor::RISCV_0, .noc = NOC::NOC_0, .compile_args = act_r});
            }
        }
        KernelHandle rd_bw_s = 0, rd_bw_r0 = 0, rd_bw_r1 = 0;
        if (use_b_mcast) {
            std::vector<uint32_t> bct_s = {1u | b_cache_flag, 2u};
            TensorAccessorArgs(*act_out).append_to(bct_s);
            std::vector<uint32_t> bct_r = {2u | b_cache_flag, 2u};
            TensorAccessorArgs(*act_out).append_to(bct_r);
            rd_bw_s = CreateKernel(prog, q4_kpath("bh_qwen4/mm/reader_b_writer_c_pf.cpp"), q4_crs_from_vec(bs_n0),
                DataMovementConfig{.processor = DataMovementProcessor::RISCV_0, .noc = NOC::NOC_0, .compile_args = bct_s});
            if (!br_n0.empty()) {
                rd_bw_r0 = CreateKernel(prog, q4_kpath("bh_qwen4/mm/reader_b_writer_c_pf.cpp"), q4_crs_from_vec(br_n0),
                    DataMovementConfig{.processor = DataMovementProcessor::RISCV_0, .noc = NOC::NOC_0, .compile_args = bct_r});
            }
            if (!br_n1.empty()) {
                rd_bw_r1 = CreateKernel(prog, q4_kpath("bh_qwen4/mm/reader_b_writer_c_pf.cpp"), q4_crs_from_vec(br_n1),
                    DataMovementConfig{.processor = DataMovementProcessor::RISCV_1, .noc = NOC::NOC_1, .compile_args = bct_r});
            }
        } else {
            std::vector<uint32_t> bct = {0u | b_cache_flag, 2u};
            TensorAccessorArgs(*act_out).append_to(bct);
            rd_bw_s = CreateKernel(prog, q4_kpath("bh_qwen4/mm/reader_b_writer_c_pf.cpp"), all_crs,
                DataMovementConfig{.processor = DataMovementProcessor::RISCV_0, .noc = NOC::NOC_0, .compile_args = bct});
        }
        auto cp = CreateKernel(prog, q4_kpath("bh_qwen4/mm/compute_pf_blk.cpp"), all_crs,
            ComputeConfig{.math_fidelity = (mt > 4u) ? MathFidelity::LoFi : (w.is_bfp8 ? MathFidelity::HiFi2 : MathFidelity::LoFi), .compile_args = {cache_b ? 2u : 0u, 1u}});

        for (uint32_t r = 0u; r < n_active_rows; ++r) {
            bool odd_r = false;
            uint32_t m0 = r * base_m + std::min(r, rem_m);
            uint32_t m_cnt = base_m + ((r < rem_m) ? 1u : 0u);
            CoreCoord s_phys = dev->worker_core_from_logical_core(mk_lc(0u, r));
            uint32_t mx0 = 0u, my0 = 0u, mx1 = 0u, my1 = 0u;
            uint32_t n_dests = (n_active > 1u) ? (n_active - 1u) : 0u;
            if (!use_par_a4 && n_dests > 0u) {
                CoreCoord p0 = dev->worker_core_from_logical_core(mk_lc(1u, r));
                CoreCoord p1 = dev->worker_core_from_logical_core(mk_lc(n_active - 1u, r));
                mx0 = static_cast<uint32_t>(odd_r ? std::min(p0.x, p1.x) : std::max(p0.x, p1.x));
                mx1 = static_cast<uint32_t>(odd_r ? std::max(p0.x, p1.x) : std::min(p0.x, p1.x));
                my0 = static_cast<uint32_t>(odd_r ? std::min(p0.y, p1.y) : std::max(p0.y, p1.y));
                my1 = static_cast<uint32_t>(odd_r ? std::max(p0.y, p1.y) : std::min(p0.y, p1.y));
            }
            CoreCoord rp_phys[4];
            if (use_par_a4) {
                for (uint32_t c = 0u; c < 4u; ++c) {
                    rp_phys[c] = dev->worker_core_from_logical_core(mk_lc(c, r));
                }
            }
            for (uint32_t x = 0u; x < n_active; ++x) {
                CoreCoord lc = mk_lc(x, r);
                const auto& cs = cols[x];
                uint32_t out_addr = (cs.sn < 8u) ? static_cast<uint32_t>(act_out->address()) : static_cast<uint32_t>(ig_out->address());
                if (use_par_a4) {
                    uint32_t lx0 = 0u, ly0 = 0u, lx1 = 0u, ly1 = 0u, n_left = x;
                    if (n_left > 0u) {
                        CoreCoord lp0 = dev->worker_core_from_logical_core(mk_lc(0u, r));
                        CoreCoord lp1 = dev->worker_core_from_logical_core(mk_lc(x - 1u, r));
                        lx0 = static_cast<uint32_t>(std::max(lp0.x, lp1.x));
                        ly0 = static_cast<uint32_t>(std::max(lp0.y, lp1.y));
                        lx1 = static_cast<uint32_t>(std::min(lp0.x, lp1.x));
                        ly1 = static_cast<uint32_t>(std::min(lp0.y, lp1.y));
                    }
                    uint32_t rx0 = 0u, ry0 = 0u, rx1 = 0u, ry1 = 0u, n_right = n_active - 1u - x;
                    if (n_right > 0u) {
                        CoreCoord rp0 = dev->worker_core_from_logical_core(mk_lc(x + 1u, r));
                        CoreCoord rp1 = dev->worker_core_from_logical_core(mk_lc(n_active - 1u, r));
                        rx0 = static_cast<uint32_t>(std::max(rp0.x, rp1.x));
                        ry0 = static_cast<uint32_t>(std::max(rp0.y, rp1.y));
                        rx1 = static_cast<uint32_t>(std::min(rp0.x, rp1.x));
                        ry1 = static_cast<uint32_t>(std::min(rp0.y, rp1.y));
                    }
                    std::vector<uint32_t> a_rt = {
                        static_cast<uint32_t>(a->address()),
                        m0, m_cnt, 1u, kt, mh, block_k,
                        rx0, ry0, rx1, ry1, n_right,
                        static_cast<uint32_t>(s_phys.x),
                        static_cast<uint32_t>(s_phys.y),
                        sender_sem, recv_sem, kt, valid_sem,
                        x, n_active,
                        rsem[0], rsem[1], rsem[2], rsem[3],
                        static_cast<uint32_t>(rp_phys[0].x), static_cast<uint32_t>(rp_phys[0].y),
                        static_cast<uint32_t>(rp_phys[1].x), static_cast<uint32_t>(rp_phys[1].y),
                        static_cast<uint32_t>(rp_phys[2].x), static_cast<uint32_t>(rp_phys[2].y),
                        static_cast<uint32_t>(rp_phys[3].x), static_cast<uint32_t>(rp_phys[3].y),
                        lx0, ly0, lx1, ly1, n_left
                    };
                    SetRuntimeArgs(prog, rd_as1, lc, a_rt);
                } else {
                    std::vector<uint32_t> a_rt = {
                        static_cast<uint32_t>(a->address()),
                        m0, m_cnt, 1u, kt, mh, block_k,
                        mx0, my0, mx1, my1, n_dests,
                        static_cast<uint32_t>(s_phys.x),
                        static_cast<uint32_t>(s_phys.y),
                        sender_sem, recv_sem, kt, valid_sem,
                        out_addr, cs.sn, 1u, sub_w, 8u
                    };
                    KernelHandle akh = odd_r ? ((x == 0u) ? rd_as0 : rd_ar0) : ((x == 0u) ? rd_as1 : rd_ar1);
                    SetRuntimeArgs(prog, akh, lc, a_rt);
                }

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
                    out_addr,
                    cs.bank, cs.boff, m0, m_cnt, cs.sn, 1u, 1u, kt, mh, sub_w, block_k, 8u,
                    bmx0, bmy0, bmx1, bmy1, b_ndests,
                    static_cast<uint32_t>(bs_phys.x),
                    static_cast<uint32_t>(bs_phys.y),
                    b_sender_sem, b_recv_sem, valid_sem, max_m_iters
                };
                KernelHandle bkh = (use_b_mcast && r > 0u) ? (odd_r ? rd_bw_r1 : rd_bw_r0) : rd_bw_s;
                SetRuntimeArgs(prog, bkh, lc, b_rt);
                SetRuntimeArgs(prog, cp, lc, {m_cnt, 1u, 1u, kt, mh, sub_w, block_k, cs.sn});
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
        uint32_t mt,
        uint32_t c_tile_off = 0u
    ) {
        if (mt <= 1u || w.rm_tiled) return wl_mm_bank(a, w, c, nullptr, 0u, 0u, 0u, c_tile_off);
        return wl_pf_blk(a, w, c, mt);
    }

    distributed::MeshWorkload wl_router_bucket(
        const std::shared_ptr<distributed::MeshBuffer>& rl_buf,
        uint32_t has_shared,
        uint32_t m_override,
        uint32_t router_nt
    ) {
        Program prog = CreateProgram(*dev);
        uint32_t n_workers = std::min<uint32_t>(8u, grid_size.x);
        if (n_workers < 1u) n_workers = 1u;
        std::vector<CoreCoord> cores;
        cores.reserve(n_workers);
        for (uint32_t w = 0u; w < n_workers; ++w) {
            cores.push_back(CoreCoord{w, 0u});
        }
        CoreRangeSet crs = q4_crs_from_vec(cores);
        q4_add_cb(prog, crs, tt::CBIndex::c_0, 64u, 64u, tt::DataFormat::UInt32);
        q4_add_cb(prog, crs, tt::CBIndex::c_1, 8u * Q4_TILE_BF16, Q4_TILE_BF16, tt::DataFormat::Float16_b);
        q4_add_cb(prog, crs, tt::CBIndex::c_2, 2048u, 2048u, tt::DataFormat::UInt32);
        q4_add_cb(prog, crs, tt::CBIndex::c_3, 1024u, 1024u, tt::DataFormat::UInt32);
        q4_add_cb(prog, crs, tt::CBIndex::c_16, sizeof(BhRouteMeta), sizeof(BhRouteMeta), tt::DataFormat::UInt32);
        uint32_t sem_in = CreateSemaphore(prog, crs, 0u);
        uint32_t sem_out = CreateSemaphore(prog, crs, 0u);
        uint32_t sem_valid = CreateSemaphore(prog, crs, 1u);
        std::vector<uint32_t> ct = {0u};
        TensorAccessorArgs(*ctrl_buf).append_to(ct);
        TensorAccessorArgs(*rl_buf).append_to(ct);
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
                static_cast<uint32_t>(rl_buf->address()),
                static_cast<uint32_t>(route_meta_buf->address()),
                has_shared, m_override, router_nt,
                w, n_workers,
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

    distributed::MeshWorkload wl_router_fused_dec(
        const std::shared_ptr<distributed::MeshBuffer>& a,
        const DenseWeight& w,
        const std::shared_ptr<distributed::MeshBuffer>& rl_buf,
        uint32_t has_shared,
        uint32_t m_override
    ) {
        uint32_t kt = w.kt;
        uint32_t sub_w = w.sub_w;
        uint32_t block_k = std::min<uint32_t>(kt, w.is_bfp8 ? 8u : 16u);
        tt::DataFormat b_df = w.is_bfp8 ? tt::DataFormat::Bfp8_b : tt::DataFormat::Bfp4_b;
        bool a_is_l1 = (a->device_local_config().buffer_type == BufferType::L1);
        bool split_b0 = (w.b_nt[0] == 2u && grid_size.x >= 2u);
        bool use_a_mcast = (!a_is_l1 && !split_b0 && kt <= 128u && grid_size.y >= BH_N_BANKS);
        std::vector<CoreCoord> cores;
        cores.reserve(BH_N_BANKS + (split_b0 ? 1u : 0u));
        for (uint32_t b = 0u; b < BH_N_BANKS; ++b) {
            cores.push_back(CoreCoord{0u, b});
        }
        if (split_b0) {
            cores.push_back(CoreCoord{1u, 0u});
        }
        CoreRangeSet all_cores = q4_crs_from_vec(cores);
        Program prog = CreateProgram(*dev);
        uint32_t cb0_tiles = (kt <= 128u) ? kt : (2u * block_k);
        uint32_t cb1_bufs = (kt <= 64u) ? 3u : 2u;
        q4_add_cb(prog, all_cores, tt::CBIndex::c_0, cb0_tiles * Q4_TILE_BF16, Q4_TILE_BF16, tt::DataFormat::Float16_b);
        q4_add_cb(prog, all_cores, tt::CBIndex::c_1, cb1_bufs * block_k * sub_w * w.tile_bytes, w.tile_bytes, b_df);
        q4_add_cb(prog, all_cores, tt::CBIndex::c_2, 64u, 64u, tt::DataFormat::UInt32);
        q4_add_cb(prog, all_cores, tt::CBIndex::c_3, 8u * Q4_TILE_BF16, Q4_TILE_BF16, tt::DataFormat::Float16_b);
        q4_add_cb(prog, all_cores, tt::CBIndex::c_4, 2048u, 2048u, tt::DataFormat::UInt32);
        q4_add_cb(prog, all_cores, tt::CBIndex::c_5, 1024u, 1024u, tt::DataFormat::UInt32);
        q4_add_cb(prog, all_cores, tt::CBIndex::c_6, sizeof(BhRouteMeta), sizeof(BhRouteMeta), tt::DataFormat::UInt32);
        q4_add_cb(prog, all_cores, tt::CBIndex::c_16, 2u * sub_w * Q4_TILE_BF16, Q4_TILE_BF16, tt::DataFormat::Float16_b);

        uint32_t a_sender_sem = 0u, a_recv_sem = 0u, a_valid_sem = 0u;
        if (use_a_mcast) {
            a_sender_sem = CreateSemaphore(prog, all_cores, 0u);
            a_recv_sem = CreateSemaphore(prog, all_cores, 0u);
            a_valid_sem = CreateSemaphore(prog, all_cores, 1u);
        }
        uint32_t sem_in = CreateSemaphore(prog, all_cores, 0u);
        uint32_t sem_out = CreateSemaphore(prog, all_cores, 0u);
        uint32_t sem_valid = CreateSemaphore(prog, all_cores, 1u);

        KernelHandle rd_s = 0, rd_r = 0;
        if (use_a_mcast) {
            std::vector<uint32_t> rct_s = {0u, 0u, 1u};
            TensorAccessorArgs(*a).append_to(rct_s);
            std::vector<uint32_t> rct_r = {0u, 0u, 2u};
            TensorAccessorArgs(*a).append_to(rct_r);
            rd_s = CreateKernel(prog, q4_kpath("bh_qwen4/mm/reader_mm_bank.cpp"), CoreRangeSet(CoreCoord{0u, 0u}),
                DataMovementConfig{.processor = DataMovementProcessor::RISCV_0, .noc = NOC::NOC_0, .compile_args = rct_s});
            rd_r = CreateKernel(prog, q4_kpath("bh_qwen4/mm/reader_mm_bank.cpp"), CoreRangeSet(CoreRange({0u, 1u}, {0u, BH_N_BANKS - 1u})),
                DataMovementConfig{.processor = DataMovementProcessor::RISCV_0, .noc = NOC::NOC_0, .compile_args = rct_r});
        } else {
            std::vector<uint32_t> rct = {0u, 0u, 0u};
            TensorAccessorArgs(*a).append_to(rct);
            rd_s = CreateKernel(prog, q4_kpath("bh_qwen4/mm/reader_mm_bank.cpp"), all_cores,
                DataMovementConfig{.processor = DataMovementProcessor::RISCV_0, .noc = NOC::NOC_0, .compile_args = rct});
        }
        std::vector<uint32_t> wct = {4u};
        TensorAccessorArgs(*ctrl_buf).append_to(wct);
        TensorAccessorArgs(*rl_buf).append_to(wct);
        TensorAccessorArgs(*route_meta_buf).append_to(wct);
        auto wr = CreateKernel(prog, q4_kpath("bh_qwen4/mm/router_bucket.cpp"), all_cores,
            DataMovementConfig{.processor = DataMovementProcessor::RISCV_1, .noc = NOC::NOC_1, .compile_args = wct});
        auto cp = CreateKernel(prog, q4_kpath("bh_qwen4/mm/compute_mm_bank.cpp"), all_cores,
            ComputeConfig{.math_fidelity = w.is_bfp8 ? MathFidelity::HiFi2 : MathFidelity::LoFi, .compile_args = {0u}});

        CoreCoord c0_phys = dev->worker_core_from_logical_core({0u, 0u});
        CoreCoord p0 = dev->worker_core_from_logical_core({0u, 1u});
        CoreCoord p1 = dev->worker_core_from_logical_core({0u, BH_N_BANKS - 1u});
        uint32_t n0_x0 = static_cast<uint32_t>(std::min(p0.x, p1.x));
        uint32_t n0_y0 = static_cast<uint32_t>(std::min(p0.y, p1.y));
        uint32_t n0_x1 = static_cast<uint32_t>(std::max(p0.x, p1.x));
        uint32_t n0_y1 = static_cast<uint32_t>(std::max(p0.y, p1.y));
        uint32_t n1_x0 = static_cast<uint32_t>(std::max(p0.x, p1.x));
        uint32_t n1_y0 = static_cast<uint32_t>(std::max(p0.y, p1.y));
        uint32_t n1_x1 = static_cast<uint32_t>(std::min(p0.x, p1.x));
        uint32_t n1_y1 = static_cast<uint32_t>(std::min(p0.y, p1.y));
        uint32_t n_in_senders = (BH_N_BANKS - 1u) + (split_b0 ? 1u : 0u);

        for (uint32_t b = 0u; b < BH_N_BANKS; ++b) {
            uint32_t b_nt_cur = (split_b0 && b == 0u) ? 1u : w.b_nt[b];
            std::vector<uint32_t> r_rt = {
                static_cast<uint32_t>(a->address()),
                static_cast<uint32_t>(w.buf->address()),
                b, 0u, kt, b_nt_cur, sub_w, block_k, 0u, w.b_start_n[b], 0u, w.nt
            };
            if (use_a_mcast) {
                r_rt.insert(r_rt.end(), {
                    n0_x0, n0_y0, n0_x1, n0_y1, BH_N_BANKS - 1u,
                    static_cast<uint32_t>(c0_phys.x),
                    static_cast<uint32_t>(c0_phys.y),
                    a_sender_sem, a_recv_sem, a_valid_sem
                });
            }
            SetRuntimeArgs(prog, (use_a_mcast && b > 0u) ? rd_r : rd_s, cores[b], r_rt);
            SetRuntimeArgs(prog, wr, cores[b], {
                static_cast<uint32_t>(ctrl_buf->address()),
                static_cast<uint32_t>(rl_buf->address()),
                static_cast<uint32_t>(route_meta_buf->address()),
                has_shared, m_override, w.b_start_n[b], b_nt_cur,
                b, BH_N_BANKS,
                n1_x0, n1_y0, n1_x1, n1_y1,
                static_cast<uint32_t>(c0_phys.x),
                static_cast<uint32_t>(c0_phys.y),
                sem_in, sem_out, sem_valid, n_in_senders
            });
            SetRuntimeArgs(prog, cp, cores[b], {kt, b_nt_cur, sub_w, block_k});
        }
        if (split_b0) {
            CoreCoord ce{1u, 0u};
            uint32_t boff1 = kt * w.tile_bytes;
            SetRuntimeArgs(prog, rd_s, ce, {
                static_cast<uint32_t>(a->address()),
                static_cast<uint32_t>(w.buf->address()),
                0u, boff1, kt, 1u, sub_w, block_k, 0u, w.b_start_n[0] + 1u, 0u, w.nt
            });
            SetRuntimeArgs(prog, wr, ce, {
                static_cast<uint32_t>(ctrl_buf->address()),
                static_cast<uint32_t>(rl_buf->address()),
                static_cast<uint32_t>(route_meta_buf->address()),
                has_shared, m_override, w.b_start_n[0] + 1u, 1u,
                BH_N_BANKS, BH_N_BANKS,
                n1_x0, n1_y0, n1_x1, n1_y1,
                static_cast<uint32_t>(c0_phys.x),
                static_cast<uint32_t>(c0_phys.y),
                sem_in, sem_out, sem_valid, n_in_senders
            });
            SetRuntimeArgs(prog, cp, ce, {kt, 1u, sub_w, block_k});
        }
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
        uint32_t rw = (grid_size.x >= 8u) ? 8u : 1u;
        uint32_t rh = (rw == 8u && grid_size.y >= 8u) ? 8u : ((rw == 8u && grid_size.y >= 4u) ? 4u : 1u);
        uint32_t n_workers = rw * rh;
        std::vector<CoreCoord> cores;
        cores.reserve(n_workers);
        for (uint32_t y = 0u; y < rh; ++y) {
            for (uint32_t x = 0u; x < rw; ++x) {
                cores.push_back(CoreCoord{x, y});
            }
        }
        CoreRangeSet crs = q4_crs_from_vec(cores);
        q4_add_cb(prog, crs, tt::CBIndex::c_0, 64u, 64u, tt::DataFormat::UInt32);
        q4_add_cb(prog, crs, tt::CBIndex::c_1, mt * BH_ROUTER_TOP8_PAGE, BH_ROUTER_TOP8_PAGE, tt::DataFormat::UInt32);
        q4_add_cb(prog, crs, tt::CBIndex::c_2, 2048u, 2048u, tt::DataFormat::UInt32);
        q4_add_cb(prog, crs, tt::CBIndex::c_3, 2048u, 2048u, tt::DataFormat::UInt32);
        q4_add_cb(prog, crs, tt::CBIndex::c_4, 64u, 64u, tt::DataFormat::UInt32);
        q4_add_cb(prog, crs, tt::CBIndex::c_5, 64u, 64u, tt::DataFormat::UInt32);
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
        auto kh = CreateKernel(prog, q4_kpath("bh_qwen4/mm/router_bucket.cpp"), crs,
            DataMovementConfig{.processor = DataMovementProcessor::RISCV_1, .noc = NOC::NOC_1, .compile_args = {5u}});
        CoreCoord c0_phys = dev->worker_core_from_logical_core({0u, 0u});
        uint32_t ax0 = 0u, ay0 = 0u, ax1 = 0u, ay1 = 0u, n_dests_a = 0u;
        uint32_t bx0 = 0u, by0 = 0u, bx1 = 0u, by1 = 0u, n_dests_b = 0u;
        if (rw > 1u) {
            CoreCoord pa0 = dev->worker_core_from_logical_core({1u, 0u});
            CoreCoord pa1 = dev->worker_core_from_logical_core({rw - 1u, 0u});
            ax0 = static_cast<uint32_t>(std::min(pa0.x, pa1.x));
            ay0 = static_cast<uint32_t>(std::min(pa0.y, pa1.y));
            ax1 = static_cast<uint32_t>(std::max(pa0.x, pa1.x));
            ay1 = static_cast<uint32_t>(std::max(pa0.y, pa1.y));
            n_dests_a = rw - 1u;
        }
        if (rh > 1u) {
            CoreCoord pb0 = dev->worker_core_from_logical_core({0u, 1u});
            CoreCoord pb1 = dev->worker_core_from_logical_core({rw - 1u, rh - 1u});
            bx0 = static_cast<uint32_t>(std::min(pb0.x, pb1.x));
            by0 = static_cast<uint32_t>(std::min(pb0.y, pb1.y));
            bx1 = static_cast<uint32_t>(std::max(pb0.x, pb1.x));
            by1 = static_cast<uint32_t>(std::max(pb0.y, pb1.y));
            n_dests_b = rw * (rh - 1u);
        }
        for (uint32_t w = 0u; w < n_workers; ++w) {
            SetRuntimeArgs(prog, k, cores[w], {
                static_cast<uint32_t>(ctrl_buf->address()),
                static_cast<uint32_t>(router_top8_buf->address()),
                static_cast<uint32_t>(route_meta_buf->address()),
                has_shared, m_override, w, n_workers,
                ax0, ay0, ax1, ay1,
                static_cast<uint32_t>(c0_phys.x),
                static_cast<uint32_t>(c0_phys.y),
                sem_in, sem_out, sem_valid,
                n_dests_a, bx0, by0, bx1, by1, n_dests_b
            });
            SetRuntimeArgs(prog, kh, cores[w], {w, n_workers});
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
        q4_add_cb(prog, all_cores, tt::CBIndex::c_2, 8u * Q4_TILE_BF16, Q4_TILE_BF16, tt::DataFormat::Float16_b);
        q4_add_cb(prog, all_cores, tt::CBIndex::c_3, 64u, 64u, tt::DataFormat::UInt32);
        q4_add_cb(prog, all_cores, tt::CBIndex::c_4, 8u * Q4_TILE_BF16, Q4_TILE_BF16, tt::DataFormat::Float16_b);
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
            uint32_t start_k = use_128 ? ((idx < 128u) ? (idx >> 1) : 0u) : (use_96 ? ((idx < 96u) ? (idx / 3u) : 0u) : idx);
            uint32_t num_k = use_128 ? ((idx < 128u) ? 1u : 0u) : (use_96 ? ((idx < 96u) ? 2u : 0u) : ((idx < kt) ? 1u : 0u));
            uint32_t sub_b = use_128 ? (idx & 1u) : (use_96 ? (idx % 3u) : 0u);
            uint32_t k_stride = use_96 ? 32u : 1u;
            std::vector<uint32_t> rt = {
                static_cast<uint32_t>(route_meta_buf->address()),
                static_cast<uint32_t>(x->address()),
                static_cast<uint32_t>(moe_x_buf->address()),
                start_k, num_k, kt, mt, sub_b, n_sub_b,
                ax0, ay0, ax1, ay1, n_dests_a,
                bx0, by0, bx1, by1, n_dests_b,
                static_cast<uint32_t>(s_phys.x),
                static_cast<uint32_t>(s_phys.y),
                sender_sem, recv_sem, valid_sem, k_stride
            };
            if (idx == 0u) SetRuntimeArgs(prog, ks, all_vec[idx], rt);
            else SetRuntimeArgs(prog, kr, all_vec[idx], rt);
            SetRuntimeArgs(prog, kh, all_vec[idx], {
                static_cast<uint32_t>(moe_x_buf->address()),
                start_k, num_k, kt, mt, sub_b, n_sub_b, k_stride
            });
        }
        distributed::MeshWorkload wl;
        wl.add_program(dev_range, std::move(prog));
        return wl;
    }

    distributed::MeshWorkload wl_moe_gu_bank(
        const std::shared_ptr<distributed::MeshBuffer>& x,
        const LayerWeights& lw,
        const std::shared_ptr<distributed::MeshBuffer>& act_out,
        uint32_t single_tok,
        uint32_t mt_dist = 0u
    ) {
        uint32_t kt = embd_tiles();
        if (single_tok != 0u) {
            uint32_t block_k = std::min<uint32_t>(kt, 32u);
            uint32_t cb0_tiles = kt;
            uint32_t cb1_tiles = 2u * block_k * 4u;
            uint32_t n_sub = std::min<uint32_t>(4u, grid_size.x);
            std::vector<CoreCoord> cores, s_n0, r_n0, s_n1, r_n1, c_n0, c_n1;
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
            std::vector<uint32_t> wct = {0u};
            TensorAccessorArgs(*route_meta_buf).append_to(wct);
            TensorAccessorArgs(*act_out).append_to(wct);
            std::vector<uint32_t> rct_s = {1u, 0u};
            TensorAccessorArgs(*route_meta_buf).append_to(rct_s);
            TensorAccessorArgs(*x).append_to(rct_s);
            std::vector<uint32_t> rct_r = {2u, 0u};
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
                ComputeConfig{.math_fidelity = MathFidelity::LoFi, .compile_args = {0u}});
            uint32_t sync_addr = static_cast<uint32_t>(sync_l1_buf->address());
            for (uint32_t b = 0u; b < BH_N_BANKS; ++b) {
                for (uint32_t sub = 0u; sub < n_sub; ++sub) {
                    CoreCoord c{sub, b};
                    bool u1 = (sub & 1u) != 0u;
                    CoreCoord s_phys = dev->worker_core_from_logical_core({sub, 0u});
                    CoreCoord p0 = dev->worker_core_from_logical_core({sub, 1u});
                    CoreCoord p1 = dev->worker_core_from_logical_core({sub, BH_N_BANKS - 1u});
                    uint32_t mx0 = static_cast<uint32_t>(u1 ? std::max(p0.x, p1.x) : std::min(p0.x, p1.x));
                    uint32_t my0 = static_cast<uint32_t>(u1 ? std::max(p0.y, p1.y) : std::min(p0.y, p1.y));
                    uint32_t mx1 = static_cast<uint32_t>(u1 ? std::min(p0.x, p1.x) : std::max(p0.x, p1.x));
                    uint32_t my1 = static_cast<uint32_t>(u1 ? std::min(p0.y, p1.y) : std::max(p0.y, p1.y));
                    KernelHandle rkh = u1 ? ((b == 0u) ? rd_s1 : rd_r1) : ((b == 0u) ? rd_s0 : rd_r0);
                    SetRuntimeArgs(prog, rkh, c, {
                        static_cast<uint32_t>(route_meta_buf->address()),
                        static_cast<uint32_t>(x->address()),
                        static_cast<uint32_t>(lw.w_gu_buf->address()),
                        b, lw.exp_gu_stride, kt, block_k, sub, n_sub, sync_addr, 1u,
                        mx0, my0, mx1, my1, BH_N_BANKS - 1u,
                        static_cast<uint32_t>(s_phys.x),
                        static_cast<uint32_t>(s_phys.y),
                        x_sender_sem, x_recv_sem, x_valid_sem
                    });
                    SetRuntimeArgs(prog, u1 ? wr1 : wr0, c, {
                        static_cast<uint32_t>(route_meta_buf->address()),
                        static_cast<uint32_t>(act_out->address()),
                        b, sub, n_sub
                    });
                    SetRuntimeArgs(prog, cp, c, {kt, block_k, sync_addr, 1u});
                }
            }
            distributed::MeshWorkload wl;
            wl.add_program(dev_range, std::move(prog));
            return wl;
        }
        bool use_dist_x = (mt_dist >= 2u && mt_dist <= 182u && kt == 64u && grid_size.x >= 11u && grid_size.y >= 10u);
        uint32_t n_sub = (grid_size.x >= 11u && grid_size.y >= 10u) ? 13u : std::min<uint32_t>(14u, grid_size.x);
        auto mk_moe_lc = [&](uint32_t sub, uint32_t b) -> CoreCoord {
            if (sub < grid_size.x) return CoreCoord{sub, b};
            return CoreCoord{b, BH_N_BANKS + (sub - grid_size.x)};
        };
        std::vector<CoreCoord> cores;
        std::vector<CoreCoord> s_n0, r_n0, s_n1, r_n1, c_n0, c_n1, all_s, all_r;
        cores.reserve(BH_N_BANKS * n_sub);
        for (uint32_t b = 0u; b < BH_N_BANKS; ++b) {
            for (uint32_t sub = 0u; sub < n_sub; ++sub) {
                CoreCoord c = mk_moe_lc(sub, b);
                cores.push_back(c);
                if (b == 0u) all_s.push_back(c); else all_r.push_back(c);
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
        uint32_t sync_addr = static_cast<uint32_t>(sync_l1_buf->address());
        if (use_dist_x) {
            CoreRangeSet s_crs = q4_crs_from_vec(all_s);
            CoreRangeSet r_crs = q4_crs_from_vec(all_r);
            q4_add_cb(prog, crs, tt::CBIndex::c_0, 64u * Q4_TILE_BF16, Q4_TILE_BF16, tt::DataFormat::Float16_b);
            q4_add_cb(prog, crs, tt::CBIndex::c_1, 256u * Q4_TILE_BFP4, Q4_TILE_BFP4, tt::DataFormat::Bfp4_b);
            q4_add_cb(prog, crs, tt::CBIndex::c_4, 32u * Q4_TILE_BF16, Q4_TILE_BF16, tt::DataFormat::Float16_b);
            q4_add_cb(prog, crs, tt::CBIndex::c_6, 64u, 64u, tt::DataFormat::UInt32);
            q4_add_cb(prog, crs, tt::CBIndex::c_7, 64u, 64u, tt::DataFormat::UInt32);
            q4_add_cb(prog, crs, tt::CBIndex::c_16, 4u * Q4_TILE_BF16, Q4_TILE_BF16, tt::DataFormat::Float16_b);
            q4_add_cb(prog, s_crs, tt::CBIndex::c_2, sizeof(BhRouteMeta), sizeof(BhRouteMeta), tt::DataFormat::UInt32);
            uint32_t rgrp_aligned = (BH_ROUTE_GRP_BYTES + 63u) & ~63u;
            q4_add_cb(prog, r_crs, tt::CBIndex::c_2, rgrp_aligned, rgrp_aligned, tt::DataFormat::UInt32);
            q4_add_cb(prog, r_crs, tt::CBIndex::c_5, 128u * Q4_TILE_BF16, Q4_TILE_BF16, tt::DataFormat::Float16_b);
            uint32_t x_sender_sem = CreateSemaphore(prog, crs, 0u);
            uint32_t x_recv_sem = CreateSemaphore(prog, crs, 0u);
            uint32_t x_valid_sem = CreateSemaphore(prog, crs, 1u);
            uint32_t st0_arr_sem = CreateSemaphore(prog, crs, 0u);
            uint32_t st0_go_sem = CreateSemaphore(prog, crs, 0u);
            uint32_t done_arr_sem = CreateSemaphore(prog, crs, 0u);
            uint32_t done_go_sem = CreateSemaphore(prog, crs, 0u);
            std::vector<uint32_t> rct_s = {3u, 0u};
            TensorAccessorArgs(*route_meta_buf).append_to(rct_s);
            TensorAccessorArgs(*x).append_to(rct_s);
            std::vector<uint32_t> rct_r = {4u, 0u};
            TensorAccessorArgs(*route_meta_buf).append_to(rct_r);
            TensorAccessorArgs(*x).append_to(rct_r);
            std::vector<uint32_t> wct_s = {2u};
            TensorAccessorArgs(*route_meta_buf).append_to(wct_s);
            TensorAccessorArgs(*act_out).append_to(wct_s);
            std::vector<uint32_t> wct_r = {1u};
            TensorAccessorArgs(*route_meta_buf).append_to(wct_r);
            TensorAccessorArgs(*act_out).append_to(wct_r);
            auto rd_s0 = CreateKernel(prog, q4_kpath("bh_qwen4/mm/reader_moe_gu_bank.cpp"), q4_crs_from_vec(s_n0),
                DataMovementConfig{.processor = DataMovementProcessor::RISCV_0, .noc = NOC::NOC_0, .compile_args = rct_s});
            auto rd_r0 = CreateKernel(prog, q4_kpath("bh_qwen4/mm/reader_moe_gu_bank.cpp"), q4_crs_from_vec(r_n0),
                DataMovementConfig{.processor = DataMovementProcessor::RISCV_0, .noc = NOC::NOC_0, .compile_args = rct_r});
            auto wr_s0 = CreateKernel(prog, q4_kpath("bh_qwen4/mm/writer_moe_gu_bank.cpp"), q4_crs_from_vec(s_n0),
                DataMovementConfig{.processor = DataMovementProcessor::RISCV_1, .noc = NOC::NOC_1, .compile_args = wct_s});
            auto wr_r0 = CreateKernel(prog, q4_kpath("bh_qwen4/mm/writer_moe_gu_bank.cpp"), q4_crs_from_vec(r_n0),
                DataMovementConfig{.processor = DataMovementProcessor::RISCV_1, .noc = NOC::NOC_1, .compile_args = wct_r});
            auto rd_s1 = CreateKernel(prog, q4_kpath("bh_qwen4/mm/reader_moe_gu_bank.cpp"), q4_crs_from_vec(s_n1),
                DataMovementConfig{.processor = DataMovementProcessor::RISCV_1, .noc = NOC::NOC_1, .compile_args = rct_s});
            auto rd_r1 = CreateKernel(prog, q4_kpath("bh_qwen4/mm/reader_moe_gu_bank.cpp"), q4_crs_from_vec(r_n1),
                DataMovementConfig{.processor = DataMovementProcessor::RISCV_1, .noc = NOC::NOC_1, .compile_args = rct_r});
            auto wr_s1 = CreateKernel(prog, q4_kpath("bh_qwen4/mm/writer_moe_gu_bank.cpp"), q4_crs_from_vec(s_n1),
                DataMovementConfig{.processor = DataMovementProcessor::RISCV_0, .noc = NOC::NOC_0, .compile_args = wct_s});
            auto wr_r1 = CreateKernel(prog, q4_kpath("bh_qwen4/mm/writer_moe_gu_bank.cpp"), q4_crs_from_vec(r_n1),
                DataMovementConfig{.processor = DataMovementProcessor::RISCV_0, .noc = NOC::NOC_0, .compile_args = wct_r});
            auto cp = CreateKernel(prog, q4_kpath("bh_qwen4/mm/compute_moe_gu_bank.cpp"), crs,
                ComputeConfig{.math_fidelity = MathFidelity::LoFi, .compile_args = {2u}});

            CoreCoord c0_phys = dev->worker_core_from_logical_core({0u, 0u});
            CoreCoord b0p0 = dev->worker_core_from_logical_core({1u, 0u});
            CoreCoord b0p1 = dev->worker_core_from_logical_core({10u, 0u});
            CoreCoord u1p = dev->worker_core_from_logical_core({0u, 8u});
            CoreCoord u2p = dev->worker_core_from_logical_core({0u, 9u});
            CoreCoord d1p0 = dev->worker_core_from_logical_core({0u, 1u});
            CoreCoord d1p1 = dev->worker_core_from_logical_core({10u, 7u});
            CoreCoord d2p0 = dev->worker_core_from_logical_core({1u, 8u});
            CoreCoord d2p1 = dev->worker_core_from_logical_core({7u, 9u});
            uint32_t b0_x0 = static_cast<uint32_t>(std::min(b0p0.x, b0p1.x));
            uint32_t b0_y0 = static_cast<uint32_t>(std::min(b0p0.y, b0p1.y));
            uint32_t b0_x1 = static_cast<uint32_t>(std::max(b0p0.x, b0p1.x));
            uint32_t b0_y1 = static_cast<uint32_t>(std::max(b0p0.y, b0p1.y));
            uint32_t d1_x0 = static_cast<uint32_t>(std::min(d1p0.x, d1p1.x));
            uint32_t d1_y0 = static_cast<uint32_t>(std::min(d1p0.y, d1p1.y));
            uint32_t d1_x1 = static_cast<uint32_t>(std::max(d1p0.x, d1p1.x));
            uint32_t d1_y1 = static_cast<uint32_t>(std::max(d1p0.y, d1p1.y));
            uint32_t d2_x0 = static_cast<uint32_t>(std::min(d2p0.x, d2p1.x));
            uint32_t d2_y0 = static_cast<uint32_t>(std::min(d2p0.y, d2p1.y));
            uint32_t d2_x1 = static_cast<uint32_t>(std::max(d2p0.x, d2p1.x));
            uint32_t d2_y1 = static_cast<uint32_t>(std::max(d2p0.y, d2p1.y));

            uint32_t packed_h[46] = {};
            for (uint32_t hid = 0u; hid < 91u; ++hid) {
                uint32_t h_sub = hid / 7u;
                uint32_t h_b = (hid % 7u) + 1u;
                CoreCoord hp = dev->worker_core_from_logical_core(mk_moe_lc(h_sub, h_b));
                uint32_t v16 = ((static_cast<uint32_t>(hp.x) & 0xFFu) << 8) | (static_cast<uint32_t>(hp.y) & 0xFFu);
                if ((hid & 1u) == 0u) packed_h[hid >> 1] |= v16;
                else packed_h[hid >> 1] |= (v16 << 16);
            }

            for (uint32_t b = 0u; b < BH_N_BANKS; ++b) {
                for (uint32_t sub = 0u; sub < n_sub; ++sub) {
                    CoreCoord c = mk_moe_lc(sub, b);
                    bool u1 = (sub & 1u) != 0u;
                    CoreCoord s_phys = dev->worker_core_from_logical_core(mk_moe_lc(sub, 0u));
                    CoreCoord p0 = dev->worker_core_from_logical_core(mk_moe_lc(sub, 1u));
                    CoreCoord p1 = dev->worker_core_from_logical_core(mk_moe_lc(sub, BH_N_BANKS - 1u));
                    uint32_t mx0 = static_cast<uint32_t>(u1 ? std::max(p0.x, p1.x) : std::min(p0.x, p1.x));
                    uint32_t my0 = static_cast<uint32_t>(u1 ? std::max(p0.y, p1.y) : std::min(p0.y, p1.y));
                    uint32_t mx1 = static_cast<uint32_t>(u1 ? std::min(p0.x, p1.x) : std::max(p0.x, p1.x));
                    uint32_t my1 = static_cast<uint32_t>(u1 ? std::min(p0.y, p1.y) : std::max(p0.y, p1.y));
                    std::vector<uint32_t> r_rt = {
                        static_cast<uint32_t>(route_meta_buf->address()),
                        static_cast<uint32_t>(x->address()),
                        static_cast<uint32_t>(lw.w_gu_buf->address()),
                        b, lw.exp_gu_stride, kt, 16u, sub, n_sub, sync_addr, 0u,
                        mx0, my0, mx1, my1, BH_N_BANKS - 1u,
                        static_cast<uint32_t>(s_phys.x),
                        static_cast<uint32_t>(s_phys.y),
                        x_sender_sem, x_recv_sem, x_valid_sem,
                        mt_dist,
                        static_cast<uint32_t>(c0_phys.x), static_cast<uint32_t>(c0_phys.y),
                        st0_arr_sem, st0_go_sem, done_arr_sem, done_go_sem,
                        b0_x0, b0_y0, b0_x1, b0_y1,
                        static_cast<uint32_t>(u1p.x), static_cast<uint32_t>(u1p.y),
                        static_cast<uint32_t>(u2p.x), static_cast<uint32_t>(u2p.y),
                        d1_x0, d1_y0, d1_x1, d1_y1,
                        d2_x0, d2_y0, d2_x1, d2_y1
                    };
                    if (b == 0u) {
                        for (uint32_t w = 0u; w < 46u; ++w) r_rt.push_back(packed_h[w]);
                    }
                    KernelHandle rkh = u1 ? ((b == 0u) ? rd_s1 : rd_r1) : ((b == 0u) ? rd_s0 : rd_r0);
                    KernelHandle wkh = u1 ? ((b == 0u) ? wr_s1 : wr_r1) : ((b == 0u) ? wr_s0 : wr_r0);
                    SetRuntimeArgs(prog, rkh, c, r_rt);
                    std::vector<uint32_t> w_rt = {
                        static_cast<uint32_t>(route_meta_buf->address()),
                        static_cast<uint32_t>(act_out->address()),
                        b, sub, n_sub
                    };
                    if (b == 0u) {
                        for (uint32_t w = 0u; w < 46u; ++w) w_rt.push_back(packed_h[w]);
                    }
                    SetRuntimeArgs(prog, wkh, c, w_rt);
                    SetRuntimeArgs(prog, cp, c, {kt, 16u, sync_addr, 0u});
                }
            }
            distributed::MeshWorkload wl;
            wl.add_program(dev_range, std::move(prog));
            return wl;
        }
        uint32_t preweight = 0u;
        uint32_t block_k = std::min<uint32_t>(kt, 32u);
        uint32_t cb0_tiles = 2u * block_k;
        uint32_t cb1_tiles = 2u * kt * 4u;
        q4_add_cb(prog, crs, tt::CBIndex::c_0, cb0_tiles * Q4_TILE_BF16, Q4_TILE_BF16, tt::DataFormat::Float16_b);
        q4_add_cb(prog, crs, tt::CBIndex::c_1, cb1_tiles * Q4_TILE_BFP4, Q4_TILE_BFP4, tt::DataFormat::Bfp4_b);
        q4_add_cb(prog, crs, tt::CBIndex::c_2, BH_ROUTE_GRP_BYTES, BH_ROUTE_GRP_BYTES, tt::DataFormat::UInt32);
        q4_add_cb(prog, crs, tt::CBIndex::c_16, 4u * Q4_TILE_BF16, Q4_TILE_BF16, tt::DataFormat::Float16_b);
        uint32_t x_sender_sem = CreateSemaphore(prog, crs, 0u);
        uint32_t x_recv_sem = CreateSemaphore(prog, crs, 0u);
        uint32_t x_valid_sem = CreateSemaphore(prog, crs, 1u);
        std::vector<uint32_t> wct = {0u};
        TensorAccessorArgs(*route_meta_buf).append_to(wct);
        TensorAccessorArgs(*act_out).append_to(wct);
        std::vector<uint32_t> rct_s = {1u, preweight};
        TensorAccessorArgs(*route_meta_buf).append_to(rct_s);
        TensorAccessorArgs(*x).append_to(rct_s);
        std::vector<uint32_t> rct_r = {2u, preweight};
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
            ComputeConfig{.math_fidelity = MathFidelity::LoFi, .compile_args = {preweight}});
        for (uint32_t b = 0u; b < BH_N_BANKS; ++b) {
            for (uint32_t sub = 0u; sub < n_sub; ++sub) {
                CoreCoord c = mk_moe_lc(sub, b);
                bool u1 = (sub & 1u) != 0u;
                CoreCoord s_phys = dev->worker_core_from_logical_core(mk_moe_lc(sub, 0u));
                uint32_t n_dests = BH_N_BANKS - 1u;
                CoreCoord p0 = dev->worker_core_from_logical_core(mk_moe_lc(sub, 1u));
                CoreCoord p1 = dev->worker_core_from_logical_core(mk_moe_lc(sub, BH_N_BANKS - 1u));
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
                    static_cast<uint32_t>(act_out->address()),
                    b, sub, n_sub
                });
                SetRuntimeArgs(prog, cp, c, {kt, block_k, sync_addr, 0u});
            }
        }
        distributed::MeshWorkload wl;
        wl.add_program(dev_range, std::move(prog));
        return wl;
    }

    distributed::MeshWorkload wl_moe_fused_dec(
        const std::shared_ptr<distributed::MeshBuffer>& x,
        const LayerWeights& lw,
        const std::shared_ptr<distributed::MeshBuffer>& moe_out,
        const std::shared_ptr<distributed::MeshBuffer>& sh_out = nullptr
    ) {
        constexpr uint32_t max_dec_route_bytes = 41216u;
        bool has_sh = (sh_out != nullptr);
        bool use_13 = false;
        uint32_t n_sub_override = 4u;
        if (const char* nenv = std::getenv("RAD_TT_MOE_NSUB"); nenv && nenv[0] != '\0') {
            int nv = std::atoi(nenv);
            if (nv == 2 || nv == 4 || nv == 6 || nv == 8 || nv == 10 || nv == 12 || nv == 13) n_sub_override = static_cast<uint32_t>(nv);
        }
        if (n_sub_override == 13u && grid_size.x >= 11u && grid_size.y >= 10u) use_13 = true;
        bool sh_folded = (use_13 && has_sh);
        bool sh_ded = (!use_13 && has_sh);
        uint32_t n_sub = (n_sub_override != 0u) ? n_sub_override : (use_13 ? 13u : ((grid_size.x >= (sh_ded ? 11u : 10u)) ? 10u : 8u));
        uint32_t vert_moe = (n_sub > 10u && sh_ded) ? 10u : (use_13 ? 11u : n_sub);
        uint32_t sh_col = vert_moe;
        uint32_t sh_dn_rm = (has_sh && lw.sh_down.rm_tiled) ? 1u : 0u;
        uint32_t sh_dn_sub4 = (has_sh && !lw.sh_down.rm_tiled && lw.sh_down.sub_w == 4u) ? 1u : 0u;
        auto mk_dec_lc = [&](uint32_t sub, uint32_t b) -> CoreCoord {
            if (sub < vert_moe) return CoreCoord{sub, b};
            return CoreCoord{b, BH_N_BANKS + (sub - vert_moe)};
        };
        std::vector<CoreCoord> all_vec, moe_vec, s_n0, r_n0, s_n1, r_n1, c_n0, c_n1, sh_s, sh_r, sh_all;
        std::vector<CoreCoord> fsh_s, fsh_r, fsh_all, moe_plain_vec;
        for (uint32_t b = 0u; b < BH_N_BANKS; ++b) {
            for (uint32_t sub = 0u; sub < n_sub; ++sub) {
                CoreCoord c = mk_dec_lc(sub, b);
                all_vec.push_back(c);
                moe_vec.push_back(c);
                bool is_fsh = (sh_folded && sub + 1u == n_sub);
                if (is_fsh) {
                    fsh_all.push_back(c);
                    if (b == 0u) fsh_s.push_back(c); else fsh_r.push_back(c);
                } else {
                    moe_plain_vec.push_back(c);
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
            if (sh_ded) {
                CoreCoord cs{sh_col, b};
                all_vec.push_back(cs);
                sh_all.push_back(cs);
                if (b == 0u) sh_s.push_back(cs); else sh_r.push_back(cs);
            }
        }
        CoreRangeSet all_crs = q4_crs_from_vec(all_vec);
        CoreRangeSet moe_crs = q4_crs_from_vec(moe_vec);
        Program prog = CreateProgram(*dev);
        q4_add_cb(prog, all_crs, tt::CBIndex::c_0, 64u * Q4_TILE_BF16, Q4_TILE_BF16, tt::DataFormat::Float16_b);
        q4_add_cb(prog, all_crs, tt::CBIndex::c_1, 384u * Q4_TILE_BFP4, Q4_TILE_BFP4, tt::DataFormat::Bfp4_b);
        q4_add_cb(prog, moe_crs, tt::CBIndex::c_2, max_dec_route_bytes, max_dec_route_bytes, tt::DataFormat::UInt32);
        q4_add_cb(prog, moe_crs, tt::CBIndex::c_3, 2u * Q4_TILE_BF16, Q4_TILE_BF16, tt::DataFormat::Float16_b);
        q4_add_cb(prog, all_crs, tt::CBIndex::c_4, 16u * Q4_TILE_BF16, Q4_TILE_BF16, tt::DataFormat::Float16_b);
        q4_add_cb(prog, moe_crs, tt::CBIndex::c_5, 8u * Q4_TILE_BF16, Q4_TILE_BF16, tt::DataFormat::Float16_b);
        q4_add_cb(prog, all_crs, tt::CBIndex::c_16, 2u * Q4_TILE_BF16, Q4_TILE_BF16, tt::DataFormat::Float16_b);
        q4_add_cb(prog, all_crs, tt::CBIndex::c_17, 8u * Q4_TILE_BF16, Q4_TILE_BF16, tt::DataFormat::Float16_b);
        q4_add_cb(prog, moe_crs, tt::CBIndex::c_24, 8u * Q4_TILE_BF16, Q4_TILE_BF16, tt::DataFormat::Float16_b);
        q4_add_cb(prog, moe_crs, tt::CBIndex::c_25, 8u * Q4_TILE_BF16, Q4_TILE_BF16, tt::DataFormat::Float16_b);
        q4_add_cb(prog, moe_crs, tt::CBIndex::c_26, 8u * Q4_TILE_BF16, Q4_TILE_BF16, tt::DataFormat::Float16_b);
        q4_add_cb(prog, moe_crs, tt::CBIndex::c_27, 8u * Q4_TILE_BF16, Q4_TILE_BF16, tt::DataFormat::Float16_b);

        uint32_t x_sender_sem = CreateSemaphore(prog, all_crs, 0u);
        uint32_t x_recv_sem = CreateSemaphore(prog, all_crs, 0u);
        uint32_t x_valid_sem = CreateSemaphore(prog, all_crs, 1u);
        uint32_t ag_free_sem = CreateSemaphore(prog, all_crs, 0u);
        uint32_t ag_arr_sem = CreateSemaphore(prog, all_crs, 0u);
        uint32_t red_rdy_sem = CreateSemaphore(prog, all_crs, 0u);
        uint32_t red_arr_sem = CreateSemaphore(prog, all_crs, 0u);

        std::vector<uint32_t> rct_s = {1u, 0u, 0u};
        TensorAccessorArgs(*route_meta_buf).append_to(rct_s);
        TensorAccessorArgs(*x).append_to(rct_s);
        std::vector<uint32_t> rct_r = {2u, 0u, 0u};
        TensorAccessorArgs(*route_meta_buf).append_to(rct_r);
        TensorAccessorArgs(*x).append_to(rct_r);
        std::vector<uint32_t> wct = {0u, n_sub};
        TensorAccessorArgs(*moe_out).append_to(wct);

        auto rd_s0 = CreateKernel(prog, q4_kpath("bh_qwen4/mm/reader_moe_fused_dec.cpp"), q4_crs_from_vec(s_n0),
            DataMovementConfig{.processor = DataMovementProcessor::RISCV_0, .noc = NOC::NOC_0, .compile_args = rct_s});
        auto rd_r0 = CreateKernel(prog, q4_kpath("bh_qwen4/mm/reader_moe_fused_dec.cpp"), q4_crs_from_vec(r_n0),
            DataMovementConfig{.processor = DataMovementProcessor::RISCV_0, .noc = NOC::NOC_0, .compile_args = rct_r});
        auto wr0 = CreateKernel(prog, q4_kpath("bh_qwen4/mm/writer_moe_fused_dec.cpp"), q4_crs_from_vec(c_n0),
            DataMovementConfig{.processor = DataMovementProcessor::RISCV_1, .noc = NOC::NOC_1, .compile_args = wct});

        auto rd_s1 = CreateKernel(prog, q4_kpath("bh_qwen4/mm/reader_moe_fused_dec.cpp"), q4_crs_from_vec(s_n1),
            DataMovementConfig{.processor = DataMovementProcessor::RISCV_1, .noc = NOC::NOC_1, .compile_args = rct_s});
        auto rd_r1 = CreateKernel(prog, q4_kpath("bh_qwen4/mm/reader_moe_fused_dec.cpp"), q4_crs_from_vec(r_n1),
            DataMovementConfig{.processor = DataMovementProcessor::RISCV_1, .noc = NOC::NOC_1, .compile_args = rct_r});
        auto wr1 = CreateKernel(prog, q4_kpath("bh_qwen4/mm/writer_moe_fused_dec.cpp"), q4_crs_from_vec(c_n1),
            DataMovementConfig{.processor = DataMovementProcessor::RISCV_0, .noc = NOC::NOC_0, .compile_args = wct});

        auto cp = CreateKernel(prog, q4_kpath("bh_qwen4/mm/compute_moe_fused_dec.cpp"), q4_crs_from_vec(moe_plain_vec),
            ComputeConfig{.math_fidelity = MathFidelity::LoFi, .compile_args = {0u, 0u, n_sub}});

        KernelHandle rd_fsh_s = 0, rd_fsh_r = 0, wr_fsh = 0, cp_fsh = 0;
        if (sh_folded) {
            CoreRangeSet fsh_crs = q4_crs_from_vec(fsh_all);
            std::vector<uint32_t> rct_f_s = {1u, 2u, sh_dn_rm};
            TensorAccessorArgs(*route_meta_buf).append_to(rct_f_s);
            TensorAccessorArgs(*x).append_to(rct_f_s);
            if (sh_dn_rm != 0u) TensorAccessorArgs(*lw.sh_down.buf).append_to(rct_f_s);
            std::vector<uint32_t> rct_f_r = {2u, 2u, sh_dn_rm};
            TensorAccessorArgs(*route_meta_buf).append_to(rct_f_r);
            TensorAccessorArgs(*x).append_to(rct_f_r);
            if (sh_dn_rm != 0u) TensorAccessorArgs(*lw.sh_down.buf).append_to(rct_f_r);
            std::vector<uint32_t> wct_f = {2u, n_sub};
            TensorAccessorArgs(*moe_out).append_to(wct_f);
            TensorAccessorArgs(*sh_out).append_to(wct_f);
            rd_fsh_s = CreateKernel(prog, q4_kpath("bh_qwen4/mm/reader_moe_fused_dec.cpp"), q4_crs_from_vec(fsh_s),
                DataMovementConfig{.processor = DataMovementProcessor::RISCV_0, .noc = NOC::NOC_0, .compile_args = rct_f_s});
            rd_fsh_r = CreateKernel(prog, q4_kpath("bh_qwen4/mm/reader_moe_fused_dec.cpp"), q4_crs_from_vec(fsh_r),
                DataMovementConfig{.processor = DataMovementProcessor::RISCV_0, .noc = NOC::NOC_0, .compile_args = rct_f_r});
            wr_fsh = CreateKernel(prog, q4_kpath("bh_qwen4/mm/writer_moe_fused_dec.cpp"), fsh_crs,
                DataMovementConfig{.processor = DataMovementProcessor::RISCV_1, .noc = NOC::NOC_1, .compile_args = wct_f});
            cp_fsh = CreateKernel(prog, q4_kpath("bh_qwen4/mm/compute_moe_fused_dec.cpp"), fsh_crs,
                ComputeConfig{.math_fidelity = MathFidelity::LoFi, .compile_args = {2u, sh_dn_sub4, n_sub}});
        }

        KernelHandle rd_sh_s = 0, rd_sh_r = 0, wr_sh = 0, cp_sh = 0;
        if (sh_ded) {
            CoreRangeSet sh_crs(CoreRange({sh_col, 0u}, {sh_col, BH_N_BANKS - 1u}));
            std::vector<uint32_t> rct_sh_s = {1u, 1u, sh_dn_rm};
            TensorAccessorArgs(*route_meta_buf).append_to(rct_sh_s);
            TensorAccessorArgs(*x).append_to(rct_sh_s);
            if (sh_dn_rm != 0u) TensorAccessorArgs(*lw.sh_down.buf).append_to(rct_sh_s);
            std::vector<uint32_t> rct_sh_r = {2u, 1u, sh_dn_rm};
            TensorAccessorArgs(*route_meta_buf).append_to(rct_sh_r);
            TensorAccessorArgs(*x).append_to(rct_sh_r);
            if (sh_dn_rm != 0u) TensorAccessorArgs(*lw.sh_down.buf).append_to(rct_sh_r);
            std::vector<uint32_t> wct_sh = {1u, n_sub};
            TensorAccessorArgs(*sh_out).append_to(wct_sh);
            rd_sh_s = CreateKernel(prog, q4_kpath("bh_qwen4/mm/reader_moe_fused_dec.cpp"), q4_crs_from_vec(sh_s),
                DataMovementConfig{.processor = DataMovementProcessor::RISCV_0, .noc = NOC::NOC_0, .compile_args = rct_sh_s});
            rd_sh_r = CreateKernel(prog, q4_kpath("bh_qwen4/mm/reader_moe_fused_dec.cpp"), q4_crs_from_vec(sh_r),
                DataMovementConfig{.processor = DataMovementProcessor::RISCV_0, .noc = NOC::NOC_0, .compile_args = rct_sh_r});
            wr_sh = CreateKernel(prog, q4_kpath("bh_qwen4/mm/writer_moe_fused_dec.cpp"), sh_crs,
                DataMovementConfig{.processor = DataMovementProcessor::RISCV_1, .noc = NOC::NOC_1, .compile_args = wct_sh});
            cp_sh = CreateKernel(prog, q4_kpath("bh_qwen4/mm/compute_moe_fused_dec.cpp"), sh_crs,
                ComputeConfig{.math_fidelity = MathFidelity::LoFi, .compile_args = {1u, sh_dn_sub4, n_sub}});
        }

        uint32_t sync_addr = static_cast<uint32_t>(sync_l1_buf->address());
        CoreCoord phys[13][8];
        for (uint32_t sub = 0u; sub < n_sub; ++sub) {
            for (uint32_t b = 0u; b < BH_N_BANKS; ++b) {
                phys[sub][b] = dev->worker_core_from_logical_core(mk_dec_lc(sub, b));
            }
        }
        CoreCoord sh_phys[8];
        if (sh_ded) {
            for (uint32_t b = 0u; b < BH_N_BANKS; ++b) {
                sh_phys[b] = dev->worker_core_from_logical_core({sh_col, b});
            }
        }
        auto fill_rect = [](bool noc1, CoreCoord a, CoreCoord b, uint32_t& x0, uint32_t& y0, uint32_t& x1, uint32_t& y1) {
            x0 = static_cast<uint32_t>(noc1 ? std::max(a.x, b.x) : std::min(a.x, b.x));
            y0 = static_cast<uint32_t>(noc1 ? std::max(a.y, b.y) : std::min(a.y, b.y));
            x1 = static_cast<uint32_t>(noc1 ? std::min(a.x, b.x) : std::max(a.x, b.x));
            y1 = static_cast<uint32_t>(noc1 ? std::min(a.y, b.y) : std::max(a.y, b.y));
        };

        for (uint32_t b = 0u; b < BH_N_BANKS; ++b) {
            for (uint32_t sub = 0u; sub < n_sub; ++sub) {
                CoreCoord c = mk_dec_lc(sub, b);
                bool is_fsh = (sh_folded && sub + 1u == n_sub);
                bool u1 = !is_fsh && ((sub & 1u) != 0u);
                uint32_t mx0 = 0u, my0 = 0u, mx1 = 0u, my1 = 0u;
                fill_rect(u1, phys[sub][1u], phys[sub][7u], mx0, my0, mx1, my1);
                KernelHandle rkh = is_fsh
                    ? ((b == 0u) ? rd_fsh_s : rd_fsh_r)
                    : (u1 ? ((b == 0u) ? rd_s1 : rd_r1) : ((b == 0u) ? rd_s0 : rd_r0));
                std::vector<uint32_t> r_rt = {
                    static_cast<uint32_t>(route_meta_buf->address()),
                    static_cast<uint32_t>(x->address()),
                    static_cast<uint32_t>(lw.w_gu_buf->address()),
                    static_cast<uint32_t>(lw.w_dn_buf->address()),
                    b, lw.exp_gu_stride, lw.exp_dn_stride, sub, n_sub, sync_addr,
                    mx0, my0, mx1, my1, 7u,
                    static_cast<uint32_t>(phys[sub][0u].x),
                    static_cast<uint32_t>(phys[sub][0u].y),
                    x_sender_sem, x_recv_sem, x_valid_sem
                };
                if (is_fsh) {
                    r_rt.push_back(static_cast<uint32_t>(lw.sh_gu_buf->address()));
                    r_rt.push_back(static_cast<uint32_t>(lw.sh_down.buf->address()));
                }
                SetRuntimeArgs(prog, rkh, c, r_rt);

                bool wr_noc1 = !u1;
                uint32_t tx0 = 0u, ty0 = 0u, tx1 = 0u, ty1 = 0u, n_top = b;
                if (n_top > 0u) fill_rect(wr_noc1, phys[sub][0u], phys[sub][b - 1u], tx0, ty0, tx1, ty1);
                uint32_t bx0 = 0u, by0 = 0u, bx1 = 0u, by1 = 0u, n_bot = 7u - b;
                if (n_bot > 0u) fill_rect(wr_noc1, phys[sub][b + 1u], phys[sub][7u], bx0, by0, bx1, by1);
                std::vector<uint32_t> w_rt = {
                    static_cast<uint32_t>(moe_out->address()),
                    b, sub, sync_addr,
                    ag_free_sem, ag_arr_sem, red_rdy_sem, red_arr_sem,
                    tx0, ty0, tx1, ty1, n_top,
                    bx0, by0, bx1, by1, n_bot
                };
                for (uint32_t kb = 0u; kb < 8u; ++kb) {
                    w_rt.push_back(static_cast<uint32_t>(phys[sub][kb].x));
                    w_rt.push_back(static_cast<uint32_t>(phys[sub][kb].y));
                }
                for (uint32_t ks = 0u; ks < n_sub; ++ks) {
                    w_rt.push_back(static_cast<uint32_t>(phys[ks][b].x));
                    w_rt.push_back(static_cast<uint32_t>(phys[ks][b].y));
                }
                if (is_fsh) {
                    w_rt.push_back(static_cast<uint32_t>(sh_out->address()));
                }
                SetRuntimeArgs(prog, is_fsh ? wr_fsh : (u1 ? wr1 : wr0), c, w_rt);
                SetRuntimeArgs(prog, is_fsh ? cp_fsh : cp, c, {sub, sync_addr});
            }
            if (sh_ded) {
                CoreCoord cs{sh_col, b};
                uint32_t mx0 = 0u, my0 = 0u, mx1 = 0u, my1 = 0u;
                fill_rect(false, sh_phys[1u], sh_phys[7u], mx0, my0, mx1, my1);
                SetRuntimeArgs(prog, (b == 0u) ? rd_sh_s : rd_sh_r, cs, {
                    static_cast<uint32_t>(route_meta_buf->address()),
                    static_cast<uint32_t>(x->address()),
                    static_cast<uint32_t>(lw.sh_gu_buf->address()),
                    static_cast<uint32_t>(lw.sh_down.buf->address()),
                    b, 0u, 0u, sh_col, 1u, sync_addr,
                    mx0, my0, mx1, my1, 7u,
                    static_cast<uint32_t>(sh_phys[0u].x),
                    static_cast<uint32_t>(sh_phys[0u].y),
                    x_sender_sem, x_recv_sem, x_valid_sem
                });
                uint32_t tx0 = 0u, ty0 = 0u, tx1 = 0u, ty1 = 0u, n_top = b;
                if (n_top > 0u) fill_rect(true, sh_phys[0u], sh_phys[b - 1u], tx0, ty0, tx1, ty1);
                uint32_t bx0 = 0u, by0 = 0u, bx1 = 0u, by1 = 0u, n_bot = 7u - b;
                if (n_bot > 0u) fill_rect(true, sh_phys[b + 1u], sh_phys[7u], bx0, by0, bx1, by1);
                std::vector<uint32_t> w_rt = {
                    static_cast<uint32_t>(sh_out->address()),
                    b, sh_col, sync_addr,
                    ag_free_sem, ag_arr_sem, red_rdy_sem, red_arr_sem,
                    tx0, ty0, tx1, ty1, n_top,
                    bx0, by0, bx1, by1, n_bot
                };
                for (uint32_t kb = 0u; kb < 8u; ++kb) {
                    w_rt.push_back(static_cast<uint32_t>(sh_phys[kb].x));
                    w_rt.push_back(static_cast<uint32_t>(sh_phys[kb].y));
                }
                SetRuntimeArgs(prog, wr_sh, cs, w_rt);
                SetRuntimeArgs(prog, cp_sh, cs, {sh_col, sync_addr});
            }
        }
        distributed::MeshWorkload wl;
        wl.add_program(dev_range, std::move(prog));
        return wl;
    }

    distributed::MeshWorkload wl_moe_dn_bank(
        const LayerWeights& lw,
        const std::shared_ptr<distributed::MeshBuffer>& act_in,
        const std::shared_ptr<distributed::MeshBuffer>& down_out,
        uint32_t single_tok,
        bool already_preweighted = false
    ) {
        uint32_t kt = n_ff_exp_tiles();
        uint32_t block_k = std::min<uint32_t>(kt, 8u);
        uint32_t n_sub = (single_tok != 0u) ? std::min<uint32_t>(4u, grid_size.x) : ((grid_size.x >= 11u && grid_size.y >= 10u) ? 13u : std::min<uint32_t>(14u, grid_size.x));
        auto mk_moe_lc = [&](uint32_t sub, uint32_t b) -> CoreCoord {
            if (sub < grid_size.x) return CoreCoord{sub, b};
            return CoreCoord{b, BH_N_BANKS + (sub - grid_size.x)};
        };
        std::vector<CoreCoord> cores;
        std::vector<CoreCoord> s_n0, r_n0, s_n1, r_n1, c_n0, c_n1;
        cores.reserve(BH_N_BANKS * n_sub);
        for (uint32_t b = 0u; b < BH_N_BANKS; ++b) {
            for (uint32_t sub = 0u; sub < n_sub; ++sub) {
                CoreCoord c = mk_moe_lc(sub, b);
                cores.push_back(c);
                bool u1 = false;
                if (u1) {
                    c_n1.push_back(c);
                    if (b == 0u) s_n1.push_back(c); else r_n1.push_back(c);
                } else {
                    c_n0.push_back(c);
                    if (b == 0u) s_n0.push_back(c); else r_n0.push_back(c);
                }
            }
        }
        uint32_t preweight = (single_tok == 0u && !already_preweighted) ? 1u : 0u;
        CoreRangeSet crs = q4_crs_from_vec(cores);
        Program prog = CreateProgram(*dev);
        q4_add_cb(prog, crs, tt::CBIndex::c_0, 2u * kt * Q4_TILE_BF16, Q4_TILE_BF16, tt::DataFormat::Float16_b);
        q4_add_cb(prog, crs, tt::CBIndex::c_1, 2u * kt * 8u * Q4_TILE_BFP4, Q4_TILE_BFP4, tt::DataFormat::Bfp4_b);
        if (preweight != 0u) {
            q4_add_cb(prog, crs, tt::CBIndex::c_2, static_cast<uint32_t>(sizeof(BhRouteMeta)), static_cast<uint32_t>(sizeof(BhRouteMeta)), tt::DataFormat::UInt32);
            q4_add_cb(prog, crs, tt::CBIndex::c_3, 2u * Q4_TILE_BF16, Q4_TILE_BF16, tt::DataFormat::Float16_b);
            q4_add_cb(prog, crs, tt::CBIndex::c_24, 8u * Q4_TILE_BF16, Q4_TILE_BF16, tt::DataFormat::Float16_b);
            q4_add_cb(prog, crs, tt::CBIndex::c_16, 8u * Q4_TILE_BF16, Q4_TILE_BF16, tt::DataFormat::Float16_b);
        } else {
            q4_add_cb(prog, crs, tt::CBIndex::c_2, BH_ROUTE_GRP_BYTES, BH_ROUTE_GRP_BYTES, tt::DataFormat::UInt32);
            q4_add_cb(prog, crs, tt::CBIndex::c_16, 16u * Q4_TILE_BF16, Q4_TILE_BF16, tt::DataFormat::Float16_b);
        }
        uint32_t sender_sem = CreateSemaphore(prog, crs, 0u);
        uint32_t recv_sem = CreateSemaphore(prog, crs, 0u);
        uint32_t valid_sem = CreateSemaphore(prog, crs, 1u);
        std::vector<uint32_t> rct_s = {preweight, 1u};
        TensorAccessorArgs(*route_meta_buf).append_to(rct_s);
        TensorAccessorArgs(*act_in).append_to(rct_s);
        std::vector<uint32_t> rct_r = {preweight, 2u};
        TensorAccessorArgs(*route_meta_buf).append_to(rct_r);
        TensorAccessorArgs(*act_in).append_to(rct_r);
        std::vector<uint32_t> wct;
        TensorAccessorArgs(*route_meta_buf).append_to(wct);
        TensorAccessorArgs(*down_out).append_to(wct);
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
            ComputeConfig{.math_fidelity = MathFidelity::LoFi, .compile_args = {preweight}});
        uint32_t sync_addr = static_cast<uint32_t>(sync_l1_buf->address());
        for (uint32_t b = 0u; b < BH_N_BANKS; ++b) {
            for (uint32_t sub = 0u; sub < n_sub; ++sub) {
                CoreCoord c = mk_moe_lc(sub, b);
                bool u1 = false;
                CoreCoord s_phys = dev->worker_core_from_logical_core(mk_moe_lc(sub, 0u));
                CoreCoord p0 = dev->worker_core_from_logical_core(mk_moe_lc(sub, 1u));
                CoreCoord p1 = dev->worker_core_from_logical_core(mk_moe_lc(sub, BH_N_BANKS - 1u));
                uint32_t ax0 = static_cast<uint32_t>(u1 ? std::max(p0.x, p1.x) : std::min(p0.x, p1.x));
                uint32_t ay0 = static_cast<uint32_t>(u1 ? std::max(p0.y, p1.y) : std::min(p0.y, p1.y));
                uint32_t ax1 = static_cast<uint32_t>(u1 ? std::min(p0.x, p1.x) : std::max(p0.x, p1.x));
                uint32_t ay1 = static_cast<uint32_t>(u1 ? std::min(p0.y, p1.y) : std::max(p0.y, p1.y));
                std::vector<uint32_t> r_rt = {
                    static_cast<uint32_t>(route_meta_buf->address()),
                    static_cast<uint32_t>(act_in->address()),
                    static_cast<uint32_t>(lw.w_dn_buf->address()),
                    b, lw.exp_dn_stride, kt, block_k, sub, n_sub, sync_addr, single_tok,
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
                    static_cast<uint32_t>(down_out->address()),
                    b, sub, n_sub
                });
                SetRuntimeArgs(prog, cp, c, {kt, block_k, sync_addr});
            }
        }
        distributed::MeshWorkload wl;
        wl.add_program(dev_range, std::move(prog));
        return wl;
    }

    distributed::MeshWorkload wl_moe_scatter(
        const std::shared_ptr<distributed::MeshBuffer>& down_in,
        const std::shared_ptr<distributed::MeshBuffer>& moe_out,
        uint32_t mt,
        uint32_t has_shared
    ) {
        uint32_t do_weight = (mt == 1u) ? 1u : 0u;
        bool use_128 = (mt >= 2u && grid_size.x >= 13u && grid_size.y >= 10u);
        bool use_110_5s = (!use_128 && do_weight == 0u && has_shared == 0u && mt >= 60u && mt <= 128u && grid_size.x >= 11u && grid_size.y >= 10u);
        bool use_96_6s = (!use_128 && !use_110_5s && do_weight == 0u && mt >= 6u && grid_size.x >= 10u && grid_size.y >= 10u);
        uint32_t n_splits_m = use_110_5s ? 5u : (use_96_6s ? 6u : 3u);
        uint32_t base_tm = mt / n_splits_m;
        uint32_t rem_tm = mt % n_splits_m;
        uint32_t max_tm = base_tm + ((rem_tm > 0u) ? 1u : 0u);
        bool use_96 = (!use_128 && !use_110_5s && (use_96_6s || (mt >= 3u && grid_size.x >= 10u && grid_size.y >= 10u)));
        uint32_t rect_w = use_128 ? 13u : (use_110_5s ? 11u : (use_96 ? 10u : 8u));
        uint32_t rect_h = (use_128 || use_110_5s || use_96) ? 10u : 8u;
        uint32_t n_slots = has_shared ? 9u : 8u;
        uint32_t max_tm_cnt = use_128 ? (mt - (mt >> 1)) : ((use_110_5s || use_96) ? max_tm : mt);
        uint32_t max_chunk = use_110_5s ? 32u : ((do_weight != 0u) ? 4u : (has_shared ? 19u : 22u));
        uint32_t chunk_mt = std::min<uint32_t>(max_tm_cnt, max_chunk);
        if (chunk_mt == 0u) chunk_mt = 1u;
        uint32_t cb_mt = chunk_mt;
        uint32_t reuse_route = use_110_5s ? 1u : 0u;
        std::vector<CoreCoord> cores;
        std::vector<CoreCoord> recv_n0, recv_n1, c_n0, c_n1;
        cores.reserve(rect_w * rect_h);
        for (uint32_t y = 0u; y < rect_h; ++y) {
            for (uint32_t x_c = 0u; x_c < rect_w; ++x_c) {
                uint32_t idx = static_cast<uint32_t>(cores.size());
                CoreCoord c{x_c, y};
                cores.push_back(c);
                if (idx == 0u) {
                    c_n0.push_back(c);
                } else if ((idx & 1u) == 0u) {
                    recv_n0.push_back(c);
                    c_n0.push_back(c);
                } else {
                    recv_n1.push_back(c);
                    c_n1.push_back(c);
                }
            }
        }
        CoreRangeSet crs = q4_crs_from_vec(cores);
        CoreRangeSet sender_crs(CoreCoord{0u, 0u});
        Program prog = CreateProgram(*dev);
        if (use_110_5s && rem_tm > 0u) {
            CoreRangeSet hi_crs(CoreRange({0u, 0u}, {10u, rem_tm * 2u - 1u}));
            CoreRangeSet lo_crs(CoreRange({0u, rem_tm * 2u}, {10u, 9u}));
            q4_add_cb(prog, hi_crs, tt::CBIndex::c_0, (base_tm + 1u) * n_slots * Q4_TILE_BF16, Q4_TILE_BF16, tt::DataFormat::Float16_b);
            q4_add_cb(prog, lo_crs, tt::CBIndex::c_0, base_tm * n_slots * Q4_TILE_BF16, Q4_TILE_BF16, tt::DataFormat::Float16_b);
        } else {
            q4_add_cb(prog, crs, tt::CBIndex::c_0, cb_mt * n_slots * Q4_TILE_BF16, Q4_TILE_BF16, tt::DataFormat::Float16_b);
        }
        if (do_weight != 0u) {
            q4_add_cb(prog, crs, tt::CBIndex::c_1, cb_mt * n_slots * Q4_TILE_BF16, Q4_TILE_BF16, tt::DataFormat::Float16_b);
        }
        uint32_t cb_route_sz = (reuse_route != 0u) ? 64u : static_cast<uint32_t>(sizeof(BhRouteMeta));
        q4_add_cb(prog, crs, tt::CBIndex::c_2, cb_route_sz, cb_route_sz, tt::DataFormat::UInt32);
        q4_add_cb(prog, crs, tt::CBIndex::c_3, ((reuse_route != 0u) ? 64u : 32u) * Q4_TILE_BF16, Q4_TILE_BF16, tt::DataFormat::Float16_b);
        q4_add_cb(prog, crs, tt::CBIndex::c_4, 45056u, 45056u, tt::DataFormat::UInt32);
        q4_add_cb(prog, crs, tt::CBIndex::c_5, 64u, 64u, tt::DataFormat::UInt32);
        q4_add_cb(prog, crs, tt::CBIndex::c_6, 64u, 64u, tt::DataFormat::UInt32);
        q4_add_cb(prog, crs, tt::CBIndex::c_16, ((do_weight == 0u) ? 8u : 2u) * Q4_TILE_BF16, Q4_TILE_BF16, tt::DataFormat::Float16_b);
        q4_add_cb(prog, crs, tt::CBIndex::c_24, 2u * Q4_TILE_BF16, Q4_TILE_BF16, tt::DataFormat::Float16_b);
        uint32_t sender_sem = CreateSemaphore(prog, crs, 0u);
        uint32_t recv_sem = CreateSemaphore(prog, crs, 0u);
        uint32_t valid_sem = CreateSemaphore(prog, crs, 1u);
        std::vector<uint32_t> rct_s = {1u, do_weight, reuse_route};
        TensorAccessorArgs(*route_meta_buf).append_to(rct_s);
        TensorAccessorArgs(*down_in).append_to(rct_s);
        std::vector<uint32_t> rct_r = {2u, do_weight, reuse_route};
        TensorAccessorArgs(*route_meta_buf).append_to(rct_r);
        TensorAccessorArgs(*down_in).append_to(rct_r);
        std::vector<uint32_t> wct = {(do_weight == 0u) ? 1u : 0u};
        TensorAccessorArgs(*moe_out).append_to(wct);
        auto rd_s = CreateKernel(prog, q4_kpath("bh_qwen4/mm/moe_scatter_reduce.cpp"), sender_crs,
            DataMovementConfig{.processor = DataMovementProcessor::RISCV_0, .noc = NOC::NOC_0, .compile_args = rct_s});
        auto rd_r0 = CreateKernel(prog, q4_kpath("bh_qwen4/mm/moe_scatter_reduce.cpp"), q4_crs_from_vec(recv_n0),
            DataMovementConfig{.processor = DataMovementProcessor::RISCV_0, .noc = NOC::NOC_0, .compile_args = rct_r});
        auto rd_r1 = CreateKernel(prog, q4_kpath("bh_qwen4/mm/moe_scatter_reduce.cpp"), q4_crs_from_vec(recv_n1),
            DataMovementConfig{.processor = DataMovementProcessor::RISCV_1, .noc = NOC::NOC_1, .compile_args = rct_r});
        auto wr0 = CreateKernel(prog, q4_kpath("bh_qwen4/mm/writer_moe_scatter.cpp"), q4_crs_from_vec(c_n0),
            DataMovementConfig{.processor = DataMovementProcessor::RISCV_1, .noc = NOC::NOC_1, .compile_args = wct});
        auto wr1 = CreateKernel(prog, q4_kpath("bh_qwen4/mm/writer_moe_scatter.cpp"), q4_crs_from_vec(c_n1),
            DataMovementConfig{.processor = DataMovementProcessor::RISCV_0, .noc = NOC::NOC_0, .compile_args = wct});
        auto cp = CreateKernel(prog, q4_kpath("bh_qwen4/mm/compute_moe_scatter.cpp"), crs,
            ComputeConfig{.math_fidelity = MathFidelity::HiFi2, .compile_args = {do_weight}});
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
            uint32_t ci_stride = 1u;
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
            } else if (use_110_5s) {
                uint32_t s = cores[idx].y >> 1;
                uint32_t q = ((cores[idx].y & 1u) * 11u) + cores[idx].x;
                ci_start = q;
                ci_cnt = (q < 20u) ? 3u : 2u;
                ci_stride = 22u;
                tm_start = s * base_tm + std::min(s, rem_tm);
                tm_cnt = base_tm + ((s < rem_tm) ? 1u : 0u);
                core_chunk = tm_cnt;
            } else if (use_96) {
                if (idx < 96u) {
                    uint32_t q = idx / n_splits_m;
                    uint32_t s = idx % n_splits_m;
                    ci_start = q;
                    ci_cnt = use_96_6s ? 4u : 2u;
                    ci_stride = use_96_6s ? 16u : 32u;
                    tm_start = s * base_tm + std::min(s, rem_tm);
                    tm_cnt = base_tm + ((s < rem_tm) ? 1u : 0u);
                    core_chunk = cb_mt;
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
                static_cast<uint32_t>(down_in->address()),
                ci_start, ci_cnt, tm_start, tm_cnt, mt, has_shared, core_chunk,
                ax0, ay0, ax1, ay1, n_dests_a,
                bx0, by0, bx1, by1, n_dests_b,
                static_cast<uint32_t>(s_phys.x),
                static_cast<uint32_t>(s_phys.y),
                sender_sem, recv_sem, valid_sem, ci_stride
            };
            if (idx == 0u) SetRuntimeArgs(prog, rd_s, cores[idx], r_rt);
            else SetRuntimeArgs(prog, ((idx & 1u) != 0u) ? rd_r1 : rd_r0, cores[idx], r_rt);
            SetRuntimeArgs(prog, ((idx & 1u) != 0u) ? wr1 : wr0, cores[idx], {
                static_cast<uint32_t>(moe_out->address()),
                ci_start, ci_cnt, tm_start, tm_cnt, ci_stride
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
        uint32_t mt,
        uint32_t cs_tile_off = 0u,
        uint32_t raw_tile_off = 0u,
        uint32_t is_tree = 0u
    ) {
        uint32_t fast_shift = (mt > 1u) ? 1u : ((is_tree == 2u) ? 2u : 0u);
        Program prog = CreateProgram(*dev);
        auto [nc, all_cores, g1, g2, w1, w2] = split_work_to_cores(grid_size, 256u);
        (void)nc;
        q4_add_cb(prog, all_cores, tt::CBIndex::c_0, 8u * Q4_TILE_BF16, Q4_TILE_BF16, tt::DataFormat::Float16_b);
        q4_add_cb(prog, all_cores, tt::CBIndex::c_1, 4u * Q4_TILE_BF16, Q4_TILE_BF16, tt::DataFormat::Float16_b);
        q4_add_cb(prog, all_cores, tt::CBIndex::c_2, (fast_shift != 0u) ? 64u : sizeof(BhCtrlHeader), (fast_shift != 0u) ? 64u : sizeof(BhCtrlHeader), tt::DataFormat::UInt32);
        q4_add_cb(prog, all_cores, tt::CBIndex::c_3, Q4_TILE_BF16, Q4_TILE_BF16, tt::DataFormat::Float16_b);
        q4_add_cb(prog, all_cores, tt::CBIndex::c_4, (fast_shift == 1u ? 2u : 1u) * Q4_TILE_BF16, Q4_TILE_BF16, tt::DataFormat::Float16_b);
        q4_add_cb(prog, all_cores, tt::CBIndex::c_5, (fast_shift == 1u ? 1u : mt) * Q4_TILE_BF16, Q4_TILE_BF16, tt::DataFormat::Float16_b);
        q4_add_cb(prog, all_cores, tt::CBIndex::c_6, Q4_TILE_BF16, Q4_TILE_BF16, tt::DataFormat::Float16_b);
        if (fast_shift == 1u) {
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
                        off, wpc, mt, cs_tile_off, raw_tile_off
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

    distributed::MeshWorkload wl_gdn_conv_commit_all(const SeqState& sq) {
        uint32_t total_tiles = n_gdn_layers * 256u;
        Program prog = CreateProgram(*dev);
        auto [nc, all_cores, g1, g2, w1, w2] = split_work_to_cores(grid_size, total_tiles);
        (void)nc;
        q4_add_cb(prog, all_cores, tt::CBIndex::c_0, sizeof(BhCtrlHeader), sizeof(BhCtrlHeader), tt::DataFormat::UInt32);
        q4_add_cb(prog, all_cores, tt::CBIndex::c_1, 8u * Q4_TILE_BF16, Q4_TILE_BF16, tt::DataFormat::Float16_b);
        q4_add_cb(prog, all_cores, tt::CBIndex::c_2, 8u * Q4_TILE_BF16, Q4_TILE_BF16, tt::DataFormat::Float16_b);
        q4_add_cb(prog, all_cores, tt::CBIndex::c_3, 8u * Q4_TILE_BF16, Q4_TILE_BF16, tt::DataFormat::Float16_b);
        std::vector<uint32_t> rct = {4u};
        TensorAccessorArgs(*ctrl_buf).append_to(rct);
        TensorAccessorArgs(*sq.gdn_raw_tree_all).append_to(rct);
        TensorAccessorArgs(*sq.gdn_conv_state_all).append_to(rct);
        auto rd = CreateKernel(prog, q4_kpath("bh_qwen4/ops/reader_gdn.cpp"), all_cores,
            DataMovementConfig{.processor = DataMovementProcessor::RISCV_0, .noc = NOC::NOC_0, .compile_args = rct});
        uint32_t off = 0u;
        for (const auto& [ranges, wpc] : {std::make_pair(g1, w1), std::make_pair(g2, w2)}) {
            if (!wpc) continue;
            for (const auto& r : ranges.ranges()) {
                for (const auto& c : r) {
                    SetRuntimeArgs(prog, rd, c, {
                        static_cast<uint32_t>(ctrl_buf->address()),
                        static_cast<uint32_t>(sq.gdn_raw_tree_all->address()),
                        static_cast<uint32_t>(sq.gdn_conv_state_all->address()),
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

    distributed::MeshWorkload wl_gdn_ab_prep(
        const std::shared_ptr<distributed::MeshBuffer>& a_in,
        const std::shared_ptr<distributed::MeshBuffer>& b_in,
        const std::shared_ptr<distributed::MeshBuffer>& g_out,
        const std::shared_ptr<distributed::MeshBuffer>& b_out,
        const LayerWeights& lw,
        uint32_t mt
    ) {
        Program prog = CreateProgram(*dev);
        auto [nc, crs, g1, g2, w1, w2] = split_work_to_cores(grid_size, mt);
        (void)nc;
        q4_add_cb(prog, crs, tt::CBIndex::c_0, 2u * Q4_TILE_BF16, Q4_TILE_BF16, tt::DataFormat::Float16_b);
        q4_add_cb(prog, crs, tt::CBIndex::c_1, 2u * Q4_TILE_BF16, Q4_TILE_BF16, tt::DataFormat::Float16_b);
        q4_add_cb(prog, crs, tt::CBIndex::c_2, Q4_TILE_BF16, Q4_TILE_BF16, tt::DataFormat::Float16_b);
        q4_add_cb(prog, crs, tt::CBIndex::c_3, Q4_TILE_BF16, Q4_TILE_BF16, tt::DataFormat::Float16_b);
        q4_add_cb(prog, crs, tt::CBIndex::c_16, 2u * Q4_TILE_BF16, Q4_TILE_BF16, tt::DataFormat::Float16_b);
        q4_add_cb(prog, crs, tt::CBIndex::c_17, 2u * Q4_TILE_BF16, Q4_TILE_BF16, tt::DataFormat::Float16_b);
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
        uint32_t off = 0u;
        for (const auto& [ranges, wpc] : {std::make_pair(g1, w1), std::make_pair(g2, w2)}) {
            if (!wpc) continue;
            for (const auto& r : ranges.ranges()) {
                for (const auto& c : r) {
                    SetRuntimeArgs(prog, rd, c, {
                        static_cast<uint32_t>(a_in->address()),
                        static_cast<uint32_t>(b_in->address()),
                        static_cast<uint32_t>(lw.gdn_ssm_a.buf->address()),
                        static_cast<uint32_t>(lw.gdn_ssm_dt.buf->address()),
                        off, wpc
                    });
                    SetRuntimeArgs(prog, wr, c, {
                        static_cast<uint32_t>(g_out->address()),
                        static_cast<uint32_t>(b_out->address()),
                        off, wpc
                    });
                    SetRuntimeArgs(prog, cp, c, {wpc});
                    off += wpc;
                }
            }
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
        const std::shared_ptr<distributed::MeshBuffer>& ts_buf,
        const std::shared_ptr<distributed::MeshBuffer>& attn_out,
        uint32_t m_tokens_rt,
        uint32_t tree_mode,
        uint32_t gdn_gi,
        const std::shared_ptr<distributed::MeshBuffer>& conv_cs = nullptr,
        uint32_t conv_raw_off = 0u
    ) {
        bool use_mk = (tree_mode == 0u && m_tokens_rt >= 128u && gdn_wy_masks_buf && grid_size.x * grid_size.y >= 96u);
        if (const char* menv = std::getenv("RAD_TT_GDN_MK"); menv && menv[0] == '0') {
            use_mk = false;
        }
        if (use_mk) {
            Program prog = CreateProgram(*dev);
            std::vector<CoreCoord> keep_cores, mk0_cores, mk1_cores, all_mk_cores, all_cores_v;
            keep_cores.reserve(32u);
            mk0_cores.reserve(32u);
            mk1_cores.reserve(32u);
            all_mk_cores.reserve(64u);
            all_cores_v.reserve(96u);
            for (uint32_t vh = 0u; vh < 32u; ++vh) {
                CoreCoord kc{vh % grid_size.x, vh / grid_size.x};
                uint32_t i0 = 32u + vh;
                uint32_t i1 = 64u + vh;
                CoreCoord m0c{i0 % grid_size.x, i0 / grid_size.x};
                CoreCoord m1c{i1 % grid_size.x, i1 / grid_size.x};
                keep_cores.push_back(kc);
                mk0_cores.push_back(m0c);
                mk1_cores.push_back(m1c);
                all_mk_cores.push_back(m0c);
                all_mk_cores.push_back(m1c);
                all_cores_v.push_back(kc);
                all_cores_v.push_back(m0c);
                all_cores_v.push_back(m1c);
            }
            CoreRangeSet keep_crs = q4_crs_from_vec(keep_cores);
            CoreRangeSet mk_crs = q4_crs_from_vec(all_mk_cores);
            CoreRangeSet all_crs = q4_crs_from_vec(all_cores_v);

            q4_add_cb(prog, mk_crs, tt::CBIndex::c_1, 16u * Q4_TILE_BF16, Q4_TILE_BF16, tt::DataFormat::Float16_b);
            q4_add_cb(prog, mk_crs, tt::CBIndex::c_2, 4u * Q4_TILE_BF16, Q4_TILE_BF16, tt::DataFormat::Float16_b);
            q4_add_cb(prog, mk_crs, tt::CBIndex::c_3, 8u * Q4_TILE_BF16, Q4_TILE_BF16, tt::DataFormat::Float16_b);
            q4_add_cb(prog, mk_crs, tt::CBIndex::c_5, 5u * Q4_TILE_BF16, Q4_TILE_BF16, tt::DataFormat::Float16_b);
            q4_add_cb(prog, mk_crs, tt::CBIndex::c_7, Q4_TILE_BF16, Q4_TILE_BF16, tt::DataFormat::Float16_b);
            q4_add_cb(prog, mk_crs, tt::CBIndex::c_9, 10u * Q4_TILE_BF16, Q4_TILE_BF16, tt::DataFormat::Float16_b);
            q4_add_cb(prog, mk_crs, tt::CBIndex::c_10, 2u * Q4_TILE_BF16, Q4_TILE_BF16, tt::DataFormat::Float16_b);
            q4_add_cb(prog, mk_crs, tt::CBIndex::c_11, 64u, 64u, tt::DataFormat::UInt32);
            q4_add_cb(prog, mk_crs, tt::CBIndex::c_12, 2u * Q4_TILE_BF16, Q4_TILE_BF16, tt::DataFormat::Float16_b);
            q4_add_cb(prog, mk_crs, tt::CBIndex::c_16, 36u * Q4_TILE_BF16, Q4_TILE_BF16, tt::DataFormat::Float16_b);
            q4_add_cb(prog, mk_crs, tt::CBIndex::c_17, 2u * Q4_TILE_BF16, Q4_TILE_BF16, tt::DataFormat::Float16_b);
            q4_add_cb(prog, mk_crs, tt::CBIndex::c_18, 2u * Q4_TILE_BF16, Q4_TILE_BF16, tt::DataFormat::Float16_b);
            q4_add_cb(prog, mk_crs, tt::CBIndex::c_19, 2u * Q4_TILE_BF16, Q4_TILE_BF16, tt::DataFormat::Float16_b);
            q4_add_cb(prog, mk_crs, tt::CBIndex::c_21, 4u * Q4_TILE_BF16, Q4_TILE_BF16, tt::DataFormat::Float16_b);
            q4_add_cb(prog, mk_crs, tt::CBIndex::c_22, 4u * Q4_TILE_BF16, Q4_TILE_BF16, tt::DataFormat::Float16_b);
            q4_add_cb(prog, mk_crs, tt::CBIndex::c_29, 4u * Q4_TILE_BF16, Q4_TILE_BF16, tt::DataFormat::Float16_b);
            q4_add_cb(prog, mk_crs, tt::CBIndex::c_30, 2u * Q4_TILE_BF16, Q4_TILE_BF16, tt::DataFormat::Float16_b);
            q4_add_cb(prog, mk_crs, tt::CBIndex::c_31, 2u * Q4_TILE_BF16, Q4_TILE_BF16, tt::DataFormat::Float16_b);

            q4_add_cb(prog, keep_crs, tt::CBIndex::c_0, 4u * Q4_TILE_BF16, Q4_TILE_BF16, tt::DataFormat::Float16_b);
            q4_add_cb(prog, keep_crs, tt::CBIndex::c_1, 36u * Q4_TILE_BF16, Q4_TILE_BF16, tt::DataFormat::Float16_b);
            q4_add_cb(prog, keep_crs, tt::CBIndex::c_2, 36u * Q4_TILE_BF16, Q4_TILE_BF16, tt::DataFormat::Float16_b);
            q4_add_cb(prog, keep_crs, tt::CBIndex::c_3, 16u * Q4_TILE_BF16, Q4_TILE_BF16, tt::DataFormat::Float16_b);
            q4_add_cb(prog, keep_crs, tt::CBIndex::c_6, 4u * Q4_TILE_BF16, Q4_TILE_BF16, tt::DataFormat::Float16_b);
            q4_add_cb(prog, keep_crs, tt::CBIndex::c_8, Q4_TILE_BF16, Q4_TILE_BF16, tt::DataFormat::Float16_b);
            q4_add_cb(prog, keep_crs, tt::CBIndex::c_11, 64u, 64u, tt::DataFormat::UInt32);
            q4_add_cb(prog, keep_crs, tt::CBIndex::c_16, 8u * Q4_TILE_BF16, Q4_TILE_BF16, tt::DataFormat::Float16_b);
            q4_add_cb(prog, keep_crs, tt::CBIndex::c_17, 2u * Q4_TILE_BF16, Q4_TILE_BF16, tt::DataFormat::Float16_b);
            q4_add_cb(prog, keep_crs, tt::CBIndex::c_19, 2u * Q4_TILE_BF16, Q4_TILE_BF16, tt::DataFormat::Float16_b);
            q4_add_cb(prog, keep_crs, tt::CBIndex::c_20, 4u * Q4_TILE_BF16, Q4_TILE_BF16, tt::DataFormat::Float16_b);
            q4_add_cb(prog, keep_crs, tt::CBIndex::c_24, 16u * Q4_TILE_BF16, Q4_TILE_BF16, tt::DataFormat::Float16_b);
            q4_add_cb(prog, keep_crs, tt::CBIndex::c_25, 16u * Q4_TILE_BF16, Q4_TILE_BF16, tt::DataFormat::Float16_b);
            q4_add_cb(prog, keep_crs, tt::CBIndex::c_26, 4u * Q4_TILE_BF16, Q4_TILE_BF16, tt::DataFormat::Float16_b);
            q4_add_cb(prog, keep_crs, tt::CBIndex::c_27, 4u * Q4_TILE_BF16, Q4_TILE_BF16, tt::DataFormat::Float16_b);
            q4_add_cb(prog, keep_crs, tt::CBIndex::c_28, 4u * Q4_TILE_BF16, Q4_TILE_BF16, tt::DataFormat::Float16_b);
            q4_add_cb(prog, keep_crs, tt::CBIndex::c_29, 4u * Q4_TILE_BF16, Q4_TILE_BF16, tt::DataFormat::Float16_b);

            uint32_t rdy_sem = CreateSemaphore(prog, all_crs, 0u);
            uint32_t arr0_sem = CreateSemaphore(prog, all_crs, 0u);
            uint32_t arr1_sem = CreateSemaphore(prog, all_crs, 0u);

            std::vector<uint32_t> mk_rct = {7u};
            TensorAccessorArgs(*ctrl_buf).append_to(mk_rct);
            TensorAccessorArgs(*qkv).append_to(mk_rct);
            TensorAccessorArgs(*a).append_to(mk_rct);
            TensorAccessorArgs(*b).append_to(mk_rct);
            TensorAccessorArgs(*gdn_wy_masks_buf).append_to(mk_rct);
            std::vector<uint32_t> kp_rct = {8u};
            TensorAccessorArgs(*ctrl_buf).append_to(kp_rct);
            TensorAccessorArgs(*z).append_to(kp_rct);
            TensorAccessorArgs(*lw.gdn_ssm_norm.buf).append_to(kp_rct);
            TensorAccessorArgs(*ss).append_to(kp_rct);
            std::vector<uint32_t> kp_wct = {8u};
            TensorAccessorArgs(*ss).append_to(kp_wct);
            TensorAccessorArgs(*attn_out).append_to(kp_wct);

            auto mk_rd = CreateKernel(prog, q4_kpath("bh_qwen4/ops/reader_gdn.cpp"), mk_crs,
                DataMovementConfig{.processor = DataMovementProcessor::RISCV_0, .noc = NOC::NOC_0, .compile_args = mk_rct});
            auto mk_wr = CreateKernel(prog, q4_kpath("bh_qwen4/ops/writer_gdn.cpp"), mk_crs,
                DataMovementConfig{.processor = DataMovementProcessor::RISCV_1, .noc = NOC::NOC_1, .compile_args = {7u}});
            auto mk_cp = CreateKernel(prog, q4_kpath("bh_qwen4/ops/compute_gdn.cpp"), mk_crs,
                ComputeConfig{.math_fidelity = MathFidelity::LoFi, .compile_args = {7u}, .opt_level = std::getenv("TT_METAL_WATCHER") ? KernelBuildOptLevel::O2 : KernelBuildOptLevel::O3});

            auto kp_rd = CreateKernel(prog, q4_kpath("bh_qwen4/ops/reader_gdn.cpp"), keep_crs,
                DataMovementConfig{.processor = DataMovementProcessor::RISCV_0, .noc = NOC::NOC_0, .compile_args = kp_rct});
            auto kp_wr = CreateKernel(prog, q4_kpath("bh_qwen4/ops/writer_gdn.cpp"), keep_crs,
                DataMovementConfig{.processor = DataMovementProcessor::RISCV_1, .noc = NOC::NOC_1, .compile_args = kp_wct});
            auto kp_cp = CreateKernel(prog, q4_kpath("bh_qwen4/ops/compute_gdn.cpp"), keep_crs,
                ComputeConfig{.math_fidelity = MathFidelity::LoFi, .compile_args = {8u}, .opt_level = std::getenv("TT_METAL_WATCHER") ? KernelBuildOptLevel::O2 : KernelBuildOptLevel::O3});

            uint32_t sync_addr = static_cast<uint32_t>(sync_l1_buf->address());
            uint32_t ssm_tile_off = gdn_gi * 512u;
            for (uint32_t vh = 0u; vh < 32u; ++vh) {
                CoreCoord kp_phys = dev->worker_core_from_logical_core(keep_cores[vh]);
                CoreCoord m0_phys = dev->worker_core_from_logical_core(mk0_cores[vh]);
                CoreCoord m1_phys = dev->worker_core_from_logical_core(mk1_cores[vh]);

                SetRuntimeArgs(prog, kp_rd, keep_cores[vh], {
                    static_cast<uint32_t>(ctrl_buf->address()),
                    static_cast<uint32_t>(z->address()),
                    static_cast<uint32_t>(lw.gdn_ssm_norm.buf->address()),
                    static_cast<uint32_t>(ss->address()),
                    vh, m_tokens_rt, ssm_tile_off,
                    static_cast<uint32_t>(m0_phys.x), static_cast<uint32_t>(m0_phys.y),
                    static_cast<uint32_t>(m1_phys.x), static_cast<uint32_t>(m1_phys.y),
                    sync_addr, rdy_sem, arr0_sem, arr1_sem
                });
                SetRuntimeArgs(prog, kp_wr, keep_cores[vh], {
                    static_cast<uint32_t>(ss->address()),
                    static_cast<uint32_t>(attn_out->address()),
                    vh, m_tokens_rt, ssm_tile_off
                });
                SetRuntimeArgs(prog, kp_cp, keep_cores[vh], {m_tokens_rt});

                SetRuntimeArgs(prog, mk_rd, mk0_cores[vh], {
                    static_cast<uint32_t>(ctrl_buf->address()),
                    static_cast<uint32_t>(qkv->address()),
                    static_cast<uint32_t>(a->address()),
                    static_cast<uint32_t>(b->address()),
                    static_cast<uint32_t>(gdn_wy_masks_buf->address()),
                    vh, m_tokens_rt, 0u
                });
                SetRuntimeArgs(prog, mk_wr, mk0_cores[vh], {
                    static_cast<uint32_t>(kp_phys.x), static_cast<uint32_t>(kp_phys.y),
                    sync_addr, m_tokens_rt, 0u, rdy_sem, arr0_sem
                });
                SetRuntimeArgs(prog, mk_cp, mk0_cores[vh], {m_tokens_rt, 0u});

                SetRuntimeArgs(prog, mk_rd, mk1_cores[vh], {
                    static_cast<uint32_t>(ctrl_buf->address()),
                    static_cast<uint32_t>(qkv->address()),
                    static_cast<uint32_t>(a->address()),
                    static_cast<uint32_t>(b->address()),
                    static_cast<uint32_t>(gdn_wy_masks_buf->address()),
                    vh, m_tokens_rt, 1u
                });
                SetRuntimeArgs(prog, mk_wr, mk1_cores[vh], {
                    static_cast<uint32_t>(kp_phys.x), static_cast<uint32_t>(kp_phys.y),
                    sync_addr, m_tokens_rt, 1u, rdy_sem, arr1_sem
                });
                SetRuntimeArgs(prog, mk_cp, mk1_cores[vh], {m_tokens_rt, 1u});
            }
            distributed::MeshWorkload wl;
            wl.add_program(dev_range, std::move(prog));
            return wl;
        }
        Program prog = CreateProgram(*dev);
        std::vector<CoreCoord> cores;
        for (uint32_t vh = 0u; vh < 32u; ++vh) {
            cores.push_back(CoreCoord{vh % grid_size.x, vh / grid_size.x});
        }
        CoreRangeSet crs = q4_crs_from_vec(cores);
        {
            uint32_t qk_t = (tree_mode == 0u) ? 16u : 8u;
            uint32_t ab_t = (tree_mode == 0u) ? 8u : 4u;
            uint32_t ctrl_sz = (tree_mode == 1u || tree_mode == 3u) ? 1024u : 64u;
            q4_add_cb(prog, crs, tt::CBIndex::c_0, 4u * Q4_TILE_BF16, Q4_TILE_BF16, tt::DataFormat::Float16_b);
            q4_add_cb(prog, crs, tt::CBIndex::c_1, qk_t * Q4_TILE_BF16, Q4_TILE_BF16, tt::DataFormat::Float16_b);
            q4_add_cb(prog, crs, tt::CBIndex::c_2, ab_t * Q4_TILE_BF16, Q4_TILE_BF16, tt::DataFormat::Float16_b);
            q4_add_cb(prog, crs, tt::CBIndex::c_3, qk_t * Q4_TILE_BF16, Q4_TILE_BF16, tt::DataFormat::Float16_b);
            if (tree_mode == 3u) {
                q4_add_cb(prog, crs, tt::CBIndex::c_4, 8u * Q4_TILE_BF16, Q4_TILE_BF16, tt::DataFormat::Float16_b);
                q4_add_cb(prog, crs, tt::CBIndex::c_13, 48u * Q4_TILE_BF16, Q4_TILE_BF16, tt::DataFormat::Float16_b);
                q4_add_cb(prog, crs, tt::CBIndex::c_14, 24u * Q4_TILE_BF16, Q4_TILE_BF16, tt::DataFormat::Float16_b);
                q4_add_cb(prog, crs, tt::CBIndex::c_23, 4u * Q4_TILE_BF16, Q4_TILE_BF16, tt::DataFormat::Float16_b);
            }
            q4_add_cb(prog, crs, tt::CBIndex::c_5, 5u * Q4_TILE_BF16, Q4_TILE_BF16, tt::DataFormat::Float16_b);
            q4_add_cb(prog, crs, tt::CBIndex::c_6, 4u * Q4_TILE_BF16, Q4_TILE_BF16, tt::DataFormat::Float16_b);
            q4_add_cb(prog, crs, tt::CBIndex::c_7, Q4_TILE_BF16, Q4_TILE_BF16, tt::DataFormat::Float16_b);
            q4_add_cb(prog, crs, tt::CBIndex::c_8, Q4_TILE_BF16, Q4_TILE_BF16, tt::DataFormat::Float16_b);
            q4_add_cb(prog, crs, tt::CBIndex::c_9, 10u * Q4_TILE_BF16, Q4_TILE_BF16, tt::DataFormat::Float16_b);
            q4_add_cb(prog, crs, tt::CBIndex::c_10, 2u * Q4_TILE_BF16, Q4_TILE_BF16, tt::DataFormat::Float16_b);
            q4_add_cb(prog, crs, tt::CBIndex::c_11, ctrl_sz, ctrl_sz, tt::DataFormat::UInt32);
            q4_add_cb(prog, crs, tt::CBIndex::c_12, 2u * Q4_TILE_BF16, Q4_TILE_BF16, tt::DataFormat::Float16_b);
            q4_add_cb(prog, crs, tt::CBIndex::c_15, 64u, 64u, tt::DataFormat::UInt32);
            q4_add_cb(prog, crs, tt::CBIndex::c_16, 8u * Q4_TILE_BF16, Q4_TILE_BF16, tt::DataFormat::Float16_b);
            q4_add_cb(prog, crs, tt::CBIndex::c_17, 2u * Q4_TILE_BF16, Q4_TILE_BF16, tt::DataFormat::Float16_b);
            q4_add_cb(prog, crs, tt::CBIndex::c_18, 2u * Q4_TILE_BF16, Q4_TILE_BF16, tt::DataFormat::Float16_b);
            q4_add_cb(prog, crs, tt::CBIndex::c_19, 2u * Q4_TILE_BF16, Q4_TILE_BF16, tt::DataFormat::Float16_b);
            q4_add_cb(prog, crs, tt::CBIndex::c_20, 4u * Q4_TILE_BF16, Q4_TILE_BF16, tt::DataFormat::Float16_b);
            q4_add_cb(prog, crs, tt::CBIndex::c_21, 8u * Q4_TILE_BF16, Q4_TILE_BF16, tt::DataFormat::Float16_b);
            q4_add_cb(prog, crs, tt::CBIndex::c_22, 4u * Q4_TILE_BF16, Q4_TILE_BF16, tt::DataFormat::Float16_b);
            q4_add_cb(prog, crs, tt::CBIndex::c_24, 16u * Q4_TILE_BF16, Q4_TILE_BF16, tt::DataFormat::Float16_b);
            q4_add_cb(prog, crs, tt::CBIndex::c_25, 16u * Q4_TILE_BF16, Q4_TILE_BF16, tt::DataFormat::Float16_b);
            q4_add_cb(prog, crs, tt::CBIndex::c_26, 4u * Q4_TILE_BF16, Q4_TILE_BF16, tt::DataFormat::Float16_b);
            q4_add_cb(prog, crs, tt::CBIndex::c_27, 8u * Q4_TILE_BF16, Q4_TILE_BF16, tt::DataFormat::Float16_b);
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
        const auto& rd_ts_buf = gdn_wy_masks_buf ? gdn_wy_masks_buf : ts_buf;
        TensorAccessorArgs(*ss).append_to(rct);
        TensorAccessorArgs(*rd_ts_buf).append_to(rct);
        if (tree_mode == 3u) {
            TensorAccessorArgs(*lw.gdn_conv_w.buf).append_to(rct);
            TensorAccessorArgs(*conv_cs).append_to(rct);
        }
        uint32_t wr_tm = (tree_mode == 3u) ? 1u : tree_mode;
        std::vector<uint32_t> wct = {1u, wr_tm};
        TensorAccessorArgs(*ctrl_buf).append_to(wct);
        TensorAccessorArgs(*ss).append_to(wct);
        TensorAccessorArgs(*ts_buf).append_to(wct);
        TensorAccessorArgs(*attn_out).append_to(wct);
        auto rd = CreateKernel(prog, q4_kpath("bh_qwen4/ops/reader_gdn.cpp"), crs,
            DataMovementConfig{.processor = DataMovementProcessor::RISCV_0, .noc = NOC::NOC_0, .compile_args = rct});
        auto wr = CreateKernel(prog, q4_kpath("bh_qwen4/ops/writer_gdn.cpp"), crs,
            DataMovementConfig{.processor = DataMovementProcessor::RISCV_1, .noc = NOC::NOC_1, .compile_args = wct});
        auto cp = CreateKernel(prog, q4_kpath("bh_qwen4/ops/compute_gdn.cpp"), crs,
            ComputeConfig{.math_fidelity = (tree_mode == 0u && m_tokens_rt > 128u) ? MathFidelity::LoFi : MathFidelity::HiFi2, .compile_args = {1u, tree_mode}, .opt_level = std::getenv("TT_METAL_WATCHER") ? KernelBuildOptLevel::O2 : KernelBuildOptLevel::O3});
        uint32_t sync_addr = static_cast<uint32_t>(sync_l1_buf->address());
        uint32_t ssm_tile_off = gdn_gi * 512u;
        uint32_t uk_tile_off = gdn_gi * 256u;
        uint32_t a_tile_off = (tree_mode != 0u) ? gdn_gi : 0u;
        uint32_t ts_tile_off = ((tree_mode == 1u || tree_mode == 3u) && ts_buf != gdn_tree_states_buf) ? (gdn_gi * 32u * 512u) : 0u;
        uint32_t cs_tile_off = gdn_gi * 256u;
        for (uint32_t vh = 0u; vh < 32u; ++vh) {
            std::vector<uint32_t> r_rt = {
                static_cast<uint32_t>(ctrl_buf->address()),
                static_cast<uint32_t>(qkv->address()),
                static_cast<uint32_t>(z->address()),
                static_cast<uint32_t>(a->address()),
                static_cast<uint32_t>(b->address()),
                static_cast<uint32_t>(lw.gdn_ssm_a.buf->address()),
                static_cast<uint32_t>(lw.gdn_ssm_dt.buf->address()),
                static_cast<uint32_t>(lw.gdn_ssm_norm.buf->address()),
                static_cast<uint32_t>(ss->address()),
                static_cast<uint32_t>(rd_ts_buf->address()),
                vh, m_tokens_rt, sync_addr, ssm_tile_off, a_tile_off, ts_tile_off
            };
            if (tree_mode == 3u) {
                r_rt.push_back(static_cast<uint32_t>(lw.gdn_conv_w.buf->address()));
                r_rt.push_back(static_cast<uint32_t>(conv_cs->address()));
                r_rt.push_back(cs_tile_off);
                r_rt.push_back(conv_raw_off);
            }
            SetRuntimeArgs(prog, rd, cores[vh], r_rt);
            SetRuntimeArgs(prog, wr, cores[vh], {
                static_cast<uint32_t>(ctrl_buf->address()),
                static_cast<uint32_t>(ss->address()),
                static_cast<uint32_t>(ts_buf->address()),
                static_cast<uint32_t>(attn_out->address()),
                vh, m_tokens_rt, ssm_tile_off, uk_tile_off, ts_tile_off
            });
            SetRuntimeArgs(prog, cp, cores[vh], {m_tokens_rt, sync_addr});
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
        q4_add_cb(prog, crs, tt::CBIndex::c_15, 64u, 64u, tt::DataFormat::UInt32);
        q4_add_cb(prog, crs, tt::CBIndex::c_16, 8u * Q4_TILE_BF16, Q4_TILE_BF16, tt::DataFormat::Float16_b);
        q4_add_cb(prog, crs, tt::CBIndex::c_17, Q4_TILE_BF16, Q4_TILE_BF16, tt::DataFormat::Float16_b);
        q4_add_cb(prog, crs, tt::CBIndex::c_18, Q4_TILE_BF16, Q4_TILE_BF16, tt::DataFormat::Float16_b);
        q4_add_cb(prog, crs, tt::CBIndex::c_19, Q4_TILE_BF16, Q4_TILE_BF16, tt::DataFormat::Float16_b);
        q4_add_cb(prog, crs, tt::CBIndex::c_21, 8u * Q4_TILE_BF16, Q4_TILE_BF16, tt::DataFormat::Float16_b);
        q4_add_cb(prog, crs, tt::CBIndex::c_22, 4u * Q4_TILE_BF16, Q4_TILE_BF16, tt::DataFormat::Float16_b);
        q4_add_cb(prog, crs, tt::CBIndex::c_24, 16u * Q4_TILE_BF16, Q4_TILE_BF16, tt::DataFormat::Float16_b);
        q4_add_cb(prog, crs, tt::CBIndex::c_26, 4u * Q4_TILE_BF16, Q4_TILE_BF16, tt::DataFormat::Float16_b);
        q4_add_cb(prog, crs, tt::CBIndex::c_27, 8u * Q4_TILE_BF16, Q4_TILE_BF16, tt::DataFormat::Float16_b);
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
        TensorAccessorArgs(*ctrl_buf).append_to(wct);
        TensorAccessorArgs(*sq.gdn_ssm_state[li]).append_to(wct);
        auto rd = CreateKernel(prog, q4_kpath("bh_qwen4/ops/reader_gdn.cpp"), crs,
            DataMovementConfig{.processor = DataMovementProcessor::RISCV_0, .noc = NOC::NOC_0, .compile_args = rct});
        auto wr = CreateKernel(prog, q4_kpath("bh_qwen4/ops/writer_gdn.cpp"), crs,
            DataMovementConfig{.processor = DataMovementProcessor::RISCV_1, .noc = NOC::NOC_1, .compile_args = wct});
        auto cp = CreateKernel(prog, q4_kpath("bh_qwen4/ops/compute_gdn.cpp"), crs,
            ComputeConfig{.math_fidelity = MathFidelity::HiFi2, .compile_args = {2u}});
        uint32_t gdn_gi = (li >= 0 && li < static_cast<int>(layer_gdn_idx.size()) && layer_gdn_idx[li] >= 0)
            ? static_cast<uint32_t>(layer_gdn_idx[li])
            : 0u;
        uint32_t gdn_off = gdn_gi * 256u;
        uint32_t ssm_off = gdn_gi * 512u;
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
                vh, vh * 8u, 8u, n_acc_rt, gdn_off, gdn_off, ssm_off, gdn_gi
            });
            SetRuntimeArgs(prog, wr, cores[vh], {static_cast<uint32_t>(ctrl_buf->address()), static_cast<uint32_t>(sq.gdn_ssm_state[li]->address()), vh, ssm_off});
            SetRuntimeArgs(prog, cp, cores[vh], {n_acc_rt});
        }
        distributed::MeshWorkload wl;
        wl.add_program(dev_range, std::move(prog));
        return wl;
    }

    distributed::MeshWorkload wl_gdn_commit_fast_all(const SeqState& sq) {
        uint32_t total_heads = n_gdn_layers * 32u;
        Program prog = CreateProgram(*dev);
        auto [nc, all_cores, g1, g2, w1, w2] = split_work_to_cores(grid_size, total_heads);
        (void)nc;
        uint32_t adt_bytes = n_gdn_layers * 256u;
        q4_add_cb(prog, all_cores, tt::CBIndex::c_0, 32u * Q4_TILE_BF16, Q4_TILE_BF16, tt::DataFormat::Float16_b);
        q4_add_cb(prog, all_cores, tt::CBIndex::c_2, 8u * Q4_TILE_BF16, Q4_TILE_BF16, tt::DataFormat::Float16_b);
        q4_add_cb(prog, all_cores, tt::CBIndex::c_3, 8u * Q4_TILE_BF16, Q4_TILE_BF16, tt::DataFormat::Float16_b);
        q4_add_cb(prog, all_cores, tt::CBIndex::c_5, 10u * Q4_TILE_BF16, Q4_TILE_BF16, tt::DataFormat::Float16_b);
        q4_add_cb(prog, all_cores, tt::CBIndex::c_11, 256u, 256u, tt::DataFormat::UInt32);
        q4_add_cb(prog, all_cores, tt::CBIndex::c_12, Q4_TILE_BF16, Q4_TILE_BF16, tt::DataFormat::Float16_b);
        q4_add_cb(prog, all_cores, tt::CBIndex::c_13, adt_bytes, adt_bytes, tt::DataFormat::UInt32);
        q4_add_cb(prog, all_cores, tt::CBIndex::c_16, 8u * Q4_TILE_BF16, Q4_TILE_BF16, tt::DataFormat::Float16_b);
        q4_add_cb(prog, all_cores, tt::CBIndex::c_21, 8u * Q4_TILE_BF16, Q4_TILE_BF16, tt::DataFormat::Float16_b);
        q4_add_cb(prog, all_cores, tt::CBIndex::c_26, 4u * Q4_TILE_BF16, Q4_TILE_BF16, tt::DataFormat::Float16_b);
        q4_add_cb(prog, all_cores, tt::CBIndex::c_27, 8u * Q4_TILE_BF16, Q4_TILE_BF16, tt::DataFormat::Float16_b);
        q4_add_cb(prog, all_cores, tt::CBIndex::c_29, 4u * Q4_TILE_BF16, Q4_TILE_BF16, tt::DataFormat::Float16_b);
        std::vector<uint32_t> rct = {5u};
        TensorAccessorArgs(*ctrl_buf).append_to(rct);
        TensorAccessorArgs(*sq.gdn_ssm_state_all).append_to(rct);
        TensorAccessorArgs(*sq.gdn_uk_tree_all).append_to(rct);
        TensorAccessorArgs(*sq.gdn_a_tree_all).append_to(rct);
        TensorAccessorArgs(*gdn_adt_table_buf).append_to(rct);
        std::vector<uint32_t> wct = {5u};
        TensorAccessorArgs(*sq.gdn_ssm_state_all).append_to(wct);
        auto rd = CreateKernel(prog, q4_kpath("bh_qwen4/ops/reader_gdn.cpp"), all_cores,
            DataMovementConfig{.processor = DataMovementProcessor::RISCV_0, .noc = NOC::NOC_0, .compile_args = rct});
        auto wr = CreateKernel(prog, q4_kpath("bh_qwen4/ops/writer_gdn.cpp"), all_cores,
            DataMovementConfig{.processor = DataMovementProcessor::RISCV_1, .noc = NOC::NOC_1, .compile_args = wct});
        auto cp = CreateKernel(prog, q4_kpath("bh_qwen4/ops/compute_gdn.cpp"), all_cores,
            ComputeConfig{.math_fidelity = MathFidelity::HiFi2, .compile_args = {5u}});
        uint32_t off = 0u;
        for (const auto& [ranges, wpc] : {std::make_pair(g1, w1), std::make_pair(g2, w2)}) {
            if (!wpc) continue;
            for (const auto& r : ranges.ranges()) {
                for (const auto& c : r) {
                    SetRuntimeArgs(prog, rd, c, {
                        static_cast<uint32_t>(ctrl_buf->address()),
                        static_cast<uint32_t>(sq.gdn_ssm_state_all->address()),
                        static_cast<uint32_t>(sq.gdn_uk_tree_all->address()),
                        static_cast<uint32_t>(sq.gdn_a_tree_all->address()),
                        static_cast<uint32_t>(gdn_adt_table_buf->address()),
                        off, wpc
                    });
                    SetRuntimeArgs(prog, wr, c, {
                        static_cast<uint32_t>(sq.gdn_ssm_state_all->address()),
                        off, wpc
                    });
                    SetRuntimeArgs(prog, cp, c, {wpc});
                    off += wpc;
                }
            }
        }
        distributed::MeshWorkload wl;
        wl.add_program(dev_range, std::move(prog));
        return wl;
    }

    distributed::MeshWorkload wl_gdn_commit_tree_copy_all(const SeqState& sq) {
        uint32_t total_heads = n_gdn_layers * 32u;
        Program prog = CreateProgram(*dev);
        auto [nc, all_cores, g1, g2, w1, w2] = split_work_to_cores(grid_size, total_heads);
        (void)nc;
        q4_add_cb(prog, all_cores, tt::CBIndex::c_0, sizeof(BhCtrlHeader), sizeof(BhCtrlHeader), tt::DataFormat::UInt32);
        q4_add_cb(prog, all_cores, tt::CBIndex::c_1, 8u * Q4_TILE_BF16, Q4_TILE_BF16, tt::DataFormat::Float16_b);
        std::vector<uint32_t> rct = {6u};
        TensorAccessorArgs(*ctrl_buf).append_to(rct);
        TensorAccessorArgs(*sq.gdn_tree_states_all).append_to(rct);
        TensorAccessorArgs(*sq.gdn_ssm_state_all).append_to(rct);
        auto rd = CreateKernel(prog, q4_kpath("bh_qwen4/ops/reader_gdn.cpp"), all_cores,
            DataMovementConfig{.processor = DataMovementProcessor::RISCV_0, .noc = NOC::NOC_0, .compile_args = rct});
        uint32_t off = 0u;
        for (const auto& [ranges, wpc] : {std::make_pair(g1, w1), std::make_pair(g2, w2)}) {
            if (!wpc) continue;
            for (const auto& r : ranges.ranges()) {
                for (const auto& c : r) {
                    SetRuntimeArgs(prog, rd, c, {
                        static_cast<uint32_t>(ctrl_buf->address()),
                        static_cast<uint32_t>(sq.gdn_tree_states_all->address()),
                        static_cast<uint32_t>(sq.gdn_ssm_state_all->address()),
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

    distributed::MeshWorkload wl_gqa(
        const LayerWeights& lw,
        const SeqState& sq,
        const std::shared_ptr<distributed::MeshBuffer>& qf_in,
        const std::shared_ptr<distributed::MeshBuffer>& kr_in,
        const std::shared_ptr<distributed::MeshBuffer>& vr_in,
        const std::shared_ptr<distributed::MeshBuffer>& attn_out,
        int li,
        uint32_t mt_rt,
        uint32_t n_past_blks_rt
    ) {
        Program prog = CreateProgram(*dev);
        uint32_t nh = static_cast<uint32_t>(n_head);
        uint32_t nkh = static_cast<uint32_t>(n_head_kv);
        uint32_t q_per_kv = (nkh > 0u) ? (nh / nkh) : 1u;
        bool use_mcast = (q_per_kv > 1u && nkh <= grid_size.x && q_per_kv <= grid_size.y);
        struct GqaDJob { CoreCoord c; uint32_t h; uint32_t kh; uint32_t sub; };
        std::vector<GqaDJob> jobs;
        std::vector<CoreCoord> cores, sender_cores, recv_cores;
        if (use_mcast) {
            for (uint32_t kh = 0u; kh < nkh; ++kh) {
                for (uint32_t sub = 0u; sub < q_per_kv; ++sub) {
                    CoreCoord c{kh, sub};
                    cores.push_back(c);
                    if (sub == 0u) sender_cores.push_back(c);
                    else recv_cores.push_back(c);
                    jobs.push_back(GqaDJob{c, kh * q_per_kv + sub, kh, sub});
                }
            }
        } else {
            for (uint32_t h = 0u; h < nh; ++h) {
                CoreCoord c = sync_cores_16[h];
                cores.push_back(c);
                sender_cores.push_back(c);
                jobs.push_back(GqaDJob{c, h, h / q_per_kv, 0u});
            }
        }
        CoreRangeSet crs = q4_crs_from_vec(cores);
        uint32_t sync_addr = static_cast<uint32_t>(sync_l1_buf->address());
        uint32_t past_arg = 0xFFFFFFFFu;
        (void)n_past_blks_rt;
        uint32_t kvm = kv_mode_u32();
        uint32_t gqa_li = static_cast<uint32_t>(layer_gqa_idx[li]);
        tt::DataFormat kv_df = (kvm == 4u) ? tt::DataFormat::Bfp4_b : tt::DataFormat::Float16_b;
        uint32_t kv_tb = (kvm == 4u) ? Q4_TILE_BFP4 : Q4_TILE_BF16;
        uint32_t kv_raw_bytes = (kvm == 3u) ? (4u * BH_TQ3_BLK_BYTES) : (8u * kv_tb);
        q4_add_cb(prog, crs, tt::CBIndex::c_0, 8u * Q4_TILE_BF16, Q4_TILE_BF16, tt::DataFormat::Float16_b);
        q4_add_cb(prog, crs, tt::CBIndex::c_1, 8u * Q4_TILE_BF16, Q4_TILE_BF16, tt::DataFormat::Float16_b);
        q4_add_cb(prog, crs, tt::CBIndex::c_2, 4u * Q4_TILE_BF16, Q4_TILE_BF16, tt::DataFormat::Float16_b);
        q4_add_cb(prog, crs, tt::CBIndex::c_3, Q4_TILE_BF16, Q4_TILE_BF16, tt::DataFormat::Float16_b);
        q4_add_cb(prog, crs, tt::CBIndex::c_4, Q4_TILE_BF16, Q4_TILE_BF16, tt::DataFormat::Float16_b);
        q4_add_cb(prog, crs, tt::CBIndex::c_5, 32u * kv_tb, kv_tb, kv_df);
        q4_add_cb(prog, crs, tt::CBIndex::c_6, 32u * kv_tb, kv_tb, kv_df);
        q4_add_cb(prog, crs, tt::CBIndex::c_7, 2u * Q4_TILE_BF16, Q4_TILE_BF16, tt::DataFormat::Float16_b);
        q4_add_cb(prog, crs, tt::CBIndex::c_8, 2u * Q4_TILE_BF16, Q4_TILE_BF16, tt::DataFormat::Float16_b);
        q4_add_cb(prog, crs, tt::CBIndex::c_9, 2u * Q4_TILE_BF16, Q4_TILE_BF16, tt::DataFormat::Float16_b);
        q4_add_cb(prog, crs, tt::CBIndex::c_10, sizeof(BhCtrlHeader), sizeof(BhCtrlHeader), tt::DataFormat::UInt32);
        q4_add_cb(prog, crs, tt::CBIndex::c_11, BH_KV_PAGE_TABLE_BYTES, BH_KV_PAGE_TABLE_BYTES, tt::DataFormat::UInt32);
        q4_add_cb(prog, crs, tt::CBIndex::c_12, 4u * Q4_TILE_BF16, Q4_TILE_BF16, tt::DataFormat::Float16_b);
        q4_add_cb(prog, crs, tt::CBIndex::c_13, kv_raw_bytes, kv_raw_bytes, tt::DataFormat::UInt32);
        q4_add_cb(prog, crs, tt::CBIndex::c_14, 2u * Q4_TILE_BF16, Q4_TILE_BF16, tt::DataFormat::Float16_b);
        q4_add_cb(prog, crs, tt::CBIndex::c_15, 2u * Q4_TILE_BF16, Q4_TILE_BF16, tt::DataFormat::Float16_b);
        q4_add_cb(prog, crs, tt::CBIndex::c_16, 8u * Q4_TILE_BF16, Q4_TILE_BF16, tt::DataFormat::Float16_b);
        q4_add_cb(prog, crs, tt::CBIndex::c_17, 4u * Q4_TILE_BF16, Q4_TILE_BF16, tt::DataFormat::Float16_b);
        q4_add_cb(prog, crs, tt::CBIndex::c_18, 8u * kv_tb, kv_tb, kv_df);
        q4_add_cb(prog, crs, tt::CBIndex::c_19, 8u * kv_tb, kv_tb, kv_df);
        q4_add_cb(prog, crs, tt::CBIndex::c_20, 4u * Q4_TILE_BF16, Q4_TILE_BF16, tt::DataFormat::Float16_b);
        q4_add_cb(prog, crs, tt::CBIndex::c_21, 4u * Q4_TILE_BF16, Q4_TILE_BF16, tt::DataFormat::Float16_b);
        q4_add_cb(prog, crs, tt::CBIndex::c_22, 2u * Q4_TILE_BF16, Q4_TILE_BF16, tt::DataFormat::Float16_b);
        q4_add_cb(prog, crs, tt::CBIndex::c_23, 16u * Q4_TILE_BF16, Q4_TILE_BF16, tt::DataFormat::Float16_b);
        q4_add_cb(prog, crs, tt::CBIndex::c_24, 16u * Q4_TILE_BF16, Q4_TILE_BF16, tt::DataFormat::Float16_b);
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
        auto make_rct = [&](uint32_t mr) {
            std::vector<uint32_t> rct = {0u, mr, kvm};
            TensorAccessorArgs(*ctrl_buf).append_to(rct);
            TensorAccessorArgs(*qf_in).append_to(rct);
            TensorAccessorArgs(*kr_in).append_to(rct);
            TensorAccessorArgs(*vr_in).append_to(rct);
            TensorAccessorArgs(*lw.gqa_q_norm.buf).append_to(rct);
            TensorAccessorArgs(*lw.gqa_k_norm.buf).append_to(rct);
            TensorAccessorArgs(*cos_sin_rope_buf).append_to(rct);
            TensorAccessorArgs(*sq.kv_page_table_buf).append_to(rct);
            TensorAccessorArgs(*fwht_h32_buf).append_to(rct);
            return rct;
        };
        std::vector<uint32_t> wct = {0u};
        TensorAccessorArgs(*attn_out).append_to(wct);
        auto rd_s = CreateKernel(prog, q4_kpath("bh_qwen4/ops/reader_gqa.cpp"), q4_crs_from_vec(sender_cores),
            DataMovementConfig{.processor = DataMovementProcessor::RISCV_0, .noc = NOC::NOC_0, .compile_args = make_rct(use_mcast ? 1u : 0u), .opt_level = (kvm == 3u) ? KernelBuildOptLevel::Os : KernelBuildOptLevel::O2});
        KernelHandle rd_r = 0;
        if (!recv_cores.empty()) {
            rd_r = CreateKernel(prog, q4_kpath("bh_qwen4/ops/reader_gqa.cpp"), q4_crs_from_vec(recv_cores),
                DataMovementConfig{.processor = DataMovementProcessor::RISCV_0, .noc = NOC::NOC_0, .compile_args = make_rct(2u), .opt_level = (kvm == 3u) ? KernelBuildOptLevel::Os : KernelBuildOptLevel::O2});
        }
        auto wr = CreateKernel(prog, q4_kpath("bh_qwen4/ops/writer_gqa.cpp"), crs,
            DataMovementConfig{.processor = DataMovementProcessor::RISCV_1, .noc = NOC::NOC_1, .compile_args = wct});
        auto cp_s = CreateKernel(prog, q4_kpath("bh_qwen4/ops/compute_gqa.cpp"), q4_crs_from_vec(sender_cores),
            ComputeConfig{.math_fidelity = MathFidelity::HiFi2, .compile_args = {0u, 1u, kvm}, .opt_level = (kvm == 3u) ? KernelBuildOptLevel::O2 : KernelBuildOptLevel::O3});
        KernelHandle cp_r = 0;
        if (!recv_cores.empty()) {
            cp_r = CreateKernel(prog, q4_kpath("bh_qwen4/ops/compute_gqa.cpp"), q4_crs_from_vec(recv_cores),
                ComputeConfig{.math_fidelity = MathFidelity::HiFi2, .compile_args = {0u, 0u, kvm}, .opt_level = (kvm == 3u) ? KernelBuildOptLevel::O2 : KernelBuildOptLevel::O3});
        }
        for (const auto& jb : jobs) {
            uint32_t mx0 = 0u, my0 = 0u, mx1 = 0u, my1 = 0u, n_dests = 0u;
            CoreCoord s_phys{0u, 0u};
            if (use_mcast) {
                s_phys = dev->worker_core_from_logical_core({jb.kh, 0u});
                CoreCoord p0 = dev->worker_core_from_logical_core({jb.kh, 1u});
                CoreCoord p1 = dev->worker_core_from_logical_core({jb.kh, q_per_kv - 1u});
                mx0 = static_cast<uint32_t>(std::min(p0.x, p1.x));
                my0 = static_cast<uint32_t>(std::min(p0.y, p1.y));
                mx1 = static_cast<uint32_t>(std::max(p0.x, p1.x));
                my1 = static_cast<uint32_t>(std::max(p0.y, p1.y));
                n_dests = q_per_kv - 1u;
            }
            SetRuntimeArgs(prog, (use_mcast && jb.sub > 0u) ? rd_r : rd_s, jb.c, {
                static_cast<uint32_t>(ctrl_buf->address()),
                static_cast<uint32_t>(qf_in->address()),
                static_cast<uint32_t>(kr_in->address()),
                static_cast<uint32_t>(vr_in->address()),
                static_cast<uint32_t>(lw.gqa_q_norm.buf->address()),
                static_cast<uint32_t>(lw.gqa_k_norm.buf->address()),
                static_cast<uint32_t>(cos_sin_rope_buf->address()),
                static_cast<uint32_t>(sq.kv_page_table_buf->address()),
                static_cast<uint32_t>(fwht_h32_buf->address()),
                jb.h, static_cast<uint32_t>(max_ctx), mt_rt, gqa_li, sync_addr,
                mx0, my0, mx1, my1, n_dests,
                static_cast<uint32_t>(s_phys.x),
                static_cast<uint32_t>(s_phys.y),
                sender_sem, recv_sem, valid_sem
            });
            SetRuntimeArgs(prog, wr, jb.c, {static_cast<uint32_t>(attn_out->address()), jb.h, mt_rt});
            SetRuntimeArgs(prog, (use_mcast && jb.sub > 0u) ? cp_r : cp_s, jb.c, {mt_rt, past_arg, sync_addr});
        }
        distributed::MeshWorkload wl;
        wl.add_program(dev_range, std::move(prog));
        return wl;
    }

    distributed::MeshWorkload wl_gqa_splitk(
        const LayerWeights& lw,
        const SeqState& sq,
        const std::shared_ptr<distributed::MeshBuffer>& qf_in,
        const std::shared_ptr<distributed::MeshBuffer>& kr_in,
        const std::shared_ptr<distributed::MeshBuffer>& vr_in,
        int li
    ) {
        Program prog = CreateProgram(*dev);
        uint32_t nh = static_cast<uint32_t>(n_head);
        uint32_t nkh = static_cast<uint32_t>(n_head_kv);
        uint32_t q_per_kv = (nkh > 0u) ? (nh / nkh) : 1u;
        uint32_t n_splits = BH_GQA_SPLITK_S;
        struct SplitJob { CoreCoord c; uint32_t h; uint32_t kh; uint32_t sub; uint32_t s; uint32_t col; };
        std::vector<SplitJob> jobs;
        std::vector<CoreCoord> cores, s0_send, s0_recv, sx_send, sx_recv;
        for (uint32_t kh = 0u; kh < nkh; ++kh) {
            for (uint32_t s = 0u; s < n_splits; ++s) {
                uint32_t col = kh * n_splits + s;
                for (uint32_t sub = 0u; sub < q_per_kv; ++sub) {
                    CoreCoord c{col, sub};
                    cores.push_back(c);
                    if (s == 0u) {
                        if (sub == 0u) s0_send.push_back(c);
                        else s0_recv.push_back(c);
                    } else {
                        if (sub == 0u) sx_send.push_back(c);
                        else sx_recv.push_back(c);
                    }
                    jobs.push_back(SplitJob{c, kh * q_per_kv + sub, kh, sub, s, col});
                }
            }
        }
        CoreRangeSet crs = q4_crs_from_vec(cores);
        uint32_t sync_addr = static_cast<uint32_t>(sync_l1_buf->address());
        uint32_t kvm = kv_mode_u32();
        uint32_t gqa_li = static_cast<uint32_t>(layer_gqa_idx[li]);
        tt::DataFormat kv_df = (kvm == 4u) ? tt::DataFormat::Bfp4_b : tt::DataFormat::Float16_b;
        uint32_t kv_tb = (kvm == 4u) ? Q4_TILE_BFP4 : Q4_TILE_BF16;
        uint32_t kv_raw_bytes = (kvm == 3u) ? (4u * BH_TQ3_BLK_BYTES) : (8u * kv_tb);
        q4_add_cb(prog, crs, tt::CBIndex::c_0, 8u * Q4_TILE_BF16, Q4_TILE_BF16, tt::DataFormat::Float16_b);
        q4_add_cb(prog, crs, tt::CBIndex::c_1, 8u * Q4_TILE_BF16, Q4_TILE_BF16, tt::DataFormat::Float16_b);
        q4_add_cb(prog, crs, tt::CBIndex::c_2, 4u * Q4_TILE_BF16, Q4_TILE_BF16, tt::DataFormat::Float16_b);
        q4_add_cb(prog, crs, tt::CBIndex::c_3, Q4_TILE_BF16, Q4_TILE_BF16, tt::DataFormat::Float16_b);
        q4_add_cb(prog, crs, tt::CBIndex::c_4, Q4_TILE_BF16, Q4_TILE_BF16, tt::DataFormat::Float16_b);
        q4_add_cb(prog, crs, tt::CBIndex::c_5, 32u * kv_tb, kv_tb, kv_df);
        q4_add_cb(prog, crs, tt::CBIndex::c_6, 32u * kv_tb, kv_tb, kv_df);
        q4_add_cb(prog, crs, tt::CBIndex::c_7, 2u * Q4_TILE_BF16, Q4_TILE_BF16, tt::DataFormat::Float16_b);
        q4_add_cb(prog, crs, tt::CBIndex::c_8, 2u * Q4_TILE_BF16, Q4_TILE_BF16, tt::DataFormat::Float16_b);
        q4_add_cb(prog, crs, tt::CBIndex::c_9, 2u * Q4_TILE_BF16, Q4_TILE_BF16, tt::DataFormat::Float16_b);
        q4_add_cb(prog, crs, tt::CBIndex::c_10, sizeof(BhCtrlHeader), sizeof(BhCtrlHeader), tt::DataFormat::UInt32);
        q4_add_cb(prog, crs, tt::CBIndex::c_11, BH_KV_PAGE_TABLE_BYTES, BH_KV_PAGE_TABLE_BYTES, tt::DataFormat::UInt32);
        q4_add_cb(prog, crs, tt::CBIndex::c_12, 4u * Q4_TILE_BF16, Q4_TILE_BF16, tt::DataFormat::Float16_b);
        q4_add_cb(prog, crs, tt::CBIndex::c_13, kv_raw_bytes, kv_raw_bytes, tt::DataFormat::UInt32);
        q4_add_cb(prog, crs, tt::CBIndex::c_14, 2u * Q4_TILE_BF16, Q4_TILE_BF16, tt::DataFormat::Float16_b);
        q4_add_cb(prog, crs, tt::CBIndex::c_15, 2u * Q4_TILE_BF16, Q4_TILE_BF16, tt::DataFormat::Float16_b);
        q4_add_cb(prog, crs, tt::CBIndex::c_16, 10u * Q4_TILE_BF16, Q4_TILE_BF16, tt::DataFormat::Float16_b);
        q4_add_cb(prog, crs, tt::CBIndex::c_17, 4u * Q4_TILE_BF16, Q4_TILE_BF16, tt::DataFormat::Float16_b);
        q4_add_cb(prog, crs, tt::CBIndex::c_18, 8u * kv_tb, kv_tb, kv_df);
        q4_add_cb(prog, crs, tt::CBIndex::c_19, 8u * kv_tb, kv_tb, kv_df);
        q4_add_cb(prog, crs, tt::CBIndex::c_20, 4u * Q4_TILE_BF16, Q4_TILE_BF16, tt::DataFormat::Float16_b);
        q4_add_cb(prog, crs, tt::CBIndex::c_21, 4u * Q4_TILE_BF16, Q4_TILE_BF16, tt::DataFormat::Float16_b);
        q4_add_cb(prog, crs, tt::CBIndex::c_22, 2u * Q4_TILE_BF16, Q4_TILE_BF16, tt::DataFormat::Float16_b);
        q4_add_cb(prog, crs, tt::CBIndex::c_23, 16u * Q4_TILE_BF16, Q4_TILE_BF16, tt::DataFormat::Float16_b);
        q4_add_cb(prog, crs, tt::CBIndex::c_24, 16u * Q4_TILE_BF16, Q4_TILE_BF16, tt::DataFormat::Float16_b);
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
        auto make_rct = [&](uint32_t mr, uint32_t is_sp0) {
            std::vector<uint32_t> rct = {4u, mr, kvm, is_sp0};
            TensorAccessorArgs(*ctrl_buf).append_to(rct);
            TensorAccessorArgs(*qf_in).append_to(rct);
            TensorAccessorArgs(*kr_in).append_to(rct);
            TensorAccessorArgs(*vr_in).append_to(rct);
            TensorAccessorArgs(*lw.gqa_q_norm.buf).append_to(rct);
            TensorAccessorArgs(*lw.gqa_k_norm.buf).append_to(rct);
            TensorAccessorArgs(*cos_sin_rope_buf).append_to(rct);
            TensorAccessorArgs(*sq.kv_page_table_buf).append_to(rct);
            TensorAccessorArgs(*fwht_h32_buf).append_to(rct);
            return rct;
        };
        std::vector<uint32_t> wct = {4u};
        TensorAccessorArgs(*gqa_splitk_buf).append_to(wct);
        auto rd_s0_s = CreateKernel(prog, q4_kpath("bh_qwen4/ops/reader_gqa.cpp"), q4_crs_from_vec(s0_send),
            DataMovementConfig{.processor = DataMovementProcessor::RISCV_0, .noc = NOC::NOC_0, .compile_args = make_rct(1u, 1u), .opt_level = KernelBuildOptLevel::Os});
        auto rd_s0_r = CreateKernel(prog, q4_kpath("bh_qwen4/ops/reader_gqa.cpp"), q4_crs_from_vec(s0_recv),
            DataMovementConfig{.processor = DataMovementProcessor::RISCV_0, .noc = NOC::NOC_0, .compile_args = make_rct(2u, 1u), .opt_level = KernelBuildOptLevel::Os});
        auto rd_sx_s = CreateKernel(prog, q4_kpath("bh_qwen4/ops/reader_gqa.cpp"), q4_crs_from_vec(sx_send),
            DataMovementConfig{.processor = DataMovementProcessor::RISCV_0, .noc = NOC::NOC_0, .compile_args = make_rct(1u, 0u), .opt_level = KernelBuildOptLevel::Os});
        auto rd_sx_r = CreateKernel(prog, q4_kpath("bh_qwen4/ops/reader_gqa.cpp"), q4_crs_from_vec(sx_recv),
            DataMovementConfig{.processor = DataMovementProcessor::RISCV_0, .noc = NOC::NOC_0, .compile_args = make_rct(2u, 0u), .opt_level = KernelBuildOptLevel::Os});
        auto wr = CreateKernel(prog, q4_kpath("bh_qwen4/ops/writer_gqa.cpp"), crs,
            DataMovementConfig{.processor = DataMovementProcessor::RISCV_1, .noc = NOC::NOC_1, .compile_args = wct});
        auto cp_s0_s = CreateKernel(prog, q4_kpath("bh_qwen4/ops/compute_gqa.cpp"), q4_crs_from_vec(s0_send),
            ComputeConfig{.math_fidelity = MathFidelity::HiFi2, .compile_args = {4u, 1u, kvm, 1u}, .opt_level = KernelBuildOptLevel::O2});
        auto cp_s0_r = CreateKernel(prog, q4_kpath("bh_qwen4/ops/compute_gqa.cpp"), q4_crs_from_vec(s0_recv),
            ComputeConfig{.math_fidelity = MathFidelity::HiFi2, .compile_args = {4u, 0u, kvm, 1u}, .opt_level = KernelBuildOptLevel::O2});
        auto cp_sx_s = CreateKernel(prog, q4_kpath("bh_qwen4/ops/compute_gqa.cpp"), q4_crs_from_vec(sx_send),
            ComputeConfig{.math_fidelity = MathFidelity::HiFi2, .compile_args = {4u, 0u, kvm, 0u}, .opt_level = KernelBuildOptLevel::O2});
        auto cp_sx_r = CreateKernel(prog, q4_kpath("bh_qwen4/ops/compute_gqa.cpp"), q4_crs_from_vec(sx_recv),
            ComputeConfig{.math_fidelity = MathFidelity::HiFi2, .compile_args = {4u, 0u, kvm, 0u}, .opt_level = KernelBuildOptLevel::O2});
        for (const auto& jb : jobs) {
            CoreCoord s_phys = dev->worker_core_from_logical_core({jb.col, 0u});
            CoreCoord p0 = dev->worker_core_from_logical_core({jb.col, 1u});
            CoreCoord p1 = dev->worker_core_from_logical_core({jb.col, q_per_kv - 1u});
            uint32_t mx0 = static_cast<uint32_t>(std::min(p0.x, p1.x));
            uint32_t my0 = static_cast<uint32_t>(std::min(p0.y, p1.y));
            uint32_t mx1 = static_cast<uint32_t>(std::max(p0.x, p1.x));
            uint32_t my1 = static_cast<uint32_t>(std::max(p0.y, p1.y));
            uint32_t n_dests = q_per_kv - 1u;
            KernelHandle rd_h = (jb.s == 0u) ? ((jb.sub == 0u) ? rd_s0_s : rd_s0_r) : ((jb.sub == 0u) ? rd_sx_s : rd_sx_r);
            KernelHandle cp_h = (jb.s == 0u) ? ((jb.sub == 0u) ? cp_s0_s : cp_s0_r) : ((jb.sub == 0u) ? cp_sx_s : cp_sx_r);
            SetRuntimeArgs(prog, rd_h, jb.c, {
                static_cast<uint32_t>(ctrl_buf->address()),
                static_cast<uint32_t>(qf_in->address()),
                static_cast<uint32_t>(kr_in->address()),
                static_cast<uint32_t>(vr_in->address()),
                static_cast<uint32_t>(lw.gqa_q_norm.buf->address()),
                static_cast<uint32_t>(lw.gqa_k_norm.buf->address()),
                static_cast<uint32_t>(cos_sin_rope_buf->address()),
                static_cast<uint32_t>(sq.kv_page_table_buf->address()),
                static_cast<uint32_t>(fwht_h32_buf->address()),
                jb.h, static_cast<uint32_t>(max_ctx), 1u, gqa_li, sync_addr,
                mx0, my0, mx1, my1, n_dests,
                static_cast<uint32_t>(s_phys.x),
                static_cast<uint32_t>(s_phys.y),
                sender_sem, recv_sem, valid_sem,
                jb.s, n_splits
            });
            SetRuntimeArgs(prog, wr, jb.c, {static_cast<uint32_t>(gqa_splitk_buf->address()), jb.h, jb.s, n_splits});
            SetRuntimeArgs(prog, cp_h, jb.c, {1u, 0xFFFFFFFFu, sync_addr});
        }
        distributed::MeshWorkload wl;
        wl.add_program(dev_range, std::move(prog));
        return wl;
    }

    distributed::MeshWorkload wl_gqa_reduce(
        const std::shared_ptr<distributed::MeshBuffer>& qf_in,
        const std::shared_ptr<distributed::MeshBuffer>& attn_out
    ) {
        Program prog = CreateProgram(*dev);
        uint32_t nh = static_cast<uint32_t>(n_head);
        uint32_t n_splits = BH_GQA_SPLITK_S;
        uint32_t kvm = kv_mode_u32();
        std::vector<CoreCoord> cores;
        cores.reserve(nh);
        for (uint32_t h = 0u; h < nh; ++h) {
            cores.push_back(sync_cores_16[h]);
        }
        CoreRangeSet crs = q4_crs_from_vec(cores);
        q4_add_cb(prog, crs, tt::CBIndex::c_0, n_splits * Q4_TILE_BF16, Q4_TILE_BF16, tt::DataFormat::Float16_b);
        q4_add_cb(prog, crs, tt::CBIndex::c_1, 2u * Q4_TILE_BF16, Q4_TILE_BF16, tt::DataFormat::Float16_b);
        q4_add_cb(prog, crs, tt::CBIndex::c_2, 8u * Q4_TILE_BF16, Q4_TILE_BF16, tt::DataFormat::Float16_b);
        q4_add_cb(prog, crs, tt::CBIndex::c_3, 8u * Q4_TILE_BF16, Q4_TILE_BF16, tt::DataFormat::Float16_b);
        q4_add_cb(prog, crs, tt::CBIndex::c_9, 2u * Q4_TILE_BF16, Q4_TILE_BF16, tt::DataFormat::Float16_b);
        q4_add_cb(prog, crs, tt::CBIndex::c_15, 2u * Q4_TILE_BF16, Q4_TILE_BF16, tt::DataFormat::Float16_b);
        q4_add_cb(prog, crs, tt::CBIndex::c_16, 8u * Q4_TILE_BF16, Q4_TILE_BF16, tt::DataFormat::Float16_b);
        q4_add_cb(prog, crs, tt::CBIndex::c_25, 8u * Q4_TILE_BF16, Q4_TILE_BF16, tt::DataFormat::Float16_b);
        q4_add_cb(prog, crs, tt::CBIndex::c_26, 2u * Q4_TILE_BF16, Q4_TILE_BF16, tt::DataFormat::Float16_b);
        q4_add_cb(prog, crs, tt::CBIndex::c_27, 2u * Q4_TILE_BF16, Q4_TILE_BF16, tt::DataFormat::Float16_b);
        q4_add_cb(prog, crs, tt::CBIndex::c_29, 2u * Q4_TILE_BF16, Q4_TILE_BF16, tt::DataFormat::Float16_b);
        q4_add_cb(prog, crs, tt::CBIndex::c_31, 8u * Q4_TILE_BF16, Q4_TILE_BF16, tt::DataFormat::Float16_b);
        std::vector<uint32_t> rct = {5u, kvm};
        TensorAccessorArgs(*gqa_splitk_buf).append_to(rct);
        TensorAccessorArgs(*qf_in).append_to(rct);
        TensorAccessorArgs(*fwht_h32_buf).append_to(rct);
        std::vector<uint32_t> wct = {0u};
        TensorAccessorArgs(*attn_out).append_to(wct);
        auto rd = CreateKernel(prog, q4_kpath("bh_qwen4/ops/reader_gqa.cpp"), crs,
            DataMovementConfig{.processor = DataMovementProcessor::RISCV_0, .noc = NOC::NOC_0, .compile_args = rct});
        auto wr = CreateKernel(prog, q4_kpath("bh_qwen4/ops/writer_gqa.cpp"), crs,
            DataMovementConfig{.processor = DataMovementProcessor::RISCV_1, .noc = NOC::NOC_1, .compile_args = wct});
        auto cp = CreateKernel(prog, q4_kpath("bh_qwen4/ops/compute_gqa.cpp"), crs,
            ComputeConfig{.math_fidelity = MathFidelity::HiFi2, .compile_args = {5u, kvm}});
        for (uint32_t h = 0u; h < nh; ++h) {
            SetRuntimeArgs(prog, rd, cores[h], {
                static_cast<uint32_t>(gqa_splitk_buf->address()),
                static_cast<uint32_t>(qf_in->address()),
                static_cast<uint32_t>(fwht_h32_buf->address()),
                h, n_splits
            });
            SetRuntimeArgs(prog, wr, cores[h], {static_cast<uint32_t>(attn_out->address()), h, 1u});
            SetRuntimeArgs(prog, cp, cores[h], {n_splits});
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
        uint32_t kvm = kv_mode_u32();
        uint32_t gqa_li = static_cast<uint32_t>(layer_gqa_idx[li]);
        tt::DataFormat kv_df = (kvm == 4u) ? tt::DataFormat::Bfp4_b : tt::DataFormat::Float16_b;
        uint32_t kv_tb = (kvm == 4u) ? Q4_TILE_BFP4 : Q4_TILE_BF16;
        uint32_t v_tmp_bytes = (kvm == 0u) ? (16u * Q4_TILE_BF16) : ((kvm == 4u) ? (8u * Q4_TILE_BFP4) : (2u * BH_TQ3_BLK_BYTES));
        q4_add_cb(prog, crs, tt::CBIndex::c_0, 8u * Q4_TILE_BF16, Q4_TILE_BF16, tt::DataFormat::Float16_b);
        q4_add_cb(prog, crs, tt::CBIndex::c_1, 8u * Q4_TILE_BF16, Q4_TILE_BF16, tt::DataFormat::Float16_b);
        q4_add_cb(prog, crs, tt::CBIndex::c_2, 4u * Q4_TILE_BF16, Q4_TILE_BF16, tt::DataFormat::Float16_b);
        q4_add_cb(prog, crs, tt::CBIndex::c_3, Q4_TILE_BF16, Q4_TILE_BF16, tt::DataFormat::Float16_b);
        q4_add_cb(prog, crs, tt::CBIndex::c_4, 8u * Q4_TILE_BF16, Q4_TILE_BF16, tt::DataFormat::Float16_b);
        q4_add_cb(prog, crs, tt::CBIndex::c_10, sizeof(BhCtrlHeader), sizeof(BhCtrlHeader), tt::DataFormat::UInt32);
        q4_add_cb(prog, crs, tt::CBIndex::c_11, 64u, 64u, tt::DataFormat::UInt32);
        q4_add_cb(prog, crs, tt::CBIndex::c_12, 4u * Q4_TILE_BF16, Q4_TILE_BF16, tt::DataFormat::Float16_b);
        q4_add_cb(prog, crs, tt::CBIndex::c_13, v_tmp_bytes, v_tmp_bytes, tt::DataFormat::UInt32);
        q4_add_cb(prog, crs, tt::CBIndex::c_14, BH_KV_PAGE_TABLE_BYTES, BH_KV_PAGE_TABLE_BYTES, tt::DataFormat::UInt32);
        q4_add_cb(prog, crs, tt::CBIndex::c_15, 2u * Q4_TILE_BF16, Q4_TILE_BF16, tt::DataFormat::Float16_b);
        q4_add_cb(prog, crs, tt::CBIndex::c_16, 16u * kv_tb, kv_tb, kv_df);
        q4_add_cb(prog, crs, tt::CBIndex::c_17, 16u * kv_tb, kv_tb, kv_df);
        q4_add_cb(prog, crs, tt::CBIndex::c_18, 2u * Q4_TILE_BF16, Q4_TILE_BF16, tt::DataFormat::Float16_b);
        q4_add_cb(prog, crs, tt::CBIndex::c_19, 2u * Q4_TILE_BF16, Q4_TILE_BF16, tt::DataFormat::Float16_b);
        q4_add_cb(prog, crs, tt::CBIndex::c_24, 16u * Q4_TILE_BF16, Q4_TILE_BF16, tt::DataFormat::Float16_b);
        q4_add_cb(prog, crs, tt::CBIndex::c_29, Q4_TILE_BF16, Q4_TILE_BF16, tt::DataFormat::Float16_b);
        q4_add_cb(prog, crs, tt::CBIndex::c_30, Q4_TILE_BF16, Q4_TILE_BF16, tt::DataFormat::Float16_b);
        q4_add_cb(prog, crs, tt::CBIndex::c_31, 8u * Q4_TILE_BF16, Q4_TILE_BF16, tt::DataFormat::Float16_b);
        std::vector<uint32_t> rct = {2u, kvm};
        TensorAccessorArgs(*ctrl_buf).append_to(rct);
        TensorAccessorArgs(*gqa_kr_buf).append_to(rct);
        TensorAccessorArgs(*gqa_vr_buf).append_to(rct);
        TensorAccessorArgs(*lw.gqa_k_norm.buf).append_to(rct);
        TensorAccessorArgs(*cos_sin_rope_buf).append_to(rct);
        TensorAccessorArgs(*fwht_h32_buf).append_to(rct);
        std::vector<uint32_t> wct = {2u, kvm};
        TensorAccessorArgs(*ctrl_buf).append_to(wct);
        TensorAccessorArgs(*gqa_vr_buf).append_to(wct);
        TensorAccessorArgs(*gqa_k_rope_buf).append_to(wct);
        TensorAccessorArgs(*gqa_v_rot_buf).append_to(wct);
        TensorAccessorArgs(*sq.kv_page_table_buf).append_to(wct);
        auto rd = CreateKernel(prog, q4_kpath("bh_qwen4/ops/reader_gqa.cpp"), crs,
            DataMovementConfig{.processor = DataMovementProcessor::RISCV_0, .noc = NOC::NOC_0, .compile_args = rct});
        auto wr = CreateKernel(prog, q4_kpath("bh_qwen4/ops/writer_gqa.cpp"), crs,
            DataMovementConfig{.processor = DataMovementProcessor::RISCV_1, .noc = NOC::NOC_1, .compile_args = wct});
        auto cp = CreateKernel(prog, q4_kpath("bh_qwen4/ops/compute_gqa.cpp"), crs,
            ComputeConfig{.math_fidelity = MathFidelity::HiFi2, .compile_args = {2u, kvm}});
        for (const auto& jb : jobs) {
            SetRuntimeArgs(prog, rd, jb.c, {
                static_cast<uint32_t>(ctrl_buf->address()),
                static_cast<uint32_t>(gqa_kr_buf->address()),
                static_cast<uint32_t>(gqa_vr_buf->address()),
                static_cast<uint32_t>(lw.gqa_k_norm.buf->address()),
                static_cast<uint32_t>(cos_sin_rope_buf->address()),
                static_cast<uint32_t>(fwht_h32_buf->address()),
                jb.kh, jb.tm0, jb.cnt, mt_rt
            });
            SetRuntimeArgs(prog, wr, jb.c, {
                static_cast<uint32_t>(ctrl_buf->address()),
                static_cast<uint32_t>(gqa_vr_buf->address()),
                static_cast<uint32_t>(gqa_k_rope_buf->address()),
                static_cast<uint32_t>(gqa_v_rot_buf->address()),
                static_cast<uint32_t>(sq.kv_page_table_buf->address()),
                jb.kh, static_cast<uint32_t>(max_ctx), jb.tm0, jb.cnt, mt_rt, gqa_li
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
        uint32_t kvm = kv_mode_u32();
        uint32_t gqa_li = static_cast<uint32_t>(layer_gqa_idx[li]);
        tt::DataFormat kv_df = (kvm == 4u) ? tt::DataFormat::Bfp4_b : tt::DataFormat::Float16_b;
        uint32_t kv_tb = (kvm == 4u) ? Q4_TILE_BFP4 : Q4_TILE_BF16;
        uint32_t kv_raw_bytes = (kvm == 3u) ? (4u * BH_TQ3_BLK_BYTES) : 64u;
        q4_add_cb(prog, crs, tt::CBIndex::c_0, 8u * Q4_TILE_BF16, Q4_TILE_BF16, tt::DataFormat::Float16_b);
        q4_add_cb(prog, crs, tt::CBIndex::c_1, 8u * Q4_TILE_BF16, Q4_TILE_BF16, tt::DataFormat::Float16_b);
        q4_add_cb(prog, crs, tt::CBIndex::c_2, 4u * Q4_TILE_BF16, Q4_TILE_BF16, tt::DataFormat::Float16_b);
        q4_add_cb(prog, crs, tt::CBIndex::c_3, Q4_TILE_BF16, Q4_TILE_BF16, tt::DataFormat::Float16_b);
        q4_add_cb(prog, crs, tt::CBIndex::c_4, Q4_TILE_BF16, Q4_TILE_BF16, tt::DataFormat::Float16_b);
        q4_add_cb(prog, crs, tt::CBIndex::c_5, 32u * kv_tb, kv_tb, kv_df);
        q4_add_cb(prog, crs, tt::CBIndex::c_6, 32u * kv_tb, kv_tb, kv_df);
        q4_add_cb(prog, crs, tt::CBIndex::c_7, 2u * Q4_TILE_BF16, Q4_TILE_BF16, tt::DataFormat::Float16_b);
        q4_add_cb(prog, crs, tt::CBIndex::c_8, 2u * Q4_TILE_BF16, Q4_TILE_BF16, tt::DataFormat::Float16_b);
        q4_add_cb(prog, crs, tt::CBIndex::c_9, 2u * Q4_TILE_BF16, Q4_TILE_BF16, tt::DataFormat::Float16_b);
        q4_add_cb(prog, crs, tt::CBIndex::c_10, sizeof(BhCtrlHeader), sizeof(BhCtrlHeader), tt::DataFormat::UInt32);
        q4_add_cb(prog, crs, tt::CBIndex::c_11, BH_KV_PAGE_TABLE_BYTES, BH_KV_PAGE_TABLE_BYTES, tt::DataFormat::UInt32);
        q4_add_cb(prog, crs, tt::CBIndex::c_12, 4u * Q4_TILE_BF16, Q4_TILE_BF16, tt::DataFormat::Float16_b);
        q4_add_cb(prog, crs, tt::CBIndex::c_13, kv_raw_bytes, kv_raw_bytes, tt::DataFormat::UInt32);
        q4_add_cb(prog, crs, tt::CBIndex::c_14, 2u * Q4_TILE_BF16, Q4_TILE_BF16, tt::DataFormat::Float16_b);
        q4_add_cb(prog, crs, tt::CBIndex::c_15, 2u * Q4_TILE_BF16, Q4_TILE_BF16, tt::DataFormat::Float16_b);
        q4_add_cb(prog, crs, tt::CBIndex::c_16, 8u * Q4_TILE_BF16, Q4_TILE_BF16, tt::DataFormat::Float16_b);
        q4_add_cb(prog, crs, tt::CBIndex::c_17, 2u * Q4_TILE_BF16, Q4_TILE_BF16, tt::DataFormat::Float16_b);
        q4_add_cb(prog, crs, tt::CBIndex::c_18, 4u * Q4_TILE_BF16, Q4_TILE_BF16, tt::DataFormat::Float16_b);
        q4_add_cb(prog, crs, tt::CBIndex::c_19, 4u * Q4_TILE_BF16, Q4_TILE_BF16, tt::DataFormat::Float16_b);
        q4_add_cb(prog, crs, tt::CBIndex::c_20, 16u * kv_tb, kv_tb, kv_df);
        q4_add_cb(prog, crs, tt::CBIndex::c_21, 16u * kv_tb, kv_tb, kv_df);
        q4_add_cb(prog, crs, tt::CBIndex::c_22, 4u * Q4_TILE_BF16, Q4_TILE_BF16, tt::DataFormat::Float16_b);
        q4_add_cb(prog, crs, tt::CBIndex::c_23, 4u * Q4_TILE_BF16, Q4_TILE_BF16, tt::DataFormat::Float16_b);
        q4_add_cb(prog, crs, tt::CBIndex::c_24, 16u * Q4_TILE_BF16, Q4_TILE_BF16, tt::DataFormat::Float16_b);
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
        auto make_rct = [&](uint32_t mr) {
            std::vector<uint32_t> rct = {3u, mr, kvm};
            TensorAccessorArgs(*ctrl_buf).append_to(rct);
            TensorAccessorArgs(*gqa_qf_buf).append_to(rct);
            TensorAccessorArgs(*gqa_k_rope_buf).append_to(rct);
            TensorAccessorArgs(*gqa_v_rot_buf).append_to(rct);
            TensorAccessorArgs(*lw.gqa_q_norm.buf).append_to(rct);
            TensorAccessorArgs(*cos_sin_rope_buf).append_to(rct);
            TensorAccessorArgs(*sq.kv_page_table_buf).append_to(rct);
            TensorAccessorArgs(*fwht_h32_buf).append_to(rct);
            return rct;
        };
        std::vector<uint32_t> wct = {3u};
        TensorAccessorArgs(*attn_out_buf).append_to(wct);
        auto rd_s = CreateKernel(prog, q4_kpath("bh_qwen4/ops/reader_gqa.cpp"), q4_crs_from_vec(sender_cores),
            DataMovementConfig{.processor = DataMovementProcessor::RISCV_0, .noc = NOC::NOC_0, .compile_args = make_rct(use_kv_mcast ? 1u : 0u), .opt_level = (kvm == 3u) ? KernelBuildOptLevel::Os : KernelBuildOptLevel::O2});
        KernelHandle rd_r = 0;
        if (!recv_cores.empty()) {
            rd_r = CreateKernel(prog, q4_kpath("bh_qwen4/ops/reader_gqa.cpp"), q4_crs_from_vec(recv_cores),
                DataMovementConfig{.processor = DataMovementProcessor::RISCV_0, .noc = NOC::NOC_0, .compile_args = make_rct(2u), .opt_level = (kvm == 3u) ? KernelBuildOptLevel::Os : KernelBuildOptLevel::O2});
        }
        auto wr = CreateKernel(prog, q4_kpath("bh_qwen4/ops/writer_gqa.cpp"), crs,
            DataMovementConfig{.processor = DataMovementProcessor::RISCV_1, .noc = NOC::NOC_1, .compile_args = wct});
        auto cp = CreateKernel(prog, q4_kpath("bh_qwen4/ops/compute_gqa.cpp"), crs,
            ComputeConfig{.math_fidelity = (kvm != 0u) ? MathFidelity::HiFi2 : MathFidelity::LoFi, .compile_args = {3u, kvm}, .opt_level = (kvm == 3u) ? KernelBuildOptLevel::O2 : KernelBuildOptLevel::O3});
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
                static_cast<uint32_t>(gqa_v_rot_buf->address()),
                static_cast<uint32_t>(lw.gqa_q_norm.buf->address()),
                static_cast<uint32_t>(cos_sin_rope_buf->address()),
                static_cast<uint32_t>(sq.kv_page_table_buf->address()),
                static_cast<uint32_t>(fwht_h32_buf->address()),
                jb.h, static_cast<uint32_t>(max_ctx), jb.g, n_grp, mt_rt, sync_addr,
                mx0, my0, mx1, my1, n_dests,
                static_cast<uint32_t>(s_phys.x),
                static_cast<uint32_t>(s_phys.y),
                sender_sem, recv_sem, valid_sem, gqa_li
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
        uint32_t kvm = kv_mode_u32();
        uint32_t gqa_li = static_cast<uint32_t>(layer_gqa_idx[li]);
        uint32_t slot_bytes = (kvm == 3u) ? BH_TQ3_BLK_BYTES : ((kvm == 4u) ? Q4_TILE_BFP4 : Q4_TILE_BF16);
        q4_add_cb(prog, crs, tt::CBIndex::c_0, sizeof(BhCtrlHeader), sizeof(BhCtrlHeader), tt::DataFormat::UInt32);
        q4_add_cb(prog, crs, tt::CBIndex::c_1, slot_bytes, slot_bytes, tt::DataFormat::UInt32);
        q4_add_cb(prog, crs, tt::CBIndex::c_2, slot_bytes, slot_bytes, tt::DataFormat::UInt32);
        q4_add_cb(prog, crs, tt::CBIndex::c_3, BH_KV_PAGE_TABLE_BYTES, BH_KV_PAGE_TABLE_BYTES, tt::DataFormat::UInt32);
        q4_add_cb(prog, crs, tt::CBIndex::c_4, slot_bytes, slot_bytes, tt::DataFormat::UInt32);
        q4_add_cb(prog, crs, tt::CBIndex::c_5, slot_bytes, slot_bytes, tt::DataFormat::UInt32);
        std::vector<uint32_t> rct = {1u, kvm};
        TensorAccessorArgs(*ctrl_buf).append_to(rct);
        TensorAccessorArgs(*sq.kv_page_table_buf).append_to(rct);
        auto rd = CreateKernel(prog, q4_kpath("bh_qwen4/ops/reader_gqa.cpp"), crs,
            DataMovementConfig{.processor = DataMovementProcessor::RISCV_0, .noc = NOC::NOC_0, .compile_args = rct});
        for (uint32_t kh = 0u; kh < nkh; ++kh) {
            SetRuntimeArgs(prog, rd, cores[kh], {
                static_cast<uint32_t>(ctrl_buf->address()),
                static_cast<uint32_t>(sq.kv_page_table_buf->address()),
                gqa_li, kh, 1u, static_cast<uint32_t>(max_ctx)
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
        uint32_t nkh = static_cast<uint32_t>(n_head_kv);
        uint32_t q_per_kv = (nkh > 0u) ? (nh / nkh) : 1u;
        bool use_mcast = (q_per_kv > 1u && nkh <= grid_size.x && q_per_kv <= grid_size.y);
        uint32_t n_ring_blks = (ring_len == 0xFFFFFFFFu)
            ? Q4_DS_RING_TILES
            : ((std::min(ring_len, Q4_DS_RING_CAP) + 31u) >> 5);
        Program prog = CreateProgram(*dev);
        std::vector<CoreCoord> cores;
        std::vector<CoreCoord> sender_cores;
        std::vector<CoreCoord> recv_cores;
        struct DsJob { CoreCoord c; uint32_t h; uint32_t kh; uint32_t sub; };
        std::vector<DsJob> jobs;
        if (use_mcast) {
            for (uint32_t kh = 0u; kh < nkh; ++kh) {
                for (uint32_t sub = 0u; sub < q_per_kv; ++sub) {
                    CoreCoord c{kh, sub};
                    cores.push_back(c);
                    if (sub == 0u) sender_cores.push_back(c);
                    else recv_cores.push_back(c);
                    jobs.push_back(DsJob{c, kh * q_per_kv + sub, kh, sub});
                }
            }
        } else {
            for (uint32_t h = 0u; h < nh; ++h) {
                CoreCoord c{h % grid_size.x, h / grid_size.x};
                cores.push_back(c);
                sender_cores.push_back(c);
                jobs.push_back(DsJob{c, h, h / q_per_kv, 0u});
            }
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
        q4_add_cb(prog, crs, tt::CBIndex::c_7, 64u, 64u, tt::DataFormat::UInt32);
        q4_add_cb(prog, crs, tt::CBIndex::c_16, ds_d_tiles * Q4_TILE_BF16, Q4_TILE_BF16, tt::DataFormat::Float16_b);
        q4_add_cb(prog, crs, tt::CBIndex::c_17, 2u * Q4_TILE_BF16, Q4_TILE_BF16, tt::DataFormat::Float16_b);
        q4_add_cb(prog, crs, tt::CBIndex::c_24, 2u * ds_d_tiles * Q4_TILE_BF16, Q4_TILE_BF16, tt::DataFormat::Float16_b);
        q4_add_cb(prog, crs, tt::CBIndex::c_25, 2u * Q4_TILE_BF16, Q4_TILE_BF16, tt::DataFormat::Float16_b);
        q4_add_cb(prog, crs, tt::CBIndex::c_26, 2u * Q4_TILE_BF16, Q4_TILE_BF16, tt::DataFormat::Float16_b);
        q4_add_cb(prog, crs, tt::CBIndex::c_27, 2u * Q4_TILE_BF16, Q4_TILE_BF16, tt::DataFormat::Float16_b);
        q4_add_cb(prog, crs, tt::CBIndex::c_28, ds_d_tiles * Q4_TILE_BF16, Q4_TILE_BF16, tt::DataFormat::Float16_b);
        q4_add_cb(prog, crs, tt::CBIndex::c_29, ds_d_tiles * Q4_TILE_BF16, Q4_TILE_BF16, tt::DataFormat::Float16_b);
        uint32_t sender_sem = CreateSemaphore(prog, crs, 0u);
        uint32_t recv_sem = CreateSemaphore(prog, crs, 0u);
        uint32_t valid_sem = CreateSemaphore(prog, crs, 1u);
        std::vector<uint32_t> rct_s = {1u, ds_d_tiles, use_mcast ? 1u : 0u};
        TensorAccessorArgs(*q).append_to(rct_s);
        TensorAccessorArgs(*kr).append_to(rct_s);
        TensorAccessorArgs(*vr).append_to(rct_s);
        TensorAccessorArgs(*kb).append_to(rct_s);
        TensorAccessorArgs(*vb).append_to(rct_s);
        TensorAccessorArgs(*ctrl_buf).append_to(rct_s);
        std::vector<uint32_t> rct_r = {1u, ds_d_tiles, 2u};
        TensorAccessorArgs(*q).append_to(rct_r);
        TensorAccessorArgs(*kr).append_to(rct_r);
        TensorAccessorArgs(*vr).append_to(rct_r);
        TensorAccessorArgs(*kb).append_to(rct_r);
        TensorAccessorArgs(*vb).append_to(rct_r);
        TensorAccessorArgs(*ctrl_buf).append_to(rct_r);
        std::vector<uint32_t> wct = {1u, ds_d_tiles};
        TensorAccessorArgs(*out).append_to(wct);
        auto rd_s = CreateKernel(prog, q4_kpath("bh_qwen4/ops/reader_ds_ops.cpp"), q4_crs_from_vec(sender_cores),
            DataMovementConfig{.processor = DataMovementProcessor::RISCV_0, .noc = NOC::NOC_0, .compile_args = rct_s});
        KernelHandle rd_r = 0;
        if (!recv_cores.empty()) {
            rd_r = CreateKernel(prog, q4_kpath("bh_qwen4/ops/reader_ds_ops.cpp"), q4_crs_from_vec(recv_cores),
                DataMovementConfig{.processor = DataMovementProcessor::RISCV_0, .noc = NOC::NOC_0, .compile_args = rct_r});
        }
        auto wr = CreateKernel(prog, q4_kpath("bh_qwen4/ops/writer_ds_ops.cpp"), crs,
            DataMovementConfig{.processor = DataMovementProcessor::RISCV_1, .noc = NOC::NOC_1, .compile_args = wct});
        auto cp = CreateKernel(prog, q4_kpath("bh_qwen4/ops/compute_ds_ops.cpp"), crs,
            ComputeConfig{.math_fidelity = MathFidelity::HiFi2, .compile_args = {1u, ds_d_tiles}});
        for (const auto& jb : jobs) {
            uint32_t mx0 = 0u, my0 = 0u, mx1 = 0u, my1 = 0u, n_dests = 0u;
            CoreCoord s_phys{0, 0};
            if (use_mcast) {
                s_phys = dev->worker_core_from_logical_core({jb.kh, 0u});
                CoreCoord p0 = dev->worker_core_from_logical_core({jb.kh, 1u});
                CoreCoord p1 = dev->worker_core_from_logical_core({jb.kh, q_per_kv - 1u});
                mx0 = static_cast<uint32_t>(std::min(p0.x, p1.x));
                my0 = static_cast<uint32_t>(std::min(p0.y, p1.y));
                mx1 = static_cast<uint32_t>(std::max(p0.x, p1.x));
                my1 = static_cast<uint32_t>(std::max(p0.y, p1.y));
                n_dests = q_per_kv - 1u;
            }
            uint32_t eff_causal = ds_causal_block;
            if (const char* cenv = std::getenv("RAD_TT_DS_CAUSAL"); cenv && cenv[0] != '\0') {
                eff_causal = (cenv[0] == '0') ? 0u : 1u;
            }
            SetRuntimeArgs(prog, (use_mcast && jb.sub > 0u) ? rd_r : rd_s, jb.c, {
                static_cast<uint32_t>(q->address()),
                static_cast<uint32_t>(kr->address()),
                static_cast<uint32_t>(vr->address()),
                static_cast<uint32_t>(kb->address()),
                static_cast<uint32_t>(vb->address()),
                jb.h, ring_len, Q4_DS_RING_TILES, k_len, eff_causal,
                static_cast<uint32_t>(ctrl_buf->address()),
                sync_addr,
                mx0, my0, mx1, my1, n_dests,
                static_cast<uint32_t>(s_phys.x),
                static_cast<uint32_t>(s_phys.y),
                sender_sem, recv_sem, valid_sem
            });
            SetRuntimeArgs(prog, wr, jb.c, {static_cast<uint32_t>(out->address()), jb.h});
            SetRuntimeArgs(prog, cp, jb.c, {n_ring_blks, sync_addr});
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
        uint32_t src_mt,
        uint32_t src_tile_off = 0u
    ) {
        Program prog = CreateProgram(*dev);
        auto [nc, all_cores, g1, g2, w1, w2] = split_work_to_cores(grid_size, n_tiles);
        (void)nc;
        q4_add_cb(prog, all_cores, tt::CBIndex::c_0, sizeof(BhCtrlHeader), sizeof(BhCtrlHeader), tt::DataFormat::UInt32);
        q4_add_cb(prog, all_cores, tt::CBIndex::c_1, Q4_TILE_BF16, Q4_TILE_BF16, tt::DataFormat::Float16_b);
        q4_add_cb(prog, all_cores, tt::CBIndex::c_2, Q4_TILE_BF16, Q4_TILE_BF16, tt::DataFormat::Float16_b);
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
                        tap_idx, n_taps, n_tiles, Q4_DS_RING_TILES, off, wpc, use_prev_path, src_mt, src_tile_off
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
        q4_add_cb(prog, crs, tt::CBIndex::c_1, 8u * Q4_TILE_BF16, Q4_TILE_BF16, tt::DataFormat::Float16_b);
        q4_add_cb(prog, crs, tt::CBIndex::c_2, sizeof(BhCtrlHeader), sizeof(BhCtrlHeader), tt::DataFormat::UInt32);
        q4_add_cb(prog, crs, tt::CBIndex::c_3, 8u * Q4_TILE_BF16, Q4_TILE_BF16, tt::DataFormat::Float16_b);
        q4_add_cb(prog, crs, tt::CBIndex::c_6, 4u * Q4_TILE_BF16, Q4_TILE_BF16, tt::DataFormat::Float16_b);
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

    distributed::MeshWorkload wl_ds_norm_rope_qk(
        const std::shared_ptr<distributed::MeshBuffer>& q_x,
        const std::shared_ptr<distributed::MeshBuffer>& q_w,
        const std::shared_ptr<distributed::MeshBuffer>& q_out,
        const std::shared_ptr<distributed::MeshBuffer>& k_x,
        const std::shared_ptr<distributed::MeshBuffer>& k_w,
        const std::shared_ptr<distributed::MeshBuffer>& k_out,
        uint32_t n_q,
        uint32_t n_k,
        uint32_t use_prev_path
    ) {
        Program prog = CreateProgram(*dev);
        std::vector<CoreCoord> q_cores, k_cores, all_cores_v;
        uint32_t ci = 0u;
        for (uint32_t h = 0u; h < n_q; ++h) {
            CoreCoord c{ci % grid_size.x, ci / grid_size.x};
            ++ci;
            q_cores.push_back(c);
            all_cores_v.push_back(c);
        }
        for (uint32_t h = 0u; h < n_k; ++h) {
            CoreCoord c{ci % grid_size.x, ci / grid_size.x};
            ++ci;
            k_cores.push_back(c);
            all_cores_v.push_back(c);
        }
        CoreRangeSet all_crs = q4_crs_from_vec(all_cores_v);
        q4_add_cb(prog, all_crs, tt::CBIndex::c_0, 4u * Q4_TILE_BF16, Q4_TILE_BF16, tt::DataFormat::Float16_b);
        q4_add_cb(prog, all_crs, tt::CBIndex::c_1, 8u * Q4_TILE_BF16, Q4_TILE_BF16, tt::DataFormat::Float16_b);
        q4_add_cb(prog, all_crs, tt::CBIndex::c_2, sizeof(BhCtrlHeader), sizeof(BhCtrlHeader), tt::DataFormat::UInt32);
        q4_add_cb(prog, all_crs, tt::CBIndex::c_3, 8u * Q4_TILE_BF16, Q4_TILE_BF16, tt::DataFormat::Float16_b);
        q4_add_cb(prog, all_crs, tt::CBIndex::c_4, 4u * Q4_TILE_BF16, Q4_TILE_BF16, tt::DataFormat::Float16_b);
        q4_add_cb(prog, all_crs, tt::CBIndex::c_5, Q4_TILE_BF16, Q4_TILE_BF16, tt::DataFormat::Float16_b);
        q4_add_cb(prog, all_crs, tt::CBIndex::c_6, 4u * Q4_TILE_BF16, Q4_TILE_BF16, tt::DataFormat::Float16_b);
        q4_add_cb(prog, all_crs, tt::CBIndex::c_16, 4u * Q4_TILE_BF16, Q4_TILE_BF16, tt::DataFormat::Float16_b);
        q4_add_cb(prog, all_crs, tt::CBIndex::c_24, Q4_TILE_BF16, Q4_TILE_BF16, tt::DataFormat::Float16_b);
        q4_add_cb(prog, all_crs, tt::CBIndex::c_25, Q4_TILE_BF16, Q4_TILE_BF16, tt::DataFormat::Float16_b);
        q4_add_cb(prog, all_crs, tt::CBIndex::c_26, 4u * Q4_TILE_BF16, Q4_TILE_BF16, tt::DataFormat::Float16_b);
        uint32_t eps_b = q4_f32_bits(rms_eps);
        uint32_t inv_n_b = q4_f32_bits(1.0f / 128.0f);
        auto cp = CreateKernel(prog, q4_kpath("bh_qwen4/ops/compute_ds_ops.cpp"), all_crs,
            ComputeConfig{.math_fidelity = MathFidelity::HiFi2, .compile_args = {7u, eps_b}});
        if (!q_cores.empty()) {
            CoreRangeSet q_crs = q4_crs_from_vec(q_cores);
            std::vector<uint32_t> rct = {7u, inv_n_b};
            TensorAccessorArgs(*ctrl_buf).append_to(rct);
            TensorAccessorArgs(*q_x).append_to(rct);
            TensorAccessorArgs(*q_w).append_to(rct);
            TensorAccessorArgs(*ds_cos_sin_rope_buf).append_to(rct);
            std::vector<uint32_t> wct = {7u};
            TensorAccessorArgs(*q_out).append_to(wct);
            auto rd = CreateKernel(prog, q4_kpath("bh_qwen4/ops/reader_ds_ops.cpp"), q_crs,
                DataMovementConfig{.processor = DataMovementProcessor::RISCV_0, .noc = NOC::NOC_0, .compile_args = rct});
            auto wr = CreateKernel(prog, q4_kpath("bh_qwen4/ops/writer_ds_ops.cpp"), q_crs,
                DataMovementConfig{.processor = DataMovementProcessor::RISCV_1, .noc = NOC::NOC_1, .compile_args = wct});
            for (uint32_t h = 0u; h < n_q; ++h) {
                SetRuntimeArgs(prog, rd, q_cores[h], {
                    static_cast<uint32_t>(ctrl_buf->address()),
                    static_cast<uint32_t>(q_x->address()),
                    static_cast<uint32_t>(q_w->address()),
                    static_cast<uint32_t>(ds_cos_sin_rope_buf->address()),
                    h, use_prev_path, static_cast<uint32_t>(max_ctx)
                });
                SetRuntimeArgs(prog, wr, q_cores[h], {static_cast<uint32_t>(q_out->address()), h});
                SetRuntimeArgs(prog, cp, q_cores[h], {});
            }
        }
        if (!k_cores.empty()) {
            CoreRangeSet k_crs = q4_crs_from_vec(k_cores);
            std::vector<uint32_t> rct = {7u, inv_n_b};
            TensorAccessorArgs(*ctrl_buf).append_to(rct);
            TensorAccessorArgs(*k_x).append_to(rct);
            TensorAccessorArgs(*k_w).append_to(rct);
            TensorAccessorArgs(*ds_cos_sin_rope_buf).append_to(rct);
            std::vector<uint32_t> wct = {7u};
            TensorAccessorArgs(*k_out).append_to(wct);
            auto rd = CreateKernel(prog, q4_kpath("bh_qwen4/ops/reader_ds_ops.cpp"), k_crs,
                DataMovementConfig{.processor = DataMovementProcessor::RISCV_0, .noc = NOC::NOC_0, .compile_args = rct});
            auto wr = CreateKernel(prog, q4_kpath("bh_qwen4/ops/writer_ds_ops.cpp"), k_crs,
                DataMovementConfig{.processor = DataMovementProcessor::RISCV_1, .noc = NOC::NOC_1, .compile_args = wct});
            for (uint32_t h = 0u; h < n_k; ++h) {
                SetRuntimeArgs(prog, rd, k_cores[h], {
                    static_cast<uint32_t>(ctrl_buf->address()),
                    static_cast<uint32_t>(k_x->address()),
                    static_cast<uint32_t>(k_w->address()),
                    static_cast<uint32_t>(ds_cos_sin_rope_buf->address()),
                    h, use_prev_path, static_cast<uint32_t>(max_ctx)
                });
                SetRuntimeArgs(prog, wr, k_cores[h], {static_cast<uint32_t>(k_out->address()), h});
                SetRuntimeArgs(prog, cp, k_cores[h], {});
            }
        }
        distributed::MeshWorkload wl;
        wl.add_program(dev_range, std::move(prog));
        return wl;
    }

    distributed::MeshWorkload wl_ds_copy(
        const std::shared_ptr<distributed::MeshBuffer>& src,
        const std::shared_ptr<distributed::MeshBuffer>& dst,
        uint32_t n_tiles,
        uint32_t dst_tile_off = 0u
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
                        off, wpc, dst_tile_off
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
        uint32_t n_tiles,
        uint32_t dst_tile_off = 0u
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
                        tap_idx, Q4_DS_RING_TILES, n_tiles, off, wpc, dst_tile_off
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
        uint32_t use_prev_path
    ) {
        if (!has_dstreamer || ds_n_layers <= 0 || !ds_fc.loaded || !ds_hid_norm.loaded) return;
        uint32_t et = embd_tiles();
        out.push_back(wl_mm_bank(sq.tap_tree_all, ds_fc, ds_fc_a_buf, nullptr, 0u, 0u, 0u));
        out.push_back(wl_hc_norm(ds_fc_a_buf, ds_hid_norm.buf, ds_fc_norm_buf, 1u, et, 1u));
        uint32_t d_kv_tiles = static_cast<uint32_t>(n_head_kv) * ds_d_tiles;
        for (int dl = 0; dl < ds_n_layers; ++dl) {
            const auto& d = ds_layers[dl];
            if (d.kv.loaded) {
                out.push_back(wl_mm_bank_split3(ds_fc_norm_buf, d.kv, ds_k_tmp_buf, ds_v_tmp_buf, ds_v_tmp_buf, d_kv_tiles, 0xFFFFFFFFu));
            } else {
                out.push_back(wl_mm_bank(ds_fc_norm_buf, d.k, ds_k_tmp_buf, nullptr, 0u, 0u, 0u));
                out.push_back(wl_mm_bank(ds_fc_norm_buf, d.v, ds_v_tmp_buf, nullptr, 0u, 0u, 0u));
            }
            auto k_src = ds_k_tmp_buf;
            if (d.k_norm_rep && ds_cos_sin_rope_buf && ds_k_rope_buf && ds_d_tiles == 4u) {
                out.push_back(wl_ds_norm_rope_qk(
                    nullptr, nullptr, nullptr,
                    ds_k_tmp_buf, d.k_norm_rep, ds_k_rope_buf,
                    0u, static_cast<uint32_t>(n_head_kv), use_prev_path));
                k_src = ds_k_rope_buf;
            } else {
                if (d.k_norm_rep) {
                    out.push_back(wl_hc_norm(ds_k_tmp_buf, d.k_norm_rep, ds_k_normed_buf, static_cast<uint32_t>(n_head_kv), ds_d_tiles, 1u));
                    k_src = ds_k_normed_buf;
                }
                if (ds_cos_sin_rope_buf && ds_k_rope_buf) {
                    out.push_back(wl_ds_rope(k_src, ds_k_rope_buf, static_cast<uint32_t>(n_head_kv), use_prev_path));
                    k_src = ds_k_rope_buf;
                }
            }
            out.push_back(wl_ds_capture(k_src, sq.ds_k_ring[dl], 0u, 1u, d_kv_tiles, use_prev_path, 1u));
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
        bool use_l1_1t = (mt == 1u && streams_a_1t != nullptr);
        auto st_cur = use_l1_1t ? streams_a_1t : streams_a;
        auto st_nxt = use_l1_1t ? streams_b_1t : streams_b;
        const auto& norm_b = use_l1_1t ? norm_buf_1t : norm_buf;
        const auto& cur_b = use_l1_1t ? cur_buf_1t : cur_buf;
        const auto& delta_b = use_l1_1t ? delta_buf_1t : delta_buf;
        const auto& hc_act_b = use_l1_1t ? hc_act_buf_1t : hc_act_buf;
        const auto& ig_b = use_l1_1t ? ig_buf_1t : ig_buf;
        const auto& attn_out_b = use_l1_1t ? attn_out_buf_1t : attn_out_buf;
        const auto& moe_out_b = use_l1_1t ? moe_out_buf_1t : moe_out_buf;
        const auto& sh_out_b = use_l1_1t ? sh_out_buf_1t : sh_out_buf;
        const auto& sh_act_b = use_l1_1t ? sh_act_buf_1t : sh_act_buf;
        const auto& rl_b = use_l1_1t ? router_logits_buf_1t : router_logits_buf;
        const auto& out_norm_b = (use_l1_1t && run_lmhead_inline) ? out_normed_1t : out_normed_buf;
        out.push_back(wl_embed_hc(ctrl_buf, tok_embd_buf, cur_b, st_cur, m_override, mt));

        uint32_t captured_tap_cnt = 0u;
        bool use_moe_l1 = (mt == 1u && m_tokens_rt <= 16u && moe_act_buf_b16 != nullptr && moe_down_buf_b16 != nullptr);
        const auto& moe_act_b = use_moe_l1 ? moe_act_buf_b16 : moe_act_buf;
        const auto& moe_down_b = use_moe_l1 ? moe_down_buf_b16 : moe_down_buf;
        const auto& gdn_z_b = (use_l1_1t && gdn_z_buf_1t) ? gdn_z_buf_1t : gdn_z_buf;
        const auto& gqa_qf_b = (use_l1_1t && gqa_qf_buf_1t) ? gqa_qf_buf_1t : gqa_qf_buf;
        const auto& gqa_kr_b = (use_l1_1t && gqa_kr_buf_1t) ? gqa_kr_buf_1t : gqa_kr_buf;
        const auto& gqa_vr_b = (use_l1_1t && gqa_vr_buf_1t) ? gqa_vr_buf_1t : gqa_vr_buf;

        bool can_par_hc = (mt == 1u && et == 64u && hcm == 4u && grid_size.x >= 8u && grid_size.y >= 4u);
        bool can_fuse_du = (mt == 1u && et == 64u && grid_size.x >= 8u && grid_size.y >= 8u);
        bool attn_norm_prefused = false;
        bool out_hc_norm_prefused = false;
        for (int li = 0; li < n_layers; ++li) {
            const auto& lw = layers[li];
            if (!attn_norm_prefused) {
                out.push_back(wl_hc_norm(st_cur, lw.hc_attn_norm.buf, norm_b, hcm, et, mt));
            }
            attn_norm_prefused = false;
            int tap_idx_here = -1;
            if (has_dstreamer) {
                auto tit = layer_to_tap.find(li);
                if (tit != layer_to_tap.end()) tap_idx_here = tit->second;
            }
            bool want_tap_copy = (tap_idx_here >= 0) && (save_tree_buffers || (update_ds_kv && mt == 1u));
            bool tap_copy_fused = false;
            if (can_fuse_du && !lw.hc_attn_down.rm_tiled && lw.hc_attn_down.kt == 256u && lw.hc_attn_down.nt == 9u && lw.hc_attn_down.sub_w == 1u && lw.hc_attn_down.b_start_n[0] == 0u && lw.hc_attn_down.b_nt[0] >= 1u && lw.hc_attn_up.hc_up_mix_buf && lw.hc_attn_down.is_bfp8 == lw.hc_attn_up.is_bfp8) {
                if (want_tap_copy) {
                    out.push_back(wl_hc_down_up_mix(norm_b, lw.hc_attn_down, lw.hc_attn_up, ig_b, cur_b, inv_m, sq.tap_tree_all, static_cast<uint32_t>(tap_idx_here) * et));
                    tap_copy_fused = true;
                    ++captured_tap_cnt;
                } else {
                    out.push_back(wl_hc_down_up_mix(norm_b, lw.hc_attn_down, lw.hc_attn_up, ig_b, cur_b, inv_m));
                }
            } else {
                if (mt == 1u) {
                    out.push_back(wl_mm_bank_hc_act(norm_b, lw.hc_attn_down, hc_act_b, ig_b));
                } else if (lw.hc_attn_down.sub_w == 1u && lw.hc_attn_down.nt == 9u && grid_size.x >= 9u) {
                    out.push_back(wl_pf_blk_hc_act(norm_b, lw.hc_attn_down, hc_act_b, ig_b, mt));
                } else {
                    out.push_back(wl_dense(norm_b, lw.hc_attn_down, hc_down_buf, mt));
                    out.push_back(wl_hc_act(hc_down_buf, hc_act_b, ig_b, mt));
                }
                if (mt == 1u && lw.hc_attn_up.hc_up_mix_buf) {
                    out.push_back(wl_hc_up_mix(hc_act_b, lw.hc_attn_up, norm_b, cur_b, inv_m));
                } else if (mt > 1u && et == 64u && grid_size.x >= 8u && grid_size.y >= 8u && lw.hc_attn_up.hc_up_mix_buf) {
                    out.push_back(wl_hc_up_mix_pf(hc_act_b, lw.hc_attn_up, norm_b, cur_b, mt, inv_m));
                } else {
                    out.push_back(wl_dense(hc_act_b, lw.hc_attn_up, hc_mix_buf, mt));
                    out.push_back(wl_hc_mix(norm_b, hc_mix_buf, cur_b, hcm, et, mt, inv_m));
                }
            }

            if (tap_idx_here >= 0) {
                if (capture_taps) {
                    out.push_back(wl_ds_capture(cur_b, sq.ds_tap_ring, static_cast<uint32_t>(tap_idx_here), static_cast<uint32_t>(tap_layers.size()), et, 0u, mt));
                }
                if (want_tap_copy && !tap_copy_fused) {
                    out.push_back(wl_ds_copy(cur_b, sq.tap_tree_all, et, static_cast<uint32_t>(tap_idx_here) * et));
                    ++captured_tap_cnt;
                }
            }

            if (lw.has_gdn) {
                uint32_t gdn_gi = static_cast<uint32_t>(layer_gdn_idx[li]);
                uint32_t gdn_off = gdn_gi * 256u;
                auto& raw_dst = save_tree_buffers ? sq.gdn_raw_tree_all : gdn_raw_buf;
                uint32_t raw_off = save_tree_buffers ? gdn_off : 0u;
                auto& qkv_dst = save_tree_buffers ? sq.gdn_qkv_tree[li] : gdn_qkv_buf;
                auto& a_dst = save_tree_buffers ? sq.gdn_a_tree_all : gdn_a_buf;
                uint32_t a_off = save_tree_buffers ? gdn_gi : 0u;
                auto& b_dst = save_tree_buffers ? sq.gdn_b_tree[li] : gdn_b_buf;
                bool fuse_wba = (mt == 1u && lw.gdn_wqkvg.loaded && lw.gdn_wba.loaded && !lw.gdn_wba.rm_tiled && grid_size.x >= 3u);
                if (fuse_wba) {
                    out.push_back(wl_mm_bank_split3(cur_b, lw.gdn_wqkvg, raw_dst, gdn_z_b, gdn_z_b, lw.gdn_wqkv.nt, 0xFFFFFFFFu, raw_off, &lw.gdn_wba, b_dst, a_dst, a_off));
                } else {
                    if (mt == 1u && lw.gdn_wqkvg.loaded) {
                        out.push_back(wl_mm_bank_split3(cur_b, lw.gdn_wqkvg, raw_dst, gdn_z_b, gdn_z_b, lw.gdn_wqkv.nt, 0xFFFFFFFFu, raw_off));
                    } else if (mt > 1u && raw_off == 0u && lw.gdn_wqkvg.loaded) {
                        out.push_back(wl_pf_blk(cur_b, lw.gdn_wqkvg, raw_dst, mt, gdn_z_b, gdn_z_b, lw.gdn_wqkv.nt, 0xFFFFFFFFu));
                    } else {
                        out.push_back(wl_dense(cur_b, lw.gdn_wqkv, raw_dst, mt, raw_off));
                        out.push_back(wl_dense(cur_b, lw.gdn_wgate, gdn_z_b, mt));
                    }
                    if (mt == 1u && lw.gdn_wba.loaded) {
                        out.push_back(wl_mm_bank_wba(cur_b, lw.gdn_wba, b_dst, a_dst, a_off));
                    } else if (mt > 1u && a_off == 0u && lw.gdn_wba.loaded) {
                        out.push_back(wl_pf_blk(cur_b, lw.gdn_wba, b_dst, mt, a_dst, a_dst, 1u, 0xFFFFFFFFu));
                    } else {
                        out.push_back(wl_dense(cur_b, lw.gdn_wbeta, b_dst, mt));
                        out.push_back(wl_dense(cur_b, lw.gdn_walpha, a_dst, mt, a_off));
                    }
                }
                out.push_back(wl_gdn_conv(raw_dst, lw.gdn_conv_w.buf, sq.gdn_conv_state_all, qkv_dst, mt, gdn_off, raw_off, is_tree));
                if (is_tree == 0u) {
                    out.push_back(wl_gdn_ab_prep(a_dst, b_dst, gdn_a_buf, gdn_b_buf, lw, mt));
                    out.push_back(wl_gdn_recur(qkv_dst, gdn_z_b, gdn_a_buf, gdn_b_buf, lw, sq.gdn_ssm_state_all, gdn_tree_states_buf, attn_out_b, m_tokens_rt, 0u, gdn_gi));
                } else {
                    out.push_back(wl_gdn_recur(qkv_dst, gdn_z_b, a_dst, b_dst, lw, sq.gdn_ssm_state_all, sq.gdn_uk_tree_all, attn_out_b, m_tokens_rt, is_tree, gdn_gi));
                }
                out.push_back(wl_dense(attn_out_b, lw.gdn_wo, delta_b, mt));
            } else if (lw.has_gqa) {
                if (mt == 1u && lw.gqa_wqkv.loaded) {
                    out.push_back(wl_mm_bank_split3(cur_b, lw.gqa_wqkv, gqa_qf_b, gqa_kr_b, gqa_vr_b, lw.gqa_wq.nt, lw.gqa_wq.nt + lw.gqa_wk.nt, 0u));
                } else if (mt > 1u && lw.gqa_wqkv.loaded) {
                    out.push_back(wl_pf_blk(cur_b, lw.gqa_wqkv, gqa_qf_b, mt, gqa_kr_b, gqa_vr_b, lw.gqa_wq.nt, lw.gqa_wq.nt + lw.gqa_wk.nt));
                } else {
                    out.push_back(wl_dense(cur_b, lw.gqa_wq, gqa_qf_b, mt));
                    out.push_back(wl_dense(cur_b, lw.gqa_wk, gqa_kr_b, mt));
                    out.push_back(wl_dense(cur_b, lw.gqa_wv, gqa_vr_b, mt));
                }
                if (mt > 1u) {
                    out.push_back(wl_gqa_kv_prep(lw, sq, li, mt));
                    out.push_back(wl_gqa_flash_pf(lw, sq, li, mt));
                } else {
                    uint32_t q_per_kv = (n_head_kv > 0) ? static_cast<uint32_t>(n_head / n_head_kv) : 1u;
                    bool use_splitk = (n_past_blks_rt != 0u && grid_size.x >= static_cast<uint32_t>(n_head_kv) * BH_GQA_SPLITK_S && grid_size.y >= q_per_kv);
                    if (use_splitk) {
                        out.push_back(wl_gqa_splitk(lw, sq, gqa_qf_b, gqa_kr_b, gqa_vr_b, li));
                        out.push_back(wl_gqa_reduce(gqa_qf_b, attn_out_b));
                    } else {
                        out.push_back(wl_gqa(lw, sq, gqa_qf_b, gqa_kr_b, gqa_vr_b, attn_out_b, li, mt, n_past_blks_rt));
                    }
                }
                out.push_back(wl_dense(attn_out_b, lw.gqa_wo, delta_b, mt));
            }

            bool ffn_norm_prefused = false;
            if (can_par_hc && !lw.has_ple) {
                out.push_back(wl_hc_inject_norm_par(st_cur, delta_b, ig_b, st_nxt, lw.hc_ffn_norm.buf, norm_b));
                std::swap(st_cur, st_nxt);
                ffn_norm_prefused = true;
            } else if (mt > 1u && et == 64u && hcm == 4u && !lw.has_ple) {
                out.push_back(wl_hc_inject_norm_pf(st_cur, delta_b, ig_b, st_nxt, lw.hc_ffn_norm.buf, norm_b, hcm, et, mt));
                std::swap(st_cur, st_nxt);
                ffn_norm_prefused = true;
            } else {
                out.push_back(wl_hc_inject(st_cur, delta_b, ig_b, st_nxt, hcm, et, mt));
                std::swap(st_cur, st_nxt);
            }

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

            if (!ffn_norm_prefused) {
                out.push_back(wl_hc_norm(st_cur, lw.hc_ffn_norm.buf, norm_b, hcm, et, mt));
            }
            if (can_fuse_du && !lw.hc_ffn_down.rm_tiled && lw.hc_ffn_down.kt == 256u && lw.hc_ffn_down.nt == 9u && lw.hc_ffn_down.sub_w == 1u && lw.hc_ffn_down.b_start_n[0] == 0u && lw.hc_ffn_down.b_nt[0] >= 1u && lw.hc_ffn_up.hc_up_mix_buf && lw.hc_ffn_down.is_bfp8 == lw.hc_ffn_up.is_bfp8) {
                out.push_back(wl_hc_down_up_mix(norm_b, lw.hc_ffn_down, lw.hc_ffn_up, ig_b, cur_b, inv_m));
            } else {
                if (mt == 1u) {
                    out.push_back(wl_mm_bank_hc_act(norm_b, lw.hc_ffn_down, hc_act_b, ig_b));
                } else if (lw.hc_ffn_down.sub_w == 1u && lw.hc_ffn_down.nt == 9u && grid_size.x >= 9u) {
                    out.push_back(wl_pf_blk_hc_act(norm_b, lw.hc_ffn_down, hc_act_b, ig_b, mt));
                } else {
                    out.push_back(wl_dense(norm_b, lw.hc_ffn_down, hc_down_buf, mt));
                    out.push_back(wl_hc_act(hc_down_buf, hc_act_b, ig_b, mt));
                }
                if (mt == 1u && lw.hc_ffn_up.hc_up_mix_buf) {
                    out.push_back(wl_hc_up_mix(hc_act_b, lw.hc_ffn_up, norm_b, cur_b, inv_m));
                } else if (mt > 1u && et == 64u && grid_size.x >= 8u && grid_size.y >= 8u && lw.hc_ffn_up.hc_up_mix_buf) {
                    out.push_back(wl_hc_up_mix_pf(hc_act_b, lw.hc_ffn_up, norm_b, cur_b, mt, inv_m));
                } else {
                    out.push_back(wl_dense(hc_act_b, lw.hc_ffn_up, hc_mix_buf, mt));
                    out.push_back(wl_hc_mix(norm_b, hc_mix_buf, cur_b, hcm, et, mt, inv_m));
                }
            }

            if (lw.has_moe) {
                uint32_t moe_sh = (!lw.has_sh_gated && lw.has_moe_shared_exp) ? 1u : 0u;
                uint32_t r_nt = std::max<uint32_t>(8u, lw.router.nt);
                bool can_fuse_router = (mt == 1u && !lw.router.rm_tiled && lw.router.sub_w == 1u && lw.router.kt <= 128u && grid_size.y >= BH_N_BANKS);
                if (const char* renv = std::getenv("RAD_TT_ROUTER_FUSED"); renv && renv[0] == '0') {
                    can_fuse_router = false;
                }
                if (can_fuse_router) {
                    for (uint32_t b = 0u; b < BH_N_BANKS; ++b) {
                        if (lw.router.b_nt[b] == 0u) can_fuse_router = false;
                    }
                }
                bool use_moe_fused_dec = (mt == 1u && grid_size.x >= 8u && grid_size.y >= 8u && et == 64u && n_ff_exp_tiles() == 16u);
                if (const char* fenv = std::getenv("RAD_TT_MOE_FUSED"); fenv && fenv[0] == '0') {
                    use_moe_fused_dec = false;
                }
                bool sh_fused_in_moe = false;
                if (mt > 1u) {
                    out.push_back(wl_dense(cur_b, lw.router, rl_b, mt));
                    out.push_back(wl_router_top8(mt, 0u, r_nt));
                    out.push_back(wl_router_pack(mt, moe_sh, 0u));
                    bool use_dist_x = (mt <= 182u && et == 64u && grid_size.x >= 11u && grid_size.y >= 10u);
                    if (const char* denv = std::getenv("RAD_TT_DIST_X"); denv && denv[0] == '0') {
                        use_dist_x = false;
                    }
                    if (use_dist_x) {
                        out.push_back(wl_moe_gu_bank(cur_b, lw, moe_act_b, 0u, mt));
                    } else {
                        out.push_back(wl_moe_gather_x(cur_b, mt));
                        out.push_back(wl_moe_gu_bank(moe_x_buf, lw, moe_act_b, 0u));
                    }
                    out.push_back(wl_moe_dn_bank(lw, moe_act_b, moe_down_b, 0u));
                    out.push_back(wl_moe_scatter(moe_down_b, moe_out_b, mt, moe_sh));
                } else if (use_moe_fused_dec) {
                    sh_fused_in_moe = lw.has_sh_gated && lw.has_sh_gu && lw.sh_down.loaded &&
                        !lw.sh_down.is_bfp8 && lw.sh_down.kt == 16u && lw.sh_down.nt == 64u &&
                        grid_size.x >= 9u &&
                        (lw.sh_down.rm_tiled || ((lw.sh_down.sub_w == 8u || lw.sh_down.sub_w == 4u) && lw.sh_down.b_nt[0] == 8u));
                    if (can_fuse_router) {
                        out.push_back(wl_router_fused_dec(cur_b, lw.router, rl_b, moe_sh, 0u));
                    } else {
                        out.push_back(wl_dense(cur_b, lw.router, rl_b, mt));
                        out.push_back(wl_router_bucket(rl_b, moe_sh, 0u, r_nt));
                    }
                    out.push_back(wl_moe_fused_dec(cur_b, lw, moe_out_b, sh_fused_in_moe ? sh_out_b : nullptr));
                } else {
                    if (can_fuse_router) {
                        out.push_back(wl_router_fused_dec(cur_b, lw.router, rl_b, moe_sh, 0u));
                    } else {
                        out.push_back(wl_dense(cur_b, lw.router, rl_b, mt));
                        out.push_back(wl_router_bucket(rl_b, moe_sh, 0u, r_nt));
                    }
                    out.push_back(wl_moe_gu_bank(cur_b, lw, moe_act_b, 1u));
                    out.push_back(wl_moe_dn_bank(lw, moe_act_b, moe_down_b, 1u));
                    out.push_back(wl_moe_scatter(moe_down_b, moe_out_b, mt, moe_sh));
                }
                if (lw.has_sh_gated) {
                    if (sh_fused_in_moe) {
                    } else if (mt == 1u && lw.has_sh_gu) {
                        out.push_back(wl_sh_gu_bank(cur_b, lw, sh_act_b));
                        out.push_back(wl_dense(sh_act_b, lw.sh_down, sh_out_b, mt));
                    } else if (mt > 1u && lw.has_sh_gu && grid_size.y >= BH_N_BANKS) {
                        out.push_back(wl_sh_gu_pf(cur_b, lw, sh_act_b, mt));
                        out.push_back(wl_dense(sh_act_b, lw.sh_down, sh_out_b, mt));
                    } else {
                        out.push_back(wl_dense(cur_b, lw.sh_gate, sh_gate_buf, mt));
                        out.push_back(wl_dense(cur_b, lw.sh_up, sh_up_buf, mt));
                        out.push_back(wl_swiglu(sh_gate_buf, sh_up_buf, sh_act_b, mt * n_ff_sh_tiles()));
                        out.push_back(wl_dense(sh_act_b, lw.sh_down, sh_out_b, mt));
                    }
                    if (can_par_hc && li + 1 < n_layers) {
                        out.push_back(wl_hc_post_ffn_norm_par(rl_b, moe_out_b, sh_out_b, ig_b, st_cur, st_nxt, layers[li + 1].hc_attn_norm.buf, norm_b));
                        attn_norm_prefused = true;
                    } else if (can_par_hc && li + 1 == n_layers && out_hc_norm.loaded && out_hc_down.loaded && out_hc_up.loaded) {
                        out.push_back(wl_hc_post_ffn_norm_par(rl_b, moe_out_b, sh_out_b, ig_b, st_cur, st_nxt, out_hc_norm.buf, norm_b));
                        out_hc_norm_prefused = true;
                    } else if (mt > 1u && et == 64u && hcm == 4u && li + 1 < n_layers) {
                        out.push_back(wl_hc_post_ffn_norm_pf(rl_b, moe_out_b, sh_out_b, ig_b, st_cur, st_nxt, layers[li + 1].hc_attn_norm.buf, norm_b, hcm, et, mt, r_nt));
                        attn_norm_prefused = true;
                    } else if (mt > 1u && et == 64u && hcm == 4u && li + 1 == n_layers && out_hc_norm.loaded && out_hc_down.loaded && out_hc_up.loaded) {
                        out.push_back(wl_hc_post_ffn_norm_pf(rl_b, moe_out_b, sh_out_b, ig_b, st_cur, st_nxt, out_hc_norm.buf, norm_b, hcm, et, mt, r_nt));
                        out_hc_norm_prefused = true;
                    } else {
                        out.push_back(wl_hc_post_ffn(rl_b, moe_out_b, sh_out_b, ig_b, st_cur, st_nxt, hcm, et, mt, r_nt));
                    }
                } else {
                    out.push_back(wl_hc_inject(st_cur, moe_out_b, ig_b, st_nxt, hcm, et, mt));
                }
                std::swap(st_cur, st_nxt);
            }
        }

        if (update_ds_kv && mt == 1u && has_dstreamer && captured_tap_cnt >= tap_layers.size() && !tap_layers.empty()) {
            append_ds_kv_project(out, sq, 0u);
        }

        if (out_hc_norm.loaded && out_hc_down.loaded && out_hc_up.loaded) {
            if (!out_hc_norm_prefused) {
                out.push_back(wl_hc_norm(st_cur, out_hc_norm.buf, norm_b, hcm, et, mt));
            }
            if (can_fuse_du && !out_hc_down.rm_tiled && out_hc_down.kt == 256u && out_hc_down.nt == 9u && out_hc_down.sub_w == 1u && out_hc_down.b_start_n[0] == 0u && out_hc_down.b_nt[0] >= 1u && out_hc_up.hc_up_mix_buf && out_hc_down.is_bfp8 == out_hc_up.is_bfp8) {
                out.push_back(wl_hc_down_up_mix(norm_b, out_hc_down, out_hc_up, ig_b, cur_b, inv_m));
            } else {
                if (mt == 1u) {
                    out.push_back(wl_mm_bank_hc_act(norm_b, out_hc_down, hc_act_b, ig_b));
                } else if (out_hc_down.sub_w == 1u && out_hc_down.nt == 9u && grid_size.x >= 9u) {
                    out.push_back(wl_pf_blk_hc_act(norm_b, out_hc_down, hc_act_b, ig_b, mt));
                } else {
                    out.push_back(wl_dense(norm_b, out_hc_down, hc_down_buf, mt));
                    out.push_back(wl_hc_act(hc_down_buf, hc_act_b, ig_b, mt));
                }
                if (mt == 1u && out_hc_up.hc_up_mix_buf) {
                    out.push_back(wl_hc_up_mix(hc_act_b, out_hc_up, norm_b, cur_b, inv_m));
                } else if (mt > 1u && et == 64u && grid_size.x >= 8u && grid_size.y >= 8u && out_hc_up.hc_up_mix_buf) {
                    out.push_back(wl_hc_up_mix_pf(hc_act_b, out_hc_up, norm_b, cur_b, mt, inv_m));
                } else {
                    out.push_back(wl_dense(hc_act_b, out_hc_up, hc_mix_buf, mt));
                    out.push_back(wl_hc_mix(norm_b, hc_mix_buf, cur_b, hcm, et, mt, inv_m));
                }
            }
        } else {
            out.push_back(wl_hc_mix(st_cur, zero_hc_buf, cur_b, hcm, et, mt, inv_m_zero_sig));
        }
        out.push_back(wl_hc_norm(cur_b, out_norm.buf, out_norm_b, 1u, et, mt));
        if (run_lmhead_inline && lm_head.loaded) {
            append_lmhead(out, out_norm_b, m_tokens_rt, true);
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
        auto& stage = ctrl_stage_ring[ctrl_stage_idx];
        ctrl_stage_idx = (ctrl_stage_idx + 1u) & 63u;
        if (stage.size() != sizeof(BhCtrlHeader) / 4u) {
            stage.assign(sizeof(BhCtrlHeader) / 4u, 0u);
        }
        std::memcpy(stage.data(), &hdr, sizeof(BhCtrlHeader));
        auto& cq = dev->mesh_command_queue(0);
        distributed::EnqueueWriteMeshBuffer(cq, ctrl_buf, stage, blocking);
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
        uint32_t et = embd_tiles();
        uint32_t ntaps = static_cast<uint32_t>(tap_layers.size());
        auto& cq = dev->mesh_command_queue(0);
        auto run_sync_blk = [&](const BhCtrlHeader& hdr) {
            write_ctrl(hdr, false);
            uint64_t key = static_cast<uint64_t>(seq_id);
            auto it = ds_sync_cache.find(key);
            if (it != ds_sync_cache.end()) {
                it->second.last_use = ++trace_clock;
                run_pack(it->second);
            } else {
                std::vector<distributed::MeshWorkload> wls;
                for (uint32_t ti = 0u; ti < ntaps; ++ti) {
                    wls.push_back(wl_ds_ring_slice(sq.ds_tap_ring, sq.tap_tree_all, ti, et, ti * et));
                }
                append_ds_kv_project(wls, sq, 0u);
                bool already_ran = false;
                auto& pack = get_or_build_custom_traced(ds_sync_cache, key, std::move(wls), already_ran);
                if (!already_ran) run_pack(pack);
            }
        };
        if (up_to_pos <= static_cast<int>(Q4_DS_RING_CAP)) {
            int start_blk = std::max(0, sq.ds_kv_synced_pos) / 32;
            int end_blk = (up_to_pos + 31) / 32;
            for (int blk = start_blk; blk < end_blk; ++blk) {
                uint32_t cnt = static_cast<uint32_t>(std::min(32, up_to_pos - blk * 32));
                BhCtrlHeader hdr{};
                hdr.m_tokens = cnt;
                hdr.kv_len = static_cast<uint32_t>(blk * 32);
                hdr.pos0 = static_cast<uint32_t>(blk * 32);
                hdr.is_tree = 0u;
                run_sync_blk(hdr);
            }
        } else {
            int ring_cap = static_cast<int>(Q4_DS_RING_CAP);
            int span = ring_cap - 4;
            int cur_slot = 4 + ((up_to_pos - 4) % span);
            for (int blk = 0; blk < static_cast<int>(Q4_DS_RING_TILES); ++blk) {
                BhCtrlHeader hdr{};
                hdr.m_tokens = 32u;
                hdr.kv_len = static_cast<uint32_t>(blk * 32);
                hdr.pos0 = static_cast<uint32_t>(blk * 32);
                hdr.is_tree = 2u;
                for (int r = 0; r < 32; ++r) {
                    int s = blk * 32 + r;
                    int orig_pos = s;
                    if (s >= 4) {
                        if (s < cur_slot) {
                            orig_pos = up_to_pos - (cur_slot - s);
                        } else {
                            orig_pos = up_to_pos - (cur_slot - 4) - (ring_cap - s);
                        }
                    }
                    hdr.pos_ids[r] = orig_pos;
                }
                run_sync_blk(hdr);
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
    bool use_l1 = false;
    std::shared_ptr<distributed::MeshBuffer> l1_buf;
    if (prefer_l1 && !force_dram_rm && (rad_tt_l1_bytes_allocated() + l1_need) <= Q4_L1_CAP_BYTES) {
        try {
            l1_buf = q4_make_l1(eng->dev, l1_need, tile_bytes);
            use_l1 = true;
        } catch (const std::exception&) {
            l1_buf.reset();
            use_l1 = false;
        }
    }
    bool use_rm_tiled = use_l1 || force_dram_rm;

    dst.n_out = n_out_pad;
    dst.n_in = n_in;
    dst.kt = kt;
    dst.nt = nt;
    dst.sub_w = sub_w;
    dst.tile_bytes = tile_bytes;
    dst.is_bfp8 = is_bfp8;
    dst.is_l1 = false;
    dst.rm_tiled = use_rm_tiled;

    if (use_rm_tiled) {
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
        dst.buf = use_l1 ? l1_buf : q4_make_dram(eng->dev, n_bytes, tile_bytes);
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
            uint32_t base_s = n_blk / 8u;
            uint32_t rem_s = n_blk % 8u;
            uint32_t cur_local_t = 0u;
            for (uint32_t s = 0u; s < 8u; ++s) {
                uint32_t sb = base_s + ((s < rem_s) ? 1u : 0u);
                uint32_t span = sb * sub_w;
                uint32_t avail = (dst.b_nt[b] > cur_local_t) ? (dst.b_nt[b] - cur_local_t) : 0u;
                uint32_t cnt = std::min(span, avail);
                dst.lm_cores[b * 8u + s] = LmSubCore{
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
    eng->kv_tq_bits = (max_ctx > 32768) ? 4 : 0;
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

    if (slot_id == BH_SLOT_DS_Q || slot_id == BH_SLOT_DS_K || slot_id == BH_SLOT_DS_V) {
        if (layer_idx < 0) return -1;
        if (layer_idx >= static_cast<int>(eng->ds_layers.size())) {
            eng->ds_layers.resize(static_cast<size_t>(layer_idx + 1));
        }
        auto& d = eng->ds_layers[layer_idx];
        auto copy_to_f32 = [&](std::vector<float>& dst_v) {
            size_t cnt = static_cast<size_t>(n_out) * static_cast<size_t>(n_in);
            dst_v.resize(cnt);
            if (w_f32) {
                std::memcpy(dst_v.data(), w_f32, cnt * sizeof(float));
            } else {
                for (size_t i = 0u; i < cnt; ++i) dst_v[i] = q4_bf16_to_f32(w_bf16[i]);
            }
        };
        if (slot_id == BH_SLOT_DS_Q) {
            if (eng->n_head > 0) {
                int dh = n_out / eng->n_head;
                if (dh >= 32) eng->ds_d_tiles = static_cast<uint32_t>(dh / 32);
            }
            copy_to_f32(d.stage_q);
            d.stage_q_out = n_out;
            d.stage_qkv_in = n_in;
            return 0;
        }
        if (slot_id == BH_SLOT_DS_K) {
            copy_to_f32(d.stage_k);
            d.stage_k_out = n_out;
            return 0;
        }
        if (!d.stage_q.empty() && !d.stage_k.empty() && d.stage_qkv_in == n_in &&
            (d.stage_q_out % 32) == 0 && (d.stage_k_out % 32) == 0 && (n_out % 32) == 0) {
            std::vector<float> v_f32;
            copy_to_f32(v_f32);
            std::vector<float> qkv_f32;
            qkv_f32.reserve(d.stage_q.size() + d.stage_k.size() + v_f32.size());
            qkv_f32.insert(qkv_f32.end(), d.stage_q.begin(), d.stage_q.end());
            qkv_f32.insert(qkv_f32.end(), d.stage_k.begin(), d.stage_k.end());
            qkv_f32.insert(qkv_f32.end(), v_f32.begin(), v_f32.end());
            int qkv_out = d.stage_q_out + d.stage_k_out + n_out;
            int rc_qkv = q4_upload_dense_internal(eng, d.qkv, qkv_f32.data(), nullptr, 0, qkv_out, qkv_out, n_in, is_bfp8, prefer_l1, false, false);
            if (rc_qkv != 0) return rc_qkv;
            std::vector<float> kv_f32;
            kv_f32.reserve(d.stage_k.size() + v_f32.size());
            kv_f32.insert(kv_f32.end(), d.stage_k.begin(), d.stage_k.end());
            kv_f32.insert(kv_f32.end(), v_f32.begin(), v_f32.end());
            int kv_out = d.stage_k_out + n_out;
            int rc_kv = q4_upload_dense_internal(eng, d.kv, kv_f32.data(), nullptr, 0, kv_out, kv_out, n_in, is_bfp8, prefer_l1, false, false);
            std::vector<float>().swap(d.stage_q);
            std::vector<float>().swap(d.stage_k);
            return rc_kv;
        }
        int rc_q = d.stage_q.empty() ? 0 : q4_upload_dense_internal(eng, d.q, d.stage_q.data(), nullptr, 0, d.stage_q_out, d.stage_q_out, d.stage_qkv_in, is_bfp8, prefer_l1, false, false);
        int rc_k = d.stage_k.empty() ? 0 : q4_upload_dense_internal(eng, d.k, d.stage_k.data(), nullptr, 0, d.stage_k_out, d.stage_k_out, n_in, is_bfp8, prefer_l1, false, false);
        std::vector<float>().swap(d.stage_q);
        std::vector<float>().swap(d.stage_k);
        if (rc_q != 0) return rc_q;
        if (rc_k != 0) return rc_k;
        return q4_upload_dense_internal(eng, d.v, w_f32, w_bf16, 0, n_out, n_out, n_in, is_bfp8, prefer_l1, false, false);
    }

    if (slot_id == BH_SLOT_DS_GATE || slot_id == BH_SLOT_DS_UP) {
        if (layer_idx < 0) return -1;
        if (layer_idx >= static_cast<int>(eng->ds_layers.size())) {
            eng->ds_layers.resize(static_cast<size_t>(layer_idx + 1));
        }
        auto& d = eng->ds_layers[layer_idx];
        uint32_t nt_ff = static_cast<uint32_t>((n_out + 31) / 32);
        uint32_t kt_ff = static_cast<uint32_t>((n_in + 31) / 32);
        if (slot_id == BH_SLOT_DS_GATE) {
            eng->ds_n_ff_tiles = nt_ff;
            if ((nt_ff % 16u) == 0u && kt_ff <= 64u) {
                size_t cnt = static_cast<size_t>(n_out) * static_cast<size_t>(n_in);
                d.stage_gate.resize(cnt);
                if (w_f32) {
                    std::memcpy(d.stage_gate.data(), w_f32, cnt * sizeof(float));
                } else {
                    for (size_t i = 0u; i < cnt; ++i) d.stage_gate[i] = q4_bf16_to_f32(w_bf16[i]);
                }
                d.stage_gate_out = n_out;
                d.stage_gate_in = n_in;
                return 0;
            }
        } else if (!d.stage_gate.empty() && d.stage_gate_out == n_out && d.stage_gate_in == n_in && (nt_ff % 16u) == 0u && kt_ff <= 64u) {
            uint32_t ppb = nt_ff / 16u;
            uint32_t gu_tb = is_bfp8 ? Q4_TILE_BFP8 : Q4_TILE_BFP4;
            std::array<std::vector<uint8_t>, 8> banks;
            for (uint32_t b = 0u; b < BH_N_BANKS; ++b) {
                banks[b].assign(static_cast<size_t>(ppb) * kt_ff * 4u * gu_tb, 0u);
            }
            auto pack_b = [&](uint32_t b) {
                std::vector<float> tile_f(1024u, 0.0f);
                uint8_t* p = banks[b].data();
                for (uint32_t pi = 0u; pi < ppb; ++pi) {
                    uint32_t tn0 = (b * ppb + pi) * 2u;
                    uint32_t tn1 = tn0 + 1u;
                    for (uint32_t k = 0u; k < kt_ff; ++k) {
                        q4_pack_single_tile(d.stage_gate.data(), nullptr, 0, n_out, n_in, static_cast<int>(k), static_cast<int>(tn0), is_bfp8, tile_f.data(), p);
                        p += gu_tb;
                        q4_pack_single_tile(d.stage_gate.data(), nullptr, 0, n_out, n_in, static_cast<int>(k), static_cast<int>(tn1), is_bfp8, tile_f.data(), p);
                        p += gu_tb;
                        q4_pack_single_tile(w_f32, w_bf16, 0, n_out, n_in, static_cast<int>(k), static_cast<int>(tn0), is_bfp8, tile_f.data(), p);
                        p += gu_tb;
                        q4_pack_single_tile(w_f32, w_bf16, 0, n_out, n_in, static_cast<int>(k), static_cast<int>(tn1), is_bfp8, tile_f.data(), p);
                        p += gu_tb;
                    }
                }
            };
            std::vector<std::thread> ts;
            for (uint32_t b = 0u; b < BH_N_BANKS; ++b) ts.emplace_back(pack_b, b);
            for (auto& t : ts) t.join();
            uint64_t gu_bytes = 0u;
            std::vector<uint32_t> striped = q4_stripe_8banks(banks, gu_bytes);
            d.gu_buf = q4_make_dram(eng->dev, gu_bytes, BH_BANK_PAGE);
            rad_tt_shared_wake_and_touch(eng->dev_id);
            auto& cq = eng->dev->mesh_command_queue(0);
            distributed::EnqueueWriteMeshBuffer(cq, d.gu_buf, striped, true);
            rad_tt_shared_add_dram_bytes(d.gu_buf->size());
            d.gu_kt = kt_ff;
            d.gu_pairs_per_bank = ppb;
            d.gu_is_bfp8 = is_bfp8;
            d.gu_tile_bytes = gu_tb;
            std::vector<float>().swap(d.stage_gate);
            return 0;
        }
    }

    DenseWeight* slot = eng->get_dense_slot(layer_idx, slot_id);
    if (!slot) return -1;

    int n_out_pad = n_out;
    if (slot_id == BH_SLOT_OUT_HC_DOWN && n_out == eng->hc_low_rank && ((n_out + 31) / 32) == 8) {
        n_out_pad = eng->hc_low_rank + 32;
    }
    bool is_lm = (slot_id == BH_SLOT_LM_HEAD);
    int rc = q4_upload_dense_internal(eng, *slot, w_f32, w_bf16, 0, n_out, n_out_pad, n_in, is_bfp8, prefer_l1, is_lm, false);
    if (rc != 0) return rc;

    if ((slot_id == BH_SLOT_HC_ATTN_UP || slot_id == BH_SLOT_HC_FFN_UP || slot_id == BH_SLOT_OUT_HC_UP) &&
        n_out == 8192 && n_in == 256) {
        uint32_t tb = is_bfp8 ? Q4_TILE_BFP8 : Q4_TILE_BFP4;
        std::array<std::vector<uint8_t>, 8> banks;
        for (uint32_t b = 0u; b < BH_N_BANKS; ++b) {
            banks[b].assign(static_cast<size_t>(8u * 32u) * tb, 0u);
        }
        auto pack_b = [&](uint32_t b) {
            std::vector<float> tile_f(1024u, 0.0f);
            uint8_t* p = banks[b].data();
            for (uint32_t ti = 0u; ti < 8u; ++ti) {
                uint32_t td = b * 8u + ti;
                for (uint32_t ki = 0u; ki < 8u; ++ki) {
                    for (uint32_t s = 0u; s < 4u; ++s) {
                        q4_pack_single_tile(w_f32, w_bf16, 0, n_out, n_in, static_cast<int>(ki), static_cast<int>(s * 64u + td), is_bfp8, tile_f.data(), p);
                        p += tb;
                    }
                }
            }
        };
        std::vector<std::thread> ts;
        for (uint32_t b = 0u; b < BH_N_BANKS; ++b) ts.emplace_back(pack_b, b);
        for (auto& t : ts) t.join();
        uint64_t hm_bytes = 0u;
        std::vector<uint32_t> striped = q4_stripe_8banks(banks, hm_bytes);
        slot->hc_up_mix_buf = q4_make_dram(eng->dev, hm_bytes, BH_BANK_PAGE);
        rad_tt_shared_wake_and_touch(eng->dev_id);
        auto& cq = eng->dev->mesh_command_queue(0);
        distributed::EnqueueWriteMeshBuffer(cq, slot->hc_up_mix_buf, striped, true);
        rad_tt_shared_add_dram_bytes(slot->hc_up_mix_buf->size());
    }

    if (layer_idx >= 0 && layer_idx < eng->n_layers) {
        auto& l = eng->layers[layer_idx];
        if (slot_id == BH_SLOT_GDN_WQKV) {
            l.has_gdn = true;
            if (w_f32 && (n_out % 32) == 0) {
                l.stage_gdn_wqkv.assign(w_f32, w_f32 + static_cast<size_t>(n_out) * static_cast<size_t>(n_in));
                l.stage_gdn_qkv_out = n_out;
                l.stage_gdn_in = n_in;
            }
        }
        if (slot_id == BH_SLOT_GDN_WGATE && w_f32 && !l.stage_gdn_wqkv.empty() && l.stage_gdn_in == n_in && (n_out % 32) == 0) {
            std::vector<float> cat;
            cat.reserve(l.stage_gdn_wqkv.size() + static_cast<size_t>(n_out) * static_cast<size_t>(n_in));
            cat.insert(cat.end(), l.stage_gdn_wqkv.begin(), l.stage_gdn_wqkv.end());
            cat.insert(cat.end(), w_f32, w_f32 + static_cast<size_t>(n_out) * static_cast<size_t>(n_in));
            int tot_out = l.stage_gdn_qkv_out + n_out;
            q4_upload_dense_internal(eng, l.gdn_wqkvg, cat.data(), nullptr, 0, tot_out, tot_out, n_in, is_bfp8, prefer_l1, false, false);
            std::vector<float>().swap(l.stage_gdn_wqkv);
        }
        if (slot_id == BH_SLOT_GQA_WQ) {
            l.has_gqa = true;
            if (w_f32 && (n_out % 32) == 0) {
                l.stage_gqa_wq.assign(w_f32, w_f32 + static_cast<size_t>(n_out) * static_cast<size_t>(n_in));
                l.stage_gqa_q_out = n_out;
                l.stage_gqa_in = n_in;
            }
        }
        if (slot_id == BH_SLOT_GQA_WK && w_f32 && !l.stage_gqa_wq.empty() && l.stage_gqa_in == n_in && (n_out % 32) == 0) {
            l.stage_gqa_wk.assign(w_f32, w_f32 + static_cast<size_t>(n_out) * static_cast<size_t>(n_in));
            l.stage_gqa_k_out = n_out;
        }
        if (slot_id == BH_SLOT_GQA_WV && w_f32 && !l.stage_gqa_wq.empty() && !l.stage_gqa_wk.empty() && l.stage_gqa_in == n_in && (n_out % 32) == 0) {
            std::vector<float> cat;
            cat.reserve(l.stage_gqa_wq.size() + l.stage_gqa_wk.size() + static_cast<size_t>(n_out) * static_cast<size_t>(n_in));
            cat.insert(cat.end(), l.stage_gqa_wq.begin(), l.stage_gqa_wq.end());
            cat.insert(cat.end(), l.stage_gqa_wk.begin(), l.stage_gqa_wk.end());
            cat.insert(cat.end(), w_f32, w_f32 + static_cast<size_t>(n_out) * static_cast<size_t>(n_in));
            int tot_out = l.stage_gqa_q_out + l.stage_gqa_k_out + n_out;
            q4_upload_dense_internal(eng, l.gqa_wqkv, cat.data(), nullptr, 0, tot_out, tot_out, n_in, is_bfp8, prefer_l1, false, false);
            std::vector<float>().swap(l.stage_gqa_wq);
            std::vector<float>().swap(l.stage_gqa_wk);
        }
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

    if (layer_idx >= 0 && layer_idx < eng->n_layers) {
        auto& l = eng->layers[layer_idx];
        if (vec_id == BH_VEC_SH_GATE_W && l.sh_gate.loaded) l.has_sh_gated = true;
        if (vec_id == BH_VEC_GDN_SSM_A) l.ssm_a_host.assign(data, data + n_elems);
        if (vec_id == BH_VEC_GDN_SSM_DT) l.ssm_dt_host.assign(data, data + n_elems);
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

int rad_tt_qwen4_upload_ds_lm_head(
    int64_t handle,
    const uint16_t* w_bf16,
    const int32_t* id_map,
    int n_sub,
    int n_in,
    int fmt_bfp8
) {
    auto* eng = q4_find(handle);
    if (!eng || !w_bf16 || !id_map || n_sub <= 0 || n_in <= 0) return -1;
    int n_out_pad = ((n_sub + 255) / 256) * 256;
    int rc = q4_upload_dense_internal(eng, eng->ds_lm_head, nullptr, w_bf16, 0, n_sub, n_out_pad, n_in, fmt_bfp8 != 0, false, true, false);
    if (rc != 0) return rc;
    eng->ds_lm_id_map.assign(id_map, id_map + n_sub);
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

    if (eng->kv_tq_bits == 0 && eng->max_ctx > 32768) {
        eng->kv_tq_bits = 4;
    }
    eng->layer_gqa_idx.assign(static_cast<size_t>(eng->n_layers), -1);
    eng->n_gqa_layers = 0u;
    for (int li = 0; li < eng->n_layers; ++li) {
        if (eng->layers[li].has_gqa) {
            eng->layer_gqa_idx[li] = static_cast<int>(eng->n_gqa_layers++);
        }
    }

    std::vector<uint16_t> rope = q4_build_rope_table(eng->rope_dim, eng->rope_theta);
    eng->cos_sin_rope_buf = q4_make_dram(eng->dev, static_cast<uint64_t>(rope.size()) * 2u, Q4_TILE_BF16);
    auto& cq = eng->dev->mesh_command_queue(0);
    distributed::EnqueueWriteMeshBuffer(cq, eng->cos_sin_rope_buf, rope, true);
    if (eng->has_dstreamer) {
        int ds_rope_dim = static_cast<int>(eng->ds_d_tiles * 32u);
        std::vector<uint16_t> ds_rope = q4_build_ds_rope_table(ds_rope_dim, eng->rope_theta);
        eng->ds_cos_sin_rope_buf = q4_make_dram(eng->dev, static_cast<uint64_t>(ds_rope.size()) * 2u, Q4_TILE_BF16);
        distributed::EnqueueWriteMeshBuffer(cq, eng->ds_cos_sin_rope_buf, ds_rope, true);
    }
    std::vector<uint16_t> fwht_h32 = q4_build_fwht_h32();
    eng->fwht_h32_buf = q4_make_dram(eng->dev, static_cast<uint64_t>(fwht_h32.size()) * 2u, Q4_TILE_BF16);
    distributed::EnqueueWriteMeshBuffer(cq, eng->fwht_h32_buf, fwht_h32, true);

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
    eng->gqa_vr_buf = mk(static_cast<uint64_t>(cm) * 16u * Q4_TILE_BF16, Q4_TILE_BF16);
    uint32_t kvm_fin = eng->kv_mode_u32();
    if (kvm_fin == 4u) {
        eng->gqa_k_rope_buf = mk(static_cast<uint64_t>(cm) * 16u * Q4_TILE_BFP4, Q4_TILE_BFP4);
        eng->gqa_v_rot_buf = mk(static_cast<uint64_t>(cm) * 16u * Q4_TILE_BFP4, Q4_TILE_BFP4);
    } else if (kvm_fin == 3u) {
        eng->gqa_k_rope_buf = mk(static_cast<uint64_t>(cm) * 2u * BH_TQ3_BLK_BYTES, BH_TQ3_BLK_BYTES);
        eng->gqa_v_rot_buf = mk(static_cast<uint64_t>(cm) * 2u * BH_TQ3_BLK_BYTES, BH_TQ3_BLK_BYTES);
    } else {
        eng->gqa_k_rope_buf = mk(static_cast<uint64_t>(cm) * 16u * Q4_TILE_BF16, Q4_TILE_BF16);
        eng->gqa_v_rot_buf = eng->gqa_vr_buf;
    }
    eng->gqa_splitk_buf = mk(static_cast<uint64_t>(eng->n_head) * BH_GQA_SPLITK_S * 10u * Q4_TILE_BF16, Q4_TILE_BF16);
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
    eng->lm_partial_top1_buf = mk(static_cast<uint64_t>(BH_LMHEAD_CORES) * BH_LM_TOP1_PAGE_BYTES, BH_LM_TOP1_PAGE_BYTES);
    eng->lm_out_buf = mk(sizeof(BhLmHeadOut), sizeof(BhLmHeadOut));
    eng->tap_tmp_buf = mk(static_cast<uint64_t>(cm) * et * Q4_TILE_BF16, Q4_TILE_BF16);

    uint64_t l1_1t_need = static_cast<uint64_t>(hct * 3u + et * 5u + 8u + 1u + 128u + n_ff_sh_t + 9u + 416u) * Q4_TILE_BF16;
    if (rad_tt_l1_bytes_allocated() + l1_1t_need <= Q4_L1_CAP_BYTES) {
        try {
            uint64_t added_l1 = 0u;
            auto mk_l1 = [&](uint64_t tiles) {
                auto b = q4_make_l1(eng->dev, tiles * Q4_TILE_BF16, Q4_TILE_BF16);
                added_l1 += b->size();
                return b;
            };
            eng->streams_a_1t = mk_l1(hct);
            eng->streams_b_1t = mk_l1(hct);
            eng->norm_buf_1t = mk_l1(hct);
            eng->cur_buf_1t = mk_l1(et);
            eng->delta_buf_1t = mk_l1(et);
            eng->hc_act_buf_1t = mk_l1(8u);
            eng->ig_buf_1t = mk_l1(1u);
            eng->attn_out_buf_1t = mk_l1(128u);
            eng->moe_out_buf_1t = mk_l1(et);
            eng->sh_out_buf_1t = mk_l1(et);
            eng->sh_act_buf_1t = mk_l1(n_ff_sh_t);
            eng->router_logits_buf_1t = mk_l1(9u);
            eng->out_normed_1t = mk_l1(et);
            eng->gdn_z_buf_1t = mk_l1(128u);
            eng->gqa_qf_buf_1t = mk_l1(256u);
            eng->gqa_kr_buf_1t = mk_l1(16u);
            eng->gqa_vr_buf_1t = mk_l1(16u);
            rad_tt_shared_add_l1_bytes(added_l1);
        } catch (const std::exception&) {
            eng->streams_a_1t.reset();
            eng->streams_b_1t.reset();
            eng->norm_buf_1t.reset();
            eng->cur_buf_1t.reset();
            eng->delta_buf_1t.reset();
            eng->hc_act_buf_1t.reset();
            eng->ig_buf_1t.reset();
            eng->attn_out_buf_1t.reset();
            eng->moe_out_buf_1t.reset();
            eng->sh_out_buf_1t.reset();
            eng->sh_act_buf_1t.reset();
            eng->router_logits_buf_1t.reset();
            eng->out_normed_1t.reset();
            eng->gdn_z_buf_1t.reset();
            eng->gqa_qf_buf_1t.reset();
            eng->gqa_kr_buf_1t.reset();
            eng->gqa_vr_buf_1t.reset();
        }
    }

    bool skip_moe_b16_l1 = (eng->grid_size.x >= 8u && eng->grid_size.y >= 8u);
    if (const char* fenv = std::getenv("RAD_TT_MOE_FUSED"); fenv && fenv[0] == '0') {
        skip_moe_b16_l1 = false;
    }
    uint64_t moe_b16_l1_need = static_cast<uint64_t>(129u * 16u + 129u * 64u) * Q4_TILE_BF16;
    if (!skip_moe_b16_l1 && rad_tt_l1_bytes_allocated() + moe_b16_l1_need <= Q4_L1_CAP_BYTES) {
        try {
            auto ma = q4_make_l1(eng->dev, 129ULL * 16ULL * Q4_TILE_BF16, Q4_TILE_BF16);
            auto md = q4_make_l1(eng->dev, 129ULL * 64ULL * Q4_TILE_BF16, Q4_TILE_BF16);
            eng->moe_act_buf_b16 = ma;
            eng->moe_down_buf_b16 = md;
            rad_tt_shared_add_l1_bytes(ma->size() + md->size());
        } catch (const std::exception&) {
            eng->moe_act_buf_b16.reset();
            eng->moe_down_buf_b16.reset();
        }
    }

    if (eng->has_dstreamer && eng->ds_n_layers > 0) {
        uint32_t d_q_tiles = static_cast<uint32_t>(eng->n_head) * eng->ds_d_tiles;
        uint32_t d_kv_tiles = static_cast<uint32_t>(eng->n_head_kv) * eng->ds_d_tiles;
        uint32_t d_ff_tiles = std::max(1u, eng->ds_n_ff_tiles);
        uint32_t n_groups = static_cast<uint32_t>(eng->n_embd / std::max(1, eng->ds_group_size));
        uint32_t dyn_tiles = std::max(1u, (4u * n_groups + 31u) / 32u);
        uint32_t rank_tiles = std::max(1u, static_cast<uint32_t>((eng->ds_rank + 31) / 32));
        uint64_t ds_l1_need = static_cast<uint64_t>(et * 10u + d_kv_tiles * 4u + d_q_tiles * 4u + dyn_tiles + d_ff_tiles) * Q4_TILE_BF16;
        bool ds_use_l1 = (rad_tt_l1_bytes_allocated() + ds_l1_need <= Q4_L1_CAP_BYTES);
        uint64_t ds_added_l1 = 0u;
        auto mk_ds = [&](uint64_t tiles) {
            if (ds_use_l1) {
                try {
                    auto b = q4_make_l1(eng->dev, tiles * Q4_TILE_BF16, Q4_TILE_BF16);
                    ds_added_l1 += b->size();
                    return b;
                } catch (const std::exception&) {
                    ds_use_l1 = false;
                }
            }
            return mk(tiles * Q4_TILE_BF16, Q4_TILE_BF16);
        };
        eng->ds_fc_a_buf = mk_ds(et);
        eng->ds_fc_b_buf = mk_ds(et);
        eng->ds_fc_norm_buf = mk_ds(et);
        eng->ds_k_tmp_buf = mk_ds(d_kv_tiles);
        eng->ds_k_normed_buf = mk_ds(d_kv_tiles);
        eng->ds_k_rope_buf = mk_ds(d_kv_tiles);
        eng->ds_v_tmp_buf = mk_ds(d_kv_tiles);
        eng->ds_x_a_buf = mk_ds(et);
        eng->ds_x_b_buf = mk_ds(et);
        eng->ds_x_norm_buf = mk_ds(et);
        eng->ds_dyn_buf = mk_ds(dyn_tiles);
        eng->ds_x_conv_buf = mk_ds(et);
        eng->ds_q_raw_buf = mk_ds(d_q_tiles);
        eng->ds_q_buf = mk_ds(d_q_tiles);
        eng->ds_q_rope_buf = mk_ds(d_q_tiles);
        eng->ds_attn_buf = mk_ds(d_q_tiles);
        eng->ds_o_buf = mk_ds(et);
        eng->ds_gate_buf = mk(d_ff_tiles * Q4_TILE_BF16, Q4_TILE_BF16);
        eng->ds_up_buf = mk(d_ff_tiles * Q4_TILE_BF16, Q4_TILE_BF16);
        eng->ds_act_buf = mk_ds(d_ff_tiles);
        eng->ds_ffn_buf = mk_ds(et);
        eng->ds_out_norm_buf = mk_ds(et);
        eng->ds_h_proj_buf = mk(rank_tiles * Q4_TILE_BF16, Q4_TILE_BF16);
        eng->ds_tap_tile_buf = mk(et * Q4_TILE_BF16, Q4_TILE_BF16);
        if (ds_added_l1 > 0u) {
            rad_tt_shared_add_l1_bytes(ds_added_l1);
        }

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

    eng->layer_gdn_idx.assign(static_cast<size_t>(eng->n_layers), -1);
    eng->n_gdn_layers = 0u;
    for (int li = 0; li < eng->n_layers; ++li) {
        if (eng->layers[li].has_gdn) {
            eng->layer_gdn_idx[li] = static_cast<int>(eng->n_gdn_layers++);
        }
    }
    if (eng->n_gdn_layers > 0u) {
        uint32_t adt_bytes = eng->n_gdn_layers * 256u;
        std::vector<float> adt_tbl(static_cast<size_t>(eng->n_gdn_layers) * 64u, 0.0f);
        for (int li = 0; li < eng->n_layers; ++li) {
            int gi = eng->layer_gdn_idx[li];
            if (gi < 0) continue;
            const auto& l = eng->layers[li];
            for (int v = 0; v < 32 && v < static_cast<int>(l.ssm_a_host.size()); ++v) {
                adt_tbl[static_cast<size_t>(gi) * 64u + static_cast<size_t>(v)] = l.ssm_a_host[v];
            }
            for (int v = 0; v < 32 && v < static_cast<int>(l.ssm_dt_host.size()); ++v) {
                adt_tbl[static_cast<size_t>(gi) * 64u + 32u + static_cast<size_t>(v)] = l.ssm_dt_host[v];
            }
        }
        eng->gdn_adt_table_buf = mk(adt_bytes, adt_bytes);
        distributed::EnqueueWriteMeshBuffer(cq, eng->gdn_adt_table_buf, adt_tbl, true);

        std::vector<uint16_t> wy_masks(10u * 1024u, 0u);
        for (uint32_t i = 0u; i < 32u; ++i) {
            wy_masks[bh_tile_elem_off(i, i)] = 0x3F80u;
        }
        const uint32_t wy_szs[5] = {1u, 2u, 4u, 8u, 16u};
        for (uint32_t k = 0u; k < 5u; ++k) {
            uint32_t sz = wy_szs[k];
            uint16_t* mt_p = wy_masks.data() + (k + 1u) * 1024u;
            for (uint32_t b0 = 0u; b0 < 32u; b0 += 2u * sz) {
                for (uint32_t r = b0 + sz; r < b0 + 2u * sz; ++r) {
                    for (uint32_t c = b0; c < b0 + sz; ++c) {
                        mt_p[bh_tile_elem_off(r, c)] = 0x3F80u;
                    }
                }
            }
        }
        uint16_t* tril_p = wy_masks.data() + 6u * 1024u;
        uint16_t* stril_p = wy_masks.data() + 7u * 1024u;
        for (uint32_t r = 0u; r < 32u; ++r) {
            tril_p[bh_tile_elem_off(r, r)] = 0x3F80u;
            for (uint32_t c = 0u; c < r; ++c) {
                uint32_t off = bh_tile_elem_off(r, c);
                tril_p[off] = 0x3F80u;
                stril_p[off] = 0x3F80u;
            }
        }
        uint16_t* last_row_p = wy_masks.data() + 8u * 1024u;
        uint16_t* col0_bc_p = wy_masks.data() + 9u * 1024u;
        for (uint32_t i = 0u; i < 32u; ++i) {
            last_row_p[bh_tile_elem_off(i, 31u)] = 0x3F80u;
            col0_bc_p[bh_tile_elem_off(0u, i)] = 0x3F80u;
        }
        eng->gdn_wy_masks_buf = mk(10u * Q4_TILE_BF16, Q4_TILE_BF16);
        distributed::EnqueueWriteMeshBuffer(cq, eng->gdn_wy_masks_buf, wy_masks, true);
    }

    uint64_t extra_dram = eng->cos_sin_rope_buf->size() + eng->fwht_h32_buf->size();
    if (eng->ds_cos_sin_rope_buf) extra_dram += eng->ds_cos_sin_rope_buf->size();
    rad_tt_shared_add_dram_bytes(scratch + extra_dram);
    distributed::Finish(cq);
    eng->init_seq_state(0);
    uint64_t dram_used = rad_tt_dram_bytes_allocated();
    uint64_t dram_total = 32ULL * 1024ULL * 1024ULL * 1024ULL;
    double used_gib = static_cast<double>(dram_used) / (1024.0 * 1024.0 * 1024.0);
    double free_gib = (dram_total > dram_used) ? (static_cast<double>(dram_total - dram_used) / (1024.0 * 1024.0 * 1024.0)) : 0.0;
    std::fprintf(stderr, "rad-tt-qwen4: finalized max_ctx=%d kv_mode=%s n_gqa=%u n_gdn=%u init_slabs=%u dram_used=%.2fGiB dram_free=%.2fGiB\n",
        eng->max_ctx,
        (eng->kv_tq_bits == 4) ? "tq4(BH-FWHT-BFP4)" : ((eng->kv_tq_bits == 3) ? "tq3(BH-TQ3)" : "bf16"),
        eng->n_gqa_layers, eng->n_gdn_layers, eng->seqs[0].allocated_kv_slabs, used_gib, free_gib);
    std::fflush(stderr);
    if (const char* penv = std::getenv("RAD_TT_PROF"); penv && penv[0] == '1') {
        std::fprintf(stderr, "PROF finalize l1_bytes=%.2fMB ds_lm=%d n_gdn=%u\n",
            static_cast<double>(rad_tt_l1_bytes_allocated()) / (1024.0 * 1024.0),
            eng->ds_lm_head.loaded ? static_cast<int>(eng->ds_lm_id_map.size()) : 0,
            eng->n_gdn_layers);
        std::fflush(stderr);
    }
    eng->finalized = true;
    return 0;
}

int rad_tt_qwen4_set_ds_causal(int64_t handle, int causal_block) {
    auto* eng = q4_find(handle);
    if (!eng) return -1;
    std::lock_guard<std::mutex> elk(eng->exec_mtx);
    eng->ds_causal_block = (causal_block != 0) ? 1u : 0u;
    return 0;
}

int rad_tt_qwen4_set_kv_tq_bits(int64_t handle, int kv_tq_bits) {
    auto* eng = q4_find(handle);
    if (!eng) return -1;
    std::lock_guard<std::mutex> elk(eng->exec_mtx);
    if (kv_tq_bits == 3 || kv_tq_bits == 4) {
        eng->kv_tq_bits = kv_tq_bits;
    } else {
        eng->kv_tq_bits = (eng->max_ctx > 32768) ? 4 : 0;
    }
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
    eng->ensure_kv_slabs(seq_id, static_cast<uint32_t>(pos0 + n_tok));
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
        hdr.ssm_in_slot = eng->seqs[seq_id].active_ssm_slot;
        for (int i = 0; i < cur_n; ++i) {
            hdr.tok_ids[i] = tok_ids[done + i];
            hdr.pos_ids[i] = cur_pos0 + i;
        }
        eng->write_ctrl(hdr, true);
        if (ple_emb_bf16) {
            eng->write_ple(ple_emb_bf16 + static_cast<size_t>(done) * eng->n_embd, cur_n, mt);
        }

        bool already_ran = false;
        auto t_pf0 = std::chrono::steady_clock::now();
        auto& pack = eng->get_or_build_prefill_traced(seq_id, mt, 0u, already_ran);
        if (!already_ran) {
            eng->run_pack(pack);
        }
        distributed::Finish(cq);
        if (const char* penv = std::getenv("RAD_TT_PROF"); penv && penv[0] == '1') {
            distributed::Finish(cq);
            double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_pf0).count();
            std::fprintf(stderr, "PROF prefill cur_n=%d mt=%u pos0=%d trace=%d already=%d ms=%.2f\n", cur_n, mt, cur_pos0, (int)pack.has_trace, (int)already_ran, ms);
            static int pf_dumped = 0;
            if (!already_ran && mt >= 32u && pf_dumped == 0) {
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
    eng->ensure_kv_slabs(seq_id, static_cast<uint32_t>(pos + 1));

    BhCtrlHeader hdr{};
    hdr.m_tokens = 1u;
    hdr.pos0 = static_cast<uint32_t>(pos);
    hdr.kv_len = static_cast<uint32_t>(pos);
    hdr.is_tree = 0u;
    hdr.ssm_in_slot = eng->seqs[seq_id].active_ssm_slot;
    hdr.tok_ids[0] = tok_id;
    hdr.pos_ids[0] = pos;
    eng->write_ctrl(hdr, false);
    if (ple_emb_bf16) eng->write_ple(ple_emb_bf16, 1, 1u);

    bool already_ran = false;
    uint32_t splitk_flag = (pos >= 4096) ? 1u : 0u;
    auto& pack = eng->get_or_build_traced(eng->decode_cache, seq_id, splitk_flag, 1u, 0u, false, already_ran);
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
    eng->ensure_kv_slabs(seq_id, static_cast<uint32_t>(pos0 + b + 32));

    BhCtrlHeader hdr{};
    hdr.m_tokens = static_cast<uint32_t>(b);
    hdr.pos0 = static_cast<uint32_t>(pos0);
    hdr.kv_len = static_cast<uint32_t>(pos0);
    hdr.is_tree = 1u;
    hdr.ssm_in_slot = eng->seqs[seq_id].active_ssm_slot;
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
    eng->seqs[seq_id].last_verify_was_chain = true;
    eng->seqs[seq_id].last_verify_was_tree = false;
    uint32_t tree_mode = 1u;
    uint32_t splitk_flag = (pos0 >= 4096) ? 1u : 0u;
    bool already_ran = false;
    auto t_v0 = std::chrono::steady_clock::now();
    auto& pack = eng->get_or_build_traced(eng->verify_b8_cache, seq_id, splitk_flag, b_bucket, tree_mode, true, already_ran);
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
    eng->ensure_kv_slabs(seq_id, static_cast<uint32_t>(pos0 + n_acc + 32));
    auto& sq = eng->seqs[seq_id];

    bool is_linear_path = true;
    for (int i = 0; i < n_acc; ++i) {
        if (path[i] != i) {
            is_linear_path = false;
            break;
        }
    }
    bool fast_gdn_commit = sq.last_verify_was_chain && eng->n_gdn_layers > 0u && eng->gdn_adt_table_buf != nullptr;
    bool tree_copy_commit = false;

    BhCtrlHeader hdr{};
    hdr.m_tokens = static_cast<uint32_t>(n_acc);
    hdr.pos0 = static_cast<uint32_t>(pos0);
    hdr.kv_len = static_cast<uint32_t>(pos0);
    hdr.is_tree = 1u;
    hdr.n_acc_prev = static_cast<uint32_t>(n_acc);
    hdr.ssm_in_slot = sq.active_ssm_slot;
    for (int i = 0; i < n_acc; ++i) hdr.prev_path[i] = path[i];
    eng->write_ctrl(hdr, false);

    sq.last_verify_was_chain = false;
    sq.last_verify_was_tree = false;

    uint64_t ckey = (static_cast<uint64_t>(seq_id) << 4) | (tree_copy_commit ? 8u : 0u) | (fast_gdn_commit ? 4u : 0u) | (is_linear_path ? 2u : 0u);
    auto t_c0 = std::chrono::steady_clock::now();
    bool c_has_trace = false;
    auto cit = eng->commit_cache.find(ckey);
    if (cit != eng->commit_cache.end()) {
        cit->second.last_use = ++eng->trace_clock;
        c_has_trace = cit->second.has_trace;
        eng->run_pack(cit->second);
    } else {
        std::vector<distributed::MeshWorkload> wls;
        if (fast_gdn_commit) {
            wls.push_back(eng->wl_gdn_commit_fast_all(sq));
            wls.push_back(eng->wl_gdn_conv_commit_all(sq));
        } else if (tree_copy_commit) {
            wls.push_back(eng->wl_gdn_commit_tree_copy_all(sq));
            wls.push_back(eng->wl_gdn_conv_commit_all(sq));
        }
        for (int li = 0; li < eng->n_layers; ++li) {
            const auto& lw = eng->layers[li];
            if (lw.has_gdn && !fast_gdn_commit && !tree_copy_commit) wls.push_back(eng->wl_gdn_commit(lw, sq, li, 32u));
            if (lw.has_gqa && !is_linear_path) wls.push_back(eng->wl_gqa_commit(sq, li));
            if (lw.has_ple) wls.push_back(eng->wl_ple_commit(eng->ctrl_buf, sq.ple_gvn_tree[li], sq.ple_conv_state[li]));
        }
        if (eng->has_dstreamer && !eng->tap_layers.empty()) {
            uint32_t et = eng->embd_tiles();
            uint32_t ntaps = static_cast<uint32_t>(eng->tap_layers.size());
            wls.push_back(eng->wl_ds_capture(sq.tap_tree_all, sq.ds_tap_ring, 0xFFFFFFFFu, ntaps, et, 1u, 1u));
            eng->append_ds_kv_project(wls, sq, 1u);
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

    bool use_shortlist = eng->ds_lm_head.loaded && !eng->ds_lm_id_map.empty();
    uint32_t d_q_tiles = static_cast<uint32_t>(eng->n_head) * eng->ds_d_tiles;
    uint32_t d_kv_tiles = static_cast<uint32_t>(eng->n_head_kv) * eng->ds_d_tiles;

    auto run_ds_pass_raw = [&](int cur_k, int pass_pos0, int n_prefix, const int32_t* prefix_toks, int slot_begin, BhLmHeadOut& lm_out, std::vector<uint16_t>& hp_tiles, bool& d_has_trace) {
        BhCtrlHeader hdr{};
        hdr.m_tokens = static_cast<uint32_t>(cur_k);
        hdr.pos0 = static_cast<uint32_t>(pass_pos0);
        hdr.kv_len = static_cast<uint32_t>(pos0);
        hdr.is_tree = 0u;
        for (int i = 0; i < cur_k; ++i) {
            hdr.tok_ids[i] = (i < n_prefix) ? prefix_toks[i] : mask_tok;
            hdr.pos_ids[i] = pass_pos0 + i;
        }
        eng->write_ctrl(hdr, false);

        uint64_t dkey = (static_cast<uint64_t>(seq_id) << 40) | (static_cast<uint64_t>(cur_k) << 20) | (static_cast<uint64_t>(slot_begin) << 4) | static_cast<uint64_t>(has_ring);
        auto dit = eng->ds_draft_cache.find(dkey);
        if (dit != eng->ds_draft_cache.end()) {
            dit->second.last_use = ++eng->trace_clock;
            d_has_trace = dit->second.has_trace;
            eng->run_pack(dit->second);
            static int ds_dumped = 0;
            if (ds_dumped == 0) {
                ds_dumped = 1;
                eng->profile_workloads_once("ds_draft", dit->second.workloads);
            }
        } else {
            std::vector<distributed::MeshWorkload> wls;
            wls.push_back(eng->wl_embed_hc(eng->ctrl_buf, eng->tok_embd_buf, eng->ds_x_a_buf, nullptr, static_cast<uint32_t>(cur_k)));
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
                if (d.qkv.loaded) {
                    wls.push_back(eng->wl_mm_bank_split3(attn_in, d.qkv, eng->ds_q_raw_buf, eng->ds_k_tmp_buf, eng->ds_v_tmp_buf, d_q_tiles, d_q_tiles + d_kv_tiles));
                } else {
                    wls.push_back(eng->wl_mm_bank(attn_in, d.q, eng->ds_q_raw_buf, nullptr, 0u, 0u, 0u));
                    wls.push_back(eng->wl_mm_bank(attn_in, d.k, eng->ds_k_tmp_buf, nullptr, 0u, 0u, 0u));
                    wls.push_back(eng->wl_mm_bank(attn_in, d.v, eng->ds_v_tmp_buf, nullptr, 0u, 0u, 0u));
                }
                auto q_src = eng->ds_q_raw_buf;
                auto k_src = eng->ds_k_tmp_buf;
                if (d.q_norm_rep && d.k_norm_rep && eng->ds_cos_sin_rope_buf && eng->ds_q_rope_buf && eng->ds_k_rope_buf && eng->ds_d_tiles == 4u) {
                    wls.push_back(eng->wl_ds_norm_rope_qk(
                        eng->ds_q_raw_buf, d.q_norm_rep, eng->ds_q_rope_buf,
                        eng->ds_k_tmp_buf, d.k_norm_rep, eng->ds_k_rope_buf,
                        static_cast<uint32_t>(eng->n_head), static_cast<uint32_t>(eng->n_head_kv), 0u));
                    q_src = eng->ds_q_rope_buf;
                    k_src = eng->ds_k_rope_buf;
                } else {
                    if (d.q_norm_rep) {
                        wls.push_back(eng->wl_hc_norm(eng->ds_q_raw_buf, d.q_norm_rep, eng->ds_q_buf, static_cast<uint32_t>(eng->n_head), eng->ds_d_tiles, 1u));
                        q_src = eng->ds_q_buf;
                    }
                    if (eng->ds_cos_sin_rope_buf && eng->ds_q_rope_buf) {
                        wls.push_back(eng->wl_ds_rope(q_src, eng->ds_q_rope_buf, static_cast<uint32_t>(eng->n_head), 0u));
                        q_src = eng->ds_q_rope_buf;
                    }
                    if (d.k_norm_rep) {
                        wls.push_back(eng->wl_hc_norm(eng->ds_k_tmp_buf, d.k_norm_rep, eng->ds_k_normed_buf, static_cast<uint32_t>(eng->n_head_kv), eng->ds_d_tiles, 1u));
                        k_src = eng->ds_k_normed_buf;
                    }
                    if (eng->ds_cos_sin_rope_buf && eng->ds_k_rope_buf) {
                        wls.push_back(eng->wl_ds_rope(k_src, eng->ds_k_rope_buf, static_cast<uint32_t>(eng->n_head_kv), 0u));
                        k_src = eng->ds_k_rope_buf;
                    }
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
                if (d.gu_buf) {
                    wls.push_back(eng->wl_ds_gu_swiglu(ffn_in, d, eng->ds_act_buf));
                } else {
                    wls.push_back(eng->wl_mm_bank(ffn_in, d.gate, eng->ds_gate_buf, nullptr, 0u, 0u, 0u));
                    wls.push_back(eng->wl_mm_bank(ffn_in, d.up, eng->ds_up_buf, nullptr, 0u, 0u, 0u));
                    wls.push_back(eng->wl_swiglu(eng->ds_gate_buf, eng->ds_up_buf, eng->ds_act_buf, d_ff_tiles));
                }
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
            eng->append_lmhead(
                wls,
                eng->ds_out_norm_buf,
                packed_rows,
                !has_sel,
                use_shortlist ? &eng->ds_lm_head : nullptr,
                use_shortlist ? static_cast<uint32_t>(eng->ds_lm_id_map.size()) : 0u);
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
        std::vector<distributed::ShardDataTransfer> lm_xfer = {
            distributed::ShardDataTransfer{distributed::MeshCoordinate(0, 0)}.host_data(lm_words.data())
        };
        cq.enqueue_read_shards(lm_xfer, eng->lm_out_buf, !has_sel);
        if (has_sel) {
            std::vector<distributed::ShardDataTransfer> hp_xfer = {
                distributed::ShardDataTransfer{distributed::MeshCoordinate(0, 0)}.host_data(hp_tiles.data())
            };
            cq.enqueue_read_shards(hp_xfer, eng->ds_h_proj_buf, true);
        }
        std::memcpy(&lm_out, lm_words.data(), sizeof(BhLmHeadOut));
        if (use_shortlist) {
            int map_sz = static_cast<int>(eng->ds_lm_id_map.size());
            for (int slot = slot_begin; slot < cur_k; ++slot) {
                int pid = lm_out.pred_toks[slot];
                if (pid >= 0 && pid < map_sz) {
                    lm_out.pred_toks[slot] = eng->ds_lm_id_map[pid];
                }
                if (has_sel) {
                    for (int k = 0; k < 16; ++k) {
                        int cid = lm_out.top16_ids[slot][k];
                        if (cid >= 0 && cid < map_sz) {
                            lm_out.top16_ids[slot][k] = eng->ds_lm_id_map[cid];
                        }
                    }
                }
            }
        }
    };

    auto select_chain_from_pass = [&](int cur_k, int dst_off, int32_t seed_tok, const BhLmHeadOut& lm_out, const std::vector<uint16_t>& hp_tiles, float& out_sum_lp) {
        out_sum_lp = 0.0f;
        if (!has_sel) {
            for (int slot = 1; slot < cur_k; ++slot) {
                out_draft_toks[dst_off + slot] = lm_out.pred_toks[slot];
            }
            return;
        }
        int rank = eng->ds_rank;
        std::vector<float> cond(static_cast<size_t>(rank), 0.0f);
        std::vector<float> h_proj_row(static_cast<size_t>(rank), 0.0f);
        int prev_tok = seed_tok;
        for (int slot = 1; slot < cur_k; ++slot) {
            for (int r = 0; r < rank; ++r) {
                uint32_t rt = static_cast<uint32_t>(r) >> 5;
                uint32_t rc = static_cast<uint32_t>(r) & 31u;
                h_proj_row[r] = q4_bf16_to_f32(hp_tiles[static_cast<size_t>(rt) * 1024u + bh_tile_elem_off(static_cast<uint32_t>(slot), rc)]);
            }
            if (prev_tok < 0 || prev_tok >= eng->ds_vocab) {
                out_draft_toks[dst_off + slot] = lm_out.pred_toks[slot];
                prev_tok = out_draft_toks[dst_off + slot];
                continue;
            }
            const uint16_t* pb = eng->ds_pred_cb.data() + static_cast<size_t>(prev_tok) * static_cast<size_t>(rank);
            for (int r = 0; r < rank; ++r) {
                cond[r] = q4_bf16_to_f32(pb[r]) * h_proj_row[r];
            }
            float scs[16];
            float mx = -1e30f;
            int bi = 0;
            for (int k = 0; k < 16; ++k) {
                int cid = lm_out.top16_ids[slot][k];
                if (cid < 0 || cid >= eng->ds_vocab) {
                    scs[k] = -1e30f;
                    continue;
                }
                const uint16_t* sb = eng->ds_succ_cb.data() + static_cast<size_t>(cid) * static_cast<size_t>(rank);
                float dot = 0.0f;
                for (int r = 0; r < rank; ++r) {
                    dot += q4_bf16_to_f32(sb[r]) * cond[r];
                }
                float sc = q4_bf16_to_f32(lm_out.top16_vals_bf16[slot][k]) + dot;
                if (eng->ds_softcap > 0.0f) sc = eng->ds_softcap * std::tanh(sc / eng->ds_softcap);
                scs[k] = sc;
                if (sc > mx) {
                    mx = sc;
                    bi = k;
                }
            }
            float se = 0.0f;
            for (int k = 0; k < 16; ++k) {
                if (scs[k] > -1e20f) se += std::exp(scs[k] - mx);
            }
            float lse = mx + std::log(std::max(se, 1e-30f));
            out_sum_lp += (mx - lse);
            int chosen = lm_out.top16_ids[slot][bi];
            out_draft_toks[dst_off + slot] = chosen;
            prev_tok = chosen;
        }
    };

    auto t_d0 = std::chrono::steady_clock::now();
    int ds_k_cfg = (eng->ds_k > 0) ? eng->ds_k : 8;
    if (const char* kenv = std::getenv("RAD_TT_DS_K"); kenv && kenv[0] != '\0') {
        int kv = std::atoi(kenv);
        if (kv >= 2 && kv <= 32) ds_k_cfg = kv;
    }
    int k1 = std::min(k_len, ds_k_cfg);
    BhLmHeadOut lm_out{};
    std::vector<uint16_t> hp_tiles;
    bool d_has_trace = false;
    run_ds_pass_raw(k1, pos0, 1, out_draft_toks, 1, lm_out, hp_tiles, d_has_trace);
    float sum_lp1 = 0.0f;
    select_chain_from_pass(k1, 0, anchor_tok, lm_out, hp_tiles, sum_lp1);

    int out_k = k1;
    if (k_len > k1 && k1 >= 4) {
        bool has_eos = false;
        for (int slot = 1; slot < k1; ++slot) {
            if (out_draft_toks[slot] < 0 || out_draft_toks[slot] >= 248044) {
                has_eos = true;
                break;
            }
        }
        float ext_lp_thresh = -1.2f;
        if (const char* tenv = std::getenv("RAD_TT_DS_EXT_LP"); tenv && tenv[0] != '\0') {
            ext_lp_thresh = std::strtof(tenv, nullptr);
        }
        bool pass_gate = !has_eos && (has_sel ? (sum_lp1 >= ext_lp_thresh) : true);
        if (pass_gate) {
            int32_t leaf_tok = out_draft_toks[k1 - 1];
            int k2_need = std::min(ds_k_cfg, k_len - k1 + 1);
            if (k2_need >= 2) {
                BhLmHeadOut lm_out2{};
                std::vector<uint16_t> hp_tiles2;
                run_ds_pass_raw(ds_k_cfg, pos0 + k1 - 1, 1, &leaf_tok, 1, lm_out2, hp_tiles2, d_has_trace);
                float sum_lp2 = 0.0f;
                int32_t tmp_out[32]{};
                int32_t saved = out_draft_toks[k1 - 1];
                int32_t orig_tail[32]{};
                for (int s = 0; s < k2_need; ++s) orig_tail[s] = out_draft_toks[k1 - 1 + s];
                (void)orig_tail;
                (void)tmp_out;
                select_chain_from_pass(k2_need, k1 - 1, leaf_tok, lm_out2, hp_tiles2, sum_lp2);
                out_draft_toks[k1 - 1] = saved;
                out_k = k1 + k2_need - 1;
            }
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

int rad_tt_qwen4_dstreamer_draft_tree(
    int64_t handle,
    int seq_id,
    int32_t anchor_tok,
    int pos0,
    int tree_b,
    int max_total,
    int32_t* out_toks,
    int32_t* out_parents,
    int32_t* out_depths,
    uint64_t* out_anc
) {
    try {
    auto* eng = q4_find(handle);
    if (!eng || !eng->finalized || !eng->has_dstreamer || !eng->ds_out_norm.loaded || !out_toks || !out_parents || !out_depths || !out_anc || tree_b <= 0 || tree_b > 32) return -1;
    if (seq_id < 0 || seq_id >= static_cast<int>(Q4_MAX_SEQS)) return -1;
    if (max_total < tree_b) max_total = tree_b;
    if (max_total > 32) max_total = 32;

    std::lock_guard<std::mutex> elk(eng->exec_mtx);
    RadTtOpGuard op_guard(eng->dev_id);
    eng->init_seq_state(seq_id);
    auto& sq = eng->seqs[seq_id];

    out_toks[0] = anchor_tok;
    out_parents[0] = -1;
    out_depths[0] = 0;
    out_anc[0] = 1ULL;
    if (tree_b == 1) return 1;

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
    bool use_shortlist = eng->ds_lm_head.loaded && !eng->ds_lm_id_map.empty();
    uint32_t d_q_tiles = static_cast<uint32_t>(eng->n_head) * eng->ds_d_tiles;
    uint32_t d_kv_tiles = static_cast<uint32_t>(eng->n_head_kv) * eng->ds_d_tiles;
    int ds_k_cfg = (eng->ds_k > 0) ? eng->ds_k : 8;

    auto run_ds_block = [&](int cur_k, int pass_pos0, int32_t seed_tok, BhLmHeadOut& lm_out, std::vector<uint16_t>& hp_tiles, bool& d_has_trace) {
        BhCtrlHeader hdr{};
        hdr.m_tokens = static_cast<uint32_t>(cur_k);
        hdr.pos0 = static_cast<uint32_t>(pass_pos0);
        hdr.kv_len = static_cast<uint32_t>(pos0);
        hdr.is_tree = 0u;
        for (int i = 0; i < cur_k; ++i) {
            hdr.tok_ids[i] = (i == 0) ? seed_tok : mask_tok;
            hdr.pos_ids[i] = pass_pos0 + i;
        }
        eng->write_ctrl(hdr, false);

        uint64_t dkey = (static_cast<uint64_t>(seq_id) << 40) | (static_cast<uint64_t>(cur_k) << 20) | (1ULL << 4) | static_cast<uint64_t>(has_ring);
        auto dit = eng->ds_draft_cache.find(dkey);
        if (dit != eng->ds_draft_cache.end()) {
            dit->second.last_use = ++eng->trace_clock;
            d_has_trace = dit->second.has_trace;
            eng->run_pack(dit->second);
            static int ds_dumped = 0;
            if (ds_dumped == 0) {
                ds_dumped = 1;
                eng->profile_workloads_once("ds_draft", dit->second.workloads);
            }
        } else {
            std::vector<distributed::MeshWorkload> wls;
            wls.push_back(eng->wl_embed_hc(eng->ctrl_buf, eng->tok_embd_buf, eng->ds_x_a_buf, nullptr, static_cast<uint32_t>(cur_k)));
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
                if (d.qkv.loaded) {
                    wls.push_back(eng->wl_mm_bank_split3(attn_in, d.qkv, eng->ds_q_raw_buf, eng->ds_k_tmp_buf, eng->ds_v_tmp_buf, d_q_tiles, d_q_tiles + d_kv_tiles));
                } else {
                    wls.push_back(eng->wl_mm_bank(attn_in, d.q, eng->ds_q_raw_buf, nullptr, 0u, 0u, 0u));
                    wls.push_back(eng->wl_mm_bank(attn_in, d.k, eng->ds_k_tmp_buf, nullptr, 0u, 0u, 0u));
                    wls.push_back(eng->wl_mm_bank(attn_in, d.v, eng->ds_v_tmp_buf, nullptr, 0u, 0u, 0u));
                }
                auto q_src = eng->ds_q_raw_buf;
                auto k_src = eng->ds_k_tmp_buf;
                if (d.q_norm_rep && d.k_norm_rep && eng->ds_cos_sin_rope_buf && eng->ds_q_rope_buf && eng->ds_k_rope_buf && eng->ds_d_tiles == 4u) {
                    wls.push_back(eng->wl_ds_norm_rope_qk(
                        eng->ds_q_raw_buf, d.q_norm_rep, eng->ds_q_rope_buf,
                        eng->ds_k_tmp_buf, d.k_norm_rep, eng->ds_k_rope_buf,
                        static_cast<uint32_t>(eng->n_head), static_cast<uint32_t>(eng->n_head_kv), 0u));
                    q_src = eng->ds_q_rope_buf;
                    k_src = eng->ds_k_rope_buf;
                } else {
                    if (d.q_norm_rep) {
                        wls.push_back(eng->wl_hc_norm(eng->ds_q_raw_buf, d.q_norm_rep, eng->ds_q_buf, static_cast<uint32_t>(eng->n_head), eng->ds_d_tiles, 1u));
                        q_src = eng->ds_q_buf;
                    }
                    if (eng->ds_cos_sin_rope_buf && eng->ds_q_rope_buf) {
                        wls.push_back(eng->wl_ds_rope(q_src, eng->ds_q_rope_buf, static_cast<uint32_t>(eng->n_head), 0u));
                        q_src = eng->ds_q_rope_buf;
                    }
                    if (d.k_norm_rep) {
                        wls.push_back(eng->wl_hc_norm(eng->ds_k_tmp_buf, d.k_norm_rep, eng->ds_k_normed_buf, static_cast<uint32_t>(eng->n_head_kv), eng->ds_d_tiles, 1u));
                        k_src = eng->ds_k_normed_buf;
                    }
                    if (eng->ds_cos_sin_rope_buf && eng->ds_k_rope_buf) {
                        wls.push_back(eng->wl_ds_rope(k_src, eng->ds_k_rope_buf, static_cast<uint32_t>(eng->n_head_kv), 0u));
                        k_src = eng->ds_k_rope_buf;
                    }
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
                if (d.gu_buf) {
                    wls.push_back(eng->wl_ds_gu_swiglu(ffn_in, d, eng->ds_act_buf));
                } else {
                    wls.push_back(eng->wl_mm_bank(ffn_in, d.gate, eng->ds_gate_buf, nullptr, 0u, 0u, 0u));
                    wls.push_back(eng->wl_mm_bank(ffn_in, d.up, eng->ds_up_buf, nullptr, 0u, 0u, 0u));
                    wls.push_back(eng->wl_swiglu(eng->ds_gate_buf, eng->ds_up_buf, eng->ds_act_buf, d_ff_tiles));
                }
                if (has_mconv) {
                    wls.push_back(eng->wl_mm_bank(eng->ds_act_buf, d.down, eng->ds_ffn_buf, nullptr, 0u, 0u, 0u));
                    wls.push_back(eng->wl_ds_conv(eng->ds_ffn_buf, eng->ds_dyn_buf, d.ffn_base_kern.buf, x_cur, x_nxt, static_cast<uint32_t>(cur_k), static_cast<uint32_t>(eng->ds_group_size), 1u, 1u, et, static_cast<uint32_t>(cur_k)));
                } else {
                    wls.push_back(eng->wl_mm_bank(eng->ds_act_buf, d.down, x_nxt, x_cur, 0u, 0u, 0u));
                }
                std::swap(x_cur, x_nxt);
            }
            wls.push_back(eng->wl_hc_norm(x_cur, eng->ds_out_norm.buf, eng->ds_out_norm_buf, 1u, et, 1u));
            uint32_t packed_rows = (1u << 16) | static_cast<uint32_t>(cur_k);
            eng->append_lmhead(
                wls,
                eng->ds_out_norm_buf,
                packed_rows,
                !has_sel,
                use_shortlist ? &eng->ds_lm_head : nullptr,
                use_shortlist ? static_cast<uint32_t>(eng->ds_lm_id_map.size()) : 0u);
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
        std::vector<distributed::ShardDataTransfer> lm_xfer = {
            distributed::ShardDataTransfer{distributed::MeshCoordinate(0, 0)}.host_data(lm_words.data())
        };
        cq.enqueue_read_shards(lm_xfer, eng->lm_out_buf, !has_sel);
        if (has_sel) {
            std::vector<distributed::ShardDataTransfer> hp_xfer = {
                distributed::ShardDataTransfer{distributed::MeshCoordinate(0, 0)}.host_data(hp_tiles.data())
            };
            cq.enqueue_read_shards(hp_xfer, eng->ds_h_proj_buf, true);
        }
        std::memcpy(&lm_out, lm_words.data(), sizeof(BhLmHeadOut));
        if (use_shortlist) {
            int map_sz = static_cast<int>(eng->ds_lm_id_map.size());
            for (int slot = 1; slot < cur_k; ++slot) {
                int pid = lm_out.pred_toks[slot];
                if (pid >= 0 && pid < map_sz) lm_out.pred_toks[slot] = eng->ds_lm_id_map[pid];
                if (has_sel) {
                    for (int k = 0; k < 16; ++k) {
                        int cid = lm_out.top16_ids[slot][k];
                        if (cid >= 0 && cid < map_sz) lm_out.top16_ids[slot][k] = eng->ds_lm_id_map[cid];
                    }
                }
            }
        }
    };

    auto t_d0 = std::chrono::steady_clock::now();
    BhLmHeadOut lm_out{};
    std::vector<uint16_t> hp_tiles;
    bool d_has_trace = false;
    run_ds_block(ds_k_cfg, pos0, anchor_tok, lm_out, hp_tiles, d_has_trace);

    if (!has_sel) {
        int n = std::min(tree_b, ds_k_cfg);
        for (int i = 1; i < n; ++i) {
            out_toks[i] = lm_out.pred_toks[i];
            out_parents[i] = i - 1;
            out_depths[i] = i;
            out_anc[i] = out_anc[i - 1] | (1ULL << i);
        }
        return n;
    }

    int rank = eng->ds_rank;
    std::vector<float> h_proj(static_cast<size_t>(ds_k_cfg) * static_cast<size_t>(rank), 0.0f);
    for (int slot = 1; slot < ds_k_cfg; ++slot) {
        float* row = h_proj.data() + static_cast<size_t>(slot) * static_cast<size_t>(rank);
        for (int r = 0; r < rank; ++r) {
            uint32_t rt = static_cast<uint32_t>(r) >> 5;
            uint32_t rc = static_cast<uint32_t>(r) & 31u;
            row[r] = q4_bf16_to_f32(hp_tiles[static_cast<size_t>(rt) * 1024u + bh_tile_elem_off(static_cast<uint32_t>(slot), rc)]);
        }
    }

    float node_lp[32]{};
    float pool_lp[32][16];
    int32_t pool_tok[32][16]{};
    for (int i = 0; i < 32; ++i) {
        for (int k = 0; k < 16; ++k) pool_lp[i][k] = -1e30f;
    }
    node_lp[0] = 0.0f;
    std::vector<float> cond(static_cast<size_t>(rank), 0.0f);

    int n_nodes = 1;
    for (int step = 0; step < tree_b; ++step) {
        if (step > 0) {
            float best_lp = -1e30f;
            int best_u = -1;
            int best_c = -1;
            for (int u = 0; u < step; ++u) {
                if (out_depths[u] >= ds_k_cfg - 1) continue;
                for (int c = 0; c < 16; ++c) {
                    if (pool_lp[u][c] > best_lp) {
                        best_lp = pool_lp[u][c];
                        best_u = u;
                        best_c = c;
                    }
                }
            }
            if (best_u < 0 || best_lp <= -1e20f) break;
            pool_lp[best_u][best_c] = -1e30f;
            out_toks[step] = pool_tok[best_u][best_c];
            out_parents[step] = best_u;
            out_depths[step] = out_depths[best_u] + 1;
            out_anc[step] = out_anc[best_u] | (1ULL << step);
            node_lp[step] = best_lp;
            n_nodes = step + 1;
        }
        if (step == tree_b - 1) break;
        int dep = out_depths[step];
        if (dep < ds_k_cfg - 1) {
            int slot = dep + 1;
            int pt = out_toks[step];
            if (pt < 0 || pt >= eng->ds_vocab) continue;
            const float* hp = h_proj.data() + static_cast<size_t>(slot) * static_cast<size_t>(rank);
            const uint16_t* pb = eng->ds_pred_cb.data() + static_cast<size_t>(pt) * static_cast<size_t>(rank);
            for (int r = 0; r < rank; ++r) {
                cond[r] = q4_bf16_to_f32(pb[r]) * hp[r];
            }
            float scs[16];
            float mx = -1e30f;
            for (int k = 0; k < 16; ++k) {
                int cid = lm_out.top16_ids[slot][k];
                if (cid < 0 || cid >= eng->ds_vocab) {
                    scs[k] = -1e30f;
                    continue;
                }
                const uint16_t* sb = eng->ds_succ_cb.data() + static_cast<size_t>(cid) * static_cast<size_t>(rank);
                float dot = 0.0f;
                for (int r = 0; r < rank; ++r) {
                    dot += q4_bf16_to_f32(sb[r]) * cond[r];
                }
                float sc = q4_bf16_to_f32(lm_out.top16_vals_bf16[slot][k]) + dot;
                if (eng->ds_softcap > 0.0f) sc = eng->ds_softcap * std::tanh(sc / eng->ds_softcap);
                scs[k] = sc;
                if (sc > mx) mx = sc;
            }
            float se = 0.0f;
            for (int k = 0; k < 16; ++k) {
                if (scs[k] > -1e20f) se += std::exp(scs[k] - mx);
            }
            float lse = mx + std::log(std::max(se, 1e-30f));
            float base_lp = node_lp[step];
            for (int k = 0; k < 16; ++k) {
                int cid = lm_out.top16_ids[slot][k];
                if (cid >= 0 && cid < eng->ds_vocab && scs[k] > -1e20f) {
                    pool_lp[step][k] = base_lp + (scs[k] - lse);
                    pool_tok[step][k] = cid;
                }
            }
        }
    }

    int leaf_idx = 0;
    for (int i = 1; i < n_nodes; ++i) {
        if (out_depths[i] > out_depths[leaf_idx] || (out_depths[i] == out_depths[leaf_idx] && node_lp[i] > node_lp[leaf_idx])) {
            leaf_idx = i;
        }
    }
    float ext_lp_thresh = -1.2f;
    if (const char* tenv = std::getenv("RAD_TT_DS_EXT_LP"); tenv && tenv[0] != '\0') {
        ext_lp_thresh = std::strtof(tenv, nullptr);
    }
    bool leaf_has_eos = false;
    for (int u = leaf_idx; u > 0; u = out_parents[u]) {
        if (out_toks[u] < 0 || out_toks[u] >= 248044) {
            leaf_has_eos = true;
            break;
        }
    }
    bool extended = false;
    if (max_total > n_nodes && leaf_idx > 0 && out_depths[leaf_idx] == ds_k_cfg - 1 && node_lp[leaf_idx] >= ext_lp_thresh && !leaf_has_eos) {
        extended = true;
        int32_t leaf_tok = out_toks[leaf_idx];
        BhLmHeadOut lm_out2{};
        std::vector<uint16_t> hp_tiles2;
        run_ds_block(ds_k_cfg, pos0 + out_depths[leaf_idx], leaf_tok, lm_out2, hp_tiles2, d_has_trace);
        int extra_cap = std::min(ds_k_cfg - 1, max_total - n_nodes);
        int prev_node = leaf_idx;
        int prev_tok = leaf_tok;
        std::vector<float> hp2(static_cast<size_t>(rank), 0.0f);
        for (int s = 1; s <= extra_cap; ++s) {
            for (int r = 0; r < rank; ++r) {
                uint32_t rt = static_cast<uint32_t>(r) >> 5;
                uint32_t rc = static_cast<uint32_t>(r) & 31u;
                hp2[r] = q4_bf16_to_f32(hp_tiles2[static_cast<size_t>(rt) * 1024u + bh_tile_elem_off(static_cast<uint32_t>(s), rc)]);
            }
            if (prev_tok < 0 || prev_tok >= eng->ds_vocab) break;
            const uint16_t* pb = eng->ds_pred_cb.data() + static_cast<size_t>(prev_tok) * static_cast<size_t>(rank);
            for (int r = 0; r < rank; ++r) cond[r] = q4_bf16_to_f32(pb[r]) * hp2[r];
            float bv = -1e30f;
            int bi = -1;
            for (int k = 0; k < 16; ++k) {
                int cid = lm_out2.top16_ids[s][k];
                if (cid < 0 || cid >= eng->ds_vocab) continue;
                const uint16_t* sb = eng->ds_succ_cb.data() + static_cast<size_t>(cid) * static_cast<size_t>(rank);
                float dot = 0.0f;
                for (int r = 0; r < rank; ++r) dot += q4_bf16_to_f32(sb[r]) * cond[r];
                float sc = q4_bf16_to_f32(lm_out2.top16_vals_bf16[s][k]) + dot;
                if (eng->ds_softcap > 0.0f) sc = eng->ds_softcap * std::tanh(sc / eng->ds_softcap);
                if (sc > bv) {
                    bv = sc;
                    bi = k;
                }
            }
            if (bi < 0) break;
            int chosen = lm_out2.top16_ids[s][bi];
            int idx = n_nodes++;
            out_toks[idx] = chosen;
            out_parents[idx] = prev_node;
            out_depths[idx] = out_depths[prev_node] + 1;
            out_anc[idx] = out_anc[prev_node] | (1ULL << idx);
            prev_node = idx;
            prev_tok = chosen;
        }
    }
    if (!extended && n_nodes > 4) {
        const char* aenv = std::getenv("RAD_TT_DS_ADAPT");
        bool adapt_en = (aenv == nullptr || aenv[0] != '0');
        if (adapt_en) {
            float e_emit = 1.0f;
            float best_rate = 0.0f;
            int best_b = n_nodes;
            for (int i = 1; i < n_nodes; ++i) {
                e_emit += std::min(1.0f, std::exp(node_lp[i]));
                int b_now = i + 1;
                float cost = 0.0f;
                if (b_now == 4) cost = 21.6f;
                else if (b_now == 6) cost = 23.3f;
                else if (b_now == 8) cost = 24.7f;
                else if (b_now == 10) cost = 26.2f;
                else if (b_now == 12) cost = 27.7f;
                else if (b_now == 16) cost = 30.5f;
                if (cost > 0.0f) {
                    float rate = e_emit / cost;
                    if (rate > best_rate) {
                        best_rate = rate;
                        best_b = b_now;
                    }
                }
            }
            n_nodes = best_b;
        }
    }

    if (const char* penv = std::getenv("RAD_TT_PROF"); penv && penv[0] == '1') {
        double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_d0).count();
        std::fprintf(stderr, "PROF draft_tree n=%d max_dep=%d leaf_lp=%.2f pos0=%d trace=%d ms=%.2f\n",
            n_nodes, out_depths[leaf_idx], node_lp[leaf_idx], pos0, (int)d_has_trace, ms);
        std::fflush(stderr);
    }
    return n_nodes;
    } catch (const std::exception& ex) {
        std::fprintf(stderr, "rad-tt-qwen4: EXCEPTION in rad_tt_qwen4_dstreamer_draft_tree(b=%d pos0=%d): %s\n", tree_b, pos0, ex.what());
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
int rad_tt_qwen4_upload_ds_lm_head(int64_t, const uint16_t*, const int32_t*, int, int, int) { return -1; }
int rad_tt_qwen4_finalize(int64_t, int, int, const int*, int, int, int, int) { return -1; }
int rad_tt_qwen4_set_ds_causal(int64_t, int) { return -1; }
int rad_tt_qwen4_set_kv_tq_bits(int64_t, int) { return -1; }
int rad_tt_qwen4_reset_seq(int64_t, int) { return -1; }
int rad_tt_qwen4_prefill(int64_t, int, const int32_t*, const uint16_t*, int, int, int32_t*) { return -1; }
int rad_tt_qwen4_step_decode(int64_t, int, int32_t, int, const uint16_t*, int32_t*) { return -1; }
int rad_tt_qwen4_verify_tree(int64_t, int, const int32_t*, const int32_t*, const int32_t*, const uint64_t*, const uint16_t*, int, int, int32_t*) { return -1; }
int rad_tt_qwen4_commit_tree(int64_t, int, const int32_t*, int, int) { return -1; }
int rad_tt_qwen4_dstreamer_draft(int64_t, int, int32_t, int, int, int32_t*) { return -1; }
int rad_tt_qwen4_dstreamer_draft_tree(int64_t, int, int32_t, int, int, int, int32_t*, int32_t*, int32_t*, uint64_t*) { return -1; }

}

#endif
