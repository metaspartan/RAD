#include <cmath>
#include <cstdint>
#include <cstring>
#include <cstdlib>
#include <mutex>
#include <string>
#include <vector>
#include <algorithm>
#include <limits>
#include <dirent.h>

#ifdef RAD_WITH_TT_METAL
#include <tt-metalium/host_api.hpp>
#include <tt-metalium/device.hpp>
#include <tt-metalium/bfloat16.hpp>
#include <tt-metalium/command_queue.hpp>
#include <tt-metalium/constants.hpp>
#include <tt-metalium/tilize_utils.hpp>
#endif

static inline uint16_t f32_to_bf16(float v) {
    uint32_t bits;
    std::memcpy(&bits, &v, 4);
    uint32_t lsb = (bits >> 16) & 1u;
    bits += 0x7FFFu + lsb;
    return static_cast<uint16_t>(bits >> 16);
}

static inline float bf16_to_f32(uint16_t b) {
    uint32_t bits = static_cast<uint32_t>(b) << 16;
    float v;
    std::memcpy(&v, &bits, 4);
    return v;
}

static inline float decode_bfp8_elem(uint8_t exp_u8, uint8_t mag_u8) {
    if (exp_u8 == 0 && (mag_u8 & 0x7Fu) == 0) return 0.0f;
    float sign = (mag_u8 & 0x80u) ? -1.0f : 1.0f;
    float mant = static_cast<float>(mag_u8 & 0x7Fu) / 128.0f;
    int exp_i = static_cast<int>(exp_u8) - 127;
    return sign * std::ldexp(mant, exp_i);
}

static inline float decode_bfp4_elem(uint8_t exp_u8, uint8_t nibble) {
    if (exp_u8 == 0 && (nibble & 0x7u) == 0) return 0.0f;
    float sign = (nibble & 0x8u) ? -1.0f : 1.0f;
    float mant = static_cast<float>(nibble & 0x7u) / 8.0f;
    int exp_i = static_cast<int>(exp_u8) - 127;
    return sign * std::ldexp(mant, exp_i);
}

static inline void fwht16_inplace_host(float block[16]) {
    for (int h = 1; h < 16; h *= 2) {
        for (int i = 0; i < 16; i += h * 2) {
            for (int j = i; j < i + h; ++j) {
                float x = block[j];
                float y = block[j + h];
                block[j] = x + y;
                block[j + h] = x - y;
            }
        }
    }
    for (int i = 0; i < 16; ++i) {
        block[i] *= 0.25f;
    }
}

#ifdef RAD_WITH_TT_METAL
static std::mutex g_tt_dev_mtx;
static tt::tt_metal::IDevice* g_tt_devs[8] = {nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr};

static std::string rad_tt_kernel_path(const char* name) {
    const char* root = std::getenv("RAD_TT_KERNEL_DIR");
    std::string dir = (root && root[0]) ? std::string(root) : std::string("kernels/tenstorrent");
    return dir + "/" + name;
}

static tt::tt_metal::IDevice* rad_tt_get_device(int dev_id) {
    if (dev_id < 0 || dev_id >= 8) return nullptr;
    std::lock_guard<std::mutex> lk(g_tt_dev_mtx);
    int n_avail = static_cast<int>(tt::tt_metal::GetNumAvailableDevices());
    if (dev_id >= n_avail) return nullptr;
    if (!g_tt_devs[dev_id]) {
        g_tt_devs[dev_id] = tt::tt_metal::CreateDevice(dev_id);
    }
    return g_tt_devs[dev_id];
}

static std::vector<uint16_t> rad_tt_tilize_bf16(const float* src, int rows, int cols, int& mt, int& nt) {
    mt = (rows + 31) / 32;
    nt = (cols + 31) / 32;
    std::vector<uint16_t> out(static_cast<size_t>(mt) * nt * 1024u, 0u);
    for (int tr = 0; tr < mt; ++tr) {
        for (int tc = 0; tc < nt; ++tc) {
            uint16_t* dst = out.data() + (static_cast<size_t>(tr) * nt + tc) * 1024u;
            for (int f = 0; f < 4; ++f) {
                int fr = (f / 2) * 16;
                int fc = (f % 2) * 16;
                for (int r = 0; r < 16; ++r) {
                    int gr = tr * 32 + fr + r;
                    for (int c = 0; c < 16; ++c) {
                        int gc = tc * 32 + fc + c;
                        float val = (gr < rows && gc < cols) ? src[static_cast<size_t>(gr) * cols + gc] : 0.0f;
                        dst[f * 256 + r * 16 + c] = f32_to_bf16(val);
                    }
                }
            }
        }
    }
    return out;
}

static void rad_tt_untilize_bf16(const std::vector<uint16_t>& src, float* dst, int rows, int cols, int nt) {
    int mt = (rows + 31) / 32;
    for (int tr = 0; tr < mt; ++tr) {
        for (int tc = 0; tc < nt; ++tc) {
            const uint16_t* tile = src.data() + (static_cast<size_t>(tr) * nt + tc) * 1024u;
            for (int f = 0; f < 4; ++f) {
                int fr = (f / 2) * 16;
                int fc = (f % 2) * 16;
                for (int r = 0; r < 16; ++r) {
                    int gr = tr * 32 + fr + r;
                    if (gr >= rows) continue;
                    for (int c = 0; c < 16; ++c) {
                        int gc = tc * 32 + fc + c;
                        if (gc >= cols) continue;
                        dst[static_cast<size_t>(gr) * cols + gc] = bf16_to_f32(tile[f * 256 + r * 16 + c]);
                    }
                }
            }
        }
    }
}

static int rad_tt_matmul_tiled_metalium(
    tt::tt_metal::IDevice* dev,
    const float* a,
    const uint8_t* b_tiles,
    float* c,
    int m,
    int k,
    int n,
    int fuse_silu,
    bool is_bfp4
) {
    using namespace tt::tt_metal;
    int mt = 0, kt = 0;
    auto a_tiled = rad_tt_tilize_bf16(a, m, k, mt, kt);
    int nt = (n + 31) / 32;
    uint32_t bf16_tile_bytes = 2048u;
    uint32_t b_tile_bytes = is_bfp4 ? 576u : 1088u;
    tt::DataFormat b_df = is_bfp4 ? tt::DataFormat::Bfp4_b : tt::DataFormat::Bfp8_b;

    auto buf_a = CreateBuffer(InterleavedBufferConfig{dev, static_cast<uint64_t>(mt) * kt * bf16_tile_bytes, bf16_tile_bytes, BufferType::DRAM});
    auto buf_b = CreateBuffer(InterleavedBufferConfig{dev, static_cast<uint64_t>(kt) * nt * b_tile_bytes, b_tile_bytes, BufferType::DRAM});
    auto buf_c = CreateBuffer(InterleavedBufferConfig{dev, static_cast<uint64_t>(mt) * nt * bf16_tile_bytes, bf16_tile_bytes, BufferType::DRAM});

    auto& cq = dev->command_queue();
    EnqueueWriteBuffer(cq, buf_a, a_tiled.data(), false);
    EnqueueWriteBuffer(cq, buf_b, b_tiles, false);

    Program prog = CreateProgram();
    auto grid = dev->compute_with_storage_grid_size();
    uint32_t max_cores = static_cast<uint32_t>(grid.x * grid.y);
    bool split_n = (mt < nt);
    uint32_t work_units = split_n ? static_cast<uint32_t>(nt) : static_cast<uint32_t>(mt);
    uint32_t active_cores = std::min(max_cores, work_units);
    std::vector<CoreCoord> used_cores;
    used_cores.reserve(active_cores);
    for (uint32_t ci = 0; ci < active_cores; ++ci) {
        used_cores.push_back(CoreCoord{ci % grid.x, ci / grid.x});
    }
    std::set<CoreRange> range_set;
    for (const auto& cc : used_cores) {
        range_set.insert(CoreRange(cc, cc));
    }
    CoreRangeSet all_cores(range_set);

    CreateCircularBuffer(prog, all_cores, CircularBufferConfig(2 * bf16_tile_bytes, {{tt::CBIndex::c_0, tt::DataFormat::Float16_b}}).set_page_size(tt::CBIndex::c_0, bf16_tile_bytes));
    CreateCircularBuffer(prog, all_cores, CircularBufferConfig(2 * b_tile_bytes, {{tt::CBIndex::c_1, b_df}}).set_page_size(tt::CBIndex::c_1, b_tile_bytes));
    CreateCircularBuffer(prog, all_cores, CircularBufferConfig(2 * bf16_tile_bytes, {{tt::CBIndex::c_16, tt::DataFormat::Float16_b}}).set_page_size(tt::CBIndex::c_16, bf16_tile_bytes));

    auto rd = CreateKernel(prog, rad_tt_kernel_path("reader_dram_interleaved_bh.cpp"), all_cores, DataMovementConfig{.processor = DataMovementProcessor::RISCV_0, .noc = NOC::RISCV_0_default, .compile_args = {1u, 1u}});
    auto wr = CreateKernel(prog, rad_tt_kernel_path("writer_dram_interleaved_bh.cpp"), all_cores, DataMovementConfig{.processor = DataMovementProcessor::RISCV_1, .noc = NOC::RISCV_1_default, .compile_args = {1u}});
    auto cp = CreateKernel(prog, rad_tt_kernel_path("compute_matmul_bfp8_bh.cpp"), all_cores, ComputeConfig{.compile_args = {static_cast<uint32_t>(mt), static_cast<uint32_t>(kt), static_cast<uint32_t>(nt), static_cast<uint32_t>(fuse_silu != 0 ? 1 : 0)}});

    uint32_t base_per = work_units / active_cores;
    uint32_t rem = work_units % active_cores;
    uint32_t cursor = 0;
    for (uint32_t ci = 0; ci < active_cores; ++ci) {
        uint32_t cnt = base_per + (ci < rem ? 1u : 0u);
        uint32_t start_m = split_n ? 0u : cursor;
        uint32_t num_m = split_n ? static_cast<uint32_t>(mt) : cnt;
        uint32_t start_n = split_n ? cursor : 0u;
        uint32_t num_n = split_n ? cnt : static_cast<uint32_t>(nt);
        const CoreCoord& core = used_cores[ci];
        SetRuntimeArgs(prog, rd, core, {buf_a->address(), buf_b->address(), static_cast<uint32_t>(mt), static_cast<uint32_t>(kt), static_cast<uint32_t>(nt), start_m, num_m, start_n, num_n});
        SetRuntimeArgs(prog, wr, core, {buf_c->address(), static_cast<uint32_t>(mt), static_cast<uint32_t>(nt), start_m, num_m, start_n, num_n});
        SetRuntimeArgs(prog, cp, core, {num_m, num_n});
        cursor += cnt;
    }

    EnqueueProgram(cq, prog, false);
    std::vector<uint16_t> c_tiled(static_cast<size_t>(mt) * nt * 1024u, 0u);
    EnqueueReadBuffer(cq, buf_c, c_tiled.data(), true);
    rad_tt_untilize_bf16(c_tiled, c, m, n, nt);
    return 0;
}
#endif

extern "C" {

int rad_tt_device_count() {
#ifdef RAD_WITH_TT_METAL
    return static_cast<int>(tt::tt_metal::GetNumAvailableDevices());
#else
    int count = 0;
    DIR* d = opendir("/dev/tenstorrent");
    if (!d) return 0;
    struct dirent* ent;
    while ((ent = readdir(d)) != nullptr) {
        if (ent->d_name[0] >= '0' && ent->d_name[0] <= '9') {
            ++count;
        }
    }
    closedir(d);
    return count;
#endif
}

int rad_tt_has_metalium() {
#ifdef RAD_WITH_TT_METAL
    return 1;
#else
    return 0;
#endif
}

int rad_tt_close_all() {
#ifdef RAD_WITH_TT_METAL
    std::lock_guard<std::mutex> lk(g_tt_dev_mtx);
    for (int i = 0; i < 8; ++i) {
        if (g_tt_devs[i]) {
            tt::tt_metal::CloseDevice(g_tt_devs[i]);
            g_tt_devs[i] = nullptr;
        }
    }
#endif
    return 0;
}

int rad_tt_matmul_bfp8_dev(
    int dev_id,
    const float* a,
    const uint8_t* b_bfp8_tiles,
    float* c,
    int m,
    int k,
    int n,
    int fuse_silu
) {
    if (!a || !b_bfp8_tiles || !c || m <= 0 || k <= 0 || n <= 0) return -1;
#ifdef RAD_WITH_TT_METAL
    if (auto* dev = rad_tt_get_device(dev_id)) {
        return rad_tt_matmul_tiled_metalium(dev, a, b_bfp8_tiles, c, m, k, n, fuse_silu, false);
    }
#else
    (void)dev_id;
#endif
    int kt = (k + 31) / 32;
    int nt = (n + 31) / 32;
    std::vector<float> b_dense(static_cast<size_t>(k) * static_cast<size_t>(n), 0.0f);
    for (int tk = 0; tk < kt; ++tk) {
        for (int tn = 0; tn < nt; ++tn) {
            const uint8_t* tile = b_bfp8_tiles + (static_cast<size_t>(tk) * nt + tn) * 1088u;
            const uint8_t* exps = tile;
            const uint8_t* mats = tile + 64;
            for (int f = 0; f < 4; ++f) {
                int fr = (f / 2) * 16;
                int fc = (f % 2) * 16;
                for (int r = 0; r < 16; ++r) {
                    uint8_t e = exps[f * 16 + r];
                    int gr = tk * 32 + fr + r;
                    if (gr >= k) continue;
                    for (int col = 0; col < 16; ++col) {
                        int gc = tn * 32 + fc + col;
                        if (gc >= n) continue;
                        uint8_t q = mats[f * 256 + r * 16 + col];
                        b_dense[static_cast<size_t>(gr) * n + gc] = decode_bfp8_elem(e, q);
                    }
                }
            }
        }
    }
    for (int i = 0; i < m; ++i) {
        for (int j = 0; j < n; ++j) {
            float acc = 0.0f;
            for (int p = 0; p < k; ++p) {
                acc += bf16_to_f32(f32_to_bf16(a[static_cast<size_t>(i) * k + p])) *
                       b_dense[static_cast<size_t>(p) * n + j];
            }
            if (fuse_silu) {
                acc = acc / (1.0f + std::exp(-acc));
            }
            c[static_cast<size_t>(i) * n + j] = acc;
        }
    }
    return 0;
}

int rad_tt_matmul_bfp4_dev(
    int dev_id,
    const float* a,
    const uint8_t* b_bfp4_tiles,
    float* c,
    int m,
    int k,
    int n,
    int fuse_silu
) {
    if (!a || !b_bfp4_tiles || !c || m <= 0 || k <= 0 || n <= 0) return -1;
#ifdef RAD_WITH_TT_METAL
    if (auto* dev = rad_tt_get_device(dev_id)) {
        return rad_tt_matmul_tiled_metalium(dev, a, b_bfp4_tiles, c, m, k, n, fuse_silu, true);
    }
#else
    (void)dev_id;
#endif
    int kt = (k + 31) / 32;
    int nt = (n + 31) / 32;
    std::vector<float> b_dense(static_cast<size_t>(k) * static_cast<size_t>(n), 0.0f);
    for (int tk = 0; tk < kt; ++tk) {
        for (int tn = 0; tn < nt; ++tn) {
            const uint8_t* tile = b_bfp4_tiles + (static_cast<size_t>(tk) * nt + tn) * 576u;
            const uint8_t* exps = tile;
            const uint8_t* mats = tile + 64;
            for (int f = 0; f < 4; ++f) {
                int fr = (f / 2) * 16;
                int fc = (f % 2) * 16;
                for (int r = 0; r < 16; ++r) {
                    uint8_t e = exps[f * 16 + r];
                    int gr = tk * 32 + fr + r;
                    if (gr >= k) continue;
                    for (int col = 0; col < 16; col += 2) {
                        uint8_t packed = mats[f * 128 + r * 8 + col / 2];
                        int gc0 = tn * 32 + fc + col;
                        int gc1 = gc0 + 1;
                        if (gc0 < n) b_dense[static_cast<size_t>(gr) * n + gc0] = decode_bfp4_elem(e, packed & 0x0Fu);
                        if (gc1 < n) b_dense[static_cast<size_t>(gr) * n + gc1] = decode_bfp4_elem(e, (packed >> 4) & 0x0Fu);
                    }
                }
            }
        }
    }
    for (int i = 0; i < m; ++i) {
        for (int j = 0; j < n; ++j) {
            float acc = 0.0f;
            for (int p = 0; p < k; ++p) {
                acc += bf16_to_f32(f32_to_bf16(a[static_cast<size_t>(i) * k + p])) *
                       b_dense[static_cast<size_t>(p) * n + j];
            }
            if (fuse_silu) {
                acc = acc / (1.0f + std::exp(-acc));
            }
            c[static_cast<size_t>(i) * n + j] = acc;
        }
    }
    return 0;
}

int rad_tt_matmul_bfp8(
    const float* a,
    const uint8_t* b_bfp8_tiles,
    float* c,
    int m,
    int k,
    int n,
    int fuse_silu
) {
    return rad_tt_matmul_bfp8_dev(0, a, b_bfp8_tiles, c, m, k, n, fuse_silu);
}

int rad_tt_rmsnorm_rope_dev(
    int dev_id,
    float* x,
    const float* weight,
    const float* cos_tab,
    const float* sin_tab,
    int seq,
    int dim,
    int head_dim,
    float eps
) {
    (void)dev_id;
    if (!x || !weight || seq <= 0 || dim <= 0 || head_dim <= 0) return -1;
    int n_heads = dim / head_dim;
    int half = head_dim / 2;
    for (int s = 0; s < seq; ++s) {
        float* row = x + static_cast<size_t>(s) * dim;
        float ss = 0.0f;
        for (int i = 0; i < dim; ++i) ss += row[i] * row[i];
        float inv = 1.0f / std::sqrt(ss / static_cast<float>(dim) + eps);
        for (int i = 0; i < dim; ++i) row[i] = row[i] * inv * weight[i];
        if (cos_tab && sin_tab) {
            const float* cs = cos_tab + static_cast<size_t>(s) * half;
            const float* sn = sin_tab + static_cast<size_t>(s) * half;
            for (int h = 0; h < n_heads; ++h) {
                float* hr = row + h * head_dim;
                for (int i = 0; i < half; ++i) {
                    float a = hr[i];
                    float b = hr[i + half];
                    hr[i] = a * cs[i] - b * sn[i];
                    hr[i + half] = b * cs[i] + a * sn[i];
                }
            }
        }
    }
    return 0;
}

int rad_tt_rmsnorm_rope(
    float* x,
    const float* weight,
    const float* cos_tab,
    const float* sin_tab,
    int seq,
    int dim,
    int head_dim,
    float eps
) {
    return rad_tt_rmsnorm_rope_dev(0, x, weight, cos_tab, sin_tab, seq, dim, head_dim, eps);
}

int rad_tt_sdpa_dev(
    int dev_id,
    const float* q,
    const float* k,
    const float* v,
    float* out,
    int seq_q,
    int seq_kv,
    int head_dim,
    int causal
) {
    (void)dev_id;
    if (!q || !k || !v || !out || seq_q <= 0 || seq_kv <= 0 || head_dim <= 0) return -1;
    float scale = 1.0f / std::sqrt(static_cast<float>(head_dim));
    const int tile_kv = 32;
    std::vector<float> acc(static_cast<size_t>(head_dim), 0.0f);
    std::vector<float> scores;
    scores.reserve(tile_kv);
    for (int qi = 0; qi < seq_q; ++qi) {
        const float* q_row = q + static_cast<size_t>(qi) * head_dim;
        float m_run = -std::numeric_limits<float>::infinity();
        float l_run = 0.0f;
        std::fill(acc.begin(), acc.end(), 0.0f);
        int kv_end = causal ? std::min(qi + 1, seq_kv) : seq_kv;
        for (int kb = 0; kb < kv_end; kb += tile_kv) {
            int ke = std::min(kb + tile_kv, kv_end);
            scores.clear();
            float m_blk = -std::numeric_limits<float>::infinity();
            for (int kj = kb; kj < ke; ++kj) {
                const float* k_row = k + static_cast<size_t>(kj) * head_dim;
                float dot = 0.0f;
                for (int d = 0; d < head_dim; ++d) dot += q_row[d] * k_row[d];
                float sc = dot * scale;
                if (sc > m_blk) m_blk = sc;
                scores.push_back(sc);
            }
            float m_new = std::max(m_run, m_blk);
            float alpha = std::isfinite(m_run) ? std::exp(m_run - m_new) : 0.0f;
            l_run *= alpha;
            for (int d = 0; d < head_dim; ++d) acc[d] *= alpha;
            for (int idx = 0; idx < static_cast<int>(scores.size()); ++idx) {
                float p = std::exp(scores[idx] - m_new);
                l_run += p;
                const float* v_row = v + static_cast<size_t>(kb + idx) * head_dim;
                for (int d = 0; d < head_dim; ++d) acc[d] += p * v_row[d];
            }
            m_run = m_new;
        }
        float inv_l = (l_run > 0.0f) ? (1.0f / l_run) : 0.0f;
        float* o_row = out + static_cast<size_t>(qi) * head_dim;
        for (int d = 0; d < head_dim; ++d) o_row[d] = acc[d] * inv_l;
    }
    return 0;
}

int rad_tt_sdpa(
    const float* q,
    const float* k,
    const float* v,
    float* out,
    int seq_q,
    int seq_kv,
    int head_dim,
    int causal
) {
    return rad_tt_sdpa_dev(0, q, k, v, out, seq_q, seq_kv, head_dim, causal);
}

int rad_tt_exl3_dequant_fwht16_dev(
    int dev_id,
    const uint16_t* trellis_states,
    const float* scales,
    float* out,
    int n_blocks
) {
    (void)dev_id;
    if (!trellis_states || !scales || !out || n_blocks <= 0) return -1;
    for (int b = 0; b < n_blocks; ++b) {
        float blk[16];
        for (int i = 0; i < 16; ++i) {
            uint32_t st = static_cast<uint32_t>(trellis_states[b * 16 + i]);
            uint32_t h = st * 0x9E3779B9u ^ (st >> 7);
            int16_t signed_i16 = static_cast<int16_t>(h & 0xFFFFu);
            blk[i] = static_cast<float>(signed_i16) / 32768.0f;
        }
        fwht16_inplace_host(blk);
        float sc = scales[b];
        for (int i = 0; i < 16; ++i) {
            out[b * 16 + i] = bf16_to_f32(f32_to_bf16(blk[i] * sc));
        }
    }
    return 0;
}

int rad_tt_exl3_dequant_fwht16(
    const uint16_t* trellis_states,
    const float* scales,
    float* out,
    int n_blocks
) {
    return rad_tt_exl3_dequant_fwht16_dev(0, trellis_states, scales, out, n_blocks);
}

int rad_tt_tp2_allreduce_f32_dev(int dev0, int dev1, float* chip0, float* chip1, int count) {
    (void)dev0;
    (void)dev1;
    if (!chip0 || !chip1 || count <= 0) return -1;
    for (int i = 0; i < count; ++i) {
        float s = chip0[i] + chip1[i];
        chip0[i] = s;
        chip1[i] = s;
    }
    return 0;
}

int rad_tt_p300x2_allreduce_f32(float* chip0, float* chip1, int count) {
    return rad_tt_tp2_allreduce_f32_dev(0, 1, chip0, chip1, count);
}

}
