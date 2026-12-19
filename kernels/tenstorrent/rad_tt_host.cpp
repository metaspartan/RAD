#include <cmath>
#include <cstdint>
#include <cstring>
#include <cstdlib>
#include <mutex>
#include <numeric>
#include <set>
#include <string>
#include <vector>
#include <algorithm>
#include <limits>
#ifndef _WIN32
#include <dirent.h>
#endif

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

static inline float f16_to_f32(uint16_t h) {
    uint32_t sign = (static_cast<uint32_t>(h & 0x8000u)) << 16;
    uint32_t exp = (h >> 10) & 0x1Fu;
    uint32_t mant = h & 0x03FFu;
    uint32_t out_bits;
    if (exp == 0) {
        if (mant == 0) {
            out_bits = sign;
        } else {
            exp = 1;
            while ((mant & 0x0400u) == 0) {
                mant <<= 1;
                --exp;
            }
            mant &= 0x03FFu;
            out_bits = sign | ((exp + 112u) << 23) | (mant << 13);
        }
    } else if (exp == 31) {
        out_bits = sign | 0x7F800000u | (mant << 13);
    } else {
        out_bits = sign | ((exp + 112u) << 23) | (mant << 13);
    }
    float v;
    std::memcpy(&v, &out_bits, 4);
    return v;
}

static inline uint16_t f32_to_f16(float v) {
    uint32_t x;
    std::memcpy(&x, &v, 4);
    uint32_t sign = (x >> 16) & 0x8000u;
    int32_t exp = static_cast<int32_t>((x >> 23) & 0xFFu) - 127 + 15;
    uint32_t mant = x & 0x007FFFFFu;
    if (exp <= 0) {
        if (exp < -10) return static_cast<uint16_t>(sign);
        mant = (mant | 0x00800000u) >> (1 - exp);
        return static_cast<uint16_t>(sign | ((mant + 0x00001000u) >> 13));
    }
    if (exp >= 31) {
        return static_cast<uint16_t>(sign | 0x7C00u);
    }
    return static_cast<uint16_t>(sign | (static_cast<uint32_t>(exp) << 10) | ((mant + 0x00001000u) >> 13));
}

static inline float silu_f(float x) {
    return x / (1.0f + std::exp(-x));
}

static inline float sigmoid_f(float x) {
    return 1.0f / (1.0f + std::exp(-x));
}

static inline float softplus_f(float x) {
    return (x > 20.0f) ? x : std::log1p(std::exp(x));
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

static inline float tt_tq_sign(int d, uint32_t seed) {
    uint32_t h = static_cast<uint32_t>(d) * 0x9E3779B1u ^ seed;
    h ^= h >> 16;
    h *= 0x85EBCA6Bu;
    h ^= h >> 13;
    return (h & 1u) ? 1.0f : -1.0f;
}

static inline void tt_fwht_inplace(float* v, int dh) {
    for (int len = 1; len < dh; len <<= 1) {
        for (int i = 0; i < dh; i += (len << 1)) {
            for (int j = 0; j < len; ++j) {
                float a = v[i + j];
                float b = v[i + j + len];
                v[i + j] = a + b;
                v[i + j + len] = a - b;
            }
        }
    }
    float inv = 1.0f / std::sqrt(static_cast<float>(dh));
    for (int i = 0; i < dh; ++i) v[i] *= inv;
}

static const float TT_TQ3_C[8] = {
    -2.15194f, -1.34391f, -0.75601f, -0.24509f,
     0.24509f,  0.75601f,  1.34391f,  2.15194f
};

static const float TT_TQ4_C[16] = {
    -2.73259f, -2.06902f, -1.61805f, -1.25615f,
    -0.94234f, -0.65676f, -0.38805f, -0.12840f,
     0.12840f,  0.38805f,  0.65676f,  0.94234f,
     1.25615f,  1.61805f,  2.06902f,  2.73259f
};

static inline float q4_0_dot_row(const uint8_t* w_row, const float* x, int k_dim) {
    int n_blk = k_dim / 32;
    float acc = 0.0f;
    for (int b = 0; b < n_blk; ++b) {
        const uint8_t* blk = w_row + static_cast<size_t>(b) * 18u;
        uint16_t d_h = static_cast<uint16_t>(blk[0]) | (static_cast<uint16_t>(blk[1]) << 8);
        float d = f16_to_f32(d_h);
        const uint8_t* qs = blk + 2;
        const float* xb = x + static_cast<size_t>(b) * 32u;
        float bsum = 0.0f;
        for (int j = 0; j < 16; ++j) {
            int lo = static_cast<int>(qs[j] & 0x0Fu) - 8;
            int hi = static_cast<int>((qs[j] >> 4) & 0x0Fu) - 8;
            bsum += static_cast<float>(lo) * xb[j] + static_cast<float>(hi) * xb[j + 16];
        }
        acc += d * bsum;
    }
    return acc;
}

static inline float janght_dot_row(const uint8_t* w_row, const float* x, int k_dim) {
    int n_blk = k_dim / 32;
    float acc = 0.0f;
    for (int b = 0; b < n_blk; ++b) {
        const uint8_t* blk = w_row + static_cast<size_t>(b) * 18u;
        uint16_t d_h = static_cast<uint16_t>(blk[0]) | (static_cast<uint16_t>(blk[1]) << 8);
        float d = f16_to_f32(d_h);
        const uint8_t* qs = blk + 2;
        float x_rot[32];
        for (int i = 0; i < 32; ++i) x_rot[i] = x[static_cast<size_t>(b) * 32u + i];
        tt_fwht_inplace(x_rot, 32);
        float bsum = 0.0f;
        for (int j = 0; j < 16; ++j) {
            int lo = static_cast<int>(qs[j] & 0x0Fu) - 8;
            int hi = static_cast<int>((qs[j] >> 4) & 0x0Fu) - 8;
            bsum += static_cast<float>(lo) * x_rot[j] + static_cast<float>(hi) * x_rot[j + 16];
        }
        acc += d * bsum;
    }
    return acc;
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
    bool is_bfp4,
    bool l1_sharded
) {
    using namespace tt::tt_metal;
    int mt = 0, kt = 0;
    auto a_tiled = rad_tt_tilize_bf16(a, m, k, mt, kt);
    int nt = (n + 31) / 32;
    uint32_t bf16_tile_bytes = 2048u;
    uint32_t b_tile_bytes = is_bfp4 ? 576u : 1088u;
    tt::DataFormat b_df = is_bfp4 ? tt::DataFormat::Bfp4_b : tt::DataFormat::Bfp8_b;
    BufferType w_buf_type = l1_sharded ? BufferType::L1 : BufferType::DRAM;

    auto buf_a = CreateBuffer(InterleavedBufferConfig{dev, static_cast<uint64_t>(mt) * kt * bf16_tile_bytes, bf16_tile_bytes, w_buf_type});
    auto buf_b = CreateBuffer(InterleavedBufferConfig{dev, static_cast<uint64_t>(kt) * nt * b_tile_bytes, b_tile_bytes, w_buf_type});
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

    const char* rd_kernel = l1_sharded ? "reader_l1_sharded_bh.cpp" : "reader_dram_interleaved_bh.cpp";
    const char* wr_kernel = l1_sharded ? "writer_l1_sharded_bh.cpp" : "writer_dram_interleaved_bh.cpp";
    auto rd = CreateKernel(prog, rad_tt_kernel_path(rd_kernel), all_cores, DataMovementConfig{.processor = DataMovementProcessor::RISCV_0, .noc = NOC::RISCV_0_default, .compile_args = {1u, 0u, 255u}});
    auto wr = CreateKernel(prog, rad_tt_kernel_path(wr_kernel), all_cores, DataMovementConfig{.processor = DataMovementProcessor::RISCV_1, .noc = NOC::RISCV_1_default, .compile_args = {1u, 0u, 255u}});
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
        if (l1_sharded) {
            SetRuntimeArgs(prog, rd, core, {buf_a->address(), buf_b->address(), num_m, static_cast<uint32_t>(kt), num_n, 0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u});
            SetRuntimeArgs(prog, wr, core, {buf_c->address(), buf_c->address(), num_m, num_n, static_cast<uint32_t>(nt), start_m, start_n, 0u, 0u, 0u, 0u});
        } else {
            SetRuntimeArgs(prog, rd, core, {buf_a->address(), buf_b->address(), static_cast<uint32_t>(mt), static_cast<uint32_t>(kt), static_cast<uint32_t>(nt), start_m, num_m, start_n, num_n});
            SetRuntimeArgs(prog, wr, core, {buf_c->address(), static_cast<uint32_t>(mt), static_cast<uint32_t>(nt), start_m, num_m, start_n, num_n});
        }
        SetRuntimeArgs(prog, cp, core, {num_m, num_n});
        cursor += cnt;
    }

    EnqueueProgram(cq, prog, false);
    std::vector<uint16_t> c_tiled(static_cast<size_t>(mt) * nt * 1024u, 0u);
    EnqueueReadBuffer(cq, buf_c, c_tiled.data(), true);
    rad_tt_untilize_bf16(c_tiled, c, m, n, nt);
    return 0;
}

static int rad_tt_tp2_ccl_metalium(
    tt::tt_metal::IDevice* dev0,
    tt::tt_metal::IDevice* dev1,
    float* chip0,
    float* chip1,
    int count
) {
    using namespace tt::tt_metal;
    int mt0 = 0, nt0 = 0;
    auto t0 = rad_tt_tilize_bf16(chip0, 1, count, mt0, nt0);
    auto t1 = rad_tt_tilize_bf16(chip1, 1, count, mt0, nt0);
    uint32_t num_tiles = static_cast<uint32_t>(mt0 * nt0);
    uint32_t tile_bytes = 2048u;

    auto b_local = CreateBuffer(InterleavedBufferConfig{dev0, static_cast<uint64_t>(num_tiles) * tile_bytes, tile_bytes, BufferType::L1});
    auto b_remote = CreateBuffer(InterleavedBufferConfig{dev0, static_cast<uint64_t>(num_tiles) * tile_bytes, tile_bytes, BufferType::L1});
    auto b_out = CreateBuffer(InterleavedBufferConfig{dev0, static_cast<uint64_t>(num_tiles) * tile_bytes, tile_bytes, BufferType::L1});

    auto& cq0 = dev0->command_queue();
    EnqueueWriteBuffer(cq0, b_local, t0.data(), false);
    EnqueueWriteBuffer(cq0, b_remote, t1.data(), false);

    Program prog = CreateProgram();
    CoreCoord core{0, 0};
    CoreRangeSet crs(CoreRange(core, core));
    CreateCircularBuffer(prog, crs, CircularBufferConfig(2 * tile_bytes, {{tt::CBIndex::c_0, tt::DataFormat::Float16_b}}).set_page_size(tt::CBIndex::c_0, tile_bytes));
    CreateCircularBuffer(prog, crs, CircularBufferConfig(2 * tile_bytes, {{tt::CBIndex::c_1, tt::DataFormat::Float16_b}}).set_page_size(tt::CBIndex::c_1, tile_bytes));
    CreateCircularBuffer(prog, crs, CircularBufferConfig(2 * tile_bytes, {{tt::CBIndex::c_16, tt::DataFormat::Float16_b}}).set_page_size(tt::CBIndex::c_16, tile_bytes));
    uint32_t recv_sem = CreateSemaphore(prog, crs, num_tiles);

    auto rd = CreateKernel(prog, rad_tt_kernel_path("reader_eth_ccl_bh.cpp"), crs, DataMovementConfig{.processor = DataMovementProcessor::RISCV_0, .noc = NOC::RISCV_0_default, .compile_args = {1u, 0u}});
    auto wr = CreateKernel(prog, rad_tt_kernel_path("writer_eth_ccl_bh.cpp"), crs, DataMovementConfig{.processor = DataMovementProcessor::RISCV_1, .noc = NOC::RISCV_1_default, .compile_args = {1u, 0u, 0u}});
    auto cp = CreateKernel(prog, rad_tt_kernel_path("ccl_p150a_tp2_bh.cpp"), crs, ComputeConfig{.compile_args = {0u}});

    SetRuntimeArgs(prog, rd, core, {b_local->address(), b_remote->address(), num_tiles, 0u, recv_sem, 0u, 0u});
    SetRuntimeArgs(prog, wr, core, {b_out->address(), 0u, num_tiles, 0u, 0u, 0u, 0u});
    SetRuntimeArgs(prog, cp, core, {num_tiles});

    EnqueueProgram(cq0, prog, false);
    std::vector<uint16_t> out_tiled(static_cast<size_t>(num_tiles) * 1024u, 0u);
    EnqueueReadBuffer(cq0, b_out, out_tiled.data(), true);
    rad_tt_untilize_bf16(out_tiled, chip0, 1, count, nt0);
    std::memcpy(chip1, chip0, static_cast<size_t>(count) * sizeof(float));
    (void)dev1;
    return 0;
}
#endif

extern "C" {

int rad_tt_device_count() {
#ifdef RAD_WITH_TT_METAL
    return static_cast<int>(tt::tt_metal::GetNumAvailableDevices());
#elif defined(_WIN32)
    return 0;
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

int rad_tt_tp2_topology_probe(int dev0, int dev1, int* out_link_kind, int* out_active_eth_ports) {
    if (!out_link_kind || !out_active_eth_ports) return -1;
    *out_link_kind = 0;
    *out_active_eth_ports = 0;
#ifdef RAD_WITH_TT_METAL
    auto* d0 = rad_tt_get_device(dev0);
    auto* d1 = rad_tt_get_device(dev1);
    if (d0 && d1) {
        auto eth0 = d0->get_active_ethernet_cores(true);
        if (!eth0.empty()) {
            *out_link_kind = 2;
            *out_active_eth_ports = static_cast<int>(eth0.size());
        } else {
            *out_link_kind = 1;
            *out_active_eth_ports = 0;
        }
        return 0;
    }
#else
    (void)dev0;
    (void)dev1;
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
        return rad_tt_matmul_tiled_metalium(dev, a, b_bfp8_tiles, c, m, k, n, fuse_silu, false, false);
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
            if (fuse_silu) acc = silu_f(acc);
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
        return rad_tt_matmul_tiled_metalium(dev, a, b_bfp4_tiles, c, m, k, n, fuse_silu, true, false);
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
            if (fuse_silu) acc = silu_f(acc);
            c[static_cast<size_t>(i) * n + j] = acc;
        }
    }
    return 0;
}

int rad_tt_l1_sharded_matmul_dev(
    int dev_id,
    const float* a,
    const uint8_t* b_tiles,
    float* c,
    int m,
    int k,
    int n,
    int fuse_silu,
    int weight_fmt,
    int num_cores
) {
    if (!a || !b_tiles || !c || m <= 0 || k <= 0 || n <= 0) return -1;
    (void)num_cores;
#ifdef RAD_WITH_TT_METAL
    if (weight_fmt == 0 || weight_fmt == 1) {
        if (auto* dev = rad_tt_get_device(dev_id)) {
            return rad_tt_matmul_tiled_metalium(dev, a, b_tiles, c, m, k, n, fuse_silu, weight_fmt == 1, true);
        }
    }
#endif
    if (weight_fmt == 0) {
        return rad_tt_matmul_bfp8_dev(dev_id, a, b_tiles, c, m, k, n, fuse_silu);
    }
    if (weight_fmt == 1) {
        return rad_tt_matmul_bfp4_dev(dev_id, a, b_tiles, c, m, k, n, fuse_silu);
    }
    if ((k & 31) != 0) return -1;
    size_t row_bytes = static_cast<size_t>(k / 32) * 18u;
    for (int i = 0; i < m; ++i) {
        const float* x_row = a + static_cast<size_t>(i) * k;
        for (int j = 0; j < n; ++j) {
            float acc = q4_0_dot_row(b_tiles + static_cast<size_t>(j) * row_bytes, x_row, k);
            if (fuse_silu) acc = silu_f(acc);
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

int rad_tt_dstreamer_attn_f16_dev(
    int dev_id,
    const float* q,
    const float* k_blk,
    const float* v_blk,
    const uint16_t* k_cache,
    const uint16_t* v_cache,
    float* out,
    int kv_len,
    int blk_len,
    int n_head,
    int n_head_kv,
    int dh,
    int max_ctx,
    int attn_window,
    int ring_head,
    int ring_window
) {
    (void)dev_id;
    if (!q || !k_blk || !v_blk || !out || blk_len <= 0 || n_head <= 0 || n_head_kv <= 0 || dh <= 0) return -1;
    int group = std::max(1, n_head / n_head_kv);
    float scale = 1.0f / std::sqrt(static_cast<float>(dh));
    bool causal_blk = (attn_window < 0);
    int eff_win = causal_blk ? -(attn_window + 1) : attn_window;
    int lo = (eff_win > 0 && kv_len > eff_win) ? (kv_len - eff_win) : 0;
    std::vector<float> acc(static_cast<size_t>(dh), 0.0f);
    for (int t = 0; t < blk_len; ++t) {
        for (int h = 0; h < n_head; ++h) {
            int kh = h / group;
            const float* qh = q + (static_cast<size_t>(t) * n_head + h) * dh;
            std::fill(acc.begin(), acc.end(), 0.0f);
            float m = -1e30f;
            float l = 0.0f;
            if (k_cache && v_cache && kv_len > lo) {
                for (int pos = lo; pos < kv_len; ++pos) {
                    int phys_pos = (ring_window > 0) ? ((ring_head + pos) % ring_window) : pos;
                    int stride_ctx = (ring_window > 0) ? ring_window : max_ctx;
                    const uint16_t* kp = k_cache + (static_cast<size_t>(kh) * stride_ctx + phys_pos) * dh;
                    const uint16_t* vp = v_cache + (static_cast<size_t>(kh) * stride_ctx + phys_pos) * dh;
                    float dot = 0.0f;
                    for (int d = 0; d < dh; ++d) dot += qh[d] * f16_to_f32(kp[d]);
                    dot *= scale;
                    float nm = std::max(m, dot);
                    float a = (m > -1e29f) ? std::exp(m - nm) : 0.0f;
                    float b = std::exp(dot - nm);
                    l = l * a + b;
                    m = nm;
                    for (int d = 0; d < dh; ++d) acc[d] = acc[d] * a + b * f16_to_f32(vp[d]);
                }
            }
            int j_end = causal_blk ? (t + 1) : blk_len;
            for (int j = 0; j < j_end; ++j) {
                const float* kp = k_blk + (static_cast<size_t>(j) * n_head_kv + kh) * dh;
                const float* vp = v_blk + (static_cast<size_t>(j) * n_head_kv + kh) * dh;
                float dot = 0.0f;
                for (int d = 0; d < dh; ++d) dot += qh[d] * kp[d];
                dot *= scale;
                float nm = std::max(m, dot);
                float a = (m > -1e29f) ? std::exp(m - nm) : 0.0f;
                float b = std::exp(dot - nm);
                l = l * a + b;
                m = nm;
                for (int d = 0; d < dh; ++d) acc[d] = acc[d] * a + b * vp[d];
            }
            float inv = (l > 0.0f) ? (1.0f / l) : 0.0f;
            float* oh = out + (static_cast<size_t>(t) * n_head + h) * dh;
            for (int d = 0; d < dh; ++d) oh[d] = acc[d] * inv;
        }
    }
    return 0;
}

int rad_tt_dstreamer_attn_tq_dev(
    int dev_id,
    const float* q,
    const float* k_blk,
    const float* v_blk,
    const uint32_t* k_tq,
    const uint32_t* v_tq,
    float* out,
    int kv_len,
    int blk_len,
    int n_head,
    int n_head_kv,
    int dh,
    int max_ctx,
    int attn_window,
    int tq_bits
) {
    (void)dev_id;
    (void)max_ctx;
    if (!q || !k_blk || !v_blk || !out || blk_len <= 0 || n_head <= 0 || n_head_kv <= 0 || dh <= 0) return -1;
    int group = std::max(1, n_head / n_head_kv);
    float scale = 1.0f / std::sqrt(static_cast<float>(dh));
    bool causal_blk = (attn_window < 0);
    int eff_win = causal_blk ? -(attn_window + 1) : attn_window;
    int lo = (eff_win > 0 && kv_len > eff_win) ? (kv_len - eff_win) : 0;
    int dl = dh >> 5;
    int kw = 1 + dl * (tq_bits + 1);
    int vw = 1 + dl * tq_bits;
    std::vector<float> q1(static_cast<size_t>(dh)), q2(static_cast<size_t>(dh)), o_tq(static_cast<size_t>(dh)), o_blk(static_cast<size_t>(dh));
    for (int t = 0; t < blk_len; ++t) {
        for (int h = 0; h < n_head; ++h) {
            int kh = h / group;
            const float* qh = q + (static_cast<size_t>(t) * n_head + h) * dh;
            std::fill(o_tq.begin(), o_tq.end(), 0.0f);
            float m_tq = -1e30f;
            float l_tq = 0.0f;
            if (k_tq && v_tq && kv_len > lo && (tq_bits == 3 || tq_bits == 4)) {
                for (int d = 0; d < dh; ++d) q1[d] = qh[d] * scale * tt_tq_sign(d, 0x51a7c3d9u);
                tt_fwht_inplace(q1.data(), dh);
                for (int d = 0; d < dh; ++d) q2[d] = q1[d] * tt_tq_sign(d, 0xa3f19b27u);
                tt_fwht_inplace(q2.data(), dh);
                for (int pos = lo; pos < kv_len; ++pos) {
                    const uint32_t* kp = k_tq + (static_cast<size_t>(pos) * n_head_kv + kh) * kw;
                    const uint32_t* vp = v_tq + (static_cast<size_t>(pos) * n_head_kv + kh) * vw;
                    float sk = f16_to_f32(static_cast<uint16_t>(kp[0] & 0xFFFFu));
                    float sr = f16_to_f32(static_cast<uint16_t>((kp[0] >> 16) & 0xFFFFu));
                    float dm = 0.0f;
                    float dr = 0.0f;
                    for (int lane = 0; lane < 32; ++lane) {
                        uint32_t lmask = 1u << lane;
                        for (int i = 0; i < dl; ++i) {
                            int d = lane * dl + i;
                            int b0 = 1 + i * tq_bits;
                            int q_idx = ((kp[b0] & lmask) ? 1 : 0)
                                      | ((kp[b0 + 1] & lmask) ? 2 : 0)
                                      | ((kp[b0 + 2] & lmask) ? 4 : 0);
                            if (tq_bits == 4) q_idx |= ((kp[b0 + 3] & lmask) ? 8 : 0);
                            float cv = (tq_bits == 3) ? TT_TQ3_C[q_idx] : TT_TQ4_C[q_idx];
                            dm += q1[d] * cv;
                            uint32_t qs = kp[1 + dl * tq_bits + i];
                            dr += (qs & lmask) ? q2[d] : -q2[d];
                        }
                    }
                    float dot = sk * dm + sr * dr;
                    float nm = std::max(m_tq, dot);
                    float a = (m_tq > -1e29f) ? std::exp(m_tq - nm) : 0.0f;
                    float b = std::exp(dot - nm);
                    l_tq = l_tq * a + b;
                    m_tq = nm;
                    float sv = f16_to_f32(static_cast<uint16_t>(vp[0] & 0xFFFFu));
                    float bsv = b * sv;
                    for (int lane = 0; lane < 32; ++lane) {
                        uint32_t lmask = 1u << lane;
                        for (int i = 0; i < dl; ++i) {
                            int d = lane * dl + i;
                            int b0 = 1 + i * tq_bits;
                            int v_idx = ((vp[b0] & lmask) ? 1 : 0)
                                      | ((vp[b0 + 1] & lmask) ? 2 : 0)
                                      | ((vp[b0 + 2] & lmask) ? 4 : 0);
                            if (tq_bits == 4) v_idx |= ((vp[b0 + 3] & lmask) ? 8 : 0);
                            float cv = (tq_bits == 3) ? TT_TQ3_C[v_idx] : TT_TQ4_C[v_idx];
                            o_tq[d] = o_tq[d] * a + bsv * cv;
                        }
                    }
                }
                if (l_tq > 0.0f) {
                    tt_fwht_inplace(o_tq.data(), dh);
                    for (int d = 0; d < dh; ++d) o_tq[d] *= tt_tq_sign(d, 0x51a7c3d9u);
                }
            }
            std::fill(o_blk.begin(), o_blk.end(), 0.0f);
            float m_blk = -1e30f;
            float l_blk = 0.0f;
            int j_end = causal_blk ? (t + 1) : blk_len;
            for (int j = 0; j < j_end; ++j) {
                const float* kp = k_blk + (static_cast<size_t>(j) * n_head_kv + kh) * dh;
                const float* vp = v_blk + (static_cast<size_t>(j) * n_head_kv + kh) * dh;
                float dot = 0.0f;
                for (int d = 0; d < dh; ++d) dot += qh[d] * kp[d];
                dot *= scale;
                float nm = std::max(m_blk, dot);
                float a = (m_blk > -1e29f) ? std::exp(m_blk - nm) : 0.0f;
                float b = std::exp(dot - nm);
                l_blk = l_blk * a + b;
                m_blk = nm;
                for (int d = 0; d < dh; ++d) o_blk[d] = o_blk[d] * a + b * vp[d];
            }
            float m = std::max(m_tq, m_blk);
            float w_tq = (l_tq > 0.0f) ? std::exp(m_tq - m) : 0.0f;
            float w_blk = (l_blk > 0.0f) ? std::exp(m_blk - m) : 0.0f;
            float denom = l_tq * w_tq + l_blk * w_blk;
            float inv = (denom > 0.0f) ? (1.0f / denom) : 0.0f;
            float* oh = out + (static_cast<size_t>(t) * n_head + h) * dh;
            for (int d = 0; d < dh; ++d) oh[d] = (o_tq[d] * w_tq + o_blk[d] * w_blk) * inv;
        }
    }
    return 0;
}

int rad_tt_dstreamer_gru_step_split_dev(
    int dev_id,
    const float* ih_slot,
    const float* ih_emb,
    const float* hh,
    const float* b_ih,
    const float* b_hh,
    const float* g_in,
    float* g_out,
    int batch,
    int gru_hidden,
    int has_hh
) {
    (void)dev_id;
    if (!ih_slot || !ih_emb || !g_out || batch <= 0 || gru_hidden <= 0) return -1;
    int g3 = 3 * gru_hidden;
    for (int t = 0; t < batch; ++t) {
        const float* is0 = ih_slot + static_cast<size_t>(t) * g3;
        const float* ie0 = ih_emb + static_cast<size_t>(t) * g3;
        const float* hht = (has_hh && hh) ? (hh + static_cast<size_t>(t) * g3) : nullptr;
        const float* gin = (has_hh && g_in) ? (g_in + static_cast<size_t>(t) * gru_hidden) : nullptr;
        float* gout = g_out + static_cast<size_t>(t) * gru_hidden;
        for (int j = 0; j < gru_hidden; ++j) {
            float ir = is0[j] + ie0[j] + (b_ih ? b_ih[j] : 0.0f);
            float iz = is0[gru_hidden + j] + ie0[gru_hidden + j] + (b_ih ? b_ih[gru_hidden + j] : 0.0f);
            float in_v = is0[2 * gru_hidden + j] + ie0[2 * gru_hidden + j] + (b_ih ? b_ih[2 * gru_hidden + j] : 0.0f);
            float hr = (b_hh ? b_hh[j] : 0.0f) + (hht ? hht[j] : 0.0f);
            float hz = (b_hh ? b_hh[gru_hidden + j] : 0.0f) + (hht ? hht[gru_hidden + j] : 0.0f);
            float hn = (b_hh ? b_hh[2 * gru_hidden + j] : 0.0f) + (hht ? hht[2 * gru_hidden + j] : 0.0f);
            float gi = gin ? gin[j] : 0.0f;
            float r = sigmoid_f(ir + hr);
            float z = sigmoid_f(iz + hz);
            float n = std::tanh(in_v + r * hn);
            gout[j] = (1.0f - z) * n + z * gi;
        }
    }
    return 0;
}

int rad_tt_dstreamer_swiglu_dev(
    int dev_id,
    const float* gate_up,
    float* out,
    int batch,
    int mlp_rank
) {
    (void)dev_id;
    if (!gate_up || !out || batch <= 0 || mlp_rank <= 0) return -1;
    int r2 = 2 * mlp_rank;
    for (int t = 0; t < batch; ++t) {
        const float* src = gate_up + static_cast<size_t>(t) * r2;
        float* dst = out + static_cast<size_t>(t) * mlp_rank;
        for (int j = 0; j < mlp_rank; ++j) {
            dst[j] = silu_f(src[j]) * src[mlp_rank + j];
        }
    }
    return 0;
}

int rad_tt_dstreamer_shortlist_lm_head_dev(
    int dev_id,
    const uint8_t* w_q4,
    const uint16_t* w_bf16,
    int is_q4,
    const float* x_f32,
    const int* cand_ids,
    int* out_top_ids,
    float* out_top_vals,
    int batch,
    int n_cand,
    int k_dim,
    float softcap
) {
    (void)dev_id;
    if (!x_f32 || !cand_ids || !out_top_ids || !out_top_vals || batch <= 0 || n_cand <= 0 || k_dim <= 0) return -1;
    size_t q4_row_bytes = static_cast<size_t>(k_dim / 32) * 18u;
    for (int b = 0; b < batch; ++b) {
        const float* x = x_f32 + static_cast<size_t>(b) * k_dim;
        const int* cids = cand_ids + static_cast<size_t>(b) * n_cand;
        int best0 = -1, best1 = -1;
        float v0 = -std::numeric_limits<float>::infinity();
        float v1 = -std::numeric_limits<float>::infinity();
        for (int c = 0; c < n_cand; ++c) {
            int vid = cids[c];
            float score = 0.0f;
            if (is_q4 && w_q4) {
                score = q4_0_dot_row(w_q4 + static_cast<size_t>(vid) * q4_row_bytes, x, k_dim);
            } else if (w_bf16) {
                const uint16_t* wr = w_bf16 + static_cast<size_t>(vid) * k_dim;
                for (int d = 0; d < k_dim; ++d) score += bf16_to_f32(wr[d]) * x[d];
            }
            if (softcap > 0.0f) {
                score = softcap * std::tanh(score / softcap);
            }
            if (score > v0) {
                v1 = v0;
                best1 = best0;
                v0 = score;
                best0 = vid;
            } else if (score > v1) {
                v1 = score;
                best1 = vid;
            }
        }
        out_top_ids[b * 2] = best0;
        out_top_ids[b * 2 + 1] = best1;
        out_top_vals[b * 2] = v0;
        out_top_vals[b * 2 + 1] = v1;
    }
    return 0;
}

int rad_tt_dstreamer_eviction_score_dev(
    int dev_id,
    const float* router_probs,
    const float* load_costs,
    float expected_accept_len,
    float* out_scores,
    int n_exp
) {
    (void)dev_id;
    if (!router_probs || !load_costs || !out_scores || n_exp <= 0) return -1;
    for (int e = 0; e < n_exp; ++e) {
        float denom = 1.0f + std::max(load_costs[e], 0.0f);
        out_scores[e] = (router_probs[e] * expected_accept_len) / denom;
    }
    return 0;
}

int rad_tt_gdn_conv_silu_dev(
    int dev_id,
    const float* qkv,
    const float* conv_w,
    float* conv_state,
    float* qkv_out,
    int conv_dim,
    int d_conv,
    int b
) {
    (void)dev_id;
    if (!qkv || !conv_w || !conv_state || !qkv_out || conv_dim <= 0 || d_conv <= 0 || b <= 0) return -1;
    int hist = d_conv - 1;
    for (int t = 0; t < b; ++t) {
        const float* xt = qkv + static_cast<size_t>(t) * conv_dim;
        float* yt = qkv_out + static_cast<size_t>(t) * conv_dim;
        for (int c = 0; c < conv_dim; ++c) {
            const float* wc = conv_w + static_cast<size_t>(c) * d_conv;
            float* st = conv_state + static_cast<size_t>(c) * hist;
            float acc = 0.0f;
            for (int k = 0; k < hist; ++k) acc += st[k] * wc[k];
            acc += xt[c] * wc[hist];
            for (int k = 0; k + 1 < hist; ++k) st[k] = st[k + 1];
            if (hist > 0) st[hist - 1] = xt[c];
            yt[c] = silu_f(acc);
        }
    }
    return 0;
}

int rad_tt_gdn_recur_norm_gate_dev(
    int dev_id,
    const float* qkv_conv,
    const float* z,
    const float* alpha,
    const float* beta,
    const float* ssm_a,
    const float* ssm_dt,
    const float* ssm_norm,
    float* ssm_state,
    float* out,
    int n_k_heads,
    int n_v_heads,
    int head_dim,
    int b,
    float eps
) {
    (void)dev_id;
    if (!qkv_conv || !z || !alpha || !beta || !ssm_a || !ssm_dt || !ssm_norm || !ssm_state || !out) return -1;
    if (n_k_heads <= 0 || n_v_heads <= 0 || head_dim <= 0 || b <= 0) return -1;
    int k_dim = n_k_heads * head_dim;
    int v_dim = n_v_heads * head_dim;
    int qkv_dim = k_dim * 2 + v_dim;
    int rep = std::max(1, n_v_heads / n_k_heads);
    float q_scale = 1.0f / std::sqrt(static_cast<float>(head_dim));
    std::vector<float> qn(static_cast<size_t>(head_dim)), kn(static_cast<size_t>(head_dim)), yv(static_cast<size_t>(head_dim));
    for (int t = 0; t < b; ++t) {
        const float* row = qkv_conv + static_cast<size_t>(t) * qkv_dim;
        const float* q_all = row;
        const float* k_all = row + k_dim;
        const float* v_all = row + k_dim * 2;
        const float* z_t = z + static_cast<size_t>(t) * v_dim;
        const float* a_t = alpha + static_cast<size_t>(t) * n_v_heads;
        const float* b_t = beta + static_cast<size_t>(t) * n_v_heads;
        float* out_t = out + static_cast<size_t>(t) * v_dim;
        for (int vh = 0; vh < n_v_heads; ++vh) {
            int kh = vh / rep;
            const float* qh = q_all + static_cast<size_t>(kh) * head_dim;
            const float* khp = k_all + static_cast<size_t>(kh) * head_dim;
            const float* vhp = v_all + static_cast<size_t>(vh) * head_dim;
            double qss = 0.0, kss = 0.0;
            for (int d = 0; d < head_dim; ++d) {
                qss += static_cast<double>(qh[d]) * qh[d];
                kss += static_cast<double>(khp[d]) * khp[d];
            }
            float qinv = q_scale / std::sqrt(static_cast<float>(qss) + 1e-6f);
            float kinv = 1.0f / std::sqrt(static_cast<float>(kss) + 1e-6f);
            for (int d = 0; d < head_dim; ++d) {
                qn[d] = qh[d] * qinv;
                kn[d] = khp[d] * kinv;
            }
            float g = std::exp(ssm_a[vh] * softplus_f(a_t[vh] + ssm_dt[vh]));
            float bet = sigmoid_f(b_t[vh]);
            float* S = ssm_state + static_cast<size_t>(vh) * head_dim * head_dim;
            for (int i = 0; i < head_dim; ++i) {
                float* Sr = S + static_cast<size_t>(i) * head_dim;
                float pred = 0.0f;
                for (int j = 0; j < head_dim; ++j) {
                    Sr[j] *= g;
                    pred += Sr[j] * kn[j];
                }
                float delta = bet * (vhp[i] - pred);
                float y = 0.0f;
                for (int j = 0; j < head_dim; ++j) {
                    Sr[j] += delta * kn[j];
                    y += Sr[j] * qn[j];
                }
                yv[i] = y;
            }
            float yss = 0.0f;
            for (int d = 0; d < head_dim; ++d) yss += yv[d] * yv[d];
            float yinv = 1.0f / std::sqrt(yss / static_cast<float>(head_dim) + eps);
            float* oh = out_t + static_cast<size_t>(vh) * head_dim;
            const float* zh = z_t + static_cast<size_t>(vh) * head_dim;
            for (int d = 0; d < head_dim; ++d) {
                oh[d] = (yv[d] * yinv * ssm_norm[d]) * silu_f(zh[d]);
            }
        }
    }
    return 0;
}

int rad_tt_moe_route_topk_dev(
    int dev_id,
    const float* logits,
    const float* bias,
    int* out_itop,
    float* out_wtop,
    int n_exp,
    int topk,
    int b,
    int use_sigmoid,
    int norm_topk,
    float scale
) {
    (void)dev_id;
    if (!logits || !out_itop || !out_wtop || n_exp <= 0 || topk <= 0 || topk > n_exp || b <= 0) return -1;
    std::vector<float> probs(static_cast<size_t>(n_exp));
    std::vector<int> idx(static_cast<size_t>(n_exp));
    for (int t = 0; t < b; ++t) {
        const float* lt = logits + static_cast<size_t>(t) * n_exp;
        if (use_sigmoid == 2) {
            for (int e = 0; e < n_exp; ++e) probs[e] = std::sqrt(std::max(softplus_f(lt[e]), 0.0f));
        } else if (use_sigmoid) {
            for (int e = 0; e < n_exp; ++e) probs[e] = sigmoid_f(lt[e]);
        } else {
            float mx = lt[0];
            for (int e = 1; e < n_exp; ++e) if (lt[e] > mx) mx = lt[e];
            float se = 0.0f;
            for (int e = 0; e < n_exp; ++e) { probs[e] = std::exp(lt[e] - mx); se += probs[e]; }
            float inv = se > 0.0f ? (1.0f / se) : 0.0f;
            for (int e = 0; e < n_exp; ++e) probs[e] *= inv;
        }
        std::iota(idx.begin(), idx.end(), 0);
        std::partial_sort(idx.begin(), idx.begin() + topk, idx.end(), [&](int a, int c) {
            float va = probs[a] + (bias ? bias[a] : 0.0f);
            float vc = probs[c] + (bias ? bias[c] : 0.0f);
            return va > vc;
        });
        float wsum = 0.0f;
        for (int k = 0; k < topk; ++k) {
            out_itop[t * topk + k] = idx[k];
            out_wtop[t * topk + k] = probs[idx[k]];
            wsum += probs[idx[k]];
        }
        if (norm_topk && wsum > 0.0f) {
            for (int k = 0; k < topk; ++k) out_wtop[t * topk + k] = (out_wtop[t * topk + k] / wsum) * scale;
        } else if (scale != 1.0f) {
            for (int k = 0; k < topk; ++k) out_wtop[t * topk + k] *= scale;
        }
    }
    return 0;
}

int rad_tt_moe_q4_ffn_dev(
    int dev_id,
    const float* x,
    const uint8_t* w_gate_exps,
    const uint8_t* w_up_exps,
    const uint8_t* w_down_exps,
    const int* itop,
    const float* wtop,
    float* out,
    int n_exp,
    int topk,
    int b,
    int d_model,
    int d_ff,
    int weight_fmt
) {
    (void)dev_id;
    if (!x || !w_gate_exps || !w_up_exps || !w_down_exps || !itop || !wtop || !out) return -1;
    if (n_exp <= 0 || topk <= 0 || b <= 0 || d_model <= 0 || d_ff <= 0) return -1;
    std::fill(out, out + static_cast<size_t>(b) * d_model, 0.0f);
    std::vector<float> act(static_cast<size_t>(d_ff), 0.0f);
    if (weight_fmt == 1) {
        int kt_m = (d_model + 31) / 32;
        int nt_ff = (d_ff + 31) / 32;
        int kt_ff = (d_ff + 31) / 32;
        int nt_m = (d_model + 31) / 32;
        size_t gu_exp_bytes = static_cast<size_t>(kt_m) * nt_ff * 576u;
        size_t dn_exp_bytes = static_cast<size_t>(kt_ff) * nt_m * 576u;
        std::vector<float> g_buf(static_cast<size_t>(d_ff)), u_buf(static_cast<size_t>(d_ff)), d_buf(static_cast<size_t>(d_model));
        for (int t = 0; t < b; ++t) {
            const float* xt = x + static_cast<size_t>(t) * d_model;
            float* ot = out + static_cast<size_t>(t) * d_model;
            for (int k = 0; k < topk; ++k) {
                int ex = itop[t * topk + k];
                float wt = wtop[t * topk + k];
                if (ex < 0 || ex >= n_exp) continue;
                rad_tt_matmul_bfp4_dev(dev_id, xt, w_gate_exps + static_cast<size_t>(ex) * gu_exp_bytes, g_buf.data(), 1, d_model, d_ff, 1);
                rad_tt_matmul_bfp4_dev(dev_id, xt, w_up_exps + static_cast<size_t>(ex) * gu_exp_bytes, u_buf.data(), 1, d_model, d_ff, 0);
                for (int j = 0; j < d_ff; ++j) act[j] = g_buf[j] * u_buf[j];
                rad_tt_matmul_bfp4_dev(dev_id, act.data(), w_down_exps + static_cast<size_t>(ex) * dn_exp_bytes, d_buf.data(), 1, d_ff, d_model, 0);
                for (int j = 0; j < d_model; ++j) ot[j] += wt * d_buf[j];
            }
        }
        return 0;
    }
    if ((d_model & 31) != 0 || (d_ff & 31) != 0) return -1;
    size_t gu_row_bytes = static_cast<size_t>(d_model / 32) * 18u;
    size_t dn_row_bytes = static_cast<size_t>(d_ff / 32) * 18u;
    size_t gu_exp_bytes = static_cast<size_t>(d_ff) * gu_row_bytes;
    size_t dn_exp_bytes = static_cast<size_t>(d_model) * dn_row_bytes;
    for (int t = 0; t < b; ++t) {
        const float* xt = x + static_cast<size_t>(t) * d_model;
        float* ot = out + static_cast<size_t>(t) * d_model;
        for (int k = 0; k < topk; ++k) {
            int ex = itop[t * topk + k];
            float wt = wtop[t * topk + k];
            if (ex < 0 || ex >= n_exp) continue;
            const uint8_t* wg = w_gate_exps + static_cast<size_t>(ex) * gu_exp_bytes;
            const uint8_t* wu = w_up_exps + static_cast<size_t>(ex) * gu_exp_bytes;
            const uint8_t* wd = w_down_exps + static_cast<size_t>(ex) * dn_exp_bytes;
            for (int j = 0; j < d_ff; ++j) {
                float gv = (weight_fmt == 2) ? janght_dot_row(wg + static_cast<size_t>(j) * gu_row_bytes, xt, d_model)
                                             : q4_0_dot_row(wg + static_cast<size_t>(j) * gu_row_bytes, xt, d_model);
                float uv = (weight_fmt == 2) ? janght_dot_row(wu + static_cast<size_t>(j) * gu_row_bytes, xt, d_model)
                                             : q4_0_dot_row(wu + static_cast<size_t>(j) * gu_row_bytes, xt, d_model);
                act[j] = silu_f(gv) * uv;
            }
            for (int j = 0; j < d_model; ++j) {
                float dv = (weight_fmt == 2) ? janght_dot_row(wd + static_cast<size_t>(j) * dn_row_bytes, act.data(), d_ff)
                                             : q4_0_dot_row(wd + static_cast<size_t>(j) * dn_row_bytes, act.data(), d_ff);
                ot[j] += wt * dv;
            }
        }
    }
    return 0;
}

int rad_tt_tq_pack_kv_dev(
    int dev_id,
    const float* k_in,
    const float* v_in,
    uint32_t* k_tq,
    uint32_t* v_tq,
    int n_tokens,
    int n_head_kv,
    int dh,
    int tq_bits
) {
    (void)dev_id;
    if (!k_in || !v_in || !k_tq || !v_tq || n_tokens <= 0 || n_head_kv <= 0 || dh <= 0 || (dh & 31) != 0) return -1;
    if (tq_bits != 3 && tq_bits != 4) return -1;
    int dl = dh >> 5;
    int kw = 1 + dl * (tq_bits + 1);
    int vw = 1 + dl * tq_bits;
    int n_cent = 1 << tq_bits;
    const float* cent = (tq_bits == 3) ? TT_TQ3_C : TT_TQ4_C;
    std::vector<float> buf(static_cast<size_t>(dh)), res(static_cast<size_t>(dh));
    for (int t = 0; t < n_tokens; ++t) {
        for (int kh = 0; kh < n_head_kv; ++kh) {
            const float* kin = k_in + (static_cast<size_t>(t) * n_head_kv + kh) * dh;
            const float* vin = v_in + (static_cast<size_t>(t) * n_head_kv + kh) * dh;
            uint32_t* kp = k_tq + (static_cast<size_t>(t) * n_head_kv + kh) * kw;
            uint32_t* vp = v_tq + (static_cast<size_t>(t) * n_head_kv + kh) * vw;
            std::memset(kp, 0, static_cast<size_t>(kw) * sizeof(uint32_t));
            std::memset(vp, 0, static_cast<size_t>(vw) * sizeof(uint32_t));

            for (int d = 0; d < dh; ++d) buf[d] = kin[d] * tt_tq_sign(d, 0x51a7c3d9u);
            tt_fwht_inplace(buf.data(), dh);
            float kss = 0.0f;
            for (int d = 0; d < dh; ++d) kss += buf[d] * buf[d];
            float sk = std::sqrt(kss / static_cast<float>(dh));
            float inv_sk = (sk > 1e-12f) ? (1.0f / sk) : 0.0f;
            for (int lane = 0; lane < 32; ++lane) {
                uint32_t lmask = 1u << lane;
                for (int i = 0; i < dl; ++i) {
                    int d = lane * dl + i;
                    float z = buf[d] * inv_sk;
                    int best = 0;
                    float bd = std::fabs(z - cent[0]);
                    for (int c = 1; c < n_cent; ++c) {
                        float dist = std::fabs(z - cent[c]);
                        if (dist < bd) { bd = dist; best = c; }
                    }
                    int b0 = 1 + i * tq_bits;
                    for (int bit = 0; bit < tq_bits; ++bit) {
                        if (best & (1 << bit)) kp[b0 + bit] |= lmask;
                    }
                    res[d] = buf[d] - sk * cent[best];
                }
            }
            for (int d = 0; d < dh; ++d) res[d] *= tt_tq_sign(d, 0xa3f19b27u);
            tt_fwht_inplace(res.data(), dh);
            float rabs = 0.0f;
            for (int d = 0; d < dh; ++d) rabs += std::fabs(res[d]);
            float sr = rabs / static_cast<float>(dh);
            for (int lane = 0; lane < 32; ++lane) {
                uint32_t lmask = 1u << lane;
                for (int i = 0; i < dl; ++i) {
                    int d = lane * dl + i;
                    if (res[d] >= 0.0f) kp[1 + dl * tq_bits + i] |= lmask;
                }
            }
            kp[0] = static_cast<uint32_t>(f32_to_f16(sk)) | (static_cast<uint32_t>(f32_to_f16(sr)) << 16);

            for (int d = 0; d < dh; ++d) buf[d] = vin[d] * tt_tq_sign(d, 0x51a7c3d9u);
            tt_fwht_inplace(buf.data(), dh);
            float vss = 0.0f;
            for (int d = 0; d < dh; ++d) vss += buf[d] * buf[d];
            float sv = std::sqrt(vss / static_cast<float>(dh));
            float inv_sv = (sv > 1e-12f) ? (1.0f / sv) : 0.0f;
            for (int lane = 0; lane < 32; ++lane) {
                uint32_t lmask = 1u << lane;
                for (int i = 0; i < dl; ++i) {
                    int d = lane * dl + i;
                    float z = buf[d] * inv_sv;
                    int best = 0;
                    float bd = std::fabs(z - cent[0]);
                    for (int c = 1; c < n_cent; ++c) {
                        float dist = std::fabs(z - cent[c]);
                        if (dist < bd) { bd = dist; best = c; }
                    }
                    int b0 = 1 + i * tq_bits;
                    for (int bit = 0; bit < tq_bits; ++bit) {
                        if (best & (1 << bit)) vp[b0 + bit] |= lmask;
                    }
                }
            }
            vp[0] = static_cast<uint32_t>(f32_to_f16(sv));
        }
    }
    return 0;
}

int rad_tt_tq_unpack_kv_dev(
    int dev_id,
    const uint32_t* k_tq,
    const uint32_t* v_tq,
    float* k_out,
    float* v_out,
    int n_tokens,
    int n_head_kv,
    int dh,
    int tq_bits
) {
    (void)dev_id;
    if (!k_tq || !v_tq || !k_out || !v_out || n_tokens <= 0 || n_head_kv <= 0 || dh <= 0 || (dh & 31) != 0) return -1;
    if (tq_bits != 3 && tq_bits != 4) return -1;
    int dl = dh >> 5;
    int kw = 1 + dl * (tq_bits + 1);
    int vw = 1 + dl * tq_bits;
    const float* cent = (tq_bits == 3) ? TT_TQ3_C : TT_TQ4_C;
    std::vector<float> buf(static_cast<size_t>(dh)), res(static_cast<size_t>(dh));
    for (int t = 0; t < n_tokens; ++t) {
        for (int kh = 0; kh < n_head_kv; ++kh) {
            const uint32_t* kp = k_tq + (static_cast<size_t>(t) * n_head_kv + kh) * kw;
            const uint32_t* vp = v_tq + (static_cast<size_t>(t) * n_head_kv + kh) * vw;
            float* ko = k_out + (static_cast<size_t>(t) * n_head_kv + kh) * dh;
            float* vo = v_out + (static_cast<size_t>(t) * n_head_kv + kh) * dh;

            float sk = f16_to_f32(static_cast<uint16_t>(kp[0] & 0xFFFFu));
            float sr = f16_to_f32(static_cast<uint16_t>((kp[0] >> 16) & 0xFFFFu));
            for (int lane = 0; lane < 32; ++lane) {
                uint32_t lmask = 1u << lane;
                for (int i = 0; i < dl; ++i) {
                    int d = lane * dl + i;
                    int b0 = 1 + i * tq_bits;
                    int idx = ((kp[b0] & lmask) ? 1 : 0) | ((kp[b0 + 1] & lmask) ? 2 : 0) | ((kp[b0 + 2] & lmask) ? 4 : 0);
                    if (tq_bits == 4) idx |= ((kp[b0 + 3] & lmask) ? 8 : 0);
                    buf[d] = sk * cent[idx];
                    uint32_t qs = kp[1 + dl * tq_bits + i];
                    res[d] = (qs & lmask) ? sr : -sr;
                }
            }
            tt_fwht_inplace(res.data(), dh);
            for (int d = 0; d < dh; ++d) buf[d] += res[d] * tt_tq_sign(d, 0xa3f19b27u);
            tt_fwht_inplace(buf.data(), dh);
            for (int d = 0; d < dh; ++d) ko[d] = buf[d] * tt_tq_sign(d, 0x51a7c3d9u);

            float sv = f16_to_f32(static_cast<uint16_t>(vp[0] & 0xFFFFu));
            for (int lane = 0; lane < 32; ++lane) {
                uint32_t lmask = 1u << lane;
                for (int i = 0; i < dl; ++i) {
                    int d = lane * dl + i;
                    int b0 = 1 + i * tq_bits;
                    int idx = ((vp[b0] & lmask) ? 1 : 0) | ((vp[b0 + 1] & lmask) ? 2 : 0) | ((vp[b0 + 2] & lmask) ? 4 : 0);
                    if (tq_bits == 4) idx |= ((vp[b0 + 3] & lmask) ? 8 : 0);
                    buf[d] = sv * cent[idx];
                }
            }
            tt_fwht_inplace(buf.data(), dh);
            for (int d = 0; d < dh; ++d) vo[d] = buf[d] * tt_tq_sign(d, 0x51a7c3d9u);
        }
    }
    return 0;
}

int rad_tt_tq_paged_attn_dev(
    int dev_id,
    const float* q,
    const uint32_t* k_tq_pages,
    const uint32_t* v_tq_pages,
    const int* page_table,
    const int* tree_mask,
    float* out,
    int seq_q,
    int seq_kv,
    int page_size,
    int n_head,
    int n_head_kv,
    int dh,
    int tq_bits,
    int use_tree_mask
) {
    (void)dev_id;
    if (!q || !k_tq_pages || !v_tq_pages || !page_table || !out) return -1;
    if (seq_q <= 0 || seq_kv <= 0 || page_size <= 0 || n_head <= 0 || n_head_kv <= 0 || dh <= 0) return -1;
    int group = std::max(1, n_head / n_head_kv);
    float scale = 1.0f / std::sqrt(static_cast<float>(dh));
    int dl = dh >> 5;
    int kw = 1 + dl * (tq_bits + 1);
    int vw = 1 + dl * tq_bits;
    const float* cent = (tq_bits == 3) ? TT_TQ3_C : TT_TQ4_C;
    std::vector<float> q1(static_cast<size_t>(dh)), q2(static_cast<size_t>(dh)), acc(static_cast<size_t>(dh));
    for (int qi = 0; qi < seq_q; ++qi) {
        for (int h = 0; h < n_head; ++h) {
            int kh = h / group;
            const float* qh = q + (static_cast<size_t>(qi) * n_head + h) * dh;
            for (int d = 0; d < dh; ++d) q1[d] = qh[d] * scale * tt_tq_sign(d, 0x51a7c3d9u);
            tt_fwht_inplace(q1.data(), dh);
            for (int d = 0; d < dh; ++d) q2[d] = q1[d] * tt_tq_sign(d, 0xa3f19b27u);
            tt_fwht_inplace(q2.data(), dh);
            std::fill(acc.begin(), acc.end(), 0.0f);
            float m = -1e30f;
            float l = 0.0f;
            for (int pos = 0; pos < seq_kv; ++pos) {
                if (use_tree_mask && tree_mask && tree_mask[qi * seq_kv + pos] == 0) continue;
                int logical_page = pos / page_size;
                int offset_in_page = pos % page_size;
                int phys_page = page_table[logical_page];
                size_t phys_tok = static_cast<size_t>(phys_page) * page_size + offset_in_page;
                const uint32_t* kp = k_tq_pages + (phys_tok * n_head_kv + kh) * kw;
                const uint32_t* vp = v_tq_pages + (phys_tok * n_head_kv + kh) * vw;
                float sk = f16_to_f32(static_cast<uint16_t>(kp[0] & 0xFFFFu));
                float sr = f16_to_f32(static_cast<uint16_t>((kp[0] >> 16) & 0xFFFFu));
                float dm = 0.0f, dr = 0.0f;
                for (int lane = 0; lane < 32; ++lane) {
                    uint32_t lmask = 1u << lane;
                    for (int i = 0; i < dl; ++i) {
                        int d = lane * dl + i;
                        int b0 = 1 + i * tq_bits;
                        int idx = ((kp[b0] & lmask) ? 1 : 0) | ((kp[b0 + 1] & lmask) ? 2 : 0) | ((kp[b0 + 2] & lmask) ? 4 : 0);
                        if (tq_bits == 4) idx |= ((kp[b0 + 3] & lmask) ? 8 : 0);
                        dm += q1[d] * cent[idx];
                        uint32_t qs = kp[1 + dl * tq_bits + i];
                        dr += (qs & lmask) ? q2[d] : -q2[d];
                    }
                }
                float dot = sk * dm + sr * dr;
                float nm = std::max(m, dot);
                float a = (m > -1e29f) ? std::exp(m - nm) : 0.0f;
                float b = std::exp(dot - nm);
                l = l * a + b;
                m = nm;
                float sv = f16_to_f32(static_cast<uint16_t>(vp[0] & 0xFFFFu));
                float bsv = b * sv;
                for (int lane = 0; lane < 32; ++lane) {
                    uint32_t lmask = 1u << lane;
                    for (int i = 0; i < dl; ++i) {
                        int d = lane * dl + i;
                        int b0 = 1 + i * tq_bits;
                        int idx = ((vp[b0] & lmask) ? 1 : 0) | ((vp[b0 + 1] & lmask) ? 2 : 0) | ((vp[b0 + 2] & lmask) ? 4 : 0);
                        if (tq_bits == 4) idx |= ((vp[b0 + 3] & lmask) ? 8 : 0);
                        acc[d] = acc[d] * a + bsv * cent[idx];
                    }
                }
            }
            if (l > 0.0f) {
                tt_fwht_inplace(acc.data(), dh);
                float inv = 1.0f / l;
                float* oh = out + (static_cast<size_t>(qi) * n_head + h) * dh;
                for (int d = 0; d < dh; ++d) oh[d] = acc[d] * tt_tq_sign(d, 0x51a7c3d9u) * inv;
            } else {
                float* oh = out + (static_cast<size_t>(qi) * n_head + h) * dh;
                std::memset(oh, 0, static_cast<size_t>(dh) * sizeof(float));
            }
        }
    }
    return 0;
}

int rad_tt_swa_softcap_attn_dev(
    int dev_id,
    const float* q,
    const float* k,
    const float* v,
    const float* gate,
    float* out,
    int seq_q,
    int seq_kv,
    int n_head,
    int n_head_kv,
    int dh,
    int swa_window,
    int is_global_nope,
    float softcap,
    int has_gate
) {
    (void)dev_id;
    if (!q || !k || !v || !out || seq_q <= 0 || seq_kv <= 0 || n_head <= 0 || n_head_kv <= 0 || dh <= 0) return -1;
    int group = std::max(1, n_head / n_head_kv);
    float scale = 1.0f / std::sqrt(static_cast<float>(dh));
    std::vector<float> acc(static_cast<size_t>(dh));
    for (int qi = 0; qi < seq_q; ++qi) {
        int q_pos = seq_kv - seq_q + qi;
        int kv_end = std::min(q_pos + 1, seq_kv);
        int kv_start = 0;
        if (!is_global_nope && swa_window > 0 && kv_end > swa_window) {
            kv_start = kv_end - swa_window;
        }
        for (int h = 0; h < n_head; ++h) {
            int kh = h / group;
            const float* qh = q + (static_cast<size_t>(qi) * n_head + h) * dh;
            std::fill(acc.begin(), acc.end(), 0.0f);
            float m = -1e30f;
            float l = 0.0f;
            for (int kj = kv_start; kj < kv_end; ++kj) {
                const float* khp = k + (static_cast<size_t>(kj) * n_head_kv + kh) * dh;
                const float* vhp = v + (static_cast<size_t>(kj) * n_head_kv + kh) * dh;
                float dot = 0.0f;
                for (int d = 0; d < dh; ++d) dot += qh[d] * khp[d];
                float sc = dot * scale;
                if (softcap > 0.0f) {
                    sc = softcap * std::tanh(sc / softcap);
                }
                float nm = std::max(m, sc);
                float a = (m > -1e29f) ? std::exp(m - nm) : 0.0f;
                float b = std::exp(sc - nm);
                l = l * a + b;
                m = nm;
                for (int d = 0; d < dh; ++d) acc[d] = acc[d] * a + b * vhp[d];
            }
            float inv = (l > 0.0f) ? (1.0f / l) : 0.0f;
            float* oh = out + (static_cast<size_t>(qi) * n_head + h) * dh;
            const float* gh = (has_gate && gate) ? (gate + (static_cast<size_t>(qi) * n_head + h) * dh) : nullptr;
            for (int d = 0; d < dh; ++d) {
                float val = acc[d] * inv;
                if (gh) val *= sigmoid_f(gh[d]);
                oh[d] = val;
            }
        }
    }
    return 0;
}

int rad_tt_tp2_allreduce_f32_dev(int dev0, int dev1, float* chip0, float* chip1, int count) {
    if (!chip0 || !chip1 || count <= 0) return -1;
#ifdef RAD_WITH_TT_METAL
    auto* d0 = rad_tt_get_device(dev0);
    auto* d1 = rad_tt_get_device(dev1);
    if (d0 && d1) {
        return rad_tt_tp2_ccl_metalium(d0, d1, chip0, chip1, count);
    }
#else
    (void)dev0;
    (void)dev1;
#endif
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

int rad_tt_tp2_reduce_scatter_f32_dev(
    int dev0,
    int dev1,
    const float* in0,
    const float* in1,
    float* out0,
    float* out1,
    int total_count
) {
    (void)dev0;
    (void)dev1;
    if (!in0 || !in1 || !out0 || !out1 || total_count <= 0 || (total_count & 1) != 0) return -1;
    int half = total_count / 2;
    for (int i = 0; i < half; ++i) {
        out0[i] = in0[i] + in1[i];
        out1[i] = in0[half + i] + in1[half + i];
    }
    return 0;
}

int rad_tt_tp2_allgather_f32_dev(
    int dev0,
    int dev1,
    const float* shard0,
    const float* shard1,
    float* out0,
    float* out1,
    int shard_count
) {
    (void)dev0;
    (void)dev1;
    if (!shard0 || !shard1 || !out0 || !out1 || shard_count <= 0) return -1;
    size_t bytes = static_cast<size_t>(shard_count) * sizeof(float);
    std::memcpy(out0, shard0, bytes);
    std::memcpy(out0 + shard_count, shard1, bytes);
    std::memcpy(out1, shard0, bytes);
    std::memcpy(out1 + shard_count, shard1, bytes);
    return 0;
}

int rad_tt_tp2_broadcast_f32_dev(
    int dev0,
    int dev1,
    const float* src0,
    float* dst1,
    int count
) {
    (void)dev0;
    (void)dev1;
    if (!src0 || !dst1 || count <= 0) return -1;
    std::memcpy(dst1, src0, static_cast<size_t>(count) * sizeof(float));
    return 0;
}

int rad_tt_tp2_dstreamer_draft_sync_dev(
    int dev0,
    int dev1,
    float* logits_chip0,
    float* logits_chip1,
    int* out_tokens_chip0,
    int* out_tokens_chip1,
    int n_spec,
    int vocab_or_cand
) {
    if (!logits_chip0 || !logits_chip1 || !out_tokens_chip0 || !out_tokens_chip1) return -1;
    if (n_spec <= 0 || vocab_or_cand <= 0) return -1;
    int total = n_spec * vocab_or_cand;
    int rc = rad_tt_tp2_allreduce_f32_dev(dev0, dev1, logits_chip0, logits_chip1, total);
    if (rc != 0) return rc;
    for (int s = 0; s < n_spec; ++s) {
        const float* row = logits_chip0 + static_cast<size_t>(s) * vocab_or_cand;
        int best_idx = 0;
        float best_val = row[0];
        for (int v = 1; v < vocab_or_cand; ++v) {
            if (row[v] > best_val) {
                best_val = row[v];
                best_idx = v;
            }
        }
        out_tokens_chip0[s] = best_idx;
        out_tokens_chip1[s] = best_idx;
    }
    return 0;
}

int rad_tt_dit_adaln_mrope_dev(
    int dev_id,
    const float* x,
    const float* shift,
    const float* scale,
    const float* gate,
    const float* residual,
    const float* cos_tab,
    const float* sin_tab,
    float* out,
    int seq,
    int dim,
    int head_dim,
    int norm_kind,
    float eps
) {
    (void)dev_id;
    if (!x || !out || seq <= 0 || dim <= 0 || head_dim <= 0) return -1;
    int n_heads = dim / head_dim;
    int half = head_dim / 2;
    for (int s = 0; s < seq; ++s) {
        const float* xr = x + static_cast<size_t>(s) * dim;
        float* orow = out + static_cast<size_t>(s) * dim;
        float mean = 0.0f;
        if (norm_kind == 0) {
            for (int i = 0; i < dim; ++i) mean += xr[i];
            mean /= static_cast<float>(dim);
        }
        float var = 0.0f;
        for (int i = 0; i < dim; ++i) {
            float d = xr[i] - mean;
            var += d * d;
        }
        float inv = 1.0f / std::sqrt(var / static_cast<float>(dim) + eps);
        for (int i = 0; i < dim; ++i) {
            float v = (xr[i] - mean) * inv;
            float sc = scale ? (1.0f + scale[i]) : 1.0f;
            float sh = shift ? shift[i] : 0.0f;
            v = v * sc + sh;
            if (gate && residual) {
                v = residual[static_cast<size_t>(s) * dim + i] + gate[i] * v;
            }
            orow[i] = v;
        }
        if (cos_tab && sin_tab) {
            const float* cs = cos_tab + static_cast<size_t>(s) * half;
            const float* sn = sin_tab + static_cast<size_t>(s) * half;
            for (int h = 0; h < n_heads; ++h) {
                float* hr = orow + static_cast<size_t>(h) * head_dim;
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

static void tt_full_attn_range(
    const float* q,
    const float* k_a,
    const float* v_a,
    int seq_a,
    const float* k_b,
    const float* v_b,
    int seq_b,
    float* out,
    int seq_q,
    int n_head,
    int dh
) {
    float scale = 1.0f / std::sqrt(static_cast<float>(dh));
    std::vector<float> acc(static_cast<size_t>(dh));
    for (int qi = 0; qi < seq_q; ++qi) {
        for (int h = 0; h < n_head; ++h) {
            const float* qh = q + (static_cast<size_t>(qi) * n_head + h) * dh;
            std::fill(acc.begin(), acc.end(), 0.0f);
            float m = -1e30f;
            float l = 0.0f;
            for (int kj = 0; kj < seq_a; ++kj) {
                const float* kh = k_a + (static_cast<size_t>(kj) * n_head + h) * dh;
                const float* vh = v_a + (static_cast<size_t>(kj) * n_head + h) * dh;
                float dot = 0.0f;
                for (int d = 0; d < dh; ++d) dot += qh[d] * kh[d];
                dot *= scale;
                float nm = std::max(m, dot);
                float a = (m > -1e29f) ? std::exp(m - nm) : 0.0f;
                float b = std::exp(dot - nm);
                l = l * a + b;
                m = nm;
                for (int d = 0; d < dh; ++d) acc[d] = acc[d] * a + b * vh[d];
            }
            for (int kj = 0; kj < seq_b; ++kj) {
                const float* kh = k_b + (static_cast<size_t>(kj) * n_head + h) * dh;
                const float* vh = v_b + (static_cast<size_t>(kj) * n_head + h) * dh;
                float dot = 0.0f;
                for (int d = 0; d < dh; ++d) dot += qh[d] * kh[d];
                dot *= scale;
                float nm = std::max(m, dot);
                float a = (m > -1e29f) ? std::exp(m - nm) : 0.0f;
                float b = std::exp(dot - nm);
                l = l * a + b;
                m = nm;
                for (int d = 0; d < dh; ++d) acc[d] = acc[d] * a + b * vh[d];
            }
            float inv = (l > 0.0f) ? (1.0f / l) : 0.0f;
            float* oh = out + (static_cast<size_t>(qi) * n_head + h) * dh;
            for (int d = 0; d < dh; ++d) oh[d] = acc[d] * inv;
        }
    }
}

int rad_tt_mm_dit_attn_dev(
    int dev_id,
    const float* q_txt,
    const float* k_txt,
    const float* v_txt,
    const float* q_img,
    const float* k_img,
    const float* v_img,
    float* out_txt,
    float* out_img,
    int seq_txt,
    int seq_img,
    int n_head,
    int dh
) {
    (void)dev_id;
    if (!q_txt || !k_txt || !v_txt || !q_img || !k_img || !v_img || !out_txt || !out_img) return -1;
    if (seq_txt <= 0 || seq_img <= 0 || n_head <= 0 || dh <= 0) return -1;
    tt_full_attn_range(q_txt, k_txt, v_txt, seq_txt, k_img, v_img, seq_img, out_txt, seq_txt, n_head, dh);
    tt_full_attn_range(q_img, k_txt, v_txt, seq_txt, k_img, v_img, seq_img, out_img, seq_img, n_head, dh);
    return 0;
}

int rad_tt_tp2_ring_attn_dev(
    int dev0,
    int dev1,
    const float* q0,
    const float* k0,
    const float* v0,
    const float* q1,
    const float* k1,
    const float* v1,
    float* out0,
    float* out1,
    int seq0,
    int seq1,
    int n_head,
    int dh
) {
    (void)dev0;
    (void)dev1;
    if (!q0 || !k0 || !v0 || !q1 || !k1 || !v1 || !out0 || !out1) return -1;
    if (seq0 <= 0 || seq1 <= 0 || n_head <= 0 || dh <= 0) return -1;
    tt_full_attn_range(q0, k0, v0, seq0, k1, v1, seq1, out0, seq0, n_head, dh);
    tt_full_attn_range(q1, k0, v0, seq0, k1, v1, seq1, out1, seq1, n_head, dh);
    return 0;
}

int rad_tt_vae_groupnorm_silu_conv2d_dev(
    int dev_id,
    const float* x,
    const float* gn_w,
    const float* gn_b,
    const float* conv_w,
    const float* conv_b,
    float* out,
    int c_in,
    int h,
    int w,
    int groups,
    int c_out,
    int kh,
    int kw,
    int stride,
    int pad,
    float eps,
    int fuse_silu
) {
    (void)dev_id;
    if (!x || !conv_w || !out || c_in <= 0 || h <= 0 || w <= 0 || groups <= 0 || c_out <= 0 || kh <= 0 || kw <= 0 || stride <= 0) return -1;
    int hw = h * w;
    std::vector<float> act(static_cast<size_t>(c_in) * hw);
    int cpg = std::max(1, c_in / groups);
    for (int g = 0; g < groups; ++g) {
        int c0 = g * cpg;
        int c1 = std::min(c0 + cpg, c_in);
        int cnt = (c1 - c0) * hw;
        float mean = 0.0f;
        for (int c = c0; c < c1; ++c) {
            const float* xc = x + static_cast<size_t>(c) * hw;
            for (int p = 0; p < hw; ++p) mean += xc[p];
        }
        mean /= static_cast<float>(std::max(1, cnt));
        float var = 0.0f;
        for (int c = c0; c < c1; ++c) {
            const float* xc = x + static_cast<size_t>(c) * hw;
            for (int p = 0; p < hw; ++p) {
                float d = xc[p] - mean;
                var += d * d;
            }
        }
        float inv = 1.0f / std::sqrt(var / static_cast<float>(std::max(1, cnt)) + eps);
        for (int c = c0; c < c1; ++c) {
            const float* xc = x + static_cast<size_t>(c) * hw;
            float* ac = act.data() + static_cast<size_t>(c) * hw;
            float gw = gn_w ? gn_w[c] : 1.0f;
            float gb = gn_b ? gn_b[c] : 0.0f;
            for (int p = 0; p < hw; ++p) {
                float v = (xc[p] - mean) * inv * gw + gb;
                ac[p] = fuse_silu ? silu_f(v) : v;
            }
        }
    }
    int oh = (h + 2 * pad - kh) / stride + 1;
    int ow = (w + 2 * pad - kw) / stride + 1;
    for (int oc = 0; oc < c_out; ++oc) {
        float bv = conv_b ? conv_b[oc] : 0.0f;
        for (int oy = 0; oy < oh; ++oy) {
            for (int ox = 0; ox < ow; ++ox) {
                float acc = bv;
                for (int ic = 0; ic < c_in; ++ic) {
                    const float* ac = act.data() + static_cast<size_t>(ic) * hw;
                    const float* wc = conv_w + ((static_cast<size_t>(oc) * c_in + ic) * kh * kw);
                    for (int ky = 0; ky < kh; ++ky) {
                        int iy = oy * stride + ky - pad;
                        if (iy < 0 || iy >= h) continue;
                        for (int kx = 0; kx < kw; ++kx) {
                            int ix = ox * stride + kx - pad;
                            if (ix < 0 || ix >= w) continue;
                            acc += ac[iy * w + ix] * wc[ky * kw + kx];
                        }
                    }
                }
                out[(static_cast<size_t>(oc) * oh + oy) * ow + ox] = acc;
            }
        }
    }
    return 0;
}

int rad_tt_vae_upsample2d_dev(
    int dev_id,
    const float* x,
    float* out,
    int c,
    int h,
    int w,
    int bilinear
) {
    (void)dev_id;
    if (!x || !out || c <= 0 || h <= 0 || w <= 0) return -1;
    int oh = h * 2;
    int ow = w * 2;
    for (int ch = 0; ch < c; ++ch) {
        const float* src = x + static_cast<size_t>(ch) * h * w;
        float* dst = out + static_cast<size_t>(ch) * oh * ow;
        for (int oy = 0; oy < oh; ++oy) {
            for (int ox = 0; ox < ow; ++ox) {
                if (!bilinear) {
                    dst[oy * ow + ox] = src[(oy / 2) * w + (ox / 2)];
                } else {
                    float fy = (static_cast<float>(oy) + 0.5f) * 0.5f - 0.5f;
                    float fx = (static_cast<float>(ox) + 0.5f) * 0.5f - 0.5f;
                    int y0 = std::max(0, static_cast<int>(std::floor(fy)));
                    int x0 = std::max(0, static_cast<int>(std::floor(fx)));
                    int y1 = std::min(h - 1, y0 + 1);
                    int x1 = std::min(w - 1, x0 + 1);
                    float wy = std::clamp(fy - static_cast<float>(y0), 0.0f, 1.0f);
                    float wx = std::clamp(fx - static_cast<float>(x0), 0.0f, 1.0f);
                    float v00 = src[y0 * w + x0];
                    float v01 = src[y0 * w + x1];
                    float v10 = src[y1 * w + x0];
                    float v11 = src[y1 * w + x1];
                    dst[oy * ow + ox] = (1.0f - wy) * ((1.0f - wx) * v00 + wx * v01)
                                      + wy * ((1.0f - wx) * v10 + wx * v11);
                }
            }
        }
    }
    return 0;
}

int rad_tt_vae_conv3d_causal_dev(
    int dev_id,
    const float* x,
    const float* gn_w,
    const float* gn_b,
    const float* conv_w,
    const float* conv_b,
    float* out,
    int c_in,
    int t_len,
    int h,
    int w,
    int groups,
    int c_out,
    int kt,
    int kh,
    int kw,
    int pad_h,
    int pad_w,
    float eps,
    int fuse_silu
) {
    (void)dev_id;
    if (!x || !conv_w || !out || c_in <= 0 || t_len <= 0 || h <= 0 || w <= 0 || groups <= 0 || c_out <= 0) return -1;
    int thw = t_len * h * w;
    std::vector<float> act(static_cast<size_t>(c_in) * thw);
    int cpg = std::max(1, c_in / groups);
    for (int g = 0; g < groups; ++g) {
        int c0 = g * cpg;
        int c1 = std::min(c0 + cpg, c_in);
        int cnt = (c1 - c0) * thw;
        float mean = 0.0f;
        for (int c = c0; c < c1; ++c) {
            const float* xc = x + static_cast<size_t>(c) * thw;
            for (int p = 0; p < thw; ++p) mean += xc[p];
        }
        mean /= static_cast<float>(std::max(1, cnt));
        float var = 0.0f;
        for (int c = c0; c < c1; ++c) {
            const float* xc = x + static_cast<size_t>(c) * thw;
            for (int p = 0; p < thw; ++p) {
                float d = xc[p] - mean;
                var += d * d;
            }
        }
        float inv = 1.0f / std::sqrt(var / static_cast<float>(std::max(1, cnt)) + eps);
        for (int c = c0; c < c1; ++c) {
            const float* xc = x + static_cast<size_t>(c) * thw;
            float* ac = act.data() + static_cast<size_t>(c) * thw;
            float gw = gn_w ? gn_w[c] : 1.0f;
            float gb = gn_b ? gn_b[c] : 0.0f;
            for (int p = 0; p < thw; ++p) {
                float v = (xc[p] - mean) * inv * gw + gb;
                ac[p] = fuse_silu ? silu_f(v) : v;
            }
        }
    }
    int oh = h + 2 * pad_h - kh + 1;
    int ow = w + 2 * pad_w - kw + 1;
    int pad_t_left = kt - 1;
    for (int oc = 0; oc < c_out; ++oc) {
        float bv = conv_b ? conv_b[oc] : 0.0f;
        for (int ot = 0; ot < t_len; ++ot) {
            for (int oy = 0; oy < oh; ++oy) {
                for (int ox = 0; ox < ow; ++ox) {
                    float acc = bv;
                    for (int ic = 0; ic < c_in; ++ic) {
                        const float* ac = act.data() + static_cast<size_t>(ic) * thw;
                        const float* wc = conv_w + ((static_cast<size_t>(oc) * c_in + ic) * kt * kh * kw);
                        for (int dt = 0; dt < kt; ++dt) {
                            int it = ot + dt - pad_t_left;
                            if (it < 0 || it >= t_len) continue;
                            for (int dy = 0; dy < kh; ++dy) {
                                int iy = oy + dy - pad_h;
                                if (iy < 0 || iy >= h) continue;
                                for (int dx = 0; dx < kw; ++dx) {
                                    int ix = ox + dx - pad_w;
                                    if (ix < 0 || ix >= w) continue;
                                    acc += ac[(it * h + iy) * w + ix] * wc[(dt * kh + dy) * kw + dx];
                                }
                            }
                        }
                    }
                    out[((static_cast<size_t>(oc) * t_len + ot) * oh + oy) * ow + ox] = acc;
                }
            }
        }
    }
    return 0;
}

int rad_tt_vae_upsample3d_dev(
    int dev_id,
    const float* x,
    float* out,
    int c,
    int t_len,
    int h,
    int w,
    int scale_t,
    int scale_hw
) {
    (void)dev_id;
    if (!x || !out || c <= 0 || t_len <= 0 || h <= 0 || w <= 0 || scale_t <= 0 || scale_hw <= 0) return -1;
    int ot_len = t_len * scale_t;
    int oh = h * scale_hw;
    int ow = w * scale_hw;
    for (int ch = 0; ch < c; ++ch) {
        const float* src = x + static_cast<size_t>(ch) * t_len * h * w;
        float* dst = out + static_cast<size_t>(ch) * ot_len * oh * ow;
        for (int ot = 0; ot < ot_len; ++ot) {
            int it = ot / scale_t;
            for (int oy = 0; oy < oh; ++oy) {
                int iy = oy / scale_hw;
                for (int ox = 0; ox < ow; ++ox) {
                    int ix = ox / scale_hw;
                    dst[(ot * oh + oy) * ow + ox] = src[(it * h + iy) * w + ix];
                }
            }
        }
    }
    return 0;
}

static void apply_3d_rope_vec(float* vec, int dh, float pos_t, float pos_h, float pos_w, float theta_t, float theta_h, float theta_w) {
    int pairs = dh / 2;
    int pt = pairs / 3;
    int ph = pairs / 3;
    int pw = pairs - pt - ph;
    auto rot = [&](int pair_start, int count, float pos, float theta) {
        for (int i = 0; i < count; ++i) {
            float freq = 1.0f / std::pow(theta, (2.0f * static_cast<float>(i)) / static_cast<float>(std::max(2, count * 2)));
            float ang = pos * freq;
            float cs = std::cos(ang);
            float sn = std::sin(ang);
            int idx0 = (pair_start + i) * 2;
            float a = vec[idx0];
            float b = vec[idx0 + 1];
            vec[idx0] = a * cs - b * sn;
            vec[idx0 + 1] = b * cs + a * sn;
        }
    };
    rot(0, pt, pos_t, theta_t);
    rot(pt, ph, pos_h, theta_h);
    rot(pt + ph, pw, pos_w, theta_w);
}

int rad_tt_video_dit_3d_rope_attn_dev(
    int dev_id,
    const float* q,
    const float* k,
    const float* v,
    float* out,
    int t_len,
    int h_len,
    int w_len,
    int n_head,
    int dh,
    float theta_t,
    float theta_h,
    float theta_w,
    int factorized
) {
    (void)dev_id;
    if (!q || !k || !v || !out || t_len <= 0 || h_len <= 0 || w_len <= 0 || n_head <= 0 || dh <= 0) return -1;
    int seq = t_len * h_len * w_len;
    std::vector<float> q_rot(q, q + static_cast<size_t>(seq) * n_head * dh);
    std::vector<float> k_rot(k, k + static_cast<size_t>(seq) * n_head * dh);
    for (int tt = 0; tt < t_len; ++tt) {
        for (int yy = 0; yy < h_len; ++yy) {
            for (int xx = 0; xx < w_len; ++xx) {
                int tok = (tt * h_len + yy) * w_len + xx;
                for (int h = 0; h < n_head; ++h) {
                    apply_3d_rope_vec(q_rot.data() + (static_cast<size_t>(tok) * n_head + h) * dh, dh, static_cast<float>(tt), static_cast<float>(yy), static_cast<float>(xx), theta_t, theta_h, theta_w);
                    apply_3d_rope_vec(k_rot.data() + (static_cast<size_t>(tok) * n_head + h) * dh, dh, static_cast<float>(tt), static_cast<float>(yy), static_cast<float>(xx), theta_t, theta_h, theta_w);
                }
            }
        }
    }
    if (!factorized) {
        tt_full_attn_range(q_rot.data(), k_rot.data(), v, seq, nullptr, nullptr, 0, out, seq, n_head, dh);
        return 0;
    }
    int hw = h_len * w_len;
    float scale = 1.0f / std::sqrt(static_cast<float>(dh));
    std::vector<float> acc(static_cast<size_t>(dh));
    for (int tt = 0; tt < t_len; ++tt) {
        int base_tok = tt * hw;
        tt_full_attn_range(
            q_rot.data() + static_cast<size_t>(base_tok) * n_head * dh,
            k_rot.data() + static_cast<size_t>(base_tok) * n_head * dh,
            v + static_cast<size_t>(base_tok) * n_head * dh,
            hw,
            nullptr,
            nullptr,
            0,
            out + static_cast<size_t>(base_tok) * n_head * dh,
            hw,
            n_head,
            dh
        );
    }
    std::vector<float> spatial_out(out, out + static_cast<size_t>(seq) * n_head * dh);
    for (int sp = 0; sp < hw; ++sp) {
        for (int h = 0; h < n_head; ++h) {
            for (int qt = 0; qt < t_len; ++qt) {
                const float* qh = q_rot.data() + (static_cast<size_t>(qt * hw + sp) * n_head + h) * dh;
                std::fill(acc.begin(), acc.end(), 0.0f);
                float m = -1e30f;
                float l = 0.0f;
                for (int kt = 0; kt < t_len; ++kt) {
                    const float* kh = k_rot.data() + (static_cast<size_t>(kt * hw + sp) * n_head + h) * dh;
                    const float* vh = spatial_out.data() + (static_cast<size_t>(kt * hw + sp) * n_head + h) * dh;
                    float dot = 0.0f;
                    for (int d = 0; d < dh; ++d) dot += qh[d] * kh[d];
                    dot *= scale;
                    float nm = std::max(m, dot);
                    float a = (m > -1e29f) ? std::exp(m - nm) : 0.0f;
                    float b = std::exp(dot - nm);
                    l = l * a + b;
                    m = nm;
                    for (int d = 0; d < dh; ++d) acc[d] = acc[d] * a + b * vh[d];
                }
                float inv = (l > 0.0f) ? (1.0f / l) : 0.0f;
                float* oh = out + (static_cast<size_t>(qt * hw + sp) * n_head + h) * dh;
                for (int d = 0; d < dh; ++d) oh[d] = acc[d] * inv;
            }
        }
    }
    return 0;
}

int rad_tt_tp2_video_ring_attn_dev(
    int dev0,
    int dev1,
    const float* q0,
    const float* k0,
    const float* v0,
    const float* q1,
    const float* k1,
    const float* v1,
    float* out0,
    float* out1,
    int t0,
    int t1,
    int hw,
    int n_head,
    int dh
) {
    return rad_tt_tp2_ring_attn_dev(dev0, dev1, q0, k0, v0, q1, k1, v1, out0, out1, t0 * hw, t1 * hw, n_head, dh);
}

int rad_tt_audio_snake_dev(
    int dev_id,
    const float* x,
    const float* alpha,
    const float* beta,
    float* out,
    int channels,
    int length,
    int use_beta
) {
    (void)dev_id;
    if (!x || !alpha || !out || channels <= 0 || length <= 0) return -1;
    for (int c = 0; c < channels; ++c) {
        float a = alpha[c];
        float b = (use_beta && beta) ? beta[c] : a;
        float inv_b = (std::fabs(b) > 1e-9f) ? (1.0f / b) : 0.0f;
        const float* xc = x + static_cast<size_t>(c) * length;
        float* oc = out + static_cast<size_t>(c) * length;
        for (int t = 0; t < length; ++t) {
            float s = std::sin(a * xc[t]);
            oc[t] = xc[t] + inv_b * s * s;
        }
    }
    return 0;
}

int rad_tt_audio_conv1d_causal_dev(
    int dev_id,
    const float* x,
    const float* weight,
    const float* bias,
    float* state,
    float* out,
    int c_in,
    int c_out,
    int length,
    int kernel_size,
    int dilation,
    int use_state
) {
    (void)dev_id;
    if (!x || !weight || !out || c_in <= 0 || c_out <= 0 || length <= 0 || kernel_size <= 0 || dilation <= 0) return -1;
    int hist = (kernel_size - 1) * dilation;
    std::vector<float> buf(static_cast<size_t>(c_in) * (hist + length), 0.0f);
    for (int ic = 0; ic < c_in; ++ic) {
        float* dst = buf.data() + static_cast<size_t>(ic) * (hist + length);
        if (use_state && state && hist > 0) {
            std::memcpy(dst, state + static_cast<size_t>(ic) * hist, static_cast<size_t>(hist) * sizeof(float));
        }
        std::memcpy(dst + hist, x + static_cast<size_t>(ic) * length, static_cast<size_t>(length) * sizeof(float));
        if (use_state && state && hist > 0) {
            std::memcpy(state + static_cast<size_t>(ic) * hist, dst + length, static_cast<size_t>(hist) * sizeof(float));
        }
    }
    for (int oc = 0; oc < c_out; ++oc) {
        float bv = bias ? bias[oc] : 0.0f;
        float* orow = out + static_cast<size_t>(oc) * length;
        for (int t = 0; t < length; ++t) {
            float acc = bv;
            for (int ic = 0; ic < c_in; ++ic) {
                const float* src = buf.data() + static_cast<size_t>(ic) * (hist + length);
                const float* wc = weight + (static_cast<size_t>(oc) * c_in + ic) * kernel_size;
                for (int k = 0; k < kernel_size; ++k) {
                    acc += src[t + k * dilation] * wc[k];
                }
            }
            orow[t] = acc;
        }
    }
    return 0;
}

int rad_tt_audio_conv_transpose1d_dev(
    int dev_id,
    const float* x,
    const float* weight,
    const float* bias,
    float* out,
    int c_in,
    int c_out,
    int length,
    int kernel_size,
    int stride
) {
    (void)dev_id;
    if (!x || !weight || !out || c_in <= 0 || c_out <= 0 || length <= 0 || kernel_size <= 0 || stride <= 0) return -1;
    int out_len = (length - 1) * stride + kernel_size;
    for (int oc = 0; oc < c_out; ++oc) {
        float bv = bias ? bias[oc] : 0.0f;
        float* orow = out + static_cast<size_t>(oc) * out_len;
        std::fill(orow, orow + out_len, bv);
        for (int ic = 0; ic < c_in; ++ic) {
            const float* src = x + static_cast<size_t>(ic) * length;
            const float* wc = weight + (static_cast<size_t>(ic) * c_out + oc) * kernel_size;
            for (int t = 0; t < length; ++t) {
                float xv = src[t];
                int base = t * stride;
                for (int k = 0; k < kernel_size; ++k) {
                    orow[base + k] += xv * wc[k];
                }
            }
        }
    }
    return 0;
}

int rad_tt_3d_sparse_dit_attn_dev(
    int dev_id,
    const float* q,
    const float* k,
    const float* v,
    const int* coords_xyz,
    const int* neighbor_mask,
    float* out,
    int n_active,
    int n_head,
    int dh,
    float rope_theta,
    int use_mask
) {
    (void)dev_id;
    if (!q || !k || !v || !coords_xyz || !out || n_active <= 0 || n_head <= 0 || dh <= 0) return -1;
    std::vector<float> q_rot(q, q + static_cast<size_t>(n_active) * n_head * dh);
    std::vector<float> k_rot(k, k + static_cast<size_t>(n_active) * n_head * dh);
    for (int i = 0; i < n_active; ++i) {
        float cx = static_cast<float>(coords_xyz[i * 3]);
        float cy = static_cast<float>(coords_xyz[i * 3 + 1]);
        float cz = static_cast<float>(coords_xyz[i * 3 + 2]);
        for (int h = 0; h < n_head; ++h) {
            apply_3d_rope_vec(q_rot.data() + (static_cast<size_t>(i) * n_head + h) * dh, dh, cx, cy, cz, rope_theta, rope_theta, rope_theta);
            apply_3d_rope_vec(k_rot.data() + (static_cast<size_t>(i) * n_head + h) * dh, dh, cx, cy, cz, rope_theta, rope_theta, rope_theta);
        }
    }
    float scale = 1.0f / std::sqrt(static_cast<float>(dh));
    std::vector<float> acc(static_cast<size_t>(dh));
    for (int qi = 0; qi < n_active; ++qi) {
        for (int h = 0; h < n_head; ++h) {
            const float* qh = q_rot.data() + (static_cast<size_t>(qi) * n_head + h) * dh;
            std::fill(acc.begin(), acc.end(), 0.0f);
            float m = -1e30f;
            float l = 0.0f;
            for (int kj = 0; kj < n_active; ++kj) {
                if (use_mask && neighbor_mask && neighbor_mask[qi * n_active + kj] == 0) continue;
                const float* kh = k_rot.data() + (static_cast<size_t>(kj) * n_head + h) * dh;
                const float* vh = v + (static_cast<size_t>(kj) * n_head + h) * dh;
                float dot = 0.0f;
                for (int d = 0; d < dh; ++d) dot += qh[d] * kh[d];
                dot *= scale;
                float nm = std::max(m, dot);
                float a = (m > -1e29f) ? std::exp(m - nm) : 0.0f;
                float b = std::exp(dot - nm);
                l = l * a + b;
                m = nm;
                for (int d = 0; d < dh; ++d) acc[d] = acc[d] * a + b * vh[d];
            }
            float inv = (l > 0.0f) ? (1.0f / l) : 0.0f;
            float* oh = out + (static_cast<size_t>(qi) * n_head + h) * dh;
            for (int d = 0; d < dh; ++d) oh[d] = acc[d] * inv;
        }
    }
    return 0;
}

int rad_tt_3d_sdf_flexicubes_eval_dev(
    int dev_id,
    const float* sdf_grid,
    const float* query_pts,
    float* out_sdf,
    float* out_grad,
    int gx,
    int gy,
    int gz,
    int n_pts
) {
    (void)dev_id;
    if (!sdf_grid || !query_pts || !out_sdf || gx < 2 || gy < 2 || gz < 2 || n_pts <= 0) return -1;
    auto at = [&](int x, int y, int z) -> float {
        return sdf_grid[(static_cast<size_t>(z) * gy + y) * gx + x];
    };
    for (int i = 0; i < n_pts; ++i) {
        float px = std::clamp(query_pts[i * 3], 0.0f, static_cast<float>(gx - 1));
        float py = std::clamp(query_pts[i * 3 + 1], 0.0f, static_cast<float>(gy - 1));
        float pz = std::clamp(query_pts[i * 3 + 2], 0.0f, static_cast<float>(gz - 1));
        int x0 = std::min(static_cast<int>(std::floor(px)), gx - 2);
        int y0 = std::min(static_cast<int>(std::floor(py)), gy - 2);
        int z0 = std::min(static_cast<int>(std::floor(pz)), gz - 2);
        float tx = px - static_cast<float>(x0);
        float ty = py - static_cast<float>(y0);
        float tz = pz - static_cast<float>(z0);
        float c000 = at(x0, y0, z0), c100 = at(x0 + 1, y0, z0);
        float c010 = at(x0, y0 + 1, z0), c110 = at(x0 + 1, y0 + 1, z0);
        float c001 = at(x0, y0, z0 + 1), c101 = at(x0 + 1, y0, z0 + 1);
        float c011 = at(x0, y0 + 1, z0 + 1), c111 = at(x0 + 1, y0 + 1, z0 + 1);
        float c00 = c000 * (1.0f - tx) + c100 * tx;
        float c10 = c010 * (1.0f - tx) + c110 * tx;
        float c01 = c001 * (1.0f - tx) + c101 * tx;
        float c11 = c011 * (1.0f - tx) + c111 * tx;
        float c0 = c00 * (1.0f - ty) + c10 * ty;
        float c1 = c01 * (1.0f - ty) + c11 * ty;
        out_sdf[i] = c0 * (1.0f - tz) + c1 * tz;
        if (out_grad) {
            float dx0 = (c100 - c000) * (1.0f - ty) + (c110 - c010) * ty;
            float dx1 = (c101 - c001) * (1.0f - ty) + (c111 - c011) * ty;
            float dy0 = (c010 - c000) * (1.0f - tx) + (c110 - c100) * tx;
            float dy1 = (c011 - c001) * (1.0f - tx) + (c111 - c101) * tx;
            out_grad[i * 3] = dx0 * (1.0f - tz) + dx1 * tz;
            out_grad[i * 3 + 1] = dy0 * (1.0f - tz) + dy1 * tz;
            out_grad[i * 3 + 2] = c1 - c0;
        }
    }
    return 0;
}

int rad_tt_decision_bidir_pool_logits_dev(
    int dev_id,
    const float* q,
    const float* k,
    const float* v,
    const int* attn_mask,
    const float* pool_query,
    const float* cls_w,
    const float* cls_b,
    float* out_pooled,
    float* out_logits,
    int seq,
    int n_head,
    int dh,
    int pool_mode,
    int n_classes
) {
    (void)dev_id;
    if (!q || !k || !v || !cls_w || !out_pooled || !out_logits || seq <= 0 || n_head <= 0 || dh <= 0 || n_classes <= 0) return -1;
    int dim = n_head * dh;
    float scale = 1.0f / std::sqrt(static_cast<float>(dh));
    std::vector<float> ctx(static_cast<size_t>(seq) * dim, 0.0f);
    std::vector<float> acc(static_cast<size_t>(dh));
    for (int qi = 0; qi < seq; ++qi) {
        if (attn_mask && attn_mask[qi] == 0) continue;
        for (int h = 0; h < n_head; ++h) {
            const float* qh = q + (static_cast<size_t>(qi) * n_head + h) * dh;
            std::fill(acc.begin(), acc.end(), 0.0f);
            float m = -1e30f;
            float l = 0.0f;
            for (int kj = 0; kj < seq; ++kj) {
                if (attn_mask && attn_mask[kj] == 0) continue;
                const float* kh = k + (static_cast<size_t>(kj) * n_head + h) * dh;
                const float* vh = v + (static_cast<size_t>(kj) * n_head + h) * dh;
                float dot = 0.0f;
                for (int d = 0; d < dh; ++d) dot += qh[d] * kh[d];
                dot *= scale;
                float nm = std::max(m, dot);
                float a = (m > -1e29f) ? std::exp(m - nm) : 0.0f;
                float b = std::exp(dot - nm);
                l = l * a + b;
                m = nm;
                for (int d = 0; d < dh; ++d) acc[d] = acc[d] * a + b * vh[d];
            }
            float inv = (l > 0.0f) ? (1.0f / l) : 0.0f;
            float* oh = ctx.data() + (static_cast<size_t>(qi) * n_head + h) * dh;
            for (int d = 0; d < dh; ++d) oh[d] = acc[d] * inv;
        }
    }
    std::fill(out_pooled, out_pooled + dim, 0.0f);
    if (pool_mode == 1) {
        std::memcpy(out_pooled, ctx.data(), static_cast<size_t>(dim) * sizeof(float));
    } else if (pool_mode == 2 && pool_query) {
        std::vector<float> wts(static_cast<size_t>(seq), 0.0f);
        float mx = -1e30f;
        float pscale = 1.0f / std::sqrt(static_cast<float>(dim));
        for (int t = 0; t < seq; ++t) {
            if (attn_mask && attn_mask[t] == 0) continue;
            float dot = 0.0f;
            const float* ct = ctx.data() + static_cast<size_t>(t) * dim;
            for (int d = 0; d < dim; ++d) dot += ct[d] * pool_query[d];
            wts[t] = dot * pscale;
            if (wts[t] > mx) mx = wts[t];
        }
        float sum = 0.0f;
        for (int t = 0; t < seq; ++t) {
            if (attn_mask && attn_mask[t] == 0) {
                wts[t] = 0.0f;
            } else {
                wts[t] = std::exp(wts[t] - mx);
                sum += wts[t];
            }
        }
        float inv = (sum > 0.0f) ? (1.0f / sum) : 0.0f;
        for (int t = 0; t < seq; ++t) {
            float wt = wts[t] * inv;
            const float* ct = ctx.data() + static_cast<size_t>(t) * dim;
            for (int d = 0; d < dim; ++d) out_pooled[d] += wt * ct[d];
        }
    } else {
        int valid = 0;
        for (int t = 0; t < seq; ++t) {
            if (attn_mask && attn_mask[t] == 0) continue;
            ++valid;
            const float* ct = ctx.data() + static_cast<size_t>(t) * dim;
            for (int d = 0; d < dim; ++d) out_pooled[d] += ct[d];
        }
        float inv = (valid > 0) ? (1.0f / static_cast<float>(valid)) : 0.0f;
        for (int d = 0; d < dim; ++d) out_pooled[d] *= inv;
    }
    for (int c = 0; c < n_classes; ++c) {
        float acc_c = cls_b ? cls_b[c] : 0.0f;
        const float* wr = cls_w + static_cast<size_t>(c) * dim;
        for (int d = 0; d < dim; ++d) acc_c += out_pooled[d] * wr[d];
        out_logits[c] = acc_c;
    }
    return 0;
}

}
