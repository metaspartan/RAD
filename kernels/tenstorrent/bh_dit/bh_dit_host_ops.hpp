#pragma once

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <map>
#include <memory>
#include <mutex>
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
extern void rad_tt_shared_sub_dram_bytes(uint64_t bytes);
extern std::mutex& rad_tt_shared_exec_mutex();
extern int rad_tt_shared_native_llm_active();
extern "C" uint64_t rad_tt_dram_bytes_allocated();
extern "C" int rad_tt_device_count();
#endif

namespace bh_dit {

static constexpr uint64_t BH_GDDR6_TOTAL_BYTES = 32ULL << 30;
static constexpr uint32_t BH_PAGE_BYTES = 2048u;

static inline uint16_t f32_to_f16(float x) {
    uint32_t bits;
    std::memcpy(&bits, &x, 4);
    uint16_t sign = static_cast<uint16_t>((bits >> 16) & 0x8000u);
    int exp = static_cast<int>((bits >> 23) & 0xFFu) - 127;
    uint32_t frac = bits & 0x007FFFFFu;
    if (exp > 15) return static_cast<uint16_t>(sign | 0x7C00u);
    if (exp < -24) return sign;
    if (exp < -14) {
        uint32_t shift = static_cast<uint32_t>(-14 - exp);
        return static_cast<uint16_t>(sign | static_cast<uint16_t>((frac | 0x00800000u) >> (shift + 13)));
    }
    return static_cast<uint16_t>(sign | static_cast<uint16_t>(((exp + 15) << 10) + ((frac + 0x1000u) >> 13)));
}

static inline float f16_to_f32(uint16_t h) {
    uint32_t sign = (static_cast<uint32_t>(h >> 15)) << 31;
    uint32_t exp = (h >> 10) & 0x1Fu;
    uint32_t frac = h & 0x3FFu;
    uint32_t bits;
    if (exp == 0u) {
        if (frac == 0u) {
            bits = sign;
        } else {
            int e = -14;
            while ((frac & 0x400u) == 0u) {
                frac <<= 1;
                --e;
            }
            frac &= 0x3FFu;
            bits = sign | (static_cast<uint32_t>(e + 127) << 23) | (frac << 13);
        }
    } else if (exp == 31u) {
        bits = sign | 0x7F800000u | (frac << 13);
    } else {
        bits = sign | ((exp + 112u) << 23) | (frac << 13);
    }
    float f;
    std::memcpy(&f, &bits, 4);
    return f;
}

static inline float bf16_to_f32(uint16_t b) {
    uint32_t bits = static_cast<uint32_t>(b) << 16;
    float f;
    std::memcpy(&f, &bits, 4);
    return f;
}

static inline uint32_t f32_bits(float v) {
    uint32_t u;
    std::memcpy(&u, &v, 4);
    return u;
}

static inline size_t q4_soa_row_bytes(int nblk) {
    return static_cast<size_t>(nblk) * 16u + ((static_cast<size_t>(nblk) * 2u + 15u) & ~15u);
}

static inline std::string kernel_path(const char* rel) {
    const char* root = std::getenv("RAD_TT_KERNEL_DIR");
    std::string dir = (root && root[0]) ? std::string(root) : std::string("kernels/tenstorrent");
    return dir + "/bh_dit/" + rel;
}

enum WeightFmt : uint32_t {
    WFMT_Q4_0 = 0u,
    WFMT_Q8_0 = 1u,
    WFMT_BF16 = 2u,
    WFMT_F32 = 3u,
    WFMT_F16 = 4u,
    WFMT_Q1_0 = 5u,
    WFMT_Q2_0 = 6u
};

#ifdef RAD_WITH_TT_METAL
struct WeightTileEntry {
    std::shared_ptr<tt::tt_metal::distributed::MeshBuffer> buf;
    uint32_t kt = 0;
    uint32_t nt = 0;
    bool is_bfp4 = false;
    uint64_t bytes = 0;
    int dev_id = 0;
};
#endif

struct Q8Alias {
    const void* src_ptr = nullptr;
    uint64_t src_ver = 0;
    int k = 0;
    int b = 0;
    bool valid = false;
};

struct TtDevBuf {
    void* host_ptr = nullptr;
    size_t size = 0;
    int alloc_dev_id = 0;
    bool host_dirty = false;
    bool dev_dirty = false;
    uint64_t version = 1;
    Q8Alias q8_alias{};
#ifdef RAD_WITH_TT_METAL
    int dev_buf_dev_id = -1;
    std::shared_ptr<tt::tt_metal::distributed::MeshBuffer> dev_buf;
    uint64_t dev_buf_bytes = 0;
    std::unordered_map<uint64_t, WeightTileEntry> weight_cache;
#endif
};

#ifdef RAD_WITH_TT_METAL
struct GemmPlan {
    tt::tt_metal::distributed::MeshWorkload workload;
    tt::tt_metal::distributed::MeshCoordinateRange dev_range{tt::tt_metal::distributed::MeshCoordinate(0, 0)};
    tt::tt_metal::KernelHandle k_as = 0;
    tt::tt_metal::KernelHandle k_ar = 0;
    tt::tt_metal::KernelHandle k_bs = 0;
    tt::tt_metal::KernelHandle k_br = 0;
    tt::tt_metal::KernelHandle k_cp = 0;
    bool has_ar = false;
    bool has_br = false;
    uint32_t gx = 1;
    uint32_t gy = 1;
    bool is_conv = false;
};

struct Simple3KernelPlan {
    tt::tt_metal::distributed::MeshWorkload workload;
    tt::tt_metal::distributed::MeshCoordinateRange dev_range{tt::tt_metal::distributed::MeshCoordinate(0, 0)};
    tt::tt_metal::KernelHandle k_rd = 0;
    tt::tt_metal::KernelHandle k_cp = 0;
    tt::tt_metal::KernelHandle k_wr = 0;
    uint32_t n_cores = 1;
};

struct Simple1KernelPlan {
    tt::tt_metal::distributed::MeshWorkload workload;
    tt::tt_metal::distributed::MeshCoordinateRange dev_range{tt::tt_metal::distributed::MeshCoordinate(0, 0)};
    tt::tt_metal::KernelHandle k_dm = 0;
    uint32_t n_cores = 1;
};
#endif

struct DevState {
    std::atomic<uint64_t> logical_alloc_bytes{0};
    std::atomic<uint64_t> dram_alloc_bytes{0};
#ifdef RAD_WITH_TT_METAL
    std::shared_ptr<tt::tt_metal::distributed::MeshBuffer> dummy_dram;
    std::unordered_map<uint64_t, std::unique_ptr<GemmPlan>> gemm_plans;
    std::unordered_map<uint32_t, std::unique_ptr<Simple3KernelPlan>> fa_plans;
    std::unique_ptr<Simple3KernelPlan> norm_plan;
    std::unordered_map<uint32_t, std::unique_ptr<Simple3KernelPlan>> qk_plans;
    std::unique_ptr<Simple3KernelPlan> elt_plan;
    std::unique_ptr<Simple1KernelPlan> vae_norm_plan;
    std::unique_ptr<Simple1KernelPlan> vae_spatial_plan_multi;
    std::unique_ptr<Simple1KernelPlan> vae_spatial_plan_single;
#endif
};

struct BridgeState {
    std::recursive_mutex mtx;
    std::map<uintptr_t, std::unique_ptr<TtDevBuf>> bufs;
    DevState devs[8];
    int last_err = 0;
#ifdef RAD_WITH_TT_METAL
    std::vector<uint32_t> io_scratch;
#endif
};

static inline BridgeState& state() {
    static BridgeState* st = new BridgeState();
    return *st;
}

static inline int& cur_dev_tls() {
    static thread_local int dev = 0;
    return dev;
}

static inline int cur_dev_clamped() {
    int d = cur_dev_tls();
    return (d >= 0 && d < 8) ? d : 0;
}

static inline void add_dev_dram_bytes(int dev_id, uint64_t bytes) {
    if (dev_id >= 0 && dev_id < 8) {
        state().devs[dev_id].dram_alloc_bytes.fetch_add(bytes, std::memory_order_relaxed);
    }
}

static inline void sub_dev_dram_bytes(int dev_id, uint64_t bytes) {
    if (dev_id >= 0 && dev_id < 8) {
        auto& a = state().devs[dev_id].dram_alloc_bytes;
        uint64_t cur = a.load(std::memory_order_relaxed);
        while (!a.compare_exchange_weak(cur, (cur >= bytes) ? (cur - bytes) : 0ULL, std::memory_order_relaxed)) {}
    }
}

static inline void sub_dev_logical_bytes(int dev_id, uint64_t bytes) {
    if (dev_id >= 0 && dev_id < 8) {
        auto& a = state().devs[dev_id].logical_alloc_bytes;
        uint64_t cur = a.load(std::memory_order_relaxed);
        while (!a.compare_exchange_weak(cur, (cur >= bytes) ? (cur - bytes) : 0ULL, std::memory_order_relaxed)) {}
    }
}

static inline TtDevBuf* find_buf_locked(const void* ptr, size_t& out_off) {
    out_off = 0;
    if (!ptr) return nullptr;
    uintptr_t addr = reinterpret_cast<uintptr_t>(ptr);
    auto& st = state();
    auto it = st.bufs.upper_bound(addr);
    if (it == st.bufs.begin()) return nullptr;
    --it;
    uintptr_t base = it->first;
    TtDevBuf* b = it->second.get();
    if (addr >= base && addr < base + b->size) {
        out_off = static_cast<size_t>(addr - base);
        return b;
    }
    return nullptr;
}

static inline uint64_t hash_weight_key(int dev_id, size_t off, int n, int k, uint32_t fmt, bool is_bfp4) {
    uint64_t h = 14695981039346656037ULL;
    auto mix = [&](uint64_t v) { h ^= v; h *= 1099511628211ULL; };
    mix(static_cast<uint64_t>(dev_id));
    mix(static_cast<uint64_t>(off));
    mix(static_cast<uint64_t>(n));
    mix(static_cast<uint64_t>(k));
    mix(static_cast<uint64_t>(fmt));
    mix(is_bfp4 ? 1ULL : 0ULL);
    return h;
}

#ifdef RAD_WITH_TT_METAL
static inline bool bh_active() {
    const char* dis = std::getenv("RAD_TT_DISABLE_METAL");
    if (dis && dis[0] == '1') return false;
    if (rad_tt_shared_native_llm_active() > 0) {
        const char* ov = std::getenv("RAD_TT_BRIDGE_ALLOW_WITH_LLM");
        if (!(ov && ov[0] == '1')) return false;
    }
    return rad_tt_device_count() > 0;
}

static inline std::shared_ptr<tt::tt_metal::distributed::MeshDevice> get_dev() {
    if (!bh_active()) return nullptr;
    return rad_tt_shared_get_device(cur_dev_clamped());
}

static inline std::shared_ptr<tt::tt_metal::distributed::MeshDevice> get_dev_id(int dev_id) {
    if (!bh_active()) return nullptr;
    int d = (dev_id >= 0 && dev_id < 8) ? dev_id : cur_dev_clamped();
    return rad_tt_shared_get_device(d);
}

static inline std::shared_ptr<tt::tt_metal::distributed::MeshBuffer> ensure_dummy_dram(
    const std::shared_ptr<tt::tt_metal::distributed::MeshDevice>& dev) {
    int d = cur_dev_clamped();
    auto& ds = state().devs[d];
    if (!ds.dummy_dram) {
        using namespace tt::tt_metal;
        distributed::DeviceLocalBufferConfig cfg{.page_size = BH_PAGE_BYTES, .buffer_type = BufferType::DRAM};
        distributed::ReplicatedBufferConfig rcfg{.size = BH_PAGE_BYTES};
        ds.dummy_dram = distributed::MeshBuffer::create(rcfg, cfg, dev.get());
    }
    return ds.dummy_dram;
}

static inline void ensure_on_host_locked(TtDevBuf* b) {
    if (!b || !b->dev_dirty || !b->dev_buf) return;
    int d = (b->dev_buf_dev_id >= 0 && b->dev_buf_dev_id < 8) ? b->dev_buf_dev_id : cur_dev_clamped();
    auto dev = rad_tt_shared_get_device(d);
    if (!dev) return;
    rad_tt_shared_wake_and_touch(d);
    std::lock_guard<std::mutex> elk(rad_tt_shared_exec_mutex());
    auto& cq = dev->mesh_command_queue(0);
    std::vector<uint32_t> tmp(static_cast<size_t>(b->dev_buf_bytes >> 2));
    tt::tt_metal::distributed::EnqueueReadMeshBuffer(cq, tmp, b->dev_buf, true);
    std::memcpy(b->host_ptr, tmp.data(), b->size);
    b->dev_dirty = false;
}

static inline void ensure_on_device_locked(
    const std::shared_ptr<tt::tt_metal::distributed::MeshDevice>& dev,
    TtDevBuf* b,
    bool need_valid_data) {
    using namespace tt::tt_metal;
    if (!b) return;
    int target_dev = cur_dev_clamped();
    if (b->dev_buf && b->dev_buf_dev_id != target_dev) {
        if (b->dev_dirty) {
            ensure_on_host_locked(b);
        }
        if (b->dev_buf_bytes > 0u) {
            sub_dev_dram_bytes(b->dev_buf_dev_id, b->dev_buf_bytes);
            rad_tt_shared_sub_dram_bytes(b->dev_buf_bytes);
        }
        b->dev_buf.reset();
        b->dev_buf_bytes = 0;
        b->dev_buf_dev_id = -1;
        b->host_dirty = true;
    }
    if (!b->dev_buf) {
        uint64_t sz = ((static_cast<uint64_t>(b->size) + BH_PAGE_BYTES - 1u) / BH_PAGE_BYTES) * BH_PAGE_BYTES;
        if (sz < BH_PAGE_BYTES) sz = BH_PAGE_BYTES;
        distributed::DeviceLocalBufferConfig cfg{.page_size = BH_PAGE_BYTES, .buffer_type = BufferType::DRAM};
        distributed::ReplicatedBufferConfig rcfg{.size = sz};
        b->dev_buf = distributed::MeshBuffer::create(rcfg, cfg, dev.get());
        b->dev_buf_bytes = sz;
        b->dev_buf_dev_id = target_dev;
        add_dev_dram_bytes(target_dev, sz);
        rad_tt_shared_add_dram_bytes(sz);
    }
    if (need_valid_data && b->host_dirty) {
        auto& st = state();
        size_t n_words = static_cast<size_t>(b->dev_buf_bytes >> 2);
        if (st.io_scratch.size() < n_words) st.io_scratch.resize(n_words);
        std::memcpy(st.io_scratch.data(), b->host_ptr, b->size);
        if (b->dev_buf_bytes > b->size) {
            std::memset(reinterpret_cast<uint8_t*>(st.io_scratch.data()) + b->size, 0, static_cast<size_t>(b->dev_buf_bytes) - b->size);
        }
        auto& cq = dev->mesh_command_queue(0);
        std::vector<uint32_t> tmp(st.io_scratch.begin(), st.io_scratch.begin() + n_words);
        distributed::EnqueueWriteMeshBuffer(cq, b->dev_buf, tmp, true);
        b->host_dirty = false;
    }
}

static inline void sync_ptr_to_host(const void* ptr) {
    auto& st = state();
    std::lock_guard<std::recursive_mutex> lk(st.mtx);
    size_t off = 0;
    TtDevBuf* b = find_buf_locked(ptr, off);
    if (b && b->dev_dirty) ensure_on_host_locked(b);
}

static inline void mark_ptr_host_written(void* ptr) {
    auto& st = state();
    std::lock_guard<std::recursive_mutex> lk(st.mtx);
    size_t off = 0;
    TtDevBuf* b = find_buf_locked(ptr, off);
    if (b) {
        b->host_dirty = true;
        b->dev_dirty = false;
        b->version++;
        b->q8_alias.valid = false;
        if (!b->weight_cache.empty()) {
            for (auto& kv : b->weight_cache) {
                sub_dev_dram_bytes(kv.second.dev_id, kv.second.bytes);
                rad_tt_shared_sub_dram_bytes(kv.second.bytes);
            }
            b->weight_cache.clear();
        }
    }
}

static inline void pack_weight_tiles_host(
    const void* src,
    int n_out,
    int n_in,
    WeightFmt fmt,
    bool is_bfp4,
    uint32_t* dst_words) {
    int kt = (n_in + 31) / 32;
    int nt = (n_out + 31) / 32;
    size_t tile_words = is_bfp4 ? 144u : 272u;
    int nblk32 = n_in / 32;
    size_t q4_rbytes = q4_soa_row_bytes(nblk32);
    size_t q8_rbytes = static_cast<size_t>(nblk32) * 34u;
    int nblk128 = n_in / 128;
    int nblk64 = n_in / 64;

    unsigned n_thr = std::thread::hardware_concurrency();
    if (n_thr == 0u) n_thr = 4u;
    if (n_thr > 16u) n_thr = 16u;
    if (static_cast<int>(n_thr) > kt) n_thr = static_cast<unsigned>(kt > 0 ? kt : 1);

    auto read_elem = [&](int out_r, int in_c) -> float {
        if (fmt == WFMT_F32) {
            return static_cast<const float*>(src)[static_cast<size_t>(out_r) * n_in + in_c];
        } else if (fmt == WFMT_BF16) {
            return bf16_to_f32(static_cast<const uint16_t*>(src)[static_cast<size_t>(out_r) * n_in + in_c]);
        } else if (fmt == WFMT_F16) {
            return f16_to_f32(static_cast<const uint16_t*>(src)[static_cast<size_t>(out_r) * n_in + in_c]);
        } else if (fmt == WFMT_Q8_0) {
            int bi = in_c >> 5;
            int j = in_c & 31;
            const uint8_t* blk = static_cast<const uint8_t*>(src) + static_cast<size_t>(out_r) * q8_rbytes + static_cast<size_t>(bi) * 34u;
            float d = f16_to_f32(static_cast<uint16_t>(blk[0]) | (static_cast<uint16_t>(blk[1]) << 8));
            return d * static_cast<float>(reinterpret_cast<const int8_t*>(blk + 2)[j]);
        } else if (fmt == WFMT_Q4_0) {
            int bi = in_c >> 5;
            int j = in_c & 31;
            const uint8_t* row = static_cast<const uint8_t*>(src) + static_cast<size_t>(out_r) * q4_rbytes;
            const uint16_t* scales = reinterpret_cast<const uint16_t*>(row + static_cast<size_t>(nblk32) * 16u);
            const uint8_t* wq = row + static_cast<size_t>(bi) * 16u;
            int q = (j < 16) ? (static_cast<int>(wq[j] & 0x0Fu) - 8) : (static_cast<int>((wq[j - 16] >> 4) & 0x0Fu) - 8);
            return f16_to_f32(scales[bi]) * static_cast<float>(q);
        } else if (fmt == WFMT_Q1_0) {
            int bi = in_c >> 7;
            int j = in_c & 127;
            const uint8_t* blk = static_cast<const uint8_t*>(src) + (static_cast<size_t>(out_r) * nblk128 + bi) * 18u;
            float d = f16_to_f32(static_cast<uint16_t>(blk[0]) | (static_cast<uint16_t>(blk[1]) << 8));
            return ((blk[2 + (j >> 3)] >> (j & 7)) & 1u) ? d : -d;
        } else {
            int bi = in_c >> 6;
            int j = in_c & 63;
            const uint8_t* blk = static_cast<const uint8_t*>(src) + (static_cast<size_t>(out_r) * nblk64 + bi) * 18u;
            float d = f16_to_f32(static_cast<uint16_t>(blk[0]) | (static_cast<uint16_t>(blk[1]) << 8));
            int q = static_cast<int>((blk[2 + (j >> 2)] >> ((j & 3) * 2)) & 3u) - 1;
            return d * static_cast<float>(q);
        }
    };

    auto worker = [&](int tk0, int tk1) {
        std::vector<float> tile_f(1024u, 0.0f);
        for (int tk = tk0; tk < tk1; ++tk) {
            for (int tn = 0; tn < nt; ++tn) {
                std::fill(tile_f.begin(), tile_f.end(), 0.0f);
                for (int f = 0; f < 4; ++f) {
                    int fr = (f / 2) * 16;
                    int fc = (f % 2) * 16;
                    float* fdst = tile_f.data() + f * 256;
                    for (int c = 0; c < 16; ++c) {
                        int out_r = tn * 32 + fc + c;
                        if (out_r >= n_out) continue;
                        for (int r = 0; r < 16; ++r) {
                            int in_c = tk * 32 + fr + r;
                            if (in_c < n_in) fdst[r * 16 + c] = read_elem(out_r, in_c);
                        }
                    }
                }
                auto packed = is_bfp4
                    ? pack_as_bfp4_tiles(ttsl::Span<const float>(tile_f.data(), tile_f.size()), false, false)
                    : pack_as_bfp8_tiles(ttsl::Span<const float>(tile_f.data(), tile_f.size()), false, false);
                std::memcpy(dst_words + (static_cast<size_t>(tk) * nt + tn) * tile_words, packed.data(), tile_words * 4u);
            }
        }
    };

    if (n_thr <= 1u) {
        worker(0, kt);
    } else {
        std::vector<std::thread> ths;
        ths.reserve(n_thr);
        int per = (kt + static_cast<int>(n_thr) - 1) / static_cast<int>(n_thr);
        for (unsigned t = 0u; t < n_thr; ++t) {
            int tk0 = static_cast<int>(t) * per;
            int tk1 = std::min(kt, tk0 + per);
            if (tk0 < tk1) ths.emplace_back(worker, tk0, tk1);
        }
        for (auto& th : ths) th.join();
    }
}

static inline WeightTileEntry* get_or_pack_weight_locked(
    const std::shared_ptr<tt::tt_metal::distributed::MeshDevice>& dev,
    const void* w_ptr,
    int n_out,
    int n_in,
    WeightFmt fmt,
    bool prefer_bfp4,
    WeightTileEntry& temp_out) {
    using namespace tt::tt_metal;
    const char* env_bfp8 = std::getenv("RAD_TT_BFP8");
    bool is_bfp4 = prefer_bfp4 && !(env_bfp8 && env_bfp8[0] == '1');
    size_t w_off = 0;
    TtDevBuf* wb = find_buf_locked(w_ptr, w_off);
    if (wb && wb->dev_dirty) {
        ensure_on_host_locked(wb);
    }
    int dev_id = cur_dev_clamped();
    uint64_t key = hash_weight_key(dev_id, w_off, n_out, n_in, static_cast<uint32_t>(fmt), is_bfp4);
    if (wb) {
        auto it = wb->weight_cache.find(key);
        if (it != wb->weight_cache.end()) {
            return &it->second;
        }
    }
    int kt = (n_in + 31) / 32;
    int nt = (n_out + 31) / 32;
    uint32_t tile_bytes = is_bfp4 ? 576u : 1088u;
    uint64_t n_bytes = static_cast<uint64_t>(kt) * nt * tile_bytes;
    std::vector<uint32_t> words(static_cast<size_t>(n_bytes >> 2), 0u);
    pack_weight_tiles_host(w_ptr, n_out, n_in, fmt, is_bfp4, words.data());
    distributed::DeviceLocalBufferConfig cfg{.page_size = tile_bytes, .buffer_type = BufferType::DRAM};
    distributed::ReplicatedBufferConfig rcfg{.size = n_bytes};
    auto mb = distributed::MeshBuffer::create(rcfg, cfg, dev.get());
    {
        auto& cq = dev->mesh_command_queue(0);
        distributed::EnqueueWriteMeshBuffer(cq, mb, words, true);
    }
    WeightTileEntry ent{std::move(mb), static_cast<uint32_t>(kt), static_cast<uint32_t>(nt), is_bfp4, n_bytes, dev_id};
    if (wb) {
        add_dev_dram_bytes(dev_id, n_bytes);
        rad_tt_shared_add_dram_bytes(n_bytes);
        auto [it, _] = wb->weight_cache.emplace(key, std::move(ent));
        return &it->second;
    }
    temp_out = std::move(ent);
    return &temp_out;
}

static inline GemmPlan* get_gemm_plan_locked(
    const std::shared_ptr<tt::tt_metal::distributed::MeshDevice>& dev,
    const std::shared_ptr<tt::tt_metal::distributed::MeshBuffer>& sample_a,
    const std::shared_ptr<tt::tt_metal::distributed::MeshBuffer>& sample_b,
    const std::shared_ptr<tt::tt_metal::distributed::MeshBuffer>& sample_c,
    bool is_bfp4,
    bool fuse_silu,
    bool is_conv,
    uint32_t gx,
    uint32_t gy) {
    using namespace tt::tt_metal;
    auto& ds = state().devs[cur_dev_clamped()];
    uint64_t key = (static_cast<uint64_t>(gx) << 24)
        | (static_cast<uint64_t>(gy) << 16)
        | (is_conv ? 4ULL : 0ULL)
        | (fuse_silu ? 2ULL : 0ULL)
        | (is_bfp4 ? 1ULL : 0ULL);
    auto it = ds.gemm_plans.find(key);
    if (it != ds.gemm_plans.end()) return it->second.get();

    auto plan = std::make_unique<GemmPlan>();
    plan->dev_range = distributed::MeshCoordinateRange(dev->shape());
    plan->gx = gx;
    plan->gy = gy;
    plan->is_conv = is_conv;

    constexpr uint32_t mh = 2u;
    constexpr uint32_t sub_w = 2u;
    constexpr uint32_t block_k = 4u;
    uint32_t b_tile_bytes = is_bfp4 ? 576u : 1088u;
    tt::DataFormat b_df = is_bfp4 ? tt::DataFormat::Bfp4_b : tt::DataFormat::Bfp8_b;

    CoreRange all_rect({0u, 0u}, {gx - 1u, gy - 1u});
    CoreRangeSet all_crs(all_rect);
    CoreRangeSet a_send_crs(CoreRange({0u, 0u}, {0u, gy - 1u}));
    CoreRangeSet b_send_crs(CoreRange({0u, 0u}, {gx - 1u, 0u}));

    Program prog = CreateProgram(*dev);
    auto add_cb = [&](tt::CBIndex idx, uint32_t bytes, uint32_t pg, tt::DataFormat df) {
        CreateCircularBuffer(prog, all_crs, CircularBufferConfig(bytes, {{idx, df}}).set_page_size(idx, pg));
    };
    add_cb(tt::CBIndex::c_0, 2u * mh * block_k * 2048u, 2048u, tt::DataFormat::Float16_b);
    add_cb(tt::CBIndex::c_1, 2u * block_k * sub_w * b_tile_bytes, b_tile_bytes, b_df);
    add_cb(tt::CBIndex::c_2, 2048u, 2048u, tt::DataFormat::Float16_b);
    add_cb(tt::CBIndex::c_16, 2u * mh * sub_w * 2048u, 2048u, tt::DataFormat::Float16_b);
    add_cb(tt::CBIndex::c_17, 2048u, 2048u, tt::DataFormat::Float16_b);
    add_cb(tt::CBIndex::c_18, 2048u, 2048u, tt::DataFormat::Float16_b);

    uint32_t a_sender_sem = CreateSemaphore(prog, all_crs, 0u);
    uint32_t a_recv_sem = CreateSemaphore(prog, all_crs, 0u);
    uint32_t valid_sem = CreateSemaphore(prog, all_crs, 1u);
    uint32_t b_sender_sem = CreateSemaphore(prog, all_crs, 0u);
    uint32_t b_recv_sem = CreateSemaphore(prog, all_crs, 0u);

    std::string a_kpath = is_conv ? kernel_path("reader_vae_im2col.cpp") : kernel_path("reader_gemm_a_mcast.cpp");
    std::vector<uint32_t> act_s = {1u, mh, sub_w, block_k};
    TensorAccessorArgs(*sample_a).append_to(act_s);
    plan->k_as = CreateKernel(prog, a_kpath, a_send_crs,
        DataMovementConfig{.processor = DataMovementProcessor::RISCV_1, .noc = NOC::NOC_1, .compile_args = act_s});

    if (gx > 1u) {
        plan->has_ar = true;
        CoreRangeSet a_recv_crs(CoreRange({1u, 0u}, {gx - 1u, gy - 1u}));
        std::vector<uint32_t> act_r = {0u, mh, sub_w, block_k};
        TensorAccessorArgs(*sample_a).append_to(act_r);
        plan->k_ar = CreateKernel(prog, a_kpath, a_recv_crs,
            DataMovementConfig{.processor = DataMovementProcessor::RISCV_1, .noc = NOC::NOC_1, .compile_args = act_r});
    }

    auto dummy = ensure_dummy_dram(dev);
    std::vector<uint32_t> bct_s = {1u, mh, sub_w, block_k, b_tile_bytes};
    TensorAccessorArgs(*sample_b).append_to(bct_s);
    TensorAccessorArgs(*sample_c).append_to(bct_s);
    TensorAccessorArgs(*dummy).append_to(bct_s);
    plan->k_bs = CreateKernel(prog, kernel_path("reader_gemm_b_writer_c.cpp"), b_send_crs,
        DataMovementConfig{.processor = DataMovementProcessor::RISCV_0, .noc = NOC::NOC_0, .compile_args = bct_s});

    if (gy > 1u) {
        plan->has_br = true;
        CoreRangeSet b_recv_crs(CoreRange({0u, 1u}, {gx - 1u, gy - 1u}));
        std::vector<uint32_t> bct_r = {0u, mh, sub_w, block_k, b_tile_bytes};
        TensorAccessorArgs(*sample_b).append_to(bct_r);
        TensorAccessorArgs(*sample_c).append_to(bct_r);
        TensorAccessorArgs(*dummy).append_to(bct_r);
        plan->k_br = CreateKernel(prog, kernel_path("reader_gemm_b_writer_c.cpp"), b_recv_crs,
            DataMovementConfig{.processor = DataMovementProcessor::RISCV_0, .noc = NOC::NOC_0, .compile_args = bct_r});
    }

    plan->k_cp = CreateKernel(prog, kernel_path("compute_gemm_bh.cpp"), all_crs,
        ComputeConfig{
            .math_fidelity = is_bfp4 ? MathFidelity::LoFi : MathFidelity::HiFi2,
            .fp32_dest_acc_en = true,
            .compile_args = {mh, sub_w, block_k, fuse_silu ? 1u : 0u}
        });

    std::vector<uint32_t> init_a_ca(is_conv ? 12u : 5u, 0u);
    SetCommonRuntimeArgs(prog, plan->k_as, init_a_ca);
    if (plan->has_ar) SetCommonRuntimeArgs(prog, plan->k_ar, init_a_ca);
    std::vector<uint32_t> init_b_ca(11u, 0u);
    SetCommonRuntimeArgs(prog, plan->k_bs, init_b_ca);
    if (plan->has_br) SetCommonRuntimeArgs(prog, plan->k_br, init_b_ca);
    std::vector<uint32_t> init_cp_ca(3u, 0u);
    SetCommonRuntimeArgs(prog, plan->k_cp, init_cp_ca);

    for (uint32_t y = 0u; y < gy; ++y) {
        CoreCoord as_phys = dev->worker_core_from_logical_core({0u, y});
        uint32_t mx0 = 0u, my0 = 0u, mx1 = 0u, my1 = 0u;
        uint32_t a_ndests = (gx > 1u) ? (gx - 1u) : 0u;
        if (a_ndests > 0u) {
            CoreCoord p0 = dev->worker_core_from_logical_core({1u, y});
            CoreCoord p1 = dev->worker_core_from_logical_core({gx - 1u, y});
            mx0 = static_cast<uint32_t>(std::max(p0.x, p1.x));
            mx1 = static_cast<uint32_t>(std::min(p0.x, p1.x));
            my0 = static_cast<uint32_t>(std::max(p0.y, p1.y));
            my1 = static_cast<uint32_t>(std::min(p0.y, p1.y));
        }
        for (uint32_t x = 0u; x < gx; ++x) {
            CoreCoord lc{x, y};
            std::vector<uint32_t> a_rt = {
                x, y, gx, gy, mx0, my0, mx1, my1, a_ndests,
                static_cast<uint32_t>(as_phys.x), static_cast<uint32_t>(as_phys.y),
                a_sender_sem, a_recv_sem, valid_sem
            };
            if (x == 0u) SetRuntimeArgs(prog, plan->k_as, lc, a_rt);
            else SetRuntimeArgs(prog, plan->k_ar, lc, a_rt);

            CoreCoord bs_phys = dev->worker_core_from_logical_core({x, 0u});
            uint32_t bmx0 = 0u, bmy0 = 0u, bmx1 = 0u, bmy1 = 0u;
            uint32_t b_ndests = (gy > 1u) ? (gy - 1u) : 0u;
            if (b_ndests > 0u) {
                CoreCoord bp0 = dev->worker_core_from_logical_core({x, 1u});
                CoreCoord bp1 = dev->worker_core_from_logical_core({x, gy - 1u});
                bmx0 = static_cast<uint32_t>(std::min(bp0.x, bp1.x));
                bmy0 = static_cast<uint32_t>(std::min(bp0.y, bp1.y));
                bmx1 = static_cast<uint32_t>(std::max(bp0.x, bp1.x));
                bmy1 = static_cast<uint32_t>(std::max(bp0.y, bp1.y));
            }
            std::vector<uint32_t> b_rt = {
                x, y, gx, gy, bmx0, bmy0, bmx1, bmy1, b_ndests,
                static_cast<uint32_t>(bs_phys.x), static_cast<uint32_t>(bs_phys.y),
                b_sender_sem, b_recv_sem, valid_sem
            };
            if (y == 0u) SetRuntimeArgs(prog, plan->k_bs, lc, b_rt);
            else SetRuntimeArgs(prog, plan->k_br, lc, b_rt);

            SetRuntimeArgs(prog, plan->k_cp, lc, {x, y, gx, gy});
        }
    }

    plan->workload.add_program(plan->dev_range, std::move(prog));
    GemmPlan* ptr = plan.get();
    ds.gemm_plans[key] = std::move(plan);
    return ptr;
}

static inline Simple3KernelPlan* get_flash_attn_plan_locked(
    const std::shared_ptr<tt::tt_metal::distributed::MeshDevice>& dev,
    uint32_t dh_tiles) {
    using namespace tt::tt_metal;
    auto& ds = state().devs[cur_dev_clamped()];
    auto it = ds.fa_plans.find(dh_tiles);
    if (it != ds.fa_plans.end()) return it->second.get();

    auto plan = std::make_unique<Simple3KernelPlan>();
    plan->dev_range = distributed::MeshCoordinateRange(dev->shape());
    auto grid = dev->compute_with_storage_grid_size();
    CoreRange rect({0u, 0u}, {grid.x - 1u, grid.y - 1u});
    CoreRangeSet crs(rect);
    uint32_t n_cores = static_cast<uint32_t>(grid.x * grid.y);
    plan->n_cores = n_cores;

    Program prog = CreateProgram(*dev);
    auto add_cb = [&](tt::CBIndex idx, uint32_t tiles) {
        CreateCircularBuffer(prog, crs, CircularBufferConfig(tiles * 2048u, {{idx, tt::DataFormat::Float16_b}}).set_page_size(idx, 2048u));
    };
    add_cb(tt::CBIndex::c_0, dh_tiles);
    add_cb(tt::CBIndex::c_1, 2u * dh_tiles);
    add_cb(tt::CBIndex::c_2, 2u * dh_tiles);
    add_cb(tt::CBIndex::c_3, 1u);
    add_cb(tt::CBIndex::c_4, 2u);
    add_cb(tt::CBIndex::c_5, 3u);
    add_cb(tt::CBIndex::c_16, 2u * dh_tiles);
    add_cb(tt::CBIndex::c_17, 1u);
    add_cb(tt::CBIndex::c_22, dh_tiles);
    add_cb(tt::CBIndex::c_23, dh_tiles);
    add_cb(tt::CBIndex::c_24, 1u);
    add_cb(tt::CBIndex::c_25, 1u);
    add_cb(tt::CBIndex::c_26, 1u);
    add_cb(tt::CBIndex::c_27, dh_tiles);
    add_cb(tt::CBIndex::c_28, 1u);
    add_cb(tt::CBIndex::c_29, 1u);
    add_cb(tt::CBIndex::c_30, 1u);
    add_cb(tt::CBIndex::c_31, 1u);

    auto dummy = ensure_dummy_dram(dev);
    std::vector<uint32_t> rd_ct = {dh_tiles};
    TensorAccessorArgs(*dummy).append_to(rd_ct);
    TensorAccessorArgs(*dummy).append_to(rd_ct);
    TensorAccessorArgs(*dummy).append_to(rd_ct);
    plan->k_rd = CreateKernel(prog, kernel_path("reader_flash_attn.cpp"), crs,
        DataMovementConfig{.processor = DataMovementProcessor::RISCV_0, .noc = NOC::NOC_0, .compile_args = rd_ct});

    std::vector<uint32_t> wr_ct = {dh_tiles};
    TensorAccessorArgs(*dummy).append_to(wr_ct);
    plan->k_wr = CreateKernel(prog, kernel_path("writer_flash_attn.cpp"), crs,
        DataMovementConfig{.processor = DataMovementProcessor::RISCV_1, .noc = NOC::NOC_1, .compile_args = wr_ct});

    plan->k_cp = CreateKernel(prog, kernel_path("compute_flash_attn.cpp"), crs,
        ComputeConfig{.math_fidelity = MathFidelity::HiFi2, .fp32_dest_acc_en = true, .compile_args = {dh_tiles}});

    SetCommonRuntimeArgs(prog, plan->k_rd, std::vector<uint32_t>(16u, 0u));
    SetCommonRuntimeArgs(prog, plan->k_cp, std::vector<uint32_t>(7u, 0u));
    SetCommonRuntimeArgs(prog, plan->k_wr, std::vector<uint32_t>(6u, 0u));

    uint32_t cid = 0u;
    for (uint32_t y = 0u; y < grid.y; ++y) {
        for (uint32_t x = 0u; x < grid.x; ++x) {
            CoreCoord c{x, y};
            SetRuntimeArgs(prog, plan->k_rd, c, {cid, n_cores});
            SetRuntimeArgs(prog, plan->k_cp, c, {cid, n_cores});
            SetRuntimeArgs(prog, plan->k_wr, c, {cid, n_cores});
            ++cid;
        }
    }
    plan->workload.add_program(plan->dev_range, std::move(prog));
    Simple3KernelPlan* ptr = plan.get();
    ds.fa_plans[dh_tiles] = std::move(plan);
    return ptr;
}

static inline Simple3KernelPlan* get_norm_plan_locked(
    const std::shared_ptr<tt::tt_metal::distributed::MeshDevice>& dev) {
    using namespace tt::tt_metal;
    auto& ds = state().devs[cur_dev_clamped()];
    if (ds.norm_plan) return ds.norm_plan.get();

    auto plan = std::make_unique<Simple3KernelPlan>();
    plan->dev_range = distributed::MeshCoordinateRange(dev->shape());
    auto grid = dev->compute_with_storage_grid_size();
    CoreRange rect({0u, 0u}, {grid.x - 1u, grid.y - 1u});
    CoreRangeSet crs(rect);
    uint32_t n_cores = static_cast<uint32_t>(grid.x * grid.y);
    plan->n_cores = n_cores;

    Program prog = CreateProgram(*dev);
    auto add_cb = [&](tt::CBIndex idx, uint32_t tiles) {
        CreateCircularBuffer(prog, crs, CircularBufferConfig(tiles * 2048u, {{idx, tt::DataFormat::Float16_b}}).set_page_size(idx, 2048u));
    };
    add_cb(tt::CBIndex::c_0, 2u);
    add_cb(tt::CBIndex::c_1, 2u);
    add_cb(tt::CBIndex::c_2, 2u);
    add_cb(tt::CBIndex::c_3, 1u);
    add_cb(tt::CBIndex::c_4, 1u);
    add_cb(tt::CBIndex::c_5, 3u);
    add_cb(tt::CBIndex::c_16, 2u);
    add_cb(tt::CBIndex::c_17, 1u);
    add_cb(tt::CBIndex::c_24, 1u);
    add_cb(tt::CBIndex::c_25, 1u);
    add_cb(tt::CBIndex::c_26, 1u);
    add_cb(tt::CBIndex::c_27, 1u);
    add_cb(tt::CBIndex::c_28, 1u);

    auto dummy = ensure_dummy_dram(dev);
    std::vector<uint32_t> rd_ct;
    TensorAccessorArgs(*dummy).append_to(rd_ct);
    TensorAccessorArgs(*dummy).append_to(rd_ct);
    TensorAccessorArgs(*dummy).append_to(rd_ct);
    plan->k_rd = CreateKernel(prog, kernel_path("reader_norm_adaln.cpp"), crs,
        DataMovementConfig{.processor = DataMovementProcessor::RISCV_0, .noc = NOC::NOC_0, .compile_args = rd_ct});

    std::vector<uint32_t> wr_ct;
    TensorAccessorArgs(*dummy).append_to(wr_ct);
    plan->k_wr = CreateKernel(prog, kernel_path("writer_norm_adaln.cpp"), crs,
        DataMovementConfig{.processor = DataMovementProcessor::RISCV_1, .noc = NOC::NOC_1, .compile_args = wr_ct});

    plan->k_cp = CreateKernel(prog, kernel_path("compute_norm_adaln.cpp"), crs,
        ComputeConfig{.math_fidelity = MathFidelity::HiFi2, .fp32_dest_acc_en = true});

    SetCommonRuntimeArgs(prog, plan->k_rd, std::vector<uint32_t>(12u, 0u));
    SetCommonRuntimeArgs(prog, plan->k_cp, std::vector<uint32_t>(4u, 0u));
    SetCommonRuntimeArgs(prog, plan->k_wr, std::vector<uint32_t>(4u, 0u));

    uint32_t cid = 0u;
    for (uint32_t y = 0u; y < grid.y; ++y) {
        for (uint32_t x = 0u; x < grid.x; ++x) {
            CoreCoord c{x, y};
            SetRuntimeArgs(prog, plan->k_rd, c, {cid, n_cores});
            SetRuntimeArgs(prog, plan->k_cp, c, {cid, n_cores});
            SetRuntimeArgs(prog, plan->k_wr, c, {cid, n_cores});
            ++cid;
        }
    }
    plan->workload.add_program(plan->dev_range, std::move(prog));
    ds.norm_plan = std::move(plan);
    return ds.norm_plan.get();
}

static inline Simple3KernelPlan* get_qk_plan_locked(
    const std::shared_ptr<tt::tt_metal::distributed::MeshDevice>& dev,
    uint32_t dh_tiles) {
    using namespace tt::tt_metal;
    auto& ds = state().devs[cur_dev_clamped()];
    auto it = ds.qk_plans.find(dh_tiles);
    if (it != ds.qk_plans.end()) return it->second.get();

    auto plan = std::make_unique<Simple3KernelPlan>();
    plan->dev_range = distributed::MeshCoordinateRange(dev->shape());
    auto grid = dev->compute_with_storage_grid_size();
    CoreRange rect({0u, 0u}, {grid.x - 1u, grid.y - 1u});
    CoreRangeSet crs(rect);
    uint32_t n_cores = static_cast<uint32_t>(grid.x * grid.y);
    plan->n_cores = n_cores;

    Program prog = CreateProgram(*dev);
    auto add_cb = [&](tt::CBIndex idx, uint32_t tiles) {
        CreateCircularBuffer(prog, crs, CircularBufferConfig(tiles * 2048u, {{idx, tt::DataFormat::Float16_b}}).set_page_size(idx, 2048u));
    };
    add_cb(tt::CBIndex::c_0, 2u * dh_tiles);
    add_cb(tt::CBIndex::c_1, 2u * dh_tiles);
    add_cb(tt::CBIndex::c_2, 1u);
    add_cb(tt::CBIndex::c_3, 3u);
    add_cb(tt::CBIndex::c_16, 2u * dh_tiles);
    add_cb(tt::CBIndex::c_17, 1u);
    add_cb(tt::CBIndex::c_18, 2u);
    add_cb(tt::CBIndex::c_24, dh_tiles);
    add_cb(tt::CBIndex::c_25, 1u);
    add_cb(tt::CBIndex::c_26, 1u);
    add_cb(tt::CBIndex::c_27, dh_tiles);

    auto dummy = ensure_dummy_dram(dev);
    std::vector<uint32_t> rd_ct = {dh_tiles};
    TensorAccessorArgs(*dummy).append_to(rd_ct);
    TensorAccessorArgs(*dummy).append_to(rd_ct);
    TensorAccessorArgs(*dummy).append_to(rd_ct);
    TensorAccessorArgs(*dummy).append_to(rd_ct);
    plan->k_rd = CreateKernel(prog, kernel_path("reader_qk_norm_rope.cpp"), crs,
        DataMovementConfig{.processor = DataMovementProcessor::RISCV_0, .noc = NOC::NOC_0, .compile_args = rd_ct});

    std::vector<uint32_t> wr_ct = {dh_tiles};
    TensorAccessorArgs(*dummy).append_to(wr_ct);
    TensorAccessorArgs(*dummy).append_to(wr_ct);
    TensorAccessorArgs(*dummy).append_to(wr_ct);
    TensorAccessorArgs(*dummy).append_to(wr_ct);
    plan->k_wr = CreateKernel(prog, kernel_path("writer_qk_norm_rope.cpp"), crs,
        DataMovementConfig{.processor = DataMovementProcessor::RISCV_1, .noc = NOC::NOC_1, .compile_args = wr_ct});

    plan->k_cp = CreateKernel(prog, kernel_path("compute_qk_norm_rope.cpp"), crs,
        ComputeConfig{.math_fidelity = MathFidelity::HiFi2, .fp32_dest_acc_en = true, .compile_args = {dh_tiles}});

    SetCommonRuntimeArgs(prog, plan->k_rd, std::vector<uint32_t>(14u, 0u));
    SetCommonRuntimeArgs(prog, plan->k_cp, std::vector<uint32_t>(5u, 0u));
    SetCommonRuntimeArgs(prog, plan->k_wr, std::vector<uint32_t>(13u, 0u));

    uint32_t cid = 0u;
    for (uint32_t y = 0u; y < grid.y; ++y) {
        for (uint32_t x = 0u; x < grid.x; ++x) {
            CoreCoord c{x, y};
            SetRuntimeArgs(prog, plan->k_rd, c, {cid, n_cores});
            SetRuntimeArgs(prog, plan->k_cp, c, {cid, n_cores});
            SetRuntimeArgs(prog, plan->k_wr, c, {cid, n_cores});
            ++cid;
        }
    }
    plan->workload.add_program(plan->dev_range, std::move(prog));
    Simple3KernelPlan* ptr = plan.get();
    ds.qk_plans[dh_tiles] = std::move(plan);
    return ptr;
}

static inline Simple3KernelPlan* get_elt_plan_locked(
    const std::shared_ptr<tt::tt_metal::distributed::MeshDevice>& dev) {
    using namespace tt::tt_metal;
    auto& ds = state().devs[cur_dev_clamped()];
    if (ds.elt_plan) return ds.elt_plan.get();

    auto plan = std::make_unique<Simple3KernelPlan>();
    plan->dev_range = distributed::MeshCoordinateRange(dev->shape());
    auto grid = dev->compute_with_storage_grid_size();
    CoreRange rect({0u, 0u}, {grid.x - 1u, grid.y - 1u});
    CoreRangeSet crs(rect);
    uint32_t n_cores = static_cast<uint32_t>(grid.x * grid.y);
    plan->n_cores = n_cores;

    Program prog = CreateProgram(*dev);
    auto add_cb = [&](tt::CBIndex idx, uint32_t tiles) {
        CreateCircularBuffer(prog, crs, CircularBufferConfig(tiles * 2048u, {{idx, tt::DataFormat::Float16_b}}).set_page_size(idx, 2048u));
    };
    add_cb(tt::CBIndex::c_0, 2u);
    add_cb(tt::CBIndex::c_1, 2u);
    add_cb(tt::CBIndex::c_2, 2u);
    add_cb(tt::CBIndex::c_16, 2u);
    add_cb(tt::CBIndex::c_17, 1u);
    add_cb(tt::CBIndex::c_24, 1u);

    auto dummy = ensure_dummy_dram(dev);
    std::vector<uint32_t> rd_ct;
    TensorAccessorArgs(*dummy).append_to(rd_ct);
    TensorAccessorArgs(*dummy).append_to(rd_ct);
    plan->k_rd = CreateKernel(prog, kernel_path("reader_eltwise.cpp"), crs,
        DataMovementConfig{.processor = DataMovementProcessor::RISCV_0, .noc = NOC::NOC_0, .compile_args = rd_ct});

    std::vector<uint32_t> wr_ct;
    TensorAccessorArgs(*dummy).append_to(wr_ct);
    plan->k_wr = CreateKernel(prog, kernel_path("writer_eltwise.cpp"), crs,
        DataMovementConfig{.processor = DataMovementProcessor::RISCV_1, .noc = NOC::NOC_1, .compile_args = wr_ct});

    plan->k_cp = CreateKernel(prog, kernel_path("compute_eltwise.cpp"), crs,
        ComputeConfig{.math_fidelity = MathFidelity::HiFi2, .fp32_dest_acc_en = false});

    SetCommonRuntimeArgs(prog, plan->k_rd, std::vector<uint32_t>(7u, 0u));
    SetCommonRuntimeArgs(prog, plan->k_cp, std::vector<uint32_t>(3u, 0u));
    SetCommonRuntimeArgs(prog, plan->k_wr, std::vector<uint32_t>(5u, 0u));

    uint32_t cid = 0u;
    for (uint32_t y = 0u; y < grid.y; ++y) {
        for (uint32_t x = 0u; x < grid.x; ++x) {
            CoreCoord c{x, y};
            SetRuntimeArgs(prog, plan->k_rd, c, {cid, n_cores});
            SetRuntimeArgs(prog, plan->k_cp, c, {cid, n_cores});
            SetRuntimeArgs(prog, plan->k_wr, c, {cid, n_cores});
            ++cid;
        }
    }
    plan->workload.add_program(plan->dev_range, std::move(prog));
    ds.elt_plan = std::move(plan);
    return ds.elt_plan.get();
}

static inline Simple1KernelPlan* get_vae_norm_plan_locked(
    const std::shared_ptr<tt::tt_metal::distributed::MeshDevice>& dev) {
    using namespace tt::tt_metal;
    auto& ds = state().devs[cur_dev_clamped()];
    if (ds.vae_norm_plan) return ds.vae_norm_plan.get();

    auto plan = std::make_unique<Simple1KernelPlan>();
    plan->dev_range = distributed::MeshCoordinateRange(dev->shape());
    auto grid = dev->compute_with_storage_grid_size();
    CoreRange rect({0u, 0u}, {grid.x - 1u, grid.y - 1u});
    CoreRangeSet crs(rect);
    uint32_t n_cores = static_cast<uint32_t>(grid.x * grid.y);
    plan->n_cores = n_cores;

    Program prog = CreateProgram(*dev);
    CreateCircularBuffer(prog, crs, CircularBufferConfig(3u * 2048u, {{tt::CBIndex::c_0, tt::DataFormat::Float16_b}}).set_page_size(tt::CBIndex::c_0, 2048u));
    CreateCircularBuffer(prog, crs, CircularBufferConfig(2048u, {{tt::CBIndex::c_1, tt::DataFormat::Float16_b}}).set_page_size(tt::CBIndex::c_1, 2048u));

    auto dummy = ensure_dummy_dram(dev);
    std::vector<uint32_t> ct;
    TensorAccessorArgs(*dummy).append_to(ct);
    TensorAccessorArgs(*dummy).append_to(ct);
    TensorAccessorArgs(*dummy).append_to(ct);
    TensorAccessorArgs(*dummy).append_to(ct);
    plan->k_dm = CreateKernel(prog, kernel_path("kernel_vae_norm.cpp"), crs,
        DataMovementConfig{.processor = DataMovementProcessor::RISCV_0, .noc = NOC::NOC_0, .compile_args = ct});
    SetCommonRuntimeArgs(prog, plan->k_dm, std::vector<uint32_t>(14u, 0u));

    uint32_t cid = 0u;
    for (uint32_t y = 0u; y < grid.y; ++y) {
        for (uint32_t x = 0u; x < grid.x; ++x) {
            SetRuntimeArgs(prog, plan->k_dm, CoreCoord{x, y}, {cid, n_cores});
            ++cid;
        }
    }
    plan->workload.add_program(plan->dev_range, std::move(prog));
    ds.vae_norm_plan = std::move(plan);
    return ds.vae_norm_plan.get();
}

static inline Simple1KernelPlan* get_vae_spatial_plan_locked(
    const std::shared_ptr<tt::tt_metal::distributed::MeshDevice>& dev,
    bool single_core) {
    using namespace tt::tt_metal;
    auto& ds = state().devs[cur_dev_clamped()];
    auto& slot = single_core ? ds.vae_spatial_plan_single : ds.vae_spatial_plan_multi;
    if (slot) return slot.get();

    auto plan = std::make_unique<Simple1KernelPlan>();
    plan->dev_range = distributed::MeshCoordinateRange(dev->shape());
    auto grid = dev->compute_with_storage_grid_size();
    CoreRange rect = single_core ? CoreRange({0u, 0u}, {0u, 0u}) : CoreRange({0u, 0u}, {grid.x - 1u, grid.y - 1u});
    CoreRangeSet crs(rect);
    uint32_t n_cores = single_core ? 1u : static_cast<uint32_t>(grid.x * grid.y);
    plan->n_cores = n_cores;

    Program prog = CreateProgram(*dev);
    CreateCircularBuffer(prog, crs, CircularBufferConfig(4u * 2048u, {{tt::CBIndex::c_0, tt::DataFormat::Float16_b}}).set_page_size(tt::CBIndex::c_0, 2048u));
    CreateCircularBuffer(prog, crs, CircularBufferConfig(3u * 2048u, {{tt::CBIndex::c_1, tt::DataFormat::Float16_b}}).set_page_size(tt::CBIndex::c_1, 2048u));

    auto dummy = ensure_dummy_dram(dev);
    std::vector<uint32_t> ct;
    for (int i = 0; i < 5; ++i) TensorAccessorArgs(*dummy).append_to(ct);
    plan->k_dm = CreateKernel(prog, kernel_path("kernel_vae_spatial.cpp"), crs,
        DataMovementConfig{.processor = DataMovementProcessor::RISCV_0, .noc = NOC::NOC_0, .compile_args = ct});
    SetCommonRuntimeArgs(prog, plan->k_dm, std::vector<uint32_t>(17u, 0u));

    if (single_core) {
        SetRuntimeArgs(prog, plan->k_dm, CoreCoord{0u, 0u}, {0u, 1u});
    } else {
        uint32_t cid = 0u;
        for (uint32_t y = 0u; y < grid.y; ++y) {
            for (uint32_t x = 0u; x < grid.x; ++x) {
                SetRuntimeArgs(prog, plan->k_dm, CoreCoord{x, y}, {cid, n_cores});
                ++cid;
            }
        }
    }
    plan->workload.add_program(plan->dev_range, std::move(prog));
    slot = std::move(plan);
    return slot.get();
}

static inline bool launch_spatial_op_locked(
    const std::shared_ptr<tt::tt_metal::distributed::MeshDevice>& dev,
    uint32_t sp_op,
    TtDevBuf* b0, uint32_t o0,
    TtDevBuf* b1, uint32_t o1,
    TtDevBuf* b2, uint32_t o2,
    TtDevBuf* b3, uint32_t o3,
    TtDevBuf* bdst, uint32_t odst,
    bool dst_partial_or_rw,
    bool single_core,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t a4, uint32_t a5) {
    using namespace tt::tt_metal;
    if (!dev || !bdst) return false;
    auto dummy = ensure_dummy_dram(dev);
    if (b0) ensure_on_device_locked(dev, b0, true);
    if (b1) ensure_on_device_locked(dev, b1, true);
    if (b2) ensure_on_device_locked(dev, b2, true);
    if (b3) ensure_on_device_locked(dev, b3, true);
    ensure_on_device_locked(dev, bdst, dst_partial_or_rw);

    Simple1KernelPlan* plan = get_vae_spatial_plan_locked(dev, single_core);
    Program& prog = plan->workload.get_programs().at(plan->dev_range);
    auto& ca = GetCommonRuntimeArgs(prog, plan->k_dm);
    ca[0] = sp_op;
    ca[1] = static_cast<uint32_t>((b0 ? b0->dev_buf : dummy)->address());
    ca[2] = o0;
    ca[3] = static_cast<uint32_t>((b1 ? b1->dev_buf : dummy)->address());
    ca[4] = o1;
    ca[5] = static_cast<uint32_t>((b2 ? b2->dev_buf : dummy)->address());
    ca[6] = o2;
    ca[7] = static_cast<uint32_t>((b3 ? b3->dev_buf : dummy)->address());
    ca[8] = o3;
    ca[9] = static_cast<uint32_t>(bdst->dev_buf->address());
    ca[10] = odst;
    ca[11] = a0;
    ca[12] = a1;
    ca[13] = a2;
    ca[14] = a3;
    ca[15] = a4;
    ca[16] = a5;

    rad_tt_shared_begin_op(cur_dev_clamped());
    std::lock_guard<std::mutex> elk(rad_tt_shared_exec_mutex());
    auto& cq = dev->mesh_command_queue(0);
    distributed::EnqueueMeshWorkload(cq, plan->workload, false);
    rad_tt_shared_end_op(cur_dev_clamped());
    bdst->dev_dirty = true;
    bdst->host_dirty = false;
    bdst->version++;
    return true;
}

static inline bool run_bh_gemm_dev(
    const void* w_ptr,
    WeightFmt w_fmt,
    const float* x_ptr,
    const float* bias_ptr,
    float* y_ptr,
    int n_out,
    int k_in,
    int m_batch,
    bool prefer_bfp4,
    bool fuse_silu) {
    using namespace tt::tt_metal;
    auto dev = get_dev();
    if (!dev || n_out <= 0 || k_in <= 0 || m_batch <= 0) return false;

    auto& st = state();
    std::lock_guard<std::recursive_mutex> lk(st.mtx);
    size_t x_off = 0, y_off = 0, bias_off = 0;
    TtDevBuf* xb = find_buf_locked(x_ptr, x_off);
    TtDevBuf* yb = find_buf_locked(y_ptr, y_off);
    if (!xb || !yb) return false;
    TtDevBuf* bb = bias_ptr ? find_buf_locked(bias_ptr, bias_off) : nullptr;
    if (bias_ptr && !bb) return false;

    ensure_on_device_locked(dev, xb, true);
    bool y_partial = (y_off != 0u) || (static_cast<size_t>(m_batch) * n_out * 4u < yb->size);
    ensure_on_device_locked(dev, yb, y_partial);
    if (bb) ensure_on_device_locked(dev, bb, true);

    WeightTileEntry temp_wt;
    WeightTileEntry* wt = get_or_pack_weight_locked(dev, w_ptr, n_out, k_in, w_fmt, prefer_bfp4, temp_wt);
    if (!wt || !wt->buf) return false;

    auto grid = dev->compute_with_storage_grid_size();
    uint32_t mt = static_cast<uint32_t>((m_batch + 31) / 32);
    uint32_t nt = static_cast<uint32_t>((n_out + 31) / 32);
    uint32_t m_blks = (mt + 1u) / 2u;
    uint32_t n_blks = (nt + 1u) / 2u;
    uint32_t gx = std::min<uint32_t>(static_cast<uint32_t>(grid.x), std::max<uint32_t>(1u, n_blks));
    uint32_t gy = std::min<uint32_t>(static_cast<uint32_t>(grid.y), std::max<uint32_t>(1u, m_blks));
    uint32_t y_elem_off = static_cast<uint32_t>(y_off >> 2);
    if ((y_elem_off & 15u) != 0u || (static_cast<uint32_t>(n_out) & 15u) != 0u) {
        gx = 1u;
        gy = 1u;
    }

    GemmPlan* plan = get_gemm_plan_locked(dev, xb->dev_buf, wt->buf, yb->dev_buf, wt->is_bfp4, fuse_silu, false, gx, gy);
    auto dummy = ensure_dummy_dram(dev);
    Program& prog = plan->workload.get_programs().at(plan->dev_range);

    auto set_a = [&](KernelHandle kh) {
        auto& ca = GetCommonRuntimeArgs(prog, kh);
        ca[0] = static_cast<uint32_t>(xb->dev_buf->address());
        ca[1] = static_cast<uint32_t>(x_off >> 2);
        ca[2] = static_cast<uint32_t>(m_batch);
        ca[3] = static_cast<uint32_t>(k_in);
        ca[4] = static_cast<uint32_t>(n_out);
    };
    set_a(plan->k_as);
    if (plan->has_ar) set_a(plan->k_ar);

    auto set_b = [&](KernelHandle kh) {
        auto& ca = GetCommonRuntimeArgs(prog, kh);
        ca[0] = static_cast<uint32_t>(wt->buf->address());
        ca[1] = static_cast<uint32_t>(yb->dev_buf->address());
        ca[2] = y_elem_off;
        ca[3] = static_cast<uint32_t>((bb ? bb->dev_buf : dummy)->address());
        ca[4] = bb ? static_cast<uint32_t>(bias_off >> 2) : 0u;
        ca[5] = bb ? 1u : 0u;
        ca[6] = static_cast<uint32_t>(m_batch);
        ca[7] = static_cast<uint32_t>(k_in);
        ca[8] = static_cast<uint32_t>(n_out);
        ca[9] = wt->nt;
        ca[10] = 0u;
    };
    set_b(plan->k_bs);
    if (plan->has_br) set_b(plan->k_br);

    auto& cp_ca = GetCommonRuntimeArgs(prog, plan->k_cp);
    cp_ca[0] = static_cast<uint32_t>(m_batch);
    cp_ca[1] = static_cast<uint32_t>(k_in);
    cp_ca[2] = static_cast<uint32_t>(n_out);

    rad_tt_shared_begin_op(cur_dev_clamped());
    std::lock_guard<std::mutex> elk(rad_tt_shared_exec_mutex());
    auto& cq = dev->mesh_command_queue(0);
    distributed::EnqueueMeshWorkload(cq, plan->workload, false);
    rad_tt_shared_end_op(cur_dev_clamped());
    yb->dev_dirty = true;
    yb->host_dirty = false;
    yb->version++;
    return true;
}

static inline bool run_bh_conv2d_dev(
    const float* x_ptr,
    const float* w_ptr,
    const float* bias_ptr,
    float* y_ptr,
    int cin, int cout, int hin, int win, int hout, int wout,
    int kh, int kw, int stride, int pad) {
    using namespace tt::tt_metal;
    auto dev = get_dev();
    if (!dev || cin <= 0 || cout <= 0 || hout <= 0 || wout <= 0) return false;

    auto& st = state();
    std::lock_guard<std::recursive_mutex> lk(st.mtx);
    size_t x_off = 0, y_off = 0, bias_off = 0;
    TtDevBuf* xb = find_buf_locked(x_ptr, x_off);
    TtDevBuf* yb = find_buf_locked(y_ptr, y_off);
    if (!xb || !yb) return false;
    TtDevBuf* bb = bias_ptr ? find_buf_locked(bias_ptr, bias_off) : nullptr;
    if (bias_ptr && !bb) return false;

    ensure_on_device_locked(dev, xb, true);
    uint32_t m_pix = static_cast<uint32_t>(hout * wout);
    uint32_t k_raw = static_cast<uint32_t>(cin * kh * kw);
    bool y_partial = (y_off != 0u) || (static_cast<size_t>(cout) * m_pix * 4u < yb->size);
    ensure_on_device_locked(dev, yb, y_partial);
    if (bb) ensure_on_device_locked(dev, bb, true);

    WeightTileEntry temp_wt;
    WeightTileEntry* wt = get_or_pack_weight_locked(dev, w_ptr, cout, static_cast<int>(k_raw), WFMT_F32, false, temp_wt);
    if (!wt || !wt->buf) return false;

    auto grid = dev->compute_with_storage_grid_size();
    uint32_t mt = (m_pix + 31u) >> 5;
    uint32_t nt = static_cast<uint32_t>((cout + 31) / 32);
    uint32_t m_blks = (mt + 1u) / 2u;
    uint32_t n_blks = (nt + 1u) / 2u;
    uint32_t gx = std::min<uint32_t>(static_cast<uint32_t>(grid.x), std::max<uint32_t>(1u, n_blks));
    uint32_t gy = std::min<uint32_t>(static_cast<uint32_t>(grid.y), std::max<uint32_t>(1u, m_blks));
    uint32_t y_elem_off = static_cast<uint32_t>(y_off >> 2);
    if ((y_elem_off & 15u) != 0u || (m_pix & 15u) != 0u) {
        gx = 1u;
        gy = 1u;
    }

    GemmPlan* plan = get_gemm_plan_locked(dev, xb->dev_buf, wt->buf, yb->dev_buf, wt->is_bfp4, false, true, gx, gy);
    auto dummy = ensure_dummy_dram(dev);
    Program& prog = plan->workload.get_programs().at(plan->dev_range);

    auto set_a = [&](KernelHandle kh_h) {
        auto& ca = GetCommonRuntimeArgs(prog, kh_h);
        ca[0] = static_cast<uint32_t>(xb->dev_buf->address());
        ca[1] = static_cast<uint32_t>(x_off >> 2);
        ca[2] = static_cast<uint32_t>(cin);
        ca[3] = static_cast<uint32_t>(cout);
        ca[4] = static_cast<uint32_t>(hin);
        ca[5] = static_cast<uint32_t>(win);
        ca[6] = static_cast<uint32_t>(hout);
        ca[7] = static_cast<uint32_t>(wout);
        ca[8] = static_cast<uint32_t>(kh);
        ca[9] = static_cast<uint32_t>(kw);
        ca[10] = static_cast<uint32_t>(stride);
        ca[11] = static_cast<uint32_t>(pad);
    };
    set_a(plan->k_as);
    if (plan->has_ar) set_a(plan->k_ar);

    auto set_b = [&](KernelHandle kh_h) {
        auto& ca = GetCommonRuntimeArgs(prog, kh_h);
        ca[0] = static_cast<uint32_t>(wt->buf->address());
        ca[1] = static_cast<uint32_t>(yb->dev_buf->address());
        ca[2] = y_elem_off;
        ca[3] = static_cast<uint32_t>((bb ? bb->dev_buf : dummy)->address());
        ca[4] = bb ? static_cast<uint32_t>(bias_off >> 2) : 0u;
        ca[5] = bb ? 1u : 0u;
        ca[6] = m_pix;
        ca[7] = k_raw;
        ca[8] = static_cast<uint32_t>(cout);
        ca[9] = wt->nt;
        ca[10] = 1u;
    };
    set_b(plan->k_bs);
    if (plan->has_br) set_b(plan->k_br);

    auto& cp_ca = GetCommonRuntimeArgs(prog, plan->k_cp);
    cp_ca[0] = m_pix;
    cp_ca[1] = k_raw;
    cp_ca[2] = static_cast<uint32_t>(cout);

    rad_tt_shared_begin_op(cur_dev_clamped());
    std::lock_guard<std::mutex> elk(rad_tt_shared_exec_mutex());
    auto& cq = dev->mesh_command_queue(0);
    distributed::EnqueueMeshWorkload(cq, plan->workload, false);
    rad_tt_shared_end_op(cur_dev_clamped());
    yb->dev_dirty = true;
    yb->host_dirty = false;
    yb->version++;
    return true;
}

static inline bool run_bh_flash_attn_dev(
    const void* q_ptr, const void* k_ptr, const void* v_ptr, float* out_ptr,
    int q_len, int kv_len, int n_head, int n_head_kv, int dh,
    int is_causal, uint32_t layout_mode, int pos0, int max_ctx, int swa_window) {
    using namespace tt::tt_metal;
    auto dev = get_dev();
    if (!dev || q_len <= 0 || kv_len <= 0 || n_head <= 0 || dh <= 0 || dh > 512) return false;
    uint32_t dh_tiles = (static_cast<uint32_t>(dh) + 31u) >> 5;
    if (dh_tiles != 2u && dh_tiles != 4u && dh_tiles != 8u && dh_tiles != 16u) return false;
    if ((static_cast<uint32_t>(dh) & 15u) != 0u) return false;
    if (layout_mode == 1u && (static_cast<uint32_t>(q_len) & 15u) != 0u) return false;

    auto& st = state();
    std::lock_guard<std::recursive_mutex> lk(st.mtx);
    size_t qo = 0, ko = 0, vo = 0, oo = 0;
    TtDevBuf* qb = find_buf_locked(q_ptr, qo);
    TtDevBuf* kb = find_buf_locked(k_ptr, ko);
    TtDevBuf* vb = find_buf_locked(v_ptr, vo);
    TtDevBuf* ob = find_buf_locked(out_ptr, oo);
    if (!qb || !kb || !vb || !ob) return false;
    if (((oo >> 2) & 15u) != 0u) return false;

    ensure_on_device_locked(dev, qb, true);
    ensure_on_device_locked(dev, kb, true);
    ensure_on_device_locked(dev, vb, true);
    bool o_partial = (oo != 0u) || (static_cast<size_t>(q_len) * n_head * dh * 4u < ob->size);
    ensure_on_device_locked(dev, ob, o_partial);

    Simple3KernelPlan* plan = get_flash_attn_plan_locked(dev, dh_tiles);
    Program& prog = plan->workload.get_programs().at(plan->dev_range);

    auto& rca = GetCommonRuntimeArgs(prog, plan->k_rd);
    rca[0] = static_cast<uint32_t>(qb->dev_buf->address());
    rca[1] = static_cast<uint32_t>(qo >> 2);
    rca[2] = static_cast<uint32_t>(kb->dev_buf->address());
    rca[3] = static_cast<uint32_t>(ko >> 2);
    rca[4] = static_cast<uint32_t>(vb->dev_buf->address());
    rca[5] = static_cast<uint32_t>(vo >> 2);
    rca[6] = static_cast<uint32_t>(q_len);
    rca[7] = static_cast<uint32_t>(kv_len);
    rca[8] = static_cast<uint32_t>(n_head);
    rca[9] = static_cast<uint32_t>(n_head_kv > 0 ? n_head_kv : n_head);
    rca[10] = static_cast<uint32_t>(dh);
    rca[11] = static_cast<uint32_t>(is_causal != 0 ? 1 : 0);
    rca[12] = layout_mode;
    rca[13] = static_cast<uint32_t>(pos0);
    rca[14] = static_cast<uint32_t>(max_ctx);
    rca[15] = static_cast<uint32_t>(swa_window);

    float scale = 1.0f / std::sqrt(static_cast<float>(dh));
    auto& cca = GetCommonRuntimeArgs(prog, plan->k_cp);
    cca[0] = static_cast<uint32_t>(q_len);
    cca[1] = static_cast<uint32_t>(kv_len);
    cca[2] = static_cast<uint32_t>(n_head);
    cca[3] = f32_bits(scale);
    cca[4] = static_cast<uint32_t>(is_causal != 0 ? 1 : 0);
    cca[5] = static_cast<uint32_t>(pos0);
    cca[6] = static_cast<uint32_t>(swa_window);

    auto& wca = GetCommonRuntimeArgs(prog, plan->k_wr);
    wca[0] = static_cast<uint32_t>(ob->dev_buf->address());
    wca[1] = static_cast<uint32_t>(oo >> 2);
    wca[2] = static_cast<uint32_t>(q_len);
    wca[3] = static_cast<uint32_t>(n_head);
    wca[4] = static_cast<uint32_t>(dh);
    wca[5] = layout_mode;

    rad_tt_shared_begin_op(cur_dev_clamped());
    std::lock_guard<std::mutex> elk(rad_tt_shared_exec_mutex());
    auto& cq = dev->mesh_command_queue(0);
    distributed::EnqueueMeshWorkload(cq, plan->workload, false);
    rad_tt_shared_end_op(cur_dev_clamped());
    ob->dev_dirty = true;
    ob->host_dirty = false;
    ob->version++;
    return true;
}

static inline bool run_bh_norm_adaln_dev(
    const float* x_ptr, const float* w_ptr, const float* b_ptr, float* y_ptr,
    int seq_len, int dim, float eps, uint32_t mode, float w_offset) {
    using namespace tt::tt_metal;
    auto dev = get_dev();
    if (!dev || seq_len <= 0 || dim <= 0 || (static_cast<uint32_t>(dim) & 15u) != 0u) return false;

    auto& st = state();
    std::lock_guard<std::recursive_mutex> lk(st.mtx);
    size_t xo = 0, wo = 0, bo = 0, yo = 0;
    TtDevBuf* xb = find_buf_locked(x_ptr, xo);
    TtDevBuf* yb = find_buf_locked(y_ptr, yo);
    if (!xb || !yb || ((yo >> 2) & 15u) != 0u) return false;
    TtDevBuf* wb = w_ptr ? find_buf_locked(w_ptr, wo) : nullptr;
    TtDevBuf* bb = b_ptr ? find_buf_locked(b_ptr, bo) : nullptr;
    if ((w_ptr && !wb) || (b_ptr && !bb)) return false;

    ensure_on_device_locked(dev, xb, true);
    if (wb) ensure_on_device_locked(dev, wb, true);
    if (bb) ensure_on_device_locked(dev, bb, true);
    bool y_partial = (yb == xb) || (yo != 0u) || (static_cast<size_t>(seq_len) * dim * 4u < yb->size);
    ensure_on_device_locked(dev, yb, y_partial);

    auto dummy = ensure_dummy_dram(dev);
    Simple3KernelPlan* plan = get_norm_plan_locked(dev);
    Program& prog = plan->workload.get_programs().at(plan->dev_range);

    auto& rca = GetCommonRuntimeArgs(prog, plan->k_rd);
    rca[0] = static_cast<uint32_t>(xb->dev_buf->address());
    rca[1] = static_cast<uint32_t>(xo >> 2);
    rca[2] = static_cast<uint32_t>((wb ? wb->dev_buf : dummy)->address());
    rca[3] = wb ? static_cast<uint32_t>(wo >> 2) : 0u;
    rca[4] = static_cast<uint32_t>((bb ? bb->dev_buf : dummy)->address());
    rca[5] = bb ? static_cast<uint32_t>(bo >> 2) : 0u;
    rca[6] = static_cast<uint32_t>(seq_len);
    rca[7] = static_cast<uint32_t>(dim);
    rca[8] = mode;
    rca[9] = wb ? 1u : 0u;
    rca[10] = bb ? 1u : 0u;
    rca[11] = f32_bits(w_offset);

    auto& cca = GetCommonRuntimeArgs(prog, plan->k_cp);
    cca[0] = static_cast<uint32_t>(seq_len);
    cca[1] = static_cast<uint32_t>(dim);
    cca[2] = mode;
    cca[3] = f32_bits(eps);

    auto& wca = GetCommonRuntimeArgs(prog, plan->k_wr);
    wca[0] = static_cast<uint32_t>(yb->dev_buf->address());
    wca[1] = static_cast<uint32_t>(yo >> 2);
    wca[2] = static_cast<uint32_t>(seq_len);
    wca[3] = static_cast<uint32_t>(dim);

    rad_tt_shared_begin_op(cur_dev_clamped());
    std::lock_guard<std::mutex> elk(rad_tt_shared_exec_mutex());
    auto& cq = dev->mesh_command_queue(0);
    distributed::EnqueueMeshWorkload(cq, plan->workload, false);
    rad_tt_shared_end_op(cur_dev_clamped());
    yb->dev_dirty = true;
    yb->host_dirty = false;
    yb->version++;
    return true;
}

static inline bool run_bh_qk_norm_rope_dev(
    float* q_ptr, float* k_ptr,
    const float* nq_ptr, const float* nk_ptr,
    const float* cos_ptr, const float* sin_ptr,
    int seq_len, int n_head, int dh, float eps) {
    using namespace tt::tt_metal;
    auto dev = get_dev();
    if (!dev || !q_ptr || !cos_ptr || !sin_ptr || seq_len <= 0 || n_head <= 0 || dh <= 0 || dh > 256) return false;
    uint32_t dh_tiles = (static_cast<uint32_t>(dh) + 31u) >> 5;
    if (dh_tiles != 2u && dh_tiles != 4u && dh_tiles != 8u) return false;
    if ((static_cast<uint32_t>(dh) & 15u) != 0u) return false;

    auto& st = state();
    std::lock_guard<std::recursive_mutex> lk(st.mtx);
    size_t qo = 0, ko = 0, nqo = 0, nko = 0, co = 0, so = 0;
    TtDevBuf* qb = find_buf_locked(q_ptr, qo);
    TtDevBuf* cb = find_buf_locked(cos_ptr, co);
    TtDevBuf* sb = find_buf_locked(sin_ptr, so);
    if (!qb || !cb || !sb || ((qo >> 2) & 15u) != 0u) return false;
    TtDevBuf* kb = k_ptr ? find_buf_locked(k_ptr, ko) : nullptr;
    if (k_ptr && (!kb || ((ko >> 2) & 15u) != 0u)) return false;
    TtDevBuf* nqb = nq_ptr ? find_buf_locked(nq_ptr, nqo) : nullptr;
    TtDevBuf* nkb = nk_ptr ? find_buf_locked(nk_ptr, nko) : nullptr;
    if ((nq_ptr && !nqb) || (nk_ptr && !nkb)) return false;

    uint32_t do_norm = (nqb != nullptr) ? 1u : 0u;
    uint32_t rope_mode = (nqb == nullptr && eps <= -1.5f) ? 1u : 0u;
    uint32_t do_k = (kb != nullptr && !(nqb == nullptr && eps <= -2.5f)) ? 1u : 0u;
    float abs_eps = std::fabs(eps);

    ensure_on_device_locked(dev, qb, true);
    if (kb && do_k) ensure_on_device_locked(dev, kb, true);
    if (nqb) ensure_on_device_locked(dev, nqb, true);
    if (nkb) ensure_on_device_locked(dev, nkb, true);
    ensure_on_device_locked(dev, cb, true);
    ensure_on_device_locked(dev, sb, true);

    auto dummy = ensure_dummy_dram(dev);
    Simple3KernelPlan* plan = get_qk_plan_locked(dev, dh_tiles);
    Program& prog = plan->workload.get_programs().at(plan->dev_range);

    auto& rca = GetCommonRuntimeArgs(prog, plan->k_rd);
    rca[0] = static_cast<uint32_t>(qb->dev_buf->address());
    rca[1] = static_cast<uint32_t>(qo >> 2);
    rca[2] = static_cast<uint32_t>((kb ? kb->dev_buf : dummy)->address());
    rca[3] = kb ? static_cast<uint32_t>(ko >> 2) : 0u;
    rca[4] = static_cast<uint32_t>((nqb ? nqb->dev_buf : dummy)->address());
    rca[5] = nqb ? static_cast<uint32_t>(nqo >> 2) : 0u;
    rca[6] = static_cast<uint32_t>((nkb ? nkb->dev_buf : dummy)->address());
    rca[7] = nkb ? static_cast<uint32_t>(nko >> 2) : 0u;
    rca[8] = static_cast<uint32_t>(seq_len);
    rca[9] = static_cast<uint32_t>(n_head);
    rca[10] = static_cast<uint32_t>(dh);
    rca[11] = do_norm;
    rca[12] = do_k;
    rca[13] = nkb ? 1u : 0u;

    auto& cca = GetCommonRuntimeArgs(prog, plan->k_cp);
    cca[0] = static_cast<uint32_t>(seq_len);
    cca[1] = static_cast<uint32_t>(n_head);
    cca[2] = do_norm;
    cca[3] = do_k;
    cca[4] = f32_bits(abs_eps);

    auto& wca = GetCommonRuntimeArgs(prog, plan->k_wr);
    wca[0] = static_cast<uint32_t>(qb->dev_buf->address());
    wca[1] = static_cast<uint32_t>(qo >> 2);
    wca[2] = static_cast<uint32_t>((kb ? kb->dev_buf : dummy)->address());
    wca[3] = kb ? static_cast<uint32_t>(ko >> 2) : 0u;
    wca[4] = static_cast<uint32_t>(cb->dev_buf->address());
    wca[5] = static_cast<uint32_t>(co >> 2);
    wca[6] = static_cast<uint32_t>(sb->dev_buf->address());
    wca[7] = static_cast<uint32_t>(so >> 2);
    wca[8] = static_cast<uint32_t>(seq_len);
    wca[9] = static_cast<uint32_t>(n_head);
    wca[10] = static_cast<uint32_t>(dh);
    wca[11] = rope_mode;
    wca[12] = do_k;

    rad_tt_shared_begin_op(cur_dev_clamped());
    std::lock_guard<std::mutex> elk(rad_tt_shared_exec_mutex());
    auto& cq = dev->mesh_command_queue(0);
    distributed::EnqueueMeshWorkload(cq, plan->workload, false);
    rad_tt_shared_end_op(cur_dev_clamped());
    qb->dev_dirty = true;
    qb->host_dirty = false;
    qb->version++;
    if (kb && do_k) {
        kb->dev_dirty = true;
        kb->host_dirty = false;
        kb->version++;
    }
    return true;
}

static inline bool run_bh_eltwise_dev(
    const float* a_ptr, const float* b_ptr, float* out_ptr,
    int inner_dim, int seq_len, uint32_t op_mode) {
    using namespace tt::tt_metal;
    auto dev = get_dev();
    if (!dev || !a_ptr || !out_ptr || inner_dim <= 0 || seq_len <= 0) return false;
    if (op_mode == 0u && (static_cast<uint32_t>(inner_dim) & 15u) != 0u) return false;

    auto& st = state();
    std::lock_guard<std::recursive_mutex> lk(st.mtx);
    size_t ao = 0, bo = 0, oo = 0;
    TtDevBuf* ab = find_buf_locked(a_ptr, ao);
    TtDevBuf* ob = find_buf_locked(out_ptr, oo);
    if (!ab || !ob || ((oo >> 2) & 15u) != 0u) return false;
    TtDevBuf* bb = b_ptr ? find_buf_locked(b_ptr, bo) : nullptr;
    if (b_ptr && !bb) return false;

    ensure_on_device_locked(dev, ab, true);
    if (bb) ensure_on_device_locked(dev, bb, true);
    bool o_partial = (ob == ab) || (oo != 0u) || (static_cast<size_t>(inner_dim) * seq_len * 4u < ob->size);
    ensure_on_device_locked(dev, ob, o_partial);

    auto dummy = ensure_dummy_dram(dev);
    Simple3KernelPlan* plan = get_elt_plan_locked(dev);
    Program& prog = plan->workload.get_programs().at(plan->dev_range);

    auto& rca = GetCommonRuntimeArgs(prog, plan->k_rd);
    rca[0] = static_cast<uint32_t>(ab->dev_buf->address());
    rca[1] = static_cast<uint32_t>(ao >> 2);
    rca[2] = static_cast<uint32_t>((bb ? bb->dev_buf : dummy)->address());
    rca[3] = bb ? static_cast<uint32_t>(bo >> 2) : 0u;
    rca[4] = static_cast<uint32_t>(inner_dim);
    rca[5] = static_cast<uint32_t>(seq_len);
    rca[6] = op_mode;

    auto& cca = GetCommonRuntimeArgs(prog, plan->k_cp);
    cca[0] = static_cast<uint32_t>(inner_dim);
    cca[1] = static_cast<uint32_t>(seq_len);
    cca[2] = op_mode;

    auto& wca = GetCommonRuntimeArgs(prog, plan->k_wr);
    wca[0] = static_cast<uint32_t>(ob->dev_buf->address());
    wca[1] = static_cast<uint32_t>(oo >> 2);
    wca[2] = static_cast<uint32_t>(inner_dim);
    wca[3] = static_cast<uint32_t>(seq_len);
    wca[4] = op_mode;

    rad_tt_shared_begin_op(cur_dev_clamped());
    std::lock_guard<std::mutex> elk(rad_tt_shared_exec_mutex());
    auto& cq = dev->mesh_command_queue(0);
    distributed::EnqueueMeshWorkload(cq, plan->workload, false);
    rad_tt_shared_end_op(cur_dev_clamped());
    ob->dev_dirty = true;
    ob->host_dirty = false;
    ob->version++;
    return true;
}

static inline bool run_bh_vae_norm_dev(
    const float* x_ptr, const float* w_ptr, const float* b_ptr, float* y_ptr,
    int c, int hw, int groups, float eps, int do_silu, uint32_t norm_kind) {
    using namespace tt::tt_metal;
    auto dev = get_dev();
    if (!dev || !x_ptr || !w_ptr || !y_ptr || c <= 0 || hw <= 0) return false;
    if ((static_cast<uint32_t>(hw) & 15u) != 0u) return false;

    auto& st = state();
    std::lock_guard<std::recursive_mutex> lk(st.mtx);
    size_t xo = 0, wo = 0, bo = 0, yo = 0;
    TtDevBuf* xb = find_buf_locked(x_ptr, xo);
    TtDevBuf* wb = find_buf_locked(w_ptr, wo);
    TtDevBuf* yb = find_buf_locked(y_ptr, yo);
    if (!xb || !wb || !yb || ((yo >> 2) & 15u) != 0u) return false;
    TtDevBuf* bb = b_ptr ? find_buf_locked(b_ptr, bo) : nullptr;
    if (b_ptr && !bb) return false;

    ensure_on_device_locked(dev, xb, true);
    ensure_on_device_locked(dev, wb, true);
    if (bb) ensure_on_device_locked(dev, bb, true);
    bool y_partial = (yb == xb) || (yo != 0u) || (static_cast<size_t>(c) * hw * 4u < yb->size);
    ensure_on_device_locked(dev, yb, y_partial);

    auto dummy = ensure_dummy_dram(dev);
    Simple1KernelPlan* plan = get_vae_norm_plan_locked(dev);
    Program& prog = plan->workload.get_programs().at(plan->dev_range);
    auto& ca = GetCommonRuntimeArgs(prog, plan->k_dm);
    ca[0] = static_cast<uint32_t>(xb->dev_buf->address());
    ca[1] = static_cast<uint32_t>(xo >> 2);
    ca[2] = static_cast<uint32_t>(wb->dev_buf->address());
    ca[3] = static_cast<uint32_t>(wo >> 2);
    ca[4] = static_cast<uint32_t>((bb ? bb->dev_buf : dummy)->address());
    ca[5] = bb ? static_cast<uint32_t>(bo >> 2) : 0u;
    ca[6] = static_cast<uint32_t>(yb->dev_buf->address());
    ca[7] = static_cast<uint32_t>(yo >> 2);
    ca[8] = static_cast<uint32_t>(c);
    ca[9] = static_cast<uint32_t>(hw);
    ca[10] = static_cast<uint32_t>(groups);
    ca[11] = f32_bits(eps);
    ca[12] = static_cast<uint32_t>(do_silu != 0 ? 1 : 0);
    ca[13] = norm_kind;

    rad_tt_shared_begin_op(cur_dev_clamped());
    std::lock_guard<std::mutex> elk(rad_tt_shared_exec_mutex());
    auto& cq = dev->mesh_command_queue(0);
    distributed::EnqueueMeshWorkload(cq, plan->workload, false);
    rad_tt_shared_end_op(cur_dev_clamped());
    yb->dev_dirty = true;
    yb->host_dirty = false;
    yb->version++;
    return true;
}
#endif

}
