#include <cstdio>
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

#include <unordered_map>
#include <memory>
#include <thread>
#include <atomic>
#include <chrono>
#include "bh_ccl/bh_host_mailbox.hpp"
#ifndef _WIN32
#include <unistd.h>
#include <sys/ioctl.h>
#include <linux/types.h>
#endif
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
#include <type_traits>
#if defined(__has_include)
#if __has_include(<tt-metalium/experimental/fabric/fabric.hpp>)
#include <tt-metalium/experimental/fabric/fabric.hpp>
#define RAD_TT_HAS_FABRIC_API 1
#elif __has_include(<tt-metalium/fabric/fabric.hpp>)
#include <tt-metalium/fabric/fabric.hpp>
#define RAD_TT_HAS_FABRIC_API 1
#endif
#if __has_include(<tt-metalium/experimental/fabric/control_plane.hpp>)
#include <tt-metalium/experimental/fabric/control_plane.hpp>
#elif __has_include(<tt-metalium/fabric/control_plane.hpp>)
#include <tt-metalium/fabric/control_plane.hpp>
#endif
#endif
#endif

struct RadTtEthLinkInfo {
    int32_t port_id;
    int32_t channel_id;
    int32_t link_up;
    int32_t peer_dev_id;
    int32_t peer_channel_id;
    int32_t speed_gbps;
    uint32_t retrain_count;
    uint32_t reserved;
};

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
    float mant = static_cast<float>(mag_u8 & 0x7Fu) / 64.0f;
    int exp_i = static_cast<int>(exp_u8) - 127;
    return sign * std::ldexp(mant, exp_i);
}

static inline float decode_bfp4_elem(uint8_t exp_u8, uint8_t nibble) {
    if (exp_u8 == 0 && (nibble & 0x7u) == 0) return 0.0f;
    float sign = (nibble & 0x8u) ? -1.0f : 1.0f;
    float mant = static_cast<float>(nibble & 0x7u) / 4.0f;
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

static std::mutex g_tt_mb_mtx;
static std::unordered_map<int64_t, std::unique_ptr<bh_mailbox::PinnedHostMailbox>> g_tt_mailboxes;
static int64_t g_tt_next_mb_handle = 1;

static inline uint32_t rad_tt_ccl_resolve_lanes() {
    const char* env = std::getenv("RAD_TT_CCL_LANES");
    if (env && env[0]) {
        int v = std::atoi(env);
        if (v >= 8) return 8u;
        if (v >= 4) return 4u;
        if (v >= 2) return 2u;
    }
    return 4u;
}

#ifdef RAD_WITH_TT_METAL
#ifndef _WIN32
#define RAD_TT_IOCTL_MAGIC 0xFA
#define RAD_TT_IOCTL_SET_POWER_STATE _IO(RAD_TT_IOCTL_MAGIC, 15)
#define RAD_TT_POWER_VALIDITY(fc, sc) (((fc) & 0xF) | (((sc) & 0xF) << 4))
#define RAD_TT_POWER_FLAG_MAX_AI_CLK       (1U << 0)
#define RAD_TT_POWER_FLAG_MRISC_PHY_WAKEUP (1U << 1)
#define RAD_TT_POWER_FLAG_TENSIX_ENABLE    (1U << 2)
#define RAD_TT_POWER_FLAG_L2CPU_ENABLE     (1U << 3)
struct rad_tt_power_state_req {
    __u32 argsz;
    __u32 flags;
    __u8 reserved0;
    __u8 validity;
    __u16 power_flags;
    __u16 power_settings[14];
};
#endif

static std::mutex g_tt_dev_mtx;
static std::mutex g_tt_exec_mtx[8];
static std::shared_ptr<tt::tt_metal::distributed::MeshDevice> g_tt_devs[8];
static std::shared_ptr<tt::tt_metal::distributed::MeshDevice> g_tt_mesh_1x2;
static std::atomic<bool> g_tt_mesh_1x2_active{false};
static int g_tt_mesh_dev0 = 0;
static int g_tt_mesh_dev1 = 1;
static std::shared_ptr<tt::tt_metal::distributed::MeshBuffer> g_tt_fabric_area;
static std::shared_ptr<tt::tt_metal::distributed::MeshBuffer> g_tt_fabric_stage_in;
static std::shared_ptr<tt::tt_metal::distributed::MeshBuffer> g_tt_fabric_stage_out;
static std::shared_ptr<tt::tt_metal::distributed::MeshBuffer> g_tt_fabric_l1_in;
static std::shared_ptr<tt::tt_metal::distributed::MeshBuffer> g_tt_fabric_l1_out;
static std::shared_ptr<tt::tt_metal::distributed::MeshBuffer> g_tt_fabric_top16_in;
static std::shared_ptr<tt::tt_metal::distributed::MeshBuffer> g_tt_fabric_top16_out;
static std::shared_ptr<tt::tt_metal::distributed::MeshBuffer> g_tt_fabric_top16_tx;
static std::unique_ptr<tt::tt_metal::distributed::MeshWorkload> g_tt_fabric_l1_wl;
static std::unique_ptr<tt::tt_metal::distributed::MeshWorkload> g_tt_fabric_wire_wl;
static std::unique_ptr<tt::tt_metal::distributed::MeshWorkload> g_tt_fabric_top16_wl;
static uint32_t g_tt_fabric_packet_bytes = 4096u;
static uint32_t g_tt_fabric_header_bytes = 64u;
static uint32_t g_tt_fabric_active_lanes = 4u;
static uint32_t g_tt_fabric_l1_line_cores = 1u;
static bool g_tt_fabric_routes_ready = false;
static bool g_tt_fabric_l1_wl_ready = false;
static bool g_tt_fabric_wire_wl_ready = false;
static bool g_tt_fabric_top16_wl_ready = false;
static std::atomic<bool> g_tt_is_idle[8];
static std::atomic<int64_t> g_tt_last_act_ms[8];
static std::atomic<int32_t> g_tt_active_ops[8];
static std::atomic<bool> g_tt_wd_stop{false};
static std::thread g_tt_wd_thread;

static inline int rad_tt_clamp_dev(int dev_id) {
    return (dev_id >= 0 && dev_id < 8) ? dev_id : 0;
}

static inline int64_t rad_tt_now_ms() {
    return std::chrono::duration_cast<std::chrono::milliseconds>(
        std::chrono::steady_clock::now().time_since_epoch()
    ).count();
}

static void rad_tt_vote_power_state(int dev_id, uint16_t pflags) {
#ifndef _WIN32
    char target[64];
    std::snprintf(target, sizeof(target), "/dev/tenstorrent/%d", dev_id);
    DIR* d = opendir("/proc/self/fd");
    if (!d) return;
    struct dirent* ent;
    while ((ent = readdir(d)) != nullptr) {
        if (ent->d_name[0] < '0' || ent->d_name[0] > '9') continue;
        int fd = std::atoi(ent->d_name);
        char ppath[64], linkbuf[128];
        std::snprintf(ppath, sizeof(ppath), "/proc/self/fd/%d", fd);
        ssize_t n = readlink(ppath, linkbuf, sizeof(linkbuf) - 1);
        if (n <= 0) continue;
        linkbuf[n] = '\0';
        if (std::strcmp(linkbuf, target) == 0) {
            rad_tt_power_state_req ps{};
            ps.argsz = sizeof(ps);
            ps.validity = RAD_TT_POWER_VALIDITY(4, 0);
            ps.power_flags = pflags;
            (void)ioctl(fd, RAD_TT_IOCTL_SET_POWER_STATE, &ps);
        }
    }
    closedir(d);
#else
    (void)dev_id;
    (void)pflags;
#endif
}

static inline void rad_tt_ensure_awake_locked(int dev_id) {
    if (dev_id < 0 || dev_id >= 8) return;
    g_tt_last_act_ms[dev_id].store(rad_tt_now_ms(), std::memory_order_relaxed);
    if (g_tt_is_idle[dev_id].load(std::memory_order_relaxed)) {
        rad_tt_vote_power_state(dev_id, RAD_TT_POWER_FLAG_MAX_AI_CLK | RAD_TT_POWER_FLAG_MRISC_PHY_WAKEUP | RAD_TT_POWER_FLAG_TENSIX_ENABLE);
        g_tt_is_idle[dev_id].store(false, std::memory_order_relaxed);
    }
}

static void rad_tt_start_watchdog() {
    if (g_tt_wd_thread.joinable()) return;
    const char* env_idle = std::getenv("RAD_TT_IDLE_MS");
    int64_t idle_ms = (env_idle && env_idle[0]) ? std::atoll(env_idle) : 3000;
    if (idle_ms <= 0) return;
    g_tt_wd_stop.store(false, std::memory_order_relaxed);
    g_tt_wd_thread = std::thread([idle_ms]() {
        while (!g_tt_wd_stop.load(std::memory_order_relaxed)) {
            std::this_thread::sleep_for(std::chrono::milliseconds(400));
            if (g_tt_wd_stop.load(std::memory_order_relaxed)) break;
            if (g_tt_mesh_1x2_active.load(std::memory_order_acquire)) continue;
            int64_t now = rad_tt_now_ms();
            for (int d = 0; d < 8; ++d) {
                if (g_tt_is_idle[d].load(std::memory_order_relaxed)) continue;
                if (g_tt_active_ops[d].load(std::memory_order_acquire) > 0) continue;
                int64_t last = g_tt_last_act_ms[d].load(std::memory_order_relaxed);
                if (last == 0 || (now - last) < idle_ms) continue;
                std::unique_lock<std::mutex> elk(g_tt_exec_mtx[d], std::try_to_lock);
                if (!elk.owns_lock()) continue;
                if (g_tt_mesh_1x2_active.load(std::memory_order_acquire)) continue;
                if (!g_tt_devs[d]) continue;
                if (g_tt_active_ops[d].load(std::memory_order_acquire) > 0) continue;
                int64_t last2 = g_tt_last_act_ms[d].load(std::memory_order_relaxed);
                if ((rad_tt_now_ms() - last2) < idle_ms) continue;
                rad_tt_vote_power_state(d, RAD_TT_POWER_FLAG_TENSIX_ENABLE);
                g_tt_is_idle[d].store(true, std::memory_order_relaxed);
            }
        }
    });
}

struct RadTtWeightSlot {
    int dev_id = 0;
    int k_dim = 0;
    int n_dim = 0;
    int nt_total = 0;
    bool is_bfp4 = false;
    bool is_l1 = false;
    uint64_t n_bytes = 0;
    std::shared_ptr<tt::tt_metal::distributed::MeshBuffer> buf;
};

struct RadTtMoeSlot {
    int dev_id = 0;
    int n_exp = 0;
    int n_ff = 0;
    int n_embd = 0;
    bool is_bfp4 = true;
    uint64_t n_bytes = 0;
    std::shared_ptr<tt::tt_metal::distributed::MeshBuffer> gate_buf;
    std::shared_ptr<tt::tt_metal::distributed::MeshBuffer> up_buf;
    std::shared_ptr<tt::tt_metal::distributed::MeshBuffer> down_buf;
};

struct RadTtMoeBuilder {
    int dev_id = 0;
    int n_exp = 0;
    int n_ff = 0;
    int n_embd = 0;
    bool is_bfp4 = true;
    std::vector<uint32_t> gate_words;
    std::vector<uint32_t> up_words;
    std::vector<uint32_t> down_words;
};

struct CachedMatmulPlan {
    int dev_id = 0;
    int m_rows = 0;
    int mt = 0;
    int kt = 0;
    int nt = 0;
    bool is_bfp4 = false;
    bool is_l1 = false;
    bool fuse_silu = false;
    bool compact_rm = false;
    std::shared_ptr<tt::tt_metal::distributed::MeshBuffer> buf_a;
    std::shared_ptr<tt::tt_metal::distributed::MeshBuffer> buf_c;
    tt::tt_metal::distributed::MeshWorkload workload;
    tt::tt_metal::distributed::MeshCoordinateRange device_range{tt::tt_metal::distributed::MeshCoordinate(0, 0)};
    tt::tt_metal::KernelHandle rd_kernel = 0;
    std::vector<uint16_t> a_host;
    std::vector<uint16_t> c_host;
};

struct CachedFusedMoePlan {
    int dev_id = 0;
    int kt_gu = 0;
    int nt_gu = 0;
    int kt_dn = 0;
    int nt_dn = 0;
    int topk = 0;
    int batch = 0;
    int act_kind = 0;
    bool is_bfp4 = true;
    std::shared_ptr<tt::tt_metal::distributed::MeshBuffer> buf_a_rm;
    std::shared_ptr<tt::tt_metal::distributed::MeshBuffer> buf_act;
    std::shared_ptr<tt::tt_metal::distributed::MeshBuffer> buf_c_rm;
    tt::tt_metal::distributed::MeshWorkload wl_gu;
    tt::tt_metal::distributed::MeshWorkload wl_dn;
    tt::tt_metal::distributed::MeshCoordinateRange device_range{tt::tt_metal::distributed::MeshCoordinate(0, 0)};
    tt::tt_metal::KernelHandle gu_rd_kernel = 0;
    tt::tt_metal::KernelHandle dn_rd_kernel = 0;
    tt::tt_metal::KernelHandle dn_cp_kernel = 0;
    std::vector<uint16_t> a_host;
    std::vector<uint16_t> c_host;
    std::vector<uint32_t> gu_cargs;
    std::vector<uint32_t> dn_rd_cargs;
    std::vector<uint32_t> dn_cp_cargs;
};

static std::mutex g_tt_wt_mtx;
static std::unordered_map<int64_t, RadTtWeightSlot> g_tt_weights;
static std::unordered_map<int64_t, RadTtMoeSlot> g_tt_moes;
static std::unordered_map<int64_t, std::unique_ptr<RadTtMoeBuilder>> g_tt_moe_builders;
static std::unordered_map<uint64_t, std::unique_ptr<CachedMatmulPlan>> g_tt_mm_plans;
static std::unordered_map<uint64_t, std::unique_ptr<CachedFusedMoePlan>> g_tt_moe_plans;
static int64_t g_tt_next_handle = 1;
static uint64_t g_tt_dram_allocated_dev[8] = {};
static uint64_t g_tt_l1_allocated_dev[8] = {};

static uint64_t rad_tt_plan_key(int dev_id, int m_key, int kt, int nt, bool is_bfp4, bool is_l1, bool fuse_silu, bool compact_rm) {
    uint64_t h = 14695981039346656037ULL;
    auto mix = [&](uint64_t v) {
        h ^= v;
        h *= 1099511628211ULL;
    };
    mix(static_cast<uint64_t>(dev_id));
    mix(static_cast<uint64_t>(m_key));
    mix(static_cast<uint64_t>(kt));
    mix(static_cast<uint64_t>(nt));
    mix(is_bfp4 ? 1ULL : 0ULL);
    mix(is_l1 ? 1ULL : 0ULL);
    mix(fuse_silu ? 1ULL : 0ULL);
    mix(compact_rm ? 1ULL : 0ULL);
    return h;
}

static uint64_t rad_tt_moe_plan_key(int dev_id, int kt_gu, int nt_gu, int topk, int batch, int act_kind, bool is_bfp4) {
    uint64_t h = 14695981039346656037ULL;
    auto mix = [&](uint64_t v) {
        h ^= v;
        h *= 1099511628211ULL;
    };
    mix(static_cast<uint64_t>(dev_id));
    mix(static_cast<uint64_t>(kt_gu));
    mix(static_cast<uint64_t>(nt_gu));
    mix(static_cast<uint64_t>(topk));
    mix(static_cast<uint64_t>(batch));
    mix(static_cast<uint64_t>(act_kind));
    mix(is_bfp4 ? 1ULL : 0ULL);
    return h;
}

static std::string rad_tt_kernel_path(const char* name) {
    const char* root = std::getenv("RAD_TT_KERNEL_DIR");
    std::string dir = (root && root[0]) ? std::string(root) : std::string("kernels/tenstorrent");
    return dir + "/" + name;
}

extern "C" int rad_tt_close_all();
static bool g_tt_atexit_registered = false;

static std::shared_ptr<tt::tt_metal::distributed::MeshDevice> rad_tt_get_device(int dev_id) {
    if (dev_id < 0 || dev_id >= 8) return nullptr;
    std::lock_guard<std::mutex> lk(g_tt_dev_mtx);
    int n_avail = static_cast<int>(tt::tt_metal::GetNumAvailableDevices());
    if (dev_id >= n_avail) return nullptr;
    if (!g_tt_devs[dev_id]) {
        g_tt_devs[dev_id] = tt::tt_metal::distributed::MeshDevice::create_unit_mesh(
            dev_id, DEFAULT_L1_SMALL_SIZE, 256u * 1024u * 1024u, 1);
        g_tt_is_idle[dev_id].store(false, std::memory_order_relaxed);
        g_tt_last_act_ms[dev_id].store(rad_tt_now_ms(), std::memory_order_relaxed);
        rad_tt_start_watchdog();
        if (!g_tt_atexit_registered) {
            g_tt_atexit_registered = true;
            std::atexit([]() { rad_tt_close_all(); });
        }
    }
    return g_tt_devs[dev_id];
}

std::shared_ptr<tt::tt_metal::distributed::MeshDevice> rad_tt_shared_get_device(int dev_id) {
    return rad_tt_get_device(dev_id);
}

void rad_tt_shared_wake_and_touch(int dev_id) {
    int d = rad_tt_clamp_dev(dev_id);
    std::lock_guard<std::mutex> elk(g_tt_exec_mtx[d]);
    rad_tt_ensure_awake_locked(d);
}

void rad_tt_shared_begin_op(int dev_id) {
    int d = rad_tt_clamp_dev(dev_id);
    g_tt_active_ops[d].fetch_add(1, std::memory_order_acq_rel);
    std::lock_guard<std::mutex> elk(g_tt_exec_mtx[d]);
    rad_tt_ensure_awake_locked(d);
}

void rad_tt_shared_end_op(int dev_id) {
    if (dev_id >= 0 && dev_id < 8) {
        g_tt_last_act_ms[dev_id].store(rad_tt_now_ms(), std::memory_order_relaxed);
        g_tt_active_ops[dev_id].fetch_sub(1, std::memory_order_acq_rel);
    }
}

void rad_tt_shared_add_dram_bytes_dev(int dev_id, uint64_t bytes) {
    int d = rad_tt_clamp_dev(dev_id);
    std::lock_guard<std::mutex> lk(g_tt_wt_mtx);
    g_tt_dram_allocated_dev[d] += bytes;
}

void rad_tt_shared_add_l1_bytes_dev(int dev_id, uint64_t bytes) {
    int d = rad_tt_clamp_dev(dev_id);
    std::lock_guard<std::mutex> lk(g_tt_wt_mtx);
    g_tt_l1_allocated_dev[d] += bytes;
}

void rad_tt_shared_sub_dram_bytes_dev(int dev_id, uint64_t bytes) {
    int d = rad_tt_clamp_dev(dev_id);
    std::lock_guard<std::mutex> lk(g_tt_wt_mtx);
    g_tt_dram_allocated_dev[d] = (g_tt_dram_allocated_dev[d] >= bytes) ? (g_tt_dram_allocated_dev[d] - bytes) : 0;
}

void rad_tt_shared_add_dram_bytes(uint64_t bytes) {
    rad_tt_shared_add_dram_bytes_dev(0, bytes);
}

void rad_tt_shared_add_l1_bytes(uint64_t bytes) {
    rad_tt_shared_add_l1_bytes_dev(0, bytes);
}

void rad_tt_shared_sub_dram_bytes(uint64_t bytes) {
    rad_tt_shared_sub_dram_bytes_dev(0, bytes);
}

std::mutex& rad_tt_shared_exec_mutex_dev(int dev_id) {
    return g_tt_exec_mtx[rad_tt_clamp_dev(dev_id)];
}

std::mutex& rad_tt_shared_exec_mutex() {
    return g_tt_exec_mtx[0];
}

static void rad_tt_pack_compact_a_rm(const float* src, int rows, int cols, int kt, std::vector<uint16_t>& out) {
    if (rows == 1) {
        int pad_cols = kt * 32;
        for (int c = 0; c < cols; ++c) {
            out[c] = f32_to_bf16(src[c]);
        }
        for (int c = cols; c < pad_cols; ++c) {
            out[c] = 0u;
        }
        return;
    }
    size_t page_elems = static_cast<size_t>(rows) * 32u;
    for (int tk = 0; tk < kt; ++tk) {
        uint16_t* dst_page = out.data() + static_cast<size_t>(tk) * page_elems;
        int c0 = tk * 32;
        for (int r = 0; r < rows; ++r) {
            const float* srow = src + static_cast<size_t>(r) * cols;
            uint16_t* drow = dst_page + static_cast<size_t>(r) * 32u;
            for (int c = 0; c < 32; ++c) {
                int gc = c0 + c;
                drow[c] = (gc < cols) ? f32_to_bf16(srow[gc]) : 0u;
            }
        }
    }
}

static void rad_tt_unpack_compact_c_rm(const std::vector<uint16_t>& src, float* dst, int rows, int cols, int nt) {
    if (rows == 1) {
        for (int c = 0; c < cols; ++c) {
            dst[c] = bf16_to_f32(src[c]);
        }
        return;
    }
    size_t page_elems = static_cast<size_t>(rows) * 32u;
    for (int tn = 0; tn < nt; ++tn) {
        const uint16_t* spage = src.data() + static_cast<size_t>(tn) * page_elems;
        int c0 = tn * 32;
        int c_lim = std::min(32, cols - c0);
        for (int r = 0; r < rows; ++r) {
            const uint16_t* srow = spage + static_cast<size_t>(r) * 32u;
            float* drow = dst + static_cast<size_t>(r) * cols + c0;
            for (int c = 0; c < c_lim; ++c) {
                drow[c] = bf16_to_f32(srow[c]);
            }
        }
    }
}

static void rad_tt_tilize_bf16_into(const float* src, int rows, int cols, int mt, int nt, std::vector<uint16_t>& out) {
    if (rows == 1 && mt == 1) {
        for (int tc = 0; tc < nt; ++tc) {
            uint16_t* dst = out.data() + static_cast<size_t>(tc) * 1024u;
            int base_c = tc * 32;
            for (int c = 0; c < 16; ++c) {
                int gc0 = base_c + c;
                int gc1 = base_c + 16 + c;
                dst[c] = (gc0 < cols) ? f32_to_bf16(src[gc0]) : 0u;
                dst[256 + c] = (gc1 < cols) ? f32_to_bf16(src[gc1]) : 0u;
            }
        }
        return;
    }
    std::fill(out.begin(), out.end(), 0u);
    for (int tr = 0; tr < mt; ++tr) {
        for (int tc = 0; tc < nt; ++tc) {
            uint16_t* dst = out.data() + (static_cast<size_t>(tr) * nt + tc) * 1024u;
            for (int f = 0; f < 4; ++f) {
                int fr = (f / 2) * 16;
                int fc = (f % 2) * 16;
                for (int r = 0; r < 16; ++r) {
                    int gr = tr * 32 + fr + r;
                    if (gr >= rows) continue;
                    const float* srow = src + static_cast<size_t>(gr) * cols;
                    uint16_t* drow = dst + f * 256 + r * 16;
                    for (int c = 0; c < 16; ++c) {
                        int gc = tc * 32 + fc + c;
                        if (gc < cols) drow[c] = f32_to_bf16(srow[gc]);
                    }
                }
            }
        }
    }
}

static void rad_tt_untilize_bf16(const std::vector<uint16_t>& src, float* dst, int rows, int cols, int nt) {
    if (rows == 1) {
        for (int tc = 0; tc < nt; ++tc) {
            const uint16_t* tile = src.data() + static_cast<size_t>(tc) * 1024u;
            int base_c = tc * 32;
            for (int c = 0; c < 16; ++c) {
                int gc0 = base_c + c;
                int gc1 = base_c + 16 + c;
                if (gc0 < cols) dst[gc0] = bf16_to_f32(tile[c]);
                if (gc1 < cols) dst[gc1] = bf16_to_f32(tile[256 + c]);
            }
        }
        return;
    }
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
                    float* drow = dst + static_cast<size_t>(gr) * cols;
                    const uint16_t* srow = tile + f * 256 + r * 16;
                    for (int c = 0; c < 16; ++c) {
                        int gc = tc * 32 + fc + c;
                        if (gc < cols) drow[gc] = bf16_to_f32(srow[c]);
                    }
                }
            }
        }
    }
}

static CachedMatmulPlan* rad_tt_get_matmul_plan(
    const std::shared_ptr<tt::tt_metal::distributed::MeshDevice>& dev,
    int dev_id,
    const std::shared_ptr<tt::tt_metal::distributed::MeshBuffer>& sample_b,
    int m_rows,
    int mt,
    int kt,
    int nt,
    bool is_bfp4,
    bool is_l1,
    bool fuse_silu
) {
    using namespace tt::tt_metal;
    bool compact_rm = (m_rows <= 32);
    int m_key = compact_rm ? m_rows : mt;
    uint64_t key = rad_tt_plan_key(dev_id, m_key, kt, nt, is_bfp4, is_l1, fuse_silu, compact_rm);
    auto it = g_tt_mm_plans.find(key);
    if (it != g_tt_mm_plans.end()) {
        return it->second.get();
    }

    auto plan = std::make_unique<CachedMatmulPlan>();
    plan->dev_id = dev_id;
    plan->m_rows = m_rows;
    plan->mt = mt;
    plan->kt = kt;
    plan->nt = nt;
    plan->is_bfp4 = is_bfp4;
    plan->is_l1 = is_l1;
    plan->fuse_silu = fuse_silu;
    plan->compact_rm = compact_rm;
    plan->device_range = distributed::MeshCoordinateRange(dev->shape());

    uint32_t bf16_tile_bytes = 2048u;
    uint32_t b_tile_bytes = is_bfp4 ? 576u : 1088u;
    tt::DataFormat b_df = is_bfp4 ? tt::DataFormat::Bfp4_b : tt::DataFormat::Bfp8_b;

    auto core_grid = dev->compute_with_storage_grid_size();
    uint32_t sub_h = 1u;
    uint32_t sub_w = 1u;
    uint32_t block_k = 4u;
    uint32_t cache_a = 0u;
    uint32_t total_work = 0u;

    if (compact_rm) {
        uint32_t rm_page_bytes = static_cast<uint32_t>(m_rows) * 64u;
        distributed::DeviceLocalBufferConfig dram_rm{.page_size = rm_page_bytes, .buffer_type = BufferType::DRAM};
        plan->buf_a = distributed::MeshBuffer::create(
            distributed::ReplicatedBufferConfig{.size = static_cast<uint64_t>(kt) * rm_page_bytes}, dram_rm, dev.get());
        plan->buf_c = distributed::MeshBuffer::create(
            distributed::ReplicatedBufferConfig{.size = static_cast<uint64_t>(nt) * rm_page_bytes}, dram_rm, dev.get());
        plan->a_host.assign(static_cast<size_t>(kt) * static_cast<size_t>(m_rows) * 32u, 0u);
        plan->c_host.assign(static_cast<size_t>(nt) * static_cast<size_t>(m_rows) * 32u, 0u);

        total_work = static_cast<uint32_t>(nt);
        uint32_t ncores_est = static_cast<uint32_t>(core_grid.x * core_grid.y);
        uint32_t per_core_est = (total_work + ncores_est - 1u) / ncores_est;
        sub_w = (per_core_est >= 8u) ? 8u : ((per_core_est >= 4u) ? 4u : ((per_core_est >= 2u) ? 2u : 1u));
        block_k = (is_bfp4 && kt >= 16) ? 16u : ((kt >= 8) ? 8u : static_cast<uint32_t>(kt));
        cache_a = (kt <= 128) ? 1u : 0u;
    } else {
        distributed::DeviceLocalBufferConfig dram_bf16{.page_size = bf16_tile_bytes, .buffer_type = BufferType::DRAM};
        plan->buf_a = distributed::MeshBuffer::create(
            distributed::ReplicatedBufferConfig{.size = static_cast<uint64_t>(mt) * kt * bf16_tile_bytes}, dram_bf16, dev.get());
        plan->buf_c = distributed::MeshBuffer::create(
            distributed::ReplicatedBufferConfig{.size = static_cast<uint64_t>(mt) * nt * bf16_tile_bytes}, dram_bf16, dev.get());
        plan->a_host.assign(static_cast<size_t>(mt) * kt * 1024u, 0u);
        plan->c_host.assign(static_cast<size_t>(mt) * nt * 1024u, 0u);

        sub_h = static_cast<uint32_t>(std::min(mt, 4));
        sub_w = (nt >= 2 && sub_h * 2u <= 8u) ? 2u : 1u;
        block_k = (is_bfp4 && kt >= 8) ? 8u : ((kt >= 4) ? 4u : static_cast<uint32_t>(kt));
        uint32_t nb_m = (static_cast<uint32_t>(mt) + sub_h - 1u) / sub_h;
        uint32_t nb_n = (static_cast<uint32_t>(nt) + sub_w - 1u) / sub_w;
        total_work = nb_m * nb_n;
    }

    Program prog = CreateProgram(*dev);
    auto [num_cores, all_cores, core_group_1, core_group_2, work_per_core1, work_per_core2] =
        split_work_to_cores(core_grid, total_work);
    (void)num_cores;

    uint32_t cb0_tiles = compact_rm ? (cache_a ? static_cast<uint32_t>(kt) : (2u * block_k)) : (2u * sub_h * block_k);
    uint32_t cb1_tiles = 2u * block_k * sub_w;
    uint32_t cb16_tiles = 2u * sub_h * sub_w;

    CreateCircularBuffer(prog, all_cores, CircularBufferConfig(cb0_tiles * bf16_tile_bytes, {{tt::CBIndex::c_0, tt::DataFormat::Float16_b}}).set_page_size(tt::CBIndex::c_0, bf16_tile_bytes));
    CreateCircularBuffer(prog, all_cores, CircularBufferConfig(cb1_tiles * b_tile_bytes, {{tt::CBIndex::c_1, b_df}}).set_page_size(tt::CBIndex::c_1, b_tile_bytes));
    CreateCircularBuffer(prog, all_cores, CircularBufferConfig(cb16_tiles * bf16_tile_bytes, {{tt::CBIndex::c_16, tt::DataFormat::Float16_b}}).set_page_size(tt::CBIndex::c_16, bf16_tile_bytes));
    if (compact_rm) {
        uint32_t rm_page_bytes = static_cast<uint32_t>(m_rows) * 64u;
        uint32_t a_rm_bytes = block_k * rm_page_bytes;
        uint32_t c_rm_bytes = sub_w * rm_page_bytes;
        CreateCircularBuffer(prog, all_cores, CircularBufferConfig(a_rm_bytes, {{tt::CBIndex::c_2, tt::DataFormat::Float16_b}}).set_page_size(tt::CBIndex::c_2, rm_page_bytes));
        CreateCircularBuffer(prog, all_cores, CircularBufferConfig(c_rm_bytes, {{tt::CBIndex::c_17, tt::DataFormat::Float16_b}}).set_page_size(tt::CBIndex::c_17, rm_page_bytes));
    }

    std::vector<uint32_t> rd_ct_args = {static_cast<uint32_t>(compact_rm ? 1 : 0), b_tile_bytes};
    TensorAccessorArgs(*plan->buf_a).append_to(rd_ct_args);
    TensorAccessorArgs(*sample_b).append_to(rd_ct_args);
    auto rd = CreateKernel(
        prog,
        rad_tt_kernel_path("reader_mm_opt_bh.cpp"),
        all_cores,
        DataMovementConfig{.processor = DataMovementProcessor::RISCV_0, .noc = NOC::NOC_0, .compile_args = rd_ct_args});
    plan->rd_kernel = rd;

    std::vector<uint32_t> wr_ct_args = {static_cast<uint32_t>(compact_rm ? 1 : 0)};
    TensorAccessorArgs(*plan->buf_c).append_to(wr_ct_args);
    auto wr = CreateKernel(
        prog,
        rad_tt_kernel_path("writer_mm_opt_bh.cpp"),
        all_cores,
        DataMovementConfig{.processor = DataMovementProcessor::RISCV_1, .noc = NOC::NOC_1, .compile_args = wr_ct_args});

    auto cp = CreateKernel(
        prog,
        rad_tt_kernel_path("compute_mm_opt_bh.cpp"),
        all_cores,
        ComputeConfig{.math_fidelity = is_bfp4 ? MathFidelity::LoFi : MathFidelity::HiFi2, .compile_args = {static_cast<uint32_t>(fuse_silu ? 1 : 0), static_cast<uint32_t>(compact_rm ? 1 : 0)}});

    uint32_t a_addr = static_cast<uint32_t>(plan->buf_a->address());
    uint32_t b_addr = static_cast<uint32_t>(sample_b->address());
    uint32_t c_addr = static_cast<uint32_t>(plan->buf_c->address());
    SetCommonRuntimeArgs(prog, rd, {b_addr, 0u, static_cast<uint32_t>(nt)});

    uint32_t work_offset = 0;
    auto work_groups = {std::make_pair(core_group_1, work_per_core1), std::make_pair(core_group_2, work_per_core2)};
    for (const auto& [ranges, work_per_core] : work_groups) {
        if (work_per_core == 0) continue;
        for (const auto& range : ranges.ranges()) {
            for (const auto& core : range) {
                SetRuntimeArgs(prog, rd, core, {a_addr, static_cast<uint32_t>(m_rows), static_cast<uint32_t>(mt), static_cast<uint32_t>(kt), static_cast<uint32_t>(nt), work_offset, work_per_core, sub_h, sub_w, block_k, cache_a});
                SetRuntimeArgs(prog, wr, core, {c_addr, static_cast<uint32_t>(m_rows), static_cast<uint32_t>(mt), static_cast<uint32_t>(nt), work_offset, work_per_core, sub_h, sub_w});
                SetRuntimeArgs(prog, cp, core, {static_cast<uint32_t>(mt), static_cast<uint32_t>(kt), static_cast<uint32_t>(nt), work_offset, work_per_core, sub_h, sub_w, block_k, cache_a});
                work_offset += work_per_core;
            }
        }
    }

    plan->workload.add_program(plan->device_range, std::move(prog));
    CachedMatmulPlan* ptr = plan.get();
    g_tt_mm_plans[key] = std::move(plan);
    return ptr;
}

static CachedFusedMoePlan* rad_tt_get_fused_moe_plan(
    const std::shared_ptr<tt::tt_metal::distributed::MeshDevice>& dev,
    int dev_id,
    const std::shared_ptr<tt::tt_metal::distributed::MeshBuffer>& gate_buf,
    const std::shared_ptr<tt::tt_metal::distributed::MeshBuffer>& up_buf,
    const std::shared_ptr<tt::tt_metal::distributed::MeshBuffer>& down_buf,
    int kt_gu,
    int nt_gu,
    int topk,
    int batch,
    int act_kind,
    bool is_bfp4
) {
    using namespace tt::tt_metal;
    uint64_t key = rad_tt_moe_plan_key(dev_id, kt_gu, nt_gu, topk, batch, act_kind, is_bfp4);
    auto it = g_tt_moe_plans.find(key);
    if (it != g_tt_moe_plans.end()) {
        return it->second.get();
    }

    auto plan = std::make_unique<CachedFusedMoePlan>();
    plan->dev_id = dev_id;
    plan->kt_gu = kt_gu;
    plan->nt_gu = nt_gu;
    plan->kt_dn = nt_gu;
    plan->nt_dn = kt_gu;
    plan->topk = topk;
    plan->batch = batch;
    plan->act_kind = act_kind;
    plan->is_bfp4 = is_bfp4;
    plan->device_range = distributed::MeshCoordinateRange(dev->shape());

    uint32_t bf16_tile_bytes = 2048u;
    uint32_t b_tile_bytes = is_bfp4 ? 576u : 1088u;
    tt::DataFormat b_df = is_bfp4 ? tt::DataFormat::Bfp4_b : tt::DataFormat::Bfp8_b;
    uint32_t rm_page_bytes = 64u;

    uint32_t a_pages = static_cast<uint32_t>(batch * kt_gu);
    uint32_t act_tiles = static_cast<uint32_t>(batch * topk * nt_gu);
    uint32_t c_pages = static_cast<uint32_t>(batch * kt_gu);

    distributed::DeviceLocalBufferConfig dram_rm{.page_size = rm_page_bytes, .buffer_type = BufferType::DRAM};
    distributed::DeviceLocalBufferConfig dram_tile{.page_size = bf16_tile_bytes, .buffer_type = BufferType::DRAM};
    plan->buf_a_rm = distributed::MeshBuffer::create(distributed::ReplicatedBufferConfig{.size = static_cast<uint64_t>(a_pages) * rm_page_bytes}, dram_rm, dev.get());
    plan->buf_act = distributed::MeshBuffer::create(distributed::ReplicatedBufferConfig{.size = static_cast<uint64_t>(act_tiles) * bf16_tile_bytes}, dram_tile, dev.get());
    plan->buf_c_rm = distributed::MeshBuffer::create(distributed::ReplicatedBufferConfig{.size = static_cast<uint64_t>(c_pages) * rm_page_bytes}, dram_rm, dev.get());
    plan->a_host.assign(static_cast<size_t>(a_pages) * 32u, 0u);
    plan->c_host.assign(static_cast<size_t>(c_pages) * 32u, 0u);
    plan->gu_cargs.assign(2u + static_cast<size_t>(batch * topk), 0u);
    plan->dn_rd_cargs.assign(1u + static_cast<size_t>(batch * topk), 0u);
    plan->dn_cp_cargs.assign(static_cast<size_t>(batch * topk), 0u);

    auto core_grid = dev->compute_with_storage_grid_size();
    uint32_t bk_gu = (kt_gu >= 4) ? 4u : static_cast<uint32_t>(kt_gu);
    uint32_t bk_dn = (nt_gu >= 4) ? 4u : static_cast<uint32_t>(nt_gu);

    {
        Program prog = CreateProgram(*dev);
        auto [nc, all_cores, cg1, cg2, w1, w2] = split_work_to_cores(core_grid, act_tiles);
        (void)nc;
        CreateCircularBuffer(prog, all_cores, CircularBufferConfig(2u * bk_gu * bf16_tile_bytes, {{tt::CBIndex::c_0, tt::DataFormat::Float16_b}}).set_page_size(tt::CBIndex::c_0, bf16_tile_bytes));
        CreateCircularBuffer(prog, all_cores, CircularBufferConfig(2u * bk_gu * b_tile_bytes, {{tt::CBIndex::c_1, b_df}}).set_page_size(tt::CBIndex::c_1, b_tile_bytes));
        CreateCircularBuffer(prog, all_cores, CircularBufferConfig(2u * bk_gu * b_tile_bytes, {{tt::CBIndex::c_2, b_df}}).set_page_size(tt::CBIndex::c_2, b_tile_bytes));
        CreateCircularBuffer(prog, all_cores, CircularBufferConfig(static_cast<uint32_t>(kt_gu) * rm_page_bytes, {{tt::CBIndex::c_3, tt::DataFormat::Float16_b}}).set_page_size(tt::CBIndex::c_3, rm_page_bytes));
        CreateCircularBuffer(prog, all_cores, CircularBufferConfig(2u * bf16_tile_bytes, {{tt::CBIndex::c_16, tt::DataFormat::Float16_b}}).set_page_size(tt::CBIndex::c_16, bf16_tile_bytes));

        std::vector<uint32_t> rd_ct = {b_tile_bytes};
        TensorAccessorArgs(*plan->buf_a_rm).append_to(rd_ct);
        TensorAccessorArgs(*gate_buf).append_to(rd_ct);
        TensorAccessorArgs(*up_buf).append_to(rd_ct);
        auto rd = CreateKernel(prog, rad_tt_kernel_path("reader_moe_gu_bh.cpp"), all_cores,
            DataMovementConfig{.processor = DataMovementProcessor::RISCV_0, .noc = NOC::NOC_0, .compile_args = rd_ct});
        plan->gu_rd_kernel = rd;

        std::vector<uint32_t> wr_ct;
        TensorAccessorArgs(*plan->buf_act).append_to(wr_ct);
        auto wr = CreateKernel(prog, rad_tt_kernel_path("writer_dram_interleaved_bh.cpp"), all_cores,
            DataMovementConfig{.processor = DataMovementProcessor::RISCV_1, .noc = NOC::NOC_1, .compile_args = wr_ct});

        auto cp = CreateKernel(prog, rad_tt_kernel_path("compute_moe_gu_bh.cpp"), all_cores,
            ComputeConfig{.math_fidelity = is_bfp4 ? MathFidelity::LoFi : MathFidelity::HiFi2, .fp32_dest_acc_en = false, .compile_args = {static_cast<uint32_t>(act_kind)}});

        plan->gu_cargs[0] = static_cast<uint32_t>(gate_buf->address());
        plan->gu_cargs[1] = static_cast<uint32_t>(up_buf->address());
        SetCommonRuntimeArgs(prog, rd, plan->gu_cargs);

        uint32_t a_addr = static_cast<uint32_t>(plan->buf_a_rm->address());
        uint32_t act_addr = static_cast<uint32_t>(plan->buf_act->address());
        uint32_t off = 0;
        for (const auto& [ranges, wpc] : {std::make_pair(cg1, w1), std::make_pair(cg2, w2)}) {
            if (wpc == 0) continue;
            for (const auto& r : ranges.ranges()) {
                for (const auto& core : r) {
                    SetRuntimeArgs(prog, rd, core, {a_addr, static_cast<uint32_t>(kt_gu), static_cast<uint32_t>(nt_gu), static_cast<uint32_t>(topk), static_cast<uint32_t>(batch), off, wpc, bk_gu});
                    SetRuntimeArgs(prog, wr, core, {act_addr, wpc, off});
                    SetRuntimeArgs(prog, cp, core, {wpc, static_cast<uint32_t>(kt_gu), bk_gu});
                    off += wpc;
                }
            }
        }
        plan->wl_gu.add_program(plan->device_range, std::move(prog));
    }

    {
        Program prog = CreateProgram(*dev);
        auto [nc, all_cores, cg1, cg2, w1, w2] = split_work_to_cores(core_grid, c_pages);
        (void)nc;
        CreateCircularBuffer(prog, all_cores, CircularBufferConfig(2u * bk_dn * bf16_tile_bytes, {{tt::CBIndex::c_0, tt::DataFormat::Float16_b}}).set_page_size(tt::CBIndex::c_0, bf16_tile_bytes));
        CreateCircularBuffer(prog, all_cores, CircularBufferConfig(2u * bk_dn * b_tile_bytes, {{tt::CBIndex::c_1, b_df}}).set_page_size(tt::CBIndex::c_1, b_tile_bytes));
        CreateCircularBuffer(prog, all_cores, CircularBufferConfig(2u * bf16_tile_bytes, {{tt::CBIndex::c_16, tt::DataFormat::Float16_b}}).set_page_size(tt::CBIndex::c_16, bf16_tile_bytes));
        CreateCircularBuffer(prog, all_cores, CircularBufferConfig(rm_page_bytes, {{tt::CBIndex::c_17, tt::DataFormat::Float16_b}}).set_page_size(tt::CBIndex::c_17, rm_page_bytes));

        std::vector<uint32_t> rd_ct = {b_tile_bytes};
        TensorAccessorArgs(*plan->buf_act).append_to(rd_ct);
        TensorAccessorArgs(*down_buf).append_to(rd_ct);
        auto rd = CreateKernel(prog, rad_tt_kernel_path("reader_moe_dn_bh.cpp"), all_cores,
            DataMovementConfig{.processor = DataMovementProcessor::RISCV_0, .noc = NOC::NOC_0, .compile_args = rd_ct});
        plan->dn_rd_kernel = rd;

        std::vector<uint32_t> wr_ct;
        TensorAccessorArgs(*plan->buf_c_rm).append_to(wr_ct);
        auto wr = CreateKernel(prog, rad_tt_kernel_path("writer_moe_dn_bh.cpp"), all_cores,
            DataMovementConfig{.processor = DataMovementProcessor::RISCV_1, .noc = NOC::NOC_1, .compile_args = wr_ct});

        auto cp = CreateKernel(prog, rad_tt_kernel_path("compute_moe_dn_bh.cpp"), all_cores,
            ComputeConfig{.math_fidelity = is_bfp4 ? MathFidelity::LoFi : MathFidelity::HiFi2, .fp32_dest_acc_en = false});
        plan->dn_cp_kernel = cp;

        plan->dn_rd_cargs[0] = static_cast<uint32_t>(down_buf->address());
        SetCommonRuntimeArgs(prog, rd, plan->dn_rd_cargs);
        SetCommonRuntimeArgs(prog, cp, plan->dn_cp_cargs);

        uint32_t act_addr = static_cast<uint32_t>(plan->buf_act->address());
        uint32_t c_addr = static_cast<uint32_t>(plan->buf_c_rm->address());
        uint32_t off = 0;
        for (const auto& [ranges, wpc] : {std::make_pair(cg1, w1), std::make_pair(cg2, w2)}) {
            if (wpc == 0) continue;
            for (const auto& r : ranges.ranges()) {
                for (const auto& core : r) {
                    SetRuntimeArgs(prog, rd, core, {act_addr, static_cast<uint32_t>(nt_gu), static_cast<uint32_t>(kt_gu), static_cast<uint32_t>(topk), static_cast<uint32_t>(batch), off, wpc, bk_dn});
                    SetRuntimeArgs(prog, wr, core, {c_addr, wpc, off});
                    SetRuntimeArgs(prog, cp, core, {static_cast<uint32_t>(nt_gu), static_cast<uint32_t>(kt_gu), static_cast<uint32_t>(topk), static_cast<uint32_t>(batch), off, wpc, bk_dn});
                    off += wpc;
                }
            }
        }
        plan->wl_dn.add_program(plan->device_range, std::move(prog));
    }

    CachedFusedMoePlan* ptr = plan.get();
    g_tt_moe_plans[key] = std::move(plan);
    return ptr;
}

static int rad_tt_matmul_buf_metalium_ext(
    const std::shared_ptr<tt::tt_metal::distributed::MeshDevice>& dev,
    int dev_id,
    const float* a,
    const std::shared_ptr<tt::tt_metal::distributed::MeshBuffer>& buf_b,
    float* c,
    int m,
    int k,
    int n,
    int fuse_silu,
    bool is_bfp4,
    bool is_l1,
    uint32_t b_tile_offset,
    uint32_t nt_stride
) {
    using namespace tt::tt_metal;
    try {
    int ld = rad_tt_clamp_dev(dev_id);
    std::lock_guard<std::mutex> elk(g_tt_exec_mtx[ld]);
    rad_tt_ensure_awake_locked(ld);
    int mt = (m + 31) / 32;
    int kt = (k + 31) / 32;
    int nt = (n + 31) / 32;
    uint32_t eff_nt_stride = nt_stride > 0 ? nt_stride : static_cast<uint32_t>(nt);
    CachedMatmulPlan* plan = rad_tt_get_matmul_plan(dev, dev_id, buf_b, m, mt, kt, nt, is_bfp4, is_l1, fuse_silu != 0);
    if (plan->compact_rm) {
        rad_tt_pack_compact_a_rm(a, m, k, kt, plan->a_host);
    } else {
        rad_tt_tilize_bf16_into(a, m, k, mt, kt, plan->a_host);
    }

    uint32_t b_addr = static_cast<uint32_t>(buf_b->address());
    Program& prog = plan->workload.get_programs().at(plan->device_range);
    auto& cargs = GetCommonRuntimeArgs(prog, plan->rd_kernel);
    cargs[0] = b_addr;
    cargs[1] = b_tile_offset;
    cargs[2] = eff_nt_stride;

    auto& cq = dev->mesh_command_queue(0);
    distributed::EnqueueWriteMeshBuffer(cq, plan->buf_a, plan->a_host, false);
    distributed::EnqueueMeshWorkload(cq, plan->workload, false);
    distributed::EnqueueReadMeshBuffer(cq, plan->c_host, plan->buf_c, true);
    if (plan->compact_rm) {
        rad_tt_unpack_compact_c_rm(plan->c_host, c, m, n, nt);
    } else {
        rad_tt_untilize_bf16(plan->c_host, c, m, n, nt);
    }
    g_tt_last_act_ms[dev_id].store(rad_tt_now_ms(), std::memory_order_relaxed);
    return 0;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "rad-tt EXCEPTION in matmul(m=%d,k=%d,n=%d,l1=%d): %s\n", m, k, n, is_l1 ? 1 : 0, e.what());
        std::fflush(stderr);
        return -1;
    }
}

static int rad_tt_matmul_buf_metalium(
    const std::shared_ptr<tt::tt_metal::distributed::MeshDevice>& dev,
    const float* a,
    const std::shared_ptr<tt::tt_metal::distributed::MeshBuffer>& buf_b,
    float* c,
    int m,
    int k,
    int n,
    int fuse_silu,
    bool is_bfp4
) {
    return rad_tt_matmul_buf_metalium_ext(dev, 0, a, buf_b, c, m, k, n, fuse_silu, is_bfp4, false, 0u, 0u);
}

static int rad_tt_matmul_tiled_metalium(
    const std::shared_ptr<tt::tt_metal::distributed::MeshDevice>& dev,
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
    (void)l1_sharded;
    int kt = (k + 31) / 32;
    int nt = (n + 31) / 32;
    uint32_t b_tile_bytes = is_bfp4 ? 576u : 1088u;
    uint64_t b_bytes = static_cast<uint64_t>(kt) * nt * b_tile_bytes;
    distributed::DeviceLocalBufferConfig dram_b{.page_size = b_tile_bytes, .buffer_type = BufferType::DRAM};
    distributed::ReplicatedBufferConfig cfg_b{.size = b_bytes};
    auto buf_b = distributed::MeshBuffer::create(cfg_b, dram_b, dev.get());
    std::vector<uint32_t> b_words((b_bytes + 3u) / 4u, 0u);
    std::memcpy(b_words.data(), b_tiles, b_bytes);
    auto& cq = dev->mesh_command_queue(0);
    distributed::EnqueueWriteMeshBuffer(cq, buf_b, b_words, false);
    return rad_tt_matmul_buf_metalium(dev, a, buf_b, c, m, k, n, fuse_silu, is_bfp4);
}

static void rad_tt_pack_transposed_q8_matrix(
    const uint8_t* q8_rows,
    int n_out,
    int n_in,
    bool is_bfp4,
    uint32_t* dst_words
) {
    int kt = (n_in + 31) / 32;
    int nt = (n_out + 31) / 32;
    size_t tile_words = is_bfp4 ? 144u : 272u;
    int nblk = n_in / 32;
    size_t row_bytes = static_cast<size_t>(nblk) * 34u;
    unsigned n_thr = std::thread::hardware_concurrency();
    if (n_thr == 0) n_thr = 4;
    if (n_thr > 16) n_thr = 16;
    if (static_cast<int>(n_thr) > kt) n_thr = static_cast<unsigned>(kt > 0 ? kt : 1);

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
                        const uint8_t* blk = q8_rows + static_cast<size_t>(out_r) * row_bytes + static_cast<size_t>(tk) * 34u;
                        uint16_t dh = static_cast<uint16_t>(blk[0]) | (static_cast<uint16_t>(blk[1]) << 8);
                        float d = f16_to_f32(dh);
                        const int8_t* qs = reinterpret_cast<const int8_t*>(blk + 2);
                        for (int r = 0; r < 16; ++r) {
                            int in_c = tk * 32 + fr + r;
                            if (in_c < n_in) {
                                fdst[r * 16 + c] = d * static_cast<float>(qs[fr + r]);
                            }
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

    if (n_thr <= 1) {
        worker(0, kt);
    } else {
        std::vector<std::thread> threads;
        threads.reserve(n_thr);
        int per = (kt + static_cast<int>(n_thr) - 1) / static_cast<int>(n_thr);
        for (unsigned t = 0; t < n_thr; ++t) {
            int tk0 = static_cast<int>(t) * per;
            int tk1 = std::min(kt, tk0 + per);
            if (tk0 < tk1) threads.emplace_back(worker, tk0, tk1);
        }
        for (auto& th : threads) th.join();
    }
}

static void rad_tt_pack_transposed_f32_matrix(
    const float* w_rows,
    int n_out,
    int n_in,
    bool is_bfp4,
    uint32_t* dst_words
) {
    int kt = (n_in + 31) / 32;
    int nt = (n_out + 31) / 32;
    size_t tile_words = is_bfp4 ? 144u : 272u;
    unsigned n_thr = std::thread::hardware_concurrency();
    if (n_thr == 0) n_thr = 4;
    if (n_thr > 16) n_thr = 16;
    if (static_cast<int>(n_thr) > kt) n_thr = static_cast<unsigned>(kt > 0 ? kt : 1);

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
                        const float* row = w_rows + static_cast<size_t>(out_r) * n_in;
                        for (int r = 0; r < 16; ++r) {
                            int in_c = tk * 32 + fr + r;
                            if (in_c < n_in) fdst[r * 16 + c] = row[in_c];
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

    if (n_thr <= 1) {
        worker(0, kt);
    } else {
        std::vector<std::thread> threads;
        threads.reserve(n_thr);
        int per = (kt + static_cast<int>(n_thr) - 1) / static_cast<int>(n_thr);
        for (unsigned t = 0; t < n_thr; ++t) {
            int tk0 = static_cast<int>(t) * per;
            int tk1 = std::min(kt, tk0 + per);
            if (tk0 < tk1) threads.emplace_back(worker, tk0, tk1);
        }
        for (auto& th : threads) th.join();
    }
}

static void rad_tt_pack_transposed_bf16_matrix(
    const uint16_t* w_rows,
    int n_out,
    int n_in,
    bool is_bfp4,
    uint32_t* dst_words
) {
    int kt = (n_in + 31) / 32;
    int nt = (n_out + 31) / 32;
    size_t tile_words = is_bfp4 ? 144u : 272u;
    unsigned n_thr = std::thread::hardware_concurrency();
    if (n_thr == 0) n_thr = 4;
    if (n_thr > 16) n_thr = 16;
    if (static_cast<int>(n_thr) > kt) n_thr = static_cast<unsigned>(kt > 0 ? kt : 1);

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
                        const uint16_t* row = w_rows + static_cast<size_t>(out_r) * n_in;
                        for (int r = 0; r < 16; ++r) {
                            int in_c = tk * 32 + fr + r;
                            if (in_c < n_in) fdst[r * 16 + c] = bf16_to_f32(row[in_c]);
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

    if (n_thr <= 1) {
        worker(0, kt);
    } else {
        std::vector<std::thread> threads;
        threads.reserve(n_thr);
        int per = (kt + static_cast<int>(n_thr) - 1) / static_cast<int>(n_thr);
        for (unsigned t = 0; t < n_thr; ++t) {
            int tk0 = static_cast<int>(t) * per;
            int tk1 = std::min(kt, tk0 + per);
            if (tk0 < tk1) threads.emplace_back(worker, tk0, tk1);
        }
        for (auto& th : threads) th.join();
    }
}

template <typename T, typename = void>
struct rad_tt_has_get_devices : std::false_type {};
template <typename T>
struct rad_tt_has_get_devices<T, std::void_t<decltype(std::declval<T&>().get_devices())>> : std::true_type {};

template <typename T, typename = void>
struct rad_tt_has_active_eth_cores : std::false_type {};
template <typename T>
struct rad_tt_has_active_eth_cores<T, std::void_t<decltype(std::declval<T&>().get_active_ethernet_cores(true))>> : std::true_type {};

static std::shared_ptr<tt::tt_metal::distributed::MeshDevice> rad_tt_get_mesh_1x2() {
    std::lock_guard<std::mutex> lk(g_tt_dev_mtx);
    return g_tt_mesh_1x2;
}

static bool rad_tt_build_fabric_workloads_locked(const std::shared_ptr<tt::tt_metal::distributed::MeshDevice>& mesh) {
    using namespace tt::tt_metal;
    if (!mesh || !g_tt_fabric_area) return false;
#if defined(RAD_TT_HAS_FABRIC_API) && !defined(_WIN32)
    auto grid = mesh->compute_with_storage_grid_size();
    CoreRange all_cores({0, 0}, {grid.x - 1, grid.y - 1});
    const uint32_t n_lanes = g_tt_fabric_active_lanes;

    std::string k_rd = rad_tt_kernel_path("bh_ccl/bh_ccl_allreduce_l1_reader.cpp");
    std::string k_sn = rad_tt_kernel_path("bh_ccl/bh_ccl_allreduce_l1_sender.cpp");
    std::string k_cp = rad_tt_kernel_path("bh_ccl/bh_ccl_allreduce_l1_compute.cpp");
    if (access(k_rd.c_str(), R_OK) == 0 && access(k_sn.c_str(), R_OK) == 0 && access(k_cp.c_str(), R_OK) == 0) {
        try {
            const uint32_t line_cores = std::min<uint32_t>(static_cast<uint32_t>(grid.x * grid.y), 16u);
            g_tt_fabric_l1_line_cores = line_cores;
            const uint32_t tile_bytes = 2048u;
            distributed::DeviceLocalBufferConfig l1_tile_cfg{.page_size = tile_bytes, .buffer_type = BufferType::L1};
            g_tt_fabric_l1_in = distributed::MeshBuffer::create(
                distributed::ReplicatedBufferConfig{.size = static_cast<uint64_t>(line_cores) * tile_bytes}, l1_tile_cfg, mesh.get());
            g_tt_fabric_l1_out = distributed::MeshBuffer::create(
                distributed::ReplicatedBufferConfig{.size = static_cast<uint64_t>(line_cores) * tile_bytes}, l1_tile_cfg, mesh.get());

            Program prog = CreateProgram(*mesh);
            CreateCircularBuffer(prog, all_cores, CircularBufferConfig(tile_bytes, {{tt::CBIndex::c_0, tt::DataFormat::Float16_b}}).set_page_size(tt::CBIndex::c_0, tile_bytes));
            CreateCircularBuffer(prog, all_cores, CircularBufferConfig(tile_bytes, {{tt::CBIndex::c_1, tt::DataFormat::Float16_b}}).set_page_size(tt::CBIndex::c_1, tile_bytes));
            const uint32_t seat_bytes = g_tt_fabric_header_bytes + g_tt_fabric_packet_bytes;
            const uint32_t seats = 4u;
            CreateCircularBuffer(prog, all_cores, CircularBufferConfig(seats * seat_bytes, {{tt::CBIndex::c_2, tt::DataFormat::UInt32}}).set_page_size(tt::CBIndex::c_2, seat_bytes));

            auto rd = CreateKernel(prog, k_rd, all_cores, DataMovementConfig{.processor = DataMovementProcessor::RISCV_0, .noc = NOC::NOC_0});
            auto sn = CreateKernel(prog, k_sn, all_cores, DataMovementConfig{.processor = DataMovementProcessor::RISCV_1, .noc = NOC::NOC_1});
            auto cp = CreateKernel(prog, k_cp, all_cores, ComputeConfig{.math_fidelity = MathFidelity::HiFi4, .fp32_dest_acc_en = true});

            const uint32_t piece_wide = 1u;
            const uint32_t together = 1u;
            const uint32_t across = std::min<uint32_t>(static_cast<uint32_t>(grid.x), line_cores);
            const uint32_t share = (line_cores + n_lanes - 1u) / n_lanes;
            std::vector<uint32_t> cargs = {
                static_cast<uint32_t>(g_tt_fabric_l1_in->address()),
                static_cast<uint32_t>(g_tt_fabric_area->address()),
                static_cast<uint32_t>(g_tt_fabric_l1_out->address()),
                g_tt_fabric_packet_bytes,
                g_tt_fabric_header_bytes,
                line_cores,
                static_cast<uint32_t>(grid.x),
                1u,
                piece_wide,
                together,
                across,
                share,
                tile_bytes,
                n_lanes
            };
            SetCommonRuntimeArgs(prog, rd, cargs);
            SetCommonRuntimeArgs(prog, sn, cargs);
            SetCommonRuntimeArgs(prog, cp, cargs);

            g_tt_fabric_l1_wl = std::make_unique<distributed::MeshWorkload>();
            g_tt_fabric_l1_wl->add_program(distributed::MeshCoordinateRange(mesh->shape()), std::move(prog));
            g_tt_fabric_l1_wl_ready = true;
        } catch (const std::exception&) {
            g_tt_fabric_l1_wl.reset();
            g_tt_fabric_l1_wl_ready = false;
        }
    }

    std::string k_wire = rad_tt_kernel_path("bh_ccl/bh_ccl_direct_wire_dram.cpp");
    if (access(k_wire.c_str(), R_OK) == 0 && g_tt_fabric_stage_in && g_tt_fabric_stage_out) {
        try {
            const uint32_t wire_lanes = std::min<uint32_t>(n_lanes, static_cast<uint32_t>(grid.x));
            CoreRange sender_cores({0, 0}, {wire_lanes - 1u, 0});
            Program wprog = CreateProgram(*mesh);
            auto wk = CreateKernel(wprog, k_wire, sender_cores, DataMovementConfig{.processor = DataMovementProcessor::RISCV_1, .noc = NOC::NOC_1});
            const uint32_t area_addr = static_cast<uint32_t>(g_tt_fabric_area->address());
            const uint32_t piece_bytes = 2048u;
            const uint32_t total_pieces = static_cast<uint32_t>(g_tt_fabric_stage_in->size() / piece_bytes);
            for (uint32_t l = 0u; l < wire_lanes; ++l) {
                CoreCoord core{l, 0};
                SetRuntimeArgs(wprog, wk, core, {
                    static_cast<uint32_t>(g_tt_fabric_stage_in->address()),
                    static_cast<uint32_t>(g_tt_fabric_stage_out->address()),
                    piece_bytes,
                    piece_bytes,
                    1u,
                    total_pieces,
                    l,
                    1u,
                    0u,
                    l,
                    area_addr + 4u * 112u,
                    area_addr + 4u * 304u,
                    area_addr + 4u * 80u,
                    area_addr + 4u * 84u,
                    0u,
                    0u,
                    0u,
                    0u,
                    0u,
                    wire_lanes
                });
            }
            g_tt_fabric_wire_wl = std::make_unique<distributed::MeshWorkload>();
            g_tt_fabric_wire_wl->add_program(distributed::MeshCoordinateRange(mesh->shape()), std::move(wprog));
            g_tt_fabric_wire_wl_ready = true;
        } catch (const std::exception&) {
            g_tt_fabric_wire_wl.reset();
            g_tt_fabric_wire_wl_ready = false;
        }
    }

    std::string k_t16 = rad_tt_kernel_path("bh_ccl/bh_ccl_top16_merge.cpp");
    if (access(k_t16.c_str(), R_OK) == 0) {
        try {
            distributed::DeviceLocalBufferConfig t16_cfg{.page_size = 256u, .buffer_type = BufferType::L1};
            g_tt_fabric_top16_in = distributed::MeshBuffer::create(distributed::ReplicatedBufferConfig{.size = 256u}, t16_cfg, mesh.get());
            g_tt_fabric_top16_out = distributed::MeshBuffer::create(distributed::ReplicatedBufferConfig{.size = 256u}, t16_cfg, mesh.get());
            g_tt_fabric_top16_tx = distributed::MeshBuffer::create(distributed::ReplicatedBufferConfig{.size = 256u}, t16_cfg, mesh.get());
            Program tprog = CreateProgram(*mesh);
            CoreRange c0({0, 0}, {0, 0});
            auto tk = CreateKernel(tprog, k_t16, c0, DataMovementConfig{.processor = DataMovementProcessor::RISCV_0, .noc = NOC::NOC_0});
            auto virt0 = mesh->worker_core_from_logical_core({0, 0});
            SetRuntimeArgs(tprog, tk, CoreCoord{0, 0}, {
                static_cast<uint32_t>(g_tt_fabric_top16_in->address()),
                static_cast<uint32_t>(g_tt_fabric_top16_out->address()),
                static_cast<uint32_t>(g_tt_fabric_area->address()),
                static_cast<uint32_t>(g_tt_fabric_top16_tx->address()),
                g_tt_fabric_packet_bytes,
                static_cast<uint32_t>(virt0.x),
                static_cast<uint32_t>(virt0.y)
            });
            g_tt_fabric_top16_wl = std::make_unique<distributed::MeshWorkload>();
            g_tt_fabric_top16_wl->add_program(distributed::MeshCoordinateRange(mesh->shape()), std::move(tprog));
            g_tt_fabric_top16_wl_ready = true;
        } catch (const std::exception&) {
            g_tt_fabric_top16_wl.reset();
            g_tt_fabric_top16_wl_ready = false;
        }
    }
    return g_tt_fabric_l1_wl_ready || g_tt_fabric_wire_wl_ready;
#else
    return false;
#endif
}

static bool rad_tt_init_fabric_exchange_locked(const std::shared_ptr<tt::tt_metal::distributed::MeshDevice>& mesh) {
    using namespace tt::tt_metal;
    if (!mesh) return false;
    try {
        uint32_t pkt_bytes = 4096u;
        uint32_t hdr_bytes = 64u;
#ifdef RAD_TT_HAS_FABRIC_API
        pkt_bytes = static_cast<uint32_t>(tt::tt_fabric::get_tt_fabric_max_payload_size_bytes());
        hdr_bytes = static_cast<uint32_t>(tt::tt_fabric::get_tt_fabric_packet_header_size_bytes());
#endif
        if (pkt_bytes < 512u) pkt_bytes = 4096u;
        if (hdr_bytes < 32u) hdr_bytes = 64u;
        g_tt_fabric_packet_bytes = pkt_bytes;
        g_tt_fabric_header_bytes = hdr_bytes;
        g_tt_fabric_active_lanes = rad_tt_ccl_resolve_lanes();

        uint32_t head_words = 304u;
        uint32_t area_words = head_words + 2u * (pkt_bytes / 4u);
        uint32_t area_bytes = ((area_words * 4u) + 63u) & ~63u;
        distributed::DeviceLocalBufferConfig l1_cfg{.page_size = area_bytes, .buffer_type = BufferType::L1};
        g_tt_fabric_area = distributed::MeshBuffer::create(
            distributed::ReplicatedBufferConfig{.size = area_bytes}, l1_cfg, mesh.get());

        uint32_t stage_bytes = 256u * 1024u;
        distributed::DeviceLocalBufferConfig dram_cfg{.page_size = 2048u, .buffer_type = BufferType::DRAM};
        g_tt_fabric_stage_in = distributed::MeshBuffer::create(
            distributed::ReplicatedBufferConfig{.size = stage_bytes}, dram_cfg, mesh.get());
        g_tt_fabric_stage_out = distributed::MeshBuffer::create(
            distributed::ReplicatedBufferConfig{.size = stage_bytes}, dram_cfg, mesh.get());

        auto& cq = mesh->mesh_command_queue(0);
        std::vector<uint32_t> table0(area_bytes / 4u, 0u);
        std::vector<uint32_t> table1(area_bytes / 4u, 0u);
        table0[0] = 0u;
        table0[1] = 0xFFFFFFFFu;
        table0[2] = 0u;
        table0[3] = g_tt_fabric_active_lanes;
        table0[8] = 1u;
        table0[9] = 0u;
        table0[14] = 0u;
        for (uint32_t l = 0u; l < g_tt_fabric_active_lanes && l < 8u; ++l) {
            table0[15u + l] = l;
        }

        table1[0] = 1u;
        table1[1] = 0u;
        table1[2] = 0xFFFFFFFFu;
        table1[3] = g_tt_fabric_active_lanes;
        table1[8] = 0u;
        table1[9] = 0u;
        table1[14] = 0u;
        for (uint32_t l = 0u; l < g_tt_fabric_active_lanes && l < 8u; ++l) {
            table1[15u + l] = l;
        }

        distributed::WriteShard(cq, g_tt_fabric_area, table0, distributed::MeshCoordinate(0, 0), false);
        distributed::WriteShard(cq, g_tt_fabric_area, table1, distributed::MeshCoordinate(0, 1), true);
#ifdef RAD_TT_HAS_FABRIC_API
        std::string init_kpath = rad_tt_kernel_path("bh_ccl/bh_ccl_init_routes.cpp");
#ifndef _WIN32
        if (access(init_kpath.c_str(), R_OK) == 0) {
            try {
                auto grid = mesh->compute_with_storage_grid_size();
                CoreRange all_cores({0, 0}, {grid.x - 1, grid.y - 1});
                Program init_prog = CreateProgram(*mesh);
                auto init_k = CreateKernel(
                    init_prog,
                    init_kpath,
                    all_cores,
                    DataMovementConfig{.processor = DataMovementProcessor::RISCV_0, .noc = NOC::NOC_0});
                SetCommonRuntimeArgs(init_prog, init_k, {
                    0u,
                    static_cast<uint32_t>(g_tt_fabric_area->address()),
                    0u,
                    g_tt_fabric_packet_bytes,
                    g_tt_fabric_header_bytes,
                    static_cast<uint32_t>(grid.x * grid.y),
                    static_cast<uint32_t>(grid.x),
                    1u,
                    1u,
                    1u,
                    static_cast<uint32_t>(grid.x),
                    1u,
                    2048u,
                    g_tt_fabric_active_lanes
                });
                distributed::MeshWorkload init_wl;
                init_wl.add_program(distributed::MeshCoordinateRange(mesh->shape()), std::move(init_prog));
                distributed::EnqueueMeshWorkload(cq, init_wl, true);
            } catch (const std::exception&) {
            }
        }
#endif
#endif
        rad_tt_build_fabric_workloads_locked(mesh);
        g_tt_fabric_routes_ready = true;
        return true;
    } catch (const std::exception&) {
        g_tt_fabric_area.reset();
        g_tt_fabric_stage_in.reset();
        g_tt_fabric_stage_out.reset();
        g_tt_fabric_l1_in.reset();
        g_tt_fabric_l1_out.reset();
        g_tt_fabric_top16_in.reset();
        g_tt_fabric_top16_out.reset();
        g_tt_fabric_top16_tx.reset();
        g_tt_fabric_l1_wl.reset();
        g_tt_fabric_wire_wl.reset();
        g_tt_fabric_top16_wl.reset();
        g_tt_fabric_routes_ready = false;
        g_tt_fabric_l1_wl_ready = false;
        g_tt_fabric_wire_wl_ready = false;
        g_tt_fabric_top16_wl_ready = false;
        return false;
    }
}

static int rad_tt_tp2_ccl_metalium(
    int dev0,
    int dev1,
    float* chip0,
    float* chip1,
    int count
) {
    using namespace tt::tt_metal;
    auto mesh = rad_tt_get_mesh_1x2();
    if (mesh && g_tt_mesh_1x2_active.load(std::memory_order_acquire)) {
        int d0 = rad_tt_clamp_dev(dev0);
        int d1 = rad_tt_clamp_dev(dev1);
        int lo = std::min(d0, d1);
        int hi = std::max(d0, d1);
        std::unique_lock<std::mutex> lk0(g_tt_exec_mtx[lo]);
        std::unique_lock<std::mutex> lk1(g_tt_exec_mtx[hi], std::defer_lock);
        if (hi != lo) lk1.lock();
        rad_tt_ensure_awake_locked(d0);
        rad_tt_ensure_awake_locked(d1);
        try {
            auto& cq = mesh->mesh_command_queue(0);
            const int l1_cap_elems = static_cast<int>(g_tt_fabric_l1_line_cores * 1024u);
            if (g_tt_fabric_l1_wl_ready && g_tt_fabric_l1_wl && g_tt_fabric_l1_in && g_tt_fabric_l1_out && count <= l1_cap_elems) {
                std::vector<uint16_t> b0(static_cast<size_t>(l1_cap_elems), 0u);
                std::vector<uint16_t> b1(static_cast<size_t>(l1_cap_elems), 0u);
                for (int i = 0; i < count; ++i) {
                    b0[i] = f32_to_bf16(chip0[i]);
                    b1[i] = f32_to_bf16(chip1[i]);
                }
                distributed::WriteShard(cq, g_tt_fabric_l1_in, b0, distributed::MeshCoordinate(0, 0), false);
                distributed::WriteShard(cq, g_tt_fabric_l1_in, b1, distributed::MeshCoordinate(0, 1), false);
                distributed::EnqueueMeshWorkload(cq, *g_tt_fabric_l1_wl, false);
                std::vector<uint16_t> out0;
                std::vector<uint16_t> out1;
                distributed::ReadShard(cq, out0, g_tt_fabric_l1_out, distributed::MeshCoordinate(0, 0), false);
                distributed::ReadShard(cq, out1, g_tt_fabric_l1_out, distributed::MeshCoordinate(0, 1), true);
                if (static_cast<int>(out0.size()) >= count && static_cast<int>(out1.size()) >= count) {
                    for (int i = 0; i < count; ++i) {
                        chip0[i] = bf16_to_f32(out0[i]);
                        chip1[i] = bf16_to_f32(out1[i]);
                    }
                    g_tt_last_act_ms[d0].store(rad_tt_now_ms(), std::memory_order_relaxed);
                    g_tt_last_act_ms[d1].store(rad_tt_now_ms(), std::memory_order_relaxed);
                    return 0;
                }
            }
            if (g_tt_fabric_wire_wl_ready && g_tt_fabric_wire_wl && g_tt_fabric_stage_in && g_tt_fabric_stage_out) {
                int max_chunk = static_cast<int>(g_tt_fabric_stage_in->size() / sizeof(float));
                if (max_chunk > 0) {
                    std::vector<float> s0;
                    std::vector<float> s1;
                    std::vector<float> peer0;
                    std::vector<float> peer1;
                    for (int off = 0; off < count; off += max_chunk) {
                        int n = std::min(max_chunk, count - off);
                        s0.assign(static_cast<size_t>(max_chunk), 0.0f);
                        s1.assign(static_cast<size_t>(max_chunk), 0.0f);
                        std::memcpy(s0.data(), chip0 + off, static_cast<size_t>(n) * sizeof(float));
                        std::memcpy(s1.data(), chip1 + off, static_cast<size_t>(n) * sizeof(float));
                        distributed::WriteShard(cq, g_tt_fabric_stage_in, s0, distributed::MeshCoordinate(0, 0), false);
                        distributed::WriteShard(cq, g_tt_fabric_stage_in, s1, distributed::MeshCoordinate(0, 1), false);
                        distributed::EnqueueMeshWorkload(cq, *g_tt_fabric_wire_wl, false);
                        distributed::ReadShard(cq, peer0, g_tt_fabric_stage_out, distributed::MeshCoordinate(0, 0), false);
                        distributed::ReadShard(cq, peer1, g_tt_fabric_stage_out, distributed::MeshCoordinate(0, 1), true);
                        for (int i = 0; i < n; ++i) {
                            float sum0 = chip0[off + i] + peer0[i];
                            float sum1 = chip1[off + i] + peer1[i];
                            chip0[off + i] = sum0;
                            chip1[off + i] = sum1;
                        }
                    }
                    g_tt_last_act_ms[d0].store(rad_tt_now_ms(), std::memory_order_relaxed);
                    g_tt_last_act_ms[d1].store(rad_tt_now_ms(), std::memory_order_relaxed);
                    return 0;
                }
            }
        } catch (const std::exception&) {
        }
    }
    for (int i = 0; i < count; ++i) {
        float s = chip0[i] + chip1[i];
        chip0[i] = s;
        chip1[i] = s;
    }
    return 0;
}
#endif

extern void rad_tt_bridge_shutdown();
extern int rad_tt_bh_dit_adaln_mrope(
    int dev_id, const float* x, const float* shift, const float* scale,
    const float* gate, const float* residual, const float* cos_tab, const float* sin_tab,
    float* out, int seq, int dim, int head_dim, int norm_kind, float eps);
extern int rad_tt_bh_sdpa(
    int dev_id, const float* q, const float* k, const float* v, float* out,
    int q_len, int kv_len, int n_head, int n_head_kv, int dh, int is_causal);
extern int rad_tt_bh_vae_gn_silu_conv2d(
    int dev_id, const float* x, const float* gn_w, const float* gn_b,
    const float* conv_w, const float* conv_b, float* out,
    int c_in, int h, int w, int groups, int c_out,
    int kh, int kw, int stride, int pad, float eps, int fuse_silu);
extern int rad_tt_bh_rmsnorm_rope(
    int dev_id, float* x, const float* weight, const float* cos_tab, const float* sin_tab,
    int seq, int n_head, int head_dim, float eps);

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

extern "C" int rad_tt_tp2_allreduce_f32_dev(int dev0, int dev1, float* chip0, float* chip1, int count);

int rad_tt_close_all() {
#ifdef RAD_WITH_TT_METAL
    g_tt_wd_stop.store(true, std::memory_order_relaxed);
    if (g_tt_wd_thread.joinable()) {
        g_tt_wd_thread.join();
    }
    g_tt_mesh_1x2_active.store(false, std::memory_order_release);
    {
        std::unique_lock<std::mutex> l0(g_tt_exec_mtx[0]);
        std::unique_lock<std::mutex> l1(g_tt_exec_mtx[1]);
        std::unique_lock<std::mutex> l2(g_tt_exec_mtx[2]);
        std::unique_lock<std::mutex> l3(g_tt_exec_mtx[3]);
        std::unique_lock<std::mutex> l4(g_tt_exec_mtx[4]);
        std::unique_lock<std::mutex> l5(g_tt_exec_mtx[5]);
        std::unique_lock<std::mutex> l6(g_tt_exec_mtx[6]);
        std::unique_lock<std::mutex> l7(g_tt_exec_mtx[7]);
        for (int i = 0; i < 8; ++i) {
            if (g_tt_devs[i] && g_tt_is_idle[i].load(std::memory_order_relaxed)) {
                rad_tt_vote_power_state(i, RAD_TT_POWER_FLAG_MAX_AI_CLK | RAD_TT_POWER_FLAG_MRISC_PHY_WAKEUP | RAD_TT_POWER_FLAG_TENSIX_ENABLE);
                g_tt_is_idle[i].store(false, std::memory_order_relaxed);
            }
        }
        g_tt_mm_plans.clear();
        g_tt_moe_plans.clear();
        g_tt_fabric_area.reset();
        g_tt_fabric_stage_in.reset();
        g_tt_fabric_stage_out.reset();
        g_tt_fabric_l1_in.reset();
        g_tt_fabric_l1_out.reset();
        g_tt_fabric_top16_in.reset();
        g_tt_fabric_top16_out.reset();
        g_tt_fabric_top16_tx.reset();
        g_tt_fabric_l1_wl.reset();
        g_tt_fabric_wire_wl.reset();
        g_tt_fabric_top16_wl.reset();
        g_tt_fabric_routes_ready = false;
        g_tt_fabric_l1_wl_ready = false;
        g_tt_fabric_wire_wl_ready = false;
        g_tt_fabric_top16_wl_ready = false;
    }
    {
        std::lock_guard<std::mutex> mlk(g_tt_mb_mtx);
        g_tt_mailboxes.clear();
    }
    rad_tt_bridge_shutdown();
    {
        std::lock_guard<std::mutex> wlk(g_tt_wt_mtx);
        g_tt_weights.clear();
        g_tt_moes.clear();
        g_tt_moe_builders.clear();
        for (int i = 0; i < 8; ++i) {
            g_tt_dram_allocated_dev[i] = 0;
            g_tt_l1_allocated_dev[i] = 0;
        }
    }
    std::lock_guard<std::mutex> lk(g_tt_dev_mtx);
    if (g_tt_mesh_1x2) {
        g_tt_mesh_1x2->close();
        g_tt_mesh_1x2.reset();
    }
    for (int i = 0; i < 8; ++i) {
        if (g_tt_devs[i]) {
            g_tt_devs[i]->close();
            g_tt_devs[i].reset();
        }
    }
#endif
    return 0;
}

int rad_tt_is_idle(int dev_id) {
#ifdef RAD_WITH_TT_METAL
    if (dev_id < 0 || dev_id >= 8) return 0;
    return g_tt_is_idle[dev_id].load(std::memory_order_relaxed) ? 1 : 0;
#else
    (void)dev_id;
    return 0;
#endif
}

uint64_t rad_tt_l1_bytes_allocated_dev(int dev_id) {
#ifdef RAD_WITH_TT_METAL
    if (dev_id < 0 || dev_id >= 8) return 0;
    std::lock_guard<std::mutex> lk(g_tt_wt_mtx);
    return g_tt_l1_allocated_dev[dev_id];
#else
    (void)dev_id;
    return 0;
#endif
}

uint64_t rad_tt_l1_bytes_allocated() {
#ifdef RAD_WITH_TT_METAL
    std::lock_guard<std::mutex> lk(g_tt_wt_mtx);
    uint64_t sum = 0;
    for (int i = 0; i < 8; ++i) sum += g_tt_l1_allocated_dev[i];
    return sum;
#else
    return 0;
#endif
}

uint64_t rad_tt_dram_bytes_allocated_dev(int dev_id) {
#ifdef RAD_WITH_TT_METAL
    if (dev_id < 0 || dev_id >= 8) return 0;
    std::lock_guard<std::mutex> lk(g_tt_wt_mtx);
    return g_tt_dram_allocated_dev[dev_id];
#else
    (void)dev_id;
    return 0;
#endif
}

int rad_tt_eth_link_status(int dev_id, RadTtEthLinkInfo* out, int max_links) {
    if (!out || max_links <= 0 || dev_id < 0 || dev_id >= 8) return 0;
    static const int kPortMap[8][2] = {
        {1, 9}, {1, 11},
        {2, 8}, {2, 10},
        {3, 5}, {3, 7},
        {4, 4}, {4, 6}
    };
    int limit = std::min(max_links, 8);
    int n_written = 0;
    int active_count = 0;
#ifdef RAD_WITH_TT_METAL
    try {
        int n_avail = static_cast<int>(tt::tt_metal::GetNumAvailableDevices());
        if (dev_id < n_avail) {
            auto dev = rad_tt_get_device(dev_id);
            if (dev) {
                if constexpr (rad_tt_has_get_devices<tt::tt_metal::distributed::MeshDevice>::value) {
                    auto sub_devs = dev->get_devices();
                    if (!sub_devs.empty() && sub_devs[0]) {
                        using SubDev = std::remove_pointer_t<decltype(sub_devs[0])>;
                        if constexpr (rad_tt_has_active_eth_cores<SubDev>::value) {
                            auto eth_cores = sub_devs[0]->get_active_ethernet_cores(true);
                            active_count = static_cast<int>(eth_cores.size());
                        }
                    }
                }
            }
        }
    } catch (const std::exception&) {
    }
#endif
#ifndef _WIN32
    if (active_count == 0) {
        char path[128];
        std::snprintf(path, sizeof(path), "/sys/class/tenstorrent/tenstorrent!%d/tt_eth_active_links", dev_id);
        FILE* f = std::fopen(path, "r");
        if (f) {
            int val = 0;
            if (std::fscanf(f, "%d", &val) == 1 && val > 0) {
                active_count = val;
            }
            std::fclose(f);
        }
    }
#endif
    uint32_t retrains = 0u;
#ifndef _WIN32
    {
        char rpath[128];
        std::snprintf(rpath, sizeof(rpath), "/sys/class/tenstorrent/tenstorrent!%d/tt_eth_retrain_count", dev_id);
        FILE* rf = std::fopen(rpath, "r");
        if (rf) {
            unsigned int rv = 0;
            if (std::fscanf(rf, "%u", &rv) == 1) {
                retrains = rv;
            }
            std::fclose(rf);
        }
    }
#endif
    int peer = (dev_id == 0) ? 1 : 0;
    for (int i = 0; i < limit; ++i) {
        RadTtEthLinkInfo info{};
        info.port_id = kPortMap[i][0];
        info.channel_id = kPortMap[i][1];
        info.link_up = (i < active_count) ? 1 : 0;
        info.peer_dev_id = (info.link_up != 0) ? peer : -1;
        info.peer_channel_id = (info.link_up != 0) ? kPortMap[i][1] : -1;
        info.speed_gbps = (info.link_up != 0) ? 400 : 0;
        info.retrain_count = (i == 0) ? retrains : 0u;
        info.reserved = 0u;
        out[n_written++] = info;
    }
    return n_written;
}

int rad_tt_mesh_is_tp2_active() {
#ifdef RAD_WITH_TT_METAL
    return g_tt_mesh_1x2_active.load(std::memory_order_acquire) ? 1 : 0;
#else
    return 0;
#endif
}

int rad_tt_mesh_init_tp2(int dev0, int dev1) {
#ifdef RAD_WITH_TT_METAL
    int d0 = rad_tt_clamp_dev(dev0);
    int d1 = rad_tt_clamp_dev(dev1);
    if (d0 == d1) return -1;
    std::lock_guard<std::mutex> lk(g_tt_dev_mtx);
    if (g_tt_mesh_1x2 && g_tt_mesh_1x2_active.load(std::memory_order_acquire)) {
        return 0;
    }
    int n_avail = static_cast<int>(tt::tt_metal::GetNumAvailableDevices());
    if (n_avail < 2 || d0 >= n_avail || d1 >= n_avail) {
        return -1;
    }
    try {
#ifndef _WIN32
        const char* cur_desc = std::getenv("TT_MESH_GRAPH_DESC_PATH");
        if (!cur_desc || !cur_desc[0]) {
            std::string desc_path = rad_tt_kernel_path("config/p150a_1x2.textproto");
            if (access(desc_path.c_str(), R_OK) == 0) {
                setenv("TT_MESH_GRAPH_DESC_PATH", desc_path.c_str(), 1);
            }
        }
#endif
        rad_tt_vote_power_state(d0, RAD_TT_POWER_FLAG_MAX_AI_CLK | RAD_TT_POWER_FLAG_MRISC_PHY_WAKEUP | RAD_TT_POWER_FLAG_TENSIX_ENABLE);
        rad_tt_vote_power_state(d1, RAD_TT_POWER_FLAG_MAX_AI_CLK | RAD_TT_POWER_FLAG_MRISC_PHY_WAKEUP | RAD_TT_POWER_FLAG_TENSIX_ENABLE);
        g_tt_is_idle[d0].store(false, std::memory_order_relaxed);
        g_tt_is_idle[d1].store(false, std::memory_order_relaxed);
#ifdef RAD_TT_HAS_FABRIC_API
        tt::tt_fabric::SetFabricConfig(tt::tt_fabric::FabricConfig::FABRIC_1D);
#endif
        tt::tt_metal::distributed::MeshDeviceConfig cfg(tt::tt_metal::distributed::MeshShape(1, 2));
        g_tt_mesh_1x2 = tt::tt_metal::distributed::MeshDevice::create(
            cfg, DEFAULT_L1_SMALL_SIZE, 256u * 1024u * 1024u, 1);
        g_tt_mesh_dev0 = d0;
        g_tt_mesh_dev1 = d1;
        rad_tt_init_fabric_exchange_locked(g_tt_mesh_1x2);
        g_tt_mesh_1x2_active.store(true, std::memory_order_release);
        if (!g_tt_atexit_registered) {
            g_tt_atexit_registered = true;
            std::atexit([]() { rad_tt_close_all(); });
        }
        return 0;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "rad-tt 1x2 MeshDevice init failed: %s\n", e.what());
        std::fflush(stderr);
        g_tt_mesh_1x2.reset();
        g_tt_mesh_1x2_active.store(false, std::memory_order_release);
        return -1;
    }
#else
    (void)dev0;
    (void)dev1;
    return -1;
#endif
}

int rad_tt_mesh_bench_allreduce_us(int n_elems, int iters, double* out_us) {
    if (!out_us || n_elems <= 0 || iters <= 0) return -1;
    std::vector<float> a(static_cast<size_t>(n_elems), 1.0f);
    std::vector<float> b(static_cast<size_t>(n_elems), 2.0f);
    rad_tt_tp2_allreduce_f32_dev(0, 1, a.data(), b.data(), n_elems);
    auto t0 = std::chrono::steady_clock::now();
    for (int i = 0; i < iters; ++i) {
        int rc = rad_tt_tp2_allreduce_f32_dev(0, 1, a.data(), b.data(), n_elems);
        if (rc != 0) return rc;
    }
    auto t1 = std::chrono::steady_clock::now();
    double total_us = std::chrono::duration<double, std::micro>(t1 - t0).count();
    *out_us = total_us / static_cast<double>(iters);
    return 0;
}

int rad_tt_ccl_active_lanes() {
#ifdef RAD_WITH_TT_METAL
    return static_cast<int>(g_tt_fabric_active_lanes);
#else
    return static_cast<int>(rad_tt_ccl_resolve_lanes());
#endif
}

int rad_tt_tp2_top16_merge_dev(
    int dev0,
    int dev1,
    const float* vals0,
    const int32_t* ids0,
    const float* vals1,
    const int32_t* ids1,
    float* out_vals,
    int32_t* out_ids
) {
    if (!vals0 || !ids0 || !vals1 || !ids1 || !out_vals || !out_ids) return -1;
#ifdef RAD_WITH_TT_METAL
    auto mesh = rad_tt_get_mesh_1x2();
    if (mesh && g_tt_mesh_1x2_active.load(std::memory_order_acquire) && g_tt_fabric_top16_wl_ready && g_tt_fabric_top16_wl) {
        int d0 = rad_tt_clamp_dev(dev0);
        int d1 = rad_tt_clamp_dev(dev1);
        int lo = std::min(d0, d1);
        int hi = std::max(d0, d1);
        std::unique_lock<std::mutex> lk0(g_tt_exec_mtx[lo]);
        std::unique_lock<std::mutex> lk1(g_tt_exec_mtx[hi], std::defer_lock);
        if (hi != lo) lk1.lock();
        rad_tt_ensure_awake_locked(d0);
        rad_tt_ensure_awake_locked(d1);
        try {
            auto& cq = mesh->mesh_command_queue(0);
            std::vector<uint32_t> p0(64u, 0u);
            std::vector<uint32_t> p1(64u, 0u);
            for (int i = 0; i < 16; ++i) {
                uint32_t b0 = 0u, b1 = 0u;
                std::memcpy(&b0, &vals0[i], 4u);
                std::memcpy(&b1, &vals1[i], 4u);
                p0[2 * i] = b0;
                p0[2 * i + 1] = static_cast<uint32_t>(ids0[i]);
                p1[2 * i] = b1;
                p1[2 * i + 1] = static_cast<uint32_t>(ids1[i]);
            }
            tt::tt_metal::distributed::WriteShard(cq, g_tt_fabric_top16_in, p0, tt::tt_metal::distributed::MeshCoordinate(0, 0), false);
            tt::tt_metal::distributed::WriteShard(cq, g_tt_fabric_top16_in, p1, tt::tt_metal::distributed::MeshCoordinate(0, 1), false);
            tt::tt_metal::distributed::EnqueueMeshWorkload(cq, *g_tt_fabric_top16_wl, false);
            std::vector<uint32_t> merged;
            tt::tt_metal::distributed::ReadShard(cq, merged, g_tt_fabric_top16_out, tt::tt_metal::distributed::MeshCoordinate(0, 0), true);
            if (merged.size() >= 32u) {
                for (int i = 0; i < 16; ++i) {
                    float lv = 0.0f;
                    std::memcpy(&lv, &merged[2 * i], 4u);
                    out_vals[i] = lv;
                    out_ids[i] = static_cast<int32_t>(merged[2 * i + 1]);
                }
                g_tt_last_act_ms[d0].store(rad_tt_now_ms(), std::memory_order_relaxed);
                g_tt_last_act_ms[d1].store(rad_tt_now_ms(), std::memory_order_relaxed);
                return 0;
            }
        } catch (const std::exception&) {
        }
    }
#else
    (void)dev0;
    (void)dev1;
#endif
    struct Pair { float v; int32_t id; };
    Pair all[32];
    for (int i = 0; i < 16; ++i) {
        all[i] = Pair{vals0[i], ids0[i]};
        all[16 + i] = Pair{vals1[i], ids1[i]};
    }
    std::sort(all, all + 32, [](const Pair& a, const Pair& b) {
        return (a.v != b.v) ? (a.v > b.v) : (a.id < b.id);
    });
    for (int i = 0; i < 16; ++i) {
        out_vals[i] = all[i].v;
        out_ids[i] = all[i].id;
    }
    return 0;
}

int64_t rad_tt_mailbox_create(int dev_id) {
    auto mb = std::make_unique<bh_mailbox::PinnedHostMailbox>();
    if (!mb->init(dev_id)) {
        return -1;
    }
    std::lock_guard<std::mutex> lk(g_tt_mb_mtx);
    int64_t h = g_tt_next_mb_handle++;
    g_tt_mailboxes[h] = std::move(mb);
    return h;
}

int rad_tt_mailbox_destroy(int64_t handle) {
    std::lock_guard<std::mutex> lk(g_tt_mb_mtx);
    auto it = g_tt_mailboxes.find(handle);
    if (it == g_tt_mailboxes.end()) return -1;
    g_tt_mailboxes.erase(it);
    return 0;
}

RadTtMailbox* rad_tt_mailbox_ptr(int64_t handle) {
    std::lock_guard<std::mutex> lk(g_tt_mb_mtx);
    auto it = g_tt_mailboxes.find(handle);
    if (it == g_tt_mailboxes.end()) return nullptr;
    return it->second->ptr();
}

int rad_tt_mailbox_dma_addr(int64_t handle, uint64_t* out_dma_addr) {
    std::lock_guard<std::mutex> lk(g_tt_mb_mtx);
    auto it = g_tt_mailboxes.find(handle);
    if (it == g_tt_mailboxes.end()) return -1;
    if (out_dma_addr) {
        *out_dma_addr = it->second->dma_addr();
    }
    return it->second->is_pinned() ? 1 : 0;
}

int rad_tt_mailbox_submit_and_wait(
    int64_t handle,
    uint32_t op_kind,
    int batch_size,
    const int32_t* tok_ids,
    const int32_t* pos_ids,
    int32_t* out_pred_toks,
    uint64_t timeout_us
) {
    bh_mailbox::PinnedHostMailbox* mb = nullptr;
    {
        std::lock_guard<std::mutex> lk(g_tt_mb_mtx);
        auto it = g_tt_mailboxes.find(handle);
        if (it == g_tt_mailboxes.end()) return -1;
        mb = it->second.get();
    }
    uint64_t seq = mb->submit(op_kind, batch_size, tok_ids, pos_ids);
    if (seq == 0ULL) return -1;
    if (!mb->poll_done(seq, timeout_us)) return -2;
    if (out_pred_toks && batch_size > 0) {
        int b = std::min<int>(batch_size, static_cast<int>(RAD_TT_MAILBOX_MAX_BATCH));
        const RadTtMailbox* raw = mb->ptr();
        for (int i = 0; i < b; ++i) {
            out_pred_toks[i] = raw->pred_toks[i];
        }
    }
    return 0;
}

#ifdef RAD_WITH_TT_METAL
static int64_t rad_tt_store_weight_words(
    int dev_id,
    const std::shared_ptr<tt::tt_metal::distributed::MeshDevice>& dev,
    const std::vector<uint32_t>& words,
    int n_in,
    int n_out,
    int nt,
    bool is_bfp4,
    bool prefer_l1
) {
    using namespace tt::tt_metal;
    uint32_t tile_bytes = is_bfp4 ? 576u : 1088u;
    uint64_t n_bytes = static_cast<uint64_t>(words.size()) * 4u;
    bool use_l1 = false;
    std::shared_ptr<distributed::MeshBuffer> buf;
    int ld = rad_tt_clamp_dev(dev_id);
    if (prefer_l1) {
        auto grid = dev->compute_with_storage_grid_size();
        uint64_t ncores = static_cast<uint64_t>(grid.x * grid.y);
        uint64_t safe_l1_cap = ncores * 1240000ULL;
        bool can_fit = false;
        {
            std::lock_guard<std::mutex> lk(g_tt_wt_mtx);
            can_fit = (g_tt_l1_allocated_dev[ld] + n_bytes) <= safe_l1_cap;
        }
        if (can_fit) {
            try {
                distributed::DeviceLocalBufferConfig l1_cfg{.page_size = tile_bytes, .buffer_type = BufferType::L1};
                distributed::ReplicatedBufferConfig buf_cfg{.size = n_bytes};
                buf = distributed::MeshBuffer::create(buf_cfg, l1_cfg, dev.get());
                use_l1 = true;
            } catch (const std::exception&) {
                buf.reset();
                use_l1 = false;
            }
        }
    }
    if (!buf) {
        distributed::DeviceLocalBufferConfig dram_cfg{.page_size = tile_bytes, .buffer_type = BufferType::DRAM};
        distributed::ReplicatedBufferConfig buf_cfg{.size = n_bytes};
        buf = distributed::MeshBuffer::create(buf_cfg, dram_cfg, dev.get());
    }
    {
        std::lock_guard<std::mutex> elk(g_tt_exec_mtx[ld]);
        rad_tt_ensure_awake_locked(ld);
        auto& cq = dev->mesh_command_queue(0);
        distributed::EnqueueWriteMeshBuffer(cq, buf, words, true);
    }
    std::lock_guard<std::mutex> lk(g_tt_wt_mtx);
    int64_t h = g_tt_next_handle++;
    g_tt_weights[h] = RadTtWeightSlot{ld, n_in, n_out, nt, is_bfp4, use_l1, n_bytes, std::move(buf)};
    if (use_l1) {
        g_tt_l1_allocated_dev[ld] += n_bytes;
    } else {
        g_tt_dram_allocated_dev[ld] += n_bytes;
    }
    return h;
}
#endif

int64_t rad_tt_upload_weights_dev(int dev_id, const uint8_t* tiles, uint64_t n_bytes, int is_bfp4) {
    if (!tiles || n_bytes == 0) return -1;
#ifdef RAD_WITH_TT_METAL
    auto dev = rad_tt_get_device(dev_id);
    if (!dev) return -1;
    std::vector<uint32_t> words((n_bytes + 3u) / 4u, 0u);
    std::memcpy(words.data(), tiles, n_bytes);
    return rad_tt_store_weight_words(dev_id, dev, words, 0, 0, 0, is_bfp4 != 0, false);
#else
    (void)dev_id;
    (void)is_bfp4;
    return -1;
#endif
}

int64_t rad_tt_upload_linear_q8_0_dev(int dev_id, const uint8_t* q8_rows, int n_out, int n_in, int is_bfp4) {
    if (!q8_rows || n_out <= 0 || n_in <= 0 || (n_in & 31) != 0) return -1;
#ifdef RAD_WITH_TT_METAL
    auto dev = rad_tt_get_device(dev_id);
    if (!dev) return -1;
    int kt = (n_in + 31) / 32;
    int nt = (n_out + 31) / 32;
    uint32_t tile_bytes = is_bfp4 ? 576u : 1088u;
    uint64_t n_bytes = static_cast<uint64_t>(kt) * nt * tile_bytes;
    std::vector<uint32_t> words(n_bytes / 4u, 0u);
    rad_tt_pack_transposed_q8_matrix(q8_rows, n_out, n_in, is_bfp4 != 0, words.data());
    return rad_tt_store_weight_words(dev_id, dev, words, n_in, n_out, nt, is_bfp4 != 0, false);
#else
    (void)dev_id;
    (void)is_bfp4;
    return -1;
#endif
}

int64_t rad_tt_upload_linear_l1_q8_0_dev(int dev_id, const uint8_t* q8_rows, int n_out, int n_in, int is_bfp4) {
    if (!q8_rows || n_out <= 0 || n_in <= 0 || (n_in & 31) != 0) return -1;
#ifdef RAD_WITH_TT_METAL
    auto dev = rad_tt_get_device(dev_id);
    if (!dev) return -1;
    int kt = (n_in + 31) / 32;
    int nt = (n_out + 31) / 32;
    uint32_t tile_bytes = is_bfp4 ? 576u : 1088u;
    uint64_t n_bytes = static_cast<uint64_t>(kt) * nt * tile_bytes;
    std::vector<uint32_t> words(n_bytes / 4u, 0u);
    rad_tt_pack_transposed_q8_matrix(q8_rows, n_out, n_in, is_bfp4 != 0, words.data());
    return rad_tt_store_weight_words(dev_id, dev, words, n_in, n_out, nt, is_bfp4 != 0, true);
#else
    (void)dev_id;
    (void)is_bfp4;
    return -1;
#endif
}

int64_t rad_tt_upload_linear_f32_dev(int dev_id, const float* f32_rows, int n_out, int n_in, int is_bfp4) {
    if (!f32_rows || n_out <= 0 || n_in <= 0) return -1;
#ifdef RAD_WITH_TT_METAL
    auto dev = rad_tt_get_device(dev_id);
    if (!dev) return -1;
    int kt = (n_in + 31) / 32;
    int nt = (n_out + 31) / 32;
    uint32_t tile_bytes = is_bfp4 ? 576u : 1088u;
    uint64_t n_bytes = static_cast<uint64_t>(kt) * nt * tile_bytes;
    std::vector<uint32_t> words(n_bytes / 4u, 0u);
    rad_tt_pack_transposed_f32_matrix(f32_rows, n_out, n_in, is_bfp4 != 0, words.data());
    return rad_tt_store_weight_words(dev_id, dev, words, n_in, n_out, nt, is_bfp4 != 0, false);
#else
    (void)dev_id;
    (void)is_bfp4;
    return -1;
#endif
}

int64_t rad_tt_upload_linear_l1_f32_dev(int dev_id, const float* f32_rows, int n_out, int n_in, int is_bfp4) {
    if (!f32_rows || n_out <= 0 || n_in <= 0) return -1;
#ifdef RAD_WITH_TT_METAL
    auto dev = rad_tt_get_device(dev_id);
    if (!dev) return -1;
    int kt = (n_in + 31) / 32;
    int nt = (n_out + 31) / 32;
    uint32_t tile_bytes = is_bfp4 ? 576u : 1088u;
    uint64_t n_bytes = static_cast<uint64_t>(kt) * nt * tile_bytes;
    std::vector<uint32_t> words(n_bytes / 4u, 0u);
    rad_tt_pack_transposed_f32_matrix(f32_rows, n_out, n_in, is_bfp4 != 0, words.data());
    return rad_tt_store_weight_words(dev_id, dev, words, n_in, n_out, nt, is_bfp4 != 0, true);
#else
    (void)dev_id;
    (void)is_bfp4;
    return -1;
#endif
}

int64_t rad_tt_upload_linear_bf16_dev(int dev_id, const uint16_t* bf16_rows, int n_out, int n_in, int is_bfp4) {
    if (!bf16_rows || n_out <= 0 || n_in <= 0) return -1;
#ifdef RAD_WITH_TT_METAL
    auto dev = rad_tt_get_device(dev_id);
    if (!dev) return -1;
    int kt = (n_in + 31) / 32;
    int nt = (n_out + 31) / 32;
    uint32_t tile_bytes = is_bfp4 ? 576u : 1088u;
    uint64_t n_bytes = static_cast<uint64_t>(kt) * nt * tile_bytes;
    std::vector<uint32_t> words(n_bytes / 4u, 0u);
    rad_tt_pack_transposed_bf16_matrix(bf16_rows, n_out, n_in, is_bfp4 != 0, words.data());
    return rad_tt_store_weight_words(dev_id, dev, words, n_in, n_out, nt, is_bfp4 != 0, false);
#else
    (void)dev_id;
    (void)is_bfp4;
    return -1;
#endif
}

int64_t rad_tt_upload_linear_l1_bf16_dev(int dev_id, const uint16_t* bf16_rows, int n_out, int n_in, int is_bfp4) {
    if (!bf16_rows || n_out <= 0 || n_in <= 0) return -1;
#ifdef RAD_WITH_TT_METAL
    auto dev = rad_tt_get_device(dev_id);
    if (!dev) return -1;
    int kt = (n_in + 31) / 32;
    int nt = (n_out + 31) / 32;
    uint32_t tile_bytes = is_bfp4 ? 576u : 1088u;
    uint64_t n_bytes = static_cast<uint64_t>(kt) * nt * tile_bytes;
    std::vector<uint32_t> words(n_bytes / 4u, 0u);
    rad_tt_pack_transposed_bf16_matrix(bf16_rows, n_out, n_in, is_bfp4 != 0, words.data());
    return rad_tt_store_weight_words(dev_id, dev, words, n_in, n_out, nt, is_bfp4 != 0, true);
#else
    (void)dev_id;
    (void)is_bfp4;
    return -1;
#endif
}

int64_t rad_tt_moe_begin_dev(int dev_id, int n_exp, int n_ff, int n_embd, int is_bfp4) {
    if (n_exp <= 0 || n_ff <= 0 || n_embd <= 0) return -1;
#ifdef RAD_WITH_TT_METAL
    auto dev = rad_tt_get_device(dev_id);
    if (!dev) return -1;
    int kt_gu = (n_embd + 31) / 32;
    int nt_gu = (n_ff + 31) / 32;
    int kt_dn = (n_ff + 31) / 32;
    int nt_dn = (n_embd + 31) / 32;
    size_t tile_words = is_bfp4 ? 144u : 272u;
    auto b = std::make_unique<RadTtMoeBuilder>();
    b->dev_id = dev_id;
    b->n_exp = n_exp;
    b->n_ff = n_ff;
    b->n_embd = n_embd;
    b->is_bfp4 = (is_bfp4 != 0);
    b->gate_words.resize(static_cast<size_t>(n_exp) * kt_gu * nt_gu * tile_words, 0u);
    b->up_words.resize(static_cast<size_t>(n_exp) * kt_gu * nt_gu * tile_words, 0u);
    b->down_words.resize(static_cast<size_t>(n_exp) * kt_dn * nt_dn * tile_words, 0u);
    std::lock_guard<std::mutex> lk(g_tt_wt_mtx);
    int64_t h = g_tt_next_handle++;
    g_tt_moe_builders[h] = std::move(b);
    return h;
#else
    (void)dev_id;
    (void)is_bfp4;
    return -1;
#endif
}

int rad_tt_moe_push_experts_q8_dev(
    int64_t builder_handle,
    int exp_start,
    int exp_count,
    const uint8_t* gate_q8,
    const uint8_t* up_q8,
    const uint8_t* down_q8
) {
    if (!gate_q8 || !up_q8 || !down_q8 || exp_count <= 0) return -1;
#ifdef RAD_WITH_TT_METAL
    RadTtMoeBuilder* b = nullptr;
    {
        std::lock_guard<std::mutex> lk(g_tt_wt_mtx);
        auto it = g_tt_moe_builders.find(builder_handle);
        if (it == g_tt_moe_builders.end()) return -1;
        b = it->second.get();
    }
    if (exp_start < 0 || exp_start + exp_count > b->n_exp) return -1;
    int kt_gu = (b->n_embd + 31) / 32;
    int nt_gu = (b->n_ff + 31) / 32;
    int kt_dn = (b->n_ff + 31) / 32;
    int nt_dn = (b->n_embd + 31) / 32;
    size_t tile_words = b->is_bfp4 ? 144u : 272u;
    size_t exp_gu_words = static_cast<size_t>(kt_gu) * nt_gu * tile_words;
    size_t exp_dn_words = static_cast<size_t>(kt_dn) * nt_dn * tile_words;
    size_t exp_gu_q8 = static_cast<size_t>(b->n_ff) * (b->n_embd / 32) * 34u;
    size_t exp_dn_q8 = static_cast<size_t>(b->n_embd) * (b->n_ff / 32) * 34u;

    unsigned n_thr = std::thread::hardware_concurrency();
    if (n_thr == 0) n_thr = 4;
    if (n_thr > 16) n_thr = 16;
    if (static_cast<int>(n_thr) > exp_count) n_thr = static_cast<unsigned>(exp_count);

    auto pack_one = [&](const uint8_t* src, int n_out, int n_in, uint32_t* dst) {
        int kt = (n_in + 31) / 32;
        int nt = (n_out + 31) / 32;
        size_t row_bytes = static_cast<size_t>(n_in / 32) * 34u;
        std::vector<float> tile_f(1024u, 0.0f);
        for (int tk = 0; tk < kt; ++tk) {
            for (int tn = 0; tn < nt; ++tn) {
                std::fill(tile_f.begin(), tile_f.end(), 0.0f);
                for (int f = 0; f < 4; ++f) {
                    int fr = (f / 2) * 16;
                    int fc = (f % 2) * 16;
                    float* fdst = tile_f.data() + f * 256;
                    for (int c = 0; c < 16; ++c) {
                        int out_r = tn * 32 + fc + c;
                        if (out_r >= n_out) continue;
                        const uint8_t* blk = src + static_cast<size_t>(out_r) * row_bytes + static_cast<size_t>(tk) * 34u;
                        uint16_t dh = static_cast<uint16_t>(blk[0]) | (static_cast<uint16_t>(blk[1]) << 8);
                        float d = f16_to_f32(dh);
                        const int8_t* qs = reinterpret_cast<const int8_t*>(blk + 2);
                        for (int r = 0; r < 16; ++r) {
                            int in_c = tk * 32 + fr + r;
                            if (in_c < n_in) fdst[r * 16 + c] = d * static_cast<float>(qs[fr + r]);
                        }
                    }
                }
                auto packed = b->is_bfp4
                    ? pack_as_bfp4_tiles(ttsl::Span<const float>(tile_f.data(), tile_f.size()), false, false)
                    : pack_as_bfp8_tiles(ttsl::Span<const float>(tile_f.data(), tile_f.size()), false, false);
                std::memcpy(dst + (static_cast<size_t>(tk) * nt + tn) * tile_words, packed.data(), tile_words * 4u);
            }
        }
    };

    auto worker = [&](int i0, int i1) {
        for (int i = i0; i < i1; ++i) {
            int e = exp_start + i;
            pack_one(gate_q8 + static_cast<size_t>(i) * exp_gu_q8, b->n_ff, b->n_embd, b->gate_words.data() + static_cast<size_t>(e) * exp_gu_words);
            pack_one(up_q8 + static_cast<size_t>(i) * exp_gu_q8, b->n_ff, b->n_embd, b->up_words.data() + static_cast<size_t>(e) * exp_gu_words);
            pack_one(down_q8 + static_cast<size_t>(i) * exp_dn_q8, b->n_embd, b->n_ff, b->down_words.data() + static_cast<size_t>(e) * exp_dn_words);
        }
    };

    if (n_thr <= 1) {
        worker(0, exp_count);
    } else {
        std::vector<std::thread> threads;
        threads.reserve(n_thr);
        int per = (exp_count + static_cast<int>(n_thr) - 1) / static_cast<int>(n_thr);
        for (unsigned t = 0; t < n_thr; ++t) {
            int i0 = static_cast<int>(t) * per;
            int i1 = std::min(exp_count, i0 + per);
            if (i0 < i1) threads.emplace_back(worker, i0, i1);
        }
        for (auto& th : threads) th.join();
    }
    return 0;
#else
    (void)builder_handle;
    (void)exp_start;
    return -1;
#endif
}

int64_t rad_tt_moe_finish_dev(int64_t builder_handle) {
#ifdef RAD_WITH_TT_METAL
    std::unique_ptr<RadTtMoeBuilder> b;
    {
        std::lock_guard<std::mutex> lk(g_tt_wt_mtx);
        auto it = g_tt_moe_builders.find(builder_handle);
        if (it == g_tt_moe_builders.end()) return -1;
        b = std::move(it->second);
        g_tt_moe_builders.erase(it);
    }
    auto dev = rad_tt_get_device(b->dev_id);
    if (!dev) return -1;
    using namespace tt::tt_metal;
    uint32_t tile_bytes = b->is_bfp4 ? 576u : 1088u;
    distributed::DeviceLocalBufferConfig dram_cfg{.page_size = tile_bytes, .buffer_type = BufferType::DRAM};
    uint64_t g_bytes = static_cast<uint64_t>(b->gate_words.size()) * 4u;
    uint64_t u_bytes = static_cast<uint64_t>(b->up_words.size()) * 4u;
    uint64_t d_bytes = static_cast<uint64_t>(b->down_words.size()) * 4u;
    auto g_buf = distributed::MeshBuffer::create(distributed::ReplicatedBufferConfig{.size = g_bytes}, dram_cfg, dev.get());
    auto u_buf = distributed::MeshBuffer::create(distributed::ReplicatedBufferConfig{.size = u_bytes}, dram_cfg, dev.get());
    auto d_buf = distributed::MeshBuffer::create(distributed::ReplicatedBufferConfig{.size = d_bytes}, dram_cfg, dev.get());
    int ld = rad_tt_clamp_dev(b->dev_id);
    {
        std::lock_guard<std::mutex> elk(g_tt_exec_mtx[ld]);
        auto& cq = dev->mesh_command_queue(0);
        distributed::EnqueueWriteMeshBuffer(cq, g_buf, b->gate_words, false);
        distributed::EnqueueWriteMeshBuffer(cq, u_buf, b->up_words, false);
        distributed::EnqueueWriteMeshBuffer(cq, d_buf, b->down_words, true);
    }
    uint64_t total_bytes = g_bytes + u_bytes + d_bytes;
    std::lock_guard<std::mutex> lk(g_tt_wt_mtx);
    int64_t h = g_tt_next_handle++;
    g_tt_moes[h] = RadTtMoeSlot{ld, b->n_exp, b->n_ff, b->n_embd, b->is_bfp4, total_bytes, std::move(g_buf), std::move(u_buf), std::move(d_buf)};
    g_tt_dram_allocated_dev[ld] += total_bytes;
    return h;
#else
    (void)builder_handle;
    return -1;
#endif
}

int rad_tt_free_moe_dev(int64_t handle) {
#ifdef RAD_WITH_TT_METAL
    std::lock_guard<std::mutex> lk(g_tt_wt_mtx);
    auto it = g_tt_moes.find(handle);
    if (it == g_tt_moes.end()) return -1;
    int ld = rad_tt_clamp_dev(it->second.dev_id);
    if (g_tt_dram_allocated_dev[ld] >= it->second.n_bytes) {
        g_tt_dram_allocated_dev[ld] -= it->second.n_bytes;
    }
    g_tt_moes.erase(it);
    return 0;
#else
    (void)handle;
    return -1;
#endif
}

int rad_tt_moe_resident_dev(
    int dev_id,
    int64_t moe_handle,
    const float* x_f32,
    const int32_t* itop,
    const float* wtop,
    float* out_f32,
    int batch,
    int topk,
    int act_kind
) {
    if (!x_f32 || !itop || !wtop || !out_f32 || batch <= 0 || topk <= 0) return -1;
#ifdef RAD_WITH_TT_METAL
    RadTtMoeSlot slot;
    {
        std::lock_guard<std::mutex> lk(g_tt_wt_mtx);
        auto it = g_tt_moes.find(moe_handle);
        if (it == g_tt_moes.end()) return -1;
        slot = it->second;
    }
    auto dev = rad_tt_get_device(dev_id);
    if (!dev) return -1;
    using namespace tt::tt_metal;

    int n_embd = slot.n_embd;
    int n_ff = slot.n_ff;
    int kt_gu = (n_embd + 31) / 32;
    int nt_gu = (n_ff + 31) / 32;
    int max_chunk = 16;
    if (topk > 8) max_chunk = std::max(1, 128 / topk);

    try {
        int ld = rad_tt_clamp_dev(dev_id);
        std::lock_guard<std::mutex> elk(g_tt_exec_mtx[ld]);
        rad_tt_ensure_awake_locked(ld);
        auto& cq = dev->mesh_command_queue(0);
        uint32_t g_addr = static_cast<uint32_t>(slot.gate_buf->address());
        uint32_t u_addr = static_cast<uint32_t>(slot.up_buf->address());
        uint32_t d_addr = static_cast<uint32_t>(slot.down_buf->address());
        int pad_embd = kt_gu * 32;

        for (int b0 = 0; b0 < batch; b0 += max_chunk) {
            int cur_b = std::min(max_chunk, batch - b0);
            CachedFusedMoePlan* plan = rad_tt_get_fused_moe_plan(
                dev, dev_id, slot.gate_buf, slot.up_buf, slot.down_buf,
                kt_gu, nt_gu, topk, cur_b, act_kind, slot.is_bfp4);

            for (int bi = 0; bi < cur_b; ++bi) {
                const float* xb = x_f32 + static_cast<size_t>(b0 + bi) * n_embd;
                uint16_t* dst_b = plan->a_host.data() + static_cast<size_t>(bi) * pad_embd;
                for (int c = 0; c < n_embd; ++c) dst_b[c] = f32_to_bf16(xb[c]);
                for (int c = n_embd; c < pad_embd; ++c) dst_b[c] = 0u;
            }

            Program& gu_prog = plan->wl_gu.get_programs().at(plan->device_range);
            Program& dn_prog = plan->wl_dn.get_programs().at(plan->device_range);
            auto& gu_ca = GetCommonRuntimeArgs(gu_prog, plan->gu_rd_kernel);
            auto& dn_rd_ca = GetCommonRuntimeArgs(dn_prog, plan->dn_rd_kernel);
            auto& dn_cp_ca = GetCommonRuntimeArgs(dn_prog, plan->dn_cp_kernel);
            gu_ca[0] = g_addr;
            gu_ca[1] = u_addr;
            dn_rd_ca[0] = d_addr;
            for (int bi = 0; bi < cur_b; ++bi) {
                const int32_t* ib = itop + static_cast<size_t>(b0 + bi) * topk;
                const float* wb = wtop + static_cast<size_t>(b0 + bi) * topk;
                for (int s = 0; s < topk; ++s) {
                    int idx = bi * topk + s;
                    int e = ib[s];
                    uint32_t eid = static_cast<uint32_t>((e >= 0 && e < slot.n_exp) ? e : 0);
                    uint32_t wbits = 0u;
                    float wv = wb[s];
                    std::memcpy(&wbits, &wv, 4);
                    gu_ca[2 + idx] = eid;
                    dn_rd_ca[1 + idx] = eid;
                    dn_cp_ca[idx] = wbits;
                }
            }

            distributed::EnqueueWriteMeshBuffer(cq, plan->buf_a_rm, plan->a_host, false);
            distributed::EnqueueMeshWorkload(cq, plan->wl_gu, false);
            distributed::EnqueueMeshWorkload(cq, plan->wl_dn, false);
            distributed::EnqueueReadMeshBuffer(cq, plan->c_host, plan->buf_c_rm, true);

            for (int bi = 0; bi < cur_b; ++bi) {
                float* ob = out_f32 + static_cast<size_t>(b0 + bi) * n_embd;
                const uint16_t* src_b = plan->c_host.data() + static_cast<size_t>(bi) * pad_embd;
                for (int c = 0; c < n_embd; ++c) ob[c] = bf16_to_f32(src_b[c]);
            }
        }
        g_tt_last_act_ms[dev_id].store(rad_tt_now_ms(), std::memory_order_relaxed);
        return 0;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "rad-tt EXCEPTION in moe(batch=%d,topk=%d): %s\n", batch, topk, e.what());
        std::fflush(stderr);
        return -1;
    }
#else
    (void)dev_id;
    (void)moe_handle;
    (void)act_kind;
    return -1;
#endif
}

int rad_tt_free_weights_dev(int64_t handle) {
#ifdef RAD_WITH_TT_METAL
    std::lock_guard<std::mutex> lk(g_tt_wt_mtx);
    auto it = g_tt_weights.find(handle);
    if (it == g_tt_weights.end()) return -1;
    int ld = rad_tt_clamp_dev(it->second.dev_id);
    if (it->second.is_l1) {
        if (g_tt_l1_allocated_dev[ld] >= it->second.n_bytes) {
            g_tt_l1_allocated_dev[ld] -= it->second.n_bytes;
        }
    } else if (g_tt_dram_allocated_dev[ld] >= it->second.n_bytes) {
        g_tt_dram_allocated_dev[ld] -= it->second.n_bytes;
    }
    g_tt_weights.erase(it);
    return 0;
#else
    (void)handle;
    return -1;
#endif
}

uint64_t rad_tt_dram_bytes_allocated() {
#ifdef RAD_WITH_TT_METAL
    std::lock_guard<std::mutex> lk(g_tt_wt_mtx);
    uint64_t sum = 0;
    for (int i = 0; i < 8; ++i) sum += g_tt_dram_allocated_dev[i];
    return sum;
#else
    return 0;
#endif
}

int rad_tt_matmul_resident_dev(
    int dev_id,
    const float* a,
    int64_t weight_handle,
    float* c,
    int m,
    int k,
    int n,
    int fuse_silu
) {
    if (!a || !c || m <= 0 || k <= 0 || n <= 0) return -1;
#ifdef RAD_WITH_TT_METAL
    std::shared_ptr<tt::tt_metal::distributed::MeshBuffer> buf_b;
    bool is_bfp4 = false;
    bool is_l1 = false;
    uint32_t nt_total = 0;
    {
        std::lock_guard<std::mutex> lk(g_tt_wt_mtx);
        auto it = g_tt_weights.find(weight_handle);
        if (it == g_tt_weights.end()) return -1;
        buf_b = it->second.buf;
        is_bfp4 = it->second.is_bfp4;
        is_l1 = it->second.is_l1;
        nt_total = static_cast<uint32_t>(it->second.nt_total);
    }
    auto dev = rad_tt_get_device(dev_id);
    if (!dev || !buf_b) return -1;
    return rad_tt_matmul_buf_metalium_ext(dev, dev_id, a, buf_b, c, m, k, n, fuse_silu, is_bfp4, is_l1, 0u, nt_total);
#else
    (void)dev_id;
    (void)weight_handle;
    (void)fuse_silu;
    return -1;
#endif
}

int rad_tt_matmul_pair_resident_dev(
    int dev_id,
    const float* a,
    int64_t h0,
    int64_t h1,
    float* c0,
    float* c1,
    int m,
    int k,
    int n0,
    int n1
) {
    if (!a || !c0 || !c1 || m <= 0 || k <= 0 || n0 <= 0 || n1 <= 0) return -1;
#ifdef RAD_WITH_TT_METAL
    RadTtWeightSlot s0, s1;
    {
        std::lock_guard<std::mutex> lk(g_tt_wt_mtx);
        auto i0 = g_tt_weights.find(h0);
        auto i1 = g_tt_weights.find(h1);
        if (i0 == g_tt_weights.end() || i1 == g_tt_weights.end()) return -1;
        s0 = i0->second;
        s1 = i1->second;
    }
    auto dev = rad_tt_get_device(dev_id);
    if (!dev || !s0.buf || !s1.buf) return -1;
    using namespace tt::tt_metal;
    try {
        int ld = rad_tt_clamp_dev(dev_id);
        std::lock_guard<std::mutex> elk(g_tt_exec_mtx[ld]);
        rad_tt_ensure_awake_locked(ld);
        int mt = (m + 31) / 32;
        int kt = (k + 31) / 32;
        int nt0 = (n0 + 31) / 32;
        int nt1 = (n1 + 31) / 32;
        CachedMatmulPlan* p0 = rad_tt_get_matmul_plan(dev, dev_id, s0.buf, m, mt, kt, nt0, s0.is_bfp4, s0.is_l1, false);
        CachedMatmulPlan* p1 = rad_tt_get_matmul_plan(dev, dev_id, s1.buf, m, mt, kt, nt1, s1.is_bfp4, s1.is_l1, false);
        if (p0->compact_rm) {
            rad_tt_pack_compact_a_rm(a, m, k, kt, p0->a_host);
        } else {
            rad_tt_tilize_bf16_into(a, m, k, mt, kt, p0->a_host);
        }
        auto& cq = dev->mesh_command_queue(0);
        distributed::EnqueueWriteMeshBuffer(cq, p0->buf_a, p0->a_host, false);
        if (p1 == p0) {
            Program& prog = p0->workload.get_programs().at(p0->device_range);
            auto& ca = GetCommonRuntimeArgs(prog, p0->rd_kernel);
            ca[0] = static_cast<uint32_t>(s0.buf->address());
            ca[1] = 0u;
            ca[2] = static_cast<uint32_t>(s0.nt_total > 0 ? s0.nt_total : nt0);
            distributed::EnqueueMeshWorkload(cq, p0->workload, false);
            distributed::EnqueueReadMeshBuffer(cq, p0->c_host, p0->buf_c, true);
            if (p0->compact_rm) rad_tt_unpack_compact_c_rm(p0->c_host, c0, m, n0, nt0);
            else rad_tt_untilize_bf16(p0->c_host, c0, m, n0, nt0);
            ca[0] = static_cast<uint32_t>(s1.buf->address());
            ca[1] = 0u;
            ca[2] = static_cast<uint32_t>(s1.nt_total > 0 ? s1.nt_total : nt1);
            distributed::EnqueueMeshWorkload(cq, p0->workload, false);
            distributed::EnqueueReadMeshBuffer(cq, p0->c_host, p0->buf_c, true);
            if (p0->compact_rm) rad_tt_unpack_compact_c_rm(p0->c_host, c1, m, n1, nt1);
            else rad_tt_untilize_bf16(p0->c_host, c1, m, n1, nt1);
        } else {
            p1->a_host = p0->a_host;
            distributed::EnqueueWriteMeshBuffer(cq, p1->buf_a, p1->a_host, false);
            Program& prog0 = p0->workload.get_programs().at(p0->device_range);
            auto& ca0 = GetCommonRuntimeArgs(prog0, p0->rd_kernel);
            ca0[0] = static_cast<uint32_t>(s0.buf->address());
            ca0[1] = 0u;
            ca0[2] = static_cast<uint32_t>(s0.nt_total > 0 ? s0.nt_total : nt0);
            distributed::EnqueueMeshWorkload(cq, p0->workload, false);
            Program& prog1 = p1->workload.get_programs().at(p1->device_range);
            auto& ca1 = GetCommonRuntimeArgs(prog1, p1->rd_kernel);
            ca1[0] = static_cast<uint32_t>(s1.buf->address());
            ca1[1] = 0u;
            ca1[2] = static_cast<uint32_t>(s1.nt_total > 0 ? s1.nt_total : nt1);
            distributed::EnqueueMeshWorkload(cq, p1->workload, false);
            distributed::EnqueueReadMeshBuffer(cq, p0->c_host, p0->buf_c, true);
            distributed::EnqueueReadMeshBuffer(cq, p1->c_host, p1->buf_c, true);
            if (p0->compact_rm) rad_tt_unpack_compact_c_rm(p0->c_host, c0, m, n0, nt0);
            else rad_tt_untilize_bf16(p0->c_host, c0, m, n0, nt0);
            if (p1->compact_rm) rad_tt_unpack_compact_c_rm(p1->c_host, c1, m, n1, nt1);
            else rad_tt_untilize_bf16(p1->c_host, c1, m, n1, nt1);
        }
        g_tt_last_act_ms[dev_id].store(rad_tt_now_ms(), std::memory_order_relaxed);
        return 0;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "rad-tt EXCEPTION in matmul_pair(m=%d,k=%d,n0=%d,n1=%d): %s\n", m, k, n0, n1, e.what());
        std::fflush(stderr);
        return -1;
    }
#else
    (void)dev_id;
    (void)h0;
    (void)h1;
    return -1;
#endif
}

int rad_tt_tp2_topology_probe(int dev0, int dev1, int* out_link_kind, int* out_active_eth_ports) {
    if (!out_link_kind || !out_active_eth_ports) return -1;
    *out_link_kind = 0;
    *out_active_eth_ports = 0;
    RadTtEthLinkInfo links[8];
    int n = rad_tt_eth_link_status(dev0, links, 8);
    int up = 0;
    for (int i = 0; i < n; ++i) {
        if (links[i].link_up != 0) ++up;
    }
    if (up > 0) {
        *out_link_kind = 2;
        *out_active_eth_ports = up;
        return 0;
    }
#ifdef RAD_WITH_TT_METAL
    int n_avail = static_cast<int>(tt::tt_metal::GetNumAvailableDevices());
    if (n_avail >= 2 && dev0 >= 0 && dev1 >= 0 && dev0 < n_avail && dev1 < n_avail) {
        *out_link_kind = 1;
        *out_active_eth_ports = 0;
        return 0;
    }
#else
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
    if (auto dev = rad_tt_get_device(dev_id)) {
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
    if (auto dev = rad_tt_get_device(dev_id)) {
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
        if (auto dev = rad_tt_get_device(dev_id)) {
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
    if (!x || !weight || seq <= 0 || dim <= 0 || head_dim <= 0) return -1;
    int n_heads = dim / head_dim;
#ifdef RAD_WITH_TT_METAL
    if (dev_id >= 0 && cos_tab && sin_tab && n_heads > 0) {
        if (rad_tt_bh_rmsnorm_rope(dev_id, x, weight, cos_tab, sin_tab, seq, n_heads, head_dim, eps) == 0) {
            return 0;
        }
    }
#else
    (void)dev_id;
#endif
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
    if (!q || !k || !v || !out || seq_q <= 0 || seq_kv <= 0 || head_dim <= 0) return -1;
#ifdef RAD_WITH_TT_METAL
    if (dev_id >= 0) {
        if (rad_tt_bh_sdpa(dev_id, q, k, v, out, seq_q, seq_kv, 1, 1, head_dim, causal) == 0) {
            return 0;
        }
    }
#else
    (void)dev_id;
#endif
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
    if (g_tt_mesh_1x2_active.load(std::memory_order_acquire)) {
        return rad_tt_tp2_ccl_metalium(dev0, dev1, chip0, chip1, count);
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
    if (!in0 || !in1 || !out0 || !out1 || total_count <= 0 || (total_count & 1) != 0) return -1;
    int half = total_count / 2;
#ifdef RAD_WITH_TT_METAL
    if (g_tt_mesh_1x2_active.load(std::memory_order_acquire)) {
        std::vector<float> t0(in0, in0 + total_count);
        std::vector<float> t1(in1, in1 + total_count);
        if (rad_tt_tp2_ccl_metalium(dev0, dev1, t0.data(), t1.data(), total_count) == 0) {
            std::memcpy(out0, t0.data(), static_cast<size_t>(half) * sizeof(float));
            std::memcpy(out1, t1.data() + half, static_cast<size_t>(half) * sizeof(float));
            return 0;
        }
    }
#else
    (void)dev0;
    (void)dev1;
#endif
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
    if (!shard0 || !shard1 || !out0 || !out1 || shard_count <= 0) return -1;
#ifdef RAD_WITH_TT_METAL
    if (g_tt_mesh_1x2_active.load(std::memory_order_acquire)) {
        int total = shard_count * 2;
        std::vector<float> t0(static_cast<size_t>(total), 0.0f);
        std::vector<float> t1(static_cast<size_t>(total), 0.0f);
        std::memcpy(t0.data(), shard0, static_cast<size_t>(shard_count) * sizeof(float));
        std::memcpy(t1.data() + shard_count, shard1, static_cast<size_t>(shard_count) * sizeof(float));
        if (rad_tt_tp2_ccl_metalium(dev0, dev1, t0.data(), t1.data(), total) == 0) {
            std::memcpy(out0, t0.data(), static_cast<size_t>(total) * sizeof(float));
            std::memcpy(out1, t1.data(), static_cast<size_t>(total) * sizeof(float));
            return 0;
        }
    }
#else
    (void)dev0;
    (void)dev1;
#endif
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
    if (!src0 || !dst1 || count <= 0) return -1;
#ifdef RAD_WITH_TT_METAL
    if (g_tt_mesh_1x2_active.load(std::memory_order_acquire)) {
        std::vector<float> t0(src0, src0 + count);
        std::vector<float> t1(static_cast<size_t>(count), 0.0f);
        if (rad_tt_tp2_ccl_metalium(dev0, dev1, t0.data(), t1.data(), count) == 0) {
            std::memcpy(dst1, t1.data(), static_cast<size_t>(count) * sizeof(float));
            return 0;
        }
    }
#else
    (void)dev0;
    (void)dev1;
#endif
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
    if (!x || !out || seq <= 0 || dim <= 0 || head_dim <= 0) return -1;
#ifdef RAD_WITH_TT_METAL
    if (dev_id >= 0) {
        if (rad_tt_bh_dit_adaln_mrope(dev_id, x, shift, scale, gate, residual, cos_tab, sin_tab, out, seq, dim, head_dim, norm_kind, eps) == 0) {
            return 0;
        }
    }
#else
    (void)dev_id;
#endif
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
    if (!q_txt || !k_txt || !v_txt || !q_img || !k_img || !v_img || !out_txt || !out_img) return -1;
    if (seq_txt <= 0 || seq_img <= 0 || n_head <= 0 || dh <= 0) return -1;
#ifdef RAD_WITH_TT_METAL
    if (dev_id >= 0) {
        int tot = seq_txt + seq_img;
        size_t row_elems = static_cast<size_t>(n_head) * dh;
        std::vector<float> q_cat(static_cast<size_t>(tot) * row_elems);
        std::vector<float> k_cat(static_cast<size_t>(tot) * row_elems);
        std::vector<float> v_cat(static_cast<size_t>(tot) * row_elems);
        std::vector<float> o_cat(static_cast<size_t>(tot) * row_elems);
        std::memcpy(q_cat.data(), q_txt, static_cast<size_t>(seq_txt) * row_elems * sizeof(float));
        std::memcpy(q_cat.data() + static_cast<size_t>(seq_txt) * row_elems, q_img, static_cast<size_t>(seq_img) * row_elems * sizeof(float));
        std::memcpy(k_cat.data(), k_txt, static_cast<size_t>(seq_txt) * row_elems * sizeof(float));
        std::memcpy(k_cat.data() + static_cast<size_t>(seq_txt) * row_elems, k_img, static_cast<size_t>(seq_img) * row_elems * sizeof(float));
        std::memcpy(v_cat.data(), v_txt, static_cast<size_t>(seq_txt) * row_elems * sizeof(float));
        std::memcpy(v_cat.data() + static_cast<size_t>(seq_txt) * row_elems, v_img, static_cast<size_t>(seq_img) * row_elems * sizeof(float));
        if (rad_tt_bh_sdpa(dev_id, q_cat.data(), k_cat.data(), v_cat.data(), o_cat.data(), tot, tot, n_head, n_head, dh, 0) == 0) {
            std::memcpy(out_txt, o_cat.data(), static_cast<size_t>(seq_txt) * row_elems * sizeof(float));
            std::memcpy(out_img, o_cat.data() + static_cast<size_t>(seq_txt) * row_elems, static_cast<size_t>(seq_img) * row_elems * sizeof(float));
            return 0;
        }
    }
#else
    (void)dev_id;
#endif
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
    if (!q0 || !k0 || !v0 || !q1 || !k1 || !v1 || !out0 || !out1) return -1;
    if (seq0 <= 0 || seq1 <= 0 || n_head <= 0 || dh <= 0) return -1;
#ifdef RAD_WITH_TT_METAL
    if (g_tt_mesh_1x2_active.load(std::memory_order_acquire) && seq0 == seq1) {
        size_t kv_elems = static_cast<size_t>(seq0) * static_cast<size_t>(n_head) * static_cast<size_t>(dh);
        std::vector<float> k_all0(kv_elems * 2u);
        std::vector<float> k_all1(kv_elems * 2u);
        std::vector<float> v_all0(kv_elems * 2u);
        std::vector<float> v_all1(kv_elems * 2u);
        if (rad_tt_tp2_allgather_f32_dev(dev0, dev1, k0, k1, k_all0.data(), k_all1.data(), static_cast<int>(kv_elems)) == 0
            && rad_tt_tp2_allgather_f32_dev(dev0, dev1, v0, v1, v_all0.data(), v_all1.data(), static_cast<int>(kv_elems)) == 0) {
            int tot_kv = seq0 + seq1;
            int rc0 = rad_tt_bh_sdpa(dev0, q0, k_all0.data(), v_all0.data(), out0, seq0, tot_kv, n_head, n_head, dh, 0);
            int rc1 = rad_tt_bh_sdpa(dev1, q1, k_all1.data(), v_all1.data(), out1, seq1, tot_kv, n_head, n_head, dh, 0);
            if (rc0 == 0 && rc1 == 0) return 0;
        }
    }
#else
    (void)dev0;
    (void)dev1;
#endif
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
    if (!x || !conv_w || !out || c_in <= 0 || h <= 0 || w <= 0 || groups <= 0 || c_out <= 0 || kh <= 0 || kw <= 0 || stride <= 0) return -1;
#ifdef RAD_WITH_TT_METAL
    if (dev_id >= 0) {
        if (rad_tt_bh_vae_gn_silu_conv2d(dev_id, x, gn_w, gn_b, conv_w, conv_b, out, c_in, h, w, groups, c_out, kh, kw, stride, pad, eps, fuse_silu) == 0) {
            return 0;
        }
    }
#else
    (void)dev_id;
#endif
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
#ifdef RAD_WITH_TT_METAL
        if (dev_id >= 0) {
            if (rad_tt_bh_sdpa(dev_id, q_rot.data(), k_rot.data(), v, out, seq, seq, n_head, n_head, dh, 0) == 0) {
                return 0;
            }
        }
#endif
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
