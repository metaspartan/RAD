#import "rad_metal_rt.h"
#import "rad_metal_shaders.h"
#import "rad_ane.h"
#import <Metal/Metal.h>
#import <MetalPerformanceShaders/MetalPerformanceShaders.h>
#import <Foundation/Foundation.h>
#include <IOKit/IOKitLib.h>
#include <mach/mach.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <signal.h>
#include <unistd.h>
#include <algorithm>
#include <atomic>
#include <map>
#include <mutex>
#include <string>
#include <unordered_map>
#include <vector>

struct BufEntry {
    uintptr_t base;
    size_t len;
    id<MTLBuffer> buf;
};

struct MtlOp {
    int kind;
    const char* name;
    id<MTLComputePipelineState> pso;
    uint32_t gx, gy, gz;
    uint32_t tx, ty, tz;
    int n_bufs;
    id<MTLBuffer> bufs[24];
    NSUInteger offs[24];
    uint8_t params[512];
    std::vector<uint8_t> ext_params;
    size_t params_size;
    size_t tg_mem_bytes;
    id<MTLBuffer> blit_src;
    NSUInteger blit_src_off;
    id<MTLBuffer> blit_dst;
    NSUInteger blit_dst_off;
    size_t blit_bytes;
    id<MTLBuffer> ind_buf;
    NSUInteger ind_off;
    std::vector<id<MTLBuffer>> res_bufs;
    int res_write = 0;
};

struct Mtl4FastOp {
    int kind;
    __unsafe_unretained id<MTLComputePipelineState> pso;
    uint32_t gx, gy, gz;
    uint32_t tx, ty, tz;
    int n_addrs;
    uint64_t addrs[25];
    size_t tg_mem_bytes;
    uint64_t ind_addr;
    __unsafe_unretained id<MTLBuffer> blit_src;
    NSUInteger blit_src_off;
    __unsafe_unretained id<MTLBuffer> blit_dst;
    NSUInteger blit_dst_off;
    size_t blit_bytes;
};

struct RadMtlGraph {
    std::vector<MtlOp> ops;
#if defined(__MAC_OS_X_VERSION_MAX_ALLOWED) && __MAC_OS_X_VERSION_MAX_ALLOWED >= 260000
    std::vector<Mtl4FastOp> m4_ops;
    id<MTLBuffer> m4_param_buf = nil;
    bool m4_ready = false;
#endif
};

static constexpr int kMtl4Slots = 4;
static constexpr size_t kMtl4ParamSize = 4u * 1024u * 1024u;

struct RadMtlStream {
    std::recursive_mutex mtx;
    id<MTLCommandBuffer> cmd = nil;
    id<MTLCommandBuffer> last_committed = nil;
    id<MTLComputeCommandEncoder> enc = nil;
    id<MTLBlitCommandEncoder> blit_enc = nil;
    id<MTLComputePipelineState> last_pso = nil;
    id<MTLBuffer> last_ind_buf = nil;
    bool capturing = false;
    RadMtlGraph* cap_graph = nullptr;
    uint32_t op_count = 0;
    int concurrent_depth = 0;
    bool enc_concurrent = false;
    bool enc_has_op = false;
    bool no_barrier_next = false;
#if defined(__MAC_OS_X_VERSION_MAX_ALLOWED) && __MAC_OS_X_VERSION_MAX_ALLOWED >= 260000
    id m4_alloc[kMtl4Slots] = {};
    id m4_cb[kMtl4Slots] = {};
    id<MTLBuffer> m4_param_buf[kMtl4Slots] = {};
    uint64_t m4_slot_val[kMtl4Slots] = {};
    int m4_slot = 0;
    id m4_arg_tbl = nil;
    id m4_enc = nil;
    id<MTLSharedEvent> m4_event = nil;
    uint64_t m4_next_val = 1;
    uint64_t m4_last_submitted = 0;
    size_t m4_param_off = 0;
    bool m4_recording = false;
    int m4_last_stage = 0;
    bool m4_inited = false;
#endif
};

static id<MTLDevice> g_dev = nil;
static id<MTLCommandQueue> g_queue = nil;
#if defined(__MAC_OS_X_VERSION_MAX_ALLOWED) && __MAC_OS_X_VERSION_MAX_ALLOWED >= 260000
static id g_mtl4_queue = nil;
#endif
static int g_use_mtl4 = 0;
static id g_res_set = nil;
static std::mutex g_res_mtx;
static size_t g_res_bytes = 0;
static size_t g_res_limit = 0;
static bool g_res_dirty = false;
static bool g_res_all_covered = true;
static id<MTLLibrary> g_lib = nil;
static id<MTLLibrary> g_nax_lib = nil;
static id<MTLBuffer> g_dummy_buf = nil;
static id<MTLBuffer> g_stage_buf = nil;
static std::mutex g_stage_mtx;
static size_t g_stage_off = 0;
static uint64_t g_stage_gen = 0;
static constexpr size_t kStageBufSize = 16u * 1024u * 1024u;

static inline uint32_t rad_mtl_cb_max_ops() {
    static uint32_t cb_max_ops = 0u;
    if (cb_max_ops == 0u) {
        const char* ev = getenv("RAD_MTL_CB_MAX_OPS");
        long def_v = g_use_mtl4 ? 48L : 26L;
        long v = ev ? strtol(ev, nullptr, 10) : def_v;
        if (v < 16L) v = 16L;
        if (v > 8192L) v = 8192L;
        cb_max_ops = (uint32_t)v;
    }
    return cb_max_ops;
}

static inline int rad_mtl4_vis_mode() {
    static int m = -1;
    if (m < 0) {
        const char* e = getenv("RAD_MTL4_VIS");
        m = (e && strcmp(e, "none") == 0) ? 0 : 1;
    }
    return m;
}
static int g_apple_family = 0;
static int g_gpu_cores = 0;
static int g_has_metal4 = 0;
static int g_metal4_minor = -1;
static int g_has_nax = 0;
static std::atomic<uint64_t> g_dispatch_gen{1};
static RadMtlStream g_default_stream;
static std::mutex g_streams_mtx;
static std::vector<RadMtlStream*> g_streams;
static std::mutex g_alloc_mtx;
static std::map<uintptr_t, BufEntry> g_allocs;
static std::unordered_map<uintptr_t, int> g_nocopy_refs;
static std::atomic<uint64_t> g_alloc_gen{1};
static std::mutex g_pso_mtx;
static std::unordered_map<std::string, id<MTLComputePipelineState>> g_psos;
static std::once_flag g_init_once;
static int g_last_err = 0;
static int g_profile = -1;
static std::mutex g_prof_mtx;
static std::unordered_map<std::string, std::pair<uint64_t, double>> g_prof_stats;

static volatile sig_atomic_t g_prof_dump_req = 0;
static void prof_sig_handler(int sig) { (void)sig; g_prof_dump_req = 1; }

static void dump_profile() {
    if (g_profile != 1 || g_prof_stats.empty()) return;
    std::vector<std::pair<std::string, std::pair<uint64_t, double>>> v(g_prof_stats.begin(), g_prof_stats.end());
    std::sort(v.begin(), v.end(), [](const auto& a, const auto& b) { return a.second.second > b.second.second; });
    double tot = 0.0;
    for (const auto& kv : v) tot += kv.second.second;
    fprintf(stderr, "\n=== RAD METAL PROFILE (total=%.2f ms) ===\n", tot);
    for (size_t i = 0; i < v.size() && i < 30; ++i) {
        double ms = v[i].second.second;
        uint64_t cnt = v[i].second.first;
        fprintf(stderr, "  %-34s %7.2f ms (%5.1f%%)  calls=%6llu  avg=%6.3f ms\n",
                v[i].first.c_str(), ms, tot > 0 ? 100.0 * ms / tot : 0.0,
                (unsigned long long)cnt, ms / (double)cnt);
    }
    fflush(stderr);
}

static std::mutex g_scratch_mtx;
static void* g_arg_scratch = nullptr;
static size_t g_arg_scratch_sz = 0;

static inline RadMtlStream* get_stream(hipStream_t s) {
    return s ? reinterpret_cast<RadMtlStream*>(s) : &g_default_stream;
}

static int probe_gpu_cores(uint64_t reg_id) {
    int cores = 0;
    auto read_prop = [&](io_registry_entry_t e) {
        if (!e) return false;
        CFTypeRef val = IORegistryEntryCreateCFProperty(e, CFSTR("gpu-core-count"), kCFAllocatorDefault, 0);
        if (val) {
            int64_t n = 0;
            if (CFGetTypeID(val) == CFNumberGetTypeID() &&
                CFNumberGetValue((CFNumberRef)val, kCFNumberSInt64Type, &n) && n > 0 && n <= 4096) {
                cores = (int)n;
            }
            CFRelease(val);
        }
        return cores > 0;
    };
    io_registry_entry_t entry = IOServiceGetMatchingService(kIOMainPortDefault, IORegistryEntryIDMatching(reg_id));
    for (int d = 0; entry && d < 4 && !read_prop(entry); ++d) {
        io_registry_entry_t parent = MACH_PORT_NULL;
        if (IORegistryEntryGetParentEntry(entry, kIOServicePlane, &parent) != KERN_SUCCESS) parent = MACH_PORT_NULL;
        IOObjectRelease(entry);
        entry = parent;
    }
    if (entry) IOObjectRelease(entry);
    if (!cores) {
        io_registry_entry_t acc = IOServiceGetMatchingService(kIOMainPortDefault, IOServiceMatching("IOAccelerator"));
        if (acc) {
            read_prop(acc);
            IOObjectRelease(acc);
        }
    }
    return cores;
}

static void init_impl() {
    const char* pe = getenv("RAD_MTL_PROFILE");
    g_profile = (pe && strcmp(pe, "1") == 0) ? 1 : 0;
    if (g_profile == 1) {
        atexit(dump_profile);
        signal(SIGUSR1, prof_sig_handler);
    }
    @autoreleasepool {
        g_dev = MTLCreateSystemDefaultDevice();
        if (!g_dev) {
            fprintf(stderr, "[rad-metal] FATAL: no Metal device found\n");
            abort();
        }
        g_queue = [g_dev newCommandQueue];
        if (@available(macOS 15.0, *)) {
            const char* res_env = getenv("RAD_MTL_RESIDENCY");
            if (!res_env || strcmp(res_env, "0") != 0) {
                MTLResidencySetDescriptor* rdesc = [[MTLResidencySetDescriptor alloc] init];
                rdesc.initialCapacity = 4096;
                NSError* rerr = nil;
                id<MTLResidencySet> rset = [g_dev newResidencySetWithDescriptor:rdesc error:&rerr];
                if (rset) {
                    [rset commit];
                    [rset requestResidency];
                    [g_queue addResidencySet:rset];
                    g_res_set = rset;
                    g_res_limit = (size_t)((double)g_dev.recommendedMaxWorkingSetSize * 0.90);
                }
            }
        }
        g_dummy_buf = [g_dev newBufferWithLength:256 options:MTLResourceStorageModeShared];
        memset(g_dummy_buf.contents, 0, 256);
        g_stage_buf = [g_dev newBufferWithLength:kStageBufSize options:MTLResourceStorageModeShared];
        g_stage_off = 0;
        if (@available(macOS 15.0, *)) {
            if (g_res_set != nil) {
                std::lock_guard<std::mutex> rlk(g_res_mtx);
                [(id<MTLResidencySet>)g_res_set addAllocation:g_dummy_buf];
                [(id<MTLResidencySet>)g_res_set addAllocation:g_stage_buf];
                g_res_bytes += 256u + kStageBufSize;
                g_res_dirty = true;
            }
        }

        int fam = 0;
        for (int next = 7; next <= 16; ++next) {
            if ([g_dev supportsFamily:(MTLGPUFamily)(1000 + next)]) fam = next;
            else break;
        }
        g_apple_family = fam;
        g_gpu_cores = probe_gpu_cores(g_dev.registryID);

        MTLCompileOptions* opts = [[MTLCompileOptions alloc] init];
        if (@available(macOS 15.0, *)) {
            opts.mathMode = MTLMathModeFast;
            opts.languageVersion = MTLLanguageVersion3_2;
        } else if (@available(macOS 14.0, *)) {
            opts.languageVersion = MTLLanguageVersion3_1;
        }
        NSString* src = [NSString stringWithUTF8String:RAD_METAL_ALL_SHADERS];
        NSError* err = nil;
        g_lib = [g_dev newLibraryWithSource:src options:opts error:&err];
        if (!g_lib) {
            fprintf(stderr, "[rad-metal] FATAL: Metal shader compile failed:\n%s\n",
                    err ? err.localizedDescription.UTF8String : "unknown");
            abort();
        }

        NSOperatingSystemVersion os_ver = NSProcessInfo.processInfo.operatingSystemVersion;
        const char* nax_env = getenv("RAD_NAX");
        bool nax_disabled = (nax_env && strcmp(nax_env, "0") == 0);
        bool nax_forced = (nax_env && strcmp(nax_env, "force") == 0);
        if (os_ver.majorVersion >= 26 && !nax_disabled) {
            NSString* nax_src = [NSString stringWithUTF8String:RAD_METAL_NAX_SHADERS];
            const char* mver_env = getenv("RAD_METAL_VERSION");
            int max_minor = (os_ver.majorVersion >= 28) ? 2 : ((os_ver.majorVersion >= 27) ? 1 : 0);
            if (mver_env && strcmp(mver_env, "4.0") == 0) {
                max_minor = 0;
            } else if (mver_env && strcmp(mver_env, "4.1") == 0) {
                max_minor = 1;
            } else if (mver_env && strcmp(mver_env, "4.2") == 0) {
                max_minor = 2;
            }
            NSError* nax_err = nil;
            for (int minor = max_minor; minor >= 0 && !g_nax_lib; --minor) {
                MTLCompileOptions* opts4 = [[MTLCompileOptions alloc] init];
                if (@available(macOS 15.0, *)) {
                    opts4.mathMode = MTLMathModeFast;
                }
                NSUInteger lang4 = (4u << 16) + (NSUInteger)minor;
                opts4.languageVersion = (MTLLanguageVersion)lang4;
                nax_err = nil;
                g_nax_lib = [g_dev newLibraryWithSource:nax_src options:opts4 error:&nax_err];
                if (g_nax_lib) {
                    g_has_metal4 = 1;
                    g_metal4_minor = minor;
                    if (g_apple_family >= 10 || nax_forced) {
                        g_has_nax = 1;
                    }
                }
            }
            if (!g_nax_lib && nax_err) {
                fprintf(stderr, "[rad-metal] Metal 4 NAX shaders skipped: %s\n",
                        nax_err.localizedDescription.UTF8String);
            }
        }

        if (g_has_metal4) {
#if defined(__MAC_OS_X_VERSION_MAX_ALLOWED) && __MAC_OS_X_VERSION_MAX_ALLOWED >= 260000
            if (@available(macOS 26.0, *)) {
                const char* m4_env = getenv("RAD_MTL4");
                bool m4_off = (m4_env && strcmp(m4_env, "0") == 0);
                if (!m4_off && g_profile != 1 && g_res_set != nil) {
                    id<MTL4CommandQueue> q4 = [g_dev newMTL4CommandQueue];
                    if (q4) {
                        [q4 addResidencySet:(id<MTLResidencySet>)g_res_set];
                        g_mtl4_queue = q4;
                        g_use_mtl4 = 1;
                        std::lock_guard<std::mutex> rlk(g_res_mtx);
                        g_res_limit = (size_t)((double)g_dev.recommendedMaxWorkingSetSize * 0.98);
                    }
                }
            }
#endif
            printf("[rad-metal] device=%s family=Apple%d cores=%d unified=%d maxWorkingSet=%.1fGB metal4=4.%d rt=%s nax=%d ane=%d\n",
                   g_dev.name.UTF8String,
                   g_apple_family,
                   g_gpu_cores,
                   (int)g_dev.hasUnifiedMemory,
                   (double)g_dev.recommendedMaxWorkingSetSize / 1e9,
                   g_metal4_minor,
                   g_use_mtl4 ? "mtl4" : "mtl3",
                   g_has_nax,
                   rad_ane_enabled());
        } else {
            printf("[rad-metal] device=%s family=Apple%d cores=%d unified=%d maxWorkingSet=%.1fGB metal4=0 nax=%d ane=%d\n",
                   g_dev.name.UTF8String,
                   g_apple_family,
                   g_gpu_cores,
                   (int)g_dev.hasUnifiedMemory,
                   (double)g_dev.recommendedMaxWorkingSetSize / 1e9,
                   g_has_nax,
                   rad_ane_enabled());
        }
        fflush(stdout);
    }
}

int rad_mtl_has_metal4(void) { rad_mtl_init(); return g_has_metal4; }
int rad_mtl_metal4_minor(void) { rad_mtl_init(); return g_metal4_minor; }
int rad_mtl_has_nax(void) { rad_mtl_init(); return g_has_nax; }
int rad_mtl_apple_family(void) { rad_mtl_init(); return g_apple_family; }
int rad_mtl_gpu_cores(void) { rad_mtl_init(); return g_gpu_cores; }
size_t rad_mtl_max_working_set_bytes(void) { rad_mtl_init(); return (size_t)g_dev.recommendedMaxWorkingSetSize; }
int rad_mtl_is_compact_nax(void) { rad_mtl_init(); return (g_has_nax && g_gpu_cores > 0 && g_gpu_cores <= 16) ? 1 : 0; }
int rad_mtl_stream_idle(hipStream_t stream) {
    rad_mtl_init();
    RadMtlStream* st = get_stream(stream);
    bool st_idle = false;
    {
        std::lock_guard<std::recursive_mutex> slk(st->mtx);
#if defined(__MAC_OS_X_VERSION_MAX_ALLOWED) && __MAC_OS_X_VERSION_MAX_ALLOWED >= 260000
        if (g_use_mtl4) {
            bool ev_done = (!st->m4_event) || (st->m4_event.signaledValue >= st->m4_last_submitted);
            st_idle = (!st->capturing && !st->m4_recording && ev_done);
        } else
#endif
        {
            st_idle = (!st->capturing && st->cmd == nil && st->last_committed == nil);
        }
    }
    if (!st_idle) return 0;
    if (st == &g_default_stream) return 1;
    std::lock_guard<std::recursive_mutex> dlk(g_default_stream.mtx);
#if defined(__MAC_OS_X_VERSION_MAX_ALLOWED) && __MAC_OS_X_VERSION_MAX_ALLOWED >= 260000
    if (g_use_mtl4) {
        bool ev_done = (!g_default_stream.m4_event) || (g_default_stream.m4_event.signaledValue >= g_default_stream.m4_last_submitted);
        return (!g_default_stream.m4_recording && ev_done) ? 1 : 0;
    }
#endif
    return (g_default_stream.cmd == nil && g_default_stream.last_committed == nil) ? 1 : 0;
}

void rad_mtl_init(void) {
    std::call_once(g_init_once, init_impl);
}

static id<MTLComputePipelineState> get_pso(const char* name) {
    rad_mtl_init();
    std::lock_guard<std::mutex> lk(g_pso_mtx);
    auto it = g_psos.find(name);
    if (it != g_psos.end()) {
        return it->second;
    }
    @autoreleasepool {
        NSString* ns = [NSString stringWithUTF8String:name];
        id<MTLFunction> fn = [g_lib newFunctionWithName:ns];
        if (!fn && g_nax_lib) {
            fn = [g_nax_lib newFunctionWithName:ns];
        }
        if (!fn) {
            fprintf(stderr, "[rad-metal] FATAL: missing kernel function %s\n", name);
            abort();
        }
        NSError* err = nil;
        id<MTLComputePipelineState> pso = [g_dev newComputePipelineStateWithFunction:fn error:&err];
        if (!pso) {
            fprintf(stderr, "[rad-metal] FATAL: pipeline error for %s: %s\n",
                    name, err ? err.localizedDescription.UTF8String : "unknown");
            abort();
        }
        g_psos.emplace(name, pso);
        return pso;
    }
}

static bool try_resolve_ptr(const void* ptr, __strong id<MTLBuffer>& out_buf, NSUInteger& out_off) {
    if (!ptr) {
        out_buf = g_dummy_buf;
        out_off = 0;
        return true;
    }
    uintptr_t addr = reinterpret_cast<uintptr_t>(ptr);
    std::lock_guard<std::mutex> lk(g_alloc_mtx);
    auto it = g_allocs.lower_bound(addr + 1);
    if (it != g_allocs.end() && addr >= it->second.base) {
        out_buf = it->second.buf;
        out_off = static_cast<NSUInteger>(addr - it->second.base);
        return true;
    }
    return false;
}

static inline void get_pso_fast(const char* name, __unsafe_unretained id<MTLComputePipelineState>& out_pso) {
    struct PsoSlot { const char* key; __unsafe_unretained id<MTLComputePipelineState> pso; };
    static thread_local PsoSlot tl_pso[256] = {};
    uint32_t idx = (uint32_t)((reinterpret_cast<uintptr_t>(name) >> 3) ^ (reinterpret_cast<uintptr_t>(name) >> 11)) & 255u;
    if (tl_pso[idx].key == name && tl_pso[idx].pso != nil) {
        out_pso = tl_pso[idx].pso;
        return;
    }
    id<MTLComputePipelineState> pso = get_pso(name);
    tl_pso[idx].key = name;
    tl_pso[idx].pso = pso;
    out_pso = pso;
}

static inline void resolve_ptr_fast(const void* ptr, __unsafe_unretained id<MTLBuffer>& out_buf, NSUInteger& out_off) {
    if (!ptr) {
        out_buf = g_dummy_buf;
        out_off = 0;
        return;
    }
    struct PtrSlot { uintptr_t base; uintptr_t end; __unsafe_unretained id<MTLBuffer> buf; };
    static thread_local PtrSlot tl_buf[16384] = {};
    static thread_local uint64_t tl_gen = 0;
    uint64_t cur_gen = g_alloc_gen.load(std::memory_order_acquire);
    if (tl_gen != cur_gen) {
        memset(tl_buf, 0, sizeof(tl_buf));
        tl_gen = cur_gen;
    }
    uintptr_t addr = reinterpret_cast<uintptr_t>(ptr);
    uint32_t idx = (uint32_t)((addr >> 6) ^ (addr >> 18)) & 16383u;
    PtrSlot& s = tl_buf[idx];
    if (addr >= s.base && addr < s.end) {
        out_buf = s.buf;
        out_off = static_cast<NSUInteger>(addr - s.base);
        return;
    }
    std::lock_guard<std::mutex> lk(g_alloc_mtx);
    auto it = g_allocs.lower_bound(addr + 1);
    if (it != g_allocs.end() && addr >= it->second.base) {
        s.base = it->second.base;
        s.end = it->second.base + it->second.len;
        s.buf = it->second.buf;
        out_buf = s.buf;
        out_off = static_cast<NSUInteger>(addr - s.base);
        return;
    }
    fprintf(stderr, "[rad-metal] FATAL: unresolved device pointer %p\n", ptr);
    abort();
}

static void resolve_ptr(const void* ptr, __strong id<MTLBuffer>& out_buf, NSUInteger& out_off) {
    if (try_resolve_ptr(ptr, out_buf, out_off)) return;
    fprintf(stderr, "[rad-metal] FATAL: unresolved device pointer %p\n", ptr);
    abort();
}

static void flush_residency_if_dirty() {
    if (@available(macOS 15.0, *)) {
        if (!g_res_set) return;
        std::lock_guard<std::mutex> rlk(g_res_mtx);
        if (g_res_dirty) {
            [(id<MTLResidencySet>)g_res_set commit];
            g_res_dirty = false;
        }
    }
}

#if defined(__MAC_OS_X_VERSION_MAX_ALLOWED) && __MAC_OS_X_VERSION_MAX_ALLOWED >= 260000
static void m4_ensure_stream(RadMtlStream* st) {
    if (st->m4_inited) return;
    if (@available(macOS 26.0, *)) {
        @autoreleasepool {
            for (int i = 0; i < kMtl4Slots; ++i) {
                st->m4_alloc[i] = [g_dev newCommandAllocator];
                st->m4_cb[i] = [g_dev newCommandBuffer];
                st->m4_param_buf[i] = [g_dev newBufferWithLength:kMtl4ParamSize options:MTLResourceStorageModeShared];
                st->m4_slot_val[i] = 0;
                if (g_res_set != nil && st->m4_param_buf[i] != nil) {
                    std::lock_guard<std::mutex> rlk(g_res_mtx);
                    [(id<MTLResidencySet>)g_res_set addAllocation:st->m4_param_buf[i]];
                    g_res_bytes += kMtl4ParamSize;
                    g_res_dirty = true;
                }
            }
            MTL4ArgumentTableDescriptor* ad = [[MTL4ArgumentTableDescriptor alloc] init];
            ad.maxBufferBindCount = 32;
            ad.maxTextureBindCount = 0;
            ad.maxSamplerStateBindCount = 0;
            ad.initializeBindings = NO;
            NSError* err = nil;
            st->m4_arg_tbl = [g_dev newArgumentTableWithDescriptor:ad error:&err];
            st->m4_event = [g_dev newSharedEvent];
            st->m4_slot = 0;
            st->m4_next_val = 1;
            st->m4_last_submitted = 0;
            st->m4_param_off = 0;
            st->m4_recording = false;
            st->m4_last_stage = 0;
            st->m4_inited = true;
        }
    }
}

static void m4_end_enc(RadMtlStream* st) {
    if (@available(macOS 26.0, *)) {
        if (st->m4_enc) {
            [(id<MTL4ComputeCommandEncoder>)st->m4_enc endEncoding];
            st->m4_enc = nil;
            st->last_pso = nil;
            st->m4_last_stage = 0;
        }
    }
}

static void m4_commit_current(RadMtlStream* st) {
    if (@available(macOS 26.0, *)) {
        if (!st->m4_recording) return;
        m4_end_enc(st);
        int sl = st->m4_slot;
        id<MTL4CommandBuffer> cb = (id<MTL4CommandBuffer>)st->m4_cb[sl];
        [cb endCommandBuffer];
        flush_residency_if_dirty();
        id<MTL4CommandQueue> q4 = (id<MTL4CommandQueue>)g_mtl4_queue;
        [q4 commit:&cb count:1];
        uint64_t v = st->m4_next_val++;
        [q4 signalEvent:st->m4_event value:v];
        st->m4_slot_val[sl] = v;
        st->m4_last_submitted = v;
        st->m4_recording = false;
        st->op_count = 0;
        st->m4_slot = (sl + 1) % kMtl4Slots;
    }
}

static void m4_ensure_enc(RadMtlStream* st) {
    if (@available(macOS 26.0, *)) {
        m4_ensure_stream(st);
        if (!st->m4_recording) {
            int sl = st->m4_slot;
            uint64_t sv = st->m4_slot_val[sl];
            if (sv > 0 && st->m4_event.signaledValue < sv) {
                [st->m4_event waitUntilSignaledValue:sv timeoutMS:60000];
            }
            id<MTL4CommandAllocator> alloc = (id<MTL4CommandAllocator>)st->m4_alloc[sl];
            [alloc reset];
            id<MTL4CommandBuffer> cb = (id<MTL4CommandBuffer>)st->m4_cb[sl];
            [cb beginCommandBufferWithAllocator:alloc];
            st->m4_param_off = 0;
            st->m4_recording = true;
            st->m4_last_stage = 0;
        }
        if (!st->m4_enc) {
            id<MTL4CommandBuffer> cb = (id<MTL4CommandBuffer>)st->m4_cb[st->m4_slot];
            id<MTL4ComputeCommandEncoder> enc = [cb computeCommandEncoder];
            [enc setArgumentTable:(id<MTL4ArgumentTable>)st->m4_arg_tbl];
            [enc barrierAfterQueueStages:(MTLStageDispatch | MTLStageBlit)
                            beforeStages:(MTLStageDispatch | MTLStageBlit)
                       visibilityOptions:MTL4VisibilityOptionDevice];
            st->m4_enc = enc;
            st->last_pso = nil;
            st->m4_last_stage = 0;
        }
    }
}

static void m4_dispatch_common(
    RadMtlStream* st,
    __unsafe_unretained id<MTLComputePipelineState> pso,
    uint32_t gx, uint32_t gy, uint32_t gz,
    uint32_t tx, uint32_t ty, uint32_t tz,
    __unsafe_unretained id<MTLBuffer>* rbufs,
    const NSUInteger* roffs,
    int n_bufs,
    const void* params,
    size_t params_size,
    size_t tg_mem_bytes,
    __unsafe_unretained id<MTLBuffer> ind_b,
    NSUInteger ind_off
) {
    if (@available(macOS 26.0, *)) {
        size_t aligned = (params && params_size > 0) ? ((params_size + 15u) & ~(size_t)15u) : 0u;
        if (aligned > 0 && st->m4_recording && st->m4_param_off + aligned > kMtl4ParamSize) {
            m4_commit_current(st);
        }
        m4_ensure_enc(st);
        id<MTL4ComputeCommandEncoder> enc = (id<MTL4ComputeCommandEncoder>)st->m4_enc;
        MTL4VisibilityOptions vis = rad_mtl4_vis_mode() ? MTL4VisibilityOptionDevice : MTL4VisibilityOptionNone;
        if (st->m4_last_stage == 2) {
            [enc barrierAfterEncoderStages:MTLStageBlit beforeEncoderStages:MTLStageDispatch visibilityOptions:MTL4VisibilityOptionDevice];
            st->no_barrier_next = false;
        } else if (st->m4_last_stage == 1) {
            if (st->concurrent_depth > 0 && st->no_barrier_next) {
                st->no_barrier_next = false;
            } else {
                [enc barrierAfterEncoderStages:MTLStageDispatch beforeEncoderStages:MTLStageDispatch visibilityOptions:vis];
            }
        } else {
            st->no_barrier_next = false;
        }
        st->m4_last_stage = 1;
        if (st->last_pso != pso) {
            [enc setComputePipelineState:pso];
            st->last_pso = pso;
        }
        id<MTL4ArgumentTable> at = (id<MTL4ArgumentTable>)st->m4_arg_tbl;
        for (int i = 0; i < n_bufs; ++i) {
            [at setAddress:(rbufs[i].gpuAddress + (uint64_t)roffs[i]) atIndex:(NSUInteger)i];
        }
        if (aligned > 0) {
            id<MTLBuffer> pbuf = st->m4_param_buf[st->m4_slot];
            size_t poff = st->m4_param_off;
            memcpy(static_cast<uint8_t*>(pbuf.contents) + poff, params, params_size);
            [at setAddress:(pbuf.gpuAddress + (uint64_t)poff) atIndex:(NSUInteger)n_bufs];
            st->m4_param_off = poff + aligned;
        }
        if (tg_mem_bytes > 0) {
            [enc setThreadgroupMemoryLength:tg_mem_bytes atIndex:0];
        }
        if (ind_b) {
            [enc dispatchThreadgroupsWithIndirectBuffer:(ind_b.gpuAddress + (uint64_t)ind_off)
                                  threadsPerThreadgroup:MTLSizeMake(tx, ty, tz)];
        } else {
            [enc dispatchThreadgroups:MTLSizeMake(gx, gy, gz)
                threadsPerThreadgroup:MTLSizeMake(tx, ty, tz)];
        }
        if (st->concurrent_depth == 0 && ++st->op_count >= rad_mtl_cb_max_ops()) {
            m4_commit_current(st);
        }
    }
}

static void m4_blit_copy_raw(RadMtlStream* st, id<MTLBuffer> src, NSUInteger so, id<MTLBuffer> dst, NSUInteger doff, size_t bytes) {
    if (@available(macOS 26.0, *)) {
        m4_ensure_enc(st);
        id<MTL4ComputeCommandEncoder> enc = (id<MTL4ComputeCommandEncoder>)st->m4_enc;
        if (st->m4_last_stage == 1) {
            [enc barrierAfterEncoderStages:MTLStageDispatch beforeEncoderStages:MTLStageBlit visibilityOptions:MTL4VisibilityOptionDevice];
        } else if (st->m4_last_stage == 2) {
            [enc barrierAfterEncoderStages:MTLStageBlit beforeEncoderStages:MTLStageBlit visibilityOptions:MTL4VisibilityOptionDevice];
        }
        st->m4_last_stage = 2;
        [enc copyFromBuffer:src sourceOffset:so toBuffer:dst destinationOffset:doff size:bytes];
        if (st->concurrent_depth == 0 && ++st->op_count >= rad_mtl_cb_max_ops()) {
            m4_commit_current(st);
        }
    }
}

static void m4_blit_zero_raw(RadMtlStream* st, id<MTLBuffer> dst, NSUInteger doff, size_t bytes) {
    if (@available(macOS 26.0, *)) {
        m4_ensure_enc(st);
        id<MTL4ComputeCommandEncoder> enc = (id<MTL4ComputeCommandEncoder>)st->m4_enc;
        if (st->m4_last_stage == 1) {
            [enc barrierAfterEncoderStages:MTLStageDispatch beforeEncoderStages:MTLStageBlit visibilityOptions:MTL4VisibilityOptionDevice];
        } else if (st->m4_last_stage == 2) {
            [enc barrierAfterEncoderStages:MTLStageBlit beforeEncoderStages:MTLStageBlit visibilityOptions:MTL4VisibilityOptionDevice];
        }
        st->m4_last_stage = 2;
        [enc fillBuffer:dst range:NSMakeRange(doff, bytes) value:0];
        if (st->concurrent_depth == 0 && ++st->op_count >= rad_mtl_cb_max_ops()) {
            m4_commit_current(st);
        }
    }
}

static void m4_compile_graph(RadMtlGraph* g) {
    if (!g_use_mtl4 || !g || g->m4_ready || g->ops.empty()) return;
    if (@available(macOS 26.0, *)) {
        @autoreleasepool {
            size_t tot_param = 256u;
            for (const auto& op : g->ops) {
                if (op.kind == 0 && op.params_size > 0) {
                    tot_param += (op.params_size + 15u) & ~(size_t)15u;
                }
            }
            id<MTLBuffer> pbuf = [g_dev newBufferWithLength:tot_param options:MTLResourceStorageModeShared];
            if (!pbuf) return;
            if (g_res_set != nil) {
                std::lock_guard<std::mutex> rlk(g_res_mtx);
                [(id<MTLResidencySet>)g_res_set addAllocation:pbuf];
                g_res_bytes += tot_param;
                g_res_dirty = true;
            }
            uint64_t pbase_gpu = pbuf.gpuAddress;
            uint8_t* pbase_cpu = static_cast<uint8_t*>(pbuf.contents);
            size_t poff = 0;
            g->m4_ops.clear();
            g->m4_ops.reserve(g->ops.size());
            for (const auto& op : g->ops) {
                Mtl4FastOp fo{};
                fo.kind = op.kind;
                if (op.kind == 0) {
                    fo.pso = op.pso;
                    fo.gx = op.gx; fo.gy = op.gy; fo.gz = op.gz;
                    fo.tx = op.tx; fo.ty = op.ty; fo.tz = op.tz;
                    int na = op.n_bufs;
                    for (int i = 0; i < op.n_bufs; ++i) {
                        fo.addrs[i] = op.bufs[i].gpuAddress + (uint64_t)op.offs[i];
                    }
                    if (op.params_size > 0) {
                        const void* pdata = op.ext_params.empty() ? (const void*)op.params : (const void*)op.ext_params.data();
                        memcpy(pbase_cpu + poff, pdata, op.params_size);
                        fo.addrs[na++] = pbase_gpu + (uint64_t)poff;
                        poff += (op.params_size + 15u) & ~(size_t)15u;
                    }
                    fo.n_addrs = na;
                    fo.tg_mem_bytes = op.tg_mem_bytes;
                    fo.ind_addr = op.ind_buf ? (op.ind_buf.gpuAddress + (uint64_t)op.ind_off) : 0ull;
                } else if (op.kind == 1) {
                    fo.blit_src = op.blit_src;
                    fo.blit_src_off = op.blit_src_off;
                    fo.blit_dst = op.blit_dst;
                    fo.blit_dst_off = op.blit_dst_off;
                    fo.blit_bytes = op.blit_bytes;
                } else if (op.kind == 2) {
                    fo.blit_dst = op.blit_dst;
                    fo.blit_dst_off = op.blit_dst_off;
                    fo.blit_bytes = op.blit_bytes;
                }
                g->m4_ops.push_back(fo);
            }
            g->m4_param_buf = pbuf;
            g->m4_ready = true;
        }
    }
}

static void m4_launch_graph(RadMtlStream* st, const RadMtlGraph* g) {
    if (@available(macOS 26.0, *)) {
        m4_ensure_enc(st);
        id<MTL4ComputeCommandEncoder> enc = (id<MTL4ComputeCommandEncoder>)st->m4_enc;
        id<MTL4ArgumentTable> at = (id<MTL4ArgumentTable>)st->m4_arg_tbl;
        MTL4VisibilityOptions vis = rad_mtl4_vis_mode() ? MTL4VisibilityOptionDevice : MTL4VisibilityOptionNone;
        size_t n = g->m4_ops.size();
        for (size_t idx = 0; idx < n; ++idx) {
            const Mtl4FastOp& fo = g->m4_ops[idx];
            if (fo.kind == 0) {
                if (st->m4_last_stage == 2) {
                    [enc barrierAfterEncoderStages:MTLStageBlit beforeEncoderStages:MTLStageDispatch visibilityOptions:MTL4VisibilityOptionDevice];
                } else if (st->m4_last_stage == 1) {
                    [enc barrierAfterEncoderStages:MTLStageDispatch beforeEncoderStages:MTLStageDispatch visibilityOptions:vis];
                }
                st->m4_last_stage = 1;
                if (st->last_pso != fo.pso) {
                    [enc setComputePipelineState:fo.pso];
                    st->last_pso = fo.pso;
                }
                for (int i = 0; i < fo.n_addrs; ++i) {
                    [at setAddress:fo.addrs[i] atIndex:(NSUInteger)i];
                }
                if (fo.tg_mem_bytes > 0) {
                    [enc setThreadgroupMemoryLength:fo.tg_mem_bytes atIndex:0];
                }
                if (fo.ind_addr != 0ull) {
                    [enc dispatchThreadgroupsWithIndirectBuffer:fo.ind_addr
                                          threadsPerThreadgroup:MTLSizeMake(fo.tx, fo.ty, fo.tz)];
                } else {
                    [enc dispatchThreadgroups:MTLSizeMake(fo.gx, fo.gy, fo.gz)
                        threadsPerThreadgroup:MTLSizeMake(fo.tx, fo.ty, fo.tz)];
                }
            } else if (fo.kind == 1) {
                if (st->m4_last_stage == 1) {
                    [enc barrierAfterEncoderStages:MTLStageDispatch beforeEncoderStages:MTLStageBlit visibilityOptions:MTL4VisibilityOptionDevice];
                } else if (st->m4_last_stage == 2) {
                    [enc barrierAfterEncoderStages:MTLStageBlit beforeEncoderStages:MTLStageBlit visibilityOptions:MTL4VisibilityOptionDevice];
                }
                st->m4_last_stage = 2;
                [enc copyFromBuffer:fo.blit_src sourceOffset:fo.blit_src_off
                           toBuffer:fo.blit_dst destinationOffset:fo.blit_dst_off
                               size:fo.blit_bytes];
            } else if (fo.kind == 2) {
                if (st->m4_last_stage == 1) {
                    [enc barrierAfterEncoderStages:MTLStageDispatch beforeEncoderStages:MTLStageBlit visibilityOptions:MTL4VisibilityOptionDevice];
                } else if (st->m4_last_stage == 2) {
                    [enc barrierAfterEncoderStages:MTLStageBlit beforeEncoderStages:MTLStageBlit visibilityOptions:MTL4VisibilityOptionDevice];
                }
                st->m4_last_stage = 2;
                [enc fillBuffer:fo.blit_dst range:NSMakeRange(fo.blit_dst_off, fo.blit_bytes) value:0];
            }
            if (n >= 256 && idx == 15) {
                m4_commit_current(st);
                m4_ensure_enc(st);
                enc = (id<MTL4ComputeCommandEncoder>)st->m4_enc;
            }
        }
        m4_commit_current(st);
    }
}
#endif

static void ensure_cmd(RadMtlStream* st) {
    flush_residency_if_dirty();
    if (!st->cmd) {
        st->cmd = [g_queue commandBufferWithUnretainedReferences];
    }
}

static void end_compute_enc(RadMtlStream* st) {
    if (st->enc) {
        [st->enc endEncoding];
        st->enc = nil;
        st->last_pso = nil;
        st->last_ind_buf = nil;
        st->enc_concurrent = false;
        st->enc_has_op = false;
    }
}

static void end_blit_enc(RadMtlStream* st) {
    if (st->blit_enc) {
        [st->blit_enc endEncoding];
        st->blit_enc = nil;
    }
}

static void end_all_enc(RadMtlStream* st) {
    end_compute_enc(st);
    end_blit_enc(st);
}

static void ensure_compute_enc(RadMtlStream* st) {
    end_blit_enc(st);
    ensure_cmd(st);
    if (!st->enc) {
        if (st->concurrent_depth > 0) {
            st->enc = [st->cmd computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
            st->enc_concurrent = true;
        } else {
            st->enc = [st->cmd computeCommandEncoder];
            st->enc_concurrent = false;
        }
        st->enc_has_op = false;
    }
}

static inline int rad_mtl_concurrent_enabled() {
    static int v = -1;
    if (v < 0) {
        const char* e = getenv("RAD_MTL_CONCURRENT");
        v = (e && e[0] == '0') ? 0 : 1;
    }
    return v;
}

static inline void maybe_concurrent_barrier_before(RadMtlStream* st) {
    if (st->enc_concurrent && st->enc_has_op) {
        if (st->no_barrier_next) {
            st->no_barrier_next = false;
        } else {
            [st->enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
        }
    } else {
        st->no_barrier_next = false;
    }
    st->enc_has_op = true;
}

void rad_mtl_concurrent_enter(hipStream_t stream) {
    if (!rad_mtl_concurrent_enabled() || g_profile == 1) return;
    rad_mtl_init();
    RadMtlStream* st = get_stream(stream);
    std::lock_guard<std::recursive_mutex> slk(st->mtx);
    if (st->capturing) return;
    st->concurrent_depth += 1;
    if (!g_use_mtl4 && st->concurrent_depth == 1 && st->enc && !st->enc_concurrent) {
        @autoreleasepool { end_compute_enc(st); }
    }
}

void rad_mtl_next_no_barrier(hipStream_t stream) {
    if (!rad_mtl_concurrent_enabled() || g_profile == 1) return;
    RadMtlStream* st = get_stream(stream);
    std::lock_guard<std::recursive_mutex> slk(st->mtx);
    if (st->capturing) return;
    if (st->concurrent_depth > 0) {
        st->no_barrier_next = true;
    }
}

void rad_mtl_force_barrier(hipStream_t stream) {
    if (!rad_mtl_concurrent_enabled() || g_profile == 1) return;
    RadMtlStream* st = get_stream(stream);
    std::lock_guard<std::recursive_mutex> slk(st->mtx);
    if (st->capturing) return;
    st->no_barrier_next = false;
}

void rad_mtl_concurrent_leave(hipStream_t stream) {
    if (!rad_mtl_concurrent_enabled() || g_profile == 1) return;
    RadMtlStream* st = get_stream(stream);
    std::lock_guard<std::recursive_mutex> slk(st->mtx);
    if (st->capturing) return;
    st->no_barrier_next = false;
    if (st->concurrent_depth > 0) {
        st->concurrent_depth -= 1;
        if (!g_use_mtl4 && st->concurrent_depth == 0 && st->enc && st->enc_concurrent) {
            if (st->enc_has_op) {
                [st->enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
            }
            @autoreleasepool { end_compute_enc(st); }
        }
    }
}

static void ensure_blit_enc(RadMtlStream* st) {
    end_compute_enc(st);
    ensure_cmd(st);
    if (!st->blit_enc) {
        st->blit_enc = [st->cmd blitCommandEncoder];
    }
}

static void encode_op(RadMtlStream* st, const MtlOp& op) {
    if (g_profile == 1) {
        end_all_enc(st);
        if (st->cmd) {
            [st->cmd commit];
            [st->cmd waitUntilCompleted];
            st->cmd = nil;
        }
    }
    if (op.kind == 0) {
        if (op.ind_buf) {
            if (st->last_ind_buf != op.ind_buf) end_compute_enc(st);
            ensure_compute_enc(st);
            st->last_ind_buf = op.ind_buf;
        } else {
            ensure_compute_enc(st);
            st->last_ind_buf = nil;
        }
        if (st->last_pso != op.pso) {
            [st->enc setComputePipelineState:op.pso];
            st->last_pso = op.pso;
        }
        if (!op.res_bufs.empty()) {
            MTLResourceUsage u = op.res_write ? (MTLResourceUsageRead | MTLResourceUsageWrite) : MTLResourceUsageRead;
            [st->enc useResources:(const __unsafe_unretained id<MTLResource>*)op.res_bufs.data()
                            count:(NSUInteger)op.res_bufs.size()
                            usage:u];
            if (op.res_write) {
                [st->enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
            }
        }
        if (op.n_bufs > 0) {
            [st->enc setBuffers:op.bufs offsets:op.offs withRange:NSMakeRange(0, (NSUInteger)op.n_bufs)];
        }
        if (op.params_size > 0) {
            const void* pdata = op.ext_params.empty() ? (const void*)op.params : (const void*)op.ext_params.data();
            [st->enc setBytes:pdata length:op.params_size atIndex:(NSUInteger)op.n_bufs];
        }
        if (op.tg_mem_bytes > 0) {
            [st->enc setThreadgroupMemoryLength:op.tg_mem_bytes atIndex:0];
        }
        if (op.ind_buf) {
            [st->enc dispatchThreadgroupsWithIndirectBuffer:op.ind_buf
                                       indirectBufferOffset:op.ind_off
                                      threadsPerThreadgroup:MTLSizeMake(op.tx, op.ty, op.tz)];
        } else {
            [st->enc dispatchThreadgroups:MTLSizeMake(op.gx, op.gy, op.gz)
                    threadsPerThreadgroup:MTLSizeMake(op.tx, op.ty, op.tz)];
        }
        if (op.res_write && !op.res_bufs.empty()) {
            [st->enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
        }
    } else if (op.kind == 1) {
        ensure_blit_enc(st);
        [st->blit_enc copyFromBuffer:op.blit_src sourceOffset:op.blit_src_off
                            toBuffer:op.blit_dst destinationOffset:op.blit_dst_off
                                size:op.blit_bytes];
    } else if (op.kind == 2) {
        ensure_blit_enc(st);
        [st->blit_enc fillBuffer:op.blit_dst range:NSMakeRange(op.blit_dst_off, op.blit_bytes) value:0];
    }
    if (g_profile == 1) {
        end_all_enc(st);
        id<MTLCommandBuffer> cb = st->cmd;
        st->cmd = nil;
        st->op_count = 0;
        [cb commit];
        [cb waitUntilCompleted];
        double ms = (cb.GPUEndTime - cb.GPUStartTime) * 1000.0;
        if (ms < 0.0) ms = 0.0;
        const char* nm = op.name ? op.name : (op.kind == 1 ? "blit_copy" : "blit_zero");
        std::lock_guard<std::mutex> lk(g_prof_mtx);
        auto& e = g_prof_stats[nm];
        e.first += 1;
        e.second += ms;
    } else if (!st->capturing) {
        if (++st->op_count >= rad_mtl_cb_max_ops()) {
            end_all_enc(st);
            id<MTLCommandBuffer> cb = st->cmd;
            st->cmd = nil;
            st->op_count = 0;
            if (cb) {
                st->last_committed = cb;
                [cb commit];
            }
        }
    }
}

void rad_mtl_sync(hipStream_t stream) {
    rad_mtl_init();
    if (g_profile == 1 && g_prof_dump_req) {
        g_prof_dump_req = 0;
        std::lock_guard<std::mutex> lk(g_prof_mtx);
        dump_profile();
        g_prof_stats.clear();
    }
    RadMtlStream* st = get_stream(stream);
    @autoreleasepool {
#if defined(__MAC_OS_X_VERSION_MAX_ALLOWED) && __MAC_OS_X_VERSION_MAX_ALLOWED >= 260000
        if (g_use_mtl4) {
            id<MTLSharedEvent> ev = nil;
            uint64_t wait_val = 0;
            {
                std::lock_guard<std::recursive_mutex> slk(st->mtx);
                if (st->m4_recording) {
                    m4_commit_current(st);
                }
                ev = st->m4_event;
                wait_val = st->m4_last_submitted;
            }
            if (ev && wait_val > 0 && ev.signaledValue < wait_val) {
                [ev waitUntilSignaledValue:wait_val timeoutMS:60000];
            }
            return;
        }
#endif
        id<MTLCommandBuffer> cb = nil;
        {
            std::lock_guard<std::recursive_mutex> slk(st->mtx);
            end_all_enc(st);
            st->op_count = 0;
            if (st->cmd) {
                cb = st->cmd;
                st->cmd = nil;
                st->last_committed = nil;
                [cb commit];
            } else if (st->last_committed) {
                cb = st->last_committed;
                st->last_committed = nil;
            }
        }
        if (cb) {
            [cb waitUntilCompleted];
            if (cb.status == MTLCommandBufferStatusError) {
                fprintf(stderr, "[rad-metal] command buffer error: %s\n",
                        cb.error ? cb.error.localizedDescription.UTF8String : "unknown");
                fflush(stderr);
            }
        }
    }
}

void rad_mtl_flush_async(hipStream_t stream) {
    RadMtlStream* st = get_stream(stream);
    if (!st) return;
    @autoreleasepool {
        std::lock_guard<std::recursive_mutex> slk(st->mtx);
        if (st->capturing) return;
#if defined(__MAC_OS_X_VERSION_MAX_ALLOWED) && __MAC_OS_X_VERSION_MAX_ALLOWED >= 260000
        if (g_use_mtl4) {
            if (st->m4_recording) {
                m4_commit_current(st);
            }
            return;
        }
#endif
        end_all_enc(st);
        st->op_count = 0;
        if (st->cmd) {
            id<MTLCommandBuffer> cb = st->cmd;
            st->cmd = nil;
            st->last_committed = cb;
            [cb commit];
        }
    }
}

static void sync_all_if_needed(hipStream_t stream) {
    RadMtlStream* st = get_stream(stream);
    rad_mtl_sync(stream);
    if (st != &g_default_stream) {
        rad_mtl_sync(nullptr);
    }
}

static void sync_all_streams() {
    uint64_t gen_before = 0;
    {
        std::lock_guard<std::mutex> glk(g_stage_mtx);
        gen_before = g_stage_gen;
    }
    rad_mtl_sync(nullptr);
    std::vector<RadMtlStream*> live;
    {
        std::lock_guard<std::mutex> lk(g_streams_mtx);
        live = g_streams;
    }
    for (RadMtlStream* s : live) {
        if (s) {
            rad_mtl_sync(reinterpret_cast<hipStream_t>(s));
        }
    }
    {
        std::lock_guard<std::mutex> glk(g_stage_mtx);
        if (g_stage_gen == gen_before) {
            g_stage_off = 0;
        }
    }
}

void rad_mtl_fill_gpu_addrs(const void* const* ptrs, uint64_t* out_addrs, int count) {
    for (int i = 0; i < count; ++i) {
        __unsafe_unretained id<MTLBuffer> b = nil;
        NSUInteger off = 0;
        resolve_ptr_fast(ptrs[i], b, off);
        out_addrs[i] = b ? ((uint64_t)b.gpuAddress + (uint64_t)off) : 0ull;
    }
}

void rad_mtl_dispatch_res(
    hipStream_t stream,
    const char* kernel_name,
    uint32_t gx, uint32_t gy, uint32_t gz,
    uint32_t tx, uint32_t ty, uint32_t tz,
    const void* const* bufs,
    int n_bufs,
    const void* params,
    size_t params_size,
    const void* const* res_ptrs,
    int n_res,
    int res_write
) {
    if (gx == 0 || gy == 0 || gz == 0 || tx == 0 || ty == 0 || tz == 0) return;
    g_dispatch_gen.fetch_add(1, std::memory_order_relaxed);
    rad_mtl_init();
    RadMtlStream* st = get_stream(stream);
    __unsafe_unretained id<MTLComputePipelineState> pso = nil;
    get_pso_fast(kernel_name, pso);
    __unsafe_unretained id<MTLBuffer> rbufs[24];
    NSUInteger roffs[24];
    for (int i = 0; i < n_bufs; ++i) {
        resolve_ptr_fast(bufs[i], rbufs[i], roffs[i]);
    }
    __unsafe_unretained id<MTLResource> rlist[512];
    int nr = 0;
    int cap_r = (n_res > 512) ? 512 : n_res;
    for (int i = 0; i < cap_r; ++i) {
        __unsafe_unretained id<MTLBuffer> rb = nil;
        NSUInteger ro = 0;
        resolve_ptr_fast(res_ptrs[i], rb, ro);
        if (rb) rlist[nr++] = rb;
    }
    std::lock_guard<std::recursive_mutex> slk(st->mtx);
    bool force_read_use = (res_write == 2);
    bool is_write = (res_write == 1);
    bool skip_read_use = false;
    if (@available(macOS 15.0, *)) {
        if (g_res_set != nil && !is_write && !force_read_use && g_res_all_covered) {
            skip_read_use = true;
        }
    }
    if (st->capturing && st->cap_graph) {
        MtlOp op;
        op.kind = 0;
        op.name = kernel_name;
        op.pso = get_pso(kernel_name);
        op.gx = gx; op.gy = gy; op.gz = gz;
        op.tx = tx; op.ty = ty; op.tz = tz;
        op.n_bufs = n_bufs;
        for (int i = 0; i < n_bufs; ++i) {
            resolve_ptr(bufs[i], op.bufs[i], op.offs[i]);
        }
        op.params_size = params_size;
        if (params && params_size > 0) {
            if (params_size <= sizeof(op.params)) {
                memcpy(op.params, params, params_size);
            } else {
                const uint8_t* pb = static_cast<const uint8_t*>(params);
                op.ext_params.assign(pb, pb + params_size);
            }
        }
        op.tg_mem_bytes = 0;
        op.ind_buf = nil;
        op.ind_off = 0;
        op.res_write = is_write ? 1 : 0;
        if (nr > 0 && !skip_read_use) {
            op.res_bufs.reserve((size_t)cap_r);
            for (int i = 0; i < cap_r; ++i) {
                id<MTLBuffer> rb = nil;
                NSUInteger ro = 0;
                if (try_resolve_ptr(res_ptrs[i], rb, ro) && rb) {
                    op.res_bufs.push_back(rb);
                }
            }
        }
        st->cap_graph->ops.push_back(std::move(op));
        return;
    }
#if defined(__MAC_OS_X_VERSION_MAX_ALLOWED) && __MAC_OS_X_VERSION_MAX_ALLOWED >= 260000
    if (g_use_mtl4 && g_profile != 1) {
        if (is_write) st->no_barrier_next = false;
        m4_dispatch_common(st, pso, gx, gy, gz, tx, ty, tz, rbufs, roffs, n_bufs, params, params_size, 0, nil, 0);
        if (is_write) st->no_barrier_next = false;
        return;
    }
#endif
    if (g_profile == 1) {
        @autoreleasepool {
            end_all_enc(st);
            if (st->cmd) {
                [st->cmd commit];
                [st->cmd waitUntilCompleted];
                st->cmd = nil;
            }
        }
    }
    if (st->blit_enc || !st->enc) {
        @autoreleasepool { ensure_compute_enc(st); }
    }
    maybe_concurrent_barrier_before(st);
    st->last_ind_buf = nil;
    if (st->last_pso != pso) {
        [st->enc setComputePipelineState:pso];
        st->last_pso = pso;
    }
    if (nr > 0 && !skip_read_use) {
        MTLResourceUsage u = is_write ? (MTLResourceUsageRead | MTLResourceUsageWrite) : MTLResourceUsageRead;
        [st->enc useResources:rlist count:(NSUInteger)nr usage:u];
        if (is_write) {
            [st->enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
        }
    }
    if (n_bufs > 0) {
        [st->enc setBuffers:rbufs offsets:roffs withRange:NSMakeRange(0, (NSUInteger)n_bufs)];
    }
    if (params && params_size > 0) {
        [st->enc setBytes:params length:params_size atIndex:(NSUInteger)n_bufs];
    }
    [st->enc dispatchThreadgroups:MTLSizeMake(gx, gy, gz)
            threadsPerThreadgroup:MTLSizeMake(tx, ty, tz)];
    if (is_write) {
        [st->enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
    }
    if (g_profile == 1) {
        @autoreleasepool {
            end_all_enc(st);
            id<MTLCommandBuffer> cb = st->cmd;
            st->cmd = nil;
            st->op_count = 0;
            [cb commit];
            [cb waitUntilCompleted];
            double ms = (cb.GPUEndTime - cb.GPUStartTime) * 1000.0;
            if (ms < 0.0) ms = 0.0;
            std::lock_guard<std::mutex> lk(g_prof_mtx);
            auto& e = g_prof_stats[kernel_name];
            e.first += 1;
            e.second += ms;
        }
    } else if (!st->capturing && st->concurrent_depth == 0 && ++st->op_count >= rad_mtl_cb_max_ops()) {
        @autoreleasepool {
            end_all_enc(st);
            id<MTLCommandBuffer> cb = st->cmd;
            st->cmd = nil;
            st->op_count = 0;
            if (cb) {
                st->last_committed = cb;
                [cb commit];
            }
        }
    }
}

void rad_mtl_dispatch_tgmem(
    hipStream_t stream,
    const char* kernel_name,
    uint32_t gx, uint32_t gy, uint32_t gz,
    uint32_t tx, uint32_t ty, uint32_t tz,
    const void* const* bufs,
    int n_bufs,
    const void* params,
    size_t params_size,
    size_t tg_mem_bytes
) {
    if (gx == 0 || gy == 0 || gz == 0 || tx == 0 || ty == 0 || tz == 0) return;
    g_dispatch_gen.fetch_add(1, std::memory_order_relaxed);
    rad_mtl_init();
    RadMtlStream* st = get_stream(stream);
    __unsafe_unretained id<MTLComputePipelineState> pso = nil;
    get_pso_fast(kernel_name, pso);
    __unsafe_unretained id<MTLBuffer> rbufs[24];
    NSUInteger roffs[24];
    for (int i = 0; i < n_bufs; ++i) {
        resolve_ptr_fast(bufs[i], rbufs[i], roffs[i]);
    }
    std::lock_guard<std::recursive_mutex> slk(st->mtx);
    if (!st->capturing && g_profile != 1) {
#if defined(__MAC_OS_X_VERSION_MAX_ALLOWED) && __MAC_OS_X_VERSION_MAX_ALLOWED >= 260000
        if (g_use_mtl4) {
            m4_dispatch_common(st, pso, gx, gy, gz, tx, ty, tz, rbufs, roffs, n_bufs, params, params_size, tg_mem_bytes, nil, 0);
            return;
        }
#endif
        if (st->blit_enc || !st->enc) {
            @autoreleasepool { ensure_compute_enc(st); }
        }
        maybe_concurrent_barrier_before(st);
        st->last_ind_buf = nil;
        if (st->last_pso != pso) {
            [st->enc setComputePipelineState:pso];
            st->last_pso = pso;
        }
        if (n_bufs > 0) {
            [st->enc setBuffers:rbufs offsets:roffs withRange:NSMakeRange(0, (NSUInteger)n_bufs)];
        }
        if (params && params_size > 0) {
            [st->enc setBytes:params length:params_size atIndex:(NSUInteger)n_bufs];
        }
        if (tg_mem_bytes > 0) {
            [st->enc setThreadgroupMemoryLength:tg_mem_bytes atIndex:0];
        }
        [st->enc dispatchThreadgroups:MTLSizeMake(gx, gy, gz)
                threadsPerThreadgroup:MTLSizeMake(tx, ty, tz)];
        if (st->concurrent_depth == 0 && ++st->op_count >= rad_mtl_cb_max_ops()) {
            @autoreleasepool {
                end_all_enc(st);
                id<MTLCommandBuffer> cb = st->cmd;
                st->cmd = nil;
                st->op_count = 0;
                if (cb) {
                    st->last_committed = cb;
                    [cb commit];
                }
            }
        }
        return;
    }
    MtlOp op;
    op.kind = 0;
    op.name = kernel_name;
    op.pso = get_pso(kernel_name);
    op.gx = gx; op.gy = gy; op.gz = gz;
    op.tx = tx; op.ty = ty; op.tz = tz;
    op.n_bufs = n_bufs;
    for (int i = 0; i < n_bufs; ++i) {
        resolve_ptr(bufs[i], op.bufs[i], op.offs[i]);
    }
    op.params_size = params_size;
    if (params && params_size > 0) {
        memcpy(op.params, params, params_size);
    }
    op.tg_mem_bytes = tg_mem_bytes;
    op.ind_buf = nil;
    op.ind_off = 0;
    if (st->capturing && st->cap_graph) {
        st->cap_graph->ops.push_back(op);
        return;
    }
    @autoreleasepool {
        encode_op(st, op);
    }
}

void rad_mtl_dispatch_indirect(
    hipStream_t stream,
    const char* kernel_name,
    const void* indirect_buf,
    size_t indirect_offset,
    uint32_t tx, uint32_t ty, uint32_t tz,
    const void* const* bufs,
    int n_bufs,
    const void* params,
    size_t params_size
) {
    if (tx == 0 || ty == 0 || tz == 0 || !indirect_buf) return;
    g_dispatch_gen.fetch_add(1, std::memory_order_relaxed);
    rad_mtl_init();
    RadMtlStream* st = get_stream(stream);
    __unsafe_unretained id<MTLComputePipelineState> pso = nil;
    get_pso_fast(kernel_name, pso);
    __unsafe_unretained id<MTLBuffer> rbufs[24];
    NSUInteger roffs[24];
    for (int i = 0; i < n_bufs; ++i) {
        resolve_ptr_fast(bufs[i], rbufs[i], roffs[i]);
    }
    __unsafe_unretained id<MTLBuffer> ind_b = nil;
    NSUInteger ind_base = 0;
    resolve_ptr_fast(indirect_buf, ind_b, ind_base);
    NSUInteger ind_off = ind_base + (NSUInteger)indirect_offset;
    std::lock_guard<std::recursive_mutex> slk(st->mtx);
    if (!st->capturing && g_profile != 1) {
#if defined(__MAC_OS_X_VERSION_MAX_ALLOWED) && __MAC_OS_X_VERSION_MAX_ALLOWED >= 260000
        if (g_use_mtl4) {
            st->no_barrier_next = false;
            m4_dispatch_common(st, pso, 0, 0, 0, tx, ty, tz, rbufs, roffs, n_bufs, params, params_size, 0, ind_b, ind_off);
            return;
        }
#endif
        static int ind_barrier = -1;
        if (ind_barrier < 0) {
            const char* e = getenv("RAD_MTL_IND_BARRIER");
            ind_barrier = (e && e[0] == '1') ? 1 : 0;
        }
        if (st->last_ind_buf != ind_b) {
            if (ind_barrier && st->enc && !st->blit_enc) {
                [st->enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
            } else {
                end_compute_enc(st);
            }
        }
        if (st->blit_enc || !st->enc) {
            @autoreleasepool { ensure_compute_enc(st); }
        }
        maybe_concurrent_barrier_before(st);
        st->last_ind_buf = ind_b;
        if (st->last_pso != pso) {
            [st->enc setComputePipelineState:pso];
            st->last_pso = pso;
        }
        if (n_bufs > 0) {
            [st->enc setBuffers:rbufs offsets:roffs withRange:NSMakeRange(0, (NSUInteger)n_bufs)];
        }
        if (params && params_size > 0) {
            [st->enc setBytes:params length:params_size atIndex:(NSUInteger)n_bufs];
        }
        [st->enc dispatchThreadgroupsWithIndirectBuffer:ind_b
                                   indirectBufferOffset:ind_off
                                  threadsPerThreadgroup:MTLSizeMake(tx, ty, tz)];
        if (st->concurrent_depth == 0 && ++st->op_count >= rad_mtl_cb_max_ops()) {
            @autoreleasepool {
                end_all_enc(st);
                id<MTLCommandBuffer> cb = st->cmd;
                st->cmd = nil;
                st->op_count = 0;
                if (cb) {
                    st->last_committed = cb;
                    [cb commit];
                }
            }
        }
        return;
    }
    MtlOp op;
    op.kind = 0;
    op.name = kernel_name;
    op.pso = get_pso(kernel_name);
    op.gx = 0; op.gy = 0; op.gz = 0;
    op.tx = tx; op.ty = ty; op.tz = tz;
    op.n_bufs = n_bufs;
    for (int i = 0; i < n_bufs; ++i) {
        resolve_ptr(bufs[i], op.bufs[i], op.offs[i]);
    }
    op.params_size = params_size;
    if (params && params_size > 0) {
        memcpy(op.params, params, params_size);
    }
    op.tg_mem_bytes = 0;
    NSUInteger base_off = 0;
    resolve_ptr(indirect_buf, op.ind_buf, base_off);
    op.ind_off = base_off + (NSUInteger)indirect_offset;
    if (st->capturing && st->cap_graph) {
        st->cap_graph->ops.push_back(op);
        return;
    }
    @autoreleasepool {
        encode_op(st, op);
    }
}

void rad_mtl_dispatch(
    hipStream_t stream,
    const char* kernel_name,
    uint32_t gx, uint32_t gy, uint32_t gz,
    uint32_t tx, uint32_t ty, uint32_t tz,
    const void* const* bufs,
    int n_bufs,
    const void* params,
    size_t params_size
) {
    rad_mtl_dispatch_tgmem(stream, kernel_name, gx, gy, gz, tx, ty, tz, bufs, n_bufs, params, params_size, 0);
}

void rad_mtl_dispatch_cache(
    hipStream_t stream,
    const char* kernel_name,
    uint32_t gx, uint32_t gy, uint32_t gz,
    uint32_t tx, uint32_t ty, uint32_t tz,
    const void* const* bufs,
    int n_bufs,
    const void* params,
    size_t params_size
) {
    rad_mtl_init();
    RadMtlStream* st = get_stream(stream);
    bool is_capturing = false;
    {
        std::lock_guard<std::recursive_mutex> slk(st->mtx);
        is_capturing = st->capturing;
    }
    if (!is_capturing) {
        rad_mtl_dispatch_tgmem(stream, kernel_name, gx, gy, gz, tx, ty, tz, bufs, n_bufs, params, params_size, 0);
        return;
    }
    static RadMtlStream g_cache_stream;
    @autoreleasepool {
        hipStream_t cs = reinterpret_cast<hipStream_t>(&g_cache_stream);
        rad_mtl_dispatch_tgmem(cs, kernel_name, gx, gy, gz, tx, ty, tz, bufs, n_bufs, params, params_size, 0);
        rad_mtl_sync(cs);
    }
}

void rad_mtl_blit_copy(hipStream_t stream, void* dst, const void* src, size_t bytes) {
    if (bytes == 0) return;
    g_dispatch_gen.fetch_add(1, std::memory_order_relaxed);
    rad_mtl_init();
    MtlOp op;
    op.kind = 1;
    op.name = "blit_copy";
    op.pso = nil;
    op.n_bufs = 0;
    op.params_size = 0;
    op.tg_mem_bytes = 0;
    resolve_ptr(src, op.blit_src, op.blit_src_off);
    resolve_ptr(dst, op.blit_dst, op.blit_dst_off);
    op.blit_bytes = bytes;
    RadMtlStream* st = get_stream(stream);
    std::lock_guard<std::recursive_mutex> slk(st->mtx);
    if (st->capturing && st->cap_graph) {
        st->cap_graph->ops.push_back(op);
        return;
    }
#if defined(__MAC_OS_X_VERSION_MAX_ALLOWED) && __MAC_OS_X_VERSION_MAX_ALLOWED >= 260000
    if (g_use_mtl4 && g_profile != 1) {
        @autoreleasepool {
            m4_blit_copy_raw(st, op.blit_src, op.blit_src_off, op.blit_dst, op.blit_dst_off, op.blit_bytes);
        }
        return;
    }
#endif
    @autoreleasepool {
        encode_op(st, op);
    }
}

void rad_mtl_blit_zero(hipStream_t stream, void* dst, size_t bytes) {
    if (bytes == 0) return;
    g_dispatch_gen.fetch_add(1, std::memory_order_relaxed);
    rad_mtl_init();
    MtlOp op;
    op.kind = 2;
    op.name = "blit_zero";
    op.pso = nil;
    op.n_bufs = 0;
    op.params_size = 0;
    op.tg_mem_bytes = 0;
    resolve_ptr(dst, op.blit_dst, op.blit_dst_off);
    op.blit_bytes = bytes;
    RadMtlStream* st = get_stream(stream);
    std::lock_guard<std::recursive_mutex> slk(st->mtx);
    if (st->capturing && st->cap_graph) {
        st->cap_graph->ops.push_back(op);
        return;
    }
#if defined(__MAC_OS_X_VERSION_MAX_ALLOWED) && __MAC_OS_X_VERSION_MAX_ALLOWED >= 260000
    if (g_use_mtl4 && g_profile != 1) {
        @autoreleasepool {
            m4_blit_zero_raw(st, op.blit_dst, op.blit_dst_off, op.blit_bytes);
        }
        return;
    }
#endif
    @autoreleasepool {
        encode_op(st, op);
    }
}

static std::mutex g_mps_mtx;
static std::unordered_map<uint64_t, MPSMatrixMultiplication*> g_mps_gemm_cache;

int rad_mtl_mps_f16_gemm(hipStream_t stream, const void* w_f16, const void* x_f16, float* y_f32, int n, int k, int b) {
    static int no_mps = (getenv("RAD_NO_MPS_GEMM") != nullptr && strcmp(getenv("RAD_NO_MPS_GEMM"), "1") == 0) ? 1 : 0;
    if (no_mps || b < 64 || n < 64 || k < 64 || (k & 7) != 0 || (n & 3) != 0 || (uint64_t)n * (uint64_t)k * (uint64_t)b < 6000000000ULL) return 0;
    rad_mtl_init();
    RadMtlStream* st = get_stream(stream);
    id<MTLBuffer> bufW = nil, bufX = nil, bufY = nil;
    NSUInteger offW = 0, offX = 0, offY = 0;
    resolve_ptr(w_f16, bufW, offW);
    resolve_ptr(x_f16, bufX, offX);
    resolve_ptr(y_f32, bufY, offY);
    if (!bufW || !bufX || !bufY || (offW & 15) != 0 || (offX & 15) != 0 || (offY & 15) != 0) return 0;
    std::lock_guard<std::recursive_mutex> slk(st->mtx);
    if (st->capturing) return 0;
    g_dispatch_gen.fetch_add(1, std::memory_order_relaxed);
    @autoreleasepool {
        uint64_t key = ((uint64_t)(uint32_t)b << 42) | ((uint64_t)(uint32_t)n << 21) | (uint64_t)(uint32_t)k;
        MPSMatrixMultiplication* mm = nil;
        {
            std::lock_guard<std::mutex> lk(g_mps_mtx);
            auto it = g_mps_gemm_cache.find(key);
            if (it != g_mps_gemm_cache.end()) {
                mm = it->second;
            } else {
                mm = [[MPSMatrixMultiplication alloc] initWithDevice:g_dev
                                                       transposeLeft:NO
                                                      transposeRight:YES
                                                          resultRows:(NSUInteger)b
                                                       resultColumns:(NSUInteger)n
                                                     interiorColumns:(NSUInteger)k
                                                               alpha:1.0
                                                                beta:0.0];
                if (g_mps_gemm_cache.size() < 256) g_mps_gemm_cache.emplace(key, mm);
            }
        }
        MPSMatrixDescriptor* dX = [MPSMatrixDescriptor matrixDescriptorWithRows:(NSUInteger)b columns:(NSUInteger)k rowBytes:(NSUInteger)k * 2u dataType:MPSDataTypeFloat16];
        MPSMatrixDescriptor* dW = [MPSMatrixDescriptor matrixDescriptorWithRows:(NSUInteger)n columns:(NSUInteger)k rowBytes:(NSUInteger)k * 2u dataType:MPSDataTypeFloat16];
        MPSMatrixDescriptor* dY = [MPSMatrixDescriptor matrixDescriptorWithRows:(NSUInteger)b columns:(NSUInteger)n rowBytes:(NSUInteger)n * 4u dataType:MPSDataTypeFloat32];
        MPSMatrix* mX = [[MPSMatrix alloc] initWithBuffer:bufX offset:offX descriptor:dX];
        MPSMatrix* mW = [[MPSMatrix alloc] initWithBuffer:bufW offset:offW descriptor:dW];
        MPSMatrix* mY = [[MPSMatrix alloc] initWithBuffer:bufY offset:offY descriptor:dY];
        end_all_enc(st);
#if defined(__MAC_OS_X_VERSION_MAX_ALLOWED) && __MAC_OS_X_VERSION_MAX_ALLOWED >= 260000
        if (g_use_mtl4) {
            if (st->m4_recording) m4_commit_current(st);
            if (st->m4_event && st->m4_last_submitted > 0 && st->m4_event.signaledValue < st->m4_last_submitted) {
                [st->m4_event waitUntilSignaledValue:st->m4_last_submitted timeoutMS:60000];
            }
            id<MTLCommandBuffer> mps_cmd = [g_queue commandBuffer];
            [mm encodeToCommandBuffer:mps_cmd leftMatrix:mX rightMatrix:mW resultMatrix:mY];
            [mps_cmd commit];
            [mps_cmd waitUntilCompleted];
            return 1;
        }
#endif
        if (st->cmd) {
            [st->cmd commit];
            st->last_committed = st->cmd;
            st->cmd = nil;
        }
        id<MTLCommandBuffer> mps_cmd = [g_queue commandBuffer];
        [mm encodeToCommandBuffer:mps_cmd leftMatrix:mX rightMatrix:mW resultMatrix:mY];
        [mps_cmd commit];
        st->last_committed = mps_cmd;
    }
    return 1;
}

extern "C" {

int rad_mtl_register_nocopy(const void* ptr, size_t len) {
    if (!ptr || len == 0) return -1;
    rad_mtl_init();
    size_t ps = (size_t)getpagesize();
    if (ps == 0) ps = 16384u;
    uintptr_t raw = reinterpret_cast<uintptr_t>(ptr);
    uintptr_t p_base = raw & ~(uintptr_t)(ps - 1u);
    uintptr_t p_end = (raw + len + ps - 1u) & ~(uintptr_t)(ps - 1u);
    size_t p_len = (size_t)(p_end - p_base);
    {
        std::lock_guard<std::mutex> lk(g_alloc_mtx);
        auto it = g_allocs.lower_bound(raw + 1u);
        if (it != g_allocs.end() && it->second.base <= p_base && (it->second.base + it->second.len) >= p_end) {
            g_nocopy_refs[it->second.base] += 1;
            return 0;
        }
    }
    @autoreleasepool {
        id<MTLBuffer> buf = [g_dev newBufferWithBytesNoCopy:reinterpret_cast<void*>(p_base)
                                                     length:(NSUInteger)p_len
                                                    options:MTLResourceStorageModeShared
                                                deallocator:nil];
        if (!buf) return -1;
        if (@available(macOS 15.0, *)) {
            if (g_res_set != nil) {
                std::lock_guard<std::mutex> rlk(g_res_mtx);
                if (g_res_bytes + p_len <= g_res_limit) {
                    [(id<MTLResidencySet>)g_res_set addAllocation:buf];
                    g_res_bytes += p_len;
                    g_res_dirty = true;
                } else {
                    g_res_all_covered = false;
                }
            }
        }
        std::lock_guard<std::mutex> lk(g_alloc_mtx);
        auto it = g_allocs.lower_bound(p_base + 1u);
        if (it != g_allocs.end() && it->second.base <= p_base && (it->second.base + it->second.len) >= p_end) {
            if (@available(macOS 15.0, *)) {
                if (g_res_set != nil) {
                    std::lock_guard<std::mutex> rlk(g_res_mtx);
                    [(id<MTLResidencySet>)g_res_set removeAllocation:buf];
                    if (g_res_bytes >= p_len) g_res_bytes -= p_len;
                    else g_res_bytes = 0;
                    g_res_dirty = true;
                }
            }
            g_nocopy_refs[it->second.base] += 1;
            return 0;
        }
        g_allocs.emplace(p_base + p_len, BufEntry{p_base, p_len, buf});
        g_nocopy_refs[p_base] = 1;
        g_alloc_gen.fetch_add(1, std::memory_order_release);
        return 0;
    }
}

void rad_mtl_unregister_nocopy(const void* ptr) {
    if (!ptr) return;
    size_t ps = (size_t)getpagesize();
    if (ps == 0) ps = 16384u;
    uintptr_t raw = reinterpret_cast<uintptr_t>(ptr);
    uintptr_t p_base = raw & ~(uintptr_t)(ps - 1u);
    sync_all_streams();
    std::lock_guard<std::mutex> lk(g_alloc_mtx);
    auto it = g_allocs.lower_bound(p_base + 1u);
    if (it != g_allocs.end() && it->second.base == p_base) {
        auto rit = g_nocopy_refs.find(p_base);
        if (rit != g_nocopy_refs.end()) {
            if (--rit->second > 0) return;
            g_nocopy_refs.erase(rit);
        }
        if (@available(macOS 15.0, *)) {
            if (g_res_set != nil) {
                std::lock_guard<std::mutex> rlk(g_res_mtx);
                [(id<MTLResidencySet>)g_res_set removeAllocation:it->second.buf];
                if (g_res_bytes >= it->second.len) g_res_bytes -= it->second.len;
                else g_res_bytes = 0;
                g_res_dirty = true;
            }
        }
        g_allocs.erase(it);
        g_alloc_gen.fetch_add(1, std::memory_order_release);
    }
}

int hipMalloc(void** ptr, size_t size) {
    rad_mtl_init();
    size_t alloc_sz = size < 64 ? 64 : ((size + 15) & ~(size_t)15);
    @autoreleasepool {
        id<MTLBuffer> buf = [g_dev newBufferWithLength:alloc_sz options:MTLResourceStorageModeShared];
        if (!buf) {
            g_last_err = 2;
            return 2;
        }
        void* p = buf.contents;
        uintptr_t base = reinterpret_cast<uintptr_t>(p);
        if (@available(macOS 15.0, *)) {
            if (g_res_set != nil) {
                std::lock_guard<std::mutex> rlk(g_res_mtx);
                if (g_res_bytes + alloc_sz <= g_res_limit) {
                    [(id<MTLResidencySet>)g_res_set addAllocation:buf];
                    g_res_bytes += alloc_sz;
                    g_res_dirty = true;
                } else {
                    g_res_all_covered = false;
                }
            }
        }
        std::lock_guard<std::mutex> lk(g_alloc_mtx);
        g_allocs.emplace(base + alloc_sz, BufEntry{base, alloc_sz, buf});
        *ptr = p;
        return 0;
    }
}

__attribute__((weak)) void rad_mtl_evict_ptr_caches(const void* ptr);
__attribute__((weak)) void rad_mtl_inv_vis_x(const void* dst);

int hipFree(void* ptr) {
    if (!ptr) return 0;
    sync_all_streams();
    if (rad_mtl_evict_ptr_caches) rad_mtl_evict_ptr_caches(ptr);
    uintptr_t addr = reinterpret_cast<uintptr_t>(ptr);
    std::lock_guard<std::mutex> lk(g_alloc_mtx);
    auto it = g_allocs.lower_bound(addr + 1);
    if (it != g_allocs.end() && it->second.base == addr) {
        if (@available(macOS 15.0, *)) {
            if (g_res_set != nil) {
                std::lock_guard<std::mutex> rlk(g_res_mtx);
                [(id<MTLResidencySet>)g_res_set removeAllocation:it->second.buf];
                if (g_res_bytes >= it->second.len) g_res_bytes -= it->second.len;
                else g_res_bytes = 0;
                g_res_dirty = true;
            }
        }
        g_allocs.erase(it);
        g_alloc_gen.fetch_add(1, std::memory_order_release);
    }
    return 0;
}

int hipHostMalloc(void** ptr, size_t size, unsigned int flags) {
    (void)flags;
    return hipMalloc(ptr, size);
}

int hipHostFree(void* ptr) {
    return hipFree(ptr);
}

int hipMemcpy(void* dst, const void* src, size_t size, int kind) {
    if (size == 0) return 0;
    if ((kind == 1 || kind == 3) && rad_mtl_inv_vis_x) rad_mtl_inv_vis_x(dst);
    sync_all_streams();
    memcpy(dst, src, size);
    return 0;
}

int hipMemcpyAsync(void* dst, const void* src, size_t size, int kind, hipStream_t stream) {
    if (size == 0) return 0;
    if ((kind == 1 || kind == 3) && rad_mtl_inv_vis_x) rad_mtl_inv_vis_x(dst);
    if (kind == 3) {
        rad_mtl_blit_copy(stream, dst, src, size);
        return 0;
    }
    rad_mtl_init();
    RadMtlStream* st = get_stream(stream);
    if (kind == 1 && size <= 1048576u) {
        id<MTLBuffer> dst_buf = nil;
        NSUInteger dst_off = 0;
        if (try_resolve_ptr(dst, dst_buf, dst_off)) {
            bool staged = false;
            bool stage_full = false;
            {
                std::lock_guard<std::recursive_mutex> slk(st->mtx);
                bool has_pending = (st->cmd != nil || st->last_committed != nil);
#if defined(__MAC_OS_X_VERSION_MAX_ALLOWED) && __MAC_OS_X_VERSION_MAX_ALLOWED >= 260000
                if (g_use_mtl4) {
                    has_pending = (st->m4_recording || (st->m4_event != nil && st->m4_event.signaledValue < st->m4_last_submitted));
                }
#endif
                if (!st->capturing && has_pending) {
                    size_t aligned = (size + 15u) & ~(size_t)15u;
                    size_t so = 0;
                    {
                        std::lock_guard<std::mutex> glk(g_stage_mtx);
                        if (g_stage_off + aligned <= kStageBufSize) {
                            so = g_stage_off;
                            g_stage_off += aligned;
                            ++g_stage_gen;
                            memcpy(static_cast<uint8_t*>(g_stage_buf.contents) + so, src, size);
                            staged = true;
                        } else {
                            stage_full = true;
                        }
                    }
                    if (staged) {
#if defined(__MAC_OS_X_VERSION_MAX_ALLOWED) && __MAC_OS_X_VERSION_MAX_ALLOWED >= 260000
                        if (g_use_mtl4 && g_profile != 1) {
                            @autoreleasepool {
                                m4_blit_copy_raw(st, g_stage_buf, (NSUInteger)so, dst_buf, dst_off, size);
                            }
                            return 0;
                        }
#endif
                        MtlOp op;
                        op.kind = 1;
                        op.name = "blit_htod";
                        op.pso = nil;
                        op.n_bufs = 0;
                        op.params_size = 0;
                        op.tg_mem_bytes = 0;
                        op.blit_src = g_stage_buf;
                        op.blit_src_off = (NSUInteger)so;
                        op.blit_dst = dst_buf;
                        op.blit_dst_off = dst_off;
                        op.blit_bytes = size;
                        @autoreleasepool {
                            encode_op(st, op);
                        }
                        return 0;
                    }
                }
            }
            if (stage_full) {
                sync_all_streams();
                memcpy(dst, src, size);
                return 0;
            }
        }
    }
    if (kind == 2) {
        id<MTLBuffer> dst_buf = nil;
        NSUInteger dst_off = 0;
        id<MTLBuffer> src_buf = nil;
        NSUInteger src_off = 0;
        if (try_resolve_ptr(dst, dst_buf, dst_off) && try_resolve_ptr(src, src_buf, src_off)) {
            std::lock_guard<std::recursive_mutex> slk(st->mtx);
            bool has_pending = (st->cmd != nil || st->last_committed != nil);
#if defined(__MAC_OS_X_VERSION_MAX_ALLOWED) && __MAC_OS_X_VERSION_MAX_ALLOWED >= 260000
            if (g_use_mtl4) {
                has_pending = (st->m4_recording || (st->m4_event != nil && st->m4_event.signaledValue < st->m4_last_submitted));
            }
#endif
            if (!st->capturing && has_pending) {
#if defined(__MAC_OS_X_VERSION_MAX_ALLOWED) && __MAC_OS_X_VERSION_MAX_ALLOWED >= 260000
                if (g_use_mtl4 && g_profile != 1) {
                    @autoreleasepool {
                        m4_blit_copy_raw(st, src_buf, src_off, dst_buf, dst_off, size);
                    }
                    return 0;
                }
#endif
                MtlOp op;
                op.kind = 1;
                op.name = "blit_dtoh";
                op.pso = nil;
                op.n_bufs = 0;
                op.params_size = 0;
                op.tg_mem_bytes = 0;
                op.blit_src = src_buf;
                op.blit_src_off = src_off;
                op.blit_dst = dst_buf;
                op.blit_dst_off = dst_off;
                op.blit_bytes = size;
                @autoreleasepool {
                    encode_op(st, op);
                }
                return 0;
            }
        }
    }
    sync_all_if_needed(stream);
    memcpy(dst, src, size);
    return 0;
}

int hipStreamCreate(hipStream_t* s) {
    rad_mtl_init();
    RadMtlStream* st = new RadMtlStream();
    {
        std::lock_guard<std::mutex> lk(g_streams_mtx);
        g_streams.push_back(st);
    }
    *s = reinterpret_cast<hipStream_t>(st);
    return 0;
}

int hipStreamDestroy(hipStream_t s) {
    if (!s) return 0;
    rad_mtl_sync(s);
    RadMtlStream* st = reinterpret_cast<RadMtlStream*>(s);
#if defined(__MAC_OS_X_VERSION_MAX_ALLOWED) && __MAC_OS_X_VERSION_MAX_ALLOWED >= 260000
    if (@available(macOS 15.0, *)) {
        if (st->m4_inited && g_res_set != nil) {
            std::lock_guard<std::mutex> rlk(g_res_mtx);
            for (int i = 0; i < kMtl4Slots; ++i) {
                if (st->m4_param_buf[i] != nil) {
                    [(id<MTLResidencySet>)g_res_set removeAllocation:st->m4_param_buf[i]];
                    if (g_res_bytes >= kMtl4ParamSize) g_res_bytes -= kMtl4ParamSize;
                    else g_res_bytes = 0;
                    g_res_dirty = true;
                }
            }
        }
    }
#endif
    {
        std::lock_guard<std::mutex> lk(g_streams_mtx);
        g_streams.erase(std::remove(g_streams.begin(), g_streams.end(), st), g_streams.end());
    }
    delete st;
    return 0;
}

int hipStreamSynchronize(hipStream_t s) {
    rad_mtl_sync(s);
    return 0;
}

int hipEventCreateWithFlags(hipEvent_t* ev, unsigned int flags) {
    (void)flags;
    *ev = malloc(8);
    return 0;
}

int hipEventDestroy(hipEvent_t ev) {
    free(ev);
    return 0;
}

int hipEventRecord(hipEvent_t ev, hipStream_t s) {
    (void)ev;
    rad_mtl_sync(s);
    return 0;
}

int hipStreamWaitEvent(hipStream_t s, hipEvent_t ev, unsigned int flags) {
    (void)s; (void)ev; (void)flags;
    return 0;
}

int hipMemsetD32Async(void* dst, int value, size_t count, hipStream_t stream) {
    size_t bytes = count * 4;
    if (bytes == 0) return 0;
    if (value == 0) {
        rad_mtl_blit_zero(stream, dst, bytes);
        return 0;
    }
    sync_all_if_needed(stream);
    int* p = reinterpret_cast<int*>(dst);
    for (size_t i = 0; i < count; ++i) p[i] = value;
    return 0;
}

int hipStreamBeginCapture(hipStream_t s, int mode) {
    (void)mode;
    rad_mtl_init();
    RadMtlStream* st = get_stream(s);
    rad_mtl_sync(s);
    std::lock_guard<std::recursive_mutex> slk(st->mtx);
    st->capturing = true;
    st->cap_graph = new RadMtlGraph();
    return 0;
}

int hipStreamEndCapture(hipStream_t s, void** g) {
    RadMtlStream* st = get_stream(s);
    std::lock_guard<std::recursive_mutex> slk(st->mtx);
    st->capturing = false;
    *g = reinterpret_cast<void*>(st->cap_graph);
    st->cap_graph = nullptr;
    return 0;
}

int hipGraphInstantiate(void** exec, void* g, uint64_t flags) {
    (void)flags;
    RadMtlGraph* rg = reinterpret_cast<RadMtlGraph*>(g);
#if defined(__MAC_OS_X_VERSION_MAX_ALLOWED) && __MAC_OS_X_VERSION_MAX_ALLOWED >= 260000
    if (g_use_mtl4 && rg) {
        m4_compile_graph(rg);
    }
#endif
    *exec = g;
    return 0;
}

static void flush_stream_async(RadMtlStream* st) {
    if (g_profile == 1 || st->capturing) return;
#if defined(__MAC_OS_X_VERSION_MAX_ALLOWED) && __MAC_OS_X_VERSION_MAX_ALLOWED >= 260000
    if (g_use_mtl4) {
        if (st->m4_recording) m4_commit_current(st);
        return;
    }
#endif
    end_all_enc(st);
    if (st->cmd) {
        id<MTLCommandBuffer> cb = st->cmd;
        st->cmd = nil;
        st->last_committed = cb;
        [cb commit];
    }
}

int hipGraphLaunch(void* exec, hipStream_t s) {
    if (!exec) return 0;
    RadMtlGraph* g = reinterpret_cast<RadMtlGraph*>(exec);
    RadMtlStream* st = get_stream(s);
    std::lock_guard<std::recursive_mutex> slk(st->mtx);
    @autoreleasepool {
#if defined(__MAC_OS_X_VERSION_MAX_ALLOWED) && __MAC_OS_X_VERSION_MAX_ALLOWED >= 260000
        if (g_use_mtl4 && g->m4_ready && !g->m4_ops.empty()) {
            m4_launch_graph(st, g);
            return 0;
        }
#endif
        size_t n = g->ops.size();
        for (size_t i = 0; i < n; ++i) {
            encode_op(st, g->ops[i]);
            if (n >= 256 && i == 15) {
                flush_stream_async(st);
            }
        }
        if (n >= 40 && n < 256) {
            flush_stream_async(st);
        }
    }
    return 0;
}

int hipSetDevice(int d) { (void)d; rad_mtl_init(); return 0; }
int hipSetDeviceFlags(unsigned int flags) { (void)flags; rad_mtl_init(); return 0; }
int hipGetDevice(int* d) { *d = 0; return 0; }
int hipGetDeviceCount(int* count) { rad_mtl_init(); *count = 1; return 0; }
int hipDeviceCanAccessPeer(int* can, int dev, int peer) { (void)dev; (void)peer; *can = 0; return 0; }
int hipDeviceEnablePeerAccess(int peer, unsigned int flags) { (void)peer; (void)flags; return 0; }
int hipMemcpyPeerAsync(void* dst, int dst_dev, const void* src, int src_dev, size_t size, hipStream_t stream) {
    (void)dst_dev; (void)src_dev;
    return hipMemcpyAsync(dst, src, size, 3, stream);
}

int hipMemGetInfo(size_t* free_b, size_t* total_b) {
    rad_mtl_init();
    uint64_t tot = (uint64_t)g_dev.recommendedMaxWorkingSetSize;
    uint64_t cur = (uint64_t)g_dev.currentAllocatedSize;
    uint64_t proc_free = (tot > cur) ? (tot - cur) : 0ull;
    vm_statistics64_data_t vm{};
    mach_msg_type_number_t cnt = HOST_VM_INFO64_COUNT;
    vm_size_t psz = 0;
    if (host_page_size(mach_host_self(), &psz) == KERN_SUCCESS &&
        host_statistics64(mach_host_self(), HOST_VM_INFO64, (host_info64_t)&vm, &cnt) == KERN_SUCCESS) {
        uint64_t sys_avail = ((uint64_t)vm.free_count + (uint64_t)vm.external_page_count + (uint64_t)vm.purgeable_count) * (uint64_t)psz;
        if (sys_avail < proc_free) proc_free = sys_avail;
    }
    *total_b = (size_t)tot;
    *free_b = (size_t)proc_free;
    return 0;
}

int hipGetLastError(void) {
    int e = g_last_err;
    g_last_err = 0;
    return e;
}

void* rad_mtl_scratch_arg(size_t bytes) {
    std::lock_guard<std::mutex> lk(g_scratch_mtx);
    if (g_arg_scratch_sz < bytes) {
        if (g_arg_scratch) hipFree(g_arg_scratch);
        hipMalloc(&g_arg_scratch, bytes);
        g_arg_scratch_sz = bytes;
    }
    return g_arg_scratch;
}

uint64_t rad_mtl_get_gen(void) {
    return g_dispatch_gen.load(std::memory_order_relaxed);
}

}
