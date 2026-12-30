#include <algorithm>
#include <atomic>
#include <cmath>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <mutex>
#include <thread>
#include <vector>

#if defined(_WIN32)
#ifndef NOMINMAX
#define NOMINMAX
#endif
#define WIN32_LEAN_AND_MEAN
#include <malloc.h>
#include <windows.h>
#define RAD_API __declspec(dllexport)
#else
#include <unistd.h>
#define RAD_API __attribute__((visibility("default")))
#endif

#if defined(__AVX2__)
#include <immintrin.h>
#elif defined(__ARM_NEON) || defined(__aarch64__)
#include <arm_neon.h>
#endif

namespace rad_cpu {

struct Q8_1Blk {
    uint16_t d_f16;
    int16_t qsum;
    int8_t qs[32];
};
static_assert(sizeof(Q8_1Blk) == 36, "Q8_1Blk size mismatch");

static inline float f16_to_f32(uint16_t h) {
    uint32_t sign = ((uint32_t)(h >> 15)) << 31;
    uint32_t exp = (h >> 10) & 0x1fu;
    uint32_t frac = h & 0x3ffu;
    uint32_t bits;
    if (exp == 0) {
        if (frac == 0) {
            bits = sign;
        } else {
            int e = -14;
            while ((frac & 0x400u) == 0) {
                frac <<= 1;
                --e;
            }
            frac &= 0x3ffu;
            bits = sign | ((uint32_t)(e + 127) << 23) | (frac << 13);
        }
    } else if (exp == 31) {
        bits = sign | 0x7f800000u | (frac << 13);
    } else {
        bits = sign | ((exp + 112u) << 23) | (frac << 13);
    }
    float f;
    std::memcpy(&f, &bits, 4);
    return f;
}

static inline uint16_t f32_to_f16(float x) {
    uint32_t bits;
    std::memcpy(&bits, &x, 4);
    uint16_t sign = (uint16_t)((bits >> 16) & 0x8000u);
    int exp = (int)((bits >> 23) & 0xffu) - 127;
    uint32_t frac = bits & 0x007fffffu;
    if (exp > 15) return (uint16_t)(sign | 0x7c00u);
    if (exp < -24) return sign;
    if (exp < -14) {
        uint32_t shift = (uint32_t)(-14 - exp);
        uint32_t mant = (frac | 0x00800000u) >> (shift + 13);
        return (uint16_t)(sign | (uint16_t)mant);
    }
    uint16_t he = (uint16_t)((exp + 15) << 10);
    uint16_t hf = (uint16_t)((frac + 0x1000u) >> 13);
    return (uint16_t)(sign | (uint16_t)(he + hf));
}

static inline float bf16_to_f32(uint16_t b) {
    uint32_t bits = ((uint32_t)b) << 16;
    float f;
    std::memcpy(&f, &bits, 4);
    return f;
}

static inline size_t q4_soa_row_bytes(int nblk) {
    return (size_t)nblk * 16u + (((size_t)nblk * 2u + 15u) & ~15u);
}

class ThreadPool {
public:
    ThreadPool() {
        int env_t = 0;
        if (const char* s = std::getenv("RAD_CPU_THREADS")) {
            env_t = std::atoi(s);
        }
        unsigned hw = std::thread::hardware_concurrency();
        int n = env_t > 0 ? env_t : (hw > 0 ? (int)hw : 4);
        if (n < 1) n = 1;
        if (n > 64) n = 64;
        n_threads_ = n;
        stop_ = false;
        gen_ = 0;
        for (int i = 1; i < n_threads_; ++i) {
            workers_.emplace_back([this, i]() { worker_loop(i); });
        }
    }
    ~ThreadPool() {
        {
            std::lock_guard<std::mutex> lk(mu_);
            stop_ = true;
            ++gen_;
        }
        cv_work_.notify_all();
        for (auto& t : workers_) {
            if (t.joinable()) t.join();
        }
    }
    int num_threads() const { return n_threads_; }

    void run(int total, const std::function<void(int, int)>& fn) {
        if (total <= 0) return;
        if (n_threads_ <= 1 || total < 4) {
            fn(0, total);
            return;
        }
        std::lock_guard<std::mutex> run_lk(run_mu_);
        int active = std::min(n_threads_, total);
        {
            std::lock_guard<std::mutex> lk(mu_);
            fn_ = &fn;
            total_ = total;
            active_ = active;
            done_.store(0, std::memory_order_relaxed);
            ++gen_;
            gen_atomic_.store(gen_, std::memory_order_release);
        }
        cv_work_.notify_all();
        int s0 = 0;
        int e0 = (total + active - 1) / active;
        if (e0 > total) e0 = total;
        fn(s0, e0);
        if (done_.fetch_add(1, std::memory_order_acq_rel) + 1 < n_threads_) {
            for (int spin = 0; spin < 4096; ++spin) {
                if (done_.load(std::memory_order_acquire) >= n_threads_) break;
            }
            if (done_.load(std::memory_order_acquire) < n_threads_) {
                std::unique_lock<std::mutex> lk(done_mu_);
                cv_done_.wait(lk, [&]() { return done_.load(std::memory_order_acquire) >= n_threads_; });
            }
        }
    }

private:
    void worker_loop(int tid) {
        uint64_t my_gen = 0;
        while (true) {
            const std::function<void(int, int)>* local_fn = nullptr;
            int local_total = 0;
            int local_active = 0;
            for (int spin = 0; spin < 4096; ++spin) {
                if (gen_atomic_.load(std::memory_order_acquire) != my_gen) break;
            }
            {
                std::unique_lock<std::mutex> lk(mu_);
                cv_work_.wait(lk, [&]() { return gen_ != my_gen; });
                my_gen = gen_;
                if (stop_) return;
                local_fn = fn_;
                local_total = total_;
                local_active = active_;
            }
            if (tid < local_active) {
                int chunk = (local_total + local_active - 1) / local_active;
                int s = tid * chunk;
                int e = std::min(local_total, s + chunk);
                if (s < e) {
                    (*local_fn)(s, e);
                }
            }
            if (done_.fetch_add(1, std::memory_order_acq_rel) + 1 >= n_threads_) {
                std::lock_guard<std::mutex> lk(done_mu_);
                cv_done_.notify_one();
            }
        }
    }

    int n_threads_;
    std::vector<std::thread> workers_;
    std::mutex run_mu_;
    std::mutex mu_;
    std::mutex done_mu_;
    std::condition_variable cv_work_;
    std::condition_variable cv_done_;
    uint64_t gen_;
    std::atomic<uint64_t> gen_atomic_{0};
    bool stop_;
    const std::function<void(int, int)>* fn_ = nullptr;
    int total_ = 0;
    int active_ = 0;
    std::atomic<int> done_{0};
};

ThreadPool& pool() {
    static ThreadPool p;
    return p;
}

void parallel_for(int total, const std::function<void(int, int)>& fn) {
    pool().run(total, fn);
}

static inline float dot_f32(const float* a, const float* b, int k) {
    int i = 0;
    float sum = 0.0f;
#if defined(__AVX2__)
    __m256 acc = _mm256_setzero_ps();
    for (; i + 7 < k; i += 8) {
        __m256 va = _mm256_loadu_ps(a + i);
        __m256 vb = _mm256_loadu_ps(b + i);
        acc = _mm256_fmadd_ps(va, vb, acc);
    }
    alignas(32) float tmp[8];
    _mm256_store_ps(tmp, acc);
    sum = (tmp[0] + tmp[1]) + (tmp[2] + tmp[3]) + (tmp[4] + tmp[5]) + (tmp[6] + tmp[7]);
#elif defined(__ARM_NEON) || defined(__aarch64__)
    float32x4_t acc = vdupq_n_f32(0.0f);
    for (; i + 3 < k; i += 4) {
        acc = vmlaq_f32(acc, vld1q_f32(a + i), vld1q_f32(b + i));
    }
    float tmp[4];
    vst1q_f32(tmp, acc);
    sum = (tmp[0] + tmp[1]) + (tmp[2] + tmp[3]);
#endif
    for (; i < k; ++i) sum += a[i] * b[i];
    return sum;
}

float dot_q4_soa_q8_1(const uint8_t* w_row, const Q8_1Blk* x_row, int nblk) {
    const uint16_t* scales = reinterpret_cast<const uint16_t*>(w_row + (size_t)nblk * 16u);
    float acc = 0.0f;
#if defined(__AVX2__)
    const __m128i mask_lo = _mm_set1_epi8(0x0f);
    for (int b = 0; b < nblk; ++b) {
        const uint8_t* wq = w_row + (size_t)b * 16u;
        const int8_t* xq = x_row[b].qs;
        __m128i packed = _mm_loadu_si128(reinterpret_cast<const __m128i*>(wq));
        __m128i lo = _mm_and_si128(packed, mask_lo);
        __m128i hi = _mm_and_si128(_mm_srli_epi16(packed, 4), mask_lo);
        __m256i q256 = _mm256_set_m128i(hi, lo);
        __m256i x256 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(xq));
        __m256i prod16 = _mm256_maddubs_epi16(q256, x256);
        __m256i ones = _mm256_set1_epi16(1);
        __m256i prod32 = _mm256_madd_epi16(prod16, ones);
        __m128i lo32 = _mm256_castsi256_si128(prod32);
        __m128i hi32 = _mm256_extracti128_si256(prod32, 1);
        __m128i s32 = _mm_add_epi32(lo32, hi32);
        s32 = _mm_add_epi32(s32, _mm_srli_si128(s32, 8));
        s32 = _mm_add_epi32(s32, _mm_srli_si128(s32, 4));
        int32_t isum = _mm_cvtsi128_si32(s32) - 8 * (int32_t)x_row[b].qsum;
        acc += f16_to_f32(scales[b]) * f16_to_f32(x_row[b].d_f16) * (float)isum;
    }
#elif defined(__ARM_NEON) || defined(__aarch64__)
    const uint8x16_t mask_lo = vdupq_n_u8(0x0f);
    for (int b = 0; b < nblk; ++b) {
        const uint8_t* wq = w_row + (size_t)b * 16u;
        const int8_t* xq = x_row[b].qs;
        uint8x16_t packed = vld1q_u8(wq);
        int8x16_t lo = vreinterpretq_s8_u8(vandq_u8(packed, mask_lo));
        int8x16_t hi = vreinterpretq_s8_u8(vshrq_n_u8(packed, 4));
        int8x16_t x0 = vld1q_s8(xq);
        int8x16_t x1 = vld1q_s8(xq + 16);
#if defined(__ARM_FEATURE_DOTPROD)
        int32x4_t s = vdotq_s32(vdotq_s32(vdupq_n_s32(0), lo, x0), hi, x1);
#else
        int16x8_t p0 = vmull_s8(vget_low_s8(lo), vget_low_s8(x0));
        p0 = vmlal_s8(p0, vget_high_s8(lo), vget_high_s8(x0));
        int16x8_t p1 = vmull_s8(vget_low_s8(hi), vget_low_s8(x1));
        p1 = vmlal_s8(p1, vget_high_s8(hi), vget_high_s8(x1));
        int32x4_t s = vpaddlq_s16(vaddq_s16(p0, p1));
#endif
        int32_t isum = (int32_t)vaddvq_s32(s) - 8 * (int32_t)x_row[b].qsum;
        acc += f16_to_f32(scales[b]) * f16_to_f32(x_row[b].d_f16) * (float)isum;
    }
#else
    for (int b = 0; b < nblk; ++b) {
        const uint8_t* wq = w_row + (size_t)b * 16u;
        const int8_t* xq = x_row[b].qs;
        int32_t isum = 0;
        for (int j = 0; j < 16; ++j) {
            isum += (int32_t)(wq[j] & 0x0f) * (int32_t)xq[j];
            isum += (int32_t)(wq[j] >> 4) * (int32_t)xq[j + 16];
        }
        isum -= 8 * (int32_t)x_row[b].qsum;
        acc += f16_to_f32(scales[b]) * f16_to_f32(x_row[b].d_f16) * (float)isum;
    }
#endif
    return acc;
}

float dot_q8_0_q8_1(const uint8_t* w_row, const Q8_1Blk* x_row, int nblk) {
    float acc = 0.0f;
    for (int b = 0; b < nblk; ++b) {
        const uint8_t* wb = w_row + (size_t)b * 34u;
        uint16_t dh = (uint16_t)wb[0] | ((uint16_t)wb[1] << 8);
        const int8_t* wq = reinterpret_cast<const int8_t*>(wb + 2);
        const int8_t* xq = x_row[b].qs;
#if defined(__AVX2__)
        __m256i vw = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(wq));
        __m256i vx = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(xq));
        __m256i aw = _mm256_sign_epi8(vw, vw);
        __m256i sx = _mm256_sign_epi8(vx, vw);
        __m256i p16 = _mm256_maddubs_epi16(aw, sx);
        __m256i p32 = _mm256_madd_epi16(p16, _mm256_set1_epi16(1));
        __m128i s32 = _mm_add_epi32(_mm256_castsi256_si128(p32), _mm256_extracti128_si256(p32, 1));
        s32 = _mm_add_epi32(s32, _mm_srli_si128(s32, 8));
        s32 = _mm_add_epi32(s32, _mm_srli_si128(s32, 4));
        int32_t isum = _mm_cvtsi128_si32(s32);
#elif defined(__ARM_NEON) || defined(__aarch64__)
        int8x16_t w0 = vld1q_s8(wq);
        int8x16_t w1 = vld1q_s8(wq + 16);
        int8x16_t x0 = vld1q_s8(xq);
        int8x16_t x1 = vld1q_s8(xq + 16);
#if defined(__ARM_FEATURE_DOTPROD)
        int32x4_t s = vdotq_s32(vdotq_s32(vdupq_n_s32(0), w0, x0), w1, x1);
#else
        int16x8_t p0 = vmull_s8(vget_low_s8(w0), vget_low_s8(x0));
        p0 = vmlal_s8(p0, vget_high_s8(w0), vget_high_s8(x0));
        int16x8_t p1 = vmull_s8(vget_low_s8(w1), vget_low_s8(x1));
        p1 = vmlal_s8(p1, vget_high_s8(w1), vget_high_s8(x1));
        int32x4_t s = vpaddlq_s16(vaddq_s16(p0, p1));
#endif
        int32_t isum = (int32_t)vaddvq_s32(s);
#else
        int32_t isum = 0;
        for (int j = 0; j < 32; ++j) {
            isum += (int32_t)wq[j] * (int32_t)xq[j];
        }
#endif
        acc += f16_to_f32(dh) * f16_to_f32(x_row[b].d_f16) * (float)isum;
    }
    return acc;
}

void quantize_row_q8_1(const float* x, Q8_1Blk* out, int k) {
    int nblk = k >> 5;
    for (int b = 0; b < nblk; ++b) {
        const float* xb = x + (size_t)b * 32u;
        float amax = 0.0f;
        for (int j = 0; j < 32; ++j) {
            float a = std::fabs(xb[j]);
            if (a > amax) amax = a;
        }
        float d = amax / 127.0f;
        float inv = amax > 0.0f ? (127.0f / amax) : 0.0f;
        int32_t qsum = 0;
        for (int j = 0; j < 32; ++j) {
            int qi = (int)std::lrintf(xb[j] * inv);
            if (qi > 127) qi = 127;
            if (qi < -127) qi = -127;
            out[b].qs[j] = (int8_t)qi;
            qsum += qi;
        }
        out[b].d_f16 = f32_to_f16(d);
        out[b].qsum = (int16_t)qsum;
    }
}

}

static uint64_t detect_sys_ram() {
#if defined(_WIN32)
    MEMORYSTATUSEX st;
    st.dwLength = sizeof(st);
    if (GlobalMemoryStatusEx(&st) && st.ullTotalPhys > 0) return (uint64_t)st.ullTotalPhys;
#elif defined(__linux__)
    if (FILE* f = std::fopen("/proc/meminfo", "r")) {
        char line[256];
        while (std::fgets(line, sizeof(line), f)) {
            unsigned long long kb = 0;
            if (std::sscanf(line, "MemAvailable: %llu kB", &kb) == 1 ||
                std::sscanf(line, "MemTotal: %llu kB", &kb) == 1) {
                std::fclose(f);
                return (uint64_t)kb * 1024ull;
            }
        }
        std::fclose(f);
    }
#endif
    return 16ull << 30;
}

extern "C" {

RAD_API int hipMalloc(void** ptr, size_t size) {
    if (!ptr) return 1;
    size_t sz = size > 0 ? size : 16u;
#if defined(_WIN32)
    *ptr = _aligned_malloc(sz, 64);
    return *ptr ? 0 : 2;
#else
    void* p = nullptr;
    if (posix_memalign(&p, 64, sz) != 0) {
        *ptr = nullptr;
        return 2;
    }
    *ptr = p;
    return 0;
#endif
}

RAD_API int hipFree(void* ptr) {
    if (!ptr) return 0;
#if defined(_WIN32)
    _aligned_free(ptr);
#else
    std::free(ptr);
#endif
    return 0;
}

RAD_API int hipHostMalloc(void** ptr, size_t size, unsigned int) { return hipMalloc(ptr, size); }
RAD_API int hipHostFree(void* ptr) { return hipFree(ptr); }

RAD_API int hipMemcpy(void* dst, const void* src, size_t size, int) {
    if (size > 0 && dst && src && dst != src) std::memcpy(dst, src, size);
    return 0;
}

RAD_API int hipMemcpyAsync(void* dst, const void* src, size_t size, int kind, void*) {
    return hipMemcpy(dst, src, size, kind);
}

RAD_API int hipMemset(void* dst, int value, size_t size) {
    if (size > 0 && dst) std::memset(dst, value, size);
    return 0;
}

RAD_API int hipMemsetAsync(void* dst, int value, size_t size, void*) {
    return hipMemset(dst, value, size);
}

RAD_API int hipMemsetD32Async(void* dst, int value, size_t count, void*) {
    if (count > 0 && dst) {
        int32_t* p = reinterpret_cast<int32_t*>(dst);
        std::fill_n(p, count, value);
    }
    return 0;
}

RAD_API int hipStreamCreate(void** s) {
    if (s) *s = nullptr;
    return 0;
}
RAD_API int hipStreamDestroy(void*) { return 0; }
RAD_API int hipStreamSynchronize(void*) { return 0; }
RAD_API int hipDeviceSynchronize(void) { return 0; }
RAD_API int hipGetDeviceCount(int* count) {
    if (count) *count = 1;
    return 0;
}
RAD_API int hipGetDevice(int* dev) {
    if (dev) *dev = 0;
    return 0;
}
RAD_API int hipSetDevice(int) { return 0; }
RAD_API int hipMemGetInfo(size_t* free_b, size_t* total_b) {
    uint64_t ram = detect_sys_ram();
    if (total_b) *total_b = (size_t)ram;
    if (free_b) *free_b = (size_t)((ram * 75ull) / 100ull);
    return 0;
}
RAD_API int hipGetLastError(void) { return 0; }
RAD_API int hipDeviceCanAccessPeer(int* can, int, int) {
    if (can) *can = 0;
    return 0;
}
RAD_API int hipDeviceEnablePeerAccess(int, unsigned int) { return 0; }
RAD_API int hipStreamBeginCapture(void*, int) { return 999; }
RAD_API int hipStreamEndCapture(void*, void** g) {
    if (g) *g = nullptr;
    return 999;
}
RAD_API int hipGraphInstantiate(void** exec, void*, unsigned long long) {
    if (exec) *exec = nullptr;
    return 999;
}
RAD_API int hipGraphLaunch(void*, void*) { return 999; }
RAD_API int hipGraphExecDestroy(void*) { return 0; }
RAD_API int hipGraphDestroy(void*) { return 0; }
RAD_API int hipEventCreateWithFlags(void** e, unsigned int) {
    if (e) *e = nullptr;
    return 0;
}
RAD_API int hipEventRecord(void*, void*) { return 0; }
RAD_API int hipEventDestroy(void*) { return 0; }
RAD_API int hipEventElapsedTime(float* ms, void*, void*) {
    if (ms) *ms = 0.0f;
    return 0;
}
RAD_API int hipStreamWaitEvent(void*, void*, unsigned int) { return 0; }

RAD_API int rad_q8_0_to_q4_0(void*, const uint8_t* src, uint8_t* dst, size_t n_rows, int nblk) {
    size_t rbytes = rad_cpu::q4_soa_row_bytes(nblk);
    rad_cpu::parallel_for((int)n_rows, [&](int r0, int r1) {
        for (int r = r0; r < r1; ++r) {
            uint8_t* dr = dst + (size_t)r * rbytes;
            uint16_t* dd = reinterpret_cast<uint16_t*>(dr + (size_t)nblk * 16u);
            for (int b = 0; b < nblk; ++b) {
                const uint8_t* sb = src + ((size_t)r * (size_t)nblk + (size_t)b) * 34u;
                uint16_t dh = (uint16_t)sb[0] | ((uint16_t)sb[1] << 8);
                float d8 = rad_cpu::f16_to_f32(dh);
                float vals[32];
                float amax = 0.0f;
                float max_v = 0.0f;
                for (int i = 0; i < 32; ++i) {
                    float v = d8 * (float)((int8_t)sb[2 + i]);
                    vals[i] = v;
                    float a = std::fabs(v);
                    if (a > amax) {
                        amax = a;
                        max_v = v;
                    }
                }
                float d4 = max_v / -8.0f;
                float inv = (d4 != 0.0f) ? (1.0f / d4) : 0.0f;
                dd[b] = rad_cpu::f32_to_f16(d4);
                uint8_t* dq = dr + (size_t)b * 16u;
                for (int j = 0; j < 16; ++j) {
                    int q0 = (int)(vals[j] * inv + 8.5f);
                    int q1 = (int)(vals[j + 16] * inv + 8.5f);
                    if (q0 < 0) q0 = 0; else if (q0 > 15) q0 = 15;
                    if (q1 < 0) q1 = 0; else if (q1 > 15) q1 = 15;
                    dq[j] = (uint8_t)(q0 | (q1 << 4));
                }
            }
        }
    });
    return 0;
}

RAD_API int rad_bf16_to_q4_0(void*, const uint16_t* src, uint8_t* dst, size_t n_rows, int nblk) {
    size_t rbytes = rad_cpu::q4_soa_row_bytes(nblk);
    int k = nblk * 32;
    rad_cpu::parallel_for((int)n_rows, [&](int r0, int r1) {
        for (int r = r0; r < r1; ++r) {
            const uint16_t* sr = src + (size_t)r * (size_t)k;
            uint8_t* dr = dst + (size_t)r * rbytes;
            uint16_t* dd = reinterpret_cast<uint16_t*>(dr + (size_t)nblk * 16u);
            for (int b = 0; b < nblk; ++b) {
                float vals[32];
                float amax = 0.0f;
                float max_v = 0.0f;
                for (int i = 0; i < 32; ++i) {
                    float v = rad_cpu::bf16_to_f32(sr[b * 32 + i]);
                    vals[i] = v;
                    float a = std::fabs(v);
                    if (a > amax) {
                        amax = a;
                        max_v = v;
                    }
                }
                float d4 = max_v / -8.0f;
                float inv = (d4 != 0.0f) ? (1.0f / d4) : 0.0f;
                dd[b] = rad_cpu::f32_to_f16(d4);
                uint8_t* dq = dr + (size_t)b * 16u;
                for (int j = 0; j < 16; ++j) {
                    int q0 = (int)(vals[j] * inv + 8.5f);
                    int q1 = (int)(vals[j + 16] * inv + 8.5f);
                    if (q0 < 0) q0 = 0; else if (q0 > 15) q0 = 15;
                    if (q1 < 0) q1 = 0; else if (q1 > 15) q1 = 15;
                    dq[j] = (uint8_t)(q0 | (q1 << 4));
                }
            }
        }
    });
    return 0;
}

RAD_API int rad_bf16_to_q8_0(void*, const uint16_t* src, uint8_t* dst, size_t n_rows, int nblk) {
    int k = nblk * 32;
    rad_cpu::parallel_for((int)n_rows, [&](int r0, int r1) {
        for (int r = r0; r < r1; ++r) {
            const uint16_t* sr = src + (size_t)r * (size_t)k;
            for (int b = 0; b < nblk; ++b) {
                uint8_t* db = dst + ((size_t)r * (size_t)nblk + (size_t)b) * 34u;
                float vals[32];
                float amax = 0.0f;
                for (int i = 0; i < 32; ++i) {
                    float v = rad_cpu::bf16_to_f32(sr[b * 32 + i]);
                    vals[i] = v;
                    float a = std::fabs(v);
                    if (a > amax) amax = a;
                }
                float d = amax / 127.0f;
                float inv = amax > 0.0f ? (127.0f / amax) : 0.0f;
                uint16_t dh = rad_cpu::f32_to_f16(d);
                db[0] = (uint8_t)(dh & 0xffu);
                db[1] = (uint8_t)(dh >> 8);
                for (int i = 0; i < 32; ++i) {
                    int q = (int)std::lrintf(vals[i] * inv);
                    if (q > 127) q = 127; else if (q < -127) q = -127;
                    db[2 + i] = (uint8_t)(int8_t)q;
                }
            }
        }
    });
    return 0;
}

RAD_API int rad_bf16_to_q8_soa(void* s, const uint16_t* src, uint8_t* dst, size_t n_rows, int nblk) {
    return rad_bf16_to_q8_0(s, src, dst, n_rows, nblk);
}

RAD_API int rad_bf16_to_f32(void*, const uint16_t* src, float* dst, size_t n) {
    for (size_t i = 0; i < n; ++i) dst[i] = rad_cpu::bf16_to_f32(src[i]);
    return 0;
}

RAD_API int rad_quantize_q8_1(void*, const float* x, void* y, int k, int b) {
    int nblk = k >> 5;
    auto* out = reinterpret_cast<rad_cpu::Q8_1Blk*>(y);
    rad_cpu::parallel_for(b, [&](int t0, int t1) {
        for (int t = t0; t < t1; ++t) {
            rad_cpu::quantize_row_q8_1(x + (size_t)t * (size_t)k, out + (size_t)t * (size_t)nblk, k);
        }
    });
    return 0;
}

RAD_API int rad_quantize_q8_1_x3(void* s, const float* x0, const float* x1, const float* x2, void* y0, void* y1, void* y2, int k, int b) {
    rad_quantize_q8_1(s, x0, y0, k, b);
    rad_quantize_q8_1(s, x1, y1, k, b);
    rad_quantize_q8_1(s, x2, y2, k, b);
    return 0;
}

RAD_API int rad_gemm_q4_0_sudot4(void*, const uint8_t* w, const void* xq, float* y, int n, int k, int b) {
    int nblk = k >> 5;
    size_t rbytes = rad_cpu::q4_soa_row_bytes(nblk);
    const auto* xqp = reinterpret_cast<const rad_cpu::Q8_1Blk*>(xq);
    rad_cpu::parallel_for(n, [&](int r0, int r1) {
        for (int r = r0; r < r1; ++r) {
            const uint8_t* wr = w + (size_t)r * rbytes;
            for (int t = 0; t < b; ++t) {
                y[(size_t)t * (size_t)n + (size_t)r] = rad_cpu::dot_q4_soa_q8_1(wr, xqp + (size_t)t * (size_t)nblk, nblk);
            }
        }
    });
    return 0;
}

RAD_API int rad_gemm_q4_0_wmma(void* s, const uint8_t* w, const void* xq, float* y, int n, int k, int b) {
    return rad_gemm_q4_0_sudot4(s, w, xq, y, n, k, b);
}

RAD_API int rad_gemm_q8_0_sudot4(void*, const uint8_t* w, const void* xq, float* y, int n, int k, int b) {
    int nblk = k >> 5;
    size_t rbytes = (size_t)nblk * 34u;
    const auto* xqp = reinterpret_cast<const rad_cpu::Q8_1Blk*>(xq);
    rad_cpu::parallel_for(n, [&](int r0, int r1) {
        for (int r = r0; r < r1; ++r) {
            const uint8_t* wr = w + (size_t)r * rbytes;
            for (int t = 0; t < b; ++t) {
                y[(size_t)t * (size_t)n + (size_t)r] = rad_cpu::dot_q8_0_q8_1(wr, xqp + (size_t)t * (size_t)nblk, nblk);
            }
        }
    });
    return 0;
}

RAD_API int rad_gemm_q8_soa_sudot4(void* s, const uint8_t* w, const void* xq, float* y, int n, int k, int b) {
    return rad_gemm_q8_0_sudot4(s, w, xq, y, n, k, b);
}

RAD_API int rad_gemm_q8_0(void* s, const uint8_t* w, const float* x, float* y, int n, int k, int b) {
    int nblk = k >> 5;
    std::vector<rad_cpu::Q8_1Blk> tmp((size_t)b * (size_t)nblk);
    rad_quantize_q8_1(s, x, tmp.data(), k, b);
    return rad_gemm_q8_0_sudot4(s, w, tmp.data(), y, n, k, b);
}

RAD_API int rad_gemv_q8_0(void* s, const uint8_t* w, const float* x, float* y, int n, int k) {
    return rad_gemm_q8_0(s, w, x, y, n, k, 1);
}

RAD_API int rad_gemm_f32(void*, const float* w, const float* x, float* y, int n, int k, int b) {
    rad_cpu::parallel_for(n, [&](int r0, int r1) {
        for (int r = r0; r < r1; ++r) {
            const float* wr = w + (size_t)r * (size_t)k;
            for (int t = 0; t < b; ++t) {
                y[(size_t)t * (size_t)n + (size_t)r] = rad_cpu::dot_f32(wr, x + (size_t)t * (size_t)k, k);
            }
        }
    });
    return 0;
}

RAD_API int rad_gemv_f32(void* s, const float* w, const float* x, float* y, int n, int k) {
    return rad_gemm_f32(s, w, x, y, n, k, 1);
}

RAD_API int rad_gemm_bf16(void*, const uint16_t* w, const float* x, float* y, int n, int k, int b) {
    rad_cpu::parallel_for(n, [&](int r0, int r1) {
        for (int r = r0; r < r1; ++r) {
            const uint16_t* wr = w + (size_t)r * (size_t)k;
            for (int t = 0; t < b; ++t) {
                const float* xt = x + (size_t)t * (size_t)k;
                float sum = 0.0f;
                for (int i = 0; i < k; ++i) sum += rad_cpu::bf16_to_f32(wr[i]) * xt[i];
                y[(size_t)t * (size_t)n + (size_t)r] = sum;
            }
        }
    });
    return 0;
}

RAD_API int rad_gemv_bf16(void* s, const uint16_t* w, const float* x, float* y, int n, int k) {
    return rad_gemm_bf16(s, w, x, y, n, k, 1);
}

RAD_API int rad_gemm_f16_bias(void*, const uint16_t* w, const float* bias, const float* x, float* y, int n, int k, int b) {
    rad_cpu::parallel_for(n, [&](int r0, int r1) {
        for (int r = r0; r < r1; ++r) {
            const uint16_t* wr = w + (size_t)r * (size_t)k;
            float bv = bias ? bias[r] : 0.0f;
            for (int t = 0; t < b; ++t) {
                const float* xt = x + (size_t)t * (size_t)k;
                float sum = bv;
                for (int i = 0; i < k; ++i) sum += rad_cpu::f16_to_f32(wr[i]) * xt[i];
                y[(size_t)t * (size_t)n + (size_t)r] = sum;
            }
        }
    });
    return 0;
}

RAD_API int rad_llm_gemm_q1_0(void*, const uint8_t* w, const float* x, float* y, int n, int k, int b) {
    int nblk = k >> 7;
    size_t rbytes = (size_t)nblk * 18u;
    rad_cpu::parallel_for(n, [&](int r0, int r1) {
        for (int r = r0; r < r1; ++r) {
            const uint8_t* wr = w + (size_t)r * rbytes;
            for (int t = 0; t < b; ++t) {
                const float* xt = x + (size_t)t * (size_t)k;
                float acc = 0.0f;
                for (int bi = 0; bi < nblk; ++bi) {
                    const uint8_t* blk = wr + (size_t)bi * 18u;
                    float d = rad_cpu::f16_to_f32((uint16_t)blk[0] | ((uint16_t)blk[1] << 8));
                    float bs = 0.0f;
                    const float* xb = xt + (size_t)bi * 128u;
                    for (int j = 0; j < 128; ++j) {
                        float sgn = ((blk[2 + (j >> 3)] >> (j & 7)) & 1u) ? 1.0f : -1.0f;
                        bs += sgn * xb[j];
                    }
                    acc += d * bs;
                }
                y[(size_t)t * (size_t)n + (size_t)r] = acc;
            }
        }
    });
    return 0;
}

RAD_API int rad_llm_gemm_q2_0(void*, const uint8_t* w, const float* x, float* y, int n, int k, int b) {
    int nblk = k >> 6;
    size_t rbytes = (size_t)nblk * 18u;
    rad_cpu::parallel_for(n, [&](int r0, int r1) {
        for (int r = r0; r < r1; ++r) {
            const uint8_t* wr = w + (size_t)r * rbytes;
            for (int t = 0; t < b; ++t) {
                const float* xt = x + (size_t)t * (size_t)k;
                float acc = 0.0f;
                for (int bi = 0; bi < nblk; ++bi) {
                    const uint8_t* blk = wr + (size_t)bi * 18u;
                    float d = rad_cpu::f16_to_f32((uint16_t)blk[0] | ((uint16_t)blk[1] << 8));
                    float bs = 0.0f;
                    const float* xb = xt + (size_t)bi * 64u;
                    for (int j = 0; j < 64; ++j) {
                        int q = (int)((blk[2 + (j >> 2)] >> ((j & 3) * 2)) & 3u) - 1;
                        bs += (float)q * xb[j];
                    }
                    acc += d * bs;
                }
                y[(size_t)t * (size_t)n + (size_t)r] = acc;
            }
        }
    });
    return 0;
}

RAD_API int rad_gemv_nvfp4(void*, const uint8_t*, const float*, float*, int, int, float) { return -1; }

}
