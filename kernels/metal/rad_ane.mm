#import "rad_ane.h"
#import <Foundation/Foundation.h>
#import <CoreML/CoreML.h>
#import <Accelerate/Accelerate.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <atomic>
#include <mutex>
#include <thread>
#include <unordered_map>
#include <vector>

extern "C" int rad_mtl_is_tp_q4(const void* w);
extern "C" void rad_mtl_clear_f16_out(const void* ptr);

struct AneKey {
    uintptr_t w_ptr;
    uintptr_t b_ptr;
    int N;
    int K;
    int B;
    bool operator==(const AneKey& o) const {
        return w_ptr == o.w_ptr && b_ptr == o.b_ptr && N == o.N && K == o.K && B == o.B;
    }
};

struct AneKeyHash {
    size_t operator()(const AneKey& k) const {
        size_t h = (size_t)k.w_ptr ^ ((size_t)k.b_ptr << 1);
        h ^= (size_t)k.N * 0x9e3779b97f4a7c15ULL;
        h ^= (size_t)k.K * 0xbf58476d1ce4e5b9ULL;
        h ^= (size_t)k.B * 0x94d049bb133111ebULL;
        return h;
    }
};

struct AneEntry {
    MLModel* model;
    MLMultiArray* x_arr;
    MLDictionaryFeatureProvider* provider;
    size_t x_row_bytes;
    std::vector<float> tmp_in;
    std::vector<float> tmp_out;
};

static std::mutex g_ane_mtx;
static std::unordered_map<AneKey, AneEntry*, AneKeyHash> g_ane_cache;
static int g_ane_flag = -1;
static std::atomic<uint64_t> g_ane_calls{0};

uint64_t rad_ane_calls_total(void) {
    return g_ane_calls.load(std::memory_order_relaxed);
}

int rad_ane_enabled(void) {
    if (g_ane_flag < 0) {
        const char* env = getenv("RAD_ANE");
        if (env && strcmp(env, "0") == 0) {
            g_ane_flag = 0;
        } else {
            g_ane_flag = 1;
        }
    }
    return g_ane_flag;
}

static void pb_varint(std::vector<uint8_t>& b, uint64_t v) {
    while (v >= 0x80) {
        b.push_back((uint8_t)((v & 0x7f) | 0x80));
        v >>= 7;
    }
    b.push_back((uint8_t)v);
}

static void pb_tag(std::vector<uint8_t>& b, uint32_t f, uint32_t w) {
    pb_varint(b, ((uint64_t)f << 3) | w);
}

static void pb_bytes(std::vector<uint8_t>& b, uint32_t f, const void* p, size_t n) {
    pb_tag(b, f, 2);
    pb_varint(b, n);
    const uint8_t* u = reinterpret_cast<const uint8_t*>(p);
    b.insert(b.end(), u, u + n);
}

static void pb_str(std::vector<uint8_t>& b, uint32_t f, const char* s) {
    pb_bytes(b, f, s, strlen(s));
}

static void pb_msg(std::vector<uint8_t>& b, uint32_t f, const std::vector<uint8_t>& m) {
    pb_bytes(b, f, m.data(), m.size());
}

static void pb_u64(std::vector<uint8_t>& b, uint32_t f, uint64_t v) {
    pb_tag(b, f, 0);
    pb_varint(b, v);
}

static std::vector<uint8_t> make_array_feat(const char* name, int64_t c, int64_t h, int64_t w) {
    std::vector<uint8_t> at;
    pb_u64(at, 1, (uint64_t)c);
    pb_u64(at, 1, (uint64_t)h);
    pb_u64(at, 1, (uint64_t)w);
    pb_u64(at, 2, 65552);
    std::vector<uint8_t> ft;
    pb_msg(ft, 5, at);
    std::vector<uint8_t> fd;
    pb_str(fd, 1, name);
    pb_msg(fd, 3, ft);
    return fd;
}

static uint64_t fnv1a_bytes(uint64_t h, const void* p, size_t n) {
    const uint8_t* u = reinterpret_cast<const uint8_t*>(p);
    for (size_t i = 0; i < n; ++i) {
        h ^= u[i];
        h *= 1099511628211ULL;
    }
    return h;
}

static NSString* ane_cache_dir(void) {
    NSString* home = NSHomeDirectory();
    NSString* dir = [home stringByAppendingPathComponent:@".cache/rad-ane"];
    [[NSFileManager defaultManager] createDirectoryAtPath:dir withIntermediateDirectories:YES attributes:nil error:nil];
    return dir;
}

static AneEntry* compile_ane_linear(const uint16_t* W, const float* bias, int N, int K, int B) {
    @autoreleasepool {
        uint64_t h = 14695981039346656037ULL;
        int dims[4] = {N, K, B, bias ? 1 : 0};
        h = fnv1a_bytes(h, dims, sizeof(dims));
        h = fnv1a_bytes(h, W, (size_t)N * K * 2);
        if (bias) h = fnv1a_bytes(h, bias, (size_t)N * 4);

        NSString* cdir = ane_cache_dir();
        NSString* cpath = [cdir stringByAppendingPathComponent:
            [NSString stringWithFormat:@"ane_%016llx_%d_%d_%d.mlmodelc", (unsigned long long)h, N, K, B]];
        NSURL* comp = [NSURL fileURLWithPath:cpath];
        NSFileManager* fm = [NSFileManager defaultManager];
        NSError* err = nil;

        if (![fm fileExistsAtPath:cpath]) {
            std::vector<uint8_t> wp;
            pb_bytes(wp, 2, W, (size_t)N * K * 2);

            std::vector<uint8_t> valid;
            std::vector<uint8_t> conv;
            pb_u64(conv, 1, (uint64_t)N);
            pb_u64(conv, 2, (uint64_t)K);
            pb_u64(conv, 10, 1);
            pb_u64(conv, 20, 1);
            pb_u64(conv, 20, 1);
            pb_u64(conv, 30, 1);
            pb_u64(conv, 30, 1);
            pb_msg(conv, 50, valid);
            if (bias) {
                std::vector<uint16_t> b16(N);
                vImage_Buffer src_v = {(void*)bias, 1, (vImagePixelCount)N, (size_t)N * 4};
                vImage_Buffer dst_v = {b16.data(), 1, (vImagePixelCount)N, (size_t)N * 2};
                vImageConvert_PlanarFtoPlanar16F(&src_v, &dst_v, 0);
                std::vector<uint8_t> bp;
                pb_bytes(bp, 2, b16.data(), (size_t)N * 2);
                pb_u64(conv, 70, 1);
                pb_msg(conv, 90, wp);
                pb_msg(conv, 91, bp);
            } else {
                pb_msg(conv, 90, wp);
            }

            std::vector<uint8_t> layer;
            pb_str(layer, 1, "conv0");
            pb_str(layer, 2, "x");
            pb_str(layer, 3, "y");
            pb_msg(layer, 100, conv);

            std::vector<uint8_t> nn;
            pb_msg(nn, 1, layer);

            std::vector<uint8_t> desc;
            pb_msg(desc, 1, make_array_feat("x", K, 1, B));
            pb_msg(desc, 10, make_array_feat("y", N, 1, B));

            std::vector<uint8_t> model;
            pb_u64(model, 1, 7);
            pb_msg(model, 2, desc);
            pb_msg(model, 500, nn);

            NSString* tmpDir = NSTemporaryDirectory();
            NSString* fname = [NSString stringWithFormat:@"rad_ane_%016llx.mlmodel", (unsigned long long)h];
            NSString* path = [tmpDir stringByAppendingPathComponent:fname];
            NSData* data = [NSData dataWithBytes:model.data() length:model.size()];
            if (![data writeToFile:path atomically:YES]) return nullptr;

            NSURL* tmpComp = [MLModel compileModelAtURL:[NSURL fileURLWithPath:path] error:&err];
            [fm removeItemAtPath:path error:nil];
            if (!tmpComp) return nullptr;
            [fm removeItemAtURL:comp error:nil];
            if (![fm moveItemAtURL:tmpComp toURL:comp error:&err]) {
                comp = tmpComp;
            }
        }

        MLModelConfiguration* cfg = [[MLModelConfiguration alloc] init];
        cfg.computeUnits = MLComputeUnitsCPUAndNeuralEngine;
        MLModel* ml = [MLModel modelWithContentsOfURL:comp configuration:cfg error:&err];
        if (!ml) return nullptr;

        MLMultiArray* x_arr = [[MLMultiArray alloc] initWithShape:@[@(K), @1, @(B)]
                                                         dataType:MLMultiArrayDataTypeFloat16
                                                            error:&err];
        if (!x_arr) return nullptr;
        MLDictionaryFeatureProvider* prov =
            [[MLDictionaryFeatureProvider alloc] initWithDictionary:@{@"x": x_arr} error:&err];
        if (!prov) return nullptr;

        AneEntry* ent = new AneEntry();
        ent->model = ml;
        ent->x_arr = x_arr;
        ent->provider = prov;
        ent->x_row_bytes = (size_t)x_arr.strides[0].unsignedLongValue * 2;
        ent->tmp_in.resize((size_t)K * B);
        ent->tmp_out.resize((size_t)N * B);
        return ent;
    }
}

int rad_ane_gemm_f16_bias(
    hipStream_t s,
    const uint16_t* W,
    const float* bias,
    const float* X,
    float* Y,
    int N,
    int K,
    int B
) {
    if (!rad_ane_enabled()) return 0;
    const char* gemm_env = getenv("RAD_ANE_GEMM");
    if (!gemm_env || (strcmp(gemm_env, "1") != 0 && strcmp(gemm_env, "force") != 0)) return 0;
    const char* env = getenv("RAD_ANE");
    bool forced = (env && strcmp(env, "force") == 0) || (gemm_env && strcmp(gemm_env, "force") == 0);
    if (!forced && rad_mtl_has_nax()) return 0;
    if (B < 256 || K < 512 || N < 512 || (N < 4096 && K < 4096) || (K & 15) != 0 || (N & 15) != 0) return 0;

    rad_mtl_sync(s);
    AneKey key{(uintptr_t)W, (uintptr_t)bias, N, K, B};
    AneEntry* ent = nullptr;
    {
        std::lock_guard<std::mutex> lk(g_ane_mtx);
        auto it = g_ane_cache.find(key);
        if (it != g_ane_cache.end()) {
            ent = it->second;
        }
    }
    if (!ent) {
        ent = compile_ane_linear(W, bias, N, K, B);
        if (!ent) return 0;
        std::lock_guard<std::mutex> lk(g_ane_mtx);
        g_ane_cache.emplace(key, ent);
    }

    @autoreleasepool {
        vDSP_mtrans(X, 1, ent->tmp_in.data(), 1, (vDSP_Length)K, (vDSP_Length)B);
        vImage_Buffer src_v = {ent->tmp_in.data(), (vImagePixelCount)K, (vImagePixelCount)B, (size_t)B * 4};
        vImage_Buffer dst_v = {ent->x_arr.dataPointer, (vImagePixelCount)K, (vImagePixelCount)B, ent->x_row_bytes};
        vImageConvert_PlanarFtoPlanar16F(&src_v, &dst_v, 0);

        NSError* err = nil;
        id<MLFeatureProvider> out = [ent->model predictionFromFeatures:ent->provider error:&err];
        if (!out) return 0;
        g_ane_calls.fetch_add(1, std::memory_order_relaxed);
        MLMultiArray* y_arr = [out featureValueForName:@"y"].multiArrayValue;
        if (!y_arr) return 0;

        size_t y_row_bytes = (size_t)y_arr.strides[0].unsignedLongValue * 2;
        vImage_Buffer ys = {y_arr.dataPointer, (vImagePixelCount)N, (vImagePixelCount)B, y_row_bytes};
        vImage_Buffer yd = {ent->tmp_out.data(), (vImagePixelCount)N, (vImagePixelCount)B, (size_t)B * 4};
        vImageConvert_Planar16FtoPlanarF(&ys, &yd, 0);
        vDSP_mtrans(ent->tmp_out.data(), 1, Y, 1, (vDSP_Length)B, (vDSP_Length)N);
    }
    return 1;
}

struct AneConvKey {
    uintptr_t w_ptr;
    uintptr_t b_ptr;
    int cin;
    int cout;
    int hin;
    int win;
    int kh;
    int kw;
    int stride;
    int pad;
    bool operator==(const AneConvKey& o) const {
        return w_ptr == o.w_ptr && b_ptr == o.b_ptr && cin == o.cin && cout == o.cout
            && hin == o.hin && win == o.win && kh == o.kh && kw == o.kw
            && stride == o.stride && pad == o.pad;
    }
};

struct AneConvKeyHash {
    size_t operator()(const AneConvKey& k) const {
        size_t h = (size_t)k.w_ptr ^ ((size_t)k.b_ptr << 1);
        h ^= (size_t)k.cin * 0x9e3779b97f4a7c15ULL;
        h ^= (size_t)k.cout * 0xbf58476d1ce4e5b9ULL;
        h ^= (size_t)(k.hin * 65537 + k.win) * 0x94d049bb133111ebULL;
        h ^= (size_t)((k.kh << 8) | (k.kw << 4) | (k.stride << 2) | k.pad);
        return h;
    }
};

struct AneConvEntry {
    MLModel* model;
    MLMultiArray* x_arr;
    MLDictionaryFeatureProvider* provider;
    size_t x_c_stride;
    size_t x_h_stride;
};

static std::unordered_map<AneConvKey, AneConvEntry*, AneConvKeyHash> g_ane_conv_cache;

static AneConvEntry* compile_ane_conv2d(
    const float* W, const float* bias,
    int cin, int cout, int hin, int win, int hout, int wout, int kh, int kw, int stride, int pad
) {
    @autoreleasepool {
        size_t nw = (size_t)cout * (size_t)cin * (size_t)kh * (size_t)kw;
        uint64_t h = 14695981039346656037ULL;
        int dims[10] = {cin, cout, hin, win, hout, wout, kh, kw, stride, pad};
        h = fnv1a_bytes(h, dims, sizeof(dims));
        h = fnv1a_bytes(h, W, nw * 4u);
        if (bias) h = fnv1a_bytes(h, bias, (size_t)cout * 4u);

        NSString* cdir = ane_cache_dir();
        NSString* cpath = [cdir stringByAppendingPathComponent:
            [NSString stringWithFormat:@"anec_%016llx_%d_%d_%dx%d_%d.mlmodelc", (unsigned long long)h, cin, cout, hin, win, kh]];
        NSURL* comp = [NSURL fileURLWithPath:cpath];
        NSFileManager* fm = [NSFileManager defaultManager];
        NSError* err = nil;

        if (![fm fileExistsAtPath:cpath]) {
            std::vector<uint16_t> w16(nw);
            vImage_Buffer sw_v = {(void*)W, 1, (vImagePixelCount)nw, nw * 4u};
            vImage_Buffer dw_v = {w16.data(), 1, (vImagePixelCount)nw, nw * 2u};
            vImageConvert_PlanarFtoPlanar16F(&sw_v, &dw_v, 0);
            std::vector<uint8_t> wp;
            pb_bytes(wp, 2, w16.data(), nw * 2u);

            std::vector<uint8_t> pad_msg;
            std::vector<uint8_t> conv;
            pb_u64(conv, 1, (uint64_t)cout);
            pb_u64(conv, 2, (uint64_t)cin);
            pb_u64(conv, 10, 1);
            pb_u64(conv, 20, (uint64_t)kh);
            pb_u64(conv, 20, (uint64_t)kw);
            pb_u64(conv, 30, (uint64_t)stride);
            pb_u64(conv, 30, (uint64_t)stride);
            if (pad > 0) {
                pb_msg(conv, 51, pad_msg);
            } else {
                pb_msg(conv, 50, pad_msg);
            }
            if (bias) {
                std::vector<uint16_t> b16(cout);
                vImage_Buffer sb_v = {(void*)bias, 1, (vImagePixelCount)cout, (size_t)cout * 4u};
                vImage_Buffer db_v = {b16.data(), 1, (vImagePixelCount)cout, (size_t)cout * 2u};
                vImageConvert_PlanarFtoPlanar16F(&sb_v, &db_v, 0);
                std::vector<uint8_t> bp;
                pb_bytes(bp, 2, b16.data(), (size_t)cout * 2u);
                pb_u64(conv, 70, 1);
                pb_msg(conv, 90, wp);
                pb_msg(conv, 91, bp);
            } else {
                pb_msg(conv, 90, wp);
            }

            std::vector<uint8_t> layer;
            pb_str(layer, 1, "conv0");
            pb_str(layer, 2, "x");
            pb_str(layer, 3, "y");
            pb_msg(layer, 100, conv);

            std::vector<uint8_t> nn;
            pb_msg(nn, 1, layer);

            std::vector<uint8_t> desc;
            pb_msg(desc, 1, make_array_feat("x", cin, hin, win));
            pb_msg(desc, 10, make_array_feat("y", cout, hout, wout));

            std::vector<uint8_t> model;
            pb_u64(model, 1, 7);
            pb_msg(model, 2, desc);
            pb_msg(model, 500, nn);

            NSString* tmpDir = NSTemporaryDirectory();
            NSString* fname = [NSString stringWithFormat:@"rad_anec_%016llx.mlmodel", (unsigned long long)h];
            NSString* path = [tmpDir stringByAppendingPathComponent:fname];
            NSData* data = [NSData dataWithBytes:model.data() length:model.size()];
            if (![data writeToFile:path atomically:YES]) return nullptr;

            NSURL* tmpComp = [MLModel compileModelAtURL:[NSURL fileURLWithPath:path] error:&err];
            [fm removeItemAtPath:path error:nil];
            if (!tmpComp) return nullptr;
            [fm removeItemAtURL:comp error:nil];
            if (![fm moveItemAtURL:tmpComp toURL:comp error:&err]) {
                comp = tmpComp;
            }
        }

        MLModelConfiguration* cfg = [[MLModelConfiguration alloc] init];
        cfg.computeUnits = MLComputeUnitsCPUAndNeuralEngine;
        MLModel* ml = [MLModel modelWithContentsOfURL:comp configuration:cfg error:&err];
        if (!ml) return nullptr;

        MLMultiArray* x_arr = [[MLMultiArray alloc] initWithShape:@[@(cin), @(hin), @(win)]
                                                         dataType:MLMultiArrayDataTypeFloat16
                                                            error:&err];
        if (!x_arr) return nullptr;
        MLDictionaryFeatureProvider* prov =
            [[MLDictionaryFeatureProvider alloc] initWithDictionary:@{@"x": x_arr} error:&err];
        if (!prov) return nullptr;

        AneConvEntry* ent = new AneConvEntry();
        ent->model = ml;
        ent->x_arr = x_arr;
        ent->provider = prov;
        ent->x_c_stride = (size_t)x_arr.strides[0].unsignedLongValue;
        ent->x_h_stride = (size_t)x_arr.strides[1].unsignedLongValue;
        return ent;
    }
}

int rad_ane_conv2d_f32(
    hipStream_t s,
    const float* X,
    const float* W,
    const float* bias,
    float* Y,
    int cin,
    int cout,
    int hin,
    int win,
    int hout,
    int wout,
    int kh,
    int kw,
    int stride,
    int pad
) {
    if (!rad_ane_enabled()) return 0;
    const char* env = getenv("RAD_VAE_ANE");
    const char* env2 = getenv("RAD_ANE_VAE");
    bool forced = ((env && strcmp(env, "1") == 0) || (env2 && strcmp(env2, "1") == 0));
    if (!forced && rad_mtl_has_nax()) return 0;
    if (stride != 1) return 0;
    if (!((kh == 3 && kw == 3 && pad == 1) || (kh == 1 && kw == 1 && pad == 0))) return 0;
    if (cin < 32 || cout < 32 || hin * win < 1024) return 0;

    rad_mtl_sync(s);
    AneConvKey key{(uintptr_t)W, (uintptr_t)bias, cin, cout, hin, win, kh, kw, stride, pad};
    AneConvEntry* ent = nullptr;
    {
        std::lock_guard<std::mutex> lk(g_ane_mtx);
        auto it = g_ane_conv_cache.find(key);
        if (it != g_ane_conv_cache.end()) ent = it->second;
    }
    if (!ent) {
        ent = compile_ane_conv2d(W, bias, cin, cout, hin, win, hout, wout, kh, kw, stride, pad);
        if (!ent) return 0;
        std::lock_guard<std::mutex> lk(g_ane_mtx);
        g_ane_conv_cache.emplace(key, ent);
    }

    @autoreleasepool {
        uint16_t* xdst = reinterpret_cast<uint16_t*>(ent->x_arr.dataPointer);
        if (ent->x_c_stride == (size_t)hin * (size_t)win && ent->x_h_stride == (size_t)win) {
            size_t tot = (size_t)cin * (size_t)hin * (size_t)win;
            vImage_Buffer sv = {(void*)X, 1, (vImagePixelCount)tot, tot * 4u};
            vImage_Buffer dv = {xdst, 1, (vImagePixelCount)tot, tot * 2u};
            vImageConvert_PlanarFtoPlanar16F(&sv, &dv, 0);
        } else {
            for (int c = 0; c < cin; ++c) {
                vImage_Buffer sv = {(void*)(X + (size_t)c * (size_t)hin * (size_t)win), (vImagePixelCount)hin, (vImagePixelCount)win, (size_t)win * 4u};
                vImage_Buffer dv = {xdst + (size_t)c * ent->x_c_stride, (vImagePixelCount)hin, (vImagePixelCount)win, ent->x_h_stride * 2u};
                vImageConvert_PlanarFtoPlanar16F(&sv, &dv, 0);
            }
        }

        NSError* err = nil;
        id<MLFeatureProvider> out = [ent->model predictionFromFeatures:ent->provider error:&err];
        if (!out) return 0;
        g_ane_calls.fetch_add(1, std::memory_order_relaxed);
        MLMultiArray* y_arr = [out featureValueForName:@"y"].multiArrayValue;
        if (!y_arr) return 0;

        size_t y_c_stride = (size_t)y_arr.strides[0].unsignedLongValue;
        size_t y_h_stride = (size_t)y_arr.strides[1].unsignedLongValue;
        uint16_t* ysrc = reinterpret_cast<uint16_t*>(y_arr.dataPointer);
        if (y_c_stride == (size_t)hout * (size_t)wout && y_h_stride == (size_t)wout) {
            size_t tot = (size_t)cout * (size_t)hout * (size_t)wout;
            vImage_Buffer sv = {ysrc, 1, (vImagePixelCount)tot, tot * 2u};
            vImage_Buffer dv = {Y, 1, (vImagePixelCount)tot, tot * 4u};
            vImageConvert_Planar16FtoPlanarF(&sv, &dv, 0);
        } else {
            for (int c = 0; c < cout; ++c) {
                vImage_Buffer sv = {ysrc + (size_t)c * y_c_stride, (vImagePixelCount)hout, (vImagePixelCount)wout, y_h_stride * 2u};
                vImage_Buffer dv = {Y + (size_t)c * (size_t)hout * (size_t)wout, (vImagePixelCount)hout, (vImagePixelCount)wout, (size_t)wout * 4u};
                vImageConvert_Planar16FtoPlanarF(&sv, &dv, 0);
            }
        }
    }
    return 1;
}

struct AneMlpKey {
    uintptr_t w1_ptr;
    uintptr_t w2_ptr;
    int n_embd;
    int n_ff;
    int B;
    bool operator==(const AneMlpKey& o) const {
        return w1_ptr == o.w1_ptr && w2_ptr == o.w2_ptr && n_embd == o.n_embd && n_ff == o.n_ff && B == o.B;
    }
};

struct AneMlpKeyHash {
    size_t operator()(const AneMlpKey& k) const {
        size_t h = (size_t)k.w1_ptr ^ ((size_t)k.w2_ptr << 1);
        h ^= (size_t)k.n_embd * 0x9e3779b97f4a7c15ULL;
        h ^= (size_t)k.n_ff * 0xbf58476d1ce4e5b9ULL;
        h ^= (size_t)k.B * 0x94d049bb133111ebULL;
        return h;
    }
};

static std::unordered_map<AneMlpKey, AneEntry*, AneMlpKeyHash> g_ane_mlp_cache;

static std::vector<uint8_t> make_conv1x1_layer(
    const char* name, const char* in_name, const char* out_name,
    const uint16_t* W, const float* bias, int N, int K
) {
    std::vector<uint8_t> wp;
    pb_bytes(wp, 2, W, (size_t)N * (size_t)K * 2u);
    std::vector<uint8_t> valid;
    std::vector<uint8_t> conv;
    pb_u64(conv, 1, (uint64_t)N);
    pb_u64(conv, 2, (uint64_t)K);
    pb_u64(conv, 10, 1);
    pb_u64(conv, 20, 1);
    pb_u64(conv, 20, 1);
    pb_u64(conv, 30, 1);
    pb_u64(conv, 30, 1);
    pb_msg(conv, 50, valid);
    if (bias) {
        std::vector<uint16_t> b16(N);
        vImage_Buffer src_v = {(void*)bias, 1, (vImagePixelCount)N, (size_t)N * 4u};
        vImage_Buffer dst_v = {b16.data(), 1, (vImagePixelCount)N, (size_t)N * 2u};
        vImageConvert_PlanarFtoPlanar16F(&src_v, &dst_v, 0);
        std::vector<uint8_t> bp;
        pb_bytes(bp, 2, b16.data(), (size_t)N * 2u);
        pb_u64(conv, 70, 1);
        pb_msg(conv, 90, wp);
        pb_msg(conv, 91, bp);
    } else {
        pb_msg(conv, 90, wp);
    }
    std::vector<uint8_t> layer;
    pb_str(layer, 1, name);
    pb_str(layer, 2, in_name);
    pb_str(layer, 3, out_name);
    pb_msg(layer, 100, conv);
    return layer;
}

static std::vector<uint8_t> make_array_feat4(const char* name, int64_t n, int64_t c, int64_t h, int64_t w) {
    std::vector<uint8_t> at;
    pb_u64(at, 1, (uint64_t)n);
    pb_u64(at, 1, (uint64_t)c);
    pb_u64(at, 1, (uint64_t)h);
    pb_u64(at, 1, (uint64_t)w);
    pb_u64(at, 2, 65552);
    std::vector<uint8_t> ft;
    pb_msg(ft, 5, at);
    std::vector<uint8_t> fd;
    pb_str(fd, 1, name);
    pb_msg(fd, 3, ft);
    return fd;
}

static AneEntry* compile_ane_vit_mlp(
    const uint16_t* W1, const float* b1, const uint16_t* W2, const float* b2,
    int n_embd, int n_ff, int B
) {
    @autoreleasepool {
        uint64_t h = 14695981039346656037ULL;
        int dims[5] = {n_embd, n_ff, B, b1 ? 1 : 0, b2 ? 1 : 0};
        h = fnv1a_bytes(h, dims, sizeof(dims));
        h = fnv1a_bytes(h, W1, (size_t)n_ff * (size_t)n_embd * 2u);
        h = fnv1a_bytes(h, W2, (size_t)n_embd * (size_t)n_ff * 2u);
        if (b1) h = fnv1a_bytes(h, b1, (size_t)n_ff * 4u);
        if (b2) h = fnv1a_bytes(h, b2, (size_t)n_embd * 4u);

        NSString* cdir = ane_cache_dir();
        NSString* cpath = [cdir stringByAppendingPathComponent:
            [NSString stringWithFormat:@"anemlp2_%016llx_%d_%d_%d.mlmodelc", (unsigned long long)h, n_embd, n_ff, B]];
        NSURL* comp = [NSURL fileURLWithPath:cpath];
        NSFileManager* fm = [NSFileManager defaultManager];
        NSError* err = nil;

        if (![fm fileExistsAtPath:cpath]) {
            std::vector<uint8_t> l1 = make_conv1x1_layer("fc1", "x", "h1", W1, b1, n_ff, n_embd);

            std::vector<uint8_t> gelu_params;
            pb_u64(gelu_params, 1, 1);
            std::vector<uint8_t> l_act;
            pb_str(l_act, 1, "gelu0");
            pb_str(l_act, 2, "h1");
            pb_str(l_act, 3, "h2");
            pb_msg(l_act, 795, gelu_params);

            std::vector<uint8_t> l2 = make_conv1x1_layer("fc2", "h2", "y", W2, b2, n_embd, n_ff);

            std::vector<uint8_t> nn;
            pb_msg(nn, 1, l1);
            pb_msg(nn, 1, l_act);
            pb_msg(nn, 1, l2);
            pb_u64(nn, 5, 1);

            std::vector<uint8_t> desc;
            pb_msg(desc, 1, make_array_feat4("x", 1, n_embd, 1, B));
            pb_msg(desc, 10, make_array_feat4("y", 1, n_embd, 1, B));

            std::vector<uint8_t> model;
            pb_u64(model, 1, 7);
            pb_msg(model, 2, desc);
            pb_msg(model, 500, nn);

            NSString* tmpDir = NSTemporaryDirectory();
            NSString* fname = [NSString stringWithFormat:@"rad_anemlp_%016llx.mlmodel", (unsigned long long)h];
            NSString* path = [tmpDir stringByAppendingPathComponent:fname];
            NSData* data = [NSData dataWithBytes:model.data() length:model.size()];
            if (![data writeToFile:path atomically:YES]) return nullptr;

            NSURL* tmpComp = [MLModel compileModelAtURL:[NSURL fileURLWithPath:path] error:&err];
            [fm removeItemAtPath:path error:nil];
            if (!tmpComp) return nullptr;
            [fm removeItemAtURL:comp error:nil];
            if (![fm moveItemAtURL:tmpComp toURL:comp error:&err]) {
                comp = tmpComp;
            }
        }

        MLModelConfiguration* cfg = [[MLModelConfiguration alloc] init];
        cfg.computeUnits = MLComputeUnitsCPUAndNeuralEngine;
        MLModel* ml = [MLModel modelWithContentsOfURL:comp configuration:cfg error:&err];
        if (!ml) return nullptr;

        MLMultiArray* x_arr = [[MLMultiArray alloc] initWithShape:@[@1, @(n_embd), @1, @(B)]
                                                         dataType:MLMultiArrayDataTypeFloat16
                                                            error:&err];
        if (!x_arr) return nullptr;
        MLDictionaryFeatureProvider* prov =
            [[MLDictionaryFeatureProvider alloc] initWithDictionary:@{@"x": x_arr} error:&err];
        if (!prov) return nullptr;

        AneEntry* ent = new AneEntry();
        ent->model = ml;
        ent->x_arr = x_arr;
        ent->provider = prov;
        ent->x_row_bytes = (size_t)x_arr.strides[1].unsignedLongValue * 2u;
        ent->tmp_in.resize((size_t)n_embd * (size_t)B);
        ent->tmp_out.resize((size_t)n_embd * (size_t)B);
        return ent;
    }
}

int rad_ane_vit_mlp_f16(
    hipStream_t s,
    const uint16_t* W1,
    const float* b1,
    const uint16_t* W2,
    const float* b2,
    const float* X,
    float* Y,
    int n_embd,
    int n_ff,
    int B
) {
    if (!rad_ane_enabled()) return 0;
    const char* gemm_env = getenv("RAD_ANE_GEMM");
    if (!gemm_env || (strcmp(gemm_env, "1") != 0 && strcmp(gemm_env, "force") != 0)) return 0;
    const char* env = getenv("RAD_ANE");
    bool forced = (env && strcmp(env, "force") == 0) || (gemm_env && strcmp(gemm_env, "force") == 0);
    if (!forced && rad_mtl_has_nax()) return 0;
    if (B < 256 || n_embd < 256 || n_ff < 1024 || (n_embd & 15) != 0 || (n_ff & 15) != 0) return 0;

    rad_mtl_sync(s);
    AneMlpKey key{(uintptr_t)W1, (uintptr_t)W2, n_embd, n_ff, B};
    AneEntry* ent = nullptr;
    {
        std::lock_guard<std::mutex> lk(g_ane_mtx);
        auto it = g_ane_mlp_cache.find(key);
        if (it != g_ane_mlp_cache.end()) ent = it->second;
    }
    if (!ent) {
        ent = compile_ane_vit_mlp(W1, b1, W2, b2, n_embd, n_ff, B);
        if (!ent) return 0;
        std::lock_guard<std::mutex> lk(g_ane_mtx);
        g_ane_mlp_cache.emplace(key, ent);
    }

    @autoreleasepool {
        vDSP_mtrans(X, 1, ent->tmp_in.data(), 1, (vDSP_Length)n_embd, (vDSP_Length)B);
        vImage_Buffer src_v = {ent->tmp_in.data(), (vImagePixelCount)n_embd, (vImagePixelCount)B, (size_t)B * 4u};
        vImage_Buffer dst_v = {ent->x_arr.dataPointer, (vImagePixelCount)n_embd, (vImagePixelCount)B, ent->x_row_bytes};
        vImageConvert_PlanarFtoPlanar16F(&src_v, &dst_v, 0);

        NSError* err = nil;
        id<MLFeatureProvider> out = [ent->model predictionFromFeatures:ent->provider error:&err];
        if (!out) return 0;
        g_ane_calls.fetch_add(1, std::memory_order_relaxed);
        MLMultiArray* y_arr = [out featureValueForName:@"y"].multiArrayValue;
        if (!y_arr) return 0;

        size_t y_row_bytes = (size_t)y_arr.strides[1].unsignedLongValue * 2u;
        vImage_Buffer ys = {y_arr.dataPointer, (vImagePixelCount)n_embd, (vImagePixelCount)B, y_row_bytes};
        vImage_Buffer yd = {ent->tmp_out.data(), (vImagePixelCount)n_embd, (vImagePixelCount)B, (size_t)B * 4u};
        vImageConvert_Planar16FtoPlanarF(&ys, &yd, 0);
        vDSP_mtrans(ent->tmp_out.data(), 1, Y, 1, (vDSP_Length)B, (vDSP_Length)n_embd);
    }
    return 1;
}

struct AneSwiKey {
    uintptr_t wg;
    uintptr_t wu;
    uintptr_t wd;
    int n_embd;
    int n_ff;
    int chunk;
    int act_kind;
    bool operator==(const AneSwiKey& o) const {
        return wg == o.wg && wu == o.wu && wd == o.wd
            && n_embd == o.n_embd && n_ff == o.n_ff
            && chunk == o.chunk && act_kind == o.act_kind;
    }
};

struct AneSwiKeyHash {
    size_t operator()(const AneSwiKey& k) const {
        size_t h = (size_t)k.wg ^ ((size_t)k.wu << 1) ^ ((size_t)k.wd << 2);
        h ^= (size_t)k.n_embd * 0x9e3779b97f4a7c15ULL;
        h ^= (size_t)k.n_ff * 0xbf58476d1ce4e5b9ULL;
        h ^= (size_t)k.chunk * 0x94d049bb133111ebULL;
        h ^= (size_t)k.act_kind * 0x517cc1b727220a95ULL;
        return h;
    }
};

static std::unordered_map<AneSwiKey, AneEntry*, AneSwiKeyHash> g_ane_swi_cache;
static std::atomic<size_t> g_ane_swi_bytes{0};
static constexpr size_t kAneSwiMaxBytes = 3500ULL * 1024ULL * 1024ULL;

static inline size_t ane_swi_budget_bytes(void) {
    size_t ws = rad_mtl_max_working_set_bytes();
    if (ws > 0 && ws <= 18ULL * 1024ULL * 1024ULL * 1024ULL) {
        size_t cap = ws / 12ULL;
        if (cap < 256ULL * 1024ULL * 1024ULL) cap = 256ULL * 1024ULL * 1024ULL;
        if (cap > 1024ULL * 1024ULL * 1024ULL) cap = 1024ULL * 1024ULL * 1024ULL;
        return cap;
    }
    return kAneSwiMaxBytes;
}

static inline int ane_llm_chunk_size(int n_embd, int n_ff) {
    if (n_ff == 8192 && n_embd <= 2048) return 256;
    return 128;
}

static inline uint32_t ane_nax_tp_lane(int cx, int cy) {
    return (uint32_t)(cx & 1) | ((uint32_t)(cy & 3) << 1) | ((uint32_t)(cx & 2) << 2) | ((uint32_t)(cy & 4) << 2);
}

static inline float ane_f16_to_f32(uint16_t bits) {
    _Float16 h;
    memcpy(&h, &bits, 2);
    return (float)h;
}

static inline uint64_t fnv1a_fast(uint64_t h, const void* p, size_t n) {
    const uint64_t* u64 = reinterpret_cast<const uint64_t*>(p);
    size_t n64 = n >> 3;
    for (size_t i = 0; i < n64; ++i) {
        h ^= u64[i];
        h *= 1099511628211ULL;
    }
    const uint8_t* tail = reinterpret_cast<const uint8_t*>(p) + (n64 << 3);
    for (size_t i = 0; i < (n & 7u); ++i) {
        h ^= tail[i];
        h *= 1099511628211ULL;
    }
    return h;
}

static size_t ane_weight_bytes(int rows, int cols, int fmt, bool is_tp_q4) {
    if (fmt == 0) {
        int nblk = cols >> 5;
        if (is_tp_q4) return (size_t)((rows + 31) >> 5) * (size_t)nblk * 576u;
        size_t rbytes = (size_t)nblk * 16u + (((size_t)nblk * 2u + 15u) & ~15u);
        return (size_t)rows * rbytes;
    }
    if (fmt == 1) return (size_t)rows * (size_t)(cols >> 5) * 34u;
    if (fmt == 2) return (size_t)rows * (size_t)(cols >> 6) * 18u;
    if (fmt == 3) return (size_t)rows * (size_t)cols * 2u;
    if (fmt == 4) return (size_t)rows * (size_t)cols * 4u;
    return 0;
}

static void ane_dequant_row(const uint8_t* W, int row, int cols, int fmt, bool is_tp_q4, float* dst) {
    if (fmt == 0) {
        int nblk = cols >> 5;
        if (is_tp_q4) {
            int n_tile = row >> 5;
            int r_in = row & 31;
            int q = r_in >> 3;
            int cy = r_in & 7;
            const uint8_t* tbase = W + (size_t)n_tile * (size_t)nblk * 576u;
            for (int b = 0; b < nblk; ++b) {
                const uint8_t* bp = tbase + (size_t)b * 576u;
                uint16_t dh = reinterpret_cast<const uint16_t*>(bp + 512u)[cy * 4 + q];
                float d = ane_f16_to_f32(dh);
                float* out = dst + (size_t)b * 32u;
                for (int cx = 0; cx < 4; ++cx) {
                    uint32_t ln = ane_nax_tp_lane(cx, cy);
                    uint32_t w32 = reinterpret_cast<const uint32_t*>(bp)[ln * 4u + (uint32_t)q];
                    for (int t = 0; t < 4; ++t) {
                        uint8_t bv = (uint8_t)((w32 >> (t * 8)) & 0xffu);
                        out[cx * 4 + t] = (float)((int)(bv & 0x0fu) - 8) * d;
                        out[16 + cx * 4 + t] = (float)((int)(bv >> 4) - 8) * d;
                    }
                }
            }
            return;
        }
        size_t rbytes = (size_t)nblk * 16u + (((size_t)nblk * 2u + 15u) & ~15u);
        const uint8_t* rp = W + (size_t)row * rbytes;
        const uint16_t* dp = reinterpret_cast<const uint16_t*>(rp + (size_t)nblk * 16u);
        for (int b = 0; b < nblk; ++b) {
            float d = ane_f16_to_f32(dp[b]);
            const uint8_t* qs = rp + (size_t)b * 16u;
            float* out = dst + (size_t)b * 32u;
            for (int j = 0; j < 16; ++j) {
                uint8_t bv = qs[j];
                out[j] = (float)((int)(bv & 0x0fu) - 8) * d;
                out[16 + j] = (float)((int)(bv >> 4) - 8) * d;
            }
        }
        return;
    }
    if (fmt == 1) {
        int nblk = cols >> 5;
        const uint8_t* rp = W + (size_t)row * (size_t)nblk * 34u;
        for (int b = 0; b < nblk; ++b) {
            const uint8_t* bp = rp + (size_t)b * 34u;
            uint16_t dh = (uint16_t)bp[0] | ((uint16_t)bp[1] << 8);
            float d = ane_f16_to_f32(dh);
            float* out = dst + (size_t)b * 32u;
            for (int j = 0; j < 32; ++j) {
                out[j] = (float)((int8_t)bp[2 + j]) * d;
            }
        }
        return;
    }
    if (fmt == 2) {
        int nblk = cols >> 6;
        const uint8_t* rp = W + (size_t)row * (size_t)nblk * 18u;
        for (int b = 0; b < nblk; ++b) {
            const uint8_t* bp = rp + (size_t)b * 18u;
            uint16_t dh = (uint16_t)bp[0] | ((uint16_t)bp[1] << 8);
            float d = ane_f16_to_f32(dh);
            float* out = dst + (size_t)b * 64u;
            for (int j = 0; j < 16; ++j) {
                uint8_t bv = bp[2 + j];
                out[j * 4 + 0] = (float)((int)((bv >> 0) & 3u) - 1) * d;
                out[j * 4 + 1] = (float)((int)((bv >> 2) & 3u) - 1) * d;
                out[j * 4 + 2] = (float)((int)((bv >> 4) & 3u) - 1) * d;
                out[j * 4 + 3] = (float)((int)((bv >> 6) & 3u) - 1) * d;
            }
        }
        return;
    }
    if (fmt == 3) {
        const uint16_t* rp = reinterpret_cast<const uint16_t*>(W) + (size_t)row * (size_t)cols;
        for (int c = 0; c < cols; ++c) {
            uint32_t u = (uint32_t)rp[c] << 16;
            memcpy(&dst[c], &u, 4);
        }
        return;
    }
    if (fmt == 4) {
        const float* rp = reinterpret_cast<const float*>(W) + (size_t)row * (size_t)cols;
        memcpy(dst, rp, (size_t)cols * 4u);
    }
}

static std::vector<uint8_t> make_conv1x1_i8_layer(
    const char* name,
    const char* in_name,
    const char* out_name,
    const uint8_t* W,
    int cout,
    int cin,
    int fmt,
    bool is_tp_q4
) {
    std::vector<uint8_t> wq((size_t)cout * (size_t)cin);
    std::vector<float> scales((size_t)cout);
    std::vector<float> biases((size_t)cout);
    std::vector<float> row_f((size_t)cin);
    for (int r = 0; r < cout; ++r) {
        ane_dequant_row(W, r, cin, fmt, is_tp_q4, row_f.data());
        float amax = 1e-8f;
        for (int c = 0; c < cin; ++c) {
            float a = fabsf(row_f[c]);
            if (a > amax) amax = a;
        }
        float sc = amax / 127.0f;
        float inv = 127.0f / amax;
        scales[r] = sc;
        biases[r] = -128.0f * sc;
        uint8_t* qrow = wq.data() + (size_t)r * (size_t)cin;
        for (int c = 0; c < cin; ++c) {
            int q = (int)lrintf(row_f[c] * inv) + 128;
            if (q < 1) q = 1;
            if (q > 255) q = 255;
            qrow[c] = (uint8_t)q;
        }
    }
    std::vector<uint8_t> lq;
    pb_bytes(lq, 1, scales.data(), scales.size() * 4u);
    pb_bytes(lq, 2, biases.data(), biases.size() * 4u);
    std::vector<uint8_t> qp;
    pb_u64(qp, 1, 8);
    pb_msg(qp, 101, lq);
    std::vector<uint8_t> wp;
    pb_bytes(wp, 30, wq.data(), wq.size());
    pb_msg(wp, 40, qp);

    std::vector<uint8_t> valid;
    std::vector<uint8_t> conv;
    pb_u64(conv, 1, (uint64_t)cout);
    pb_u64(conv, 2, (uint64_t)cin);
    pb_u64(conv, 10, 1);
    pb_u64(conv, 20, 1);
    pb_u64(conv, 20, 1);
    pb_u64(conv, 30, 1);
    pb_u64(conv, 30, 1);
    pb_msg(conv, 50, valid);
    pb_msg(conv, 90, wp);

    std::vector<uint8_t> layer;
    pb_str(layer, 1, name);
    pb_str(layer, 2, in_name);
    pb_str(layer, 3, out_name);
    pb_msg(layer, 100, conv);
    return layer;
}

static AneEntry* compile_ane_swiglu_i8(
    const uint8_t* w_gate,
    const uint8_t* w_up,
    const uint8_t* w_down,
    int fmt,
    int n_embd,
    int n_ff,
    int chunk,
    int act_kind
) {
    @autoreleasepool {
        size_t est_bytes = 3u * (size_t)n_embd * (size_t)n_ff;
        if (g_ane_swi_bytes.load() + est_bytes > ane_swi_budget_bytes()) return nullptr;

        bool tp_g = (fmt == 0 && rad_mtl_is_tp_q4(w_gate) != 0);
        bool tp_u = (fmt == 0 && rad_mtl_is_tp_q4(w_up) != 0);
        bool tp_d = (fmt == 0 && rad_mtl_is_tp_q4(w_down) != 0);

        uint64_t h = 14695981039346656037ULL;
        int dims[6] = {n_embd, n_ff, chunk, fmt, act_kind, (tp_g ? 1 : 0)};
        h = fnv1a_fast(h, dims, sizeof(dims));
        h = fnv1a_fast(h, w_gate, ane_weight_bytes(n_ff, n_embd, fmt, tp_g));
        h = fnv1a_fast(h, w_up, ane_weight_bytes(n_ff, n_embd, fmt, tp_u));
        h = fnv1a_fast(h, w_down, ane_weight_bytes(n_embd, n_ff, fmt, tp_d));

        NSString* cdir = ane_cache_dir();
        NSString* cpath = [cdir stringByAppendingPathComponent:
            [NSString stringWithFormat:@"aneswi1_%016llx_%d_%d_%d.mlmodelc", (unsigned long long)h, n_embd, n_ff, chunk]];
        NSURL* comp = [NSURL fileURLWithPath:cpath];
        NSFileManager* fm = [NSFileManager defaultManager];
        NSError* err = nil;

        if (![fm fileExistsAtPath:cpath]) {
            std::vector<uint8_t> nn;
            pb_msg(nn, 1, make_conv1x1_i8_layer("gate", "x", "g", w_gate, n_ff, n_embd, fmt, tp_g));
            pb_msg(nn, 1, make_conv1x1_i8_layer("up", "x", "u", w_up, n_ff, n_embd, fmt, tp_u));
            if (act_kind == 1) {
                std::vector<uint8_t> gp;
                pb_u64(gp, 1, 1);
                std::vector<uint8_t> lact;
                pb_str(lact, 1, "gelu0");
                pb_str(lact, 2, "g");
                pb_str(lact, 3, "ga");
                pb_msg(lact, 795, gp);
                pb_msg(nn, 1, lact);
            } else {
                std::vector<uint8_t> sig, act, lsig;
                pb_msg(act, 40, sig);
                pb_str(lsig, 1, "sig");
                pb_str(lsig, 2, "g");
                pb_str(lsig, 3, "sg");
                pb_msg(lsig, 130, act);
                pb_msg(nn, 1, lsig);

                std::vector<uint8_t> mp, lsilu;
                pb_str(lsilu, 1, "silu");
                pb_str(lsilu, 2, "g");
                pb_str(lsilu, 2, "sg");
                pb_str(lsilu, 3, "ga");
                pb_msg(lsilu, 231, mp);
                pb_msg(nn, 1, lsilu);
            }
            std::vector<uint8_t> mp2, lmul;
            pb_str(lmul, 1, "gu");
            pb_str(lmul, 2, "ga");
            pb_str(lmul, 2, "u");
            pb_str(lmul, 3, "h");
            pb_msg(lmul, 231, mp2);
            pb_msg(nn, 1, lmul);
            pb_msg(nn, 1, make_conv1x1_i8_layer("down", "h", "y", w_down, n_embd, n_ff, fmt, tp_d));
            pb_u64(nn, 5, 1);

            std::vector<uint8_t> desc;
            pb_msg(desc, 1, make_array_feat4("x", 1, n_embd, 1, chunk));
            pb_msg(desc, 10, make_array_feat4("y", 1, n_embd, 1, chunk));

            std::vector<uint8_t> model;
            pb_u64(model, 1, 7);
            pb_msg(model, 2, desc);
            pb_msg(model, 500, nn);

            NSString* tmpDir = NSTemporaryDirectory();
            NSString* fname = [NSString stringWithFormat:@"rad_aneswi_%016llx_%u.mlmodel", (unsigned long long)h, (unsigned int)arc4random()];
            NSString* path = [tmpDir stringByAppendingPathComponent:fname];
            NSData* data = [NSData dataWithBytes:model.data() length:model.size()];
            if (![data writeToFile:path atomically:YES]) return nullptr;

            NSURL* tmpComp = [MLModel compileModelAtURL:[NSURL fileURLWithPath:path] error:&err];
            [fm removeItemAtPath:path error:nil];
            if (!tmpComp) return nullptr;
            if (![fm fileExistsAtPath:cpath]) {
                if (![fm moveItemAtURL:tmpComp toURL:comp error:&err]) {
                    if (![fm fileExistsAtPath:cpath]) comp = tmpComp;
                }
            } else {
                [fm removeItemAtURL:tmpComp error:nil];
            }
        }

        MLModelConfiguration* cfg = [[MLModelConfiguration alloc] init];
        cfg.computeUnits = MLComputeUnitsCPUAndNeuralEngine;
        MLModel* ml = [MLModel modelWithContentsOfURL:comp configuration:cfg error:&err];
        if (!ml) return nullptr;

        MLMultiArray* x_arr = [[MLMultiArray alloc] initWithShape:@[@1, @(n_embd), @1, @(chunk)]
                                                         dataType:MLMultiArrayDataTypeFloat16
                                                            error:&err];
        if (!x_arr) return nullptr;
        MLDictionaryFeatureProvider* prov =
            [[MLDictionaryFeatureProvider alloc] initWithDictionary:@{@"x": x_arr} error:&err];
        if (!prov) return nullptr;

        g_ane_swi_bytes.fetch_add(est_bytes);
        AneEntry* ent = new AneEntry();
        ent->model = ml;
        ent->x_arr = x_arr;
        ent->provider = prov;
        ent->x_row_bytes = (size_t)x_arr.strides[1].unsignedLongValue * 2u;
        ent->tmp_in.resize((size_t)n_embd * (size_t)chunk);
        ent->tmp_out.resize((size_t)n_embd * (size_t)chunk);
        return ent;
    }
}

static AneEntry* get_or_compile_ane_swiglu(
    const uint8_t* w_gate,
    const uint8_t* w_up,
    const uint8_t* w_down,
    int fmt,
    int n_embd,
    int n_ff,
    int chunk,
    int act_kind
) {
    AneSwiKey key{(uintptr_t)w_gate, (uintptr_t)w_up, (uintptr_t)w_down, n_embd, n_ff, chunk, act_kind};
    {
        std::lock_guard<std::mutex> lk(g_ane_mtx);
        auto it = g_ane_swi_cache.find(key);
        if (it != g_ane_swi_cache.end()) return it->second;
    }
    AneEntry* ent = compile_ane_swiglu_i8(w_gate, w_up, w_down, fmt, n_embd, n_ff, chunk, act_kind);
    if (!ent) return nullptr;
    std::lock_guard<std::mutex> lk(g_ane_mtx);
    auto it = g_ane_swi_cache.find(key);
    if (it != g_ane_swi_cache.end()) {
        delete ent;
        return it->second;
    }
    g_ane_swi_cache.emplace(key, ent);
    return ent;
}

int rad_ane_llm_ffn_split(int n_embd, int n_ff, int B, int fmt, int act_kind) {
    if (!rad_ane_enabled()) return 0;
    const char* lenv = getenv("RAD_ANE_LLM");
    if (lenv && strcmp(lenv, "0") == 0) return 0;
    bool forced_nax = (lenv && (strcmp(lenv, "1") == 0 || strcmp(lenv, "force") == 0));
    bool has_nax = (rad_mtl_has_nax() != 0);
    bool compact_nax = (rad_mtl_is_compact_nax() != 0);
    if (has_nax && !compact_nax && !forced_nax) return 0;
    if (fmt < 0 || fmt > 4 || (act_kind != 0 && act_kind != 1)) return 0;
    int min_b = compact_nax ? 128 : ((n_ff >= 9000) ? 64 : 256);
    if (B < min_b || n_embd < 512 || n_embd > 8192 || n_ff < 512 || n_ff > 16384) return 0;
    if ((n_embd & 31) != 0 || (n_ff & 31) != 0) return 0;
    if (fmt == 2 && ((n_embd & 63) != 0 || (n_ff & 63) != 0)) return 0;
    if (g_ane_swi_bytes.load() >= ane_swi_budget_bytes()) return 0;

    int chunk = ane_llm_chunk_size(n_embd, n_ff);
    if (has_nax) {
        if (!compact_nax && B < 512) return 0;
        int pct = compact_nax ? 35 : 20;
        if (const char* sp = getenv("RAD_ANE_SPLIT_PCT")) {
            int v = atoi(sp);
            if (v > 0 && v <= 100) pct = v;
        }
        int nc = ((B * pct) / 100 + (chunk / 2)) / chunk;
        if (nc < 1) nc = 1;
        int b_ane = nc * chunk;
        if (b_ane > B) b_ane = B;
        return b_ane;
    }
    if (B <= chunk) return B;
    int pct = 80;
    if (const char* sp = getenv("RAD_ANE_SPLIT_PCT")) {
        int v = atoi(sp);
        if (v > 0 && v <= 100) pct = v;
    }
    if (pct >= 100) return B;
    int nc = ((B * pct) / 100 + (chunk / 2)) / chunk;
    if (nc < 1) nc = 1;
    int b_ane = nc * chunk;
    if (b_ane > B) b_ane = B;
    if (B - b_ane > 0 && B - b_ane < 32 && B <= chunk * 2) b_ane = B;
    return b_ane;
}

void rad_ane_llm_swiglu_prewarm(
    const uint8_t* const* w_gate,
    const uint8_t* const* w_up,
    const uint8_t* const* w_down,
    const int* fmts,
    const int* n_ffs,
    int n_layers,
    int n_embd,
    int act_kind
) {
    if (n_layers <= 0) return;
    if (rad_ane_llm_ffn_split(n_embd, n_ffs[0], 512, fmts[0], act_kind) <= 0) return;
    size_t total_est = 0;
    for (int i = 0; i < n_layers; ++i) {
        total_est += 3u * (size_t)n_embd * (size_t)n_ffs[i];
    }
    if (g_ane_swi_bytes.load() + total_est > ane_swi_budget_bytes()) return;

    int n_thr = (n_layers < 6) ? n_layers : 6;
    std::atomic<int> next_idx{0};
    std::vector<std::thread> workers;
    workers.reserve((size_t)n_thr);
    for (int t = 0; t < n_thr; ++t) {
        workers.emplace_back([&]() {
            while (true) {
                int i = next_idx.fetch_add(1);
                if (i >= n_layers) break;
                int chunk = ane_llm_chunk_size(n_embd, n_ffs[i]);
                get_or_compile_ane_swiglu(w_gate[i], w_up[i], w_down[i], fmts[i], n_embd, n_ffs[i], chunk, act_kind);
            }
        });
    }
    for (auto& w : workers) w.join();
    fprintf(stderr, "[rad-ane] prewarmed %d layers (n_embd=%d, n_ff=%d, budget=%.0fMB, used=%.0fMB)\n",
            n_layers, n_embd, n_ffs[0],
            (double)ane_swi_budget_bytes() / (1024.0 * 1024.0),
            (double)g_ane_swi_bytes.load() / (1024.0 * 1024.0));
}

int rad_ane_llm_swiglu_ffn(
    hipStream_t s,
    const uint8_t* w_gate,
    const uint8_t* w_up,
    const uint8_t* w_down,
    int fmt,
    const float* X,
    float* Y,
    int n_embd,
    int n_ff,
    int b_ane,
    int act_kind,
    int need_sync
) {
    if (b_ane <= 0) return 0;
    rad_mtl_clear_f16_out(Y);
    if (need_sync) rad_mtl_sync(s);
    int chunk = ane_llm_chunk_size(n_embd, n_ff);
    AneEntry* ent = get_or_compile_ane_swiglu(w_gate, w_up, w_down, fmt, n_embd, n_ff, chunk, act_kind);
    if (!ent) return 0;

    @autoreleasepool {
        std::vector<float> pad_x;
        std::vector<float> pad_y;
        for (int off = 0; off < b_ane; off += chunk) {
            int cur_b = b_ane - off;
            if (cur_b > chunk) cur_b = chunk;
            const float* src_x = X + (size_t)off * (size_t)n_embd;
            float* dst_y = Y + (size_t)off * (size_t)n_embd;
            if (cur_b == chunk) {
                vDSP_mtrans(src_x, 1, ent->tmp_in.data(), 1, (vDSP_Length)n_embd, (vDSP_Length)chunk);
            } else {
                pad_x.assign((size_t)chunk * (size_t)n_embd, 0.0f);
                memcpy(pad_x.data(), src_x, (size_t)cur_b * (size_t)n_embd * 4u);
                vDSP_mtrans(pad_x.data(), 1, ent->tmp_in.data(), 1, (vDSP_Length)n_embd, (vDSP_Length)chunk);
            }
            vImage_Buffer sv = {ent->tmp_in.data(), (vImagePixelCount)n_embd, (vImagePixelCount)chunk, (size_t)chunk * 4u};
            vImage_Buffer dv = {ent->x_arr.dataPointer, (vImagePixelCount)n_embd, (vImagePixelCount)chunk, ent->x_row_bytes};
            vImageConvert_PlanarFtoPlanar16F(&sv, &dv, 0);

            NSError* err = nil;
            id<MLFeatureProvider> out = [ent->model predictionFromFeatures:ent->provider error:&err];
            if (!out) return 0;
            MLMultiArray* y_arr = [out featureValueForName:@"y"].multiArrayValue;
            if (!y_arr) return 0;

            size_t y_row_bytes = (size_t)y_arr.strides[1].unsignedLongValue * 2u;
            vImage_Buffer ys = {y_arr.dataPointer, (vImagePixelCount)n_embd, (vImagePixelCount)chunk, y_row_bytes};
            vImage_Buffer yd = {ent->tmp_out.data(), (vImagePixelCount)n_embd, (vImagePixelCount)chunk, (size_t)chunk * 4u};
            vImageConvert_Planar16FtoPlanarF(&ys, &yd, 0);
            if (cur_b == chunk) {
                vDSP_mtrans(ent->tmp_out.data(), 1, dst_y, 1, (vDSP_Length)chunk, (vDSP_Length)n_embd);
            } else {
                pad_y.resize((size_t)chunk * (size_t)n_embd);
                vDSP_mtrans(ent->tmp_out.data(), 1, pad_y.data(), 1, (vDSP_Length)chunk, (vDSP_Length)n_embd);
                memcpy(dst_y, pad_y.data(), (size_t)cur_b * (size_t)n_embd * 4u);
            }
        }
    }
    return 1;
}

struct AneLinKey {
    uintptr_t w;
    int n;
    int k;
    int chunk;
    bool operator==(const AneLinKey& o) const {
        return w == o.w && n == o.n && k == o.k && chunk == o.chunk;
    }
};

struct AneLinKeyHash {
    size_t operator()(const AneLinKey& x) const {
        size_t h = (size_t)x.w;
        h ^= (size_t)x.n * 0x9e3779b97f4a7c15ULL;
        h ^= (size_t)x.k * 0xbf58476d1ce4e5b9ULL;
        h ^= (size_t)x.chunk * 0x94d049bb133111ebULL;
        return h;
    }
};

static std::unordered_map<AneLinKey, AneEntry*, AneLinKeyHash> g_ane_lin_cache;

static AneEntry* compile_ane_linear_q4_i8(const uint8_t* w_q4, int n, int k, int chunk) {
    @autoreleasepool {
        size_t est_bytes = (size_t)n * (size_t)k;
        if (g_ane_swi_bytes.load() + est_bytes > ane_swi_budget_bytes()) return nullptr;
        bool tp = (rad_mtl_is_tp_q4(w_q4) != 0);
        uint64_t h = 14695981039346656037ULL;
        int dims[4] = {n, k, chunk, tp ? 1 : 0};
        h = fnv1a_fast(h, dims, sizeof(dims));
        h = fnv1a_fast(h, w_q4, ane_weight_bytes(n, k, 0, tp));

        NSString* cdir = ane_cache_dir();
        NSString* cpath = [cdir stringByAppendingPathComponent:
            [NSString stringWithFormat:@"anelin1_%016llx_%d_%d_%d.mlmodelc", (unsigned long long)h, n, k, chunk]];
        NSURL* comp = [NSURL fileURLWithPath:cpath];
        NSFileManager* fm = [NSFileManager defaultManager];
        NSError* err = nil;

        if (![fm fileExistsAtPath:cpath]) {
            std::vector<uint8_t> nn;
            pb_msg(nn, 1, make_conv1x1_i8_layer("fc0", "x", "y", w_q4, n, k, 0, tp));
            pb_u64(nn, 5, 1);

            std::vector<uint8_t> desc;
            pb_msg(desc, 1, make_array_feat4("x", 1, k, 1, chunk));
            pb_msg(desc, 10, make_array_feat4("y", 1, n, 1, chunk));

            std::vector<uint8_t> model;
            pb_u64(model, 1, 7);
            pb_msg(model, 2, desc);
            pb_msg(model, 500, nn);

            NSString* tmpDir = NSTemporaryDirectory();
            NSString* fname = [NSString stringWithFormat:@"rad_anelin_%016llx_%u.mlmodel", (unsigned long long)h, (unsigned int)arc4random()];
            NSString* path = [tmpDir stringByAppendingPathComponent:fname];
            NSData* data = [NSData dataWithBytes:model.data() length:model.size()];
            if (![data writeToFile:path atomically:YES]) return nullptr;

            NSURL* tmpComp = [MLModel compileModelAtURL:[NSURL fileURLWithPath:path] error:&err];
            [fm removeItemAtPath:path error:nil];
            if (!tmpComp) return nullptr;
            if (![fm fileExistsAtPath:cpath]) {
                if (![fm moveItemAtURL:tmpComp toURL:comp error:&err]) {
                    if (![fm fileExistsAtPath:cpath]) comp = tmpComp;
                }
            } else {
                [fm removeItemAtURL:tmpComp error:nil];
            }
        }

        MLModelConfiguration* cfg = [[MLModelConfiguration alloc] init];
        cfg.computeUnits = MLComputeUnitsCPUAndNeuralEngine;
        MLModel* ml = [MLModel modelWithContentsOfURL:comp configuration:cfg error:&err];
        if (!ml) return nullptr;

        MLMultiArray* x_arr = [[MLMultiArray alloc] initWithShape:@[@1, @(k), @1, @(chunk)]
                                                         dataType:MLMultiArrayDataTypeFloat16
                                                            error:&err];
        if (!x_arr) return nullptr;
        MLDictionaryFeatureProvider* prov =
            [[MLDictionaryFeatureProvider alloc] initWithDictionary:@{@"x": x_arr} error:&err];
        if (!prov) return nullptr;

        g_ane_swi_bytes.fetch_add(est_bytes);
        AneEntry* ent = new AneEntry();
        ent->model = ml;
        ent->x_arr = x_arr;
        ent->provider = prov;
        ent->x_row_bytes = (size_t)x_arr.strides[1].unsignedLongValue * 2u;
        ent->tmp_in.resize((size_t)k * (size_t)chunk);
        ent->tmp_out.resize((size_t)n * (size_t)chunk);
        return ent;
    }
}

int rad_ane_linear_split(int n, int k, int b) {
    if (!rad_ane_enabled()) return 0;
    const char* lin_env = getenv("RAD_ANE_LINEAR");
    if (!lin_env || (strcmp(lin_env, "1") != 0 && strcmp(lin_env, "force") != 0)) return 0;
    if (rad_mtl_has_nax() && !rad_mtl_is_compact_nax() && strcmp(lin_env, "force") != 0) return 0;
    if (b < 256 || n < 1024 || k < 1024 || n > 16384 || k > 8192) return 0;
    if ((n & 31) != 0 || (k & 31) != 0) return 0;
    if ((size_t)n * (size_t)k < 4ULL * 1024ULL * 1024ULL) return 0;
    if (g_ane_swi_bytes.load() >= ane_swi_budget_bytes()) return 0;
    int chunk = 128;
    int pct = 70;
    if (const char* sp = getenv("RAD_ANE_LIN_PCT")) {
        int v = atoi(sp);
        if (v > 0 && v <= 100) pct = v;
    }
    if (pct >= 100) return b;
    int nc = ((b * pct) / 100 + (chunk / 2)) / chunk;
    if (nc < 1) nc = 1;
    int b_ane = nc * chunk;
    if (b_ane > b) b_ane = b;
    return b_ane;
}

int rad_ane_gemm_q4_i8(
    hipStream_t s,
    const uint8_t* w_q4,
    const float* X,
    float* Y,
    int n,
    int k,
    int b_ane,
    int need_sync
) {
    if (b_ane <= 0 || !X || !Y) return 0;
    if (need_sync) rad_mtl_sync(s);
    int chunk = 128;
    AneLinKey key{(uintptr_t)w_q4, n, k, chunk};
    AneEntry* ent = nullptr;
    {
        std::lock_guard<std::mutex> lk(g_ane_mtx);
        auto it = g_ane_lin_cache.find(key);
        if (it != g_ane_lin_cache.end()) ent = it->second;
    }
    if (!ent) {
        ent = compile_ane_linear_q4_i8(w_q4, n, k, chunk);
        if (!ent) return 0;
        std::lock_guard<std::mutex> lk(g_ane_mtx);
        auto it = g_ane_lin_cache.find(key);
        if (it != g_ane_lin_cache.end()) {
            delete ent;
            ent = it->second;
        } else {
            g_ane_lin_cache.emplace(key, ent);
        }
    }
    @autoreleasepool {
        std::vector<float> pad_x;
        std::vector<float> pad_y;
        for (int off = 0; off < b_ane; off += chunk) {
            int cur_b = b_ane - off;
            if (cur_b > chunk) cur_b = chunk;
            const float* src_x = X + (size_t)off * (size_t)k;
            float* dst_y = Y + (size_t)off * (size_t)n;
            if (cur_b == chunk) {
                vDSP_mtrans(src_x, 1, ent->tmp_in.data(), 1, (vDSP_Length)k, (vDSP_Length)chunk);
            } else {
                pad_x.assign((size_t)chunk * (size_t)k, 0.0f);
                memcpy(pad_x.data(), src_x, (size_t)cur_b * (size_t)k * 4u);
                vDSP_mtrans(pad_x.data(), 1, ent->tmp_in.data(), 1, (vDSP_Length)k, (vDSP_Length)chunk);
            }
            vImage_Buffer sv = {ent->tmp_in.data(), (vImagePixelCount)k, (vImagePixelCount)chunk, (size_t)chunk * 4u};
            vImage_Buffer dv = {ent->x_arr.dataPointer, (vImagePixelCount)k, (vImagePixelCount)chunk, ent->x_row_bytes};
            vImageConvert_PlanarFtoPlanar16F(&sv, &dv, 0);

            NSError* err = nil;
            id<MLFeatureProvider> out = [ent->model predictionFromFeatures:ent->provider error:&err];
            if (!out) return 0;
            MLMultiArray* y_arr = [out featureValueForName:@"y"].multiArrayValue;
            if (!y_arr) return 0;

            size_t y_row_bytes = (size_t)y_arr.strides[1].unsignedLongValue * 2u;
            vImage_Buffer ys = {y_arr.dataPointer, (vImagePixelCount)n, (vImagePixelCount)chunk, y_row_bytes};
            vImage_Buffer yd = {ent->tmp_out.data(), (vImagePixelCount)n, (vImagePixelCount)chunk, (size_t)chunk * 4u};
            vImageConvert_Planar16FtoPlanarF(&ys, &yd, 0);
            if (cur_b == chunk) {
                vDSP_mtrans(ent->tmp_out.data(), 1, dst_y, 1, (vDSP_Length)chunk, (vDSP_Length)n);
            } else {
                pad_y.resize((size_t)chunk * (size_t)n);
                vDSP_mtrans(ent->tmp_out.data(), 1, pad_y.data(), 1, (vDSP_Length)chunk, (vDSP_Length)n);
                memcpy(dst_y, pad_y.data(), (size_t)cur_b * (size_t)n * 4u);
            }
        }
    }
    return 1;
}
