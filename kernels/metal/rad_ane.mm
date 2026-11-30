#import "rad_ane.h"
#import <Foundation/Foundation.h>
#import <CoreML/CoreML.h>
#import <Accelerate/Accelerate.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <mutex>
#include <unordered_map>
#include <vector>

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
    const char* env = getenv("RAD_ANE");
    bool forced = (env && strcmp(env, "force") == 0);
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
    bool forced = (env && strcmp(env, "1") == 0);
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
    const char* env = getenv("RAD_ANE");
    bool forced = (env && strcmp(env, "force") == 0);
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
