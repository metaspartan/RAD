#import "rad_metal_rt.h"
#include <stdint.h>
#include <string.h>

extern "C" {

int rad_jangt_gemm_f32(
    hipStream_t s,
    const uint32_t* jt_packed,
    const float* jt_scale,
    const float* jt_su,
    const float* jt_cs,
    const int32_t* jt_ocol,
    const uint16_t* jt_wout,
    const float* x,
    float* y,
    int n,
    int k,
    int b,
    int bits_x2,
    int n_out
) {
    if (n <= 0 || k <= 0 || b <= 0 || bits_x2 < 2 || bits_x2 > 6) return -1;
    static const uint32_t kMult[5] = {590428815u, 2124823417u, 636231159u, 636231159u, 668265263u};
    static const uint32_t kMu0[5] = {975997952u, 3104522240u, 3137594880u, 3137594880u, 3089367040u};
    static const uint32_t kMu1[5] = {973625856u, 972209152u, 3158043328u, 3158043328u, 983143936u};
    static const uint32_t kIsd0[5] = {1066498029u, 1066498020u, 1066498050u, 1066498050u, 1066498020u};
    static const uint32_t kIsd1[5] = {1066470590u, 1066437080u, 1066506414u, 1066506414u, 1066489146u};
    int ridx = bits_x2 - 2;
    float mu0, mu1, isd0, isd1;
    memcpy(&mu0, &kMu0[ridx], 4);
    memcpy(&mu1, &kMu1[ridx], 4);
    memcpy(&isd0, &kIsd0[ridx], 4);
    memcpy(&isd1, &kIsd1[ridx], 4);
    uint32_t t_last = (uint32_t)(k / 2) - 1u;
    uint32_t b2 = (uint32_t)bits_x2;
    uint32_t off = t_last * b2 - ((b2 & 1u) ? (t_last & 1u) : 0u);
    int words = (int)(((off + 12u + 31u) / 32u) + 1u);
    int flags = (jt_su ? 1 : 0) | (jt_cs ? 2 : 0) | ((jt_ocol && jt_wout && n_out > 0) ? 4 : 0);
    struct {
        int n; int k; int b; int bits_x2; int words; int n_out;
        uint32_t mult; float mu0; float mu1; float isd0; float isd1; int flags;
    } p = { n, k, b, bits_x2, words, n_out, kMult[ridx], mu0, mu1, isd0, isd1, flags };
    const void* bufs[8] = {
        jt_packed,
        jt_scale,
        jt_su ? (const void*)jt_su : (const void*)x,
        jt_cs ? (const void*)jt_cs : (const void*)x,
        jt_ocol ? (const void*)jt_ocol : (const void*)x,
        jt_wout ? (const void*)jt_wout : (const void*)x,
        x,
        y
    };
    rad_mtl_dispatch(s, "mtl_jangt_gemm_f32", (uint32_t)n, (uint32_t)b, 1, 128, 1, 1, bufs, 8, &p, sizeof(p));
    return 0;
}

int rad_jangh_gemm_f32(
    hipStream_t s,
    const uint32_t* tq2_packed,
    const uint16_t* tq2_scales,
    const float* x,
    float* y,
    int n,
    int k,
    int b,
    int bits
) {
    if (n <= 0 || k <= 0 || b <= 0 || bits < 2 || bits > 4) return -1;
    int words = (k * bits) / 32;
    struct { int n; int k; int b; int bits; int words; } p = { n, k, b, bits, words };
    const void* bufs[4] = { tq2_packed, tq2_scales, x, y };
    rad_mtl_dispatch(s, "mtl_jangh_gemm_f32", (uint32_t)n, (uint32_t)b, 1, 32, 1, 1, bufs, 4, &p, sizeof(p));
    return 0;
}

int rad_affine_g64_gemm_f32(
    hipStream_t s,
    const uint32_t* weight,
    const uint16_t* scales_bf16,
    const uint16_t* biases_bf16,
    const float* x,
    float* y,
    int n,
    int k,
    int b,
    int bits
) {
    if (n <= 0 || k <= 0 || b <= 0 || (bits != 6 && bits != 8)) return -1;
    int row_words = (k * bits) / 32;
    struct { int n; int k; int b; int bits; int row_words; } p = { n, k, b, bits, row_words };
    const void* bufs[5] = { weight, scales_bf16, biases_bf16, x, y };
    rad_mtl_dispatch(s, "mtl_affine_g64_gemm_f32", (uint32_t)n, (uint32_t)b, 1, 64, 1, 1, bufs, 5, &p, sizeof(p));
    return 0;
}

}
