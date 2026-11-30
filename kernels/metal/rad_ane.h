#pragma once
#include <stddef.h>
#include <stdint.h>
#include "rad_metal_rt.h"

#ifdef __cplusplus
extern "C" {
#endif

int rad_ane_enabled(void);
int rad_ane_gemm_f16_bias(
    hipStream_t s,
    const uint16_t* W,
    const float* bias,
    const float* X,
    float* Y,
    int N,
    int K,
    int B
);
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
);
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
);

#ifdef __cplusplus
}
#endif
