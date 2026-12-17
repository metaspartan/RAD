#pragma once
#include <stddef.h>
#include <stdint.h>
#include "rad_metal_rt.h"

#ifdef __cplusplus
extern "C" {
#endif

int rad_ane_enabled(void);
uint64_t rad_ane_calls_total(void);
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
int rad_ane_llm_ffn_split(
    int n_embd,
    int n_ff,
    int B,
    int fmt,
    int act_kind
);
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
);
void rad_ane_llm_swiglu_prewarm(
    const uint8_t* const* w_gate,
    const uint8_t* const* w_up,
    const uint8_t* const* w_down,
    const int* fmts,
    const int* n_ffs,
    int n_layers,
    int n_embd,
    int act_kind
);
int rad_ane_linear_split(int n, int k, int b);
int rad_ane_gemm_q4_i8(
    hipStream_t s,
    const uint8_t* w_q4,
    const float* X,
    float* Y,
    int n,
    int k,
    int b_ane,
    int need_sync
);

#ifdef __cplusplus
}
#endif
