#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <cublas_v2.h>
#include <stdint.h>
#include <math.h>

static cublasHandle_t g_fp8_cublas[8][2] = {};
static void* g_fp8_ws[8][2] = {};

static cublasHandle_t fp8_get_cublas(cudaStream_t stream) {
    int dev = 0;
    cudaGetDevice(&dev);
    if (dev < 0 || dev >= 8) dev = 0;
    int idx = (stream != nullptr) ? 1 : 0;
    if (g_fp8_cublas[dev][idx] == nullptr) {
        cublasCreate(&g_fp8_cublas[dev][idx]);
        if (cudaMalloc(&g_fp8_ws[dev][idx], 32u * 1024u * 1024u) == cudaSuccess) {
            cublasSetWorkspace(g_fp8_cublas[dev][idx], g_fp8_ws[dev][idx], 32u * 1024u * 1024u);
        }
    }
    cublasSetStream(g_fp8_cublas[dev][idx], stream);
    return g_fp8_cublas[dev][idx];
}

__device__ __forceinline__ float fp8_e8m0_to_f32(uint8_t e) {
    if (e == 255u) return 0.0f;
    if (e == 0u) return 5.877471754111438e-39f;
    return __uint_as_float((uint32_t)e << 23);
}

__device__ __forceinline__ float2 fp8_e4m3x2_to_f32(uint16_t raw2) {
#if __CUDA_ARCH__ >= 890
    __half2_raw h2r = __nv_cvt_fp8x2_to_halfraw2((__nv_fp8x2_storage_t)raw2, __NV_E4M3);
    half2 h2 = *reinterpret_cast<const half2*>(&h2r);
    return __half22float2(h2);
#else
    auto dec = [](uint8_t b) -> float {
        uint32_t s = ((uint32_t)(b & 0x80u)) << 24;
        uint32_t e = (b >> 3) & 0x0Fu;
        uint32_t m = b & 0x07u;
        if (e == 15u && m == 7u) return 0.0f;
        if (e == 0u) {
            float v = (float)m * 0.001953125f;
            return s ? -v : v;
        }
        return __uint_as_float(s | ((e + 120u) << 23) | (m << 20));
    };
    return make_float2(dec((uint8_t)(raw2 & 0xFFu)), dec((uint8_t)(raw2 >> 8)));
#endif
}

__device__ __forceinline__ float fp4_e2m1_to_f32(uint8_t v) {
    static constexpr float LUT[16] = {
        0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f,
        -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f
    };
    return LUT[v & 15u];
}

__device__ __forceinline__ float fp8_swiglu_f32(float g, float u, float lim) {
    float gc = fminf(g, lim);
    float uc = fminf(fmaxf(u, -lim), lim);
    return (gc / (1.0f + exp2f(-gc * 1.4426950408889634f))) * uc;
}

__global__ void fp8_ue8m0_gemv_f16_k(
    const half* __restrict__ x,
    const uint8_t* __restrict__ w,
    const uint8_t* __restrict__ sc,
    const half* __restrict__ gate_in,
    half* __restrict__ y,
    int M,
    int K,
    int N,
    int add_to_y,
    float swiglu_limit
) {
    int warp = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int row = blockIdx.x * 4 + warp;
    int m = blockIdx.y;
    if (row >= N || m >= M) return;
    int k_blocks = K >> 5;
    const uint8_t* sc_row = sc + (size_t)(row >> 5) * k_blocks;
    const uint4* w_row = reinterpret_cast<const uint4*>(w + (size_t)row * K);
    const uint4* x_row = reinterpret_cast<const uint4*>(x + (size_t)m * K);
    int n_u4 = K >> 4;
    float acc = 0.0f;
    for (int i = lane; i < n_u4; i += 32) {
        uint4 wv = w_row[i];
        uint4 xv0 = x_row[i * 2];
        uint4 xv1 = x_row[i * 2 + 1];
        float s = fp8_e8m0_to_f32(sc_row[i >> 1]);
        const uint16_t* wp = reinterpret_cast<const uint16_t*>(&wv);
        const half2* xp0 = reinterpret_cast<const half2*>(&xv0);
        const half2* xp1 = reinterpret_cast<const half2*>(&xv1);
        float psum = 0.0f;
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            float2 wf = fp8_e4m3x2_to_f32(wp[j]);
            float2 xf = __half22float2(xp0[j]);
            psum = fmaf(wf.x, xf.x, fmaf(wf.y, xf.y, psum));
        }
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            float2 wf = fp8_e4m3x2_to_f32(wp[4 + j]);
            float2 xf = __half22float2(xp1[j]);
            psum = fmaf(wf.x, xf.x, fmaf(wf.y, xf.y, psum));
        }
        acc = fmaf(psum, s, acc);
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        acc += __shfl_xor_sync(0xFFFFFFFFu, acc, off);
    }
    if (lane == 0) {
        size_t idx = (size_t)m * N + row;
        if (gate_in != nullptr) {
            acc = fp8_swiglu_f32(__half2float(gate_in[idx]), acc, swiglu_limit);
            y[idx] = __float2half(acc);
        } else if (add_to_y) {
            y[idx] = __float2half(__half2float(y[idx]) + acc);
        } else {
            y[idx] = __float2half(acc);
        }
    }
}

__global__ void fp8_ue8m0_dequant_f16_k(
    const uint8_t* __restrict__ w,
    const uint8_t* __restrict__ sc,
    half* __restrict__ out,
    int K,
    int N
) {
    int n_u4 = K >> 4;
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    size_t total = (size_t)N * n_u4;
    if (idx >= total) return;
    int row = (int)(idx / n_u4);
    int col_u4 = (int)(idx - (size_t)row * n_u4);
    int k_blocks = K >> 5;
    float s = fp8_e8m0_to_f32(sc[(size_t)(row >> 5) * k_blocks + (col_u4 >> 1)]);
    uint4 wv = reinterpret_cast<const uint4*>(w)[idx];
    const uint16_t* wp = reinterpret_cast<const uint16_t*>(&wv);
    uint4 o0, o1;
    half2* op0 = reinterpret_cast<half2*>(&o0);
    half2* op1 = reinterpret_cast<half2*>(&o1);
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        float2 wf = fp8_e4m3x2_to_f32(wp[j]);
        op0[j] = __floats2half2_rn(wf.x * s, wf.y * s);
    }
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        float2 wf = fp8_e4m3x2_to_f32(wp[4 + j]);
        op1[j] = __floats2half2_rn(wf.x * s, wf.y * s);
    }
    uint4* dst = reinterpret_cast<uint4*>(out);
    dst[idx * 2] = o0;
    dst[idx * 2 + 1] = o1;
}

__global__ void fp8_swiglu_inplace_f16_k(
    const half* __restrict__ gate,
    half* __restrict__ up_io,
    int n_elems,
    float lim
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n_elems) return;
    float g = __half2float(gate[i]);
    float u = __half2float(up_io[i]);
    up_io[i] = __float2half(fp8_swiglu_f32(g, u, lim));
}

__global__ void fp4_ue8m0_moe_f16_k(
    const half* __restrict__ x_in,
    const uint8_t* const* __restrict__ w_ptrs,
    const uint8_t* const* __restrict__ s_ptrs,
    const int* __restrict__ expert_ids,
    const half* __restrict__ gate_in,
    half* __restrict__ y_out,
    int top_k,
    int M,
    int K,
    int N,
    float swiglu_limit,
    int x_per_expert,
    int expert_start,
    int n_local_experts
) {
    int warp = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int row = blockIdx.x * 4 + warp;
    int pair = blockIdx.y;
    if (row >= N || pair >= M * top_k) return;
    int eid = expert_ids[pair];
    int loc = eid - expert_start;
    if (loc < 0 || loc >= n_local_experts) return;
    int tok = x_per_expert ? pair : (pair / top_k);
    int k_blocks = K >> 5;
    const uint4* w_row = reinterpret_cast<const uint4*>(w_ptrs[loc] + (size_t)row * (K >> 1));
    const uint8_t* s_row = s_ptrs[loc] + (size_t)row * k_blocks;
    const uint4* x_row = reinterpret_cast<const uint4*>(x_in + (size_t)tok * K);
    float acc = 0.0f;
    for (int kb = lane; kb < k_blocks; kb += 32) {
        uint4 wv = w_row[kb];
        float s = fp8_e8m0_to_f32(s_row[kb]);
        const uint8_t* wb = reinterpret_cast<const uint8_t*>(&wv);
        float psum = 0.0f;
        #pragma unroll
        for (int b = 0; b < 4; ++b) {
            uint4 xv = x_row[kb * 4 + b];
            const half2* xp = reinterpret_cast<const half2*>(&xv);
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                uint8_t pk = wb[b * 4 + j];
                float w0 = fp4_e2m1_to_f32(pk & 0x0Fu);
                float w1 = fp4_e2m1_to_f32(pk >> 4);
                float2 xf = __half22float2(xp[j]);
                psum = fmaf(w0, xf.x, fmaf(w1, xf.y, psum));
            }
        }
        acc = fmaf(psum, s, acc);
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        acc += __shfl_xor_sync(0xFFFFFFFFu, acc, off);
    }
    if (lane == 0) {
        size_t idx = (size_t)pair * N + row;
        if (gate_in != nullptr) {
            acc = fp8_swiglu_f32(__half2float(gate_in[idx]), acc, swiglu_limit);
        }
        y_out[idx] = __float2half(acc);
    }
}

__global__ void fp8_ue8m0_group_gemv_f16_k(
    const half* __restrict__ x,
    const uint8_t* const* __restrict__ w_ptrs,
    const uint8_t* const* __restrict__ s_ptrs,
    half* __restrict__ y,
    int M,
    int G,
    int K,
    int N
) {
    int warp = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int row = blockIdx.x * 4 + warp;
    int m = blockIdx.y;
    int g = blockIdx.z;
    if (row >= N || m >= M || g >= G) return;
    int k_blocks = K >> 5;
    const uint8_t* w = w_ptrs[g];
    const uint8_t* sc = s_ptrs[g];
    const uint8_t* sc_row = sc + (size_t)(row >> 5) * k_blocks;
    const uint4* w_row = reinterpret_cast<const uint4*>(w + (size_t)row * K);
    const uint4* x_row = reinterpret_cast<const uint4*>(x + ((size_t)m * G + g) * K);
    int n_u4 = K >> 4;
    float acc = 0.0f;
    for (int i = lane; i < n_u4; i += 32) {
        uint4 wv = w_row[i];
        uint4 xv0 = x_row[i * 2];
        uint4 xv1 = x_row[i * 2 + 1];
        float s = fp8_e8m0_to_f32(sc_row[i >> 1]);
        const uint16_t* wp = reinterpret_cast<const uint16_t*>(&wv);
        const half2* xp0 = reinterpret_cast<const half2*>(&xv0);
        const half2* xp1 = reinterpret_cast<const half2*>(&xv1);
        float psum = 0.0f;
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            float2 wf = fp8_e4m3x2_to_f32(wp[j]);
            float2 xf = __half22float2(xp0[j]);
            psum = fmaf(wf.x, xf.x, fmaf(wf.y, xf.y, psum));
        }
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            float2 wf = fp8_e4m3x2_to_f32(wp[4 + j]);
            float2 xf = __half22float2(xp1[j]);
            psum = fmaf(wf.x, xf.x, fmaf(wf.y, xf.y, psum));
        }
        acc = fmaf(psum, s, acc);
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        acc += __shfl_xor_sync(0xFFFFFFFFu, acc, off);
    }
    if (lane == 0) {
        y[((size_t)m * G + g) * N + row] = __float2half(acc);
    }
}

__global__ void fp8_ue8m0_group_dequant_f16_k(
    const uint8_t* const* __restrict__ w_ptrs,
    const uint8_t* const* __restrict__ s_ptrs,
    half* __restrict__ out,
    int G,
    int K,
    int N
) {
    int g = blockIdx.y;
    if (g >= G) return;
    int n_u4 = K >> 4;
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    size_t total = (size_t)N * n_u4;
    if (idx >= total) return;
    int row = (int)(idx / n_u4);
    int col_u4 = (int)(idx - (size_t)row * n_u4);
    int k_blocks = K >> 5;
    const uint8_t* w = w_ptrs[g];
    const uint8_t* sc = s_ptrs[g];
    float s = fp8_e8m0_to_f32(sc[(size_t)(row >> 5) * k_blocks + (col_u4 >> 1)]);
    uint4 wv = reinterpret_cast<const uint4*>(w)[idx];
    const uint16_t* wp = reinterpret_cast<const uint16_t*>(&wv);
    uint4 o0, o1;
    half2* op0 = reinterpret_cast<half2*>(&o0);
    half2* op1 = reinterpret_cast<half2*>(&o1);
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        float2 wf = fp8_e4m3x2_to_f32(wp[j]);
        op0[j] = __floats2half2_rn(wf.x * s, wf.y * s);
    }
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        float2 wf = fp8_e4m3x2_to_f32(wp[4 + j]);
        op1[j] = __floats2half2_rn(wf.x * s, wf.y * s);
    }
    uint4* dst = reinterpret_cast<uint4*>(out + (size_t)g * K * N);
    dst[idx * 2] = o0;
    dst[idx * 2 + 1] = o1;
}

__device__ __forceinline__ uint32_t fp8_e4m3x2_to_h2raw(uint16_t raw2) {
#if __CUDA_ARCH__ >= 890
    __half2_raw h2r = __nv_cvt_fp8x2_to_halfraw2((__nv_fp8x2_storage_t)raw2, __NV_E4M3);
    return *reinterpret_cast<const uint32_t*>(&h2r);
#else
    float2 f = fp8_e4m3x2_to_f32(raw2);
    half2 h = __floats2half2_rn(f.x, f.y);
    return *reinterpret_cast<const uint32_t*>(&h);
#endif
}

__device__ __forceinline__ void fp8_mma_m16n8k16_f32(
    float& c0, float& c1, float& c2, float& c3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1
) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
        "{%0, %1, %2, %3}, "
        "{%4, %5, %6, %7}, "
        "{%8, %9}, "
        "{%0, %1, %2, %3};\n"
        : "+f"(c0), "+f"(c1), "+f"(c2), "+f"(c3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1)
    );
}

__global__ __launch_bounds__(256)
void fp8_ue8m0_mma_m16_f16_k(
    const half* __restrict__ x,
    const uint8_t* __restrict__ w,
    const uint8_t* __restrict__ sc,
    const half* __restrict__ gate_in,
    float* __restrict__ z_slices,
    half* __restrict__ y,
    int M,
    int K,
    int N,
    int split_k,
    int add_to_y,
    float swiglu_limit
) {
    int t = threadIdx.x;
    int warp = t >> 5;
    int lane = t & 31;
    int group_id = lane >> 2;
    int tid_in_grp = lane & 3;
    int n_tile = blockIdx.x * 8 + warp;
    int m_base = blockIdx.y * 16;
    int sk = blockIdx.z;
    int n_row0 = n_tile * 16 + group_id;
    int n_row1 = n_row0 + 8;
    int k_blocks = K >> 5;
    int kb_start = (k_blocks * sk) / split_k;
    int kb_end = (k_blocks * (sk + 1)) / split_k;

    __shared__ alignas(16) half s_x[16][40];
    __shared__ alignas(16) uint8_t s_w[8][16][32];

    float c0[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float c1[4] = {0.0f, 0.0f, 0.0f, 0.0f};

    int ld_r = t >> 4;
    int ld_c = (t & 15) * 2;
    int ld_m = m_base + ld_r;
    int w_r = lane >> 1;
    int w_c = (lane & 1) * 16;
    int g_w_row = n_tile * 16 + w_r;
    int k_off0 = tid_in_grp * 2;
    int k_off1 = k_off0 + 8;
    const uint8_t* w_ld_base = (g_w_row < N) ? (w + (size_t)g_w_row * K) : nullptr;
    const uint8_t* sc_row = (n_row0 < N) ? (sc + (size_t)(n_tile >> 1) * k_blocks) : nullptr;

    for (int kb = kb_start; kb < kb_end; ++kb) {
        int k_base = kb * 32;
        if (ld_m < M) {
            *reinterpret_cast<uint32_t*>(&s_x[ld_r][ld_c]) =
                *reinterpret_cast<const uint32_t*>(x + (size_t)ld_m * K + k_base + ld_c);
        } else {
            *reinterpret_cast<uint32_t*>(&s_x[ld_r][ld_c]) = 0u;
        }
        if (w_ld_base != nullptr) {
            *reinterpret_cast<uint4*>(&s_w[warp][w_r][w_c]) =
                *reinterpret_cast<const uint4*>(w_ld_base + k_base + w_c);
        }
        __syncthreads();
        if (n_row0 < N) {
            float s = fp8_e8m0_to_f32(sc_row[kb]);
            float t0[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            float t1[4] = {0.0f, 0.0f, 0.0f, 0.0f};

            uint32_t a0 = *reinterpret_cast<const uint32_t*>(&s_x[group_id][k_off0]);
            uint32_t a1 = *reinterpret_cast<const uint32_t*>(&s_x[group_id + 8][k_off0]);
            uint32_t a2 = *reinterpret_cast<const uint32_t*>(&s_x[group_id][k_off1]);
            uint32_t a3 = *reinterpret_cast<const uint32_t*>(&s_x[group_id + 8][k_off1]);
            uint32_t b00 = fp8_e4m3x2_to_h2raw(*reinterpret_cast<const uint16_t*>(&s_w[warp][group_id][k_off0]));
            uint32_t b01 = fp8_e4m3x2_to_h2raw(*reinterpret_cast<const uint16_t*>(&s_w[warp][group_id][k_off1]));
            fp8_mma_m16n8k16_f32(t0[0], t0[1], t0[2], t0[3], a0, a1, a2, a3, b00, b01);
            if (n_row1 < N) {
                uint32_t b10 = fp8_e4m3x2_to_h2raw(*reinterpret_cast<const uint16_t*>(&s_w[warp][group_id + 8][k_off0]));
                uint32_t b11 = fp8_e4m3x2_to_h2raw(*reinterpret_cast<const uint16_t*>(&s_w[warp][group_id + 8][k_off1]));
                fp8_mma_m16n8k16_f32(t1[0], t1[1], t1[2], t1[3], a0, a1, a2, a3, b10, b11);
            }

            a0 = *reinterpret_cast<const uint32_t*>(&s_x[group_id][k_off0 + 16]);
            a1 = *reinterpret_cast<const uint32_t*>(&s_x[group_id + 8][k_off0 + 16]);
            a2 = *reinterpret_cast<const uint32_t*>(&s_x[group_id][k_off1 + 16]);
            a3 = *reinterpret_cast<const uint32_t*>(&s_x[group_id + 8][k_off1 + 16]);
            b00 = fp8_e4m3x2_to_h2raw(*reinterpret_cast<const uint16_t*>(&s_w[warp][group_id][16 + k_off0]));
            b01 = fp8_e4m3x2_to_h2raw(*reinterpret_cast<const uint16_t*>(&s_w[warp][group_id][16 + k_off1]));
            fp8_mma_m16n8k16_f32(t0[0], t0[1], t0[2], t0[3], a0, a1, a2, a3, b00, b01);
            if (n_row1 < N) {
                uint32_t b10 = fp8_e4m3x2_to_h2raw(*reinterpret_cast<const uint16_t*>(&s_w[warp][group_id + 8][16 + k_off0]));
                uint32_t b11 = fp8_e4m3x2_to_h2raw(*reinterpret_cast<const uint16_t*>(&s_w[warp][group_id + 8][16 + k_off1]));
                fp8_mma_m16n8k16_f32(t1[0], t1[1], t1[2], t1[3], a0, a1, a2, a3, b10, b11);
            }

            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                c0[j] = fmaf(t0[j], s, c0[j]);
                c1[j] = fmaf(t1[j], s, c1[j]);
            }
        }
        __syncthreads();
    }

    int col0 = n_tile * 16 + tid_in_grp * 2;
    int col1 = col0 + 8;
    int m0 = m_base + group_id;
    int m1 = m0 + 8;
    if (split_k > 1) {
        size_t sbase = (size_t)sk * M * N;
        if (m0 < M && col0 + 1 < N) {
            float* dst = z_slices + sbase + (size_t)m0 * N + col0;
            dst[0] = c0[0]; dst[1] = c0[1];
            if (col1 + 1 < N) { dst[8] = c1[0]; dst[9] = c1[1]; }
        }
        if (m1 < M && col0 + 1 < N) {
            float* dst = z_slices + sbase + (size_t)m1 * N + col0;
            dst[0] = c0[2]; dst[1] = c0[3];
            if (col1 + 1 < N) { dst[8] = c1[2]; dst[9] = c1[3]; }
        }
        return;
    }

    auto store2 = [&](int mr, int col, float v0, float v1) {
        if (mr >= M || col + 1 >= N) return;
        size_t idx = (size_t)mr * N + col;
        if (gate_in != nullptr) {
            v0 = fp8_swiglu_f32(__half2float(gate_in[idx]), v0, swiglu_limit);
            v1 = fp8_swiglu_f32(__half2float(gate_in[idx + 1]), v1, swiglu_limit);
        } else if (add_to_y) {
            v0 += __half2float(y[idx]);
            v1 += __half2float(y[idx + 1]);
        }
        *reinterpret_cast<half2*>(y + idx) = __floats2half2_rn(v0, v1);
    };
    store2(m0, col0, c0[0], c0[1]);
    store2(m0, col1, c1[0], c1[1]);
    store2(m1, col0, c0[2], c0[3]);
    store2(m1, col1, c1[2], c1[3]);
}

__global__ void fp8_splitk_reduce_f16_k(
    const float* __restrict__ z_slices,
    const half* __restrict__ gate_in,
    half* __restrict__ y,
    int total_elems,
    int split_k,
    int add_to_y,
    float swiglu_limit
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= total_elems) return;
    float acc = 0.0f;
    for (int sk = 0; sk < split_k; ++sk) {
        acc += z_slices[(size_t)sk * total_elems + i];
    }
    if (gate_in != nullptr) {
        acc = fp8_swiglu_f32(__half2float(gate_in[i]), acc, swiglu_limit);
    } else if (add_to_y) {
        acc += __half2float(y[i]);
    }
    y[i] = __float2half(acc);
}

__global__ __launch_bounds__(256)
void fp8_ue8m0_group_mma_m16_f16_k(
    const half* __restrict__ x,
    const uint8_t* const* __restrict__ w_ptrs,
    const uint8_t* const* __restrict__ s_ptrs,
    half* __restrict__ y,
    int M,
    int G,
    int K,
    int N
) {
    int t = threadIdx.x;
    int warp = t >> 5;
    int lane = t & 31;
    int group_id = lane >> 2;
    int tid_in_grp = lane & 3;
    int n_tile = blockIdx.x * 8 + warp;
    int g = blockIdx.z;
    int m_base = blockIdx.y * 16;
    int n_row0 = n_tile * 16 + group_id;
    int n_row1 = n_row0 + 8;
    int k_blocks = K >> 5;

    __shared__ alignas(16) half s_x[16][40];
    __shared__ alignas(16) uint8_t s_w[8][16][32];

    float c0[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float c1[4] = {0.0f, 0.0f, 0.0f, 0.0f};

    int ld_r = t >> 4;
    int ld_c = (t & 15) * 2;
    int ld_m = m_base + ld_r;
    int w_r = lane >> 1;
    int w_c = (lane & 1) * 16;
    int g_w_row = n_tile * 16 + w_r;
    int k_off0 = tid_in_grp * 2;
    int k_off1 = k_off0 + 8;
    const uint8_t* w = w_ptrs[g];
    const uint8_t* sc = s_ptrs[g];
    const uint8_t* w_ld_base = (g_w_row < N) ? (w + (size_t)g_w_row * K) : nullptr;
    const uint8_t* sc_row = (n_row0 < N) ? (sc + (size_t)(n_tile >> 1) * k_blocks) : nullptr;

    for (int kb = 0; kb < k_blocks; ++kb) {
        int k_base = kb * 32;
        if (ld_m < M) {
            *reinterpret_cast<uint32_t*>(&s_x[ld_r][ld_c]) =
                *reinterpret_cast<const uint32_t*>(x + ((size_t)ld_m * G + g) * K + k_base + ld_c);
        } else {
            *reinterpret_cast<uint32_t*>(&s_x[ld_r][ld_c]) = 0u;
        }
        if (w_ld_base != nullptr) {
            *reinterpret_cast<uint4*>(&s_w[warp][w_r][w_c]) =
                *reinterpret_cast<const uint4*>(w_ld_base + k_base + w_c);
        }
        __syncthreads();
        if (n_row0 < N) {
            float s = fp8_e8m0_to_f32(sc_row[kb]);
            float t0[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            float t1[4] = {0.0f, 0.0f, 0.0f, 0.0f};

            uint32_t a0 = *reinterpret_cast<const uint32_t*>(&s_x[group_id][k_off0]);
            uint32_t a1 = *reinterpret_cast<const uint32_t*>(&s_x[group_id + 8][k_off0]);
            uint32_t a2 = *reinterpret_cast<const uint32_t*>(&s_x[group_id][k_off1]);
            uint32_t a3 = *reinterpret_cast<const uint32_t*>(&s_x[group_id + 8][k_off1]);
            uint32_t b00 = fp8_e4m3x2_to_h2raw(*reinterpret_cast<const uint16_t*>(&s_w[warp][group_id][k_off0]));
            uint32_t b01 = fp8_e4m3x2_to_h2raw(*reinterpret_cast<const uint16_t*>(&s_w[warp][group_id][k_off1]));
            fp8_mma_m16n8k16_f32(t0[0], t0[1], t0[2], t0[3], a0, a1, a2, a3, b00, b01);
            if (n_row1 < N) {
                uint32_t b10 = fp8_e4m3x2_to_h2raw(*reinterpret_cast<const uint16_t*>(&s_w[warp][group_id + 8][k_off0]));
                uint32_t b11 = fp8_e4m3x2_to_h2raw(*reinterpret_cast<const uint16_t*>(&s_w[warp][group_id + 8][k_off1]));
                fp8_mma_m16n8k16_f32(t1[0], t1[1], t1[2], t1[3], a0, a1, a2, a3, b10, b11);
            }

            a0 = *reinterpret_cast<const uint32_t*>(&s_x[group_id][k_off0 + 16]);
            a1 = *reinterpret_cast<const uint32_t*>(&s_x[group_id + 8][k_off0 + 16]);
            a2 = *reinterpret_cast<const uint32_t*>(&s_x[group_id][k_off1 + 16]);
            a3 = *reinterpret_cast<const uint32_t*>(&s_x[group_id + 8][k_off1 + 16]);
            b00 = fp8_e4m3x2_to_h2raw(*reinterpret_cast<const uint16_t*>(&s_w[warp][group_id][16 + k_off0]));
            b01 = fp8_e4m3x2_to_h2raw(*reinterpret_cast<const uint16_t*>(&s_w[warp][group_id][16 + k_off1]));
            fp8_mma_m16n8k16_f32(t0[0], t0[1], t0[2], t0[3], a0, a1, a2, a3, b00, b01);
            if (n_row1 < N) {
                uint32_t b10 = fp8_e4m3x2_to_h2raw(*reinterpret_cast<const uint16_t*>(&s_w[warp][group_id + 8][16 + k_off0]));
                uint32_t b11 = fp8_e4m3x2_to_h2raw(*reinterpret_cast<const uint16_t*>(&s_w[warp][group_id + 8][16 + k_off1]));
                fp8_mma_m16n8k16_f32(t1[0], t1[1], t1[2], t1[3], a0, a1, a2, a3, b10, b11);
            }

            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                c0[j] = fmaf(t0[j], s, c0[j]);
                c1[j] = fmaf(t1[j], s, c1[j]);
            }
        }
        __syncthreads();
    }

    int col0 = n_tile * 16 + tid_in_grp * 2;
    int col1 = col0 + 8;
    int m0 = m_base + group_id;
    int m1 = m0 + 8;
    if (m0 < M && col0 + 1 < N) *reinterpret_cast<half2*>(y + ((size_t)m0 * G + g) * N + col0) = __floats2half2_rn(c0[0], c0[1]);
    if (m0 < M && col1 + 1 < N) *reinterpret_cast<half2*>(y + ((size_t)m0 * G + g) * N + col1) = __floats2half2_rn(c1[0], c1[1]);
    if (m1 < M && col0 + 1 < N) *reinterpret_cast<half2*>(y + ((size_t)m1 * G + g) * N + col0) = __floats2half2_rn(c0[2], c0[3]);
    if (m1 < M && col1 + 1 < N) *reinterpret_cast<half2*>(y + ((size_t)m1 * G + g) * N + col1) = __floats2half2_rn(c1[2], c1[3]);
}

extern "C" {

void rad_cuda_wht128_pre_mul_f16(
    const void* x, const void* suh, void* y, int m, int k, float scale, cudaStream_t stream
);

void rad_cuda_fp8_ue8m0_gemm_f16(
    const half* x_in,
    const uint8_t* w_e4m3,
    const uint8_t* w_e8m0,
    half* w_scratch,
    half* y_out,
    int M,
    int K,
    int N,
    int add_to_y,
    cudaStream_t stream
) {
    if (M == 1) {
        dim3 grid((N + 3) / 4, 1);
        fp8_ue8m0_gemv_f16_k<<<grid, 128, 0, stream>>>(
            x_in, w_e4m3, w_e8m0, nullptr, y_out, 1, K, N, add_to_y, 0.0f
        );
        return;
    }
    if (M <= 16 || w_scratch == nullptr) {
        int n_blocks = (N + 127) / 128;
        int m_blocks = (M + 15) / 16;
        int split_k = 1;
        if (w_scratch != nullptr && M <= 16) {
            int target_ctas = 128;
            int cand = (target_ctas + n_blocks * m_blocks - 1) / (n_blocks * m_blocks);
            int max_sk = K / 64;
            if (cand > max_sk) cand = max_sk;
            if (cand > 8) cand = 8;
            if (cand >= 2 && (size_t)cand * M * N <= 4194304u) split_k = cand;
        }
        dim3 grid(n_blocks, m_blocks, split_k);
        fp8_ue8m0_mma_m16_f16_k<<<grid, 256, 0, stream>>>(
            x_in, w_e4m3, w_e8m0, nullptr, reinterpret_cast<float*>(w_scratch), y_out,
            M, K, N, split_k, add_to_y, 0.0f
        );
        if (split_k > 1) {
            int tot = M * N;
            fp8_splitk_reduce_f16_k<<<(tot + 255) / 256, 256, 0, stream>>>(
                reinterpret_cast<const float*>(w_scratch), nullptr, y_out, tot, split_k, add_to_y, 0.0f
            );
        }
        return;
    }
    size_t total_u4 = (size_t)N * (size_t)(K >> 4);
    fp8_ue8m0_dequant_f16_k<<<(unsigned)((total_u4 + 255u) / 256u), 256, 0, stream>>>(
        w_e4m3, w_e8m0, w_scratch, K, N
    );
    cublasHandle_t h = fp8_get_cublas(stream);
    float alpha = 1.0f;
    float beta = add_to_y ? 1.0f : 0.0f;
    cublasGemmEx(
        h, CUBLAS_OP_T, CUBLAS_OP_N, N, M, K,
        &alpha, w_scratch, CUDA_R_16F, K,
        x_in, CUDA_R_16F, K,
        &beta, y_out, CUDA_R_16F, N,
        CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP
    );
}

void rad_cuda_fp8_ue8m0_swiglu_f16(
    const half* x_in,
    const uint8_t* w_e4m3,
    const uint8_t* w_e8m0,
    half* w_scratch,
    const half* gate_in,
    const half* next_suh,
    half* y_out,
    int M,
    int K,
    int N,
    float wht_scale,
    float swiglu_limit,
    cudaStream_t stream
) {
    if (M == 1) {
        dim3 grid((N + 3) / 4, 1);
        fp8_ue8m0_gemv_f16_k<<<grid, 128, 0, stream>>>(
            x_in, w_e4m3, w_e8m0, gate_in, y_out, 1, K, N, 0, swiglu_limit
        );
    } else if (M <= 16 || w_scratch == nullptr) {
        int n_blocks = (N + 127) / 128;
        int m_blocks = (M + 15) / 16;
        int split_k = 1;
        if (w_scratch != nullptr && M <= 16) {
            int cand = (128 + n_blocks * m_blocks - 1) / (n_blocks * m_blocks);
            int max_sk = K / 64;
            if (cand > max_sk) cand = max_sk;
            if (cand > 8) cand = 8;
            if (cand >= 2 && (size_t)cand * M * N <= 4194304u) split_k = cand;
        }
        dim3 grid(n_blocks, m_blocks, split_k);
        fp8_ue8m0_mma_m16_f16_k<<<grid, 256, 0, stream>>>(
            x_in, w_e4m3, w_e8m0, gate_in, reinterpret_cast<float*>(w_scratch), y_out,
            M, K, N, split_k, 0, swiglu_limit
        );
        if (split_k > 1) {
            int tot = M * N;
            fp8_splitk_reduce_f16_k<<<(tot + 255) / 256, 256, 0, stream>>>(
                reinterpret_cast<const float*>(w_scratch), gate_in, y_out, tot, split_k, 0, swiglu_limit
            );
        }
    } else {
        rad_cuda_fp8_ue8m0_gemm_f16(x_in, w_e4m3, w_e8m0, w_scratch, y_out, M, K, N, 0, stream);
        int tot = M * N;
        fp8_swiglu_inplace_f16_k<<<(tot + 255) / 256, 256, 0, stream>>>(gate_in, y_out, tot, swiglu_limit);
    }
    if (next_suh != nullptr) {
        rad_cuda_wht128_pre_mul_f16(y_out, next_suh, y_out, M, N, wht_scale, stream);
    }
}

void rad_cuda_fp8_ue8m0_batched_group_f16(
    const half* x_in,
    const uint8_t* const* w_ptrs_dev,
    const uint8_t* const* s_ptrs_dev,
    half* w_scratch,
    half* y_out,
    int M,
    int G,
    int K,
    int N,
    cudaStream_t stream
) {
    if (M == 1) {
        dim3 grid((N + 3) / 4, 1, G);
        fp8_ue8m0_group_gemv_f16_k<<<grid, 128, 0, stream>>>(
            x_in, w_ptrs_dev, s_ptrs_dev, y_out, 1, G, K, N
        );
        return;
    }
    if (M <= 16 || w_scratch == nullptr) {
        dim3 grid((N + 127) / 128, (M + 15) / 16, G);
        fp8_ue8m0_group_mma_m16_f16_k<<<grid, 256, 0, stream>>>(
            x_in, w_ptrs_dev, s_ptrs_dev, y_out, M, G, K, N
        );
        return;
    }
    size_t total_u4 = (size_t)N * (size_t)(K >> 4);
    dim3 dgrid((unsigned)((total_u4 + 255u) / 256u), (unsigned)G);
    fp8_ue8m0_group_dequant_f16_k<<<dgrid, 256, 0, stream>>>(
        w_ptrs_dev, s_ptrs_dev, w_scratch, G, K, N
    );
    cublasHandle_t h = fp8_get_cublas(stream);
    float alpha = 1.0f;
    float beta = 0.0f;
    cublasGemmStridedBatchedEx(
        h, CUBLAS_OP_T, CUBLAS_OP_N, N, M, K,
        &alpha, w_scratch, CUDA_R_16F, K, (long long)K * N,
        x_in, CUDA_R_16F, G * K, K,
        &beta, y_out, CUDA_R_16F, G * N, N,
        G, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP
    );
}

void rad_cuda_fp4_ue8m0_moe_f16(
    const half* x_in,
    const uint8_t* const* w_ptrs,
    const uint8_t* const* s_ptrs,
    const int* expert_ids,
    const half* gate_in,
    half* y_out,
    int top_k,
    int M,
    int K,
    int N,
    float swiglu_limit,
    int x_per_expert,
    int expert_start,
    int n_local_experts,
    cudaStream_t stream
) {
    dim3 grid((N + 3) / 4, M * top_k);
    fp4_ue8m0_moe_f16_k<<<grid, 128, 0, stream>>>(
        x_in, w_ptrs, s_ptrs, expert_ids, gate_in, y_out,
        top_k, M, K, N, swiglu_limit, x_per_expert, expert_start, n_local_experts
    );
}

}
