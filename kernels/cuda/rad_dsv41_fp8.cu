#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <cublas_v2.h>
#include <stdint.h>
#include <math.h>

extern "C" void rad_cuda_dense_gemm_f16(
    const half* x_in,
    const half* w_nk,
    half* y_out,
    int M,
    int K,
    int N,
    int add_to_y,
    cudaStream_t stream
);

static cublasHandle_t g_fp8_cublas[8][4] = {};
static cudaStream_t g_fp8_streams[8][4] = {};
static void* g_fp8_ws[8][4] = {};

static cublasHandle_t fp8_get_cublas(cudaStream_t stream) {
    int dev = 0;
    cudaGetDevice(&dev);
    if (dev < 0 || dev >= 8) dev = 0;
    int idx = -1;
    for (int i = 0; i < 4; ++i) {
        if (g_fp8_cublas[dev][i] != nullptr && g_fp8_streams[dev][i] == stream) {
            idx = i;
            break;
        }
    }
    if (idx < 0) {
        for (int i = 0; i < 4; ++i) {
            if (g_fp8_cublas[dev][i] == nullptr) {
                idx = i;
                break;
            }
        }
    }
    if (idx < 0) {
        idx = (stream != nullptr) ? 1 : 0;
    }
    if (g_fp8_cublas[dev][idx] == nullptr) {
        cublasCreate(&g_fp8_cublas[dev][idx]);
        if (cudaMalloc(&g_fp8_ws[dev][idx], 32u * 1024u * 1024u) == cudaSuccess) {
            cublasSetWorkspace(g_fp8_cublas[dev][idx], g_fp8_ws[dev][idx], 32u * 1024u * 1024u);
        }
    }
    g_fp8_streams[dev][idx] = stream;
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

__device__ __forceinline__ float fp4_lut_reg_init(int lane) {
    static constexpr float LUT[16] = {
        0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f,
        -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f
    };
    return LUT[lane & 15];
}

__device__ __forceinline__ float fp4_dec_shfl(float lut_reg, uint8_t nib) {
    return __shfl_sync(0xFFFFFFFFu, lut_reg, (int)(nib & 15u));
}

__device__ __forceinline__ uint4 fp4_ld_nc_u4(const uint4* p) {
#if __CUDA_ARCH__ >= 800
    uint4 v;
    asm volatile("ld.global.nc.L1::no_allocate.L2::256B.v4.u32 {%0,%1,%2,%3}, [%4];"
        : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p));
    return v;
#else
    return __ldg(p);
#endif
}

__device__ __forceinline__ void fp8_cp_async_16(void* smem_ptr, const void* glob_ptr) {
#if __CUDA_ARCH__ >= 800
    uint32_t smem_addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    asm volatile("cp.async.cg.shared.global.L2::256B [%0], [%1], 16;\n" :: "r"(smem_addr), "l"(glob_ptr));
#else
    *reinterpret_cast<uint4*>(smem_ptr) = *reinterpret_cast<const uint4*>(glob_ptr);
#endif
}

__device__ __forceinline__ void fp8_cp_async_commit() {
#if __CUDA_ARCH__ >= 800
    asm volatile("cp.async.commit_group;\n" ::: "memory");
#endif
}

__device__ __forceinline__ void fp8_cp_async_wait0() {
#if __CUDA_ARCH__ >= 800
    asm volatile("cp.async.wait_group 0;\n" ::: "memory");
#endif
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
    int tiled = ((K & 127) == 0 && (N & 31) == 0);
    int k_stages = K >> 7;
    int n_blk = row >> 5;
    int r_in = row & 31;
    const uint8_t* sc_row = sc + (size_t)(row >> 5) * k_blocks;
    const uint4* w_all = reinterpret_cast<const uint4*>(w);
    const uint4* w_row = reinterpret_cast<const uint4*>(w + (size_t)row * K);
    const uint4* x_row = reinterpret_cast<const uint4*>(x + (size_t)m * K);
    int n_u4 = K >> 4;
    float acc = 0.0f;
    for (int i = lane; i < n_u4; i += 32) {
        uint4 wv = tiled ? w_all[((size_t)n_blk * k_stages + (i >> 3)) * 256 + r_in * 8 + (i & 7)] : w_row[i];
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
    size_t src_idx = ((K & 127) == 0 && (N & 31) == 0)
        ? (((size_t)(row >> 5) * (K >> 7) + (col_u4 >> 3)) * 256 + (row & 31) * 8 + (col_u4 & 7))
        : idx;
    uint4 wv = reinterpret_cast<const uint4*>(w)[src_idx];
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
    int tiled = ((K & 127) == 0 && (N & 31) == 0);
    int k_stages = K >> 7;
    int n_blk = row >> 5;
    int r_in = row & 31;
    const uint8_t* w = w_ptrs[g];
    const uint8_t* sc = s_ptrs[g];
    const uint8_t* sc_row = sc + (size_t)(row >> 5) * k_blocks;
    const uint4* w_all = reinterpret_cast<const uint4*>(w);
    const uint4* w_row = reinterpret_cast<const uint4*>(w + (size_t)row * K);
    const uint4* x_row = reinterpret_cast<const uint4*>(x + ((size_t)m * G + g) * K);
    int n_u4 = K >> 4;
    float acc = 0.0f;
    for (int i = lane; i < n_u4; i += 32) {
        uint4 wv = tiled ? w_all[((size_t)n_blk * k_stages + (i >> 3)) * 256 + r_in * 8 + (i & 7)] : w_row[i];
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
    size_t src_idx = ((K & 127) == 0 && (N & 31) == 0)
        ? (((size_t)(row >> 5) * (K >> 7) + (col_u4 >> 3)) * 256 + (row & 31) * 8 + (col_u4 & 7))
        : idx;
    uint4 wv = reinterpret_cast<const uint4*>(w)[src_idx];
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

__global__ void fp8_tile_n32k128_k(
    const uint8_t* __restrict__ src,
    uint8_t* __restrict__ dst,
    int K,
    int N
) {
    int n_blk = blockIdx.x;
    int ks = blockIdx.y;
    int k_stages = K >> 7;
    int t = threadIdx.x;
    int r0 = t >> 3;
    int c = (t & 7) * 16;
    size_t tile_base = ((size_t)n_blk * k_stages + ks) * 4096;
    int g_r0 = n_blk * 32 + r0;
    int g_r1 = g_r0 + 16;
    int k_base = ks * 128;
    *reinterpret_cast<uint4*>(dst + tile_base + (size_t)r0 * 128 + c) =
        *reinterpret_cast<const uint4*>(src + (size_t)g_r0 * K + k_base + c);
    *reinterpret_cast<uint4*>(dst + tile_base + (size_t)(r0 + 16) * 128 + c) =
        *reinterpret_cast<const uint4*>(src + (size_t)g_r1 * K + k_base + c);
}

template <int M_TILES, int TILED>
__global__ __launch_bounds__(128, 4)
void fp8_ue8m0_mma_k128_f16_k(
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
    constexpr int M_BLK = M_TILES * 16;
    int t = threadIdx.x;
    int warp = t >> 5;
    int lane = t & 31;
    int group_id = lane >> 2;
    int tid_in_grp = lane & 3;
    int n_base = blockIdx.x * 32;
    int n_row_base = n_base + warp * 8;
    int n_row = n_row_base + group_id;
    int m_base = blockIdx.y * M_BLK;
    int sk = blockIdx.z;
    int k_stages = K >> 7;
    int k_blocks = K >> 5;
    int ks_start = (k_stages * sk) / split_k;
    int ks_end = (k_stages * (sk + 1)) / split_k;

    __shared__ alignas(16) half s_x[2][M_BLK][136];
    __shared__ alignas(16) uint8_t s_w[2][32][144];

    float c[M_TILES][4];
    #pragma unroll
    for (int mt = 0; mt < M_TILES; ++mt) {
        c[mt][0] = 0.0f; c[mt][1] = 0.0f; c[mt][2] = 0.0f; c[mt][3] = 0.0f;
    }

    int xr_base = t >> 4;
    int xc = (t & 15) * 8;
    int wr0 = t >> 3;
    int wc = (t & 7) * 16;
    int g_r0 = n_base + wr0;
    int g_r1 = g_r0 + 16;
    const uint8_t* w_p0 = (g_r0 < N) ? (w + (size_t)g_r0 * K + wc) : nullptr;
    const uint8_t* w_p1 = (g_r1 < N) ? (w + (size_t)g_r1 * K + wc) : nullptr;
    const uint8_t* w_tbase = w + (size_t)blockIdx.x * k_stages * 4096 + t * 16;
    const uint8_t* sc_row = (n_row_base < N) ? (sc + (size_t)(n_row_base >> 5) * k_blocks) : nullptr;
    int k_off0 = tid_in_grp * 2;
    int k_off1 = k_off0 + 8;

    auto load_stage = [&](int ks, int buf) {
        int k_base = ks * 128;
        #pragma unroll
        for (int mt = 0; mt < M_TILES; ++mt) {
            int xr0 = mt * 16 + xr_base;
            int xr1 = xr0 + 8;
            int xm0 = m_base + xr0;
            int xm1 = m_base + xr1;
            if (xm0 < M) {
                fp8_cp_async_16(&s_x[buf][xr0][xc], x + (size_t)xm0 * K + k_base + xc);
            } else {
                *reinterpret_cast<uint4*>(&s_x[buf][xr0][xc]) = make_uint4(0u, 0u, 0u, 0u);
            }
            if (xm1 < M) {
                fp8_cp_async_16(&s_x[buf][xr1][xc], x + (size_t)xm1 * K + k_base + xc);
            } else {
                *reinterpret_cast<uint4*>(&s_x[buf][xr1][xc]) = make_uint4(0u, 0u, 0u, 0u);
            }
        }
        if (TILED) {
            const uint8_t* tp = w_tbase + (size_t)ks * 4096;
            fp8_cp_async_16(&s_w[buf][wr0][wc], tp);
            fp8_cp_async_16(&s_w[buf][wr0 + 16][wc], tp + 2048);
        } else {
            if (w_p0 != nullptr) fp8_cp_async_16(&s_w[buf][wr0][wc], w_p0 + k_base);
            if (w_p1 != nullptr) fp8_cp_async_16(&s_w[buf][wr0 + 16][wc], w_p1 + k_base);
        }
        fp8_cp_async_commit();
    };

    if (ks_start < ks_end) {
        load_stage(ks_start, 0);
        fp8_cp_async_wait0();
        __syncthreads();
    }

    for (int ks = ks_start; ks < ks_end; ++ks) {
        int cur = (ks - ks_start) & 1;
        int nxt = cur ^ 1;
        if (ks + 1 < ks_end) {
            load_stage(ks + 1, nxt);
        }
        if (n_row < N) {
            uint32_t sc4 = *reinterpret_cast<const uint32_t*>(sc_row + ks * 4);
            #pragma unroll
            for (int b = 0; b < 4; ++b) {
                float s = fp8_e8m0_to_f32((sc4 >> (b * 8)) & 0xFFu);
                int kb0 = b * 32;
                int kb1 = kb0 + 16;
                uint32_t b00 = fp8_e4m3x2_to_h2raw(*reinterpret_cast<const uint16_t*>(&s_w[cur][warp * 8 + group_id][kb0 + k_off0]));
                uint32_t b01 = fp8_e4m3x2_to_h2raw(*reinterpret_cast<const uint16_t*>(&s_w[cur][warp * 8 + group_id][kb0 + k_off1]));
                uint32_t b10 = fp8_e4m3x2_to_h2raw(*reinterpret_cast<const uint16_t*>(&s_w[cur][warp * 8 + group_id][kb1 + k_off0]));
                uint32_t b11 = fp8_e4m3x2_to_h2raw(*reinterpret_cast<const uint16_t*>(&s_w[cur][warp * 8 + group_id][kb1 + k_off1]));
                #pragma unroll
                for (int mt = 0; mt < M_TILES; ++mt) {
                    int mr0 = mt * 16 + group_id;
                    int mr1 = mr0 + 8;
                    float t0[4] = {0.0f, 0.0f, 0.0f, 0.0f};
                    uint32_t a0 = *reinterpret_cast<const uint32_t*>(&s_x[cur][mr0][kb0 + k_off0]);
                    uint32_t a1 = *reinterpret_cast<const uint32_t*>(&s_x[cur][mr1][kb0 + k_off0]);
                    uint32_t a2 = *reinterpret_cast<const uint32_t*>(&s_x[cur][mr0][kb0 + k_off1]);
                    uint32_t a3 = *reinterpret_cast<const uint32_t*>(&s_x[cur][mr1][kb0 + k_off1]);
                    fp8_mma_m16n8k16_f32(t0[0], t0[1], t0[2], t0[3], a0, a1, a2, a3, b00, b01);
                    a0 = *reinterpret_cast<const uint32_t*>(&s_x[cur][mr0][kb1 + k_off0]);
                    a1 = *reinterpret_cast<const uint32_t*>(&s_x[cur][mr1][kb1 + k_off0]);
                    a2 = *reinterpret_cast<const uint32_t*>(&s_x[cur][mr0][kb1 + k_off1]);
                    a3 = *reinterpret_cast<const uint32_t*>(&s_x[cur][mr1][kb1 + k_off1]);
                    fp8_mma_m16n8k16_f32(t0[0], t0[1], t0[2], t0[3], a0, a1, a2, a3, b10, b11);
                    c[mt][0] = fmaf(t0[0], s, c[mt][0]);
                    c[mt][1] = fmaf(t0[1], s, c[mt][1]);
                    c[mt][2] = fmaf(t0[2], s, c[mt][2]);
                    c[mt][3] = fmaf(t0[3], s, c[mt][3]);
                }
            }
        }
        if (ks + 1 < ks_end) {
            fp8_cp_async_wait0();
            __syncthreads();
        }
    }

    int col0 = n_row_base + tid_in_grp * 2;
    if (split_k > 1) {
        size_t sbase = (size_t)sk * M * N;
        #pragma unroll
        for (int mt = 0; mt < M_TILES; ++mt) {
            int m0 = m_base + mt * 16 + group_id;
            int m1 = m0 + 8;
            if (m0 < M && col0 + 1 < N) {
                float* dst = z_slices + sbase + (size_t)m0 * N + col0;
                dst[0] = c[mt][0]; dst[1] = c[mt][1];
            }
            if (m1 < M && col0 + 1 < N) {
                float* dst = z_slices + sbase + (size_t)m1 * N + col0;
                dst[0] = c[mt][2]; dst[1] = c[mt][3];
            }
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
    #pragma unroll
    for (int mt = 0; mt < M_TILES; ++mt) {
        int m0 = m_base + mt * 16 + group_id;
        int m1 = m0 + 8;
        store2(m0, col0, c[mt][0], c[mt][1]);
        store2(m1, col0, c[mt][2], c[mt][3]);
    }
}

template <int M_TILES>
__global__ __launch_bounds__(128, 4)
void fp8_ue8m0_group_mma_k128_f16_k(
    const half* __restrict__ x,
    const uint8_t* const* __restrict__ w_ptrs,
    const uint8_t* const* __restrict__ s_ptrs,
    half* __restrict__ y,
    int M,
    int G,
    int K,
    int N
) {
    constexpr int M_BLK = M_TILES * 16;
    int t = threadIdx.x;
    int warp = t >> 5;
    int lane = t & 31;
    int group_id = lane >> 2;
    int tid_in_grp = lane & 3;
    int n_base = blockIdx.x * 32;
    int n_row_base = n_base + warp * 8;
    int n_row = n_row_base + group_id;
    int g = blockIdx.z;
    int m_base = blockIdx.y * M_BLK;
    int k_stages = K >> 7;
    int k_blocks = K >> 5;

    __shared__ alignas(16) half s_x[2][M_BLK][136];
    __shared__ alignas(16) uint8_t s_w[2][32][144];

    float c[M_TILES][4];
    #pragma unroll
    for (int mt = 0; mt < M_TILES; ++mt) {
        c[mt][0] = 0.0f; c[mt][1] = 0.0f; c[mt][2] = 0.0f; c[mt][3] = 0.0f;
    }

    int xr_base = t >> 4;
    int xc = (t & 15) * 8;
    int wr0 = t >> 3;
    int wc = (t & 7) * 16;
    const uint8_t* w = w_ptrs[g];
    const uint8_t* sc = s_ptrs[g];
    const uint8_t* w_tbase = w + (size_t)blockIdx.x * k_stages * 4096 + t * 16;
    const uint8_t* sc_row = (n_row_base < N) ? (sc + (size_t)(n_row_base >> 5) * k_blocks) : nullptr;
    int k_off0 = tid_in_grp * 2;
    int k_off1 = k_off0 + 8;

    auto load_stage = [&](int ks, int buf) {
        int k_base = ks * 128;
        #pragma unroll
        for (int mt = 0; mt < M_TILES; ++mt) {
            int xr0 = mt * 16 + xr_base;
            int xr1 = xr0 + 8;
            int xm0 = m_base + xr0;
            int xm1 = m_base + xr1;
            if (xm0 < M) {
                fp8_cp_async_16(&s_x[buf][xr0][xc], x + ((size_t)xm0 * G + g) * K + k_base + xc);
            } else {
                *reinterpret_cast<uint4*>(&s_x[buf][xr0][xc]) = make_uint4(0u, 0u, 0u, 0u);
            }
            if (xm1 < M) {
                fp8_cp_async_16(&s_x[buf][xr1][xc], x + ((size_t)xm1 * G + g) * K + k_base + xc);
            } else {
                *reinterpret_cast<uint4*>(&s_x[buf][xr1][xc]) = make_uint4(0u, 0u, 0u, 0u);
            }
        }
        const uint8_t* tp = w_tbase + (size_t)ks * 4096;
        fp8_cp_async_16(&s_w[buf][wr0][wc], tp);
        fp8_cp_async_16(&s_w[buf][wr0 + 16][wc], tp + 2048);
        fp8_cp_async_commit();
    };

    if (k_stages > 0) {
        load_stage(0, 0);
        fp8_cp_async_wait0();
        __syncthreads();
    }

    for (int ks = 0; ks < k_stages; ++ks) {
        int cur = ks & 1;
        int nxt = cur ^ 1;
        if (ks + 1 < k_stages) {
            load_stage(ks + 1, nxt);
        }
        if (n_row < N) {
            uint32_t sc4 = *reinterpret_cast<const uint32_t*>(sc_row + ks * 4);
            #pragma unroll
            for (int b = 0; b < 4; ++b) {
                float s = fp8_e8m0_to_f32((sc4 >> (b * 8)) & 0xFFu);
                int kb0 = b * 32;
                int kb1 = kb0 + 16;
                uint32_t b00 = fp8_e4m3x2_to_h2raw(*reinterpret_cast<const uint16_t*>(&s_w[cur][warp * 8 + group_id][kb0 + k_off0]));
                uint32_t b01 = fp8_e4m3x2_to_h2raw(*reinterpret_cast<const uint16_t*>(&s_w[cur][warp * 8 + group_id][kb0 + k_off1]));
                uint32_t b10 = fp8_e4m3x2_to_h2raw(*reinterpret_cast<const uint16_t*>(&s_w[cur][warp * 8 + group_id][kb1 + k_off0]));
                uint32_t b11 = fp8_e4m3x2_to_h2raw(*reinterpret_cast<const uint16_t*>(&s_w[cur][warp * 8 + group_id][kb1 + k_off1]));
                #pragma unroll
                for (int mt = 0; mt < M_TILES; ++mt) {
                    int mr0 = mt * 16 + group_id;
                    int mr1 = mr0 + 8;
                    float t0[4] = {0.0f, 0.0f, 0.0f, 0.0f};
                    uint32_t a0 = *reinterpret_cast<const uint32_t*>(&s_x[cur][mr0][kb0 + k_off0]);
                    uint32_t a1 = *reinterpret_cast<const uint32_t*>(&s_x[cur][mr1][kb0 + k_off0]);
                    uint32_t a2 = *reinterpret_cast<const uint32_t*>(&s_x[cur][mr0][kb0 + k_off1]);
                    uint32_t a3 = *reinterpret_cast<const uint32_t*>(&s_x[cur][mr1][kb0 + k_off1]);
                    fp8_mma_m16n8k16_f32(t0[0], t0[1], t0[2], t0[3], a0, a1, a2, a3, b00, b01);
                    a0 = *reinterpret_cast<const uint32_t*>(&s_x[cur][mr0][kb1 + k_off0]);
                    a1 = *reinterpret_cast<const uint32_t*>(&s_x[cur][mr1][kb1 + k_off0]);
                    a2 = *reinterpret_cast<const uint32_t*>(&s_x[cur][mr0][kb1 + k_off1]);
                    a3 = *reinterpret_cast<const uint32_t*>(&s_x[cur][mr1][kb1 + k_off1]);
                    fp8_mma_m16n8k16_f32(t0[0], t0[1], t0[2], t0[3], a0, a1, a2, a3, b10, b11);
                    c[mt][0] = fmaf(t0[0], s, c[mt][0]);
                    c[mt][1] = fmaf(t0[1], s, c[mt][1]);
                    c[mt][2] = fmaf(t0[2], s, c[mt][2]);
                    c[mt][3] = fmaf(t0[3], s, c[mt][3]);
                }
            }
        }
        if (ks + 1 < k_stages) {
            fp8_cp_async_wait0();
            __syncthreads();
        }
    }

    int col0 = n_row_base + tid_in_grp * 2;
    #pragma unroll
    for (int mt = 0; mt < M_TILES; ++mt) {
        int m0 = m_base + mt * 16 + group_id;
        int m1 = m0 + 8;
        if (m0 < M && col0 + 1 < N) {
            *reinterpret_cast<half2*>(y + ((size_t)m0 * G + g) * N + col0) = __floats2half2_rn(c[mt][0], c[mt][1]);
        }
        if (m1 < M && col0 + 1 < N) {
            *reinterpret_cast<half2*>(y + ((size_t)m1 * G + g) * N + col0) = __floats2half2_rn(c[mt][2], c[mt][3]);
        }
    }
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

    __shared__ alignas(16) half s_x[2][16][40];
    __shared__ alignas(16) uint8_t s_w[2][8][16][32];

    float c0[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float c1[4] = {0.0f, 0.0f, 0.0f, 0.0f};

    int xr = t >> 2;
    int xc = (t & 3) * 8;
    int x_m = m_base + xr;
    int w_r = lane >> 1;
    int w_c = (lane & 1) * 16;
    int g_w_row = n_tile * 16 + w_r;
    int k_off0 = tid_in_grp * 2;
    int k_off1 = k_off0 + 8;
    const uint8_t* w_ld_base = (g_w_row < N) ? (w + (size_t)g_w_row * K) : nullptr;
    const uint8_t* sc_row = (n_row0 < N) ? (sc + (size_t)(n_tile >> 1) * k_blocks) : nullptr;

    auto load_stage = [&](int kb, int buf) {
        int k_base = kb * 32;
        if (t < 64) {
            if (x_m < M) {
                fp8_cp_async_16(&s_x[buf][xr][xc], x + (size_t)x_m * K + k_base + xc);
            } else {
                *reinterpret_cast<uint4*>(&s_x[buf][xr][xc]) = make_uint4(0u, 0u, 0u, 0u);
            }
        }
        if (w_ld_base != nullptr) {
            fp8_cp_async_16(&s_w[buf][warp][w_r][w_c], w_ld_base + k_base + w_c);
        }
        fp8_cp_async_commit();
    };

    if (kb_start < kb_end) {
        load_stage(kb_start, 0);
        fp8_cp_async_wait0();
        __syncthreads();
    }

    for (int kb = kb_start; kb < kb_end; ++kb) {
        int cur = (kb - kb_start) & 1;
        int nxt = cur ^ 1;
        if (kb + 1 < kb_end) {
            load_stage(kb + 1, nxt);
        }
        if (n_row0 < N) {
            float s = fp8_e8m0_to_f32(sc_row[kb]);
            float t0[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            float t1[4] = {0.0f, 0.0f, 0.0f, 0.0f};

            uint32_t a0 = *reinterpret_cast<const uint32_t*>(&s_x[cur][group_id][k_off0]);
            uint32_t a1 = *reinterpret_cast<const uint32_t*>(&s_x[cur][group_id + 8][k_off0]);
            uint32_t a2 = *reinterpret_cast<const uint32_t*>(&s_x[cur][group_id][k_off1]);
            uint32_t a3 = *reinterpret_cast<const uint32_t*>(&s_x[cur][group_id + 8][k_off1]);
            uint32_t b00 = fp8_e4m3x2_to_h2raw(*reinterpret_cast<const uint16_t*>(&s_w[cur][warp][group_id][k_off0]));
            uint32_t b01 = fp8_e4m3x2_to_h2raw(*reinterpret_cast<const uint16_t*>(&s_w[cur][warp][group_id][k_off1]));
            fp8_mma_m16n8k16_f32(t0[0], t0[1], t0[2], t0[3], a0, a1, a2, a3, b00, b01);
            if (n_row1 < N) {
                uint32_t b10 = fp8_e4m3x2_to_h2raw(*reinterpret_cast<const uint16_t*>(&s_w[cur][warp][group_id + 8][k_off0]));
                uint32_t b11 = fp8_e4m3x2_to_h2raw(*reinterpret_cast<const uint16_t*>(&s_w[cur][warp][group_id + 8][k_off1]));
                fp8_mma_m16n8k16_f32(t1[0], t1[1], t1[2], t1[3], a0, a1, a2, a3, b10, b11);
            }

            a0 = *reinterpret_cast<const uint32_t*>(&s_x[cur][group_id][k_off0 + 16]);
            a1 = *reinterpret_cast<const uint32_t*>(&s_x[cur][group_id + 8][k_off0 + 16]);
            a2 = *reinterpret_cast<const uint32_t*>(&s_x[cur][group_id][k_off1 + 16]);
            a3 = *reinterpret_cast<const uint32_t*>(&s_x[cur][group_id + 8][k_off1 + 16]);
            b00 = fp8_e4m3x2_to_h2raw(*reinterpret_cast<const uint16_t*>(&s_w[cur][warp][group_id][16 + k_off0]));
            b01 = fp8_e4m3x2_to_h2raw(*reinterpret_cast<const uint16_t*>(&s_w[cur][warp][group_id][16 + k_off1]));
            fp8_mma_m16n8k16_f32(t0[0], t0[1], t0[2], t0[3], a0, a1, a2, a3, b00, b01);
            if (n_row1 < N) {
                uint32_t b10 = fp8_e4m3x2_to_h2raw(*reinterpret_cast<const uint16_t*>(&s_w[cur][warp][group_id + 8][16 + k_off0]));
                uint32_t b11 = fp8_e4m3x2_to_h2raw(*reinterpret_cast<const uint16_t*>(&s_w[cur][warp][group_id + 8][16 + k_off1]));
                fp8_mma_m16n8k16_f32(t1[0], t1[1], t1[2], t1[3], a0, a1, a2, a3, b10, b11);
            }

            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                c0[j] = fmaf(t0[j], s, c0[j]);
                c1[j] = fmaf(t1[j], s, c1[j]);
            }
        }
        if (kb + 1 < kb_end) {
            fp8_cp_async_wait0();
            __syncthreads();
        }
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

    __shared__ alignas(16) half s_x[2][16][40];
    __shared__ alignas(16) uint8_t s_w[2][8][16][32];

    float c0[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float c1[4] = {0.0f, 0.0f, 0.0f, 0.0f};

    int xr = t >> 2;
    int xc = (t & 3) * 8;
    int x_m = m_base + xr;
    int w_r = lane >> 1;
    int w_c = (lane & 1) * 16;
    int g_w_row = n_tile * 16 + w_r;
    int k_off0 = tid_in_grp * 2;
    int k_off1 = k_off0 + 8;
    const uint8_t* w = w_ptrs[g];
    const uint8_t* sc = s_ptrs[g];
    const uint8_t* w_ld_base = (g_w_row < N) ? (w + (size_t)g_w_row * K) : nullptr;
    const uint8_t* sc_row = (n_row0 < N) ? (sc + (size_t)(n_tile >> 1) * k_blocks) : nullptr;

    auto load_stage = [&](int kb, int buf) {
        int k_base = kb * 32;
        if (t < 64) {
            if (x_m < M) {
                fp8_cp_async_16(&s_x[buf][xr][xc], x + ((size_t)x_m * G + g) * K + k_base + xc);
            } else {
                *reinterpret_cast<uint4*>(&s_x[buf][xr][xc]) = make_uint4(0u, 0u, 0u, 0u);
            }
        }
        if (w_ld_base != nullptr) {
            fp8_cp_async_16(&s_w[buf][warp][w_r][w_c], w_ld_base + k_base + w_c);
        }
        fp8_cp_async_commit();
    };

    if (k_blocks > 0) {
        load_stage(0, 0);
        fp8_cp_async_wait0();
        __syncthreads();
    }

    for (int kb = 0; kb < k_blocks; ++kb) {
        int cur = kb & 1;
        int nxt = cur ^ 1;
        if (kb + 1 < k_blocks) {
            load_stage(kb + 1, nxt);
        }
        if (n_row0 < N) {
            float s = fp8_e8m0_to_f32(sc_row[kb]);
            float t0[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            float t1[4] = {0.0f, 0.0f, 0.0f, 0.0f};

            uint32_t a0 = *reinterpret_cast<const uint32_t*>(&s_x[cur][group_id][k_off0]);
            uint32_t a1 = *reinterpret_cast<const uint32_t*>(&s_x[cur][group_id + 8][k_off0]);
            uint32_t a2 = *reinterpret_cast<const uint32_t*>(&s_x[cur][group_id][k_off1]);
            uint32_t a3 = *reinterpret_cast<const uint32_t*>(&s_x[cur][group_id + 8][k_off1]);
            uint32_t b00 = fp8_e4m3x2_to_h2raw(*reinterpret_cast<const uint16_t*>(&s_w[cur][warp][group_id][k_off0]));
            uint32_t b01 = fp8_e4m3x2_to_h2raw(*reinterpret_cast<const uint16_t*>(&s_w[cur][warp][group_id][k_off1]));
            fp8_mma_m16n8k16_f32(t0[0], t0[1], t0[2], t0[3], a0, a1, a2, a3, b00, b01);
            if (n_row1 < N) {
                uint32_t b10 = fp8_e4m3x2_to_h2raw(*reinterpret_cast<const uint16_t*>(&s_w[cur][warp][group_id + 8][k_off0]));
                uint32_t b11 = fp8_e4m3x2_to_h2raw(*reinterpret_cast<const uint16_t*>(&s_w[cur][warp][group_id + 8][k_off1]));
                fp8_mma_m16n8k16_f32(t1[0], t1[1], t1[2], t1[3], a0, a1, a2, a3, b10, b11);
            }

            a0 = *reinterpret_cast<const uint32_t*>(&s_x[cur][group_id][k_off0 + 16]);
            a1 = *reinterpret_cast<const uint32_t*>(&s_x[cur][group_id + 8][k_off0 + 16]);
            a2 = *reinterpret_cast<const uint32_t*>(&s_x[cur][group_id][k_off1 + 16]);
            a3 = *reinterpret_cast<const uint32_t*>(&s_x[cur][group_id + 8][k_off1 + 16]);
            b00 = fp8_e4m3x2_to_h2raw(*reinterpret_cast<const uint16_t*>(&s_w[cur][warp][group_id][16 + k_off0]));
            b01 = fp8_e4m3x2_to_h2raw(*reinterpret_cast<const uint16_t*>(&s_w[cur][warp][group_id][16 + k_off1]));
            fp8_mma_m16n8k16_f32(t0[0], t0[1], t0[2], t0[3], a0, a1, a2, a3, b00, b01);
            if (n_row1 < N) {
                uint32_t b10 = fp8_e4m3x2_to_h2raw(*reinterpret_cast<const uint16_t*>(&s_w[cur][warp][group_id + 8][16 + k_off0]));
                uint32_t b11 = fp8_e4m3x2_to_h2raw(*reinterpret_cast<const uint16_t*>(&s_w[cur][warp][group_id + 8][16 + k_off1]));
                fp8_mma_m16n8k16_f32(t1[0], t1[1], t1[2], t1[3], a0, a1, a2, a3, b10, b11);
            }

            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                c0[j] = fmaf(t0[j], s, c0[j]);
                c1[j] = fmaf(t1[j], s, c1[j]);
            }
        }
        if (kb + 1 < k_blocks) {
            fp8_cp_async_wait0();
            __syncthreads();
        }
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

__global__ void fp4_moe_build_groups_k(
    const int* __restrict__ expert_ids,
    int pairs,
    int expert_start,
    int n_local_experts,
    int gcap,
    int* __restrict__ sorted_pairs,
    int* __restrict__ grp_eids,
    int* __restrict__ grp_offs,
    int* __restrict__ grp_lens,
    int* __restrict__ num_groups
) {
    __shared__ int s_cnt[512];
    __shared__ int s_off[512];
    int t = threadIdx.x;
    for (int e = t; e < n_local_experts; e += blockDim.x) s_cnt[e] = 0;
    __syncthreads();
    for (int p = t; p < pairs; p += blockDim.x) {
        int loc = expert_ids[p] - expert_start;
        if (loc >= 0 && loc < n_local_experts) atomicAdd(&s_cnt[loc], 1);
    }
    __syncthreads();
    if (t == 0) {
        int cur = 0;
        int ng = 0;
        for (int e = 0; e < n_local_experts; ++e) {
            int c = s_cnt[e];
            s_off[e] = cur;
            s_cnt[e] = 0;
            int rem = c;
            int o = cur;
            while (rem > 0) {
                int take = (rem > gcap) ? gcap : rem;
                grp_eids[ng] = e;
                grp_offs[ng] = o;
                grp_lens[ng] = take;
                ++ng;
                o += take;
                rem -= take;
            }
            cur += c;
        }
        num_groups[0] = ng;
    }
    __syncthreads();
    for (int p = t; p < pairs; p += blockDim.x) {
        int loc = expert_ids[p] - expert_start;
        if (loc >= 0 && loc < n_local_experts) {
            int pos = s_off[loc] + atomicAdd(&s_cnt[loc], 1);
            sorted_pairs[pos] = p;
        }
    }
}

__global__ __launch_bounds__(128)
void fp4_ue8m0_moe_w13_grouped_f16_k(
    const half* __restrict__ x_in,
    const uint8_t* const* __restrict__ w1_ptrs,
    const uint8_t* const* __restrict__ s1_ptrs,
    const uint8_t* const* __restrict__ w3_ptrs,
    const uint8_t* const* __restrict__ s3_ptrs,
    half* __restrict__ y_out,
    const int* __restrict__ sorted_pairs,
    const int* __restrict__ grp_eids,
    const int* __restrict__ grp_offs,
    const int* __restrict__ grp_lens,
    const int* __restrict__ num_groups,
    int top_k,
    int K,
    int N,
    float swiglu_limit
) {
    int g = blockIdx.y;
    if (g >= num_groups[0]) return;
    int warp = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int row = blockIdx.x * 4 + warp;
    if (row >= N) return;
    int loc = grp_eids[g];
    int g_off = grp_offs[g];
    int g_len = grp_lens[g];
    int pid0 = (0 < g_len) ? sorted_pairs[g_off + 0] : 0;
    int pid1 = (1 < g_len) ? sorted_pairs[g_off + 1] : 0;
    int pid2 = (2 < g_len) ? sorted_pairs[g_off + 2] : 0;
    int pid3 = (3 < g_len) ? sorted_pairs[g_off + 3] : 0;
    const uint4* xr0 = reinterpret_cast<const uint4*>(x_in + (size_t)(pid0 / top_k) * K);
    const uint4* xr1 = reinterpret_cast<const uint4*>(x_in + (size_t)(pid1 / top_k) * K);
    const uint4* xr2 = reinterpret_cast<const uint4*>(x_in + (size_t)(pid2 / top_k) * K);
    const uint4* xr3 = reinterpret_cast<const uint4*>(x_in + (size_t)(pid3 / top_k) * K);
    int k_blocks = K >> 5;
    int kb_lim = (k_blocks + 31) & ~31;
    const uint4* w1_row = reinterpret_cast<const uint4*>(w1_ptrs[loc] + (size_t)row * (K >> 1));
    const uint8_t* s1_row = s1_ptrs[loc] + (size_t)row * k_blocks;
    const uint4* w3_row = reinterpret_cast<const uint4*>(w3_ptrs[loc] + (size_t)row * (K >> 1));
    const uint8_t* s3_row = s3_ptrs[loc] + (size_t)row * k_blocks;
    float lut_reg = fp4_lut_reg_init(lane);
    float a1_0 = 0.0f, a1_1 = 0.0f, a1_2 = 0.0f, a1_3 = 0.0f;
    float a3_0 = 0.0f, a3_1 = 0.0f, a3_2 = 0.0f, a3_3 = 0.0f;
    for (int kb = lane; kb < kb_lim; kb += 32) {
        bool valid = (kb < k_blocks);
        uint4 w1v = valid ? fp4_ld_nc_u4(w1_row + kb) : make_uint4(0u, 0u, 0u, 0u);
        uint4 w3v = valid ? fp4_ld_nc_u4(w3_row + kb) : make_uint4(0u, 0u, 0u, 0u);
        float s1 = valid ? fp8_e8m0_to_f32(__ldg(s1_row + kb)) : 0.0f;
        float s3 = valid ? fp8_e8m0_to_f32(__ldg(s3_row + kb)) : 0.0f;
        const uint8_t* w1b = reinterpret_cast<const uint8_t*>(&w1v);
        const uint8_t* w3b = reinterpret_cast<const uint8_t*>(&w3v);
        float p1_0 = 0.0f, p1_1 = 0.0f, p1_2 = 0.0f, p1_3 = 0.0f;
        float p3_0 = 0.0f, p3_1 = 0.0f, p3_2 = 0.0f, p3_3 = 0.0f;
        #pragma unroll
        for (int b = 0; b < 4; ++b) {
            float gw0, gw1, gw2, gw3, gw4, gw5, gw6, gw7;
            float uw0, uw1, uw2, uw3, uw4, uw5, uw6, uw7;
            uint8_t pk1, pk3;
            pk1 = w1b[b * 4 + 0]; gw0 = fp4_dec_shfl(lut_reg, pk1); gw1 = fp4_dec_shfl(lut_reg, pk1 >> 4);
            pk1 = w1b[b * 4 + 1]; gw2 = fp4_dec_shfl(lut_reg, pk1); gw3 = fp4_dec_shfl(lut_reg, pk1 >> 4);
            pk1 = w1b[b * 4 + 2]; gw4 = fp4_dec_shfl(lut_reg, pk1); gw5 = fp4_dec_shfl(lut_reg, pk1 >> 4);
            pk1 = w1b[b * 4 + 3]; gw6 = fp4_dec_shfl(lut_reg, pk1); gw7 = fp4_dec_shfl(lut_reg, pk1 >> 4);
            pk3 = w3b[b * 4 + 0]; uw0 = fp4_dec_shfl(lut_reg, pk3); uw1 = fp4_dec_shfl(lut_reg, pk3 >> 4);
            pk3 = w3b[b * 4 + 1]; uw2 = fp4_dec_shfl(lut_reg, pk3); uw3 = fp4_dec_shfl(lut_reg, pk3 >> 4);
            pk3 = w3b[b * 4 + 2]; uw4 = fp4_dec_shfl(lut_reg, pk3); uw5 = fp4_dec_shfl(lut_reg, pk3 >> 4);
            pk3 = w3b[b * 4 + 3]; uw6 = fp4_dec_shfl(lut_reg, pk3); uw7 = fp4_dec_shfl(lut_reg, pk3 >> 4);
            if (valid) {
                auto dot8 = [&](const uint4* xr, float& o1, float& o3) {
                    uint4 xv = __ldg(xr + kb * 4 + b);
                    const half2* xp = reinterpret_cast<const half2*>(&xv);
                    float2 f0 = __half22float2(xp[0]);
                    float2 f1 = __half22float2(xp[1]);
                    float2 f2 = __half22float2(xp[2]);
                    float2 f3 = __half22float2(xp[3]);
                    o1 = fmaf(gw0, f0.x, fmaf(gw1, f0.y, fmaf(gw2, f1.x, fmaf(gw3, f1.y, fmaf(gw4, f2.x, fmaf(gw5, f2.y, fmaf(gw6, f3.x, fmaf(gw7, f3.y, o1))))))));
                    o3 = fmaf(uw0, f0.x, fmaf(uw1, f0.y, fmaf(uw2, f1.x, fmaf(uw3, f1.y, fmaf(uw4, f2.x, fmaf(uw5, f2.y, fmaf(uw6, f3.x, fmaf(uw7, f3.y, o3))))))));
                };
                dot8(xr0, p1_0, p3_0);
                if (g_len > 1) dot8(xr1, p1_1, p3_1);
                if (g_len > 2) dot8(xr2, p1_2, p3_2);
                if (g_len > 3) dot8(xr3, p1_3, p3_3);
            }
        }
        a1_0 = fmaf(p1_0, s1, a1_0); a3_0 = fmaf(p3_0, s3, a3_0);
        if (g_len > 1) { a1_1 = fmaf(p1_1, s1, a1_1); a3_1 = fmaf(p3_1, s3, a3_1); }
        if (g_len > 2) { a1_2 = fmaf(p1_2, s1, a1_2); a3_2 = fmaf(p3_2, s3, a3_2); }
        if (g_len > 3) { a1_3 = fmaf(p1_3, s1, a1_3); a3_3 = fmaf(p3_3, s3, a3_3); }
    }
    auto fin = [&](float v1, float v3, int pid) {
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            v1 += __shfl_xor_sync(0xFFFFFFFFu, v1, off);
            v3 += __shfl_xor_sync(0xFFFFFFFFu, v3, off);
        }
        if (lane == 0) y_out[(size_t)pid * N + row] = __float2half(fp8_swiglu_f32(v1, v3, swiglu_limit));
    };
    fin(a1_0, a3_0, pid0);
    if (g_len > 1) fin(a1_1, a3_1, pid1);
    if (g_len > 2) fin(a1_2, a3_2, pid2);
    if (g_len > 3) fin(a1_3, a3_3, pid3);
}

__global__ __launch_bounds__(128)
void fp4_ue8m0_moe_grouped_f16_k(
    const half* __restrict__ x_in,
    const uint8_t* const* __restrict__ w_ptrs,
    const uint8_t* const* __restrict__ s_ptrs,
    half* __restrict__ y_out,
    const int* __restrict__ sorted_pairs,
    const int* __restrict__ grp_eids,
    const int* __restrict__ grp_offs,
    const int* __restrict__ grp_lens,
    const int* __restrict__ num_groups,
    int top_k,
    int K,
    int N,
    int x_per_expert
) {
    int g = blockIdx.y;
    if (g >= num_groups[0]) return;
    int warp = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int row = blockIdx.x * 4 + warp;
    if (row >= N) return;
    int loc = grp_eids[g];
    int g_off = grp_offs[g];
    int g_len = grp_lens[g];
    int pid0 = (0 < g_len) ? sorted_pairs[g_off + 0] : 0;
    int pid1 = (1 < g_len) ? sorted_pairs[g_off + 1] : 0;
    int pid2 = (2 < g_len) ? sorted_pairs[g_off + 2] : 0;
    int pid3 = (3 < g_len) ? sorted_pairs[g_off + 3] : 0;
    const uint4* xr0 = reinterpret_cast<const uint4*>(x_in + (size_t)(x_per_expert ? pid0 : (pid0 / top_k)) * K);
    const uint4* xr1 = reinterpret_cast<const uint4*>(x_in + (size_t)(x_per_expert ? pid1 : (pid1 / top_k)) * K);
    const uint4* xr2 = reinterpret_cast<const uint4*>(x_in + (size_t)(x_per_expert ? pid2 : (pid2 / top_k)) * K);
    const uint4* xr3 = reinterpret_cast<const uint4*>(x_in + (size_t)(x_per_expert ? pid3 : (pid3 / top_k)) * K);
    int k_blocks = K >> 5;
    int kb_lim = (k_blocks + 31) & ~31;
    const uint4* w_row = reinterpret_cast<const uint4*>(w_ptrs[loc] + (size_t)row * (K >> 1));
    const uint8_t* s_row = s_ptrs[loc] + (size_t)row * k_blocks;
    float lut_reg = fp4_lut_reg_init(lane);
    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    for (int kb = lane; kb < kb_lim; kb += 32) {
        bool valid = (kb < k_blocks);
        uint4 wv = valid ? fp4_ld_nc_u4(w_row + kb) : make_uint4(0u, 0u, 0u, 0u);
        float s = valid ? fp8_e8m0_to_f32(__ldg(s_row + kb)) : 0.0f;
        const uint8_t* wb = reinterpret_cast<const uint8_t*>(&wv);
        float p0 = 0.0f, p1 = 0.0f, p2 = 0.0f, p3 = 0.0f;
        #pragma unroll
        for (int b = 0; b < 4; ++b) {
            float dw0, dw1, dw2, dw3, dw4, dw5, dw6, dw7;
            uint8_t pk;
            pk = wb[b * 4 + 0]; dw0 = fp4_dec_shfl(lut_reg, pk); dw1 = fp4_dec_shfl(lut_reg, pk >> 4);
            pk = wb[b * 4 + 1]; dw2 = fp4_dec_shfl(lut_reg, pk); dw3 = fp4_dec_shfl(lut_reg, pk >> 4);
            pk = wb[b * 4 + 2]; dw4 = fp4_dec_shfl(lut_reg, pk); dw5 = fp4_dec_shfl(lut_reg, pk >> 4);
            pk = wb[b * 4 + 3]; dw6 = fp4_dec_shfl(lut_reg, pk); dw7 = fp4_dec_shfl(lut_reg, pk >> 4);
            if (valid) {
                auto dot8 = [&](const uint4* xr, float& o) {
                    uint4 xv = __ldg(xr + kb * 4 + b);
                    const half2* xp = reinterpret_cast<const half2*>(&xv);
                    float2 f0 = __half22float2(xp[0]);
                    float2 f1 = __half22float2(xp[1]);
                    float2 f2 = __half22float2(xp[2]);
                    float2 f3 = __half22float2(xp[3]);
                    o = fmaf(dw0, f0.x, fmaf(dw1, f0.y, fmaf(dw2, f1.x, fmaf(dw3, f1.y, fmaf(dw4, f2.x, fmaf(dw5, f2.y, fmaf(dw6, f3.x, fmaf(dw7, f3.y, o))))))));
                };
                dot8(xr0, p0);
                if (g_len > 1) dot8(xr1, p1);
                if (g_len > 2) dot8(xr2, p2);
                if (g_len > 3) dot8(xr3, p3);
            }
        }
        a0 = fmaf(p0, s, a0);
        if (g_len > 1) a1 = fmaf(p1, s, a1);
        if (g_len > 2) a2 = fmaf(p2, s, a2);
        if (g_len > 3) a3 = fmaf(p3, s, a3);
    }
    auto fin = [&](float v, int pid) {
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            v += __shfl_xor_sync(0xFFFFFFFFu, v, off);
        }
        if (lane == 0) y_out[(size_t)pid * N + row] = __float2half(v);
    };
    fin(a0, pid0);
    if (g_len > 1) fin(a1, pid1);
    if (g_len > 2) fin(a2, pid2);
    if (g_len > 3) fin(a3, pid3);
}

static int* g_fp4_moe_meta = nullptr;

__device__ __forceinline__ uint32_t int4x2_to_h2raw(uint8_t pk, half2 sc_h2) {
    int lo = (int)(pk & 15u) - 8;
    int hi = (int)(pk >> 4) - 8;
    half2 v = __floats2half2_rn((float)lo, (float)hi);
    half2 s = __hmul2(v, sc_h2);
    return *reinterpret_cast<const uint32_t*>(&s);
}

__global__ __launch_bounds__(256)
void int4_g32_mma_m16_f16_k(
    const half* __restrict__ x,
    const uint8_t* __restrict__ w_q4,
    const half* __restrict__ s_q4,
    half* __restrict__ y,
    int M,
    int K,
    int N
) {
    int t = threadIdx.x;
    int warp = t >> 5;
    int lane = t & 31;
    int group_id = lane >> 2;
    int tid_in_grp = lane & 3;
    int n_tile = blockIdx.x * 8 + warp;
    int m_base = blockIdx.y * 16;
    int n_row0 = n_tile * 16 + group_id;
    int n_row1 = n_row0 + 8;
    int k_stages = K >> 6;

    __shared__ alignas(16) half s_x[2][16][72];
    __shared__ alignas(16) uint8_t s_w[2][8][16][32];
    __shared__ alignas(16) half s_sc[2][8][16][2];

    float c0[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float c1[4] = {0.0f, 0.0f, 0.0f, 0.0f};

    int xr = t >> 3;
    int xc = (t & 7) * 8;
    int x_m = m_base + xr;
    int k_off0 = tid_in_grp * 2;
    int k_off1 = k_off0 + 8;

    auto load_stage = [&](int ks, int buf) {
        int k_base = ks * 64;
        if (t < 128) {
            if (x_m < M) {
                fp8_cp_async_16(&s_x[buf][xr][xc], x + (size_t)x_m * K + k_base + xc);
            } else {
                *reinterpret_cast<uint4*>(&s_x[buf][xr][xc]) = make_uint4(0u, 0u, 0u, 0u);
            }
        }
        size_t tile_idx = (size_t)blockIdx.x * k_stages + ks;
        fp8_cp_async_16(reinterpret_cast<uint8_t*>(&s_w[buf][0][0][0]) + t * 16, w_q4 + tile_idx * 4096 + t * 16);
        if (t < 32) {
            fp8_cp_async_16(reinterpret_cast<uint8_t*>(&s_sc[buf][0][0][0]) + t * 16, reinterpret_cast<const uint8_t*>(s_q4 + tile_idx * 256) + t * 16);
        }
        fp8_cp_async_commit();
    };

    if (k_stages > 0) {
        load_stage(0, 0);
        fp8_cp_async_wait0();
        __syncthreads();
    }

    for (int ks = 0; ks < k_stages; ++ks) {
        int cur = ks & 1;
        int nxt = cur ^ 1;
        if (ks + 1 < k_stages) {
            load_stage(ks + 1, nxt);
        }
        if (n_row0 < N) {
            #pragma unroll
            for (int h = 0; h < 2; ++h) {
                half2 sc0 = __half2half2(s_sc[cur][warp][group_id][h]);
                half2 sc1 = __half2half2(s_sc[cur][warp][group_id + 8][h]);
                #pragma unroll
                for (int sub = 0; sub < 2; ++sub) {
                    int k_sub = h * 32 + sub * 16;
                    int b_sub = h * 16 + sub * 8;
                    uint32_t a0 = *reinterpret_cast<const uint32_t*>(&s_x[cur][group_id][k_sub + k_off0]);
                    uint32_t a1 = *reinterpret_cast<const uint32_t*>(&s_x[cur][group_id + 8][k_sub + k_off0]);
                    uint32_t a2 = *reinterpret_cast<const uint32_t*>(&s_x[cur][group_id][k_sub + k_off1]);
                    uint32_t a3 = *reinterpret_cast<const uint32_t*>(&s_x[cur][group_id + 8][k_sub + k_off1]);
                    uint32_t b00 = int4x2_to_h2raw(s_w[cur][warp][group_id][b_sub + tid_in_grp], sc0);
                    uint32_t b01 = int4x2_to_h2raw(s_w[cur][warp][group_id][b_sub + 4 + tid_in_grp], sc0);
                    fp8_mma_m16n8k16_f32(c0[0], c0[1], c0[2], c0[3], a0, a1, a2, a3, b00, b01);
                    if (n_row1 < N) {
                        uint32_t b10 = int4x2_to_h2raw(s_w[cur][warp][group_id + 8][b_sub + tid_in_grp], sc1);
                        uint32_t b11 = int4x2_to_h2raw(s_w[cur][warp][group_id + 8][b_sub + 4 + tid_in_grp], sc1);
                        fp8_mma_m16n8k16_f32(c1[0], c1[1], c1[2], c1[3], a0, a1, a2, a3, b10, b11);
                    }
                }
            }
        }
        if (ks + 1 < k_stages) {
            fp8_cp_async_wait0();
            __syncthreads();
        }
    }

    int col0 = n_tile * 16 + tid_in_grp * 2;
    int col1 = col0 + 8;
    int m0 = m_base + group_id;
    int m1 = m0 + 8;
    if (m0 < M && col0 + 1 < N) *reinterpret_cast<half2*>(y + (size_t)m0 * N + col0) = __floats2half2_rn(c0[0], c0[1]);
    if (m0 < M && col1 + 1 < N) *reinterpret_cast<half2*>(y + (size_t)m0 * N + col1) = __floats2half2_rn(c1[0], c1[1]);
    if (m1 < M && col0 + 1 < N) *reinterpret_cast<half2*>(y + (size_t)m1 * N + col0) = __floats2half2_rn(c0[2], c0[3]);
    if (m1 < M && col1 + 1 < N) *reinterpret_cast<half2*>(y + (size_t)m1 * N + col1) = __floats2half2_rn(c1[2], c1[3]);
}

__device__ __forceinline__ uint32_t lm2_lut_reg_init(int lane) {
    static constexpr uint32_t LM2_H2[16] = {
        0xbe0bbe0bu, 0xbe0bb73fu, 0xbe0b373fu, 0xbe0b3e0bu,
        0xb73fbe0bu, 0xb73fb73fu, 0xb73f373fu, 0xb73f3e0bu,
        0x373fbe0bu, 0x373fb73fu, 0x373f373fu, 0x373f3e0bu,
        0x3e0bbe0bu, 0x3e0bb73fu, 0x3e0b373fu, 0x3e0b3e0bu
    };
    return LM2_H2[lane & 15];
}

__device__ __forceinline__ uint32_t int2x2_to_h2raw(uint32_t lut_reg, uint8_t q2_pair, half2 sc_h2) {
    uint32_t raw = __shfl_sync(0xFFFFFFFFu, lut_reg, (int)(q2_pair & 15u));
    half2 v = *reinterpret_cast<const half2*>(&raw);
    half2 s = __hmul2(v, sc_h2);
    return *reinterpret_cast<const uint32_t*>(&s);
}

__global__ __launch_bounds__(256)
void int2_g64_mma_m16_f16_k(
    const half* __restrict__ x,
    const uint8_t* __restrict__ w_q2,
    const half* __restrict__ s_q2,
    half* __restrict__ y,
    float* __restrict__ blk_max,
    int M,
    int K,
    int N
) {
    int t = threadIdx.x;
    int warp = t >> 5;
    int lane = t & 31;
    int group_id = lane >> 2;
    int tid_in_grp = lane & 3;
    int n_tile = blockIdx.x * 8 + warp;
    int m_base = blockIdx.y * 16;
    int n_row0 = n_tile * 16 + group_id;
    int n_row1 = n_row0 + 8;
    int k_stages = K >> 6;
    int k_pairs = k_stages >> 1;
    int n_blocks = N >> 7;
    uint32_t lut_reg = lm2_lut_reg_init(lane);

    __shared__ alignas(16) half s_x[2][16][136];
    __shared__ alignas(16) uint8_t s_w[2][2][8][16][16];
    __shared__ alignas(16) half s_sc[2][2][8][16];

    float c0[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float c1[4] = {0.0f, 0.0f, 0.0f, 0.0f};

    int xr = t >> 4;
    int xc = (t & 15) * 8;
    int x_m = m_base + xr;
    int k_off0 = tid_in_grp * 2;
    int k_off1 = k_off0 + 8;
    size_t blk_tile_base = (size_t)blockIdx.x * k_stages;
    if (x_m >= M) {
        *reinterpret_cast<uint4*>(&s_x[0][xr][xc]) = make_uint4(0u, 0u, 0u, 0u);
        *reinterpret_cast<uint4*>(&s_x[1][xr][xc]) = make_uint4(0u, 0u, 0u, 0u);
    }

    auto load_pair = [&](int kp, int buf) {
        int ks0 = kp * 2;
        size_t tile_idx = blk_tile_base + ks0;
        fp8_cp_async_16(reinterpret_cast<uint8_t*>(&s_w[buf][0][0][0][0]) + t * 16, w_q2 + tile_idx * 2048 + t * 16);
        if (t < 32) {
            fp8_cp_async_16(reinterpret_cast<uint8_t*>(&s_sc[buf][0][0][0]) + t * 16, reinterpret_cast<const uint8_t*>(s_q2 + tile_idx * 128) + t * 16);
        }
        if (x_m < M) {
            fp8_cp_async_16(&s_x[buf][xr][xc], x + (size_t)x_m * K + ks0 * 64 + xc);
        }
        fp8_cp_async_commit();
    };

    if (k_pairs > 0) {
        load_pair(0, 0);
        fp8_cp_async_wait0();
        __syncthreads();
    }

    for (int kp = 0; kp < k_pairs; ++kp) {
        int cur = kp & 1;
        int nxt = cur ^ 1;
        if (kp + 1 < k_pairs) {
            load_pair(kp + 1, nxt);
        }
        if (n_row0 < N) {
            #pragma unroll
            for (int ph = 0; ph < 2; ++ph) {
                half2 sc0 = __half2half2(s_sc[cur][ph][warp][group_id]);
                half2 sc1 = __half2half2(s_sc[cur][ph][warp][group_id + 8]);
                #pragma unroll
                for (int sub = 0; sub < 4; ++sub) {
                    int k_sub = ph * 64 + sub * 16;
                    int b_sub = sub * 4;
                    uint32_t a0 = *reinterpret_cast<const uint32_t*>(&s_x[cur][group_id][k_sub + k_off0]);
                    uint32_t a1 = *reinterpret_cast<const uint32_t*>(&s_x[cur][group_id + 8][k_sub + k_off0]);
                    uint32_t a2 = *reinterpret_cast<const uint32_t*>(&s_x[cur][group_id][k_sub + k_off1]);
                    uint32_t a3 = *reinterpret_cast<const uint32_t*>(&s_x[cur][group_id + 8][k_sub + k_off1]);
                    uint8_t pk00 = s_w[cur][ph][warp][group_id][b_sub + (tid_in_grp >> 1)];
                    uint8_t pk01 = s_w[cur][ph][warp][group_id][b_sub + 2 + (tid_in_grp >> 1)];
                    int sh = (tid_in_grp & 1) * 4;
                    uint32_t b00 = int2x2_to_h2raw(lut_reg, pk00 >> sh, sc0);
                    uint32_t b01 = int2x2_to_h2raw(lut_reg, pk01 >> sh, sc0);
                    fp8_mma_m16n8k16_f32(c0[0], c0[1], c0[2], c0[3], a0, a1, a2, a3, b00, b01);
                    if (n_row1 < N) {
                        uint8_t pk10 = s_w[cur][ph][warp][group_id + 8][b_sub + (tid_in_grp >> 1)];
                        uint8_t pk11 = s_w[cur][ph][warp][group_id + 8][b_sub + 2 + (tid_in_grp >> 1)];
                        uint32_t b10 = int2x2_to_h2raw(lut_reg, pk10 >> sh, sc1);
                        uint32_t b11 = int2x2_to_h2raw(lut_reg, pk11 >> sh, sc1);
                        fp8_mma_m16n8k16_f32(c1[0], c1[1], c1[2], c1[3], a0, a1, a2, a3, b10, b11);
                    }
                }
            }
        }
        if (kp + 1 < k_pairs) {
            fp8_cp_async_wait0();
            __syncthreads();
        }
    }

    int col0 = n_tile * 16 + tid_in_grp * 2;
    int col1 = col0 + 8;
    int m0 = m_base + group_id;
    int m1 = m0 + 8;
    if (m0 < M && col0 + 1 < N) *reinterpret_cast<half2*>(y + (size_t)m0 * N + col0) = __floats2half2_rn(c0[0], c0[1]);
    if (m0 < M && col1 + 1 < N) *reinterpret_cast<half2*>(y + (size_t)m0 * N + col1) = __floats2half2_rn(c1[0], c1[1]);
    if (m1 < M && col0 + 1 < N) *reinterpret_cast<half2*>(y + (size_t)m1 * N + col0) = __floats2half2_rn(c0[2], c0[3]);
    if (m1 < M && col1 + 1 < N) *reinterpret_cast<half2*>(y + (size_t)m1 * N + col1) = __floats2half2_rn(c1[2], c1[3]);
    if (blk_max != nullptr) {
        float rm0 = -1e30f;
        float rm1 = -1e30f;
        if (col0 + 1 < N) {
            rm0 = fmaxf(c0[0], c0[1]);
            rm1 = fmaxf(c0[2], c0[3]);
        }
        if (col1 + 1 < N) {
            rm0 = fmaxf(rm0, fmaxf(c1[0], c1[1]));
            rm1 = fmaxf(rm1, fmaxf(c1[2], c1[3]));
        }
        rm0 = fmaxf(rm0, __shfl_xor_sync(0xFFFFFFFFu, rm0, 1));
        rm0 = fmaxf(rm0, __shfl_xor_sync(0xFFFFFFFFu, rm0, 2));
        rm1 = fmaxf(rm1, __shfl_xor_sync(0xFFFFFFFFu, rm1, 1));
        rm1 = fmaxf(rm1, __shfl_xor_sync(0xFFFFFFFFu, rm1, 2));
        __shared__ float s_bmax[16][8];
        if (tid_in_grp == 0) {
            s_bmax[group_id][warp] = rm0;
            s_bmax[group_id + 8][warp] = rm1;
        }
        __syncthreads();
        if (t < 16) {
            int mr = m_base + t;
            if (mr < M) {
                float bm = fmaxf(fmaxf(fmaxf(s_bmax[t][0], s_bmax[t][1]), fmaxf(s_bmax[t][2], s_bmax[t][3])),
                                 fmaxf(fmaxf(s_bmax[t][4], s_bmax[t][5]), fmaxf(s_bmax[t][6], s_bmax[t][7])));
                blk_max[(size_t)mr * n_blocks + blockIdx.x] = bm;
            }
        }
    }
}

__global__ __launch_bounds__(128)
void head_screen_blkmax_k(
    const half* __restrict__ logits,
    float* __restrict__ blk_max,
    int M,
    int N,
    int n_blocks
) {
    int nb = blockIdx.x;
    int m = blockIdx.y;
    int t = threadIdx.x;
    float v = __half2float(logits[(size_t)m * N + nb * 128 + t]);
    int lane = t & 31;
    int warp = t >> 5;
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v = fmaxf(v, __shfl_xor_sync(0xFFFFFFFFu, v, off));
    }
    __shared__ float sm[4];
    if (lane == 0) sm[warp] = v;
    __syncthreads();
    if (t == 0) {
        blk_max[(size_t)m * n_blocks + nb] = fmaxf(fmaxf(sm[0], sm[1]), fmaxf(sm[2], sm[3]));
    }
}

__global__ __launch_bounds__(256)
void head_screen_select_nblks_k(
    const float* __restrict__ blk_max,
    int* __restrict__ active_nblks,
    int* __restrict__ d_n_act,
    int M,
    int n_blocks,
    int top_per_m,
    int max_act
) {
    __shared__ uint32_t s_mask[32];
    int t = threadIdx.x;
    int warp = t >> 5;
    int lane = t & 31;
    if (t < 32) s_mask[t] = 0u;
    __syncthreads();
    for (int m = warp; m < M; m += 8) {
        const float* row = blk_max + (size_t)m * n_blocks;
        int chosen[12];
        int n_ch = 0;
        int lim = (top_per_m < 12) ? top_per_m : 12;
        for (int k = 0; k < lim; ++k) {
            float bv = -1e30f;
            int bi = -1;
            for (int nb = lane; nb < n_blocks; nb += 32) {
                bool used = false;
                for (int c = 0; c < n_ch; ++c) {
                    if (chosen[c] == nb) { used = true; break; }
                }
                if (!used) {
                    float v = row[nb];
                    if (v > bv) { bv = v; bi = nb; }
                }
            }
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                float ov = __shfl_xor_sync(0xFFFFFFFFu, bv, off);
                int oi = __shfl_xor_sync(0xFFFFFFFFu, bi, off);
                if (ov > bv || (ov == bv && oi < bi)) {
                    bv = ov;
                    bi = oi;
                }
            }
            if (bi >= 0) {
                chosen[n_ch++] = bi;
                if (lane == 0) atomicOr(&s_mask[bi >> 5], 1u << (bi & 31));
            }
        }
    }
    __syncthreads();
    if (t == 0) {
        int cnt = 0;
        for (int nb = 0; nb < n_blocks && cnt < max_act; ++nb) {
            if (s_mask[nb >> 5] & (1u << (nb & 31))) {
                active_nblks[cnt++] = nb;
            }
        }
        d_n_act[0] = cnt;
    }
}

extern "C" {

void rad_cuda_int2_g64_screen_f16(
    const half* x_in,
    const uint8_t* w_q2,
    const half* s_q2,
    half* logits_out,
    float* blk_max_scratch,
    int* active_nblks,
    int* d_n_act,
    int M,
    int K,
    int N,
    int top_per_m,
    int max_act,
    cudaStream_t stream
) {
    int n_blocks = N / 128;
    dim3 grid(n_blocks, (M + 15) / 16);
    int2_g64_mma_m16_f16_k<<<grid, 256, 0, stream>>>(x_in, w_q2, s_q2, logits_out, blk_max_scratch, M, K, N);
    head_screen_select_nblks_k<<<1, 256, 0, stream>>>(blk_max_scratch, active_nblks, d_n_act, M, n_blocks, top_per_m, max_act);
}

void rad_cuda_fp8_tile_n32k128(
    const uint8_t* src,
    uint8_t* dst,
    int K,
    int N,
    cudaStream_t stream
) {
    dim3 grid(N / 32, K / 128);
    fp8_tile_n32k128_k<<<grid, 128, 0, stream>>>(src, dst, K, N);
}

void rad_cuda_fp8_ue8m0_gemm_tiled_f16(
    const half* x_in,
    const uint8_t* w_tiled,
    const uint8_t* w_e8m0,
    half* w_scratch,
    half* y_out,
    int M,
    int K,
    int N,
    int add_to_y,
    cudaStream_t stream
) {
    int n_blocks = N / 32;
    int use_m32 = (M >= 17);
    int m_blocks = use_m32 ? ((M + 31) / 32) : ((M + 15) / 16);
    int split_k = 1;
    if (w_scratch != nullptr && M <= 32 && n_blocks * m_blocks < 96) {
        int cand = (144 + n_blocks * m_blocks - 1) / (n_blocks * m_blocks);
        int max_sk = K / 128;
        if (cand > max_sk) cand = max_sk;
        if (cand > 8) cand = 8;
        if (cand >= 2 && (size_t)cand * M * N <= 4194304u) split_k = cand;
    }
    dim3 grid(n_blocks, m_blocks, split_k);
    if (use_m32) {
        fp8_ue8m0_mma_k128_f16_k<2, 1><<<grid, 128, 0, stream>>>(
            x_in, w_tiled, w_e8m0, nullptr, reinterpret_cast<float*>(w_scratch), y_out,
            M, K, N, split_k, add_to_y, 0.0f
        );
    } else {
        fp8_ue8m0_mma_k128_f16_k<1, 1><<<grid, 128, 0, stream>>>(
            x_in, w_tiled, w_e8m0, nullptr, reinterpret_cast<float*>(w_scratch), y_out,
            M, K, N, split_k, add_to_y, 0.0f
        );
    }
    if (split_k > 1) {
        int tot = M * N;
        fp8_splitk_reduce_f16_k<<<(tot + 255) / 256, 256, 0, stream>>>(
            reinterpret_cast<const float*>(w_scratch), nullptr, y_out, tot, split_k, add_to_y, 0.0f
        );
    }
}

void rad_cuda_int4_g32_gemm_f16(
    const half* x_in,
    const uint8_t* w_q4,
    const half* s_q4,
    half* y_out,
    int M,
    int K,
    int N,
    cudaStream_t stream
) {
    dim3 grid((N + 127) / 128, (M + 15) / 16);
    int4_g32_mma_m16_f16_k<<<grid, 256, 0, stream>>>(x_in, w_q4, s_q4, y_out, M, K, N);
}

void rad_cuda_fp4_moe_init_meta(void) {
    if (!g_fp4_moe_meta) {
        cudaMalloc(&g_fp4_moe_meta, 32768 * sizeof(int));
    }
    int dev = 0;
    cudaGetDevice(&dev);
    if (dev < 0 || dev >= 8) dev = 0;
    for (int i = 0; i < 2; ++i) {
        if (g_fp8_cublas[dev][i] == nullptr) {
            cublasCreate(&g_fp8_cublas[dev][i]);
            if (cudaMalloc(&g_fp8_ws[dev][i], 32u * 1024u * 1024u) == cudaSuccess) {
                cublasSetWorkspace(g_fp8_cublas[dev][i], g_fp8_ws[dev][i], 32u * 1024u * 1024u);
            }
        }
    }
}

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
    if (M <= 64 || w_scratch == nullptr) {
        if ((K & 127) == 0 && (N & 31) == 0) {
            int n_blocks = N / 32;
            int use_m32 = (M >= 17);
            int m_blocks = use_m32 ? ((M + 31) / 32) : ((M + 15) / 16);
            int split_k = 1;
            if (w_scratch != nullptr && M <= 32 && n_blocks * m_blocks < 96) {
                int target_ctas = 144;
                int cand = (target_ctas + n_blocks * m_blocks - 1) / (n_blocks * m_blocks);
                int max_sk = K / 128;
                if (cand > max_sk) cand = max_sk;
                if (cand > 8) cand = 8;
                if (cand >= 2 && (size_t)cand * M * N <= 4194304u) split_k = cand;
            }
            dim3 grid(n_blocks, m_blocks, split_k);
            if (use_m32) {
                fp8_ue8m0_mma_k128_f16_k<2, 1><<<grid, 128, 0, stream>>>(
                    x_in, w_e4m3, w_e8m0, nullptr, reinterpret_cast<float*>(w_scratch), y_out,
                    M, K, N, split_k, add_to_y, 0.0f
                );
            } else {
                fp8_ue8m0_mma_k128_f16_k<1, 1><<<grid, 128, 0, stream>>>(
                    x_in, w_e4m3, w_e8m0, nullptr, reinterpret_cast<float*>(w_scratch), y_out,
                    M, K, N, split_k, add_to_y, 0.0f
                );
            }
            if (split_k > 1) {
                int tot = M * N;
                fp8_splitk_reduce_f16_k<<<(tot + 255) / 256, 256, 0, stream>>>(
                    reinterpret_cast<const float*>(w_scratch), nullptr, y_out, tot, split_k, add_to_y, 0.0f
                );
            }
            return;
        }
        int n_blocks = (N + 127) / 128;
        int m_blocks = (M + 15) / 16;
        int split_k = 1;
        if (w_scratch != nullptr && M <= 32) {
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
    if (M >= 128 && (long long)K * (long long)N >= 16777216LL) {
        rad_cuda_dense_gemm_f16(x_in, w_scratch, y_out, M, K, N, add_to_y, stream);
        return;
    }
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
    } else if (M <= 64 || w_scratch == nullptr) {
        if ((K & 127) == 0 && (N & 31) == 0) {
            int n_blocks = N / 32;
            int use_m32 = (M >= 17);
            int m_blocks = use_m32 ? ((M + 31) / 32) : ((M + 15) / 16);
            int split_k = 1;
            if (w_scratch != nullptr && M <= 32 && n_blocks * m_blocks < 96) {
                int cand = (144 + n_blocks * m_blocks - 1) / (n_blocks * m_blocks);
                int max_sk = K / 128;
                if (cand > max_sk) cand = max_sk;
                if (cand > 8) cand = 8;
                if (cand >= 2 && (size_t)cand * M * N <= 4194304u) split_k = cand;
            }
            dim3 grid(n_blocks, m_blocks, split_k);
            if (use_m32) {
                fp8_ue8m0_mma_k128_f16_k<2, 1><<<grid, 128, 0, stream>>>(
                    x_in, w_e4m3, w_e8m0, gate_in, reinterpret_cast<float*>(w_scratch), y_out,
                    M, K, N, split_k, 0, swiglu_limit
                );
            } else {
                fp8_ue8m0_mma_k128_f16_k<1, 1><<<grid, 128, 0, stream>>>(
                    x_in, w_e4m3, w_e8m0, gate_in, reinterpret_cast<float*>(w_scratch), y_out,
                    M, K, N, split_k, 0, swiglu_limit
                );
            }
            if (split_k > 1) {
                int tot = M * N;
                fp8_splitk_reduce_f16_k<<<(tot + 255) / 256, 256, 0, stream>>>(
                    reinterpret_cast<const float*>(w_scratch), gate_in, y_out, tot, split_k, 0, swiglu_limit
                );
            }
        } else {
            int n_blocks = (N + 127) / 128;
            int m_blocks = (M + 15) / 16;
            int split_k = 1;
            if (w_scratch != nullptr && M <= 32) {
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
    if (M <= 64 || w_scratch == nullptr) {
        if ((K & 127) == 0 && (N & 31) == 0) {
            if (M >= 17) {
                dim3 grid(N / 32, (M + 31) / 32, G);
                fp8_ue8m0_group_mma_k128_f16_k<2><<<grid, 128, 0, stream>>>(
                    x_in, w_ptrs_dev, s_ptrs_dev, y_out, M, G, K, N
                );
            } else {
                dim3 grid(N / 32, (M + 15) / 16, G);
                fp8_ue8m0_group_mma_k128_f16_k<1><<<grid, 128, 0, stream>>>(
                    x_in, w_ptrs_dev, s_ptrs_dev, y_out, M, G, K, N
                );
            }
            return;
        }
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
    int pairs = M * top_k;
    if (gate_in == nullptr && pairs >= 2 && pairs <= 4096 && n_local_experts <= 512 && g_fp4_moe_meta != nullptr) {
        int* d_sorted = g_fp4_moe_meta;
        int* d_eids = g_fp4_moe_meta + 4096;
        int* d_offs = g_fp4_moe_meta + 8192;
        int* d_lens = g_fp4_moe_meta + 12288;
        int* d_ng = g_fp4_moe_meta + 16384;
        int max_groups = (pairs < n_local_experts + (pairs / 4) + 1) ? pairs : (n_local_experts + (pairs / 4) + 1);
        fp4_moe_build_groups_k<<<1, 128, 0, stream>>>(
            expert_ids, pairs, expert_start, n_local_experts, 4,
            d_sorted, d_eids, d_offs, d_lens, d_ng
        );
        dim3 grid((N + 3) / 4, max_groups);
        fp4_ue8m0_moe_grouped_f16_k<<<grid, 128, 0, stream>>>(
            x_in, w_ptrs, s_ptrs, y_out,
            d_sorted, d_eids, d_offs, d_lens, d_ng,
            top_k, K, N, x_per_expert
        );
        return;
    }
    dim3 grid((N + 3) / 4, pairs);
    fp4_ue8m0_moe_f16_k<<<grid, 128, 0, stream>>>(
        x_in, w_ptrs, s_ptrs, expert_ids, gate_in, y_out,
        top_k, M, K, N, swiglu_limit, x_per_expert, expert_start, n_local_experts
    );
}

void rad_cuda_fp4_ue8m0_moe_w13_f16(
    const half* x_in,
    const uint8_t* const* w1_ptrs,
    const uint8_t* const* s1_ptrs,
    const uint8_t* const* w3_ptrs,
    const uint8_t* const* s3_ptrs,
    const int* expert_ids,
    half* gate_scratch,
    half* y_out,
    int top_k,
    int M,
    int K,
    int N,
    float swiglu_limit,
    int expert_start,
    int n_local_experts,
    cudaStream_t stream
) {
    int pairs = M * top_k;
    if (pairs >= 2 && pairs <= 4096 && n_local_experts <= 512 && g_fp4_moe_meta != nullptr) {
        int* d_sorted = g_fp4_moe_meta;
        int* d_eids = g_fp4_moe_meta + 4096;
        int* d_offs = g_fp4_moe_meta + 8192;
        int* d_lens = g_fp4_moe_meta + 12288;
        int* d_ng = g_fp4_moe_meta + 16384;
        int max_groups = (pairs < n_local_experts + (pairs / 4) + 1) ? pairs : (n_local_experts + (pairs / 4) + 1);
        fp4_moe_build_groups_k<<<1, 128, 0, stream>>>(
            expert_ids, pairs, expert_start, n_local_experts, 4,
            d_sorted, d_eids, d_offs, d_lens, d_ng
        );
        dim3 grid((N + 3) / 4, max_groups);
        fp4_ue8m0_moe_w13_grouped_f16_k<<<grid, 128, 0, stream>>>(
            x_in, w1_ptrs, s1_ptrs, w3_ptrs, s3_ptrs, y_out,
            d_sorted, d_eids, d_offs, d_lens, d_ng,
            top_k, K, N, swiglu_limit
        );
        return;
    }
    rad_cuda_fp4_ue8m0_moe_f16(x_in, w1_ptrs, s1_ptrs, expert_ids, nullptr, gate_scratch, top_k, M, K, N, swiglu_limit, 0, expert_start, n_local_experts, stream);
    rad_cuda_fp4_ue8m0_moe_f16(x_in, w3_ptrs, s3_ptrs, expert_ids, gate_scratch, y_out, top_k, M, K, N, swiglu_limit, 0, expert_start, n_local_experts, stream);
}

void rad_cuda_fp4_ue8m0_moe_w2_reuse_f16(
    const half* x_in,
    const uint8_t* const* w_ptrs,
    const uint8_t* const* s_ptrs,
    const int* expert_ids,
    half* y_out,
    int top_k,
    int M,
    int K,
    int N,
    int expert_start,
    int n_local_experts,
    cudaStream_t stream
) {
    int pairs = M * top_k;
    if (pairs >= 2 && pairs <= 4096 && n_local_experts <= 512 && g_fp4_moe_meta != nullptr) {
        int* d_sorted = g_fp4_moe_meta;
        int* d_eids = g_fp4_moe_meta + 4096;
        int* d_offs = g_fp4_moe_meta + 8192;
        int* d_lens = g_fp4_moe_meta + 12288;
        int* d_ng = g_fp4_moe_meta + 16384;
        int max_groups = (pairs < n_local_experts + (pairs / 4) + 1) ? pairs : (n_local_experts + (pairs / 4) + 1);
        dim3 grid((N + 3) / 4, max_groups);
        fp4_ue8m0_moe_grouped_f16_k<<<grid, 128, 0, stream>>>(
            x_in, w_ptrs, s_ptrs, y_out,
            d_sorted, d_eids, d_offs, d_lens, d_ng,
            top_k, K, N, 1
        );
        return;
    }
    rad_cuda_fp4_ue8m0_moe_f16(x_in, w_ptrs, s_ptrs, expert_ids, nullptr, y_out, top_k, M, K, N, 0.0f, 1, expert_start, n_local_experts, stream);
}

}
