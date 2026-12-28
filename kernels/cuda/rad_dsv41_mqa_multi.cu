#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <stdint.h>
#include <math.h>
#include <cstdlib>
#include <mutex>

__device__ __forceinline__ void mm_mma_m16n8k16_f16_acc(
    uint32_t& d0, uint32_t& d1,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1
) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16 "
        "{%0, %1}, {%2, %3, %4, %5}, {%6, %7}, {%0, %1};"
        : "+r"(d0), "+r"(d1)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1)
    );
}

__device__ __forceinline__ void mm_mma_m16n8k16_f16_zero(
    uint32_t& d0, uint32_t& d1,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1
) {
    uint32_t z = 0u;
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16 "
        "{%0, %1}, {%2, %3, %4, %5}, {%6, %7}, {%8, %9};"
        : "=r"(d0), "=r"(d1)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1), "r"(z), "r"(z)
    );
}

__device__ __forceinline__ uint32_t mm_scale_h2_u32(uint32_t h2_u32, float scale) {
    float2 f = __half22float2(*reinterpret_cast<const half2*>(&h2_u32));
    half2 h = __float22half2_rn(make_float2(f.x * scale, f.y * scale));
    return *reinterpret_cast<const uint32_t*>(&h);
}

__device__ __forceinline__ int mm_ring_mod(int x, int raw_ring, int rmask, bool pow2) {
    if (pow2) return x & rmask;
    if (raw_ring == 4352) {
        uint32_t u = (uint32_t)x;
        uint32_t q = __umulhi(u >> 8, 0xF0F0F0F1u) >> 4;
        return (int)(u - q * 4352u);
    }
    return x % raw_ring;
}

__device__ __forceinline__ void mm_cp_async16(void* smem_dst, const void* gmem_src, bool valid) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    uint32_t s_addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_dst));
    int src_sz = valid ? 16 : 0;
    asm volatile("cp.async.ca.shared.global [%0], [%1], 16, %2;\n" :: "r"(s_addr), "l"(gmem_src), "r"(src_sz));
#else
    *reinterpret_cast<uint4*>(smem_dst) = valid ? __ldg(reinterpret_cast<const uint4*>(gmem_src)) : make_uint4(0u, 0u, 0u, 0u);
#endif
}

__device__ __forceinline__ void mm_cp_async_commit() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile("cp.async.commit_group;\n");
#endif
}

__device__ __forceinline__ void mm_cp_async_wait0() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile("cp.async.wait_group 0;\n");
#endif
}

static __device__ __constant__ double c_mm_rope_raw_10k[32] = {
    1.00000000000000000e+00, 7.49894209332455874e-01, 5.62341325190349073e-01, 4.21696503428582226e-01,
    3.16227766016837941e-01, 2.37137370566165517e-01, 1.77827941003892293e-01, 1.33352143216332403e-01,
    1.00000000000000006e-01, 7.49894209332455791e-02, 5.62341325190349114e-02, 4.21696503428582239e-02,
    3.16227766016837913e-02, 2.37137370566165538e-02, 1.77827941003892293e-02, 1.33352143216332406e-02,
    1.00000000000000002e-02, 7.49894209332455791e-03, 5.62341325190349097e-03, 4.21696503428582292e-03,
    3.16227766016837939e-03, 2.37137370566165538e-03, 1.77827941003892275e-03, 1.33352143216332406e-03,
    1.00000000000000002e-03, 7.49894209332455856e-04, 5.62341325190349097e-04, 4.21696503428582237e-04,
    3.16227766016837939e-04, 2.37137370566165538e-04, 1.77827941003892270e-04, 1.33352143216332395e-04
};

static __device__ __constant__ double c_mm_rope_raw_160k[32] = {
    1.00000000000000000e+00, 6.87656021933632067e-01, 4.72870804501587916e-01, 3.25172456312118163e-01,
    2.23606797749978964e-01, 1.53764561018068763e-01, 1.05737126344056409e-01, 7.27107716724476882e-02,
    5.00000000000000028e-02, 3.43828010966816047e-02, 2.36435402250793937e-02, 1.62586228156059096e-02,
    1.11803398874989485e-02, 7.68822805090343866e-03, 5.28685631720282080e-03, 3.63553858362238415e-03,
    2.50000000000000005e-03, 1.71914005483408028e-03, 1.18217701125396973e-03, 8.12931140780295434e-04,
    5.59016994374947470e-04, 3.84411402545171922e-04, 2.64342815860141040e-04, 1.81776929181119202e-04,
    1.25000000000000003e-04, 8.59570027417040167e-05, 5.91088505626984905e-05, 4.06465570390147717e-05,
    2.79508497187473722e-05, 1.92205701272585975e-05, 1.32171407930070517e-05, 9.08884645905596112e-06
};

static __device__ __constant__ double c_mm_rope_yarn_10k[32] = {
    1.00000000000000000e+00, 7.49894209332455874e-01, 5.62341325190349073e-01, 4.21696503428582226e-01,
    3.16227766016837941e-01, 2.37137370566165517e-01, 1.77827941003892293e-01, 1.33352143216332403e-01,
    1.00000000000000006e-01, 7.49894209332455791e-02, 5.62341325190349114e-02, 4.21696503428582239e-02,
    3.16227766016837913e-02, 2.37137370566165538e-02, 1.77827941003892293e-02, 1.33352143216332406e-02,
    1.00000000000000002e-02, 7.49894209332455791e-03, 5.62341325190349097e-03, 4.21696503428582292e-03,
    3.16227766016837939e-03, 2.20036117881105501e-03, 1.52179680282177039e-03, 1.04501919924337408e-03,
    7.11538461538461478e-04, 4.79499662698156914e-04, 3.19020559482986515e-04, 2.08820864678576783e-04,
    1.33788670237892964e-04, 8.32260964006254167e-05, 4.95866373953161025e-05, 2.75679911456841033e-05
};

static __device__ __constant__ double c_mm_rope_yarn_160k[32] = {
    1.00000000000000000e+00, 6.87656021933632067e-01, 4.72870804501587916e-01, 3.25172456312118163e-01,
    2.23606797749978964e-01, 1.53764561018068763e-01, 1.05737126344056409e-01, 7.27107716724476882e-02,
    5.00000000000000028e-02, 3.43828010966816047e-02, 2.36435402250793937e-02, 1.62586228156059096e-02,
    1.11803398874989485e-02, 7.68822805090343866e-03, 5.28685631720282080e-03, 3.63553858362238415e-03,
    2.26562500000000028e-03, 1.39680129455269021e-03, 8.49689726838790695e-04, 5.08081962987684673e-04,
    2.96977778261690850e-04, 1.68179988613512740e-04, 9.08678429519234961e-05, 4.54442322952797938e-05,
    1.95312499999999970e-05, 5.37231267135650104e-06, 3.69430316016865566e-06, 2.54040981493842323e-06,
    1.74692810742171076e-06, 1.20128563295366234e-06, 8.26071299562940729e-07, 5.68052903690997570e-07
};

__device__ __forceinline__ float mm_yarn_angle(int pos, int ri, int rope_dim, float theta, int orig_len) {
    double freq;
    if (rope_dim == 64 && (unsigned)ri < 32u && (orig_len == 65536 || orig_len <= 0) && (theta == 160000.0f || theta == 10000.0f)) {
        if (orig_len == 65536) {
            freq = (theta == 160000.0f) ? c_mm_rope_yarn_160k[ri] : c_mm_rope_yarn_10k[ri];
        } else {
            freq = (theta == 160000.0f) ? c_mm_rope_raw_160k[ri] : c_mm_rope_raw_10k[ri];
        }
    } else {
        double d_theta = (double)theta;
        double d_rdim = (double)rope_dim;
        freq = pow(d_theta, -(double)(2 * ri) / d_rdim);
        if (orig_len > 0) {
            constexpr double two_pi = 6.28318530717958647692;
            double orig_ctx = (double)orig_len;
            double inv_2logt = 0.5 / log(d_theta);
            double low = fmax(floor(d_rdim * log(orig_ctx / (32.0 * two_pi)) * inv_2logt), 0.0);
            double high = fmin(ceil(d_rdim * log(orig_ctx / two_pi) * inv_2logt), (double)(rope_dim - 1));
            double ramp = fmin(fmax(((double)ri - low) / fmax(high - low, 0.001), 0.0), 1.0);
            freq = (freq / 16.0) * ramp + freq * (1.0 - ramp);
        }
    }
    double ang = (double)pos * freq;
    ang -= rint(ang * 0.15915494309189533577) * 6.28318530717958647692;
    return (float)ang;
}

static constexpr int MM_SPLIT_CAP = 8192;
__device__ half g_mm_split_o[MM_SPLIT_CAP * 512];
__device__ float g_mm_split_ml[MM_SPLIT_CAP * 2];

template <int NH_BLK, bool SPARSE = false>
__global__ __launch_bounds__((NH_BLK == 4) ? 512 : 256, (NH_BLK == 4) ? 1 : 2)
void mqa_flash_mma_causal_multi_f16_k(
    const half* __restrict__ q,
    const half* __restrict__ k_cache,
    const half* __restrict__ comp_kv,
    const int* __restrict__ topk_idx,
    const float* __restrict__ attn_sink,
    half* __restrict__ out,
    int n_heads,
    const int* __restrict__ d_slot_base,
    const int* __restrict__ d_pos,
    int slot_ctx,
    int raw_ring,
    int sliding_window,
    int comp_ratio,
    int topk,
    float scale,
    int rope_dim,
    float rope_theta,
    int rope_orig
) {
    constexpr int N_WARPS = (NH_BLK == 4) ? 16 : 8;
    constexpr int N_THREADS = N_WARPS * 32;
    constexpr int WPG = N_WARPS / NH_BLK;
    constexpr int D_PER_WARP = 512 / WPG;
    constexpr int K_STEPS = D_PER_WARP / 16;
    constexpr int N_CHUNKS = K_STEPS / 4;
    constexpr int N_BLKS = D_PER_WARP / 8;
    constexpr int DT_ITERS = N_BLKS / 2;
    constexpr int ROW_STEP = N_THREADS >> 6;
    constexpr int KV_ITERS = 16 / ROW_STEP;

    int h0 = blockIdx.x * (16 * NH_BLK);
    int mr = blockIdx.y;
    int t = threadIdx.x;
    int warp = t >> 5;
    int lane = t & 31;
    int group_id = lane >> 2;
    int tid = lane & 3;
    int hg = (NH_BLK > 1) ? (warp >> 2) : 0;
    int kw = (NH_BLK > 1) ? (warp & 3) : warp;
    int k_base = kw * D_PER_WARP;
    int sp_off = hg * WPG;

    __shared__ alignas(16) half s_kv[2][16][520];
    __shared__ alignas(16) float s_sp_static[(NH_BLK <= 2) ? (N_WARPS * 256) : 1];
    __shared__ float s_rc[64];
    __shared__ float s_rs[64];
    __shared__ int s_meta[4];
    extern __shared__ float s_sp_dyn[];
    float* const s_sp_base = (NH_BLK <= 2) ? s_sp_static : s_sp_dyn;
    auto s_sp = reinterpret_cast<float (*)[16][16]>(s_sp_base);

    {
        int base = d_slot_base[mr];
        int pos = d_pos[mr];
        int seq_len = pos + 1;
        if (seq_len > slot_ctx) seq_len = slot_ctx;
        int p_start = (sliding_window > 0 && seq_len > sliding_window) ? (seq_len - sliding_window) : 0;
        if (t == 0) {
            s_meta[0] = base;
            s_meta[1] = seq_len;
            s_meta[2] = p_start;
        }
        const int half_r = (rope_dim > 0) ? (rope_dim >> 1) : 0;
        if (half_r > 0 && half_r <= 64) {
            for (int ri = t; ri < half_r; ri += N_THREADS) {
                float ang = mm_yarn_angle(pos, ri, rope_dim, rope_theta, rope_orig);
                float sn, cs;
                sincosf(ang, &sn, &cs);
                s_rc[ri] = cs;
                s_rs[ri] = sn;
            }
        }
    }
    __syncthreads();

    uint32_t qa0[K_STEPS], qa1[K_STEPS], qa2[K_STEPS], qa3[K_STEPS];
    {
        const half* qr0 = q + ((size_t)mr * n_heads + h0 + hg * 16 + group_id) * 512 + k_base;
        const half* qr1 = q + ((size_t)mr * n_heads + h0 + hg * 16 + group_id + 8) * 512 + k_base;
        #pragma unroll
        for (int ks = 0; ks < K_STEPS; ++ks) {
            int c0 = ks * 16 + tid * 2;
            qa0[ks] = mm_scale_h2_u32(__ldg(reinterpret_cast<const uint32_t*>(qr0 + c0)), scale);
            qa1[ks] = mm_scale_h2_u32(__ldg(reinterpret_cast<const uint32_t*>(qr1 + c0)), scale);
            qa2[ks] = mm_scale_h2_u32(__ldg(reinterpret_cast<const uint32_t*>(qr0 + c0 + 8)), scale);
            qa3[ks] = mm_scale_h2_u32(__ldg(reinterpret_cast<const uint32_t*>(qr1 + c0 + 8)), scale);
        }
    }
    float m_pack = attn_sink ? __ldg(attn_sink + h0 + hg * 16 + group_id + ((tid & 1) << 3)) : -1e30f;
    float l_pack = attn_sink ? 1.0f : 0.0f;

    float o0[N_BLKS], o1[N_BLKS], o2[N_BLKS], o3[N_BLKS];
    #pragma unroll
    for (int nb = 0; nb < N_BLKS; ++nb) {
        o0[nb] = 0.0f; o1[nb] = 0.0f; o2[nb] = 0.0f; o3[nb] = 0.0f;
    }

    auto process_tile = [&](int buf, uint32_t valid_mask, bool has_next) {
        float2 s0_01 = make_float2(0.0f, 0.0f);
        float2 s0_23 = make_float2(0.0f, 0.0f);
        float2 s1_01 = make_float2(0.0f, 0.0f);
        float2 s1_23 = make_float2(0.0f, 0.0f);
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 750
        int kr = (lane & 7) + ((lane >> 4) << 3);
        int kc_o = ((lane >> 3) & 1) << 3;
        uint32_t kb_base = static_cast<uint32_t>(__cvta_generic_to_shared(&s_kv[buf][kr][k_base + kc_o]));
#endif
        #pragma unroll
        for (int ch = 0; ch < N_CHUNKS; ++ch) {
            uint32_t c00, c01, c10, c11;
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                int ks = ch * 4 + j;
                uint32_t b00, b01, b10, b11;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 750
                uint32_t kb_addr = kb_base + (uint32_t)(ks * 32);
                asm volatile(
                    "ldmatrix.sync.aligned.x4.m8n8.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                    : "=r"(b00), "=r"(b01), "=r"(b10), "=r"(b11)
                    : "r"(kb_addr)
                );
#else
                int ko0 = k_base + ks * 16 + tid * 2;
                int ko1 = ko0 + 8;
                b00 = *reinterpret_cast<const uint32_t*>(&s_kv[buf][group_id][ko0]);
                b01 = *reinterpret_cast<const uint32_t*>(&s_kv[buf][group_id][ko1]);
                b10 = *reinterpret_cast<const uint32_t*>(&s_kv[buf][group_id + 8][ko0]);
                b11 = *reinterpret_cast<const uint32_t*>(&s_kv[buf][group_id + 8][ko1]);
#endif
                if (j == 0) {
                    mm_mma_m16n8k16_f16_zero(c00, c01, qa0[ks], qa1[ks], qa2[ks], qa3[ks], b00, b01);
                    mm_mma_m16n8k16_f16_zero(c10, c11, qa0[ks], qa1[ks], qa2[ks], qa3[ks], b10, b11);
                } else {
                    mm_mma_m16n8k16_f16_acc(c00, c01, qa0[ks], qa1[ks], qa2[ks], qa3[ks], b00, b01);
                    mm_mma_m16n8k16_f16_acc(c10, c11, qa0[ks], qa1[ks], qa2[ks], qa3[ks], b10, b11);
                }
            }
            float2 t0_01 = __half22float2(*reinterpret_cast<const half2*>(&c00));
            float2 t0_23 = __half22float2(*reinterpret_cast<const half2*>(&c01));
            float2 t1_01 = __half22float2(*reinterpret_cast<const half2*>(&c10));
            float2 t1_23 = __half22float2(*reinterpret_cast<const half2*>(&c11));
            if (ch == 0) {
                s0_01 = t0_01; s0_23 = t0_23; s1_01 = t1_01; s1_23 = t1_23;
            } else {
                s0_01.x += t0_01.x; s0_01.y += t0_01.y;
                s0_23.x += t0_23.x; s0_23.y += t0_23.y;
                s1_01.x += t1_01.x; s1_01.y += t1_01.y;
                s1_23.x += t1_23.x; s1_23.y += t1_23.y;
            }
        }
        int c2_lo = tid ^ ((group_id & 2) << 1);
        int c2_hi = c2_lo ^ 4;
        reinterpret_cast<float2*>(&s_sp[warp][group_id][0])[c2_lo] = s0_01;
        reinterpret_cast<float2*>(&s_sp[warp][group_id + 8][0])[c2_lo] = s0_23;
        reinterpret_cast<float2*>(&s_sp[warp][group_id][0])[c2_hi] = s1_01;
        reinterpret_cast<float2*>(&s_sp[warp][group_id + 8][0])[c2_hi] = s1_23;
        __syncthreads();

        int col0 = tid * 2;
        uint32_t m_lo = (valid_mask >> col0) & 3u;
        uint32_t m_hi = (valid_mask >> (col0 + 8)) & 3u;

        float2 r0_lo = make_float2(0.0f, 0.0f);
        float2 r0_hi = make_float2(0.0f, 0.0f);
        #pragma unroll
        for (int w = 0; w < WPG; ++w) {
            float2 a = reinterpret_cast<const float2*>(&s_sp[sp_off + w][group_id][0])[c2_lo];
            float2 b = reinterpret_cast<const float2*>(&s_sp[sp_off + w][group_id][0])[c2_hi];
            r0_lo.x += a.x; r0_lo.y += a.y;
            r0_hi.x += b.x; r0_hi.y += b.y;
        }
        float sc00 = (m_lo & 1u) ? r0_lo.x : -1e30f;
        float sc01 = (m_lo & 2u) ? r0_lo.y : -1e30f;
        float sc02 = (m_hi & 1u) ? r0_hi.x : -1e30f;
        float sc03 = (m_hi & 2u) ? r0_hi.y : -1e30f;
        float rmax0 = fmaxf(fmaxf(sc00, sc01), fmaxf(sc02, sc03));
        rmax0 = fmaxf(rmax0, __shfl_xor_sync(0xFFFFFFFFu, rmax0, 1));
        rmax0 = fmaxf(rmax0, __shfl_xor_sync(0xFFFFFFFFu, rmax0, 2));
        float m0_cur = __shfl_sync(0xFFFFFFFFu, m_pack, group_id << 2);
        float new_m0 = fmaxf(m0_cur, rmax0);
        float a0_sc = (new_m0 > m0_cur) ? exp2f((m0_cur - new_m0) * 1.44269504f) : 1.0f;
        float p00 = (m_lo & 1u) ? exp2f((sc00 - new_m0) * 1.44269504f) : 0.0f;
        float p01 = (m_lo & 2u) ? exp2f((sc01 - new_m0) * 1.44269504f) : 0.0f;
        float p02 = (m_hi & 1u) ? exp2f((sc02 - new_m0) * 1.44269504f) : 0.0f;
        float p03 = (m_hi & 2u) ? exp2f((sc03 - new_m0) * 1.44269504f) : 0.0f;
        float rsum0 = (p00 + p01) + (p02 + p03);
        rsum0 += __shfl_xor_sync(0xFFFFFFFFu, rsum0, 1);
        rsum0 += __shfl_xor_sync(0xFFFFFFFFu, rsum0, 2);
        if ((tid & 1) == 0) {
            l_pack = fmaf(l_pack, a0_sc, rsum0);
            m_pack = new_m0;
        }
        half2 hp0 = __float22half2_rn(make_float2(p00, p01));
        half2 hp2 = __float22half2_rn(make_float2(p02, p03));
        uint32_t pa0 = *reinterpret_cast<const uint32_t*>(&hp0);
        uint32_t pa2 = *reinterpret_cast<const uint32_t*>(&hp2);

        float2 r1_lo = make_float2(0.0f, 0.0f);
        float2 r1_hi = make_float2(0.0f, 0.0f);
        #pragma unroll
        for (int w = 0; w < WPG; ++w) {
            float2 a = reinterpret_cast<const float2*>(&s_sp[sp_off + w][group_id + 8][0])[c2_lo];
            float2 b = reinterpret_cast<const float2*>(&s_sp[sp_off + w][group_id + 8][0])[c2_hi];
            r1_lo.x += a.x; r1_lo.y += a.y;
            r1_hi.x += b.x; r1_hi.y += b.y;
        }
        float sc10 = (m_lo & 1u) ? r1_lo.x : -1e30f;
        float sc11 = (m_lo & 2u) ? r1_lo.y : -1e30f;
        float sc12 = (m_hi & 1u) ? r1_hi.x : -1e30f;
        float sc13 = (m_hi & 2u) ? r1_hi.y : -1e30f;
        float rmax1 = fmaxf(fmaxf(sc10, sc11), fmaxf(sc12, sc13));
        rmax1 = fmaxf(rmax1, __shfl_xor_sync(0xFFFFFFFFu, rmax1, 1));
        rmax1 = fmaxf(rmax1, __shfl_xor_sync(0xFFFFFFFFu, rmax1, 2));
        float m1_cur = __shfl_sync(0xFFFFFFFFu, m_pack, (group_id << 2) | 1);
        float new_m1 = fmaxf(m1_cur, rmax1);
        float a1_sc = (new_m1 > m1_cur) ? exp2f((m1_cur - new_m1) * 1.44269504f) : 1.0f;
        float p10 = (m_lo & 1u) ? exp2f((sc10 - new_m1) * 1.44269504f) : 0.0f;
        float p11 = (m_lo & 2u) ? exp2f((sc11 - new_m1) * 1.44269504f) : 0.0f;
        float p12 = (m_hi & 1u) ? exp2f((sc12 - new_m1) * 1.44269504f) : 0.0f;
        float p13 = (m_hi & 2u) ? exp2f((sc13 - new_m1) * 1.44269504f) : 0.0f;
        float rsum1 = (p10 + p11) + (p12 + p13);
        rsum1 += __shfl_xor_sync(0xFFFFFFFFu, rsum1, 1);
        rsum1 += __shfl_xor_sync(0xFFFFFFFFu, rsum1, 2);
        if ((tid & 1) == 1) {
            l_pack = fmaf(l_pack, a1_sc, rsum1);
            m_pack = new_m1;
        }
        half2 hp1 = __float22half2_rn(make_float2(p10, p11));
        half2 hp3 = __float22half2_rn(make_float2(p12, p13));
        uint32_t pa1 = *reinterpret_cast<const uint32_t*>(&hp1);
        uint32_t pa3 = *reinterpret_cast<const uint32_t*>(&hp3);

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 750
        int vr = lane & 15;
        int v_sub = lane >> 4;
        uint32_t va_base = static_cast<uint32_t>(__cvta_generic_to_shared(&s_kv[buf][vr][k_base + v_sub * 8]));
        #pragma unroll
        for (int dt = 0; dt < DT_ITERS; ++dt) {
            uint32_t v00, v10, v01, v11;
            asm volatile(
                "ldmatrix.sync.aligned.x4.trans.m8n8.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                : "=r"(v00), "=r"(v10), "=r"(v01), "=r"(v11)
                : "r"(va_base + (uint32_t)(dt * 32))
            );
            int j0 = dt * 2;
            uint32_t d0, d1;
            mm_mma_m16n8k16_f16_zero(d0, d1, pa0, pa1, pa2, pa3, v00, v10);
            float2 f01 = __half22float2(*reinterpret_cast<const half2*>(&d0));
            float2 f23 = __half22float2(*reinterpret_cast<const half2*>(&d1));
            o0[j0] = fmaf(o0[j0], a0_sc, f01.x);
            o1[j0] = fmaf(o1[j0], a0_sc, f01.y);
            o2[j0] = fmaf(o2[j0], a1_sc, f23.x);
            o3[j0] = fmaf(o3[j0], a1_sc, f23.y);
            mm_mma_m16n8k16_f16_zero(d0, d1, pa0, pa1, pa2, pa3, v01, v11);
            f01 = __half22float2(*reinterpret_cast<const half2*>(&d0));
            f23 = __half22float2(*reinterpret_cast<const half2*>(&d1));
            o0[j0 + 1] = fmaf(o0[j0 + 1], a0_sc, f01.x);
            o1[j0 + 1] = fmaf(o1[j0 + 1], a0_sc, f01.y);
            o2[j0 + 1] = fmaf(o2[j0 + 1], a1_sc, f23.x);
            o3[j0 + 1] = fmaf(o3[j0 + 1], a1_sc, f23.y);
        }
#else
        #pragma unroll
        for (int nb = 0; nb < N_BLKS; ++nb) {
            int col = k_base + nb * 8 + group_id;
            half2 vb0 = __halves2half2(s_kv[buf][tid * 2][col], s_kv[buf][tid * 2 + 1][col]);
            half2 vb1 = __halves2half2(s_kv[buf][tid * 2 + 8][col], s_kv[buf][tid * 2 + 9][col]);
            uint32_t b0 = *reinterpret_cast<uint32_t*>(&vb0);
            uint32_t b1 = *reinterpret_cast<uint32_t*>(&vb1);
            uint32_t d0, d1;
            mm_mma_m16n8k16_f16_zero(d0, d1, pa0, pa1, pa2, pa3, b0, b1);
            float2 f01 = __half22float2(*reinterpret_cast<const half2*>(&d0));
            float2 f23 = __half22float2(*reinterpret_cast<const half2*>(&d1));
            o0[nb] = fmaf(o0[nb], a0_sc, f01.x);
            o1[nb] = fmaf(o1[nb], a0_sc, f01.y);
            o2[nb] = fmaf(o2[nb], a1_sc, f23.x);
            o3[nb] = fmaf(o3[nb], a1_sc, f23.y);
        }
#endif
        if (has_next) mm_cp_async_wait0();
        __syncthreads();
    };

    if (s_meta[2] < s_meta[1]) {
        int base = s_meta[0];
        int seq_len = s_meta[1];
        int p_start = s_meta[2];
        int raw_base = (raw_ring == slot_ctx) ? base : ((base / slot_ctx) * raw_ring);
        const half* kc = k_cache + (size_t)raw_base * 512;
        int rmask = raw_ring - 1;
        bool pow2 = (raw_ring & rmask) == 0;
        auto issue_raw = [&](int dst_buf, int p_base) {
            int tlen = seq_len - p_base;
            if (tlen > 16) tlen = 16;
            int base_slot = (!pow2 && raw_ring >= 16) ? mm_ring_mod(p_base, raw_ring, rmask, false) : 0;
            int tt = threadIdx.x;
            asm volatile("" : "+r"(tt));
            int r0 = tt >> 6;
            int c8 = tt & 63;
            #pragma unroll 1
            for (int k = 0; k < KV_ITERS; ++k) {
                int r = r0 + k * ROW_STEP;
                bool ok = (r < tlen);
                int slot = 0;
                if (ok) {
                    if (pow2) {
                        slot = (p_base + r) & rmask;
                    } else if (raw_ring >= 16) {
                        slot = base_slot + r;
                        if (slot >= raw_ring) slot -= raw_ring;
                    } else {
                        slot = (p_base + r) % raw_ring;
                    }
                }
                mm_cp_async16(&s_kv[dst_buf][r][c8 * 8], kc + (size_t)slot * 512 + c8 * 8, ok);
            }
            mm_cp_async_commit();
        };
        int buf = 0;
        issue_raw(0, p_start);
        mm_cp_async_wait0();
        __syncthreads();
        for (int p0 = p_start; p0 < seq_len; p0 += 16) {
            int tile_len = seq_len - p0;
            if (tile_len > 16) tile_len = 16;
            bool has_next = (p0 + 16 < seq_len);
            if (has_next) issue_raw(buf ^ 1, p0 + 16);
            process_tile(buf, (tile_len == 16) ? 0xFFFFu : ((1u << tile_len) - 1u), has_next);
            if (has_next) buf ^= 1;
        }
    }

    if (comp_kv && comp_ratio > 0) {
        int base = s_meta[0];
        int seq_len = s_meta[1];
        int c_end = seq_len / comp_ratio;
        if (c_end > 0) {
            const half* ck = comp_kv + (size_t)(base / comp_ratio) * 512;
            bool do_sparse = false;
            if constexpr (SPARSE) {
                if (topk_idx && topk > 0 && c_end > topk) {
                    do_sparse = (__ldg(topk_idx + (size_t)mr * topk) != -2);
                }
            }
            if constexpr (SPARSE) {
                if (do_sparse) {
                    const int* row_idx = topk_idx + (size_t)mr * topk;
                    auto issue_sparse = [&](int dst_buf, int j_base) -> uint32_t {
                        int tt = threadIdx.x;
                        asm volatile("" : "+r"(tt));
                        int tl = tt & 31;
                        bool ok_l = (tl < 16) && (j_base + tl < topk);
                        int ci_l = ok_l ? __ldg(row_idx + j_base + tl) : -1;
                        int ci_v = (ok_l && (unsigned)ci_l < (unsigned)c_end) ? ci_l : -1;
                        uint32_t vm = __ballot_sync(0xFFFFFFFFu, ci_v >= 0);
                        if (vm != 0u) {
                            int r0 = tt >> 6;
                            int c8 = tt & 63;
                            #pragma unroll 1
                            for (int k = 0; k < KV_ITERS; ++k) {
                                int r = r0 + k * ROW_STEP;
                                int ci = __shfl_sync(0xFFFFFFFFu, ci_v, r);
                                mm_cp_async16(&s_kv[dst_buf][r][c8 * 8], ck + (size_t)(ci >= 0 ? ci : 0) * 512 + c8 * 8, ci >= 0);
                            }
                        }
                        mm_cp_async_commit();
                        return vm;
                    };
                    int buf = 0;
                    uint32_t cur_vm = issue_sparse(0, 0);
                    mm_cp_async_wait0();
                    __syncthreads();
                    for (int j0 = 0; j0 < topk; j0 += 16) {
                        bool has_next = (j0 + 16 < topk);
                        uint32_t next_vm = has_next ? issue_sparse(buf ^ 1, j0 + 16) : 0u;
                        if (cur_vm != 0u) {
                            process_tile(buf, cur_vm, has_next);
                        } else if (has_next) {
                            mm_cp_async_wait0();
                            __syncthreads();
                        }
                        if (has_next) buf ^= 1;
                        cur_vm = next_vm;
                    }
                }
            }
            if (!do_sparse) {
                auto issue_comp = [&](int dst_buf, int c_base) {
                    int tlen = c_end - c_base;
                    if (tlen > 16) tlen = 16;
                    int tt = threadIdx.x;
                    asm volatile("" : "+r"(tt));
                    int r0 = tt >> 6;
                    int c8 = tt & 63;
                    #pragma unroll 1
                    for (int k = 0; k < KV_ITERS; ++k) {
                        int r = r0 + k * ROW_STEP;
                        bool ok = (r < tlen);
                        int ci = ok ? (c_base + r) : 0;
                        mm_cp_async16(&s_kv[dst_buf][r][c8 * 8], ck + (size_t)ci * 512 + c8 * 8, ok);
                    }
                    mm_cp_async_commit();
                };
                int buf = 0;
                issue_comp(0, 0);
                mm_cp_async_wait0();
                __syncthreads();
                for (int c0 = 0; c0 < c_end; c0 += 16) {
                    int tile_len = c_end - c0;
                    if (tile_len > 16) tile_len = 16;
                    bool has_next = (c0 + 16 < c_end);
                    if (has_next) issue_comp(buf ^ 1, c0 + 16);
                    process_tile(buf, (tile_len == 16) ? 0xFFFFu : ((1u << tile_len) - 1u), has_next);
                    if (has_next) buf ^= 1;
                }
            }
        }
    }

    int rdim = rope_dim;
    asm volatile("" : "+r"(rdim));
    int rope_off = 512 - rdim;
    int ep_t = threadIdx.x;
    asm volatile("" : "+r"(ep_t));
    int ep_warp = ep_t >> 5;
    int ep_lane = ep_t & 31;
    int ep_gid = ep_lane >> 2;
    int ep_tid = ep_lane & 3;
    int ep_hg = (NH_BLK > 1) ? (ep_warp >> 2) : 0;
    int ep_kw = (NH_BLK > 1) ? (ep_warp & 3) : ep_warp;
    int ep_k_base = ep_kw * D_PER_WARP;
    int ep_h0 = blockIdx.x * (16 * NH_BLK);
    int ep_mr = blockIdx.y;
    asm volatile("" : "+r"(ep_h0), "+r"(ep_mr));
    bool in_rope = (rdim > 0 && rdim <= 128 && ep_k_base + D_PER_WARP > rope_off);
    float inv0 = 1.0f / fmaxf(__shfl_sync(0xFFFFFFFFu, l_pack, ep_gid << 2), 1e-20f);
    float inv1 = 1.0f / fmaxf(__shfl_sync(0xFFFFFFFFu, l_pack, (ep_gid << 2) | 1), 1e-20f);
    half* oh0 = out + ((size_t)ep_mr * n_heads + ep_h0 + ep_hg * 16 + ep_gid) * 512 + ep_k_base;
    half* oh1 = out + ((size_t)ep_mr * n_heads + ep_h0 + ep_hg * 16 + ep_gid + 8) * 512 + ep_k_base;
    #pragma unroll
    for (int nb = 0; nb < N_BLKS; ++nb) {
        int c0 = nb * 8 + ep_tid * 2;
        float v0 = o0[nb] * inv0;
        float v1 = o1[nb] * inv0;
        float v2 = o2[nb] * inv1;
        float v3 = o3[nb] * inv1;
        if (in_rope) {
            int col_abs = ep_k_base + c0;
            if (col_abs >= rope_off) {
                int ri = (col_abs - rope_off) >> 1;
                float cs = s_rc[ri];
                float sn = -s_rs[ri];
                float r0 = v0 * cs - v1 * sn, r1 = v0 * sn + v1 * cs;
                float r2 = v2 * cs - v3 * sn, r3 = v2 * sn + v3 * cs;
                v0 = r0; v1 = r1; v2 = r2; v3 = r3;
            }
        }
        *reinterpret_cast<half2*>(oh0 + c0) = __float22half2_rn(make_float2(v0, v1));
        *reinterpret_cast<half2*>(oh1 + c0) = __float22half2_rn(make_float2(v2, v3));
    }
}

template <int NH_BLK>
__global__ __launch_bounds__((NH_BLK == 4) ? 512 : 256, (NH_BLK == 4) ? 1 : 2)
void mqa_flash_mma_dspark_multi_f16_k(
    const half* __restrict__ q,
    const half* __restrict__ k_cache,
    const half* __restrict__ kv_blk,
    const float* __restrict__ attn_sink,
    half* __restrict__ out,
    int n_heads,
    int blk,
    const int* __restrict__ d_slot_base,
    const int* __restrict__ d_pos0,
    int slot_ctx,
    int raw_ring,
    int sliding_window,
    float scale,
    int rope_dim,
    float rope_theta,
    int rope_shift
) {
    constexpr int N_WARPS = (NH_BLK == 4) ? 16 : 8;
    constexpr int N_THREADS = N_WARPS * 32;
    constexpr int WPG = N_WARPS / NH_BLK;
    constexpr int D_PER_WARP = 512 / WPG;
    constexpr int K_STEPS = D_PER_WARP / 16;
    constexpr int N_CHUNKS = K_STEPS / 4;
    constexpr int N_BLKS = D_PER_WARP / 8;
    constexpr int DT_ITERS = N_BLKS / 2;
    constexpr int ROW_STEP = N_THREADS >> 6;
    constexpr int KV_ITERS = 16 / ROW_STEP;

    int h0 = blockIdx.x * (16 * NH_BLK);
    int mr = blockIdx.y;
    int u = mr / blk;
    int t = threadIdx.x;
    int warp = t >> 5;
    int lane = t & 31;
    int group_id = lane >> 2;
    int tid = lane & 3;
    int hg = (NH_BLK > 1) ? (warp >> 2) : 0;
    int kw = (NH_BLK > 1) ? (warp & 3) : warp;
    int k_base = kw * D_PER_WARP;
    int sp_off = hg * WPG;

    __shared__ alignas(16) half s_kv[2][16][520];
    __shared__ alignas(16) float s_sp_static[(NH_BLK <= 2) ? (N_WARPS * 256) : 1];
    __shared__ float s_rc[64];
    __shared__ float s_rs[64];
    __shared__ int s_meta[4];
    extern __shared__ float s_sp_dyn[];
    float* const s_sp_base = (NH_BLK <= 2) ? s_sp_static : s_sp_dyn;
    auto s_sp = reinterpret_cast<float (*)[16][16]>(s_sp_base);

    {
        int base = d_slot_base[u];
        int q0 = d_pos0[u];
        int p_start = (sliding_window > 0 && q0 > sliding_window) ? (q0 - sliding_window) : 0;
        if (t == 0) {
            s_meta[0] = base;
            s_meta[1] = q0;
            s_meta[2] = p_start;
        }
        const int half_r = (rope_dim > 0) ? (rope_dim >> 1) : 0;
        if (half_r > 0 && half_r <= 64) {
            int rp = q0 + rope_shift;
            if (rp < 0) rp = 0;
            int pos = rp + (mr - u * blk);
            for (int ri = t; ri < half_r; ri += N_THREADS) {
                float ang = mm_yarn_angle(pos, ri, rope_dim, rope_theta, 0);
                float sn, cs;
                sincosf(ang, &sn, &cs);
                s_rc[ri] = cs;
                s_rs[ri] = sn;
            }
        }
    }
    __syncthreads();

    uint32_t qa0[K_STEPS], qa1[K_STEPS], qa2[K_STEPS], qa3[K_STEPS];
    {
        const half* qr0 = q + ((size_t)mr * n_heads + h0 + hg * 16 + group_id) * 512 + k_base;
        const half* qr1 = q + ((size_t)mr * n_heads + h0 + hg * 16 + group_id + 8) * 512 + k_base;
        #pragma unroll
        for (int ks = 0; ks < K_STEPS; ++ks) {
            int c0 = ks * 16 + tid * 2;
            qa0[ks] = mm_scale_h2_u32(__ldg(reinterpret_cast<const uint32_t*>(qr0 + c0)), scale);
            qa1[ks] = mm_scale_h2_u32(__ldg(reinterpret_cast<const uint32_t*>(qr1 + c0)), scale);
            qa2[ks] = mm_scale_h2_u32(__ldg(reinterpret_cast<const uint32_t*>(qr0 + c0 + 8)), scale);
            qa3[ks] = mm_scale_h2_u32(__ldg(reinterpret_cast<const uint32_t*>(qr1 + c0 + 8)), scale);
        }
    }
    float m_pack = attn_sink ? __ldg(attn_sink + h0 + hg * 16 + group_id + ((tid & 1) << 3)) : -1e30f;
    float l_pack = attn_sink ? 1.0f : 0.0f;

    float o0[N_BLKS], o1[N_BLKS], o2[N_BLKS], o3[N_BLKS];
    #pragma unroll
    for (int nb = 0; nb < N_BLKS; ++nb) {
        o0[nb] = 0.0f; o1[nb] = 0.0f; o2[nb] = 0.0f; o3[nb] = 0.0f;
    }

    auto process_tile = [&](int buf, uint32_t valid_mask, bool has_next) {
        float2 s0_01 = make_float2(0.0f, 0.0f);
        float2 s0_23 = make_float2(0.0f, 0.0f);
        float2 s1_01 = make_float2(0.0f, 0.0f);
        float2 s1_23 = make_float2(0.0f, 0.0f);
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 750
        int kr = (lane & 7) + ((lane >> 4) << 3);
        int kc_o = ((lane >> 3) & 1) << 3;
        uint32_t kb_base = static_cast<uint32_t>(__cvta_generic_to_shared(&s_kv[buf][kr][k_base + kc_o]));
#endif
        #pragma unroll
        for (int ch = 0; ch < N_CHUNKS; ++ch) {
            uint32_t c00, c01, c10, c11;
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                int ks = ch * 4 + j;
                uint32_t b00, b01, b10, b11;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 750
                uint32_t kb_addr = kb_base + (uint32_t)(ks * 32);
                asm volatile(
                    "ldmatrix.sync.aligned.x4.m8n8.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                    : "=r"(b00), "=r"(b01), "=r"(b10), "=r"(b11)
                    : "r"(kb_addr)
                );
#else
                int ko0 = k_base + ks * 16 + tid * 2;
                int ko1 = ko0 + 8;
                b00 = *reinterpret_cast<const uint32_t*>(&s_kv[buf][group_id][ko0]);
                b01 = *reinterpret_cast<const uint32_t*>(&s_kv[buf][group_id][ko1]);
                b10 = *reinterpret_cast<const uint32_t*>(&s_kv[buf][group_id + 8][ko0]);
                b11 = *reinterpret_cast<const uint32_t*>(&s_kv[buf][group_id + 8][ko1]);
#endif
                if (j == 0) {
                    mm_mma_m16n8k16_f16_zero(c00, c01, qa0[ks], qa1[ks], qa2[ks], qa3[ks], b00, b01);
                    mm_mma_m16n8k16_f16_zero(c10, c11, qa0[ks], qa1[ks], qa2[ks], qa3[ks], b10, b11);
                } else {
                    mm_mma_m16n8k16_f16_acc(c00, c01, qa0[ks], qa1[ks], qa2[ks], qa3[ks], b00, b01);
                    mm_mma_m16n8k16_f16_acc(c10, c11, qa0[ks], qa1[ks], qa2[ks], qa3[ks], b10, b11);
                }
            }
            float2 t0_01 = __half22float2(*reinterpret_cast<const half2*>(&c00));
            float2 t0_23 = __half22float2(*reinterpret_cast<const half2*>(&c01));
            float2 t1_01 = __half22float2(*reinterpret_cast<const half2*>(&c10));
            float2 t1_23 = __half22float2(*reinterpret_cast<const half2*>(&c11));
            if (ch == 0) {
                s0_01 = t0_01; s0_23 = t0_23; s1_01 = t1_01; s1_23 = t1_23;
            } else {
                s0_01.x += t0_01.x; s0_01.y += t0_01.y;
                s0_23.x += t0_23.x; s0_23.y += t0_23.y;
                s1_01.x += t1_01.x; s1_01.y += t1_01.y;
                s1_23.x += t1_23.x; s1_23.y += t1_23.y;
            }
        }
        int c2_lo = tid ^ ((group_id & 2) << 1);
        int c2_hi = c2_lo ^ 4;
        reinterpret_cast<float2*>(&s_sp[warp][group_id][0])[c2_lo] = s0_01;
        reinterpret_cast<float2*>(&s_sp[warp][group_id + 8][0])[c2_lo] = s0_23;
        reinterpret_cast<float2*>(&s_sp[warp][group_id][0])[c2_hi] = s1_01;
        reinterpret_cast<float2*>(&s_sp[warp][group_id + 8][0])[c2_hi] = s1_23;
        __syncthreads();

        int col0 = tid * 2;
        uint32_t m_lo = (valid_mask >> col0) & 3u;
        uint32_t m_hi = (valid_mask >> (col0 + 8)) & 3u;

        float2 r0_lo = make_float2(0.0f, 0.0f);
        float2 r0_hi = make_float2(0.0f, 0.0f);
        #pragma unroll
        for (int w = 0; w < WPG; ++w) {
            float2 a = reinterpret_cast<const float2*>(&s_sp[sp_off + w][group_id][0])[c2_lo];
            float2 b = reinterpret_cast<const float2*>(&s_sp[sp_off + w][group_id][0])[c2_hi];
            r0_lo.x += a.x; r0_lo.y += a.y;
            r0_hi.x += b.x; r0_hi.y += b.y;
        }
        float sc00 = (m_lo & 1u) ? r0_lo.x : -1e30f;
        float sc01 = (m_lo & 2u) ? r0_lo.y : -1e30f;
        float sc02 = (m_hi & 1u) ? r0_hi.x : -1e30f;
        float sc03 = (m_hi & 2u) ? r0_hi.y : -1e30f;
        float rmax0 = fmaxf(fmaxf(sc00, sc01), fmaxf(sc02, sc03));
        rmax0 = fmaxf(rmax0, __shfl_xor_sync(0xFFFFFFFFu, rmax0, 1));
        rmax0 = fmaxf(rmax0, __shfl_xor_sync(0xFFFFFFFFu, rmax0, 2));
        float m0_cur = __shfl_sync(0xFFFFFFFFu, m_pack, group_id << 2);
        float new_m0 = fmaxf(m0_cur, rmax0);
        float a0_sc = (new_m0 > m0_cur) ? exp2f((m0_cur - new_m0) * 1.44269504f) : 1.0f;
        float p00 = (m_lo & 1u) ? exp2f((sc00 - new_m0) * 1.44269504f) : 0.0f;
        float p01 = (m_lo & 2u) ? exp2f((sc01 - new_m0) * 1.44269504f) : 0.0f;
        float p02 = (m_hi & 1u) ? exp2f((sc02 - new_m0) * 1.44269504f) : 0.0f;
        float p03 = (m_hi & 2u) ? exp2f((sc03 - new_m0) * 1.44269504f) : 0.0f;
        float rsum0 = (p00 + p01) + (p02 + p03);
        rsum0 += __shfl_xor_sync(0xFFFFFFFFu, rsum0, 1);
        rsum0 += __shfl_xor_sync(0xFFFFFFFFu, rsum0, 2);
        if ((tid & 1) == 0) {
            l_pack = fmaf(l_pack, a0_sc, rsum0);
            m_pack = new_m0;
        }
        half2 hp0 = __float22half2_rn(make_float2(p00, p01));
        half2 hp2 = __float22half2_rn(make_float2(p02, p03));
        uint32_t pa0 = *reinterpret_cast<const uint32_t*>(&hp0);
        uint32_t pa2 = *reinterpret_cast<const uint32_t*>(&hp2);

        float2 r1_lo = make_float2(0.0f, 0.0f);
        float2 r1_hi = make_float2(0.0f, 0.0f);
        #pragma unroll
        for (int w = 0; w < WPG; ++w) {
            float2 a = reinterpret_cast<const float2*>(&s_sp[sp_off + w][group_id + 8][0])[c2_lo];
            float2 b = reinterpret_cast<const float2*>(&s_sp[sp_off + w][group_id + 8][0])[c2_hi];
            r1_lo.x += a.x; r1_lo.y += a.y;
            r1_hi.x += b.x; r1_hi.y += b.y;
        }
        float sc10 = (m_lo & 1u) ? r1_lo.x : -1e30f;
        float sc11 = (m_lo & 2u) ? r1_lo.y : -1e30f;
        float sc12 = (m_hi & 1u) ? r1_hi.x : -1e30f;
        float sc13 = (m_hi & 2u) ? r1_hi.y : -1e30f;
        float rmax1 = fmaxf(fmaxf(sc10, sc11), fmaxf(sc12, sc13));
        rmax1 = fmaxf(rmax1, __shfl_xor_sync(0xFFFFFFFFu, rmax1, 1));
        rmax1 = fmaxf(rmax1, __shfl_xor_sync(0xFFFFFFFFu, rmax1, 2));
        float m1_cur = __shfl_sync(0xFFFFFFFFu, m_pack, (group_id << 2) | 1);
        float new_m1 = fmaxf(m1_cur, rmax1);
        float a1_sc = (new_m1 > m1_cur) ? exp2f((m1_cur - new_m1) * 1.44269504f) : 1.0f;
        float p10 = (m_lo & 1u) ? exp2f((sc10 - new_m1) * 1.44269504f) : 0.0f;
        float p11 = (m_lo & 2u) ? exp2f((sc11 - new_m1) * 1.44269504f) : 0.0f;
        float p12 = (m_hi & 1u) ? exp2f((sc12 - new_m1) * 1.44269504f) : 0.0f;
        float p13 = (m_hi & 2u) ? exp2f((sc13 - new_m1) * 1.44269504f) : 0.0f;
        float rsum1 = (p10 + p11) + (p12 + p13);
        rsum1 += __shfl_xor_sync(0xFFFFFFFFu, rsum1, 1);
        rsum1 += __shfl_xor_sync(0xFFFFFFFFu, rsum1, 2);
        if ((tid & 1) == 1) {
            l_pack = fmaf(l_pack, a1_sc, rsum1);
            m_pack = new_m1;
        }
        half2 hp1 = __float22half2_rn(make_float2(p10, p11));
        half2 hp3 = __float22half2_rn(make_float2(p12, p13));
        uint32_t pa1 = *reinterpret_cast<const uint32_t*>(&hp1);
        uint32_t pa3 = *reinterpret_cast<const uint32_t*>(&hp3);

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 750
        int vr = lane & 15;
        int v_sub = lane >> 4;
        uint32_t va_base = static_cast<uint32_t>(__cvta_generic_to_shared(&s_kv[buf][vr][k_base + v_sub * 8]));
        #pragma unroll
        for (int dt = 0; dt < DT_ITERS; ++dt) {
            uint32_t v00, v10, v01, v11;
            asm volatile(
                "ldmatrix.sync.aligned.x4.trans.m8n8.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                : "=r"(v00), "=r"(v10), "=r"(v01), "=r"(v11)
                : "r"(va_base + (uint32_t)(dt * 32))
            );
            int j0 = dt * 2;
            uint32_t d0, d1;
            mm_mma_m16n8k16_f16_zero(d0, d1, pa0, pa1, pa2, pa3, v00, v10);
            float2 f01 = __half22float2(*reinterpret_cast<const half2*>(&d0));
            float2 f23 = __half22float2(*reinterpret_cast<const half2*>(&d1));
            o0[j0] = fmaf(o0[j0], a0_sc, f01.x);
            o1[j0] = fmaf(o1[j0], a0_sc, f01.y);
            o2[j0] = fmaf(o2[j0], a1_sc, f23.x);
            o3[j0] = fmaf(o3[j0], a1_sc, f23.y);
            mm_mma_m16n8k16_f16_zero(d0, d1, pa0, pa1, pa2, pa3, v01, v11);
            f01 = __half22float2(*reinterpret_cast<const half2*>(&d0));
            f23 = __half22float2(*reinterpret_cast<const half2*>(&d1));
            o0[j0 + 1] = fmaf(o0[j0 + 1], a0_sc, f01.x);
            o1[j0 + 1] = fmaf(o1[j0 + 1], a0_sc, f01.y);
            o2[j0 + 1] = fmaf(o2[j0 + 1], a1_sc, f23.x);
            o3[j0 + 1] = fmaf(o3[j0 + 1], a1_sc, f23.y);
        }
#else
        #pragma unroll
        for (int nb = 0; nb < N_BLKS; ++nb) {
            int col = k_base + nb * 8 + group_id;
            half2 vb0 = __halves2half2(s_kv[buf][tid * 2][col], s_kv[buf][tid * 2 + 1][col]);
            half2 vb1 = __halves2half2(s_kv[buf][tid * 2 + 8][col], s_kv[buf][tid * 2 + 9][col]);
            uint32_t b0 = *reinterpret_cast<uint32_t*>(&vb0);
            uint32_t b1 = *reinterpret_cast<uint32_t*>(&vb1);
            uint32_t d0, d1;
            mm_mma_m16n8k16_f16_zero(d0, d1, pa0, pa1, pa2, pa3, b0, b1);
            float2 f01 = __half22float2(*reinterpret_cast<const half2*>(&d0));
            float2 f23 = __half22float2(*reinterpret_cast<const half2*>(&d1));
            o0[nb] = fmaf(o0[nb], a0_sc, f01.x);
            o1[nb] = fmaf(o1[nb], a0_sc, f01.y);
            o2[nb] = fmaf(o2[nb], a1_sc, f23.x);
            o3[nb] = fmaf(o3[nb], a1_sc, f23.y);
        }
#endif
        if (has_next) mm_cp_async_wait0();
        __syncthreads();
    };

    if (s_meta[2] < s_meta[1]) {
        int base = s_meta[0];
        int q0 = s_meta[1];
        int p_start = s_meta[2];
        int raw_base = (raw_ring == slot_ctx) ? base : ((base / slot_ctx) * raw_ring);
        const half* kc = k_cache + (size_t)raw_base * 512;
        int rmask = raw_ring - 1;
        bool pow2 = (raw_ring & rmask) == 0;
        auto issue_raw = [&](int dst_buf, int p_base) {
            int tlen = q0 - p_base;
            if (tlen > 16) tlen = 16;
            int base_slot = (!pow2 && raw_ring >= 16) ? mm_ring_mod(p_base, raw_ring, rmask, false) : 0;
            int tt = threadIdx.x;
            asm volatile("" : "+r"(tt));
            int r0 = tt >> 6;
            int c8 = tt & 63;
            #pragma unroll 1
            for (int k = 0; k < KV_ITERS; ++k) {
                int r = r0 + k * ROW_STEP;
                bool ok = (r < tlen);
                int slot = 0;
                if (ok) {
                    if (pow2) {
                        slot = (p_base + r) & rmask;
                    } else if (raw_ring >= 16) {
                        slot = base_slot + r;
                        if (slot >= raw_ring) slot -= raw_ring;
                    } else {
                        slot = (p_base + r) % raw_ring;
                    }
                }
                mm_cp_async16(&s_kv[dst_buf][r][c8 * 8], kc + (size_t)slot * 512 + c8 * 8, ok);
            }
            mm_cp_async_commit();
        };
        int buf = 0;
        issue_raw(0, p_start);
        mm_cp_async_wait0();
        __syncthreads();
        for (int p0 = p_start; p0 < q0; p0 += 16) {
            int tile_len = q0 - p0;
            if (tile_len > 16) tile_len = 16;
            bool has_next = (p0 + 16 < q0);
            if (has_next) issue_raw(buf ^ 1, p0 + 16);
            process_tile(buf, (tile_len == 16) ? 0xFFFFu : ((1u << tile_len) - 1u), has_next);
            if (has_next) buf ^= 1;
        }
    }

    if (blk > 0) {
        const half* kb = kv_blk + (size_t)(u * blk) * 512;
        auto issue_blk = [&](int dst_buf, int b_base) {
            int blen = blk - b_base;
            if (blen > 16) blen = 16;
            int tt = threadIdx.x;
            asm volatile("" : "+r"(tt));
            int r0 = tt >> 6;
            int c8 = tt & 63;
            #pragma unroll 1
            for (int k = 0; k < KV_ITERS; ++k) {
                int r = r0 + k * ROW_STEP;
                bool ok = (r < blen);
                mm_cp_async16(&s_kv[dst_buf][r][c8 * 8], kb + (size_t)(ok ? (b_base + r) : 0) * 512 + c8 * 8, ok);
            }
            mm_cp_async_commit();
        };
        int buf = 0;
        issue_blk(0, 0);
        mm_cp_async_wait0();
        __syncthreads();
        for (int b0 = 0; b0 < blk; b0 += 16) {
            int blen = blk - b0;
            if (blen > 16) blen = 16;
            bool has_next = (b0 + 16 < blk);
            if (has_next) issue_blk(buf ^ 1, b0 + 16);
            process_tile(buf, (blen == 16) ? 0xFFFFu : ((1u << blen) - 1u), has_next);
            if (has_next) buf ^= 1;
        }
    }

    int rdim = rope_dim;
    asm volatile("" : "+r"(rdim));
    int rope_off = 512 - rdim;
    int ep_t = threadIdx.x;
    asm volatile("" : "+r"(ep_t));
    int ep_warp = ep_t >> 5;
    int ep_lane = ep_t & 31;
    int ep_gid = ep_lane >> 2;
    int ep_tid = ep_lane & 3;
    int ep_hg = (NH_BLK > 1) ? (ep_warp >> 2) : 0;
    int ep_kw = (NH_BLK > 1) ? (ep_warp & 3) : ep_warp;
    int ep_k_base = ep_kw * D_PER_WARP;
    int ep_h0 = blockIdx.x * (16 * NH_BLK);
    int ep_mr = blockIdx.y;
    asm volatile("" : "+r"(ep_h0), "+r"(ep_mr));
    bool in_rope = (rdim > 0 && rdim <= 128 && ep_k_base + D_PER_WARP > rope_off);
    float inv0 = 1.0f / fmaxf(__shfl_sync(0xFFFFFFFFu, l_pack, ep_gid << 2), 1e-20f);
    float inv1 = 1.0f / fmaxf(__shfl_sync(0xFFFFFFFFu, l_pack, (ep_gid << 2) | 1), 1e-20f);
    half* oh0 = out + ((size_t)ep_mr * n_heads + ep_h0 + ep_hg * 16 + ep_gid) * 512 + ep_k_base;
    half* oh1 = out + ((size_t)ep_mr * n_heads + ep_h0 + ep_hg * 16 + ep_gid + 8) * 512 + ep_k_base;
    #pragma unroll
    for (int nb = 0; nb < N_BLKS; ++nb) {
        int c0 = nb * 8 + ep_tid * 2;
        float v0 = o0[nb] * inv0;
        float v1 = o1[nb] * inv0;
        float v2 = o2[nb] * inv1;
        float v3 = o3[nb] * inv1;
        if (in_rope) {
            int col_abs = ep_k_base + c0;
            if (col_abs >= rope_off) {
                int ri = (col_abs - rope_off) >> 1;
                float cs = s_rc[ri];
                float sn = -s_rs[ri];
                float r0 = v0 * cs - v1 * sn, r1 = v0 * sn + v1 * cs;
                float r2 = v2 * cs - v3 * sn, r3 = v2 * sn + v3 * cs;
                v0 = r0; v1 = r1; v2 = r2; v3 = r3;
            }
        }
        *reinterpret_cast<half2*>(oh0 + c0) = __float22half2_rn(make_float2(v0, v1));
        *reinterpret_cast<half2*>(oh1 + c0) = __float22half2_rn(make_float2(v2, v3));
    }
}

template <int HB>
__global__ void mqa_attn_sink_causal_multi_f16_k(
    const half* __restrict__ q, const half* __restrict__ k_cache, const half* __restrict__ comp_kv,
    const float* __restrict__ attn_sink, half* __restrict__ out, int n_heads,
    const int* __restrict__ d_slot_base, const int* __restrict__ d_pos,
    int slot_ctx, int raw_ring, int sliding_window, int comp_ratio, float scale,
    int rope_dim, float rope_theta, int rope_orig
) {
    int h0 = blockIdx.x * HB;
    int mr = blockIdx.y;
    int t = threadIdx.x;
    int warp = t >> 5;
    int lane = t & 31;
    int base = d_slot_base[mr];
    int pos = d_pos[mr];
    int seq_len = pos + 1;
    if (seq_len > slot_ctx) seq_len = slot_ctx;
    int p_start = (sliding_window > 0 && seq_len > sliding_window) ? (seq_len - sliding_window) : 0;
    int raw_base = (raw_ring == slot_ctx) ? base : ((base / slot_ctx) * raw_ring);
    const half* kc = k_cache + (size_t)raw_base * 512;
    const half* ck = (comp_kv && comp_ratio > 0) ? (comp_kv + (size_t)(base / comp_ratio) * 512) : nullptr;

    float qx[HB], qy[HB], ax[HB], ay[HB], m_max[HB], l_sum[HB];
    #pragma unroll
    for (int j = 0; j < HB; ++j) {
        const half2* qh2 = reinterpret_cast<const half2*>(q + ((size_t)mr * n_heads + h0 + j) * 512);
        float2 qv = __half22float2(__ldg(qh2 + t));
        qx[j] = qv.x;
        qy[j] = qv.y;
        ax[j] = 0.0f;
        ay[j] = 0.0f;
        m_max[j] = attn_sink ? attn_sink[h0 + j] : -1e30f;
        l_sum[j] = attn_sink ? 1.0f : 0.0f;
    }

    __shared__ float wsum[4][HB][8];
    __shared__ float s_score[4][HB];

    int rmask = raw_ring - 1;
    bool pow2 = (raw_ring & rmask) == 0;
    int p = p_start;
    for (; p + 3 < seq_len; p += 4) {
        float2 kv0 = __half22float2(__ldg(reinterpret_cast<const half2*>(kc + (size_t)mm_ring_mod(p + 0, raw_ring, rmask, pow2) * 512) + t));
        float2 kv1 = __half22float2(__ldg(reinterpret_cast<const half2*>(kc + (size_t)mm_ring_mod(p + 1, raw_ring, rmask, pow2) * 512) + t));
        float2 kv2 = __half22float2(__ldg(reinterpret_cast<const half2*>(kc + (size_t)mm_ring_mod(p + 2, raw_ring, rmask, pow2) * 512) + t));
        float2 kv3 = __half22float2(__ldg(reinterpret_cast<const half2*>(kc + (size_t)mm_ring_mod(p + 3, raw_ring, rmask, pow2) * 512) + t));
        #pragma unroll
        for (int j = 0; j < HB; ++j) {
            float d0 = fmaf(qx[j], kv0.x, qy[j] * kv0.y);
            float d1 = fmaf(qx[j], kv1.x, qy[j] * kv1.y);
            float d2 = fmaf(qx[j], kv2.x, qy[j] * kv2.y);
            float d3 = fmaf(qx[j], kv3.x, qy[j] * kv3.y);
            for (int m = 16; m > 0; m >>= 1) {
                d0 += __shfl_xor_sync(0xFFFFFFFFu, d0, m);
                d1 += __shfl_xor_sync(0xFFFFFFFFu, d1, m);
                d2 += __shfl_xor_sync(0xFFFFFFFFu, d2, m);
                d3 += __shfl_xor_sync(0xFFFFFFFFu, d3, m);
            }
            if (lane == 0) {
                wsum[0][j][warp] = d0;
                wsum[1][j][warp] = d1;
                wsum[2][j][warp] = d2;
                wsum[3][j][warp] = d3;
            }
        }
        __syncthreads();
        for (int s = warp; s < 4 * HB; s += 8) {
            int ti = s / HB;
            int hj = s % HB;
            float v = (lane < 8) ? wsum[ti][hj][lane] : 0.0f;
            for (int m = 4; m > 0; m >>= 1) v += __shfl_xor_sync(0xFFFFFFFFu, v, m);
            if (lane == 0) s_score[ti][hj] = v * scale;
        }
        __syncthreads();
        #pragma unroll
        for (int j = 0; j < HB; ++j) {
            float sc0 = s_score[0][j], sc1 = s_score[1][j], sc2 = s_score[2][j], sc3 = s_score[3][j];
            float nm = fmaxf(m_max[j], fmaxf(fmaxf(sc0, sc1), fmaxf(sc2, sc3)));
            float alpha = exp2f((m_max[j] - nm) * 1.44269504f);
            float b0 = exp2f((sc0 - nm) * 1.44269504f);
            float b1 = exp2f((sc1 - nm) * 1.44269504f);
            float b2 = exp2f((sc2 - nm) * 1.44269504f);
            float b3 = exp2f((sc3 - nm) * 1.44269504f);
            l_sum[j] = l_sum[j] * alpha + (b0 + b1 + b2 + b3);
            m_max[j] = nm;
            ax[j] = fmaf(ax[j], alpha, fmaf(b0, kv0.x, fmaf(b1, kv1.x, fmaf(b2, kv2.x, b3 * kv3.x))));
            ay[j] = fmaf(ay[j], alpha, fmaf(b0, kv0.y, fmaf(b1, kv1.y, fmaf(b2, kv2.y, b3 * kv3.y))));
        }
    }
    for (; p < seq_len; ++p) {
        float2 kv = __half22float2(__ldg(reinterpret_cast<const half2*>(kc + (size_t)mm_ring_mod(p, raw_ring, rmask, pow2) * 512) + t));
        #pragma unroll
        for (int j = 0; j < HB; ++j) {
            float d = fmaf(qx[j], kv.x, qy[j] * kv.y);
            for (int m = 16; m > 0; m >>= 1) d += __shfl_xor_sync(0xFFFFFFFFu, d, m);
            if (lane == 0) wsum[0][j][warp] = d;
        }
        __syncthreads();
        if (warp < HB) {
            float v = (lane < 8) ? wsum[0][warp][lane] : 0.0f;
            for (int m = 4; m > 0; m >>= 1) v += __shfl_xor_sync(0xFFFFFFFFu, v, m);
            if (lane == 0) s_score[0][warp] = v * scale;
        }
        __syncthreads();
        #pragma unroll
        for (int j = 0; j < HB; ++j) {
            float score = s_score[0][j];
            float nm = fmaxf(m_max[j], score);
            float alpha = exp2f((m_max[j] - nm) * 1.44269504f);
            float beta = exp2f((score - nm) * 1.44269504f);
            l_sum[j] = l_sum[j] * alpha + beta;
            m_max[j] = nm;
            ax[j] = fmaf(ax[j], alpha, beta * kv.x);
            ay[j] = fmaf(ay[j], alpha, beta * kv.y);
        }
    }

    if (ck) {
        int n_comp = seq_len / comp_ratio;
        for (int c = 0; c < n_comp; ++c) {
            float2 kv = __half22float2(__ldg(reinterpret_cast<const half2*>(ck + (size_t)c * 512) + t));
            #pragma unroll
            for (int j = 0; j < HB; ++j) {
                float d = fmaf(qx[j], kv.x, qy[j] * kv.y);
                for (int m = 16; m > 0; m >>= 1) d += __shfl_xor_sync(0xFFFFFFFFu, d, m);
                if (lane == 0) wsum[0][j][warp] = d;
            }
            __syncthreads();
            if (warp < HB) {
                float v = (lane < 8) ? wsum[0][warp][lane] : 0.0f;
                for (int m = 4; m > 0; m >>= 1) v += __shfl_xor_sync(0xFFFFFFFFu, v, m);
                if (lane == 0) s_score[0][warp] = v * scale;
            }
            __syncthreads();
            #pragma unroll
            for (int j = 0; j < HB; ++j) {
                float score = s_score[0][j];
                float nm = fmaxf(m_max[j], score);
                float alpha = exp2f((m_max[j] - nm) * 1.44269504f);
                float beta = exp2f((score - nm) * 1.44269504f);
                l_sum[j] = l_sum[j] * alpha + beta;
                m_max[j] = nm;
                ax[j] = fmaf(ax[j], alpha, beta * kv.x);
                ay[j] = fmaf(ay[j], alpha, beta * kv.y);
            }
        }
    }

    int rope_off2 = (512 - rope_dim) >> 1;
    bool do_inv_rope = (rope_dim > 0 && t >= rope_off2);
    float r_cs = 1.0f, r_sn = 0.0f;
    if (do_inv_rope) {
        float ang = mm_yarn_angle(pos, t - rope_off2, rope_dim, rope_theta, rope_orig);
        sincosf(ang, &r_sn, &r_cs);
        r_sn = -r_sn;
    }
    #pragma unroll
    for (int j = 0; j < HB; ++j) {
        float inv = 1.0f / fmaxf(l_sum[j], 1e-20f);
        float ox = ax[j] * inv, oy = ay[j] * inv;
        if (do_inv_rope) {
            float rx = ox * r_cs - oy * r_sn, ry = ox * r_sn + oy * r_cs;
            ox = rx; oy = ry;
        }
        half2* oh2 = reinterpret_cast<half2*>(out + ((size_t)mr * n_heads + h0 + j) * 512);
        oh2[t] = __float22half2_rn(make_float2(ox, oy));
    }
}

template <int HB>
__global__ void mqa_attn_sink_dspark_multi_f16_k(
    const half* __restrict__ q, const half* __restrict__ k_cache, const half* __restrict__ kv_blk,
    const float* __restrict__ attn_sink, half* __restrict__ out, int n_heads, int blk,
    const int* __restrict__ d_slot_base, const int* __restrict__ d_pos0,
    int slot_ctx, int raw_ring, int sliding_window, float scale, int rope_dim, float rope_theta, int rope_shift
) {
    int h0 = blockIdx.x * HB;
    int mr = blockIdx.y;
    int u = mr / blk;
    int t = threadIdx.x;
    int warp = t >> 5;
    int lane = t & 31;
    int base = d_slot_base[u];
    int q0 = d_pos0[u];
    int p_start = (sliding_window > 0 && q0 > sliding_window) ? (q0 - sliding_window) : 0;
    int raw_base = (raw_ring == slot_ctx) ? base : ((base / slot_ctx) * raw_ring);
    const half* kc = k_cache + (size_t)raw_base * 512;
    const half* kb = kv_blk + (size_t)(u * blk) * 512;

    float qx[HB], qy[HB], ax[HB], ay[HB], m_max[HB], l_sum[HB];
    #pragma unroll
    for (int j = 0; j < HB; ++j) {
        const half2* qh2 = reinterpret_cast<const half2*>(q + ((size_t)mr * n_heads + h0 + j) * 512);
        float2 qv = __half22float2(__ldg(qh2 + t));
        qx[j] = qv.x;
        qy[j] = qv.y;
        ax[j] = 0.0f;
        ay[j] = 0.0f;
        m_max[j] = attn_sink ? attn_sink[h0 + j] : -1e30f;
        l_sum[j] = attn_sink ? 1.0f : 0.0f;
    }

    __shared__ float wsum[4][HB][8];
    __shared__ float s_score[4][HB];

    int rmask = raw_ring - 1;
    bool pow2 = (raw_ring & rmask) == 0;
    int p = p_start;
    for (; p + 3 < q0; p += 4) {
        float2 kv0 = __half22float2(__ldg(reinterpret_cast<const half2*>(kc + (size_t)mm_ring_mod(p + 0, raw_ring, rmask, pow2) * 512) + t));
        float2 kv1 = __half22float2(__ldg(reinterpret_cast<const half2*>(kc + (size_t)mm_ring_mod(p + 1, raw_ring, rmask, pow2) * 512) + t));
        float2 kv2 = __half22float2(__ldg(reinterpret_cast<const half2*>(kc + (size_t)mm_ring_mod(p + 2, raw_ring, rmask, pow2) * 512) + t));
        float2 kv3 = __half22float2(__ldg(reinterpret_cast<const half2*>(kc + (size_t)mm_ring_mod(p + 3, raw_ring, rmask, pow2) * 512) + t));
        #pragma unroll
        for (int j = 0; j < HB; ++j) {
            float d0 = fmaf(qx[j], kv0.x, qy[j] * kv0.y);
            float d1 = fmaf(qx[j], kv1.x, qy[j] * kv1.y);
            float d2 = fmaf(qx[j], kv2.x, qy[j] * kv2.y);
            float d3 = fmaf(qx[j], kv3.x, qy[j] * kv3.y);
            for (int m = 16; m > 0; m >>= 1) {
                d0 += __shfl_xor_sync(0xFFFFFFFFu, d0, m);
                d1 += __shfl_xor_sync(0xFFFFFFFFu, d1, m);
                d2 += __shfl_xor_sync(0xFFFFFFFFu, d2, m);
                d3 += __shfl_xor_sync(0xFFFFFFFFu, d3, m);
            }
            if (lane == 0) {
                wsum[0][j][warp] = d0;
                wsum[1][j][warp] = d1;
                wsum[2][j][warp] = d2;
                wsum[3][j][warp] = d3;
            }
        }
        __syncthreads();
        for (int s = warp; s < 4 * HB; s += 8) {
            int ti = s / HB;
            int hj = s % HB;
            float v = (lane < 8) ? wsum[ti][hj][lane] : 0.0f;
            for (int m = 4; m > 0; m >>= 1) v += __shfl_xor_sync(0xFFFFFFFFu, v, m);
            if (lane == 0) s_score[ti][hj] = v * scale;
        }
        __syncthreads();
        #pragma unroll
        for (int j = 0; j < HB; ++j) {
            float sc0 = s_score[0][j], sc1 = s_score[1][j], sc2 = s_score[2][j], sc3 = s_score[3][j];
            float nm = fmaxf(m_max[j], fmaxf(fmaxf(sc0, sc1), fmaxf(sc2, sc3)));
            float alpha = exp2f((m_max[j] - nm) * 1.44269504f);
            float b0 = exp2f((sc0 - nm) * 1.44269504f);
            float b1 = exp2f((sc1 - nm) * 1.44269504f);
            float b2 = exp2f((sc2 - nm) * 1.44269504f);
            float b3 = exp2f((sc3 - nm) * 1.44269504f);
            l_sum[j] = l_sum[j] * alpha + (b0 + b1 + b2 + b3);
            m_max[j] = nm;
            ax[j] = fmaf(ax[j], alpha, fmaf(b0, kv0.x, fmaf(b1, kv1.x, fmaf(b2, kv2.x, b3 * kv3.x))));
            ay[j] = fmaf(ay[j], alpha, fmaf(b0, kv0.y, fmaf(b1, kv1.y, fmaf(b2, kv2.y, b3 * kv3.y))));
        }
    }
    for (; p < q0; ++p) {
        float2 kv = __half22float2(__ldg(reinterpret_cast<const half2*>(kc + (size_t)mm_ring_mod(p, raw_ring, rmask, pow2) * 512) + t));
        #pragma unroll
        for (int j = 0; j < HB; ++j) {
            float d = fmaf(qx[j], kv.x, qy[j] * kv.y);
            for (int m = 16; m > 0; m >>= 1) d += __shfl_xor_sync(0xFFFFFFFFu, d, m);
            if (lane == 0) wsum[0][j][warp] = d;
        }
        __syncthreads();
        if (warp < HB) {
            float v = (lane < 8) ? wsum[0][warp][lane] : 0.0f;
            for (int m = 4; m > 0; m >>= 1) v += __shfl_xor_sync(0xFFFFFFFFu, v, m);
            if (lane == 0) s_score[0][warp] = v * scale;
        }
        __syncthreads();
        #pragma unroll
        for (int j = 0; j < HB; ++j) {
            float score = s_score[0][j];
            float nm = fmaxf(m_max[j], score);
            float alpha = exp2f((m_max[j] - nm) * 1.44269504f);
            float beta = exp2f((score - nm) * 1.44269504f);
            l_sum[j] = l_sum[j] * alpha + beta;
            m_max[j] = nm;
            ax[j] = fmaf(ax[j], alpha, beta * kv.x);
            ay[j] = fmaf(ay[j], alpha, beta * kv.y);
        }
    }

    for (int b = 0; b < blk; ++b) {
        float2 kv = __half22float2(__ldg(reinterpret_cast<const half2*>(kb + (size_t)b * 512) + t));
        #pragma unroll
        for (int j = 0; j < HB; ++j) {
            float d = fmaf(qx[j], kv.x, qy[j] * kv.y);
            for (int m = 16; m > 0; m >>= 1) d += __shfl_xor_sync(0xFFFFFFFFu, d, m);
            if (lane == 0) wsum[0][j][warp] = d;
        }
        __syncthreads();
        if (warp < HB) {
            float v = (lane < 8) ? wsum[0][warp][lane] : 0.0f;
            for (int m = 4; m > 0; m >>= 1) v += __shfl_xor_sync(0xFFFFFFFFu, v, m);
            if (lane == 0) s_score[0][warp] = v * scale;
        }
        __syncthreads();
        #pragma unroll
        for (int j = 0; j < HB; ++j) {
            float score = s_score[0][j];
            float nm = fmaxf(m_max[j], score);
            float alpha = exp2f((m_max[j] - nm) * 1.44269504f);
            float beta = exp2f((score - nm) * 1.44269504f);
            l_sum[j] = l_sum[j] * alpha + beta;
            m_max[j] = nm;
            ax[j] = fmaf(ax[j], alpha, beta * kv.x);
            ay[j] = fmaf(ay[j], alpha, beta * kv.y);
        }
    }

    int rope_off2 = (512 - rope_dim) >> 1;
    bool do_inv_rope = (rope_dim > 0 && t >= rope_off2);
    float r_cs = 1.0f, r_sn = 0.0f;
    if (do_inv_rope) {
        int rp = q0 + rope_shift;
        if (rp < 0) rp = 0;
        int pos = rp + (mr - u * blk);
        float ang = mm_yarn_angle(pos, t - rope_off2, rope_dim, rope_theta, 0);
        sincosf(ang, &r_sn, &r_cs);
        r_sn = -r_sn;
    }
    #pragma unroll
    for (int j = 0; j < HB; ++j) {
        float inv = 1.0f / fmaxf(l_sum[j], 1e-20f);
        float ox = ax[j] * inv, oy = ay[j] * inv;
        if (do_inv_rope) {
            float rx = ox * r_cs - oy * r_sn, ry = ox * r_sn + oy * r_cs;
            ox = rx; oy = ry;
        }
        half2* oh2 = reinterpret_cast<half2*>(out + ((size_t)mr * n_heads + h0 + j) * 512);
        oh2[t] = __float22half2_rn(make_float2(ox, oy));
    }
}

template <int NH_BLK, bool SPARSE = false>
__global__ __launch_bounds__((NH_BLK == 4) ? 512 : 256, (NH_BLK == 4) ? 1 : 2)
void mqa_flash_mma_causal_multi_splitkv_f16_k(
    const half* __restrict__ q,
    const half* __restrict__ k_cache,
    const half* __restrict__ comp_kv,
    const int* __restrict__ topk_idx,
    const float* __restrict__ attn_sink,
    int n_heads,
    const int* __restrict__ d_slot_base,
    const int* __restrict__ d_pos,
    int slot_ctx,
    int raw_ring,
    int sliding_window,
    int comp_ratio,
    int topk,
    float scale,
    int n_splits
) {
    constexpr int N_WARPS = (NH_BLK == 4) ? 16 : 8;
    constexpr int N_THREADS = N_WARPS * 32;
    constexpr int WPG = N_WARPS / NH_BLK;
    constexpr int D_PER_WARP = 512 / WPG;
    constexpr int K_STEPS = D_PER_WARP / 16;
    constexpr int N_CHUNKS = K_STEPS / 4;
    constexpr int N_BLKS = D_PER_WARP / 8;
    constexpr int DT_ITERS = N_BLKS / 2;
    constexpr int ROW_STEP = N_THREADS >> 6;
    constexpr int KV_ITERS = 16 / ROW_STEP;

    int h0 = blockIdx.x * (16 * NH_BLK);
    int mr = blockIdx.y;
    int sp = blockIdx.z;
    int t = threadIdx.x;
    int warp = t >> 5;
    int lane = t & 31;
    int group_id = lane >> 2;
    int tid = lane & 3;
    int hg = (NH_BLK > 1) ? (warp >> 2) : 0;
    int kw = (NH_BLK > 1) ? (warp & 3) : warp;
    int k_base = kw * D_PER_WARP;
    int sp_off = hg * WPG;

    __shared__ alignas(16) half s_kv[2][16][520];
    __shared__ alignas(16) float s_sp_static[(NH_BLK <= 2) ? (N_WARPS * 256) : 1];
    __shared__ int s_meta[10];
    extern __shared__ float s_sp_dyn[];
    float* const s_sp_base = (NH_BLK <= 2) ? s_sp_static : s_sp_dyn;
    auto s_sp = reinterpret_cast<float (*)[16][16]>(s_sp_base);

    if (t == 0) {
        int base = d_slot_base[mr];
        int pos = d_pos[mr];
        int seq_len = pos + 1;
        if (seq_len > slot_ctx) seq_len = slot_ctx;
        int p_start = (sliding_window > 0 && seq_len > sliding_window) ? (seq_len - sliding_window) : 0;
        int raw_len = seq_len - p_start;
        int raw_tiles = (raw_len > 0) ? ((raw_len + 15) >> 4) : 0;
        int c_end = (comp_kv && comp_ratio > 0) ? (seq_len / comp_ratio) : 0;
        int do_sp = 0;
        if constexpr (SPARSE) {
            if (comp_kv && comp_ratio > 0 && topk_idx && topk > 0 && c_end > topk) {
                do_sp = (__ldg(topk_idx + (size_t)mr * topk) != -2) ? 1 : 0;
            }
        }
        int comp_tiles = (c_end > 0) ? (do_sp ? ((topk + 15) >> 4) : ((c_end + 15) >> 4)) : 0;
        int tot_tiles = raw_tiles + comp_tiles;
        int t_beg = (tot_tiles * sp) / n_splits;
        int t_end = (tot_tiles * (sp + 1)) / n_splits;
        int r_beg = t_beg;
        int r_end = (t_end < raw_tiles) ? t_end : raw_tiles;
        int c_tbeg = (t_beg > raw_tiles) ? (t_beg - raw_tiles) : 0;
        int c_tend = (t_end > raw_tiles) ? (t_end - raw_tiles) : 0;
        s_meta[0] = base;
        s_meta[1] = seq_len;
        s_meta[2] = p_start;
        s_meta[3] = r_beg;
        s_meta[4] = r_end;
        s_meta[5] = c_tbeg;
        s_meta[6] = c_tend;
        s_meta[7] = c_end;
        s_meta[8] = do_sp;
    }

    uint32_t qa0[K_STEPS], qa1[K_STEPS], qa2[K_STEPS], qa3[K_STEPS];
    {
        const half* qr0 = q + ((size_t)mr * n_heads + h0 + hg * 16 + group_id) * 512 + k_base;
        const half* qr1 = q + ((size_t)mr * n_heads + h0 + hg * 16 + group_id + 8) * 512 + k_base;
        #pragma unroll
        for (int ks = 0; ks < K_STEPS; ++ks) {
            int c0 = ks * 16 + tid * 2;
            qa0[ks] = mm_scale_h2_u32(__ldg(reinterpret_cast<const uint32_t*>(qr0 + c0)), scale);
            qa1[ks] = mm_scale_h2_u32(__ldg(reinterpret_cast<const uint32_t*>(qr1 + c0)), scale);
            qa2[ks] = mm_scale_h2_u32(__ldg(reinterpret_cast<const uint32_t*>(qr0 + c0 + 8)), scale);
            qa3[ks] = mm_scale_h2_u32(__ldg(reinterpret_cast<const uint32_t*>(qr1 + c0 + 8)), scale);
        }
    }
    float m_pack = (sp == 0 && attn_sink) ? __ldg(attn_sink + h0 + hg * 16 + group_id + ((tid & 1) << 3)) : -1e30f;
    float l_pack = (sp == 0 && attn_sink) ? 1.0f : 0.0f;

    float o0[N_BLKS], o1[N_BLKS], o2[N_BLKS], o3[N_BLKS];
    #pragma unroll
    for (int nb = 0; nb < N_BLKS; ++nb) {
        o0[nb] = 0.0f; o1[nb] = 0.0f; o2[nb] = 0.0f; o3[nb] = 0.0f;
    }
    __syncthreads();

    auto process_tile = [&](int buf, uint32_t valid_mask, bool has_next) {
        float2 s0_01 = make_float2(0.0f, 0.0f);
        float2 s0_23 = make_float2(0.0f, 0.0f);
        float2 s1_01 = make_float2(0.0f, 0.0f);
        float2 s1_23 = make_float2(0.0f, 0.0f);
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 750
        int kr = (lane & 7) + ((lane >> 4) << 3);
        int kc_o = ((lane >> 3) & 1) << 3;
        uint32_t kb_base = static_cast<uint32_t>(__cvta_generic_to_shared(&s_kv[buf][kr][k_base + kc_o]));
#endif
        #pragma unroll
        for (int ch = 0; ch < N_CHUNKS; ++ch) {
            uint32_t c00, c01, c10, c11;
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                int ks = ch * 4 + j;
                uint32_t b00, b01, b10, b11;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 750
                uint32_t kb_addr = kb_base + (uint32_t)(ks * 32);
                asm volatile(
                    "ldmatrix.sync.aligned.x4.m8n8.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                    : "=r"(b00), "=r"(b01), "=r"(b10), "=r"(b11)
                    : "r"(kb_addr)
                );
#else
                int ko0 = k_base + ks * 16 + tid * 2;
                int ko1 = ko0 + 8;
                b00 = *reinterpret_cast<const uint32_t*>(&s_kv[buf][group_id][ko0]);
                b01 = *reinterpret_cast<const uint32_t*>(&s_kv[buf][group_id][ko1]);
                b10 = *reinterpret_cast<const uint32_t*>(&s_kv[buf][group_id + 8][ko0]);
                b11 = *reinterpret_cast<const uint32_t*>(&s_kv[buf][group_id + 8][ko1]);
#endif
                if (j == 0) {
                    mm_mma_m16n8k16_f16_zero(c00, c01, qa0[ks], qa1[ks], qa2[ks], qa3[ks], b00, b01);
                    mm_mma_m16n8k16_f16_zero(c10, c11, qa0[ks], qa1[ks], qa2[ks], qa3[ks], b10, b11);
                } else {
                    mm_mma_m16n8k16_f16_acc(c00, c01, qa0[ks], qa1[ks], qa2[ks], qa3[ks], b00, b01);
                    mm_mma_m16n8k16_f16_acc(c10, c11, qa0[ks], qa1[ks], qa2[ks], qa3[ks], b10, b11);
                }
            }
            float2 t0_01 = __half22float2(*reinterpret_cast<const half2*>(&c00));
            float2 t0_23 = __half22float2(*reinterpret_cast<const half2*>(&c01));
            float2 t1_01 = __half22float2(*reinterpret_cast<const half2*>(&c10));
            float2 t1_23 = __half22float2(*reinterpret_cast<const half2*>(&c11));
            if (ch == 0) {
                s0_01 = t0_01; s0_23 = t0_23; s1_01 = t1_01; s1_23 = t1_23;
            } else {
                s0_01.x += t0_01.x; s0_01.y += t0_01.y;
                s0_23.x += t0_23.x; s0_23.y += t0_23.y;
                s1_01.x += t1_01.x; s1_01.y += t1_01.y;
                s1_23.x += t1_23.x; s1_23.y += t1_23.y;
            }
        }
        int c2_lo = tid ^ ((group_id & 2) << 1);
        int c2_hi = c2_lo ^ 4;
        reinterpret_cast<float2*>(&s_sp[warp][group_id][0])[c2_lo] = s0_01;
        reinterpret_cast<float2*>(&s_sp[warp][group_id + 8][0])[c2_lo] = s0_23;
        reinterpret_cast<float2*>(&s_sp[warp][group_id][0])[c2_hi] = s1_01;
        reinterpret_cast<float2*>(&s_sp[warp][group_id + 8][0])[c2_hi] = s1_23;
        __syncthreads();

        int col0 = tid * 2;
        uint32_t m_lo = (valid_mask >> col0) & 3u;
        uint32_t m_hi = (valid_mask >> (col0 + 8)) & 3u;

        float2 r0_lo = make_float2(0.0f, 0.0f);
        float2 r0_hi = make_float2(0.0f, 0.0f);
        #pragma unroll
        for (int w = 0; w < WPG; ++w) {
            float2 a = reinterpret_cast<const float2*>(&s_sp[sp_off + w][group_id][0])[c2_lo];
            float2 b = reinterpret_cast<const float2*>(&s_sp[sp_off + w][group_id][0])[c2_hi];
            r0_lo.x += a.x; r0_lo.y += a.y;
            r0_hi.x += b.x; r0_hi.y += b.y;
        }
        float sc00 = (m_lo & 1u) ? r0_lo.x : -1e30f;
        float sc01 = (m_lo & 2u) ? r0_lo.y : -1e30f;
        float sc02 = (m_hi & 1u) ? r0_hi.x : -1e30f;
        float sc03 = (m_hi & 2u) ? r0_hi.y : -1e30f;
        float rmax0 = fmaxf(fmaxf(sc00, sc01), fmaxf(sc02, sc03));
        rmax0 = fmaxf(rmax0, __shfl_xor_sync(0xFFFFFFFFu, rmax0, 1));
        rmax0 = fmaxf(rmax0, __shfl_xor_sync(0xFFFFFFFFu, rmax0, 2));
        float m0_cur = __shfl_sync(0xFFFFFFFFu, m_pack, group_id << 2);
        float new_m0 = fmaxf(m0_cur, rmax0);
        float a0_sc = (new_m0 > m0_cur) ? exp2f((m0_cur - new_m0) * 1.44269504f) : 1.0f;
        float p00 = (m_lo & 1u) ? exp2f((sc00 - new_m0) * 1.44269504f) : 0.0f;
        float p01 = (m_lo & 2u) ? exp2f((sc01 - new_m0) * 1.44269504f) : 0.0f;
        float p02 = (m_hi & 1u) ? exp2f((sc02 - new_m0) * 1.44269504f) : 0.0f;
        float p03 = (m_hi & 2u) ? exp2f((sc03 - new_m0) * 1.44269504f) : 0.0f;
        float rsum0 = (p00 + p01) + (p02 + p03);
        rsum0 += __shfl_xor_sync(0xFFFFFFFFu, rsum0, 1);
        rsum0 += __shfl_xor_sync(0xFFFFFFFFu, rsum0, 2);
        if ((tid & 1) == 0) {
            l_pack = fmaf(l_pack, a0_sc, rsum0);
            m_pack = new_m0;
        }
        half2 hp0 = __float22half2_rn(make_float2(p00, p01));
        half2 hp2 = __float22half2_rn(make_float2(p02, p03));
        uint32_t pa0 = *reinterpret_cast<const uint32_t*>(&hp0);
        uint32_t pa2 = *reinterpret_cast<const uint32_t*>(&hp2);

        float2 r1_lo = make_float2(0.0f, 0.0f);
        float2 r1_hi = make_float2(0.0f, 0.0f);
        #pragma unroll
        for (int w = 0; w < WPG; ++w) {
            float2 a = reinterpret_cast<const float2*>(&s_sp[sp_off + w][group_id + 8][0])[c2_lo];
            float2 b = reinterpret_cast<const float2*>(&s_sp[sp_off + w][group_id + 8][0])[c2_hi];
            r1_lo.x += a.x; r1_lo.y += a.y;
            r1_hi.x += b.x; r1_hi.y += b.y;
        }
        float sc10 = (m_lo & 1u) ? r1_lo.x : -1e30f;
        float sc11 = (m_lo & 2u) ? r1_lo.y : -1e30f;
        float sc12 = (m_hi & 1u) ? r1_hi.x : -1e30f;
        float sc13 = (m_hi & 2u) ? r1_hi.y : -1e30f;
        float rmax1 = fmaxf(fmaxf(sc10, sc11), fmaxf(sc12, sc13));
        rmax1 = fmaxf(rmax1, __shfl_xor_sync(0xFFFFFFFFu, rmax1, 1));
        rmax1 = fmaxf(rmax1, __shfl_xor_sync(0xFFFFFFFFu, rmax1, 2));
        float m1_cur = __shfl_sync(0xFFFFFFFFu, m_pack, (group_id << 2) | 1);
        float new_m1 = fmaxf(m1_cur, rmax1);
        float a1_sc = (new_m1 > m1_cur) ? exp2f((m1_cur - new_m1) * 1.44269504f) : 1.0f;
        float p10 = (m_lo & 1u) ? exp2f((sc10 - new_m1) * 1.44269504f) : 0.0f;
        float p11 = (m_lo & 2u) ? exp2f((sc11 - new_m1) * 1.44269504f) : 0.0f;
        float p12 = (m_hi & 1u) ? exp2f((sc12 - new_m1) * 1.44269504f) : 0.0f;
        float p13 = (m_hi & 2u) ? exp2f((sc13 - new_m1) * 1.44269504f) : 0.0f;
        float rsum1 = (p10 + p11) + (p12 + p13);
        rsum1 += __shfl_xor_sync(0xFFFFFFFFu, rsum1, 1);
        rsum1 += __shfl_xor_sync(0xFFFFFFFFu, rsum1, 2);
        if ((tid & 1) == 1) {
            l_pack = fmaf(l_pack, a1_sc, rsum1);
            m_pack = new_m1;
        }
        half2 hp1 = __float22half2_rn(make_float2(p10, p11));
        half2 hp3 = __float22half2_rn(make_float2(p12, p13));
        uint32_t pa1 = *reinterpret_cast<const uint32_t*>(&hp1);
        uint32_t pa3 = *reinterpret_cast<const uint32_t*>(&hp3);

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 750
        int vr = lane & 15;
        int v_sub = lane >> 4;
        uint32_t va_base = static_cast<uint32_t>(__cvta_generic_to_shared(&s_kv[buf][vr][k_base + v_sub * 8]));
        #pragma unroll
        for (int dt = 0; dt < DT_ITERS; ++dt) {
            uint32_t v00, v10, v01, v11;
            asm volatile(
                "ldmatrix.sync.aligned.x4.trans.m8n8.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                : "=r"(v00), "=r"(v10), "=r"(v01), "=r"(v11)
                : "r"(va_base + (uint32_t)(dt * 32))
            );
            int j0 = dt * 2;
            uint32_t d0, d1;
            mm_mma_m16n8k16_f16_zero(d0, d1, pa0, pa1, pa2, pa3, v00, v10);
            float2 f01 = __half22float2(*reinterpret_cast<const half2*>(&d0));
            float2 f23 = __half22float2(*reinterpret_cast<const half2*>(&d1));
            o0[j0] = fmaf(o0[j0], a0_sc, f01.x);
            o1[j0] = fmaf(o1[j0], a0_sc, f01.y);
            o2[j0] = fmaf(o2[j0], a1_sc, f23.x);
            o3[j0] = fmaf(o3[j0], a1_sc, f23.y);
            mm_mma_m16n8k16_f16_zero(d0, d1, pa0, pa1, pa2, pa3, v01, v11);
            f01 = __half22float2(*reinterpret_cast<const half2*>(&d0));
            f23 = __half22float2(*reinterpret_cast<const half2*>(&d1));
            o0[j0 + 1] = fmaf(o0[j0 + 1], a0_sc, f01.x);
            o1[j0 + 1] = fmaf(o1[j0 + 1], a0_sc, f01.y);
            o2[j0 + 1] = fmaf(o2[j0 + 1], a1_sc, f23.x);
            o3[j0 + 1] = fmaf(o3[j0 + 1], a1_sc, f23.y);
        }
#else
        #pragma unroll
        for (int nb = 0; nb < N_BLKS; ++nb) {
            int col = k_base + nb * 8 + group_id;
            half2 vb0 = __halves2half2(s_kv[buf][tid * 2][col], s_kv[buf][tid * 2 + 1][col]);
            half2 vb1 = __halves2half2(s_kv[buf][tid * 2 + 8][col], s_kv[buf][tid * 2 + 9][col]);
            uint32_t b0 = *reinterpret_cast<uint32_t*>(&vb0);
            uint32_t b1 = *reinterpret_cast<uint32_t*>(&vb1);
            uint32_t d0, d1;
            mm_mma_m16n8k16_f16_zero(d0, d1, pa0, pa1, pa2, pa3, b0, b1);
            float2 f01 = __half22float2(*reinterpret_cast<const half2*>(&d0));
            float2 f23 = __half22float2(*reinterpret_cast<const half2*>(&d1));
            o0[nb] = fmaf(o0[nb], a0_sc, f01.x);
            o1[nb] = fmaf(o1[nb], a0_sc, f01.y);
            o2[nb] = fmaf(o2[nb], a1_sc, f23.x);
            o3[nb] = fmaf(o3[nb], a1_sc, f23.y);
        }
#endif
        if (has_next) mm_cp_async_wait0();
        __syncthreads();
    };

    if (s_meta[3] < s_meta[4]) {
        int base = s_meta[0];
        int seq_len = s_meta[1];
        int p_start = s_meta[2];
        int p_beg = p_start + s_meta[3] * 16;
        int p_lim = p_start + s_meta[4] * 16;
        if (p_lim > seq_len) p_lim = seq_len;
        int raw_base = (raw_ring == slot_ctx) ? base : ((base / slot_ctx) * raw_ring);
        const half* kc = k_cache + (size_t)raw_base * 512;
        int rmask = raw_ring - 1;
        bool pow2 = (raw_ring & rmask) == 0;
        auto issue_raw = [&](int dst_buf, int p_base) {
            int tlen = p_lim - p_base;
            if (tlen > 16) tlen = 16;
            int base_slot = (!pow2 && raw_ring >= 16) ? mm_ring_mod(p_base, raw_ring, rmask, false) : 0;
            int tt = threadIdx.x;
            asm volatile("" : "+r"(tt));
            int r0 = tt >> 6;
            int c8 = tt & 63;
            #pragma unroll 1
            for (int k = 0; k < KV_ITERS; ++k) {
                int r = r0 + k * ROW_STEP;
                bool ok = (r < tlen);
                int slot = 0;
                if (ok) {
                    if (pow2) {
                        slot = (p_base + r) & rmask;
                    } else if (raw_ring >= 16) {
                        slot = base_slot + r;
                        if (slot >= raw_ring) slot -= raw_ring;
                    } else {
                        slot = (p_base + r) % raw_ring;
                    }
                }
                mm_cp_async16(&s_kv[dst_buf][r][c8 * 8], kc + (size_t)slot * 512 + c8 * 8, ok);
            }
            mm_cp_async_commit();
        };
        int buf = 0;
        issue_raw(0, p_beg);
        mm_cp_async_wait0();
        __syncthreads();
        for (int p0 = p_beg; p0 < p_lim; p0 += 16) {
            int tile_len = p_lim - p0;
            if (tile_len > 16) tile_len = 16;
            bool has_next = (p0 + 16 < p_lim);
            if (has_next) issue_raw(buf ^ 1, p0 + 16);
            process_tile(buf, (tile_len == 16) ? 0xFFFFu : ((1u << tile_len) - 1u), has_next);
            if (has_next) buf ^= 1;
        }
    }

    if (s_meta[5] < s_meta[6]) {
        int base = s_meta[0];
        int c_tbeg = s_meta[5];
        int c_tend = s_meta[6];
        int c_end = s_meta[7];
        bool do_sparse = (s_meta[8] != 0);
        const half* ck = comp_kv + (size_t)(base / comp_ratio) * 512;
        if constexpr (SPARSE) {
            if (do_sparse) {
                int j_beg = c_tbeg * 16;
                int j_lim = c_tend * 16;
                if (j_lim > topk) j_lim = topk;
                const int* row_idx = topk_idx + (size_t)mr * topk;
                auto issue_sparse = [&](int dst_buf, int j_base) -> uint32_t {
                    int tt = threadIdx.x;
                    asm volatile("" : "+r"(tt));
                    int tl = tt & 31;
                    bool ok_l = (tl < 16) && (j_base + tl < j_lim);
                    int ci_l = ok_l ? __ldg(row_idx + j_base + tl) : -1;
                    int ci_v = (ok_l && (unsigned)ci_l < (unsigned)c_end) ? ci_l : -1;
                    uint32_t vm = __ballot_sync(0xFFFFFFFFu, ci_v >= 0);
                    if (vm != 0u) {
                        int r0 = tt >> 6;
                        int c8 = tt & 63;
                        #pragma unroll 1
                        for (int k = 0; k < KV_ITERS; ++k) {
                            int r = r0 + k * ROW_STEP;
                            int ci = __shfl_sync(0xFFFFFFFFu, ci_v, r);
                            mm_cp_async16(&s_kv[dst_buf][r][c8 * 8], ck + (size_t)(ci >= 0 ? ci : 0) * 512 + c8 * 8, ci >= 0);
                        }
                    }
                    mm_cp_async_commit();
                    return vm;
                };
                int buf = 0;
                uint32_t cur_vm = issue_sparse(0, j_beg);
                mm_cp_async_wait0();
                __syncthreads();
                for (int j0 = j_beg; j0 < j_lim; j0 += 16) {
                    bool has_next = (j0 + 16 < j_lim);
                    uint32_t next_vm = has_next ? issue_sparse(buf ^ 1, j0 + 16) : 0u;
                    if (cur_vm != 0u) {
                        process_tile(buf, cur_vm, has_next);
                    } else if (has_next) {
                        mm_cp_async_wait0();
                        __syncthreads();
                    }
                    if (has_next) buf ^= 1;
                    cur_vm = next_vm;
                }
            }
        }
        if (!do_sparse) {
            int c_beg = c_tbeg * 16;
            int c_lim = c_tend * 16;
            if (c_lim > c_end) c_lim = c_end;
            auto issue_comp = [&](int dst_buf, int c_base) {
                int tlen = c_lim - c_base;
                if (tlen > 16) tlen = 16;
                int tt = threadIdx.x;
                asm volatile("" : "+r"(tt));
                int r0 = tt >> 6;
                int c8 = tt & 63;
                #pragma unroll 1
                for (int k = 0; k < KV_ITERS; ++k) {
                    int r = r0 + k * ROW_STEP;
                    bool ok = (r < tlen);
                    int ci = ok ? (c_base + r) : 0;
                    mm_cp_async16(&s_kv[dst_buf][r][c8 * 8], ck + (size_t)ci * 512 + c8 * 8, ok);
                }
                mm_cp_async_commit();
            };
            int buf = 0;
            issue_comp(0, c_beg);
            mm_cp_async_wait0();
            __syncthreads();
            for (int c0 = c_beg; c0 < c_lim; c0 += 16) {
                int tile_len = c_lim - c0;
                if (tile_len > 16) tile_len = 16;
                bool has_next = (c0 + 16 < c_lim);
                if (has_next) issue_comp(buf ^ 1, c0 + 16);
                process_tile(buf, (tile_len == 16) ? 0xFFFFu : ((1u << tile_len) - 1u), has_next);
                if (has_next) buf ^= 1;
            }
        }
    }

    int ep_t = threadIdx.x;
    asm volatile("" : "+r"(ep_t));
    int ep_warp = ep_t >> 5;
    int ep_lane = ep_t & 31;
    int ep_gid = ep_lane >> 2;
    int ep_tid = ep_lane & 3;
    int ep_hg = (NH_BLK > 1) ? (ep_warp >> 2) : 0;
    int ep_kw = (NH_BLK > 1) ? (ep_warp & 3) : ep_warp;
    int ep_h0 = blockIdx.x * (16 * NH_BLK);
    int ep_mr = blockIdx.y;
    int ep_sp = blockIdx.z;
    asm volatile("" : "+r"(ep_h0), "+r"(ep_mr), "+r"(ep_sp));
    int col_w = ep_kw * D_PER_WARP;
    float l0_v = __shfl_sync(0xFFFFFFFFu, l_pack, ep_gid << 2);
    float l1_v = __shfl_sync(0xFFFFFFFFu, l_pack, (ep_gid << 2) | 1);
    float inv_l0 = (l0_v > 0.0f) ? (1.0f / l0_v) : 0.0f;
    float inv_l1 = (l1_v > 0.0f) ? (1.0f / l1_v) : 0.0f;
    size_t base0 = (((size_t)ep_mr * n_heads + ep_h0 + ep_hg * 16 + ep_gid) * n_splits + ep_sp) * 512 + col_w;
    size_t base1 = (((size_t)ep_mr * n_heads + ep_h0 + ep_hg * 16 + ep_gid + 8) * n_splits + ep_sp) * 512 + col_w;
    half2* po0 = reinterpret_cast<half2*>(g_mm_split_o + base0);
    half2* po1 = reinterpret_cast<half2*>(g_mm_split_o + base1);
    #pragma unroll
    for (int nb = 0; nb < N_BLKS; ++nb) {
        int c2 = nb * 4 + ep_tid;
        po0[c2] = __float22half2_rn(make_float2(o0[nb] * inv_l0, o1[nb] * inv_l0));
        po1[c2] = __float22half2_rn(make_float2(o2[nb] * inv_l1, o3[nb] * inv_l1));
    }
    if (ep_kw == 0 && ep_tid < 2) {
        int hr = ep_gid + (ep_tid << 3);
        size_t ml_idx = (((size_t)ep_mr * n_heads + ep_h0 + ep_hg * 16 + hr) * n_splits + ep_sp) * 2;
        g_mm_split_ml[ml_idx] = m_pack;
        g_mm_split_ml[ml_idx + 1] = l_pack;
    }
}

__global__ __launch_bounds__(256)
void mqa_multi_splitkv_reduce_f16_k(
    half* __restrict__ out,
    int n_heads,
    int n_splits,
    const int* __restrict__ d_pos,
    int rope_dim,
    float rope_theta,
    int rope_orig
) {
    int h = blockIdx.x;
    int mr = blockIdx.y;
    int t = threadIdx.x;
    size_t ml_base = ((size_t)mr * n_heads + h) * n_splits * 2;
    float g_m = -1e30f;
    for (int sp = 0; sp < n_splits; ++sp) {
        float m = g_mm_split_ml[ml_base + sp * 2];
        if (m > g_m) g_m = m;
    }
    float g_l = 0.0f;
    float a0 = 0.0f, a1 = 0.0f;
    size_t o_base = ((size_t)mr * n_heads + h) * n_splits * 512;
    for (int sp = 0; sp < n_splits; ++sp) {
        float m = g_mm_split_ml[ml_base + sp * 2];
        float l = g_mm_split_ml[ml_base + sp * 2 + 1];
        float w = (l > 0.0f) ? (l * exp2f((m - g_m) * 1.44269504f)) : 0.0f;
        g_l += w;
        const half2* po = reinterpret_cast<const half2*>(g_mm_split_o + o_base + (size_t)sp * 512);
        float2 pv = __half22float2(__ldg(po + t));
        a0 = fmaf(pv.x, w, a0);
        a1 = fmaf(pv.y, w, a1);
    }
    float inv = 1.0f / fmaxf(g_l, 1e-20f);
    float ox = a0 * inv, oy = a1 * inv;
    int rope_off2 = (512 - rope_dim) >> 1;
    if (rope_dim > 0 && t >= rope_off2) {
        int pos = d_pos[mr];
        float ang = mm_yarn_angle(pos, t - rope_off2, rope_dim, rope_theta, rope_orig);
        float sn, cs;
        sincosf(ang, &sn, &cs);
        sn = -sn;
        float rx = ox * cs - oy * sn, ry = ox * sn + oy * cs;
        ox = rx; oy = ry;
    }
    half2* oh2 = reinterpret_cast<half2*>(out + ((size_t)mr * n_heads + h) * 512);
    oh2[t] = __float22half2_rn(make_float2(ox, oy));
}

template <int NH_BLK>
__global__ __launch_bounds__((NH_BLK == 4) ? 512 : 256, (NH_BLK == 4) ? 1 : 2)
void mqa_flash_mma_dspark_multi_splitkv_f16_k(
    const half* __restrict__ q,
    const half* __restrict__ k_cache,
    const half* __restrict__ kv_blk,
    const float* __restrict__ attn_sink,
    int n_heads,
    int blk,
    const int* __restrict__ d_slot_base,
    const int* __restrict__ d_pos0,
    int slot_ctx,
    int raw_ring,
    int sliding_window,
    float scale,
    int n_splits
) {
    constexpr int N_WARPS = (NH_BLK == 4) ? 16 : 8;
    constexpr int N_THREADS = N_WARPS * 32;
    constexpr int WPG = N_WARPS / NH_BLK;
    constexpr int D_PER_WARP = 512 / WPG;
    constexpr int K_STEPS = D_PER_WARP / 16;
    constexpr int N_CHUNKS = K_STEPS / 4;
    constexpr int N_BLKS = D_PER_WARP / 8;
    constexpr int DT_ITERS = N_BLKS / 2;
    constexpr int ROW_STEP = N_THREADS >> 6;
    constexpr int KV_ITERS = 16 / ROW_STEP;

    int h0 = blockIdx.x * (16 * NH_BLK);
    int mr = blockIdx.y;
    int sp = blockIdx.z;
    int u = mr / blk;
    int t = threadIdx.x;
    int warp = t >> 5;
    int lane = t & 31;
    int group_id = lane >> 2;
    int tid = lane & 3;
    int hg = (NH_BLK > 1) ? (warp >> 2) : 0;
    int kw = (NH_BLK > 1) ? (warp & 3) : warp;
    int k_base = kw * D_PER_WARP;
    int sp_off = hg * WPG;

    __shared__ alignas(16) half s_kv[2][16][520];
    __shared__ alignas(16) float s_sp_static[(NH_BLK <= 2) ? (N_WARPS * 256) : 1];
    __shared__ int s_meta[8];
    extern __shared__ float s_sp_dyn[];
    float* const s_sp_base = (NH_BLK <= 2) ? s_sp_static : s_sp_dyn;
    auto s_sp = reinterpret_cast<float (*)[16][16]>(s_sp_base);

    if (t == 0) {
        int base = d_slot_base[u];
        int q0 = d_pos0[u];
        int p_start = (sliding_window > 0 && q0 > sliding_window) ? (q0 - sliding_window) : 0;
        int raw_len = q0 - p_start;
        int raw_tiles = (raw_len > 0) ? ((raw_len + 15) >> 4) : 0;
        int blk_tiles = (blk > 0) ? ((blk + 15) >> 4) : 0;
        int tot_tiles = raw_tiles + blk_tiles;
        int t_beg = (tot_tiles * sp) / n_splits;
        int t_end = (tot_tiles * (sp + 1)) / n_splits;
        int r_beg = t_beg;
        int r_end = (t_end < raw_tiles) ? t_end : raw_tiles;
        int b_tbeg = (t_beg > raw_tiles) ? (t_beg - raw_tiles) : 0;
        int b_tend = (t_end > raw_tiles) ? (t_end - raw_tiles) : 0;
        s_meta[0] = base;
        s_meta[1] = q0;
        s_meta[2] = p_start;
        s_meta[3] = r_beg;
        s_meta[4] = r_end;
        s_meta[5] = b_tbeg;
        s_meta[6] = b_tend;
    }

    uint32_t qa0[K_STEPS], qa1[K_STEPS], qa2[K_STEPS], qa3[K_STEPS];
    {
        const half* qr0 = q + ((size_t)mr * n_heads + h0 + hg * 16 + group_id) * 512 + k_base;
        const half* qr1 = q + ((size_t)mr * n_heads + h0 + hg * 16 + group_id + 8) * 512 + k_base;
        #pragma unroll
        for (int ks = 0; ks < K_STEPS; ++ks) {
            int c0 = ks * 16 + tid * 2;
            qa0[ks] = mm_scale_h2_u32(__ldg(reinterpret_cast<const uint32_t*>(qr0 + c0)), scale);
            qa1[ks] = mm_scale_h2_u32(__ldg(reinterpret_cast<const uint32_t*>(qr1 + c0)), scale);
            qa2[ks] = mm_scale_h2_u32(__ldg(reinterpret_cast<const uint32_t*>(qr0 + c0 + 8)), scale);
            qa3[ks] = mm_scale_h2_u32(__ldg(reinterpret_cast<const uint32_t*>(qr1 + c0 + 8)), scale);
        }
    }
    float m_pack = (sp == 0 && attn_sink) ? __ldg(attn_sink + h0 + hg * 16 + group_id + ((tid & 1) << 3)) : -1e30f;
    float l_pack = (sp == 0 && attn_sink) ? 1.0f : 0.0f;

    float o0[N_BLKS], o1[N_BLKS], o2[N_BLKS], o3[N_BLKS];
    #pragma unroll
    for (int nb = 0; nb < N_BLKS; ++nb) {
        o0[nb] = 0.0f; o1[nb] = 0.0f; o2[nb] = 0.0f; o3[nb] = 0.0f;
    }
    __syncthreads();

    auto process_tile = [&](int buf, uint32_t valid_mask, bool has_next) {
        float2 s0_01 = make_float2(0.0f, 0.0f);
        float2 s0_23 = make_float2(0.0f, 0.0f);
        float2 s1_01 = make_float2(0.0f, 0.0f);
        float2 s1_23 = make_float2(0.0f, 0.0f);
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 750
        int kr = (lane & 7) + ((lane >> 4) << 3);
        int kc_o = ((lane >> 3) & 1) << 3;
        uint32_t kb_base = static_cast<uint32_t>(__cvta_generic_to_shared(&s_kv[buf][kr][k_base + kc_o]));
#endif
        #pragma unroll
        for (int ch = 0; ch < N_CHUNKS; ++ch) {
            uint32_t c00, c01, c10, c11;
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                int ks = ch * 4 + j;
                uint32_t b00, b01, b10, b11;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 750
                uint32_t kb_addr = kb_base + (uint32_t)(ks * 32);
                asm volatile(
                    "ldmatrix.sync.aligned.x4.m8n8.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                    : "=r"(b00), "=r"(b01), "=r"(b10), "=r"(b11)
                    : "r"(kb_addr)
                );
#else
                int ko0 = k_base + ks * 16 + tid * 2;
                int ko1 = ko0 + 8;
                b00 = *reinterpret_cast<const uint32_t*>(&s_kv[buf][group_id][ko0]);
                b01 = *reinterpret_cast<const uint32_t*>(&s_kv[buf][group_id][ko1]);
                b10 = *reinterpret_cast<const uint32_t*>(&s_kv[buf][group_id + 8][ko0]);
                b11 = *reinterpret_cast<const uint32_t*>(&s_kv[buf][group_id + 8][ko1]);
#endif
                if (j == 0) {
                    mm_mma_m16n8k16_f16_zero(c00, c01, qa0[ks], qa1[ks], qa2[ks], qa3[ks], b00, b01);
                    mm_mma_m16n8k16_f16_zero(c10, c11, qa0[ks], qa1[ks], qa2[ks], qa3[ks], b10, b11);
                } else {
                    mm_mma_m16n8k16_f16_acc(c00, c01, qa0[ks], qa1[ks], qa2[ks], qa3[ks], b00, b01);
                    mm_mma_m16n8k16_f16_acc(c10, c11, qa0[ks], qa1[ks], qa2[ks], qa3[ks], b10, b11);
                }
            }
            float2 t0_01 = __half22float2(*reinterpret_cast<const half2*>(&c00));
            float2 t0_23 = __half22float2(*reinterpret_cast<const half2*>(&c01));
            float2 t1_01 = __half22float2(*reinterpret_cast<const half2*>(&c10));
            float2 t1_23 = __half22float2(*reinterpret_cast<const half2*>(&c11));
            if (ch == 0) {
                s0_01 = t0_01; s0_23 = t0_23; s1_01 = t1_01; s1_23 = t1_23;
            } else {
                s0_01.x += t0_01.x; s0_01.y += t0_01.y;
                s0_23.x += t0_23.x; s0_23.y += t0_23.y;
                s1_01.x += t1_01.x; s1_01.y += t1_01.y;
                s1_23.x += t1_23.x; s1_23.y += t1_23.y;
            }
        }
        int c2_lo = tid ^ ((group_id & 2) << 1);
        int c2_hi = c2_lo ^ 4;
        reinterpret_cast<float2*>(&s_sp[warp][group_id][0])[c2_lo] = s0_01;
        reinterpret_cast<float2*>(&s_sp[warp][group_id + 8][0])[c2_lo] = s0_23;
        reinterpret_cast<float2*>(&s_sp[warp][group_id][0])[c2_hi] = s1_01;
        reinterpret_cast<float2*>(&s_sp[warp][group_id + 8][0])[c2_hi] = s1_23;
        __syncthreads();

        int col0 = tid * 2;
        uint32_t m_lo = (valid_mask >> col0) & 3u;
        uint32_t m_hi = (valid_mask >> (col0 + 8)) & 3u;

        float2 r0_lo = make_float2(0.0f, 0.0f);
        float2 r0_hi = make_float2(0.0f, 0.0f);
        #pragma unroll
        for (int w = 0; w < WPG; ++w) {
            float2 a = reinterpret_cast<const float2*>(&s_sp[sp_off + w][group_id][0])[c2_lo];
            float2 b = reinterpret_cast<const float2*>(&s_sp[sp_off + w][group_id][0])[c2_hi];
            r0_lo.x += a.x; r0_lo.y += a.y;
            r0_hi.x += b.x; r0_hi.y += b.y;
        }
        float sc00 = (m_lo & 1u) ? r0_lo.x : -1e30f;
        float sc01 = (m_lo & 2u) ? r0_lo.y : -1e30f;
        float sc02 = (m_hi & 1u) ? r0_hi.x : -1e30f;
        float sc03 = (m_hi & 2u) ? r0_hi.y : -1e30f;
        float rmax0 = fmaxf(fmaxf(sc00, sc01), fmaxf(sc02, sc03));
        rmax0 = fmaxf(rmax0, __shfl_xor_sync(0xFFFFFFFFu, rmax0, 1));
        rmax0 = fmaxf(rmax0, __shfl_xor_sync(0xFFFFFFFFu, rmax0, 2));
        float m0_cur = __shfl_sync(0xFFFFFFFFu, m_pack, group_id << 2);
        float new_m0 = fmaxf(m0_cur, rmax0);
        float a0_sc = (new_m0 > m0_cur) ? exp2f((m0_cur - new_m0) * 1.44269504f) : 1.0f;
        float p00 = (m_lo & 1u) ? exp2f((sc00 - new_m0) * 1.44269504f) : 0.0f;
        float p01 = (m_lo & 2u) ? exp2f((sc01 - new_m0) * 1.44269504f) : 0.0f;
        float p02 = (m_hi & 1u) ? exp2f((sc02 - new_m0) * 1.44269504f) : 0.0f;
        float p03 = (m_hi & 2u) ? exp2f((sc03 - new_m0) * 1.44269504f) : 0.0f;
        float rsum0 = (p00 + p01) + (p02 + p03);
        rsum0 += __shfl_xor_sync(0xFFFFFFFFu, rsum0, 1);
        rsum0 += __shfl_xor_sync(0xFFFFFFFFu, rsum0, 2);
        if ((tid & 1) == 0) {
            l_pack = fmaf(l_pack, a0_sc, rsum0);
            m_pack = new_m0;
        }
        half2 hp0 = __float22half2_rn(make_float2(p00, p01));
        half2 hp2 = __float22half2_rn(make_float2(p02, p03));
        uint32_t pa0 = *reinterpret_cast<const uint32_t*>(&hp0);
        uint32_t pa2 = *reinterpret_cast<const uint32_t*>(&hp2);

        float2 r1_lo = make_float2(0.0f, 0.0f);
        float2 r1_hi = make_float2(0.0f, 0.0f);
        #pragma unroll
        for (int w = 0; w < WPG; ++w) {
            float2 a = reinterpret_cast<const float2*>(&s_sp[sp_off + w][group_id + 8][0])[c2_lo];
            float2 b = reinterpret_cast<const float2*>(&s_sp[sp_off + w][group_id + 8][0])[c2_hi];
            r1_lo.x += a.x; r1_lo.y += a.y;
            r1_hi.x += b.x; r1_hi.y += b.y;
        }
        float sc10 = (m_lo & 1u) ? r1_lo.x : -1e30f;
        float sc11 = (m_lo & 2u) ? r1_lo.y : -1e30f;
        float sc12 = (m_hi & 1u) ? r1_hi.x : -1e30f;
        float sc13 = (m_hi & 2u) ? r1_hi.y : -1e30f;
        float rmax1 = fmaxf(fmaxf(sc10, sc11), fmaxf(sc12, sc13));
        rmax1 = fmaxf(rmax1, __shfl_xor_sync(0xFFFFFFFFu, rmax1, 1));
        rmax1 = fmaxf(rmax1, __shfl_xor_sync(0xFFFFFFFFu, rmax1, 2));
        float m1_cur = __shfl_sync(0xFFFFFFFFu, m_pack, (group_id << 2) | 1);
        float new_m1 = fmaxf(m1_cur, rmax1);
        float a1_sc = (new_m1 > m1_cur) ? exp2f((m1_cur - new_m1) * 1.44269504f) : 1.0f;
        float p10 = (m_lo & 1u) ? exp2f((sc10 - new_m1) * 1.44269504f) : 0.0f;
        float p11 = (m_lo & 2u) ? exp2f((sc11 - new_m1) * 1.44269504f) : 0.0f;
        float p12 = (m_hi & 1u) ? exp2f((sc12 - new_m1) * 1.44269504f) : 0.0f;
        float p13 = (m_hi & 2u) ? exp2f((sc13 - new_m1) * 1.44269504f) : 0.0f;
        float rsum1 = (p10 + p11) + (p12 + p13);
        rsum1 += __shfl_xor_sync(0xFFFFFFFFu, rsum1, 1);
        rsum1 += __shfl_xor_sync(0xFFFFFFFFu, rsum1, 2);
        if ((tid & 1) == 1) {
            l_pack = fmaf(l_pack, a1_sc, rsum1);
            m_pack = new_m1;
        }
        half2 hp1 = __float22half2_rn(make_float2(p10, p11));
        half2 hp3 = __float22half2_rn(make_float2(p12, p13));
        uint32_t pa1 = *reinterpret_cast<const uint32_t*>(&hp1);
        uint32_t pa3 = *reinterpret_cast<const uint32_t*>(&hp3);

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 750
        int vr = lane & 15;
        int v_sub = lane >> 4;
        uint32_t va_base = static_cast<uint32_t>(__cvta_generic_to_shared(&s_kv[buf][vr][k_base + v_sub * 8]));
        #pragma unroll
        for (int dt = 0; dt < DT_ITERS; ++dt) {
            uint32_t v00, v10, v01, v11;
            asm volatile(
                "ldmatrix.sync.aligned.x4.trans.m8n8.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                : "=r"(v00), "=r"(v10), "=r"(v01), "=r"(v11)
                : "r"(va_base + (uint32_t)(dt * 32))
            );
            int j0 = dt * 2;
            uint32_t d0, d1;
            mm_mma_m16n8k16_f16_zero(d0, d1, pa0, pa1, pa2, pa3, v00, v10);
            float2 f01 = __half22float2(*reinterpret_cast<const half2*>(&d0));
            float2 f23 = __half22float2(*reinterpret_cast<const half2*>(&d1));
            o0[j0] = fmaf(o0[j0], a0_sc, f01.x);
            o1[j0] = fmaf(o1[j0], a0_sc, f01.y);
            o2[j0] = fmaf(o2[j0], a1_sc, f23.x);
            o3[j0] = fmaf(o3[j0], a1_sc, f23.y);
            mm_mma_m16n8k16_f16_zero(d0, d1, pa0, pa1, pa2, pa3, v01, v11);
            f01 = __half22float2(*reinterpret_cast<const half2*>(&d0));
            f23 = __half22float2(*reinterpret_cast<const half2*>(&d1));
            o0[j0 + 1] = fmaf(o0[j0 + 1], a0_sc, f01.x);
            o1[j0 + 1] = fmaf(o1[j0 + 1], a0_sc, f01.y);
            o2[j0 + 1] = fmaf(o2[j0 + 1], a1_sc, f23.x);
            o3[j0 + 1] = fmaf(o3[j0 + 1], a1_sc, f23.y);
        }
#else
        #pragma unroll
        for (int nb = 0; nb < N_BLKS; ++nb) {
            int col = k_base + nb * 8 + group_id;
            half2 vb0 = __halves2half2(s_kv[buf][tid * 2][col], s_kv[buf][tid * 2 + 1][col]);
            half2 vb1 = __halves2half2(s_kv[buf][tid * 2 + 8][col], s_kv[buf][tid * 2 + 9][col]);
            uint32_t b0 = *reinterpret_cast<uint32_t*>(&vb0);
            uint32_t b1 = *reinterpret_cast<uint32_t*>(&vb1);
            uint32_t d0, d1;
            mm_mma_m16n8k16_f16_zero(d0, d1, pa0, pa1, pa2, pa3, b0, b1);
            float2 f01 = __half22float2(*reinterpret_cast<const half2*>(&d0));
            float2 f23 = __half22float2(*reinterpret_cast<const half2*>(&d1));
            o0[nb] = fmaf(o0[nb], a0_sc, f01.x);
            o1[nb] = fmaf(o1[nb], a0_sc, f01.y);
            o2[nb] = fmaf(o2[nb], a1_sc, f23.x);
            o3[nb] = fmaf(o3[nb], a1_sc, f23.y);
        }
#endif
        if (has_next) mm_cp_async_wait0();
        __syncthreads();
    };

    if (s_meta[3] < s_meta[4]) {
        int base = s_meta[0];
        int q0 = s_meta[1];
        int p_start = s_meta[2];
        int p_beg = p_start + s_meta[3] * 16;
        int p_lim = p_start + s_meta[4] * 16;
        if (p_lim > q0) p_lim = q0;
        int raw_base = (raw_ring == slot_ctx) ? base : ((base / slot_ctx) * raw_ring);
        const half* kc = k_cache + (size_t)raw_base * 512;
        int rmask = raw_ring - 1;
        bool pow2 = (raw_ring & rmask) == 0;
        auto issue_raw = [&](int dst_buf, int p_base) {
            int tlen = p_lim - p_base;
            if (tlen > 16) tlen = 16;
            int base_slot = (!pow2 && raw_ring >= 16) ? mm_ring_mod(p_base, raw_ring, rmask, false) : 0;
            int tt = threadIdx.x;
            asm volatile("" : "+r"(tt));
            int r0 = tt >> 6;
            int c8 = tt & 63;
            #pragma unroll 1
            for (int k = 0; k < KV_ITERS; ++k) {
                int r = r0 + k * ROW_STEP;
                bool ok = (r < tlen);
                int slot = 0;
                if (ok) {
                    if (pow2) {
                        slot = (p_base + r) & rmask;
                    } else if (raw_ring >= 16) {
                        slot = base_slot + r;
                        if (slot >= raw_ring) slot -= raw_ring;
                    } else {
                        slot = (p_base + r) % raw_ring;
                    }
                }
                mm_cp_async16(&s_kv[dst_buf][r][c8 * 8], kc + (size_t)slot * 512 + c8 * 8, ok);
            }
            mm_cp_async_commit();
        };
        int buf = 0;
        issue_raw(0, p_beg);
        mm_cp_async_wait0();
        __syncthreads();
        for (int p0 = p_beg; p0 < p_lim; p0 += 16) {
            int tile_len = p_lim - p0;
            if (tile_len > 16) tile_len = 16;
            bool has_next = (p0 + 16 < p_lim);
            if (has_next) issue_raw(buf ^ 1, p0 + 16);
            process_tile(buf, (tile_len == 16) ? 0xFFFFu : ((1u << tile_len) - 1u), has_next);
            if (has_next) buf ^= 1;
        }
    }

    if (s_meta[5] < s_meta[6]) {
        int b_beg = s_meta[5] * 16;
        int b_lim = s_meta[6] * 16;
        if (b_lim > blk) b_lim = blk;
        const half* kb = kv_blk + (size_t)(u * blk) * 512;
        auto issue_blk = [&](int dst_buf, int b_base) {
            int blen = b_lim - b_base;
            if (blen > 16) blen = 16;
            int tt = threadIdx.x;
            asm volatile("" : "+r"(tt));
            int r0 = tt >> 6;
            int c8 = tt & 63;
            #pragma unroll 1
            for (int k = 0; k < KV_ITERS; ++k) {
                int r = r0 + k * ROW_STEP;
                bool ok = (r < blen);
                mm_cp_async16(&s_kv[dst_buf][r][c8 * 8], kb + (size_t)(ok ? (b_base + r) : 0) * 512 + c8 * 8, ok);
            }
            mm_cp_async_commit();
        };
        int buf = 0;
        issue_blk(0, b_beg);
        mm_cp_async_wait0();
        __syncthreads();
        for (int b0 = b_beg; b0 < b_lim; b0 += 16) {
            int blen = b_lim - b0;
            if (blen > 16) blen = 16;
            bool has_next = (b0 + 16 < b_lim);
            if (has_next) issue_blk(buf ^ 1, b0 + 16);
            process_tile(buf, (blen == 16) ? 0xFFFFu : ((1u << blen) - 1u), has_next);
            if (has_next) buf ^= 1;
        }
    }

    int ep_t = threadIdx.x;
    asm volatile("" : "+r"(ep_t));
    int ep_warp = ep_t >> 5;
    int ep_lane = ep_t & 31;
    int ep_gid = ep_lane >> 2;
    int ep_tid = ep_lane & 3;
    int ep_hg = (NH_BLK > 1) ? (ep_warp >> 2) : 0;
    int ep_kw = (NH_BLK > 1) ? (ep_warp & 3) : ep_warp;
    int ep_h0 = blockIdx.x * (16 * NH_BLK);
    int ep_mr = blockIdx.y;
    int ep_sp = blockIdx.z;
    asm volatile("" : "+r"(ep_h0), "+r"(ep_mr), "+r"(ep_sp));
    int col_w = ep_kw * D_PER_WARP;
    float l0_v = __shfl_sync(0xFFFFFFFFu, l_pack, ep_gid << 2);
    float l1_v = __shfl_sync(0xFFFFFFFFu, l_pack, (ep_gid << 2) | 1);
    float inv_l0 = (l0_v > 0.0f) ? (1.0f / l0_v) : 0.0f;
    float inv_l1 = (l1_v > 0.0f) ? (1.0f / l1_v) : 0.0f;
    size_t base0 = (((size_t)ep_mr * n_heads + ep_h0 + ep_hg * 16 + ep_gid) * n_splits + ep_sp) * 512 + col_w;
    size_t base1 = (((size_t)ep_mr * n_heads + ep_h0 + ep_hg * 16 + ep_gid + 8) * n_splits + ep_sp) * 512 + col_w;
    half2* po0 = reinterpret_cast<half2*>(g_mm_split_o + base0);
    half2* po1 = reinterpret_cast<half2*>(g_mm_split_o + base1);
    #pragma unroll
    for (int nb = 0; nb < N_BLKS; ++nb) {
        int c2 = nb * 4 + ep_tid;
        po0[c2] = __float22half2_rn(make_float2(o0[nb] * inv_l0, o1[nb] * inv_l0));
        po1[c2] = __float22half2_rn(make_float2(o2[nb] * inv_l1, o3[nb] * inv_l1));
    }
    if (ep_kw == 0 && ep_tid < 2) {
        int hr = ep_gid + (ep_tid << 3);
        size_t ml_idx = (((size_t)ep_mr * n_heads + ep_h0 + ep_hg * 16 + hr) * n_splits + ep_sp) * 2;
        g_mm_split_ml[ml_idx] = m_pack;
        g_mm_split_ml[ml_idx + 1] = l_pack;
    }
}

__global__ __launch_bounds__(256)
void mqa_dspark_multi_splitkv_reduce_f16_k(
    half* __restrict__ out,
    int n_heads,
    int blk,
    int n_splits,
    const int* __restrict__ d_pos0,
    int rope_dim,
    float rope_theta,
    int rope_shift
) {
    int h = blockIdx.x;
    int mr = blockIdx.y;
    int u = mr / blk;
    int t = threadIdx.x;
    size_t ml_base = ((size_t)mr * n_heads + h) * n_splits * 2;
    float g_m = -1e30f;
    for (int sp = 0; sp < n_splits; ++sp) {
        float m = g_mm_split_ml[ml_base + sp * 2];
        if (m > g_m) g_m = m;
    }
    float g_l = 0.0f;
    float a0 = 0.0f, a1 = 0.0f;
    size_t o_base = ((size_t)mr * n_heads + h) * n_splits * 512;
    for (int sp = 0; sp < n_splits; ++sp) {
        float m = g_mm_split_ml[ml_base + sp * 2];
        float l = g_mm_split_ml[ml_base + sp * 2 + 1];
        float w = (l > 0.0f) ? (l * exp2f((m - g_m) * 1.44269504f)) : 0.0f;
        g_l += w;
        const half2* po = reinterpret_cast<const half2*>(g_mm_split_o + o_base + (size_t)sp * 512);
        float2 pv = __half22float2(__ldg(po + t));
        a0 = fmaf(pv.x, w, a0);
        a1 = fmaf(pv.y, w, a1);
    }
    float inv = 1.0f / fmaxf(g_l, 1e-20f);
    float ox = a0 * inv, oy = a1 * inv;
    int rope_off2 = (512 - rope_dim) >> 1;
    if (rope_dim > 0 && t >= rope_off2) {
        int q0 = d_pos0[u];
        int rp = q0 + rope_shift;
        if (rp < 0) rp = 0;
        int pos = rp + (mr - u * blk);
        float ang = mm_yarn_angle(pos, t - rope_off2, rope_dim, rope_theta, 0);
        float sn, cs;
        sincosf(ang, &sn, &cs);
        sn = -sn;
        float rx = ox * cs - oy * sn, ry = ox * sn + oy * cs;
        ox = rx; oy = ry;
    }
    half2* oh2 = reinterpret_cast<half2*>(out + ((size_t)mr * n_heads + h) * 512);
    oh2[t] = __float22half2_rn(make_float2(ox, oy));
}

template <int TAG, typename KernelFn>
static inline bool mm_ensure_smem_attr(KernelFn fn, int smem_bytes) {
    static std::once_flag once[16];
    static bool ok[16] = {};
    int dev = 0;
    cudaGetDevice(&dev);
    int dslot = (dev >= 0 && dev < 16) ? dev : 0;
    std::call_once(once[dslot], [&]() {
        cudaError_t err = cudaFuncSetAttribute(
            fn,
            cudaFuncAttributeMaxDynamicSharedMemorySize,
            smem_bytes
        );
        if (err != cudaSuccess) (void)cudaGetLastError();
        ok[dslot] = (err == cudaSuccess);
    });
    return ok[dslot];
}

extern "C" {

void rad_cuda_mqa_attn_sink_causal_multi_f16(
    const half* q, const half* k_cache, const half* comp_kv, const float* attn_sink,
    half* out, int M, int n_heads, const int* d_slot_base, const int* d_pos,
    int slot_ctx, int raw_ring, int sliding_window, int comp_ratio, float scale,
    int rope_dim, float rope_theta, int rope_orig, cudaStream_t stream
) {
    if (M <= 0 || n_heads <= 0) return;
    int max_raw = (sliding_window > 0 && sliding_window < slot_ctx) ? sliding_window : slot_ctx;
    int max_comp = (comp_kv != nullptr && comp_ratio > 0) ? (slot_ctx / comp_ratio) : 0;
    int max_kv = max_raw + max_comp;
    if ((n_heads % 64) == 0) {
        int base64 = (n_heads / 64) * M;
        if (base64 >= 28) {
            if (rope_dim <= 128 && mm_ensure_smem_attr<0>(mqa_flash_mma_causal_multi_f16_k<4, false>, 16384)) {
                mqa_flash_mma_causal_multi_f16_k<4, false><<<dim3(n_heads / 64, M), 512, 16384, stream>>>(
                    q, k_cache, comp_kv, nullptr, attn_sink, out, n_heads, d_slot_base, d_pos,
                    slot_ctx, raw_ring, sliding_window, comp_ratio, 0, scale, rope_dim, rope_theta, rope_orig
                );
                return;
            }
        } else if (base64 >= 8) {
            int n_splits = 48 / base64;
            if (n_splits > 4) n_splits = 4;
            int max_sp = MM_SPLIT_CAP / (M * n_heads);
            if (n_splits > max_sp) n_splits = max_sp;
            if (max_kv >= 256 && n_splits > 1 && mm_ensure_smem_attr<2>(mqa_flash_mma_causal_multi_splitkv_f16_k<4, false>, 16384)) {
                mqa_flash_mma_causal_multi_splitkv_f16_k<4, false><<<dim3(n_heads / 64, M, n_splits), 512, 16384, stream>>>(
                    q, k_cache, comp_kv, nullptr, attn_sink, n_heads, d_slot_base, d_pos,
                    slot_ctx, raw_ring, sliding_window, comp_ratio, 0, scale, n_splits
                );
                mqa_multi_splitkv_reduce_f16_k<<<dim3(n_heads, M), 256, 0, stream>>>(
                    out, n_heads, n_splits, d_pos, rope_dim, rope_theta, rope_orig
                );
                return;
            }
            if (rope_dim <= 128 && mm_ensure_smem_attr<0>(mqa_flash_mma_causal_multi_f16_k<4, false>, 16384)) {
                mqa_flash_mma_causal_multi_f16_k<4, false><<<dim3(n_heads / 64, M), 512, 16384, stream>>>(
                    q, k_cache, comp_kv, nullptr, attn_sink, out, n_heads, d_slot_base, d_pos,
                    slot_ctx, raw_ring, sliding_window, comp_ratio, 0, scale, rope_dim, rope_theta, rope_orig
                );
                return;
            }
        }
    }
    if ((n_heads % 32) == 0 && max_kv >= 256) {
        int base32 = (n_heads / 32) * M;
        if (base32 >= 8 && base32 < 48) {
            int n_splits = 48 / base32;
            int max_sp = MM_SPLIT_CAP / (M * n_heads);
            if (n_splits > max_sp) n_splits = max_sp;
            if (n_splits > 16) n_splits = 16;
            if (n_splits > 1) {
                mqa_flash_mma_causal_multi_splitkv_f16_k<2, false><<<dim3(n_heads / 32, M, n_splits), 256, 0, stream>>>(
                    q, k_cache, comp_kv, nullptr, attn_sink, n_heads, d_slot_base, d_pos,
                    slot_ctx, raw_ring, sliding_window, comp_ratio, 0, scale, n_splits
                );
                mqa_multi_splitkv_reduce_f16_k<<<dim3(n_heads, M), 256, 0, stream>>>(
                    out, n_heads, n_splits, d_pos, rope_dim, rope_theta, rope_orig
                );
                return;
            }
        }
    }
    if ((n_heads % 16) == 0 && (comp_kv != nullptr || sliding_window == 0)) {
        int base_ctas = (n_heads / 16) * M;
        if (base_ctas < 48) {
            int n_splits = (48 + base_ctas - 1) / base_ctas;
            int max_sp = MM_SPLIT_CAP / (M * n_heads);
            if (n_splits > max_sp) n_splits = max_sp;
            if (n_splits > 24) n_splits = 24;
            if (n_splits > 1) {
                mqa_flash_mma_causal_multi_splitkv_f16_k<1, false><<<dim3(n_heads / 16, M, n_splits), 256, 0, stream>>>(
                    q, k_cache, comp_kv, nullptr, attn_sink, n_heads, d_slot_base, d_pos,
                    slot_ctx, raw_ring, sliding_window, comp_ratio, 0, scale, n_splits
                );
                mqa_multi_splitkv_reduce_f16_k<<<dim3(n_heads, M), 256, 0, stream>>>(
                    out, n_heads, n_splits, d_pos, rope_dim, rope_theta, rope_orig
                );
                return;
            }
        }
    }
    if (rope_dim <= 128 && (n_heads % 32) == 0 && (n_heads / 32) * M >= 48) {
        mqa_flash_mma_causal_multi_f16_k<2, false><<<dim3(n_heads / 32, M), 256, 0, stream>>>(
            q, k_cache, comp_kv, nullptr, attn_sink, out, n_heads, d_slot_base, d_pos,
            slot_ctx, raw_ring, sliding_window, comp_ratio, 0, scale, rope_dim, rope_theta, rope_orig
        );
        return;
    }
    if (rope_dim <= 128 && (n_heads % 16) == 0) {
        mqa_flash_mma_causal_multi_f16_k<1, false><<<dim3(n_heads / 16, M), 256, 0, stream>>>(
            q, k_cache, comp_kv, nullptr, attn_sink, out, n_heads, d_slot_base, d_pos,
            slot_ctx, raw_ring, sliding_window, comp_ratio, 0, scale, rope_dim, rope_theta, rope_orig
        );
        return;
    }
    if ((n_heads % 4) == 0 && (n_heads / 8) * M < 48) {
        mqa_attn_sink_causal_multi_f16_k<4><<<dim3(n_heads / 4, M), 256, 0, stream>>>(
            q, k_cache, comp_kv, attn_sink, out, n_heads, d_slot_base, d_pos,
            slot_ctx, raw_ring, sliding_window, comp_ratio, scale, rope_dim, rope_theta, rope_orig
        );
        return;
    }
    if ((n_heads % 8) == 0) {
        mqa_attn_sink_causal_multi_f16_k<8><<<dim3(n_heads / 8, M), 256, 0, stream>>>(
            q, k_cache, comp_kv, attn_sink, out, n_heads, d_slot_base, d_pos,
            slot_ctx, raw_ring, sliding_window, comp_ratio, scale, rope_dim, rope_theta, rope_orig
        );
    } else {
        mqa_attn_sink_causal_multi_f16_k<4><<<dim3(n_heads / 4, M), 256, 0, stream>>>(
            q, k_cache, comp_kv, attn_sink, out, n_heads, d_slot_base, d_pos,
            slot_ctx, raw_ring, sliding_window, comp_ratio, scale, rope_dim, rope_theta, rope_orig
        );
    }
}

void rad_cuda_mqa_attn_sink_sparse_multi_f16(
    const half* q, const half* k_cache, const half* comp_kv, const int* topk_idx, const float* attn_sink,
    half* out, int M, int n_heads, const int* d_slot_base, const int* d_pos,
    int slot_ctx, int raw_ring, int sliding_window, int comp_ratio, int topk, float scale,
    int rope_dim, float rope_theta, int rope_orig, cudaStream_t stream
) {
    if (M <= 0 || n_heads <= 0) return;
    static const int sp_nh2 = []() {
        const char* e = std::getenv("RAD_MQA_SP_NH2");
        return (e != nullptr) ? ((std::atoi(e) != 0) ? 1 : 0) : 1;
    }();
    if (sp_nh2 && rope_dim <= 128 && (n_heads % 64) == 0 && M >= 20 && M <= 36) {
        mqa_flash_mma_causal_multi_f16_k<2, true><<<dim3(n_heads / 32, M), 256, 0, stream>>>(
            q, k_cache, comp_kv, topk_idx, attn_sink, out, n_heads, d_slot_base, d_pos,
            slot_ctx, raw_ring, sliding_window, comp_ratio, topk, scale, rope_dim, rope_theta, rope_orig
        );
        return;
    }
    int max_raw = (sliding_window > 0 && sliding_window < slot_ctx) ? sliding_window : slot_ctx;
    int c_max = (comp_kv != nullptr && comp_ratio > 0) ? (slot_ctx / comp_ratio) : 0;
    int max_comp = (topk > 0 && c_max > topk) ? topk : c_max;
    int max_kv = max_raw + max_comp;
    if ((n_heads % 64) == 0) {
        int base64 = (n_heads / 64) * M;
        if (base64 >= 28) {
            if (rope_dim <= 128 && mm_ensure_smem_attr<1>(mqa_flash_mma_causal_multi_f16_k<4, true>, 16384)) {
                mqa_flash_mma_causal_multi_f16_k<4, true><<<dim3(n_heads / 64, M), 512, 16384, stream>>>(
                    q, k_cache, comp_kv, topk_idx, attn_sink, out, n_heads, d_slot_base, d_pos,
                    slot_ctx, raw_ring, sliding_window, comp_ratio, topk, scale, rope_dim, rope_theta, rope_orig
                );
                return;
            }
        } else if (base64 >= 8) {
            int n_splits = 48 / base64;
            if (n_splits > 4) n_splits = 4;
            int max_sp = MM_SPLIT_CAP / (M * n_heads);
            if (n_splits > max_sp) n_splits = max_sp;
            if (max_kv >= 256 && n_splits > 1 && mm_ensure_smem_attr<3>(mqa_flash_mma_causal_multi_splitkv_f16_k<4, true>, 16384)) {
                mqa_flash_mma_causal_multi_splitkv_f16_k<4, true><<<dim3(n_heads / 64, M, n_splits), 512, 16384, stream>>>(
                    q, k_cache, comp_kv, topk_idx, attn_sink, n_heads, d_slot_base, d_pos,
                    slot_ctx, raw_ring, sliding_window, comp_ratio, topk, scale, n_splits
                );
                mqa_multi_splitkv_reduce_f16_k<<<dim3(n_heads, M), 256, 0, stream>>>(
                    out, n_heads, n_splits, d_pos, rope_dim, rope_theta, rope_orig
                );
                return;
            }
            if (rope_dim <= 128 && mm_ensure_smem_attr<1>(mqa_flash_mma_causal_multi_f16_k<4, true>, 16384)) {
                mqa_flash_mma_causal_multi_f16_k<4, true><<<dim3(n_heads / 64, M), 512, 16384, stream>>>(
                    q, k_cache, comp_kv, topk_idx, attn_sink, out, n_heads, d_slot_base, d_pos,
                    slot_ctx, raw_ring, sliding_window, comp_ratio, topk, scale, rope_dim, rope_theta, rope_orig
                );
                return;
            }
        }
    }
    if ((n_heads % 32) == 0 && max_kv >= 256) {
        int base32 = (n_heads / 32) * M;
        if (base32 >= 8 && base32 < 48) {
            int n_splits = 48 / base32;
            int max_sp = MM_SPLIT_CAP / (M * n_heads);
            if (n_splits > max_sp) n_splits = max_sp;
            if (n_splits > 16) n_splits = 16;
            if (n_splits > 1) {
                mqa_flash_mma_causal_multi_splitkv_f16_k<2, true><<<dim3(n_heads / 32, M, n_splits), 256, 0, stream>>>(
                    q, k_cache, comp_kv, topk_idx, attn_sink, n_heads, d_slot_base, d_pos,
                    slot_ctx, raw_ring, sliding_window, comp_ratio, topk, scale, n_splits
                );
                mqa_multi_splitkv_reduce_f16_k<<<dim3(n_heads, M), 256, 0, stream>>>(
                    out, n_heads, n_splits, d_pos, rope_dim, rope_theta, rope_orig
                );
                return;
            }
        }
    }
    if ((n_heads % 16) == 0 && (comp_kv != nullptr || sliding_window == 0)) {
        int base_ctas = (n_heads / 16) * M;
        if (base_ctas < 48) {
            int n_splits = (48 + base_ctas - 1) / base_ctas;
            int max_sp = MM_SPLIT_CAP / (M * n_heads);
            if (n_splits > max_sp) n_splits = max_sp;
            if (n_splits > 24) n_splits = 24;
            if (n_splits > 1) {
                mqa_flash_mma_causal_multi_splitkv_f16_k<1, true><<<dim3(n_heads / 16, M, n_splits), 256, 0, stream>>>(
                    q, k_cache, comp_kv, topk_idx, attn_sink, n_heads, d_slot_base, d_pos,
                    slot_ctx, raw_ring, sliding_window, comp_ratio, topk, scale, n_splits
                );
                mqa_multi_splitkv_reduce_f16_k<<<dim3(n_heads, M), 256, 0, stream>>>(
                    out, n_heads, n_splits, d_pos, rope_dim, rope_theta, rope_orig
                );
                return;
            }
        }
    }
    if (rope_dim <= 128 && (n_heads % 32) == 0 && (n_heads / 32) * M >= 48) {
        mqa_flash_mma_causal_multi_f16_k<2, true><<<dim3(n_heads / 32, M), 256, 0, stream>>>(
            q, k_cache, comp_kv, topk_idx, attn_sink, out, n_heads, d_slot_base, d_pos,
            slot_ctx, raw_ring, sliding_window, comp_ratio, topk, scale, rope_dim, rope_theta, rope_orig
        );
        return;
    }
    if (rope_dim <= 128 && (n_heads % 16) == 0) {
        mqa_flash_mma_causal_multi_f16_k<1, true><<<dim3(n_heads / 16, M), 256, 0, stream>>>(
            q, k_cache, comp_kv, topk_idx, attn_sink, out, n_heads, d_slot_base, d_pos,
            slot_ctx, raw_ring, sliding_window, comp_ratio, topk, scale, rope_dim, rope_theta, rope_orig
        );
        return;
    }
    rad_cuda_mqa_attn_sink_causal_multi_f16(
        q, k_cache, comp_kv, attn_sink, out, M, n_heads, d_slot_base, d_pos,
        slot_ctx, raw_ring, sliding_window, comp_ratio, scale, rope_dim, rope_theta, rope_orig, stream
    );
}

void rad_cuda_mqa_attn_sink_dspark_multi_f16(
    const half* q, const half* k_cache, const half* kv_blk, const float* attn_sink,
    half* out, int n_users, int blk, int n_heads, const int* d_slot_base, const int* d_pos0,
    int slot_ctx, int raw_ring, int sliding_window, float scale, int rope_dim, float rope_theta, int rope_shift, cudaStream_t stream
) {
    int total_m = n_users * blk;
    if (total_m <= 0 || n_heads <= 0) return;
    int max_raw = (sliding_window > 0 && sliding_window < slot_ctx) ? sliding_window : slot_ctx;
    int max_kv = max_raw + blk;
    int sw_cap = 16;
    if (sliding_window > 0) {
        sw_cap = (((sliding_window + blk + 15) >> 4) + 3) >> 2;
        if (sw_cap < 1) sw_cap = 1;
    }
    if ((n_heads % 64) == 0) {
        int base64 = (n_heads / 64) * total_m;
        if (base64 >= 16) {
            if (rope_dim <= 128 && mm_ensure_smem_attr<4>(mqa_flash_mma_dspark_multi_f16_k<4>, 16384)) {
                mqa_flash_mma_dspark_multi_f16_k<4><<<dim3(n_heads / 64, total_m), 512, 16384, stream>>>(
                    q, k_cache, kv_blk, attn_sink, out, n_heads, blk, d_slot_base, d_pos0,
                    slot_ctx, raw_ring, sliding_window, scale, rope_dim, rope_theta, rope_shift
                );
                return;
            }
        } else if (base64 >= 8) {
            int n_splits = 48 / base64;
            if (n_splits > 4) n_splits = 4;
            int max_sp = MM_SPLIT_CAP / (total_m * n_heads);
            if (n_splits > max_sp) n_splits = max_sp;
            if (n_splits > sw_cap) n_splits = sw_cap;
            if (max_kv >= 256 && n_splits > 1 && mm_ensure_smem_attr<5>(mqa_flash_mma_dspark_multi_splitkv_f16_k<4>, 16384)) {
                mqa_flash_mma_dspark_multi_splitkv_f16_k<4><<<dim3(n_heads / 64, total_m, n_splits), 512, 16384, stream>>>(
                    q, k_cache, kv_blk, attn_sink, n_heads, blk, d_slot_base, d_pos0,
                    slot_ctx, raw_ring, sliding_window, scale, n_splits
                );
                mqa_dspark_multi_splitkv_reduce_f16_k<<<dim3(n_heads, total_m), 256, 0, stream>>>(
                    out, n_heads, blk, n_splits, d_pos0, rope_dim, rope_theta, rope_shift
                );
                return;
            }
            if (rope_dim <= 128 && mm_ensure_smem_attr<4>(mqa_flash_mma_dspark_multi_f16_k<4>, 16384)) {
                mqa_flash_mma_dspark_multi_f16_k<4><<<dim3(n_heads / 64, total_m), 512, 16384, stream>>>(
                    q, k_cache, kv_blk, attn_sink, out, n_heads, blk, d_slot_base, d_pos0,
                    slot_ctx, raw_ring, sliding_window, scale, rope_dim, rope_theta, rope_shift
                );
                return;
            }
        }
    }
    if ((n_heads % 32) == 0 && max_kv >= 256) {
        int base32 = (n_heads / 32) * total_m;
        if (base32 >= 8 && base32 < 48) {
            int n_splits = 48 / base32;
            int max_sp = MM_SPLIT_CAP / (total_m * n_heads);
            if (n_splits > max_sp) n_splits = max_sp;
            if (n_splits > 16) n_splits = 16;
            if (n_splits > sw_cap) n_splits = sw_cap;
            if (n_splits > 1) {
                mqa_flash_mma_dspark_multi_splitkv_f16_k<2><<<dim3(n_heads / 32, total_m, n_splits), 256, 0, stream>>>(
                    q, k_cache, kv_blk, attn_sink, n_heads, blk, d_slot_base, d_pos0,
                    slot_ctx, raw_ring, sliding_window, scale, n_splits
                );
                mqa_dspark_multi_splitkv_reduce_f16_k<<<dim3(n_heads, total_m), 256, 0, stream>>>(
                    out, n_heads, blk, n_splits, d_pos0, rope_dim, rope_theta, rope_shift
                );
                return;
            }
        }
    }
    if ((n_heads % 16) == 0) {
        int base_ctas = (n_heads / 16) * total_m;
        if (base_ctas < 48) {
            int n_splits = (48 + base_ctas - 1) / base_ctas;
            int max_sp = MM_SPLIT_CAP / (total_m * n_heads);
            if (n_splits > max_sp) n_splits = max_sp;
            if (n_splits > 16) n_splits = 16;
            if (n_splits > sw_cap) n_splits = sw_cap;
            if (n_splits > 1) {
                mqa_flash_mma_dspark_multi_splitkv_f16_k<1><<<dim3(n_heads / 16, total_m, n_splits), 256, 0, stream>>>(
                    q, k_cache, kv_blk, attn_sink, n_heads, blk, d_slot_base, d_pos0,
                    slot_ctx, raw_ring, sliding_window, scale, n_splits
                );
                mqa_dspark_multi_splitkv_reduce_f16_k<<<dim3(n_heads, total_m), 256, 0, stream>>>(
                    out, n_heads, blk, n_splits, d_pos0, rope_dim, rope_theta, rope_shift
                );
                return;
            }
        }
    }
    if (rope_dim <= 128 && (n_heads % 32) == 0 && (n_heads / 32) * total_m >= 48) {
        mqa_flash_mma_dspark_multi_f16_k<2><<<dim3(n_heads / 32, total_m), 256, 0, stream>>>(
            q, k_cache, kv_blk, attn_sink, out, n_heads, blk, d_slot_base, d_pos0,
            slot_ctx, raw_ring, sliding_window, scale, rope_dim, rope_theta, rope_shift
        );
        return;
    }
    if (rope_dim <= 128 && (n_heads % 16) == 0) {
        mqa_flash_mma_dspark_multi_f16_k<1><<<dim3(n_heads / 16, total_m), 256, 0, stream>>>(
            q, k_cache, kv_blk, attn_sink, out, n_heads, blk, d_slot_base, d_pos0,
            slot_ctx, raw_ring, sliding_window, scale, rope_dim, rope_theta, rope_shift
        );
        return;
    }
    if ((n_heads % 4) == 0 && (n_heads / 8) * total_m < 48) {
        mqa_attn_sink_dspark_multi_f16_k<4><<<dim3(n_heads / 4, total_m), 256, 0, stream>>>(
            q, k_cache, kv_blk, attn_sink, out, n_heads, blk, d_slot_base, d_pos0,
            slot_ctx, raw_ring, sliding_window, scale, rope_dim, rope_theta, rope_shift
        );
        return;
    }
    if ((n_heads % 8) == 0) {
        mqa_attn_sink_dspark_multi_f16_k<8><<<dim3(n_heads / 8, total_m), 256, 0, stream>>>(
            q, k_cache, kv_blk, attn_sink, out, n_heads, blk, d_slot_base, d_pos0,
            slot_ctx, raw_ring, sliding_window, scale, rope_dim, rope_theta, rope_shift
        );
    } else {
        mqa_attn_sink_dspark_multi_f16_k<4><<<dim3(n_heads / 4, total_m), 256, 0, stream>>>(
            q, k_cache, kv_blk, attn_sink, out, n_heads, blk, d_slot_base, d_pos0,
            slot_ctx, raw_ring, sliding_window, scale, rope_dim, rope_theta, rope_shift
        );
    }
}

}
