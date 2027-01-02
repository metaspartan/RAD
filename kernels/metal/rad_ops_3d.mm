#import "rad_metal_rt.h"
#include <stdint.h>

extern "C" {

void rad_mtl_inv_vis_x(const void* dst);

int rad_3d_gelu(hipStream_t s, const float* x, float* y, int n, int approx) {
    rad_mtl_inv_vis_x(y);
    if (n <= 0) return 0;
    struct { int n; int approx; } p = { n, approx };
    const void* bufs[2] = { x, y };
    uint32_t tx = 256;
    uint32_t gx = (uint32_t)((n + 255) / 256);
    rad_mtl_dispatch(s, "mtl_3d_gelu", gx, 1, 1, tx, 1, 1, bufs, 2, &p, sizeof(p));
    return 0;
}

int rad_3d_layernorm_adaln(
    hipStream_t s,
    const float* x,
    const float* gamma,
    const float* beta,
    const float* shift,
    const float* scale,
    float* y,
    int n_tokens,
    int dim,
    float eps,
    int per_token_mod
) {
    rad_mtl_inv_vis_x(y);
    if (n_tokens <= 0 || dim <= 0) return 0;
    int flags = 0;
    if (gamma) flags |= 1;
    if (beta) flags |= 2;
    if (shift && scale) flags |= 4;
    if (per_token_mod == 1) flags |= 8;
    else if (per_token_mod == 2) flags |= 16;
    struct { int n_tokens; int dim; float eps; int flags; } p = { n_tokens, dim, eps, flags };
    const void* bufs[6] = {
        x,
        gamma ? gamma : x,
        beta ? beta : x,
        shift ? shift : x,
        scale ? scale : x,
        y
    };
    uint32_t tx = dim >= 256 ? 256 : (dim >= 128 ? 128 : 64);
    rad_mtl_dispatch(s, "mtl_3d_layernorm_adaln", (uint32_t)n_tokens, 1, 1, tx, 1, 1, bufs, 6, &p, sizeof(p));
    return 0;
}

int rad_3d_qk_rmsnorm_rope3d(
    hipStream_t s,
    float* q,
    float* k,
    const float* q_gamma,
    const float* k_gamma,
    const int* coords,
    int n_tokens,
    int n_heads,
    int dh,
    float eps,
    float rope_base,
    int order_norm_first,
    int per_head_gamma
) {
    rad_mtl_inv_vis_x(q);
    if (k) rad_mtl_inv_vis_x(k);
    if (n_tokens <= 0 || n_heads <= 0 || dh <= 0) return 0;
    int flags = 0;
    if (k) flags |= 1;
    if (q_gamma) flags |= 2;
    if (k_gamma) flags |= 4;
    if (order_norm_first) flags |= 8;
    if (per_head_gamma) flags |= 16;
    if (coords) flags |= 32;
    struct { int n_tokens; int n_heads; int dh; float eps; float rope_base; int flags; } p = {
        n_tokens, n_heads, dh, eps, rope_base, flags
    };
    const void* bufs[5] = {
        q,
        k ? k : q,
        q_gamma ? q_gamma : q,
        k_gamma ? k_gamma : q,
        coords ? (const void*)coords : (const void*)q
    };
    uint32_t tx = dh >= 128 ? 128 : 64;
    rad_mtl_dispatch(s, "mtl_3d_qk_rmsnorm_rope3d", (uint32_t)n_heads, (uint32_t)n_tokens, 1, tx, 1, 1, bufs, 5, &p, sizeof(p));
    return 0;
}

int rad_3d_rope2d(
    hipStream_t s,
    float* q,
    float* k,
    const float* cos_tbl,
    const float* sin_tbl,
    int n_tokens,
    int n_prefix,
    int n_heads,
    int dh
) {
    rad_mtl_inv_vis_x(q);
    rad_mtl_inv_vis_x(k);
    int n_patch = n_tokens - n_prefix;
    if (n_patch <= 0 || n_heads <= 0 || dh <= 0) return 0;
    struct { int n_tokens; int n_prefix; int n_heads; int dh; } p = { n_tokens, n_prefix, n_heads, dh };
    const void* bufs[4] = { q, k, cos_tbl, sin_tbl };
    uint32_t half_d = (uint32_t)(dh >> 1);
    uint32_t tx = half_d < 64 ? half_d : 64;
    uint32_t gx = (half_d + tx - 1) / tx;
    rad_mtl_dispatch(s, "mtl_3d_rope2d", gx, (uint32_t)n_heads, (uint32_t)n_patch, tx, 1, 1, bufs, 4, &p, sizeof(p));
    return 0;
}

int rad_3d_sparse_gather(
    hipStream_t s,
    const float* x,
    const int* nbr_idx,
    float* out,
    int n_vox,
    int c_in,
    int k_tap
) {
    rad_mtl_inv_vis_x(out);
    if (n_vox <= 0 || c_in <= 0) return 0;
    struct { int n_vox; int c_in; int k_tap; } p = { n_vox, c_in, k_tap };
    const void* bufs[3] = { x, nbr_idx, out };
    uint32_t tx = 64;
    uint32_t ty = 4;
    uint32_t gx = (uint32_t)((c_in + tx - 1) / tx);
    uint32_t gy = (uint32_t)((n_vox + ty - 1) / ty);
    rad_mtl_dispatch(s, "mtl_3d_sparse_gather", gx, gy, 1, tx, ty, 1, bufs, 3, &p, sizeof(p));
    return 0;
}

int rad_3d_sparse_conv3d(
    hipStream_t s,
    const float* x,
    const float* w,
    const float* bias,
    const int* nbr_idx,
    float* y,
    int n_vox,
    int c_in,
    int c_out
) {
    rad_mtl_inv_vis_x(y);
    if (n_vox <= 0 || c_in <= 0 || c_out <= 0) return 0;
    struct { int n_vox; int c_in; int c_out; int has_bias; } p = { n_vox, c_in, c_out, bias ? 1 : 0 };
    const void* bufs[5] = { x, w, bias ? bias : x, nbr_idx, y };
    uint32_t tx = 32;
    uint32_t ty = 8;
    uint32_t gx = (uint32_t)((c_out + tx - 1) / tx);
    uint32_t gy = (uint32_t)((n_vox + ty - 1) / ty);
    rad_mtl_dispatch(s, "mtl_3d_sparse_conv3d", gx, gy, 1, tx, ty, 1, bufs, 5, &p, sizeof(p));
    return 0;
}

int rad_3d_varlen_attn(
    hipStream_t s,
    const float* q,
    const float* k,
    const float* v,
    float* out,
    const int* fwd_idx,
    const int* bwd_idx,
    const int* cu_seqlens,
    int n_windows,
    int n_tokens,
    int n_heads,
    int dh,
    int head_offset,
    int head_count
) {
    (void)bwd_idx;
    rad_mtl_inv_vis_x(out);
    if (n_windows <= 0 || head_count <= 0) return 0;
    struct { int n_windows; int n_tokens; int n_heads; int dh; int head_offset; int head_count; } p = {
        n_windows, n_tokens, n_heads, dh, head_offset, head_count
    };
    const void* bufs[6] = { q, k, v, out, fwd_idx, cu_seqlens };
    rad_mtl_dispatch(s, "mtl_3d_varlen_attn", (uint32_t)n_tokens, (uint32_t)head_count, 1, 32, 1, 1, bufs, 6, &p, sizeof(p));
    return 0;
}

int rad_3d_strided_gated_add(
    hipStream_t s,
    float* h,
    const float* u,
    const float* gate_buf,
    int n_rows,
    int dim,
    int gate_stride,
    int gate_offset
) {
    rad_mtl_inv_vis_x(h);
    size_t total = (size_t)n_rows * (size_t)dim;
    if (total == 0) return 0;
    struct { int n_rows; int dim; int gate_stride; int gate_offset; } p = {
        n_rows, dim, gate_stride, gate_offset
    };
    const void* bufs[3] = { h, u, gate_buf };
    uint32_t tx = 256;
    uint32_t gx = (uint32_t)((total + 255) / 256);
    rad_mtl_dispatch(s, "mtl_3d_strided_gated_add", gx, 1, 1, tx, 1, 1, bufs, 3, &p, sizeof(p));
    return 0;
}

int rad_3d_conv3d_dense(
    hipStream_t s,
    const float* x,
    const float* w,
    const float* bias,
    float* y,
    int c_in,
    int c_out,
    int d,
    int h,
    int w_sp
) {
    rad_mtl_inv_vis_x(y);
    int spatial = d * h * w_sp;
    if (spatial <= 0 || c_out <= 0) return 0;
    struct { int c_in; int c_out; int d; int h; int w_sp; int has_bias; } p = {
        c_in, c_out, d, h, w_sp, bias ? 1 : 0
    };
    const void* bufs[4] = { x, w, bias ? bias : x, y };
    uint32_t tx = 64;
    uint32_t ty = 4;
    uint32_t gx = (uint32_t)((spatial + tx - 1) / tx);
    uint32_t gy = (uint32_t)((c_out + ty - 1) / ty);
    rad_mtl_dispatch(s, "mtl_3d_conv3d_dense", gx, gy, 1, tx, ty, 1, bufs, 4, &p, sizeof(p));
    return 0;
}

int rad_3d_channel_ln_silu(
    hipStream_t s,
    const float* x,
    const float* gamma,
    const float* beta,
    float* y,
    int c,
    int spatial,
    float eps,
    int do_silu
) {
    rad_mtl_inv_vis_x(y);
    if (c <= 0 || spatial <= 0) return 0;
    int flags = 0;
    if (gamma) flags |= 1;
    if (beta) flags |= 2;
    if (do_silu) flags |= 4;
    struct { int c; int spatial; float eps; int flags; } p = { c, spatial, eps, flags };
    const void* bufs[4] = { x, gamma ? gamma : x, beta ? beta : x, y };
    uint32_t tx = c >= 256 ? 256 : (c >= 128 ? 128 : 64);
    rad_mtl_dispatch(s, "mtl_3d_channel_ln_silu", (uint32_t)spatial, 1, 1, tx, 1, 1, bufs, 4, &p, sizeof(p));
    return 0;
}

int rad_3d_pixel_shuffle3d(
    hipStream_t s,
    const float* x,
    float* y,
    int c_out,
    int d,
    int h,
    int w_sp
) {
    rad_mtl_inv_vis_x(y);
    int out_sp = (d * 2) * (h * 2) * (w_sp * 2);
    if (out_sp <= 0 || c_out <= 0) return 0;
    struct { int c_out; int d; int h; int w_sp; } p = { c_out, d, h, w_sp };
    const void* bufs[2] = { x, y };
    uint32_t tx = 64;
    uint32_t ty = 4;
    uint32_t gx = (uint32_t)((out_sp + tx - 1) / tx);
    uint32_t gy = (uint32_t)((c_out + ty - 1) / ty);
    rad_mtl_dispatch(s, "mtl_3d_pixel_shuffle3d", gx, gy, 1, tx, ty, 1, bufs, 2, &p, sizeof(p));
    return 0;
}

}
