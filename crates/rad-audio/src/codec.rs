use crate::config::AudioArch;
use crate::wav::PthArchive;
use anyhow::{anyhow, Result};
#[cfg(target_os = "macos")]
use rad_core::arch::ops_ext;
use rad_core::ops;
use rad_core::weights::{dev_alloc, dev_copy_from, dev_copy_to_host, WeightSource};
use rad_hip::{DevBuf, HipStream};
use std::path::Path;
use std::sync::{Mutex, OnceLock};

#[cfg(target_os = "macos")]
extern "C" {
    fn rad_mtl_audio_snake_beta(s: HipStream, x: *const f32, a: *const f32, ib: *const f32, y: *mut f32, t: i32, c: i32) -> i32;
    fn rad_mtl_audio_causal_im2col(s: HipStream, x: *const f32, col: *mut f32, t: i32, c_in: i32, k: i32, dilation: i32) -> i32;
    fn rad_mtl_audio_bias_add(s: HipStream, x: *mut f32, bias: *const f32, t: i32, c: i32, act_mode: i32) -> i32;
    fn rad_mtl_audio_res_scale_add(s: HipStream, dst: *mut f32, src: *const f32, scale: *const f32, t: i32, c: i32) -> i32;
    fn rad_mtl_audio_swiglu(s: HipStream, gu: *const f32, act: *mut f32, t: i32, d: i32) -> i32;
    fn rad_mtl_audio_qkv_rope_split(s: HipStream, qkv: *const f32, q: *mut f32, k: *mut f32, v: *mut f32, t: i32, n_head: i32, dh: i32, theta: f32) -> i32;
    fn rad_mtl_audio_causal_swa_attn(s: HipStream, q: *const f32, k: *const f32, v: *const f32, out: *mut f32, t: i32, n_head: i32, dh: i32, window: i32) -> i32;
    fn rad_mtl_audio_causal_dw_conv1d(s: HipStream, x: *const f32, w_kc: *const f32, b: *const f32, out: *mut f32, t: i32, c: i32, k: i32) -> i32;
    fn rad_mtl_audio_up_overlap_add(s: HipStream, ya: *const f32, yb: *const f32, out: *mut f32, t_in: i32, rc: i32) -> i32;
    fn rad_mtl_audio_conv_out_tanh(s: HipStream, x: *const f32, w_ck: *const f32, bias: f32, wav: *mut f32, t: i32, c: i32, k: i32) -> i32;
}

#[cfg(target_os = "macos")]
struct LibraPipeScratch {
    b0: Option<DevBuf>,
    b1: Option<DevBuf>,
    b2: Option<DevBuf>,
    b3: Option<DevBuf>,
    b4: Option<DevBuf>,
    b5: Option<DevBuf>,
    col: Option<DevBuf>,
    wav: Option<DevBuf>,
}

#[cfg(target_os = "macos")]
unsafe impl Send for LibraPipeScratch {}

#[cfg(target_os = "macos")]
impl LibraPipeScratch {
    fn new() -> Self {
        Self { b0: None, b1: None, b2: None, b3: None, b4: None, b5: None, col: None, wav: None }
    }
}

struct CodecGpuScratch {
    d_x: Option<DevBuf>,
    d_y: Option<DevBuf>,
}

unsafe impl Send for CodecGpuScratch {}

fn codec_scratch() -> &'static Mutex<CodecGpuScratch> {
    static SC: OnceLock<Mutex<CodecGpuScratch>> = OnceLock::new();
    SC.get_or_init(|| Mutex::new(CodecGpuScratch { d_x: None, d_y: None }))
}

fn ensure_buf(slot: &mut Option<DevBuf>, bytes: usize) -> Result<&mut DevBuf> {
    let need = bytes.max(4);
    let realloc = slot.as_ref().map(|b| b.len < need).unwrap_or(true);
    if realloc {
        *slot = Some(dev_alloc(need)?);
    }
    Ok(slot.as_mut().unwrap())
}

fn upload_f32(s: HipStream, v: &[f32]) -> Result<DevBuf> {
    let mut b = dev_alloc((v.len() * 4).max(4))?;
    if !v.is_empty() {
        let raw = unsafe { std::slice::from_raw_parts(v.as_ptr() as *const u8, v.len() * 4) };
        dev_copy_from(&mut b, raw, Some(s))?;
    }
    Ok(b)
}

fn transpose_2d(src: &[f32], rows: usize, cols: usize) -> Vec<f32> {
    let mut dst = vec![0.0f32; rows * cols];
    for r in 0..rows {
        let row = &src[r * cols..(r + 1) * cols];
        for c in 0..cols {
            dst[c * rows + r] = row[c];
        }
    }
    dst
}

fn gpu_matmul(
    s: HipStream,
    d_w_nk: &DevBuf,
    x_bk: &[f32],
    n: usize,
    k: usize,
    b: usize,
    bias: Option<&[f32]>,
) -> Result<Vec<f32>> {
    if b == 0 {
        return Ok(Vec::new());
    }
    let mut sc = codec_scratch().lock().map_err(|_| anyhow!("codec scratch poisoned"))?;
    let x_bytes = x_bk.len() * 4;
    let y_bytes = b * n * 4;
    let x_ptr = {
        let dx = ensure_buf(&mut sc.d_x, x_bytes)?;
        let raw_x = unsafe { std::slice::from_raw_parts(x_bk.as_ptr() as *const u8, x_bytes) };
        dev_copy_from(dx, raw_x, Some(s))?;
        dx.ptr as *const f32
    };
    let y_ptr = ensure_buf(&mut sc.d_y, y_bytes)?.ptr as *mut f32;
    unsafe {
        ops::rad_gemm_f32(s, d_w_nk.ptr as *const f32, x_ptr, y_ptr, n as i32, k as i32, b as i32);
        rad_hip::hipStreamSynchronize(s);
    }
    let mut y = vec![0.0f32; b * n];
    let raw = unsafe { std::slice::from_raw_parts_mut(y.as_mut_ptr() as *mut u8, y_bytes) };
    dev_copy_to_host(sc.d_y.as_ref().unwrap(), raw)?;
    drop(sc);
    if let Some(bi) = bias {
        let nt = codec_threads();
        if nt <= 1 || b * n < 65536 {
            for r in 0..b {
                let row = &mut y[r * n..(r + 1) * n];
                for c in 0..n {
                    row[c] += bi[c];
                }
            }
        } else {
            let rows_per = (b + nt - 1) / nt;
            std::thread::scope(|scp| {
                for chunk in y.chunks_mut(rows_per * n) {
                    scp.spawn(move || {
                        let nr = chunk.len() / n;
                        for r in 0..nr {
                            let row = &mut chunk[r * n..(r + 1) * n];
                            for c in 0..n {
                                row[c] += bi[c];
                            }
                        }
                    });
                }
            });
        }
    }
    Ok(y)
}

fn codec_threads() -> usize {
    std::thread::available_parallelism().map(|n| n.get().clamp(1, 16)).unwrap_or(4)
}

pub fn apply_snake_beta(x: &mut [f32], t: usize, c: usize, a: &[f32], ib: &[f32]) {
    let nt = codec_threads();
    if nt <= 1 || t * c < 16384 {
        for ti in 0..t {
            let row = &mut x[ti * c..(ti + 1) * c];
            for ci in 0..c {
                let s = (a[ci] * row[ci]).sin();
                row[ci] += ib[ci] * s * s;
            }
        }
        return;
    }
    let rows_per = (t + nt - 1) / nt;
    std::thread::scope(|sc| {
        for chunk in x.chunks_mut(rows_per * c) {
            sc.spawn(move || {
                let n_rows = chunk.len() / c;
                for ti in 0..n_rows {
                    let row = &mut chunk[ti * c..(ti + 1) * c];
                    for ci in 0..c {
                        let s = (a[ci] * row[ci]).sin();
                        row[ci] += ib[ci] * s * s;
                    }
                }
            });
        }
    });
}

pub fn apply_snake_1d(x: &mut [f32], t: usize, c: usize, alpha: &[f32]) {
    for ti in 0..t {
        let row = &mut x[ti * c..(ti + 1) * c];
        for ci in 0..c {
            let al = alpha[ci].max(1e-6);
            let s = (al * row[ci]).sin();
            row[ci] += (s * s) / al;
        }
    }
}

pub fn fold_weight_norm(g: &[f32], v: &[f32], out_ch: usize) -> Vec<f32> {
    if out_ch == 0 || v.is_empty() {
        return v.to_vec();
    }
    let stride = v.len() / out_ch;
    let mut out = vec![0.0f32; v.len()];
    for o in 0..out_ch {
        let sl = &v[o * stride..(o + 1) * stride];
        let mut sq = 0.0f64;
        for &x in sl {
            sq += (x as f64) * (x as f64);
        }
        let scale = (g.get(o).copied().unwrap_or(1.0) as f64) / sq.sqrt().max(1e-12);
        let dst = &mut out[o * stride..(o + 1) * stride];
        for i in 0..stride {
            dst[i] = (sl[i] as f64 * scale) as f32;
        }
    }
    out
}

fn rms_norm_rows(x: &[f32], w: &[f32], t: usize, d: usize, eps: f32) -> Vec<f32> {
    let mut out = vec![0.0f32; t * d];
    for ti in 0..t {
        let row = &x[ti * d..(ti + 1) * d];
        let mut sq = 0.0f64;
        for &v in row {
            sq += (v as f64) * (v as f64);
        }
        let inv = (1.0 / ((sq / d as f64) + eps as f64).sqrt()) as f32;
        let dst = &mut out[ti * d..(ti + 1) * d];
        for i in 0..d {
            dst[i] = row[i] * inv * w[i];
        }
    }
    out
}

fn layer_norm_rows(x: &[f32], w: &[f32], b: &[f32], t: usize, d: usize, eps: f32) -> Vec<f32> {
    let mut out = vec![0.0f32; t * d];
    for ti in 0..t {
        let row = &x[ti * d..(ti + 1) * d];
        let mut sum = 0.0f64;
        for &v in row {
            sum += v as f64;
        }
        let mean = sum / d as f64;
        let mut var = 0.0f64;
        for &v in row {
            let df = v as f64 - mean;
            var += df * df;
        }
        let inv = (1.0 / ((var / d as f64) + eps as f64).sqrt()) as f32;
        let dst = &mut out[ti * d..(ti + 1) * d];
        for i in 0..d {
            dst[i] = ((row[i] - mean as f32) * inv) * w[i] + b[i];
        }
    }
    out
}

fn apply_rope_1d(x: &mut [f32], t: usize, n_head: usize, dh: usize, theta: f32) {
    let half = dh / 2;
    let mut inv_freq = vec![0.0f64; half];
    for i in 0..half {
        inv_freq[i] = 1.0 / (theta as f64).powf((2 * i) as f64 / dh as f64);
    }
    for ti in 0..t {
        for h in 0..n_head {
            let base = (ti * n_head + h) * dh;
            for i in 0..half {
                let ang = (ti as f64) * inv_freq[i];
                let c = ang.cos() as f32;
                let s = ang.sin() as f32;
                let a = x[base + i];
                let b = x[base + half + i];
                x[base + i] = a * c - b * s;
                x[base + half + i] = b * c + a * s;
            }
        }
    }
}

fn causal_conv1d_gpu(
    s: HipStream,
    x: &[f32],
    t: usize,
    c_in: usize,
    c_out: usize,
    k: usize,
    dilation: usize,
    d_w_out_kcin: &DevBuf,
    bias: &[f32],
) -> Result<Vec<f32>> {
    let kcin = k * c_in;
    let mut col = vec![0.0f32; t * kcin];
    let nt = codec_threads();
    if nt <= 1 || t * kcin < 65536 {
        for ti in 0..t {
            let dst_t = ti * kcin;
            for ki in 0..k {
                let back = (k - 1 - ki) * dilation;
                if ti >= back {
                    let src_t = (ti - back) * c_in;
                    col[dst_t + ki * c_in..dst_t + (ki + 1) * c_in].copy_from_slice(&x[src_t..src_t + c_in]);
                }
            }
        }
    } else {
        let rows_per = (t + nt - 1) / nt;
        std::thread::scope(|sc| {
            for (ci_blk, chunk) in col.chunks_mut(rows_per * kcin).enumerate() {
                let t0 = ci_blk * rows_per;
                sc.spawn(move || {
                    let n_rows = chunk.len() / kcin;
                    for r in 0..n_rows {
                        let ti = t0 + r;
                        let dst_t = r * kcin;
                        for ki in 0..k {
                            let back = (k - 1 - ki) * dilation;
                            if ti >= back {
                                let src_t = (ti - back) * c_in;
                                chunk[dst_t + ki * c_in..dst_t + (ki + 1) * c_in]
                                    .copy_from_slice(&x[src_t..src_t + c_in]);
                            }
                        }
                    }
                });
            }
        });
    }
    gpu_matmul(s, d_w_out_kcin, &col, c_out, kcin, t, Some(bias))
}

fn causal_dw_conv1d(x: &[f32], t: usize, c: usize, k: usize, w_kc: &[f32], b: &[f32]) -> Vec<f32> {
    let mut out = vec![0.0f32; t * c];
    for ti in 0..t {
        let dst = &mut out[ti * c..(ti + 1) * c];
        dst.copy_from_slice(b);
        for ki in 0..k {
            let back = k - 1 - ki;
            if ti >= back {
                let src = &x[(ti - back) * c..(ti - back + 1) * c];
                let wk = &w_kc[ki * c..(ki + 1) * c];
                for ci in 0..c {
                    dst[ci] += src[ci] * wk[ci];
                }
            }
        }
    }
    out
}

fn silu(x: f32) -> f32 {
    x / (1.0 + (-x).exp())
}

fn gelu(x: f32) -> f32 {
    0.5 * x * (1.0 + ((0.7978845608f32 * (x + 0.044715 * x * x * x)).tanh()))
}

struct LibraTrLayer {
    ln1: Vec<f32>,
    ln2: Vec<f32>,
    ls1: Vec<f32>,
    ls2: Vec<f32>,
    d_wqkv: DevBuf,
    d_wo: DevBuf,
    d_wgu: DevBuf,
    d_wd: DevBuf,
    #[cfg(target_os = "macos")]
    d_ln1: DevBuf,
    #[cfg(target_os = "macos")]
    d_ln2: DevBuf,
    #[cfg(target_os = "macos")]
    d_ls1: DevBuf,
    #[cfg(target_os = "macos")]
    d_ls2: DevBuf,
}

struct LibraUpStage {
    d_tw: DevBuf,
    tb: Vec<f32>,
    dw_w: Vec<f32>,
    dw_b: Vec<f32>,
    ln_w: Vec<f32>,
    ln_b: Vec<f32>,
    d_w1: DevBuf,
    b1: Vec<f32>,
    d_w2: DevBuf,
    b2: Vec<f32>,
    gamma: Vec<f32>,
    #[cfg(target_os = "macos")]
    d_tb: DevBuf,
    #[cfg(target_os = "macos")]
    d_dw_w: DevBuf,
    #[cfg(target_os = "macos")]
    d_dw_b: DevBuf,
    #[cfg(target_os = "macos")]
    d_ln_w: DevBuf,
    #[cfg(target_os = "macos")]
    d_ln_b: DevBuf,
    #[cfg(target_os = "macos")]
    d_b1: DevBuf,
    #[cfg(target_os = "macos")]
    d_b2: DevBuf,
    #[cfg(target_os = "macos")]
    d_gamma: DevBuf,
}

struct LibraResUnit {
    s1_a: Vec<f32>,
    s1_ib: Vec<f32>,
    d_c1_w: DevBuf,
    c1_b: Vec<f32>,
    s2_a: Vec<f32>,
    s2_ib: Vec<f32>,
    d_w2: DevBuf,
    b2: Vec<f32>,
    dilation: usize,
    #[cfg(target_os = "macos")]
    d_s1_a: DevBuf,
    #[cfg(target_os = "macos")]
    d_s1_ib: DevBuf,
    #[cfg(target_os = "macos")]
    d_c1_b: DevBuf,
    #[cfg(target_os = "macos")]
    d_s2_a: DevBuf,
    #[cfg(target_os = "macos")]
    d_s2_ib: DevBuf,
    #[cfg(target_os = "macos")]
    d_b2: DevBuf,
}

struct LibraBodyBlock {
    rate: usize,
    c_in: usize,
    c_out: usize,
    snake_a: Vec<f32>,
    snake_ib: Vec<f32>,
    d_tw_a: DevBuf,
    d_tw_b: DevBuf,
    tb: Vec<f32>,
    res: Vec<LibraResUnit>,
    #[cfg(target_os = "macos")]
    d_snake_a: DevBuf,
    #[cfg(target_os = "macos")]
    d_snake_ib: DevBuf,
    #[cfg(target_os = "macos")]
    d_tb: DevBuf,
}

pub struct LibraCodecDecoder {
    stream: HipStream,
    cb_first: Vec<f32>,
    cb_rest: Vec<f32>,
    d_proj_first: DevBuf,
    d_proj_rest: DevBuf,
    d_pre_conv_w: DevBuf,
    pre_conv_b: Vec<f32>,
    d_tr_in_w: DevBuf,
    tr_in_b: Vec<f32>,
    tr_layers: Vec<LibraTrLayer>,
    tr_norm: Vec<f32>,
    d_tr_out_w: DevBuf,
    tr_out_b: Vec<f32>,
    ups: Vec<LibraUpStage>,
    d_conv0_w: DevBuf,
    conv0_b: Vec<f32>,
    blocks: Vec<LibraBodyBlock>,
    snake_out_a: Vec<f32>,
    snake_out_ib: Vec<f32>,
    conv_out_w: Vec<f32>,
    conv_out_b: f32,
    #[cfg(target_os = "macos")]
    d_pre_conv_b: DevBuf,
    #[cfg(target_os = "macos")]
    d_tr_in_b: DevBuf,
    #[cfg(target_os = "macos")]
    d_tr_norm: DevBuf,
    #[cfg(target_os = "macos")]
    d_tr_out_b: DevBuf,
    #[cfg(target_os = "macos")]
    d_conv0_b: DevBuf,
    #[cfg(target_os = "macos")]
    d_snake_out_a: DevBuf,
    #[cfg(target_os = "macos")]
    d_snake_out_ib: DevBuf,
    #[cfg(target_os = "macos")]
    d_conv_out_w: DevBuf,
    #[cfg(target_os = "macos")]
    pipe: Mutex<LibraPipeScratch>,
}

impl LibraCodecDecoder {
    pub fn load(codec_path: &Path, stream: HipStream) -> Result<Self> {
        let src = WeightSource::open(codec_path)?;
        let load_t = |name: &str, r: usize, c: usize| -> Result<DevBuf> {
            let v = src.load_f32(name)?;
            let vt = transpose_2d(&v, r, c);
            upload_f32(stream, &vt)
        };
        let cb_first = src.load_f32("head.cb_first")?;
        let cb_rest = src.load_f32("head.cb_rest")?;
        let d_proj_first = load_t("head.proj_first", 256, 512)?;
        let d_proj_rest = load_t("head.proj_rest", 256, 512)?;
        let d_pre_conv_w = upload_f32(stream, &src.load_f32("head.pre_conv.w")?)?;
        let pre_conv_b = src.load_f32("head.pre_conv.b")?;
        let d_tr_in_w = load_t("head.tr.in_w", 1024, 512)?;
        let tr_in_b = src.load_f32("head.tr.in_b")?;
        let mut tr_layers = Vec::with_capacity(8);
        for i in 0..8 {
            let p = format!("head.tr.layers.{i}");
            let ln1 = src.load_f32(&format!("{p}.ln1"))?;
            let ln2 = src.load_f32(&format!("{p}.ln2"))?;
            let ls1 = src.load_f32(&format!("{p}.ls1"))?;
            let ls2 = src.load_f32(&format!("{p}.ls2"))?;
            #[cfg(target_os = "macos")]
            let (d_ln1, d_ln2, d_ls1, d_ls2) = (upload_f32(stream, &ln1)?, upload_f32(stream, &ln2)?, upload_f32(stream, &ls1)?, upload_f32(stream, &ls2)?);
            tr_layers.push(LibraTrLayer {
                ln1,
                ln2,
                ls1,
                ls2,
                d_wqkv: load_t(&format!("{p}.wqkv"), 512, 3072)?,
                d_wo: load_t(&format!("{p}.wo"), 1024, 512)?,
                d_wgu: load_t(&format!("{p}.wgu"), 512, 2048)?,
                d_wd: load_t(&format!("{p}.wd"), 1024, 512)?,
                #[cfg(target_os = "macos")]
                d_ln1,
                #[cfg(target_os = "macos")]
                d_ln2,
                #[cfg(target_os = "macos")]
                d_ls1,
                #[cfg(target_os = "macos")]
                d_ls2,
            });
        }
        let tr_norm = src.load_f32("head.tr.norm")?;
        let d_tr_out_w = load_t("head.tr.out_w", 512, 1024)?;
        let tr_out_b = src.load_f32("head.tr.out_b")?;
        let mut ups = Vec::with_capacity(2);
        for i in 0..2 {
            let p = format!("head.up.{i}");
            let tb = src.load_f32(&format!("{p}.tb"))?;
            let dw_w = src.load_f32(&format!("{p}.dw_w"))?;
            let dw_b = src.load_f32(&format!("{p}.dw_b"))?;
            let ln_w = src.load_f32(&format!("{p}.ln_w"))?;
            let ln_b = src.load_f32(&format!("{p}.ln_b"))?;
            let b1 = src.load_f32(&format!("{p}.b1"))?;
            let b2 = src.load_f32(&format!("{p}.b2"))?;
            let gamma = src.load_f32(&format!("{p}.gamma"))?;
            #[cfg(target_os = "macos")]
            let (d_tb, d_dw_w, d_dw_b, d_ln_w, d_ln_b, d_b1, d_b2, d_gamma) = (
                upload_f32(stream, &tb)?, upload_f32(stream, &dw_w)?, upload_f32(stream, &dw_b)?,
                upload_f32(stream, &ln_w)?, upload_f32(stream, &ln_b)?, upload_f32(stream, &b1)?,
                upload_f32(stream, &b2)?, upload_f32(stream, &gamma)?,
            );
            ups.push(LibraUpStage {
                d_tw: load_t(&format!("{p}.tw"), 1024, 2048)?,
                tb,
                dw_w,
                dw_b,
                ln_w,
                ln_b,
                d_w1: load_t(&format!("{p}.w1"), 1024, 4096)?,
                b1,
                d_w2: load_t(&format!("{p}.w2"), 4096, 1024)?,
                b2,
                gamma,
                #[cfg(target_os = "macos")]
                d_tb,
                #[cfg(target_os = "macos")]
                d_dw_w,
                #[cfg(target_os = "macos")]
                d_dw_b,
                #[cfg(target_os = "macos")]
                d_ln_w,
                #[cfg(target_os = "macos")]
                d_ln_b,
                #[cfg(target_os = "macos")]
                d_b1,
                #[cfg(target_os = "macos")]
                d_b2,
                #[cfg(target_os = "macos")]
                d_gamma,
            });
        }
        let d_conv0_w = upload_f32(stream, &src.load_f32("head.conv0.w")?)?;
        let conv0_b = src.load_f32("head.conv0.b")?;

        let specs = [(8usize, 1536usize, 768usize), (5, 768, 384), (4, 384, 192), (3, 192, 96)];
        let dils = [1usize, 3, 9];
        let mut blocks = Vec::with_capacity(4);
        for (bi, &(rate, c_in, c_out)) in specs.iter().enumerate() {
            let bp = format!("body.blocks.{bi}");
            let mut res = Vec::with_capacity(3);
            for (ri, &dil) in dils.iter().enumerate() {
                let rp = format!("{bp}.res.{ri}");
                let c1_raw = src.load_f32(&format!("{rp}.c1.w"))?;
                let c1_t = transpose_2d(&c1_raw, 7 * c_out, c_out);
                let w2_raw = src.load_f32(&format!("{rp}.w2"))?;
                let w2_t = transpose_2d(&w2_raw, c_out, c_out);
                let s1_a = src.load_f32(&format!("{rp}.s1.a"))?;
                let s1_ib = src.load_f32(&format!("{rp}.s1.ib"))?;
                let c1_b = src.load_f32(&format!("{rp}.c1.b"))?;
                let s2_a = src.load_f32(&format!("{rp}.s2.a"))?;
                let s2_ib = src.load_f32(&format!("{rp}.s2.ib"))?;
                let b2 = src.load_f32(&format!("{rp}.b2"))?;
                #[cfg(target_os = "macos")]
                let (d_s1_a, d_s1_ib, d_c1_b, d_s2_a, d_s2_ib, d_b2) = (
                    upload_f32(stream, &s1_a)?, upload_f32(stream, &s1_ib)?, upload_f32(stream, &c1_b)?,
                    upload_f32(stream, &s2_a)?, upload_f32(stream, &s2_ib)?, upload_f32(stream, &b2)?,
                );
                res.push(LibraResUnit {
                    s1_a,
                    s1_ib,
                    d_c1_w: upload_f32(stream, &c1_t)?,
                    c1_b,
                    s2_a,
                    s2_ib,
                    d_w2: upload_f32(stream, &w2_t)?,
                    b2,
                    dilation: dil,
                    #[cfg(target_os = "macos")]
                    d_s1_a,
                    #[cfg(target_os = "macos")]
                    d_s1_ib,
                    #[cfg(target_os = "macos")]
                    d_c1_b,
                    #[cfg(target_os = "macos")]
                    d_s2_a,
                    #[cfg(target_os = "macos")]
                    d_s2_ib,
                    #[cfg(target_os = "macos")]
                    d_b2,
                });
            }
            let snake_a = src.load_f32(&format!("{bp}.snake.a"))?;
            let snake_ib = src.load_f32(&format!("{bp}.snake.ib"))?;
            let tb = src.load_f32(&format!("{bp}.tb"))?;
            #[cfg(target_os = "macos")]
            let (d_snake_a, d_snake_ib, d_tb) = (upload_f32(stream, &snake_a)?, upload_f32(stream, &snake_ib)?, upload_f32(stream, &tb)?);
            blocks.push(LibraBodyBlock {
                rate,
                c_in,
                c_out,
                snake_a,
                snake_ib,
                d_tw_a: load_t(&format!("{bp}.tw_a"), c_in, rate * c_out)?,
                d_tw_b: load_t(&format!("{bp}.tw_b"), c_in, rate * c_out)?,
                tb,
                res,
                #[cfg(target_os = "macos")]
                d_snake_a,
                #[cfg(target_os = "macos")]
                d_snake_ib,
                #[cfg(target_os = "macos")]
                d_tb,
            });
        }
        let snake_out_a = src.load_f32("body.snake_out.a")?;
        let snake_out_ib = src.load_f32("body.snake_out.ib")?;
        let conv_out_w = src.load_f32("body.conv_out.w")?;
        let conv_out_b = src.load_f32("body.conv_out.b")?.first().copied().unwrap_or(0.0);
        #[cfg(target_os = "macos")]
        let (d_pre_conv_b, d_tr_in_b, d_tr_norm, d_tr_out_b, d_conv0_b, d_snake_out_a, d_snake_out_ib, d_conv_out_w) = (
            upload_f32(stream, &pre_conv_b)?, upload_f32(stream, &tr_in_b)?, upload_f32(stream, &tr_norm)?,
            upload_f32(stream, &tr_out_b)?, upload_f32(stream, &conv0_b)?, upload_f32(stream, &snake_out_a)?,
            upload_f32(stream, &snake_out_ib)?, upload_f32(stream, &conv_out_w)?,
        );

        Ok(Self {
            stream,
            cb_first,
            cb_rest,
            d_proj_first,
            d_proj_rest,
            d_pre_conv_w,
            pre_conv_b,
            d_tr_in_w,
            tr_in_b,
            tr_layers,
            tr_norm,
            d_tr_out_w,
            tr_out_b,
            ups,
            d_conv0_w,
            conv0_b,
            blocks,
            snake_out_a,
            snake_out_ib,
            conv_out_w,
            conv_out_b,
            #[cfg(target_os = "macos")]
            d_pre_conv_b,
            #[cfg(target_os = "macos")]
            d_tr_in_b,
            #[cfg(target_os = "macos")]
            d_tr_norm,
            #[cfg(target_os = "macos")]
            d_tr_out_b,
            #[cfg(target_os = "macos")]
            d_conv0_b,
            #[cfg(target_os = "macos")]
            d_snake_out_a,
            #[cfg(target_os = "macos")]
            d_snake_out_ib,
            #[cfg(target_os = "macos")]
            d_conv_out_w,
            #[cfg(target_os = "macos")]
            pipe: Mutex::new(LibraPipeScratch::new()),
        })
    }

    pub fn load_qwen3(codec_path: &Path, stream: HipStream) -> Result<Self> {
        let src = WeightSource::open(codec_path)?;
        let load_cb = |prefix: &str| -> Result<Vec<f32>> {
            let mut sum = src.load_f32(&format!("{prefix}.embedding_sum"))?;
            let usage = src.load_f32(&format!("{prefix}.cluster_usage"))?;
            let n_codes = usage.len();
            let dim = if n_codes > 0 { sum.len() / n_codes } else { 0 };
            for i in 0..n_codes {
                let inv = 1.0f32 / usage[i].max(1e-7);
                let row = &mut sum[i * dim..(i + 1) * dim];
                for v in row {
                    *v *= inv;
                }
            }
            Ok(sum)
        };
        let permute_oik_to_oki = |w: &[f32], c_out: usize, c_in: usize, k: usize| -> Vec<f32> {
            let mut out = vec![0.0f32; w.len()];
            for o in 0..c_out {
                for i in 0..c_in {
                    for ki in 0..k {
                        out[(o * k + ki) * c_in + i] = w[(o * c_in + i) * k + ki];
                    }
                }
            }
            out
        };
        let load_exp = |name: &str, neg: bool| -> Result<Vec<f32>> {
            let v = src.load_f32(name)?;
            Ok(v.into_iter().map(|x| if neg { (-x).exp() } else { x.exp() }).collect())
        };

        let cb_first = load_cb("decoder.quantizer.rvq_first.vq.layers.0._codebook")?;
        let mut cb_rest = Vec::with_capacity(15 * 2048 * 256);
        for g in 0..15 {
            cb_rest.extend_from_slice(&load_cb(&format!("decoder.quantizer.rvq_rest.vq.layers.{g}._codebook"))?);
        }
        let d_proj_first = upload_f32(stream, &src.load_f32("decoder.quantizer.rvq_first.output_proj.weight")?)?;
        let d_proj_rest = upload_f32(stream, &src.load_f32("decoder.quantizer.rvq_rest.output_proj.weight")?)?;
        let pre_raw = src.load_f32("decoder.pre_conv.conv.weight")?;
        let d_pre_conv_w = upload_f32(stream, &permute_oik_to_oki(&pre_raw, 1024, 512, 3))?;
        let pre_conv_b = src.load_f32("decoder.pre_conv.conv.bias")?;
        let d_tr_in_w = upload_f32(stream, &src.load_f32("decoder.pre_transformer.input_proj.weight")?)?;
        let tr_in_b = src.load_f32("decoder.pre_transformer.input_proj.bias")?;
        let mut tr_layers = Vec::with_capacity(8);
        for i in 0..8 {
            let p = format!("decoder.pre_transformer.layers.{i}");
            let mut qkv = src.load_f32(&format!("{p}.self_attn.q_proj.weight"))?;
            qkv.extend_from_slice(&src.load_f32(&format!("{p}.self_attn.k_proj.weight"))?);
            qkv.extend_from_slice(&src.load_f32(&format!("{p}.self_attn.v_proj.weight"))?);
            let mut gu = src.load_f32(&format!("{p}.mlp.gate_proj.weight"))?;
            gu.extend_from_slice(&src.load_f32(&format!("{p}.mlp.up_proj.weight"))?);
            let ln1 = src.load_f32(&format!("{p}.input_layernorm.weight"))?;
            let ln2 = src.load_f32(&format!("{p}.post_attention_layernorm.weight"))?;
            let ls1 = src.load_f32(&format!("{p}.self_attn_layer_scale.scale"))?;
            let ls2 = src.load_f32(&format!("{p}.mlp_layer_scale.scale"))?;
            #[cfg(target_os = "macos")]
            let (d_ln1, d_ln2, d_ls1, d_ls2) = (upload_f32(stream, &ln1)?, upload_f32(stream, &ln2)?, upload_f32(stream, &ls1)?, upload_f32(stream, &ls2)?);
            tr_layers.push(LibraTrLayer {
                ln1,
                ln2,
                ls1,
                ls2,
                d_wqkv: upload_f32(stream, &qkv)?,
                d_wo: upload_f32(stream, &src.load_f32(&format!("{p}.self_attn.o_proj.weight"))?)?,
                d_wgu: upload_f32(stream, &gu)?,
                d_wd: upload_f32(stream, &src.load_f32(&format!("{p}.mlp.down_proj.weight"))?)?,
                #[cfg(target_os = "macos")]
                d_ln1,
                #[cfg(target_os = "macos")]
                d_ln2,
                #[cfg(target_os = "macos")]
                d_ls1,
                #[cfg(target_os = "macos")]
                d_ls2,
            });
        }
        let tr_norm = src.load_f32("decoder.pre_transformer.norm.weight")?;
        let d_tr_out_w = upload_f32(stream, &src.load_f32("decoder.pre_transformer.output_proj.weight")?)?;
        let tr_out_b = src.load_f32("decoder.pre_transformer.output_proj.bias")?;

        let mut ups = Vec::with_capacity(2);
        for i in 0..2 {
            let p = format!("decoder.upsample.{i}");
            let tw_raw = src.load_f32(&format!("{p}.0.conv.weight"))?;
            let mut tw = vec![0.0f32; 2048 * 1024];
            for ic in 0..1024 {
                for o in 0..1024 {
                    for ki in 0..2 {
                        tw[(ki * 1024 + o) * 1024 + ic] = tw_raw[(ic * 1024 + o) * 2 + ki];
                    }
                }
            }
            let tb_raw = src.load_f32(&format!("{p}.0.conv.bias"))?;
            let mut tb = Vec::with_capacity(2048);
            tb.extend_from_slice(&tb_raw);
            tb.extend_from_slice(&tb_raw);
            let dw_raw = src.load_f32(&format!("{p}.1.dwconv.conv.weight"))?;
            let dw_w = transpose_2d(&dw_raw, 1024, 7);
            let dw_b = src.load_f32(&format!("{p}.1.dwconv.conv.bias"))?;
            let ln_w = src.load_f32(&format!("{p}.1.norm.weight"))?;
            let ln_b = src.load_f32(&format!("{p}.1.norm.bias"))?;
            let b1 = src.load_f32(&format!("{p}.1.pwconv1.bias"))?;
            let b2 = src.load_f32(&format!("{p}.1.pwconv2.bias"))?;
            let gamma = src.load_f32(&format!("{p}.1.gamma"))?;
            #[cfg(target_os = "macos")]
            let (d_tb, d_dw_w, d_dw_b, d_ln_w, d_ln_b, d_b1, d_b2, d_gamma) = (
                upload_f32(stream, &tb)?, upload_f32(stream, &dw_w)?, upload_f32(stream, &dw_b)?,
                upload_f32(stream, &ln_w)?, upload_f32(stream, &ln_b)?, upload_f32(stream, &b1)?,
                upload_f32(stream, &b2)?, upload_f32(stream, &gamma)?,
            );
            ups.push(LibraUpStage {
                d_tw: upload_f32(stream, &tw)?,
                tb,
                dw_w,
                dw_b,
                ln_w,
                ln_b,
                d_w1: upload_f32(stream, &src.load_f32(&format!("{p}.1.pwconv1.weight"))?)?,
                b1,
                d_w2: upload_f32(stream, &src.load_f32(&format!("{p}.1.pwconv2.weight"))?)?,
                b2,
                gamma,
                #[cfg(target_os = "macos")]
                d_tb,
                #[cfg(target_os = "macos")]
                d_dw_w,
                #[cfg(target_os = "macos")]
                d_dw_b,
                #[cfg(target_os = "macos")]
                d_ln_w,
                #[cfg(target_os = "macos")]
                d_ln_b,
                #[cfg(target_os = "macos")]
                d_b1,
                #[cfg(target_os = "macos")]
                d_b2,
                #[cfg(target_os = "macos")]
                d_gamma,
            });
        }
        let conv0_raw = src.load_f32("decoder.decoder.0.conv.weight")?;
        let d_conv0_w = upload_f32(stream, &permute_oik_to_oki(&conv0_raw, 1536, 1024, 7))?;
        let conv0_b = src.load_f32("decoder.decoder.0.conv.bias")?;

        let specs = [(8usize, 1536usize, 768usize), (5, 768, 384), (4, 384, 192), (3, 192, 96)];
        let dils = [1usize, 3, 9];
        let mut blocks = Vec::with_capacity(4);
        for (bi, &(rate, c_in, c_out)) in specs.iter().enumerate() {
            let bp = format!("decoder.decoder.{}.block", bi + 1);
            let mut res = Vec::with_capacity(3);
            for (ri, &dil) in dils.iter().enumerate() {
                let rp = format!("{bp}.{}", ri + 2);
                let c1_raw = src.load_f32(&format!("{rp}.conv1.conv.weight"))?;
                let c1_oki = permute_oik_to_oki(&c1_raw, c_out, c_out, 7);
                let w2_raw = src.load_f32(&format!("{rp}.conv2.conv.weight"))?;
                let s1_a = load_exp(&format!("{rp}.act1.alpha"), false)?;
                let s1_ib = load_exp(&format!("{rp}.act1.beta"), true)?;
                let c1_b = src.load_f32(&format!("{rp}.conv1.conv.bias"))?;
                let s2_a = load_exp(&format!("{rp}.act2.alpha"), false)?;
                let s2_ib = load_exp(&format!("{rp}.act2.beta"), true)?;
                let b2 = src.load_f32(&format!("{rp}.conv2.conv.bias"))?;
                #[cfg(target_os = "macos")]
                let (d_s1_a, d_s1_ib, d_c1_b, d_s2_a, d_s2_ib, d_b2) = (
                    upload_f32(stream, &s1_a)?, upload_f32(stream, &s1_ib)?, upload_f32(stream, &c1_b)?,
                    upload_f32(stream, &s2_a)?, upload_f32(stream, &s2_ib)?, upload_f32(stream, &b2)?,
                );
                res.push(LibraResUnit {
                    s1_a,
                    s1_ib,
                    d_c1_w: upload_f32(stream, &c1_oki)?,
                    c1_b,
                    s2_a,
                    s2_ib,
                    d_w2: upload_f32(stream, &w2_raw)?,
                    b2,
                    dilation: dil,
                    #[cfg(target_os = "macos")]
                    d_s1_a,
                    #[cfg(target_os = "macos")]
                    d_s1_ib,
                    #[cfg(target_os = "macos")]
                    d_c1_b,
                    #[cfg(target_os = "macos")]
                    d_s2_a,
                    #[cfg(target_os = "macos")]
                    d_s2_ib,
                    #[cfg(target_os = "macos")]
                    d_b2,
                });
            }
            let tw_raw = src.load_f32(&format!("{bp}.1.conv.weight"))?;
            let k_len = 2 * rate;
            let rc = rate * c_out;
            let mut tw_a = vec![0.0f32; rc * c_in];
            let mut tw_b = vec![0.0f32; rc * c_in];
            for ic in 0..c_in {
                for o in 0..c_out {
                    let src_base = (ic * c_out + o) * k_len;
                    for r in 0..rate {
                        tw_a[(r * c_out + o) * c_in + ic] = tw_raw[src_base + r];
                        tw_b[(r * c_out + o) * c_in + ic] = tw_raw[src_base + rate + r];
                    }
                }
            }
            let tb_raw = src.load_f32(&format!("{bp}.1.conv.bias"))?;
            let mut tb = Vec::with_capacity(rc);
            for _ in 0..rate {
                tb.extend_from_slice(&tb_raw);
            }
            let snake_a = load_exp(&format!("{bp}.0.alpha"), false)?;
            let snake_ib = load_exp(&format!("{bp}.0.beta"), true)?;
            #[cfg(target_os = "macos")]
            let (d_snake_a, d_snake_ib, d_tb) = (upload_f32(stream, &snake_a)?, upload_f32(stream, &snake_ib)?, upload_f32(stream, &tb)?);
            blocks.push(LibraBodyBlock {
                rate,
                c_in,
                c_out,
                snake_a,
                snake_ib,
                d_tw_a: upload_f32(stream, &tw_a)?,
                d_tw_b: upload_f32(stream, &tw_b)?,
                tb,
                res,
                #[cfg(target_os = "macos")]
                d_snake_a,
                #[cfg(target_os = "macos")]
                d_snake_ib,
                #[cfg(target_os = "macos")]
                d_tb,
            });
        }
        let snake_out_a = load_exp("decoder.decoder.5.alpha", false)?;
        let snake_out_ib = load_exp("decoder.decoder.5.beta", true)?;
        let conv_out_w = src.load_f32("decoder.decoder.6.conv.weight")?;
        let conv_out_b = src.load_f32("decoder.decoder.6.conv.bias")?.first().copied().unwrap_or(0.0);
        #[cfg(target_os = "macos")]
        let (d_pre_conv_b, d_tr_in_b, d_tr_norm, d_tr_out_b, d_conv0_b, d_snake_out_a, d_snake_out_ib, d_conv_out_w) = (
            upload_f32(stream, &pre_conv_b)?, upload_f32(stream, &tr_in_b)?, upload_f32(stream, &tr_norm)?,
            upload_f32(stream, &tr_out_b)?, upload_f32(stream, &conv0_b)?, upload_f32(stream, &snake_out_a)?,
            upload_f32(stream, &snake_out_ib)?, upload_f32(stream, &conv_out_w)?,
        );

        Ok(Self {
            stream,
            cb_first,
            cb_rest,
            d_proj_first,
            d_proj_rest,
            d_pre_conv_w,
            pre_conv_b,
            d_tr_in_w,
            tr_in_b,
            tr_layers,
            tr_norm,
            d_tr_out_w,
            tr_out_b,
            ups,
            d_conv0_w,
            conv0_b,
            blocks,
            snake_out_a,
            snake_out_ib,
            conv_out_w,
            conv_out_b,
            #[cfg(target_os = "macos")]
            d_pre_conv_b,
            #[cfg(target_os = "macos")]
            d_tr_in_b,
            #[cfg(target_os = "macos")]
            d_tr_norm,
            #[cfg(target_os = "macos")]
            d_tr_out_b,
            #[cfg(target_os = "macos")]
            d_conv0_b,
            #[cfg(target_os = "macos")]
            d_snake_out_a,
            #[cfg(target_os = "macos")]
            d_snake_out_ib,
            #[cfg(target_os = "macos")]
            d_conv_out_w,
            #[cfg(target_os = "macos")]
            pipe: Mutex::new(LibraPipeScratch::new()),
        })
    }

    #[cfg(target_os = "macos")]
    fn decode_codes_metal(&self, codes: &[[i32; 16]]) -> Result<Vec<f32>> {
        let t0 = codes.len();
        if t0 == 0 {
            return Ok(Vec::new());
        }
        let s = self.stream;
        let mut q_first = vec![0.0f32; t0 * 256];
        let mut q_rest = vec![0.0f32; t0 * 256];
        for (ti, frame) in codes.iter().enumerate() {
            let c0 = (frame[0].clamp(0, 2047)) as usize;
            q_first[ti * 256..(ti + 1) * 256].copy_from_slice(&self.cb_first[c0 * 256..(c0 + 1) * 256]);
            let dst = &mut q_rest[ti * 256..(ti + 1) * 256];
            for g in 1..16 {
                let cg = (frame[g].clamp(0, 2047)) as usize;
                let row = ((g - 1) * 2048 + cg) * 256;
                for d in 0..256 {
                    dst[d] += self.cb_rest[row + d];
                }
            }
        }
        let final_t = t0 * 1920;
        let max_act_bytes = (final_t * 96).max(t0 * 640 * 192).max(t0 * 160 * 384).max(t0 * 32 * 768).max(t0 * 4 * 4096) * 4;
        let max_col_bytes = (final_t * 7 * 96).max(t0 * 640 * 7 * 192).max(t0 * 160 * 7 * 384).max(t0 * 32 * 7 * 768) * 4;
        let max_aux_bytes = (t0 * 3072).max(t0 * 4 * 1024) * 4;
        let mut sc = self.pipe.lock().map_err(|_| anyhow!("libra pipe scratch poisoned"))?;
        let p0 = ensure_buf(&mut sc.b0, max_act_bytes)?.ptr as *mut f32;
        let p1 = ensure_buf(&mut sc.b1, max_act_bytes)?.ptr as *mut f32;
        let p2 = ensure_buf(&mut sc.b2, max_act_bytes)?.ptr as *mut f32;
        let p3 = ensure_buf(&mut sc.b3, max_aux_bytes)?.ptr as *mut f32;
        let p4 = ensure_buf(&mut sc.b4, max_aux_bytes)?.ptr as *mut f32;
        let p5 = ensure_buf(&mut sc.b5, max_aux_bytes)?.ptr as *mut f32;
        let pcol = ensure_buf(&mut sc.col, max_col_bytes)?.ptr as *mut f32;
        let pwav = ensure_buf(&mut sc.wav, final_t * 4)?.ptr as *mut f32;
        unsafe {
            let rf = std::slice::from_raw_parts(q_first.as_ptr() as *const u8, q_first.len() * 4);
            let rr = std::slice::from_raw_parts(q_rest.as_ptr() as *const u8, q_rest.len() * 4);
            dev_copy_from(sc.b0.as_mut().unwrap(), rf, Some(s))?;
            dev_copy_from(sc.b1.as_mut().unwrap(), rr, Some(s))?;
            ops::rad_gemm_f32(s, self.d_proj_first.ptr as *const f32, p0 as *const f32, p2, 512, 256, t0 as i32);
            ops::rad_gemm_f32(s, self.d_proj_rest.ptr as *const f32, p1 as *const f32, p3, 512, 256, t0 as i32);
            ops::rad_vec_add(s, p2 as *const f32, p3 as *const f32, p0, (t0 * 512) as i32);
            rad_mtl_audio_causal_im2col(s, p0 as *const f32, pcol, t0 as i32, 512, 3, 1);
            ops::rad_gemm_f32(s, self.d_pre_conv_w.ptr as *const f32, pcol as *const f32, p1, 1024, 1536, t0 as i32);
            rad_mtl_audio_bias_add(s, p1, self.d_pre_conv_b.ptr as *const f32, t0 as i32, 1024, 0);
            ops::rad_gemm_f32(s, self.d_tr_in_w.ptr as *const f32, p1 as *const f32, p0, 512, 1024, t0 as i32);
            rad_mtl_audio_bias_add(s, p0, self.d_tr_in_b.ptr as *const f32, t0 as i32, 512, 0);
            for layer in &self.tr_layers {
                ops_ext::rad_llm_rmsnorm(s, p0 as *const f32, layer.d_ln1.ptr as *const f32, p1, 512, t0 as i32, 1e-5, 0.0);
                ops::rad_gemm_f32(s, layer.d_wqkv.ptr as *const f32, p1 as *const f32, p2, 3072, 512, t0 as i32);
                rad_mtl_audio_qkv_rope_split(s, p2 as *const f32, p3, p4, p5, t0 as i32, 16, 64, 10_000.0);
                rad_mtl_audio_causal_swa_attn(s, p3 as *const f32, p4 as *const f32, p5 as *const f32, p1, t0 as i32, 16, 64, 72);
                ops::rad_gemm_f32(s, layer.d_wo.ptr as *const f32, p1 as *const f32, p2, 512, 1024, t0 as i32);
                rad_mtl_audio_res_scale_add(s, p0, p2 as *const f32, layer.d_ls1.ptr as *const f32, t0 as i32, 512);
                ops_ext::rad_llm_rmsnorm(s, p0 as *const f32, layer.d_ln2.ptr as *const f32, p1, 512, t0 as i32, 1e-5, 0.0);
                ops::rad_gemm_f32(s, layer.d_wgu.ptr as *const f32, p1 as *const f32, p2, 2048, 512, t0 as i32);
                rad_mtl_audio_swiglu(s, p2 as *const f32, p1, t0 as i32, 1024);
                ops::rad_gemm_f32(s, layer.d_wd.ptr as *const f32, p1 as *const f32, p2, 512, 1024, t0 as i32);
                rad_mtl_audio_res_scale_add(s, p0, p2 as *const f32, layer.d_ls2.ptr as *const f32, t0 as i32, 512);
            }
            ops_ext::rad_llm_rmsnorm(s, p0 as *const f32, self.d_tr_norm.ptr as *const f32, p1, 512, t0 as i32, 1e-5, 0.0);
            ops::rad_gemm_f32(s, self.d_tr_out_w.ptr as *const f32, p1 as *const f32, p0, 1024, 512, t0 as i32);
            rad_mtl_audio_bias_add(s, p0, self.d_tr_out_b.ptr as *const f32, t0 as i32, 1024, 0);
            let mut cur_t = t0;
            let mut x_ptr = p0;
            let mut tmp_a = p1;
            let tmp_b = p2;
            for up in &self.ups {
                ops::rad_gemm_f32(s, up.d_tw.ptr as *const f32, x_ptr as *const f32, tmp_a, 2048, 1024, cur_t as i32);
                rad_mtl_audio_bias_add(s, tmp_a, up.d_tb.ptr as *const f32, cur_t as i32, 2048, 0);
                cur_t *= 2;
                std::mem::swap(&mut x_ptr, &mut tmp_a);
                rad_mtl_audio_causal_dw_conv1d(s, x_ptr as *const f32, up.d_dw_w.ptr as *const f32, up.d_dw_b.ptr as *const f32, tmp_a, cur_t as i32, 1024, 7);
                ops::rad_layernorm_f32(s, tmp_a as *const f32, up.d_ln_w.ptr as *const f32, up.d_ln_b.ptr as *const f32, tmp_b, 1024, cur_t as i32, 1e-6);
                ops::rad_gemm_f32(s, up.d_w1.ptr as *const f32, tmp_b as *const f32, tmp_a, 4096, 1024, cur_t as i32);
                rad_mtl_audio_bias_add(s, tmp_a, up.d_b1.ptr as *const f32, cur_t as i32, 4096, 1);
                ops::rad_gemm_f32(s, up.d_w2.ptr as *const f32, tmp_a as *const f32, tmp_b, 1024, 4096, cur_t as i32);
                rad_mtl_audio_bias_add(s, tmp_b, up.d_b2.ptr as *const f32, cur_t as i32, 1024, 0);
                rad_mtl_audio_res_scale_add(s, x_ptr, tmp_b as *const f32, up.d_gamma.ptr as *const f32, cur_t as i32, 1024);
            }
            rad_mtl_audio_causal_im2col(s, x_ptr as *const f32, pcol, cur_t as i32, 1024, 7, 1);
            ops::rad_gemm_f32(s, self.d_conv0_w.ptr as *const f32, pcol as *const f32, tmp_a, 1536, 7168, cur_t as i32);
            rad_mtl_audio_bias_add(s, tmp_a, self.d_conv0_b.ptr as *const f32, cur_t as i32, 1536, 0);
            std::mem::swap(&mut x_ptr, &mut tmp_a);
            let mut cur_c = 1536usize;
            for blk in &self.blocks {
                rad_mtl_audio_snake_beta(s, x_ptr as *const f32, blk.d_snake_a.ptr as *const f32, blk.d_snake_ib.ptr as *const f32, x_ptr, cur_t as i32, cur_c as i32);
                let rc = blk.rate * blk.c_out;
                ops::rad_gemm_f32(s, blk.d_tw_a.ptr as *const f32, x_ptr as *const f32, tmp_a, rc as i32, blk.c_in as i32, cur_t as i32);
                rad_mtl_audio_bias_add(s, tmp_a, blk.d_tb.ptr as *const f32, cur_t as i32, rc as i32, 0);
                ops::rad_gemm_f32(s, blk.d_tw_b.ptr as *const f32, x_ptr as *const f32, tmp_b, rc as i32, blk.c_in as i32, cur_t as i32);
                rad_mtl_audio_up_overlap_add(s, tmp_a as *const f32, tmp_b as *const f32, x_ptr, cur_t as i32, rc as i32);
                cur_t *= blk.rate;
                cur_c = blk.c_out;
                for ru in &blk.res {
                    rad_mtl_audio_snake_beta(s, x_ptr as *const f32, ru.d_s1_a.ptr as *const f32, ru.d_s1_ib.ptr as *const f32, tmp_a, cur_t as i32, cur_c as i32);
                    rad_mtl_audio_causal_im2col(s, tmp_a as *const f32, pcol, cur_t as i32, cur_c as i32, 7, ru.dilation as i32);
                    ops::rad_gemm_f32(s, ru.d_c1_w.ptr as *const f32, pcol as *const f32, tmp_b, cur_c as i32, (7 * cur_c) as i32, cur_t as i32);
                    rad_mtl_audio_bias_add(s, tmp_b, ru.d_c1_b.ptr as *const f32, cur_t as i32, cur_c as i32, 0);
                    rad_mtl_audio_snake_beta(s, tmp_b as *const f32, ru.d_s2_a.ptr as *const f32, ru.d_s2_ib.ptr as *const f32, tmp_b, cur_t as i32, cur_c as i32);
                    ops::rad_gemm_f32(s, ru.d_w2.ptr as *const f32, tmp_b as *const f32, tmp_a, cur_c as i32, cur_c as i32, cur_t as i32);
                    rad_mtl_audio_bias_add(s, tmp_a, ru.d_b2.ptr as *const f32, cur_t as i32, cur_c as i32, 0);
                    rad_mtl_audio_res_scale_add(s, x_ptr, tmp_a as *const f32, std::ptr::null(), cur_t as i32, cur_c as i32);
                }
            }
            rad_mtl_audio_snake_beta(s, x_ptr as *const f32, self.d_snake_out_a.ptr as *const f32, self.d_snake_out_ib.ptr as *const f32, x_ptr, cur_t as i32, cur_c as i32);
            rad_mtl_audio_conv_out_tanh(s, x_ptr as *const f32, self.d_conv_out_w.ptr as *const f32, self.conv_out_b, pwav, cur_t as i32, cur_c as i32, 7);
            rad_hip::hipStreamSynchronize(s);
        }
        let mut wav = vec![0.0f32; final_t];
        let raw = unsafe { std::slice::from_raw_parts_mut(wav.as_mut_ptr() as *mut u8, final_t * 4) };
        dev_copy_to_host(sc.wav.as_ref().unwrap(), raw)?;
        Ok(wav)
    }

    pub fn decode_codes(&self, codes: &[[i32; 16]]) -> Result<Vec<f32>> {
        #[cfg(target_os = "macos")]
        {
            if std::env::var("RAD_AUDIO_GPU_CODEC").map(|v| v != "0").unwrap_or(true) {
                return self.decode_codes_metal(codes);
            }
        }
        let t0 = codes.len();
        if t0 == 0 {
            return Ok(Vec::new());
        }
        let s = self.stream;
        let mut q_first = vec![0.0f32; t0 * 256];
        let mut q_rest = vec![0.0f32; t0 * 256];
        for (ti, frame) in codes.iter().enumerate() {
            let c0 = (frame[0].clamp(0, 2047)) as usize;
            q_first[ti * 256..(ti + 1) * 256].copy_from_slice(&self.cb_first[c0 * 256..(c0 + 1) * 256]);
            let dst = &mut q_rest[ti * 256..(ti + 1) * 256];
            for g in 1..16 {
                let cg = (frame[g].clamp(0, 2047)) as usize;
                let row = ((g - 1) * 2048 + cg) * 256;
                for d in 0..256 {
                    dst[d] += self.cb_rest[row + d];
                }
            }
        }
        let p_first = gpu_matmul(s, &self.d_proj_first, &q_first, 512, 256, t0, None)?;
        let p_rest = gpu_matmul(s, &self.d_proj_rest, &q_rest, 512, 256, t0, None)?;
        let mut z = vec![0.0f32; t0 * 512];
        for i in 0..z.len() {
            z[i] = p_first[i] + p_rest[i];
        }

        let pre = causal_conv1d_gpu(s, &z, t0, 512, 1024, 3, 1, &self.d_pre_conv_w, &self.pre_conv_b)?;
        let mut h = gpu_matmul(s, &self.d_tr_in_w, &pre, 512, 1024, t0, Some(&self.tr_in_b))?;
        let scale = 1.0f32 / (64.0f32).sqrt();
        for layer in &self.tr_layers {
            let xn = rms_norm_rows(&h, &layer.ln1, t0, 512, 1e-5);
            let qkv = gpu_matmul(s, &layer.d_wqkv, &xn, 3072, 512, t0, None)?;
            let mut q = vec![0.0f32; t0 * 1024];
            let mut k = vec![0.0f32; t0 * 1024];
            let mut v = vec![0.0f32; t0 * 1024];
            for ti in 0..t0 {
                let row = &qkv[ti * 3072..(ti + 1) * 3072];
                q[ti * 1024..(ti + 1) * 1024].copy_from_slice(&row[0..1024]);
                k[ti * 1024..(ti + 1) * 1024].copy_from_slice(&row[1024..2048]);
                v[ti * 1024..(ti + 1) * 1024].copy_from_slice(&row[2048..3072]);
            }
            apply_rope_1d(&mut q, t0, 16, 64, 10_000.0);
            apply_rope_1d(&mut k, t0, 16, 64, 10_000.0);
            let mut attn = vec![0.0f32; t0 * 1024];
            let mut scores = vec![0.0f32; t0];
            for hi in 0..16 {
                for qi in 0..t0 {
                    let ks = qi.saturating_sub(71);
                    let qv = &q[(qi * 16 + hi) * 64..(qi * 16 + hi + 1) * 64];
                    let mut mx = f32::NEG_INFINITY;
                    for ki in ks..=qi {
                        let kv = &k[(ki * 16 + hi) * 64..(ki * 16 + hi + 1) * 64];
                        let mut dot = 0.0f32;
                        for d in 0..64 {
                            dot += qv[d] * kv[d];
                        }
                        let sc = dot * scale;
                        scores[ki] = sc;
                        if sc > mx {
                            mx = sc;
                        }
                    }
                    let mut sum = 0.0f32;
                    for ki in ks..=qi {
                        let e = (scores[ki] - mx).exp();
                        scores[ki] = e;
                        sum += e;
                    }
                    let inv = 1.0 / sum.max(1e-12);
                    let dst = &mut attn[(qi * 16 + hi) * 64..(qi * 16 + hi + 1) * 64];
                    for ki in ks..=qi {
                        let w = scores[ki] * inv;
                        let vv = &v[(ki * 16 + hi) * 64..(ki * 16 + hi + 1) * 64];
                        for d in 0..64 {
                            dst[d] += w * vv[d];
                        }
                    }
                }
            }
            let o = gpu_matmul(s, &layer.d_wo, &attn, 512, 1024, t0, None)?;
            for ti in 0..t0 {
                for d in 0..512 {
                    h[ti * 512 + d] += o[ti * 512 + d] * layer.ls1[d];
                }
            }
            let xn2 = rms_norm_rows(&h, &layer.ln2, t0, 512, 1e-5);
            let gu = gpu_matmul(s, &layer.d_wgu, &xn2, 2048, 512, t0, None)?;
            let mut act = vec![0.0f32; t0 * 1024];
            for ti in 0..t0 {
                let row = &gu[ti * 2048..(ti + 1) * 2048];
                let dst = &mut act[ti * 1024..(ti + 1) * 1024];
                for d in 0..1024 {
                    dst[d] = silu(row[d]) * row[1024 + d];
                }
            }
            let mlp = gpu_matmul(s, &layer.d_wd, &act, 512, 1024, t0, None)?;
            for ti in 0..t0 {
                for d in 0..512 {
                    h[ti * 512 + d] += mlp[ti * 512 + d] * layer.ls2[d];
                }
            }
        }
        let hn = rms_norm_rows(&h, &self.tr_norm, t0, 512, 1e-5);
        let mut x = gpu_matmul(s, &self.d_tr_out_w, &hn, 1024, 512, t0, Some(&self.tr_out_b))?;
        let mut cur_t = t0;

        for up in &self.ups {
            let y2 = gpu_matmul(s, &up.d_tw, &x, 2048, 1024, cur_t, Some(&up.tb))?;
            cur_t *= 2;
            let mut xu = vec![0.0f32; cur_t * 1024];
            for ti in 0..(cur_t / 2) {
                let row = &y2[ti * 2048..(ti + 1) * 2048];
                xu[(ti * 2) * 1024..(ti * 2 + 1) * 1024].copy_from_slice(&row[0..1024]);
                xu[(ti * 2 + 1) * 1024..(ti * 2 + 2) * 1024].copy_from_slice(&row[1024..2048]);
            }
            let dw = causal_dw_conv1d(&xu, cur_t, 1024, 7, &up.dw_w, &up.dw_b);
            let ln = layer_norm_rows(&dw, &up.ln_w, &up.ln_b, cur_t, 1024, 1e-6);
            let mut f1 = gpu_matmul(s, &up.d_w1, &ln, 4096, 1024, cur_t, Some(&up.b1))?;
            for v in &mut f1 {
                *v = gelu(*v);
            }
            let f2 = gpu_matmul(s, &up.d_w2, &f1, 1024, 4096, cur_t, Some(&up.b2))?;
            for ti in 0..cur_t {
                for d in 0..1024 {
                    xu[ti * 1024 + d] += f2[ti * 1024 + d] * up.gamma[d];
                }
            }
            x = xu;
        }

        x = causal_conv1d_gpu(s, &x, cur_t, 1024, 1536, 7, 1, &self.d_conv0_w, &self.conv0_b)?;
        let mut cur_c = 1536usize;
        for blk in &self.blocks {
            apply_snake_beta(&mut x, cur_t, cur_c, &blk.snake_a, &blk.snake_ib);
            let rc = blk.rate * blk.c_out;
            let ya = gpu_matmul(s, &blk.d_tw_a, &x, rc, blk.c_in, cur_t, Some(&blk.tb))?;
            let yb = gpu_matmul(s, &blk.d_tw_b, &x, rc, blk.c_in, cur_t, None)?;
            let next_t = cur_t * blk.rate;
            let mut next_x = vec![0.0f32; next_t * blk.c_out];
            for ti in 0..cur_t {
                let row_a = &ya[ti * rc..(ti + 1) * rc];
                let dst = &mut next_x[ti * rc..(ti + 1) * rc];
                dst.copy_from_slice(row_a);
                if ti > 0 {
                    let row_b = &yb[(ti - 1) * rc..ti * rc];
                    for i in 0..rc {
                        dst[i] += row_b[i];
                    }
                }
            }
            cur_t = next_t;
            cur_c = blk.c_out;
            x = next_x;
            for ru in &blk.res {
                let mut r_in = x.clone();
                apply_snake_beta(&mut r_in, cur_t, cur_c, &ru.s1_a, &ru.s1_ib);
                let mut h1 = causal_conv1d_gpu(s, &r_in, cur_t, cur_c, cur_c, 7, ru.dilation, &ru.d_c1_w, &ru.c1_b)?;
                apply_snake_beta(&mut h1, cur_t, cur_c, &ru.s2_a, &ru.s2_ib);
                let h2 = gpu_matmul(s, &ru.d_w2, &h1, cur_c, cur_c, cur_t, Some(&ru.b2))?;
                for i in 0..x.len() {
                    x[i] += h2[i];
                }
            }
        }

        apply_snake_beta(&mut x, cur_t, cur_c, &self.snake_out_a, &self.snake_out_ib);
        let mut wav = vec![0.0f32; cur_t];
        let x_ref = &x;
        let w_ref = &self.conv_out_w;
        let b_val = self.conv_out_b;
        let nt = codec_threads();
        let rows_per = (cur_t + nt - 1) / nt;
        std::thread::scope(|sc| {
            for (ci_blk, chunk) in wav.chunks_mut(rows_per).enumerate() {
                let t0 = ci_blk * rows_per;
                sc.spawn(move || {
                    for (r, out_v) in chunk.iter_mut().enumerate() {
                        let ti = t0 + r;
                        let mut acc = b_val;
                        for ki in 0..7 {
                            let back = 6 - ki;
                            if ti >= back {
                                let src = &x_ref[(ti - back) * 96..(ti - back + 1) * 96];
                                for ci in 0..96 {
                                    acc += src[ci] * w_ref[ci * 7 + ki];
                                }
                            }
                        }
                        *out_v = acc.tanh();
                    }
                });
            }
        });
        Ok(wav)
    }
}

pub enum AudioCodec {
    Libra(LibraCodecDecoder),
    Qwen3TokenizerV2 {
        path: std::path::PathBuf,
        sample_rate: u32,
        upsample_rate: usize,
    },
    ContinuousVae {
        arch: AudioArch,
        sample_rate: u32,
        channels: u16,
        hop_samples: usize,
        latent_dim: usize,
        pth_storages: usize,
    },
    IstftVocoder {
        sample_rate: u32,
        hop_samples: usize,
        n_fft: usize,
    },
}

impl AudioCodec {
    pub fn load_for_dir(arch: AudioArch, dir: &Path, sample_rate: u32, channels: u16, stream: HipStream) -> Result<Self> {
        let base = if dir.is_file() { dir.parent().unwrap_or(dir) } else { dir };
        if matches!(arch, AudioArch::LibraTts) {
            let cp = base.join("codec.safetensors");
            if cp.is_file() {
                return Ok(Self::Libra(LibraCodecDecoder::load(&cp, stream)?));
            }
        }
        if matches!(arch, AudioArch::Qwen3Tts | AudioArch::LibraTts) {
            let st_p = base.join("speech_tokenizer").join("model.safetensors");
            if st_p.is_file() {
                return Ok(Self::Qwen3TokenizerV2 {
                    path: st_p,
                    sample_rate,
                    upsample_rate: 1920,
                });
            }
        }
        if matches!(arch, AudioArch::Kokoro82M) {
            return Ok(Self::IstftVocoder {
                sample_rate,
                hop_samples: 300,
                n_fft: 20,
            });
        }
        let mut pth_storages = 0usize;
        for cand in ["audiovae.pth", "codec.pth", "kokoro-v1_0.pth"] {
            let pp = base.join(cand);
            if pp.is_file() {
                if let Ok(arc) = PthArchive::open(&pp) {
                    pth_storages = arc.storage_count();
                }
            }
        }
        let (hop_samples, latent_dim) = match arch {
            AudioArch::StableAudio3 => (4096, 256),
            AudioArch::YuE2 | AudioArch::AceStep15 | AudioArch::AceMusicFlash => (1920, 64),
            AudioArch::MiniMaxMusic3 => (1280, 128),
            AudioArch::VoxCpm2 => (1920, 64),
            AudioArch::VibeVoice => (3200, 64),
            AudioArch::DiffRhythm2 => (9600, 64),
            AudioArch::FishDrama3 => (2048, 1024),
            AudioArch::MagentaRealtime2 => (1920, 128),
            AudioArch::MagentaRealtime3 => (1920, 64),
            AudioArch::Haru4B => (3200, 64),
            AudioArch::SophonRealtime2 => (1920, 256),
            AudioArch::HeartMuLa => (3840, 128),
            AudioArch::OmniVoice | AudioArch::Chatterbox => (960, 128),
            AudioArch::LibraTts | AudioArch::Qwen3Tts => (1920, 256),
            AudioArch::Kokoro82M => (300, 128),
            AudioArch::FishRealtime1Mini => (160, 128),
        };
        Ok(Self::ContinuousVae {
            arch,
            sample_rate,
            channels,
            hop_samples,
            latent_dim,
            pth_storages,
        })
    }

    pub fn decode_continuous_chunked(&self, _latents: &[f32], _frames: usize, _chunk_frames: usize, _halo: usize) -> Result<Vec<f32>> {
        match self {
            Self::ContinuousVae { arch, .. } => Err(anyhow!(
                "continuous VAE audio decoder is not implemented for {:?}; use a supported native audio engine (libra-tts, voxcpm2, minimax-music3, ace-music-v1-flash, yue2-3b)",
                arch
            )),
            _ => Err(anyhow!("codec does not accept continuous latents")),
        }
    }

    pub fn decode_istft(&self, mag_phase: &[f32], frames: usize) -> Result<Vec<f32>> {
        let Self::IstftVocoder { hop_samples, n_fft, .. } = self else {
            return Err(anyhow!("not an iSTFT vocoder"));
        };
        let bins = n_fft / 2 + 1;
        let out_len = frames * *hop_samples + *n_fft;
        let mut out = vec![0.0f32; out_len];
        let mut win_sum = vec![0.0f32; out_len];
        for fi in 0..frames {
            let base = fi * bins * 2;
            let pos = fi * *hop_samples;
            for n in 0..*n_fft {
                let w = 0.5 - 0.5 * (2.0 * std::f32::consts::PI * n as f32 / *n_fft as f32).cos();
                let mut val = 0.0f32;
                for k in 0..bins {
                    let mag = mag_phase.get(base + k).copied().unwrap_or(0.0).exp().min(1e2);
                    let ph = mag_phase.get(base + bins + k).copied().unwrap_or(0.0);
                    let ang = 2.0 * std::f32::consts::PI * (k as f32) * (n as f32) / (*n_fft as f32) + ph;
                    let mult = if k == 0 || k == bins - 1 { 1.0 } else { 2.0 };
                    val += mult * mag * ang.cos();
                }
                out[pos + n] += (val / *n_fft as f32) * w;
                win_sum[pos + n] += w * w;
            }
        }
        for i in 0..out_len {
            if win_sum[i] > 1e-6 {
                out[i] = (out[i] / win_sum[i]).tanh();
            }
        }
        Ok(out)
    }

    pub fn pth_storage_count(&self) -> usize {
        match self {
            Self::ContinuousVae { pth_storages, .. } => *pth_storages,
            _ => 0,
        }
    }
}
